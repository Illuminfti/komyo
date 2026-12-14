//! Mesh weights stay resident. Active joints are compacted per actor (one 16 KiB
//! UBO when <= 256 active joints across all skins, else per-skin), and vertices
//! are reordered for post-transform vertex cache and fetch locality.
//! Also supports runtime sidecar skins bound to an existing actor's skeleton and
//! standalone GPU skins updated directly via bone matrix arrays.
use super::{
    Camera, gpu,
    meshopt::{
        CompactActorPalette, CompactSkinVertex, compact_active_joints, compact_actor_joints,
        optimize_skinned_vertex_cache, optimize_vertex_fetch, pack_skin_vertex,
    },
    pipelines::Kind,
    plan::Plan,
    resources::{Mesh, MorphGpu, bind, uniform},
};
use crate::{Bounds, Geometry, Rig, Vertex, motion::Influence, world::Actor};
use anyhow::{Context, Result, ensure};
use glam::{Mat3, Mat4, Vec3};
use wgpu::util::DeviceExt;

pub(super) type PackedVertex = CompactSkinVertex;

// One interleaved buffer and one index buffer per actor or runtime skinned mesh.
// The projected path binds them once, then submits subranges even as skin and material change.
pub(super) struct PackedMesh {
    pub vertices: gpu::Buffer,
    pub indices: gpu::Buffer,
    pub format: gpu::IndexFormat,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum SkinSource {
    Actor { actor: usize, palette: usize },
    Sidecar { actor: usize, sidecar_idx: usize },
    Standalone { skin_id: usize },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum PackedKey {
    Actor(usize),
    Sidecar(usize),
    StandaloneMesh(usize),
}

pub(super) struct SkinGpuCtx<'a> {
    pub device: &'a gpu::Device,
    pub queue: &'a gpu::Queue,
    pub globals: &'a gpu::BindGroupLayout,
    pub frame: &'a gpu::Buffer,
}

pub(super) struct SidecarAttach {
    pub actor_id: usize,
    pub geom_idx: usize,
    pub inst_idx: usize,
    pub follow_actor_transform: bool,
    pub binds: Vec<(usize, Mat4)>,
    pub remap: Vec<u8>,
}

#[derive(Clone, Copy)]
pub(super) struct StandaloneAttach {
    pub geom_idx: usize,
    pub inst_idx: usize,
    pub joint_count: usize,
    pub existing_skin_id: Option<usize>,
}

fn create_skin_buffers(
    d: &gpu::Device,
    globals: &gpu::BindGroupLayout,
    frame: &gpu::Buffer,
) -> (gpu::Buffer, gpu::Buffer, gpu::BindGroup) {
    let skin_buffer = uniform(d, Rig::GPU_MAX_JOINTS * size_of::<Mat4>());
    let proj_buffer = uniform(d, Rig::GPU_MAX_JOINTS * size_of::<Mat4>());
    let group = bind(
        d,
        globals,
        &[
            frame.as_entire_binding(),
            skin_buffer.as_entire_binding(),
            proj_buffer.as_entire_binding(),
        ],
    );
    (skin_buffer, proj_buffer, group)
}

struct Palette {
    entries: Vec<(usize, usize)>,
    skin_buffer: gpu::Buffer,
    proj_buffer: gpu::Buffer,
    group: gpu::BindGroup,
    skin_dirty: bool,
    proj_dirty: bool,
    last_vp_root: Option<Mat4>,
}

impl Palette {
    fn new(
        d: &gpu::Device,
        globals: &gpu::BindGroupLayout,
        frame: &gpu::Buffer,
        entries: Vec<(usize, usize)>,
    ) -> Self {
        let (skin_buffer, proj_buffer, group) = create_skin_buffers(d, globals, frame);
        Self {
            entries,
            skin_buffer,
            proj_buffer,
            group,
            skin_dirty: true,
            proj_dirty: true,
            last_vp_root: None,
        }
    }
}

struct SidecarSkin {
    actor: usize,
    geometry: usize,
    instance: usize,
    follow_actor_transform: bool,
    binds: Vec<(usize, Mat4)>,
    skin_buffer: gpu::Buffer,
    proj_buffer: gpu::Buffer,
    packed: PackedMesh,
    skin_dirty: bool,
    proj_dirty: bool,
    last_vp_root: Option<Mat4>,
}

struct StandaloneSkin {
    geometries: Vec<usize>,
    instance: usize,
    matrices: Vec<Mat4>,
    skin_buffer: gpu::Buffer,
    proj_buffer: gpu::Buffer,
    group: gpu::BindGroup,
    skin_dirty: bool,
    proj_dirty: bool,
    last_vp_root: Option<Mat4>,
    bounds_dirty: bool,
}

pub(super) struct Stream {
    pub source: SkinSource,
    pub geom_idx: usize,
    pub start: u32,
    pub offset: u64,
    pub group: gpu::BindGroup,
    pub new_to_old: Option<Vec<usize>>,
    override_packed: Option<PackedMesh>,
    extents: Vec<(usize, Bounds)>,
    morph_pad: Vec3,
}

impl Stream {
    #[must_use]
    pub fn packed_key(&self) -> PackedKey {
        match self.source {
            SkinSource::Actor { actor, .. } => PackedKey::Actor(actor),
            SkinSource::Sidecar { sidecar_idx, .. } => PackedKey::Sidecar(sidecar_idx),
            SkinSource::Standalone { .. } => PackedKey::StandaloneMesh(self.geom_idx),
        }
    }
}

#[derive(Default)]
pub(super) struct Skins {
    palettes: Vec<Vec<Palette>>,
    sidecars: Vec<SidecarSkin>,
    standalones: Vec<StandaloneSkin>,
    streams: Vec<Option<Stream>>,
    pub bytes: usize,
    packed: Vec<Option<PackedMesh>>,
    actor_dirty: Vec<bool>,
    scratch: Vec<Mat4>,
    pub independent: bool,
}

// A convex combination of transformed points stays inside their union AABB.
// One box per active compact joint keeps animated limbs visible without
// scanning the vertices on the CPU every frame.
fn joint_bounds(
    rest: &[Vertex],
    influences: &[Influence],
    remap: &[u8],
    compact_count: usize,
) -> Vec<(usize, Bounds)> {
    let mut boxes = vec![(Vec3::INFINITY, Vec3::NEG_INFINITY); compact_count];
    for (v, inf) in rest.iter().zip(influences) {
        let p = Vec3::from(v.position);
        let mut any = false;
        for (index, weight) in inf.joints.into_iter().zip(inf.weights) {
            if weight > 0. {
                let compact = usize::from(remap[usize::from(index)]);
                let (lo, hi) = &mut boxes[compact];
                *lo = lo.min(p);
                *hi = hi.max(p);
                any = true;
            }
        }
        if !any && !boxes.is_empty() {
            let compact = usize::from(remap.get(usize::from(inf.joints[0])).copied().unwrap_or(0));
            let (lo, hi) = &mut boxes[compact];
            *lo = lo.min(p);
            *hi = hi.max(p);
        }
    }
    boxes
        .into_iter()
        .enumerate()
        .filter_map(|(index, (lo, hi))| {
            lo.is_finite().then_some((
                index,
                Bounds {
                    center: lo * 0.5 + hi * 0.5,
                    half: hi * 0.5 - lo * 0.5,
                },
            ))
        })
        .collect()
}

fn animated_bounds(extents: &[(usize, Bounds)], matrices: &[Mat4], pad: Vec3) -> Bounds {
    if extents.is_empty() {
        return Bounds {
            center: Vec3::ZERO,
            half: pad,
        };
    }
    let (mut lo, mut hi) = (Vec3::INFINITY, Vec3::NEG_INFINITY);
    for &(i, b) in extents {
        let m = matrices[i];
        let center = m.transform_point3(b.center);
        let half = Mat3::from_mat4(m).abs() * b.half;
        lo = lo.min(center - half);
        hi = hi.max(center + half);
    }
    Bounds {
        center: lo * 0.5 + hi * 0.5,
        half: hi * 0.5 - lo * 0.5 + pad,
    }
}

pub(super) type CompactSidecarBinds = (Vec<(usize, Mat4)>, Vec<u8>);

pub(super) fn compact_sidecar_binds(
    full_binds: Vec<(usize, Mat4)>,
    influences: &[Influence],
) -> Result<CompactSidecarBinds> {
    ensure!(!full_binds.is_empty(), "skin has no joints");
    if full_binds.len() <= Rig::GPU_MAX_JOINTS {
        let remap = (0..full_binds.len())
            .map(|i| u8::try_from(i).expect("<= 256 joints"))
            .collect();
        return Ok((full_binds, remap));
    }
    let mut used = vec![false; full_binds.len()];
    for inf in influences {
        for (j, w) in inf.joints.into_iter().zip(inf.weights) {
            if w > 0.0 {
                used[usize::from(j)] = true;
            }
        }
    }
    let mut compact = Vec::new();
    let mut remap = vec![0u8; full_binds.len()];
    for (orig, is_used) in used.into_iter().enumerate() {
        if is_used {
            ensure!(
                compact.len() < Rig::GPU_MAX_JOINTS,
                "sidecar skin references more than {} active joints",
                Rig::GPU_MAX_JOINTS
            );
            remap[orig] = u8::try_from(compact.len()).expect("<= 256 active joints");
            compact.push(full_binds[orig]);
        }
    }
    if compact.is_empty() {
        compact.push(full_binds[0]);
    }
    Ok((compact, remap))
}

fn pack_single_skinned_mesh(
    d: &gpu::Device,
    q: &gpu::Queue,
    geom: &Geometry,
    influences: &[Influence],
    remap: &[u8],
    mesh: &mut Mesh,
) -> (PackedMesh, Vec<usize>) {
    let rest = &geom.vertices;
    let mut opt_indices = optimize_skinned_vertex_cache(&geom.indices, influences, rest.len());
    let new_to_old = optimize_vertex_fetch(&mut opt_indices, rest.len());
    let reordered_rest: Vec<Vertex> = new_to_old.iter().map(|&old| rest[old]).collect();
    mesh.replace_reordered(d, q, &reordered_rest, &opt_indices);

    let mut packed_vertices = Vec::with_capacity(rest.len());
    for &old in &new_to_old {
        let (pv, _) = pack_skin_vertex(&rest[old], &influences[old], remap);
        packed_vertices.push(pv);
    }
    let vertices = d.create_buffer_init(&gpu::util::BufferInitDescriptor {
        label: Some("skin vertices"),
        contents: bytemuck::cast_slice(&packed_vertices),
        usage: gpu::BufferUsages::VERTEX,
    });
    let (indices, format) = super::resources::index_buffer(d, &opt_indices, packed_vertices.len());
    (
        PackedMesh {
            vertices,
            indices,
            format,
        },
        new_to_old,
    )
}

enum ActorRemap {
    Shared(CompactActorPalette),
    PerSkin(Vec<Option<(usize, Vec<u8>)>>),
}

impl ActorRemap {
    fn lookup(&self, skin: usize) -> (usize, &[u8]) {
        match self {
            Self::Shared(compact) => (0, compact.remap(skin)),
            Self::PerSkin(map) => {
                let (palette_idx, remap) = map[skin].as_ref().expect("compacted skin remap exists");
                (*palette_idx, remap.as_slice())
            }
        }
    }
}

struct ActorPalettes {
    palettes: Vec<Palette>,
    remap: ActorRemap,
    bytes: usize,
}

fn build_actor_palettes(
    d: &gpu::Device,
    globals: &gpu::BindGroupLayout,
    frame: &gpu::Buffer,
    rig: &Rig,
) -> ActorPalettes {
    if let Some(compact) = compact_actor_joints(rig) {
        let bytes = compact.entries.len() * size_of::<Mat4>();
        let palette = Palette::new(d, globals, frame, compact.entries.clone());
        return ActorPalettes {
            palettes: vec![palette],
            remap: ActorRemap::Shared(compact),
            bytes,
        };
    }

    let mut palettes = Vec::new();
    let mut map: Vec<Option<(usize, Vec<u8>)>> = Vec::new();
    let mut bytes = 0;
    for (_, skin, _, _) in rig.gpu_bindings() {
        if map.len() <= skin {
            map.resize(skin + 1, None);
        }
        if map[skin].is_none() {
            let (active, remap) = compact_active_joints(rig, skin);
            let entries: Vec<(usize, usize)> =
                active.into_iter().map(|orig| (skin, orig)).collect();
            bytes += entries.len() * size_of::<Mat4>();
            let p_idx = palettes.len();
            palettes.push(Palette::new(d, globals, frame, entries));
            map[skin] = Some((p_idx, remap));
        }
    }
    ActorPalettes {
        palettes,
        remap: ActorRemap::PerSkin(map),
        bytes,
    }
}

impl Skins {
    pub fn new(
        d: &gpu::Device,
        q: &gpu::Queue,
        globals: &gpu::BindGroupLayout,
        frame: &gpu::Buffer,
        actors: &[Actor],
        meshes: &mut [Mesh],
        scene: &crate::Scene,
    ) -> Self {
        let mut this = Self::default();
        this.streams.resize_with(meshes.len(), || None);
        for (id, actor) in actors.iter().enumerate() {
            let mut palettes = Vec::new();
            let mut packed = None;
            let mut has_skin = false;
            if let Some(rig) = actor.rig.as_ref().filter(|r| r.gpu_compatible()) {
                has_skin = true;
                let built = build_actor_palettes(d, globals, frame, rig);
                palettes = built.palettes;
                let skin_map = built.remap;
                this.bytes += built.bytes;

                let total_verts: usize = rig.gpu_bindings().map(|(_, _, rest, _)| rest.len()).sum();
                let mut packed_vertices = Vec::with_capacity(total_verts);
                let mut packed_indices = Vec::new();
                let (mut offset, mut start) = (0u64, 0u32);

                for (geometry, skin, rest, influences) in rig.gpu_bindings() {
                    let index = actor.geometry.start + geometry;
                    let (palette_idx, remap) = skin_map.lookup(skin);
                    let is_blended = scene.instances.iter().any(|inst| {
                        inst.geometry == index && scene.materials[inst.material].is_blended()
                    });
                    let base_vert =
                        u32::try_from(packed_vertices.len()).expect("validated skin vertex budget");
                    let new_to_old = if is_blended {
                        for (v, inf) in rest.iter().zip(influences.iter()) {
                            let (pv, _) = pack_skin_vertex(v, inf, remap);
                            packed_vertices.push(pv);
                        }
                        packed_indices.extend(
                            scene.geometries[index]
                                .indices
                                .iter()
                                .map(|&i| i + base_vert),
                        );
                        None
                    } else {
                        let mut opt_indices =
                            super::meshopt::optimize_skinned_vertex_cache_partitioned(
                                &scene.geometries[index].indices,
                                influences,
                                rest.len(),
                                rig.first_person_body_index_count(geometry),
                            );
                        let map = optimize_vertex_fetch(&mut opt_indices, rest.len());
                        let reordered_rest: Vec<Vertex> =
                            map.iter().map(|&old| rest[old]).collect();
                        meshes[index].replace_reordered(d, q, &reordered_rest, &opt_indices);
                        for &old in &map {
                            let (pv, _) = pack_skin_vertex(&rest[old], &influences[old], remap);
                            packed_vertices.push(pv);
                        }
                        packed_indices.extend(opt_indices.iter().map(|&i| i + base_vert));
                        Some(map)
                    };

                    let palette = &palettes[palette_idx];
                    this.streams[index] = Some(Stream {
                        source: SkinSource::Actor {
                            actor: id,
                            palette: palette_idx,
                        },
                        geom_idx: index,
                        start,
                        offset,
                        group: palette.group.clone(),
                        new_to_old,
                        override_packed: None,
                        extents: joint_bounds(rest, influences, remap, palette.entries.len()),
                        morph_pad: Vec3::ZERO,
                    });
                    start += meshes[index].count;
                    offset += (rest.len() * size_of::<PackedVertex>()) as u64;
                }

                let vertices = d.create_buffer_init(&gpu::util::BufferInitDescriptor {
                    label: Some("skin vertices"),
                    contents: bytemuck::cast_slice(&packed_vertices),
                    usage: gpu::BufferUsages::VERTEX,
                });
                let (indices, format) =
                    super::resources::index_buffer(d, &packed_indices, packed_vertices.len());
                packed = Some(PackedMesh {
                    vertices,
                    indices,
                    format,
                });
            }
            this.packed.push(packed);
            this.palettes.push(palettes);
            this.actor_dirty.push(has_skin);
        }
        this
    }

    pub fn resize_streams(&mut self, len: usize) {
        if self.streams.len() < len {
            self.streams.resize_with(len, || None);
        }
    }

    pub fn attach_sidecar(
        &mut self,
        ctx: &SkinGpuCtx<'_>,
        spec: SidecarAttach,
        geom: &Geometry,
        influences: &[Influence],
        mesh: &mut Mesh,
        actor: &Actor,
    ) -> Bounds {
        let (packed, new_to_old) =
            pack_single_skinned_mesh(ctx.device, ctx.queue, geom, influences, &spec.remap, mesh);
        let (skin_buffer, proj_buffer, group) =
            create_skin_buffers(ctx.device, ctx.globals, ctx.frame);
        let len = spec.binds.len();
        self.scratch.resize(len, Mat4::IDENTITY);
        if let Some(rig) = actor.rig.as_ref() {
            for (&(node_idx, inv_bind), dst) in spec.binds.iter().zip(&mut self.scratch[..len]) {
                let world = rig.committed_world(node_idx).unwrap_or(Mat4::IDENTITY);
                *dst = world * inv_bind;
            }
        }
        ctx.queue
            .write_buffer(&skin_buffer, 0, bytemuck::cast_slice(&self.scratch[..len]));
        let extents = joint_bounds(&geom.vertices, influences, &spec.remap, len);
        let bounds = animated_bounds(&extents, &self.scratch[..len], Vec3::ZERO);

        let sidecar_idx = self.sidecars.len();
        self.sidecars.push(SidecarSkin {
            actor: spec.actor_id,
            geometry: spec.geom_idx,
            instance: spec.inst_idx,
            follow_actor_transform: spec.follow_actor_transform,
            binds: spec.binds,
            skin_buffer,
            proj_buffer,
            packed,
            skin_dirty: false,
            proj_dirty: true,
            last_vp_root: None,
        });
        if self.actor_dirty.len() <= spec.actor_id {
            self.actor_dirty.resize(spec.actor_id + 1, false);
        }
        self.resize_streams(spec.geom_idx + 1);
        self.streams[spec.geom_idx] = Some(Stream {
            source: SkinSource::Sidecar {
                actor: spec.actor_id,
                sidecar_idx,
            },
            geom_idx: spec.geom_idx,
            start: 0,
            offset: 0,
            group,
            new_to_old: Some(new_to_old),
            override_packed: None,
            extents,
            morph_pad: Vec3::ZERO,
        });
        self.bytes += len * size_of::<Mat4>();
        bounds
    }

    pub fn standalone_joint_count(&self, skin_id: usize) -> Option<usize> {
        self.standalones.get(skin_id).map(|s| s.matrices.len())
    }

    pub fn attach_standalone(
        &mut self,
        ctx: &SkinGpuCtx<'_>,
        spec: StandaloneAttach,
        geom: &Geometry,
        influences: &[Influence],
        mesh: &mut Mesh,
    ) -> (usize, Bounds) {
        let remap: Vec<u8> = (0..spec.joint_count)
            .map(|i| u8::try_from(i).expect("<= 256 joints"))
            .collect();
        let (packed, new_to_old) =
            pack_single_skinned_mesh(ctx.device, ctx.queue, geom, influences, &remap, mesh);
        let extents = joint_bounds(&geom.vertices, influences, &remap, spec.joint_count);

        let (skin_id, group, bounds) = if let Some(existing_id) = spec.existing_skin_id {
            let skin = &mut self.standalones[existing_id];
            skin.geometries.push(spec.geom_idx);
            let bounds = animated_bounds(&extents, &skin.matrices, Vec3::ZERO);
            (existing_id, skin.group.clone(), bounds)
        } else {
            let (skin_buffer, proj_buffer, group) =
                create_skin_buffers(ctx.device, ctx.globals, ctx.frame);
            let matrices = vec![Mat4::IDENTITY; spec.joint_count];
            ctx.queue
                .write_buffer(&skin_buffer, 0, bytemuck::cast_slice(&matrices));
            let bounds = animated_bounds(&extents, &matrices, Vec3::ZERO);
            let skin_id = self.standalones.len();
            self.standalones.push(StandaloneSkin {
                geometries: vec![spec.geom_idx],
                instance: spec.inst_idx,
                matrices,
                skin_buffer,
                proj_buffer,
                group: group.clone(),
                skin_dirty: false,
                proj_dirty: true,
                last_vp_root: None,
                bounds_dirty: false,
            });
            self.bytes += spec.joint_count * size_of::<Mat4>();
            (skin_id, group, bounds)
        };

        self.resize_streams(spec.geom_idx + 1);
        self.streams[spec.geom_idx] = Some(Stream {
            source: SkinSource::Standalone { skin_id },
            geom_idx: spec.geom_idx,
            start: 0,
            offset: 0,
            group,
            new_to_old: Some(new_to_old),
            override_packed: Some(packed),
            extents,
            morph_pad: Vec3::ZERO,
        });
        (skin_id, bounds)
    }

    pub fn set_standalone_matrices(
        &mut self,
        skin_id: usize,
        raw_mats: &[[f32; 16]],
    ) -> Result<()> {
        let skin = self
            .standalones
            .get_mut(skin_id)
            .context("unknown standalone skin_id")?;
        ensure!(
            raw_mats.len() == skin.matrices.len(),
            "skin matrix count mismatch: expected {}, got {}",
            skin.matrices.len(),
            raw_mats.len()
        );
        for (dst, raw) in skin.matrices.iter_mut().zip(raw_mats) {
            *dst = Mat4::from_cols_array(raw);
        }
        skin.skin_dirty = true;
        skin.proj_dirty = true;
        skin.bounds_dirty = true;
        Ok(())
    }

    pub fn mesh<'a>(&'a self, stream: &'a Stream) -> &'a PackedMesh {
        if let Some(packed) = &stream.override_packed {
            return packed;
        }
        match stream.source {
            SkinSource::Actor { actor, .. } => {
                self.packed[actor].as_ref().expect("mounted GPU actor")
            }
            SkinSource::Sidecar { sidecar_idx, .. } => &self.sidecars[sidecar_idx].packed,
            SkinSource::Standalone { .. } => {
                unreachable!("standalone skins always carry an override_packed mesh")
            }
        }
    }

    pub fn get(&self, index: usize) -> Option<&Stream> {
        self.streams.get(index)?.as_ref()
    }

    pub fn new_to_old(&self, geom_idx: usize) -> Option<&[usize]> {
        self.streams.get(geom_idx)?.as_ref()?.new_to_old.as_deref()
    }

    pub fn set_morph_pad(&mut self, geom_idx: usize, pad: Vec3) {
        if let Some(stream) = self.streams.get_mut(geom_idx).and_then(Option::as_mut) {
            stream.morph_pad = pad;
        }
    }

    pub fn active(&self, id: usize) -> bool {
        self.palettes.get(id).is_some_and(|p| !p.is_empty())
    }

    pub fn mark_pose_dirty(&mut self, id: usize) {
        self.mark_actor_dirty(id);
    }

    pub fn mark_actor_dirty(&mut self, id: usize) {
        if let Some(dirty) = self.actor_dirty.get_mut(id) {
            *dirty = true;
        }
        if let Some(palettes) = self.palettes.get_mut(id) {
            for p in palettes {
                p.skin_dirty = true;
                p.proj_dirty = true;
            }
        }
        for sidecar in &mut self.sidecars {
            if sidecar.actor == id {
                sidecar.skin_dirty = true;
                sidecar.proj_dirty = true;
            }
        }
    }

    pub fn mark_moved(&mut self, id: usize) {
        if let Some(palettes) = self.palettes.get_mut(id) {
            for p in palettes {
                p.proj_dirty = true;
            }
        }
        for sidecar in &mut self.sidecars {
            if sidecar.actor == id {
                sidecar.proj_dirty = true;
            }
        }
    }

    pub fn sync_sidecar_transforms(
        &mut self,
        actor_id: usize,
        scene: &mut crate::Scene,
        placement: Mat4,
    ) {
        for sidecar in &mut self.sidecars {
            if sidecar.actor == actor_id && sidecar.follow_actor_transform {
                if let Some(inst) = scene.instances.get_mut(sidecar.instance) {
                    inst.transform = placement;
                }
                sidecar.proj_dirty = true;
            }
        }
    }

    pub fn flush_poses(&mut self, actors: &mut [Actor], scene: &mut crate::Scene, plan: &mut Plan) {
        for (id, actor) in actors.iter_mut().enumerate() {
            if !self.actor_dirty.get(id).copied().unwrap_or(false) {
                continue;
            }
            self.actor_dirty[id] = false;
            let has_palettes = self.palettes.get(id).is_some_and(|p| !p.is_empty());
            let has_sidecars = self.sidecars.iter().any(|s| s.actor == id);
            if !has_palettes && !has_sidecars {
                continue;
            }
            if has_palettes {
                actor.flush_pose_gpu(scene);
                self.refresh_actor_bounds(id, actor, plan);
            }
            if has_sidecars {
                self.refresh_sidecar_bounds(id, actor, plan);
            }
        }
        self.refresh_standalone_bounds(plan, false);
    }

    pub fn refresh_all_bounds(&mut self, actors: &[Actor], plan: &mut Plan) {
        for (id, actor) in actors.iter().enumerate() {
            if self.palettes.get(id).is_some_and(|p| !p.is_empty()) {
                self.refresh_actor_bounds(id, actor, plan);
            }
            if self.sidecars.iter().any(|s| s.actor == id) {
                self.refresh_sidecar_bounds(id, actor, plan);
            }
        }
        self.refresh_standalone_bounds(plan, true);
    }

    fn refresh_actor_bounds(&mut self, id: usize, actor: &Actor, plan: &mut Plan) {
        if self.palettes[id].len() == 1 {
            let entries = &self.palettes[id][0].entries;
            let len = entries.len();
            self.scratch.resize(len, Mat4::IDENTITY);
            actor.write_skin_palette(entries, &mut self.scratch[..len]);
            for index in actor.geometry.clone() {
                if let Some(s) = self.streams.get(index).and_then(Option::as_ref)
                    && matches!(s.source, SkinSource::Actor { actor: a, palette: 0 } if a == id)
                {
                    plan.update_bound(
                        index,
                        animated_bounds(&s.extents, &self.scratch[..len], s.morph_pad),
                    );
                }
            }
            return;
        }
        for (p_idx, palette) in self.palettes[id].iter().enumerate() {
            let len = palette.entries.len();
            self.scratch.resize(len, Mat4::IDENTITY);
            actor.write_skin_palette(&palette.entries, &mut self.scratch[..len]);
            for index in actor.geometry.clone() {
                if let Some(s) = self.streams.get(index).and_then(Option::as_ref)
                    && matches!(
                        s.source,
                        SkinSource::Actor { actor: a, palette: p } if a == id && p == p_idx
                    )
                {
                    plan.update_bound(
                        index,
                        animated_bounds(&s.extents, &self.scratch[..len], s.morph_pad),
                    );
                }
            }
        }
    }

    fn refresh_sidecar_bounds(&mut self, actor_id: usize, actor: &Actor, plan: &mut Plan) {
        let Some(rig) = actor.rig.as_ref() else {
            return;
        };
        for sidecar in &self.sidecars {
            if sidecar.actor != actor_id {
                continue;
            }
            let len = sidecar.binds.len();
            self.scratch.resize(len, Mat4::IDENTITY);
            for (&(node_idx, inv_bind), dst) in sidecar.binds.iter().zip(&mut self.scratch[..len]) {
                let world = rig.committed_world(node_idx).unwrap_or(Mat4::IDENTITY);
                *dst = world * inv_bind;
            }
            if let Some(stream) = self.streams.get(sidecar.geometry).and_then(Option::as_ref) {
                plan.update_bound(
                    sidecar.geometry,
                    animated_bounds(&stream.extents, &self.scratch[..len], stream.morph_pad),
                );
            }
        }
    }

    fn refresh_standalone_bounds(&mut self, plan: &mut Plan, force_all: bool) {
        for standalone in &mut self.standalones {
            if !force_all && !standalone.bounds_dirty {
                continue;
            }
            standalone.bounds_dirty = false;
            for &geom_idx in &standalone.geometries {
                if let Some(stream) = self.streams.get(geom_idx).and_then(Option::as_ref) {
                    plan.update_bound(
                        geom_idx,
                        animated_bounds(&stream.extents, &standalone.matrices, stream.morph_pad),
                    );
                }
            }
        }
    }

    #[allow(clippy::too_many_arguments, clippy::too_many_lines)]
    pub fn upload_visible(
        &mut self,
        q: &gpu::Queue,
        actors: &[Actor],
        scene: &crate::Scene,
        meshes: &[Mesh],
        morphs: &[Option<MorphGpu>],
        plan: &Plan,
        camera: Camera,
        vp: Mat4,
        need_shadow: bool,
    ) {
        let base_shared_root = !self.independent;
        for batch in &plan.batches {
            let Some(stream) = self.streams.get(batch.geometry).and_then(Option::as_ref) else {
                continue;
            };
            let source = stream.source;
            let has_morph = morphs
                .get(batch.geometry)
                .and_then(Option::as_ref)
                .is_some();
            let m = &scene.materials[batch.material];
            let mesh = &meshes[batch.geometry];
            let shared_root = base_shared_root && !has_morph;
            let kind =
                Kind::choose_with_fog(m, camera, false, mesh, batch.front, shared_root, false);
            let need_proj = !has_morph && kind.projected();
            let need_skin = !need_proj || (need_shadow && !m.is_blended());

            match source {
                SkinSource::Actor {
                    actor: actor_id,
                    palette: palette_idx,
                } => {
                    let palette = &mut self.palettes[actor_id][palette_idx];
                    let len = palette.entries.len();
                    if need_skin && palette.skin_dirty {
                        self.scratch.resize(len, Mat4::IDENTITY);
                        actors[actor_id]
                            .write_skin_palette(&palette.entries, &mut self.scratch[..len]);
                        q.write_buffer(
                            &palette.skin_buffer,
                            0,
                            bytemuck::cast_slice(&self.scratch[..len]),
                        );
                        palette.skin_dirty = false;
                    }
                    if need_proj {
                        let vp_root = vp * actors[actor_id].placement();
                        if palette.proj_dirty || palette.last_vp_root != Some(vp_root) {
                            self.scratch.resize(len, Mat4::IDENTITY);
                            actors[actor_id].write_projected_palette(
                                &palette.entries,
                                vp_root,
                                &mut self.scratch[..len],
                            );
                            q.write_buffer(
                                &palette.proj_buffer,
                                0,
                                bytemuck::cast_slice(&self.scratch[..len]),
                            );
                            palette.proj_dirty = false;
                            palette.last_vp_root = Some(vp_root);
                        }
                    }
                }
                SkinSource::Sidecar {
                    actor: actor_id,
                    sidecar_idx,
                } => {
                    let sidecar = &mut self.sidecars[sidecar_idx];
                    let len = sidecar.binds.len();
                    if need_skin && sidecar.skin_dirty {
                        self.scratch.resize(len, Mat4::IDENTITY);
                        if let Some(rig) = actors.get(actor_id).and_then(|a| a.rig.as_ref()) {
                            for (&(node_idx, inv_bind), dst) in
                                sidecar.binds.iter().zip(&mut self.scratch[..len])
                            {
                                let world = rig.committed_world(node_idx).unwrap_or(Mat4::IDENTITY);
                                *dst = world * inv_bind;
                            }
                        }
                        q.write_buffer(
                            &sidecar.skin_buffer,
                            0,
                            bytemuck::cast_slice(&self.scratch[..len]),
                        );
                        sidecar.skin_dirty = false;
                    }
                    if need_proj {
                        let root = scene
                            .instances
                            .get(sidecar.instance)
                            .map_or(Mat4::IDENTITY, |inst| inst.transform);
                        let vp_root = vp * root;
                        if sidecar.proj_dirty || sidecar.last_vp_root != Some(vp_root) {
                            self.scratch.resize(len, Mat4::IDENTITY);
                            if let Some(rig) = actors.get(actor_id).and_then(|a| a.rig.as_ref()) {
                                for (&(node_idx, inv_bind), dst) in
                                    sidecar.binds.iter().zip(&mut self.scratch[..len])
                                {
                                    let world =
                                        rig.committed_world(node_idx).unwrap_or(Mat4::IDENTITY);
                                    *dst = (vp_root * world) * inv_bind;
                                }
                            }
                            q.write_buffer(
                                &sidecar.proj_buffer,
                                0,
                                bytemuck::cast_slice(&self.scratch[..len]),
                            );
                            sidecar.proj_dirty = false;
                            sidecar.last_vp_root = Some(vp_root);
                        }
                    }
                }
                SkinSource::Standalone { skin_id } => {
                    let standalone = &mut self.standalones[skin_id];
                    let len = standalone.matrices.len();
                    if need_skin && standalone.skin_dirty {
                        q.write_buffer(
                            &standalone.skin_buffer,
                            0,
                            bytemuck::cast_slice(&standalone.matrices[..len]),
                        );
                        standalone.skin_dirty = false;
                    }
                    if need_proj {
                        let root = scene
                            .instances
                            .get(standalone.instance)
                            .map_or(Mat4::IDENTITY, |inst| inst.transform);
                        let vp_root = vp * root;
                        if standalone.proj_dirty || standalone.last_vp_root != Some(vp_root) {
                            self.scratch.resize(len, Mat4::IDENTITY);
                            for (&mat, dst) in
                                standalone.matrices.iter().zip(&mut self.scratch[..len])
                            {
                                *dst = vp_root * mat;
                            }
                            q.write_buffer(
                                &standalone.proj_buffer,
                                0,
                                bytemuck::cast_slice(&self.scratch[..len]),
                            );
                            standalone.proj_dirty = false;
                            standalone.last_vp_root = Some(vp_root);
                        }
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn bounds_contain_blends_under_rotation_scale_and_reflection() {
        let rest = [-1., 0.3, 2.].map(|x| Vertex {
            position: [x, x * x, 1.],
            ..Vertex::default()
        });
        let influences = [Influence {
            joints: [0, 1, 2, 2],
            weights: [1., 3., 0., 0.],
        }; 3];
        let matrices = [
            Mat4::from_scale(Vec3::new(-1., 2., 1.)),
            Mat4::from_rotation_z(1.7),
            Mat4::IDENTITY,
        ];
        let remap = [0u8, 1, 2];
        let boxes = joint_bounds(&rest, &influences, &remap, 3);
        assert_eq!(boxes.len(), 2);
        let bound = animated_bounds(&boxes, &matrices, Vec3::ZERO);
        let mut out = rest;
        crate::motion::deform(&rest, &influences, &matrices, &[], &mut out).unwrap();
        for v in out {
            assert!(
                (Vec3::from(v.position) - bound.center)
                    .abs()
                    .cmple(bound.half + 1e-5)
                    .all()
            );
        }
        let (packed, active) = pack_skin_vertex(&rest[0], &influences[0], &remap);
        assert_eq!(active, 2);
        assert!((f32::from(packed.weights[0]) / 65_535. - 0.75).abs() < 2e-5);
        assert_eq!(size_of::<PackedVertex>(), 32);
    }
}
