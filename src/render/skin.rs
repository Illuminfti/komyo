//! Mesh weights stay resident. Active joints are compacted per actor (one 16 KiB
//! UBO when <= 256 active joints across all skins, else per-skin), and vertices
//! are reordered for post-transform vertex cache and fetch locality.
use super::{
    Bounds, Camera, Kind, Mesh, Plan, bind, gpu,
    meshopt::{
        CompactActorPalette, CompactSkinVertex, compact_active_joints, compact_actor_joints,
        optimize_skinned_vertex_cache, optimize_vertex_fetch, pack_skin_vertex,
    },
    uniform,
};
use crate::{Rig, Vertex, motion::Influence, world::Actor};
use glam::{Mat3, Mat4, Vec3};
use wgpu::util::DeviceExt;

pub(super) type PackedVertex = CompactSkinVertex;

// One interleaved buffer and one index buffer per actor. The projected path
// binds them once, then submits subranges even as skin and material change.
pub(super) struct PackedMesh {
    pub vertices: gpu::Buffer,
    pub indices: gpu::Buffer,
    pub format: gpu::IndexFormat,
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

pub(super) struct Stream {
    pub actor: usize,
    pub palette: usize,
    pub start: u32,
    pub offset: u64,
    pub group: gpu::BindGroup,
    extents: Vec<(usize, Bounds)>,
}

#[derive(Default)]
pub(super) struct Skins {
    palettes: Vec<Vec<Palette>>,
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
        for (index, weight) in inf.joints.into_iter().zip(inf.weights) {
            if weight > 0. {
                let compact = usize::from(remap[usize::from(index)]);
                let (lo, hi) = &mut boxes[compact];
                *lo = lo.min(p);
                *hi = hi.max(p);
            }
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

fn animated_bounds(extents: &[(usize, Bounds)], matrices: &[Mat4]) -> Bounds {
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
        half: hi * 0.5 - lo * 0.5,
    }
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
                    let mut opt_indices = optimize_skinned_vertex_cache(
                        &scene.geometries[index].indices,
                        influences,
                        rest.len(),
                    );
                    let new_to_old = optimize_vertex_fetch(&mut opt_indices, rest.len());
                    let reordered_rest: Vec<Vertex> =
                        new_to_old.iter().map(|&old| rest[old]).collect();
                    meshes[index].replace_reordered(d, q, &reordered_rest, &opt_indices);

                    let base_vert =
                        u32::try_from(packed_vertices.len()).expect("validated skin vertex budget");
                    for &old in &new_to_old {
                        let (pv, _) = pack_skin_vertex(&rest[old], &influences[old], remap);
                        packed_vertices.push(pv);
                    }
                    packed_indices.extend(opt_indices.iter().map(|&i| i + base_vert));

                    let palette = &palettes[palette_idx];
                    this.streams[index] = Some(Stream {
                        actor: id,
                        palette: palette_idx,
                        start,
                        offset,
                        group: palette.group.clone(),
                        extents: joint_bounds(rest, influences, remap, palette.entries.len()),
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

    pub fn mesh(&self, stream: &Stream) -> &PackedMesh {
        self.packed[stream.actor]
            .as_ref()
            .expect("mounted GPU actor")
    }

    pub fn get(&self, index: usize) -> Option<&Stream> {
        self.streams.get(index)?.as_ref()
    }

    pub fn active(&self, id: usize) -> bool {
        self.palettes.get(id).is_some_and(|p| !p.is_empty())
    }

    pub fn mark_pose_dirty(&mut self, id: usize) {
        if let Some(dirty) = self.actor_dirty.get_mut(id) {
            *dirty = true;
        }
        if let Some(palettes) = self.palettes.get_mut(id) {
            for p in palettes {
                p.skin_dirty = true;
                p.proj_dirty = true;
            }
        }
    }

    pub fn mark_moved(&mut self, id: usize) {
        if let Some(palettes) = self.palettes.get_mut(id) {
            for p in palettes {
                p.proj_dirty = true;
            }
        }
    }

    pub fn flush_poses(&mut self, actors: &mut [Actor], scene: &mut crate::Scene, plan: &mut Plan) {
        for (id, actor) in actors.iter_mut().enumerate() {
            if !self.actor_dirty[id] {
                continue;
            }
            self.actor_dirty[id] = false;
            if self.palettes[id].is_empty() {
                continue;
            }
            actor.flush_pose_gpu(scene);
            self.refresh_actor_bounds(id, actor, plan);
        }
    }

    pub fn refresh_all_bounds(&mut self, actors: &[Actor], plan: &mut Plan) {
        for (id, actor) in actors.iter().enumerate() {
            if !self.palettes[id].is_empty() {
                self.refresh_actor_bounds(id, actor, plan);
            }
        }
    }

    fn refresh_actor_bounds(&mut self, id: usize, actor: &Actor, plan: &mut Plan) {
        if self.palettes[id].len() == 1 {
            let entries = &self.palettes[id][0].entries;
            let len = entries.len();
            self.scratch.resize(len, Mat4::IDENTITY);
            actor.write_skin_palette(entries, &mut self.scratch[..len]);
            for index in actor.geometry.clone() {
                if let Some(s) = &self.streams[index] {
                    plan.update_bound(index, animated_bounds(&s.extents, &self.scratch[..len]));
                }
            }
            return;
        }
        for (p_idx, palette) in self.palettes[id].iter().enumerate() {
            let len = palette.entries.len();
            self.scratch.resize(len, Mat4::IDENTITY);
            actor.write_skin_palette(&palette.entries, &mut self.scratch[..len]);
            for index in actor.geometry.clone() {
                if let Some(s) = &self.streams[index]
                    && s.palette == p_idx
                {
                    plan.update_bound(index, animated_bounds(&s.extents, &self.scratch[..len]));
                }
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn upload_visible(
        &mut self,
        q: &gpu::Queue,
        actors: &[Actor],
        scene: &crate::Scene,
        meshes: &[Mesh],
        plan: &Plan,
        camera: Camera,
        vp: Mat4,
        need_shadow: bool,
    ) {
        let shared_root = !self.independent;
        for batch in &plan.batches {
            let Some(stream) = self.streams.get(batch.geometry).and_then(Option::as_ref) else {
                continue;
            };
            let actor_id = stream.actor;
            let palette_idx = stream.palette;
            let m = &scene.materials[batch.material];
            let mesh = &meshes[batch.geometry];
            let kind = Kind::choose(m, camera, false, mesh, batch.front, shared_root);
            let need_proj = kind.projected();
            let need_skin = !need_proj || (need_shadow && !m.blend);
            let palette = &mut self.palettes[actor_id][palette_idx];
            let len = palette.entries.len();
            if need_skin && palette.skin_dirty {
                self.scratch.resize(len, Mat4::IDENTITY);
                actors[actor_id].write_skin_palette(&palette.entries, &mut self.scratch[..len]);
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
        let bound = animated_bounds(&boxes, &matrices);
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
