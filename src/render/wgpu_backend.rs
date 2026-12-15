//! WebGPU / native wgpu rendering backend.
use super::pipelines;
use super::pipelines::{
    BlitPipelineKey, Kind, KslMaterialPipeline, KslPostPipeline, ParticleCompute,
    ParticleSimParams, PipelineStateKey, Pipelines, PostPipelines, ProbePipelines, RawPipelineKey,
    RawShaderEntry, SplatPipeline, SplatUniform,
};
use super::plan::{self, Plan, Pose};
use super::resources::{
    self, BatchArena, EnvBlock, EnvPackOpts, LightCluster, Mesh, MorphGpu, Surfaces, Texture3DGpu,
    UserRenderTarget, bind, black_view, camera_basis, depth_msaa_entry, image_view, layout,
    material_uses_texture, mega_layout, morph_layout, raw_shader_layout, sampler_entry,
    texture_entry, unfilterable_texture_entry, uniform, uniform_entry, uniform_entry_at, unproject,
    upload_rgbm_view,
};
use super::{Camera, DEPTH, Format, Frame, View, check_size, gpu, skin};
use crate::hdr::{HdrImage, PMREM_MIPS, generate_studio_hdr};
use crate::particles::ParticleInstance;
use crate::{
    Armillary, BlendMode, BlitPostPassDesc, Bounds, CompiledKslMaterial, CompiledKslPost,
    CustomVertexAttr, EnvironmentConfig, FogMode, Geometry, IblPrefilter, Instance, InstanceState,
    LightKind, LineVertex, MAX_CUSTOM_SHADERS, MAX_CUSTOM_VERTEX_ATTRS, MAX_RAW_SHADERS,
    MAX_READ_PIXELS, MAX_SAVED_RENDER_GRAPHS, MAX_USER_RENDER_TARGETS, Material, MorphTargetData,
    MutationReceipt, RawShaderDesc, RenderGraphCommand, RenderGraphReceipt, RenderPassDesc,
    RenderTargetDesc, Scene, SceneMutation, SidecarSkinReceipt, SidecarSkinSpec, SkyMode,
    SplatCloud, SplatGpuInstance, SplatInfo, SpriteInstance, Texture, Texture3D,
    TextureBindingSource, TextureSampler, UniformValue, Vertex,
};
use anyhow::{Context, Result, ensure};
use glam::{Mat4, Vec3};
use std::collections::BTreeMap;
use wgpu::BindingResource as Binding;
use wgpu::util::DeviceExt;

const SHADOW: u32 = 1024;
const POINT_SHADOW_W: u32 = 768;
const POINT_SHADOW_H: u32 = 512;
const POINT_SHADOW_TILE: u32 = 256;
const PROBE_EQUIRECT_W: u32 = 256;
const PROBE_EQUIRECT_H: u32 = 128;
const PROBE_PMREM_W: u32 = 128;
const PROBE_PMREM_H: u32 = 64;
const PROBE_PMREM_MIPS: u32 = 5;
const MAX_PARTICLE_SLOTS: usize = 256;
const MAX_PARTICLE_INSTANCES: usize = 1_000_000;
const MAX_LINE_SLOTS: usize = 256;
const MAX_LINE_VERTICES: usize = 1_000_000;
const MAX_SPRITE_SLOTS: usize = 256;
const MAX_SPRITE_INSTANCES: usize = 1_000_000;

struct BloomTargets {
    levels: usize,
    down_views: Vec<gpu::TextureView>,
    down_groups: Vec<gpu::BindGroup>,
    up_views: Vec<gpu::TextureView>,
    up_groups: Vec<gpu::BindGroup>,
    post_with_bloom: gpu::BindGroup,
}
impl BloomTargets {
    #[allow(clippy::too_many_arguments)]
    fn new(
        d: &gpu::Device,
        size: [u32; 2],
        color: Format,
        post_layout: &gpu::BindGroupLayout,
        resolved: &gpu::TextureView,
        sampler: &gpu::Sampler,
        black: &gpu::TextureView,
        mip_levels: usize,
    ) -> Self {
        let levels = mip_levels.clamp(1, 5);
        let mut down_views = Vec::with_capacity(levels);
        let mut cur = size;
        for _ in 0..levels {
            cur = [(cur[0] / 2).max(1), (cur[1] / 2).max(1)];
            down_views.push(image_view(d, cur, color, 1, true));
        }
        let mut down_groups = Vec::with_capacity(levels);
        for view in &down_views {
            down_groups.push(bind(
                d,
                post_layout,
                &[
                    Binding::TextureView(view),
                    Binding::Sampler(sampler),
                    Binding::TextureView(black),
                    Binding::TextureView(black),
                ],
            ));
        }
        let mut up_views = Vec::with_capacity(levels.saturating_sub(1));
        if levels > 1 {
            let mut dim = size;
            for _ in 0..levels - 1 {
                dim = [(dim[0] / 2).max(1), (dim[1] / 2).max(1)];
                up_views.push(image_view(d, dim, color, 1, true));
            }
        }
        // up_groups[k] renders into up_views[k], sampling coarser src + down_views[k].
        let mut up_groups = Vec::with_capacity(up_views.len());
        for k in 0..up_views.len() {
            let src_view = if k + 1 == up_views.len() {
                &down_views[levels - 1]
            } else {
                &up_views[k + 1]
            };
            up_groups.push(bind(
                d,
                post_layout,
                &[
                    Binding::TextureView(src_view),
                    Binding::Sampler(sampler),
                    Binding::TextureView(&down_views[k]),
                    Binding::TextureView(black),
                ],
            ));
        }
        let final_view = up_views.first().unwrap_or(&down_views[0]);
        let post_with_bloom = bind(
            d,
            post_layout,
            &[
                Binding::TextureView(resolved),
                Binding::Sampler(sampler),
                Binding::TextureView(final_view),
                Binding::TextureView(black),
            ],
        );
        Self {
            levels,
            down_views,
            down_groups,
            up_views,
            up_groups,
            post_with_bloom,
        }
    }

    fn final_view(&self) -> &gpu::TextureView {
        self.up_views.first().unwrap_or(&self.down_views[0])
    }
}

struct DepthTargets {
    resolved_view: gpu::TextureView,
    resolve_group: gpu::BindGroup,
    post_with_depth: gpu::BindGroup,
}

struct OitTargets {
    accum_msaa: gpu::TextureView,
    accum_view: gpu::TextureView,
    reveal_msaa: gpu::TextureView,
    reveal_view: gpu::TextureView,
    compose_group: gpu::BindGroup,
}

impl OitTargets {
    fn new(
        d: &gpu::Device,
        size: [u32; 2],
        post_layout: &gpu::BindGroupLayout,
        sampler: &gpu::Sampler,
        black: &gpu::TextureView,
    ) -> Self {
        let accum_msaa = image_view(d, size, Format::Rgba16Float, 4, false);
        let accum_view = image_view(d, size, Format::Rgba16Float, 1, true);
        let reveal_msaa = image_view(d, size, Format::Rgba8Unorm, 4, false);
        let reveal_view = image_view(d, size, Format::Rgba8Unorm, 1, true);
        let compose_group = bind(
            d,
            post_layout,
            &[
                Binding::TextureView(&accum_view),
                Binding::Sampler(sampler),
                Binding::TextureView(&reveal_view),
                Binding::TextureView(black),
            ],
        );
        Self {
            accum_msaa,
            accum_view,
            reveal_msaa,
            reveal_view,
            compose_group,
        }
    }
}

struct RttTargets {
    size: [u32; 2],
    msaa: gpu::TextureView,
    depth: gpu::TextureView,
    resolved: gpu::TextureView,
    post: gpu::BindGroup,
}

impl RttTargets {
    fn new(
        d: &gpu::Device,
        size: [u32; 2],
        color: Format,
        post_layout: &gpu::BindGroupLayout,
        sampler: &gpu::Sampler,
        black: &gpu::TextureView,
    ) -> Self {
        let resolved = image_view(d, size, color, 1, true);
        let post = bind(
            d,
            post_layout,
            &[
                Binding::TextureView(&resolved),
                Binding::Sampler(sampler),
                Binding::TextureView(black),
                Binding::TextureView(black),
            ],
        );
        Self {
            size,
            msaa: image_view(d, size, color, 4, false),
            depth: image_view(d, size, DEPTH, 4, false),
            resolved,
            post,
        }
    }
}

struct Targets {
    size: [u32; 2],
    depth: gpu::TextureView,
    msaa: gpu::TextureView,
    resolved: gpu::TextureView,
    sampler: gpu::Sampler,
    post: gpu::BindGroup,
    bloom: Option<BloomTargets>,
    depth_rt: Option<DepthTargets>,
    post_bloom_depth: Option<gpu::BindGroup>,
    oit: Option<OitTargets>,
    refraction_view: Option<gpu::TextureView>,
    refraction_group: Option<gpu::BindGroup>,
}
impl Targets {
    fn new(
        d: &gpu::Device,
        size: [u32; 2],
        color: Format,
        post_layout: &gpu::BindGroupLayout,
        black: &gpu::TextureView,
        depth_readable: bool,
    ) -> Self {
        let resolved = image_view(d, size, color, 1, true);
        let sampler = d.create_sampler(&gpu::SamplerDescriptor {
            mag_filter: gpu::FilterMode::Linear,
            min_filter: gpu::FilterMode::Linear,
            ..Default::default()
        });
        let post = bind(
            d,
            post_layout,
            &[
                Binding::TextureView(&resolved),
                Binding::Sampler(&sampler),
                Binding::TextureView(black),
                Binding::TextureView(black),
            ],
        );
        Self {
            size,
            depth: image_view(d, size, DEPTH, 4, depth_readable),
            msaa: image_view(d, size, color, 4, false),
            resolved,
            sampler,
            post,
            bloom: None,
            depth_rt: None,
            post_bloom_depth: None,
            oit: None,
            refraction_view: None,
            refraction_group: None,
        }
    }

    fn invalidate_refraction_group(&mut self) {
        self.refraction_group = None;
    }

    #[allow(clippy::too_many_arguments)]
    fn ensure_refraction(
        &mut self,
        d: &gpu::Device,
        color: Format,
        shadow_layout: &gpu::BindGroupLayout,
        shadow_map: &gpu::TextureView,
        shadow_sampler: &gpu::Sampler,
        env_buf: &gpu::Buffer,
        env_view: &gpu::TextureView,
        env_sampler: &gpu::Sampler,
        refraction_sampler: &gpu::Sampler,
        cluster_buf: &gpu::Buffer,
        pmrem_view: &gpu::TextureView,
        point_shadow_view: &gpu::TextureView,
    ) {
        let view = self
            .refraction_view
            .get_or_insert_with(|| image_view(d, self.size, color, 1, true));
        if self.refraction_group.is_none() {
            self.refraction_group = Some(bind(
                d,
                shadow_layout,
                &[
                    Binding::TextureView(shadow_map),
                    Binding::Sampler(shadow_sampler),
                    env_buf.as_entire_binding(),
                    Binding::TextureView(env_view),
                    Binding::Sampler(env_sampler),
                    Binding::TextureView(view),
                    Binding::Sampler(refraction_sampler),
                    cluster_buf.as_entire_binding(),
                    Binding::TextureView(pmrem_view),
                    Binding::TextureView(point_shadow_view),
                ],
            ));
        }
    }

    fn ensure_bloom(
        &mut self,
        d: &gpu::Device,
        color: Format,
        post_layout: &gpu::BindGroupLayout,
        black: &gpu::TextureView,
        mip_levels: usize,
    ) {
        let levels = mip_levels.clamp(1, 5);
        if self.bloom.as_ref().is_none_or(|b| b.levels != levels) {
            self.bloom = Some(BloomTargets::new(
                d,
                self.size,
                color,
                post_layout,
                &self.resolved,
                &self.sampler,
                black,
                levels,
            ));
            self.post_bloom_depth = None;
        }
    }

    fn ensure_oit(
        &mut self,
        d: &gpu::Device,
        post_layout: &gpu::BindGroupLayout,
        black: &gpu::TextureView,
    ) {
        if self.oit.is_none() {
            self.oit = Some(OitTargets::new(
                d,
                self.size,
                post_layout,
                &self.sampler,
                black,
            ));
        }
    }

    fn ensure_depth(
        &mut self,
        d: &gpu::Device,
        post_layout: &gpu::BindGroupLayout,
        depth_resolve_layout: &gpu::BindGroupLayout,
        black: &gpu::TextureView,
    ) {
        if self.depth_rt.is_none() {
            let resolved_view = image_view(d, self.size, Format::R32Float, 1, true);
            let resolve_group = bind(
                d,
                depth_resolve_layout,
                &[Binding::TextureView(&self.depth)],
            );
            let post_with_depth = bind(
                d,
                post_layout,
                &[
                    Binding::TextureView(&self.resolved),
                    Binding::Sampler(&self.sampler),
                    Binding::TextureView(black),
                    Binding::TextureView(&resolved_view),
                ],
            );
            self.depth_rt = Some(DepthTargets {
                resolved_view,
                resolve_group,
                post_with_depth,
            });
        }
    }

    fn ensure_bloom_depth(&mut self, d: &gpu::Device, post_layout: &gpu::BindGroupLayout) {
        if self.post_bloom_depth.is_none()
            && let (Some(bloom), Some(depth_rt)) = (&self.bloom, &self.depth_rt)
        {
            self.post_bloom_depth = Some(bind(
                d,
                post_layout,
                &[
                    Binding::TextureView(&self.resolved),
                    Binding::Sampler(&self.sampler),
                    Binding::TextureView(bloom.final_view()),
                    Binding::TextureView(&depth_rt.resolved_view),
                ],
            ));
        }
    }
}

struct ParticleBatch {
    buffer: gpu::Buffer,
    capacity: usize,
    count: u32,
    additive: bool,
    vel_buffer: Option<gpu::Buffer>,
    compute_group: Option<gpu::BindGroup>,
}
struct LineBatch {
    buffer: gpu::Buffer,
    capacity: usize,
    count: u32,
}
struct SpriteBatch {
    buffer: gpu::Buffer,
    capacity: usize,
    count: u32,
    texture: Option<usize>,
}

struct SplatGpuState {
    cloud: SplatCloud,
    uniform_buf: gpu::Buffer,
    instance_buf: gpu::Buffer,
    capacity: usize,
    visible_count: u32,
    group: gpu::BindGroup,
    dirty: bool,
}

impl SplatGpuState {
    fn new(d: &gpu::Device, layout: &gpu::BindGroupLayout, cloud: SplatCloud) -> Self {
        let capacity = cloud.len().next_power_of_two().max(64);
        let uniform_buf = uniform(d, size_of::<SplatUniform>());
        let instance_buf = d.create_buffer(&gpu::BufferDescriptor {
            label: Some("splat instances"),
            size: (capacity * size_of::<SplatGpuInstance>()) as u64,
            usage: gpu::BufferUsages::STORAGE | gpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let group = bind(
            d,
            layout,
            &[
                uniform_buf.as_entire_binding(),
                instance_buf.as_entire_binding(),
            ],
        );
        Self {
            cloud,
            uniform_buf,
            instance_buf,
            capacity,
            visible_count: 0,
            group,
            dirty: true,
        }
    }

    #[allow(clippy::cast_precision_loss)]
    fn update_for_camera(
        &mut self,
        device: &gpu::Device,
        queue: &gpu::Queue,
        layout: &gpu::BindGroupLayout,
        vp: Mat4,
        eye: Vec3,
        size: [u32; 2],
    ) {
        let inv = vp.inverse();
        let inv_mat = if inv.is_finite() { inv } else { Mat4::IDENTITY };
        let (_, cam_up, cam_fwd) = camera_basis(inv_mat);
        let view_mat = Mat4::look_to_rh(eye, cam_fwd, cam_up);
        let proj_mat = vp * view_mat.inverse();
        let sorted = self.cloud.sort_for_camera(vp, eye, cam_fwd);
        if sorted.len() > self.capacity {
            let new_cap = sorted.len().next_power_of_two().max(64);
            self.instance_buf = device.create_buffer(&gpu::BufferDescriptor {
                label: Some("splat instances"),
                size: (new_cap * size_of::<SplatGpuInstance>()) as u64,
                usage: gpu::BufferUsages::STORAGE | gpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            self.capacity = new_cap;
            self.group = bind(
                device,
                layout,
                &[
                    self.uniform_buf.as_entire_binding(),
                    self.instance_buf.as_entire_binding(),
                ],
            );
        }
        self.visible_count = u32::try_from(sorted.len()).unwrap_or(u32::MAX);
        if !sorted.is_empty() {
            queue.write_buffer(&self.instance_buf, 0, bytemuck::cast_slice(sorted));
        }
        let width = size[0].max(1) as f32;
        let height = size[1].max(1) as f32;
        let fx = (0.5 * width * proj_mat.x_axis.x.abs()).max(1.0);
        let fy = (0.5 * height * proj_mat.y_axis.y.abs()).max(1.0);
        let splat_uniform = SplatUniform {
            view: view_mat.to_cols_array_2d(),
            proj: proj_mat.to_cols_array_2d(),
            vp: vp.to_cols_array_2d(),
            viewport: [width, height, fx, fy],
        };
        queue.write_buffer(&self.uniform_buf, 0, bytemuck::bytes_of(&splat_uniform));
        self.dirty = false;
    }
}

#[derive(Clone, Copy)]
struct BoneAttachment {
    instance: usize,
    actor: usize,
    bone: usize,
    local_offset: Mat4,
}

struct Resident {
    previous: Option<Frame>,
    actors: Vec<crate::world::Actor>,
    bone_attachments: Vec<BoneAttachment>,
    skins: skin::Skins,
    projected_geoms: Vec<bool>,
    morphs: Vec<Option<MorphGpu>>,
    custom_attrs: Vec<Vec<gpu::Buffer>>,
    zero_custom_attr: Option<(gpu::Buffer, usize)>,
    mega: BatchArena,
    scene: Scene,
    meshes: Vec<Mesh>,
    surfaces: Surfaces,
    poses: gpu::Buffer,
    poses_cap: usize,
    plan: Plan,
    extent: Bounds,
    animation: Option<Armillary>,
}
impl Resident {
    #[allow(clippy::too_many_arguments)]
    fn new(
        d: &gpu::Device,
        q: &gpu::Queue,
        layout: &resources::MaterialLayout,
        morph_l: &gpu::BindGroupLayout,
        mega_l: &gpu::BindGroupLayout,
        skinned_globals: &gpu::BindGroupLayout,
        frame: &gpu::Buffer,
        scene: Scene,
    ) -> Result<Self> {
        scene.validate()?;
        Self::new_validated(
            d,
            q,
            layout,
            morph_l,
            mega_l,
            skinned_globals,
            frame,
            scene,
            Vec::new(),
        )
    }

    #[allow(clippy::too_many_arguments, clippy::too_many_lines)]
    fn new_validated(
        d: &gpu::Device,
        q: &gpu::Queue,
        layout: &resources::MaterialLayout,
        morph_l: &gpu::BindGroupLayout,
        mega_l: &gpu::BindGroupLayout,
        skinned_globals: &gpu::BindGroupLayout,
        frame: &gpu::Buffer,
        mut scene: Scene,
        mut actors: Vec<crate::world::Actor>,
    ) -> Result<Self> {
        ensure!(!scene.instances.is_empty(), "scene has no mesh instances");
        let bounds = scene
            .geometries
            .iter()
            .enumerate()
            .map(|(i, g)| morph_expanded_bounds(g, scene.morph_targets_for(i)))
            .collect::<Vec<_>>();
        let extent = scene.extent(&bounds);
        ensure!(
            extent.center.is_finite() && extent.half.length().is_finite(),
            "invalid scene bounds"
        );
        let mut plan = Plan::new(&scene, bounds);
        let poses_cap = scene.instances.len().max(1);
        let poses = d.create_buffer(&gpu::BufferDescriptor {
            label: Some("instance stream"),
            size: (poses_cap * size_of::<Pose>()) as u64,
            usage: gpu::BufferUsages::VERTEX | gpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut meshes: Vec<Mesh> = scene.geometries.iter().map(|g| Mesh::new(d, g)).collect();
        let surfaces = Surfaces::new(d, q, layout, &scene);
        // Build Skins before MorphGpu so load-time GPU morph targets on skinned meshes
        // receive the exact vertex-cache permutation.
        let mut skins = if actors.is_empty() {
            let mut empty = skin::Skins::default();
            empty.resize_streams(meshes.len());
            empty
        } else {
            skin::Skins::new(d, q, skinned_globals, frame, &actors, &mut meshes, &scene)
        };
        let mut morphs = Vec::with_capacity(scene.geometries.len());
        let has_storage = d.limits().max_storage_buffers_per_shader_stage > 0;
        for (i, g) in scene.geometries.iter().enumerate() {
            let gpu_morph = if has_storage {
                scene.morph_targets_for(i).map(|data| {
                    skins.set_morph_pad(i, morph_pad(Some(data)));
                    MorphGpu::new(d, morph_l, data, g.vertices.len(), skins.new_to_old(i))
                })
            } else {
                None
            };
            morphs.push(gpu_morph);
        }
        let projected_geoms: Vec<bool> = meshes
            .iter()
            .enumerate()
            .map(|(g, m)| m.white && skins.get(g).is_some() && morphs[g].is_none())
            .collect();
        let mut custom_attrs: Vec<Vec<gpu::Buffer>> = Vec::with_capacity(scene.geometries.len());
        for geom_idx in 0..scene.geometries.len() {
            let mut bufs = Vec::new();
            if let Some(attrs) = scene.geometry_custom_attrs.get(geom_idx) {
                for attr in attrs {
                    bufs.push(d.create_buffer_init(&gpu::util::BufferInitDescriptor {
                        label: Some("custom vertex attr"),
                        contents: bytemuck::cast_slice(&attr.data),
                        usage: gpu::BufferUsages::VERTEX | gpu::BufferUsages::COPY_DST,
                    }));
                }
            }
            custom_attrs.push(bufs);
        }
        if !actors.is_empty() {
            skins.flush_poses(&mut actors, &mut scene, &mut plan);
        }
        let skinned_geoms: Vec<bool> = (0..scene.geometries.len())
            .map(|g| skins.get(g).is_some())
            .collect();
        let mega = BatchArena::build(d, mega_l, &scene, &skinned_geoms);
        Ok(Self {
            scene,
            plan,
            extent,
            poses,
            poses_cap,
            meshes,
            surfaces,
            animation: None,
            actors,
            bone_attachments: Vec::new(),
            skins,
            projected_geoms,
            morphs,
            custom_attrs,
            zero_custom_attr: None,
            mega,
            previous: None,
        })
    }

    fn sync_bone_attachments(&mut self) {
        if self.bone_attachments.is_empty() {
            return;
        }
        let mut changed = false;
        for att in &self.bone_attachments {
            if att.instance >= self.scene.instances.len() {
                continue;
            }
            if let Some(actor) = self.actors.get(att.actor)
                && let Ok(bone_world) = actor.bone_world(att.bone)
            {
                let world_m = bone_world * att.local_offset;
                if crate::affine(world_m) {
                    self.scene.instances[att.instance].transform = world_m;
                    changed = true;
                }
            }
        }
        if changed {
            self.plan.refresh_bounds(&self.scene);
            self.plan.invalidate_scene_bounds();
            self.mega.poses_dirty = true;
            self.previous = None;
        }
    }

    fn ensure_poses_capacity(&mut self, d: &gpu::Device, needed: usize) {
        if needed <= self.poses_cap {
            return;
        }
        let new_cap = needed.next_power_of_two().max(16);
        self.poses = d.create_buffer(&gpu::BufferDescriptor {
            label: Some("instance stream"),
            size: (new_cap * size_of::<Pose>()) as u64,
            usage: gpu::BufferUsages::VERTEX | gpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        self.poses_cap = new_cap;
    }

    fn expand_extent_for_instance(&mut self, geom_bounds: Bounds, transform: Mat4) {
        let c = transform.transform_point3(geom_bounds.center);
        let e = glam::Mat3::from_mat4(transform).abs() * geom_bounds.half;
        if !c.is_finite() || !e.is_finite() {
            return;
        }
        let cur_min = self.extent.center - self.extent.half;
        let cur_max = self.extent.center + self.extent.half;
        let new_min = cur_min.min(c - e);
        let new_max = cur_max.max(c + e);
        self.extent = Bounds {
            center: (new_max + new_min) * 0.5,
            half: (new_max - new_min) * 0.5,
        };
    }

    fn ensure_zero_custom_attr(&mut self, d: &gpu::Device, min_verts: usize) {
        let needed = min_verts.max(1);
        if self
            .zero_custom_attr
            .as_ref()
            .is_some_and(|(_, cap)| *cap >= needed)
        {
            return;
        }
        let buf = d.create_buffer(&gpu::BufferDescriptor {
            label: Some("zero custom vertex attr"),
            size: (needed * size_of::<[f32; 4]>()) as u64,
            usage: gpu::BufferUsages::VERTEX,
            mapped_at_creation: false,
        });
        self.zero_custom_attr = Some((buf, needed));
    }

    fn rebuild_mega(&mut self, d: &gpu::Device, mega_l: &gpu::BindGroupLayout) {
        let skinned_geoms: Vec<bool> = (0..self.scene.geometries.len())
            .map(|g| self.skins.get(g).is_some())
            .collect();
        self.mega = BatchArena::build(d, mega_l, &self.scene, &skinned_geoms);
    }
}

fn morph_pad(morph: Option<&MorphTargetData>) -> Vec3 {
    let Some(data) = morph else {
        return Vec3::ZERO;
    };
    if data.target_count == 0 || data.position_deltas.is_empty() {
        return Vec3::ZERO;
    }
    let mut pad = Vec3::ZERO;
    for dp in data.position_deltas.iter() {
        pad = pad.max(Vec3::from_array(*dp).abs());
    }
    pad * 2.0
}

fn morph_expanded_bounds(g: &crate::Geometry, morph: Option<&MorphTargetData>) -> Bounds {
    let base = g.bounds();
    let extra = morph_pad(morph);
    Bounds {
        center: base.center,
        half: base.half + extra,
    }
}

enum SkinAttachment {
    Sidecar {
        actor_id: usize,
        binds: Vec<(usize, Mat4)>,
        remap: Vec<u8>,
    },
    Standalone {
        joint_count: usize,
        existing_skin_id: Option<usize>,
    },
}

/// The renderer retains the scene and GPU resources until a replacement is ready.
#[allow(clippy::struct_excessive_bools)]
pub struct Renderer {
    device: gpu::Device,
    queue: gpu::Queue,
    frame: gpu::Buffer,
    env_buf: gpu::Buffer,
    cluster_buf: gpu::Buffer,
    camera: gpu::BindGroup,
    cascade_frames: [gpu::Buffer; 3],
    cascade_groups: [gpu::BindGroup; 3],
    point_face_frames: [gpu::Buffer; 6],
    point_face_groups: [gpu::BindGroup; 6],
    env_layout: gpu::BindGroupLayout,
    env_group: gpu::BindGroup,
    env_sampler: gpu::Sampler,
    refraction_sampler: gpu::Sampler,
    empty_group: gpu::BindGroup,
    black_tex: gpu::TextureView,
    dummy_depth: gpu::TextureView,
    dummy_3d: Texture3DGpu,
    mat_layout: resources::MaterialLayout,
    raw_shader_layout: gpu::BindGroupLayout,
    morph_layout: gpu::BindGroupLayout,
    mega_layout: gpu::BindGroupLayout,
    post_layout: gpu::BindGroupLayout,
    depth_resolve_layout: gpu::BindGroupLayout,
    depth_resolve_supported: bool,
    shadow_layout: gpu::BindGroupLayout,
    shadow_sampler: gpu::Sampler,
    shadow_map: gpu::TextureView,
    shadow_size: u32,
    shadow_populated: bool,
    point_shadow_populated: bool,
    cached_light_proj: [[f32; 4]; 4],
    cached_csm_vp: [[[f32; 4]; 4]; 3],
    cached_csm_splits: [f32; 4],
    point_shadow_map: Option<gpu::TextureView>,
    pmrem_tex: Option<gpu::TextureView>,
    ibl_sh9: [[f32; 3]; 9],
    pmrem_mip_count: u32,
    pmrem_band_h: u32,
    has_pmrem: bool,
    gpu_probe_diffuse: bool,
    shadow_group: gpu::BindGroup,
    shadow_pass_env_group: gpu::BindGroup,
    bound_env_tex: Option<(usize, bool)>,
    env_bindings_dirty: bool,
    skinned_globals: gpu::BindGroupLayout,
    regular: Pipelines,
    skinned: Pipelines,
    post: PostPipelines,
    custom_shaders: Vec<Option<KslMaterialPipeline>>,
    raw_shaders: Vec<Option<RawShaderEntry>>,
    post_shader: Option<KslPostPipeline>,
    splat_pipeline: SplatPipeline,
    splats: Option<SplatGpuState>,
    probe_pipelines: ProbePipelines,
    particle_compute: Option<ParticleCompute>,
    particle_sim_buf: Option<gpu::Buffer>,
    rtt_targets: Option<RttTargets>,
    user_targets: Vec<Option<UserRenderTarget>>,
    saved_graphs: [Option<Vec<RenderGraphCommand>>; MAX_SAVED_RENDER_GRAPHS],
    color: Format,
    srgb: bool,
    last_seconds: f32,
    targets: Targets,
    content: Resident,
    particle_batches: Vec<Option<ParticleBatch>>,
    line_batches: Vec<Option<LineBatch>>,
    sprite_batches: Vec<Option<SpriteBatch>>,
}

impl Renderer {
    /// # Errors
    /// The scene and target dimensions must pass validation.
    #[allow(clippy::too_many_lines)]
    pub fn new(
        device: gpu::Device,
        queue: gpu::Queue,
        format: Format,
        size: [u32; 2],
        scene: Scene,
    ) -> Result<Self> {
        let d = &device;
        check_size(d.limits().max_texture_dimension_2d, size)?;
        let frame = uniform(d, size_of::<Frame>());
        let env_buf = uniform(d, size_of::<EnvBlock>());
        let cluster_buf = uniform(d, size_of::<LightCluster>());
        let globals = layout(d, &[uniform_entry()]);
        let camera = bind(d, &globals, &[frame.as_entire_binding()]);
        let cascade_frames: [gpu::Buffer; 3] =
            std::array::from_fn(|_| uniform(d, size_of::<Frame>()));
        let cascade_groups: [gpu::BindGroup; 3] =
            std::array::from_fn(|i| bind(d, &globals, &[cascade_frames[i].as_entire_binding()]));
        let point_face_frames: [gpu::Buffer; 6] =
            std::array::from_fn(|_| uniform(d, size_of::<Frame>()));
        let point_face_groups: [gpu::BindGroup; 6] =
            std::array::from_fn(|i| bind(d, &globals, &[point_face_frames[i].as_entire_binding()]));
        let black_tex = black_view(d, &queue);
        let dummy_depth = image_view(d, [4, 4], DEPTH, 1, true);
        let dummy_3d = Texture3DGpu::dummy(d, &queue);
        let (env_sampler, refraction_sampler, env_layout, env_group) =
            create_env_resources(d, &env_buf, &black_tex);
        let empty_layout = layout(d, &[]);
        let empty_group = bind(d, &empty_layout, &[]);
        let mat_layout = resources::material_layout(d);
        let raw_l = raw_shader_layout(d);
        let morph_l = morph_layout(d);
        let mega_l = mega_layout(d);
        let skinned_globals = resources::skin_layout(d);
        let content = Resident::new(
            d,
            &queue,
            &mat_layout,
            &morph_l,
            &mega_l,
            &skinned_globals,
            &frame,
            scene,
        )?;
        let shadow_size = match content.scene.environment.shadow_map_size {
            512 | 1024 | 2048 => content.scene.environment.shadow_map_size,
            _ => SHADOW,
        };
        let (shadow_layout, shadow_sampler, shadow_map, shadow_group, shadow_pass_env_group) =
            create_shadow_resources(
                d,
                &env_buf,
                &cluster_buf,
                shadow_size,
                &black_tex,
                &dummy_depth,
                &env_sampler,
                &refraction_sampler,
            );
        let post_layout = create_post_layout(d);
        let depth_resolve_layout = layout(d, &[depth_msaa_entry(0)]);
        let shader = d.create_shader_module(gpu::include_wgsl!("scene.wgsl"));
        // Float render targets require an optional extension on WebGL 2.
        let is_gl = d.adapter_info().backend == gpu::Backend::Gl;
        let color = if is_gl {
            Format::Rgba8Unorm
        } else {
            Format::Rgba16Float
        };
        let depth_resolve_supported = !is_gl;
        let regular = Pipelines::new(
            d,
            &globals,
            &mat_layout,
            &raw_l,
            &shadow_layout,
            &empty_layout,
            &morph_l,
            &mega_l,
            &shader,
            color,
            false,
        );
        let skinned = Pipelines::new(
            d,
            &skinned_globals,
            &mat_layout,
            &raw_l,
            &shadow_layout,
            &empty_layout,
            &morph_l,
            &mega_l,
            &shader,
            color,
            true,
        );
        let post = PostPipelines::new(
            d,
            &globals,
            &post_layout,
            &env_layout,
            &depth_resolve_layout,
            format,
            color,
        );
        let splat_pipeline = SplatPipeline::new(d, color);
        let probe_pipelines = ProbePipelines::new(d);
        let has_compute = d.limits().max_compute_workgroups_per_dimension > 0
            && d.limits().max_storage_buffers_per_shader_stage >= 2;
        let particle_compute = has_compute.then(|| ParticleCompute::new(d));
        let particle_sim_buf = has_compute.then(|| uniform(d, size_of::<ParticleSimParams>()));
        let targets = Targets::new(
            d,
            size,
            color,
            &post_layout,
            &black_tex,
            depth_resolve_supported,
        );
        let env_bindings_dirty = content.scene.environment.hdr_env_texture.is_some();
        let mut renderer = Self {
            device,
            queue,
            frame,
            env_buf,
            cluster_buf,
            camera,
            cascade_frames,
            cascade_groups,
            point_face_frames,
            point_face_groups,
            env_layout,
            env_group,
            env_sampler,
            refraction_sampler,
            empty_group,
            black_tex,
            dummy_depth,
            dummy_3d,
            mat_layout,
            raw_shader_layout: raw_l,
            morph_layout: morph_l,
            mega_layout: mega_l,
            post_layout,
            depth_resolve_layout,
            depth_resolve_supported,
            shadow_layout,
            shadow_sampler,
            shadow_map,
            shadow_size,
            shadow_populated: false,
            point_shadow_populated: false,
            cached_light_proj: Mat4::IDENTITY.to_cols_array_2d(),
            cached_csm_vp: [Mat4::IDENTITY.to_cols_array_2d(); 3],
            cached_csm_splits: [0.0, 0.0, 0.0, 1.0],
            point_shadow_map: None,
            pmrem_tex: None,
            ibl_sh9: [[0.0; 3]; 9],
            pmrem_mip_count: 1,
            pmrem_band_h: 1,
            has_pmrem: false,
            gpu_probe_diffuse: false,
            shadow_group,
            shadow_pass_env_group,
            bound_env_tex: None,
            env_bindings_dirty,
            skinned_globals,
            regular,
            skinned,
            post,
            custom_shaders: Vec::new(),
            raw_shaders: Vec::new(),
            post_shader: None,
            splat_pipeline,
            splats: None,
            probe_pipelines,
            particle_compute,
            particle_sim_buf,
            rtt_targets: None,
            user_targets: Vec::new(),
            saved_graphs: std::array::from_fn(|_| None),
            color,
            srgb: format.is_srgb(),
            last_seconds: 0.0,
            targets,
            content,
            particle_batches: Vec::new(),
            line_batches: Vec::new(),
            sprite_batches: Vec::new(),
        };
        renderer.sync_env_and_shadow_bindings();
        Ok(renderer)
    }
    #[must_use]
    pub fn device(&self) -> &gpu::Device {
        &self.device
    }
    #[must_use]
    pub fn queue(&self) -> &gpu::Queue {
        &self.queue
    }
    /// Number of joint bytes written by posing every GPU-skinned actor once.
    #[must_use]
    pub fn palette_bytes(&self) -> usize {
        self.content.skins.bytes
    }
    /// Resident CPU scene. Mounted GPU skins retain their mount-time vertices
    /// here. Use `World::pose` before mounting for CPU geometry access.
    #[must_use]
    pub fn scene(&self) -> &Scene {
        &self.content.scene
    }
    /// Flush any deferred single-model transforms into `scene.instances` and return `&Scene`.
    pub fn synced_scene(&mut self) -> &Scene {
        let c = &mut self.content;
        c.plan.sync_single_models_to_scene(&mut c.scene);
        &c.scene
    }
    pub fn animation(&mut self, anim: Armillary) {
        self.content.animation = Some(anim);
    }
    /// Replace lighting, analytic IBL, fog, sky, bloom, and tonemapping settings
    /// without recompiling shaders or rebuilding scene resources.
    ///
    /// # Errors
    /// Rejects invalid environment parameters or more than 128 dynamic lights.
    pub fn set_environment(&mut self, env: EnvironmentConfig) -> Result<()> {
        env.validate()?;
        if let Some(tex_idx) = env.hdr_env_texture {
            ensure!(
                tex_idx < self.content.scene.textures.len(),
                "invalid hdr_env_texture index"
            );
        }
        if let Some(mat_idx) = env.override_material {
            ensure!(
                mat_idx < self.content.scene.materials.len(),
                "invalid override_material index"
            );
        }
        let cleared_hdr = env.hdr_env_texture.is_none()
            && self.content.scene.environment.hdr_env_texture.is_some();
        if cleared_hdr {
            self.has_pmrem = false;
            self.gpu_probe_diffuse = false;
            self.env_bindings_dirty = true;
        }
        let plan_changed = env.active_layer_mask
            != self.content.scene.environment.active_layer_mask
            || env.override_material != self.content.scene.environment.override_material;
        let want_pmrem_bake = env.pmrem_bake;
        let pmrem_tex_idx = env.hdr_env_texture;
        self.content.scene.environment = env;
        if plan_changed {
            let c = &mut self.content;
            c.plan.sync_single_models_to_scene(&mut c.scene);
            c.plan = Plan::new(
                &c.scene,
                c.scene
                    .geometries
                    .iter()
                    .enumerate()
                    .map(|(i, g)| morph_expanded_bounds(g, c.scene.morph_targets_for(i)))
                    .collect(),
            );
            c.skins
                .flush_poses(&mut c.actors, &mut c.scene, &mut c.plan);
            c.skins.refresh_all_bounds(&c.actors, &mut c.plan);
            c.rebuild_mega(&self.device, &self.mega_layout);
        }
        if want_pmrem_bake {
            let hdr = if let Some(idx) = pmrem_tex_idx {
                HdrImage::from_scene_texture(&self.content.scene, idx)
            } else {
                generate_studio_hdr(128, 64)
            };
            let prefilter = hdr.build_pmrem_atlas(128, 64, PMREM_MIPS);
            self.set_ibl_prefilter(prefilter)?;
        }
        self.content.previous = None;
        Ok(())
    }
    /// Update positions of active scene lights from a flat `[x, y, z, ...]` slice with zero JSON.
    ///
    /// # Errors
    /// Rejects malformed lengths, out-of-range counts, or non-finite coordinates.
    pub fn set_light_positions(&mut self, positions: &[f32]) -> Result<()> {
        ensure!(
            positions.len().is_multiple_of(3),
            "light positions length must be a multiple of 3"
        );
        let count = positions.len() / 3;
        let active = self
            .content
            .scene
            .environment
            .lights
            .len()
            .min(crate::MAX_SCENE_LIGHTS);
        ensure!(
            count <= active,
            "light positions count ({count}) exceeds active lights ({active})"
        );
        ensure!(
            positions.iter().all(|v| v.is_finite()),
            "non-finite light position"
        );
        let lights = &mut self.content.scene.environment.lights;
        let mut changed = false;
        for (i, chunk) in positions.chunks_exact(3).enumerate() {
            let p = [chunk[0], chunk[1], chunk[2]];
            if lights[i].position.map(f32::to_bits) != p.map(f32::to_bits) {
                lights[i].position = p;
                changed = true;
            }
        }
        if changed {
            self.content.previous = None;
        }
        Ok(())
    }
    /// Upload a pre-integrated `SH9` diffuse + 5-mip split-sum `GGX` `PMREM` `RGBM` atlas
    /// for physically accurate image-based lighting.
    ///
    /// # Errors
    /// Rejects invalid PMREM atlas dimensions or mismatched `RGBA8` payload lengths.
    #[allow(clippy::needless_pass_by_value)]
    pub fn set_ibl_prefilter(&mut self, prefilter: IblPrefilter) -> Result<()> {
        let tex = &prefilter.pmrem_atlas;
        ensure!(
            (1..=4096).contains(&tex.width) && (1..=4096).contains(&tex.height),
            "invalid PMREM atlas dimensions"
        );
        let expected = usize::try_from(u64::from(tex.width) * u64::from(tex.height) * 4)
            .context("PMREM atlas size overflow")?;
        ensure!(
            tex.rgba.len() == expected,
            "invalid PMREM atlas byte length"
        );
        ensure!(prefilter.mip_count >= 1, "PMREM mip_count must be >= 1");
        let view = upload_rgbm_view(&self.device, &self.queue, tex);
        self.pmrem_tex = Some(view);
        self.ibl_sh9 = prefilter.sh9;
        self.pmrem_mip_count = prefilter.mip_count;
        self.pmrem_band_h = prefilter.base_height.max(1);
        self.has_pmrem = true;
        self.gpu_probe_diffuse = false;
        self.env_bindings_dirty = true;
        self.content.previous = None;
        Ok(())
    }
    /// Disable the active `PMREM` + `SH9` prefilter.
    pub fn clear_ibl_prefilter(&mut self) {
        self.pmrem_tex = None;
        self.ibl_sh9 = [[0.0; 3]; 9];
        self.has_pmrem = false;
        self.gpu_probe_diffuse = false;
        self.env_bindings_dirty = true;
        self.content.previous = None;
    }
    /// Compile and cache a `KSL` custom material shader pipeline in `slot` (`0..16`).
    ///
    /// # Errors
    /// Rejects out-of-range shader slots.
    #[allow(clippy::needless_pass_by_value)]
    pub fn set_custom_shader(&mut self, slot: usize, compiled: CompiledKslMaterial) -> Result<()> {
        ensure!(
            slot < MAX_CUSTOM_SHADERS as usize,
            "custom shader slot out of range (max {MAX_CUSTOM_SHADERS})"
        );
        if self.custom_shaders.len() <= slot {
            self.custom_shaders.resize_with(slot + 1, || None);
        }
        if self.custom_shaders[slot]
            .as_ref()
            .is_some_and(|existing| existing.hash == compiled.hash)
        {
            return Ok(());
        }
        let pipe = KslMaterialPipeline::new(&self.device, &compiled);
        self.custom_shaders[slot] = Some(pipe);
        self.content.previous = None;
        Ok(())
    }
    /// Remove any compiled `KSL` custom material shader bound to `slot`.
    pub fn clear_custom_shader(&mut self, slot: usize) {
        if let Some(entry) = self.custom_shaders.get_mut(slot) {
            *entry = None;
            self.content.previous = None;
        }
    }
    /// Compile and cache an unrestricted raw shader descriptor in `slot` (`0..128`).
    ///
    /// When `desc.wgsl` is `Some(src)`, compiles the native WGSL shader module and caches
    /// pipeline variants on demand. When `desc.wgsl` is `None` (GLSL-only), stores the
    /// descriptor cleanly without failing so scenes remain portable across backends.
    ///
    /// # Errors
    /// Rejects out-of-range slots or descriptors failing [`RawShaderDesc::validate`].
    pub fn set_raw_shader(&mut self, slot: usize, desc: RawShaderDesc) -> Result<()> {
        ensure!(
            slot < MAX_RAW_SHADERS,
            "raw shader slot out of range (max {MAX_RAW_SHADERS})"
        );
        desc.validate()?;
        if self.raw_shaders.len() <= slot {
            self.raw_shaders.resize_with(slot + 1, || None);
        }
        let hash = desc.source_hash();
        if let Some(existing) = &mut self.raw_shaders[slot]
            && existing.hash == hash
            && existing.desc.textures == desc.textures
            && existing.desc.wgsl.is_some() == desc.wgsl.is_some()
        {
            existing.update_uniforms(&self.queue, desc.uniforms);
            self.content.previous = None;
            return Ok(());
        }
        let entry = RawShaderEntry::new(&self.device, &self.queue, desc);
        self.raw_shaders[slot] = Some(entry);
        self.content.previous = None;
        Ok(())
    }
    /// Update named custom uniforms on an active raw shader slot and upload the packed
    /// 256-float uniform buffer to the GPU.
    ///
    /// # Errors
    /// Rejects out-of-range or empty slots, invalid uniform names, or non-finite values.
    pub fn set_raw_shader_uniforms(
        &mut self,
        slot: usize,
        uniforms: BTreeMap<String, UniformValue>,
    ) -> Result<()> {
        ensure!(
            slot < MAX_RAW_SHADERS,
            "raw shader slot out of range (max {MAX_RAW_SHADERS})"
        );
        for (name, val) in &uniforms {
            ensure!(
                !name.is_empty() && name.len() <= 64,
                "invalid raw shader uniform name"
            );
            val.validate()?;
        }
        let entry = self
            .raw_shaders
            .get_mut(slot)
            .and_then(Option::as_mut)
            .context("raw shader slot is empty")?;
        entry.update_uniforms(&self.queue, uniforms);
        self.content.previous = None;
        Ok(())
    }
    /// Remove any raw shader program bound to `slot`.
    pub fn clear_raw_shader(&mut self, slot: usize) {
        if let Some(entry) = self.raw_shaders.get_mut(slot) {
            *entry = None;
            self.content.previous = None;
        }
    }
    /// Pre-compile all active custom KSL, custom-state, and raw WGSL pipelines for the
    /// resident scene and return the number of pipelines compiled.
    ///
    /// # Errors
    /// Currently infallible once shaders are mounted.
    #[allow(clippy::too_many_lines)]
    pub fn prewarm_shaders(&mut self) -> Result<u32> {
        self.sync_env_and_shadow_bindings();
        self.sync_raw_shader_bindings();
        let mut compiled = 0_u32;
        let mat_count = self.content.scene.materials.len();
        let mut mat_has_skinned = vec![false; mat_count];
        let mut mat_has_regular = vec![false; mat_count];
        let mut mat_max_attrs = vec![0usize; mat_count];
        let mut mat_inst_mask = vec![0u8; mat_count];
        for inst in &self.content.scene.instances {
            let is_skin = self.content.skins.get(inst.geometry).is_some();
            if is_skin {
                mat_has_skinned[inst.material] = true;
            } else {
                mat_has_regular[inst.material] = true;
            }
            let attr_n = self
                .content
                .custom_attrs
                .get(inst.geometry)
                .map_or(0, Vec::len);
            mat_max_attrs[inst.material] = mat_max_attrs[inst.material].max(attr_n);
            mat_inst_mask[inst.material] |=
                custom_attr_instanced_mask(&self.content.scene, inst.geometry);
        }

        let mut warmed_raw = vec![false; self.raw_shaders.len()];
        let mut warmed_ksl = vec![false; self.custom_shaders.len()];
        for (mat_idx, m) in self.content.scene.materials.iter().enumerate() {
            let base_kind = if m.is_blended() {
                Kind::Blend
            } else {
                Kind::Solid
            };
            if let Some(slot) = m.raw_shader
                && let Some(entry) = self
                    .raw_shaders
                    .get_mut(slot as usize)
                    .and_then(Option::as_mut)
                && let Some(raw_gpu) = &mut entry.gpu
            {
                let state = PipelineStateKey::from_material(base_kind, m, true, true);
                let attr_count = u8::try_from(
                    entry
                        .desc
                        .custom_attrs
                        .len()
                        .max(mat_max_attrs[mat_idx])
                        .min(MAX_CUSTOM_VERTEX_ATTRS),
                )
                .unwrap_or(0);
                let inst_mask = mat_inst_mask[mat_idx];
                let use_skin = mat_has_skinned[mat_idx] && entry.desc.supports_skinning;
                let use_reg = mat_has_regular[mat_idx] || !use_skin;
                if use_reg {
                    let key = RawPipelineKey {
                        skinned: false,
                        custom_attrs: attr_count,
                        custom_attr_instanced: inst_mask,
                        state,
                    };
                    let (_, created) = raw_gpu.get_or_create(
                        &self.device,
                        &self.regular.raw_main,
                        self.color,
                        key,
                    );
                    compiled += u32::from(created);
                }
                if use_skin {
                    let key = RawPipelineKey {
                        skinned: true,
                        custom_attrs: attr_count.min(3),
                        custom_attr_instanced: inst_mask & 0x07,
                        state,
                    };
                    let (_, created) = raw_gpu.get_or_create(
                        &self.device,
                        &self.skinned.raw_main,
                        self.color,
                        key,
                    );
                    compiled += u32::from(created);
                }
                warmed_raw[slot as usize] = true;
                continue;
            }
            if let Some(slot) = m.custom_shader
                && let Some(ksl) = self
                    .custom_shaders
                    .get_mut(slot as usize)
                    .and_then(Option::as_mut)
            {
                if m.has_custom_pipeline_state() {
                    let state = PipelineStateKey::from_material(base_kind, m, true, true);
                    let (_, created) = ksl.get_custom(&self.device, &self.regular, state);
                    compiled += u32::from(created);
                } else if m.is_blended() {
                    if !ksl.is_blend_cached() {
                        let _ = ksl.blend(&self.device, &self.regular);
                        compiled += 1;
                    }
                } else if !ksl.is_solid_cached() {
                    let _ = ksl.solid(&self.device, &self.regular);
                    compiled += 1;
                }
                if ksl.has_vertex_offset && !ksl.is_shadow_cached() {
                    let _ = ksl.shadow(&self.device, &self.regular);
                    compiled += 1;
                }
                warmed_ksl[slot as usize] = true;
                continue;
            }
            if m.has_custom_pipeline_state() {
                let state = PipelineStateKey::from_material(base_kind, m, true, true);
                if mat_has_regular[mat_idx] || !mat_has_skinned[mat_idx] {
                    let (_, created) = self.regular.get_custom(&self.device, base_kind, state);
                    compiled += u32::from(created);
                }
                if mat_has_skinned[mat_idx] {
                    let (_, created) = self.skinned.get_custom(&self.device, base_kind, state);
                    compiled += u32::from(created);
                }
            }
        }

        // Also warm any mounted KSL or WGSL raw shaders not yet assigned to a material.
        for (slot, ksl_opt) in self.custom_shaders.iter().enumerate() {
            if !warmed_ksl[slot]
                && let Some(ksl) = ksl_opt
                && !ksl.is_solid_cached()
            {
                let _ = ksl.solid(&self.device, &self.regular);
                compiled += 1;
            }
        }
        let default_mat = Material::default();
        let default_state = PipelineStateKey::from_material(Kind::Solid, &default_mat, true, true);
        for (slot, raw_opt) in self.raw_shaders.iter_mut().enumerate() {
            if !warmed_raw[slot]
                && let Some(entry) = raw_opt
                && let Some(raw_gpu) = &mut entry.gpu
            {
                if raw_gpu.has_mesh_vertex() {
                    if raw_gpu.pipelines.is_empty() {
                        let attr_count = u8::try_from(
                            entry.desc.custom_attrs.len().min(MAX_CUSTOM_VERTEX_ATTRS),
                        )
                        .unwrap_or(0);
                        let use_skin = entry.desc.supports_skinning;
                        let pipe_layout = if use_skin {
                            &self.skinned.raw_main
                        } else {
                            &self.regular.raw_main
                        };
                        let key = RawPipelineKey {
                            skinned: use_skin,
                            custom_attrs: if use_skin {
                                attr_count.min(3)
                            } else {
                                attr_count
                            },
                            custom_attr_instanced: 0,
                            state: default_state,
                        };
                        let (_, created) =
                            raw_gpu.get_or_create(&self.device, pipe_layout, self.color, key);
                        compiled += u32::from(created);
                    }
                } else if raw_gpu.blit_pipelines.is_empty() {
                    let key = BlitPipelineKey {
                        format: self.post.format,
                        blend_mode: BlendMode::Opaque,
                        color_write: true,
                    };
                    let (_, created) =
                        raw_gpu.get_or_create_blit(&self.device, &self.regular.raw_main, key);
                    compiled += u32::from(created);
                }
            }
        }
        Ok(compiled)
    }
    /// Number of background shader compilations currently in flight (`0` on WebGPU since
    /// `create_render_pipeline` completes immediately).
    #[must_use]
    pub fn pending_shader_compiles(&mut self) -> u32 {
        0
    }
    /// Upload a volumetric [`Texture3D`] (`Data3DTexture`) and return its index.
    ///
    /// # Errors
    /// Rejects invalid dimensions or mismatched payload byte lengths.
    pub fn push_texture_3d(&mut self, tex: Texture3D) -> Result<usize> {
        let idx = self.content.scene.push_texture_3d(tex)?;
        self.content.surfaces.push_texture_3d(
            &self.device,
            &self.queue,
            &self.content.scene.textures_3d[idx],
        );
        self.mark_raw_bind_groups_dirty();
        self.content.previous = None;
        Ok(idx)
    }
    /// Attach or update a custom per-vertex `vec4` attribute buffer (`a_custom0..2`)
    /// on geometry `geom_idx`.
    ///
    /// # Errors
    /// Rejects invalid geometry indices, slots `>= 3`, mismatched vertex counts, or non-finite values.
    pub fn set_geometry_custom_attr(
        &mut self,
        geom_idx: usize,
        slot: usize,
        attr: CustomVertexAttr,
    ) -> Result<()> {
        let c = &mut self.content;
        c.scene.set_geometry_custom_attr(geom_idx, slot, attr)?;
        if c.custom_attrs.len() <= geom_idx {
            c.custom_attrs.resize_with(geom_idx + 1, Vec::new);
        }
        let scene_attrs = &c.scene.geometry_custom_attrs[geom_idx];
        let gpu_attrs = &mut c.custom_attrs[geom_idx];
        for (i, sa) in scene_attrs.iter().enumerate() {
            let bytes: &[u8] = bytemuck::cast_slice(&sa.data);
            if let Some(existing) = gpu_attrs.get(i)
                && existing.size() == bytes.len() as u64
            {
                if i == slot {
                    self.queue.write_buffer(existing, 0, bytes);
                }
            } else {
                let buf = self
                    .device
                    .create_buffer_init(&gpu::util::BufferInitDescriptor {
                        label: Some("custom vertex attr"),
                        contents: bytes,
                        usage: gpu::BufferUsages::VERTEX | gpu::BufferUsages::COPY_DST,
                    });
                if i < gpu_attrs.len() {
                    gpu_attrs[i] = buf;
                } else {
                    gpu_attrs.push(buf);
                }
            }
        }
        if !c.mega.batches.is_empty() {
            c.rebuild_mega(&self.device, &self.mega_layout);
        }
        c.previous = None;
        Ok(())
    }
    /// Update per-instance visibility, render-layer bitmask, and render-order state live.
    ///
    /// # Errors
    /// Rejects out-of-range instance indices.
    pub fn set_instance_state(&mut self, idx: usize, state: InstanceState) -> Result<()> {
        let c = &mut self.content;
        ensure!(idx < c.scene.instances.len(), "unknown instance index");
        let prev = c.scene.instance_state(idx);
        c.scene.set_instance_state(idx, state)?;
        if prev != state {
            let order_changed = prev.render_order != state.render_order;
            let custom_changed =
                (prev == InstanceState::default()) != (state == InstanceState::default());
            if order_changed || custom_changed || c.plan.single_opaque_info().is_some() {
                c.plan.sync_single_models_to_scene(&mut c.scene);
                c.plan = Plan::new(
                    &c.scene,
                    c.scene
                        .geometries
                        .iter()
                        .enumerate()
                        .map(|(i, g)| morph_expanded_bounds(g, c.scene.morph_targets_for(i)))
                        .collect(),
                );
                c.skins
                    .flush_poses(&mut c.actors, &mut c.scene, &mut c.plan);
                c.skins.refresh_all_bounds(&c.actors, &mut c.plan);
                c.rebuild_mega(&self.device, &self.mega_layout);
            }
            c.previous = None;
        }
        Ok(())
    }
    /// Update a material's live shader, pipeline state, and uniform parameters in place.
    ///
    /// # Errors
    /// Rejects invalid material handles or invalid material parameters.
    pub fn update_material_state(&mut self, mat_idx: usize, mat: Material) -> Result<()> {
        self.set_material(mat_idx, mat)
    }
    /// Compile and cache an optional `KSL` custom post-process shader, or clear when `None`.
    ///
    /// # Errors
    /// Currently infallible once validated by `KslGraph::compile_post`.
    pub fn set_post_shader(&mut self, compiled: Option<CompiledKslPost>) -> Result<()> {
        match compiled {
            None => {
                self.post_shader = None;
                self.content.previous = None;
            }
            Some(c) => {
                if self
                    .post_shader
                    .as_ref()
                    .is_some_and(|existing| existing.hash == c.hash)
                {
                    return Ok(());
                }
                let pipe = KslPostPipeline::new(&self.device, &self.post, &c);
                self.post_shader = Some(pipe);
                self.content.previous = None;
            }
        }
        Ok(())
    }
    /// Mount a native 3D Gaussian Splatting cloud for GPU `EWA` instanced rendering.
    ///
    /// # Errors
    /// Requires storage buffer support on the active GPU device.
    pub fn set_splats(&mut self, cloud: SplatCloud) -> Result<()> {
        ensure!(
            self.device.limits().max_storage_buffers_per_shader_stage >= 1,
            "GPU device does not support storage buffers required for 3D Gaussian splatting"
        );
        if cloud.is_empty() {
            self.splats = None;
            self.content.previous = None;
            return Ok(());
        }
        self.splats = Some(SplatGpuState::new(
            &self.device,
            &self.splat_pipeline.bind_layout,
            cloud,
        ));
        self.content.previous = None;
        Ok(())
    }
    /// Remove the active 3D Gaussian splat cloud.
    pub fn clear_splats(&mut self) {
        self.splats = None;
        self.content.previous = None;
    }
    /// Summary metadata for the currently mounted 3D Gaussian splat cloud, if any.
    #[must_use]
    pub fn splat_info(&self) -> Option<SplatInfo> {
        self.splats.as_ref().map(|s| s.cloud.info())
    }
    /// Upload a contiguous 32-byte instanced billboard particle batch into `slot`.
    /// Reuses existing GPU vertex buffer capacity when possible for zero per-frame allocations.
    ///
    /// # Errors
    /// Rejects out-of-range particle slots or batches exceeding the instance budget.
    pub fn set_particle_batch(
        &mut self,
        slot: usize,
        instances: &[ParticleInstance],
        additive: bool,
    ) -> Result<()> {
        ensure!(slot < MAX_PARTICLE_SLOTS, "particle slot out of range");
        ensure!(
            instances.len() <= MAX_PARTICLE_INSTANCES,
            "particle batch exceeds limit"
        );
        if self.particle_batches.len() <= slot {
            self.particle_batches.resize_with(slot + 1, || None);
        }
        if instances.is_empty() {
            if let Some(batch) = &mut self.particle_batches[slot] {
                batch.count = 0;
                batch.additive = additive;
            }
            return Ok(());
        }
        let count = u32::try_from(instances.len()).context("particle count exceeds u32")?;
        if let Some(batch) = &mut self.particle_batches[slot]
            && batch.capacity >= instances.len()
        {
            self.queue
                .write_buffer(&batch.buffer, 0, bytemuck::cast_slice(instances));
            batch.count = count;
            batch.additive = additive;
            return Ok(());
        }
        let capacity = instances
            .len()
            .next_power_of_two()
            .clamp(64, MAX_PARTICLE_INSTANCES);
        let mut usage = gpu::BufferUsages::VERTEX | gpu::BufferUsages::COPY_DST;
        if self.particle_compute.is_some() {
            usage |= gpu::BufferUsages::STORAGE;
        }
        let buffer = self.device.create_buffer(&gpu::BufferDescriptor {
            label: Some("particle instances"),
            size: (capacity * size_of::<ParticleInstance>()) as u64,
            usage,
            mapped_at_creation: false,
        });
        self.queue
            .write_buffer(&buffer, 0, bytemuck::cast_slice(instances));
        self.particle_batches[slot] = Some(ParticleBatch {
            buffer,
            capacity,
            count,
            additive,
            vel_buffer: None,
            compute_group: None,
        });
        Ok(())
    }
    /// Upload per-particle `[vx, vy, vz, damping]` velocities for GPU compute stepping in `slot`.
    ///
    /// # Errors
    /// Rejects uninitialized slots, oversized arrays, or devices without compute support.
    pub fn set_particle_velocities(&mut self, slot: usize, velocities: &[[f32; 4]]) -> Result<()> {
        let compute = self
            .particle_compute
            .as_ref()
            .context("compute shaders unavailable on this GPU device")?;
        let sim_buf = self
            .particle_sim_buf
            .as_ref()
            .context("particle sim uniform unavailable")?;
        let batch = self
            .particle_batches
            .get_mut(slot)
            .and_then(Option::as_mut)
            .context("particle slot not initialized")?;
        ensure!(
            velocities.len() <= batch.capacity,
            "velocity count exceeds particle batch capacity"
        );
        if batch.vel_buffer.is_none() {
            let vel_buffer = self.device.create_buffer(&gpu::BufferDescriptor {
                label: Some("particle velocities"),
                size: (batch.capacity * size_of::<[f32; 4]>()) as u64,
                usage: gpu::BufferUsages::STORAGE | gpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            let group = bind(
                &self.device,
                &compute.bind_layout,
                &[
                    sim_buf.as_entire_binding(),
                    batch.buffer.as_entire_binding(),
                    vel_buffer.as_entire_binding(),
                ],
            );
            batch.vel_buffer = Some(vel_buffer);
            batch.compute_group = Some(group);
        }
        if let Some(vel_buf) = &batch.vel_buffer
            && !velocities.is_empty()
        {
            self.queue
                .write_buffer(vel_buf, 0, bytemuck::cast_slice(velocities));
        }
        Ok(())
    }
    /// Advance GPU-resident particles in `slot` directly on the GPU via WebGPU compute.
    ///
    /// # Errors
    /// Rejects uninitialized slots, non-finite parameters, or devices without compute support.
    #[allow(clippy::cast_precision_loss)]
    pub fn step_gpu_particles(
        &mut self,
        slot: usize,
        dt: f32,
        gravity: Vec3,
        floor_y: f32,
        bounce: f32,
    ) -> Result<()> {
        ensure!(
            dt.is_finite()
                && dt >= 0.0
                && gravity.is_finite()
                && floor_y.is_finite()
                && bounce.is_finite(),
            "invalid GPU particle step parameters"
        );
        let compute = self
            .particle_compute
            .as_ref()
            .context("compute shaders unavailable on this GPU device")?;
        let sim_buf = self
            .particle_sim_buf
            .as_ref()
            .context("particle sim uniform unavailable")?;
        let batch = self
            .particle_batches
            .get_mut(slot)
            .and_then(Option::as_mut)
            .context("particle slot not initialized")?;
        if batch.count == 0 {
            return Ok(());
        }
        if batch.compute_group.is_none() {
            let vel_buffer = self.device.create_buffer(&gpu::BufferDescriptor {
                label: Some("particle velocities"),
                size: (batch.capacity * size_of::<[f32; 4]>()) as u64,
                usage: gpu::BufferUsages::STORAGE | gpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            let group = bind(
                &self.device,
                &compute.bind_layout,
                &[
                    sim_buf.as_entire_binding(),
                    batch.buffer.as_entire_binding(),
                    vel_buffer.as_entire_binding(),
                ],
            );
            batch.vel_buffer = Some(vel_buffer);
            batch.compute_group = Some(group);
        }
        let params = ParticleSimParams {
            gravity_dt: [gravity.x, gravity.y, gravity.z, dt],
            floor_bounce_count: [floor_y, bounce.clamp(0.0, 1.0), batch.count as f32, 0.0],
        };
        self.queue
            .write_buffer(sim_buf, 0, bytemuck::bytes_of(&params));
        let mut encoder = self
            .device
            .create_command_encoder(&gpu::CommandEncoderDescriptor {
                label: Some("particle compute"),
            });
        if let Some(group) = &batch.compute_group {
            let mut cpass = encoder.begin_compute_pass(&gpu::ComputePassDescriptor {
                label: Some("step particles"),
                timestamp_writes: None,
            });
            cpass.set_pipeline(compute.get(&self.device));
            cpass.set_bind_group(0, group, &[]);
            cpass.dispatch_workgroups(batch.count.div_ceil(64), 1, 1);
        }
        self.queue.submit([encoder.finish()]);
        Ok(())
    }
    /// Remove all active GPU instanced particle batches.
    pub fn clear_particle_batches(&mut self) {
        self.particle_batches.clear();
    }
    /// Upload a contiguous 28-byte line-list vertex batch into `slot`.
    /// Reuses existing GPU vertex buffer capacity when possible.
    ///
    /// # Errors
    /// Rejects out-of-range line slots or batches exceeding the vertex budget.
    pub fn set_line_batch(&mut self, slot: usize, vertices: &[LineVertex]) -> Result<()> {
        ensure!(slot < MAX_LINE_SLOTS, "line slot out of range");
        ensure!(
            vertices.len() <= MAX_LINE_VERTICES,
            "line batch exceeds limit"
        );
        if self.line_batches.len() <= slot {
            self.line_batches.resize_with(slot + 1, || None);
        }
        let even_len = vertices.len() & !1;
        if even_len == 0 {
            if let Some(batch) = &mut self.line_batches[slot] {
                batch.count = 0;
            }
            return Ok(());
        }
        let slice = &vertices[..even_len];
        let count = u32::try_from(even_len).context("line vertex count exceeds u32")?;
        if let Some(batch) = &mut self.line_batches[slot]
            && batch.capacity >= even_len
        {
            self.queue
                .write_buffer(&batch.buffer, 0, bytemuck::cast_slice(slice));
            batch.count = count;
            return Ok(());
        }
        let capacity = even_len.next_power_of_two().clamp(64, MAX_LINE_VERTICES);
        let buffer = self.device.create_buffer(&gpu::BufferDescriptor {
            label: Some("line vertices"),
            size: (capacity * size_of::<LineVertex>()) as u64,
            usage: gpu::BufferUsages::VERTEX | gpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        self.queue
            .write_buffer(&buffer, 0, bytemuck::cast_slice(slice));
        self.line_batches[slot] = Some(LineBatch {
            buffer,
            capacity,
            count,
        });
        Ok(())
    }
    /// Remove all active GPU line batches.
    pub fn clear_line_batches(&mut self) {
        self.line_batches.clear();
    }
    /// Upload a contiguous 48-byte camera-facing textured billboard sprite batch into `slot`.
    /// When `texture` is `None`, binds the built-in 1x1 white texture.
    ///
    /// # Errors
    /// Rejects out-of-range sprite slots, invalid texture indices, or oversized batches.
    pub fn set_sprite_batch(
        &mut self,
        slot: usize,
        sprites: &[SpriteInstance],
        texture: Option<usize>,
    ) -> Result<()> {
        ensure!(slot < MAX_SPRITE_SLOTS, "sprite slot out of range");
        ensure!(
            sprites.len() <= MAX_SPRITE_INSTANCES,
            "sprite batch exceeds limit"
        );
        if let Some(tex_idx) = texture {
            ensure!(
                tex_idx < self.content.scene.textures.len(),
                "sprite texture out of range"
            );
            self.content.surfaces.ensure_sprite_group(
                &self.device,
                &self.queue,
                &self.mat_layout,
                &self.content.scene,
                tex_idx,
            );
        }
        if self.sprite_batches.len() <= slot {
            self.sprite_batches.resize_with(slot + 1, || None);
        }
        if sprites.is_empty() {
            if let Some(batch) = &mut self.sprite_batches[slot] {
                batch.count = 0;
                batch.texture = texture;
            }
            return Ok(());
        }
        let count = u32::try_from(sprites.len()).context("sprite count exceeds u32")?;
        if let Some(batch) = &mut self.sprite_batches[slot]
            && batch.capacity >= sprites.len()
        {
            self.queue
                .write_buffer(&batch.buffer, 0, bytemuck::cast_slice(sprites));
            batch.count = count;
            batch.texture = texture;
            return Ok(());
        }
        let capacity = sprites
            .len()
            .next_power_of_two()
            .clamp(64, MAX_SPRITE_INSTANCES);
        let buffer = self.device.create_buffer(&gpu::BufferDescriptor {
            label: Some("sprite instances"),
            size: (capacity * size_of::<SpriteInstance>()) as u64,
            usage: gpu::BufferUsages::VERTEX | gpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        self.queue
            .write_buffer(&buffer, 0, bytemuck::cast_slice(sprites));
        self.sprite_batches[slot] = Some(SpriteBatch {
            buffer,
            capacity,
            count,
            texture,
        });
        Ok(())
    }
    /// Remove all active GPU sprite batches.
    pub fn clear_sprite_batches(&mut self) {
        self.sprite_batches.clear();
    }
    /// Append a new RGBA8 texture and its sampler metadata to the resident scene and return its index.
    ///
    /// # Errors
    /// Rejects dimensions outside `1..=4096` or mismatched `RGBA8` byte lengths.
    pub fn add_texture(&mut self, texture: Texture, sampler: TextureSampler) -> Result<usize> {
        ensure!(
            (1..=4096).contains(&texture.width) && (1..=4096).contains(&texture.height),
            "invalid texture dimensions"
        );
        let expected = usize::try_from(u64::from(texture.width) * u64::from(texture.height) * 4)
            .context("texture size overflow")?;
        ensure!(
            texture.rgba.len() == expected,
            "invalid RGBA texture length"
        );
        let index = self
            .content
            .scene
            .push_texture_with_sampler(texture, sampler);
        self.content.surfaces.push_texture_slot();
        self.content.previous = None;
        Ok(index)
    }
    /// Update an existing texture in place via `write_texture` when dimensions match, or recreate
    /// its GPU texture and dependent bind groups when resized.
    ///
    /// # Errors
    /// Rejects unknown texture indices, dimensions outside `1..=4096`, or mismatched `RGBA8` lengths.
    pub fn update_texture(
        &mut self,
        index: usize,
        width: u32,
        height: u32,
        rgba: Vec<u8>,
    ) -> Result<()> {
        let c = &mut self.content;
        c.scene.update_texture(index, width, height, rgba)?;
        let recreated =
            c.surfaces
                .update_texture(&self.device, &self.queue, &self.mat_layout, &c.scene, index);
        if recreated {
            if c.scene.environment.hdr_env_texture == Some(index) {
                self.env_bindings_dirty = true;
            }
            self.mark_raw_bind_groups_dirty();
        }
        self.content.previous = None;
        Ok(())
    }
    /// Decode a Khronos `KTX2` texture buffer, upload native GPU-compressed mip levels
    /// (`BC1`, `BC3`, `BC7`, `ETC2`, `ASTC 4x4`) when supported (falling back transparently
    /// to `RGBA8`), and return the newly allocated scene texture ID.
    ///
    /// # Errors
    /// Rejects invalid `KTX2` headers, unsupported formats, truncated mip payloads, or
    /// dimensions outside `1..=4096`.
    pub fn upload_ktx2(&mut self, bytes: &[u8]) -> Result<usize> {
        let dec = crate::ktx2::decode_ktx2_lazy(bytes)?;
        let id = self
            .content
            .scene
            .push_compressed_texture(dec.texture, dec.fallback_rgba)?;
        self.content.surfaces.push_texture_slot();
        self.content.surfaces.upload_compressed_slot(
            &self.device,
            &self.queue,
            &self.content.scene,
            id,
        );
        self.mark_raw_bind_groups_dirty();
        self.content.previous = None;
        Ok(id)
    }
    /// Allocate an offscreen user render target with optional readable `R32Float` depth and
    /// return its handle ID (`0..32`).
    ///
    /// # Errors
    /// Rejects invalid dimensions or exceeding [`MAX_USER_RENDER_TARGETS`].
    #[allow(clippy::needless_pass_by_value)]
    pub fn create_render_target(&mut self, desc: RenderTargetDesc) -> Result<usize> {
        let rt = UserRenderTarget::new(&self.device, &desc, &self.depth_resolve_layout)?;
        let id = if let Some(slot) = self.user_targets.iter().position(Option::is_none) {
            self.user_targets[slot] = Some(rt);
            slot
        } else {
            ensure!(
                self.user_targets.len() < MAX_USER_RENDER_TARGETS,
                "user render target limit reached (max {MAX_USER_RENDER_TARGETS})"
            );
            let slot = self.user_targets.len();
            self.user_targets.push(Some(rt));
            slot
        };
        self.mark_raw_bind_groups_dirty();
        Ok(id)
    }
    /// Destroy a previously allocated user render target slot, freeing its GPU textures.
    pub fn destroy_render_target(&mut self, id: usize) {
        if let Some(slot) = self.user_targets.get_mut(id)
            && slot.is_some()
        {
            *slot = None;
            self.mark_raw_bind_groups_dirty();
        }
    }
    /// Execute a composable multi-pass [`RenderGraphCommand`] (target allocation/destruction,
    /// layer/material-filtered scene geometry passes, and fullscreen `WGSL` post/blit passes).
    ///
    /// # Errors
    /// Rejects invalid descriptors, unknown target IDs, empty or non-`WGSL` raw shader slots,
    /// missing `screen_out` when targeting the screen, or read/write target aliasing.
    #[allow(clippy::needless_pass_by_value)]
    pub fn execute_render_graph(
        &mut self,
        cmd: RenderGraphCommand,
        screen_out: Option<&gpu::TextureView>,
    ) -> Result<RenderGraphReceipt> {
        let mut receipt = RenderGraphReceipt::default();
        self.execute_render_graph_cmd(&cmd, screen_out, None, None, &mut receipt)?;
        Ok(receipt)
    }
    #[allow(clippy::too_many_lines)]
    fn execute_render_graph_cmd(
        &mut self,
        cmd: &RenderGraphCommand,
        screen_out: Option<&gpu::TextureView>,
        override_seconds: Option<f32>,
        override_view: Option<[f32; 19]>,
        receipt: &mut RenderGraphReceipt,
    ) -> Result<()> {
        match cmd {
            RenderGraphCommand::CreateTarget(desc) => {
                let id = self.create_render_target(desc.clone())?;
                receipt.created_targets.push(id);
            }
            RenderGraphCommand::ResizeTarget { id, width, height } => {
                let mut desc = self
                    .user_targets
                    .get(*id)
                    .and_then(Option::as_ref)
                    .context("unknown render target id")?
                    .desc
                    .clone();
                desc.width = *width;
                desc.height = *height;
                desc.validate()?;
                let replacement =
                    UserRenderTarget::new(&self.device, &desc, &self.depth_resolve_layout)?;
                self.user_targets[*id] = Some(replacement);
                self.mark_raw_bind_groups_dirty();
            }
            RenderGraphCommand::DestroyTarget { id } => {
                self.destroy_render_target(*id);
            }
            RenderGraphCommand::GenerateMipmap { target, attachment } => {
                let rt = self
                    .user_targets
                    .get(*target)
                    .and_then(Option::as_ref)
                    .context("unknown render target id")?;
                if let Some(att) = *attachment {
                    ensure!(
                        att <= rt.extra_color_views.len(),
                        "render target attachment out of range"
                    );
                }
            }
            RenderGraphCommand::ReadPixels {
                target,
                attachment,
                x,
                y,
                width,
                height,
            } => {
                let pixels = self.read_render_target_pixels(
                    *target,
                    attachment.unwrap_or(0),
                    *x,
                    *y,
                    *width,
                    *height,
                )?;
                receipt.read_pixels.push(pixels);
            }
            RenderGraphCommand::RenderPass(desc) => {
                if override_seconds.is_some() || override_view.is_some() {
                    let mut patched = (**desc).clone();
                    if let Some(sec) = override_seconds {
                        patched.seconds = sec;
                    }
                    if let Some(v) = override_view {
                        patched.view = Some(v);
                    }
                    self.execute_render_pass(&patched, screen_out)?;
                } else {
                    self.execute_render_pass(desc, screen_out)?;
                }
                receipt.passes_executed += 1;
            }
            RenderGraphCommand::BlitPostPass(desc) => {
                self.execute_blit_post_pass(desc, screen_out)?;
                receipt.passes_executed += 1;
            }
            RenderGraphCommand::Execute { commands } => {
                for sub in commands {
                    self.execute_render_graph_cmd(
                        sub,
                        screen_out,
                        override_seconds,
                        override_view,
                        receipt,
                    )?;
                }
            }
            RenderGraphCommand::DefineGraph { id, commands } => {
                ensure!(
                    *id < MAX_SAVED_RENDER_GRAPHS,
                    "render graph id out of range (max {MAX_SAVED_RENDER_GRAPHS})"
                );
                self.saved_graphs[*id] = Some(commands.clone());
            }
            RenderGraphCommand::RunGraph { id, seconds, view } => {
                ensure!(
                    *id < MAX_SAVED_RENDER_GRAPHS,
                    "render graph id out of range (max {MAX_SAVED_RENDER_GRAPHS})"
                );
                if let Some(sec) = *seconds {
                    ensure!(sec.is_finite(), "non-finite run_graph seconds");
                }
                if let Some(v) = *view {
                    ensure!(v.iter().all(|x| x.is_finite()), "non-finite run_graph view");
                }
                let saved = self.saved_graphs[*id]
                    .take()
                    .ok_or_else(|| anyhow::anyhow!("render graph id {id} is not defined"))?;
                let mut run_res = Ok(());
                for sub in &saved {
                    run_res = self.execute_render_graph_cmd(
                        sub,
                        screen_out,
                        (*seconds).or(override_seconds),
                        (*view).or(override_view),
                        receipt,
                    );
                    if run_res.is_err() {
                        break;
                    }
                }
                self.saved_graphs[*id] = Some(saved);
                run_res?;
            }
        }
        Ok(())
    }
    #[allow(clippy::too_many_lines)]
    fn read_render_target_pixels(
        &self,
        target: Option<usize>,
        attachment: usize,
        x: u32,
        y: u32,
        width: u32,
        height: u32,
    ) -> Result<Vec<u8>> {
        let px_count = (width as usize).saturating_mul(height as usize);
        ensure!(
            width > 0 && height > 0 && px_count <= MAX_READ_PIXELS as usize,
            "read_pixels region invalid or exceeds {MAX_READ_PIXELS} pixels"
        );
        let Some(rt_id) = target else {
            return Ok(vec![0u8; px_count * 4]);
        };
        let rt = self
            .user_targets
            .get(rt_id)
            .and_then(Option::as_ref)
            .context("unknown render target id")?;
        ensure!(
            x.saturating_add(width) <= rt.width && y.saturating_add(height) <= rt.height,
            "read_pixels rectangle exceeds render target bounds"
        );
        ensure!(
            attachment <= rt.extra_color_texs.len(),
            "read_pixels attachment index out of range"
        );
        #[cfg(not(target_arch = "wasm32"))]
        {
            let tex = if attachment == 0 {
                &rt.color_tex
            } else {
                &rt.extra_color_texs[attachment - 1]
            };
            let tex_fmt = tex.format();
            let bpp: u32 = match tex_fmt {
                Format::R8Unorm => 1,
                Format::R16Float => 2,
                Format::Rgba8Unorm | Format::Rgba8UnormSrgb | Format::Rg16Float => 4,
                Format::Rgba16Float | Format::Rg32Float => 8,
                Format::Rgba32Float | Format::Rgba32Uint => 16,
                _ => return Ok(vec![0u8; px_count * 4]),
            };
            let row_bytes = width * bpp;
            let stride = row_bytes.next_multiple_of(gpu::COPY_BYTES_PER_ROW_ALIGNMENT);
            let buf = self.device.create_buffer(&gpu::BufferDescriptor {
                label: Some("read_pixels_staging"),
                size: u64::from(stride) * u64::from(height),
                usage: gpu::BufferUsages::COPY_DST | gpu::BufferUsages::MAP_READ,
                mapped_at_creation: false,
            });
            let mut encoder = self
                .device
                .create_command_encoder(&gpu::CommandEncoderDescriptor {
                    label: Some("read_pixels_copy"),
                });
            let mut src = tex.as_image_copy();
            src.origin = gpu::Origin3d { x, y, z: 0 };
            encoder.copy_texture_to_buffer(
                src,
                gpu::TexelCopyBufferInfo {
                    buffer: &buf,
                    layout: gpu::TexelCopyBufferLayout {
                        offset: 0,
                        bytes_per_row: Some(stride),
                        rows_per_image: None,
                    },
                },
                gpu::Extent3d {
                    width,
                    height,
                    depth_or_array_layers: 1,
                },
            );
            self.queue.submit([encoder.finish()]);
            let (tx, rx) = std::sync::mpsc::channel();
            buf.slice(..).map_async(gpu::MapMode::Read, move |r| {
                let _ = tx.send(r);
            });
            self.device.poll(gpu::PollType::wait_indefinitely())?;
            rx.recv()??;
            let mapped = buf.slice(..).get_mapped_range()?;
            let mut out = Vec::with_capacity(px_count * 4);
            for row in mapped.chunks_exact(stride as usize) {
                let row = &row[..row_bytes as usize];
                match tex_fmt {
                    Format::Rgba8Unorm | Format::Rgba8UnormSrgb => out.extend_from_slice(row),
                    Format::R8Unorm => {
                        for &red in row {
                            out.extend_from_slice(&[red, 0, 0, 255]);
                        }
                    }
                    _ => {
                        for px in row.chunks_exact(bpp as usize) {
                            let red = px.first().copied().unwrap_or(0);
                            let green = px.get(1).copied().unwrap_or(0);
                            let blue = px.get(2).copied().unwrap_or(0);
                            let alpha = px.get(3).copied().unwrap_or(255);
                            out.extend_from_slice(&[red, green, blue, alpha]);
                        }
                    }
                }
            }
            Ok(out)
        }
        #[cfg(target_arch = "wasm32")]
        {
            Ok(vec![0u8; px_count * 4])
        }
    }
    fn execute_render_pass(
        &mut self,
        desc: &RenderPassDesc,
        screen_out: Option<&gpu::TextureView>,
    ) -> Result<()> {
        desc.validate()?;
        if let Some(mat_idx) = desc.override_material {
            ensure!(
                mat_idx < self.content.scene.materials.len(),
                "override_material index out of range"
            );
        }
        let parsed_view = match desc.view {
            Some(v) => {
                let vp = Mat4::from_cols_slice(&v[..16]);
                let eye = Vec3::new(v[16], v[17], v[18]);
                Some(View::new(vp, eye)?)
            }
            None => None,
        };
        let (target_size, target_srgb) = if let Some(id) = desc.target {
            let rt = self
                .user_targets
                .get(id)
                .and_then(Option::as_ref)
                .context("unknown render target id")?;
            ([rt.width, rt.height], rt.format.is_srgb())
        } else {
            ensure!(
                screen_out.is_some(),
                "RenderPass targeting screen requires screen_out TextureView"
            );
            (self.targets.size, self.srgb)
        };
        let prev_layer_mask = self.content.scene.environment.active_layer_mask;
        let prev_override_mat = self.content.scene.environment.override_material;
        if let Some(mask) = desc.layer_mask {
            self.content.scene.environment.active_layer_mask = mask;
        }
        if let Some(mat) = desc.override_material {
            self.content.scene.environment.override_material = Some(mat);
        }
        let res =
            self.execute_render_pass_inner(desc, parsed_view, target_size, target_srgb, screen_out);
        self.content.scene.environment.active_layer_mask = prev_layer_mask;
        self.content.scene.environment.override_material = prev_override_mat;
        res
    }
    #[allow(clippy::too_many_lines)]
    fn execute_render_pass_inner(
        &mut self,
        desc: &RenderPassDesc,
        parsed_view: Option<View>,
        target_size: [u32; 2],
        target_srgb: bool,
        screen_out: Option<&gpu::TextureView>,
    ) -> Result<()> {
        self.sync_env_and_shadow_bindings();
        let camera = Camera {
            light: desc.light,
            wireframe: desc.wireframe,
            ..Camera::default()
        };
        let hdr_mode = self.active_hdr_mode();
        let shadow_size = self.shadow_size;
        let has_custom_post = self.post_shader.is_some();
        let has_raw = self.has_any_raw_shader();
        let has_custom = self.has_any_custom_shader();
        self.last_seconds = desc.seconds;
        let force_main;
        let need_shadow;
        {
            let c = &mut self.content;
            c.plan.sync_single_models_to_scene(&mut c.scene);
            c.skins
                .flush_poses(&mut c.actors, &mut c.scene, &mut c.plan);
            c.mega.sync_poses(&self.queue, &c.scene);
            force_main = c.scene.environment.fog_mode != FogMode::None
                || !c.scene.environment.clip_planes.is_empty()
                || has_raw
                || has_custom;
            let mut frame = Frame::new(
                Camera {
                    yaw: camera.yaw + c.scene.front_yaw,
                    ..camera
                },
                c.extent,
                target_size,
                target_srgb,
            );
            if let Some(view) = parsed_view {
                frame.view_proj = view.view_projection().to_cols_array_2d();
                frame.eye[..3].copy_from_slice(&view.eye().to_array());
            }
            let (shadow_light_idx, has_shadow_light) = apply_shadow_projection(
                &c.scene.environment,
                c.extent,
                camera.wireframe,
                shadow_size,
                &mut frame,
            );
            let vp = Mat4::from_cols_array_2d(&frame.view_proj);
            let eye = Vec3::new(frame.eye[0], frame.eye[1], frame.eye[2]);
            c.plan
                .collect_with_options(&c.scene, vp, eye, &[], camera.light == 3 || force_main);
            let has_any_lit = c.plan.has_lit
                || (c.scene.environment.active_layer_mask == u32::MAX
                    && c.scene.environment.override_material.is_none()
                    && c.mega.batches.iter().any(|b| b.has_lit));
            let shadow_requested =
                !camera.wireframe && (camera.light == 3 || (has_shadow_light && has_any_lit));
            let allow_shadow_pass = c.scene.environment.shadow_auto_update
                || c.scene.environment.shadow_needs_update
                || !self.shadow_populated;
            need_shadow = shadow_requested && allow_shadow_pass;
            let inv = vp.inverse();
            let inv_mat = if inv.is_finite() { inv } else { Mat4::IDENTITY };
            let (_, cam_up, cam_fwd) = camera_basis(inv_mat);
            let view_mat = Mat4::look_to_rh(eye, cam_fwd, cam_up);
            let proj_mat = vp * view_mat.inverse();
            let env_block = EnvBlock::from_env(
                &c.scene.environment,
                vp,
                &EnvPackOpts {
                    has_bloom_tex: false,
                    has_depth_tex: false,
                    hdr_mode,
                    shadow_light_idx,
                    shadow_map_size: shadow_size,
                    time_sec: desc.seconds,
                    has_custom_post,
                    csm_vp: [Mat4::IDENTITY.to_cols_array_2d(); 3],
                    csm_splits: [0.0, 0.0, 0.0, 1.0],
                    point_shadow_pos_range: [0.0, 0.0, 0.0, 10.0],
                    point_shadow_idx: -1.0,
                    point_shadow_near: 0.05,
                    sh9: self.ibl_sh9,
                    pmrem_mip_count: self.pmrem_mip_count,
                    pmrem_band_h: self.pmrem_band_h,
                    pmrem_active: self.has_pmrem,
                    gpu_probe_diffuse: self.gpu_probe_diffuse,
                },
            );
            let cluster = LightCluster::from_env(&c.scene.environment, view_mat, proj_mat);
            self.queue
                .write_buffer(&self.frame, 0, bytemuck::bytes_of(&frame));
            self.queue
                .write_buffer(&self.env_buf, 0, bytemuck::bytes_of(&env_block));
            self.queue
                .write_buffer(&self.cluster_buf, 0, bytemuck::bytes_of(&cluster));
            if c.plan.need_poses {
                self.queue
                    .write_buffer(&c.poses, 0, bytemuck::cast_slice(&c.plan.poses));
            }
            let skin_cam = if force_main {
                Camera { light: 3, ..camera }
            } else {
                camera
            };
            c.skins.upload_visible(
                &self.queue,
                &c.actors,
                &c.scene,
                &c.meshes,
                &c.morphs,
                &c.plan,
                skin_cam,
                vp,
                need_shadow,
            );
            if let Some(splats) = &mut self.splats {
                splats.update_for_camera(
                    &self.device,
                    &self.queue,
                    &self.splat_pipeline.bind_layout,
                    vp,
                    eye,
                    target_size,
                );
            }
            c.previous = None;
        }
        self.sync_raw_shader_bindings();
        if let Some(id) = desc.target
            && let Some(rt) = self.user_targets.get_mut(id).and_then(Option::as_mut)
        {
            rt.ensure_copy_group(
                &self.device,
                self.post.copy_bind_layout(),
                &self.refraction_sampler,
            );
        }
        let screen_copy_group = desc.target.is_none().then(|| {
            bind(
                &self.device,
                self.post.copy_bind_layout(),
                &[
                    Binding::TextureView(&self.targets.resolved),
                    Binding::Sampler(&self.refraction_sampler),
                ],
            )
        });
        let mut encoder = self
            .device
            .create_command_encoder(&gpu::CommandEncoderDescriptor {
                label: Some("render_graph_pass"),
            });
        if need_shadow {
            let mut spass = encoder.begin_render_pass(&gpu::RenderPassDescriptor {
                label: Some("render_graph shadow"),
                color_attachments: &[],
                depth_stencil_attachment: Some(gpu::RenderPassDepthStencilAttachment {
                    view: &self.shadow_map,
                    depth_ops: Some(gpu::Operations {
                        load: gpu::LoadOp::Clear(1.0),
                        store: gpu::StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                ..Default::default()
            });
            spass.set_bind_group(2, &self.shadow_pass_env_group, &[]);
            draw_mesh_batches(
                &self.device,
                &mut spass,
                &self.content,
                &mut self.regular,
                &mut self.skinned,
                &mut self.custom_shaders,
                &mut self.raw_shaders,
                &self.camera,
                camera,
                true,
                force_main,
                BatchFilter::Shadow,
                None,
                false,
            );
            draw_mega_batches(
                &self.device,
                &mut spass,
                &self.content,
                &self.regular,
                &self.camera,
                true,
                None,
            );
        }
        {
            let (msaa_view, resolve_view, depth_view, color_load) = if let Some(id) = desc.target {
                let rt = self.user_targets[id]
                    .as_ref()
                    .context("unknown render target id")?;
                let resolve = rt.scratch_resolved_view.as_ref().unwrap_or(&rt.color_view);
                let load = desc.clear_color.map_or(gpu::LoadOp::Load, |c| {
                    gpu::LoadOp::Clear(gpu::Color {
                        r: f64::from(c[0]),
                        g: f64::from(c[1]),
                        b: f64::from(c[2]),
                        a: f64::from(c[3]),
                    })
                });
                (&rt.msaa_view, resolve, &rt.depth_msaa_view, load)
            } else {
                let load =
                    desc.clear_color
                        .map_or(gpu::LoadOp::Clear(gpu::Color::TRANSPARENT), |c| {
                            gpu::LoadOp::Clear(gpu::Color {
                                r: f64::from(c[0]),
                                g: f64::from(c[1]),
                                b: f64::from(c[2]),
                                a: f64::from(c[3]),
                            })
                        });
                (
                    &self.targets.msaa,
                    &self.targets.resolved,
                    &self.targets.depth,
                    load,
                )
            };
            let depth_load = desc
                .clear_depth
                .map_or(gpu::LoadOp::Load, gpu::LoadOp::Clear);
            let color_attach = [Some(gpu::RenderPassColorAttachment {
                view: msaa_view,
                depth_slice: None,
                resolve_target: Some(resolve_view),
                ops: gpu::Operations {
                    load: color_load,
                    store: gpu::StoreOp::Store,
                },
            })];
            let mut pass = encoder.begin_render_pass(&gpu::RenderPassDescriptor {
                label: Some("render_graph geometry"),
                color_attachments: &color_attach,
                depth_stencil_attachment: Some(gpu::RenderPassDepthStencilAttachment {
                    view: depth_view,
                    depth_ops: Some(gpu::Operations {
                        load: depth_load,
                        store: gpu::StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                ..Default::default()
            });
            #[allow(clippy::cast_precision_loss)]
            if let Some([vx, vy, vw, vh]) = desc.viewport {
                let vw = vw.min(target_size[0].saturating_sub(vx)).max(1);
                let vh = vh.min(target_size[1].saturating_sub(vy)).max(1);
                pass.set_viewport(vx as f32, vy as f32, vw as f32, vh as f32, 0.0, 1.0);
            }
            if let Some([sx, sy, sw, sh]) = desc.scissor {
                let sw = sw.min(target_size[0].saturating_sub(sx));
                let sh = sh.min(target_size[1].saturating_sub(sy));
                if sw > 0 && sh > 0 {
                    pass.set_scissor_rect(sx, sy, sw, sh);
                }
            }
            pass.set_bind_group(2, &self.shadow_group, &[]);
            draw_mesh_batches(
                &self.device,
                &mut pass,
                &self.content,
                &mut self.regular,
                &mut self.skinned,
                &mut self.custom_shaders,
                &mut self.raw_shaders,
                &self.camera,
                camera,
                false,
                force_main,
                BatchFilter::All,
                None,
                false,
            );
            if !camera.wireframe {
                draw_mega_batches(
                    &self.device,
                    &mut pass,
                    &self.content,
                    &self.regular,
                    &self.camera,
                    false,
                    None,
                );
            }
            if (desc.layer_mask.unwrap_or(u32::MAX) & 1) != 0 {
                draw_lines(
                    &self.device,
                    &mut pass,
                    &self.regular,
                    &self.camera,
                    &self.empty_group,
                    &self.shadow_group,
                    &self.line_batches,
                );
                draw_sprites(
                    &self.device,
                    &mut pass,
                    &self.regular,
                    &self.camera,
                    &self.shadow_group,
                    &self.content.surfaces,
                    &self.sprite_batches,
                    None,
                );
                draw_particles(
                    &self.device,
                    &mut pass,
                    &self.regular,
                    &self.camera,
                    &self.empty_group,
                    &self.shadow_group,
                    &self.particle_batches,
                );
                draw_splats(
                    &self.device,
                    &mut pass,
                    &self.splat_pipeline,
                    self.splats.as_ref(),
                );
            }
        }
        if let Some(id) = desc.target {
            let rt = self.user_targets[id]
                .as_ref()
                .context("unknown render target id")?;
            if rt.has_depth
                && let (Some(d_view), Some(d_group)) =
                    (&rt.depth_resolved_view, &rt.depth_resolve_group)
            {
                encode_depth_resolve_views(&self.device, &mut encoder, &self.post, d_view, d_group);
            }
            if let Some(copy_group) = &rt.copy_group {
                let pipe = self.post.copy_pipeline(&self.device, rt.format, false);
                let mut pass = encoder.begin_render_pass(&gpu::RenderPassDescriptor {
                    label: Some("render_graph format copy"),
                    color_attachments: &[Some(gpu::RenderPassColorAttachment {
                        view: &rt.color_view,
                        depth_slice: None,
                        resolve_target: None,
                        ops: gpu::Operations {
                            load: gpu::LoadOp::Clear(gpu::Color::TRANSPARENT),
                            store: gpu::StoreOp::Store,
                        },
                    })],
                    ..Default::default()
                });
                pass.set_pipeline(pipe);
                pass.set_bind_group(0, copy_group, &[]);
                pass.draw(0..3, 0..1);
            }
        } else if let (Some(out_view), Some(copy_group)) = (screen_out, &screen_copy_group) {
            let alpha_blend = desc.clear_color.is_none();
            let out_format = self.post.format;
            let pipe = self
                .post
                .copy_pipeline(&self.device, out_format, alpha_blend);
            let load = if alpha_blend {
                gpu::LoadOp::Load
            } else {
                gpu::LoadOp::Clear(gpu::Color::BLACK)
            };
            let mut pass = encoder.begin_render_pass(&gpu::RenderPassDescriptor {
                label: Some("render_graph screen copy"),
                color_attachments: &[Some(gpu::RenderPassColorAttachment {
                    view: out_view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: gpu::Operations {
                        load,
                        store: gpu::StoreOp::Store,
                    },
                })],
                ..Default::default()
            });
            pass.set_pipeline(pipe);
            pass.set_bind_group(0, copy_group, &[]);
            pass.draw(0..3, 0..1);
        }
        self.queue.submit([encoder.finish()]);
        if need_shadow && desc.layer_mask.is_none_or(|mask| mask == u32::MAX) {
            self.shadow_populated = true;
            self.content.scene.environment.shadow_needs_update = false;
        }
        Ok(())
    }
    #[allow(clippy::too_many_lines)]
    fn execute_blit_post_pass(
        &mut self,
        desc: &BlitPostPassDesc,
        screen_out: Option<&gpu::TextureView>,
    ) -> Result<()> {
        desc.validate()?;
        self.sync_env_and_shadow_bindings();
        let dst_format = if let Some(id) = desc.target {
            let rt = self
                .user_targets
                .get(id)
                .and_then(Option::as_ref)
                .context("unknown render target id")?;
            rt.format
        } else {
            ensure!(
                screen_out.is_some(),
                "BlitPostPass targeting screen requires screen_out TextureView"
            );
            self.post.format
        };
        let (tex_2d_sources, tex_3d_source) = {
            let entry = self
                .raw_shaders
                .get(desc.shader_slot)
                .and_then(Option::as_ref)
                .context("raw shader slot is empty")?;
            ensure!(
                entry.gpu.is_some(),
                "raw shader slot {} has no WGSL module",
                desc.shader_slot
            );
            if desc.textures.is_empty() {
                (entry.tex_2d_sources.clone(), entry.tex_3d_source)
            } else {
                let mut v2d = Vec::with_capacity(8);
                let mut t3d = None;
                for &src in desc.textures.values() {
                    match src {
                        TextureBindingSource::Scene3D(idx) => {
                            if t3d.is_none() {
                                t3d = Some(idx);
                            }
                        }
                        other => {
                            if v2d.len() < 8 {
                                v2d.push(other);
                            }
                        }
                    }
                }
                if v2d.is_empty() {
                    v2d.clone_from(&entry.tex_2d_sources);
                }
                if t3d.is_none() {
                    t3d = entry.tex_3d_source;
                }
                (v2d, t3d)
            }
        };
        if let Some(target_id) = desc.target {
            ensure!(
                !tex_2d_sources.iter().any(|src| matches!(
                    src,
                    TextureBindingSource::RenderTargetColor(id)
                        | TextureBindingSource::RenderTargetAttachment { target: id, .. }
                        if *id == target_id
                )),
                "BlitPostPass cannot sample target {target_id} while writing target {target_id}"
            );
        }
        for &src in &tex_2d_sources {
            if let TextureBindingSource::Scene2D(idx) = src {
                let _ = self.content.surfaces.ensure_srgb_view(
                    &self.device,
                    &self.queue,
                    &self.content.scene,
                    idx,
                );
            }
        }
        let temp_uniform_buf = if desc.uniforms.is_empty() {
            None
        } else {
            let entry = self
                .raw_shaders
                .get(desc.shader_slot)
                .and_then(Option::as_ref)
                .context("raw shader slot is empty")?;
            let mut merged = entry.uniforms.clone();
            for (k, v) in &desc.uniforms {
                merged.insert(k.clone(), v.clone());
            }
            let packed = pipelines::pack_raw_uniforms(&merged);
            Some(
                self.device
                    .create_buffer_init(&gpu::util::BufferInitDescriptor {
                        label: Some("blit post uniforms"),
                        contents: bytemuck::cast_slice(&packed),
                        usage: gpu::BufferUsages::UNIFORM,
                    }),
            )
        };
        let float32_filterable = self
            .device
            .features()
            .contains(gpu::Features::FLOAT32_FILTERABLE);
        let mut views_2d = [&self.black_tex; 8];
        for (slot_idx, &src) in tex_2d_sources.iter().take(8).enumerate() {
            views_2d[slot_idx] = resolve_raw_2d_view(
                src,
                &self.content.surfaces,
                &self.content.scene,
                &self.targets,
                &self.user_targets,
                self.pmrem_tex.as_ref(),
                &self.black_tex,
                float32_filterable,
            );
        }
        let tex3d = tex_3d_source
            .and_then(|idx| self.content.surfaces.texture_3d(idx))
            .unwrap_or(&self.dummy_3d);
        let uniform_binding = if let Some(buf) = &temp_uniform_buf {
            buf.as_entire_binding()
        } else {
            let entry = self
                .raw_shaders
                .get(desc.shader_slot)
                .and_then(Option::as_ref)
                .context("raw shader slot is empty")?;
            let raw_gpu = entry
                .gpu
                .as_ref()
                .context("raw shader has no WGSL module")?;
            raw_gpu.uniform_buf.as_entire_binding()
        };
        let immediate_bg = bind(
            &self.device,
            &self.raw_shader_layout,
            &[
                uniform_binding,
                Binding::Sampler(&self.refraction_sampler),
                Binding::TextureView(views_2d[0]),
                Binding::TextureView(views_2d[1]),
                Binding::TextureView(views_2d[2]),
                Binding::TextureView(views_2d[3]),
                Binding::Sampler(&tex3d.sampler),
                Binding::TextureView(&tex3d.view),
                Binding::TextureView(views_2d[4]),
                Binding::TextureView(views_2d[5]),
                Binding::TextureView(views_2d[6]),
                Binding::TextureView(views_2d[7]),
            ],
        );
        let key = BlitPipelineKey {
            format: dst_format,
            blend_mode: desc.blend_mode,
            color_write: desc.color_write.unwrap_or(true),
        };
        let entry = self
            .raw_shaders
            .get_mut(desc.shader_slot)
            .and_then(Option::as_mut)
            .context("raw shader slot is empty")?;
        let raw_gpu = entry
            .gpu
            .as_mut()
            .context("raw shader has no WGSL module")?;
        let (pipe, _) = raw_gpu.get_or_create_blit(&self.device, &self.regular.raw_main, key);
        let (dst_view, dst_size) = match desc.target {
            Some(id) => {
                let rt = self.user_targets[id]
                    .as_ref()
                    .context("unknown render target id")?;
                (&rt.color_view, [rt.width, rt.height])
            }
            None => (
                screen_out
                    .context("BlitPostPass targeting screen requires screen_out TextureView")?,
                self.targets.size,
            ),
        };
        let load = desc.clear_color.map_or(gpu::LoadOp::Load, |c| {
            gpu::LoadOp::Clear(gpu::Color {
                r: f64::from(c[0]),
                g: f64::from(c[1]),
                b: f64::from(c[2]),
                a: f64::from(c[3]),
            })
        });
        let mut encoder = self
            .device
            .create_command_encoder(&gpu::CommandEncoderDescriptor {
                label: Some("blit_post_pass"),
            });
        {
            let mut pass = encoder.begin_render_pass(&gpu::RenderPassDescriptor {
                label: Some("blit_post"),
                color_attachments: &[Some(gpu::RenderPassColorAttachment {
                    view: dst_view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: gpu::Operations {
                        load,
                        store: gpu::StoreOp::Store,
                    },
                })],
                ..Default::default()
            });
            #[allow(clippy::cast_precision_loss)]
            if let Some([vx, vy, vw, vh]) = desc.viewport {
                let vw = vw.min(dst_size[0].saturating_sub(vx)).max(1);
                let vh = vh.min(dst_size[1].saturating_sub(vy)).max(1);
                pass.set_viewport(vx as f32, vy as f32, vw as f32, vh as f32, 0.0, 1.0);
            }
            if let Some([sx, sy, sw, sh]) = desc.scissor {
                let sw = sw.min(dst_size[0].saturating_sub(sx));
                let sh = sh.min(dst_size[1].saturating_sub(sy));
                if sw > 0 && sh > 0 {
                    pass.set_scissor_rect(sx, sy, sw, sh);
                }
            }
            pass.set_pipeline(pipe);
            pass.set_bind_group(0, &self.camera, &[]);
            pass.set_bind_group(1, &immediate_bg, &[]);
            pass.set_bind_group(2, &self.shadow_group, &[]);
            pass.draw(0..3, 0..1);
        }
        self.queue.submit([encoder.finish()]);
        Ok(())
    }
    /// # Errors
    /// Validation failure leaves the resident scene intact.
    pub fn load(&mut self, scene: Scene) -> Result<()> {
        self.content = Resident::new(
            &self.device,
            &self.queue,
            &self.mat_layout,
            &self.morph_layout,
            &self.mega_layout,
            &self.skinned_globals,
            &self.frame,
            scene,
        )?;
        self.bound_env_tex = None;
        self.has_pmrem = false;
        self.gpu_probe_diffuse = false;
        self.env_bindings_dirty = true;
        self.shadow_populated = false;
        self.point_shadow_populated = false;
        self.mark_raw_bind_groups_dirty();
        Ok(())
    }
    /// Transfer all geometry, bindings and actors in a single scene update.
    ///
    /// # Errors
    /// Invalid or empty scenes leave the current world mounted.
    pub fn mount(&mut self, world: crate::World) -> Result<()> {
        let (scene, actors) = world.into_parts();
        self.content = Resident::new_validated(
            &self.device,
            &self.queue,
            &self.mat_layout,
            &self.morph_layout,
            &self.mega_layout,
            &self.skinned_globals,
            &self.frame,
            scene,
            actors,
        )?;
        self.bound_env_tex = None;
        self.has_pmrem = false;
        self.gpu_probe_diffuse = false;
        self.env_bindings_dirty = true;
        self.shadow_populated = false;
        self.point_shadow_populated = false;
        self.mark_raw_bind_groups_dirty();
        Ok(())
    }
    /// # Errors
    /// Rejects unknown actor indices and invalid transforms.
    pub fn move_actor(&mut self, id: usize, root: Mat4) -> Result<()> {
        let c = &mut self.content;
        c.plan.sync_single_models_to_scene(&mut c.scene);
        c.actors
            .get_mut(id)
            .context("unknown actor")?
            .place(&mut c.scene, root)?;
        let placement = c.actors[id].placement();
        c.skins.sync_sidecar_transforms(id, &mut c.scene, placement);
        c.skins.mark_moved(id);
        c.sync_bone_attachments();
        c.mega.poses_dirty = true;
        c.plan.invalidate_scene_bounds();
        c.previous = None;
        Ok(())
    }
    /// # Errors
    /// Requires a mounted character and valid local rotations.
    pub fn pose_actor(&mut self, id: usize, rotations: &[f32]) -> Result<()> {
        let c = &mut self.content;
        c.plan.sync_single_models_to_scene(&mut c.scene);
        let actor = c.actors.get_mut(id).context("unknown actor")?;
        if c.skins.active(id) {
            actor.stage_pose_gpu(&mut c.scene, rotations)?;
            c.skins.mark_pose_dirty(id);
            c.previous = None;
            return Ok(());
        }
        actor.pose(&mut c.scene, rotations)?;
        c.skins.mark_actor_dirty(id);
        c.previous = None;
        let offset = actor.geometry.start;
        for i in actor
            .rig
            .as_ref()
            .context("missing rig")?
            .skinned_geometries()
        {
            let index = i + offset;
            let mesh = &c.scene.geometries[index];
            self.queue.write_buffer(
                &c.meshes[index].vertices,
                0,
                bytemuck::cast_slice(&mesh.vertices),
            );
            c.plan.update_bound(index, mesh.bounds());
        }
        Ok(())
    }
    /// Upload GPU morph target delta buffers for geometry `geom_idx`.
    ///
    /// # Errors
    /// Rejects out-of-range geometries, mismatched delta buffer sizes, or non-finite values.
    pub fn set_morph_targets(&mut self, geom_idx: usize, data: MorphTargetData) -> Result<()> {
        let c = &mut self.content;
        c.scene.set_morph_targets(geom_idx, data)?;
        let geom = &c.scene.geometries[geom_idx];
        let vcount = geom.vertices.len();
        if c.skins.new_to_old(geom_idx).is_none() {
            c.meshes[geom_idx].restore_indices(&self.device, geom);
        }
        if c.morphs.len() <= geom_idx {
            c.morphs.resize_with(geom_idx + 1, || None);
        }
        if let Some(stored) = c.scene.morph_targets_for(geom_idx) {
            let pad = morph_pad(Some(stored));
            c.skins.set_morph_pad(geom_idx, pad);
            let new_to_old = c.skins.new_to_old(geom_idx);
            if self.device.limits().max_storage_buffers_per_shader_stage > 0 {
                c.morphs[geom_idx] = Some(MorphGpu::new(
                    &self.device,
                    &self.morph_layout,
                    stored,
                    vcount,
                    new_to_old,
                ));
                if let Some(slot) = c.projected_geoms.get_mut(geom_idx) {
                    *slot = false;
                }
            }
            let expanded = morph_expanded_bounds(geom, Some(stored));
            c.plan.update_bound(geom_idx, expanded);
        }
        c.rebuild_mega(&self.device, &self.mega_layout);
        c.previous = None;
        Ok(())
    }
    /// Update GPU morph target weights for geometry `geom_idx` in O(1) without vertex re-upload.
    ///
    /// # Errors
    /// Rejects out-of-range geometry indices, missing morph targets, or non-finite weights.
    pub fn set_geometry_morph_weights(&mut self, geom_idx: usize, weights: &[f32]) -> Result<()> {
        let c = &mut self.content;
        c.scene.set_morph_weights(geom_idx, weights)?;
        if let Some(gpu_morph) = c.morphs.get(geom_idx).and_then(Option::as_ref) {
            gpu_morph.write_weights(&self.queue, weights);
        }
        c.previous = None;
        Ok(())
    }
    /// Update GPU morph target weights for geometry `id` when GPU morph targets are mounted on it,
    /// or evaluate glTF 2.0 morph target weights on actor `id`.
    ///
    /// # Errors
    /// Rejects unknown indices, non-finite weights, or geometries/actors without morph targets.
    pub fn set_morph_weights(&mut self, id: usize, weights: &[f32]) -> Result<()> {
        let has_gpu_morph = self.content.scene.morph_targets_for(id).is_some();
        let has_legacy_actor = self
            .content
            .actors
            .get(id)
            .is_some_and(|a| !a.morphs.is_empty());
        if has_gpu_morph && !has_legacy_actor {
            return self.set_geometry_morph_weights(id, weights);
        }
        let c = &mut self.content;
        let touched = c
            .actors
            .get_mut(id)
            .context("unknown actor or geometry morph target")?
            .set_morph_weights(&mut c.scene, weights)?;
        for geom in touched {
            if let Some(gpu_morph) = c.morphs.get(geom).and_then(Option::as_ref) {
                gpu_morph.write_weights(&self.queue, weights);
                continue;
            }
            let target = &c.scene.geometries[geom];
            let mesh = &mut c.meshes[geom];
            mesh.restore_indices(&self.device, target);
            self.queue
                .write_buffer(&mesh.vertices, 0, bytemuck::cast_slice(&target.vertices));
            c.plan.update_bound(geom, target.bounds());
        }
        c.previous = None;
        Ok(())
    }
    /// # Errors
    /// Rejects empty or oversized targets.
    pub fn resize(&mut self, size: [u32; 2]) -> Result<()> {
        check_size(self.device.limits().max_texture_dimension_2d, size)?;
        if size != self.targets.size {
            self.targets = Targets::new(
                &self.device,
                size,
                self.color,
                &self.post_layout,
                &self.black_tex,
                self.depth_resolve_supported,
            );
            self.mark_raw_bind_groups_dirty();
            self.content.previous = None;
        }
        Ok(())
    }
    #[must_use]
    pub fn draws(&self) -> usize {
        let c = &self.content;
        let non_mega = c
            .plan
            .batches
            .iter()
            .filter(|b| !c.mega.covers_material(b.material))
            .count();
        let splat_draw = usize::from(self.splats.as_ref().is_some_and(|s| s.visible_count > 0));
        non_mega + c.mega.batches.len() + splat_draw
    }
    #[must_use]
    pub fn triangles(&self) -> usize {
        self.content.plan.triangles
    }
    /// # Errors
    /// Rejects invalid handles and non-finite material values.
    pub fn set_material(&mut self, index: usize, material: Material) -> Result<()> {
        let c = &mut self.content;
        ensure!(index < c.scene.materials.len(), "material out of range");
        material.validate(c.scene.textures.len())?;
        let old = &c.scene.materials[index];
        let changed = material.is_blended() != old.is_blended()
            || material.unlit != old.unlit
            || material.effective_cull_mode() != old.effective_cull_mode()
            || (material.alpha_cutoff > 0.) != (old.alpha_cutoff > 0.)
            || (material.transmission > 0.01) != (old.transmission > 0.01)
            || material.custom_shader != old.custom_shader
            || material.raw_shader != old.raw_shader
            || material.render_order != old.render_order
            || material.has_custom_pipeline_state() != old.has_custom_pipeline_state();
        let group = c.surfaces.make(
            &self.device,
            &self.queue,
            &self.mat_layout,
            &c.scene,
            &material,
        );
        c.surfaces.groups[index] = group;
        c.scene.materials[index] = material;
        c.previous = None;
        if changed {
            c.plan.sync_single_models_to_scene(&mut c.scene);
            c.plan = Plan::new(
                &c.scene,
                c.scene
                    .geometries
                    .iter()
                    .enumerate()
                    .map(|(i, g)| morph_expanded_bounds(g, c.scene.morph_targets_for(i)))
                    .collect(),
            );
            c.skins
                .flush_poses(&mut c.actors, &mut c.scene, &mut c.plan);
            c.skins.refresh_all_bounds(&c.actors, &mut c.plan);
            c.rebuild_mega(&self.device, &self.mega_layout);
        }
        Ok(())
    }
    /// Patch physical PBR parameters on an existing material and re-upload its uniform buffer.
    ///
    /// # Errors
    /// Rejects out-of-range material handles or invalid physical parameter values.
    #[allow(clippy::too_many_arguments)]
    pub fn set_material_physical(
        &mut self,
        index: usize,
        clearcoat: f32,
        clearcoat_roughness: f32,
        sheen_color: [f32; 3],
        sheen_roughness: f32,
        transmission: f32,
        ior: f32,
        iridescence: f32,
    ) -> Result<()> {
        let mut material = self
            .content
            .scene
            .materials
            .get(index)
            .context("material out of range")?
            .clone();
        material.clearcoat = clearcoat;
        material.clearcoat_roughness = clearcoat_roughness;
        material.sheen_color = sheen_color;
        material.sheen_roughness = sheen_roughness;
        material.transmission = transmission;
        material.ior = ior;
        material.iridescence = iridescence;
        self.set_material(index, material)
    }
    /// Stream a vertex sub-range `[vertex_offset .. vertex_offset + count]` into
    /// `scene.geometries[geom_idx]` in O(1) without destroying skins or rebuilding unrelated meshes.
    ///
    /// # Errors
    /// Rejects out-of-range geometry handles, malformed vertex strides, out-of-bounds ranges,
    /// or non-finite values.
    pub fn update_geometry_vertices(
        &mut self,
        geom_idx: usize,
        values: &[f32],
        vertex_offset: usize,
    ) -> Result<()> {
        let c = &mut self.content;
        let (new_bounds, white, _) =
            c.scene
                .update_geometry_vertices(geom_idx, values, vertex_offset)?;
        let geom = &c.scene.geometries[geom_idx];
        let slice = &geom.vertices[vertex_offset..vertex_offset + values.len() / 12];
        let mesh = &mut c.meshes[geom_idx];
        mesh.white = white;
        if !mesh.white
            && let Some(slot) = c.projected_geoms.get_mut(geom_idx)
        {
            *slot = false;
        }
        if let Some(map) = c.skins.new_to_old(geom_idx) {
            let reordered: Vec<Vertex> = map.iter().map(|&old| geom.vertices[old]).collect();
            self.queue
                .write_buffer(&mesh.vertices, 0, bytemuck::cast_slice(&reordered));
        } else if mesh.reordered {
            mesh.restore_indices(&self.device, geom);
            self.queue
                .write_buffer(&mesh.vertices, 0, bytemuck::cast_slice(&geom.vertices));
        } else if !slice.is_empty() {
            let byte_offset = (vertex_offset * size_of::<Vertex>()) as u64;
            self.queue
                .write_buffer(&mesh.vertices, byte_offset, bytemuck::cast_slice(slice));
        }
        let bound = if let Some(morph) = c.scene.morph_targets_for(geom_idx) {
            Bounds {
                center: new_bounds.center,
                half: new_bounds.half + morph_pad(Some(morph)),
            }
        } else {
            new_bounds
        };
        c.plan.update_bound(geom_idx, bound);
        if c.mega.covers_geometry(&c.scene, geom_idx) {
            c.mega.clear();
        }
        c.previous = None;
        Ok(())
    }
    /// Sub-upload a contiguous slice of triangle indices into `geometries[geometry]` at `offset`.
    ///
    /// # Errors
    /// Rejects unknown geometry indices, out-of-range offsets, or vertex indices outside the mesh.
    pub fn update_geometry_indices(
        &mut self,
        geometry: usize,
        offset: usize,
        indices: &[u32],
    ) -> Result<()> {
        let c = &mut self.content;
        c.scene.update_geometry_indices(geometry, offset, indices)?;
        let g = &c.scene.geometries[geometry];
        c.meshes[geometry].update_indices(&self.device, &g.indices, g.vertices.len());
        if c.mega.covers_geometry(&c.scene, geometry) {
            c.mega.clear();
        }
        Ok(())
    }

    /// Stream compact 6-float `[px, py, pz, nx, ny, nz]` vertex position+normal updates
    /// (preserving UVs and vertex colors) onto `scene.geometries[geom_idx]`.
    ///
    /// # Errors
    /// Rejects out-of-range geometry handles, malformed strides, or non-finite values.
    pub fn update_geometry_pos_normal(
        &mut self,
        geom_idx: usize,
        values: &[f32],
        vertex_offset: usize,
    ) -> Result<()> {
        let c = &mut self.content;
        let (new_bounds, _) =
            c.scene
                .update_geometry_pos_normal(geom_idx, values, vertex_offset)?;
        let geom = &c.scene.geometries[geom_idx];
        let slice = &geom.vertices[vertex_offset..vertex_offset + values.len() / 6];
        let mesh = &mut c.meshes[geom_idx];
        if let Some(map) = c.skins.new_to_old(geom_idx) {
            let reordered: Vec<Vertex> = map.iter().map(|&old| geom.vertices[old]).collect();
            self.queue
                .write_buffer(&mesh.vertices, 0, bytemuck::cast_slice(&reordered));
        } else if mesh.reordered {
            mesh.restore_indices(&self.device, geom);
            self.queue
                .write_buffer(&mesh.vertices, 0, bytemuck::cast_slice(&geom.vertices));
        } else if !slice.is_empty() {
            let byte_offset = (vertex_offset * size_of::<Vertex>()) as u64;
            self.queue
                .write_buffer(&mesh.vertices, byte_offset, bytemuck::cast_slice(slice));
        }
        let bound = if let Some(morph) = c.scene.morph_targets_for(geom_idx) {
            Bounds {
                center: new_bounds.center,
                half: new_bounds.half + morph_pad(Some(morph)),
            }
        } else {
            new_bounds
        };
        c.plan.update_bound(geom_idx, bound);
        if c.mega.covers_geometry(&c.scene, geom_idx) {
            c.mega.clear();
        }
        c.previous = None;
        Ok(())
    }
    /// Append a static/dynamic geometry directly from interleaved 12-float vertex and `u32` index
    /// slices with zero JSON serialization overhead.
    ///
    /// # Errors
    /// Rejects invalid vertex layouts, non-finite vertices, invalid triangle counts, or out-of-range indices.
    pub fn add_geometry_raw(&mut self, vertices: &[f32], indices: &[u32]) -> Result<usize> {
        let verts: &[Vertex] = bytemuck::try_cast_slice(vertices)
            .map_err(|_| anyhow::anyhow!("invalid vertex layout"))?;
        ensure!(
            !verts.is_empty() && verts.len() <= 2_000_000,
            "invalid vertex count"
        );
        ensure!(vertices.iter().all(|v| v.is_finite()), "non-finite vertex");
        ensure!(
            !indices.is_empty() && indices.len() <= 9_000_000 && indices.len().is_multiple_of(3),
            "invalid triangle count"
        );
        ensure!(
            indices.iter().all(|&i| (i as usize) < verts.len()),
            "index outside geometry"
        );
        let geom = Geometry {
            vertices: verts.to_vec(),
            indices: indices.to_vec(),
        };
        let bounds = geom.bounds();
        let mesh = Mesh::new(&self.device, &geom);
        let c = &mut self.content;
        let geom_id = c.scene.geometries.len();
        c.scene.geometries.push(geom);
        c.meshes.push(mesh);
        c.projected_geoms.resize(geom_id, false);
        c.projected_geoms.push(false);
        c.morphs.resize_with(geom_id, || None);
        c.morphs.push(None);
        c.custom_attrs.resize_with(geom_id, Vec::new);
        c.custom_attrs.push(Vec::new());
        c.skins.resize_streams(geom_id + 1);
        c.plan.push_geometry_bound(bounds);
        c.previous = None;
        Ok(geom_id)
    }
    /// Apply a batch of O(1) structural mutations to the live retained scene graph without
    /// rebuilding unrelated GPU resources or skins.
    ///
    /// # Errors
    /// Rejects invalid materials, malformed geometry streams, out-of-range handles,
    /// singular transforms, or instance budget overflow.
    #[allow(clippy::too_many_lines)]
    pub fn mutate_scene(&mut self, ops: Vec<SceneMutation>) -> Result<MutationReceipt> {
        let mut receipt = MutationReceipt::default();
        for op in ops {
            match op {
                SceneMutation::AddMaterial { material } => {
                    let c = &mut self.content;
                    material.validate(c.scene.textures.len())?;
                    let mat_id = c.scene.materials.len();
                    c.surfaces.push_material(
                        &self.device,
                        &self.queue,
                        &self.mat_layout,
                        &c.scene,
                        &material,
                    );
                    c.scene.materials.push(*material);
                    receipt.material_ids.push(mat_id);
                }
                SceneMutation::AddGeometry { vertices, indices } => {
                    let geom_id = self.add_geometry_raw(&vertices, &indices)?;
                    receipt.geometry_ids.push(geom_id);
                }
                SceneMutation::AddInstance {
                    geometry,
                    material,
                    transform,
                    state,
                } => {
                    let c = &mut self.content;
                    ensure!(geometry < c.scene.geometries.len(), "geometry out of range");
                    ensure!(material < c.scene.materials.len(), "material out of range");
                    ensure!(c.scene.instances.len() < 1_000_000, "too many instances");
                    let mat = Mat4::from_cols_array(&transform);
                    ensure!(crate::affine(mat), "singular or invalid transform");
                    c.plan.sync_single_models_to_scene(&mut c.scene);
                    let inst_id = c.scene.instances.len();
                    c.scene.instances.push(Instance {
                        geometry,
                        material,
                        transform: mat,
                    });
                    if state.is_some() || !c.scene.instance_states.is_empty() {
                        c.scene
                            .instance_states
                            .resize(inst_id, InstanceState::default());
                        c.scene.instance_states.push(state.unwrap_or_default());
                    }
                    c.ensure_poses_capacity(&self.device, c.scene.instances.len());
                    if c.skins.get(geometry).is_some() {
                        c.skins.independent = true;
                        if let Some(slot) = c.projected_geoms.get_mut(geometry) {
                            *slot = false;
                        }
                    }
                    if c.mega.covers_material(material) {
                        c.mega.clear();
                    }
                    let g_bounds = c.scene.geometries[geometry].bounds();
                    c.expand_extent_for_instance(g_bounds, mat);
                    c.plan.add_instance(&c.scene, inst_id);
                    receipt.instance_ids.push(inst_id);
                }
                SceneMutation::RemoveInstance { index } => {
                    let c = &mut self.content;
                    ensure!(index < c.scene.instances.len(), "unknown instance index");
                    c.plan.sync_single_models_to_scene(&mut c.scene);
                    let cur = c.scene.instance_state(index);
                    c.scene.set_instance_state(
                        index,
                        InstanceState {
                            visible: false,
                            ..cur
                        },
                    )?;
                    if c.mega.covers_material(c.scene.instances[index].material) {
                        c.mega.clear();
                    }
                    c.plan.disable_fast_paths();
                }
                SceneMutation::SetInstanceMaterial { index, material } => {
                    let c = &mut self.content;
                    ensure!(index < c.scene.instances.len(), "unknown instance index");
                    ensure!(material < c.scene.materials.len(), "material out of range");
                    c.plan.sync_single_models_to_scene(&mut c.scene);
                    let old_mat = c.scene.instances[index].material;
                    c.scene.instances[index].material = material;
                    if c.mega.covers_material(old_mat) || c.mega.covers_material(material) {
                        c.mega.clear();
                    }
                    c.plan.reclassify_instance(&c.scene, index);
                }
                SceneMutation::SetInstanceVisible { index, visible } => {
                    let c = &mut self.content;
                    ensure!(index < c.scene.instances.len(), "unknown instance index");
                    c.plan.sync_single_models_to_scene(&mut c.scene);
                    let cur = c.scene.instance_state(index);
                    c.scene
                        .set_instance_state(index, InstanceState { visible, ..cur })?;
                    if c.mega.covers_material(c.scene.instances[index].material) {
                        c.mega.clear();
                    }
                    c.plan.disable_fast_paths();
                }
                SceneMutation::SetInstanceState { index, state } => {
                    self.set_instance_state(index, state)?;
                }
                SceneMutation::SetInstanceRangeVisible {
                    start,
                    count,
                    active_count,
                } => {
                    let c = &mut self.content;
                    c.plan.sync_single_models_to_scene(&mut c.scene);
                    c.scene
                        .set_instance_range_visible(start, count, active_count)?;
                    if !c.mega.batches.is_empty()
                        && c.scene.instances[start..start + count]
                            .iter()
                            .any(|inst| c.mega.covers_material(inst.material))
                    {
                        c.mega.clear();
                    }
                    c.plan.disable_fast_paths();
                }
                SceneMutation::SetGeometryCustomAttr {
                    geometry,
                    slot,
                    attr,
                } => {
                    self.set_geometry_custom_attr(geometry, slot, attr)?;
                }
                SceneMutation::SetGeometryDrawRange {
                    geometry,
                    start,
                    count,
                } => {
                    let c = &mut self.content;
                    ensure!(geometry < c.meshes.len(), "geometry out of range");
                    let total = c.meshes[geometry].count as usize;
                    ensure!(start <= total, "draw range start exceeds index count");
                    let clamped = count.min(total - start);
                    c.meshes[geometry].draw_start =
                        u32::try_from(start).context("draw range start exceeds u32")?;
                    c.meshes[geometry].draw_count =
                        u32::try_from(clamped).context("draw range count exceeds u32")?;
                    if c.mega.covers_geometry(&c.scene, geometry) {
                        c.mega.clear();
                    }
                }
                SceneMutation::UpdateGeometryIndices {
                    geometry,
                    offset,
                    indices,
                } => {
                    self.update_geometry_indices(geometry, offset, &indices)?;
                }
                SceneMutation::UpdateGeometryPosNormal {
                    geometry,
                    vertex_offset,
                    data,
                } => {
                    self.update_geometry_pos_normal(geometry, &data, vertex_offset)?;
                }
                SceneMutation::QueryBoneWorlds { actor_id, nodes } => {
                    let c = &mut self.content;
                    c.plan.sync_single_models_to_scene(&mut c.scene);
                    c.skins
                        .flush_poses(&mut c.actors, &mut c.scene, &mut c.plan);
                    let act = c.actors.get(actor_id).context("unknown actor")?;
                    let mats = act.bone_worlds(&nodes)?;
                    receipt.bone_worlds.extend(mats);
                }
                SceneMutation::AttachInstanceToBone {
                    instance,
                    actor_id,
                    node,
                    offset,
                } => {
                    let c = &mut self.content;
                    ensure!(instance < c.scene.instances.len(), "unknown instance index");
                    let act = c.actors.get(actor_id).context("unknown actor")?;
                    let _ = act.bone_world(node)?;
                    let local_offset = offset.map_or(Mat4::IDENTITY, |m| Mat4::from_cols_array(&m));
                    ensure!(
                        crate::affine(local_offset),
                        "singular or invalid local_offset"
                    );
                    c.bone_attachments.retain(|a| a.instance != instance);
                    c.bone_attachments.push(BoneAttachment {
                        instance,
                        actor: actor_id,
                        bone: node,
                        local_offset,
                    });
                    c.plan.sync_single_models_to_scene(&mut c.scene);
                    c.skins
                        .flush_poses(&mut c.actors, &mut c.scene, &mut c.plan);
                    c.sync_bone_attachments();
                }
                SceneMutation::DetachInstanceFromBone { instance } => {
                    self.content
                        .bone_attachments
                        .retain(|a| a.instance != instance);
                }
            }
        }
        self.content.previous = None;
        Ok(receipt)
    }
    /// Attach a live GPU-skinned mesh onto an existing actor's skeleton (`spec.actor_id = Some(..)`)
    /// or as a standalone GPU skin (`spec.actor_id = None`, driven via [`Self::set_skin_matrices`]).
    ///
    /// # Errors
    /// Rejects malformed geometry/skin streams, invalid actor/rig/material handles, out-of-range
    /// joint indices, non-finite weights/matrices, or unsupported joint counts.
    #[allow(clippy::too_many_lines, clippy::needless_pass_by_value)]
    pub fn attach_skinned_mesh(
        &mut self,
        spec: SidecarSkinSpec,
        vertices: &[f32],
        indices: &[u32],
        joints: &[u16],
        weights: &[f32],
    ) -> Result<SidecarSkinReceipt> {
        let verts: &[Vertex] = bytemuck::try_cast_slice(vertices)
            .map_err(|_| anyhow::anyhow!("invalid vertex layout"))?;
        let vert_count = verts.len();
        ensure!(
            (1..=2_000_000).contains(&vert_count),
            "invalid vertex count"
        );
        ensure!(vertices.iter().all(|v| v.is_finite()), "non-finite vertex");
        ensure!(
            !indices.is_empty() && indices.len() <= 9_000_000 && indices.len().is_multiple_of(3),
            "invalid triangle count"
        );
        ensure!(
            indices.iter().all(|&i| (i as usize) < vert_count),
            "index outside geometry"
        );
        let expected_jw = vert_count
            .checked_mul(4)
            .context("skin vertex count overflow")?;
        ensure!(
            joints.len() == expected_jw,
            "joints length must be 4 * vertex_count"
        );
        ensure!(
            weights.len() == expected_jw,
            "weights length must be 4 * vertex_count"
        );
        ensure!(
            weights.iter().all(|&w| w.is_finite() && w >= 0.0),
            "invalid skin weight"
        );

        let mut influences = Vec::with_capacity(vert_count);
        for (j, w) in joints.chunks_exact(4).zip(weights.chunks_exact(4)) {
            let sum = w[0] + w[1] + w[2] + w[3];
            ensure!(sum.is_finite(), "skin weight sum overflow");
            influences.push(crate::motion::Influence {
                joints: [j[0], j[1], j[2], j[3]],
                weights: [w[0], w[1], w[2], w[3]],
            });
        }

        let c = &mut self.content;
        ensure!(
            spec.material < c.scene.materials.len(),
            "material out of range"
        );
        ensure!(c.scene.instances.len() < 1_000_000, "too many instances");

        let (attachment, transform) = if let Some(actor_id) = spec.actor_id {
            let actor = c.actors.get(actor_id).context("unknown actor")?;
            let rig = actor.rig.as_ref().context("actor has no rig")?;
            let full_binds = if spec.joint_nodes.is_empty() {
                let src_skin = spec.skin_id.unwrap_or(0);
                ensure!(
                    src_skin < rig.skin_count(),
                    "actor rig skin index out of range"
                );
                let mut out = Vec::new();
                while let Some(pair) = rig.skin_joint_bind(src_skin, out.len()) {
                    out.push(pair);
                }
                ensure!(!out.is_empty(), "actor rig skin has no joints");
                if !spec.inverse_bind_matrices.is_empty() {
                    ensure!(
                        spec.inverse_bind_matrices.len() == out.len() * 16,
                        "inverse_bind_matrices length mismatch"
                    );
                    ensure!(
                        spec.inverse_bind_matrices.iter().all(|v| v.is_finite()),
                        "non-finite inverse bind matrix"
                    );
                    for (pair, chunk) in out
                        .iter_mut()
                        .zip(spec.inverse_bind_matrices.chunks_exact(16))
                    {
                        let m = Mat4::from_cols_slice(chunk);
                        ensure!(m.row(3) == glam::Vec4::W, "non-affine inverse bind matrix");
                        pair.1 = m;
                    }
                }
                out
            } else {
                ensure!(
                    (1..=crate::Rig::GPU_MAX_JOINTS).contains(&spec.joint_nodes.len()),
                    "sidecar joint_nodes count must be in 1..={}",
                    crate::Rig::GPU_MAX_JOINTS
                );
                for &node_idx in &spec.joint_nodes {
                    ensure!(
                        node_idx < rig.node_count() && rig.committed_world(node_idx).is_some(),
                        "invalid rig joint node index {node_idx}"
                    );
                }
                if spec.inverse_bind_matrices.is_empty() {
                    spec.joint_nodes
                        .iter()
                        .map(|&n| (n, Mat4::IDENTITY))
                        .collect()
                } else {
                    ensure!(
                        spec.inverse_bind_matrices.len() == spec.joint_nodes.len() * 16,
                        "inverse_bind_matrices length mismatch"
                    );
                    ensure!(
                        spec.inverse_bind_matrices.iter().all(|v| v.is_finite()),
                        "non-finite inverse bind matrix"
                    );
                    let mut out = Vec::with_capacity(spec.joint_nodes.len());
                    for (&node_idx, chunk) in spec
                        .joint_nodes
                        .iter()
                        .zip(spec.inverse_bind_matrices.chunks_exact(16))
                    {
                        let m = Mat4::from_cols_slice(chunk);
                        ensure!(m.row(3) == glam::Vec4::W, "non-affine inverse bind matrix");
                        out.push((node_idx, m));
                    }
                    out
                }
            };
            let max_joint = full_binds.len();
            ensure!(
                joints.iter().all(|&j| usize::from(j) < max_joint),
                "joint index outside sidecar skin palette"
            );
            let (binds, remap) = skin::compact_sidecar_binds(full_binds, &influences)?;
            let xform = match spec.transform {
                Some(raw) => {
                    let m = Mat4::from_cols_array(&raw);
                    ensure!(crate::affine(m), "singular or invalid transform");
                    m
                }
                None => actor.placement(),
            };
            (
                SkinAttachment::Sidecar {
                    actor_id,
                    binds,
                    remap,
                },
                xform,
            )
        } else if let Some(existing_id) = spec.skin_id {
            let joint_count = c
                .skins
                .standalone_joint_count(existing_id)
                .context("unknown standalone skin_id")?;
            ensure!(
                joints.iter().all(|&j| usize::from(j) < joint_count),
                "joint index outside shared standalone skin palette"
            );
            let xform = match spec.transform {
                Some(raw) => {
                    let m = Mat4::from_cols_array(&raw);
                    ensure!(crate::affine(m), "singular or invalid transform");
                    m
                }
                None => Mat4::IDENTITY,
            };
            (
                SkinAttachment::Standalone {
                    joint_count,
                    existing_skin_id: Some(existing_id),
                },
                xform,
            )
        } else {
            let joint_count = spec
                .joint_count
                .context("standalone skin requires joint_count")?;
            ensure!(
                (1..=crate::Rig::GPU_MAX_JOINTS).contains(&joint_count),
                "standalone skin joint_count must be in 1..={}",
                crate::Rig::GPU_MAX_JOINTS
            );
            ensure!(
                joints.iter().all(|&j| usize::from(j) < joint_count),
                "joint index outside standalone skin palette"
            );
            let xform = match spec.transform {
                Some(raw) => {
                    let m = Mat4::from_cols_array(&raw);
                    ensure!(crate::affine(m), "singular or invalid transform");
                    m
                }
                None => Mat4::IDENTITY,
            };
            (
                SkinAttachment::Standalone {
                    joint_count,
                    existing_skin_id: None,
                },
                xform,
            )
        };

        c.plan.sync_single_models_to_scene(&mut c.scene);
        if matches!(attachment, SkinAttachment::Sidecar { .. }) {
            c.skins
                .flush_poses(&mut c.actors, &mut c.scene, &mut c.plan);
        }

        let geom = Geometry {
            vertices: verts.to_vec(),
            indices: indices.to_vec(),
        };
        let mesh = Mesh::new(&self.device, &geom);
        let geom_id = c.scene.geometries.len();
        let inst_id = c.scene.instances.len();
        let mesh_white = mesh.white;
        c.scene.geometries.push(geom);
        c.meshes.push(mesh);
        c.projected_geoms.resize(geom_id, false);
        c.projected_geoms.push(mesh_white && !c.skins.independent);
        c.morphs.resize_with(geom_id, || None);
        c.morphs.push(None);
        c.custom_attrs.resize_with(geom_id, Vec::new);
        c.custom_attrs.push(Vec::new());
        c.scene.instances.push(Instance {
            geometry: geom_id,
            material: spec.material,
            transform,
        });
        if spec.state.is_some() || !c.scene.instance_states.is_empty() {
            c.scene
                .instance_states
                .resize(inst_id, InstanceState::default());
            c.scene.instance_states.push(spec.state.unwrap_or_default());
        }
        c.ensure_poses_capacity(&self.device, c.scene.instances.len());

        let ctx = skin::SkinGpuCtx {
            device: &self.device,
            queue: &self.queue,
            globals: &self.skinned_globals,
            frame: &self.frame,
        };
        let (skin_id, initial_bounds) = match attachment {
            SkinAttachment::Sidecar {
                actor_id,
                binds,
                remap,
            } => {
                let bounds = c.skins.attach_sidecar(
                    &ctx,
                    skin::SidecarAttach {
                        actor_id,
                        geom_idx: geom_id,
                        inst_idx: inst_id,
                        follow_actor_transform: spec.transform.is_none(),
                        binds,
                        remap,
                    },
                    &c.scene.geometries[geom_id],
                    &influences,
                    &mut c.meshes[geom_id],
                    &c.actors[actor_id],
                );
                (None, bounds)
            }
            SkinAttachment::Standalone {
                joint_count,
                existing_skin_id,
            } => {
                let (sid, bounds) = c.skins.attach_standalone(
                    &ctx,
                    skin::StandaloneAttach {
                        geom_idx: geom_id,
                        inst_idx: inst_id,
                        joint_count,
                        existing_skin_id,
                    },
                    &c.scene.geometries[geom_id],
                    &influences,
                    &mut c.meshes[geom_id],
                );
                (Some(sid), bounds)
            }
        };
        if c.mega.covers_material(spec.material) {
            c.mega.clear();
        }
        c.expand_extent_for_instance(initial_bounds, transform);
        c.plan.push_geometry_bound(initial_bounds);
        c.plan.add_instance(&c.scene, inst_id);
        c.previous = None;
        Ok(SidecarSkinReceipt {
            geometry_id: geom_id,
            instance_id: inst_id,
            skin_id,
        })
    }
    /// Upload live joint matrices (`joint_count * 16` column-major floats) for a standalone
    /// GPU skin created by [`Self::attach_skinned_mesh`].
    ///
    /// # Errors
    /// Rejects unknown standalone skin handles, wrong float counts, or non-finite values.
    pub fn set_skin_matrices(&mut self, skin_id: usize, matrices: &[f32]) -> Result<()> {
        ensure!(
            matrices.len().is_multiple_of(16),
            "skin matrices length must be a multiple of 16"
        );
        ensure!(
            matrices.iter().all(|v| v.is_finite()),
            "non-finite skin matrix"
        );
        let raw_mats: &[[f32; 16]] = bytemuck::cast_slice(matrices);
        let c = &mut self.content;
        c.skins.set_standalone_matrices(skin_id, raw_mats)?;
        c.previous = None;
        Ok(())
    }
    /// Advance `VRM` secondary-motion spring bones on actor `actor_id` by `dt` seconds.
    /// Returns `true` when any spring bone moved.
    ///
    /// # Errors
    /// Rejects unknown actor indices or invalid time steps.
    pub fn step_spring_bones(&mut self, actor_id: usize, dt: f32) -> Result<bool> {
        let c = &mut self.content;
        ensure!(actor_id < c.actors.len(), "unknown actor");
        c.plan.sync_single_models_to_scene(&mut c.scene);
        c.skins
            .flush_poses(&mut c.actors, &mut c.scene, &mut c.plan);
        let moved = c.actors[actor_id].step_spring_bones(&mut c.scene, dt)?;
        if moved {
            c.skins.mark_actor_dirty(actor_id);
            c.sync_bone_attachments();
            if !c.skins.active(actor_id)
                && let Some(rig) = c.actors[actor_id].rig.as_ref()
            {
                let offset = c.actors[actor_id].geometry.start;
                for i in rig.skinned_geometries() {
                    let index = i + offset;
                    let mesh = &c.scene.geometries[index];
                    self.queue.write_buffer(
                        &c.meshes[index].vertices,
                        0,
                        bytemuck::cast_slice(&mesh.vertices),
                    );
                    c.plan.update_bound(index, mesh.bounds());
                }
            }
            c.previous = None;
        }
        Ok(moved)
    }
    #[allow(dead_code)]
    pub(crate) fn single_models_staging_mut(&mut self, count: usize) -> Option<&mut [f32]> {
        self.content.plan.single_models_staging_mut(count)
    }
    #[allow(dead_code)]
    pub(crate) fn commit_single_models_in_place(&mut self, count: usize) -> Result<()> {
        let c = &mut self.content;
        let changed = c.plan.update_single_models_in_place(count)?;
        c.animation = None;
        if changed {
            c.previous = None;
            c.skins.independent = true;
            c.mega.poses_dirty = true;
        }
        Ok(())
    }
    #[allow(dead_code)]
    pub(crate) fn single_trs_staging_mut(&mut self, count: usize) -> Option<&mut [f32]> {
        self.content.plan.single_trs_staging_mut(count)
    }
    #[allow(dead_code)]
    pub(crate) fn commit_single_trs_in_place(&mut self, count: usize) -> Result<()> {
        let c = &mut self.content;
        let changed = c.plan.update_single_models_from_trs(count)?;
        c.animation = None;
        if changed {
            c.previous = None;
            c.skins.independent = true;
            c.mega.poses_dirty = true;
        }
        Ok(())
    }
    /// Bulk transform updates do not rebuild geometry or material resources.
    /// # Errors
    /// Requires one finite, invertible affine matrix per instance.
    pub fn set_transforms(&mut self, matrices: &[f32]) -> Result<()> {
        let c = &mut self.content;
        ensure!(
            matrices.len() == c.scene.instances.len() * 16,
            "invalid matrix count"
        );
        let raw_mats: &[[f32; 16]] = bytemuck::cast_slice(matrices);
        if c.plan.single_opaque_info().is_some() {
            let changed = c.plan.update_single_models_validated(raw_mats)?;
            c.animation = None;
            if changed {
                c.previous = None;
                c.skins.independent = true;
                c.mega.poses_dirty = true;
            }
            return Ok(());
        }
        let mut first_diff = None;
        let mut all_changed_front = true;
        for (idx, (instance, raw)) in c.scene.instances.iter().zip(raw_mats).enumerate() {
            if bytemuck::bytes_of(&instance.transform) != bytemuck::bytes_of(raw) {
                let (valid, front) = plan::fast_affine_raw(raw);
                ensure!(valid, "invalid matrix stream");
                all_changed_front &= front;
                if first_diff.is_none() {
                    first_diff = Some(idx);
                }
            } else if first_diff.is_some() {
                all_changed_front = false;
            }
        }
        c.animation = None;
        let Some(start) = first_diff else {
            return Ok(());
        };
        c.previous = None;
        c.skins.independent = true;
        c.mega.poses_dirty = true;
        for (instance, raw) in c.scene.instances[start..]
            .iter_mut()
            .zip(&raw_mats[start..])
        {
            instance.transform = Mat4::from_cols_array(raw);
        }
        let front_hint = (start == 0 && all_changed_front).then_some(true);
        c.plan.refresh_bounds_fast_with_front(&c.scene, front_hint);
        Ok(())
    }
    /// # Errors
    /// Requires one finite vertex record per resident vertex.
    pub fn set_vertices(&mut self, values: &[f32]) -> Result<()> {
        let c = &mut self.content;
        let mut vertices: &[Vertex] = bytemuck::try_cast_slice(values)
            .map_err(|_| anyhow::anyhow!("invalid vertex layout"))?;
        ensure!(
            vertices.len()
                == c.scene
                    .geometries
                    .iter()
                    .map(|g| g.vertices.len())
                    .sum::<usize>()
                && values.iter().all(|x| x.is_finite()),
            "invalid vertex stream"
        );
        // An explicit CPU stream supersedes the rest vertices on the GPU.
        c.skins = skin::Skins::default();
        c.skins.resize_streams(c.scene.geometries.len());
        c.projected_geoms.fill(false);
        for (g, m) in c.scene.geometries.iter_mut().zip(&mut c.meshes) {
            let (new, rest) = vertices.split_at(g.vertices.len());
            vertices = rest;
            m.restore_indices(&self.device, g);
            m.white = new
                .iter()
                .all(|v| v.color.map(f32::to_bits) == [1f32.to_bits(); 4]);
            g.vertices.copy_from_slice(new);
            self.queue
                .write_buffer(&m.vertices, 0, bytemuck::cast_slice(new));
        }
        c.plan.sync_single_models_to_scene(&mut c.scene);
        c.plan.refresh_bounds(&c.scene);
        if !c.mega.batches.is_empty() {
            c.rebuild_mega(&self.device, &self.mega_layout);
        }
        c.previous = None;
        Ok(())
    }
    /// Update a rig from [`crate::rigged_glb`] and upload just its skinned meshes.
    ///
    /// # Errors
    /// The rig must match the resident scene. See [`crate::Rig::pose`].
    pub fn pose(&mut self, rig: &mut crate::Rig, rotations: &[f32]) -> Result<()> {
        let c = &mut self.content;
        ensure!(c.skins.bytes == 0, "use pose_actor for a mounted GPU rig");
        c.plan.sync_single_models_to_scene(&mut c.scene);
        rig.pose(&mut c.scene, rotations)?;
        for id in rig.skinned_geometries() {
            self.queue.write_buffer(
                &c.meshes[id].vertices,
                0,
                bytemuck::cast_slice(&c.scene.geometries[id].vertices),
            );
        }
        c.plan.refresh_bounds(&c.scene);
        c.previous = None;
        Ok(())
    }
    /// Render the live scene off-screen into `scene.textures[tex_id]`, skipping any instances
    /// referencing `tex_id` to prevent feedback loops.
    ///
    /// # Errors
    /// Rejects unknown texture indices or invalid target dimensions.
    #[allow(clippy::too_many_lines)]
    pub fn render_to_texture(
        &mut self,
        tex_id: usize,
        view: &View,
        width: u32,
        height: u32,
    ) -> Result<()> {
        ensure!(
            tex_id < self.content.scene.textures.len(),
            "render_to_texture index out of range"
        );
        let max_dim = self.device.limits().max_texture_dimension_2d.min(4096);
        ensure!(
            (1..=max_dim).contains(&width) && (1..=max_dim).contains(&height),
            "invalid render_to_texture dimensions"
        );
        let target_size = [width, height];
        self.content.surfaces.ensure_render_target(
            &self.device,
            &self.queue,
            &self.mat_layout,
            &self.content.scene,
            tex_id,
            target_size,
        );
        self.sync_env_and_shadow_bindings();
        if self
            .rtt_targets
            .as_ref()
            .is_none_or(|r| r.size != target_size)
        {
            self.rtt_targets = Some(RttTargets::new(
                &self.device,
                target_size,
                self.color,
                &self.post_layout,
                &self.targets.sampler,
                &self.black_tex,
            ));
        }

        let camera = Camera::default();
        let hdr_mode = self.active_hdr_mode();
        let shadow_size = self.shadow_size;
        let has_custom_post = self.post_shader.is_some();
        let force_main;
        {
            let c = &mut self.content;
            c.plan.sync_single_models_to_scene(&mut c.scene);
            c.skins
                .flush_poses(&mut c.actors, &mut c.scene, &mut c.plan);
            c.mega.sync_poses(&self.queue, &c.scene);
            force_main = c.scene.environment.fog_mode != FogMode::None
                || !c.scene.environment.clip_planes.is_empty();
            let mut frame = Frame::new(camera, c.extent, target_size, true);
            frame.view_proj = view.view_projection().to_cols_array_2d();
            frame.eye[..3].copy_from_slice(&view.eye().to_array());
            let vp = view.view_projection();
            let eye = view.eye();
            let (shadow_light_idx, _) = apply_shadow_projection(
                &c.scene.environment,
                c.extent,
                false,
                shadow_size,
                &mut frame,
            );
            c.plan
                .collect_with_options(&c.scene, vp, eye, &[], force_main);
            let inv = vp.inverse();
            let inv_mat = if inv.is_finite() { inv } else { Mat4::IDENTITY };
            let (_, cam_up, cam_fwd) = camera_basis(inv_mat);
            let view_mat = Mat4::look_to_rh(eye, cam_fwd, cam_up);
            let proj_mat = vp * view_mat.inverse();
            let env_block = EnvBlock::from_env(
                &c.scene.environment,
                vp,
                &EnvPackOpts {
                    has_bloom_tex: false,
                    has_depth_tex: false,
                    hdr_mode,
                    shadow_light_idx,
                    shadow_map_size: shadow_size,
                    time_sec: self.last_seconds,
                    has_custom_post,
                    csm_vp: [Mat4::IDENTITY.to_cols_array_2d(); 3],
                    csm_splits: [0.0, 0.0, 0.0, 1.0],
                    point_shadow_pos_range: [0.0, 0.0, 0.0, 10.0],
                    point_shadow_idx: -1.0,
                    point_shadow_near: 0.05,
                    sh9: self.ibl_sh9,
                    pmrem_mip_count: self.pmrem_mip_count,
                    pmrem_band_h: self.pmrem_band_h,
                    pmrem_active: self.has_pmrem,
                    gpu_probe_diffuse: self.gpu_probe_diffuse,
                },
            );
            let cluster = LightCluster::from_env(&c.scene.environment, view_mat, proj_mat);
            self.queue
                .write_buffer(&self.frame, 0, bytemuck::bytes_of(&frame));
            self.queue
                .write_buffer(&self.env_buf, 0, bytemuck::bytes_of(&env_block));
            self.queue
                .write_buffer(&self.cluster_buf, 0, bytemuck::bytes_of(&cluster));
            if c.plan.need_poses {
                self.queue
                    .write_buffer(&c.poses, 0, bytemuck::cast_slice(&c.plan.poses));
            }
            c.skins.upload_visible(
                &self.queue,
                &c.actors,
                &c.scene,
                &c.meshes,
                &c.morphs,
                &c.plan,
                camera,
                vp,
                false,
            );
            if let Some(splats) = &mut self.splats {
                splats.update_for_camera(
                    &self.device,
                    &self.queue,
                    &self.splat_pipeline.bind_layout,
                    vp,
                    eye,
                    target_size,
                );
            }
            c.previous = None;
        }
        self.sync_raw_shader_bindings();
        let rtt = self.rtt_targets.as_ref().context("rtt targets missing")?;
        let dst_view = self
            .content
            .surfaces
            .srgb_view(tex_id)
            .context("render target view missing")?;
        let mut encoder = self
            .device
            .create_command_encoder(&gpu::CommandEncoderDescriptor {
                label: Some("render_to_texture"),
            });
        {
            let mut spass = encoder.begin_render_pass(&gpu::RenderPassDescriptor {
                label: Some("rtt shadow"),
                color_attachments: &[],
                depth_stencil_attachment: Some(gpu::RenderPassDepthStencilAttachment {
                    view: &self.shadow_map,
                    depth_ops: Some(gpu::Operations {
                        load: gpu::LoadOp::Clear(1.0),
                        store: gpu::StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                ..Default::default()
            });
            spass.set_bind_group(2, &self.shadow_pass_env_group, &[]);
            draw_mesh_batches(
                &self.device,
                &mut spass,
                &self.content,
                &mut self.regular,
                &mut self.skinned,
                &mut self.custom_shaders,
                &mut self.raw_shaders,
                &self.camera,
                camera,
                true,
                force_main,
                BatchFilter::Shadow,
                Some(tex_id),
                false,
            );
            draw_mega_batches(
                &self.device,
                &mut spass,
                &self.content,
                &self.regular,
                &self.camera,
                true,
                Some(tex_id),
            );
        }
        {
            let color = [Some(gpu::RenderPassColorAttachment {
                view: &rtt.msaa,
                depth_slice: None,
                resolve_target: Some(&rtt.resolved),
                ops: gpu::Operations {
                    load: gpu::LoadOp::Clear(gpu::Color::TRANSPARENT),
                    store: gpu::StoreOp::Discard,
                },
            })];
            let mut pass = encoder.begin_render_pass(&gpu::RenderPassDescriptor {
                label: Some("rtt geometry"),
                color_attachments: &color,
                depth_stencil_attachment: Some(gpu::RenderPassDepthStencilAttachment {
                    view: &rtt.depth,
                    depth_ops: Some(gpu::Operations {
                        load: gpu::LoadOp::Clear(1.0),
                        store: gpu::StoreOp::Discard,
                    }),
                    stencil_ops: None,
                }),
                ..Default::default()
            });
            pass.set_bind_group(2, &self.shadow_group, &[]);
            draw_mesh_batches(
                &self.device,
                &mut pass,
                &self.content,
                &mut self.regular,
                &mut self.skinned,
                &mut self.custom_shaders,
                &mut self.raw_shaders,
                &self.camera,
                camera,
                false,
                force_main,
                BatchFilter::All,
                Some(tex_id),
                false,
            );
            draw_mega_batches(
                &self.device,
                &mut pass,
                &self.content,
                &self.regular,
                &self.camera,
                false,
                Some(tex_id),
            );
            draw_lines(
                &self.device,
                &mut pass,
                &self.regular,
                &self.camera,
                &self.empty_group,
                &self.shadow_group,
                &self.line_batches,
            );
            draw_sprites(
                &self.device,
                &mut pass,
                &self.regular,
                &self.camera,
                &self.shadow_group,
                &self.content.surfaces,
                &self.sprite_batches,
                Some(tex_id),
            );
            draw_particles(
                &self.device,
                &mut pass,
                &self.regular,
                &self.camera,
                &self.empty_group,
                &self.shadow_group,
                &self.particle_batches,
            );
            draw_splats(
                &self.device,
                &mut pass,
                &self.splat_pipeline,
                self.splats.as_ref(),
            );
        }
        {
            let mut pass = encoder.begin_render_pass(&gpu::RenderPassDescriptor {
                label: Some("rtt finish"),
                color_attachments: &[Some(gpu::RenderPassColorAttachment {
                    view: dst_view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: gpu::Operations {
                        load: gpu::LoadOp::Clear(gpu::Color::BLACK),
                        store: gpu::StoreOp::Store,
                    },
                })],
                ..Default::default()
            });
            let pipe = self.post_shader.as_ref().map_or_else(
                || self.post.rtt_finish(&self.device),
                |p| p.rtt_finish(&self.device, &self.post),
            );
            pass.set_pipeline(pipe);
            pass.set_bind_group(0, &self.camera, &[]);
            pass.set_bind_group(1, &rtt.post, &[]);
            pass.set_bind_group(2, &self.env_group, &[]);
            pass.draw(0..3, 0..1);
        }
        self.queue.submit([encoder.finish()]);
        Ok(())
    }
    /// Capture a 6-face GPU reflection probe around `center` and convert it directly on the GPU
    /// into a live `RGBM` equirectangular environment + 5-mip split-sum `GGX` `PMREM` atlas
    /// (zero synchronous CPU readback, works identically on native and `wasm32` WebGPU).
    ///
    /// Returns the newly registered scene texture ID mounted as `hdr_env_texture`.
    ///
    /// # Errors
    /// Rejects non-finite probe center coordinates.
    #[allow(clippy::too_many_lines, clippy::cast_precision_loss)]
    pub fn capture_reflection_probe(&mut self, center: Vec3, resolution: u32) -> Result<usize> {
        ensure!(center.is_finite(), "non-finite reflection probe center");
        let res = resolution.clamp(32, 128);
        self.sync_env_and_shadow_bindings();
        let near = 0.05_f32;
        let far = (self.content.extent.half.length() * 6.0).clamp(50.0, 500.0);
        let face_vps = cube_face_views(center, near, far);
        let camera = Camera::default();
        let hdr_mode = self.active_hdr_mode();

        // Collect all non-self scene instances once so all 6 cube faces share one pose upload.
        let mut self_excluded = Vec::new();
        let mut probe_batches: Vec<(usize, usize, std::ops::Range<u32>, bool)> = Vec::new();
        let mut probe_poses: Vec<Pose> = Vec::new();
        let force_main;
        {
            let c = &mut self.content;
            c.plan.sync_single_models_to_scene(&mut c.scene);
            c.skins
                .flush_poses(&mut c.actors, &mut c.scene, &mut c.plan);
            force_main = c.scene.environment.fog_mode != FogMode::None
                || !c.scene.environment.clip_planes.is_empty();
            self_excluded.resize(c.scene.instances.len(), false);
            for (i, inst) in c.scene.instances.iter().enumerate() {
                let gb = c.scene.geometries[inst.geometry].bounds();
                let world_c = inst.transform.transform_point3(gb.center);
                let col_max = inst
                    .transform
                    .x_axis
                    .truncate()
                    .length()
                    .max(inst.transform.y_axis.truncate().length())
                    .max(inst.transform.z_axis.truncate().length());
                let max_half = gb.half.max_element() * col_max;
                if world_c.distance(center) < 0.15 && max_half < 2.5 {
                    self_excluded[i] = true;
                }
            }
            for (i, inst) in c.scene.instances.iter().enumerate() {
                if self_excluded[i] {
                    continue;
                }
                let mat = &c.scene.materials[inst.material];
                if mat.transmission > 0.01 {
                    continue;
                }
                let (pose, front) = Pose::from_lit_with_front(inst.transform);
                let start = u32::try_from(probe_poses.len()).context("probe pose overflow")?;
                probe_poses.push(pose);
                probe_batches.push((inst.geometry, inst.material, start..start + 1, front));
            }
            if !probe_poses.is_empty() {
                self.queue
                    .write_buffer(&c.poses, 0, bytemuck::cast_slice(&probe_poses));
            }
            let base_frame = Frame::new(camera, c.extent, [res, res], false);
            for (f, &fvp) in face_vps.iter().enumerate() {
                let mut ff = base_frame;
                ff.view_proj = fvp.to_cols_array_2d();
                ff.eye = [center.x, center.y, center.z, 0.0];
                ff.options = [1.0 / (res as f32), 1.0 / (res as f32), 0.0, 1.0];
                self.queue
                    .write_buffer(&self.point_face_frames[f], 0, bytemuck::bytes_of(&ff));
            }
            let env_block = EnvBlock::from_env(
                &c.scene.environment,
                face_vps[0],
                &EnvPackOpts {
                    has_bloom_tex: false,
                    has_depth_tex: false,
                    hdr_mode,
                    shadow_light_idx: -1.0,
                    shadow_map_size: self.shadow_size,
                    time_sec: self.last_seconds,
                    has_custom_post: false,
                    csm_vp: [Mat4::IDENTITY.to_cols_array_2d(); 3],
                    csm_splits: [0.0, 0.0, 0.0, 1.0],
                    point_shadow_pos_range: [0.0, 0.0, 0.0, 10.0],
                    point_shadow_idx: -1.0,
                    point_shadow_near: 0.05,
                    sh9: self.ibl_sh9,
                    pmrem_mip_count: self.pmrem_mip_count,
                    pmrem_band_h: self.pmrem_band_h,
                    pmrem_active: self.has_pmrem,
                    gpu_probe_diffuse: self.gpu_probe_diffuse,
                },
            );
            // Pass degenerate Mat4::ZERO so every tile mask enables all lights for all 6 faces.
            let cluster = LightCluster::from_env(&c.scene.environment, Mat4::ZERO, Mat4::ZERO);
            self.queue
                .write_buffer(&self.env_buf, 0, bytemuck::bytes_of(&env_block));
            self.queue
                .write_buffer(&self.cluster_buf, 0, bytemuck::bytes_of(&cluster));
        }

        let cube_tex = self.device.create_texture(&gpu::TextureDescriptor {
            label: Some("reflection probe cube"),
            size: gpu::Extent3d {
                width: res,
                height: res,
                depth_or_array_layers: 6,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: gpu::TextureDimension::D2,
            format: self.color,
            usage: gpu::TextureUsages::RENDER_ATTACHMENT | gpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        let face_msaa = image_view(&self.device, [res, res], self.color, 4, false);
        let face_depth = image_view(&self.device, [res, res], DEPTH, 4, false);
        let layer_views: [gpu::TextureView; 6] = std::array::from_fn(|layer| {
            cube_tex.create_view(&gpu::TextureViewDescriptor {
                dimension: Some(gpu::TextureViewDimension::D2),
                base_array_layer: u32::try_from(layer).unwrap_or(0),
                array_layer_count: Some(1),
                ..Default::default()
            })
        });
        let cube_array_view = cube_tex.create_view(&gpu::TextureViewDescriptor {
            dimension: Some(gpu::TextureViewDimension::D2Array),
            base_array_layer: 0,
            array_layer_count: Some(6),
            ..Default::default()
        });
        let probe_group = bind(
            &self.device,
            &self.probe_pipelines.bind_layout,
            &[
                Binding::TextureView(&cube_array_view),
                Binding::Sampler(&self.refraction_sampler),
            ],
        );

        let equirect_tex = self.device.create_texture(&gpu::TextureDescriptor {
            label: Some("probe equirect rgbm"),
            size: gpu::Extent3d {
                width: PROBE_EQUIRECT_W,
                height: PROBE_EQUIRECT_H,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: gpu::TextureDimension::D2,
            format: Format::Rgba8Unorm,
            usage: gpu::TextureUsages::RENDER_ATTACHMENT
                | gpu::TextureUsages::TEXTURE_BINDING
                | gpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        let equirect_view = equirect_tex.create_view(&gpu::TextureViewDescriptor::default());

        let pmrem_tex = self.device.create_texture(&gpu::TextureDescriptor {
            label: Some("probe pmrem atlas"),
            size: gpu::Extent3d {
                width: PROBE_PMREM_W,
                height: PROBE_PMREM_H * PROBE_PMREM_MIPS,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: gpu::TextureDimension::D2,
            format: Format::Rgba8Unorm,
            usage: gpu::TextureUsages::RENDER_ATTACHMENT
                | gpu::TextureUsages::TEXTURE_BINDING
                | gpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        let pmrem_view = pmrem_tex.create_view(&gpu::TextureViewDescriptor::default());

        let bg_clear = probe_clear_color(&self.content.scene.environment);
        let mut encoder = self
            .device
            .create_command_encoder(&gpu::CommandEncoderDescriptor {
                label: Some("capture_reflection_probe"),
            });
        // Ensure shadow map depth is cleared to 1.0 (unoccluded) even if probe runs before first render().
        {
            let _clear_shadow = encoder.begin_render_pass(&gpu::RenderPassDescriptor {
                label: Some("probe clear shadow"),
                color_attachments: &[],
                depth_stencil_attachment: Some(gpu::RenderPassDepthStencilAttachment {
                    view: &self.shadow_map,
                    depth_ops: Some(gpu::Operations {
                        load: gpu::LoadOp::Clear(1.0),
                        store: gpu::StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                ..Default::default()
            });
        }
        for (face, layer_view) in layer_views.iter().enumerate() {
            let color = [Some(gpu::RenderPassColorAttachment {
                view: &face_msaa,
                depth_slice: None,
                resolve_target: Some(layer_view),
                ops: gpu::Operations {
                    load: gpu::LoadOp::Clear(bg_clear),
                    store: gpu::StoreOp::Discard,
                },
            })];
            let mut pass = encoder.begin_render_pass(&gpu::RenderPassDescriptor {
                label: Some("probe face"),
                color_attachments: &color,
                depth_stencil_attachment: Some(gpu::RenderPassDepthStencilAttachment {
                    view: &face_depth,
                    depth_ops: Some(gpu::Operations {
                        load: gpu::LoadOp::Clear(1.0),
                        store: gpu::StoreOp::Discard,
                    }),
                    stencil_ops: None,
                }),
                ..Default::default()
            });
            pass.set_bind_group(0, &self.point_face_groups[face], &[]);
            pass.set_bind_group(2, &self.shadow_group, &[]);
            let c = &self.content;
            for &(geom_idx, mat_idx, ref range, front) in &probe_batches {
                let m = &c.scene.materials[mat_idx];
                let mesh = &c.meshes[geom_idx];
                let kind = Kind::choose_with_fog(m, camera, false, mesh, front, false, force_main);
                let pipe = if let Some(slot) = m.custom_shader
                    && let Some(ksl) = self
                        .custom_shaders
                        .get_mut(slot as usize)
                        .and_then(Option::as_mut)
                {
                    if m.has_custom_pipeline_state() {
                        let state = PipelineStateKey::from_material(kind, m, front, true);
                        ksl.get_custom(&self.device, &self.regular, state).0
                    } else if m.is_blended() {
                        ksl.blend(&self.device, &self.regular)
                    } else {
                        ksl.solid(&self.device, &self.regular)
                    }
                } else if m.has_custom_pipeline_state() {
                    let state = PipelineStateKey::from_material(kind, m, front, true);
                    self.regular.get_custom(&self.device, kind, state).0
                } else {
                    self.regular.get(&self.device, kind)
                };
                pass.set_pipeline(pipe);
                pass.set_bind_group(1, c.surfaces.groups[mat_idx].select(kind.projected()), &[]);
                pass.set_vertex_buffer(0, mesh.vertices.slice(..));
                pass.set_vertex_buffer(
                    1,
                    c.poses
                        .slice(u64::from(range.start) * size_of::<Pose>() as u64..),
                );
                pass.set_index_buffer(mesh.solid.slice(..), mesh.format);
                if mesh.draw_count > 0 {
                    pass.draw_indexed(
                        mesh.draw_start..mesh.draw_start + mesh.draw_count,
                        0,
                        0..range.end - range.start,
                    );
                }
            }
        }
        {
            let mut pass = encoder.begin_render_pass(&gpu::RenderPassDescriptor {
                label: Some("probe cube to equirect"),
                color_attachments: &[Some(gpu::RenderPassColorAttachment {
                    view: &equirect_view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: gpu::Operations {
                        load: gpu::LoadOp::Clear(gpu::Color::BLACK),
                        store: gpu::StoreOp::Store,
                    },
                })],
                ..Default::default()
            });
            pass.set_pipeline(self.probe_pipelines.equirect(&self.device));
            pass.set_bind_group(0, &probe_group, &[]);
            pass.draw(0..3, 0..1);
        }
        {
            let mut pass = encoder.begin_render_pass(&gpu::RenderPassDescriptor {
                label: Some("probe cube to pmrem"),
                color_attachments: &[Some(gpu::RenderPassColorAttachment {
                    view: &pmrem_view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: gpu::Operations {
                        load: gpu::LoadOp::Clear(gpu::Color::BLACK),
                        store: gpu::StoreOp::Store,
                    },
                })],
                ..Default::default()
            });
            pass.set_pipeline(self.probe_pipelines.pmrem(&self.device));
            pass.set_bind_group(0, &probe_group, &[]);
            pass.draw(0..3, 0..1);
        }
        self.queue.submit([encoder.finish()]);

        // Register GPU probe equirect texture into scene textures with zero CPU readback.
        let stub_tex = Texture {
            width: 1,
            height: 1,
            rgba: vec![0, 0, 0, 255],
        };
        let tex_id = self
            .content
            .scene
            .push_texture_with_sampler(stub_tex, TextureSampler::hdr_rgbm());
        self.content.surfaces.push_texture_slot();
        self.content.surfaces.install_probe_linear_texture(
            tex_id,
            equirect_tex,
            [PROBE_EQUIRECT_W, PROBE_EQUIRECT_H],
        );
        self.content.scene.environment.hdr_env_texture = Some(tex_id);
        if self.content.scene.environment.hdr_env_intensity <= 0.0 {
            self.content.scene.environment.hdr_env_intensity = 1.0;
        }
        self.pmrem_tex = Some(pmrem_view);
        self.pmrem_mip_count = PROBE_PMREM_MIPS;
        self.pmrem_band_h = PROBE_PMREM_H;
        self.has_pmrem = true;
        self.gpu_probe_diffuse = true;
        self.env_bindings_dirty = true;
        self.content.previous = None;
        Ok(tex_id)
    }
    /// Render using automatic orbit framing.
    pub fn render(&mut self, out: &gpu::TextureView, camera: Camera, seconds: f32) {
        self.render_from(out, camera, seconds, None);
    }
    fn active_hdr_mode(&self) -> f32 {
        match self.bound_env_tex {
            Some((_, true)) => 2.0,
            Some((_, false)) => 1.0,
            None => 0.0,
        }
    }
    fn has_any_custom_shader(&self) -> bool {
        self.custom_shaders.iter().any(Option::is_some)
    }
    fn has_any_raw_shader(&self) -> bool {
        self.raw_shaders
            .iter()
            .flatten()
            .any(|entry| entry.gpu.is_some())
    }
    fn mark_raw_bind_groups_dirty(&mut self) {
        for entry in self.raw_shaders.iter_mut().flatten() {
            if let Some(gpu) = &mut entry.gpu {
                gpu.bind_group_dirty = true;
            }
        }
    }
    fn sync_raw_shader_bindings(&mut self) {
        if !self.has_any_raw_shader() {
            return;
        }
        let max_verts = self
            .content
            .scene
            .geometries
            .iter()
            .map(|g| g.vertices.len())
            .max()
            .unwrap_or(1);
        let any_needs_custom_attr = self
            .raw_shaders
            .iter()
            .flatten()
            .any(|e| e.gpu.is_some() && !e.desc.custom_attrs.is_empty())
            || self.content.custom_attrs.iter().any(|v| !v.is_empty());
        if any_needs_custom_attr {
            self.content
                .ensure_zero_custom_attr(&self.device, max_verts);
        }
        let float32_filterable = self
            .device
            .features()
            .contains(gpu::Features::FLOAT32_FILTERABLE);
        for entry in self.raw_shaders.iter_mut().flatten() {
            let Some(raw_gpu) = &mut entry.gpu else {
                continue;
            };
            if raw_gpu.bind_group.is_some()
                && !raw_gpu.bind_group_dirty
                && !entry.has_dynamic_targets
            {
                continue;
            }
            for &src in &entry.tex_2d_sources {
                if let TextureBindingSource::Scene2D(idx) = src {
                    let _ = self.content.surfaces.ensure_srgb_view(
                        &self.device,
                        &self.queue,
                        &self.content.scene,
                        idx,
                    );
                }
            }
            let mut views_2d = [&self.black_tex; 8];
            for (slot_idx, &src) in entry.tex_2d_sources.iter().take(8).enumerate() {
                views_2d[slot_idx] = resolve_raw_2d_view(
                    src,
                    &self.content.surfaces,
                    &self.content.scene,
                    &self.targets,
                    &self.user_targets,
                    self.pmrem_tex.as_ref(),
                    &self.black_tex,
                    float32_filterable,
                );
            }
            let tex3d = entry
                .tex_3d_source
                .and_then(|idx| self.content.surfaces.texture_3d(idx))
                .unwrap_or(&self.dummy_3d);
            raw_gpu.bind_group = Some(bind(
                &self.device,
                &self.raw_shader_layout,
                &[
                    raw_gpu.uniform_buf.as_entire_binding(),
                    Binding::Sampler(&self.refraction_sampler),
                    Binding::TextureView(views_2d[0]),
                    Binding::TextureView(views_2d[1]),
                    Binding::TextureView(views_2d[2]),
                    Binding::TextureView(views_2d[3]),
                    Binding::Sampler(&tex3d.sampler),
                    Binding::TextureView(&tex3d.view),
                    Binding::TextureView(views_2d[4]),
                    Binding::TextureView(views_2d[5]),
                    Binding::TextureView(views_2d[6]),
                    Binding::TextureView(views_2d[7]),
                ],
            ));
            raw_gpu.bind_group_dirty = false;
        }
    }
    fn sync_env_and_shadow_bindings(&mut self) {
        let desired_shadow = self.content.scene.environment.shadow_map_size;
        let want_point_shadow = self.content.scene.environment.point_shadow_index.is_some();
        let point_shadow_created = if want_point_shadow && self.point_shadow_map.is_none() {
            self.point_shadow_map = Some(image_view(
                &self.device,
                [POINT_SHADOW_W, POINT_SHADOW_H],
                DEPTH,
                1,
                true,
            ));
            true
        } else {
            false
        };
        let desired_env = self
            .content
            .scene
            .environment
            .hdr_env_texture
            .filter(|&idx| idx < self.content.scene.textures.len())
            .map(|idx| (idx, self.content.scene.texture_sampler(idx).is_hdr_rgbm));
        let shadow_changed = desired_shadow != self.shadow_size;
        let env_changed =
            desired_env != self.bound_env_tex || self.env_bindings_dirty || point_shadow_created;
        if !shadow_changed && !env_changed {
            return;
        }
        if shadow_changed {
            self.shadow_map = image_view(&self.device, [desired_shadow; 2], DEPTH, 1, true);
            self.shadow_size = desired_shadow;
            self.shadow_populated = false;
            self.content.previous = None;
        }
        if let Some((idx, is_rgbm)) = desired_env {
            self.content.surfaces.ensure_env_view(
                &self.device,
                &self.queue,
                &self.content.scene,
                idx,
                is_rgbm,
            );
        }
        let env_view = desired_env
            .and_then(|(idx, is_rgbm)| self.content.surfaces.env_view(idx, is_rgbm))
            .unwrap_or(&self.black_tex);
        let pmrem_view = self.pmrem_tex.as_ref().unwrap_or(&self.black_tex);
        let point_view = self.point_shadow_map.as_ref().unwrap_or(&self.dummy_depth);
        self.env_group = bind(
            &self.device,
            &self.env_layout,
            &[
                self.env_buf.as_entire_binding(),
                Binding::TextureView(env_view),
                Binding::Sampler(&self.env_sampler),
            ],
        );
        self.shadow_group = bind(
            &self.device,
            &self.shadow_layout,
            &[
                Binding::TextureView(&self.shadow_map),
                Binding::Sampler(&self.shadow_sampler),
                self.env_buf.as_entire_binding(),
                Binding::TextureView(env_view),
                Binding::Sampler(&self.env_sampler),
                Binding::TextureView(&self.black_tex),
                Binding::Sampler(&self.refraction_sampler),
                self.cluster_buf.as_entire_binding(),
                Binding::TextureView(pmrem_view),
                Binding::TextureView(point_view),
            ],
        );
        self.shadow_pass_env_group = bind(
            &self.device,
            &self.shadow_layout,
            &[
                Binding::TextureView(&self.dummy_depth),
                Binding::Sampler(&self.shadow_sampler),
                self.env_buf.as_entire_binding(),
                Binding::TextureView(&self.black_tex),
                Binding::Sampler(&self.env_sampler),
                Binding::TextureView(&self.black_tex),
                Binding::Sampler(&self.refraction_sampler),
                self.cluster_buf.as_entire_binding(),
                Binding::TextureView(&self.black_tex),
                Binding::TextureView(&self.dummy_depth),
            ],
        );
        self.bound_env_tex = desired_env;
        self.env_bindings_dirty = false;
        self.targets.invalidate_refraction_group();
    }

    /// Supply a game's own view and projection while keeping the selected light and wireframe settings.
    // Keep the commands in execution order so attachment lifetimes remain explicit.
    #[allow(clippy::too_many_lines, clippy::cast_precision_loss)]
    pub fn render_from(
        &mut self,
        out: &gpu::TextureView,
        camera: Camera,
        seconds: f32,
        view: Option<View>,
    ) {
        self.sync_env_and_shadow_bindings();
        let has_bloom = self.content.scene.environment.bloom_intensity > 0.0;
        let bloom_levels = usize::from(self.content.scene.environment.bloom_mip_levels).clamp(1, 5);
        let has_custom_post = self.post_shader.is_some();
        let raw_needs_depth = self
            .raw_shaders
            .iter()
            .flatten()
            .any(|e| e.gpu.is_some() && e.needs_scene_depth)
            && self
                .device
                .features()
                .contains(gpu::Features::FLOAT32_FILTERABLE);
        let has_depth = (self.content.scene.environment.needs_depth_resolve()
            || has_custom_post
            || raw_needs_depth)
            && self.depth_resolve_supported;
        if has_bloom {
            self.targets.ensure_bloom(
                &self.device,
                self.color,
                &self.post_layout,
                &self.black_tex,
                bloom_levels,
            );
        }
        if has_depth {
            self.targets.ensure_depth(
                &self.device,
                &self.post_layout,
                &self.depth_resolve_layout,
                &self.black_tex,
            );
        }
        if has_bloom && has_depth {
            self.targets
                .ensure_bloom_depth(&self.device, &self.post_layout);
        }
        let target_size = self.targets.size;
        let hdr_mode = self.active_hdr_mode();
        let shadow_size = self.shadow_size;
        let time_changed = self.last_seconds.to_bits() != seconds.to_bits()
            && (self.has_any_custom_shader() || self.has_any_raw_shader() || has_custom_post);
        self.last_seconds = seconds;
        let force_main;
        let mut need_shadow = false;
        let mut use_csm = false;
        let mut need_point_shadow = false;
        let has_raw = self.has_any_raw_shader();
        let has_custom = self.has_any_custom_shader();
        {
            let c = &mut self.content;
            let has_fog = c.scene.environment.fog_mode != FogMode::None;
            let has_clip = !c.scene.environment.clip_planes.is_empty();
            force_main = has_fog || has_clip || has_raw || has_custom;
            if let Some(motion) = &c.animation {
                c.plan.sync_single_models_to_scene(&mut c.scene);
                motion.pose(&mut c.scene, seconds);
                c.plan.invalidate_scene_bounds();
                c.mega.poses_dirty = true;
                c.previous = None;
            }
            let mut frame = Frame::new(
                Camera {
                    yaw: camera.yaw + c.scene.front_yaw,
                    ..camera
                },
                c.extent,
                target_size,
                self.srgb,
            );
            if let Some(view) = view {
                frame.view_proj = view.view_projection().to_cols_array_2d();
                frame.eye[..3].copy_from_slice(&view.eye().to_array());
            }
            let (shadow_light_idx, has_shadow_light) = apply_shadow_projection(
                &c.scene.environment,
                c.extent,
                camera.wireframe,
                shadow_size,
                &mut frame,
            );
            let splat_dirty = self.splats.as_ref().is_some_and(|s| s.dirty);
            let changed = c.previous != Some(frame) || time_changed || splat_dirty;
            if changed {
                c.plan.sync_single_models_to_scene(&mut c.scene);
                c.skins
                    .flush_poses(&mut c.actors, &mut c.scene, &mut c.plan);
                c.mega.sync_poses(&self.queue, &c.scene);
                let vp = Mat4::from_cols_array_2d(&frame.view_proj);
                let eye = Vec3::new(frame.eye[0], frame.eye[1], frame.eye[2]);
                let skip_poses = if !camera.wireframe
                    && camera.light != 3
                    && !c.skins.independent
                    && !force_main
                {
                    c.projected_geoms.as_slice()
                } else {
                    &[]
                };
                c.plan.collect_with_options(
                    &c.scene,
                    vp,
                    eye,
                    skip_poses,
                    camera.light == 3 || force_main,
                );
                let has_any_lit = c.plan.has_lit || c.mega.batches.iter().any(|b| b.has_lit);
                let shadow_requested =
                    !camera.wireframe && (camera.light == 3 || (has_shadow_light && has_any_lit));
                let allow_shadow_pass = c.scene.environment.shadow_auto_update
                    || c.scene.environment.shadow_needs_update
                    || !self.shadow_populated;
                need_shadow = shadow_requested && allow_shadow_pass;
                let inv = vp.inverse();
                let inv_mat = if inv.is_finite() { inv } else { Mat4::IDENTITY };
                let (_, cam_up, cam_fwd) = camera_basis(inv_mat);
                let view_mat = Mat4::look_to_rh(eye, cam_fwd, cam_up);
                let proj_mat = vp * view_mat.inverse();

                let mut csm_vp = [Mat4::IDENTITY.to_cols_array_2d(); 3];
                let mut csm_splits = [0.0, 0.0, 0.0, 1.0];
                let csm_cascades = c.scene.environment.shadow_cascades;
                if need_shadow && csm_cascades >= 2 && shadow_light_idx < -0.5 {
                    use_csm = true;
                    let sun = Vec3::from_slice(&frame.sun[..3]);
                    let (vps, splits) = compute_csm_cascades(
                        inv_mat,
                        eye,
                        cam_fwd,
                        c.extent,
                        sun,
                        (shadow_size / 2).max(1),
                        csm_cascades,
                    );
                    csm_vp = vps;
                    csm_splits = splits;
                    for (ci, &cvp) in csm_vp.iter().enumerate() {
                        let mut cf = frame;
                        cf.light_proj = cvp;
                        self.queue.write_buffer(
                            &self.cascade_frames[ci],
                            0,
                            bytemuck::bytes_of(&cf),
                        );
                    }
                    frame.light_proj = csm_vp[0];
                }
                if need_shadow {
                    self.cached_light_proj = frame.light_proj;
                    self.cached_csm_vp = csm_vp;
                    self.cached_csm_splits = csm_splits;
                } else if shadow_requested && self.shadow_populated {
                    frame.light_proj = self.cached_light_proj;
                    csm_vp = self.cached_csm_vp;
                    csm_splits = self.cached_csm_splits;
                }

                let mut point_shadow_pos_range = [0.0, 0.0, 0.0, 10.0];
                let mut point_shadow_idx = -1.0_f32;
                let mut point_shadow_near = 0.05_f32;
                if !camera.wireframe
                    && let Some(p_idx) = c.scene.environment.point_shadow_index
                    && let Some(pl) = c.scene.environment.lights.get(p_idx as usize)
                    && pl.kind == LightKind::Point
                {
                    let pos = Vec3::from_array(pl.position);
                    let far = pl.range.max(0.5);
                    let near = (far * 0.005).clamp(0.02, 0.25).min(far * 0.25);
                    point_shadow_pos_range = [pos.x, pos.y, pos.z, far];
                    point_shadow_idx = p_idx as f32;
                    point_shadow_near = near;
                    let allow_point = c.scene.environment.shadow_auto_update
                        || c.scene.environment.shadow_needs_update
                        || !self.point_shadow_populated;
                    need_point_shadow = self.point_shadow_map.is_some() && allow_point;
                    if need_point_shadow {
                        let face_vps = cube_face_views(pos, near, far);
                        for (fi, &fvp) in face_vps.iter().enumerate() {
                            let mut pf = frame;
                            pf.light_proj = fvp.to_cols_array_2d();
                            self.queue.write_buffer(
                                &self.point_face_frames[fi],
                                0,
                                bytemuck::bytes_of(&pf),
                            );
                        }
                    }
                }

                let env_block = EnvBlock::from_env(
                    &c.scene.environment,
                    vp,
                    &EnvPackOpts {
                        has_bloom_tex: has_bloom,
                        has_depth_tex: has_depth,
                        hdr_mode,
                        shadow_light_idx,
                        shadow_map_size: shadow_size,
                        time_sec: seconds,
                        has_custom_post,
                        csm_vp,
                        csm_splits,
                        point_shadow_pos_range,
                        point_shadow_idx,
                        point_shadow_near,
                        sh9: self.ibl_sh9,
                        pmrem_mip_count: self.pmrem_mip_count,
                        pmrem_band_h: self.pmrem_band_h,
                        pmrem_active: self.has_pmrem,
                        gpu_probe_diffuse: self.gpu_probe_diffuse,
                    },
                );
                let cluster = LightCluster::from_env(&c.scene.environment, view_mat, proj_mat);
                self.queue
                    .write_buffer(&self.frame, 0, bytemuck::bytes_of(&frame));
                self.queue
                    .write_buffer(&self.env_buf, 0, bytemuck::bytes_of(&env_block));
                self.queue
                    .write_buffer(&self.cluster_buf, 0, bytemuck::bytes_of(&cluster));
                if c.plan.need_poses {
                    self.queue
                        .write_buffer(&c.poses, 0, bytemuck::cast_slice(&c.plan.poses));
                }
                let skin_cam = if force_main {
                    Camera { light: 3, ..camera }
                } else {
                    camera
                };
                c.skins.upload_visible(
                    &self.queue,
                    &c.actors,
                    &c.scene,
                    &c.meshes,
                    &c.morphs,
                    &c.plan,
                    skin_cam,
                    vp,
                    need_shadow || need_point_shadow,
                );
                if let Some(splats) = &mut self.splats {
                    splats.update_for_camera(
                        &self.device,
                        &self.queue,
                        &self.splat_pipeline.bind_layout,
                        vp,
                        eye,
                        target_size,
                    );
                }
                c.previous = Some(frame);
            }
        }
        let has_transmissive = !camera.wireframe
            && self
                .content
                .plan
                .batches
                .iter()
                .any(|b| self.content.scene.materials[b.material].transmission > 0.01);
        let has_raw_scene_color = !camera.wireframe
            && self.content.plan.batches.iter().any(|b| {
                let m = &self.content.scene.materials[b.material];
                m.raw_shader
                    .and_then(|slot| self.raw_shaders.get(slot as usize))
                    .and_then(Option::as_ref)
                    .is_some_and(|e| e.gpu.is_some() && e.needs_scene_color)
            });
        let has_refraction_pass = has_transmissive || has_raw_scene_color;
        let has_blend = !camera.wireframe
            && self.content.plan.batches.iter().any(|b| {
                let m = &self.content.scene.materials[b.material];
                m.is_blended() && m.transmission <= 0.01
            });
        let has_custom_blend = !camera.wireframe
            && self.content.plan.batches.iter().any(|b| {
                let m = &self.content.scene.materials[b.material];
                m.is_blended() && m.transmission <= 0.01 && m.has_custom_pipeline_state()
            });
        let use_wboit = !camera.wireframe
            && self.content.scene.environment.oit_enabled
            && has_blend
            && !has_custom_blend;
        if use_wboit {
            self.targets
                .ensure_oit(&self.device, &self.post_layout, &self.black_tex);
        }
        if has_refraction_pass {
            let env_view = self
                .bound_env_tex
                .and_then(|(idx, is_rgbm)| self.content.surfaces.env_view(idx, is_rgbm))
                .unwrap_or(&self.black_tex);
            let pmrem_view = self.pmrem_tex.as_ref().unwrap_or(&self.black_tex);
            let point_view = self.point_shadow_map.as_ref().unwrap_or(&self.dummy_depth);
            self.targets.ensure_refraction(
                &self.device,
                self.color,
                &self.shadow_layout,
                &self.shadow_map,
                &self.shadow_sampler,
                &self.env_buf,
                env_view,
                &self.env_sampler,
                &self.refraction_sampler,
                &self.cluster_buf,
                pmrem_view,
                point_view,
            );
        }
        self.sync_raw_shader_bindings();
        let t = &self.targets;
        let c = &self.content;
        let mut encoder = self
            .device
            .create_command_encoder(&gpu::CommandEncoderDescriptor::default());
        if need_shadow {
            let mut pass = encoder.begin_render_pass(&gpu::RenderPassDescriptor {
                label: Some("shadow"),
                color_attachments: &[],
                depth_stencil_attachment: Some(gpu::RenderPassDepthStencilAttachment {
                    view: &self.shadow_map,
                    depth_ops: Some(gpu::Operations {
                        load: gpu::LoadOp::Clear(1.),
                        store: gpu::StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                ..Default::default()
            });
            pass.set_bind_group(2, &self.shadow_pass_env_group, &[]);
            if use_csm {
                let half = (shadow_size / 2).max(1);
                let n_quads = usize::from(c.scene.environment.shadow_cascades.clamp(2, 3));
                let quads = [(0, 0), (half, 0), (0, half)];
                for (ci, &(qx, qy)) in quads.iter().take(n_quads).enumerate() {
                    pass.set_viewport(qx as f32, qy as f32, half as f32, half as f32, 0.0, 1.0);
                    pass.set_scissor_rect(qx, qy, half, half);
                    draw_mesh_batches(
                        &self.device,
                        &mut pass,
                        c,
                        &mut self.regular,
                        &mut self.skinned,
                        &mut self.custom_shaders,
                        &mut self.raw_shaders,
                        &self.cascade_groups[ci],
                        camera,
                        true,
                        force_main,
                        BatchFilter::Shadow,
                        None,
                        false,
                    );
                    draw_mega_batches(
                        &self.device,
                        &mut pass,
                        c,
                        &self.regular,
                        &self.cascade_groups[ci],
                        true,
                        None,
                    );
                }
            } else {
                draw_mesh_batches(
                    &self.device,
                    &mut pass,
                    c,
                    &mut self.regular,
                    &mut self.skinned,
                    &mut self.custom_shaders,
                    &mut self.raw_shaders,
                    &self.camera,
                    camera,
                    true,
                    force_main,
                    BatchFilter::Shadow,
                    None,
                    false,
                );
                draw_mega_batches(
                    &self.device,
                    &mut pass,
                    c,
                    &self.regular,
                    &self.camera,
                    true,
                    None,
                );
            }
        }
        if need_point_shadow && let Some(point_view) = &self.point_shadow_map {
            let mut pass = encoder.begin_render_pass(&gpu::RenderPassDescriptor {
                label: Some("point shadow"),
                color_attachments: &[],
                depth_stencil_attachment: Some(gpu::RenderPassDepthStencilAttachment {
                    view: point_view,
                    depth_ops: Some(gpu::Operations {
                        load: gpu::LoadOp::Clear(1.0),
                        store: gpu::StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                ..Default::default()
            });
            pass.set_bind_group(2, &self.shadow_pass_env_group, &[]);
            let tiles = [
                (0, 0),
                (POINT_SHADOW_TILE, 0),
                (POINT_SHADOW_TILE * 2, 0),
                (0, POINT_SHADOW_TILE),
                (POINT_SHADOW_TILE, POINT_SHADOW_TILE),
                (POINT_SHADOW_TILE * 2, POINT_SHADOW_TILE),
            ];
            let ts = POINT_SHADOW_TILE as f32;
            for (fi, &(tx, ty)) in tiles.iter().enumerate() {
                pass.set_viewport(tx as f32, ty as f32, ts, ts, 0.0, 1.0);
                pass.set_scissor_rect(tx, ty, POINT_SHADOW_TILE, POINT_SHADOW_TILE);
                draw_mesh_batches(
                    &self.device,
                    &mut pass,
                    c,
                    &mut self.regular,
                    &mut self.skinned,
                    &mut self.custom_shaders,
                    &mut self.raw_shaders,
                    &self.point_face_groups[fi],
                    camera,
                    true,
                    force_main,
                    BatchFilter::Shadow,
                    None,
                    false,
                );
                draw_mega_batches(
                    &self.device,
                    &mut pass,
                    c,
                    &self.regular,
                    &self.point_face_groups[fi],
                    true,
                    None,
                );
            }
        }

        let keep_depth_after_geom = has_depth || use_wboit;
        if has_refraction_pass
            && let (Some(refr_view), Some(refr_group)) = (&t.refraction_view, &t.refraction_group)
        {
            {
                let opaque_color = [Some(gpu::RenderPassColorAttachment {
                    view: &t.msaa,
                    depth_slice: None,
                    resolve_target: Some(refr_view),
                    ops: gpu::Operations {
                        load: gpu::LoadOp::Clear(gpu::Color::TRANSPARENT),
                        store: gpu::StoreOp::Store,
                    },
                })];
                let mut pass = encoder.begin_render_pass(&gpu::RenderPassDescriptor {
                    label: Some("geometry opaque"),
                    color_attachments: &opaque_color,
                    depth_stencil_attachment: Some(gpu::RenderPassDepthStencilAttachment {
                        view: &t.depth,
                        depth_ops: Some(gpu::Operations {
                            load: gpu::LoadOp::Clear(1.),
                            store: gpu::StoreOp::Store,
                        }),
                        stencil_ops: None,
                    }),
                    ..Default::default()
                });
                pass.set_bind_group(2, &self.shadow_group, &[]);
                draw_mesh_batches(
                    &self.device,
                    &mut pass,
                    c,
                    &mut self.regular,
                    &mut self.skinned,
                    &mut self.custom_shaders,
                    &mut self.raw_shaders,
                    &self.camera,
                    camera,
                    false,
                    force_main,
                    BatchFilter::OpaqueOnly,
                    None,
                    false,
                );
                if !camera.wireframe {
                    draw_mega_batches(
                        &self.device,
                        &mut pass,
                        c,
                        &self.regular,
                        &self.camera,
                        false,
                        None,
                    );
                }
            }
            {
                let trans_color = [Some(gpu::RenderPassColorAttachment {
                    view: &t.msaa,
                    depth_slice: None,
                    resolve_target: Some(&t.resolved),
                    ops: gpu::Operations {
                        load: gpu::LoadOp::Load,
                        store: gpu::StoreOp::Discard,
                    },
                })];
                let mut pass = encoder.begin_render_pass(&gpu::RenderPassDescriptor {
                    label: Some("geometry transmissive"),
                    color_attachments: &trans_color,
                    depth_stencil_attachment: Some(gpu::RenderPassDepthStencilAttachment {
                        view: &t.depth,
                        depth_ops: Some(gpu::Operations {
                            load: gpu::LoadOp::Load,
                            store: if keep_depth_after_geom {
                                gpu::StoreOp::Store
                            } else {
                                gpu::StoreOp::Discard
                            },
                        }),
                        stencil_ops: None,
                    }),
                    ..Default::default()
                });
                pass.set_bind_group(2, refr_group, &[]);
                draw_mesh_batches(
                    &self.device,
                    &mut pass,
                    c,
                    &mut self.regular,
                    &mut self.skinned,
                    &mut self.custom_shaders,
                    &mut self.raw_shaders,
                    &self.camera,
                    camera,
                    false,
                    force_main,
                    BatchFilter::TransmissiveOnly,
                    None,
                    false,
                );
                if !use_wboit {
                    draw_mesh_batches(
                        &self.device,
                        &mut pass,
                        c,
                        &mut self.regular,
                        &mut self.skinned,
                        &mut self.custom_shaders,
                        &mut self.raw_shaders,
                        &self.camera,
                        camera,
                        false,
                        force_main,
                        BatchFilter::BlendOnly,
                        None,
                        false,
                    );
                }
                draw_lines(
                    &self.device,
                    &mut pass,
                    &self.regular,
                    &self.camera,
                    &self.empty_group,
                    refr_group,
                    &self.line_batches,
                );
                draw_sprites(
                    &self.device,
                    &mut pass,
                    &self.regular,
                    &self.camera,
                    refr_group,
                    &c.surfaces,
                    &self.sprite_batches,
                    None,
                );
                draw_particles(
                    &self.device,
                    &mut pass,
                    &self.regular,
                    &self.camera,
                    &self.empty_group,
                    refr_group,
                    &self.particle_batches,
                );
                draw_splats(
                    &self.device,
                    &mut pass,
                    &self.splat_pipeline,
                    self.splats.as_ref(),
                );
            }
        } else {
            let color = [Some(gpu::RenderPassColorAttachment {
                view: &t.msaa,
                depth_slice: None,
                resolve_target: Some(&t.resolved),
                ops: gpu::Operations {
                    load: gpu::LoadOp::Clear(gpu::Color::TRANSPARENT),
                    store: gpu::StoreOp::Discard,
                },
            })];
            let mut pass = encoder.begin_render_pass(&gpu::RenderPassDescriptor {
                label: Some("geometry"),
                color_attachments: &color,
                depth_stencil_attachment: Some(gpu::RenderPassDepthStencilAttachment {
                    view: &t.depth,
                    depth_ops: Some(gpu::Operations {
                        load: gpu::LoadOp::Clear(1.),
                        store: if keep_depth_after_geom {
                            gpu::StoreOp::Store
                        } else {
                            gpu::StoreOp::Discard
                        },
                    }),
                    stencil_ops: None,
                }),
                ..Default::default()
            });
            pass.set_bind_group(2, &self.shadow_group, &[]);
            let filter = if use_wboit {
                BatchFilter::OpaqueOnly
            } else {
                BatchFilter::All
            };
            draw_mesh_batches(
                &self.device,
                &mut pass,
                c,
                &mut self.regular,
                &mut self.skinned,
                &mut self.custom_shaders,
                &mut self.raw_shaders,
                &self.camera,
                camera,
                false,
                force_main,
                filter,
                None,
                false,
            );
            if !camera.wireframe {
                draw_mega_batches(
                    &self.device,
                    &mut pass,
                    c,
                    &self.regular,
                    &self.camera,
                    false,
                    None,
                );
            }
            draw_lines(
                &self.device,
                &mut pass,
                &self.regular,
                &self.camera,
                &self.empty_group,
                &self.shadow_group,
                &self.line_batches,
            );
            draw_sprites(
                &self.device,
                &mut pass,
                &self.regular,
                &self.camera,
                &self.shadow_group,
                &c.surfaces,
                &self.sprite_batches,
                None,
            );
            draw_particles(
                &self.device,
                &mut pass,
                &self.regular,
                &self.camera,
                &self.empty_group,
                &self.shadow_group,
                &self.particle_batches,
            );
            draw_splats(
                &self.device,
                &mut pass,
                &self.splat_pipeline,
                self.splats.as_ref(),
            );
        }
        if use_wboit && let Some(oit) = &t.oit {
            {
                let oit_attachments = [
                    Some(gpu::RenderPassColorAttachment {
                        view: &oit.accum_msaa,
                        depth_slice: None,
                        resolve_target: Some(&oit.accum_view),
                        ops: gpu::Operations {
                            load: gpu::LoadOp::Clear(gpu::Color::TRANSPARENT),
                            store: gpu::StoreOp::Discard,
                        },
                    }),
                    Some(gpu::RenderPassColorAttachment {
                        view: &oit.reveal_msaa,
                        depth_slice: None,
                        resolve_target: Some(&oit.reveal_view),
                        ops: gpu::Operations {
                            load: gpu::LoadOp::Clear(gpu::Color::WHITE),
                            store: gpu::StoreOp::Discard,
                        },
                    }),
                ];
                let mut pass = encoder.begin_render_pass(&gpu::RenderPassDescriptor {
                    label: Some("wboit accum"),
                    color_attachments: &oit_attachments,
                    depth_stencil_attachment: Some(gpu::RenderPassDepthStencilAttachment {
                        view: &t.depth,
                        depth_ops: Some(gpu::Operations {
                            load: gpu::LoadOp::Load,
                            store: if has_depth {
                                gpu::StoreOp::Store
                            } else {
                                gpu::StoreOp::Discard
                            },
                        }),
                        stencil_ops: None,
                    }),
                    ..Default::default()
                });
                pass.set_bind_group(2, &self.shadow_group, &[]);
                draw_mesh_batches(
                    &self.device,
                    &mut pass,
                    c,
                    &mut self.regular,
                    &mut self.skinned,
                    &mut self.custom_shaders,
                    &mut self.raw_shaders,
                    &self.camera,
                    camera,
                    false,
                    force_main,
                    BatchFilter::BlendOnly,
                    None,
                    true,
                );
            }
            {
                let mut pass = encoder.begin_render_pass(&gpu::RenderPassDescriptor {
                    label: Some("wboit compose"),
                    color_attachments: &[Some(gpu::RenderPassColorAttachment {
                        view: &t.resolved,
                        depth_slice: None,
                        resolve_target: None,
                        ops: gpu::Operations {
                            load: gpu::LoadOp::Load,
                            store: gpu::StoreOp::Store,
                        },
                    })],
                    ..Default::default()
                });
                pass.set_pipeline(self.post.wboit_compose(&self.device));
                pass.set_bind_group(0, &self.camera, &[]);
                pass.set_bind_group(1, &oit.compose_group, &[]);
                pass.set_bind_group(2, &self.env_group, &[]);
                pass.draw(0..3, 0..1);
            }
        }
        if has_depth && let Some(depth_rt) = &t.depth_rt {
            encode_depth_resolve(&self.device, &mut encoder, &self.post, depth_rt);
        }
        if has_bloom && let Some(bloom) = &t.bloom {
            encode_bloom_passes(
                &self.device,
                &mut encoder,
                &self.post,
                &self.camera,
                &self.env_group,
                &t.post,
                bloom,
            );
        }
        let finish_group = match (has_bloom, has_depth) {
            (true, true) => t.post_bloom_depth.as_ref().unwrap_or(&t.post),
            (true, false) => t.bloom.as_ref().map_or(&t.post, |b| &b.post_with_bloom),
            (false, true) => t.depth_rt.as_ref().map_or(&t.post, |d| &d.post_with_depth),
            (false, false) => &t.post,
        };
        {
            let mut pass = encoder.begin_render_pass(&gpu::RenderPassDescriptor {
                label: Some("studio finish"),
                color_attachments: &[Some(gpu::RenderPassColorAttachment {
                    view: out,
                    depth_slice: None,
                    resolve_target: None,
                    ops: gpu::Operations {
                        load: gpu::LoadOp::Clear(gpu::Color::BLACK),
                        store: gpu::StoreOp::Store,
                    },
                })],
                ..Default::default()
            });
            let finish_pipe = self
                .post_shader
                .as_ref()
                .map_or_else(|| self.post.finish(), KslPostPipeline::finish);
            pass.set_pipeline(finish_pipe);
            pass.set_bind_group(0, &self.camera, &[]);
            pass.set_bind_group(1, finish_group, &[]);
            pass.set_bind_group(2, &self.env_group, &[]);
            pass.draw(0..3, 0..1);
        }
        self.queue.submit([encoder.finish()]);
        if need_shadow {
            self.shadow_populated = true;
            self.content.scene.environment.shadow_needs_update = false;
        }
        if need_point_shadow {
            self.point_shadow_populated = true;
            self.content.scene.environment.shadow_needs_update = false;
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum BatchFilter {
    Shadow,
    All,
    OpaqueOnly,
    TransmissiveOnly,
    BlendOnly,
}

impl BatchFilter {
    fn matches(self, m: &Material, raw_shaders: &[Option<RawShaderEntry>]) -> bool {
        let blended = m.is_blended();
        let raw_needs_color = m
            .raw_shader
            .and_then(|s| raw_shaders.get(s as usize))
            .and_then(Option::as_ref)
            .is_some_and(|e| e.gpu.is_some() && e.needs_scene_color);
        match self {
            Self::Shadow => !blended && m.transmission <= 0.5,
            Self::All => true,
            Self::OpaqueOnly => !blended && m.transmission <= 0.01 && !raw_needs_color,
            Self::TransmissiveOnly => m.transmission > 0.01 || (!blended && raw_needs_color),
            Self::BlendOnly => blended && m.transmission <= 0.01,
        }
    }
}

fn probe_clear_color(env: &EnvironmentConfig) -> gpu::Color {
    match env.sky_mode {
        SkyMode::Solid => gpu::Color {
            r: f64::from(env.sky_color[0]),
            g: f64::from(env.sky_color[1]),
            b: f64::from(env.sky_color[2]),
            a: 1.0,
        },
        SkyMode::Atmospheric => gpu::Color {
            r: 0.25,
            g: 0.45,
            b: 0.80,
            a: 1.0,
        },
        SkyMode::Sunset => gpu::Color {
            r: 0.55,
            g: 0.22,
            b: 0.14,
            a: 1.0,
        },
        SkyMode::NightStars => gpu::Color {
            r: 0.01,
            g: 0.015,
            b: 0.035,
            a: 1.0,
        },
        SkyMode::Backdrop => gpu::Color {
            r: 0.03,
            g: 0.035,
            b: 0.05,
            a: 1.0,
        },
    }
}

fn cube_face_views(center: Vec3, near: f32, far: f32) -> [Mat4; 6] {
    let proj = Mat4::perspective_rh(std::f32::consts::FRAC_PI_2, 1.0, near, far);
    let dirs: [(Vec3, Vec3); 6] = [
        (Vec3::X, Vec3::Y),
        (Vec3::NEG_X, Vec3::Y),
        (Vec3::Y, Vec3::Z),
        (Vec3::NEG_Y, Vec3::NEG_Z),
        (Vec3::Z, Vec3::Y),
        (Vec3::NEG_Z, Vec3::Y),
    ];
    dirs.map(|(fwd, up)| proj * Mat4::look_to_rh(center, fwd, up))
}

#[allow(clippy::cast_precision_loss)]
fn compute_csm_cascades(
    inv_vp: Mat4,
    eye: Vec3,
    cam_fwd: Vec3,
    extent: Bounds,
    sun_in: Vec3,
    quad_res: u32,
    cascade_count: u8,
) -> ([[[f32; 4]; 4]; 3], [f32; 4]) {
    let n_cascades = usize::from(cascade_count.clamp(2, 3));
    let sun = sun_in.try_normalize().unwrap_or(Vec3::Y);
    let up = if sun.y.abs() > 0.99 { Vec3::Z } else { Vec3::Y };
    let near_d = unproject(inv_vp, Vec3::new(0.0, 0.0, 0.0))
        .map_or(0.1, |p| (p - eye).dot(cam_fwd))
        .clamp(0.05, 5.0);
    let cam_far = unproject(inv_vp, Vec3::new(0.0, 0.0, 1.0))
        .map_or(100.0, |p| (p - eye).dot(cam_fwd))
        .max(near_d + 2.0);
    let extent_r = extent.half.length().max(1.0);
    let scene_far = (extent.center - eye).length() + extent_r * 1.4;
    let effective_far = cam_far
        .min(scene_far.max(near_d + 6.0))
        .clamp(near_d + 2.0, 300.0);

    let lambda = 0.65_f32;
    let ratio = effective_far / near_d;
    let mut splits = [near_d, effective_far, effective_far, effective_far];
    for (i, slot) in splits.iter_mut().enumerate().take(n_cascades).skip(1) {
        let frac = (i as f32) / (n_cascades as f32);
        let c_log = near_d * ratio.powf(frac);
        let c_uni = near_d + (effective_far - near_d) * frac;
        *slot = lambda * c_log + (1.0 - lambda) * c_uni;
    }

    let ndc_corners = [(-1.0_f32, -1.0_f32), (1.0, -1.0), (-1.0, 1.0), (1.0, 1.0)];
    let mut ray_dirs = [cam_fwd; 4];
    let mut ray_cos = [1.0_f32; 4];
    for (k, &(nx, ny)) in ndc_corners.iter().enumerate() {
        if let (Some(p0), Some(p1)) = (
            unproject(inv_vp, Vec3::new(nx, ny, 0.0)),
            unproject(inv_vp, Vec3::new(nx, ny, 0.99)),
        ) && let Some(dir) = (p1 - p0).try_normalize()
        {
            ray_dirs[k] = dir;
            ray_cos[k] = dir.dot(cam_fwd).max(0.15);
        }
    }

    let mut vps = [Mat4::IDENTITY.to_cols_array_2d(); 3];
    for c in 0..n_cascades {
        let d0 = splits[c];
        let d1 = splits[c + 1];
        let mut corners = [Vec3::ZERO; 8];
        let mut center = Vec3::ZERO;
        for k in 0..4 {
            let near_c = eye + ray_dirs[k] * (d0 / ray_cos[k]);
            let far_c = eye + ray_dirs[k] * (d1 / ray_cos[k]);
            corners[k] = near_c;
            corners[k + 4] = far_c;
            center += near_c + far_c;
        }
        center *= 0.125;
        let mut radius = 0.5_f32;
        for pt in &corners {
            radius = radius.max((*pt - center).length());
        }
        radius *= 1.06;
        let z_pull = radius.max(extent_r).max(2.0) * 2.5;
        let light_view = Mat4::look_at_rh(center + sun * z_pull, center, up);
        let texel = (2.0 * radius) / (quad_res.max(1) as f32);
        let ls = light_view.transform_point3(center);
        let shift_horiz = (ls.x / texel).round() * texel - ls.x;
        let shift_vert = (ls.y / texel).round() * texel - ls.y;
        let snapped = Mat4::from_translation(Vec3::new(shift_horiz, shift_vert, 0.0)) * light_view;
        let vp = Mat4::orthographic_rh(
            -radius,
            radius,
            -radius,
            radius,
            0.01 * z_pull,
            z_pull + radius * 2.5 + extent_r,
        ) * snapped;
        vps[c] = vp.to_cols_array_2d();
    }
    if n_cascades == 2 {
        vps[2] = vps[1];
    }

    (vps, [splits[1], splits[2], splits[3], n_cascades as f32])
}

#[allow(clippy::cast_precision_loss)]
fn build_bounded_ortho_shadow(sun: Vec3, center: Vec3, bounds: [f32; 6], shadow_size: u32) -> Mat4 {
    let [min_x, max_x, min_y, max_y, near, far] = bounds;
    let dir_to_sun = sun.try_normalize().unwrap_or(Vec3::Y);
    let up = if dir_to_sun.y.abs() > 0.99 {
        Vec3::Z
    } else {
        Vec3::Y
    };
    let mid = (near + far) * 0.5;
    let light_view = Mat4::look_to_rh(center + dir_to_sun * mid, -dir_to_sun, up);
    let res = shadow_size.max(1) as f32;
    let texel_x = (max_x - min_x) / res;
    let texel_y = (max_y - min_y) / res;
    let origin_ls = light_view.transform_point3(Vec3::ZERO);
    let shift_x = if texel_x > 1e-6 {
        (origin_ls.x / texel_x).round() * texel_x - origin_ls.x
    } else {
        0.0
    };
    let shift_y = if texel_y > 1e-6 {
        (origin_ls.y / texel_y).round() * texel_y - origin_ls.y
    } else {
        0.0
    };
    let snapped = Mat4::from_translation(Vec3::new(shift_x, shift_y, 0.0)) * light_view;
    Mat4::orthographic_rh(min_x, max_x, min_y, max_y, near, far) * snapped
}

fn apply_shadow_projection(
    env: &EnvironmentConfig,
    extent: Bounds,
    wireframe: bool,
    shadow_size: u32,
    frame: &mut Frame,
) -> (f32, bool) {
    if let Some(spot_idx) = env.spot_shadow_index
        && let Some(spot) = env.lights.get(usize::from(spot_idx))
        && spot.kind == LightKind::Spot
    {
        let pos = Vec3::from_array(spot.position);
        let dir = Vec3::from_array(spot.normalized_direction());
        let up = if dir.y.abs() > 0.99 { Vec3::Z } else { Vec3::Y };
        let fov = (spot.outer_cone * 2.0).clamp(0.1, std::f32::consts::PI - 0.05);
        let far = spot.range.max(0.5);
        let near = (far * 0.01).clamp(0.05, 0.5).min(far * 0.5);
        let light_proj =
            Mat4::perspective_rh(fov, 1.0, near, far) * Mat4::look_at_rh(pos, pos + dir, up);
        frame.light_proj = light_proj.to_cols_array_2d();
        return (f32::from(spot_idx), true);
    }
    if let Some(dir_light) = env.lights.iter().find(|l| l.kind == LightKind::Directional) {
        let sun = -Vec3::from_array(dir_light.normalized_direction());
        let light_proj = if let Some(bounds) = env.shadow_bounds {
            build_bounded_ortho_shadow(sun, extent.center, bounds, shadow_size)
        } else {
            let up = if sun.y.abs() > 0.99 { Vec3::Z } else { Vec3::Y };
            let radius = extent.half.length().max(0.0001);
            Mat4::orthographic_rh(
                -radius,
                radius,
                -radius,
                radius,
                0.01 * radius,
                4.0 * radius,
            ) * Mat4::look_at_rh(extent.center + sun * radius * 2., extent.center, up)
        };
        frame.light_proj = light_proj.to_cols_array_2d();
        frame.sun = sun.extend(f32::from(wireframe)).to_array();
        return (-1.0, true);
    }
    if env.lights.is_empty()
        && let Some(bounds) = env.shadow_bounds
    {
        let sun = Vec3::from_slice(&frame.sun[..3]);
        frame.light_proj =
            build_bounded_ortho_shadow(sun, extent.center, bounds, shadow_size).to_cols_array_2d();
    }
    (-1.0, env.lights.is_empty())
}

fn batch_uniform_handedness(batch: &plan::Batch, poses: &[Pose]) -> bool {
    if batch.front {
        return true;
    }
    let start = batch.range.start as usize;
    let end = batch.range.end as usize;
    if end.saturating_sub(start) <= 1 {
        return true;
    }
    poses.get(start..end).is_some_and(|slice| {
        slice.iter().all(|p| {
            let x = Vec3::new(p.model[0][0], p.model[0][1], p.model[0][2]);
            let y = Vec3::new(p.model[1][0], p.model[1][1], p.model[1][2]);
            let z = Vec3::new(p.model[2][0], p.model[2][1], p.model[2][2]);
            x.dot(y.cross(z)) <= 0.0
        })
    })
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum BoundPipe {
    Standard(bool, Kind),
    CustomState(bool, PipelineStateKey),
    Ksl(usize, u8),
    KslCustom(usize, PipelineStateKey),
    Raw(usize, RawPipelineKey),
}

fn custom_attr_instanced_mask(scene: &Scene, geom_idx: usize) -> u8 {
    let Some(attrs) = scene.geometry_custom_attrs.get(geom_idx) else {
        return 0;
    };
    let mut mask = 0u8;
    for (slot, attr) in attrs.iter().take(MAX_CUSTOM_VERTEX_ATTRS).enumerate() {
        if attr.divisor > 0 {
            mask |= 1u8 << slot;
        }
    }
    mask
}

#[allow(
    clippy::too_many_arguments,
    clippy::fn_params_excessive_bools,
    clippy::too_many_lines
)]
fn draw_mesh_batches(
    d: &gpu::Device,
    pass: &mut gpu::RenderPass<'_>,
    c: &Resident,
    regular: &mut Pipelines,
    skinned: &mut Pipelines,
    custom_shaders: &mut [Option<KslMaterialPipeline>],
    raw_shaders: &mut [Option<RawShaderEntry>],
    camera_group: &gpu::BindGroup,
    camera: Camera,
    shadow: bool,
    force_main: bool,
    filter: BatchFilter,
    skip_tex: Option<usize>,
    wboit: bool,
) {
    let mut bound_packed: Option<skin::PackedKey> = None;
    let mut bound_pipeline: Option<BoundPipe> = None;
    let mut bound_group0 = None;
    let mut bound_mat = None;
    let mut bound_morph: Option<usize> = None;
    let allow_mega = !camera.wireframe
        && c.scene.environment.active_layer_mask == u32::MAX
        && c.scene.environment.override_material.is_none();
    for batch in &c.plan.batches {
        if allow_mega && c.mega.covers_material(batch.material) {
            continue;
        }
        let m = &c.scene.materials[batch.material];
        if !filter.matches(m, raw_shaders) {
            continue;
        }
        if let Some(skip_id) = skip_tex
            && material_uses_texture(m, skip_id)
        {
            continue;
        }
        let mesh = &c.meshes[batch.geometry];
        let stream = c.skins.get(batch.geometry);
        let is_skinned = stream.is_some();

        // Unrestricted raw WGSL shader path (falls through cleanly when GLSL-only or shadow/wire).
        if !shadow
            && !camera.wireframe
            && !wboit
            && let Some(slot) = m.raw_shader
            && let Some(entry) = raw_shaders.get_mut(slot as usize).and_then(Option::as_mut)
            && let Some(raw_gpu) = &mut entry.gpu
            && raw_gpu.has_mesh_vertex()
            && raw_gpu.bind_group.is_some()
        {
            let use_skin = is_skinned && entry.desc.supports_skinning;
            let base_kind = if m.is_blended() {
                Kind::Blend
            } else {
                Kind::Solid
            };
            let uniform_hand = batch_uniform_handedness(batch, &c.plan.poses);
            let state = PipelineStateKey::from_material(base_kind, m, batch.front, uniform_hand);
            let geom_attr_len = c.custom_attrs.get(batch.geometry).map_or(0, Vec::len);
            let max_slots = if use_skin { 3 } else { MAX_CUSTOM_VERTEX_ATTRS };
            let attr_count = u8::try_from(
                entry
                    .desc
                    .custom_attrs
                    .len()
                    .max(geom_attr_len)
                    .min(max_slots),
            )
            .unwrap_or(0);
            let inst_mask = custom_attr_instanced_mask(&c.scene, batch.geometry)
                & if use_skin { 0x07 } else { 0x0f };
            let raw_key = RawPipelineKey {
                skinned: use_skin,
                custom_attrs: attr_count,
                custom_attr_instanced: inst_mask,
                state,
            };
            let pipe_layout = if use_skin {
                &skinned.raw_main
            } else {
                &regular.raw_main
            };
            let bound_key = BoundPipe::Raw(slot as usize, raw_key);
            if bound_pipeline != Some(bound_key) {
                let (pipe, _) = raw_gpu.get_or_create(d, pipe_layout, regular.color, raw_key);
                pass.set_pipeline(pipe);
                bound_pipeline = Some(bound_key);
            }
            if use_skin && let Some(stream) = stream {
                let g0 = Group0::Skin(stream.source);
                if bound_group0 != Some(g0) {
                    pass.set_bind_group(0, &stream.group, &[]);
                    bound_group0 = Some(g0);
                }
                let packed = c.skins.mesh(stream);
                pass.set_vertex_buffer(2, packed.vertices.slice(stream.offset..));
            } else if bound_group0 != Some(Group0::Camera) {
                pass.set_bind_group(0, camera_group, &[]);
                bound_group0 = Some(Group0::Camera);
            }
            if let Some(bg) = &raw_gpu.bind_group {
                pass.set_bind_group(1, bg, &[]);
                bound_mat = None;
            }
            bound_packed = None;
            pass.set_vertex_buffer(0, mesh.vertices.slice(..));
            pass.set_vertex_buffer(
                1,
                c.poses
                    .slice(u64::from(batch.range.start) * size_of::<Pose>() as u64..),
            );
            let attr_base: u32 = if use_skin { 3 } else { 2 };
            let geom_bufs = c.custom_attrs.get(batch.geometry).map(Vec::as_slice);
            for a_idx in 0..usize::from(attr_count) {
                let slot_idx = attr_base + u32::try_from(a_idx).unwrap_or(0);
                if let Some(buf) = geom_bufs.and_then(|v| v.get(a_idx)) {
                    pass.set_vertex_buffer(slot_idx, buf.slice(..));
                } else if let Some((zero_buf, _)) = &c.zero_custom_attr {
                    pass.set_vertex_buffer(slot_idx, zero_buf.slice(..));
                }
            }
            pass.set_index_buffer(mesh.solid.slice(..), mesh.format);
            if mesh.draw_count > 0 {
                pass.draw_indexed(
                    mesh.draw_start..mesh.draw_start + mesh.draw_count,
                    0,
                    0..batch.range.end - batch.range.start,
                );
            }
            continue;
        }

        let morph = c.morphs.get(batch.geometry).and_then(Option::as_ref);
        let use_ksl = !is_skinned
            && morph.is_none()
            && !camera.wireframe
            && m.custom_shader
                .and_then(|s| custom_shaders.get(s as usize).and_then(Option::as_ref))
                .is_some();

        if use_ksl
            && let Some(slot) = m.custom_shader
            && let Some(ksl_pipe) = custom_shaders
                .get_mut(slot as usize)
                .and_then(Option::as_mut)
        {
            if shadow && !ksl_pipe.has_vertex_offset {
                // Fall through to fast standard shadow pipeline when KSL does not displace vertices.
            } else {
                if !shadow && !wboit && m.has_custom_pipeline_state() {
                    let base_kind = if m.is_blended() {
                        Kind::Blend
                    } else {
                        Kind::Solid
                    };
                    let uniform_hand = batch_uniform_handedness(batch, &c.plan.poses);
                    let state =
                        PipelineStateKey::from_material(base_kind, m, batch.front, uniform_hand);
                    let key = BoundPipe::KslCustom(slot as usize, state);
                    if bound_pipeline != Some(key) {
                        let (pipe, _) = ksl_pipe.get_custom(d, regular, state);
                        pass.set_pipeline(pipe);
                        bound_pipeline = Some(key);
                    }
                } else {
                    let variant = if shadow {
                        3
                    } else if wboit {
                        2
                    } else {
                        u8::from(m.is_blended())
                    };
                    let key = BoundPipe::Ksl(slot as usize, variant);
                    if bound_pipeline != Some(key) {
                        let pipe = match variant {
                            3 => ksl_pipe.shadow(d, regular),
                            2 => ksl_pipe.wboit(d, regular),
                            1 => ksl_pipe.blend(d, regular),
                            _ => ksl_pipe.solid(d, regular),
                        };
                        pass.set_pipeline(pipe);
                        bound_pipeline = Some(key);
                    }
                }
                if bound_group0 != Some(Group0::Camera) {
                    pass.set_bind_group(0, camera_group, &[]);
                    bound_group0 = Some(Group0::Camera);
                }
                let mat_key = (batch.material, false);
                if bound_mat != Some(mat_key) {
                    pass.set_bind_group(1, c.surfaces.groups[batch.material].select(false), &[]);
                    bound_mat = Some(mat_key);
                }
                bound_packed = None;
                pass.set_vertex_buffer(0, mesh.vertices.slice(..));
                pass.set_vertex_buffer(
                    1,
                    c.poses
                        .slice(u64::from(batch.range.start) * size_of::<Pose>() as u64..),
                );
                pass.set_index_buffer(mesh.solid.slice(..), mesh.format);
                if mesh.draw_count > 0 {
                    pass.draw_indexed(
                        mesh.draw_start..mesh.draw_start + mesh.draw_count,
                        0,
                        0..batch.range.end - batch.range.start,
                    );
                }
                continue;
            }
        }

        let pipelines = if is_skinned {
            &mut *skinned
        } else {
            &mut *regular
        };
        let kind = if morph.is_some() && !camera.wireframe {
            if shadow {
                if m.alpha_cutoff > 0. {
                    Kind::MorphShadow
                } else {
                    Kind::MorphShadowOpaque
                }
            } else if wboit {
                Kind::MorphWboit
            } else if m.is_blended() {
                Kind::MorphBlend
            } else {
                Kind::MorphSolid
            }
        } else if wboit && !shadow && !camera.wireframe {
            Kind::Wboit
        } else {
            Kind::choose_with_fog(
                m,
                camera,
                shadow,
                mesh,
                batch.front,
                is_skinned && !c.skins.independent,
                force_main,
            )
        };
        let project = kind.projected();
        if !shadow && !camera.wireframe && !wboit && m.has_custom_pipeline_state() {
            let uniform_hand = batch_uniform_handedness(batch, &c.plan.poses);
            let state = PipelineStateKey::from_material(kind, m, batch.front, uniform_hand);
            let key = BoundPipe::CustomState(is_skinned, state);
            if bound_pipeline != Some(key) {
                let (pipe, _) = pipelines.get_custom(d, kind, state);
                pass.set_pipeline(pipe);
                bound_pipeline = Some(key);
            }
        } else if bound_pipeline != Some(BoundPipe::Standard(is_skinned, kind)) {
            pass.set_pipeline(pipelines.get(d, kind));
            bound_pipeline = Some(BoundPipe::Standard(is_skinned, kind));
        }
        if kind != Kind::ShadowOpaque {
            let mat_key = (batch.material, project);
            if bound_mat != Some(mat_key) {
                let groups = &c.surfaces.groups[batch.material];
                pass.set_bind_group(1, groups.select(project), &[]);
                bound_mat = Some(mat_key);
            }
        }
        if let Some(morph_gpu) = morph
            && !camera.wireframe
            && bound_morph != Some(batch.geometry)
        {
            pass.set_bind_group(3, &morph_gpu.group, &[]);
            bound_morph = Some(batch.geometry);
        }
        if let Some(stream) = stream {
            let g0 = Group0::Skin(stream.source);
            if bound_group0 != Some(g0) {
                pass.set_bind_group(0, &stream.group, &[]);
                bound_group0 = Some(g0);
            }
            let packed = c.skins.mesh(stream);
            if project {
                let key = stream.packed_key();
                if bound_packed != Some(key) {
                    pass.set_vertex_buffer(0, packed.vertices.slice(..));
                    pass.set_index_buffer(packed.indices.slice(..), packed.format);
                    bound_packed = Some(key);
                }
                pass.draw_indexed(
                    stream.start..stream.start + mesh.count,
                    0,
                    0..batch.range.end - batch.range.start,
                );
                continue;
            }
            pass.set_vertex_buffer(2, packed.vertices.slice(stream.offset..));
        } else if bound_group0 != Some(Group0::Camera) {
            pass.set_bind_group(0, camera_group, &[]);
            bound_group0 = Some(Group0::Camera);
        }
        bound_packed = None;
        pass.set_vertex_buffer(0, mesh.vertices.slice(..));
        pass.set_vertex_buffer(
            1,
            c.poses
                .slice(u64::from(batch.range.start) * size_of::<Pose>() as u64..),
        );
        let (indices, start, count, format) = if camera.wireframe {
            (
                mesh.wire(d, &c.scene.geometries[batch.geometry].indices),
                0,
                mesh.count * 2,
                gpu::IndexFormat::Uint32,
            )
        } else {
            (&mesh.solid, mesh.draw_start, mesh.draw_count, mesh.format)
        };
        pass.set_index_buffer(indices.slice(..), format);
        if count > 0 {
            pass.draw_indexed(
                start..start + count,
                0,
                0..batch.range.end - batch.range.start,
            );
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn draw_mega_batches(
    d: &gpu::Device,
    pass: &mut gpu::RenderPass<'_>,
    c: &Resident,
    regular: &Pipelines,
    camera_group: &gpu::BindGroup,
    shadow: bool,
    skip_tex: Option<usize>,
) {
    if c.mega.batches.is_empty()
        || c.scene.environment.active_layer_mask != u32::MAX
        || c.scene.environment.override_material.is_some()
    {
        return;
    }
    pass.set_bind_group(0, camera_group, &[]);
    let mut bound_kind: Option<Kind> = None;
    for mb in &c.mega.batches {
        let m = &c.scene.materials[mb.material];
        if let Some(skip_id) = skip_tex
            && material_uses_texture(m, skip_id)
        {
            continue;
        }
        let kind = if shadow {
            if m.alpha_cutoff > 0. {
                Kind::MegaShadow
            } else {
                Kind::MegaShadowOpaque
            }
        } else {
            Kind::MegaSolid
        };
        if bound_kind != Some(kind) {
            pass.set_pipeline(regular.get(d, kind));
            bound_kind = Some(kind);
        }
        pass.set_bind_group(1, c.surfaces.groups[mb.material].select(false), &[]);
        pass.set_bind_group(3, &mb.pose_group, &[]);
        pass.set_vertex_buffer(0, mb.vertices.slice(..));
        pass.set_index_buffer(mb.indices.slice(..), gpu::IndexFormat::Uint32);
        pass.draw_indexed(0..mb.index_count, 0, 0..1);
    }
}

fn draw_splats(
    d: &gpu::Device,
    pass: &mut gpu::RenderPass<'_>,
    splat_pipe: &SplatPipeline,
    splats: Option<&SplatGpuState>,
) {
    let Some(s) = splats else {
        return;
    };
    if s.visible_count == 0 {
        return;
    }
    pass.set_pipeline(splat_pipe.get(d));
    pass.set_bind_group(0, &s.group, &[]);
    pass.draw(0..4, 0..s.visible_count);
}

fn create_post_layout(d: &gpu::Device) -> gpu::BindGroupLayout {
    layout(
        d,
        &[
            texture_entry(0, false),
            sampler_entry(1, false),
            texture_entry(2, false),
            unfilterable_texture_entry(3),
        ],
    )
}

fn create_env_resources(
    d: &gpu::Device,
    env_buf: &gpu::Buffer,
    black_tex: &gpu::TextureView,
) -> (
    gpu::Sampler,
    gpu::Sampler,
    gpu::BindGroupLayout,
    gpu::BindGroup,
) {
    let env_sampler = d.create_sampler(&gpu::SamplerDescriptor {
        address_mode_u: gpu::AddressMode::Repeat,
        address_mode_v: gpu::AddressMode::ClampToEdge,
        mag_filter: gpu::FilterMode::Linear,
        min_filter: gpu::FilterMode::Linear,
        ..Default::default()
    });
    let refraction_sampler = d.create_sampler(&gpu::SamplerDescriptor {
        address_mode_u: gpu::AddressMode::ClampToEdge,
        address_mode_v: gpu::AddressMode::ClampToEdge,
        mag_filter: gpu::FilterMode::Linear,
        min_filter: gpu::FilterMode::Linear,
        ..Default::default()
    });
    let env_layout = layout(
        d,
        &[
            uniform_entry(),
            texture_entry(1, false),
            sampler_entry(2, false),
        ],
    );
    let env_group = bind(
        d,
        &env_layout,
        &[
            env_buf.as_entire_binding(),
            Binding::TextureView(black_tex),
            Binding::Sampler(&env_sampler),
        ],
    );
    (env_sampler, refraction_sampler, env_layout, env_group)
}

#[allow(clippy::too_many_arguments)]
fn create_shadow_resources(
    d: &gpu::Device,
    env_buf: &gpu::Buffer,
    cluster_buf: &gpu::Buffer,
    shadow_size: u32,
    black_tex: &gpu::TextureView,
    dummy_depth: &gpu::TextureView,
    env_sampler: &gpu::Sampler,
    refraction_sampler: &gpu::Sampler,
) -> (
    gpu::BindGroupLayout,
    gpu::Sampler,
    gpu::TextureView,
    gpu::BindGroup,
    gpu::BindGroup,
) {
    let shadow_layout = layout(
        d,
        &[
            texture_entry(0, true),
            sampler_entry(1, true),
            uniform_entry_at(2, gpu::ShaderStages::VERTEX_FRAGMENT),
            texture_entry(3, false),
            sampler_entry(4, false),
            texture_entry(5, false),
            sampler_entry(6, false),
            uniform_entry_at(7, gpu::ShaderStages::FRAGMENT),
            texture_entry(8, false),
            texture_entry(9, true),
        ],
    );
    let shadow_map = image_view(d, [shadow_size; 2], DEPTH, 1, true);
    let sampler = d.create_sampler(&gpu::SamplerDescriptor {
        compare: Some(gpu::CompareFunction::LessEqual),
        mag_filter: gpu::FilterMode::Linear,
        min_filter: gpu::FilterMode::Linear,
        ..Default::default()
    });
    let shadow_group = bind(
        d,
        &shadow_layout,
        &[
            Binding::TextureView(&shadow_map),
            Binding::Sampler(&sampler),
            env_buf.as_entire_binding(),
            Binding::TextureView(black_tex),
            Binding::Sampler(env_sampler),
            Binding::TextureView(black_tex),
            Binding::Sampler(refraction_sampler),
            cluster_buf.as_entire_binding(),
            Binding::TextureView(black_tex),
            Binding::TextureView(dummy_depth),
        ],
    );
    let shadow_pass_env_group = bind(
        d,
        &shadow_layout,
        &[
            Binding::TextureView(dummy_depth),
            Binding::Sampler(&sampler),
            env_buf.as_entire_binding(),
            Binding::TextureView(black_tex),
            Binding::Sampler(env_sampler),
            Binding::TextureView(black_tex),
            Binding::Sampler(refraction_sampler),
            cluster_buf.as_entire_binding(),
            Binding::TextureView(black_tex),
            Binding::TextureView(dummy_depth),
        ],
    );
    (
        shadow_layout,
        sampler,
        shadow_map,
        shadow_group,
        shadow_pass_env_group,
    )
}

fn draw_lines(
    d: &gpu::Device,
    pass: &mut gpu::RenderPass<'_>,
    pipelines: &Pipelines,
    camera: &gpu::BindGroup,
    empty_group: &gpu::BindGroup,
    shadow_group: &gpu::BindGroup,
    batches: &[Option<LineBatch>],
) {
    let mut bound = false;
    for batch in batches.iter().flatten() {
        if batch.count < 2 {
            continue;
        }
        if !bound {
            pass.set_pipeline(pipelines.get(d, Kind::Line));
            pass.set_bind_group(0, camera, &[]);
            pass.set_bind_group(1, empty_group, &[]);
            pass.set_bind_group(2, shadow_group, &[]);
            bound = true;
        }
        pass.set_vertex_buffer(0, batch.buffer.slice(..));
        pass.draw(0..batch.count, 0..1);
    }
}

#[allow(clippy::too_many_arguments)]
fn draw_sprites(
    d: &gpu::Device,
    pass: &mut gpu::RenderPass<'_>,
    pipelines: &Pipelines,
    camera: &gpu::BindGroup,
    shadow_group: &gpu::BindGroup,
    surfaces: &Surfaces,
    batches: &[Option<SpriteBatch>],
    skip_tex: Option<usize>,
) {
    let mut bound_pipe = false;
    let mut bound_tex: Option<Option<usize>> = None;
    for batch in batches.iter().flatten() {
        if batch.count == 0 {
            continue;
        }
        if skip_tex.is_some() && batch.texture == skip_tex {
            continue;
        }
        if !bound_pipe {
            pass.set_pipeline(pipelines.get(d, Kind::Sprite));
            pass.set_bind_group(0, camera, &[]);
            pass.set_bind_group(2, shadow_group, &[]);
            bound_pipe = true;
        }
        if bound_tex != Some(batch.texture) {
            pass.set_bind_group(1, surfaces.sprite_group(batch.texture), &[]);
            bound_tex = Some(batch.texture);
        }
        pass.set_vertex_buffer(0, batch.buffer.slice(..));
        pass.draw(0..6, 0..batch.count);
    }
}

fn draw_particles(
    d: &gpu::Device,
    pass: &mut gpu::RenderPass<'_>,
    pipelines: &Pipelines,
    camera: &gpu::BindGroup,
    empty_group: &gpu::BindGroup,
    shadow_group: &gpu::BindGroup,
    batches: &[Option<ParticleBatch>],
) {
    let mut active_kind = None;
    let mut bound_groups = false;
    for batch in batches.iter().flatten() {
        if batch.count == 0 {
            continue;
        }
        let kind = if batch.additive {
            Kind::ParticleAdditive
        } else {
            Kind::ParticleAlpha
        };
        if active_kind != Some(kind) {
            pass.set_pipeline(pipelines.get(d, kind));
            active_kind = Some(kind);
        }
        if !bound_groups {
            pass.set_bind_group(0, camera, &[]);
            pass.set_bind_group(1, empty_group, &[]);
            pass.set_bind_group(2, shadow_group, &[]);
            bound_groups = true;
        }
        pass.set_vertex_buffer(0, batch.buffer.slice(..));
        pass.draw(0..6, 0..batch.count);
    }
}

#[allow(clippy::too_many_arguments)]
fn resolve_raw_2d_view<'a>(
    src: TextureBindingSource,
    surfaces: &'a Surfaces,
    scene: &Scene,
    targets: &'a Targets,
    user_targets: &'a [Option<UserRenderTarget>],
    pmrem_tex: Option<&'a gpu::TextureView>,
    black_tex: &'a gpu::TextureView,
    float32_filterable: bool,
) -> &'a gpu::TextureView {
    match src {
        TextureBindingSource::Scene2D(idx) => surfaces.srgb_view(idx).unwrap_or(black_tex),
        TextureBindingSource::RenderTargetColor(idx) => user_targets
            .get(idx)
            .and_then(Option::as_ref)
            .map_or(black_tex, |rt| {
                if ((rt.format == Format::Rg32Float || rt.format == Format::Rgba32Float)
                    && !float32_filterable)
                    || rt.format == Format::Rgba32Uint
                {
                    black_tex
                } else {
                    &rt.color_view
                }
            }),
        TextureBindingSource::RenderTargetAttachment { target, attachment } => user_targets
            .get(target)
            .and_then(Option::as_ref)
            .map_or(black_tex, |rt| {
                if attachment == 0 {
                    &rt.color_view
                } else {
                    rt.extra_color_views
                        .get(attachment - 1)
                        .unwrap_or(black_tex)
                }
            }),
        TextureBindingSource::RenderTargetDepth(idx) => {
            if float32_filterable {
                user_targets
                    .get(idx)
                    .and_then(Option::as_ref)
                    .and_then(|rt| rt.depth_resolved_view.as_ref())
                    .unwrap_or(black_tex)
            } else {
                black_tex
            }
        }
        TextureBindingSource::SceneColor => targets.refraction_view.as_ref().unwrap_or(black_tex),
        TextureBindingSource::SceneDepth => {
            if float32_filterable {
                targets
                    .depth_rt
                    .as_ref()
                    .map_or(black_tex, |d| &d.resolved_view)
            } else {
                black_tex
            }
        }
        TextureBindingSource::EngineEnvIbl => pmrem_tex
            .or_else(|| {
                scene.environment.hdr_env_texture.and_then(|idx| {
                    surfaces
                        .env_view(idx, scene.texture_sampler(idx).is_hdr_rgbm)
                        .or_else(|| surfaces.srgb_view(idx))
                })
            })
            .unwrap_or(black_tex),
        TextureBindingSource::Scene3D(_)
        | TextureBindingSource::EngineShadowMap
        | TextureBindingSource::EnginePointShadow => black_tex,
    }
}

fn encode_depth_resolve_views(
    d: &gpu::Device,
    encoder: &mut gpu::CommandEncoder,
    post: &PostPipelines,
    resolved_view: &gpu::TextureView,
    resolve_group: &gpu::BindGroup,
) {
    let mut pass = encoder.begin_render_pass(&gpu::RenderPassDescriptor {
        label: Some("depth resolve"),
        color_attachments: &[Some(gpu::RenderPassColorAttachment {
            view: resolved_view,
            depth_slice: None,
            resolve_target: None,
            ops: gpu::Operations {
                load: gpu::LoadOp::Clear(gpu::Color::WHITE),
                store: gpu::StoreOp::Store,
            },
        })],
        ..Default::default()
    });
    pass.set_pipeline(post.depth_resolve(d));
    pass.set_bind_group(0, resolve_group, &[]);
    pass.draw(0..3, 0..1);
}

fn encode_depth_resolve(
    d: &gpu::Device,
    encoder: &mut gpu::CommandEncoder,
    post: &PostPipelines,
    depth_rt: &DepthTargets,
) {
    encode_depth_resolve_views(
        d,
        encoder,
        post,
        &depth_rt.resolved_view,
        &depth_rt.resolve_group,
    );
}

fn run_fullscreen(
    encoder: &mut gpu::CommandEncoder,
    label: &str,
    target: &gpu::TextureView,
    pipeline: &gpu::RenderPipeline,
    camera: &gpu::BindGroup,
    image: &gpu::BindGroup,
    env_group: &gpu::BindGroup,
) {
    let mut pass = encoder.begin_render_pass(&gpu::RenderPassDescriptor {
        label: Some(label),
        color_attachments: &[Some(gpu::RenderPassColorAttachment {
            view: target,
            depth_slice: None,
            resolve_target: None,
            ops: gpu::Operations {
                load: gpu::LoadOp::Clear(gpu::Color::TRANSPARENT),
                store: gpu::StoreOp::Store,
            },
        })],
        ..Default::default()
    });
    pass.set_pipeline(pipeline);
    pass.set_bind_group(0, camera, &[]);
    pass.set_bind_group(1, image, &[]);
    pass.set_bind_group(2, env_group, &[]);
    pass.draw(0..3, 0..1);
}

fn encode_bloom_passes(
    d: &gpu::Device,
    encoder: &mut gpu::CommandEncoder,
    post: &PostPipelines,
    camera: &gpu::BindGroup,
    env_group: &gpu::BindGroup,
    scene_group: &gpu::BindGroup,
    bloom: &BloomTargets,
) {
    run_fullscreen(
        encoder,
        "bloom extract",
        &bloom.down_views[0],
        post.bloom_extract(d),
        camera,
        scene_group,
        env_group,
    );
    for k in 1..bloom.levels {
        run_fullscreen(
            encoder,
            "bloom down",
            &bloom.down_views[k],
            post.bloom_down(d),
            camera,
            &bloom.down_groups[k - 1],
            env_group,
        );
    }
    for k in (0..bloom.up_views.len()).rev() {
        run_fullscreen(
            encoder,
            "bloom up",
            &bloom.up_views[k],
            post.bloom_up(d),
            camera,
            &bloom.up_groups[k],
            env_group,
        );
    }
}
#[derive(Clone, Copy, PartialEq, Eq)]
enum Group0 {
    Camera,
    Skin(skin::SkinSource),
}

/// # Errors
/// Propagates device request errors from the selected adapter.
pub async fn request_device(adapter: &gpu::Adapter) -> Result<(gpu::Device, gpu::Queue)> {
    let avail = adapter.limits();
    let mut limits = gpu::Limits::downlevel_webgl2_defaults().using_resolution(avail.clone());
    limits.max_storage_buffers_per_shader_stage = avail.max_storage_buffers_per_shader_stage.min(8);
    limits.max_storage_buffer_binding_size =
        avail.max_storage_buffer_binding_size.min(128 * 1024 * 1024);
    limits.max_uniform_buffer_binding_size = avail.max_uniform_buffer_binding_size.min(65_536);
    limits.max_uniform_buffers_per_shader_stage =
        avail.max_uniform_buffers_per_shader_stage.min(12);
    limits.max_sampled_textures_per_shader_stage =
        avail.max_sampled_textures_per_shader_stage.min(16);
    limits.max_samplers_per_shader_stage = avail.max_samplers_per_shader_stage.min(16);
    limits.max_bindings_per_bind_group = avail.max_bindings_per_bind_group.min(1000);
    limits.max_bind_groups_plus_vertex_buffers = avail.max_bind_groups_plus_vertex_buffers.min(24);
    limits.max_buffers_and_acceleration_structures_per_shader_stage = avail
        .max_buffers_and_acceleration_structures_per_shader_stage
        .min(24);
    limits.max_inter_stage_shader_variables = avail.max_inter_stage_shader_variables.min(16);
    limits.max_color_attachments = avail.max_color_attachments.min(8);
    limits.max_compute_workgroup_storage_size =
        avail.max_compute_workgroup_storage_size.min(16_384);
    limits.max_compute_invocations_per_workgroup =
        avail.max_compute_invocations_per_workgroup.min(256);
    limits.max_compute_workgroup_size_x = avail.max_compute_workgroup_size_x.min(256);
    limits.max_compute_workgroup_size_y = avail.max_compute_workgroup_size_y.min(256);
    limits.max_compute_workgroup_size_z = avail.max_compute_workgroup_size_z.min(64);
    limits.max_compute_workgroups_per_dimension =
        avail.max_compute_workgroups_per_dimension.min(65_535);
    let optional_features = gpu::Features::FLOAT32_FILTERABLE
        | gpu::Features::FLOAT32_BLENDABLE
        | gpu::Features::TEXTURE_COMPRESSION_BC
        | gpu::Features::TEXTURE_COMPRESSION_ETC2
        | gpu::Features::TEXTURE_COMPRESSION_ASTC;
    let required_features = adapter.features() & optional_features;
    Ok(adapter
        .request_device(&gpu::DeviceDescriptor {
            required_features,
            required_limits: limits,
            ..Default::default()
        })
        .await?)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cube_face_views_center_all_six_cardinal_directions() {
        let center = Vec3::new(1.0, 2.0, -3.0);
        let views = cube_face_views(center, 0.1, 50.0);
        let dirs = [
            Vec3::X,
            Vec3::NEG_X,
            Vec3::Y,
            Vec3::NEG_Y,
            Vec3::Z,
            Vec3::NEG_Z,
        ];
        for (vp, dir) in views.iter().zip(dirs) {
            assert!(vp.is_finite() && vp.inverse().is_finite());
            let clip = *vp * (center + dir * 5.0).extend(1.0);
            assert!(clip.w > 0.0);
            let ndc = clip.truncate() / clip.w;
            assert!(ndc.x.abs() < 1e-4, "expected ndc.x ~ 0, got {}", ndc.x);
            assert!(ndc.y.abs() < 1e-4, "expected ndc.y ~ 0, got {}", ndc.y);
            assert!(ndc.z > 0.0 && ndc.z < 1.0);
        }
    }

    #[test]
    fn csm_cascades_produce_monotonic_splits_and_finite_matrices() {
        let eye = Vec3::new(0.0, 6.0, 12.0);
        let vp =
            Mat4::perspective_rh(0.8, 1.5, 0.2, 120.0) * Mat4::look_at_rh(eye, Vec3::ZERO, Vec3::Y);
        let inv_vp = vp.inverse();
        let (_, _, fwd) = camera_basis(inv_vp);
        let extent = Bounds {
            center: Vec3::ZERO,
            half: Vec3::splat(30.0),
        };
        let (vps, splits) = compute_csm_cascades(
            inv_vp,
            eye,
            fwd,
            extent,
            Vec3::new(-0.4, 0.9, 0.3).normalize(),
            512,
            3,
        );
        assert!((splits[3] - 3.0).abs() < 1e-5);
        assert!(splits[0] > 0.2 && splits[1] > splits[0] && splits[2] > splits[1]);
        for m in vps {
            let mat = Mat4::from_cols_array_2d(&m);
            assert!(mat.is_finite());
        }
        let (vps2, splits2) = compute_csm_cascades(
            inv_vp,
            eye,
            fwd,
            extent,
            Vec3::new(-0.4, 0.9, 0.3).normalize(),
            512,
            2,
        );
        assert!((splits2[3] - 2.0).abs() < 1e-5);
        assert!(splits2[0] > 0.2 && splits2[1] > splits2[0]);
        for m in vps2 {
            assert!(Mat4::from_cols_array_2d(&m).is_finite());
        }
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    #[allow(clippy::too_many_lines)]
    fn apex_wgpu_features_render_without_validation_error_when_adapter_present() {
        use crate::hdr::generate_studio_hdr;
        use crate::ksl::preset_graph;
        use crate::{Instance, SceneLight};

        let instance =
            gpu::Instance::new(gpu::InstanceDescriptor::new_without_display_handle_from_env());
        let Ok(adapter) =
            pollster::block_on(instance.request_adapter(&gpu::RequestAdapterOptions::default()))
        else {
            return;
        };
        let Ok((device, queue)) = pollster::block_on(request_device(&adapter)) else {
            return;
        };
        // Build 16 distinct heterogeneous geometries sharing 1 PBR material + 1 translucent mesh.
        let mut geometries = Vec::with_capacity(17);
        let mut instances = Vec::with_capacity(17);
        for i in 0..16_u32 {
            let s = 0.25 + f32::from(u16::try_from(i).unwrap_or(0)) * 0.02;
            let g = crate::primitives::box_mesh([s, s * 1.1, s * 0.9]);
            let col = f32::from(u16::try_from(i % 4).unwrap_or(0)) - 1.5;
            let row = f32::from(u16::try_from(i / 4).unwrap_or(0)) - 1.5;
            geometries.push(g);
            instances.push(Instance {
                geometry: i as usize,
                material: 0,
                transform: Mat4::from_translation(Vec3::new(col, 0.0, row)),
            });
        }
        geometries.push(crate::primitives::box_mesh([0.8, 0.8, 0.1]));
        instances.push(Instance {
            geometry: 16,
            material: 1,
            transform: Mat4::from_translation(Vec3::new(0.0, 0.5, 0.5)),
        });
        let scene = Scene {
            geometries,
            materials: vec![
                Material {
                    base_color: [0.8, 0.6, 0.4, 1.0],
                    roughness: 0.35,
                    metallic: 0.2,
                    ..Material::default()
                },
                Material {
                    base_color: [0.2, 0.4, 1.0, 0.5],
                    blend: true,
                    ..Material::default()
                },
            ],
            instances,
            ..Scene::default()
        };
        let mut r = Renderer::new(device, queue, Format::Rgba8UnormSrgb, [64, 64], scene)
            .expect("create renderer");
        let target = r.device().create_texture(&gpu::TextureDescriptor {
            label: Some("test out"),
            size: gpu::Extent3d {
                width: 64,
                height: 64,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: gpu::TextureDimension::D2,
            format: Format::Rgba8UnormSrgb,
            usage: gpu::TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
        });
        let view = target.create_view(&gpu::TextureViewDescriptor::default());

        // 1. Mega-buffer batching reduces 16 heterogeneous geometries to <= 4 draws.
        r.render(&view, Camera::default(), 0.0);
        if r.device().limits().max_storage_buffers_per_shader_stage > 0 {
            assert!(
                r.draws() <= 4,
                "expected mega-batched draws <= 4, got {}",
                r.draws()
            );
        }

        // 2. 32 dynamic lights + RectAreaLight + CSM 3 + Point shadow + SSR + WBOIT + Kawase 3.
        let mut env = EnvironmentConfig {
            shadow_map_size: 512,
            shadow_cascades: 3,
            point_shadow_index: Some(1),
            ssr_intensity: 0.75,
            ssr_max_steps: 4,
            oit_enabled: true,
            bloom_intensity: 0.4,
            bloom_mip_levels: 3,
            ..EnvironmentConfig::default()
        };
        env.lights.push(SceneLight::directional(
            [-0.4, -1.0, -0.3],
            [1.0, 0.95, 0.9],
            2.0,
        ));
        env.lights.push(SceneLight::point(
            [0.0, 2.0, 0.0],
            [1.0, 0.4, 0.2],
            5.0,
            12.0,
        ));
        env.lights.push(SceneLight::rect_area(
            [0.0, 3.0, 0.0],
            [0.0, -1.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0],
            4.0,
            0.5,
            [1.0, 1.0, 1.0],
            4.0,
        ));
        for k in 0..29_u32 {
            let ang = f32::from(u16::try_from(k).unwrap_or(0)) * 0.25;
            env.lights.push(SceneLight::point(
                [ang.cos() * 3.0, 1.0, ang.sin() * 3.0],
                [0.4, 0.8, 1.0],
                1.2,
                4.0,
            ));
        }
        r.set_environment(env).expect("set env");

        // 3. PMREM + SH9 IBL prefilter.
        let prefilter = generate_studio_hdr(32, 16).build_pmrem_atlas(32, 16, 5);
        r.set_ibl_prefilter(prefilter).expect("set ibl");

        // 4. KSL custom material + post shader.
        let lava = preset_graph("lava")
            .expect("lava")
            .compile_material()
            .expect("compile lava");
        r.set_custom_shader(0, lava).expect("set ksl mat");
        let crt = preset_graph("retro_crt")
            .expect("crt")
            .compile_post()
            .expect("compile crt");
        r.set_post_shader(Some(crt)).expect("set ksl post");

        // 5. Native 3D Gaussian splats.
        if r.device().limits().max_storage_buffers_per_shader_stage > 0 {
            let cloud = SplatCloud::generate_procedural(128, 7);
            r.set_splats(cloud).expect("set splats");
            assert_eq!(r.splat_info().map(|i| i.count), Some(128));
        }

        // 6. GPU morph targets.
        let vcount = r.scene().geometries[16].vertices.len();
        r.set_morph_targets(
            16,
            MorphTargetData {
                target_count: 1,
                position_deltas: std::sync::Arc::new(vec![[0.0, 0.3, 0.0]; vcount]),
                normal_deltas: std::sync::Arc::new(Vec::new()),
                weights: vec![0.5],
            },
        )
        .expect("set morph targets");
        r.set_morph_weights(16, &[0.8]).expect("set morph weights");

        // 7. Off-screen RTT + GPU reflection probe.
        let tex_id = r
            .add_texture(
                Texture {
                    width: 4,
                    height: 4,
                    rgba: vec![255; 64],
                },
                TextureSampler::default(),
            )
            .expect("add tex");
        let rtt_view = View::new(
            Mat4::perspective_rh(0.8, 1.0, 0.1, 50.0)
                * Mat4::look_at_rh(Vec3::new(0.0, 2.0, 5.0), Vec3::ZERO, Vec3::Y),
            Vec3::new(0.0, 2.0, 5.0),
        )
        .expect("view");
        r.render_to_texture(tex_id, &rtt_view, 32, 32)
            .expect("render_to_texture");
        let probe_id = r
            .capture_reflection_probe(Vec3::new(0.0, 1.0, 0.0), 32)
            .expect("capture_reflection_probe");
        assert!(probe_id > tex_id);

        // 8. GPU compute particles (when compute is available).
        r.set_particle_batch(
            0,
            &[ParticleInstance {
                pos_size: [0.0, 1.0, 0.0, 0.2],
                color: [1.0, 0.6, 0.2, 1.0],
            }],
            true,
        )
        .expect("set particles");
        if r.device().limits().max_compute_workgroups_per_dimension > 0
            && r.device().limits().max_storage_buffers_per_shader_stage >= 2
        {
            r.set_particle_velocities(0, &[[0.0, -2.0, 0.0, 0.1]])
                .expect("set vel");
            r.step_gpu_particles(0, 0.016, Vec3::new(0.0, -9.8, 0.0), 0.0, 0.5)
                .expect("step particles");
        }

        // 9. Render full Apex frame & clean up.
        r.render(&view, Camera::default(), 0.25);
        r.clear_splats();
        r.clear_custom_shader(0);
        r.clear_particle_batches();
        r.set_post_shader(None).expect("clear post");
        r.render(&view, Camera::default(), 0.5);
    }

    #[test]
    fn bounded_ortho_shadow_is_texel_snapped_and_centered() {
        let sun = Vec3::new(-0.4, 0.85, 0.35).normalize();
        for bounds in [
            [-12.0, 12.0, -12.0, 12.0, 0.5, 60.0],
            [-20.0, 20.0, -20.0, 20.0, -25.0, 25.0],
        ] {
            let center = Vec3::new(1.37, 0.5, -2.19);
            let vp = build_bounded_ortho_shadow(sun, center, bounds, 1024);
            assert!(vp.is_finite());
            let clip_c = vp * center.extend(1.0);
            let ndc_c = clip_c.truncate() / clip_c.w;
            assert!(
                (ndc_c.z - 0.5).abs() < 1e-4,
                "expected center ndc.z ~ 0.5, got {}",
                ndc_c.z
            );
            // World origin must land on an integer shadow texel grid coordinate.
            let clip_o = vp * Vec3::ZERO.extend(1.0);
            let ndc_o = clip_o.truncate() / clip_o.w;
            let texel_u = (ndc_o.x * 0.5 + 0.5) * 1024.0;
            let texel_v = (ndc_o.y * 0.5 + 0.5) * 1024.0;
            assert!(
                (texel_u - texel_u.round()).abs() < 1e-2,
                "origin u not texel-snapped: {texel_u}"
            );
            assert!(
                (texel_v - texel_v.round()).abs() < 1e-2,
                "origin v not texel-snapped: {texel_v}"
            );
        }
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    #[allow(clippy::too_many_lines)]
    fn wave13_wgpu_pipeline_states_raw_wgsl_texture3d_mtoon_and_shadows() {
        use crate::{
            BlendFactor, BlendMode, BlendOp, CullMode, CustomBlend, DepthFunc, Instance,
            MToonParams, SceneLight, Texture3DFormat,
        };

        let instance =
            gpu::Instance::new(gpu::InstanceDescriptor::new_without_display_handle_from_env());
        let Ok(adapter) =
            pollster::block_on(instance.request_adapter(&gpu::RequestAdapterOptions::default()))
        else {
            return;
        };
        let Ok((device, queue)) = pollster::block_on(request_device(&adapter)) else {
            return;
        };

        let cube = crate::primitives::box_mesh([1.0, 1.0, 1.0]);
        let vcount = cube.vertices.len();
        let scene = Scene {
            geometries: vec![cube],
            materials: vec![
                // 0: MToon cel-shaded character body
                Material {
                    base_color: [0.95, 0.78, 0.72, 1.0],
                    mtoon: Some(MToonParams {
                        shade_color: [0.55, 0.45, 0.62],
                        shading_shift: 0.05,
                        shading_toony: 0.92,
                        rim_color: [0.9, 0.8, 1.0],
                        rim_fresnel_power: 3.5,
                        rim_lift: 0.1,
                        ..MToonParams::default()
                    }),
                    ..Material::default()
                },
                // 1: Inverted-hull anime outline (CullMode::Front + polygon_offset)
                Material {
                    base_color: [0.05, 0.03, 0.08, 1.0],
                    unlit: true,
                    cull_mode: CullMode::Front,
                    polygon_offset: Some([1.0, 1.0]),
                    render_order: 1,
                    ..Material::default()
                },
                // 2: Additive + custom depth state
                Material {
                    base_color: [0.3, 0.8, 1.0, 0.6],
                    blend_mode: BlendMode::Additive,
                    depth_write: Some(false),
                    depth_test: true,
                    depth_func: DepthFunc::Less,
                    render_order: 5,
                    ..Material::default()
                },
                // 3: Custom blend + no depth test
                Material {
                    base_color: [1.0, 0.4, 0.2, 0.5],
                    blend_mode: BlendMode::Custom(CustomBlend {
                        src_rgb: BlendFactor::SrcAlpha,
                        dst_rgb: BlendFactor::OneMinusSrcColor,
                        op_rgb: BlendOp::Add,
                        src_alpha: BlendFactor::One,
                        dst_alpha: BlendFactor::OneMinusSrcAlpha,
                        op_alpha: BlendOp::Max,
                    }),
                    depth_test: false,
                    depth_write: Some(false),
                    render_order: 10,
                    ..Material::default()
                },
                // 4: Raw WGSL shader slot 127 (verifies full 128-slot pool)
                Material {
                    raw_shader: Some(127),
                    blend_mode: BlendMode::PremultipliedAlpha,
                    ..Material::default()
                },
                // 5: GLSL-only raw shader slot 3 (must fall back cleanly on WebGPU)
                Material {
                    raw_shader: Some(3),
                    ..Material::default()
                },
            ],
            instances: vec![
                Instance {
                    geometry: 0,
                    material: 0,
                    transform: Mat4::IDENTITY,
                },
                Instance {
                    geometry: 0,
                    material: 1,
                    transform: Mat4::from_scale(Vec3::splat(1.04)),
                },
                Instance {
                    geometry: 0,
                    material: 2,
                    transform: Mat4::from_translation(Vec3::new(1.5, 0.0, 0.0)),
                },
                Instance {
                    geometry: 0,
                    material: 3,
                    transform: Mat4::from_translation(Vec3::new(-1.5, 0.0, 0.0)),
                },
                Instance {
                    geometry: 0,
                    material: 4,
                    transform: Mat4::from_translation(Vec3::new(0.0, 1.5, 0.0)),
                },
                Instance {
                    geometry: 0,
                    material: 5,
                    transform: Mat4::from_translation(Vec3::new(0.0, -1.5, 0.0)),
                },
            ],
            ..Scene::default()
        };

        let mut r = Renderer::new(device, queue, Format::Rgba8UnormSrgb, [64, 64], scene)
            .expect("create renderer");
        let target = r.device().create_texture(&gpu::TextureDescriptor {
            label: Some("wave13 out"),
            size: gpu::Extent3d {
                width: 64,
                height: 64,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: gpu::TextureDimension::D2,
            format: Format::Rgba8UnormSrgb,
            usage: gpu::TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
        });
        let view = target.create_view(&gpu::TextureViewDescriptor::default());

        // 1. Push 3D textures across all 3 formats (Rgba8Unorm, Rgba16Float, Rg32Float).
        let t3d_u8 = r
            .push_texture_3d(Texture3D::new(
                2,
                2,
                2,
                Texture3DFormat::Rgba8Unorm,
                vec![128; 2 * 2 * 2 * 4],
            ))
            .expect("push Rgba8Unorm 3D");
        let t3d_f16 = r
            .push_texture_3d(Texture3D::new(
                2,
                2,
                2,
                Texture3DFormat::Rgba16Float,
                vec![0; 2 * 2 * 2 * 8],
            ))
            .expect("push Rgba16Float 3D");
        let t3d_rg32 = r
            .push_texture_3d(Texture3D::new(
                2,
                2,
                2,
                Texture3DFormat::Rg32Float,
                bytemuck::cast_slice(&[0.5_f32; 2 * 2 * 2 * 2]).to_vec(),
            ))
            .expect("push Rg32Float 3D");
        assert_eq!((t3d_u8, t3d_f16, t3d_rg32), (0, 1, 2));

        // 2. Attach custom per-vertex attribute buffer a_custom0.
        r.set_geometry_custom_attr(
            0,
            0,
            CustomVertexAttr {
                name: "aInkWeight".into(),
                data: vec![[1.0, 0.5, 0.25, 1.0]; vcount],
                divisor: 0,
            },
        )
        .expect("set custom attr 0");

        // 3. Mount a GLSL-only raw shader (wgsl: None) in slot 3 + a native WGSL raw shader in slot 127.
        r.set_raw_shader(
            3,
            RawShaderDesc {
                name: "glsl_only_portable".into(),
                glsl_vs: "#version 300 es\nvoid main(){gl_Position=vec4(0.0);}".into(),
                glsl_fs:
                    "#version 300 es\nprecision highp float;out vec4 o;void main(){o=vec4(1.0);}"
                        .into(),
                wgsl: None,
                ..RawShaderDesc::default()
            },
        )
        .expect("mount GLSL-only raw shader");

        let raw_wgsl = r"
struct Frame { vp: mat4x4f, light_vp: mat4x4f, eye: vec4f, sun: vec4f, options: vec4f, view: mat4x4f, proj: mat4x4f }
@group(0) @binding(0) var<uniform> frame: Frame;
@group(1) @binding(0) var<uniform> u_custom: array<vec4f, 64>;
@group(1) @binding(1) var s2d: sampler;
@group(1) @binding(2) var t2d_0: texture_2d<f32>;
@group(1) @binding(6) var s3d: sampler;
@group(1) @binding(7) var t3d_0: texture_3d<f32>;

struct VsIn {
    @location(0) p: vec3f,
    @location(1) n: vec3f,
    @location(2) uv: vec2f,
    @location(3) color: vec4f,
    @location(4) m0: vec4f,
    @location(5) m1: vec4f,
    @location(6) m2: vec4f,
    @location(7) m3: vec4f,
    @location(13) custom0: vec4f,
}
struct VsOut {
    @builtin(position) clip: vec4f,
    @location(0) uv: vec2f,
    @location(1) custom0: vec4f,
}
@vertex fn vs_main(v: VsIn) -> VsOut {
    let model = mat4x4f(v.m0, v.m1, v.m2, v.m3);
    return VsOut(frame.vp * (model * vec4f(v.p, 1.0)), v.uv, v.custom0);
}
@fragment fn fs_main(v: VsOut) -> @location(0) vec4f {
    let lut = textureSample(t3d_0, s3d, vec3f(v.uv, 0.5)).rgb;
    let c2d = textureSample(t2d_0, s2d, v.uv).rgb;
    let tint = u_custom[0].rgb;
    return vec4f(tint * v.custom0.rgb + lut * 0.25 + c2d * 0.1, 1.0);
}
";
        r.set_raw_shader(
            127,
            RawShaderDesc {
                name: "raw_wgsl_lut".into(),
                glsl_vs: "#version 300 es\nvoid main(){gl_Position=vec4(0.0);}".into(),
                glsl_fs:
                    "#version 300 es\nprecision highp float;out vec4 o;void main(){o=vec4(1.0);}"
                        .into(),
                wgsl: Some(raw_wgsl.into()),
                uniforms: BTreeMap::from([("u_tint".into(), UniformValue::Vec3([0.8, 0.4, 0.9]))]),
                textures: BTreeMap::from([
                    ("u_lut".into(), TextureBindingSource::Scene3D(t3d_u8)),
                    ("u_bg".into(), TextureBindingSource::SceneColor),
                ]),
                custom_attrs: vec!["aInkWeight".into()],
                supports_skinning: false,
                supports_morph: false,
                ..RawShaderDesc::default()
            },
        )
        .expect("mount WGSL raw shader at slot 127");

        // 4. Prewarm compiles active pipelines synchronously and pending count is 0.
        let compiled_first = r.prewarm_shaders().expect("prewarm first");
        assert!(
            compiled_first >= 4,
            "expected >= 4 prewarmed pipelines, got {compiled_first}"
        );
        assert_eq!(r.pending_shader_compiles(), 0);
        let compiled_second = r.prewarm_shaders().expect("prewarm second");
        assert_eq!(compiled_second, 0);

        // 5. Shadow ergonomics: bounded ortho + manual shadow_auto_update=false.
        let mut env = EnvironmentConfig {
            shadow_auto_update: false,
            shadow_needs_update: true,
            shadow_bounds: Some([-10.0, 10.0, -10.0, 10.0, 0.5, 40.0]),
            ..EnvironmentConfig::default()
        };
        env.lights.push(SceneLight::directional(
            [-0.4, -1.0, -0.3],
            [1.0, 0.95, 0.9],
            1.5,
        ));
        r.set_environment(env).expect("set env");
        assert!(r.scene().environment.shadow_needs_update);
        r.render(&view, Camera::default(), 0.0);
        assert!(
            !r.scene().environment.shadow_needs_update,
            "shadow_needs_update must clear to false after shadow pass"
        );

        // 6. Live uniform update, instance state mutation, and material state mutation.
        r.set_raw_shader_uniforms(
            127,
            BTreeMap::from([("u_tint".into(), UniformValue::Vec3([0.2, 0.9, 0.6]))]),
        )
        .expect("update raw uniforms");
        r.set_instance_state(
            2,
            InstanceState {
                visible: false,
                layer_mask: 0b0010,
                render_order: Some(42),
                ..InstanceState::default()
            },
        )
        .expect("set instance state");
        r.update_material_state(
            1,
            Material {
                base_color: [0.1, 0.05, 0.2, 1.0],
                unlit: true,
                cull_mode: CullMode::Front,
                blend_mode: BlendMode::Multiply,
                ..Material::default()
            },
        )
        .expect("update material state");

        // Second render with moved camera reuses cached shadow map without error.
        let moved = Camera {
            yaw: 0.7,
            ..Camera::default()
        };
        r.render(&view, moved, 0.1);
        assert!(!r.scene().environment.shadow_needs_update);

        r.clear_raw_shader(127);
        r.clear_raw_shader(3);
        r.render(&view, moved, 0.2);
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn wave14_test_skinned_glb() -> Vec<u8> {
        use serde_json::json;

        let mut bin = Vec::new();
        for p in [Vec3::ZERO, Vec3::X, Vec3::Y] {
            for x in p.to_array() {
                bin.extend(x.to_le_bytes());
            }
            bin.extend([0u8, 0, 255, 255]);
        }
        bin.extend([0u8; 4]);
        // JOINTS_0 (offset 52, len 12)
        bin.extend([0u8; 12]);
        // WEIGHTS_0 (offset 64, len 12)
        for _ in 0..3 {
            bin.extend([255u8, 0, 0, 0]);
        }
        // IBM (offset 76, len 64)
        for x in Mat4::from_translation(-Vec3::X).to_cols_array() {
            bin.extend(x.to_le_bytes());
        }
        let mut doc = json!({
            "asset": {"version": "2.0"},
            "bufferViews": [
                {"buffer": 0, "byteOffset": 0, "byteLength": 48, "byteStride": 16},
                {"buffer": 0, "byteOffset": 52, "byteLength": 12},
                {"buffer": 0, "byteOffset": 64, "byteLength": 12},
                {"buffer": 0, "byteOffset": 76, "byteLength": 64}
            ],
            "accessors": [
                {"bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3"},
                {"bufferView": 0, "byteOffset": 12, "componentType": 5121, "normalized": true, "count": 3, "type": "VEC3"},
                {"bufferView": 1, "componentType": 5121, "count": 3, "type": "VEC4"},
                {"bufferView": 2, "componentType": 5121, "count": 3, "type": "VEC4", "normalized": true},
                {"bufferView": 3, "componentType": 5126, "count": 1, "type": "MAT4"}
            ],
            "meshes": [{"primitives": [{"attributes": {"POSITION": 0, "NORMAL": 1, "JOINTS_0": 2, "WEIGHTS_0": 3}}]}],
            "skins": [{"joints": [1], "inverseBindMatrices": 4}],
            "nodes": [{"mesh": 0, "skin": 0}, {"name": "hinge", "translation": [2, 0, 0]}],
            "scenes": [{"nodes": [0, 1]}]
        });
        doc["buffers"] = json!([{"byteLength": bin.len()}]);
        let mut json_bytes = serde_json::to_vec(&doc).expect("serialize glb json");
        json_bytes.resize(json_bytes.len().next_multiple_of(4), b' ');
        bin.resize(bin.len().next_multiple_of(4), 0);
        let word = |n: usize| u32::try_from(n).expect("u32 glb len").to_le_bytes();
        let mut out = b"glTF".to_vec();
        out.extend(word(2));
        out.extend(word(28 + json_bytes.len() + bin.len()));
        out.extend(word(json_bytes.len()));
        out.extend(b"JSON");
        out.extend(json_bytes);
        out.extend(word(bin.len()));
        out.extend(b"BIN\0");
        out.extend(bin);
        out
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    #[allow(clippy::too_many_lines)]
    fn wave14_wgpu_skin_morph_65_mutable_scene_and_sidecar() {
        use crate::{MToonParams, SceneLight, World};
        use glam::Quat;

        let instance =
            gpu::Instance::new(gpu::InstanceDescriptor::new_without_display_handle_from_env());
        let Ok(adapter) =
            pollster::block_on(instance.request_adapter(&gpu::RequestAdapterOptions::default()))
        else {
            return;
        };
        let Ok((device, queue)) = pollster::block_on(request_device(&adapter)) else {
            return;
        };

        let init_scene = Scene {
            geometries: vec![crate::primitives::box_mesh([0.5, 0.5, 0.5])],
            materials: vec![Material::default()],
            instances: vec![Instance {
                geometry: 0,
                material: 0,
                transform: Mat4::IDENTITY,
            }],
            ..Scene::default()
        };
        let mut r = Renderer::new(device, queue, Format::Rgba8UnormSrgb, [64, 64], init_scene)
            .expect("create renderer");
        let target = r.device().create_texture(&gpu::TextureDescriptor {
            label: Some("wave14 out"),
            size: gpu::Extent3d {
                width: 64,
                height: 64,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: gpu::TextureDimension::D2,
            format: Format::Rgba8UnormSrgb,
            usage: gpu::TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
        });
        let view = target.create_view(&gpu::TextureViewDescriptor::default());

        // 1. Mount GPU-skinned actor and verify simultaneous GPU skinning + 65 sparse morph targets
        //    plus custom MToon pipeline state and shadow pass.
        let mut world = World::default();
        let glb = wave14_test_skinned_glb();
        let actor_id = world
            .add_glb(&glb, Mat4::IDENTITY, true)
            .expect("add rigged glb");
        let mut rotations = world.rig(actor_id).expect("actor rig").rotations();
        r.mount(world).expect("mount rigged world");
        assert!(r.palette_bytes() > 0, "actor must use GPU skinning");

        r.set_material(
            0,
            Material {
                base_color: [0.92, 0.78, 0.72, 1.0],
                mtoon: Some(MToonParams::default()),
                ..Material::default()
            },
        )
        .expect("set mtoon on skinned material");
        let mut env = EnvironmentConfig::default();
        env.lights.push(SceneLight::directional(
            [-0.4, -1.0, -0.3],
            [1.0, 0.96, 0.9],
            1.8,
        ));
        r.set_environment(env).expect("set directional shadow env");

        let skin_vcount = r.scene().geometries[0].vertices.len();
        let target_count = 65_usize;
        let mut pos_deltas = vec![[0.0_f32; 3]; target_count * skin_vcount];
        let mut norm_deltas = vec![[0.0_f32; 3]; target_count * skin_vcount];
        pos_deltas[..skin_vcount].fill([0.0, 0.15, 0.0]);
        pos_deltas[64 * skin_vcount..65 * skin_vcount].fill([0.1, 0.25, -0.05]);
        norm_deltas[64 * skin_vcount..65 * skin_vcount].fill([0.0, 0.0, 0.2]);
        r.set_morph_targets(
            0,
            MorphTargetData {
                target_count,
                position_deltas: std::sync::Arc::new(pos_deltas),
                normal_deltas: std::sync::Arc::new(norm_deltas),
                weights: vec![0.0; target_count],
            },
        )
        .expect("set 65 morph targets on skinned mesh");
        let mut morph_weights = vec![0.0_f32; target_count];
        morph_weights[0] = 0.25;
        morph_weights[64] = 0.75;
        r.set_morph_weights(0, &morph_weights)
            .expect("set sparse morph weights including target 64");

        let q = Quat::from_rotation_z(0.45).to_array();
        rotations[4..8].copy_from_slice(&q);
        r.pose_actor(actor_id, &rotations).expect("pose actor");
        let spring_moved = r
            .step_spring_bones(actor_id, 0.016)
            .expect("step spring bones");
        assert!(!spring_moved);
        r.render(&view, Camera::default(), 0.0);

        // 2. O(1) live mutate_scene: add material, add geometry, add instances, swap material,
        //    toggle instance range visibility, remove instance.
        let box_geom = crate::primitives::box_mesh([0.4, 0.4, 0.4]);
        let box_floats = bytemuck::cast_slice::<Vertex, f32>(&box_geom.vertices).to_vec();
        let next_mat = r.scene().materials.len();
        let next_geom = r.scene().geometries.len();
        let receipt = r
            .mutate_scene(vec![
                SceneMutation::AddMaterial {
                    material: Box::new(Material {
                        base_color: [0.2, 0.85, 0.35, 1.0],
                        ..Material::default()
                    }),
                },
                SceneMutation::AddMaterial {
                    material: Box::new(Material {
                        base_color: [0.9, 0.3, 0.25, 0.55],
                        blend: true,
                        ..Material::default()
                    }),
                },
                SceneMutation::AddGeometry {
                    vertices: box_floats,
                    indices: box_geom.indices,
                },
                SceneMutation::AddInstance {
                    geometry: next_geom,
                    material: next_mat,
                    transform: Mat4::from_translation(Vec3::new(1.2, 0.0, 0.0)).to_cols_array(),
                    state: None,
                },
                SceneMutation::AddInstance {
                    geometry: next_geom,
                    material: next_mat,
                    transform: Mat4::from_translation(Vec3::new(2.0, 0.0, 0.0)).to_cols_array(),
                    state: None,
                },
                SceneMutation::AddInstance {
                    geometry: next_geom,
                    material: next_mat,
                    transform: Mat4::from_translation(Vec3::new(2.8, 0.0, 0.0)).to_cols_array(),
                    state: None,
                },
                SceneMutation::AddInstance {
                    geometry: next_geom,
                    material: next_mat,
                    transform: Mat4::from_translation(Vec3::new(3.6, 0.0, 0.0)).to_cols_array(),
                    state: None,
                },
            ])
            .expect("mutate_scene add batch");
        assert_eq!(receipt.material_ids, [next_mat, next_mat + 1]);
        assert_eq!(receipt.geometry_ids, [next_geom]);
        assert_eq!(receipt.instance_ids.len(), 4);

        let first_inst = receipt.instance_ids[0];
        r.mutate_scene(vec![
            SceneMutation::SetInstanceMaterial {
                index: first_inst,
                material: receipt.material_ids[1],
            },
            SceneMutation::SetInstanceRangeVisible {
                start: first_inst,
                count: 4,
                active_count: 2,
            },
            SceneMutation::SetInstanceVisible {
                index: receipt.instance_ids[2],
                visible: true,
            },
            SceneMutation::RemoveInstance {
                index: receipt.instance_ids[3],
            },
        ])
        .expect("mutate_scene update batch");
        assert_eq!(
            r.scene().instances[first_inst].material,
            receipt.material_ids[1]
        );
        assert!(r.scene().instance_state(receipt.instance_ids[0]).visible);
        assert!(r.scene().instance_state(receipt.instance_ids[1]).visible);
        assert!(r.scene().instance_state(receipt.instance_ids[2]).visible);
        assert!(!r.scene().instance_state(receipt.instance_ids[3]).visible);

        // 3. O(1) streaming update_geometry_vertices sub-upload at non-zero vertex_offset.
        let mut sub_verts = box_geom.vertices[1..4].to_vec();
        let orig_y = sub_verts[0].position[1];
        for v in &mut sub_verts {
            v.position[1] += 0.25;
        }
        r.update_geometry_vertices(next_geom, bytemuck::cast_slice(&sub_verts), 1)
            .expect("streaming sub-upload");
        assert!(
            (r.scene().geometries[next_geom].vertices[1].position[1] - (orig_y + 0.25)).abs()
                < 1e-6
        );
        assert!(
            r.palette_bytes() > 0,
            "streaming sub-upload must preserve skins"
        );

        // 4. Runtime attach_skinned_mesh: actor sidecar (skin_id + joint_nodes) AND standalone skin.
        let tri_verts = [
            Vertex {
                position: [0.0, 0.0, 0.0],
                normal: [0.0, 0.0, 1.0],
                uv: [0.0, 0.0],
                color: [1.0; 4],
            },
            Vertex {
                position: [0.6, 0.0, 0.0],
                normal: [0.0, 0.0, 1.0],
                uv: [1.0, 0.0],
                color: [1.0; 4],
            },
            Vertex {
                position: [0.0, 0.6, 0.0],
                normal: [0.0, 0.0, 1.0],
                uv: [0.0, 1.0],
                color: [1.0; 4],
            },
        ];
        let tri_floats: &[f32] = bytemuck::cast_slice(&tri_verts);
        let tri_indices = [0_u32, 1, 2];
        let sidecar_joints = [0_u16; 12];
        let sidecar_weights = [
            1.0_f32, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0,
        ];

        let sidecar_by_skin = r
            .attach_skinned_mesh(
                SidecarSkinSpec {
                    material: receipt.material_ids[0],
                    actor_id: Some(actor_id),
                    skin_id: Some(0),
                    ..SidecarSkinSpec::default()
                },
                tri_floats,
                &tri_indices,
                &sidecar_joints,
                &sidecar_weights,
            )
            .expect("attach sidecar by skin_id");
        assert!(sidecar_by_skin.skin_id.is_none());

        let sidecar_by_nodes = r
            .attach_skinned_mesh(
                SidecarSkinSpec {
                    material: receipt.material_ids[0],
                    actor_id: Some(actor_id),
                    joint_nodes: vec![1],
                    inverse_bind_matrices: Mat4::from_translation(-Vec3::X)
                        .to_cols_array()
                        .to_vec(),
                    ..SidecarSkinSpec::default()
                },
                tri_floats,
                &tri_indices,
                &sidecar_joints,
                &sidecar_weights,
            )
            .expect("attach sidecar by joint_nodes");
        assert!(sidecar_by_nodes.skin_id.is_none());

        let standalone_joints = [0_u16, 1, 0, 0, 0, 1, 0, 0, 1, 0, 0, 0];
        let standalone_weights = [
            0.5_f32, 0.5, 0.0, 0.0, 0.25, 0.75, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0,
        ];
        let standalone = r
            .attach_skinned_mesh(
                SidecarSkinSpec {
                    material: receipt.material_ids[0],
                    joint_count: Some(2),
                    transform: Some(
                        Mat4::from_translation(Vec3::new(-1.5, 0.0, 0.0)).to_cols_array(),
                    ),
                    ..SidecarSkinSpec::default()
                },
                tri_floats,
                &tri_indices,
                &standalone_joints,
                &standalone_weights,
            )
            .expect("attach standalone GPU skin");
        let standalone_skin_id = standalone.skin_id.expect("standalone skin_id");
        assert_eq!(standalone_skin_id, 0);

        let mut mats = Vec::with_capacity(32);
        mats.extend_from_slice(&Mat4::IDENTITY.to_cols_array());
        mats.extend_from_slice(
            &(Mat4::from_translation(Vec3::new(0.0, 0.3, 0.0)) * Mat4::from_rotation_y(0.4))
                .to_cols_array(),
        );
        r.set_skin_matrices(standalone_skin_id, &mats)
            .expect("set standalone skin matrices");

        // Also attach 65 morph targets onto the standalone skinned mesh.
        let mut s_pos_deltas = vec![[0.0_f32; 3]; target_count * 3];
        s_pos_deltas[64 * 3..64 * 3 + 3].fill([0.0, 0.1, 0.1]);
        r.set_morph_targets(
            standalone.geometry_id,
            MorphTargetData {
                target_count,
                position_deltas: std::sync::Arc::new(s_pos_deltas),
                normal_deltas: std::sync::Arc::new(Vec::new()),
                weights: morph_weights,
            },
        )
        .expect("set 65 morph targets on standalone skin");

        // Re-pose and move actor so sidecars follow, then render cleanly with zero validation errors.
        let q2 = Quat::from_rotation_z(-0.35).to_array();
        rotations[4..8].copy_from_slice(&q2);
        r.pose_actor(actor_id, &rotations).expect("re-pose actor");
        r.move_actor(actor_id, Mat4::from_translation(Vec3::new(0.4, 0.0, 0.0)))
            .expect("move actor");
        r.render(&view, Camera::default(), 0.1);
        r.render(
            &view,
            Camera {
                yaw: 0.8,
                ..Camera::default()
            },
            0.2,
        );
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    #[allow(clippy::too_many_lines)]
    fn wave15_wgpu_render_graph_char_layer_lut_and_ktx2() {
        use crate::{CHAR_LAYER, RenderTargetFormat, Texture3DFormat, TextureRef, encode_ktx2};

        let instance =
            gpu::Instance::new(gpu::InstanceDescriptor::new_without_display_handle_from_env());
        let Ok(adapter) =
            pollster::block_on(instance.request_adapter(&gpu::RequestAdapterOptions::default()))
        else {
            return;
        };
        let Ok((device, queue)) = pollster::block_on(request_device(&adapter)) else {
            return;
        };

        let cube = crate::primitives::box_mesh([1.0, 1.0, 1.0]);
        let scene = Scene {
            geometries: vec![cube],
            materials: vec![
                Material {
                    base_color: [0.25, 0.55, 0.9, 1.0],
                    ..Material::default()
                },
                Material {
                    base_color: [0.95, 0.45, 0.65, 1.0],
                    ..Material::default()
                },
            ],
            instances: vec![
                Instance {
                    geometry: 0,
                    material: 0,
                    transform: Mat4::from_translation(Vec3::new(-0.6, 0.0, 0.0)),
                },
                Instance {
                    geometry: 0,
                    material: 1,
                    transform: Mat4::from_translation(Vec3::new(0.6, 0.0, 0.0)),
                },
            ],
            instance_states: vec![
                InstanceState {
                    layer_mask: 1,
                    ..InstanceState::default()
                },
                InstanceState {
                    layer_mask: CHAR_LAYER,
                    ..InstanceState::default()
                },
            ],
            ..Scene::default()
        };

        let mut r = Renderer::new(device, queue, Format::Rgba8UnormSrgb, [64, 64], scene)
            .expect("create renderer");
        let screen_tex = r.device().create_texture(&gpu::TextureDescriptor {
            label: Some("wave15 screen out"),
            size: gpu::Extent3d {
                width: 64,
                height: 64,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: gpu::TextureDimension::D2,
            format: Format::Rgba8UnormSrgb,
            usage: gpu::TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
        });
        let screen_view = screen_tex.create_view(&gpu::TextureViewDescriptor::default());

        // 1. Push a 4x4x4 3D LUT texture at Scene3D(0).
        let mut lut_data = Vec::with_capacity(4 * 4 * 4 * 4);
        for z in 0..4_u8 {
            for y in 0..4_u8 {
                for x in 0..4_u8 {
                    lut_data.extend_from_slice(&[x * 85, y * 85, z * 85, 255]);
                }
            }
        }
        let lut_id = r
            .push_texture_3d(Texture3D::new(
                4,
                4,
                4,
                Texture3DFormat::Rgba8Unorm,
                lut_data,
            ))
            .expect("push 4x4x4 LUT");
        assert_eq!(lut_id, 0);

        // 2. Mount a fragment-only WGSL composite post shader (tests auto vs_blit_quad injection).
        let composite_wgsl = r"
@group(1) @binding(0) var<uniform> u_custom: array<vec4f, 64>;
@group(1) @binding(1) var s2d: sampler;
@group(1) @binding(2) var t_world: texture_2d<f32>;
@group(1) @binding(3) var t_char: texture_2d<f32>;
@group(1) @binding(4) var t_depth: texture_2d<f32>;
@group(1) @binding(6) var s3d: sampler;
@group(1) @binding(7) var t_lut: texture_3d<f32>;

@fragment fn fs_main(@location(0) uv: vec2f) -> @location(0) vec4f {
    let world_c = textureSample(t_world, s2d, uv);
    let char_c = textureSample(t_char, s2d, uv);
    let depth_v = textureSample(t_depth, s2d, uv).r;
    let gain = max(u_custom[0].x, 0.5);
    let base = mix(world_c.rgb, char_c.rgb, clamp(char_c.a, 0.0, 1.0));
    let lut_c = textureSample(t_lut, s3d, clamp(base, vec3f(0.0), vec3f(1.0))).rgb;
    let edge = select(0.9, 1.0, depth_v < 0.999);
    return vec4f(mix(base, lut_c, 0.35) * gain * edge, 1.0);
}
";
        r.set_raw_shader(
            0,
            RawShaderDesc {
                name: "wave15_composite_lut".into(),
                glsl_vs: "#version 300 es\nvoid main(){gl_Position=vec4(0.0);}".into(),
                glsl_fs:
                    "#version 300 es\nprecision highp float;out vec4 o;void main(){o=vec4(1.0);}"
                        .into(),
                wgsl: Some(composite_wgsl.into()),
                uniforms: BTreeMap::from([("u_gain".into(), UniformValue::Float(1.0))]),
                textures: BTreeMap::from([
                    ("0_world".into(), TextureBindingSource::RenderTargetColor(0)),
                    ("1_char".into(), TextureBindingSource::RenderTargetColor(1)),
                    ("2_depth".into(), TextureBindingSource::RenderTargetDepth(0)),
                    ("3_lut".into(), TextureBindingSource::Scene3D(lut_id)),
                ]),
                ..RawShaderDesc::default()
            },
        )
        .expect("mount composite post raw shader");
        assert!(
            r.prewarm_shaders().expect("prewarm post raw shader") >= 1,
            "expected post-only raw WGSL shader to prewarm blit pipeline"
        );

        // 3. Execute multi-pass render graph:
        //    Create RT 0 (Rgba16Float + readable depth) & RT 1 (Rgba8Unorm),
        //    Pass 1: world layer (mask=1) -> RT 0,
        //    Pass 2: CHAR_LAYER -> RT 1,
        //    Pass 3: BlitPostPass compositing RT 0 + RT 1 + Depth(0) + Scene3D(0) -> screen_out.
        let receipt = r
            .execute_render_graph(
                RenderGraphCommand::Execute {
                    commands: vec![
                        RenderGraphCommand::CreateTarget(RenderTargetDesc {
                            width: 64,
                            height: 64,
                            format: RenderTargetFormat::Rgba16Float,
                            depth: true,
                            ..RenderTargetDesc::default()
                        }),
                        RenderGraphCommand::CreateTarget(RenderTargetDesc {
                            width: 64,
                            height: 64,
                            format: RenderTargetFormat::Rgba8Unorm,
                            depth: false,
                            ..RenderTargetDesc::default()
                        }),
                        RenderGraphCommand::RenderPass(Box::new(RenderPassDesc {
                            target: Some(0),
                            clear_color: Some([0.05, 0.08, 0.12, 1.0]),
                            clear_depth: Some(1.0),
                            layer_mask: Some(1),
                            ..RenderPassDesc::default()
                        })),
                        RenderGraphCommand::RenderPass(Box::new(RenderPassDesc {
                            target: Some(1),
                            clear_color: Some([0.0, 0.0, 0.0, 0.0]),
                            clear_depth: Some(1.0),
                            layer_mask: Some(CHAR_LAYER),
                            ..RenderPassDesc::default()
                        })),
                        RenderGraphCommand::BlitPostPass(Box::new(BlitPostPassDesc {
                            target: None,
                            shader_slot: 0,
                            clear_color: Some([0.0, 0.0, 0.0, 1.0]),
                            blend_mode: BlendMode::Opaque,
                            textures: BTreeMap::from([
                                ("0_world".into(), TextureBindingSource::RenderTargetColor(0)),
                                ("1_char".into(), TextureBindingSource::RenderTargetColor(1)),
                                ("2_depth".into(), TextureBindingSource::RenderTargetDepth(0)),
                                ("3_lut".into(), TextureBindingSource::Scene3D(lut_id)),
                            ]),
                            uniforms: BTreeMap::from([(
                                "u_gain".into(),
                                UniformValue::Float(1.15),
                            )]),
                            ..BlitPostPassDesc::default()
                        })),
                    ],
                },
                Some(&screen_view),
            )
            .expect("execute multi-pass render graph");
        assert_eq!(receipt.created_targets, [0, 1]);
        assert_eq!(receipt.passes_executed, 3);

        // Also verify Rg32Float render target + cleanup work without validation error.
        let rg32_id = r
            .create_render_target(RenderTargetDesc {
                width: 32,
                height: 32,
                format: RenderTargetFormat::Rg32Float,
                depth: false,
                ..RenderTargetDesc::default()
            })
            .expect("create Rg32Float render target");
        let rg32_receipt = r
            .execute_render_graph(
                RenderGraphCommand::Execute {
                    commands: vec![
                        RenderGraphCommand::RenderPass(Box::new(RenderPassDesc {
                            target: Some(rg32_id),
                            layer_mask: Some(1),
                            ..RenderPassDesc::default()
                        })),
                        RenderGraphCommand::BlitPostPass(Box::new(BlitPostPassDesc {
                            target: Some(rg32_id),
                            shader_slot: 0,
                            clear_color: Some([0.0, 0.0, 0.0, 1.0]),
                            blend_mode: BlendMode::Opaque,
                            ..BlitPostPassDesc::default()
                        })),
                        RenderGraphCommand::DestroyTarget { id: rg32_id },
                        RenderGraphCommand::DestroyTarget { id: 1 },
                        RenderGraphCommand::DestroyTarget { id: 0 },
                    ],
                },
                Some(&screen_view),
            )
            .expect("execute Rg32Float pass and cleanup");
        assert_eq!(rg32_receipt.passes_executed, 2);

        // 4. Upload a multi-mip BC7 KTX2 texture (8x8 -> 4x4 -> 2x2) and sample it in a draw.
        let bc7_block: [u8; 16] = [
            0x40, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00,
            0x00, 0x00,
        ];
        let mut mip0 = Vec::with_capacity(64);
        for _ in 0..4 {
            mip0.extend_from_slice(&bc7_block);
        }
        let mip1 = bc7_block.to_vec();
        let mip2 = bc7_block.to_vec();
        // VK_FORMAT_BC7_SRGB_BLOCK = 146
        let ktx2_bytes = encode_ktx2(8, 8, 146, &[&mip0, &mip1, &mip2]);
        let tex_id = r.upload_ktx2(&ktx2_bytes).expect("upload BC7 KTX2 texture");
        assert!(r.content.surfaces.has_uploaded_texture(tex_id));
        let ct = r
            .scene()
            .compressed_texture_for(tex_id)
            .expect("compressed texture metadata stored");
        assert_eq!(ct.levels.len(), 3);
        assert_eq!(ct.byte_len(), 96);

        r.set_material(
            0,
            Material {
                base_color: [1.0, 1.0, 1.0, 1.0],
                base_map: Some(TextureRef {
                    texture: tex_id,
                    ..TextureRef::default()
                }),
                ..Material::default()
            },
        )
        .expect("bind KTX2 texture to material 0");
        r.render(&screen_view, Camera::default(), 0.0);
    }
}
