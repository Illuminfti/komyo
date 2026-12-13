//! Shared rendering path for browser surfaces and native texture targets.
#[cfg(not(target_arch = "wasm32"))]
mod native;
#[cfg(not(target_arch = "wasm32"))]
pub use native::{save_frame, save_png};
pub(crate) mod meshopt;
mod pipelines;
pub(crate) mod plan;
#[cfg(all(target_arch = "wasm32", feature = "webgl"))]
pub(crate) mod webgl;
#[cfg(all(target_arch = "wasm32", feature = "webgl"))]
mod webgl_shaders;
use pipelines::{Kind, Pipelines, PostPipelines};
mod resources;
mod skin;
use crate::particles::ParticleInstance;
use crate::{Armillary, Bounds, EnvironmentConfig, FogMode, LightKind, Material, Scene, Vertex};
use anyhow::{Context, Result, ensure};
use bytemuck::{Pod, Zeroable};
use glam::{Mat4, Vec3};
use plan::{Plan, Pose};
use resources::{
    EnvBlock, Mesh, Surfaces, bind, black_view, depth_msaa_entry, image_view, layout,
    sampler_entry, texture_entry, unfilterable_texture_entry, uniform, uniform_entry,
    uniform_entry_at,
};
use wgpu::{self as gpu, BindingResource as Binding, TextureFormat as Format};

const DEPTH: Format = Format::Depth24Plus;
const SHADOW: u32 = 1024;
const MAX_PARTICLE_SLOTS: usize = 256;
const MAX_PARTICLE_INSTANCES: usize = 1_000_000;

/// Orbit angles in radians. A distance of one fits the loaded scene.
/// Light presets are studio, sunset, moon and ink, in that order.
#[derive(Clone, Copy, Debug)]
pub struct Camera {
    pub yaw: f32,
    pub pitch: f32,
    pub distance: f32,
    pub light: u32,
    pub wireframe: bool,
}
impl Default for Camera {
    fn default() -> Self {
        Self {
            yaw: 0.31,
            pitch: 0.19,
            distance: 1.,
            light: 0,
            wireframe: false,
        }
    }
}
/// A game-controlled camera. Matrices use column vectors, right-handed
/// coordinates and a WebGPU clip-space depth range of zero to one.
#[derive(Clone, Copy, Debug)]
pub struct View {
    view_projection: Mat4,
    eye: Vec3,
}
impl View {
    /// # Errors
    /// The matrix must be invertible. Both arguments must be finite.
    pub fn new(view_projection: Mat4, eye: Vec3) -> Result<Self> {
        ensure!(
            eye.is_finite() && view_projection.is_finite() && view_projection.inverse().is_finite(),
            "invalid view-projection or eye"
        );
        Ok(Self {
            view_projection,
            eye,
        })
    }

    #[must_use]
    pub(crate) fn view_projection(&self) -> Mat4 {
        self.view_projection
    }

    #[must_use]
    pub(crate) fn eye(&self) -> Vec3 {
        self.eye
    }
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable, PartialEq)]
pub(crate) struct Frame {
    pub(crate) view_proj: [[f32; 4]; 4],
    pub(crate) light_proj: [[f32; 4]; 4],
    pub(crate) eye: [f32; 4],
    pub(crate) sun: [f32; 4],
    pub(crate) options: [f32; 4],
}
impl Frame {
    // Viewport edges are limited to 8192 and the preset is in 0..4.
    #[allow(clippy::cast_precision_loss)]
    pub(crate) fn new(camera: Camera, b: Bounds, size: [u32; 2], srgb: bool) -> Self {
        let aspect = size[0] as f32 / size[1] as f32;
        let fov = 0.66_f32;
        let pitch = camera.pitch.clamp(-1.55, 1.55);
        let direction = Vec3::new(
            camera.yaw.sin() * pitch.cos(),
            pitch.sin(),
            camera.yaw.cos() * pitch.cos(),
        );
        let radius = b.half.length().max(0.0001);
        let fit = b.half.max_element().max(radius * 0.68);
        let distance =
            fit / (0.79 * (fov * 0.5).tan() * aspect.min(1.)) * camera.distance.clamp(0.05, 25.);
        let eye = b.center + direction * distance;
        let near = (distance - radius * 1.05).max(radius * 0.001);
        let view_proj = Mat4::perspective_rh(fov, aspect, near, distance + radius * 2.5)
            * Mat4::look_at_rh(eye, b.center, Vec3::Y);
        let sun = match camera.light {
            1 => Vec3::new(-1., 0.38, 0.42),
            2 => Vec3::new(0.8, 1., 0.15),
            _ => Vec3::new(-0.65, 0.95, 0.7),
        }
        .normalize();
        let light_proj = Mat4::orthographic_rh(
            -radius,
            radius,
            -radius,
            radius,
            0.01 * radius,
            4.0 * radius,
        ) * Mat4::look_at_rh(b.center + sun * radius * 2., b.center, Vec3::Y);
        Self {
            view_proj: view_proj.to_cols_array_2d(),
            light_proj: light_proj.to_cols_array_2d(),
            eye: eye.extend(camera.light as f32).to_array(),
            sun: sun.extend(f32::from(camera.wireframe)).to_array(),
            options: [
                1. / size[0] as f32,
                1. / size[1] as f32,
                f32::from(srgb),
                aspect,
            ],
        }
    }
}

struct BloomTargets {
    extract_view: gpu::TextureView,
    extract_group: gpu::BindGroup,
    quarter_view: gpu::TextureView,
    quarter_group: gpu::BindGroup,
    upsample_view: gpu::TextureView,
    post_with_bloom: gpu::BindGroup,
}
impl BloomTargets {
    fn new(
        d: &gpu::Device,
        size: [u32; 2],
        color: Format,
        post_layout: &gpu::BindGroupLayout,
        resolved: &gpu::TextureView,
        sampler: &gpu::Sampler,
        black: &gpu::TextureView,
    ) -> Self {
        let half = [(size[0] / 2).max(1), (size[1] / 2).max(1)];
        let quarter = [(size[0] / 4).max(1), (size[1] / 4).max(1)];
        let extract_view = image_view(d, half, color, 1, true);
        let quarter_view = image_view(d, quarter, color, 1, true);
        let upsample_view = image_view(d, half, color, 1, true);
        let extract_group = bind(
            d,
            post_layout,
            &[
                Binding::TextureView(&extract_view),
                Binding::Sampler(sampler),
                Binding::TextureView(black),
                Binding::TextureView(black),
            ],
        );
        let quarter_group = bind(
            d,
            post_layout,
            &[
                Binding::TextureView(&quarter_view),
                Binding::Sampler(sampler),
                Binding::TextureView(black),
                Binding::TextureView(black),
            ],
        );
        let post_with_bloom = bind(
            d,
            post_layout,
            &[
                Binding::TextureView(resolved),
                Binding::Sampler(sampler),
                Binding::TextureView(&upsample_view),
                Binding::TextureView(black),
            ],
        );
        Self {
            extract_view,
            extract_group,
            quarter_view,
            quarter_group,
            upsample_view,
            post_with_bloom,
        }
    }
}

struct DepthTargets {
    resolved_view: gpu::TextureView,
    resolve_group: gpu::BindGroup,
    post_with_depth: gpu::BindGroup,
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
        }
    }

    fn ensure_bloom(
        &mut self,
        d: &gpu::Device,
        color: Format,
        post_layout: &gpu::BindGroupLayout,
        black: &gpu::TextureView,
    ) {
        if self.bloom.is_none() {
            self.bloom = Some(BloomTargets::new(
                d,
                self.size,
                color,
                post_layout,
                &self.resolved,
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
                    Binding::TextureView(&bloom.upsample_view),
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
}
struct Resident {
    previous: Option<Frame>,
    actors: Vec<crate::world::Actor>,
    skins: skin::Skins,
    projected_geoms: Vec<bool>,
    scene: Scene,
    meshes: Vec<Mesh>,
    surfaces: Surfaces,
    poses: gpu::Buffer,
    plan: Plan,
    extent: Bounds,
    animation: Option<Armillary>,
}
impl Resident {
    fn new(
        d: &gpu::Device,
        q: &gpu::Queue,
        layout: &resources::MaterialLayout,
        scene: Scene,
    ) -> Result<Self> {
        scene.validate()?;
        Self::new_validated(d, q, layout, scene)
    }

    fn new_validated(
        d: &gpu::Device,
        q: &gpu::Queue,
        layout: &resources::MaterialLayout,
        scene: Scene,
    ) -> Result<Self> {
        ensure!(!scene.instances.is_empty(), "scene has no mesh instances");
        let bounds = scene
            .geometries
            .iter()
            .map(crate::Geometry::bounds)
            .collect::<Vec<_>>();
        let extent = scene.extent(&bounds);
        ensure!(
            extent.center.is_finite() && extent.half.length().is_finite(),
            "invalid scene bounds"
        );
        let plan = Plan::new(&scene, bounds);
        let poses = d.create_buffer(&gpu::BufferDescriptor {
            label: Some("instance stream"),
            size: (scene.instances.len() * size_of::<Pose>()) as u64,
            usage: gpu::BufferUsages::VERTEX | gpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let meshes = scene.geometries.iter().map(|g| Mesh::new(d, g)).collect();
        let surfaces = Surfaces::new(d, q, layout, &scene);
        let projected_geoms = vec![false; scene.geometries.len()];
        Ok(Self {
            scene,
            plan,
            extent,
            poses,
            meshes,
            surfaces,
            animation: None,
            actors: Vec::new(),
            skins: skin::Skins::default(),
            projected_geoms,
            previous: None,
        })
    }
}

/// The renderer retains the scene and GPU resources until a replacement is ready.
pub struct Renderer {
    device: gpu::Device,
    queue: gpu::Queue,
    frame: gpu::Buffer,
    env_buf: gpu::Buffer,
    camera: gpu::BindGroup,
    env_group: gpu::BindGroup,
    empty_group: gpu::BindGroup,
    black_tex: gpu::TextureView,
    mat_layout: resources::MaterialLayout,
    post_layout: gpu::BindGroupLayout,
    depth_resolve_layout: gpu::BindGroupLayout,
    depth_resolve_supported: bool,
    shadow_map: gpu::TextureView,
    shadow_group: gpu::BindGroup,
    skinned_globals: gpu::BindGroupLayout,
    regular: Pipelines,
    skinned: Pipelines,
    post: PostPipelines,
    color: Format,
    srgb: bool,
    targets: Targets,
    content: Resident,
    particle_batches: Vec<Option<ParticleBatch>>,
}

impl Renderer {
    /// # Errors
    /// The scene and target dimensions must pass validation.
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
        let globals = layout(d, &[uniform_entry()]);
        let camera = bind(d, &globals, &[frame.as_entire_binding()]);
        let env_layout = layout(d, &[uniform_entry()]);
        let env_group = bind(d, &env_layout, &[env_buf.as_entire_binding()]);
        let empty_layout = layout(d, &[]);
        let empty_group = bind(d, &empty_layout, &[]);
        let black_tex = black_view(d, &queue);
        let mat_layout = resources::material_layout(d);
        let content = Resident::new(d, &queue, &mat_layout, scene)?;
        let (shadow_layout, shadow_map, shadow_group) = create_shadow_resources(d, &env_buf);
        let post_layout = layout(
            d,
            &[
                texture_entry(0, false),
                sampler_entry(1, false),
                texture_entry(2, false),
                unfilterable_texture_entry(3),
            ],
        );
        let depth_resolve_layout = layout(d, &[depth_msaa_entry(0)]);
        let skinned_globals = resources::skin_layout(d);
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
            &shadow_layout,
            &empty_layout,
            &shader,
            color,
            false,
        );
        let skinned = Pipelines::new(
            d,
            &skinned_globals,
            &mat_layout,
            &shadow_layout,
            &empty_layout,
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
        let targets = Targets::new(
            d,
            size,
            color,
            &post_layout,
            &black_tex,
            depth_resolve_supported,
        );
        Ok(Self {
            device,
            queue,
            frame,
            env_buf,
            camera,
            env_group,
            empty_group,
            black_tex,
            mat_layout,
            post_layout,
            depth_resolve_layout,
            depth_resolve_supported,
            shadow_map,
            shadow_group,
            skinned_globals,
            regular,
            skinned,
            post,
            color,
            srgb: format.is_srgb(),
            targets,
            content,
            particle_batches: Vec::new(),
        })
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
    /// Rejects invalid environment parameters or more than 16 dynamic lights.
    pub fn set_environment(&mut self, env: EnvironmentConfig) -> Result<()> {
        env.validate()?;
        self.content.scene.environment = env;
        self.content.previous = None;
        Ok(())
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
        let buffer = self.device.create_buffer(&gpu::BufferDescriptor {
            label: Some("particle instances"),
            size: (capacity * size_of::<ParticleInstance>()) as u64,
            usage: gpu::BufferUsages::VERTEX | gpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        self.queue
            .write_buffer(&buffer, 0, bytemuck::cast_slice(instances));
        self.particle_batches[slot] = Some(ParticleBatch {
            buffer,
            capacity,
            count,
            additive,
        });
        Ok(())
    }
    /// Remove all active GPU instanced particle batches.
    pub fn clear_particle_batches(&mut self) {
        self.particle_batches.clear();
    }
    /// # Errors
    /// Validation failure leaves the resident scene intact.
    pub fn load(&mut self, scene: Scene) -> Result<()> {
        self.content = Resident::new(&self.device, &self.queue, &self.mat_layout, scene)?;
        Ok(())
    }
    /// Transfer all geometry, bindings and actors in a single scene update.
    ///
    /// # Errors
    /// Invalid or empty scenes leave the current world mounted.
    pub fn mount(&mut self, world: crate::World) -> Result<()> {
        let (scene, actors) = world.into_parts();
        self.content = Resident::new_validated(&self.device, &self.queue, &self.mat_layout, scene)?;
        let c = &mut self.content;
        c.actors = actors;
        c.skins = skin::Skins::new(
            &self.device,
            &self.queue,
            &self.skinned_globals,
            &self.frame,
            &c.actors,
            &mut c.meshes,
            &c.scene,
        );
        c.projected_geoms = c
            .meshes
            .iter()
            .enumerate()
            .map(|(g, m)| m.white && c.skins.get(g).is_some())
            .collect();
        c.skins
            .flush_poses(&mut c.actors, &mut c.scene, &mut c.plan);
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
        c.skins.mark_moved(id);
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
    /// Evaluate glTF 2.0 morph target weights on actor `id` and upload modified vertex buffers.
    ///
    /// # Errors
    /// Rejects unknown actors, non-finite weights, or actors without morph targets.
    pub fn set_morph_weights(&mut self, id: usize, weights: &[f32]) -> Result<()> {
        let c = &mut self.content;
        let touched = c
            .actors
            .get_mut(id)
            .context("unknown actor")?
            .set_morph_weights(&mut c.scene, weights)?;
        for geom in touched {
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
            self.content.previous = None;
        }
        Ok(())
    }
    #[must_use]
    pub fn draws(&self) -> usize {
        self.content.plan.batches.len()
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
        let changed = material.blend != old.blend
            || material.unlit != old.unlit
            || material.double_sided != old.double_sided
            || (material.alpha_cutoff > 0.) != (old.alpha_cutoff > 0.);
        let group = c.surfaces.make(
            &self.device,
            &self.queue,
            &self.mat_layout,
            &c.scene.textures,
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
                    .map(crate::Geometry::bounds)
                    .collect(),
            );
            c.skins
                .flush_poses(&mut c.actors, &mut c.scene, &mut c.plan);
            c.skins.refresh_all_bounds(&c.actors, &mut c.plan);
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
    /// Update a single geometry's vertex buffer and bounds in place without
    /// rebuilding unrelated meshes or skins.
    ///
    /// # Errors
    /// Rejects out-of-range geometry handles, mismatched vertex counts, or non-finite values.
    pub fn update_geometry_vertices(&mut self, geom: usize, vertices: &[Vertex]) -> Result<()> {
        let c = &mut self.content;
        let target = c
            .scene
            .geometries
            .get_mut(geom)
            .context("geometry out of range")?;
        ensure!(
            vertices.len() == target.vertices.len()
                && bytemuck::cast_slice::<Vertex, f32>(vertices)
                    .iter()
                    .all(|v| v.is_finite()),
            "invalid vertex stream"
        );
        let mesh = &mut c.meshes[geom];
        mesh.restore_indices(&self.device, target);
        mesh.white = vertices
            .iter()
            .all(|v| v.color.map(f32::to_bits) == [1f32.to_bits(); 4]);
        target.vertices.copy_from_slice(vertices);
        self.queue
            .write_buffer(&mesh.vertices, 0, bytemuck::cast_slice(vertices));
        c.plan.update_bound(geom, target.bounds());
        c.previous = None;
        Ok(())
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
    /// Render using automatic orbit framing.
    pub fn render(&mut self, out: &gpu::TextureView, camera: Camera, seconds: f32) {
        self.render_from(out, camera, seconds, None);
    }
    /// Supply a game's own view and projection while keeping the selected light and wireframe settings.
    // Keep the commands in execution order so attachment lifetimes remain explicit.
    #[allow(clippy::too_many_lines)]
    pub fn render_from(
        &mut self,
        out: &gpu::TextureView,
        camera: Camera,
        seconds: f32,
        view: Option<View>,
    ) {
        let has_bloom = self.content.scene.environment.bloom_intensity > 0.0;
        let has_depth =
            self.content.scene.environment.needs_depth_resolve() && self.depth_resolve_supported;
        if has_bloom {
            self.targets
                .ensure_bloom(&self.device, self.color, &self.post_layout, &self.black_tex);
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
        let t = &self.targets;
        let c = &mut self.content;
        let has_fog = c.scene.environment.fog_mode != FogMode::None;
        if let Some(motion) = &c.animation {
            c.plan.sync_single_models_to_scene(&mut c.scene);
            motion.pose(&mut c.scene, seconds);
            c.plan.invalidate_scene_bounds();
            c.previous = None;
        }
        let mut frame = Frame::new(
            Camera {
                yaw: camera.yaw + c.scene.front_yaw,
                ..camera
            },
            c.extent,
            t.size,
            self.srgb,
        );
        if let Some(view) = view {
            frame.view_proj = view.view_projection().to_cols_array_2d();
            frame.eye[..3].copy_from_slice(&view.eye().to_array());
        }
        if let Some(dir_light) = c
            .scene
            .environment
            .lights
            .iter()
            .find(|l| l.kind == LightKind::Directional)
        {
            let sun = -Vec3::from_array(dir_light.normalized_direction());
            let up = if sun.y.abs() > 0.99 { Vec3::Z } else { Vec3::Y };
            let radius = c.extent.half.length().max(0.0001);
            let light_proj =
                Mat4::orthographic_rh(
                    -radius,
                    radius,
                    -radius,
                    radius,
                    0.01 * radius,
                    4.0 * radius,
                ) * Mat4::look_at_rh(c.extent.center + sun * radius * 2., c.extent.center, up);
            frame.light_proj = light_proj.to_cols_array_2d();
            frame.sun = sun.extend(f32::from(camera.wireframe)).to_array();
        }
        // A static view can reuse the previous draw list, uniforms and shadow map.
        // The color pass still runs for every new surface texture.
        let changed = c.previous != Some(frame);
        let mut need_shadow = false;
        if changed {
            c.plan.sync_single_models_to_scene(&mut c.scene);
            c.skins
                .flush_poses(&mut c.actors, &mut c.scene, &mut c.plan);
            let vp = Mat4::from_cols_array_2d(&frame.view_proj);
            let eye = Vec3::new(frame.eye[0], frame.eye[1], frame.eye[2]);
            let skip_poses =
                if !camera.wireframe && camera.light != 3 && !c.skins.independent && !has_fog {
                    c.projected_geoms.as_slice()
                } else {
                    &[]
                };
            c.plan.collect_with_options(
                &c.scene,
                vp,
                eye,
                skip_poses,
                camera.light == 3 || has_fog,
            );
            let has_dir_shadow = c.scene.environment.lights.is_empty()
                || c.scene
                    .environment
                    .lights
                    .iter()
                    .any(|l| l.kind == LightKind::Directional);
            need_shadow =
                !camera.wireframe && (camera.light == 3 || (has_dir_shadow && c.plan.has_lit));
            let env_block = EnvBlock::from_env(&c.scene.environment, vp, has_bloom, has_depth);
            self.queue
                .write_buffer(&self.frame, 0, bytemuck::bytes_of(&frame));
            self.queue
                .write_buffer(&self.env_buf, 0, bytemuck::bytes_of(&env_block));
            if c.plan.need_poses {
                self.queue
                    .write_buffer(&c.poses, 0, bytemuck::cast_slice(&c.plan.poses));
            }
            let skin_cam = if has_fog {
                Camera { light: 3, ..camera }
            } else {
                camera
            };
            c.skins.upload_visible(
                &self.queue,
                &c.actors,
                &c.scene,
                &c.meshes,
                &c.plan,
                skin_cam,
                vp,
                need_shadow,
            );
            c.previous = Some(frame);
        }
        let mut encoder = self
            .device
            .create_command_encoder(&gpu::CommandEncoderDescriptor::default());
        let color = [Some(gpu::RenderPassColorAttachment {
            view: &t.msaa,
            depth_slice: None,
            resolve_target: Some(&t.resolved),
            ops: gpu::Operations {
                load: gpu::LoadOp::Clear(gpu::Color::TRANSPARENT),
                store: gpu::StoreOp::Discard,
            },
        })];
        for shadow in [true, false] {
            if shadow && !need_shadow {
                continue;
            }
            let mut pass = encoder.begin_render_pass(&gpu::RenderPassDescriptor {
                label: Some(if shadow { "shadow" } else { "geometry" }),
                color_attachments: if shadow { &[] } else { &color },
                depth_stencil_attachment: Some(gpu::RenderPassDepthStencilAttachment {
                    view: if shadow { &self.shadow_map } else { &t.depth },
                    depth_ops: Some(gpu::Operations {
                        load: gpu::LoadOp::Clear(1.),
                        store: if shadow || has_depth {
                            gpu::StoreOp::Store
                        } else {
                            gpu::StoreOp::Discard
                        },
                    }),
                    stencil_ops: None,
                }),
                ..Default::default()
            });
            if !shadow {
                pass.set_bind_group(2, &self.shadow_group, &[]);
            }
            let mut bound_actor = None;
            let mut bound_pipeline = None;
            let mut bound_group0 = None;
            let mut bound_mat = None;
            for batch in &c.plan.batches {
                let m = &c.scene.materials[batch.material];
                if shadow && m.blend {
                    continue;
                }
                let mesh = &c.meshes[batch.geometry];
                let stream = c.skins.get(batch.geometry);
                let is_skinned = stream.is_some();
                let pipelines = if is_skinned {
                    &self.skinned
                } else {
                    &self.regular
                };
                let kind = Kind::choose_with_fog(
                    m,
                    camera,
                    shadow,
                    mesh,
                    batch.front,
                    is_skinned && !c.skins.independent,
                    has_fog,
                );
                let project = kind.projected();
                if bound_pipeline != Some((is_skinned, kind)) {
                    pass.set_pipeline(pipelines.get(&self.device, kind));
                    bound_pipeline = Some((is_skinned, kind));
                }
                if kind != Kind::ShadowOpaque {
                    let mat_key = (batch.material, project);
                    if bound_mat != Some(mat_key) {
                        let groups = &c.surfaces.groups[batch.material];
                        pass.set_bind_group(1, groups.select(project), &[]);
                        bound_mat = Some(mat_key);
                    }
                }
                if let Some(stream) = stream {
                    let g0 = Group0::Skin(stream.actor, stream.palette);
                    if bound_group0 != Some(g0) {
                        pass.set_bind_group(0, &stream.group, &[]);
                        bound_group0 = Some(g0);
                    }
                    let packed = c.skins.mesh(stream);
                    if project {
                        if bound_actor != Some(stream.actor) {
                            pass.set_vertex_buffer(0, packed.vertices.slice(..));
                            pass.set_index_buffer(packed.indices.slice(..), packed.format);
                            bound_actor = Some(stream.actor);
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
                    pass.set_bind_group(0, &self.camera, &[]);
                    bound_group0 = Some(Group0::Camera);
                }
                bound_actor = None;
                pass.set_vertex_buffer(0, mesh.vertices.slice(..));
                pass.set_vertex_buffer(
                    1,
                    c.poses
                        .slice(u64::from(batch.range.start) * size_of::<Pose>() as u64..),
                );
                let (indices, count, format) = if camera.wireframe {
                    (
                        mesh.wire(&self.device, &c.scene.geometries[batch.geometry].indices),
                        mesh.count * 2,
                        gpu::IndexFormat::Uint32,
                    )
                } else {
                    (&mesh.solid, mesh.count, mesh.format)
                };
                pass.set_index_buffer(indices.slice(..), format);
                pass.draw_indexed(0..count, 0, 0..batch.range.end - batch.range.start);
            }
            if !shadow {
                draw_particles(
                    &self.device,
                    &mut pass,
                    &self.regular,
                    &self.camera,
                    &self.empty_group,
                    &self.shadow_group,
                    &self.particle_batches,
                );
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
            pass.set_pipeline(self.post.finish());
            pass.set_bind_group(0, &self.camera, &[]);
            pass.set_bind_group(1, finish_group, &[]);
            pass.set_bind_group(2, &self.env_group, &[]);
            pass.draw(0..3, 0..1);
        }
        self.queue.submit([encoder.finish()]);
    }
}

fn create_shadow_resources(
    d: &gpu::Device,
    env_buf: &gpu::Buffer,
) -> (gpu::BindGroupLayout, gpu::TextureView, gpu::BindGroup) {
    let shadow_layout = layout(
        d,
        &[
            texture_entry(0, true),
            sampler_entry(1, true),
            uniform_entry_at(2, gpu::ShaderStages::VERTEX_FRAGMENT),
        ],
    );
    let shadow_map = image_view(d, [SHADOW; 2], DEPTH, 1, true);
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
        ],
    );
    (shadow_layout, shadow_map, shadow_group)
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

fn encode_depth_resolve(
    d: &gpu::Device,
    encoder: &mut gpu::CommandEncoder,
    post: &PostPipelines,
    depth_rt: &DepthTargets,
) {
    let mut pass = encoder.begin_render_pass(&gpu::RenderPassDescriptor {
        label: Some("depth resolve"),
        color_attachments: &[Some(gpu::RenderPassColorAttachment {
            view: &depth_rt.resolved_view,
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
    pass.set_bind_group(0, &depth_rt.resolve_group, &[]);
    pass.draw(0..3, 0..1);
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
        &bloom.extract_view,
        post.bloom_extract(d),
        camera,
        scene_group,
        env_group,
    );
    run_fullscreen(
        encoder,
        "bloom down",
        &bloom.quarter_view,
        post.bloom_down(d),
        camera,
        &bloom.extract_group,
        env_group,
    );
    run_fullscreen(
        encoder,
        "bloom up",
        &bloom.upsample_view,
        post.bloom_up(d),
        camera,
        &bloom.quarter_group,
        env_group,
    );
}
#[derive(Clone, Copy, PartialEq, Eq)]
enum Group0 {
    Camera,
    Skin(usize, usize),
}

pub(crate) fn check_size(max_texture_size: u32, size: [u32; 2]) -> Result<()> {
    let cap = max_texture_size.min(8192);
    ensure!(
        size.into_iter().all(|n| (1..=cap).contains(&n)) && size[0] * size[1] <= 16_777_216,
        "viewport exceeds device or area limit"
    );
    Ok(())
}
/// # Errors
/// Propagates device request errors from the selected adapter.
pub async fn request_device(adapter: &gpu::Adapter) -> Result<(gpu::Device, gpu::Queue)> {
    let limits = gpu::Limits::downlevel_webgl2_defaults().using_resolution(adapter.limits());
    Ok(adapter
        .request_device(&gpu::DeviceDescriptor {
            required_limits: limits,
            ..Default::default()
        })
        .await?)
}
