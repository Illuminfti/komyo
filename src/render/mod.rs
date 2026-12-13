//! Shared rendering path for browser surfaces and native texture targets.
#[cfg(not(target_arch = "wasm32"))]
mod native;
#[cfg(not(target_arch = "wasm32"))]
pub use native::{save_frame, save_png};
mod plan;
mod resources;
use crate::{Armillary, Bounds, Material, Scene, Vertex};
use anyhow::{Context, Result, ensure};
use bytemuck::{Pod, Zeroable};
use glam::{Mat4, Vec3};
use plan::{Plan, Pose};
use resources::{
    Mesh, Surfaces, bind, image_view, layout, sampler_entry, texture_entry, uniform, uniform_entry,
};
use wgpu::{self as gpu, BindingResource as Binding, TextureFormat as Format};

const DEPTH: Format = Format::Depth24Plus;
const SHADOW: u32 = 1024;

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
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable, PartialEq)]
struct Frame {
    view_proj: [[f32; 4]; 4],
    light_proj: [[f32; 4]; 4],
    eye: [f32; 4],
    sun: [f32; 4],
    options: [f32; 4],
}
impl Frame {
    // Viewport edges are limited to 8192 and the preset is in 0..4.
    #[allow(clippy::cast_precision_loss)]
    fn new(camera: Camera, b: Bounds, size: [u32; 2], srgb: bool) -> Self {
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

struct Targets {
    size: [u32; 2],
    depth: gpu::TextureView,
    msaa: gpu::TextureView,
    resolved: gpu::TextureView,
    post: gpu::BindGroup,
}
impl Targets {
    fn new(d: &gpu::Device, size: [u32; 2], color: Format, layout: &gpu::BindGroupLayout) -> Self {
        let resolved = image_view(d, size, color, 1, true);
        let sampler = d.create_sampler(&gpu::SamplerDescriptor {
            mag_filter: gpu::FilterMode::Linear,
            min_filter: gpu::FilterMode::Linear,
            ..Default::default()
        });
        let post = bind(
            d,
            layout,
            &[Binding::TextureView(&resolved), Binding::Sampler(&sampler)],
        );
        Self {
            size,
            depth: image_view(d, size, DEPTH, 4, false),
            msaa: image_view(d, size, color, 4, false),
            resolved,
            post,
        }
    }
}
struct Resident {
    previous: Option<Frame>,
    actors: Vec<crate::world::Actor>,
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
        layout: &gpu::BindGroupLayout,
        scene: Scene,
    ) -> Result<Self> {
        scene.validate()?;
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
        Ok(Self {
            scene,
            plan,
            extent,
            poses,
            meshes,
            surfaces,
            animation: None,
            actors: Vec::new(),
            previous: None,
        })
    }
}

/// The renderer retains the scene and GPU resources until a replacement is ready.
pub struct Renderer {
    device: gpu::Device,
    queue: gpu::Queue,
    frame: gpu::Buffer,
    camera: gpu::BindGroup,
    mat_layout: gpu::BindGroupLayout,
    post_layout: gpu::BindGroupLayout,
    shadow_map: gpu::TextureView,
    shadow_group: gpu::BindGroup,
    shadow: gpu::RenderPipeline,
    solid: gpu::RenderPipeline,
    blend: gpu::RenderPipeline,
    wire: gpu::RenderPipeline,
    post: gpu::RenderPipeline,
    color: Format,
    srgb: bool,
    targets: Targets,
    content: Resident,
}

fn pipeline(
    d: &gpu::Device,
    layout: &gpu::PipelineLayout,
    shader: &gpu::ShaderModule,
    kind: &str,
    color: Format,
) -> gpu::RenderPipeline {
    let shadow = kind == "shadow";
    let wire = kind == "wire";
    let blend = kind == "blend";
    let post = kind == "post";
    let buffers = [
        gpu::VertexBufferLayout {
            array_stride: size_of::<Vertex>() as u64,
            step_mode: gpu::VertexStepMode::Vertex,
            attributes: &gpu::vertex_attr_array![0=>Float32x3,1=>Float32x3,2=>Float32x2,3=>Float32x4],
        },
        gpu::VertexBufferLayout {
            array_stride: size_of::<Pose>() as u64,
            step_mode: gpu::VertexStepMode::Instance,
            attributes: &gpu::vertex_attr_array![4=>Float32x4,5=>Float32x4,6=>Float32x4,7=>Float32x4,8=>Float32x4,9=>Float32x4,10=>Float32x4],
        },
    ];
    let buffers = buffers.map(Some);
    let targets = [Some(gpu::ColorTargetState {
        format: color,
        blend: blend.then_some(gpu::BlendState::ALPHA_BLENDING),
        write_mask: gpu::ColorWrites::ALL,
    })];
    d.create_render_pipeline(&gpu::RenderPipelineDescriptor {
        label: Some(kind),
        layout: Some(layout),
        vertex: gpu::VertexState {
            module: shader,
            entry_point: Some(if shadow {
                "vs_shadow"
            } else if post {
                "vs_post"
            } else {
                "vs_main"
            }),
            buffers: if post { &[] } else { &buffers },
            compilation_options: gpu::PipelineCompilationOptions::default(),
        },
        primitive: gpu::PrimitiveState {
            topology: if wire {
                gpu::PrimitiveTopology::LineList
            } else {
                gpu::PrimitiveTopology::TriangleList
            },
            ..Default::default()
        },
        depth_stencil: (!post).then_some(gpu::DepthStencilState {
            format: DEPTH,
            depth_write_enabled: Some(!blend),
            depth_compare: Some(gpu::CompareFunction::LessEqual),
            stencil: gpu::StencilState::default(),
            bias: if shadow {
                gpu::DepthBiasState {
                    constant: 2,
                    slope_scale: 2.,
                    clamp: 0.,
                }
            } else {
                gpu::DepthBiasState::default()
            },
        }),
        multisample: gpu::MultisampleState {
            count: if shadow || post { 1 } else { 4 },
            ..Default::default()
        },
        fragment: Some(gpu::FragmentState {
            module: shader,
            entry_point: Some(if shadow {
                "fs_shadow"
            } else if post {
                "fs_post"
            } else if wire {
                "fs_wire"
            } else {
                "fs_main"
            }),
            targets: if shadow { &[] } else { &targets },
            compilation_options: gpu::PipelineCompilationOptions::default(),
        }),
        multiview_mask: None,
        cache: None,
    })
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
        check_size(d, size)?;
        let frame = uniform(d, size_of::<Frame>());
        let globals = layout(d, &[uniform_entry()]);
        let camera = bind(d, &globals, &[frame.as_entire_binding()]);
        let mat_layout = layout(
            d,
            &[
                uniform_entry(),
                sampler_entry(1, false),
                texture_entry(2, false),
                texture_entry(3, false),
                texture_entry(4, false),
                texture_entry(5, false),
            ],
        );
        let content = Resident::new(d, &queue, &mat_layout, scene)?;
        let shadow_layout = layout(d, &[texture_entry(0, true), sampler_entry(1, true)]);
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
            ],
        );
        let post_layout = layout(d, &[texture_entry(0, false), sampler_entry(1, false)]);
        let make_layout = |groups: &[Option<&gpu::BindGroupLayout>]| {
            d.create_pipeline_layout(&gpu::PipelineLayoutDescriptor {
                label: None,
                bind_group_layouts: groups,
                immediate_size: 0,
            })
        };
        let main_layout = make_layout(&[Some(&globals), Some(&mat_layout), Some(&shadow_layout)]);
        let shader = d.create_shader_module(gpu::include_wgsl!("scene.wgsl"));
        let post_shader = d.create_shader_module(gpu::include_wgsl!("post.wgsl"));
        // Float render targets require an optional extension on WebGL 2.
        let color = if d.adapter_info().backend == gpu::Backend::Gl {
            Format::Rgba8Unorm
        } else {
            Format::Rgba16Float
        };
        let solid = pipeline(d, &main_layout, &shader, "solid", color);
        let blend = pipeline(d, &main_layout, &shader, "blend", color);
        let wire = pipeline(d, &main_layout, &shader, "wire", color);
        let shadow = pipeline(
            d,
            &make_layout(&[Some(&globals), Some(&mat_layout)]),
            &shader,
            "shadow",
            color,
        );
        let post = pipeline(
            d,
            &make_layout(&[Some(&globals), Some(&post_layout)]),
            &post_shader,
            "post",
            format,
        );
        let targets = Targets::new(d, size, color, &post_layout);
        Ok(Self {
            device,
            queue,
            frame,
            camera,
            mat_layout,
            post_layout,
            shadow_map,
            shadow_group,
            shadow,
            solid,
            blend,
            wire,
            post,
            color,
            srgb: format.is_srgb(),
            targets,
            content,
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
    #[must_use]
    pub fn scene(&self) -> &Scene {
        &self.content.scene
    }
    pub fn animation(&mut self, anim: Armillary) {
        self.content.animation = Some(anim);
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
        self.load(world.scene)?;
        self.content.actors = world.actors;
        Ok(())
    }
    /// # Errors
    /// Rejects unknown actor indices and invalid transforms.
    pub fn move_actor(&mut self, id: usize, root: Mat4) -> Result<()> {
        let c = &mut self.content;
        c.previous = None;
        c.actors
            .get_mut(id)
            .context("unknown actor")?
            .place(&mut c.scene, root)
    }
    /// # Errors
    /// Requires a mounted character and valid local rotations.
    pub fn pose_actor(&mut self, id: usize, rotations: &[f32]) -> Result<()> {
        let c = &mut self.content;
        let actor = c.actors.get_mut(id).context("unknown actor")?;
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
    /// # Errors
    /// Rejects empty or oversized targets.
    pub fn resize(&mut self, size: [u32; 2]) -> Result<()> {
        check_size(&self.device, size)?;
        if size != self.targets.size {
            self.targets = Targets::new(&self.device, size, self.color, &self.post_layout);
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
        let changed = material.blend != c.scene.materials[index].blend;
        c.surfaces.groups[index] = c.surfaces.make(&self.device, &self.mat_layout, &material);
        c.scene.materials[index] = material;
        c.previous = None;
        if changed {
            c.plan = Plan::new(
                &c.scene,
                c.scene
                    .geometries
                    .iter()
                    .map(crate::Geometry::bounds)
                    .collect(),
            );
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
        let mut changed = false;
        for (instance, values) in c.scene.instances.iter().zip(matrices.chunks_exact(16)) {
            let matrix = Mat4::from_cols_slice(values);
            if matrix != instance.transform {
                ensure!(crate::affine(matrix), "invalid matrix stream");
                changed = true;
            }
        }
        c.animation = None;
        if !changed {
            return Ok(());
        }
        c.previous = None;
        for (i, m) in c.scene.instances.iter_mut().zip(matrices.chunks_exact(16)) {
            i.transform = Mat4::from_cols_slice(m);
        }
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
        for (g, m) in c.scene.geometries.iter_mut().zip(&c.meshes) {
            let (new, rest) = vertices.split_at(g.vertices.len());
            vertices = rest;
            g.vertices.copy_from_slice(new);
            self.queue
                .write_buffer(&m.vertices, 0, bytemuck::cast_slice(new));
        }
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
        let t = &self.targets;
        let c = &mut self.content;
        if let Some(motion) = &c.animation {
            motion.pose(&mut c.scene, seconds);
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
            frame.view_proj = view.view_projection.to_cols_array_2d();
            frame.eye[..3].copy_from_slice(&view.eye.to_array());
        }
        // A static view can reuse the previous draw list, uniforms and shadow map.
        // The color pass still runs for every new surface texture.
        let changed = c.previous != Some(frame);
        if changed {
            self.queue
                .write_buffer(&self.frame, 0, bytemuck::bytes_of(&frame));
            c.plan.collect(
                &c.scene,
                Mat4::from_cols_array_2d(&frame.view_proj),
                Vec3::new(frame.eye[0], frame.eye[1], frame.eye[2]),
            );
            if !c.plan.poses.is_empty() {
                self.queue
                    .write_buffer(&c.poses, 0, bytemuck::cast_slice(&c.plan.poses));
            }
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
        let need_shadow = changed
            && !camera.wireframe
            && (camera.light == 3
                || c.plan
                    .batches
                    .iter()
                    .any(|b| !c.scene.materials[b.material].unlit));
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
                        store: if shadow {
                            gpu::StoreOp::Store
                        } else {
                            gpu::StoreOp::Discard
                        },
                    }),
                    stencil_ops: None,
                }),
                ..Default::default()
            });
            pass.set_bind_group(0, &self.camera, &[]);
            if !shadow {
                pass.set_bind_group(2, &self.shadow_group, &[]);
            }
            for batch in &c.plan.batches {
                let blend = c.scene.materials[batch.material].blend;
                if shadow && blend {
                    continue;
                }
                let mesh = &c.meshes[batch.geometry];
                pass.set_pipeline(if shadow {
                    &self.shadow
                } else if camera.wireframe {
                    &self.wire
                } else if blend {
                    &self.blend
                } else {
                    &self.solid
                });
                pass.set_bind_group(1, &c.surfaces.groups[batch.material], &[]);
                pass.set_vertex_buffer(0, mesh.vertices.slice(..));
                pass.set_vertex_buffer(
                    1,
                    c.poses
                        .slice(u64::from(batch.range.start) * size_of::<Pose>() as u64..),
                );
                let (indices, count) = if camera.wireframe {
                    (&mesh.wire, mesh.count * 2)
                } else {
                    (&mesh.solid, mesh.count)
                };
                pass.set_index_buffer(indices.slice(..), gpu::IndexFormat::Uint32);
                pass.draw_indexed(0..count, 0, 0..batch.range.end - batch.range.start);
            }
        }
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
            pass.set_pipeline(&self.post);
            pass.set_bind_group(0, &self.camera, &[]);
            pass.set_bind_group(1, &t.post, &[]);
            pass.draw(0..3, 0..1);
        }
        self.queue.submit([encoder.finish()]);
    }
}
fn check_size(d: &gpu::Device, size: [u32; 2]) -> Result<()> {
    let cap = d.limits().max_texture_dimension_2d.min(8192);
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
