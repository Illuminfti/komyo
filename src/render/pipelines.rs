//! Select render state per batch. Only shader variants used by the scene
//! incur pipeline compilation. All variants share the same source modules.
use super::{Camera, DEPTH, Format, Material, Pose, Vertex, gpu, resources, skin};
use std::sync::OnceLock;

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Kind {
    Shadow,
    ShadowOpaque,
    Wire,
    Solid,
    Blend,
    Color,
    Translucent,
    OpaqueFront,
    OpaqueBoth,
    ProjectFront,
    ProjectBoth,
    ProjectMask,
    ProjectBlend,
    ParticleAlpha,
    ParticleAdditive,
    Line,
    Sprite,
    Post,
    Ldr,
    BloomExtract,
    BloomDown,
    BloomUp,
}
use Kind::{
    Blend, BloomDown, BloomExtract, BloomUp, Color, Ldr, Line, OpaqueBoth, OpaqueFront,
    ParticleAdditive, ParticleAlpha, Post, ProjectBlend, ProjectBoth, ProjectFront, ProjectMask,
    Shadow, ShadowOpaque, Solid, Sprite, Translucent, Wire,
};

impl Kind {
    #[allow(clippy::too_many_arguments, clippy::fn_params_excessive_bools)]
    pub fn choose_with_fog(
        m: &Material,
        camera: Camera,
        shadow: bool,
        mesh: &resources::Mesh,
        front: bool,
        shared_root: bool,
        has_fog: bool,
    ) -> Self {
        if !shadow
            && !camera.wireframe
            && (has_fog || m.transmission > 0.01 || m.stylized_mode != 0)
        {
            return if m.blend { Blend } else { Solid };
        }
        Self::choose(m, camera, shadow, mesh, front, shared_root)
    }
    pub fn choose(
        m: &Material,
        camera: Camera,
        shadow: bool,
        mesh: &resources::Mesh,
        front: bool,
        shared_root: bool,
    ) -> Self {
        if shadow {
            return if m.alpha_cutoff > 0. {
                Shadow
            } else {
                ShadowOpaque
            };
        }
        if camera.wireframe {
            return Wire;
        }
        if camera.light == 3 || !m.unlit {
            return if m.blend { Blend } else { Solid };
        }
        let plain = mesh.white && m.emissive.iter().all(|&x| x == 0.);
        // Only single-sided, non-mirrored draws can rely on CCW raster culling.
        if plain && shared_root && front && !m.double_sided {
            return if m.blend {
                ProjectBlend
            } else if m.alpha_cutoff == 0. {
                ProjectFront
            } else {
                ProjectMask
            };
        }
        if plain && !m.blend && m.alpha_cutoff == 0. {
            if m.double_sided {
                return if shared_root { ProjectBoth } else { OpaqueBoth };
            }
            if front {
                return OpaqueFront;
            }
        }
        if m.blend { Translucent } else { Color }
    }
    pub fn projected(self) -> bool {
        matches!(
            self,
            ProjectFront | ProjectBoth | ProjectMask | ProjectBlend
        )
    }
    fn textured(self) -> bool {
        self.projected() || matches!(self, OpaqueFront | OpaqueBoth)
    }
    fn vertex(self, skinned: bool) -> &'static str {
        match (self, skinned) {
            (Post | Ldr | BloomExtract | BloomDown | BloomUp, _) => "vs_post",
            (ParticleAlpha | ParticleAdditive, _) => "vs_particle",
            (Line, _) => "vs_line",
            (Sprite, _) => "vs_sprite",
            (ShadowOpaque, true) => "vs_skin_shadow_opaque",
            (ShadowOpaque, false) => "vs_shadow_opaque",
            (Shadow, true) => "vs_skin_shadow",
            (Shadow, false) => "vs_shadow",
            (ProjectFront | ProjectBoth | ProjectMask | ProjectBlend, _) => "vs_projected",
            (OpaqueFront | OpaqueBoth, true) => "vs_skin_opaque",
            (OpaqueFront | OpaqueBoth, false) => "vs_opaque",
            (Color | Translucent, true) => "vs_skin_color",
            (Color | Translucent, false) => "vs_color",
            (_, true) => "vs_skin",
            (_, false) => "vs_main",
        }
    }
    fn fragment(self) -> Option<&'static str> {
        match self {
            ShadowOpaque => None,
            ParticleAlpha | ParticleAdditive => Some("fs_particle"),
            Line => Some("fs_line"),
            Sprite => Some("fs_sprite"),
            Post => Some("fs_post"),
            Ldr => Some("fs_ldr"),
            BloomExtract => Some("fs_bloom_extract"),
            BloomDown => Some("fs_bloom_down"),
            BloomUp => Some("fs_bloom_up"),
            Shadow => Some("fs_shadow"),
            Wire => Some("fs_wire"),
            ProjectMask | ProjectBlend => Some("fs_cutout"),
            ProjectFront | ProjectBoth | OpaqueFront | OpaqueBoth => Some("fs_opaque"),
            Color | Translucent => Some("fs_color"),
            Solid | Blend => Some("fs_main"),
        }
    }
}

fn layout(d: &gpu::Device, groups: &[Option<&gpu::BindGroupLayout>]) -> gpu::PipelineLayout {
    d.create_pipeline_layout(&gpu::PipelineLayoutDescriptor {
        label: None,
        bind_group_layouts: groups,
        immediate_size: 0,
    })
}

const PARTICLE_ADDITIVE_BLEND: gpu::BlendState = gpu::BlendState {
    color: gpu::BlendComponent {
        src_factor: gpu::BlendFactor::SrcAlpha,
        dst_factor: gpu::BlendFactor::One,
        operation: gpu::BlendOperation::Add,
    },
    alpha: gpu::BlendComponent::OVER,
};

const DEPTH_RESOLVE_WGSL: &str = r"
@group(0) @binding(0) var depth_msaa: texture_depth_multisampled_2d;

@vertex fn vs_depth_resolve(@builtin(vertex_index) i: u32) -> @builtin(position) vec4f {
    let p = vec2f(f32((i << 1u) & 2u), f32(i & 2u));
    return vec4f(p * 2.0 - 1.0, 0.0, 1.0);
}

@fragment fn fs_depth_resolve(@builtin(position) pos: vec4f) -> @location(0) vec4f {
    let dims = vec2i(textureDimensions(depth_msaa));
    let coord = clamp(vec2i(pos.xy), vec2i(0), dims - vec2i(1));
    let d0 = textureLoad(depth_msaa, coord, 0);
    let d1 = textureLoad(depth_msaa, coord, 1);
    let d2 = textureLoad(depth_msaa, coord, 2);
    let d3 = textureLoad(depth_msaa, coord, 3);
    return vec4f(min(min(d0, d1), min(d2, d3)), 0.0, 0.0, 1.0);
}
";

pub(super) struct Pipelines {
    main: gpu::PipelineLayout,
    shadow: gpu::PipelineLayout,
    shadow_opaque: gpu::PipelineLayout,
    projected: gpu::PipelineLayout,
    particle: gpu::PipelineLayout,
    sprite: gpu::PipelineLayout,
    shader: gpu::ShaderModule,
    color: Format,
    skinned: bool,
    cache: [OnceLock<gpu::RenderPipeline>; Kind::Post as usize],
}
impl Pipelines {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        d: &gpu::Device,
        globals: &gpu::BindGroupLayout,
        mat: &resources::MaterialLayout,
        shadow: &gpu::BindGroupLayout,
        empty: &gpu::BindGroupLayout,
        shader: &gpu::ShaderModule,
        color: Format,
        skinned: bool,
    ) -> Self {
        Self {
            main: layout(d, &[Some(globals), Some(&mat.full), Some(shadow)]),
            shadow: layout(d, &[Some(globals), Some(&mat.full)]),
            shadow_opaque: layout(d, &[Some(globals)]),
            projected: layout(d, &[Some(globals), Some(&mat.base), Some(shadow)]),
            particle: layout(d, &[Some(globals), Some(empty), Some(shadow)]),
            sprite: layout(d, &[Some(globals), Some(&mat.sprite), Some(shadow)]),
            shader: shader.clone(),
            color,
            skinned,
            cache: std::array::from_fn(|_| OnceLock::new()),
        }
    }
    pub fn get(&self, d: &gpu::Device, kind: Kind) -> &gpu::RenderPipeline {
        self.cache[kind as usize].get_or_init(|| {
            if matches!(kind, ParticleAlpha | ParticleAdditive) {
                return particle_pipeline(
                    d,
                    &self.particle,
                    &self.shader,
                    self.color,
                    kind == ParticleAdditive,
                );
            }
            if kind == Line {
                return line_pipeline(d, &self.particle, &self.shader, self.color);
            }
            if kind == Sprite {
                return sprite_pipeline(d, &self.sprite, &self.shader, self.color);
            }
            let group = if kind == ShadowOpaque {
                &self.shadow_opaque
            } else if kind == Shadow {
                &self.shadow
            } else if kind.projected() {
                &self.projected
            } else {
                &self.main
            };
            pipeline(d, group, &self.shader, kind, self.color, self.skinned)
        })
    }
}
pub(super) struct PostPipelines {
    shader: gpu::ShaderModule,
    layout: gpu::PipelineLayout,
    depth_resolve_layout: gpu::PipelineLayout,
    finish: gpu::RenderPipeline,
    color: Format,
    bloom_extract: OnceLock<gpu::RenderPipeline>,
    bloom_down: OnceLock<gpu::RenderPipeline>,
    bloom_up: OnceLock<gpu::RenderPipeline>,
    depth_resolve: OnceLock<gpu::RenderPipeline>,
}

impl PostPipelines {
    pub fn new(
        d: &gpu::Device,
        globals: &gpu::BindGroupLayout,
        image: &gpu::BindGroupLayout,
        env: &gpu::BindGroupLayout,
        depth_resolve_group: &gpu::BindGroupLayout,
        format: Format,
        color: Format,
    ) -> Self {
        let shader = d.create_shader_module(gpu::include_wgsl!("post.wgsl"));
        let post_layout = layout(d, &[Some(globals), Some(image), Some(env)]);
        let depth_resolve_layout = layout(d, &[Some(depth_resolve_group)]);
        let kind = if color == Format::Rgba8Unorm {
            Ldr
        } else {
            Post
        };
        let finish = pipeline(d, &post_layout, &shader, kind, format, false);
        Self {
            shader,
            layout: post_layout,
            depth_resolve_layout,
            finish,
            color,
            bloom_extract: OnceLock::new(),
            bloom_down: OnceLock::new(),
            bloom_up: OnceLock::new(),
            depth_resolve: OnceLock::new(),
        }
    }

    pub fn finish(&self) -> &gpu::RenderPipeline {
        &self.finish
    }

    pub fn bloom_extract(&self, d: &gpu::Device) -> &gpu::RenderPipeline {
        self.bloom_extract.get_or_init(|| {
            pipeline(
                d,
                &self.layout,
                &self.shader,
                BloomExtract,
                self.color,
                false,
            )
        })
    }

    pub fn bloom_down(&self, d: &gpu::Device) -> &gpu::RenderPipeline {
        self.bloom_down
            .get_or_init(|| pipeline(d, &self.layout, &self.shader, BloomDown, self.color, false))
    }

    pub fn bloom_up(&self, d: &gpu::Device) -> &gpu::RenderPipeline {
        self.bloom_up
            .get_or_init(|| pipeline(d, &self.layout, &self.shader, BloomUp, self.color, false))
    }

    pub fn depth_resolve(&self, d: &gpu::Device) -> &gpu::RenderPipeline {
        self.depth_resolve.get_or_init(|| {
            let module = d.create_shader_module(gpu::ShaderModuleDescriptor {
                label: Some("depth_resolve"),
                source: gpu::ShaderSource::Wgsl(DEPTH_RESOLVE_WGSL.into()),
            });
            let targets = [Some(gpu::ColorTargetState {
                format: Format::R32Float,
                blend: None,
                write_mask: gpu::ColorWrites::ALL,
            })];
            d.create_render_pipeline(&gpu::RenderPipelineDescriptor {
                label: Some("vs_depth_resolve"),
                layout: Some(&self.depth_resolve_layout),
                vertex: gpu::VertexState {
                    module: &module,
                    entry_point: Some("vs_depth_resolve"),
                    buffers: &[],
                    compilation_options: gpu::PipelineCompilationOptions::default(),
                },
                primitive: gpu::PrimitiveState::default(),
                depth_stencil: None,
                multisample: gpu::MultisampleState::default(),
                fragment: Some(gpu::FragmentState {
                    module: &module,
                    entry_point: Some("fs_depth_resolve"),
                    targets: &targets,
                    compilation_options: gpu::PipelineCompilationOptions::default(),
                }),
                multiview_mask: None,
                cache: None,
            })
        })
    }
}

fn depth_state(shadow: bool, blend: bool) -> gpu::DepthStencilState {
    gpu::DepthStencilState {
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
    }
}

fn line_pipeline(
    d: &gpu::Device,
    layout: &gpu::PipelineLayout,
    shader: &gpu::ShaderModule,
    color: Format,
) -> gpu::RenderPipeline {
    let attrs = gpu::vertex_attr_array![0 => Float32x3, 1 => Float32x4];
    let buffers = [Some(gpu::VertexBufferLayout {
        array_stride: size_of::<crate::LineVertex>() as u64,
        step_mode: gpu::VertexStepMode::Vertex,
        attributes: &attrs,
    })];
    let targets = [Some(gpu::ColorTargetState {
        format: color,
        blend: Some(gpu::BlendState::ALPHA_BLENDING),
        write_mask: gpu::ColorWrites::ALL,
    })];
    d.create_render_pipeline(&gpu::RenderPipelineDescriptor {
        label: Some("vs_line"),
        layout: Some(layout),
        vertex: gpu::VertexState {
            module: shader,
            entry_point: Some("vs_line"),
            buffers: &buffers,
            compilation_options: gpu::PipelineCompilationOptions::default(),
        },
        primitive: gpu::PrimitiveState {
            cull_mode: None,
            topology: gpu::PrimitiveTopology::LineList,
            ..Default::default()
        },
        depth_stencil: Some(depth_state(false, false)),
        multisample: gpu::MultisampleState {
            count: 4,
            ..Default::default()
        },
        fragment: Some(gpu::FragmentState {
            module: shader,
            entry_point: Some("fs_line"),
            targets: &targets,
            compilation_options: gpu::PipelineCompilationOptions::default(),
        }),
        multiview_mask: None,
        cache: None,
    })
}

fn sprite_pipeline(
    d: &gpu::Device,
    layout: &gpu::PipelineLayout,
    shader: &gpu::ShaderModule,
    color: Format,
) -> gpu::RenderPipeline {
    let attrs = gpu::vertex_attr_array![0 => Float32x4, 1 => Float32x4, 2 => Float32x4];
    let buffers = [Some(gpu::VertexBufferLayout {
        array_stride: size_of::<crate::SpriteInstance>() as u64,
        step_mode: gpu::VertexStepMode::Instance,
        attributes: &attrs,
    })];
    let targets = [Some(gpu::ColorTargetState {
        format: color,
        blend: Some(gpu::BlendState::ALPHA_BLENDING),
        write_mask: gpu::ColorWrites::ALL,
    })];
    d.create_render_pipeline(&gpu::RenderPipelineDescriptor {
        label: Some("vs_sprite"),
        layout: Some(layout),
        vertex: gpu::VertexState {
            module: shader,
            entry_point: Some("vs_sprite"),
            buffers: &buffers,
            compilation_options: gpu::PipelineCompilationOptions::default(),
        },
        primitive: gpu::PrimitiveState {
            cull_mode: None,
            topology: gpu::PrimitiveTopology::TriangleList,
            ..Default::default()
        },
        depth_stencil: Some(depth_state(false, true)),
        multisample: gpu::MultisampleState {
            count: 4,
            ..Default::default()
        },
        fragment: Some(gpu::FragmentState {
            module: shader,
            entry_point: Some("fs_sprite"),
            targets: &targets,
            compilation_options: gpu::PipelineCompilationOptions::default(),
        }),
        multiview_mask: None,
        cache: None,
    })
}

fn particle_pipeline(
    d: &gpu::Device,
    layout: &gpu::PipelineLayout,
    shader: &gpu::ShaderModule,
    color: Format,
    additive: bool,
) -> gpu::RenderPipeline {
    let attrs = gpu::vertex_attr_array![0=>Float32x4,1=>Float32x4];
    let buffers = [Some(gpu::VertexBufferLayout {
        array_stride: size_of::<crate::particles::ParticleInstance>() as u64,
        step_mode: gpu::VertexStepMode::Instance,
        attributes: &attrs,
    })];
    let blend = if additive {
        PARTICLE_ADDITIVE_BLEND
    } else {
        gpu::BlendState::ALPHA_BLENDING
    };
    let targets = [Some(gpu::ColorTargetState {
        format: color,
        blend: Some(blend),
        write_mask: gpu::ColorWrites::ALL,
    })];
    d.create_render_pipeline(&gpu::RenderPipelineDescriptor {
        label: Some(if additive {
            "vs_particle_additive"
        } else {
            "vs_particle_alpha"
        }),
        layout: Some(layout),
        vertex: gpu::VertexState {
            module: shader,
            entry_point: Some("vs_particle"),
            buffers: &buffers,
            compilation_options: gpu::PipelineCompilationOptions::default(),
        },
        primitive: gpu::PrimitiveState {
            cull_mode: None,
            topology: gpu::PrimitiveTopology::TriangleList,
            ..Default::default()
        },
        depth_stencil: Some(depth_state(false, true)),
        multisample: gpu::MultisampleState {
            count: 4,
            ..Default::default()
        },
        fragment: Some(gpu::FragmentState {
            module: shader,
            entry_point: Some("fs_particle"),
            targets: &targets,
            compilation_options: gpu::PipelineCompilationOptions::default(),
        }),
        multiview_mask: None,
        cache: None,
    })
}

fn pipeline(
    d: &gpu::Device,
    layout: &gpu::PipelineLayout,
    shader: &gpu::ShaderModule,
    kind: Kind,
    color: Format,
    skinned: bool,
) -> gpu::RenderPipeline {
    let shadow_opaque = kind == ShadowOpaque;
    let shadow = matches!(kind, Shadow | ShadowOpaque);
    let blend = matches!(kind, Blend | Translucent | ProjectBlend);
    let projected = kind.projected();
    let opaque = kind.textured();
    let post = matches!(kind, Post | Ldr | BloomExtract | BloomDown | BloomUp);
    let vertex = gpu::vertex_attr_array![0=>Float32x3,1=>Float32x3,2=>Float32x2,3=>Float32x4];
    let pos_only = [vertex[0]];
    let textured = [vertex[0], vertex[2]];
    let colored = [vertex[0], vertex[2], vertex[3]];
    let transforms = gpu::vertex_attr_array![4=>Float32x4,5=>Float32x4,6=>Float32x4,7=>Float32x4,8=>Float32x4,9=>Float32x4,10=>Float32x4];
    let packed = gpu::vertex_attr_array![0=>Float32x3,2=>Float32x2,11=>Uint8x4,12=>Unorm16x4];
    let no_normal = opaque || shadow || matches!(kind, Color | Translucent);
    let buffers = [
        gpu::VertexBufferLayout {
            array_stride: size_of::<Vertex>() as u64,
            step_mode: gpu::VertexStepMode::Vertex,
            attributes: if shadow_opaque {
                &pos_only
            } else if opaque {
                &textured
            } else if no_normal {
                &colored
            } else {
                &vertex
            },
        },
        gpu::VertexBufferLayout {
            array_stride: size_of::<Pose>() as u64,
            step_mode: gpu::VertexStepMode::Instance,
            attributes: if no_normal {
                &transforms[..4]
            } else {
                &transforms
            },
        },
        gpu::VertexBufferLayout {
            array_stride: size_of::<skin::PackedVertex>() as u64,
            step_mode: gpu::VertexStepMode::Vertex,
            attributes: if projected { &packed } else { &packed[2..] },
        },
    ]
    .map(Some);
    let targets = [Some(gpu::ColorTargetState {
        format: color,
        blend: blend.then_some(gpu::BlendState::ALPHA_BLENDING),
        write_mask: gpu::ColorWrites::ALL,
    })];
    d.create_render_pipeline(&gpu::RenderPipelineDescriptor {
        label: Some(kind.vertex(skinned)),
        layout: Some(layout),
        vertex: gpu::VertexState {
            module: shader,
            entry_point: Some(kind.vertex(skinned)),
            buffers: if post {
                &[]
            } else if projected {
                &buffers[2..]
            } else if skinned {
                &buffers
            } else {
                &buffers[..2]
            },
            compilation_options: gpu::PipelineCompilationOptions::default(),
        },
        primitive: gpu::PrimitiveState {
            cull_mode: matches!(
                kind,
                OpaqueFront | ProjectFront | ProjectMask | ProjectBlend
            )
            .then_some(gpu::Face::Back),
            topology: if kind == Wire {
                gpu::PrimitiveTopology::LineList
            } else {
                gpu::PrimitiveTopology::TriangleList
            },
            ..Default::default()
        },
        depth_stencil: (!post).then(|| depth_state(shadow, blend)),
        multisample: gpu::MultisampleState {
            count: if shadow || post { 1 } else { 4 },
            ..Default::default()
        },
        fragment: kind.fragment().map(|entry| gpu::FragmentState {
            module: shader,
            entry_point: Some(entry),
            targets: if shadow { &[] } else { &targets },
            compilation_options: gpu::PipelineCompilationOptions::default(),
        }),
        multiview_mask: None,
        cache: None,
    })
}
