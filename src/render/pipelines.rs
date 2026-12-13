//! Select render state per batch. Only shader variants used by the scene
//! incur pipeline compilation. All variants share the same source modules.
use super::{Camera, DEPTH, Format, Material, Pose, Vertex, gpu, resources, skin};
use std::sync::OnceLock;

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Kind {
    Shadow,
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
    Post,
    Ldr,
}
use Kind::{
    Blend, Color, Ldr, OpaqueBoth, OpaqueFront, Post, ProjectBlend, ProjectBoth, ProjectFront,
    ProjectMask, Shadow, Solid, Translucent, Wire,
};

impl Kind {
    pub fn choose(
        m: &Material,
        camera: Camera,
        shadow: bool,
        mesh: &resources::Mesh,
        front: bool,
        shared_root: bool,
    ) -> Self {
        if shadow {
            return Shadow;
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
            (Post | Ldr, _) => "vs_post",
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
    fn fragment(self) -> &'static str {
        match self {
            Post => "fs_post",
            Ldr => "fs_ldr",
            Shadow => "fs_shadow",
            Wire => "fs_wire",
            ProjectMask | ProjectBlend => "fs_cutout",
            ProjectFront | ProjectBoth | OpaqueFront | OpaqueBoth => "fs_opaque",
            Color | Translucent => "fs_color",
            Solid | Blend => "fs_main",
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

pub(super) struct Pipelines {
    main: gpu::PipelineLayout,
    shadow: gpu::PipelineLayout,
    projected: gpu::PipelineLayout,
    shader: gpu::ShaderModule,
    color: Format,
    skinned: bool,
    cache: [OnceLock<gpu::RenderPipeline>; Kind::Post as usize],
}
impl Pipelines {
    pub fn new(
        d: &gpu::Device,
        globals: &gpu::BindGroupLayout,
        mat: &resources::MaterialLayout,
        shadow: &gpu::BindGroupLayout,
        shader: &gpu::ShaderModule,
        color: Format,
        skinned: bool,
    ) -> Self {
        Self {
            main: layout(d, &[Some(globals), Some(&mat.full), Some(shadow)]),
            shadow: layout(d, &[Some(globals), Some(&mat.full)]),
            projected: layout(d, &[Some(globals), Some(&mat.base), Some(shadow)]),
            shader: shader.clone(),
            color,
            skinned,
            cache: std::array::from_fn(|_| OnceLock::new()),
        }
    }
    pub fn get(&self, d: &gpu::Device, kind: Kind) -> &gpu::RenderPipeline {
        self.cache[kind as usize].get_or_init(|| {
            let group = if kind == Shadow {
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
pub(super) fn post(
    d: &gpu::Device,
    globals: &gpu::BindGroupLayout,
    image: &gpu::BindGroupLayout,
    format: Format,
    color: Format,
) -> gpu::RenderPipeline {
    let shader = d.create_shader_module(gpu::include_wgsl!("post.wgsl"));
    let kind = if color == Format::Rgba8Unorm {
        Ldr
    } else {
        Post
    };
    pipeline(
        d,
        &layout(d, &[Some(globals), Some(image)]),
        &shader,
        kind,
        format,
        false,
    )
}

fn pipeline(
    d: &gpu::Device,
    layout: &gpu::PipelineLayout,
    shader: &gpu::ShaderModule,
    kind: Kind,
    color: Format,
    skinned: bool,
) -> gpu::RenderPipeline {
    let shadow = kind == Shadow;
    let wire = kind == Wire;
    let blend = matches!(kind, Blend | Translucent | ProjectBlend);
    let projected = kind.projected();
    let opaque = kind.textured();
    let post = matches!(kind, Post | Ldr);
    let vertex = gpu::vertex_attr_array![0=>Float32x3,1=>Float32x3,2=>Float32x2,3=>Float32x4];
    let textured = [vertex[0], vertex[2]];
    let transforms = gpu::vertex_attr_array![4=>Float32x4,5=>Float32x4,6=>Float32x4,7=>Float32x4,8=>Float32x4,9=>Float32x4,10=>Float32x4];
    let packed = gpu::vertex_attr_array![0=>Float32x3,2=>Float32x2,11=>Uint8x4,12=>Float32x4];
    let buffers = [
        gpu::VertexBufferLayout {
            array_stride: size_of::<Vertex>() as u64,
            step_mode: gpu::VertexStepMode::Vertex,
            attributes: if opaque { &textured } else { &vertex },
        },
        gpu::VertexBufferLayout {
            array_stride: size_of::<Pose>() as u64,
            step_mode: gpu::VertexStepMode::Instance,
            attributes: if opaque {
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
    ];
    let buffers = buffers.map(Some);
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
            entry_point: Some(kind.fragment()),
            targets: if shadow { &[] } else { &targets },
            compilation_options: gpu::PipelineCompilationOptions::default(),
        }),
        multiview_mask: None,
        cache: None,
    })
}
