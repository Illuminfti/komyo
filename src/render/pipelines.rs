//! Select render state per batch. Only shader variants used by the scene
//! incur pipeline compilation. All variants share the same source modules.
use super::{Camera, DEPTH, Format, Material, Pose, Vertex, gpu, resources, skin};
use crate::{
    BlendFactor, BlendMode, BlendOp, CullMode, DepthFunc, MAX_CUSTOM_VERTEX_ATTRS, RawShaderDesc,
    TextureBindingSource, UniformValue,
};
use bytemuck::{Pod, Zeroable};
use std::collections::{BTreeMap, HashMap};
use std::sync::OnceLock;

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Kind {
    Shadow,
    ShadowOpaque,
    Wire,
    Solid,
    Blend,
    Wboit,
    Color,
    Translucent,
    OpaqueFront,
    OpaqueBoth,
    ProjectFront,
    ProjectBoth,
    ProjectMask,
    ProjectBlend,
    MorphSolid,
    MorphBlend,
    MorphWboit,
    MorphShadow,
    MorphShadowOpaque,
    MegaSolid,
    MegaShadow,
    MegaShadowOpaque,
    ParticleAlpha,
    ParticleAdditive,
    Line,
    Sprite,
    Post,
    Ldr,
    BloomExtract,
    BloomDown,
    BloomUp,
    WboitCompose,
}
use Kind::{
    Blend, BloomDown, BloomExtract, BloomUp, Color, Ldr, Line, MegaShadow, MegaShadowOpaque,
    MegaSolid, MorphBlend, MorphShadow, MorphShadowOpaque, MorphSolid, MorphWboit, OpaqueBoth,
    OpaqueFront, ParticleAdditive, ParticleAlpha, Post, ProjectBlend, ProjectBoth, ProjectFront,
    ProjectMask, Shadow, ShadowOpaque, Solid, Sprite, Translucent, Wboit, WboitCompose, Wire,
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
            && (has_fog
                || m.transmission > 0.01
                || m.stylized_mode != 0
                || m.custom_shader.is_some()
                || m.has_custom_pipeline_state()
                || m.mtoon.is_some())
        {
            return if m.is_blended() { Blend } else { Solid };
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
        let blended = m.is_blended();
        if camera.light == 3 || !m.unlit || m.has_custom_pipeline_state() || m.mtoon.is_some() {
            return if blended { Blend } else { Solid };
        }
        let double_sided = m.effective_cull_mode() == CullMode::None;
        let plain = mesh.white && m.emissive.iter().all(|&x| x == 0.);
        // Only single-sided, non-mirrored draws can rely on CCW raster culling.
        if plain && shared_root && front && !double_sided {
            return if blended {
                ProjectBlend
            } else if m.alpha_cutoff == 0. {
                ProjectFront
            } else {
                ProjectMask
            };
        }
        if plain && !blended && m.alpha_cutoff == 0. {
            if double_sided {
                return if shared_root { ProjectBoth } else { OpaqueBoth };
            }
            if front {
                return OpaqueFront;
            }
        }
        if blended { Translucent } else { Color }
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
    fn is_morph(self) -> bool {
        matches!(
            self,
            MorphSolid | MorphBlend | MorphWboit | MorphShadow | MorphShadowOpaque
        )
    }
    fn is_mega(self) -> bool {
        matches!(self, MegaSolid | MegaShadow | MegaShadowOpaque)
    }
    fn is_wboit(self) -> bool {
        matches!(self, Wboit | MorphWboit)
    }
    fn vertex(self, skinned: bool) -> &'static str {
        match (self, skinned) {
            (Post | Ldr | BloomExtract | BloomDown | BloomUp | WboitCompose, _) => "vs_post",
            (ParticleAlpha | ParticleAdditive, _) => "vs_particle",
            (Line, _) => "vs_line",
            (Sprite, _) => "vs_sprite",
            (MorphSolid | MorphBlend | MorphWboit, true) => "vs_skin_morph",
            (MorphSolid | MorphBlend | MorphWboit, false) => "vs_morph",
            (MorphShadow, true) => "vs_skin_morph_shadow",
            (MorphShadow, false) => "vs_morph_shadow",
            (MorphShadowOpaque, true) => "vs_skin_morph_shadow_opaque",
            (MorphShadowOpaque, false) => "vs_morph_shadow_opaque",
            (MegaSolid, _) => "vs_mega",
            (MegaShadow, _) => "vs_mega_shadow",
            (MegaShadowOpaque, _) => "vs_mega_shadow_opaque",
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
            ShadowOpaque | MorphShadowOpaque | MegaShadowOpaque => None,
            ParticleAlpha | ParticleAdditive => Some("fs_particle"),
            Line => Some("fs_line"),
            Sprite => Some("fs_sprite"),
            Post => Some("fs_post"),
            Ldr => Some("fs_ldr"),
            BloomExtract => Some("fs_bloom_extract"),
            BloomDown => Some("fs_bloom_down"),
            BloomUp => Some("fs_bloom_up"),
            WboitCompose => Some("fs_wboit_compose"),
            Shadow | MorphShadow | MegaShadow => Some("fs_shadow"),
            Wire => Some("fs_wire"),
            ProjectMask | ProjectBlend => Some("fs_cutout"),
            ProjectFront | ProjectBoth | OpaqueFront | OpaqueBoth => Some("fs_opaque"),
            Color | Translucent => Some("fs_color"),
            Wboit | MorphWboit => Some("fs_wboit"),
            Solid | Blend | MorphSolid | MorphBlend | MegaSolid => Some("fs_main"),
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

/// Compact hashable pipeline state key used ONLY when `material.has_custom_pipeline_state()`
/// is true (default materials stay on the zero-overhead `OnceLock` array).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(super) struct PipelineStateKey {
    pub kind: u8,
    /// `0` = None, `1` = Back, `2` = Front (after handedness flip when `!front`).
    pub cull: u8,
    pub blend_mode: BlendMode,
    pub depth_write: bool,
    pub depth_test: bool,
    pub depth_func: DepthFunc,
    pub color_write: bool,
    pub bias_constant: i32,
    pub bias_slope_bits: u32,
}

impl PipelineStateKey {
    #[allow(clippy::cast_possible_truncation)]
    pub fn from_material(kind: Kind, m: &Material, front: bool, uniform_handedness: bool) -> Self {
        let cull = match m.effective_cull_mode() {
            CullMode::None => 0,
            CullMode::Back => {
                if front {
                    1
                } else if uniform_handedness {
                    2
                } else {
                    0
                }
            }
            CullMode::Front => {
                if front {
                    2
                } else {
                    u8::from(uniform_handedness)
                }
            }
        };
        let (bias_constant, bias_slope_bits) = match m.polygon_offset {
            Some([factor, units]) => {
                let constant = units.clamp(-1_000_000.0, 1_000_000.0) as i32;
                let slope_bits = if factor == 0.0 {
                    0.0_f32.to_bits()
                } else {
                    factor.to_bits()
                };
                (constant, slope_bits)
            }
            None => (0, 0),
        };
        Self {
            kind: kind as u8,
            cull,
            blend_mode: m.effective_blend_mode(),
            depth_write: m.effective_depth_write(),
            depth_test: m.depth_test,
            depth_func: m.depth_func,
            color_write: m.color_write,
            bias_constant,
            bias_slope_bits,
        }
    }

    #[must_use]
    pub const fn gpu_color_writes(self) -> gpu::ColorWrites {
        if self.color_write {
            gpu::ColorWrites::ALL
        } else {
            gpu::ColorWrites::empty()
        }
    }

    #[must_use]
    pub fn gpu_cull_mode(self) -> Option<gpu::Face> {
        match self.cull {
            1 => Some(gpu::Face::Back),
            2 => Some(gpu::Face::Front),
            _ => None,
        }
    }

    #[must_use]
    pub fn gpu_blend_state(self) -> Option<gpu::BlendState> {
        map_blend_mode(self.blend_mode)
    }

    #[must_use]
    pub fn gpu_depth_state(self) -> gpu::DepthStencilState {
        gpu::DepthStencilState {
            format: DEPTH,
            depth_write_enabled: Some(self.depth_write),
            depth_compare: Some(if self.depth_test {
                map_depth_func(self.depth_func)
            } else {
                gpu::CompareFunction::Always
            }),
            stencil: gpu::StencilState::default(),
            bias: gpu::DepthBiasState {
                constant: self.bias_constant,
                slope_scale: f32::from_bits(self.bias_slope_bits),
                clamp: 0.0,
            },
        }
    }
}

fn map_blend_factor(f: BlendFactor) -> gpu::BlendFactor {
    match f {
        BlendFactor::Zero => gpu::BlendFactor::Zero,
        BlendFactor::One => gpu::BlendFactor::One,
        BlendFactor::SrcColor => gpu::BlendFactor::Src,
        BlendFactor::OneMinusSrcColor => gpu::BlendFactor::OneMinusSrc,
        BlendFactor::SrcAlpha => gpu::BlendFactor::SrcAlpha,
        BlendFactor::OneMinusSrcAlpha => gpu::BlendFactor::OneMinusSrcAlpha,
        BlendFactor::DstAlpha => gpu::BlendFactor::DstAlpha,
        BlendFactor::OneMinusDstAlpha => gpu::BlendFactor::OneMinusDstAlpha,
        BlendFactor::DstColor => gpu::BlendFactor::Dst,
        BlendFactor::OneMinusDstColor => gpu::BlendFactor::OneMinusDst,
    }
}

fn map_blend_op(op: BlendOp) -> gpu::BlendOperation {
    match op {
        BlendOp::Add => gpu::BlendOperation::Add,
        BlendOp::Subtract => gpu::BlendOperation::Subtract,
        BlendOp::ReverseSubtract => gpu::BlendOperation::ReverseSubtract,
        BlendOp::Min => gpu::BlendOperation::Min,
        BlendOp::Max => gpu::BlendOperation::Max,
    }
}

fn map_blend_component(src: BlendFactor, dst: BlendFactor, op: BlendOp) -> gpu::BlendComponent {
    let operation = map_blend_op(op);
    if matches!(
        operation,
        gpu::BlendOperation::Min | gpu::BlendOperation::Max
    ) {
        return gpu::BlendComponent {
            src_factor: gpu::BlendFactor::One,
            dst_factor: gpu::BlendFactor::One,
            operation,
        };
    }
    gpu::BlendComponent {
        src_factor: map_blend_factor(src),
        dst_factor: map_blend_factor(dst),
        operation,
    }
}

pub(super) fn map_blend_mode(mode: BlendMode) -> Option<gpu::BlendState> {
    match mode {
        BlendMode::Opaque => None,
        BlendMode::Alpha => Some(gpu::BlendState::ALPHA_BLENDING),
        BlendMode::Additive => Some(gpu::BlendState {
            color: gpu::BlendComponent {
                src_factor: gpu::BlendFactor::SrcAlpha,
                dst_factor: gpu::BlendFactor::One,
                operation: gpu::BlendOperation::Add,
            },
            alpha: gpu::BlendComponent {
                src_factor: gpu::BlendFactor::One,
                dst_factor: gpu::BlendFactor::One,
                operation: gpu::BlendOperation::Add,
            },
        }),
        BlendMode::Multiply => Some(gpu::BlendState {
            color: gpu::BlendComponent {
                src_factor: gpu::BlendFactor::Zero,
                dst_factor: gpu::BlendFactor::Src,
                operation: gpu::BlendOperation::Add,
            },
            alpha: gpu::BlendComponent {
                src_factor: gpu::BlendFactor::Zero,
                dst_factor: gpu::BlendFactor::SrcAlpha,
                operation: gpu::BlendOperation::Add,
            },
        }),
        BlendMode::PremultipliedAlpha => Some(gpu::BlendState::PREMULTIPLIED_ALPHA_BLENDING),
        BlendMode::Custom(c) => Some(gpu::BlendState {
            color: map_blend_component(c.src_rgb, c.dst_rgb, c.op_rgb),
            alpha: map_blend_component(c.src_alpha, c.dst_alpha, c.op_alpha),
        }),
    }
}

pub(super) fn map_depth_func(func: DepthFunc) -> gpu::CompareFunction {
    match func {
        DepthFunc::Less => gpu::CompareFunction::Less,
        DepthFunc::LessEqual => gpu::CompareFunction::LessEqual,
        DepthFunc::Greater => gpu::CompareFunction::Greater,
        DepthFunc::GreaterEqual => gpu::CompareFunction::GreaterEqual,
        DepthFunc::Equal => gpu::CompareFunction::Equal,
        DepthFunc::NotEqual => gpu::CompareFunction::NotEqual,
        DepthFunc::Always => gpu::CompareFunction::Always,
        DepthFunc::Never => gpu::CompareFunction::Never,
    }
}

pub(super) const RAW_UNIFORM_FLOATS: usize = 256;

/// Deterministically pack named raw shader uniforms in sorted key order into a
/// 256-float (`array<vec4f, 64>`) uniform buffer with WGSL `std140` alignment.
#[must_use]
#[allow(clippy::too_many_lines)]
pub(super) fn pack_raw_uniforms(
    uniforms: &BTreeMap<String, UniformValue>,
) -> [f32; RAW_UNIFORM_FLOATS] {
    let mut out = [0.0_f32; RAW_UNIFORM_FLOATS];
    let mut cursor = 0usize;
    for val in uniforms.values() {
        match val {
            UniformValue::Float(v) => {
                if cursor < RAW_UNIFORM_FLOATS {
                    out[cursor] = *v;
                    cursor += 1;
                }
            }
            UniformValue::Int(v) => {
                if cursor < RAW_UNIFORM_FLOATS {
                    #[allow(clippy::cast_precision_loss)]
                    {
                        out[cursor] = *v as f32;
                    }
                    cursor += 1;
                }
            }
            UniformValue::Vec2(v) => {
                cursor = (cursor + 1) & !1;
                if cursor + 2 <= RAW_UNIFORM_FLOATS {
                    out[cursor..cursor + 2].copy_from_slice(v);
                    cursor += 2;
                }
            }
            UniformValue::Vec3(v) => {
                cursor = (cursor + 3) & !3;
                if cursor + 3 <= RAW_UNIFORM_FLOATS {
                    out[cursor..cursor + 3].copy_from_slice(v);
                    cursor += 3;
                }
            }
            UniformValue::Vec4(v) => {
                cursor = (cursor + 3) & !3;
                if cursor + 4 <= RAW_UNIFORM_FLOATS {
                    out[cursor..cursor + 4].copy_from_slice(v);
                    cursor += 4;
                }
            }
            UniformValue::Mat3(m) => {
                cursor = (cursor + 3) & !3;
                if cursor + 12 <= RAW_UNIFORM_FLOATS {
                    for (col_idx, col) in m.iter().enumerate() {
                        let base = cursor + col_idx * 4;
                        out[base..base + 3].copy_from_slice(col);
                    }
                    cursor += 12;
                }
            }
            UniformValue::Mat4(m) => {
                cursor = (cursor + 3) & !3;
                if cursor + 16 <= RAW_UNIFORM_FLOATS {
                    for (col_idx, col) in m.iter().enumerate() {
                        let base = cursor + col_idx * 4;
                        out[base..base + 4].copy_from_slice(col);
                    }
                    cursor += 16;
                }
            }
            UniformValue::FloatArray(vals) => {
                let take = vals.len().min(RAW_UNIFORM_FLOATS.saturating_sub(cursor));
                if take > 0 {
                    out[cursor..cursor + take].copy_from_slice(&vals[..take]);
                    cursor += take;
                }
            }
            UniformValue::Vec2Array(vals) => {
                cursor = (cursor + 1) & !1;
                for v in vals {
                    if cursor + 2 <= RAW_UNIFORM_FLOATS {
                        out[cursor..cursor + 2].copy_from_slice(v);
                        cursor += 2;
                    } else {
                        break;
                    }
                }
            }
            UniformValue::Vec3Array(vals) => {
                cursor = (cursor + 3) & !3;
                for v in vals {
                    if cursor + 4 <= RAW_UNIFORM_FLOATS {
                        out[cursor..cursor + 3].copy_from_slice(v);
                        cursor += 4;
                    } else {
                        break;
                    }
                }
            }
            UniformValue::Vec4Array(vals) => {
                cursor = (cursor + 3) & !3;
                for v in vals {
                    if cursor + 4 <= RAW_UNIFORM_FLOATS {
                        out[cursor..cursor + 4].copy_from_slice(v);
                        cursor += 4;
                    } else {
                        break;
                    }
                }
            }
            UniformValue::Mat4Array(vals) => {
                cursor = (cursor + 3) & !3;
                for m in vals {
                    if cursor + 16 <= RAW_UNIFORM_FLOATS {
                        for (col_idx, col) in m.iter().enumerate() {
                            let base = cursor + col_idx * 4;
                            out[base..base + 4].copy_from_slice(col);
                        }
                        cursor += 16;
                    } else {
                        break;
                    }
                }
            }
        }
    }
    out
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(super) struct RawPipelineKey {
    pub skinned: bool,
    pub custom_attrs: u8,
    pub custom_attr_instanced: u8,
    pub state: PipelineStateKey,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(super) struct BlitPipelineKey {
    pub format: Format,
    pub blend_mode: BlendMode,
    pub color_write: bool,
}

const RAW_BLIT_VS_WGSL: &str = r"struct _KomyoBlitOut {
    @builtin(position) clip: vec4f,
    @location(0) uv: vec2f,
}
@vertex fn vs_blit_quad(@builtin(vertex_index) i: u32) -> _KomyoBlitOut {
    let p = vec2f(f32((i << 1u) & 2u), f32(i & 2u));
    return _KomyoBlitOut(vec4f(p * 2.0 - 1.0, 0.0, 1.0), vec2f(p.x, 1.0 - p.y));
}
";

fn prepend_blit_vs(wgsl: &str) -> String {
    let mut insert_at = 0usize;
    let mut offset = 0usize;
    for line in wgsl.split_inclusive('\n') {
        let trimmed = line.trim();
        if trimmed.is_empty()
            || trimmed.starts_with("//")
            || trimmed.starts_with("enable ")
            || trimmed.starts_with("diagnostic(")
            || trimmed.starts_with("requires ")
        {
            offset += line.len();
            if trimmed.starts_with("enable ")
                || trimmed.starts_with("diagnostic(")
                || trimmed.starts_with("requires ")
            {
                insert_at = offset;
            }
        } else {
            break;
        }
    }
    let mut out = String::with_capacity(wgsl.len() + RAW_BLIT_VS_WGSL.len() + 2);
    out.push_str(&wgsl[..insert_at]);
    out.push_str(RAW_BLIT_VS_WGSL);
    out.push_str(&wgsl[insert_at..]);
    out
}

pub(super) struct RawShaderPipeline {
    shader: gpu::ShaderModule,
    wgsl_source: String,
    blit_shader: OnceLock<gpu::ShaderModule>,
    vs_entry: Option<String>,
    vs_skin_entry: Option<String>,
    fs_entry: Option<String>,
    blit_vs_entry: &'static str,
    blit_fs_entry: Option<String>,
    pub uniform_buf: gpu::Buffer,
    pub bind_group: Option<gpu::BindGroup>,
    pub bind_group_dirty: bool,
    pub pipelines: HashMap<RawPipelineKey, gpu::RenderPipeline>,
    pub blit_pipelines: HashMap<BlitPipelineKey, gpu::RenderPipeline>,
}

impl RawShaderPipeline {
    pub fn new(
        d: &gpu::Device,
        q: &gpu::Queue,
        wgsl: &str,
        uniforms: &[f32; RAW_UNIFORM_FLOATS],
    ) -> Self {
        let shader = d.create_shader_module(gpu::ShaderModuleDescriptor {
            label: Some("raw_wgsl_shader"),
            source: gpu::ShaderSource::Wgsl(wgsl.into()),
        });
        let has_vs_post = wgsl.contains("fn vs_post");
        let has_vs_main = wgsl.contains("fn vs_main");
        let has_vs_main_fullscreen = has_vs_main && wgsl.contains("@builtin(vertex_index)");
        let vs_entry = (has_vs_main && !has_vs_main_fullscreen).then(|| "vs_main".to_string());
        let vs_skin_entry = if wgsl.contains("fn vs_skin") {
            Some("vs_skin".to_string())
        } else {
            vs_entry.clone()
        };
        let fs_entry = wgsl.contains("fn fs_main").then(|| "fs_main".to_string());
        let vertex_entry = if has_vs_post {
            "vs_post"
        } else if has_vs_main_fullscreen {
            "vs_main"
        } else {
            "vs_blit_quad"
        };
        let fragment_entry = if wgsl.contains("fn fs_post") {
            Some("fs_post".to_string())
        } else {
            fs_entry.clone()
        };
        let uniform_buf = resources::uniform(d, RAW_UNIFORM_FLOATS * size_of::<f32>());
        q.write_buffer(&uniform_buf, 0, bytemuck::cast_slice(uniforms));
        Self {
            shader,
            wgsl_source: wgsl.to_string(),
            blit_shader: OnceLock::new(),
            vs_entry,
            vs_skin_entry,
            fs_entry,
            blit_vs_entry: vertex_entry,
            blit_fs_entry: fragment_entry,
            uniform_buf,
            bind_group: None,
            bind_group_dirty: true,
            pipelines: HashMap::new(),
            blit_pipelines: HashMap::new(),
        }
    }

    #[must_use]
    pub fn has_mesh_vertex(&self) -> bool {
        self.vs_entry.is_some()
    }

    pub fn get_or_create_blit(
        &mut self,
        d: &gpu::Device,
        pipe_layout: &gpu::PipelineLayout,
        key: BlitPipelineKey,
    ) -> (&gpu::RenderPipeline, bool) {
        if self.blit_pipelines.contains_key(&key) {
            return (&self.blit_pipelines[&key], false);
        }
        let module = if self.blit_vs_entry == "vs_blit_quad" {
            self.blit_shader.get_or_init(|| {
                let combined = prepend_blit_vs(&self.wgsl_source);
                d.create_shader_module(gpu::ShaderModuleDescriptor {
                    label: Some("raw_wgsl_blit_shader"),
                    source: gpu::ShaderSource::Wgsl(combined.into()),
                })
            })
        } else {
            &self.shader
        };
        let blend = if key.format == Format::Rgba32Uint
            || (key.format == Format::Rg32Float
                && !d.features().contains(gpu::Features::FLOAT32_BLENDABLE))
        {
            None
        } else {
            map_blend_mode(key.blend_mode)
        };
        let targets = [Some(gpu::ColorTargetState {
            format: key.format,
            blend,
            write_mask: if key.color_write {
                gpu::ColorWrites::ALL
            } else {
                gpu::ColorWrites::empty()
            },
        })];
        let pipe = d.create_render_pipeline(&gpu::RenderPipelineDescriptor {
            label: Some("raw_wgsl_blit_pipeline"),
            layout: Some(pipe_layout),
            vertex: gpu::VertexState {
                module,
                entry_point: Some(self.blit_vs_entry),
                buffers: &[],
                compilation_options: gpu::PipelineCompilationOptions::default(),
            },
            primitive: gpu::PrimitiveState {
                cull_mode: None,
                topology: gpu::PrimitiveTopology::TriangleList,
                ..Default::default()
            },
            depth_stencil: None,
            multisample: gpu::MultisampleState {
                count: 1,
                ..Default::default()
            },
            fragment: Some(gpu::FragmentState {
                module,
                entry_point: self.blit_fs_entry.as_deref(),
                targets: &targets,
                compilation_options: gpu::PipelineCompilationOptions::default(),
            }),
            multiview_mask: None,
            cache: None,
        });
        self.blit_pipelines.insert(key, pipe);
        (&self.blit_pipelines[&key], true)
    }

    pub fn get_or_create(
        &mut self,
        d: &gpu::Device,
        pipe_layout: &gpu::PipelineLayout,
        color: Format,
        key: RawPipelineKey,
    ) -> (&gpu::RenderPipeline, bool) {
        if self.pipelines.contains_key(&key) {
            return (&self.pipelines[&key], false);
        }
        let vertex = gpu::vertex_attr_array![0=>Float32x3,1=>Float32x3,2=>Float32x2,3=>Float32x4];
        let transforms = gpu::vertex_attr_array![4=>Float32x4,5=>Float32x4,6=>Float32x4,7=>Float32x4,8=>Float32x4,9=>Float32x4,10=>Float32x4];
        let skin_attrs = gpu::vertex_attr_array![11=>Uint8x4,12=>Unorm16x4];
        let custom0 = gpu::vertex_attr_array![13=>Float32x4];
        let custom1 = gpu::vertex_attr_array![14=>Float32x4];
        let custom2 = gpu::vertex_attr_array![15=>Float32x4];
        let custom3 = gpu::vertex_attr_array![11=>Float32x4];
        let custom_attr_arrays = [&custom0[..], &custom1[..], &custom2[..], &custom3[..]];

        let mut buffers: Vec<Option<gpu::VertexBufferLayout<'_>>> = Vec::with_capacity(7);
        buffers.push(Some(gpu::VertexBufferLayout {
            array_stride: size_of::<Vertex>() as u64,
            step_mode: gpu::VertexStepMode::Vertex,
            attributes: &vertex,
        }));
        buffers.push(Some(gpu::VertexBufferLayout {
            array_stride: size_of::<Pose>() as u64,
            step_mode: gpu::VertexStepMode::Instance,
            attributes: &transforms,
        }));
        if key.skinned {
            buffers.push(Some(gpu::VertexBufferLayout {
                array_stride: size_of::<skin::PackedVertex>() as u64,
                step_mode: gpu::VertexStepMode::Vertex,
                attributes: &skin_attrs,
            }));
        }
        let max_slots = if key.skinned {
            3
        } else {
            MAX_CUSTOM_VERTEX_ATTRS
        };
        let attr_count = usize::from(key.custom_attrs).min(max_slots);
        for (slot_idx, attrs) in custom_attr_arrays.iter().take(attr_count).enumerate() {
            let step_mode = if (key.custom_attr_instanced & (1u8 << slot_idx)) != 0 {
                gpu::VertexStepMode::Instance
            } else {
                gpu::VertexStepMode::Vertex
            };
            buffers.push(Some(gpu::VertexBufferLayout {
                array_stride: size_of::<[f32; 4]>() as u64,
                step_mode,
                attributes: attrs,
            }));
        }

        let targets = [Some(gpu::ColorTargetState {
            format: color,
            blend: key.state.gpu_blend_state(),
            write_mask: key.state.gpu_color_writes(),
        })];
        let vs_name = if key.skinned {
            self.vs_skin_entry.as_deref()
        } else {
            self.vs_entry.as_deref()
        };
        let pipe = d.create_render_pipeline(&gpu::RenderPipelineDescriptor {
            label: Some("raw_wgsl_pipeline"),
            layout: Some(pipe_layout),
            vertex: gpu::VertexState {
                module: &self.shader,
                entry_point: vs_name,
                buffers: &buffers,
                compilation_options: gpu::PipelineCompilationOptions::default(),
            },
            primitive: gpu::PrimitiveState {
                cull_mode: key.state.gpu_cull_mode(),
                topology: gpu::PrimitiveTopology::TriangleList,
                ..Default::default()
            },
            depth_stencil: Some(key.state.gpu_depth_state()),
            multisample: gpu::MultisampleState {
                count: 4,
                ..Default::default()
            },
            fragment: Some(gpu::FragmentState {
                module: &self.shader,
                entry_point: self.fs_entry.as_deref(),
                targets: &targets,
                compilation_options: gpu::PipelineCompilationOptions::default(),
            }),
            multiview_mask: None,
            cache: None,
        });
        self.pipelines.insert(key, pipe);
        (&self.pipelines[&key], true)
    }
}

pub(super) struct RawShaderEntry {
    pub hash: u64,
    pub desc: RawShaderDesc,
    pub uniforms: BTreeMap<String, UniformValue>,
    pub tex_2d_sources: Vec<TextureBindingSource>,
    pub tex_3d_source: Option<usize>,
    pub needs_scene_color: bool,
    pub needs_scene_depth: bool,
    pub has_dynamic_targets: bool,
    pub gpu: Option<RawShaderPipeline>,
}

impl RawShaderEntry {
    pub fn new(d: &gpu::Device, q: &gpu::Queue, desc: RawShaderDesc) -> Self {
        let hash = desc.source_hash();
        let uniforms = desc.uniforms.clone();
        let mut tex_2d_sources = Vec::with_capacity(8);
        let mut tex_3d_source = None;
        let mut needs_scene_color = false;
        let mut needs_scene_depth = false;
        let mut has_dynamic_targets = false;
        for &src in desc.textures.values() {
            match src {
                TextureBindingSource::Scene3D(idx) => {
                    if tex_3d_source.is_none() {
                        tex_3d_source = Some(idx);
                    }
                }
                other => {
                    if matches!(other, TextureBindingSource::SceneColor) {
                        needs_scene_color = true;
                        has_dynamic_targets = true;
                    } else if matches!(other, TextureBindingSource::SceneDepth) {
                        needs_scene_depth = true;
                        has_dynamic_targets = true;
                    } else if matches!(
                        other,
                        TextureBindingSource::RenderTargetColor(_)
                            | TextureBindingSource::RenderTargetAttachment { .. }
                            | TextureBindingSource::RenderTargetDepth(_)
                            | TextureBindingSource::EngineShadowMap
                            | TextureBindingSource::EngineEnvIbl
                            | TextureBindingSource::EnginePointShadow
                    ) {
                        has_dynamic_targets = true;
                    }
                    if tex_2d_sources.len() < 8 {
                        tex_2d_sources.push(other);
                    }
                }
            }
        }
        let packed = pack_raw_uniforms(&uniforms);
        let gpu = desc
            .wgsl
            .as_deref()
            .map(|src| RawShaderPipeline::new(d, q, src, &packed));
        Self {
            hash,
            desc,
            uniforms,
            tex_2d_sources,
            tex_3d_source,
            needs_scene_color,
            needs_scene_depth,
            has_dynamic_targets,
            gpu,
        }
    }

    pub fn update_uniforms(&mut self, q: &gpu::Queue, updates: BTreeMap<String, UniformValue>) {
        for (k, v) in updates {
            self.uniforms.insert(k, v);
        }
        if let Some(gpu) = &self.gpu {
            let packed = pack_raw_uniforms(&self.uniforms);
            q.write_buffer(&gpu.uniform_buf, 0, bytemuck::cast_slice(&packed));
        }
    }
}

const PARTICLE_ADDITIVE_BLEND: gpu::BlendState = gpu::BlendState {
    color: gpu::BlendComponent {
        src_factor: gpu::BlendFactor::SrcAlpha,
        dst_factor: gpu::BlendFactor::One,
        operation: gpu::BlendOperation::Add,
    },
    alpha: gpu::BlendComponent::OVER,
};

const WBOIT_ACCUM_BLEND: gpu::BlendState = gpu::BlendState {
    color: gpu::BlendComponent {
        src_factor: gpu::BlendFactor::One,
        dst_factor: gpu::BlendFactor::One,
        operation: gpu::BlendOperation::Add,
    },
    alpha: gpu::BlendComponent {
        src_factor: gpu::BlendFactor::One,
        dst_factor: gpu::BlendFactor::One,
        operation: gpu::BlendOperation::Add,
    },
};

const WBOIT_REVEAL_BLEND: gpu::BlendState = gpu::BlendState {
    color: gpu::BlendComponent {
        src_factor: gpu::BlendFactor::Zero,
        dst_factor: gpu::BlendFactor::OneMinusSrc,
        operation: gpu::BlendOperation::Add,
    },
    alpha: gpu::BlendComponent {
        src_factor: gpu::BlendFactor::Zero,
        dst_factor: gpu::BlendFactor::OneMinusSrc,
        operation: gpu::BlendOperation::Add,
    },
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

const COPY_BLIT_WGSL: &str = r"
@group(0) @binding(0) var src_tex: texture_2d<f32>;
@group(0) @binding(1) var src_sampler: sampler;

struct CopyOut {
    @builtin(position) clip: vec4f,
    @location(0) uv: vec2f,
}

@vertex fn vs_copy(@builtin(vertex_index) i: u32) -> CopyOut {
    let p = vec2f(f32((i << 1u) & 2u), f32(i & 2u));
    return CopyOut(vec4f(p * 2.0 - 1.0, 0.0, 1.0), vec2f(p.x, 1.0 - p.y));
}

@fragment fn fs_copy(v: CopyOut) -> @location(0) vec4f {
    return textureSampleLevel(src_tex, src_sampler, v.uv, 0.0);
}
";

const SPLAT_WGSL: &str = r"
struct SplatGpuInstance {
    pos_opacity: vec4f,
    cov_a: vec4f,
    cov_b: vec4f,
    color_pad: vec4f,
}
struct SplatUniform {
    view: mat4x4f,
    proj: mat4x4f,
    vp: mat4x4f,
    viewport: vec4f,
}
@group(0) @binding(0) var<uniform> u_splat: SplatUniform;
@group(0) @binding(1) var<storage, read> splats: array<SplatGpuInstance>;

struct SplatOut {
    @builtin(position) clip: vec4f,
    @location(0) local: vec2f,
    @location(1) color: vec4f,
}

@vertex fn vs_splat(
    @builtin(vertex_index) vid: u32,
    @builtin(instance_index) iid: u32,
) -> SplatOut {
    let inst = splats[iid];
    let world_pos = inst.pos_opacity.xyz;
    let opacity = inst.pos_opacity.w;
    let clip_center = u_splat.vp * vec4f(world_pos, 1.0);
    if clip_center.w <= 0.01 || opacity <= 0.004 {
        return SplatOut(vec4f(0.0, 0.0, 2.0, 1.0), vec2f(0.0), vec4f(0.0));
    }
    let ndc_center = clip_center.xyz / clip_center.w;
    if ndc_center.z < 0.0 || ndc_center.z > 1.0 {
        return SplatOut(vec4f(0.0, 0.0, 2.0, 1.0), vec2f(0.0), vec4f(0.0));
    }

    let cam_p = (u_splat.view * vec4f(world_pos, 1.0)).xyz;
    let tz = max(-cam_p.z, 0.05);
    let fx = max(u_splat.viewport.z, 1.0);
    let fy = max(u_splat.viewport.w, 1.0);
    let lim_x = u_splat.viewport.x / (2.0 * fx);
    let lim_y = u_splat.viewport.y / (2.0 * fy);
    let tx = clamp(cam_p.x / tz, -1.3 * lim_x, 1.3 * lim_x) * tz;
    let ty = clamp(cam_p.y / tz, -1.3 * lim_y, 1.3 * lim_y) * tz;

    let inv_z = 1.0 / tz;
    let inv_z2 = inv_z * inv_z;
    let j_mat = mat3x3f(
        vec3f(fx * inv_z, 0.0, 0.0),
        vec3f(0.0, fy * inv_z, 0.0),
        vec3f(fx * tx * inv_z2, fy * ty * inv_z2, 0.0),
    );
    let w_rot = mat3x3f(
        u_splat.view[0].xyz,
        u_splat.view[1].xyz,
        u_splat.view[2].xyz,
    );
    let t_mat = j_mat * w_rot;
    let vrk = mat3x3f(
        vec3f(inst.cov_a.x, inst.cov_a.y, inst.cov_a.z),
        vec3f(inst.cov_a.y, inst.cov_a.w, inst.cov_b.x),
        vec3f(inst.cov_a.z, inst.cov_b.x, inst.cov_b.y),
    );
    let cov = t_mat * vrk * transpose(t_mat);
    let a = cov[0][0] + 0.3;
    let b = cov[0][1];
    let c = cov[1][1] + 0.3;

    let mid = 0.5 * (a + c);
    let diff = 0.5 * (a - c);
    let disc = sqrt(max(0.01, diff * diff + b * b));
    let lambda1 = max(mid + disc, 0.1);
    let lambda2 = max(mid - disc, 0.1);
    let eig_raw = vec2f(b, lambda1 - a);
    let eig_len = length(eig_raw);
    let diag_vec = select(vec2f(1.0, 0.0), eig_raw / max(eig_len, 1e-6), eig_len > 1e-6);

    let r1 = min(3.0 * sqrt(lambda1), 1024.0);
    let r2 = min(3.0 * sqrt(lambda2), 1024.0);
    let maj_axis = diag_vec * r1;
    let min_axis = vec2f(-diag_vec.y, diag_vec.x) * r2;

    var corners = array<vec2f, 4>(
        vec2f(-1.0, -1.0),
        vec2f( 1.0, -1.0),
        vec2f(-1.0,  1.0),
        vec2f( 1.0,  1.0),
    );
    let quad_pos = corners[vid & 3u];
    let px_off = quad_pos.x * maj_axis + quad_pos.y * min_axis;
    let ndc_off = px_off * (2.0 / max(u_splat.viewport.xy, vec2f(1.0)));
    let clip = vec4f(ndc_center.xy + ndc_off, ndc_center.z, 1.0);
    return SplatOut(clip, quad_pos * 3.0, vec4f(max(inst.color_pad.rgb, vec3f(0.0)), opacity));
}

@fragment fn fs_splat(v: SplatOut) -> @location(0) vec4f {
    let r2 = dot(v.local, v.local);
    if r2 > 9.0 {
        discard;
    }
    let gauss = exp(-0.5 * r2);
    let alpha = min(0.99, gauss * v.color.a);
    if alpha < 0.004 {
        discard;
    }
    return vec4f(v.color.rgb, alpha);
}
";

const PROBE_PMREM_WGSL: &str = r"
@group(0) @binding(0) var cube_faces: texture_2d_array<f32>;
@group(0) @binding(1) var linear_sampler: sampler;

struct ProbeFull {
    @builtin(position) clip: vec4f,
    @location(0) uv: vec2f,
}

@vertex fn vs_probe(@builtin(vertex_index) i: u32) -> ProbeFull {
    let p = vec2f(f32((i << 1u) & 2u), f32(i & 2u));
    return ProbeFull(vec4f(p * 2.0 - 1.0, 0.0, 1.0), p * vec2f(1.0, -1.0) + vec2f(0.0, 1.0));
}

fn equirect_uv_to_dir(uv: vec2f) -> vec3f {
    let phi = (uv.x - 0.5) * 6.2831853;
    let theta = uv.y * 3.14159265;
    let st = sin(theta);
    return vec3f(st * cos(phi), cos(theta), st * sin(phi));
}

fn sample_cube_array(dir: vec3f) -> vec3f {
    let ax = abs(dir.x);
    let ay = abs(dir.y);
    let az = abs(dir.z);
    var cam_x = 0.0;
    var cam_y = 0.0;
    var cam_z = 1.0;
    var layer = 0;
    if ax >= ay && ax >= az {
        if dir.x >= 0.0 {
            cam_z = dir.x; cam_x = dir.z; cam_y = dir.y; layer = 0;
        } else {
            cam_z = -dir.x; cam_x = -dir.z; cam_y = dir.y; layer = 1;
        }
    } else if ay >= ax && ay >= az {
        if dir.y >= 0.0 {
            cam_z = dir.y; cam_x = dir.x; cam_y = dir.z; layer = 2;
        } else {
            cam_z = -dir.y; cam_x = dir.x; cam_y = -dir.z; layer = 3;
        }
    } else {
        if dir.z >= 0.0 {
            cam_z = dir.z; cam_x = -dir.x; cam_y = dir.y; layer = 4;
        } else {
            cam_z = -dir.z; cam_x = dir.x; cam_y = dir.y; layer = 5;
        }
    }
    let inv_z = 1.0 / max(cam_z, 1e-5);
    let u = clamp((cam_x * inv_z) * 0.5 + 0.5, 0.004, 0.996);
    let v = clamp(0.5 - (cam_y * inv_z) * 0.5, 0.004, 0.996);
    return max(textureSampleLevel(cube_faces, linear_sampler, vec2f(u, v), layer, 0.0).rgb, vec3f(0.0));
}

fn encode_rgbm(rgb_in: vec3f) -> vec4f {
    let c = clamp(max(rgb_in, vec3f(0.0)) / 16.0, vec3f(0.0), vec3f(1.0));
    let peak = max(c.r, max(c.g, c.b));
    if peak <= 1e-6 {
        return vec4f(0.0);
    }
    let m = clamp(ceil(peak * 255.0) / 255.0, 1.0 / 255.0, 1.0);
    return vec4f(c / m, m);
}

fn vdc_radical(bits_in: u32) -> f32 {
    var b = bits_in;
    b = (b << 16u) | (b >> 16u);
    b = ((b & 0x55555555u) << 1u) | ((b & 0xAAAAAAAAu) >> 1u);
    b = ((b & 0x33333333u) << 2u) | ((b & 0xCCCCCCCCu) >> 2u);
    b = ((b & 0x0F0F0F0Fu) << 4u) | ((b & 0xF0F0F0F0u) >> 4u);
    b = ((b & 0x00FF00FFu) << 8u) | ((b & 0xFF00FF00u) >> 8u);
    return f32(b) * 2.3283064e-10;
}

@fragment fn fs_cube_to_equirect(v: ProbeFull) -> @location(0) vec4f {
    let dir = equirect_uv_to_dir(v.uv);
    return encode_rgbm(sample_cube_array(dir));
}

@fragment fn fs_cube_to_pmrem(v: ProbeFull) -> @location(0) vec4f {
    let mip_count = 5.0;
    let scaled_v = v.uv.y * mip_count;
    let band = clamp(floor(scaled_v), 0.0, mip_count - 1.0);
    let local_v = fract(scaled_v);
    let n = equirect_uv_to_dir(vec2f(v.uv.x, local_v));
    if band < 0.5 {
        return encode_rgbm(sample_cube_array(n));
    }
    let lin_t = band / (mip_count - 1.0);
    let rough = max(lin_t * lin_t, 0.04);
    let a = rough * rough;
    let a2 = a * a;
    let up_ref = select(vec3f(0.0, 1.0, 0.0), vec3f(1.0, 0.0, 0.0), abs(n.y) > 0.92);
    let t_vec = normalize(cross(up_ref, n));
    let b_vec = cross(n, t_vec);
    var acc = vec3f(0.0);
    var w_sum = 0.0;
    let samples = 32u;
    for (var i = 0u; i < samples; i++) {
        let xi1 = f32(i) / f32(samples);
        let xi2 = vdc_radical(i);
        let phi = 6.2831853 * xi1;
        var l_dir = n;
        var w = 1.0;
        if band >= 3.5 {
            // Broad cosine-weighted hemisphere lobe for rough/diffuse band.
            let cos_t = sqrt(max(1.0 - xi2, 0.0));
            let sin_t = sqrt(max(xi2, 0.0));
            l_dir = normalize(t_vec * (cos(phi) * sin_t) + b_vec * (sin(phi) * sin_t) + n * cos_t);
            w = max(dot(n, l_dir), 0.0);
        } else {
            let cos_t = sqrt(max((1.0 - xi2) / max(1.0 + (a2 - 1.0) * xi2, 1e-6), 0.0));
            let sin_t = sqrt(max(1.0 - cos_t * cos_t, 0.0));
            let h = normalize(t_vec * (cos(phi) * sin_t) + b_vec * (sin(phi) * sin_t) + n * cos_t);
            l_dir = normalize(2.0 * dot(n, h) * h - n);
            w = max(dot(n, l_dir), 0.0);
        }
        if w > 1e-4 {
            acc += sample_cube_array(l_dir) * w;
            w_sum += w;
        }
    }
    return encode_rgbm(acc / max(w_sum, 1e-5));
}
";

const PARTICLE_COMPUTE_WGSL: &str = r"
struct ParticleGpu {
    pos_size: vec4f,
    color: vec4f,
}
struct ParticleSimParams {
    gravity_dt: vec4f,
    floor_bounce_count: vec4f,
}
@group(0) @binding(0) var<uniform> sim: ParticleSimParams;
@group(0) @binding(1) var<storage, read_write> instances: array<ParticleGpu>;
@group(0) @binding(2) var<storage, read_write> velocities: array<vec4f>;

@compute @workgroup_size(64)
fn cs_step_particles(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    let count = u32(sim.floor_bounce_count.z + 0.5);
    if idx >= count {
        return;
    }
    let dt = sim.gravity_dt.w;
    var p = instances[idx];
    var v = velocities[idx];
    let damp = select(1.0, clamp(1.0 - v.w * dt, 0.0, 1.0), v.w > 0.0);
    var vel = (v.xyz + sim.gravity_dt.xyz * dt) * damp;
    var pos = p.pos_size.xyz + vel * dt;
    let floor_y = sim.floor_bounce_count.x;
    let bounce = sim.floor_bounce_count.y;
    if pos.y < floor_y {
        pos.y = floor_y;
        vel.y = abs(vel.y) * bounce;
        vel.x *= 0.92;
        vel.z *= 0.92;
    }
    p.pos_size = vec4f(pos, p.pos_size.w);
    instances[idx] = p;
    velocities[idx] = vec4f(vel, v.w);
}
";

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub(super) struct SplatUniform {
    pub view: [[f32; 4]; 4],
    pub proj: [[f32; 4]; 4],
    pub vp: [[f32; 4]; 4],
    pub viewport: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub(super) struct ParticleSimParams {
    pub gravity_dt: [f32; 4],
    pub floor_bounce_count: [f32; 4],
}

pub(super) fn build_ksl_scene_wgsl(compiled: &crate::CompiledKslMaterial) -> String {
    let base = include_str!("scene.wgsl");
    let start_marker = "// __KSL_MATERIAL_HOOKS_START__";
    let end_marker = "// __KSL_MATERIAL_HOOKS_END__";
    let mut out = String::with_capacity(
        base.len() + compiled.wgsl_vertex_fn.len() + compiled.wgsl_fragment_fn.len() + 64,
    );
    if let (Some(s_idx), Some(e_idx)) = (base.find(start_marker), base.find(end_marker)) {
        let prefix = base[..s_idx].replace(
            "const KSL_ENABLED: bool = false;",
            "const KSL_ENABLED: bool = true;",
        );
        out.push_str(&prefix);
        out.push_str(&compiled.wgsl_vertex_fn);
        out.push('\n');
        out.push_str(&compiled.wgsl_fragment_fn);
        out.push('\n');
        out.push_str(&base[e_idx + end_marker.len()..]);
    } else {
        out.push_str(base);
    }
    out
}

pub(super) fn build_ksl_post_wgsl(compiled: &crate::CompiledKslPost) -> String {
    let base = include_str!("post.wgsl");
    let start_marker = "// __KSL_POST_HOOK_START__";
    let end_marker = "// __KSL_POST_HOOK_END__";
    let mut out = String::with_capacity(base.len() + compiled.wgsl_post_fn.len() + 64);
    if let (Some(s_idx), Some(e_idx)) = (base.find(start_marker), base.find(end_marker)) {
        let prefix = base[..s_idx].replace(
            "const KSL_POST_ENABLED: bool = false;",
            "const KSL_POST_ENABLED: bool = true;",
        );
        out.push_str(&prefix);
        out.push_str(&compiled.wgsl_post_fn);
        out.push('\n');
        out.push_str(&base[e_idx + end_marker.len()..]);
    } else {
        out.push_str(base);
    }
    out
}

pub(super) struct KslMaterialPipeline {
    pub hash: u64,
    pub has_vertex_offset: bool,
    shader: gpu::ShaderModule,
    solid: OnceLock<gpu::RenderPipeline>,
    blend: OnceLock<gpu::RenderPipeline>,
    wboit: OnceLock<gpu::RenderPipeline>,
    shadow: OnceLock<gpu::RenderPipeline>,
    custom_cache: HashMap<PipelineStateKey, gpu::RenderPipeline>,
}

impl KslMaterialPipeline {
    pub fn new(d: &gpu::Device, compiled: &crate::CompiledKslMaterial) -> Self {
        let wgsl = build_ksl_scene_wgsl(compiled);
        let shader = d.create_shader_module(gpu::ShaderModuleDescriptor {
            label: Some("ksl_material"),
            source: gpu::ShaderSource::Wgsl(wgsl.into()),
        });
        Self {
            hash: compiled.hash,
            has_vertex_offset: compiled.has_vertex_offset,
            shader,
            solid: OnceLock::new(),
            blend: OnceLock::new(),
            wboit: OnceLock::new(),
            shadow: OnceLock::new(),
            custom_cache: HashMap::new(),
        }
    }

    pub fn solid(&self, d: &gpu::Device, regular: &Pipelines) -> &gpu::RenderPipeline {
        self.solid
            .get_or_init(|| pipeline(d, &regular.main, &self.shader, Solid, regular.color, false))
    }

    pub fn blend(&self, d: &gpu::Device, regular: &Pipelines) -> &gpu::RenderPipeline {
        self.blend
            .get_or_init(|| pipeline(d, &regular.main, &self.shader, Blend, regular.color, false))
    }

    pub fn wboit(&self, d: &gpu::Device, regular: &Pipelines) -> &gpu::RenderPipeline {
        self.wboit
            .get_or_init(|| pipeline(d, &regular.main, &self.shader, Wboit, regular.color, false))
    }

    pub fn shadow(&self, d: &gpu::Device, regular: &Pipelines) -> &gpu::RenderPipeline {
        self.shadow
            .get_or_init(|| ksl_shadow_pipeline(d, &regular.main, &self.shader))
    }

    pub fn get_custom(
        &mut self,
        d: &gpu::Device,
        regular: &Pipelines,
        state: PipelineStateKey,
    ) -> (&gpu::RenderPipeline, bool) {
        if self.custom_cache.contains_key(&state) {
            return (&self.custom_cache[&state], false);
        }
        let kind = if state.blend_mode == BlendMode::Opaque {
            Solid
        } else {
            Blend
        };
        let pipe = pipeline_with_state(
            d,
            &regular.main,
            &self.shader,
            kind,
            regular.color,
            false,
            Some(state),
        );
        self.custom_cache.insert(state, pipe);
        (&self.custom_cache[&state], true)
    }

    pub fn is_solid_cached(&self) -> bool {
        self.solid.get().is_some()
    }

    pub fn is_blend_cached(&self) -> bool {
        self.blend.get().is_some()
    }

    pub fn is_shadow_cached(&self) -> bool {
        self.shadow.get().is_some()
    }
}

pub(super) struct KslPostPipeline {
    pub hash: u64,
    shader: gpu::ShaderModule,
    finish: gpu::RenderPipeline,
    rtt_finish: OnceLock<gpu::RenderPipeline>,
}

impl KslPostPipeline {
    pub fn new(d: &gpu::Device, post: &PostPipelines, compiled: &crate::CompiledKslPost) -> Self {
        let wgsl = build_ksl_post_wgsl(compiled);
        let shader = d.create_shader_module(gpu::ShaderModuleDescriptor {
            label: Some("ksl_post"),
            source: gpu::ShaderSource::Wgsl(wgsl.into()),
        });
        let kind = if post.color == Format::Rgba8Unorm {
            Ldr
        } else {
            Post
        };
        let finish = pipeline(d, &post.layout, &shader, kind, post.format, false);
        Self {
            hash: compiled.hash,
            shader,
            finish,
            rtt_finish: OnceLock::new(),
        }
    }

    pub fn finish(&self) -> &gpu::RenderPipeline {
        &self.finish
    }

    pub fn rtt_finish(&self, d: &gpu::Device, post: &PostPipelines) -> &gpu::RenderPipeline {
        self.rtt_finish.get_or_init(|| {
            let kind = if post.color == Format::Rgba8Unorm {
                Ldr
            } else {
                Post
            };
            pipeline(
                d,
                &post.layout,
                &self.shader,
                kind,
                Format::Rgba8UnormSrgb,
                false,
            )
        })
    }
}

pub(super) struct SplatPipeline {
    pub bind_layout: gpu::BindGroupLayout,
    pipeline: OnceLock<gpu::RenderPipeline>,
    color: Format,
}

impl SplatPipeline {
    pub fn new(d: &gpu::Device, color: Format) -> Self {
        let bind_layout = resources::layout(
            d,
            &[
                resources::uniform_entry_at(0, gpu::ShaderStages::VERTEX),
                resources::storage_ro_entry(1, gpu::ShaderStages::VERTEX),
            ],
        );
        Self {
            bind_layout,
            pipeline: OnceLock::new(),
            color,
        }
    }

    pub fn get(&self, d: &gpu::Device) -> &gpu::RenderPipeline {
        self.pipeline.get_or_init(|| {
            let shader = d.create_shader_module(gpu::ShaderModuleDescriptor {
                label: Some("splat_ewa"),
                source: gpu::ShaderSource::Wgsl(SPLAT_WGSL.into()),
            });
            let pipe_layout = layout(d, &[Some(&self.bind_layout)]);
            let targets = [Some(gpu::ColorTargetState {
                format: self.color,
                blend: Some(gpu::BlendState::ALPHA_BLENDING),
                write_mask: gpu::ColorWrites::ALL,
            })];
            d.create_render_pipeline(&gpu::RenderPipelineDescriptor {
                label: Some("splat_ewa"),
                layout: Some(&pipe_layout),
                vertex: gpu::VertexState {
                    module: &shader,
                    entry_point: Some("vs_splat"),
                    buffers: &[],
                    compilation_options: gpu::PipelineCompilationOptions::default(),
                },
                primitive: gpu::PrimitiveState {
                    topology: gpu::PrimitiveTopology::TriangleStrip,
                    cull_mode: None,
                    ..Default::default()
                },
                depth_stencil: Some(depth_state(false, true)),
                multisample: gpu::MultisampleState {
                    count: 4,
                    ..Default::default()
                },
                fragment: Some(gpu::FragmentState {
                    module: &shader,
                    entry_point: Some("fs_splat"),
                    targets: &targets,
                    compilation_options: gpu::PipelineCompilationOptions::default(),
                }),
                multiview_mask: None,
                cache: None,
            })
        })
    }
}

pub(super) struct ProbePipelines {
    pub bind_layout: gpu::BindGroupLayout,
    equirect: OnceLock<gpu::RenderPipeline>,
    pmrem: OnceLock<gpu::RenderPipeline>,
}

impl ProbePipelines {
    pub fn new(d: &gpu::Device) -> Self {
        let bind_layout = resources::layout(
            d,
            &[
                resources::texture_array_entry(0),
                resources::sampler_entry(1, false),
            ],
        );
        Self {
            bind_layout,
            equirect: OnceLock::new(),
            pmrem: OnceLock::new(),
        }
    }

    fn build(&self, d: &gpu::Device, entry: &'static str) -> gpu::RenderPipeline {
        let shader = d.create_shader_module(gpu::ShaderModuleDescriptor {
            label: Some(entry),
            source: gpu::ShaderSource::Wgsl(PROBE_PMREM_WGSL.into()),
        });
        let pipe_layout = layout(d, &[Some(&self.bind_layout)]);
        let targets = [Some(gpu::ColorTargetState {
            format: Format::Rgba8Unorm,
            blend: None,
            write_mask: gpu::ColorWrites::ALL,
        })];
        d.create_render_pipeline(&gpu::RenderPipelineDescriptor {
            label: Some(entry),
            layout: Some(&pipe_layout),
            vertex: gpu::VertexState {
                module: &shader,
                entry_point: Some("vs_probe"),
                buffers: &[],
                compilation_options: gpu::PipelineCompilationOptions::default(),
            },
            primitive: gpu::PrimitiveState::default(),
            depth_stencil: None,
            multisample: gpu::MultisampleState::default(),
            fragment: Some(gpu::FragmentState {
                module: &shader,
                entry_point: Some(entry),
                targets: &targets,
                compilation_options: gpu::PipelineCompilationOptions::default(),
            }),
            multiview_mask: None,
            cache: None,
        })
    }

    pub fn equirect(&self, d: &gpu::Device) -> &gpu::RenderPipeline {
        self.equirect
            .get_or_init(|| self.build(d, "fs_cube_to_equirect"))
    }

    pub fn pmrem(&self, d: &gpu::Device) -> &gpu::RenderPipeline {
        self.pmrem.get_or_init(|| self.build(d, "fs_cube_to_pmrem"))
    }
}

pub(super) struct ParticleCompute {
    pub bind_layout: gpu::BindGroupLayout,
    pipeline: OnceLock<gpu::ComputePipeline>,
}

impl ParticleCompute {
    pub fn new(d: &gpu::Device) -> Self {
        let bind_layout = resources::layout(
            d,
            &[
                resources::uniform_entry_at(0, gpu::ShaderStages::COMPUTE),
                resources::storage_rw_entry(1, gpu::ShaderStages::COMPUTE),
                resources::storage_rw_entry(2, gpu::ShaderStages::COMPUTE),
            ],
        );
        Self {
            bind_layout,
            pipeline: OnceLock::new(),
        }
    }

    pub fn get(&self, d: &gpu::Device) -> &gpu::ComputePipeline {
        self.pipeline.get_or_init(|| {
            let shader = d.create_shader_module(gpu::ShaderModuleDescriptor {
                label: Some("particle_compute"),
                source: gpu::ShaderSource::Wgsl(PARTICLE_COMPUTE_WGSL.into()),
            });
            let pipe_layout = layout(d, &[Some(&self.bind_layout)]);
            d.create_compute_pipeline(&gpu::ComputePipelineDescriptor {
                label: Some("cs_step_particles"),
                layout: Some(&pipe_layout),
                module: &shader,
                entry_point: Some("cs_step_particles"),
                compilation_options: gpu::PipelineCompilationOptions::default(),
                cache: None,
            })
        })
    }
}

pub(super) struct Pipelines {
    pub(super) main: gpu::PipelineLayout,
    pub(super) raw_main: gpu::PipelineLayout,
    shadow: gpu::PipelineLayout,
    shadow_opaque: gpu::PipelineLayout,
    projected: gpu::PipelineLayout,
    morph_main: gpu::PipelineLayout,
    mega_main: gpu::PipelineLayout,
    particle: gpu::PipelineLayout,
    sprite: gpu::PipelineLayout,
    shader: gpu::ShaderModule,
    pub(super) color: Format,
    skinned: bool,
    cache: [OnceLock<gpu::RenderPipeline>; Kind::Post as usize],
    custom_cache: HashMap<PipelineStateKey, gpu::RenderPipeline>,
}
impl Pipelines {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        d: &gpu::Device,
        globals: &gpu::BindGroupLayout,
        mat: &resources::MaterialLayout,
        raw_mat: &gpu::BindGroupLayout,
        shadow: &gpu::BindGroupLayout,
        empty: &gpu::BindGroupLayout,
        morph: &gpu::BindGroupLayout,
        mega: &gpu::BindGroupLayout,
        shader: &gpu::ShaderModule,
        color: Format,
        skinned: bool,
    ) -> Self {
        Self {
            main: layout(d, &[Some(globals), Some(&mat.full), Some(shadow)]),
            raw_main: layout(d, &[Some(globals), Some(raw_mat), Some(shadow)]),
            shadow: layout(d, &[Some(globals), Some(&mat.full)]),
            shadow_opaque: layout(d, &[Some(globals)]),
            projected: layout(d, &[Some(globals), Some(&mat.base), Some(shadow)]),
            morph_main: layout(
                d,
                &[Some(globals), Some(&mat.full), Some(shadow), Some(morph)],
            ),
            mega_main: layout(
                d,
                &[Some(globals), Some(&mat.full), Some(shadow), Some(mega)],
            ),
            particle: layout(d, &[Some(globals), Some(empty), Some(shadow)]),
            sprite: layout(d, &[Some(globals), Some(&mat.sprite), Some(shadow)]),
            shader: shader.clone(),
            color,
            skinned,
            cache: std::array::from_fn(|_| OnceLock::new()),
            custom_cache: HashMap::new(),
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
            let group = match kind {
                ShadowOpaque => &self.shadow_opaque,
                Shadow => &self.shadow,
                _ if kind.is_morph() => &self.morph_main,
                _ if kind.is_mega() => &self.mega_main,
                _ if kind.projected() => &self.projected,
                _ => &self.main,
            };
            pipeline(d, group, &self.shader, kind, self.color, self.skinned)
        })
    }

    pub fn get_custom(
        &mut self,
        d: &gpu::Device,
        kind: Kind,
        state: PipelineStateKey,
    ) -> (&gpu::RenderPipeline, bool) {
        if self.custom_cache.contains_key(&state) {
            return (&self.custom_cache[&state], false);
        }
        let group = match kind {
            ShadowOpaque => &self.shadow_opaque,
            Shadow => &self.shadow,
            _ if kind.is_morph() => &self.morph_main,
            _ if kind.is_mega() => &self.mega_main,
            _ if kind.projected() => &self.projected,
            _ => &self.main,
        };
        let pipe = pipeline_with_state(
            d,
            group,
            &self.shader,
            kind,
            self.color,
            self.skinned,
            Some(state),
        );
        self.custom_cache.insert(state, pipe);
        (&self.custom_cache[&state], true)
    }
}

pub(super) struct PostPipelines {
    shader: gpu::ShaderModule,
    pub(super) layout: gpu::PipelineLayout,
    depth_resolve_layout: gpu::PipelineLayout,
    copy_bind_layout: gpu::BindGroupLayout,
    copy_pipe_layout: gpu::PipelineLayout,
    copy_shader: OnceLock<gpu::ShaderModule>,
    copy_pipelines: HashMap<(Format, bool), gpu::RenderPipeline>,
    finish: gpu::RenderPipeline,
    rtt_finish: OnceLock<gpu::RenderPipeline>,
    pub(super) format: Format,
    pub(super) color: Format,
    bloom_extract: OnceLock<gpu::RenderPipeline>,
    bloom_down: OnceLock<gpu::RenderPipeline>,
    bloom_up: OnceLock<gpu::RenderPipeline>,
    wboit_compose: OnceLock<gpu::RenderPipeline>,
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
        let copy_bind_layout = resources::layout(
            d,
            &[
                resources::texture_entry(0, false),
                resources::sampler_entry(1, false),
            ],
        );
        let copy_pipe_layout = layout(d, &[Some(&copy_bind_layout)]);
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
            copy_bind_layout,
            copy_pipe_layout,
            copy_shader: OnceLock::new(),
            copy_pipelines: HashMap::new(),
            finish,
            rtt_finish: OnceLock::new(),
            format,
            color,
            bloom_extract: OnceLock::new(),
            bloom_down: OnceLock::new(),
            bloom_up: OnceLock::new(),
            wboit_compose: OnceLock::new(),
            depth_resolve: OnceLock::new(),
        }
    }

    pub fn copy_bind_layout(&self) -> &gpu::BindGroupLayout {
        &self.copy_bind_layout
    }

    pub fn copy_pipeline(
        &mut self,
        d: &gpu::Device,
        format: Format,
        alpha_blend: bool,
    ) -> &gpu::RenderPipeline {
        let blend_enabled = alpha_blend
            && format != Format::Rgba32Uint
            && (format != Format::Rg32Float
                || d.features().contains(gpu::Features::FLOAT32_BLENDABLE));
        let key = (format, blend_enabled);
        let shader = self.copy_shader.get_or_init(|| {
            d.create_shader_module(gpu::ShaderModuleDescriptor {
                label: Some("copy_blit"),
                source: gpu::ShaderSource::Wgsl(COPY_BLIT_WGSL.into()),
            })
        });
        let pipe_layout = &self.copy_pipe_layout;
        self.copy_pipelines.entry(key).or_insert_with(|| {
            let targets = [Some(gpu::ColorTargetState {
                format,
                blend: blend_enabled.then_some(gpu::BlendState::ALPHA_BLENDING),
                write_mask: gpu::ColorWrites::ALL,
            })];
            d.create_render_pipeline(&gpu::RenderPipelineDescriptor {
                label: Some("copy_blit_pipeline"),
                layout: Some(pipe_layout),
                vertex: gpu::VertexState {
                    module: shader,
                    entry_point: Some("vs_copy"),
                    buffers: &[],
                    compilation_options: gpu::PipelineCompilationOptions::default(),
                },
                primitive: gpu::PrimitiveState::default(),
                depth_stencil: None,
                multisample: gpu::MultisampleState::default(),
                fragment: Some(gpu::FragmentState {
                    module: shader,
                    entry_point: Some("fs_copy"),
                    targets: &targets,
                    compilation_options: gpu::PipelineCompilationOptions::default(),
                }),
                multiview_mask: None,
                cache: None,
            })
        })
    }

    pub fn finish(&self) -> &gpu::RenderPipeline {
        &self.finish
    }

    pub fn rtt_finish(&self, d: &gpu::Device) -> &gpu::RenderPipeline {
        self.rtt_finish.get_or_init(|| {
            let kind = if self.color == Format::Rgba8Unorm {
                Ldr
            } else {
                Post
            };
            pipeline(
                d,
                &self.layout,
                &self.shader,
                kind,
                Format::Rgba8UnormSrgb,
                false,
            )
        })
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

    pub fn wboit_compose(&self, d: &gpu::Device) -> &gpu::RenderPipeline {
        self.wboit_compose.get_or_init(|| {
            pipeline(
                d,
                &self.layout,
                &self.shader,
                WboitCompose,
                self.color,
                false,
            )
        })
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

fn ksl_shadow_pipeline(
    d: &gpu::Device,
    pipe_layout: &gpu::PipelineLayout,
    shader: &gpu::ShaderModule,
) -> gpu::RenderPipeline {
    let vertex = gpu::vertex_attr_array![0=>Float32x3,1=>Float32x3,2=>Float32x2,3=>Float32x4];
    let transforms = gpu::vertex_attr_array![4=>Float32x4,5=>Float32x4,6=>Float32x4,7=>Float32x4,8=>Float32x4,9=>Float32x4,10=>Float32x4];
    let buffers = [
        Some(gpu::VertexBufferLayout {
            array_stride: size_of::<Vertex>() as u64,
            step_mode: gpu::VertexStepMode::Vertex,
            attributes: &vertex,
        }),
        Some(gpu::VertexBufferLayout {
            array_stride: size_of::<Pose>() as u64,
            step_mode: gpu::VertexStepMode::Instance,
            attributes: &transforms,
        }),
    ];
    d.create_render_pipeline(&gpu::RenderPipelineDescriptor {
        label: Some("vs_ksl_shadow"),
        layout: Some(pipe_layout),
        vertex: gpu::VertexState {
            module: shader,
            entry_point: Some("vs_ksl_shadow"),
            buffers: &buffers,
            compilation_options: gpu::PipelineCompilationOptions::default(),
        },
        primitive: gpu::PrimitiveState {
            topology: gpu::PrimitiveTopology::TriangleList,
            ..Default::default()
        },
        depth_stencil: Some(depth_state(true, false)),
        multisample: gpu::MultisampleState {
            count: 1,
            ..Default::default()
        },
        fragment: Some(gpu::FragmentState {
            module: shader,
            entry_point: Some("fs_shadow"),
            targets: &[],
            compilation_options: gpu::PipelineCompilationOptions::default(),
        }),
        multiview_mask: None,
        cache: None,
    })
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
    pipeline_with_state(d, layout, shader, kind, color, skinned, None)
}

#[allow(clippy::too_many_lines)]
fn pipeline_with_state(
    d: &gpu::Device,
    layout: &gpu::PipelineLayout,
    shader: &gpu::ShaderModule,
    kind: Kind,
    color: Format,
    skinned: bool,
    custom_state: Option<PipelineStateKey>,
) -> gpu::RenderPipeline {
    let shadow_opaque = matches!(kind, ShadowOpaque | MorphShadowOpaque | MegaShadowOpaque);
    let shadow = matches!(
        kind,
        Shadow | ShadowOpaque | MorphShadow | MorphShadowOpaque | MegaShadow | MegaShadowOpaque
    );
    let wboit = kind.is_wboit();
    let blend = matches!(
        kind,
        Blend | Translucent | ProjectBlend | MorphBlend | WboitCompose
    ) || wboit;
    let projected = kind.projected();
    let opaque = kind.textured();
    let post = matches!(
        kind,
        Post | Ldr | BloomExtract | BloomDown | BloomUp | WboitCompose
    );
    let mega = kind.is_mega();
    let vertex = gpu::vertex_attr_array![0=>Float32x3,1=>Float32x3,2=>Float32x2,3=>Float32x4];
    let pos_only = [vertex[0]];
    let textured = [vertex[0], vertex[2]];
    let colored = [vertex[0], vertex[2], vertex[3]];
    let transforms = gpu::vertex_attr_array![4=>Float32x4,5=>Float32x4,6=>Float32x4,7=>Float32x4,8=>Float32x4,9=>Float32x4,10=>Float32x4];
    let packed = gpu::vertex_attr_array![0=>Float32x3,2=>Float32x2,11=>Uint8x4,12=>Unorm16x4];
    let mega_full =
        gpu::vertex_attr_array![0=>Float32x3,1=>Float32x3,2=>Float32x2,3=>Float32x4,4=>Uint32];
    let mega_shadow_opaque = [mega_full[0], mega_full[4]];
    let mega_shadow = [mega_full[0], mega_full[2], mega_full[3], mega_full[4]];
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
    let mega_buffers = [Some(gpu::VertexBufferLayout {
        array_stride: size_of::<resources::MegaVertex>() as u64,
        step_mode: gpu::VertexStepMode::Vertex,
        attributes: if shadow_opaque {
            &mega_shadow_opaque
        } else if shadow {
            &mega_shadow
        } else {
            &mega_full
        },
    })];
    let target_blend = match custom_state {
        Some(st) if !post && !shadow && !wboit => st.gpu_blend_state(),
        _ => blend.then_some(gpu::BlendState::ALPHA_BLENDING),
    };
    let single_target = [Some(gpu::ColorTargetState {
        format: color,
        blend: target_blend,
        write_mask: match custom_state {
            Some(st) if !post && !shadow && !wboit => st.gpu_color_writes(),
            _ => gpu::ColorWrites::ALL,
        },
    })];
    let wboit_targets = [
        Some(gpu::ColorTargetState {
            format: Format::Rgba16Float,
            blend: Some(WBOIT_ACCUM_BLEND),
            write_mask: gpu::ColorWrites::ALL,
        }),
        Some(gpu::ColorTargetState {
            format: Format::Rgba8Unorm,
            blend: Some(WBOIT_REVEAL_BLEND),
            write_mask: gpu::ColorWrites::ALL,
        }),
    ];
    let cull_mode = match custom_state {
        Some(st) if !post && !shadow && kind != Wire => st.gpu_cull_mode(),
        _ => matches!(
            kind,
            OpaqueFront | ProjectFront | ProjectMask | ProjectBlend
        )
        .then_some(gpu::Face::Back),
    };
    let depth_stencil = if post {
        None
    } else if let Some(st) = custom_state
        && !shadow
        && !wboit
    {
        Some(st.gpu_depth_state())
    } else {
        Some(depth_state(shadow, blend))
    };
    d.create_render_pipeline(&gpu::RenderPipelineDescriptor {
        label: Some(kind.vertex(skinned)),
        layout: Some(layout),
        vertex: gpu::VertexState {
            module: shader,
            entry_point: Some(kind.vertex(skinned)),
            buffers: if post {
                &[]
            } else if mega {
                &mega_buffers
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
            cull_mode,
            topology: if kind == Wire {
                gpu::PrimitiveTopology::LineList
            } else {
                gpu::PrimitiveTopology::TriangleList
            },
            ..Default::default()
        },
        depth_stencil,
        multisample: gpu::MultisampleState {
            count: if shadow || post { 1 } else { 4 },
            ..Default::default()
        },
        fragment: kind.fragment().map(|entry| gpu::FragmentState {
            module: shader,
            entry_point: Some(entry),
            targets: if shadow {
                &[]
            } else if wboit {
                &wboit_targets
            } else {
                &single_target
            },
            compilation_options: gpu::PipelineCompilationOptions::default(),
        }),
        multiview_mask: None,
        cache: None,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ksl::{KslKind, PRESET_NAMES, preset_graph};

    #[test]
    fn ksl_template_injection_replaces_markers_cleanly() {
        for &name in PRESET_NAMES {
            let graph = preset_graph(name).expect("preset exists");
            match graph.kind {
                KslKind::Material => {
                    let compiled = graph.compile_material().expect("compile material");
                    let wgsl = build_ksl_scene_wgsl(&compiled);
                    assert!(wgsl.contains("const KSL_ENABLED: bool = true;"));
                    assert!(!wgsl.contains("__KSL_MATERIAL_HOOKS_START__"));
                    assert!(wgsl.contains("fn ksl_eval_surface("));
                    assert!(wgsl.contains("fn ksl_vertex_offset("));
                }
                KslKind::Post => {
                    let compiled = graph.compile_post().expect("compile post");
                    let wgsl = build_ksl_post_wgsl(&compiled);
                    assert!(wgsl.contains("const KSL_POST_ENABLED: bool = true;"));
                    assert!(!wgsl.contains("__KSL_POST_HOOK_START__"));
                    assert!(wgsl.contains("fn ksl_eval_post("));
                }
            }
        }
    }

    #[test]
    fn pipeline_state_key_maps_cull_blend_depth_and_polygon_offset() {
        use crate::CustomBlend;

        // Inverted hull: Front cull flips to Back when mirrored (!front).
        let hull = Material {
            cull_mode: CullMode::Front,
            polygon_offset: Some([1.5, -2.0]),
            depth_func: DepthFunc::GreaterEqual,
            depth_write: Some(false),
            ..Material::default()
        };
        let k_front = PipelineStateKey::from_material(Solid, &hull, true, true);
        assert_eq!(k_front.gpu_cull_mode(), Some(gpu::Face::Front));
        let ds = k_front.gpu_depth_state();
        assert_eq!(ds.depth_write_enabled, Some(false));
        assert_eq!(ds.depth_compare, Some(gpu::CompareFunction::GreaterEqual));
        assert_eq!(ds.bias.constant, -2);
        assert!((ds.bias.slope_scale - 1.5).abs() < 1e-6);

        let k_mirrored = PipelineStateKey::from_material(Solid, &hull, false, true);
        assert_eq!(k_mirrored.gpu_cull_mode(), Some(gpu::Face::Back));

        let k_mixed = PipelineStateKey::from_material(Solid, &hull, false, false);
        assert_eq!(k_mixed.gpu_cull_mode(), None);

        // depth_test=false maps to Always without removing depth_stencil attachment.
        let no_depth = Material {
            depth_test: false,
            depth_write: Some(false),
            blend_mode: BlendMode::Custom(CustomBlend {
                src_rgb: BlendFactor::SrcAlpha,
                dst_rgb: BlendFactor::DstColor,
                op_rgb: BlendOp::Min,
                src_alpha: BlendFactor::One,
                dst_alpha: BlendFactor::OneMinusSrcAlpha,
                op_alpha: BlendOp::ReverseSubtract,
            }),
            ..Material::default()
        };
        let k_nd = PipelineStateKey::from_material(Blend, &no_depth, true, true);
        assert_eq!(
            k_nd.gpu_depth_state().depth_compare,
            Some(gpu::CompareFunction::Always)
        );
        let bs = k_nd.gpu_blend_state().expect("custom blend");
        // WebGPU Min op forces One/One blend factors.
        assert_eq!(bs.color.operation, gpu::BlendOperation::Min);
        assert_eq!(bs.color.src_factor, gpu::BlendFactor::One);
        assert_eq!(bs.color.dst_factor, gpu::BlendFactor::One);
        assert_eq!(bs.alpha.operation, gpu::BlendOperation::ReverseSubtract);
    }

    #[test]
    fn pack_raw_uniforms_is_deterministic_and_aligned() {
        let mut map = BTreeMap::new();
        map.insert("a_scalar".to_string(), UniformValue::Float(2.5));
        map.insert("b_vec3".to_string(), UniformValue::Vec3([1.0, 2.0, 3.0]));
        map.insert("c_int".to_string(), UniformValue::Int(7));
        let packed = pack_raw_uniforms(&map);
        assert!((packed[0] - 2.5).abs() < 1e-6);
        assert_eq!(
            [packed[4], packed[5], packed[6]].map(f32::to_bits),
            [1.0_f32, 2.0, 3.0].map(f32::to_bits)
        );
        assert!((packed[7] - 7.0).abs() < 1e-6);
    }

    #[test]
    fn prepend_blit_vs_preserves_directives_and_injects_quad_entry() {
        let plain = "@fragment fn fs_main(@location(0) uv: vec2f) -> @location(0) vec4f { return vec4f(uv, 0.0, 1.0); }";
        let out_plain = prepend_blit_vs(plain);
        assert!(out_plain.starts_with("struct _KomyoBlitOut"));
        assert!(out_plain.contains("fn vs_blit_quad"));
        assert!(out_plain.ends_with(plain));

        let with_enable = "enable f16;\n@fragment fn fs_main(@location(0) uv: vec2f) -> @location(0) vec4f { return vec4f(uv, 0.0, 1.0); }";
        let out_en = prepend_blit_vs(with_enable);
        assert!(out_en.starts_with("enable f16;\nstruct _KomyoBlitOut"));
        assert!(out_en.contains("fn vs_blit_quad"));
    }
}
