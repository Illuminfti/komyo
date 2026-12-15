#![cfg_attr(not(feature = "full"), allow(dead_code))]
//! Bare-metal direct WebGL 2 backend (100% safe Rust).
//!
//! Renders linear RGB into an offscreen 4x MSAA `RGBA8` renderbuffer, resolves
//! via `blitFramebuffer` into a 1x `RGBA8` texture, and runs a single 1x
//! `Finish` pass directly into the default canvas framebuffer using zero-`pow`
//! IEC 61966-2-1 sRGB tone mapping and studio backdrop.

use crate::SmallMap;
use anyhow::{Context, Result, anyhow};
use bytemuck::{Pod, Zeroable};
use glam::{Mat3, Mat4, Vec3};
use js_sys::{Array, Float32Array, Object, Reflect, Uint8Array, Uint16Array, Uint32Array};
use wasm_bindgen::{JsCast, JsValue};
use web_sys::{
    HtmlCanvasElement, WebGl2RenderingContext as GL, WebGlBuffer, WebGlFramebuffer, WebGlProgram,
    WebGlRenderbuffer, WebGlShader, WebGlTexture, WebGlUniformLocation, WebGlVertexArrayObject,
};

use super::gl_cmd::GlCmdBuf;
use super::meshopt::{
    CompactSkinVertex, compact_active_joints, compact_actor_joints, pack_skin_vertex,
};
#[cfg(feature = "extras")]
use super::meshopt::{optimize_skinned_vertex_cache_partitioned, optimize_vertex_fetch};
#[cfg(feature = "extras")]
use super::plan::MegaBatchGroup;
use super::plan::{Plan, Pose, fast_affine_raw};
use super::webgl_shaders::{
    FS_SPEC_ALL, FS_SPEC_MTOON, FS_SPEC_TILE_LIGHTS, ProgramKind, VS_BLIT_POST,
    VS_SPEC_SKIN_COFACTOR,
};
#[cfg(feature = "extras")]
use super::webgl_shaders::{
    FS_SPEC_AREA_LIGHTS, FS_SPEC_POINT_SHADOW, FS_SPEC_STYLIZED, build_ksl_material_sources,
    build_ksl_post_source,
};
use super::{Camera, Frame, View, check_size};
use crate::hdr::{HdrImage, PMREM_MIPS, generate_studio_hdr};
#[cfg(feature = "extras")]
use crate::particles::ParticleInstance;
use crate::world::Actor;

#[inline(never)]
#[allow(clippy::needless_pass_by_value)]
fn js_err(ctx: &'static str, err: JsValue) -> anyhow::Error {
    if let Some(s) = err.as_string() {
        let mut out = String::with_capacity(ctx.len() + 2 + s.len());
        out.push_str(ctx);
        out.push_str(": ");
        out.push_str(&s);
        return anyhow::Error::msg(out);
    }
    anyhow::Error::msg(ctx)
}
#[cfg(feature = "extras")]
use crate::{
    Armillary, CompiledKslMaterial, CompiledKslPost, MAX_CUSTOM_SHADERS, SplatCloud,
    SplatGpuInstance, SplatInfo,
};
use crate::{
    BlendFactor, BlendMode, BlendOp, BlitPostPassDesc, Bounds, CompressedTexture,
    CompressedTextureFormat, CullMode, CustomBlend, CustomVertexAttr, DepthFunc, EnvironmentConfig,
    FogMode, FrontFace, Geometry, IblPrefilter, Instance, InstanceState, LightKind, LineVertex,
    MAX_CLIP_PLANES, MAX_CUSTOM_VERTEX_ATTRS, MAX_RAW_SHADERS, MAX_SAVED_RENDER_GRAPHS,
    MAX_SCENE_LIGHTS, MAX_USER_RENDER_TARGETS, MORPH_PAIR_VEC4S, Material, MorphTargetData,
    MutationReceipt, PointVertex, RawShaderDesc, RenderGraphCommand, RenderGraphReceipt,
    RenderPassDesc, RenderTargetDesc, RenderTargetFormat, Rig, SamplerFilter, SamplerWrap, Scene,
    SceneLight, SceneMutation, SidecarSkinReceipt, SidecarSkinSpec, SpriteInstance, StencilFunc,
    StencilOp, StencilState, Texture, Texture3D, Texture3DFormat, TextureBindingSource,
    TextureFormat2D, TextureSampler, UniformValue, Vertex, affine, build_tile_light_grid_into,
    pack_sparse_morph_weights,
};

const GL_TILE_GRID_X: usize = 24;
const GL_TILE_GRID_Y: usize = 18;

#[cfg(feature = "extras")]
const UNMASKED_RENDERER_WEBGL: u32 = 0x9246;
const COMPLETION_STATUS_KHR: u32 = 0x91B1;
const TEXTURE_MAX_ANISOTROPY_EXT: u32 = 0x84FE;
const MAX_TEXTURE_MAX_ANISOTROPY_EXT: u32 = 0x84FF;
const COMPRESSED_RGBA_BPTC_UNORM: u32 = 0x8E8C;
const COMPRESSED_SRGB_ALPHA_BPTC_UNORM: u32 = 0x8E8D;
const COMPRESSED_RGBA_S3TC_DXT1: u32 = 0x83F1;
const COMPRESSED_RGBA_S3TC_DXT5: u32 = 0x83F3;
const COMPRESSED_SRGB_ALPHA_S3TC_DXT1: u32 = 0x8C4D;
const COMPRESSED_SRGB_ALPHA_S3TC_DXT5: u32 = 0x8C4F;
const COMPRESSED_RGB8_ETC2: u32 = 0x9274;
const COMPRESSED_SRGB8_ETC2: u32 = 0x9275;
const COMPRESSED_RGBA8_ETC2_EAC: u32 = 0x9278;
const COMPRESSED_SRGB8_ALPHA8_ETC2_EAC: u32 = 0x9279;
const COMPRESSED_RGBA_ASTC_4X4: u32 = 0x93B0;
const COMPRESSED_SRGB8_ALPHA8_ASTC_4X4: u32 = 0x93D0;
const UBO_FRAME: u32 = 0;
const FRAME_UBO_SLOTS: usize = 64;
const UBO_MATERIAL: u32 = 1;
const UBO_JOINTS: u32 = 2;
const UBO_LIGHTS: u32 = 3;

const TEX_UNITS: usize = 32;
const UNIT_BASE: u32 = 0;
const UNIT_NORMAL: u32 = 1;
const UNIT_MR: u32 = 2;
const UNIT_EMISSIVE: u32 = 3;
const UNIT_SHADOW: u32 = 4;
const UNIT_BONES: u32 = 5;
const UNIT_OCCLUSION: u32 = 6;
const UNIT_SCENE: u32 = 7;
const UNIT_BLOOM: u32 = 8;
const UNIT_DEPTH: u32 = 9;
const UNIT_ENV: u32 = 10;
const UNIT_REFRACTION: u32 = 11;
const UNIT_LIGHT_TEX: u32 = 12;
const UNIT_TILE_GRID: u32 = 13;
const UNIT_POINT_SHADOW: u32 = 14;
const UNIT_MORPH: u32 = 15;
const CUSTOM_ATTR_LOCS: [u32; MAX_CUSTOM_VERTEX_ATTRS] = [13, 14, 15, 11];

const WBOIT_ADDITIVE_BLEND: BlendMode = BlendMode::Custom(CustomBlend {
    src_rgb: BlendFactor::One,
    dst_rgb: BlendFactor::One,
    op_rgb: BlendOp::Add,
    src_alpha: BlendFactor::One,
    dst_alpha: BlendFactor::One,
    op_alpha: BlendOp::Add,
});

const LIGHT_TEX_W: i32 = 128;
const LIGHT_TEX_H: i32 = 6;
const POINT_SHADOW_DIM: u32 = 512;
const MORPH_TEX_WIDTH: usize = 1024;

const MAX_PARTICLE_SLOTS: usize = 256;
const MAX_PARTICLE_INSTANCES: usize = 1_000_000;
const MAX_LINE_SLOTS: usize = 256;
const MAX_LINE_VERTICES: usize = 2_000_000;
const MAX_SPRITE_SLOTS: usize = 256;
const MAX_SPRITE_INSTANCES: usize = 1_000_000;
#[allow(dead_code)]
const MAX_POINT_SLOTS: usize = 256;
#[allow(dead_code)]
const MAX_POINT_VERTICES: usize = 2_000_000;

const FLAG_CULL: u8 = 1 << 0;
const FLAG_DEPTH_TEST: u8 = 1 << 1;
const FLAG_DEPTH_WRITE: u8 = 1 << 2;
const FLAG_BLEND: u8 = 1 << 3;
const FLAG_POLY_OFFSET: u8 = 1 << 4;
const FLAG_STENCIL: u8 = 1 << 5;
const FLAG_COLOR_WRITE: u8 = 1 << 6;
const FLAG_ALPHA_TO_COVERAGE: u8 = 1 << 7;

const fn gl_stencil_func(func: StencilFunc) -> u32 {
    match func {
        StencilFunc::Always => GL::ALWAYS,
        StencilFunc::Never => GL::NEVER,
        StencilFunc::Less => GL::LESS,
        StencilFunc::LessEqual => GL::LEQUAL,
        StencilFunc::Greater => GL::GREATER,
        StencilFunc::GreaterEqual => GL::GEQUAL,
        StencilFunc::Equal => GL::EQUAL,
        StencilFunc::NotEqual => GL::NOTEQUAL,
    }
}

const fn gl_stencil_op(op: StencilOp) -> u32 {
    match op {
        StencilOp::Keep => GL::KEEP,
        StencilOp::Zero => GL::ZERO,
        StencilOp::Replace => GL::REPLACE,
        StencilOp::Increment => GL::INCR,
        StencilOp::Decrement => GL::DECR,
        StencilOp::Invert => GL::INVERT,
        StencilOp::IncrementWrap => GL::INCR_WRAP,
        StencilOp::DecrementWrap => GL::DECR_WRAP,
    }
}

const DRAW_PROJECTED: u8 = 1 << 1;
const DRAW_BASE_TEX: u8 = 1 << 2;
const DRAW_FULL_MAPS: u8 = 1 << 3;
const DRAW_SHADOW_MAP: u8 = 1 << 4;
const DRAW_MAT_UBO: u8 = 1 << 5;
const DRAW_ENV_REFRACT: u8 = 1 << 6;
const DRAW_LIGHTS_TEX: u8 = 1 << 7;

fn gl_i32(value: u32) -> i32 {
    i32::try_from(value).expect("GL enum or dimension fits in i32")
}

fn usize_i32(value: usize) -> i32 {
    i32::try_from(value).expect("GL buffer size fits in i32")
}

fn usize_u32(value: usize) -> u32 {
    u32::try_from(value).expect("GL length fits in u32")
}

fn to_gl_clip(mut m: Mat4) -> Mat4 {
    // Match wgpu-hal GLES offscreen Y-flip (plus WebGPU [0,1] -> GL [-1,1] depth)
    // so 4x MSAA subpixel sample positions align bit-for-bit with wgpu WebGL 2.
    m.x_axis.y = -m.x_axis.y;
    m.y_axis.y = -m.y_axis.y;
    m.z_axis.y = -m.z_axis.y;
    m.w_axis.y = -m.w_axis.y;
    m.x_axis.z = m.x_axis.z * 2.0 - m.x_axis.w;
    m.y_axis.z = m.y_axis.z * 2.0 - m.y_axis.w;
    m.z_axis.z = m.z_axis.z * 2.0 - m.z_axis.w;
    m.w_axis.z = m.w_axis.z * 2.0 - m.w_axis.w;
    m
}

fn to_gl_clip_upright(mut m: Mat4) -> Mat4 {
    // Remap WebGPU [0,1] depth to OpenGL [-1,1] without flipping Y, used by
    // RenderGraph passes targeting standard bottom-up OpenGL textures/canvas.
    m.x_axis.z = m.x_axis.z * 2.0 - m.x_axis.w;
    m.y_axis.z = m.y_axis.z * 2.0 - m.y_axis.w;
    m.z_axis.z = m.z_axis.z * 2.0 - m.z_axis.w;
    m.w_axis.z = m.w_axis.z * 2.0 - m.w_axis.w;
    m
}

fn compact_indices(vertex_count: usize) -> bool {
    // WebGL 2 reserves 0xffff for primitive restart; keep max index < 65535.
    u16::try_from(vertex_count).is_ok()
}

#[cfg(feature = "extras")]
fn build_wire_indices(indices: &[u32]) -> Vec<u32> {
    let mut lines = Vec::with_capacity(indices.len() * 2);
    for tri in indices.chunks_exact(3) {
        lines.extend_from_slice(&[tri[0], tri[1], tri[1], tri[2], tri[2], tri[0]]);
    }
    lines
}

fn all_white(vertices: &[Vertex]) -> bool {
    let white = [1.0f32.to_bits(); 4];
    vertices.iter().all(|v| v.color.map(f32::to_bits) == white)
}

fn all_have_normals(vertices: &[Vertex]) -> bool {
    vertices
        .iter()
        .all(|v| Vec3::from(v.normal).length_squared() >= 1e-16)
}

fn is_identity_base_uv(material: &Material) -> bool {
    let Some(t) = material.base_map else {
        return true;
    };
    let zero = 0.0f32.to_bits();
    let one = 1.0f32.to_bits();
    t.offset[0].to_bits() == zero
        && t.offset[1].to_bits() == zero
        && t.scale[0].to_bits() == one
        && t.scale[1].to_bits() == one
        && t.rotation.to_bits() == zero
}

fn is_white_base_rgb(material: &Material) -> bool {
    let one = 1.0f32.to_bits();
    material.base_color[0].to_bits() == one
        && material.base_color[1].to_bits() == one
        && material.base_color[2].to_bits() == one
}

#[derive(Clone, Copy, Pod, Zeroable)]
#[repr(C)]
struct MaterialUniform {
    base: [f32; 4],
    emission: [f32; 4],
    options: [f32; 4],
    flags: [f32; 4],
    uv_rows: [[f32; 4]; 8],
    phys0: [f32; 4],
    phys1: [f32; 4],
    phys2: [f32; 4],
    occ_uv: [[f32; 4]; 2],
    phys3: [f32; 4],
    phys4: [f32; 4],
    phys5: [f32; 4],
    stylized: [f32; 4],
    custom_p0: [f32; 4],
    custom_p1: [f32; 4],
}

impl From<&Material> for MaterialUniform {
    #[allow(clippy::too_many_lines)]
    fn from(m: &Material) -> Self {
        let mut uv_rows = [[0.0; 4]; 8];
        for (idx, map) in m.maps().into_iter().enumerate() {
            let t = map.unwrap_or_default();
            let (sin_r, cos_r) = t.rotation.sin_cos();
            uv_rows[idx * 2] = [t.scale[0] * cos_r, -t.scale[1] * sin_r, t.offset[0], 0.0];
            uv_rows[idx * 2 + 1] = [t.scale[0] * sin_r, t.scale[1] * cos_r, t.offset[1], 0.0];
        }
        let occ = m.occlusion.unwrap_or_default();
        let (occ_sin, occ_cos) = occ.rotation.sin_cos();
        let occ_uv = [
            [
                occ.scale[0] * occ_cos,
                -occ.scale[1] * occ_sin,
                occ.offset[0],
                0.0,
            ],
            [
                occ.scale[0] * occ_sin,
                occ.scale[1] * occ_cos,
                occ.offset[1],
                0.0,
            ],
        ];
        let cull_flag = match m.effective_cull_mode() {
            CullMode::Back => 0.0,
            CullMode::None => 1.0,
            CullMode::Front => 2.0,
        };
        let (style_mode, stylized, custom_p0, custom_p1) = if let Some(mt) = m.mtoon
            && m.custom_shader.is_none()
        {
            (
                5.0_f32,
                [
                    m.stylized_param,
                    m.time_phase,
                    mt.shading_shift,
                    mt.shading_toony,
                ],
                [
                    mt.shade_color[0],
                    mt.shade_color[1],
                    mt.shade_color[2],
                    mt.rim_fresnel_power,
                ],
                [
                    mt.rim_color[0],
                    mt.rim_color[1],
                    mt.rim_color[2],
                    mt.rim_lift,
                ],
            )
        } else {
            (
                f32::from(m.stylized_mode),
                [m.stylized_param, m.time_phase, 0.0, 0.0],
                [
                    m.custom_params[0],
                    m.custom_params[1],
                    m.custom_params[2],
                    m.custom_params[3],
                ],
                [
                    m.custom_params[4],
                    m.custom_params[5],
                    m.custom_params[6],
                    m.custom_params[7],
                ],
            )
        };
        let is_mtoon = m.mtoon.is_some() && m.custom_shader.is_none();
        let mtoon_mt = m.mtoon.unwrap_or_default();
        Self {
            base: m.base_color,
            emission: [m.emissive[0], m.emissive[1], m.emissive[2], m.normal_scale],
            options: [
                m.metallic,
                m.roughness,
                m.alpha_cutoff,
                if m.normal_map.is_some() { 1.0 } else { 0.0 },
            ],
            flags: [
                f32::from(m.unlit),
                f32::from(m.is_blended()),
                cull_flag,
                if is_mtoon {
                    if mtoon_mt.shade_multiply_texture.is_some() {
                        1.0
                    } else {
                        0.0
                    }
                } else if m.mr_map.is_some() {
                    1.0
                } else {
                    0.0
                },
            ],
            uv_rows,
            phys0: [m.clearcoat, m.clearcoat_roughness, m.transmission, m.ior],
            phys1: [
                m.sheen_color[0],
                m.sheen_color[1],
                m.sheen_color[2],
                m.sheen_roughness,
            ],
            phys2: [
                m.iridescence,
                m.occlusion_strength,
                if is_mtoon {
                    if mtoon_mt.matcap_texture.is_some() {
                        1.0
                    } else {
                        0.0
                    }
                } else if m.occlusion.is_some() {
                    1.0
                } else {
                    0.0
                },
                f32::from(m.has_physical()),
            ],
            occ_uv,
            phys3: [
                m.anisotropy,
                m.anisotropy_rotation,
                m.thickness,
                if is_mtoon {
                    mtoon_mt.outline_lighting_mix
                } else {
                    m.specular_intensity
                },
            ],
            phys4: if is_mtoon {
                [
                    mtoon_mt.outline_color[0],
                    mtoon_mt.outline_color[1],
                    mtoon_mt.outline_color[2],
                    mtoon_mt.outline_width,
                ]
            } else {
                [
                    m.attenuation_color[0],
                    m.attenuation_color[1],
                    m.attenuation_color[2],
                    m.attenuation_distance,
                ]
            },
            phys5: if is_mtoon {
                [
                    mtoon_mt.matcap_factor[0],
                    mtoon_mt.matcap_factor[1],
                    mtoon_mt.matcap_factor[2],
                    style_mode,
                ]
            } else {
                [
                    m.specular_color[0],
                    m.specular_color[1],
                    m.specular_color[2],
                    style_mode,
                ]
            },
            stylized,
            custom_p0,
            custom_p1,
        }
    }
}

#[derive(Clone, Copy)]
struct LightsPackOpts<'a> {
    hdr_rt: bool,
    ibl_prefilter: Option<&'a GlIblPrefilter>,
    csm_vp: [[[f32; 4]; 4]; 3],
    csm_splits: [f32; 3],
    point_shadow_dim: u32,
}

#[derive(Clone, Copy, Pod, Zeroable, PartialEq)]
#[repr(C)]
struct LightsUniform {
    light_meta: [f32; 4],
    ambient_sky: [f32; 4],
    ambient_gnd: [f32; 4],
    fog_color: [f32; 4],
    fog_params: [f32; 4],
    sky_color: [f32; 4],
    sun_dir: [f32; 4],
    post_params: [f32; 4],
    post_extra: [f32; 4],
    ssao_dof: [f32; 4],
    grade_dof: [f32; 4],
    hdr_env_params: [f32; 4],
    clip_planes: [[f32; 4]; MAX_CLIP_PLANES],
    clip_shadow: [f32; 4],
    point_shadow_pos: [f32; 4],
    point_shadow_cfg: [f32; 4],
    csm_splits: [f32; 4],
    csm_vp: [[[f32; 4]; 4]; 3],
    sh9: [[f32; 4]; 9],
}

fn pack_clip_planes(src: &[[f32; 4]]) -> ([[f32; 4]; MAX_CLIP_PLANES], f32) {
    let mut out = [[0.0; 4]; MAX_CLIP_PLANES];
    let count = src.len().min(MAX_CLIP_PLANES);
    out[..count].copy_from_slice(&src[..count]);
    (
        out,
        f32::from(u8::try_from(count).expect("validated <= 4 clip planes")),
    )
}

fn pack_lights_into_staging(lights: &[SceneLight], staging: &mut [f32]) {
    staging.fill(0.0);
    let count = lights.len().min(MAX_SCENE_LIGHTS);
    let row_stride = MAX_SCENE_LIGHTS * 4;
    for (i, src) in lights.iter().take(count).enumerate() {
        let dir = src.normalized_direction();
        let right = src.normalized_area_right();
        let up = src.normalized_area_up();
        let col = i * 4;
        // Row 0: pos_xyz, negative range for Point (single-fetch cull) else kind
        let r0 = col;
        staging[r0] = src.position[0];
        staging[r0 + 1] = src.position[1];
        staging[r0 + 2] = src.position[2];
        staging[r0 + 3] = if src.kind == LightKind::Point {
            -src.range.max(1e-3)
        } else {
            f32::from(src.kind as u8)
        };
        // Row 1: dir_xyz, range
        let r1 = row_stride + col;
        staging[r1] = dir[0];
        staging[r1 + 1] = dir[1];
        staging[r1 + 2] = dir[2];
        staging[r1 + 3] = src.range;
        // Row 2: color_rgb, intensity
        let r2 = row_stride * 2 + col;
        staging[r2] = src.color[0];
        staging[r2 + 1] = src.color[1];
        staging[r2 + 2] = src.color[2];
        staging[r2 + 3] = src.intensity;
        // Row 3: inner_cos, outer_cos, area_w, area_h
        let r3 = row_stride * 3 + col;
        staging[r3] = src.inner_cone.cos();
        staging[r3 + 1] = src.outer_cone.cos();
        staging[r3 + 2] = src.area_width;
        staging[r3 + 3] = src.area_height;
        // Row 4: area_right_xyz, 0
        let r4 = row_stride * 4 + col;
        staging[r4] = right[0];
        staging[r4 + 1] = right[1];
        staging[r4 + 2] = right[2];
        // Row 5: area_up_xyz, 0
        let r5 = row_stride * 5 + col;
        staging[r5] = up[0];
        staging[r5 + 1] = up[1];
        staging[r5 + 2] = up[2];
    }
}

fn decompose_camera_vp(wgpu_vp: Mat4, eye: Vec3) -> (Mat4, Mat4, Vec3) {
    let inv = wgpu_vp.inverse();
    let unproject = |ndc: Vec3| -> Vec3 {
        let p = inv * ndc.extend(1.0);
        if p.w.abs() > 1e-6 {
            p.truncate() / p.w
        } else {
            p.truncate()
        }
    };
    let near_c = unproject(Vec3::new(0.0, 0.0, 0.0));
    let mid_c = unproject(Vec3::new(0.0, 0.0, 0.5));
    let fwd = (mid_c - near_c)
        .try_normalize()
        .or_else(|| (mid_c - eye).try_normalize())
        .unwrap_or(Vec3::NEG_Z);
    let right_raw = (unproject(Vec3::new(1.0, 0.0, 0.5)) - mid_c)
        .try_normalize()
        .unwrap_or(Vec3::X);
    let up_raw = (unproject(Vec3::new(0.0, 1.0, 0.5)) - mid_c)
        .try_normalize()
        .unwrap_or(Vec3::Y);
    let z_axis = -fwd;
    let mut x_axis = up_raw.cross(z_axis).try_normalize().unwrap_or_else(|| {
        let alt = if z_axis.y.abs() > 0.95 {
            Vec3::X
        } else {
            Vec3::Y
        };
        alt.cross(z_axis).normalize()
    });
    if x_axis.dot(right_raw) < 0.0 {
        x_axis = -x_axis;
    }
    let y_axis = z_axis.cross(x_axis).normalize();
    let view = Mat4::look_at_rh(eye, eye + fwd, y_axis);
    let proj = wgpu_vp * view.inverse();
    (view, proj, fwd)
}

#[allow(clippy::cast_precision_loss)]
fn compute_csm_cascades(
    wgpu_vp: Mat4,
    eye: Vec3,
    extent: Bounds,
    sun_dir: Vec3,
    shadow_size: u32,
    cascade_count: u8,
) -> ([[[f32; 4]; 4]; 3], [f32; 3]) {
    let n_cascades = usize::from(cascade_count.clamp(2, 3));
    let inv = wgpu_vp.inverse();
    let unproject = |ndc: Vec3| -> Vec3 {
        let p = inv * ndc.extend(1.0);
        if p.w.abs() > 1e-6 {
            p.truncate() / p.w
        } else {
            p.truncate()
        }
    };
    let near_corners = [
        unproject(Vec3::new(-1.0, -1.0, 0.0)),
        unproject(Vec3::new(1.0, -1.0, 0.0)),
        unproject(Vec3::new(1.0, 1.0, 0.0)),
        unproject(Vec3::new(-1.0, 1.0, 0.0)),
    ];
    let far_corners = [
        unproject(Vec3::new(-1.0, -1.0, 1.0)),
        unproject(Vec3::new(1.0, -1.0, 1.0)),
        unproject(Vec3::new(1.0, 1.0, 1.0)),
        unproject(Vec3::new(-1.0, 1.0, 1.0)),
    ];
    let near_c = (near_corners[0] + near_corners[1] + near_corners[2] + near_corners[3]) * 0.25;
    let far_c = (far_corners[0] + far_corners[1] + far_corners[2] + far_corners[3]) * 0.25;
    let raw_span = (far_c - near_c).length().max(0.5);
    let scene_diam = (extent.half.length() * 2.0).max(0.5);
    let near_d = (near_c - eye).length().max(0.05);
    let cam_to_scene = (extent.center - eye).length() + scene_diam * 1.25;
    let far_d = (near_d + raw_span)
        .min(cam_to_scene.max(near_d + scene_diam * 2.0))
        .max(near_d + 1.0);

    let mut split_d = [far_d; 3];
    let mut split_t = [1.0_f32; 3];
    let ratio = (far_d / near_d).max(1.01);
    for idx in 0..n_cascades {
        let p = (idx + 1) as f32 / n_cascades as f32;
        let log_s = near_d * crate::fast_powf(ratio, p);
        let lin_s = near_d + (far_d - near_d) * p;
        let d = 0.65 * log_s + 0.35 * lin_s;
        split_d[idx] = d;
        split_t[idx] = ((d - near_d) / raw_span).clamp(0.001, 1.0);
    }

    let sun = sun_dir.try_normalize().unwrap_or(Vec3::Y);
    let up = if sun.y.abs() > 0.99 { Vec3::Z } else { Vec3::Y };
    let quad_res = (shadow_size / 2).max(1) as f32;
    let mut matrices = [Mat4::IDENTITY.to_cols_array_2d(); 3];

    for c in 0..n_cascades {
        let t0 = if c == 0 { 0.0 } else { split_t[c - 1] };
        let t1 = split_t[c].max(t0 + 1e-4);
        let mut pts = [Vec3::ZERO; 8];
        let mut center = Vec3::ZERO;
        for k in 0..4 {
            let p0 = near_corners[k].lerp(far_corners[k], t0);
            let p1 = near_corners[k].lerp(far_corners[k], t1);
            pts[k] = p0;
            pts[k + 4] = p1;
            center += p0 + p1;
        }
        center *= 0.125;
        let mut radius = 0.25_f32;
        for p in pts {
            radius = radius.max((p - center).length());
        }
        let texel_world = (2.0 * radius) / quad_res;
        let back_dist = radius + scene_diam * 1.5;
        let light_view = Mat4::look_at_rh(center + sun * back_dist, center, up);
        let center_ls = light_view.transform_point3(center);
        let snap_x = (center_ls.x / texel_world).floor() * texel_world;
        let snap_y = (center_ls.y / texel_world).floor() * texel_world;
        let dx = snap_x - center_ls.x;
        let dy = snap_y - center_ls.y;
        let proj = Mat4::orthographic_rh(
            -radius + dx,
            radius + dx,
            -radius + dy,
            radius + dy,
            0.01 * radius,
            back_dist + radius + scene_diam,
        );
        matrices[c] = (proj * light_view).to_cols_array_2d();
    }
    if n_cascades == 2 {
        matrices[2] = matrices[1];
    }
    (matrices, split_d)
}

impl LightsUniform {
    #[allow(clippy::too_many_lines, clippy::cast_precision_loss)]
    fn from_scene(scene: &Scene, opts: LightsPackOpts<'_>) -> Self {
        let env = &scene.environment;
        let count = env.lights.len().min(MAX_SCENE_LIGHTS);
        let legacy_lit =
            env.lights.is_empty() && env.ambient_intensity <= 0.0 && env.ibl_intensity <= 0.0;
        let light_count = f32::from(u8::try_from(count).expect("validated <= 128 lights"));
        let sun = env.normalized_sun_direction();
        let (hdr_mode, pmrem_mips, has_pmrem, sh9) = if let Some(pref) = opts.ibl_prefilter {
            let mut sh_arr = [[0.0; 4]; 9];
            for (dst, src) in sh_arr.iter_mut().zip(pref.sh9.iter()) {
                *dst = [src[0], src[1], src[2], 0.0];
            }
            sh_arr[0][3] = 1.0;
            (3.0_f32, pref.mip_count.max(1) as f32, 1.0_f32, sh_arr)
        } else {
            let mode = match env.hdr_env_texture {
                Some(idx) if idx < scene.textures.len() => {
                    if scene.texture_sampler(idx).is_hdr_rgbm {
                        2.0
                    } else {
                        1.0
                    }
                }
                _ => 0.0,
            };
            (mode, 1.0_f32, 0.0_f32, [[0.0; 4]; 9])
        };
        let (clip_planes, clip_count) = pack_clip_planes(&env.clip_planes);
        let spot_shadow_idx = env
            .spot_shadow_index
            .and_then(|idx| {
                let i = usize::from(idx);
                (i < count && env.lights[i].kind == LightKind::Spot).then_some(f32::from(idx))
            })
            .unwrap_or(-1.0);
        #[cfg(feature = "extras")]
        let (point_shadow_pos, point_range) = env
            .point_shadow_index
            .and_then(|idx| {
                let i = usize::try_from(idx).ok()?;
                let light = env.lights.get(i)?;
                (i < count && light.kind == LightKind::Point).then_some((
                    [
                        light.position[0],
                        light.position[1],
                        light.position[2],
                        i as f32,
                    ],
                    light.range.max(0.5),
                ))
            })
            .unwrap_or(([0.0, 0.0, 0.0, -1.0], 10.0));
        #[cfg(not(feature = "extras"))]
        let (point_shadow_pos, point_range) = ([0.0, 0.0, 0.0, -1.0], 10.0);
        let inv_shadow_size = 1.0 / (env.shadow_map_size.max(1) as f32);
        #[cfg(feature = "extras")]
        let inv_point_dim = 1.0 / (opts.point_shadow_dim.max(1) as f32);
        #[cfg(not(feature = "extras"))]
        let inv_point_dim = 0.0;
        let shadow_mode = if env.shadow_cascades >= 2 {
            f32::from(env.shadow_cascades)
        } else if spot_shadow_idx >= 0.0 {
            1.0
        } else {
            0.0
        };
        Self {
            light_meta: [
                light_count,
                env.ibl_intensity,
                f32::from(env.ibl_preset),
                f32::from(legacy_lit),
            ],
            ambient_sky: [
                env.ambient_sky[0],
                env.ambient_sky[1],
                env.ambient_sky[2],
                env.ambient_intensity,
            ],
            ambient_gnd: [
                env.ambient_ground[0],
                env.ambient_ground[1],
                env.ambient_ground[2],
                f32::from(env.fog_mode as u8),
            ],
            fog_color: [
                env.fog_color[0],
                env.fog_color[1],
                env.fog_color[2],
                env.fog_density,
            ],
            fog_params: [
                env.fog_near,
                env.fog_far,
                env.fog_height_falloff,
                f32::from(env.sky_mode as u8),
            ],
            sky_color: [
                env.sky_color[0],
                env.sky_color[1],
                env.sky_color[2],
                env.exposure,
            ],
            sun_dir: [sun[0], sun[1], sun[2], f32::from(env.tonemap as u8)],
            #[cfg(feature = "extras")]
            post_params: [
                env.bloom_intensity,
                env.bloom_threshold,
                env.bloom_radius,
                env.vignette,
            ],
            #[cfg(not(feature = "extras"))]
            post_params: [0.0; 4],
            #[cfg(feature = "extras")]
            post_extra: [
                env.chromatic_aberration,
                f32::from(opts.hdr_rt),
                env.shadow_softness,
                f32::from(env.fxaa),
            ],
            #[cfg(not(feature = "extras"))]
            post_extra: [0.0, 0.0, env.shadow_softness, 0.0],
            #[cfg(feature = "extras")]
            ssao_dof: [
                env.ssao_intensity,
                env.ssao_radius,
                env.dof_focus,
                env.dof_aperture,
            ],
            #[cfg(not(feature = "extras"))]
            ssao_dof: [0.0; 4],
            #[cfg(feature = "extras")]
            grade_dof: [
                env.dof_max_blur,
                env.saturation,
                env.contrast,
                env.temperature,
            ],
            #[cfg(not(feature = "extras"))]
            grade_dof: [0.0; 4],
            hdr_env_params: [
                hdr_mode,
                env.hdr_env_intensity,
                env.hdr_env_rotation,
                pmrem_mips,
            ],
            clip_planes,
            clip_shadow: [clip_count, inv_shadow_size, spot_shadow_idx, shadow_mode],
            point_shadow_pos,
            point_shadow_cfg: [
                point_range,
                env.ssr_intensity,
                env.ssr_max_steps as f32,
                inv_point_dim,
            ],
            csm_splits: [
                opts.csm_splits[0],
                opts.csm_splits[1],
                opts.csm_splits[2],
                has_pmrem,
            ],
            csm_vp: opts.csm_vp,
            sh9,
        }
    }
}

struct GlProgram {
    handle: WebGlProgram,
    id: u32,
    #[cfg(feature = "extras")]
    inv_vp_id: u32,
    #[cfg(feature = "extras")]
    texel_id: u32,
    cam_right_id: u32,
    cam_up_id: u32,
    #[cfg(feature = "extras")]
    time_id: u32,
    #[cfg(feature = "extras")]
    hemi_sign_id: u32,
    #[cfg(feature = "extras")]
    splat_view_id: u32,
    #[cfg(feature = "extras")]
    splat_proj_id: u32,
    morph_pairs_id: u32,
    morph_info_id: u32,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum ActiveProgram {
    Builtin(ProgramKind),
    BuiltinSpec(ProgramKind, u8),
    #[cfg(feature = "extras")]
    Custom(u64),
    #[cfg(feature = "extras")]
    CustomPost(u64),
    Raw(u64),
}

const fn gl_blend_factor(factor: BlendFactor) -> u32 {
    match factor {
        BlendFactor::Zero => GL::ZERO,
        BlendFactor::One => GL::ONE,
        BlendFactor::SrcColor => GL::SRC_COLOR,
        BlendFactor::OneMinusSrcColor => GL::ONE_MINUS_SRC_COLOR,
        BlendFactor::SrcAlpha => GL::SRC_ALPHA,
        BlendFactor::OneMinusSrcAlpha => GL::ONE_MINUS_SRC_ALPHA,
        BlendFactor::DstAlpha => GL::DST_ALPHA,
        BlendFactor::OneMinusDstAlpha => GL::ONE_MINUS_DST_ALPHA,
        BlendFactor::DstColor => GL::DST_COLOR,
        BlendFactor::OneMinusDstColor => GL::ONE_MINUS_DST_COLOR,
    }
}

const fn gl_blend_op(op: BlendOp) -> u32 {
    match op {
        BlendOp::Add => GL::FUNC_ADD,
        BlendOp::Subtract => GL::FUNC_SUBTRACT,
        BlendOp::ReverseSubtract => GL::FUNC_REVERSE_SUBTRACT,
        BlendOp::Min => GL::MIN,
        BlendOp::Max => GL::MAX,
    }
}

const fn gl_depth_func(func: DepthFunc) -> u32 {
    match func {
        DepthFunc::Less => GL::LESS,
        DepthFunc::LessEqual => GL::LEQUAL,
        DepthFunc::Greater => GL::GREATER,
        DepthFunc::GreaterEqual => GL::GEQUAL,
        DepthFunc::Equal => GL::EQUAL,
        DepthFunc::NotEqual => GL::NOTEQUAL,
        DepthFunc::Always => GL::ALWAYS,
        DepthFunc::Never => GL::NEVER,
    }
}

struct GlState {
    cmd: GlCmdBuf,
    tag_to_id: Vec<u32>,
    next_tag: u64,
    program: Option<ActiveProgram>,
    vao: u64,
    flags: u8,
    cull_face: u32,
    blend_func: (u32, u32, u32, u32),
    blend_eq: (u32, u32),
    depth_func: DepthFunc,
    stencil_state: Option<StencilState>,
    poly_offset: [f32; 2],
    active_unit: u32,
    tex_tags: [u64; TEX_UNITS],
    tex3d_tags: [u64; TEX_UNITS],
    mat_ubo: u64,
    joint_ubo: (u64, u32),
}

impl GlState {
    fn new(gl: &GL) -> Self {
        Self {
            cmd: GlCmdBuf::new(gl),
            tag_to_id: Vec::with_capacity(256),
            next_tag: 1,
            program: None,
            vao: 0,
            flags: FLAG_DEPTH_WRITE | FLAG_COLOR_WRITE,
            cull_face: GL::BACK,
            blend_func: (
                GL::SRC_ALPHA,
                GL::ONE_MINUS_SRC_ALPHA,
                GL::ONE,
                GL::ONE_MINUS_SRC_ALPHA,
            ),
            blend_eq: (GL::FUNC_ADD, GL::FUNC_ADD),
            depth_func: DepthFunc::LessEqual,
            stencil_state: None,
            poly_offset: [0.0, 0.0],
            active_unit: 0,
            tex_tags: [0; TEX_UNITS],
            tex3d_tags: [0; TEX_UNITS],
            mat_ubo: 0,
            joint_ubo: (0, 0),
        }
    }

    #[inline]
    fn flush(&mut self) {
        self.cmd.flush();
    }

    #[inline]
    fn flush_active_unit(&mut self) -> usize {
        self.cmd.flush();
        self.active_unit as usize
    }

    #[inline]
    fn reg_obj(&self, obj: &JsValue) -> u32 {
        self.cmd.reg(obj)
    }

    #[inline]
    fn reg_opt_loc(&self, loc: Option<&WebGlUniformLocation>) -> u32 {
        loc.map_or(0, |l| self.cmd.reg(l.as_ref()))
    }

    #[inline]
    fn ensure_id(&mut self, tag: u64, obj: &JsValue) -> u32 {
        if tag == 0 {
            return 0;
        }
        let Ok(idx) = usize::try_from(tag) else {
            return 0;
        };
        if idx >= self.tag_to_id.len() {
            self.tag_to_id.resize(idx + 1, 0);
        }
        let existing = self.tag_to_id[idx];
        if existing != 0 {
            return existing;
        }
        let id = self.cmd.reg(obj);
        self.tag_to_id[idx] = id;
        id
    }

    fn alloc_tag(&mut self) -> u64 {
        let tag = self.next_tag;
        self.next_tag = self.next_tag.wrapping_add(1);
        if self.next_tag == 0 || self.next_tag == u64::MAX {
            self.next_tag = 1;
        }
        tag
    }

    fn invalidate_scene_bindings(&mut self) {
        self.vao = 0;
        self.tex_tags = [u64::MAX; TEX_UNITS];
        self.tex3d_tags = [u64::MAX; TEX_UNITS];
        self.mat_ubo = 0;
        self.joint_ubo = (0, 0);
    }

    fn unbind_texture_tag(&mut self, _gl: &GL, tag: u64) {
        if tag == 0 {
            return;
        }
        for unit in 0..TEX_UNITS {
            if self.tex_tags[unit] == tag {
                let u = usize_u32(unit);
                self.cmd.bind_tex_2d(u, 0);
                self.active_unit = u;
                self.tex_tags[unit] = 0;
            }
        }
    }

    fn unbind_vao(&mut self, _gl: &GL) {
        if self.vao != 0 {
            self.cmd.bind_vao(0);
            self.vao = 0;
        }
    }

    fn bind_vao(&mut self, _gl: &GL, tag: u64, vao: &WebGlVertexArrayObject) {
        if self.vao != tag {
            let id = self.ensure_id(tag, vao.as_ref());
            self.cmd.bind_vao(id);
            self.vao = tag;
        }
    }

    fn set_cull_mode(&mut self, _gl: &GL, mode: CullMode, front_handed: bool) {
        let effective = if front_handed {
            mode
        } else {
            match mode {
                CullMode::Back => CullMode::Front,
                CullMode::Front => CullMode::Back,
                CullMode::None => CullMode::None,
            }
        };
        match effective {
            CullMode::None => {
                if (self.flags & FLAG_CULL) != 0 {
                    self.cmd.disable(GL::CULL_FACE);
                    self.flags &= !FLAG_CULL;
                }
            }
            CullMode::Back | CullMode::Front => {
                let target_face = if effective == CullMode::Back {
                    GL::BACK
                } else {
                    GL::FRONT
                };
                if (self.flags & FLAG_CULL) == 0 {
                    self.cmd.enable(GL::CULL_FACE);
                    self.flags |= FLAG_CULL;
                }
                if self.cull_face != target_face {
                    self.cmd.cull_face(target_face);
                    self.cull_face = target_face;
                }
            }
        }
    }

    fn set_cull(&mut self, gl: &GL, enabled: bool) {
        self.set_cull_mode(
            gl,
            if enabled {
                CullMode::Back
            } else {
                CullMode::None
            },
            true,
        );
    }

    fn set_depth_test(&mut self, _gl: &GL, enabled: bool) {
        let cur = (self.flags & FLAG_DEPTH_TEST) != 0;
        if cur != enabled {
            if enabled {
                self.cmd.enable(GL::DEPTH_TEST);
                self.flags |= FLAG_DEPTH_TEST;
            } else {
                self.cmd.disable(GL::DEPTH_TEST);
                self.flags &= !FLAG_DEPTH_TEST;
            }
        }
    }

    fn set_depth_write(&mut self, _gl: &GL, enabled: bool) {
        let cur = (self.flags & FLAG_DEPTH_WRITE) != 0;
        if cur != enabled {
            self.cmd.depth_mask(enabled);
            if enabled {
                self.flags |= FLAG_DEPTH_WRITE;
            } else {
                self.flags &= !FLAG_DEPTH_WRITE;
            }
        }
    }

    fn set_depth_func(&mut self, _gl: &GL, func: DepthFunc) {
        if self.depth_func != func {
            self.cmd.depth_func(gl_depth_func(func));
            self.depth_func = func;
        }
    }

    fn set_blend_mode(&mut self, _gl: &GL, mode: BlendMode) {
        let (func, eq) = match mode {
            BlendMode::Opaque => {
                if (self.flags & FLAG_BLEND) != 0 {
                    self.cmd.disable(GL::BLEND);
                    self.flags &= !FLAG_BLEND;
                }
                return;
            }
            BlendMode::Alpha => (
                (
                    GL::SRC_ALPHA,
                    GL::ONE_MINUS_SRC_ALPHA,
                    GL::ONE,
                    GL::ONE_MINUS_SRC_ALPHA,
                ),
                (GL::FUNC_ADD, GL::FUNC_ADD),
            ),
            BlendMode::Additive => (
                (GL::SRC_ALPHA, GL::ONE, GL::ONE, GL::ONE_MINUS_SRC_ALPHA),
                (GL::FUNC_ADD, GL::FUNC_ADD),
            ),
            BlendMode::Multiply => (
                (GL::DST_COLOR, GL::ONE_MINUS_SRC_ALPHA, GL::ZERO, GL::ONE),
                (GL::FUNC_ADD, GL::FUNC_ADD),
            ),
            BlendMode::PremultipliedAlpha => (
                (
                    GL::ONE,
                    GL::ONE_MINUS_SRC_ALPHA,
                    GL::ONE,
                    GL::ONE_MINUS_SRC_ALPHA,
                ),
                (GL::FUNC_ADD, GL::FUNC_ADD),
            ),
            BlendMode::Custom(cb) => (
                (
                    gl_blend_factor(cb.src_rgb),
                    gl_blend_factor(cb.dst_rgb),
                    gl_blend_factor(cb.src_alpha),
                    gl_blend_factor(cb.dst_alpha),
                ),
                (gl_blend_op(cb.op_rgb), gl_blend_op(cb.op_alpha)),
            ),
        };
        if (self.flags & FLAG_BLEND) == 0 {
            self.cmd.enable(GL::BLEND);
            self.flags |= FLAG_BLEND;
        }
        if self.blend_func != func {
            self.cmd.blend_func_separate(func.0, func.1, func.2, func.3);
            self.blend_func = func;
        }
        if self.blend_eq != eq {
            self.cmd.blend_equation_separate(eq.0, eq.1);
            self.blend_eq = eq;
        }
    }

    fn set_polygon_offset_params(&mut self, _gl: &GL, offset: Option<[f32; 2]>) {
        match offset {
            Some([factor, units]) => {
                if (self.flags & FLAG_POLY_OFFSET) == 0 {
                    self.cmd.enable(GL::POLYGON_OFFSET_FILL);
                    self.flags |= FLAG_POLY_OFFSET;
                }
                if self.poly_offset[0].to_bits() != factor.to_bits()
                    || self.poly_offset[1].to_bits() != units.to_bits()
                {
                    self.cmd.polygon_offset(factor, units);
                    self.poly_offset = [factor, units];
                }
            }
            None => {
                if (self.flags & FLAG_POLY_OFFSET) != 0 {
                    self.cmd.disable(GL::POLYGON_OFFSET_FILL);
                    self.flags &= !FLAG_POLY_OFFSET;
                }
            }
        }
    }

    fn set_poly_offset(&mut self, gl: &GL, enabled: bool) {
        self.set_polygon_offset_params(gl, enabled.then_some([2.5, 4.0]));
    }

    fn set_color_write(&mut self, _gl: &GL, enabled: bool) {
        let cur = (self.flags & FLAG_COLOR_WRITE) != 0;
        if cur != enabled {
            self.cmd.color_mask(enabled);
            if enabled {
                self.flags |= FLAG_COLOR_WRITE;
            } else {
                self.flags &= !FLAG_COLOR_WRITE;
            }
        }
    }

    fn set_stencil(&mut self, _gl: &GL, state: Option<StencilState>) {
        match state {
            Some(st) => {
                if (self.flags & FLAG_STENCIL) == 0 {
                    self.cmd.enable(GL::STENCIL_TEST);
                    self.flags |= FLAG_STENCIL;
                }
                if self.stencil_state != Some(st) {
                    self.cmd.stencil_state(
                        gl_stencil_func(st.func),
                        st.reference,
                        st.read_mask,
                        st.write_mask,
                        gl_stencil_op(st.fail_op),
                        gl_stencil_op(st.zfail_op),
                        gl_stencil_op(st.zpass_op),
                    );
                    self.stencil_state = Some(st);
                }
            }
            None => {
                if (self.flags & FLAG_STENCIL) != 0 {
                    self.cmd.disable(GL::STENCIL_TEST);
                    self.flags &= !FLAG_STENCIL;
                }
            }
        }
    }

    fn set_alpha_to_coverage(&mut self, _gl: &GL, enabled: bool) {
        let cur = (self.flags & FLAG_ALPHA_TO_COVERAGE) != 0;
        if cur != enabled {
            if enabled {
                self.cmd.enable(GL::SAMPLE_ALPHA_TO_COVERAGE);
                self.flags |= FLAG_ALPHA_TO_COVERAGE;
            } else {
                self.cmd.disable(GL::SAMPLE_ALPHA_TO_COVERAGE);
                self.flags &= !FLAG_ALPHA_TO_COVERAGE;
            }
        }
    }

    fn restore_default_pipeline_state(&mut self, gl: &GL) {
        self.set_cull_mode(gl, CullMode::None, true);
        self.set_blend_mode(gl, BlendMode::Opaque);
        self.set_depth_test(gl, true);
        self.set_depth_write(gl, true);
        self.set_depth_func(gl, DepthFunc::LessEqual);
        self.set_color_write(gl, true);
        self.set_alpha_to_coverage(gl, false);
        self.set_stencil(gl, None);
        self.set_polygon_offset_params(gl, None);
    }

    fn activate_unit(&mut self, gl: &GL, unit: u32) {
        self.cmd.flush();
        if self.active_unit != unit {
            gl.active_texture(GL::TEXTURE0 + unit);
            self.active_unit = unit;
        }
    }

    fn bind_texture(&mut self, _gl: &GL, unit: u32, tag: u64, texture: Option<&WebGlTexture>) {
        let slot = unit as usize;
        if self.tex_tags[slot] == tag {
            return;
        }
        let id = match texture {
            Some(tex) => self.ensure_id(tag, tex.as_ref()),
            None => 0,
        };
        self.cmd.bind_tex_2d(unit, id);
        self.active_unit = unit;
        self.tex_tags[slot] = tag;
    }

    fn bind_texture_3d(&mut self, _gl: &GL, unit: u32, tag: u64, texture: Option<&WebGlTexture>) {
        let slot = unit as usize;
        if self.tex3d_tags[slot] == tag {
            return;
        }
        let id = match texture {
            Some(tex) => self.ensure_id(tag, tex.as_ref()),
            None => 0,
        };
        self.cmd.bind_tex_3d(unit, id);
        self.active_unit = unit;
        self.tex3d_tags[slot] = tag;
    }

    fn bind_material_ubo(&mut self, _gl: &GL, tag: u64, buffer: &WebGlBuffer) {
        if self.mat_ubo != tag {
            let id = self.ensure_id(tag, buffer.as_ref());
            self.cmd
                .bind_buffer_base(GL::UNIFORM_BUFFER, UBO_MATERIAL, id);
            self.mat_ubo = tag;
        }
    }

    fn bind_joint_ubo_range(
        &mut self,
        _gl: &GL,
        tag: u64,
        buffer: &WebGlBuffer,
        offset: u32,
        size: u32,
    ) {
        let key = (tag, offset);
        if self.joint_ubo != key {
            let id = self.ensure_id(tag, buffer.as_ref());
            self.cmd
                .bind_buffer_range(GL::UNIFORM_BUFFER, UBO_JOINTS, id, offset, size);
            self.joint_ubo = key;
        }
    }
}

fn compile_shader(gl: &GL, stage: u32, source: &str) -> Result<WebGlShader> {
    let shader = gl
        .create_shader(stage)
        .context("failed to allocate WebGL shader")?;
    gl.shader_source(&shader, source);
    gl.compile_shader(&shader);
    let ok = gl
        .get_shader_parameter(&shader, GL::COMPILE_STATUS)
        .as_bool()
        .unwrap_or(false);
    if !ok {
        let log = gl.get_shader_info_log(&shader).unwrap_or_default();
        gl.delete_shader(Some(&shader));
        return Err(crate::mini_json::json_err(
            "WebGL shader compile error: ",
            &log,
        ));
    }
    Ok(shader)
}

fn finalize_linked_program(
    gl: &GL,
    program: WebGlProgram,
    active: ActiveProgram,
    state: &mut GlState,
) -> GlProgram {
    for (block, binding) in [
        ("FrameBlock", UBO_FRAME),
        ("MaterialBlock", UBO_MATERIAL),
        ("JointBlock", UBO_JOINTS),
        ("LightsBlock", UBO_LIGHTS),
    ] {
        let index = gl.get_uniform_block_index(&program, block);
        if index != GL::INVALID_INDEX {
            gl.uniform_block_binding(&program, index, binding);
        }
    }

    state.flush();
    gl.use_program(Some(&program));
    state.program = Some(active);
    for (name, unit) in [
        ("u_base_map", gl_i32(UNIT_BASE)),
        ("u_normal_map", gl_i32(UNIT_NORMAL)),
        ("u_mr_map", gl_i32(UNIT_MR)),
        ("u_emissive_map", gl_i32(UNIT_EMISSIVE)),
        ("u_shadow_map", gl_i32(UNIT_SHADOW)),
        ("u_bone_tex", gl_i32(UNIT_BONES)),
        #[cfg(feature = "extras")]
        ("u_mega_mat_tex", gl_i32(UNIT_BONES)),
        ("u_occlusion_map", gl_i32(UNIT_OCCLUSION)),
        ("u_scene", gl_i32(UNIT_SCENE)),
        #[cfg(feature = "extras")]
        ("u_bloom", gl_i32(UNIT_BLOOM)),
        ("u_depth", gl_i32(UNIT_DEPTH)),
        ("u_env_map", gl_i32(UNIT_ENV)),
        ("u_refraction_map", gl_i32(UNIT_REFRACTION)),
        ("u_light_tex", gl_i32(UNIT_LIGHT_TEX)),
        ("u_tile_grid", gl_i32(UNIT_TILE_GRID)),
        #[cfg(feature = "extras")]
        ("u_point_shadow_map", gl_i32(UNIT_POINT_SHADOW)),
        ("u_morph_tex", gl_i32(UNIT_MORPH)),
    ] {
        if let Some(loc) = gl.get_uniform_location(&program, name) {
            gl.uniform1i(Some(&loc), unit);
        }
    }

    let id = state.reg_obj(program.as_ref());
    #[cfg(feature = "extras")]
    let inv_vp_id = state.reg_opt_loc(gl.get_uniform_location(&program, "u_inv_vp").as_ref());
    #[cfg(feature = "extras")]
    let texel_id = state.reg_opt_loc(gl.get_uniform_location(&program, "u_texel").as_ref());
    let cam_right_id = state.reg_opt_loc(gl.get_uniform_location(&program, "u_cam_right").as_ref());
    let cam_up_id = state.reg_opt_loc(gl.get_uniform_location(&program, "u_cam_up").as_ref());
    #[cfg(feature = "extras")]
    let time_id = state.reg_opt_loc(gl.get_uniform_location(&program, "u_time").as_ref());
    #[cfg(feature = "extras")]
    let hemi_sign_id = state.reg_opt_loc(gl.get_uniform_location(&program, "u_hemi_sign").as_ref());
    #[cfg(feature = "extras")]
    let splat_view_id =
        state.reg_opt_loc(gl.get_uniform_location(&program, "u_splat_view").as_ref());
    #[cfg(feature = "extras")]
    let splat_proj_id =
        state.reg_opt_loc(gl.get_uniform_location(&program, "u_splat_proj").as_ref());
    let morph_pairs_loc = gl
        .get_uniform_location(&program, "u_morph_pairs")
        .or_else(|| gl.get_uniform_location(&program, "u_morph_pairs[0]"));
    let morph_pairs_id = state.reg_opt_loc(morph_pairs_loc.as_ref());
    let morph_info_id =
        state.reg_opt_loc(gl.get_uniform_location(&program, "u_morph_info").as_ref());

    GlProgram {
        handle: program,
        id,
        #[cfg(feature = "extras")]
        inv_vp_id,
        #[cfg(feature = "extras")]
        texel_id,
        cam_right_id,
        cam_up_id,
        #[cfg(feature = "extras")]
        time_id,
        #[cfg(feature = "extras")]
        hemi_sign_id,
        #[cfg(feature = "extras")]
        splat_view_id,
        #[cfg(feature = "extras")]
        splat_proj_id,
        morph_pairs_id,
        morph_info_id,
    }
}

fn link_program_sources(
    gl: &GL,
    vs_src: &str,
    fs_src: &str,
    active: ActiveProgram,
    state: &mut GlState,
) -> Result<GlProgram> {
    let vs = compile_shader(gl, GL::VERTEX_SHADER, vs_src)?;
    let fs = match compile_shader(gl, GL::FRAGMENT_SHADER, fs_src) {
        Ok(shader) => shader,
        Err(err) => {
            gl.delete_shader(Some(&vs));
            return Err(err);
        }
    };
    let program = gl
        .create_program()
        .context("failed to allocate WebGL program")?;
    gl.attach_shader(&program, &vs);
    gl.attach_shader(&program, &fs);
    gl.link_program(&program);
    gl.delete_shader(Some(&vs));
    gl.delete_shader(Some(&fs));
    let ok = gl
        .get_program_parameter(&program, GL::LINK_STATUS)
        .as_bool()
        .unwrap_or(false);
    if !ok {
        let log = gl.get_program_info_log(&program).unwrap_or_default();
        gl.delete_program(Some(&program));
        return Err(crate::mini_json::json_err(
            "WebGL program link error: ",
            &log,
        ));
    }

    Ok(finalize_linked_program(gl, program, active, state))
}

fn collect_graph_overrides(
    cmds: &[RenderGraphCommand],
    out: &mut Vec<usize>,
    limit: usize,
    has_preserved_depth: &mut bool,
) {
    for cmd in cmds {
        match cmd {
            RenderGraphCommand::RenderPass(desc) => {
                if desc.clear_depth.is_none() {
                    *has_preserved_depth = true;
                }
                if let Some(m) = desc.override_material
                    && m < limit
                    && !out.contains(&m)
                {
                    out.push(m);
                }
            }
            RenderGraphCommand::Execute { commands }
            | RenderGraphCommand::DefineGraph { commands, .. } => {
                collect_graph_overrides(commands, out, limit, has_preserved_depth);
            }
            _ => {}
        }
    }
}

fn link_program(gl: &GL, kind: ProgramKind, state: &mut GlState) -> Result<GlProgram> {
    let (vs_src, fs_src) = kind.sources();
    link_program_sources(gl, &vs_src, &fs_src, ActiveProgram::Builtin(kind), state)
}

/// Compile and link a batch of built-in programs back-to-back before querying `LINK_STATUS`,
/// letting the driver/ANGLE compile all shaders in parallel across worker threads instead of
/// stalling once per shader stage.
fn link_programs_batch(
    gl: &GL,
    kinds: &[ProgramKind],
    programs: &mut [Option<GlProgram>; ProgramKind::COUNT],
    state: &mut GlState,
) -> Result<u32> {
    let mut pending: Vec<(ProgramKind, WebGlProgram, WebGlShader, WebGlShader)> =
        Vec::with_capacity(kinds.len());
    for &kind in kinds {
        if programs[kind as usize].is_some() {
            continue;
        }
        let (vs_src, fs_src) = kind.sources();
        let vs = gl
            .create_shader(GL::VERTEX_SHADER)
            .context("failed to allocate WebGL vertex shader")?;
        gl.shader_source(&vs, &vs_src);
        gl.compile_shader(&vs);
        let fs = gl
            .create_shader(GL::FRAGMENT_SHADER)
            .context("failed to allocate WebGL fragment shader")?;
        gl.shader_source(&fs, &fs_src);
        gl.compile_shader(&fs);
        let prog = gl
            .create_program()
            .context("failed to allocate WebGL program")?;
        gl.attach_shader(&prog, &vs);
        gl.attach_shader(&prog, &fs);
        gl.link_program(&prog);
        pending.push((kind, prog, vs, fs));
    }
    let mut warmed = 0u32;
    for (kind, program, vs, fs) in pending {
        let ok = gl
            .get_program_parameter(&program, GL::LINK_STATUS)
            .as_bool()
            .unwrap_or(false);
        if !ok {
            let p_log = gl.get_program_info_log(&program).unwrap_or_default();
            let v_log = gl.get_shader_info_log(&vs).unwrap_or_default();
            let f_log = gl.get_shader_info_log(&fs).unwrap_or_default();
            gl.delete_shader(Some(&vs));
            gl.delete_shader(Some(&fs));
            gl.delete_program(Some(&program));
            let _ = (kind, v_log, f_log);
            return Err(crate::mini_json::json_err(
                "WebGL batch link error: ",
                &p_log,
            ));
        }
        gl.delete_shader(Some(&vs));
        gl.delete_shader(Some(&fs));
        programs[kind as usize] = Some(finalize_linked_program(
            gl,
            program,
            ActiveProgram::Builtin(kind),
            state,
        ));
        warmed = warmed.saturating_add(1);
    }
    Ok(warmed)
}

fn use_program(
    gl: &GL,
    programs: &mut [Option<GlProgram>; ProgramKind::COUNT],
    state: &mut GlState,
    kind: ProgramKind,
) -> Result<()> {
    let target = ActiveProgram::Builtin(kind);
    if state.program == Some(target) {
        return Ok(());
    }
    let slot = &mut programs[kind as usize];
    if let Some(prog) = slot.as_ref() {
        state.cmd.use_program(prog.id);
        state.program = Some(target);
    } else {
        let prog = link_program(gl, kind, state)?;
        *slot = Some(prog);
    }
    Ok(())
}

fn effective_spec_mask(kind: ProgramKind, spec_mask: u8) -> u8 {
    let mut eff = 0u8;
    if kind.uses_fs_main() {
        eff |= spec_mask & FS_SPEC_ALL;
    }
    if kind.uses_skin_normal() {
        eff |= spec_mask & VS_SPEC_SKIN_COFACTOR;
    }
    eff
}

fn spec_program_key(kind: ProgramKind, eff_mask: u8) -> u16 {
    ((kind as u16) << 8) | u16::from(eff_mask)
}

fn compute_spec_mask(
    mat: &Material,
    _mesh: &GlMesh,
    env: &crate::EnvironmentConfig,
    has_non_uniform_scale: bool,
) -> u8 {
    let mut mask = 0u8;
    #[cfg(feature = "extras")]
    if mat.stylized_mode != crate::STYLIZED_PBR {
        mask |= FS_SPEC_STYLIZED;
    }
    if mat.mtoon.is_some() && mat.custom_shader.is_none() {
        mask |= FS_SPEC_MTOON;
    }
    #[cfg(feature = "extras")]
    if env.lights.iter().any(|l| l.kind == LightKind::Area) {
        mask |= FS_SPEC_AREA_LIGHTS;
    }
    if env.lights.len() > 8 {
        mask |= FS_SPEC_TILE_LIGHTS;
    }
    #[cfg(feature = "extras")]
    if env.point_shadow_index.is_some() {
        mask |= FS_SPEC_POINT_SHADOW;
    }
    if has_non_uniform_scale {
        mask |= VS_SPEC_SKIN_COFACTOR;
    }
    mask
}

fn use_program_spec(
    gl: &GL,
    programs: &mut [Option<GlProgram>; ProgramKind::COUNT],
    spec_programs: &mut Vec<(u16, GlProgram, bool)>,
    state: &mut GlState,
    kind: ProgramKind,
    spec_mask: u8,
) -> Result<()> {
    if !(kind.uses_fs_main()
        || (kind.uses_skin_normal() && (spec_mask & VS_SPEC_SKIN_COFACTOR) != 0))
    {
        return use_program(gl, programs, state, kind);
    }
    let eff = effective_spec_mask(kind, spec_mask);
    let target = ActiveProgram::BuiltinSpec(kind, eff);
    if state.program == Some(target) {
        return Ok(());
    }
    let key = spec_program_key(kind, eff);
    if let Some((_, prog, _)) = spec_programs.iter().find(|(k, _, _)| *k == key) {
        state.cmd.use_program(prog.id);
        state.program = Some(target);
        return Ok(());
    }
    let (vs_src, fs_src) = kind.sources_with_spec(eff);
    let prog = link_program_sources(gl, &vs_src, &fs_src, target, state)?;
    spec_programs.push((key, prog, false));
    Ok(())
}

fn link_spec_programs_batch(
    gl: &GL,
    specs: &[(ProgramKind, u8)],
    spec_programs: &mut Vec<(u16, GlProgram, bool)>,
    state: &mut GlState,
) -> Result<u32> {
    let mut pending: Vec<(ProgramKind, u8, u16, WebGlProgram, WebGlShader, WebGlShader)> =
        Vec::with_capacity(specs.len());
    for &(kind, raw_mask) in specs {
        let eff = effective_spec_mask(kind, raw_mask);
        let key = spec_program_key(kind, eff);
        if spec_programs.iter().any(|(k, _, _)| *k == key)
            || pending.iter().any(|(_, _, k, _, _, _)| *k == key)
        {
            continue;
        }
        let (vs_src, fs_src) = kind.sources_with_spec(eff);
        let vs = gl
            .create_shader(GL::VERTEX_SHADER)
            .context("failed to allocate WebGL vertex shader")?;
        gl.shader_source(&vs, &vs_src);
        gl.compile_shader(&vs);
        let fs = gl
            .create_shader(GL::FRAGMENT_SHADER)
            .context("failed to allocate WebGL fragment shader")?;
        gl.shader_source(&fs, &fs_src);
        gl.compile_shader(&fs);
        let prog = gl
            .create_program()
            .context("failed to allocate WebGL program")?;
        gl.attach_shader(&prog, &vs);
        gl.attach_shader(&prog, &fs);
        gl.link_program(&prog);
        pending.push((kind, eff, key, prog, vs, fs));
    }
    let mut warmed = 0u32;
    for (kind, eff, key, program, vs, fs) in pending {
        let ok = gl
            .get_program_parameter(&program, GL::LINK_STATUS)
            .as_bool()
            .unwrap_or(false);
        if !ok {
            let p_log = gl.get_program_info_log(&program).unwrap_or_default();
            let v_log = gl.get_shader_info_log(&vs).unwrap_or_default();
            let f_log = gl.get_shader_info_log(&fs).unwrap_or_default();
            gl.delete_shader(Some(&vs));
            gl.delete_shader(Some(&fs));
            gl.delete_program(Some(&program));
            let _ = (kind, eff, v_log, f_log);
            return Err(crate::mini_json::json_err(
                "WebGL spec batch link error: ",
                &p_log,
            ));
        }
        gl.delete_shader(Some(&vs));
        gl.delete_shader(Some(&fs));
        let built =
            finalize_linked_program(gl, program, ActiveProgram::BuiltinSpec(kind, eff), state);
        spec_programs.push((key, built, false));
        warmed = warmed.saturating_add(1);
    }
    Ok(warmed)
}

#[inline]
fn bail_if(ok: bool, msg: &'static str) -> Result<()> {
    crate::scene::check(ok, msg)
}

#[inline(never)]
fn tex_params_2d(gl: &GL, min: u32, mag: u32, wrap_s: u32, wrap_t: u32) {
    gl.tex_parameteri(GL::TEXTURE_2D, GL::TEXTURE_MIN_FILTER, gl_i32(min));
    gl.tex_parameteri(GL::TEXTURE_2D, GL::TEXTURE_MAG_FILTER, gl_i32(mag));
    gl.tex_parameteri(GL::TEXTURE_2D, GL::TEXTURE_WRAP_S, gl_i32(wrap_s));
    gl.tex_parameteri(GL::TEXTURE_2D, GL::TEXTURE_WRAP_T, gl_i32(wrap_t));
}

#[inline(never)]
fn create_storage_2d(
    gl: &GL,
    internal_fmt: u32,
    width: i32,
    height: i32,
    state: &mut GlState,
) -> Result<(WebGlTexture, u64)> {
    let tex = gl
        .create_texture()
        .context("failed to allocate storage texture")?;
    let unit = state.flush_active_unit();
    state.tex_tags[unit] = u64::MAX;
    gl.bind_texture(GL::TEXTURE_2D, Some(&tex));
    gl.tex_storage_2d(GL::TEXTURE_2D, 1, internal_fmt, width.max(1), height.max(1));
    tex_params_2d(
        gl,
        GL::NEAREST,
        GL::NEAREST,
        GL::CLAMP_TO_EDGE,
        GL::CLAMP_TO_EDGE,
    );
    gl.bind_texture(GL::TEXTURE_2D, None);
    state.tex_tags[unit] = 0;
    Ok((tex, state.alloc_tag()))
}

fn create_rgba16f_nearest_texture(
    gl: &GL,
    width: i32,
    height: i32,
    state: &mut GlState,
) -> Result<(WebGlTexture, u64)> {
    create_storage_2d(gl, GL::RGBA16F, width, height, state)
}

fn create_rgba32f_texture(
    gl: &GL,
    width: i32,
    height: i32,
    state: &mut GlState,
) -> Result<(WebGlTexture, u64)> {
    create_storage_2d(gl, GL::RGBA32F, width, height, state)
}

fn create_tile_grid_texture(gl: &GL, state: &mut GlState) -> Result<(WebGlTexture, u64)> {
    create_storage_2d(
        gl,
        GL::RGBA32UI,
        usize_i32(GL_TILE_GRID_X),
        usize_i32(GL_TILE_GRID_Y),
        state,
    )
}

#[inline(never)]
fn take_or_alloc_solid_ibo(
    gl: &GL,
    slot: &mut Option<std::rc::Rc<WebGlBuffer>>,
) -> Result<std::rc::Rc<WebGlBuffer>> {
    match slot.take() {
        Some(existing) if std::rc::Rc::strong_count(&existing) == 1 => Ok(existing),
        _ => Ok(std::rc::Rc::new(
            gl.create_buffer()
                .context("failed to allocate solid index buffer")?,
        )),
    }
}

#[inline(never)]
fn create_buffer_data(gl: &GL, target: u32, data: &[u8], usage: u32) -> Result<WebGlBuffer> {
    let buffer = gl
        .create_buffer()
        .context("failed to allocate WebGL buffer")?;
    gl.bind_buffer(target, Some(&buffer));
    gl.buffer_data_with_u8_array(target, data, usage);
    Ok(buffer)
}

#[inline(never)]
fn create_buffer_sized(gl: &GL, target: u32, byte_len: usize, usage: u32) -> Result<WebGlBuffer> {
    let buffer = gl
        .create_buffer()
        .context("failed to allocate WebGL buffer")?;
    gl.bind_buffer(target, Some(&buffer));
    gl.buffer_data_with_i32(target, usize_i32(byte_len.max(16)), usage);
    Ok(buffer)
}

#[inline(never)]
fn upload_index_data(gl: &GL, buffer: &WebGlBuffer, indices: &[u32], vertex_count: usize) -> u32 {
    gl.bind_buffer(GL::ELEMENT_ARRAY_BUFFER, Some(buffer));
    if compact_indices(vertex_count) {
        let compact: Vec<u16> = indices
            .iter()
            .map(|&i| u16::try_from(i).expect("validated index fits in u16"))
            .collect();
        gl.buffer_data_with_u8_array(
            GL::ELEMENT_ARRAY_BUFFER,
            bytemuck::cast_slice(&compact),
            GL::STATIC_DRAW,
        );
        GL::UNSIGNED_SHORT
    } else {
        gl.buffer_data_with_u8_array(
            GL::ELEMENT_ARRAY_BUFFER,
            bytemuck::cast_slice(indices),
            GL::STATIC_DRAW,
        );
        GL::UNSIGNED_INT
    }
}

#[inline(never)]
fn attrib_f32(gl: &GL, loc: u32, size: i32, stride: i32, offset: i32, div: Option<u32>) {
    gl.enable_vertex_attrib_array(loc);
    gl.vertex_attrib_pointer_with_i32(loc, size, GL::FLOAT, false, stride, offset);
    if let Some(d) = div {
        gl.vertex_attrib_divisor(loc, d);
    }
}

#[inline(never)]
fn set_inst_mat_attribs(
    gl: &GL,
    vbo: &WebGlBuffer,
    start: u32,
    stride: i32,
    cols: u32,
    enable: bool,
) {
    let base = start.cast_signed().wrapping_mul(stride);
    gl.bind_buffer(GL::ARRAY_BUFFER, Some(vbo));
    for col in 0..cols {
        let loc = 4 + col;
        let offset = base + gl_i32(col * 16);
        if enable {
            attrib_f32(gl, loc, 4, stride, offset, Some(1));
        } else {
            gl.vertex_attrib_pointer_with_i32(loc, 4, GL::FLOAT, false, stride, offset);
        }
    }
}

fn update_pose_attrib_offsets(gl: &GL, poses_vbo: &WebGlBuffer, pose_start: u32) {
    set_inst_mat_attribs(
        gl,
        poses_vbo,
        pose_start,
        usize_i32(size_of::<Pose>()),
        7,
        false,
    );
}

fn configure_pose_attribs(gl: &GL, poses_vbo: &WebGlBuffer, pose_start: u32) {
    set_inst_mat_attribs(
        gl,
        poses_vbo,
        pose_start,
        usize_i32(size_of::<Pose>()),
        7,
        true,
    );
}

#[cfg(feature = "extras")]
fn update_model_attrib_offsets(gl: &GL, models_vbo: &WebGlBuffer, model_start: u32) {
    set_inst_mat_attribs(
        gl,
        models_vbo,
        model_start,
        usize_i32(size_of::<Mat4>()),
        4,
        false,
    );
}

#[cfg(feature = "extras")]
fn configure_model_attribs(gl: &GL, models_vbo: &WebGlBuffer, model_start: u32) {
    set_inst_mat_attribs(
        gl,
        models_vbo,
        model_start,
        usize_i32(size_of::<Mat4>()),
        4,
        true,
    );
}

#[inline(never)]
fn bind_vertex_attribs(gl: &GL, vbo: &WebGlBuffer, dyn_pn_vbo: Option<&WebGlBuffer>) {
    let stride = usize_i32(size_of::<Vertex>());
    let (pn_buf, pn_stride) = match dyn_pn_vbo {
        Some(pn) => (pn, 24),
        None => (vbo, stride),
    };
    gl.bind_buffer(GL::ARRAY_BUFFER, Some(pn_buf));
    attrib_f32(gl, 0, 3, pn_stride, 0, None);
    attrib_f32(gl, 1, 3, pn_stride, 12, None);
    if dyn_pn_vbo.is_some() {
        gl.bind_buffer(GL::ARRAY_BUFFER, Some(vbo));
    }
    attrib_f32(gl, 2, 2, stride, 24, None);
    attrib_f32(gl, 3, 4, stride, 32, None);
}

#[cfg(feature = "extras")]
#[inline(never)]
fn bind_compact_vertex_attribs(gl: &GL, vbo: &WebGlBuffer, dyn_pn_vbo: Option<&WebGlBuffer>) {
    let stride = usize_i32(size_of::<Vertex>());
    let (pn_buf, pn_stride) = match dyn_pn_vbo {
        Some(pn) => (pn, 24),
        None => (vbo, stride),
    };
    gl.bind_buffer(GL::ARRAY_BUFFER, Some(pn_buf));
    attrib_f32(gl, 0, 3, pn_stride, 0, None);
    if dyn_pn_vbo.is_some() {
        gl.bind_buffer(GL::ARRAY_BUFFER, Some(vbo));
    }
    attrib_f32(gl, 2, 2, stride, 24, None);
}

fn bind_skin_attribs(gl: &GL, packed_vbo: &WebGlBuffer, vertex_byte_offset: i32) {
    let stride = usize_i32(size_of::<CompactSkinVertex>());
    gl.bind_buffer(GL::ARRAY_BUFFER, Some(packed_vbo));
    gl.enable_vertex_attrib_array(11);
    gl.vertex_attrib_i_pointer_with_i32(11, 4, GL::UNSIGNED_BYTE, stride, vertex_byte_offset + 20);
    gl.enable_vertex_attrib_array(12);
    gl.vertex_attrib_pointer_with_i32(
        12,
        4,
        GL::UNSIGNED_SHORT,
        true,
        stride,
        vertex_byte_offset + 24,
    );
}

#[inline(never)]
fn bind_custom_vertex_attrs(
    gl: &GL,
    vbos: &[Option<WebGlBuffer>; MAX_CUSTOM_VERTEX_ATTRS],
    divisors: &[u32; MAX_CUSTOM_VERTEX_ATTRS],
    is_skinned: bool,
) {
    for (slot, maybe_buf) in vbos.iter().enumerate() {
        if slot == 3 && is_skinned {
            continue;
        }
        if let Some(buf) = maybe_buf {
            let loc = CUSTOM_ATTR_LOCS[slot];
            gl.bind_buffer(GL::ARRAY_BUFFER, Some(buf));
            attrib_f32(gl, loc, 4, 16, 0, Some(divisors[slot]));
        }
    }
}

fn upload_custom_attr_buffer(
    gl: &GL,
    data: &[[f32; 4]],
    reorder: Option<&[usize]>,
) -> Result<WebGlBuffer> {
    if let Some(map) = reorder
        && !map.is_empty()
    {
        let mut reordered = Vec::with_capacity(map.len());
        for &old_idx in map {
            reordered.push(data[old_idx]);
        }
        return create_buffer_data(
            gl,
            GL::ARRAY_BUFFER,
            bytemuck::cast_slice(&reordered),
            GL::DYNAMIC_DRAW,
        );
    }
    create_buffer_data(
        gl,
        GL::ARRAY_BUFFER,
        bytemuck::cast_slice(data),
        GL::DYNAMIC_DRAW,
    )
}

struct CachedVao {
    vao: WebGlVertexArrayObject,
    tag: u64,
    offset: u32,
}

impl CachedVao {
    fn destroy(&self, gl: &GL) {
        gl.delete_vertex_array(Some(&self.vao));
    }
}

const MAX_CACHED_VAOS_PER_MESH: usize = 64;

#[allow(clippy::struct_excessive_bools)]
struct GlMesh {
    vbo: Option<std::rc::Rc<WebGlBuffer>>,
    /// Optional 24 B/vert (`[px, py, pz, nx, ny, nz]`) split dynamic VBO for 120 Hz cloth/ribbons.
    dyn_pn_vbo: Option<WebGlBuffer>,
    dyn_pn_vbo_id: u32,
    shared_from: Option<usize>,
    solid_ibo: Option<std::rc::Rc<WebGlBuffer>>,
    #[cfg(feature = "extras")]
    wire_ibo: Option<WebGlBuffer>,
    custom_attr_vbos: [Option<WebGlBuffer>; MAX_CUSTOM_VERTEX_ATTRS],
    custom_attr_divisors: [u32; MAX_CUSTOM_VERTEX_ATTRS],
    custom_attr_caps: [usize; MAX_CUSTOM_VERTEX_ATTRS],
    solid_pose_vaos: Vec<CachedVao>,
    #[cfg(feature = "extras")]
    solid_model_vaos: Vec<CachedVao>,
    #[cfg(feature = "extras")]
    wire_vaos: Vec<CachedVao>,
    index_type: u32,
    count: i32,
    draw_start: usize,
    draw_count: i32,
    /// Body-only index count for `VrmFirstPersonMode::Auto` partitioned meshes so first-person
    /// passes (`FIRST_PERSON_LAYER` without `THIRD_PERSON_LAYER`) clip head triangles in 1 draw.
    fp_body_draw_count: Option<i32>,
    white: bool,
    has_normals: bool,
    #[cfg(feature = "extras")]
    reordered: bool,
    dynamic_vbo: bool,
}

impl GlMesh {
    #[allow(clippy::unused_self)]
    const fn is_reordered(&self) -> bool {
        #[cfg(feature = "extras")]
        {
            self.reordered
        }
        #[cfg(not(feature = "extras"))]
        {
            false
        }
    }

    #[inline(never)]
    fn new(
        gl: &GL,
        geometry: &Geometry,
        custom_attrs: Option<&[CustomVertexAttr]>,
        defer_gpu_buffers: bool,
        state: &mut GlState,
    ) -> Result<Self> {
        let mut custom_attr_vbos: [Option<WebGlBuffer>; MAX_CUSTOM_VERTEX_ATTRS] =
            [const { None }; MAX_CUSTOM_VERTEX_ATTRS];
        let mut custom_attr_divisors = [0u32; MAX_CUSTOM_VERTEX_ATTRS];
        let mut custom_attr_caps = [0usize; MAX_CUSTOM_VERTEX_ATTRS];
        let (vbo, solid_ibo, index_type) = if defer_gpu_buffers {
            let idx_type = if compact_indices(geometry.vertices.len()) {
                GL::UNSIGNED_SHORT
            } else {
                GL::UNSIGNED_INT
            };
            (None, None, idx_type)
        } else {
            state.unbind_vao(gl);
            state.flush();
            let vertex_buf = create_buffer_data(
                gl,
                GL::ARRAY_BUFFER,
                bytemuck::cast_slice(&geometry.vertices),
                GL::STATIC_DRAW,
            )?;
            let index_buf = match gl
                .create_buffer()
                .context("failed to allocate solid index buffer")
            {
                Ok(buf) => buf,
                Err(err) => {
                    gl.delete_buffer(Some(&vertex_buf));
                    return Err(err);
                }
            };
            let idx_type =
                upload_index_data(gl, &index_buf, &geometry.indices, geometry.vertices.len());
            if let Some(attrs) = custom_attrs {
                for (slot, attr) in attrs.iter().take(MAX_CUSTOM_VERTEX_ATTRS).enumerate() {
                    match upload_custom_attr_buffer(gl, &attr.data, None) {
                        Ok(buf) => {
                            custom_attr_vbos[slot] = Some(buf);
                            custom_attr_divisors[slot] = attr.divisor;
                            custom_attr_caps[slot] = attr.data.len();
                        }
                        Err(err) => {
                            for built in custom_attr_vbos.iter().flatten() {
                                gl.delete_buffer(Some(built));
                            }
                            gl.delete_buffer(Some(&vertex_buf));
                            gl.delete_buffer(Some(&index_buf));
                            return Err(err);
                        }
                    }
                }
            }
            (
                Some(std::rc::Rc::new(vertex_buf)),
                Some(std::rc::Rc::new(index_buf)),
                idx_type,
            )
        };
        Ok(Self {
            vbo,
            dyn_pn_vbo: None,
            dyn_pn_vbo_id: 0,
            shared_from: None,
            solid_ibo,
            #[cfg(feature = "extras")]
            wire_ibo: None,
            custom_attr_vbos,
            custom_attr_divisors,
            custom_attr_caps,
            solid_pose_vaos: Vec::new(),
            #[cfg(feature = "extras")]
            solid_model_vaos: Vec::new(),
            #[cfg(feature = "extras")]
            wire_vaos: Vec::new(),
            index_type,
            count: usize_i32(geometry.indices.len()),
            draw_start: 0,
            draw_count: usize_i32(geometry.indices.len()),
            fp_body_draw_count: None,
            white: all_white(&geometry.vertices),
            has_normals: all_have_normals(&geometry.vertices),
            #[cfg(feature = "extras")]
            reordered: false,
            dynamic_vbo: false,
        })
    }

    fn drop_vaos(&mut self, gl: &GL) {
        for cached in self.solid_pose_vaos.drain(..) {
            cached.destroy(gl);
        }
        #[cfg(feature = "extras")]
        for cached in self.solid_model_vaos.drain(..) {
            cached.destroy(gl);
        }
        #[cfg(feature = "extras")]
        for cached in self.wire_vaos.drain(..) {
            cached.destroy(gl);
        }
    }

    fn release_gpu(&mut self, gl: &GL) {
        self.destroy(gl);
        self.solid_pose_vaos.clear();
        #[cfg(feature = "extras")]
        {
            self.solid_model_vaos.clear();
            self.wire_vaos.clear();
            self.wire_ibo = None;
        }
        self.vbo = None;
        self.dyn_pn_vbo = None;
        self.dyn_pn_vbo_id = 0;
        self.shared_from = None;
        self.solid_ibo = None;
        self.custom_attr_vbos = [None, None, None, None];
        self.custom_attr_caps = [0; MAX_CUSTOM_VERTEX_ATTRS];
        self.count = 0;
        self.draw_count = 0;
    }

    #[inline(never)]
    fn destroy(&self, gl: &GL) {
        for cached in &self.solid_pose_vaos {
            cached.destroy(gl);
        }
        #[cfg(feature = "extras")]
        for cached in &self.solid_model_vaos {
            cached.destroy(gl);
        }
        #[cfg(feature = "extras")]
        for cached in &self.wire_vaos {
            cached.destroy(gl);
        }
        if let Some(vbo) = &self.vbo
            && std::rc::Rc::strong_count(vbo) == 1
        {
            gl.delete_buffer(Some(vbo));
        }
        if let Some(pn_vbo) = &self.dyn_pn_vbo {
            gl.delete_buffer(Some(pn_vbo));
        }
        if let Some(ibo) = &self.solid_ibo
            && std::rc::Rc::strong_count(ibo) == 1
        {
            gl.delete_buffer(Some(ibo));
        }
        #[cfg(feature = "extras")]
        if let Some(wire) = &self.wire_ibo {
            gl.delete_buffer(Some(wire));
        }
        for vbo in self.custom_attr_vbos.iter().flatten() {
            gl.delete_buffer(Some(vbo));
        }
    }
}

fn gl_wrap(wrap: SamplerWrap) -> i32 {
    gl_i32(match wrap {
        SamplerWrap::Repeat => GL::REPEAT,
        SamplerWrap::ClampToEdge => GL::CLAMP_TO_EDGE,
        SamplerWrap::MirroredRepeat => GL::MIRRORED_REPEAT,
    })
}

fn apply_texture_sampler_mip(gl: &GL, sampler: TextureSampler, mipmapped: bool, max_aniso: f32) {
    gl.tex_parameteri(GL::TEXTURE_2D, GL::TEXTURE_WRAP_S, gl_wrap(sampler.wrap_u));
    gl.tex_parameteri(GL::TEXTURE_2D, GL::TEXTURE_WRAP_T, gl_wrap(sampler.wrap_v));
    let (min_f, mag_f) = match (sampler.filter, mipmapped) {
        (SamplerFilter::Linear, true) => (GL::LINEAR_MIPMAP_LINEAR, GL::LINEAR),
        (SamplerFilter::Linear, false) => (GL::LINEAR, GL::LINEAR),
        (SamplerFilter::Nearest, true) => (GL::NEAREST_MIPMAP_NEAREST, GL::NEAREST),
        (SamplerFilter::Nearest, false) => (GL::NEAREST, GL::NEAREST),
    };
    gl.tex_parameteri(GL::TEXTURE_2D, GL::TEXTURE_MIN_FILTER, gl_i32(min_f));
    gl.tex_parameteri(GL::TEXTURE_2D, GL::TEXTURE_MAG_FILTER, gl_i32(mag_f));
    let eff_aniso = if sampler.anisotropy > 0 {
        f32::from(sampler.anisotropy).min(max_aniso)
    } else {
        max_aniso.min(4.0)
    };
    if mipmapped && eff_aniso > 1.0 && sampler.filter == SamplerFilter::Linear {
        gl.tex_parameterf(GL::TEXTURE_2D, TEXTURE_MAX_ANISOTROPY_EXT, eff_aniso);
    }
}

fn can_generate_2d_mips(width: u32, height: u32, format: TextureFormat2D, can_half: bool) -> bool {
    if width <= 1 && height <= 1 {
        return false;
    }
    match format {
        TextureFormat2D::Rgba8 | TextureFormat2D::R8 | TextureFormat2D::Rg8 => true,
        TextureFormat2D::Rgba16f => can_half,
        TextureFormat2D::Rgba32f => false,
    }
}

fn upload_texture_2d(
    gl: &GL,
    tex: &Texture,
    srgb: bool,
    sampler: TextureSampler,
    max_aniso: f32,
    state: &mut GlState,
) -> Result<WebGlTexture> {
    let handle = gl
        .create_texture()
        .context("failed to allocate WebGL texture")?;
    let unit = state.flush_active_unit();
    state.tex_tags[unit] = u64::MAX;
    gl.bind_texture(GL::TEXTURE_2D, Some(&handle));
    let internal = if srgb { GL::SRGB8_ALPHA8 } else { GL::RGBA8 };
    let res = gl.tex_image_2d_with_i32_and_i32_and_i32_and_format_and_type_and_opt_u8_array(
        GL::TEXTURE_2D,
        0,
        gl_i32(internal),
        gl_i32(tex.width),
        gl_i32(tex.height),
        0,
        GL::RGBA,
        GL::UNSIGNED_BYTE,
        Some(&tex.rgba),
    );
    if let Err(err) = res {
        gl.bind_texture(GL::TEXTURE_2D, None);
        state.tex_tags[unit] = 0;
        gl.delete_texture(Some(&handle));
        return Err(js_err("texImage2D failed", err));
    }
    let mipmapped = sampler.mipmaps && !sampler.is_hdr_rgbm && (tex.width > 1 || tex.height > 1);
    if mipmapped {
        gl.generate_mipmap(GL::TEXTURE_2D);
    }
    apply_texture_sampler_mip(gl, sampler, mipmapped, max_aniso);
    gl.bind_texture(GL::TEXTURE_2D, None);
    state.tex_tags[unit] = 0;
    Ok(handle)
}

#[allow(clippy::too_many_lines)]
fn upload_texture_3d(
    gl: &GL,
    tex: &Texture3D,
    has_float_linear: bool,
    state: &mut GlState,
) -> Result<(WebGlTexture, u64)> {
    tex.validate()?;
    let handle = gl
        .create_texture()
        .context("failed to allocate WebGL 3D texture")?;
    let unit = state.flush_active_unit();
    state.tex3d_tags[unit] = u64::MAX;
    gl.bind_texture(GL::TEXTURE_3D, Some(&handle));
    let w = gl_i32(tex.width);
    let h = gl_i32(tex.height);
    let d = gl_i32(tex.depth);
    let (filter, res) = match tex.format {
        Texture3DFormat::Rgba8Unorm => (
            GL::LINEAR,
            gl.tex_image_3d_with_opt_u8_array(
                GL::TEXTURE_3D,
                0,
                gl_i32(GL::RGBA8),
                w,
                h,
                d,
                0,
                GL::RGBA,
                GL::UNSIGNED_BYTE,
                Some(&tex.data),
            ),
        ),
        Texture3DFormat::Rgba16Float => {
            let mut halfs = Vec::with_capacity(tex.data.len() / 2);
            for chunk in tex.data.chunks_exact(2) {
                halfs.push(u16::from_le_bytes([chunk[0], chunk[1]]));
            }
            let view = Uint16Array::from(halfs.as_slice());
            (
                GL::LINEAR,
                gl.tex_image_3d_with_opt_array_buffer_view(
                    GL::TEXTURE_3D,
                    0,
                    gl_i32(GL::RGBA16F),
                    w,
                    h,
                    d,
                    0,
                    GL::RGBA,
                    GL::HALF_FLOAT,
                    Some(view.as_ref()),
                ),
            )
        }
        Texture3DFormat::Rg32Float => {
            let mut floats = Vec::with_capacity(tex.data.len() / 4);
            for chunk in tex.data.chunks_exact(4) {
                floats.push(f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
            }
            let view = Float32Array::from(floats.as_slice());
            let f = if has_float_linear {
                GL::LINEAR
            } else {
                GL::NEAREST
            };
            (
                f,
                gl.tex_image_3d_with_opt_array_buffer_view(
                    GL::TEXTURE_3D,
                    0,
                    gl_i32(GL::RG32F),
                    w,
                    h,
                    d,
                    0,
                    GL::RG,
                    GL::FLOAT,
                    Some(view.as_ref()),
                ),
            )
        }
    };
    if let Err(err) = res {
        gl.bind_texture(GL::TEXTURE_3D, None);
        state.tex3d_tags[unit] = 0;
        gl.delete_texture(Some(&handle));
        return Err(js_err("texImage3D failed", err));
    }
    gl.tex_parameteri(GL::TEXTURE_3D, GL::TEXTURE_WRAP_S, gl_wrap(tex.wrap_u));
    gl.tex_parameteri(GL::TEXTURE_3D, GL::TEXTURE_WRAP_T, gl_wrap(tex.wrap_v));
    gl.tex_parameteri(GL::TEXTURE_3D, GL::TEXTURE_WRAP_R, gl_wrap(tex.wrap_w));
    let eff_filter = if tex.filter == SamplerFilter::Nearest {
        GL::NEAREST
    } else {
        filter
    };
    gl.tex_parameteri(GL::TEXTURE_3D, GL::TEXTURE_MIN_FILTER, gl_i32(eff_filter));
    gl.tex_parameteri(GL::TEXTURE_3D, GL::TEXTURE_MAG_FILTER, gl_i32(eff_filter));
    gl.bind_texture(GL::TEXTURE_3D, None);
    state.tex3d_tags[unit] = 0;
    Ok((handle, state.alloc_tag()))
}

fn upload_texture_2d_bitmap(
    gl: &GL,
    bitmap: &web_sys::ImageBitmap,
    srgb: bool,
    sampler: TextureSampler,
    max_aniso: f32,
    state: &mut GlState,
) -> Result<WebGlTexture> {
    let handle = gl
        .create_texture()
        .context("failed to allocate WebGL texture")?;
    let unit = state.flush_active_unit();
    state.tex_tags[unit] = u64::MAX;
    gl.bind_texture(GL::TEXTURE_2D, Some(&handle));
    gl.pixel_storei(GL::UNPACK_COLORSPACE_CONVERSION_WEBGL, gl_i32(GL::NONE));
    let internal = if srgb { GL::SRGB8_ALPHA8 } else { GL::RGBA8 };
    let res = gl.tex_image_2d_with_u32_and_u32_and_image_bitmap(
        GL::TEXTURE_2D,
        0,
        gl_i32(internal),
        GL::RGBA,
        GL::UNSIGNED_BYTE,
        bitmap,
    );
    if let Err(err) = res {
        gl.bind_texture(GL::TEXTURE_2D, None);
        state.tex_tags[unit] = 0;
        gl.delete_texture(Some(&handle));
        return Err(js_err("texImage2D(ImageBitmap) failed", err));
    }
    let mipmapped =
        sampler.mipmaps && !sampler.is_hdr_rgbm && (bitmap.width() > 1 || bitmap.height() > 1);
    if mipmapped {
        gl.generate_mipmap(GL::TEXTURE_2D);
    }
    apply_texture_sampler_mip(gl, sampler, mipmapped, max_aniso);
    gl.bind_texture(GL::TEXTURE_2D, None);
    state.tex_tags[unit] = 0;
    Ok(handle)
}

#[allow(clippy::struct_excessive_bools)]
#[derive(Clone, Copy, Debug, Default)]
struct GlCompressedCaps {
    bptc: bool,
    s3tc: bool,
    s3tc_srgb: bool,
    etc: bool,
    astc: bool,
}

impl GlCompressedCaps {
    fn probe(gl: &GL) -> Self {
        let has = |name: &str| gl.get_extension(name).ok().flatten().is_some();
        Self {
            bptc: has("EXT_texture_compression_bptc"),
            s3tc: has("WEBGL_compressed_texture_s3tc"),
            s3tc_srgb: has("WEBGL_compressed_texture_s3tc_srgb"),
            etc: has("WEBGL_compressed_texture_etc"),
            astc: has("WEBGL_compressed_texture_astc"),
        }
    }

    const fn gl_internal_format(self, format: CompressedTextureFormat, srgb: bool) -> Option<u32> {
        match (format, srgb) {
            (CompressedTextureFormat::Bc7Rgba, false) if self.bptc => {
                Some(COMPRESSED_RGBA_BPTC_UNORM)
            }
            (CompressedTextureFormat::Bc7Rgba, true) if self.bptc => {
                Some(COMPRESSED_SRGB_ALPHA_BPTC_UNORM)
            }
            (CompressedTextureFormat::Bc1Rgba, false) if self.s3tc => {
                Some(COMPRESSED_RGBA_S3TC_DXT1)
            }
            (CompressedTextureFormat::Bc1Rgba, true) if self.s3tc_srgb => {
                Some(COMPRESSED_SRGB_ALPHA_S3TC_DXT1)
            }
            (CompressedTextureFormat::Bc3Rgba, false) if self.s3tc => {
                Some(COMPRESSED_RGBA_S3TC_DXT5)
            }
            (CompressedTextureFormat::Bc3Rgba, true) if self.s3tc_srgb => {
                Some(COMPRESSED_SRGB_ALPHA_S3TC_DXT5)
            }
            (CompressedTextureFormat::Etc2Rgb8, false) if self.etc => Some(COMPRESSED_RGB8_ETC2),
            (CompressedTextureFormat::Etc2Rgb8, true) if self.etc => Some(COMPRESSED_SRGB8_ETC2),
            (CompressedTextureFormat::Etc2Rgba8, false) if self.etc => {
                Some(COMPRESSED_RGBA8_ETC2_EAC)
            }
            (CompressedTextureFormat::Etc2Rgba8, true) if self.etc => {
                Some(COMPRESSED_SRGB8_ALPHA8_ETC2_EAC)
            }
            (CompressedTextureFormat::Astc4x4Rgba, false) if self.astc => {
                Some(COMPRESSED_RGBA_ASTC_4X4)
            }
            (CompressedTextureFormat::Astc4x4Rgba, true) if self.astc => {
                Some(COMPRESSED_SRGB8_ALPHA8_ASTC_4X4)
            }
            _ => None,
        }
    }
}

fn upload_compressed_texture_2d(
    gl: &GL,
    ct: &CompressedTexture,
    gl_internal_fmt: u32,
    sampler: TextureSampler,
    max_aniso: f32,
    state: &mut GlState,
) -> Result<WebGlTexture> {
    crate::scene::check(
        !ct.levels.is_empty(),
        "compressed texture has no mip levels",
    )?;
    for lvl in &ct.levels {
        let expected = ct.format.expected_level_bytes(lvl.width, lvl.height);
        crate::scene::check(
            lvl.bytes.len() >= expected,
            "compressed mip level truncated",
        )?;
    }
    let handle = gl
        .create_texture()
        .context("failed to allocate WebGL compressed texture")?;
    let unit = state.flush_active_unit();
    state.tex_tags[unit] = u64::MAX;
    gl.bind_texture(GL::TEXTURE_2D, Some(&handle));
    let has_mips = ct.levels.len() > 1 && sampler.mipmaps;
    let upload_levels = if has_mips { ct.levels.len() } else { 1 };
    for (level, lvl) in ct.levels.iter().take(upload_levels).enumerate() {
        let expected = ct.format.expected_level_bytes(lvl.width, lvl.height);
        gl.compressed_tex_image_2d_with_u8_array(
            GL::TEXTURE_2D,
            usize_i32(level),
            gl_internal_fmt,
            gl_i32(lvl.width),
            gl_i32(lvl.height),
            0,
            &lvl.bytes[..expected],
        );
    }
    let max_level = usize_i32(upload_levels - 1);
    gl.tex_parameteri(GL::TEXTURE_2D, GL::TEXTURE_BASE_LEVEL, 0);
    gl.tex_parameteri(GL::TEXTURE_2D, GL::TEXTURE_MAX_LEVEL, max_level);
    apply_texture_sampler_mip(gl, sampler, has_mips, max_aniso);
    gl.bind_texture(GL::TEXTURE_2D, None);
    state.tex_tags[unit] = 0;
    Ok(handle)
}

#[allow(clippy::too_many_arguments)]
fn upload_typed_texture_2d(
    gl: &GL,
    width: u32,
    height: u32,
    format: TextureFormat2D,
    data: &[u8],
    sampler: TextureSampler,
    has_float_linear: bool,
    can_half_mip: bool,
    max_aniso: f32,
    state: &mut GlState,
) -> Result<WebGlTexture> {
    let handle = gl
        .create_texture()
        .context("failed to allocate WebGL typed 2D texture")?;
    let unit = state.flush_active_unit();
    state.tex_tags[unit] = u64::MAX;
    gl.bind_texture(GL::TEXTURE_2D, Some(&handle));
    let res = write_typed_texture_2d(gl, width, height, format, data, false, false);
    if res.is_ok() {
        let mut eff_sampler = sampler;
        if format == TextureFormat2D::Rgba32f && !has_float_linear {
            eff_sampler.filter = SamplerFilter::Nearest;
        }
        let mipmapped = sampler.mipmaps
            && !sampler.is_hdr_rgbm
            && can_generate_2d_mips(width, height, format, can_half_mip);
        if mipmapped {
            gl.generate_mipmap(GL::TEXTURE_2D);
        }
        apply_texture_sampler_mip(gl, eff_sampler, mipmapped, max_aniso);
    }
    gl.bind_texture(GL::TEXTURE_2D, None);
    state.tex_tags[unit] = 0;
    if let Err(err) = res {
        gl.delete_texture(Some(&handle));
        return Err(err);
    }
    Ok(handle)
}

#[allow(clippy::too_many_lines)]
fn write_typed_texture_2d(
    gl: &GL,
    width: u32,
    height: u32,
    format: TextureFormat2D,
    data: &[u8],
    sub_image: bool,
    srgb: bool,
) -> Result<()> {
    let w = gl_i32(width);
    let h = gl_i32(height);
    let needs_align1 = matches!(format, TextureFormat2D::R8 | TextureFormat2D::Rg8);
    if needs_align1 {
        gl.pixel_storei(GL::UNPACK_ALIGNMENT, 1);
    }
    let res = match format {
        TextureFormat2D::Rgba8 => {
            if sub_image {
                gl.tex_sub_image_2d_with_i32_and_i32_and_u32_and_type_and_opt_u8_array(
                    GL::TEXTURE_2D,
                    0,
                    0,
                    0,
                    w,
                    h,
                    GL::RGBA,
                    GL::UNSIGNED_BYTE,
                    Some(data),
                )
            } else {
                let internal = if srgb { GL::SRGB8_ALPHA8 } else { GL::RGBA8 };
                gl.tex_image_2d_with_i32_and_i32_and_i32_and_format_and_type_and_opt_u8_array(
                    GL::TEXTURE_2D,
                    0,
                    gl_i32(internal),
                    w,
                    h,
                    0,
                    GL::RGBA,
                    GL::UNSIGNED_BYTE,
                    Some(data),
                )
            }
        }
        TextureFormat2D::R8 => {
            if sub_image {
                gl.tex_sub_image_2d_with_i32_and_i32_and_u32_and_type_and_opt_u8_array(
                    GL::TEXTURE_2D,
                    0,
                    0,
                    0,
                    w,
                    h,
                    GL::RED,
                    GL::UNSIGNED_BYTE,
                    Some(data),
                )
            } else {
                gl.tex_image_2d_with_i32_and_i32_and_i32_and_format_and_type_and_opt_u8_array(
                    GL::TEXTURE_2D,
                    0,
                    gl_i32(GL::R8),
                    w,
                    h,
                    0,
                    GL::RED,
                    GL::UNSIGNED_BYTE,
                    Some(data),
                )
            }
        }
        TextureFormat2D::Rg8 => {
            if sub_image {
                gl.tex_sub_image_2d_with_i32_and_i32_and_u32_and_type_and_opt_u8_array(
                    GL::TEXTURE_2D,
                    0,
                    0,
                    0,
                    w,
                    h,
                    GL::RG,
                    GL::UNSIGNED_BYTE,
                    Some(data),
                )
            } else {
                gl.tex_image_2d_with_i32_and_i32_and_i32_and_format_and_type_and_opt_u8_array(
                    GL::TEXTURE_2D,
                    0,
                    gl_i32(GL::RG8),
                    w,
                    h,
                    0,
                    GL::RG,
                    GL::UNSIGNED_BYTE,
                    Some(data),
                )
            }
        }
        TextureFormat2D::Rgba32f => {
            let floats: Vec<f32> = data
                .chunks_exact(4)
                .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
                .collect();
            let arr = Float32Array::from(floats.as_slice());
            if sub_image {
                gl.tex_sub_image_2d_with_i32_and_i32_and_u32_and_type_and_opt_array_buffer_view(
                    GL::TEXTURE_2D,
                    0,
                    0,
                    0,
                    w,
                    h,
                    GL::RGBA,
                    GL::FLOAT,
                    Some(arr.as_ref()),
                )
            } else {
                gl.tex_image_2d_with_i32_and_i32_and_i32_and_format_and_type_and_opt_array_buffer_view(
                    GL::TEXTURE_2D,
                    0,
                    gl_i32(GL::RGBA32F),
                    w,
                    h,
                    0,
                    GL::RGBA,
                    GL::FLOAT,
                    Some(arr.as_ref()),
                )
            }
        }
        TextureFormat2D::Rgba16f => {
            let halves: Vec<u16> = data
                .chunks_exact(2)
                .map(|b| u16::from_le_bytes([b[0], b[1]]))
                .collect();
            let arr = Uint16Array::from(halves.as_slice());
            if sub_image {
                gl.tex_sub_image_2d_with_i32_and_i32_and_u32_and_type_and_opt_array_buffer_view(
                    GL::TEXTURE_2D,
                    0,
                    0,
                    0,
                    w,
                    h,
                    GL::RGBA,
                    GL::HALF_FLOAT,
                    Some(arr.as_ref()),
                )
            } else {
                gl.tex_image_2d_with_i32_and_i32_and_i32_and_format_and_type_and_opt_array_buffer_view(
                    GL::TEXTURE_2D,
                    0,
                    gl_i32(GL::RGBA16F),
                    w,
                    h,
                    0,
                    GL::RGBA,
                    GL::HALF_FLOAT,
                    Some(arr.as_ref()),
                )
            }
        }
    };
    if needs_align1 {
        gl.pixel_storei(GL::UNPACK_ALIGNMENT, 4);
    }
    res.map_err(|err| js_err("typed 2D texture upload failed", err))
}

#[derive(Default)]
struct TextureSlot {
    srgb: Option<(WebGlTexture, u64)>,
    linear: Option<(WebGlTexture, u64)>,
    width: u32,
    height: u32,
    compressed: bool,
    format: TextureFormat2D,
}

struct GlMaterial {
    ubo: WebGlBuffer,
    ubo_tag: u64,
    maps: [Option<usize>; 5],
    identity_base_uv: bool,
    white_base_rgb: bool,
}

struct GlSurfaces {
    textures: Vec<TextureSlot>,
    materials: Vec<GlMaterial>,
    compressed_caps: GlCompressedCaps,
    has_float_linear: bool,
    can_half_mip: bool,
    max_aniso: f32,
}

impl GlSurfaces {
    #[allow(clippy::too_many_arguments)]
    fn new(
        gl: &GL,
        scene: &Scene,
        bitmaps: &[Option<web_sys::ImageBitmap>],
        compressed_caps: GlCompressedCaps,
        has_float_linear: bool,
        can_half_mip: bool,
        max_aniso: f32,
        state: &mut GlState,
    ) -> Result<Self> {
        let mut textures = Vec::with_capacity(scene.textures.len());
        textures.resize_with(scene.textures.len(), TextureSlot::default);
        let mut surfaces = Self {
            textures,
            materials: Vec::with_capacity(scene.materials.len()),
            compressed_caps,
            has_float_linear,
            can_half_mip,
            max_aniso,
        };
        for material in &scene.materials {
            let mat = surfaces.build_material(gl, scene, material, bitmaps, state)?;
            surfaces.materials.push(mat);
        }
        surfaces.ensure_env_texture(gl, scene, bitmaps, state)?;
        Ok(surfaces)
    }

    fn ensure_texture(
        &mut self,
        gl: &GL,
        scene: &Scene,
        bitmaps: &[Option<web_sys::ImageBitmap>],
        index: usize,
        srgb: bool,
        state: &mut GlState,
    ) -> Result<()> {
        let sampler = scene.texture_sampler(index);
        let compressed = scene.compressed_texture_for(index);
        let fmt = scene.texture_format(index);
        let eff_srgb = srgb && fmt == TextureFormat2D::Rgba8;
        let slot = &mut self.textures[index];
        let target = if eff_srgb {
            &mut slot.srgb
        } else {
            &mut slot.linear
        };
        if target.is_none() {
            let (tex, w, h, is_compressed) = if let Some(ct) = compressed {
                let transcoded = if ct.format.is_basis_universal() {
                    ct.choose_basis_target(
                        eff_srgb,
                        self.compressed_caps.bptc,
                        self.compressed_caps.s3tc,
                        self.compressed_caps.s3tc_srgb,
                        self.compressed_caps.etc,
                    )
                    .and_then(|dst| ct.transcode_basis(dst))
                } else {
                    None
                };
                let upload_ct = transcoded.as_ref().unwrap_or(ct);
                let is_bc = matches!(
                    upload_ct.format,
                    CompressedTextureFormat::Bc1Rgba
                        | CompressedTextureFormat::Bc3Rgba
                        | CompressedTextureFormat::Bc7Rgba
                );
                let dims_ok = !is_bc
                    || (upload_ct.width.is_multiple_of(4) && upload_ct.height.is_multiple_of(4));
                if dims_ok
                    && let Some(gl_internal_fmt) = self
                        .compressed_caps
                        .gl_internal_format(upload_ct.format, eff_srgb)
                {
                    let handle = upload_compressed_texture_2d(
                        gl,
                        upload_ct,
                        gl_internal_fmt,
                        sampler,
                        self.max_aniso,
                        state,
                    )?;
                    (handle, upload_ct.width, upload_ct.height, true)
                } else {
                    let src = &scene.textures[index];
                    let expected_rgba = (src.width as usize)
                        .saturating_mul(src.height as usize)
                        .saturating_mul(4);
                    let handle = if src.rgba.len() == expected_rgba && expected_rgba > 0 {
                        upload_texture_2d(gl, src, eff_srgb, sampler, self.max_aniso, state)?
                    } else {
                        let decoded = Texture {
                            width: ct.width,
                            height: ct.height,
                            rgba: ct.decode_level0_rgba8(),
                        };
                        upload_texture_2d(gl, &decoded, eff_srgb, sampler, self.max_aniso, state)?
                    };
                    (handle, ct.width, ct.height, false)
                }
            } else if fmt != TextureFormat2D::Rgba8 {
                let src = &scene.textures[index];
                let handle = upload_typed_texture_2d(
                    gl,
                    src.width,
                    src.height,
                    fmt,
                    &src.rgba,
                    sampler,
                    self.has_float_linear,
                    self.can_half_mip,
                    self.max_aniso,
                    state,
                )?;
                (handle, src.width, src.height, false)
            } else if let Some(Some(bmp)) = bitmaps.get(index) {
                let handle =
                    upload_texture_2d_bitmap(gl, bmp, eff_srgb, sampler, self.max_aniso, state)?;
                (handle, bmp.width(), bmp.height(), false)
            } else {
                let src = &scene.textures[index];
                let handle = upload_texture_2d(gl, src, eff_srgb, sampler, self.max_aniso, state)?;
                (handle, src.width, src.height, false)
            };
            *target = Some((tex, state.alloc_tag()));
            slot.width = w;
            slot.height = h;
            slot.compressed |= is_compressed;
            slot.format = fmt;
        }
        Ok(())
    }

    fn ensure_env_texture(
        &mut self,
        gl: &GL,
        scene: &Scene,
        bitmaps: &[Option<web_sys::ImageBitmap>],
        state: &mut GlState,
    ) -> Result<()> {
        if let Some(idx) = scene.environment.hdr_env_texture
            && idx < scene.textures.len()
        {
            let samp = scene.texture_sampler(idx);
            let srgb = !samp.is_hdr_rgbm
                && !samp.linear
                && scene.texture_format(idx) == TextureFormat2D::Rgba8;
            self.ensure_texture(gl, scene, bitmaps, idx, srgb, state)?;
        }
        Ok(())
    }

    fn env_texture<'a>(
        &'a self,
        scene: &Scene,
        fallback: &'a (WebGlTexture, u64),
    ) -> (&'a WebGlTexture, u64) {
        if let Some(idx) = scene.environment.hdr_env_texture
            && let Some(slot) = self.textures.get(idx)
        {
            let samp = scene.texture_sampler(idx);
            let srgb = !samp.is_hdr_rgbm
                && !samp.linear
                && scene.texture_format(idx) == TextureFormat2D::Rgba8;
            if let Some((tex, tag)) = if srgb { &slot.srgb } else { &slot.linear } {
                return (tex, *tag);
            }
        }
        (&fallback.0, fallback.1)
    }

    fn sprite_texture<'a>(
        &'a self,
        tex_idx: Option<usize>,
        fallback: &'a (WebGlTexture, u64),
    ) -> (&'a WebGlTexture, u64) {
        if let Some(idx) = tex_idx
            && let Some(slot) = self.textures.get(idx)
            && let Some((tex, tag)) = &slot.srgb
        {
            return (tex, *tag);
        }
        (&fallback.0, fallback.1)
    }

    #[allow(dead_code, clippy::too_many_arguments)]
    fn update_typed_texture_gpu(
        &mut self,
        gl: &GL,
        index: usize,
        width: u32,
        height: u32,
        format: TextureFormat2D,
        data: &[u8],
        sampler: TextureSampler,
        state: &mut GlState,
    ) -> Result<()> {
        let Some(slot) = self.textures.get_mut(index) else {
            return Ok(());
        };
        let same = !slot.compressed
            && slot.format == format
            && slot.width == width
            && slot.height == height;
        let unit = state.flush_active_unit();
        let mipmapped = sampler.mipmaps
            && !sampler.is_hdr_rgbm
            && can_generate_2d_mips(width, height, format, self.can_half_mip);
        let mut updated_any = false;
        for (entry, is_srgb) in [(&slot.srgb, true), (&slot.linear, false)] {
            if is_srgb && format != TextureFormat2D::Rgba8 {
                continue;
            }
            let Some((handle, _)) = entry else {
                continue;
            };
            updated_any = true;
            state.tex_tags[unit] = u64::MAX;
            gl.bind_texture(GL::TEXTURE_2D, Some(handle));
            let res = write_typed_texture_2d(gl, width, height, format, data, same, is_srgb);
            if res.is_ok() {
                if !same {
                    if slot.compressed {
                        gl.tex_parameteri(GL::TEXTURE_2D, GL::TEXTURE_BASE_LEVEL, 0);
                        gl.tex_parameteri(GL::TEXTURE_2D, GL::TEXTURE_MAX_LEVEL, 1000);
                    }
                    let mut eff_sampler = sampler;
                    if format == TextureFormat2D::Rgba32f && !self.has_float_linear {
                        eff_sampler.filter = SamplerFilter::Nearest;
                    }
                    if mipmapped {
                        gl.generate_mipmap(GL::TEXTURE_2D);
                    }
                    apply_texture_sampler_mip(gl, eff_sampler, mipmapped, self.max_aniso);
                } else if mipmapped {
                    gl.generate_mipmap(GL::TEXTURE_2D);
                }
            }
            gl.bind_texture(GL::TEXTURE_2D, None);
            state.tex_tags[unit] = 0;
            res?;
        }
        if !updated_any && (format != TextureFormat2D::Rgba8 || sampler.linear) {
            let handle = upload_typed_texture_2d(
                gl,
                width,
                height,
                format,
                data,
                sampler,
                self.has_float_linear,
                self.can_half_mip,
                self.max_aniso,
                state,
            )?;
            slot.linear = Some((handle, state.alloc_tag()));
        }
        slot.width = width;
        slot.height = height;
        slot.compressed = false;
        slot.format = format;
        Ok(())
    }

    #[allow(dead_code, clippy::too_many_lines)]
    fn update_texture_from_source_gpu(
        &mut self,
        gl: &GL,
        index: usize,
        source: &JsValue,
        sampler: TextureSampler,
        state: &mut GlState,
    ) -> Result<(u32, u32)> {
        let (src_w, src_h) = if let Some(c) = source.dyn_ref::<HtmlCanvasElement>() {
            (c.width(), c.height())
        } else if let Some(b) = source.dyn_ref::<web_sys::ImageBitmap>() {
            (b.width(), b.height())
        } else if let Some(oc) = source.dyn_ref::<web_sys::OffscreenCanvas>() {
            (oc.width(), oc.height())
        } else if let Some(img) = source.dyn_ref::<web_sys::HtmlImageElement>() {
            (
                img.natural_width().max(img.width()),
                img.natural_height().max(img.height()),
            )
        } else if let Some(vid) = source.dyn_ref::<web_sys::HtmlVideoElement>() {
            (
                vid.video_width().max(vid.width()),
                vid.video_height().max(vid.height()),
            )
        } else {
            return Err(anyhow!(
                "updateTextureFromSource requires HTMLCanvasElement, OffscreenCanvas, ImageBitmap, HTMLImageElement, or HTMLVideoElement"
            ));
        };
        crate::scene::check(
            (1..=4096).contains(&src_w) && (1..=4096).contains(&src_h),
            "source texture dimensions out of range",
        )?;
        let Some(slot) = self.textures.get_mut(index) else {
            return Err(anyhow!("unknown texture index"));
        };
        let is_bitmap = source.dyn_ref::<web_sys::ImageBitmap>().is_some();
        let alloc_tex = |dst: &mut Option<(WebGlTexture, u64)>, st: &mut GlState| -> Result<()> {
            if dst.is_none() {
                let handle = gl
                    .create_texture()
                    .context("failed to allocate texture for DOM source")?;
                *dst = Some((handle, st.alloc_tag()));
            }
            Ok(())
        };
        if sampler.linear || sampler.is_hdr_rgbm {
            alloc_tex(&mut slot.linear, state)?;
        } else if slot.srgb.is_none() && (slot.linear.is_none() || is_bitmap) {
            alloc_tex(&mut slot.srgb, state)?;
        }
        if is_bitmap {
            alloc_tex(&mut slot.linear, state)?;
        }
        let same = !slot.compressed
            && slot.format == TextureFormat2D::Rgba8
            && slot.width == src_w
            && slot.height == src_h;
        let unit = state.flush_active_unit();
        for (entry, srgb) in [(&slot.srgb, true), (&slot.linear, false)] {
            let Some((handle, _)) = entry else {
                continue;
            };
            state.tex_tags[unit] = u64::MAX;
            gl.bind_texture(GL::TEXTURE_2D, Some(handle));
            let internal = gl_i32(if srgb { GL::SRGB8_ALPHA8 } else { GL::RGBA8 });
            let res = if let Some(c) = source.dyn_ref::<HtmlCanvasElement>() {
                if same {
                    gl.tex_sub_image_2d_with_i32_and_i32_and_u32_and_type_and_html_canvas_element(
                        GL::TEXTURE_2D,
                        0,
                        0,
                        0,
                        gl_i32(src_w),
                        gl_i32(src_h),
                        GL::RGBA,
                        GL::UNSIGNED_BYTE,
                        c,
                    )
                } else {
                    gl.tex_image_2d_with_u32_and_u32_and_html_canvas_element(
                        GL::TEXTURE_2D,
                        0,
                        internal,
                        GL::RGBA,
                        GL::UNSIGNED_BYTE,
                        c,
                    )
                }
            } else if let Some(b) = source.dyn_ref::<web_sys::ImageBitmap>() {
                if same {
                    gl.tex_sub_image_2d_with_i32_and_i32_and_u32_and_type_and_image_bitmap(
                        GL::TEXTURE_2D,
                        0,
                        0,
                        0,
                        gl_i32(src_w),
                        gl_i32(src_h),
                        GL::RGBA,
                        GL::UNSIGNED_BYTE,
                        b,
                    )
                } else {
                    gl.tex_image_2d_with_u32_and_u32_and_image_bitmap(
                        GL::TEXTURE_2D,
                        0,
                        internal,
                        GL::RGBA,
                        GL::UNSIGNED_BYTE,
                        b,
                    )
                }
            } else if let Some(oc) = source.dyn_ref::<web_sys::OffscreenCanvas>() {
                if same {
                    gl.tex_sub_image_2d_with_i32_and_i32_and_u32_and_type_and_offscreen_canvas(
                        GL::TEXTURE_2D,
                        0,
                        0,
                        0,
                        gl_i32(src_w),
                        gl_i32(src_h),
                        GL::RGBA,
                        GL::UNSIGNED_BYTE,
                        oc,
                    )
                } else {
                    gl.tex_image_2d_with_u32_and_u32_and_offscreen_canvas(
                        GL::TEXTURE_2D,
                        0,
                        internal,
                        GL::RGBA,
                        GL::UNSIGNED_BYTE,
                        oc,
                    )
                }
            } else if let Some(img) = source.dyn_ref::<web_sys::HtmlImageElement>() {
                if same {
                    gl.tex_sub_image_2d_with_i32_and_i32_and_u32_and_type_and_html_image_element(
                        GL::TEXTURE_2D,
                        0,
                        0,
                        0,
                        gl_i32(src_w),
                        gl_i32(src_h),
                        GL::RGBA,
                        GL::UNSIGNED_BYTE,
                        img,
                    )
                } else {
                    gl.tex_image_2d_with_u32_and_u32_and_html_image_element(
                        GL::TEXTURE_2D,
                        0,
                        internal,
                        GL::RGBA,
                        GL::UNSIGNED_BYTE,
                        img,
                    )
                }
            } else if let Some(vid) = source.dyn_ref::<web_sys::HtmlVideoElement>() {
                if same {
                    gl.tex_sub_image_2d_with_i32_and_i32_and_u32_and_type_and_html_video_element(
                        GL::TEXTURE_2D,
                        0,
                        0,
                        0,
                        gl_i32(src_w),
                        gl_i32(src_h),
                        GL::RGBA,
                        GL::UNSIGNED_BYTE,
                        vid,
                    )
                } else {
                    gl.tex_image_2d_with_u32_and_u32_and_html_video_element(
                        GL::TEXTURE_2D,
                        0,
                        internal,
                        GL::RGBA,
                        GL::UNSIGNED_BYTE,
                        vid,
                    )
                }
            } else {
                unreachable!()
            };
            let mipmapped = sampler.mipmaps && !sampler.is_hdr_rgbm && (src_w > 1 || src_h > 1);
            if res.is_ok() {
                if !same {
                    if slot.compressed {
                        gl.tex_parameteri(GL::TEXTURE_2D, GL::TEXTURE_BASE_LEVEL, 0);
                        gl.tex_parameteri(GL::TEXTURE_2D, GL::TEXTURE_MAX_LEVEL, 1000);
                    }
                    if mipmapped {
                        gl.generate_mipmap(GL::TEXTURE_2D);
                    }
                    apply_texture_sampler_mip(gl, sampler, mipmapped, self.max_aniso);
                } else if mipmapped {
                    gl.generate_mipmap(GL::TEXTURE_2D);
                }
            }
            gl.bind_texture(GL::TEXTURE_2D, None);
            state.tex_tags[unit] = 0;
            if let Err(err) = res {
                return Err(js_err("updateTextureFromSource upload failed", err));
            }
        }
        slot.width = src_w;
        slot.height = src_h;
        slot.compressed = false;
        slot.format = TextureFormat2D::Rgba8;
        Ok((src_w, src_h))
    }

    fn build_material(
        &mut self,
        gl: &GL,
        scene: &Scene,
        material: &Material,
        bitmaps: &[Option<web_sys::ImageBitmap>],
        state: &mut GlState,
    ) -> Result<GlMaterial> {
        let params = MaterialUniform::from(material);
        let ubo = create_buffer_data(
            gl,
            GL::UNIFORM_BUFFER,
            bytemuck::bytes_of(&params),
            GL::STATIC_DRAW,
        )?;
        let maps = self.prepare_maps(gl, scene, bitmaps, material, state)?;
        Ok(GlMaterial {
            ubo,
            ubo_tag: state.alloc_tag(),
            maps,
            identity_base_uv: is_identity_base_uv(material),
            white_base_rgb: is_white_base_rgb(material),
        })
    }

    fn prepare_maps(
        &mut self,
        gl: &GL,
        scene: &Scene,
        bitmaps: &[Option<web_sys::ImageBitmap>],
        material: &Material,
        state: &mut GlState,
    ) -> Result<[Option<usize>; 5]> {
        let base_maps = material.maps();
        let is_mtoon = material.mtoon.is_some() && material.custom_shader.is_none();
        let mt = material.mtoon.unwrap_or_default();
        let refs = [
            base_maps[0],
            base_maps[1],
            if is_mtoon && mt.shade_multiply_texture.is_some() {
                mt.shade_multiply_texture
            } else {
                base_maps[2]
            },
            base_maps[3],
            if is_mtoon && mt.matcap_texture.is_some() {
                mt.matcap_texture
            } else {
                material.occlusion
            },
        ];
        let srgb_flags = [
            true,
            false,
            is_mtoon && mt.shade_multiply_texture.is_some(),
            true,
            is_mtoon && mt.matcap_texture.is_some(),
        ];
        let mut out = [None; 5];
        for (slot, (tex_ref, srgb)) in refs.into_iter().zip(srgb_flags).enumerate() {
            if let Some(tr) = tex_ref {
                self.ensure_texture(gl, scene, bitmaps, tr.texture, srgb, state)?;
                out[slot] = Some(tr.texture);
            }
        }
        Ok(out)
    }

    fn update_material(
        &mut self,
        gl: &GL,
        scene: &Scene,
        index: usize,
        material: &Material,
        state: &mut GlState,
    ) -> Result<()> {
        let maps = self.prepare_maps(gl, scene, &[], material, state)?;
        let params = MaterialUniform::from(material);
        let target = &mut self.materials[index];
        gl.bind_buffer(GL::UNIFORM_BUFFER, Some(&target.ubo));
        gl.buffer_sub_data_with_i32_and_u8_array(
            GL::UNIFORM_BUFFER,
            0,
            bytemuck::bytes_of(&params),
        );
        target.maps = maps;
        target.identity_base_uv = is_identity_base_uv(material);
        target.white_base_rgb = is_white_base_rgb(material);
        Ok(())
    }

    fn texture_for<'a>(
        &'a self,
        mat_index: usize,
        slot: usize,
        srgb: bool,
        white: &'a (WebGlTexture, u64),
    ) -> (&'a WebGlTexture, u64) {
        if let Some(tex_idx) = self.materials[mat_index].maps[slot] {
            let entry = &self.textures[tex_idx];
            if let Some((tex, tag)) = if srgb { &entry.srgb } else { &entry.linear } {
                return (tex, *tag);
            }
        }
        (&white.0, white.1)
    }

    fn destroy(&self, gl: &GL) {
        for mat in &self.materials {
            gl.delete_buffer(Some(&mat.ubo));
        }
        for slot in &self.textures {
            if let Some((tex, _)) = &slot.srgb {
                gl.delete_texture(Some(tex));
            }
            if let Some((tex, _)) = &slot.linear {
                gl.delete_texture(Some(tex));
            }
        }
    }
}

#[inline(never)]
fn joint_bounds_compact(
    rest: &[Vertex],
    influences: &[crate::motion::Influence],
    remap: &[u8],
    count: usize,
) -> Vec<(u8, Bounds)> {
    let mut boxes = vec![(Vec3::INFINITY, Vec3::NEG_INFINITY); count];
    for (v, inf) in rest.iter().zip(influences) {
        let p = Vec3::from(v.position);
        for (index, weight) in inf.joints.into_iter().zip(inf.weights) {
            if weight > 0.0 {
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
        .filter_map(|(idx, (lo, hi))| {
            lo.is_finite().then_some((
                u8::try_from(idx).expect("compact joint index fits in u8"),
                Bounds {
                    center: lo * 0.5 + hi * 0.5,
                    half: hi * 0.5 - lo * 0.5,
                },
            ))
        })
        .collect()
}

#[inline(never)]
fn animated_bounds(extents: &[(u8, Bounds)], matrices: &[Mat4]) -> Bounds {
    let (mut lo, mut hi) = (Vec3::INFINITY, Vec3::NEG_INFINITY);
    for &(idx, b) in extents {
        let m = matrices[usize::from(idx)];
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

#[inline(never)]
fn create_bone_texture(gl: &GL, rows: usize, state: &mut GlState) -> Result<WebGlTexture> {
    let tex = gl
        .create_texture()
        .context("failed to allocate RGBA32F bone texture")?;
    let unit = state.flush_active_unit();
    state.tex_tags[unit] = u64::MAX;
    gl.bind_texture(GL::TEXTURE_2D, Some(&tex));
    gl.tex_storage_2d(GL::TEXTURE_2D, 1, GL::RGBA32F, 4, usize_i32(rows.max(1)));
    tex_params_2d(
        gl,
        GL::NEAREST,
        GL::NEAREST,
        GL::CLAMP_TO_EDGE,
        GL::CLAMP_TO_EDGE,
    );
    gl.bind_texture(GL::TEXTURE_2D, None);
    state.tex_tags[unit] = 0;
    Ok(tex)
}

#[derive(Clone, Copy, PartialEq)]
enum BoneTexContents {
    Empty,
    RawSkin,
    #[cfg(feature = "extras")]
    Projected(Mat4),
}

struct GlSkinPalette {
    entries: Vec<(usize, usize)>,
    bone_tex: WebGlTexture,
    bone_tex_tag: u64,
    bone_f32: Float32Array,
    skin_ubo: Option<(WebGlBuffer, u64)>,
    skin_ubo_cursor: usize,
    skin_ubo_offset: u32,
    skin_matrices: Vec<Mat4>,
    skin_rows: Vec<[f32; 12]>,
    has_non_uniform_scale: bool,
    skin_dirty: bool,
    pose_rev: u64,
    bone_tex_contents: BoneTexContents,
}

impl GlSkinPalette {
    fn new(gl: &GL, entries: Vec<(usize, usize)>, state: &mut GlState) -> Result<Self> {
        let mut pal = Self::new_with_count(gl, entries.len(), state)?;
        pal.entries = entries;
        Ok(pal)
    }

    #[inline(never)]
    fn new_with_count(gl: &GL, joint_count: usize, state: &mut GlState) -> Result<Self> {
        let bone_tex = create_bone_texture(gl, joint_count, state)?;
        let bone_f32 = Float32Array::new_with_length(usize_u32(joint_count.max(1) * 16));
        Ok(Self {
            entries: Vec::new(),
            bone_tex,
            bone_tex_tag: state.alloc_tag(),
            bone_f32,
            skin_ubo: None,
            skin_ubo_cursor: 0,
            skin_ubo_offset: 0,
            skin_matrices: vec![Mat4::IDENTITY; joint_count],
            skin_rows: vec![
                [1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0];
                joint_count
            ],
            has_non_uniform_scale: false,
            skin_dirty: true,
            pose_rev: 1,
            bone_tex_contents: BoneTexContents::Empty,
        })
    }

    fn mark_dirty(&mut self) {
        self.skin_dirty = true;
        self.bone_tex_contents = BoneTexContents::Empty;
        self.pose_rev = self.pose_rev.wrapping_add(1);
    }

    fn pack_skin_rows(&mut self) {
        self.skin_rows.resize(self.skin_matrices.len(), [0.0; 12]);
        let mut non_uniform = false;
        for (dst, m) in self.skin_rows.iter_mut().zip(&self.skin_matrices) {
            let c0 = m.x_axis.truncate();
            let c1 = m.y_axis.truncate();
            let c2 = m.z_axis.truncate();
            let t = m.w_axis.truncate();
            *dst = [
                c0.x, c1.x, c2.x, t.x, c0.y, c1.y, c2.y, t.y, c0.z, c1.z, c2.z, t.z,
            ];
            if !non_uniform {
                let l0 = c0.length_squared();
                let l1 = c1.length_squared();
                let l2 = c2.length_squared();
                let tol = 1e-3 * l0.max(1e-6);
                if (l0 - l1).abs() > tol
                    || (l0 - l2).abs() > tol
                    || c0.dot(c1).abs() > tol
                    || c0.dot(c2).abs() > tol
                    || c1.dot(c2).abs() > tol
                    || c0.dot(c1.cross(c2)) < 0.0
                {
                    non_uniform = true;
                }
            }
        }
        self.has_non_uniform_scale = non_uniform;
    }

    fn destroy(&self, gl: &GL) {
        gl.delete_texture(Some(&self.bone_tex));
        if let Some((ubo, _)) = &self.skin_ubo {
            gl.delete_buffer(Some(ubo));
        }
    }
}

struct SharedPackedSkinMesh {
    packed_vbo: WebGlBuffer,
    #[cfg(feature = "extras")]
    packed_ibo: WebGlBuffer,
    #[cfg(feature = "extras")]
    packed_vao: WebGlVertexArrayObject,
    #[cfg(feature = "extras")]
    packed_vao_tag: u64,
    #[cfg(feature = "extras")]
    index_type: u32,
}

struct GlActorSkin {
    packed: std::rc::Rc<SharedPackedSkinMesh>,
    palettes: Vec<GlSkinPalette>,
}

impl GlActorSkin {
    fn destroy(self, gl: &GL) {
        if std::rc::Rc::strong_count(&self.packed) == 1 {
            #[cfg(feature = "extras")]
            {
                gl.delete_vertex_array(Some(&self.packed.packed_vao));
                gl.delete_buffer(Some(&self.packed.packed_ibo));
            }
            gl.delete_buffer(Some(&self.packed.packed_vbo));
        }
        for palette in &self.palettes {
            palette.destroy(gl);
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum GlSkinSource {
    Actor {
        actor: usize,
        palette: usize,
    },
    Sidecar {
        #[allow(dead_code)]
        actor: usize,
        sidecar: usize,
    },
    Standalone {
        skin_id: usize,
    },
}

struct GlSidecarSkin {
    active: bool,
    actor: usize,
    geom_idx: usize,
    instance_idx: usize,
    follow_actor: bool,
    binds: Vec<(usize, Mat4)>,
    packed_bytes: Vec<u8>,
    max_bones: u8,
    extents: Vec<(u8, Bounds)>,
    packed_vbo: WebGlBuffer,
    palette: GlSkinPalette,
}

impl GlSidecarSkin {
    fn refresh_from_actor(&mut self, actor: &Actor) {
        if !self.active {
            return;
        }
        if let Some(rig) = actor.rig.as_ref() {
            for (&(node_idx, inv_bind), dst) in
                self.binds.iter().zip(self.palette.skin_matrices.iter_mut())
            {
                let world = rig.committed_world(node_idx).unwrap_or(Mat4::IDENTITY);
                *dst = world * inv_bind;
            }
            self.palette.mark_dirty();
        }
    }

    fn destroy(&self, gl: &GL) {
        if !self.active {
            return;
        }
        gl.delete_buffer(Some(&self.packed_vbo));
        self.palette.destroy(gl);
    }
}

struct StandaloneGlSkin {
    geom_indices: Vec<usize>,
    #[allow(clippy::type_complexity)]
    geom_packed: Vec<(usize, Vec<u8>, u8, Vec<(u8, Bounds)>)>,
    palette: GlSkinPalette,
}

impl StandaloneGlSkin {
    fn destroy(&self, gl: &GL) {
        self.palette.destroy(gl);
    }
}

struct GlSkinStream {
    source: GlSkinSource,
    override_vbo: Option<WebGlBuffer>,
    local_geom: Option<usize>,
    start_byte_offset: i32,
    vert_byte_offset: i32,
    max_bones: u8,
    extents: Vec<(u8, Bounds)>,
    #[cfg(feature = "extras")]
    opt_indices: Vec<u32>,
    #[cfg(feature = "extras")]
    new_to_old: Option<Vec<usize>>,
}

impl GlSkinStream {
    #[inline(never)]
    fn simple(
        source: GlSkinSource,
        override_vbo: Option<WebGlBuffer>,
        max_bones: u8,
        extents: Vec<(u8, Bounds)>,
    ) -> Self {
        Self {
            source,
            override_vbo,
            local_geom: None,
            start_byte_offset: 0,
            vert_byte_offset: 0,
            max_bones,
            extents,
            #[cfg(feature = "extras")]
            opt_indices: Vec::new(),
            #[cfg(feature = "extras")]
            new_to_old: None,
        }
    }
}

#[derive(Default)]
struct GlSkins {
    actors: Vec<Option<GlActorSkin>>,
    sidecars: Vec<GlSidecarSkin>,
    standalone: Vec<StandaloneGlSkin>,
    streams: Vec<Option<GlSkinStream>>,
    #[cfg(feature = "extras")]
    projected_geoms: Vec<bool>,
    bytes: usize,
    independent: bool,
}

impl GlSkins {
    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    fn register_sidecar(
        &mut self,
        plan: &mut Plan,
        actor_ref: Option<&Actor>,
        actor_id: usize,
        geom_idx: usize,
        instance_idx: usize,
        follow_actor: bool,
        binds: Vec<(usize, Mat4)>,
        packed_bytes: Vec<u8>,
        max_bones: u8,
        extents: Vec<(u8, Bounds)>,
        packed_vbo: WebGlBuffer,
        palette: GlSkinPalette,
    ) {
        let palette_len = palette.skin_matrices.len();
        let mut sidecar = GlSidecarSkin {
            active: true,
            actor: actor_id,
            geom_idx,
            instance_idx,
            follow_actor,
            binds,
            packed_bytes,
            max_bones,
            extents: extents.clone(),
            packed_vbo,
            palette,
        };
        if let Some(actor) = actor_ref {
            sidecar.refresh_from_actor(actor);
        }
        let anim_bounds = animated_bounds(&extents, &sidecar.palette.skin_matrices);
        plan.update_bound(geom_idx, anim_bounds);
        let sidecar_idx = self.sidecars.len();
        self.bytes += palette_len * size_of::<Mat4>();
        self.sidecars.push(sidecar);
        self.streams[geom_idx] = Some(GlSkinStream::simple(
            GlSkinSource::Sidecar {
                actor: actor_id,
                sidecar: sidecar_idx,
            },
            None,
            max_bones,
            extents,
        ));
    }
    #[allow(clippy::too_many_lines)]
    fn new(
        gl: &GL,
        actors: &[Actor],
        meshes: &mut [GlMesh],
        scene: &Scene,
        plan: &mut Plan,
        optimize_cache: bool,
        state: &mut GlState,
    ) -> Result<Self> {
        let mut this = Self::default();
        this.streams.resize_with(meshes.len(), || None);
        #[cfg(feature = "extras")]
        this.projected_geoms.resize(meshes.len(), false);
        state.unbind_vao(gl);

        for (actor_id, actor) in actors.iter().enumerate() {
            let Some(rig) = actor.rig.as_ref().filter(|r| r.gpu_compatible()) else {
                this.actors.push(None);
                continue;
            };

            let (mut palettes, skin_to_palette, remaps): (
                Vec<GlSkinPalette>,
                Vec<Option<usize>>,
                Vec<Vec<u8>>,
            ) = if let Some(unified) = compact_actor_joints(rig) {
                let skin_count = unified.remaps.len();
                let palette = GlSkinPalette::new(gl, unified.entries, state)?;
                this.bytes += palette.entries.len() * size_of::<Mat4>();
                (vec![palette], vec![Some(0); skin_count], unified.remaps)
            } else {
                let mut max_skin = 0usize;
                for (_, skin, _, _) in rig.gpu_bindings() {
                    max_skin = max_skin.max(skin + 1);
                }
                let mut per_skin_palettes = Vec::new();
                let mut mapping = vec![None; max_skin];
                let mut skin_remaps = vec![Vec::new(); max_skin];
                for (_, skin, _, _) in rig.gpu_bindings() {
                    if mapping[skin].is_some() {
                        continue;
                    }
                    let (active, remap) = compact_active_joints(rig, skin);
                    let entries: Vec<(usize, usize)> =
                        active.into_iter().map(|orig| (skin, orig)).collect();
                    let palette = GlSkinPalette::new(gl, entries, state)?;
                    this.bytes += palette.entries.len() * size_of::<Mat4>();
                    let idx = per_skin_palettes.len();
                    per_skin_palettes.push(palette);
                    mapping[skin] = Some(idx);
                    skin_remaps[skin] = remap;
                }
                (per_skin_palettes, mapping, skin_remaps)
            };

            // Fast path for cloned actors: share packed GPU VBO/IBO/VAO via Rc without
            // re-running vertex-cache optimization or allocating duplicate GPU buffers!
            let packed = if let Some(tmpl_id) = actor.cloned_from
                && tmpl_id < this.actors.len()
                && let Some(tmpl_skin) = this.actors[tmpl_id].as_ref()
                && actors[tmpl_id].geometry.len() == actor.geometry.len()
            {
                let shared_packed = std::rc::Rc::clone(&tmpl_skin.packed);
                let tmpl_geom_start = actors[tmpl_id].geometry.start;
                for (local_geom, skin, _, _) in rig.gpu_bindings() {
                    let geom_index = actor.geometry.start + local_geom;
                    let src_geom_index = tmpl_geom_start + local_geom;
                    let palette_idx = skin_to_palette[skin].expect("skin mapped to palette");
                    meshes[geom_index].white = meshes[src_geom_index].white;
                    meshes[geom_index].has_normals = meshes[src_geom_index].has_normals;
                    #[cfg(feature = "extras")]
                    {
                        meshes[geom_index].reordered = meshes[src_geom_index].reordered;
                    }
                    meshes[geom_index].fp_body_draw_count =
                        rig.first_person_body_index_count(local_geom).map(usize_i32);
                    if let Some(src_stream) = this.streams[src_geom_index].as_ref() {
                        let cloned_stream = GlSkinStream {
                            source: GlSkinSource::Actor {
                                actor: actor_id,
                                palette: palette_idx,
                            },
                            override_vbo: None,
                            local_geom: Some(local_geom),
                            start_byte_offset: src_stream.start_byte_offset,
                            vert_byte_offset: src_stream.vert_byte_offset,
                            max_bones: src_stream.max_bones,
                            extents: src_stream.extents.clone(),
                            #[cfg(feature = "extras")]
                            opt_indices: src_stream.opt_indices.clone(),
                            #[cfg(feature = "extras")]
                            new_to_old: src_stream.new_to_old.clone(),
                        };
                        this.streams[geom_index] = Some(cloned_stream);
                        #[cfg(feature = "extras")]
                        {
                            this.projected_geoms[geom_index] = this.projected_geoms[src_geom_index];
                        }
                    }
                }
                shared_packed
            } else {
                let total_verts: usize = rig.gpu_bindings().map(|(_, _, rest, _)| rest.len()).sum();
                let mut packed_verts = Vec::with_capacity(total_verts);
                #[cfg(feature = "extras")]
                let mut packed_indices = Vec::new();
                #[cfg(feature = "extras")]
                let index_bytes: i32 = if compact_indices(total_verts) { 2 } else { 4 };

                for (local_geom, skin, rest, influences) in rig.gpu_bindings() {
                    let geom_index = actor.geometry.start + local_geom;
                    let remap = &remaps[skin];
                    let palette_idx = skin_to_palette[skin].expect("skin mapped to palette");

                    let vert_byte_offset =
                        usize_i32(packed_verts.len() * size_of::<CompactSkinVertex>());
                    #[cfg(feature = "extras")]
                    let start_byte_offset = usize_i32(packed_indices.len()) * index_bytes;
                    #[cfg(not(feature = "extras"))]
                    let start_byte_offset = 0i32;

                    let mut max_bones = 1u8;
                    #[cfg(feature = "extras")]
                    let (use_opt, opt_indices, new_to_old_opt) = {
                        let orig_indices = &scene.geometries[geom_index].indices;
                        let vert_base = u32::try_from(packed_verts.len())
                            .expect("validated skin vertex budget");
                        let is_blended = scene.instances.iter().any(|inst| {
                            inst.geometry == geom_index
                                && scene.materials[inst.material].is_blended()
                        });
                        let use_opt = optimize_cache && !is_blended;
                        if use_opt {
                            let mut opt_indices = optimize_skinned_vertex_cache_partitioned(
                                orig_indices,
                                influences,
                                rest.len(),
                                rig.first_person_body_index_count(local_geom),
                            );
                            let new_to_old = optimize_vertex_fetch(&mut opt_indices, rest.len());
                            for &old_idx in &new_to_old {
                                let (packed, active) =
                                    pack_skin_vertex(&rest[old_idx], &influences[old_idx], remap);
                                max_bones = max_bones.max(active);
                                packed_verts.push(packed);
                            }
                            packed_indices.extend(opt_indices.iter().map(|&i| i + vert_base));
                            (true, opt_indices, Some(new_to_old))
                        } else {
                            for (v, inf) in rest.iter().zip(influences.iter()) {
                                let (packed, active) = pack_skin_vertex(v, inf, remap);
                                max_bones = max_bones.max(active);
                                packed_verts.push(packed);
                            }
                            packed_indices.extend(orig_indices.iter().map(|&i| i + vert_base));
                            (false, Vec::new(), None)
                        }
                    };
                    #[cfg(not(feature = "extras"))]
                    {
                        let _ = (optimize_cache, scene);
                        for (v, inf) in rest.iter().zip(influences.iter()) {
                            let (packed, active) = pack_skin_vertex(v, inf, remap);
                            max_bones = max_bones.max(active);
                            packed_verts.push(packed);
                        }
                    }

                    let mesh = &mut meshes[geom_index];
                    mesh.white = all_white(rest);
                    mesh.has_normals = all_have_normals(rest);
                    #[cfg(feature = "extras")]
                    {
                        mesh.reordered = use_opt;
                    }
                    mesh.fp_body_draw_count =
                        rig.first_person_body_index_count(local_geom).map(usize_i32);

                    let extents = joint_bounds_compact(
                        rest,
                        influences,
                        remap,
                        palettes[palette_idx].entries.len(),
                    );
                    if let Some(slot) = this.streams.get_mut(geom_index) {
                        *slot = Some(GlSkinStream {
                            source: GlSkinSource::Actor {
                                actor: actor_id,
                                palette: palette_idx,
                            },
                            override_vbo: None,
                            local_geom: Some(local_geom),
                            start_byte_offset,
                            vert_byte_offset,
                            max_bones,
                            extents,
                            #[cfg(feature = "extras")]
                            opt_indices,
                            #[cfg(feature = "extras")]
                            new_to_old: new_to_old_opt,
                        });
                    }
                    #[cfg(feature = "extras")]
                    {
                        this.projected_geoms[geom_index] = mesh.white;
                    }
                }

                let vertex_buffer = create_buffer_data(
                    gl,
                    GL::ARRAY_BUFFER,
                    bytemuck::cast_slice(&packed_verts),
                    GL::STATIC_DRAW,
                )?;
                #[cfg(feature = "extras")]
                let (index_buffer, packed_index_type, vertex_array) = {
                    let index_buffer = gl
                        .create_buffer()
                        .context("failed to allocate packed skin IBO")?;
                    let packed_index_type =
                        upload_index_data(gl, &index_buffer, &packed_indices, packed_verts.len());

                    let vertex_array = gl
                        .create_vertex_array()
                        .context("failed to allocate packed skin VAO")?;
                    let stride = usize_i32(size_of::<CompactSkinVertex>());
                    gl.bind_vertex_array(Some(&vertex_array));
                    gl.bind_buffer(GL::ELEMENT_ARRAY_BUFFER, Some(&index_buffer));
                    gl.bind_buffer(GL::ARRAY_BUFFER, Some(&vertex_buffer));
                    gl.enable_vertex_attrib_array(0);
                    gl.vertex_attrib_pointer_with_i32(0, 3, GL::FLOAT, false, stride, 0);
                    gl.enable_vertex_attrib_array(2);
                    gl.vertex_attrib_pointer_with_i32(2, 2, GL::FLOAT, false, stride, 12);
                    gl.enable_vertex_attrib_array(11);
                    gl.vertex_attrib_i_pointer_with_i32(11, 4, GL::UNSIGNED_BYTE, stride, 20);
                    gl.enable_vertex_attrib_array(12);
                    gl.vertex_attrib_pointer_with_i32(12, 4, GL::UNSIGNED_SHORT, true, stride, 24);
                    gl.bind_vertex_array(None);
                    (index_buffer, packed_index_type, vertex_array)
                };

                std::rc::Rc::new(SharedPackedSkinMesh {
                    packed_vbo: vertex_buffer,
                    #[cfg(feature = "extras")]
                    packed_ibo: index_buffer,
                    #[cfg(feature = "extras")]
                    packed_vao: vertex_array,
                    #[cfg(feature = "extras")]
                    packed_vao_tag: state.alloc_tag(),
                    #[cfg(feature = "extras")]
                    index_type: packed_index_type,
                })
            };

            for palette in &mut palettes {
                actor.write_skin_palette(&palette.entries, &mut palette.skin_matrices);
                palette.mark_dirty();
            }
            for geom_index in actor.geometry.clone() {
                if let Some(stream) = this.streams.get(geom_index).and_then(Option::as_ref)
                    && let GlSkinSource::Actor { palette, .. } = stream.source
                {
                    let mats = &palettes[palette].skin_matrices;
                    plan.update_bound(geom_index, animated_bounds(&stream.extents, mats));
                }
            }
            this.actors.push(Some(GlActorSkin { packed, palettes }));
        }

        Ok(this)
    }

    fn active(&self, actor_id: usize) -> bool {
        self.actors.get(actor_id).is_some_and(Option::is_some)
    }

    #[allow(clippy::unused_self)]
    fn new_to_old(&self, geom_idx: usize) -> Option<&[usize]> {
        #[cfg(feature = "extras")]
        {
            self.streams
                .get(geom_idx)
                .and_then(Option::as_ref)
                .and_then(|s| s.new_to_old.as_deref())
        }
        #[cfg(not(feature = "extras"))]
        {
            let _ = geom_idx;
            None
        }
    }

    fn ensure_geometry_len(&mut self, len: usize) {
        if self.streams.len() < len {
            self.streams.resize_with(len, || None);
        }
        #[cfg(feature = "extras")]
        if self.projected_geoms.len() < len {
            self.projected_geoms.resize(len, false);
        }
    }

    fn packed_vbo_for_stream<'a>(&'a self, stream: &'a GlSkinStream) -> &'a WebGlBuffer {
        if let Some(vbo) = &stream.override_vbo {
            return vbo;
        }
        match stream.source {
            GlSkinSource::Actor { actor, .. } => {
                &self.actors[actor]
                    .as_ref()
                    .expect("mounted GPU actor")
                    .packed
                    .packed_vbo
            }
            GlSkinSource::Sidecar { sidecar, .. } => &self.sidecars[sidecar].packed_vbo,
            GlSkinSource::Standalone { .. } => {
                unreachable!("standalone skins always carry an override_vbo")
            }
        }
    }

    fn palette_mut(&mut self, source: GlSkinSource) -> &mut GlSkinPalette {
        match source {
            GlSkinSource::Actor { actor, palette } => {
                &mut self.actors[actor]
                    .as_mut()
                    .expect("mounted GPU actor")
                    .palettes[palette]
            }
            GlSkinSource::Sidecar { sidecar, .. } => &mut self.sidecars[sidecar].palette,
            GlSkinSource::Standalone { skin_id } => &mut self.standalone[skin_id].palette,
        }
    }

    fn palette_matrices(&self, source: GlSkinSource) -> &[Mat4] {
        match source {
            GlSkinSource::Actor { actor, palette } => {
                &self.actors[actor]
                    .as_ref()
                    .expect("mounted GPU actor")
                    .palettes[palette]
                    .skin_matrices
            }
            GlSkinSource::Sidecar { sidecar, .. } => &self.sidecars[sidecar].palette.skin_matrices,
            GlSkinSource::Standalone { skin_id } => &self.standalone[skin_id].palette.skin_matrices,
        }
    }

    fn refresh_bounds_for_actor(
        &self,
        actor: &Actor,
        actor_id: usize,
        morphs: &[Option<GlMorphTarget>],
        plan: &mut Plan,
    ) {
        let Some(Some(actor_skin)) = self.actors.get(actor_id) else {
            return;
        };
        for geom_index in actor.geometry.clone() {
            if let Some(stream) = self.streams.get(geom_index).and_then(Option::as_ref)
                && let GlSkinSource::Actor { palette, .. } = stream.source
            {
                let mats = &actor_skin.palettes[palette].skin_matrices;
                let base = animated_bounds(&stream.extents, mats);
                let morph = morphs.get(geom_index).and_then(Option::as_ref);
                plan.update_bound(geom_index, inflate_bound_for_morph(base, morph));
            }
        }
    }

    fn refresh_sidecars_for_actor(
        &mut self,
        actor: &Actor,
        actor_id: usize,
        morphs: &[Option<GlMorphTarget>],
        plan: &mut Plan,
    ) {
        for sidecar in &mut self.sidecars {
            if !sidecar.active || sidecar.actor != actor_id {
                continue;
            }
            sidecar.refresh_from_actor(actor);
            let geom_index = sidecar.geom_idx;
            if let Some(stream) = self.streams.get(geom_index).and_then(Option::as_ref) {
                let base = animated_bounds(&stream.extents, &sidecar.palette.skin_matrices);
                let morph = morphs.get(geom_index).and_then(Option::as_ref);
                plan.update_bound(geom_index, inflate_bound_for_morph(base, morph));
            }
        }
    }

    fn refresh_sidecar_and_standalone_bounds(
        &self,
        morphs: &[Option<GlMorphTarget>],
        plan: &mut Plan,
    ) {
        for sidecar in &self.sidecars {
            if !sidecar.active {
                continue;
            }
            let geom_index = sidecar.geom_idx;
            if let Some(stream) = self.streams.get(geom_index).and_then(Option::as_ref) {
                let base = animated_bounds(&stream.extents, &sidecar.palette.skin_matrices);
                let morph = morphs.get(geom_index).and_then(Option::as_ref);
                plan.update_bound(geom_index, inflate_bound_for_morph(base, morph));
            }
        }
        for skin in &self.standalone {
            for &geom_index in &skin.geom_indices {
                if let Some(stream) = self.streams.get(geom_index).and_then(Option::as_ref) {
                    let base = animated_bounds(&stream.extents, &skin.palette.skin_matrices);
                    let morph = morphs.get(geom_index).and_then(Option::as_ref);
                    plan.update_bound(geom_index, inflate_bound_for_morph(base, morph));
                }
            }
        }
    }

    fn destroy(&mut self, gl: &GL) {
        for actor in self.actors.drain(..).flatten() {
            actor.destroy(gl);
        }
        for sidecar in &self.sidecars {
            sidecar.destroy(gl);
        }
        for skin in &self.standalone {
            skin.destroy(gl);
        }
        for stream in self.streams.iter().flatten() {
            if let Some(vbo) = &stream.override_vbo {
                gl.delete_buffer(Some(vbo));
            }
        }
    }
}

struct GlDepthResolve {
    fbo: WebGlFramebuffer,
    tex: (WebGlTexture, u64),
}

impl GlDepthResolve {
    fn new(gl: &GL, size: [u32; 2], state: &mut GlState) -> Result<Self> {
        let width = gl_i32(size[0]);
        let height = gl_i32(size[1]);
        let tex = gl
            .create_texture()
            .context("failed to allocate resolve depth texture")?;
        let unit = state.flush_active_unit();
        state.tex_tags[unit] = u64::MAX;
        gl.bind_texture(GL::TEXTURE_2D, Some(&tex));
        gl.tex_storage_2d(GL::TEXTURE_2D, 1, GL::DEPTH_COMPONENT24, width, height);
        tex_params_2d(
            gl,
            GL::NEAREST,
            GL::NEAREST,
            GL::CLAMP_TO_EDGE,
            GL::CLAMP_TO_EDGE,
        );
        gl.tex_parameteri(GL::TEXTURE_2D, GL::TEXTURE_COMPARE_MODE, gl_i32(GL::NONE));
        gl.bind_texture(GL::TEXTURE_2D, None);
        state.tex_tags[unit] = 0;

        let fbo = match gl
            .create_framebuffer()
            .context("failed to allocate resolve depth framebuffer")
        {
            Ok(fbo) => fbo,
            Err(err) => {
                gl.delete_texture(Some(&tex));
                return Err(err);
            }
        };
        gl.bind_framebuffer(GL::FRAMEBUFFER, Some(&fbo));
        gl.framebuffer_texture_2d(
            GL::FRAMEBUFFER,
            GL::DEPTH_ATTACHMENT,
            GL::TEXTURE_2D,
            Some(&tex),
            0,
        );
        gl.draw_buffers(&Array::of1(&JsValue::from(GL::NONE)));
        gl.read_buffer(GL::NONE);
        let status = gl.check_framebuffer_status(GL::FRAMEBUFFER);
        gl.bind_framebuffer(GL::FRAMEBUFFER, None);
        if status != GL::FRAMEBUFFER_COMPLETE {
            gl.delete_framebuffer(Some(&fbo));
            gl.delete_texture(Some(&tex));
            let _ = status;
            return Err(anyhow!("resolve depth framebuffer incomplete"));
        }
        Ok(Self {
            fbo,
            tex: (tex, state.alloc_tag()),
        })
    }

    fn destroy(&self, gl: &GL) {
        gl.delete_framebuffer(Some(&self.fbo));
        gl.delete_texture(Some(&self.tex.0));
    }
}

struct GlTargets {
    msaa_fbo: WebGlFramebuffer,
    msaa_color: WebGlRenderbuffer,
    msaa_depth: WebGlRenderbuffer,
    resolve_fbo: WebGlFramebuffer,
    resolve_tex: (WebGlTexture, u64),
    resolve_depth: Option<GlDepthResolve>,
    #[cfg(feature = "extras")]
    resolve_color_depth_fbo: Option<WebGlFramebuffer>,
    hdr: bool,
    linear_resolve: bool,
}

impl GlTargets {
    fn new(
        gl: &GL,
        size: [u32; 2],
        samples: i32,
        want_hdr: bool,
        linear_resolve: bool,
        state: &mut GlState,
    ) -> Result<Self> {
        state.flush();
        #[cfg(feature = "extras")]
        if want_hdr {
            if let Ok(hdr_targets) =
                Self::build(gl, size, samples, GL::RGBA16F, true, linear_resolve, state)
            {
                return Ok(hdr_targets);
            }
            if samples > 1
                && let Ok(hdr_1x) =
                    Self::build(gl, size, 1, GL::RGBA16F, true, linear_resolve, state)
            {
                return Ok(hdr_1x);
            }
        }
        #[cfg(not(feature = "extras"))]
        let _ = want_hdr;
        Self::build(gl, size, samples, GL::RGBA8, false, linear_resolve, state)
    }

    fn build_msaa(
        gl: &GL,
        width: i32,
        height: i32,
        samples: i32,
        internal_format: u32,
    ) -> Result<(WebGlFramebuffer, WebGlRenderbuffer, WebGlRenderbuffer)> {
        let msaa_color = gl
            .create_renderbuffer()
            .context("failed to allocate MSAA color renderbuffer")?;
        gl.bind_renderbuffer(GL::RENDERBUFFER, Some(&msaa_color));
        gl.renderbuffer_storage_multisample(
            GL::RENDERBUFFER,
            samples,
            internal_format,
            width,
            height,
        );

        let msaa_depth = gl
            .create_renderbuffer()
            .context("failed to allocate MSAA depth renderbuffer")?;
        gl.bind_renderbuffer(GL::RENDERBUFFER, Some(&msaa_depth));
        gl.renderbuffer_storage_multisample(
            GL::RENDERBUFFER,
            samples,
            GL::DEPTH_COMPONENT24,
            width,
            height,
        );
        gl.bind_renderbuffer(GL::RENDERBUFFER, None);

        let msaa_fbo = gl
            .create_framebuffer()
            .context("failed to allocate MSAA framebuffer")?;
        gl.bind_framebuffer(GL::FRAMEBUFFER, Some(&msaa_fbo));
        gl.framebuffer_renderbuffer(
            GL::FRAMEBUFFER,
            GL::COLOR_ATTACHMENT0,
            GL::RENDERBUFFER,
            Some(&msaa_color),
        );
        gl.framebuffer_renderbuffer(
            GL::FRAMEBUFFER,
            GL::DEPTH_ATTACHMENT,
            GL::RENDERBUFFER,
            Some(&msaa_depth),
        );
        let msaa_status = gl.check_framebuffer_status(GL::FRAMEBUFFER);
        if msaa_status != GL::FRAMEBUFFER_COMPLETE {
            gl.bind_framebuffer(GL::FRAMEBUFFER, None);
            gl.delete_framebuffer(Some(&msaa_fbo));
            gl.delete_renderbuffer(Some(&msaa_color));
            gl.delete_renderbuffer(Some(&msaa_depth));
            let _ = msaa_status;
            return Err(anyhow!("MSAA framebuffer incomplete"));
        }
        Ok((msaa_fbo, msaa_color, msaa_depth))
    }

    fn build(
        gl: &GL,
        size: [u32; 2],
        samples: i32,
        internal_format: u32,
        hdr: bool,
        linear_resolve: bool,
        state: &mut GlState,
    ) -> Result<Self> {
        let width = gl_i32(size[0]);
        let height = gl_i32(size[1]);
        let (msaa_fbo, msaa_color, msaa_depth) =
            Self::build_msaa(gl, width, height, samples, internal_format)?;

        let resolve_tex = gl
            .create_texture()
            .context("failed to allocate resolve texture")?;
        let unit = state.flush_active_unit();
        state.tex_tags[unit] = u64::MAX;
        gl.bind_texture(GL::TEXTURE_2D, Some(&resolve_tex));
        gl.tex_storage_2d(GL::TEXTURE_2D, 1, internal_format, width, height);
        let filter = if linear_resolve {
            GL::LINEAR
        } else {
            GL::NEAREST
        };
        tex_params_2d(gl, filter, filter, GL::CLAMP_TO_EDGE, GL::CLAMP_TO_EDGE);
        gl.bind_texture(GL::TEXTURE_2D, None);
        state.tex_tags[unit] = 0;

        let resolve_fbo = gl
            .create_framebuffer()
            .context("failed to allocate resolve framebuffer")?;
        gl.bind_framebuffer(GL::FRAMEBUFFER, Some(&resolve_fbo));
        gl.framebuffer_texture_2d(
            GL::FRAMEBUFFER,
            GL::COLOR_ATTACHMENT0,
            GL::TEXTURE_2D,
            Some(&resolve_tex),
            0,
        );
        let resolve_status = gl.check_framebuffer_status(GL::FRAMEBUFFER);
        gl.bind_framebuffer(GL::FRAMEBUFFER, None);
        if resolve_status != GL::FRAMEBUFFER_COMPLETE {
            gl.delete_framebuffer(Some(&resolve_fbo));
            gl.delete_texture(Some(&resolve_tex));
            gl.delete_framebuffer(Some(&msaa_fbo));
            gl.delete_renderbuffer(Some(&msaa_color));
            gl.delete_renderbuffer(Some(&msaa_depth));
            let _ = resolve_status;
            return Err(anyhow!("resolve framebuffer incomplete"));
        }

        Ok(Self {
            msaa_fbo,
            msaa_color,
            msaa_depth,
            resolve_fbo,
            resolve_tex: (resolve_tex, state.alloc_tag()),
            resolve_depth: None,
            #[cfg(feature = "extras")]
            resolve_color_depth_fbo: None,
            hdr,
            linear_resolve,
        })
    }

    fn ensure_depth(&mut self, gl: &GL, size: [u32; 2], state: &mut GlState) -> Result<()> {
        if self.resolve_depth.is_none() {
            self.resolve_depth = Some(GlDepthResolve::new(gl, size, state)?);
        }
        Ok(())
    }

    #[cfg(feature = "extras")]
    fn ensure_splat_fbo(&mut self, gl: &GL) -> Result<&WebGlFramebuffer> {
        if self.resolve_color_depth_fbo.is_none() {
            let depth = self
                .resolve_depth
                .as_ref()
                .context("resolved depth missing for splat FBO")?;
            let fbo = gl
                .create_framebuffer()
                .context("failed to allocate 1x splat composite framebuffer")?;
            gl.bind_framebuffer(GL::FRAMEBUFFER, Some(&fbo));
            gl.framebuffer_texture_2d(
                GL::FRAMEBUFFER,
                GL::COLOR_ATTACHMENT0,
                GL::TEXTURE_2D,
                Some(&self.resolve_tex.0),
                0,
            );
            gl.framebuffer_texture_2d(
                GL::FRAMEBUFFER,
                GL::DEPTH_ATTACHMENT,
                GL::TEXTURE_2D,
                Some(&depth.tex.0),
                0,
            );
            let status = gl.check_framebuffer_status(GL::FRAMEBUFFER);
            gl.bind_framebuffer(GL::FRAMEBUFFER, None);
            if status != GL::FRAMEBUFFER_COMPLETE {
                gl.delete_framebuffer(Some(&fbo));
                let _ = status;
                return Err(anyhow!("splat composite framebuffer incomplete"));
            }
            self.resolve_color_depth_fbo = Some(fbo);
        }
        Ok(self
            .resolve_color_depth_fbo
            .as_ref()
            .expect("splat FBO initialized"))
    }

    fn destroy(&self, gl: &GL) {
        #[cfg(feature = "extras")]
        if let Some(fbo) = &self.resolve_color_depth_fbo {
            gl.delete_framebuffer(Some(fbo));
        }
        gl.delete_framebuffer(Some(&self.msaa_fbo));
        gl.delete_renderbuffer(Some(&self.msaa_color));
        gl.delete_renderbuffer(Some(&self.msaa_depth));
        gl.delete_framebuffer(Some(&self.resolve_fbo));
        gl.delete_texture(Some(&self.resolve_tex.0));
        if let Some(depth) = &self.resolve_depth {
            depth.destroy(gl);
        }
    }
}

struct GlRefractionTarget {
    fbo: WebGlFramebuffer,
    tex: (WebGlTexture, u64),
    size: [u32; 2],
    hdr: bool,
}

impl GlRefractionTarget {
    fn new(gl: &GL, size: [u32; 2], hdr: bool, state: &mut GlState) -> Result<Self> {
        let width = gl_i32(size[0]);
        let height = gl_i32(size[1]);
        let max_dim = size[0].max(size[1]).max(1);
        let levels = gl_i32(u32::BITS - max_dim.leading_zeros());
        let internal = if hdr { GL::RGBA16F } else { GL::RGBA8 };
        let tex = gl
            .create_texture()
            .context("failed to allocate refraction texture")?;
        let unit = state.flush_active_unit();
        state.tex_tags[unit] = u64::MAX;
        gl.bind_texture(GL::TEXTURE_2D, Some(&tex));
        gl.tex_storage_2d(GL::TEXTURE_2D, levels, internal, width, height);
        tex_params_2d(
            gl,
            GL::LINEAR_MIPMAP_LINEAR,
            GL::LINEAR,
            GL::CLAMP_TO_EDGE,
            GL::CLAMP_TO_EDGE,
        );
        gl.bind_texture(GL::TEXTURE_2D, None);
        state.tex_tags[unit] = 0;

        let fbo = match gl
            .create_framebuffer()
            .context("failed to allocate refraction framebuffer")
        {
            Ok(fbo) => fbo,
            Err(err) => {
                gl.delete_texture(Some(&tex));
                return Err(err);
            }
        };
        gl.bind_framebuffer(GL::FRAMEBUFFER, Some(&fbo));
        gl.framebuffer_texture_2d(
            GL::FRAMEBUFFER,
            GL::COLOR_ATTACHMENT0,
            GL::TEXTURE_2D,
            Some(&tex),
            0,
        );
        let status = gl.check_framebuffer_status(GL::FRAMEBUFFER);
        gl.bind_framebuffer(GL::FRAMEBUFFER, None);
        if status != GL::FRAMEBUFFER_COMPLETE {
            gl.delete_framebuffer(Some(&fbo));
            gl.delete_texture(Some(&tex));
            let _ = status;
            return Err(anyhow!("refraction framebuffer incomplete"));
        }
        Ok(Self {
            fbo,
            tex: (tex, state.alloc_tag()),
            size,
            hdr,
        })
    }

    fn destroy(&self, gl: &GL) {
        gl.delete_framebuffer(Some(&self.fbo));
        gl.delete_texture(Some(&self.tex.0));
    }
}

struct GlLineBatch {
    vbo: WebGlBuffer,
    vao: WebGlVertexArrayObject,
    vao_tag: u64,
    capacity: usize,
    count: i32,
    cpu_data: Vec<f32>,
}

#[inline(never)]
fn create_stream_vbo_vao(
    gl: &GL,
    byte_len: usize,
    state: &mut GlState,
) -> Result<(WebGlBuffer, WebGlVertexArrayObject, u64)> {
    state.unbind_vao(gl);
    let vbo = create_buffer_sized(gl, GL::ARRAY_BUFFER, byte_len, GL::STREAM_DRAW)?;
    let vao = match gl
        .create_vertex_array()
        .context("failed to allocate overlay VAO")
    {
        Ok(vao) => vao,
        Err(err) => {
            gl.delete_buffer(Some(&vbo));
            return Err(err);
        }
    };
    Ok((vbo, vao, state.alloc_tag()))
}

impl GlLineBatch {
    fn new(gl: &GL, capacity: usize, state: &mut GlState) -> Result<Self> {
        let cap = capacity.max(2);
        let (vbo, vao, vao_tag) = create_stream_vbo_vao(gl, cap * size_of::<LineVertex>(), state)?;
        let stride = usize_i32(size_of::<LineVertex>());
        gl.bind_vertex_array(Some(&vao));
        gl.bind_buffer(GL::ARRAY_BUFFER, Some(&vbo));
        attrib_f32(gl, 0, 3, stride, 0, None);
        attrib_f32(gl, 1, 4, stride, 12, None);
        gl.bind_vertex_array(None);
        Ok(Self {
            vbo,
            vao,
            vao_tag,
            capacity: cap,
            count: 0,
            cpu_data: Vec::new(),
        })
    }

    fn destroy(&self, gl: &GL) {
        gl.delete_vertex_array(Some(&self.vao));
        gl.delete_buffer(Some(&self.vbo));
    }
}

struct GlPointBatch {
    vbo: WebGlBuffer,
    vao: WebGlVertexArrayObject,
    vao_tag: u64,
    #[allow(dead_code)]
    capacity: usize,
    count: i32,
    cpu_data: Vec<f32>,
}

impl GlPointBatch {
    #[allow(dead_code)]
    fn new(gl: &GL, capacity: usize, state: &mut GlState) -> Result<Self> {
        let cap = capacity.max(1);
        let (vbo, vao, vao_tag) = create_stream_vbo_vao(gl, cap * size_of::<PointVertex>(), state)?;
        let stride = usize_i32(size_of::<PointVertex>());
        gl.bind_vertex_array(Some(&vao));
        gl.bind_buffer(GL::ARRAY_BUFFER, Some(&vbo));
        attrib_f32(gl, 0, 4, stride, 0, None);
        attrib_f32(gl, 1, 4, stride, 16, None);
        gl.bind_vertex_array(None);
        Ok(Self {
            vbo,
            vao,
            vao_tag,
            capacity: cap,
            count: 0,
            cpu_data: Vec::new(),
        })
    }

    fn destroy(&self, gl: &GL) {
        gl.delete_vertex_array(Some(&self.vao));
        gl.delete_buffer(Some(&self.vbo));
    }
}

struct GlSpriteBatch {
    vbo: WebGlBuffer,
    vao: WebGlVertexArrayObject,
    vao_tag: u64,
    capacity: usize,
    count: i32,
    texture: Option<usize>,
    cpu_data: Vec<f32>,
}

impl GlSpriteBatch {
    fn new(gl: &GL, quad: &GlParticleQuad, capacity: usize, state: &mut GlState) -> Result<Self> {
        let cap = capacity.max(1);
        let (vbo, vao, vao_tag) =
            create_stream_vbo_vao(gl, cap * size_of::<SpriteInstance>(), state)?;
        let stride = usize_i32(size_of::<SpriteInstance>());
        gl.bind_vertex_array(Some(&vao));
        gl.bind_buffer(GL::ELEMENT_ARRAY_BUFFER, Some(&quad.ibo));
        gl.bind_buffer(GL::ARRAY_BUFFER, Some(&quad.vbo));
        attrib_f32(gl, 0, 2, 8, 0, Some(0));
        gl.bind_buffer(GL::ARRAY_BUFFER, Some(&vbo));
        attrib_f32(gl, 1, 4, stride, 0, Some(1));
        attrib_f32(gl, 2, 4, stride, 16, Some(1));
        attrib_f32(gl, 3, 4, stride, 32, Some(1));
        gl.bind_vertex_array(None);
        Ok(Self {
            vbo,
            vao,
            vao_tag,
            capacity: cap,
            count: 0,
            texture: None,
            cpu_data: Vec::new(),
        })
    }

    fn destroy(&self, gl: &GL) {
        gl.delete_vertex_array(Some(&self.vao));
        gl.delete_buffer(Some(&self.vbo));
    }
}

struct GlParticleQuad {
    vbo: WebGlBuffer,
    ibo: WebGlBuffer,
}

impl GlParticleQuad {
    fn new(gl: &GL, state: &mut GlState) -> Result<Self> {
        const QUAD_VERTS: [f32; 8] = [-0.5, -0.5, 0.5, -0.5, 0.5, 0.5, -0.5, 0.5];
        const QUAD_INDICES: [u16; 6] = [0, 1, 2, 0, 2, 3];
        state.unbind_vao(gl);
        let vbo = create_buffer_data(
            gl,
            GL::ARRAY_BUFFER,
            bytemuck::cast_slice(&QUAD_VERTS),
            GL::STATIC_DRAW,
        )?;
        let ibo = match create_buffer_data(
            gl,
            GL::ELEMENT_ARRAY_BUFFER,
            bytemuck::cast_slice(&QUAD_INDICES),
            GL::STATIC_DRAW,
        ) {
            Ok(buf) => buf,
            Err(err) => {
                gl.delete_buffer(Some(&vbo));
                return Err(err);
            }
        };
        Ok(Self { vbo, ibo })
    }

    fn destroy(&self, gl: &GL) {
        gl.delete_buffer(Some(&self.vbo));
        gl.delete_buffer(Some(&self.ibo));
    }
}

#[cfg(feature = "extras")]
struct GlParticleBatch {
    vbo: WebGlBuffer,
    vao: WebGlVertexArrayObject,
    vao_tag: u64,
    capacity: usize,
    count: i32,
    additive: bool,
}

#[cfg(feature = "extras")]
impl GlParticleBatch {
    fn new(gl: &GL, quad: &GlParticleQuad, capacity: usize, state: &mut GlState) -> Result<Self> {
        state.unbind_vao(gl);
        let cap = capacity.max(1);
        let byte_len = cap * size_of::<ParticleInstance>();
        let vbo = create_buffer_sized(gl, GL::ARRAY_BUFFER, byte_len, GL::STREAM_DRAW)?;
        let vao = match gl
            .create_vertex_array()
            .context("failed to allocate particle VAO")
        {
            Ok(vao) => vao,
            Err(err) => {
                gl.delete_buffer(Some(&vbo));
                return Err(err);
            }
        };
        let stride = usize_i32(size_of::<ParticleInstance>());
        gl.bind_vertex_array(Some(&vao));
        gl.bind_buffer(GL::ELEMENT_ARRAY_BUFFER, Some(&quad.ibo));
        gl.bind_buffer(GL::ARRAY_BUFFER, Some(&quad.vbo));
        gl.enable_vertex_attrib_array(0);
        gl.vertex_attrib_pointer_with_i32(0, 2, GL::FLOAT, false, 8, 0);
        gl.vertex_attrib_divisor(0, 0);
        gl.bind_buffer(GL::ARRAY_BUFFER, Some(&vbo));
        gl.enable_vertex_attrib_array(1);
        gl.vertex_attrib_pointer_with_i32(1, 4, GL::FLOAT, false, stride, 0);
        gl.vertex_attrib_divisor(1, 1);
        gl.enable_vertex_attrib_array(2);
        gl.vertex_attrib_pointer_with_i32(2, 4, GL::FLOAT, false, stride, 16);
        gl.vertex_attrib_divisor(2, 1);
        gl.bind_vertex_array(None);
        Ok(Self {
            vbo,
            vao,
            vao_tag: state.alloc_tag(),
            capacity: cap,
            count: 0,
            additive: false,
        })
    }

    fn destroy(&self, gl: &GL) {
        gl.delete_vertex_array(Some(&self.vao));
        gl.delete_buffer(Some(&self.vbo));
    }
}

fn camera_basis_from_vp(wgpu_vp: Mat4) -> (Vec3, Vec3) {
    let inv = wgpu_vp.inverse();
    let unproject = |ndc: Vec3| -> Vec3 {
        let p = inv * ndc.extend(1.0);
        if p.w.abs() > 1e-6 {
            p.truncate() / p.w
        } else {
            p.truncate()
        }
    };
    let center = unproject(Vec3::new(0.0, 0.0, 0.5));
    let right = (unproject(Vec3::new(1.0, 0.0, 0.5)) - center)
        .try_normalize()
        .unwrap_or(Vec3::X);
    let up = (unproject(Vec3::new(0.0, 1.0, 0.5)) - center)
        .try_normalize()
        .unwrap_or(Vec3::Y);
    (right, up)
}

#[cfg(feature = "extras")]
struct BloomLevel {
    fbo: WebGlFramebuffer,
    tex: (WebGlTexture, u64),
    width: i32,
    height: i32,
}

#[cfg(feature = "extras")]
impl BloomLevel {
    fn new(
        gl: &GL,
        width: i32,
        height: i32,
        internal_format: u32,
        state: &mut GlState,
    ) -> Result<Self> {
        let tex = gl
            .create_texture()
            .context("failed to allocate bloom texture")?;
        let unit = state.flush_active_unit();
        state.tex_tags[unit] = u64::MAX;
        gl.bind_texture(GL::TEXTURE_2D, Some(&tex));
        gl.tex_storage_2d(GL::TEXTURE_2D, 1, internal_format, width, height);
        gl.tex_parameteri(GL::TEXTURE_2D, GL::TEXTURE_MIN_FILTER, gl_i32(GL::LINEAR));
        gl.tex_parameteri(GL::TEXTURE_2D, GL::TEXTURE_MAG_FILTER, gl_i32(GL::LINEAR));
        gl.tex_parameteri(
            GL::TEXTURE_2D,
            GL::TEXTURE_WRAP_S,
            gl_i32(GL::CLAMP_TO_EDGE),
        );
        gl.tex_parameteri(
            GL::TEXTURE_2D,
            GL::TEXTURE_WRAP_T,
            gl_i32(GL::CLAMP_TO_EDGE),
        );
        gl.bind_texture(GL::TEXTURE_2D, None);
        state.tex_tags[unit] = 0;

        let fbo = gl
            .create_framebuffer()
            .context("failed to allocate bloom framebuffer")?;
        gl.bind_framebuffer(GL::FRAMEBUFFER, Some(&fbo));
        gl.framebuffer_texture_2d(
            GL::FRAMEBUFFER,
            GL::COLOR_ATTACHMENT0,
            GL::TEXTURE_2D,
            Some(&tex),
            0,
        );
        let status = gl.check_framebuffer_status(GL::FRAMEBUFFER);
        gl.bind_framebuffer(GL::FRAMEBUFFER, None);
        if status != GL::FRAMEBUFFER_COMPLETE {
            gl.delete_framebuffer(Some(&fbo));
            gl.delete_texture(Some(&tex));
            let _ = status;
            return Err(anyhow!("bloom framebuffer incomplete"));
        }
        Ok(Self {
            fbo,
            tex: (tex, state.alloc_tag()),
            width,
            height,
        })
    }

    fn destroy(&self, gl: &GL) {
        gl.delete_framebuffer(Some(&self.fbo));
        gl.delete_texture(Some(&self.tex.0));
    }
}

#[cfg(feature = "extras")]
struct GlBloomTargets {
    size: [u32; 2],
    hdr: bool,
    levels: Vec<BloomLevel>,
}

#[cfg(feature = "extras")]
impl GlBloomTargets {
    fn new(
        gl: &GL,
        size: [u32; 2],
        hdr: bool,
        mip_levels: usize,
        state: &mut GlState,
    ) -> Result<Self> {
        let internal = if hdr { GL::RGBA16F } else { GL::RGBA8 };
        let count = mip_levels.clamp(1, 5);
        let mut levels = Vec::with_capacity(count);
        for i in 0..count {
            let shift = u32::try_from(i + 1).expect("bloom mip shift fits in u32");
            let w = gl_i32((size[0] >> shift).max(1));
            let h = gl_i32((size[1] >> shift).max(1));
            match BloomLevel::new(gl, w, h, internal, state) {
                Ok(level) => levels.push(level),
                Err(err) => {
                    for built in &levels {
                        built.destroy(gl);
                    }
                    return Err(err);
                }
            }
        }
        Ok(Self { size, hdr, levels })
    }

    fn destroy(&self, gl: &GL) {
        for level in &self.levels {
            level.destroy(gl);
        }
    }
}

#[cfg(feature = "extras")]
struct GlMegaBatch {
    instances: Vec<usize>,
    vbo: WebGlBuffer,
    draw_id_vbo: WebGlBuffer,
    ibo: WebGlBuffer,
    wire_ibo: Option<WebGlBuffer>,
    vao: WebGlVertexArrayObject,
    vao_tag: u64,
    wire_vao: Option<(WebGlVertexArrayObject, u64)>,
    mat_tex: WebGlTexture,
    mat_tex_tag: u64,
    mat_staging: Vec<[f32; 4]>,
    mat_f32: Float32Array,
    index_type: u32,
    count: i32,
    wire_count: i32,
}

#[cfg(feature = "extras")]
impl GlMegaBatch {
    #[allow(clippy::cast_precision_loss, clippy::too_many_lines)]
    fn build(gl: &GL, scene: &Scene, group: &MegaBatchGroup, state: &mut GlState) -> Result<Self> {
        state.unbind_vao(gl);
        let rows = group.instances.len();
        let mut merged_verts = Vec::with_capacity(group.total_vertices);
        let mut draw_ids = Vec::with_capacity(group.total_vertices);
        let mut merged_indices = Vec::with_capacity(group.total_indices);
        let mut mat_staging = vec![[0.0_f32; 4]; rows * 7];

        for (row, &inst_idx) in group.instances.iter().enumerate() {
            let inst = scene.instances[inst_idx];
            let geom = &scene.geometries[inst.geometry];
            let base_v = u32::try_from(merged_verts.len()).context("mega-batch vertex overflow")?;
            merged_verts.extend_from_slice(&geom.vertices);
            draw_ids.resize(draw_ids.len() + geom.vertices.len(), row as f32);
            merged_indices.extend(geom.indices.iter().map(|&idx| idx + base_v));

            let (pose, _) = Pose::from_lit_with_front(inst.transform);
            let off = row * 7;
            mat_staging[off..off + 4].copy_from_slice(&pose.model);
            mat_staging[off + 4..off + 7].copy_from_slice(&pose.normal);
        }

        let vbo = create_buffer_data(
            gl,
            GL::ARRAY_BUFFER,
            bytemuck::cast_slice(&merged_verts),
            GL::STATIC_DRAW,
        )?;
        let draw_id_vbo = match create_buffer_data(
            gl,
            GL::ARRAY_BUFFER,
            bytemuck::cast_slice(&draw_ids),
            GL::STATIC_DRAW,
        ) {
            Ok(buf) => buf,
            Err(err) => {
                gl.delete_buffer(Some(&vbo));
                return Err(err);
            }
        };
        let ibo = match gl
            .create_buffer()
            .context("failed to allocate mega-batch IBO")
        {
            Ok(buf) => buf,
            Err(err) => {
                gl.delete_buffer(Some(&vbo));
                gl.delete_buffer(Some(&draw_id_vbo));
                return Err(err);
            }
        };
        let index_type = upload_index_data(gl, &ibo, &merged_indices, merged_verts.len());

        let vao = match gl
            .create_vertex_array()
            .context("failed to allocate mega-batch VAO")
        {
            Ok(v) => v,
            Err(err) => {
                gl.delete_buffer(Some(&vbo));
                gl.delete_buffer(Some(&draw_id_vbo));
                gl.delete_buffer(Some(&ibo));
                return Err(err);
            }
        };
        gl.bind_vertex_array(Some(&vao));
        gl.bind_buffer(GL::ELEMENT_ARRAY_BUFFER, Some(&ibo));
        bind_vertex_attribs(gl, &vbo, None);
        gl.bind_buffer(GL::ARRAY_BUFFER, Some(&draw_id_vbo));
        gl.enable_vertex_attrib_array(13);
        gl.vertex_attrib_pointer_with_i32(13, 1, GL::FLOAT, false, 4, 0);
        gl.vertex_attrib_divisor(13, 0);
        gl.bind_vertex_array(None);

        let (mat_tex, mat_tex_tag) = match create_rgba32f_texture(gl, 7, usize_i32(rows), state) {
            Ok(pair) => pair,
            Err(err) => {
                gl.delete_vertex_array(Some(&vao));
                gl.delete_buffer(Some(&vbo));
                gl.delete_buffer(Some(&draw_id_vbo));
                gl.delete_buffer(Some(&ibo));
                return Err(err);
            }
        };
        let mat_f32 = Float32Array::new_with_length(usize_u32(mat_staging.len() * 4));
        mat_f32.copy_from(bytemuck::cast_slice(&mat_staging));
        let unit = state.flush_active_unit();
        state.tex_tags[unit] = u64::MAX;
        gl.bind_texture(GL::TEXTURE_2D, Some(&mat_tex));
        let upload = gl
            .tex_sub_image_2d_with_i32_and_i32_and_u32_and_type_and_opt_array_buffer_view(
                GL::TEXTURE_2D,
                0,
                0,
                0,
                7,
                usize_i32(rows),
                GL::RGBA,
                GL::FLOAT,
                Some(mat_f32.as_ref()),
            );
        gl.bind_texture(GL::TEXTURE_2D, None);
        state.tex_tags[unit] = 0;
        if let Err(err) = upload {
            gl.delete_texture(Some(&mat_tex));
            gl.delete_vertex_array(Some(&vao));
            gl.delete_buffer(Some(&vbo));
            gl.delete_buffer(Some(&draw_id_vbo));
            gl.delete_buffer(Some(&ibo));
            return Err(js_err("mega-batch matrix texture upload failed", err));
        }

        Ok(Self {
            instances: group.instances.clone(),
            vbo,
            draw_id_vbo,
            ibo,
            wire_ibo: None,
            vao,
            vao_tag: state.alloc_tag(),
            wire_vao: None,
            mat_tex,
            mat_tex_tag,
            mat_staging,
            mat_f32,
            index_type,
            count: usize_i32(merged_indices.len()),
            wire_count: usize_i32(merged_indices.len() * 2),
        })
    }

    fn ensure_wire(&mut self, gl: &GL, scene: &Scene, state: &mut GlState) -> Result<()> {
        if self.wire_vao.is_some() {
            return Ok(());
        }
        state.unbind_vao(gl);
        let mut wire_indices = Vec::with_capacity(usize::try_from(self.wire_count).unwrap_or(0));
        let mut base_v = 0u32;
        for &inst_idx in &self.instances {
            let geom = &scene.geometries[scene.instances[inst_idx].geometry];
            for tri in geom.indices.chunks_exact(3) {
                let a = tri[0] + base_v;
                let b = tri[1] + base_v;
                let c = tri[2] + base_v;
                wire_indices.extend_from_slice(&[a, b, b, c, c, a]);
            }
            base_v += u32::try_from(geom.vertices.len()).context("mega-batch wire overflow")?;
        }
        let wire_ibo = create_buffer_data(
            gl,
            GL::ELEMENT_ARRAY_BUFFER,
            bytemuck::cast_slice(&wire_indices),
            GL::STATIC_DRAW,
        )?;
        let vao = match gl
            .create_vertex_array()
            .context("failed to allocate mega-batch wire VAO")
        {
            Ok(v) => v,
            Err(err) => {
                gl.delete_buffer(Some(&wire_ibo));
                return Err(err);
            }
        };
        gl.bind_vertex_array(Some(&vao));
        gl.bind_buffer(GL::ELEMENT_ARRAY_BUFFER, Some(&wire_ibo));
        bind_vertex_attribs(gl, &self.vbo, None);
        gl.bind_buffer(GL::ARRAY_BUFFER, Some(&self.draw_id_vbo));
        gl.enable_vertex_attrib_array(13);
        gl.vertex_attrib_pointer_with_i32(13, 1, GL::FLOAT, false, 4, 0);
        gl.vertex_attrib_divisor(13, 0);
        gl.bind_vertex_array(None);
        self.wire_ibo = Some(wire_ibo);
        self.wire_vao = Some((vao, state.alloc_tag()));
        Ok(())
    }

    fn upload_row_range(
        &mut self,
        gl: &GL,
        min_row: usize,
        max_row: usize,
        state: &mut GlState,
    ) -> Result<()> {
        let count = max_row - min_row + 1;
        let float_start = min_row * 7 * 4;
        let float_end = (max_row + 1) * 7 * 4;
        let slice_f32: &[f32] = bytemuck::cast_slice(&self.mat_staging);
        let sub = self
            .mat_f32
            .subarray(usize_u32(float_start), usize_u32(float_end));
        sub.copy_from(&slice_f32[float_start..float_end]);
        state.bind_texture(gl, UNIT_BONES, self.mat_tex_tag, Some(&self.mat_tex));
        state.activate_unit(gl, UNIT_BONES);
        gl.tex_sub_image_2d_with_i32_and_i32_and_u32_and_type_and_opt_array_buffer_view(
            GL::TEXTURE_2D,
            0,
            0,
            usize_i32(min_row),
            7,
            usize_i32(count),
            GL::RGBA,
            GL::FLOAT,
            Some(sub.as_ref()),
        )
        .map_err(|err| js_err("mega-batch row update failed", err))?;
        Ok(())
    }

    fn destroy(&self, gl: &GL) {
        gl.delete_vertex_array(Some(&self.vao));
        if let Some((vao, _)) = &self.wire_vao {
            gl.delete_vertex_array(Some(vao));
        }
        gl.delete_buffer(Some(&self.vbo));
        gl.delete_buffer(Some(&self.draw_id_vbo));
        gl.delete_buffer(Some(&self.ibo));
        #[cfg(feature = "extras")]
        if let Some(wire) = &self.wire_ibo {
            gl.delete_buffer(Some(wire));
        }
        gl.delete_texture(Some(&self.mat_tex));
    }
}

struct GlMorphTarget {
    tex: std::rc::Rc<(WebGlTexture, u64)>,
    vert_count: i32,
    target_count: usize,
    has_normals: i32,
    weights: Vec<f32>,
    active_pairs: [[f32; 4]; MORPH_PAIR_VEC4S],
    active_count: i32,
    max_delta_radius: f32,
    morph_rev: u64,
}

fn fnv1a_bytes(mut h: u64, bytes: &[u8]) -> u64 {
    for &b in bytes {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

fn morph_content_hash(
    vert_count: usize,
    data: &MorphTargetData,
    new_to_old: Option<&[usize]>,
) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    h = fnv1a_bytes(h, &(vert_count as u64).to_le_bytes());
    h = fnv1a_bytes(h, &(data.target_count as u64).to_le_bytes());
    h = fnv1a_bytes(h, &(data.position_deltas.len() as u64).to_le_bytes());
    h = fnv1a_bytes(h, &(data.normal_deltas.len() as u64).to_le_bytes());
    h = fnv1a_bytes(h, bytemuck::cast_slice(&data.position_deltas));
    h = fnv1a_bytes(h, bytemuck::cast_slice(&data.normal_deltas));
    if let Some(map) = new_to_old {
        h = fnv1a_bytes(h, &(map.len() as u64).to_le_bytes());
        for &idx in map {
            h = fnv1a_bytes(h, &(idx as u64).to_le_bytes());
        }
    }
    h
}

struct SharedMorphCacheEntry {
    hash: u64,
    src_geom_idx: usize,
    eff_vert_count: usize,
    max_delta_radius: f32,
    tex: std::rc::Rc<(WebGlTexture, u64)>,
}

fn build_cached_morph_target(
    gl: &GL,
    scene: &Scene,
    skins: Option<&GlSkins>,
    geom_idx: usize,
    max_texture_size: u32,
    cache: &mut Vec<SharedMorphCacheEntry>,
    state: &mut GlState,
) -> Result<GlMorphTarget> {
    let mdata = scene
        .morph_targets_for(geom_idx)
        .context("morph target data missing")?;
    let vert_count = scene.geometries[geom_idx].vertices.len();
    let map = skins.and_then(|s| s.new_to_old(geom_idx));
    // O(1) Arc pointer equality fast path for cloned actors (avoids 50+ MB hashing & memcmp).
    if let Some(entry) = cache.iter().find(|entry| {
        scene.geometries[entry.src_geom_idx].vertices.len() == vert_count
            && skins.and_then(|s| s.new_to_old(entry.src_geom_idx)) == map
            && scene
                .morph_targets_for(entry.src_geom_idx)
                .is_some_and(|prev| {
                    prev.target_count == mdata.target_count
                        && std::sync::Arc::ptr_eq(&prev.position_deltas, &mdata.position_deltas)
                        && std::sync::Arc::ptr_eq(&prev.normal_deltas, &mdata.normal_deltas)
                })
    }) {
        return Ok(GlMorphTarget::from_shared(
            std::rc::Rc::clone(&entry.tex),
            entry.eff_vert_count,
            mdata,
            entry.max_delta_radius,
        ));
    }
    let hash = morph_content_hash(vert_count, mdata, map);
    let cached = cache.iter().find(|entry| {
        entry.hash == hash
            && scene.geometries[entry.src_geom_idx].vertices.len() == vert_count
            && skins.and_then(|s| s.new_to_old(entry.src_geom_idx)) == map
            && scene
                .morph_targets_for(entry.src_geom_idx)
                .is_some_and(|prev| {
                    prev.target_count == mdata.target_count
                        && prev.position_deltas == mdata.position_deltas
                        && prev.normal_deltas == mdata.normal_deltas
                })
    });
    if let Some(entry) = cached {
        return Ok(GlMorphTarget::from_shared(
            std::rc::Rc::clone(&entry.tex),
            entry.eff_vert_count,
            mdata,
            entry.max_delta_radius,
        ));
    }
    let eff_vert_count = map
        .filter(|m| !m.is_empty())
        .map_or(vert_count, <[usize]>::len);
    GlMorphTarget::new(gl, vert_count, mdata, map, max_texture_size, state).inspect(|gpu_morph| {
        cache.push(SharedMorphCacheEntry {
            hash,
            src_geom_idx: geom_idx,
            eff_vert_count,
            max_delta_radius: gpu_morph.max_delta_radius,
            tex: std::rc::Rc::clone(&gpu_morph.tex),
        });
    })
}

impl GlMorphTarget {
    fn from_shared(
        tex: std::rc::Rc<(WebGlTexture, u64)>,
        eff_vert_count: usize,
        data: &MorphTargetData,
        max_delta_radius: f32,
    ) -> Self {
        let has_normals = !data.normal_deltas.is_empty();
        let mut weights = vec![0.0_f32; data.target_count];
        let copy_n = data.weights.len().min(data.target_count);
        weights[..copy_n].copy_from_slice(&data.weights[..copy_n]);
        let (active_pairs, active_count) = pack_sparse_morph_weights(&weights, data.target_count);
        Self {
            tex,
            vert_count: usize_i32(eff_vert_count),
            target_count: data.target_count,
            has_normals: i32::from(has_normals),
            weights,
            active_pairs,
            active_count: gl_i32(active_count),
            max_delta_radius,
            morph_rev: 1,
        }
    }

    fn new(
        gl: &GL,
        vert_count: usize,
        data: &MorphTargetData,
        new_to_old: Option<&[usize]>,
        max_texture_size: u32,
        state: &mut GlState,
    ) -> Result<Self> {
        let remap = new_to_old.filter(|m| !m.is_empty());
        let eff_vert_count = remap.map_or(vert_count, <[usize]>::len);
        let has_normals = !data.normal_deltas.is_empty();
        let stride = if has_normals { 2 } else { 1 };
        let total_texels = data
            .target_count
            .checked_mul(eff_vert_count)
            .and_then(|n| n.checked_mul(stride))
            .context("morph delta texture size overflow")?;
        let rows = total_texels.div_ceil(MORPH_TEX_WIDTH).max(1);
        crate::scene::check(
            rows <= max_texture_size as usize,
            "morph target data exceeds GPU max texture height",
        )?;
        let mut packed = vec![0u16; MORPH_TEX_WIDTH * rows * 4];
        let mut max_sq = 0.0_f32;
        let pos_slice = data.position_deltas.as_slice();
        let norm_slice = data.normal_deltas.as_slice();
        for t in 0..data.target_count {
            let src_base = t * vert_count;
            let dst_base = t * eff_vert_count;
            for v in 0..eff_vert_count {
                let old_v = remap.map_or(v, |m| m[v]);
                let src = src_base + old_v;
                let dp = pos_slice.get(src).copied().unwrap_or([0.0; 3]);
                let dst = (dst_base + v) * stride * 4;
                if ((dp[0].to_bits() | dp[1].to_bits() | dp[2].to_bits()) & 0x7FFF_FFFF) != 0 {
                    let sq = dp[0] * dp[0] + dp[1] * dp[1] + dp[2] * dp[2];
                    if sq > max_sq {
                        max_sq = sq;
                    }
                    packed[dst] = crate::hdr::f32_to_f16(dp[0]);
                    packed[dst + 1] = crate::hdr::f32_to_f16(dp[1]);
                    packed[dst + 2] = crate::hdr::f32_to_f16(dp[2]);
                }
                if has_normals {
                    let dn = norm_slice.get(src).copied().unwrap_or([0.0; 3]);
                    if ((dn[0].to_bits() | dn[1].to_bits() | dn[2].to_bits()) & 0x7FFF_FFFF) != 0 {
                        let ndst = dst + 4;
                        packed[ndst] = crate::hdr::f32_to_f16(dn[0]);
                        packed[ndst + 1] = crate::hdr::f32_to_f16(dn[1]);
                        packed[ndst + 2] = crate::hdr::f32_to_f16(dn[2]);
                    }
                }
            }
        }
        let max_delta_radius = max_sq.sqrt();
        let (tex, tex_tag) =
            create_rgba16f_nearest_texture(gl, usize_i32(MORPH_TEX_WIDTH), usize_i32(rows), state)?;
        let arr = js_sys::Uint16Array::from(packed.as_slice());
        let unit = state.flush_active_unit();
        state.tex_tags[unit] = u64::MAX;
        gl.bind_texture(GL::TEXTURE_2D, Some(&tex));
        let upload = gl
            .tex_sub_image_2d_with_i32_and_i32_and_u32_and_type_and_opt_array_buffer_view(
                GL::TEXTURE_2D,
                0,
                0,
                0,
                usize_i32(MORPH_TEX_WIDTH),
                usize_i32(rows),
                GL::RGBA,
                GL::HALF_FLOAT,
                Some(arr.as_ref()),
            );
        gl.bind_texture(GL::TEXTURE_2D, None);
        state.tex_tags[unit] = 0;
        if let Err(err) = upload {
            gl.delete_texture(Some(&tex));
            return Err(js_err("morph target texture upload failed", err));
        }
        Ok(Self::from_shared(
            std::rc::Rc::new((tex, tex_tag)),
            eff_vert_count,
            data,
            max_delta_radius,
        ))
    }

    fn set_weights(&mut self, weights: &[f32]) {
        let copy_n = weights.len().min(self.target_count);
        let unchanged = self.weights[..copy_n] == weights[..copy_n]
            && self.weights[copy_n..].iter().all(|&w| w == 0.0);
        if unchanged {
            return;
        }
        self.weights.fill(0.0);
        self.weights[..copy_n].copy_from_slice(&weights[..copy_n]);
        let (active_pairs, active_count) =
            pack_sparse_morph_weights(&self.weights, self.target_count);
        self.active_pairs = active_pairs;
        self.active_count = gl_i32(active_count);
        self.morph_rev = self.morph_rev.wrapping_add(1);
    }

    const fn stride(&self) -> i32 {
        if self.has_normals > 0 { 2 } else { 1 }
    }

    fn destroy(self, gl: &GL) {
        if std::rc::Rc::strong_count(&self.tex) == 1 {
            gl.delete_texture(Some(&self.tex.0));
        }
    }
}

fn inflate_bound_for_morph(base: Bounds, morph: Option<&GlMorphTarget>) -> Bounds {
    let Some(m) = morph else {
        return base;
    };
    let sum_abs: f32 = m.weights.iter().map(|w| w.abs()).sum();
    if sum_abs > 1e-6 && m.max_delta_radius > 0.0 {
        Bounds {
            center: base.center,
            half: base.half + Vec3::splat(sum_abs * m.max_delta_radius),
        }
    } else {
        base
    }
}

#[cfg(feature = "extras")]
struct GlPointShadow {
    dim: u32,
    fbo: WebGlFramebuffer,
    tex: (WebGlTexture, u64),
}

#[cfg(feature = "extras")]
impl GlPointShadow {
    fn new(gl: &GL, dim: u32, state: &mut GlState) -> Result<Self> {
        let w = gl_i32(dim * 2);
        let h = gl_i32(dim);
        let tex = gl
            .create_texture()
            .context("failed to allocate dual-paraboloid point shadow texture")?;
        let unit = state.flush_active_unit();
        state.tex_tags[unit] = u64::MAX;
        gl.bind_texture(GL::TEXTURE_2D, Some(&tex));
        gl.tex_storage_2d(GL::TEXTURE_2D, 1, GL::DEPTH_COMPONENT24, w, h);
        gl.tex_parameteri(GL::TEXTURE_2D, GL::TEXTURE_MIN_FILTER, gl_i32(GL::LINEAR));
        gl.tex_parameteri(GL::TEXTURE_2D, GL::TEXTURE_MAG_FILTER, gl_i32(GL::LINEAR));
        gl.tex_parameteri(
            GL::TEXTURE_2D,
            GL::TEXTURE_WRAP_S,
            gl_i32(GL::CLAMP_TO_EDGE),
        );
        gl.tex_parameteri(
            GL::TEXTURE_2D,
            GL::TEXTURE_WRAP_T,
            gl_i32(GL::CLAMP_TO_EDGE),
        );
        gl.tex_parameteri(
            GL::TEXTURE_2D,
            GL::TEXTURE_COMPARE_MODE,
            gl_i32(GL::COMPARE_REF_TO_TEXTURE),
        );
        gl.tex_parameteri(GL::TEXTURE_2D, GL::TEXTURE_COMPARE_FUNC, gl_i32(GL::LEQUAL));
        gl.bind_texture(GL::TEXTURE_2D, None);
        state.tex_tags[unit] = 0;

        let fbo = match gl
            .create_framebuffer()
            .context("failed to allocate point shadow framebuffer")
        {
            Ok(f) => f,
            Err(err) => {
                gl.delete_texture(Some(&tex));
                return Err(err);
            }
        };
        gl.bind_framebuffer(GL::FRAMEBUFFER, Some(&fbo));
        gl.framebuffer_texture_2d(
            GL::FRAMEBUFFER,
            GL::DEPTH_ATTACHMENT,
            GL::TEXTURE_2D,
            Some(&tex),
            0,
        );
        gl.draw_buffers(&Array::of1(&JsValue::from(GL::NONE)));
        gl.read_buffer(GL::NONE);
        let status = gl.check_framebuffer_status(GL::FRAMEBUFFER);
        if status != GL::FRAMEBUFFER_COMPLETE {
            gl.bind_framebuffer(GL::FRAMEBUFFER, None);
            gl.delete_framebuffer(Some(&fbo));
            gl.delete_texture(Some(&tex));
            let _ = status;
            return Err(anyhow!("point shadow framebuffer incomplete"));
        }
        gl.viewport(0, 0, w, h);
        gl.clear_depth(1.0);
        gl.clear(GL::DEPTH_BUFFER_BIT);
        gl.bind_framebuffer(GL::FRAMEBUFFER, None);
        Ok(Self {
            dim,
            fbo,
            tex: (tex, state.alloc_tag()),
        })
    }

    fn destroy(&self, gl: &GL) {
        gl.delete_framebuffer(Some(&self.fbo));
        gl.delete_texture(Some(&self.tex.0));
    }
}

struct GlIblPrefilter {
    pmrem_tex: (WebGlTexture, u64),
    sh9: [[f32; 3]; 9],
    mip_count: u32,
    source_env_tex: Option<usize>,
}

impl GlIblPrefilter {
    fn destroy(&self, gl: &GL) {
        gl.delete_texture(Some(&self.pmrem_tex.0));
    }
}

#[cfg(feature = "extras")]
struct GlCustomShader {
    #[allow(dead_code)]
    hash: u64,
    compiled: CompiledKslMaterial,
    prog: (GlProgram, u64),
    skin_prog: Option<(GlProgram, u64)>,
    wboit_prog: Option<(GlProgram, u64)>,
    wboit_skin_prog: Option<(GlProgram, u64)>,
}

#[cfg(feature = "extras")]
impl GlCustomShader {
    #[allow(dead_code)]
    fn new(gl: &GL, compiled: CompiledKslMaterial, state: &mut GlState) -> Result<Self> {
        let hash = compiled.hash;
        let (vs, fs) = build_ksl_material_sources(&compiled, false, false);
        let tag = state.alloc_tag();
        let prog = link_program_sources(gl, &vs, &fs, ActiveProgram::Custom(tag), state)?;
        Ok(Self {
            hash,
            compiled,
            prog: (prog, tag),
            skin_prog: None,
            wboit_prog: None,
            wboit_skin_prog: None,
        })
    }

    fn bind_variant(
        &mut self,
        gl: &GL,
        skinned: bool,
        wboit: bool,
        seconds: f32,
        state: &mut GlState,
    ) -> Result<()> {
        let pair = match (skinned, wboit) {
            (false, false) => &mut self.prog,
            (true, false) => {
                if self.skin_prog.is_none() {
                    let (vs, fs) = build_ksl_material_sources(&self.compiled, true, false);
                    let tag = state.alloc_tag();
                    let p = link_program_sources(gl, &vs, &fs, ActiveProgram::Custom(tag), state)?;
                    self.skin_prog = Some((p, tag));
                }
                self.skin_prog.as_mut().expect("skin KSL program compiled")
            }
            (false, true) => {
                if self.wboit_prog.is_none() {
                    let (vs, fs) = build_ksl_material_sources(&self.compiled, false, true);
                    let tag = state.alloc_tag();
                    let p = link_program_sources(gl, &vs, &fs, ActiveProgram::Custom(tag), state)?;
                    self.wboit_prog = Some((p, tag));
                }
                self.wboit_prog
                    .as_mut()
                    .expect("WBOIT KSL program compiled")
            }
            (true, true) => {
                if self.wboit_skin_prog.is_none() {
                    let (vs, fs) = build_ksl_material_sources(&self.compiled, true, true);
                    let tag = state.alloc_tag();
                    let p = link_program_sources(gl, &vs, &fs, ActiveProgram::Custom(tag), state)?;
                    self.wboit_skin_prog = Some((p, tag));
                }
                self.wboit_skin_prog
                    .as_mut()
                    .expect("skinned WBOIT KSL program compiled")
            }
        };
        let target = ActiveProgram::Custom(pair.1);
        if state.program != Some(target) {
            state.cmd.use_program(pair.0.id);
            state.program = Some(target);
        }
        if pair.0.time_id != 0 {
            state.cmd.uniform_1f(pair.0.time_id, seconds);
        }
        Ok(())
    }

    fn destroy(&self, gl: &GL) {
        gl.delete_program(Some(&self.prog.0.handle));
        if let Some((p, _)) = &self.skin_prog {
            gl.delete_program(Some(&p.handle));
        }
        if let Some((p, _)) = &self.wboit_prog {
            gl.delete_program(Some(&p.handle));
        }
        if let Some((p, _)) = &self.wboit_skin_prog {
            gl.delete_program(Some(&p.handle));
        }
    }
}

#[cfg(feature = "extras")]
struct GlCustomPost {
    #[allow(dead_code)]
    hash: u64,
    prog: GlProgram,
    tag: u64,
}

#[cfg(feature = "extras")]
impl GlCustomPost {
    #[allow(dead_code)]
    fn new(gl: &GL, compiled: &CompiledKslPost, state: &mut GlState) -> Result<Self> {
        let (vs_src, _) = ProgramKind::FinishPro.sources();
        let fs_src = build_ksl_post_source(compiled);
        let tag = state.alloc_tag();
        let prog =
            link_program_sources(gl, &vs_src, &fs_src, ActiveProgram::CustomPost(tag), state)?;
        Ok(Self {
            hash: compiled.hash,
            prog,
            tag,
        })
    }

    fn destroy(&self, gl: &GL) {
        gl.delete_program(Some(&self.prog.handle));
    }
}

enum GlRawProgramState {
    Pending { vs: WebGlShader, fs: WebGlShader },
    Ready,
    Failed(String),
}

#[allow(clippy::struct_excessive_bools)]
struct GlRawProgram {
    handle: WebGlProgram,
    id: u32,
    tag: u64,
    state: GlRawProgramState,
    uniform_locs: Vec<(String, u32)>,
    tex_slots: Vec<(u32, i32)>,
    has_material_block: bool,
    has_joint_block: bool,
    bone_tex_unit: i32,
    morph_tex_unit: i32,
    shadow_tex_unit: i32,
    env_tex_unit: i32,
    pso_warmed: bool,
    dirty_uniforms: u64,
    last_time: f32,
    u_time_id: u32,
    u_bone_tex_id: u32,
    u_morph_tex_id: u32,
    u_morph_pairs_id: u32,
    u_morph_info_id: u32,
    u_komyo_shadow_map_id: u32,
    u_komyo_env_map_id: u32,
}

impl GlRawProgram {
    fn start(
        gl: &GL,
        vs_src: &str,
        fs_src: &str,
        desc: &RawShaderDesc,
        defer_check: bool,
        state: &mut GlState,
    ) -> Result<Self> {
        let vs = gl
            .create_shader(GL::VERTEX_SHADER)
            .context("failed to allocate raw vertex shader")?;
        gl.shader_source(&vs, vs_src);
        gl.compile_shader(&vs);

        let fs = match gl
            .create_shader(GL::FRAGMENT_SHADER)
            .context("failed to allocate raw fragment shader")
        {
            Ok(shader) => shader,
            Err(err) => {
                gl.delete_shader(Some(&vs));
                return Err(err);
            }
        };
        gl.shader_source(&fs, fs_src);
        gl.compile_shader(&fs);

        let handle = match gl
            .create_program()
            .context("failed to allocate raw WebGL program")
        {
            Ok(prog) => prog,
            Err(err) => {
                gl.delete_shader(Some(&vs));
                gl.delete_shader(Some(&fs));
                return Err(err);
            }
        };
        gl.attach_shader(&handle, &vs);
        gl.attach_shader(&handle, &fs);
        gl.link_program(&handle);

        let mut prog = Self {
            id: state.reg_obj(handle.as_ref()),
            handle,
            tag: state.alloc_tag(),
            state: GlRawProgramState::Pending { vs, fs },
            uniform_locs: Vec::new(),
            tex_slots: Vec::new(),
            has_material_block: false,
            has_joint_block: false,
            bone_tex_unit: -1,
            morph_tex_unit: -1,
            shadow_tex_unit: -1,
            env_tex_unit: -1,
            pso_warmed: false,
            dirty_uniforms: u64::MAX,
            last_time: f32::NAN,
            u_time_id: 0,
            u_bone_tex_id: 0,
            u_morph_tex_id: 0,
            u_morph_pairs_id: 0,
            u_morph_info_id: 0,
            u_komyo_shadow_map_id: 0,
            u_komyo_env_map_id: 0,
        };
        if !defer_check {
            prog.finalize_blocking(gl, desc, state)?;
        }
        Ok(prog)
    }

    const fn is_pending(&self) -> bool {
        matches!(self.state, GlRawProgramState::Pending { .. })
    }

    #[inline(never)]
    fn upload_uniforms(
        &mut self,
        gl: &GL,
        uniforms: &crate::SmallMap<String, UniformValue>,
        state: &mut GlState,
    ) {
        let mask = self.dirty_uniforms;
        if mask == 0 {
            return;
        }
        for (idx, (name, val)) in uniforms.iter().enumerate() {
            if idx < 64 && (mask & (1u64 << idx)) == 0 {
                continue;
            }
            let loc_id = self.ensure_uniform_loc(gl, name, state);
            upload_uniform_value(&mut state.cmd, loc_id, val);
        }
        self.dirty_uniforms = 0;
    }

    fn finalize_if_ready(
        &mut self,
        gl: &GL,
        desc: &RawShaderDesc,
        state: &GlState,
    ) -> Result<bool> {
        match &self.state {
            GlRawProgramState::Ready => Ok(true),
            GlRawProgramState::Failed(msg) => Err(anyhow::Error::msg(msg.clone())),
            GlRawProgramState::Pending { .. } => {
                let done = gl
                    .get_program_parameter(&self.handle, COMPLETION_STATUS_KHR)
                    .as_bool()
                    .unwrap_or(true);
                if !done {
                    return Ok(false);
                }
                self.finalize_blocking(gl, desc, state)?;
                Ok(true)
            }
        }
    }

    #[allow(clippy::too_many_lines)]
    fn finalize_blocking(&mut self, gl: &GL, desc: &RawShaderDesc, state: &GlState) -> Result<()> {
        match &self.state {
            GlRawProgramState::Ready => return Ok(()),
            GlRawProgramState::Failed(msg) => return Err(anyhow::Error::msg(msg.clone())),
            GlRawProgramState::Pending { .. } => {}
        }
        let prev = std::mem::replace(&mut self.state, GlRawProgramState::Ready);
        let GlRawProgramState::Pending { vs, fs } = prev else {
            return Ok(());
        };
        let linked = gl
            .get_program_parameter(&self.handle, GL::LINK_STATUS)
            .as_bool()
            .unwrap_or(false);
        if !linked {
            let vs_ok = gl
                .get_shader_parameter(&vs, GL::COMPILE_STATUS)
                .as_bool()
                .unwrap_or(false);
            let fs_ok = gl
                .get_shader_parameter(&fs, GL::COMPILE_STATUS)
                .as_bool()
                .unwrap_or(false);
            let vs_log = if vs_ok {
                String::new()
            } else {
                gl.get_shader_info_log(&vs).unwrap_or_default()
            };
            let fs_log = if fs_ok {
                String::new()
            } else {
                gl.get_shader_info_log(&fs).unwrap_or_default()
            };
            let link_log = gl.get_program_info_log(&self.handle).unwrap_or_default();
            gl.delete_shader(Some(&vs));
            gl.delete_shader(Some(&fs));
            let mut msg = String::with_capacity(
                desc.name.len() + vs_log.len() + fs_log.len() + link_log.len() + 36,
            );
            msg.push_str("raw shader '");
            msg.push_str(&desc.name);
            msg.push_str("' failed: ");
            msg.push_str(&vs_log);
            msg.push(' ');
            msg.push_str(&fs_log);
            msg.push(' ');
            msg.push_str(&link_log);
            self.state = GlRawProgramState::Failed(msg.clone());
            return Err(anyhow::Error::msg(msg));
        }
        gl.delete_shader(Some(&vs));
        gl.delete_shader(Some(&fs));

        self.has_material_block = false;
        self.has_joint_block = false;
        for (block, binding) in [
            ("FrameBlock", UBO_FRAME),
            ("MaterialBlock", UBO_MATERIAL),
            ("JointBlock", UBO_JOINTS),
            ("LightsBlock", UBO_LIGHTS),
        ] {
            let index = gl.get_uniform_block_index(&self.handle, block);
            if index != GL::INVALID_INDEX {
                gl.uniform_block_binding(&self.handle, index, binding);
                if binding == UBO_MATERIAL {
                    self.has_material_block = true;
                } else if binding == UBO_JOINTS {
                    self.has_joint_block = true;
                }
            }
        }
        self.u_time_id =
            state.reg_opt_loc(gl.get_uniform_location(&self.handle, "u_time").as_ref());
        self.u_bone_tex_id =
            state.reg_opt_loc(gl.get_uniform_location(&self.handle, "u_bone_tex").as_ref());
        self.u_morph_tex_id = state.reg_opt_loc(
            gl.get_uniform_location(&self.handle, "u_morph_tex")
                .as_ref(),
        );
        self.u_morph_pairs_id =
            state.reg_opt_loc(lookup_raw_uniform_loc(gl, &self.handle, "u_morph_pairs").as_ref());
        self.u_morph_info_id = state.reg_opt_loc(
            gl.get_uniform_location(&self.handle, "u_morph_info")
                .as_ref(),
        );
        self.u_komyo_shadow_map_id = state.reg_opt_loc(
            gl.get_uniform_location(&self.handle, "u_komyo_shadow_map")
                .as_ref(),
        );
        self.u_komyo_env_map_id = state.reg_opt_loc(
            gl.get_uniform_location(&self.handle, "u_komyo_env_map")
                .as_ref(),
        );
        self.bone_tex_unit = -1;
        self.morph_tex_unit = -1;
        self.shadow_tex_unit = -1;
        self.env_tex_unit = -1;
        self.uniform_locs.clear();
        for name in desc.uniforms.keys().chain(desc.textures.keys()) {
            let loc = lookup_raw_uniform_loc(gl, &self.handle, name);
            if !self.uniform_locs.iter().any(|(k, _)| k == name) {
                self.uniform_locs
                    .push((name.clone(), state.reg_opt_loc(loc.as_ref())));
            }
        }
        self.refresh_tex_slots(gl, desc, state);
        self.dirty_uniforms = u64::MAX;
        self.state = GlRawProgramState::Ready;
        Ok(())
    }

    fn refresh_tex_slots(&mut self, gl: &GL, desc: &RawShaderDesc, state: &GlState) {
        self.tex_slots.clear();
        self.tex_slots.reserve(desc.textures.len());
        for name in desc.textures.keys() {
            let loc_id = self.ensure_uniform_loc(gl, name, state);
            self.tex_slots.push((loc_id, -1));
        }
    }

    fn ensure_uniform_loc(&mut self, gl: &GL, name: &str, state: &GlState) -> u32 {
        if let Some((_, id)) = self.uniform_locs.iter().find(|(k, _)| k == name) {
            return *id;
        }
        let loc = lookup_raw_uniform_loc(gl, &self.handle, name);
        let id = state.reg_opt_loc(loc.as_ref());
        self.uniform_locs.push((name.to_owned(), id));
        id
    }

    fn destroy(&self, gl: &GL) {
        if let GlRawProgramState::Pending { vs, fs } = &self.state {
            gl.delete_shader(Some(vs));
            gl.delete_shader(Some(fs));
        }
        gl.delete_program(Some(&self.handle));
    }
}

fn lookup_raw_uniform_loc(
    gl: &GL,
    program: &WebGlProgram,
    name: &str,
) -> Option<WebGlUniformLocation> {
    gl.get_uniform_location(program, name).or_else(|| {
        if name.ends_with("[0]") {
            None
        } else {
            let mut arr_name = String::with_capacity(name.len() + 3);
            arr_name.push_str(name);
            arr_name.push_str("[0]");
            gl.get_uniform_location(program, &arr_name)
        }
    })
}

fn upload_uniform_value(cmd: &mut GlCmdBuf, loc_id: u32, val: &UniformValue) {
    if loc_id == 0 {
        return;
    }
    match val {
        UniformValue::Float(v) => cmd.uniform_1f(loc_id, *v),
        UniformValue::Int(v) => cmd.uniform_1i(loc_id, *v),
        UniformValue::Vec2(v) => cmd.uniform_2f(loc_id, v[0], v[1]),
        UniformValue::Vec3(v) => cmd.uniform_3f(loc_id, v[0], v[1], v[2]),
        UniformValue::Vec4(v) => cmd.uniform_4f(loc_id, *v),
        UniformValue::Mat3(m) => {
            cmd.uniform_mat3(loc_id, bytemuck::cast_ref(m));
        }
        UniformValue::Mat4(m) => {
            cmd.uniform_mat4(loc_id, bytemuck::cast_ref(m));
        }
        UniformValue::FloatArray(v) => {
            cmd.uniform_1fv(loc_id, v);
        }
        UniformValue::Vec2Array(v) => {
            cmd.uniform_2fv(loc_id, bytemuck::cast_slice(v));
        }
        UniformValue::Vec3Array(v) => {
            cmd.uniform_3fv(loc_id, bytemuck::cast_slice(v));
        }
        UniformValue::Vec4Array(v) => {
            cmd.uniform_4fv(loc_id, bytemuck::cast_slice(v));
        }
        UniformValue::Mat4Array(v) => {
            cmd.uniform_mat4v(loc_id, bytemuck::cast_slice(v));
        }
    }
}

struct GlRawShader {
    desc: RawShaderDesc,
    hash: u64,
    allow_shadow_sampler: bool,
    allow_ibl_sampler: bool,
    /// `[0..4]` = `(skinned, morphed)` mesh variants; `[4]` = fallback fullscreen blit variant.
    variants: [Option<GlRawProgram>; 5],
}

impl GlRawShader {
    const BLIT_VARIANT: usize = 4;

    const fn variant_index(skinned: bool, morphed: bool) -> usize {
        (if skinned { 2 } else { 0 }) | (if morphed { 1 } else { 0 })
    }

    #[inline(never)]
    fn new(
        gl: &GL,
        desc: RawShaderDesc,
        max_texture_units: u32,
        defer_check: bool,
        state: &mut GlState,
    ) -> Result<Self> {
        let hash = desc.source_hash();
        let (allow_shadow_sampler, allow_ibl_sampler) =
            desc.engine_sampler_budget(max_texture_units);
        let vs_src = desc.preprocess_glsl_vs_with_morph(false, false);
        let fs_src = desc.preprocess_glsl_fs_with_budget(allow_shadow_sampler, allow_ibl_sampler);
        let prog = GlRawProgram::start(gl, &vs_src, &fs_src, &desc, defer_check, state)?;
        Ok(Self {
            desc,
            hash,
            allow_shadow_sampler,
            allow_ibl_sampler,
            variants: [Some(prog), None, None, None, None],
        })
    }

    fn ensure_variant(
        &mut self,
        gl: &GL,
        skinned: bool,
        morphed: bool,
        defer_check: bool,
        state: &mut GlState,
    ) -> Result<bool> {
        let idx = Self::variant_index(skinned, morphed);
        if self.variants[idx].is_some() {
            return Ok(false);
        }
        let vs_src = self.desc.preprocess_glsl_vs_with_morph(skinned, morphed);
        let fs_src = self
            .desc
            .preprocess_glsl_fs_with_budget(self.allow_shadow_sampler, self.allow_ibl_sampler);
        let prog = GlRawProgram::start(gl, &vs_src, &fs_src, &self.desc, defer_check, state)?;
        self.variants[idx] = Some(prog);
        Ok(true)
    }

    fn is_fullscreen_vertex_id(&self) -> bool {
        self.desc.glsl_vs.contains("gl_VertexID")
    }

    fn blit_slot(&self) -> usize {
        if self.is_fullscreen_vertex_id() && self.variants[0].is_some() {
            0
        } else {
            Self::BLIT_VARIANT
        }
    }

    fn ensure_blit_program_async(
        &mut self,
        gl: &GL,
        defer_check: bool,
        state: &mut GlState,
    ) -> Result<bool> {
        if self.is_fullscreen_vertex_id() && self.variants[0].is_some() {
            return Ok(false);
        }
        if self.variants[Self::BLIT_VARIANT].is_some() {
            return Ok(false);
        }
        let fs_src = self
            .desc
            .preprocess_glsl_fs_with_budget(self.allow_shadow_sampler, self.allow_ibl_sampler);
        let vs_src = if self.is_fullscreen_vertex_id() {
            self.desc.preprocess_glsl_vs_with_morph(false, false)
        } else {
            VS_BLIT_POST.to_owned()
        };
        let prog = GlRawProgram::start(gl, &vs_src, &fs_src, &self.desc, defer_check, state)?;
        self.variants[Self::BLIT_VARIANT] = Some(prog);
        Ok(true)
    }

    fn ensure_blit_program(&mut self, gl: &GL, state: &mut GlState) -> Result<()> {
        let _ = self.ensure_blit_program_async(gl, false, state)?;
        let slot = self.blit_slot();
        if let Some(prog) = self.variants[slot].as_mut() {
            prog.finalize_blocking(gl, &self.desc, state)?;
        }
        Ok(())
    }

    fn active_blit_program_mut(&mut self) -> Option<&mut GlRawProgram> {
        let slot = self.blit_slot();
        self.variants[slot].as_mut()
    }

    fn has_active_program(&self, active: Option<ActiveProgram>) -> bool {
        self.variants
            .iter()
            .flatten()
            .any(|prog| active == Some(ActiveProgram::Raw(prog.tag)))
    }

    fn destroy(&self, gl: &GL) {
        for prog in self.variants.iter().flatten() {
            prog.destroy(gl);
        }
    }
}

#[inline(never)]
fn gl_rt_format_spec(
    fmt: RenderTargetFormat,
    has_float_rt: bool,
    has_half_float_rt: bool,
) -> (u32, u32, u32, u32, bool) {
    let can_half = has_float_rt || has_half_float_rt;
    match fmt {
        RenderTargetFormat::Rgba8Unorm => {
            (GL::RGBA8, GL::RGBA, GL::UNSIGNED_BYTE, GL::LINEAR, true)
        }
        RenderTargetFormat::Rgba16Float => {
            if can_half {
                (GL::RGBA16F, GL::RGBA, GL::HALF_FLOAT, GL::LINEAR, true)
            } else {
                (GL::RGBA8, GL::RGBA, GL::UNSIGNED_BYTE, GL::LINEAR, true)
            }
        }
        RenderTargetFormat::Rgba32Float => {
            if has_float_rt {
                (GL::RGBA32F, GL::RGBA, GL::FLOAT, GL::NEAREST, false)
            } else if can_half {
                (GL::RGBA16F, GL::RGBA, GL::HALF_FLOAT, GL::LINEAR, true)
            } else {
                (GL::RGBA8, GL::RGBA, GL::UNSIGNED_BYTE, GL::LINEAR, true)
            }
        }
        RenderTargetFormat::Rg32Float => {
            if has_float_rt {
                (GL::RG32F, GL::RG, GL::FLOAT, GL::NEAREST, false)
            } else if can_half {
                (GL::RG16F, GL::RG, GL::HALF_FLOAT, GL::LINEAR, true)
            } else {
                (GL::RGBA8, GL::RGBA, GL::UNSIGNED_BYTE, GL::LINEAR, true)
            }
        }
        RenderTargetFormat::R8Unorm => (GL::R8, GL::RED, GL::UNSIGNED_BYTE, GL::LINEAR, true),
        RenderTargetFormat::R16Float => {
            if can_half {
                (GL::R16F, GL::RED, GL::HALF_FLOAT, GL::LINEAR, true)
            } else {
                (GL::R8, GL::RED, GL::UNSIGNED_BYTE, GL::LINEAR, true)
            }
        }
        RenderTargetFormat::Rg16Float => {
            if can_half {
                (GL::RG16F, GL::RG, GL::HALF_FLOAT, GL::LINEAR, true)
            } else {
                (GL::RGBA8, GL::RGBA, GL::UNSIGNED_BYTE, GL::LINEAR, true)
            }
        }
        RenderTargetFormat::Rgba32Uint => (
            GL::RGBA32UI,
            GL::RGBA_INTEGER,
            GL::UNSIGNED_INT,
            GL::NEAREST,
            false,
        ),
    }
}

#[allow(clippy::struct_excessive_bools)]
struct GlUserRenderTarget {
    desc: RenderTargetDesc,
    fbo: WebGlFramebuffer,
    fbo_id: u32,
    msaa_fbo: Option<WebGlFramebuffer>,
    msaa_fbo_id: u32,
    color_attachments: Vec<(WebGlTexture, u64, RenderTargetFormat, bool)>,
    msaa_color_rbos: Vec<WebGlRenderbuffer>,
    depth_tex: Option<(WebGlTexture, u64)>,
    depth_rbo: Option<WebGlRenderbuffer>,
    /// Pre-allocated single-attachment drawBuffers arrays (eliminates per-frame JS Array allocs).
    single_att_bufs: Vec<Array>,
    /// Pre-allocated full-MRT drawBuffers array.
    all_att_bufs: Array,
    /// Deferred MSAA resolve flags (skipping depth-only passes that are overwritten by color passes).
    msaa_color_dirty: bool,
    msaa_depth_dirty: bool,
    mipmaps_dirty: bool,
    size: [u32; 2],
    samples: i32,
    has_stencil: bool,
    mipmaps: bool,
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn alloc_rt_tex_2d(
    gl: &GL,
    unit: usize,
    internal_fmt: u32,
    width: i32,
    height: i32,
    pixel_fmt: u32,
    pixel_ty: u32,
    min_filter: u32,
    mag_filter: u32,
    gen_mipmaps: bool,
    is_depth: bool,
    state: &mut GlState,
) -> Result<(WebGlTexture, u64)> {
    let tex = gl
        .create_texture()
        .context("failed to allocate user render target texture")?;
    state.tex_tags[unit] = u64::MAX;
    gl.bind_texture(GL::TEXTURE_2D, Some(&tex));
    let res = gl.tex_image_2d_with_i32_and_i32_and_i32_and_format_and_type_and_opt_u8_array(
        GL::TEXTURE_2D,
        0,
        gl_i32(internal_fmt),
        width,
        height,
        0,
        pixel_fmt,
        pixel_ty,
        None,
    );
    if let Err(err) = res {
        gl.bind_texture(GL::TEXTURE_2D, None);
        state.tex_tags[unit] = 0;
        gl.delete_texture(Some(&tex));
        return Err(js_err("user render target texture allocation failed", err));
    }
    tex_params_2d(
        gl,
        min_filter,
        mag_filter,
        GL::CLAMP_TO_EDGE,
        GL::CLAMP_TO_EDGE,
    );
    if gen_mipmaps {
        gl.generate_mipmap(GL::TEXTURE_2D);
    }
    if is_depth {
        gl.tex_parameteri(GL::TEXTURE_2D, GL::TEXTURE_COMPARE_MODE, gl_i32(GL::NONE));
    }
    gl.bind_texture(GL::TEXTURE_2D, None);
    state.tex_tags[unit] = 0;
    Ok((tex, state.alloc_tag()))
}

fn delete_rt_textures(
    gl: &GL,
    color_attachments: &[(WebGlTexture, u64, RenderTargetFormat, bool)],
    depth_tex: Option<&(WebGlTexture, u64)>,
) {
    for (t, _, _, _) in color_attachments {
        gl.delete_texture(Some(t));
    }
    if let Some((dtex, _)) = depth_tex {
        gl.delete_texture(Some(dtex));
    }
}

impl GlUserRenderTarget {
    #[allow(clippy::too_many_lines)]
    #[inline(never)]
    fn new(
        gl: &GL,
        desc: &RenderTargetDesc,
        has_float_rt: bool,
        has_half_float_rt: bool,
        max_samples: i32,
        state: &mut GlState,
    ) -> Result<Self> {
        let width = gl_i32(desc.width);
        let height = gl_i32(desc.height);
        let formats = desc.effective_formats();
        let req_samples = gl_i32(desc.samples).min(max_samples).max(1);
        let has_int_attachment = formats
            .iter()
            .any(|f| matches!(f, RenderTargetFormat::Rgba32Uint));
        let samples = if has_int_attachment { 1 } else { req_samples };

        let mut color_attachments: Vec<(WebGlTexture, u64, RenderTargetFormat, bool)> =
            Vec::with_capacity(formats.len());
        let unit = state.flush_active_unit();

        for &fmt in &formats {
            let (internal_fmt, pixel_fmt, pixel_ty, base_filter, filterable) =
                gl_rt_format_spec(fmt, has_float_rt, has_half_float_rt);
            let min_filter = if desc.mipmaps && filterable {
                GL::LINEAR_MIPMAP_LINEAR
            } else {
                base_filter
            };
            let (tex, tag) = match alloc_rt_tex_2d(
                gl,
                unit,
                internal_fmt,
                width,
                height,
                pixel_fmt,
                pixel_ty,
                min_filter,
                base_filter,
                desc.mipmaps && filterable,
                false,
                state,
            ) {
                Ok(v) => v,
                Err(err) => {
                    delete_rt_textures(gl, &color_attachments, None);
                    return Err(err);
                }
            };
            color_attachments.push((tex, tag, fmt, filterable));
        }

        let depth_tex = if desc.depth {
            let (d_internal, d_fmt, d_ty) = if desc.stencil {
                (
                    GL::DEPTH24_STENCIL8,
                    GL::DEPTH_STENCIL,
                    GL::UNSIGNED_INT_24_8,
                )
            } else {
                (GL::DEPTH_COMPONENT24, GL::DEPTH_COMPONENT, GL::UNSIGNED_INT)
            };
            match alloc_rt_tex_2d(
                gl,
                unit,
                d_internal,
                width,
                height,
                d_fmt,
                d_ty,
                GL::NEAREST,
                GL::NEAREST,
                false,
                true,
                state,
            ) {
                Ok(v) => Some(v),
                Err(err) => {
                    delete_rt_textures(gl, &color_attachments, None);
                    return Err(err);
                }
            }
        } else {
            None
        };

        let fbo = match gl
            .create_framebuffer()
            .context("failed to allocate user render target framebuffer")
        {
            Ok(f) => f,
            Err(err) => {
                delete_rt_textures(gl, &color_attachments, depth_tex.as_ref());
                return Err(err);
            }
        };
        gl.bind_framebuffer(GL::FRAMEBUFFER, Some(&fbo));
        let draw_bufs = Array::new();
        for (i, (tex, _, _, _)) in color_attachments.iter().enumerate() {
            let att = GL::COLOR_ATTACHMENT0 + usize_u32(i);
            gl.framebuffer_texture_2d(GL::FRAMEBUFFER, att, GL::TEXTURE_2D, Some(tex), 0);
            draw_bufs.push(&JsValue::from(att));
        }
        gl.draw_buffers(&draw_bufs);
        if let Some((dtex, _)) = &depth_tex {
            let d_att = if desc.stencil {
                GL::DEPTH_STENCIL_ATTACHMENT
            } else {
                GL::DEPTH_ATTACHMENT
            };
            gl.framebuffer_texture_2d(GL::FRAMEBUFFER, d_att, GL::TEXTURE_2D, Some(dtex), 0);
        }
        let status = gl.check_framebuffer_status(GL::FRAMEBUFFER);
        gl.bind_framebuffer(GL::FRAMEBUFFER, None);
        if status != GL::FRAMEBUFFER_COMPLETE {
            gl.delete_framebuffer(Some(&fbo));
            delete_rt_textures(gl, &color_attachments, depth_tex.as_ref());
            let _ = status;
            return Err(anyhow!("user render target framebuffer incomplete"));
        }

        let mut msaa_fbo = None;
        let mut msaa_color_rbos = Vec::new();
        let mut depth_rbo = None;
        if samples > 1 {
            let mfbo = gl
                .create_framebuffer()
                .context("failed to allocate MSAA user render target framebuffer")?;
            gl.bind_framebuffer(GL::FRAMEBUFFER, Some(&mfbo));
            let msaa_draw_bufs = Array::new();
            for (i, &fmt) in formats.iter().enumerate() {
                let (internal_fmt, _, _, _, _) =
                    gl_rt_format_spec(fmt, has_float_rt, has_half_float_rt);
                let rbo = gl
                    .create_renderbuffer()
                    .context("failed to allocate MSAA color renderbuffer")?;
                gl.bind_renderbuffer(GL::RENDERBUFFER, Some(&rbo));
                gl.renderbuffer_storage_multisample(
                    GL::RENDERBUFFER,
                    samples,
                    internal_fmt,
                    width,
                    height,
                );
                let att = GL::COLOR_ATTACHMENT0 + usize_u32(i);
                gl.framebuffer_renderbuffer(GL::FRAMEBUFFER, att, GL::RENDERBUFFER, Some(&rbo));
                msaa_draw_bufs.push(&JsValue::from(att));
                msaa_color_rbos.push(rbo);
            }
            gl.draw_buffers(&msaa_draw_bufs);
            if desc.depth || desc.stencil {
                let drbo = gl
                    .create_renderbuffer()
                    .context("failed to allocate MSAA depth renderbuffer")?;
                gl.bind_renderbuffer(GL::RENDERBUFFER, Some(&drbo));
                let (d_int, d_att) = if desc.stencil {
                    (GL::DEPTH24_STENCIL8, GL::DEPTH_STENCIL_ATTACHMENT)
                } else {
                    (GL::DEPTH_COMPONENT24, GL::DEPTH_ATTACHMENT)
                };
                gl.renderbuffer_storage_multisample(
                    GL::RENDERBUFFER,
                    samples,
                    d_int,
                    width,
                    height,
                );
                gl.framebuffer_renderbuffer(GL::FRAMEBUFFER, d_att, GL::RENDERBUFFER, Some(&drbo));
                depth_rbo = Some(drbo);
            }
            gl.bind_renderbuffer(GL::RENDERBUFFER, None);
            let mstatus = gl.check_framebuffer_status(GL::FRAMEBUFFER);
            gl.bind_framebuffer(GL::FRAMEBUFFER, None);
            if mstatus == GL::FRAMEBUFFER_COMPLETE {
                msaa_fbo = Some(mfbo);
            } else {
                gl.delete_framebuffer(Some(&mfbo));
                for rbo in msaa_color_rbos.drain(..) {
                    gl.delete_renderbuffer(Some(&rbo));
                }
                if let Some(drbo) = depth_rbo.take() {
                    gl.delete_renderbuffer(Some(&drbo));
                }
            }
        }

        let single_att_bufs: Vec<Array> = (0..color_attachments.len())
            .map(|i| Array::of1(&JsValue::from(GL::COLOR_ATTACHMENT0 + usize_u32(i))))
            .collect();
        let all_att_bufs = Array::new();
        for i in 0..color_attachments.len() {
            all_att_bufs.push(&JsValue::from(GL::COLOR_ATTACHMENT0 + usize_u32(i)));
        }

        let fbo_id = state.reg_obj(fbo.as_ref());
        let msaa_fbo_id = msaa_fbo
            .as_ref()
            .map_or(0, |mfbo| state.reg_obj(mfbo.as_ref()));

        Ok(Self {
            desc: desc.clone(),
            fbo,
            fbo_id,
            msaa_fbo,
            msaa_fbo_id,
            color_attachments,
            msaa_color_rbos,
            depth_tex,
            depth_rbo,
            single_att_bufs,
            all_att_bufs,
            msaa_color_dirty: false,
            msaa_depth_dirty: false,
            mipmaps_dirty: false,
            size: [desc.width, desc.height],
            samples,
            has_stencil: desc.stencil,
            mipmaps: desc.mipmaps,
        })
    }

    const fn draw_fbo_id(&self) -> u32 {
        if self.msaa_fbo_id != 0 {
            self.msaa_fbo_id
        } else {
            self.fbo_id
        }
    }

    fn resolve_msaa_parts(
        &mut self,
        gl: &GL,
        state: &mut GlState,
        want_color: bool,
        want_depth: bool,
    ) {
        let Some(mfbo) = &self.msaa_fbo else {
            return;
        };
        let do_color = want_color && self.msaa_color_dirty;
        let do_depth = want_depth && self.msaa_depth_dirty && self.depth_tex.is_some();
        if !do_color && !do_depth {
            return;
        }
        let w = gl_i32(self.size[0]);
        let h = gl_i32(self.size[1]);
        let n_att = self.color_attachments.len();
        if n_att <= 1 {
            state.cmd.disable(GL::SCISSOR_TEST);
            if do_color {
                let filter = if self.color_attachments.first().is_none_or(|a| a.3) {
                    GL::LINEAR
                } else {
                    GL::NEAREST
                };
                state.cmd.blit_framebuffer(
                    self.msaa_fbo_id,
                    self.fbo_id,
                    0,
                    0,
                    w,
                    h,
                    0,
                    0,
                    w,
                    h,
                    GL::COLOR_BUFFER_BIT,
                    filter,
                );
                self.msaa_color_dirty = false;
            }
            if do_depth {
                let bits = if self.has_stencil {
                    GL::DEPTH_BUFFER_BIT | GL::STENCIL_BUFFER_BIT
                } else {
                    GL::DEPTH_BUFFER_BIT
                };
                state.cmd.blit_framebuffer(
                    self.msaa_fbo_id,
                    self.fbo_id,
                    0,
                    0,
                    w,
                    h,
                    0,
                    0,
                    w,
                    h,
                    bits,
                    GL::NEAREST,
                );
                self.msaa_depth_dirty = false;
            }
            state.cmd.bind_framebuffer(GL::READ_FRAMEBUFFER, 0);
            state.cmd.bind_framebuffer(GL::DRAW_FRAMEBUFFER, 0);
            return;
        }
        state.cmd.disable(GL::SCISSOR_TEST);
        state.flush();
        gl.bind_framebuffer(GL::READ_FRAMEBUFFER, Some(mfbo));
        gl.bind_framebuffer(GL::DRAW_FRAMEBUFFER, Some(&self.fbo));
        if do_color {
            for (i, &(_, _, _, filterable)) in self.color_attachments.iter().enumerate() {
                let att = GL::COLOR_ATTACHMENT0 + usize_u32(i);
                gl.read_buffer(att);
                gl.draw_buffers(&self.single_att_bufs[i]);
                let filter = if filterable { GL::LINEAR } else { GL::NEAREST };
                gl.blit_framebuffer(0, 0, w, h, 0, 0, w, h, GL::COLOR_BUFFER_BIT, filter);
            }
            gl.draw_buffers(&self.all_att_bufs);
            gl.read_buffer(GL::COLOR_ATTACHMENT0);
            self.msaa_color_dirty = false;
        }
        if do_depth {
            let bits = if self.has_stencil {
                GL::DEPTH_BUFFER_BIT | GL::STENCIL_BUFFER_BIT
            } else {
                GL::DEPTH_BUFFER_BIT
            };
            gl.blit_framebuffer(0, 0, w, h, 0, 0, w, h, bits, GL::NEAREST);
            self.msaa_depth_dirty = false;
        }
        gl.bind_framebuffer(GL::READ_FRAMEBUFFER, None);
        gl.bind_framebuffer(GL::DRAW_FRAMEBUFFER, None);
    }

    fn destroy(&self, gl: &GL) {
        gl.delete_framebuffer(Some(&self.fbo));
        if let Some(mfbo) = &self.msaa_fbo {
            gl.delete_framebuffer(Some(mfbo));
        }
        for (tex, _, _, _) in &self.color_attachments {
            gl.delete_texture(Some(tex));
        }
        for rbo in &self.msaa_color_rbos {
            gl.delete_renderbuffer(Some(rbo));
        }
        if let Some((dtex, _)) = &self.depth_tex {
            gl.delete_texture(Some(dtex));
        }
        if let Some(rbo) = &self.depth_rbo {
            gl.delete_renderbuffer(Some(rbo));
        }
    }
}

#[cfg(feature = "extras")]
struct GlSplats {
    cloud: SplatCloud,
    vbo: WebGlBuffer,
    vao: WebGlVertexArrayObject,
    vao_tag: u64,
    capacity: usize,
    visible_count: i32,
    last_sort_vp: Option<Mat4>,
    last_sort_eye: Option<Vec3>,
}

#[cfg(feature = "extras")]
impl GlSplats {
    #[allow(dead_code)]
    fn new(gl: &GL, cloud: SplatCloud, state: &mut GlState) -> Result<Self> {
        state.unbind_vao(gl);
        let capacity = cloud.len().max(256);
        let byte_len = capacity * size_of::<SplatGpuInstance>();
        let vbo = create_buffer_sized(gl, GL::ARRAY_BUFFER, byte_len, GL::STREAM_DRAW)?;
        let vao = match gl
            .create_vertex_array()
            .context("failed to allocate Gaussian splat VAO")
        {
            Ok(v) => v,
            Err(err) => {
                gl.delete_buffer(Some(&vbo));
                return Err(err);
            }
        };
        let stride = usize_i32(size_of::<SplatGpuInstance>());
        gl.bind_vertex_array(Some(&vao));
        gl.bind_buffer(GL::ARRAY_BUFFER, Some(&vbo));
        for loc in 1..=4u32 {
            let offset = gl_i32((loc - 1) * 16);
            gl.enable_vertex_attrib_array(loc);
            gl.vertex_attrib_pointer_with_i32(loc, 4, GL::FLOAT, false, stride, offset);
            gl.vertex_attrib_divisor(loc, 1);
        }
        gl.bind_vertex_array(None);
        Ok(Self {
            cloud,
            vbo,
            vao,
            vao_tag: state.alloc_tag(),
            capacity,
            visible_count: 0,
            last_sort_vp: None,
            last_sort_eye: None,
        })
    }

    fn destroy(&self, gl: &GL) {
        gl.delete_vertex_array(Some(&self.vao));
        gl.delete_buffer(Some(&self.vbo));
    }
}

#[cfg(feature = "extras")]
struct GlWboitTargets {
    size: [u32; 2],
    fbo: WebGlFramebuffer,
    accum_tex: (WebGlTexture, u64),
    reveal_tex: (WebGlTexture, u64),
    depth_rbo: WebGlRenderbuffer,
    draw_buffers: Array,
}

#[cfg(feature = "extras")]
impl GlWboitTargets {
    #[allow(clippy::too_many_lines)]
    fn new(gl: &GL, size: [u32; 2], state: &mut GlState) -> Result<Self> {
        let w = gl_i32(size[0]);
        let h = gl_i32(size[1]);
        let make_rt = |gl: &GL, state: &mut GlState| -> Result<(WebGlTexture, u64)> {
            let tex = gl
                .create_texture()
                .context("failed to allocate WBOIT render texture")?;
            let unit = state.flush_active_unit();
            state.tex_tags[unit] = u64::MAX;
            gl.bind_texture(GL::TEXTURE_2D, Some(&tex));
            gl.tex_storage_2d(GL::TEXTURE_2D, 1, GL::RGBA16F, w, h);
            gl.tex_parameteri(GL::TEXTURE_2D, GL::TEXTURE_MIN_FILTER, gl_i32(GL::NEAREST));
            gl.tex_parameteri(GL::TEXTURE_2D, GL::TEXTURE_MAG_FILTER, gl_i32(GL::NEAREST));
            gl.tex_parameteri(
                GL::TEXTURE_2D,
                GL::TEXTURE_WRAP_S,
                gl_i32(GL::CLAMP_TO_EDGE),
            );
            gl.tex_parameteri(
                GL::TEXTURE_2D,
                GL::TEXTURE_WRAP_T,
                gl_i32(GL::CLAMP_TO_EDGE),
            );
            gl.bind_texture(GL::TEXTURE_2D, None);
            state.tex_tags[unit] = 0;
            Ok((tex, state.alloc_tag()))
        };
        let accum_tex = make_rt(gl, state)?;
        let reveal_tex = match make_rt(gl, state) {
            Ok(t) => t,
            Err(err) => {
                gl.delete_texture(Some(&accum_tex.0));
                return Err(err);
            }
        };
        let depth_rbo = match gl
            .create_renderbuffer()
            .context("failed to allocate WBOIT depth renderbuffer")
        {
            Ok(rbo) => rbo,
            Err(err) => {
                gl.delete_texture(Some(&accum_tex.0));
                gl.delete_texture(Some(&reveal_tex.0));
                return Err(err);
            }
        };
        gl.bind_renderbuffer(GL::RENDERBUFFER, Some(&depth_rbo));
        gl.renderbuffer_storage(GL::RENDERBUFFER, GL::DEPTH_COMPONENT24, w, h);
        gl.bind_renderbuffer(GL::RENDERBUFFER, None);

        let fbo = match gl
            .create_framebuffer()
            .context("failed to allocate WBOIT framebuffer")
        {
            Ok(f) => f,
            Err(err) => {
                gl.delete_renderbuffer(Some(&depth_rbo));
                gl.delete_texture(Some(&accum_tex.0));
                gl.delete_texture(Some(&reveal_tex.0));
                return Err(err);
            }
        };
        let draw_buffers = Array::of2(
            &JsValue::from(GL::COLOR_ATTACHMENT0),
            &JsValue::from(GL::COLOR_ATTACHMENT1),
        );
        gl.bind_framebuffer(GL::FRAMEBUFFER, Some(&fbo));
        gl.framebuffer_texture_2d(
            GL::FRAMEBUFFER,
            GL::COLOR_ATTACHMENT0,
            GL::TEXTURE_2D,
            Some(&accum_tex.0),
            0,
        );
        gl.framebuffer_texture_2d(
            GL::FRAMEBUFFER,
            GL::COLOR_ATTACHMENT1,
            GL::TEXTURE_2D,
            Some(&reveal_tex.0),
            0,
        );
        gl.framebuffer_renderbuffer(
            GL::FRAMEBUFFER,
            GL::DEPTH_ATTACHMENT,
            GL::RENDERBUFFER,
            Some(&depth_rbo),
        );
        gl.draw_buffers(&draw_buffers);
        let status = gl.check_framebuffer_status(GL::FRAMEBUFFER);
        gl.bind_framebuffer(GL::FRAMEBUFFER, None);
        if status != GL::FRAMEBUFFER_COMPLETE {
            gl.delete_framebuffer(Some(&fbo));
            gl.delete_renderbuffer(Some(&depth_rbo));
            gl.delete_texture(Some(&accum_tex.0));
            gl.delete_texture(Some(&reveal_tex.0));
            let _ = status;
            return Err(anyhow!("WBOIT framebuffer incomplete"));
        }
        Ok(Self {
            size,
            fbo,
            accum_tex,
            reveal_tex,
            depth_rbo,
            draw_buffers,
        })
    }

    fn destroy(&self, gl: &GL) {
        gl.delete_framebuffer(Some(&self.fbo));
        gl.delete_renderbuffer(Some(&self.depth_rbo));
        gl.delete_texture(Some(&self.accum_tex.0));
        gl.delete_texture(Some(&self.reveal_tex.0));
    }
}

#[cfg(feature = "extras")]
struct GlRttCache {
    fbo: WebGlFramebuffer,
    depth_rbo: WebGlRenderbuffer,
    #[allow(dead_code)]
    depth_size: [u32; 2],
}

#[cfg(feature = "extras")]
impl GlRttCache {
    #[allow(dead_code)]
    fn new(gl: &GL, width: u32, height: u32) -> Result<Self> {
        let fbo = gl
            .create_framebuffer()
            .context("failed to allocate RTT framebuffer")?;
        let depth_rbo = match gl
            .create_renderbuffer()
            .context("failed to allocate RTT depth renderbuffer")
        {
            Ok(rbo) => rbo,
            Err(err) => {
                gl.delete_framebuffer(Some(&fbo));
                return Err(err);
            }
        };
        gl.bind_renderbuffer(GL::RENDERBUFFER, Some(&depth_rbo));
        gl.renderbuffer_storage(
            GL::RENDERBUFFER,
            GL::DEPTH_COMPONENT24,
            gl_i32(width),
            gl_i32(height),
        );
        gl.bind_renderbuffer(GL::RENDERBUFFER, None);
        Ok(Self {
            fbo,
            depth_rbo,
            depth_size: [width, height],
        })
    }

    #[allow(dead_code)]
    fn ensure_depth(&mut self, gl: &GL, width: u32, height: u32) {
        if self.depth_size != [width, height] {
            gl.bind_renderbuffer(GL::RENDERBUFFER, Some(&self.depth_rbo));
            gl.renderbuffer_storage(
                GL::RENDERBUFFER,
                GL::DEPTH_COMPONENT24,
                gl_i32(width),
                gl_i32(height),
            );
            gl.bind_renderbuffer(GL::RENDERBUFFER, None);
            self.depth_size = [width, height];
        }
    }

    fn destroy(&self, gl: &GL) {
        gl.delete_framebuffer(Some(&self.fbo));
        gl.delete_renderbuffer(Some(&self.depth_rbo));
    }
}

#[allow(clippy::cast_precision_loss)]
fn inv_dim(n: i32) -> f32 {
    1.0 / n.max(1) as f32
}

#[cfg(feature = "extras")]
#[derive(Clone, Copy, PartialEq, Eq)]
enum InstanceStream {
    Poses,
    WorldModels,
    MvpModels,
}

#[derive(Clone, Copy)]
struct BoneAttachment {
    instance: usize,
    actor_id: usize,
    node: usize,
    offset: Mat4,
}

#[derive(Clone, Copy)]
struct MaterialColorSnapshot {
    base_color: [f32; 4],
    emissive: [f32; 3],
    shade_color: [f32; 3],
    rim_color: [f32; 3],
    matcap_factor: [f32; 3],
    outline_color: [f32; 3],
    base_uv_scale: [f32; 2],
    base_uv_offset: [f32; 2],
}

impl MaterialColorSnapshot {
    fn from_material(mat: &Material) -> Self {
        let mt = mat.mtoon.unwrap_or_default();
        let (base_uv_scale, base_uv_offset) = mat
            .base_map
            .map_or(([1.0, 1.0], [0.0, 0.0]), |bm| (bm.scale, bm.offset));
        Self {
            base_color: mat.base_color,
            emissive: mat.emissive,
            shade_color: mt.shade_color,
            rim_color: mt.rim_color,
            matcap_factor: mt.matcap_factor,
            outline_color: mt.outline_color,
            base_uv_scale,
            base_uv_offset,
        }
    }

    fn apply_to(self, mat: &mut Material) {
        mat.base_color = self.base_color;
        mat.emissive = self.emissive;
        if let Some(bm) = mat.base_map.as_mut() {
            bm.scale = self.base_uv_scale;
            bm.offset = self.base_uv_offset;
        }
        if let Some(mt) = mat.mtoon.as_mut() {
            mt.shade_color = self.shade_color;
            mt.rim_color = self.rim_color;
            mt.matcap_factor = self.matcap_factor;
            mt.outline_color = self.outline_color;
        }
    }
}

struct Resident {
    previous: Option<Frame>,
    actors: Vec<Actor>,
    bone_attachments: Vec<BoneAttachment>,
    expression_material_rest: SmallMap<usize, MaterialColorSnapshot>,
    skins: GlSkins,
    scene: Scene,
    meshes: Vec<GlMesh>,
    #[cfg(feature = "extras")]
    mega_batches: Vec<GlMegaBatch>,
    #[cfg(feature = "extras")]
    instance_mega_map: Vec<Option<(usize, usize)>>,
    morphs: Vec<Option<GlMorphTarget>>,
    textures_3d: Vec<(WebGlTexture, u64)>,
    surfaces: GlSurfaces,
    poses_vbo: Option<WebGlBuffer>,
    poses_vbo_id: u32,
    poses_cap: usize,
    /// Monotonic bump cursor into `poses_vbo` across passes within a single frame (eliminates
    /// mid-frame offset-0 `bufferSubData` stalls / GPU ghosting across Shadow/World/Depth/Color).
    poses_cursor: usize,
    /// Starting `Pose` index in `poses_vbo` for the currently active pass's `plan.poses`.
    poses_base: u32,
    poses_frame_orphaned: bool,
    #[cfg(feature = "extras")]
    models_vbo: Option<WebGlBuffer>,
    #[cfg(feature = "extras")]
    models_vbo_id: u32,
    #[cfg(feature = "extras")]
    models_cap: usize,
    #[cfg(feature = "extras")]
    instance_stream: InstanceStream,
    #[cfg(feature = "extras")]
    models_vbo_synced_world: bool,
    plan: Plan,
    extent: Bounds,
    #[cfg(feature = "extras")]
    animation: Option<Armillary>,
}

impl Resident {
    #[allow(clippy::too_many_arguments)]
    fn new(
        gl: &GL,
        mut scene: Scene,
        deferred_geoms: &[bool],
        max_texture_size: u32,
        has_float_linear: bool,
        can_half_mip: bool,
        max_aniso: f32,
        compressed_caps: GlCompressedCaps,
        state: &mut GlState,
    ) -> Result<Self> {
        scene.validate()?;
        Self::new_validated(
            gl,
            &mut scene,
            deferred_geoms,
            &[],
            &[],
            max_texture_size,
            has_float_linear,
            can_half_mip,
            max_aniso,
            compressed_caps,
            state,
        )
    }

    #[allow(clippy::too_many_arguments, clippy::too_many_lines)]
    fn new_validated(
        gl: &GL,
        scene: &mut Scene,
        deferred_geoms: &[bool],
        clone_geom_source: &[Option<usize>],
        bitmaps: &[Option<web_sys::ImageBitmap>],
        max_texture_size: u32,
        has_float_linear: bool,
        can_half_mip: bool,
        max_aniso: f32,
        compressed_caps: GlCompressedCaps,
        state: &mut GlState,
    ) -> Result<Self> {
        bail_if(!scene.instances.is_empty(), "scene has no mesh instances")?;
        let mut bounds: Vec<Bounds> = Vec::with_capacity(scene.geometries.len());
        for (idx, geom) in scene.geometries.iter().enumerate() {
            if let Some(src_g) = clone_geom_source.get(idx).copied().flatten()
                && src_g < bounds.len()
            {
                bounds.push(bounds[src_g]);
            } else {
                bounds.push(geom.bounds());
            }
        }
        let extent = scene.extent(&bounds);
        bail_if(
            extent.center.is_finite() && extent.half.length().is_finite(),
            "invalid scene bounds",
        )?;
        let mut plan = Plan::new(scene, bounds);

        let mut morphs = Vec::with_capacity(scene.geometries.len());
        morphs.resize_with(scene.geometries.len(), || None);
        let mut morph_cache: Vec<SharedMorphCacheEntry> = Vec::new();
        for (geom_idx, geometry) in scene.geometries.iter().enumerate() {
            if deferred_geoms.get(geom_idx).copied().unwrap_or(false) {
                continue;
            }
            if scene.morph_targets_for(geom_idx).is_some() {
                match build_cached_morph_target(
                    gl,
                    scene,
                    None,
                    geom_idx,
                    max_texture_size,
                    &mut morph_cache,
                    state,
                ) {
                    Ok(gpu_morph) => {
                        let base_b = geometry.bounds();
                        plan.update_bound(
                            geom_idx,
                            inflate_bound_for_morph(base_b, Some(&gpu_morph)),
                        );
                        morphs[geom_idx] = Some(gpu_morph);
                    }
                    Err(err) => {
                        for m in morphs.drain(..).flatten() {
                            m.destroy(gl);
                        }
                        return Err(err);
                    }
                }
            }
        }

        #[cfg(feature = "extras")]
        let (mega_batches, instance_mega_map, mega_geoms) = {
            let mut excluded_geoms = vec![false; scene.geometries.len()];
            for (idx, flag) in excluded_geoms.iter_mut().enumerate() {
                let has_custom_attrs = scene
                    .geometry_custom_attrs
                    .get(idx)
                    .is_some_and(|attrs| !attrs.is_empty());
                *flag = deferred_geoms.get(idx).copied().unwrap_or(false)
                    || morphs[idx].is_some()
                    || scene.morph_targets_for(idx).is_some()
                    || has_custom_attrs;
            }
            let max_mega_rows = (max_texture_size as usize).min(4096);
            plan.enable_mega_batching(scene, &excluded_geoms, max_mega_rows);

            let mut mega_batches = Vec::with_capacity(plan.mega_groups.len());
            let mut instance_mega_map = vec![None; scene.instances.len()];
            let mut mega_geoms = vec![false; scene.geometries.len()];
            for (group_idx, group) in plan.mega_groups.iter().enumerate() {
                match GlMegaBatch::build(gl, scene, group, state) {
                    Ok(batch) => {
                        for (row, &inst_idx) in group.instances.iter().enumerate() {
                            instance_mega_map[inst_idx] = Some((group_idx, row));
                            mega_geoms[scene.instances[inst_idx].geometry] = true;
                        }
                        mega_batches.push(batch);
                    }
                    Err(err) => {
                        for built in &mega_batches {
                            built.destroy(gl);
                        }
                        for m in morphs.drain(..).flatten() {
                            m.destroy(gl);
                        }
                        return Err(err);
                    }
                }
            }
            (mega_batches, instance_mega_map, mega_geoms)
        };
        #[cfg(not(feature = "extras"))]
        let mega_geoms = {
            let _ = max_texture_size;
            vec![false; scene.geometries.len()]
        };

        let mut meshes: Vec<GlMesh> = Vec::with_capacity(scene.geometries.len());
        for (idx, geometry) in scene.geometries.iter().enumerate() {
            let defer = deferred_geoms.get(idx).copied().unwrap_or(false) || mega_geoms[idx];
            if defer
                && let Some(src_g) = clone_geom_source.get(idx).copied().flatten()
                && src_g < meshes.len()
            {
                meshes.push(GlMesh {
                    vbo: None,
                    dyn_pn_vbo: None,
                    dyn_pn_vbo_id: 0,
                    shared_from: Some(src_g),
                    solid_ibo: None,
                    #[cfg(feature = "extras")]
                    wire_ibo: None,
                    custom_attr_vbos: [const { None }; MAX_CUSTOM_VERTEX_ATTRS],
                    custom_attr_divisors: [0u32; MAX_CUSTOM_VERTEX_ATTRS],
                    custom_attr_caps: [0usize; MAX_CUSTOM_VERTEX_ATTRS],
                    solid_pose_vaos: Vec::new(),
                    #[cfg(feature = "extras")]
                    solid_model_vaos: Vec::new(),
                    #[cfg(feature = "extras")]
                    wire_vaos: Vec::new(),
                    index_type: meshes[src_g].index_type,
                    count: meshes[src_g].count,
                    draw_start: 0,
                    draw_count: meshes[src_g].count,
                    fp_body_draw_count: meshes[src_g].fp_body_draw_count,
                    white: meshes[src_g].white,
                    has_normals: meshes[src_g].has_normals,
                    #[cfg(feature = "extras")]
                    reordered: false,
                    dynamic_vbo: false,
                });
                continue;
            }
            let custom_attrs = scene.geometry_custom_attrs.get(idx).map(Vec::as_slice);
            match GlMesh::new(gl, geometry, custom_attrs, defer, state) {
                Ok(mesh) => meshes.push(mesh),
                Err(err) => {
                    for built in &meshes {
                        built.destroy(gl);
                    }
                    #[cfg(feature = "extras")]
                    for built in &mega_batches {
                        built.destroy(gl);
                    }
                    for m in morphs.drain(..).flatten() {
                        m.destroy(gl);
                    }
                    return Err(err);
                }
            }
        }
        let mut textures_3d = Vec::with_capacity(scene.textures_3d.len());
        for tex3d in &scene.textures_3d {
            match upload_texture_3d(gl, tex3d, has_float_linear, state) {
                Ok(pair) => textures_3d.push(pair),
                Err(err) => {
                    for (t, _) in &textures_3d {
                        gl.delete_texture(Some(t));
                    }
                    for built in &meshes {
                        built.destroy(gl);
                    }
                    #[cfg(feature = "extras")]
                    for built in &mega_batches {
                        built.destroy(gl);
                    }
                    for m in morphs.drain(..).flatten() {
                        m.destroy(gl);
                    }
                    return Err(err);
                }
            }
        }
        let surfaces = match GlSurfaces::new(
            gl,
            scene,
            bitmaps,
            compressed_caps,
            has_float_linear,
            can_half_mip,
            max_aniso,
            state,
        ) {
            Ok(surfaces) => surfaces,
            Err(err) => {
                for (t, _) in &textures_3d {
                    gl.delete_texture(Some(t));
                }
                for built in &meshes {
                    built.destroy(gl);
                }
                #[cfg(feature = "extras")]
                for built in &mega_batches {
                    built.destroy(gl);
                }
                for m in morphs.drain(..).flatten() {
                    m.destroy(gl);
                }
                return Err(err);
            }
        };
        Ok(Self {
            previous: None,
            actors: Vec::new(),
            bone_attachments: Vec::new(),
            expression_material_rest: SmallMap::new(),
            skins: GlSkins::default(),
            scene: std::mem::take(scene),
            meshes,
            #[cfg(feature = "extras")]
            mega_batches,
            #[cfg(feature = "extras")]
            instance_mega_map,
            morphs,
            textures_3d,
            surfaces,
            poses_vbo: None,
            poses_vbo_id: 0,
            poses_cap: 0,
            poses_cursor: 0,
            poses_base: 0,
            poses_frame_orphaned: false,
            #[cfg(feature = "extras")]
            models_vbo: None,
            #[cfg(feature = "extras")]
            models_vbo_id: 0,
            #[cfg(feature = "extras")]
            models_cap: 0,
            #[cfg(feature = "extras")]
            instance_stream: InstanceStream::Poses,
            #[cfg(feature = "extras")]
            models_vbo_synced_world: false,
            plan,
            extent,
            #[cfg(feature = "extras")]
            animation: None,
        })
    }

    #[cfg(feature = "extras")]
    fn rebuild_mega_batches(
        &mut self,
        gl: &GL,
        max_texture_size: u32,
        state: &mut GlState,
    ) -> Result<()> {
        state.unbind_vao(gl);
        for old in self.mega_batches.drain(..) {
            state.unbind_texture_tag(gl, old.mat_tex_tag);
            old.destroy(gl);
        }
        self.instance_mega_map.clear();
        self.instance_mega_map
            .resize(self.scene.instances.len(), None);

        let mut excluded_geoms = vec![false; self.scene.geometries.len()];
        for (idx, flag) in excluded_geoms.iter_mut().enumerate() {
            let skinned = self.skins.streams.get(idx).is_some_and(Option::is_some);
            let morphed = self.morphs.get(idx).is_some_and(Option::is_some);
            let has_custom_attrs = self
                .scene
                .geometry_custom_attrs
                .get(idx)
                .is_some_and(|attrs| !attrs.is_empty());
            *flag = skinned || morphed || has_custom_attrs;
        }
        let max_mega_rows = (max_texture_size as usize).min(4096);
        self.plan
            .enable_mega_batching(&self.scene, &excluded_geoms, max_mega_rows);
        for (group_idx, group) in self.plan.mega_groups.iter().enumerate() {
            let batch = GlMegaBatch::build(gl, &self.scene, group, state)?;
            for (row, &inst_idx) in group.instances.iter().enumerate() {
                self.instance_mega_map[inst_idx] = Some((group_idx, row));
            }
            self.mega_batches.push(batch);
        }
        Ok(())
    }

    #[cfg(not(feature = "extras"))]
    #[allow(clippy::unused_self, clippy::unnecessary_wraps)]
    fn rebuild_mega_batches(
        &mut self,
        _gl: &GL,
        _max_texture_size: u32,
        _state: &mut GlState,
    ) -> Result<()> {
        Ok(())
    }

    fn has_gpu_morphs(&self) -> bool {
        self.morphs.iter().any(Option::is_some)
    }

    fn destroy(&mut self, gl: &GL) {
        self.skins.destroy(gl);
        self.surfaces.destroy(gl);
        for (tex, _) in &self.textures_3d {
            gl.delete_texture(Some(tex));
        }
        #[cfg(feature = "extras")]
        for batch in &self.mega_batches {
            batch.destroy(gl);
        }
        for morph in self.morphs.drain(..).flatten() {
            morph.destroy(gl);
        }
        for mesh in &self.meshes {
            mesh.destroy(gl);
        }
        if let Some(vbo) = &self.poses_vbo {
            gl.delete_buffer(Some(vbo));
        }
        #[cfg(feature = "extras")]
        if let Some(vbo) = &self.models_vbo {
            gl.delete_buffer(Some(vbo));
        }
    }

    #[inline]
    #[allow(clippy::unused_self)]
    fn invalidate_models_vbo(&mut self) {
        #[cfg(feature = "extras")]
        {
            self.models_vbo_synced_world = false;
        }
    }
}

#[derive(Clone, Copy)]
struct DrawChoice {
    program: ProgramKind,
    flags: u8,
}

impl DrawChoice {
    const fn new(program: ProgramKind, flags: u8) -> Self {
        Self { program, flags }
    }

    const fn has(self, flag: u8) -> bool {
        (self.flags & flag) != 0
    }
}

#[cfg(feature = "extras")]
fn choose_projected_unlit(
    material: &Material,
    gl_mat: &GlMaterial,
    front: bool,
    one_bone: bool,
) -> DrawChoice {
    let opaque = !material.is_blended() && material.alpha_cutoff == 0.0;
    let solid = opaque && material.base_map.is_none();
    let mut flags = DRAW_PROJECTED;
    let _ = front;
    if solid {
        let program = if one_bone {
            ProgramKind::ProjectSkin1Solid
        } else {
            ProgramKind::ProjectSkin4Solid
        };
        return DrawChoice::new(program, flags | DRAW_MAT_UBO);
    }
    flags |= DRAW_BASE_TEX;
    if opaque && gl_mat.identity_base_uv && gl_mat.white_base_rgb {
        let program = if one_bone {
            ProgramKind::ProjectSkin1IdRaw
        } else {
            ProgramKind::ProjectSkin4IdRaw
        };
        return DrawChoice::new(program, flags);
    }
    let program = match (opaque, gl_mat.identity_base_uv, one_bone) {
        (true, true, true) => ProgramKind::ProjectSkin1IdOpaque,
        (true, true, false) => ProgramKind::ProjectSkin4IdOpaque,
        (true, false, true) => ProgramKind::ProjectSkin1Opaque,
        (true, false, false) => ProgramKind::ProjectSkin4Opaque,
        (false, true, true) => ProgramKind::ProjectSkin1IdCutout,
        (false, true, false) => ProgramKind::ProjectSkin4IdCutout,
        (false, false, true) => ProgramKind::ProjectSkin1Cutout,
        (false, false, false) => ProgramKind::ProjectSkin4Cutout,
    };
    DrawChoice::new(program, flags | DRAW_MAT_UBO)
}

#[allow(clippy::too_many_arguments, clippy::fn_params_excessive_bools)]
fn choose_unlit_draw(
    material: &Material,
    gl_mat: &GlMaterial,
    mesh: &GlMesh,
    front: bool,
    stream: Option<&GlSkinStream>,
    independent: bool,
    use_mvp: bool,
    fog_active: bool,
) -> DrawChoice {
    let skinned = stream.is_some();
    #[cfg(not(feature = "extras"))]
    {
        let _ = (
            material,
            gl_mat,
            mesh,
            front,
            independent,
            use_mvp,
            fog_active,
        );
        DrawChoice::new(
            if skinned {
                ProgramKind::SkinColor
            } else {
                ProgramKind::Color
            },
            DRAW_MAT_UBO | DRAW_BASE_TEX | DRAW_FULL_MAPS,
        )
    }
    #[cfg(feature = "extras")]
    {
        if fog_active {
            return DrawChoice::new(
                if skinned {
                    ProgramKind::SkinColor
                } else {
                    ProgramKind::Color
                },
                DRAW_MAT_UBO | DRAW_BASE_TEX | DRAW_FULL_MAPS,
            );
        }
        let plain = mesh.white && material.emissive.iter().all(|&x| x == 0.0);
        let can_project = matches!(stream.map(|s| s.source), Some(GlSkinSource::Actor { .. }));
        let shared_root = can_project && !independent;
        let cull_mode = material.effective_cull_mode();
        let can_cull_or_two_sided = cull_mode == CullMode::None || front;

        // Depth-only prepasses (`color_write == false`) must match the exact `u_vp * (M * (skin * pos))`
        // arithmetic of the subsequent lit/color pass so clip-space Z is bit-for-bit invariant (zero
        // 1-ULP Z-fighting on overlapping translucent/blended hems).
        if plain && shared_root && can_cull_or_two_sided && material.color_write {
            let one_bone = stream.is_some_and(|s| s.max_bones == 1);
            return choose_projected_unlit(material, gl_mat, front, one_bone);
        }

        if plain && can_cull_or_two_sided {
            let opaque = !material.is_blended() && material.alpha_cutoff == 0.0;
            let solid = opaque && material.base_map.is_none() && !skinned;
            let mut flags = 0u8;
            if opaque && !solid && !skinned && gl_mat.identity_base_uv && gl_mat.white_base_rgb {
                let program = if use_mvp {
                    ProgramKind::OpaqueIdRawMvp
                } else {
                    ProgramKind::OpaqueIdRaw
                };
                return DrawChoice::new(program, flags | DRAW_BASE_TEX);
            }
            let program = match (solid, opaque, skinned, use_mvp) {
                (true, _, _, true) => ProgramKind::OpaqueSolidMvp,
                (true, _, _, false) => ProgramKind::OpaqueSolid,
                (false, true, false, true) => ProgramKind::OpaqueMvp,
                (false, true, false, false) => ProgramKind::Opaque,
                (false, true, true, true) => ProgramKind::SkinOpaqueMvp,
                (false, true, true, false) => ProgramKind::SkinOpaque,
                (false, false, false, true) => ProgramKind::CutoutMvp,
                (false, false, false, false) => ProgramKind::Cutout,
                (false, false, true, true) => ProgramKind::SkinCutoutMvp,
                (false, false, true, false) => ProgramKind::SkinCutout,
            };
            flags |= DRAW_MAT_UBO;
            if !solid {
                flags |= DRAW_BASE_TEX;
            }
            return DrawChoice::new(program, flags);
        }

        DrawChoice::new(
            if skinned {
                ProgramKind::SkinColor
            } else {
                ProgramKind::Color
            },
            DRAW_MAT_UBO | DRAW_BASE_TEX | DRAW_FULL_MAPS,
        )
    }
}

#[allow(clippy::too_many_arguments, clippy::fn_params_excessive_bools)]
fn choose_draw(
    material: &Material,
    gl_mat: &GlMaterial,
    camera: Camera,
    mesh: &GlMesh,
    front: bool,
    stream: Option<&GlSkinStream>,
    independent: bool,
    use_mvp: bool,
    env_lit_legacy: bool,
    fog_active: bool,
) -> DrawChoice {
    let skinned = stream.is_some();
    #[cfg(feature = "extras")]
    if camera.wireframe {
        return DrawChoice::new(
            if skinned {
                ProgramKind::SkinWire
            } else {
                ProgramKind::Wire
            },
            DRAW_MAT_UBO,
        );
    }

    if camera.light == 3 || !material.unlit {
        #[cfg(feature = "extras")]
        {
            let cull_mode = material.effective_cull_mode();
            let simple_lit = env_lit_legacy
                && !material.has_physical()
                && camera.light != 3
                && !material.is_blended()
                && material.alpha_cutoff == 0.0
                && material.normal_map.is_none()
                && material.mr_map.is_none()
                && material.emissive.iter().all(|&x| x == 0.0)
                && mesh.white
                && mesh.has_normals
                && (cull_mode == CullMode::None || front);
            if simple_lit {
                let has_tex = material.base_map.is_some();
                let program = match (skinned, has_tex) {
                    (false, false) => ProgramKind::LitSimple,
                    (false, true) => ProgramKind::LitSimpleTex,
                    (true, false) => ProgramKind::SkinLitSimple,
                    (true, true) => ProgramKind::SkinLitSimpleTex,
                };
                let mut flags = DRAW_MAT_UBO | DRAW_SHADOW_MAP;
                if has_tex {
                    flags |= DRAW_BASE_TEX;
                }
                return DrawChoice::new(program, flags);
            }
        }
        #[cfg(not(feature = "extras"))]
        let _ = env_lit_legacy;
        return DrawChoice::new(
            if skinned {
                ProgramKind::SkinLit
            } else {
                ProgramKind::Lit
            },
            DRAW_MAT_UBO
                | DRAW_BASE_TEX
                | DRAW_FULL_MAPS
                | DRAW_SHADOW_MAP
                | DRAW_ENV_REFRACT
                | DRAW_LIGHTS_TEX,
        );
    }

    choose_unlit_draw(
        material,
        gl_mat,
        mesh,
        front,
        stream,
        independent,
        use_mvp,
        fog_active,
    )
}

fn create_shadow_targets(
    gl: &GL,
    size: u32,
    state: &mut GlState,
) -> Result<(WebGlFramebuffer, WebGlTexture, u64)> {
    let dim = gl_i32(size);
    let shadow_tex = gl
        .create_texture()
        .context("failed to allocate shadow texture")?;
    let unit = state.flush_active_unit();
    state.tex_tags[unit] = u64::MAX;
    gl.bind_texture(GL::TEXTURE_2D, Some(&shadow_tex));
    gl.tex_storage_2d(GL::TEXTURE_2D, 1, GL::DEPTH_COMPONENT24, dim, dim);
    tex_params_2d(
        gl,
        GL::LINEAR,
        GL::LINEAR,
        GL::CLAMP_TO_EDGE,
        GL::CLAMP_TO_EDGE,
    );
    gl.tex_parameteri(
        GL::TEXTURE_2D,
        GL::TEXTURE_COMPARE_MODE,
        gl_i32(GL::COMPARE_REF_TO_TEXTURE),
    );
    gl.tex_parameteri(GL::TEXTURE_2D, GL::TEXTURE_COMPARE_FUNC, gl_i32(GL::LEQUAL));
    gl.bind_texture(GL::TEXTURE_2D, None);
    state.tex_tags[unit] = 0;

    let shadow_fbo = gl
        .create_framebuffer()
        .context("failed to allocate shadow framebuffer")?;
    gl.bind_framebuffer(GL::FRAMEBUFFER, Some(&shadow_fbo));
    gl.framebuffer_texture_2d(
        GL::FRAMEBUFFER,
        GL::DEPTH_ATTACHMENT,
        GL::TEXTURE_2D,
        Some(&shadow_tex),
        0,
    );
    gl.draw_buffers(&Array::of1(&JsValue::from(GL::NONE)));
    gl.read_buffer(GL::NONE);
    let status = gl.check_framebuffer_status(GL::FRAMEBUFFER);
    if status != GL::FRAMEBUFFER_COMPLETE {
        gl.bind_framebuffer(GL::FRAMEBUFFER, None);
        gl.delete_framebuffer(Some(&shadow_fbo));
        gl.delete_texture(Some(&shadow_tex));
        let _ = status;
        return Err(anyhow!("shadow framebuffer incomplete"));
    }
    state.cmd.viewport(0, 0, dim, dim);
    state.cmd.clear_depth(1.0);
    state.cmd.clear(GL::DEPTH_BUFFER_BIT);
    state.cmd.bind_framebuffer(GL::FRAMEBUFFER, 0);
    state.flush();
    Ok((shadow_fbo, shadow_tex, state.alloc_tag()))
}

/// Configurable WebGL 2 context creation flags (supports mobile direct-MSAA, transparent canvases,
/// deterministic capture `preserveDrawingBuffer`, and stencil masking).
#[derive(Clone, Debug, PartialEq, Eq)]
#[allow(clippy::struct_excessive_bools)]
pub(crate) struct ContextOptions {
    pub antialias: bool,
    pub alpha: bool,
    pub depth: bool,
    pub stencil: bool,
    pub preserve_drawing_buffer: bool,
    pub power_preference: String,
}

impl Default for ContextOptions {
    fn default() -> Self {
        Self {
            antialias: false,
            alpha: false,
            depth: true,
            stencil: true,
            preserve_drawing_buffer: false,
            power_preference: "high-performance".to_string(),
        }
    }
}

fn create_context_with_options(canvas: &HtmlCanvasElement, opts: &ContextOptions) -> Result<GL> {
    let options = Object::new();
    let power = match opts.power_preference.as_str() {
        "low-power" => "low-power",
        "default" => "default",
        _ => "high-performance",
    };
    for (key, value) in [
        ("antialias", JsValue::from_bool(opts.antialias)),
        ("alpha", JsValue::from_bool(opts.alpha)),
        ("depth", JsValue::from_bool(opts.depth)),
        ("stencil", JsValue::from_bool(opts.stencil)),
        (
            "preserveDrawingBuffer",
            JsValue::from_bool(opts.preserve_drawing_buffer),
        ),
        ("powerPreference", JsValue::from_str(power)),
    ] {
        Reflect::set(&options, &JsValue::from_str(key), &value)
            .map_err(|err| js_err("failed to configure WebGL 2 context option", err))?;
    }
    let raw = canvas
        .get_context_with_context_options("webgl2", &options)
        .map_err(|err| js_err("getContext('webgl2') failed", err))?
        .context("WebGL 2 is not available on this canvas")?;
    raw.dyn_into::<GL>()
        .map_err(|_| anyhow!("canvas returned a non-WebGL2 context"))
}

#[cfg(feature = "extras")]
fn detect_software_gl(gl: &GL) -> bool {
    let renderer = if gl
        .get_extension("WEBGL_debug_renderer_info")
        .ok()
        .flatten()
        .is_some()
    {
        gl.get_parameter(UNMASKED_RENDERER_WEBGL)
            .ok()
            .and_then(|v| v.as_string())
    } else {
        None
    }
    .or_else(|| {
        gl.get_parameter(GL::RENDERER)
            .ok()
            .and_then(|v| v.as_string())
    });
    renderer.is_some_and(|name| {
        let lower = name.to_ascii_lowercase();
        lower.contains("swiftshader")
            || lower.contains("llvmpipe")
            || lower.contains("software")
            || lower.contains("lavapipe")
            || lower.contains("softpipe")
    })
}

#[cfg(feature = "extras")]
fn ensure_models_vbo_cap(
    gl: &GL,
    c: &mut Resident,
    needed: usize,
    state: &mut GlState,
) -> Result<()> {
    let needed = needed.max(1);
    if let Some(vbo) = &c.models_vbo {
        if needed > c.models_cap {
            let new_cap = needed.next_power_of_two().max(16);
            state.unbind_vao(gl);
            state.flush();
            for mesh in &mut c.meshes {
                mesh.drop_vaos(gl);
            }
            gl.bind_buffer(GL::ARRAY_BUFFER, Some(vbo));
            gl.buffer_data_with_i32(
                GL::ARRAY_BUFFER,
                usize_i32(new_cap * size_of::<Mat4>()),
                GL::DYNAMIC_DRAW,
            );
            c.models_cap = new_cap;
            c.models_vbo_synced_world = false;
        }
    } else {
        state.flush();
        let bytes = needed * size_of::<Mat4>();
        let buf = create_buffer_sized(gl, GL::ARRAY_BUFFER, bytes, GL::DYNAMIC_DRAW)?;
        c.models_vbo_id = state.reg_obj(buf.as_ref());
        c.models_vbo = Some(buf);
        c.models_cap = needed;
        c.models_vbo_synced_world = false;
    }
    Ok(())
}

fn ensure_poses_vbo_cap(
    gl: &GL,
    c: &mut Resident,
    needed: usize,
    state: &mut GlState,
) -> Result<()> {
    let needed = needed.max(1);
    if let Some(vbo) = &c.poses_vbo {
        if needed > c.poses_cap {
            let new_cap = needed.next_power_of_two().max(16);
            state.unbind_vao(gl);
            state.flush();
            for mesh in &mut c.meshes {
                mesh.drop_vaos(gl);
            }
            gl.bind_buffer(GL::ARRAY_BUFFER, Some(vbo));
            gl.buffer_data_with_i32(
                GL::ARRAY_BUFFER,
                usize_i32(new_cap * size_of::<Pose>()),
                GL::DYNAMIC_DRAW,
            );
            c.poses_cap = new_cap;
        }
    } else {
        state.flush();
        let bytes = needed * size_of::<Pose>();
        let buf = create_buffer_sized(gl, GL::ARRAY_BUFFER, bytes, GL::DYNAMIC_DRAW)?;
        c.poses_vbo_id = state.reg_obj(buf.as_ref());
        c.poses_vbo = Some(buf);
        c.poses_cap = needed;
    }
    Ok(())
}

fn upload_instance_stream(
    gl: &GL,
    c: &mut Resident,
    direct_raw: bool,
    state: &mut GlState,
) -> Result<()> {
    #[cfg(feature = "extras")]
    if direct_raw {
        let needed = c.plan.single_models.len().max(c.scene.instances.len());
        ensure_models_vbo_cap(gl, c, needed, state)?;
        if !c.models_vbo_synced_world && !c.plan.single_models.is_empty() && c.models_vbo_id != 0 {
            state.cmd.buffer_sub_data(
                GL::ARRAY_BUFFER,
                c.models_vbo_id,
                0,
                bytemuck::cast_slice(&c.plan.single_models),
            );
            c.models_vbo_synced_world = true;
        }
        c.instance_stream = InstanceStream::WorldModels;
        return Ok(());
    } else if c.plan.use_compact_models() {
        let needed = c.plan.unlit_models.len().max(c.scene.instances.len());
        ensure_models_vbo_cap(gl, c, needed, state)?;
        if !c.plan.unlit_models.is_empty() && c.models_vbo_id != 0 {
            state.cmd.buffer_sub_data(
                GL::ARRAY_BUFFER,
                c.models_vbo_id,
                0,
                bytemuck::cast_slice(&c.plan.unlit_models),
            );
        }
        c.models_vbo_synced_world = false;
        c.instance_stream = InstanceStream::MvpModels;
        return Ok(());
    }
    #[cfg(not(feature = "extras"))]
    let _ = direct_raw;
    if c.plan.need_poses {
        let n = c.plan.poses.len();
        let min_cap = n.max(c.scene.instances.len()).max(1);
        if c.poses_vbo.is_none() || min_cap > c.poses_cap {
            let target_cap = if min_cap <= 16_384 {
                min_cap.saturating_mul(4)
            } else {
                min_cap
            };
            ensure_poses_vbo_cap(gl, c, target_cap, state)?;
            c.poses_cursor = 0;
            c.poses_frame_orphaned = true;
        }
        if n > 0 && c.poses_vbo_id != 0 {
            if c.poses_cursor.saturating_add(n) > c.poses_cap {
                c.poses_cursor = 0;
                c.poses_frame_orphaned = false;
            }
            let base_idx = usize_u32(c.poses_cursor);
            let byte_off = usize_u32(c.poses_cursor * size_of::<Pose>());
            let data = bytemuck::cast_slice(&c.plan.poses);
            if !c.poses_frame_orphaned && c.poses_cursor == 0 {
                state.cmd.buffer_orphan_sub_data(
                    GL::ARRAY_BUFFER,
                    c.poses_vbo_id,
                    usize_u32(c.poses_cap * size_of::<Pose>()),
                    GL::STREAM_DRAW,
                    byte_off,
                    data,
                );
                c.poses_frame_orphaned = true;
            } else {
                state
                    .cmd
                    .buffer_sub_data(GL::ARRAY_BUFFER, c.poses_vbo_id, byte_off, data);
            }
            if base_idx > 0 {
                for batch in &mut c.plan.batches {
                    batch.range.start += base_idx;
                    batch.range.end += base_idx;
                }
            }
            c.poses_base = base_idx;
            c.poses_cursor += n;
        } else {
            c.poses_base = 0;
        }
    } else {
        c.poses_base = 0;
    }
    #[cfg(feature = "extras")]
    {
        c.instance_stream = InstanceStream::Poses;
    }
    Ok(())
}

#[cfg(feature = "extras")]
#[allow(clippy::too_many_arguments)]
fn run_bloom_step(
    gl: &GL,
    programs: &mut [Option<GlProgram>; ProgramKind::COUNT],
    state: &mut GlState,
    kind: ProgramKind,
    target: &BloomLevel,
    src_unit: u32,
    src_tex: &(WebGlTexture, u64),
    src_w: i32,
    src_h: i32,
) -> Result<()> {
    state.bind_texture(gl, src_unit, src_tex.1, Some(&src_tex.0));
    state.flush();
    gl.bind_framebuffer(GL::FRAMEBUFFER, Some(&target.fbo));
    gl.viewport(0, 0, target.width, target.height);
    use_program(gl, programs, state, kind)?;
    if let Some(p) = programs[kind as usize].as_ref() {
        state
            .cmd
            .uniform_2f(p.texel_id, inv_dim(src_w), inv_dim(src_h));
    }
    state.cmd.draw_arrays(GL::TRIANGLES, 0, 3);
    state.flush();
    Ok(())
}

#[cfg(feature = "extras")]
#[allow(clippy::too_many_arguments)]
fn run_bloom_chain(
    gl: &GL,
    programs: &mut [Option<GlProgram>; ProgramKind::COUNT],
    state: &mut GlState,
    empty_vao: &WebGlVertexArrayObject,
    empty_vao_tag: u64,
    size: [u32; 2],
    resolve_tex: &(WebGlTexture, u64),
    bloom: &GlBloomTargets,
) -> Result<()> {
    let levels = &bloom.levels;
    state.bind_vao(gl, empty_vao_tag, empty_vao);
    state.set_cull_mode(gl, CullMode::None, true);
    state.set_polygon_offset_params(gl, None);
    state.set_depth_func(gl, DepthFunc::LessEqual);
    state.set_depth_test(gl, false);
    state.set_blend_mode(gl, BlendMode::Opaque);

    // Unbind bloom unit before writing into level 0.
    state.bind_texture(gl, UNIT_BLOOM, 0, None);
    run_bloom_step(
        gl,
        programs,
        state,
        ProgramKind::BloomExtract,
        &levels[0],
        UNIT_SCENE,
        resolve_tex,
        gl_i32(size[0]),
        gl_i32(size[1]),
    )?;
    for idx in 1..levels.len() {
        run_bloom_step(
            gl,
            programs,
            state,
            ProgramKind::BloomDown,
            &levels[idx],
            UNIT_BLOOM,
            &levels[idx - 1].tex,
            levels[idx - 1].width,
            levels[idx - 1].height,
        )?;
    }

    if levels.len() > 1 {
        state.set_blend_mode(gl, WBOIT_ADDITIVE_BLEND);
        for idx in (0..levels.len() - 1).rev() {
            run_bloom_step(
                gl,
                programs,
                state,
                ProgramKind::BloomUp,
                &levels[idx],
                UNIT_BLOOM,
                &levels[idx + 1].tex,
                levels[idx + 1].width,
                levels[idx + 1].height,
            )?;
        }
        state.set_blend_mode(gl, BlendMode::Opaque);
    }
    gl.bind_framebuffer(GL::FRAMEBUFFER, None);
    gl.viewport(0, 0, gl_i32(size[0]), gl_i32(size[1]));
    Ok(())
}

struct RawTextureBindEnv<'a> {
    gl: &'a GL,
    render_targets: &'a [Option<GlUserRenderTarget>],
    targets: Option<&'a GlTargets>,
    refraction: Option<&'a GlRefractionTarget>,
    shadow: Option<&'a (WebGlFramebuffer, (WebGlTexture, u64))>,
    #[cfg(feature = "extras")]
    point_shadow: Option<&'a GlPointShadow>,
    ibl_prefilter: Option<&'a GlIblPrefilter>,
    retained_bitmaps: &'a [Option<web_sys::ImageBitmap>],
    white_tex: &'a (WebGlTexture, u64),
    black_tex: &'a (WebGlTexture, u64),
    white_3d_tex: &'a (WebGlTexture, u64),
}

#[allow(clippy::too_many_lines)]
fn bind_raw_texture_source(
    env: &RawTextureBindEnv<'_>,
    content: &mut Resident,
    state: &mut GlState,
    unit: u32,
    source: TextureBindingSource,
    is_shadow: bool,
) -> Result<()> {
    match source {
        TextureBindingSource::Scene2D(tex_idx) => {
            if tex_idx < content.scene.textures.len() {
                let want_linear = content.scene.texture_sampler(tex_idx).linear;
                let slot_ref = &content.surfaces.textures[tex_idx];
                if (want_linear && slot_ref.linear.is_none())
                    || (!want_linear && slot_ref.srgb.is_none() && slot_ref.linear.is_none())
                {
                    // Activate the destination unit before lazy upload so earlier units stay bound.
                    state.activate_unit(env.gl, unit);
                    let srgb = !want_linear
                        && content
                            .scene
                            .compressed_texture_for(tex_idx)
                            .is_none_or(|ct| ct.srgb);
                    content.surfaces.ensure_texture(
                        env.gl,
                        &content.scene,
                        env.retained_bitmaps,
                        tex_idx,
                        srgb,
                        state,
                    )?;
                }
                let slot_ref = &content.surfaces.textures[tex_idx];
                let (tex, tag) = if want_linear {
                    slot_ref.linear.as_ref().or(slot_ref.srgb.as_ref())
                } else {
                    slot_ref.srgb.as_ref().or(slot_ref.linear.as_ref())
                }
                .map_or((&env.white_tex.0, env.white_tex.1), |(t, tg)| (t, *tg));
                state.bind_texture(env.gl, unit, tag, Some(tex));
            } else {
                state.bind_texture(env.gl, unit, env.white_tex.1, Some(&env.white_tex.0));
            }
        }
        TextureBindingSource::Scene3D(tex_idx) => {
            let (tex, tag) = content
                .textures_3d
                .get(tex_idx)
                .map_or((&env.white_3d_tex.0, env.white_3d_tex.1), |(t, tg)| {
                    (t, *tg)
                });
            state.bind_texture_3d(env.gl, unit, tag, Some(tex));
        }
        TextureBindingSource::SceneColor => {
            let (tex, tag) = if let Some(refr) = env.refraction {
                (&refr.tex.0, refr.tex.1)
            } else if let Some(targets) = env.targets {
                (&targets.resolve_tex.0, targets.resolve_tex.1)
            } else {
                (&env.white_tex.0, env.white_tex.1)
            };
            state.bind_texture(env.gl, unit, tag, Some(tex));
        }
        TextureBindingSource::SceneDepth => {
            let (tex, tag) = if !is_shadow
                && let Some(depth) = env.targets.and_then(|t| t.resolve_depth.as_ref())
            {
                (&depth.tex.0, depth.tex.1)
            } else if !is_shadow && let Some((_, (stex, stag))) = env.shadow {
                (stex, *stag)
            } else {
                (&env.white_tex.0, env.white_tex.1)
            };
            state.bind_texture(env.gl, unit, tag, Some(tex));
        }
        TextureBindingSource::RenderTargetColor(rt_idx) => {
            let (tex, tag) = env
                .render_targets
                .get(rt_idx)
                .and_then(Option::as_ref)
                .and_then(|rt| rt.color_attachments.first())
                .map_or((&env.white_tex.0, env.white_tex.1), |(t, tg, _, _)| {
                    (t, *tg)
                });
            state.bind_texture(env.gl, unit, tag, Some(tex));
        }
        TextureBindingSource::RenderTargetAttachment { target, attachment } => {
            let (tex, tag) = env
                .render_targets
                .get(target)
                .and_then(Option::as_ref)
                .and_then(|rt| rt.color_attachments.get(attachment))
                .map_or((&env.white_tex.0, env.white_tex.1), |(t, tg, _, _)| {
                    (t, *tg)
                });
            state.bind_texture(env.gl, unit, tag, Some(tex));
        }
        TextureBindingSource::RenderTargetDepth(rt_idx) => {
            let (tex, tag) = env
                .render_targets
                .get(rt_idx)
                .and_then(Option::as_ref)
                .and_then(|rt| rt.depth_tex.as_ref())
                .or_else(|| {
                    (!is_shadow)
                        .then(|| {
                            env.targets
                                .and_then(|t| t.resolve_depth.as_ref())
                                .map(|d| &d.tex)
                        })
                        .flatten()
                })
                .map_or((&env.white_tex.0, env.white_tex.1), |(t, tg)| (t, *tg));
            state.bind_texture(env.gl, unit, tag, Some(tex));
        }
        TextureBindingSource::EngineShadowMap => {
            if !is_shadow && let Some((_, (stex, stag))) = env.shadow {
                state.bind_texture(env.gl, unit, *stag, Some(stex));
            } else {
                state.bind_texture(env.gl, unit, env.black_tex.1, Some(&env.black_tex.0));
            }
        }
        TextureBindingSource::EnginePointShadow => {
            #[cfg(feature = "extras")]
            if !is_shadow && let Some(ps) = env.point_shadow {
                state.bind_texture(env.gl, unit, ps.tex.1, Some(&ps.tex.0));
                return Ok(());
            }
            if !is_shadow && let Some((_, (stex, stag))) = env.shadow {
                state.bind_texture(env.gl, unit, *stag, Some(stex));
            } else {
                state.bind_texture(env.gl, unit, env.black_tex.1, Some(&env.black_tex.0));
            }
        }
        TextureBindingSource::EngineEnvIbl => {
            if let Some(pref) = env.ibl_prefilter {
                state.bind_texture(env.gl, unit, pref.pmrem_tex.1, Some(&pref.pmrem_tex.0));
            } else if let Some(idx) = content.scene.environment.hdr_env_texture
                && idx < content.scene.textures.len()
            {
                let slot_ref = &content.surfaces.textures[idx];
                if slot_ref.linear.is_none() && slot_ref.srgb.is_none() {
                    state.activate_unit(env.gl, unit);
                    content.surfaces.ensure_texture(
                        env.gl,
                        &content.scene,
                        &[],
                        idx,
                        false,
                        state,
                    )?;
                }
                let slot_ref = &content.surfaces.textures[idx];
                let (tex, tag) = slot_ref
                    .linear
                    .as_ref()
                    .or(slot_ref.srgb.as_ref())
                    .map_or((&env.black_tex.0, env.black_tex.1), |(t, tg)| (t, *tg));
                state.bind_texture(env.gl, unit, tag, Some(tex));
            } else {
                state.bind_texture(env.gl, unit, env.black_tex.1, Some(&env.black_tex.0));
            }
        }
    }
    Ok(())
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum BatchHandedness {
    AllFront,
    AllBack,
    Mixed,
}

#[allow(clippy::struct_excessive_bools)]
pub(crate) struct WebGl2Renderer {
    canvas: HtmlCanvasElement,
    context_options: ContextOptions,
    context_lost: bool,
    gl: GL,
    size: [u32; 2],
    max_texture_size: u32,
    max_texture_units: u32,
    max_combined_texture_units: u32,
    samples: i32,
    #[cfg(feature = "extras")]
    is_software_gl: bool,
    has_float_rt: bool,
    has_half_float_rt: bool,
    has_float_linear: bool,
    max_aniso: f32,
    has_parallel_compile: bool,
    pass_color_write_override: Option<bool>,
    pass_stencil_override: Option<StencilState>,
    pass_fp_only: bool,
    depth_prepass_invariant: bool,
    compressed_caps: GlCompressedCaps,
    state: GlState,
    programs: [Option<GlProgram>; ProgramKind::COUNT],
    spec_programs: Vec<(u16, GlProgram, bool)>,
    programs_pso_warmed: [bool; ProgramKind::COUNT],
    pso_prewarm_active: bool,
    lights_dirty: bool,
    frame_ubo: WebGlBuffer,
    frame_ubo_id: u32,
    frame_ubo_stride: usize,
    frame_ubo_cursor: usize,
    lights_ubo: WebGlBuffer,
    lights_ubo_id: u32,
    light_data_tex: (WebGlTexture, u64),
    light_staging: Vec<f32>,
    light_f32: Float32Array,
    light_pos_staging: Vec<f32>,
    last_light_data: Vec<f32>,
    tile_grid_tex: (WebGlTexture, u64),
    tile_masks: Vec<[u32; 4]>,
    tile_u32: Uint32Array,
    last_tile_key: Option<(Mat4, Vec3, usize)>,
    dummy_f32_tex: (WebGlTexture, u64),
    last_gl_frame: Option<Frame>,
    last_lights: Option<LightsUniform>,
    empty_vao: WebGlVertexArrayObject,
    empty_vao_tag: u64,
    white_tex: (WebGlTexture, u64),
    black_tex: (WebGlTexture, u64),
    white_3d_tex: (WebGlTexture, u64),
    shadow_size: u32,
    shadow: Option<(WebGlFramebuffer, (WebGlTexture, u64))>,
    shadow_fbo_id: u32,
    #[cfg(feature = "extras")]
    point_shadow: Option<GlPointShadow>,
    ibl_prefilter: Option<GlIblPrefilter>,
    retained_ibl_prefilter: Option<IblPrefilter>,
    retained_bitmaps: Vec<Option<web_sys::ImageBitmap>>,
    retained_dom_sources: Vec<Option<JsValue>>,
    explicit_view_proj: Option<(Mat4, Mat4)>,
    last_main_view: Option<[f32; 19]>,
    #[cfg(feature = "extras")]
    custom_shaders: Vec<Option<GlCustomShader>>,
    raw_shaders: Vec<Option<GlRawShader>>,
    active_raw_shaders: u32,
    render_targets: Vec<Option<GlUserRenderTarget>>,
    saved_graphs: [Option<Vec<RenderGraphCommand>>; MAX_SAVED_RENDER_GRAPHS],
    #[cfg(feature = "extras")]
    custom_post: Option<GlCustomPost>,
    #[cfg(feature = "extras")]
    splats: Option<GlSplats>,
    #[cfg(feature = "extras")]
    wboit: Option<GlWboitTargets>,
    #[cfg(feature = "extras")]
    rtt: Option<GlRttCache>,
    csm_vp: [[[f32; 4]; 4]; 3],
    csm_splits: [f32; 3],
    targets: Option<GlTargets>,
    refraction: Option<GlRefractionTarget>,
    refraction_alt: Option<GlRefractionTarget>,
    #[cfg(feature = "extras")]
    bloom: Option<GlBloomTargets>,
    particle_quad: Option<GlParticleQuad>,
    #[cfg(feature = "extras")]
    particle_batches: Vec<Option<GlParticleBatch>>,
    line_batches: Vec<Option<GlLineBatch>>,
    sprite_batches: Vec<Option<GlSpriteBatch>>,
    point_batches: Vec<Option<GlPointBatch>>,
    invalidate_attachments: Array,
    #[cfg(feature = "extras")]
    proj_staging: Vec<Mat4>,
    content: Resident,
}

#[allow(clippy::struct_excessive_bools)]
struct GlProbedCaps {
    has_float_rt: bool,
    has_half_float_rt: bool,
    has_float_linear: bool,
    max_aniso: f32,
    has_parallel_compile: bool,
    compressed_caps: GlCompressedCaps,
}

#[inline(never)]
fn probe_gl_caps(gl: &GL) -> GlProbedCaps {
    let has_ext = |name: &str| gl.get_extension(name).ok().flatten().is_some();
    let has_float_rt = has_ext("EXT_color_buffer_float");
    let has_half_float_rt = has_ext("EXT_color_buffer_half_float");
    let has_float_linear = has_ext("OES_texture_float_linear");
    let has_aniso = has_ext("EXT_texture_filter_anisotropic")
        || has_ext("WEBKIT_EXT_texture_filter_anisotropic");
    let max_aniso = if has_aniso {
        gl.get_parameter(MAX_TEXTURE_MAX_ANISOTROPY_EXT)
            .ok()
            .and_then(|v| v.as_f64())
            .map_or(1.0_f32, |v| {
                #[allow(clippy::cast_possible_truncation)]
                let a = v.clamp(1.0, 16.0) as f32;
                a
            })
    } else {
        1.0
    };
    let has_parallel_compile = has_ext("KHR_parallel_shader_compile");
    let compressed_caps = GlCompressedCaps::probe(gl);
    GlProbedCaps {
        has_float_rt,
        has_half_float_rt,
        has_float_linear,
        max_aniso,
        has_parallel_compile,
        compressed_caps,
    }
}

#[inline(never)]
fn init_default_gl_state(gl: &GL, state: &mut GlState) {
    // CW front face pairs with the Y-flipped clip transform in Pass 1.
    state.cmd.front_face(GL::CW);
    state.cmd.cull_face(GL::BACK);
    state.cmd.depth_func(GL::LEQUAL);
    state.cmd.blend_func_separate(
        GL::SRC_ALPHA,
        GL::ONE_MINUS_SRC_ALPHA,
        GL::ONE,
        GL::ONE_MINUS_SRC_ALPHA,
    );
    state.cmd.clear_color(0.0, 0.0, 0.0, 0.0);
    state.cmd.clear_depth(1.0);
    state.flush();
    gl.pixel_storei(GL::UNPACK_ALIGNMENT, 4);
}

#[inline(never)]
fn gl_param_u32(gl: &GL, pname: u32, default: u32, lo: u32, hi: u32) -> u32 {
    gl.get_parameter(pname)
        .ok()
        .and_then(|v| v.as_f64())
        .map_or(default, |v| {
            #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
            let n = v.clamp(f64::from(lo), f64::from(hi)) as u32;
            n.clamp(lo, hi)
        })
}

#[inline(never)]
#[allow(clippy::type_complexity)]
fn init_frame_and_lights_ubos(
    gl: &GL,
    state: &mut GlState,
    scene: &Scene,
    frame_ubo_stride: usize,
    want_hdr: bool,
    csm_vp: [[[f32; 4]; 4]; 3],
    csm_splits: [f32; 3],
) -> Result<(WebGlBuffer, u32, WebGlBuffer, u32, LightsUniform)> {
    let frame_ubo = create_buffer_sized(
        gl,
        GL::UNIFORM_BUFFER,
        frame_ubo_stride * FRAME_UBO_SLOTS,
        GL::STREAM_DRAW,
    )?;
    let frame_ubo_id = state.reg_obj(frame_ubo.as_ref());
    gl.bind_buffer_range_with_i32_and_i32(
        GL::UNIFORM_BUFFER,
        UBO_FRAME,
        Some(&frame_ubo),
        0,
        usize_i32(size_of::<Frame>()),
    );
    let initial_lights = LightsUniform::from_scene(
        scene,
        LightsPackOpts {
            hdr_rt: want_hdr,
            ibl_prefilter: None,
            csm_vp,
            csm_splits,
            point_shadow_dim: POINT_SHADOW_DIM,
        },
    );
    let lights_ubo = create_buffer_data(
        gl,
        GL::UNIFORM_BUFFER,
        bytemuck::bytes_of(&initial_lights),
        GL::DYNAMIC_DRAW,
    )?;
    let lights_ubo_id = state.reg_obj(lights_ubo.as_ref());
    state
        .cmd
        .bind_buffer_base(GL::UNIFORM_BUFFER, UBO_LIGHTS, lights_ubo_id);
    Ok((
        frame_ubo,
        frame_ubo_id,
        lights_ubo,
        lights_ubo_id,
        initial_lights,
    ))
}

struct GlBaseTextures {
    empty_vao: WebGlVertexArrayObject,
    empty_vao_tag: u64,
    white_tex: (WebGlTexture, u64),
    black_tex: (WebGlTexture, u64),
    white_3d_tex: (WebGlTexture, u64),
    light_data_tex: (WebGlTexture, u64),
    tile_grid_tex: (WebGlTexture, u64),
    dummy_f32_tex: (WebGlTexture, u64),
}

#[inline(never)]
fn create_base_textures(
    gl: &GL,
    has_float_linear: bool,
    state: &mut GlState,
) -> Result<GlBaseTextures> {
    let empty_vao = gl
        .create_vertex_array()
        .context("failed to allocate finish VAO")?;
    let empty_vao_tag = state.alloc_tag();
    let white = upload_texture_2d(
        gl,
        &Texture {
            width: 1,
            height: 1,
            rgba: vec![255; 4],
        },
        false,
        TextureSampler::default(),
        1.0,
        state,
    )?;
    let white_tag = state.alloc_tag();
    let black = upload_texture_2d(
        gl,
        &Texture {
            width: 1,
            height: 1,
            rgba: vec![0; 4],
        },
        false,
        TextureSampler::default(),
        1.0,
        state,
    )?;
    let black_tag = state.alloc_tag();
    let white_3d_tex = upload_texture_3d(
        gl,
        &Texture3D::new(1, 1, 1, Texture3DFormat::Rgba8Unorm, vec![255; 4]),
        has_float_linear,
        state,
    )?;
    let light_data_tex = create_rgba32f_texture(gl, LIGHT_TEX_W, LIGHT_TEX_H, state)?;
    let tile_grid_tex = create_tile_grid_texture(gl, state)?;
    let dummy_f32_tex = create_rgba32f_texture(gl, 1, 1, state)?;
    Ok(GlBaseTextures {
        empty_vao,
        empty_vao_tag,
        white_tex: (white, white_tag),
        black_tex: (black, black_tag),
        white_3d_tex,
        light_data_tex,
        tile_grid_tex,
        dummy_f32_tex,
    })
}

#[inline(never)]
fn rebuild_deferred_morphs(
    gl: &GL,
    replacement: &mut Resident,
    skins: &mut GlSkins,
    clone_geom_source: &[Option<usize>],
    max_texture_size: u32,
    state: &mut GlState,
) -> Result<()> {
    let mut morph_cache: Vec<SharedMorphCacheEntry> = Vec::new();
    for geom_idx in 0..replacement.scene.geometries.len() {
        let clone_src = clone_geom_source.get(geom_idx).copied().flatten();
        let map = skins.new_to_old(geom_idx);
        if (replacement.morphs[geom_idx].is_none() || map.is_some())
            && let Some(mdata) = replacement.scene.morph_targets_for(geom_idx)
        {
            let next_morph = if let Some(src_g) = clone_src
                && let Some(src_morph) = replacement.morphs.get(src_g).and_then(Option::as_ref)
                && skins.new_to_old(src_g) == map
            {
                GlMorphTarget::from_shared(
                    std::rc::Rc::clone(&src_morph.tex),
                    usize::try_from(src_morph.vert_count).unwrap_or(0),
                    mdata,
                    src_morph.max_delta_radius,
                )
            } else {
                build_cached_morph_target(
                    gl,
                    &replacement.scene,
                    Some(skins),
                    geom_idx,
                    max_texture_size,
                    &mut morph_cache,
                    state,
                )?
            };
            if let Some(old) = replacement.morphs[geom_idx].replace(next_morph) {
                if std::rc::Rc::strong_count(&old.tex) == 1 {
                    state.unbind_texture_tag(gl, old.tex.1);
                }
                old.destroy(gl);
            }
        }
        if replacement.morphs[geom_idx].is_some() {
            #[cfg(feature = "extras")]
            if let Some(proj) = skins.projected_geoms.get_mut(geom_idx) {
                *proj = false;
            }
            let base = if let Some(stream) = skins.streams.get(geom_idx).and_then(Option::as_ref) {
                animated_bounds(&stream.extents, skins.palette_matrices(stream.source))
            } else {
                replacement.scene.geometries[geom_idx].bounds()
            };
            let inflated = inflate_bound_for_morph(base, replacement.morphs[geom_idx].as_ref());
            replacement.plan.update_bound(geom_idx, inflated);
        }
    }
    Ok(())
}

impl WebGl2Renderer {
    #[allow(dead_code)]
    pub fn new(canvas: &HtmlCanvasElement, scene: Scene) -> Result<Self> {
        Self::new_with_options(canvas, scene, ContextOptions::default())
    }

    #[inline(never)]
    #[allow(clippy::too_many_lines)]
    pub fn new_with_options(
        canvas: &HtmlCanvasElement,
        scene: Scene,
        context_options: ContextOptions,
    ) -> Result<Self> {
        let gl = create_context_with_options(canvas, &context_options)?;
        #[cfg(feature = "extras")]
        let is_software_gl = detect_software_gl(&gl);
        let caps = probe_gl_caps(&gl);
        let has_float_rt = caps.has_float_rt;
        let has_half_float_rt = caps.has_half_float_rt;
        let has_float_linear = caps.has_float_linear;
        let max_aniso = caps.max_aniso;
        let can_half_mip = has_float_rt || has_half_float_rt;
        let has_parallel_compile = caps.has_parallel_compile;
        let compressed_caps = caps.compressed_caps;
        let max_texture_size = gl_param_u32(&gl, GL::MAX_TEXTURE_SIZE, 4096, 1, 16_384);
        let max_texture_units = gl_param_u32(
            &gl,
            GL::MAX_TEXTURE_IMAGE_UNITS,
            16,
            16,
            usize_u32(TEX_UNITS),
        );
        let max_combined_texture_units = gl_param_u32(
            &gl,
            GL::MAX_COMBINED_TEXTURE_IMAGE_UNITS,
            usize_u32(TEX_UNITS),
            max_texture_units,
            usize_u32(TEX_UNITS),
        );
        #[allow(clippy::cast_possible_wrap)]
        let samples = gl_param_u32(&gl, GL::MAX_SAMPLES, 4, 1, 4) as i32;
        let size = [canvas.width().max(1), canvas.height().max(1)];
        check_size(max_texture_size, size)?;

        let mut state = GlState::new(&gl);
        init_default_gl_state(&gl, &mut state);

        let ubo_align =
            gl_param_u32(&gl, GL::UNIFORM_BUFFER_OFFSET_ALIGNMENT, 256, 16, 4096) as usize;
        let frame_ubo_stride = size_of::<Frame>().div_ceil(ubo_align) * ubo_align;
        let csm_vp = [Mat4::IDENTITY.to_cols_array_2d(); 3];
        let csm_splits = [0.0; 3];
        #[cfg(feature = "extras")]
        let need_pro = scene.environment.needs_finish_pro();
        #[cfg(not(feature = "extras"))]
        let need_pro = false;
        let want_hdr = (has_float_rt || has_half_float_rt) && need_pro;
        let (frame_ubo, frame_ubo_id, lights_ubo, lights_ubo_id, initial_lights) =
            init_frame_and_lights_ubos(
                &gl,
                &mut state,
                &scene,
                frame_ubo_stride,
                want_hdr,
                csm_vp,
                csm_splits,
            )?;

        let base = create_base_textures(&gl, has_float_linear, &mut state)?;
        let empty_vao = base.empty_vao;
        let empty_vao_tag = base.empty_vao_tag;
        let (white, white_tag) = base.white_tex;
        let (black, black_tag) = base.black_tex;
        let white_3d_tex = base.white_3d_tex;
        let light_data_tex = base.light_data_tex;
        let tile_grid_tex = base.tile_grid_tex;
        let dummy_f32_tex = base.dummy_f32_tex;

        let light_floats = MAX_SCENE_LIGHTS * 6 * 4;
        let mut light_staging = vec![0.0_f32; light_floats];
        let light_f32 = Float32Array::new_with_length(usize_u32(light_floats));
        if !scene.environment.lights.is_empty() {
            pack_lights_into_staging(&scene.environment.lights, &mut light_staging);
            light_f32.copy_from(&light_staging);
            state.bind_texture(
                &gl,
                UNIT_LIGHT_TEX,
                light_data_tex.1,
                Some(&light_data_tex.0),
            );
            state.activate_unit(&gl, UNIT_LIGHT_TEX);
            gl.tex_sub_image_2d_with_i32_and_i32_and_u32_and_type_and_opt_array_buffer_view(
                GL::TEXTURE_2D,
                0,
                0,
                0,
                LIGHT_TEX_W,
                LIGHT_TEX_H,
                GL::RGBA,
                GL::FLOAT,
                Some(light_f32.as_ref()),
            )
            .map_err(|err| js_err("initial light texture upload failed", err))?;
        }
        let last_light_data = light_staging.clone();

        let tile_masks = vec![[0_u32; 4]; GL_TILE_GRID_X * GL_TILE_GRID_Y];
        let tile_u32 = Uint32Array::new_with_length(usize_u32(GL_TILE_GRID_X * GL_TILE_GRID_Y * 4));

        let shadow_size = scene.environment.shadow_map_size;
        let effective_float_rt = has_float_rt;

        let invalidate_attachments = Array::of2(
            &JsValue::from(GL::COLOR_ATTACHMENT0),
            &JsValue::from(GL::DEPTH_ATTACHMENT),
        );

        state.cmd.viewport(0, 0, gl_i32(size[0]), gl_i32(size[1]));
        state.flush();
        let content = Resident::new(
            &gl,
            scene,
            &[],
            max_texture_size,
            has_float_linear,
            can_half_mip,
            max_aniso,
            compressed_caps,
            &mut state,
        )?;
        state.invalidate_scene_bindings();

        Ok(Self {
            canvas: canvas.clone(),
            context_options,
            context_lost: false,
            gl,
            size,
            max_texture_size,
            max_texture_units,
            max_combined_texture_units,
            samples,
            #[cfg(feature = "extras")]
            is_software_gl,
            has_float_rt: effective_float_rt,
            has_half_float_rt,
            has_float_linear,
            max_aniso,
            has_parallel_compile,
            pass_color_write_override: None,
            pass_stencil_override: None,
            pass_fp_only: false,
            depth_prepass_invariant: false,
            compressed_caps,
            state,
            programs: std::array::from_fn(|_| None),
            spec_programs: Vec::new(),
            programs_pso_warmed: [false; ProgramKind::COUNT],
            pso_prewarm_active: false,
            lights_dirty: false,
            frame_ubo,
            frame_ubo_id,
            frame_ubo_stride,
            frame_ubo_cursor: 0,
            lights_ubo,
            lights_ubo_id,
            light_data_tex,
            light_staging,
            light_f32,
            light_pos_staging: Vec::new(),
            last_light_data,
            tile_grid_tex,
            tile_masks,
            tile_u32,
            last_tile_key: None,
            dummy_f32_tex,
            last_gl_frame: None,
            last_lights: Some(initial_lights),
            empty_vao,
            empty_vao_tag,
            white_tex: (white, white_tag),
            black_tex: (black, black_tag),
            white_3d_tex,
            shadow_size,
            shadow: None,
            shadow_fbo_id: 0,
            #[cfg(feature = "extras")]
            point_shadow: None,
            ibl_prefilter: None,
            retained_ibl_prefilter: None,
            retained_bitmaps: Vec::new(),
            retained_dom_sources: Vec::new(),
            explicit_view_proj: None,
            last_main_view: None,
            #[cfg(feature = "extras")]
            custom_shaders: Vec::new(),
            raw_shaders: Vec::new(),
            active_raw_shaders: 0,
            render_targets: Vec::new(),
            saved_graphs: std::array::from_fn(|_| None),
            #[cfg(feature = "extras")]
            custom_post: None,
            #[cfg(feature = "extras")]
            splats: None,
            #[cfg(feature = "extras")]
            wboit: None,
            #[cfg(feature = "extras")]
            rtt: None,
            csm_vp,
            csm_splits,
            targets: None,
            refraction: None,
            refraction_alt: None,
            #[cfg(feature = "extras")]
            bloom: None,
            particle_quad: None,
            #[cfg(feature = "extras")]
            particle_batches: Vec::new(),
            line_batches: Vec::new(),
            sprite_batches: Vec::new(),
            point_batches: Vec::new(),
            invalidate_attachments,
            #[cfg(feature = "extras")]
            proj_staging: vec![Mat4::IDENTITY; Rig::GPU_MAX_JOINTS],
            content,
        })
    }

    #[cfg(feature = "extras")]
    pub fn animation(&mut self, anim: Armillary) {
        self.content.animation = Some(anim);
    }

    #[must_use]
    pub fn scene(&self) -> &Scene {
        &self.content.scene
    }

    /// Flush lazy `single_models` transforms back to `Scene::instances` and return `&Scene`.
    pub fn synced_scene(&mut self) -> &Scene {
        self.content
            .plan
            .sync_single_models_to_scene(&mut self.content.scene);
        &self.content.scene
    }

    #[must_use]
    pub fn draws(&self) -> usize {
        #[cfg(feature = "extras")]
        let splat_draw = usize::from(self.splats.as_ref().is_some_and(|s| s.visible_count > 0));
        #[cfg(not(feature = "extras"))]
        let splat_draw = 0;
        self.content.plan.batches.len() + self.content.plan.mega_draws_len() + splat_draw
    }

    #[must_use]
    pub fn triangles(&self) -> usize {
        self.content.plan.triangles
    }

    #[must_use]
    pub fn palette_bytes(&self) -> usize {
        self.content.skins.bytes
    }

    #[cfg_attr(not(feature = "extras"), allow(clippy::unused_self))]
    fn has_custom_post(&self) -> bool {
        #[cfg(feature = "extras")]
        {
            self.custom_post.is_some()
        }
        #[cfg(not(feature = "extras"))]
        {
            false
        }
    }

    #[allow(clippy::unused_self)]
    fn needs_finish_pro(&self) -> bool {
        #[cfg(feature = "extras")]
        {
            self.content.scene.environment.needs_finish_pro()
                || self.ibl_prefilter.is_some()
                || self.has_custom_post()
        }
        #[cfg(not(feature = "extras"))]
        {
            false
        }
    }

    fn needs_depth_resolve(&self) -> bool {
        #[cfg(feature = "extras")]
        if self.content.scene.environment.needs_depth_resolve() || self.has_custom_post() {
            return true;
        }
        self.any_raw_shader_uses(TextureBindingSource::SceneDepth)
    }

    fn any_raw_shader_uses(&self, target: TextureBindingSource) -> bool {
        if self.active_raw_shaders == 0 {
            return false;
        }
        self.raw_shaders
            .iter()
            .flatten()
            .any(|raw| raw.desc.textures.values().any(|&src| src == target))
    }

    #[cfg(feature = "extras")]
    fn active_point_shadow_light(&self) -> Option<(usize, SceneLight)> {
        let env = &self.content.scene.environment;
        let idx = usize::try_from(env.point_shadow_index?).ok()?;
        let light = *env.lights.get(idx)?;
        (light.kind == LightKind::Point).then_some((idx, light))
    }

    fn targets_hdr(&self) -> bool {
        let can_half = self.has_float_rt || self.has_half_float_rt;
        self.targets
            .as_ref()
            .map_or(can_half && self.needs_finish_pro(), |t| t.hdr)
    }

    fn ensure_targets(&mut self) -> Result<&mut GlTargets> {
        if self.targets.is_none() {
            let need_pro = self.needs_finish_pro();
            let want_hdr = (self.has_float_rt || self.has_half_float_rt) && need_pro;
            let mut built = GlTargets::new(
                &self.gl,
                self.size,
                self.samples,
                want_hdr,
                need_pro,
                &mut self.state,
            )?;
            if want_hdr && !built.hdr {
                self.has_float_rt = false;
            }
            if self.needs_depth_resolve() {
                built.ensure_depth(&self.gl, self.size, &mut self.state)?;
            }
            self.targets = Some(built);
            self.upload_lights_ubo();
        }
        Ok(self.targets.as_mut().expect("targets initialized"))
    }

    #[inline(never)]
    fn sync_lights_if_dirty(&mut self) -> Result<()> {
        if !self.lights_dirty {
            return Ok(());
        }
        self.content.surfaces.ensure_env_texture(
            &self.gl,
            &self.content.scene,
            &self.retained_bitmaps,
            &mut self.state,
        )?;
        self.update_light_data_texture()?;
        self.upload_lights_ubo();
        self.lights_dirty = false;
        Ok(())
    }

    fn upload_lights_ubo(&mut self) {
        #[cfg(feature = "extras")]
        let point_dim = self
            .point_shadow
            .as_ref()
            .map_or(POINT_SHADOW_DIM, |ps| ps.dim);
        #[cfg(not(feature = "extras"))]
        let point_dim = POINT_SHADOW_DIM;
        let uniform = LightsUniform::from_scene(
            &self.content.scene,
            LightsPackOpts {
                hdr_rt: self.targets_hdr(),
                ibl_prefilter: self.ibl_prefilter.as_ref(),
                csm_vp: self.csm_vp,
                csm_splits: self.csm_splits,
                point_shadow_dim: point_dim,
            },
        );
        if self.last_lights != Some(uniform) {
            self.state.cmd.buffer_sub_data(
                GL::UNIFORM_BUFFER,
                self.lights_ubo_id,
                0,
                bytemuck::bytes_of(&uniform),
            );
            self.last_lights = Some(uniform);
        }
    }

    fn update_light_data_texture(&mut self) -> Result<()> {
        pack_lights_into_staging(
            &self.content.scene.environment.lights,
            &mut self.light_staging,
        );
        if bytemuck::cast_slice::<f32, u32>(&self.light_staging)
            == bytemuck::cast_slice::<f32, u32>(&self.last_light_data)
        {
            return Ok(());
        }
        self.light_f32.copy_from(&self.light_staging);
        self.state.bind_texture(
            &self.gl,
            UNIT_LIGHT_TEX,
            self.light_data_tex.1,
            Some(&self.light_data_tex.0),
        );
        self.state.activate_unit(&self.gl, UNIT_LIGHT_TEX);
        self.gl
            .tex_sub_image_2d_with_i32_and_i32_and_u32_and_type_and_opt_array_buffer_view(
                GL::TEXTURE_2D,
                0,
                0,
                0,
                LIGHT_TEX_W,
                LIGHT_TEX_H,
                GL::RGBA,
                GL::FLOAT,
                Some(self.light_f32.as_ref()),
            )
            .map_err(|err| js_err("light data texture upload failed", err))?;
        self.last_light_data.copy_from_slice(&self.light_staging);
        self.last_tile_key = None;
        Ok(())
    }

    fn update_tile_grid_texture(&mut self, wgpu_vp: Mat4, eye: Vec3) -> Result<()> {
        let lights = &self.content.scene.environment.lights;
        if lights.len() <= 8 {
            return Ok(());
        }
        let key = (wgpu_vp, eye, lights.len());
        if self.last_tile_key == Some(key) {
            return Ok(());
        }
        let (view, proj, _) = decompose_camera_vp(wgpu_vp, eye);
        build_tile_light_grid_into(
            lights,
            view,
            proj,
            GL_TILE_GRID_X,
            GL_TILE_GRID_Y,
            &mut self.tile_masks,
        );
        let flat: &[u32] = bytemuck::cast_slice(&self.tile_masks);
        self.tile_u32.copy_from(flat);
        self.state.bind_texture(
            &self.gl,
            UNIT_TILE_GRID,
            self.tile_grid_tex.1,
            Some(&self.tile_grid_tex.0),
        );
        self.state.activate_unit(&self.gl, UNIT_TILE_GRID);
        self.gl
            .tex_sub_image_2d_with_i32_and_i32_and_u32_and_type_and_opt_array_buffer_view(
                GL::TEXTURE_2D,
                0,
                0,
                0,
                usize_i32(GL_TILE_GRID_X),
                usize_i32(GL_TILE_GRID_Y),
                GL::RGBA_INTEGER,
                GL::UNSIGNED_INT,
                Some(self.tile_u32.as_ref()),
            )
            .map_err(|err| js_err("tile light grid upload failed", err))?;
        self.last_tile_key = Some(key);
        Ok(())
    }

    #[inline(never)]
    fn upload_ibl_prefilter_ref(&mut self, prefilter: &IblPrefilter) -> Result<()> {
        crate::scene::check(
            prefilter.mip_count >= 1
                && prefilter.pmrem_atlas.width > 0
                && prefilter.pmrem_atlas.height > 0,
            "invalid IblPrefilter dimensions",
        )?;
        let tex = upload_texture_2d(
            &self.gl,
            &prefilter.pmrem_atlas,
            false,
            prefilter.pmrem_sampler,
            1.0,
            &mut self.state,
        )?;
        let tag = self.state.alloc_tag();
        self.state.bind_texture(&self.gl, UNIT_ENV, 0, None);
        if let Some(old) = self.ibl_prefilter.take() {
            old.destroy(&self.gl);
        }
        self.ibl_prefilter = Some(GlIblPrefilter {
            pmrem_tex: (tex, tag),
            sh9: prefilter.sh9,
            mip_count: prefilter.mip_count,
            source_env_tex: self.content.scene.environment.hdr_env_texture,
        });
        Ok(())
    }

    /// Mount a prefiltered split-sum GGX PMREM atlas + L2 spherical harmonics (`SH9`) IBL probe.
    #[allow(dead_code, clippy::needless_pass_by_value)]
    pub fn set_ibl_prefilter(&mut self, prefilter: IblPrefilter) -> Result<()> {
        self.upload_ibl_prefilter_ref(&prefilter)?;
        self.retained_ibl_prefilter = Some(prefilter);
        self.sync_environment_gpu()?;
        self.content.previous = None;
        Ok(())
    }

    /// Clear any mounted split-sum PMREM + SH9 IBL prefilter and revert to the scene environment.
    #[allow(dead_code)]
    pub fn clear_ibl_prefilter(&mut self) {
        self.retained_ibl_prefilter = None;
        if let Some(old) = self.ibl_prefilter.take() {
            self.state.unbind_texture_tag(&self.gl, old.pmrem_tex.1);
            old.destroy(&self.gl);
            let _ = self.sync_environment_gpu();
            self.content.previous = None;
        }
    }

    /// Compile and cache a KSL custom material shader in `slot` (`0..1024`).
    #[cfg(feature = "extras")]
    #[allow(dead_code)]
    pub fn set_custom_shader(&mut self, slot: usize, compiled: CompiledKslMaterial) -> Result<()> {
        crate::scene::check(
            slot < MAX_CUSTOM_SHADERS as usize,
            "custom shader slot out of range",
        )?;
        if self.custom_shaders.len() <= slot {
            self.custom_shaders.resize_with(slot + 1, || None);
        }
        if self.custom_shaders[slot]
            .as_ref()
            .is_some_and(|existing| existing.hash == compiled.hash)
        {
            return Ok(());
        }
        let built = GlCustomShader::new(&self.gl, compiled, &mut self.state)?;
        if let Some(old) = self.custom_shaders[slot].replace(built) {
            old.destroy(&self.gl);
        }
        self.content.previous = None;
        Ok(())
    }

    /// Remove and destroy any cached KSL custom material shader in `slot` (`0..1024`).
    #[cfg(feature = "extras")]
    #[allow(dead_code)]
    pub fn clear_custom_shader(&mut self, slot: usize) {
        if let Some(entry) = self.custom_shaders.get_mut(slot)
            && let Some(old) = entry.take()
        {
            self.state.program = None;
            old.destroy(&self.gl);
            self.content.previous = None;
        }
    }

    /// Register or replace an unrestricted GLSL 300 es raw shader program in `slot` (`0..1024`).
    /// When `KHR_parallel_shader_compile` is supported, compilation and linking start asynchronously.
    #[allow(dead_code)]
    #[inline(never)]
    pub fn set_raw_shader(&mut self, slot: usize, desc: RawShaderDesc) -> Result<()> {
        crate::scene::check(slot < MAX_RAW_SHADERS, "raw shader slot out of range")?;
        desc.validate()?;
        if self.raw_shaders.len() <= slot {
            self.raw_shaders.resize_with(slot + 1, || None);
        }
        let new_hash = desc.source_hash();
        let (want_shadow_samp, want_ibl_samp) = desc.engine_sampler_budget(self.max_texture_units);
        if let Some(existing) = self.raw_shaders[slot].as_mut()
            && existing.hash == new_hash
            && existing.allow_shadow_sampler == want_shadow_samp
            && existing.allow_ibl_sampler == want_ibl_samp
        {
            existing.desc.name = desc.name;
            existing.desc.uniforms = desc.uniforms;
            existing.desc.textures = desc.textures;
            for prog in existing.variants.iter_mut().flatten() {
                prog.dirty_uniforms = u64::MAX;
                if matches!(prog.state, GlRawProgramState::Ready) {
                    for name in existing
                        .desc
                        .uniforms
                        .keys()
                        .chain(existing.desc.textures.keys())
                    {
                        prog.ensure_uniform_loc(&self.gl, name, &self.state);
                    }
                    prog.refresh_tex_slots(&self.gl, &existing.desc, &self.state);
                }
            }
            self.content.previous = None;
            return Ok(());
        }
        let built = GlRawShader::new(
            &self.gl,
            desc,
            self.max_texture_units,
            self.has_parallel_compile,
            &mut self.state,
        )?;
        if let Some(old) = self.raw_shaders[slot].replace(built) {
            if old.has_active_program(self.state.program) {
                self.state.program = None;
            }
            old.destroy(&self.gl);
        } else {
            self.active_raw_shaders = self.active_raw_shaders.saturating_add(1);
        }
        self.content.previous = None;
        Ok(())
    }

    /// Update one or more uniform values on an already-registered raw shader in `slot`.
    #[allow(dead_code)]
    #[inline(never)]
    pub fn set_raw_shader_uniforms(
        &mut self,
        slot: usize,
        uniforms: SmallMap<String, UniformValue>,
    ) -> Result<()> {
        crate::scene::check(slot < MAX_RAW_SHADERS, "raw shader slot out of range")?;
        for (name, val) in &uniforms {
            crate::scene::check(
                !name.is_empty() && name.len() <= 64,
                "invalid raw shader uniform name",
            )?;
            val.validate()?;
        }
        let raw = self
            .raw_shaders
            .get_mut(slot)
            .and_then(Option::as_mut)
            .context("raw shader slot is empty")?;
        for (name, val) in uniforms {
            let existed = raw
                .desc
                .uniforms
                .iter()
                .position(|(k, _)| k.as_str() == name.as_str());
            let bit = existed.filter(|&i| i < 64).map_or(u64::MAX, |i| 1u64 << i);
            for prog in raw.variants.iter_mut().flatten() {
                if existed.is_none() && matches!(prog.state, GlRawProgramState::Ready) {
                    prog.ensure_uniform_loc(&self.gl, &name, &self.state);
                }
                prog.dirty_uniforms |= bit;
            }
            raw.desc.uniforms.insert(name, val);
        }
        self.content.previous = None;
        Ok(())
    }

    /// Update a single uniform value on an already-registered raw shader with zero JSON allocation.
    #[allow(dead_code)]
    pub fn set_raw_shader_uniform(
        &mut self,
        slot: usize,
        name: &str,
        val: UniformValue,
    ) -> Result<()> {
        let mut one = SmallMap::new();
        one.insert(name.to_owned(), val);
        self.set_raw_shader_uniforms(slot, one)
    }

    /// Mark whether the underlying WebGL 2 context is currently lost (triggered by
    /// `webglcontextlost` / `webglcontextrestored`).
    #[allow(dead_code)]
    pub fn set_context_lost(&mut self, lost: bool) {
        self.context_lost = lost;
    }

    /// Poll JS-side `webglcontextlost`/`webglcontextrestored` events without pulling
    /// `wasm_bindgen::closure::Closure` into the WASM binary. Returns `true` once when a
    /// restored event needs [`Self::restore_gpu_resources`].
    #[allow(dead_code)]
    pub fn poll_context_restored(&mut self) -> bool {
        match self.state.cmd.ctx_state(1) {
            1 => {
                self.context_lost = true;
                false
            }
            2 => {
                self.context_lost = false;
                true
            }
            _ => {
                self.context_lost = self.gl.is_context_lost();
                false
            }
        }
    }

    /// Clear any pending JS-side context loss/restored flag before an explicit restore.
    #[allow(dead_code)]
    pub fn clear_context_event_state(&mut self) {
        self.context_lost = false;
        let _ = self.state.cmd.ctx_state(2);
    }

    /// Returns `true` when the WebGL 2 context is lost.
    #[must_use]
    #[allow(dead_code)]
    pub fn is_context_lost(&self) -> bool {
        self.context_lost || self.state.cmd.ctx_state(0) == 1 || self.gl.is_context_lost()
    }

    /// Rebuild every WebGL 2 GPU resource (programs, buffers, textures, compressed textures, 3D
    /// textures, morphs, skins, sidecar outfits, raw shaders, user render targets, PMREM IBL, and
    /// shadows) from retained CPU descriptors after a `webglcontextrestored` event.
    #[allow(dead_code, clippy::too_many_lines)]
    pub fn restore_gpu_resources(&mut self) -> Result<()> {
        if self.gl.is_context_lost() {
            if let Ok(reacquired) = create_context_with_options(&self.canvas, &self.context_options)
                && !reacquired.is_context_lost()
            {
                self.gl = reacquired;
            } else {
                self.context_lost = true;
                return Err(anyhow!("WebGL 2 context is still lost"));
            }
        }
        self.context_lost = false;
        let gl = &self.gl;
        let caps = probe_gl_caps(gl);
        self.has_float_rt = caps.has_float_rt;
        self.has_half_float_rt = caps.has_half_float_rt;
        self.has_float_linear = caps.has_float_linear;
        self.max_aniso = caps.max_aniso;
        self.has_parallel_compile = caps.has_parallel_compile;
        self.compressed_caps = caps.compressed_caps;

        let mut state = GlState::new(gl);
        init_default_gl_state(gl, &mut state);

        // Phase 1: perform all fallible GL allocations into locals without wiping retained CPU
        // scene/shader/RT/overlay state if any call fails mid-restore.
        #[cfg(feature = "extras")]
        let need_pro = self.content.scene.environment.needs_finish_pro();
        #[cfg(not(feature = "extras"))]
        let need_pro = false;
        let want_hdr = (self.has_float_rt || self.has_half_float_rt) && need_pro;
        let (frame_ubo, frame_ubo_id, lights_ubo, lights_ubo_id, initial_lights) =
            init_frame_and_lights_ubos(
                gl,
                &mut state,
                &self.content.scene,
                self.frame_ubo_stride,
                want_hdr,
                self.csm_vp,
                self.csm_splits,
            )?;
        let base = create_base_textures(gl, self.has_float_linear, &mut state)?;

        let mut rebuilt_rts = Vec::with_capacity(self.render_targets.len());
        for rt_opt in &self.render_targets {
            if let Some(rt) = rt_opt.as_ref() {
                let mut desc = rt.desc.clone();
                if desc.auto_resize && (desc.width != self.size[0] || desc.height != self.size[1]) {
                    desc.width = self.size[0];
                    desc.height = self.size[1];
                }
                let rebuilt = GlUserRenderTarget::new(
                    gl,
                    &desc,
                    self.has_float_rt,
                    self.has_half_float_rt,
                    self.samples,
                    &mut state,
                )?;
                rebuilt_rts.push(Some(rebuilt));
            } else {
                rebuilt_rts.push(None);
            }
        }

        let mut rebuilt_raws = Vec::with_capacity(self.raw_shaders.len());
        let mut new_active_raw = 0u32;
        for raw_opt in &self.raw_shaders {
            if let Some(raw) = raw_opt.as_ref() {
                let rebuilt = GlRawShader::new(
                    gl,
                    raw.desc.clone(),
                    self.max_texture_units,
                    self.has_parallel_compile,
                    &mut state,
                )?;
                rebuilt_raws.push(Some(rebuilt));
                new_active_raw += 1;
            } else {
                rebuilt_raws.push(None);
            }
        }

        self.content
            .plan
            .sync_single_models_to_scene(&mut self.content.scene);
        for idx in 0..self.content.scene.textures.len() {
            let fmt = self.content.scene.texture_format(idx);
            let is_compressed = self.content.scene.compressed_texture_for(idx).is_some();
            if !is_compressed && fmt == TextureFormat2D::Rgba8 {
                let tex = &mut self.content.scene.textures[idx];
                let expected = (tex.width as usize)
                    .saturating_mul(tex.height as usize)
                    .saturating_mul(4);
                if tex.rgba.len() != expected || tex.width == 0 || tex.height == 0 {
                    tex.width = 1;
                    tex.height = 1;
                    tex.rgba = vec![255, 255, 255, 255];
                }
            }
        }
        let mut deferred = vec![false; self.content.scene.geometries.len()];
        for actor in &self.content.actors {
            if let Some(rig) = actor.rig.as_ref() {
                for (local_geom, _, _, _) in rig.gpu_bindings() {
                    if let Some(slot) = deferred.get_mut(actor.geometry.start + local_geom) {
                        *slot = true;
                    }
                }
            }
        }
        for s in &self.content.skins.sidecars {
            if s.active
                && let Some(slot) = deferred.get_mut(s.geom_idx)
            {
                *slot = true;
            }
        }
        for st in &self.content.skins.standalone {
            for (g_idx, _, _, _) in &st.geom_packed {
                if let Some(slot) = deferred.get_mut(*g_idx) {
                    *slot = true;
                }
            }
        }
        let can_half_mip = self.has_float_rt || self.has_half_float_rt;
        let mut replacement = Resident::new_validated(
            gl,
            &mut self.content.scene,
            &deferred,
            &[],
            &self.retained_bitmaps,
            self.max_texture_size,
            self.has_float_linear,
            can_half_mip,
            self.max_aniso,
            self.compressed_caps,
            &mut state,
        )?;
        for (mesh, old_m) in replacement.meshes.iter_mut().zip(&self.content.meshes) {
            mesh.draw_start = old_m.draw_start;
            mesh.draw_count = old_m.draw_count;
        }
        let build_skins_and_morphs = (|| -> Result<GlSkins> {
            let mut skins = GlSkins::new(
                gl,
                &self.content.actors,
                &mut replacement.meshes,
                &replacement.scene,
                &mut replacement.plan,
                #[cfg(feature = "extras")]
                self.is_software_gl,
                #[cfg(not(feature = "extras"))]
                false,
                &mut state,
            )?;
            skins.ensure_geometry_len(replacement.scene.geometries.len());

            // Restore active sidecar outfit GPU skins.
            for s in &self.content.skins.sidecars {
                if !s.active {
                    continue;
                }
                let packed_vbo =
                    create_buffer_data(gl, GL::ARRAY_BUFFER, &s.packed_bytes, GL::STATIC_DRAW)?;
                let palette = GlSkinPalette::new_with_count(gl, s.binds.len().max(1), &mut state)?;
                skins.register_sidecar(
                    &mut replacement.plan,
                    self.content.actors.get(s.actor),
                    s.actor,
                    s.geom_idx,
                    s.instance_idx,
                    s.follow_actor,
                    s.binds.clone(),
                    s.packed_bytes.clone(),
                    s.max_bones,
                    s.extents.clone(),
                    packed_vbo,
                    palette,
                );
            }
            // Restore standalone GPU skins.
            for st in &self.content.skins.standalone {
                let matrices = st.palette.skin_matrices.clone();
                let mut palette =
                    GlSkinPalette::new_with_count(gl, matrices.len().max(1), &mut state)?;
                palette.skin_matrices = matrices;
                palette.skin_dirty = true;
                let standalone_id = skins.standalone.len();
                skins.bytes += palette.skin_matrices.len() * size_of::<Mat4>();
                for &(geom_idx, ref packed_bytes, max_bones, ref extents) in &st.geom_packed {
                    let packed_vbo =
                        create_buffer_data(gl, GL::ARRAY_BUFFER, packed_bytes, GL::STATIC_DRAW)?;
                    let anim_bounds = animated_bounds(extents, &palette.skin_matrices);
                    replacement.plan.update_bound(geom_idx, anim_bounds);
                    skins.streams[geom_idx] = Some(GlSkinStream::simple(
                        GlSkinSource::Standalone {
                            skin_id: standalone_id,
                        },
                        Some(packed_vbo),
                        max_bones,
                        extents.clone(),
                    ));
                }
                skins.standalone.push(StandaloneGlSkin {
                    geom_indices: st.geom_indices.clone(),
                    geom_packed: st.geom_packed.clone(),
                    palette,
                });
            }

            // Rebuild GPU morph targets for skinned/deferred geometries.
            rebuild_deferred_morphs(
                gl,
                &mut replacement,
                &mut skins,
                &[],
                self.max_texture_size,
                &mut state,
            )?;
            for (morph_opt, old_opt) in replacement.morphs.iter_mut().zip(&self.content.morphs) {
                if let (Some(m), Some(old)) = (morph_opt, old_opt) {
                    m.set_weights(&old.weights);
                }
            }
            Ok(skins)
        })();
        let skins = match build_skins_and_morphs {
            Ok(s) => s,
            Err(err) => {
                // Return retained CPU scene so a failed restore remains completely non-destructive.
                self.content.scene = replacement.scene;
                return Err(err);
            }
        };

        // Phase 2: all fallible scene/RT/raw-shader builds succeeded; atomically commit new state.
        self.programs = std::array::from_fn(|_| None);
        self.spec_programs.clear();
        self.programs_pso_warmed = [false; ProgramKind::COUNT];
        self.pso_prewarm_active = false;
        self.shadow = None;
        self.shadow_fbo_id = 0;
        #[cfg(feature = "extras")]
        {
            self.point_shadow = None;
            self.wboit = None;
            self.bloom = None;
            self.custom_shaders.clear();
            self.custom_post = None;
            self.splats = None;
            self.rtt = None;
            self.particle_batches.clear();
        }
        self.ibl_prefilter = None;
        self.targets = None;
        self.refraction = None;
        self.refraction_alt = None;
        self.particle_quad = None;

        self.frame_ubo = frame_ubo;
        self.frame_ubo_id = frame_ubo_id;
        self.frame_ubo_cursor = 0;
        self.lights_ubo = lights_ubo;
        self.lights_ubo_id = lights_ubo_id;
        self.last_lights = Some(initial_lights);
        self.last_gl_frame = None;
        self.last_tile_key = None;
        self.last_light_data.fill(f32::NAN);
        self.lights_dirty = true;
        self.empty_vao = base.empty_vao;
        self.empty_vao_tag = base.empty_vao_tag;
        self.white_tex = base.white_tex;
        self.black_tex = base.black_tex;
        self.white_3d_tex = base.white_3d_tex;
        self.light_data_tex = base.light_data_tex;
        self.tile_grid_tex = base.tile_grid_tex;
        self.dummy_f32_tex = base.dummy_f32_tex;
        self.render_targets = rebuilt_rts;
        self.raw_shaders = rebuilt_raws;
        self.active_raw_shaders = new_active_raw;

        replacement.actors = std::mem::take(&mut self.content.actors);
        replacement.bone_attachments = std::mem::take(&mut self.content.bone_attachments);
        replacement.expression_material_rest =
            std::mem::take(&mut self.content.expression_material_rest);
        replacement.skins = skins;

        self.state = state;
        self.content = replacement;
        // Re-upload retained DOM/Canvas/ImageBitmap textures updated after mount.
        let dom_sources = std::mem::take(&mut self.retained_dom_sources);
        for (idx, src_opt) in dom_sources.iter().enumerate() {
            if idx >= self.content.scene.textures.len() {
                break;
            }
            if let Some(src) = src_opt {
                let sampler = self.content.scene.texture_sampler(idx);
                let _ = self.content.surfaces.update_texture_from_source_gpu(
                    &self.gl,
                    idx,
                    src,
                    sampler,
                    &mut self.state,
                );
            }
        }
        self.retained_dom_sources = dom_sources;
        // Rebuild retained PMREM + SH9 IBL atlas if one was active before context loss (zero clone).
        if let Some(pref) = self.retained_ibl_prefilter.take() {
            let res = self.upload_ibl_prefilter_ref(&pref);
            self.retained_ibl_prefilter = Some(pref);
            res?;
        }
        // Rebuild retained Lines / Points / Sprites batches without JS Float32Array round-trips.
        let old_lines = std::mem::take(&mut self.line_batches);
        let old_points = std::mem::take(&mut self.point_batches);
        let old_sprites = std::mem::take(&mut self.sprite_batches);
        for (slot, b) in old_lines.into_iter().enumerate() {
            if let Some(b) = b
                && b.count > 0
                && !b.cpu_data.is_empty()
            {
                self.set_line_batch_vec(slot, b.cpu_data)?;
            }
        }
        for (slot, b) in old_points.into_iter().enumerate() {
            if let Some(b) = b
                && b.count > 0
                && !b.cpu_data.is_empty()
            {
                self.set_point_batch_vec(slot, b.cpu_data)?;
            }
        }
        for (slot, b) in old_sprites.into_iter().enumerate() {
            if let Some(b) = b
                && b.count > 0
                && !b.cpu_data.is_empty()
            {
                self.set_sprite_batch_vec(slot, b.cpu_data, b.texture)?;
            }
        }
        self.state.invalidate_scene_bindings();
        self.state
            .cmd
            .viewport(0, 0, gl_i32(self.size[0]), gl_i32(self.size[1]));
        self.state.flush();
        self.sync_environment_gpu()?;
        Ok(())
    }

    /// Remove and destroy any registered raw shader in `slot` (`0..128`).
    #[allow(dead_code)]
    pub fn clear_raw_shader(&mut self, slot: usize) {
        if let Some(entry) = self.raw_shaders.get_mut(slot)
            && let Some(old) = entry.take()
        {
            self.active_raw_shaders = self.active_raw_shaders.saturating_sub(1);
            if old.has_active_program(self.state.program) {
                self.state.program = None;
            }
            old.destroy(&self.gl);
            self.content.previous = None;
        }
    }

    /// Pre-compile skinned/morphed variants and fullscreen blit programs of all registered raw
    /// shaders (non-blocking under `KHR_parallel_shader_compile`), warm core built-in programs,
    /// and execute 1x1 scissored PSO warmup draws for every ready pipeline so ANGLE Vulkan /
    /// Metal / DX12 compile GPU machine-code PSOs ahead of frame 0.
    /// Returns the number of shader programs compiled or started.
    #[allow(dead_code, clippy::too_many_lines)]
    #[inline(never)]
    pub fn prewarm_shaders(&mut self) -> Result<u32> {
        let mut warmed = 0u32;
        self.pso_prewarm_active = true;
        self.flush_all_actor_poses();
        for raw in self.raw_shaders.iter_mut().flatten() {
            let s = raw.desc.supports_skinning;
            let m = raw.desc.supports_morph;
            for (need, sk, mo) in [(s, true, false), (m, false, true), (s && m, true, true)] {
                if need
                    && raw.ensure_variant(
                        &self.gl,
                        sk,
                        mo,
                        self.has_parallel_compile,
                        &mut self.state,
                    )?
                {
                    warmed = warmed.saturating_add(1);
                }
            }
            if !raw.desc.uses_hook_synthesis()
                && !raw.desc.glsl_vs.contains("a_pos")
                && !raw.is_fullscreen_vertex_id()
                && raw.ensure_blit_program_async(
                    &self.gl,
                    self.has_parallel_compile,
                    &mut self.state,
                )?
            {
                warmed = warmed.saturating_add(1);
            }
            for prog in raw.variants.iter_mut().flatten() {
                if prog.is_pending() {
                    let _ = prog.finalize_if_ready(&self.gl, &raw.desc, &self.state)?;
                }
            }
        }
        let mut needed_mask = [false; ProgramKind::COUNT];
        let mut needed: Vec<ProgramKind> = Vec::new();
        let mut needed_spec: Vec<(ProgramKind, u8)> = Vec::new();
        let mut push_spec = |k: ProgramKind, mask: u8| {
            let eff = effective_spec_mask(k, mask);
            if k.uses_fs_main() || (k.uses_skin_normal() && (eff & VS_SPEC_SKIN_COFACTOR) != 0) {
                if !needed_spec.contains(&(k, eff)) {
                    needed_spec.push((k, eff));
                }
            } else if !needed_mask[k as usize] {
                needed_mask[k as usize] = true;
                needed.push(k);
            }
        };

        if self.saved_graphs.iter().all(Option::is_none) {
            let finish_kind = if self.needs_finish_pro() {
                ProgramKind::FinishPro
            } else {
                ProgramKind::Finish
            };
            push_spec(finish_kind, 0);
        }

        let env = &self.content.scene.environment;
        let fog_active = env.fog_mode != FogMode::None;
        let clip_active = !env.clip_planes.is_empty();
        #[cfg(feature = "extras")]
        let env_lit_legacy = {
            let hdr_env_active = env.hdr_env_texture.is_some() || self.ibl_prefilter.is_some();
            env.lights.is_empty()
                && env.ambient_intensity <= 0.0
                && env.ibl_intensity <= 0.0
                && !fog_active
                && !clip_active
                && !hdr_env_active
                && env.shadow_softness <= 0.001
                && env.shadow_map_size == 1024
                && env.spot_shadow_index.is_none()
                && env.shadow_cascades == 1
                && env.point_shadow_index.is_none()
                && !env.oit_enabled
        };
        #[cfg(not(feature = "extras"))]
        let env_lit_legacy = false;
        let has_lit = self
            .content
            .scene
            .materials
            .iter()
            .any(|m| !m.unlit && m.raw_shader.is_none() && m.custom_shader.is_none());

        let mut override_mats: Vec<usize> = Vec::new();
        let mut has_preserved_depth = false;
        if let Some(m) = env.override_material
            && m < self.content.scene.materials.len()
        {
            override_mats.push(m);
        }
        for saved in self.saved_graphs.iter().flatten() {
            collect_graph_overrides(
                saved,
                &mut override_mats,
                self.content.scene.materials.len(),
                &mut has_preserved_depth,
            );
        }

        let default_cam = Camera::default();
        for inst in &self.content.scene.instances {
            let geom = inst.geometry;
            let mat_idx = inst.material;
            if geom >= self.content.meshes.len() || mat_idx >= self.content.scene.materials.len() {
                continue;
            }
            let stream = self
                .content
                .skins
                .streams
                .get(geom)
                .and_then(Option::as_ref);
            let skinned = stream.is_some();
            let morphed = self.content.morphs.get(geom).is_some_and(Option::is_some);
            let mat = &self.content.scene.materials[mat_idx];
            let pick_mat =
                |mi: usize, m: &Material, preserve_depth: bool| -> Option<(ProgramKind, u8)> {
                    if m.raw_shader.is_some() || m.custom_shader.is_some() {
                        return None;
                    }
                    let spec_mask = compute_spec_mask(m, &self.content.meshes[geom], env, false);
                    let kind = if morphed {
                        match (skinned, !m.unlit) {
                            (true, true) => ProgramKind::SkinMorphLit,
                            (true, false) => ProgramKind::SkinMorphColor,
                            (false, true) => ProgramKind::MorphLit,
                            (false, false) => ProgramKind::MorphColor,
                        }
                    } else {
                        choose_draw(
                            m,
                            &self.content.surfaces.materials[mi],
                            default_cam,
                            &self.content.meshes[geom],
                            true,
                            stream,
                            self.content.skins.independent || preserve_depth,
                            false,
                            env_lit_legacy,
                            fog_active || clip_active,
                        )
                        .program
                    };
                    Some((kind, spec_mask))
                };

            if let Some((kind, spec_mask)) = pick_mat(mat_idx, mat, has_preserved_depth) {
                push_spec(kind, spec_mask);
                if !mat.unlit
                    && let Some(mt) = mat.mtoon
                    && mt.outline_width > 1e-5
                {
                    let out_kind = match (skinned, morphed) {
                        (true, true) => ProgramKind::MToonOutlineSkinMorph,
                        (true, false) => ProgramKind::MToonOutlineSkin,
                        (false, true) => ProgramKind::MToonOutlineMorph,
                        (false, false) => ProgramKind::MToonOutline,
                    };
                    push_spec(out_kind, spec_mask);
                }
            }

            if has_lit && !mat.is_blended() && mat.custom_depth_shader.is_none() {
                let cutout = mat.alpha_cutoff > 0.0;
                push_spec(
                    match (skinned, morphed, cutout) {
                        (true, true, false) => ProgramKind::SkinMorphShadowOpaque,
                        (true, true, true) => ProgramKind::SkinMorphShadowAlpha,
                        (true, false, false) => ProgramKind::SkinShadowOpaque,
                        (true, false, true) => ProgramKind::SkinShadowAlpha,
                        (false, true, false) => ProgramKind::MorphShadowOpaque,
                        (false, true, true) => ProgramKind::MorphShadowAlpha,
                        (false, false, false) => ProgramKind::ShadowOpaque,
                        (false, false, true) => ProgramKind::ShadowAlpha,
                    },
                    0,
                );
            }

            for &ov_idx in &override_mats {
                if let Some((kind, spec_mask)) =
                    pick_mat(ov_idx, &self.content.scene.materials[ov_idx], false)
                {
                    push_spec(kind, spec_mask);
                }
            }
        }

        if self.line_batches.iter().flatten().any(|b| b.count > 0) {
            push_spec(ProgramKind::Line, 0);
        }
        if self.sprite_batches.iter().flatten().any(|b| b.count > 0) {
            push_spec(ProgramKind::Sprite, 0);
        }
        if self.point_batches.iter().flatten().any(|b| b.count > 0) {
            push_spec(ProgramKind::Point, 0);
        }
        warmed = warmed.saturating_add(link_programs_batch(
            &self.gl,
            &needed,
            &mut self.programs,
            &mut self.state,
        )?);
        warmed = warmed.saturating_add(link_spec_programs_batch(
            &self.gl,
            &needed_spec,
            &mut self.spec_programs,
            &mut self.state,
        )?);
        self.warm_ready_psos()?;
        Ok(warmed)
    }

    /// Issue 1x1 scissored PSO warmup draws for every ready raw shader, fullscreen blit shader,
    /// and built-in program matching the active scene's VAOs and render targets so driver
    /// graphics pipelines (`VkPipeline` / Metal / DX12 PSOs) compile during prewarm instead of
    /// stalling the first gameplay draw.
    #[allow(clippy::too_many_lines)]
    fn warm_ready_psos(&mut self) -> Result<()> {
        if self.content.scene.instances.is_empty() && self.active_raw_shaders == 0 {
            return Ok(());
        }
        if !self.content.scene.instances.is_empty() && self.content.poses_vbo.is_none() {
            let c = &mut self.content;
            c.plan.sync_single_models_to_scene(&mut c.scene);
            c.plan.collect_compact_mvp(
                &c.scene,
                Mat4::IDENTITY,
                Mat4::IDENTITY,
                Vec3::ZERO,
                &[],
                true,
            );
            upload_instance_stream(&self.gl, c, false, &mut self.state)?;
        }

        let (scene_fbo_id, scene_color_tag, scene_depth_tag, use_ccw) =
            if let Some(rt) = self.render_targets.iter().flatten().next() {
                (
                    rt.draw_fbo_id(),
                    rt.color_attachments.first().map(|(_, tag, _, _)| *tag),
                    rt.depth_tex.as_ref().map(|(_, tag)| *tag),
                    true,
                )
            } else if let Some(targets) = &self.targets {
                (
                    self.state.reg_obj(targets.msaa_fbo.as_ref()),
                    None,
                    None,
                    false,
                )
            } else {
                (0, None, None, false)
            };

        if let Some(tag) = scene_color_tag {
            self.state.unbind_texture_tag(&self.gl, tag);
        }
        if let Some(tag) = scene_depth_tag {
            self.state.unbind_texture_tag(&self.gl, tag);
        }

        self.state.cmd.enable(GL::SCISSOR_TEST);
        self.state.cmd.scissor(0, 0, 1, 1);
        self.state.cmd.viewport(0, 0, 1, 1);
        self.state
            .cmd
            .bind_framebuffer(GL::FRAMEBUFFER, scene_fbo_id);
        self.state
            .cmd
            .front_face(if use_ccw { GL::CCW } else { GL::CW });

        let inst_count = self.content.scene.instances.len();
        let has_poses = self.content.poses_vbo.is_some();
        let mut any_lit = false;
        let mut shadow_samples: Vec<(usize, bool, bool, Option<usize>)> = Vec::new();
        let mut seen_shadow = [false; 4];

        if has_poses {
            for inst_idx in 0..inst_count {
                let inst = self.content.scene.instances[inst_idx];
                let geom = inst.geometry;
                let mat_idx = inst.material;
                if geom >= self.content.meshes.len()
                    || mat_idx >= self.content.scene.materials.len()
                {
                    continue;
                }
                let skinned = self
                    .content
                    .skins
                    .streams
                    .get(geom)
                    .is_some_and(Option::is_some);
                let morphed = self.content.morphs.get(geom).is_some_and(Option::is_some);
                let mat = &self.content.scene.materials[mat_idx];
                if !mat.unlit {
                    any_lit = true;
                }
                if !mat.is_blended() {
                    let s_key = (usize::from(skinned) << 1) | usize::from(morphed);
                    let custom_depth = mat
                        .custom_depth_shader
                        .and_then(|s| usize::try_from(s).ok())
                        .filter(|&s| s < self.raw_shaders.len() && self.raw_shaders[s].is_some());
                    if custom_depth.is_some() || !seen_shadow[s_key] {
                        seen_shadow[s_key] = true;
                        shadow_samples.push((geom, skinned, morphed, custom_depth));
                    }
                }

                if let Some(slot) = mat
                    .raw_shader
                    .and_then(|s| usize::try_from(s).ok())
                    .filter(|&s| s < self.raw_shaders.len() && self.raw_shaders[s].is_some())
                {
                    self.warm_raw_shader_variant(slot, geom, mat_idx, skinned, morphed, false)?;
                    continue;
                }

                if mat.custom_shader.is_some() {
                    continue;
                }
                let is_lit = !mat.unlit;
                let kind = match (is_lit, skinned, morphed) {
                    (true, true, true) => ProgramKind::SkinMorphLit,
                    (true, true, false) => ProgramKind::SkinLit,
                    (true, false, true) => ProgramKind::MorphLit,
                    (true, false, false) => ProgramKind::Lit,
                    (false, true, true) => ProgramKind::SkinMorphColor,
                    (false, true, false) => ProgramKind::SkinColor,
                    (false, false, true) => ProgramKind::MorphColor,
                    (false, false, false) => ProgramKind::Color,
                };
                if kind.uses_fs_main() {
                    let spec_mask = compute_spec_mask(
                        mat,
                        &self.content.meshes[geom],
                        &self.content.scene.environment,
                        false,
                    );
                    let eff = effective_spec_mask(kind, spec_mask);
                    let key = spec_program_key(kind, eff);
                    if let Some(pos) = self
                        .spec_programs
                        .iter()
                        .position(|(k, _, w)| *k == key && !*w)
                    {
                        self.ensure_shadow_targets()?;
                        self.state
                            .cmd
                            .bind_framebuffer(GL::FRAMEBUFFER, scene_fbo_id);
                        self.state.cmd.viewport(0, 0, 1, 1);
                        use_program_spec(
                            &self.gl,
                            &mut self.programs,
                            &mut self.spec_programs,
                            &mut self.state,
                            kind,
                            eff,
                        )?;
                        self.apply_material_pipeline_state(mat_idx, 0, 1, true, false);
                        let flags = DRAW_MAT_UBO
                            | DRAW_BASE_TEX
                            | DRAW_FULL_MAPS
                            | DRAW_SHADOW_MAP
                            | DRAW_ENV_REFRACT
                            | DRAW_LIGHTS_TEX;
                        self.bind_draw_resources(mat_idx, DrawChoice::new(kind, flags), false);
                        if skinned {
                            self.bind_skin_ubo_for_geom(geom)?;
                        }
                        if morphed {
                            self.bind_morph_uniforms(geom, kind, eff);
                        }
                        self.draw_warmup_triangle(geom)?;
                        self.spec_programs[pos].2 = true;
                    }
                } else if self.programs[kind as usize].is_some()
                    && !self.programs_pso_warmed[kind as usize]
                {
                    use_program(&self.gl, &mut self.programs, &mut self.state, kind)?;
                    self.apply_material_pipeline_state(mat_idx, 0, 1, true, false);
                    let flags = DRAW_MAT_UBO | DRAW_BASE_TEX | DRAW_FULL_MAPS;
                    self.bind_draw_resources(mat_idx, DrawChoice::new(kind, flags), false);
                    if skinned {
                        self.bind_skin_ubo_for_geom(geom)?;
                    }
                    if morphed {
                        self.bind_morph_uniforms(geom, kind, 0);
                    }
                    self.draw_warmup_triangle(geom)?;
                    self.programs_pso_warmed[kind as usize] = true;
                }
            }
        }

        if any_lit && has_poses && !shadow_samples.is_empty() {
            self.ensure_shadow_targets()?;
            if self.shadow.is_some() {
                self.state.bind_texture(&self.gl, UNIT_SHADOW, 0, None);
                self.state
                    .cmd
                    .bind_framebuffer(GL::FRAMEBUFFER, self.shadow_fbo_id);
                self.state.cmd.viewport(0, 0, 1, 1);
                self.state.set_color_write(&self.gl, false);
                self.state.set_depth_test(&self.gl, true);
                self.state.set_depth_write(&self.gl, true);
                self.state.set_depth_func(&self.gl, DepthFunc::LessEqual);
                self.state.set_blend_mode(&self.gl, BlendMode::Opaque);
                self.state.set_cull_mode(&self.gl, CullMode::None, true);
                self.state.set_poly_offset(&self.gl, true);
                for (geom, skinned, morphed, custom_depth) in shadow_samples {
                    if let Some(slot) = custom_depth {
                        self.warm_raw_shader_variant(slot, geom, 0, skinned, morphed, true)?;
                        continue;
                    }
                    let kind = match (skinned, morphed) {
                        (true, true) => ProgramKind::SkinMorphShadowOpaque,
                        (true, false) => ProgramKind::SkinShadowOpaque,
                        (false, true) => ProgramKind::MorphShadowOpaque,
                        (false, false) => ProgramKind::ShadowOpaque,
                    };
                    if self.programs[kind as usize].is_some()
                        && !self.programs_pso_warmed[kind as usize]
                    {
                        use_program(&self.gl, &mut self.programs, &mut self.state, kind)?;
                        if morphed {
                            self.bind_morph_uniforms(geom, kind, 0);
                        }
                        if skinned {
                            self.bind_skin_ubo_for_geom(geom)?;
                        }
                        self.draw_warmup_triangle(geom)?;
                        self.programs_pso_warmed[kind as usize] = true;
                    }
                }
                self.state.set_poly_offset(&self.gl, false);
                self.state.set_color_write(&self.gl, true);
            }
        }

        // Warm any ready fullscreen blit post shaders onto the default canvas (1x1 scissor).
        self.state.cmd.bind_framebuffer(GL::FRAMEBUFFER, 0);
        self.state.cmd.front_face(GL::CW);
        self.state.cmd.viewport(0, 0, 1, 1);
        for slot in 0..self.raw_shaders.len() {
            let needs_blit_warm = self.raw_shaders[slot].as_ref().is_some_and(|raw| {
                raw.variants[raw.blit_slot()]
                    .as_ref()
                    .is_some_and(|p| matches!(p.state, GlRawProgramState::Ready) && !p.pso_warmed)
            });
            if needs_blit_warm {
                let empty_overrides = SmallMap::new();
                self.execute_blit_post_pass_inner(
                    slot,
                    0,
                    [1, 1],
                    None,
                    BlendMode::Opaque,
                    None,
                    None,
                    None,
                    None,
                    &empty_overrides,
                )?;
                if let Some(raw) = self.raw_shaders[slot].as_mut()
                    && let Some(p) = raw.active_blit_program_mut()
                {
                    p.pso_warmed = true;
                }
            }
        }

        self.state.cmd.disable(GL::SCISSOR_TEST);
        self.state.set_color_write(&self.gl, true);
        self.state.cmd.front_face(GL::CW);
        self.state.cmd.bind_framebuffer(GL::FRAMEBUFFER, 0);
        self.state
            .cmd
            .viewport(0, 0, gl_i32(self.size[0]), gl_i32(self.size[1]));
        self.state.restore_default_pipeline_state(&self.gl);
        self.state.flush();
        Ok(())
    }

    #[inline(never)]
    fn warm_raw_shader_variant(
        &mut self,
        slot: usize,
        geom: usize,
        mat_idx: usize,
        skinned: bool,
        morphed: bool,
        is_shadow: bool,
    ) -> Result<()> {
        let Some(idx) = self.raw_shaders[slot].as_ref().and_then(|raw| {
            let idx = GlRawShader::variant_index(
                skinned && raw.desc.supports_skinning,
                morphed && raw.desc.supports_morph,
            );
            raw.variants[idx]
                .as_ref()
                .is_some_and(|p| matches!(p.state, GlRawProgramState::Ready) && !p.pso_warmed)
                .then_some(idx)
        }) else {
            return Ok(());
        };
        if !is_shadow {
            self.apply_material_pipeline_state(mat_idx, 0, 1, true, false);
        }
        self.draw_raw_shader_inner(
            slot, geom, mat_idx, 0, 1, skinned, morphed, 0.0, is_shadow, true,
        )?;
        if let Some(raw) = self.raw_shaders[slot].as_mut()
            && let Some(p) = raw.variants[idx].as_mut()
        {
            p.pso_warmed = true;
        }
        Ok(())
    }

    fn draw_warmup_triangle(&mut self, geom: usize) -> Result<()> {
        self.ensure_mesh_buffers(geom, false)?;
        let c = &mut self.content;
        let mesh = &mut c.meshes[geom];
        let vbo = mesh.vbo.as_ref().expect("mesh vbo initialized");
        let ibo = mesh.solid_ibo.as_ref().expect("solid IBO initialized");
        let pn_vbo = mesh.dyn_pn_vbo.as_ref();
        let inst_vbo = c.poses_vbo.as_ref().expect("poses VBO initialized");
        let skin_bind = c
            .skins
            .streams
            .get(geom)
            .and_then(Option::as_ref)
            .map(|stream| {
                (
                    c.skins.packed_vbo_for_stream(stream),
                    stream.vert_byte_offset,
                )
            });
        bind_or_create_vao_cached(
            &self.gl,
            &mut mesh.solid_pose_vaos,
            vbo,
            pn_vbo,
            ibo,
            inst_vbo,
            false,
            skin_bind,
            &mesh.custom_attr_vbos,
            &mesh.custom_attr_divisors,
            0,
            &mut self.state,
        )?;
        let tri_count = mesh.count.min(3);
        if tri_count > 0 {
            self.state
                .cmd
                .draw_elements(GL::TRIANGLES, tri_count, mesh.index_type, 0);
        }
        Ok(())
    }

    /// Poll `KHR_parallel_shader_compile` completion status on all pending raw shader programs,
    /// finalizing any that have completed (and warming their PSOs when `prewarm_shaders` was
    /// requested), and return the count still compiling in the background.
    #[allow(dead_code)]
    pub fn pending_shader_compiles(&mut self) -> u32 {
        if self.active_raw_shaders == 0 {
            return 0;
        }
        let mut pending = 0u32;
        let mut finalized_any = false;
        for raw in self.raw_shaders.iter_mut().flatten() {
            for prog in raw.variants.iter_mut().flatten() {
                if prog.is_pending() {
                    match prog.finalize_if_ready(&self.gl, &raw.desc, &self.state) {
                        Ok(true) => finalized_any = true,
                        Ok(false) => pending = pending.saturating_add(1),
                        Err(_) => {}
                    }
                }
            }
        }
        if self.pso_prewarm_active && (finalized_any || pending == 0) {
            let _ = self.warm_ready_psos();
        }
        pending
    }

    /// Attach or update a custom per-vertex (`divisor == 0`) or per-instance (`divisor >= 1`)
    /// `vec4` attribute stream (`slot` in `0..4`, locations `13, 14, 15, 11`) on `geometries[geom_idx]`
    /// without reloading the scene.
    #[allow(dead_code)]
    pub fn set_geometry_custom_attr(
        &mut self,
        geom_idx: usize,
        slot: usize,
        attr: CustomVertexAttr,
    ) -> Result<()> {
        self.content
            .scene
            .set_geometry_custom_attr(geom_idx, slot, attr)?;
        #[cfg(feature = "extras")]
        if self.content.mega_batches.iter().any(|mb| {
            mb.instances
                .iter()
                .any(|&i| self.content.scene.instances[i].geometry == geom_idx)
        }) {
            self.content
                .rebuild_mega_batches(&self.gl, self.max_texture_size, &mut self.state)?;
        }
        let reorder = if self.content.meshes[geom_idx].is_reordered() {
            self.content.skins.new_to_old(geom_idx)
        } else {
            None
        };
        let attrs = &self.content.scene.geometry_custom_attrs[geom_idx];
        let mesh = &mut self.content.meshes[geom_idx];
        let mut attached_new = false;
        for (s, attr_entry) in attrs.iter().enumerate().take(slot + 1) {
            if s != slot && mesh.custom_attr_vbos[s].is_some() {
                continue;
            }
            let data = &attr_entry.data;
            let eff_reorder = if attr_entry.divisor == 0 {
                reorder
            } else {
                None
            };
            if mesh.custom_attr_divisors[s] != attr_entry.divisor {
                mesh.custom_attr_divisors[s] = attr_entry.divisor;
                attached_new = true;
            }
            if let Some(buf) = &mesh.custom_attr_vbos[s] {
                self.gl.bind_buffer(GL::ARRAY_BUFFER, Some(buf));
                if let Some(map) = eff_reorder
                    && !map.is_empty()
                {
                    let mut reordered = Vec::with_capacity(map.len());
                    for &old_idx in map {
                        reordered.push(data[old_idx]);
                    }
                    if reordered.len() > mesh.custom_attr_caps[s] {
                        self.gl.buffer_data_with_u8_array(
                            GL::ARRAY_BUFFER,
                            bytemuck::cast_slice(&reordered),
                            GL::DYNAMIC_DRAW,
                        );
                        mesh.custom_attr_caps[s] = reordered.len();
                    } else {
                        self.gl.buffer_sub_data_with_i32_and_u8_array(
                            GL::ARRAY_BUFFER,
                            0,
                            bytemuck::cast_slice(&reordered),
                        );
                    }
                } else if data.len() > mesh.custom_attr_caps[s] {
                    self.gl.buffer_data_with_u8_array(
                        GL::ARRAY_BUFFER,
                        bytemuck::cast_slice(data),
                        GL::DYNAMIC_DRAW,
                    );
                    mesh.custom_attr_caps[s] = data.len();
                } else {
                    self.gl.buffer_sub_data_with_i32_and_u8_array(
                        GL::ARRAY_BUFFER,
                        0,
                        bytemuck::cast_slice(data),
                    );
                }
            } else {
                let vbo = upload_custom_attr_buffer(&self.gl, data, eff_reorder)?;
                mesh.custom_attr_vbos[s] = Some(vbo);
                mesh.custom_attr_caps[s] = eff_reorder.map_or(data.len(), <[usize]>::len);
                attached_new = true;
            }
        }
        if attached_new {
            self.state.unbind_vao(&self.gl);
            mesh.drop_vaos(&self.gl);
        }
        self.content.previous = None;
        Ok(())
    }

    /// Upload a native 3D volume texture (`GL::TEXTURE_3D`) to the resident scene and return its index.
    #[allow(dead_code)]
    #[inline(never)]
    pub fn push_texture_3d(&mut self, tex: Texture3D) -> Result<usize> {
        let gpu_tex = upload_texture_3d(&self.gl, &tex, self.has_float_linear, &mut self.state)?;
        let idx = match self.content.scene.push_texture_3d(tex) {
            Ok(i) => i,
            Err(err) => {
                self.gl.delete_texture(Some(&gpu_tex.0));
                return Err(err);
            }
        };
        self.content.textures_3d.push(gpu_tex);
        self.content.previous = None;
        Ok(idx)
    }

    /// Update an instance's visibility, layer bitmask, and render order live without reloading the scene.
    #[allow(dead_code)]
    pub fn set_instance_state(&mut self, idx: usize, state: InstanceState) -> Result<()> {
        crate::scene::check(
            idx < self.content.scene.instances.len(),
            "unknown instance index",
        )?;
        let old = self.content.scene.instance_state(idx);
        if old == state {
            return Ok(());
        }
        self.content.scene.set_instance_state(idx, state)?;
        #[cfg(feature = "extras")]
        let has_mega = !self.content.mega_batches.is_empty();
        #[cfg(not(feature = "extras"))]
        let has_mega = false;
        let need_plan_rebuild = old.render_order != state.render_order
            || self.content.plan.single_opaque_info().is_some()
            || has_mega;
        if need_plan_rebuild {
            self.rebuild_plan_preserving_bounds()?;
        }
        self.content.previous = None;
        Ok(())
    }

    /// Update a material's GPU UBO and pipeline state live, rebuilding plan buckets only when
    /// blend, cull, render order, or shader mode changed.
    #[allow(dead_code)]
    pub fn update_material_state(&mut self, mat_idx: usize, mat: Material) -> Result<()> {
        self.set_material(mat_idx, mat)
    }

    /// Compile and mount (or clear when `None`) a KSL custom post-process shader hook.
    #[cfg(feature = "extras")]
    #[allow(dead_code)]
    pub fn set_post_shader(&mut self, compiled: Option<CompiledKslPost>) -> Result<()> {
        let Some(post) = compiled else {
            if let Some(old) = self.custom_post.take() {
                self.state.program = None;
                old.destroy(&self.gl);
                self.sync_environment_gpu()?;
                self.content.previous = None;
            }
            return Ok(());
        };
        if self
            .custom_post
            .as_ref()
            .is_some_and(|existing| existing.hash == post.hash)
        {
            return Ok(());
        }
        let built = GlCustomPost::new(&self.gl, &post, &mut self.state)?;
        if let Some(old) = self.custom_post.replace(built) {
            old.destroy(&self.gl);
        }
        self.sync_environment_gpu()?;
        self.content.previous = None;
        Ok(())
    }

    /// Mount a native 3D Gaussian Splatting cloud for instanced EWA rendering.
    #[cfg(feature = "extras")]
    #[allow(dead_code)]
    pub fn set_splats(&mut self, cloud: SplatCloud) -> Result<()> {
        if cloud.is_empty() {
            self.clear_splats();
            return Ok(());
        }
        let built = GlSplats::new(&self.gl, cloud, &mut self.state)?;
        if let Some(old) = self.splats.replace(built) {
            self.state.unbind_vao(&self.gl);
            old.destroy(&self.gl);
        }
        self.content.previous = None;
        Ok(())
    }

    /// Remove and destroy any mounted 3D Gaussian splat cloud.
    #[cfg(feature = "extras")]
    #[allow(dead_code)]
    pub fn clear_splats(&mut self) {
        if let Some(old) = self.splats.take() {
            self.state.unbind_vao(&self.gl);
            old.destroy(&self.gl);
            self.content.previous = None;
        }
    }

    /// Return metadata for the currently mounted 3D Gaussian splat cloud, if any.
    #[cfg(feature = "extras")]
    #[must_use]
    #[allow(dead_code)]
    pub fn splat_info(&self) -> Option<SplatInfo> {
        self.splats.as_ref().map(|s| s.cloud.info())
    }

    /// Upload resident GPU morph target delta data for `geom_idx` (`0..geometries.len()`).
    ///
    /// # Errors
    /// Rejects invalid geometry indices, invalid morph buffers, or GPU texture allocation failures.
    #[allow(dead_code)]
    pub fn set_morph_targets(&mut self, geom_idx: usize, data: MorphTargetData) -> Result<()> {
        self.content.scene.set_morph_targets(geom_idx, data)?;
        let vert_count = self.content.scene.geometries[geom_idx].vertices.len();
        let new_to_old = self.content.skins.new_to_old(geom_idx);
        let mdata = self
            .content
            .scene
            .morph_targets_for(geom_idx)
            .context("morph targets missing after store")?;
        let gpu_morph = GlMorphTarget::new(
            &self.gl,
            vert_count,
            mdata,
            new_to_old,
            self.max_texture_size,
            &mut self.state,
        )?;
        if self.content.morphs.len() <= geom_idx {
            self.content
                .morphs
                .resize_with(self.content.scene.geometries.len(), || None);
        }
        #[cfg(feature = "extras")]
        if let Some(proj) = self.content.skins.projected_geoms.get_mut(geom_idx) {
            *proj = false;
        }
        let base_b = if let Some(stream) = self
            .content
            .skins
            .streams
            .get(geom_idx)
            .and_then(Option::as_ref)
        {
            animated_bounds(
                &stream.extents,
                self.content.skins.palette_matrices(stream.source),
            )
        } else {
            self.content.scene.geometries[geom_idx].bounds()
        };
        let inflated = inflate_bound_for_morph(base_b, Some(&gpu_morph));
        if let Some(old) = self.content.morphs[geom_idx].replace(gpu_morph) {
            if std::rc::Rc::strong_count(&old.tex) == 1 {
                self.state.unbind_texture_tag(&self.gl, old.tex.1);
            }
            old.destroy(&self.gl);
        }
        self.content.plan.update_bound(geom_idx, inflated);
        #[cfg(feature = "extras")]
        if self.content.mega_batches.iter().any(|mb| {
            mb.instances
                .iter()
                .any(|&i| self.content.scene.instances[i].geometry == geom_idx)
        }) {
            self.content
                .rebuild_mega_batches(&self.gl, self.max_texture_size, &mut self.state)?;
        }
        self.content.previous = None;
        Ok(())
    }

    fn sync_environment_gpu(&mut self) -> Result<()> {
        if let Some(pref) = &self.ibl_prefilter
            && self.content.scene.environment.hdr_env_texture != pref.source_env_tex
            && self.content.scene.environment.hdr_env_texture.is_some()
        {
            let old = self.ibl_prefilter.take().expect("prefilter present");
            self.retained_ibl_prefilter = None;
            self.state.unbind_texture_tag(&self.gl, old.pmrem_tex.1);
            old.destroy(&self.gl);
        }
        let need_pro = self.needs_finish_pro();
        let want_hdr = (self.has_float_rt || self.has_half_float_rt) && need_pro;
        if let Some(existing) = &self.targets
            && (existing.hdr != want_hdr || existing.linear_resolve != need_pro)
        {
            self.state.bind_texture(&self.gl, UNIT_SCENE, 0, None);
            self.state.bind_texture(&self.gl, UNIT_DEPTH, 0, None);
            self.destroy_refraction();
            let replacement = GlTargets::new(
                &self.gl,
                self.size,
                self.samples,
                want_hdr,
                need_pro,
                &mut self.state,
            )?;
            if want_hdr && !replacement.hdr {
                self.has_float_rt = false;
            }
            if let Some(old) = self.targets.replace(replacement) {
                old.destroy(&self.gl);
            }
        }
        if self.needs_depth_resolve()
            && let Some(targets) = &mut self.targets
        {
            targets.ensure_depth(&self.gl, self.size, &mut self.state)?;
        }
        let target_shadow = self.content.scene.environment.shadow_map_size;
        if self.shadow_size != target_shadow {
            self.state.bind_texture(&self.gl, UNIT_SHADOW, 0, None);
            if let Some((old_fbo, (old_tex, _))) = self.shadow.take() {
                self.gl.delete_framebuffer(Some(&old_fbo));
                self.gl.delete_texture(Some(&old_tex));
            }
            self.shadow_size = target_shadow;
            self.content.previous = None;
        }
        self.lights_dirty = true;
        self.sync_lights_if_dirty()
    }

    #[inline(never)]
    fn upload_overlay_vbo_bytes(
        gl: &GL,
        vbo: &web_sys::WebGlBuffer,
        capacity: &mut usize,
        count: usize,
        elem_bytes: usize,
        data: &[f32],
    ) {
        gl.bind_buffer(GL::ARRAY_BUFFER, Some(vbo));
        if count > *capacity {
            let new_cap = count.next_power_of_two().max(256);
            gl.buffer_data_with_i32(
                GL::ARRAY_BUFFER,
                usize_i32(new_cap * elem_bytes),
                GL::STREAM_DRAW,
            );
            *capacity = new_cap;
        }
        gl.buffer_sub_data_with_i32_and_u8_array(GL::ARRAY_BUFFER, 0, bytemuck::cast_slice(data));
    }

    #[inline(never)]
    fn set_line_batch_vec(&mut self, slot: usize, mut data: Vec<f32>) -> Result<()> {
        crate::scene::check(slot < MAX_LINE_SLOTS, "line slot out of range")?;
        crate::scene::check(
            data.len().is_multiple_of(7),
            "expected 7 floats per line vertex [x,y,z,r,g,b,a]",
        )?;
        let vert_count = (data.len() / 7) & !1;
        crate::scene::check(vert_count <= MAX_LINE_VERTICES, "too many line vertices")?;
        data.truncate(vert_count * 7);
        if vert_count == 0 {
            if let Some(Some(batch)) = self.line_batches.get_mut(slot) {
                batch.count = 0;
                batch.cpu_data.clear();
            }
            return Ok(());
        }
        if self.line_batches.len() <= slot {
            self.line_batches.resize_with(slot + 1, || None);
        }
        if self.line_batches[slot].is_none() {
            let cap = vert_count.next_power_of_two().max(256);
            self.line_batches[slot] = Some(GlLineBatch::new(&self.gl, cap, &mut self.state)?);
        }
        let batch = self.line_batches[slot]
            .as_mut()
            .expect("line batch initialized");
        Self::upload_overlay_vbo_bytes(
            &self.gl,
            &batch.vbo,
            &mut batch.capacity,
            vert_count,
            size_of::<LineVertex>(),
            &data,
        );
        batch.count = usize_i32(vert_count);
        batch.cpu_data = data;
        Ok(())
    }

    /// Upload a native GPU line-list vertex batch from a JS `Float32Array`
    /// (`7` floats per vertex `[x, y, z, r, g, b, a]`, truncating any odd trailing vertex).
    pub fn set_line_batch_f32(
        &mut self,
        slot: usize,
        vertices: &js_sys::Float32Array,
    ) -> Result<()> {
        self.set_line_batch_vec(slot, vertices.to_vec())
    }

    /// Destroy all native GPU line batches and release their buffers.
    #[inline(never)]
    pub fn clear_line_batches(&mut self) {
        self.state.unbind_vao(&self.gl);
        for batch in self.line_batches.drain(..).flatten() {
            batch.destroy(&self.gl);
        }
    }

    #[inline(never)]
    fn set_point_batch_vec(&mut self, slot: usize, data: Vec<f32>) -> Result<()> {
        crate::scene::check(slot < MAX_POINT_SLOTS, "point slot out of range")?;
        crate::scene::check(
            data.len().is_multiple_of(8),
            "expected 8 floats per point [x,y,z,size,r,g,b,a]",
        )?;
        let point_count = data.len() / 8;
        crate::scene::check(point_count <= MAX_POINT_VERTICES, "too many point vertices")?;
        if point_count == 0 {
            if let Some(Some(batch)) = self.point_batches.get_mut(slot) {
                batch.count = 0;
                batch.cpu_data.clear();
            }
            return Ok(());
        }
        if self.point_batches.len() <= slot {
            self.point_batches.resize_with(slot + 1, || None);
        }
        if self.point_batches[slot].is_none() {
            let cap = point_count.next_power_of_two().max(256);
            self.point_batches[slot] = Some(GlPointBatch::new(&self.gl, cap, &mut self.state)?);
        }
        let batch = self.point_batches[slot]
            .as_mut()
            .expect("point batch initialized");
        Self::upload_overlay_vbo_bytes(
            &self.gl,
            &batch.vbo,
            &mut batch.capacity,
            point_count,
            size_of::<PointVertex>(),
            &data,
        );
        batch.count = usize_i32(point_count);
        batch.cpu_data = data;
        Ok(())
    }

    /// Upload a native GPU point-cloud vertex batch from a JS `Float32Array`
    /// (`8` floats per point `[x, y, z, size, r, g, b, a]`).
    #[allow(dead_code)]
    pub fn set_point_batch_f32(
        &mut self,
        slot: usize,
        points: &js_sys::Float32Array,
    ) -> Result<()> {
        self.set_point_batch_vec(slot, points.to_vec())
    }

    /// Destroy all native GPU point-cloud batches and release their buffers.
    #[inline(never)]
    #[allow(dead_code)]
    pub fn clear_point_batches(&mut self) {
        self.state.unbind_vao(&self.gl);
        for batch in self.point_batches.drain(..).flatten() {
            batch.destroy(&self.gl);
        }
    }

    #[inline(never)]
    fn set_sprite_batch_vec(
        &mut self,
        slot: usize,
        data: Vec<f32>,
        texture: Option<usize>,
    ) -> Result<()> {
        crate::scene::check(slot < MAX_SPRITE_SLOTS, "sprite slot out of range")?;
        crate::scene::check(
            data.len().is_multiple_of(12),
            "expected 12 floats per sprite [x,y,z,size,r,g,b,a,u0,v0,u1,v1]",
        )?;
        let sprite_count = data.len() / 12;
        crate::scene::check(
            sprite_count <= MAX_SPRITE_INSTANCES,
            "too many sprite instances",
        )?;
        if let Some(tex_idx) = texture {
            crate::scene::check(
                tex_idx < self.content.scene.textures.len(),
                "sprite texture index out of range",
            )?;
            self.content.surfaces.ensure_texture(
                &self.gl,
                &self.content.scene,
                &self.retained_bitmaps,
                tex_idx,
                true,
                &mut self.state,
            )?;
        }
        if sprite_count == 0 {
            if let Some(Some(batch)) = self.sprite_batches.get_mut(slot) {
                batch.count = 0;
                batch.texture = texture;
                batch.cpu_data.clear();
            }
            return Ok(());
        }
        if self.particle_quad.is_none() {
            self.particle_quad = Some(GlParticleQuad::new(&self.gl, &mut self.state)?);
        }
        if self.sprite_batches.len() <= slot {
            self.sprite_batches.resize_with(slot + 1, || None);
        }
        if self.sprite_batches[slot].is_none() {
            let quad = self
                .particle_quad
                .as_ref()
                .expect("shared billboard quad initialized");
            let cap = sprite_count.next_power_of_two().max(256);
            self.sprite_batches[slot] =
                Some(GlSpriteBatch::new(&self.gl, quad, cap, &mut self.state)?);
        }
        let batch = self.sprite_batches[slot]
            .as_mut()
            .expect("sprite batch initialized");
        Self::upload_overlay_vbo_bytes(
            &self.gl,
            &batch.vbo,
            &mut batch.capacity,
            sprite_count,
            size_of::<SpriteInstance>(),
            &data,
        );
        batch.count = usize_i32(sprite_count);
        batch.texture = texture;
        batch.cpu_data = data;
        Ok(())
    }

    /// Upload a native GPU instanced textured billboard sprite batch from a JS
    /// `Float32Array` (`12` floats per sprite `[x, y, z, size, r, g, b, a, u0, v0, u1, v1]`).
    pub fn set_sprite_batch_f32(
        &mut self,
        slot: usize,
        sprites: &js_sys::Float32Array,
        texture: Option<usize>,
    ) -> Result<()> {
        self.set_sprite_batch_vec(slot, sprites.to_vec(), texture)
    }

    /// Destroy all native GPU billboard sprite batches and release their buffers.
    #[inline(never)]
    pub fn clear_sprite_batches(&mut self) {
        self.state.unbind_vao(&self.gl);
        for batch in self.sprite_batches.drain(..).flatten() {
            batch.destroy(&self.gl);
        }
    }

    /// Append a new RGBA8 texture with sampler metadata to the resident scene and return its index.
    pub fn add_texture(&mut self, texture: Texture, sampler: TextureSampler) -> Result<usize> {
        self.add_typed_texture(
            texture.width,
            texture.height,
            TextureFormat2D::Rgba8,
            texture.rgba,
            sampler,
        )
    }

    /// Decode a Khronos `KTX2` texture buffer, register it on the resident scene, and upload it
    /// to WebGL 2 via native GPU block compression when supported (falling back transparently to
    /// `RGBA8` otherwise). Returns the new scene texture ID.
    ///
    /// # Errors
    /// Rejects malformed or unsupported `KTX2` payloads, oversized dimensions, or WebGL texture
    /// upload failures.
    #[cfg(any(feature = "glb-parse", feature = "ktx2-transcode", feature = "extras"))]
    #[allow(dead_code)]
    pub fn upload_ktx2(&mut self, bytes: &[u8]) -> Result<usize> {
        let dec = crate::ktx2::decode_ktx2_lazy(bytes)?;
        check_size(
            self.max_texture_size,
            [dec.texture.width, dec.texture.height],
        )?;
        let srgb = dec.texture.srgb;
        let tex_id = self
            .content
            .scene
            .push_compressed_texture(dec.texture, dec.fallback_rgba)?;
        let _ = self
            .content
            .scene
            .set_texture_sampler(tex_id, TextureSampler::linear_mipmapped());
        self.content
            .surfaces
            .textures
            .resize_with(self.content.scene.textures.len(), TextureSlot::default);
        if let Err(err) = self.content.surfaces.ensure_texture(
            &self.gl,
            &self.content.scene,
            &[],
            tex_id,
            srgb,
            &mut self.state,
        ) {
            self.content.scene.textures.pop();
            self.content.scene.compressed_textures.pop();
            self.content.surfaces.textures.pop();
            return Err(err);
        }
        self.content.previous = None;
        Ok(tex_id)
    }

    /// Return the optimal KTX2 Worker transcode target specification (`"caps:<bitmask>"`) matching
    /// this WebGL 2 context's hardware compressed-texture extensions so Web Workers can transcode
    /// Basis Universal payloads off the main thread before [`Self::upload_pretranscoded_ktx2`].
    #[must_use]
    #[allow(dead_code)]
    pub fn supported_ktx2_target(&self) -> String {
        let mut mask = 0u32;
        if self.compressed_caps.bptc {
            mask |= 1;
        }
        if self.compressed_caps.s3tc {
            mask |= 2;
        }
        if self.compressed_caps.s3tc_srgb {
            mask |= 4;
        }
        if self.compressed_caps.etc {
            mask |= 8;
        }
        let mut s = String::with_capacity(8);
        s.push_str("caps:");
        if mask >= 10 {
            s.push(char::from(b'0' + u8::try_from(mask / 10).unwrap_or(0)));
        }
        s.push(char::from(b'0' + u8::try_from(mask % 10).unwrap_or(0)));
        s
    }

    /// Upload a Worker-pretranscoded `KTXP` texture buffer directly into VRAM with zero main-thread
    /// Zstd/UASTC/ETC1S transcoding and optional custom `TextureSampler` (mipmaps/wrap/anisotropy).
    #[allow(dead_code)]
    pub fn upload_pretranscoded_ktx2_with_sampler(
        &mut self,
        packed: &[u8],
        sampler: TextureSampler,
    ) -> Result<usize> {
        let ct = crate::ktx2::unpack_pretranscoded_ktx2(packed)?;
        self.add_compressed_texture(ct, sampler)
    }

    #[allow(dead_code)]
    pub fn upload_pretranscoded_ktx2(&mut self, packed: &[u8]) -> Result<usize> {
        self.upload_pretranscoded_ktx2_with_sampler(packed, TextureSampler::linear_mipmapped())
    }

    /// Append a compressed GPU texture + sampler to the resident scene and upload it to VRAM.
    #[allow(dead_code)]
    pub(crate) fn add_compressed_texture(
        &mut self,
        ct: crate::CompressedTexture,
        sampler: TextureSampler,
    ) -> Result<usize> {
        check_size(self.max_texture_size, [ct.width, ct.height])?;
        let srgb = ct.srgb && !sampler.linear;
        let tex_id = self.content.scene.push_compressed_texture(ct, Vec::new())?;
        if sampler != TextureSampler::default() || !self.content.scene.texture_samplers.is_empty() {
            self.content
                .scene
                .texture_samplers
                .resize(tex_id, TextureSampler::default());
            self.content.scene.texture_samplers.push(sampler);
        }
        self.content
            .surfaces
            .textures
            .resize_with(self.content.scene.textures.len(), TextureSlot::default);
        if let Err(err) = self.content.surfaces.ensure_texture(
            &self.gl,
            &self.content.scene,
            &[],
            tex_id,
            srgb,
            &mut self.state,
        ) {
            self.content.scene.textures.pop();
            self.content.scene.compressed_textures.pop();
            if self.content.scene.texture_samplers.len() > tex_id {
                self.content.scene.texture_samplers.pop();
            }
            self.content.surfaces.textures.pop();
            return Err(err);
        }
        self.content.previous = None;
        Ok(tex_id)
    }

    /// Append a typed 2D `DataTexture` (`Rgba8`, `Rgba32f`, `Rgba16f`, `R8`, `Rg8`) to the resident
    /// scene and immediately upload it to GPU memory.
    #[allow(dead_code)]
    pub fn add_typed_texture(
        &mut self,
        width: u32,
        height: u32,
        format: TextureFormat2D,
        data: Vec<u8>,
        sampler: TextureSampler,
    ) -> Result<usize> {
        crate::scene::check(
            (1..=4096).contains(&width) && (1..=4096).contains(&height),
            "invalid texture dimensions",
        )?;
        let expected = usize::try_from(
            u64::from(width) * u64::from(height) * (format.bytes_per_pixel() as u64),
        )
        .map_err(|_| anyhow!("texture size overflow"))?;
        crate::scene::check(data.len() == expected, "invalid typed texture byte length")?;
        let tex_id = self.content.scene.textures.len();
        self.content.scene.textures.push(Texture {
            width,
            height,
            rgba: data,
        });
        if sampler != TextureSampler::default() || !self.content.scene.texture_samplers.is_empty() {
            self.content
                .scene
                .texture_samplers
                .resize(tex_id, TextureSampler::default());
            self.content.scene.texture_samplers.push(sampler);
        }
        if format != TextureFormat2D::Rgba8 || !self.content.scene.texture_formats.is_empty() {
            self.content
                .scene
                .texture_formats
                .resize(tex_id, TextureFormat2D::Rgba8);
            self.content.scene.texture_formats.push(format);
        }
        self.content
            .surfaces
            .textures
            .resize_with(self.content.scene.textures.len(), TextureSlot::default);
        let srgb = format == TextureFormat2D::Rgba8 && !sampler.is_hdr_rgbm && !sampler.linear;
        if let Err(err) = self.content.surfaces.ensure_texture(
            &self.gl,
            &self.content.scene,
            &[],
            tex_id,
            srgb,
            &mut self.state,
        ) {
            self.content.scene.textures.pop();
            if self.content.scene.texture_samplers.len() > tex_id {
                self.content.scene.texture_samplers.pop();
            }
            if self.content.scene.texture_formats.len() > tex_id {
                self.content.scene.texture_formats.pop();
            }
            self.content.surfaces.textures.pop();
            return Err(err);
        }
        self.content.previous = None;
        Ok(tex_id)
    }

    /// Update an existing 2D `DataTexture` in place with typed bytes (`Rgba8`, `Rgba32f`,
    /// `Rgba16f`, `R8`, `Rg8`) via fast GPU `texSubImage2D` when format and dimensions match.
    #[allow(dead_code)]
    pub fn update_typed_texture(
        &mut self,
        index: usize,
        width: u32,
        height: u32,
        format: TextureFormat2D,
        data: Vec<u8>,
    ) -> Result<()> {
        self.content
            .scene
            .update_typed_texture(index, width, height, format, data)?;
        if let Some(slot) = self.retained_dom_sources.get_mut(index) {
            *slot = None;
        }
        if let Some(slot) = self.retained_bitmaps.get_mut(index)
            && let Some(old_bmp) = slot.take()
        {
            old_bmp.close();
        }
        let sampler = self.content.scene.texture_sampler(index);
        self.content.surfaces.update_typed_texture_gpu(
            &self.gl,
            index,
            width,
            height,
            format,
            &self.content.scene.textures[index].rgba,
            sampler,
            &mut self.state,
        )?;
        self.content.previous = None;
        Ok(())
    }

    /// Zero-copy GPU texture update directly from an `HTMLCanvasElement`, `OffscreenCanvas`,
    /// `ImageBitmap`, or `HTMLImageElement` via `gl.texSubImage2D` / `gl.texImage2D` (zero CPU
    /// `getImageData` readback).
    #[allow(dead_code)]
    pub fn update_texture_from_source(&mut self, index: usize, source: &JsValue) -> Result<()> {
        crate::scene::check(
            index < self.content.scene.textures.len(),
            "unknown texture index",
        )?;
        let sampler = self.content.scene.texture_sampler(index);
        let (_w, _h) = self.content.surfaces.update_texture_from_source_gpu(
            &self.gl,
            index,
            source,
            sampler,
            &mut self.state,
        )?;
        // Keep CPU Texture RGBA dimensions consistent so context-loss recovery never feeds
        // mismatched width*height*4 into texImage2D before re-uploading retained_dom_sources.
        if let Some(tex) = self.content.scene.textures.get_mut(index) {
            let expected = (tex.width as usize)
                .saturating_mul(tex.height as usize)
                .saturating_mul(4);
            if tex.rgba.len() != expected {
                tex.width = 1;
                tex.height = 1;
                tex.rgba = vec![255, 255, 255, 255];
            }
        }
        if self.retained_dom_sources.len() <= index {
            self.retained_dom_sources.resize(index + 1, None);
        }
        self.retained_dom_sources[index] = Some(source.clone());
        if let Some(slot) = self.retained_bitmaps.get_mut(index)
            && let Some(old_bmp) = slot.take()
        {
            old_bmp.close();
        }
        self.content.previous = None;
        Ok(())
    }

    /// Update an existing scene texture in place via fast GPU `texSubImage2D` when dimensions
    /// match (or reallocate when resized), preserving sampler settings and marking the frame dirty.
    pub fn update_texture(
        &mut self,
        index: usize,
        width: u32,
        height: u32,
        rgba: Vec<u8>,
    ) -> Result<()> {
        self.update_typed_texture(index, width, height, TextureFormat2D::Rgba8, rgba)
    }

    /// Upload a GPU-instanced 32-byte billboard particle batch for `slot` with zero CPU quad expansion.
    #[cfg(feature = "extras")]
    pub fn set_particle_batch(
        &mut self,
        slot: usize,
        instances: &[ParticleInstance],
        additive: bool,
    ) -> Result<()> {
        crate::scene::check(slot < MAX_PARTICLE_SLOTS, "particle slot out of range")?;
        crate::scene::check(
            instances.len() <= MAX_PARTICLE_INSTANCES,
            "too many particle instances",
        )?;
        if instances.is_empty() {
            if let Some(Some(batch)) = self.particle_batches.get_mut(slot) {
                batch.count = 0;
                batch.additive = additive;
            }
            return Ok(());
        }
        if self.particle_quad.is_none() {
            self.particle_quad = Some(GlParticleQuad::new(&self.gl, &mut self.state)?);
        }
        if self.particle_batches.len() <= slot {
            self.particle_batches.resize_with(slot + 1, || None);
        }
        if self.particle_batches[slot].is_none() {
            let quad = self
                .particle_quad
                .as_ref()
                .expect("particle quad initialized");
            let cap = instances.len().next_power_of_two().max(256);
            self.particle_batches[slot] =
                Some(GlParticleBatch::new(&self.gl, quad, cap, &mut self.state)?);
        }
        let batch = self.particle_batches[slot]
            .as_mut()
            .expect("particle batch initialized");
        self.gl.bind_buffer(GL::ARRAY_BUFFER, Some(&batch.vbo));
        if instances.len() > batch.capacity {
            let new_cap = instances.len().next_power_of_two().max(256);
            self.gl.buffer_data_with_i32(
                GL::ARRAY_BUFFER,
                usize_i32(new_cap * size_of::<ParticleInstance>()),
                GL::STREAM_DRAW,
            );
            batch.capacity = new_cap;
        }
        self.gl.buffer_sub_data_with_i32_and_u8_array(
            GL::ARRAY_BUFFER,
            0,
            bytemuck::cast_slice(instances),
        );
        batch.count = usize_i32(instances.len());
        batch.additive = additive;
        Ok(())
    }

    /// Destroy all GPU particle instance batches and release their buffers.
    #[cfg(feature = "extras")]
    pub fn clear_particle_batches(&mut self) {
        self.state.unbind_vao(&self.gl);
        for batch in self.particle_batches.drain(..).flatten() {
            batch.destroy(&self.gl);
        }
    }

    /// Update scene lighting, analytic IBL, fog, sky, bloom, and tonemapping with zero
    /// shader recompilation.
    #[inline(never)]
    pub fn set_environment(&mut self, env: EnvironmentConfig) -> Result<()> {
        env.validate()?;
        if let Some(tex_idx) = env.hdr_env_texture {
            crate::scene::check(
                tex_idx < self.content.scene.textures.len(),
                "invalid hdr_env_texture index",
            )?;
        }
        if let Some(mat_idx) = env.override_material {
            crate::scene::check(
                mat_idx < self.content.scene.materials.len(),
                "invalid override_material index",
            )?;
        }
        let old_mask = self.content.scene.environment.active_layer_mask;
        let old_override = self.content.scene.environment.override_material;
        let need_plan_rebuild = (old_mask != u32::MAX) != (env.active_layer_mask != u32::MAX)
            || old_override != env.override_material;
        let want_pmrem_bake = env.pmrem_bake;
        let pmrem_tex_idx = env.hdr_env_texture;
        self.content.scene.environment = env;
        if need_plan_rebuild {
            self.rebuild_plan_preserving_bounds()?;
        }
        if want_pmrem_bake {
            let hdr = if let Some(idx) = pmrem_tex_idx {
                HdrImage::from_scene_texture(&self.content.scene, idx)
            } else {
                generate_studio_hdr(64, 32)
            };
            let prefilter = hdr.build_pmrem_atlas(64, 32, PMREM_MIPS);
            self.set_ibl_prefilter(prefilter)?;
        }
        self.sync_environment_gpu()?;
        self.content.previous = None;
        Ok(())
    }

    #[inline(never)]
    fn commit_env_patch(&mut self, need_plan_rebuild: bool, sync_gpu: bool) -> Result<()> {
        if sync_gpu {
            self.content.scene.environment.validate()?;
        }
        if need_plan_rebuild {
            self.rebuild_plan_preserving_bounds()?;
        }
        if sync_gpu {
            self.sync_environment_gpu()?;
        }
        self.content.previous = None;
        Ok(())
    }

    #[allow(dead_code)]
    pub fn set_active_layer_mask(&mut self, mask: u32) -> Result<()> {
        let old = self.content.scene.environment.active_layer_mask;
        if old == mask {
            return Ok(());
        }
        self.content.scene.environment.active_layer_mask = mask;
        self.commit_env_patch((old != u32::MAX) != (mask != u32::MAX), false)
    }

    #[allow(dead_code)]
    pub fn set_override_material(&mut self, mat_idx: Option<usize>) -> Result<()> {
        if let Some(i) = mat_idx {
            crate::scene::check(
                i < self.content.scene.materials.len(),
                "invalid override_material index",
            )?;
        }
        let old = self.content.scene.environment.override_material;
        if old == mat_idx {
            return Ok(());
        }
        self.content.scene.environment.override_material = mat_idx;
        self.commit_env_patch(true, false)
    }

    #[allow(dead_code)]
    pub fn set_shadow_config(
        &mut self,
        auto_update: Option<bool>,
        needs_update: Option<bool>,
        clear_bounds: bool,
        bounds: Option<[f32; 6]>,
        cascades: Option<u8>,
    ) -> Result<()> {
        let env = &mut self.content.scene.environment;
        if let Some(v) = auto_update {
            env.shadow_auto_update = v;
        }
        if let Some(v) = needs_update {
            env.shadow_needs_update = v;
        }
        if clear_bounds {
            env.shadow_bounds = None;
        } else if let Some(b) = bounds {
            env.shadow_bounds = Some(b);
        }
        if let Some(c) = cascades {
            env.shadow_cascades = c;
        }
        self.commit_env_patch(false, true)
    }

    /// Update positions of active scene lights directly from a flat `Float32Array`
    /// (`[x0, y0, z0, x1, y1, z1, ...]`) uploading only row 0 of `u_light_tex` with zero JSON.
    pub fn set_light_positions_f32(&mut self, positions: &Float32Array) -> Result<()> {
        let flat_len = positions.length() as usize;
        crate::scene::check(
            flat_len.is_multiple_of(3),
            "light positions length must be a multiple of 3",
        )?;
        let count = flat_len / 3;
        let active = self
            .content
            .scene
            .environment
            .lights
            .len()
            .min(MAX_SCENE_LIGHTS);
        crate::scene::check(
            count <= active,
            "light positions count exceeds active lights",
        )?;
        if count == 0 {
            return Ok(());
        }
        if self.light_pos_staging.len() < flat_len {
            self.light_pos_staging.resize(flat_len, 0.0);
        }
        let src = &mut self.light_pos_staging[..flat_len];
        positions.copy_to(src);
        crate::scene::check(
            src.iter().all(|v| v.is_finite()),
            "non-finite light position",
        )?;
        let lights = &mut self.content.scene.environment.lights;
        let mut changed = false;
        for (i, chunk) in src.chunks_exact(3).enumerate() {
            let p = [chunk[0], chunk[1], chunk[2]];
            if lights[i].position.map(f32::to_bits) != p.map(f32::to_bits) {
                lights[i].position = p;
                let base = i * 4;
                self.light_staging[base] = p[0];
                self.light_staging[base + 1] = p[1];
                self.light_staging[base + 2] = p[2];
                changed = true;
            }
        }
        if !changed {
            return Ok(());
        }
        let row_floats = count * 4;
        let row_view = self.light_f32.subarray(0, usize_u32(row_floats));
        row_view.copy_from(&self.light_staging[..row_floats]);
        self.state.bind_texture(
            &self.gl,
            UNIT_LIGHT_TEX,
            self.light_data_tex.1,
            Some(&self.light_data_tex.0),
        );
        self.state.activate_unit(&self.gl, UNIT_LIGHT_TEX);
        self.gl
            .tex_sub_image_2d_with_i32_and_i32_and_u32_and_type_and_opt_array_buffer_view(
                GL::TEXTURE_2D,
                0,
                0,
                0,
                usize_i32(count),
                1,
                GL::RGBA,
                GL::FLOAT,
                Some(row_view.as_ref()),
            )
            .map_err(|err| js_err("light position row upload failed", err))?;
        self.last_light_data[..row_floats].copy_from_slice(&self.light_staging[..row_floats]);
        self.last_tile_key = None;
        #[cfg(feature = "extras")]
        if let Some(pt_idx) = self.content.scene.environment.point_shadow_index
            && usize::try_from(pt_idx).is_ok_and(|i| i < count)
        {
            self.upload_lights_ubo();
        }
        self.content.previous = None;
        Ok(())
    }

    pub fn load(&mut self, scene: Scene) -> Result<()> {
        let can_half_mip = self.has_float_rt || self.has_half_float_rt;
        let replacement = Resident::new(
            &self.gl,
            scene,
            &[],
            self.max_texture_size,
            self.has_float_linear,
            can_half_mip,
            self.max_aniso,
            self.compressed_caps,
            &mut self.state,
        )?;
        let mut old = std::mem::replace(&mut self.content, replacement);
        old.destroy(&self.gl);
        for bmp in self.retained_bitmaps.drain(..).flatten() {
            bmp.close();
        }
        self.retained_dom_sources.clear();
        if self
            .ibl_prefilter
            .as_ref()
            .is_some_and(|p| p.source_env_tex.is_some())
            && let Some(pref) = self.ibl_prefilter.take()
        {
            self.retained_ibl_prefilter = None;
            self.state.unbind_texture_tag(&self.gl, pref.pmrem_tex.1);
            pref.destroy(&self.gl);
        }
        self.state.invalidate_scene_bindings();
        self.sync_environment_gpu()?;
        Ok(())
    }

    #[allow(clippy::too_many_lines)]
    #[inline(never)]
    pub fn mount(&mut self, mut world: crate::World) -> Result<()> {
        let bitmaps = world.take_bitmaps();
        let (scene, actors) = world.into_parts();
        let mut deferred = vec![false; scene.geometries.len()];
        for actor in &actors {
            if let Some(rig) = actor.rig.as_ref().filter(|r| r.gpu_compatible()) {
                for (local_geom, _, _, _) in rig.gpu_bindings() {
                    let idx = actor.geometry.start + local_geom;
                    if let Some(slot) = deferred.get_mut(idx) {
                        *slot = true;
                    }
                }
            }
        }
        let mut clone_geom_source: Vec<Option<usize>> = vec![None; scene.geometries.len()];
        for actor in &actors {
            if let Some(tmpl_id) = actor.cloned_from
                && let Some(tmpl) = actors.get(tmpl_id)
                && tmpl.geometry.len() == actor.geometry.len()
            {
                for local_idx in 0..actor.geometry.len() {
                    let dst_g = actor.geometry.start + local_idx;
                    let src_g = tmpl.geometry.start + local_idx;
                    if dst_g < clone_geom_source.len() && src_g < dst_g {
                        clone_geom_source[dst_g] = Some(src_g);
                    }
                }
            }
        }
        let can_half_mip = self.has_float_rt || self.has_half_float_rt;
        let mut scene_slot = scene;
        let built = Resident::new_validated(
            &self.gl,
            &mut scene_slot,
            &deferred,
            &clone_geom_source,
            &bitmaps,
            self.max_texture_size,
            self.has_float_linear,
            can_half_mip,
            self.max_aniso,
            self.compressed_caps,
            &mut self.state,
        );
        let mut replacement = match built {
            Ok(r) => r,
            Err(err) => {
                for bmp in bitmaps.into_iter().flatten() {
                    bmp.close();
                }
                return Err(err);
            }
        };
        let mut skins = match GlSkins::new(
            &self.gl,
            &actors,
            &mut replacement.meshes,
            &replacement.scene,
            &mut replacement.plan,
            #[cfg(feature = "extras")]
            self.is_software_gl,
            #[cfg(not(feature = "extras"))]
            false,
            &mut self.state,
        ) {
            Ok(skins) => skins,
            Err(err) => {
                replacement.destroy(&self.gl);
                return Err(err);
            }
        };
        if let Err(err) = rebuild_deferred_morphs(
            &self.gl,
            &mut replacement,
            &mut skins,
            &clone_geom_source,
            self.max_texture_size,
            &mut self.state,
        ) {
            skins.destroy(&self.gl);
            replacement.destroy(&self.gl);
            return Err(err);
        }
        replacement.actors = actors;
        replacement.skins = skins;
        let mut old = std::mem::replace(&mut self.content, replacement);
        old.destroy(&self.gl);
        for bmp in self.retained_bitmaps.drain(..).flatten() {
            bmp.close();
        }
        self.retained_bitmaps = bitmaps;
        self.retained_dom_sources.clear();
        if self
            .ibl_prefilter
            .as_ref()
            .is_some_and(|p| p.source_env_tex.is_some())
            && let Some(pref) = self.ibl_prefilter.take()
        {
            self.retained_ibl_prefilter = None;
            self.state.unbind_texture_tag(&self.gl, pref.pmrem_tex.1);
            pref.destroy(&self.gl);
        }
        self.state.invalidate_scene_bindings();
        self.sync_environment_gpu()?;
        Ok(())
    }

    pub fn move_actor(&mut self, id: usize, root: Mat4) -> Result<()> {
        let c = &mut self.content;
        c.plan.sync_single_models_to_scene(&mut c.scene);
        c.actors
            .get_mut(id)
            .context("unknown actor")?
            .place(&mut c.scene, root)?;
        let placement = c.actors[id].placement();
        for sidecar in &c.skins.sidecars {
            if sidecar.active
                && sidecar.actor == id
                && sidecar.follow_actor
                && let Some(inst) = c.scene.instances.get_mut(sidecar.instance_idx)
            {
                inst.transform = placement;
            }
        }
        Self::sync_bone_attachments(c, Some(id));
        c.plan.refresh_bounds_fast(&c.scene);
        c.invalidate_models_vbo();
        c.previous = None;
        Ok(())
    }

    pub fn pose_actor(&mut self, id: usize, rotations: &[f32]) -> Result<()> {
        let c = &mut self.content;
        c.plan.sync_single_models_to_scene(&mut c.scene);
        let actor = c.actors.get_mut(id).context("unknown actor")?;
        if c.skins.active(id) {
            actor.stage_pose_gpu(&mut c.scene, rotations)?;
            c.previous = None;
            return Ok(());
        }
        actor.pose(&mut c.scene, rotations)?;
        c.skins
            .refresh_sidecars_for_actor(&c.actors[id], id, &c.morphs, &mut c.plan);
        c.previous = None;
        let actor = &c.actors[id];
        let offset = actor.geometry.start;
        for local_geom in actor
            .rig
            .as_ref()
            .context("missing rig")?
            .skinned_geometries()
        {
            let index = local_geom + offset;
            let mesh_data = &c.scene.geometries[index];
            if let Some(vbo) = &c.meshes[index].vbo {
                self.gl.bind_buffer(GL::ARRAY_BUFFER, Some(vbo));
                self.gl.buffer_sub_data_with_i32_and_u8_array(
                    GL::ARRAY_BUFFER,
                    0,
                    bytemuck::cast_slice(&mesh_data.vertices),
                );
            }
            c.meshes[index].has_normals = all_have_normals(&mesh_data.vertices);
            let morph = c.morphs.get(index).and_then(Option::as_ref);
            c.plan
                .update_bound(index, inflate_bound_for_morph(mesh_data.bounds(), morph));
        }
        Ok(())
    }

    #[inline(never)]
    pub fn resize(&mut self, size: [u32; 2]) -> Result<()> {
        check_size(self.max_texture_size, size)?;
        if self.is_context_lost() {
            self.size = size;
            return Ok(());
        }
        if size != self.size {
            self.state.bind_texture(&self.gl, UNIT_SCENE, 0, None);
            self.state.bind_texture(&self.gl, UNIT_BLOOM, 0, None);
            self.state.bind_texture(&self.gl, UNIT_DEPTH, 0, None);
            #[cfg(feature = "extras")]
            if let Some(old_bloom) = self.bloom.take() {
                old_bloom.destroy(&self.gl);
            }
            self.destroy_refraction();
            #[cfg(feature = "extras")]
            if let Some(old_wboit) = self.wboit.take() {
                old_wboit.destroy(&self.gl);
            }
            if self.targets.is_some() {
                let need_pro = self.needs_finish_pro();
                let want_hdr = (self.has_float_rt || self.has_half_float_rt) && need_pro;
                let mut replacement = GlTargets::new(
                    &self.gl,
                    size,
                    self.samples,
                    want_hdr,
                    need_pro,
                    &mut self.state,
                )?;
                if self.needs_depth_resolve() {
                    replacement.ensure_depth(&self.gl, size, &mut self.state)?;
                }
                if let Some(old) = self.targets.replace(replacement) {
                    old.destroy(&self.gl);
                }
            }
            self.size = size;
            self.state
                .cmd
                .viewport(0, 0, gl_i32(size[0]), gl_i32(size[1]));
            self.state.flush();
            let mut auto_resizes = Vec::new();
            for (rt_id, slot) in self.render_targets.iter().enumerate() {
                if let Some(rt) = slot
                    && rt.desc.auto_resize
                {
                    let pct = u32::from(if rt.desc.scale_percent == 0 {
                        100
                    } else {
                        rt.desc.scale_percent.clamp(1, 200)
                    });
                    let rw = (size[0].saturating_mul(pct) / 100).max(1);
                    let rh = (size[1].saturating_mul(pct) / 100).max(1);
                    if [rw, rh] != rt.size {
                        auto_resizes.push((rt_id, rw, rh));
                    }
                }
            }
            for (rt_id, rw, rh) in auto_resizes {
                self.resize_render_target(rt_id, rw, rh)?;
            }
            self.content.previous = None;
        }
        Ok(())
    }

    fn rebuild_plan_preserving_bounds(&mut self) -> Result<()> {
        let c = &mut self.content;
        c.plan.sync_single_models_to_scene(&mut c.scene);
        let bounds = c.scene.geometries.iter().map(Geometry::bounds).collect();
        c.plan = Plan::new(&c.scene, bounds);
        c.invalidate_models_vbo();
        for (actor_id, actor) in c.actors.iter().enumerate() {
            c.skins
                .refresh_bounds_for_actor(actor, actor_id, &c.morphs, &mut c.plan);
        }
        c.skins
            .refresh_sidecar_and_standalone_bounds(&c.morphs, &mut c.plan);
        for (geom_idx, morph) in c.morphs.iter().enumerate() {
            if morph.is_some() && c.skins.streams.get(geom_idx).is_none_or(Option::is_none) {
                let base_b = c.scene.geometries[geom_idx].bounds();
                c.plan
                    .update_bound(geom_idx, inflate_bound_for_morph(base_b, morph.as_ref()));
            }
        }
        c.rebuild_mega_batches(&self.gl, self.max_texture_size, &mut self.state)?;
        Ok(())
    }

    pub fn set_material(&mut self, index: usize, material: Material) -> Result<()> {
        let c = &mut self.content;
        crate::scene::check(index < c.scene.materials.len(), "material out of range")?;
        material.validate(c.scene.textures.len())?;
        let old = &c.scene.materials[index];
        let plan_changed = material.is_blended() != old.is_blended()
            || (material.transmission > 0.01) != (old.transmission > 0.01)
            || material.unlit != old.unlit
            || material.effective_cull_mode() != old.effective_cull_mode()
            || (material.alpha_cutoff > 0.0) != (old.alpha_cutoff > 0.0)
            || material.render_order != old.render_order
            || material.custom_shader != old.custom_shader
            || material.raw_shader != old.raw_shader
            || material.has_custom_pipeline_state() != old.has_custom_pipeline_state();
        c.surfaces
            .update_material(&self.gl, &c.scene, index, &material, &mut self.state)?;
        c.scene.materials[index] = material;
        c.expression_material_rest.remove(&index);
        c.previous = None;
        if plan_changed {
            self.rebuild_plan_preserving_bounds()?;
        }
        Ok(())
    }

    #[inline(never)]
    pub fn set_transforms(&mut self, matrices: &[f32]) -> Result<()> {
        let c = &mut self.content;
        crate::scene::check(
            matrices.len() == c.scene.instances.len() * 16,
            "invalid matrix count",
        )?;
        let raw_mats: &[[f32; 16]] = bytemuck::cast_slice(matrices);
        if c.plan.single_opaque_info().is_some() {
            let changed = c.plan.update_single_models_validated(raw_mats)?;
            #[cfg(feature = "extras")]
            {
                c.animation = None;
            }
            if changed {
                c.previous = None;
                c.skins.independent = true;
                c.invalidate_models_vbo();
            }
            return Ok(());
        }
        let mut first_diff = None;
        for (idx, (instance, raw)) in c.scene.instances.iter().zip(raw_mats).enumerate() {
            if bytemuck::bytes_of(&instance.transform) != bytemuck::bytes_of(raw) {
                first_diff = Some(idx);
                break;
            }
        }
        let Some(start) = first_diff else {
            #[cfg(feature = "extras")]
            {
                c.animation = None;
            }
            return Ok(());
        };
        let mut all_front = start == 0;
        for raw in &raw_mats[start..] {
            let (valid, front) = fast_affine_raw(raw);
            crate::scene::check(valid, "invalid matrix stream")?;
            all_front &= front;
        }
        #[cfg(feature = "extras")]
        {
            c.animation = None;
        }
        c.previous = None;
        c.skins.independent = true;
        #[cfg(feature = "extras")]
        let has_mega = !c.mega_batches.is_empty();
        #[cfg(feature = "extras")]
        let mut mega_ranges: Vec<Option<(usize, usize)>> = if has_mega {
            vec![None; c.mega_batches.len()]
        } else {
            Vec::new()
        };
        for (offset, (instance, raw)) in c.scene.instances[start..]
            .iter_mut()
            .zip(&raw_mats[start..])
            .enumerate()
        {
            #[cfg(feature = "extras")]
            let inst_idx = start + offset;
            #[cfg(not(feature = "extras"))]
            let _ = offset;
            if bytemuck::bytes_of(&instance.transform) == bytemuck::bytes_of(raw) {
                continue;
            }
            let mat = Mat4::from_cols_array(raw);
            instance.transform = mat;
            #[cfg(feature = "extras")]
            if has_mega
                && let Some((group_idx, row)) = c.instance_mega_map.get(inst_idx).copied().flatten()
            {
                let (pose, _) = Pose::from_lit_with_front(mat);
                let mb = &mut c.mega_batches[group_idx];
                let off = row * 7;
                mb.mat_staging[off..off + 4].copy_from_slice(&pose.model);
                mb.mat_staging[off + 4..off + 7].copy_from_slice(&pose.normal);
                let entry = &mut mega_ranges[group_idx];
                *entry = Some(match *entry {
                    Some((lo, hi)) => (lo.min(row), hi.max(row)),
                    None => (row, row),
                });
            }
        }
        #[cfg(feature = "extras")]
        for (group_idx, range) in mega_ranges.into_iter().enumerate() {
            if let Some((lo, hi)) = range {
                c.mega_batches[group_idx].upload_row_range(&self.gl, lo, hi, &mut self.state)?;
            }
        }
        let front_hint = (start == 0).then_some(all_front);
        c.plan.refresh_bounds_fast_with_front(&c.scene, front_hint);
        Ok(())
    }

    pub(crate) fn single_models_staging_mut(&mut self, count: usize) -> Option<&mut [f32]> {
        self.content.plan.single_models_staging_mut(count)
    }

    #[inline(never)]
    pub(crate) fn commit_single_models_in_place(&mut self, count: usize) -> Result<()> {
        let c = &mut self.content;
        let changed = c.plan.update_single_models_in_place(count)?;
        #[cfg(feature = "extras")]
        {
            c.animation = None;
        }
        if changed {
            c.previous = None;
            c.skins.independent = true;
            c.invalidate_models_vbo();
        }
        Ok(())
    }

    pub(crate) fn single_trs_staging_mut(&mut self, count: usize) -> Option<&mut [f32]> {
        self.content.plan.single_trs_staging_mut(count)
    }

    #[inline(never)]
    pub(crate) fn commit_single_trs_in_place(&mut self, count: usize) -> Result<()> {
        let c = &mut self.content;
        let changed = c.plan.update_single_models_from_trs(count)?;
        #[cfg(feature = "extras")]
        {
            c.animation = None;
        }
        if changed {
            c.previous = None;
            c.skins.independent = true;
            c.invalidate_models_vbo();
        }
        Ok(())
    }

    #[cfg(feature = "extras")]
    fn upload_geometry_after_cpu_edit(&mut self, geom: usize) -> Result<()> {
        let c = &mut self.content;
        let geometry = &c.scene.geometries[geom];
        let mesh = &mut c.meshes[geom];
        mesh.white = all_white(&geometry.vertices);
        mesh.has_normals = all_have_normals(&geometry.vertices);
        if let Some(slot) = c.skins.streams.get_mut(geom)
            && slot.is_some()
        {
            *slot = None;
            if let Some(proj) = c.skins.projected_geoms.get_mut(geom) {
                *proj = false;
            }
        }
        if let Some(vbo) = &mesh.vbo
            && std::rc::Rc::strong_count(vbo) == 1
        {
            self.gl.bind_buffer(GL::ARRAY_BUFFER, Some(vbo));
            self.gl.buffer_sub_data_with_i32_and_u8_array(
                GL::ARRAY_BUFFER,
                0,
                bytemuck::cast_slice(&geometry.vertices),
            );
        } else {
            self.state.unbind_vao(&self.gl);
            mesh.drop_vaos(&self.gl);
            mesh.shared_from = None;
            mesh.vbo = Some(std::rc::Rc::new(create_buffer_data(
                &self.gl,
                GL::ARRAY_BUFFER,
                bytemuck::cast_slice(&geometry.vertices),
                GL::DYNAMIC_DRAW,
            )?));
        }
        if mesh.reordered || mesh.solid_ibo.is_none() {
            self.state.unbind_vao(&self.gl);
            mesh.drop_vaos(&self.gl);
            let ibo = take_or_alloc_solid_ibo(&self.gl, &mut mesh.solid_ibo)?;
            mesh.index_type =
                upload_index_data(&self.gl, &ibo, &geometry.indices, geometry.vertices.len());
            mesh.solid_ibo = Some(ibo);
            #[cfg(feature = "extras")]
            if let Some(wire) = mesh.wire_ibo.take() {
                self.gl.delete_buffer(Some(&wire));
            }
            if mesh.reordered
                && let Some(attrs) = c.scene.geometry_custom_attrs.get(geom)
            {
                for (slot, attr) in attrs.iter().take(MAX_CUSTOM_VERTEX_ATTRS).enumerate() {
                    if attr.divisor == 0
                        && let Some(buf) = &mesh.custom_attr_vbos[slot]
                    {
                        self.gl.bind_buffer(GL::ARRAY_BUFFER, Some(buf));
                        self.gl.buffer_sub_data_with_i32_and_u8_array(
                            GL::ARRAY_BUFFER,
                            0,
                            bytemuck::cast_slice(&attr.data),
                        );
                    }
                }
            }
            mesh.reordered = false;
        }
        c.plan.update_bound(geom, geometry.bounds());
        c.previous = None;
        Ok(())
    }

    /// Update GPU morph target weights for `geom_idx` in O(1) without vertex buffer re-upload.
    ///
    /// # Errors
    /// Rejects non-finite weights or geometries without GPU morph targets.
    #[allow(dead_code)]
    pub fn set_geometry_morph_weights(&mut self, geom_idx: usize, weights: &[f32]) -> Result<()> {
        crate::scene::check(
            self.content
                .morphs
                .get(geom_idx)
                .is_some_and(Option::is_some),
            "geometry has no GPU morph targets",
        )?;
        self.content.scene.set_morph_weights(geom_idx, weights)?;
        let morph = self.content.morphs[geom_idx]
            .as_mut()
            .expect("GPU morph target initialized");
        morph.set_weights(weights);
        let base_b = if let Some(stream) = self
            .content
            .skins
            .streams
            .get(geom_idx)
            .and_then(Option::as_ref)
        {
            animated_bounds(
                &stream.extents,
                self.content.skins.palette_matrices(stream.source),
            )
        } else {
            self.content.scene.geometries[geom_idx].bounds()
        };
        let inflated = inflate_bound_for_morph(base_b, self.content.morphs[geom_idx].as_ref());
        self.content.plan.update_bound(geom_idx, inflated);
        self.content.previous = None;
        Ok(())
    }

    #[inline(never)]
    fn forward_sidecar_named_morphs(
        &mut self,
        sidecar_geoms: &[(usize, Vec<String>)],
        named: &[(String, f32)],
        fallback: Option<&[f32]>,
    ) -> Result<bool> {
        let mut any = false;
        for (sg, s_names) in sidecar_geoms {
            if !self.content.morphs.get(*sg).is_some_and(Option::is_some) {
                continue;
            }
            let target_count = self
                .content
                .scene
                .morph_targets_for(*sg)
                .map_or(s_names.len(), |m| m.target_count);
            if target_count == 0 {
                continue;
            }
            if !s_names.is_empty() && (!named.is_empty() || fallback.is_none()) {
                let mut sw = vec![0.0_f32; target_count];
                for (idx, name) in s_names.iter().enumerate().take(target_count) {
                    if let Some(&(_, val)) = named.iter().find(|(k, _)| k == name) {
                        sw[idx] = val;
                    }
                }
                self.set_geometry_morph_weights(*sg, &sw)?;
                any = true;
            } else if let Some(fb) = fallback {
                self.set_geometry_morph_weights(*sg, fb)?;
                any = true;
            }
        }
        Ok(any)
    }

    /// Set morph target weights unambiguously for one mounted actor (`actor_id`), updating every
    /// morphed geometry owned by that actor without colliding with scene geometry indices.
    /// When GPU morph targets are resident, skips redundant CPU vertex baking completely.
    #[inline(never)]
    pub fn set_actor_morph_weights(&mut self, actor_id: usize, weights: &[f32]) -> Result<()> {
        crate::scene::check(
            weights.iter().all(|w| w.is_finite()),
            "non-finite morph weights",
        )?;
        crate::scene::check(actor_id < self.content.actors.len(), "unknown actor")?;
        let geom_range = self.content.actors[actor_id].geometry.clone();
        let morph_range = self.content.actors[actor_id].morphs.clone();
        let sidecar_geoms = self.content.actors[actor_id].sidecar_morph_geoms.clone();
        let mut named: Vec<(String, f32)> = Vec::new();
        if !sidecar_geoms.is_empty()
            && let Some(rig) = self.content.actors[actor_id].rig.as_ref()
        {
            for names in rig.morph_target_names().values() {
                for (idx, name) in names.iter().enumerate() {
                    if let Some(&val) = weights.get(idx) {
                        if let Some(slot) = named.iter_mut().find(|(k, _)| k == name) {
                            if val.abs() > slot.1.abs() {
                                slot.1 = val;
                            }
                        } else {
                            named.push((name.clone(), val));
                        }
                    }
                }
            }
        }
        let mut any_gpu = false;
        let mut updated_cpu = false;
        if morph_range.is_empty() {
            for geom in geom_range {
                if self.content.morphs.get(geom).is_some_and(Option::is_some) {
                    self.set_geometry_morph_weights(geom, weights)?;
                    any_gpu = true;
                }
            }
        } else {
            for idx in morph_range {
                let geom = self.content.scene.morph_targets[idx].geometry;
                if self.content.morphs.get(geom).is_some_and(Option::is_some) {
                    self.set_geometry_morph_weights(geom, weights)?;
                    any_gpu = true;
                } else {
                    #[cfg(feature = "extras")]
                    {
                        self.content.scene.apply_morph_weights(idx, weights)?;
                        self.upload_geometry_after_cpu_edit(geom)?;
                        updated_cpu = true;
                    }
                    #[cfg(not(feature = "extras"))]
                    {
                        let _ = (idx, geom, &mut updated_cpu);
                    }
                }
            }
        }
        if self.forward_sidecar_named_morphs(&sidecar_geoms, &named, Some(weights))? {
            any_gpu = true;
        }
        if !any_gpu && !updated_cpu {
            crate::scene::check(weights.is_empty(), "actor has no morph targets")?;
        }
        Ok(())
    }

    pub fn set_morph_weights(&mut self, id: usize, weights: &[f32]) -> Result<()> {
        if let Some(actor) = self.content.actors.get(id) {
            let actor_has_morphs = !actor.morphs.is_empty()
                || actor
                    .geometry
                    .clone()
                    .any(|g| self.content.morphs.get(g).is_some_and(Option::is_some))
                || actor
                    .sidecar_morph_geoms
                    .iter()
                    .any(|&(g, _)| self.content.morphs.get(g).is_some_and(Option::is_some));
            if actor_has_morphs {
                return self.set_actor_morph_weights(id, weights);
            }
        }
        if self.content.morphs.get(id).is_some_and(Option::is_some) {
            return self.set_geometry_morph_weights(id, weights);
        }
        self.set_actor_morph_weights(id, weights)
    }

    #[inline(never)]
    pub fn set_vertices(&mut self, values: &[f32]) -> Result<()> {
        let c = &mut self.content;
        let mut vertices: &[Vertex] =
            bytemuck::try_cast_slice(values).map_err(|_| anyhow!("invalid vertex layout"))?;
        let total: usize = c.scene.geometries.iter().map(|g| g.vertices.len()).sum();
        crate::scene::check(
            vertices.len() == total && values.iter().all(|x| x.is_finite()),
            "invalid vertex stream",
        )?;
        self.state.unbind_vao(&self.gl);
        c.skins.destroy(&self.gl);
        c.skins = GlSkins::default();
        for (geom_idx, (geometry, mesh)) in
            c.scene.geometries.iter_mut().zip(&mut c.meshes).enumerate()
        {
            #[cfg(not(feature = "extras"))]
            let _ = geom_idx;
            let (slice, rest) = vertices.split_at(geometry.vertices.len());
            vertices = rest;
            geometry.vertices.copy_from_slice(slice);
            mesh.white = all_white(slice);
            mesh.has_normals = all_have_normals(slice);
            if let Some(pn_vbo) = mesh.dyn_pn_vbo.take() {
                self.gl.delete_buffer(Some(&pn_vbo));
                mesh.dyn_pn_vbo_id = 0;
                mesh.drop_vaos(&self.gl);
            }
            self.state.flush();
            if let Some(vbo) = &mesh.vbo
                && std::rc::Rc::strong_count(vbo) == 1
            {
                self.gl.bind_buffer(GL::ARRAY_BUFFER, Some(vbo));
                self.gl.buffer_sub_data_with_i32_and_u8_array(
                    GL::ARRAY_BUFFER,
                    0,
                    bytemuck::cast_slice(slice),
                );
            } else {
                mesh.drop_vaos(&self.gl);
                mesh.shared_from = None;
                mesh.vbo = Some(std::rc::Rc::new(create_buffer_data(
                    &self.gl,
                    GL::ARRAY_BUFFER,
                    bytemuck::cast_slice(slice),
                    GL::STATIC_DRAW,
                )?));
            }
            if mesh.is_reordered() || mesh.solid_ibo.is_none() {
                mesh.drop_vaos(&self.gl);
                let ibo = take_or_alloc_solid_ibo(&self.gl, &mut mesh.solid_ibo)?;
                mesh.index_type =
                    upload_index_data(&self.gl, &ibo, &geometry.indices, geometry.vertices.len());
                mesh.solid_ibo = Some(ibo);
                #[cfg(feature = "extras")]
                if let Some(wire) = mesh.wire_ibo.take() {
                    self.gl.delete_buffer(Some(&wire));
                }
                #[cfg(feature = "extras")]
                {
                    if mesh.reordered
                        && let Some(attrs) = c.scene.geometry_custom_attrs.get(geom_idx)
                    {
                        for (slot, attr) in attrs.iter().take(MAX_CUSTOM_VERTEX_ATTRS).enumerate() {
                            if let Some(buf) = &mesh.custom_attr_vbos[slot] {
                                self.gl.bind_buffer(GL::ARRAY_BUFFER, Some(buf));
                                self.gl.buffer_sub_data_with_i32_and_u8_array(
                                    GL::ARRAY_BUFFER,
                                    0,
                                    bytemuck::cast_slice(&attr.data),
                                );
                            }
                        }
                    }
                    mesh.reordered = false;
                }
            }
        }
        c.plan.sync_single_models_to_scene(&mut c.scene);
        c.plan.refresh_bounds(&c.scene);
        #[cfg(feature = "extras")]
        if !c.mega_batches.is_empty() {
            c.rebuild_mega_batches(&self.gl, self.max_texture_size, &mut self.state)?;
        }
        c.invalidate_models_vbo();
        c.previous = None;
        self.state.invalidate_scene_bindings();
        Ok(())
    }

    #[allow(clippy::unused_self)]
    fn clear_mega_batches(&mut self) {
        #[cfg(feature = "extras")]
        {
            let c = &mut self.content;
            if !c.mega_batches.is_empty() || c.plan.has_mega_groups() {
                self.state.unbind_vao(&self.gl);
                for old in c.mega_batches.drain(..) {
                    self.state.unbind_texture_tag(&self.gl, old.mat_tex_tag);
                    old.destroy(&self.gl);
                }
                c.instance_mega_map.clear();
                if c.plan.has_mega_groups() {
                    let exclude_all = vec![true; c.scene.geometries.len()];
                    c.plan.enable_mega_batching(&c.scene, &exclude_all, 4096);
                }
            }
        }
    }

    /// Sub-upload a contiguous slice of vertices into `scene.geometries[geom_idx]` starting at
    /// `vertex_offset` in O(1) without reallocating GPU buffers or disturbing skinning streams.
    ///
    /// # Errors
    /// Rejects out-of-range geometry indices, invalid float layout, out-of-bounds vertex ranges,
    /// non-finite values, or GPU buffer allocation failures.
    #[cfg(feature = "extras")]
    #[allow(dead_code, clippy::too_many_lines)]
    #[inline(never)]
    fn unreorder_mesh_for_streaming(
        gl: &GL,
        state: &mut GlState,
        scene: &Scene,
        mesh: &mut GlMesh,
        geom_idx: usize,
    ) -> Result<()> {
        let geometry = &scene.geometries[geom_idx];
        state.unbind_vao(gl);
        state.flush();
        if let Some(pn_vbo) = mesh.dyn_pn_vbo.take() {
            gl.delete_buffer(Some(&pn_vbo));
            mesh.dyn_pn_vbo_id = 0;
        }
        mesh.drop_vaos(gl);
        if mesh
            .vbo
            .as_ref()
            .is_some_and(|b| std::rc::Rc::strong_count(b) > 1)
        {
            mesh.shared_from = None;
            mesh.vbo = Some(std::rc::Rc::new(create_buffer_data(
                gl,
                GL::ARRAY_BUFFER,
                bytemuck::cast_slice(&geometry.vertices),
                GL::DYNAMIC_DRAW,
            )?));
        } else {
            let vbo = mesh.vbo.as_ref().expect("mesh vbo initialized");
            gl.bind_buffer(GL::ARRAY_BUFFER, Some(vbo));
            gl.buffer_data_with_u8_array(
                GL::ARRAY_BUFFER,
                bytemuck::cast_slice(&geometry.vertices),
                GL::DYNAMIC_DRAW,
            );
        }
        mesh.dynamic_vbo = true;
        let ibo = take_or_alloc_solid_ibo(gl, &mut mesh.solid_ibo)?;
        mesh.index_type = upload_index_data(gl, &ibo, &geometry.indices, geometry.vertices.len());
        mesh.solid_ibo = Some(ibo);
        #[cfg(feature = "extras")]
        if let Some(wire) = mesh.wire_ibo.take() {
            gl.delete_buffer(Some(&wire));
        }
        if let Some(attrs) = scene.geometry_custom_attrs.get(geom_idx) {
            for (slot, attr) in attrs.iter().take(MAX_CUSTOM_VERTEX_ATTRS).enumerate() {
                if attr.divisor == 0
                    && let Some(buf) = &mesh.custom_attr_vbos[slot]
                {
                    gl.bind_buffer(GL::ARRAY_BUFFER, Some(buf));
                    gl.buffer_sub_data_with_i32_and_u8_array(
                        GL::ARRAY_BUFFER,
                        0,
                        bytemuck::cast_slice(&attr.data),
                    );
                }
            }
        }
        mesh.reordered = false;
        Ok(())
    }

    pub fn update_geometry_vertices(
        &mut self,
        geom_idx: usize,
        values: &[f32],
        vertex_offset: usize,
    ) -> Result<()> {
        let (new_bounds, white, has_normals) =
            self.content
                .scene
                .update_geometry_vertices(geom_idx, values, vertex_offset)?;
        #[cfg(feature = "extras")]
        if self.content.mega_batches.iter().any(|mb| {
            mb.instances
                .iter()
                .any(|&i| self.content.scene.instances[i].geometry == geom_idx)
        }) {
            self.clear_mega_batches();
        }
        let c = &mut self.content;
        let geometry = &c.scene.geometries[geom_idx];
        let mesh = &mut c.meshes[geom_idx];
        mesh.white = white;
        mesh.has_normals = has_normals;
        #[cfg(feature = "extras")]
        if !mesh.white
            && let Some(slot) = c.skins.projected_geoms.get_mut(geom_idx)
        {
            *slot = false;
        }
        if mesh.vbo.is_some() {
            self.state.flush();
            #[cfg(feature = "extras")]
            let did_unreorder = if mesh.reordered {
                Self::unreorder_mesh_for_streaming(
                    &self.gl,
                    &mut self.state,
                    &c.scene,
                    mesh,
                    geom_idx,
                )?;
                true
            } else {
                false
            };
            #[cfg(not(feature = "extras"))]
            let did_unreorder = false;
            if !did_unreorder {
                if let Some(pn_vbo) = mesh.dyn_pn_vbo.take() {
                    self.state.unbind_vao(&self.gl);
                    self.state.flush();
                    self.gl.delete_buffer(Some(&pn_vbo));
                    mesh.dyn_pn_vbo_id = 0;
                    mesh.drop_vaos(&self.gl);
                }
                if mesh
                    .vbo
                    .as_ref()
                    .is_some_and(|b| std::rc::Rc::strong_count(b) > 1)
                {
                    self.state.unbind_vao(&self.gl);
                    mesh.drop_vaos(&self.gl);
                    mesh.shared_from = None;
                    mesh.vbo = Some(std::rc::Rc::new(create_buffer_data(
                        &self.gl,
                        GL::ARRAY_BUFFER,
                        bytemuck::cast_slice(&geometry.vertices),
                        GL::DYNAMIC_DRAW,
                    )?));
                    mesh.dynamic_vbo = true;
                } else if !values.is_empty() {
                    let vbo = mesh.vbo.as_ref().expect("mesh vbo initialized");
                    self.gl.bind_buffer(GL::ARRAY_BUFFER, Some(vbo));
                    if mesh.dynamic_vbo {
                        let byte_offset = usize_i32(
                            vertex_offset
                                .checked_mul(size_of::<Vertex>())
                                .context("vertex byte offset overflow")?,
                        );
                        self.gl.buffer_sub_data_with_i32_and_u8_array(
                            GL::ARRAY_BUFFER,
                            byte_offset,
                            bytemuck::cast_slice(values),
                        );
                    } else {
                        self.gl.buffer_data_with_u8_array(
                            GL::ARRAY_BUFFER,
                            bytemuck::cast_slice(&geometry.vertices),
                            GL::DYNAMIC_DRAW,
                        );
                        mesh.dynamic_vbo = true;
                    }
                }
            }
        }
        let morph = c.morphs.get(geom_idx).and_then(Option::as_ref);
        c.plan
            .update_bound(geom_idx, inflate_bound_for_morph(new_bounds, morph));
        c.previous = None;
        Ok(())
    }

    /// Compact 6-float (`24 B/vert`: `[px, py, pz, nx, ny, nz]`) streaming position+normal update
    /// for 120 Hz XPBD cloth/ribbons without touching UVs or vertex colors.
    ///
    /// # Errors
    /// Rejects invalid geometry indices, non-6-multiple payloads, out-of-bounds vertex ranges,
    /// or non-finite values.
    #[allow(dead_code, clippy::too_many_lines)]
    #[inline(never)]
    pub fn update_geometry_pos_normal(
        &mut self,
        geom_idx: usize,
        values: &[f32],
        vertex_offset: usize,
    ) -> Result<()> {
        let (new_bounds, has_normals) =
            self.content
                .scene
                .update_geometry_pos_normal(geom_idx, values, vertex_offset)?;
        let vert_n = values.len() / 6;
        #[cfg(feature = "extras")]
        if self.content.mega_batches.iter().any(|mb| {
            mb.instances
                .iter()
                .any(|&i| self.content.scene.instances[i].geometry == geom_idx)
        }) {
            self.clear_mega_batches();
        }
        let c = &mut self.content;
        let geometry = &c.scene.geometries[geom_idx];
        let mesh = &mut c.meshes[geom_idx];
        mesh.has_normals = has_normals;
        if mesh.vbo.is_some() {
            #[cfg(feature = "extras")]
            let did_unreorder = if mesh.reordered {
                Self::unreorder_mesh_for_streaming(
                    &self.gl,
                    &mut self.state,
                    &c.scene,
                    mesh,
                    geom_idx,
                )?;
                true
            } else {
                false
            };
            #[cfg(not(feature = "extras"))]
            let did_unreorder = false;
            if !did_unreorder && vert_n > 0 {
                // Use a dedicated 24 B/vert split dynamic VBO (`[px, py, pz, nx, ny, nz]`) so
                // 120 Hz cloth uploads half as many bytes as the full 48 B/vert static VBO.
                let total_pn_bytes = geometry
                    .vertices
                    .len()
                    .checked_mul(24)
                    .context("pos+normal buffer size overflow")?;
                if mesh.dyn_pn_vbo.is_none() {
                    self.state.unbind_vao(&self.gl);
                    self.state.flush();
                    let mut init_pn = Vec::with_capacity(geometry.vertices.len() * 6);
                    for v in &geometry.vertices {
                        init_pn.extend_from_slice(&v.position);
                        init_pn.extend_from_slice(&v.normal);
                    }
                    let pn_buf = create_buffer_data(
                        &self.gl,
                        GL::ARRAY_BUFFER,
                        bytemuck::cast_slice(&init_pn),
                        GL::DYNAMIC_DRAW,
                    )?;
                    mesh.drop_vaos(&self.gl);
                    mesh.dyn_pn_vbo_id = self.state.reg_obj(pn_buf.as_ref());
                    mesh.dyn_pn_vbo = Some(pn_buf);
                    mesh.dynamic_vbo = true;
                } else {
                    let byte_offset = usize_u32(
                        vertex_offset
                            .checked_mul(24)
                            .context("vertex byte offset overflow")?,
                    );
                    let data = bytemuck::cast_slice(values);
                    if vertex_offset == 0 && data.len() == total_pn_bytes {
                        self.state.cmd.buffer_orphan_sub_data(
                            GL::ARRAY_BUFFER,
                            mesh.dyn_pn_vbo_id,
                            usize_u32(total_pn_bytes),
                            GL::STREAM_DRAW,
                            0,
                            data,
                        );
                    } else {
                        self.state.cmd.buffer_sub_data(
                            GL::ARRAY_BUFFER,
                            mesh.dyn_pn_vbo_id,
                            byte_offset,
                            data,
                        );
                    }
                }
            }
        }
        let morph = c.morphs.get(geom_idx).and_then(Option::as_ref);
        c.plan
            .update_bound(geom_idx, inflate_bound_for_morph(new_bounds, morph));
        c.previous = None;
        Ok(())
    }

    /// Execute a batch of live O(1) structural [`SceneMutation`] operations without reloading
    /// the scene or disturbing unrelated resident buffers and skins.
    ///
    /// # Errors
    /// Rejects invalid materials, geometries, transforms, instance references, or GPU allocation
    /// failures.
    /// Append a static/dynamic geometry directly from interleaved 12-float vertex and `u32` index
    /// slices with zero JSON serialization overhead.
    ///
    /// # Errors
    /// Rejects invalid vertex layouts, non-finite vertices, invalid triangle counts, or out-of-range indices.
    pub fn add_geometry_raw(&mut self, vertices: &[f32], indices: &[u32]) -> Result<usize> {
        let verts_slice: &[Vertex] =
            bytemuck::try_cast_slice(vertices).map_err(|_| anyhow!("invalid vertex layout"))?;
        crate::scene::check(
            !verts_slice.is_empty() && verts_slice.len() <= 2_000_000,
            "invalid vertex count",
        )?;
        crate::scene::check(vertices.iter().all(|v| v.is_finite()), "non-finite vertex")?;
        crate::scene::check(
            !indices.is_empty() && indices.len() <= 9_000_000 && indices.len().is_multiple_of(3),
            "invalid triangle count",
        )?;
        crate::scene::check(
            indices.iter().all(|&i| (i as usize) < verts_slice.len()),
            "index outside geometry",
        )?;
        let geometry = Geometry {
            vertices: verts_slice.to_vec(),
            indices: indices.to_vec(),
        };
        let bounds = geometry.bounds();
        let mesh = GlMesh::new(&self.gl, &geometry, None, true, &mut self.state)?;
        let c = &mut self.content;
        let geom_id = c.scene.geometries.len();
        c.scene.geometries.push(geometry);
        c.meshes.push(mesh);
        c.morphs.resize_with(geom_id + 1, || None);
        c.skins.ensure_geometry_len(geom_id + 1);
        c.plan.push_geometry_bound(bounds);
        c.previous = None;
        Ok(geom_id)
    }

    #[allow(dead_code, clippy::too_many_lines)]
    #[inline(never)]
    pub fn mutate_scene(&mut self, ops: Vec<SceneMutation>) -> Result<MutationReceipt> {
        let mut receipt = MutationReceipt::default();
        if ops.is_empty() {
            return Ok(receipt);
        }
        self.content
            .plan
            .sync_single_models_to_scene(&mut self.content.scene);
        for op in ops {
            match op {
                SceneMutation::AddMaterial { material } => {
                    material.validate(self.content.scene.textures.len())?;
                    let c = &mut self.content;
                    let gl_mat = c.surfaces.build_material(
                        &self.gl,
                        &c.scene,
                        &material,
                        &[],
                        &mut self.state,
                    )?;
                    let mat_id = c.scene.materials.len();
                    c.scene.materials.push(*material);
                    c.surfaces.materials.push(gl_mat);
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
                    crate::scene::check(
                        self.content.scene.instances.len() < 1_000_000,
                        "too many instances",
                    )?;
                    crate::scene::check(
                        geometry < self.content.scene.geometries.len()
                            && material < self.content.scene.materials.len(),
                        "invalid instance reference",
                    )?;
                    let mat = Mat4::from_cols_array(&transform);
                    crate::scene::check(affine(mat), "singular or invalid transform")?;
                    self.clear_mega_batches();
                    let c = &mut self.content;
                    let inst_id = c.scene.instances.len();
                    c.scene.instances.push(Instance {
                        geometry,
                        material,
                        transform: mat,
                    });
                    if let Some(inst_state) = state {
                        c.scene.set_instance_state(inst_id, inst_state)?;
                    } else if !c.scene.instance_states.is_empty() {
                        c.scene
                            .instance_states
                            .resize(c.scene.instances.len(), InstanceState::default());
                    }
                    c.plan.add_instance(&c.scene, inst_id);
                    if c.skins.streams.get(geometry).is_some_and(Option::is_some) {
                        c.skins.independent = true;
                        #[cfg(feature = "extras")]
                        if let Some(slot) = c.skins.projected_geoms.get_mut(geometry) {
                            *slot = false;
                        }
                    }
                    c.invalidate_models_vbo();
                    receipt.instance_ids.push(inst_id);
                }
                SceneMutation::RemoveInstance { index } => {
                    self.set_instance_visible(index, false)?;
                }
                SceneMutation::SetInstanceMaterial { index, material } => {
                    crate::scene::check(
                        index < self.content.scene.instances.len(),
                        "unknown instance index",
                    )?;
                    crate::scene::check(
                        material < self.content.scene.materials.len(),
                        "material out of range",
                    )?;
                    self.clear_mega_batches();
                    self.content.scene.instances[index].material = material;
                    self.content
                        .plan
                        .reclassify_instance(&self.content.scene, index);
                    self.content.invalidate_models_vbo();
                }
                SceneMutation::SetInstanceVisible { index, visible } => {
                    self.set_instance_visible(index, visible)?;
                }
                SceneMutation::SetInstanceState { index, state } => {
                    self.set_instance_state(index, state)?;
                }
                SceneMutation::SetInstanceRangeVisible {
                    start,
                    count,
                    active_count,
                } => {
                    self.content
                        .scene
                        .set_instance_range_visible(start, count, active_count)?;
                    self.clear_mega_batches();
                    self.content.plan.disable_fast_paths();
                    self.content.invalidate_models_vbo();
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
                    self.set_geometry_draw_range(geometry, start, count)?;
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
                    Self::flush_actor_pose(&mut self.content, actor_id);
                    let actor = self.content.actors.get(actor_id).context("unknown actor")?;
                    receipt.bone_worlds.extend(actor.bone_worlds(&nodes)?);
                }
                SceneMutation::AttachInstanceToBone {
                    instance,
                    actor_id,
                    node,
                    offset,
                } => {
                    crate::scene::check(
                        instance < self.content.scene.instances.len(),
                        "unknown instance index",
                    )?;
                    Self::flush_actor_pose(&mut self.content, actor_id);
                    let bone_mat = self
                        .content
                        .actors
                        .get(actor_id)
                        .context("unknown actor")?
                        .bone_world(node)?;
                    let local_off = offset.map_or(Mat4::IDENTITY, |m| Mat4::from_cols_array(&m));
                    crate::scene::check(affine(local_off), "invalid bone attachment offset")?;
                    self.content
                        .bone_attachments
                        .retain(|ba| ba.instance != instance);
                    self.content.bone_attachments.push(BoneAttachment {
                        instance,
                        actor_id,
                        node,
                        offset: local_off,
                    });
                    self.clear_mega_batches();
                    let world = bone_mat * local_off;
                    if affine(world) {
                        self.content.scene.instances[instance].transform = world;
                        self.content.plan.refresh_bounds_fast(&self.content.scene);
                        self.content.invalidate_models_vbo();
                    }
                }
                SceneMutation::DetachInstanceFromBone { instance } => {
                    self.content
                        .bone_attachments
                        .retain(|ba| ba.instance != instance);
                }
            }
        }
        self.content.previous = None;
        Ok(receipt)
    }

    /// Attach a runtime GPU-skinned mesh onto either an existing actor skeleton
    /// (`spec.actor_id: Some(..)`) or a standalone live bone palette (`spec.actor_id: None`,
    /// updated via [`Self::set_skin_matrices`]).
    ///
    /// # Errors
    /// Rejects invalid geometry/skin buffers, out-of-range material/actor/node/joint indices,
    /// non-affine transforms, or GPU buffer allocation failures.
    #[allow(dead_code, clippy::too_many_lines)]
    #[inline(never)]
    pub fn attach_skinned_mesh(
        &mut self,
        spec: SidecarSkinSpec,
        vertices: &[f32],
        indices: &[u32],
        joints: &[u16],
        weights: &[f32],
    ) -> Result<SidecarSkinReceipt> {
        let SidecarSkinSpec {
            material,
            actor_id,
            skin_id,
            joint_nodes,
            inverse_bind_matrices,
            joint_count,
            transform,
            state,
        } = spec;

        let verts: &[Vertex] =
            bytemuck::try_cast_slice(vertices).map_err(|_| anyhow!("invalid vertex layout"))?;
        bail_if(
            !verts.is_empty() && verts.len() <= 2_000_000,
            "invalid vertex count",
        )?;
        bail_if(vertices.iter().all(|v| v.is_finite()), "non-finite vertex")?;
        bail_if(
            !indices.is_empty() && indices.len() <= 9_000_000 && indices.len().is_multiple_of(3),
            "invalid triangle count",
        )?;
        bail_if(
            indices.iter().all(|&i| (i as usize) < verts.len()),
            "index outside geometry",
        )?;
        let expected_jv = verts
            .len()
            .checked_mul(4)
            .context("skin attribute length overflow")?;
        bail_if(
            joints.len() == expected_jv && weights.len() == expected_jv,
            "skin joints/weights length mismatch",
        )?;
        bail_if(
            weights.iter().all(|&w| w.is_finite() && w >= 0.0),
            "invalid skin weight",
        )?;
        bail_if(
            material < self.content.scene.materials.len(),
            "material out of range",
        )?;
        bail_if(
            self.content.scene.instances.len() < 1_000_000,
            "too many instances",
        )?;
        let explicit_transform = if let Some(raw) = transform {
            let m = Mat4::from_cols_array(&raw);
            bail_if(affine(m), "singular or invalid transform")?;
            Some(m)
        } else {
            None
        };

        let sidecar_binds: Option<(usize, Vec<(usize, Mat4)>)> = if let Some(aid) = actor_id {
            let actor = self.content.actors.get(aid).context("unknown actor")?;
            let rig = actor.rig.as_ref().context("actor has no rig")?;
            let binds = if joint_nodes.is_empty() {
                let src_skin = skin_id.unwrap_or(0);
                bail_if(src_skin < rig.skin_count(), "actor skin_id out of range")?;
                let mut out = Vec::new();
                while let Some(pair) = rig.skin_joint_bind(src_skin, out.len()) {
                    out.push(pair);
                }
                bail_if(!out.is_empty(), "actor skin has no joints")?;
                if !inverse_bind_matrices.is_empty() {
                    let parsed = parse_inv_bind_matrices(&inverse_bind_matrices, out.len())?;
                    for (pair, inv) in out.iter_mut().zip(parsed) {
                        pair.1 = inv;
                    }
                }
                out
            } else {
                bail_if(
                    (1..=Rig::GPU_MAX_JOINTS).contains(&joint_nodes.len()),
                    "sidecar joint_nodes count out of range",
                )?;
                let node_count = rig.node_count();
                for &node_idx in &joint_nodes {
                    bail_if(
                        node_idx < node_count && rig.committed_world(node_idx).is_some(),
                        "sidecar joint node out of range",
                    )?;
                }
                let inv_binds = if inverse_bind_matrices.is_empty() {
                    vec![Mat4::IDENTITY; joint_nodes.len()]
                } else {
                    parse_inv_bind_matrices(&inverse_bind_matrices, joint_nodes.len())?
                };
                joint_nodes.into_iter().zip(inv_binds).collect()
            };
            Some((aid, binds))
        } else {
            None
        };

        let mut influences = Vec::with_capacity(verts.len());
        for (j, w) in joints.chunks_exact(4).zip(weights.chunks_exact(4)) {
            let sum = w[0] + w[1] + w[2] + w[3];
            bail_if(sum.is_finite(), "skin weight sum overflow")?;
            influences.push(crate::motion::Influence {
                joints: [j[0], j[1], j[2], j[3]],
                weights: [w[0], w[1], w[2], w[3]],
            });
        }

        let (sidecar_binds, shared_standalone, palette_len, remap) =
            if let Some((aid, full_binds)) = sidecar_binds {
                let max_joint = full_binds.len();
                bail_if(
                    joints.iter().all(|&j| usize::from(j) < max_joint),
                    "joint index outside sidecar skin palette",
                )?;
                let (compact_binds, remap) = compact_sidecar_binds(full_binds, &influences)?;
                let len = compact_binds.len();
                (Some((aid, compact_binds)), None, len, remap)
            } else {
                let (shared_id, jc) = if let Some(existing_id) = skin_id {
                    let existing = self
                        .content
                        .skins
                        .standalone
                        .get(existing_id)
                        .context("unknown standalone skin_id")?;
                    (Some(existing_id), existing.palette.skin_matrices.len())
                } else {
                    let jc = joint_count.context("standalone skin requires joint_count")?;
                    bail_if(
                        (1..=Rig::GPU_MAX_JOINTS).contains(&jc),
                        "standalone skin joint_count out of range",
                    )?;
                    (None, jc)
                };
                bail_if(
                    joints.iter().all(|&j| usize::from(j) < jc),
                    "joint index outside standalone skin palette",
                )?;
                let mut remap = Vec::with_capacity(jc);
                for i in 0..jc {
                    remap.push(u8::try_from(i).expect("validated joint count fits in u8"));
                }
                (None, shared_id, jc, remap)
            };

        let mut packed_verts = Vec::with_capacity(verts.len());
        let mut max_bones = 1u8;
        for (vert, inf) in verts.iter().zip(&influences) {
            let (packed, active) = pack_skin_vertex(vert, inf, &remap);
            max_bones = max_bones.max(active);
            packed_verts.push(packed);
        }

        let geometry = Geometry {
            vertices: verts.to_vec(),
            indices: indices.to_vec(),
        };
        let base_bounds = geometry.bounds();
        let mut extents = joint_bounds_compact(verts, &influences, &remap, palette_len);
        if extents.is_empty() {
            extents.push((0, base_bounds));
        }

        self.state.unbind_vao(&self.gl);
        let packed_bytes = bytemuck::cast_slice(&packed_verts).to_vec();
        let packed_vbo =
            create_buffer_data(&self.gl, GL::ARRAY_BUFFER, &packed_bytes, GL::STATIC_DRAW)?;
        let palette = if shared_standalone.is_some() {
            None
        } else {
            match GlSkinPalette::new_with_count(&self.gl, palette_len, &mut self.state) {
                Ok(pal) => Some(pal),
                Err(err) => {
                    self.gl.delete_buffer(Some(&packed_vbo));
                    return Err(err);
                }
            }
        };
        let mesh = match GlMesh::new(&self.gl, &geometry, None, true, &mut self.state) {
            Ok(m) => m,
            Err(err) => {
                if let Some(pal) = palette {
                    pal.destroy(&self.gl);
                }
                self.gl.delete_buffer(Some(&packed_vbo));
                return Err(err);
            }
        };

        self.content
            .plan
            .sync_single_models_to_scene(&mut self.content.scene);
        self.clear_mega_batches();
        let c = &mut self.content;

        let geom_id = c.scene.geometries.len();
        c.scene.geometries.push(geometry);
        c.meshes.push(mesh);
        c.morphs.resize_with(geom_id + 1, || None);
        c.skins.ensure_geometry_len(geom_id + 1);
        c.plan.push_geometry_bound(base_bounds);

        let (inst_transform, follow_actor) = match (explicit_transform, &sidecar_binds) {
            (Some(m), _) => (m, false),
            (None, Some((aid, _))) => (c.actors[*aid].placement(), true),
            (None, None) => (Mat4::IDENTITY, false),
        };
        let inst_id = c.scene.instances.len();
        c.scene.instances.push(Instance {
            geometry: geom_id,
            material,
            transform: inst_transform,
        });
        if let Some(inst_state) = state {
            c.scene.set_instance_state(inst_id, inst_state)?;
        } else if !c.scene.instance_states.is_empty() {
            c.scene
                .instance_states
                .resize(c.scene.instances.len(), InstanceState::default());
        }
        c.plan.add_instance(&c.scene, inst_id);
        c.invalidate_models_vbo();

        let receipt_skin_id = if let Some((aid, binds)) = sidecar_binds {
            Self::flush_actor_pose(c, aid);
            c.skins.register_sidecar(
                &mut c.plan,
                Some(&c.actors[aid]),
                aid,
                geom_id,
                inst_id,
                follow_actor,
                binds,
                packed_bytes,
                max_bones,
                extents,
                packed_vbo,
                palette.expect("sidecar palette allocated"),
            );
            None
        } else if let Some(existing_id) = shared_standalone {
            let anim_bounds = animated_bounds(
                &extents,
                &c.skins.standalone[existing_id].palette.skin_matrices,
            );
            c.plan.update_bound(geom_id, anim_bounds);
            c.skins.standalone[existing_id].geom_indices.push(geom_id);
            c.skins.standalone[existing_id].geom_packed.push((
                geom_id,
                packed_bytes,
                max_bones,
                extents.clone(),
            ));
            c.skins.streams[geom_id] = Some(GlSkinStream::simple(
                GlSkinSource::Standalone {
                    skin_id: existing_id,
                },
                Some(packed_vbo),
                max_bones,
                extents,
            ));
            Some(existing_id)
        } else {
            let standalone_id = c.skins.standalone.len();
            c.skins.bytes += palette_len * size_of::<Mat4>();
            c.skins.standalone.push(StandaloneGlSkin {
                geom_indices: vec![geom_id],
                geom_packed: vec![(geom_id, packed_bytes, max_bones, extents.clone())],
                palette: palette.expect("standalone palette allocated"),
            });
            c.skins.streams[geom_id] = Some(GlSkinStream::simple(
                GlSkinSource::Standalone {
                    skin_id: standalone_id,
                },
                Some(packed_vbo),
                max_bones,
                extents,
            ));
            Some(standalone_id)
        };

        c.previous = None;
        Ok(SidecarSkinReceipt {
            geometry_id: geom_id,
            instance_id: inst_id,
            skin_id: receipt_skin_id,
        })
    }

    /// Sub-upload a contiguous slice of triangle indices into `geometries[geometry]` at `offset`.
    ///
    /// # Errors
    /// Rejects unknown geometry indices, out-of-range offsets, or vertex indices outside the mesh.
    #[inline(never)]
    pub fn update_geometry_indices(
        &mut self,
        geometry: usize,
        offset: usize,
        indices: &[u32],
    ) -> Result<()> {
        self.content
            .scene
            .update_geometry_indices(geometry, offset, indices)?;
        #[cfg(feature = "extras")]
        if self.content.mega_batches.iter().any(|mb| {
            mb.instances
                .iter()
                .any(|&i| self.content.scene.instances[i].geometry == geometry)
        }) {
            self.clear_mega_batches();
        }
        let c = &mut self.content;
        let geom = &c.scene.geometries[geometry];
        let mesh = &mut c.meshes[geometry];
        if mesh
            .solid_ibo
            .as_ref()
            .is_some_and(|b| std::rc::Rc::strong_count(b) > 1)
        {
            self.state.unbind_vao(&self.gl);
            mesh.drop_vaos(&self.gl);
            mesh.shared_from = None;
            let fresh = self
                .gl
                .create_buffer()
                .context("failed to allocate solid index buffer")?;
            mesh.index_type =
                upload_index_data(&self.gl, &fresh, &geom.indices, geom.vertices.len());
            mesh.solid_ibo = Some(std::rc::Rc::new(fresh));
        } else if let Some(ibo) = &mesh.solid_ibo {
            self.state.unbind_vao(&self.gl);
            self.gl.bind_buffer(GL::ELEMENT_ARRAY_BUFFER, Some(ibo));
            if mesh.index_type == GL::UNSIGNED_SHORT {
                let compact: Vec<u16> = indices
                    .iter()
                    .map(|&i| u16::try_from(i).expect("validated u16 index"))
                    .collect();
                self.gl.buffer_sub_data_with_i32_and_u8_array(
                    GL::ELEMENT_ARRAY_BUFFER,
                    usize_i32(offset * 2),
                    bytemuck::cast_slice(&compact),
                );
            } else {
                self.gl.buffer_sub_data_with_i32_and_u8_array(
                    GL::ELEMENT_ARRAY_BUFFER,
                    usize_i32(offset * 4),
                    bytemuck::cast_slice(indices),
                );
            }
            let _ = geom;
        }
        #[cfg(feature = "extras")]
        if let Some(wire) = mesh.wire_ibo.take() {
            self.gl.delete_buffer(Some(&wire));
        }
        Ok(())
    }

    /// Update the live bone matrix palette for a standalone GPU skin created by
    /// [`Self::attach_skinned_mesh`] (`actor_id: None`).
    ///
    /// # Errors
    /// Rejects unknown standalone skin IDs, mismatched matrix lengths, or non-finite values.
    #[allow(dead_code)]
    pub fn set_skin_matrices(&mut self, skin_id: usize, matrices: &[f32]) -> Result<()> {
        let c = &mut self.content;
        let geom_count = {
            let skin = c
                .skins
                .standalone
                .get_mut(skin_id)
                .context("unknown standalone skin")?;
            let count = skin.palette.skin_matrices.len();
            crate::scene::check(matrices.len() == count * 16, "invalid skin matrix count")?;
            crate::scene::check(
                matrices.iter().all(|v| v.is_finite()),
                "non-finite skin matrix",
            )?;
            let raw_mats: &[[f32; 16]] = bytemuck::cast_slice(matrices);
            for (dst, raw) in skin.palette.skin_matrices.iter_mut().zip(raw_mats) {
                *dst = Mat4::from_cols_array(raw);
            }
            skin.palette.mark_dirty();
            skin.geom_indices.len()
        };
        for idx in 0..geom_count {
            let geom_idx = c.skins.standalone[skin_id].geom_indices[idx];
            if let Some(stream) = c.skins.streams.get(geom_idx).and_then(Option::as_ref) {
                let mats = &c.skins.standalone[skin_id].palette.skin_matrices;
                let base = animated_bounds(&stream.extents, mats);
                let morph = c.morphs.get(geom_idx).and_then(Option::as_ref);
                c.plan
                    .update_bound(geom_idx, inflate_bound_for_morph(base, morph));
            }
        }
        c.previous = None;
        Ok(())
    }

    /// Advance `VRM` spring-bone physics chains on `actors[actor_id]` by `dt` seconds and refresh
    /// actor and sidecar GPU skin palettes when bones move.
    ///
    /// # Errors
    /// Rejects unknown actor indices, invalid time steps, or spring-bone evaluation errors.
    #[allow(dead_code)]
    pub fn step_spring_bones(&mut self, actor_id: usize, dt: f32) -> Result<bool> {
        let c = &mut self.content;
        crate::scene::check(actor_id < c.actors.len(), "unknown actor")?;
        c.plan.sync_single_models_to_scene(&mut c.scene);
        // `Actor::step_spring_bones` evaluates any deferred pose worlds before stepping springs
        // and leaves `pose_state = EagerDirty`, so GPU skin palettes, animated AABBs, sidecars,
        // and bone sockets flush ONCE at render/query time instead of three times per frame!
        let moved = c.actors[actor_id].step_spring_bones(&mut c.scene, dt)?;
        if moved {
            if !c.skins.active(actor_id)
                && let Some(rig) = c.actors[actor_id].rig.as_ref()
            {
                let offset = c.actors[actor_id].geometry.start;
                for local_geom in rig.skinned_geometries() {
                    let index = local_geom + offset;
                    let mesh_data = &c.scene.geometries[index];
                    if let Some(vbo) = &c.meshes[index].vbo {
                        self.gl.bind_buffer(GL::ARRAY_BUFFER, Some(vbo));
                        self.gl.buffer_sub_data_with_i32_and_u8_array(
                            GL::ARRAY_BUFFER,
                            0,
                            bytemuck::cast_slice(&mesh_data.vertices),
                        );
                    }
                    c.meshes[index].has_normals = all_have_normals(&mesh_data.vertices);
                    let morph = c.morphs.get(index).and_then(Option::as_ref);
                    c.plan
                        .update_bound(index, inflate_bound_for_morph(mesh_data.bounds(), morph));
                }
                c.skins.refresh_sidecars_for_actor(
                    &c.actors[actor_id],
                    actor_id,
                    &c.morphs,
                    &mut c.plan,
                );
                Self::sync_bone_attachments(c, Some(actor_id));
            }
            c.previous = None;
        }
        Ok(moved)
    }

    /// Pose an actor with per-bone rotations plus optional per-bone translations (`3 * N`) and
    /// scales (`3 * N`) for hip bob, jump/crouch root motion, ragdoll pelvis sync, or squash/stretch.
    ///
    /// # Errors
    /// Rejects unknown actors, invalid quaternions, or non-finite translation/scale arrays.
    #[allow(dead_code)]
    pub fn pose_actor_trs(
        &mut self,
        actor_id: usize,
        rotations: &[f32],
        translations: Option<&[f32]>,
        scales: Option<&[f32]>,
    ) -> Result<()> {
        let c = &mut self.content;
        c.plan.sync_single_models_to_scene(&mut c.scene);
        let actor = c.actors.get_mut(actor_id).context("unknown actor")?;
        if c.skins.active(actor_id) {
            actor.stage_pose_trs_gpu(&mut c.scene, rotations, translations, scales)?;
            Self::flush_actor_pose(c, actor_id);
            Self::sync_bone_attachments(c, Some(actor_id));
            c.previous = None;
            return Ok(());
        }
        if let Some(rig) = actor.rig.as_mut()
            && (translations.is_some() || scales.is_some())
        {
            rig.apply_trs_arrays(translations, scales)?;
        }
        self.pose_actor(actor_id, rotations)
    }

    /// Set a single bone's local translation, rotation, and/or scale on `actor_id` and flush GPU skins.
    #[allow(dead_code)]
    pub fn set_actor_bone_trs(
        &mut self,
        actor_id: usize,
        node_idx: usize,
        translation: Option<[f32; 3]>,
        rotation: Option<[f32; 4]>,
        scale: Option<[f32; 3]>,
    ) -> Result<()> {
        let c = &mut self.content;
        c.plan.sync_single_models_to_scene(&mut c.scene);
        let actor = c.actors.get_mut(actor_id).context("unknown actor")?;
        let rig = actor.rig.as_mut().context("actor has no rig")?;
        rig.set_bone_trs(node_idx, translation, rotation, scale)?;
        actor.commit_current_rig_pose(&mut c.scene)?;
        Self::flush_actor_pose(c, actor_id);
        Self::sync_bone_attachments(c, Some(actor_id));
        c.previous = None;
        Ok(())
    }

    /// Apply VRM 1.0 normalized humanoid bone rotations (+ optional hips translation delta scaled
    /// by `hips_rest_height / source_hips_height`) to `actor_id` and flush GPU skins.
    #[allow(dead_code)]
    pub fn apply_actor_normalized_pose(
        &mut self,
        actor_id: usize,
        bone_names: &[&str],
        norm_quats: &[glam::Quat],
        hips_delta: Option<Vec3>,
        source_hips_height: f32,
    ) -> Result<()> {
        let c = &mut self.content;
        c.plan.sync_single_models_to_scene(&mut c.scene);
        let actor = c.actors.get_mut(actor_id).context("unknown actor")?;
        let rig = actor.rig.as_mut().context("actor has no rig")?;
        rig.set_normalized_humanoid_pose(bone_names, norm_quats, hips_delta, source_hips_height)?;
        actor.commit_current_rig_pose(&mut c.scene)?;
        Self::flush_actor_pose(c, actor_id);
        Self::sync_bone_attachments(c, Some(actor_id));
        c.previous = None;
        Ok(())
    }

    /// Sample a decoded `.vrma` (`VRMC_vrm_animation`) clip at `seconds` onto `actor_id`.
    #[allow(dead_code)]
    pub fn apply_actor_vrma(
        &mut self,
        actor_id: usize,
        clip: &crate::VrmaClip,
        seconds: f32,
    ) -> Result<()> {
        let c = &mut self.content;
        c.plan.sync_single_models_to_scene(&mut c.scene);
        let actor = c.actors.get_mut(actor_id).context("unknown actor")?;
        let rig = actor.rig.as_mut().context("actor has no rig")?;
        clip.sample_into_rig(seconds, rig)?;
        actor.commit_current_rig_pose(&mut c.scene)?;
        Self::flush_actor_pose(c, actor_id);
        Self::sync_bone_attachments(c, Some(actor_id));
        c.previous = None;
        if clip.has_expressions_or_look_at() {
            self.apply_actor_expressions(actor_id)?;
        }
        Ok(())
    }

    /// Reset `SpringBone` Verlet tail histories on `actor_id` (for teleports/respawns/outfit swaps).
    #[allow(dead_code)]
    pub fn reset_actor_spring_bones(&mut self, actor_id: usize) -> Result<()> {
        let c = &mut self.content;
        crate::scene::check(actor_id < c.actors.len(), "unknown actor")?;
        Self::flush_actor_pose(c, actor_id);
        if let Some(rig) = c.actors[actor_id].rig.as_mut() {
            rig.reset_spring_bones();
        }
        Ok(())
    }

    /// Replace or append runtime `SpringBone` colliders on `actor_id` (bust/thigh/skirt spheres & capsules).
    #[allow(dead_code)]
    pub fn set_actor_spring_colliders(
        &mut self,
        actor_id: usize,
        colliders: Vec<crate::SpringCollider>,
        replace: bool,
    ) -> Result<()> {
        let actor = self
            .content
            .actors
            .get_mut(actor_id)
            .context("unknown actor")?;
        let rig = actor.rig.as_mut().context("actor has no rig")?;
        rig.set_spring_colliders(colliders, replace);
        Ok(())
    }

    /// Update external gravity/wind vector and strength across all `SpringBone` chains on `actor_id`.
    #[allow(dead_code)]
    pub fn set_actor_spring_gravity(
        &mut self,
        actor_id: usize,
        dir: [f32; 3],
        power: f32,
    ) -> Result<()> {
        let actor = self
            .content
            .actors
            .get_mut(actor_id)
            .context("unknown actor")?;
        let rig = actor.rig.as_mut().context("actor has no rig")?;
        rig.set_spring_gravity(dir, power);
        Ok(())
    }

    /// Set a named VRM expression weight (`0.0..=1.0`) on `actor_id`. Call
    /// [`Self::apply_actor_expressions`] after batching expression edits for the frame.
    #[allow(dead_code)]
    pub fn set_actor_expression(&mut self, actor_id: usize, name: &str, weight: f32) -> Result<()> {
        let actor = self
            .content
            .actors
            .get_mut(actor_id)
            .context("unknown actor")?;
        let rig = actor.rig.as_mut().context("actor has no rig")?;
        rig.set_expression_weight(name, weight);
        Ok(())
    }

    /// Evaluate all active VRM expressions on `actor_id` (with `overrideBlink` / `overrideLookAt`
    /// / `overrideMouth`, binary snapping, morph target binds, sidecar outfit morph forwarding,
    /// and material color binds) and upload the resulting GPU morph weights & material UBOs.
    #[inline(never)]
    #[allow(dead_code, clippy::too_many_lines)]
    pub fn apply_actor_expressions(&mut self, actor_id: usize) -> Result<()> {
        fn resolve_mat(
            scene: &Scene,
            own_mats: &[usize],
            mat_opt: Option<usize>,
            name_opt: Option<&str>,
        ) -> Option<usize> {
            mat_opt
                .or_else(|| {
                    name_opt.and_then(|nm| {
                        own_mats
                            .iter()
                            .copied()
                            .find(|&mi| scene.materials.get(mi).is_some_and(|m| m.name == nm))
                            .or_else(|| scene.materials.iter().position(|m| m.name == nm))
                    })
                })
                .filter(|&mi| mi < scene.materials.len())
        }
        fn blend_slice(dst: &mut [f32], base: &[f32], target: &[f32], w: f32) {
            for ((d, &b), &t) in dst.iter_mut().zip(base).zip(target) {
                *d += (t - b) * w;
            }
        }
        let (geom_weights, mat_binds, sidecar_geoms, actor_morph_names, expr_mats) = {
            let actor = self.content.actors.get(actor_id).context("unknown actor")?;
            let rig = actor.rig.as_ref().context("actor has no rig")?;
            let (gw, raw_mb) = rig.evaluate_expressions();
            let mut own_mats: Vec<usize> = Vec::new();
            for inst_i in actor.instances.clone() {
                if let Some(inst) = self.content.scene.instances.get(inst_i)
                    && !own_mats.contains(&inst.material)
                {
                    own_mats.push(inst.material);
                }
            }
            let mut touched: Vec<usize> = Vec::new();
            for ex in &rig.expressions {
                for mc in &ex.material_color_binds {
                    if let Some(mi) = resolve_mat(
                        &self.content.scene,
                        &own_mats,
                        mc.material,
                        mc.material_name.as_deref(),
                    ) && !touched.contains(&mi)
                    {
                        touched.push(mi);
                    }
                }
            }
            let mut resolved_mb: Vec<(usize, String, [f32; 4], f32)> =
                Vec::with_capacity(raw_mb.len());
            for (mo, mn, kind, tv, w) in raw_mb {
                if let Some(mi) = resolve_mat(&self.content.scene, &own_mats, mo, mn.as_deref()) {
                    resolved_mb.push((mi, kind, tv, w));
                }
            }
            (
                gw,
                resolved_mb,
                actor.sidecar_morph_geoms.clone(),
                rig.morph_target_names().clone(),
                touched,
            )
        };
        let mut all_geoms: Vec<usize> = actor_morph_names.keys().copied().collect();
        for &g in geom_weights.keys() {
            if !all_geoms.contains(&g) {
                all_geoms.push(g);
            }
        }
        let mut named_weights: Vec<(String, f32)> = Vec::new();
        for g in all_geoms {
            let target_count = self
                .content
                .scene
                .morph_targets_for(g)
                .map_or(0, |m| m.target_count);
            if target_count == 0 {
                continue;
            }
            let mut weights = vec![0.0_f32; target_count];
            if let Some(src) = geom_weights.get(&g) {
                let n = src.len().min(target_count);
                weights[..n].copy_from_slice(&src[..n]);
            }
            if !sidecar_geoms.is_empty()
                && let Some(names) = actor_morph_names.get(&g)
            {
                for (idx, name) in names.iter().enumerate() {
                    if let Some(&val) = weights.get(idx)
                        && val > 0.0
                    {
                        if let Some(slot) = named_weights.iter_mut().find(|(k, _)| k == name) {
                            slot.1 = slot.1.max(val);
                        } else {
                            named_weights.push((name.clone(), val));
                        }
                    }
                }
            }
            if self.content.morphs.get(g).is_some_and(Option::is_some) {
                self.set_geometry_morph_weights(g, &weights)?;
            }
        }
        if !sidecar_geoms.is_empty() {
            self.forward_sidecar_named_morphs(&sidecar_geoms, &named_weights, None)?;
        }
        let mut dirty_mats = expr_mats;
        let get_rest = |c: &mut Resident, mi: usize| -> MaterialColorSnapshot {
            let snap = MaterialColorSnapshot::from_material(&c.scene.materials[mi]);
            *c.expression_material_rest.entry(mi).or_insert(snap)
        };
        for &mi in &dirty_mats {
            let rest = get_rest(&mut self.content, mi);
            rest.apply_to(&mut self.content.scene.materials[mi]);
        }
        for (mi, kind, target_val, w) in mat_binds {
            let rest = get_rest(&mut self.content, mi);
            let mat = &mut self.content.scene.materials[mi];
            match kind.as_str() {
                "color" => blend_slice(&mut mat.base_color, &rest.base_color, &target_val, w),
                "emissionColor" => blend_slice(&mut mat.emissive, &rest.emissive, &target_val, w),
                "shadeColor" => {
                    if let Some(mt) = mat.mtoon.as_mut() {
                        blend_slice(&mut mt.shade_color, &rest.shade_color, &target_val, w);
                    }
                }
                "rimColor" => {
                    if let Some(mt) = mat.mtoon.as_mut() {
                        blend_slice(&mut mt.rim_color, &rest.rim_color, &target_val, w);
                    }
                }
                "matcapColor" => {
                    if let Some(mt) = mat.mtoon.as_mut() {
                        blend_slice(&mut mt.matcap_factor, &rest.matcap_factor, &target_val, w);
                    }
                }
                "outlineColor" => {
                    if let Some(mt) = mat.mtoon.as_mut() {
                        blend_slice(&mut mt.outline_color, &rest.outline_color, &target_val, w);
                    }
                }
                "textureTransform" => {
                    if let Some(bm) = mat.base_map.as_mut() {
                        bm.scale[0] += (target_val[0] - rest.base_uv_scale[0]) * w;
                        bm.scale[1] += (target_val[1] - rest.base_uv_scale[1]) * w;
                        bm.offset[0] += (target_val[2] - rest.base_uv_offset[0]) * w;
                        bm.offset[1] += (target_val[3] - rest.base_uv_offset[1]) * w;
                    }
                }
                _ => {}
            }
            if !dirty_mats.contains(&mi) {
                dirty_mats.push(mi);
            }
        }
        let c = &mut self.content;
        for mi in dirty_mats {
            c.surfaces.update_material(
                &self.gl,
                &c.scene,
                mi,
                &c.scene.materials[mi],
                &mut self.state,
            )?;
        }
        Ok(())
    }

    /// Aim VRM `lookAt` gaze on `actor_id` toward world-space point `target_world`.
    #[allow(dead_code)]
    pub fn set_actor_look_at(&mut self, actor_id: usize, target_world: Vec3) -> Result<()> {
        let rotated_bones = {
            let c = &mut self.content;
            c.plan.sync_single_models_to_scene(&mut c.scene);
            Self::flush_actor_pose(c, actor_id);
            let actor = c.actors.get_mut(actor_id).context("unknown actor")?;
            let placement = actor.placement();
            let rig = actor.rig.as_mut().context("actor has no rig")?;
            let rot = rig.apply_look_at_world(target_world, placement)?;
            if rot {
                actor.commit_current_rig_pose(&mut c.scene)?;
                Self::flush_actor_pose(c, actor_id);
            }
            rot
        };
        if rotated_bones {
            Self::sync_bone_attachments(&mut self.content, Some(actor_id));
            self.content.previous = None;
        } else {
            self.apply_actor_expressions(actor_id)?;
        }
        Ok(())
    }

    /// Aim VRM `lookAt` gaze on `actor_id` using direct `(yaw_deg, pitch_deg)` angles.
    #[allow(dead_code)]
    pub fn set_actor_look_at_angles(
        &mut self,
        actor_id: usize,
        yaw_deg: f32,
        pitch_deg: f32,
    ) -> Result<()> {
        let rotated_bones = {
            let c = &mut self.content;
            c.plan.sync_single_models_to_scene(&mut c.scene);
            let actor = c.actors.get_mut(actor_id).context("unknown actor")?;
            let rig = actor.rig.as_mut().context("actor has no rig")?;
            let rot = rig.apply_look_at_angles(yaw_deg, pitch_deg);
            if rot {
                actor.commit_current_rig_pose(&mut c.scene)?;
                Self::flush_actor_pose(c, actor_id);
            }
            rot
        };
        if rotated_bones {
            Self::sync_bone_attachments(&mut self.content, Some(actor_id));
            self.content.previous = None;
        } else {
            self.apply_actor_expressions(actor_id)?;
        }
        Ok(())
    }

    /// Toggle visibility of `VrmFirstPersonMode::Auto` / `ThirdPersonOnly` head triangles on `actor_id`.
    #[allow(dead_code)]
    pub fn set_actor_first_person(
        &mut self,
        actor_id: usize,
        first_person_enabled: bool,
    ) -> Result<usize> {
        let c = &mut self.content;
        let actor = c.actors.get(actor_id).context("unknown actor")?;
        let mut count = actor.set_first_person_head_visible(&mut c.scene, !first_person_enabled)?;
        if let Some(rig) = actor.rig.as_ref() {
            let geom_start = actor.geometry.start;
            for &(local_geom, body_count) in rig.first_person_head_ranges() {
                let g = geom_start + local_geom;
                if let Some(mesh) = c.meshes.get_mut(g) {
                    mesh.draw_start = 0;
                    mesh.draw_count = if first_person_enabled {
                        usize_i32(body_count)
                    } else {
                        mesh.count
                    };
                    count += 1;
                }
            }
        }
        c.previous = None;
        Ok(count)
    }

    /// Parse an `.outfit.glb` and directly re-skin every skinned (and rigid) mesh onto
    /// `actor_id`'s live skeleton by matching bone names / humanoid bone aliases, uploading
    /// materials, textures, and GPU morph targets and forwarding future actor morph/expression
    /// weights to the attached outfit. Returns the created scene instance indices.
    ///
    /// # Errors
    /// Rejects unknown actors, invalid GLBs, or GPU upload errors.
    #[cfg(feature = "glb-parse")]
    #[allow(dead_code, clippy::too_many_lines)]
    pub fn attach_outfit_glb(
        &mut self,
        actor_id: usize,
        glb_bytes: &[u8],
        pretranscoded_ktx2: &[Option<Vec<u8>>],
        bitmaps: &[Option<web_sys::ImageBitmap>],
    ) -> Result<Vec<usize>> {
        let pretranscoded_decoded: Vec<Option<crate::CompressedTexture>> = pretranscoded_ktx2
            .iter()
            .map(|opt| {
                opt.as_deref()
                    .map(crate::ktx2::unpack_pretranscoded_ktx2)
                    .transpose()
            })
            .collect::<Result<Vec<_>>>()?;
        let placeholders: Vec<Option<Texture>> = bitmaps
            .iter()
            .map(|slot| {
                slot.as_ref().map(|_| Texture {
                    width: 1,
                    height: 1,
                    rgba: vec![255, 255, 255, 255],
                })
            })
            .collect();
        let (outfit_scene, outfit_rig, img_sources) =
            if !pretranscoded_decoded.is_empty() || !placeholders.is_empty() {
                crate::glb::rigged_glb_with_predecoded_mapped(
                    glb_bytes,
                    pretranscoded_decoded,
                    placeholders,
                )?
            } else {
                let (s, r) = crate::rigged_glb(glb_bytes)?;
                (s, r, Vec::new())
            };
        self.attach_parsed_outfit(actor_id, outfit_scene, &outfit_rig, &img_sources, bitmaps)
    }

    /// Attach a Worker-parsed `KMDL` outfit directly onto `actor_id`'s live skeleton.
    #[allow(dead_code)]
    #[inline(never)]
    pub fn attach_packed_outfit(
        &mut self,
        actor_id: usize,
        packed_bytes: &[u8],
        bitmaps: &[Option<web_sys::ImageBitmap>],
    ) -> Result<Vec<usize>> {
        let decoded = crate::bin_codec::decode_packed_model(packed_bytes)?;
        let outfit_rig = decoded.rig.context("packed outfit has no rig")?;
        self.attach_parsed_outfit(
            actor_id,
            decoded.scene,
            &outfit_rig,
            &decoded.bitmap_sources,
            bitmaps,
        )
    }

    #[allow(clippy::too_many_lines)]
    fn attach_parsed_outfit(
        &mut self,
        actor_id: usize,
        mut outfit_scene: Scene,
        outfit_rig: &crate::Rig,
        img_sources: &[Option<usize>],
        bitmaps: &[Option<web_sys::ImageBitmap>],
    ) -> Result<Vec<usize>> {
        let (target_names, target_humanoid, actor_placement) = {
            let actor = self.content.actors.get(actor_id).context("unknown actor")?;
            let rig = actor.rig.as_ref().context("target actor has no rig")?;
            (rig.names(), rig.humanoid().clone(), actor.placement())
        };
        // Upload outfit textures & append remapped materials directly into live scene/surfaces.
        let mut compressed = std::mem::take(&mut outfit_scene.compressed_textures);
        let samplers = std::mem::take(&mut outfit_scene.texture_samplers);
        let formats = std::mem::take(&mut outfit_scene.texture_formats);
        let textures = std::mem::take(&mut outfit_scene.textures);
        let mut tex_remap = Vec::with_capacity(textures.len());
        for (i, tex) in textures.into_iter().enumerate() {
            let sampler = samplers.get(i).copied().unwrap_or_default();
            let fmt = formats.get(i).copied().unwrap_or(TextureFormat2D::Rgba8);
            let ct_opt = compressed.get_mut(i).and_then(Option::take);
            let new_id = if let Some(ct) = ct_opt {
                self.add_compressed_texture(ct, sampler)?
            } else {
                let id = self.add_typed_texture(tex.width, tex.height, fmt, tex.rgba, sampler)?;
                if fmt == TextureFormat2D::Rgba8
                    && let Some(Some(img_idx)) = img_sources.get(i)
                    && let Some(Some(bmp)) = bitmaps.get(*img_idx)
                {
                    let js_val: JsValue = bmp.clone().into();
                    let _ = self.update_texture_from_source(id, &js_val);
                }
                id
            };
            tex_remap.push(new_id);
        }
        let remap_ref = |r: &mut Option<crate::TextureRef>| {
            if let Some(tr) = r.as_mut()
                && let Some(&mapped) = tex_remap.get(tr.texture)
            {
                tr.texture = mapped;
            }
        };
        let materials = std::mem::take(&mut outfit_scene.materials);
        let mut mat_remap = Vec::with_capacity(materials.len());
        for mut mat in materials {
            remap_ref(&mut mat.base_map);
            remap_ref(&mut mat.normal_map);
            remap_ref(&mut mat.mr_map);
            remap_ref(&mut mat.emissive_map);
            remap_ref(&mut mat.occlusion);
            if let Some(mt) = mat.mtoon.as_mut() {
                remap_ref(&mut mt.shade_multiply_texture);
                remap_ref(&mut mt.matcap_texture);
            }
            mat.validate(self.content.scene.textures.len())?;
            let c = &mut self.content;
            let gl_mat =
                c.surfaces
                    .build_material(&self.gl, &c.scene, &mat, &[], &mut self.state)?;
            let mat_id = c.scene.materials.len();
            c.scene.materials.push(mat);
            c.surfaces.materials.push(gl_mat);
            mat_remap.push(mat_id);
        }

        // Build per-outfit-node map to target actor bones (zero heap maps), then append
        // outfit-owned SpringBone nodes/chains/colliders onto the actor's live Rig.
        let outfit_names = outfit_rig.names();
        let outfit_humanoid = outfit_rig.humanoid();
        let mut bone_map: Vec<Option<usize>> = (0..outfit_names.len())
            .map(|o_node| {
                let o_name = outfit_names[o_node].as_str();
                if !o_name.is_empty() {
                    if let Some(i) = target_names.iter().position(|t| t == o_name) {
                        return Some(i);
                    }
                    if let Some(i) = target_names
                        .iter()
                        .position(|t| t.eq_ignore_ascii_case(o_name))
                    {
                        return Some(i);
                    }
                    if let Some(&i) = target_humanoid
                        .iter()
                        .find(|(h, _)| h.eq_ignore_ascii_case(o_name))
                        .map(|(_, i)| i)
                    {
                        return Some(i);
                    }
                }
                outfit_humanoid
                    .iter()
                    .find(|&(_, &n)| n == o_node)
                    .and_then(|(h, _)| target_humanoid.get(h).copied())
            })
            .collect();
        let spring_tag = if outfit_rig.spring_bones_config().is_some()
            && let Some(actor_rig) = self.content.actors[actor_id].rig.as_mut()
        {
            actor_rig.append_sidecar_spring_bones(outfit_rig, &mut bone_map)
        } else {
            None
        };
        let fallback_hips = target_humanoid.get("hips").copied().unwrap_or(0);
        let resolve_outfit_joint = |o_node: usize, ib: Mat4| -> (usize, Mat4) {
            if let Some(mapped) = bone_map.get(o_node).copied().flatten() {
                return (mapped, ib);
            }
            // Walk up outfit parent chain to nearest matched ancestor bone, preserving exact
            // rest-pose relative offset (`rel_from_anc * ib`) instead of snapping to root 0.
            let mut chain: Vec<usize> = Vec::new();
            let mut cur = o_node;
            let mut matched_anc = None;
            for _ in 0..outfit_names.len().max(1) {
                chain.push(cur);
                let Some(parent) = outfit_rig.node_parent(cur) else {
                    break;
                };
                if let Some(mapped) = bone_map.get(parent).copied().flatten() {
                    matched_anc = Some(mapped);
                    break;
                }
                cur = parent;
            }
            if let Some(anc) = matched_anc {
                let mut rel = Mat4::IDENTITY;
                for &step in chain.iter().rev() {
                    rel *= outfit_rig.node_local_rest(step);
                }
                (anc, rel * ib)
            } else {
                (fallback_hips, ib)
            }
        };

        let mut created_instances = Vec::with_capacity(outfit_scene.instances.len());
        let mut created_geoms = Vec::with_capacity(outfit_scene.instances.len());
        for (inst_i, inst) in outfit_scene.instances.iter().enumerate() {
            let geom = &outfit_scene.geometries[inst.geometry];
            let mat_id = mat_remap[inst.material];
            let state = outfit_scene.instance_state(inst_i);
            let new_geom_id = if let Some((_, skin_id, rest_verts, infs)) = outfit_rig
                .gpu_bindings()
                .find(|entry| entry.0 == inst.geometry)
            {
                let skin_len = outfit_rig.palette(skin_id).len();
                let mut joint_nodes = Vec::with_capacity(skin_len);
                let mut inv_binds = Vec::with_capacity(skin_len * 16);
                for j in 0..skin_len {
                    let Some((o_node, ib)) = outfit_rig.skin_joint_bind(skin_id, j) else {
                        joint_nodes.push(fallback_hips);
                        inv_binds.extend_from_slice(&Mat4::IDENTITY.to_cols_array());
                        continue;
                    };
                    let (mapped, ib_eff) = resolve_outfit_joint(o_node, ib);
                    joint_nodes.push(mapped);
                    inv_binds.extend_from_slice(&ib_eff.to_cols_array());
                }
                let mut flat_joints = Vec::with_capacity(infs.len() * 4);
                let mut flat_weights = Vec::with_capacity(infs.len() * 4);
                for inf in infs {
                    flat_joints.extend_from_slice(&inf.joints);
                    flat_weights.extend_from_slice(&inf.weights);
                }
                let verts_f32: &[f32] = bytemuck::cast_slice(rest_verts);
                let receipt = self.attach_skinned_mesh(
                    SidecarSkinSpec {
                        material: mat_id,
                        actor_id: Some(actor_id),
                        skin_id: None,
                        joint_nodes,
                        inverse_bind_matrices: inv_binds,
                        joint_count: Some(skin_len),
                        transform: Some(actor_placement.to_cols_array()),
                        state: Some(state),
                    },
                    verts_f32,
                    &geom.indices,
                    &flat_joints,
                    &flat_weights,
                )?;
                created_instances.push(receipt.instance_id);
                receipt.geometry_id
            } else {
                let g = Geometry {
                    vertices: geom.vertices.clone(),
                    indices: geom.indices.clone(),
                };
                let b = g.bounds();
                let mesh = GlMesh::new(&self.gl, &g, None, false, &mut self.state)?;
                self.content
                    .plan
                    .sync_single_models_to_scene(&mut self.content.scene);
                self.clear_mega_batches();
                let c = &mut self.content;
                let gid = c.scene.geometries.len();
                c.scene.geometries.push(g);
                c.meshes.push(mesh);
                c.morphs.resize_with(gid + 1, || None);
                c.skins.ensure_geometry_len(gid + 1);
                c.plan.push_geometry_bound(b);
                let iid = c.scene.instances.len();
                c.scene.instances.push(Instance {
                    geometry: gid,
                    material: mat_id,
                    transform: actor_placement * inst.transform,
                });
                c.scene.set_instance_state(iid, state)?;
                c.plan.add_instance(&c.scene, iid);
                c.invalidate_models_vbo();
                created_instances.push(iid);
                gid
            };
            if let Some(morph_data) = outfit_scene
                .gpu_morph_targets
                .get_mut(inst.geometry)
                .and_then(Option::take)
            {
                self.set_morph_targets(new_geom_id, morph_data)?;
                let m_names = outfit_rig
                    .morph_target_names()
                    .get(&inst.geometry)
                    .cloned()
                    .unwrap_or_default();
                self.content.actors[actor_id]
                    .sidecar_morph_geoms
                    .push((new_geom_id, m_names));
            }
            created_geoms.push(new_geom_id);
        }
        self.content.actors[actor_id]
            .attached_outfits
            .push(crate::world::AttachedOutfit {
                instance_ids: created_instances.clone(),
                geom_ids: created_geoms,
                spring_tag,
            });
        Ok(created_instances)
    }

    /// Detach one or all sidecar outfits previously attached onto `actor_id`, hiding their
    /// instances, destroying their sidecar GPU skins/morph forwarding, and cleanly removing their
    /// appended outfit `SpringBone` chains, colliders, and trailing nodes.
    ///
    /// # Errors
    /// Rejects unknown actors.
    #[allow(dead_code)]
    #[inline(never)]
    pub fn detach_outfit(
        &mut self,
        actor_id: usize,
        instance_ids: Option<&[usize]>,
    ) -> Result<usize> {
        let c = &mut self.content;
        crate::scene::check(actor_id < c.actors.len(), "unknown actor")?;
        let filter: Option<&[usize]> = instance_ids.filter(|s| !s.is_empty());
        let mut detached_insts: Vec<usize> = Vec::new();
        let mut detached_geoms: Vec<usize> = Vec::new();
        let mut spring_tags: Vec<Option<u32>> = Vec::new();
        let mut kept = Vec::new();
        for outfit in std::mem::take(&mut c.actors[actor_id].attached_outfits) {
            let matches = match filter {
                Some(ids) => outfit.instance_ids.iter().any(|id| ids.contains(id)),
                None => true,
            };
            if matches {
                detached_insts.extend_from_slice(&outfit.instance_ids);
                detached_geoms.extend_from_slice(&outfit.geom_ids);
                spring_tags.push(outfit.spring_tag);
            } else {
                kept.push(outfit);
            }
        }
        c.actors[actor_id].attached_outfits = kept;
        if let Some(ids) = filter {
            for &inst_id in ids {
                if !detached_insts.contains(&inst_id) {
                    detached_insts.push(inst_id);
                }
            }
        }
        for &inst_id in &detached_insts {
            if inst_id < c.scene.instances.len() {
                let mut st = c.scene.instance_state(inst_id);
                st.visible = false;
                let _ = c.scene.set_instance_state(inst_id, st);
                let g = c.scene.instances[inst_id].geometry;
                if !detached_geoms.contains(&g) {
                    detached_geoms.push(g);
                }
            }
        }
        c.actors[actor_id]
            .sidecar_morph_geoms
            .retain(|(g, _)| !detached_geoms.contains(g));
        for sidecar in &mut c.skins.sidecars {
            if sidecar.active
                && sidecar.actor == actor_id
                && (detached_insts.contains(&sidecar.instance_idx)
                    || detached_geoms.contains(&sidecar.geom_idx))
            {
                sidecar.destroy(&self.gl);
                sidecar.active = false;
                sidecar.binds.clear();
                sidecar.packed_bytes.clear();
                sidecar.extents.clear();
                if let Some(slot) = c.skins.streams.get_mut(sidecar.geom_idx) {
                    *slot = None;
                }
            }
        }
        if let Some(rig) = c.actors[actor_id].rig.as_mut() {
            if filter.is_none() {
                rig.detach_sidecar_spring_bones(None);
            } else {
                for tag in spring_tags.into_iter().flatten() {
                    rig.detach_sidecar_spring_bones(Some(tag));
                }
            }
        }
        c.previous = None;
        Ok(detached_insts.len())
    }

    #[cfg(feature = "extras")]
    #[allow(dead_code, clippy::cast_precision_loss)]
    fn render_offscreen_view(
        &mut self,
        fbo: &WebGlFramebuffer,
        view: &View,
        width: u32,
        height: u32,
        skip_tex_id: Option<usize>,
        clear_rgba: [f32; 4],
    ) -> Result<()> {
        let wgpu_vp = view.view_projection();
        let gl_vp = to_gl_clip(wgpu_vp);
        let eye = view.eye();
        let camera = Camera::default();
        let mut frame = Frame::new(camera, self.content.extent, [width, height], true);
        frame.set_gl_view_proj(wgpu_vp, gl_vp, eye, None);
        frame.eye[..3].copy_from_slice(&eye.to_array());
        frame.options = [
            1.0 / (width.max(1) as f32),
            1.0 / (height.max(1) as f32),
            0.0,
            (width.max(1) as f32) / (height.max(1) as f32),
        ];

        self.write_frame_ubo_slice(&frame);
        self.last_gl_frame = None;

        let c = &mut self.content;
        c.plan.sync_single_models_to_scene(&mut c.scene);
        c.plan
            .collect_compact_mvp(&c.scene, wgpu_vp, gl_vp, eye, &[], true);
        upload_instance_stream(&self.gl, c, false, &mut self.state)?;
        self.update_tile_grid_texture(wgpu_vp, eye)?;
        if self.content.plan.has_lit || self.content.scene.materials.iter().any(|m| !m.unlit) {
            self.ensure_shadow_targets()?;
        }

        self.state.flush();
        self.gl.bind_framebuffer(GL::FRAMEBUFFER, Some(fbo));
        self.gl.viewport(0, 0, gl_i32(width), gl_i32(height));
        self.gl
            .clear_color(clear_rgba[0], clear_rgba[1], clear_rgba[2], clear_rgba[3]);
        self.state.restore_default_pipeline_state(&self.gl);
        self.state.flush();
        self.gl.clear(GL::COLOR_BUFFER_BIT | GL::DEPTH_BUFFER_BIT);
        self.gl.clear_color(0.0, 0.0, 0.0, 0.0);

        self.draw_mega_batches(camera, skip_tex_id)?;
        let batch_count = self.content.plan.batches.len();
        for batch_idx in 0..batch_count {
            let mat_idx = self.content.plan.batches[batch_idx].material;
            if let Some(skip) = skip_tex_id
                && self.content.surfaces.materials[mat_idx]
                    .maps
                    .contains(&Some(skip))
            {
                continue;
            }
            self.draw_main_batch(batch_idx, camera, 0.0, gl_vp, false, false)?;
        }
        #[cfg(not(feature = "extras"))]
        let _ = wgpu_vp;
        #[cfg(feature = "extras")]
        {
            self.render_line_batches()?;
            self.render_sprite_batches(wgpu_vp)?;
            self.render_particle_batches(wgpu_vp)?;
        }
        #[cfg(feature = "extras")]
        self.render_splats(wgpu_vp, eye, [width, height])?;
        #[cfg(not(feature = "extras"))]
        let _ = eye;
        self.state.restore_default_pipeline_state(&self.gl);
        self.state.flush();

        self.gl.bind_framebuffer(GL::FRAMEBUFFER, None);
        self.gl
            .viewport(0, 0, gl_i32(self.size[0]), gl_i32(self.size[1]));
        self.content.previous = None;
        self.last_tile_key = None;
        Ok(())
    }

    /// Render the live scene off-screen from `view` directly into `scene.textures[tex_id]`
    /// (resizing the GPU texture if needed and skipping materials that sample `tex_id` to
    /// prevent feedback loops), then restore the main framebuffer.
    #[allow(dead_code)]
    #[cfg(feature = "extras")]
    pub fn render_to_texture(
        &mut self,
        tex_id: usize,
        view: &View,
        width: u32,
        height: u32,
    ) -> Result<()> {
        crate::scene::check(
            tex_id < self.content.scene.textures.len(),
            "render_to_texture index out of range",
        )?;
        check_size(self.max_texture_size, [width, height])?;
        let sampler = self.content.scene.texture_sampler(tex_id);

        let (tex_handle, tex_tag) = {
            let slot = &mut self.content.surfaces.textures[tex_id];
            let use_linear = slot.srgb.is_none() && slot.linear.is_some();
            let internal = if use_linear {
                GL::RGBA8
            } else {
                GL::SRGB8_ALPHA8
            };
            let target = if use_linear {
                &mut slot.linear
            } else {
                &mut slot.srgb
            };
            let need_alloc = target.is_none() || slot.width != width || slot.height != height;
            if let Some((_, existing_tag)) = target {
                self.state.unbind_texture_tag(&self.gl, *existing_tag);
            }
            if need_alloc {
                let handle = if let Some((existing, _)) = target.as_ref() {
                    existing.clone()
                } else {
                    self.gl
                        .create_texture()
                        .context("failed to allocate RTT color texture")?
                };
                let unit = self.state.flush_active_unit();
                self.state.tex_tags[unit] = u64::MAX;
                self.gl.bind_texture(GL::TEXTURE_2D, Some(&handle));
                self.gl
                    .tex_image_2d_with_i32_and_i32_and_i32_and_format_and_type_and_opt_u8_array(
                        GL::TEXTURE_2D,
                        0,
                        gl_i32(internal),
                        gl_i32(width),
                        gl_i32(height),
                        0,
                        GL::RGBA,
                        GL::UNSIGNED_BYTE,
                        None,
                    )
                    .map_err(|err| js_err("RTT texture allocation failed", err))?;
                apply_texture_sampler_mip(&self.gl, sampler, false, 1.0);
                self.gl.bind_texture(GL::TEXTURE_2D, None);
                self.state.tex_tags[unit] = 0;
                let tag = if let Some((_, old_tag)) = target.as_ref() {
                    *old_tag
                } else {
                    self.state.alloc_tag()
                };
                *target = Some((handle.clone(), tag));
                slot.width = width;
                slot.height = height;
                (handle, tag)
            } else {
                let (h, t) = target.as_ref().expect("RTT texture initialized");
                (h.clone(), *t)
            }
        };

        self.state.unbind_texture_tag(&self.gl, tex_tag);
        if self.rtt.is_none() {
            self.rtt = Some(GlRttCache::new(&self.gl, width, height)?);
        }
        let rtt = self.rtt.as_mut().expect("RTT cache initialized");
        rtt.ensure_depth(&self.gl, width, height);
        let rtt_fbo = rtt.fbo.clone();
        self.gl.bind_framebuffer(GL::FRAMEBUFFER, Some(&rtt_fbo));
        self.gl.framebuffer_texture_2d(
            GL::FRAMEBUFFER,
            GL::COLOR_ATTACHMENT0,
            GL::TEXTURE_2D,
            Some(&tex_handle),
            0,
        );
        self.gl.framebuffer_renderbuffer(
            GL::FRAMEBUFFER,
            GL::DEPTH_ATTACHMENT,
            GL::RENDERBUFFER,
            Some(&rtt.depth_rbo),
        );
        let status = self.gl.check_framebuffer_status(GL::FRAMEBUFFER);
        if status != GL::FRAMEBUFFER_COMPLETE {
            self.gl.bind_framebuffer(GL::FRAMEBUFFER, None);
            let _ = status;
            return Err(anyhow!("RTT framebuffer incomplete"));
        }
        let sky = self.content.scene.environment.sky_color;
        self.render_offscreen_view(
            &rtt_fbo,
            view,
            width,
            height,
            Some(tex_id),
            [sky[0], sky[1], sky[2], 1.0],
        )
    }

    /// Allocate an offscreen WebGL 2 render target (with optional sampleable depth texture)
    /// and return its slot ID (`0..MAX_USER_RENDER_TARGETS`).
    ///
    /// # Errors
    /// Rejects invalid dimensions, exhausted render target slots, or WebGL framebuffer errors.
    #[allow(dead_code)]
    pub fn create_render_target(&mut self, desc: &RenderTargetDesc) -> Result<usize> {
        desc.validate()?;
        check_size(self.max_texture_size, [desc.width, desc.height])?;
        let free_slot = self.render_targets.iter().position(Option::is_none);
        crate::scene::check(
            free_slot.is_some() || self.render_targets.len() < MAX_USER_RENDER_TARGETS,
            "maximum user render targets reached",
        )?;
        let rt = GlUserRenderTarget::new(
            &self.gl,
            desc,
            self.has_float_rt,
            self.has_half_float_rt,
            self.samples,
            &mut self.state,
        )?;
        if let Some(id) = free_slot {
            self.render_targets[id] = Some(rt);
            Ok(id)
        } else {
            let id = self.render_targets.len();
            self.render_targets.push(Some(rt));
            Ok(id)
        }
    }

    /// Resize an existing user-allocated render target in place, preserving its slot ID and format.
    #[allow(dead_code)]
    pub fn resize_render_target(&mut self, id: usize, width: u32, height: u32) -> Result<()> {
        let mut desc = self
            .render_targets
            .get(id)
            .and_then(Option::as_ref)
            .ok_or_else(|| anyhow!("unknown render target id"))?
            .desc
            .clone();
        if desc.width == width && desc.height == height {
            return Ok(());
        }
        desc.width = width;
        desc.height = height;
        desc.validate()?;
        check_size(self.max_texture_size, [width, height])?;
        let replacement = GlUserRenderTarget::new(
            &self.gl,
            &desc,
            self.has_float_rt,
            self.has_half_float_rt,
            self.samples,
            &mut self.state,
        )?;
        if let Some(old) = self.render_targets[id].replace(replacement) {
            for &(_, tag, _, _) in &old.color_attachments {
                self.state.unbind_texture_tag(&self.gl, tag);
            }
            if let Some((_, dtag)) = old.depth_tex {
                self.state.unbind_texture_tag(&self.gl, dtag);
            }
            old.destroy(&self.gl);
        }
        self.content.previous = None;
        Ok(())
    }

    /// Destroy a user-allocated render target and release its GPU framebuffer and textures.
    #[allow(dead_code)]
    pub fn destroy_render_target(&mut self, id: usize) {
        if let Some(slot) = self.render_targets.get_mut(id)
            && let Some(old) = slot.take()
        {
            for &(_, tag, _, _) in &old.color_attachments {
                self.state.unbind_texture_tag(&self.gl, tag);
            }
            if let Some((_, dtag)) = old.depth_tex {
                self.state.unbind_texture_tag(&self.gl, dtag);
            }
            old.destroy(&self.gl);
            self.content.previous = None;
        }
    }

    /// Execute a composable multi-pass [`RenderGraphCommand`] (target lifecycle, masked or
    /// material-overridden scene passes, and fullscreen raw-shader post/composite blits).
    ///
    /// # Errors
    /// Rejects invalid pass descriptors, unknown render target IDs, missing raw shader slots,
    /// or WebGL compilation and framebuffer errors.
    /// Write column-major world matrices (`16` floats/bone) for `nodes` of `actor_id` directly
    /// into `out` with zero JSON serialization.
    #[allow(dead_code)]
    pub fn query_bone_worlds_into(
        &mut self,
        actor_id: usize,
        nodes: &[u32],
        out: &mut [f32],
    ) -> Result<usize> {
        crate::scene::check(
            out.len() >= nodes.len() * 16,
            "output Float32Array too small for requested bone worlds",
        )?;
        Self::flush_actor_pose(&mut self.content, actor_id);
        let actor = self.content.actors.get(actor_id).context("unknown actor")?;
        for (i, &node) in nodes.iter().enumerate() {
            let mat = actor.bone_world(node as usize)?;
            out[i * 16..(i + 1) * 16].copy_from_slice(&mat.to_cols_array());
        }
        Ok(nodes.len())
    }

    /// Set the active index draw range of `geom_id` directly without JSON serialization.
    #[allow(dead_code)]
    pub fn set_geometry_draw_range(
        &mut self,
        geom_id: usize,
        start: usize,
        count: usize,
    ) -> Result<()> {
        let geom = self
            .content
            .scene
            .geometries
            .get(geom_id)
            .context("unknown geometry index")?;
        let end = start.checked_add(count).context("draw range overflow")?;
        crate::scene::check(
            end <= geom.indices.len(),
            "draw range exceeds geometry index count",
        )?;
        #[cfg(feature = "extras")]
        if self.content.mega_batches.iter().any(|mb| {
            mb.instances
                .iter()
                .any(|&i| self.content.scene.instances[i].geometry == geom_id)
        }) {
            self.clear_mega_batches();
        }
        let mesh = &mut self.content.meshes[geom_id];
        mesh.draw_start = start;
        mesh.draw_count = usize_i32(count);
        self.content.previous = None;
        Ok(())
    }

    /// Toggle a single instance's visibility directly without JSON serialization.
    #[allow(dead_code)]
    pub fn set_instance_visible(&mut self, index: usize, visible: bool) -> Result<()> {
        crate::scene::check(
            index < self.content.scene.instances.len(),
            "unknown instance index",
        )?;
        let cur = self.content.scene.instance_state(index);
        if cur.visible == visible {
            return Ok(());
        }
        self.clear_mega_batches();
        let mut next = cur;
        next.visible = visible;
        self.content.scene.set_instance_state(index, next)?;
        self.content.plan.disable_fast_paths();
        self.content.invalidate_models_vbo();
        self.content.previous = None;
        Ok(())
    }

    /// Update active visible range `[start..start + active_count)` out of `[start..start + capacity)`
    /// (for zero-JSON `InstancedMesh.count` pools).
    #[allow(dead_code)]
    pub fn set_instance_range_visible(
        &mut self,
        start: usize,
        active_count: usize,
        capacity: usize,
    ) -> Result<()> {
        let active = active_count.min(capacity);
        self.content
            .scene
            .set_instance_range_visible(start, capacity, active)?;
        self.clear_mega_batches();
        self.content.plan.disable_fast_paths();
        self.content.invalidate_models_vbo();
        self.content.previous = None;
        Ok(())
    }

    #[inline(never)]
    fn run_saved_graph_inner(
        &mut self,
        graph_id: usize,
        eff_sec: Option<f32>,
        eff_view: Option<[f32; 19]>,
        receipt: &mut RenderGraphReceipt,
        shadow_rendered: &mut bool,
    ) -> Result<()> {
        crate::scene::check(
            graph_id < MAX_SAVED_RENDER_GRAPHS,
            "render graph id out of range",
        )?;
        if let Some(sec) = eff_sec {
            crate::scene::check(sec.is_finite(), "non-finite run_graph seconds")?;
        }
        if let Some(v) = eff_view {
            crate::scene::check(v.iter().all(|x| x.is_finite()), "non-finite run_graph view")?;
        }
        let mut saved = self.saved_graphs[graph_id]
            .take()
            .ok_or_else(|| anyhow!("render graph id is not defined"))?;
        let mut run_res = self.maybe_pre_render_graph_shadows(
            &saved,
            eff_view,
            eff_sec.unwrap_or(0.0),
            shadow_rendered,
        );
        if run_res.is_ok() {
            for sub in &mut saved {
                run_res =
                    self.execute_render_graph_cmd(sub, eff_sec, eff_view, receipt, shadow_rendered);
                if run_res.is_err() {
                    break;
                }
            }
        }
        self.saved_graphs[graph_id] = Some(saved);
        run_res
    }

    /// Execute a saved render graph (`DefineGraph`) directly with zero JSON serialization.
    #[allow(dead_code)]
    pub fn run_saved_graph(
        &mut self,
        graph_id: usize,
        seconds: f32,
        view: Option<[f32; 19]>,
    ) -> Result<()> {
        if self.is_context_lost() {
            return Ok(());
        }
        self.content.poses_cursor = 0;
        self.content.poses_frame_orphaned = false;
        self.flush_all_actor_poses();
        let mut receipt = RenderGraphReceipt::default();
        let mut shadow_rendered = false;
        let res = self.run_saved_graph_inner(
            graph_id,
            Some(seconds),
            view,
            &mut receipt,
            &mut shadow_rendered,
        );
        self.state.flush();
        res
    }

    /// Patch the `view` override (`19` floats) on the `pass_index`-th `RenderPass` inside a saved
    /// render graph (e.g. live planar mirror reflection camera) with zero JSON serialization.
    #[allow(dead_code)]
    pub fn set_graph_pass_view(
        &mut self,
        graph_id: usize,
        pass_index: usize,
        view: Option<[f32; 19]>,
    ) -> Result<()> {
        crate::scene::check(
            graph_id < MAX_SAVED_RENDER_GRAPHS,
            "render graph id out of range",
        )?;
        if let Some(v) = view {
            crate::scene::check(v.iter().all(|x| x.is_finite()), "non-finite pass view")?;
        }
        let saved = self.saved_graphs[graph_id]
            .as_mut()
            .ok_or_else(|| anyhow!("render graph id is not defined"))?;
        #[allow(clippy::items_after_statements)]
        fn patch_pass(
            cmds: &mut [RenderGraphCommand],
            target_idx: usize,
            seen: &mut usize,
            view: Option<[f32; 19]>,
        ) -> bool {
            for cmd in cmds {
                match cmd {
                    RenderGraphCommand::RenderPass(desc) => {
                        if *seen == target_idx {
                            desc.view = view;
                            return true;
                        }
                        *seen += 1;
                    }
                    RenderGraphCommand::Execute { commands } => {
                        if patch_pass(commands, target_idx, seen, view) {
                            return true;
                        }
                    }
                    _ => {}
                }
            }
            false
        }
        let mut seen = 0usize;
        crate::scene::check(
            patch_pass(saved, pass_index, &mut seen, view),
            "render pass index out of range in saved graph",
        )?;
        Ok(())
    }

    #[inline(never)]
    #[allow(dead_code, clippy::needless_pass_by_value)]
    pub fn execute_render_graph(
        &mut self,
        mut cmd: RenderGraphCommand,
    ) -> Result<RenderGraphReceipt> {
        let mut receipt = RenderGraphReceipt::default();
        if self.is_context_lost() {
            return Ok(receipt);
        }
        self.flush_all_actor_poses();
        let mut shadow_rendered = false;
        let res =
            self.execute_render_graph_cmd(&mut cmd, None, None, &mut receipt, &mut shadow_rendered);
        self.state.flush();
        res?;
        Ok(receipt)
    }

    /// Shared directional shadow + CSM helper for render graph passes (default winding, no clips).
    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    fn render_graph_shadow_pass_once(
        &mut self,
        wgpu_vp: Mat4,
        gl_vp: Mat4,
        eye: Vec3,
        default_sun: Vec3,
        light_proj: [[f32; 4]; 4],
        has_spot_shadow: bool,
        seconds: f32,
        restore_front: u32,
        shadow_rendered: &mut bool,
    ) -> Result<()> {
        let saved_mask = self.content.scene.environment.active_layer_mask;
        let saved_override = self.content.scene.environment.override_material;
        let saved_clips = std::mem::take(&mut self.content.scene.environment.clip_planes);
        self.content.scene.environment.active_layer_mask = u32::MAX;
        self.content.scene.environment.override_material = None;
        self.state.cmd.front_face(GL::CW);
        if self.content.scene.environment.shadow_cascades >= 2 {
            let sun_dir = self
                .content
                .scene
                .environment
                .lights
                .iter()
                .find(|l| l.kind == LightKind::Directional)
                .map_or(default_sun, |l| -Vec3::from_array(l.normalized_direction()));
            let (csm_vp, csm_splits) = compute_csm_cascades(
                wgpu_vp,
                eye,
                self.content.extent,
                sun_dir,
                self.shadow_size,
                self.content.scene.environment.shadow_cascades,
            );
            self.csm_vp = csm_vp;
            self.csm_splits = csm_splits;
            self.upload_lights_ubo();
        } else if !saved_clips.is_empty() {
            self.upload_lights_ubo();
        }
        let res = self.render_shadow_pass(has_spot_shadow, light_proj, gl_vp, eye, seconds);
        self.content.scene.environment.clip_planes = saved_clips;
        self.content.scene.environment.active_layer_mask = saved_mask;
        self.content.scene.environment.override_material = saved_override;
        if !self.content.scene.environment.clip_planes.is_empty() {
            self.upload_lights_ubo();
        }
        self.state.cmd.front_face(restore_front);
        res?;
        *shadow_rendered = true;
        Ok(())
    }

    /// Supply explicit view and projection matrices (column-major) for `#pragma komyo_frame`
    /// `u_view` / `u_proj`, or pass `None` to derive orthonormal camera matrices from `u_vp` + `eye`.
    #[allow(dead_code)]
    pub fn set_camera_view_proj(&mut self, view_proj: Option<(Mat4, Mat4)>) {
        self.explicit_view_proj = view_proj;
    }

    /// Pre-render the main-camera directional shadow map once before planar-mirror / clipped passes
    /// so both mirror reflections and the main scene sample an uncorrupted shadow map.
    #[inline(never)]
    fn pre_render_graph_shadows(
        &mut self,
        main_v: [f32; 19],
        seconds: f32,
        shadow_rendered: &mut bool,
    ) -> Result<()> {
        if *shadow_rendered
            || !(self.content.scene.environment.shadow_auto_update
                || self.content.scene.environment.shadow_needs_update
                || self.shadow.is_none())
        {
            return Ok(());
        }
        if !self.content.scene.materials.iter().any(|m| !m.unlit) {
            return Ok(());
        }
        for actor_id in 0..self.content.actors.len() {
            Self::flush_actor_pose(&mut self.content, actor_id);
        }
        let vp = Mat4::from_cols_array(&[
            main_v[0], main_v[1], main_v[2], main_v[3], main_v[4], main_v[5], main_v[6], main_v[7],
            main_v[8], main_v[9], main_v[10], main_v[11], main_v[12], main_v[13], main_v[14],
            main_v[15],
        ]);
        let eye = Vec3::new(main_v[16], main_v[17], main_v[18]);
        let view = View::new(vp, eye)?;
        let wgpu_vp = view.view_projection();
        let gl_vp = to_gl_clip_upright(wgpu_vp);
        let mut frame = Frame::new(Camera::default(), self.content.extent, self.size, false);
        frame.eye[..3].copy_from_slice(&eye.to_array());
        frame.set_gl_view_proj(wgpu_vp, gl_vp, eye, self.explicit_view_proj);
        let default_sun = Vec3::new(frame.sun[0], frame.sun[1], frame.sun[2]);
        let (override_light_proj, has_spot_shadow) = self.compute_light_proj(true, default_sun);
        if let Some(lp) = override_light_proj {
            frame.light_proj = lp;
        }
        self.write_frame_ubo_slice(&frame);
        if self.lights_dirty {
            self.sync_lights_if_dirty()?;
        }
        self.render_graph_shadow_pass_once(
            wgpu_vp,
            gl_vp,
            eye,
            default_sun,
            frame.light_proj,
            has_spot_shadow,
            seconds,
            GL::CW,
            shadow_rendered,
        )
    }

    fn maybe_pre_render_graph_shadows(
        &mut self,
        cmds: &[RenderGraphCommand],
        override_view: Option<[f32; 19]>,
        seconds: f32,
        shadow_rendered: &mut bool,
    ) -> Result<()> {
        fn scan_cmds(
            cmds: &[RenderGraphCommand],
            saved_graphs: &[Option<Vec<RenderGraphCommand>>],
            depth: u8,
            has_mirror: &mut bool,
            main_view: &mut Option<[f32; 19]>,
        ) {
            if depth > 4 {
                return;
            }
            for c in cmds {
                match c {
                    RenderGraphCommand::RenderPass(d) => {
                        let is_m = d.clip_planes.as_ref().is_some_and(|p| !p.is_empty())
                            || d.front_face == Some(FrontFace::Cw);
                        if is_m {
                            *has_mirror = true;
                        } else if main_view.is_none() && d.view.is_some() {
                            *main_view = d.view;
                        }
                    }
                    RenderGraphCommand::Execute { commands } => {
                        scan_cmds(commands, saved_graphs, depth + 1, has_mirror, main_view);
                    }
                    RenderGraphCommand::RunGraph { id, view, .. } => {
                        if main_view.is_none() && view.is_some() {
                            *main_view = *view;
                        }
                        if let Some(Some(sub)) = saved_graphs.get(*id) {
                            scan_cmds(sub, saved_graphs, depth + 1, has_mirror, main_view);
                        }
                    }
                    _ => {}
                }
            }
        }
        if *shadow_rendered {
            return Ok(());
        }
        let mut has_mirror = false;
        let mut main_view = override_view;
        scan_cmds(cmds, &self.saved_graphs, 0, &mut has_mirror, &mut main_view);
        if !has_mirror {
            return Ok(());
        }
        if let Some(v) = main_view.or(self.last_main_view) {
            self.pre_render_graph_shadows(v, seconds, shadow_rendered)?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_lines)]
    fn execute_render_graph_cmd(
        &mut self,
        cmd: &mut RenderGraphCommand,
        override_seconds: Option<f32>,
        override_view: Option<[f32; 19]>,
        receipt: &mut RenderGraphReceipt,
        shadow_rendered: &mut bool,
    ) -> Result<()> {
        match cmd {
            RenderGraphCommand::CreateTarget(desc) => {
                let id = self.create_render_target(desc)?;
                receipt.created_targets.push(id);
            }
            RenderGraphCommand::ResizeTarget { id, width, height } => {
                self.resize_render_target(*id, *width, *height)?;
            }
            RenderGraphCommand::DestroyTarget { id } => {
                self.destroy_render_target(*id);
            }
            RenderGraphCommand::RenderPass(desc) => {
                self.execute_render_pass(desc, override_seconds, override_view, shadow_rendered)?;
                receipt.passes_executed += 1;
            }
            RenderGraphCommand::BlitPostPass(desc) => {
                self.execute_blit_post_pass(desc)?;
                receipt.passes_executed += 1;
            }
            RenderGraphCommand::GenerateMipmap { target, attachment } => {
                self.generate_render_target_mipmap(*target, attachment.unwrap_or(0))?;
            }
            RenderGraphCommand::ReadPixels {
                target,
                attachment,
                x,
                y,
                width,
                height,
            } => {
                let bytes = self.read_render_target_pixels(
                    *target,
                    attachment.unwrap_or(0),
                    *x,
                    *y,
                    *width,
                    *height,
                )?;
                receipt.read_pixels.push(bytes);
            }
            RenderGraphCommand::Execute { commands } => {
                self.maybe_pre_render_graph_shadows(
                    commands,
                    override_view,
                    override_seconds.unwrap_or(0.0),
                    shadow_rendered,
                )?;
                for sub in commands {
                    self.execute_render_graph_cmd(
                        sub,
                        override_seconds,
                        override_view,
                        receipt,
                        shadow_rendered,
                    )?;
                }
            }
            RenderGraphCommand::DefineGraph { id, commands } => {
                crate::scene::check(
                    *id < MAX_SAVED_RENDER_GRAPHS,
                    "render graph id out of range",
                )?;
                self.saved_graphs[*id] = Some(std::mem::take(commands));
            }
            RenderGraphCommand::RunGraph { id, seconds, view } => {
                self.run_saved_graph_inner(
                    *id,
                    (*seconds).or(override_seconds),
                    (*view).or(override_view),
                    receipt,
                    shadow_rendered,
                )?;
            }
        }
        Ok(())
    }

    /// Free GPU and CPU backing storage for a geometry (`kind == 0`) or 2D texture (`kind == 1`)
    /// while preserving slot indices across rapid VRM/outfit hot-swapping and context restore.
    #[allow(dead_code)]
    #[inline(never)]
    pub fn release_resource(&mut self, kind: u32, idx: usize) {
        if kind == 0 {
            if idx >= self.content.meshes.len() {
                return;
            }
            self.clear_mega_batches();
            self.state.unbind_vao(&self.gl);
            self.content.meshes[idx].release_gpu(&self.gl);
            if let Some(morph) = self.content.morphs.get_mut(idx).and_then(Option::take) {
                morph.destroy(&self.gl);
            }
            if let Some(stream) = self
                .content
                .skins
                .streams
                .get_mut(idx)
                .and_then(Option::take)
            {
                if let Some(vbo) = &stream.override_vbo {
                    self.gl.delete_buffer(Some(vbo));
                }
                if let GlSkinSource::Standalone { skin_id: sid } = stream.source
                    && let Some(st) = self.content.skins.standalone.get_mut(sid)
                {
                    if let Some(pos) = st.geom_indices.iter().position(|&g| g == idx) {
                        st.geom_indices.swap_remove(pos);
                    }
                    for entry in &mut st.geom_packed {
                        if entry.0 == idx {
                            entry.1.clear();
                            entry.3.clear();
                        }
                    }
                    if st.geom_indices.is_empty() {
                        st.palette.destroy(&self.gl);
                        st.palette.skin_matrices.clear();
                        st.geom_packed.clear();
                    }
                }
            }
            if let Some(g) = self.content.scene.geometries.get_mut(idx) {
                g.vertices = Vec::new();
                g.indices = Vec::new();
            }
            if let Some(ca) = self.content.scene.geometry_custom_attrs.get_mut(idx) {
                *ca = Vec::new();
            }
            for i in 0..self.content.scene.instances.len() {
                if self.content.scene.instances[i].geometry == idx {
                    let _ = self.set_instance_visible(i, false);
                }
            }
            self.content.invalidate_models_vbo();
        } else if kind == 1 {
            if let Some(slot) = self.content.surfaces.textures.get_mut(idx) {
                for tex_opt in [&mut slot.srgb, &mut slot.linear] {
                    if let Some((tex, tag)) = tex_opt.take() {
                        self.state.unbind_texture_tag(&self.gl, tag);
                        self.gl.delete_texture(Some(&tex));
                    }
                }
                slot.width = 0;
                slot.height = 0;
                slot.compressed = false;
            }
            if let Some(bmp) = self.retained_bitmaps.get_mut(idx).and_then(Option::take) {
                bmp.close();
            }
            if let Some(src) = self.retained_dom_sources.get_mut(idx) {
                *src = None;
            }
            if let Some(tex) = self.content.scene.textures.get_mut(idx) {
                tex.width = 1;
                tex.height = 1;
                tex.rgba = vec![255; 4];
            }
            if let Some(ct) = self.content.scene.compressed_textures.get_mut(idx) {
                *ct = None;
            }
            if let Some(fmt) = self.content.scene.texture_formats.get_mut(idx) {
                *fmt = TextureFormat2D::Rgba8;
            }
        }
        self.content.previous = None;
    }

    #[allow(clippy::too_many_lines)]
    fn execute_render_pass(
        &mut self,
        desc: &RenderPassDesc,
        override_seconds: Option<f32>,
        override_view: Option<[f32; 19]>,
        shadow_rendered: &mut bool,
    ) -> Result<()> {
        desc.validate()?;
        if let Some(mat_idx) = desc.override_material {
            crate::scene::check(
                mat_idx < self.content.scene.materials.len(),
                "render pass override_material index out of range",
            )?;
        }
        // Clipped / CW planar-mirror passes keep their authored reflected `desc.view`; normal
        // main passes honor top-level `RunGraph { view }` overrides so camera updates propagate.
        let is_mirror_or_clipped = desc.clip_planes.as_ref().is_some_and(|p| !p.is_empty())
            || desc.front_face == Some(FrontFace::Cw);
        let eff_seconds = override_seconds.unwrap_or(desc.seconds);
        let eff_view = if is_mirror_or_clipped {
            desc.view.or(override_view)
        } else {
            override_view.or(desc.view)
        };
        if !is_mirror_or_clipped && eff_view.is_some() {
            self.last_main_view = eff_view;
        }
        let view = if let Some(v) = eff_view {
            let vp = Mat4::from_cols_array(&[
                v[0], v[1], v[2], v[3], v[4], v[5], v[6], v[7], v[8], v[9], v[10], v[11], v[12],
                v[13], v[14], v[15],
            ]);
            let eye = Vec3::new(v[16], v[17], v[18]);
            Some(View::new(vp, eye)?)
        } else {
            None
        };
        let (target_fbo_id, target_size, target_color_tags, target_depth_tag) =
            if let Some(rt_id) = desc.target {
                let rt = self
                    .render_targets
                    .get(rt_id)
                    .and_then(Option::as_ref)
                    .ok_or_else(|| anyhow!("unknown render target id"))?;
                let tags: Vec<u64> = rt.color_attachments.iter().map(|a| a.1).collect();
                (
                    rt.draw_fbo_id(),
                    rt.size,
                    tags,
                    rt.depth_tex.as_ref().map(|(_, tag)| *tag),
                )
            } else {
                (0, self.size, Vec::new(), None)
            };

        for ctag in target_color_tags {
            self.state.unbind_texture_tag(&self.gl, ctag);
        }
        if let Some(dtag) = target_depth_tag {
            self.state.unbind_texture_tag(&self.gl, dtag);
        }

        let old_layer_mask = self.content.scene.environment.active_layer_mask;
        let old_override_mat = self.content.scene.environment.override_material;
        let saved_clip_planes = if let Some(planes) = &desc.clip_planes {
            let prev = std::mem::replace(
                &mut self.content.scene.environment.clip_planes,
                planes.clone(),
            );
            self.upload_lights_ubo();
            Some(prev)
        } else {
            None
        };
        if let Some(mask) = desc.layer_mask {
            self.content.scene.environment.active_layer_mask = mask;
        }
        if let Some(mat_idx) = desc.override_material {
            self.content.scene.environment.override_material = Some(mat_idx);
        }
        self.pass_color_write_override = desc.color_write;
        self.pass_stencil_override = desc.stencil;
        self.pass_fp_only = desc.layer_mask.is_some_and(|m| {
            (m & crate::FIRST_PERSON_LAYER) != 0 && (m & crate::THIRD_PERSON_LAYER) == 0
        });

        let gl_front = match desc.front_face.unwrap_or(FrontFace::Ccw) {
            FrontFace::Ccw => GL::CCW,
            FrontFace::Cw => GL::CW,
        };
        self.state.cmd.front_face(gl_front);
        let res = self.execute_render_pass_inner(
            desc,
            eff_seconds,
            target_fbo_id,
            target_size,
            view,
            override_view,
            is_mirror_or_clipped,
            shadow_rendered,
        );
        self.state.cmd.front_face(GL::CW);
        self.state.cmd.disable(GL::SCISSOR_TEST);
        self.pass_color_write_override = None;
        self.pass_stencil_override = None;
        self.pass_fp_only = false;
        if let Some(prev_clips) = saved_clip_planes {
            self.content.scene.environment.clip_planes = prev_clips;
            self.upload_lights_ubo();
        }

        if res.is_ok()
            && let Some(rt_id) = desc.target
            && let Some(rt) = self.render_targets.get_mut(rt_id).and_then(Option::as_mut)
        {
            if desc.color_write != Some(false) || desc.clear_color.is_some() {
                rt.msaa_color_dirty = true;
                if rt.mipmaps {
                    rt.mipmaps_dirty = true;
                }
            }
            if rt.depth_tex.is_some() {
                rt.msaa_depth_dirty = true;
            }
        }

        self.content.scene.environment.active_layer_mask = old_layer_mask;
        self.content.scene.environment.override_material = old_override_mat;
        self.content.previous = None;
        res
    }

    #[inline(never)]
    fn bind_and_clear_target(
        &mut self,
        desc: &RenderPassDesc,
        target_fbo_id: u32,
        target_size: [u32; 2],
    ) {
        self.state
            .cmd
            .bind_framebuffer(GL::FRAMEBUFFER, target_fbo_id);
        if let Some([vx, vy, vw, vh]) = desc.viewport {
            self.state
                .cmd
                .viewport(gl_i32(vx), gl_i32(vy), gl_i32(vw), gl_i32(vh));
        } else {
            self.state
                .cmd
                .viewport(0, 0, gl_i32(target_size[0]), gl_i32(target_size[1]));
        }
        if let Some([sx, sy, sw, sh]) = desc.scissor {
            self.state.cmd.enable(GL::SCISSOR_TEST);
            self.state
                .cmd
                .scissor(gl_i32(sx), gl_i32(sy), gl_i32(sw), gl_i32(sh));
        } else {
            self.state.cmd.disable(GL::SCISSOR_TEST);
        }
        self.state.restore_default_pipeline_state(&self.gl);

        let mut clear_bits = 0u32;
        if let Some(rgba) = desc.clear_color {
            self.state.set_color_write(&self.gl, true);
            self.state
                .cmd
                .clear_color(rgba[0], rgba[1], rgba[2], rgba[3]);
            clear_bits |= GL::COLOR_BUFFER_BIT;
        }
        if let Some(depth) = desc.clear_depth {
            self.state.set_depth_write(&self.gl, true);
            self.state.cmd.clear_depth(depth);
            clear_bits |= GL::DEPTH_BUFFER_BIT;
        }
        if let Some(stencil_val) = desc.clear_stencil {
            self.state.stencil_state = None;
            self.state.cmd.clear_stencil(stencil_val);
            clear_bits |= GL::STENCIL_BUFFER_BIT;
        }
        if clear_bits != 0 {
            self.state.cmd.clear(clear_bits);
        }
        if desc.clear_color.is_some() {
            self.state.cmd.clear_color(0.0, 0.0, 0.0, 0.0);
        }
        if desc.clear_depth.is_some() {
            self.state.cmd.clear_depth(1.0);
        }
        if desc.clear_stencil.is_some() {
            self.state.cmd.clear_stencil(0);
        }
    }

    #[allow(clippy::too_many_lines, clippy::too_many_arguments)]
    fn execute_render_pass_inner(
        &mut self,
        desc: &RenderPassDesc,
        eff_seconds: f32,
        target_fbo_id: u32,
        target_size: [u32; 2],
        view: Option<View>,
        override_view: Option<[f32; 19]>,
        is_mirror_or_clipped: bool,
        shadow_rendered: &mut bool,
    ) -> Result<()> {
        if desc.layer_mask == Some(0) {
            self.bind_and_clear_target(desc, target_fbo_id, target_size);
            return Ok(());
        }
        #[cfg(feature = "extras")]
        if let Some(motion) = &self.content.animation {
            self.content
                .plan
                .sync_single_models_to_scene(&mut self.content.scene);
            motion.pose(&mut self.content.scene, eff_seconds);
            self.content.plan.refresh_bounds_fast(&self.content.scene);
            self.content.invalidate_models_vbo();
        }
        for actor_id in 0..self.content.actors.len() {
            Self::flush_actor_pose(&mut self.content, actor_id);
        }
        if self.content.plan.has_mega_groups()
            && (self.content.scene.environment.active_layer_mask != u32::MAX
                || self.content.scene.environment.override_material.is_some())
        {
            self.clear_mega_batches();
        }

        let camera = Camera {
            light: desc.light,
            wireframe: desc.wireframe,
            ..Camera::default()
        };
        let mut frame = Frame::new(
            Camera {
                yaw: camera.yaw + self.content.scene.front_yaw,
                ..camera
            },
            self.content.extent,
            target_size,
            true,
        );
        if let Some(v) = view {
            frame.view_proj = v.view_projection().to_cols_array_2d();
            frame.eye[..3].copy_from_slice(&v.eye().to_array());
        }
        let any_lit = camera.light == 3
            || desc.override_material.map_or_else(
                || self.content.scene.materials.iter().any(|m| !m.unlit),
                |m| !self.content.scene.materials[m].unlit,
            );
        let default_sun = Vec3::new(frame.sun[0], frame.sun[1], frame.sun[2]);
        let (override_light_proj, has_spot_shadow) = self.compute_light_proj(any_lit, default_sun);
        if let Some(light_proj) = override_light_proj {
            frame.light_proj = light_proj;
        }

        let wgpu_vp = Mat4::from_cols_array_2d(&frame.view_proj);
        let gl_vp = to_gl_clip_upright(wgpu_vp);
        let eye = Vec3::new(frame.eye[0], frame.eye[1], frame.eye[2]);

        let mut gl_frame = frame;
        gl_frame.options[2] = if desc.target.is_none() && desc.output_srgb == Some(true) {
            1.0
        } else {
            0.0
        };
        gl_frame.set_gl_view_proj(
            wgpu_vp,
            gl_vp,
            eye,
            if is_mirror_or_clipped {
                None
            } else {
                self.explicit_view_proj
            },
        );
        self.write_frame_ubo_slice(&gl_frame);

        if self.lights_dirty {
            self.sync_lights_if_dirty()?;
        }

        self.update_tile_grid_texture(wgpu_vp, eye)?;

        // Never trigger directional shadow-map rendering from a planar mirror reflection or
        // clip-plane pass using the reflected camera; if a standalone mirror pass runs on frame 0
        // with no shadow map yet, pre-render shadows from the last/unclipped main view first.
        if is_mirror_or_clipped
            && !*shadow_rendered
            && any_lit
            && !camera.wireframe
            && self.shadow.is_none()
            && let Some(main_v) = self.last_main_view.or(override_view)
        {
            self.pre_render_graph_shadows(main_v, eff_seconds, shadow_rendered)?;
            self.write_frame_ubo_slice(&gl_frame);
        }
        let want_shadow_pass = !is_mirror_or_clipped
            && !*shadow_rendered
            && desc.override_material.is_none()
            && desc.color_write != Some(false)
            && any_lit
            && !camera.wireframe
            && (self.content.scene.environment.shadow_auto_update
                || self.content.scene.environment.shadow_needs_update
                || self.shadow.is_none());
        if want_shadow_pass {
            let restore_front = match desc.front_face.unwrap_or(FrontFace::Ccw) {
                FrontFace::Ccw => GL::CCW,
                FrontFace::Cw => GL::CW,
            };
            self.render_graph_shadow_pass_once(
                wgpu_vp,
                gl_vp,
                eye,
                Vec3::new(frame.sun[0], frame.sun[1], frame.sun[2]),
                frame.light_proj,
                has_spot_shadow,
                eff_seconds,
                restore_front,
                shadow_rendered,
            )?;
        }

        {
            let force_normals = cfg!(not(feature = "extras")) || desc.color_write != Some(false);
            let c = &mut self.content;
            c.plan.sync_single_models_to_scene(&mut c.scene);
            c.plan
                .collect_compact_mvp(&c.scene, wgpu_vp, gl_vp, eye, &[], force_normals);
            upload_instance_stream(&self.gl, c, false, &mut self.state)?;
        }
        if any_lit || self.content.plan.has_lit {
            self.ensure_shadow_targets()?;
        }
        if self.active_raw_shaders > 0 {
            self.resolve_scene_raw_rt_deps(desc.target);
        }

        self.bind_and_clear_target(desc, target_fbo_id, target_size);
        if let Some(cw) = desc.color_write {
            self.state.set_color_write(&self.gl, cw);
        }
        if let Some(st) = desc.stencil {
            self.state.set_stencil(&self.gl, Some(st));
        }

        self.depth_prepass_invariant = desc.clear_depth.is_none();
        let pass_res = (|| -> Result<()> {
            self.draw_mega_batches(camera, None)?;
            let batch_count = self.content.plan.batches.len();
            let want_refraction = desc.color_write != Some(false)
                && !desc.wireframe
                && (self.content.plan.has_transmissive
                    || self
                        .batch_range_raw_needs(0..batch_count, TextureBindingSource::SceneColor));
            if want_refraction {
                let trans_start = if self.content.plan.has_transmissive {
                    self.content.plan.transmissive_range.start
                } else {
                    (0..batch_count)
                        .find(|&idx| {
                            self.content.scene.materials[self.content.plan.batches[idx].material]
                                .is_blended()
                        })
                        .unwrap_or(batch_count)
                };
                let mut any_deferred = false;
                for batch_idx in 0..trans_start {
                    if self.batch_range_raw_needs(
                        batch_idx..(batch_idx + 1),
                        TextureBindingSource::SceneColor,
                    ) {
                        any_deferred = true;
                    } else {
                        self.draw_main_batch(batch_idx, camera, eff_seconds, gl_vp, false, false)?;
                    }
                }
                self.resolve_refraction_from_pass(desc.target, target_size, desc.scissor)?;
                if any_deferred {
                    for batch_idx in 0..trans_start {
                        if self.batch_range_raw_needs(
                            batch_idx..(batch_idx + 1),
                            TextureBindingSource::SceneColor,
                        ) {
                            self.draw_main_batch(
                                batch_idx,
                                camera,
                                eff_seconds,
                                gl_vp,
                                true,
                                false,
                            )?;
                        }
                    }
                }
                for batch_idx in trans_start..batch_count {
                    self.draw_main_batch(batch_idx, camera, eff_seconds, gl_vp, true, false)?;
                }
            } else {
                for batch_idx in 0..batch_count {
                    self.draw_main_batch(batch_idx, camera, eff_seconds, gl_vp, false, false)?;
                }
            }
            if desc.override_material.is_none()
                && !desc.wireframe
                && (desc.layer_mask.is_none() || (desc.layer_mask.unwrap_or(u32::MAX) & 1) != 0)
            {
                self.render_line_batches()?;
                self.render_sprite_batches(wgpu_vp)?;
                self.render_point_batches()?;
                #[cfg(feature = "extras")]
                self.render_particle_batches(wgpu_vp)?;
                #[cfg(feature = "extras")]
                if desc.layer_mask.is_none() {
                    self.render_splats(wgpu_vp, eye, target_size)?;
                }
                #[cfg(not(feature = "extras"))]
                let _ = (eye, target_size);
            }
            Ok(())
        })();
        self.depth_prepass_invariant = false;
        self.state.restore_default_pipeline_state(&self.gl);
        pass_res
    }

    fn execute_blit_post_pass(&mut self, desc: &BlitPostPassDesc) -> Result<()> {
        desc.validate()?;
        let slot = desc.shader_slot;
        crate::scene::check(
            self.raw_shaders.get(slot).is_some_and(Option::is_some),
            "blit post shader slot is empty",
        )?;
        let (target_fbo_id, target_size, target_color_tags, target_depth_tag) =
            if let Some(rt_id) = desc.target {
                let rt = self
                    .render_targets
                    .get(rt_id)
                    .and_then(Option::as_ref)
                    .ok_or_else(|| anyhow!("unknown render target id"))?;
                let tags: Vec<u64> = rt.color_attachments.iter().map(|a| a.1).collect();
                (
                    rt.draw_fbo_id(),
                    rt.size,
                    tags,
                    rt.depth_tex.as_ref().map(|(_, tag)| *tag),
                )
            } else {
                (0, self.size, Vec::new(), None)
            };

        if !desc.uniforms.is_empty() {
            self.set_raw_shader_uniforms(slot, desc.uniforms.clone())?;
        }
        // Lazily resolve any dirty MSAA render targets sampled by this blit pass.
        self.resolve_blit_rt_deps(slot, &desc.textures, desc.target);

        for ctag in target_color_tags {
            self.state.unbind_texture_tag(&self.gl, ctag);
        }
        if let Some(dtag) = target_depth_tag {
            self.state.unbind_texture_tag(&self.gl, dtag);
        }

        if self.lights_dirty {
            self.sync_lights_if_dirty()?;
        }
        let mut blit_frame = self.last_gl_frame.unwrap_or_else(Frame::zeroed);
        blit_frame.options[2] = if desc.target.is_none() && desc.output_srgb == Some(true) {
            1.0
        } else {
            0.0
        };
        self.write_frame_ubo_slice(&blit_frame);

        let res = self.execute_blit_post_pass_inner(
            slot,
            target_fbo_id,
            target_size,
            desc.clear_color,
            desc.blend_mode,
            desc.color_write,
            desc.stencil,
            desc.viewport,
            desc.scissor,
            &desc.textures,
        );
        self.state.cmd.disable(GL::SCISSOR_TEST);
        self.state.restore_default_pipeline_state(&self.gl);

        if res.is_ok()
            && let Some(rt_id) = desc.target
            && let Some(rt) = self.render_targets.get_mut(rt_id).and_then(Option::as_mut)
        {
            if desc.color_write != Some(false) || desc.clear_color.is_some() {
                rt.msaa_color_dirty = true;
                if rt.mipmaps {
                    rt.mipmaps_dirty = true;
                }
            }
            if rt.depth_tex.is_some() {
                rt.msaa_depth_dirty = true;
            }
        }

        self.content.previous = None;
        res
    }

    #[allow(clippy::too_many_lines, clippy::too_many_arguments)]
    fn execute_blit_post_pass_inner(
        &mut self,
        slot: usize,
        target_fbo_id: u32,
        target_size: [u32; 2],
        clear_color: Option<[f32; 4]>,
        blend_mode: BlendMode,
        color_write: Option<bool>,
        stencil: Option<StencilState>,
        viewport: Option<[u32; 4]>,
        scissor: Option<[u32; 4]>,
        override_textures: &SmallMap<String, TextureBindingSource>,
    ) -> Result<()> {
        let raw = self
            .raw_shaders
            .get_mut(slot)
            .and_then(Option::as_mut)
            .context("blit post shader slot is empty")?;
        raw.ensure_blit_program(&self.gl, &mut self.state)?;
        let blit_slot = raw.blit_slot();
        let prog = raw.variants[blit_slot]
            .as_mut()
            .context("blit post shader program missing")?;
        let raw_desc = &raw.desc;
        let use_default_textures = override_textures.is_empty();
        let textures = if use_default_textures {
            &raw_desc.textures
        } else {
            override_textures
        };
        crate::scene::check(
            textures.len() <= TEX_UNITS,
            "blit post pass exceeds texture binding limit",
        )?;

        let active = ActiveProgram::Raw(prog.tag);
        if self.state.program != Some(active) {
            self.state.cmd.use_program(prog.id);
            self.state.program = Some(active);
        }
        if prog.dirty_uniforms != 0 {
            prog.upload_uniforms(&self.gl, &raw_desc.uniforms, &mut self.state);
        }

        self.state
            .cmd
            .bind_framebuffer(GL::FRAMEBUFFER, target_fbo_id);
        if let Some([vx, vy, vw, vh]) = viewport {
            self.state
                .cmd
                .viewport(gl_i32(vx), gl_i32(vy), gl_i32(vw), gl_i32(vh));
        } else {
            self.state
                .cmd
                .viewport(0, 0, gl_i32(target_size[0]), gl_i32(target_size[1]));
        }
        if let Some([sx, sy, sw, sh]) = scissor {
            self.state.cmd.enable(GL::SCISSOR_TEST);
            self.state
                .cmd
                .scissor(gl_i32(sx), gl_i32(sy), gl_i32(sw), gl_i32(sh));
        } else {
            self.state.cmd.disable(GL::SCISSOR_TEST);
        }
        if let Some(rgba) = clear_color {
            self.state.set_color_write(&self.gl, true);
            self.state
                .cmd
                .clear_color(rgba[0], rgba[1], rgba[2], rgba[3]);
            self.state.cmd.clear(GL::COLOR_BUFFER_BIT);
            self.state.cmd.clear_color(0.0, 0.0, 0.0, 0.0);
        }
        self.state.set_depth_test(&self.gl, false);
        self.state.set_depth_write(&self.gl, false);
        self.state
            .set_color_write(&self.gl, color_write.unwrap_or(true));
        self.state.set_stencil(&self.gl, stencil);
        self.state.set_polygon_offset_params(&self.gl, None);
        self.state.set_cull_mode(&self.gl, CullMode::None, true);
        self.state.set_blend_mode(&self.gl, blend_mode);
        self.state.set_alpha_to_coverage(&self.gl, false);

        let tex_env = RawTextureBindEnv {
            gl: &self.gl,
            render_targets: &self.render_targets,
            targets: self.targets.as_ref(),
            refraction: self.refraction.as_ref(),
            shadow: self.shadow.as_ref(),
            #[cfg(feature = "extras")]
            point_shadow: self.point_shadow.as_ref(),
            ibl_prefilter: self.ibl_prefilter.as_ref(),
            retained_bitmaps: &self.retained_bitmaps,
            white_tex: &self.white_tex,
            black_tex: &self.black_tex,
            white_3d_tex: &self.white_3d_tex,
        };
        let mut same_tex_keys = use_default_textures;
        if !same_tex_keys && prog.tex_slots.len() == textures.len() {
            same_tex_keys = true;
            let mut it_a = raw_desc.textures.iter();
            let mut it_b = textures.iter();
            while let (Some((ka, _)), Some((kb, _))) = (it_a.next(), it_b.next()) {
                if ka != kb {
                    same_tex_keys = false;
                    break;
                }
            }
        }
        if same_tex_keys && prog.tex_slots.len() == textures.len() {
            for (unit_idx, (&source, (loc_id, last_unit))) in
                textures.values().zip(prog.tex_slots.iter_mut()).enumerate()
            {
                if *loc_id == 0 {
                    continue;
                }
                let unit = usize_u32(unit_idx);
                bind_raw_texture_source(
                    &tex_env,
                    &mut self.content,
                    &mut self.state,
                    unit,
                    source,
                    false,
                )?;
                let unit_i = gl_i32(unit);
                if *last_unit != unit_i {
                    self.state.cmd.uniform_1i(*loc_id, unit_i);
                    *last_unit = unit_i;
                }
            }
        } else {
            for (unit_idx, (name, &source)) in textures.iter().enumerate() {
                let loc_id = prog.ensure_uniform_loc(&self.gl, name, &self.state);
                if loc_id == 0 {
                    continue;
                }
                let unit = usize_u32(unit_idx);
                bind_raw_texture_source(
                    &tex_env,
                    &mut self.content,
                    &mut self.state,
                    unit,
                    source,
                    false,
                )?;
                self.state.cmd.uniform_1i(loc_id, gl_i32(unit));
            }
        }

        self.state
            .bind_vao(&self.gl, self.empty_vao_tag, &self.empty_vao);
        self.state.cmd.draw_arrays(GL::TRIANGLES, 0, 3);
        Ok(())
    }

    fn resolve_rt_source(&mut self, src: TextureBindingSource, exclude: Option<usize>) {
        match src {
            TextureBindingSource::RenderTargetColor(id)
            | TextureBindingSource::RenderTargetAttachment { target: id, .. }
                if exclude != Some(id) =>
            {
                let att = match src {
                    TextureBindingSource::RenderTargetAttachment { attachment, .. } => attachment,
                    _ => 0,
                };
                let mut need_mips = false;
                if let Some(Some(rt)) = self.render_targets.get_mut(id) {
                    rt.resolve_msaa_parts(&self.gl, &mut self.state, true, false);
                    if rt.mipmaps
                        && rt.mipmaps_dirty
                        && rt.color_attachments.get(att).is_some_and(|a| a.3)
                    {
                        rt.mipmaps_dirty = false;
                        need_mips = true;
                    }
                }
                if need_mips {
                    let _ = self.generate_render_target_mipmap(id, att);
                }
            }
            TextureBindingSource::RenderTargetDepth(id) if exclude != Some(id) => {
                if let Some(Some(rt)) = self.render_targets.get_mut(id) {
                    rt.resolve_msaa_parts(&self.gl, &mut self.state, false, true);
                }
            }
            _ => {}
        }
    }

    fn resolve_scene_raw_rt_deps(&mut self, exclude: Option<usize>) {
        let mut deps: Vec<TextureBindingSource> = Vec::new();
        for batch in &self.content.plan.batches {
            if let Some(slot) = self.content.scene.materials[batch.material].raw_shader
                && let Some(Some(raw)) = self.raw_shaders.get(slot as usize)
            {
                for &src in raw.desc.textures.values() {
                    if matches!(
                        src,
                        TextureBindingSource::RenderTargetColor(_)
                            | TextureBindingSource::RenderTargetAttachment { .. }
                            | TextureBindingSource::RenderTargetDepth(_)
                    ) {
                        deps.push(src);
                    }
                }
            }
        }
        for src in deps {
            self.resolve_rt_source(src, exclude);
        }
    }

    fn resolve_blit_rt_deps(
        &mut self,
        slot: usize,
        override_textures: &SmallMap<String, TextureBindingSource>,
        exclude: Option<usize>,
    ) {
        let deps: Vec<TextureBindingSource> = if override_textures.is_empty() {
            self.raw_shaders
                .get(slot)
                .and_then(Option::as_ref)
                .map(|r| r.desc.textures.values().copied().collect())
                .unwrap_or_default()
        } else {
            override_textures.values().copied().collect()
        };
        for src in deps {
            self.resolve_rt_source(src, exclude);
        }
    }

    fn generate_render_target_mipmap(&mut self, target: usize, attachment: usize) -> Result<()> {
        if let Some(Some(rt)) = self.render_targets.get_mut(target) {
            rt.resolve_msaa_parts(&self.gl, &mut self.state, true, false);
        }
        let rt = self
            .render_targets
            .get(target)
            .and_then(Option::as_ref)
            .ok_or_else(|| anyhow!("unknown render target id"))?;
        let (tex, tag, _, filterable) = rt
            .color_attachments
            .get(attachment)
            .ok_or_else(|| anyhow!("render target attachment out of range"))?;
        crate::scene::check(
            *filterable,
            "cannot generate mipmaps for non-filterable render target attachment",
        )?;
        let tex = tex.clone();
        let tag = *tag;
        let unit = self.state.flush_active_unit();
        self.state.tex_tags[unit] = u64::MAX;
        self.gl.bind_texture(GL::TEXTURE_2D, Some(&tex));
        self.gl.tex_parameteri(
            GL::TEXTURE_2D,
            GL::TEXTURE_MIN_FILTER,
            GL::LINEAR_MIPMAP_LINEAR.cast_signed(),
        );
        self.gl.generate_mipmap(GL::TEXTURE_2D);
        self.gl.bind_texture(GL::TEXTURE_2D, None);
        self.state.tex_tags[unit] = 0;
        let _ = tag;
        Ok(())
    }

    #[inline(never)]
    fn prepare_readback(
        &mut self,
        target: Option<usize>,
        attachment: usize,
        rect: [u32; 4],
        max_pixels: u32,
    ) -> Result<(Option<WebGlFramebuffer>, RenderTargetFormat, bool, usize)> {
        let [x, y, width, height] = rect;
        let pixels = width
            .checked_mul(height)
            .context("read_pixels dimensions overflow")?;
        crate::scene::check(
            pixels > 0 && pixels <= max_pixels,
            "read_pixels count out of range",
        )?;
        let (fbo, bounds, fmt) = if let Some(rt_id) = target {
            if let Some(Some(rt)) = self.render_targets.get_mut(rt_id) {
                rt.resolve_msaa_parts(&self.gl, &mut self.state, true, false);
            }
            let rt = self
                .render_targets
                .get(rt_id)
                .and_then(Option::as_ref)
                .ok_or_else(|| anyhow!("unknown render target id"))?;
            let (_, _, att_fmt, _) = rt
                .color_attachments
                .get(attachment)
                .ok_or_else(|| anyhow!("render target attachment out of range"))?;
            (Some(rt.fbo.clone()), rt.size, *att_fmt)
        } else {
            (None, self.size, RenderTargetFormat::Rgba8Unorm)
        };
        crate::scene::check(
            x.saturating_add(width) <= bounds[0] && y.saturating_add(height) <= bounds[1],
            "read_pixels rectangle exceeds target bounds",
        )?;
        let read_as_float = match fmt {
            RenderTargetFormat::Rgba16Float
            | RenderTargetFormat::R16Float
            | RenderTargetFormat::Rg16Float => self.has_float_rt || self.has_half_float_rt,
            RenderTargetFormat::Rg32Float | RenderTargetFormat::Rgba32Float => self.has_float_rt,
            _ => false,
        };
        Ok((fbo, fmt, read_as_float, (pixels as usize) * 4))
    }

    #[inline(never)]
    fn read_pixels_view(
        &mut self,
        fbo: Option<&WebGlFramebuffer>,
        attachment: usize,
        rect: [u32; 4],
        gl_fmt: u32,
        gl_type: u32,
        dst: &js_sys::Object,
    ) -> Result<()> {
        let [x, y, width, height] = rect;
        self.state.flush();
        self.gl.bind_framebuffer(GL::FRAMEBUFFER, fbo);
        if fbo.is_some() {
            self.gl
                .read_buffer(GL::COLOR_ATTACHMENT0 + usize_u32(attachment));
        }
        let read_res = self.gl.read_pixels_with_array_buffer_view_and_dst_offset(
            gl_i32(x),
            gl_i32(y),
            gl_i32(width),
            gl_i32(height),
            gl_fmt,
            gl_type,
            dst,
            0,
        );
        if fbo.is_some() {
            self.gl.read_buffer(GL::COLOR_ATTACHMENT0);
        }
        self.gl.bind_framebuffer(GL::FRAMEBUFFER, None);
        read_res.map_err(|err| js_err("readPixels failed", err))
    }

    /// Zero-copy binary RGBA8 (`is_float == false`) or RGBA32F (`is_float == true`) readback
    /// directly into a JS typed array. Returns `0` on direct read, `1` if the target is float/half
    /// and needs a `Float32Array`, or `2` if the target is RGBA8 and needs a `Uint8Array`.
    #[allow(dead_code)]
    #[inline(never)]
    pub fn read_target_pixels_direct(
        &mut self,
        target: Option<usize>,
        attachment: usize,
        rect: [u32; 4],
        is_float: bool,
        dst: &js_sys::Object,
    ) -> Result<u32> {
        let (fbo, _fmt, read_as_float, _) =
            self.prepare_readback(target, attachment, rect, 16_777_216)?;
        if read_as_float != is_float {
            return Ok(if read_as_float { 1 } else { 2 });
        }
        self.read_pixels_view(
            fbo.as_ref(),
            attachment,
            rect,
            GL::RGBA,
            if is_float {
                GL::FLOAT
            } else {
                GL::UNSIGNED_BYTE
            },
            dst,
        )?;
        Ok(0)
    }

    #[allow(clippy::too_many_lines)]
    fn read_render_target_pixels(
        &mut self,
        target: Option<usize>,
        attachment: usize,
        x: u32,
        y: u32,
        width: u32,
        height: u32,
    ) -> Result<Vec<u8>> {
        let rect = [x, y, width, height];
        let (fbo, fmt, read_as_float, byte_len) = self.prepare_readback(
            target,
            attachment,
            rect,
            crate::render_graph::MAX_READ_PIXELS,
        )?;
        let mut out = vec![0u8; byte_len];
        if read_as_float {
            let mut fbuf = vec![0.0_f32; byte_len];
            let view = Float32Array::new_with_length(usize_u32(byte_len));
            self.read_pixels_view(
                fbo.as_ref(),
                attachment,
                rect,
                GL::RGBA,
                GL::FLOAT,
                view.as_ref(),
            )?;
            view.copy_to(&mut fbuf);
            for (dst, &v) in out.iter_mut().zip(&fbuf) {
                #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
                {
                    *dst = (v.clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
                }
            }
        } else if matches!(fmt, RenderTargetFormat::Rgba32Uint) {
            let mut ubuf = vec![0u32; byte_len];
            let view = Uint32Array::new_with_length(usize_u32(byte_len));
            self.read_pixels_view(
                fbo.as_ref(),
                attachment,
                rect,
                GL::RGBA_INTEGER,
                GL::UNSIGNED_INT,
                view.as_ref(),
            )?;
            view.copy_to(&mut ubuf);
            for (dst, &v) in out.iter_mut().zip(&ubuf) {
                *dst = u8::try_from(v.min(255)).unwrap_or(255);
            }
        } else {
            let view = Uint8Array::new_with_length(usize_u32(byte_len));
            self.read_pixels_view(
                fbo.as_ref(),
                attachment,
                rect,
                GL::RGBA,
                GL::UNSIGNED_BYTE,
                view.as_ref(),
            )?;
            view.copy_to(&mut out);
        }
        Ok(out)
    }

    /// Capture a 6-face dynamic cube-map reflection probe centered at `center` (`resolution`
    /// clamped to `32..=128`), convert to an equirectangular `HdrImage`, build a split-sum
    /// `GGX` `PMREM` + `SH9` `IblPrefilter`, mount it live, and return its scene texture ID.
    #[allow(
        dead_code,
        clippy::too_many_lines,
        clippy::cast_precision_loss,
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss
    )]
    #[cfg(feature = "extras")]
    pub fn capture_reflection_probe(&mut self, center: Vec3, resolution: u32) -> Result<usize> {
        const FACES: [(Vec3, Vec3); 6] = [
            (Vec3::X, Vec3::Y),
            (Vec3::NEG_X, Vec3::Y),
            (Vec3::Y, Vec3::NEG_Z),
            (Vec3::NEG_Y, Vec3::Z),
            (Vec3::Z, Vec3::Y),
            (Vec3::NEG_Z, Vec3::Y),
        ];
        crate::scene::check(center.is_finite(), "reflection probe center must be finite")?;
        let face_dim = resolution.clamp(32, 128);
        let dim_i = gl_i32(face_dim);
        let face_px = (face_dim as usize) * (face_dim as usize);

        if self.rtt.is_none() {
            self.rtt = Some(GlRttCache::new(&self.gl, face_dim, face_dim)?);
        }
        let rtt = self.rtt.as_mut().expect("RTT cache initialized");
        rtt.ensure_depth(&self.gl, face_dim, face_dim);
        let rtt_fbo = rtt.fbo.clone();
        let depth_rbo = rtt.depth_rbo.clone();

        let probe_tex = self
            .gl
            .create_texture()
            .context("failed to allocate probe capture texture")?;
        let unit = self.state.flush_active_unit();
        self.state.tex_tags[unit] = u64::MAX;
        self.gl.bind_texture(GL::TEXTURE_2D, Some(&probe_tex));
        let mut use_float = self.has_float_rt || self.has_half_float_rt;
        let internal = if use_float { GL::RGBA16F } else { GL::RGBA8 };
        self.gl
            .tex_storage_2d(GL::TEXTURE_2D, 1, internal, dim_i, dim_i);
        self.gl
            .tex_parameteri(GL::TEXTURE_2D, GL::TEXTURE_MIN_FILTER, gl_i32(GL::NEAREST));
        self.gl
            .tex_parameteri(GL::TEXTURE_2D, GL::TEXTURE_MAG_FILTER, gl_i32(GL::NEAREST));
        self.gl.bind_texture(GL::TEXTURE_2D, None);
        self.state.tex_tags[unit] = 0;

        self.gl.bind_framebuffer(GL::FRAMEBUFFER, Some(&rtt_fbo));
        self.gl.framebuffer_texture_2d(
            GL::FRAMEBUFFER,
            GL::COLOR_ATTACHMENT0,
            GL::TEXTURE_2D,
            Some(&probe_tex),
            0,
        );
        self.gl.framebuffer_renderbuffer(
            GL::FRAMEBUFFER,
            GL::DEPTH_ATTACHMENT,
            GL::RENDERBUFFER,
            Some(&depth_rbo),
        );
        if self.gl.check_framebuffer_status(GL::FRAMEBUFFER) != GL::FRAMEBUFFER_COMPLETE {
            self.gl.bind_framebuffer(GL::FRAMEBUFFER, None);
            self.gl.delete_texture(Some(&probe_tex));
            return Err(anyhow!("reflection probe framebuffer incomplete"));
        }

        let far = (self.content.extent.half.length() * 6.0).max(50.0);
        let near = (far * 0.001).clamp(0.02, 0.25);
        let proj = Mat4::perspective_rh(std::f32::consts::FRAC_PI_2, 1.0, near, far);
        let sky = self.content.scene.environment.sky_color;
        let clear_rgba = [sky[0], sky[1], sky[2], 1.0];

        let mut face_rgb: Vec<Vec<[f32; 3]>> = Vec::with_capacity(6);
        let mut face_bases: Vec<(Vec3, Vec3, Vec3)> = Vec::with_capacity(6);
        let f32_buf = Float32Array::new_with_length(usize_u32(face_px * 4));
        let mut f32_raw = vec![0.0_f32; face_px * 4];
        let mut u8_raw = vec![0_u8; face_px * 4];

        for &(fwd, up_hint) in &FACES {
            let right = fwd.cross(up_hint).normalize();
            let up = right.cross(fwd).normalize();
            face_bases.push((fwd, right, up));
            let view = View::new(proj * Mat4::look_at_rh(center, center + fwd, up), center)?;
            if let Err(err) =
                self.render_offscreen_view(&rtt_fbo, &view, face_dim, face_dim, None, clear_rgba)
            {
                self.gl.delete_texture(Some(&probe_tex));
                return Err(err);
            }
            self.gl.bind_framebuffer(GL::FRAMEBUFFER, Some(&rtt_fbo));
            let mut rgb = Vec::with_capacity(face_px);
            if use_float {
                let read_ok = self
                    .gl
                    .read_pixels_with_opt_array_buffer_view(
                        0,
                        0,
                        dim_i,
                        dim_i,
                        GL::RGBA,
                        GL::FLOAT,
                        Some(f32_buf.as_ref()),
                    )
                    .is_ok();
                if read_ok {
                    f32_buf.copy_to(&mut f32_raw);
                    for px in f32_raw.chunks_exact(4) {
                        rgb.push([
                            if px[0].is_finite() {
                                px[0].max(0.0)
                            } else {
                                0.0
                            },
                            if px[1].is_finite() {
                                px[1].max(0.0)
                            } else {
                                0.0
                            },
                            if px[2].is_finite() {
                                px[2].max(0.0)
                            } else {
                                0.0
                            },
                        ]);
                    }
                } else {
                    use_float = false;
                }
            }
            if !use_float {
                self.gl
                    .read_pixels_with_opt_u8_array(
                        0,
                        0,
                        dim_i,
                        dim_i,
                        GL::RGBA,
                        GL::UNSIGNED_BYTE,
                        Some(&mut u8_raw),
                    )
                    .map_err(|err| js_err("probe readPixels failed", err))?;
                for px in u8_raw.chunks_exact(4) {
                    rgb.push([
                        f32::from(px[0]) / 255.0,
                        f32::from(px[1]) / 255.0,
                        f32::from(px[2]) / 255.0,
                    ]);
                }
            }
            face_rgb.push(rgb);
        }

        self.gl.bind_framebuffer(GL::FRAMEBUFFER, None);
        self.gl.delete_texture(Some(&probe_tex));
        self.gl
            .viewport(0, 0, gl_i32(self.size[0]), gl_i32(self.size[1]));

        let eq_w = (face_dim * 2).clamp(64, 256);
        let eq_h = (eq_w / 2).max(32);
        let mut eq_rgb = Vec::with_capacity((eq_w as usize) * (eq_h as usize));
        let inv_w = 1.0 / (eq_w as f32);
        let inv_h = 1.0 / (eq_h as f32);
        let dim_u = face_dim as usize;
        let dim_max = (dim_u - 1) as f32;

        for py in 0..eq_h {
            let theta = ((py as f32 + 0.5) * inv_h) * std::f32::consts::PI;
            let sin_t = theta.sin();
            let cos_t = theta.cos();
            for px in 0..eq_w {
                let phi = ((px as f32 + 0.5) * inv_w - 0.5) * std::f32::consts::TAU;
                let dir = Vec3::new(sin_t * phi.cos(), cos_t, sin_t * phi.sin());
                let mut best_face = 0usize;
                let mut best_dot = f32::NEG_INFINITY;
                for (fi, &(fwd, _, _)) in face_bases.iter().enumerate() {
                    let d = dir.dot(fwd);
                    if d > best_dot {
                        best_dot = d;
                        best_face = fi;
                    }
                }
                let (_, right, up) = face_bases[best_face];
                let denom = best_dot.max(1e-6);
                let u = ((dir.dot(right) / denom) * 0.5 + 0.5).clamp(0.0, 1.0);
                let v = ((-dir.dot(up) / denom) * 0.5 + 0.5).clamp(0.0, 1.0);
                let fx = u * dim_max;
                let fy = v * dim_max;
                let x0 = (fx.floor() as usize).min(dim_u - 1);
                let y0 = (fy.floor() as usize).min(dim_u - 1);
                let x1 = (x0 + 1).min(dim_u - 1);
                let y1 = (y0 + 1).min(dim_u - 1);
                let tx = fx - (x0 as f32);
                let ty = fy - (y0 as f32);
                let face = &face_rgb[best_face];
                let c00 = face[y0 * dim_u + x0];
                let c10 = face[y0 * dim_u + x1];
                let c01 = face[y1 * dim_u + x0];
                let c11 = face[y1 * dim_u + x1];
                let mut out = [0.0_f32; 3];
                for ch in 0..3 {
                    let top = c00[ch] + (c10[ch] - c00[ch]) * tx;
                    let bot = c01[ch] + (c11[ch] - c01[ch]) * tx;
                    out[ch] = top + (bot - top) * ty;
                }
                eq_rgb.push(out);
            }
        }

        let hdr = HdrImage {
            width: eq_w,
            height: eq_h,
            rgb: eq_rgb,
        };
        let prefilter = hdr.build_pmrem_atlas(eq_w, eq_h, PMREM_MIPS);
        let rgbm_tex = hdr.to_rgbm_texture();
        let tex_id = self.add_texture(rgbm_tex, HdrImage::rgbm_sampler())?;
        self.content.scene.environment.hdr_env_texture = Some(tex_id);
        self.set_ibl_prefilter(prefilter)?;
        Ok(tex_id)
    }

    fn compute_light_proj(
        &self,
        any_lit: bool,
        default_sun: Vec3,
    ) -> (Option<[[f32; 4]; 4]>, bool) {
        let env = &self.content.scene.environment;
        let spot_shadow = env
            .spot_shadow_index
            .and_then(|idx| env.lights.get(usize::from(idx)))
            .filter(|l| l.kind == LightKind::Spot)
            .copied();
        let proj = if let Some(spot) = spot_shadow
            && any_lit
        {
            let pos = Vec3::from_array(spot.position);
            let dir = Vec3::from_array(spot.normalized_direction());
            let up = if dir.y.abs() > 0.99 { Vec3::Z } else { Vec3::Y };
            let fov = (spot.outer_cone * 2.0).clamp(0.1, std::f32::consts::PI - 0.05);
            let far = spot.range.max(0.5);
            let near = (far * 0.01).clamp(0.05, 0.5).min(far * 0.5);
            Some(
                (Mat4::perspective_rh(fov, 1.0, near, far) * Mat4::look_at_rh(pos, pos + dir, up))
                    .to_cols_array_2d(),
            )
        } else if let Some([min_x, max_x, min_y, max_y, near, far]) = env.shadow_bounds
            && any_lit
        {
            let raw_sun = env
                .lights
                .iter()
                .find(|l| l.kind == LightKind::Directional)
                .map_or(default_sun, |l| -Vec3::from_array(l.normalized_direction()));
            let sun = if raw_sun.length_squared() > 1e-8 {
                raw_sun.normalize()
            } else {
                Vec3::new(0.4, 0.85, 0.35).normalize()
            };
            let up = if sun.y.abs() > 0.99 { Vec3::Z } else { Vec3::Y };
            let target = self.content.extent.center;
            let mid_z = 0.5 * (near + far);
            let light_view = Mat4::look_at_rh(target + sun * mid_z, target, up);
            #[allow(clippy::cast_precision_loss)]
            let dim = self.shadow_size.max(1) as f32;
            let texel_x = (max_x - min_x) / dim;
            let texel_y = (max_y - min_y) / dim;
            let origin_ls = light_view.transform_point3(Vec3::ZERO);
            let dx = if texel_x > 1e-6 {
                origin_ls.x - (origin_ls.x / texel_x).floor() * texel_x
            } else {
                0.0
            };
            let dy = if texel_y > 1e-6 {
                origin_ls.y - (origin_ls.y / texel_y).floor() * texel_y
            } else {
                0.0
            };
            Some(
                (Mat4::orthographic_rh(min_x + dx, max_x + dx, min_y + dy, max_y + dy, near, far)
                    * light_view)
                    .to_cols_array_2d(),
            )
        } else if let Some(dir_light) = env.lights.iter().find(|l| l.kind == LightKind::Directional)
            && any_lit
        {
            let b = self.content.extent;
            let radius = b.half.length().max(0.0001);
            let sun = -Vec3::from_array(dir_light.normalized_direction());
            let up = if sun.y.abs() > 0.99 { Vec3::Z } else { Vec3::Y };
            Some(
                (Mat4::orthographic_rh(
                    -radius,
                    radius,
                    -radius,
                    radius,
                    0.01 * radius,
                    4.0 * radius,
                ) * Mat4::look_at_rh(b.center + sun * radius * 2.0, b.center, up))
                .to_cols_array_2d(),
            )
        } else {
            None
        };
        (proj, spot_shadow.is_some())
    }

    #[inline(never)]
    #[allow(clippy::too_many_lines)]
    pub fn render_from(&mut self, camera: Camera, seconds: f32, view: Option<View>) -> Result<()> {
        if self.is_context_lost() {
            return Ok(());
        }
        self.content.poses_cursor = 0;
        self.content.poses_frame_orphaned = false;
        #[cfg(feature = "extras")]
        if let Some(motion) = &self.content.animation {
            self.content
                .plan
                .sync_single_models_to_scene(&mut self.content.scene);
            motion.pose(&mut self.content.scene, seconds);
            self.content.plan.refresh_bounds_fast(&self.content.scene);
            self.content.invalidate_models_vbo();
            self.content.previous = None;
        }
        let mut frame = Frame::new(
            Camera {
                yaw: camera.yaw + self.content.scene.front_yaw,
                ..camera
            },
            self.content.extent,
            self.size,
            false,
        );
        if let Some(v) = view {
            frame.view_proj = v.view_projection().to_cols_array_2d();
            frame.eye[..3].copy_from_slice(&v.eye().to_array());
        }
        let any_lit = camera.light == 3
            || self.content.plan.has_lit
            || self.content.scene.materials.iter().any(|m| !m.unlit);
        let default_sun = Vec3::new(frame.sun[0], frame.sun[1], frame.sun[2]);
        let (override_light_proj, has_spot_shadow) = self.compute_light_proj(any_lit, default_sun);
        if let Some(light_proj) = override_light_proj {
            frame.light_proj = light_proj;
        }

        let wgpu_vp = Mat4::from_cols_array_2d(&frame.view_proj);
        let gl_vp = to_gl_clip(wgpu_vp);
        let eye = Vec3::new(frame.eye[0], frame.eye[1], frame.eye[2]);
        self.flush_all_actor_poses();
        let changed = self.content.previous != Some(frame);
        if changed {
            self.update_frame_state(camera, &frame, wgpu_vp, gl_vp)?;
        }

        if self.content.scene.environment.shadow_cascades >= 2
            && !camera.wireframe
            && any_lit
            && changed
        {
            let sun_dir = self
                .content
                .scene
                .environment
                .lights
                .iter()
                .find(|l| l.kind == LightKind::Directional)
                .map_or_else(
                    || Vec3::new(frame.sun[0], frame.sun[1], frame.sun[2]),
                    |l| -Vec3::from_array(l.normalized_direction()),
                );
            let (csm_vp, csm_splits) = compute_csm_cascades(
                wgpu_vp,
                eye,
                self.content.extent,
                sun_dir,
                self.shadow_size,
                self.content.scene.environment.shadow_cascades,
            );
            self.csm_vp = csm_vp;
            self.csm_splits = csm_splits;
            self.upload_lights_ubo();
        }
        self.update_tile_grid_texture(wgpu_vp, eye)?;

        let env = &self.content.scene.environment;
        let force_shadow = env.shadow_needs_update;
        let legacy_lit =
            env.lights.is_empty() && env.ambient_intensity <= 0.0 && env.ibl_intensity <= 0.0;
        let has_shadow_light = legacy_lit
            || has_spot_shadow
            || env.lights.iter().any(|l| l.kind == LightKind::Directional);
        let shadow_trigger = changed || force_shadow;
        let need_shadow = shadow_trigger
            && !camera.wireframe
            && has_shadow_light
            && (camera.light == 3 || self.content.plan.has_lit);
        if need_shadow {
            self.render_shadow_pass(has_spot_shadow, frame.light_proj, gl_vp, eye, seconds)?;
            // Restore camera-culled main-pass batches after collecting shadow casters.
            self.update_frame_state(camera, &frame, wgpu_vp, gl_vp)?;
        }

        #[cfg(feature = "extras")]
        {
            let need_point_shadow = shadow_trigger
                && !camera.wireframe
                && (camera.light == 3 || self.content.plan.has_lit)
                && self.active_point_shadow_light().is_some();
            if need_point_shadow {
                self.render_point_shadow_pass(force_shadow)?;
            }
        }

        if any_lit {
            self.ensure_shadow_targets()?;
        }
        self.render_main_pass(camera, seconds, wgpu_vp, gl_vp)?;
        self.resolve_and_finish(wgpu_vp, eye, seconds)?;
        self.state.flush();
        Ok(())
    }

    fn flush_actor_pose(c: &mut Resident, actor_id: usize) {
        if let Some(actor) = c.actors.get_mut(actor_id)
            && actor.flush_pose_gpu(&mut c.scene)
        {
            if let Some(Some(actor_skin)) = c.skins.actors.get_mut(actor_id) {
                for palette in &mut actor_skin.palettes {
                    actor.write_skin_palette(&palette.entries, &mut palette.skin_matrices);
                    palette.mark_dirty();
                }
                c.skins
                    .refresh_bounds_for_actor(actor, actor_id, &c.morphs, &mut c.plan);
            }
            c.skins
                .refresh_sidecars_for_actor(actor, actor_id, &c.morphs, &mut c.plan);
            Self::sync_bone_attachments(c, Some(actor_id));
        }
    }

    fn sync_bone_attachments(c: &mut Resident, only_actor: Option<usize>) {
        if c.bone_attachments.is_empty() {
            return;
        }
        let mut any_changed = false;
        for i in 0..c.bone_attachments.len() {
            let ba = c.bone_attachments[i];
            if only_actor.is_some_and(|a| a != ba.actor_id) {
                continue;
            }
            if let Some(actor) = c.actors.get(ba.actor_id)
                && let Ok(bw) = actor.bone_world(ba.node)
            {
                let world = bw * ba.offset;
                if affine(world)
                    && let Some(inst) = c.scene.instances.get_mut(ba.instance)
                {
                    inst.transform = world;
                    any_changed = true;
                }
            }
        }
        if any_changed {
            c.plan.refresh_bounds_fast(&c.scene);
            c.invalidate_models_vbo();
        }
    }

    fn write_frame_ubo_slice(&mut self, gl_frame: &Frame) {
        if self.last_gl_frame == Some(*gl_frame) {
            return;
        }
        let slot = self.frame_ubo_cursor;
        self.frame_ubo_cursor = (self.frame_ubo_cursor + 1) % FRAME_UBO_SLOTS;
        let byte_offset = usize_u32(slot * self.frame_ubo_stride);
        let data = bytemuck::bytes_of(gl_frame);
        if slot == 0 {
            self.state.cmd.buffer_orphan_sub_data(
                GL::UNIFORM_BUFFER,
                self.frame_ubo_id,
                usize_u32(self.frame_ubo_stride * FRAME_UBO_SLOTS),
                GL::STREAM_DRAW,
                byte_offset,
                data,
            );
        } else {
            self.state.cmd.buffer_sub_data(
                GL::UNIFORM_BUFFER,
                self.frame_ubo_id,
                byte_offset,
                data,
            );
        }
        self.state.cmd.bind_buffer_range(
            GL::UNIFORM_BUFFER,
            UBO_FRAME,
            self.frame_ubo_id,
            byte_offset,
            usize_u32(size_of::<Frame>()),
        );
        self.last_gl_frame = Some(*gl_frame);
    }

    fn update_frame_state(
        &mut self,
        camera: Camera,
        frame: &Frame,
        wgpu_vp: Mat4,
        gl_vp: Mat4,
    ) -> Result<()> {
        let c = &mut self.content;
        for actor_id in 0..c.actors.len() {
            Self::flush_actor_pose(c, actor_id);
        }

        let mut gl_frame = *frame;
        let eye = Vec3::new(frame.eye[0], frame.eye[1], frame.eye[2]);
        gl_frame.set_gl_view_proj(wgpu_vp, gl_vp, eye, self.explicit_view_proj);
        self.write_frame_ubo_slice(&gl_frame);

        let c = &mut self.content;

        let fog_active = c.scene.environment.fog_mode != FogMode::None;
        let clip_active = !c.scene.environment.clip_planes.is_empty();
        let has_custom = c.scene.materials.iter().any(|m| {
            m.custom_shader.is_some() || m.raw_shader.is_some() || m.custom_depth_shader.is_some()
        });
        let has_morphs = c.has_gpu_morphs();
        let oit_active = c.scene.environment.oit_enabled;
        let force_full = fog_active || clip_active || has_custom || has_morphs || oit_active;
        #[cfg(feature = "extras")]
        let projected_geoms: &[bool] =
            if camera.wireframe || camera.light == 3 || c.skins.independent || force_full {
                &[]
            } else {
                &c.skins.projected_geoms
            };
        #[cfg(not(feature = "extras"))]
        let projected_geoms: &[bool] = &[];
        let force_normals =
            cfg!(not(feature = "extras")) || camera.light == 3 || camera.wireframe || force_full;
        #[cfg(feature = "extras")]
        let direct_raw =
            if c.plan
                .can_collect_single_unlit(&c.scene, projected_geoms, force_normals)
            {
                c.plan
                    .collect_single_unlit(&c.scene, wgpu_vp, gl_vp, self.is_software_gl)
            } else {
                c.plan.sync_single_models_to_scene(&mut c.scene);
                c.plan.collect_compact_mvp(
                    &c.scene,
                    wgpu_vp,
                    gl_vp,
                    eye,
                    projected_geoms,
                    force_normals,
                );
                false
            };
        #[cfg(not(feature = "extras"))]
        let direct_raw = {
            c.plan.sync_single_models_to_scene(&mut c.scene);
            c.plan.collect_compact_mvp(
                &c.scene,
                wgpu_vp,
                gl_vp,
                eye,
                projected_geoms,
                force_normals,
            );
            false
        };

        upload_instance_stream(&self.gl, c, direct_raw, &mut self.state)?;
        c.previous = Some(*frame);
        Ok(())
    }

    fn bind_skin_ubo_for_geom(&mut self, geom: usize) -> Result<bool> {
        if let Some(source) = self
            .content
            .skins
            .streams
            .get(geom)
            .and_then(Option::as_ref)
            .map(|s| s.source)
        {
            let palette = self.content.skins.palette_mut(source);
            bind_skin_palette_ubo(&self.gl, palette, &mut self.state)?;
            return Ok(palette.has_non_uniform_scale);
        }
        Ok(false)
    }

    fn bind_morph_uniforms(&mut self, geom: usize, kind: ProgramKind, spec_mask: u8) {
        if let Some(morph) = self.content.morphs.get(geom).and_then(Option::as_ref) {
            self.state
                .bind_texture(&self.gl, UNIT_MORPH, morph.tex.1, Some(&morph.tex.0));
            let prog_ref = if kind.uses_fs_main()
                || (kind.uses_skin_normal() && (spec_mask & VS_SPEC_SKIN_COFACTOR) != 0)
            {
                let eff = effective_spec_mask(kind, spec_mask);
                let key = spec_program_key(kind, eff);
                self.spec_programs
                    .iter()
                    .find(|(k, _, _)| *k == key)
                    .map(|(_, p, _)| p)
            } else {
                self.programs[kind as usize].as_ref()
            };
            if let Some(prog) = prog_ref {
                if prog.morph_pairs_id != 0 {
                    self.state.cmd.uniform_4fv(
                        prog.morph_pairs_id,
                        bytemuck::cast_slice(&morph.active_pairs),
                    );
                }
                if prog.morph_info_id != 0 {
                    self.state.cmd.uniform_4i(
                        prog.morph_info_id,
                        morph.vert_count,
                        morph.active_count,
                        morph.has_normals,
                        morph.stride(),
                    );
                }
            }
        }
    }

    fn flush_all_actor_poses(&mut self) {
        let actor_count = self.content.actors.len();
        for actor_id in 0..actor_count {
            Self::flush_actor_pose(&mut self.content, actor_id);
        }
    }

    #[allow(clippy::too_many_lines)]
    fn draw_shadow_geometry(&mut self, clip_active: bool, seconds: f32) -> Result<()> {
        let batch_count = self.content.plan.batches.len();
        for batch_idx in 0..batch_count {
            let batch = &self.content.plan.batches[batch_idx];
            let material = &self.content.scene.materials[batch.material];
            if material.is_blended() {
                continue;
            }
            let cull = if material.double_sided {
                CullMode::None
            } else {
                CullMode::Back
            };
            let front = batch.front;
            let alpha_cutout = material.alpha_cutoff > 0.0 || clip_active;
            let geom = batch.geometry;
            let mat_idx = batch.material;
            let range_start = batch.range.start;
            let instances = batch.range.end - batch.range.start;
            let custom_depth_slot = material
                .custom_depth_shader
                .and_then(|s| usize::try_from(s).ok())
                .filter(|&s| s < self.raw_shaders.len() && self.raw_shaders[s].is_some());

            let skinned = self
                .content
                .skins
                .streams
                .get(geom)
                .is_some_and(Option::is_some);
            let morphed = self.content.morphs.get(geom).is_some_and(Option::is_some);
            self.state.set_cull_mode(&self.gl, cull, front);
            if let Some(slot) = custom_depth_slot {
                self.draw_raw_shader(
                    slot,
                    geom,
                    mat_idx,
                    range_start,
                    instances,
                    skinned,
                    morphed,
                    seconds,
                    true,
                )?;
                continue;
            }
            let program = match (skinned, morphed, alpha_cutout) {
                (true, true, false) => ProgramKind::SkinMorphShadowOpaque,
                (true, true, true) => ProgramKind::SkinMorphShadowAlpha,
                (true, false, false) => ProgramKind::SkinShadowOpaque,
                (true, false, true) => ProgramKind::SkinShadowAlpha,
                (false, true, false) => ProgramKind::MorphShadowOpaque,
                (false, true, true) => ProgramKind::MorphShadowAlpha,
                (false, false, false) => ProgramKind::ShadowOpaque,
                (false, false, true) => ProgramKind::ShadowAlpha,
            };
            use_program(&self.gl, &mut self.programs, &mut self.state, program)?;
            if morphed {
                self.bind_morph_uniforms(geom, program, 0);
            }

            if alpha_cutout {
                let mat = &self.content.surfaces.materials[mat_idx];
                self.state
                    .bind_material_ubo(&self.gl, mat.ubo_tag, &mat.ubo);
                let (tex, tag) =
                    self.content
                        .surfaces
                        .texture_for(mat_idx, 0, true, &self.white_tex);
                self.state.bind_texture(&self.gl, UNIT_BASE, tag, Some(tex));
            }

            if skinned {
                self.bind_skin_ubo_for_geom(geom)?;
            }

            self.draw_non_projected_mesh(geom, range_start, instances, false, false)?;
        }

        #[cfg(feature = "extras")]
        {
            let mega_count = self.content.plan.mega_draws.len();
            for idx in 0..mega_count {
                let md = self.content.plan.mega_draws[idx];
                let material = &self.content.scene.materials[md.material];
                if material.is_blended() {
                    continue;
                }
                let alpha_cutout = material.alpha_cutoff > 0.0 || clip_active;
                let program = if alpha_cutout {
                    ProgramKind::MegaShadowAlpha
                } else {
                    ProgramKind::MegaShadowOpaque
                };
                use_program(&self.gl, &mut self.programs, &mut self.state, program)?;
                if alpha_cutout {
                    let mat = &self.content.surfaces.materials[md.material];
                    self.state
                        .bind_material_ubo(&self.gl, mat.ubo_tag, &mat.ubo);
                    let (tex, tag) =
                        self.content
                            .surfaces
                            .texture_for(md.material, 0, true, &self.white_tex);
                    self.state.bind_texture(&self.gl, UNIT_BASE, tag, Some(tex));
                }
                let mb = &self.content.mega_batches[md.group];
                self.state
                    .bind_texture(&self.gl, UNIT_BONES, mb.mat_tex_tag, Some(&mb.mat_tex));
                self.state.bind_vao(&self.gl, mb.vao_tag, &mb.vao);
                self.state
                    .cmd
                    .draw_elements(GL::TRIANGLES, mb.count, mb.index_type, 0);
            }
        }
        Ok(())
    }

    fn write_frame_light_vp(&mut self, light_vp: &[[f32; 4]; 4]) {
        if let Some(mut gl_frame) = self.last_gl_frame {
            gl_frame.light_proj = *light_vp;
            self.write_frame_ubo_slice(&gl_frame);
        } else {
            self.state.cmd.buffer_sub_data(
                GL::UNIFORM_BUFFER,
                self.frame_ubo_id,
                64,
                bytemuck::bytes_of(light_vp),
            );
        }
    }

    fn ensure_shadow_targets(&mut self) -> Result<()> {
        if self.shadow.is_none() {
            let (fbo, tex, tag) =
                create_shadow_targets(&self.gl, self.shadow_size, &mut self.state)?;
            self.gl
                .viewport(0, 0, gl_i32(self.size[0]), gl_i32(self.size[1]));
            self.shadow_fbo_id = self.state.reg_obj(fbo.as_ref());
            self.shadow = Some((fbo, (tex, tag)));
        }
        Ok(())
    }

    fn render_shadow_pass(
        &mut self,
        has_spot_shadow: bool,
        spot_light_proj: [[f32; 4]; 4],
        gl_vp: Mat4,
        eye: Vec3,
        seconds: f32,
    ) -> Result<()> {
        let env = &self.content.scene.environment;
        if !env.shadow_auto_update && !env.shadow_needs_update && self.shadow.is_some() {
            return Ok(());
        }
        self.ensure_shadow_targets()?;
        let shadow_dim = gl_i32(self.shadow_size);
        let clip_active = !self.content.scene.environment.clip_planes.is_empty();
        let cascades = self.content.scene.environment.shadow_cascades;
        let use_csm = cascades >= 2;
        self.state.bind_texture(&self.gl, UNIT_SHADOW, 0, None);
        self.state
            .cmd
            .bind_framebuffer(GL::FRAMEBUFFER, self.shadow_fbo_id);
        self.state.cmd.viewport(0, 0, shadow_dim, shadow_dim);
        self.state.set_color_write(&self.gl, false);
        self.state.set_depth_test(&self.gl, true);
        self.state.set_depth_write(&self.gl, true);
        self.state.set_depth_func(&self.gl, DepthFunc::LessEqual);
        self.state.set_blend_mode(&self.gl, BlendMode::Opaque);
        self.state.set_cull_mode(&self.gl, CullMode::Back, true);
        self.state.set_poly_offset(&self.gl, true);
        if use_csm && cascades == 2 && !has_spot_shadow {
            let half = (shadow_dim / 2).max(1);
            self.state.cmd.enable(GL::SCISSOR_TEST);
            self.state.cmd.scissor(0, 0, shadow_dim, half);
            self.state.cmd.clear(GL::DEPTH_BUFFER_BIT);
        } else {
            self.state.cmd.clear(GL::DEPTH_BUFFER_BIT);
        }
        self.content
            .plan
            .sync_single_models_to_scene(&mut self.content.scene);

        if use_csm {
            let half = (shadow_dim / 2).max(1);
            let n_quads = usize::from(cascades.clamp(2, 3));
            let quads = [(0, 0), (half, 0), (0, half)];
            let csm_vps = self.csm_vp;
            self.state.cmd.enable(GL::SCISSOR_TEST);
            for (c, &(qx, qy)) in quads.iter().take(n_quads).enumerate() {
                let cascade_vp = Mat4::from_cols_array_2d(&csm_vps[c]);
                self.content.plan.collect_shadow_casters_single(
                    &self.content.scene,
                    cascade_vp,
                    gl_vp,
                    eye,
                );
                if self.content.plan.batches.is_empty() && self.content.plan.mega_draws_len() == 0 {
                    continue;
                }
                upload_instance_stream(&self.gl, &mut self.content, false, &mut self.state)?;
                self.state.cmd.viewport(qx, qy, half, half);
                self.state.cmd.scissor(qx, qy, half, half);
                self.write_frame_light_vp(&csm_vps[c]);
                self.draw_shadow_geometry(clip_active, seconds)?;
            }
            if has_spot_shadow {
                let spot_vp = Mat4::from_cols_array_2d(&spot_light_proj);
                self.content.plan.collect_shadow_casters_single(
                    &self.content.scene,
                    spot_vp,
                    gl_vp,
                    eye,
                );
                if !self.content.plan.batches.is_empty() || self.content.plan.mega_draws_len() > 0 {
                    upload_instance_stream(&self.gl, &mut self.content, false, &mut self.state)?;
                    self.state.cmd.viewport(half, half, half, half);
                    self.state.cmd.scissor(half, half, half, half);
                    self.write_frame_light_vp(&spot_light_proj);
                    self.draw_shadow_geometry(clip_active, seconds)?;
                }
            }
            self.state.cmd.disable(GL::SCISSOR_TEST);
            self.write_frame_light_vp(&spot_light_proj);
        } else {
            let light_vp = Mat4::from_cols_array_2d(&spot_light_proj);
            self.content.plan.collect_shadow_casters_single(
                &self.content.scene,
                light_vp,
                gl_vp,
                eye,
            );
            if !self.content.plan.batches.is_empty() || self.content.plan.mega_draws_len() > 0 {
                upload_instance_stream(&self.gl, &mut self.content, false, &mut self.state)?;
                self.write_frame_light_vp(&spot_light_proj);
                self.draw_shadow_geometry(clip_active, seconds)?;
            }
        }

        self.state.set_poly_offset(&self.gl, false);
        self.state.set_color_write(&self.gl, true);
        self.state.cmd.bind_framebuffer(GL::FRAMEBUFFER, 0);
        self.state
            .cmd
            .viewport(0, 0, gl_i32(self.size[0]), gl_i32(self.size[1]));
        self.content.scene.environment.shadow_needs_update = false;
        Ok(())
    }

    #[cfg(feature = "extras")]
    #[allow(clippy::too_many_lines)]
    fn render_point_shadow_pass(&mut self, force_shadow: bool) -> Result<()> {
        let env = &self.content.scene.environment;
        if !env.shadow_auto_update && !force_shadow && self.point_shadow.is_some() {
            return Ok(());
        }
        if self.point_shadow.is_none() {
            self.point_shadow = Some(GlPointShadow::new(
                &self.gl,
                POINT_SHADOW_DIM,
                &mut self.state,
            )?);
            self.upload_lights_ubo();
        }
        let (fbo, dim_i) = {
            let ps = self.point_shadow.as_ref().expect("point shadow allocated");
            (ps.fbo.clone(), gl_i32(ps.dim))
        };
        self.state
            .bind_texture(&self.gl, UNIT_POINT_SHADOW, 0, None);
        self.state.flush();
        self.gl.bind_framebuffer(GL::FRAMEBUFFER, Some(&fbo));
        self.gl.viewport(0, 0, dim_i * 2, dim_i);
        self.state.set_color_write(&self.gl, false);
        self.state.set_depth_test(&self.gl, true);
        self.state.set_depth_write(&self.gl, true);
        self.state.set_depth_func(&self.gl, DepthFunc::LessEqual);
        self.state.set_blend_mode(&self.gl, BlendMode::Opaque);
        self.state.set_cull_mode(&self.gl, CullMode::None, true);
        self.state.set_poly_offset(&self.gl, true);
        self.state.cmd.clear(GL::DEPTH_BUFFER_BIT);
        self.state.cmd.enable(GL::SCISSOR_TEST);

        for (hemi_idx, hemi_sign) in [(0, 1.0_f32), (1, -1.0_f32)] {
            self.state.cmd.viewport(hemi_idx * dim_i, 0, dim_i, dim_i);
            self.state.cmd.scissor(hemi_idx * dim_i, 0, dim_i, dim_i);

            let batch_count = self.content.plan.batches.len();
            for batch_idx in 0..batch_count {
                let batch = &self.content.plan.batches[batch_idx];
                if self.content.scene.materials[batch.material].is_blended() {
                    continue;
                }
                let geom = batch.geometry;
                let range_start = batch.range.start;
                let instances = batch.range.end - batch.range.start;
                let skinned = self
                    .content
                    .skins
                    .streams
                    .get(geom)
                    .is_some_and(Option::is_some);
                let morphed = self.content.morphs.get(geom).is_some_and(Option::is_some);
                let program = match (skinned, morphed) {
                    (true, true) => ProgramKind::SkinMorphPointShadow,
                    (true, false) => ProgramKind::SkinPointShadow,
                    (false, true) => ProgramKind::MorphPointShadow,
                    (false, false) => ProgramKind::PointShadow,
                };
                use_program(&self.gl, &mut self.programs, &mut self.state, program)?;
                if let Some(p) = self.programs[program as usize].as_ref() {
                    self.state.cmd.uniform_1f(p.hemi_sign_id, hemi_sign);
                }
                if morphed {
                    self.bind_morph_uniforms(geom, program, 0);
                }
                if skinned {
                    self.bind_skin_ubo_for_geom(geom)?;
                }
                self.draw_non_projected_mesh(geom, range_start, instances, false, false)?;
            }

            #[cfg(feature = "extras")]
            {
                let mega_count = self.content.plan.mega_draws.len();
                for idx in 0..mega_count {
                    let md = self.content.plan.mega_draws[idx];
                    if self.content.scene.materials[md.material].is_blended() {
                        continue;
                    }
                    use_program(
                        &self.gl,
                        &mut self.programs,
                        &mut self.state,
                        ProgramKind::MegaPointShadow,
                    )?;
                    if let Some(p) = self.programs[ProgramKind::MegaPointShadow as usize].as_ref() {
                        self.state.cmd.uniform_1f(p.hemi_sign_id, hemi_sign);
                    }
                    let mb = &self.content.mega_batches[md.group];
                    self.state.bind_texture(
                        &self.gl,
                        UNIT_BONES,
                        mb.mat_tex_tag,
                        Some(&mb.mat_tex),
                    );
                    self.state.bind_vao(&self.gl, mb.vao_tag, &mb.vao);
                    self.state
                        .cmd
                        .draw_elements(GL::TRIANGLES, mb.count, mb.index_type, 0);
                }
            }
        }

        self.state.cmd.disable(GL::SCISSOR_TEST);
        self.state.set_poly_offset(&self.gl, false);
        self.state.set_color_write(&self.gl, true);
        self.state.cmd.bind_framebuffer(GL::FRAMEBUFFER, 0);
        self.state
            .cmd
            .viewport(0, 0, gl_i32(self.size[0]), gl_i32(self.size[1]));
        Ok(())
    }

    fn destroy_refraction(&mut self) {
        self.state.bind_texture(&self.gl, UNIT_REFRACTION, 0, None);
        for slot in [&mut self.refraction, &mut self.refraction_alt] {
            if let Some(old) = slot.take() {
                self.state.unbind_texture_tag(&self.gl, old.tex.1);
                old.destroy(&self.gl);
            }
        }
    }

    #[inline(never)]
    fn resolve_refraction_target_from(
        &mut self,
        read_fbo: Option<&WebGlFramebuffer>,
        restore_fbo: Option<&WebGlFramebuffer>,
        source_size: [u32; 2],
        source_hdr: bool,
        restore_scissor: bool,
    ) -> Result<()> {
        let matches = |r: &Option<GlRefractionTarget>| {
            r.as_ref()
                .is_some_and(|t| t.size == source_size && t.hdr == source_hdr)
        };
        if !matches(&self.refraction) {
            std::mem::swap(&mut self.refraction, &mut self.refraction_alt);
            if !matches(&self.refraction) {
                if let Some(old) = self.refraction.take() {
                    self.state.unbind_texture_tag(&self.gl, old.tex.1);
                    old.destroy(&self.gl);
                }
                self.refraction = Some(GlRefractionTarget::new(
                    &self.gl,
                    source_size,
                    source_hdr,
                    &mut self.state,
                )?);
            }
        }
        let refr_tag = self.refraction.as_ref().unwrap().tex.1;
        self.state.unbind_texture_tag(&self.gl, refr_tag);
        if restore_scissor {
            self.state.cmd.disable(GL::SCISSOR_TEST);
        }
        self.state.flush();
        let (w, h) = (gl_i32(source_size[0]), gl_i32(source_size[1]));
        let refr = self.refraction.as_ref().unwrap();
        self.gl.bind_framebuffer(GL::READ_FRAMEBUFFER, read_fbo);
        self.gl
            .bind_framebuffer(GL::DRAW_FRAMEBUFFER, Some(&refr.fbo));
        self.gl
            .blit_framebuffer(0, 0, w, h, 0, 0, w, h, GL::COLOR_BUFFER_BIT, GL::NEAREST);
        self.state
            .bind_texture(&self.gl, UNIT_REFRACTION, refr.tex.1, Some(&refr.tex.0));
        self.state.flush();
        self.gl.generate_mipmap(GL::TEXTURE_2D);
        self.gl.bind_framebuffer(GL::FRAMEBUFFER, restore_fbo);
        if restore_scissor {
            self.state.cmd.enable(GL::SCISSOR_TEST);
        }
        Ok(())
    }

    fn resolve_refraction_from_pass(
        &mut self,
        target_rt: Option<usize>,
        target_size: [u32; 2],
        restore_scissor: Option<[u32; 4]>,
    ) -> Result<()> {
        let Some(rt_id) = target_rt else {
            return self.resolve_refraction_target_from(
                None,
                None,
                target_size,
                false,
                restore_scissor.is_some(),
            );
        };
        let Some(rt) = self.render_targets.get_mut(rt_id).and_then(Option::as_mut) else {
            return Ok(());
        };
        let first_fmt = rt.color_attachments.first().map(|a| a.2);
        let pre_resolved = if rt.samples > 1 && first_fmt == Some(RenderTargetFormat::Rgba32Float) {
            rt.msaa_color_dirty = true;
            rt.resolve_msaa_parts(&self.gl, &mut self.state, true, false);
            true
        } else {
            false
        };
        let hdr = (self.has_float_rt || self.has_half_float_rt)
            && matches!(
                first_fmt,
                Some(RenderTargetFormat::Rgba16Float | RenderTargetFormat::Rgba32Float)
            );
        let draw_fbo = rt.msaa_fbo.as_ref().unwrap_or(&rt.fbo).clone();
        let src_fbo = if pre_resolved {
            rt.fbo.clone()
        } else {
            draw_fbo.clone()
        };
        self.resolve_refraction_target_from(
            Some(&src_fbo),
            Some(&draw_fbo),
            target_size,
            hdr,
            restore_scissor.is_some(),
        )
    }

    fn resolve_refraction_target(&mut self) -> Result<()> {
        let targets = self.targets.as_ref().expect("targets initialized");
        let (targets_hdr, msaa_fbo) = (targets.hdr, targets.msaa_fbo.clone());
        self.resolve_refraction_target_from(
            Some(&msaa_fbo),
            Some(&msaa_fbo),
            self.size,
            targets_hdr,
            false,
        )
    }

    fn resolve_scene_depth_snapshot(&mut self) -> Result<()> {
        let targets = self.targets.as_mut().expect("targets initialized");
        targets.ensure_depth(&self.gl, self.size, &mut self.state)?;
        if let Some(depth) = &targets.resolve_depth {
            let depth_tag = depth.tex.1;
            let depth_fbo = depth.fbo.clone();
            let msaa_fbo = targets.msaa_fbo.clone();
            self.state.unbind_texture_tag(&self.gl, depth_tag);
            self.state.flush();
            let width = gl_i32(self.size[0]);
            let height = gl_i32(self.size[1]);
            self.gl
                .bind_framebuffer(GL::READ_FRAMEBUFFER, Some(&msaa_fbo));
            self.gl
                .bind_framebuffer(GL::DRAW_FRAMEBUFFER, Some(&depth_fbo));
            self.gl.blit_framebuffer(
                0,
                0,
                width,
                height,
                0,
                0,
                width,
                height,
                GL::DEPTH_BUFFER_BIT,
                GL::NEAREST,
            );
            self.gl.bind_framebuffer(GL::FRAMEBUFFER, Some(&msaa_fbo));
        }
        Ok(())
    }

    fn batch_range_raw_needs(
        &self,
        range: std::ops::Range<usize>,
        target: TextureBindingSource,
    ) -> bool {
        if self.active_raw_shaders == 0 {
            return false;
        }
        for idx in range {
            let mat = &self.content.scene.materials[self.content.plan.batches[idx].material];
            if let Some(slot) = mat.raw_shader.and_then(|s| usize::try_from(s).ok())
                && let Some(raw) = self.raw_shaders.get(slot).and_then(Option::as_ref)
                && raw.desc.textures.values().any(|&src| src == target)
            {
                return true;
            }
        }
        false
    }

    #[cfg(feature = "extras")]
    fn range_supports_wboit(&self, range: std::ops::Range<usize>) -> bool {
        for idx in range {
            let mat = &self.content.scene.materials[self.content.plan.batches[idx].material];
            if mat.raw_shader.is_some()
                || mat.effective_blend_mode() != BlendMode::Alpha
                || !mat.depth_test
                || mat.depth_func != DepthFunc::LessEqual
                || mat.effective_depth_write()
            {
                return false;
            }
        }
        true
    }

    #[cfg(not(feature = "extras"))]
    #[allow(clippy::unused_self, clippy::unnecessary_wraps)]
    fn draw_mega_batches(&mut self, _camera: Camera, _skip_tex_id: Option<usize>) -> Result<()> {
        Ok(())
    }

    #[cfg(feature = "extras")]
    fn draw_mega_batches(&mut self, camera: Camera, skip_tex_id: Option<usize>) -> Result<()> {
        let mega_count = self.content.plan.mega_draws.len();
        if mega_count == 0 {
            return Ok(());
        }
        for idx in 0..mega_count {
            let md = self.content.plan.mega_draws[idx];
            if let Some(skip) = skip_tex_id
                && self.content.surfaces.materials[md.material]
                    .maps
                    .contains(&Some(skip))
            {
                continue;
            }
            if camera.wireframe {
                self.content.mega_batches[md.group].ensure_wire(
                    &self.gl,
                    &self.content.scene,
                    &mut self.state,
                )?;
                use_program(
                    &self.gl,
                    &mut self.programs,
                    &mut self.state,
                    ProgramKind::MegaWire,
                )?;
                self.state.set_cull(&self.gl, false);
                let mat = &self.content.surfaces.materials[md.material];
                self.state
                    .bind_material_ubo(&self.gl, mat.ubo_tag, &mat.ubo);
                let mb = &self.content.mega_batches[md.group];
                self.state
                    .bind_texture(&self.gl, UNIT_BONES, mb.mat_tex_tag, Some(&mb.mat_tex));
                let (wire_vao, wire_tag) = mb.wire_vao.as_ref().expect("mega wire VAO initialized");
                self.state.bind_vao(&self.gl, *wire_tag, wire_vao);
                self.state
                    .cmd
                    .draw_elements(GL::LINES, mb.wire_count, GL::UNSIGNED_INT, 0);
                continue;
            }
            let mat = &self.content.scene.materials[md.material];
            let is_lit = camera.light == 3 || !mat.unlit;
            let (prog, flags) = if is_lit {
                (
                    ProgramKind::MegaLit,
                    DRAW_MAT_UBO
                        | DRAW_BASE_TEX
                        | DRAW_FULL_MAPS
                        | DRAW_SHADOW_MAP
                        | DRAW_ENV_REFRACT
                        | DRAW_LIGHTS_TEX,
                )
            } else {
                (
                    ProgramKind::MegaColor,
                    DRAW_MAT_UBO | DRAW_BASE_TEX | DRAW_FULL_MAPS,
                )
            };
            if is_lit {
                let first_geom = self.content.mega_batches[md.group]
                    .instances
                    .first()
                    .map_or(0, |&i| self.content.scene.instances[i].geometry);
                let spec_mask = compute_spec_mask(
                    mat,
                    &self.content.meshes[first_geom],
                    &self.content.scene.environment,
                    false,
                );
                use_program_spec(
                    &self.gl,
                    &mut self.programs,
                    &mut self.spec_programs,
                    &mut self.state,
                    prog,
                    spec_mask,
                )?;
            } else {
                use_program(&self.gl, &mut self.programs, &mut self.state, prog)?;
            }
            self.state.set_cull(&self.gl, false);
            self.bind_draw_resources(md.material, DrawChoice::new(prog, flags), false);
            let mb = &self.content.mega_batches[md.group];
            self.state
                .bind_texture(&self.gl, UNIT_BONES, mb.mat_tex_tag, Some(&mb.mat_tex));
            self.state.bind_vao(&self.gl, mb.vao_tag, &mb.vao);
            self.state
                .cmd
                .draw_elements(GL::TRIANGLES, mb.count, mb.index_type, 0);
        }
        Ok(())
    }

    #[cfg(feature = "extras")]
    fn render_wboit_pass(
        &mut self,
        blend_range: std::ops::Range<usize>,
        camera: Camera,
        seconds: f32,
        gl_vp: Mat4,
    ) -> Result<()> {
        let need_alloc = self.wboit.as_ref().is_none_or(|w| w.size != self.size);
        if need_alloc {
            if let Some(old) = self.wboit.take() {
                self.state.unbind_texture_tag(&self.gl, old.accum_tex.1);
                self.state.unbind_texture_tag(&self.gl, old.reveal_tex.1);
                old.destroy(&self.gl);
            }
            self.wboit = Some(GlWboitTargets::new(&self.gl, self.size, &mut self.state)?);
        }
        let (wboit_fbo, draw_buffers, accum_tex, reveal_tex) = {
            let w = self.wboit.as_ref().expect("WBOIT targets allocated");
            (
                w.fbo.clone(),
                w.draw_buffers.clone(),
                (w.accum_tex.0.clone(), w.accum_tex.1),
                (w.reveal_tex.0.clone(), w.reveal_tex.1),
            )
        };
        let width = gl_i32(self.size[0]);
        let height = gl_i32(self.size[1]);
        self.state.unbind_texture_tag(&self.gl, accum_tex.1);
        self.state.unbind_texture_tag(&self.gl, reveal_tex.1);
        self.state.flush();

        // Copy opaque depth from msaa_fbo into wboit_fbo so opaque geometry occludes transparents.
        let msaa_fbo = self
            .targets
            .as_ref()
            .expect("targets initialized")
            .msaa_fbo
            .clone();
        self.gl
            .bind_framebuffer(GL::READ_FRAMEBUFFER, Some(&msaa_fbo));
        self.gl
            .bind_framebuffer(GL::DRAW_FRAMEBUFFER, Some(&wboit_fbo));
        self.gl.blit_framebuffer(
            0,
            0,
            width,
            height,
            0,
            0,
            width,
            height,
            GL::DEPTH_BUFFER_BIT,
            GL::NEAREST,
        );

        self.gl.bind_framebuffer(GL::FRAMEBUFFER, Some(&wboit_fbo));
        self.gl.draw_buffers(&draw_buffers);
        self.state.set_depth_test(&self.gl, true);
        self.state.set_depth_write(&self.gl, false);
        self.state.set_depth_func(&self.gl, DepthFunc::LessEqual);
        self.state.set_polygon_offset_params(&self.gl, None);
        self.state.set_blend_mode(&self.gl, WBOIT_ADDITIVE_BLEND);
        self.state.cmd.clear_color(0.0, 0.0, 0.0, 0.0);
        self.state.cmd.clear(GL::COLOR_BUFFER_BIT);

        for batch_idx in blend_range {
            self.draw_main_batch(batch_idx, camera, seconds, gl_vp, false, true)?;
        }

        // Composite WBOIT accumulation + log-revealage over msaa_fbo.
        self.state.flush();
        self.gl.bind_framebuffer(GL::FRAMEBUFFER, Some(&msaa_fbo));
        self.state.set_depth_test(&self.gl, false);
        self.state.set_depth_write(&self.gl, false);
        self.state.set_depth_func(&self.gl, DepthFunc::LessEqual);
        self.state.set_polygon_offset_params(&self.gl, None);
        self.state.set_cull_mode(&self.gl, CullMode::None, true);
        self.state.set_blend_mode(&self.gl, BlendMode::Alpha);
        use_program(
            &self.gl,
            &mut self.programs,
            &mut self.state,
            ProgramKind::WboitComposite,
        )?;
        self.state
            .bind_texture(&self.gl, UNIT_SCENE, accum_tex.1, Some(&accum_tex.0));
        self.state
            .bind_texture(&self.gl, UNIT_BLOOM, reveal_tex.1, Some(&reveal_tex.0));
        self.state
            .bind_vao(&self.gl, self.empty_vao_tag, &self.empty_vao);
        self.state.cmd.draw_arrays(GL::TRIANGLES, 0, 3);
        self.state.bind_texture(&self.gl, UNIT_SCENE, 0, None);
        self.state.bind_texture(&self.gl, UNIT_BLOOM, 0, None);
        self.state.set_depth_test(&self.gl, true);
        Ok(())
    }

    #[cfg(feature = "extras")]
    #[allow(clippy::cast_precision_loss)]
    fn render_splats(&mut self, wgpu_vp: Mat4, eye: Vec3, viewport: [u32; 2]) -> Result<()> {
        let Some(splats) = self.splats.as_mut() else {
            return Ok(());
        };
        self.state.set_alpha_to_coverage(&self.gl, false);
        let (view, proj, cam_fwd) = decompose_camera_vp(wgpu_vp, eye);
        if splats.last_sort_vp != Some(wgpu_vp) || splats.last_sort_eye != Some(eye) {
            let sorted = splats.cloud.sort_for_camera(wgpu_vp, eye, cam_fwd);
            splats.visible_count = usize_i32(sorted.len());
            if !sorted.is_empty() {
                self.state.flush();
                self.gl.bind_buffer(GL::ARRAY_BUFFER, Some(&splats.vbo));
                if sorted.len() > splats.capacity {
                    let new_cap = sorted.len().next_power_of_two().max(256);
                    self.gl.buffer_data_with_i32(
                        GL::ARRAY_BUFFER,
                        usize_i32(new_cap * size_of::<SplatGpuInstance>()),
                        GL::STREAM_DRAW,
                    );
                    splats.capacity = new_cap;
                }
                self.gl.buffer_sub_data_with_i32_and_u8_array(
                    GL::ARRAY_BUFFER,
                    0,
                    bytemuck::cast_slice(sorted),
                );
            }
            splats.last_sort_vp = Some(wgpu_vp);
            splats.last_sort_eye = Some(eye);
        }
        let count = splats.visible_count;
        if count <= 0 {
            return Ok(());
        }
        let vao_tag = splats.vao_tag;
        let vao = splats.vao.clone();

        use_program(
            &self.gl,
            &mut self.programs,
            &mut self.state,
            ProgramKind::Splat,
        )?;
        let vp_w = viewport[0].max(1) as f32;
        let vp_h = viewport[1].max(1) as f32;
        let is_persp = proj.z_axis.w.abs() > 1e-5 && proj.w_axis.w.abs() < 1e-5;
        let (fx, fy) = if is_persp {
            let w_scale = (-proj.z_axis.w).abs().max(1e-5);
            (
                (proj.x_axis.x.abs() / w_scale) * 0.5 * vp_w,
                (proj.y_axis.y.abs() / w_scale) * 0.5 * vp_h,
            )
        } else {
            (
                -(proj.x_axis.x.abs() * 0.5 * vp_w),
                -(proj.y_axis.y.abs() * 0.5 * vp_h),
            )
        };
        if let Some(prog) = self.programs[ProgramKind::Splat as usize].as_ref() {
            if prog.splat_view_id != 0 {
                let v_arr = view.to_cols_array();
                self.state.cmd.uniform_mat4(prog.splat_view_id, &v_arr);
            }
            if prog.splat_proj_id != 0 {
                self.state
                    .cmd
                    .uniform_4f(prog.splat_proj_id, [fx, fy, vp_w, vp_h]);
            }
        }
        self.state.set_cull_mode(&self.gl, CullMode::None, true);
        self.state.set_polygon_offset_params(&self.gl, None);
        self.state.set_depth_func(&self.gl, DepthFunc::LessEqual);
        self.state.set_depth_test(&self.gl, true);
        self.state.set_depth_write(&self.gl, false);
        self.state.set_blend_mode(&self.gl, BlendMode::Alpha);
        self.state.bind_vao(&self.gl, vao_tag, &vao);
        self.state.flush();
        self.gl
            .draw_arrays_instanced(GL::TRIANGLE_STRIP, 0, 4, count);
        Ok(())
    }

    #[allow(clippy::too_many_lines)]
    fn render_main_pass(
        &mut self,
        camera: Camera,
        seconds: f32,
        wgpu_vp: Mat4,
        gl_vp: Mat4,
    ) -> Result<()> {
        let msaa_fbo = self.ensure_targets()?.msaa_fbo.clone();
        self.state.flush();
        self.gl.bind_framebuffer(GL::FRAMEBUFFER, Some(&msaa_fbo));
        self.state.restore_default_pipeline_state(&self.gl);
        self.state
            .cmd
            .clear(GL::COLOR_BUFFER_BIT | GL::DEPTH_BUFFER_BIT);

        self.draw_mega_batches(camera, None)?;

        let batch_count = self.content.plan.batches.len();
        #[cfg(feature = "extras")]
        let base_oit_allowed = !camera.wireframe
            && self.content.scene.environment.oit_enabled
            && (self.has_float_rt || self.has_half_float_rt);
        if self.content.plan.has_transmissive && !camera.wireframe {
            let trans_start = self.content.plan.transmissive_range.start;
            let trans_end = self.content.plan.transmissive_range.end;
            if self.batch_range_raw_needs(0..trans_start, TextureBindingSource::SceneDepth) {
                self.targets
                    .as_mut()
                    .expect("targets initialized")
                    .ensure_depth(&self.gl, self.size, &mut self.state)?;
            }
            for batch_idx in 0..trans_start {
                self.draw_main_batch(batch_idx, camera, seconds, gl_vp, false, false)?;
            }
            self.resolve_refraction_target()?;
            if self
                .batch_range_raw_needs(trans_start..batch_count, TextureBindingSource::SceneDepth)
            {
                self.resolve_scene_depth_snapshot()?;
            }
            for batch_idx in trans_start..trans_end {
                self.draw_main_batch(batch_idx, camera, seconds, gl_vp, true, false)?;
            }
            if trans_end < batch_count {
                #[cfg(feature = "extras")]
                let do_wboit =
                    base_oit_allowed && self.range_supports_wboit(trans_end..batch_count);
                #[cfg(not(feature = "extras"))]
                let do_wboit = false;
                if do_wboit {
                    #[cfg(feature = "extras")]
                    self.render_wboit_pass(trans_end..batch_count, camera, seconds, gl_vp)?;
                } else {
                    for batch_idx in trans_end..batch_count {
                        self.draw_main_batch(batch_idx, camera, seconds, gl_vp, false, false)?;
                    }
                }
            }
        } else {
            let first_blend = if camera.wireframe {
                batch_count
            } else {
                (0..batch_count)
                    .find(|&idx| {
                        self.content.scene.materials[self.content.plan.batches[idx].material]
                            .is_blended()
                    })
                    .unwrap_or(batch_count)
            };
            if !camera.wireframe
                && self.batch_range_raw_needs(0..first_blend, TextureBindingSource::SceneDepth)
            {
                self.targets
                    .as_mut()
                    .expect("targets initialized")
                    .ensure_depth(&self.gl, self.size, &mut self.state)?;
            }
            for batch_idx in 0..first_blend {
                self.draw_main_batch(batch_idx, camera, seconds, gl_vp, false, false)?;
            }
            if first_blend < batch_count {
                if self.batch_range_raw_needs(
                    first_blend..batch_count,
                    TextureBindingSource::SceneColor,
                ) {
                    self.resolve_refraction_target()?;
                }
                if self.batch_range_raw_needs(
                    first_blend..batch_count,
                    TextureBindingSource::SceneDepth,
                ) {
                    self.resolve_scene_depth_snapshot()?;
                }
                #[cfg(feature = "extras")]
                let do_wboit =
                    base_oit_allowed && self.range_supports_wboit(first_blend..batch_count);
                #[cfg(not(feature = "extras"))]
                let do_wboit = false;
                if do_wboit {
                    #[cfg(feature = "extras")]
                    self.render_wboit_pass(first_blend..batch_count, camera, seconds, gl_vp)?;
                } else {
                    for batch_idx in first_blend..batch_count {
                        self.draw_main_batch(batch_idx, camera, seconds, gl_vp, false, false)?;
                    }
                }
            }
        }
        self.state.set_alpha_to_coverage(&self.gl, false);
        self.render_line_batches()?;
        self.render_sprite_batches(wgpu_vp)?;
        self.render_point_batches()?;
        #[cfg(feature = "extras")]
        self.render_particle_batches(wgpu_vp)?;
        Ok(())
    }

    fn render_line_batches(&mut self) -> Result<()> {
        if !self.line_batches.iter().flatten().any(|b| b.count > 0) {
            return Ok(());
        }
        self.state.set_alpha_to_coverage(&self.gl, false);
        use_program(
            &self.gl,
            &mut self.programs,
            &mut self.state,
            ProgramKind::Line,
        )?;
        self.state.set_cull_mode(&self.gl, CullMode::None, true);
        self.state.set_polygon_offset_params(&self.gl, None);
        self.state.set_depth_func(&self.gl, DepthFunc::LessEqual);
        self.state.set_depth_test(&self.gl, true);
        self.state.set_depth_write(&self.gl, true);
        self.state.set_blend_mode(&self.gl, BlendMode::Alpha);
        for batch in self.line_batches.iter().flatten() {
            if batch.count <= 0 {
                continue;
            }
            self.state.bind_vao(&self.gl, batch.vao_tag, &batch.vao);
            self.state.cmd.draw_arrays(GL::LINES, 0, batch.count);
        }
        Ok(())
    }

    fn render_point_batches(&mut self) -> Result<()> {
        if !self.point_batches.iter().flatten().any(|b| b.count > 0) {
            return Ok(());
        }
        self.state.set_alpha_to_coverage(&self.gl, false);
        use_program(
            &self.gl,
            &mut self.programs,
            &mut self.state,
            ProgramKind::Point,
        )?;
        self.state.set_cull_mode(&self.gl, CullMode::None, true);
        self.state.set_polygon_offset_params(&self.gl, None);
        self.state.set_depth_func(&self.gl, DepthFunc::LessEqual);
        self.state.set_depth_test(&self.gl, true);
        self.state.set_depth_write(&self.gl, false);
        self.state.set_blend_mode(&self.gl, BlendMode::Alpha);
        for batch in self.point_batches.iter().flatten() {
            if batch.count <= 0 {
                continue;
            }
            self.state.bind_vao(&self.gl, batch.vao_tag, &batch.vao);
            self.state.cmd.draw_arrays(GL::POINTS, 0, batch.count);
        }
        Ok(())
    }

    fn render_sprite_batches(&mut self, wgpu_vp: Mat4) -> Result<()> {
        if !self.sprite_batches.iter().flatten().any(|b| b.count > 0) {
            return Ok(());
        }
        let (cam_right, cam_up) = camera_basis_from_vp(wgpu_vp);
        self.state.set_alpha_to_coverage(&self.gl, false);
        use_program(
            &self.gl,
            &mut self.programs,
            &mut self.state,
            ProgramKind::Sprite,
        )?;
        if let Some(prog) = self.programs[ProgramKind::Sprite as usize].as_ref() {
            self.state
                .cmd
                .uniform_3f(prog.cam_right_id, cam_right.x, cam_right.y, cam_right.z);
            self.state
                .cmd
                .uniform_3f(prog.cam_up_id, cam_up.x, cam_up.y, cam_up.z);
        }
        self.state.set_cull_mode(&self.gl, CullMode::None, true);
        self.state.set_polygon_offset_params(&self.gl, None);
        self.state.set_depth_func(&self.gl, DepthFunc::LessEqual);
        self.state.set_depth_test(&self.gl, true);
        self.state.set_depth_write(&self.gl, false);
        self.state.set_blend_mode(&self.gl, BlendMode::Alpha);
        for batch in self.sprite_batches.iter().flatten() {
            if batch.count <= 0 {
                continue;
            }
            let (tex, tag) = self
                .content
                .surfaces
                .sprite_texture(batch.texture, &self.white_tex);
            self.state.bind_texture(&self.gl, UNIT_BASE, tag, Some(tex));
            self.state.bind_vao(&self.gl, batch.vao_tag, &batch.vao);
            self.state.cmd.draw_elements_instanced(
                GL::TRIANGLES,
                6,
                GL::UNSIGNED_SHORT,
                0,
                batch.count,
            );
        }
        Ok(())
    }

    #[cfg(feature = "extras")]
    fn render_particle_batches(&mut self, wgpu_vp: Mat4) -> Result<()> {
        if !self
            .particle_batches
            .iter()
            .flatten()
            .any(|batch| batch.count > 0)
        {
            return Ok(());
        }
        let (cam_right, cam_up) = camera_basis_from_vp(wgpu_vp);
        self.state.set_alpha_to_coverage(&self.gl, false);
        use_program(
            &self.gl,
            &mut self.programs,
            &mut self.state,
            ProgramKind::ParticleBillboard,
        )?;
        if let Some(prog) = self.programs[ProgramKind::ParticleBillboard as usize].as_ref() {
            self.state
                .cmd
                .uniform_3f(prog.cam_right_id, cam_right.x, cam_right.y, cam_right.z);
            self.state
                .cmd
                .uniform_3f(prog.cam_up_id, cam_up.x, cam_up.y, cam_up.z);
        }
        self.state.set_cull_mode(&self.gl, CullMode::None, true);
        self.state.set_polygon_offset_params(&self.gl, None);
        self.state.set_depth_func(&self.gl, DepthFunc::LessEqual);
        self.state.set_depth_test(&self.gl, true);
        self.state.set_depth_write(&self.gl, false);

        for batch in self.particle_batches.iter().flatten() {
            if batch.count <= 0 {
                continue;
            }
            self.state.set_blend_mode(
                &self.gl,
                if batch.additive {
                    BlendMode::Additive
                } else {
                    BlendMode::Alpha
                },
            );
            self.state.bind_vao(&self.gl, batch.vao_tag, &batch.vao);
            self.state.cmd.draw_elements_instanced(
                GL::TRIANGLES,
                6,
                GL::UNSIGNED_SHORT,
                0,
                batch.count,
            );
        }
        Ok(())
    }

    #[cfg(feature = "extras")]
    fn ensure_bloom_targets(&mut self) -> Result<()> {
        let targets_hdr = self.targets.as_ref().expect("targets initialized").hdr;
        let want_levels = usize::from(self.content.scene.environment.bloom_mip_levels.clamp(1, 5));
        let need_alloc = self.bloom.as_ref().is_none_or(|b| {
            b.size != self.size || b.hdr != targets_hdr || b.levels.len() != want_levels
        });
        if need_alloc {
            self.state.bind_texture(&self.gl, UNIT_BLOOM, 0, None);
            if let Some(old) = self.bloom.take() {
                old.destroy(&self.gl);
            }
            let built = GlBloomTargets::new(
                &self.gl,
                self.size,
                targets_hdr,
                want_levels,
                &mut self.state,
            )
            .or_else(|_| {
                GlBloomTargets::new(&self.gl, self.size, false, want_levels, &mut self.state)
            })?;
            self.bloom = Some(built);
        }
        Ok(())
    }

    #[cfg(feature = "extras")]
    #[allow(clippy::too_many_lines)]
    fn finish_pro(&mut self, wgpu_vp: Mat4, seconds: f32) -> Result<()> {
        let bloom_active = self.content.scene.environment.bloom_intensity > 0.0;
        if bloom_active {
            self.ensure_bloom_targets()?;
            let resolve_tex = &self
                .targets
                .as_ref()
                .expect("targets initialized")
                .resolve_tex;
            if let Some(bloom) = &self.bloom {
                run_bloom_chain(
                    &self.gl,
                    &mut self.programs,
                    &mut self.state,
                    &self.empty_vao,
                    self.empty_vao_tag,
                    self.size,
                    resolve_tex,
                    bloom,
                )?;
            }
        }

        self.state.cmd.bind_framebuffer(GL::FRAMEBUFFER, 0);
        self.state.set_cull_mode(&self.gl, CullMode::None, true);
        self.state.set_polygon_offset_params(&self.gl, None);
        self.state.set_depth_func(&self.gl, DepthFunc::LessEqual);
        self.state.set_depth_test(&self.gl, false);
        self.state.set_blend_mode(&self.gl, BlendMode::Opaque);
        self.state.set_alpha_to_coverage(&self.gl, false);
        let inv_vp = wgpu_vp.inverse().to_cols_array();
        #[cfg(feature = "extras")]
        let used_custom_post = if let Some(post) = &self.custom_post {
            let target = ActiveProgram::CustomPost(post.tag);
            if self.state.program != Some(target) {
                self.state.cmd.use_program(post.prog.id);
                self.state.program = Some(target);
            }
            self.state.cmd.uniform_mat4(post.prog.inv_vp_id, &inv_vp);
            self.state.cmd.uniform_1f(post.prog.time_id, seconds);
            true
        } else {
            false
        };
        #[cfg(not(feature = "extras"))]
        let used_custom_post = {
            let _ = seconds;
            false
        };
        if !used_custom_post {
            use_program(
                &self.gl,
                &mut self.programs,
                &mut self.state,
                ProgramKind::FinishPro,
            )?;
            if let Some(p) = self.programs[ProgramKind::FinishPro as usize].as_ref() {
                self.state.cmd.uniform_mat4(p.inv_vp_id, &inv_vp);
            }
        }
        let targets = self.targets.as_ref().expect("targets initialized");
        self.state.bind_texture(
            &self.gl,
            UNIT_SCENE,
            targets.resolve_tex.1,
            Some(&targets.resolve_tex.0),
        );
        if bloom_active && let Some(bloom) = &self.bloom {
            let level0 = &bloom.levels[0];
            self.state
                .bind_texture(&self.gl, UNIT_BLOOM, level0.tex.1, Some(&level0.tex.0));
        } else {
            self.state.bind_texture(
                &self.gl,
                UNIT_BLOOM,
                self.white_tex.1,
                Some(&self.white_tex.0),
            );
        }
        if self.needs_depth_resolve()
            && let Some(depth) = &targets.resolve_depth
        {
            self.state
                .bind_texture(&self.gl, UNIT_DEPTH, depth.tex.1, Some(&depth.tex.0));
        } else {
            self.state.bind_texture(
                &self.gl,
                UNIT_DEPTH,
                self.white_tex.1,
                Some(&self.white_tex.0),
            );
        }
        let (env_tex, env_tag) = if let Some(pref) = &self.ibl_prefilter {
            (&pref.pmrem_tex.0, pref.pmrem_tex.1)
        } else {
            self.content
                .surfaces
                .env_texture(&self.content.scene, &self.black_tex)
        };
        self.state
            .bind_texture(&self.gl, UNIT_ENV, env_tag, Some(env_tex));
        self.state
            .bind_vao(&self.gl, self.empty_vao_tag, &self.empty_vao);
        self.state.cmd.draw_arrays(GL::TRIANGLES, 0, 3);
        Ok(())
    }

    fn resolve_and_finish(&mut self, wgpu_vp: Mat4, eye: Vec3, seconds: f32) -> Result<()> {
        let width = gl_i32(self.size[0]);
        let height = gl_i32(self.size[1]);
        #[cfg(feature = "extras")]
        let has_splats = self.splats.is_some();
        #[cfg(not(feature = "extras"))]
        let has_splats = false;
        #[cfg(not(feature = "extras"))]
        let _ = eye;
        let need_depth = self.needs_depth_resolve() || has_splats;
        if need_depth {
            self.targets
                .as_mut()
                .expect("targets initialized")
                .ensure_depth(&self.gl, self.size, &mut self.state)?;
            self.state.bind_texture(&self.gl, UNIT_DEPTH, 0, None);
        }
        self.state.bind_texture(&self.gl, UNIT_SCENE, 0, None);
        self.state.flush();
        {
            let targets = self.targets.as_ref().expect("targets initialized");
            self.gl
                .bind_framebuffer(GL::READ_FRAMEBUFFER, Some(&targets.msaa_fbo));
            self.gl
                .bind_framebuffer(GL::DRAW_FRAMEBUFFER, Some(&targets.resolve_fbo));
            self.gl.blit_framebuffer(
                0,
                0,
                width,
                height,
                0,
                0,
                width,
                height,
                GL::COLOR_BUFFER_BIT,
                GL::NEAREST,
            );
            if need_depth && let Some(depth) = &targets.resolve_depth {
                self.gl
                    .bind_framebuffer(GL::DRAW_FRAMEBUFFER, Some(&depth.fbo));
                self.gl.blit_framebuffer(
                    0,
                    0,
                    width,
                    height,
                    0,
                    0,
                    width,
                    height,
                    GL::DEPTH_BUFFER_BIT,
                    GL::NEAREST,
                );
            }
        }
        let _ = self
            .gl
            .invalidate_framebuffer(GL::READ_FRAMEBUFFER, &self.invalidate_attachments);

        #[cfg(feature = "extras")]
        if has_splats {
            let splat_fbo = self
                .targets
                .as_mut()
                .expect("targets initialized")
                .ensure_splat_fbo(&self.gl)?
                .clone();
            self.gl.bind_framebuffer(GL::FRAMEBUFFER, Some(&splat_fbo));
            self.render_splats(wgpu_vp, eye, self.size)?;
        }

        #[cfg(feature = "extras")]
        if self.needs_finish_pro() {
            return self.finish_pro(wgpu_vp, seconds);
        }
        #[cfg(not(feature = "extras"))]
        let _ = (wgpu_vp, seconds);

        self.state.cmd.bind_framebuffer(GL::FRAMEBUFFER, 0);
        // Default canvas has depth:false and VS_FINISH emits a CW triangle matching GL::CW,
        // so Finish only disables culling if a preceding draw flipped cull_face to GL::FRONT.
        if self.state.cull_face != GL::BACK {
            self.state.set_cull_mode(&self.gl, CullMode::None, true);
        }
        self.state.set_polygon_offset_params(&self.gl, None);
        self.state.set_blend_mode(&self.gl, BlendMode::Opaque);
        self.state.set_alpha_to_coverage(&self.gl, false);
        use_program(
            &self.gl,
            &mut self.programs,
            &mut self.state,
            ProgramKind::Finish,
        )?;
        let resolve_tex = &self
            .targets
            .as_ref()
            .expect("targets initialized")
            .resolve_tex;
        self.state
            .bind_texture(&self.gl, UNIT_SCENE, resolve_tex.1, Some(&resolve_tex.0));
        self.state
            .bind_vao(&self.gl, self.empty_vao_tag, &self.empty_vao);
        self.state.cmd.draw_arrays(GL::TRIANGLES, 0, 3);
        Ok(())
    }

    fn bind_draw_resources(&mut self, mat_idx: usize, choice: DrawChoice, refraction_active: bool) {
        if choice.has(DRAW_MAT_UBO) {
            let mat = &self.content.surfaces.materials[mat_idx];
            self.state
                .bind_material_ubo(&self.gl, mat.ubo_tag, &mat.ubo);
        }
        if choice.has(DRAW_BASE_TEX) {
            let (tex, tag) = self
                .content
                .surfaces
                .texture_for(mat_idx, 0, true, &self.white_tex);
            self.state.bind_texture(&self.gl, UNIT_BASE, tag, Some(tex));
        }
        if choice.has(DRAW_FULL_MAPS) {
            let mtoon = self.content.scene.materials[mat_idx].mtoon.as_ref();
            let mr_srgb = mtoon.is_some_and(|mt| mt.shade_multiply_texture.is_some());
            let occ_srgb = mtoon.is_some_and(|mt| mt.matcap_texture.is_some());
            let (n_tex, n_tag) =
                self.content
                    .surfaces
                    .texture_for(mat_idx, 1, false, &self.white_tex);
            self.state
                .bind_texture(&self.gl, UNIT_NORMAL, n_tag, Some(n_tex));
            let (mr_tex, mr_tag) =
                self.content
                    .surfaces
                    .texture_for(mat_idx, 2, mr_srgb, &self.white_tex);
            self.state
                .bind_texture(&self.gl, UNIT_MR, mr_tag, Some(mr_tex));
            let (e_tex, e_tag) =
                self.content
                    .surfaces
                    .texture_for(mat_idx, 3, true, &self.white_tex);
            self.state
                .bind_texture(&self.gl, UNIT_EMISSIVE, e_tag, Some(e_tex));
            let (o_tex, o_tag) =
                self.content
                    .surfaces
                    .texture_for(mat_idx, 4, occ_srgb, &self.white_tex);
            self.state
                .bind_texture(&self.gl, UNIT_OCCLUSION, o_tag, Some(o_tex));
        }
        if choice.has(DRAW_SHADOW_MAP)
            && let Some((_, (s_tex, s_tag))) = &self.shadow
        {
            self.state
                .bind_texture(&self.gl, UNIT_SHADOW, *s_tag, Some(s_tex));
        }
        if choice.has(DRAW_ENV_REFRACT) {
            let (env_tex, env_tag) = if let Some(pref) = &self.ibl_prefilter {
                (&pref.pmrem_tex.0, pref.pmrem_tex.1)
            } else {
                self.content
                    .surfaces
                    .env_texture(&self.content.scene, &self.black_tex)
            };
            self.state
                .bind_texture(&self.gl, UNIT_ENV, env_tag, Some(env_tex));
            if refraction_active && let Some(refr) = &self.refraction {
                self.state
                    .bind_texture(&self.gl, UNIT_REFRACTION, refr.tex.1, Some(&refr.tex.0));
            } else {
                self.state.bind_texture(
                    &self.gl,
                    UNIT_REFRACTION,
                    self.black_tex.1,
                    Some(&self.black_tex.0),
                );
            }
        }
        if choice.has(DRAW_LIGHTS_TEX) {
            self.state.bind_texture(
                &self.gl,
                UNIT_LIGHT_TEX,
                self.light_data_tex.1,
                Some(&self.light_data_tex.0),
            );
            self.state.bind_texture(
                &self.gl,
                UNIT_TILE_GRID,
                self.tile_grid_tex.1,
                Some(&self.tile_grid_tex.0),
            );
            #[cfg(feature = "extras")]
            if let Some(ps) = &self.point_shadow {
                self.state
                    .bind_texture(&self.gl, UNIT_POINT_SHADOW, ps.tex.1, Some(&ps.tex.0));
            } else if let Some((_, (s_tex, s_tag))) = &self.shadow {
                self.state
                    .bind_texture(&self.gl, UNIT_POINT_SHADOW, *s_tag, Some(s_tex));
            }
            #[cfg(not(feature = "extras"))]
            if let Some((_, (s_tex, s_tag))) = &self.shadow {
                self.state
                    .bind_texture(&self.gl, UNIT_POINT_SHADOW, *s_tag, Some(s_tex));
            }
        }
    }

    fn batch_handedness(&self, range_start: u32, instances: u32, front: bool) -> BatchHandedness {
        if front {
            return BatchHandedness::AllFront;
        }
        if instances <= 1 {
            return BatchHandedness::AllBack;
        }
        let start = range_start.saturating_sub(self.content.poses_base) as usize;
        let end = start + instances as usize;
        if end > self.content.plan.poses.len() {
            return BatchHandedness::AllBack;
        }
        let mut any_front = false;
        let mut any_back = false;
        for pose in &self.content.plan.poses[start..end] {
            let m = &pose.model;
            let x = Vec3::new(m[0][0], m[0][1], m[0][2]);
            let y = Vec3::new(m[1][0], m[1][1], m[1][2]);
            let z = Vec3::new(m[2][0], m[2][1], m[2][2]);
            if x.dot(y.cross(z)) > 0.0 {
                any_front = true;
            } else {
                any_back = true;
            }
            if any_front && any_back {
                return BatchHandedness::Mixed;
            }
        }
        if any_back {
            BatchHandedness::AllBack
        } else {
            BatchHandedness::AllFront
        }
    }

    fn apply_material_pipeline_state(
        &mut self,
        mat_idx: usize,
        range_start: u32,
        instances: u32,
        front: bool,
        wboit: bool,
    ) {
        let mat = &self.content.scene.materials[mat_idx];
        let cull = mat.effective_cull_mode();
        let blend = mat.effective_blend_mode();
        let depth_test = mat.depth_test;
        let depth_write = mat.effective_depth_write();
        let depth_func = mat.depth_func;
        let color_write = self.pass_color_write_override.unwrap_or(mat.color_write);
        let alpha_to_coverage = mat.alpha_to_coverage && !wboit;
        let stencil = self.pass_stencil_override.or(mat.stencil);
        let poly_offset = mat.polygon_offset;
        if cull == CullMode::None {
            self.state.set_cull_mode(&self.gl, CullMode::None, true);
        } else {
            match self.batch_handedness(range_start, instances, front) {
                BatchHandedness::AllFront => self.state.set_cull_mode(&self.gl, cull, true),
                BatchHandedness::AllBack => self.state.set_cull_mode(&self.gl, cull, false),
                BatchHandedness::Mixed => self.state.set_cull_mode(&self.gl, CullMode::None, true),
            }
        }
        if !wboit {
            self.state.set_blend_mode(&self.gl, blend);
            self.state.set_depth_write(&self.gl, depth_write);
            self.state.set_color_write(&self.gl, color_write);
        }
        self.state
            .set_alpha_to_coverage(&self.gl, alpha_to_coverage);
        self.state.set_depth_test(&self.gl, depth_test);
        self.state.set_depth_func(&self.gl, depth_func);
        self.state.set_stencil(&self.gl, stencil);
        self.state.set_polygon_offset_params(&self.gl, poly_offset);
    }

    fn upload_raw_skin_palette_bone_tex(
        gl: &GL,
        palette: &mut GlSkinPalette,
        unit: u32,
        state: &mut GlState,
    ) -> Result<()> {
        state.bind_texture(gl, unit, palette.bone_tex_tag, Some(&palette.bone_tex));
        if palette.bone_tex_contents != BoneTexContents::RawSkin {
            let count = palette.skin_matrices.len();
            palette
                .bone_f32
                .copy_from(bytemuck::cast_slice(&palette.skin_matrices));
            state.activate_unit(gl, unit);
            gl.tex_sub_image_2d_with_i32_and_i32_and_u32_and_type_and_opt_array_buffer_view(
                GL::TEXTURE_2D,
                0,
                0,
                0,
                4,
                usize_i32(count),
                GL::RGBA,
                GL::FLOAT,
                Some(palette.bone_f32.as_ref()),
            )
            .map_err(|err| js_err("raw skin bone texture upload failed", err))?;
            palette.bone_tex_contents = BoneTexContents::RawSkin;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn draw_raw_shader(
        &mut self,
        slot: usize,
        geom: usize,
        mat_idx: usize,
        range_start: u32,
        instances: u32,
        skinned: bool,
        morphed: bool,
        seconds: f32,
        is_shadow: bool,
    ) -> Result<()> {
        self.draw_raw_shader_inner(
            slot,
            geom,
            mat_idx,
            range_start,
            instances,
            skinned,
            morphed,
            seconds,
            is_shadow,
            false,
        )
    }

    #[allow(
        clippy::too_many_arguments,
        clippy::too_many_lines,
        clippy::fn_params_excessive_bools
    )]
    fn draw_raw_shader_inner(
        &mut self,
        slot: usize,
        geom: usize,
        mat_idx: usize,
        range_start: u32,
        instances: u32,
        skinned: bool,
        morphed: bool,
        seconds: f32,
        is_shadow: bool,
        warmup_single_tri: bool,
    ) -> Result<()> {
        let wants_shadow = !is_shadow
            && self
                .raw_shaders
                .get(slot)
                .and_then(Option::as_ref)
                .is_some_and(|r| r.desc.uses_engine_shadow());
        if wants_shadow && self.shadow.is_none() {
            self.ensure_shadow_targets()?;
        }
        let max_units = self.max_texture_units;
        let max_combined_units = self.max_combined_texture_units;
        let (
            use_skin,
            use_morph,
            has_joint_block,
            bone_unit,
            morph_unit,
            shadow_unit,
            env_unit,
            u_morph_pairs_loc,
            u_morph_info_loc,
        ) = {
            let raw = self.raw_shaders[slot]
                .as_mut()
                .expect("raw shader slot active");
            let use_skin = skinned && raw.desc.supports_skinning;
            let use_morph = morphed && raw.desc.supports_morph;
            raw.ensure_variant(&self.gl, use_skin, use_morph, false, &mut self.state)?;
            let prog = raw.variants[GlRawShader::variant_index(use_skin, use_morph)]
                .as_mut()
                .expect("raw shader variant initialized");
            prog.finalize_blocking(&self.gl, &raw.desc, &self.state)?;
            let active = ActiveProgram::Raw(prog.tag);
            if self.state.program != Some(active) {
                self.state.cmd.use_program(prog.id);
                self.state.program = Some(active);
            }
            if prog.u_time_id != 0 && prog.last_time.to_bits() != seconds.to_bits() {
                self.state.cmd.uniform_1f(prog.u_time_id, seconds);
                prog.last_time = seconds;
            }
            if prog.dirty_uniforms != 0 {
                prog.upload_uniforms(&self.gl, &raw.desc.uniforms, &mut self.state);
            }
            if prog.has_material_block {
                let mat = &self.content.surfaces.materials[mat_idx];
                self.state
                    .bind_material_ubo(&self.gl, mat.ubo_tag, &mat.ubo);
            }
            let reserve_shadow = u32::from(
                prog.u_komyo_shadow_map_id != 0 && usize_u32(raw.desc.textures.len()) >= max_units,
            );
            let user_unit_cap = max_units.saturating_sub(reserve_shadow);
            if !raw.desc.textures.is_empty() {
                if prog.tex_slots.len() != raw.desc.textures.len() {
                    prog.refresh_tex_slots(&self.gl, &raw.desc, &self.state);
                }
                let tex_env = RawTextureBindEnv {
                    gl: &self.gl,
                    render_targets: &self.render_targets,
                    targets: self.targets.as_ref(),
                    refraction: self.refraction.as_ref(),
                    shadow: self.shadow.as_ref(),
                    #[cfg(feature = "extras")]
                    point_shadow: self.point_shadow.as_ref(),
                    ibl_prefilter: self.ibl_prefilter.as_ref(),
                    retained_bitmaps: &self.retained_bitmaps,
                    white_tex: &self.white_tex,
                    black_tex: &self.black_tex,
                    white_3d_tex: &self.white_3d_tex,
                };
                for (unit_idx, (&source, (loc_id, last_unit))) in raw
                    .desc
                    .textures
                    .values()
                    .zip(prog.tex_slots.iter_mut())
                    .enumerate()
                {
                    if *loc_id == 0 {
                        continue;
                    }
                    let unit = usize_u32(unit_idx);
                    if unit >= user_unit_cap {
                        break;
                    }
                    bind_raw_texture_source(
                        &tex_env,
                        &mut self.content,
                        &mut self.state,
                        unit,
                        source,
                        is_shadow,
                    )?;
                    let unit_i = gl_i32(unit);
                    if *last_unit != unit_i {
                        self.state.cmd.uniform_1i(*loc_id, unit_i);
                        *last_unit = unit_i;
                    }
                }
            }
            let mut next_unit = usize_u32(raw.desc.textures.len()).min(user_unit_cap);
            // Never place `sampler2DShadow` (`u_komyo_shadow_map`) on unit 0 where unbound
            // `sampler2D`/`sampler3D`/`samplerCube` uniforms default in WebGL 2.
            if next_unit == 0 && prog.u_komyo_shadow_map_id != 0 && max_units > 1 {
                self.state
                    .bind_texture(&self.gl, 0, self.white_tex.1, Some(&self.white_tex.0));
                next_unit = 1;
            }
            let assign_unit = |next: &mut u32,
                               limit: u32,
                               loc_id: u32,
                               cached: &mut i32,
                               cmd: &mut GlCmdBuf|
             -> Option<u32> {
                if loc_id == 0 || *next >= limit {
                    return None;
                }
                let u = *next;
                *next += 1;
                let ui = gl_i32(u);
                if *cached != ui {
                    cmd.uniform_1i(loc_id, ui);
                    *cached = ui;
                }
                Some(u)
            };
            // Fragment-stage engine samplers share the fragment limit (`max_units`), starting with
            // `sampler2DShadow` so it never collides with a `sampler2D`.
            let shadow_unit = assign_unit(
                &mut next_unit,
                max_units,
                prog.u_komyo_shadow_map_id,
                &mut prog.shadow_tex_unit,
                &mut self.state.cmd,
            );
            let env_unit = assign_unit(
                &mut next_unit,
                max_units,
                prog.u_komyo_env_map_id,
                &mut prog.env_tex_unit,
                &mut self.state.cmd,
            );
            // Vertex-stage samplers (`u_bone_tex`, `u_morph_tex`) allocate from the WebGL2
            // `MAX_COMBINED_TEXTURE_IMAGE_UNITS` budget (>= 32 even on 16-unit mobile GPUs) so
            // 15-16 sampler fragment shaders never starve GPU skinning or morph targets.
            let mut next_vs_unit = next_unit;
            let bone_unit = if use_skin {
                let u = assign_unit(
                    &mut next_vs_unit,
                    max_combined_units,
                    prog.u_bone_tex_id,
                    &mut prog.bone_tex_unit,
                    &mut self.state.cmd,
                );
                crate::scene::check(
                    prog.u_bone_tex_id == 0 || u.is_some(),
                    "combined texture unit budget exhausted for u_bone_tex",
                )?;
                u
            } else {
                None
            };
            let morph_unit = if use_morph {
                let u = assign_unit(
                    &mut next_vs_unit,
                    max_combined_units,
                    prog.u_morph_tex_id,
                    &mut prog.morph_tex_unit,
                    &mut self.state.cmd,
                );
                crate::scene::check(
                    prog.u_morph_tex_id == 0 || u.is_some(),
                    "combined texture unit budget exhausted for u_morph_tex",
                )?;
                u
            } else {
                None
            };
            (
                use_skin,
                use_morph,
                prog.has_joint_block,
                bone_unit,
                morph_unit,
                shadow_unit,
                env_unit,
                prog.u_morph_pairs_id,
                prog.u_morph_info_id,
            )
        };

        if let Some(u) = shadow_unit {
            if !is_shadow && let Some((_, (stex, stag))) = &self.shadow {
                self.state.bind_texture(&self.gl, u, *stag, Some(stex));
            } else {
                self.state
                    .bind_texture(&self.gl, u, self.black_tex.1, Some(&self.black_tex.0));
            }
        }
        if let Some(u) = env_unit {
            let tex_env = RawTextureBindEnv {
                gl: &self.gl,
                render_targets: &self.render_targets,
                targets: self.targets.as_ref(),
                refraction: self.refraction.as_ref(),
                shadow: self.shadow.as_ref(),
                #[cfg(feature = "extras")]
                point_shadow: self.point_shadow.as_ref(),
                ibl_prefilter: self.ibl_prefilter.as_ref(),
                retained_bitmaps: &self.retained_bitmaps,
                white_tex: &self.white_tex,
                black_tex: &self.black_tex,
                white_3d_tex: &self.white_3d_tex,
            };
            bind_raw_texture_source(
                &tex_env,
                &mut self.content,
                &mut self.state,
                u,
                TextureBindingSource::EngineEnvIbl,
                is_shadow,
            )?;
        }
        if use_skin
            && let Some(source) = self
                .content
                .skins
                .streams
                .get(geom)
                .and_then(Option::as_ref)
                .map(|s| s.source)
        {
            let palette = self.content.skins.palette_mut(source);
            if has_joint_block {
                bind_skin_palette_ubo(&self.gl, palette, &mut self.state)?;
            }
            if let Some(u) = bone_unit {
                Self::upload_raw_skin_palette_bone_tex(&self.gl, palette, u, &mut self.state)?;
            }
        }
        if use_morph
            && let Some(u) = morph_unit
            && let Some(morph) = self.content.morphs.get(geom).and_then(Option::as_ref)
        {
            self.state
                .bind_texture(&self.gl, u, morph.tex.1, Some(&morph.tex.0));
            if u_morph_pairs_loc != 0 {
                self.state
                    .cmd
                    .uniform_4fv(u_morph_pairs_loc, bytemuck::cast_slice(&morph.active_pairs));
            }
            if u_morph_info_loc != 0 {
                self.state.cmd.uniform_4i(
                    u_morph_info_loc,
                    morph.vert_count,
                    morph.active_count,
                    morph.has_normals,
                    morph.stride(),
                );
            }
        }
        if warmup_single_tri {
            return self.draw_warmup_triangle(geom);
        }
        self.draw_non_projected_mesh(geom, range_start, instances, false, false)
    }

    #[allow(clippy::too_many_lines)]
    fn draw_main_batch(
        &mut self,
        batch_idx: usize,
        camera: Camera,
        seconds: f32,
        gl_vp: Mat4,
        refraction_active: bool,
        wboit: bool,
    ) -> Result<()> {
        let batch = &self.content.plan.batches[batch_idx];
        let geom = batch.geometry;
        let mat_idx = batch.material;
        let range_start = batch.range.start;
        let instances = batch.range.end - batch.range.start;
        let front = batch.front;

        let skinned = self
            .content
            .skins
            .streams
            .get(geom)
            .is_some_and(Option::is_some);
        let morphed = self.content.morphs.get(geom).is_some_and(Option::is_some);

        let raw_slot = if camera.wireframe || self.active_raw_shaders == 0 {
            None
        } else {
            self.content.scene.materials[mat_idx]
                .raw_shader
                .and_then(|s| usize::try_from(s).ok())
                .filter(|&s| s < self.raw_shaders.len() && self.raw_shaders[s].is_some())
        };
        if let Some(slot) = raw_slot {
            self.apply_material_pipeline_state(mat_idx, range_start, instances, front, wboit);
            return self.draw_raw_shader(
                slot,
                geom,
                mat_idx,
                range_start,
                instances,
                skinned,
                morphed,
                seconds,
                false,
            );
        }

        #[cfg(feature = "extras")]
        {
            let custom_slot = if camera.wireframe {
                None
            } else {
                self.content.scene.materials[mat_idx]
                    .custom_shader
                    .and_then(|s| usize::try_from(s).ok())
                    .filter(|&s| s < self.custom_shaders.len() && self.custom_shaders[s].is_some())
            };

            if let Some(slot) = custom_slot {
                self.custom_shaders[slot]
                    .as_mut()
                    .expect("custom shader present")
                    .bind_variant(&self.gl, skinned, wboit, seconds, &mut self.state)?;
                let flags = DRAW_MAT_UBO
                    | DRAW_BASE_TEX
                    | DRAW_FULL_MAPS
                    | DRAW_SHADOW_MAP
                    | DRAW_ENV_REFRACT
                    | DRAW_LIGHTS_TEX;
                self.apply_material_pipeline_state(mat_idx, range_start, instances, front, wboit);
                self.bind_draw_resources(
                    mat_idx,
                    DrawChoice::new(ProgramKind::Lit, flags),
                    refraction_active,
                );
                if skinned {
                    self.bind_skin_ubo_for_geom(geom)?;
                }
                return self.draw_non_projected_mesh(geom, range_start, instances, false, false);
            }
        }

        if morphed && !camera.wireframe {
            let is_lit = camera.light == 3 || !self.content.scene.materials[mat_idx].unlit;
            let (program, flags) = match (skinned, is_lit, wboit) {
                (true, true, false) => (
                    ProgramKind::SkinMorphLit,
                    DRAW_MAT_UBO
                        | DRAW_BASE_TEX
                        | DRAW_FULL_MAPS
                        | DRAW_SHADOW_MAP
                        | DRAW_ENV_REFRACT
                        | DRAW_LIGHTS_TEX,
                ),
                (true, true, true) => (
                    ProgramKind::SkinMorphWboit,
                    DRAW_MAT_UBO
                        | DRAW_BASE_TEX
                        | DRAW_FULL_MAPS
                        | DRAW_SHADOW_MAP
                        | DRAW_ENV_REFRACT
                        | DRAW_LIGHTS_TEX,
                ),
                (true, false, false) => (
                    ProgramKind::SkinMorphColor,
                    DRAW_MAT_UBO | DRAW_BASE_TEX | DRAW_FULL_MAPS,
                ),
                (true, false, true) => (
                    ProgramKind::SkinMorphWboitColor,
                    DRAW_MAT_UBO | DRAW_BASE_TEX | DRAW_FULL_MAPS,
                ),
                (false, true, false) => (
                    ProgramKind::MorphLit,
                    DRAW_MAT_UBO
                        | DRAW_BASE_TEX
                        | DRAW_FULL_MAPS
                        | DRAW_SHADOW_MAP
                        | DRAW_ENV_REFRACT
                        | DRAW_LIGHTS_TEX,
                ),
                (false, true, true) => (
                    ProgramKind::WboitMorphLit,
                    DRAW_MAT_UBO
                        | DRAW_BASE_TEX
                        | DRAW_FULL_MAPS
                        | DRAW_SHADOW_MAP
                        | DRAW_ENV_REFRACT
                        | DRAW_LIGHTS_TEX,
                ),
                (false, false, false) => (
                    ProgramKind::MorphColor,
                    DRAW_MAT_UBO | DRAW_BASE_TEX | DRAW_FULL_MAPS,
                ),
                (false, false, true) => (
                    ProgramKind::WboitMorphColor,
                    DRAW_MAT_UBO | DRAW_BASE_TEX | DRAW_FULL_MAPS,
                ),
            };
            let has_non_uniform = if skinned {
                self.bind_skin_ubo_for_geom(geom)?
            } else {
                false
            };
            let spec_mask = compute_spec_mask(
                &self.content.scene.materials[mat_idx],
                &self.content.meshes[geom],
                &self.content.scene.environment,
                has_non_uniform,
            );
            use_program_spec(
                &self.gl,
                &mut self.programs,
                &mut self.spec_programs,
                &mut self.state,
                program,
                spec_mask,
            )?;
            self.bind_morph_uniforms(geom, program, spec_mask);
            self.apply_material_pipeline_state(mat_idx, range_start, instances, front, wboit);
            self.bind_draw_resources(mat_idx, DrawChoice::new(program, flags), refraction_active);
            self.draw_non_projected_mesh(geom, range_start, instances, false, false)?;
            self.maybe_draw_mtoon_outline(
                mat_idx,
                geom,
                range_start,
                instances,
                front,
                skinned,
                true,
                camera.wireframe || wboit,
                refraction_active,
            )?;
            return Ok(());
        }

        if wboit && !camera.wireframe {
            let is_lit = camera.light == 3 || !self.content.scene.materials[mat_idx].unlit;
            let (program, flags) = match (is_lit, skinned) {
                (true, false) => (
                    ProgramKind::WboitLit,
                    DRAW_MAT_UBO
                        | DRAW_BASE_TEX
                        | DRAW_FULL_MAPS
                        | DRAW_SHADOW_MAP
                        | DRAW_ENV_REFRACT
                        | DRAW_LIGHTS_TEX,
                ),
                (true, true) => (
                    ProgramKind::WboitSkinLit,
                    DRAW_MAT_UBO
                        | DRAW_BASE_TEX
                        | DRAW_FULL_MAPS
                        | DRAW_SHADOW_MAP
                        | DRAW_ENV_REFRACT
                        | DRAW_LIGHTS_TEX,
                ),
                (false, false) => (
                    ProgramKind::WboitColor,
                    DRAW_MAT_UBO | DRAW_BASE_TEX | DRAW_FULL_MAPS,
                ),
                (false, true) => (
                    ProgramKind::WboitSkinColor,
                    DRAW_MAT_UBO | DRAW_BASE_TEX | DRAW_FULL_MAPS,
                ),
            };
            let has_non_uniform = if skinned {
                self.bind_skin_ubo_for_geom(geom)?
            } else {
                false
            };
            let spec_mask = compute_spec_mask(
                &self.content.scene.materials[mat_idx],
                &self.content.meshes[geom],
                &self.content.scene.environment,
                has_non_uniform,
            );
            use_program_spec(
                &self.gl,
                &mut self.programs,
                &mut self.spec_programs,
                &mut self.state,
                program,
                spec_mask,
            )?;
            self.apply_material_pipeline_state(mat_idx, range_start, instances, front, true);
            self.bind_draw_resources(mat_idx, DrawChoice::new(program, flags), refraction_active);
            return self.draw_non_projected_mesh(geom, range_start, instances, false, false);
        }

        let env = &self.content.scene.environment;
        let fog_active = env.fog_mode != FogMode::None;
        let clip_active = !env.clip_planes.is_empty();
        #[cfg(feature = "extras")]
        let env_lit_legacy = {
            let hdr_env_active = env.hdr_env_texture.is_some() || self.ibl_prefilter.is_some();
            env.lights.is_empty()
                && env.ambient_intensity <= 0.0
                && env.ibl_intensity <= 0.0
                && !fog_active
                && !clip_active
                && !hdr_env_active
                && env.shadow_softness <= 0.001
                && env.shadow_map_size == 1024
                && env.spot_shadow_index.is_none()
                && env.shadow_cascades == 1
                && env.point_shadow_index.is_none()
                && !env.oit_enabled
        };
        #[cfg(not(feature = "extras"))]
        let env_lit_legacy = false;
        #[cfg(feature = "extras")]
        let (use_compact_vbo, use_mvp) = (
            !camera.wireframe && self.content.instance_stream != InstanceStream::Poses,
            !camera.wireframe && self.content.instance_stream == InstanceStream::MvpModels,
        );
        #[cfg(not(feature = "extras"))]
        let (use_compact_vbo, use_mvp) = (false, false);
        let choice = choose_draw(
            &self.content.scene.materials[mat_idx],
            &self.content.surfaces.materials[mat_idx],
            camera,
            &self.content.meshes[geom],
            front,
            self.content
                .skins
                .streams
                .get(geom)
                .and_then(Option::as_ref),
            self.content.skins.independent || self.depth_prepass_invariant,
            use_mvp,
            env_lit_legacy,
            fog_active || clip_active,
        );

        let mut has_non_uniform = false;
        #[cfg(feature = "extras")]
        let mut projected_target: Option<(usize, usize, i32)> = None;
        if let Some(stream) = self
            .content
            .skins
            .streams
            .get(geom)
            .and_then(Option::as_ref)
        {
            #[cfg(feature = "extras")]
            if choice.has(DRAW_PROJECTED)
                && let GlSkinSource::Actor { actor, palette } = stream.source
            {
                projected_target = Some((actor, palette, stream.start_byte_offset));
            } else {
                has_non_uniform = self.bind_skin_ubo_for_geom(geom)?;
            }
            #[cfg(not(feature = "extras"))]
            {
                let _ = stream;
                has_non_uniform = self.bind_skin_ubo_for_geom(geom)?;
            }
        }
        let spec_mask = compute_spec_mask(
            &self.content.scene.materials[mat_idx],
            &self.content.meshes[geom],
            &self.content.scene.environment,
            has_non_uniform,
        );
        use_program_spec(
            &self.gl,
            &mut self.programs,
            &mut self.spec_programs,
            &mut self.state,
            choice.program,
            spec_mask,
        )?;
        if camera.wireframe {
            self.state.restore_default_pipeline_state(&self.gl);
        } else {
            self.apply_material_pipeline_state(mat_idx, range_start, instances, front, wboit);
        }
        self.bind_draw_resources(mat_idx, choice, refraction_active);

        #[cfg(feature = "extras")]
        if let Some((actor, palette, start_byte)) = projected_target {
            return self.draw_projected_skin(actor, palette, geom, start_byte, instances, gl_vp);
        }
        #[cfg(not(feature = "extras"))]
        let _ = gl_vp;

        self.draw_non_projected_mesh(
            geom,
            range_start,
            instances,
            camera.wireframe,
            use_compact_vbo,
        )?;
        self.maybe_draw_mtoon_outline(
            mat_idx,
            geom,
            range_start,
            instances,
            front,
            skinned,
            false,
            camera.wireframe || wboit,
            refraction_active,
        )
    }

    #[allow(clippy::too_many_arguments, clippy::fn_params_excessive_bools)]
    fn maybe_draw_mtoon_outline(
        &mut self,
        mat_idx: usize,
        geom: usize,
        range_start: u32,
        instances: u32,
        front: bool,
        skinned: bool,
        morphed: bool,
        skip: bool,
        refraction_active: bool,
    ) -> Result<()> {
        if skip || self.pass_color_write_override == Some(false) {
            return Ok(());
        }
        let mat = &self.content.scene.materials[mat_idx];
        let Some(mt) = mat.mtoon else {
            return Ok(());
        };
        if mat.unlit || mat.custom_shader.is_some() || mt.outline_width <= 1e-5 {
            return Ok(());
        }
        let prog = match (skinned, morphed) {
            (true, true) => ProgramKind::MToonOutlineSkinMorph,
            (true, false) => ProgramKind::MToonOutlineSkin,
            (false, true) => ProgramKind::MToonOutlineMorph,
            (false, false) => ProgramKind::MToonOutline,
        };
        let has_non_uniform = if skinned {
            self.bind_skin_ubo_for_geom(geom)?
        } else {
            false
        };
        let spec_mask = compute_spec_mask(
            &self.content.scene.materials[mat_idx],
            &self.content.meshes[geom],
            &self.content.scene.environment,
            has_non_uniform,
        );
        use_program_spec(
            &self.gl,
            &mut self.programs,
            &mut self.spec_programs,
            &mut self.state,
            prog,
            spec_mask,
        )?;
        if morphed {
            self.bind_morph_uniforms(geom, prog, spec_mask);
        }
        self.state.set_cull_mode(&self.gl, CullMode::Front, front);
        let flags = DRAW_MAT_UBO
            | DRAW_BASE_TEX
            | DRAW_FULL_MAPS
            | DRAW_SHADOW_MAP
            | DRAW_ENV_REFRACT
            | DRAW_LIGHTS_TEX;
        self.bind_draw_resources(mat_idx, DrawChoice::new(prog, flags), refraction_active);
        self.draw_non_projected_mesh(geom, range_start, instances, false, false)
    }

    #[cfg(feature = "extras")]
    fn draw_projected_skin(
        &mut self,
        actor_id: usize,
        pal_idx: usize,
        geom: usize,
        start_byte: i32,
        instances: u32,
        gl_vp: Mat4,
    ) -> Result<()> {
        let actor = &self.content.actors[actor_id];
        let vp_root = gl_vp * actor.placement();
        let actor_skin = self.content.skins.actors[actor_id]
            .as_mut()
            .expect("mounted GPU actor");
        let palette = &mut actor_skin.palettes[pal_idx];
        self.state.bind_texture(
            &self.gl,
            UNIT_BONES,
            palette.bone_tex_tag,
            Some(&palette.bone_tex),
        );
        if palette.bone_tex_contents != BoneTexContents::Projected(vp_root) {
            let count = palette.entries.len();
            actor.write_projected_palette(
                &palette.entries,
                vp_root,
                &mut self.proj_staging[..count],
            );
            palette
                .bone_f32
                .copy_from(bytemuck::cast_slice(&self.proj_staging[..count]));
            self.state.activate_unit(&self.gl, UNIT_BONES);
            self.gl
                .tex_sub_image_2d_with_i32_and_i32_and_u32_and_type_and_opt_array_buffer_view(
                    GL::TEXTURE_2D,
                    0,
                    0,
                    0,
                    4,
                    usize_i32(count),
                    GL::RGBA,
                    GL::FLOAT,
                    Some(palette.bone_f32.as_ref()),
                )
                .map_err(|err| js_err("bone texture upload failed", err))?;
            palette.bone_tex_contents = BoneTexContents::Projected(vp_root);
        }
        self.state.bind_vao(
            &self.gl,
            actor_skin.packed.packed_vao_tag,
            &actor_skin.packed.packed_vao,
        );
        let mesh = &self.content.meshes[geom];
        let mut count = mesh.draw_count;
        if self.pass_fp_only
            && let Some(body_cnt) = mesh.fp_body_draw_count
        {
            count = count.min(body_cnt);
        }
        if count <= 0 {
            return Ok(());
        }
        let elem_bytes = if actor_skin.packed.index_type == GL::UNSIGNED_SHORT {
            2
        } else {
            4
        };
        let byte_offset = start_byte + usize_i32(mesh.draw_start * elem_bytes);
        if instances == 1 {
            self.state.cmd.draw_elements(
                GL::TRIANGLES,
                count,
                actor_skin.packed.index_type,
                byte_offset,
            );
        } else {
            self.state.cmd.draw_elements_instanced(
                GL::TRIANGLES,
                count,
                actor_skin.packed.index_type,
                byte_offset,
                gl_i32(instances),
            );
        }
        Ok(())
    }

    #[allow(clippy::too_many_lines)]
    #[inline(never)]
    fn upload_mesh_vbo_ibo(
        gl: &GL,
        mesh: &mut GlMesh,
        verts: &[Vertex],
        indices: &[u32],
    ) -> Result<()> {
        mesh.vbo = Some(std::rc::Rc::new(create_buffer_data(
            gl,
            GL::ARRAY_BUFFER,
            bytemuck::cast_slice(verts),
            GL::STATIC_DRAW,
        )?));
        let ibo = gl
            .create_buffer()
            .context("failed to allocate solid index buffer")?;
        mesh.index_type = upload_index_data(gl, &ibo, indices, verts.len());
        mesh.solid_ibo = Some(std::rc::Rc::new(ibo));
        Ok(())
    }

    #[inline(never)]
    fn upload_missing_custom_attrs(
        gl: &GL,
        scene: &Scene,
        skins: &GlSkins,
        mesh: &mut GlMesh,
        geom: usize,
    ) -> Result<()> {
        let Some(attrs) = scene.geometry_custom_attrs.get(geom) else {
            return Ok(());
        };
        let reorder = if mesh.is_reordered() {
            skins.new_to_old(geom)
        } else {
            None
        };
        for (slot, attr) in attrs.iter().take(MAX_CUSTOM_VERTEX_ATTRS).enumerate() {
            if mesh.custom_attr_vbos[slot].is_none() {
                let eff_reorder = if attr.divisor == 0 { reorder } else { None };
                mesh.custom_attr_vbos[slot] =
                    Some(upload_custom_attr_buffer(gl, &attr.data, eff_reorder)?);
                mesh.custom_attr_divisors[slot] = attr.divisor;
                mesh.custom_attr_caps[slot] = eff_reorder.map_or(attr.data.len(), <[usize]>::len);
            }
        }
        Ok(())
    }

    fn ensure_mesh_buffers(&mut self, geom: usize, wireframe: bool) -> Result<()> {
        if (self.content.meshes[geom].vbo.is_none()
            || self.content.meshes[geom].solid_ibo.is_none())
            && let Some(src_g) = self.content.meshes[geom].shared_from
            && src_g != geom
            && src_g < self.content.meshes.len()
        {
            self.ensure_mesh_buffers(src_g, false)?;
            let shared_vbo = self.content.meshes[src_g].vbo.clone();
            let shared_indices = self.content.meshes[src_g].solid_ibo.clone();
            let src_idx_type = self.content.meshes[src_g].index_type;
            let mesh = &mut self.content.meshes[geom];
            mesh.vbo = shared_vbo;
            mesh.solid_ibo = shared_indices;
            mesh.index_type = src_idx_type;
            Self::upload_missing_custom_attrs(
                &self.gl,
                &self.content.scene,
                &self.content.skins,
                mesh,
                geom,
            )?;
        }
        let c = &mut self.content;
        let mesh = &mut c.meshes[geom];
        if mesh.vbo.is_none() || mesh.solid_ibo.is_none() {
            self.state.unbind_vao(&self.gl);
            self.state.flush();
            if let Some(stream) = c.skins.streams.get(geom).and_then(Option::as_ref)
                && let GlSkinSource::Actor { actor, .. } = stream.source
                && let Some(local_geom) = stream.local_geom
            {
                let rig = c.actors[actor].rig.as_ref().expect("mounted GPU actor rig");
                let (_, _, rest, _) = rig
                    .gpu_bindings()
                    .find(|&(local, _, _, _)| local == local_geom)
                    .expect("skin binding exists for geometry");
                #[cfg(feature = "extras")]
                if mesh.reordered
                    && let Some(map) = stream.new_to_old.as_deref()
                {
                    let mut reordered_rest = Vec::with_capacity(rest.len());
                    for &old_idx in map {
                        reordered_rest.push(rest[old_idx]);
                    }
                    Self::upload_mesh_vbo_ibo(
                        &self.gl,
                        mesh,
                        &reordered_rest,
                        &stream.opt_indices,
                    )?;
                } else {
                    Self::upload_mesh_vbo_ibo(
                        &self.gl,
                        mesh,
                        rest,
                        &c.scene.geometries[geom].indices,
                    )?;
                }
                #[cfg(not(feature = "extras"))]
                Self::upload_mesh_vbo_ibo(&self.gl, mesh, rest, &c.scene.geometries[geom].indices)?;
            } else {
                let geometry = &c.scene.geometries[geom];
                Self::upload_mesh_vbo_ibo(&self.gl, mesh, &geometry.vertices, &geometry.indices)?;
            }
            Self::upload_missing_custom_attrs(&self.gl, &c.scene, &c.skins, mesh, geom)?;
        }
        #[cfg(feature = "extras")]
        if wireframe && mesh.wire_ibo.is_none() {
            self.state.unbind_vao(&self.gl);
            self.state.flush();
            let src_indices: &[u32] = if mesh.reordered {
                &c.skins
                    .streams
                    .get(geom)
                    .and_then(Option::as_ref)
                    .expect("reordered mesh has skin stream")
                    .opt_indices
            } else {
                &c.scene.geometries[geom].indices
            };
            let wire_indices = build_wire_indices(src_indices);
            mesh.wire_ibo = Some(create_buffer_data(
                &self.gl,
                GL::ELEMENT_ARRAY_BUFFER,
                bytemuck::cast_slice(&wire_indices),
                GL::STATIC_DRAW,
            )?);
        }
        #[cfg(not(feature = "extras"))]
        let _ = wireframe;
        Ok(())
    }

    #[allow(clippy::too_many_lines)]
    fn draw_non_projected_mesh(
        &mut self,
        geom: usize,
        range_start: u32,
        instances: u32,
        wireframe: bool,
        use_compact: bool,
    ) -> Result<()> {
        self.ensure_mesh_buffers(geom, wireframe)?;
        let c = &mut self.content;
        let mesh = &mut c.meshes[geom];
        let vbo = mesh.vbo.as_ref().expect("mesh vbo initialized");
        let dyn_pn_vbo = mesh.dyn_pn_vbo.as_ref();
        let skin_bind = c
            .skins
            .streams
            .get(geom)
            .and_then(Option::as_ref)
            .map(|stream| {
                (
                    c.skins.packed_vbo_for_stream(stream),
                    stream.vert_byte_offset,
                )
            });

        let custom_vbos = &mesh.custom_attr_vbos;
        let custom_divisors = &mesh.custom_attr_divisors;
        #[cfg(feature = "extras")]
        let (cache, ibo, inst_vbo, compact_inst) = if wireframe {
            (
                &mut mesh.wire_vaos,
                mesh.wire_ibo.as_ref().expect("wire IBO initialized"),
                c.poses_vbo.as_ref().expect("poses VBO initialized"),
                false,
            )
        } else if use_compact {
            (
                &mut mesh.solid_model_vaos,
                mesh.solid_ibo.as_deref().expect("solid IBO initialized"),
                c.models_vbo.as_ref().expect("models VBO initialized"),
                true,
            )
        } else {
            (
                &mut mesh.solid_pose_vaos,
                mesh.solid_ibo.as_deref().expect("solid IBO initialized"),
                c.poses_vbo.as_ref().expect("poses VBO initialized"),
                false,
            )
        };
        #[cfg(not(feature = "extras"))]
        let (cache, ibo, inst_vbo, compact_inst) = {
            let _ = (use_compact, wireframe);
            (
                &mut mesh.solid_pose_vaos,
                mesh.solid_ibo.as_deref().expect("solid IBO initialized"),
                c.poses_vbo.as_ref().expect("poses VBO initialized"),
                false,
            )
        };
        bind_or_create_vao_cached(
            &self.gl,
            cache,
            vbo,
            dyn_pn_vbo,
            ibo,
            inst_vbo,
            compact_inst,
            skin_bind,
            custom_vbos,
            custom_divisors,
            range_start,
            &mut self.state,
        )?;

        let (mode, count, index_type, byte_offset) = if wireframe {
            (GL::LINES, mesh.count * 2, GL::UNSIGNED_INT, 0)
        } else {
            let elem_bytes = if mesh.index_type == GL::UNSIGNED_SHORT {
                2
            } else {
                4
            };
            let mut draw_count = mesh.draw_count;
            if self.pass_fp_only
                && let Some(body_cnt) = mesh.fp_body_draw_count
            {
                draw_count = draw_count.min(body_cnt);
            }
            (
                GL::TRIANGLES,
                draw_count,
                mesh.index_type,
                usize_i32(mesh.draw_start * elem_bytes),
            )
        };
        if count <= 0 {
            return Ok(());
        }
        if instances == 1 {
            self.state
                .cmd
                .draw_elements(mode, count, index_type, byte_offset);
        } else {
            self.state.cmd.draw_elements_instanced(
                mode,
                count,
                index_type,
                byte_offset,
                gl_i32(instances),
            );
        }
        Ok(())
    }
}

#[allow(clippy::too_many_arguments)]
fn build_cached_vao(
    gl: &GL,
    vbo: &WebGlBuffer,
    dyn_pn_vbo: Option<&WebGlBuffer>,
    ibo: &WebGlBuffer,
    inst_vbo: &WebGlBuffer,
    compact_inst: bool,
    skin_bind: Option<(&WebGlBuffer, i32)>,
    custom_vbos: &[Option<WebGlBuffer>; MAX_CUSTOM_VERTEX_ATTRS],
    custom_divisors: &[u32; MAX_CUSTOM_VERTEX_ATTRS],
    range_start: u32,
    state: &mut GlState,
) -> Result<CachedVao> {
    state.unbind_vao(gl);
    state.flush();
    let vao = gl
        .create_vertex_array()
        .context("failed to allocate mesh VAO")?;
    gl.bind_vertex_array(Some(&vao));
    gl.bind_buffer(GL::ELEMENT_ARRAY_BUFFER, Some(ibo));
    #[cfg(feature = "extras")]
    if compact_inst {
        bind_compact_vertex_attribs(gl, vbo, dyn_pn_vbo);
        configure_model_attribs(gl, inst_vbo, range_start);
    } else {
        bind_vertex_attribs(gl, vbo, dyn_pn_vbo);
        configure_pose_attribs(gl, inst_vbo, range_start);
    }
    #[cfg(not(feature = "extras"))]
    {
        let _ = compact_inst;
        bind_vertex_attribs(gl, vbo, dyn_pn_vbo);
        configure_pose_attribs(gl, inst_vbo, range_start);
    }
    if let Some((packed_vbo, vert_off)) = skin_bind {
        bind_skin_attribs(gl, packed_vbo, vert_off);
    }
    bind_custom_vertex_attrs(gl, custom_vbos, custom_divisors, skin_bind.is_some());
    let tag = state.alloc_tag();
    state.vao = tag;
    Ok(CachedVao {
        vao,
        tag,
        offset: range_start,
    })
}

#[allow(clippy::too_many_arguments)]
fn bind_or_create_vao_cached(
    gl: &GL,
    cache: &mut Vec<CachedVao>,
    vbo: &WebGlBuffer,
    dyn_pn_vbo: Option<&WebGlBuffer>,
    ibo: &WebGlBuffer,
    inst_vbo: &WebGlBuffer,
    compact_inst: bool,
    skin_bind: Option<(&WebGlBuffer, i32)>,
    custom_vbos: &[Option<WebGlBuffer>; MAX_CUSTOM_VERTEX_ATTRS],
    custom_divisors: &[u32; MAX_CUSTOM_VERTEX_ATTRS],
    range_start: u32,
    state: &mut GlState,
) -> Result<()> {
    if let Some(hit) = cache.iter().find(|entry| entry.offset == range_start) {
        state.bind_vao(gl, hit.tag, &hit.vao);
        return Ok(());
    }
    if cache.len() < MAX_CACHED_VAOS_PER_MESH {
        let created = build_cached_vao(
            gl,
            vbo,
            dyn_pn_vbo,
            ibo,
            inst_vbo,
            compact_inst,
            skin_bind,
            custom_vbos,
            custom_divisors,
            range_start,
            state,
        )?;
        cache.push(created);
        return Ok(());
    }
    let cached = &mut cache[0];
    state.bind_vao(gl, cached.tag, &cached.vao);
    if cached.offset != range_start {
        state.flush();
        #[cfg(feature = "extras")]
        if compact_inst {
            update_model_attrib_offsets(gl, inst_vbo, range_start);
        } else {
            update_pose_attrib_offsets(gl, inst_vbo, range_start);
        }
        #[cfg(not(feature = "extras"))]
        {
            let _ = compact_inst;
            update_pose_attrib_offsets(gl, inst_vbo, range_start);
        }
        cached.offset = range_start;
    }
    Ok(())
}

fn parse_inv_bind_matrices(floats: &[f32], expected_count: usize) -> Result<Vec<Mat4>> {
    crate::scene::check(
        floats.len() == expected_count * 16,
        "inverse_bind_matrices length mismatch",
    )?;
    crate::scene::check(
        floats.iter().all(|v| v.is_finite()),
        "non-finite inverse bind matrix",
    )?;
    let raw: &[[f32; 16]] = bytemuck::cast_slice(floats);
    let mut out = Vec::with_capacity(expected_count);
    for cols in raw {
        let m = Mat4::from_cols_array(cols);
        crate::scene::check(m.row(3) == glam::Vec4::W, "non-affine inverse bind matrix")?;
        out.push(m);
    }
    Ok(out)
}

type CompactGlSidecarBinds = (Vec<(usize, Mat4)>, Vec<u8>);

fn compact_sidecar_binds(
    full_binds: Vec<(usize, Mat4)>,
    influences: &[crate::motion::Influence],
) -> Result<CompactGlSidecarBinds> {
    if full_binds.len() <= Rig::GPU_MAX_JOINTS {
        let remap: Vec<u8> = (0..full_binds.len())
            .map(|i| u8::try_from(i).expect("validated joint count fits in u8"))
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
    let first_bind = full_binds[0];
    let mut compact = Vec::new();
    let mut remap = vec![0u8; full_binds.len()];
    for (orig_idx, bind) in full_binds.into_iter().enumerate() {
        if used[orig_idx] {
            let slot = u8::try_from(compact.len())
                .map_err(|_| anyhow!("sidecar active joints exceed GPU_MAX_JOINTS"))?;
            remap[orig_idx] = slot;
            compact.push(bind);
        }
    }
    if compact.is_empty() {
        compact.push(first_bind);
    }
    Ok((compact, remap))
}

fn bind_skin_palette_ubo(gl: &GL, palette: &mut GlSkinPalette, state: &mut GlState) -> Result<()> {
    const SKIN_UBO_SLOTS: usize = 4;
    // `GPU_MAX_JOINTS * 48 = 12288` is a multiple of 4096, satisfying WebGL2's
    // `UNIFORM_BUFFER_OFFSET_ALIGNMENT` (max 256) on every GPU without extra padding.
    const SKIN_UBO_BYTES: usize = Rig::GPU_MAX_JOINTS * 48;
    if palette.skin_ubo.is_none() {
        state.flush();
        let ubo = create_buffer_sized(
            gl,
            GL::UNIFORM_BUFFER,
            SKIN_UBO_BYTES * SKIN_UBO_SLOTS,
            GL::STREAM_DRAW,
        )?;
        palette.skin_ubo = Some((ubo, state.alloc_tag()));
        palette.skin_ubo_cursor = 0;
        palette.skin_ubo_offset = 0;
        palette.skin_dirty = true;
    }
    if palette.skin_dirty {
        palette.pack_skin_rows();
        let (ubo, tag) = palette.skin_ubo.as_ref().expect("skin UBO initialized");
        let id = state.ensure_id(*tag, ubo.as_ref());
        let slot = palette.skin_ubo_cursor;
        palette.skin_ubo_cursor = (slot + 1) & (SKIN_UBO_SLOTS - 1);
        let byte_off = usize_u32(slot * SKIN_UBO_BYTES);
        // Write into a 4-slot ring UBO slice via `bufferSubData` so ANGLE Vulkan avoids
        // both in-flight stalls and per-frame `gl.bufferData` reallocations.
        state.cmd.buffer_sub_data(
            GL::UNIFORM_BUFFER,
            id,
            byte_off,
            bytemuck::cast_slice(&palette.skin_rows),
        );
        palette.skin_ubo_offset = byte_off;
        palette.skin_dirty = false;
    }
    let (ubo, tag) = palette.skin_ubo.as_ref().expect("skin UBO initialized");
    state.bind_joint_ubo_range(
        gl,
        *tag,
        ubo,
        palette.skin_ubo_offset,
        usize_u32(SKIN_UBO_BYTES),
    );
    Ok(())
}

impl Drop for WebGl2Renderer {
    fn drop(&mut self) {
        for bmp in self.retained_bitmaps.drain(..).flatten() {
            bmp.close();
        }
        self.retained_dom_sources.clear();
        self.content.destroy(&self.gl);
        if let Some(targets) = &self.targets {
            targets.destroy(&self.gl);
        }
        for refr in [&self.refraction, &self.refraction_alt]
            .into_iter()
            .flatten()
        {
            refr.destroy(&self.gl);
        }
        #[cfg(feature = "extras")]
        if let Some(bloom) = &self.bloom {
            bloom.destroy(&self.gl);
        }
        #[cfg(feature = "extras")]
        if let Some(ps) = &self.point_shadow {
            ps.destroy(&self.gl);
        }
        if let Some(pref) = &self.ibl_prefilter {
            pref.destroy(&self.gl);
        }
        #[cfg(feature = "extras")]
        for custom in self.custom_shaders.iter().flatten() {
            custom.destroy(&self.gl);
        }
        for raw in self.raw_shaders.iter().flatten() {
            raw.destroy(&self.gl);
        }
        for rt in self.render_targets.iter().flatten() {
            rt.destroy(&self.gl);
        }
        #[cfg(feature = "extras")]
        if let Some(post) = &self.custom_post {
            post.destroy(&self.gl);
        }
        #[cfg(feature = "extras")]
        if let Some(splats) = &self.splats {
            splats.destroy(&self.gl);
        }
        #[cfg(feature = "extras")]
        if let Some(wboit) = &self.wboit {
            wboit.destroy(&self.gl);
        }
        #[cfg(feature = "extras")]
        if let Some(rtt) = &self.rtt {
            rtt.destroy(&self.gl);
        }
        #[cfg(feature = "extras")]
        for batch in self.particle_batches.iter().flatten() {
            batch.destroy(&self.gl);
        }
        for batch in self.line_batches.iter().flatten() {
            batch.destroy(&self.gl);
        }
        for batch in self.sprite_batches.iter().flatten() {
            batch.destroy(&self.gl);
        }
        for batch in self.point_batches.iter().flatten() {
            batch.destroy(&self.gl);
        }
        if let Some(quad) = &self.particle_quad {
            quad.destroy(&self.gl);
        }
        for program in self.programs.iter().flatten() {
            self.gl.delete_program(Some(&program.handle));
        }
        for (_, program, _) in &self.spec_programs {
            self.gl.delete_program(Some(&program.handle));
        }
        self.gl.delete_buffer(Some(&self.frame_ubo));
        self.gl.delete_buffer(Some(&self.lights_ubo));
        self.gl.delete_vertex_array(Some(&self.empty_vao));
        self.gl.delete_texture(Some(&self.white_tex.0));
        self.gl.delete_texture(Some(&self.black_tex.0));
        self.gl.delete_texture(Some(&self.white_3d_tex.0));
        self.gl.delete_texture(Some(&self.light_data_tex.0));
        self.gl.delete_texture(Some(&self.tile_grid_tex.0));
        self.gl.delete_texture(Some(&self.dummy_f32_tex.0));
        if let Some((fbo, (tex, _))) = &self.shadow {
            self.gl.delete_framebuffer(Some(fbo));
            self.gl.delete_texture(Some(tex));
        }
    }
}
