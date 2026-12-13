//! Bare-metal direct WebGL 2 backend (100% safe Rust).
//!
//! Renders linear RGB into an offscreen 4x MSAA `RGBA8` renderbuffer, resolves
//! via `blitFramebuffer` into a 1x `RGBA8` texture, and runs a single 1x
//! `Finish` pass directly into the default canvas framebuffer using zero-`pow`
//! IEC 61966-2-1 sRGB tone mapping and studio backdrop.

use anyhow::{Context, Result, anyhow, ensure};
use bytemuck::{Pod, Zeroable};
use glam::{Mat3, Mat4, Vec3};
use js_sys::{Array, Float32Array, Object, Reflect};
use wasm_bindgen::{JsCast, JsValue};
use web_sys::{
    HtmlCanvasElement, WebGl2RenderingContext as GL, WebGlBuffer, WebGlFramebuffer, WebGlProgram,
    WebGlRenderbuffer, WebGlShader, WebGlTexture, WebGlUniformLocation, WebGlVertexArrayObject,
};

use super::meshopt::{
    CompactSkinVertex, compact_active_joints, compact_actor_joints, optimize_skinned_vertex_cache,
    optimize_vertex_fetch, pack_skin_vertex,
};
use super::plan::{Plan, Pose, fast_affine_raw};
use super::webgl_shaders::ProgramKind;
use super::{Camera, Frame, View, check_size};
use crate::particles::ParticleInstance;
use crate::world::Actor;
use crate::{
    Armillary, Bounds, EnvironmentConfig, FogMode, Geometry, LightKind, LineVertex,
    MAX_CLIP_PLANES, MAX_SCENE_LIGHTS, Material, Rig, SamplerFilter, SamplerWrap, Scene,
    SpriteInstance, Texture, TextureSampler, Vertex,
};

const UNMASKED_RENDERER_WEBGL: u32 = 0x9246;
const UBO_FRAME: u32 = 0;
const UBO_MATERIAL: u32 = 1;
const UBO_JOINTS: u32 = 2;
const UBO_LIGHTS: u32 = 3;

const TEX_UNITS: usize = 12;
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

const MAX_PARTICLE_SLOTS: usize = 256;
const MAX_PARTICLE_INSTANCES: usize = 1_000_000;
const MAX_LINE_SLOTS: usize = 256;
const MAX_LINE_VERTICES: usize = 2_000_000;
const MAX_SPRITE_SLOTS: usize = 256;
const MAX_SPRITE_INSTANCES: usize = 1_000_000;

const FLAG_CULL: u8 = 1 << 0;
const FLAG_DEPTH_TEST: u8 = 1 << 1;
const FLAG_DEPTH_WRITE: u8 = 1 << 2;
const FLAG_BLEND: u8 = 1 << 3;
const FLAG_POLY_OFFSET: u8 = 1 << 4;

const DRAW_CULL: u8 = 1 << 0;
const DRAW_PROJECTED: u8 = 1 << 1;
const DRAW_BASE_TEX: u8 = 1 << 2;
const DRAW_FULL_MAPS: u8 = 1 << 3;
const DRAW_SHADOW_MAP: u8 = 1 << 4;
const DRAW_MAT_UBO: u8 = 1 << 5;
const DRAW_ENV_REFRACT: u8 = 1 << 6;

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

fn compact_indices(vertex_count: usize) -> bool {
    // WebGL 2 reserves 0xffff for primitive restart; keep max index < 65535.
    u16::try_from(vertex_count).is_ok()
}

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
}

impl From<&Material> for MaterialUniform {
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
                f32::from(m.blend),
                f32::from(m.double_sided),
                if m.mr_map.is_some() { 1.0 } else { 0.0 },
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
                if m.occlusion.is_some() { 1.0 } else { 0.0 },
                f32::from(m.has_physical()),
            ],
            occ_uv,
            phys3: [
                m.anisotropy,
                m.anisotropy_rotation,
                m.thickness,
                m.specular_intensity,
            ],
            phys4: [
                m.attenuation_color[0],
                m.attenuation_color[1],
                m.attenuation_color[2],
                m.attenuation_distance,
            ],
            phys5: [
                m.specular_color[0],
                m.specular_color[1],
                m.specular_color[2],
                f32::from(m.stylized_mode),
            ],
            stylized: [m.stylized_param, m.time_phase, 0.0, 0.0],
        }
    }
}

#[derive(Clone, Copy, Pod, Zeroable, PartialEq)]
#[repr(C)]
struct GpuLight {
    pos_range: [f32; 4],
    dir_kind: [f32; 4],
    color_intensity: [f32; 4],
    cone: [f32; 4],
}

#[derive(Clone, Copy, Pod, Zeroable, PartialEq)]
#[repr(C)]
struct LightsUniform {
    lights: [GpuLight; MAX_SCENE_LIGHTS],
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

impl LightsUniform {
    #[allow(clippy::too_many_lines)]
    fn from_scene(scene: &Scene, hdr_rt: bool) -> Self {
        let env = &scene.environment;
        let mut lights = [GpuLight::zeroed(); MAX_SCENE_LIGHTS];
        let count = env.lights.len().min(MAX_SCENE_LIGHTS);
        for (dst, src) in lights.iter_mut().zip(env.lights.iter().take(count)) {
            let dir = src.normalized_direction();
            *dst = GpuLight {
                pos_range: [src.position[0], src.position[1], src.position[2], src.range],
                dir_kind: [dir[0], dir[1], dir[2], f32::from(src.kind as u8)],
                color_intensity: [src.color[0], src.color[1], src.color[2], src.intensity],
                cone: [src.inner_cone.cos(), src.outer_cone.cos(), 0.0, 0.0],
            };
        }
        let legacy_lit =
            env.lights.is_empty() && env.ambient_intensity <= 0.0 && env.ibl_intensity <= 0.0;
        let light_count = f32::from(u8::try_from(count).expect("validated <= 16 lights"));
        let sun = env.normalized_sun_direction();
        let hdr_mode = match env.hdr_env_texture {
            Some(idx) if idx < scene.textures.len() => {
                if scene.texture_sampler(idx).is_hdr_rgbm {
                    2.0
                } else {
                    1.0
                }
            }
            _ => 0.0,
        };
        let (clip_planes, clip_count) = pack_clip_planes(&env.clip_planes);
        let spot_shadow_idx = env
            .spot_shadow_index
            .and_then(|idx| {
                let i = usize::from(idx);
                (i < count && env.lights[i].kind == LightKind::Spot).then_some(f32::from(idx))
            })
            .unwrap_or(-1.0);
        #[allow(clippy::cast_precision_loss)]
        let inv_shadow_size = 1.0 / (env.shadow_map_size.max(1) as f32);
        Self {
            lights,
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
            post_params: [
                env.bloom_intensity,
                env.bloom_threshold,
                env.bloom_radius,
                env.vignette,
            ],
            post_extra: [
                env.chromatic_aberration,
                f32::from(hdr_rt),
                env.shadow_softness,
                f32::from(env.fxaa),
            ],
            ssao_dof: [
                env.ssao_intensity,
                env.ssao_radius,
                env.dof_focus,
                env.dof_aperture,
            ],
            grade_dof: [
                env.dof_max_blur,
                env.saturation,
                env.contrast,
                env.temperature,
            ],
            hdr_env_params: [hdr_mode, env.hdr_env_intensity, env.hdr_env_rotation, 0.0],
            clip_planes,
            clip_shadow: [
                clip_count,
                inv_shadow_size,
                spot_shadow_idx,
                if spot_shadow_idx >= 0.0 { 1.0 } else { 0.0 },
            ],
        }
    }
}

struct GlProgram {
    handle: WebGlProgram,
    inv_vp: Option<WebGlUniformLocation>,
    texel: Option<WebGlUniformLocation>,
    cam_right: Option<WebGlUniformLocation>,
    cam_up: Option<WebGlUniformLocation>,
}

struct GlState {
    next_tag: u64,
    program: Option<ProgramKind>,
    vao: u64,
    flags: u8,
    active_unit: u32,
    tex_tags: [u64; TEX_UNITS],
    mat_ubo: u64,
    joint_ubo: u64,
}

impl GlState {
    fn new() -> Self {
        Self {
            next_tag: 1,
            program: None,
            vao: 0,
            flags: FLAG_DEPTH_WRITE,
            active_unit: 0,
            tex_tags: [0; TEX_UNITS],
            mat_ubo: 0,
            joint_ubo: 0,
        }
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
        self.mat_ubo = 0;
        self.joint_ubo = 0;
    }

    fn unbind_vao(&mut self, gl: &GL) {
        if self.vao != 0 {
            gl.bind_vertex_array(None);
            self.vao = 0;
        }
    }

    fn bind_vao(&mut self, gl: &GL, tag: u64, vao: &WebGlVertexArrayObject) {
        if self.vao != tag {
            gl.bind_vertex_array(Some(vao));
            self.vao = tag;
        }
    }

    fn set_cull(&mut self, gl: &GL, enabled: bool) {
        let cur = (self.flags & FLAG_CULL) != 0;
        if cur != enabled {
            if enabled {
                gl.enable(GL::CULL_FACE);
                self.flags |= FLAG_CULL;
            } else {
                gl.disable(GL::CULL_FACE);
                self.flags &= !FLAG_CULL;
            }
        }
    }

    fn set_depth_test(&mut self, gl: &GL, enabled: bool) {
        let cur = (self.flags & FLAG_DEPTH_TEST) != 0;
        if cur != enabled {
            if enabled {
                gl.enable(GL::DEPTH_TEST);
                self.flags |= FLAG_DEPTH_TEST;
            } else {
                gl.disable(GL::DEPTH_TEST);
                self.flags &= !FLAG_DEPTH_TEST;
            }
        }
    }

    fn set_depth_write(&mut self, gl: &GL, enabled: bool) {
        let cur = (self.flags & FLAG_DEPTH_WRITE) != 0;
        if cur != enabled {
            gl.depth_mask(enabled);
            if enabled {
                self.flags |= FLAG_DEPTH_WRITE;
            } else {
                self.flags &= !FLAG_DEPTH_WRITE;
            }
        }
    }

    fn set_blend(&mut self, gl: &GL, enabled: bool) {
        let cur = (self.flags & FLAG_BLEND) != 0;
        if cur != enabled {
            if enabled {
                gl.enable(GL::BLEND);
                self.flags |= FLAG_BLEND;
            } else {
                gl.disable(GL::BLEND);
                self.flags &= !FLAG_BLEND;
            }
        }
    }

    fn set_poly_offset(&mut self, gl: &GL, enabled: bool) {
        let cur = (self.flags & FLAG_POLY_OFFSET) != 0;
        if cur != enabled {
            if enabled {
                gl.enable(GL::POLYGON_OFFSET_FILL);
                gl.polygon_offset(2.0, 2.0);
                self.flags |= FLAG_POLY_OFFSET;
            } else {
                gl.disable(GL::POLYGON_OFFSET_FILL);
                self.flags &= !FLAG_POLY_OFFSET;
            }
        }
    }

    fn activate_unit(&mut self, gl: &GL, unit: u32) {
        if self.active_unit != unit {
            gl.active_texture(GL::TEXTURE0 + unit);
            self.active_unit = unit;
        }
    }

    fn bind_texture(&mut self, gl: &GL, unit: u32, tag: u64, texture: Option<&WebGlTexture>) {
        let slot = unit as usize;
        if self.tex_tags[slot] == tag {
            return;
        }
        self.activate_unit(gl, unit);
        gl.bind_texture(GL::TEXTURE_2D, texture);
        self.tex_tags[slot] = tag;
    }

    fn bind_material_ubo(&mut self, gl: &GL, tag: u64, buffer: &WebGlBuffer) {
        if self.mat_ubo != tag {
            gl.bind_buffer_base(GL::UNIFORM_BUFFER, UBO_MATERIAL, Some(buffer));
            self.mat_ubo = tag;
        }
    }

    fn bind_joint_ubo(&mut self, gl: &GL, tag: u64, buffer: &WebGlBuffer) {
        if self.joint_ubo != tag {
            gl.bind_buffer_base(GL::UNIFORM_BUFFER, UBO_JOINTS, Some(buffer));
            self.joint_ubo = tag;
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
        return Err(anyhow!("WebGL shader compile error: {log}"));
    }
    Ok(shader)
}

fn link_program(gl: &GL, kind: ProgramKind, state: &mut GlState) -> Result<GlProgram> {
    let (vs_src, fs_src) = kind.sources();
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
        return Err(anyhow!("WebGL program link error: {log}"));
    }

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

    gl.use_program(Some(&program));
    state.program = Some(kind);
    for (name, unit) in [
        ("u_base_map", gl_i32(UNIT_BASE)),
        ("u_normal_map", gl_i32(UNIT_NORMAL)),
        ("u_mr_map", gl_i32(UNIT_MR)),
        ("u_emissive_map", gl_i32(UNIT_EMISSIVE)),
        ("u_shadow_map", gl_i32(UNIT_SHADOW)),
        ("u_bone_tex", gl_i32(UNIT_BONES)),
        ("u_occlusion_map", gl_i32(UNIT_OCCLUSION)),
        ("u_scene", gl_i32(UNIT_SCENE)),
        ("u_bloom", gl_i32(UNIT_BLOOM)),
        ("u_depth", gl_i32(UNIT_DEPTH)),
        ("u_env_map", gl_i32(UNIT_ENV)),
        ("u_refraction_map", gl_i32(UNIT_REFRACTION)),
    ] {
        if let Some(loc) = gl.get_uniform_location(&program, name) {
            gl.uniform1i(Some(&loc), unit);
        }
    }

    let inv_vp = gl.get_uniform_location(&program, "u_inv_vp");
    let texel = gl.get_uniform_location(&program, "u_texel");
    let cam_right = gl.get_uniform_location(&program, "u_cam_right");
    let cam_up = gl.get_uniform_location(&program, "u_cam_up");
    Ok(GlProgram {
        handle: program,
        inv_vp,
        texel,
        cam_right,
        cam_up,
    })
}

fn use_program(
    gl: &GL,
    programs: &mut [Option<GlProgram>; ProgramKind::COUNT],
    state: &mut GlState,
    kind: ProgramKind,
) -> Result<()> {
    if state.program == Some(kind) {
        return Ok(());
    }
    let slot = &mut programs[kind as usize];
    if let Some(prog) = slot.as_ref() {
        gl.use_program(Some(&prog.handle));
        state.program = Some(kind);
    } else {
        let prog = link_program(gl, kind, state)?;
        *slot = Some(prog);
    }
    Ok(())
}

fn create_buffer_data(gl: &GL, target: u32, data: &[u8], usage: u32) -> Result<WebGlBuffer> {
    let buffer = gl
        .create_buffer()
        .context("failed to allocate WebGL buffer")?;
    gl.bind_buffer(target, Some(&buffer));
    gl.buffer_data_with_u8_array(target, data, usage);
    Ok(buffer)
}

fn create_buffer_sized(gl: &GL, target: u32, byte_len: usize, usage: u32) -> Result<WebGlBuffer> {
    let buffer = gl
        .create_buffer()
        .context("failed to allocate WebGL buffer")?;
    gl.bind_buffer(target, Some(&buffer));
    gl.buffer_data_with_i32(target, usize_i32(byte_len.max(16)), usage);
    Ok(buffer)
}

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

fn configure_pose_attribs(gl: &GL, poses_vbo: &WebGlBuffer, pose_start: u32) {
    let stride = usize_i32(size_of::<Pose>());
    let base = usize_i32(pose_start as usize * size_of::<Pose>());
    gl.bind_buffer(GL::ARRAY_BUFFER, Some(poses_vbo));
    for col in 0..7u32 {
        let loc = 4 + col;
        let offset = base + gl_i32(col * 16);
        gl.enable_vertex_attrib_array(loc);
        gl.vertex_attrib_pointer_with_i32(loc, 4, GL::FLOAT, false, stride, offset);
        gl.vertex_attrib_divisor(loc, 1);
    }
}

fn configure_model_attribs(gl: &GL, models_vbo: &WebGlBuffer, model_start: u32) {
    let stride = usize_i32(size_of::<Mat4>());
    let base = usize_i32(model_start as usize * size_of::<Mat4>());
    gl.bind_buffer(GL::ARRAY_BUFFER, Some(models_vbo));
    for col in 0..4u32 {
        let loc = 4 + col;
        let offset = base + gl_i32(col * 16);
        gl.enable_vertex_attrib_array(loc);
        gl.vertex_attrib_pointer_with_i32(loc, 4, GL::FLOAT, false, stride, offset);
        gl.vertex_attrib_divisor(loc, 1);
    }
}

fn bind_vertex_attribs(gl: &GL, vbo: &WebGlBuffer) {
    let stride = usize_i32(size_of::<Vertex>());
    gl.bind_buffer(GL::ARRAY_BUFFER, Some(vbo));
    gl.enable_vertex_attrib_array(0);
    gl.vertex_attrib_pointer_with_i32(0, 3, GL::FLOAT, false, stride, 0);
    gl.enable_vertex_attrib_array(1);
    gl.vertex_attrib_pointer_with_i32(1, 3, GL::FLOAT, false, stride, 12);
    gl.enable_vertex_attrib_array(2);
    gl.vertex_attrib_pointer_with_i32(2, 2, GL::FLOAT, false, stride, 24);
    gl.enable_vertex_attrib_array(3);
    gl.vertex_attrib_pointer_with_i32(3, 4, GL::FLOAT, false, stride, 32);
}

fn bind_compact_vertex_attribs(gl: &GL, vbo: &WebGlBuffer) {
    let stride = usize_i32(size_of::<Vertex>());
    gl.bind_buffer(GL::ARRAY_BUFFER, Some(vbo));
    gl.enable_vertex_attrib_array(0);
    gl.vertex_attrib_pointer_with_i32(0, 3, GL::FLOAT, false, stride, 0);
    gl.enable_vertex_attrib_array(2);
    gl.vertex_attrib_pointer_with_i32(2, 2, GL::FLOAT, false, stride, 24);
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

struct GlMesh {
    vbo: Option<WebGlBuffer>,
    solid_ibo: Option<WebGlBuffer>,
    wire_ibo: Option<WebGlBuffer>,
    solid_pose_vao: Option<CachedVao>,
    solid_model_vao: Option<CachedVao>,
    wire_vao: Option<CachedVao>,
    index_type: u32,
    count: i32,
    white: bool,
    has_normals: bool,
    reordered: bool,
}

impl GlMesh {
    fn new(
        gl: &GL,
        geometry: &Geometry,
        defer_gpu_buffers: bool,
        state: &mut GlState,
    ) -> Result<Self> {
        let (vbo, solid_ibo, index_type) = if defer_gpu_buffers {
            let idx_type = if compact_indices(geometry.vertices.len()) {
                GL::UNSIGNED_SHORT
            } else {
                GL::UNSIGNED_INT
            };
            (None, None, idx_type)
        } else {
            state.unbind_vao(gl);
            let vertex_buf = create_buffer_data(
                gl,
                GL::ARRAY_BUFFER,
                bytemuck::cast_slice(&geometry.vertices),
                GL::STATIC_DRAW,
            )?;
            let index_buf = gl
                .create_buffer()
                .context("failed to allocate solid index buffer")?;
            let idx_type =
                upload_index_data(gl, &index_buf, &geometry.indices, geometry.vertices.len());
            (Some(vertex_buf), Some(index_buf), idx_type)
        };
        Ok(Self {
            vbo,
            solid_ibo,
            wire_ibo: None,
            solid_pose_vao: None,
            solid_model_vao: None,
            wire_vao: None,
            index_type,
            count: usize_i32(geometry.indices.len()),
            white: all_white(&geometry.vertices),
            has_normals: all_have_normals(&geometry.vertices),
            reordered: false,
        })
    }

    fn drop_vaos(&mut self, gl: &GL) {
        if let Some(cached) = self.solid_pose_vao.take() {
            cached.destroy(gl);
        }
        if let Some(cached) = self.solid_model_vao.take() {
            cached.destroy(gl);
        }
        if let Some(cached) = self.wire_vao.take() {
            cached.destroy(gl);
        }
    }

    fn destroy(&self, gl: &GL) {
        if let Some(cached) = &self.solid_pose_vao {
            cached.destroy(gl);
        }
        if let Some(cached) = &self.solid_model_vao {
            cached.destroy(gl);
        }
        if let Some(cached) = &self.wire_vao {
            cached.destroy(gl);
        }
        if let Some(vbo) = &self.vbo {
            gl.delete_buffer(Some(vbo));
        }
        if let Some(ibo) = &self.solid_ibo {
            gl.delete_buffer(Some(ibo));
        }
        if let Some(wire) = &self.wire_ibo {
            gl.delete_buffer(Some(wire));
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

fn apply_texture_sampler(gl: &GL, sampler: TextureSampler) {
    gl.tex_parameteri(GL::TEXTURE_2D, GL::TEXTURE_WRAP_S, gl_wrap(sampler.wrap_u));
    gl.tex_parameteri(GL::TEXTURE_2D, GL::TEXTURE_WRAP_T, gl_wrap(sampler.wrap_v));
    let (min_f, mag_f) = match sampler.filter {
        SamplerFilter::Linear => (GL::LINEAR, GL::LINEAR),
        SamplerFilter::Nearest => (GL::NEAREST, GL::NEAREST),
    };
    gl.tex_parameteri(GL::TEXTURE_2D, GL::TEXTURE_MIN_FILTER, gl_i32(min_f));
    gl.tex_parameteri(GL::TEXTURE_2D, GL::TEXTURE_MAG_FILTER, gl_i32(mag_f));
}

fn upload_texture_2d(
    gl: &GL,
    tex: &Texture,
    srgb: bool,
    sampler: TextureSampler,
    state: &mut GlState,
) -> Result<WebGlTexture> {
    let handle = gl
        .create_texture()
        .context("failed to allocate WebGL texture")?;
    let unit = state.active_unit as usize;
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
        return Err(anyhow!("texImage2D failed: {err:?}"));
    }
    apply_texture_sampler(gl, sampler);
    gl.bind_texture(GL::TEXTURE_2D, None);
    state.tex_tags[unit] = 0;
    Ok(handle)
}

fn upload_texture_2d_bitmap(
    gl: &GL,
    bitmap: &web_sys::ImageBitmap,
    srgb: bool,
    sampler: TextureSampler,
    state: &mut GlState,
) -> Result<WebGlTexture> {
    let handle = gl
        .create_texture()
        .context("failed to allocate WebGL texture")?;
    let unit = state.active_unit as usize;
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
        return Err(anyhow!("texImage2D(ImageBitmap) failed: {err:?}"));
    }
    apply_texture_sampler(gl, sampler);
    gl.bind_texture(GL::TEXTURE_2D, None);
    state.tex_tags[unit] = 0;
    Ok(handle)
}

#[derive(Default)]
struct TextureSlot {
    srgb: Option<(WebGlTexture, u64)>,
    linear: Option<(WebGlTexture, u64)>,
    width: u32,
    height: u32,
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
}

impl GlSurfaces {
    fn new(
        gl: &GL,
        scene: &Scene,
        bitmaps: &[Option<web_sys::ImageBitmap>],
        state: &mut GlState,
    ) -> Result<Self> {
        let mut textures = Vec::with_capacity(scene.textures.len());
        textures.resize_with(scene.textures.len(), TextureSlot::default);
        let mut surfaces = Self {
            textures,
            materials: Vec::with_capacity(scene.materials.len()),
        };
        for material in &scene.materials {
            let mat = surfaces.build_material(gl, scene, material, bitmaps, state)?;
            surfaces.materials.push(mat);
        }
        surfaces.ensure_env_texture(gl, scene, state)?;
        Ok(surfaces)
    }

    #[allow(clippy::too_many_arguments)]
    fn ensure_texture(
        &mut self,
        gl: &GL,
        scene_textures: &[Texture],
        samplers: &[TextureSampler],
        bitmaps: &[Option<web_sys::ImageBitmap>],
        index: usize,
        srgb: bool,
        state: &mut GlState,
    ) -> Result<()> {
        let sampler = samplers.get(index).copied().unwrap_or_default();
        let slot = &mut self.textures[index];
        let target = if srgb {
            &mut slot.srgb
        } else {
            &mut slot.linear
        };
        if target.is_none() {
            let (tex, w, h) = if let Some(Some(bmp)) = bitmaps.get(index) {
                let handle = upload_texture_2d_bitmap(gl, bmp, srgb, sampler, state)?;
                (handle, bmp.width(), bmp.height())
            } else {
                let src = &scene_textures[index];
                let handle = upload_texture_2d(gl, src, srgb, sampler, state)?;
                (handle, src.width, src.height)
            };
            *target = Some((tex, state.alloc_tag()));
            slot.width = w;
            slot.height = h;
        }
        Ok(())
    }

    fn ensure_env_texture(&mut self, gl: &GL, scene: &Scene, state: &mut GlState) -> Result<()> {
        if let Some(idx) = scene.environment.hdr_env_texture
            && idx < scene.textures.len()
        {
            let srgb = !scene.texture_sampler(idx).is_hdr_rgbm;
            self.ensure_texture(
                gl,
                &scene.textures,
                &scene.texture_samplers,
                &[],
                idx,
                srgb,
                state,
            )?;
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
            let srgb = !scene.texture_sampler(idx).is_hdr_rgbm;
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

    fn update_texture_gpu(
        &mut self,
        gl: &GL,
        index: usize,
        tex: &Texture,
        sampler: TextureSampler,
        state: &mut GlState,
    ) -> Result<()> {
        let Some(slot) = self.textures.get_mut(index) else {
            return Ok(());
        };
        let same_size = slot.width == tex.width && slot.height == tex.height;
        let unit = state.active_unit as usize;
        for (entry, srgb) in [(&slot.srgb, true), (&slot.linear, false)] {
            let Some((handle, _tag)) = entry else {
                continue;
            };
            state.tex_tags[unit] = u64::MAX;
            gl.bind_texture(GL::TEXTURE_2D, Some(handle));
            let res = if same_size {
                gl.tex_sub_image_2d_with_i32_and_i32_and_u32_and_type_and_opt_u8_array(
                    GL::TEXTURE_2D,
                    0,
                    0,
                    0,
                    gl_i32(tex.width),
                    gl_i32(tex.height),
                    GL::RGBA,
                    GL::UNSIGNED_BYTE,
                    Some(&tex.rgba),
                )
            } else {
                let internal = if srgb { GL::SRGB8_ALPHA8 } else { GL::RGBA8 };
                let upload = gl
                    .tex_image_2d_with_i32_and_i32_and_i32_and_format_and_type_and_opt_u8_array(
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
                if upload.is_ok() {
                    apply_texture_sampler(gl, sampler);
                }
                upload
            };
            gl.bind_texture(GL::TEXTURE_2D, None);
            state.tex_tags[unit] = 0;
            if let Err(err) = res {
                return Err(anyhow!("texture update failed: {err:?}"));
            }
        }
        slot.width = tex.width;
        slot.height = tex.height;
        Ok(())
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
        let maps = self.prepare_maps(
            gl,
            &scene.textures,
            &scene.texture_samplers,
            bitmaps,
            material,
            state,
        )?;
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
        scene_textures: &[Texture],
        samplers: &[TextureSampler],
        bitmaps: &[Option<web_sys::ImageBitmap>],
        material: &Material,
        state: &mut GlState,
    ) -> Result<[Option<usize>; 5]> {
        let base_maps = material.maps();
        let refs = [
            base_maps[0],
            base_maps[1],
            base_maps[2],
            base_maps[3],
            material.occlusion,
        ];
        let srgb_flags = [true, false, false, true, false];
        let mut out = [None; 5];
        for (slot, (tex_ref, srgb)) in refs.into_iter().zip(srgb_flags).enumerate() {
            if let Some(tr) = tex_ref {
                self.ensure_texture(
                    gl,
                    scene_textures,
                    samplers,
                    bitmaps,
                    tr.texture,
                    srgb,
                    state,
                )?;
                out[slot] = Some(tr.texture);
            }
        }
        Ok(out)
    }

    fn update_material(
        &mut self,
        gl: &GL,
        scene_textures: &[Texture],
        samplers: &[TextureSampler],
        index: usize,
        material: &Material,
        state: &mut GlState,
    ) -> Result<()> {
        let maps = self.prepare_maps(gl, scene_textures, samplers, &[], material, state)?;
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

fn create_bone_texture(gl: &GL, rows: usize, state: &mut GlState) -> Result<WebGlTexture> {
    let tex = gl
        .create_texture()
        .context("failed to allocate RGBA32F bone texture")?;
    let unit = state.active_unit as usize;
    state.tex_tags[unit] = u64::MAX;
    gl.bind_texture(GL::TEXTURE_2D, Some(&tex));
    gl.tex_storage_2d(GL::TEXTURE_2D, 1, GL::RGBA32F, 4, usize_i32(rows.max(1)));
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
    Ok(tex)
}

struct GlSkinPalette {
    entries: Vec<(usize, usize)>,
    bone_tex: WebGlTexture,
    bone_tex_tag: u64,
    bone_f32: Float32Array,
    skin_ubo: Option<(WebGlBuffer, u64)>,
    skin_matrices: Vec<Mat4>,
    skin_dirty: bool,
    last_vp_root: Option<Mat4>,
}

impl GlSkinPalette {
    fn new(gl: &GL, entries: Vec<(usize, usize)>, state: &mut GlState) -> Result<Self> {
        let len = entries.len();
        let bone_tex = create_bone_texture(gl, len, state)?;
        let bone_f32 = Float32Array::new_with_length(usize_u32(len.max(1) * 16));
        Ok(Self {
            entries,
            bone_tex,
            bone_tex_tag: state.alloc_tag(),
            bone_f32,
            skin_ubo: None,
            skin_matrices: vec![Mat4::IDENTITY; len],
            skin_dirty: true,
            last_vp_root: None,
        })
    }

    fn destroy(&self, gl: &GL) {
        gl.delete_texture(Some(&self.bone_tex));
        if let Some((ubo, _)) = &self.skin_ubo {
            gl.delete_buffer(Some(ubo));
        }
    }
}

struct GlActorSkin {
    packed_vbo: WebGlBuffer,
    packed_ibo: WebGlBuffer,
    packed_vao: WebGlVertexArrayObject,
    packed_vao_tag: u64,
    index_type: u32,
    palettes: Vec<GlSkinPalette>,
}

impl GlActorSkin {
    fn destroy(&self, gl: &GL) {
        gl.delete_vertex_array(Some(&self.packed_vao));
        gl.delete_buffer(Some(&self.packed_vbo));
        gl.delete_buffer(Some(&self.packed_ibo));
        for palette in &self.palettes {
            palette.destroy(gl);
        }
    }
}

struct GlSkinStream {
    actor: usize,
    palette: usize,
    local_geom: usize,
    start_byte_offset: i32,
    vert_byte_offset: i32,
    max_bones: u8,
    extents: Vec<(u8, Bounds)>,
    opt_indices: Vec<u32>,
    new_to_old: Vec<u32>,
}

#[derive(Default)]
struct GlSkins {
    actors: Vec<Option<GlActorSkin>>,
    streams: Vec<Option<GlSkinStream>>,
    projected_geoms: Vec<bool>,
    bytes: usize,
    independent: bool,
}

impl GlSkins {
    #[allow(clippy::too_many_lines)]
    fn new(
        gl: &GL,
        actors: &[Actor],
        meshes: &mut [GlMesh],
        scene: &Scene,
        plan: &mut Plan,
        state: &mut GlState,
    ) -> Result<Self> {
        let mut this = Self::default();
        this.streams.resize_with(meshes.len(), || None);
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

            let total_verts: usize = rig.gpu_bindings().map(|(_, _, rest, _)| rest.len()).sum();
            let mut packed_verts = Vec::with_capacity(total_verts);
            let mut packed_indices = Vec::new();
            let index_bytes: i32 = if compact_indices(total_verts) { 2 } else { 4 };

            for (local_geom, skin, rest, influences) in rig.gpu_bindings() {
                let geom_index = actor.geometry.start + local_geom;
                let remap = &remaps[skin];
                let palette_idx = skin_to_palette[skin].expect("skin mapped to palette");

                let orig_indices = &scene.geometries[geom_index].indices;
                let mut opt_indices =
                    optimize_skinned_vertex_cache(orig_indices, influences, rest.len());
                let new_to_old = optimize_vertex_fetch(&mut opt_indices, rest.len());

                let vert_base =
                    u32::try_from(packed_verts.len()).expect("validated skin vertex budget");
                let vert_byte_offset =
                    usize_i32(packed_verts.len() * size_of::<CompactSkinVertex>());
                let start_byte_offset = usize_i32(packed_indices.len()) * index_bytes;

                let mut max_bones = 1u8;
                for &old_idx in &new_to_old {
                    let (packed, active) =
                        pack_skin_vertex(&rest[old_idx], &influences[old_idx], remap);
                    max_bones = max_bones.max(active);
                    packed_verts.push(packed);
                }

                let mesh = &mut meshes[geom_index];
                mesh.white = all_white(rest);
                mesh.has_normals = all_have_normals(rest);
                mesh.reordered = true;

                packed_indices.extend(opt_indices.iter().map(|&i| i + vert_base));

                let extents = joint_bounds_compact(
                    rest,
                    influences,
                    remap,
                    palettes[palette_idx].entries.len(),
                );
                let new_to_old_u32: Vec<u32> = new_to_old
                    .into_iter()
                    .map(|idx| u32::try_from(idx).expect("vertex index fits in u32"))
                    .collect();
                if let Some(slot) = this.streams.get_mut(geom_index) {
                    *slot = Some(GlSkinStream {
                        actor: actor_id,
                        palette: palette_idx,
                        local_geom,
                        start_byte_offset,
                        vert_byte_offset,
                        max_bones,
                        extents,
                        opt_indices,
                        new_to_old: new_to_old_u32,
                    });
                }
                this.projected_geoms[geom_index] = mesh.white;
            }

            let vertex_buffer = create_buffer_data(
                gl,
                GL::ARRAY_BUFFER,
                bytemuck::cast_slice(&packed_verts),
                GL::STATIC_DRAW,
            )?;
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

            for palette in &mut palettes {
                actor.write_skin_palette(&palette.entries, &mut palette.skin_matrices);
                palette.skin_dirty = true;
                palette.last_vp_root = None;
            }
            for geom_index in actor.geometry.clone() {
                if let Some(stream) = this.streams.get(geom_index).and_then(Option::as_ref) {
                    let mats = &palettes[stream.palette].skin_matrices;
                    plan.update_bound(geom_index, animated_bounds(&stream.extents, mats));
                }
            }

            this.actors.push(Some(GlActorSkin {
                packed_vbo: vertex_buffer,
                packed_ibo: index_buffer,
                packed_vao: vertex_array,
                packed_vao_tag: state.alloc_tag(),
                index_type: packed_index_type,
                palettes,
            }));
        }

        Ok(this)
    }

    fn active(&self, actor_id: usize) -> bool {
        self.actors.get(actor_id).is_some_and(Option::is_some)
    }

    fn refresh_bounds_for_actor(&self, actor: &Actor, actor_id: usize, plan: &mut Plan) {
        let Some(Some(actor_skin)) = self.actors.get(actor_id) else {
            return;
        };
        for geom_index in actor.geometry.clone() {
            if let Some(stream) = self.streams.get(geom_index).and_then(Option::as_ref) {
                let mats = &actor_skin.palettes[stream.palette].skin_matrices;
                plan.update_bound(geom_index, animated_bounds(&stream.extents, mats));
            }
        }
    }

    fn destroy(&self, gl: &GL) {
        for actor in self.actors.iter().flatten() {
            actor.destroy(gl);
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
        let unit = state.active_unit as usize;
        state.tex_tags[unit] = u64::MAX;
        gl.bind_texture(GL::TEXTURE_2D, Some(&tex));
        gl.tex_storage_2d(GL::TEXTURE_2D, 1, GL::DEPTH_COMPONENT24, width, height);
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
            return Err(anyhow!("resolve depth framebuffer incomplete: {status:#x}"));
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
            return Err(anyhow!("MSAA framebuffer incomplete: {msaa_status:#x}"));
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
        let unit = state.active_unit as usize;
        state.tex_tags[unit] = u64::MAX;
        gl.bind_texture(GL::TEXTURE_2D, Some(&resolve_tex));
        gl.tex_storage_2d(GL::TEXTURE_2D, 1, internal_format, width, height);
        let filter = if linear_resolve {
            GL::LINEAR
        } else {
            GL::NEAREST
        };
        gl.tex_parameteri(GL::TEXTURE_2D, GL::TEXTURE_MIN_FILTER, gl_i32(filter));
        gl.tex_parameteri(GL::TEXTURE_2D, GL::TEXTURE_MAG_FILTER, gl_i32(filter));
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
            return Err(anyhow!(
                "resolve framebuffer incomplete: {resolve_status:#x}"
            ));
        }

        Ok(Self {
            msaa_fbo,
            msaa_color,
            msaa_depth,
            resolve_fbo,
            resolve_tex: (resolve_tex, state.alloc_tag()),
            resolve_depth: None,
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

    fn destroy(&self, gl: &GL) {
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
        let unit = state.active_unit as usize;
        state.tex_tags[unit] = u64::MAX;
        gl.bind_texture(GL::TEXTURE_2D, Some(&tex));
        gl.tex_storage_2d(GL::TEXTURE_2D, levels, internal, width, height);
        gl.tex_parameteri(
            GL::TEXTURE_2D,
            GL::TEXTURE_MIN_FILTER,
            gl_i32(GL::LINEAR_MIPMAP_LINEAR),
        );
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
            return Err(anyhow!("refraction framebuffer incomplete: {status:#x}"));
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
}

impl GlLineBatch {
    fn new(gl: &GL, capacity: usize, state: &mut GlState) -> Result<Self> {
        state.unbind_vao(gl);
        let cap = capacity.max(2);
        let byte_len = cap * size_of::<LineVertex>();
        let vbo = create_buffer_sized(gl, GL::ARRAY_BUFFER, byte_len, GL::STREAM_DRAW)?;
        let vao = match gl
            .create_vertex_array()
            .context("failed to allocate line VAO")
        {
            Ok(vao) => vao,
            Err(err) => {
                gl.delete_buffer(Some(&vbo));
                return Err(err);
            }
        };
        let stride = usize_i32(size_of::<LineVertex>());
        gl.bind_vertex_array(Some(&vao));
        gl.bind_buffer(GL::ARRAY_BUFFER, Some(&vbo));
        gl.enable_vertex_attrib_array(0);
        gl.vertex_attrib_pointer_with_i32(0, 3, GL::FLOAT, false, stride, 0);
        gl.enable_vertex_attrib_array(1);
        gl.vertex_attrib_pointer_with_i32(1, 4, GL::FLOAT, false, stride, 12);
        gl.bind_vertex_array(None);
        Ok(Self {
            vbo,
            vao,
            vao_tag: state.alloc_tag(),
            capacity: cap,
            count: 0,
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
}

impl GlSpriteBatch {
    fn new(gl: &GL, quad: &GlParticleQuad, capacity: usize, state: &mut GlState) -> Result<Self> {
        state.unbind_vao(gl);
        let cap = capacity.max(1);
        let byte_len = cap * size_of::<SpriteInstance>();
        let vbo = create_buffer_sized(gl, GL::ARRAY_BUFFER, byte_len, GL::STREAM_DRAW)?;
        let vao = match gl
            .create_vertex_array()
            .context("failed to allocate sprite VAO")
        {
            Ok(vao) => vao,
            Err(err) => {
                gl.delete_buffer(Some(&vbo));
                return Err(err);
            }
        };
        let stride = usize_i32(size_of::<SpriteInstance>());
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
        gl.enable_vertex_attrib_array(3);
        gl.vertex_attrib_pointer_with_i32(3, 4, GL::FLOAT, false, stride, 32);
        gl.vertex_attrib_divisor(3, 1);
        gl.bind_vertex_array(None);
        Ok(Self {
            vbo,
            vao,
            vao_tag: state.alloc_tag(),
            capacity: cap,
            count: 0,
            texture: None,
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

struct GlParticleBatch {
    vbo: WebGlBuffer,
    vao: WebGlVertexArrayObject,
    vao_tag: u64,
    capacity: usize,
    count: i32,
    additive: bool,
}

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

struct BloomLevel {
    fbo: WebGlFramebuffer,
    tex: (WebGlTexture, u64),
    width: i32,
    height: i32,
}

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
        let unit = state.active_unit as usize;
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
            return Err(anyhow!("bloom framebuffer incomplete: {status:#x}"));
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

struct GlBloomTargets {
    size: [u32; 2],
    hdr: bool,
    levels: [BloomLevel; 3],
}

impl GlBloomTargets {
    fn new(gl: &GL, size: [u32; 2], hdr: bool, state: &mut GlState) -> Result<Self> {
        let internal = if hdr { GL::RGBA16F } else { GL::RGBA8 };
        let dims = [
            (gl_i32((size[0] / 2).max(1)), gl_i32((size[1] / 2).max(1))),
            (gl_i32((size[0] / 4).max(1)), gl_i32((size[1] / 4).max(1))),
            (gl_i32((size[0] / 8).max(1)), gl_i32((size[1] / 8).max(1))),
        ];
        let l0 = BloomLevel::new(gl, dims[0].0, dims[0].1, internal, state)?;
        let l1 = match BloomLevel::new(gl, dims[1].0, dims[1].1, internal, state) {
            Ok(level) => level,
            Err(err) => {
                l0.destroy(gl);
                return Err(err);
            }
        };
        let l2 = match BloomLevel::new(gl, dims[2].0, dims[2].1, internal, state) {
            Ok(level) => level,
            Err(err) => {
                l0.destroy(gl);
                l1.destroy(gl);
                return Err(err);
            }
        };
        Ok(Self {
            size,
            hdr,
            levels: [l0, l1, l2],
        })
    }

    fn destroy(&self, gl: &GL) {
        for level in &self.levels {
            level.destroy(gl);
        }
    }
}

#[allow(clippy::cast_precision_loss)]
fn inv_dim(n: i32) -> f32 {
    1.0 / n.max(1) as f32
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum InstanceStream {
    Poses,
    WorldModels,
    MvpModels,
}

struct Resident {
    previous: Option<Frame>,
    actors: Vec<Actor>,
    skins: GlSkins,
    scene: Scene,
    meshes: Vec<GlMesh>,
    surfaces: GlSurfaces,
    poses_vbo: Option<WebGlBuffer>,
    models_vbo: Option<WebGlBuffer>,
    instance_stream: InstanceStream,
    models_vbo_synced_world: bool,
    plan: Plan,
    extent: Bounds,
    animation: Option<Armillary>,
}

impl Resident {
    fn new(gl: &GL, scene: Scene, deferred_geoms: &[bool], state: &mut GlState) -> Result<Self> {
        scene.validate()?;
        Self::new_validated(gl, scene, deferred_geoms, &[], state)
    }

    fn new_validated(
        gl: &GL,
        scene: Scene,
        deferred_geoms: &[bool],
        bitmaps: &[Option<web_sys::ImageBitmap>],
        state: &mut GlState,
    ) -> Result<Self> {
        ensure!(!scene.instances.is_empty(), "scene has no mesh instances");
        let bounds: Vec<Bounds> = scene.geometries.iter().map(Geometry::bounds).collect();
        let extent = scene.extent(&bounds);
        ensure!(
            extent.center.is_finite() && extent.half.length().is_finite(),
            "invalid scene bounds"
        );
        let plan = Plan::new(&scene, bounds);
        let mut meshes = Vec::with_capacity(scene.geometries.len());
        for (idx, geometry) in scene.geometries.iter().enumerate() {
            let defer = deferred_geoms.get(idx).copied().unwrap_or(false);
            match GlMesh::new(gl, geometry, defer, state) {
                Ok(mesh) => meshes.push(mesh),
                Err(err) => {
                    for built in &meshes {
                        built.destroy(gl);
                    }
                    return Err(err);
                }
            }
        }
        let surfaces = match GlSurfaces::new(gl, &scene, bitmaps, state) {
            Ok(surfaces) => surfaces,
            Err(err) => {
                for built in &meshes {
                    built.destroy(gl);
                }
                return Err(err);
            }
        };
        Ok(Self {
            previous: None,
            actors: Vec::new(),
            skins: GlSkins::default(),
            scene,
            meshes,
            surfaces,
            poses_vbo: None,
            models_vbo: None,
            instance_stream: InstanceStream::Poses,
            models_vbo_synced_world: false,
            plan,
            extent,
            animation: None,
        })
    }

    fn destroy(&self, gl: &GL) {
        self.skins.destroy(gl);
        self.surfaces.destroy(gl);
        for mesh in &self.meshes {
            mesh.destroy(gl);
        }
        if let Some(vbo) = &self.poses_vbo {
            gl.delete_buffer(Some(vbo));
        }
        if let Some(vbo) = &self.models_vbo {
            gl.delete_buffer(Some(vbo));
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

fn choose_projected_unlit(
    material: &Material,
    gl_mat: &GlMaterial,
    front: bool,
    one_bone: bool,
) -> DrawChoice {
    let opaque = !material.blend && material.alpha_cutoff == 0.0;
    let solid = opaque && material.base_map.is_none();
    let mut flags = DRAW_PROJECTED;
    if !material.double_sided && front {
        flags |= DRAW_CULL;
    }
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
    let shared_root = skinned && !independent;
    let can_cull_or_two_sided = material.double_sided || front;

    if plain && shared_root && can_cull_or_two_sided {
        let one_bone = stream.is_some_and(|s| s.max_bones == 1);
        return choose_projected_unlit(material, gl_mat, front, one_bone);
    }

    if plain && can_cull_or_two_sided {
        let opaque = !material.blend && material.alpha_cutoff == 0.0;
        let solid = opaque && material.base_map.is_none() && !skinned;
        let mut flags = 0u8;
        if !material.double_sided && front {
            flags |= DRAW_CULL;
        }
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
        let simple_lit = env_lit_legacy
            && !material.has_physical()
            && camera.light != 3
            && !material.blend
            && material.alpha_cutoff == 0.0
            && material.normal_map.is_none()
            && material.mr_map.is_none()
            && material.emissive.iter().all(|&x| x == 0.0)
            && mesh.white
            && mesh.has_normals
            && (material.double_sided || front);
        if simple_lit {
            let has_tex = material.base_map.is_some();
            let program = match (skinned, has_tex) {
                (false, false) => ProgramKind::LitSimple,
                (false, true) => ProgramKind::LitSimpleTex,
                (true, false) => ProgramKind::SkinLitSimple,
                (true, true) => ProgramKind::SkinLitSimpleTex,
            };
            let mut flags = DRAW_MAT_UBO | DRAW_SHADOW_MAP;
            if !material.double_sided && front {
                flags |= DRAW_CULL;
            }
            if has_tex {
                flags |= DRAW_BASE_TEX;
            }
            return DrawChoice::new(program, flags);
        }
        return DrawChoice::new(
            if skinned {
                ProgramKind::SkinLit
            } else {
                ProgramKind::Lit
            },
            DRAW_MAT_UBO | DRAW_BASE_TEX | DRAW_FULL_MAPS | DRAW_SHADOW_MAP | DRAW_ENV_REFRACT,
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
    let unit = state.active_unit as usize;
    state.tex_tags[unit] = u64::MAX;
    gl.bind_texture(GL::TEXTURE_2D, Some(&shadow_tex));
    gl.tex_storage_2d(GL::TEXTURE_2D, 1, GL::DEPTH_COMPONENT24, dim, dim);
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
        return Err(anyhow!("shadow framebuffer incomplete: {status:#x}"));
    }
    gl.viewport(0, 0, dim, dim);
    gl.clear_depth(1.0);
    gl.clear(GL::DEPTH_BUFFER_BIT);
    gl.bind_framebuffer(GL::FRAMEBUFFER, None);
    Ok((shadow_fbo, shadow_tex, state.alloc_tag()))
}

fn create_context(canvas: &HtmlCanvasElement) -> Result<GL> {
    let options = Object::new();
    for (key, value) in [
        ("antialias", JsValue::FALSE),
        ("alpha", JsValue::FALSE),
        ("depth", JsValue::FALSE),
        ("stencil", JsValue::FALSE),
        ("preserveDrawingBuffer", JsValue::FALSE),
        ("powerPreference", JsValue::from_str("high-performance")),
    ] {
        Reflect::set(&options, &JsValue::from_str(key), &value)
            .map_err(|err| anyhow!("failed to configure WebGL 2 context option {key}: {err:?}"))?;
    }
    let raw = canvas
        .get_context_with_context_options("webgl2", &options)
        .map_err(|err| anyhow!("getContext('webgl2') failed: {err:?}"))?
        .context("WebGL 2 is not available on this canvas")?;
    raw.dyn_into::<GL>()
        .map_err(|_| anyhow!("canvas returned a non-WebGL2 context"))
}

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

fn upload_instance_stream(gl: &GL, c: &mut Resident, direct_raw: bool) -> Result<()> {
    if direct_raw {
        if c.models_vbo.is_none() {
            let bytes = c.scene.instances.len().max(1) * size_of::<Mat4>();
            c.models_vbo = Some(create_buffer_sized(
                gl,
                GL::ARRAY_BUFFER,
                bytes,
                GL::DYNAMIC_DRAW,
            )?);
        }
        if !c.models_vbo_synced_world
            && let Some(vbo) = &c.models_vbo
        {
            gl.bind_buffer(GL::ARRAY_BUFFER, Some(vbo));
            gl.buffer_sub_data_with_i32_and_u8_array(
                GL::ARRAY_BUFFER,
                0,
                bytemuck::cast_slice(&c.plan.single_models),
            );
            c.models_vbo_synced_world = true;
        }
        c.instance_stream = InstanceStream::WorldModels;
    } else if c.plan.use_compact_models() {
        if c.models_vbo.is_none() {
            let bytes = c.scene.instances.len().max(1) * size_of::<Mat4>();
            c.models_vbo = Some(create_buffer_sized(
                gl,
                GL::ARRAY_BUFFER,
                bytes,
                GL::DYNAMIC_DRAW,
            )?);
        }
        if let Some(vbo) = &c.models_vbo {
            gl.bind_buffer(GL::ARRAY_BUFFER, Some(vbo));
            gl.buffer_sub_data_with_i32_and_u8_array(
                GL::ARRAY_BUFFER,
                0,
                bytemuck::cast_slice(&c.plan.unlit_models),
            );
        }
        c.models_vbo_synced_world = false;
        c.instance_stream = InstanceStream::MvpModels;
    } else if c.plan.need_poses {
        if c.poses_vbo.is_none() {
            let bytes = c.scene.instances.len().max(1) * size_of::<Pose>();
            c.poses_vbo = Some(create_buffer_sized(
                gl,
                GL::ARRAY_BUFFER,
                bytes,
                GL::DYNAMIC_DRAW,
            )?);
        }
        if let Some(vbo) = &c.poses_vbo {
            gl.bind_buffer(GL::ARRAY_BUFFER, Some(vbo));
            gl.buffer_sub_data_with_i32_and_u8_array(
                GL::ARRAY_BUFFER,
                0,
                bytemuck::cast_slice(&c.plan.poses),
            );
        }
        c.instance_stream = InstanceStream::Poses;
    } else {
        c.instance_stream = InstanceStream::Poses;
    }
    Ok(())
}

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
    gl.bind_framebuffer(GL::FRAMEBUFFER, Some(&target.fbo));
    gl.viewport(0, 0, target.width, target.height);
    use_program(gl, programs, state, kind)?;
    if let Some(loc) = programs[kind as usize]
        .as_ref()
        .and_then(|p| p.texel.as_ref())
    {
        gl.uniform2f(Some(loc), inv_dim(src_w), inv_dim(src_h));
    }
    gl.draw_arrays(GL::TRIANGLES, 0, 3);
    Ok(())
}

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
    state.set_depth_test(gl, false);
    state.set_blend(gl, false);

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
    run_bloom_step(
        gl,
        programs,
        state,
        ProgramKind::BloomDown,
        &levels[1],
        UNIT_BLOOM,
        &levels[0].tex,
        levels[0].width,
        levels[0].height,
    )?;
    run_bloom_step(
        gl,
        programs,
        state,
        ProgramKind::BloomDown,
        &levels[2],
        UNIT_BLOOM,
        &levels[1].tex,
        levels[1].width,
        levels[1].height,
    )?;

    state.set_blend(gl, true);
    gl.blend_func(GL::ONE, GL::ONE);
    run_bloom_step(
        gl,
        programs,
        state,
        ProgramKind::BloomUp,
        &levels[1],
        UNIT_BLOOM,
        &levels[2].tex,
        levels[2].width,
        levels[2].height,
    )?;
    run_bloom_step(
        gl,
        programs,
        state,
        ProgramKind::BloomUp,
        &levels[0],
        UNIT_BLOOM,
        &levels[1].tex,
        levels[1].width,
        levels[1].height,
    )?;

    gl.blend_func_separate(
        GL::SRC_ALPHA,
        GL::ONE_MINUS_SRC_ALPHA,
        GL::ONE,
        GL::ONE_MINUS_SRC_ALPHA,
    );
    state.set_blend(gl, false);
    gl.bind_framebuffer(GL::FRAMEBUFFER, None);
    gl.viewport(0, 0, gl_i32(size[0]), gl_i32(size[1]));
    Ok(())
}

pub(crate) struct WebGl2Renderer {
    gl: GL,
    size: [u32; 2],
    max_texture_size: u32,
    samples: i32,
    is_software_gl: bool,
    has_float_rt: bool,
    state: GlState,
    programs: [Option<GlProgram>; ProgramKind::COUNT],
    frame_ubo: WebGlBuffer,
    lights_ubo: WebGlBuffer,
    last_gl_frame: Option<Frame>,
    last_lights: Option<LightsUniform>,
    empty_vao: WebGlVertexArrayObject,
    empty_vao_tag: u64,
    white_tex: (WebGlTexture, u64),
    black_tex: (WebGlTexture, u64),
    shadow_size: u32,
    shadow_fbo: WebGlFramebuffer,
    shadow_tex: (WebGlTexture, u64),
    targets: GlTargets,
    refraction: Option<GlRefractionTarget>,
    bloom: Option<GlBloomTargets>,
    particle_quad: Option<GlParticleQuad>,
    particle_batches: Vec<Option<GlParticleBatch>>,
    line_batches: Vec<Option<GlLineBatch>>,
    sprite_batches: Vec<Option<GlSpriteBatch>>,
    invalidate_attachments: Array,
    proj_staging: Vec<Mat4>,
    content: Resident,
}

impl WebGl2Renderer {
    #[allow(clippy::too_many_lines)]
    pub fn new(canvas: &HtmlCanvasElement, scene: Scene) -> Result<Self> {
        let gl = create_context(canvas)?;
        let is_software_gl = detect_software_gl(&gl);
        let has_float_rt = gl
            .get_extension("EXT_color_buffer_float")
            .ok()
            .flatten()
            .is_some();
        let max_texture_size = gl
            .get_parameter(GL::MAX_TEXTURE_SIZE)
            .ok()
            .and_then(|v| v.as_f64())
            .map_or(4096, |v| {
                #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
                let n = v.clamp(1.0, 16_384.0) as u32;
                n
            });
        let samples = gl
            .get_parameter(GL::MAX_SAMPLES)
            .ok()
            .and_then(|v| v.as_f64())
            .map_or(4, |v| {
                #[allow(clippy::cast_possible_truncation)]
                let n = (v.clamp(1.0, 4.0) as i32).clamp(1, 4);
                n
            });
        let size = [canvas.width().max(1), canvas.height().max(1)];
        check_size(max_texture_size, size)?;

        let mut state = GlState::new();
        // CW front face pairs with the Y-flipped clip transform in Pass 1.
        gl.front_face(GL::CW);
        gl.cull_face(GL::BACK);
        gl.depth_func(GL::LEQUAL);
        gl.blend_func_separate(
            GL::SRC_ALPHA,
            GL::ONE_MINUS_SRC_ALPHA,
            GL::ONE,
            GL::ONE_MINUS_SRC_ALPHA,
        );
        gl.clear_color(0.0, 0.0, 0.0, 0.0);
        gl.clear_depth(1.0);
        gl.pixel_storei(GL::UNPACK_ALIGNMENT, 4);

        let frame_ubo = create_buffer_sized(
            &gl,
            GL::UNIFORM_BUFFER,
            size_of::<Frame>(),
            GL::DYNAMIC_DRAW,
        )?;
        gl.bind_buffer_base(GL::UNIFORM_BUFFER, UBO_FRAME, Some(&frame_ubo));

        let need_pro = scene.environment.needs_finish_pro();
        let want_hdr = has_float_rt && need_pro;

        let empty_vao = gl
            .create_vertex_array()
            .context("failed to allocate finish VAO")?;
        let empty_vao_tag = state.alloc_tag();

        let white = upload_texture_2d(
            &gl,
            &Texture {
                width: 1,
                height: 1,
                rgba: vec![255; 4],
            },
            false,
            TextureSampler::default(),
            &mut state,
        )?;
        let white_tag = state.alloc_tag();

        let black = upload_texture_2d(
            &gl,
            &Texture {
                width: 1,
                height: 1,
                rgba: vec![0; 4],
            },
            false,
            TextureSampler::default(),
            &mut state,
        )?;
        let black_tag = state.alloc_tag();

        let shadow_size = scene.environment.shadow_map_size;
        let (shadow_fbo, shadow_tex_handle, shadow_tex_tag) =
            create_shadow_targets(&gl, shadow_size, &mut state)?;
        let mut targets = GlTargets::new(&gl, size, samples, want_hdr, need_pro, &mut state)?;
        if scene.environment.needs_depth_resolve() {
            targets.ensure_depth(&gl, size, &mut state)?;
        }
        let effective_float_rt = has_float_rt && (!want_hdr || targets.hdr);

        let initial_lights = LightsUniform::from_scene(&scene, targets.hdr);
        let lights_ubo = create_buffer_data(
            &gl,
            GL::UNIFORM_BUFFER,
            bytemuck::bytes_of(&initial_lights),
            GL::DYNAMIC_DRAW,
        )?;
        gl.bind_buffer_base(GL::UNIFORM_BUFFER, UBO_LIGHTS, Some(&lights_ubo));

        let invalidate_attachments = Array::of2(
            &JsValue::from(GL::COLOR_ATTACHMENT0),
            &JsValue::from(GL::DEPTH_ATTACHMENT),
        );

        gl.viewport(0, 0, gl_i32(size[0]), gl_i32(size[1]));
        let content = Resident::new(&gl, scene, &[], &mut state)?;
        state.invalidate_scene_bindings();

        Ok(Self {
            gl,
            size,
            max_texture_size,
            samples,
            is_software_gl,
            has_float_rt: effective_float_rt,
            state,
            programs: std::array::from_fn(|_| None),
            frame_ubo,
            lights_ubo,
            last_gl_frame: None,
            last_lights: Some(initial_lights),
            empty_vao,
            empty_vao_tag,
            white_tex: (white, white_tag),
            black_tex: (black, black_tag),
            shadow_size,
            shadow_fbo,
            shadow_tex: (shadow_tex_handle, shadow_tex_tag),
            targets,
            refraction: None,
            bloom: None,
            particle_quad: None,
            particle_batches: Vec::new(),
            line_batches: Vec::new(),
            sprite_batches: Vec::new(),
            invalidate_attachments,
            proj_staging: vec![Mat4::IDENTITY; Rig::GPU_MAX_JOINTS],
            content,
        })
    }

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
        self.content.plan.batches.len()
    }

    #[must_use]
    pub fn triangles(&self) -> usize {
        self.content.plan.triangles
    }

    #[must_use]
    pub fn palette_bytes(&self) -> usize {
        self.content.skins.bytes
    }

    fn sync_environment_gpu(&mut self) -> Result<()> {
        let need_pro = self.content.scene.environment.needs_finish_pro();
        let want_hdr = self.has_float_rt && need_pro;
        if self.targets.hdr != want_hdr || self.targets.linear_resolve != need_pro {
            self.state.bind_texture(&self.gl, UNIT_SCENE, 0, None);
            self.state.bind_texture(&self.gl, UNIT_DEPTH, 0, None);
            self.state.bind_texture(&self.gl, UNIT_REFRACTION, 0, None);
            if let Some(old_refr) = self.refraction.take() {
                old_refr.destroy(&self.gl);
            }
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
            let old = std::mem::replace(&mut self.targets, replacement);
            old.destroy(&self.gl);
        }
        if self.content.scene.environment.needs_depth_resolve() {
            self.targets
                .ensure_depth(&self.gl, self.size, &mut self.state)?;
        }
        let target_shadow = self.content.scene.environment.shadow_map_size;
        if self.shadow_size != target_shadow {
            self.state.bind_texture(&self.gl, UNIT_SHADOW, 0, None);
            let (new_fbo, new_tex, new_tag) =
                create_shadow_targets(&self.gl, target_shadow, &mut self.state)?;
            self.gl.delete_framebuffer(Some(&self.shadow_fbo));
            self.gl.delete_texture(Some(&self.shadow_tex.0));
            self.shadow_fbo = new_fbo;
            self.shadow_tex = (new_tex, new_tag);
            self.shadow_size = target_shadow;
            self.gl
                .viewport(0, 0, gl_i32(self.size[0]), gl_i32(self.size[1]));
            self.content.previous = None;
        }
        self.content
            .surfaces
            .ensure_env_texture(&self.gl, &self.content.scene, &mut self.state)?;
        let uniform = LightsUniform::from_scene(&self.content.scene, self.targets.hdr);
        if self.last_lights != Some(uniform) {
            self.gl
                .bind_buffer(GL::UNIFORM_BUFFER, Some(&self.lights_ubo));
            self.gl.buffer_sub_data_with_i32_and_u8_array(
                GL::UNIFORM_BUFFER,
                0,
                bytemuck::bytes_of(&uniform),
            );
            self.last_lights = Some(uniform);
        }
        Ok(())
    }

    /// Upload a native GPU line-list vertex batch directly from a JS `Float32Array`
    /// (`7` floats per vertex `[x, y, z, r, g, b, a]`, truncating any odd trailing vertex)
    /// with zero intermediate WASM linear-memory copy.
    pub fn set_line_batch_f32(
        &mut self,
        slot: usize,
        vertices: &js_sys::Float32Array,
    ) -> Result<()> {
        ensure!(slot < MAX_LINE_SLOTS, "line slot out of range");
        let float_len = vertices.length() as usize;
        ensure!(
            float_len.is_multiple_of(7),
            "expected 7 floats per line vertex [x,y,z,r,g,b,a]"
        );
        let vert_count = (float_len / 7) & !1;
        ensure!(vert_count <= MAX_LINE_VERTICES, "too many line vertices");
        if vert_count == 0 {
            if let Some(Some(batch)) = self.line_batches.get_mut(slot) {
                batch.count = 0;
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
        self.gl.bind_buffer(GL::ARRAY_BUFFER, Some(&batch.vbo));
        if vert_count > batch.capacity {
            let new_cap = vert_count.next_power_of_two().max(256);
            self.gl.buffer_data_with_i32(
                GL::ARRAY_BUFFER,
                usize_i32(new_cap * size_of::<LineVertex>()),
                GL::STREAM_DRAW,
            );
            batch.capacity = new_cap;
        }
        let even_floats = u32::try_from(vert_count * 7).context("line vertex buffer overflow")?;
        self.gl
            .buffer_sub_data_with_i32_and_array_buffer_view_and_src_offset_and_length(
                GL::ARRAY_BUFFER,
                0,
                vertices.as_ref(),
                0,
                even_floats,
            );
        batch.count = usize_i32(vert_count);
        Ok(())
    }

    /// Destroy all native GPU line batches and release their buffers.
    pub fn clear_line_batches(&mut self) {
        self.state.unbind_vao(&self.gl);
        for batch in self.line_batches.drain(..).flatten() {
            batch.destroy(&self.gl);
        }
    }

    /// Upload a native GPU instanced textured billboard sprite batch directly from a JS
    /// `Float32Array` (`12` floats per sprite `[x, y, z, size, r, g, b, a, u0, v0, u1, v1]`)
    /// with zero intermediate WASM linear-memory copy.
    pub fn set_sprite_batch_f32(
        &mut self,
        slot: usize,
        sprites: &js_sys::Float32Array,
        texture: Option<usize>,
    ) -> Result<()> {
        ensure!(slot < MAX_SPRITE_SLOTS, "sprite slot out of range");
        let float_len = sprites.length() as usize;
        ensure!(
            float_len.is_multiple_of(12),
            "expected 12 floats per sprite [x,y,z,size,r,g,b,a,u0,v0,u1,v1]"
        );
        let sprite_count = float_len / 12;
        ensure!(
            sprite_count <= MAX_SPRITE_INSTANCES,
            "too many sprite instances"
        );
        if let Some(tex_idx) = texture {
            ensure!(
                tex_idx < self.content.scene.textures.len(),
                "sprite texture index out of range"
            );
            self.content.surfaces.ensure_texture(
                &self.gl,
                &self.content.scene.textures,
                &self.content.scene.texture_samplers,
                &[],
                tex_idx,
                true,
                &mut self.state,
            )?;
        }
        if sprite_count == 0 {
            if let Some(Some(batch)) = self.sprite_batches.get_mut(slot) {
                batch.count = 0;
                batch.texture = texture;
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
        self.gl.bind_buffer(GL::ARRAY_BUFFER, Some(&batch.vbo));
        if sprite_count > batch.capacity {
            let new_cap = sprite_count.next_power_of_two().max(256);
            self.gl.buffer_data_with_i32(
                GL::ARRAY_BUFFER,
                usize_i32(new_cap * size_of::<SpriteInstance>()),
                GL::STREAM_DRAW,
            );
            batch.capacity = new_cap;
        }
        self.gl.buffer_sub_data_with_i32_and_array_buffer_view(
            GL::ARRAY_BUFFER,
            0,
            sprites.as_ref(),
        );
        batch.count = usize_i32(sprite_count);
        batch.texture = texture;
        Ok(())
    }

    /// Destroy all native GPU billboard sprite batches and release their buffers.
    pub fn clear_sprite_batches(&mut self) {
        self.state.unbind_vao(&self.gl);
        for batch in self.sprite_batches.drain(..).flatten() {
            batch.destroy(&self.gl);
        }
    }

    /// Append a new RGBA8 texture with sampler metadata to the resident scene and return its index.
    pub fn add_texture(&mut self, texture: Texture, sampler: TextureSampler) -> Result<usize> {
        ensure!(
            (1..=4096).contains(&texture.width) && (1..=4096).contains(&texture.height),
            "invalid texture dimensions"
        );
        let expected = usize::try_from(u64::from(texture.width) * u64::from(texture.height) * 4)
            .map_err(|_| anyhow!("texture size overflow"))?;
        ensure!(
            texture.rgba.len() == expected,
            "invalid RGBA texture length"
        );
        let index = self
            .content
            .scene
            .push_texture_with_sampler(texture, sampler);
        self.content.surfaces.textures.push(TextureSlot::default());
        Ok(index)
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
        self.content
            .scene
            .update_texture(index, width, height, rgba)?;
        let sampler = self.content.scene.texture_sampler(index);
        self.content.surfaces.update_texture_gpu(
            &self.gl,
            index,
            &self.content.scene.textures[index],
            sampler,
            &mut self.state,
        )?;
        self.content.previous = None;
        Ok(())
    }

    /// Upload a GPU-instanced 32-byte billboard particle batch for `slot` with zero CPU quad expansion.
    pub fn set_particle_batch(
        &mut self,
        slot: usize,
        instances: &[ParticleInstance],
        additive: bool,
    ) -> Result<()> {
        ensure!(slot < MAX_PARTICLE_SLOTS, "particle slot out of range");
        ensure!(
            instances.len() <= MAX_PARTICLE_INSTANCES,
            "too many particle instances"
        );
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
    pub fn clear_particle_batches(&mut self) {
        self.state.unbind_vao(&self.gl);
        for batch in self.particle_batches.drain(..).flatten() {
            batch.destroy(&self.gl);
        }
    }

    /// Update scene lighting, analytic IBL, fog, sky, bloom, and tonemapping with zero
    /// shader recompilation.
    pub fn set_environment(&mut self, env: EnvironmentConfig) -> Result<()> {
        env.validate()?;
        if let Some(tex_idx) = env.hdr_env_texture {
            ensure!(
                tex_idx < self.content.scene.textures.len(),
                "invalid hdr_env_texture index"
            );
        }
        self.content.scene.environment = env;
        self.sync_environment_gpu()?;
        self.content.previous = None;
        Ok(())
    }

    pub fn load(&mut self, scene: Scene) -> Result<()> {
        let replacement = Resident::new(&self.gl, scene, &[], &mut self.state)?;
        let old = std::mem::replace(&mut self.content, replacement);
        old.destroy(&self.gl);
        self.state.invalidate_scene_bindings();
        self.sync_environment_gpu()?;
        Ok(())
    }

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
        let built = Resident::new_validated(&self.gl, scene, &deferred, &bitmaps, &mut self.state);
        for bmp in bitmaps.into_iter().flatten() {
            bmp.close();
        }
        let mut replacement = built?;
        let skins = match GlSkins::new(
            &self.gl,
            &actors,
            &mut replacement.meshes,
            &replacement.scene,
            &mut replacement.plan,
            &mut self.state,
        ) {
            Ok(skins) => skins,
            Err(err) => {
                replacement.destroy(&self.gl);
                return Err(err);
            }
        };
        replacement.actors = actors;
        replacement.skins = skins;
        let old = std::mem::replace(&mut self.content, replacement);
        old.destroy(&self.gl);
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
        c.plan.refresh_bounds_fast(&c.scene);
        c.models_vbo_synced_world = false;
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
        c.previous = None;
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
            c.plan.update_bound(index, mesh_data.bounds());
        }
        Ok(())
    }

    pub fn resize(&mut self, size: [u32; 2]) -> Result<()> {
        check_size(self.max_texture_size, size)?;
        if size != self.size {
            self.state.bind_texture(&self.gl, UNIT_SCENE, 0, None);
            self.state.bind_texture(&self.gl, UNIT_BLOOM, 0, None);
            self.state.bind_texture(&self.gl, UNIT_DEPTH, 0, None);
            self.state.bind_texture(&self.gl, UNIT_REFRACTION, 0, None);
            if let Some(old_bloom) = self.bloom.take() {
                old_bloom.destroy(&self.gl);
            }
            if let Some(old_refr) = self.refraction.take() {
                old_refr.destroy(&self.gl);
            }
            let need_pro = self.content.scene.environment.needs_finish_pro();
            let want_hdr = self.has_float_rt && need_pro;
            let mut replacement = GlTargets::new(
                &self.gl,
                size,
                self.samples,
                want_hdr,
                need_pro,
                &mut self.state,
            )?;
            if self.content.scene.environment.needs_depth_resolve() {
                replacement.ensure_depth(&self.gl, size, &mut self.state)?;
            }
            let old = std::mem::replace(&mut self.targets, replacement);
            old.destroy(&self.gl);
            self.size = size;
            self.gl.viewport(0, 0, gl_i32(size[0]), gl_i32(size[1]));
            self.content.previous = None;
        }
        Ok(())
    }

    pub fn set_material(&mut self, index: usize, material: Material) -> Result<()> {
        let c = &mut self.content;
        ensure!(index < c.scene.materials.len(), "material out of range");
        material.validate(c.scene.textures.len())?;
        let old = &c.scene.materials[index];
        let plan_changed = material.blend != old.blend
            || (material.transmission > 0.01) != (old.transmission > 0.01)
            || material.unlit != old.unlit
            || material.double_sided != old.double_sided
            || (material.alpha_cutoff > 0.0) != (old.alpha_cutoff > 0.0);
        c.surfaces.update_material(
            &self.gl,
            &c.scene.textures,
            &c.scene.texture_samplers,
            index,
            &material,
            &mut self.state,
        )?;
        c.scene.materials[index] = material;
        c.previous = None;
        if plan_changed {
            c.plan.sync_single_models_to_scene(&mut c.scene);
            let bounds = c.scene.geometries.iter().map(Geometry::bounds).collect();
            c.plan = Plan::new(&c.scene, bounds);
            c.models_vbo_synced_world = false;
            for (actor_id, actor) in c.actors.iter().enumerate() {
                c.skins
                    .refresh_bounds_for_actor(actor, actor_id, &mut c.plan);
            }
        }
        Ok(())
    }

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
                c.models_vbo_synced_world = false;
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
            c.animation = None;
            return Ok(());
        };
        let mut all_front = start == 0;
        for raw in &raw_mats[start..] {
            let (valid, front) = fast_affine_raw(raw);
            ensure!(valid, "invalid matrix stream");
            all_front &= front;
        }
        c.animation = None;
        c.previous = None;
        c.skins.independent = true;
        for (instance, raw) in c.scene.instances[start..]
            .iter_mut()
            .zip(&raw_mats[start..])
        {
            instance.transform = Mat4::from_cols_array(raw);
        }
        let front_hint = (start == 0).then_some(all_front);
        c.plan.refresh_bounds_fast_with_front(&c.scene, front_hint);
        Ok(())
    }

    pub(crate) fn single_models_staging_mut(&mut self, count: usize) -> Option<&mut [f32]> {
        self.content.plan.single_models_staging_mut(count)
    }

    pub(crate) fn commit_single_models_in_place(&mut self, count: usize) -> Result<()> {
        let c = &mut self.content;
        let changed = c.plan.update_single_models_in_place(count)?;
        c.animation = None;
        if changed {
            c.previous = None;
            c.skins.independent = true;
            c.models_vbo_synced_world = false;
        }
        Ok(())
    }

    pub(crate) fn single_trs_staging_mut(&mut self, count: usize) -> Option<&mut [f32]> {
        self.content.plan.single_trs_staging_mut(count)
    }

    pub(crate) fn commit_single_trs_in_place(&mut self, count: usize) -> Result<()> {
        let c = &mut self.content;
        let changed = c.plan.update_single_models_from_trs(count)?;
        c.animation = None;
        if changed {
            c.previous = None;
            c.skins.independent = true;
            c.models_vbo_synced_world = false;
        }
        Ok(())
    }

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
        if let Some(vbo) = &mesh.vbo {
            self.gl.bind_buffer(GL::ARRAY_BUFFER, Some(vbo));
            self.gl.buffer_sub_data_with_i32_and_u8_array(
                GL::ARRAY_BUFFER,
                0,
                bytemuck::cast_slice(&geometry.vertices),
            );
        } else {
            self.state.unbind_vao(&self.gl);
            mesh.vbo = Some(create_buffer_data(
                &self.gl,
                GL::ARRAY_BUFFER,
                bytemuck::cast_slice(&geometry.vertices),
                GL::DYNAMIC_DRAW,
            )?);
        }
        if mesh.reordered || mesh.solid_ibo.is_none() {
            self.state.unbind_vao(&self.gl);
            mesh.drop_vaos(&self.gl);
            let ibo = if let Some(existing) = mesh.solid_ibo.take() {
                existing
            } else {
                self.gl
                    .create_buffer()
                    .context("failed to allocate solid index buffer")?
            };
            mesh.index_type =
                upload_index_data(&self.gl, &ibo, &geometry.indices, geometry.vertices.len());
            mesh.solid_ibo = Some(ibo);
            if let Some(wire) = mesh.wire_ibo.take() {
                self.gl.delete_buffer(Some(&wire));
            }
            mesh.reordered = false;
        }
        c.plan.update_bound(geom, geometry.bounds());
        c.previous = None;
        Ok(())
    }

    pub fn set_morph_weights(&mut self, id: usize, weights: &[f32]) -> Result<()> {
        let c = &mut self.content;
        let actor = c.actors.get_mut(id).context("unknown actor")?;
        let touched = actor.set_morph_weights(&mut c.scene, weights)?;
        for geom in touched {
            self.upload_geometry_after_cpu_edit(geom)?;
        }
        Ok(())
    }

    pub fn set_vertices(&mut self, values: &[f32]) -> Result<()> {
        let c = &mut self.content;
        let mut vertices: &[Vertex] =
            bytemuck::try_cast_slice(values).map_err(|_| anyhow!("invalid vertex layout"))?;
        let total: usize = c.scene.geometries.iter().map(|g| g.vertices.len()).sum();
        ensure!(
            vertices.len() == total && values.iter().all(|x| x.is_finite()),
            "invalid vertex stream"
        );
        self.state.unbind_vao(&self.gl);
        c.skins.destroy(&self.gl);
        c.skins = GlSkins::default();
        for (geometry, mesh) in c.scene.geometries.iter_mut().zip(&mut c.meshes) {
            let (slice, rest) = vertices.split_at(geometry.vertices.len());
            vertices = rest;
            geometry.vertices.copy_from_slice(slice);
            mesh.white = all_white(slice);
            mesh.has_normals = all_have_normals(slice);
            if let Some(vbo) = &mesh.vbo {
                self.gl.bind_buffer(GL::ARRAY_BUFFER, Some(vbo));
                self.gl.buffer_sub_data_with_i32_and_u8_array(
                    GL::ARRAY_BUFFER,
                    0,
                    bytemuck::cast_slice(slice),
                );
            } else {
                mesh.vbo = Some(create_buffer_data(
                    &self.gl,
                    GL::ARRAY_BUFFER,
                    bytemuck::cast_slice(slice),
                    GL::STATIC_DRAW,
                )?);
            }
            if mesh.reordered || mesh.solid_ibo.is_none() {
                mesh.drop_vaos(&self.gl);
                let ibo = if let Some(existing) = mesh.solid_ibo.take() {
                    existing
                } else {
                    self.gl
                        .create_buffer()
                        .context("failed to allocate solid index buffer")?
                };
                mesh.index_type =
                    upload_index_data(&self.gl, &ibo, &geometry.indices, geometry.vertices.len());
                mesh.solid_ibo = Some(ibo);
                if let Some(wire) = mesh.wire_ibo.take() {
                    self.gl.delete_buffer(Some(&wire));
                }
                mesh.reordered = false;
            }
        }
        c.plan.sync_single_models_to_scene(&mut c.scene);
        c.plan.refresh_bounds(&c.scene);
        c.models_vbo_synced_world = false;
        c.previous = None;
        self.state.invalidate_scene_bindings();
        Ok(())
    }

    fn compute_light_proj(&self, any_lit: bool) -> (Option<[[f32; 4]; 4]>, bool) {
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

    pub fn render_from(&mut self, camera: Camera, seconds: f32, view: Option<View>) -> Result<()> {
        if let Some(motion) = &self.content.animation {
            self.content
                .plan
                .sync_single_models_to_scene(&mut self.content.scene);
            motion.pose(&mut self.content.scene, seconds);
            self.content.plan.refresh_bounds_fast(&self.content.scene);
            self.content.models_vbo_synced_world = false;
            self.content.previous = None;
        }
        let mut frame = Frame::new(
            Camera {
                yaw: camera.yaw + self.content.scene.front_yaw,
                ..camera
            },
            self.content.extent,
            self.size,
            true,
        );
        if let Some(v) = view {
            frame.view_proj = v.view_projection().to_cols_array_2d();
            frame.eye[..3].copy_from_slice(&v.eye().to_array());
        }
        let any_lit = camera.light == 3
            || self.content.plan.has_lit
            || self.content.scene.materials.iter().any(|m| !m.unlit);
        let (override_light_proj, has_spot_shadow) = self.compute_light_proj(any_lit);
        if let Some(light_proj) = override_light_proj {
            frame.light_proj = light_proj;
        }

        let wgpu_vp = Mat4::from_cols_array_2d(&frame.view_proj);
        let gl_vp = to_gl_clip(wgpu_vp);
        let changed = self.content.previous != Some(frame);
        if changed {
            self.update_frame_state(camera, frame, wgpu_vp, gl_vp)?;
        }

        let has_shadow_light = self.content.scene.environment.lights.is_empty()
            || has_spot_shadow
            || self
                .content
                .scene
                .environment
                .lights
                .iter()
                .any(|l| l.kind == LightKind::Directional);
        let need_shadow = changed
            && !camera.wireframe
            && has_shadow_light
            && (camera.light == 3 || self.content.plan.has_lit);
        if need_shadow {
            self.render_shadow_pass()?;
        }

        self.render_main_pass(camera, wgpu_vp, gl_vp)?;
        self.resolve_and_finish(wgpu_vp)?;
        Ok(())
    }

    fn update_frame_state(
        &mut self,
        camera: Camera,
        frame: Frame,
        wgpu_vp: Mat4,
        gl_vp: Mat4,
    ) -> Result<()> {
        let c = &mut self.content;
        for (actor_id, actor) in c.actors.iter_mut().enumerate() {
            if actor.flush_pose_gpu(&mut c.scene)
                && let Some(Some(actor_skin)) = c.skins.actors.get_mut(actor_id)
            {
                for palette in &mut actor_skin.palettes {
                    actor.write_skin_palette(&palette.entries, &mut palette.skin_matrices);
                    palette.skin_dirty = true;
                    palette.last_vp_root = None;
                }
                c.skins
                    .refresh_bounds_for_actor(actor, actor_id, &mut c.plan);
            }
        }

        let mut gl_frame = frame;
        gl_frame.view_proj = gl_vp.to_cols_array_2d();
        if self.last_gl_frame != Some(gl_frame) {
            self.gl
                .bind_buffer(GL::UNIFORM_BUFFER, Some(&self.frame_ubo));
            self.gl.buffer_sub_data_with_i32_and_u8_array(
                GL::UNIFORM_BUFFER,
                0,
                bytemuck::bytes_of(&gl_frame),
            );
            self.last_gl_frame = Some(gl_frame);
        }

        let eye = Vec3::new(frame.eye[0], frame.eye[1], frame.eye[2]);
        let fog_active = c.scene.environment.fog_mode != FogMode::None;
        let clip_active = !c.scene.environment.clip_planes.is_empty();
        let force_full = fog_active || clip_active;
        let projected_geoms: &[bool] =
            if camera.wireframe || camera.light == 3 || c.skins.independent || force_full {
                &[]
            } else {
                &c.skins.projected_geoms
            };
        let force_normals = camera.light == 3 || camera.wireframe || force_full;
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

        upload_instance_stream(&self.gl, c, direct_raw)?;
        c.previous = Some(frame);
        Ok(())
    }

    fn render_shadow_pass(&mut self) -> Result<()> {
        let shadow_dim = gl_i32(self.shadow_size);
        let clip_active = !self.content.scene.environment.clip_planes.is_empty();
        self.state.bind_texture(&self.gl, UNIT_SHADOW, 0, None);
        self.gl
            .bind_framebuffer(GL::FRAMEBUFFER, Some(&self.shadow_fbo));
        self.gl.viewport(0, 0, shadow_dim, shadow_dim);
        self.gl.color_mask(false, false, false, false);
        self.state.set_depth_test(&self.gl, true);
        self.state.set_depth_write(&self.gl, true);
        self.state.set_blend(&self.gl, false);
        self.state.set_cull(&self.gl, false);
        self.state.set_poly_offset(&self.gl, true);
        self.gl.clear(GL::DEPTH_BUFFER_BIT);

        let batch_count = self.content.plan.batches.len();
        for batch_idx in 0..batch_count {
            let batch = &self.content.plan.batches[batch_idx];
            let material = &self.content.scene.materials[batch.material];
            if material.blend {
                continue;
            }
            let alpha_cutout = material.alpha_cutoff > 0.0 || clip_active;
            let geom = batch.geometry;
            let mat_idx = batch.material;
            let range_start = batch.range.start;
            let instances = batch.range.end - batch.range.start;

            let skinned = self
                .content
                .skins
                .streams
                .get(geom)
                .is_some_and(Option::is_some);
            let program = match (skinned, alpha_cutout) {
                (false, false) => ProgramKind::ShadowOpaque,
                (false, true) => ProgramKind::ShadowAlpha,
                (true, false) => ProgramKind::SkinShadowOpaque,
                (true, true) => ProgramKind::SkinShadowAlpha,
            };
            use_program(&self.gl, &mut self.programs, &mut self.state, program)?;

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

            if let Some(stream) = self
                .content
                .skins
                .streams
                .get(geom)
                .and_then(Option::as_ref)
            {
                let actor_id = stream.actor;
                let pal_idx = stream.palette;
                bind_skin_ubo(
                    &self.gl,
                    &mut self.content.skins.actors[actor_id],
                    pal_idx,
                    &mut self.state,
                )?;
            }

            self.draw_non_projected_mesh(geom, range_start, instances, false, false)?;
        }

        self.state.set_poly_offset(&self.gl, false);
        self.gl.color_mask(true, true, true, true);
        self.gl.bind_framebuffer(GL::FRAMEBUFFER, None);
        self.gl
            .viewport(0, 0, gl_i32(self.size[0]), gl_i32(self.size[1]));
        Ok(())
    }

    fn resolve_refraction_target(&mut self) -> Result<()> {
        let need_alloc = self
            .refraction
            .as_ref()
            .is_none_or(|r| r.size != self.size || r.hdr != self.targets.hdr);
        if need_alloc {
            self.state.bind_texture(&self.gl, UNIT_REFRACTION, 0, None);
            if let Some(old) = self.refraction.take() {
                old.destroy(&self.gl);
            }
            let built =
                GlRefractionTarget::new(&self.gl, self.size, self.targets.hdr, &mut self.state)?;
            self.refraction = Some(built);
        }
        let width = gl_i32(self.size[0]);
        let height = gl_i32(self.size[1]);
        self.state.bind_texture(&self.gl, UNIT_REFRACTION, 0, None);
        let refr = self
            .refraction
            .as_ref()
            .expect("refraction target initialized");
        self.gl
            .bind_framebuffer(GL::READ_FRAMEBUFFER, Some(&self.targets.msaa_fbo));
        self.gl
            .bind_framebuffer(GL::DRAW_FRAMEBUFFER, Some(&refr.fbo));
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
        self.state
            .bind_texture(&self.gl, UNIT_REFRACTION, refr.tex.1, Some(&refr.tex.0));
        self.gl.generate_mipmap(GL::TEXTURE_2D);
        self.gl
            .bind_framebuffer(GL::FRAMEBUFFER, Some(&self.targets.msaa_fbo));
        Ok(())
    }

    fn render_main_pass(&mut self, camera: Camera, wgpu_vp: Mat4, gl_vp: Mat4) -> Result<()> {
        self.gl
            .bind_framebuffer(GL::FRAMEBUFFER, Some(&self.targets.msaa_fbo));
        self.state.set_depth_test(&self.gl, true);
        self.state.set_depth_write(&self.gl, true);
        self.state.set_blend(&self.gl, false);
        self.gl.clear(GL::COLOR_BUFFER_BIT | GL::DEPTH_BUFFER_BIT);

        let batch_count = self.content.plan.batches.len();
        if self.content.plan.has_transmissive && !camera.wireframe {
            let trans_start = self.content.plan.transmissive_range.start;
            let trans_end = self.content.plan.transmissive_range.end;
            for batch_idx in 0..trans_start {
                self.draw_main_batch(batch_idx, camera, gl_vp, false)?;
            }
            self.resolve_refraction_target()?;
            for batch_idx in trans_start..trans_end {
                let is_blend = self.content.scene.materials
                    [self.content.plan.batches[batch_idx].material]
                    .blend;
                self.state.set_depth_write(&self.gl, !is_blend);
                self.state.set_blend(&self.gl, is_blend);
                self.draw_main_batch(batch_idx, camera, gl_vp, true)?;
            }
            if trans_end < batch_count {
                self.state.set_depth_write(&self.gl, false);
                self.state.set_blend(&self.gl, true);
                for batch_idx in trans_end..batch_count {
                    self.draw_main_batch(batch_idx, camera, gl_vp, false)?;
                }
            }
        } else {
            let mut blended_active = false;
            for batch_idx in 0..batch_count {
                let is_blend = !camera.wireframe
                    && self.content.scene.materials[self.content.plan.batches[batch_idx].material]
                        .blend;
                if is_blend && !blended_active {
                    self.state.set_depth_write(&self.gl, false);
                    self.state.set_blend(&self.gl, true);
                    blended_active = true;
                }
                self.draw_main_batch(batch_idx, camera, gl_vp, false)?;
            }
        }
        self.render_line_batches()?;
        self.render_sprite_batches(wgpu_vp)?;
        self.render_particle_batches(wgpu_vp)?;
        Ok(())
    }

    fn render_line_batches(&mut self) -> Result<()> {
        if !self.line_batches.iter().flatten().any(|b| b.count > 0) {
            return Ok(());
        }
        use_program(
            &self.gl,
            &mut self.programs,
            &mut self.state,
            ProgramKind::Line,
        )?;
        self.state.set_cull(&self.gl, false);
        self.state.set_depth_test(&self.gl, true);
        self.state.set_depth_write(&self.gl, true);
        self.state.set_blend(&self.gl, true);
        for batch in self.line_batches.iter().flatten() {
            if batch.count <= 0 {
                continue;
            }
            self.state.bind_vao(&self.gl, batch.vao_tag, &batch.vao);
            self.gl.draw_arrays(GL::LINES, 0, batch.count);
        }
        Ok(())
    }

    fn render_sprite_batches(&mut self, wgpu_vp: Mat4) -> Result<()> {
        if !self.sprite_batches.iter().flatten().any(|b| b.count > 0) {
            return Ok(());
        }
        let (cam_right, cam_up) = camera_basis_from_vp(wgpu_vp);
        use_program(
            &self.gl,
            &mut self.programs,
            &mut self.state,
            ProgramKind::Sprite,
        )?;
        if let Some(prog) = self.programs[ProgramKind::Sprite as usize].as_ref() {
            if let Some(loc) = prog.cam_right.as_ref() {
                self.gl
                    .uniform3f(Some(loc), cam_right.x, cam_right.y, cam_right.z);
            }
            if let Some(loc) = prog.cam_up.as_ref() {
                self.gl.uniform3f(Some(loc), cam_up.x, cam_up.y, cam_up.z);
            }
        }
        self.state.set_cull(&self.gl, false);
        self.state.set_depth_test(&self.gl, true);
        self.state.set_depth_write(&self.gl, false);
        self.state.set_blend(&self.gl, true);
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
            self.gl.draw_elements_instanced_with_i32(
                GL::TRIANGLES,
                6,
                GL::UNSIGNED_SHORT,
                0,
                batch.count,
            );
        }
        Ok(())
    }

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
        use_program(
            &self.gl,
            &mut self.programs,
            &mut self.state,
            ProgramKind::ParticleBillboard,
        )?;
        if let Some(prog) = self.programs[ProgramKind::ParticleBillboard as usize].as_ref() {
            if let Some(loc) = prog.cam_right.as_ref() {
                self.gl
                    .uniform3f(Some(loc), cam_right.x, cam_right.y, cam_right.z);
            }
            if let Some(loc) = prog.cam_up.as_ref() {
                self.gl.uniform3f(Some(loc), cam_up.x, cam_up.y, cam_up.z);
            }
        }
        self.state.set_cull(&self.gl, false);
        self.state.set_depth_test(&self.gl, true);
        self.state.set_depth_write(&self.gl, false);
        self.state.set_blend(&self.gl, true);

        let mut current_additive = false;
        for batch in self.particle_batches.iter().flatten() {
            if batch.count <= 0 {
                continue;
            }
            if batch.additive != current_additive {
                if batch.additive {
                    self.gl.blend_func_separate(
                        GL::SRC_ALPHA,
                        GL::ONE,
                        GL::ONE,
                        GL::ONE_MINUS_SRC_ALPHA,
                    );
                } else {
                    self.gl.blend_func_separate(
                        GL::SRC_ALPHA,
                        GL::ONE_MINUS_SRC_ALPHA,
                        GL::ONE,
                        GL::ONE_MINUS_SRC_ALPHA,
                    );
                }
                current_additive = batch.additive;
            }
            self.state.bind_vao(&self.gl, batch.vao_tag, &batch.vao);
            self.gl.draw_elements_instanced_with_i32(
                GL::TRIANGLES,
                6,
                GL::UNSIGNED_SHORT,
                0,
                batch.count,
            );
        }
        if current_additive {
            self.gl.blend_func_separate(
                GL::SRC_ALPHA,
                GL::ONE_MINUS_SRC_ALPHA,
                GL::ONE,
                GL::ONE_MINUS_SRC_ALPHA,
            );
        }
        Ok(())
    }

    fn ensure_bloom_targets(&mut self) -> Result<()> {
        let need_alloc = self
            .bloom
            .as_ref()
            .is_none_or(|b| b.size != self.size || b.hdr != self.targets.hdr);
        if need_alloc {
            self.state.bind_texture(&self.gl, UNIT_BLOOM, 0, None);
            if let Some(old) = self.bloom.take() {
                old.destroy(&self.gl);
            }
            let built = GlBloomTargets::new(&self.gl, self.size, self.targets.hdr, &mut self.state)
                .or_else(|_| GlBloomTargets::new(&self.gl, self.size, false, &mut self.state))?;
            self.bloom = Some(built);
        }
        Ok(())
    }

    fn finish_pro(&mut self, wgpu_vp: Mat4) -> Result<()> {
        let bloom_active = self.content.scene.environment.bloom_intensity > 0.0;
        if bloom_active {
            self.ensure_bloom_targets()?;
            if let Some(bloom) = &self.bloom {
                run_bloom_chain(
                    &self.gl,
                    &mut self.programs,
                    &mut self.state,
                    &self.empty_vao,
                    self.empty_vao_tag,
                    self.size,
                    &self.targets.resolve_tex,
                    bloom,
                )?;
            }
        }

        self.gl.bind_framebuffer(GL::FRAMEBUFFER, None);
        self.state.set_blend(&self.gl, false);
        use_program(
            &self.gl,
            &mut self.programs,
            &mut self.state,
            ProgramKind::FinishPro,
        )?;
        if let Some(loc) = self.programs[ProgramKind::FinishPro as usize]
            .as_ref()
            .and_then(|p| p.inv_vp.as_ref())
        {
            let inv_vp = wgpu_vp.inverse().to_cols_array();
            self.gl
                .uniform_matrix4fv_with_f32_array(Some(loc), false, &inv_vp);
        }
        self.state.bind_texture(
            &self.gl,
            UNIT_SCENE,
            self.targets.resolve_tex.1,
            Some(&self.targets.resolve_tex.0),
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
        if self.content.scene.environment.needs_depth_resolve()
            && let Some(depth) = &self.targets.resolve_depth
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
        let (env_tex, env_tag) = self
            .content
            .surfaces
            .env_texture(&self.content.scene, &self.black_tex);
        self.state
            .bind_texture(&self.gl, UNIT_ENV, env_tag, Some(env_tex));
        self.state
            .bind_vao(&self.gl, self.empty_vao_tag, &self.empty_vao);
        self.gl.draw_arrays(GL::TRIANGLES, 0, 3);
        Ok(())
    }

    fn resolve_and_finish(&mut self, wgpu_vp: Mat4) -> Result<()> {
        let width = gl_i32(self.size[0]);
        let height = gl_i32(self.size[1]);
        let need_depth = self.content.scene.environment.needs_depth_resolve();
        if need_depth {
            self.targets
                .ensure_depth(&self.gl, self.size, &mut self.state)?;
            self.state.bind_texture(&self.gl, UNIT_DEPTH, 0, None);
        }
        self.state.bind_texture(&self.gl, UNIT_SCENE, 0, None);
        self.gl
            .bind_framebuffer(GL::READ_FRAMEBUFFER, Some(&self.targets.msaa_fbo));
        self.gl
            .bind_framebuffer(GL::DRAW_FRAMEBUFFER, Some(&self.targets.resolve_fbo));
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
        if need_depth && let Some(depth) = &self.targets.resolve_depth {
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
        let _ = self
            .gl
            .invalidate_framebuffer(GL::READ_FRAMEBUFFER, &self.invalidate_attachments);

        if self.content.scene.environment.needs_finish_pro() {
            return self.finish_pro(wgpu_vp);
        }

        self.gl.bind_framebuffer(GL::FRAMEBUFFER, None);
        // Default canvas has depth:false and VS_FINISH emits a CW triangle matching GL::CW,
        // so Finish needs neither depth nor cull state toggles across frames.
        self.state.set_blend(&self.gl, false);
        use_program(
            &self.gl,
            &mut self.programs,
            &mut self.state,
            ProgramKind::Finish,
        )?;
        self.state.bind_texture(
            &self.gl,
            UNIT_SCENE,
            self.targets.resolve_tex.1,
            Some(&self.targets.resolve_tex.0),
        );
        self.state
            .bind_vao(&self.gl, self.empty_vao_tag, &self.empty_vao);
        self.gl.draw_arrays(GL::TRIANGLES, 0, 3);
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
            let (n_tex, n_tag) =
                self.content
                    .surfaces
                    .texture_for(mat_idx, 1, false, &self.white_tex);
            self.state
                .bind_texture(&self.gl, UNIT_NORMAL, n_tag, Some(n_tex));
            let (mr_tex, mr_tag) =
                self.content
                    .surfaces
                    .texture_for(mat_idx, 2, false, &self.white_tex);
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
                    .texture_for(mat_idx, 4, false, &self.white_tex);
            self.state
                .bind_texture(&self.gl, UNIT_OCCLUSION, o_tag, Some(o_tex));
        }
        if choice.has(DRAW_SHADOW_MAP) {
            self.state.bind_texture(
                &self.gl,
                UNIT_SHADOW,
                self.shadow_tex.1,
                Some(&self.shadow_tex.0),
            );
        }
        if choice.has(DRAW_ENV_REFRACT) {
            let (env_tex, env_tag) = self
                .content
                .surfaces
                .env_texture(&self.content.scene, &self.black_tex);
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
    }

    fn draw_main_batch(
        &mut self,
        batch_idx: usize,
        camera: Camera,
        gl_vp: Mat4,
        refraction_active: bool,
    ) -> Result<()> {
        let batch = &self.content.plan.batches[batch_idx];
        let geom = batch.geometry;
        let mat_idx = batch.material;
        let range_start = batch.range.start;
        let instances = batch.range.end - batch.range.start;
        let front = batch.front;

        let env = &self.content.scene.environment;
        let fog_active = env.fog_mode != FogMode::None;
        let clip_active = !env.clip_planes.is_empty();
        let hdr_env_active = env.hdr_env_texture.is_some();
        let env_lit_legacy = env.lights.is_empty()
            && env.ambient_intensity <= 0.0
            && env.ibl_intensity <= 0.0
            && !fog_active
            && !clip_active
            && !hdr_env_active
            && env.shadow_softness <= 0.001
            && env.shadow_map_size == 1024
            && env.spot_shadow_index.is_none();
        let use_compact_vbo =
            !camera.wireframe && self.content.instance_stream != InstanceStream::Poses;
        let use_mvp =
            !camera.wireframe && self.content.instance_stream == InstanceStream::MvpModels;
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
            self.content.skins.independent,
            use_mvp,
            env_lit_legacy,
            fog_active || clip_active,
        );

        use_program(
            &self.gl,
            &mut self.programs,
            &mut self.state,
            choice.program,
        )?;
        self.state.set_cull(&self.gl, choice.has(DRAW_CULL));
        self.bind_draw_resources(mat_idx, choice, refraction_active);

        if let Some(stream) = self
            .content
            .skins
            .streams
            .get(geom)
            .and_then(Option::as_ref)
        {
            let actor_id = stream.actor;
            let pal_idx = stream.palette;
            let start_byte = stream.start_byte_offset;
            if choice.has(DRAW_PROJECTED) {
                return self
                    .draw_projected_skin(actor_id, pal_idx, geom, start_byte, instances, gl_vp);
            }
            bind_skin_ubo(
                &self.gl,
                &mut self.content.skins.actors[actor_id],
                pal_idx,
                &mut self.state,
            )?;
        }

        self.draw_non_projected_mesh(
            geom,
            range_start,
            instances,
            camera.wireframe,
            use_compact_vbo,
        )
    }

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
        if palette.last_vp_root != Some(vp_root) {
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
                .map_err(|err| anyhow!("bone texture upload failed: {err:?}"))?;
            palette.last_vp_root = Some(vp_root);
        }
        self.state
            .bind_vao(&self.gl, actor_skin.packed_vao_tag, &actor_skin.packed_vao);
        let count = self.content.meshes[geom].count;
        if instances == 1 {
            self.gl
                .draw_elements_with_i32(GL::TRIANGLES, count, actor_skin.index_type, start_byte);
        } else {
            self.gl.draw_elements_instanced_with_i32(
                GL::TRIANGLES,
                count,
                actor_skin.index_type,
                start_byte,
                gl_i32(instances),
            );
        }
        Ok(())
    }

    fn ensure_mesh_buffers(&mut self, geom: usize, wireframe: bool) -> Result<()> {
        let c = &mut self.content;
        let mesh = &mut c.meshes[geom];
        if mesh.vbo.is_none() || mesh.solid_ibo.is_none() {
            self.state.unbind_vao(&self.gl);
            let stream = c
                .skins
                .streams
                .get_mut(geom)
                .and_then(Option::as_mut)
                .expect("deferred buffers only exist for GPU-skinned geometries");
            let rig = c.actors[stream.actor]
                .rig
                .as_ref()
                .expect("mounted GPU actor rig");
            let (_, _, rest, _) = rig
                .gpu_bindings()
                .find(|&(local, _, _, _)| local == stream.local_geom)
                .expect("skin binding exists for geometry");
            let mut reordered_rest = Vec::with_capacity(rest.len());
            for &old_idx in &stream.new_to_old {
                reordered_rest.push(rest[old_idx as usize]);
            }
            mesh.vbo = Some(create_buffer_data(
                &self.gl,
                GL::ARRAY_BUFFER,
                bytemuck::cast_slice(&reordered_rest),
                GL::STATIC_DRAW,
            )?);
            let ibo = self
                .gl
                .create_buffer()
                .context("failed to allocate solid index buffer")?;
            mesh.index_type =
                upload_index_data(&self.gl, &ibo, &stream.opt_indices, reordered_rest.len());
            mesh.solid_ibo = Some(ibo);
            stream.new_to_old = Vec::new();
        }
        if wireframe && mesh.wire_ibo.is_none() {
            self.state.unbind_vao(&self.gl);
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
        Ok(())
    }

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
        let skin_bind = c
            .skins
            .streams
            .get(geom)
            .and_then(Option::as_ref)
            .map(|stream| {
                let actor_skin = c.skins.actors[stream.actor]
                    .as_ref()
                    .expect("mounted GPU actor");
                (&actor_skin.packed_vbo, stream.vert_byte_offset)
            });

        let (slot, ibo, inst_vbo, compact_inst) = if wireframe {
            (
                &mut mesh.wire_vao,
                mesh.wire_ibo.as_ref().expect("wire IBO initialized"),
                c.poses_vbo.as_ref().expect("poses VBO initialized"),
                false,
            )
        } else if use_compact {
            (
                &mut mesh.solid_model_vao,
                mesh.solid_ibo.as_ref().expect("solid IBO initialized"),
                c.models_vbo.as_ref().expect("models VBO initialized"),
                true,
            )
        } else {
            (
                &mut mesh.solid_pose_vao,
                mesh.solid_ibo.as_ref().expect("solid IBO initialized"),
                c.poses_vbo.as_ref().expect("poses VBO initialized"),
                false,
            )
        };

        bind_or_create_vao(
            &self.gl,
            slot,
            vbo,
            ibo,
            inst_vbo,
            compact_inst,
            skin_bind,
            range_start,
            &mut self.state,
        )?;

        let (mode, count, index_type) = if wireframe {
            (GL::LINES, mesh.count * 2, GL::UNSIGNED_INT)
        } else {
            (GL::TRIANGLES, mesh.count, mesh.index_type)
        };
        if instances == 1 {
            self.gl.draw_elements_with_i32(mode, count, index_type, 0);
        } else {
            self.gl
                .draw_elements_instanced_with_i32(mode, count, index_type, 0, gl_i32(instances));
        }
        Ok(())
    }
}

#[allow(clippy::too_many_arguments)]
fn bind_or_create_vao(
    gl: &GL,
    slot: &mut Option<CachedVao>,
    vbo: &WebGlBuffer,
    ibo: &WebGlBuffer,
    inst_vbo: &WebGlBuffer,
    compact_inst: bool,
    skin_bind: Option<(&WebGlBuffer, i32)>,
    range_start: u32,
    state: &mut GlState,
) -> Result<()> {
    if slot.is_none() {
        state.unbind_vao(gl);
        let vao = gl
            .create_vertex_array()
            .context("failed to allocate mesh VAO")?;
        gl.bind_vertex_array(Some(&vao));
        gl.bind_buffer(GL::ELEMENT_ARRAY_BUFFER, Some(ibo));
        if compact_inst {
            bind_compact_vertex_attribs(gl, vbo);
            configure_model_attribs(gl, inst_vbo, range_start);
        } else {
            bind_vertex_attribs(gl, vbo);
            configure_pose_attribs(gl, inst_vbo, range_start);
        }
        if let Some((packed_vbo, vert_off)) = skin_bind {
            bind_skin_attribs(gl, packed_vbo, vert_off);
        }
        gl.bind_vertex_array(None);
        *slot = Some(CachedVao {
            vao,
            tag: state.alloc_tag(),
            offset: range_start,
        });
    }
    let cached = slot.as_mut().expect("mesh VAO initialized");
    state.bind_vao(gl, cached.tag, &cached.vao);
    if cached.offset != range_start {
        if compact_inst {
            configure_model_attribs(gl, inst_vbo, range_start);
        } else {
            configure_pose_attribs(gl, inst_vbo, range_start);
        }
        cached.offset = range_start;
    }
    Ok(())
}

fn bind_skin_ubo(
    gl: &GL,
    actor_skin: &mut Option<GlActorSkin>,
    pal_idx: usize,
    state: &mut GlState,
) -> Result<()> {
    let skin = actor_skin.as_mut().expect("mounted GPU actor");
    let palette = &mut skin.palettes[pal_idx];
    if palette.skin_ubo.is_none() {
        let ubo_bytes = Rig::GPU_MAX_JOINTS * size_of::<Mat4>();
        let ubo = create_buffer_sized(gl, GL::UNIFORM_BUFFER, ubo_bytes, GL::DYNAMIC_DRAW)?;
        palette.skin_ubo = Some((ubo, state.alloc_tag()));
        palette.skin_dirty = true;
    }
    let (ubo, tag) = palette.skin_ubo.as_ref().expect("skin UBO initialized");
    if palette.skin_dirty {
        gl.bind_buffer(GL::UNIFORM_BUFFER, Some(ubo));
        gl.buffer_sub_data_with_i32_and_u8_array(
            GL::UNIFORM_BUFFER,
            0,
            bytemuck::cast_slice(&palette.skin_matrices),
        );
        palette.skin_dirty = false;
    }
    state.bind_joint_ubo(gl, *tag, ubo);
    Ok(())
}

impl Drop for WebGl2Renderer {
    fn drop(&mut self) {
        self.content.destroy(&self.gl);
        self.targets.destroy(&self.gl);
        if let Some(refr) = &self.refraction {
            refr.destroy(&self.gl);
        }
        if let Some(bloom) = &self.bloom {
            bloom.destroy(&self.gl);
        }
        for batch in self.particle_batches.iter().flatten() {
            batch.destroy(&self.gl);
        }
        for batch in self.line_batches.iter().flatten() {
            batch.destroy(&self.gl);
        }
        for batch in self.sprite_batches.iter().flatten() {
            batch.destroy(&self.gl);
        }
        if let Some(quad) = &self.particle_quad {
            quad.destroy(&self.gl);
        }
        for program in self.programs.iter().flatten() {
            self.gl.delete_program(Some(&program.handle));
        }
        self.gl.delete_buffer(Some(&self.frame_ubo));
        self.gl.delete_buffer(Some(&self.lights_ubo));
        self.gl.delete_vertex_array(Some(&self.empty_vao));
        self.gl.delete_texture(Some(&self.white_tex.0));
        self.gl.delete_texture(Some(&self.black_tex.0));
        self.gl.delete_framebuffer(Some(&self.shadow_fbo));
        self.gl.delete_texture(Some(&self.shadow_tex.0));
    }
}
