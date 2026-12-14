//! Unrestricted raw programmable shader descriptors (`GLSL 300 es` + `WGSL`)
//! for custom stylized, NPR, anime, post-FX, and depth/shadow rendering.
//!
//! Pure GPU-independent data layer: validates uniforms, texture bindings, custom
//! vertex attributes, and deterministically expands optional `#pragma komyo_*`
//! helper directives while allowing raw standalone `#version 300 es` / WGSL code.

use crate::SmallMap;
use anyhow::{Result, ensure};
#[cfg(feature = "serde-wire")]
use serde::{Deserialize, Serialize};
use std::borrow::Cow;

/// Maximum number of raw shader slots (`0..1024`), matching [`crate::MAX_CUSTOM_SHADERS`].
pub const MAX_RAW_SHADERS: usize = 1024;

/// Maximum custom `vec4` attribute streams bound alongside standard vertex & skinning attributes:
/// locations `13, 14, 15`, plus location `11` on non-skinned meshes.
pub const MAX_CUSTOM_VERTEX_ATTRS: usize = 4;

/// Maximum user texture bindings per raw shader program (`MAX_TEXTURE_IMAGE_UNITS >= 16` in WebGL 2).
pub const MAX_RAW_SHADER_TEXTURES: usize = 16;

/// Typed custom uniform value passed to a raw GLSL/WGSL shader program.
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde-wire", derive(Serialize))]
#[cfg_attr(
    feature = "serde-wire",
    serde(tag = "type", content = "value", rename_all = "snake_case")
)]
pub enum UniformValue {
    Float(f32),
    Int(i32),
    Vec2([f32; 2]),
    Vec3([f32; 3]),
    Vec4([f32; 4]),
    Mat4([[f32; 4]; 4]),
    FloatArray(Vec<f32>),
    Vec4Array(Vec<[f32; 4]>),
}

#[cfg(feature = "serde-wire")]
enum UniformPayload {
    NumF(f32),
    NumI(i32),
    Floats(Vec<f32>),
    Vec4s(Vec<[f32; 4]>),
}

#[cfg(feature = "serde-wire")]
impl<'de> Deserialize<'de> for UniformPayload {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct PayVis;
        impl<'de> serde::de::Visitor<'de> for PayVis {
            type Value = UniformPayload;
            fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                f.write_str("number, float array, or vec4 array")
            }
            fn visit_i64<E: serde::de::Error>(self, v: i64) -> Result<Self::Value, E> {
                i32::try_from(v)
                    .map(UniformPayload::NumI)
                    .map_err(|_| E::custom("int uniform out of i32 range"))
            }
            fn visit_u64<E: serde::de::Error>(self, v: u64) -> Result<Self::Value, E> {
                i32::try_from(v)
                    .map(UniformPayload::NumI)
                    .map_err(|_| E::custom("uint uniform out of i32 range"))
            }
            #[allow(clippy::cast_possible_truncation)]
            fn visit_f64<E: serde::de::Error>(self, v: f64) -> Result<Self::Value, E> {
                Ok(UniformPayload::NumF(v as f32))
            }
            fn visit_seq<A: serde::de::SeqAccess<'de>>(
                self,
                mut seq: A,
            ) -> Result<Self::Value, A::Error> {
                enum Elem {
                    F(f32),
                    V4([f32; 4]),
                }
                impl<'de> Deserialize<'de> for Elem {
                    fn deserialize<D: serde::Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
                        struct ElemVis;
                        impl<'de> serde::de::Visitor<'de> for ElemVis {
                            type Value = Elem;
                            fn expecting(
                                &self,
                                f: &mut std::fmt::Formatter<'_>,
                            ) -> std::fmt::Result {
                                f.write_str("float or vec4")
                            }
                            #[allow(clippy::cast_precision_loss)]
                            fn visit_i64<E: serde::de::Error>(self, v: i64) -> Result<Elem, E> {
                                Ok(Elem::F(v as f32))
                            }
                            #[allow(clippy::cast_precision_loss)]
                            fn visit_u64<E: serde::de::Error>(self, v: u64) -> Result<Elem, E> {
                                Ok(Elem::F(v as f32))
                            }
                            #[allow(clippy::cast_possible_truncation)]
                            fn visit_f64<E: serde::de::Error>(self, v: f64) -> Result<Elem, E> {
                                Ok(Elem::F(v as f32))
                            }
                            fn visit_seq<S: serde::de::SeqAccess<'de>>(
                                self,
                                mut seq_acc: S,
                            ) -> Result<Elem, S::Error> {
                                let v0 = seq_acc
                                    .next_element()?
                                    .ok_or_else(|| serde::de::Error::invalid_length(0, &self))?;
                                let v1 = seq_acc
                                    .next_element()?
                                    .ok_or_else(|| serde::de::Error::invalid_length(1, &self))?;
                                let v2 = seq_acc
                                    .next_element()?
                                    .ok_or_else(|| serde::de::Error::invalid_length(2, &self))?;
                                let v3 = seq_acc
                                    .next_element()?
                                    .ok_or_else(|| serde::de::Error::invalid_length(3, &self))?;
                                Ok(Elem::V4([v0, v1, v2, v3]))
                            }
                        }
                        d.deserialize_any(ElemVis)
                    }
                }
                let Some(first) = seq.next_element::<Elem>()? else {
                    return Ok(UniformPayload::Floats(Vec::new()));
                };
                match first {
                    Elem::F(x) => {
                        let mut out = vec![x];
                        while let Some(v) = seq.next_element::<f32>()? {
                            out.push(v);
                        }
                        Ok(UniformPayload::Floats(out))
                    }
                    Elem::V4(v0) => {
                        let mut out = vec![v0];
                        while let Some(v) = seq.next_element::<[f32; 4]>()? {
                            out.push(v);
                        }
                        Ok(UniformPayload::Vec4s(out))
                    }
                }
            }
        }
        deserializer.deserialize_any(PayVis)
    }
}

#[cfg(feature = "serde-wire")]
impl<'de> Deserialize<'de> for UniformValue {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        #[cfg_attr(feature = "serde-wire", derive(Deserialize))]
        struct Wire {
            #[cfg_attr(feature = "serde-wire", serde(rename = "type"))]
            kind: String,
            value: UniformPayload,
        }
        let wire = Wire::deserialize(deserializer)?;
        let err = |msg: &str| serde::de::Error::custom(msg);
        match (wire.kind.as_str(), wire.value) {
            ("float", UniformPayload::NumF(v)) => Ok(Self::Float(v)),
            #[allow(clippy::cast_precision_loss)]
            ("float", UniformPayload::NumI(v)) => Ok(Self::Float(v as f32)),
            ("int", UniformPayload::NumI(v)) => Ok(Self::Int(v)),
            ("vec2", UniformPayload::Floats(v)) if v.len() == 2 => Ok(Self::Vec2([v[0], v[1]])),
            ("vec3", UniformPayload::Floats(v)) if v.len() == 3 => {
                Ok(Self::Vec3([v[0], v[1], v[2]]))
            }
            ("vec4", UniformPayload::Floats(v)) if v.len() == 4 => {
                Ok(Self::Vec4([v[0], v[1], v[2], v[3]]))
            }
            ("mat4", UniformPayload::Vec4s(v)) if v.len() == 4 => {
                Ok(Self::Mat4([v[0], v[1], v[2], v[3]]))
            }
            ("mat4", UniformPayload::Floats(v)) if v.len() == 16 => Ok(Self::Mat4([
                [v[0], v[1], v[2], v[3]],
                [v[4], v[5], v[6], v[7]],
                [v[8], v[9], v[10], v[11]],
                [v[12], v[13], v[14], v[15]],
            ])),
            ("float_array", UniformPayload::Floats(v)) => Ok(Self::FloatArray(v)),
            ("vec4_array", UniformPayload::Vec4s(v)) => Ok(Self::Vec4Array(v)),
            ("vec4_array", UniformPayload::Floats(v)) if v.is_empty() => {
                Ok(Self::Vec4Array(Vec::new()))
            }
            _ => Err(err("invalid uniform type or value")),
        }
    }
}

impl UniformValue {
    /// Validate that all floating-point lanes are finite and array lengths are bounded.
    ///
    /// # Errors
    /// Rejects `NaN`/infinite floats or oversized uniform arrays (`> 256` floats / `> 64` vec4s).
    pub fn validate(&self) -> Result<()> {
        match self {
            Self::Float(v) => ensure!(v.is_finite(), "non-finite float uniform"),
            Self::Int(_) => {}
            Self::Vec2(v) => ensure!(v.iter().all(|x| x.is_finite()), "non-finite vec2 uniform"),
            Self::Vec3(v) => ensure!(v.iter().all(|x| x.is_finite()), "non-finite vec3 uniform"),
            Self::Vec4(v) => ensure!(v.iter().all(|x| x.is_finite()), "non-finite vec4 uniform"),
            Self::Mat4(m) => ensure!(
                m.iter().flatten().all(|x| x.is_finite()),
                "non-finite mat4 uniform"
            ),
            Self::FloatArray(v) => {
                ensure!(v.len() <= 256, "float uniform array exceeds 256 elements");
                ensure!(
                    v.iter().all(|x| x.is_finite()),
                    "non-finite float array uniform"
                );
            }
            Self::Vec4Array(v) => {
                ensure!(v.len() <= 64, "vec4 uniform array exceeds 64 elements");
                ensure!(
                    v.iter().flatten().all(|x| x.is_finite()),
                    "non-finite vec4 array uniform"
                );
            }
        }
        Ok(())
    }
}

/// Source bound to a named `sampler2D`, `sampler3D`, or `sampler2DShadow` uniform in a
/// [`RawShaderDesc`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum TextureBindingSource {
    /// Scene 2D texture at `scene.textures[index]`.
    Scene2D(usize),
    /// Scene 3D texture (`Data3DTexture`) at `scene.textures_3d[index]`.
    Scene3D(usize),
    /// User-defined render target color attachment `0` at `render_targets[index]`.
    RenderTargetColor(usize),
    /// User-defined render target MRT color attachment `attachment` (`0..4`) at `render_targets[target]`.
    RenderTargetAttachment { target: usize, attachment: usize },
    /// User-defined render target depth attachment at `render_targets[index]`.
    RenderTargetDepth(usize),
    /// Live opaque scene color snapshot (refraction / screen-space read).
    SceneColor,
    /// Live resolved scene depth buffer (`texture2D` depth sample).
    SceneDepth,
    /// Engine directional / CSM shadow atlas (`sampler2DShadow` in GLSL / comparison depth in WGSL).
    EngineShadowMap,
    /// Engine PMREM / HDR environment IBL texture (`sampler2D` equirect / PMREM atlas).
    EngineEnvIbl,
    /// Engine dual-paraboloid / cube point-light shadow atlas (`sampler2DShadow`).
    EnginePointShadow,
}

#[cfg(feature = "serde-wire")]
impl Serialize for TextureBindingSource {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        use serde::ser::SerializeMap;
        match *self {
            Self::Scene2D(idx) => {
                let mut m = serializer.serialize_map(Some(2))?;
                m.serialize_entry("kind", "scene2_d")?;
                m.serialize_entry("index", &idx)?;
                m.end()
            }
            Self::Scene3D(idx) => {
                let mut m = serializer.serialize_map(Some(2))?;
                m.serialize_entry("kind", "scene3_d")?;
                m.serialize_entry("index", &idx)?;
                m.end()
            }
            Self::RenderTargetColor(idx) => {
                let mut m = serializer.serialize_map(Some(2))?;
                m.serialize_entry("kind", "render_target_color")?;
                m.serialize_entry("index", &idx)?;
                m.end()
            }
            Self::RenderTargetAttachment { target, attachment } => {
                let mut m = serializer.serialize_map(Some(3))?;
                m.serialize_entry("kind", "render_target_attachment")?;
                m.serialize_entry("target", &target)?;
                m.serialize_entry("attachment", &attachment)?;
                m.end()
            }
            Self::RenderTargetDepth(idx) => {
                let mut m = serializer.serialize_map(Some(2))?;
                m.serialize_entry("kind", "render_target_depth")?;
                m.serialize_entry("index", &idx)?;
                m.end()
            }
            Self::SceneColor => {
                let mut m = serializer.serialize_map(Some(1))?;
                m.serialize_entry("kind", "scene_color")?;
                m.end()
            }
            Self::SceneDepth => {
                let mut m = serializer.serialize_map(Some(1))?;
                m.serialize_entry("kind", "scene_depth")?;
                m.end()
            }
            Self::EngineShadowMap => {
                let mut m = serializer.serialize_map(Some(1))?;
                m.serialize_entry("kind", "engine_shadow_map")?;
                m.end()
            }
            Self::EngineEnvIbl => {
                let mut m = serializer.serialize_map(Some(1))?;
                m.serialize_entry("kind", "engine_env_ibl")?;
                m.end()
            }
            Self::EnginePointShadow => {
                let mut m = serializer.serialize_map(Some(1))?;
                m.serialize_entry("kind", "engine_point_shadow")?;
                m.end()
            }
        }
    }
}

#[cfg(feature = "serde-wire")]
impl<'de> Deserialize<'de> for TextureBindingSource {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        #[cfg_attr(feature = "serde-wire", derive(Deserialize))]
        struct Wire {
            kind: String,
            index: Option<usize>,
            target: Option<usize>,
            attachment: Option<usize>,
        }
        let wire = Wire::deserialize(deserializer)?;
        let req = |opt: Option<usize>, f: &'static str| {
            opt.ok_or_else(|| serde::de::Error::missing_field(f))
        };
        match wire.kind.as_str() {
            "scene2_d" | "scene_2d" => Ok(Self::Scene2D(req(wire.index, "index")?)),
            "scene3_d" | "scene_3d" => Ok(Self::Scene3D(req(wire.index, "index")?)),
            "render_target_color" => Ok(Self::RenderTargetColor(req(wire.index, "index")?)),
            "render_target_attachment" => Ok(Self::RenderTargetAttachment {
                target: req(wire.target.or(wire.index), "target")?,
                attachment: wire.attachment.unwrap_or(0),
            }),
            "render_target_depth" => Ok(Self::RenderTargetDepth(req(wire.index, "index")?)),
            "scene_color" => Ok(Self::SceneColor),
            "scene_depth" => Ok(Self::SceneDepth),
            "engine_shadow_map" => Ok(Self::EngineShadowMap),
            "engine_env_ibl" => Ok(Self::EngineEnvIbl),
            "engine_point_shadow" => Ok(Self::EnginePointShadow),
            other => Err(serde::de::Error::custom(format!(
                "unknown texture binding kind '{other}'"
            ))),
        }
    }
}

/// Composable `onBeforeCompile`-style GLSL 300 es injection hooks layered onto a built-in
/// `"pbr"` or `"mtoon"` base material template when [`RawShaderDesc::glsl_vs`] /
/// [`RawShaderDesc::glsl_fs`] are omitted.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
#[cfg_attr(feature = "serde-wire", derive(Serialize, Deserialize))]
#[cfg_attr(feature = "serde-wire", serde(default, deny_unknown_fields))]
pub struct ShaderHooks {
    /// Extra vertex shader declarations (uniforms, varyings, helper functions).
    pub vertex_pars: String,
    /// Statements injected after morph + skinning + model transform; may mutate
    /// `world_pos`, `world_normal`, `uv`, `vcolor`.
    pub vertex_transform: String,
    /// Extra fragment shader declarations (uniforms, samplers, varyings, helper functions).
    pub fragment_pars: String,
    /// Statements injected before lighting; may mutate `albedo`, `alpha`, `normal`,
    /// `roughness`, `metallic`, `emissive`.
    pub fragment_surface: String,
    /// Statements injected after base PBR / `MToon` lighting; may mutate `lit` (with `N`, `V`,
    /// `L`, `shadow`, `albedo`, `alpha`, `roughness`, `metallic`, `emissive` in scope).
    pub fragment_lighting: String,
    /// Statements injected before final output; may mutate `out_color` (`vec4`).
    pub fragment_output: String,
}

impl ShaderHooks {
    /// Returns `true` when all hook snippets are empty.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.vertex_pars.is_empty()
            && self.vertex_transform.is_empty()
            && self.fragment_pars.is_empty()
            && self.fragment_surface.is_empty()
            && self.fragment_lighting.is_empty()
            && self.fragment_output.is_empty()
    }

    /// Validate that no individual hook snippet exceeds 64 KiB.
    ///
    /// # Errors
    /// Rejects oversized hook strings.
    pub fn validate(&self) -> Result<()> {
        for (_label, src) in [
            ("vertex_pars", &self.vertex_pars),
            ("vertex_transform", &self.vertex_transform),
            ("fragment_pars", &self.fragment_pars),
            ("fragment_surface", &self.fragment_surface),
            ("fragment_lighting", &self.fragment_lighting),
            ("fragment_output", &self.fragment_output),
        ] {
            ensure!(src.len() <= 65_536, "shader hook exceeds 64 KiB limit");
        }
        Ok(())
    }
}

/// Unrestricted programmable shader program descriptor (`GLSL 300 es` + optional `WGSL`,
/// or composable `base_material` + `hooks` synthesis).
#[derive(Clone, Debug, Default, PartialEq)]
#[cfg_attr(feature = "serde-wire", derive(Serialize, Deserialize))]
#[cfg_attr(feature = "serde-wire", serde(default, deny_unknown_fields))]
pub struct RawShaderDesc {
    pub name: String,
    /// Raw `GLSL 300 es` vertex shader source (supports `#pragma komyo_frame`,
    /// `#pragma komyo_lights`, `#pragma komyo_skin`, `#pragma komyo_morph`,
    /// `#pragma komyo_custom_attrs`). May be left empty when `base_material` or `hooks` is set.
    pub glsl_vs: String,
    /// Raw `GLSL 300 es` fragment shader source (`dFdx`/`dFdy`/`fwidth`/`textureGrad`,
    /// `#pragma komyo_shadow`, `#pragma komyo_ibl`, and up to 16 samplers permitted).
    /// May be left empty when `base_material` or `hooks` is set.
    pub glsl_fs: String,
    /// Optional raw `WGSL` module for native WebGPU execution.
    pub wgsl: Option<String>,
    /// Optional base material template (`"pbr"` or `"mtoon"`) synthesized with `hooks` when
    /// `glsl_vs` and/or `glsl_fs` are left empty.
    pub base_material: Option<String>,
    /// Optional `onBeforeCompile`-style hook snippets injected into the synthesized template.
    pub hooks: Option<ShaderHooks>,
    /// Initial named custom uniforms (`u_name -> UniformValue`).
    pub uniforms: SmallMap<String, UniformValue>,
    /// Named `sampler2D` / `sampler3D` / `sampler2DShadow` texture bindings (up to 16).
    pub textures: SmallMap<String, TextureBindingSource>,
    /// Ordered custom vertex/instance attribute names mapped to locations `13, 14, 15, 11`.
    pub custom_attrs: Vec<String>,
    /// When `true`, bind `a_joints` (11) & `a_weights` (12) + `u_bone_tex` automatically.
    pub supports_skinning: bool,
    /// When `true`, bind `u_morph_tex` + morph uniforms automatically.
    pub supports_morph: bool,
}

#[cfg(all(feature = "webgl", not(feature = "extras")))]
include!(concat!(env!("OUT_DIR"), "/core_raw_pragmas_min.rs"));

#[cfg(not(all(feature = "webgl", not(feature = "extras"))))]
/// Standard `FrameBlock` UBO + instanced vertex attributes injected for `#pragma komyo_frame`.
const GLSL_PRAGMA_FRAME_VS: &str = r"layout(std140) uniform FrameBlock {
    mat4 u_vp;
    mat4 u_light_vp;
    vec4 u_eye;
    vec4 u_sun;
    vec4 u_options;
};
layout(location = 0) in vec3 a_pos;
layout(location = 1) in vec3 a_normal;
layout(location = 2) in vec2 a_uv;
layout(location = 3) in vec4 a_color;
layout(location = 4) in vec4 a_m0;
layout(location = 5) in vec4 a_m1;
layout(location = 6) in vec4 a_m2;
layout(location = 7) in vec4 a_m3;
layout(location = 8) in vec4 a_nx;
layout(location = 9) in vec4 a_ny;
layout(location = 10) in vec4 a_nz;
mat4 komyo_model_matrix() { return mat4(a_m0, a_m1, a_m2, a_m3); }
mat3 komyo_normal_matrix() { return mat3(a_nx.xyz, a_ny.xyz, a_nz.xyz); }";

#[cfg(not(all(feature = "webgl", not(feature = "extras"))))]
/// Standard `FrameBlock` UBO injected for `#pragma komyo_frame` in fragment shaders.
const GLSL_PRAGMA_FRAME_FS: &str = r"layout(std140) uniform FrameBlock {
    mat4 u_vp;
    mat4 u_light_vp;
    vec4 u_eye;
    vec4 u_sun;
    vec4 u_options;
};";

#[cfg(not(all(feature = "webgl", not(feature = "extras"))))]
/// Standard `LightsBlock` UBO injected for `#pragma komyo_lights`.
const GLSL_PRAGMA_LIGHTS: &str = r"layout(std140) uniform LightsBlock {
    vec4 u_light_meta;
    vec4 u_ambient_sky;
    vec4 u_ambient_gnd;
    vec4 u_fog_color;
    vec4 u_fog_params;
    vec4 u_sky_color;
    vec4 u_sun_dir;
    vec4 u_post_params;
    vec4 u_post_extra;
    vec4 u_ssao_dof;
    vec4 u_grade_dof;
    vec4 u_hdr_env_params;
    vec4 u_clip_planes[4];
    vec4 u_clip_shadow;
    vec4 u_point_shadow_pos;
    vec4 u_point_shadow_cfg;
    vec4 u_csm_splits;
    mat4 u_csm_vp[3];
    vec4 u_sh9[9];
};";

#[cfg(not(all(feature = "webgl", not(feature = "extras"))))]
/// Skinned bone texture helper injected for `#pragma komyo_skin`.
const GLSL_PRAGMA_SKIN_ON: &str = r"layout(location = 11) in uvec4 a_joints;
layout(location = 12) in vec4 a_weights;
uniform highp sampler2D u_bone_tex;
mat4 komyo_bone_mat(uint j) {
    int y = int(j);
    return mat4(
        texelFetch(u_bone_tex, ivec2(0, y), 0),
        texelFetch(u_bone_tex, ivec2(1, y), 0),
        texelFetch(u_bone_tex, ivec2(2, y), 0),
        texelFetch(u_bone_tex, ivec2(3, y), 0)
    );
}
mat4 komyo_skin_matrix() {
    mat4 m = komyo_bone_mat(a_joints.x);
    if (a_weights.y > 0.0) {
        m = m * a_weights.x + komyo_bone_mat(a_joints.y) * a_weights.y;
        if (a_weights.z > 0.0) {
            m += komyo_bone_mat(a_joints.z) * a_weights.z;
            if (a_weights.w > 0.0) {
                m += komyo_bone_mat(a_joints.w) * a_weights.w;
            }
        }
    }
    return m;
}";

#[cfg(not(all(feature = "webgl", not(feature = "extras"))))]
const GLSL_PRAGMA_SKIN_OFF: &str = r"mat4 komyo_skin_matrix() { return mat4(1.0); }";

#[cfg(not(all(feature = "webgl", not(feature = "extras"))))]
/// Custom vertex / per-instance attribute bindings injected for `#pragma komyo_custom_attrs`
/// on non-skinned meshes (`location = 13, 14, 15, 11`).
const GLSL_PRAGMA_CUSTOM_ATTRS_STATIC: &str = r"layout(location = 13) in vec4 a_custom0;
layout(location = 14) in vec4 a_custom1;
layout(location = 15) in vec4 a_custom2;
layout(location = 11) in vec4 a_custom3;";

#[cfg(not(all(feature = "webgl", not(feature = "extras"))))]
/// Custom vertex attribute bindings injected for `#pragma komyo_custom_attrs` on skinned meshes
/// (location `11` is reserved for `a_joints`, so `a_custom3` falls back to zero).
const GLSL_PRAGMA_CUSTOM_ATTRS_SKINNED: &str = r"layout(location = 13) in vec4 a_custom0;
layout(location = 14) in vec4 a_custom1;
layout(location = 15) in vec4 a_custom2;
const vec4 a_custom3 = vec4(0.0);";

#[cfg(not(all(feature = "webgl", not(feature = "extras"))))]
/// Engine 1/2/3-cascade CSM directional shadow sampler & 5-tap PCF helper injected for
/// `#pragma komyo_shadow` (requires `#pragma komyo_frame` and `#pragma komyo_lights`).
const GLSL_PRAGMA_SHADOW: &str = r"uniform highp sampler2DShadow u_komyo_shadow_map;
float komyo_sample_shadow_quad(vec3 q, vec2 q_off, vec2 q_scale, float bias_scale) {
    vec2 local_uv = q.xy * 0.5 + 0.5;
    float inv_dim = u_clip_shadow.y > 0.0 ? u_clip_shadow.y : (1.0 / 1024.0);
    vec2 uv_min = q_off + vec2(inv_dim * 1.5);
    vec2 uv_max = q_off + q_scale - vec2(inv_dim * 1.5);
    vec2 base_uv = clamp(q_off + local_uv * q_scale, uv_min, uv_max);
    float bias = (0.0012 + inv_dim * 1.1) * bias_scale;
    float ref_z = clamp(q.z - bias, 0.0, 1.0);
    vec2 t = vec2(inv_dim);
    float s = texture(u_komyo_shadow_map, vec3(base_uv, ref_z)) * 0.4;
    s += texture(u_komyo_shadow_map, vec3(clamp(base_uv + vec2(-t.x, -t.y), uv_min, uv_max), ref_z)) * 0.15;
    s += texture(u_komyo_shadow_map, vec3(clamp(base_uv + vec2( t.x, -t.y), uv_min, uv_max), ref_z)) * 0.15;
    s += texture(u_komyo_shadow_map, vec3(clamp(base_uv + vec2(-t.x,  t.y), uv_min, uv_max), ref_z)) * 0.15;
    s += texture(u_komyo_shadow_map, vec3(clamp(base_uv + vec2( t.x,  t.y), uv_min, uv_max), ref_z)) * 0.15;
    return s;
}
float komyo_shadow_factor(vec3 p) {
    if (u_clip_shadow.w < 1.5) {
        vec4 lp = u_light_vp * vec4(p, 1.0);
        if (lp.w <= 1e-5) { return 1.0; }
        vec3 q = lp.xyz / lp.w;
        if (abs(q.x) >= 0.998 || abs(q.y) >= 0.998 || q.z <= 0.0 || q.z >= 1.0) { return 1.0; }
        return komyo_sample_shadow_quad(q, vec2(0.0), vec2(1.0), 1.0);
    }
    vec4 lp0 = u_csm_vp[0] * vec4(p, 1.0);
    vec3 q0 = lp0.xyz / max(lp0.w, 1e-5);
    float e0 = max(abs(q0.x), abs(q0.y));
    if (e0 < 0.98 && q0.z > 0.0 && q0.z < 1.0) {
        float s0 = komyo_sample_shadow_quad(q0, vec2(0.0, 0.0), vec2(0.5), 1.0);
        if (e0 > 0.84) {
            vec4 lp1 = u_csm_vp[1] * vec4(p, 1.0);
            vec3 q1 = lp1.xyz / max(lp1.w, 1e-5);
            if (max(abs(q1.x), abs(q1.y)) < 0.98 && q1.z > 0.0 && q1.z < 1.0) {
                float s1 = komyo_sample_shadow_quad(q1, vec2(0.5, 0.0), vec2(0.5), 1.35);
                return mix(s0, s1, smoothstep(0.84, 0.98, e0));
            }
        }
        return s0;
    }
    vec4 lp1 = u_csm_vp[1] * vec4(p, 1.0);
    vec3 q1 = lp1.xyz / max(lp1.w, 1e-5);
    float e1 = max(abs(q1.x), abs(q1.y));
    if (e1 < 0.98 && q1.z > 0.0 && q1.z < 1.0) {
        float s1 = komyo_sample_shadow_quad(q1, vec2(0.5, 0.0), vec2(0.5), 1.35);
        if (u_clip_shadow.w > 2.5 && e1 > 0.84) {
            vec4 lp2 = u_csm_vp[2] * vec4(p, 1.0);
            vec3 q2 = lp2.xyz / max(lp2.w, 1e-5);
            if (max(abs(q2.x), abs(q2.y)) < 0.98 && q2.z > 0.0 && q2.z < 1.0) {
                float s2 = komyo_sample_shadow_quad(q2, vec2(0.0, 0.5), vec2(0.5), 1.8);
                return mix(s1, s2, smoothstep(0.84, 0.98, e1));
            }
        }
        return s1;
    }
    if (u_clip_shadow.w > 2.5) {
        vec4 lp2 = u_csm_vp[2] * vec4(p, 1.0);
        vec3 q2 = lp2.xyz / max(lp2.w, 1e-5);
        if (max(abs(q2.x), abs(q2.y)) < 0.99 && q2.z > 0.0 && q2.z < 1.0) {
            return komyo_sample_shadow_quad(q2, vec2(0.0, 0.5), vec2(0.5), 1.8);
        }
    }
    return 1.0;
}
float komyo_shadow_factor_biased(vec3 p, vec3 n) {
    vec3 l = normalize(u_sun_dir.xyz);
    float ndl = clamp(dot(n, l), 0.0, 1.0);
    vec3 pb = p + n * (0.014 * (1.0 - ndl) + 0.003);
    return komyo_shadow_factor(pb);
}";

#[cfg(not(all(feature = "webgl", not(feature = "extras"))))]
/// Shared UBO-only SH9 diffuse irradiance helper used by both sampled and sampler-free IBL.
const GLSL_PRAGMA_IBL_SH9: &str = r"vec3 komyo_rot_env_dir(vec3 d) {
    float rot = u_hdr_env_params.z;
    if (abs(rot) < 1e-5) { return d; }
    float c = cos(rot);
    float s = sin(rot);
    return vec3(d.x * c - d.z * s, d.y, d.x * s + d.z * c);
}
vec3 komyo_sample_sh9(vec3 n) {
    vec3 d = normalize(komyo_rot_env_dir(n));
    if (u_sh9[0].w > 0.5) {
        vec3 c = u_sh9[0].xyz * 0.2820948
               + u_sh9[1].xyz * (0.48860252 * d.y)
               + u_sh9[2].xyz * (0.48860252 * d.z)
               + u_sh9[3].xyz * (0.48860252 * d.x)
               + u_sh9[4].xyz * (1.0925485 * d.x * d.y)
               + u_sh9[5].xyz * (1.0925485 * d.y * d.z)
               + u_sh9[6].xyz * (0.31539157 * (3.0 * d.z * d.z - 1.0))
               + u_sh9[7].xyz * (1.0925485 * d.x * d.z)
               + u_sh9[8].xyz * (0.54627424 * (d.x * d.x - d.y * d.y));
        return max(c, vec3(0.0)) * u_hdr_env_params.y;
    }
    vec3 hemi = mix(u_ambient_gnd.rgb, u_ambient_sky.rgb, d.y * 0.5 + 0.5);
    return hemi * max(u_ambient_sky.w, 0.35);
}";

#[cfg(not(all(feature = "webgl", not(feature = "extras"))))]
/// PMREM/equirect specular IBL sampler extension appended after `GLSL_PRAGMA_IBL_SH9`.
const GLSL_PRAGMA_IBL_TEX: &str = r"uniform sampler2D u_komyo_env_map;
vec2 komyo_equirect_uv(vec3 d) {
    float u = atan(d.z, d.x) / 6.28318530718 + 0.5 + u_hdr_env_params.z / 6.28318530718;
    float v = acos(clamp(d.y, -1.0, 1.0)) / 3.14159265359;
    return vec2(u, v);
}
vec3 komyo_sample_ibl(vec3 dir, float rough) {
    vec3 d = normalize(dir);
    if (u_hdr_env_params.x > 2.5) {
        float mips = max(u_hdr_env_params.w, 1.0);
        vec2 uv = komyo_equirect_uv(d);
        int tex_h = textureSize(u_komyo_env_map, 0).y;
        float band_h = max(float(tex_h) / mips, 1.0);
        float half_v = 0.5 / band_h;
        float mip_f = sqrt(clamp(rough, 0.0, 1.0)) * max(mips - 1.0, 0.0);
        int m0 = int(floor(mip_f));
        int m1 = min(m0 + 1, int(mips + 0.5) - 1);
        float v0 = (float(m0) + clamp(uv.y, half_v, 1.0 - half_v)) / mips;
        vec4 s0 = textureLod(u_komyo_env_map, vec2(uv.x, v0), 0.0);
        vec3 c0 = (s0.rgb * (s0.a * 16.0)) * u_hdr_env_params.y;
        if (m0 == m1) { return c0; }
        float v1 = (float(m1) + clamp(uv.y, half_v, 1.0 - half_v)) / mips;
        vec4 s1 = textureLod(u_komyo_env_map, vec2(uv.x, v1), 0.0);
        vec3 c1 = (s1.rgb * (s1.a * 16.0)) * u_hdr_env_params.y;
        return mix(c0, c1, fract(mip_f));
    }
    if (u_hdr_env_params.x > 0.5) {
        vec4 s = textureLod(u_komyo_env_map, komyo_equirect_uv(d), 0.0);
        vec3 rgb = u_hdr_env_params.x > 1.5 ? (s.rgb * (s.a * 16.0)) : s.rgb;
        return rgb * u_hdr_env_params.y;
    }
    return komyo_sample_sh9(d) * max(u_light_meta.y, 0.5);
}";

/// Sampler-free fallback for `#pragma komyo_shadow` when a shader already consumes all
/// available `MAX_TEXTURE_IMAGE_UNITS` on 16-unit mobile GPUs.
#[cfg(not(all(feature = "webgl", not(feature = "extras"))))]
const GLSL_PRAGMA_SHADOW_OFF: &str = r"float komyo_shadow_factor(vec3 p) { return 1.0; }
float komyo_shadow_factor_biased(vec3 p, vec3 n) { return 1.0; }";

/// Sampler-free UBO-only specular IBL fallback appended after `GLSL_PRAGMA_IBL_SH9`.
#[cfg(not(all(feature = "webgl", not(feature = "extras"))))]
const GLSL_PRAGMA_IBL_FALLBACK: &str = r"vec3 komyo_sample_ibl(vec3 dir, float rough) {
    return komyo_sample_sh9(dir) * max(u_light_meta.y, 0.5);
}";

#[cfg(not(all(feature = "webgl", not(feature = "extras"))))]
/// Sparse GPU morph target helper injected for `#pragma komyo_morph` (supports up to 256 targets,
/// 32 active simultaneous blendshapes packed into `u_morph_pairs[16]`).
const GLSL_PRAGMA_MORPH_ON: &str = r"uniform highp sampler2D u_morph_tex;
uniform vec4 u_morph_pairs[16];
uniform ivec4 u_morph_info;
void komyo_apply_morph(inout vec3 pos, inout vec3 norm) {
    int vcount = u_morph_info.x;
    int active_n = u_morph_info.y;
    int has_norm = u_morph_info.z;
    int stride = has_norm > 0 ? 2 : 1;
    for (int p = 0; p < 32; p++) {
        if (p >= active_n) { break; }
        vec4 pair = u_morph_pairs[p >> 1];
        int tid = int((p & 1) == 0 ? pair.x : pair.z);
        float w = (p & 1) == 0 ? pair.y : pair.w;
        int idx = (tid * vcount + gl_VertexID) * stride;
        pos += texelFetch(u_morph_tex, ivec2(idx & 1023, idx >> 10), 0).xyz * w;
        if (has_norm > 0) {
            int nidx = idx + 1;
            norm += texelFetch(u_morph_tex, ivec2(nidx & 1023, nidx >> 10), 0).xyz * w;
        }
    }
}";

#[cfg(not(all(feature = "webgl", not(feature = "extras"))))]
const GLSL_PRAGMA_MORPH_OFF: &str = r"void komyo_apply_morph(inout vec3 pos, inout vec3 norm) {}";

#[inline(never)]
fn concat_strs(parts: &[&str]) -> String {
    let cap: usize = parts.iter().map(|p| p.len()).sum();
    let mut out = String::with_capacity(cap);
    for p in parts {
        out.push_str(p);
    }
    out
}

impl RawShaderDesc {
    /// Returns `true` when this descriptor synthesizes vertex and/or fragment shaders from
    /// `base_material` + `hooks`.
    #[must_use]
    pub const fn uses_hook_synthesis(&self) -> bool {
        self.base_material.is_some() || self.hooks.is_some()
    }

    /// Validate shader source presence, uniform finiteness, texture binding count,
    /// custom attribute bounds, and optional `base_material` / `hooks`.
    ///
    /// # Errors
    /// Rejects empty GLSL sources (unless hook-synthesized), unknown `base_material`,
    /// excessive sizes, non-finite uniforms, or invalid names.
    pub fn validate(&self) -> Result<()> {
        if let Some(base) = &self.base_material {
            ensure!(
                matches!(base.as_str(), "pbr" | "mtoon"),
                "unsupported base_material (expected 'pbr' or 'mtoon')"
            );
        }
        if let Some(hooks) = &self.hooks {
            hooks.validate()?;
        }
        let synth = self.uses_hook_synthesis();
        if !synth {
            ensure!(
                !self.glsl_vs.trim().is_empty(),
                "raw shader glsl_vs is empty"
            );
            ensure!(
                !self.glsl_fs.trim().is_empty(),
                "raw shader glsl_fs is empty"
            );
        }
        ensure!(
            self.glsl_vs.len() <= 262_144 && self.glsl_fs.len() <= 262_144,
            "raw shader GLSL source exceeds 256 KiB limit"
        );
        if let Some(wgsl) = &self.wgsl {
            ensure!(!wgsl.trim().is_empty(), "raw shader wgsl is empty");
            ensure!(
                wgsl.len() <= 262_144,
                "raw shader WGSL source exceeds 256 KiB limit"
            );
        }
        ensure!(
            self.textures.len() <= MAX_RAW_SHADER_TEXTURES,
            "raw shader exceeds maximum texture bindings"
        );
        ensure!(
            self.custom_attrs.len() <= MAX_CUSTOM_VERTEX_ATTRS,
            "raw shader exceeds maximum custom vertex attributes"
        );
        for (name, val) in &self.uniforms {
            ensure!(
                !name.is_empty() && name.len() <= 64,
                "invalid raw shader uniform name"
            );
            val.validate()?;
        }
        for name in self.textures.keys() {
            ensure!(
                !name.is_empty() && name.len() <= 64,
                "invalid raw shader texture uniform name"
            );
        }
        for attr in &self.custom_attrs {
            ensure!(
                !attr.is_empty() && attr.len() <= 64,
                "invalid raw shader custom attribute name"
            );
        }
        Ok(())
    }

    /// Effective vertex GLSL source (explicit `glsl_vs` when provided, else hook-synthesized).
    #[must_use]
    pub fn effective_glsl_vs(&self) -> Cow<'_, str> {
        if !self.glsl_vs.trim().is_empty() {
            return Cow::Borrowed(&self.glsl_vs);
        }
        let h = self.hooks.as_ref();
        let v_pars = h.map_or("", |x| x.vertex_pars.as_str());
        let v_xform = h.map_or("", |x| x.vertex_transform.as_str());
        Cow::Owned(concat_strs(&[
            "#version 300 es\n#pragma komyo_frame\n#pragma komyo_lights\n#pragma komyo_skin\n#pragma komyo_morph\n#pragma komyo_custom_attrs\nuniform float u_time;out vec3 v_world_pos;out vec3 v_world_normal;out vec2 v_uv;out vec4 v_color;\n",
            v_pars,
            "\nvoid main(){vec3 pos=a_pos;vec3 norm=a_normal;komyo_apply_morph(pos, norm);mat4 sm=komyo_skin_matrix();vec4 lp=sm*vec4(pos,1.0);vec3 ln=mat3(sm)*norm;mat4 mm=komyo_model_matrix();vec3 world_pos=(mm*lp).xyz;vec3 n_raw=komyo_normal_matrix()*ln;vec3 world_normal=dot(n_raw,n_raw)>1e-10?normalize(n_raw):vec3(0.0,1.0,0.0);vec2 uv=a_uv;vec4 vcolor=a_color;\n",
            v_xform,
            "\nv_world_pos=world_pos;v_world_normal=world_normal;v_uv=uv;v_color=vcolor;gl_Position=u_vp*vec4(world_pos,1.0);}\n",
        ]))
    }

    /// Effective fragment GLSL source (explicit `glsl_fs` when provided, else hook-synthesized
    /// PBR or `MToon` template with CSM shadows, SH9/PMREM IBL, and user hooks).
    #[must_use]
    pub fn effective_glsl_fs(&self) -> Cow<'_, str> {
        if !self.glsl_fs.trim().is_empty() {
            return Cow::Borrowed(&self.glsl_fs);
        }
        let is_mtoon = self.base_material.as_deref() == Some("mtoon");
        let h = self.hooks.as_ref();
        let f_pars = h.map_or("", |x| x.fragment_pars.as_str());
        let f_surf = h.map_or("", |x| x.fragment_surface.as_str());
        let f_light = h.map_or("", |x| x.fragment_lighting.as_str());
        let f_out = h.map_or("", |x| x.fragment_output.as_str());
        let lighting_body = if is_mtoon {
            "vec3 shade_col=u_custom_p0.rgb*albedo;float shift=u_stylized.y;float toony=clamp(u_stylized.z,0.0,1.0);float feather=max((1.0-toony)*0.5,0.001);float nl=dot(N,L);float ramp=clamp((nl+shift+feather)/(2.0*feather),0.0,1.0);vec3 direct=mix(shade_col,albedo,ramp*shadow)*sun_rad;vec3 gi=komyo_sample_sh9(N)*shade_col;float rim_pow=max(u_custom_p0.w,0.001);float rim_dot=clamp(1.0-nv+u_custom_p1.w,0.0,1.0);vec3 rim=rim_dot>1e-5?(u_custom_p1.rgb*pow(rim_dot,rim_pow)):vec3(0.0);vec3 lit=direct+gi+rim+emissive;"
        } else {
            "vec3 f0=mix(vec3(0.04),albedo,metallic);vec3 diff_albedo=albedo*(1.0-metallic);float nl=max(dot(N,L),0.0);vec3 H=normalize(V+L);float nh=max(dot(N,H),0.0);float vh=max(dot(V,H),0.0);float a=roughness*roughness;float a2=a*a;float denom=nh*nh*(a2-1.0)+1.0;float D=a2/(3.14159265*denom*denom+1e-6);float k=(roughness+1.0)*(roughness+1.0)*0.125;float vis=0.25/(mix(nl,1.0,k)*mix(nv,1.0,k)+1e-5);float ovh=1.0-vh;vec3 F=f0+(1.0-f0)*(ovh*ovh*ovh*ovh*ovh);vec3 direct=((diff_albedo*(1.0-F)/3.14159265)+D*vis*F)*(nl*shadow*sun_rad);vec3 R=reflect(-V,N);vec3 ibl_diff=komyo_sample_sh9(N)*diff_albedo;vec3 ibl_spec=komyo_sample_ibl(R,roughness)*(f0+(max(vec3(1.0-roughness),f0)-f0)*pow(1.0-nv,5.0));vec3 lit=direct+ibl_diff+ibl_spec+emissive;"
        };
        Cow::Owned(concat_strs(&[
            "#version 300 es\nprecision highp float;\n#pragma komyo_frame\n#pragma komyo_lights\n#pragma komyo_shadow\n#pragma komyo_ibl\nlayout(std140) uniform MaterialBlock{vec4 u_base;vec4 u_emission;vec4 u_options_m;vec4 u_flags;vec4 u_uv_rows[8];vec4 u_phys0;vec4 u_phys1;vec4 u_phys2;vec4 u_occ_uv[2];vec4 u_phys3;vec4 u_phys4;vec4 u_phys5;vec4 u_stylized;vec4 u_custom_p0;vec4 u_custom_p1;};uniform float u_time;in vec3 v_world_pos;in vec3 v_world_normal;in vec2 v_uv;in vec4 v_color;out vec4 o_col;\n",
            f_pars,
            "\nvoid main(){vec3 albedo=u_base.rgb*v_color.rgb;float alpha=u_base.a*v_color.a;vec3 normal=normalize(v_world_normal);float metallic=clamp(u_options_m.x,0.0,1.0);float roughness=clamp(u_options_m.y,0.04,1.0);vec3 emissive=u_emission.rgb;\n",
            f_surf,
            "\nif(u_options_m.z>0.0&&alpha<u_options_m.z){discard;}vec3 N=normalize(normal);if(!gl_FrontFacing){N=-N;}vec3 V=normalize(u_eye.xyz-v_world_pos);float nv=max(dot(N,V),1e-4);vec3 L=normalize(dot(u_sun.xyz,u_sun.xyz)>1e-6?u_sun.xyz:u_sun_dir.xyz);float sun_rad=max(u_sun.w,1.0);float shadow=komyo_shadow_factor_biased(v_world_pos,N);\n",
            lighting_body,
            "\n",
            f_light,
            "\nvec4 out_color=vec4(lit,alpha);\n",
            f_out,
            "\no_col=out_color;}\n",
        ]))
    }

    /// Returns `true` when the fragment shader requests `#pragma komyo_shadow` or binds
    /// [`TextureBindingSource::EngineShadowMap`].
    #[must_use]
    pub fn uses_engine_shadow(&self) -> bool {
        self.uses_hook_synthesis()
            || self.glsl_fs.contains("#pragma komyo_shadow")
            || self.glsl_fs.contains("u_komyo_shadow_map")
            || self
                .textures
                .values()
                .any(|s| matches!(s, TextureBindingSource::EngineShadowMap))
    }

    /// Returns `true` when the fragment shader requests `#pragma komyo_ibl` or binds
    /// [`TextureBindingSource::EngineEnvIbl`].
    #[must_use]
    pub fn uses_engine_ibl(&self) -> bool {
        self.uses_hook_synthesis()
            || self.glsl_fs.contains("#pragma komyo_ibl")
            || self.glsl_fs.contains("u_komyo_env_map")
            || self
                .textures
                .values()
                .any(|s| matches!(s, TextureBindingSource::EngineEnvIbl))
    }

    /// Compute a deterministic 64-bit FNV-1a cache hash over the shader sources & layout.
    #[must_use]
    pub fn source_hash(&self) -> u64 {
        let mut h = 0xcbf2_9ce4_8422_2325_u64;
        let mix = |h: &mut u64, bytes: &[u8]| {
            for &b in bytes {
                *h ^= u64::from(b);
                *h = h.wrapping_mul(0x0100_0000_01b3);
            }
            *h ^= 0xff;
            *h = h.wrapping_mul(0x0100_0000_01b3);
        };
        mix(&mut h, self.glsl_vs.as_bytes());
        mix(&mut h, self.glsl_fs.as_bytes());
        if let Some(wgsl) = &self.wgsl {
            mix(&mut h, wgsl.as_bytes());
        }
        if let Some(base) = &self.base_material {
            mix(&mut h, base.as_bytes());
        }
        if let Some(hooks) = &self.hooks {
            mix(&mut h, hooks.vertex_pars.as_bytes());
            mix(&mut h, hooks.vertex_transform.as_bytes());
            mix(&mut h, hooks.fragment_pars.as_bytes());
            mix(&mut h, hooks.fragment_surface.as_bytes());
            mix(&mut h, hooks.fragment_lighting.as_bytes());
            mix(&mut h, hooks.fragment_output.as_bytes());
        }
        for attr in &self.custom_attrs {
            mix(&mut h, attr.as_bytes());
        }
        mix(
            &mut h,
            &[
                u8::from(self.supports_skinning),
                u8::from(self.supports_morph),
            ],
        );
        h
    }

    /// Expand optional `#pragma komyo_*` directives in the vertex shader while
    /// preserving raw `#version 300 es` headers untouched.
    #[must_use]
    pub fn preprocess_glsl_vs(&self, skinned: bool) -> String {
        self.preprocess_glsl_vs_with_morph(skinned, self.supports_morph)
    }

    /// Expand optional `#pragma komyo_*` directives in the vertex shader with explicit
    /// skinning and sparse GPU morph target toggles.
    #[must_use]
    pub fn preprocess_glsl_vs_with_morph(&self, skinned: bool, morphed: bool) -> String {
        let src = self.effective_glsl_vs();
        let mut out = src.replace("#pragma komyo_frame", GLSL_PRAGMA_FRAME_VS);
        out = out.replace("#pragma komyo_lights", GLSL_PRAGMA_LIGHTS);
        out = out.replace(
            "#pragma komyo_skin",
            if skinned {
                GLSL_PRAGMA_SKIN_ON
            } else {
                GLSL_PRAGMA_SKIN_OFF
            },
        );
        out = out.replace(
            "#pragma komyo_morph",
            if morphed {
                GLSL_PRAGMA_MORPH_ON
            } else {
                GLSL_PRAGMA_MORPH_OFF
            },
        );
        out = out.replace(
            "#pragma komyo_custom_attrs",
            if skinned {
                GLSL_PRAGMA_CUSTOM_ATTRS_SKINNED
            } else {
                GLSL_PRAGMA_CUSTOM_ATTRS_STATIC
            },
        );
        out
    }

    /// Count user-declared `uniform sampler*` bindings in the fragment shader (stripping `//` and
    /// `/* */` comments, skipping `#...` lines and function params, and counting comma lists and
    /// `[N]` arrays) so 16-unit mobile GPUs accurately budget user textures alongside shadows/IBL.
    #[inline(never)]
    #[must_use]
    pub fn declared_fs_user_samplers(&self) -> usize {
        let src = self.effective_glsl_fs();
        count_fs_uniform_samplers(src.as_bytes()).max(self.textures.len())
    }

    /// Compute `(allow_shadow_sampler, allow_ibl_sampler)` given hardware `max_texture_units` so
    /// shadows stay active on 16-unit mobile GPUs whenever `user_units < max_texture_units`, and
    /// user textures are never silently starved.
    #[must_use]
    pub fn engine_sampler_budget(&self, max_texture_units: u32) -> (bool, bool) {
        let user_units = u32::try_from(self.declared_fs_user_samplers()).unwrap_or(u32::MAX);
        let remaining = max_texture_units.saturating_sub(user_units);
        let wants_shadow = self.uses_engine_shadow();
        let allow_shadow = !wants_shadow || remaining >= 1;
        let used_by_shadow = u32::from(wants_shadow && allow_shadow);
        let allow_ibl = !self.uses_engine_ibl() || remaining > used_by_shadow;
        (allow_shadow, allow_ibl)
    }

    /// Expand optional `#pragma komyo_*` directives in the fragment shader.
    #[must_use]
    pub fn preprocess_glsl_fs(&self) -> String {
        self.preprocess_glsl_fs_with_budget(true, true)
    }

    /// Expand optional `#pragma komyo_*` directives in the fragment shader, degrading engine
    /// shadow/IBL samplers to UBO-only fallbacks when `allow_*_sampler` is `false`.
    #[must_use]
    pub fn preprocess_glsl_fs_with_budget(
        &self,
        allow_shadow_sampler: bool,
        allow_ibl_sampler: bool,
    ) -> String {
        let src = self.effective_glsl_fs();
        let mut out = src.replace("#pragma komyo_frame", GLSL_PRAGMA_FRAME_FS);
        out = out.replace("#pragma komyo_lights", GLSL_PRAGMA_LIGHTS);
        out = out.replace(
            "#pragma komyo_shadow",
            if allow_shadow_sampler {
                GLSL_PRAGMA_SHADOW
            } else {
                GLSL_PRAGMA_SHADOW_OFF
            },
        );
        if out.contains("#pragma komyo_ibl") {
            let ibl = concat_strs(&[
                GLSL_PRAGMA_IBL_SH9,
                "\n",
                if allow_ibl_sampler {
                    GLSL_PRAGMA_IBL_TEX
                } else {
                    GLSL_PRAGMA_IBL_FALLBACK
                },
            ]);
            out = out.replace("#pragma komyo_ibl", &ibl);
        }
        out
    }
}

#[allow(clippy::too_many_lines)]
fn count_fs_uniform_samplers(bytes: &[u8]) -> usize {
    let len = bytes.len();
    let mut pos = 0usize;
    let mut paren = 0u32;
    let mut brace = 0u32;
    let mut state = 0u8; // 0: start, 1: saw uniform, 2: saw sampler, 3: ignore until ';'
    let mut cur_arr = 1usize;
    let mut total = 0usize;
    while pos < len {
        let ch = bytes[pos];
        if ch == b'/' && pos + 1 < len && bytes[pos + 1] == b'/' {
            pos += 2;
            while pos < len && bytes[pos] != b'\n' {
                pos += 1;
            }
            continue;
        }
        if ch == b'/' && pos + 1 < len && bytes[pos + 1] == b'*' {
            pos += 2;
            while pos + 1 < len && !(bytes[pos] == b'*' && bytes[pos + 1] == b'/') {
                pos += 1;
            }
            pos = (pos + 2).min(len);
            continue;
        }
        if ch == b'#' && paren == 0 && brace == 0 {
            while pos < len && bytes[pos] != b'\n' {
                pos += 1;
            }
            continue;
        }
        match ch {
            b'(' => {
                paren += 1;
                pos += 1;
            }
            b')' => {
                paren = paren.saturating_sub(1);
                pos += 1;
            }
            b'{' => {
                brace += 1;
                state = 0;
                pos += 1;
            }
            b'}' => {
                brace = brace.saturating_sub(1);
                state = 0;
                pos += 1;
            }
            b';' if paren == 0 && brace == 0 => {
                if state == 2 {
                    total += cur_arr;
                }
                state = 0;
                cur_arr = 1;
                pos += 1;
            }
            b',' if paren == 0 && brace == 0 && state == 2 => {
                total += cur_arr;
                cur_arr = 1;
                pos += 1;
            }
            b'[' if paren == 0 && brace == 0 && state == 2 => {
                pos += 1;
                let mut val = 0usize;
                let mut digits = false;
                while pos < len && bytes[pos] != b']' {
                    if bytes[pos].is_ascii_digit() {
                        val = val * 10 + usize::from(bytes[pos] - b'0');
                        digits = true;
                    }
                    pos += 1;
                }
                if digits && val > 0 {
                    cur_arr = val;
                }
                if pos < len {
                    pos += 1;
                }
            }
            _ if paren == 0 && brace == 0 && (ch.is_ascii_alphabetic() || ch == b'_') => {
                let start = pos;
                while pos < len && (bytes[pos].is_ascii_alphanumeric() || bytes[pos] == b'_') {
                    pos += 1;
                }
                let tok = &bytes[start..pos];
                if state == 0 && tok == b"uniform" {
                    state = 1;
                } else if state == 1 {
                    if tok.starts_with(b"sampler")
                        || tok.starts_with(b"isampler")
                        || tok.starts_with(b"usampler")
                    {
                        state = 2;
                        cur_arr = 1;
                    } else if !matches!(tok, b"lowp" | b"mediump" | b"highp" | b"layout") {
                        state = 3;
                    }
                }
            }
            _ => pos += 1,
        }
    }
    total
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeMap;

    #[test]
    fn raw_shader_validation_and_pragma_expansion() {
        let mut desc = RawShaderDesc {
            name: "cel_outline".into(),
            glsl_vs: "#version 300 es\n#pragma komyo_frame\n#pragma komyo_skin\n#pragma komyo_custom_attrs\nvoid main(){ gl_Position = u_vp * komyo_model_matrix() * komyo_skin_matrix() * vec4(a_pos, 1.0); }".into(),
            glsl_fs: "#version 300 es\nprecision highp float;\n#pragma komyo_frame\n#pragma komyo_lights\n#pragma komyo_shadow\n#pragma komyo_ibl\nuniform vec3 u_tint;\nout vec4 o_col;\nvoid main(){ vec3 dx = dFdx(u_tint); float sh = komyo_shadow_factor(vec3(0.0)); vec3 env = komyo_sample_sh9(vec3(0.0,1.0,0.0)); o_col = vec4((u_tint + dx) * sh + env * 0.1, 1.0); }".into(),
            wgsl: None,
            base_material: None,
            hooks: None,
            uniforms: BTreeMap::from([
                ("u_tint".into(), UniformValue::Vec3([1.0, 0.4, 0.2])),
                ("u_steps".into(), UniformValue::Int(2)),
            ]),
            textures: BTreeMap::from([
                ("u_lut".into(), TextureBindingSource::Scene3D(0)),
                ("u_depth".into(), TextureBindingSource::SceneDepth),
                ("u_shadow".into(), TextureBindingSource::EngineShadowMap),
                ("u_ibl".into(), TextureBindingSource::EngineEnvIbl),
            ]),
            custom_attrs: vec![
                "aInkHeadWeight".into(),
                "aOutlineWidth".into(),
                "aDecalMeta".into(),
                "aDecalTint".into(),
            ],
            supports_skinning: true,
            supports_morph: false,
        };
        desc.validate().unwrap();
        assert!(desc.uses_engine_shadow());
        assert!(desc.uses_engine_ibl());
        let vs_skin = desc.preprocess_glsl_vs(true);
        assert!(vs_skin.contains("a_joints"));
        assert!(vs_skin.contains("a_custom0"));
        assert!(vs_skin.contains("const vec4 a_custom3"));
        assert!(vs_skin.contains("FrameBlock"));
        let vs_static = desc.preprocess_glsl_vs(false);
        assert!(!vs_static.contains("a_joints"));
        assert!(vs_static.contains("layout(location = 11) in vec4 a_custom3;"));
        assert!(vs_static.contains("return mat4(1.0)"));
        let fs = desc.preprocess_glsl_fs();
        assert!(fs.contains("FrameBlock"));
        assert!(fs.contains("u_komyo_shadow_map"));
        assert!(fs.contains("u_komyo_env_map"));
        assert!(fs.contains("dFdx"));

        // 16-sampler Shibuya shader passes validation; 17 fails.
        let mut tex16 = BTreeMap::new();
        for i in 0..16 {
            tex16.insert(format!("u_atlas_{i:02}"), TextureBindingSource::Scene2D(i));
        }
        desc.textures = tex16;
        desc.validate().unwrap();
        desc.textures
            .insert("u_atlas_16".into(), TextureBindingSource::Scene2D(16));
        assert!(desc.validate().is_err());
        desc.textures.remove("u_atlas_16");

        // Reject NaN uniform
        desc.uniforms
            .insert("u_bad".into(), UniformValue::Float(f32::NAN));
        assert!(desc.validate().is_err());
    }

    #[test]
    fn shader_hooks_synthesize_pbr_and_mtoon_glsl() {
        let desc = RawShaderDesc {
            name: "anime_ink_hook".into(),
            base_material: Some("mtoon".into()),
            hooks: Some(ShaderHooks {
                fragment_pars: "uniform float u_wetness;".into(),
                fragment_surface: "roughness *= mix(1.0, 0.25, u_wetness);".into(),
                fragment_lighting: "lit *= 1.05;".into(),
                ..ShaderHooks::default()
            }),
            uniforms: BTreeMap::from([("u_wetness".into(), UniformValue::Float(0.6))]),
            supports_skinning: true,
            supports_morph: true,
            ..RawShaderDesc::default()
        };
        desc.validate().unwrap();
        let vs = desc.preprocess_glsl_vs_with_morph(true, true);
        assert!(vs.contains("komyo_apply_morph(pos, norm)"));
        assert!(vs.contains("komyo_skin_matrix()"));
        let fs = desc.preprocess_glsl_fs();
        assert!(fs.contains("uniform float u_wetness;"));
        assert!(fs.contains("u_komyo_shadow_map"));
        assert!(fs.contains("u_komyo_env_map"));
        assert!(fs.contains("shade_col"));

        // Unknown base_material rejected
        let bad = RawShaderDesc {
            base_material: Some("lambert".into()),
            ..RawShaderDesc::default()
        };
        assert!(bad.validate().is_err());
    }

    #[test]
    fn mobile_16_unit_sampler_budget_preserves_all_16_user_samplers() {
        let mut fs = String::from(
            "#version 300 es\nprecision highp float;\n#pragma komyo_frame\n#pragma komyo_shadow\n#pragma komyo_ibl\n",
        );
        let mut textures = BTreeMap::new();
        for i in 0..16 {
            use std::fmt::Write as _;
            let _ = writeln!(fs, "uniform sampler2D u_tex{i};");
            textures.insert(format!("u_tex{i}"), TextureBindingSource::Scene2D(i));
        }
        fs.push_str("out vec4 o_col; void main(){ o_col = vec4(komyo_shadow_factor(vec3(0.0)), komyo_ibl_diffuse(vec3(0.0,1.0,0.0))); }\n");
        let desc = RawShaderDesc {
            name: "shibuya_16".into(),
            glsl_vs: "#version 300 es\nvoid main(){gl_Position=vec4(0.0);}".into(),
            glsl_fs: fs,
            textures,
            ..RawShaderDesc::default()
        };
        desc.validate().unwrap();
        assert_eq!(desc.declared_fs_user_samplers(), 16);
        assert_eq!(desc.engine_sampler_budget(16), (false, false));
        assert_eq!(desc.engine_sampler_budget(17), (true, false));
        assert_eq!(desc.engine_sampler_budget(32), (true, true));
        let fs_mobile = desc.preprocess_glsl_fs_with_budget(false, false);
        assert!(!fs_mobile.contains("u_komyo_shadow_map"));
        assert!(!fs_mobile.contains("u_komyo_env_map"));
        assert!(fs_mobile.contains("komyo_shadow_factor"));
        assert!(fs_mobile.contains("komyo_ibl_diffuse"));
    }

    #[test]
    fn sampler_counter_ignores_comments_and_helper_params_and_handles_lists_and_arrays() {
        let fs = r"#version 300 es
precision highp float;
// uniform sampler2D fake_line_comment;
/* uniform sampler2D fake_block_comment;
   sampler3D fake_inside_block; */
#pragma komyo_shadow
uniform highp sampler2D featureMap;
uniform sampler2D rooms, relief, facades;
uniform sampler2D layers[3];
vec3 quadrant(sampler2D source, vec2 uv) { return texture(source, uv).rgb; }
vec4 sampleLettering(sampler2D sheet, vec2 uv) { return texture(sheet, uv); }
out vec4 o_col;
void main() { o_col = vec4(quadrant(rooms, vec2(0.5)), 1.0); }
";
        let desc = RawShaderDesc {
            name: "city_art_style".into(),
            glsl_vs: "#version 300 es\nvoid main(){gl_Position=vec4(0.0);}".into(),
            glsl_fs: fs.into(),
            ..RawShaderDesc::default()
        };
        // 1 (featureMap) + 3 (rooms, relief, facades) + 3 (layers[3]) = 7 (NOT 11!)
        assert_eq!(desc.declared_fs_user_samplers(), 7);
        assert_eq!(desc.engine_sampler_budget(16), (true, true));
    }
}
