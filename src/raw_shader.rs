//! Unrestricted raw programmable shader descriptors (`GLSL 300 es` + `WGSL`)
//! for custom stylized, NPR, anime, post-FX, and depth/shadow rendering.
//!
//! Pure GPU-independent data layer: validates uniforms, texture bindings, custom
//! vertex attributes, and deterministically expands optional `#pragma komyo_*`
//! helper directives while allowing raw standalone `#version 300 es` / WGSL code.

use anyhow::{Result, ensure};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

/// Maximum number of raw shader slots (`0..128`), matching [`crate::MAX_CUSTOM_SHADERS`].
pub const MAX_RAW_SHADERS: usize = 128;

/// Maximum custom per-vertex `vec4` attribute streams bound alongside standard
/// vertex & skinning attributes (`location = 13, 14, 15`, WebGL 2 spec safe).
pub const MAX_CUSTOM_VERTEX_ATTRS: usize = 3;

/// Maximum user texture bindings per raw shader program.
pub const MAX_RAW_SHADER_TEXTURES: usize = 8;

/// Typed custom uniform value passed to a raw GLSL/WGSL shader program.
#[derive(Clone, Debug, PartialEq, Serialize)]
#[serde(tag = "type", content = "value", rename_all = "snake_case")]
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

enum UniformPayload {
    NumF(f32),
    NumI(i32),
    Floats(Vec<f32>),
    Vec4s(Vec<[f32; 4]>),
}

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

impl<'de> Deserialize<'de> for UniformValue {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        #[derive(Deserialize)]
        struct Wire {
            #[serde(rename = "type")]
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

/// Source bound to a named `sampler2D` or `sampler3D` uniform in a [`RawShaderDesc`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize)]
#[serde(tag = "kind", content = "index", rename_all = "snake_case")]
pub enum TextureBindingSource {
    /// Scene 2D texture at `scene.textures[index]`.
    Scene2D(usize),
    /// Scene 3D texture (`Data3DTexture`) at `scene.textures_3d[index]`.
    Scene3D(usize),
    /// User-defined render target color attachment at `render_targets[index]`.
    RenderTargetColor(usize),
    /// User-defined render target depth attachment at `render_targets[index]`.
    RenderTargetDepth(usize),
    /// Live opaque scene color snapshot (refraction / screen-space read).
    SceneColor,
    /// Live resolved scene depth buffer (`texture2D` depth sample).
    SceneDepth,
}

impl<'de> Deserialize<'de> for TextureBindingSource {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        #[derive(Deserialize)]
        struct Wire {
            kind: String,
            index: Option<usize>,
        }
        let wire = Wire::deserialize(deserializer)?;
        let req = |opt: Option<usize>| opt.ok_or_else(|| serde::de::Error::missing_field("index"));
        match wire.kind.as_str() {
            "scene2_d" => Ok(Self::Scene2D(req(wire.index)?)),
            "scene3_d" => Ok(Self::Scene3D(req(wire.index)?)),
            "render_target_color" => Ok(Self::RenderTargetColor(req(wire.index)?)),
            "render_target_depth" => Ok(Self::RenderTargetDepth(req(wire.index)?)),
            "scene_color" => Ok(Self::SceneColor),
            "scene_depth" => Ok(Self::SceneDepth),
            other => Err(serde::de::Error::custom(format!(
                "unknown texture binding kind '{other}'"
            ))),
        }
    }
}

/// Unrestricted programmable shader program descriptor (`GLSL 300 es` + optional `WGSL`).
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct RawShaderDesc {
    pub name: String,
    /// Raw `GLSL 300 es` vertex shader source (supports `#pragma komyo_frame`,
    /// `#pragma komyo_lights`, `#pragma komyo_skin`, `#pragma komyo_morph`).
    pub glsl_vs: String,
    /// Raw `GLSL 300 es` fragment shader source (`dFdx`/`dFdy`/`fwidth`/`textureGrad`
    /// and arbitrary uniforms/samplers permitted).
    pub glsl_fs: String,
    /// Optional raw `WGSL` module for native WebGPU execution.
    pub wgsl: Option<String>,
    /// Initial named custom uniforms (`u_name -> UniformValue`).
    pub uniforms: BTreeMap<String, UniformValue>,
    /// Named `sampler2D` / `sampler3D` texture bindings.
    pub textures: BTreeMap<String, TextureBindingSource>,
    /// Ordered custom vertex attribute names mapped to locations `13, 14, 15`.
    pub custom_attrs: Vec<String>,
    /// When `true`, bind `a_joints` (11) & `a_weights` (12) + `u_bone_tex` automatically.
    pub supports_skinning: bool,
    /// When `true`, bind `u_morph_tex` + morph uniforms automatically.
    pub supports_morph: bool,
}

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

/// Standard `FrameBlock` UBO injected for `#pragma komyo_frame` in fragment shaders.
const GLSL_PRAGMA_FRAME_FS: &str = r"layout(std140) uniform FrameBlock {
    mat4 u_vp;
    mat4 u_light_vp;
    vec4 u_eye;
    vec4 u_sun;
    vec4 u_options;
};";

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
    return komyo_bone_mat(a_joints.x) * a_weights.x
         + komyo_bone_mat(a_joints.y) * a_weights.y
         + komyo_bone_mat(a_joints.z) * a_weights.z
         + komyo_bone_mat(a_joints.w) * a_weights.w;
}";

const GLSL_PRAGMA_SKIN_OFF: &str = r"mat4 komyo_skin_matrix() { return mat4(1.0); }";

/// Custom vertex attribute bindings injected for `#pragma komyo_custom_attrs`.
const GLSL_PRAGMA_CUSTOM_ATTRS: &str = r"layout(location = 13) in vec4 a_custom0;
layout(location = 14) in vec4 a_custom1;
layout(location = 15) in vec4 a_custom2;";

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

const GLSL_PRAGMA_MORPH_OFF: &str = r"void komyo_apply_morph(inout vec3 pos, inout vec3 norm) {}";

impl RawShaderDesc {
    /// Validate shader source presence, uniform finiteness, texture binding count,
    /// and custom attribute bounds.
    ///
    /// # Errors
    /// Rejects empty GLSL sources, excessive sizes, non-finite uniforms, or invalid names.
    pub fn validate(&self) -> Result<()> {
        ensure!(
            !self.glsl_vs.trim().is_empty(),
            "raw shader glsl_vs is empty"
        );
        ensure!(
            !self.glsl_fs.trim().is_empty(),
            "raw shader glsl_fs is empty"
        );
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
            "raw shader exceeds {MAX_RAW_SHADER_TEXTURES} texture bindings"
        );
        ensure!(
            self.custom_attrs.len() <= MAX_CUSTOM_VERTEX_ATTRS,
            "raw shader exceeds {MAX_CUSTOM_VERTEX_ATTRS} custom vertex attributes"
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
        let mut out = self
            .glsl_vs
            .replace("#pragma komyo_frame", GLSL_PRAGMA_FRAME_VS);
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
        out = out.replace("#pragma komyo_custom_attrs", GLSL_PRAGMA_CUSTOM_ATTRS);
        out
    }

    /// Expand optional `#pragma komyo_*` directives in the fragment shader.
    #[must_use]
    pub fn preprocess_glsl_fs(&self) -> String {
        let mut out = self
            .glsl_fs
            .replace("#pragma komyo_frame", GLSL_PRAGMA_FRAME_FS);
        out = out.replace("#pragma komyo_lights", GLSL_PRAGMA_LIGHTS);
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn raw_shader_validation_and_pragma_expansion() {
        let mut desc = RawShaderDesc {
            name: "cel_outline".into(),
            glsl_vs: "#version 300 es\n#pragma komyo_frame\n#pragma komyo_skin\n#pragma komyo_custom_attrs\nvoid main(){ gl_Position = u_vp * komyo_model_matrix() * komyo_skin_matrix() * vec4(a_pos, 1.0); }".into(),
            glsl_fs: "#version 300 es\nprecision highp float;\n#pragma komyo_frame\nuniform vec3 u_tint;\nout vec4 o_col;\nvoid main(){ vec3 dx = dFdx(u_tint); o_col = vec4(u_tint + dx, 1.0); }".into(),
            wgsl: None,
            uniforms: BTreeMap::from([
                ("u_tint".into(), UniformValue::Vec3([1.0, 0.4, 0.2])),
                ("u_steps".into(), UniformValue::Int(2)),
            ]),
            textures: BTreeMap::from([
                ("u_lut".into(), TextureBindingSource::Scene3D(0)),
                ("u_depth".into(), TextureBindingSource::SceneDepth),
            ]),
            custom_attrs: vec!["aInkHeadWeight".into(), "aOutlineWidth".into()],
            supports_skinning: true,
            supports_morph: false,
        };
        desc.validate().unwrap();
        let vs_skin = desc.preprocess_glsl_vs(true);
        assert!(vs_skin.contains("a_joints"));
        assert!(vs_skin.contains("a_custom0"));
        assert!(vs_skin.contains("FrameBlock"));
        let vs_static = desc.preprocess_glsl_vs(false);
        assert!(!vs_static.contains("a_joints"));
        assert!(vs_static.contains("return mat4(1.0)"));
        let fs = desc.preprocess_glsl_fs();
        assert!(fs.contains("FrameBlock"));
        assert!(fs.contains("dFdx"));

        // Reject NaN uniform
        desc.uniforms
            .insert("u_bad".into(), UniformValue::Float(f32::NAN));
        assert!(desc.validate().is_err());
    }
}
