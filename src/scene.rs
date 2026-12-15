#![cfg_attr(
    all(
        feature = "assets-worker",
        not(feature = "full"),
        not(feature = "webgl")
    ),
    allow(dead_code)
)]
use anyhow::Result;
use bytemuck::{Pod, Zeroable};
use glam::{Mat4, Vec3};
#[cfg(feature = "serde-wire")]
use serde::{Deserialize, Serialize};

/// Maximum number of dynamic scene lights supported in [`EnvironmentConfig::lights`].
pub const MAX_SCENE_LIGHTS: usize = 128;

/// Maximum number of world clipping planes supported in [`EnvironmentConfig::clip_planes`].
pub const MAX_CLIP_PLANES: usize = 4;

/// Maximum number of compiled custom `KSL` or raw material shader slots (`0..1024`).
pub const MAX_CUSTOM_SHADERS: u32 = 1024;

/// Maximum number of GPU morph targets per geometry in [`MorphTargetData`].
pub const MAX_MORPH_TARGETS: usize = 256;

/// Maximum simultaneously active non-zero GPU morph targets packed into vertex uniforms per draw.
pub const MAX_ACTIVE_MORPH_TARGETS: usize = 32;

/// Number of `vec4` uniform slots storing sparse `(target_idx, weight)` pairs (`2` pairs per `vec4`).
pub const MORPH_PAIR_VEC4S: usize = MAX_ACTIVE_MORPH_TARGETS / 2;

/// Standard render layer bit for stylized/VRM characters (`1 << 11`), matching Bunny Brawl `CHAR_LAYER`.
pub const CHAR_LAYER: u32 = 1 << 11;

/// Standard render layer bit for VRM `firstPersonOnly` meshes (`1 << 12`).
pub const FIRST_PERSON_LAYER: u32 = 1 << 12;

/// Standard render layer bit for VRM `thirdPersonOnly` meshes such as headless-FP heads (`1 << 13`).
pub const THIRD_PERSON_LAYER: u32 = 1 << 13;

/// Horizontal tile count for screen-space light culling in [`TileLightGrid`].
pub const TILE_GRID_X: usize = 16;

/// Vertical tile count for screen-space light culling in [`TileLightGrid`].
pub const TILE_GRID_Y: usize = 12;

/// Built-in analytic IBL preset indices for [`EnvironmentConfig::ibl_preset`].
pub const IBL_STUDIO: u8 = 0;
pub const IBL_SKY: u8 = 1;
pub const IBL_SUNSET: u8 = 2;
pub const IBL_NIGHT: u8 = 3;

/// Built-in stylized shading mode indices for [`Material::stylized_mode`].
pub const STYLIZED_PBR: u8 = 0;
pub const STYLIZED_TOON: u8 = 1;
pub const STYLIZED_HOLOGRAM: u8 = 2;
pub const STYLIZED_WATER: u8 = 3;
pub const STYLIZED_DISSOLVE: u8 = 4;

/// Linear colors, right-handed coordinates, +Y up, counterclockwise front faces.
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
#[repr(C)]
pub struct Vertex {
    pub position: [f32; 3],
    pub normal: [f32; 3],
    pub uv: [f32; 2],
    pub color: [f32; 4],
}

/// Single colored vertex endpoint for native GPU line-list rendering (28 bytes).
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
#[repr(C)]
pub struct LineVertex {
    pub position: [f32; 3],
    pub color: [f32; 4],
}

/// Camera-facing textured billboard quad instance (48 bytes).
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
#[repr(C)]
pub struct SpriteInstance {
    /// World center `(x, y, z)` and uniform world size `w`.
    pub pos_size: [f32; 4],
    /// Linear RGBA tint multiplier.
    pub color: [f32; 4],
    /// Texture sub-rectangle `[u0, v0, u1, v1]`.
    pub uv_rect: [f32; 4],
}

/// Single colored point-cloud vertex for native GPU `GL_POINTS` rendering (32 bytes).
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
#[repr(C)]
pub struct PointVertex {
    /// World position `(x, y, z)` and point pixel size `w`.
    pub pos_size: [f32; 4],
    /// Linear RGBA color.
    pub color: [f32; 4],
}

/// Texel encoding format for 2D scene [`Texture`] entries (`DataTexture` support).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde-wire", derive(Serialize, Deserialize))]
#[cfg_attr(feature = "serde-wire", serde(rename_all = "snake_case"))]
pub enum TextureFormat2D {
    #[default]
    Rgba8,
    Rgba32f,
    Rgba16f,
    R8,
    Rg8,
}

impl TextureFormat2D {
    /// Byte stride per texel.
    #[must_use]
    pub const fn bytes_per_pixel(self) -> usize {
        match self {
            Self::R8 => 1,
            Self::Rg8 => 2,
            Self::Rgba8 => 4,
            Self::Rgba16f => 8,
            Self::Rgba32f => 16,
        }
    }

    /// Parse a wire format string (`"rgba8"`, `"rgba32f"`, `"rgba16f"`, `"r8"`, `"rg8"`).
    ///
    /// # Errors
    /// Rejects unknown format names.
    pub fn parse_wire(name: &str) -> Result<Self> {
        match name.trim().to_ascii_lowercase().as_str() {
            "rgba8" | "rgba8_unorm" | "rgba" => Ok(Self::Rgba8),
            "rgba32f" | "rgba32_float" | "float" => Ok(Self::Rgba32f),
            "rgba16f" | "rgba16_float" | "half_float" => Ok(Self::Rgba16f),
            "r8" | "r8_unorm" | "red" => Ok(Self::R8),
            "rg8" | "rg8_unorm" | "rg" => Ok(Self::Rg8),
            other => Err(crate::mini_json::json_err(
                "unsupported 2D texture format: ",
                other,
            )),
        }
    }
}

impl Default for SpriteInstance {
    fn default() -> Self {
        Self {
            pos_size: [0.0, 0.0, 0.0, 1.0],
            color: [1.0; 4],
            uv_rect: [0.0, 0.0, 1.0, 1.0],
        }
    }
}

#[derive(Clone, Debug, Default)]
pub struct Geometry {
    pub vertices: Vec<Vertex>,
    pub indices: Vec<u32>,
}

/// Texture UV coordinate wrapping mode along one axis.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[cfg_attr(feature = "serde-wire", derive(Serialize, Deserialize))]
#[cfg_attr(feature = "serde-wire", serde(rename_all = "snake_case"))]
pub enum SamplerWrap {
    #[default]
    #[cfg_attr(feature = "serde-wire", serde(alias = "Repeat"))]
    Repeat,
    #[cfg_attr(feature = "serde-wire", serde(alias = "ClampToEdge", alias = "clamp"))]
    ClampToEdge,
    #[cfg_attr(
        feature = "serde-wire",
        serde(alias = "MirroredRepeat", alias = "mirror")
    )]
    MirroredRepeat,
}

/// Texture magnification/minification filtering mode.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[cfg_attr(feature = "serde-wire", derive(Serialize, Deserialize))]
#[cfg_attr(feature = "serde-wire", serde(rename_all = "snake_case"))]
pub enum SamplerFilter {
    #[default]
    #[cfg_attr(feature = "serde-wire", serde(alias = "Linear"))]
    Linear,
    #[cfg_attr(feature = "serde-wire", serde(alias = "Nearest"))]
    Nearest,
}

/// Per-texture sampling and color-encoding metadata stored in [`Scene::texture_samplers`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[cfg_attr(feature = "serde-wire", derive(Serialize, Deserialize))]
#[cfg_attr(feature = "serde-wire", serde(default, deny_unknown_fields))]
pub struct TextureSampler {
    pub wrap_u: SamplerWrap,
    pub wrap_v: SamplerWrap,
    pub filter: SamplerFilter,
    pub is_hdr_rgbm: bool,
    pub linear: bool,
    pub mipmaps: bool,
    /// Per-texture anisotropic filtering level (`0` = default auto up to 4x; `1..=16` = explicit).
    pub anisotropy: u8,
}

impl TextureSampler {
    /// Canonical sampler settings for an equirectangular `RGBM`-encoded `HDR` panorama.
    #[must_use]
    pub const fn hdr_rgbm() -> Self {
        Self {
            wrap_u: SamplerWrap::Repeat,
            wrap_v: SamplerWrap::ClampToEdge,
            filter: SamplerFilter::Linear,
            is_hdr_rgbm: true,
            linear: false,
            mipmaps: false,
            anisotropy: 0,
        }
    }

    /// Canonical trilinear mipmapped 2D texture sampler (`wrap = Repeat`, `filter = Linear`, `mipmaps = true`).
    #[must_use]
    pub const fn linear_mipmapped() -> Self {
        Self {
            wrap_u: SamplerWrap::Repeat,
            wrap_v: SamplerWrap::Repeat,
            filter: SamplerFilter::Linear,
            is_hdr_rgbm: false,
            linear: false,
            mipmaps: true,
            anisotropy: 0,
        }
    }
}

#[derive(Clone, Debug, Default)]
pub struct Texture {
    pub width: u32,
    pub height: u32,
    pub rgba: Vec<u8>,
}

#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde-wire", derive(Serialize, Deserialize))]
#[cfg_attr(feature = "serde-wire", serde(default, deny_unknown_fields))]
pub struct TextureRef {
    pub texture: usize,
    pub offset: [f32; 2],
    pub scale: [f32; 2],
    pub rotation: f32,
}
impl Default for TextureRef {
    fn default() -> Self {
        Self {
            texture: 0,
            offset: [0.; 2],
            scale: [1.; 2],
            rotation: 0.,
        }
    }
}

/// Face culling mode for a [`Material`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde-wire", derive(Serialize, Deserialize))]
#[cfg_attr(feature = "serde-wire", serde(rename_all = "snake_case"))]
pub enum CullMode {
    /// Cull back faces (standard `FrontSide` rendering).
    #[default]
    #[cfg_attr(feature = "serde-wire", serde(alias = "Back", alias = "front_side"))]
    Back,
    /// Cull front faces (`BackSide`-only rendering, e.g. inverted-hull anime outlines).
    #[cfg_attr(feature = "serde-wire", serde(alias = "Front", alias = "back_side"))]
    Front,
    /// Disable face culling (`DoubleSide`).
    #[cfg_attr(feature = "serde-wire", serde(alias = "None", alias = "double_side"))]
    None,
}

/// Programmable blend factor for [`CustomBlend`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde-wire", derive(Serialize, Deserialize))]
#[cfg_attr(feature = "serde-wire", serde(rename_all = "snake_case"))]
pub enum BlendFactor {
    Zero,
    #[default]
    One,
    SrcColor,
    OneMinusSrcColor,
    SrcAlpha,
    OneMinusSrcAlpha,
    DstAlpha,
    OneMinusDstAlpha,
    DstColor,
    OneMinusDstColor,
}

/// Programmable blend equation operation for [`CustomBlend`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde-wire", derive(Serialize, Deserialize))]
#[cfg_attr(feature = "serde-wire", serde(rename_all = "snake_case"))]
pub enum BlendOp {
    #[default]
    Add,
    Subtract,
    ReverseSubtract,
    Min,
    Max,
}

/// Separate RGB / Alpha blend equation descriptor for [`BlendMode::Custom`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde-wire", derive(Serialize, Deserialize))]
#[cfg_attr(feature = "serde-wire", serde(default, deny_unknown_fields))]
pub struct CustomBlend {
    pub src_rgb: BlendFactor,
    pub dst_rgb: BlendFactor,
    pub op_rgb: BlendOp,
    pub src_alpha: BlendFactor,
    pub dst_alpha: BlendFactor,
    pub op_alpha: BlendOp,
}

impl Default for CustomBlend {
    fn default() -> Self {
        Self {
            src_rgb: BlendFactor::SrcAlpha,
            dst_rgb: BlendFactor::OneMinusSrcAlpha,
            op_rgb: BlendOp::Add,
            src_alpha: BlendFactor::One,
            dst_alpha: BlendFactor::OneMinusSrcAlpha,
            op_alpha: BlendOp::Add,
        }
    }
}

/// Material framebuffer blending mode.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde-wire", derive(Serialize, Deserialize))]
#[cfg_attr(feature = "serde-wire", serde(rename_all = "snake_case"))]
pub enum BlendMode {
    #[default]
    Opaque,
    Alpha,
    Additive,
    Multiply,
    PremultipliedAlpha,
    Custom(CustomBlend),
}

/// Depth buffer comparison function.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde-wire", derive(Serialize, Deserialize))]
#[cfg_attr(feature = "serde-wire", serde(rename_all = "snake_case"))]
pub enum DepthFunc {
    Less,
    #[default]
    LessEqual,
    Greater,
    GreaterEqual,
    Equal,
    NotEqual,
    Always,
    Never,
}

/// Stencil comparison function for [`StencilState`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde-wire", derive(Serialize, Deserialize))]
#[cfg_attr(feature = "serde-wire", serde(rename_all = "snake_case"))]
pub enum StencilFunc {
    #[default]
    Always,
    Never,
    Less,
    LessEqual,
    Greater,
    GreaterEqual,
    Equal,
    NotEqual,
}

/// Stencil operation performed on test pass or fail in [`StencilState`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde-wire", derive(Serialize, Deserialize))]
#[cfg_attr(feature = "serde-wire", serde(rename_all = "snake_case"))]
pub enum StencilOp {
    #[default]
    Keep,
    Zero,
    Replace,
    Increment,
    Decrement,
    Invert,
    IncrementWrap,
    DecrementWrap,
}

/// Per-material or per-pass stencil test and write configuration (e.g. brows-through-bangs
/// masking or character/FX isolation).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde-wire", derive(Serialize, Deserialize))]
#[cfg_attr(feature = "serde-wire", serde(default, deny_unknown_fields))]
pub struct StencilState {
    pub func: StencilFunc,
    pub reference: i32,
    pub read_mask: u32,
    pub write_mask: u32,
    pub fail_op: StencilOp,
    pub zfail_op: StencilOp,
    pub zpass_op: StencilOp,
}

impl Default for StencilState {
    fn default() -> Self {
        Self {
            func: StencilFunc::Always,
            reference: 0,
            read_mask: 0xff,
            write_mask: 0xff,
            fail_op: StencilOp::Keep,
            zfail_op: StencilOp::Keep,
            zpass_op: StencilOp::Keep,
        }
    }
}

/// Native `VRMC_materials_mtoon` cel-shading parameters.
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde-wire", derive(Serialize, Deserialize))]
#[cfg_attr(feature = "serde-wire", serde(default, deny_unknown_fields))]
pub struct MToonParams {
    pub shade_color: [f32; 3],
    pub shading_shift: f32,
    pub shading_toony: f32,
    pub rim_color: [f32; 3],
    pub rim_fresnel_power: f32,
    pub rim_lift: f32,
    pub matcap_factor: [f32; 3],
    pub outline_width: f32,
    pub outline_color: [f32; 3],
    pub outline_lighting_mix: f32,
    pub shade_multiply_texture: Option<TextureRef>,
    pub matcap_texture: Option<TextureRef>,
}

impl Default for MToonParams {
    fn default() -> Self {
        Self {
            shade_color: [0.55, 0.50, 0.62],
            shading_shift: 0.0,
            shading_toony: 0.9,
            rim_color: [0.0; 3],
            rim_fresnel_power: 5.0,
            rim_lift: 0.0,
            matcap_factor: [1.0; 3],
            outline_width: 0.0,
            outline_color: [0.0; 3],
            outline_lighting_mix: 1.0,
            shade_multiply_texture: None,
            matcap_texture: None,
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde-wire", derive(Serialize, Deserialize))]
#[cfg_attr(feature = "serde-wire", serde(default, deny_unknown_fields))]
#[allow(clippy::struct_excessive_bools)]
pub struct Material {
    pub name: String,
    pub base_color: [f32; 4],
    pub metallic: f32,
    pub roughness: f32,
    pub emissive: [f32; 3],
    pub base_map: Option<TextureRef>,
    pub normal_map: Option<TextureRef>,
    pub mr_map: Option<TextureRef>,
    pub emissive_map: Option<TextureRef>,
    pub normal_scale: f32,
    pub alpha_cutoff: f32,
    pub blend: bool,
    pub double_sided: bool,
    pub unlit: bool,
    pub clearcoat: f32,
    pub clearcoat_roughness: f32,
    pub sheen_color: [f32; 3],
    pub sheen_roughness: f32,
    pub transmission: f32,
    pub ior: f32,
    pub iridescence: f32,
    pub occlusion: Option<TextureRef>,
    pub occlusion_strength: f32,
    pub anisotropy: f32,
    pub anisotropy_rotation: f32,
    pub specular_intensity: f32,
    pub specular_color: [f32; 3],
    pub thickness: f32,
    pub attenuation_color: [f32; 3],
    pub attenuation_distance: f32,
    pub stylized_mode: u8,
    pub stylized_param: f32,
    pub time_phase: f32,
    pub custom_shader: Option<u32>,
    pub custom_params: [f32; 8],
    pub cull_mode: CullMode,
    pub blend_mode: BlendMode,
    pub depth_write: Option<bool>,
    pub depth_test: bool,
    pub depth_func: DepthFunc,
    /// When `false`, disables framebuffer color writes (`gl.colorMask(false, false, false, false)`)
    /// for depth-only prepasses and `fpPartitionDepth` masking.
    pub color_write: bool,
    /// When `true`, enables `GL_SAMPLE_ALPHA_TO_COVERAGE` on MSAA render targets (crisp anime hair/lace edges).
    pub alpha_to_coverage: bool,
    /// Optional per-material stencil test/write configuration (e.g. brows-through-bangs).
    pub stencil: Option<StencilState>,
    pub polygon_offset: Option<[f32; 2]>,
    pub render_order: i32,
    pub raw_shader: Option<u32>,
    pub custom_depth_shader: Option<u32>,
    pub mtoon: Option<MToonParams>,
}
impl Default for Material {
    fn default() -> Self {
        Self {
            name: String::new(),
            base_color: [1.; 4],
            metallic: 0.,
            roughness: 0.55,
            emissive: [0.; 3],
            base_map: None,
            normal_map: None,
            mr_map: None,
            emissive_map: None,
            normal_scale: 1.,
            alpha_cutoff: 0.,
            blend: false,
            double_sided: false,
            unlit: false,
            clearcoat: 0.0,
            clearcoat_roughness: 0.1,
            sheen_color: [0.0; 3],
            sheen_roughness: 0.5,
            transmission: 0.0,
            ior: 1.5,
            iridescence: 0.0,
            occlusion: None,
            occlusion_strength: 1.0,
            anisotropy: 0.0,
            anisotropy_rotation: 0.0,
            specular_intensity: 1.0,
            specular_color: [1.0; 3],
            thickness: 0.0,
            attenuation_color: [1.0; 3],
            attenuation_distance: 0.0,
            stylized_mode: STYLIZED_PBR,
            stylized_param: 0.5,
            time_phase: 0.0,
            custom_shader: None,
            custom_params: [0.0; 8],
            cull_mode: CullMode::Back,
            blend_mode: BlendMode::Opaque,
            depth_write: None,
            depth_test: true,
            depth_func: DepthFunc::LessEqual,
            color_write: true,
            alpha_to_coverage: false,
            stencil: None,
            polygon_offset: None,
            render_order: 0,
            raw_shader: None,
            custom_depth_shader: None,
            mtoon: None,
        }
    }
}
impl Material {
    pub(crate) fn maps(&self) -> [Option<TextureRef>; 4] {
        [
            self.base_map,
            self.normal_map,
            self.mr_map,
            self.emissive_map,
        ]
    }

    /// Effective face culling mode reconciling `cull_mode` with legacy `double_sided`.
    #[must_use]
    pub const fn effective_cull_mode(&self) -> CullMode {
        match self.cull_mode {
            CullMode::Front => CullMode::Front,
            CullMode::None => CullMode::None,
            CullMode::Back => {
                if self.double_sided {
                    CullMode::None
                } else {
                    CullMode::Back
                }
            }
        }
    }

    /// Effective framebuffer blend mode reconciling `blend_mode` with legacy `blend`.
    #[must_use]
    pub const fn effective_blend_mode(&self) -> BlendMode {
        match self.blend_mode {
            BlendMode::Opaque => {
                if self.blend {
                    BlendMode::Alpha
                } else {
                    BlendMode::Opaque
                }
            }
            other => other,
        }
    }

    /// Returns `true` when this material uses framebuffer blending (alpha, additive, multiply, or custom).
    #[must_use]
    pub const fn is_blended(&self) -> bool {
        !matches!(self.effective_blend_mode(), BlendMode::Opaque)
    }

    /// Effective depth write flag (defaults to `!self.is_blended()`).
    #[must_use]
    pub const fn effective_depth_write(&self) -> bool {
        match self.depth_write {
            Some(v) => v,
            None => !self.is_blended(),
        }
    }

    /// Returns `true` when any explicit pipeline state, raw shader, or `MToon` mode is active.
    #[must_use]
    pub const fn has_custom_pipeline_state(&self) -> bool {
        matches!(self.cull_mode, CullMode::Front)
            || !matches!(self.blend_mode, BlendMode::Opaque | BlendMode::Alpha)
            || self.depth_write.is_some()
            || !self.depth_test
            || !self.color_write
            || self.alpha_to_coverage
            || self.stencil.is_some()
            || !matches!(self.depth_func, DepthFunc::LessEqual)
            || self.polygon_offset.is_some()
            || self.render_order != 0
            || self.raw_shader.is_some()
            || self.custom_depth_shader.is_some()
            || (!self.unlit && self.mtoon.is_some())
    }

    /// Returns `true` when any physical `PBR` extension, occlusion map, or stylized mode is active.
    #[must_use]
    pub fn has_physical(&self) -> bool {
        self.clearcoat > 0.0
            || self.sheen_color[0] > 0.0
            || self.sheen_color[1] > 0.0
            || self.sheen_color[2] > 0.0
            || self.transmission > 0.0
            || self.iridescence > 0.0
            || self.occlusion.is_some()
            || self.anisotropy > 0.0
            || (self.specular_intensity - 1.0).abs() > 1e-4
            || (self.specular_color[0] - 1.0).abs() > 1e-4
            || (self.specular_color[1] - 1.0).abs() > 1e-4
            || (self.specular_color[2] - 1.0).abs() > 1e-4
            || self.thickness > 0.0
            || self.attenuation_distance > 0.0
            || (self.attenuation_color[0] - 1.0).abs() > 1e-4
            || (self.attenuation_color[1] - 1.0).abs() > 1e-4
            || (self.attenuation_color[2] - 1.0).abs() > 1e-4
            || self.stylized_mode != STYLIZED_PBR
            || self.custom_shader.is_some()
            || self.raw_shader.is_some()
            || (!self.unlit && self.mtoon.is_some())
    }

    /// Alias for [`Self::has_physical`].
    #[must_use]
    pub fn has_physical_extensions(&self) -> bool {
        self.has_physical()
    }
}

#[inline(never)]
pub(crate) fn check(ok: bool, msg: &'static str) -> Result<()> {
    if ok {
        Ok(())
    } else {
        Err(anyhow::Error::msg(msg))
    }
}

#[inline(never)]
fn check_finite(vals: &[f32], msg: &'static str) -> Result<()> {
    check(vals.iter().all(|v| v.is_finite()), msg)
}

#[inline(never)]
fn check_nonneg(vals: &[f32], msg: &'static str) -> Result<()> {
    check(vals.iter().all(|v| v.is_finite() && *v >= 0.0), msg)
}

#[inline(never)]
fn check_ranges(items: &[(f32, f32, f32)], msg: &'static str) -> Result<()> {
    check(
        items
            .iter()
            .all(|&(v, lo, hi)| v.is_finite() && (lo..=hi).contains(&v)),
        msg,
    )
}

impl Material {
    /// Validate material fields and texture indices.
    ///
    /// # Errors
    /// Rejects non-finite values, out-of-range physical or stylized parameters,
    /// and invalid texture indices.
    #[inline(never)]
    pub fn validate(&self, textures: usize) -> Result<()> {
        check_finite(&self.base_color, "non-finite material")?;
        check_finite(&self.emissive, "non-finite material")?;
        check_finite(
            &[
                self.roughness,
                self.metallic,
                self.normal_scale,
                self.alpha_cutoff,
                self.anisotropy_rotation,
                #[cfg(feature = "extras")]
                self.stylized_param,
                #[cfg(feature = "extras")]
                self.time_phase,
            ],
            "non-finite material",
        )?;
        check_ranges(
            &[
                (self.clearcoat, 0.0, 1.0),
                (self.clearcoat_roughness, 0.04, 1.0),
                (self.sheen_roughness, 0.04, 1.0),
                (self.transmission, 0.0, 1.0),
                (self.ior, 1.0, 2.5),
                (self.iridescence, 0.0, 1.0),
                (self.occlusion_strength, 0.0, 1.0),
                (self.anisotropy, 0.0, 1.0),
                (self.specular_intensity, 0.0, 2.0),
                (self.attenuation_color[0], 0.0, 1.0),
                (self.attenuation_color[1], 0.0, 1.0),
                (self.attenuation_color[2], 0.0, 1.0),
            ],
            "material parameter out of range",
        )?;
        check_nonneg(&self.sheen_color, "material parameter out of range")?;
        check_nonneg(&self.specular_color, "material parameter out of range")?;
        check_nonneg(
            &[self.thickness, self.attenuation_distance],
            "material parameter out of range",
        )?;
        #[cfg(feature = "extras")]
        {
            check(
                self.stylized_mode <= STYLIZED_DISSOLVE,
                "stylized_mode must be in 0..=4",
            )?;
            check_finite(&self.custom_params, "custom_params must be finite")?;
        }
        self.validate_pipeline_and_shaders()?;
        for t in [
            self.base_map,
            self.normal_map,
            self.mr_map,
            self.emissive_map,
            self.occlusion,
            self.mtoon.and_then(|m| m.shade_multiply_texture),
            self.mtoon.and_then(|m| m.matcap_texture),
        ]
        .into_iter()
        .flatten()
        {
            check(
                t.texture < textures
                    && t.rotation.is_finite()
                    && t.offset[0].is_finite()
                    && t.offset[1].is_finite()
                    && t.scale[0].is_finite()
                    && t.scale[1].is_finite(),
                "invalid texture reference",
            )?;
        }
        Ok(())
    }

    fn validate_pipeline_and_shaders(&self) -> Result<()> {
        for slot in [
            self.custom_shader,
            self.raw_shader,
            self.custom_depth_shader,
        ]
        .into_iter()
        .flatten()
        {
            check(slot < MAX_CUSTOM_SHADERS, "shader slot out of range")?;
        }
        if let Some(po) = self.polygon_offset {
            check_finite(&po, "polygon_offset must be finite")?;
        }
        if let Some(m) = self.mtoon {
            check_nonneg(&m.shade_color, "invalid MToon parameters")?;
            check_nonneg(&m.rim_color, "invalid MToon parameters")?;
            check_nonneg(&m.matcap_factor, "invalid MToon parameters")?;
            check_nonneg(&m.outline_color, "invalid MToon parameters")?;
            check_nonneg(
                &[m.rim_fresnel_power, m.outline_width],
                "invalid MToon parameters",
            )?;
            check(
                m.rim_lift.is_finite()
                    && (-1.0..=1.0).contains(&m.shading_shift)
                    && (0.0..=1.0).contains(&m.shading_toony),
                "invalid MToon parameters",
            )?;
        }
        Ok(())
    }
}

/// Kind of analytical scene light in [`SceneLight`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[cfg_attr(feature = "serde-wire", derive(Serialize, Deserialize))]
#[cfg_attr(feature = "serde-wire", serde(rename_all = "snake_case"))]
#[repr(u8)]
pub enum LightKind {
    #[default]
    #[cfg_attr(feature = "serde-wire", serde(alias = "Directional", alias = "dir"))]
    Directional = 0,
    #[cfg_attr(feature = "serde-wire", serde(alias = "Point"))]
    Point = 1,
    #[cfg_attr(feature = "serde-wire", serde(alias = "Spot"))]
    Spot = 2,
    #[cfg_attr(
        feature = "serde-wire",
        serde(alias = "Area", alias = "rect_area", alias = "rect")
    )]
    Area = 3,
}

/// Dynamic directional, point, spot, or rectangular area light stored in [`EnvironmentConfig::lights`].
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde-wire", derive(Serialize, Deserialize))]
#[cfg_attr(feature = "serde-wire", serde(default, deny_unknown_fields))]
pub struct SceneLight {
    pub kind: LightKind,
    pub position: [f32; 3],
    pub direction: [f32; 3],
    pub color: [f32; 3],
    pub intensity: f32,
    pub range: f32,
    pub inner_cone: f32,
    pub outer_cone: f32,
    pub area_width: f32,
    pub area_height: f32,
    pub area_right: [f32; 3],
    pub area_up: [f32; 3],
}

impl Default for SceneLight {
    fn default() -> Self {
        Self {
            kind: LightKind::Directional,
            position: [0.0; 3],
            direction: [0.0, -1.0, 0.0],
            color: [1.0, 1.0, 1.0],
            intensity: 1.0,
            range: 10.0,
            inner_cone: 0.35,
            outer_cone: 0.55,
            area_width: 1.0,
            area_height: 1.0,
            area_right: [1.0, 0.0, 0.0],
            area_up: [0.0, 1.0, 0.0],
        }
    }
}

fn normalize_or_keep(v: [f32; 3]) -> [f32; 3] {
    let vec = Vec3::from_array(v);
    if vec.is_finite() && vec.length_squared() > 1e-12 {
        vec.normalize().to_array()
    } else {
        v
    }
}

impl SceneLight {
    /// Construct a directional light shining along `direction` (normalized when non-zero).
    #[must_use]
    pub fn directional(direction: [f32; 3], color: [f32; 3], intensity: f32) -> Self {
        Self {
            kind: LightKind::Directional,
            direction: normalize_or_keep(direction),
            color,
            intensity,
            ..Self::default()
        }
    }

    /// Construct a point light at `position` with radial attenuation over `range`.
    #[must_use]
    pub fn point(position: [f32; 3], color: [f32; 3], intensity: f32, range: f32) -> Self {
        Self {
            kind: LightKind::Point,
            position,
            color,
            intensity,
            range,
            ..Self::default()
        }
    }

    /// Construct a spot light with inner and outer half-cone angles in radians.
    #[must_use]
    pub fn spot(
        position: [f32; 3],
        direction: [f32; 3],
        color: [f32; 3],
        intensity: f32,
        range: f32,
        inner_cone: f32,
        outer_cone: f32,
    ) -> Self {
        Self {
            kind: LightKind::Spot,
            position,
            direction: normalize_or_keep(direction),
            color,
            intensity,
            range,
            inner_cone,
            outer_cone,
            ..Self::default()
        }
    }

    /// Construct a rectangular area light centered at `position`, emitting along `direction`
    /// with local basis `(right, up)` and dimensions `(width, height)`.
    #[must_use]
    #[allow(clippy::too_many_arguments)]
    pub fn rect_area(
        position: [f32; 3],
        direction: [f32; 3],
        right: [f32; 3],
        up: [f32; 3],
        width: f32,
        height: f32,
        color: [f32; 3],
        intensity: f32,
    ) -> Self {
        Self {
            kind: LightKind::Area,
            position,
            direction: normalize_or_keep(direction),
            color,
            intensity,
            area_width: width,
            area_height: height,
            area_right: normalize_or_keep(right),
            area_up: normalize_or_keep(up),
            ..Self::default()
        }
    }

    /// Return a normalized direction vector (falls back to `-Y` if degenerate).
    #[must_use]
    pub fn normalized_direction(&self) -> [f32; 3] {
        let vec = Vec3::from_array(self.direction);
        if vec.is_finite() && vec.length_squared() > 1e-12 {
            vec.normalize().to_array()
        } else {
            [0.0, -1.0, 0.0]
        }
    }

    /// Return a normalized area right basis vector (falls back to `+X` if degenerate).
    #[must_use]
    pub fn normalized_area_right(&self) -> [f32; 3] {
        let vec = Vec3::from_array(self.area_right);
        if vec.is_finite() && vec.length_squared() > 1e-12 {
            vec.normalize().to_array()
        } else {
            [1.0, 0.0, 0.0]
        }
    }

    /// Return a normalized area up basis vector (falls back to `+Y` if degenerate).
    #[must_use]
    pub fn normalized_area_up(&self) -> [f32; 3] {
        let vec = Vec3::from_array(self.area_up);
        if vec.is_finite() && vec.length_squared() > 1e-12 {
            vec.normalize().to_array()
        } else {
            [0.0, 1.0, 0.0]
        }
    }

    /// Validate all light fields and geometric constraints.
    ///
    /// # Errors
    /// Rejects non-finite values, negative colors/intensities/ranges, zero directions,
    /// invalid spot cone angles, and invalid area light dimensions or basis vectors.
    pub fn validate(&self) -> Result<()> {
        for v in [
            &self.position,
            &self.direction,
            &self.color,
            #[cfg(feature = "extras")]
            &self.area_right,
            #[cfg(feature = "extras")]
            &self.area_up,
        ] {
            check_finite(v, "non-finite light parameter")?;
        }
        check_finite(
            &[
                self.intensity,
                self.range,
                self.inner_cone,
                self.outer_cone,
                #[cfg(feature = "extras")]
                self.area_width,
                #[cfg(feature = "extras")]
                self.area_height,
            ],
            "non-finite light parameter",
        )?;
        check_nonneg(&self.color, "negative light color or intensity")?;
        check(self.intensity >= 0.0, "negative light color or intensity")?;
        check(self.range >= 0.0, "negative light range")?;
        #[cfg(feature = "extras")]
        check(
            self.area_width >= 0.0 && self.area_height >= 0.0,
            "negative area light dimensions",
        )?;
        if matches!(
            self.kind,
            LightKind::Directional | LightKind::Spot | LightKind::Area
        ) {
            check(
                Vec3::from_array(self.direction).length_squared() > 1e-12,
                "light direction must be non-zero",
            )?;
        }
        if matches!(self.kind, LightKind::Point | LightKind::Spot) {
            check(self.range > 0.0, "point/spot light range must be positive")?;
        }
        #[cfg(feature = "extras")]
        if self.kind == LightKind::Area {
            check(
                self.area_width > 0.0 && self.area_height > 0.0,
                "area light width and height must be positive",
            )?;
            check(
                Vec3::from_array(self.area_right).length_squared() > 1e-12
                    && Vec3::from_array(self.area_up).length_squared() > 1e-12,
                "area light basis vectors must be non-zero",
            )?;
        }
        check(
            self.inner_cone >= 0.0
                && self.outer_cone >= self.inner_cone
                && self.outer_cone <= std::f32::consts::FRAC_PI_2,
            "invalid light cone angles",
        )?;
        if self.kind == LightKind::Spot {
            check(
                self.outer_cone > 0.0,
                "spot light outer_cone must be positive",
            )?;
        }
        Ok(())
    }
}

/// Atmospheric distance and height fog mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[cfg_attr(feature = "serde-wire", derive(Serialize, Deserialize))]
#[cfg_attr(feature = "serde-wire", serde(rename_all = "snake_case"))]
#[repr(u8)]
pub enum FogMode {
    #[default]
    #[cfg_attr(feature = "serde-wire", serde(alias = "None"))]
    None = 0,
    #[cfg_attr(feature = "serde-wire", serde(alias = "Linear"))]
    Linear = 1,
    #[cfg_attr(feature = "serde-wire", serde(alias = "Exp2"))]
    Exp2 = 2,
}

/// Background sky rendering mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[cfg_attr(feature = "serde-wire", derive(Serialize, Deserialize))]
#[cfg_attr(feature = "serde-wire", serde(rename_all = "snake_case"))]
#[repr(u8)]
pub enum SkyMode {
    #[default]
    #[cfg_attr(feature = "serde-wire", serde(alias = "Backdrop", alias = "studio"))]
    Backdrop = 0,
    #[cfg_attr(feature = "serde-wire", serde(alias = "Atmospheric"))]
    Atmospheric = 1,
    #[cfg_attr(feature = "serde-wire", serde(alias = "Sunset"))]
    Sunset = 2,
    #[cfg_attr(feature = "serde-wire", serde(alias = "NightStars", alias = "night"))]
    NightStars = 3,
    #[cfg_attr(feature = "serde-wire", serde(alias = "Solid"))]
    Solid = 4,
}

/// Final display tonemapping curve.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[cfg_attr(feature = "serde-wire", derive(Serialize, Deserialize))]
#[cfg_attr(feature = "serde-wire", serde(rename_all = "snake_case"))]
#[repr(u8)]
pub enum TonemapMode {
    #[default]
    #[cfg_attr(feature = "serde-wire", serde(alias = "Aces", alias = "ACES"))]
    Aces = 0,
    #[cfg_attr(
        feature = "serde-wire",
        serde(rename = "agx", alias = "AgX", alias = "ag_x", alias = "AGX")
    )]
    AgX = 1,
    #[cfg_attr(
        feature = "serde-wire",
        serde(alias = "Neutral", alias = "pbr_neutral")
    )]
    Neutral = 2,
    #[cfg_attr(feature = "serde-wire", serde(alias = "Reinhard"))]
    Reinhard = 3,
    #[cfg_attr(
        feature = "serde-wire",
        serde(alias = "None", alias = "linear", alias = "passthrough")
    )]
    None = 4,
}

/// Scene lighting, analytic IBL, fog, sky, bloom, shadow, and post-processing settings.
///
/// The default value leaves all Wave 6 and Wave 8 extensions disabled so legacy scenes render
/// bit-identically with zero extra shader work.
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde-wire", derive(Serialize, Deserialize))]
#[cfg_attr(feature = "serde-wire", serde(default, deny_unknown_fields))]
#[allow(clippy::struct_excessive_bools)]
pub struct EnvironmentConfig {
    pub lights: Vec<SceneLight>,
    pub ambient_sky: [f32; 3],
    pub ambient_ground: [f32; 3],
    pub ambient_intensity: f32,
    pub ibl_intensity: f32,
    pub ibl_preset: u8,
    pub fog_mode: FogMode,
    pub fog_color: [f32; 3],
    pub fog_near: f32,
    pub fog_far: f32,
    pub fog_density: f32,
    pub fog_height_falloff: f32,
    pub sky_mode: SkyMode,
    pub sky_color: [f32; 3],
    pub sun_direction: [f32; 3],
    pub bloom_intensity: f32,
    pub bloom_threshold: f32,
    pub bloom_radius: f32,
    pub tonemap: TonemapMode,
    pub exposure: f32,
    pub vignette: f32,
    pub chromatic_aberration: f32,
    pub ssao_intensity: f32,
    pub ssao_radius: f32,
    pub dof_focus: f32,
    pub dof_aperture: f32,
    pub dof_max_blur: f32,
    pub shadow_softness: f32,
    pub saturation: f32,
    pub contrast: f32,
    pub temperature: f32,
    pub fxaa: bool,
    pub clip_planes: Vec<[f32; 4]>,
    pub hdr_env_texture: Option<usize>,
    pub hdr_env_intensity: f32,
    pub hdr_env_rotation: f32,
    pub shadow_map_size: u32,
    pub spot_shadow_index: Option<u8>,
    pub shadow_cascades: u8,
    pub point_shadow_index: Option<u32>,
    pub ssr_intensity: f32,
    pub ssr_max_steps: u32,
    pub oit_enabled: bool,
    pub bloom_mip_levels: u8,
    /// Active 32-bit render layer bitmask (default `u32::MAX` renders all layers).
    pub active_layer_mask: u32,
    /// Optional scene-wide override material index (e.g. for depth/mask/normal passes).
    pub override_material: Option<usize>,
    /// When `true` (default), shadow maps update every frame; when `false`, shadow maps
    /// stay cached until `shadow_needs_update` is set to `true`.
    pub shadow_auto_update: bool,
    /// One-shot trigger to regenerate shadow maps when `shadow_auto_update` is `false`.
    pub shadow_needs_update: bool,
    /// Optional user-controlled texel-snapped ortho shadow bounds `[min_x, max_x, min_y, max_y, near, far]`.
    pub shadow_bounds: Option<[f32; 6]>,
    /// When `true`, bake a split-sum GGX `PMREM` + `SH9` IBL prefilter at runtime from
    /// `hdr_env_texture` (or the procedural studio HDR when `hdr_env_texture` is `None`).
    pub pmrem_bake: bool,
}

impl Default for EnvironmentConfig {
    fn default() -> Self {
        Self {
            lights: Vec::new(),
            ambient_sky: [0.0; 3],
            ambient_ground: [0.0; 3],
            ambient_intensity: 0.0,
            ibl_intensity: 0.0,
            ibl_preset: IBL_STUDIO,
            fog_mode: FogMode::None,
            fog_color: [0.7, 0.75, 0.82],
            fog_near: 10.0,
            fog_far: 100.0,
            fog_density: 0.02,
            fog_height_falloff: 0.0,
            sky_mode: SkyMode::Backdrop,
            sky_color: [0.08, 0.10, 0.14],
            sun_direction: [0.452_267, 0.753_778_4, 0.482_418_2],
            bloom_intensity: 0.0,
            bloom_threshold: 1.0,
            bloom_radius: 1.0,
            tonemap: TonemapMode::Aces,
            exposure: 1.0,
            vignette: 0.0,
            chromatic_aberration: 0.0,
            ssao_intensity: 0.0,
            ssao_radius: 0.5,
            dof_focus: 8.0,
            dof_aperture: 0.0,
            dof_max_blur: 4.0,
            shadow_softness: 0.0,
            saturation: 1.0,
            contrast: 1.0,
            temperature: 0.0,
            fxaa: false,
            clip_planes: Vec::new(),
            hdr_env_texture: None,
            hdr_env_intensity: 1.0,
            hdr_env_rotation: 0.0,
            shadow_map_size: 1024,
            spot_shadow_index: None,
            shadow_cascades: 1,
            point_shadow_index: None,
            ssr_intensity: 0.0,
            ssr_max_steps: 24,
            oit_enabled: false,
            bloom_mip_levels: 3,
            active_layer_mask: u32::MAX,
            override_material: None,
            shadow_auto_update: true,
            shadow_needs_update: true,
            shadow_bounds: None,
            pmrem_bake: false,
        }
    }
}

impl EnvironmentConfig {
    /// Returns `true` when all lighting, IBL, fog, sky, bloom, shadow, clip-plane,
    /// `HDR` environment, and post-FX extensions are off and the legacy path should run untouched.
    #[must_use]
    pub fn is_legacy_default(&self) -> bool {
        self.lights.is_empty()
            && self.ambient_intensity <= 0.0
            && self.ibl_intensity <= 0.0
            && self.fog_mode == FogMode::None
            && self.shadow_softness <= 0.0
            && self.clip_planes.is_empty()
            && self.hdr_env_texture.is_none()
            && self.shadow_map_size == 1024
            && self.spot_shadow_index.is_none()
            && self.shadow_cascades == 1
            && self.point_shadow_index.is_none()
            && self.ssr_intensity <= 0.0
            && !self.oit_enabled
            && self.bloom_mip_levels == 3
            && self.active_layer_mask == u32::MAX
            && self.override_material.is_none()
            && self.shadow_auto_update
            && self.shadow_bounds.is_none()
            && !self.pmrem_bake
            && !self.needs_finish_pro()
    }

    /// Returns `true` when the extended finish pass (procedural or `HDR` sky, bloom, alternate
    /// tonemapper, custom exposure, vignette, chromatic aberration, `SSAO`, `SSR`, depth of field,
    /// color grading, or `FXAA`) is required.
    #[must_use]
    pub fn needs_finish_pro(&self) -> bool {
        self.sky_mode != SkyMode::Backdrop
            || self.hdr_env_texture.is_some()
            || self.bloom_intensity > 0.0
            || self.tonemap != TonemapMode::Aces
            || (self.exposure - 1.0).abs() > f32::EPSILON
            || self.vignette > 0.0
            || self.chromatic_aberration > 0.0
            || self.ssao_intensity > 0.0
            || self.ssr_intensity > 0.0
            || self.dof_aperture > 0.0
            || self.fxaa
            || (self.saturation - 1.0).abs() > 1e-4
            || (self.contrast - 1.0).abs() > 1e-4
            || self.temperature.abs() > 1e-4
    }

    /// Returns `true` when the finish pass requires a resolved depth buffer
    /// (screen-space ambient occlusion, screen-space reflections, or depth of field).
    #[must_use]
    pub fn needs_depth_resolve(&self) -> bool {
        self.ssao_intensity > 0.0 || self.ssr_intensity > 0.0 || self.dof_aperture > 0.0
    }

    /// Return a unit sun direction vector for procedural sky rendering.
    #[must_use]
    pub fn normalized_sun_direction(&self) -> [f32; 3] {
        let vec = Vec3::from_array(self.sun_direction);
        if vec.is_finite() && vec.length_squared() > 1e-12 {
            vec.normalize().to_array()
        } else {
            [0.452_267, 0.753_778_4, 0.482_418_2]
        }
    }

    /// Validate all environment, lighting, fog, sky, bloom, and tonemapping parameters.
    ///
    /// # Errors
    /// Rejects more than [`MAX_SCENE_LIGHTS`] lights, non-finite values, negative
    /// exposure/bloom/density/color channels, unknown IBL presets, and invalid fog or
    /// light parameters.
    #[inline(never)]
    pub fn validate(&self) -> Result<()> {
        check(
            self.lights.len() <= MAX_SCENE_LIGHTS,
            "too many scene lights",
        )?;
        for light in &self.lights {
            light.validate()?;
        }
        for col in [
            &self.ambient_sky,
            &self.ambient_ground,
            &self.fog_color,
            &self.sky_color,
        ] {
            check_nonneg(col, "environment colors must be finite and non-negative")?;
        }
        check(
            self.sun_direction.iter().all(|v| v.is_finite())
                && Vec3::from_array(self.sun_direction).length_squared() > 1e-12,
            "sun_direction must be finite and non-zero",
        )?;
        check_nonneg(
            &[
                self.ambient_intensity,
                self.ibl_intensity,
                self.fog_near,
                self.fog_far,
                self.fog_density,
                self.fog_height_falloff,
                self.exposure,
                #[cfg(feature = "extras")]
                self.bloom_intensity,
                #[cfg(feature = "extras")]
                self.bloom_threshold,
                #[cfg(feature = "extras")]
                self.bloom_radius,
                #[cfg(feature = "extras")]
                self.vignette,
                #[cfg(feature = "extras")]
                self.chromatic_aberration,
            ],
            "environment scalar parameters must be finite and non-negative",
        )?;
        check(self.ibl_preset <= IBL_NIGHT, "ibl_preset must be in 0..=3")?;
        check(
            self.fog_mode != FogMode::Linear || self.fog_far > self.fog_near,
            "linear fog requires fog_far > fog_near",
        )?;
        check_ranges(
            &[
                (self.shadow_softness, 0.0, 4.0),
                (self.hdr_env_intensity, 0.0, 10.0),
                #[cfg(feature = "extras")]
                (self.ssao_intensity, 0.0, 2.0),
                #[cfg(feature = "extras")]
                (self.ssao_radius, 0.05, 5.0),
                #[cfg(feature = "extras")]
                (self.dof_focus, 0.1, 500.0),
                #[cfg(feature = "extras")]
                (self.dof_aperture, 0.0, 1.0),
                #[cfg(feature = "extras")]
                (self.dof_max_blur, 0.0, 12.0),
                #[cfg(feature = "extras")]
                (self.saturation, 0.0, 2.5),
                #[cfg(feature = "extras")]
                (self.contrast, 0.5, 2.0),
                #[cfg(feature = "extras")]
                (self.temperature, -1.0, 1.0),
                #[cfg(feature = "extras")]
                (self.ssr_intensity, 0.0, 1.0),
            ],
            "environment parameter out of range",
        )?;
        self.validate_post_and_shadows()
    }

    fn validate_post_and_shadows(&self) -> Result<()> {
        check(
            self.clip_planes.len() <= MAX_CLIP_PLANES,
            "too many clip planes",
        )?;
        for p in &self.clip_planes {
            check_finite(p, "clip_planes must be finite")?;
        }
        check(
            self.hdr_env_rotation.is_finite(),
            "hdr_env_rotation must be finite",
        )?;
        check(
            matches!(self.shadow_map_size, 512 | 1024 | 2048),
            "shadow_map_size must be 512, 1024, or 2048",
        )?;
        check(
            matches!(self.shadow_cascades, 1..=3),
            "shadow_cascades must be 1, 2, or 3",
        )?;
        #[cfg(feature = "extras")]
        {
            check(
                (4..=64).contains(&self.ssr_max_steps),
                "ssr_max_steps must be in 4..=64",
            )?;
            check(
                (1..=5).contains(&self.bloom_mip_levels),
                "bloom_mip_levels must be in 1..=5",
            )?;
            if let Some(idx) = self.point_shadow_index {
                check(
                    usize::try_from(idx).is_ok_and(|i| i < MAX_SCENE_LIGHTS),
                    "point_shadow_index out of range",
                )?;
            }
        }
        if let Some(idx) = self.spot_shadow_index {
            check(
                usize::from(idx) < MAX_SCENE_LIGHTS,
                "spot_shadow_index out of range",
            )?;
        }
        if let Some(b) = self.shadow_bounds {
            check_finite(&b, "invalid shadow_bounds")?;
            check(
                b[1] > b[0] && b[3] > b[2] && b[5] > b[4],
                "invalid shadow_bounds",
            )?;
        }
        Ok(())
    }
}

/// Flat GPU-ready morph target delta buffers for one [`Geometry`].
///
/// Layout is target-major: `target * vertex_count + vert_idx`. `normal_deltas` is either empty
/// or has the exact same length as `position_deltas`.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct MorphTargetData {
    pub target_count: usize,
    pub position_deltas: std::sync::Arc<Vec<[f32; 3]>>,
    pub normal_deltas: std::sync::Arc<Vec<[f32; 3]>>,
    pub weights: Vec<f32>,
}

impl MorphTargetData {
    /// Validate target count, buffer lengths against `vertex_count`, and finite values.
    ///
    /// # Errors
    /// Rejects more than [`MAX_MORPH_TARGETS`] targets, length mismatches, or non-finite values.
    pub fn validate(&self, vertex_count: usize) -> Result<()> {
        check(
            self.target_count <= MAX_MORPH_TARGETS,
            "too many morph targets",
        )?;
        let expected = self
            .target_count
            .checked_mul(vertex_count)
            .ok_or_else(|| anyhow::anyhow!("morph target delta size overflow"))?;
        check(
            self.position_deltas.len() == expected,
            "morph position_deltas length mismatch",
        )?;
        check(
            self.normal_deltas.is_empty() || self.normal_deltas.len() == expected,
            "morph normal_deltas length mismatch",
        )?;
        check(
            self.weights.len() == self.target_count,
            "morph weights length mismatch",
        )?;
        check(
            self.position_deltas
                .iter()
                .chain(self.normal_deltas.iter())
                .flatten()
                .all(|v| v.is_finite()),
            "non-finite morph target delta",
        )?;
        check(
            self.weights.iter().all(|w| w.is_finite()),
            "non-finite morph target weights",
        )?;
        Ok(())
    }

    /// Returns `true` if any target weight is non-zero (`|w| > 1e-6`).
    #[must_use]
    pub fn has_active_weights(&self) -> bool {
        self.weights.iter().any(|w| w.abs() > 1e-6)
    }

    /// Evaluate the morphed `(position, normal)` for vertex `vert_idx` of a mesh with
    /// `vertex_count` vertices.
    #[must_use]
    pub fn eval_vertex(
        &self,
        vertex_count: usize,
        vert_idx: usize,
        base_pos: [f32; 3],
        base_norm: [f32; 3],
    ) -> ([f32; 3], [f32; 3]) {
        let mut pos = base_pos;
        let mut norm = base_norm;
        let has_normals = !self.normal_deltas.is_empty();
        for (target_idx, &weight) in self.weights.iter().enumerate() {
            if weight.abs() <= 1e-6 {
                continue;
            }
            let delta_idx = target_idx.saturating_mul(vertex_count) + vert_idx;
            if let Some(dp) = self.position_deltas.get(delta_idx) {
                pos[0] += dp[0] * weight;
                pos[1] += dp[1] * weight;
                pos[2] += dp[2] * weight;
            }
            if has_normals && let Some(dn) = self.normal_deltas.get(delta_idx) {
                norm[0] += dn[0] * weight;
                norm[1] += dn[1] * weight;
                norm[2] += dn[2] * weight;
            }
        }
        if has_normals {
            let vec = Vec3::from_array(norm);
            norm = if vec.is_finite() && vec.length_squared() > 1e-12 {
                vec.normalize().to_array()
            } else {
                base_norm
            };
        }
        (pos, norm)
    }

    /// Pack up to [`MAX_ACTIVE_MORPH_TARGETS`] non-zero `(target_idx, weight)` pairs
    /// (sorted by `|weight|` descending when more than 32 targets are simultaneously active)
    /// into [`MORPH_PAIR_VEC4S`] `vec4` uniform slots (`[idx0, w0, idx1, w1]`).
    #[must_use]
    pub fn pack_sparse_active(&self) -> ([[f32; 4]; MORPH_PAIR_VEC4S], u32) {
        pack_sparse_morph_weights(&self.weights, self.target_count)
    }

    /// Return a copy of this morph delta table whose per-vertex rows are permuted by
    /// `new_to_old` (`out[t * n + new_v] = self[t * vertex_count + new_to_old[new_v]]`),
    /// matching post-transform vertex-cache reordering on GPU skinned meshes.
    #[must_use]
    pub fn reordered(&self, new_to_old: &[usize], vertex_count: usize) -> Self {
        let out_verts = new_to_old.len();
        let tc = self.target_count;
        let mut position_deltas = Vec::with_capacity(tc.saturating_mul(out_verts));
        for t in 0..tc {
            let base = t * vertex_count;
            for &old in new_to_old {
                position_deltas.push(
                    self.position_deltas
                        .get(base + old)
                        .copied()
                        .unwrap_or([0.0; 3]),
                );
            }
        }
        let normal_deltas = if self.normal_deltas.is_empty() {
            Vec::new()
        } else {
            let mut out = Vec::with_capacity(tc.saturating_mul(out_verts));
            for t in 0..tc {
                let base = t * vertex_count;
                for &old in new_to_old {
                    out.push(
                        self.normal_deltas
                            .get(base + old)
                            .copied()
                            .unwrap_or([0.0; 3]),
                    );
                }
            }
            out
        };
        Self {
            target_count: tc,
            position_deltas: std::sync::Arc::new(position_deltas),
            normal_deltas: std::sync::Arc::new(normal_deltas),
            weights: self.weights.clone(),
        }
    }
}

/// Pack up to [`MAX_ACTIVE_MORPH_TARGETS`] active non-zero `(target_idx, weight)` pairs
/// into [`MORPH_PAIR_VEC4S`] `vec4` uniform slots (`[idx0, w0, idx1, w1]`).
#[must_use]
#[allow(clippy::cast_precision_loss)]
pub fn pack_sparse_morph_weights(
    weights: &[f32],
    target_count: usize,
) -> ([[f32; 4]; MORPH_PAIR_VEC4S], u32) {
    let limit = weights.len().min(target_count).min(MAX_MORPH_TARGETS);
    let mut active: Vec<(usize, f32)> = weights[..limit]
        .iter()
        .copied()
        .enumerate()
        .filter(|(_, w)| w.is_finite() && w.abs() > 1e-5)
        .collect();
    if active.len() > MAX_ACTIVE_MORPH_TARGETS {
        crate::compact_sort_by(&mut active, |a, b| {
            b.1.abs().total_cmp(&a.1.abs()).then_with(|| a.0.cmp(&b.0))
        });
        active.truncate(MAX_ACTIVE_MORPH_TARGETS);
    }
    let mut pairs = [[0.0_f32; 4]; MORPH_PAIR_VEC4S];
    for (slot, &(t_idx, weight)) in active.iter().enumerate() {
        let v4 = slot >> 1;
        let lane = (slot & 1) << 1;
        pairs[v4][lane] = t_idx as f32;
        pairs[v4][lane + 1] = weight;
    }
    let count = u32::try_from(active.len()).unwrap_or(0);
    (pairs, count)
}

/// One live O(1) structural mutation applied to a resident [`Scene`] without full re-import.
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde-wire", derive(Serialize))]
#[cfg_attr(feature = "serde-wire", serde(tag = "op", rename_all = "snake_case"))]
pub enum SceneMutation {
    AddMaterial {
        material: Box<Material>,
    },
    AddGeometry {
        vertices: Vec<f32>,
        indices: Vec<u32>,
    },
    AddInstance {
        geometry: usize,
        material: usize,
        transform: [f32; 16],
        state: Option<InstanceState>,
    },
    RemoveInstance {
        index: usize,
    },
    SetInstanceMaterial {
        index: usize,
        material: usize,
    },
    SetInstanceVisible {
        index: usize,
        visible: bool,
    },
    SetInstanceState {
        index: usize,
        state: InstanceState,
    },
    /// Toggle an `InstancedMesh` subrange `[start .. start + count]` so only the first
    /// `active_count` instances draw while keeping `[active_count .. count]` hidden in O(1).
    SetInstanceRangeVisible {
        start: usize,
        count: usize,
        active_count: usize,
    },
    /// Attach or replace a per-vertex (`divisor == 0`) or per-instance (`divisor >= 1`)
    /// custom `vec4` attribute stream on `geometries[geometry]` at `slot` (`0..4`).
    SetGeometryCustomAttr {
        geometry: usize,
        slot: usize,
        attr: CustomVertexAttr,
    },
    /// Restrict drawing of `geometries[geometry]` to index subrange `[start .. start + count]`
    /// in O(1) without reallocating buffers (matches `BufferGeometry.setDrawRange`).
    SetGeometryDrawRange {
        geometry: usize,
        start: usize,
        count: usize,
    },
    /// Sub-upload a contiguous slice of indices into `geometries[geometry]` starting at `offset`
    /// (for frustum-culled arena index streaming like Shibuya `CityIndex`).
    UpdateGeometryIndices {
        geometry: usize,
        offset: usize,
        indices: Vec<u32>,
    },
    /// Compact 6-float (`24 B/vert`: `[px, py, pz, nx, ny, nz]`) streaming position+normal update
    /// for 120 Hz XPBD cloth/ribbons, preserving UVs and vertex colors untouched.
    UpdateGeometryPosNormal {
        geometry: usize,
        vertex_offset: usize,
        data: Vec<f32>,
    },
    /// Query live committed world-space 4x4 bone socket matrices for `actor_id` (empty `nodes`
    /// returns all skeleton nodes in order). Results are returned in [`MutationReceipt::bone_worlds`].
    QueryBoneWorlds {
        actor_id: usize,
        nodes: Vec<usize>,
    },
    /// Bind a scene `instance` (e.g. weapon, wing, hat) to track a live skeleton bone `node` on
    /// `actor_id` with an optional local `offset` matrix, updating automatically on every pose/step.
    AttachInstanceToBone {
        instance: usize,
        actor_id: usize,
        node: usize,
        offset: Option<[f32; 16]>,
    },
    /// Detach `instance` from any bone socket binding.
    DetachInstanceFromBone {
        instance: usize,
    },
}

#[cfg(feature = "serde-wire")]
enum MaterialOrIndex {
    Obj(Box<Material>),
    Idx(usize),
}

#[cfg(feature = "serde-wire")]
impl<'de> Deserialize<'de> for MaterialOrIndex {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct Vis;
        impl<'de> serde::de::Visitor<'de> for Vis {
            type Value = MaterialOrIndex;
            fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                f.write_str("material index or material object")
            }
            fn visit_u64<E: serde::de::Error>(self, v: u64) -> Result<Self::Value, E> {
                usize::try_from(v)
                    .map(MaterialOrIndex::Idx)
                    .map_err(|_| E::custom("material index out of range"))
            }
            fn visit_map<A: serde::de::MapAccess<'de>>(
                self,
                map: A,
            ) -> Result<Self::Value, A::Error> {
                let mat = Material::deserialize(serde::de::value::MapAccessDeserializer::new(map))?;
                Ok(MaterialOrIndex::Obj(Box::new(mat)))
            }
        }
        deserializer.deserialize_any(Vis)
    }
}

#[cfg(feature = "serde-wire")]
impl<'de> Deserialize<'de> for SceneMutation {
    #[allow(clippy::too_many_lines)]
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        #[cfg_attr(feature = "serde-wire", derive(Deserialize))]
        struct Wire {
            op: String,
            material: Option<MaterialOrIndex>,
            vertices: Option<Vec<f32>>,
            indices: Option<Vec<u32>>,
            geometry: Option<usize>,
            transform: Option<[f32; 16]>,
            state: Option<InstanceState>,
            index: Option<usize>,
            visible: Option<bool>,
            start: Option<usize>,
            count: Option<usize>,
            active_count: Option<usize>,
            slot: Option<usize>,
            attr: Option<CustomVertexAttr>,
            offset: Option<usize>,
            vertex_offset: Option<usize>,
            data: Option<Vec<f32>>,
            actor_id: Option<usize>,
            nodes: Option<Vec<usize>>,
            instance: Option<usize>,
            node: Option<usize>,
            bone_offset: Option<[f32; 16]>,
        }
        let w = Wire::deserialize(deserializer)?;
        let miss = |f: &'static str| serde::de::Error::missing_field(f);
        match w.op.as_str() {
            "add_material" => match w.material {
                Some(MaterialOrIndex::Obj(material)) => Ok(Self::AddMaterial { material }),
                _ => Err(miss("material")),
            },
            "add_geometry" => Ok(Self::AddGeometry {
                vertices: w.vertices.ok_or_else(|| miss("vertices"))?,
                indices: w.indices.ok_or_else(|| miss("indices"))?,
            }),
            "add_instance" => {
                let Some(MaterialOrIndex::Idx(material)) = w.material else {
                    return Err(miss("material"));
                };
                Ok(Self::AddInstance {
                    geometry: w.geometry.ok_or_else(|| miss("geometry"))?,
                    material,
                    transform: w.transform.unwrap_or_else(default_identity_mat4),
                    state: w.state,
                })
            }
            "remove_instance" => Ok(Self::RemoveInstance {
                index: w.index.ok_or_else(|| miss("index"))?,
            }),
            "set_instance_material" => {
                let Some(MaterialOrIndex::Idx(material)) = w.material else {
                    return Err(miss("material"));
                };
                Ok(Self::SetInstanceMaterial {
                    index: w.index.ok_or_else(|| miss("index"))?,
                    material,
                })
            }
            "set_instance_visible" => Ok(Self::SetInstanceVisible {
                index: w.index.ok_or_else(|| miss("index"))?,
                visible: w.visible.ok_or_else(|| miss("visible"))?,
            }),
            "set_instance_state" => Ok(Self::SetInstanceState {
                index: w.index.ok_or_else(|| miss("index"))?,
                state: w.state.ok_or_else(|| miss("state"))?,
            }),
            "set_instance_range_visible" => Ok(Self::SetInstanceRangeVisible {
                start: w.start.ok_or_else(|| miss("start"))?,
                count: w.count.ok_or_else(|| miss("count"))?,
                active_count: w.active_count.ok_or_else(|| miss("active_count"))?,
            }),
            "set_geometry_custom_attr" => Ok(Self::SetGeometryCustomAttr {
                geometry: w.geometry.ok_or_else(|| miss("geometry"))?,
                slot: w.slot.ok_or_else(|| miss("slot"))?,
                attr: w.attr.ok_or_else(|| miss("attr"))?,
            }),
            "set_geometry_draw_range" => Ok(Self::SetGeometryDrawRange {
                geometry: w.geometry.ok_or_else(|| miss("geometry"))?,
                start: w.start.unwrap_or(0),
                count: w.count.ok_or_else(|| miss("count"))?,
            }),
            "update_geometry_indices" => Ok(Self::UpdateGeometryIndices {
                geometry: w.geometry.ok_or_else(|| miss("geometry"))?,
                offset: w.offset.unwrap_or(0),
                indices: w.indices.ok_or_else(|| miss("indices"))?,
            }),
            "update_geometry_pos_normal" => Ok(Self::UpdateGeometryPosNormal {
                geometry: w.geometry.ok_or_else(|| miss("geometry"))?,
                vertex_offset: w.vertex_offset.unwrap_or(0),
                data: w.data.ok_or_else(|| miss("data"))?,
            }),
            "query_bone_worlds" => Ok(Self::QueryBoneWorlds {
                actor_id: w.actor_id.ok_or_else(|| miss("actor_id"))?,
                nodes: w.nodes.unwrap_or_default(),
            }),
            "attach_instance_to_bone" => Ok(Self::AttachInstanceToBone {
                instance: w.instance.ok_or_else(|| miss("instance"))?,
                actor_id: w.actor_id.ok_or_else(|| miss("actor_id"))?,
                node: w.node.ok_or_else(|| miss("node"))?,
                offset: w.bone_offset.or(w.transform),
            }),
            "detach_instance_from_bone" => Ok(Self::DetachInstanceFromBone {
                instance: w.instance.ok_or_else(|| miss("instance"))?,
            }),
            other => Err(serde::de::Error::custom(format!(
                "unknown scene mutation op '{other}'"
            ))),
        }
    }
}

#[cfg(feature = "serde-wire")]
fn default_identity_mat4() -> [f32; 16] {
    Mat4::IDENTITY.to_cols_array()
}

/// Handles allocated and socket queries answered during one [`SceneMutation`] batch.
#[derive(Clone, Debug, Default, PartialEq)]
#[cfg_attr(feature = "serde-wire", derive(Serialize, Deserialize))]
pub struct MutationReceipt {
    pub geometry_ids: Vec<usize>,
    pub material_ids: Vec<usize>,
    pub instance_ids: Vec<usize>,
    #[cfg_attr(
        feature = "serde-wire",
        serde(default, skip_serializing_if = "Vec::is_empty")
    )]
    pub bone_worlds: Vec<[f32; 16]>,
}

/// Descriptor for attaching a live GPU-skinned mesh onto either an existing actor skeleton
/// (`actor_id: Some(..)`) or a standalone live bone palette (`actor_id: None`, driven via
/// `setSkinMatrices(skin_id, matrices)`).
#[derive(Clone, Debug, Default, PartialEq)]
#[cfg_attr(feature = "serde-wire", derive(Serialize, Deserialize))]
#[cfg_attr(feature = "serde-wire", serde(default, deny_unknown_fields))]
pub struct SidecarSkinSpec {
    /// Material index in `scene.materials` for the attached instance.
    pub material: usize,
    /// Optional parent actor whose live skeleton drives this sidecar mesh.
    pub actor_id: Option<usize>,
    /// Optional source skin index within `actor_id`'s [`crate::Rig`] (defaults to `0`).
    pub skin_id: Option<usize>,
    /// Optional per-joint skeleton node indices in `actor_id`'s [`crate::Rig`] when binding
    /// custom sidecar joints directly to rig nodes (paired with `inverse_bind_matrices`).
    pub joint_nodes: Vec<usize>,
    /// Optional flattened column-major inverse bind matrices (`16 * joint_nodes.len()` floats).
    pub inverse_bind_matrices: Vec<f32>,
    /// Joint count for standalone GPU skinning when `actor_id` is `None` (`1..=256`).
    pub joint_count: Option<usize>,
    /// World transform of the newly created instance (defaults to identity).
    pub transform: Option<[f32; 16]>,
    /// Optional initial visibility, render layer bitmask, and render order.
    pub state: Option<InstanceState>,
}

/// Handles returned by `attachSkinnedMesh`.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
#[cfg_attr(feature = "serde-wire", derive(Serialize, Deserialize))]
pub struct SidecarSkinReceipt {
    pub geometry_id: usize,
    pub instance_id: usize,
    /// Standalone GPU skin handle (`Some(id)` for standalone skins; `None` when bound to an actor).
    pub skin_id: Option<usize>,
}

/// Screen-space `16x12` tile light culling bitmask grid supporting up to [`MAX_SCENE_LIGHTS`] lights.
///
/// Tiles are stored in row-major `NDC` order: `index = ty * TILE_GRID_X + tx`, where `tx = 0` is
/// the left edge (`ndc_x = -1`), `tx = TILE_GRID_X - 1` is the right edge (`ndc_x = +1`),
/// `ty = 0` is the bottom edge (`ndc_y = -1`), and `ty = TILE_GRID_Y - 1` is the top edge
/// (`ndc_y = +1`). Each tile packs 128 light bits across `[u32; 4]` (`word = i / 32`, `bit = i % 32`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TileLightGrid {
    pub masks: [[u32; 4]; TILE_GRID_X * TILE_GRID_Y],
    pub active_count: usize,
}

impl Default for TileLightGrid {
    fn default() -> Self {
        Self {
            masks: [[0; 4]; TILE_GRID_X * TILE_GRID_Y],
            active_count: 0,
        }
    }
}

impl TileLightGrid {
    /// Return the 128-bit mask `[u32; 4]` for tile `(tx, ty)`, or zeros if out of bounds.
    #[must_use]
    pub fn tile_mask(&self, tx: usize, ty: usize) -> [u32; 4] {
        if tx < TILE_GRID_X && ty < TILE_GRID_Y {
            self.masks[ty * TILE_GRID_X + tx]
        } else {
            [0; 4]
        }
    }

    /// Returns `true` if `light_idx` affects tile `(tx, ty)`.
    #[must_use]
    pub fn tile_has_light(&self, tx: usize, ty: usize, light_idx: usize) -> bool {
        if tx >= TILE_GRID_X || ty >= TILE_GRID_Y || light_idx >= MAX_SCENE_LIGHTS {
            return false;
        }
        let word = light_idx >> 5;
        let bit = 1_u32 << (light_idx & 31);
        (self.masks[ty * TILE_GRID_X + tx][word] & bit) != 0
    }

    /// Return the number of lights active in tile `(tx, ty)`.
    #[must_use]
    pub fn tile_light_count(&self, tx: usize, ty: usize) -> u32 {
        let mask = self.tile_mask(tx, ty);
        mask[0].count_ones() + mask[1].count_ones() + mask[2].count_ones() + mask[3].count_ones()
    }
}

fn project_axis_tangent_bounds(
    coord: f32,
    depth: f32,
    radius: f32,
    proj_axis: f32,
    proj_z_off: f32,
    w_scale: f32,
) -> (f32, f32) {
    let dist_sq = coord * coord + depth * depth;
    let rad_sq = radius * radius;
    if dist_sq <= rad_sq {
        return (-1.0, 1.0);
    }
    let tangent = (dist_sq - rad_sq).sqrt();
    let lo_num = coord * tangent - depth * radius;
    let lo_den = depth * tangent + coord * radius;
    let hi_num = coord * tangent + depth * radius;
    let hi_den = depth * tangent - coord * radius;

    let inv_w = 1.0 / w_scale;
    let lo_raw = if lo_den > 1e-6 {
        (proj_axis * (lo_num / lo_den) + proj_z_off) * inv_w
    } else {
        -1.0
    };
    let hi_raw = if hi_den > 1e-6 {
        (proj_axis * (hi_num / hi_den) + proj_z_off) * inv_w
    } else {
        1.0
    };
    if proj_axis >= 0.0 {
        (lo_raw, hi_raw)
    } else {
        (hi_raw, lo_raw)
    }
}

fn project_sphere_ndc_aabb(
    center_view: Vec3,
    radius: f32,
    proj: Mat4,
) -> Option<(f32, f32, f32, f32)> {
    if !center_view.is_finite() || !radius.is_finite() || radius <= 0.0 {
        return None;
    }

    let is_perspective = proj.z_axis.w.abs() > 1e-6 && proj.w_axis.w.abs() < 1e-6;
    if is_perspective {
        let sign_z = if proj.z_axis.w < 0.0 {
            -1.0_f32
        } else {
            1.0_f32
        };
        let z_fwd = center_view.z * sign_z;
        if z_fwd + radius <= 0.0 {
            return None;
        }
        // Standard forward-Z finite far plane cull (valid for both 0..1 WebGPU and -1..1 GL).
        let nearest_fwd = z_fwd - radius;
        if nearest_fwd > 0.0 && proj.z_axis.z * sign_z > 0.0 {
            let near_z_view = nearest_fwd * sign_z;
            let clip_z = proj.z_axis.z * near_z_view + proj.w_axis.z;
            let clip_w = proj.z_axis.w * near_z_view;
            if clip_w > 0.0 && clip_z > clip_w {
                return None;
            }
        }
        let w_scale = proj.z_axis.w * sign_z;
        if w_scale.abs() <= 1e-6 {
            return Some((-1.0, 1.0, -1.0, 1.0));
        }
        let (min_x, max_x) = project_axis_tangent_bounds(
            center_view.x,
            z_fwd,
            radius,
            proj.x_axis.x,
            proj.z_axis.x * sign_z,
            w_scale,
        );
        let (min_y, max_y) = project_axis_tangent_bounds(
            center_view.y,
            z_fwd,
            radius,
            proj.y_axis.y,
            proj.z_axis.y * sign_z,
            w_scale,
        );
        if max_x < -1.0
            || min_x > 1.0
            || max_y < -1.0
            || min_y > 1.0
            || min_x > max_x
            || min_y > max_y
        {
            return None;
        }
        return Some((min_x, max_x, min_y, max_y));
    }

    project_general_aabb_ndc(center_view, radius, proj)
}

fn project_general_aabb_ndc(
    center_view: Vec3,
    radius: f32,
    proj: Mat4,
) -> Option<(f32, f32, f32, f32)> {
    let mut min_x = f32::INFINITY;
    let mut max_x = f32::NEG_INFINITY;
    let mut min_y = f32::INFINITY;
    let mut max_y = f32::NEG_INFINITY;
    let mut any_in_front = false;
    let mut any_behind = false;
    let mut all_beyond_far = true;
    for sx in [-radius, radius] {
        for sy in [-radius, radius] {
            for sz in [-radius, radius] {
                let corner = Vec3::new(center_view.x + sx, center_view.y + sy, center_view.z + sz);
                let clip = proj * corner.extend(1.0);
                if !clip.is_finite() || clip.w <= 1e-6 {
                    any_behind = true;
                } else {
                    any_in_front = true;
                    let inv_w = 1.0 / clip.w;
                    let ndc_x = clip.x * inv_w;
                    let ndc_y = clip.y * inv_w;
                    let ndc_z = clip.z * inv_w;
                    min_x = min_x.min(ndc_x);
                    max_x = max_x.max(ndc_x);
                    min_y = min_y.min(ndc_y);
                    max_y = max_y.max(ndc_y);
                    if ndc_z <= 1.0 {
                        all_beyond_far = false;
                    }
                }
            }
        }
    }
    if !any_in_front {
        return None;
    }
    if any_behind {
        return Some((-1.0, 1.0, -1.0, 1.0));
    }
    if all_beyond_far
        || max_x < -1.0
        || min_x > 1.0
        || max_y < -1.0
        || min_y > 1.0
        || min_x > max_x
        || min_y > max_y
    {
        return None;
    }
    Some((min_x, max_x, min_y, max_y))
}

#[inline]
#[allow(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss
)]
fn ndc_to_tile(ndc: f32, grid_dim: usize) -> usize {
    let clamped = ndc.clamp(-1.0, 1.0) * 0.5 + 0.5;
    let scaled = (clamped * (grid_dim as f32)).floor();
    let idx = if scaled <= 0.0 { 0 } else { scaled as usize };
    idx.min(grid_dim - 1)
}

/// Fill a caller-provided screen-space `grid_x x grid_y` tile light mask buffer (`[u32; 4]`
/// per tile, row-major in `NDC` order) for up to [`MAX_SCENE_LIGHTS`] dynamic lights.
pub fn build_tile_light_grid_into(
    lights: &[SceneLight],
    view: Mat4,
    proj: Mat4,
    grid_x: usize,
    grid_y: usize,
    masks: &mut [[u32; 4]],
) -> usize {
    let tile_count = grid_x.saturating_mul(grid_y);
    let out_len = tile_count.min(masks.len());
    let out = &mut masks[..out_len];
    out.fill([0; 4]);
    let active_count = lights.len().min(MAX_SCENE_LIGHTS);
    if active_count == 0 || grid_x == 0 || grid_y == 0 || out.len() < tile_count {
        return active_count;
    }

    let view_scale = view
        .x_axis
        .truncate()
        .length()
        .max(view.y_axis.truncate().length())
        .max(view.z_axis.truncate().length());
    let valid_matrices =
        view.is_finite() && proj.is_finite() && view_scale.is_finite() && view_scale > 1e-6;

    for (light_idx, light) in lights.iter().take(active_count).enumerate() {
        if !light.intensity.is_finite()
            || light.intensity <= 0.0
            || light.color.iter().all(|&c| !c.is_finite() || c <= 0.0)
        {
            continue;
        }
        let word = light_idx >> 5;
        let bit = 1_u32 << (light_idx & 31);

        let full_screen = !valid_matrices
            || match light.kind {
                LightKind::Directional => true,
                LightKind::Area => light.range <= 0.0,
                LightKind::Point | LightKind::Spot => false,
            };

        if full_screen {
            for tile in out.iter_mut() {
                tile[word] |= bit;
            }
            continue;
        }

        let world_radius = match light.kind {
            LightKind::Point | LightKind::Spot => light.range,
            LightKind::Area => {
                let half_diag = 0.5
                    * (light.area_width * light.area_width + light.area_height * light.area_height)
                        .sqrt();
                light.range + half_diag
            }
            LightKind::Directional => 0.0,
        };
        if !world_radius.is_finite() || world_radius <= 0.0 {
            continue;
        }

        let center_view = view.transform_point3(Vec3::from_array(light.position));
        let Some((min_x, max_x, min_y, max_y)) =
            project_sphere_ndc_aabb(center_view, world_radius * view_scale, proj)
        else {
            continue;
        };

        let tx0 = ndc_to_tile(min_x, grid_x);
        let tx1 = ndc_to_tile(max_x, grid_x);
        let ty0 = ndc_to_tile(min_y, grid_y);
        let ty1 = ndc_to_tile(max_y, grid_y);
        for ty in ty0..=ty1 {
            let row = ty * grid_x;
            for tx in tx0..=tx1 {
                out[row + tx][word] |= bit;
            }
        }
    }

    active_count
}

/// Build a conservative screen-space `16x12` [`TileLightGrid`] packing up to [`MAX_SCENE_LIGHTS`]
/// dynamic lights into `[u32; 4]` bitmasks per tile.
///
/// Directional lights mark every tile. Point, spot, and bounded area lights project their
/// bounding sphere conservatively into `NDC` (`[-1, 1] x [-1, 1]`) and mark only overlapping tiles.
#[must_use]
pub fn build_tile_light_grid(lights: &[SceneLight], view: Mat4, proj: Mat4) -> TileLightGrid {
    let mut masks = [[0; 4]; TILE_GRID_X * TILE_GRID_Y];
    let active_count =
        build_tile_light_grid_into(lights, view, proj, TILE_GRID_X, TILE_GRID_Y, &mut masks);
    TileLightGrid {
        masks,
        active_count,
    }
}

/// Delta buffers for one glTF 2.0 morph target on a [`Geometry`].
#[derive(Clone, Debug, Default, PartialEq)]
pub struct MorphTarget {
    pub positions: Vec<[f32; 3]>,
    pub normals: Vec<[f32; 3]>,
}

/// Rest vertex data and morph targets bound to one [`Scene::geometries`] entry.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct MorphTargetMesh {
    pub geometry: usize,
    pub base_positions: Vec<[f32; 3]>,
    pub base_normals: Vec<[f32; 3]>,
    pub targets: Vec<MorphTarget>,
    pub weights: Vec<f32>,
}

#[cfg(any(feature = "extras", feature = "glb-parse"))]
impl MorphTargetMesh {
    /// Validate morph target buffer lengths, geometry reference, and finite floats.
    ///
    /// # Errors
    /// Rejects out-of-range geometry indices, mismatched buffer lengths, and non-finite data.
    pub fn validate(&self, geometries: &[Geometry]) -> Result<()> {
        let geom = geometries
            .get(self.geometry)
            .ok_or_else(|| anyhow::anyhow!("invalid morph target geometry index"))?;
        let vcount = geom.vertices.len();
        check(
            self.base_positions.len() == vcount,
            "morph base_positions length mismatch",
        )?;
        check(
            self.base_normals.is_empty() || self.base_normals.len() == vcount,
            "morph base_normals length mismatch",
        )?;
        check(
            self.base_positions
                .iter()
                .chain(&self.base_normals)
                .flatten()
                .all(|v| v.is_finite()),
            "non-finite morph base data",
        )?;
        check(
            self.weights.iter().all(|w| w.is_finite()),
            "non-finite morph weights",
        )?;
        for target in &self.targets {
            check(
                target.positions.is_empty() || target.positions.len() == vcount,
                "morph target positions length mismatch",
            )?;
            check(
                target.normals.is_empty() || target.normals.len() == vcount,
                "morph target normals length mismatch",
            )?;
            check(
                target
                    .positions
                    .iter()
                    .chain(&target.normals)
                    .flatten()
                    .all(|v| v.is_finite()),
                "non-finite morph target delta",
            )?;
        }
        Ok(())
    }

    /// Evaluate morph target weights directly into `geom.vertices`.
    ///
    /// # Errors
    /// Rejects non-finite weights or mismatched vertex counts.
    pub fn apply_weights(&mut self, geom: &mut Geometry, weights: &[f32]) -> Result<()> {
        check(
            weights.iter().all(|w| w.is_finite()),
            "non-finite morph weights",
        )?;
        let vcount = geom.vertices.len();
        check(
            self.base_positions.len() == vcount,
            "morph base_positions length mismatch",
        )?;
        self.weights.clear();
        self.weights.resize(self.targets.len(), 0.0);
        let copy_len = weights.len().min(self.targets.len());
        self.weights[..copy_len].copy_from_slice(&weights[..copy_len]);

        let update_normals = self.base_normals.len() == vcount
            && self.targets.iter().any(|t| t.normals.len() == vcount);

        for (i, v) in geom.vertices.iter_mut().enumerate() {
            v.position = self.base_positions[i];
            if update_normals {
                v.normal = self.base_normals[i];
            }
        }
        for (target, &w) in self.targets.iter().zip(&self.weights) {
            if w.abs() <= f32::EPSILON {
                continue;
            }
            if target.positions.len() == vcount {
                for (v, dp) in geom.vertices.iter_mut().zip(&target.positions) {
                    v.position[0] += dp[0] * w;
                    v.position[1] += dp[1] * w;
                    v.position[2] += dp[2] * w;
                }
            }
            if update_normals && target.normals.len() == vcount {
                for (v, dn) in geom.vertices.iter_mut().zip(&target.normals) {
                    v.normal[0] += dn[0] * w;
                    v.normal[1] += dn[1] * w;
                    v.normal[2] += dn[2] * w;
                }
            }
        }
        if update_normals {
            for (i, v) in geom.vertices.iter_mut().enumerate() {
                let n = Vec3::from_array(v.normal);
                v.normal = if n.length_squared() > 1e-12 {
                    n.normalize().to_array()
                } else {
                    self.base_normals[i]
                };
            }
        }
        Ok(())
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub struct Instance {
    pub geometry: usize,
    pub material: usize,
    pub transform: Mat4,
}

/// Per-instance visibility, render-layer bitmask, and render-order state stored
/// sparsely in [`Scene::instance_states`] (zero overhead when omitted).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde-wire", derive(Serialize, Deserialize))]
#[cfg_attr(feature = "serde-wire", serde(default, deny_unknown_fields))]
pub struct InstanceState {
    pub visible: bool,
    pub layer_mask: u32,
    pub render_order: Option<i32>,
    pub cast_shadow: bool,
    pub frustum_culled: bool,
}

impl Default for InstanceState {
    fn default() -> Self {
        Self {
            visible: true,
            layer_mask: u32::MAX,
            render_order: None,
            cast_shadow: true,
            frustum_culled: true,
        }
    }
}

/// Custom per-vertex (`divisor == 0`) or per-instance (`divisor >= 1`) `vec4` attribute stream
/// bound at shader locations `13, 14, 15, 11`.
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde-wire", derive(Serialize, Deserialize))]
pub struct CustomVertexAttr {
    pub name: String,
    pub data: Vec<[f32; 4]>,
    /// Instance attribute divisor (`0` = per-vertex, `1` = per-instance, `N > 1` = advance once
    /// every `N` instances, matching WebGL 2 `vertexAttribDivisor` / Three.js `meshPerAttribute`).
    #[cfg_attr(feature = "serde-wire", serde(default))]
    pub divisor: u32,
}

impl CustomVertexAttr {
    /// Construct a [`CustomVertexAttr`] parsing an optional `@<divisor>` suffix on `raw_name`
    /// (e.g. `"aDecalMeta@1"` -> `name = "aDecalMeta", divisor = 1`, `"aDust@8"` -> `divisor = 8`,
    /// plain `"aInkHeadWeight"` -> `divisor = 0`).
    ///
    /// # Errors
    /// Rejects non-numeric or oversized (`> 65535`) divisors or empty base attribute names.
    pub fn from_name_and_data(raw_name: &str, data: Vec<[f32; 4]>) -> Result<Self> {
        let (name, divisor) = if let Some((base, suffix)) = raw_name.rsplit_once('@') {
            let d: u32 = suffix.parse().map_err(|_| {
                crate::mini_json::json_err("invalid custom attribute divisor: ", suffix)
            })?;
            check(d <= 65_535, "custom attribute divisor exceeds 65535")?;
            (base.to_string(), d)
        } else {
            (raw_name.to_string(), 0)
        };
        check(
            !name.is_empty() && name.len() <= 64,
            "invalid custom vertex attribute name",
        )?;
        Ok(Self {
            name,
            data,
            divisor,
        })
    }
}

/// Texel encoding format for [`Texture3D`] (`Data3DTexture`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde-wire", derive(Serialize, Deserialize))]
#[cfg_attr(feature = "serde-wire", serde(rename_all = "snake_case"))]
pub enum Texture3DFormat {
    #[default]
    Rgba8Unorm,
    Rgba16Float,
    Rg32Float,
}

impl Texture3DFormat {
    /// Byte size of one texel in this format.
    #[must_use]
    pub const fn bytes_per_texel(self) -> usize {
        match self {
            Self::Rgba8Unorm => 4,
            Self::Rgba16Float | Self::Rg32Float => 8,
        }
    }
}

/// Volumetric 3D texture (`Data3DTexture`) for 3D LUTs (e.g. `48^3` `tony-mc-mapface`)
/// and seamless 3D caustic/smoke volumes.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Texture3D {
    pub width: u32,
    pub height: u32,
    pub depth: u32,
    pub format: Texture3DFormat,
    pub data: Vec<u8>,
    pub wrap_u: SamplerWrap,
    pub wrap_v: SamplerWrap,
    pub wrap_w: SamplerWrap,
    pub filter: SamplerFilter,
}

impl Texture3D {
    /// Construct a 3D texture with standard `ClampToEdge` + `Linear` LUT sampling.
    #[must_use]
    pub fn new(
        width: u32,
        height: u32,
        depth: u32,
        format: Texture3DFormat,
        data: Vec<u8>,
    ) -> Self {
        Self {
            width,
            height,
            depth,
            format,
            data,
            wrap_u: SamplerWrap::ClampToEdge,
            wrap_v: SamplerWrap::ClampToEdge,
            wrap_w: SamplerWrap::ClampToEdge,
            filter: SamplerFilter::Linear,
        }
    }
    /// Validate dimensions (`1..=256` per axis) and byte length.
    ///
    /// # Errors
    /// Rejects zero or oversized dimensions or mismatched data buffer length.
    pub fn validate(&self) -> Result<()> {
        check(
            (1..=256).contains(&self.width)
                && (1..=256).contains(&self.height)
                && (1..=256).contains(&self.depth),
            "invalid 3D texture dimensions",
        )?;
        let expected = (self.width as usize)
            .checked_mul(self.height as usize)
            .and_then(|v| v.checked_mul(self.depth as usize))
            .and_then(|v| v.checked_mul(self.format.bytes_per_texel()))
            .ok_or_else(|| anyhow::anyhow!("3D texture byte size overflow"))?;
        check(
            self.data.len() == expected,
            "invalid 3D texture byte length",
        )?;
        Ok(())
    }
}

#[derive(Clone, Debug, Default)]
pub struct Scene {
    /// Added to the automatic orbit camera only. Legacy VRM faces negative Z.
    pub front_yaw: f32,
    pub geometries: Vec<Geometry>,
    pub textures: Vec<Texture>,
    /// Optional per-texture sampler and `RGBM` metadata parallel to [`Self::textures`].
    /// Entries beyond `texture_samplers.len()` default to [`TextureSampler::default`].
    pub texture_samplers: Vec<TextureSampler>,
    pub materials: Vec<Material>,
    pub instances: Vec<Instance>,
    pub warnings: Vec<String>,
    pub environment: EnvironmentConfig,
    pub morph_targets: Vec<MorphTargetMesh>,
    /// Sparse per-geometry GPU morph target buffers indexed by [`Instance::geometry`].
    /// Empty by default so scenes without GPU morph targets incur zero overhead.
    pub gpu_morph_targets: Vec<Option<MorphTargetData>>,
    /// Sparse per-instance visibility, render-layer bitmask, and render-order state.
    pub instance_states: Vec<InstanceState>,
    /// Sparse per-geometry custom vertex attributes (`a_custom0..a_custom2`).
    pub geometry_custom_attrs: Vec<Vec<CustomVertexAttr>>,
    /// Volumetric `Data3DTexture` table (`TEXTURE_3D` / `texture_3d`).
    pub textures_3d: Vec<Texture3D>,
    /// Optional GPU-compressed texture payloads parallel to [`Self::textures`] (KTX2/BC/ETC2/ASTC).
    pub compressed_textures: Vec<Option<crate::ktx2::CompressedTexture>>,
    /// Optional 2D texel format table parallel to [`Self::textures`] (defaults to [`TextureFormat2D::Rgba8`]).
    pub texture_formats: Vec<TextureFormat2D>,
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct Bounds {
    pub center: Vec3,
    pub half: Vec3,
}

impl Geometry {
    pub(crate) fn bounds(&self) -> Bounds {
        let (min, max) = self.vertices.iter().map(|v| Vec3::from(v.position)).fold(
            (Vec3::splat(f32::INFINITY), Vec3::splat(f32::NEG_INFINITY)),
            |(lo, hi), p| (lo.min(p), hi.max(p)),
        );
        Bounds {
            center: (max + min) * 0.5,
            half: (max - min) * 0.5,
        }
    }
}

#[inline]
pub(crate) fn affine(m: Mat4) -> bool {
    if !m.is_finite() || m.row(3) != glam::Vec4::W {
        return false;
    }
    let abs_det = glam::Mat3::from_mat4(m).determinant().abs();
    if abs_det > 1e-12 && abs_det < 1e12 {
        let max_entry = m
            .x_axis
            .abs()
            .max(m.y_axis.abs())
            .max(m.z_axis.abs())
            .max(m.w_axis.abs())
            .max_element();
        if max_entry < 1e7 {
            return true;
        }
    }
    m.inverse().is_finite()
}

impl Scene {
    /// Check all ranges before changing the resident scene.
    /// # Errors
    /// Rejects invalid resource references, non-finite geometry and excess data.
    #[inline(never)]
    pub fn validate(&self) -> Result<()> {
        check(self.front_yaw.is_finite(), "invalid scene orientation")?;
        check(!self.instances.is_empty(), "scene has no mesh instances")?;
        check(self.instances.len() <= 1_000_000, "too many instances")?;
        for g in &self.geometries {
            check(
                !g.vertices.is_empty() && g.vertices.len() <= 2_000_000,
                "invalid vertex count",
            )?;
            check(
                !g.indices.is_empty()
                    && g.indices.len() <= 9_000_000
                    && g.indices.len().is_multiple_of(3),
                "invalid triangle count",
            )?;
            check(
                g.indices.iter().all(|i| (*i as usize) < g.vertices.len()),
                "index outside geometry",
            )?;
            check_finite(bytemuck::cast_slice(&g.vertices), "non-finite vertex")?;
        }
        check(
            self.compressed_textures.len() <= self.textures.len()
                && self.texture_formats.len() <= self.textures.len()
                && self.texture_samplers.len() <= self.textures.len(),
            "texture metadata exceeds textures length",
        )?;
        for (tex_idx, t) in self.textures.iter().enumerate() {
            let fmt = self.texture_format(tex_idx);
            if let Some(ct) = self
                .compressed_textures
                .get(tex_idx)
                .and_then(Option::as_ref)
            {
                ct.validate()?;
                check(
                    t.width == ct.width
                        && t.height == ct.height
                        && (t.rgba.is_empty() || t.rgba.len() == (4 * t.width * t.height) as usize),
                    "invalid compressed texture companion metadata",
                )?;
            } else {
                let expected = usize::try_from(
                    u64::from(t.width) * u64::from(t.height) * (fmt.bytes_per_pixel() as u64),
                )
                .unwrap_or(usize::MAX);
                check(
                    (1..=4096).contains(&t.width)
                        && (1..=4096).contains(&t.height)
                        && t.rgba.len() == expected,
                    "invalid 2D texture buffer length",
                )?;
            }
        }
        for m in &self.materials {
            m.validate(self.textures.len())?;
        }
        for i in &self.instances {
            check(
                i.geometry < self.geometries.len() && i.material < self.materials.len(),
                "invalid instance reference",
            )?;
            check(affine(i.transform), "singular or invalid transform")?;
        }
        self.environment.validate()?;
        self.validate_extensions()
    }

    fn validate_extensions(&self) -> Result<()> {
        if let Some(tex_idx) = self.environment.hdr_env_texture {
            check(
                tex_idx < self.textures.len(),
                "invalid hdr_env_texture index",
            )?;
        }
        if let Some(mat_idx) = self.environment.override_material {
            check(
                mat_idx < self.materials.len(),
                "invalid override_material index",
            )?;
        }
        for tex3d in &self.textures_3d {
            tex3d.validate()?;
        }
        check(
            self.instance_states.len() <= self.instances.len(),
            "instance_states exceeds instances length",
        )?;
        check(
            self.geometry_custom_attrs.len() <= self.geometries.len(),
            "geometry_custom_attrs exceeds geometries length",
        )?;
        for (geom_idx, attrs) in self.geometry_custom_attrs.iter().enumerate() {
            check(
                attrs.len() <= crate::MAX_CUSTOM_VERTEX_ATTRS,
                "geometry custom_attrs exceeds maximum",
            )?;
            let vc = self.geometries[geom_idx].vertices.len();
            for attr in attrs {
                check(
                    !attr.name.is_empty() && attr.name.len() <= 64,
                    "invalid custom vertex attribute name",
                )?;
                check(
                    attr.divisor <= 65_535,
                    "custom vertex attribute divisor exceeds 65535",
                )?;
                if attr.divisor == 0 {
                    check(
                        attr.data.len() == vc,
                        "custom vertex attribute length mismatch",
                    )?;
                } else {
                    check(
                        !attr.data.is_empty() && attr.data.len() <= 1_000_000,
                        "custom instance attribute length out of range",
                    )?;
                }
                check(
                    attr.data.iter().flatten().all(|v| v.is_finite()),
                    "non-finite custom vertex attribute",
                )?;
            }
        }
        #[cfg(feature = "extras")]
        for morph in &self.morph_targets {
            morph.validate(&self.geometries)?;
        }
        check(
            self.gpu_morph_targets.len() <= self.geometries.len(),
            "gpu_morph_targets exceeds geometries length",
        )?;
        for (geom_idx, morph) in self.gpu_morph_targets.iter().enumerate() {
            if let Some(data) = morph {
                data.validate(self.geometries[geom_idx].vertices.len())?;
            }
        }
        Ok(())
    }

    /// Return the [`InstanceState`] for `self.instances[index]`, falling back to
    /// [`InstanceState::default`] when omitted.
    #[must_use]
    pub fn instance_state(&self, index: usize) -> InstanceState {
        self.instance_states.get(index).copied().unwrap_or_default()
    }

    /// Returns `true` when any instance carries non-default visibility, layer mask, or render order.
    #[must_use]
    pub fn has_custom_instance_states(&self) -> bool {
        self.instance_states
            .iter()
            .any(|s| *s != InstanceState::default())
    }

    /// Update an instance's visibility/layer/render-order state in O(1).
    ///
    /// # Errors
    /// Rejects an out-of-range instance index.
    pub fn set_instance_state(&mut self, index: usize, state: InstanceState) -> Result<()> {
        check(index < self.instances.len(), "unknown instance index")?;
        if self.instance_states.len() <= index {
            self.instance_states
                .resize(index + 1, InstanceState::default());
        }
        self.instance_states[index] = state;
        Ok(())
    }

    /// Effective render order for instance `index` (`instance_state.render_order` overriding `material.render_order`).
    #[must_use]
    pub fn effective_render_order(&self, index: usize) -> i32 {
        self.instance_state(index)
            .render_order
            .unwrap_or_else(|| self.materials[self.instances[index].material].render_order)
    }

    /// Attach or replace a named custom per-vertex (`divisor == 0`) or per-instance
    /// (`divisor >= 1`) `vec4` attribute stream on `self.geometries[geom_idx]`.
    ///
    /// # Errors
    /// Rejects invalid geometry index, mismatched vertex count (for `divisor == 0`),
    /// empty/oversized instance streams, non-finite values, or exceeding 4 streams.
    pub fn set_geometry_custom_attr(
        &mut self,
        geom_idx: usize,
        slot: usize,
        attr: CustomVertexAttr,
    ) -> Result<()> {
        const DEFAULT_NAMES: [&str; 4] = ["a_custom0", "a_custom1", "a_custom2", "a_custom3"];
        check(geom_idx < self.geometries.len(), "unknown geometry index")?;
        check(
            slot < crate::MAX_CUSTOM_VERTEX_ATTRS,
            "custom vertex attribute slot out of range",
        )?;
        check(
            !attr.name.is_empty() && attr.name.len() <= 64,
            "invalid custom vertex attribute name",
        )?;
        check(
            attr.divisor <= 65_535,
            "custom vertex attribute divisor exceeds 65535",
        )?;
        let vc = self.geometries[geom_idx].vertices.len();
        if attr.divisor == 0 {
            check(
                attr.data.len() == vc,
                "custom vertex attribute length mismatch",
            )?;
        } else {
            check(
                !attr.data.is_empty() && attr.data.len() <= 1_000_000,
                "custom instance attribute length out of range",
            )?;
        }
        check(
            attr.data.iter().flatten().all(|v| v.is_finite()),
            "non-finite custom vertex attribute",
        )?;
        if self.geometry_custom_attrs.len() <= geom_idx {
            self.geometry_custom_attrs
                .resize_with(geom_idx + 1, Vec::new);
        }
        let attrs = &mut self.geometry_custom_attrs[geom_idx];
        while attrs.len() <= slot {
            let idx = attrs.len();
            attrs.push(CustomVertexAttr {
                name: DEFAULT_NAMES
                    .get(idx)
                    .copied()
                    .unwrap_or("a_custom")
                    .to_owned(),
                data: vec![[0.0; 4]; vc],
                divisor: 0,
            });
        }
        attrs[slot] = attr;
        Ok(())
    }

    /// Append a [`Texture3D`] (`Data3DTexture`) and return its index.
    ///
    /// # Errors
    /// Rejects invalid dimensions or mismatched byte length.
    pub fn push_texture_3d(&mut self, texture: Texture3D) -> Result<usize> {
        texture.validate()?;
        let index = self.textures_3d.len();
        self.textures_3d.push(texture);
        Ok(index)
    }

    /// Return the [`TextureSampler`] for `self.textures[index]`, falling back to
    /// [`TextureSampler::default`] when omitted.
    #[must_use]
    pub fn texture_sampler(&self, index: usize) -> TextureSampler {
        self.texture_samplers
            .get(index)
            .copied()
            .unwrap_or_default()
    }

    /// Assign [`TextureSampler`] metadata for `self.textures[index]`.
    ///
    /// # Errors
    /// Rejects an out-of-range texture index.
    pub fn set_texture_sampler(&mut self, index: usize, sampler: TextureSampler) -> Result<()> {
        check(index < self.textures.len(), "unknown texture index")?;
        if self.texture_samplers.len() <= index {
            self.texture_samplers
                .resize(index + 1, TextureSampler::default());
        }
        self.texture_samplers[index] = sampler;
        Ok(())
    }

    /// Append a [`Texture`] together with its [`TextureSampler`] metadata and return its index.
    pub fn push_texture_with_sampler(
        &mut self,
        texture: Texture,
        sampler: TextureSampler,
    ) -> usize {
        let index = self.textures.len();
        self.textures.push(texture);
        if sampler != TextureSampler::default() || !self.texture_samplers.is_empty() {
            self.texture_samplers
                .resize(index, TextureSampler::default());
            self.texture_samplers.push(sampler);
        }
        index
    }

    /// Replace the pixel buffer and dimensions of an existing texture in place, preserving
    /// any attached [`TextureSampler`] metadata.
    ///
    /// # Errors
    /// Rejects unknown texture indices, dimensions outside `1..=4096`, or mismatched `RGBA8`
    /// byte lengths.
    pub fn update_texture(
        &mut self,
        index: usize,
        width: u32,
        height: u32,
        rgba: Vec<u8>,
    ) -> Result<()> {
        check(
            (1..=4096).contains(&width) && (1..=4096).contains(&height),
            "invalid texture dimensions",
        )?;
        let expected = usize::try_from(u64::from(width) * u64::from(height) * 4)
            .map_err(|_| anyhow::anyhow!("texture size overflow"))?;
        check(rgba.len() == expected, "invalid RGBA texture length")?;
        let slot = self
            .textures
            .get_mut(index)
            .ok_or_else(|| anyhow::anyhow!("unknown texture index"))?;
        slot.width = width;
        slot.height = height;
        slot.rgba = rgba;
        Ok(())
    }

    /// Apply morph target weights to one [`Scene::morph_targets`] entry.
    ///
    /// # Errors
    /// Rejects unknown morph entries, non-finite weights, or invalid geometry indices.
    #[cfg(feature = "extras")]
    pub fn apply_morph_weights(&mut self, morph_index: usize, weights: &[f32]) -> Result<()> {
        let morph = self
            .morph_targets
            .get_mut(morph_index)
            .ok_or_else(|| anyhow::anyhow!("unknown morph target mesh"))?;
        let geom = self
            .geometries
            .get_mut(morph.geometry)
            .ok_or_else(|| anyhow::anyhow!("invalid morph target geometry index"))?;
        morph.apply_weights(geom, weights)
    }

    /// Attach GPU [`MorphTargetData`] to `self.geometries[geom_idx]`.
    ///
    /// # Errors
    /// Rejects out-of-range geometry indices or invalid morph target buffer sizes/values.
    pub fn set_morph_targets(&mut self, geom_idx: usize, data: MorphTargetData) -> Result<()> {
        let geom = self
            .geometries
            .get(geom_idx)
            .ok_or_else(|| anyhow::anyhow!("unknown geometry index"))?;
        data.validate(geom.vertices.len())?;
        if self.gpu_morph_targets.len() <= geom_idx {
            self.gpu_morph_targets.resize(geom_idx + 1, None);
        }
        self.gpu_morph_targets[geom_idx] = Some(data);
        Ok(())
    }

    /// Update active GPU morph target weights for `self.geometries[geom_idx]`.
    ///
    /// # Errors
    /// Rejects non-finite weights or a geometry without attached [`MorphTargetData`].
    pub fn set_morph_weights(&mut self, geom_idx: usize, weights: &[f32]) -> Result<()> {
        check(
            weights.iter().all(|w| w.is_finite()),
            "non-finite morph target weights",
        )?;
        let morph = self
            .gpu_morph_targets
            .get_mut(geom_idx)
            .and_then(Option::as_mut)
            .ok_or_else(|| anyhow::anyhow!("geometry has no morph targets"))?;
        morph.weights.fill(0.0);
        let copy_len = weights.len().min(morph.target_count);
        morph.weights[..copy_len].copy_from_slice(&weights[..copy_len]);
        Ok(())
    }

    /// Return the 2D texel format for `tex_idx` (defaults to [`TextureFormat2D::Rgba8`]).
    #[must_use]
    pub fn texture_format(&self, tex_idx: usize) -> TextureFormat2D {
        self.texture_formats
            .get(tex_idx)
            .copied()
            .unwrap_or(TextureFormat2D::Rgba8)
    }

    /// Update an existing 2D scene texture with explicit [`TextureFormat2D`] bytes.
    ///
    /// # Errors
    /// Rejects unknown texture indices, dimensions outside `1..=4096`, or mismatched byte lengths.
    pub fn update_typed_texture(
        &mut self,
        index: usize,
        width: u32,
        height: u32,
        format: TextureFormat2D,
        data: Vec<u8>,
    ) -> Result<()> {
        check(
            (1..=4096).contains(&width) && (1..=4096).contains(&height),
            "invalid texture dimensions",
        )?;
        let expected = usize::try_from(
            u64::from(width) * u64::from(height) * (format.bytes_per_pixel() as u64),
        )
        .map_err(|_| anyhow::anyhow!("texture size overflow"))?;
        check(data.len() == expected, "invalid typed texture byte length")?;
        let tex = self
            .textures
            .get_mut(index)
            .ok_or_else(|| anyhow::anyhow!("unknown texture index"))?;
        tex.width = width;
        tex.height = height;
        tex.rgba = data;
        if format != TextureFormat2D::Rgba8 || !self.texture_formats.is_empty() {
            if self.texture_formats.len() <= index {
                self.texture_formats
                    .resize(index + 1, TextureFormat2D::Rgba8);
            }
            self.texture_formats[index] = format;
        }
        if let Some(slot) = self.compressed_textures.get_mut(index) {
            *slot = None;
        }
        Ok(())
    }

    /// Borrow the GPU-compressed payload for `tex_idx`, if present.
    #[must_use]
    pub fn compressed_texture_for(
        &self,
        tex_idx: usize,
    ) -> Option<&crate::ktx2::CompressedTexture> {
        self.compressed_textures
            .get(tex_idx)
            .and_then(Option::as_ref)
    }

    /// Append a GPU-compressed texture alongside an optional RGBA8 software fallback and return its ID.
    ///
    /// # Errors
    /// Rejects invalid compressed mip payloads.
    pub fn push_compressed_texture(
        &mut self,
        ct: crate::ktx2::CompressedTexture,
        fallback_rgba: Vec<u8>,
    ) -> Result<usize> {
        ct.validate()?;
        let id = self.textures.len();
        self.textures.push(Texture {
            width: ct.width,
            height: ct.height,
            rgba: fallback_rgba,
        });
        if self.compressed_textures.len() < id {
            self.compressed_textures.resize(id, None);
        }
        self.compressed_textures.push(Some(ct));
        Ok(id)
    }

    /// Borrow GPU [`MorphTargetData`] attached to `geom_idx`, if present.
    #[must_use]
    pub fn morph_targets_for(&self, geom_idx: usize) -> Option<&MorphTargetData> {
        self.gpu_morph_targets
            .get(geom_idx)
            .and_then(Option::as_ref)
    }

    /// Sub-update vertices `[vertex_offset .. vertex_offset + count]` of `self.geometries[geom_idx]`
    /// in place (for streaming 120 Hz cloth/ribbons) and return the refreshed local [`Bounds`].
    ///
    /// # Errors
    /// Rejects out-of-range geometry indices, invalid stride, out-of-bounds vertex ranges, or non-finite values.
    pub(crate) fn update_geometry_vertices(
        &mut self,
        geom_idx: usize,
        values: &[f32],
        vertex_offset: usize,
    ) -> Result<(Bounds, bool, bool)> {
        let geom = self
            .geometries
            .get_mut(geom_idx)
            .ok_or_else(|| anyhow::anyhow!("unknown geometry index"))?;
        let slice: &[Vertex] = bytemuck::try_cast_slice(values)
            .map_err(|_| anyhow::anyhow!("invalid vertex layout"))?;
        let end = vertex_offset
            .checked_add(slice.len())
            .ok_or_else(|| anyhow::anyhow!("vertex offset overflow"))?;
        check(
            end <= geom.vertices.len(),
            "vertex sub-upload exceeds geometry vertex count",
        )?;
        check(
            values.iter().all(|v| v.is_finite()),
            "non-finite vertex data",
        )?;
        let white_bits = [1.0f32.to_bits(); 4];
        let full_replace = vertex_offset == 0 && end == geom.vertices.len();
        let mut min = Vec3::splat(f32::INFINITY);
        let mut max = Vec3::splat(f32::NEG_INFINITY);
        let mut white = true;
        let mut has_normals = true;
        if full_replace {
            for v in slice {
                let pv = Vec3::from_array(v.position);
                min = min.min(pv);
                max = max.max(pv);
                if white && v.color.map(f32::to_bits) != white_bits {
                    white = false;
                }
                if has_normals && Vec3::from_array(v.normal).length_squared() < 1e-16 {
                    has_normals = false;
                }
            }
        }
        geom.vertices[vertex_offset..end].copy_from_slice(slice);
        if full_replace {
            let bounds = if slice.is_empty() {
                Bounds {
                    center: Vec3::ZERO,
                    half: Vec3::ZERO,
                }
            } else {
                Bounds {
                    center: (min + max) * 0.5,
                    half: (max - min) * 0.5,
                }
            };
            Ok((bounds, white, has_normals))
        } else {
            let all_w = geom
                .vertices
                .iter()
                .all(|v| v.color.map(f32::to_bits) == white_bits);
            let all_n = geom
                .vertices
                .iter()
                .all(|v| Vec3::from_array(v.normal).length_squared() >= 1e-16);
            Ok((geom.bounds(), all_w, all_n))
        }
    }

    /// Compact 6-float (`[px, py, pz, nx, ny, nz]`) streaming position+normal update for
    /// `self.geometries[geom_idx]` starting at `vertex_offset`, preserving UVs and vertex colors.
    ///
    /// # Errors
    /// Rejects out-of-range geometry indices, non-6-multiple payloads, out-of-bounds vertex ranges,
    /// or non-finite values.
    pub(crate) fn update_geometry_pos_normal(
        &mut self,
        geom_idx: usize,
        values: &[f32],
        vertex_offset: usize,
    ) -> Result<(Bounds, bool)> {
        let geom = self
            .geometries
            .get_mut(geom_idx)
            .ok_or_else(|| anyhow::anyhow!("unknown geometry index"))?;
        check(
            values.len().is_multiple_of(6),
            "compact pos+normal stream must be a multiple of 6 floats",
        )?;
        check(
            values.iter().all(|v| v.is_finite()),
            "non-finite pos+normal data",
        )?;
        let vert_n = values.len() / 6;
        let end = vertex_offset
            .checked_add(vert_n)
            .ok_or_else(|| anyhow::anyhow!("vertex offset overflow"))?;
        check(
            end <= geom.vertices.len(),
            "pos+normal sub-upload exceeds geometry vertex count",
        )?;
        for (dst, chunk) in geom.vertices[vertex_offset..end]
            .iter_mut()
            .zip(values.chunks_exact(6))
        {
            dst.position = [chunk[0], chunk[1], chunk[2]];
            dst.normal = [chunk[3], chunk[4], chunk[5]];
        }
        let all_n = geom
            .vertices
            .iter()
            .all(|v| Vec3::from_array(v.normal).length_squared() >= 1e-16);
        Ok((geom.bounds(), all_n))
    }

    /// Sub-upload a contiguous slice of indices into `self.geometries[geom_idx]` starting at
    /// `offset`, validating that every index stays within the geometry's vertex count.
    ///
    /// # Errors
    /// Rejects out-of-range geometry indices, out-of-bounds ranges, or invalid vertex indices.
    pub(crate) fn update_geometry_indices(
        &mut self,
        geom_idx: usize,
        offset: usize,
        indices: &[u32],
    ) -> Result<()> {
        let geom = self
            .geometries
            .get_mut(geom_idx)
            .ok_or_else(|| anyhow::anyhow!("unknown geometry index"))?;
        let end = offset
            .checked_add(indices.len())
            .ok_or_else(|| anyhow::anyhow!("index offset overflow"))?;
        check(
            end <= geom.indices.len(),
            "index sub-upload exceeds geometry index count",
        )?;
        let vc = geom.vertices.len();
        check(
            indices.iter().all(|&i| (i as usize) < vc),
            "index outside geometry vertex count",
        )?;
        geom.indices[offset..end].copy_from_slice(indices);
        Ok(())
    }

    /// Toggle visibility across an instanced range `[start .. start + count]` so `[start .. start + active_count]`
    /// are visible and `[start + active_count .. start + count]` are hidden in O(1).
    ///
    /// # Errors
    /// Rejects out-of-bounds ranges or `active_count > count`.
    pub fn set_instance_range_visible(
        &mut self,
        start: usize,
        count: usize,
        active_count: usize,
    ) -> Result<()> {
        let end = start
            .checked_add(count)
            .ok_or_else(|| anyhow::anyhow!("instance range overflow"))?;
        check(
            end <= self.instances.len() && active_count <= count,
            "invalid instance visibility range",
        )?;
        if self.instance_states.len() < self.instances.len() {
            self.instance_states
                .resize(self.instances.len(), InstanceState::default());
        }
        for i in 0..count {
            self.instance_states[start + i].visible = i < active_count;
        }
        Ok(())
    }

    /// The local AABBs are transformed using the absolute linear transform,
    /// so mirrored and non-uniformly scaled instances fit the same camera.
    pub(crate) fn extent(&self, bounds: &[Bounds]) -> Bounds {
        let mut min = Vec3::splat(f32::INFINITY);
        let mut max = -min;
        for i in &self.instances {
            let b = bounds[i.geometry];
            let c = i.transform.transform_point3(b.center);
            let e = glam::Mat3::from_mat4(i.transform).abs() * b.half;
            min = min.min(c - e);
            max = max.max(c + e);
        }
        Bounds {
            center: (max + min) * 0.5,
            half: (max - min) * 0.5,
        }
    }
    /// Make a local override. Edits to the old handle still affect all other users.
    /// # Errors
    /// Rejects missing instances or materials.
    pub fn local_material(&mut self, instance: usize) -> Result<usize> {
        let i = self
            .instances
            .get_mut(instance)
            .ok_or_else(|| anyhow::anyhow!("unknown instance"))?;
        let m = self
            .materials
            .get(i.material)
            .ok_or_else(|| anyhow::anyhow!("unknown material"))?
            .clone();
        i.material = self.materials.len();
        self.materials.push(m);
        Ok(i.material)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn sharing_is_explicit() {
        let mut scene = Scene {
            instances: vec![Instance::default(); 58],
            materials: vec![Material::default()],
            ..Scene::default()
        };
        let id = scene.local_material(0).unwrap();
        scene.materials[id].roughness = 0.1;
        assert_eq!(
            scene.instances.iter().filter(|v| v.material == 0).count(),
            57
        );
        assert!(scene.local_material(58).is_err());
    }
    #[test]
    fn invalid_input_fails() {
        let mut scene = Scene::default();
        assert!(scene.validate().is_err());
        scene.instances.push(Instance::default());
        scene.materials.push(Material::default());
        scene.geometries.push(Geometry {
            vertices: vec![Vertex::default(); 3],
            indices: vec![0, 1, 3],
        });
        assert!(scene.validate().is_err());
        scene.geometries[0].indices[2] = 2;
        scene.validate().unwrap();
        scene.instances[0].transform = Mat4::ZERO;
        assert!(scene.validate().is_err());
    }

    #[test]
    fn affine_fast_path_matches_exact_inverse_on_all_edge_cases() {
        let reference =
            |m: Mat4| m.is_finite() && m.row(3) == glam::Vec4::W && m.inverse().is_finite();
        let mut bad_row = Mat4::IDENTITY;
        bad_row.x_axis.w = 0.5;
        let mut huge_overflow = Mat4::from_scale(Vec3::new(1e30, 1e-30, 1.0));
        huge_overflow.w_axis = glam::Vec4::new(1e30, 0.0, 0.0, 1.0);
        let cases = [
            Mat4::IDENTITY,
            Mat4::ZERO,
            Mat4::from_translation(Vec3::new(100.0, -50.0, 25.0)),
            Mat4::from_scale(Vec3::new(-1.0, 2.5, 0.25)),
            Mat4::from_scale(Vec3::splat(1e-6)),
            Mat4::from_scale(Vec3::splat(1e6)),
            Mat4::from_scale(Vec3::new(1.0, 0.0, 1.0)),
            Mat4::from_scale(Vec3::new(2e38, 1.0, 1.0)),
            bad_row,
            huge_overflow,
            Mat4::from_translation(Vec3::new(f32::NAN, 0.0, 0.0)),
            Mat4::from_translation(Vec3::new(f32::INFINITY, 0.0, 0.0)),
        ];
        for m in cases {
            assert_eq!(affine(m), reference(m), "mismatch on {m:?}");
        }
    }

    #[test]
    fn material_physical_defaults_and_validation() {
        let def = Material::default();
        assert!(!def.has_physical());
        def.validate(0).unwrap();

        let partial: Material = serde_json::from_str(r#"{"clearcoat": 0.75}"#).unwrap();
        assert!(partial.has_physical());
        assert!((partial.clearcoat - 0.75).abs() < 1e-6);
        assert!((partial.clearcoat_roughness - 0.1).abs() < 1e-6);
        assert!((partial.ior - 1.5).abs() < 1e-6);
        assert!((partial.occlusion_strength - 1.0).abs() < 1e-6);
        partial.validate(0).unwrap();

        assert!(
            Material {
                clearcoat: 1.2,
                ..Material::default()
            }
            .validate(0)
            .is_err()
        );
        assert!(
            Material {
                clearcoat_roughness: 0.01,
                ..Material::default()
            }
            .validate(0)
            .is_err()
        );
        assert!(
            Material {
                sheen_color: [-0.1, 0.0, 0.0],
                ..Material::default()
            }
            .validate(0)
            .is_err()
        );
        assert!(
            Material {
                sheen_roughness: f32::NAN,
                ..Material::default()
            }
            .validate(0)
            .is_err()
        );
        assert!(
            Material {
                transmission: -0.01,
                ..Material::default()
            }
            .validate(0)
            .is_err()
        );
        assert!(
            Material {
                ior: 0.9,
                ..Material::default()
            }
            .validate(0)
            .is_err()
        );
        assert!(
            Material {
                iridescence: 2.0,
                ..Material::default()
            }
            .validate(0)
            .is_err()
        );

        let occluded = Material {
            occlusion: Some(TextureRef {
                texture: 0,
                ..TextureRef::default()
            }),
            ..Material::default()
        };
        assert!(occluded.has_physical());
        assert!(occluded.validate(0).is_err());
        occluded.validate(1).unwrap();
    }

    #[test]
    fn environment_and_lights_validate_and_roundtrip_json() {
        let env = EnvironmentConfig::default();
        assert!(env.is_legacy_default());
        assert!(!env.needs_finish_pro());
        env.validate().unwrap();

        let dir = SceneLight::directional([-1.0, -2.0, -1.0], [1.0, 0.95, 0.9], 2.5);
        assert!((Vec3::from_array(dir.direction).length() - 1.0).abs() < 1e-5);
        dir.validate().unwrap();

        let pt = SceneLight::point([1.0, 2.0, 3.0], [0.2, 0.8, 1.0], 5.0, 12.0);
        pt.validate().unwrap();

        let spot = SceneLight::spot(
            [0.0, 5.0, 0.0],
            [0.0, -1.0, 0.0],
            [1.0, 0.6, 0.2],
            8.0,
            20.0,
            0.25,
            0.5,
        );
        spot.validate().unwrap();

        let custom = EnvironmentConfig {
            lights: vec![dir, pt, spot],
            ambient_sky: [0.2, 0.3, 0.5],
            ambient_ground: [0.1, 0.08, 0.06],
            ambient_intensity: 0.4,
            ibl_intensity: 1.0,
            ibl_preset: IBL_SKY,
            fog_mode: FogMode::Exp2,
            fog_density: 0.03,
            sky_mode: SkyMode::Atmospheric,
            bloom_intensity: 0.5,
            tonemap: TonemapMode::AgX,
            exposure: 1.15,
            vignette: 0.2,
            chromatic_aberration: 0.002,
            ..EnvironmentConfig::default()
        };
        assert!(!custom.is_legacy_default());
        assert!(custom.needs_finish_pro());
        custom.validate().unwrap();

        let json = serde_json::to_string(&custom).unwrap();
        let decoded: EnvironmentConfig = serde_json::from_str(&json).unwrap();
        assert_eq!(decoded, custom);

        // Verify alias acceptance for JS / Pipe callers.
        let alias_json = r#"{"fog_mode":"Linear","sky_mode":"night","tonemap":"AgX","lights":[{"kind":"Spot","position":[0,3,0],"direction":[0,-1,0],"range":10,"inner_cone":0.2,"outer_cone":0.4}]}"#;
        let parsed: EnvironmentConfig = serde_json::from_str(alias_json).unwrap();
        assert_eq!(parsed.fog_mode, FogMode::Linear);
        assert_eq!(parsed.sky_mode, SkyMode::NightStars);
        assert_eq!(parsed.tonemap, TonemapMode::AgX);
        assert_eq!(parsed.lights[0].kind, LightKind::Spot);
        parsed.validate().unwrap();

        // Reject > 16 lights, negative exposure, inverted cone angles.
        assert!(
            EnvironmentConfig {
                lights: vec![pt; MAX_SCENE_LIGHTS + 1],
                ..EnvironmentConfig::default()
            }
            .validate()
            .is_err()
        );
        assert!(
            EnvironmentConfig {
                exposure: -0.5,
                ..EnvironmentConfig::default()
            }
            .validate()
            .is_err()
        );

        let bad_spot = SceneLight::spot(
            [0.0, 2.0, 0.0],
            [0.0, -1.0, 0.0],
            [1.0; 3],
            1.0,
            10.0,
            0.6,
            0.4,
        );
        assert!(bad_spot.validate().is_err());
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn environment_post_fx_shadow_controls_invariants_and_validation() {
        let def = EnvironmentConfig::default();
        assert!(def.is_legacy_default());
        assert!(!def.needs_finish_pro());
        assert!(!def.needs_depth_resolve());
        def.validate().unwrap();

        // Legacy JSON without Wave 8 fields deserializes with exact backward-compatible defaults.
        let legacy: EnvironmentConfig = serde_json::from_str("{}").unwrap();
        assert_eq!(legacy, def);
        assert!(legacy.is_legacy_default());
        assert!(!legacy.needs_finish_pro());
        assert!(!legacy.needs_depth_resolve());

        // Shadow softness alone disables legacy default without forcing FinishPro or depth resolve.
        let soft = EnvironmentConfig {
            shadow_softness: 1.5,
            ..EnvironmentConfig::default()
        };
        assert!(!soft.is_legacy_default());
        assert!(!soft.needs_finish_pro());
        assert!(!soft.needs_depth_resolve());
        soft.validate().unwrap();

        // Each FinishPro trigger activates FinishPro; only SSAO and DoF require depth resolve.
        for (cfg, expects_depth) in [
            (
                EnvironmentConfig {
                    ssao_intensity: 0.75,
                    ..EnvironmentConfig::default()
                },
                true,
            ),
            (
                EnvironmentConfig {
                    dof_aperture: 0.25,
                    ..EnvironmentConfig::default()
                },
                true,
            ),
            (
                EnvironmentConfig {
                    fxaa: true,
                    ..EnvironmentConfig::default()
                },
                false,
            ),
            (
                EnvironmentConfig {
                    saturation: 1.25,
                    ..EnvironmentConfig::default()
                },
                false,
            ),
            (
                EnvironmentConfig {
                    contrast: 1.15,
                    ..EnvironmentConfig::default()
                },
                false,
            ),
            (
                EnvironmentConfig {
                    temperature: -0.2,
                    ..EnvironmentConfig::default()
                },
                false,
            ),
        ] {
            cfg.validate().unwrap();
            assert!(!cfg.is_legacy_default());
            assert!(cfg.needs_finish_pro());
            assert_eq!(cfg.needs_depth_resolve(), expects_depth);
        }

        // Full Wave 8 JSON roundtrip.
        let full = EnvironmentConfig {
            ssao_intensity: 0.8,
            ssao_radius: 1.2,
            dof_focus: 12.0,
            dof_aperture: 0.35,
            dof_max_blur: 6.0,
            shadow_softness: 2.0,
            saturation: 1.15,
            contrast: 1.1,
            temperature: 0.15,
            fxaa: true,
            ..EnvironmentConfig::default()
        };
        full.validate().unwrap();
        let json = serde_json::to_string(&full).unwrap();
        let roundtrip: EnvironmentConfig = serde_json::from_str(&json).unwrap();
        assert_eq!(roundtrip, full);

        // Reject out-of-range and non-finite values for all new scalar fields.
        for bad in [
            EnvironmentConfig {
                ssao_intensity: -0.1,
                ..EnvironmentConfig::default()
            },
            EnvironmentConfig {
                ssao_intensity: 2.5,
                ..EnvironmentConfig::default()
            },
            EnvironmentConfig {
                ssao_radius: 0.01,
                ..EnvironmentConfig::default()
            },
            EnvironmentConfig {
                ssao_radius: 5.5,
                ..EnvironmentConfig::default()
            },
            EnvironmentConfig {
                dof_focus: 0.05,
                ..EnvironmentConfig::default()
            },
            EnvironmentConfig {
                dof_focus: 501.0,
                ..EnvironmentConfig::default()
            },
            EnvironmentConfig {
                dof_aperture: 1.2,
                ..EnvironmentConfig::default()
            },
            EnvironmentConfig {
                dof_max_blur: -1.0,
                ..EnvironmentConfig::default()
            },
            EnvironmentConfig {
                dof_max_blur: 13.0,
                ..EnvironmentConfig::default()
            },
            EnvironmentConfig {
                shadow_softness: 4.5,
                ..EnvironmentConfig::default()
            },
            EnvironmentConfig {
                saturation: 3.0,
                ..EnvironmentConfig::default()
            },
            EnvironmentConfig {
                contrast: 0.4,
                ..EnvironmentConfig::default()
            },
            EnvironmentConfig {
                contrast: 2.1,
                ..EnvironmentConfig::default()
            },
            EnvironmentConfig {
                temperature: -1.1,
                ..EnvironmentConfig::default()
            },
            EnvironmentConfig {
                temperature: f32::NAN,
                ..EnvironmentConfig::default()
            },
        ] {
            assert!(bad.validate().is_err());
        }
    }

    #[test]
    fn morph_targets_apply_and_return_to_rest() {
        let mut geom = Geometry {
            vertices: vec![
                Vertex {
                    position: [0.0, 0.0, 0.0],
                    normal: [0.0, 1.0, 0.0],
                    uv: [0.0; 2],
                    color: [1.0; 4],
                },
                Vertex {
                    position: [1.0, 0.0, 0.0],
                    normal: [0.0, 1.0, 0.0],
                    uv: [0.0; 2],
                    color: [1.0; 4],
                },
                Vertex {
                    position: [0.0, 0.0, 1.0],
                    normal: [0.0, 1.0, 0.0],
                    uv: [0.0; 2],
                    color: [1.0; 4],
                },
            ],
            indices: vec![0, 1, 2],
        };
        let mut morph = MorphTargetMesh {
            geometry: 0,
            base_positions: geom.vertices.iter().map(|v| v.position).collect(),
            base_normals: geom.vertices.iter().map(|v| v.normal).collect(),
            targets: vec![MorphTarget {
                positions: vec![[0.0, 2.0, 0.0]; 3],
                normals: Vec::new(),
            }],
            weights: vec![0.0],
        };
        morph.apply_weights(&mut geom, &[0.5]).unwrap();
        assert!((geom.vertices[0].position[1] - 1.0).abs() < 1e-6);
        morph.apply_weights(&mut geom, &[0.0]).unwrap();
        assert!(geom.vertices[0].position[1].abs() < 1e-6);
    }

    #[test]
    fn wave9_gpu_vertex_layouts_samplers_and_update_texture() {
        assert_eq!(std::mem::size_of::<LineVertex>(), 28);
        assert_eq!(std::mem::size_of::<SpriteInstance>(), 48);
        assert_eq!(
            SpriteInstance::default().uv_rect.map(f32::to_bits),
            [0.0_f32, 0.0, 1.0, 1.0].map(f32::to_bits)
        );

        let sampler_json =
            r#"{"wrap_u":"repeat","wrap_v":"clamp_to_edge","filter":"nearest","is_hdr_rgbm":true}"#;
        let parsed: TextureSampler = serde_json::from_str(sampler_json).unwrap();
        assert_eq!(parsed.wrap_u, SamplerWrap::Repeat);
        assert_eq!(parsed.wrap_v, SamplerWrap::ClampToEdge);
        assert_eq!(parsed.filter, SamplerFilter::Nearest);
        assert!(parsed.is_hdr_rgbm);

        let mut scene = Scene {
            geometries: vec![Geometry {
                vertices: vec![Vertex::default(); 3],
                indices: vec![0, 1, 2],
            }],
            materials: vec![Material::default()],
            instances: vec![Instance::default()],
            ..Scene::default()
        };
        let tex_idx = scene.push_texture_with_sampler(
            Texture {
                width: 1,
                height: 1,
                rgba: vec![255, 0, 0, 255],
            },
            TextureSampler::hdr_rgbm(),
        );
        assert_eq!(tex_idx, 0);
        assert_eq!(scene.texture_sampler(0), TextureSampler::hdr_rgbm());
        assert_eq!(scene.texture_sampler(99), TextureSampler::default());

        scene
            .update_texture(0, 2, 1, vec![0, 255, 0, 255, 0, 0, 255, 255])
            .unwrap();
        assert_eq!(scene.textures[0].width, 2);
        assert_eq!(scene.textures[0].rgba[1], 255);
        assert_eq!(scene.texture_sampler(0), TextureSampler::hdr_rgbm());
        assert!(scene.update_texture(0, 2, 2, vec![0; 4]).is_err());
        assert!(scene.update_texture(5, 1, 1, vec![0; 4]).is_err());
        scene.validate().unwrap();
    }

    #[test]
    fn wave9_material_pbr_next_validation() {
        let pbr_next = Material {
            anisotropy: 0.8,
            anisotropy_rotation: 0.4,
            specular_intensity: 1.5,
            specular_color: [0.9, 0.85, 1.0],
            thickness: 0.6,
            attenuation_color: [0.3, 0.9, 0.8],
            attenuation_distance: 2.0,
            stylized_mode: STYLIZED_TOON,
            stylized_param: 0.35,
            time_phase: 1.25,
            ..Material::default()
        };
        assert!(pbr_next.has_physical());
        assert!(pbr_next.has_physical_extensions());
        pbr_next.validate(0).unwrap();

        let json = serde_json::to_string(&pbr_next).unwrap();
        let roundtrip: Material = serde_json::from_str(&json).unwrap();
        assert_eq!(roundtrip, pbr_next);

        for bad in [
            Material {
                anisotropy: 1.2,
                ..Material::default()
            },
            Material {
                specular_intensity: 2.5,
                ..Material::default()
            },
            Material {
                specular_color: [-0.1, 1.0, 1.0],
                ..Material::default()
            },
            Material {
                thickness: -0.2,
                ..Material::default()
            },
            Material {
                attenuation_color: [1.5, 1.0, 1.0],
                ..Material::default()
            },
            Material {
                attenuation_distance: -1.0,
                ..Material::default()
            },
            Material {
                stylized_mode: 5,
                ..Material::default()
            },
        ] {
            assert!(bad.validate(0).is_err());
        }
    }

    #[test]
    fn wave9_environment_extensions_validation() {
        let env = EnvironmentConfig {
            clip_planes: vec![[0.0, -1.0, 0.0, 0.0]],
            hdr_env_texture: Some(0),
            hdr_env_intensity: 2.0,
            hdr_env_rotation: 0.75,
            shadow_map_size: 2048,
            spot_shadow_index: Some(3),
            ..EnvironmentConfig::default()
        };
        assert!(!env.is_legacy_default());
        assert!(env.needs_finish_pro());
        env.validate().unwrap();

        let clip_only = EnvironmentConfig {
            clip_planes: vec![[0.0, -1.0, 0.0, 0.0]],
            ..EnvironmentConfig::default()
        };
        assert!(!clip_only.is_legacy_default());
        assert!(!clip_only.needs_finish_pro());

        for bad_env in [
            EnvironmentConfig {
                clip_planes: vec![[0.0, -1.0, 0.0, 0.0]; MAX_CLIP_PLANES + 1],
                ..EnvironmentConfig::default()
            },
            EnvironmentConfig {
                hdr_env_intensity: 11.0,
                ..EnvironmentConfig::default()
            },
            EnvironmentConfig {
                shadow_map_size: 768,
                ..EnvironmentConfig::default()
            },
            EnvironmentConfig {
                spot_shadow_index: Some(128),
                ..EnvironmentConfig::default()
            },
        ] {
            assert!(bad_env.validate().is_err());
        }
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn apex_area_light_environment_material_and_serde_backcompat() {
        // Legacy empty JSON deserializes with exact backwards-compatible defaults.
        let env: EnvironmentConfig = serde_json::from_str("{}").unwrap();
        assert_eq!(env, EnvironmentConfig::default());
        assert!(env.is_legacy_default());
        assert!(!env.needs_finish_pro());
        assert!(!env.needs_depth_resolve());
        assert_eq!(env.shadow_cascades, 1);
        assert_eq!(env.point_shadow_index, None);
        assert!(env.ssr_intensity.abs() <= f32::EPSILON);
        assert_eq!(env.ssr_max_steps, 24);
        assert!(!env.oit_enabled);
        assert_eq!(env.bloom_mip_levels, 3);

        // Area light construction, aliases, and validation.
        let area = SceneLight::rect_area(
            [0.0, 4.0, 0.0],
            [0.0, -2.0, 0.0],
            [2.0, 0.0, 0.0],
            [0.0, 0.0, 3.0],
            2.5,
            1.25,
            [1.0, 0.9, 0.8],
            6.0,
        );
        assert_eq!(area.kind, LightKind::Area);
        assert!((Vec3::from_array(area.direction).length() - 1.0).abs() < 1e-5);
        assert!((Vec3::from_array(area.area_right).length() - 1.0).abs() < 1e-5);
        assert!((Vec3::from_array(area.area_up).length() - 1.0).abs() < 1e-5);
        area.validate().unwrap();

        for alias in [
            r#"{"kind":"area"}"#,
            r#"{"kind":"rect_area"}"#,
            r#"{"kind":"rect"}"#,
        ] {
            let parsed: SceneLight = serde_json::from_str(alias).unwrap();
            assert_eq!(parsed.kind, LightKind::Area);
            assert!((parsed.area_width - 1.0).abs() < 1e-6);
            assert!((parsed.area_height - 1.0).abs() < 1e-6);
            parsed.validate().unwrap();
        }

        // Invalid area light cases rejected.
        for bad in [
            SceneLight::rect_area(
                [0.0; 3],
                [0.0, -1.0, 0.0],
                [1.0, 0.0, 0.0],
                [0.0, 0.0, 1.0],
                0.0,
                1.0,
                [1.0; 3],
                1.0,
            ),
            SceneLight::rect_area(
                [0.0; 3],
                [0.0, -1.0, 0.0],
                [1.0, 0.0, 0.0],
                [0.0, 0.0, 1.0],
                1.0,
                -0.5,
                [1.0; 3],
                1.0,
            ),
            SceneLight::rect_area(
                [0.0; 3],
                [0.0, -1.0, 0.0],
                [1.0, 0.0, 0.0],
                [0.0, 0.0, 1.0],
                f32::NAN,
                1.0,
                [1.0; 3],
                1.0,
            ),
            SceneLight::rect_area(
                [0.0; 3],
                [0.0; 3],
                [1.0, 0.0, 0.0],
                [0.0, 0.0, 1.0],
                1.0,
                1.0,
                [1.0; 3],
                1.0,
            ),
            SceneLight::rect_area(
                [0.0; 3],
                [0.0, -1.0, 0.0],
                [0.0; 3],
                [0.0, 0.0, 1.0],
                1.0,
                1.0,
                [1.0; 3],
                1.0,
            ),
        ] {
            assert!(bad.validate().is_err());
        }

        // Apex EnvironmentConfig fields + 128 lights support.
        let apex_env = EnvironmentConfig {
            lights: vec![area; MAX_SCENE_LIGHTS],
            shadow_cascades: 3,
            point_shadow_index: Some(127),
            ssr_intensity: 0.6,
            ssr_max_steps: 48,
            oit_enabled: true,
            bloom_mip_levels: 5,
            ..EnvironmentConfig::default()
        };
        assert!(!apex_env.is_legacy_default());
        assert!(apex_env.needs_finish_pro());
        assert!(apex_env.needs_depth_resolve());
        apex_env.validate().unwrap();

        let json = serde_json::to_string(&apex_env).unwrap();
        let roundtrip: EnvironmentConfig = serde_json::from_str(&json).unwrap();
        assert_eq!(roundtrip, apex_env);

        // 2-cascade CSM is valid (matches Bunny Brawl 2-cascade stylized lighting).
        EnvironmentConfig {
            shadow_cascades: 2,
            ..EnvironmentConfig::default()
        }
        .validate()
        .unwrap();

        for bad_env in [
            EnvironmentConfig {
                shadow_cascades: 4,
                ..EnvironmentConfig::default()
            },
            EnvironmentConfig {
                point_shadow_index: Some(128),
                ..EnvironmentConfig::default()
            },
            EnvironmentConfig {
                ssr_intensity: 1.5,
                ..EnvironmentConfig::default()
            },
            EnvironmentConfig {
                ssr_max_steps: 2,
                ..EnvironmentConfig::default()
            },
            EnvironmentConfig {
                ssr_max_steps: 65,
                ..EnvironmentConfig::default()
            },
            EnvironmentConfig {
                bloom_mip_levels: 0,
                ..EnvironmentConfig::default()
            },
            EnvironmentConfig {
                bloom_mip_levels: 6,
                ..EnvironmentConfig::default()
            },
        ] {
            assert!(bad_env.validate().is_err());
        }

        // Material custom_shader + custom_params validation.
        let ksl_mat = Material {
            custom_shader: Some(3),
            custom_params: [1.0, 2.0, 3.0, 4.0, 0.5, 0.25, 0.0, -1.0],
            ..Material::default()
        };
        assert!(ksl_mat.has_physical());
        ksl_mat.validate(0).unwrap();
        let mat_json = serde_json::to_string(&ksl_mat).unwrap();
        let mat_rt: Material = serde_json::from_str(&mat_json).unwrap();
        assert_eq!(mat_rt, ksl_mat);

        assert!(
            Material {
                custom_shader: Some(MAX_CUSTOM_SHADERS),
                ..Material::default()
            }
            .validate(0)
            .is_err()
        );
        assert!(
            Material {
                custom_params: [f32::NAN, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                ..Material::default()
            }
            .validate(0)
            .is_err()
        );
    }

    #[test]
    fn gpu_morph_target_data_validation_and_eval() {
        let mut scene = Scene {
            geometries: vec![Geometry {
                vertices: vec![
                    Vertex {
                        position: [0.0, 0.0, 0.0],
                        normal: [0.0, 1.0, 0.0],
                        uv: [0.0; 2],
                        color: [1.0; 4],
                    },
                    Vertex {
                        position: [1.0, 0.0, 0.0],
                        normal: [0.0, 1.0, 0.0],
                        uv: [0.0; 2],
                        color: [1.0; 4],
                    },
                    Vertex {
                        position: [0.0, 0.0, 1.0],
                        normal: [0.0, 1.0, 0.0],
                        uv: [0.0; 2],
                        color: [1.0; 4],
                    },
                ],
                indices: vec![0, 1, 2],
            }],
            materials: vec![Material::default()],
            instances: vec![Instance::default()],
            ..Scene::default()
        };
        assert!(scene.morph_targets_for(0).is_none());

        let data = MorphTargetData {
            target_count: 2,
            position_deltas: std::sync::Arc::new(vec![
                [0.0, 2.0, 0.0],
                [0.0, 2.0, 0.0],
                [0.0, 2.0, 0.0],
                [1.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
            ]),
            normal_deltas: std::sync::Arc::new(vec![
                [0.0, 0.0, 0.0],
                [0.0, 0.0, 0.0],
                [0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
            ]),
            weights: vec![0.0, 0.0],
        };
        scene.set_morph_targets(0, data).unwrap();
        scene.validate().unwrap();
        assert!(!scene.morph_targets_for(0).unwrap().has_active_weights());

        scene.set_morph_weights(0, &[0.5, 1.0]).unwrap();
        let morph = scene.morph_targets_for(0).unwrap();
        assert!(morph.has_active_weights());
        let (pos, norm) = morph.eval_vertex(3, 0, [0.0, 0.0, 0.0], [0.0, 1.0, 0.0]);
        assert!((pos[0] - 1.0).abs() < 1e-6);
        assert!((pos[1] - 1.0).abs() < 1e-6);
        assert!((Vec3::from_array(norm).length() - 1.0).abs() < 1e-5);
        assert!(norm[0] > 0.7 && norm[1] > 0.7);

        // Reject invalid morph data: wrong length, > MAX_MORPH_TARGETS, NaN weights, bad geom idx.
        assert!(
            scene
                .set_morph_targets(
                    0,
                    MorphTargetData {
                        target_count: 1,
                        position_deltas: std::sync::Arc::new(vec![[0.0; 3]; 2]),
                        normal_deltas: std::sync::Arc::new(Vec::new()),
                        weights: vec![0.0],
                    }
                )
                .is_err()
        );
        assert!(
            scene
                .set_morph_targets(
                    0,
                    MorphTargetData {
                        target_count: MAX_MORPH_TARGETS + 1,
                        position_deltas: std::sync::Arc::new(vec![
                            [0.0; 3];
                            (MAX_MORPH_TARGETS + 1) * 3
                        ]),
                        normal_deltas: std::sync::Arc::new(Vec::new()),
                        weights: vec![0.0; MAX_MORPH_TARGETS + 1],
                    }
                )
                .is_err()
        );
        assert!(scene.set_morph_weights(0, &[f32::NAN]).is_err());
        assert!(scene.set_morph_weights(5, &[0.5]).is_err());
    }

    #[test]
    fn tile_light_grid_128_lights_culling_accuracy() {
        let view = Mat4::look_at_rh(Vec3::new(0.0, 0.0, 10.0), Vec3::ZERO, Vec3::Y);
        let proj = Mat4::perspective_rh(std::f32::consts::FRAC_PI_2, 16.0 / 9.0, 0.1, 100.0);

        // Light 0: directional -> hits all 192 tiles.
        // Light 1: small point light near top-right corner at z=0 (ndc ~ (+0.5, +0.5)).
        // Light 2: small point light near bottom-left corner at z=0 (ndc ~ (-0.5, -0.5)).
        // Light 3: point light behind camera at z=+20 -> culled from all tiles!
        // Light 4: point light far off-screen right at x=+100, z=0 -> culled from all tiles!
        // Light 5..127: fill remaining 123 slots with localized lights across the frustum.
        let mut lights = Vec::with_capacity(MAX_SCENE_LIGHTS);
        lights.push(SceneLight::directional([0.0, -1.0, 0.0], [1.0; 3], 1.5));
        lights.push(SceneLight::point(
            [8.0, 4.5, 0.0],
            [1.0, 0.5, 0.2],
            5.0,
            1.5,
        ));
        lights.push(SceneLight::point(
            [-8.0, -4.5, 0.0],
            [0.2, 0.5, 1.0],
            5.0,
            1.5,
        ));
        lights.push(SceneLight::point([0.0, 0.0, 20.0], [1.0; 3], 5.0, 2.0));
        lights.push(SceneLight::point([100.0, 0.0, 0.0], [1.0; 3], 5.0, 2.0));
        for idx in 5..MAX_SCENE_LIGHTS {
            #[allow(clippy::cast_precision_loss)]
            let phase = idx as f32;
            let pos_x = (phase * 0.73).sin() * 14.0;
            let pos_y = (phase * 1.17).cos() * 8.0;
            lights.push(SceneLight::point(
                [pos_x, pos_y, 0.0],
                [1.0, 0.8, 0.6],
                3.0,
                1.2,
            ));
        }

        let grid = build_tile_light_grid(&lights, view, proj);
        assert_eq!(grid.active_count, MAX_SCENE_LIGHTS);

        // Directional light 0 is active in every single tile.
        for ty in 0..TILE_GRID_Y {
            for tx in 0..TILE_GRID_X {
                assert!(grid.tile_has_light(tx, ty, 0));
                // Behind-camera light 3 and far off-screen light 4 are active in zero tiles.
                assert!(!grid.tile_has_light(tx, ty, 3));
                assert!(!grid.tile_has_light(tx, ty, 4));
            }
        }

        // Light 1 (top-right: ndc_x ~ 8/(10*16/9) = +0.45, ndc_y ~ +0.45) hits top-right, NOT bottom-left.
        assert!(grid.tile_has_light(11, 8, 1));
        assert!(!grid.tile_has_light(0, 0, 1));

        // Light 2 (bottom-left: ndc_x ~ -0.45, ndc_y ~ -0.45) hits bottom-left, NOT top-right.
        assert!(grid.tile_has_light(4, 3, 2));
        assert!(!grid.tile_has_light(15, 11, 2));

        // Highest bit (light 127) works in word 3 bit 31, and average lights/tile << 128.
        let mut area_lights = lights;
        area_lights[127] = SceneLight::rect_area(
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 1.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            2.0,
            1.0,
            [1.0; 3],
            4.0,
        );
        area_lights[127].range = 1.5;
        let grid = build_tile_light_grid(&area_lights, view, proj);
        assert!(grid.tile_has_light(TILE_GRID_X / 2, TILE_GRID_Y / 2, 127));
        assert!(!grid.tile_has_light(0, 0, 127));

        let total_hits: u32 = (0..TILE_GRID_Y)
            .flat_map(|ty| (0..TILE_GRID_X).map(move |tx| grid.tile_light_count(tx, ty)))
            .sum();
        let tile_count = f64::from(u32::try_from(TILE_GRID_X * TILE_GRID_Y).unwrap());
        let avg_per_tile = f64::from(total_hits) / tile_count;
        assert!(
            avg_per_tile < 32.0,
            "localized 128-light scene should cull tightly, got avg {avg_per_tile} lights/tile"
        );

        // Orthographic projection fallback also culls localized lights cleanly.
        let ortho = Mat4::orthographic_rh(-10.0, 10.0, -10.0, 10.0, 0.1, 100.0);
        let ortho_grid = build_tile_light_grid(&area_lights[..5], view, ortho);
        assert!(ortho_grid.tile_has_light(0, 0, 0));
        assert!(!ortho_grid.tile_has_light(0, 0, 3));
        assert!(!ortho_grid.tile_has_light(0, 0, 4));
    }

    #[test]
    #[allow(clippy::float_cmp)]
    fn wave19_streaming_pos_normal_indices_stencil_and_mutations() {
        let mut s = Scene::default();
        s.geometries.push(Geometry {
            vertices: vec![
                Vertex {
                    position: [0.0, 0.0, 0.0],
                    normal: [0.0, 1.0, 0.0],
                    uv: [0.25, 0.5],
                    color: [0.9, 0.8, 0.7, 1.0],
                },
                Vertex {
                    position: [1.0, 0.0, 0.0],
                    normal: [0.0, 1.0, 0.0],
                    uv: [0.75, 0.5],
                    color: [0.1, 0.2, 0.3, 1.0],
                },
                Vertex {
                    position: [0.0, 0.0, 1.0],
                    normal: [0.0, 1.0, 0.0],
                    uv: [0.5, 1.0],
                    color: [1.0, 1.0, 1.0, 1.0],
                },
            ],
            indices: vec![0, 1, 2],
        });
        let (bounds, has_normals) = s
            .update_geometry_pos_normal(0, &[2.0, 3.0, 4.0, 0.0, 0.0, 1.0], 1)
            .expect("compact pos+normal update");
        assert!(has_normals);
        assert!(bounds.half.y >= 1.5);
        assert_eq!(s.geometries[0].vertices[1].position, [2.0, 3.0, 4.0]);
        assert_eq!(s.geometries[0].vertices[1].normal, [0.0, 0.0, 1.0]);
        assert_eq!(s.geometries[0].vertices[1].uv, [0.75, 0.5]);
        assert_eq!(s.geometries[0].vertices[1].color, [0.1, 0.2, 0.3, 1.0]);

        s.update_geometry_indices(0, 0, &[2, 1, 0])
            .expect("index sub-upload");
        assert_eq!(s.geometries[0].indices, [2, 1, 0]);
        assert!(s.update_geometry_indices(0, 0, &[0, 1, 9]).is_err());

        let m = Material {
            color_write: false,
            stencil: Some(StencilState {
                func: StencilFunc::Equal,
                reference: 2,
                zpass_op: StencilOp::Replace,
                ..StencilState::default()
            }),
            ..Material::default()
        };
        assert!(m.has_custom_pipeline_state());
        let json = serde_json::to_string(&m).expect("serialize material");
        let parsed: Material = serde_json::from_str(&json).expect("deserialize material");
        assert!(!parsed.color_write);
        assert_eq!(parsed.stencil, m.stencil);

        let ops: Vec<SceneMutation> = serde_json::from_str(
            r#"[
                {"op":"set_geometry_draw_range","geometry":0,"start":0,"count":3},
                {"op":"update_geometry_indices","geometry":0,"offset":0,"indices":[0,1,2]},
                {"op":"update_geometry_pos_normal","geometry":0,"vertex_offset":0,"data":[0,0,0,0,1,0]},
                {"op":"query_bone_worlds","actor_id":0,"nodes":[1,2]},
                {"op":"attach_instance_to_bone","instance":0,"actor_id":0,"node":1},
                {"op":"detach_instance_from_bone","instance":0}
            ]"#,
        )
        .expect("parse wave 19 scene mutations");
        assert_eq!(ops.len(), 6);
    }
}
