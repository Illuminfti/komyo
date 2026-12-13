//! Declarative agent-first scene authoring, atomic patch transactions, and
//! CPU-only spatial oracle diagnostics.
//!
//! A [`Stage`] holds a serializable [`SceneSpec`], validates every mutation
//! transactionally, predicts viewport visibility in WebGPU `[0, 1]` clip depth,
//! and compiles cleanly to a standard [`Scene`] or [`World`] with zero GPU or
//! browser dependencies.

use std::collections::{HashMap, HashSet};
use std::fmt;

use glam::{EulerRot, Mat3, Mat4, Quat, Vec3, Vec4};
use serde::{Deserialize, Serialize};

use crate::primitives::{
    MaterialPreset, box_mesh, capsule_mesh, cylinder_mesh, plane_mesh, sphere_mesh, torus_mesh,
};
use crate::{Bounds, Geometry, Instance, Material, Scene, World, affine};

const DEFAULT_FOV_DEG: f32 = 38.0;
const ORBIT_FOV_RAD: f32 = 0.66;
const MIN_SCALE_ABS: f32 = 1e-6;
const MIN_CLIP_W: f32 = 1e-5;
const TINY_COVERAGE_PCT: f32 = 0.5;
const OVERSIZED_COVERAGE_PCT: f32 = 92.0;

const fn default_box_size() -> [f32; 3] {
    [1.0, 1.0, 1.0]
}
const fn default_plane_extent() -> f32 {
    10.0
}
const fn default_radius() -> f32 {
    0.5
}
const fn default_height() -> f32 {
    1.0
}
const fn default_capsule_radius() -> f32 {
    0.35
}
const fn default_capsule_height() -> f32 {
    1.6
}
const fn default_major_radius() -> f32 {
    0.6
}
const fn default_minor_radius() -> f32 {
    0.2
}
const fn default_segments() -> u32 {
    32
}
const fn default_rings() -> u32 {
    16
}
const fn default_capsule_segments() -> u32 {
    24
}
const fn default_major_segments() -> u32 {
    36
}
const fn default_minor_segments() -> u32 {
    18
}
const fn default_auto_yaw() -> f32 {
    22.0
}
const fn default_auto_pitch() -> f32 {
    14.0
}
const fn default_fill() -> f32 {
    0.72
}
const fn default_orbit_yaw() -> f32 {
    18.0
}
const fn default_orbit_pitch() -> f32 {
    11.0
}
const fn default_orbit_distance() -> f32 {
    1.0
}
const fn default_fov_deg() -> f32 {
    DEFAULT_FOV_DEG
}

/// Built-in lighting presets matching the renderer's light indices.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LightPreset {
    #[default]
    Studio,
    Sunset,
    Moon,
    Ink,
}

impl LightPreset {
    /// Numeric preset index (`0..4`) accepted by the renderer camera uniform.
    #[must_use]
    pub const fn as_u32(self) -> u32 {
        match self {
            Self::Studio => 0,
            Self::Sunset => 1,
            Self::Moon => 2,
            Self::Ink => 3,
        }
    }
}

/// Declarative camera specification for a [`Stage`].
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "mode", rename_all = "snake_case", deny_unknown_fields)]
pub enum CameraSpec {
    /// Automatically frame the whole scene at the requested angle and viewport fill.
    AutoFrame {
        #[serde(default = "default_auto_yaw")]
        yaw_deg: f32,
        #[serde(default = "default_auto_pitch")]
        pitch_deg: f32,
        #[serde(default = "default_fill")]
        fill: f32,
    },
    /// Orbit around the scene bounds center using the renderer's exact orbit formula.
    Orbit {
        #[serde(default = "default_orbit_yaw")]
        yaw_deg: f32,
        #[serde(default = "default_orbit_pitch")]
        pitch_deg: f32,
        #[serde(default = "default_orbit_distance")]
        distance: f32,
    },
    /// Explicit perspective camera defined by eye position, look target, and vertical FOV.
    LookAt {
        eye: [f32; 3],
        target: [f32; 3],
        #[serde(default = "default_fov_deg")]
        fov_deg: f32,
    },
}

impl Default for CameraSpec {
    fn default() -> Self {
        Self::AutoFrame {
            yaw_deg: default_auto_yaw(),
            pitch_deg: default_auto_pitch(),
            fill: default_fill(),
        }
    }
}

/// Procedural shape specification for an entity.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case", deny_unknown_fields)]
pub enum ShapeSpec {
    Box {
        #[serde(default = "default_box_size")]
        size: [f32; 3],
    },
    Plane {
        #[serde(default = "default_plane_extent")]
        width: f32,
        #[serde(default = "default_plane_extent")]
        depth: f32,
    },
    Sphere {
        #[serde(default = "default_radius")]
        radius: f32,
        #[serde(default = "default_segments")]
        segments: u32,
        #[serde(default = "default_rings")]
        rings: u32,
    },
    Cylinder {
        #[serde(default = "default_radius")]
        radius_top: f32,
        #[serde(default = "default_radius")]
        radius_bottom: f32,
        #[serde(default = "default_height")]
        height: f32,
        #[serde(default = "default_segments")]
        segments: u32,
    },
    Capsule {
        #[serde(default = "default_capsule_radius")]
        radius: f32,
        #[serde(default = "default_capsule_height")]
        height: f32,
        #[serde(default = "default_capsule_segments")]
        segments: u32,
    },
    Torus {
        #[serde(default = "default_major_radius")]
        major_radius: f32,
        #[serde(default = "default_minor_radius")]
        minor_radius: f32,
        #[serde(default = "default_major_segments")]
        major_segments: u32,
        #[serde(default = "default_minor_segments")]
        minor_segments: u32,
    },
}

impl Default for ShapeSpec {
    fn default() -> Self {
        Self::Box {
            size: default_box_size(),
        }
    }
}

impl ShapeSpec {
    /// Shorthand for a box with `[width, height, depth]`.
    #[must_use]
    pub const fn box_xyz(width: f32, height: f32, depth: f32) -> Self {
        Self::Box {
            size: [width, height, depth],
        }
    }

    /// Shorthand for a cube of edge length `side`.
    #[must_use]
    pub const fn cube(side: f32) -> Self {
        Self::Box {
            size: [side, side, side],
        }
    }

    /// Shorthand for an XZ ground plane.
    #[must_use]
    pub const fn plane(width: f32, depth: f32) -> Self {
        Self::Plane { width, depth }
    }

    /// Shorthand for a sphere with default tessellation.
    #[must_use]
    pub const fn sphere(radius: f32) -> Self {
        Self::Sphere {
            radius,
            segments: default_segments(),
            rings: default_rings(),
        }
    }

    /// Shorthand for a cylinder or cone with default tessellation.
    #[must_use]
    pub const fn cylinder(radius_top: f32, radius_bottom: f32, height: f32) -> Self {
        Self::Cylinder {
            radius_top,
            radius_bottom,
            height,
            segments: default_segments(),
        }
    }

    /// Shorthand for a capsule with default tessellation.
    #[must_use]
    pub const fn capsule(radius: f32, height: f32) -> Self {
        Self::Capsule {
            radius,
            height,
            segments: default_capsule_segments(),
        }
    }

    /// Shorthand for an XZ-plane torus with default tessellation.
    #[must_use]
    pub const fn torus(major_radius: f32, minor_radius: f32) -> Self {
        Self::Torus {
            major_radius,
            minor_radius,
            major_segments: default_major_segments(),
            minor_segments: default_minor_segments(),
        }
    }

    fn validate(&self, path: &str) -> Result<(), StageError> {
        match *self {
            Self::Box { size } => {
                if !size.into_iter().all(|v| v.is_finite() && v > 0.0) {
                    return Err(StageError::new(
                        "INVALID_DIMENSION",
                        format!("{path}.size"),
                        format!("box size must have finite positive components, got {size:?}"),
                        "provide three positive numbers [width, height, depth] such as [1.0, 1.0, 1.0]",
                    ));
                }
            }
            Self::Plane { width, depth } => {
                require_positive(width, &format!("{path}.width"), "plane width", "10.0")?;
                require_positive(depth, &format!("{path}.depth"), "plane depth", "10.0")?;
            }
            Self::Sphere {
                radius,
                segments,
                rings,
            } => {
                require_positive(radius, &format!("{path}.radius"), "sphere radius", "0.5")?;
                require_min_div(segments, 3, &format!("{path}.segments"), "sphere segments")?;
                require_min_div(rings, 2, &format!("{path}.rings"), "sphere rings")?;
            }
            Self::Cylinder {
                radius_top,
                radius_bottom,
                height,
                segments,
            } => {
                let valid_radii = radius_top.is_finite()
                    && radius_bottom.is_finite()
                    && radius_top >= 0.0
                    && radius_bottom >= 0.0
                    && (radius_top > 0.0 || radius_bottom > 0.0);
                if !valid_radii {
                    return Err(StageError::new(
                        "INVALID_DIMENSION",
                        path,
                        format!(
                            "cylinder radii must be finite non-negative with at least one positive, got top={radius_top}, bottom={radius_bottom}"
                        ),
                        "set radius_top >= 0, radius_bottom >= 0 with at least one > 0",
                    ));
                }
                require_positive(height, &format!("{path}.height"), "cylinder height", "1.0")?;
                require_min_div(
                    segments,
                    3,
                    &format!("{path}.segments"),
                    "cylinder segments",
                )?;
            }
            Self::Capsule {
                radius,
                height,
                segments,
            } => {
                require_positive(radius, &format!("{path}.radius"), "capsule radius", "0.35")?;
                require_positive(height, &format!("{path}.height"), "capsule height", "1.6")?;
                require_min_div(segments, 3, &format!("{path}.segments"), "capsule segments")?;
            }
            Self::Torus {
                major_radius,
                minor_radius,
                major_segments,
                minor_segments,
            } => {
                if !(major_radius.is_finite()
                    && major_radius > 0.0
                    && minor_radius.is_finite()
                    && minor_radius > 0.0
                    && minor_radius < major_radius)
                {
                    return Err(StageError::new(
                        "INVALID_DIMENSION",
                        path,
                        format!(
                            "torus requires 0 < minor_radius ({minor_radius}) < major_radius ({major_radius})"
                        ),
                        "set major_radius > minor_radius > 0, e.g. major_radius: 0.6, minor_radius: 0.2",
                    ));
                }
                require_min_div(
                    major_segments,
                    3,
                    &format!("{path}.major_segments"),
                    "torus major_segments",
                )?;
                require_min_div(
                    minor_segments,
                    3,
                    &format!("{path}.minor_segments"),
                    "torus minor_segments",
                )?;
            }
        }
        Ok(())
    }

    fn build_geometry(&self) -> Geometry {
        match *self {
            Self::Box { size } => box_mesh(size),
            Self::Plane { width, depth } => plane_mesh(width, depth),
            Self::Sphere {
                radius,
                segments,
                rings,
            } => sphere_mesh(radius, segments, rings),
            Self::Cylinder {
                radius_top,
                radius_bottom,
                height,
                segments,
            } => cylinder_mesh(radius_top, radius_bottom, height, segments),
            Self::Capsule {
                radius,
                height,
                segments,
            } => capsule_mesh(radius, height, segments),
            Self::Torus {
                major_radius,
                minor_radius,
                major_segments,
                minor_segments,
            } => torus_mesh(major_radius, minor_radius, major_segments, minor_segments),
        }
    }

    fn key(&self) -> ShapeKey {
        match *self {
            Self::Box { size } => ShapeKey::Box(size.map(f32_bits)),
            Self::Plane { width, depth } => ShapeKey::Plane(f32_bits(width), f32_bits(depth)),
            Self::Sphere {
                radius,
                segments,
                rings,
            } => ShapeKey::Sphere(f32_bits(radius), segments, rings),
            Self::Cylinder {
                radius_top,
                radius_bottom,
                height,
                segments,
            } => ShapeKey::Cylinder(
                f32_bits(radius_top),
                f32_bits(radius_bottom),
                f32_bits(height),
                segments,
            ),
            Self::Capsule {
                radius,
                height,
                segments,
            } => ShapeKey::Capsule(f32_bits(radius), f32_bits(height), segments),
            Self::Torus {
                major_radius,
                minor_radius,
                major_segments,
                minor_segments,
            } => ShapeKey::Torus(
                f32_bits(major_radius),
                f32_bits(minor_radius),
                major_segments,
                minor_segments,
            ),
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
enum ShapeKey {
    Box([u32; 3]),
    Plane(u32, u32),
    Sphere(u32, u32, u32),
    Cylinder(u32, u32, u32, u32),
    Capsule(u32, u32, u32),
    Torus(u32, u32, u32, u32),
}

fn f32_bits(v: f32) -> u32 {
    (v + 0.0).to_bits()
}

fn require_positive(value: f32, path: &str, label: &str, example: &str) -> Result<(), StageError> {
    if value.is_finite() && value > 0.0 {
        Ok(())
    } else {
        Err(StageError::new(
            "INVALID_DIMENSION",
            path,
            format!("{label} must be finite and positive, got {value}"),
            format!("set {label} > 0.0, e.g. {example}"),
        ))
    }
}

fn require_min_div(value: u32, min: u32, path: &str, label: &str) -> Result<(), StageError> {
    if value >= min {
        Ok(())
    } else {
        Err(StageError::new(
            "INVALID_DIMENSION",
            path,
            format!("{label} must be >= {min}, got {value}"),
            format!("set {label} to at least {min}"),
        ))
    }
}

/// Uniform scalar or non-uniform 3-axis scale.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum ScaleSpec {
    Uniform(f32),
    Vec3([f32; 3]),
}

impl Default for ScaleSpec {
    fn default() -> Self {
        Self::Uniform(1.0)
    }
}

impl ScaleSpec {
    /// Convert to a 3D scale vector.
    #[must_use]
    pub const fn as_vec3(self) -> Vec3 {
        match self {
            Self::Uniform(s) => Vec3::splat(s),
            Self::Vec3([x, y, z]) => Vec3::new(x, y, z),
        }
    }
}

impl From<f32> for ScaleSpec {
    fn from(value: f32) -> Self {
        Self::Uniform(value)
    }
}

impl From<[f32; 3]> for ScaleSpec {
    fn from(value: [f32; 3]) -> Self {
        Self::Vec3(value)
    }
}

/// Linear RGB/RGBA color or `#rrggbb` / `#rrggbbaa` sRGB hex string.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum ColorSpec {
    Rgba([f32; 4]),
    Rgb([f32; 3]),
    Hex(String),
}

impl ColorSpec {
    fn to_linear_rgba(&self, path: &str) -> Result<[f32; 4], StageError> {
        match self {
            Self::Rgba(rgba) => {
                if !rgba.iter().all(|&c| c.is_finite() && c >= 0.0) {
                    return Err(StageError::new(
                        "INVALID_MATERIAL",
                        path,
                        format!(
                            "color RGBA must contain finite non-negative numbers, got {rgba:?}"
                        ),
                        "provide linear RGBA values >= 0.0, e.g. [0.8, 0.2, 0.1, 1.0]",
                    ));
                }
                Ok(*rgba)
            }
            Self::Rgb(rgb) => {
                if !rgb.iter().all(|&c| c.is_finite() && c >= 0.0) {
                    return Err(StageError::new(
                        "INVALID_MATERIAL",
                        path,
                        format!("color RGB must contain finite non-negative numbers, got {rgb:?}"),
                        "provide linear RGB values >= 0.0, e.g. [0.8, 0.2, 0.1]",
                    ));
                }
                Ok([rgb[0], rgb[1], rgb[2], 1.0])
            }
            Self::Hex(hex) => parse_hex_color(hex, path),
        }
    }
}

impl From<[f32; 3]> for ColorSpec {
    fn from(rgb: [f32; 3]) -> Self {
        Self::Rgb(rgb)
    }
}

impl From<[f32; 4]> for ColorSpec {
    fn from(rgba: [f32; 4]) -> Self {
        Self::Rgba(rgba)
    }
}

impl From<&str> for ColorSpec {
    fn from(hex: &str) -> Self {
        Self::Hex(hex.to_owned())
    }
}

fn srgb_to_linear(c: f32) -> f32 {
    if c <= 0.04045 {
        c / 12.92
    } else {
        ((c + 0.055) / 1.055).powf(2.4)
    }
}

fn parse_hex_color(raw: &str, path: &str) -> Result<[f32; 4], StageError> {
    let trimmed = raw.strip_prefix('#').unwrap_or(raw);
    let parse_byte = |slice: &str| {
        u8::from_str_radix(slice, 16).map_err(|_| {
            StageError::new(
                "INVALID_MATERIAL",
                path,
                format!("invalid hex color '{raw}'"),
                "use #rgb, #rrggbb, or #rrggbbaa hex syntax, e.g. \"#ff6633\"",
            )
        })
    };
    let (r, g, b, a) = match trimmed.len() {
        3 => {
            let expand = |ch: &str| -> Result<u8, StageError> {
                let n = parse_byte(ch)?;
                Ok(n * 17)
            };
            (
                expand(&trimmed[0..1])?,
                expand(&trimmed[1..2])?,
                expand(&trimmed[2..3])?,
                255_u8,
            )
        }
        6 => (
            parse_byte(&trimmed[0..2])?,
            parse_byte(&trimmed[2..4])?,
            parse_byte(&trimmed[4..6])?,
            255_u8,
        ),
        8 => (
            parse_byte(&trimmed[0..2])?,
            parse_byte(&trimmed[2..4])?,
            parse_byte(&trimmed[4..6])?,
            parse_byte(&trimmed[6..8])?,
        ),
        _ => {
            return Err(StageError::new(
                "INVALID_MATERIAL",
                path,
                format!("invalid hex color length in '{raw}'"),
                "use #rgb, #rrggbb, or #rrggbbaa hex syntax, e.g. \"#ff6633\"",
            ));
        }
    };
    Ok([
        srgb_to_linear(f32::from(r) / 255.0),
        srgb_to_linear(f32::from(g) / 255.0),
        srgb_to_linear(f32::from(b) / 255.0),
        f32::from(a) / 255.0,
    ])
}

/// Custom PBR material overrides, optionally layered over a named preset.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct CustomMaterialSpec {
    pub preset: Option<MaterialPreset>,
    pub name: Option<String>,
    pub color: Option<ColorSpec>,
    pub metallic: Option<f32>,
    pub roughness: Option<f32>,
    pub emissive: Option<[f32; 3]>,
    pub unlit: Option<bool>,
    pub blend: Option<bool>,
    pub double_sided: Option<bool>,
}

/// Either a named [`MaterialPreset`] string or a [`CustomMaterialSpec`] object.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum MaterialSpec {
    Preset(MaterialPreset),
    Custom(CustomMaterialSpec),
}

impl Default for MaterialSpec {
    fn default() -> Self {
        Self::Preset(MaterialPreset::Clay)
    }
}

impl From<MaterialPreset> for MaterialSpec {
    fn from(preset: MaterialPreset) -> Self {
        Self::Preset(preset)
    }
}

impl From<CustomMaterialSpec> for MaterialSpec {
    fn from(custom: CustomMaterialSpec) -> Self {
        Self::Custom(custom)
    }
}

impl MaterialSpec {
    /// Resolve and validate this specification into a concrete [`Material`].
    fn resolve(&self, path: &str) -> Result<Material, StageError> {
        match self {
            Self::Preset(preset) => Ok(preset.to_material()),
            Self::Custom(spec) => {
                let mut mat = spec
                    .preset
                    .map_or_else(Material::default, MaterialPreset::to_material);
                if let Some(name) = &spec.name {
                    mat.name.clone_from(name);
                }
                if let Some(color) = &spec.color {
                    mat.base_color = color.to_linear_rgba(&format!("{path}.color"))?;
                }
                if let Some(metallic) = spec.metallic {
                    if !(metallic.is_finite() && (0.0..=1.0).contains(&metallic)) {
                        return Err(StageError::new(
                            "INVALID_MATERIAL",
                            format!("{path}.metallic"),
                            format!("metallic must be in [0.0, 1.0], got {metallic}"),
                            "set metallic between 0.0 (dielectric) and 1.0 (metal)",
                        ));
                    }
                    mat.metallic = metallic;
                }
                if let Some(roughness) = spec.roughness {
                    if !(roughness.is_finite() && (0.0..=1.0).contains(&roughness)) {
                        return Err(StageError::new(
                            "INVALID_MATERIAL",
                            format!("{path}.roughness"),
                            format!("roughness must be in [0.0, 1.0], got {roughness}"),
                            "set roughness between 0.0 (mirror) and 1.0 (diffuse)",
                        ));
                    }
                    mat.roughness = roughness;
                }
                if let Some(emissive) = spec.emissive {
                    if !emissive.into_iter().all(|c| c.is_finite() && c >= 0.0) {
                        return Err(StageError::new(
                            "INVALID_MATERIAL",
                            format!("{path}.emissive"),
                            format!(
                                "emissive RGB must contain finite non-negative values, got {emissive:?}"
                            ),
                            "provide three non-negative linear floats, e.g. [1.0, 0.5, 0.1]",
                        ));
                    }
                    mat.emissive = emissive;
                }
                if let Some(unlit) = spec.unlit {
                    mat.unlit = unlit;
                }
                if let Some(blend) = spec.blend {
                    mat.blend = blend;
                }
                if let Some(double_sided) = spec.double_sided {
                    mat.double_sided = double_sided;
                }
                Ok(mat)
            }
        }
    }
}

/// Declarative specification for a single stage entity.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct EntitySpec {
    pub id: String,
    pub shape: ShapeSpec,
    pub at: [f32; 3],
    /// `YXZ` Euler rotation in degrees (`[pitch_x, yaw_y, roll_z]`).
    pub rot_deg: [f32; 3],
    pub scale: ScaleSpec,
    pub look_at: Option<[f32; 3]>,
    pub material: MaterialSpec,
}

impl EntitySpec {
    /// Start building an entity with a unique `id` and procedural `shape`.
    #[must_use]
    pub fn new(id: impl Into<String>, shape: ShapeSpec) -> Self {
        Self {
            id: id.into(),
            shape,
            ..Self::default()
        }
    }

    /// Place the entity at world coordinates `[x, y, z]`.
    #[must_use]
    pub const fn at(mut self, at: [f32; 3]) -> Self {
        self.at = at;
        self
    }

    /// Set `YXZ` Euler rotation in degrees `[pitch_x, yaw_y, roll_z]`.
    #[must_use]
    pub const fn rot_deg(mut self, rot_deg: [f32; 3]) -> Self {
        self.rot_deg = rot_deg;
        self
    }

    /// Set uniform or per-axis scale.
    #[must_use]
    pub fn scale(mut self, scale: impl Into<ScaleSpec>) -> Self {
        self.scale = scale.into();
        self
    }

    /// Aim the entity's local `+Z` axis toward world point `target`.
    #[must_use]
    pub const fn look_at(mut self, target: [f32; 3]) -> Self {
        self.look_at = Some(target);
        self
    }

    /// Set a material preset or custom PBR specification.
    #[must_use]
    pub fn material(mut self, material: impl Into<MaterialSpec>) -> Self {
        self.material = material.into();
        self
    }
}

/// Complete declarative stage specification.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct SceneSpec {
    pub light: LightPreset,
    pub camera: CameraSpec,
    pub entities: Vec<EntitySpec>,
}

/// Atomic mutation operation applied via [`Stage::apply_ops`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "op", rename_all = "snake_case", deny_unknown_fields)]
pub enum StageOp {
    Spawn(EntitySpec),
    Move {
        id: String,
        at: [f32; 3],
    },
    RotateDeg {
        id: String,
        rot_deg: [f32; 3],
    },
    Scale {
        id: String,
        scale: ScaleSpec,
    },
    LookAt {
        id: String,
        target: [f32; 3],
    },
    SetMaterial {
        id: String,
        material: MaterialSpec,
    },
    SetLight {
        light: LightPreset,
    },
    SetCamera {
        camera: CameraSpec,
    },
    Focus {
        id: String,
        #[serde(default = "default_fill")]
        fill: f32,
        #[serde(default = "default_auto_yaw")]
        yaw_deg: f32,
        #[serde(default = "default_auto_pitch")]
        pitch_deg: f32,
    },
    Remove {
        id: String,
    },
}

/// Machine-readable error with exact field path and actionable fix hint.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct StageError {
    pub code: &'static str,
    pub path: String,
    pub message: String,
    pub hint: String,
}

impl StageError {
    fn new(
        code: &'static str,
        path: impl Into<String>,
        message: impl Into<String>,
        hint: impl Into<String>,
    ) -> Self {
        Self {
            code,
            path: path.into(),
            message: message.into(),
            hint: hint.into(),
        }
    }
}

impl fmt::Display for StageError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "[{}] {}: {} (hint: {})",
            self.code, self.path, self.message, self.hint
        )
    }
}

impl std::error::Error for StageError {}

/// Severity level for spatial oracle [`Diagnostic`] entries.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Severity {
    Error,
    Warn,
    Info,
}

/// Actionable spatial health diagnostic produced by [`Stage::inspect`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct Diagnostic {
    pub code: &'static str,
    pub severity: Severity,
    pub entity: Option<String>,
    pub message: String,
    pub fix: String,
}

/// Per-entity world bounds and viewport projection report.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct EntityReport {
    pub id: String,
    pub world_min: [f32; 3],
    pub world_max: [f32; 3],
    pub center: [f32; 3],
    pub distance: f32,
    /// Clamped `[x0, y0, x1, y1]` in `[0..1]` viewport space (`y=0` at top), or `None` if offscreen.
    pub screen_box: Option<[f32; 4]>,
    /// Percentage (`0..100`) of viewport area covered by the visible screen box.
    pub coverage_pct: f32,
    pub in_view: bool,
    pub clipped: bool,
    pub behind_camera: bool,
    pub triangles: usize,
}

/// Full spatial oracle report returned by [`Stage::inspect`].
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct StageReport {
    pub viewport: [u32; 2],
    pub entity_count: usize,
    pub triangles: usize,
    pub materials: usize,
    pub bounds_min: [f32; 3],
    pub bounds_max: [f32; 3],
    pub camera_eye: [f32; 3],
    pub light_preset: LightPreset,
    pub entities: Vec<EntityReport>,
    pub diagnostics: Vec<Diagnostic>,
}

impl StageReport {
    /// Returns `true` if any diagnostic has [`Severity::Error`].
    #[must_use]
    pub fn has_errors(&self) -> bool {
        self.diagnostics
            .iter()
            .any(|diag| diag.severity == Severity::Error)
    }

    /// Returns `true` when there are no error or warning diagnostics.
    #[must_use]
    pub fn is_healthy(&self) -> bool {
        self.diagnostics
            .iter()
            .all(|diag| diag.severity == Severity::Info)
    }
}

/// Declarative, transactionally validated 3D stage with built-in spatial oracle.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Stage {
    spec: SceneSpec,
}

impl Stage {
    /// Create an empty stage with default studio lighting and auto-frame camera.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Build a validated stage from an in-memory [`SceneSpec`].
    ///
    /// # Errors
    /// Returns a structured [`StageError`] if any entity, transform, material, or camera is invalid.
    pub fn from_spec(spec: SceneSpec) -> Result<Self, StageError> {
        validate_spec(&spec)?;
        Ok(Self { spec })
    }

    /// Parse and validate a stage from a `JSON` [`SceneSpec`].
    ///
    /// # Errors
    /// Returns `INVALID_JSON` on syntax/schema errors or a validation [`StageError`].
    pub fn from_json(json: &str) -> Result<Self, StageError> {
        let spec: SceneSpec = serde_json::from_str(json).map_err(|err| {
            StageError::new(
                "INVALID_JSON",
                format!("line {}:{}", err.line(), err.column()),
                err.to_string(),
                "check JSON syntax and allowed SceneSpec fields (light, camera, entities)",
            )
        })?;
        Self::from_spec(spec)
    }

    /// Serialize the stage back into pretty-printed `JSON`.
    ///
    /// # Errors
    /// Returns `INVALID_JSON` if serialization fails.
    pub fn to_json(&self) -> Result<String, StageError> {
        serde_json::to_string_pretty(&self.spec).map_err(|err| {
            StageError::new(
                "INVALID_JSON",
                "stage",
                err.to_string(),
                "ensure all numeric fields in the stage are finite",
            )
        })
    }

    /// Read-only view of the underlying [`SceneSpec`].
    #[must_use]
    pub const fn spec(&self) -> &SceneSpec {
        &self.spec
    }

    /// Look up an entity specification by its unique id.
    #[must_use]
    pub fn entity(&self, id: &str) -> Option<&EntitySpec> {
        self.spec.entities.iter().find(|e| e.id == id)
    }

    /// Validate and append an entity to the stage.
    ///
    /// # Errors
    /// Fails atomically without mutating the stage if the id is empty/duplicate
    /// or any entity attribute is invalid.
    pub fn spawn(&mut self, entity: EntitySpec) -> Result<&mut Self, StageError> {
        self.apply_ops(&[StageOp::Spawn(entity)])?;
        Ok(self)
    }

    /// Set the lighting preset.
    pub fn set_light(&mut self, light: LightPreset) -> &mut Self {
        self.spec.light = light;
        self
    }

    /// Validate and replace the stage camera.
    ///
    /// # Errors
    /// Fails atomically if the camera parameters are degenerate or non-finite.
    pub fn set_camera(&mut self, camera: CameraSpec) -> Result<&mut Self, StageError> {
        validate_camera(camera, "camera")?;
        self.spec.camera = camera;
        Ok(self)
    }

    /// Apply a sequence of [`StageOp`] mutations atomically.
    ///
    /// All operations and the resulting scene are validated before committing.
    /// If any operation fails, the stage remains untouched.
    ///
    /// # Errors
    /// Returns a [`StageError`] identifying the failing operation index and field path.
    pub fn apply_ops(&mut self, ops: &[StageOp]) -> Result<(), StageError> {
        let mut staged = self.spec.clone();
        for (idx, op) in ops.iter().enumerate() {
            let prefix = format!("ops[{idx}]");
            apply_single_op(&mut staged, op, &prefix)?;
        }
        validate_spec(&staged)?;
        self.spec = staged;
        Ok(())
    }

    /// Parse a `JSON` array of [`StageOp`]s and apply them atomically.
    ///
    /// # Errors
    /// Returns `INVALID_JSON` on parse failure or the first failing operation's [`StageError`].
    pub fn apply_ops_json(&mut self, json: &str) -> Result<(), StageError> {
        let ops: Vec<StageOp> = serde_json::from_str(json).map_err(|err| {
            StageError::new(
                "INVALID_JSON",
                format!("ops line {}:{}", err.line(), err.column()),
                err.to_string(),
                "provide a JSON array of StageOp objects tagged with \"op\"",
            )
        })?;
        self.apply_ops(&ops)
    }

    /// Compute the WebGPU `[0, 1]` clip-depth view-projection matrix and camera eye.
    ///
    /// # Errors
    /// Returns `CAMERA_DEGENERATE` if `aspect` is not finite/positive or camera
    /// parameters cannot produce an invertible projection.
    pub fn view_projection(&self, aspect: f32) -> Result<(Mat4, Vec3), StageError> {
        if !(aspect.is_finite() && aspect > 0.0) {
            return Err(StageError::new(
                "CAMERA_DEGENERATE",
                "viewport",
                format!("aspect ratio must be finite and positive, got {aspect}"),
                "pass a positive viewport width and height",
            ));
        }
        let evaluated = evaluate_entities(&self.spec.entities)?;
        compute_camera_vp(self.spec.camera, &evaluated, aspect)
    }

    /// Run the CPU spatial oracle for the given `[width, height]` viewport.
    ///
    /// # Errors
    /// Returns `CAMERA_DEGENERATE` if either viewport dimension is zero or the
    /// stage camera is degenerate.
    #[allow(clippy::cast_precision_loss)]
    pub fn inspect(&self, viewport: [u32; 2]) -> Result<StageReport, StageError> {
        if viewport[0] == 0 || viewport[1] == 0 {
            return Err(StageError::new(
                "CAMERA_DEGENERATE",
                "viewport",
                format!("viewport dimensions must be non-zero, got {viewport:?}"),
                "pass positive [width, height] dimensions such as [1280, 720]",
            ));
        }
        let aspect = viewport[0] as f32 / viewport[1] as f32;
        let evaluated = evaluate_entities(&self.spec.entities)?;
        let (vp, eye) = compute_camera_vp(self.spec.camera, &evaluated, aspect)?;

        let mut diagnostics = Vec::new();
        if evaluated.is_empty() {
            diagnostics.push(Diagnostic {
                code: "EMPTY_STAGE",
                severity: Severity::Error,
                entity: None,
                message: "stage contains no entities".into(),
                fix: "spawn at least one entity with Stage::spawn or StageOp::Spawn".into(),
            });
            return Ok(StageReport {
                viewport,
                entity_count: 0,
                triangles: 0,
                materials: 0,
                bounds_min: [0.0; 3],
                bounds_max: [0.0; 3],
                camera_eye: eye.to_array(),
                light_preset: self.spec.light,
                entities: Vec::new(),
                diagnostics,
            });
        }

        let mut scene_min = Vec3::splat(f32::INFINITY);
        let mut scene_max = Vec3::splat(f32::NEG_INFINITY);
        let mut total_triangles = 0_usize;
        let mut unique_materials = HashSet::new();
        let mut entity_reports = Vec::with_capacity(evaluated.len());

        for item in &evaluated {
            scene_min = scene_min.min(item.world_min);
            scene_max = scene_max.max(item.world_max);
            total_triangles += item.triangles;
            unique_materials.insert(material_key(&item.material));

            let center = (item.world_min + item.world_max) * 0.5;
            let distance = eye.distance(center);
            let proj = project_aabb(item.world_min, item.world_max, vp);
            collect_entity_diagnostics(item, eye, &proj, &mut diagnostics);

            entity_reports.push(EntityReport {
                id: item.id.clone(),
                world_min: item.world_min.to_array(),
                world_max: item.world_max.to_array(),
                center: center.to_array(),
                distance,
                screen_box: proj.screen_box,
                coverage_pct: proj.coverage_pct,
                in_view: proj.in_view,
                clipped: proj.clipped,
                behind_camera: proj.behind_camera,
                triangles: item.triangles,
            });
        }

        Ok(StageReport {
            viewport,
            entity_count: entity_reports.len(),
            triangles: total_triangles,
            materials: unique_materials.len(),
            bounds_min: scene_min.to_array(),
            bounds_max: scene_max.to_array(),
            camera_eye: eye.to_array(),
            light_preset: self.spec.light,
            entities: entity_reports,
            diagnostics,
        })
    }

    /// Convenience shortcut returning only the [`Diagnostic`] list from [`Stage::inspect`].
    ///
    /// # Errors
    /// Propagates viewport or camera errors from [`Stage::inspect`].
    pub fn diagnose(&self, viewport: [u32; 2]) -> Result<Vec<Diagnostic>, StageError> {
        Ok(self.inspect(viewport)?.diagnostics)
    }

    /// Compile this stage into a deduplicated, validated [`Scene`] ready for rendering.
    ///
    /// Identical shapes and identical materials are automatically shared across
    /// instances so the renderer batches them with zero overhead.
    ///
    /// # Errors
    /// Returns `EMPTY_STAGE` if there are no entities, or a validation [`StageError`].
    pub fn to_scene(&self) -> Result<Scene, StageError> {
        if self.spec.entities.is_empty() {
            return Err(StageError::new(
                "EMPTY_STAGE",
                "entities",
                "cannot compile an empty stage into a Scene",
                "spawn at least one entity before calling Stage::to_scene",
            ));
        }
        validate_spec(&self.spec)?;

        let mut scene = Scene::default();
        let mut geom_map: HashMap<ShapeKey, usize> = HashMap::new();
        let mut mat_map: HashMap<MaterialKey, usize> = HashMap::new();

        for (idx, entity) in self.spec.entities.iter().enumerate() {
            let path = format!("entities[{idx}]");
            let transform = build_transform(entity, &path)?;
            let material = entity.material.resolve(&format!("{path}.material"))?;

            let shape_key = entity.shape.key();
            let geometry_idx = if let Some(&existing) = geom_map.get(&shape_key) {
                existing
            } else {
                let next = scene.geometries.len();
                scene.geometries.push(entity.shape.build_geometry());
                geom_map.insert(shape_key, next);
                next
            };

            let m_key = material_key(&material);
            let material_idx = if let Some(&existing) = mat_map.get(&m_key) {
                existing
            } else {
                let next = scene.materials.len();
                scene.materials.push(material);
                mat_map.insert(m_key, next);
                next
            };

            scene.instances.push(Instance {
                geometry: geometry_idx,
                material: material_idx,
                transform,
            });
        }

        scene.validate().map_err(|err| {
            StageError::new(
                "SCENE_INVALID",
                "entities",
                err.to_string(),
                "verify all entities have finite dimensions, materials, and invertible transforms",
            )
        })?;
        Ok(scene)
    }

    /// Compile this stage into a [`World`] with one root actor containing the stage scene.
    ///
    /// # Errors
    /// Propagates any error from [`Stage::to_scene`] or [`World::add`].
    pub fn to_world(&self) -> Result<World, StageError> {
        let scene = self.to_scene()?;
        let mut world = World::default();
        world.add(scene, Mat4::IDENTITY).map_err(|err| {
            StageError::new(
                "WORLD_INVALID",
                "entities",
                err.to_string(),
                "verify all entity transforms are affine and within instance budgets",
            )
        })?;
        Ok(world)
    }
}

#[derive(Clone, PartialEq, Eq, Hash)]
struct MaterialKey {
    name: String,
    base_color: [u32; 4],
    metallic: u32,
    roughness: u32,
    emissive: [u32; 3],
    unlit: bool,
    blend: bool,
    double_sided: bool,
}

fn material_key(m: &Material) -> MaterialKey {
    MaterialKey {
        name: m.name.clone(),
        base_color: m.base_color.map(f32_bits),
        metallic: f32_bits(m.metallic),
        roughness: f32_bits(m.roughness),
        emissive: m.emissive.map(f32_bits),
        unlit: m.unlit,
        blend: m.blend,
        double_sided: m.double_sided,
    }
}

struct EvaluatedEntity {
    id: String,
    world_min: Vec3,
    world_max: Vec3,
    local_bounds: Bounds,
    transform: Mat4,
    triangles: usize,
    material: Material,
}

fn evaluate_entities(entities: &[EntitySpec]) -> Result<Vec<EvaluatedEntity>, StageError> {
    let mut cache: HashMap<ShapeKey, Geometry> = HashMap::new();
    let mut out = Vec::with_capacity(entities.len());

    for (idx, entity) in entities.iter().enumerate() {
        let path = format!("entities[{idx}]");
        let transform = build_transform(entity, &path)?;
        let material = entity.material.resolve(&format!("{path}.material"))?;
        let key = entity.shape.key();
        let geom = cache
            .entry(key)
            .or_insert_with(|| entity.shape.build_geometry());

        let (world_min, world_max) = transformed_vertex_aabb(geom, transform);
        out.push(EvaluatedEntity {
            id: entity.id.clone(),
            world_min,
            world_max,
            local_bounds: geom.bounds(),
            transform,
            triangles: geom.indices.len() / 3,
            material,
        });
    }
    Ok(out)
}

fn transformed_vertex_aabb(geom: &Geometry, transform: Mat4) -> (Vec3, Vec3) {
    let mut min = Vec3::splat(f32::INFINITY);
    let mut max = Vec3::splat(f32::NEG_INFINITY);
    for v in &geom.vertices {
        let p = transform.transform_point3(Vec3::from_array(v.position));
        min = min.min(p);
        max = max.max(p);
    }
    (min, max)
}

fn build_transform(entity: &EntitySpec, path: &str) -> Result<Mat4, StageError> {
    let pos = Vec3::from_array(entity.at);
    if !pos.is_finite() {
        return Err(StageError::new(
            "SINGULAR_TRANSFORM",
            format!("{path}.at"),
            format!("position contains non-finite coordinates: {:?}", entity.at),
            "provide finite [x, y, z] coordinates",
        ));
    }

    let scale = entity.scale.as_vec3();
    if !(scale.is_finite()
        && scale.x.abs() >= MIN_SCALE_ABS
        && scale.y.abs() >= MIN_SCALE_ABS
        && scale.z.abs() >= MIN_SCALE_ABS)
    {
        return Err(StageError::new(
            "INVALID_SCALE",
            format!("{path}.scale"),
            format!("scale must be finite with non-zero components, got {scale:?}"),
            "use a non-zero uniform scalar (e.g. 1.0) or [sx, sy, sz] with |s| >= 1e-6",
        ));
    }

    if !entity.rot_deg.into_iter().all(f32::is_finite) {
        return Err(StageError::new(
            "SINGULAR_TRANSFORM",
            format!("{path}.rot_deg"),
            format!("rotation contains non-finite angles: {:?}", entity.rot_deg),
            "provide finite Euler degrees [pitch_x, yaw_y, roll_z]",
        ));
    }

    // YXZ Euler convention: apply Z (roll), then X (pitch), then Y (yaw).
    let euler_rot = Quat::from_euler(
        EulerRot::YXZ,
        entity.rot_deg[1].to_radians(),
        entity.rot_deg[0].to_radians(),
        entity.rot_deg[2].to_radians(),
    );

    let rotation = if let Some(target_arr) = entity.look_at {
        let target = Vec3::from_array(target_arr);
        if !target.is_finite() {
            return Err(StageError::new(
                "SINGULAR_TRANSFORM",
                format!("{path}.look_at"),
                format!("look_at target contains non-finite values: {target_arr:?}"),
                "provide a finite [x, y, z] target distinct from entity position",
            ));
        }
        let delta = target - pos;
        if delta.length_squared() < 1e-10 {
            return Err(StageError::new(
                "SINGULAR_TRANSFORM",
                format!("{path}.look_at"),
                format!(
                    "look_at target {target_arr:?} coincides with entity position {:?}",
                    entity.at
                ),
                "choose a look_at target distinct from the entity's `at` position",
            ));
        }
        let forward = delta.normalize();
        let up_ref = if forward.y.abs() > 0.999 {
            Vec3::Z
        } else {
            Vec3::Y
        };
        let right = up_ref.cross(forward).normalize();
        let up = forward.cross(right);
        let look_rot = Quat::from_mat3(&Mat3::from_cols(right, up, forward));
        look_rot * euler_rot
    } else {
        euler_rot
    };

    let matrix = Mat4::from_scale_rotation_translation(scale, rotation, pos);
    if !affine(matrix) {
        return Err(StageError::new(
            "SINGULAR_TRANSFORM",
            path,
            format!(
                "entity '{}' produced a singular or non-finite transform",
                entity.id
            ),
            "ensure position, rotation, and non-zero scale produce an invertible transform",
        ));
    }
    Ok(matrix)
}

fn validate_entity(entity: &EntitySpec, path: &str) -> Result<(), StageError> {
    if entity.id.trim().is_empty() {
        return Err(StageError::new(
            "INVALID_ID",
            format!("{path}.id"),
            "entity id must be non-empty",
            "assign a unique non-empty string id such as \"hero\"",
        ));
    }
    entity.shape.validate(&format!("{path}.shape"))?;
    let _ = build_transform(entity, path)?;
    let _ = entity.material.resolve(&format!("{path}.material"))?;
    Ok(())
}

fn validate_camera(camera: CameraSpec, path: &str) -> Result<(), StageError> {
    match camera {
        CameraSpec::AutoFrame {
            yaw_deg,
            pitch_deg,
            fill,
        } => {
            if !(yaw_deg.is_finite()
                && pitch_deg.is_finite()
                && (-89.5..=89.5).contains(&pitch_deg))
            {
                return Err(StageError::new(
                    "CAMERA_DEGENERATE",
                    path,
                    format!(
                        "auto_frame angles must be finite with pitch_deg in [-89.5, 89.5], got yaw={yaw_deg}, pitch={pitch_deg}"
                    ),
                    "keep yaw_deg finite and pitch_deg between -89 and 89 degrees",
                ));
            }
            if !(fill.is_finite() && (0.05..=0.98).contains(&fill)) {
                return Err(StageError::new(
                    "CAMERA_DEGENERATE",
                    format!("{path}.fill"),
                    format!("auto_frame fill must be in [0.05, 0.98], got {fill}"),
                    "set fill to a value such as 0.72",
                ));
            }
        }
        CameraSpec::Orbit {
            yaw_deg,
            pitch_deg,
            distance,
        } => {
            if !(yaw_deg.is_finite() && pitch_deg.is_finite()) {
                return Err(StageError::new(
                    "CAMERA_DEGENERATE",
                    path,
                    format!("orbit angles must be finite, got yaw={yaw_deg}, pitch={pitch_deg}"),
                    "provide finite yaw_deg and pitch_deg values",
                ));
            }
            if !(distance.is_finite() && distance > 0.0) {
                return Err(StageError::new(
                    "CAMERA_DEGENERATE",
                    format!("{path}.distance"),
                    format!("orbit distance must be finite and positive, got {distance}"),
                    "set distance > 0.0 (1.0 frames the full scene)",
                ));
            }
        }
        CameraSpec::LookAt {
            eye,
            target,
            fov_deg,
        } => {
            let eye_v = Vec3::from_array(eye);
            let target_v = Vec3::from_array(target);
            if !(eye_v.is_finite() && target_v.is_finite()) {
                return Err(StageError::new(
                    "CAMERA_DEGENERATE",
                    path,
                    format!("look_at eye ({eye:?}) and target ({target:?}) must be finite"),
                    "provide finite 3D coordinates for eye and target",
                ));
            }
            if eye_v.distance_squared(target_v) < 1e-10 {
                return Err(StageError::new(
                    "CAMERA_DEGENERATE",
                    path,
                    format!("look_at eye {eye:?} and target {target:?} coincide"),
                    "separate eye and target by at least 1e-4 units",
                ));
            }
            if !(fov_deg.is_finite() && fov_deg > 1.0 && fov_deg < 179.0) {
                return Err(StageError::new(
                    "CAMERA_DEGENERATE",
                    format!("{path}.fov_deg"),
                    format!("look_at fov_deg must be in (1.0, 179.0), got {fov_deg}"),
                    "use a standard vertical FOV such as 38.0 or 45.0 degrees",
                ));
            }
        }
    }
    Ok(())
}

fn validate_spec(spec: &SceneSpec) -> Result<(), StageError> {
    validate_camera(spec.camera, "camera")?;
    let mut seen = HashSet::with_capacity(spec.entities.len());
    for (idx, entity) in spec.entities.iter().enumerate() {
        let path = format!("entities[{idx}]");
        validate_entity(entity, &path)?;
        if !seen.insert(entity.id.as_str()) {
            return Err(StageError::new(
                "DUPLICATE_ID",
                format!("{path}.id"),
                format!("duplicate entity id '{}'", entity.id),
                "give every entity a unique id or update the existing entity with Move/Scale/SetMaterial",
            ));
        }
    }
    Ok(())
}

fn available_ids_hint(spec: &SceneSpec, missing: &str) -> String {
    if spec.entities.is_empty() {
        format!("stage is empty; spawn '{missing}' first")
    } else {
        let ids: Vec<&str> = spec.entities.iter().map(|e| e.id.as_str()).collect();
        format!("use an existing id ({ids:?}) or spawn '{missing}' first")
    }
}

fn find_entity_mut<'a>(
    spec: &'a mut SceneSpec,
    id: &str,
    path: &str,
) -> Result<&'a mut EntitySpec, StageError> {
    let hint = available_ids_hint(spec, id);
    spec.entities
        .iter_mut()
        .find(|e| e.id == id)
        .ok_or_else(|| {
            StageError::new(
                "UNKNOWN_ENTITY",
                format!("{path}.id"),
                format!("no entity found with id '{id}'"),
                hint,
            )
        })
}

fn apply_single_op(spec: &mut SceneSpec, op: &StageOp, path: &str) -> Result<(), StageError> {
    match op {
        StageOp::Spawn(entity) => {
            validate_entity(entity, path)?;
            if spec.entities.iter().any(|e| e.id == entity.id) {
                return Err(StageError::new(
                    "DUPLICATE_ID",
                    format!("{path}.id"),
                    format!("entity '{}' already exists", entity.id),
                    "choose a new unique id or remove/update the existing entity",
                ));
            }
            spec.entities.push(entity.clone());
        }
        StageOp::Move { id, at } => {
            let entity = find_entity_mut(spec, id, path)?;
            entity.at = *at;
            validate_entity(entity, path)?;
        }
        StageOp::RotateDeg { id, rot_deg } => {
            let entity = find_entity_mut(spec, id, path)?;
            entity.rot_deg = *rot_deg;
            entity.look_at = None;
            validate_entity(entity, path)?;
        }
        StageOp::Scale { id, scale } => {
            let entity = find_entity_mut(spec, id, path)?;
            entity.scale = *scale;
            validate_entity(entity, path)?;
        }
        StageOp::LookAt { id, target } => {
            let entity = find_entity_mut(spec, id, path)?;
            entity.look_at = Some(*target);
            entity.rot_deg = [0.0, 0.0, 0.0];
            validate_entity(entity, path)?;
        }
        StageOp::SetMaterial { id, material } => {
            let entity = find_entity_mut(spec, id, path)?;
            entity.material = material.clone();
            validate_entity(entity, path)?;
        }
        StageOp::SetLight { light } => {
            spec.light = *light;
        }
        StageOp::SetCamera { camera } => {
            validate_camera(*camera, path)?;
            spec.camera = *camera;
        }
        StageOp::Focus {
            id,
            fill,
            yaw_deg,
            pitch_deg,
        } => {
            validate_camera(
                CameraSpec::AutoFrame {
                    yaw_deg: *yaw_deg,
                    pitch_deg: *pitch_deg,
                    fill: *fill,
                },
                path,
            )?;
            let Some(entity) = spec.entities.iter().find(|e| e.id == *id) else {
                return Err(StageError::new(
                    "UNKNOWN_ENTITY",
                    format!("{path}.id"),
                    format!("cannot focus unknown entity '{id}'"),
                    available_ids_hint(spec, id),
                ));
            };
            let transform = build_transform(entity, path)?;
            let geom = entity.shape.build_geometry();
            let (world_min, world_max) = transformed_vertex_aabb(&geom, transform);
            let (eye, target) = frame_aabb_eye_target(
                world_min,
                world_max,
                *yaw_deg,
                *pitch_deg,
                *fill,
                DEFAULT_FOV_DEG,
                1.0,
            );
            spec.camera = CameraSpec::LookAt {
                eye: eye.to_array(),
                target: target.to_array(),
                fov_deg: DEFAULT_FOV_DEG,
            };
        }
        StageOp::Remove { id } => {
            let Some(pos) = spec.entities.iter().position(|e| e.id == *id) else {
                return Err(StageError::new(
                    "UNKNOWN_ENTITY",
                    format!("{path}.id"),
                    format!("cannot remove unknown entity '{id}'"),
                    available_ids_hint(spec, id),
                ));
            };
            spec.entities.remove(pos);
        }
    }
    Ok(())
}

fn aabb_corners(min: Vec3, max: Vec3) -> [Vec3; 8] {
    [
        Vec3::new(min.x, min.y, min.z),
        Vec3::new(max.x, min.y, min.z),
        Vec3::new(min.x, max.y, min.z),
        Vec3::new(max.x, max.y, min.z),
        Vec3::new(min.x, min.y, max.z),
        Vec3::new(max.x, min.y, max.z),
        Vec3::new(min.x, max.y, max.z),
        Vec3::new(max.x, max.y, max.z),
    ]
}

fn frame_aabb_eye_target(
    world_min: Vec3,
    world_max: Vec3,
    yaw_deg: f32,
    pitch_deg: f32,
    fill: f32,
    fov_deg: f32,
    aspect: f32,
) -> (Vec3, Vec3) {
    let target = (world_min + world_max) * 0.5;
    let half = (world_max - world_min) * 0.5;
    let radius = half.length().max(1e-3);

    let yaw = yaw_deg.to_radians();
    let pitch = pitch_deg.to_radians().clamp(-1.55, 1.55);
    let direction = Vec3::new(
        yaw.sin() * pitch.cos(),
        pitch.sin(),
        yaw.cos() * pitch.cos(),
    )
    .normalize();

    let fwd = -direction;
    let up_ref = if fwd.y.abs() > 0.999 {
        Vec3::Z
    } else {
        Vec3::Y
    };
    let right = fwd.cross(up_ref).normalize();
    let up = right.cross(fwd);

    let tan_half_y = (fov_deg.to_radians() * 0.5).tan();
    let tan_half_x = tan_half_y * aspect;

    let corners = aabb_corners(world_min, world_max);
    let mut rel_corners = [(0.0_f32, 0.0_f32, 0.0_f32); 8];
    let mut lo = radius * 0.25;
    let mut hi = lo;
    for (slot, corner) in rel_corners.iter_mut().zip(corners) {
        let rel = corner - target;
        let rx = rel.dot(right);
        let ry = rel.dot(up);
        let rz = rel.dot(fwd);
        *slot = (rx, ry, rz);
        let clear = -rz + radius * 0.25;
        let bound_x = rx.abs() / (fill * tan_half_x) - rz;
        let bound_y = ry.abs() / (fill * tan_half_y) - rz;
        lo = lo.max(clear);
        hi = hi.max(clear).max(bound_x).max(bound_y);
    }

    let fits = |d: f32| -> bool {
        let mut min_x = f32::INFINITY;
        let mut max_x = f32::NEG_INFINITY;
        let mut min_y = f32::INFINITY;
        let mut max_y = f32::NEG_INFINITY;
        for (rx, ry, rz) in rel_corners {
            let depth = d + rz;
            if depth <= 1e-5 {
                return false;
            }
            let nx = rx / (depth * tan_half_x);
            let ny = ry / (depth * tan_half_y);
            min_x = min_x.min(nx);
            max_x = max_x.max(nx);
            min_y = min_y.min(ny);
            max_y = max_y.max(ny);
        }
        let span_x = (max_x - min_x) * 0.5;
        let span_y = (max_y - min_y) * 0.5;
        let max_abs = min_x
            .abs()
            .max(max_x.abs())
            .max(min_y.abs())
            .max(max_y.abs());
        span_x <= fill && span_y <= fill && max_abs <= 0.98
    };

    while !fits(hi) {
        hi *= 2.0;
    }
    let distance = if fits(lo) {
        lo
    } else {
        for _ in 0..24 {
            let mid = 0.5 * (lo + hi);
            if fits(mid) {
                hi = mid;
            } else {
                lo = mid;
            }
        }
        hi
    };

    let eye = target + direction * distance;
    (eye, target)
}

fn compute_camera_vp(
    camera: CameraSpec,
    entities: &[EvaluatedEntity],
    aspect: f32,
) -> Result<(Mat4, Vec3), StageError> {
    validate_camera(camera, "camera")?;

    let (scene_min, scene_max) = if entities.is_empty() {
        (Vec3::splat(-1.0), Vec3::splat(1.0))
    } else {
        let mut lo = Vec3::splat(f32::INFINITY);
        let mut hi = Vec3::splat(f32::NEG_INFINITY);
        for item in entities {
            lo = lo.min(item.world_min);
            hi = hi.max(item.world_max);
        }
        (lo, hi)
    };

    let (vp, eye) = match camera {
        CameraSpec::AutoFrame {
            yaw_deg,
            pitch_deg,
            fill,
        } => {
            let (eye, target) = frame_aabb_eye_target(
                scene_min,
                scene_max,
                yaw_deg,
                pitch_deg,
                fill,
                DEFAULT_FOV_DEG,
                aspect,
            );
            let vp = look_at_vp(eye, target, DEFAULT_FOV_DEG, aspect, scene_min, scene_max);
            (vp, eye)
        }
        CameraSpec::Orbit {
            yaw_deg,
            pitch_deg,
            distance,
        } => {
            // Exact match to renderer Frame::new orbit math and Scene::extent bounds.
            let bounds = if entities.is_empty() {
                Bounds {
                    center: Vec3::ZERO,
                    half: Vec3::ONE,
                }
            } else {
                let mut lo = Vec3::splat(f32::INFINITY);
                let mut hi = Vec3::splat(f32::NEG_INFINITY);
                for item in entities {
                    let c = item.transform.transform_point3(item.local_bounds.center);
                    let e = Mat3::from_mat4(item.transform).abs() * item.local_bounds.half;
                    lo = lo.min(c - e);
                    hi = hi.max(c + e);
                }
                Bounds {
                    center: (hi + lo) * 0.5,
                    half: (hi - lo) * 0.5,
                }
            };
            let yaw = yaw_deg.to_radians();
            let pitch = pitch_deg.to_radians().clamp(-1.55, 1.55);
            let direction = Vec3::new(
                yaw.sin() * pitch.cos(),
                pitch.sin(),
                yaw.cos() * pitch.cos(),
            );
            let radius = bounds.half.length().max(0.0001);
            let fit = bounds.half.max_element().max(radius * 0.68);
            let dist = fit / (0.79 * (ORBIT_FOV_RAD * 0.5).tan() * aspect.min(1.0))
                * distance.clamp(0.05, 25.0);
            let eye = bounds.center + direction * dist;
            let near = (dist - radius * 1.05).max(radius * 0.001);
            let far = dist + radius * 2.5;
            let vp = Mat4::perspective_rh(ORBIT_FOV_RAD, aspect, near, far)
                * Mat4::look_at_rh(eye, bounds.center, Vec3::Y);
            (vp, eye)
        }
        CameraSpec::LookAt {
            eye,
            target,
            fov_deg,
        } => {
            let eye_v = Vec3::from_array(eye);
            let target_v = Vec3::from_array(target);
            let vp = look_at_vp(eye_v, target_v, fov_deg, aspect, scene_min, scene_max);
            (vp, eye_v)
        }
    };

    if !(eye.is_finite() && vp.is_finite() && vp.inverse().is_finite()) {
        return Err(StageError::new(
            "CAMERA_DEGENERATE",
            "camera",
            "camera produced a non-invertible or non-finite view-projection matrix",
            "check eye, target, fov_deg, and viewport aspect",
        ));
    }

    Ok((vp, eye))
}

fn look_at_vp(
    eye: Vec3,
    target: Vec3,
    fov_deg: f32,
    aspect: f32,
    scene_min: Vec3,
    scene_max: Vec3,
) -> Mat4 {
    let dir = (target - eye).normalize();
    let up = if dir.y.abs() > 0.999 {
        Vec3::Z
    } else {
        Vec3::Y
    };
    let dist = eye.distance(target);
    let max_corner_dist = aabb_corners(scene_min, scene_max)
        .into_iter()
        .map(|c| eye.distance(c))
        .fold(dist, f32::max);
    let near = (dist * 0.01).clamp(1e-4, 0.25);
    let far = (max_corner_dist * 2.5).max(dist * 10.0).max(near + 100.0);
    Mat4::perspective_rh(fov_deg.to_radians(), aspect, near, far)
        * Mat4::look_at_rh(eye, target, up)
}

fn collect_entity_diagnostics(
    item: &EvaluatedEntity,
    eye: Vec3,
    proj: &AabbProjection,
    diagnostics: &mut Vec<Diagnostic>,
) {
    let inside_aabb = eye.x >= item.world_min.x
        && eye.x <= item.world_max.x
        && eye.y >= item.world_min.y
        && eye.y <= item.world_max.y
        && eye.z >= item.world_min.z
        && eye.z <= item.world_max.z;

    if inside_aabb {
        diagnostics.push(Diagnostic {
            code: "CAMERA_INSIDE_BOUNDS",
            severity: Severity::Error,
            entity: Some(item.id.clone()),
            message: format!("camera eye {eye:?} lies inside entity '{}' bounds", item.id),
            fix: format!(
                "move camera outside [{:?}, {:?}] or apply Focus on '{}'",
                item.world_min.to_array(),
                item.world_max.to_array(),
                item.id
            ),
        });
    }

    if proj.behind_camera {
        diagnostics.push(Diagnostic {
            code: "BEHIND_CAMERA",
            severity: Severity::Error,
            entity: Some(item.id.clone()),
            message: format!("entity '{}' is completely behind the camera", item.id),
            fix: format!(
                "apply StageOp::Focus on '{}' or switch camera mode to auto_frame",
                item.id
            ),
        });
        return;
    }

    if !proj.in_view {
        diagnostics.push(Diagnostic {
            code: "OFFSCREEN_ENTITY",
            severity: Severity::Error,
            entity: Some(item.id.clone()),
            message: format!("entity '{}' falls outside the viewport frustum", item.id),
            fix: format!(
                "apply StageOp::Focus on '{}' or move it toward the camera target",
                item.id
            ),
        });
        return;
    }

    if proj.clipped {
        diagnostics.push(Diagnostic {
            code: "CLIPPED_SUBJECT",
            severity: Severity::Warn,
            entity: Some(item.id.clone()),
            message: format!(
                "entity '{}' is partially clipped by the viewport edges or near plane",
                item.id
            ),
            fix: format!(
                "pull the camera back or apply StageOp::Focus on '{}' with fill <= 0.8",
                item.id
            ),
        });
    }
    if proj.coverage_pct < TINY_COVERAGE_PCT {
        diagnostics.push(Diagnostic {
            code: "TINY_SUBJECT",
            severity: Severity::Warn,
            entity: Some(item.id.clone()),
            message: format!(
                "entity '{}' covers only {:.2}% of the viewport",
                item.id, proj.coverage_pct
            ),
            fix: format!(
                "scale up '{}' or apply StageOp::Focus to bring it closer",
                item.id
            ),
        });
    }
    if proj.coverage_pct > OVERSIZED_COVERAGE_PCT {
        diagnostics.push(Diagnostic {
            code: "OVERSIZED_SUBJECT",
            severity: Severity::Warn,
            entity: Some(item.id.clone()),
            message: format!(
                "entity '{}' covers {:.1}% of the viewport",
                item.id, proj.coverage_pct
            ),
            fix: format!(
                "move camera farther back or apply StageOp::Focus on '{}' with fill ~0.7",
                item.id
            ),
        });
    }
}

struct AabbProjection {
    screen_box: Option<[f32; 4]>,
    coverage_pct: f32,
    in_view: bool,
    clipped: bool,
    behind_camera: bool,
}

const AABB_EDGES: [(usize, usize); 12] = [
    (0, 1),
    (2, 3),
    (4, 5),
    (6, 7),
    (0, 2),
    (1, 3),
    (4, 6),
    (5, 7),
    (0, 4),
    (1, 5),
    (2, 6),
    (3, 7),
];

fn clip_to_screen(c: Vec4) -> [f32; 2] {
    let inv_w = 1.0 / c.w;
    let ndc_x = c.x * inv_w;
    let ndc_y = c.y * inv_w;
    [(ndc_x + 1.0) * 0.5, (1.0 - ndc_y) * 0.5]
}

fn project_aabb(world_min: Vec3, world_max: Vec3, vp: Mat4) -> AabbProjection {
    let corners = aabb_corners(world_min, world_max);
    let clips = corners.map(|p| vp * Vec4::new(p.x, p.y, p.z, 1.0));

    if clips.iter().all(|c| c.w <= MIN_CLIP_W) {
        return AabbProjection {
            screen_box: None,
            coverage_pct: 0.0,
            in_view: false,
            clipped: false,
            behind_camera: true,
        };
    }

    if clips.iter().all(|c| c.z > c.w && c.w > MIN_CLIP_W) {
        return AabbProjection {
            screen_box: None,
            coverage_pct: 0.0,
            in_view: false,
            clipped: false,
            behind_camera: false,
        };
    }

    let mut min_x = f32::INFINITY;
    let mut min_y = f32::INFINITY;
    let mut max_x = f32::NEG_INFINITY;
    let mut max_y = f32::NEG_INFINITY;
    let mut any_point = false;
    let mut clipped_near = false;

    let mut include_point = |c: Vec4| {
        if c.w > MIN_CLIP_W {
            let [sx, sy] = clip_to_screen(c);
            min_x = min_x.min(sx);
            min_y = min_y.min(sy);
            max_x = max_x.max(sx);
            max_y = max_y.max(sy);
            any_point = true;
        }
    };

    for c in clips {
        if c.w > MIN_CLIP_W && c.z >= 0.0 {
            include_point(c);
        } else {
            clipped_near = true;
        }
    }

    // Clip AABB edges against the WebGPU z = 0 near plane in homogeneous clip space.
    for (i, j) in AABB_EDGES {
        let a = clips[i];
        let b = clips[j];
        let a_in = a.w > MIN_CLIP_W && a.z >= 0.0;
        let b_in = b.w > MIN_CLIP_W && b.z >= 0.0;
        if a_in != b_in {
            let denom = b.z - a.z;
            if denom.abs() > 1e-12 {
                let t = (-a.z / denom).clamp(0.0, 1.0);
                include_point(a.lerp(b, t));
            }
        }
    }

    if !any_point || max_x <= 0.0 || min_x >= 1.0 || max_y <= 0.0 || min_y >= 1.0 {
        return AabbProjection {
            screen_box: None,
            coverage_pct: 0.0,
            in_view: false,
            clipped: false,
            behind_camera: false,
        };
    }

    let cx0 = min_x.clamp(0.0, 1.0);
    let cy0 = min_y.clamp(0.0, 1.0);
    let cx1 = max_x.clamp(0.0, 1.0);
    let cy1 = max_y.clamp(0.0, 1.0);
    let w = (cx1 - cx0).max(0.0);
    let h = (cy1 - cy0).max(0.0);
    let in_view = w > 1e-6 && h > 1e-6;
    let clipped = in_view
        && (clipped_near
            || min_x < -1e-4
            || min_y < -1e-4
            || max_x > 1.0 + 1e-4
            || max_y > 1.0 + 1e-4);

    AabbProjection {
        screen_box: if in_view {
            Some([cx0, cy0, cx1, cy1])
        } else {
            None
        },
        coverage_pct: w * h * 100.0,
        in_view,
        clipped,
        behind_camera: false,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn json_roundtrip_and_fluent_builder_compile_valid_scene_and_world() {
        let json = r##"{
            "light": "sunset",
            "camera": { "mode": "auto_frame", "yaw_deg": 24.0, "pitch_deg": 18.0, "fill": 0.72 },
            "entities": [
                {
                    "id": "floor",
                    "shape": { "type": "plane", "width": 6.0, "depth": 6.0 },
                    "at": [0.0, 0.0, 0.0],
                    "material": "clay"
                },
                {
                    "id": "hero",
                    "shape": { "type": "box", "size": [1.0, 1.4, 1.0] },
                    "at": [0.0, 0.7, 0.0],
                    "rot_deg": [0.0, 30.0, 0.0],
                    "scale": 1.0,
                    "material": "gold"
                },
                {
                    "id": "orb",
                    "shape": { "type": "sphere", "radius": 0.4 },
                    "at": [1.4, 0.4, 0.4],
                    "scale": [1.0, 1.2, 1.0],
                    "material": { "preset": "metal", "color": "#ff6633", "roughness": 0.25 }
                }
            ]
        }"##;

        let mut stage = Stage::from_json(json).expect("valid stage JSON");
        assert_eq!(stage.spec().light.as_u32(), 1);
        assert_eq!(stage.spec().entities.len(), 3);

        stage
            .spawn(
                EntitySpec::new("ring", ShapeSpec::torus(0.5, 0.12))
                    .at([-1.2, 0.5, 0.2])
                    .material(MaterialPreset::Chrome),
            )
            .expect("spawn ring");

        let serialized = stage.to_json().expect("serialize");
        let reparsed = Stage::from_json(&serialized).expect("reparse");
        assert_eq!(stage, reparsed);

        let scene = stage.to_scene().expect("to_scene");
        scene.validate().expect("scene validates");
        assert_eq!(scene.instances.len(), 4);

        let world = stage.to_world().expect("to_world");
        assert_eq!(world.scene().instances.len(), 4);

        let report = stage.inspect([1280, 720]).expect("inspect");
        assert_eq!(report.entity_count, 4);
        assert!(
            !report.has_errors(),
            "unexpected errors: {:?}",
            report.diagnostics
        );
    }

    #[test]
    fn yxz_euler_rotation_matches_explicit_matrix_product() {
        let rot = [25.0_f32, 40.0, -15.0];
        let entity = EntitySpec::new("box", ShapeSpec::cube(1.0)).rot_deg(rot);
        let built = build_transform(&entity, "entities[0]").expect("transform");
        let expected = Mat4::from_rotation_y(rot[1].to_radians())
            * Mat4::from_rotation_x(rot[0].to_radians())
            * Mat4::from_rotation_z(rot[2].to_radians());
        assert!(built.abs_diff_eq(expected, 1e-5));
    }

    #[test]
    fn transactional_ops_rollback_atomically_and_report_structured_errors() {
        let mut stage = Stage::new();
        stage
            .spawn(EntitySpec::new("hero", ShapeSpec::cube(1.0)).at([0.0, 0.5, 0.0]))
            .expect("initial spawn");
        let snapshot = stage.clone();

        // First op is valid, second op has invalid zero scale -> whole batch must rollback.
        let err = stage
            .apply_ops(&[
                StageOp::Move {
                    id: "hero".into(),
                    at: [5.0, 5.0, 5.0],
                },
                StageOp::Scale {
                    id: "hero".into(),
                    scale: ScaleSpec::Uniform(0.0),
                },
            ])
            .expect_err("zero scale must fail");

        assert_eq!(err.code, "INVALID_SCALE");
        assert!(err.path.starts_with("ops[1]"));
        assert!(!err.hint.is_empty());
        assert_eq!(
            stage, snapshot,
            "stage must remain 100% untouched on rollback"
        );

        // Unknown entity error must include actionable hint and preserve stage.
        let unknown_err = stage
            .apply_ops_json(r#"[{"op": "move", "id": "ghost", "at": [1, 2, 3]}]"#)
            .expect_err("unknown id must fail");
        assert_eq!(unknown_err.code, "UNKNOWN_ENTITY");
        assert!(unknown_err.hint.contains("hero"));
        assert_eq!(stage, snapshot);

        // Duplicate id error must fail cleanly.
        let dup_err = stage
            .apply_ops(&[StageOp::Spawn(EntitySpec::new(
                "hero",
                ShapeSpec::sphere(0.5),
            ))])
            .expect_err("duplicate id must fail");
        assert_eq!(dup_err.code, "DUPLICATE_ID");
        assert_eq!(stage, snapshot);
    }

    #[test]
    fn focus_frames_offscreen_entity_cleanly_without_clipping() {
        let mut stage = Stage::new();
        stage
            .spawn(EntitySpec::new("origin_cube", ShapeSpec::cube(1.0)).at([0.0, 0.5, 0.0]))
            .expect("origin");
        stage
            .spawn(EntitySpec::new("distant_cube", ShapeSpec::cube(1.5)).at([30.0, 4.0, -20.0]))
            .expect("distant");
        stage
            .set_camera(CameraSpec::LookAt {
                eye: [0.0, 1.5, 5.0],
                target: [0.0, 0.5, 0.0],
                fov_deg: 38.0,
            })
            .expect("camera");

        let before = stage.inspect([800, 800]).expect("inspect before");
        let distant_before = before
            .entities
            .iter()
            .find(|e| e.id == "distant_cube")
            .expect("distant report");
        assert!(!distant_before.in_view);
        assert!(before.diagnostics.iter().any(|d| {
            d.code == "OFFSCREEN_ENTITY" && d.entity.as_deref() == Some("distant_cube")
        }));

        // Apply Focus op to bring distant_cube cleanly into view.
        stage
            .apply_ops(&[StageOp::Focus {
                id: "distant_cube".into(),
                fill: 0.78,
                yaw_deg: 25.0,
                pitch_deg: 18.0,
            }])
            .expect("focus op");

        let after = stage.inspect([800, 800]).expect("inspect after");
        let distant_after = after
            .entities
            .iter()
            .find(|e| e.id == "distant_cube")
            .expect("distant report after");
        assert!(distant_after.in_view, "focused entity must be in view");
        assert!(!distant_after.clipped, "focused entity must not be clipped");
        assert!(!distant_after.behind_camera);
        assert!(
            (50.0..=80.0).contains(&distant_after.coverage_pct),
            "expected ~50-80% viewport coverage, got {:.2}%",
            distant_after.coverage_pct
        );
    }

    #[test]
    fn oracle_detects_behind_camera_clipped_tiny_oversized_inside_and_empty() {
        // Empty stage emits EMPTY_STAGE error.
        let empty = Stage::new();
        let empty_report = empty.inspect([640, 480]).expect("empty inspect");
        assert!(empty_report.has_errors());
        assert_eq!(empty_report.diagnostics[0].code, "EMPTY_STAGE");

        // Multi-hazard stage with explicit LookAt camera.
        let mut stage = Stage::new();
        stage
            .set_camera(CameraSpec::LookAt {
                eye: [0.0, 1.0, 5.0],
                target: [0.0, 1.0, 0.0],
                fov_deg: 40.0,
            })
            .expect("camera");
        stage
            .spawn(EntitySpec::new("behind", ShapeSpec::cube(1.0)).at([0.0, 1.0, 12.0]))
            .expect("behind");
        stage
            .spawn(EntitySpec::new("offscreen", ShapeSpec::cube(1.0)).at([18.0, 1.0, 0.0]))
            .expect("offscreen");
        stage
            .spawn(
                EntitySpec::new("clipped", ShapeSpec::box_xyz(6.0, 1.0, 1.0)).at([3.0, 1.0, 0.0]),
            )
            .expect("clipped");
        stage
            .spawn(EntitySpec::new("tiny", ShapeSpec::cube(0.05)).at([0.0, 1.0, -10.0]))
            .expect("tiny");
        stage
            .spawn(EntitySpec::new("wall", ShapeSpec::box_xyz(8.0, 8.0, 0.2)).at([0.0, 1.0, 4.2]))
            .expect("wall");
        stage
            .spawn(EntitySpec::new("shell", ShapeSpec::cube(3.0)).at([0.0, 1.0, 5.0]))
            .expect("shell");

        let diags = stage.diagnose([800, 600]).expect("diagnose");
        let has = |code: &str, id: &str| {
            diags
                .iter()
                .any(|d| d.code == code && d.entity.as_deref() == Some(id))
        };

        assert!(has("BEHIND_CAMERA", "behind"), "diags: {diags:?}");
        assert!(has("OFFSCREEN_ENTITY", "offscreen"), "diags: {diags:?}");
        assert!(has("CLIPPED_SUBJECT", "clipped"), "diags: {diags:?}");
        assert!(has("TINY_SUBJECT", "tiny"), "diags: {diags:?}");
        assert!(has("OVERSIZED_SUBJECT", "wall"), "diags: {diags:?}");
        assert!(has("CAMERA_INSIDE_BOUNDS", "shell"), "diags: {diags:?}");
    }

    #[test]
    fn shared_shapes_and_materials_deduplicate_in_compiled_scene() {
        let mut stage = Stage::new();
        for idx in 0..5 {
            #[allow(clippy::cast_precision_loss)]
            let x = idx as f32 * 1.5;
            stage
                .spawn(
                    EntitySpec::new(format!("pillar_{idx}"), ShapeSpec::cube(1.0))
                        .at([x, 0.5, 0.0])
                        .material(MaterialPreset::Gold),
                )
                .expect("spawn pillar");
        }
        let scene = stage.to_scene().expect("compile scene");
        assert_eq!(scene.geometries.len(), 1);
        assert_eq!(scene.materials.len(), 1);
        assert_eq!(scene.instances.len(), 5);

        let report = stage.inspect([1280, 720]).expect("inspect");
        assert_eq!(report.materials, 1);
        assert_eq!(report.triangles, 12 * 5);
    }

    #[test]
    fn all_ops_orbit_camera_and_error_paths_work() {
        let mut stage = Stage::new();
        stage
            .apply_ops_json(
                r#"[
                    { "op": "spawn", "id": "a", "shape": { "type": "capsule", "radius": 0.3, "height": 1.4 }, "at": [0, 0.7, 0], "material": "clay" },
                    { "op": "spawn", "id": "b", "shape": { "type": "cylinder", "radius_top": 0.2, "radius_bottom": 0.4, "height": 1.0 }, "at": [2, 0.5, 0], "material": "matte" },
                    { "op": "look_at", "id": "a", "target": [2, 0.7, 0] },
                    { "op": "rotate_deg", "id": "b", "rot_deg": [0, 45, 0] },
                    { "op": "set_material", "id": "b", "material": { "color": [0.1, 0.4, 0.9], "metallic": 0.5, "roughness": 0.3 } },
                    { "op": "set_light", "light": "moon" },
                    { "op": "set_camera", "camera": { "mode": "orbit", "yaw_deg": 20.0, "pitch_deg": 15.0, "distance": 1.1 } },
                    { "op": "remove", "id": "b" }
                ]"#,
            )
            .expect("full ops batch");

        assert_eq!(stage.spec().light, LightPreset::Moon);
        assert_eq!(stage.spec().light.as_u32(), 2);
        assert!(stage.entity("a").is_some());
        assert!(stage.entity("b").is_none());

        let (vp, eye) = stage.view_projection(16.0 / 9.0).expect("orbit vp");
        assert!(vp.is_finite() && eye.is_finite());

        // Unknown JSON field rejected with INVALID_JSON.
        let bad_json = Stage::from_json(r#"{"unknown_key": 1}"#).expect_err("unknown field");
        assert_eq!(bad_json.code, "INVALID_JSON");

        // Degenerate look_at on entity rejected with SINGULAR_TRANSFORM.
        let bad_look = stage
            .apply_ops(&[StageOp::LookAt {
                id: "a".into(),
                target: [0.0, 0.7, 0.0],
            }])
            .expect_err("coincident look_at");
        assert_eq!(bad_look.code, "SINGULAR_TRANSFORM");

        // Degenerate camera / zero viewport rejected with CAMERA_DEGENERATE.
        let bad_cam = stage
            .set_camera(CameraSpec::LookAt {
                eye: [1.0, 1.0, 1.0],
                target: [1.0, 1.0, 1.0],
                fov_deg: 40.0,
            })
            .expect_err("coincident eye/target");
        assert_eq!(bad_cam.code, "CAMERA_DEGENERATE");
        assert_eq!(
            stage.inspect([0, 720]).expect_err("zero width").code,
            "CAMERA_DEGENERATE"
        );
    }
}
