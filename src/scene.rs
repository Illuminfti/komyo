use anyhow::{Result, ensure};
use bytemuck::{Pod, Zeroable};
use glam::{Mat4, Vec3};
use serde::{Deserialize, Serialize};

/// Maximum number of dynamic scene lights supported in [`EnvironmentConfig::lights`].
pub const MAX_SCENE_LIGHTS: usize = 16;

/// Built-in analytic IBL preset indices for [`EnvironmentConfig::ibl_preset`].
pub const IBL_STUDIO: u8 = 0;
pub const IBL_SKY: u8 = 1;
pub const IBL_SUNSET: u8 = 2;
pub const IBL_NIGHT: u8 = 3;

/// Linear colors, right-handed coordinates, +Y up, counterclockwise front faces.
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
#[repr(C)]
pub struct Vertex {
    pub position: [f32; 3],
    pub normal: [f32; 3],
    pub uv: [f32; 2],
    pub color: [f32; 4],
}

#[derive(Clone, Debug, Default)]
pub struct Geometry {
    pub vertices: Vec<Vertex>,
    pub indices: Vec<u32>,
}

#[derive(Clone, Debug, Default)]
pub struct Texture {
    pub width: u32,
    pub height: u32,
    pub rgba: Vec<u8>,
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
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

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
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

    /// Returns `true` when any physical PBR extension or occlusion map is active.
    #[must_use]
    pub fn has_physical(&self) -> bool {
        self.clearcoat > 0.0
            || self.sheen_color[0] > 0.0
            || self.sheen_color[1] > 0.0
            || self.sheen_color[2] > 0.0
            || self.transmission > 0.0
            || self.iridescence > 0.0
            || self.occlusion.is_some()
    }

    /// Validate all material parameters and texture indices.
    ///
    /// # Errors
    /// Rejects non-finite values, out-of-range physical parameters, and invalid texture indices.
    pub fn validate(&self, textures: usize) -> Result<()> {
        ensure!(
            self.base_color
                .iter()
                .chain(&self.emissive)
                .all(|n| n.is_finite())
                && [
                    self.roughness,
                    self.metallic,
                    self.normal_scale,
                    self.alpha_cutoff,
                ]
                .into_iter()
                .all(f32::is_finite),
            "non-finite material"
        );
        ensure!(
            self.clearcoat.is_finite() && (0.0..=1.0).contains(&self.clearcoat),
            "clearcoat must be in 0.0..=1.0"
        );
        ensure!(
            self.clearcoat_roughness.is_finite()
                && (0.04..=1.0).contains(&self.clearcoat_roughness),
            "clearcoat_roughness must be in 0.04..=1.0"
        );
        ensure!(
            self.sheen_color.iter().all(|c| c.is_finite() && *c >= 0.0),
            "sheen_color must be finite and non-negative"
        );
        ensure!(
            self.sheen_roughness.is_finite() && (0.04..=1.0).contains(&self.sheen_roughness),
            "sheen_roughness must be in 0.04..=1.0"
        );
        ensure!(
            self.transmission.is_finite() && (0.0..=1.0).contains(&self.transmission),
            "transmission must be in 0.0..=1.0"
        );
        ensure!(
            self.ior.is_finite() && (1.0..=2.5).contains(&self.ior),
            "ior must be in 1.0..=2.5"
        );
        ensure!(
            self.iridescence.is_finite() && (0.0..=1.0).contains(&self.iridescence),
            "iridescence must be in 0.0..=1.0"
        );
        ensure!(
            self.occlusion_strength.is_finite() && (0.0..=1.0).contains(&self.occlusion_strength),
            "occlusion_strength must be in 0.0..=1.0"
        );
        for t in self
            .maps()
            .into_iter()
            .chain(std::iter::once(self.occlusion))
            .flatten()
        {
            ensure!(
                t.texture < textures
                    && t.rotation.is_finite()
                    && t.offset.into_iter().chain(t.scale).all(f32::is_finite),
                "invalid texture reference"
            );
        }
        Ok(())
    }
}

/// Kind of analytical scene light in [`SceneLight`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[repr(u8)]
pub enum LightKind {
    #[default]
    #[serde(alias = "Directional", alias = "dir")]
    Directional = 0,
    #[serde(alias = "Point")]
    Point = 1,
    #[serde(alias = "Spot")]
    Spot = 2,
}

/// Dynamic directional, point, or spot light stored in [`EnvironmentConfig::lights`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct SceneLight {
    pub kind: LightKind,
    pub position: [f32; 3],
    pub direction: [f32; 3],
    pub color: [f32; 3],
    pub intensity: f32,
    pub range: f32,
    pub inner_cone: f32,
    pub outer_cone: f32,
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

    /// Validate all light fields and geometric constraints.
    ///
    /// # Errors
    /// Rejects non-finite values, negative colors/intensities/ranges, zero directions,
    /// and invalid spot cone angles.
    pub fn validate(&self) -> Result<()> {
        ensure!(
            self.position
                .iter()
                .chain(&self.direction)
                .chain(&self.color)
                .all(|v| v.is_finite())
                && [self.intensity, self.range, self.inner_cone, self.outer_cone]
                    .into_iter()
                    .all(f32::is_finite),
            "non-finite light parameter"
        );
        ensure!(
            self.color.iter().all(|c| *c >= 0.0) && self.intensity >= 0.0,
            "negative light color or intensity"
        );
        ensure!(self.range >= 0.0, "negative light range");
        if matches!(self.kind, LightKind::Directional | LightKind::Spot) {
            ensure!(
                Vec3::from_array(self.direction).length_squared() > 1e-12,
                "light direction must be non-zero"
            );
        }
        if matches!(self.kind, LightKind::Point | LightKind::Spot) {
            ensure!(self.range > 0.0, "point/spot light range must be positive");
        }
        ensure!(
            self.inner_cone >= 0.0
                && self.outer_cone >= self.inner_cone
                && self.outer_cone <= std::f32::consts::FRAC_PI_2,
            "invalid light cone angles"
        );
        if self.kind == LightKind::Spot {
            ensure!(
                self.outer_cone > 0.0,
                "spot light outer_cone must be positive"
            );
        }
        Ok(())
    }
}

/// Atmospheric distance and height fog mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[repr(u8)]
pub enum FogMode {
    #[default]
    #[serde(alias = "None")]
    None = 0,
    #[serde(alias = "Linear")]
    Linear = 1,
    #[serde(alias = "Exp2")]
    Exp2 = 2,
}

/// Background sky rendering mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[repr(u8)]
pub enum SkyMode {
    #[default]
    #[serde(alias = "Backdrop", alias = "studio")]
    Backdrop = 0,
    #[serde(alias = "Atmospheric")]
    Atmospheric = 1,
    #[serde(alias = "Sunset")]
    Sunset = 2,
    #[serde(alias = "NightStars", alias = "night")]
    NightStars = 3,
    #[serde(alias = "Solid")]
    Solid = 4,
}

/// Final display tonemapping curve.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[repr(u8)]
pub enum TonemapMode {
    #[default]
    #[serde(alias = "Aces", alias = "ACES")]
    Aces = 0,
    #[serde(rename = "agx", alias = "AgX", alias = "ag_x", alias = "AGX")]
    AgX = 1,
    #[serde(alias = "Neutral", alias = "pbr_neutral")]
    Neutral = 2,
    #[serde(alias = "Reinhard")]
    Reinhard = 3,
}

/// Scene lighting, analytic IBL, fog, sky, bloom, shadow, and post-processing settings.
///
/// The default value leaves all Wave 6 and Wave 8 extensions disabled so legacy scenes render
/// bit-identically with zero extra shader work.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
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
        }
    }
}

impl EnvironmentConfig {
    /// Returns `true` when all lighting, IBL, fog, sky, bloom, shadow, and post-FX
    /// extensions are off and the legacy renderer path should be used untouched.
    #[must_use]
    pub fn is_legacy_default(&self) -> bool {
        self.lights.is_empty()
            && self.ambient_intensity <= 0.0
            && self.ibl_intensity <= 0.0
            && self.fog_mode == FogMode::None
            && self.shadow_softness <= 0.0
            && !self.needs_finish_pro()
    }

    /// Returns `true` when the extended finish pass (procedural sky, bloom, alternate
    /// tonemapper, custom exposure, vignette, chromatic aberration, `SSAO`, depth of field,
    /// color grading, or `FXAA`) is required.
    #[must_use]
    pub fn needs_finish_pro(&self) -> bool {
        self.sky_mode != SkyMode::Backdrop
            || self.bloom_intensity > 0.0
            || self.tonemap != TonemapMode::Aces
            || (self.exposure - 1.0).abs() > f32::EPSILON
            || self.vignette > 0.0
            || self.chromatic_aberration > 0.0
            || self.ssao_intensity > 0.0
            || self.dof_aperture > 0.0
            || self.fxaa
            || (self.saturation - 1.0).abs() > 1e-4
            || (self.contrast - 1.0).abs() > 1e-4
            || self.temperature.abs() > 1e-4
    }

    /// Returns `true` when the finish pass requires a resolved depth buffer
    /// (screen-space ambient occlusion or depth of field).
    #[must_use]
    pub fn needs_depth_resolve(&self) -> bool {
        self.ssao_intensity > 0.0 || self.dof_aperture > 0.0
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
    pub fn validate(&self) -> Result<()> {
        ensure!(
            self.lights.len() <= MAX_SCENE_LIGHTS,
            "too many scene lights (max {MAX_SCENE_LIGHTS})"
        );
        for light in &self.lights {
            light.validate()?;
        }
        ensure!(
            self.ambient_sky
                .iter()
                .chain(&self.ambient_ground)
                .chain(&self.fog_color)
                .chain(&self.sky_color)
                .all(|c| c.is_finite() && *c >= 0.0),
            "environment colors must be finite and non-negative"
        );
        ensure!(
            self.sun_direction.iter().all(|v| v.is_finite())
                && Vec3::from_array(self.sun_direction).length_squared() > 1e-12,
            "sun_direction must be finite and non-zero"
        );
        ensure!(
            [
                self.ambient_intensity,
                self.ibl_intensity,
                self.fog_near,
                self.fog_far,
                self.fog_density,
                self.fog_height_falloff,
                self.bloom_intensity,
                self.bloom_threshold,
                self.bloom_radius,
                self.exposure,
                self.vignette,
                self.chromatic_aberration,
            ]
            .into_iter()
            .all(|v| v.is_finite() && v >= 0.0),
            "environment scalar parameters must be finite and non-negative"
        );
        ensure!(self.ibl_preset <= IBL_NIGHT, "ibl_preset must be in 0..=3");
        if self.fog_mode == FogMode::Linear {
            ensure!(
                self.fog_far > self.fog_near,
                "linear fog requires fog_far > fog_near"
            );
        }
        for (name, val, min, max) in [
            ("ssao_intensity", self.ssao_intensity, 0.0, 2.0),
            ("ssao_radius", self.ssao_radius, 0.05, 5.0),
            ("dof_focus", self.dof_focus, 0.1, 500.0),
            ("dof_aperture", self.dof_aperture, 0.0, 1.0),
            ("dof_max_blur", self.dof_max_blur, 0.0, 12.0),
            ("shadow_softness", self.shadow_softness, 0.0, 4.0),
            ("saturation", self.saturation, 0.0, 2.5),
            ("contrast", self.contrast, 0.5, 2.0),
            ("temperature", self.temperature, -1.0, 1.0),
        ] {
            ensure!(
                val.is_finite() && (min..=max).contains(&val),
                "{name} must be in {min}..={max}"
            );
        }
        Ok(())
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
        ensure!(
            self.base_positions.len() == vcount,
            "morph base_positions length mismatch"
        );
        ensure!(
            self.base_normals.is_empty() || self.base_normals.len() == vcount,
            "morph base_normals length mismatch"
        );
        ensure!(
            self.base_positions
                .iter()
                .chain(&self.base_normals)
                .flatten()
                .all(|v| v.is_finite()),
            "non-finite morph base data"
        );
        ensure!(
            self.weights.iter().all(|w| w.is_finite()),
            "non-finite morph weights"
        );
        for target in &self.targets {
            ensure!(
                target.positions.is_empty() || target.positions.len() == vcount,
                "morph target positions length mismatch"
            );
            ensure!(
                target.normals.is_empty() || target.normals.len() == vcount,
                "morph target normals length mismatch"
            );
            ensure!(
                target
                    .positions
                    .iter()
                    .chain(&target.normals)
                    .flatten()
                    .all(|v| v.is_finite()),
                "non-finite morph target delta"
            );
        }
        Ok(())
    }

    /// Evaluate morph target weights directly into `geom.vertices`.
    ///
    /// # Errors
    /// Rejects non-finite weights or mismatched vertex counts.
    pub fn apply_weights(&mut self, geom: &mut Geometry, weights: &[f32]) -> Result<()> {
        ensure!(
            weights.iter().all(|w| w.is_finite()),
            "non-finite morph weights"
        );
        let vcount = geom.vertices.len();
        ensure!(
            self.base_positions.len() == vcount,
            "morph base_positions length mismatch"
        );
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

#[derive(Clone, Debug, Default)]
pub struct Scene {
    /// Added to the automatic orbit camera only. Legacy VRM faces negative Z.
    pub front_yaw: f32,
    pub geometries: Vec<Geometry>,
    pub textures: Vec<Texture>,
    pub materials: Vec<Material>,
    pub instances: Vec<Instance>,
    pub warnings: Vec<String>,
    pub environment: EnvironmentConfig,
    pub morph_targets: Vec<MorphTargetMesh>,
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
    pub fn validate(&self) -> Result<()> {
        ensure!(self.front_yaw.is_finite(), "invalid scene orientation");
        ensure!(!self.instances.is_empty(), "scene has no mesh instances");
        ensure!(self.instances.len() <= 1_000_000, "too many instances");
        for g in &self.geometries {
            ensure!(
                !g.vertices.is_empty() && g.vertices.len() <= 2_000_000,
                "invalid vertex count"
            );
            ensure!(
                !g.indices.is_empty()
                    && g.indices.len() <= 9_000_000
                    && g.indices.len().is_multiple_of(3),
                "invalid triangle count"
            );
            ensure!(
                g.indices.iter().all(|i| (*i as usize) < g.vertices.len()),
                "index outside geometry"
            );
            ensure!(
                bytemuck::cast_slice::<_, f32>(&g.vertices)
                    .iter()
                    .all(|v| v.is_finite()),
                "non-finite vertex"
            );
        }
        for t in &self.textures {
            ensure!(
                (1..=4096).contains(&t.width)
                    && (1..=4096).contains(&t.height)
                    && t.rgba.len() == (4 * t.width * t.height) as usize,
                "invalid RGBA texture"
            );
        }
        for m in &self.materials {
            m.validate(self.textures.len())?;
        }
        for i in &self.instances {
            ensure!(
                i.geometry < self.geometries.len() && i.material < self.materials.len(),
                "invalid instance reference"
            );
            ensure!(affine(i.transform), "singular or invalid transform");
        }
        self.environment.validate()?;
        for morph in &self.morph_targets {
            morph.validate(&self.geometries)?;
        }
        Ok(())
    }

    /// Apply morph target weights to one [`Scene::morph_targets`] entry.
    ///
    /// # Errors
    /// Rejects unknown morph entries, non-finite weights, or invalid geometry indices.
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
}
