//! Pure-Rust hardware-independent Monte Carlo global illumination path tracer
//! with 3-pass edge-preserving A-Trous bilateral denoiser.
//!
//! Operates directly on [`crate::Scene`], [`crate::bvh::SceneBvh`],
//! [`crate::EnvironmentConfig`], [`crate::SkyMode`], [`crate::TonemapMode`],
//! and [`crate::Material`] with zero GPU or browser dependencies, producing
//! identical deterministic RGBA8 output in native CLI and `WebAssembly` builds.

use std::f32::consts::{FRAC_1_PI, FRAC_PI_2, FRAC_PI_4, PI, TAU};

use anyhow::{Result, ensure};
use glam::{Mat3, Vec3, Vec4};
use serde::{Deserialize, Serialize};

use crate::bvh::{RayHit, SceneBvh, TraversalScratch};
use crate::{
    EnvironmentConfig, Geometry, IBL_NIGHT, IBL_SKY, IBL_SUNSET, LightKind, MAX_CLIP_PLANES,
    MAX_SCENE_LIGHTS, MorphTargetData, SamplerFilter, SamplerWrap, Scene, SceneLight, SkyMode,
    Texture, TextureRef, TonemapMode, Vertex, affine,
};

/// Minimum rendered width/height in pixels.
pub const MIN_DIM: u32 = 16;
/// Maximum rendered width/height in pixels.
pub const MAX_DIM: u32 = 2048;
/// Minimum Monte Carlo samples per pixel.
pub const MIN_SPP: u32 = 1;
/// Maximum Monte Carlo samples per pixel.
pub const MAX_SPP: u32 = 512;
/// Minimum path bounce depth.
pub const MIN_BOUNCES: u32 = 1;
/// Maximum path bounce depth.
pub const MAX_BOUNCES: u32 = 8;

const DEFAULT_SEED: u64 = 0x00C0_FFEE_1234;
const FIREFLY_MAX_LUMA: f32 = 24.0;
const BOUNCE_WEIGHT_CAP: f32 = 8.0;
const MAX_PASSTHROUGH_STEPS: u32 = 16;
const MAX_SHADOW_STEPS: u32 = 16;
const NEE_EXACT_LIGHT_LIMIT: usize = 8;
const NEE_STOCHASTIC_SAMPLES: usize = 4;

/// Configuration for pure-Rust Monte Carlo global illumination rendering.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct PathTraceConfig {
    /// Output width in pixels (clamped to `16..=2048`).
    pub width: u32,
    /// Output height in pixels (clamped to `16..=2048`).
    pub height: u32,
    /// Monte Carlo samples per pixel (clamped to `1..=512`, default `16`).
    pub samples_per_pixel: u32,
    /// Maximum path bounce count including the primary camera hit (clamped to `1..=8`, default `4`).
    pub max_bounces: u32,
    /// Enable 3-pass G-buffer-guided A-Trous bilateral denoiser (default `true`).
    pub denoise: bool,
    /// Deterministic PRNG seed (default `0xC0FFEE_1234`).
    pub seed: u64,
    /// World-space camera eye position.
    pub eye: [f32; 3],
    /// World-space camera look-at target.
    pub target: [f32; 3],
    /// Vertical field of view in degrees (default `42.0`).
    pub fov_deg: f32,
    /// Thin-lens aperture diameter in world units for bokeh depth of field (`0.0` = pinhole).
    pub aperture: f32,
    /// World-space focal plane distance when `aperture > 0.0` (default `5.0`).
    pub focus_dist: f32,
}

impl Default for PathTraceConfig {
    fn default() -> Self {
        Self {
            width: 256,
            height: 192,
            samples_per_pixel: 16,
            max_bounces: 4,
            denoise: true,
            seed: DEFAULT_SEED,
            eye: [0.0, 1.5, 5.0],
            target: [0.0, 0.0, 0.0],
            fov_deg: 42.0,
            aperture: 0.0,
            focus_dist: 5.0,
        }
    }
}

impl PathTraceConfig {
    /// Build a hero 3/4 camera configuration automatically framed around all
    /// valid mesh instances in `scene`.
    #[must_use]
    pub fn framed_for_scene(
        scene: &Scene,
        width: u32,
        height: u32,
        samples_per_pixel: u32,
    ) -> Self {
        let mut cfg = Self {
            width: width.clamp(MIN_DIM, MAX_DIM),
            height: height.clamp(MIN_DIM, MAX_DIM),
            samples_per_pixel: samples_per_pixel.clamp(MIN_SPP, MAX_SPP),
            ..Self::default()
        };

        let mut world_min = Vec3::splat(f32::INFINITY);
        let mut world_max = Vec3::splat(f32::NEG_INFINITY);
        for inst in &scene.instances {
            let Some(geom) = scene.geometries.get(inst.geometry) else {
                continue;
            };
            if geom.vertices.is_empty() || !affine(inst.transform) {
                continue;
            }
            let (local_center, local_half) = if let Some(morph) = scene
                .morph_targets_for(inst.geometry)
                .filter(|m| m.has_active_weights())
            {
                morphed_bounds(geom, morph)
            } else {
                let bounds = geom.bounds();
                (bounds.center, bounds.half)
            };
            let center = inst.transform.transform_point3(local_center);
            let half = Mat3::from_mat4(inst.transform).abs() * local_half;
            let lo = center - half;
            let hi = center + half;
            if lo.is_finite() && hi.is_finite() {
                world_min = world_min.min(lo);
                world_max = world_max.max(hi);
            }
        }

        if world_min.is_finite() && world_max.is_finite() {
            let center = (world_min + world_max) * 0.5;
            let radius = ((world_max - world_min) * 0.5).length().max(0.5);
            let half_fov = (cfg.fov_deg * 0.5).to_radians();
            let dist = (radius / half_fov.tan().max(0.1)) * 1.25;
            let view_dir = Vec3::new(0.42, 0.30, 1.0).normalize();
            let eye = center + view_dir * dist;
            cfg.eye = eye.to_array();
            cfg.target = center.to_array();
            cfg.focus_dist = dist.max(0.1);
        }
        cfg
    }
}

/// Output buffer and rendering statistics returned by [`render_pathtraced`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PathTraceResult {
    pub width: u32,
    pub height: u32,
    pub samples: u32,
    pub rays_traced: u64,
    pub rgba: Vec<u8>,
}

/// Fast deterministic `SplitMix64` PRNG producing `[0, 1)` floats with zero global state.
#[derive(Clone, Copy)]
struct Rng(u64);

impl Rng {
    #[inline]
    fn from_pixel(seed: u64, pixel_idx: usize, sample_idx: u32) -> Self {
        let mut state = seed
            ^ (pixel_idx as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15)
            ^ u64::from(sample_idx).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        state = (state ^ (state >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        state = (state ^ (state >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        Self(state ^ (state >> 31))
    }

    #[inline]
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut mixed = self.0;
        mixed = (mixed ^ (mixed >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        mixed = (mixed ^ (mixed >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        mixed ^ (mixed >> 31)
    }

    #[inline]
    #[allow(clippy::cast_precision_loss)]
    fn next_f32(&mut self) -> f32 {
        ((self.next_u64() >> 40) as f32) * (1.0 / 16_777_216.0)
    }
}

/// Precomputed camera frame for thin-lens primary ray generation.
#[derive(Clone, Copy)]
struct Camera {
    eye: Vec3,
    forward: Vec3,
    right: Vec3,
    up: Vec3,
    half_w: f32,
    half_h: f32,
    lens_radius: f32,
    focus_dist: f32,
    aspect: f32,
}

impl Camera {
    fn from_config(cfg: &PathTraceConfig, width: u32, height: u32) -> Result<Self> {
        let eye = Vec3::from_array(cfg.eye);
        let target = Vec3::from_array(cfg.target);
        ensure!(
            eye.is_finite() && target.is_finite(),
            "pathtrace camera eye and target must be finite"
        );
        let delta = target - eye;
        ensure!(
            delta.length_squared() > 1e-10,
            "pathtrace camera eye and target must be distinct"
        );
        ensure!(
            cfg.fov_deg.is_finite() && cfg.fov_deg > 1.0 && cfg.fov_deg < 179.0,
            "pathtrace fov_deg must be in (1.0, 179.0)"
        );
        ensure!(
            cfg.aperture.is_finite() && cfg.aperture >= 0.0,
            "pathtrace aperture must be finite and non-negative"
        );
        ensure!(
            cfg.focus_dist.is_finite() && cfg.focus_dist > 0.0,
            "pathtrace focus_dist must be finite and positive"
        );

        let forward = delta.normalize();
        let world_up = if forward.y.abs() > 0.999 {
            Vec3::NEG_Z
        } else {
            Vec3::Y
        };
        let right = forward.cross(world_up).normalize();
        let up = right.cross(forward).normalize();
        let aspect = u32_to_f32(width) / u32_to_f32(height);
        let half_h = (cfg.fov_deg.to_radians() * 0.5).tan();
        let half_w = half_h * aspect;

        Ok(Self {
            eye,
            forward,
            right,
            up,
            half_w,
            half_h,
            lens_radius: cfg.aperture * 0.5,
            focus_dist: cfg.focus_dist,
            aspect,
        })
    }

    #[inline]
    fn generate_ray(&self, uv: [f32; 2], rng: &mut Rng) -> (Vec3, Vec3) {
        let ndc_x = uv[0] * 2.0 - 1.0;
        let ndc_y = 1.0 - uv[1] * 2.0;
        let pinhole_dir =
            (self.forward + self.right * (ndc_x * self.half_w) + self.up * (ndc_y * self.half_h))
                .normalize();

        if self.lens_radius > 1e-6 {
            let (dx, dy) = sample_concentric_disk(rng.next_f32(), rng.next_f32());
            let focus_t = self.focus_dist / pinhole_dir.dot(self.forward).max(1e-4);
            let focus_point = self.eye + pinhole_dir * focus_t;
            let origin =
                self.eye + self.right * (dx * self.lens_radius) + self.up * (dy * self.lens_radius);
            let dir = (focus_point - origin).normalize();
            (origin, dir)
        } else {
            (self.eye, pinhole_dir)
        }
    }
}

/// Precomputed rectangular area-light frame and emitted radiance for NEE and ray intersection.
#[derive(Clone, Copy)]
struct AreaLightCache {
    light_idx: usize,
    center: Vec3,
    normal: Vec3,
    right: Vec3,
    up: Vec3,
    width: f32,
    height: f32,
    area: f32,
    radiance: Vec3,
}

/// Intersection hit against a visible one-sided rectangular area light.
#[derive(Clone, Copy)]
struct AreaLightHit {
    light_idx: usize,
    distance: f32,
    normal: Vec3,
    area: f32,
    cos_light: f32,
    radiance: Vec3,
}

/// Precomputed per-light importance metadata for `O(1)` stochastic NEE up to `MAX_SCENE_LIGHTS`.
#[derive(Clone, Copy)]
struct LightWeightInfo {
    kind: LightKind,
    position: Vec3,
    direction: Vec3,
    range: f32,
    cos_outer: f32,
    area: f32,
    base_power: f32,
    area_cache_idx: u8,
}

/// Previous non-delta BSDF scatter state carried to the next bounce for MIS against area lights.
#[derive(Clone, Copy)]
struct PrevScatter {
    point: Vec3,
    bsdf_pdf: f32,
}

/// Mutable per-path PRNG, BVH scratch, and ray counter bundle.
struct TraceState<'a> {
    rng: &'a mut Rng,
    scratch: &'a mut TraversalScratch,
    rays_traced: &'a mut u64,
}

/// NEE MIS and stochastic selection scaling options for [`eval_single_light`].
#[derive(Clone, Copy)]
struct DirectSampleOpts {
    eff_sel: f32,
    allow_area_mis: bool,
}

/// Shared read-only scene context passed through path tracing and shading.
#[allow(clippy::struct_excessive_bools)]
struct RenderCtx<'a> {
    scene: &'a Scene,
    geom_scene: &'a Scene,
    bvh: &'a SceneBvh,
    srgb_lut: [f32; 256],
    has_transparent: bool,
    has_clip_planes: bool,
    has_hdr_env: bool,
    sun_dir: Vec3,
    has_dir_light: bool,
    light_weights: Vec<LightWeightInfo>,
    area_lights: Vec<AreaLightCache>,
}

fn build_area_light_cache(light_idx: usize, light: &SceneLight) -> Option<AreaLightCache> {
    if light.kind != LightKind::Area || !light.intensity.is_finite() || light.intensity <= 0.0 {
        return None;
    }
    let width = light.area_width;
    let height = light.area_height;
    if !width.is_finite() || !height.is_finite() || width <= 1e-6 || height <= 1e-6 {
        return None;
    }
    let color = Vec3::from_array(light.color);
    if !color.is_finite() || color.max_element() <= 0.0 {
        return None;
    }
    let center = Vec3::from_array(light.position);
    if !center.is_finite() {
        return None;
    }
    let normal = Vec3::from_array(light.normalized_direction());
    let raw_right = Vec3::from_array(light.normalized_area_right());
    let raw_up = Vec3::from_array(light.normalized_area_up());
    let right_proj = raw_right - normal * raw_right.dot(normal);
    let (right, up) = if right_proj.is_finite() && right_proj.length_squared() > 1e-10 {
        let r = right_proj.normalize();
        let up_proj = raw_up - normal * raw_up.dot(normal) - r * raw_up.dot(r);
        let u = if up_proj.is_finite() && up_proj.length_squared() > 1e-10 {
            up_proj.normalize()
        } else {
            normal.cross(r).normalize()
        };
        (r, u)
    } else {
        build_onb(normal)
    };
    let area = width * height;
    Some(AreaLightCache {
        light_idx,
        center,
        normal,
        right,
        up,
        width,
        height,
        area,
        radiance: color.max(Vec3::ZERO) * light.intensity,
    })
}

fn build_light_caches(lights: &[SceneLight]) -> (bool, Vec<LightWeightInfo>, Vec<AreaLightCache>) {
    let active_lights = lights.len().min(MAX_SCENE_LIGHTS);
    let mut has_dir_light = false;
    let mut light_weights = Vec::with_capacity(active_lights);
    let mut area_lights = Vec::new();
    for (light_idx, light) in lights.iter().take(active_lights).enumerate() {
        let intensity = if light.intensity.is_finite() {
            light.intensity.max(0.0)
        } else {
            0.0
        };
        let color = Vec3::from_array(light.color);
        let color_lum = if color.is_finite() {
            luma(color.max(Vec3::ZERO))
        } else {
            0.0
        };
        if light.kind == LightKind::Directional && intensity > 0.0 {
            has_dir_light = true;
        }
        let (area_cache_idx, area, base_power) = if light.kind == LightKind::Area {
            if let Some(cache) = build_area_light_cache(light_idx, light) {
                let slot = u8::try_from(area_lights.len()).unwrap_or(u8::MAX);
                let area_val = cache.area;
                area_lights.push(cache);
                (slot, area_val, color_lum * intensity * area_val)
            } else {
                (u8::MAX, 0.0, 0.0)
            }
        } else {
            (u8::MAX, 0.0, color_lum * intensity)
        };
        let pos = Vec3::from_array(light.position);
        light_weights.push(LightWeightInfo {
            kind: light.kind,
            position: if pos.is_finite() { pos } else { Vec3::ZERO },
            direction: Vec3::from_array(light.normalized_direction()),
            range: if light.range.is_finite() {
                light.range.max(0.0)
            } else {
                0.0
            },
            cos_outer: if light.outer_cone.is_finite() {
                light.outer_cone.cos()
            } else {
                0.0
            },
            area,
            base_power,
            area_cache_idx,
        });
    }
    (has_dir_light, light_weights, area_lights)
}

impl<'a> RenderCtx<'a> {
    #[cfg(test)]
    fn new(scene: &'a Scene, bvh: &'a SceneBvh) -> Self {
        Self::with_geometry(scene, scene, bvh)
    }

    fn with_geometry(scene: &'a Scene, geom_scene: &'a Scene, bvh: &'a SceneBvh) -> Self {
        let mut srgb_lut = [0.0_f32; 256];
        for (idx, slot) in srgb_lut.iter_mut().enumerate() {
            let val = u32_to_f32(u32::try_from(idx).unwrap_or(0)) / 255.0;
            *slot = if val <= 0.040_45 {
                val / 12.92
            } else {
                ((val + 0.055) / 1.055).powf(2.4)
            };
        }
        let has_transparent = scene
            .materials
            .iter()
            .any(|m| m.transmission > 0.0 || m.alpha_cutoff > 0.0);
        let has_clip_planes = !scene.environment.clip_planes.is_empty();
        let has_hdr_env = scene
            .environment
            .hdr_env_texture
            .and_then(|idx| scene.textures.get(idx))
            .is_some_and(|tex| {
                let tex_w = tex.width as usize;
                let tex_h = tex.height as usize;
                tex_w > 0
                    && tex_h > 0
                    && tex.rgba.len() >= tex_w.saturating_mul(tex_h).saturating_mul(4)
            });
        let sun_dir = Vec3::from_array(scene.environment.normalized_sun_direction());
        let (has_dir_light, light_weights, area_lights) =
            build_light_caches(&scene.environment.lights);
        Self {
            scene,
            geom_scene,
            bvh,
            srgb_lut,
            has_transparent,
            has_clip_planes,
            has_hdr_env,
            sun_dir,
            has_dir_light,
            light_weights,
            area_lights,
        }
    }
}

/// Compute local `(center, half_extents)` of a geometry with active morph target deltas applied.
fn morphed_bounds(geom: &Geometry, morph: &MorphTargetData) -> (Vec3, Vec3) {
    let vcount = geom.vertices.len();
    let mut lo = Vec3::splat(f32::INFINITY);
    let mut hi = Vec3::splat(f32::NEG_INFINITY);
    for (vert_idx, vert) in geom.vertices.iter().enumerate() {
        let (pos, _) = morph.eval_vertex(vcount, vert_idx, vert.position, vert.normal);
        let p = Vec3::from_array(pos);
        if p.is_finite() {
            lo = lo.min(p);
            hi = hi.max(p);
        }
    }
    ((hi + lo) * 0.5, (hi - lo) * 0.5)
}

/// Bake active GPU [`MorphTargetData`] position and normal deltas into a CPU [`Geometry`].
fn bake_morphed_geometry(geom: &Geometry, morph: &MorphTargetData) -> Geometry {
    let vcount = geom.vertices.len();
    let mut vertices = Vec::with_capacity(vcount);
    for (vert_idx, vert) in geom.vertices.iter().enumerate() {
        let (pos, norm) = morph.eval_vertex(vcount, vert_idx, vert.position, vert.normal);
        let safe_pos = if Vec3::from_array(pos).is_finite() {
            pos
        } else {
            vert.position
        };
        let safe_norm = if Vec3::from_array(norm).is_finite() {
            norm
        } else {
            vert.normal
        };
        vertices.push(Vertex {
            position: safe_pos,
            normal: safe_norm,
            uv: vert.uv,
            color: vert.color,
        });
    }
    Geometry {
        vertices,
        indices: geom.indices.clone(),
    }
}

/// Build a lightweight geometry-only proxy [`Scene`] and [`SceneBvh`] when any geometry in
/// `scene` has active GPU morph target weights, leaving heavy textures uncloned.
fn build_morphed_proxy(scene: &Scene) -> Option<(Scene, SceneBvh)> {
    let has_active = (0..scene.geometries.len()).any(|geom_idx| {
        scene
            .morph_targets_for(geom_idx)
            .is_some_and(MorphTargetData::has_active_weights)
    });
    if !has_active {
        return None;
    }
    let geometries = scene
        .geometries
        .iter()
        .enumerate()
        .map(|(geom_idx, geom)| {
            if let Some(morph) = scene
                .morph_targets_for(geom_idx)
                .filter(|m| m.has_active_weights())
            {
                bake_morphed_geometry(geom, morph)
            } else {
                geom.clone()
            }
        })
        .collect();
    let proxy = Scene {
        geometries,
        materials: scene.materials.clone(),
        instances: scene.instances.clone(),
        ..Scene::default()
    };
    let bvh = SceneBvh::build(&proxy);
    Some((proxy, bvh))
}

/// Evaluated surface shading state at a ray-triangle intersection.
#[derive(Clone, Copy)]
struct SurfaceHit {
    point: Vec3,
    geom_n: Vec3,
    shading_n: Vec3,
    tangent: Vec3,
    bitangent: Vec3,
    front_face: bool,
    base_color: Vec3,
    emissive: Vec3,
    roughness: f32,
    metallic: f32,
    occlusion: f32,
    anisotropy: f32,
    specular_intensity: f32,
    specular_color: Vec3,
    attenuation_color: Vec3,
    attenuation_distance: f32,
    clearcoat: f32,
    clearcoat_roughness: f32,
    sheen_color: Vec3,
    sheen_roughness: f32,
    transmission: f32,
    ior: f32,
    unlit: bool,
    alpha: f32,
    alpha_cutoff: f32,
}

/// Result of importance sampling one BSDF scatter event.
#[derive(Clone, Copy)]
struct BsdfSample {
    wi: Vec3,
    weight: Vec3,
    transmitted: bool,
    is_delta: bool,
}

/// Shared BSDF lobe selection probabilities used identically by [`sample_bsdf`] and [`eval_bsdf_pdf`].
#[derive(Clone, Copy)]
struct LobeProbs {
    trans_w: f32,
    p_cc: f32,
    p_spec: f32,
    p_diff: f32,
    f0: Vec3,
    f90: f32,
    cc_f_v: f32,
    diffuse_color: Vec3,
}

/// Per-pixel linear HDR radiance and primary G-buffers used by the denoiser.
struct RenderBuffers {
    radiance: Vec<Vec3>,
    albedo: Vec<Vec3>,
    normal: Vec<Vec3>,
    hit_mask: Vec<f32>,
}

impl RenderBuffers {
    fn new(pixel_count: usize) -> Self {
        Self {
            radiance: vec![Vec3::ZERO; pixel_count],
            albedo: vec![Vec3::ZERO; pixel_count],
            normal: vec![Vec3::ZERO; pixel_count],
            hit_mask: vec![0.0; pixel_count],
        }
    }
}

#[inline]
#[allow(clippy::cast_precision_loss)]
fn u32_to_f32(v: u32) -> f32 {
    v as f32
}

#[inline]
#[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
fn f32_to_u8_clamped(v: f32) -> u8 {
    (v.clamp(0.0, 1.0) * 255.0 + 0.5) as u8
}

#[inline]
#[allow(clippy::cast_possible_truncation)]
fn floor_to_i64(val: f32) -> i64 {
    val.floor() as i64
}

#[inline]
fn reduce_uv_axis(coord: f32, wrap: SamplerWrap) -> f32 {
    let safe = if coord.is_finite() { coord } else { 0.0 };
    match wrap {
        SamplerWrap::Repeat => safe.rem_euclid(1.0),
        SamplerWrap::ClampToEdge => safe.clamp(0.0, 1.0),
        SamplerWrap::MirroredRepeat => safe.rem_euclid(2.0),
    }
}

#[inline]
fn wrap_texel_index(idx: i64, dim: usize, wrap: SamplerWrap) -> usize {
    let dim_i = i64::try_from(dim).unwrap_or(1).max(1);
    let mapped = match wrap {
        SamplerWrap::Repeat => idx.rem_euclid(dim_i),
        SamplerWrap::ClampToEdge => idx.clamp(0, dim_i - 1),
        SamplerWrap::MirroredRepeat => {
            let period = dim_i * 2;
            let phase = idx.rem_euclid(period);
            if phase < dim_i {
                phase
            } else {
                period - 1 - phase
            }
        }
    };
    usize::try_from(mapped).unwrap_or(0).min(dim - 1)
}

#[inline]
fn luma(c: Vec3) -> f32 {
    0.2126 * c.x + 0.7152 * c.y + 0.0722 * c.z
}

#[inline]
fn clamp_luminance(c: Vec3, max_lum: f32) -> Vec3 {
    if !c.is_finite() {
        return Vec3::ZERO;
    }
    let pos = c.max(Vec3::ZERO);
    let lum = luma(pos);
    if lum > max_lum {
        pos * (max_lum / lum)
    } else {
        pos
    }
}

#[inline]
fn smoothstep(edge0: f32, edge1: f32, x: f32) -> f32 {
    let t = ((x - edge0) / (edge1 - edge0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

#[inline]
fn pow5(x: f32) -> f32 {
    let x2 = x * x;
    x2 * x2 * x
}

#[inline]
fn schlick_fresnel_f90(f0: Vec3, f90: f32, cos_theta: f32) -> Vec3 {
    f0 + (Vec3::splat(f90) - f0) * pow5((1.0 - cos_theta).clamp(0.0, 1.0))
}

#[inline]
fn eval_f0_f90(surf: &SurfaceHit) -> (Vec3, f32) {
    let ior_r = (surf.ior - 1.0) / (surf.ior + 1.0);
    let base_f0 = (Vec3::splat(ior_r * ior_r) * surf.specular_color * surf.specular_intensity)
        .clamp(Vec3::ZERO, Vec3::ONE);
    let f0 = base_f0.lerp(surf.base_color, surf.metallic);
    let grazing_f90 = surf.specular_intensity.clamp(0.0, 1.0);
    let f90 = grazing_f90 + (1.0 - grazing_f90) * surf.metallic;
    (f0, f90)
}

#[inline]
fn compute_absorption_sigma(attenuation_color: Vec3, attenuation_distance: f32) -> Vec3 {
    if !attenuation_distance.is_finite() || attenuation_distance <= 0.0 {
        return Vec3::ZERO;
    }
    let inv_dist = 1.0 / attenuation_distance.max(1e-4);
    let clamped = attenuation_color.clamp(Vec3::splat(1e-4), Vec3::ONE);
    Vec3::new(
        -clamped.x.ln() * inv_dist,
        -clamped.y.ln() * inv_dist,
        -clamped.z.ln() * inv_dist,
    )
    .max(Vec3::ZERO)
}

#[inline]
fn apply_beer_lambert(throughput: &mut Vec3, sigma: Vec3, dist: f32) {
    if !dist.is_finite() || dist <= 0.0 {
        return;
    }
    *throughput *= Vec3::new(
        (-dist * sigma.x).exp(),
        (-dist * sigma.y).exp(),
        (-dist * sigma.z).exp(),
    );
}

#[inline]
fn attenuate_in_medium(throughput: &mut Vec3, sigma: Vec3, delta: Vec3) -> bool {
    if sigma.max_element() <= 0.0 {
        return true;
    }
    apply_beer_lambert(throughput, sigma, delta.length());
    throughput.is_finite() && throughput.max_element() > 1e-5
}

#[inline]
fn update_medium_sigma(medium_sigma: &mut Vec3, surf: &SurfaceHit, transmitted: bool) {
    if !transmitted {
        return;
    }
    if surf.front_face {
        *medium_sigma = compute_absorption_sigma(surf.attenuation_color, surf.attenuation_distance);
    } else {
        *medium_sigma = Vec3::ZERO;
    }
}

#[inline]
fn is_point_clipped(clip_planes: &[[f32; 4]], point: Vec3) -> bool {
    for plane in clip_planes.iter().take(MAX_CLIP_PLANES) {
        let signed_dist = point.x * plane[0] + point.y * plane[1] + point.z * plane[2] + plane[3];
        if signed_dist < 0.0 {
            return true;
        }
    }
    false
}

#[inline]
fn dielectric_fresnel(cos_i_in: f32, eta: f32) -> f32 {
    let cos_i = cos_i_in.clamp(0.0, 1.0);
    let sin2_t = eta * eta * (1.0 - cos_i * cos_i).max(0.0);
    if sin2_t >= 1.0 {
        return 1.0;
    }
    let cos_t = (1.0 - sin2_t).sqrt();
    let r_par = (cos_i - eta * cos_t) / (cos_i + eta * cos_t).max(1e-6);
    let r_perp = (eta * cos_i - cos_t) / (eta * cos_i + cos_t).max(1e-6);
    0.5 * (r_par * r_par + r_perp * r_perp)
}

/// Revised Duff et al. (2017) branchless orthonormal basis around unit `normal`.
#[inline]
fn build_onb(normal: Vec3) -> (Vec3, Vec3) {
    let sign = if normal.z >= 0.0 { 1.0_f32 } else { -1.0_f32 };
    let inv_z = -1.0 / (sign + normal.z);
    let xy = normal.x * normal.y * inv_z;
    let tangent = Vec3::new(
        1.0 + sign * normal.x * normal.x * inv_z,
        sign * xy,
        -sign * normal.x,
    );
    let bitangent = Vec3::new(xy, sign + normal.y * normal.y * inv_z, -normal.y);
    (tangent, bitangent)
}

/// Shirley-Chiu concentric mapping from `[0, 1)^2` to the unit disk.
#[inline]
fn sample_concentric_disk(u1: f32, u2: f32) -> (f32, f32) {
    let sx = 2.0 * u1 - 1.0;
    let sy = 2.0 * u2 - 1.0;
    if sx == 0.0 && sy == 0.0 {
        return (0.0, 0.0);
    }
    let (radius, theta) = if sx.abs() > sy.abs() {
        (sx, FRAC_PI_4 * (sy / sx))
    } else {
        (sy, FRAC_PI_2 - FRAC_PI_4 * (sx / sy))
    };
    let (sin_t, cos_t) = theta.sin_cos();
    (radius * cos_t, radius * sin_t)
}

#[inline]
fn sample_cosine_hemisphere(normal: Vec3, u1: f32, u2: f32) -> Vec3 {
    let (dx, dy) = sample_concentric_disk(u1, u2);
    let dz = (1.0 - dx * dx - dy * dy).max(0.0).sqrt();
    let (tangent, bitangent) = build_onb(normal);
    (tangent * dx + bitangent * dy + normal * dz).normalize()
}

#[inline]
fn sample_ggx_half(normal: Vec3, alpha: f32, u1: f32, u2: f32) -> Vec3 {
    let a2 = alpha * alpha;
    let phi = TAU * u1;
    let cos_theta = ((1.0 - u2) / (1.0 + (a2 - 1.0) * u2).max(1e-6))
        .clamp(0.0, 1.0)
        .sqrt();
    let sin_theta = (1.0 - cos_theta * cos_theta).max(0.0).sqrt();
    let (sin_p, cos_p) = phi.sin_cos();
    let (tangent, bitangent) = build_onb(normal);
    (tangent * (sin_theta * cos_p) + bitangent * (sin_theta * sin_p) + normal * cos_theta)
        .normalize()
}

#[inline]
fn ggx_d(nh: f32, alpha: f32) -> f32 {
    let a2 = alpha * alpha;
    let denom = nh * nh * (a2 - 1.0) + 1.0;
    a2 / (PI * denom * denom).max(1e-8)
}

#[inline]
fn smith_g1_ggx(cos_theta: f32, alpha: f32) -> f32 {
    let a2 = alpha * alpha;
    let clamped = cos_theta.clamp(1e-4, 1.0);
    let denom = clamped + (a2 + (1.0 - a2) * clamped * clamped).max(0.0).sqrt();
    (2.0 * clamped) / denom.max(1e-6)
}

#[inline]
fn aniso_alphas(roughness: f32, anisotropy: f32) -> (f32, f32) {
    let alpha = (roughness * roughness).max(1e-3);
    let aniso = anisotropy.clamp(0.0, 1.0);
    let ax = (alpha + (1.0 - alpha) * aniso * aniso).clamp(1e-3, 1.0);
    let ay = alpha.clamp(1e-3, 1.0);
    (ax, ay)
}

#[inline]
fn sample_ggx_half_aniso(surf: &SurfaceHit, ax: f32, ay: f32, u1: f32, u2: f32) -> Vec3 {
    let phi = TAU * u1;
    let (sin_p, cos_p) = phi.sin_cos();
    let sin_t = u2.clamp(0.0, 1.0).sqrt();
    let cos_t = (1.0 - u2).max(1e-7).sqrt();
    let half = (surf.tangent * (ax * sin_t * cos_p)
        + surf.bitangent * (ay * sin_t * sin_p)
        + surf.shading_n * cos_t)
        .normalize_or_zero();
    if half.is_finite() && half.length_squared() > 1e-12 {
        half
    } else {
        surf.shading_n
    }
}

#[inline]
fn ggx_d_aniso(surf: &SurfaceHit, half: Vec3, ax: f32, ay: f32) -> f32 {
    let th = surf.tangent.dot(half) / ax;
    let bh = surf.bitangent.dot(half) / ay;
    let nh = surf.shading_n.dot(half).max(0.0);
    let denom = th * th + bh * bh + nh * nh;
    1.0 / (PI * ax * ay * denom * denom).max(1e-8)
}

#[inline]
fn smith_g1_ggx_aniso(surf: &SurfaceHit, dir: Vec3, ax: f32, ay: f32) -> f32 {
    let nw = surf.shading_n.dot(dir).clamp(1e-4, 1.0);
    let tw = surf.tangent.dot(dir) * ax;
    let bw = surf.bitangent.dot(dir) * ay;
    let denom = nw + (tw * tw + bw * bw + nw * nw).max(0.0).sqrt();
    (2.0 * nw) / denom.max(1e-6)
}

#[inline]
fn smith_g2_ggx_aniso(surf: &SurfaceHit, wo: Vec3, wi: Vec3, ax: f32, ay: f32) -> f32 {
    smith_g1_ggx_aniso(surf, wo, ax, ay) * smith_g1_ggx_aniso(surf, wi, ax, ay)
}

#[inline]
fn smith_g2_ggx(nv: f32, nl: f32, alpha: f32) -> f32 {
    smith_g1_ggx(nv, alpha) * smith_g1_ggx(nl, alpha)
}

#[inline]
fn charlie_d(roughness: f32, nh: f32) -> f32 {
    let inv_r = 1.0 / (roughness * roughness).max(0.01);
    let sin2h = (1.0 - nh * nh).max(0.007_812_5);
    (2.0 + inv_r) * sin2h.powf(inv_r * 0.5) / TAU
}

#[inline]
fn reflect(incident: Vec3, normal: Vec3) -> Vec3 {
    incident - normal * (2.0 * incident.dot(normal))
}

#[inline]
fn offset_ray_origin(point: Vec3, normal: Vec3) -> Vec3 {
    let eps = 1.5e-4 * (1.0 + point.abs().max_element());
    point + normal * eps
}

#[inline]
fn fetch_texel(ctx: &RenderCtx<'_>, tex: &Texture, px: usize, py: usize, srgb: bool) -> Vec4 {
    let off = (py * (tex.width as usize) + px) * 4;
    let r_b = tex.rgba[off];
    let g_b = tex.rgba[off + 1];
    let b_b = tex.rgba[off + 2];
    let a_b = tex.rgba[off + 3];
    if srgb {
        Vec4::new(
            ctx.srgb_lut[usize::from(r_b)],
            ctx.srgb_lut[usize::from(g_b)],
            ctx.srgb_lut[usize::from(b_b)],
            f32::from(a_b) / 255.0,
        )
    } else {
        Vec4::new(
            f32::from(r_b) / 255.0,
            f32::from(g_b) / 255.0,
            f32::from(b_b) / 255.0,
            f32::from(a_b) / 255.0,
        )
    }
}

/// Texture fetch matching Komyo's UV transform rows, per-texture [`SamplerWrap`] /
/// [`SamplerFilter`] settings, and sRGB-to-linear decoding for color maps.
#[inline]
fn sample_texture(
    ctx: &RenderCtx<'_>,
    tex_ref: Option<TextureRef>,
    uv: [f32; 2],
    srgb: bool,
) -> Vec4 {
    let Some(tr) = tex_ref else {
        return Vec4::ONE;
    };
    let Some(tex) = ctx.scene.textures.get(tr.texture) else {
        return Vec4::ONE;
    };
    let tex_w = tex.width as usize;
    let tex_h = tex.height as usize;
    if tex_w == 0 || tex_h == 0 || tex.rgba.len() < tex_w.saturating_mul(tex_h).saturating_mul(4) {
        return Vec4::ONE;
    }

    let sampler = ctx.scene.texture_sampler(tr.texture);
    let (sin_r, cos_r) = tr.rotation.sin_cos();
    let tu = tr.scale[0] * cos_r * uv[0] - tr.scale[1] * sin_r * uv[1] + tr.offset[0];
    let tv = tr.scale[0] * sin_r * uv[0] + tr.scale[1] * cos_r * uv[1] + tr.offset[1];
    let su = reduce_uv_axis(tu, sampler.wrap_u);
    let sv = reduce_uv_axis(tv, sampler.wrap_v);

    if sampler.filter == SamplerFilter::Nearest {
        let px = wrap_texel_index(
            floor_to_i64(su * u32_to_f32(tex.width)),
            tex_w,
            sampler.wrap_u,
        );
        let py = wrap_texel_index(
            floor_to_i64(sv * u32_to_f32(tex.height)),
            tex_h,
            sampler.wrap_v,
        );
        return fetch_texel(ctx, tex, px, py, srgb);
    }

    let fx = su * u32_to_f32(tex.width) - 0.5;
    let fy = sv * u32_to_f32(tex.height) - 0.5;
    let fl_x = fx.floor();
    let fl_y = fy.floor();
    let tx = fx - fl_x;
    let ty = fy - fl_y;
    let ix = floor_to_i64(fl_x);
    let iy = floor_to_i64(fl_y);
    let x0 = wrap_texel_index(ix, tex_w, sampler.wrap_u);
    let x1 = wrap_texel_index(ix + 1, tex_w, sampler.wrap_u);
    let y0 = wrap_texel_index(iy, tex_h, sampler.wrap_v);
    let y1 = wrap_texel_index(iy + 1, tex_h, sampler.wrap_v);

    let c00 = fetch_texel(ctx, tex, x0, y0, srgb);
    let c10 = fetch_texel(ctx, tex, x1, y0, srgb);
    let c01 = fetch_texel(ctx, tex, x0, y1, srgb);
    let c11 = fetch_texel(ctx, tex, x1, y1, srgb);
    c00.lerp(c10, tx).lerp(c01.lerp(c11, tx), ty)
}

#[inline]
fn compute_tangent_frame(
    v0: &Vertex,
    v1: &Vertex,
    v2: &Vertex,
    linear_xform: Mat3,
    shading_n: Vec3,
    rotation: f32,
) -> (Vec3, Vec3) {
    let p0 = Vec3::from_array(v0.position);
    let edge1 = Vec3::from_array(v1.position) - p0;
    let edge2 = Vec3::from_array(v2.position) - p0;
    let uv1 = [v1.uv[0] - v0.uv[0], v1.uv[1] - v0.uv[1]];
    let uv2 = [v2.uv[0] - v0.uv[0], v2.uv[1] - v0.uv[1]];
    let det = uv1[0] * uv2[1] - uv1[1] * uv2[0];

    let (tangent, bitangent) = if det.abs() > 1e-8 {
        let local_tan = (edge1 * uv2[1] - edge2 * uv1[1]) / det;
        let world_tan = linear_xform * local_tan;
        let proj_tan = (world_tan - shading_n * world_tan.dot(shading_n)).normalize_or_zero();
        if proj_tan.is_finite() && proj_tan.length_squared() > 1e-8 {
            let perp = shading_n.cross(proj_tan).normalize_or_zero();
            if perp.is_finite() && perp.length_squared() > 1e-8 {
                (proj_tan, perp)
            } else {
                build_onb(shading_n)
            }
        } else {
            build_onb(shading_n)
        }
    } else {
        build_onb(shading_n)
    };

    if rotation.is_finite() && rotation.abs() > 1e-6 {
        let (rot_sin, rot_cos) = rotation.sin_cos();
        (
            (tangent * rot_cos + bitangent * rot_sin).normalize(),
            (-tangent * rot_sin + bitangent * rot_cos).normalize(),
        )
    } else {
        (tangent, bitangent)
    }
}

#[inline]
fn resolve_surface_normals(
    v0: &Vertex,
    v1: &Vertex,
    v2: &Vertex,
    transform: glam::Mat4,
    raw_normal: [f32; 3],
    wo: Vec3,
) -> (Vec3, Vec3) {
    let p0 = Vec3::from_array(v0.position);
    let local_geo = (Vec3::from_array(v1.position) - p0).cross(Vec3::from_array(v2.position) - p0);
    let normal_mat = Mat3::from_mat4(transform.inverse()).transpose();
    let mut geom_n = (normal_mat * local_geo).normalize_or_zero();
    if !geom_n.is_finite() || geom_n.length_squared() <= 1e-12 {
        geom_n = Vec3::from_array(raw_normal).normalize_or_zero();
        if !geom_n.is_finite() || geom_n.length_squared() <= 1e-12 {
            geom_n = wo;
        }
    }
    if geom_n.dot(wo) < 0.0 {
        geom_n = -geom_n;
    }

    let raw_shading = Vec3::from_array(raw_normal);
    let mut shading_n = if raw_shading.is_finite() && raw_shading.length_squared() > 1e-12 {
        raw_shading.normalize()
    } else {
        geom_n
    };
    if shading_n.dot(geom_n) < 0.0 {
        shading_n = -shading_n;
    }
    if shading_n.dot(wo) < 1e-3 {
        shading_n = (shading_n + geom_n).normalize_or_zero();
        if shading_n.dot(wo) < 1e-3 {
            shading_n = geom_n;
        }
    }
    (geom_n, shading_n)
}

#[inline]
fn evaluate_hit(ctx: &RenderCtx<'_>, hit: RayHit, ray_dir: Vec3) -> Option<SurfaceHit> {
    let inst = ctx.geom_scene.instances.get(hit.instance)?;
    let mesh = ctx.geom_scene.geometries.get(hit.geometry)?;
    let mat = ctx.scene.materials.get(inst.material)?;

    let base = hit.triangle * 3;
    let i0 = *mesh.indices.get(base)? as usize;
    let i1 = *mesh.indices.get(base + 1)? as usize;
    let i2 = *mesh.indices.get(base + 2)? as usize;
    let v0 = mesh.vertices.get(i0)?;
    let v1 = mesh.vertices.get(i1)?;
    let v2 = mesh.vertices.get(i2)?;

    let bary_u = hit.barycentric[0];
    let bary_v = hit.barycentric[1];
    let bary_w = (1.0 - bary_u - bary_v).max(0.0);
    let (geom_n, shading_n) =
        resolve_surface_normals(v0, v1, v2, inst.transform, hit.normal, -ray_dir);

    let uv = [
        v0.uv[0] * bary_w + v1.uv[0] * bary_u + v2.uv[0] * bary_v,
        v0.uv[1] * bary_w + v1.uv[1] * bary_u + v2.uv[1] * bary_v,
    ];
    let vcol = (Vec4::from_array(v0.color) * bary_w
        + Vec4::from_array(v1.color) * bary_u
        + Vec4::from_array(v2.color) * bary_v)
        .max(Vec4::ZERO);

    let base_tex = sample_texture(ctx, mat.base_map, uv, true);
    let emissive_tex = sample_texture(ctx, mat.emissive_map, uv, true);
    let mr_tex = sample_texture(ctx, mat.mr_map, uv, false);
    let occlusion = if mat.occlusion.is_some() {
        let occ_sample = sample_texture(ctx, mat.occlusion, uv, false).x;
        let occ_str = mat.occlusion_strength.clamp(0.0, 1.0);
        (1.0 + occ_str * (occ_sample - 1.0)).clamp(0.0, 1.0)
    } else {
        1.0
    };

    let anisotropy = mat.anisotropy.clamp(0.0, 1.0);
    let (tangent, bitangent) = if anisotropy > 1e-4 {
        compute_tangent_frame(
            v0,
            v1,
            v2,
            Mat3::from_mat4(inst.transform),
            shading_n,
            mat.anisotropy_rotation,
        )
    } else {
        (Vec3::ZERO, Vec3::ZERO)
    };

    let base_color = Vec3::new(
        mat.base_color[0] * base_tex.x * vcol.x,
        mat.base_color[1] * base_tex.y * vcol.y,
        mat.base_color[2] * base_tex.z * vcol.z,
    )
    .max(Vec3::ZERO);
    let alpha = (mat.base_color[3] * base_tex.w * vcol.w).clamp(0.0, 1.0);
    let emissive = Vec3::new(
        mat.emissive[0] * emissive_tex.x,
        mat.emissive[1] * emissive_tex.y,
        mat.emissive[2] * emissive_tex.z,
    )
    .max(Vec3::ZERO);

    Some(SurfaceHit {
        point: Vec3::from_array(hit.point),
        geom_n,
        shading_n,
        tangent,
        bitangent,
        front_face: hit.front_face,
        base_color,
        emissive,
        roughness: (mat.roughness * mr_tex.y).clamp(0.04, 1.0),
        metallic: (mat.metallic * mr_tex.z).clamp(0.0, 1.0),
        occlusion,
        anisotropy,
        specular_intensity: mat.specular_intensity.clamp(0.0, 2.0),
        specular_color: Vec3::from_array(mat.specular_color).max(Vec3::ZERO),
        attenuation_color: Vec3::from_array(mat.attenuation_color).clamp(Vec3::ZERO, Vec3::ONE),
        attenuation_distance: mat.attenuation_distance.max(0.0),
        clearcoat: mat.clearcoat.clamp(0.0, 1.0),
        clearcoat_roughness: mat.clearcoat_roughness.clamp(0.04, 1.0),
        sheen_color: Vec3::from_array(mat.sheen_color).max(Vec3::ZERO),
        sheen_roughness: mat.sheen_roughness.clamp(0.04, 1.0),
        transmission: mat.transmission.clamp(0.0, 1.0),
        ior: mat.ior.clamp(1.0, 2.5),
        unlit: mat.unlit,
        alpha,
        alpha_cutoff: mat.alpha_cutoff,
    })
}

/// Evaluate reflective BSDF `f(wo, wi)` for Next-Event Estimation direct lights.
#[inline]
fn eval_bsdf(surf: &SurfaceHit, wo: Vec3, wi: Vec3) -> Vec3 {
    let normal = surf.shading_n;
    let nl = normal.dot(wi);
    if nl <= 0.0 {
        return Vec3::ZERO;
    }
    let nv = normal.dot(wo).clamp(1e-4, 1.0);
    let half_sum = wo + wi;
    if half_sum.length_squared() <= 1e-12 {
        return Vec3::ZERO;
    }
    let half = half_sum.normalize();
    let nh = normal.dot(half).max(0.0);
    let vh = wo.dot(half).max(0.0);

    let (f0, f90) = eval_f0_f90(surf);
    let (ndf, geom) = if surf.anisotropy > 1e-4 {
        let (ax, ay) = aniso_alphas(surf.roughness, surf.anisotropy);
        (
            ggx_d_aniso(surf, half, ax, ay),
            smith_g2_ggx_aniso(surf, wo, wi, ax, ay),
        )
    } else {
        let alpha = (surf.roughness * surf.roughness).max(1e-3);
        (ggx_d(nh, alpha), smith_g2_ggx(nv, nl, alpha))
    };
    let fresnel = schlick_fresnel_f90(f0, f90, vh);
    let spec = fresnel * (ndf * geom / (4.0 * nv * nl).max(1e-6));

    let diffuse_base =
        surf.base_color * (1.0 - surf.metallic) * (1.0 - surf.transmission) * surf.occlusion;
    let diff = diffuse_base * (Vec3::ONE - fresnel) * FRAC_1_PI;
    let mut brdf = diff + spec;

    if surf.sheen_color.max_element() > 0.0 {
        let s_d = charlie_d(surf.sheen_roughness, nh);
        let s_v = 1.0 / (4.0 * (nl + nv - nl * nv) + 0.001);
        let max_s = surf.sheen_color.max_element().clamp(0.0, 1.0);
        brdf = brdf * (1.0 - max_s * 0.35) + surf.sheen_color * (s_d * s_v);
    }

    if surf.clearcoat > 0.0 {
        let cc_alpha = (surf.clearcoat_roughness * surf.clearcoat_roughness).max(1e-3);
        let cc_d = ggx_d(nh, cc_alpha);
        let cc_g = smith_g2_ggx(nv, nl, cc_alpha);
        let cc_f = 0.04 + 0.96 * pow5((1.0 - vh).clamp(0.0, 1.0));
        let cc_spec = cc_d * cc_g * cc_f * surf.clearcoat / (4.0 * nv * nl).max(1e-6);
        brdf = brdf * (1.0 - surf.clearcoat * cc_f) + Vec3::splat(cc_spec);
    }

    brdf.max(Vec3::ZERO)
}

/// Overflow-safe Veach power heuristic (`beta = 2`) for combining two sampling densities.
#[inline]
fn power_heuristic(pdf_a: f32, pdf_b: f32) -> f32 {
    if !pdf_a.is_finite() || pdf_a <= 0.0 {
        return 0.0;
    }
    if !pdf_b.is_finite() || pdf_b <= 0.0 {
        return 1.0;
    }
    let scale = pdf_a.max(pdf_b);
    let na = pdf_a / scale;
    let nb = pdf_b / scale;
    let na2 = na * na;
    na2 / (na2 + nb * nb)
}

#[inline]
fn compute_lobe_probs(surf: &SurfaceHit, nv: f32) -> LobeProbs {
    let trans_w = surf.transmission * (1.0 - surf.metallic);
    let (f0, f90) = eval_f0_f90(surf);
    let f_v = schlick_fresnel_f90(f0, f90, nv);
    let cc_f_v = if surf.clearcoat > 0.0 {
        0.04 + 0.96 * pow5((1.0 - nv).clamp(0.0, 1.0))
    } else {
        0.0
    };
    let diffuse_color = surf.base_color * (1.0 - surf.metallic) * surf.occlusion;
    let p_cc = (surf.clearcoat * cc_f_v).clamp(0.0, 0.85);
    let rem = 1.0 - p_cc;
    let spec_e = f_v.max_element();
    let diff_e = luma(diffuse_color) * (1.0 - spec_e).max(0.0);
    let p_spec = if surf.metallic >= 0.999 || (spec_e + diff_e) <= 1e-6 {
        rem
    } else {
        rem * (spec_e / (spec_e + diff_e)).clamp(0.05, 0.95)
    };
    let p_diff = (rem - p_spec).max(0.0);
    LobeProbs {
        trans_w,
        p_cc,
        p_spec,
        p_diff,
        f0,
        f90,
        cc_f_v,
        diffuse_color,
    }
}

/// Evaluate continuous reflection sampling PDF `p(wi | wo)` matching [`sample_bsdf`].
#[inline]
fn eval_bsdf_pdf(surf: &SurfaceHit, wo: Vec3, wi: Vec3) -> f32 {
    let normal = surf.shading_n;
    let nl = normal.dot(wi);
    if nl <= 0.0 {
        return 0.0;
    }
    let nv = normal.dot(wo).clamp(1e-4, 1.0);
    let half_sum = wo + wi;
    if half_sum.length_squared() <= 1e-12 {
        return 0.0;
    }
    let half = half_sum.normalize();
    let nh = normal.dot(half).max(0.0);
    let vh = wo.dot(half).max(1e-5);
    let inv_4vh = 1.0 / (4.0 * vh);
    let probs = compute_lobe_probs(surf, nv);

    let mut pdf = 0.0_f32;
    if probs.trans_w > 0.0 {
        let eta = if surf.front_face {
            1.0 / surf.ior
        } else {
            surf.ior
        };
        let kr = dielectric_fresnel(vh.clamp(0.0, 1.0), eta);
        let alpha = (surf.roughness * surf.roughness).max(1e-3);
        pdf += probs.trans_w * kr * ggx_d(nh, alpha) * nh * inv_4vh;
    }
    let refl_w = 1.0 - probs.trans_w;
    if refl_w > 0.0 {
        let mut lobe_pdf = 0.0_f32;
        if probs.p_cc > 1e-5 {
            let cc_alpha = (surf.clearcoat_roughness * surf.clearcoat_roughness).max(1e-3);
            lobe_pdf += probs.p_cc * ggx_d(nh, cc_alpha) * nh * inv_4vh;
        }
        if probs.p_spec > 1e-5 {
            let d_spec = if surf.anisotropy > 1e-4 {
                let (ax, ay) = aniso_alphas(surf.roughness, surf.anisotropy);
                ggx_d_aniso(surf, half, ax, ay)
            } else {
                let alpha = (surf.roughness * surf.roughness).max(1e-3);
                ggx_d(nh, alpha)
            };
            lobe_pdf += probs.p_spec * d_spec * nh * inv_4vh;
        }
        if probs.p_diff > 1e-5 {
            lobe_pdf += probs.p_diff * nl * FRAC_1_PI;
        }
        pdf += refl_w * lobe_pdf;
    }
    pdf.max(0.0)
}

/// Importance-sample dielectric Fresnel reflection or Snell refraction.
#[inline]
fn sample_dielectric_glass(surf: &SurfaceHit, wo: Vec3, rng: &mut Rng) -> BsdfSample {
    let normal = surf.shading_n;
    let eta = if surf.front_face {
        1.0 / surf.ior
    } else {
        surf.ior
    };
    let alpha = (surf.roughness * surf.roughness).max(1e-3);
    let half = if surf.roughness <= 0.06 {
        normal
    } else {
        sample_ggx_half(normal, alpha, rng.next_f32(), rng.next_f32())
    };
    let cos_i = wo.dot(half).clamp(0.0, 1.0);
    let kr = dielectric_fresnel(cos_i, eta);
    let sin2_t = eta * eta * (1.0 - cos_i * cos_i).max(0.0);

    if sin2_t >= 1.0 || rng.next_f32() < kr {
        let mut wi = reflect(-wo, half).normalize();
        if wi.dot(normal) <= 0.0 {
            wi = reflect(-wo, normal).normalize();
        }
        return BsdfSample {
            wi,
            weight: Vec3::ONE,
            transmitted: false,
            is_delta: false,
        };
    }
    let cos_t = (1.0 - sin2_t).max(0.0).sqrt();
    let wi = (-eta * wo + (eta * cos_i - cos_t) * half).normalize();
    BsdfSample {
        wi,
        weight: surf.base_color.clamp(Vec3::ZERO, Vec3::ONE),
        transmitted: true,
        is_delta: true,
    }
}

#[inline]
fn sample_glossy_lobe(
    surf: &SurfaceHit,
    wo: Vec3,
    fresnel_terms: (Vec3, f32),
    cc_atten: f32,
    p_spec: f32,
    rng: &mut Rng,
) -> Option<BsdfSample> {
    let (f0, f90) = fresnel_terms;
    let normal = surf.shading_n;
    let nv = normal.dot(wo).clamp(1e-4, 1.0);
    let (half, wi, geom) = if surf.anisotropy > 1e-4 {
        let (ax, ay) = aniso_alphas(surf.roughness, surf.anisotropy);
        let half_vec = sample_ggx_half_aniso(surf, ax, ay, rng.next_f32(), rng.next_f32());
        let out_dir = reflect(-wo, half_vec).normalize();
        if normal.dot(out_dir) <= 0.0 {
            return None;
        }
        let geom_term = smith_g2_ggx_aniso(surf, wo, out_dir, ax, ay);
        (half_vec, out_dir, geom_term)
    } else {
        let alpha = (surf.roughness * surf.roughness).max(1e-3);
        let half_vec = sample_ggx_half(normal, alpha, rng.next_f32(), rng.next_f32());
        let out_dir = reflect(-wo, half_vec).normalize();
        let nl = normal.dot(out_dir);
        if nl <= 0.0 {
            return None;
        }
        let geom_term = smith_g2_ggx(nv, nl, alpha);
        (half_vec, out_dir, geom_term)
    };
    let nh = normal.dot(half).max(1e-5);
    let vh = wo.dot(half).max(1e-5);
    let fresnel = schlick_fresnel_f90(f0, f90, vh);
    let weight = (fresnel * (cc_atten * geom * vh / (nv * nh).max(1e-5) / p_spec))
        .clamp(Vec3::ZERO, Vec3::splat(BOUNCE_WEIGHT_CAP));
    Some(BsdfSample {
        wi,
        weight,
        transmitted: false,
        is_delta: false,
    })
}

/// Importance-sample one physical BSDF lobe (clearcoat, dielectric transmission,
/// isotropic/anisotropic GGX metallic/dielectric specular, or cosine-weighted diffuse).
#[inline]
fn sample_bsdf(surf: &SurfaceHit, wo: Vec3, rng: &mut Rng) -> Option<BsdfSample> {
    let normal = surf.shading_n;
    let nv = normal.dot(wo).clamp(1e-4, 1.0);
    let probs = compute_lobe_probs(surf, nv);
    if probs.trans_w > 0.0 && rng.next_f32() < probs.trans_w {
        return Some(sample_dielectric_glass(surf, wo, rng));
    }

    let u_lobe = rng.next_f32();
    if u_lobe < probs.p_cc && probs.p_cc > 1e-5 {
        let cc_alpha = (surf.clearcoat_roughness * surf.clearcoat_roughness).max(1e-3);
        let half = sample_ggx_half(normal, cc_alpha, rng.next_f32(), rng.next_f32());
        let wi = reflect(-wo, half).normalize();
        let nl = normal.dot(wi);
        if nl <= 0.0 {
            return None;
        }
        let nh = normal.dot(half).max(1e-5);
        let vh = wo.dot(half).max(1e-5);
        let geom = smith_g2_ggx(nv, nl, cc_alpha);
        let cc_f = 0.04 + 0.96 * pow5((1.0 - vh).clamp(0.0, 1.0));
        let w_s = (surf.clearcoat * cc_f * geom * vh / (nv * nh).max(1e-5) / probs.p_cc)
            .clamp(0.0, BOUNCE_WEIGHT_CAP);
        return Some(BsdfSample {
            wi,
            weight: Vec3::splat(w_s),
            transmitted: false,
            is_delta: false,
        });
    }

    let cc_atten = 1.0 - surf.clearcoat * probs.cc_f_v;
    if u_lobe < probs.p_cc + probs.p_spec && probs.p_spec > 1e-5 {
        return sample_glossy_lobe(surf, wo, (probs.f0, probs.f90), cc_atten, probs.p_spec, rng);
    }

    if probs.p_diff <= 1e-5 {
        return None;
    }
    let wi = sample_cosine_hemisphere(normal, rng.next_f32(), rng.next_f32());
    let half = (wo + wi).normalize_or_zero();
    let vh = wo.dot(half).max(0.0);
    let fresnel = schlick_fresnel_f90(probs.f0, probs.f90, vh);
    let weight = (probs.diffuse_color * (Vec3::ONE - fresnel) * (cc_atten / probs.p_diff))
        .clamp(Vec3::ZERO, Vec3::splat(BOUNCE_WEIGHT_CAP));
    Some(BsdfSample {
        wi,
        weight,
        transmitted: false,
        is_delta: false,
    })
}

/// Trace shadow ray transmittance between a surface point and a light sample.
#[inline]
fn trace_shadow_visibility(
    ctx: &RenderCtx<'_>,
    origin: Vec3,
    dir: Vec3,
    max_t: f32,
    scratch: &mut TraversalScratch,
    rays_traced: &mut u64,
) -> Vec3 {
    if !ctx.has_transparent && !ctx.has_clip_planes {
        *rays_traced += 1;
        return if ctx
            .bvh
            .occluded_with_scratch(ctx.geom_scene, origin, dir, max_t, scratch)
        {
            Vec3::ZERO
        } else {
            Vec3::ONE
        };
    }

    let mut trans = Vec3::ONE;
    let mut shadow_sigma = Vec3::ZERO;
    let mut cur_origin = origin;
    let mut traveled = 0.0_f32;
    for _ in 0..MAX_SHADOW_STEPS {
        let remaining = max_t - traveled;
        if remaining <= 1e-4 {
            break;
        }
        *rays_traced += 1;
        let Some(hit) =
            ctx.bvh
                .raycast_pathtrace(ctx.geom_scene, cur_origin, dir, remaining, scratch)
        else {
            break;
        };
        let hit_point = Vec3::from_array(hit.point);
        if ctx.has_clip_planes && is_point_clipped(&ctx.scene.environment.clip_planes, hit_point) {
            let eps = 1.5e-4 * (1.0 + hit_point.abs().max_element());
            cur_origin = hit_point + dir * eps;
            traveled += hit.distance + eps;
            continue;
        }
        let Some(surf) = evaluate_hit(ctx, hit, dir) else {
            return Vec3::ZERO;
        };
        if surf.alpha_cutoff > 0.0 && surf.alpha < surf.alpha_cutoff {
            let eps = 1.5e-4 * (1.0 + surf.point.abs().max_element());
            cur_origin = surf.point + dir * eps;
            traveled += hit.distance + eps;
            continue;
        }
        if surf.transmission > 0.05 && surf.metallic < 0.5 {
            if shadow_sigma.max_element() > 0.0 {
                apply_beer_lambert(&mut trans, shadow_sigma, hit.distance);
            }
            let cos_i = surf.shading_n.dot(-dir).abs().clamp(0.0, 1.0);
            let fresnel = dielectric_fresnel(cos_i, 1.0 / surf.ior);
            let pass = (surf.transmission * (1.0 - fresnel)).clamp(0.0, 1.0).sqrt();
            let tint = surf.base_color.clamp(Vec3::splat(0.1), Vec3::ONE);
            trans *= Vec3::new(tint.x.sqrt(), tint.y.sqrt(), tint.z.sqrt()) * pass;
            update_medium_sigma(&mut shadow_sigma, &surf, true);
            if trans.max_element() < 1e-3 {
                return Vec3::ZERO;
            }
            let eps = 1.5e-4 * (1.0 + surf.point.abs().max_element());
            cur_origin = surf.point + dir * eps;
            traveled += hit.distance + eps;
            continue;
        }
        return Vec3::ZERO;
    }
    trans
}

/// Compute power- and distance-weighted importance of a light at world `point`.
#[inline]
fn eval_light_importance(info: &LightWeightInfo, point: Vec3) -> f32 {
    if info.base_power <= 0.0 {
        return 0.0;
    }
    match info.kind {
        LightKind::Directional => info.base_power,
        LightKind::Point => {
            let range = info.range.max(1e-4);
            let max_jitter = (range * 0.02).clamp(0.05, 0.25);
            let eff_range = range + max_jitter;
            let dist_sq = (info.position - point).length_squared();
            let eff_range_sq = eff_range * eff_range;
            if dist_sq >= eff_range_sq {
                return 0.0;
            }
            let ratio_sq = dist_sq / eff_range_sq;
            let win = (1.0 - ratio_sq * ratio_sq).clamp(0.0, 1.0);
            info.base_power * ((win * win) / (dist_sq + 1.0)).max(1e-6)
        }
        LightKind::Spot => {
            let range = info.range.max(1e-4);
            let max_jitter = (range * 0.02).clamp(0.05, 0.25);
            let eff_range = range + max_jitter;
            let to_p = point - info.position;
            let dist_sq = to_p.length_squared();
            let eff_range_sq = eff_range * eff_range;
            if dist_sq >= eff_range_sq {
                return 0.0;
            }
            let ratio_sq = dist_sq / eff_range_sq;
            let win = (1.0 - ratio_sq * ratio_sq).clamp(0.0, 1.0);
            let dist = dist_sq.sqrt().max(1e-4);
            let cos_cone = (to_p / dist).dot(info.direction);
            let cone_t = ((cos_cone - (info.cos_outer - 0.15)) / 0.25).clamp(0.0, 1.0);
            let cone_w = 0.05 + 0.95 * cone_t;
            info.base_power * (((win * win) / (dist_sq + 1.0)) * cone_w).max(1e-6)
        }
        LightKind::Area => {
            let to_p = point - info.position;
            let side_dist = to_p.dot(info.direction);
            if side_dist <= 0.0 {
                return 0.0;
            }
            let dist_sq = to_p.length_squared();
            let dist = dist_sq.sqrt().max(1e-4);
            let approx_cos = (side_dist / dist).clamp(0.05, 1.0);
            let approx_dist_sq = dist_sq.max(info.area * 0.25).max(0.05);
            info.base_power * (approx_cos / approx_dist_sq)
        }
    }
}

/// Effective NEE selection density factor for `light_idx` at `point` (`1.0` when `lights <= 8`,
/// or `NEE_STOCHASTIC_SAMPLES * p_sel(light_idx)` for stochastic multi-light NEE).
#[inline]
fn area_light_effective_selection(ctx: &RenderCtx<'_>, point: Vec3, light_idx: usize) -> f32 {
    let light_count = ctx.light_weights.len();
    if light_count <= NEE_EXACT_LIGHT_LIMIT {
        return 1.0;
    }
    let Some(target_info) = ctx.light_weights.get(light_idx) else {
        return 0.0;
    };
    let target_w = eval_light_importance(target_info, point);
    if !target_w.is_finite() || target_w <= 0.0 {
        return 0.0;
    }
    let mut total = 0.0_f32;
    for info in &ctx.light_weights {
        let w = eval_light_importance(info, point);
        if w.is_finite() && w > 0.0 {
            total += w;
        }
    }
    if total <= 1e-12 || !total.is_finite() {
        return 0.0;
    }
    let samples_f = u32_to_f32(u32::try_from(NEE_STOCHASTIC_SAMPLES).unwrap_or(4));
    samples_f * (target_w / total)
}

/// Intersect a ray against all active one-sided rectangular [`LightKind::Area`] lights closer
/// than `max_t`.
#[inline]
fn intersect_area_lights(
    ctx: &RenderCtx<'_>,
    origin: Vec3,
    dir: Vec3,
    max_t: f32,
) -> Option<AreaLightHit> {
    let mut best_t = max_t;
    let mut best: Option<AreaLightHit> = None;
    for area in &ctx.area_lights {
        let denom = dir.dot(area.normal);
        // One-sided emission along `area.normal`: ray must face against the light normal.
        if denom >= -1e-6 {
            continue;
        }
        let t = (area.center - origin).dot(area.normal) / denom;
        if t <= 1e-4 || t >= best_t || !t.is_finite() {
            continue;
        }
        let rel = (origin + dir * t) - area.center;
        let u_local = rel.dot(area.right);
        let v_local = rel.dot(area.up);
        if u_local.abs() <= 0.5 * area.width && v_local.abs() <= 0.5 * area.height {
            best_t = t;
            best = Some(AreaLightHit {
                light_idx: area.light_idx,
                distance: t,
                normal: area.normal,
                area: area.area,
                cos_light: -denom,
                radiance: area.radiance,
            });
        }
    }
    best
}

/// Monte Carlo NEE evaluation for a one-sided rectangular [`LightKind::Area`] light.
#[inline]
fn eval_area_light(
    ctx: &RenderCtx<'_>,
    surf: &SurfaceHit,
    wo: Vec3,
    light_idx: usize,
    opts: DirectSampleOpts,
    state: &mut TraceState<'_>,
) -> Vec3 {
    let Some(cache_idx) = ctx
        .light_weights
        .get(light_idx)
        .map(|info| usize::from(info.area_cache_idx))
    else {
        return Vec3::ZERO;
    };
    let Some(area) = ctx.area_lights.get(cache_idx) else {
        return Vec3::ZERO;
    };
    let u = state.rng.next_f32() - 0.5;
    let v = state.rng.next_f32() - 0.5;
    let sample_pos = area.center + area.right * (u * area.width) + area.up * (v * area.height);
    let to_l = sample_pos - surf.point;
    let dist_sq = to_l.length_squared();
    if dist_sq <= 1e-8 {
        return Vec3::ZERO;
    }
    let dist = dist_sq.sqrt();
    let wi = to_l / dist;
    let nl = surf.shading_n.dot(wi);
    if nl <= 0.0 || surf.geom_n.dot(wi) <= 0.0 {
        return Vec3::ZERO;
    }
    let cos_light = (-wi).dot(area.normal);
    if cos_light <= 1e-6 {
        return Vec3::ZERO;
    }
    let safe_dist_sq = dist_sq.max(1e-4);
    let geom_att = (cos_light * area.area) / safe_dist_sq;
    if geom_att <= 1e-7 {
        return Vec3::ZERO;
    }
    let shadow_origin = offset_ray_origin(surf.point, surf.geom_n);
    let vis = trace_shadow_visibility(
        ctx,
        shadow_origin,
        wi,
        (dist - 2e-3).max(1e-4),
        state.scratch,
        state.rays_traced,
    );
    if vis.max_element() <= 0.0 {
        return Vec3::ZERO;
    }
    let mis_w = if opts.allow_area_mis {
        let p_area_omega = safe_dist_sq / (cos_light * area.area).max(1e-8);
        power_heuristic(opts.eff_sel * p_area_omega, eval_bsdf_pdf(surf, wo, wi))
    } else {
        1.0
    };
    eval_bsdf(surf, wo, wi) * (area.radiance * (nl * geom_att * mis_w) * vis)
}

/// Evaluate one analytical [`SceneLight`] with soft shadow jitter or rectangular area sampling.
#[inline]
fn eval_single_light(
    ctx: &RenderCtx<'_>,
    surf: &SurfaceHit,
    wo: Vec3,
    light_idx: usize,
    opts: DirectSampleOpts,
    state: &mut TraceState<'_>,
) -> Vec3 {
    let Some(light) = ctx.scene.environment.lights.get(light_idx) else {
        return Vec3::ZERO;
    };
    if light.intensity <= 0.0 {
        return Vec3::ZERO;
    }
    let light_color = Vec3::from_array(light.color);
    if light_color.max_element() <= 0.0 {
        return Vec3::ZERO;
    }

    let shadow_origin = offset_ray_origin(surf.point, surf.geom_n);
    match light.kind {
        LightKind::Directional => {
            let base_l = -Vec3::from_array(light.normalized_direction());
            let (tangent, bitangent) = build_onb(base_l);
            let (dx, dy) = sample_concentric_disk(state.rng.next_f32(), state.rng.next_f32());
            let sun_radius = 0.018_f32;
            let wi = (base_l + (tangent * dx + bitangent * dy) * sun_radius).normalize();
            let nl = surf.shading_n.dot(wi);
            if nl <= 0.0 || surf.geom_n.dot(wi) <= 0.0 {
                return Vec3::ZERO;
            }
            let vis = trace_shadow_visibility(
                ctx,
                shadow_origin,
                wi,
                f32::INFINITY,
                state.scratch,
                state.rays_traced,
            );
            if vis.max_element() <= 0.0 {
                return Vec3::ZERO;
            }
            eval_bsdf(surf, wo, wi) * (light_color * light.intensity * nl * vis)
        }
        LightKind::Point | LightKind::Spot => {
            let center = Vec3::from_array(light.position);
            let to_center = center - surf.point;
            let center_dist = to_center.length();
            if center_dist <= 1e-4 {
                return Vec3::ZERO;
            }
            let light_radius = (light.range * 0.02)
                .clamp(0.05, 0.25)
                .min(center_dist * 0.4);
            let (tangent, bitangent) = build_onb(to_center / center_dist);
            let (dx, dy) = sample_concentric_disk(state.rng.next_f32(), state.rng.next_f32());
            let sample_pos = center + (tangent * dx + bitangent * dy) * light_radius;

            let to_l = sample_pos - surf.point;
            let dist = to_l.length();
            if dist <= 1e-4 {
                return Vec3::ZERO;
            }
            let wi = to_l / dist;
            let nl = surf.shading_n.dot(wi);
            if nl <= 0.0 || surf.geom_n.dot(wi) <= 0.0 {
                return Vec3::ZERO;
            }

            let ratio = dist / light.range.max(1e-4);
            let r2 = ratio * ratio;
            let win = (1.0 - r2 * r2).clamp(0.0, 1.0);
            let mut att = (win * win) / (dist * dist + 1.0);
            if light.kind == LightKind::Spot {
                let spot_dir = Vec3::from_array(light.normalized_direction());
                let cos_theta = (-wi).dot(spot_dir);
                let cos_in = light.inner_cone.cos();
                let cos_out = light.outer_cone.cos();
                let st = ((cos_theta - cos_out) / (cos_in - cos_out).max(1e-4)).clamp(0.0, 1.0);
                att *= st * st * (3.0 - 2.0 * st);
            }
            if att <= 1e-6 {
                return Vec3::ZERO;
            }

            let vis = trace_shadow_visibility(
                ctx,
                shadow_origin,
                wi,
                (dist - 2e-3).max(1e-4),
                state.scratch,
                state.rays_traced,
            );
            if vis.max_element() <= 0.0 {
                return Vec3::ZERO;
            }
            eval_bsdf(surf, wo, wi) * (light_color * (light.intensity * att * nl) * vis)
        }
        LightKind::Area => eval_area_light(ctx, surf, wo, light_idx, opts, state),
    }
}

/// Next-Event Estimation direct lighting over scene lights (exact for `<= 8` lights,
/// power/distance-weighted 4-sample stochastic importance sampling for `9..=128` lights),
/// or fallback studio key sun when `scene.environment.lights` is empty.
#[inline]
fn eval_direct_lighting(
    ctx: &RenderCtx<'_>,
    surf: &SurfaceHit,
    wo: Vec3,
    allow_area_mis: bool,
    state: &mut TraceState<'_>,
) -> Vec3 {
    let light_count = ctx.light_weights.len();
    if light_count > 0 {
        if light_count <= NEE_EXACT_LIGHT_LIMIT {
            let opts = DirectSampleOpts {
                eff_sel: 1.0,
                allow_area_mis,
            };
            let mut sum = Vec3::ZERO;
            for light_idx in 0..light_count {
                sum += eval_single_light(ctx, surf, wo, light_idx, opts, state);
            }
            return sum;
        }

        let mut cdf = [0.0_f32; MAX_SCENE_LIGHTS];
        let mut total = 0.0_f32;
        for (idx, info) in ctx.light_weights.iter().enumerate() {
            let weight = eval_light_importance(info, surf.point);
            if weight.is_finite() && weight > 0.0 {
                total += weight;
            }
            cdf[idx] = total;
        }
        if total <= 1e-12 || !total.is_finite() {
            return Vec3::ZERO;
        }
        let inv_total = 1.0 / total;
        let samples_f = u32_to_f32(u32::try_from(NEE_STOCHASTIC_SAMPLES).unwrap_or(4));
        let inv_samples = 1.0 / samples_f;
        let mut sum = Vec3::ZERO;
        for stratum in 0..NEE_STOCHASTIC_SAMPLES {
            let stratum_f = u32_to_f32(u32::try_from(stratum).unwrap_or(0));
            let u = (stratum_f + state.rng.next_f32()) * inv_samples;
            let target = (u * total).min(total * (1.0 - f32::EPSILON));
            let light_idx = cdf[..light_count]
                .partition_point(|&acc| acc <= target)
                .min(light_count - 1);
            let prev_cdf = if light_idx == 0 {
                0.0
            } else {
                cdf[light_idx - 1]
            };
            let p_sel = (cdf[light_idx] - prev_cdf) * inv_total;
            if p_sel <= 1e-12 {
                continue;
            }
            let eff_sel = samples_f * p_sel;
            let opts = DirectSampleOpts {
                eff_sel,
                allow_area_mis,
            };
            let contrib = eval_single_light(ctx, surf, wo, light_idx, opts, state);
            if contrib.is_finite() {
                sum += contrib / eff_sel;
            }
        }
        return sum;
    }
    if ctx.has_hdr_env {
        return Vec3::ZERO;
    }

    // Fallback studio key sun with soft penumbra disk when no explicit lights exist.
    let (tangent, bitangent) = build_onb(ctx.sun_dir);
    let (dx, dy) = sample_concentric_disk(state.rng.next_f32(), state.rng.next_f32());
    let wi = (ctx.sun_dir + (tangent * dx + bitangent * dy) * 0.035).normalize();
    let nl = surf.shading_n.dot(wi);
    if nl <= 0.0 || surf.geom_n.dot(wi) <= 0.0 {
        return Vec3::ZERO;
    }
    let shadow_origin = offset_ray_origin(surf.point, surf.geom_n);
    let vis = trace_shadow_visibility(
        ctx,
        shadow_origin,
        wi,
        f32::INFINITY,
        state.scratch,
        state.rays_traced,
    );
    if vis.max_element() <= 0.0 {
        return Vec3::ZERO;
    }
    let key_radiance = Vec3::new(1.0, 0.94, 0.86) * 3.2;
    eval_bsdf(surf, wo, wi) * (key_radiance * nl * vis)
}

#[inline]
fn hash31(p: Vec3) -> f32 {
    let mut q = p * 0.1031;
    q -= q.floor();
    let d = q.dot(Vec3::new(q.y, q.z, q.x) + Vec3::splat(33.33));
    q += Vec3::splat(d);
    let prod = (q.x + q.y) * q.z;
    prod - prod.floor()
}

/// Analytic Komyo studio softbox dome matching `scene.wgsl::studio`.
#[inline]
fn eval_studio_dome(dir: Vec3) -> Vec3 {
    let top = smoothstep(0.62, 0.84, dir.y);
    let strip = smoothstep(0.80, 0.95, -dir.x) * smoothstep(-0.65, -0.44, dir.y);
    let rim = smoothstep(0.66, 0.82, dir.x) * smoothstep(-0.15, 0.08, -dir.z);
    let hz = (dir.y + 0.38).abs() / 0.14;
    let ht = 1.0 / (1.0 + 0.25 * hz);
    let ht2 = ht * ht;
    let horizon = ht2 * ht2 * 0.72;
    let env_c = Vec3::new(0.042, 0.048, 0.065) + Vec3::splat(0.18 * dir.y.max(0.0));
    env_c
        + Vec3::new(1.45, 1.52, 1.7) * top
        + Vec3::new(3.5, 2.7, 1.9) * strip
        + Vec3::new(2.2, 2.9, 3.8) * rim
        + Vec3::new(1.0, 0.6, 0.38) * horizon
}

/// Analytic IBL preset environment dome matching `scene.wgsl::eval_ibl_spec`.
#[inline]
fn eval_ibl_dome(dir: Vec3, preset: u8, sun_dir: Vec3) -> Vec3 {
    if preset == 0 {
        return eval_studio_dome(dir);
    }
    let y = dir.y.clamp(-1.0, 1.0);
    let up_t = (1.0 - y.max(0.0)).max(1e-5).powf(2.4);
    let sun_dot = dir.dot(sun_dir).max(0.0);
    let sun_lobe = sun_dot.max(1e-5).powf(24.0) * 1.1;
    match preset {
        IBL_SKY => {
            let sky = Vec3::new(0.18, 0.45, 0.92).lerp(Vec3::new(0.78, 0.87, 0.97), up_t);
            let ground =
                Vec3::new(0.28, 0.25, 0.21).lerp(Vec3::new(0.16, 0.14, 0.12), (-y).clamp(0.0, 1.0));
            ground.lerp(sky, smoothstep(-0.18, 0.12, y)) + Vec3::new(1.35, 1.22, 0.95) * sun_lobe
        }
        IBL_SUNSET => {
            let sky = Vec3::new(0.10, 0.14, 0.34).lerp(Vec3::new(1.35, 0.48, 0.18), up_t);
            let ground =
                Vec3::new(0.18, 0.09, 0.06).lerp(Vec3::new(0.06, 0.04, 0.04), (-y).clamp(0.0, 1.0));
            ground.lerp(sky, smoothstep(-0.18, 0.12, y)) + Vec3::new(2.2, 0.85, 0.28) * sun_lobe
        }
        IBL_NIGHT => {
            let sky = Vec3::new(0.015, 0.025, 0.065).lerp(Vec3::new(0.055, 0.088, 0.165), up_t);
            let ground = Vec3::new(0.016, 0.020, 0.030);
            ground.lerp(sky, smoothstep(-0.15, 0.15, y))
                + Vec3::new(0.55, 0.72, 1.05) * (sun_lobe * 0.65)
        }
        _ => eval_studio_dome(dir),
    }
}

/// Bilinear equirectangular `HDR`/`RGBM` environment lookup with Y-axis rotation.
#[inline]
fn sample_hdr_env_map(
    ctx: &RenderCtx<'_>,
    tex_idx: usize,
    dir: Vec3,
    rotation: f32,
    intensity: f32,
) -> Option<Vec3> {
    let tex = ctx.scene.textures.get(tex_idx)?;
    let tex_w = tex.width as usize;
    let tex_h = tex.height as usize;
    if tex_w == 0 || tex_h == 0 || tex.rgba.len() < tex_w.saturating_mul(tex_h).saturating_mul(4) {
        return None;
    }

    let unit = if dir.is_finite() && dir.length_squared() > 1e-12 {
        dir.normalize()
    } else {
        Vec3::Y
    };
    let rot = if rotation.is_finite() { rotation } else { 0.0 };
    let (sin_r, cos_r) = rot.sin_cos();
    let rot_dir = Vec3::new(
        unit.x * cos_r + unit.z * sin_r,
        unit.y,
        -unit.x * sin_r + unit.z * cos_r,
    );

    let azimuth_u = (rot_dir.z.atan2(rot_dir.x) / TAU + 0.5).rem_euclid(1.0);
    let polar_v = (rot_dir.y.clamp(-1.0, 1.0).acos() / PI).clamp(0.0, 1.0);

    let fx = azimuth_u * u32_to_f32(tex.width) - 0.5;
    let fy = polar_v * u32_to_f32(tex.height) - 0.5;
    let fl_x = fx.floor();
    let fl_y = fy.floor();
    let tx = fx - fl_x;
    let ty = fy - fl_y;

    let ix = floor_to_i64(fl_x);
    let iy = floor_to_i64(fl_y);
    let x0 = wrap_texel_index(ix, tex_w, SamplerWrap::Repeat);
    let x1 = wrap_texel_index(ix + 1, tex_w, SamplerWrap::Repeat);
    let y0 = wrap_texel_index(iy, tex_h, SamplerWrap::ClampToEdge);
    let y1 = wrap_texel_index(iy + 1, tex_h, SamplerWrap::ClampToEdge);

    let is_rgbm = ctx.scene.texture_sampler(tex_idx).is_hdr_rgbm;
    let fetch = |px: usize, py: usize| -> Vec3 {
        let off = (py * tex_w + px) * 4;
        let bytes = [
            tex.rgba[off],
            tex.rgba[off + 1],
            tex.rgba[off + 2],
            tex.rgba[off + 3],
        ];
        if is_rgbm {
            Vec3::from_array(crate::hdr::decode_rgbm_pixel(bytes))
        } else {
            Vec3::new(
                ctx.srgb_lut[usize::from(bytes[0])],
                ctx.srgb_lut[usize::from(bytes[1])],
                ctx.srgb_lut[usize::from(bytes[2])],
            )
        }
    };

    let c00 = fetch(x0, y0);
    let c10 = fetch(x1, y0);
    let c01 = fetch(x0, y1);
    let c11 = fetch(x1, y1);
    let blended = c00.lerp(c10, tx).lerp(c01.lerp(c11, tx), ty);
    let scale = if intensity.is_finite() {
        intensity.max(0.0)
    } else {
        1.0
    };
    Some((blended * scale).max(Vec3::ZERO))
}

/// Evaluate equirectangular `HDR` environment or procedural sky dome on ray miss.
#[inline]
fn eval_sky_miss(
    ctx: &RenderCtx<'_>,
    dir: Vec3,
    uv: [f32; 2],
    aspect: f32,
    is_primary: bool,
) -> Vec3 {
    let env: &EnvironmentConfig = &ctx.scene.environment;
    if let Some(hdr_rad) = env.hdr_env_texture.and_then(|idx| {
        sample_hdr_env_map(ctx, idx, dir, env.hdr_env_rotation, env.hdr_env_intensity)
    }) {
        return hdr_rad;
    }
    match env.sky_mode {
        SkyMode::Solid => Vec3::from_array(env.sky_color).max(Vec3::ZERO),
        SkyMode::Backdrop => {
            if is_primary {
                let px = (uv[0] - 0.5) * aspect;
                let py = uv[1] - 0.5;
                let halo = (-(px * px + py * py) * 5.5).exp();
                let base = Vec3::new(0.044, 0.046, 0.06) + Vec3::new(0.092, 0.097, 0.123) * halo;
                Vec3::new(base.x.powf(2.2), base.y.powf(2.2), base.z.powf(2.2))
            } else if env.ambient_intensity > 0.0 {
                Vec3::from_array(env.ambient_ground)
                    .lerp(Vec3::from_array(env.ambient_sky), dir.y * 0.5 + 0.5)
                    * env.ambient_intensity
            } else if env.ibl_intensity > 0.0 {
                eval_ibl_dome(dir, env.ibl_preset, ctx.sun_dir) * env.ibl_intensity
            } else if env.lights.is_empty() {
                eval_studio_dome(dir) * 0.45
            } else {
                Vec3::new(0.015, 0.017, 0.024)
            }
        }
        SkyMode::Atmospheric => {
            let y = dir.y.clamp(-1.0, 1.0);
            let horizon_t = (1.0 - y.max(0.0)).max(1e-5).powf(3.2);
            let sun_dot = dir.dot(ctx.sun_dir).max(0.0);
            let zenith = Vec3::new(0.08, 0.24, 0.68);
            let horizon = Vec3::new(0.58, 0.76, 0.94);
            let mut sky = zenith.lerp(horizon, horizon_t);
            sky += Vec3::new(0.45, 0.38, 0.25) * sun_dot.max(1e-5).powf(16.0);
            if is_primary || !ctx.has_dir_light {
                sky += Vec3::new(4.0, 3.6, 2.8) * smoothstep(0.9985, 0.9996, sun_dot);
            }
            let ground = Vec3::new(0.22, 0.23, 0.25)
                .lerp(Vec3::new(0.08, 0.09, 0.10), (-y * 3.0).clamp(0.0, 1.0));
            ground.lerp(sky, smoothstep(-0.04, 0.02, y))
        }
        SkyMode::Sunset => {
            let y = dir.y.clamp(-1.0, 1.0);
            let horizon_t = (1.0 - y.max(0.0)).max(1e-5).powf(3.2);
            let sun_dot = dir.dot(ctx.sun_dir).max(0.0);
            let zenith = Vec3::new(0.04, 0.07, 0.22);
            let mid = Vec3::new(0.42, 0.16, 0.24);
            let horizon = Vec3::new(1.25, 0.42, 0.12);
            let mut sky = zenith.lerp(mid, (1.0 - y.max(0.0)).max(1e-5).powf(1.6));
            sky = sky.lerp(horizon, horizon_t);
            sky += Vec3::new(0.95, 0.36, 0.10) * sun_dot.max(1e-5).powf(10.0);
            if is_primary || !ctx.has_dir_light {
                sky += Vec3::new(5.0, 2.6, 1.1) * smoothstep(0.998, 0.9995, sun_dot);
            }
            let ground = Vec3::new(0.12, 0.06, 0.05)
                .lerp(Vec3::new(0.03, 0.02, 0.025), (-y * 3.0).clamp(0.0, 1.0));
            ground.lerp(sky, smoothstep(-0.04, 0.02, y))
        }
        SkyMode::NightStars => {
            let y = dir.y.clamp(-1.0, 1.0);
            let horizon_t = (1.0 - y.max(0.0)).max(1e-5).powf(3.2);
            let sun_dot = dir.dot(ctx.sun_dir).max(0.0);
            let zenith = Vec3::new(0.006, 0.011, 0.035);
            let horizon = Vec3::new(0.025, 0.042, 0.085);
            let mut sky = zenith.lerp(horizon, horizon_t);
            sky += Vec3::new(0.12, 0.18, 0.28) * sun_dot.max(1e-5).powf(24.0);
            if is_primary || !ctx.has_dir_light {
                sky += Vec3::new(1.6, 1.7, 1.9) * smoothstep(0.999, 0.9997, sun_dot);
            }
            if is_primary && y > 0.02 {
                let cell = (dir * 260.0).floor();
                let star_hash = hash31(cell);
                if star_hash > 0.9965 {
                    let twinkle = (star_hash - 0.9965) / 0.0035;
                    let tint = Vec3::new(0.8, 0.88, 1.0)
                        .lerp(Vec3::new(1.0, 0.92, 0.78), hash31(cell + Vec3::splat(17.0)));
                    sky += tint * (0.45 + 1.8 * twinkle * twinkle) * smoothstep(0.02, 0.15, y);
                }
            }
            let ground = Vec3::new(0.008, 0.010, 0.016);
            ground.lerp(sky, smoothstep(-0.03, 0.02, y))
        }
    }
}

/// Trace along `(origin, dir)` skipping clipped surfaces and alpha-cutout holes
/// until an unclipped opaque or transmissive surface is encountered.
#[inline]
fn trace_first_surface(
    ctx: &RenderCtx<'_>,
    mut origin: Vec3,
    dir: Vec3,
    scratch: &mut TraversalScratch,
    rays_traced: &mut u64,
) -> Option<SurfaceHit> {
    for _ in 0..MAX_PASSTHROUGH_STEPS {
        *rays_traced += 1;
        let hit = ctx
            .bvh
            .raycast_pathtrace(ctx.geom_scene, origin, dir, f32::INFINITY, scratch)?;
        let hit_point = Vec3::from_array(hit.point);
        if ctx.has_clip_planes && is_point_clipped(&ctx.scene.environment.clip_planes, hit_point) {
            origin = offset_ray_origin(hit_point, dir);
            continue;
        }
        let surf = evaluate_hit(ctx, hit, dir)?;
        if surf.alpha_cutoff > 0.0 && surf.alpha < surf.alpha_cutoff {
            origin = offset_ray_origin(surf.point, dir);
            continue;
        }
        return Some(surf);
    }
    None
}

#[inline]
fn area_light_mis_weight(
    ctx: &RenderCtx<'_>,
    prev_scatter: Option<PrevScatter>,
    area_hit: AreaLightHit,
) -> f32 {
    let Some(prev) = prev_scatter else {
        return 1.0;
    };
    let eff_sel = area_light_effective_selection(ctx, prev.point, area_hit.light_idx);
    if eff_sel <= 0.0 {
        return 1.0;
    }
    let safe_dist_sq = (area_hit.distance * area_hit.distance).max(1e-4);
    let p_area_omega = safe_dist_sq / (area_hit.area * area_hit.cos_light).max(1e-8);
    power_heuristic(prev.bsdf_pdf, eff_sel * p_area_omega)
}

/// First-hit primary G-buffer accumulator recorded once per traced path.
#[derive(Clone, Copy, Default)]
struct PathGbuf {
    albedo: Vec3,
    normal: Vec3,
    hit_flag: f32,
    recorded: bool,
}

impl PathGbuf {
    #[inline]
    fn record_surface(&mut self, surf: &SurfaceHit) {
        if !self.recorded {
            self.albedo = if surf.unlit {
                (surf.base_color + surf.emissive).clamp(Vec3::ZERO, Vec3::ONE)
            } else {
                (surf.base_color * surf.occlusion).clamp(Vec3::ZERO, Vec3::ONE)
            };
            self.normal = surf.shading_n;
            self.hit_flag = 1.0;
            self.recorded = true;
        }
    }

    #[inline]
    fn record_area(&mut self, area_hit: AreaLightHit) {
        if !self.recorded {
            self.albedo = area_hit.radiance.clamp(Vec3::ZERO, Vec3::ONE);
            self.normal = area_hit.normal;
            self.hit_flag = 1.0;
        }
    }

    #[inline]
    fn record_sky(&mut self, sky: Vec3) {
        if !self.recorded {
            self.albedo = sky.clamp(Vec3::ZERO, Vec3::ONE);
        }
    }
}

/// Trace a single Monte Carlo path and return `(radiance, first_albedo, first_normal, hit_flag)`.
fn trace_path(
    ctx: &RenderCtx<'_>,
    cam: &Camera,
    uv: [f32; 2],
    max_bounces: u32,
    state: &mut TraceState<'_>,
) -> (Vec3, Vec3, Vec3, f32) {
    let (mut ray_origin, mut ray_dir) = cam.generate_ray(uv, state.rng);
    let mut throughput = Vec3::ONE;
    let mut medium_sigma = Vec3::ZERO;
    let mut radiance = Vec3::ZERO;
    let mut gbuf = PathGbuf::default();
    let mut prev_scatter: Option<PrevScatter> = None;

    for bounce in 0..max_bounces {
        let surf_opt =
            trace_first_surface(ctx, ray_origin, ray_dir, state.scratch, state.rays_traced);
        let max_light_t = surf_opt.map_or(f32::INFINITY, |s| {
            (s.point - ray_origin).dot(ray_dir).max(0.0)
        });
        if !ctx.area_lights.is_empty()
            && let Some(area_hit) = intersect_area_lights(ctx, ray_origin, ray_dir, max_light_t)
        {
            if attenuate_in_medium(&mut throughput, medium_sigma, ray_dir * area_hit.distance) {
                gbuf.record_area(area_hit);
                let mis_w = area_light_mis_weight(ctx, prev_scatter, area_hit);
                radiance +=
                    clamp_luminance(throughput * area_hit.radiance * mis_w, FIREFLY_MAX_LUMA);
            }
            break;
        }
        let Some(surf) = surf_opt else {
            let sky = eval_sky_miss(ctx, ray_dir, uv, cam.aspect, bounce == 0);
            gbuf.record_sky(sky);
            radiance += clamp_luminance(throughput * sky, FIREFLY_MAX_LUMA);
            break;
        };
        if !attenuate_in_medium(&mut throughput, medium_sigma, surf.point - ray_origin) {
            break;
        }
        gbuf.record_surface(&surf);
        if surf.unlit {
            radiance += clamp_luminance(
                throughput * (surf.base_color + surf.emissive),
                FIREFLY_MAX_LUMA,
            );
            break;
        }
        if surf.emissive.max_element() > 0.0 {
            radiance += clamp_luminance(throughput * surf.emissive, FIREFLY_MAX_LUMA);
        }

        let wo = -ray_dir;
        let has_next_bounce = bounce + 1 < max_bounces;
        let direct = eval_direct_lighting(ctx, &surf, wo, has_next_bounce, state);
        if direct.max_element() > 0.0 {
            radiance += clamp_luminance(throughput * direct, FIREFLY_MAX_LUMA);
        }
        if !has_next_bounce {
            break;
        }
        let Some(sample) = sample_bsdf(&surf, wo, state.rng) else {
            break;
        };
        throughput *= sample.weight;
        if !throughput.is_finite() || throughput.max_element() <= 1e-5 {
            break;
        }
        update_medium_sigma(&mut medium_sigma, &surf, sample.transmitted);
        prev_scatter = if sample.is_delta {
            None
        } else {
            Some(PrevScatter {
                point: surf.point,
                bsdf_pdf: eval_bsdf_pdf(&surf, wo, sample.wi),
            })
        };
        // Russian roulette termination after bounce 2.
        if bounce >= 2 {
            let survive = throughput.max_element().clamp(0.05, 0.95);
            if state.rng.next_f32() > survive {
                break;
            }
            throughput /= survive;
        }
        let offset_n = if sample.transmitted {
            -surf.geom_n
        } else {
            surf.geom_n
        };
        ray_origin = offset_ray_origin(surf.point, offset_n);
        ray_dir = sample.wi;
    }

    (
        clamp_luminance(radiance, FIREFLY_MAX_LUMA),
        gbuf.albedo,
        gbuf.normal,
        gbuf.hit_flag,
    )
}

/// 3-pass edge-preserving A-Trous bilateral filter (`step = 1, 2, 4`) guided by
/// first-hit albedo, world normal, and primary silhouette mask.
fn atrous_denoise(buffers: RenderBuffers, width: usize, height: usize) -> Vec<Vec3> {
    const KERNEL_1D: [f32; 5] = [1.0 / 16.0, 0.25, 0.375, 0.25, 1.0 / 16.0];
    const STEPS: [isize; 3] = [1, 2, 4];

    #[inline]
    fn compress_tone(c: Vec3) -> Vec3 {
        let p = c.max(Vec3::ZERO);
        p / (Vec3::ONE + p)
    }

    let mut src = buffers.radiance;
    let mut dst = vec![Vec3::ZERO; src.len()];
    let w_i = isize::try_from(width).unwrap_or(0);
    let h_i = isize::try_from(height).unwrap_or(0);

    for (pass_idx, &step) in STEPS.iter().enumerate() {
        let sigma_c_sq = match pass_idx {
            0 => 0.28_f32,
            1 => 0.16_f32,
            _ => 0.09_f32,
        };
        let inv_sigma_c = 1.0 / sigma_c_sq;
        for y in 0..height {
            let y_i = isize::try_from(y).unwrap_or(0);
            for x in 0..width {
                let x_i = isize::try_from(x).unwrap_or(0);
                let center_idx = y * width + x;
                let c_p = src[center_idx];
                let t_p = compress_tone(c_p);
                let a_p = buffers.albedo[center_idx];
                let n_p = buffers.normal[center_idx];
                let h_p = buffers.hit_mask[center_idx];

                let mut sum_c = Vec3::ZERO;
                let mut sum_w = 0.0_f32;

                for (ky_idx, &ky_w) in KERNEL_1D.iter().enumerate() {
                    let dy = isize::try_from(ky_idx).unwrap_or(0) - 2;
                    let ny = y_i + dy * step;
                    if ny < 0 || ny >= h_i {
                        continue;
                    }
                    let row = usize::try_from(ny).unwrap_or(0) * width;
                    for (kx_idx, &kx_w) in KERNEL_1D.iter().enumerate() {
                        let dx = isize::try_from(kx_idx).unwrap_or(0) - 2;
                        let nx = x_i + dx * step;
                        if nx < 0 || nx >= w_i {
                            continue;
                        }
                        let q_idx = row + usize::try_from(nx).unwrap_or(0);
                        let c_q = src[q_idx];
                        let t_q = compress_tone(c_q);
                        let a_q = buffers.albedo[q_idx];
                        let n_q = buffers.normal[q_idx];
                        let h_q = buffers.hit_mask[q_idx];

                        let dc = (t_p - t_q).length_squared();
                        let da = (a_p - a_q).length_squared();
                        let dn = (n_p - n_q).length_squared();
                        let dh = h_p - h_q;

                        let w_c = (-dc * inv_sigma_c).exp();
                        let w_a = (-da * 12.5).exp();
                        let w_n = (-dn * 8.333_333).exp();
                        let w_h = (-dh * dh * 25.0).exp();
                        let weight = kx_w * ky_w * w_c * w_a * w_n * w_h;

                        sum_c += c_q * weight;
                        sum_w += weight;
                    }
                }

                dst[center_idx] = if sum_w > 1e-6 { sum_c / sum_w } else { c_p };
            }
        }
        std::mem::swap(&mut src, &mut dst);
    }

    src
}

#[inline]
fn tonemap_aces(x: Vec3) -> Vec3 {
    let x = x.max(Vec3::ZERO);
    let num = x * (x * 2.51 + Vec3::splat(0.03));
    let den = x * (x * 2.43 + Vec3::splat(0.59)) + Vec3::splat(0.14);
    (num / den).clamp(Vec3::ZERO, Vec3::ONE)
}

#[inline]
fn tonemap_agx(color: Vec3) -> Vec3 {
    let agx_mat = Mat3::from_cols(
        Vec3::new(0.842_479_06, 0.042_328_24, 0.042_375_655),
        Vec3::new(0.078_433_6, 0.878_468_63, 0.078_433_6),
        Vec3::new(0.079_223_75, 0.079_166_13, 0.879_143),
    );
    let agx_mat_inv = Mat3::from_cols(
        Vec3::new(1.196_879, -0.052_896_85, -0.052_971_635),
        Vec3::new(-0.098_020_88, 1.151_903_2, -0.098_043_45),
        Vec3::new(-0.099_029_74, -0.098_961_18, 1.151_073_7),
    );
    let mut val = agx_mat * color.max(Vec3::ZERO);
    let min_ev = -12.473_93_f32;
    let max_ev = 4.026_069_f32;
    let inv_span = 1.0 / (max_ev - min_ev);
    val = Vec3::new(
        (val.x.max(1e-10).log2().clamp(min_ev, max_ev) - min_ev) * inv_span,
        (val.y.max(1e-10).log2().clamp(min_ev, max_ev) - min_ev) * inv_span,
        (val.z.max(1e-10).log2().clamp(min_ev, max_ev) - min_ev) * inv_span,
    );
    let x2 = val * val;
    let x4 = x2 * x2;
    val = x4 * x2 * 15.5 - x4 * val * 40.14 + x4 * 31.96 - x2 * val * 6.868
        + x2 * 0.4298
        + val * 0.1191
        - Vec3::splat(0.002_32);
    let srgb_out = (agx_mat_inv * val).clamp(Vec3::ZERO, Vec3::ONE);
    Vec3::new(
        srgb_out.x.powf(2.2),
        srgb_out.y.powf(2.2),
        srgb_out.z.powf(2.2),
    )
}

#[inline]
fn tonemap_neutral(c_in: Vec3) -> Vec3 {
    let clamped = c_in.max(Vec3::ZERO);
    let start_compression = 0.76_f32;
    let desaturation = 0.15_f32;
    let min_ch = clamped.min_element();
    let offset = if min_ch < 0.08 {
        min_ch - 6.25 * min_ch * min_ch
    } else {
        0.04
    };
    let mut color = clamped - Vec3::splat(offset);
    let peak = color.max_element();
    if peak < start_compression {
        return color.clamp(Vec3::ZERO, Vec3::ONE);
    }
    let span = 1.0 - start_compression;
    let new_peak = 1.0 - (span * span) / (peak + span - start_compression);
    color *= new_peak / peak;
    let blend = 1.0 - 1.0 / (desaturation * (peak - new_peak) + 1.0);
    color
        .lerp(Vec3::splat(new_peak), blend)
        .clamp(Vec3::ZERO, Vec3::ONE)
}

#[inline]
fn tonemap_reinhard(c: Vec3) -> Vec3 {
    let pos = c.max(Vec3::ZERO);
    pos / (Vec3::ONE + pos)
}

#[inline]
fn apply_tonemap(c: Vec3, mode: TonemapMode) -> Vec3 {
    match mode {
        TonemapMode::Aces => tonemap_aces(c),
        TonemapMode::AgX => tonemap_agx(c),
        TonemapMode::Neutral => tonemap_neutral(c),
        TonemapMode::Reinhard => tonemap_reinhard(c),
        TonemapMode::None => c.clamp(Vec3::ZERO, Vec3::ONE),
    }
}

/// Exact IEC 61966-2-1 linear-to-sRGB transfer function.
#[inline]
fn linear_to_srgb(c: f32) -> f32 {
    let clamped = c.clamp(0.0, 1.0);
    if clamped <= 0.003_130_8 {
        clamped * 12.92
    } else {
        1.055 * clamped.powf(1.0 / 2.4) - 0.055
    }
}

fn encode_rgba8(linear_pixels: &[Vec3], env: &EnvironmentConfig) -> Vec<u8> {
    let exposure = if env.exposure.is_finite() && env.exposure > 0.0 {
        env.exposure
    } else {
        1.0
    };
    let tonemap = env.tonemap;
    let mut rgba = Vec::with_capacity(linear_pixels.len() * 4);
    for &linear in linear_pixels {
        let exposed = if linear.is_finite() {
            linear.max(Vec3::ZERO) * exposure
        } else {
            Vec3::ZERO
        };
        let mapped = apply_tonemap(exposed, tonemap);
        rgba.push(f32_to_u8_clamped(linear_to_srgb(mapped.x)));
        rgba.push(f32_to_u8_clamped(linear_to_srgb(mapped.y)));
        rgba.push(f32_to_u8_clamped(linear_to_srgb(mapped.z)));
        rgba.push(255);
    }
    rgba
}

fn render_pathtraced_inner(
    scene: &Scene,
    geom_scene: &Scene,
    bvh: &SceneBvh,
    cfg: &PathTraceConfig,
) -> Result<PathTraceResult> {
    let width = cfg.width.clamp(MIN_DIM, MAX_DIM);
    let height = cfg.height.clamp(MIN_DIM, MAX_DIM);
    let spp = cfg.samples_per_pixel.clamp(MIN_SPP, MAX_SPP);
    let max_bounces = cfg.max_bounces.clamp(MIN_BOUNCES, MAX_BOUNCES);
    let cam = Camera::from_config(cfg, width, height)?;

    let ctx = RenderCtx::with_geometry(scene, geom_scene, bvh);
    let w_usize = width as usize;
    let h_usize = height as usize;
    let pixel_count = w_usize * h_usize;
    let mut buffers = RenderBuffers::new(pixel_count);
    let mut scratch = TraversalScratch::new();
    let mut rays_traced = 0_u64;

    let inv_w = 1.0 / u32_to_f32(width);
    let inv_h = 1.0 / u32_to_f32(height);
    let inv_spp = 1.0 / u32_to_f32(spp);
    // Cranley-Patterson R2 low-discrepancy subpixel jitter constants.
    let r2_x = 0.754_877_7_f32;
    let r2_y = 0.569_840_3_f32;

    for y in 0..h_usize {
        let y_f = u32_to_f32(u32::try_from(y).unwrap_or(0));
        for x in 0..w_usize {
            let x_f = u32_to_f32(u32::try_from(x).unwrap_or(0));
            let pixel_idx = y * w_usize + x;
            let mut shift_rng = Rng::from_pixel(cfg.seed ^ 0x517c_c1b7_2722_0a95, pixel_idx, 0);
            let shift_x = shift_rng.next_f32();
            let shift_y = shift_rng.next_f32();

            let mut acc_rad = Vec3::ZERO;
            let mut acc_alb = Vec3::ZERO;
            let mut acc_nrm = Vec3::ZERO;
            let mut acc_hit = 0.0_f32;

            for sample_idx in 0..spp {
                let mut rng = Rng::from_pixel(cfg.seed, pixel_idx, sample_idx);
                let s_f = u32_to_f32(sample_idx + 1);
                let jx = (shift_x + r2_x * s_f).fract();
                let jy = (shift_y + r2_y * s_f).fract();
                let uv = [(x_f + jx) * inv_w, (y_f + jy) * inv_h];

                let mut state = TraceState {
                    rng: &mut rng,
                    scratch: &mut scratch,
                    rays_traced: &mut rays_traced,
                };
                let (rad, alb, nrm, hit) = trace_path(&ctx, &cam, uv, max_bounces, &mut state);
                acc_rad += rad;
                acc_alb += alb;
                acc_nrm += nrm;
                acc_hit += hit;
            }

            buffers.radiance[pixel_idx] = acc_rad * inv_spp;
            buffers.albedo[pixel_idx] = acc_alb * inv_spp;
            buffers.normal[pixel_idx] = acc_nrm.normalize_or_zero();
            buffers.hit_mask[pixel_idx] = acc_hit * inv_spp;
        }
    }

    let final_linear = if cfg.denoise {
        atrous_denoise(buffers, w_usize, h_usize)
    } else {
        buffers.radiance
    };
    let rgba = encode_rgba8(&final_linear, &scene.environment);

    Ok(PathTraceResult {
        width,
        height,
        samples: spp,
        rays_traced,
        rgba,
    })
}

/// Render `scene` with pure-Rust Monte Carlo global illumination using a
/// prebuilt [`SceneBvh`].
///
/// When any geometry in `scene` has active GPU [`MorphTargetData`] weights,
/// morphed positions and normals are baked into an internal proxy BVH so CPU
/// path tracing matches GPU-morphed frames 1:1.
///
/// Dimensions (`16..=2048`), sample count (`1..=512`), and bounce depth
/// (`1..=8`) are clamped to safe operating ranges. Uses zero GPU/browser calls.
///
/// # Errors
/// Returns an error if camera parameters (`eye`, `target`, `fov_deg`,
/// `aperture`, `focus_dist`) are non-finite or degenerate.
pub fn render_pathtraced(
    scene: &Scene,
    bvh: &SceneBvh,
    cfg: &PathTraceConfig,
) -> Result<PathTraceResult> {
    if let Some((morphed_scene, morphed_bvh)) = build_morphed_proxy(scene) {
        render_pathtraced_inner(scene, &morphed_scene, &morphed_bvh, cfg)
    } else {
        render_pathtraced_inner(scene, scene, bvh, cfg)
    }
}

/// Convenience wrapper that builds a [`SceneBvh`] for `scene` automatically and
/// invokes [`render_pathtraced`].
///
/// # Errors
/// Propagates camera validation errors from [`render_pathtraced`].
pub fn render_pathtraced_scene(scene: &Scene, cfg: &PathTraceConfig) -> Result<PathTraceResult> {
    if let Some((morphed_scene, morphed_bvh)) = build_morphed_proxy(scene) {
        render_pathtraced_inner(scene, &morphed_scene, &morphed_bvh, cfg)
    } else {
        let bvh = SceneBvh::build(scene);
        render_pathtraced_inner(scene, scene, &bvh, cfg)
    }
}

#[cfg(test)]
mod tests {
    use glam::{Mat4, Vec3};

    use super::*;
    use crate::hdr::HdrImage;
    use crate::primitives::{box_mesh, plane_mesh, sphere_mesh};
    use crate::{Instance, Material, TextureSampler};

    fn cornell_gi_scene() -> Scene {
        let white_mat = Material {
            base_color: [0.9, 0.9, 0.9, 1.0],
            roughness: 0.92,
            metallic: 0.0,
            double_sided: true,
            ..Material::default()
        };
        let red_wall_mat = Material {
            base_color: [0.95, 0.03, 0.03, 1.0],
            emissive: [4.5, 0.02, 0.02],
            roughness: 0.9,
            metallic: 0.0,
            double_sided: true,
            ..Material::default()
        };

        let mut env = EnvironmentConfig::default();
        env.lights.push(SceneLight::point(
            [0.45, 1.8, 1.8],
            [1.0, 1.0, 1.0],
            3.0,
            14.0,
        ));

        Scene {
            geometries: vec![
                box_mesh([1.2, 1.2, 1.2]),
                box_mesh([0.12, 3.6, 4.2]),
                box_mesh([4.2, 0.12, 4.2]),
                box_mesh([4.2, 3.6, 0.12]),
            ],
            materials: vec![white_mat, red_wall_mat],
            instances: vec![
                // Center white box angled slightly toward the left red wall.
                Instance {
                    geometry: 0,
                    material: 0,
                    transform: Mat4::from_translation(Vec3::new(0.15, 0.0, 0.0))
                        * Mat4::from_rotation_y(-0.55),
                },
                // Bright red wall on the left (-X).
                Instance {
                    geometry: 1,
                    material: 1,
                    transform: Mat4::from_translation(Vec3::new(-1.35, 0.2, 0.0)),
                },
                // Neutral white floor, ceiling, right wall, and back wall.
                Instance {
                    geometry: 2,
                    material: 0,
                    transform: Mat4::from_translation(Vec3::new(0.2, -0.7, 0.0)),
                },
                Instance {
                    geometry: 2,
                    material: 0,
                    transform: Mat4::from_translation(Vec3::new(0.2, 2.1, 0.0)),
                },
                Instance {
                    geometry: 1,
                    material: 0,
                    transform: Mat4::from_translation(Vec3::new(1.85, 0.2, 0.0)),
                },
                Instance {
                    geometry: 3,
                    material: 0,
                    transform: Mat4::from_translation(Vec3::new(0.2, 0.2, -1.7)),
                },
            ],
            environment: env,
            ..Scene::default()
        }
    }

    fn hero_pbr_scene() -> Scene {
        let mut checker_rgba = Vec::with_capacity(8 * 8 * 4);
        for py in 0..8 {
            for px in 0..8 {
                let lum = if ((px + py) & 1) == 0 { 220_u8 } else { 45_u8 };
                checker_rgba.extend_from_slice(&[lum, lum, lum, 255]);
            }
        }
        let checker_tex = Texture {
            width: 8,
            height: 8,
            rgba: checker_rgba,
        };

        let floor_mat = Material {
            base_color: [0.95, 0.95, 0.95, 1.0],
            roughness: 0.75,
            base_map: Some(TextureRef {
                texture: 0,
                scale: [4.0, 4.0],
                ..TextureRef::default()
            }),
            ..Material::default()
        };
        let glass_mat = Material {
            base_color: [0.92, 0.98, 1.0, 1.0],
            roughness: 0.05,
            metallic: 0.0,
            transmission: 0.95,
            ior: 1.5,
            ..Material::default()
        };
        let mirror_mat = Material {
            base_color: [1.0, 0.85, 0.55, 1.0],
            roughness: 0.06,
            metallic: 1.0,
            ..Material::default()
        };
        let coat_mat = Material {
            base_color: [0.12, 0.32, 0.88, 1.0],
            roughness: 0.35,
            clearcoat: 1.0,
            clearcoat_roughness: 0.06,
            ..Material::default()
        };

        let mut env = EnvironmentConfig {
            sky_mode: SkyMode::Atmospheric,
            tonemap: TonemapMode::AgX,
            exposure: 1.1,
            ..EnvironmentConfig::default()
        };
        env.lights.push(SceneLight::directional(
            [-0.4, -0.8, -0.4],
            [1.0, 0.95, 0.88],
            3.5,
        ));
        env.lights.push(SceneLight::spot(
            [2.0, 3.0, 2.0],
            [-0.4, -0.8, -0.4],
            [0.8, 0.9, 1.0],
            6.0,
            14.0,
            0.3,
            0.65,
        ));

        Scene {
            geometries: vec![plane_mesh(10.0, 10.0), sphere_mesh(0.65, 20, 14)],
            textures: vec![checker_tex],
            materials: vec![floor_mat, glass_mat, mirror_mat, coat_mat],
            instances: vec![
                Instance {
                    geometry: 0,
                    material: 0,
                    transform: Mat4::from_translation(Vec3::new(0.0, -0.65, 0.0)),
                },
                Instance {
                    geometry: 1,
                    material: 1,
                    transform: Mat4::from_translation(Vec3::new(-1.1, 0.0, 0.2)),
                },
                Instance {
                    geometry: 1,
                    material: 2,
                    transform: Mat4::from_translation(Vec3::new(0.0, 0.0, 0.0)),
                },
                Instance {
                    geometry: 1,
                    material: 3,
                    transform: Mat4::from_translation(Vec3::new(1.1, 0.0, -0.2)),
                },
            ],
            environment: env,
            ..Scene::default()
        }
    }

    fn mean_rgb_patch(
        rgba: &[u8],
        width: usize,
        x0: usize,
        x1: usize,
        y0: usize,
        y1: usize,
    ) -> [f64; 3] {
        let mut sums = [0.0_f64; 3];
        let mut count = 0_u32;
        for y in y0..y1 {
            for x in x0..x1 {
                let idx = (y * width + x) * 4;
                sums[0] += f64::from(rgba[idx]);
                sums[1] += f64::from(rgba[idx + 1]);
                sums[2] += f64::from(rgba[idx + 2]);
                count += 1;
            }
        }
        let inv = 1.0 / f64::from(count.max(1));
        [sums[0] * inv, sums[1] * inv, sums[2] * inv]
    }

    #[test]
    fn cornell_box_indirect_gi_red_color_bleeding_on_white_box() {
        let scene = cornell_gi_scene();
        let bvh = SceneBvh::build(&scene);
        let base_cfg = PathTraceConfig {
            width: 64,
            height: 48,
            samples_per_pixel: 24,
            max_bounces: 4,
            denoise: true,
            seed: DEFAULT_SEED,
            eye: [0.15, 0.0, 2.8],
            target: [0.15, 0.0, 0.0],
            fov_deg: 40.0,
            aperture: 0.0,
            focus_dist: 2.8,
        };

        let gi = render_pathtraced(&scene, &bvh, &base_cfg).expect("GI render should succeed");
        assert_eq!(gi.width, 64);
        assert_eq!(gi.height, 48);
        assert_eq!(gi.samples, 24);
        assert_eq!(gi.rgba.len(), 64 * 48 * 4);
        assert!(gi.rays_traced > 64_u64 * 48 * 24);

        // Patch strictly inside the white box's +Z face oriented toward the red wall.
        let gi_rgb = mean_rgb_patch(&gi.rgba, 64, 20, 34, 18, 30);
        assert!(
            gi_rgb[0] > gi_rgb[2] + 8.0,
            "white box must receive red GI color bleed (R > B + 8), got RGB={gi_rgb:?}"
        );

        // Bounce-1-only render has zero indirect bounce -> neutral white box (R ~= B).
        let direct_cfg = PathTraceConfig {
            max_bounces: 1,
            ..base_cfg
        };
        let direct = render_pathtraced(&scene, &bvh, &direct_cfg)
            .expect("direct-only render should succeed");
        let direct_rgb = mean_rgb_patch(&direct.rgba, 64, 20, 34, 18, 30);
        assert!(
            (direct_rgb[0] - direct_rgb[2]).abs() < 4.0,
            "direct-only white box must stay neutral without bounce >= 2, got RGB={direct_rgb:?}"
        );
        assert!(
            (gi_rgb[0] - gi_rgb[2]) > (direct_rgb[0] - direct_rgb[2]) + 8.0,
            "red bleed must come strictly from indirect bounces: gi={gi_rgb:?}, direct={direct_rgb:?}"
        );
    }

    #[test]
    fn glass_refraction_metallic_mirror_soft_shadows_textures_and_modes_render_cleanly() {
        let mut scene = hero_pbr_scene();
        let cfg = PathTraceConfig {
            width: 48,
            height: 36,
            samples_per_pixel: 8,
            max_bounces: 5,
            denoise: true,
            eye: [0.0, 1.1, 4.0],
            target: [0.0, 0.0, 0.0],
            fov_deg: 42.0,
            aperture: 0.06,
            focus_dist: 4.0,
            ..PathTraceConfig::default()
        };
        let res = render_pathtraced_scene(&scene, &cfg).expect("hero PBR pathtrace should succeed");
        assert_eq!(res.rgba.len(), 48 * 36 * 4);
        assert!(res.rgba.chunks_exact(4).all(|px| px[3] == 255));

        let (mut min_l, mut max_l) = (255_u8, 0_u8);
        for px in res.rgba.chunks_exact(4) {
            let ch_max = px[0].max(px[1]).max(px[2]);
            min_l = min_l.min(ch_max);
            max_l = max_l.max(ch_max);
        }
        assert!(
            max_l.saturating_sub(min_l) >= 60,
            "rendered frame should have strong dynamic range, got min={min_l} max={max_l}"
        );

        let bvh = SceneBvh::build(&scene);
        let tiny_cfg = PathTraceConfig {
            width: 16,
            height: 16,
            samples_per_pixel: 2,
            max_bounces: 2,
            ..cfg
        };
        for (sky_mode, tonemap) in [
            (SkyMode::Sunset, TonemapMode::Aces),
            (SkyMode::NightStars, TonemapMode::Neutral),
            (SkyMode::Solid, TonemapMode::Reinhard),
            (SkyMode::Backdrop, TonemapMode::AgX),
        ] {
            scene.environment.sky_mode = sky_mode;
            scene.environment.tonemap = tonemap;
            let mode_res =
                render_pathtraced(&scene, &bvh, &tiny_cfg).expect("mode render should succeed");
            assert_eq!(mode_res.rgba.len(), 16 * 16 * 4);
            assert!(mode_res.rgba.chunks_exact(4).all(|px| px[3] == 255));
        }

        // Verify framed_for_scene helper and fallback studio lighting (empty lights).
        scene.environment.lights.clear();
        let framed = PathTraceConfig::framed_for_scene(&scene, 24, 18, 2);
        let framed_res = render_pathtraced(&scene, &bvh, &framed).expect("framed render");
        assert_eq!(framed_res.rgba.len(), 24 * 18 * 4);
    }

    #[test]
    fn atrous_denoiser_reduces_variance_while_preserving_silhouette_edges() {
        let mut scene = cornell_gi_scene();
        scene.instances.truncate(2);
        scene.environment.sky_mode = SkyMode::Solid;
        scene.environment.sky_color = [0.01, 0.01, 0.02];

        let bvh = SceneBvh::build(&scene);
        let raw_cfg = PathTraceConfig {
            width: 64,
            height: 48,
            samples_per_pixel: 4,
            max_bounces: 4,
            denoise: false,
            seed: 0x1234_5678_9abc_def0,
            eye: [0.15, 0.0, 3.2],
            target: [0.15, 0.0, 0.0],
            fov_deg: 42.0,
            aperture: 0.0,
            focus_dist: 3.2,
        };
        let den_cfg = PathTraceConfig {
            denoise: true,
            ..raw_cfg.clone()
        };

        let raw = render_pathtraced(&scene, &bvh, &raw_cfg).expect("raw 4-spp render");
        let den = render_pathtraced(&scene, &bvh, &den_cfg).expect("denoised 4-spp render");

        // Local pixel-to-pixel gradient energy strictly inside the white box's +Z face.
        let patch_grad_energy = |rgba: &[u8]| -> f64 {
            let mut acc = 0.0_f64;
            for y in 14..33 {
                for x in 16..33 {
                    let i0 = (y * 64 + x) * 4;
                    let ix = (y * 64 + x + 1) * 4;
                    let iy = ((y + 1) * 64 + x) * 4;
                    for ch in 0..3 {
                        let gx = f64::from(rgba[ix + ch]) - f64::from(rgba[i0 + ch]);
                        let gy = f64::from(rgba[iy + ch]) - f64::from(rgba[i0 + ch]);
                        acc += gx * gx + gy * gy;
                    }
                }
            }
            acc
        };

        let raw_var = patch_grad_energy(&raw.rgba);
        let den_var = patch_grad_energy(&den.rgba);
        assert!(
            den_var < raw_var * 0.75,
            "A-Trous denoiser should cut interior variance significantly: raw={raw_var:.1}, den={den_var:.1}"
        );

        // Verify sharp silhouette contrast between box interior and dark sky outside (top-right).
        let box_raw = mean_rgb_patch(&raw.rgba, 64, 16, 33, 14, 33);
        let sky_raw = mean_rgb_patch(&raw.rgba, 64, 54, 62, 2, 10);
        let box_den = mean_rgb_patch(&den.rgba, 64, 16, 33, 14, 33);
        let sky_den = mean_rgb_patch(&den.rgba, 64, 54, 62, 2, 10);
        let raw_contrast = (box_raw[0] - sky_raw[0]).abs();
        let den_contrast = (box_den[0] - sky_den[0]).abs();
        assert!(
            raw_contrast > 30.0 && den_contrast >= raw_contrast * 0.85,
            "A-Trous must preserve silhouette contrast: raw={raw_contrast:.1}, den={den_contrast:.1}"
        );
    }

    fn make_pole_hdr() -> (Texture, TextureSampler) {
        let mut rgb = Vec::with_capacity(32 * 16);
        for row in 0..16 {
            let color = if row < 8 {
                [5.0_f32, 0.1, 5.0]
            } else {
                [0.1_f32, 4.0, 4.5]
            };
            rgb.resize(rgb.len() + 32, color);
        }
        HdrImage {
            width: 32,
            height: 16,
            rgb,
        }
        .to_rgbm_texture_with_sampler()
    }

    fn make_split_hdr() -> (Texture, TextureSampler) {
        let mut rgb = Vec::with_capacity(16 * 8);
        for _row in 0..8 {
            for col in 0..16 {
                let color = if col < 8 {
                    [6.0_f32, 0.05, 0.05]
                } else {
                    [0.05_f32, 0.05, 6.0]
                };
                rgb.push(color);
            }
        }
        HdrImage {
            width: 16,
            height: 8,
            rgb,
        }
        .to_rgbm_texture_with_sampler()
    }

    #[test]
    fn hdr_rgbm_equirectangular_environment_tints_sky_and_mirror_reflection() {
        let (pole_tex, pole_sampler) = make_pole_hdr();
        let (split_tex, split_sampler) = make_split_hdr();
        let mirror_mat = Material {
            base_color: [1.0, 1.0, 1.0, 1.0],
            roughness: 0.04,
            metallic: 1.0,
            ..Material::default()
        };
        let mut scene = Scene {
            geometries: vec![sphere_mesh(0.75, 24, 16)],
            materials: vec![mirror_mat],
            instances: vec![Instance {
                geometry: 0,
                material: 0,
                transform: Mat4::IDENTITY,
            }],
            ..Scene::default()
        };
        let pole_idx = scene.push_texture_with_sampler(pole_tex, pole_sampler);
        let split_idx = scene.push_texture_with_sampler(split_tex, split_sampler);
        scene.environment.hdr_env_texture = Some(pole_idx);
        scene.environment.hdr_env_intensity = 1.0;
        scene.environment.hdr_env_rotation = 0.0;

        let bvh = SceneBvh::build(&scene);
        let cfg = PathTraceConfig {
            width: 48,
            height: 36,
            samples_per_pixel: 8,
            max_bounces: 4,
            denoise: false,
            seed: DEFAULT_SEED,
            eye: [0.0, 0.0, 3.2],
            target: [0.0, 0.0, 0.0],
            fov_deg: 42.0,
            aperture: 0.0,
            focus_dist: 3.2,
        };

        let res = render_pathtraced(&scene, &bvh, &cfg).expect("HDR pole render should succeed");
        let upper_sky = mean_rgb_patch(&res.rgba, 48, 1, 7, 1, 6);
        let lower_sky = mean_rgb_patch(&res.rgba, 48, 1, 7, 30, 35);
        let upper_mirror = mean_rgb_patch(&res.rgba, 48, 21, 27, 11, 15);
        let lower_mirror = mean_rgb_patch(&res.rgba, 48, 21, 27, 21, 25);

        assert!(
            upper_sky[0] > upper_sky[1] + 80.0 && upper_sky[2] > upper_sky[1] + 80.0,
            "upper HDR sky must be magenta, got {upper_sky:?}"
        );
        assert!(
            lower_sky[1] > lower_sky[0] + 80.0 && lower_sky[2] > lower_sky[0] + 80.0,
            "lower HDR sky must be cyan, got {lower_sky:?}"
        );
        assert!(
            upper_mirror[0] > upper_mirror[1] + 80.0 && upper_mirror[2] > upper_mirror[1] + 80.0,
            "upper mirror reflection must reflect magenta HDR dome, got {upper_mirror:?}"
        );
        assert!(
            lower_mirror[1] > lower_mirror[0] + 80.0 && lower_mirror[2] > lower_mirror[0] + 80.0,
            "lower mirror reflection must reflect cyan HDR dome, got {lower_mirror:?}"
        );

        // Verify Y-axis rotation and intensity scaling on the split-azimuth HDR map.
        scene.environment.hdr_env_texture = Some(split_idx);
        scene.environment.hdr_env_rotation = 0.0;
        let rot0 = render_pathtraced(&scene, &bvh, &cfg).expect("HDR rot=0 render");
        let sky0 = mean_rgb_patch(&rot0.rgba, 48, 1, 7, 1, 6);
        assert!(
            sky0[0] > sky0[2] + 80.0,
            "unrotated -Z sky should hit red HDR half, got {sky0:?}"
        );

        scene.environment.hdr_env_rotation = PI;
        let rot_pi = render_pathtraced(&scene, &bvh, &cfg).expect("HDR rot=PI render");
        let sky_pi = mean_rgb_patch(&rot_pi.rgba, 48, 1, 7, 1, 6);
        assert!(
            sky_pi[2] > sky_pi[0] + 80.0,
            "PI-rotated -Z sky should hit blue HDR half, got {sky_pi:?}"
        );

        scene.environment.hdr_env_intensity = 0.02;
        let dim = render_pathtraced(&scene, &bvh, &cfg).expect("dim HDR render");
        let sky_dim = mean_rgb_patch(&dim.rgba, 48, 1, 7, 1, 6);
        assert!(
            sky_dim[2] < sky_pi[2] - 80.0,
            "hdr_env_intensity=0.02 must darken HDR sky: full={sky_pi:?}, dim={sky_dim:?}"
        );
    }

    #[test]
    fn world_clipping_plane_slices_box_open_revealing_interior_and_sky() {
        let outer_red = Material {
            base_color: [0.95, 0.08, 0.08, 1.0],
            roughness: 0.85,
            double_sided: true,
            ..Material::default()
        };
        let inner_green = Material {
            base_color: [0.05, 0.95, 0.05, 1.0],
            emissive: [0.02, 1.5, 0.02],
            roughness: 0.8,
            double_sided: true,
            ..Material::default()
        };

        let mut env = EnvironmentConfig {
            sky_mode: SkyMode::Solid,
            sky_color: [0.02, 0.15, 0.95],
            ..EnvironmentConfig::default()
        };
        env.lights.push(SceneLight::directional(
            [-0.2, -0.4, -0.9],
            [1.0, 1.0, 1.0],
            3.5,
        ));

        let mut scene = Scene {
            geometries: vec![box_mesh([1.6, 1.6, 1.6]), box_mesh([0.7, 0.7, 0.7])],
            materials: vec![outer_red, inner_green],
            instances: vec![
                Instance {
                    geometry: 0,
                    material: 0,
                    transform: Mat4::IDENTITY,
                },
                Instance {
                    geometry: 1,
                    material: 1,
                    transform: Mat4::from_translation(Vec3::new(0.0, 0.0, -0.1)),
                },
            ],
            environment: env,
            ..Scene::default()
        };

        let bvh = SceneBvh::build(&scene);
        let cfg = PathTraceConfig {
            width: 48,
            height: 48,
            samples_per_pixel: 4,
            max_bounces: 3,
            denoise: false,
            seed: DEFAULT_SEED,
            eye: [0.0, 0.0, 3.6],
            target: [0.0, 0.0, 0.0],
            fov_deg: 42.0,
            aperture: 0.0,
            focus_dist: 3.6,
        };

        // Baseline: intact outer red box covers upper and center patches.
        let intact = render_pathtraced(&scene, &bvh, &cfg).expect("unclipped render");
        let intact_top = mean_rgb_patch(&intact.rgba, 48, 18, 30, 10, 16);
        let intact_mid = mean_rgb_patch(&intact.rgba, 48, 21, 27, 21, 27);
        assert!(
            intact_top[0] > intact_top[2] + 60.0 && intact_mid[0] > intact_mid[1] + 60.0,
            "unclipped box should be solid red: top={intact_top:?}, mid={intact_mid:?}"
        );

        // Clip y > 0: top half reveals vivid blue sky while bottom half stays red.
        scene.environment.clip_planes = vec![[0.0, -1.0, 0.0, 0.0]];
        let horiz_cut = render_pathtraced(&scene, &bvh, &cfg).expect("Y-clipped render");
        let cut_top = mean_rgb_patch(&horiz_cut.rgba, 48, 18, 30, 10, 16);
        let cut_bot = mean_rgb_patch(&horiz_cut.rgba, 48, 18, 30, 32, 38);
        assert!(
            cut_top[2] > cut_top[0] + 80.0,
            "Y clip plane must reveal blue sky in upper half, got {cut_top:?}"
        );
        assert!(
            cut_bot[0] > cut_bot[2] + 60.0,
            "Y clip plane must preserve unclipped red lower half, got {cut_bot:?}"
        );

        // Clip z > 0.35: slices front red wall open, revealing emissive green inner box.
        scene.environment.clip_planes = vec![[0.0, 0.0, -1.0, 0.35]];
        let front_cut = render_pathtraced(&scene, &bvh, &cfg).expect("Z-section render");
        let revealed = mean_rgb_patch(&front_cut.rgba, 48, 21, 27, 21, 27);
        assert!(
            revealed[1] > revealed[0] + 60.0 && revealed[1] > revealed[2] + 60.0,
            "Z section cut must reveal interior green core, got {revealed:?}"
        );
    }

    #[test]
    fn beer_lambert_volume_attenuation_tints_transmissive_glass() {
        let mut env = EnvironmentConfig {
            sky_mode: SkyMode::Solid,
            sky_color: [1.8, 1.8, 1.8],
            ..EnvironmentConfig::default()
        };
        env.lights.push(SceneLight::directional(
            [0.0, -1.0, 0.0],
            [1.0, 1.0, 1.0],
            0.0,
        ));

        let clear_glass = Material {
            base_color: [1.0, 1.0, 1.0, 1.0],
            roughness: 0.04,
            metallic: 0.0,
            transmission: 1.0,
            ior: 1.5,
            attenuation_color: [1.0, 1.0, 1.0],
            attenuation_distance: 0.0,
            ..Material::default()
        };
        let mut scene = Scene {
            geometries: vec![sphere_mesh(0.8, 24, 16)],
            materials: vec![clear_glass],
            instances: vec![Instance {
                geometry: 0,
                material: 0,
                transform: Mat4::IDENTITY,
            }],
            environment: env,
            ..Scene::default()
        };

        let bvh = SceneBvh::build(&scene);
        let cfg = PathTraceConfig {
            width: 48,
            height: 48,
            samples_per_pixel: 16,
            max_bounces: 4,
            denoise: false,
            seed: DEFAULT_SEED,
            eye: [0.0, 0.0, 3.0],
            target: [0.0, 0.0, 0.0],
            fov_deg: 40.0,
            aperture: 0.0,
            focus_dist: 3.0,
        };

        let clear_res = render_pathtraced(&scene, &bvh, &cfg).expect("clear glass render");
        let clear_rgb = mean_rgb_patch(&clear_res.rgba, 48, 18, 30, 18, 30);
        assert!(
            (clear_rgb[0] - clear_rgb[1]).abs() < 12.0
                && (clear_rgb[1] - clear_rgb[2]).abs() < 12.0
                && clear_rgb[1] > 170.0,
            "clear glass should transmit neutral bright white sky, got {clear_rgb:?}"
        );

        scene.materials[0].attenuation_color = [0.05, 0.98, 0.10];
        scene.materials[0].attenuation_distance = 0.5;
        let tinted_res = render_pathtraced(&scene, &bvh, &cfg).expect("emerald glass render");
        let tinted_rgb = mean_rgb_patch(&tinted_res.rgba, 48, 18, 30, 18, 30);
        assert!(
            tinted_rgb[1] > tinted_rgb[0] + 80.0
                && tinted_rgb[1] > tinted_rgb[2] + 80.0
                && tinted_rgb[0] < clear_rgb[0] - 80.0,
            "Beer-Lambert attenuation must tint glass emerald green: clear={clear_rgb:?}, tinted={tinted_rgb:?}"
        );
    }

    #[test]
    fn occlusion_map_darkens_diffuse_response() {
        let mut env = EnvironmentConfig {
            sky_mode: SkyMode::Solid,
            sky_color: [0.0, 0.0, 0.0],
            ..EnvironmentConfig::default()
        };
        env.lights.push(SceneLight::directional(
            [0.0, 0.0, -1.0],
            [1.0, 1.0, 1.0],
            3.5,
        ));
        let mut scene = Scene {
            geometries: vec![box_mesh([1.6, 1.6, 1.6])],
            textures: vec![Texture {
                width: 1,
                height: 1,
                rgba: vec![10, 10, 10, 255],
            }],
            materials: vec![Material {
                base_color: [0.95, 0.95, 0.95, 1.0],
                roughness: 0.9,
                ..Material::default()
            }],
            instances: vec![Instance {
                geometry: 0,
                material: 0,
                transform: Mat4::IDENTITY,
            }],
            environment: env,
            ..Scene::default()
        };
        let bvh = SceneBvh::build(&scene);
        let cfg = PathTraceConfig {
            width: 32,
            height: 32,
            samples_per_pixel: 4,
            max_bounces: 2,
            denoise: false,
            seed: DEFAULT_SEED,
            eye: [0.0, 0.0, 3.6],
            target: [0.0, 0.0, 0.0],
            fov_deg: 42.0,
            aperture: 0.0,
            focus_dist: 3.6,
        };
        let unocc = render_pathtraced(&scene, &bvh, &cfg).expect("unoccluded render");
        let unocc_rgb = mean_rgb_patch(&unocc.rgba, 32, 10, 22, 10, 22);
        scene.materials[0].occlusion = Some(TextureRef::default());
        scene.materials[0].occlusion_strength = 1.0;
        let occ = render_pathtraced(&scene, &bvh, &cfg).expect("occluded render");
        let occ_rgb = mean_rgb_patch(&occ.rgba, 32, 10, 22, 10, 22);
        assert!(
            occ_rgb[0] < unocc_rgb[0] * 0.45,
            "occlusion map must darken diffuse response: unocc={unocc_rgb:?}, occ={occ_rgb:?}"
        );
    }

    #[test]
    fn texture_sampler_wrap_and_filter_modes() {
        let make_sampler = |wrap: SamplerWrap, filter: SamplerFilter| TextureSampler {
            wrap_u: wrap,
            wrap_v: wrap,
            filter,
            is_hdr_rgbm: false,
            linear: false,
            mipmaps: false,
            anisotropy: 0,
        };
        let red_blue = Texture {
            width: 2,
            height: 1,
            rgba: vec![255, 0, 0, 255, 0, 0, 255, 255],
        };
        let mut sampler_scene = Scene::default();
        let lin_rep = sampler_scene.push_texture_with_sampler(
            red_blue.clone(),
            make_sampler(SamplerWrap::Repeat, SamplerFilter::Linear),
        );
        let near_rep = sampler_scene.push_texture_with_sampler(
            red_blue.clone(),
            make_sampler(SamplerWrap::Repeat, SamplerFilter::Nearest),
        );
        let near_clamp = sampler_scene.push_texture_with_sampler(
            red_blue.clone(),
            make_sampler(SamplerWrap::ClampToEdge, SamplerFilter::Nearest),
        );
        let near_mirror = sampler_scene.push_texture_with_sampler(
            red_blue,
            make_sampler(SamplerWrap::MirroredRepeat, SamplerFilter::Nearest),
        );
        let empty_bvh = SceneBvh::build(&sampler_scene);
        let ctx = RenderCtx::new(&sampler_scene, &empty_bvh);
        let tref = |idx| {
            Some(TextureRef {
                texture: idx,
                ..TextureRef::default()
            })
        };
        let lin_mid = sample_texture(&ctx, tref(lin_rep), [0.5, 0.5], false);
        assert!((lin_mid.x - 0.5).abs() < 1e-4 && (lin_mid.z - 0.5).abs() < 1e-4);
        let near_lo = sample_texture(&ctx, tref(near_rep), [0.49, 0.5], false);
        assert!(near_lo.x > 0.99 && near_lo.z < 0.01);
        let clamp_hi = sample_texture(&ctx, tref(near_clamp), [1.25, 0.5], false);
        assert!(clamp_hi.z > 0.99 && clamp_hi.x < 0.01);
        let rep_hi = sample_texture(&ctx, tref(near_rep), [1.25, 0.5], false);
        assert!(rep_hi.x > 0.99 && rep_hi.z < 0.01);
        let mir_far = sample_texture(&ctx, tref(near_mirror), [1.25, 0.5], false);
        let mir_wrap = sample_texture(&ctx, tref(near_mirror), [1.75, 0.5], false);
        assert!(mir_far.z > 0.99 && mir_wrap.x > 0.99);
    }

    #[test]
    fn specular_f0_and_anisotropic_ggx_lobe_response() {
        let mut hit = SurfaceHit {
            point: Vec3::ZERO,
            geom_n: Vec3::Y,
            shading_n: Vec3::Y,
            tangent: Vec3::X,
            bitangent: Vec3::Z,
            front_face: true,
            base_color: Vec3::ZERO,
            emissive: Vec3::ZERO,
            roughness: 0.25,
            metallic: 0.0,
            occlusion: 1.0,
            anisotropy: 0.0,
            specular_intensity: 0.0,
            specular_color: Vec3::ONE,
            attenuation_color: Vec3::ONE,
            attenuation_distance: 0.0,
            clearcoat: 0.0,
            clearcoat_roughness: 0.1,
            sheen_color: Vec3::ZERO,
            sheen_roughness: 0.5,
            transmission: 0.0,
            ior: 1.5,
            unlit: false,
            alpha: 1.0,
            alpha_cutoff: 0.0,
        };
        assert!(eval_bsdf(&hit, Vec3::Y, Vec3::Y).max_element() < 1e-6);

        hit.specular_intensity = 1.0;
        hit.specular_color = Vec3::new(1.0, 0.2, 0.1);
        let tinted_spec = eval_bsdf(&hit, Vec3::Y, Vec3::Y);
        assert!(tinted_spec.x > tinted_spec.z * 5.0);

        hit.metallic = 1.0;
        hit.base_color = Vec3::ONE;
        hit.roughness = 0.2;
        hit.anisotropy = 0.85;
        let tan_dir = Vec3::new(0.6, 0.8, 0.0).normalize();
        let perp_dir = Vec3::new(0.0, 0.8, 0.6).normalize();
        let tan_brdf = eval_bsdf(&hit, Vec3::Y, tan_dir);
        let perp_brdf = eval_bsdf(&hit, Vec3::Y, perp_dir);
        assert!(
            tan_brdf.x > perp_brdf.x * 10.0,
            "anisotropic GGX must elongate highlight along tangent: tan={tan_brdf:?}, perp={perp_brdf:?}"
        );
    }

    #[test]
    fn area_light_illumination_penumbra_gradient_one_sided_and_visible() {
        let mut scene = Scene {
            geometries: vec![plane_mesh(12.0, 12.0), box_mesh([6.0, 0.08, 6.0])],
            materials: vec![
                Material {
                    base_color: [0.9, 0.9, 0.9, 1.0],
                    roughness: 0.95,
                    double_sided: true,
                    ..Material::default()
                },
                Material {
                    base_color: [0.02, 0.02, 0.02, 1.0],
                    roughness: 0.95,
                    ..Material::default()
                },
            ],
            instances: vec![
                Instance {
                    geometry: 0,
                    material: 0,
                    transform: Mat4::IDENTITY,
                },
                // Occluder plank at y=1.5 covering x <= 0 casts soft penumbra across x in [-1.8, 0.6].
                Instance {
                    geometry: 1,
                    material: 1,
                    transform: Mat4::from_translation(Vec3::new(-3.0, 1.5, 0.0)),
                },
            ],
            environment: EnvironmentConfig {
                sky_mode: SkyMode::Solid,
                sky_color: [0.0, 0.0, 0.0],
                lights: vec![SceneLight::rect_area(
                    [0.6, 3.0, 0.0],
                    [0.0, -1.0, 0.0],
                    [1.0, 0.0, 0.0],
                    [0.0, 0.0, 1.0],
                    2.4,
                    1.2,
                    [1.0, 1.0, 1.0],
                    5.0,
                )],
                ..EnvironmentConfig::default()
            },
            ..Scene::default()
        };
        scene.validate().expect("area light scene must validate");

        let bvh = SceneBvh::build(&scene);
        let cfg = PathTraceConfig {
            width: 80,
            height: 48,
            samples_per_pixel: 32,
            max_bounces: 2,
            denoise: false,
            seed: DEFAULT_SEED,
            eye: [0.0, 0.9, 4.0],
            target: [0.0, 0.0, 0.0],
            fov_deg: 45.0,
            aperture: 0.0,
            focus_dist: 4.0,
        };
        let res = render_pathtraced(&scene, &bvh, &cfg).expect("area light render");
        let umbra = mean_rgb_patch(&res.rgba, 80, 6, 12, 21, 27);
        let pen_left = mean_rgb_patch(&res.rgba, 80, 20, 26, 21, 27);
        let pen_mid = mean_rgb_patch(&res.rgba, 80, 29, 35, 21, 27);
        let pen_right = mean_rgb_patch(&res.rgba, 80, 38, 44, 21, 27);
        let lit = mean_rgb_patch(&res.rgba, 80, 48, 54, 21, 27);
        assert!(lit[0] > 90.0 && umbra[0] < 10.0);
        assert!(
            umbra[0] + 15.0 < pen_left[0]
                && pen_left[0] + 10.0 < pen_mid[0]
                && pen_mid[0] + 10.0 < pen_right[0]
                && pen_right[0] + 10.0 < lit[0],
            "area light must form monotonic soft penumbra gradient: umbra={:.1}, left={:.1}, mid={:.1}, right={:.1}, lit={:.1}",
            umbra[0],
            pen_left[0],
            pen_mid[0],
            pen_right[0],
            lit[0]
        );

        // One-sided emission: flipping direction to +Y (away from floor) leaves floor dark.
        scene.environment.lights[0].direction = [0.0, 1.0, 0.0];
        let flipped = render_pathtraced(&scene, &bvh, &cfg).expect("flipped area light render");
        assert!(mean_rgb_patch(&flipped.rgba, 80, 48, 54, 21, 27)[0] < 2.0);

        // Primary camera ray directly sees the emitting rectangle against dark sky.
        scene.environment.lights[0].direction = [0.0, -1.0, 0.0];
        scene.instances.truncate(1);
        let vis_cfg = PathTraceConfig {
            width: 32,
            height: 32,
            samples_per_pixel: 4,
            max_bounces: 1,
            eye: [0.6, 0.5, 0.0],
            target: [0.6, 3.0, 0.0],
            fov_deg: 65.0,
            focus_dist: 2.5,
            ..cfg
        };
        let visible = render_pathtraced_scene(&scene, &vis_cfg).expect("visible area light");
        assert!(mean_rgb_patch(&visible.rgba, 32, 12, 20, 12, 20)[0] > 200.0);
        assert!(mean_rgb_patch(&visible.rgba, 32, 0, 3, 0, 3)[0] < 5.0);
    }

    fn matte_floor_scene(lights: Vec<SceneLight>) -> Scene {
        Scene {
            geometries: vec![plane_mesh(14.0, 14.0)],
            materials: vec![Material {
                base_color: [0.9, 0.9, 0.9, 1.0],
                roughness: 0.92,
                double_sided: true,
                ..Material::default()
            }],
            instances: vec![Instance {
                geometry: 0,
                material: 0,
                transform: Mat4::IDENTITY,
            }],
            environment: EnvironmentConfig {
                sky_mode: SkyMode::Solid,
                sky_color: [0.0, 0.0, 0.0],
                lights,
                ..EnvironmentConfig::default()
            },
            ..Scene::default()
        }
    }

    #[test]
    fn stochastic_nee_32_and_128_lights_converge_in_o1_rays() {
        let mut lights = Vec::with_capacity(MAX_SCENE_LIGHTS);
        for idx in 0..32_u32 {
            let side = if idx < 16 { -1.0_f32 } else { 1.0_f32 };
            let local = u32_to_f32(idx % 16);
            let x = side * (1.2 + (local % 4.0) * 0.45);
            let z = ((local / 4.0).floor() - 1.5) * 0.9;
            let color = if idx < 16 {
                [1.0, 0.12, 0.08]
            } else {
                [0.08, 0.2, 1.0]
            };
            lights.push(match idx % 4 {
                0 => SceneLight::rect_area(
                    [x, 2.2, z],
                    [0.0, -1.0, 0.0],
                    [1.0, 0.0, 0.0],
                    [0.0, 0.0, 1.0],
                    0.6,
                    0.6,
                    color,
                    4.0,
                ),
                1 => SceneLight::spot([x, 2.4, z], [0.0, -1.0, 0.0], color, 3.5, 8.0, 0.4, 0.9),
                _ => SceneLight::point([x, 1.8, z], color, 2.5, 6.0),
            });
        }
        let mut scene = matte_floor_scene(lights);
        scene.validate().expect("32-light scene must validate");

        let bvh = SceneBvh::build(&scene);
        let cfg32 = PathTraceConfig {
            width: 48,
            height: 32,
            samples_per_pixel: 16,
            max_bounces: 1,
            denoise: true,
            seed: DEFAULT_SEED,
            eye: [0.0, 2.4, 5.2],
            target: [0.0, 0.0, 0.0],
            fov_deg: 46.0,
            aperture: 0.0,
            focus_dist: 5.2,
        };
        let res32 = render_pathtraced(&scene, &bvh, &cfg32).expect("32-light render");
        let max_o1_32 = u64::from(cfg32.width)
            * u64::from(cfg32.height)
            * u64::from(cfg32.samples_per_pixel)
            * 5;
        assert!(res32.rays_traced <= max_o1_32);
        let left_rgb = mean_rgb_patch(&res32.rgba, 48, 8, 18, 14, 24);
        let right_rgb = mean_rgb_patch(&res32.rgba, 48, 30, 40, 14, 24);
        assert!(
            left_rgb[0] > left_rgb[2] + 30.0 && right_rgb[2] > right_rgb[0] + 30.0,
            "32-light scene must resolve red left and blue right lighting: left={left_rgb:?}, right={right_rgb:?}"
        );

        while scene.environment.lights.len() < MAX_SCENE_LIGHTS {
            let idx = u32::try_from(scene.environment.lights.len()).unwrap_or(0);
            let (s, c) = (u32_to_f32(idx) * 0.41).sin_cos();
            scene.environment.lights.push(SceneLight::point(
                [c * 3.0, 1.8, s * 3.0],
                [1.0, 0.9, 0.8],
                0.8,
                7.0,
            ));
        }
        scene.validate().expect("128-light scene must validate");
        let cfg128 = PathTraceConfig {
            width: 32,
            height: 24,
            samples_per_pixel: 8,
            max_bounces: 1,
            denoise: false,
            ..cfg32
        };
        let res128 = render_pathtraced(&scene, &bvh, &cfg128).expect("128-light render");
        let max_o1_128 = u64::from(cfg128.width)
            * u64::from(cfg128.height)
            * u64::from(cfg128.samples_per_pixel)
            * 5;
        assert!(res128.rays_traced <= max_o1_128);
    }

    #[test]
    fn stochastic_nee_16_lights_matches_exact_single_light_unbiased() {
        let mut scene = matte_floor_scene(vec![SceneLight::point(
            [0.0, 2.0, 0.0],
            [1.0, 1.0, 1.0],
            16.0,
            10.0,
        )]);
        let bvh = SceneBvh::build(&scene);
        let cfg = PathTraceConfig {
            width: 32,
            height: 24,
            samples_per_pixel: 16,
            max_bounces: 1,
            denoise: false,
            seed: DEFAULT_SEED,
            eye: [0.0, 2.4, 5.2],
            target: [0.0, 0.0, 0.0],
            fov_deg: 46.0,
            aperture: 0.0,
            focus_dist: 5.2,
        };
        let single_res = render_pathtraced(&scene, &bvh, &cfg).expect("single light reference");
        let single_mid = mean_rgb_patch(&single_res.rgba, 32, 10, 22, 10, 18);

        scene.environment.lights =
            vec![SceneLight::point([0.0, 2.0, 0.0], [1.0, 1.0, 1.0], 1.0, 10.0); 16];
        let multi_res = render_pathtraced(&scene, &bvh, &cfg).expect("16-light stochastic");
        let multi_mid = mean_rgb_patch(&multi_res.rgba, 32, 10, 22, 10, 18);
        assert!(
            (multi_mid[0] - single_mid[0]).abs() < 8.0,
            "stochastic NEE must stay unbiased vs exact single light: single={single_mid:?}, multi={multi_mid:?}"
        );
    }

    #[test]
    fn morph_targets_deform_positions_identically_in_pathtrace() {
        let red_mat = Material {
            base_color: [0.92, 0.1, 0.08, 1.0],
            roughness: 0.85,
            ..Material::default()
        };
        let mut env = EnvironmentConfig {
            sky_mode: SkyMode::Solid,
            sky_color: [0.05, 0.2, 0.95],
            ..EnvironmentConfig::default()
        };
        env.lights.push(SceneLight::directional(
            [-0.2, -0.3, -0.95],
            [1.0, 1.0, 1.0],
            3.2,
        ));
        let base_box = box_mesh([1.2, 1.2, 1.2]);
        let vcount = base_box.vertices.len();
        let mut morphed_scene = Scene {
            geometries: vec![base_box.clone()],
            materials: vec![red_mat.clone()],
            instances: vec![Instance {
                geometry: 0,
                material: 0,
                transform: Mat4::from_translation(Vec3::new(-2.4, 0.0, 0.0)),
            }],
            environment: env.clone(),
            ..Scene::default()
        };
        morphed_scene
            .set_morph_targets(
                0,
                MorphTargetData {
                    target_count: 1,
                    position_deltas: std::sync::Arc::new(vec![[2.4, 0.0, 0.0]; vcount]),
                    normal_deltas: std::sync::Arc::new(Vec::new()),
                    weights: vec![0.0],
                },
            )
            .expect("attach morph targets");
        let stale_bvh = SceneBvh::build(&morphed_scene);

        let cfg = PathTraceConfig {
            width: 32,
            height: 32,
            samples_per_pixel: 4,
            max_bounces: 2,
            denoise: false,
            seed: DEFAULT_SEED,
            eye: [0.0, 0.0, 4.0],
            target: [0.0, 0.0, 0.0],
            fov_deg: 40.0,
            aperture: 0.0,
            focus_dist: 4.0,
        };
        let unmorphed =
            render_pathtraced(&morphed_scene, &stale_bvh, &cfg).expect("unmorphed render");
        let unmorphed_mid = mean_rgb_patch(&unmorphed.rgba, 32, 12, 20, 12, 20);
        assert!(unmorphed_mid[2] > unmorphed_mid[0] + 80.0);

        morphed_scene
            .set_morph_weights(0, &[1.0])
            .expect("set morph weight");
        let via_stale_bvh =
            render_pathtraced(&morphed_scene, &stale_bvh, &cfg).expect("morphed via stale BVH");
        let via_scene =
            render_pathtraced_scene(&morphed_scene, &cfg).expect("morphed via scene wrapper");

        let mut manual_box = base_box;
        for v in &mut manual_box.vertices {
            v.position[0] += 2.4;
        }
        let manual_scene = Scene {
            geometries: vec![manual_box],
            materials: vec![red_mat],
            instances: vec![Instance {
                geometry: 0,
                material: 0,
                transform: Mat4::from_translation(Vec3::new(-2.4, 0.0, 0.0)),
            }],
            environment: env,
            ..Scene::default()
        };
        let manual_ref =
            render_pathtraced_scene(&manual_scene, &cfg).expect("manual reference render");

        let morphed_mid = mean_rgb_patch(&via_stale_bvh.rgba, 32, 12, 20, 12, 20);
        assert!(morphed_mid[0] > morphed_mid[2] + 80.0);
        assert_eq!(via_stale_bvh.rgba, manual_ref.rgba);
        assert_eq!(via_scene.rgba, manual_ref.rgba);
        assert!(
            PathTraceConfig::framed_for_scene(&morphed_scene, 32, 32, 2).target[0].abs() < 1e-4
        );
    }

    fn front_xy_quad(normal: [f32; 3]) -> Geometry {
        let mk = |position, uv| Vertex {
            position,
            normal,
            uv,
            color: [1.0; 4],
        };
        Geometry {
            vertices: vec![
                mk([-1.0, -1.0, 0.0], [0.0, 0.0]),
                mk([1.0, -1.0, 0.0], [1.0, 0.0]),
                mk([1.0, 1.0, 0.0], [1.0, 1.0]),
                mk([-1.0, 1.0, 0.0], [0.0, 1.0]),
            ],
            indices: vec![0, 1, 2, 0, 2, 3],
        }
    }

    #[test]
    fn morph_targets_deform_normals_identically_in_pathtrace() {
        let white_mat = Material {
            base_color: [0.9, 0.9, 0.9, 1.0],
            roughness: 0.95,
            ..Material::default()
        };
        let side_env = EnvironmentConfig {
            sky_mode: SkyMode::Solid,
            sky_color: [0.0, 0.0, 0.0],
            lights: vec![SceneLight::directional(
                [-0.95, 0.0, -0.312],
                [1.0, 1.0, 1.0],
                4.0,
            )],
            ..EnvironmentConfig::default()
        };
        let mut normal_scene = Scene {
            geometries: vec![front_xy_quad([0.0, 0.0, 1.0])],
            materials: vec![white_mat.clone()],
            instances: vec![Instance {
                geometry: 0,
                material: 0,
                transform: Mat4::IDENTITY,
            }],
            environment: side_env.clone(),
            ..Scene::default()
        };
        normal_scene
            .set_morph_targets(
                0,
                MorphTargetData {
                    target_count: 1,
                    position_deltas: std::sync::Arc::new(vec![[0.0; 3]; 4]),
                    normal_deltas: std::sync::Arc::new(vec![[1.2, 0.0, 0.0]; 4]),
                    weights: vec![0.0],
                },
            )
            .expect("attach normal morph");
        let cfg = PathTraceConfig {
            width: 32,
            height: 32,
            samples_per_pixel: 4,
            max_bounces: 2,
            denoise: false,
            seed: DEFAULT_SEED,
            eye: [0.0, 0.0, 4.0],
            target: [0.0, 0.0, 0.0],
            fov_deg: 40.0,
            aperture: 0.0,
            focus_dist: 4.0,
        };
        let base_quad = render_pathtraced_scene(&normal_scene, &cfg).expect("base normal quad");
        normal_scene
            .set_morph_weights(0, &[1.0])
            .expect("enable normal morph");
        let morphed_quad =
            render_pathtraced_scene(&normal_scene, &cfg).expect("morphed normal quad");

        let tilted = Vec3::new(1.2, 0.0, 1.0).normalize().to_array();
        let manual_normal_scene = Scene {
            geometries: vec![front_xy_quad(tilted)],
            materials: vec![white_mat],
            instances: vec![Instance {
                geometry: 0,
                material: 0,
                transform: Mat4::IDENTITY,
            }],
            environment: side_env,
            ..Scene::default()
        };
        let manual_ref =
            render_pathtraced_scene(&manual_normal_scene, &cfg).expect("manual normal ref");

        let base_luma = mean_rgb_patch(&base_quad.rgba, 32, 10, 22, 10, 22)[0];
        let morphed_luma = mean_rgb_patch(&morphed_quad.rgba, 32, 10, 22, 10, 22)[0];
        assert!(
            morphed_luma > base_luma + 35.0,
            "tilting normals toward +X light must brighten quad: base={base_luma:.1}, morphed={morphed_luma:.1}"
        );
        assert_eq!(morphed_quad.rgba, manual_ref.rgba);
    }
}
