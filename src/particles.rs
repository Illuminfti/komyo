//! Deterministic structure-of-arrays (`SoA`) particle simulation.
//!
//! Pre-allocates all particle storage at construction so `step`,
//! `write_instances`, `write_billboard_geometry`, and `write_instance_matrices`
//! perform zero per-frame heap allocations when given reusable output buffers.

use bytemuck::{Pod, Zeroable};
use glam::{Mat4, Vec3, Vec4};
#[cfg(feature = "serde-wire")]
use serde::{Deserialize, Serialize};
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
use std::arch::wasm32::{
    f32x4, f32x4_abs, f32x4_add, f32x4_div, f32x4_extract_lane, f32x4_ge, f32x4_lt, f32x4_mul,
    f32x4_nearest, f32x4_pmax, f32x4_pmin, f32x4_splat, f32x4_sqrt, f32x4_sub, u32x4_extract_lane,
    u32x4_splat, v128, v128_and, v128_bitselect, v128_or,
};

use crate::Vertex;

const MAX_PARTICLES_LIMIT: usize = 1_000_000;
const TURBULENCE_FREQ: f32 = 0.22;
const TURBULENCE_TIME_RATE: f32 = 0.35;
const IEEE_ROUND_MAGIC: f32 = 12_582_912.0; // 1.5 * 2^23: rounds |x| < 2^22 to nearest int in 2 FPU ops.
const ATTRACTOR_SOFTENING: f32 = 0.0625; // 0.25^2 softening radius to avoid center singularities.

/// Compact 32-byte GPU instanced billboard payload (`pos_size = [x, y, z, size]`, `color = [r, g, b, a]`).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct ParticleInstance {
    pub pos_size: [f32; 4],
    pub color: [f32; 4],
}

/// Serializable configuration for a deterministic [`ParticleSystem`].
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde-wire", derive(Serialize, Deserialize))]
#[cfg_attr(feature = "serde-wire", serde(default))]
pub struct ParticleEmitterConfig {
    pub origin: [f32; 3],
    pub spread: [f32; 3],
    pub velocity: [f32; 3],
    pub velocity_jitter: [f32; 3],
    pub gravity: [f32; 3],
    pub drag: f32,
    pub turbulence: f32,
    pub rate: f32,
    /// Minimum and maximum particle lifetime in seconds (`[min, max]`).
    pub lifetime: [f32; 2],
    /// Start and end particle size interpolated across normalized age (`[start, end]`).
    pub size: [f32; 2],
    pub color_start: [f32; 4],
    pub color_end: [f32; 4],
    pub max_particles: usize,
    pub seed: u64,
    pub additive: bool,
    /// Optional horizontal bounce plane height; when `Some(y)`, particles rebound with `restitution`.
    pub floor_y: Option<f32>,
    /// Floor bounce coefficient of restitution in `0.0..=1.0`.
    pub restitution: f32,
    /// World-space radial attractor/repulsor anchor position.
    pub attractor_pos: [f32; 3],
    /// Radial acceleration strength: positive pulls toward `attractor_pos`, negative repels.
    pub attractor_strength: f32,
}

impl Default for ParticleEmitterConfig {
    fn default() -> Self {
        Self {
            origin: [0.0, 0.0, 0.0],
            spread: [0.25, 0.25, 0.25],
            velocity: [0.0, 2.0, 0.0],
            velocity_jitter: [0.8, 0.5, 0.8],
            gravity: [0.0, -4.5, 0.0],
            drag: 0.25,
            turbulence: 0.5,
            rate: 200.0,
            lifetime: [0.8, 1.8],
            size: [0.12, 0.02],
            color_start: [1.0, 0.85, 0.45, 1.0],
            color_end: [1.0, 0.2, 0.05, 0.0],
            max_particles: 2048,
            seed: 1,
            additive: true,
            floor_y: None,
            restitution: 0.55,
            attractor_pos: [0.0; 3],
            attractor_strength: 0.0,
        }
    }
}

impl ParticleEmitterConfig {
    /// Validate finite ranges, non-negative bounds, and particle capacity limits.
    ///
    /// # Errors
    /// Returns a descriptive error string when any parameter is non-finite,
    /// negative where non-negative is required, or out of bounds.
    pub fn validate(&self) -> Result<(), String> {
        let all_finite = self
            .origin
            .iter()
            .chain(&self.spread)
            .chain(&self.velocity)
            .chain(&self.velocity_jitter)
            .chain(&self.gravity)
            .chain(&self.lifetime)
            .chain(&self.size)
            .chain(&self.color_start)
            .chain(&self.color_end)
            .chain(&self.attractor_pos)
            .all(|val| val.is_finite())
            && self.drag.is_finite()
            && self.turbulence.is_finite()
            && self.rate.is_finite()
            && self.floor_y.is_none_or(f32::is_finite)
            && self.restitution.is_finite()
            && self.attractor_strength.is_finite();
        if !all_finite {
            return Err("particle config contains non-finite values".to_owned());
        }
        if self.spread.iter().any(|&val| val < 0.0) {
            return Err("particle spread must be non-negative".to_owned());
        }
        if self.velocity_jitter.iter().any(|&val| val < 0.0) {
            return Err("particle velocity_jitter must be non-negative".to_owned());
        }
        if self.drag < 0.0 || self.turbulence < 0.0 || self.rate < 0.0 {
            return Err("particle drag, turbulence, and rate must be non-negative".to_owned());
        }
        if self.lifetime[0] <= 0.0 || self.lifetime[1] < self.lifetime[0] {
            return Err("particle lifetime requires 0 < min <= max".to_owned());
        }
        if self.size[0] < 0.0 || self.size[1] < 0.0 {
            return Err("particle size must be non-negative".to_owned());
        }
        if !(0.0..=1.0).contains(&self.restitution) {
            return Err("particle restitution must be in 0.0..=1.0".to_owned());
        }
        if self.max_particles == 0 || self.max_particles > MAX_PARTICLES_LIMIT {
            return Err(format!(
                "particle max_particles must be in 1..={MAX_PARTICLES_LIMIT}"
            ));
        }
        Ok(())
    }
}

/// Deterministic `SoA` CPU particle system with zero per-frame allocations.
#[derive(Debug, Clone)]
pub struct ParticleSystem {
    config: ParticleEmitterConfig,
    pos_x: Vec<f32>,
    pos_y: Vec<f32>,
    pos_z: Vec<f32>,
    vel_x: Vec<f32>,
    vel_y: Vec<f32>,
    vel_z: Vec<f32>,
    ages: Vec<f32>,
    lifetimes: Vec<f32>,
    inv_lifetimes: Vec<f32>,
    phases: Vec<f32>,
    rng_state: u64,
    spawn_accum: f32,
    elapsed: f32,
}

#[inline]
fn splitmix64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
    let mut mixed = *state;
    mixed = (mixed ^ (mixed >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    mixed = (mixed ^ (mixed >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    mixed ^ (mixed >> 31)
}

#[inline]
#[allow(clippy::cast_possible_truncation, clippy::cast_precision_loss)]
fn next_unit(state: &mut u64) -> f32 {
    // Top 24 bits map uniformly into IEEE-754 f32 [0.0, 1.0).
    ((splitmix64(state) >> 40) as u32) as f32 * (1.0 / 16_777_216.0)
}

#[inline]
fn next_signed(state: &mut u64) -> f32 {
    next_unit(state) * 2.0 - 1.0
}

/// Branchless, zero-libm C1-smooth periodic sine approximation taking turns (`1.0` = `2 * pi`).
/// Uses IEEE-754 magic-bias rounding (`add` + `sub`, zero branches, zero int casts) so LLVM
/// auto-vectorizes across 4/8 SIMD lanes while staying finite for every finite `f32`.
#[inline]
fn fast_sin_turns(turns: f32) -> f32 {
    let nearest = (turns + IEEE_ROUND_MAGIC) - IEEE_ROUND_MAGIC;
    let wrapped = turns - nearest;
    let quad = 8.0 * wrapped * (1.0 - 2.0 * wrapped.abs());
    quad * (0.775 + 0.225 * quad.abs())
}

#[inline]
fn lerp_f32(start: f32, end: f32, frac: f32) -> f32 {
    start + (end - start) * frac
}

#[derive(Clone, Copy)]
struct StepParams {
    dt: f32,
    gx: f32,
    gy: f32,
    gz: f32,
    drag_scale: f32,
    turb_dt: f32,
    t0: f32,
    t1: f32,
    t2: f32,
    attr_x: f32,
    attr_y: f32,
    attr_z: f32,
    attr_dt: f32,
    floor_y: f32,
    neg_restitution: f32,
}

struct ParticleSlices<'a> {
    pos_x: &'a mut [f32],
    pos_y: &'a mut [f32],
    pos_z: &'a mut [f32],
    vel_x: &'a mut [f32],
    vel_y: &'a mut [f32],
    vel_z: &'a mut [f32],
    phases: &'a [f32],
}

fn integrate_scalar<const TURB: bool, const ATTR: bool, const FLOOR: bool>(
    bufs: &mut ParticleSlices<'_>,
    params: StepParams,
) {
    let len = bufs.pos_x.len();
    let pos_x = &mut bufs.pos_x[..len];
    let pos_y = &mut bufs.pos_y[..len];
    let pos_z = &mut bufs.pos_z[..len];
    let vel_x = &mut bufs.vel_x[..len];
    let vel_y = &mut bufs.vel_y[..len];
    let vel_z = &mut bufs.vel_z[..len];
    let phases = &bufs.phases[..len];

    for i in 0..len {
        let px = pos_x[i];
        let py = pos_y[i];
        let pz = pos_z[i];
        let mut vx = vel_x[i] + params.gx;
        let mut vy = vel_y[i] + params.gy;
        let mut vz = vel_z[i] + params.gz;

        if TURB {
            let phase = phases[i];
            let sx = fast_sin_turns(px * TURBULENCE_FREQ + phase + params.t2);
            let sy = fast_sin_turns(py * TURBULENCE_FREQ + phase * 1.31 + params.t0);
            let sz = fast_sin_turns(pz * TURBULENCE_FREQ + phase * 0.73 + params.t1);
            vx += (sy - sz * 0.7) * params.turb_dt;
            vy += (sz - sx * 0.7) * params.turb_dt;
            vz += (sx - sy * 0.7) * params.turb_dt;
        }

        if ATTR {
            let dx = params.attr_x - px;
            let dy = params.attr_y - py;
            let dz = params.attr_z - pz;
            let dist_sq = dx * dx + dy * dy + dz * dz;
            let scale = params.attr_dt / (dist_sq + ATTRACTOR_SOFTENING).sqrt();
            vx += dx * scale;
            vy += dy * scale;
            vz += dz * scale;
        }

        vx *= params.drag_scale;
        vy *= params.drag_scale;
        vz *= params.drag_scale;

        let nx = px + vx * params.dt;
        let mut ny = py + vy * params.dt;
        let nz = pz + vz * params.dt;

        if FLOOR && ny < params.floor_y {
            ny = params.floor_y;
            if vy < 0.0 {
                vy *= params.neg_restitution;
            }
        }

        vel_x[i] = vx;
        vel_y[i] = vy;
        vel_z[i] = vz;
        pos_x[i] = nx;
        pos_y[i] = ny;
        pos_z[i] = nz;
    }
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[inline]
fn load_f32x4(chunk: &[f32; 4]) -> v128 {
    f32x4(chunk[0], chunk[1], chunk[2], chunk[3])
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[inline]
fn store_f32x4(v: v128, dst: &mut [f32; 4]) {
    dst[0] = f32x4_extract_lane::<0>(v);
    dst[1] = f32x4_extract_lane::<1>(v);
    dst[2] = f32x4_extract_lane::<2>(v);
    dst[3] = f32x4_extract_lane::<3>(v);
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[inline]
fn simd_fast_sin_turns(turns: v128) -> v128 {
    let wrapped = f32x4_sub(turns, f32x4_nearest(turns));
    let one = f32x4_splat(1.0);
    let two = f32x4_splat(2.0);
    let eight = f32x4_splat(8.0);
    let c0 = f32x4_splat(0.775);
    let c1 = f32x4_splat(0.225);
    let quad = f32x4_mul(
        f32x4_mul(eight, wrapped),
        f32x4_sub(one, f32x4_mul(two, f32x4_abs(wrapped))),
    );
    f32x4_mul(quad, f32x4_add(c0, f32x4_mul(c1, f32x4_abs(quad))))
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[inline]
fn simd_curl_force(
    px: v128,
    py: v128,
    pz: v128,
    phase: v128,
    times: [v128; 3],
) -> (v128, v128, v128) {
    let freq = f32x4_splat(TURBULENCE_FREQ);
    let sx = simd_fast_sin_turns(f32x4_add(f32x4_add(f32x4_mul(px, freq), phase), times[2]));
    let sy = simd_fast_sin_turns(f32x4_add(
        f32x4_add(f32x4_mul(py, freq), f32x4_mul(phase, f32x4_splat(1.31))),
        times[0],
    ));
    let sz = simd_fast_sin_turns(f32x4_add(
        f32x4_add(f32x4_mul(pz, freq), f32x4_mul(phase, f32x4_splat(0.73))),
        times[1],
    ));
    let k = f32x4_splat(0.7);
    (
        f32x4_sub(sy, f32x4_mul(sz, k)),
        f32x4_sub(sz, f32x4_mul(sx, k)),
        f32x4_sub(sx, f32x4_mul(sy, k)),
    )
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[inline]
fn simd_attractor_delta(
    px: v128,
    py: v128,
    pz: v128,
    attr_pos: [v128; 3],
    attr_dt: v128,
) -> (v128, v128, v128) {
    let dx = f32x4_sub(attr_pos[0], px);
    let dy = f32x4_sub(attr_pos[1], py);
    let dz = f32x4_sub(attr_pos[2], pz);
    let dist_sq = f32x4_add(
        f32x4_add(f32x4_mul(dx, dx), f32x4_mul(dy, dy)),
        f32x4_mul(dz, dz),
    );
    let inv_r = f32x4_div(
        attr_dt,
        f32x4_sqrt(f32x4_add(dist_sq, f32x4_splat(ATTRACTOR_SOFTENING))),
    );
    (
        f32x4_mul(dx, inv_r),
        f32x4_mul(dy, inv_r),
        f32x4_mul(dz, inv_r),
    )
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
struct SimdStepConsts {
    dt: v128,
    gravity: [v128; 3],
    drag: v128,
    turb_dt: v128,
    times: [v128; 3],
    attr_pos: [v128; 3],
    attr_dt: v128,
    floor_y: v128,
    neg_rest: v128,
    zero: v128,
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
impl SimdStepConsts {
    #[inline]
    fn from_params(p: StepParams) -> Self {
        Self {
            dt: f32x4_splat(p.dt),
            gravity: [f32x4_splat(p.gx), f32x4_splat(p.gy), f32x4_splat(p.gz)],
            drag: f32x4_splat(p.drag_scale),
            turb_dt: f32x4_splat(p.turb_dt),
            times: [f32x4_splat(p.t0), f32x4_splat(p.t1), f32x4_splat(p.t2)],
            attr_pos: [
                f32x4_splat(p.attr_x),
                f32x4_splat(p.attr_y),
                f32x4_splat(p.attr_z),
            ],
            attr_dt: f32x4_splat(p.attr_dt),
            floor_y: f32x4_splat(p.floor_y),
            neg_rest: f32x4_splat(p.neg_restitution),
            zero: f32x4_splat(0.0),
        }
    }
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
fn integrate_simd<const TURB: bool, const ATTR: bool, const FLOOR: bool>(
    bufs: &mut ParticleSlices<'_>,
    params: StepParams,
) {
    let (px_chunks, px_rem) = bufs.pos_x.as_chunks_mut::<4>();
    let (py_chunks, py_rem) = bufs.pos_y.as_chunks_mut::<4>();
    let (pz_chunks, pz_rem) = bufs.pos_z.as_chunks_mut::<4>();
    let (vx_chunks, vx_rem) = bufs.vel_x.as_chunks_mut::<4>();
    let (vy_chunks, vy_rem) = bufs.vel_y.as_chunks_mut::<4>();
    let (vz_chunks, vz_rem) = bufs.vel_z.as_chunks_mut::<4>();
    let (ph_chunks, ph_rem) = bufs.phases.as_chunks::<4>();

    let chunks = px_chunks.len();
    let py_chunks = &mut py_chunks[..chunks];
    let pz_chunks = &mut pz_chunks[..chunks];
    let vx_chunks = &mut vx_chunks[..chunks];
    let vy_chunks = &mut vy_chunks[..chunks];
    let vz_chunks = &mut vz_chunks[..chunks];
    let ph_chunks = &ph_chunks[..chunks];
    let k = SimdStepConsts::from_params(params);

    for c in 0..chunks {
        let px = load_f32x4(&px_chunks[c]);
        let py = load_f32x4(&py_chunks[c]);
        let pz = load_f32x4(&pz_chunks[c]);
        let mut vx = f32x4_add(load_f32x4(&vx_chunks[c]), k.gravity[0]);
        let mut vy = f32x4_add(load_f32x4(&vy_chunks[c]), k.gravity[1]);
        let mut vz = f32x4_add(load_f32x4(&vz_chunks[c]), k.gravity[2]);

        if TURB {
            let phase = load_f32x4(&ph_chunks[c]);
            let (fx, fy, fz) = simd_curl_force(px, py, pz, phase, k.times);
            vx = f32x4_add(vx, f32x4_mul(fx, k.turb_dt));
            vy = f32x4_add(vy, f32x4_mul(fy, k.turb_dt));
            vz = f32x4_add(vz, f32x4_mul(fz, k.turb_dt));
        }

        if ATTR {
            let (ax, ay, az) = simd_attractor_delta(px, py, pz, k.attr_pos, k.attr_dt);
            vx = f32x4_add(vx, ax);
            vy = f32x4_add(vy, ay);
            vz = f32x4_add(vz, az);
        }

        vx = f32x4_mul(vx, k.drag);
        vy = f32x4_mul(vy, k.drag);
        vz = f32x4_mul(vz, k.drag);

        let next_px = f32x4_add(px, f32x4_mul(vx, k.dt));
        let mut next_py = f32x4_add(py, f32x4_mul(vy, k.dt));
        let next_pz = f32x4_add(pz, f32x4_mul(vz, k.dt));

        if FLOOR {
            let below = f32x4_lt(next_py, k.floor_y);
            let moving_down = f32x4_lt(vy, k.zero);
            let bounce_mask = v128_and(below, moving_down);
            next_py = v128_bitselect(k.floor_y, next_py, below);
            vy = v128_bitselect(f32x4_mul(vy, k.neg_rest), vy, bounce_mask);
        }

        store_f32x4(vx, &mut vx_chunks[c]);
        store_f32x4(vy, &mut vy_chunks[c]);
        store_f32x4(vz, &mut vz_chunks[c]);
        store_f32x4(next_px, &mut px_chunks[c]);
        store_f32x4(next_py, &mut py_chunks[c]);
        store_f32x4(next_pz, &mut pz_chunks[c]);
    }

    if !px_rem.is_empty() {
        let mut tail = ParticleSlices {
            pos_x: px_rem,
            pos_y: py_rem,
            pos_z: pz_rem,
            vel_x: vx_rem,
            vel_y: vy_rem,
            vel_z: vz_rem,
            phases: ph_rem,
        };
        integrate_scalar::<TURB, ATTR, FLOOR>(&mut tail, params);
    }
}

#[inline]
fn integrate_particles<const TURB: bool, const ATTR: bool, const FLOOR: bool>(
    bufs: &mut ParticleSlices<'_>,
    params: StepParams,
) {
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    integrate_simd::<TURB, ATTR, FLOOR>(bufs, params);
    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
    integrate_scalar::<TURB, ATTR, FLOOR>(bufs, params);
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
fn advance_ages(ages: &mut [f32], lifetimes: &[f32], dt: f32) -> bool {
    let (age_chunks, age_rem) = ages.as_chunks_mut::<4>();
    let (life_chunks, life_rem) = lifetimes.as_chunks::<4>();
    let chunks = age_chunks.len();
    let life_chunks = &life_chunks[..chunks];
    let dt_v = f32x4_splat(dt);
    let mut dead_mask = u32x4_splat(0);
    for c in 0..chunks {
        let next_age = f32x4_add(load_f32x4(&age_chunks[c]), dt_v);
        store_f32x4(next_age, &mut age_chunks[c]);
        dead_mask = v128_or(dead_mask, f32x4_ge(next_age, load_f32x4(&life_chunks[c])));
    }
    let mut any_dead = (u32x4_extract_lane::<0>(dead_mask)
        | u32x4_extract_lane::<1>(dead_mask)
        | u32x4_extract_lane::<2>(dead_mask)
        | u32x4_extract_lane::<3>(dead_mask))
        != 0;
    for (age, &life) in age_rem.iter_mut().zip(life_rem) {
        *age += dt;
        any_dead |= *age >= life;
    }
    any_dead
}

#[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
fn advance_ages(ages: &mut [f32], lifetimes: &[f32], dt: f32) -> bool {
    let mut any_dead = false;
    for (age, &life) in ages.iter_mut().zip(lifetimes) {
        *age += dt;
        any_dead |= *age >= life;
    }
    any_dead
}

impl ParticleSystem {
    /// Construct a particle system with all `SoA` buffers pre-allocated up front.
    ///
    /// # Errors
    /// Fails if [`ParticleEmitterConfig::validate`] rejects `config`.
    pub fn new(config: ParticleEmitterConfig) -> Result<Self, String> {
        config.validate()?;
        let cap = config.max_particles;
        let rng_state = config.seed;
        Ok(Self {
            config,
            pos_x: Vec::with_capacity(cap),
            pos_y: Vec::with_capacity(cap),
            pos_z: Vec::with_capacity(cap),
            vel_x: Vec::with_capacity(cap),
            vel_y: Vec::with_capacity(cap),
            vel_z: Vec::with_capacity(cap),
            ages: Vec::with_capacity(cap),
            lifetimes: Vec::with_capacity(cap),
            inv_lifetimes: Vec::with_capacity(cap),
            phases: Vec::with_capacity(cap),
            rng_state,
            spawn_accum: 0.0,
            elapsed: 0.0,
        })
    }

    /// Return the active emitter configuration.
    #[must_use]
    pub fn config(&self) -> &ParticleEmitterConfig {
        &self.config
    }

    /// Return the current number of live particles.
    #[must_use]
    pub fn active_count(&self) -> usize {
        self.pos_x.len()
    }

    /// Return the configured maximum live particle capacity.
    #[must_use]
    pub fn max_particles(&self) -> usize {
        self.config.max_particles
    }

    /// Remove all live particles and reset the fractional spawn accumulator.
    pub fn clear(&mut self) {
        self.pos_x.clear();
        self.pos_y.clear();
        self.pos_z.clear();
        self.vel_x.clear();
        self.vel_y.clear();
        self.vel_z.clear();
        self.ages.clear();
        self.lifetimes.clear();
        self.inv_lifetimes.clear();
        self.phases.clear();
        self.spawn_accum = 0.0;
    }

    /// Replace the emitter configuration without reallocating unless capacity grows.
    ///
    /// # Errors
    /// Leaves the system unchanged if `config.validate()` fails.
    pub fn set_config(&mut self, config: ParticleEmitterConfig) -> Result<(), String> {
        config.validate()?;
        if config.max_particles > self.pos_x.capacity() {
            let extra = config.max_particles - self.pos_x.len();
            self.pos_x.reserve(extra);
            self.pos_y.reserve(extra);
            self.pos_z.reserve(extra);
            self.vel_x.reserve(extra);
            self.vel_y.reserve(extra);
            self.vel_z.reserve(extra);
            self.ages.reserve(extra);
            self.lifetimes.reserve(extra);
            self.inv_lifetimes.reserve(extra);
            self.phases.reserve(extra);
        } else if self.pos_x.len() > config.max_particles {
            let cap = config.max_particles;
            self.pos_x.truncate(cap);
            self.pos_y.truncate(cap);
            self.pos_z.truncate(cap);
            self.vel_x.truncate(cap);
            self.vel_y.truncate(cap);
            self.vel_z.truncate(cap);
            self.ages.truncate(cap);
            self.lifetimes.truncate(cap);
            self.inv_lifetimes.truncate(cap);
            self.phases.truncate(cap);
        }
        self.config = config;
        Ok(())
    }

    /// Immediately spawn up to `count` particles without exceeding `max_particles`.
    pub fn burst(&mut self, count: usize) {
        let cap_left = self.config.max_particles.saturating_sub(self.pos_x.len());
        self.spawn_many(count.min(cap_left));
    }

    fn spawn_many(&mut self, count: usize) {
        if count == 0 {
            return;
        }
        let origin = self.config.origin;
        let spread = self.config.spread;
        let base_vel = self.config.velocity;
        let vel_jitter = self.config.velocity_jitter;
        let min_life = self.config.lifetime[0];
        let life_span = self.config.lifetime[1] - min_life;
        let floor_y = self.config.floor_y;

        for _ in 0..count {
            self.pos_x
                .push(origin[0] + next_signed(&mut self.rng_state) * spread[0]);
            let spawn_y = origin[1] + next_signed(&mut self.rng_state) * spread[1];
            self.pos_y
                .push(floor_y.map_or(spawn_y, |fy| spawn_y.max(fy)));
            self.pos_z
                .push(origin[2] + next_signed(&mut self.rng_state) * spread[2]);
            self.vel_x
                .push(base_vel[0] + next_signed(&mut self.rng_state) * vel_jitter[0]);
            self.vel_y
                .push(base_vel[1] + next_signed(&mut self.rng_state) * vel_jitter[1]);
            self.vel_z
                .push(base_vel[2] + next_signed(&mut self.rng_state) * vel_jitter[2]);
            let life = min_life + next_unit(&mut self.rng_state) * life_span;
            #[allow(clippy::cast_possible_truncation, clippy::cast_precision_loss)]
            let phase = ((splitmix64(&mut self.rng_state) as u32) & 0x03ff) as f32 * (1.0 / 1024.0);
            self.ages.push(0.0);
            self.lifetimes.push(life);
            self.inv_lifetimes.push(1.0 / life);
            self.phases.push(phase);
        }
    }

    fn swap_remove_particle(&mut self, idx: usize) {
        self.pos_x.swap_remove(idx);
        self.pos_y.swap_remove(idx);
        self.pos_z.swap_remove(idx);
        self.vel_x.swap_remove(idx);
        self.vel_y.swap_remove(idx);
        self.vel_z.swap_remove(idx);
        self.ages.swap_remove(idx);
        self.lifetimes.swap_remove(idx);
        self.inv_lifetimes.swap_remove(idx);
        self.phases.swap_remove(idx);
    }

    fn expire_particles(&mut self, dt: f32) {
        if !advance_ages(&mut self.ages, &self.lifetimes, dt) {
            return;
        }
        let mut idx = 0;
        while idx < self.ages.len() {
            if self.ages[idx] >= self.lifetimes[idx] {
                self.swap_remove_particle(idx);
            } else {
                idx += 1;
            }
        }
    }

    /// Advance all particles by `dt` seconds using swap-remove expiry and zero allocations,
    /// returning the active live particle count.
    ///
    /// Non-finite or non-positive `dt` is ignored safely.
    pub fn step(&mut self, dt: f32) -> usize {
        if !dt.is_finite() || dt <= 0.0 {
            return self.pos_x.len();
        }
        self.elapsed += dt;
        self.expire_particles(dt);

        let len = self.pos_x.len();
        if len > 0 {
            let drag_scale = if self.config.drag > 0.0 {
                (-self.config.drag * dt).exp()
            } else {
                1.0
            };
            let turb_dt = self.config.turbulence * dt;
            let t0 = self.elapsed * TURBULENCE_TIME_RATE;
            let params = StepParams {
                dt,
                gx: self.config.gravity[0] * dt,
                gy: self.config.gravity[1] * dt,
                gz: self.config.gravity[2] * dt,
                drag_scale,
                turb_dt,
                t0,
                t1: t0 * 0.83 + 0.25,
                t2: t0 * 0.67 + 0.5,
                attr_x: self.config.attractor_pos[0],
                attr_y: self.config.attractor_pos[1],
                attr_z: self.config.attractor_pos[2],
                attr_dt: self.config.attractor_strength * dt,
                floor_y: self.config.floor_y.unwrap_or(0.0),
                neg_restitution: -self.config.restitution,
            };
            let mut bufs = ParticleSlices {
                pos_x: &mut self.pos_x[..len],
                pos_y: &mut self.pos_y[..len],
                pos_z: &mut self.pos_z[..len],
                vel_x: &mut self.vel_x[..len],
                vel_y: &mut self.vel_y[..len],
                vel_z: &mut self.vel_z[..len],
                phases: &self.phases[..len],
            };
            match (
                turb_dt > 0.0,
                self.config.attractor_strength.abs() > 0.0,
                self.config.floor_y.is_some(),
            ) {
                (false, false, false) => {
                    integrate_particles::<false, false, false>(&mut bufs, params);
                }
                (false, false, true) => {
                    integrate_particles::<false, false, true>(&mut bufs, params);
                }
                (false, true, false) => {
                    integrate_particles::<false, true, false>(&mut bufs, params);
                }
                (false, true, true) => integrate_particles::<false, true, true>(&mut bufs, params),
                (true, false, false) => {
                    integrate_particles::<true, false, false>(&mut bufs, params);
                }
                (true, false, true) => integrate_particles::<true, false, true>(&mut bufs, params),
                (true, true, false) => integrate_particles::<true, true, false>(&mut bufs, params),
                (true, true, true) => integrate_particles::<true, true, true>(&mut bufs, params),
            }
        }

        if self.config.rate > 0.0 {
            self.spawn_accum += self.config.rate * dt;
            let whole = self.spawn_accum.floor();
            if whole >= 1.0 {
                let cap_left = self.config.max_particles.saturating_sub(self.pos_x.len());
                #[allow(
                    clippy::cast_possible_truncation,
                    clippy::cast_sign_loss,
                    clippy::cast_precision_loss
                )]
                let want = if whole >= (self.config.max_particles as f32) {
                    self.config.max_particles
                } else {
                    whole as usize
                };
                self.spawn_accum = (self.spawn_accum - whole).clamp(0.0, 1.0);
                self.spawn_many(want.min(cap_left));
            }
        }
        self.pos_x.len()
    }

    fn write_instances_range(&self, start: usize, end: usize, out: &mut Vec<ParticleInstance>) {
        let size_start = self.config.size[0];
        let size_delta = self.config.size[1] - size_start;
        let c0 = self.config.color_start;
        let cd = [
            self.config.color_end[0] - c0[0],
            self.config.color_end[1] - c0[1],
            self.config.color_end[2] - c0[2],
            self.config.color_end[3] - c0[3],
        ];
        let pos_x = &self.pos_x[start..end];
        let pos_y = &self.pos_y[start..end];
        let pos_z = &self.pos_z[start..end];
        let ages = &self.ages[start..end];
        let inv_lifetimes = &self.inv_lifetimes[start..end];
        let count = end - start;
        out.extend((0..count).map(|idx| {
            let frac = (ages[idx] * inv_lifetimes[idx]).clamp(0.0, 1.0);
            ParticleInstance {
                pos_size: [
                    pos_x[idx],
                    pos_y[idx],
                    pos_z[idx],
                    size_start + size_delta * frac,
                ],
                color: [
                    c0[0] + cd[0] * frac,
                    c0[1] + cd[1] * frac,
                    c0[2] + cd[2] * frac,
                    c0[3] + cd[3] * frac,
                ],
            }
        }));
    }

    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    fn write_instances_simd(&self, out: &mut Vec<ParticleInstance>) {
        let count = self.pos_x.len();
        let (px_c, _) = self.pos_x[..count].as_chunks::<4>();
        let (py_c, _) = self.pos_y[..count].as_chunks::<4>();
        let (pz_c, _) = self.pos_z[..count].as_chunks::<4>();
        let (age_c, _) = self.ages[..count].as_chunks::<4>();
        let (inv_c, _) = self.inv_lifetimes[..count].as_chunks::<4>();
        let chunks = px_c.len();
        let py_c = &py_c[..chunks];
        let pz_c = &pz_c[..chunks];
        let age_c = &age_c[..chunks];
        let inv_c = &inv_c[..chunks];

        let zero_v = f32x4_splat(0.0);
        let one_v = f32x4_splat(1.0);
        let size_base = f32x4_splat(self.config.size[0]);
        let size_span = f32x4_splat(self.config.size[1] - self.config.size[0]);
        let start_rgb = self.config.color_start;
        let end_rgb = self.config.color_end;
        let col_base = [
            f32x4_splat(start_rgb[0]),
            f32x4_splat(start_rgb[1]),
            f32x4_splat(start_rgb[2]),
            f32x4_splat(start_rgb[3]),
        ];
        let col_span = [
            f32x4_splat(end_rgb[0] - start_rgb[0]),
            f32x4_splat(end_rgb[1] - start_rgb[1]),
            f32x4_splat(end_rgb[2] - start_rgb[2]),
            f32x4_splat(end_rgb[3] - start_rgb[3]),
        ];

        for c in 0..chunks {
            let raw_t = f32x4_mul(load_f32x4(&age_c[c]), load_f32x4(&inv_c[c]));
            let frac = f32x4_pmin(one_v, f32x4_pmax(zero_v, raw_t));
            let mut sizes = [0.0_f32; 4];
            let mut reds = [0.0_f32; 4];
            let mut greens = [0.0_f32; 4];
            let mut blues = [0.0_f32; 4];
            let mut alphas = [0.0_f32; 4];
            store_f32x4(f32x4_add(size_base, f32x4_mul(size_span, frac)), &mut sizes);
            store_f32x4(
                f32x4_add(col_base[0], f32x4_mul(col_span[0], frac)),
                &mut reds,
            );
            store_f32x4(
                f32x4_add(col_base[1], f32x4_mul(col_span[1], frac)),
                &mut greens,
            );
            store_f32x4(
                f32x4_add(col_base[2], f32x4_mul(col_span[2], frac)),
                &mut blues,
            );
            store_f32x4(
                f32x4_add(col_base[3], f32x4_mul(col_span[3], frac)),
                &mut alphas,
            );
            let px = px_c[c];
            let py = py_c[c];
            let pz = pz_c[c];
            let batch = std::array::from_fn::<ParticleInstance, 4, _>(|lane| ParticleInstance {
                pos_size: [px[lane], py[lane], pz[lane], sizes[lane]],
                color: [reds[lane], greens[lane], blues[lane], alphas[lane]],
            });
            out.extend_from_slice(&batch);
        }
        let done = chunks * 4;
        if done < count {
            self.write_instances_range(done, count, out);
        }
    }

    /// Pack all live particles into contiguous 32-byte [`ParticleInstance`] structs
    /// (age-interpolated `size` and `color`), reusing `out` capacity with zero allocations
    /// and returning the written instance count.
    pub fn write_instances(&self, out: &mut Vec<ParticleInstance>) -> usize {
        out.clear();
        let count = self.pos_x.len();
        if count == 0 {
            return 0;
        }
        out.reserve(count);
        #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
        self.write_instances_simd(out);
        #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
        self.write_instances_range(0, count, out);
        count
    }

    /// Write camera-facing billboard quads (`[0, 1]^2` UV, life-interpolated size and color)
    /// directly into caller-owned reusable vertex and index buffers.
    pub fn write_billboard_geometry(
        &self,
        eye: Vec3,
        up: Vec3,
        out_vertices: &mut Vec<Vertex>,
        out_indices: &mut Vec<u32>,
    ) {
        out_vertices.clear();
        out_indices.clear();
        let count = self.pos_x.len();
        if count == 0 {
            return;
        }
        out_vertices.reserve(count * 4);
        out_indices.reserve(count * 6);

        let safe_eye = if eye.is_finite() {
            eye
        } else {
            Vec3::new(0.0, 0.0, 5.0)
        };
        let safe_up = if up.is_finite() {
            up.try_normalize().unwrap_or(Vec3::Y)
        } else {
            Vec3::Y
        };
        let size_start = self.config.size[0];
        let size_end = self.config.size[1];
        let c0 = self.config.color_start;
        let c1 = self.config.color_end;

        let pos_x = &self.pos_x[..count];
        let pos_y = &self.pos_y[..count];
        let pos_z = &self.pos_z[..count];
        let ages = &self.ages[..count];
        let inv_lifetimes = &self.inv_lifetimes[..count];

        for idx in 0..count {
            let pos = Vec3::new(pos_x[idx], pos_y[idx], pos_z[idx]);
            let frac = (ages[idx] * inv_lifetimes[idx]).clamp(0.0, 1.0);
            let half = lerp_f32(size_start, size_end, frac) * 0.5;
            let color = [
                lerp_f32(c0[0], c1[0], frac),
                lerp_f32(c0[1], c1[1], frac),
                lerp_f32(c0[2], c1[2], frac),
                lerp_f32(c0[3], c1[3], frac),
            ];

            let to_eye = (safe_eye - pos).try_normalize().unwrap_or(Vec3::Z);
            let right_raw = safe_up.cross(to_eye);
            let right = if right_raw.length_squared() > 1e-8 {
                right_raw.normalize()
            } else {
                Vec3::X.cross(to_eye).try_normalize().unwrap_or(Vec3::X)
            };
            let billboard_up = to_eye.cross(right);
            let rx = right * half;
            let uy = billboard_up * half;
            let normal = to_eye.to_array();

            #[allow(clippy::cast_possible_truncation)]
            let base = (idx * 4) as u32;
            out_vertices.push(Vertex {
                position: (pos - rx - uy).to_array(),
                normal,
                uv: [0.0, 0.0],
                color,
            });
            out_vertices.push(Vertex {
                position: (pos + rx - uy).to_array(),
                normal,
                uv: [1.0, 0.0],
                color,
            });
            out_vertices.push(Vertex {
                position: (pos + rx + uy).to_array(),
                normal,
                uv: [1.0, 1.0],
                color,
            });
            out_vertices.push(Vertex {
                position: (pos - rx + uy).to_array(),
                normal,
                uv: [0.0, 1.0],
                color,
            });
            out_indices.extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
        }
    }

    /// Write affine uniform-scale instance transforms for mesh-instanced particles
    /// directly into a caller-owned reusable buffer.
    pub fn write_instance_matrices(&self, out: &mut Vec<Mat4>) {
        out.clear();
        let count = self.pos_x.len();
        if count == 0 {
            return;
        }
        out.reserve(count);
        let size_start = self.config.size[0];
        let size_end = self.config.size[1];

        let pos_x = &self.pos_x[..count];
        let pos_y = &self.pos_y[..count];
        let pos_z = &self.pos_z[..count];
        let ages = &self.ages[..count];
        let inv_lifetimes = &self.inv_lifetimes[..count];

        for idx in 0..count {
            let frac = (ages[idx] * inv_lifetimes[idx]).clamp(0.0, 1.0);
            let scale = lerp_f32(size_start, size_end, frac).max(1e-4);
            out.push(Mat4::from_cols(
                Vec4::new(scale, 0.0, 0.0, 0.0),
                Vec4::new(0.0, scale, 0.0, 0.0),
                Vec4::new(0.0, 0.0, scale, 0.0),
                Vec4::new(pos_x[idx], pos_y[idx], pos_z[idx], 1.0),
            ));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Instant;

    #[test]
    fn identical_seeds_are_bit_deterministic_and_distinct_seeds_diverge() {
        let cfg = ParticleEmitterConfig {
            max_particles: 512,
            rate: 120.0,
            seed: 42,
            ..ParticleEmitterConfig::default()
        };
        let mut first = ParticleSystem::new(cfg.clone()).unwrap();
        let mut second = ParticleSystem::new(cfg.clone()).unwrap();
        let mut other_seed =
            ParticleSystem::new(ParticleEmitterConfig { seed: 43, ..cfg }).unwrap();

        first.burst(64);
        second.burst(64);
        other_seed.burst(64);
        for _ in 0..20 {
            first.step(1.0 / 60.0);
            second.step(1.0 / 60.0);
            other_seed.step(1.0 / 60.0);
        }
        assert_eq!(first.active_count(), second.active_count());
        assert!(first.active_count() > 64);

        let mut first_mats = Vec::new();
        let mut second_mats = Vec::new();
        let mut other_mats = Vec::new();
        first.write_instance_matrices(&mut first_mats);
        second.write_instance_matrices(&mut second_mats);
        other_seed.write_instance_matrices(&mut other_mats);
        assert_eq!(
            bytemuck::cast_slice::<Mat4, u8>(&first_mats),
            bytemuck::cast_slice::<Mat4, u8>(&second_mats)
        );
        assert_ne!(
            bytemuck::cast_slice::<Mat4, u8>(&first_mats),
            bytemuck::cast_slice::<Mat4, u8>(&other_mats)
        );
    }

    #[test]
    fn burst_capacity_and_expiry_bounds() {
        let cfg = ParticleEmitterConfig {
            max_particles: 64,
            rate: 0.0,
            lifetime: [0.25, 0.5],
            ..ParticleEmitterConfig::default()
        };
        let mut sys = ParticleSystem::new(cfg).unwrap();
        sys.burst(128);
        assert_eq!(sys.active_count(), 64);

        // Non-finite and non-positive steps are ignored safely.
        sys.step(0.0);
        sys.step(-1.0);
        sys.step(f32::NAN);
        sys.step(f32::INFINITY);
        assert_eq!(sys.active_count(), 64);

        // Stepping past maximum lifetime expires every particle cleanly.
        sys.step(0.3);
        assert!(sys.active_count() < 64);
        sys.step(0.3);
        assert_eq!(sys.active_count(), 0);
    }

    #[test]
    fn step_10000_particles_fast_and_zero_alloc() {
        let cfg = ParticleEmitterConfig {
            max_particles: 10_000,
            rate: 0.0,
            lifetime: [5.0, 10.0],
            turbulence: 1.5,
            drag: 0.3,
            ..ParticleEmitterConfig::default()
        };
        let mut sys = ParticleSystem::new(cfg).unwrap();
        sys.burst(10_000);
        assert_eq!(sys.active_count(), 10_000);

        let pos_ptr = sys.pos_x.as_ptr();
        let vel_ptr = sys.vel_x.as_ptr();
        // Warm up once, then measure 20 steps.
        sys.step(1.0 / 60.0);
        let start = Instant::now();
        for _ in 0..20 {
            sys.step(1.0 / 60.0);
        }
        let per_step = start.elapsed() / 20;
        assert_eq!(sys.active_count(), 10_000);
        assert_eq!(sys.pos_x.as_ptr(), pos_ptr);
        assert_eq!(sys.vel_x.as_ptr(), vel_ptr);
        assert!(
            sys.pos_x
                .iter()
                .chain(&sys.pos_y)
                .chain(&sys.pos_z)
                .all(|val| val.is_finite())
        );
        #[cfg(not(debug_assertions))]
        assert!(
            per_step.as_micros() < 150,
            "10k particle step exceeded 0.15 ms budget: {per_step:?}"
        );
        #[cfg(debug_assertions)]
        assert!(
            per_step.as_millis() < 50,
            "10k debug particle step unexpectedly slow: {per_step:?}"
        );
    }

    #[test]
    fn billboard_geometry_is_finite_camera_facing_and_reuses_buffers() {
        let cfg = ParticleEmitterConfig {
            origin: [0.0, 0.0, 0.0],
            spread: [0.0, 0.0, 0.0],
            velocity: [0.0, 0.0, 0.0],
            velocity_jitter: [0.0, 0.0, 0.0],
            gravity: [0.0, 0.0, 0.0],
            turbulence: 0.0,
            rate: 0.0,
            lifetime: [2.0, 2.0],
            size: [2.0, 0.0],
            color_start: [1.0, 0.0, 0.0, 1.0],
            color_end: [0.0, 0.0, 1.0, 0.0],
            max_particles: 8,
            seed: 7,
            additive: true,
            ..ParticleEmitterConfig::default()
        };
        let mut sys = ParticleSystem::new(cfg).unwrap();
        sys.burst(1);
        sys.step(1.0); // Halfway through lifetime: size = 1.0, color = (0.5, 0, 0.5, 0.5).

        let eye = Vec3::new(0.0, 0.0, 5.0);
        let mut verts = Vec::new();
        let mut indices = Vec::new();
        sys.write_billboard_geometry(eye, Vec3::Y, &mut verts, &mut indices);
        assert_eq!(verts.len(), 4);
        assert_eq!(indices, vec![0, 1, 2, 0, 2, 3]);
        assert!(
            bytemuck::cast_slice::<Vertex, f32>(&verts)
                .iter()
                .all(|val| val.is_finite())
        );

        let p0 = Vec3::from_array(verts[0].position);
        let p1 = Vec3::from_array(verts[1].position);
        let p2 = Vec3::from_array(verts[2].position);
        let face_normal = (p1 - p0).cross(p2 - p0).normalize();
        assert!(face_normal.abs_diff_eq(Vec3::Z, 1e-5));
        assert!((p1.x - p0.x - 1.0).abs() < 1e-5);
        assert!((verts[0].color[0] - 0.5).abs() < 1e-5);
        assert!((verts[0].color[2] - 0.5).abs() < 1e-5);
        assert_eq!(verts[0].uv.map(f32::to_bits), [0.0_f32.to_bits(); 2]);
        assert_eq!(verts[2].uv.map(f32::to_bits), [1.0_f32.to_bits(); 2]);

        let v_ptr = verts.as_ptr();
        let i_ptr = indices.as_ptr();
        sys.write_billboard_geometry(eye, Vec3::Y, &mut verts, &mut indices);
        assert_eq!(verts.as_ptr(), v_ptr);
        assert_eq!(indices.as_ptr(), i_ptr);
    }

    #[test]
    fn instance_matrices_stay_affine_and_config_validates() {
        let cfg = ParticleEmitterConfig {
            size: [0.5, 0.0],
            lifetime: [1.0, 1.0],
            rate: 0.0,
            max_particles: 16,
            ..ParticleEmitterConfig::default()
        };
        let mut sys = ParticleSystem::new(cfg).unwrap();
        sys.burst(4);
        sys.step(0.9999);
        let mut mats = Vec::new();
        sys.write_instance_matrices(&mut mats);
        assert_eq!(mats.len(), 4);
        assert!(mats.iter().copied().all(crate::scene::affine));

        let json = serde_json::to_string(sys.config()).unwrap();
        let roundtrip: ParticleEmitterConfig = serde_json::from_str(&json).unwrap();
        assert_eq!(roundtrip, *sys.config());

        for bad in [
            ParticleEmitterConfig {
                max_particles: 0,
                ..ParticleEmitterConfig::default()
            },
            ParticleEmitterConfig {
                lifetime: [2.0, 1.0],
                ..ParticleEmitterConfig::default()
            },
            ParticleEmitterConfig {
                drag: -0.1,
                ..ParticleEmitterConfig::default()
            },
            ParticleEmitterConfig {
                turbulence: f32::NAN,
                ..ParticleEmitterConfig::default()
            },
            ParticleEmitterConfig {
                spread: [-1.0, 0.0, 0.0],
                ..ParticleEmitterConfig::default()
            },
            ParticleEmitterConfig {
                restitution: -0.05,
                ..ParticleEmitterConfig::default()
            },
            ParticleEmitterConfig {
                restitution: 1.05,
                ..ParticleEmitterConfig::default()
            },
            ParticleEmitterConfig {
                floor_y: Some(f32::NAN),
                ..ParticleEmitterConfig::default()
            },
            ParticleEmitterConfig {
                attractor_strength: f32::INFINITY,
                ..ParticleEmitterConfig::default()
            },
            ParticleEmitterConfig {
                attractor_pos: [0.0, f32::NAN, 0.0],
                ..ParticleEmitterConfig::default()
            },
        ] {
            assert!(ParticleSystem::new(bad).is_err());
        }

        // Legacy JSON without Wave 8 physics fields deserializes to exact defaults.
        let legacy: ParticleEmitterConfig = serde_json::from_str("{}").unwrap();
        assert_eq!(legacy.floor_y, None);
        assert!((legacy.restitution - 0.55).abs() < 1e-6);
        assert!(legacy.attractor_pos.iter().all(|v| v.abs() < 1e-6));
        assert!(legacy.attractor_strength.abs() < 1e-6);
    }

    #[test]
    fn particle_instance_layout_and_write_instances_reuse_capacity() {
        assert_eq!(std::mem::size_of::<ParticleInstance>(), 32);
        assert_eq!(std::mem::align_of::<ParticleInstance>(), 4);

        let cfg = ParticleEmitterConfig {
            origin: [1.0, 2.0, 3.0],
            spread: [0.0; 3],
            velocity: [0.0; 3],
            velocity_jitter: [0.0; 3],
            gravity: [0.0; 3],
            drag: 0.0,
            turbulence: 0.0,
            rate: 0.0,
            lifetime: [2.0, 2.0],
            size: [1.0, 3.0],
            color_start: [1.0, 0.0, 0.5, 1.0],
            color_end: [0.0, 1.0, 0.5, 0.2],
            max_particles: 16,
            seed: 9,
            ..ParticleEmitterConfig::default()
        };
        let mut sys = ParticleSystem::new(cfg).unwrap();
        sys.burst(5);
        assert_eq!(sys.step(1.0), 5);

        let mut instances = Vec::with_capacity(16);
        let ptr = instances.as_ptr();
        let written = sys.write_instances(&mut instances);
        assert_eq!(written, 5);
        assert_eq!(instances.len(), 5);
        assert_eq!(instances.as_ptr(), ptr);
        for inst in &instances {
            assert!((inst.pos_size[0] - 1.0).abs() < 1e-5);
            assert!((inst.pos_size[1] - 2.0).abs() < 1e-5);
            assert!((inst.pos_size[2] - 3.0).abs() < 1e-5);
            assert!((inst.pos_size[3] - 2.0).abs() < 1e-5);
            assert!((inst.color[0] - 0.5).abs() < 1e-5);
            assert!((inst.color[1] - 0.5).abs() < 1e-5);
            assert!((inst.color[2] - 0.5).abs() < 1e-5);
            assert!((inst.color[3] - 0.6).abs() < 1e-5);
        }
        assert_eq!(
            bytemuck::cast_slice::<ParticleInstance, u8>(&instances).len(),
            160
        );
        assert_eq!(sys.write_instances(&mut instances), 5);
        assert_eq!(instances.as_ptr(), ptr);
    }

    #[test]
    fn floor_bounce_contains_particles_and_rebounds() {
        let floor = -1.5;
        let cfg = ParticleEmitterConfig {
            origin: [0.0, 0.5, 0.0],
            spread: [1.0, 0.2, 1.0],
            velocity: [0.0, -1.0, 0.0],
            velocity_jitter: [0.2, 0.2, 0.2],
            gravity: [0.0, -9.8, 0.0],
            drag: 0.0,
            turbulence: 0.0,
            rate: 30.0,
            lifetime: [4.0, 6.0],
            max_particles: 256,
            seed: 17,
            floor_y: Some(floor),
            restitution: 0.75,
            ..ParticleEmitterConfig::default()
        };
        let mut sys = ParticleSystem::new(cfg).unwrap();
        sys.burst(128);
        let mut saw_upward_rebound = false;
        for _ in 0..120 {
            let active = sys.step(1.0 / 60.0);
            assert!(active >= 128);
            assert!(sys.pos_y.iter().all(|&y| y.is_finite() && y >= floor));
            if sys.vel_y.iter().any(|&vy| vy > 0.5) {
                saw_upward_rebound = true;
            }
        }
        assert!(
            saw_upward_rebound,
            "expected particles to rebound upward off floor"
        );
    }

    #[test]
    fn radial_attractor_converges_and_repels_without_nans() {
        let target = [3.0_f32, 2.0, -1.0];
        let mean_dist = |sys: &ParticleSystem, anchor: [f32; 3]| -> f32 {
            let mut sum = 0.0_f32;
            for i in 0..sys.active_count() {
                let dx = sys.pos_x[i] - anchor[0];
                let dy = sys.pos_y[i] - anchor[1];
                let dz = sys.pos_z[i] - anchor[2];
                sum += (dx * dx + dy * dy + dz * dz).sqrt();
            }
            #[allow(clippy::cast_precision_loss)]
            let denom = sys.active_count().max(1) as f32;
            sum / denom
        };

        let attract_cfg = ParticleEmitterConfig {
            origin: [0.0, 0.0, 0.0],
            spread: [1.5, 1.5, 1.5],
            velocity: [0.0; 3],
            velocity_jitter: [0.0; 3],
            gravity: [0.0; 3],
            drag: 1.8,
            turbulence: 0.0,
            rate: 0.0,
            lifetime: [10.0, 10.0],
            max_particles: 64,
            seed: 21,
            attractor_pos: target,
            attractor_strength: 12.0,
            ..ParticleEmitterConfig::default()
        };
        let mut attract = ParticleSystem::new(attract_cfg).unwrap();
        attract.burst(64);
        let initial_dist = mean_dist(&attract, target);
        for _ in 0..180 {
            attract.step(1.0 / 60.0);
        }
        let final_dist = mean_dist(&attract, target);
        assert!(
            final_dist < initial_dist * 0.15,
            "attractor failed to converge: {initial_dist} -> {final_dist}"
        );

        let repel_cfg = ParticleEmitterConfig {
            origin: [0.0, 0.0, 0.0],
            spread: [0.5, 0.5, 0.5],
            velocity: [0.0; 3],
            velocity_jitter: [0.0; 3],
            gravity: [0.0; 3],
            drag: 0.2,
            turbulence: 0.0,
            rate: 0.0,
            lifetime: [10.0, 10.0],
            max_particles: 64,
            seed: 22,
            attractor_pos: [0.0; 3],
            attractor_strength: -10.0,
            ..ParticleEmitterConfig::default()
        };
        let mut repel = ParticleSystem::new(repel_cfg).unwrap();
        repel.burst(64);
        let repel_start = mean_dist(&repel, [0.0; 3]);
        for _ in 0..60 {
            repel.step(1.0 / 60.0);
        }
        let repel_end = mean_dist(&repel, [0.0; 3]);
        assert!(
            repel_end > repel_start + 1.5,
            "repulsor failed to push particles away: {repel_start} -> {repel_end}"
        );

        // Particle exactly at attractor_pos stays finite with zero NaNs.
        let exact_cfg = ParticleEmitterConfig {
            origin: target,
            spread: [0.0; 3],
            velocity: [0.0; 3],
            velocity_jitter: [0.0; 3],
            gravity: [0.0; 3],
            drag: 0.0,
            turbulence: 0.0,
            rate: 0.0,
            lifetime: [5.0, 5.0],
            max_particles: 4,
            attractor_pos: target,
            attractor_strength: 10.0,
            ..ParticleEmitterConfig::default()
        };
        let mut exact = ParticleSystem::new(exact_cfg).unwrap();
        exact.burst(4);
        exact.step(1.0 / 60.0);
        assert!(
            exact
                .pos_x
                .iter()
                .chain(&exact.pos_y)
                .chain(&exact.pos_z)
                .chain(&exact.vel_x)
                .chain(&exact.vel_y)
                .chain(&exact.vel_z)
                .all(|v| v.is_finite())
        );
    }

    #[test]
    fn step_100000_particles_fast_zero_alloc_and_zero_nan() {
        let floor = -3.0;
        let cfg = ParticleEmitterConfig {
            origin: [0.0, 2.0, 0.0],
            spread: [4.0, 2.0, 4.0],
            gravity: [0.0, -4.5, 0.0],
            drag: 0.25,
            turbulence: 1.0,
            rate: 0.0,
            lifetime: [8.0, 12.0],
            max_particles: 100_000,
            seed: 99,
            floor_y: Some(floor),
            restitution: 0.6,
            attractor_pos: [0.0, 1.0, 0.0],
            attractor_strength: 1.5,
            ..ParticleEmitterConfig::default()
        };
        let mut sys = ParticleSystem::new(cfg).unwrap();
        sys.burst(100_000);
        assert_eq!(sys.active_count(), 100_000);

        let pos_ptr = sys.pos_x.as_ptr();
        let vel_ptr = sys.vel_x.as_ptr();
        let mut instances = Vec::with_capacity(100_000);
        let inst_ptr = instances.as_ptr();

        // Warm up once, then measure 10 full steps.
        assert_eq!(sys.step(1.0 / 60.0), 100_000);
        let start = Instant::now();
        for _ in 0..10 {
            assert_eq!(sys.step(1.0 / 60.0), 100_000);
        }
        let per_step = start.elapsed() / 10;
        assert_eq!(sys.write_instances(&mut instances), 100_000);

        assert_eq!(sys.pos_x.as_ptr(), pos_ptr);
        assert_eq!(sys.vel_x.as_ptr(), vel_ptr);
        assert_eq!(instances.as_ptr(), inst_ptr);
        assert!(sys.pos_y.iter().all(|&y| y.is_finite() && y >= floor));
        assert!(
            bytemuck::cast_slice::<ParticleInstance, f32>(&instances)
                .iter()
                .all(|v| v.is_finite())
        );
        #[cfg(not(debug_assertions))]
        assert!(
            per_step.as_micros() < 5_000,
            "100k particle step exceeded 5 ms budget: {per_step:?}"
        );
        #[cfg(debug_assertions)]
        assert!(
            per_step.as_millis() < 400,
            "100k debug particle step unexpectedly slow: {per_step:?}"
        );
    }
}
