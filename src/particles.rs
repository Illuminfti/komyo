//! Deterministic structure-of-arrays (`SoA`) particle simulation.
//!
//! Pre-allocates all particle storage at construction so `step`,
//! `write_billboard_geometry`, and `write_instance_matrices` perform zero
//! per-frame heap allocations when given reusable output buffers.

use glam::{Mat4, Vec3, Vec4};
use serde::{Deserialize, Serialize};

use crate::Vertex;

const MAX_PARTICLES_LIMIT: usize = 1_000_000;
const TURBULENCE_FREQ: f32 = 0.22;
const TURBULENCE_TIME_RATE: f32 = 0.35;
const IEEE_ROUND_MAGIC: f32 = 12_582_912.0; // 1.5 * 2^23: rounds |x| < 2^22 to nearest int in 2 FPU ops.

/// Serializable configuration for a deterministic [`ParticleSystem`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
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
            .all(|val| val.is_finite())
            && self.drag.is_finite()
            && self.turbulence.is_finite()
            && self.rate.is_finite();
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

        for _ in 0..count {
            self.pos_x
                .push(origin[0] + next_signed(&mut self.rng_state) * spread[0]);
            self.pos_y
                .push(origin[1] + next_signed(&mut self.rng_state) * spread[1]);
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
        let mut any_dead = false;
        for (age, &life) in self.ages.iter_mut().zip(&self.lifetimes) {
            *age += dt;
            any_dead |= *age >= life;
        }
        if !any_dead {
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

    /// Advance all particles by `dt` seconds using swap-remove expiry and zero allocations.
    ///
    /// Non-finite or non-positive `dt` is ignored safely.
    pub fn step(&mut self, dt: f32) {
        if !dt.is_finite() || dt <= 0.0 {
            return;
        }
        self.elapsed += dt;
        self.expire_particles(dt);

        let len = self.pos_x.len();
        let gx = self.config.gravity[0] * dt;
        let gy = self.config.gravity[1] * dt;
        let gz = self.config.gravity[2] * dt;
        let drag_scale = if self.config.drag > 0.0 {
            (-self.config.drag * dt).exp()
        } else {
            1.0
        };
        let turb_dt = self.config.turbulence * dt;

        let pos_x = &mut self.pos_x[..len];
        let pos_y = &mut self.pos_y[..len];
        let pos_z = &mut self.pos_z[..len];
        let vel_x = &mut self.vel_x[..len];
        let vel_y = &mut self.vel_y[..len];
        let vel_z = &mut self.vel_z[..len];
        let phases = &self.phases[..len];

        if turb_dt > 0.0 {
            let t0 = self.elapsed * TURBULENCE_TIME_RATE;
            let t1 = t0 * 0.83 + 0.25;
            let t2 = t0 * 0.67 + 0.5;
            for i in 0..len {
                let phase = phases[i];
                let sx = fast_sin_turns(pos_x[i] * TURBULENCE_FREQ + phase + t2);
                let sy = fast_sin_turns(pos_y[i] * TURBULENCE_FREQ + phase * 1.31 + t0);
                let sz = fast_sin_turns(pos_z[i] * TURBULENCE_FREQ + phase * 0.73 + t1);
                let fx = sy - sz * 0.7;
                let fy = sz - sx * 0.7;
                let fz = sx - sy * 0.7;
                let vx = (vel_x[i] + gx + fx * turb_dt) * drag_scale;
                let vy = (vel_y[i] + gy + fy * turb_dt) * drag_scale;
                let vz = (vel_z[i] + gz + fz * turb_dt) * drag_scale;
                vel_x[i] = vx;
                vel_y[i] = vy;
                vel_z[i] = vz;
                pos_x[i] += vx * dt;
                pos_y[i] += vy * dt;
                pos_z[i] += vz * dt;
            }
        } else {
            for i in 0..len {
                let vx = (vel_x[i] + gx) * drag_scale;
                let vy = (vel_y[i] + gy) * drag_scale;
                let vz = (vel_z[i] + gz) * drag_scale;
                vel_x[i] = vx;
                vel_y[i] = vy;
                vel_z[i] = vz;
                pos_x[i] += vx * dt;
                pos_y[i] += vy * dt;
                pos_z[i] += vz * dt;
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
        ] {
            assert!(ParticleSystem::new(bad).is_err());
        }
    }
}
