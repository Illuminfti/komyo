//! Seeded bursts for a stream of camera-facing instances. The pool reserves
//! storage once. Every event owns a handle that expires when its sparks die.
//!
//! ```
//! use std::time::Duration;
//! use glam::{Quat, Vec3};
//! use komyo::effects::{Burst, SparkPool};
//!
//! let mut pool = SparkPool::new(1024, 16);
//! let id = pool.emit(Burst { seed: 42, origin: Vec3::Y, ..Burst::default() })?;
//! pool.advance(Duration::from_millis(32));
//! for spark in pool.billboards(Quat::IDENTITY)? {
//!     // Stream the matrix and linear RGBA to a quad or a custom instance buffer.
//!     assert!(spark.transform.is_finite() && spark.color.w > 0.0);
//! }
//! assert!(pool.cancel(id));
//! # Ok::<(), anyhow::Error>(())
//! ```

use std::time::Duration;

use anyhow::{Result, ensure};
use glam::{Mat4, Quat, Vec3, Vec4};

/// Parameters of a single emission. Distances are world units and time is in seconds.
#[derive(Clone, Copy, Debug)]
pub struct Burst {
    pub seed: u64,
    pub count: usize,
    pub origin: Vec3,
    /// Shared initial velocity, with a spherical scatter of up to `spread` added.
    pub velocity: Vec3,
    pub acceleration: Vec3,
    pub spread: f32,
    /// Width of a unit quad at birth.
    pub size: f32,
    pub lifetime: Duration,
    /// Linear RGBA. RGB can exceed one for luminous particles.
    pub start_color: Vec4,
    pub end_color: Vec4,
}

impl Default for Burst {
    fn default() -> Self {
        Self {
            seed: 1,
            count: 24,
            origin: Vec3::ZERO,
            velocity: Vec3::Y,
            acceleration: Vec3::new(0.0, -4.0, 0.0),
            spread: 2.0,
            size: 0.04,
            lifetime: Duration::from_millis(640),
            start_color: Vec4::new(2.2, 1.4, 0.55, 1.0),
            end_color: Vec4::new(0.85, 0.04, 0.008, 0.0),
        }
    }
}

/// A handle is valid only in the pool that issued it.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct BurstId {
    slot: usize,
    generation: u64,
}

/// A local XY quad with +Z facing the camera, plus its interpolated linear tint.
#[derive(Clone, Copy, Debug)]
pub struct Billboard {
    pub transform: Mat4,
    pub color: Vec4,
}

#[derive(Clone, Copy, Debug)]
struct Slot {
    generation: u64,
    event: Burst,
    age: Duration,
}

impl Slot {
    fn live(&self) -> bool {
        self.age < self.event.lifetime
    }

    fn sample(&self, velocity: Vec3, facing: Quat) -> Billboard {
        let t = self.age.as_secs_f32();
        let phase = (t / self.event.lifetime.as_secs_f32()).min(1.0);
        let position = self.event.origin + (velocity + self.event.acceleration * (0.5 * t)) * t;
        // Approach zero opacity without making the renderer invert a singular matrix.
        let width = (self.event.size * (1.0 - phase * phase)).max(1e-4);
        Billboard {
            transform: Mat4::from_scale_rotation_translation(Vec3::splat(width), facing, position),
            color: self.event.start_color.lerp(self.event.end_color, phase),
        }
    }
}

/// Fixed storage for active bursts and their per-spark velocities. Capacity
/// exhaustion rejects the entire new event and leaves existing bursts intact.
#[derive(Debug)]
pub struct SparkPool {
    slots: Vec<Slot>,
    free: Vec<usize>,
    sparks: Vec<(usize, Vec3)>,
    limit: usize,
}

impl SparkPool {
    /// Reserve a fixed number of particles and simultaneous event slots.
    #[must_use]
    pub fn new(max_sparks: usize, max_bursts: usize) -> Self {
        let empty = Slot {
            generation: 0,
            event: Burst::default(),
            age: Duration::MAX,
        };
        Self {
            slots: vec![empty; max_bursts],
            free: (0..max_bursts).rev().collect(),
            sparks: Vec::with_capacity(max_sparks),
            limit: max_sparks,
        }
    }

    /// The same event produces the same velocities, regardless of earlier events.
    ///
    /// # Errors
    /// Fails for insufficient capacity, an empty burst, non-finite trajectory,
    /// negative spread, invalid color or size outside 0.0001..=10000.
    pub fn emit(&mut self, event: Burst) -> Result<BurstId> {
        ensure!(event.count > 0 && !event.lifetime.is_zero(), "empty burst");
        ensure!(
            event.count <= self.limit - self.sparks.len(),
            "spark capacity exceeded"
        );
        let t = event.lifetime.as_secs_f32();
        let bound = event.origin.abs()
            + (event.velocity.abs()
                + Vec3::splat(event.spread)
                + event.acceleration.abs() * (0.5 * t))
                * t;
        ensure!(
            event.spread >= 0.0 && bound.is_finite(),
            "invalid spark trajectory"
        );
        ensure!((1e-4..=1e4).contains(&event.size), "invalid spark size");
        for color in [event.start_color, event.end_color] {
            ensure!(
                color.is_finite() && color.min_element() >= 0.0 && color.w <= 1.0,
                "invalid spark color"
            );
        }

        let slot = self
            .free
            .pop()
            .ok_or_else(|| anyhow::anyhow!("burst capacity exceeded"))?;
        let generation = self.slots[slot].generation.wrapping_add(1);
        self.slots[slot] = Slot {
            generation,
            event,
            age: Duration::ZERO,
        };
        let mut state = event.seed;
        for _ in 0..event.count {
            let z = 2.0 * random(&mut state) - 1.0;
            let (sin, cos) = (std::f32::consts::TAU * random(&mut state)).sin_cos();
            let radius = (1.0 - z * z).sqrt();
            let direction = Vec3::new(radius * cos, radius * sin, z);
            let speed = event.spread * (0.35 + 0.65 * random(&mut state));
            self.sparks.push((slot, event.velocity + direction * speed));
        }
        Ok(BurstId { slot, generation })
    }

    /// Evaluate positions from birth time instead of accumulating integration drift.
    pub fn advance(&mut self, elapsed: Duration) {
        let mut expired = false;
        for (index, slot) in self.slots.iter_mut().enumerate() {
            if slot.live() {
                slot.age = slot.age.saturating_add(elapsed);
                if !slot.live() {
                    self.free.push(index);
                    expired = true;
                }
            }
        }
        if expired {
            self.sparks.retain(|(index, _)| self.slots[*index].live());
        }
    }

    /// Has this emission survived its lifetime, cancellation and slot reuse checks?
    #[must_use]
    pub fn is_alive(&self, id: BurstId) -> bool {
        self.slots
            .get(id.slot)
            .is_some_and(|s| s.generation == id.generation && s.live())
    }

    /// Return false for expired or recycled handles.
    pub fn cancel(&mut self, id: BurstId) -> bool {
        if !self.is_alive(id) {
            return false;
        }
        self.slots[id.slot].age = Duration::MAX;
        self.free.push(id.slot);
        self.sparks.retain(|(index, _)| *index != id.slot);
        true
    }

    /// Iterate only live sparks in emission order, using the camera's world rotation.
    ///
    /// # Errors
    /// Rejects a non-unit camera quaternion.
    pub fn billboards(
        &self,
        facing: Quat,
    ) -> Result<impl ExactSizeIterator<Item = Billboard> + '_> {
        ensure!(facing.is_normalized(), "invalid camera rotation");
        Ok(self
            .sparks
            .iter()
            .map(move |&(slot, velocity)| self.slots[slot].sample(velocity, facing)))
    }
}

// Use the high 16 bits of a full-period linear congruential generator. Every
// sample maps to the closed unit interval with the same precision on Wasm.
fn random(state: &mut u64) -> f32 {
    *state = state
        .wrapping_mul(6_364_136_223_846_793_005)
        .wrapping_add(1);
    f32::from((*state >> 48) as u16) / f32::from(u16::MAX)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn recycling_cannot_cancel_a_new_burst() {
        let mut pool = SparkPool::new(24, 1);
        let first = pool.emit(Burst::default()).unwrap();
        assert!(pool.emit(Burst::default()).is_err());
        assert_eq!(pool.billboards(Quat::IDENTITY).unwrap().len(), 24);
        pool.advance(Burst::default().lifetime);
        let second = pool.emit(Burst::default()).unwrap();
        assert!(!pool.cancel(first));
        assert!(pool.cancel(second));
        assert!(!pool.cancel(second));
        assert_eq!(pool.billboards(Quat::IDENTITY).unwrap().len(), 0);
    }

    #[test]
    fn deterministic_sparks_stay_invertible_until_expiry() {
        let event = Burst {
            seed: 37,
            lifetime: Duration::from_secs(1),
            ..Burst::default()
        };
        let mut a = SparkPool::new(24, 1);
        let mut b = SparkPool::new(24, 1);
        a.emit(event).unwrap();
        b.emit(event).unwrap();
        a.advance(Duration::from_millis(750));
        for _ in 0..3 {
            b.advance(Duration::from_millis(250));
        }
        let camera = Quat::from_rotation_y(0.7);
        let mut previous = None;
        for (x, y) in a
            .billboards(camera)
            .unwrap()
            .zip(b.billboards(camera).unwrap())
        {
            assert_eq!(x.transform, y.transform);
            assert!((x.color.w - 0.25).abs() < 1e-6);
            assert_ne!(previous, Some(x.transform));
            previous = Some(x.transform);
        }
        a.advance(Duration::from_nanos(249_999_999));
        assert!(
            a.billboards(camera)
                .unwrap()
                .all(|v| crate::scene::affine(v.transform))
        );
    }

    #[test]
    fn expiry_keeps_other_bursts_and_their_trajectories_intact() {
        let mut pool = SparkPool::new(25, 2);
        let short = pool.emit(Burst::default()).unwrap();
        let long = pool
            .emit(Burst {
                count: 1,
                spread: 0.0,
                lifetime: Duration::from_secs(2),
                velocity: Vec3::X,
                acceleration: Vec3::Y * 2.0,
                ..Burst::default()
            })
            .unwrap();
        pool.advance(Duration::from_secs(1));
        assert!(!pool.is_alive(short));
        assert!(pool.is_alive(long));
        let spark = pool.billboards(Quat::IDENTITY).unwrap().next().unwrap();
        assert_eq!(spark.transform.w_axis.truncate(), Vec3::X + Vec3::Y);
        pool.emit(Burst::default()).unwrap();
        assert_eq!(pool.billboards(Quat::IDENTITY).unwrap().len(), 25);
    }

    #[test]
    fn invalid_events_do_not_consume_slots() {
        let mut pool = SparkPool::new(24, 1);
        assert!(
            pool.emit(Burst {
                spread: f32::NAN,
                ..Burst::default()
            })
            .is_err()
        );
        assert!(
            pool.emit(Burst {
                size: 0.0,
                ..Burst::default()
            })
            .is_err()
        );
        let id = pool.emit(Burst::default()).unwrap();
        assert!(pool.is_alive(id));
    }
}
