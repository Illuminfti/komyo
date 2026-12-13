//! Reusable animation and simulation primitives independent of the renderer.
//!
//! Keep a rig, its local transforms and the output vertex buffer between frames.
//! Morph targets are evaluated in the original mesh space, before skinning.
//!
//! ```
//! use glam::{Mat4, Quat, Vec3};
//! use komyo::{Vertex, motion::{Influence, JointPose, Skeleton, deform}};
//!
//! let mut rig = Skeleton::new(vec![None], vec![Mat4::IDENTITY])?;
//! let from = JointPose::default();
//! let to = JointPose { rotation: Quat::from_rotation_z(1.0), ..from };
//! let rest = [Vertex { position: Vec3::X.to_array(), ..Vertex::default() }];
//! let binding = [Influence { joints: [0; 4], weights: [1., 0., 0., 0.] }];
//! let mut posed = rest;
//!
//! rig.pose(&[from.blend(to, 0.5)?], Mat4::IDENTITY)?;
//! deform(&rest, &binding, rig.palette(), &[], &mut posed)?;
//! assert!(posed[0].position[1] > 0.0);
//! # Ok::<(), anyhow::Error>(())
//! ```

use anyhow::{Result, ensure};
use glam::{Mat3, Mat4, Quat, Vec2, Vec3, Vec4};
use std::time::Duration;

use crate::Vertex;

/// Four-way linear blend skinning shared by static glTF imports and animated poses.
pub(crate) fn skin_vertex(
    vertex: &mut Vertex,
    palette: &[Mat4],
    joints: [u16; 4],
    weights: [f32; 4],
) -> Result<()> {
    ensure!(
        joints.iter().all(|&j| usize::from(j) < palette.len()),
        "joint index outside skin palette"
    );
    ensure!(
        weights.iter().all(|&w| w >= 0.0 && w.is_finite()),
        "invalid skin weight"
    );
    let sum = weights.iter().sum::<f32>();
    ensure!(sum.is_finite(), "skin weight sum overflow");
    if sum == 0.0 {
        return Ok(());
    }

    let mut blend = Mat4::ZERO;
    for (joint, weight) in joints.into_iter().zip(weights) {
        if weight > 0.0 {
            blend += palette[usize::from(joint)] * (weight / sum);
        }
    }
    ensure!(
        blend.is_finite() && blend.row(3).abs_diff_eq(Vec4::W, 1e-5),
        "invalid skin transform"
    );
    let position = blend.transform_point3(vertex.position.into());
    ensure!(position.is_finite(), "invalid skinned position");
    let normal = Vec3::from_array(vertex.normal);
    ensure!(normal.is_finite(), "invalid skin normal");
    let linear = Mat3::from_mat4(blend);
    // Opposite rotations can collapse an axis of the blend. In that case the
    // normal matrix is undefined, so keep the best available finite direction.
    let det = linear.determinant();
    let transformed = if det.is_finite() && det != 0.0 {
        linear.inverse().transpose() * normal
    } else {
        linear * normal
    };
    vertex.normal = transformed.try_normalize().unwrap_or(normal).to_array();
    vertex.position = position.to_array();
    Ok(())
}

/// A joint transform in its parent's coordinate space.
#[derive(Clone, Copy, Debug)]
pub struct JointPose {
    pub translation: Vec3,
    pub rotation: Quat,
    pub scale: Vec3,
}

impl Default for JointPose {
    fn default() -> Self {
        Self {
            translation: Vec3::ZERO,
            rotation: Quat::IDENTITY,
            scale: Vec3::ONE,
        }
    }
}

impl JointPose {
    fn validate(self) -> Result<()> {
        ensure!(
            self.translation.is_finite() && self.scale.is_finite() && self.rotation.is_normalized(),
            "invalid joint pose"
        );
        Ok(())
    }

    /// Interpolate translations and scales linearly and rotations on the shortest arc.
    ///
    /// # Errors
    /// Returns an error for a non-unit rotation, non-finite value or weight outside 0..=1.
    pub fn blend(self, other: Self, weight: f32) -> Result<Self> {
        ensure!((0.0..=1.0).contains(&weight), "invalid pose blend weight");
        self.validate()?;
        other.validate()?;
        let result = Self {
            translation: self.translation.lerp(other.translation, weight),
            rotation: self.rotation.slerp(other.rotation, weight).normalize(),
            scale: self.scale.lerp(other.scale, weight),
        };
        result.validate()?;
        Ok(result)
    }
}

/// A forest of joints in authored order. Its evaluation order is solved once at
/// construction. Staging buffers keep a failed pose from corrupting the last frame.
#[derive(Clone, Debug)]
pub struct Skeleton {
    parents: Vec<Option<usize>>,
    inverse_bind: Vec<Mat4>,
    order: Vec<usize>,
    world: Vec<Mat4>,
    palette: Vec<Mat4>,
    next_world: Vec<Mat4>,
    next_palette: Vec<Mat4>,
}

impl Skeleton {
    /// Create a rig from parent indices and inverse bind transforms. A root has no parent.
    /// The initial palette uses the bind pose and an identity mesh transform.
    ///
    /// # Errors
    /// Rejects empty rigs, invalid parent references, cycles and invalid bind transforms.
    pub fn new(parents: Vec<Option<usize>>, inverse_bind: Vec<Mat4>) -> Result<Self> {
        let n = parents.len();
        ensure!(
            (1..=65536).contains(&n) && n == inverse_bind.len(),
            "invalid joint count"
        );
        ensure!(
            inverse_bind.iter().copied().all(crate::scene::affine),
            "invalid inverse bind matrix"
        );
        // Walk from leaves to the nearest already-sorted ancestor without recursion.
        let mut order = Vec::with_capacity(n);
        let mut chain = Vec::new();
        let mut visiting = vec![false; n];
        let mut sorted = vec![false; n];
        for i in 0..n {
            let mut cursor = Some(i);
            while let Some(j) = cursor {
                ensure!(j < n, "parent index outside skeleton");
                if sorted[j] {
                    break;
                }
                ensure!(!visiting[j], "joint cycle");
                visiting[j] = true;
                chain.push(j);
                cursor = parents[j];
            }
            while let Some(j) = chain.pop() {
                sorted[j] = true;
                order.push(j);
            }
        }
        let world = inverse_bind.iter().map(Mat4::inverse).collect();
        Ok(Self {
            parents,
            inverse_bind,
            order,
            world,
            palette: vec![Mat4::IDENTITY; n],
            next_world: vec![Mat4::IDENTITY; n],
            next_palette: vec![Mat4::IDENTITY; n],
        })
    }

    /// Evaluate all joints in one pass. Each mesh-space skin matrix is
    /// `inverse(mesh_world) * world_joint * inverse_bind_joint`.
    ///
    /// # Errors
    /// Rejects a mismatched pose length, invalid transform or numerical overflow.
    pub fn pose(&mut self, local: &[JointPose], mesh_world: Mat4) -> Result<()> {
        ensure!(local.len() == self.order.len(), "pose length mismatch");
        ensure!(crate::scene::affine(mesh_world), "invalid mesh transform");
        let mesh_inverse = mesh_world.inverse();
        for &i in &self.order {
            let p = local[i];
            p.validate()?;
            let parent = self.parents[i].map_or(Mat4::IDENTITY, |j| self.next_world[j]);
            let world =
                parent * Mat4::from_scale_rotation_translation(p.scale, p.rotation, p.translation);
            let skin = mesh_inverse * world * self.inverse_bind[i];
            ensure!(
                world.is_finite() && skin.is_finite(),
                "joint transform overflow"
            );
            self.next_world[i] = world;
            self.next_palette[i] = skin;
        }
        std::mem::swap(&mut self.world, &mut self.next_world);
        std::mem::swap(&mut self.palette, &mut self.next_palette);
        Ok(())
    }

    /// Joint transforms in world space, in the original joint order.
    #[must_use]
    pub fn world(&self) -> &[Mat4] {
        &self.world
    }

    /// Skin transforms in mesh space, indexed by [`Influence::joints`].
    #[must_use]
    pub fn palette(&self) -> &[Mat4] {
        &self.palette
    }
}

/// Joint indices and normalized or unnormalized weights for one vertex.
/// All four indices must exist, even if a corresponding weight is zero.
#[derive(Clone, Copy, Debug, Default)]
pub struct Influence {
    pub joints: [u16; 4],
    pub weights: [f32; 4],
}

/// A weighted position target, one object-space delta per source vertex.
#[derive(Clone, Copy, Debug)]
pub struct Morph<'a> {
    pub deltas: &'a [Vec3],
    pub weight: f32,
}

/// Copy rest vertices into a reusable output, apply each morph, then skin in mesh space.
/// Pass an empty influence slice for morph-only animation. Zero-weight vertices
/// remain in their morphed position. UVs and vertex colors pass through unchanged.
///
/// # Errors
/// Invalid inputs or numerical overflow return an error. Discard the partial output
/// on failure. The source and skeleton stay untouched.
pub fn deform(
    source: &[Vertex],
    influences: &[Influence],
    palette: &[Mat4],
    morphs: &[Morph<'_>],
    output: &mut [Vertex],
) -> Result<()> {
    ensure!(source.len() == output.len(), "output length mismatch");
    ensure!(
        influences.is_empty() || influences.len() == source.len(),
        "influence length mismatch"
    );
    output.copy_from_slice(source);
    for morph in morphs {
        ensure!(
            morph.weight.is_finite() && morph.deltas.len() == source.len(),
            "invalid morph target"
        );
        for (v, delta) in output.iter_mut().zip(morph.deltas) {
            let p = Vec3::from_array(v.position) + *delta * morph.weight;
            ensure!(p.is_finite(), "invalid morph position");
            v.position = p.to_array();
        }
    }
    for (v, inf) in output.iter_mut().zip(influences) {
        skin_vertex(v, palette, inf.joints, inf.weights)?;
    }
    Ok(())
}

/// Integer simulation time. Accumulating nanoseconds multiplied by the tick
/// rate avoids ever rounding a 60 Hz tick to 16 or 17 milliseconds.
#[derive(Clone, Copy, Debug)]
pub struct FixedClock {
    hz: u32,
    max_steps: u32,
    phase: u32,
}

/// Step the simulation `steps` times, then interpolate poses using `phase`.
#[derive(Clone, Copy, Debug)]
pub struct Ticks {
    pub steps: u32,
    /// Full ticks dropped to keep a long stall from causing runaway catch-up.
    pub skipped: u128,
    /// Fraction of the next simulation tick, always in [0, 1).
    pub phase: f64,
}

impl FixedClock {
    /// Start a clock with the given tick rate and catch-up budget.
    ///
    /// # Errors
    /// The tick rate and maximum steps per call must both be positive.
    pub fn new(hz: u32, max_steps: u32) -> Result<Self> {
        ensure!(hz != 0 && max_steps != 0, "zero rate or step budget");
        Ok(Self {
            hz,
            max_steps,
            phase: 0,
        })
    }

    /// Consume real elapsed time, preserving the fractional tick across calls.
    #[must_use]
    pub fn advance(&mut self, elapsed: Duration) -> Ticks {
        const SECOND: u128 = 1_000_000_000;
        let scaled = elapsed.as_nanos() * u128::from(self.hz) + u128::from(self.phase);
        let requested = scaled / SECOND;
        let steps = u32::try_from(requested)
            .unwrap_or(u32::MAX)
            .min(self.max_steps);
        self.phase = u32::try_from(scaled % SECOND).unwrap_or_default();
        Ticks {
            steps,
            skipped: requested - u128::from(steps),
            phase: f64::from(self.phase) / 1e9,
        }
    }
}

/// A short, deterministic impulse response. Drive it with wall time, then pass
/// the returned simulation delta into [`FixedClock::advance`].
#[derive(Clone, Copy, Debug, Default)]
pub struct Feedback {
    age: Duration,
    strength: f32,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct Response {
    /// Elapsed time left after consuming any freeze at the start of the impulse.
    pub simulation_delta: Duration,
    /// Add to the unmodified pitch and yaw each frame, in radians.
    pub pitch_yaw: Vec2,
    /// Add to the unmodified field of view, in radians.
    pub fov_delta: f32,
}

impl Feedback {
    /// Start a fresh impulse. Strength saturates at one. Zero clears the effect.
    pub fn trigger(&mut self, strength: f32) {
        self.strength = if strength.is_finite() {
            strength.clamp(0.0, 1.0)
        } else {
            0.0
        };
        self.age = Duration::ZERO;
    }

    /// Consume the freeze exactly, even when it ends halfway through a frame.
    #[must_use]
    pub fn advance(&mut self, elapsed: Duration) -> Response {
        let freeze = Duration::from_secs_f64(0.032 * f64::from(self.strength));
        let remaining = freeze.saturating_sub(self.age);
        self.age = self.age.saturating_add(elapsed);
        let simulation_delta = elapsed.saturating_sub(remaining);
        if self.strength == 0.0 || self.age >= Duration::from_millis(360) {
            return Response {
                simulation_delta,
                ..Response::default()
            };
        }
        let t = self.age.as_secs_f32();
        let envelope = self.strength * (1.0 - t / 0.36).powi(3);
        Response {
            simulation_delta,
            pitch_yaw: Vec2::new(0.042 * (48.0 * t).cos(), 0.018 * (76.0 * t).sin()) * envelope,
            fov_delta: -0.075 * envelope,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f32::consts::FRAC_PI_2;

    #[test]
    fn arbitrary_parent_order_and_atomic_pose() {
        let mut rig = Skeleton::new(
            vec![Some(1), None],
            vec![Mat4::from_translation(-Vec3::Y), Mat4::IDENTITY],
        )
        .unwrap();
        let mut local = [
            JointPose {
                translation: Vec3::Y,
                ..JointPose::default()
            },
            JointPose {
                translation: Vec3::X,
                ..JointPose::default()
            },
        ];
        rig.pose(&local, Mat4::from_translation(Vec3::X)).unwrap();
        assert_eq!(
            rig.world()[0].transform_point3(Vec3::ZERO),
            Vec3::X + Vec3::Y
        );
        assert!(rig.palette().iter().all(|m| *m == Mat4::IDENTITY));
        let before = rig.world().to_owned();
        local[1].translation = Vec3::Z;
        local[0].rotation = Quat::from_xyzw(0., 0., 0., 0.);
        assert!(rig.pose(&local, Mat4::IDENTITY).is_err());
        assert_eq!(rig.world(), before);
        assert!(rig.pose(&[], Mat4::IDENTITY).is_err());
    }

    #[test]
    fn invalid_rigs_are_rejected() {
        for parents in [
            vec![Some(1), Some(0)],
            vec![None, Some(2)],
            vec![None, Some(1)],
        ] {
            assert!(Skeleton::new(parents, vec![Mat4::IDENTITY; 2]).is_err());
        }
        assert!(Skeleton::new(vec![None], vec![Mat4::ZERO]).is_err());
    }

    #[test]
    fn negative_quaternion_sign_takes_the_short_arc() {
        let target = JointPose {
            translation: Vec3::X,
            rotation: -Quat::from_rotation_z(FRAC_PI_2),
            ..JointPose::default()
        };
        let half = JointPose::default().blend(target, 0.5).unwrap();
        assert_eq!(half.translation, Vec3::X * 0.5);
        assert!((half.rotation * Vec3::X).abs_diff_eq((Vec3::X + Vec3::Y).normalize(), 1e-5));
        assert!(half.blend(target, f32::NAN).is_err());
    }

    #[test]
    fn morph_then_skin_with_normalized_weights_and_inverse_transpose() {
        let source = [Vertex {
            normal: [1., 1., 0.],
            uv: [0.1, 0.2],
            ..Vertex::default()
        }];
        let mut out = [Vertex::default()];
        let bones = [Mat4::IDENTITY, Mat4::from_scale(Vec3::new(3., 1., 1.))];
        let influences = [Influence {
            joints: [0, 1, 0, 0],
            weights: [2., 2., 0., 0.],
        }];
        let targets = [Morph {
            deltas: &[Vec3::X],
            weight: 0.5,
        }];
        deform(&source, &influences, &bones, &targets, &mut out).unwrap();
        assert_eq!(Vec3::from_array(out[0].position), Vec3::X);
        let expected = Vec3::new(0.5, 1., 0.).normalize();
        assert!(Vec3::from_array(out[0].normal).abs_diff_eq(expected, 1e-6));
        assert_eq!(out[0].uv.map(f32::to_bits), source[0].uv.map(f32::to_bits));
        deform(&source, &[], &[], &targets, &mut out).unwrap();
        assert_eq!(Vec3::from_array(out[0].position), Vec3::X * 0.5);
        assert!(deform(&source, &influences, &[], &targets, &mut out).is_err());
        assert!(deform(&source, &[], &[], &targets, &mut []).is_err());
    }

    #[test]
    fn singular_blend_and_zero_weights_are_safe() {
        let mut v = Vertex {
            normal: [1., 0., 0.],
            ..Vertex::default()
        };
        let palette = [Mat4::IDENTITY, Mat4::from_scale(Vec3::new(-1., 1., 1.))];
        skin_vertex(&mut v, &palette, [0, 1, 0, 0], [1., 1., 0., 0.]).unwrap();
        assert_eq!(Vec3::from_array(v.normal), Vec3::X);
        skin_vertex(&mut v, &palette, [0; 4], [0.; 4]).unwrap();
        assert!(skin_vertex(&mut v, &palette, [0; 4], [-1.; 4]).is_err());
    }

    #[test]
    fn tiny_meshes_keep_inverse_transpose_normals() {
        let mut v = Vertex {
            normal: [1., 1., 0.],
            ..Vertex::default()
        };
        let palette = [Mat4::from_scale(Vec3::new(1e-4, 2e-4, 1e-4))];
        skin_vertex(&mut v, &palette, [0; 4], [1.; 4]).unwrap();
        let expected = Vec3::new(2., 1., 0.).normalize();
        assert!(Vec3::from_array(v.normal).abs_diff_eq(expected, 1e-6));
        assert!(skin_vertex(&mut v, &[Mat4::ZERO], [0; 4], [1.; 4]).is_err());
    }

    #[test]
    fn exact_ticks_with_bounded_catch_up() {
        let mut clock = FixedClock::new(60, 4).unwrap();
        let total: u32 = (0..1000)
            .map(|_| clock.advance(Duration::from_millis(1)).steps)
            .sum();
        assert_eq!(total, 60);
        let stalled = clock.advance(Duration::from_secs(1));
        assert_eq!((stalled.steps, stalled.skipped), (4, 56));
        assert!(stalled.phase.abs() < f64::EPSILON);
        assert!(FixedClock::new(0, 4).is_err());
        assert!(FixedClock::new(60, 0).is_err());
        let mut fast = FixedClock::new(u32::MAX, 1).unwrap();
        assert!(fast.advance(Duration::MAX).skipped > u128::from(u64::MAX));
    }

    #[test]
    fn feedback_is_independent_of_frame_partitioning() {
        let mut single = Feedback::default();
        single.trigger(1.);
        let mut split = single;
        let whole = single.advance(Duration::from_millis(50));
        assert_eq!(
            split.advance(Duration::from_millis(24)).simulation_delta,
            Duration::ZERO
        );
        let rest = split.advance(Duration::from_millis(26));
        assert_eq!(rest.simulation_delta, Duration::from_millis(18));
        assert_eq!(whole.simulation_delta, rest.simulation_delta);
        assert_eq!(whole.pitch_yaw, rest.pitch_yaw);
        assert!(rest.fov_delta < 0.);
        let idle = split.advance(Duration::from_secs(1));
        assert_eq!(idle.pitch_yaw, Vec2::ZERO);
        assert!(idle.fov_delta.abs() < f32::EPSILON);
    }
}
