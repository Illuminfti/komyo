//! Sparse local rotation tracks for a rig. Time is in seconds. The host owns the
//! clock, so the same clip can be sampled at different times for several actors.
//!
//! ```
//! use komyo::clip::{RotationClip, RotationInterpolation};
//! use glam::Quat;
//!
//! let rest = Quat::IDENTITY.to_array(); // For a model, use rig.rotations().
//! let mut turn = RotationClip::new(&rest, 1.0, false)?;
//! let keys = [rest, Quat::from_rotation_y(1.0).to_array()];
//! turn.add_track(0, &[0.0, 1.0], keys.as_flattened(), RotationInterpolation::Slerp)?;
//! let mut pose = rest;
//! turn.sample(0.5, &mut pose)?;
//! assert!(Quat::from_array(pose).abs_diff_eq(Quat::from_rotation_y(0.5), 1e-5));
//! # Ok::<(), anyhow::Error>(())
//! ```

use anyhow::{Result, ensure};
use glam::Quat;
use std::ops::Range;

// wasm-bindgen validates numeric enum discriminants by exact JS number equality.
#[cfg_attr(target_arch = "wasm32", allow(clippy::float_cmp))]
mod interpolation {
    /// Both modes take the shortest arc, including between opposite signs of a rotation.
    #[cfg_attr(target_arch = "wasm32", wasm_bindgen::prelude::wasm_bindgen)]
    #[derive(Clone, Copy, Debug)]
    pub enum RotationInterpolation {
        /// Normalize a linear blend. Angular velocity varies within the interval.
        Nlerp,
        /// Spherical interpolation at constant angular velocity within the interval.
        Slerp,
    }
}
pub use interpolation::RotationInterpolation;

#[derive(Clone, Debug)]
struct Track {
    keys: Range<usize>,
    interpolation: RotationInterpolation,
}

#[derive(Clone, Debug)]
struct Node {
    rest: Quat,
    track: Option<Track>,
}

/// Absolute local XYZW rotations in the node order of [`crate::Rig::rotations`].
/// Keys for all animated nodes share two contiguous arrays. Sampling and
/// crossfading write into a caller-owned pose without allocating.
#[derive(Clone, Debug)]
pub struct RotationClip {
    duration: f32,
    looping: bool,
    nodes: Vec<Node>,
    times: Vec<f32>,
    rotations: Vec<Quat>,
}

fn rotation(xyzw: [f32; 4]) -> Result<Quat> {
    let q = Quat::from_array(xyzw);
    // Match the tolerance of the GLB reader, including rounded rest rotations.
    ensure!(
        (q.length_squared() - 1.0).abs() < 0.01,
        "invalid clip rotation"
    );
    Ok(q.normalize())
}

impl RotationClip {
    /// Start with the rest pose. Looping wraps time into [0, duration), including
    /// negative time. Otherwise the clip holds the first and last poses.
    /// Use matching first and last keys for a continuous loop.
    ///
    /// # Errors
    /// Rejects empty or incomplete poses, invalid rotations and non-positive or
    /// non-finite durations.
    pub fn new(rest: &[f32], duration: f32, looping: bool) -> Result<Self> {
        ensure!(
            duration.is_finite() && duration > 0.0,
            "invalid clip duration"
        );
        let (rest, tail) = rest.as_chunks::<4>();
        ensure!(
            !rest.is_empty() && tail.is_empty(),
            "expected XYZW rest rotations"
        );
        let mut nodes = Vec::with_capacity(rest.len());
        for &xyzw in rest {
            nodes.push(Node {
                rest: rotation(xyzw)?,
                track: None,
            });
        }
        Ok(Self {
            duration,
            looping,
            nodes,
            times: Vec::new(),
            rotations: Vec::new(),
        })
    }

    /// Length of one playback cycle in seconds.
    #[must_use]
    pub fn duration(&self) -> f32 {
        self.duration
    }

    /// The output requires four floats per node.
    #[must_use]
    pub fn node_count(&self) -> usize {
        self.nodes.len()
    }

    /// Add one node's track. Times are strictly increasing in 0..=duration,
    /// with one packed local XYZW rotation per time. A single key is a constant.
    /// Outside a track's interval the nearest key is held. Leave matrix-authored
    /// nodes at rest because [`crate::Rig::pose`] cannot rotate them.
    ///
    /// # Errors
    /// Rejects missing or duplicate nodes, empty or mismatched tracks, invalid
    /// times or non-unit rotations. A failed addition leaves the clip unchanged.
    pub fn add_track(
        &mut self,
        node: usize,
        times: &[f32],
        xyzw: &[f32],
        interpolation: RotationInterpolation,
    ) -> Result<()> {
        ensure!(node < self.nodes.len(), "clip node out of range");
        ensure!(self.nodes[node].track.is_none(), "duplicate clip track");
        let (keys, tail) = xyzw.as_chunks::<4>();
        ensure!(
            !times.is_empty() && keys.len() == times.len() && tail.is_empty(),
            "expected one XYZW rotation per key"
        );
        ensure!(
            times.iter().all(|t| (0.0..=self.duration).contains(t))
                && times.windows(2).all(|pair| pair[0] < pair[1]),
            "invalid clip key times"
        );
        let start = self.rotations.len();
        self.rotations.reserve(keys.len());
        for &key in keys {
            match rotation(key) {
                Ok(q) => self.rotations.push(q),
                Err(err) => {
                    self.rotations.truncate(start);
                    return Err(err);
                }
            }
        }
        self.times.extend_from_slice(times);
        self.nodes[node].track = Some(Track {
            keys: start..self.times.len(),
            interpolation,
        });
        Ok(())
    }

    fn time(&self, seconds: f32) -> Result<f32> {
        ensure!(seconds.is_finite(), "invalid clip time");
        Ok(if self.looping {
            seconds.rem_euclid(self.duration)
        } else {
            seconds.clamp(0.0, self.duration)
        })
    }

    fn at(&self, node: &Node, time: f32) -> Quat {
        let Some(track) = &node.track else {
            return node.rest;
        };
        let times = &self.times[track.keys.clone()];
        let keys = &self.rotations[track.keys.clone()];
        if time <= times[0] {
            return keys[0];
        }
        let last = times.len() - 1;
        if time >= times[last] {
            return keys[last];
        }
        let i = times.partition_point(|&t| t <= time) - 1;
        let u = (time - times[i]) / (times[i + 1] - times[i]);
        match track.interpolation {
            RotationInterpolation::Nlerp => keys[i].lerp(keys[i + 1], u),
            RotationInterpolation::Slerp => keys[i].slerp(keys[i + 1], u).normalize(),
        }
    }

    /// Overwrite a full pose for [`crate::World::pose`], restoring untracked
    /// nodes to rest. The previous contents of the output are ignored.
    ///
    /// # Errors
    /// Non-finite time or an output length different from the rest pose leaves
    /// the output untouched.
    pub fn sample(&self, seconds: f32, output: &mut [f32]) -> Result<()> {
        let time = self.time(seconds)?;
        ensure!(
            output.len() == 4 * self.nodes.len(),
            "clip pose length mismatch"
        );
        for (dst, node) in output.chunks_exact_mut(4).zip(&self.nodes) {
            dst.copy_from_slice(&self.at(node, time).to_array());
        }
        Ok(())
    }

    /// Blend two independently timed clips in the same node order. Weight 0 is
    /// this clip and 1 is the other. Missing tracks use each clip's own rest
    /// pose. The blend follows the shortest spherical arc.
    ///
    /// # Errors
    /// Invalid times, a weight outside 0..=1 or mismatched pose lengths leave
    /// the output untouched. The caller must ensure matching node identities.
    pub fn crossfade(
        &self,
        seconds: f32,
        other: &Self,
        other_seconds: f32,
        weight: f32,
        output: &mut [f32],
    ) -> Result<()> {
        let from = self.time(seconds)?;
        let to = other.time(other_seconds)?;
        ensure!((0.0..=1.0).contains(&weight), "invalid clip blend weight");
        ensure!(
            self.nodes.len() == other.nodes.len() && output.len() == 4 * self.nodes.len(),
            "clip pose length mismatch"
        );
        for ((dst, a), b) in output
            .chunks_exact_mut(4)
            .zip(&self.nodes)
            .zip(&other.nodes)
        {
            let start = self.at(a, from);
            let end = other.at(b, to);
            let q = if start == end || weight == 0.0 {
                start
            } else if weight >= 1.0 {
                end
            } else {
                start.slerp(end, weight).normalize()
            };
            dst.copy_from_slice(&q.to_array());
        }
        Ok(())
    }
}

#[cfg(target_arch = "wasm32")]
mod browser {
    use super::RotationInterpolation;
    use std::cell::RefCell;
    use wasm_bindgen::prelude::*;
    use web_sys::js_sys::Float32Array;

    /// Sparse rotation player. Reuse an output `Float32Array` and pass it to
    /// `viewer.poseActor(id, output)` after sampling.
    #[wasm_bindgen]
    pub struct RotationClip {
        clip: super::RotationClip,
        scratch: RefCell<Vec<f32>>,
    }

    fn error(err: impl std::fmt::Display) -> JsValue {
        JsValue::from_str(&err.to_string())
    }

    fn index(value: f64) -> Result<usize, JsValue> {
        if value.fract() != 0.0 || !(0.0..=f64::from(u32::MAX)).contains(&value) {
            return Err(error("expected an unsigned index"));
        }
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        Ok(value as usize)
    }

    #[wasm_bindgen]
    impl RotationClip {
        /// Use the flattened rotations from `JSON.parse(world.rigInfo(id))`.
        #[wasm_bindgen(constructor)]
        pub fn new(rest: &[f32], duration: f32, looping: bool) -> Result<RotationClip, JsValue> {
            super::RotationClip::new(rest, duration, looping)
                .map(Self::wrap)
                .map_err(error)
        }

        /// Decode one embedded GLB animation. Requires LINEAR rotation channels only.
        #[wasm_bindgen(js_name = fromGlb)]
        pub fn from_glb(
            bytes: &[u8],
            animation: f64,
            looping: bool,
        ) -> Result<RotationClip, JsValue> {
            super::RotationClip::from_glb(bytes, index(animation)?, looping)
                .map(Self::wrap)
                .map_err(error)
        }

        /// Length of one cycle in seconds.
        #[wasm_bindgen(getter)]
        pub fn duration(&self) -> f32 {
            self.clip.duration()
        }

        /// Size the pose buffer to four floats per node.
        #[wasm_bindgen(getter, js_name = nodeCount)]
        pub fn node_count(&self) -> usize {
            self.clip.node_count()
        }

        /// One absolute local XYZW rotation for each time in seconds.
        #[wasm_bindgen(js_name = addTrack)]
        pub fn add_track(
            &mut self,
            node: f64,
            times: &[f32],
            xyzw: &[f32],
            interpolation: RotationInterpolation,
        ) -> Result<(), JsValue> {
            self.clip
                .add_track(index(node)?, times, xyzw, interpolation)
                .map_err(error)
        }

        /// Sample a full pose into a `Float32Array` with the same length as rest.
        pub fn sample(&self, seconds: f32, output: &Float32Array) -> Result<(), JsValue> {
            self.write(output, |pose| self.clip.sample(seconds, pose))
        }

        /// Blend from this clip to another using independent times and a weight in [0, 1].
        pub fn crossfade(
            &self,
            seconds: f32,
            other: &RotationClip,
            other_seconds: f32,
            weight: f32,
            output: &Float32Array,
        ) -> Result<(), JsValue> {
            self.write(output, |pose| {
                self.clip
                    .crossfade(seconds, &other.clip, other_seconds, weight, pose)
            })
        }
    }

    impl RotationClip {
        fn wrap(clip: super::RotationClip) -> Self {
            Self {
                scratch: RefCell::new(vec![0.0; 4 * clip.node_count()]),
                clip,
            }
        }

        // Borrowing the scratch space separately also allows fading between
        // two different times of a single clip. Avoid the temporary allocation
        // and inbound copy that a wasm-bindgen &mut [f32] parameter would make.
        fn write(
            &self,
            output: &Float32Array,
            sample: impl FnOnce(&mut [f32]) -> anyhow::Result<()>,
        ) -> Result<(), JsValue> {
            let mut pose = self.scratch.try_borrow_mut().map_err(error)?;
            if !output.is_instance_of::<Float32Array>() || output.length() as usize != pose.len() {
                return Err(error("expected a Float32Array matching the rest pose"));
            }
            sample(&mut pose).map_err(error)?;
            output.copy_from(&pose);
            Ok(())
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{
        Quat, RotationClip,
        RotationInterpolation::{Nlerp, Slerp},
    };

    const REST: [f32; 4] = [0.0, 0.0, 0.0, 1.0];

    fn check_rotation(pose: &[f32], expected: Quat) {
        let q = Quat::from_slice(pose);
        assert!(q.is_normalized());
        assert!(q.abs_diff_eq(expected, 1e-5) || q.abs_diff_eq(-expected, 1e-5));
    }

    #[test]
    fn sparse_tracks_hold_keys_and_restore_untracked_nodes_when_seeking() {
        let rest = Quat::from_rotation_x(0.7);
        let mut clip =
            RotationClip::new([REST, rest.to_array(), REST].as_flattened(), 3., false).unwrap();
        let keys = [0., 1., 0.5].map(|angle| Quat::from_rotation_z(angle).to_array());
        clip.add_track(2, &[0.5, 1.5, 2.], keys.as_flattened(), Slerp)
            .unwrap();
        clip.add_track(0, &[2.], &(-rest).to_array(), Nlerp)
            .unwrap();
        let mut pose = [f32::NAN; 12];
        for (t, angle) in [(1.75, 0.75), (5., 0.5), (-1., 0.), (1.5, 1.), (1., 0.5)] {
            clip.sample(t, &mut pose).unwrap();
            check_rotation(&pose, rest);
            check_rotation(&pose[4..], rest);
            check_rotation(&pose[8..], Quat::from_rotation_z(angle));
        }
    }

    #[test]
    fn shortest_arc_in_both_modes_and_reverse_loops() {
        let end = Quat::from_rotation_y(2.);
        let keys = [REST, (-end).to_array()];
        let mut clip = RotationClip::new([REST; 3].as_flattened(), 2., true).unwrap();
        clip.add_track(0, &[0., 2.], keys.as_flattened(), Slerp)
            .unwrap();
        clip.add_track(1, &[0., 2.], keys.as_flattened(), Nlerp)
            .unwrap();
        clip.add_track(
            2,
            &[0., 2.],
            [end.to_array(), (-end).to_array()].as_flattened(),
            Slerp,
        )
        .unwrap();
        let mut pose = [0.; 12];
        for t in [-1.5, 0.5, 4.5] {
            clip.sample(t, &mut pose).unwrap();
            check_rotation(&pose, Quat::from_rotation_y(0.5));
            check_rotation(&pose[4..], (Quat::IDENTITY * 0.75 + end * 0.25).normalize());
            check_rotation(&pose[8..], end);
        }
        clip.sample(2., &mut pose).unwrap();
        check_rotation(&pose, Quat::IDENTITY);
    }

    #[test]
    fn crossfade_respects_each_clock_and_releases_missing_tracks() {
        let mut a = RotationClip::new([REST; 2].as_flattened(), 1., true).unwrap();
        let mut b = RotationClip::new([REST; 2].as_flattened(), 2., false).unwrap();
        let keys = [REST, (-Quat::from_rotation_z(2.)).to_array()];
        a.add_track(0, &[0., 1.], keys.as_flattened(), Slerp)
            .unwrap();
        b.add_track(1, &[0., 2.], keys.as_flattened(), Slerp)
            .unwrap();
        let mut pose = [0.; 8];
        for w in [0., 0.25, 1.] {
            a.crossfade(1.5, &b, 3., w, &mut pose).unwrap();
            check_rotation(&pose, Quat::from_rotation_z(1. - w));
            check_rotation(&pose[4..], Quat::from_rotation_z(2. * w));
        }
        a.crossfade(0.25, &a, 0.75, 0.5, &mut pose).unwrap();
        check_rotation(&pose, Quat::from_rotation_z(1.));
    }

    #[test]
    fn rejects_bad_tracks_without_corrupting_key_offsets() {
        for t in [0., -1., f32::INFINITY, f32::NAN] {
            assert!(RotationClip::new(&REST, t, false).is_err());
        }
        for rest in [&[][..], &[0.; 3], &[0.; 4], &[f32::NAN; 4], &[2.; 4]] {
            assert!(RotationClip::new(rest, 1., false).is_err());
        }
        let mut clip = RotationClip::new([REST; 2].as_flattened(), 1., false).unwrap();
        clip.add_track(0, &[0.], &REST, Slerp).unwrap();
        for node in [0, 2] {
            assert!(clip.add_track(node, &[0.], &REST, Slerp).is_err());
        }
        for times in [[0., 0.], [1., 0.], [-1., 1.], [0., 2.], [0., f32::NAN]] {
            assert!(
                clip.add_track(1, &times, [REST; 2].as_flattened(), Slerp)
                    .is_err()
            );
        }
        assert!(clip.add_track(1, &[], &[], Slerp).is_err());
        assert!(clip.add_track(1, &[0., 1.], &REST, Slerp).is_err());
        assert!(
            clip.add_track(1, &[0., 1.], [REST, [0.; 4]].as_flattened(), Slerp)
                .is_err()
        );
        let target = Quat::from_rotation_y(1.);
        clip.add_track(1, &[1.], &target.to_array(), Nlerp).unwrap();
        let mut pose = [0.; 8];
        clip.sample(1., &mut pose).unwrap();
        check_rotation(&pose, Quat::IDENTITY);
        check_rotation(&pose[4..], target);
    }

    #[test]
    fn invalid_samples_do_not_overwrite_the_last_pose() {
        let clip = RotationClip::new(&REST, 1., false).unwrap();
        let other = RotationClip::new([REST; 2].as_flattened(), 1., true).unwrap();
        let mut pose = [42.; 4];
        assert!(clip.sample(0., &mut pose[..3]).is_err());
        assert!(clip.sample(f32::NAN, &mut pose).is_err());
        assert!(clip.crossfade(0., &other, 0., 0.5, &mut pose).is_err());
        assert!(
            clip.crossfade(0., &clip, f32::INFINITY, 0., &mut pose)
                .is_err()
        );
        for w in [-0.1, 1.1, f32::NAN] {
            assert!(clip.crossfade(0., &clip, 0., w, &mut pose).is_err());
        }
        assert_eq!(pose.map(f32::to_bits), [42_f32.to_bits(); 4]);
    }
}
