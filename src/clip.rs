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
use glam::{Mat4, Quat, Vec3, Vec4};
use std::ops::Range;

// wasm-bindgen validates numeric enum discriminants by exact JS number equality.
#[cfg_attr(
    all(target_arch = "wasm32", feature = "full"),
    allow(clippy::float_cmp)
)]
mod interpolation {
    /// Both modes take the shortest arc, including between opposite signs of a rotation.
    #[cfg_attr(
        all(target_arch = "wasm32", feature = "full"),
        wasm_bindgen::prelude::wasm_bindgen
    )]
    #[derive(Clone, Copy, Debug)]
    pub enum RotationInterpolation {
        /// Normalize a linear blend. Angular velocity varies within the interval.
        Nlerp,
        /// Spherical interpolation at constant angular velocity within the interval.
        Slerp,
    }
}
pub use interpolation::RotationInterpolation;

/// Interpolation modes defined by `glTF` 2.0 animation samplers.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ClipInterpolation {
    /// Hold the previous keyframe value until the next timestamp.
    Step,
    /// Linear interpolation (shortest-arc spherical blend for rotations).
    #[default]
    Linear,
    /// Hermite cubic spline with `(in_tangent, value, out_tangent)` triplets per keyframe.
    CubicSpline,
}

/// Reusable full TRS and morph-weight pose buffer sampled by [`FullClip`].
#[derive(Clone, Debug, Default, PartialEq)]
pub struct FullPose {
    pub translations: Vec<Vec3>,
    pub rotations: Vec<Quat>,
    pub scales: Vec<Vec3>,
    pub weights: Vec<f32>,
}

impl FullPose {
    /// Create a default rest pose sized for `node_count` nodes and `weight_count` morph weights.
    #[must_use]
    pub fn new(node_count: usize, weight_count: usize) -> Self {
        Self {
            translations: vec![Vec3::ZERO; node_count],
            rotations: vec![Quat::IDENTITY; node_count],
            scales: vec![Vec3::ONE; node_count],
            weights: vec![0.0; weight_count],
        }
    }

    /// Compose the local TRS matrix for one node.
    #[must_use]
    pub fn node_matrix(&self, node: usize) -> Option<Mat4> {
        let translation = *self.translations.get(node)?;
        let rotation = *self.rotations.get(node)?;
        let scale = *self.scales.get(node)?;
        Some(Mat4::from_scale_rotation_translation(
            scale,
            rotation,
            translation,
        ))
    }

    /// Write packed local XYZW rotations into a caller-owned slice for [`crate::Rig::pose`].
    ///
    /// # Errors
    /// Returns an error if `output.len() != 4 * self.rotations.len()`.
    pub fn write_rotations_xyzw(&self, output: &mut [f32]) -> Result<()> {
        ensure!(
            output.len() == 4 * self.rotations.len(),
            "pose rotation buffer length mismatch"
        );
        for (dst, &rot) in output.chunks_exact_mut(4).zip(&self.rotations) {
            dst.copy_from_slice(&rot.to_array());
        }
        Ok(())
    }
}

#[derive(Clone, Debug)]
pub(crate) struct ChannelTrack {
    pub(crate) times: Range<usize>,
    pub(crate) values: Range<usize>,
    pub(crate) interpolation: ClipInterpolation,
}

#[derive(Clone, Debug)]
pub(crate) struct WeightsTrack {
    pub(crate) times: Range<usize>,
    pub(crate) values: Range<usize>,
    pub(crate) target_count: usize,
    pub(crate) interpolation: ClipInterpolation,
}

#[derive(Clone, Debug)]
pub(crate) struct FullNode {
    pub(crate) rest_translation: Vec3,
    pub(crate) rest_rotation: Quat,
    pub(crate) rest_scale: Vec3,
    pub(crate) weight_range: Range<usize>,
    pub(crate) translation: Option<ChannelTrack>,
    pub(crate) rotation: Option<ChannelTrack>,
    pub(crate) scale: Option<ChannelTrack>,
    pub(crate) weights: Option<WeightsTrack>,
}

/// Full `glTF` 2.0 TRS and morph-weight animation clip supporting `Step`,
/// `Linear`, and `CubicSpline` interpolation with zero-allocation sampling.
#[derive(Clone, Debug)]
pub struct FullClip {
    pub(crate) duration: f32,
    pub(crate) looping: bool,
    pub(crate) nodes: Vec<FullNode>,
    pub(crate) rest_weights: Vec<f32>,
    pub(crate) times: Vec<f32>,
    pub(crate) vec3_values: Vec<Vec3>,
    pub(crate) vec4_values: Vec<Vec4>,
    pub(crate) weight_values: Vec<f32>,
}

#[inline]
fn hermite_basis(frac: f32) -> (f32, f32, f32, f32) {
    let frac2 = frac * frac;
    let frac3 = frac2 * frac;
    let h00 = 2.0 * frac3 - 3.0 * frac2 + 1.0;
    let h10 = frac3 - 2.0 * frac2 + frac;
    let h01 = -2.0 * frac3 + 3.0 * frac2;
    let h11 = frac3 - frac2;
    (h00, h10, h01, h11)
}

fn validate_key_times(times: &[f32], duration: f32) -> Result<()> {
    ensure!(
        !times.is_empty()
            && times.iter().all(|time| (0.0..=duration).contains(time))
            && times.windows(2).all(|pair| pair[0] < pair[1]),
        "invalid clip key times"
    );
    Ok(())
}

fn eval_vec3(times: &[f32], values: &[Vec3], interp: ClipInterpolation, time: f32) -> Vec3 {
    let last = times.len() - 1;
    match interp {
        ClipInterpolation::Step => {
            if time <= times[0] {
                return values[0];
            }
            if time >= times[last] {
                return values[last];
            }
            let idx = times.partition_point(|&key_t| key_t <= time) - 1;
            values[idx]
        }
        ClipInterpolation::Linear => {
            if time <= times[0] {
                return values[0];
            }
            if time >= times[last] {
                return values[last];
            }
            let idx = times.partition_point(|&key_t| key_t <= time) - 1;
            let frac = (time - times[idx]) / (times[idx + 1] - times[idx]);
            values[idx].lerp(values[idx + 1], frac)
        }
        ClipInterpolation::CubicSpline => {
            if time <= times[0] {
                return values[1];
            }
            if time >= times[last] {
                return values[3 * last + 1];
            }
            let idx = times.partition_point(|&key_t| key_t <= time) - 1;
            let dt = times[idx + 1] - times[idx];
            let frac = (time - times[idx]) / dt;
            let (h00, h10, h01, h11) = hermite_basis(frac);
            let start_val = values[3 * idx + 1];
            let out_tan = values[3 * idx + 2];
            let in_tan = values[3 * (idx + 1)];
            let end_val = values[3 * (idx + 1) + 1];
            start_val * h00 + out_tan * (dt * h10) + end_val * h01 + in_tan * (dt * h11)
        }
    }
}

fn eval_quat(times: &[f32], values: &[Vec4], interp: ClipInterpolation, time: f32) -> Quat {
    let last = times.len() - 1;
    match interp {
        ClipInterpolation::Step => {
            if time <= times[0] {
                return Quat::from_vec4(values[0]);
            }
            if time >= times[last] {
                return Quat::from_vec4(values[last]);
            }
            let idx = times.partition_point(|&key_t| key_t <= time) - 1;
            Quat::from_vec4(values[idx])
        }
        ClipInterpolation::Linear => {
            if time <= times[0] {
                return Quat::from_vec4(values[0]);
            }
            if time >= times[last] {
                return Quat::from_vec4(values[last]);
            }
            let idx = times.partition_point(|&key_t| key_t <= time) - 1;
            let frac = (time - times[idx]) / (times[idx + 1] - times[idx]);
            Quat::from_vec4(values[idx])
                .slerp(Quat::from_vec4(values[idx + 1]), frac)
                .normalize()
        }
        ClipInterpolation::CubicSpline => {
            if time <= times[0] {
                return Quat::from_vec4(values[1]);
            }
            if time >= times[last] {
                return Quat::from_vec4(values[3 * last + 1]);
            }
            let idx = times.partition_point(|&key_t| key_t <= time) - 1;
            let dt = times[idx + 1] - times[idx];
            let frac = (time - times[idx]) / dt;
            let (h00, h10, h01, h11) = hermite_basis(frac);
            let start_val = values[3 * idx + 1];
            let out_tan = values[3 * idx + 2];
            let in_tan = values[3 * (idx + 1)];
            let end_val = values[3 * (idx + 1) + 1];
            let raw = start_val * h00 + out_tan * (dt * h10) + end_val * h01 + in_tan * (dt * h11);
            if raw.is_finite() && raw.length_squared() > 1e-12 {
                Quat::from_vec4(raw).normalize()
            } else {
                Quat::from_vec4(start_val)
                    .slerp(Quat::from_vec4(end_val), frac)
                    .normalize()
            }
        }
    }
}

fn eval_weights_into(
    times: &[f32],
    values: &[f32],
    target_count: usize,
    interp: ClipInterpolation,
    time: f32,
    out: &mut [f32],
) {
    let last = times.len() - 1;
    match interp {
        ClipInterpolation::Step => {
            let key = if time <= times[0] {
                0
            } else if time >= times[last] {
                last
            } else {
                times.partition_point(|&key_t| key_t <= time) - 1
            };
            let base = key * target_count;
            out.copy_from_slice(&values[base..base + target_count]);
        }
        ClipInterpolation::Linear => {
            if time <= times[0] {
                out.copy_from_slice(&values[..target_count]);
                return;
            }
            if time >= times[last] {
                let base = last * target_count;
                out.copy_from_slice(&values[base..base + target_count]);
                return;
            }
            let idx = times.partition_point(|&key_t| key_t <= time) - 1;
            let frac = (time - times[idx]) / (times[idx + 1] - times[idx]);
            let start_off = idx * target_count;
            let end_off = (idx + 1) * target_count;
            for ((dst, &start_w), &end_w) in out
                .iter_mut()
                .zip(&values[start_off..start_off + target_count])
                .zip(&values[end_off..end_off + target_count])
            {
                *dst = start_w + (end_w - start_w) * frac;
            }
        }
        ClipInterpolation::CubicSpline => {
            let stride = 3 * target_count;
            if time <= times[0] {
                out.copy_from_slice(&values[target_count..2 * target_count]);
                return;
            }
            if time >= times[last] {
                let base = last * stride + target_count;
                out.copy_from_slice(&values[base..base + target_count]);
                return;
            }
            let idx = times.partition_point(|&key_t| key_t <= time) - 1;
            let dt = times[idx + 1] - times[idx];
            let frac = (time - times[idx]) / dt;
            let (h00, h10, h01, h11) = hermite_basis(frac);
            let start_off = idx * stride;
            let end_off = (idx + 1) * stride;
            let start_vals = &values[start_off + target_count..start_off + 2 * target_count];
            let out_tans = &values[start_off + 2 * target_count..start_off + stride];
            let in_tans = &values[end_off..end_off + target_count];
            let end_vals = &values[end_off + target_count..end_off + 2 * target_count];
            for (slot, dst) in out.iter_mut().enumerate() {
                *dst = start_vals[slot] * h00
                    + out_tans[slot] * (dt * h10)
                    + end_vals[slot] * h01
                    + in_tans[slot] * (dt * h11);
            }
        }
    }
}

fn blend_weights_in_place(
    times: &[f32],
    values: &[f32],
    target_count: usize,
    interp: ClipInterpolation,
    time: f32,
    blend: f32,
    dst: &mut [f32],
) {
    let last = times.len() - 1;
    let lerp_slice = |target: &[f32], out: &mut [f32]| {
        for (slot, &end_val) in out.iter_mut().zip(target) {
            *slot += (end_val - *slot) * blend;
        }
    };
    match interp {
        ClipInterpolation::Step => {
            let key = if time <= times[0] {
                0
            } else if time >= times[last] {
                last
            } else {
                times.partition_point(|&key_t| key_t <= time) - 1
            };
            let base = key * target_count;
            lerp_slice(&values[base..base + target_count], dst);
        }
        ClipInterpolation::Linear => {
            if time <= times[0] {
                lerp_slice(&values[..target_count], dst);
                return;
            }
            if time >= times[last] {
                let base = last * target_count;
                lerp_slice(&values[base..base + target_count], dst);
                return;
            }
            let idx = times.partition_point(|&key_t| key_t <= time) - 1;
            let frac = (time - times[idx]) / (times[idx + 1] - times[idx]);
            let start_off = idx * target_count;
            let end_off = (idx + 1) * target_count;
            for ((slot, &start_w), &end_w) in dst
                .iter_mut()
                .zip(&values[start_off..start_off + target_count])
                .zip(&values[end_off..end_off + target_count])
            {
                let end_val = start_w + (end_w - start_w) * frac;
                *slot += (end_val - *slot) * blend;
            }
        }
        ClipInterpolation::CubicSpline => {
            let stride = 3 * target_count;
            if time <= times[0] {
                lerp_slice(&values[target_count..2 * target_count], dst);
                return;
            }
            if time >= times[last] {
                let base = last * stride + target_count;
                lerp_slice(&values[base..base + target_count], dst);
                return;
            }
            let idx = times.partition_point(|&key_t| key_t <= time) - 1;
            let dt = times[idx + 1] - times[idx];
            let frac = (time - times[idx]) / dt;
            let (h00, h10, h01, h11) = hermite_basis(frac);
            let start_off = idx * stride;
            let end_off = (idx + 1) * stride;
            let start_vals = &values[start_off + target_count..start_off + 2 * target_count];
            let out_tans = &values[start_off + 2 * target_count..start_off + stride];
            let in_tans = &values[end_off..end_off + target_count];
            let end_vals = &values[end_off + target_count..end_off + 2 * target_count];
            for (slot, out_val) in dst.iter_mut().enumerate() {
                let target_val = start_vals[slot] * h00
                    + out_tans[slot] * (dt * h10)
                    + end_vals[slot] * h01
                    + in_tans[slot] * (dt * h11);
                *out_val += (target_val - *out_val) * blend;
            }
        }
    }
}

impl FullClip {
    /// Construct a full TRS and morph-weight clip from per-node rest transforms.
    ///
    /// # Errors
    /// Rejects non-positive or non-finite durations, empty or mismatched rest
    /// arrays, non-finite translations or scales, and non-unit rotations.
    pub fn new(
        rest_translations: &[Vec3],
        rest_rotations: &[Quat],
        rest_scales: &[Vec3],
        duration: f32,
        looping: bool,
    ) -> Result<Self> {
        ensure!(
            duration.is_finite() && duration > 0.0,
            "invalid clip duration"
        );
        ensure!(
            !rest_translations.is_empty()
                && rest_translations.len() == rest_rotations.len()
                && rest_translations.len() == rest_scales.len(),
            "expected matching non-empty rest TRS arrays"
        );
        let mut nodes = Vec::with_capacity(rest_translations.len());
        for ((&trans, &rot), &scale) in rest_translations
            .iter()
            .zip(rest_rotations)
            .zip(rest_scales)
        {
            ensure!(
                trans.is_finite() && scale.is_finite(),
                "non-finite rest translation or scale"
            );
            nodes.push(FullNode {
                rest_translation: trans,
                rest_rotation: rotation(rot.to_array())?,
                rest_scale: scale,
                weight_range: 0..0,
                translation: None,
                rotation: None,
                scale: None,
                weights: None,
            });
        }
        Ok(Self {
            duration,
            looping,
            nodes,
            rest_weights: Vec::new(),
            times: Vec::new(),
            vec3_values: Vec::new(),
            vec4_values: Vec::new(),
            weight_values: Vec::new(),
        })
    }

    /// Length of one playback cycle in seconds.
    #[must_use]
    pub fn duration(&self) -> f32 {
        self.duration
    }

    /// Whether playback wraps time into `[0, duration)`.
    #[must_use]
    pub fn is_looping(&self) -> bool {
        self.looping
    }

    /// Number of nodes represented in this clip.
    #[must_use]
    pub fn node_count(&self) -> usize {
        self.nodes.len()
    }

    /// Total number of morph weights across all morphed nodes in this clip.
    #[must_use]
    pub fn weight_count(&self) -> usize {
        self.rest_weights.len()
    }

    /// Slice range inside [`FullPose::weights`] owned by `node`.
    #[must_use]
    pub fn node_weight_range(&self, node: usize) -> Range<usize> {
        self.nodes
            .get(node)
            .map_or(0..0, |entry| entry.weight_range.clone())
    }

    /// Build a [`FullPose`] initialized to this clip's rest TRS and morph weights.
    #[must_use]
    pub fn rest_pose(&self) -> FullPose {
        FullPose {
            translations: self.nodes.iter().map(|n| n.rest_translation).collect(),
            rotations: self.nodes.iter().map(|n| n.rest_rotation).collect(),
            scales: self.nodes.iter().map(|n| n.rest_scale).collect(),
            weights: self.rest_weights.clone(),
        }
    }

    /// Register default rest morph weights for a node before adding its weight track.
    ///
    /// # Errors
    /// Rejects out-of-range nodes, empty or non-finite weight slices, or nodes
    /// whose rest weights were already registered.
    pub fn set_node_rest_weights(&mut self, node: usize, weights: &[f32]) -> Result<()> {
        ensure!(node < self.nodes.len(), "clip node out of range");
        ensure!(
            self.nodes[node].weight_range.is_empty(),
            "duplicate rest morph weights"
        );
        ensure!(
            !weights.is_empty() && weights.iter().all(|w| w.is_finite()),
            "invalid rest morph weights"
        );
        let start = self.rest_weights.len();
        self.rest_weights.extend_from_slice(weights);
        self.nodes[node].weight_range = start..self.rest_weights.len();
        Ok(())
    }

    /// Add one node's translation track (`values` has 1 entry per key for
    /// `Step`/`Linear` and 3 entries `[in_tan, val, out_tan]` per key for `CubicSpline`).
    ///
    /// # Errors
    /// Rejects invalid nodes, duplicate tracks, invalid times, count mismatches,
    /// or non-finite values without mutating the clip.
    pub fn add_translation_track(
        &mut self,
        node: usize,
        times: &[f32],
        values: &[Vec3],
        interpolation: ClipInterpolation,
    ) -> Result<()> {
        self.add_vec3_track(node, times, values, interpolation, true)
    }

    /// Add one node's scale track (`values` has 1 entry per key for
    /// `Step`/`Linear` and 3 entries `[in_tan, val, out_tan]` per key for `CubicSpline`).
    ///
    /// # Errors
    /// Rejects invalid nodes, duplicate tracks, invalid times, count mismatches,
    /// or non-finite values without mutating the clip.
    pub fn add_scale_track(
        &mut self,
        node: usize,
        times: &[f32],
        values: &[Vec3],
        interpolation: ClipInterpolation,
    ) -> Result<()> {
        self.add_vec3_track(node, times, values, interpolation, false)
    }

    fn add_vec3_track(
        &mut self,
        node: usize,
        times: &[f32],
        values: &[Vec3],
        interpolation: ClipInterpolation,
        is_translation: bool,
    ) -> Result<()> {
        ensure!(node < self.nodes.len(), "clip node out of range");
        let occupied = if is_translation {
            self.nodes[node].translation.is_some()
        } else {
            self.nodes[node].scale.is_some()
        };
        ensure!(!occupied, "duplicate clip track");
        validate_key_times(times, self.duration)?;
        let expected = match interpolation {
            ClipInterpolation::Step | ClipInterpolation::Linear => times.len(),
            ClipInterpolation::CubicSpline => times.len() * 3,
        };
        ensure!(values.len() == expected, "clip key value count mismatch");
        ensure!(
            values.iter().all(|v| v.is_finite()),
            "non-finite clip vector value"
        );
        let t_start = self.times.len();
        let v_start = self.vec3_values.len();
        self.times.extend_from_slice(times);
        self.vec3_values.extend_from_slice(values);
        let track = ChannelTrack {
            times: t_start..self.times.len(),
            values: v_start..self.vec3_values.len(),
            interpolation,
        };
        if is_translation {
            self.nodes[node].translation = Some(track);
        } else {
            self.nodes[node].scale = Some(track);
        }
        Ok(())
    }

    /// Add one node's rotation track (`values` holds XYZW `Vec4` keys for
    /// `Step`/`Linear` and `[in_tan, val, out_tan]` triplets per key for `CubicSpline`).
    ///
    /// # Errors
    /// Rejects invalid nodes, duplicate tracks, invalid times, count mismatches,
    /// non-finite tangents, or non-unit rotation key values without mutating the clip.
    pub fn add_rotation_track(
        &mut self,
        node: usize,
        times: &[f32],
        values: &[Vec4],
        interpolation: ClipInterpolation,
    ) -> Result<()> {
        ensure!(node < self.nodes.len(), "clip node out of range");
        ensure!(self.nodes[node].rotation.is_none(), "duplicate clip track");
        validate_key_times(times, self.duration)?;
        let expected = match interpolation {
            ClipInterpolation::Step | ClipInterpolation::Linear => times.len(),
            ClipInterpolation::CubicSpline => times.len() * 3,
        };
        ensure!(values.len() == expected, "clip key value count mismatch");
        let v_start = self.vec4_values.len();
        self.vec4_values.reserve(values.len());
        for (idx, &val) in values.iter().enumerate() {
            let is_quat_value = match interpolation {
                ClipInterpolation::Step | ClipInterpolation::Linear => true,
                ClipInterpolation::CubicSpline => idx % 3 == 1,
            };
            let checked = if is_quat_value {
                match rotation(val.to_array()) {
                    Ok(q) => Vec4::from_array(q.to_array()),
                    Err(err) => {
                        self.vec4_values.truncate(v_start);
                        return Err(err);
                    }
                }
            } else {
                if !val.is_finite() {
                    self.vec4_values.truncate(v_start);
                    anyhow::bail!("non-finite rotation spline tangent");
                }
                val
            };
            self.vec4_values.push(checked);
        }
        let t_start = self.times.len();
        self.times.extend_from_slice(times);
        self.nodes[node].rotation = Some(ChannelTrack {
            times: t_start..self.times.len(),
            values: v_start..self.vec4_values.len(),
            interpolation,
        });
        Ok(())
    }

    /// Add one node's morph-weight track for `target_count` morph targets.
    ///
    /// For `Step`/`Linear`, `values` has `times.len() * target_count` scalars.
    /// For `CubicSpline`, `values` has `3 * times.len() * target_count` scalars
    /// ordered per keyframe as `[in_tangents.., values.., out_tangents..]`.
    ///
    /// # Errors
    /// Rejects invalid nodes, duplicate tracks, zero `target_count`, mismatched
    /// weight counts, invalid times, or non-finite scalars without mutating the clip.
    pub fn add_weights_track(
        &mut self,
        node: usize,
        times: &[f32],
        values: &[f32],
        target_count: usize,
        interpolation: ClipInterpolation,
    ) -> Result<()> {
        ensure!(node < self.nodes.len(), "clip node out of range");
        ensure!(self.nodes[node].weights.is_none(), "duplicate clip track");
        ensure!(target_count > 0, "morph track requires at least one target");
        if !self.nodes[node].weight_range.is_empty() {
            ensure!(
                self.nodes[node].weight_range.len() == target_count,
                "morph weight target count mismatch"
            );
        }
        validate_key_times(times, self.duration)?;
        let factor = match interpolation {
            ClipInterpolation::Step | ClipInterpolation::Linear => 1,
            ClipInterpolation::CubicSpline => 3,
        };
        let expected = times
            .len()
            .checked_mul(target_count)
            .and_then(|n| n.checked_mul(factor))
            .ok_or_else(|| anyhow::anyhow!("morph key count overflow"))?;
        ensure!(values.len() == expected, "clip key value count mismatch");
        ensure!(
            values.iter().all(|v| v.is_finite()),
            "non-finite morph weight key"
        );
        if self.nodes[node].weight_range.is_empty() {
            let w_start = self.rest_weights.len();
            self.rest_weights.resize(w_start + target_count, 0.0);
            self.nodes[node].weight_range = w_start..self.rest_weights.len();
        }
        let t_start = self.times.len();
        let v_start = self.weight_values.len();
        self.times.extend_from_slice(times);
        self.weight_values.extend_from_slice(values);
        self.nodes[node].weights = Some(WeightsTrack {
            times: t_start..self.times.len(),
            values: v_start..self.weight_values.len(),
            target_count,
            interpolation,
        });
        Ok(())
    }

    fn map_time(&self, seconds: f32) -> Result<f32> {
        ensure!(seconds.is_finite(), "invalid clip time");
        Ok(if self.looping {
            seconds.rem_euclid(self.duration)
        } else {
            seconds.clamp(0.0, self.duration)
        })
    }

    fn translation_at(&self, node: &FullNode, time: f32) -> Vec3 {
        let Some(track) = &node.translation else {
            return node.rest_translation;
        };
        eval_vec3(
            &self.times[track.times.clone()],
            &self.vec3_values[track.values.clone()],
            track.interpolation,
            time,
        )
    }

    fn rotation_at(&self, node: &FullNode, time: f32) -> Quat {
        let Some(track) = &node.rotation else {
            return node.rest_rotation;
        };
        eval_quat(
            &self.times[track.times.clone()],
            &self.vec4_values[track.values.clone()],
            track.interpolation,
            time,
        )
    }

    fn scale_at(&self, node: &FullNode, time: f32) -> Vec3 {
        let Some(track) = &node.scale else {
            return node.rest_scale;
        };
        eval_vec3(
            &self.times[track.times.clone()],
            &self.vec3_values[track.values.clone()],
            track.interpolation,
            time,
        )
    }

    fn weights_at(&self, node: &FullNode, time: f32, out: &mut [f32]) {
        if let Some(track) = &node.weights {
            eval_weights_into(
                &self.times[track.times.clone()],
                &self.weight_values[track.values.clone()],
                track.target_count,
                track.interpolation,
                time,
                out,
            );
        } else {
            out.copy_from_slice(&self.rest_weights[node.weight_range.clone()]);
        }
    }

    fn blend_weights_at(&self, node: &FullNode, time: f32, blend: f32, dst: &mut [f32]) {
        if let Some(track) = &node.weights {
            blend_weights_in_place(
                &self.times[track.times.clone()],
                &self.weight_values[track.values.clone()],
                track.target_count,
                track.interpolation,
                time,
                blend,
                dst,
            );
        } else {
            for (slot, &rest) in dst
                .iter_mut()
                .zip(&self.rest_weights[node.weight_range.clone()])
            {
                *slot += (rest - *slot) * blend;
            }
        }
    }

    /// Sample all TRS and morph-weight tracks into a caller-owned [`FullPose`]
    /// without allocating, restoring untracked channels to rest.
    ///
    /// # Errors
    /// Rejects non-finite time or mismatched [`FullPose`] buffer lengths without
    /// modifying `output`.
    pub fn sample(&self, seconds: f32, output: &mut FullPose) -> Result<()> {
        let time = self.map_time(seconds)?;
        ensure!(
            output.translations.len() == self.nodes.len()
                && output.rotations.len() == self.nodes.len()
                && output.scales.len() == self.nodes.len()
                && output.weights.len() == self.rest_weights.len(),
            "full clip pose length mismatch"
        );
        for (idx, node) in self.nodes.iter().enumerate() {
            output.translations[idx] = self.translation_at(node, time);
            output.rotations[idx] = self.rotation_at(node, time);
            output.scales[idx] = self.scale_at(node, time);
            #[cfg(any(feature = "extras", test))]
            if !node.weight_range.is_empty() {
                self.weights_at(node, time, &mut output.weights[node.weight_range.clone()]);
            }
        }
        Ok(())
    }

    /// Crossfade between two independently timed [`FullClip`]s into `output`.
    /// Weight `0.0` produces `self` at `seconds`; weight `1.0` produces `other`
    /// at `other_seconds`. Translations, scales, and morph weights blend linearly
    /// while rotations follow the shortest spherical arc.
    ///
    /// # Errors
    /// Rejects non-finite times, weights outside `0.0..=1.0`, or mismatched node
    /// and morph layouts without modifying `output`.
    pub fn crossfade(
        &self,
        seconds: f32,
        other: &Self,
        other_seconds: f32,
        weight: f32,
        output: &mut FullPose,
    ) -> Result<()> {
        let from_time = self.map_time(seconds)?;
        let to_time = other.map_time(other_seconds)?;
        ensure!((0.0..=1.0).contains(&weight), "invalid clip blend weight");
        ensure!(
            self.nodes.len() == other.nodes.len()
                && self.rest_weights.len() == other.rest_weights.len()
                && output.translations.len() == self.nodes.len()
                && output.rotations.len() == self.nodes.len()
                && output.scales.len() == self.nodes.len()
                && output.weights.len() == self.rest_weights.len()
                && self
                    .nodes
                    .iter()
                    .zip(&other.nodes)
                    .all(|(start_node, end_node)| start_node.weight_range == end_node.weight_range),
            "full clip pose length mismatch"
        );
        for (idx, (start_node, end_node)) in self.nodes.iter().zip(&other.nodes).enumerate() {
            let start_trans = self.translation_at(start_node, from_time);
            let end_trans = other.translation_at(end_node, to_time);
            output.translations[idx] = start_trans.lerp(end_trans, weight);

            let start_rot = self.rotation_at(start_node, from_time);
            let end_rot = other.rotation_at(end_node, to_time);
            output.rotations[idx] = if start_rot == end_rot || weight == 0.0 {
                start_rot
            } else if weight >= 1.0 {
                end_rot
            } else {
                start_rot.slerp(end_rot, weight).normalize()
            };

            let start_scale = self.scale_at(start_node, from_time);
            let end_scale = other.scale_at(end_node, to_time);
            output.scales[idx] = start_scale.lerp(end_scale, weight);

            if !start_node.weight_range.is_empty() {
                let dst = &mut output.weights[start_node.weight_range.clone()];
                if weight >= 1.0 {
                    other.weights_at(end_node, to_time, dst);
                } else {
                    self.weights_at(start_node, from_time, dst);
                    if weight > 0.0 {
                        other.blend_weights_at(end_node, to_time, weight, dst);
                    }
                }
            }
        }
        Ok(())
    }
}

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

#[cfg(all(target_arch = "wasm32", feature = "full"))]
mod browser {
    #[cfg(feature = "extras")]
    use super::RotationInterpolation;
    use std::cell::RefCell;
    use wasm_bindgen::prelude::*;
    use web_sys::js_sys::Float32Array;

    /// Sparse rotation player. Reuse an output `Float32Array` and pass it to
    /// `viewer.poseActor(id, output)` after sampling.
    #[cfg(feature = "extras")]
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

    #[cfg(feature = "extras")]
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

    #[cfg(feature = "extras")]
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

    /// Full `glTF` 2.0 TRS and morph-weight animation player.
    #[wasm_bindgen]
    pub struct FullClip {
        clip: super::FullClip,
        pose: RefCell<super::FullPose>,
        scratch: RefCell<Vec<f32>>,
    }

    #[wasm_bindgen]
    impl FullClip {
        /// Decode one embedded `glTF` 2.0 animation (`STEP`, `LINEAR`, `CUBICSPLINE`,
        /// translation, rotation, scale, and morph weights).
        #[wasm_bindgen(js_name = fromGlb)]
        pub fn from_glb(bytes: &[u8], animation: f64, looping: bool) -> Result<FullClip, JsValue> {
            super::FullClip::from_glb(bytes, index(animation)?, looping)
                .map(Self::wrap)
                .map_err(error)
        }

        /// Length of one cycle in seconds.
        #[wasm_bindgen(getter)]
        pub fn duration(&self) -> f32 {
            self.clip.duration()
        }

        /// Number of nodes in the clip.
        #[wasm_bindgen(getter, js_name = nodeCount)]
        pub fn node_count(&self) -> usize {
            self.clip.node_count()
        }

        /// Total number of morph weights across morphed nodes in this clip.
        #[wasm_bindgen(getter, js_name = weightCount)]
        pub fn weight_count(&self) -> usize {
            self.clip.weight_count()
        }

        /// Copy the last sampled node's local TRS `Mat4` (16 column-major floats).
        #[wasm_bindgen(js_name = nodeMatrix)]
        pub fn node_matrix(&self, node: f64, output: &Float32Array) -> Result<(), JsValue> {
            let idx = index(node)?;
            if !output.is_instance_of::<Float32Array>() || output.length() != 16 {
                return Err(error("expected a Float32Array of length 16"));
            }
            let pose = self.pose.try_borrow().map_err(error)?;
            let mat = pose
                .node_matrix(idx)
                .ok_or_else(|| error("clip node out of range"))?;
            output.copy_from(&mat.to_cols_array());
            Ok(())
        }

        /// Sample at `seconds` and copy any requested channel arrays (pass `null` to skip).
        #[allow(clippy::needless_pass_by_value)]
        pub fn sample(
            &self,
            seconds: f32,
            translations: Option<Float32Array>,
            rotations: Option<Float32Array>,
            scales: Option<Float32Array>,
            weights: Option<Float32Array>,
        ) -> Result<(), JsValue> {
            self.validate_outputs(
                translations.as_ref(),
                rotations.as_ref(),
                scales.as_ref(),
                weights.as_ref(),
            )?;
            let mut pose = self.pose.try_borrow_mut().map_err(error)?;
            self.clip.sample(seconds, &mut pose).map_err(error)?;
            self.copy_pose(
                &pose,
                translations.as_ref(),
                rotations.as_ref(),
                scales.as_ref(),
                weights.as_ref(),
            )
        }

        /// Crossfade from this clip to `other` and copy any requested channel arrays.
        #[allow(clippy::too_many_arguments, clippy::needless_pass_by_value)]
        pub fn crossfade(
            &self,
            seconds: f32,
            other: &FullClip,
            other_seconds: f32,
            weight: f32,
            translations: Option<Float32Array>,
            rotations: Option<Float32Array>,
            scales: Option<Float32Array>,
            weights: Option<Float32Array>,
        ) -> Result<(), JsValue> {
            self.validate_outputs(
                translations.as_ref(),
                rotations.as_ref(),
                scales.as_ref(),
                weights.as_ref(),
            )?;
            let mut pose = self.pose.try_borrow_mut().map_err(error)?;
            self.clip
                .crossfade(seconds, &other.clip, other_seconds, weight, &mut pose)
                .map_err(error)?;
            self.copy_pose(
                &pose,
                translations.as_ref(),
                rotations.as_ref(),
                scales.as_ref(),
                weights.as_ref(),
            )
        }
    }

    impl FullClip {
        fn wrap(clip: super::FullClip) -> Self {
            let scratch_len = 4 * clip.node_count();
            let pose = clip.rest_pose();
            Self {
                clip,
                pose: RefCell::new(pose),
                scratch: RefCell::new(vec![0.0; scratch_len]),
            }
        }

        fn validate_outputs(
            &self,
            translations: Option<&Float32Array>,
            rotations: Option<&Float32Array>,
            scales: Option<&Float32Array>,
            weights: Option<&Float32Array>,
        ) -> Result<(), JsValue> {
            let node_count = self.clip.node_count();
            let weight_count = self.clip.weight_count();
            for (arr, expected, label) in [
                (translations, 3 * node_count, "translations"),
                (rotations, 4 * node_count, "rotations"),
                (scales, 3 * node_count, "scales"),
                (weights, weight_count, "weights"),
            ] {
                if let Some(buf) = arr
                    && (!buf.is_instance_of::<Float32Array>() || buf.length() as usize != expected)
                {
                    return Err(error(format!(
                        "expected a Float32Array of length {expected} for {label}"
                    )));
                }
            }
            Ok(())
        }

        fn copy_pose(
            &self,
            pose: &super::FullPose,
            translations: Option<&Float32Array>,
            rotations: Option<&Float32Array>,
            scales: Option<&Float32Array>,
            weights: Option<&Float32Array>,
        ) -> Result<(), JsValue> {
            let mut scratch = self.scratch.try_borrow_mut().map_err(error)?;
            if let Some(dst) = translations {
                scratch.clear();
                for vec in &pose.translations {
                    scratch.extend_from_slice(&vec.to_array());
                }
                dst.copy_from(&scratch);
            }
            if let Some(dst) = rotations {
                scratch.clear();
                for rot in &pose.rotations {
                    scratch.extend_from_slice(&rot.to_array());
                }
                dst.copy_from(&scratch);
            }
            if let Some(dst) = scales {
                scratch.clear();
                for vec in &pose.scales {
                    scratch.extend_from_slice(&vec.to_array());
                }
                dst.copy_from(&scratch);
            }
            if let Some(dst) = weights {
                dst.copy_from(&pose.weights);
            }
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

    #[test]
    fn full_clip_supports_step_linear_and_cubicspline_trs_and_weights() {
        use super::{ClipInterpolation, FullClip, Vec3, Vec4};

        let mut clip = FullClip::new(
            &[Vec3::ZERO, Vec3::new(1.0, 2.0, 3.0)],
            &[Quat::IDENTITY, Quat::IDENTITY],
            &[Vec3::ONE, Vec3::ONE],
            2.0,
            false,
        )
        .unwrap();
        // STEP translation on node 0.
        clip.add_translation_track(
            0,
            &[0.0, 1.0, 2.0],
            &[Vec3::ZERO, Vec3::X, Vec3::new(3.0, 0.0, 0.0)],
            ClipInterpolation::Step,
        )
        .unwrap();
        // CUBICSPLINE scale on node 0 over [0, 2] with dt = 2, out_tan = (1,0,0), in_tan = (1,0,0):
        // At s = 0.5 (t = 1.0): h00 = 0.5, h10 = 0.125, h01 = 0.5, h11 = -0.125.
        // value = 0.5 * (1,1,1) + 0.125 * 2 * (1,0,0) + 0.5 * (3,1,1) - 0.125 * 2 * (-1,0,0)
        //       = (2 + 0.25 + 0.25, 1, 1) = (2.5, 1, 1).
        clip.add_scale_track(
            0,
            &[0.0, 2.0],
            &[
                Vec3::ZERO,
                Vec3::ONE,
                Vec3::X,
                -Vec3::X,
                Vec3::new(3.0, 1.0, 1.0),
                Vec3::ZERO,
            ],
            ClipInterpolation::CubicSpline,
        )
        .unwrap();
        // CUBICSPLINE rotation on node 0 with zero tangents (smoothstep between 0 and pi/2).
        let rot_end = Quat::from_rotation_z(std::f32::consts::FRAC_PI_2);
        clip.add_rotation_track(
            0,
            &[0.0, 2.0],
            &[
                Vec4::ZERO,
                Vec4::from_array(Quat::IDENTITY.to_array()),
                Vec4::ZERO,
                Vec4::ZERO,
                Vec4::from_array(rot_end.to_array()),
                Vec4::ZERO,
            ],
            ClipInterpolation::CubicSpline,
        )
        .unwrap();
        // CUBICSPLINE morph weights (2 targets) on node 1.
        clip.set_node_rest_weights(1, &[0.1, 0.2]).unwrap();
        clip.add_weights_track(
            1,
            &[0.0, 2.0],
            &[
                0.0, 0.0, // in_tan_0
                0.0, 1.0, // val_0
                0.5, 0.0, // out_tan_0
                -0.5, 0.0, // in_tan_1
                1.0, 0.0, // val_1
                0.0, 0.0, // out_tan_1
            ],
            2,
            ClipInterpolation::CubicSpline,
        )
        .unwrap();

        let mut pose = clip.rest_pose();
        clip.sample(0.75, &mut pose).unwrap();
        assert_eq!(pose.translations[0], Vec3::ZERO);
        assert_eq!(pose.translations[1], Vec3::new(1.0, 2.0, 3.0));

        clip.sample(1.0, &mut pose).unwrap();
        assert_eq!(pose.translations[0], Vec3::X);
        assert!(pose.scales[0].abs_diff_eq(Vec3::new(2.5, 1.0, 1.0), 1e-5));
        let expected_rot = Quat::from_rotation_z(std::f32::consts::FRAC_PI_4);
        assert!(pose.rotations[0].abs_diff_eq(expected_rot, 1e-5));
        // Weight 0 at s=0.5: 0.5*0 + 0.125*2*0.5 + 0.5*1 - 0.125*2*(-0.5) = 0.75
        // Weight 1 at s=0.5: 0.5*1 + 0.5*0 = 0.5
        assert!((pose.weights[0] - 0.75).abs() < 1e-5);
        assert!((pose.weights[1] - 0.5).abs() < 1e-5);

        // Clamping beyond bounds returns exact endpoint values (never tangents).
        clip.sample(-1.0, &mut pose).unwrap();
        assert_eq!(pose.scales[0], Vec3::ONE);
        assert_eq!(pose.weights, vec![0.0, 1.0]);
        clip.sample(5.0, &mut pose).unwrap();
        assert_eq!(pose.scales[0], Vec3::new(3.0, 1.0, 1.0));
        assert_eq!(pose.weights, vec![1.0, 0.0]);
    }

    #[test]
    fn full_clip_crossfade_blends_trs_and_weights_atomically() {
        use super::{ClipInterpolation, FullClip, Vec3, Vec4};

        let mut clip_a =
            FullClip::new(&[Vec3::ZERO], &[Quat::IDENTITY], &[Vec3::ONE], 1.0, true).unwrap();
        let mut clip_b = FullClip::new(
            &[Vec3::new(2.0, 0.0, 0.0)],
            &[Quat::from_rotation_y(std::f32::consts::FRAC_PI_2)],
            &[Vec3::splat(3.0)],
            2.0,
            false,
        )
        .unwrap();
        clip_a
            .add_weights_track(0, &[0.0, 1.0], &[0.0, 1.0], 1, ClipInterpolation::Linear)
            .unwrap();
        clip_b
            .add_weights_track(0, &[0.0, 2.0], &[1.0, 1.0], 1, ClipInterpolation::Linear)
            .unwrap();
        clip_a
            .add_rotation_track(
                0,
                &[0.0, 1.0],
                &[
                    Vec4::from_array(Quat::IDENTITY.to_array()),
                    Vec4::from_array(Quat::IDENTITY.to_array()),
                ],
                ClipInterpolation::Linear,
            )
            .unwrap();

        let mut pose = clip_a.rest_pose();
        clip_a.crossfade(0.5, &clip_b, 1.0, 0.5, &mut pose).unwrap();
        assert!(pose.translations[0].abs_diff_eq(Vec3::X, 1e-5));
        assert!(pose.scales[0].abs_diff_eq(Vec3::splat(2.0), 1e-5));
        assert!(
            pose.rotations[0].abs_diff_eq(Quat::from_rotation_y(std::f32::consts::FRAC_PI_4), 1e-5)
        );
        // clip_a weight at t=0.5 is 0.5, clip_b is 1.0 -> midpoint is 0.75.
        assert!((pose.weights[0] - 0.75).abs() < 1e-5);

        let snapshot = pose.clone();
        assert!(
            clip_a
                .crossfade(f32::NAN, &clip_b, 0.0, 0.5, &mut pose)
                .is_err()
        );
        assert!(clip_a.crossfade(0.0, &clip_b, 0.0, 1.5, &mut pose).is_err());
        assert_eq!(pose, snapshot);
    }
}
