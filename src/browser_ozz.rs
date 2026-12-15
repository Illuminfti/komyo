//! WebAssembly (`wasm-bindgen`) entrypoints for the Komyo `ozz-animation` runtime (`web/pkg-ozz`).
#![allow(clippy::missing_errors_doc)]

use wasm_bindgen::prelude::*;

use crate::ozz::{OzzAnimation, SamplingContext, SamplingJob, SoaTransform, sample_clip};

fn js_err(err: impl std::fmt::Display) -> JsValue {
    JsValue::from_str(&err.to_string())
}

/// Sample an official `ozz-animation` v7 little-endian clip into a track-major `Float32Array`:
/// `joints * frames * 4` XYZW rotations in Ozz skeleton DFS order followed by `frames * 3` root XYZ
/// translations, with both endpoints (`0.0` and `1.0`) included.
#[wasm_bindgen(js_name = sampleClip)]
#[allow(clippy::cast_possible_truncation)]
pub fn sample_clip_wasm(
    ozz_bytes: &[u8],
    joints: u32,
    frames: u16,
    duration_seconds: f32,
) -> Result<Vec<f32>, JsValue> {
    let mut out = Vec::new();
    sample_clip(
        ozz_bytes,
        joints as usize,
        frames,
        duration_seconds,
        &mut out,
    )
    .map_err(js_err)?;
    Ok(out)
}

/// Persistent reusable Ozz animation clip handle with an internal `SamplingContext`
/// for zero-allocation per-frame playback at arbitrary normalized ratios `[0.0, 1.0]`.
#[wasm_bindgen]
pub struct OzzClip {
    anim: OzzAnimation,
    ctx: SamplingContext,
    pose: Vec<SoaTransform>,
}

#[wasm_bindgen]
impl OzzClip {
    /// Load an `ozz-animation` v7 little-endian binary clip.
    #[wasm_bindgen(constructor)]
    pub fn new(ozz_bytes: &[u8]) -> Result<Self, JsValue> {
        let anim = OzzAnimation::from_ozz_bytes(ozz_bytes).map_err(js_err)?;
        let ctx = SamplingContext::from_animation(&anim);
        let pose = vec![SoaTransform::IDENTITY; anim.num_soa_tracks()];
        Ok(Self { anim, ctx, pose })
    }

    #[must_use]
    pub fn duration(&self) -> f32 {
        self.anim.duration()
    }

    #[wasm_bindgen(js_name = numTracks)]
    #[must_use]
    #[allow(clippy::cast_possible_truncation)]
    pub fn num_tracks(&self) -> u32 {
        self.anim.num_tracks() as u32
    }

    #[must_use]
    pub fn name(&self) -> String {
        self.anim.name().to_owned()
    }

    /// Evaluate all joint rotations at normalized `ratio` (`[0.0, 1.0]`).
    /// Returns `numTracks * 4` XYZW floats followed by `3` root XYZ translation floats.
    #[wasm_bindgen(js_name = sampleAt)]
    pub fn sample_at(&mut self, ratio: f32) -> Result<Vec<f32>, JsValue> {
        SamplingJob::run(&self.anim, &mut self.ctx, ratio, &mut self.pose).map_err(js_err)?;
        let n = self.anim.num_tracks();
        let mut out = Vec::with_capacity(n * 4 + 3);
        for j in 0..n {
            let q = self.pose[j / 4].rotation.quat(j % 4);
            out.extend_from_slice(&q.to_array());
        }
        let root_t = self.pose[0].translation.vec3(0);
        out.extend_from_slice(&root_t.to_array());
        Ok(out)
    }

    /// Evaluate full TRS (`numTracks * 10`: `[tx, ty, tz, rx, ry, rz, rw, sx, sy, sz]` per joint).
    #[wasm_bindgen(js_name = sampleTrsAt)]
    pub fn sample_trs_at(&mut self, ratio: f32) -> Result<Vec<f32>, JsValue> {
        SamplingJob::run(&self.anim, &mut self.ctx, ratio, &mut self.pose).map_err(js_err)?;
        let n = self.anim.num_tracks();
        let mut out = Vec::with_capacity(n * 10);
        for j in 0..n {
            let soa = &self.pose[j / 4];
            let lane = j % 4;
            out.extend_from_slice(&soa.translation.vec3(lane).to_array());
            out.extend_from_slice(&soa.rotation.quat(lane).to_array());
            out.extend_from_slice(&soa.scale.vec3(lane).to_array());
        }
        Ok(out)
    }
}
