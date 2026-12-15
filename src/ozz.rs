//! Pure safe Rust (`#![forbid(unsafe_code)]`) implementation of the `ozz-animation`
//! (`0.17.0` archive v7 little-endian) skeletal animation runtime & `SoA` math pipeline.

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::doc_markdown,
    clippy::needless_range_loop,
    clippy::too_many_lines
)]
//!
//! Features:
//! - Bit-exact `ozz-animation` archive v7 little-endian binary loader (`OzzAnimation::from_ozz_bytes`),
//!   including 16-bit half-float `Float3Key`, 48-bit smallest-3 `QuaternionKey`, `u8`/`u16` key ratios,
//!   and `gv4` variable-length iframe seek caches (`SamplingContext` + `SamplingJob`).
//! - `ozz-skeleton` archive v2 loader (`OzzSkeleton::from_ozz_bytes`) + direct construction from
//!   Komyo [`crate::Rig`] (`OzzSkeleton::from_rig`) and procedural/keyframe clips.
//! - 4-wide Structure-of-Arrays (`SoaTransform`) auto-vectorizing cleanly to WASM `simd128` / x86 SSE/AVX.
//! - Multi-layer `BlendingJob` (base + partial per-joint masks + additive layers + rest-pose threshold).
//! - Hierarchical `LocalToModelJob` + GPU skinning palette builder.
//! - Analytical `IkTwoBoneJob` (pole vector, hinge axis, twist, softness) and `IkAimJob` (look-at / turret / head aim).
//! - Direct `sample_clip` track-major XYZW + root XYZ extractor matching Bunny Brawl's Ozz clip contract.

use anyhow::{Result, ensure};
use glam::{Mat4, Quat, Vec3, Vec4};

const MAX_OZZ_ARCHIVE_BYTES: usize = 2 * 1024 * 1024;
const OZZ_ANIMATION_HEADER: &[u8; 19] = b"\x01ozz-animation\0\x07\0\0\0";
const OZZ_SKELETON_HEADER: &[u8; 18] = b"\x01ozz-skeleton\0\x02\0\0\0";

/// 4-wide Structure-of-Arrays 3D vector (auto-vectorizes to 128-bit SIMD lanes).
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SoaVec3 {
    pub x: [f32; 4],
    pub y: [f32; 4],
    pub z: [f32; 4],
}

impl SoaVec3 {
    pub const ZERO: Self = Self::splat(0.0);
    pub const ONE: Self = Self::splat(1.0);

    #[inline]
    #[must_use]
    pub const fn splat(v: f32) -> Self {
        Self {
            x: [v; 4],
            y: [v; 4],
            z: [v; 4],
        }
    }

    #[inline]
    #[must_use]
    pub const fn vec3(&self, lane: usize) -> Vec3 {
        Vec3::new(self.x[lane], self.y[lane], self.z[lane])
    }

    #[inline]
    pub fn set_vec3(&mut self, lane: usize, v: Vec3) {
        self.x[lane] = v.x;
        self.y[lane] = v.y;
        self.z[lane] = v.z;
    }

    #[inline]
    #[must_use]
    pub fn lerp(a: &Self, b: &Self, t: [f32; 4]) -> Self {
        let mut out = Self::ZERO;
        for i in 0..4 {
            out.x[i] = a.x[i] + (b.x[i] - a.x[i]) * t[i];
            out.y[i] = a.y[i] + (b.y[i] - a.y[i]) * t[i];
            out.z[i] = a.z[i] + (b.z[i] - a.z[i]) * t[i];
        }
        out
    }
}

/// 4-wide Structure-of-Arrays unit quaternion (`x, y, z, w`).
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SoaQuat {
    pub x: [f32; 4],
    pub y: [f32; 4],
    pub z: [f32; 4],
    pub w: [f32; 4],
}

impl SoaQuat {
    pub const IDENTITY: Self = Self {
        x: [0.0; 4],
        y: [0.0; 4],
        z: [0.0; 4],
        w: [1.0; 4],
    };

    #[inline]
    #[must_use]
    pub const fn quat(&self, lane: usize) -> Quat {
        Quat::from_xyzw(self.x[lane], self.y[lane], self.z[lane], self.w[lane])
    }

    #[inline]
    pub fn set_quat(&mut self, lane: usize, q: Quat) {
        self.x[lane] = q.x;
        self.y[lane] = q.y;
        self.z[lane] = q.z;
        self.w[lane] = q.w;
    }

    /// Shortest-path 4-lane normalized linear interpolation (matching `ozz::math::NLerp`).
    #[inline]
    #[must_use]
    pub fn nlerp(a: &Self, b: &Self, t: [f32; 4]) -> Self {
        let mut out = Self::IDENTITY;
        for i in 0..4 {
            let dot = a.x[i] * b.x[i] + a.y[i] * b.y[i] + a.z[i] * b.z[i] + a.w[i] * b.w[i];
            let s = if dot < 0.0 { -1.0_f32 } else { 1.0_f32 };
            let bx = b.x[i] * s;
            let by = b.y[i] * s;
            let bz = b.z[i] * s;
            let bw = b.w[i] * s;
            let ti = t[i];
            let rx = a.x[i] + (bx - a.x[i]) * ti;
            let ry = a.y[i] + (by - a.y[i]) * ti;
            let rz = a.z[i] + (bz - a.z[i]) * ti;
            let rw = a.w[i] + (bw - a.w[i]) * ti;
            let len_sq = rx * rx + ry * ry + rz * rz + rw * rw;
            if len_sq > 1e-24 {
                let inv = len_sq.sqrt().recip();
                out.x[i] = rx * inv;
                out.y[i] = ry * inv;
                out.z[i] = rz * inv;
                out.w[i] = rw * inv;
            }
        }
        out
    }

    /// 4-lane quaternion multiplication `a * b`.
    #[inline]
    #[must_use]
    pub fn mul(a: &Self, b: &Self) -> Self {
        let mut out = Self::IDENTITY;
        for i in 0..4 {
            out.x[i] = a.w[i] * b.x[i] + a.x[i] * b.w[i] + a.y[i] * b.z[i] - a.z[i] * b.y[i];
            out.y[i] = a.w[i] * b.y[i] - a.x[i] * b.z[i] + a.y[i] * b.w[i] + a.z[i] * b.x[i];
            out.z[i] = a.w[i] * b.z[i] + a.x[i] * b.y[i] - a.y[i] * b.x[i] + a.z[i] * b.w[i];
            out.w[i] = a.w[i] * b.w[i] - a.x[i] * b.x[i] - a.y[i] * b.y[i] - a.z[i] * b.z[i];
        }
        out
    }

    #[inline]
    #[must_use]
    pub fn normalized(&self) -> Self {
        let mut out = *self;
        for i in 0..4 {
            let len_sq = out.x[i] * out.x[i]
                + out.y[i] * out.y[i]
                + out.z[i] * out.z[i]
                + out.w[i] * out.w[i];
            if len_sq > 1e-24 {
                let inv = len_sq.sqrt().recip();
                out.x[i] *= inv;
                out.y[i] *= inv;
                out.z[i] *= inv;
                out.w[i] *= inv;
            } else {
                out.x[i] = 0.0;
                out.y[i] = 0.0;
                out.z[i] = 0.0;
                out.w[i] = 1.0;
            }
        }
        out
    }
}

/// 4-wide SoA joint local transform (translation, rotation, scale).
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SoaTransform {
    pub translation: SoaVec3,
    pub rotation: SoaQuat,
    pub scale: SoaVec3,
}

impl SoaTransform {
    pub const IDENTITY: Self = Self {
        translation: SoaVec3::ZERO,
        rotation: SoaQuat::IDENTITY,
        scale: SoaVec3::ONE,
    };

    #[inline]
    #[must_use]
    pub fn lane_mat4(&self, lane: usize) -> Mat4 {
        Mat4::from_scale_rotation_translation(
            self.scale.vec3(lane),
            self.rotation.quat(lane),
            self.translation.vec3(lane),
        )
    }
}

impl Default for SoaTransform {
    fn default() -> Self {
        Self::IDENTITY
    }
}

/// Exact IEEE-754 binary16 (half float) to `f32` conversion (zero `unsafe`).
#[inline]
#[must_use]
pub fn f16_to_f32(bits: u16) -> f32 {
    let sign = u32::from(bits & 0x8000) << 16;
    let exp = u32::from((bits >> 10) & 0x1F);
    let mant = u32::from(bits & 0x03FF);
    let f_bits = if exp == 0 {
        if mant == 0 {
            sign
        } else {
            // Subnormal half float -> normalize.
            let mut m = mant;
            let mut e = 127_u32 - 14;
            while (m & 0x0400) == 0 {
                m <<= 1;
                e -= 1;
            }
            m &= 0x03FF;
            sign | (e << 23) | (m << 13)
        }
    } else if exp == 31 {
        sign | 0x7F80_0000 | (mant << 13)
    } else {
        sign | ((exp + (127 - 15)) << 23) | (mant << 13)
    };
    f32::from_bits(f_bits)
}

/// Exact `f32` to IEEE-754 binary16 conversion (round-to-nearest-even).
#[inline]
#[must_use]
pub fn f32_to_f16(v: f32) -> u16 {
    let bits = v.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32;
    let mant = bits & 0x007F_FFFF;
    if exp == 255 {
        // Inf or NaN
        let h_mant = if mant == 0 {
            0
        } else {
            ((mant >> 13) as u16).max(1)
        };
        return sign | 0x7C00 | h_mant;
    }
    let unbiased = exp - 127 + 15;
    if unbiased >= 31 {
        return sign | 0x7C00;
    }
    if unbiased <= 0 {
        if unbiased < -10 {
            return sign;
        }
        let m = (mant | 0x0080_0000) >> (14 - unbiased);
        return sign | (m as u16);
    }
    let rounded = (mant + 0x0000_1000) >> 13;
    if rounded >= 0x0400 {
        return sign | (((unbiased + 1) as u16) << 10);
    }
    sign | ((unbiased as u16) << 10) | (rounded as u16)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Float3Key([u16; 3]);

impl Float3Key {
    #[inline]
    fn decompress(self) -> Vec3 {
        Vec3::new(
            f16_to_f32(self.0[0]),
            f16_to_f32(self.0[1]),
            f16_to_f32(self.0[2]),
        )
    }

    #[inline]
    fn compress(v: Vec3) -> Self {
        Self([f32_to_f16(v.x), f32_to_f16(v.y), f32_to_f16(v.z)])
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct QuaternionKey([u16; 3]);

impl QuaternionKey {
    /// Exact `ozz 0.17.0` 48-bit smallest-3 quaternion decompression.
    #[inline]
    #[allow(clippy::cast_precision_loss)]
    fn decompress(self) -> Quat {
        const MAPPING: [[usize; 4]; 4] = [[0, 0, 1, 2], [0, 0, 1, 2], [0, 1, 0, 2], [0, 1, 2, 0]];
        const SCALE: f32 = core::f32::consts::SQRT_2 / 32767.0;
        const OFFSET: f32 = -core::f32::consts::SQRT_2 / 2.0;

        let packed: u32 = (u32::from(self.0[0]) >> 3)
            | (u32::from(self.0[1]) << 13)
            | (u32::from(self.0[2]) << 29);
        let largest = usize::from(self.0[0] & 0x3);
        let sign = (self.0[0] >> 2) & 0x1;
        let value = [
            packed & 0x7FFF,
            (packed >> 15) & 0x7FFF,
            u32::from(self.0[2]) >> 1,
        ];
        let mask = MAPPING[largest];
        let mut cpnt = [
            SCALE * (value[mask[0]] as f32) + OFFSET,
            SCALE * (value[mask[1]] as f32) + OFFSET,
            SCALE * (value[mask[2]] as f32) + OFFSET,
            SCALE * (value[mask[3]] as f32) + OFFSET,
        ];
        cpnt[largest] = 0.0;
        let dot = cpnt[0] * cpnt[0] + cpnt[1] * cpnt[1] + cpnt[2] * cpnt[2] + cpnt[3] * cpnt[3];
        let w0 = (1.0_f32 - dot).max(0.0).sqrt();
        cpnt[largest] = if sign == 0 { w0 } else { -w0 };
        Quat::from_xyzw(cpnt[0], cpnt[1], cpnt[2], cpnt[3])
    }

    #[inline]
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    fn compress(q: Quat) -> Self {
        const INV_SCALE: f32 = 32767.0 / core::f32::consts::SQRT_2;
        const OFFSET: f32 = -core::f32::consts::SQRT_2 / 2.0;

        let q = q.normalize();
        let c = [q.x, q.y, q.z, q.w];
        let mut largest = 0_usize;
        let mut max_abs = c[0].abs();
        for i in 1..4 {
            let a = c[i].abs();
            if a > max_abs {
                max_abs = a;
                largest = i;
            }
        }
        let sign: u16 = u16::from(c[largest].is_sign_negative());
        let mut vals = [0_u32; 3];
        let mut vi = 0;
        for (i, &v) in c.iter().enumerate() {
            if i == largest {
                continue;
            }
            let qv = ((v - OFFSET) * INV_SCALE).round().clamp(0.0, 32767.0) as u32;
            vals[vi] = qv;
            vi += 1;
        }
        let v0 = vals[0];
        let v1 = vals[1];
        let v2 = vals[2];
        let packed = (v0 & 0x7FFF) | ((v1 & 0x7FFF) << 15);
        let w0 = ((largest as u16) & 0x3) | (sign << 2) | (((packed & 0x1FFF) as u16) << 3);
        let w1 = ((packed >> 13) & 0xFFFF) as u16;
        let w2 = (((packed >> 29) & 0x1) as u16) | (((v2 & 0x7FFF) as u16) << 1);
        Self([w0, w1, w2])
    }
}

struct LeReader<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> LeReader<'a> {
    const fn new(bytes: &'a [u8]) -> Self {
        Self { bytes, pos: 0 }
    }

    fn remaining(&self) -> usize {
        self.bytes.len().saturating_sub(self.pos)
    }

    fn read_u8(&mut self) -> Result<u8> {
        ensure!(self.pos < self.bytes.len(), "ozz archive truncated (u8)");
        let v = self.bytes[self.pos];
        self.pos += 1;
        Ok(v)
    }

    fn read_u16(&mut self) -> Result<u16> {
        ensure!(self.remaining() >= 2, "ozz archive truncated (u16)");
        let v = u16::from_le_bytes([self.bytes[self.pos], self.bytes[self.pos + 1]]);
        self.pos += 2;
        Ok(v)
    }

    fn read_i16(&mut self) -> Result<i16> {
        Ok(self.read_u16()?.cast_signed())
    }

    fn read_u32(&mut self) -> Result<u32> {
        ensure!(self.remaining() >= 4, "ozz archive truncated (u32)");
        let v = u32::from_le_bytes([
            self.bytes[self.pos],
            self.bytes[self.pos + 1],
            self.bytes[self.pos + 2],
            self.bytes[self.pos + 3],
        ]);
        self.pos += 4;
        Ok(v)
    }

    fn read_f32(&mut self) -> Result<f32> {
        Ok(f32::from_bits(self.read_u32()?))
    }

    fn read_bytes(&mut self, len: usize) -> Result<&'a [u8]> {
        ensure!(self.remaining() >= len, "ozz archive truncated (bytes)");
        let s = &self.bytes[self.pos..self.pos + len];
        self.pos += len;
        Ok(s)
    }

    fn read_cstr(&mut self) -> Result<&'a str> {
        let start = self.pos;
        while self.pos < self.bytes.len() && self.bytes[self.pos] != 0 {
            self.pos += 1;
        }
        ensure!(self.pos < self.bytes.len(), "ozz archive unterminated tag");
        let s = std::str::from_utf8(&self.bytes[start..self.pos])
            .map_err(|_| anyhow::anyhow!("invalid UTF-8 in ozz tag"))?;
        self.pos += 1;
        Ok(s)
    }

    fn read_vec_f32(&mut self, n: usize) -> Result<Vec<f32>> {
        ensure!(
            self.remaining() >= n.saturating_mul(4),
            "ozz archive truncated (f32[])"
        );
        let mut out = Vec::with_capacity(n);
        for _ in 0..n {
            out.push(self.read_f32()?);
        }
        Ok(out)
    }

    fn read_vec_u16(&mut self, n: usize) -> Result<Vec<u16>> {
        ensure!(
            self.remaining() >= n.saturating_mul(2),
            "ozz archive truncated (u16[])"
        );
        let mut out = Vec::with_capacity(n);
        for _ in 0..n {
            out.push(self.read_u16()?);
        }
        Ok(out)
    }

    fn read_vec_u32(&mut self, n: usize) -> Result<Vec<u32>> {
        ensure!(
            self.remaining() >= n.saturating_mul(4),
            "ozz archive truncated (u32[])"
        );
        let mut out = Vec::with_capacity(n);
        for _ in 0..n {
            out.push(self.read_u32()?);
        }
        Ok(out)
    }

    fn read_ratios(&mut self, n: usize, is_u8: bool) -> Result<Vec<u16>> {
        if is_u8 {
            let b = self.read_bytes(n)?;
            Ok(b.iter().map(|&x| u16::from(x)).collect())
        } else {
            self.read_vec_u16(n)
        }
    }

    fn read_float3_keys(&mut self, n: usize) -> Result<Vec<Float3Key>> {
        ensure!(
            self.remaining() >= n.saturating_mul(6),
            "ozz archive truncated (Float3Key[])"
        );
        let mut out = Vec::with_capacity(n);
        for _ in 0..n {
            out.push(Float3Key([
                self.read_u16()?,
                self.read_u16()?,
                self.read_u16()?,
            ]));
        }
        Ok(out)
    }

    fn read_quat_keys(&mut self, n: usize) -> Result<Vec<QuaternionKey>> {
        ensure!(
            self.remaining() >= n.saturating_mul(6),
            "ozz archive truncated (QuaternionKey[])"
        );
        let mut out = Vec::with_capacity(n);
        for _ in 0..n {
            out.push(QuaternionKey([
                self.read_u16()?,
                self.read_u16()?,
                self.read_u16()?,
            ]));
        }
        Ok(out)
    }
}

#[derive(Clone, Debug)]
struct KeyframeChannel<K> {
    ratios: Vec<u16>,
    previouses: Vec<u16>,
    iframe_interval: f32,
    iframe_entries: Vec<u8>,
    iframe_desc: Vec<u32>,
    keys: Vec<K>,
}

impl<K> KeyframeChannel<K> {
    fn validate(&self, num_soa_aligned_tracks: usize, timepoints_len: usize) -> Result<()> {
        let count = self.keys.len();
        ensure!(
            self.ratios.len() == count && self.previouses.len() == count,
            "ozz channel length mismatch"
        );
        ensure!(
            count >= num_soa_aligned_tracks * 2,
            "ozz channel has fewer keys than 2 * num_soa_aligned_tracks"
        );
        for &r in &self.ratios {
            ensure!(
                usize::from(r) < timepoints_len,
                "ozz key ratio index out of bounds"
            );
        }
        for (i, &prev) in self.previouses.iter().enumerate() {
            let p = usize::from(prev);
            ensure!(p <= i, "ozz previous delta exceeds key index");
            if i >= num_soa_aligned_tracks {
                ensure!(p > 0, "ozz right key previous delta must be positive");
            }
        }
        ensure!(
            self.iframe_desc.len().is_multiple_of(2),
            "ozz iframe_desc length must be even"
        );
        if !self.iframe_desc.is_empty() {
            ensure!(
                self.iframe_interval.is_finite() && self.iframe_interval > 0.0,
                "ozz iframe_interval must be positive finite"
            );
            let mut scratch = vec![0_u32; num_soa_aligned_tracks];
            for pair in self.iframe_desc.chunks_exact(2) {
                let offset = pair[0] as usize;
                let last_key = pair[1] as usize;
                ensure!(
                    offset < self.iframe_entries.len(),
                    "ozz iframe offset out of bounds"
                );
                ensure!(
                    last_key + 1 >= num_soa_aligned_tracks * 2 && last_key < count,
                    "ozz iframe next key out of bounds"
                );
                decode_gv4_stream_checked(&self.iframe_entries[offset..], &mut scratch)?;
                for &entry in &scratch {
                    let e = entry as usize;
                    ensure!(
                        e >= num_soa_aligned_tracks && e < count,
                        "ozz iframe decoded entry out of bounds"
                    );
                }
            }
        }
        Ok(())
    }
}

/// Safe bounds-checked `gv4` group-varint-4 decoder matching upstream `ozz::animation::offline::gv4`.
fn decode_gv4_stream_checked(mut buf: &[u8], out: &mut [u32]) -> Result<()> {
    const MASK: [u32; 4] = [0xFF, 0xFFFF, 0xFF_FFFF, 0xFFFF_FFFF];
    ensure!(
        out.len().is_multiple_of(4),
        "gv4 output must be multiple of 4"
    );
    for chunk in out.chunks_exact_mut(4) {
        ensure!(!buf.is_empty(), "gv4 stream truncated at prefix");
        let prefix = buf[0];
        buf = &buf[1..];
        for (lane, dst) in chunk.iter_mut().enumerate() {
            let k = usize::from((prefix >> (lane * 2)) & 0x3);
            let nbytes = k + 1;
            ensure!(buf.len() >= nbytes, "gv4 stream truncated at payload");
            let mut raw = [0_u8; 4];
            raw[..nbytes].copy_from_slice(&buf[..nbytes]);
            *dst = u32::from_le_bytes(raw) & MASK[k];
            buf = &buf[nbytes..];
        }
    }
    Ok(())
}

/// Runtime `ozz-animation` clip (`0.17.0` archive v7 little-endian).
#[derive(Clone, Debug)]
pub struct OzzAnimation {
    runtime_id: u32,
    duration: f32,
    num_tracks: usize,
    name: String,
    timepoints: Vec<f32>,
    translations: KeyframeChannel<Float3Key>,
    rotations: KeyframeChannel<QuaternionKey>,
    scales: KeyframeChannel<Float3Key>,
}

static NEXT_ANIM_RUNTIME_ID: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(1);

impl OzzAnimation {
    /// Parse an official `ozz-animation` v7 little-endian binary archive with full envelope & bounds validation.
    ///
    /// # Errors
    /// Returns an error if the archive header, version, counts, or key/iframe indices are invalid.
    pub fn from_ozz_bytes(bytes: &[u8]) -> Result<Self> {
        ensure!(
            (71..=MAX_OZZ_ARCHIVE_BYTES).contains(&bytes.len()),
            "ozz animation size out of bounds ({})",
            bytes.len()
        );
        ensure!(
            bytes.starts_with(OZZ_ANIMATION_HEADER),
            "expected ozz-animation v7 little-endian archive header"
        );
        // Bounds-check all 11 header counts before allocating.
        for c in bytes[27..71].chunks_exact(4) {
            let count = u32::from_le_bytes([c[0], c[1], c[2], c[3]]) as usize;
            ensure!(
                count <= bytes.len(),
                "ozz header count {count} exceeds archive length"
            );
        }

        let mut r = LeReader::new(bytes);
        let endian = r.read_u8()?;
        ensure!(endian == 1, "ozz archive must be little-endian");
        let tag = r.read_cstr()?;
        ensure!(tag == "ozz-animation", "unexpected ozz tag: {tag}");
        let version = r.read_u32()?;
        ensure!(
            version == 7,
            "unsupported ozz-animation version {version} (expected 7)"
        );

        let duration = r.read_f32()?;
        let num_tracks = r.read_u32()? as usize;
        let name_len = r.read_u32()? as usize;
        let timepoints_count = r.read_u32()? as usize;
        let translations_count = r.read_u32()? as usize;
        let rotations_count = r.read_u32()? as usize;
        let scales_count = r.read_u32()? as usize;
        let t_iframe_entries_count = r.read_u32()? as usize;
        let t_iframe_desc_count = r.read_u32()? as usize;
        let r_iframe_entries_count = r.read_u32()? as usize;
        let r_iframe_desc_count = r.read_u32()? as usize;
        let s_iframe_entries_count = r.read_u32()? as usize;
        let s_iframe_desc_count = r.read_u32()? as usize;

        ensure!(
            duration.is_finite() && duration > 0.0,
            "ozz animation duration must be positive finite"
        );
        ensure!(
            (1..=1024).contains(&num_tracks),
            "ozz track count {num_tracks} out of range [1, 1024]"
        );
        ensure!(timepoints_count >= 2, "ozz timepoints_count must be >= 2");

        let name = if name_len > 0 {
            let nb = r.read_bytes(name_len)?;
            String::from_utf8(nb.to_vec())
                .map_err(|_| anyhow::anyhow!("invalid UTF-8 in ozz animation name"))?
        } else {
            String::new()
        };

        let timepoints = r.read_vec_f32(timepoints_count)?;
        ensure!(
            timepoints.iter().all(|t| t.is_finite()),
            "non-finite ozz timepoint"
        );
        let is_ratio_u8 = u8::try_from(timepoints_count).is_ok();

        let t_ratios = r.read_ratios(translations_count, is_ratio_u8)?;
        let t_previouses = r.read_vec_u16(translations_count)?;
        let t_iframe_entries = r.read_bytes(t_iframe_entries_count)?.to_vec();
        let t_iframe_desc = r.read_vec_u32(t_iframe_desc_count)?;
        let t_iframe_interval = r.read_f32()?;
        let t_keys = r.read_float3_keys(translations_count)?;

        let r_ratios = r.read_ratios(rotations_count, is_ratio_u8)?;
        let r_previouses = r.read_vec_u16(rotations_count)?;
        let r_iframe_entries = r.read_bytes(r_iframe_entries_count)?.to_vec();
        let r_iframe_desc = r.read_vec_u32(r_iframe_desc_count)?;
        let r_iframe_interval = r.read_f32()?;
        let r_keys = r.read_quat_keys(rotations_count)?;

        let s_ratios = r.read_ratios(scales_count, is_ratio_u8)?;
        let s_previouses = r.read_vec_u16(scales_count)?;
        let s_iframe_entries = r.read_bytes(s_iframe_entries_count)?.to_vec();
        let s_iframe_desc = r.read_vec_u32(s_iframe_desc_count)?;
        let s_iframe_interval = r.read_f32()?;
        let s_keys = r.read_float3_keys(scales_count)?;

        let aligned_tracks = num_tracks.next_multiple_of(4);
        let translations = KeyframeChannel {
            ratios: t_ratios,
            previouses: t_previouses,
            iframe_interval: t_iframe_interval,
            iframe_entries: t_iframe_entries,
            iframe_desc: t_iframe_desc,
            keys: t_keys,
        };
        let rotations = KeyframeChannel {
            ratios: r_ratios,
            previouses: r_previouses,
            iframe_interval: r_iframe_interval,
            iframe_entries: r_iframe_entries,
            iframe_desc: r_iframe_desc,
            keys: r_keys,
        };
        let scales = KeyframeChannel {
            ratios: s_ratios,
            previouses: s_previouses,
            iframe_interval: s_iframe_interval,
            iframe_entries: s_iframe_entries,
            iframe_desc: s_iframe_desc,
            keys: s_keys,
        };

        translations.validate(aligned_tracks, timepoints.len())?;
        rotations.validate(aligned_tracks, timepoints.len())?;
        scales.validate(aligned_tracks, timepoints.len())?;

        Ok(Self {
            runtime_id: NEXT_ANIM_RUNTIME_ID.fetch_add(1, std::sync::atomic::Ordering::Relaxed),
            duration,
            num_tracks,
            name,
            timepoints,
            translations,
            rotations,
            scales,
        })
    }

    /// Build an `OzzAnimation` directly from dense uniform-rate joint frames (for procedural clips,
    /// tests, or converting glTF/VRM animations into SoA runtime tracks).
    ///
    /// `rotations`: `frames * num_tracks` quaternions (frame-major: `frame * num_tracks + track`).
    /// `translations`: optional `frames * num_tracks` Vec3s (defaults to `Vec3::ZERO`).
    /// `scales`: optional `frames * num_tracks` Vec3s (defaults to `Vec3::ONE`).
    ///
    /// # Errors
    /// Returns an error if arguments are empty or mismatched.
    #[allow(clippy::cast_possible_truncation, clippy::cast_precision_loss)]
    pub fn from_dense_frames(
        name: impl Into<String>,
        duration: f32,
        num_tracks: usize,
        frames: usize,
        rotations_in: &[Quat],
        translations_in: Option<&[Vec3]>,
        scales_in: Option<&[Vec3]>,
    ) -> Result<Self> {
        ensure!(
            duration.is_finite() && duration > 0.0,
            "duration must be positive finite"
        );
        ensure!((1..=1024).contains(&num_tracks), "num_tracks out of range");
        ensure!((2..=4096).contains(&frames), "frames out of range");
        ensure!(
            rotations_in.len() == frames * num_tracks,
            "rotations length mismatch"
        );
        if let Some(t) = translations_in {
            ensure!(
                t.len() == frames * num_tracks,
                "translations length mismatch"
            );
        }
        if let Some(s) = scales_in {
            ensure!(s.len() == frames * num_tracks, "scales length mismatch");
        }

        let aligned = num_tracks.next_multiple_of(4);
        let timepoints: Vec<f32> = (0..frames)
            .map(|f| f as f32 / (frames - 1) as f32)
            .collect();

        let total_keys = frames * aligned;
        let mut t_ratios = Vec::with_capacity(total_keys);
        let mut t_prevs = Vec::with_capacity(total_keys);
        let mut t_keys = Vec::with_capacity(total_keys);
        let mut r_keys = Vec::with_capacity(total_keys);
        let mut s_keys = Vec::with_capacity(total_keys);

        for f in 0..frames {
            for j in 0..aligned {
                t_ratios.push(f as u16);
                t_prevs.push(if f == 0 { 0 } else { aligned as u16 });
                let t = if j < num_tracks {
                    translations_in.map_or(Vec3::ZERO, |arr| arr[f * num_tracks + j])
                } else {
                    Vec3::ZERO
                };
                let r = if j < num_tracks {
                    rotations_in[f * num_tracks + j]
                } else {
                    Quat::IDENTITY
                };
                let s = if j < num_tracks {
                    scales_in.map_or(Vec3::ONE, |arr| arr[f * num_tracks + j])
                } else {
                    Vec3::ONE
                };
                t_keys.push(Float3Key::compress(t));
                r_keys.push(QuaternionKey::compress(r));
                s_keys.push(Float3Key::compress(s));
            }
        }

        Ok(Self {
            runtime_id: NEXT_ANIM_RUNTIME_ID.fetch_add(1, std::sync::atomic::Ordering::Relaxed),
            duration,
            num_tracks,
            name: name.into(),
            timepoints,
            translations: KeyframeChannel {
                ratios: t_ratios.clone(),
                previouses: t_prevs.clone(),
                iframe_interval: 0.0,
                iframe_entries: Vec::new(),
                iframe_desc: Vec::new(),
                keys: t_keys,
            },
            rotations: KeyframeChannel {
                ratios: t_ratios.clone(),
                previouses: t_prevs.clone(),
                iframe_interval: 0.0,
                iframe_entries: Vec::new(),
                iframe_desc: Vec::new(),
                keys: r_keys,
            },
            scales: KeyframeChannel {
                ratios: t_ratios,
                previouses: t_prevs,
                iframe_interval: 0.0,
                iframe_entries: Vec::new(),
                iframe_desc: Vec::new(),
                keys: s_keys,
            },
        })
    }

    #[must_use]
    pub const fn duration(&self) -> f32 {
        self.duration
    }

    #[must_use]
    pub const fn num_tracks(&self) -> usize {
        self.num_tracks
    }

    #[must_use]
    pub const fn num_soa_tracks(&self) -> usize {
        self.num_tracks.div_ceil(4)
    }

    #[must_use]
    pub fn name(&self) -> &str {
        &self.name
    }

    #[must_use]
    pub fn timepoints(&self) -> &[f32] {
        &self.timepoints
    }
}

#[derive(Clone, Copy, Debug)]
struct InterpSoaVec3 {
    ratio: [[f32; 4]; 2],
    value: [SoaVec3; 2],
}

impl Default for InterpSoaVec3 {
    fn default() -> Self {
        Self {
            ratio: [[0.0; 4], [1.0; 4]],
            value: [SoaVec3::ZERO, SoaVec3::ZERO],
        }
    }
}

#[derive(Clone, Copy, Debug)]
struct InterpSoaQuat {
    ratio: [[f32; 4]; 2],
    value: [SoaQuat; 2],
}

impl Default for InterpSoaQuat {
    fn default() -> Self {
        Self {
            ratio: [[0.0; 4], [1.0; 4]],
            value: [SoaQuat::IDENTITY, SoaQuat::IDENTITY],
        }
    }
}

/// Persistent per-instance sampling cache for O(1) incremental playback (`SamplingJob`).
#[derive(Clone, Debug)]
pub struct SamplingContext {
    animation_id: u32,
    ratio: f32,
    max_soa_tracks: usize,
    t_next: usize,
    r_next: usize,
    s_next: usize,
    t_entries: Vec<u32>,
    r_entries: Vec<u32>,
    s_entries: Vec<u32>,
    t_outdated: Vec<u8>,
    r_outdated: Vec<u8>,
    s_outdated: Vec<u8>,
    t_values: Vec<InterpSoaVec3>,
    r_values: Vec<InterpSoaQuat>,
    s_values: Vec<InterpSoaVec3>,
}

impl SamplingContext {
    #[must_use]
    pub fn new(max_tracks: usize) -> Self {
        let max_soa_tracks = max_tracks.max(1).div_ceil(4);
        let aligned = max_soa_tracks * 4;
        let outdated_bytes = max_soa_tracks.div_ceil(8);
        Self {
            animation_id: 0,
            ratio: 0.0,
            max_soa_tracks,
            t_next: 0,
            r_next: 0,
            s_next: 0,
            t_entries: vec![0; aligned],
            r_entries: vec![0; aligned],
            s_entries: vec![0; aligned],
            t_outdated: vec![0; outdated_bytes],
            r_outdated: vec![0; outdated_bytes],
            s_outdated: vec![0; outdated_bytes],
            t_values: vec![InterpSoaVec3::default(); max_soa_tracks],
            r_values: vec![InterpSoaQuat::default(); max_soa_tracks],
            s_values: vec![InterpSoaVec3::default(); max_soa_tracks],
        }
    }

    #[must_use]
    pub fn from_animation(anim: &OzzAnimation) -> Self {
        Self::new(anim.num_tracks)
    }

    pub fn invalidate(&mut self) {
        self.animation_id = 0;
        self.t_next = 0;
        self.r_next = 0;
        self.s_next = 0;
    }
}

/// Evaluates an [`OzzAnimation`] at normalized `ratio` (`[0.0, 1.0]`) into 4-wide [`SoaTransform`]s.
pub struct SamplingJob;

impl SamplingJob {
    /// Sample `animation` at `ratio` (clamped to `[0.0, 1.0]`) using `ctx` into `output`.
    ///
    /// # Errors
    /// Returns an error if `ctx` or `output` has fewer SoA tracks than `animation`.
    pub fn run(
        animation: &OzzAnimation,
        ctx: &mut SamplingContext,
        ratio: f32,
        output: &mut [SoaTransform],
    ) -> Result<()> {
        let num_soa = animation.num_soa_tracks();
        ensure!(
            ctx.max_soa_tracks >= num_soa,
            "SamplingContext too small ({} < {num_soa})",
            ctx.max_soa_tracks
        );
        ensure!(
            output.len() >= num_soa,
            "SamplingJob output too small ({} < {num_soa})",
            output.len()
        );
        let ratio = if ratio.is_finite() {
            ratio.clamp(0.0, 1.0)
        } else {
            0.0
        };
        if ctx.animation_id != animation.runtime_id {
            ctx.animation_id = animation.runtime_id;
            ctx.t_next = 0;
            ctx.r_next = 0;
            ctx.s_next = 0;
        }
        let prev_ratio = ctx.ratio;
        ctx.ratio = ratio;

        let num_tracks = num_soa * 4;
        let outdated_len = num_soa.div_ceil(8);

        Self::update_cache(
            &animation.timepoints,
            &animation.translations,
            ratio,
            prev_ratio,
            num_tracks,
            num_soa,
            &mut ctx.t_next,
            &mut ctx.t_entries[..num_tracks],
            &mut ctx.t_outdated[..outdated_len],
        )?;
        Self::decompress_float3(
            &animation.timepoints,
            &animation.translations,
            &ctx.t_entries[..num_tracks],
            &mut ctx.t_outdated[..outdated_len],
            &mut ctx.t_values[..num_soa],
        );

        Self::update_cache(
            &animation.timepoints,
            &animation.rotations,
            ratio,
            prev_ratio,
            num_tracks,
            num_soa,
            &mut ctx.r_next,
            &mut ctx.r_entries[..num_tracks],
            &mut ctx.r_outdated[..outdated_len],
        )?;
        Self::decompress_quat(
            &animation.timepoints,
            &animation.rotations,
            &ctx.r_entries[..num_tracks],
            &mut ctx.r_outdated[..outdated_len],
            &mut ctx.r_values[..num_soa],
        );

        Self::update_cache(
            &animation.timepoints,
            &animation.scales,
            ratio,
            prev_ratio,
            num_tracks,
            num_soa,
            &mut ctx.s_next,
            &mut ctx.s_entries[..num_tracks],
            &mut ctx.s_outdated[..outdated_len],
        )?;
        Self::decompress_float3(
            &animation.timepoints,
            &animation.scales,
            &ctx.s_entries[..num_tracks],
            &mut ctx.s_outdated[..outdated_len],
            &mut ctx.s_values[..num_soa],
        );

        for (idx, out) in output.iter_mut().enumerate().take(num_soa) {
            let tv = &ctx.t_values[idx];
            let mut tr = [0.0_f32; 4];
            for lane in 0..4 {
                let span = tv.ratio[1][lane] - tv.ratio[0][lane];
                tr[lane] = if span.abs() > 1e-12 {
                    (ratio - tv.ratio[0][lane]) / span
                } else {
                    0.0
                };
            }
            out.translation = SoaVec3::lerp(&tv.value[0], &tv.value[1], tr);

            let rv = &ctx.r_values[idx];
            let mut rr = [0.0_f32; 4];
            for lane in 0..4 {
                let span = rv.ratio[1][lane] - rv.ratio[0][lane];
                rr[lane] = if span.abs() > 1e-12 {
                    (ratio - rv.ratio[0][lane]) / span
                } else {
                    0.0
                };
            }
            out.rotation = SoaQuat::nlerp(&rv.value[0], &rv.value[1], rr);

            let sv = &ctx.s_values[idx];
            let mut sr = [0.0_f32; 4];
            for lane in 0..4 {
                let span = sv.ratio[1][lane] - sv.ratio[0][lane];
                sr[lane] = if span.abs() > 1e-12 {
                    (ratio - sv.ratio[0][lane]) / span
                } else {
                    0.0
                };
            }
            out.scale = SoaVec3::lerp(&sv.value[0], &sv.value[1], sr);
        }
        Ok(())
    }

    #[allow(
        clippy::too_many_arguments,
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss
    )]
    fn update_cache<K>(
        timepoints: &[f32],
        chan: &KeyframeChannel<K>,
        ratio: f32,
        prev_ratio: f32,
        num_tracks: usize,
        num_soa: usize,
        next_inout: &mut usize,
        entries: &mut [u32],
        outdated: &mut [u8],
    ) -> Result<()> {
        let num_keys = chan.previouses.len();
        let mut next = *next_inout;
        let delta = ratio - prev_ratio;

        if next == 0 || (chan.iframe_interval > 0.0 && delta.abs() > chan.iframe_interval * 0.5) {
            let mut iframe: i32 = -1;
            if !chan.iframe_desc.is_empty() && chan.iframe_interval > 0.0 {
                let max_if = (chan.iframe_desc.len() / 2) as i32;
                iframe = ((0.5 + ratio / chan.iframe_interval) as i32).clamp(0, max_if);
            } else if next == 0 || delta < 0.0 {
                iframe = 0;
            }
            if iframe >= 0 {
                let if_u = iframe as usize;
                if if_u > 0 {
                    let pair = (if_u - 1) * 2;
                    let offset = chan.iframe_desc[pair] as usize;
                    decode_gv4_stream_checked(&chan.iframe_entries[offset..], entries)?;
                    next = (chan.iframe_desc[pair + 1] + 1) as usize;
                } else {
                    for (i, slot) in entries.iter_mut().enumerate() {
                        *slot = (i + num_tracks) as u32;
                    }
                    next = num_tracks * 2;
                }
                let nbytes = outdated.len();
                for b in &mut outdated[..nbytes.saturating_sub(1)] {
                    *b = 0xFF;
                }
                if let Some(last) = outdated.last_mut() {
                    *last = 0xFF >> (nbytes * 8 - num_soa);
                }
            }
        }

        // Advance forward.
        let mut track = 0_usize;
        while next < num_keys
            && timepoints[usize::from(chan.ratios[next - usize::from(chan.previouses[next])])]
                <= ratio
        {
            let target = (next - usize::from(chan.previouses[next])) as u32;
            track = Self::find_track_forward(entries, target, track);
            outdated[track / 32] |= 1_u8 << ((track & 0x1F) / 4);
            entries[track] = next as u32;
            next += 1;
        }

        // Rewind backward.
        while next > num_tracks * 2
            && timepoints
                [usize::from(chan.ratios[next - 1 - usize::from(chan.previouses[next - 1])])]
                > ratio
        {
            let target = (next - 1) as u32;
            track = Self::find_track_backward(entries, target, track);
            outdated[track / 32] |= 1_u8 << ((track & 0x1F) / 4);
            let prev_step = u32::from(chan.previouses[entries[track] as usize]);
            entries[track] = entries[track].saturating_sub(prev_step);
            next -= 1;
        }

        *next_inout = next;
        Ok(())
    }

    #[inline]
    fn find_track_forward(entries: &[u32], target: u32, last_track: usize) -> usize {
        for (i, &e) in entries.iter().enumerate().skip(last_track) {
            if e == target {
                return i;
            }
        }
        for (i, &e) in entries.iter().enumerate().take(last_track) {
            if e == target {
                return i;
            }
        }
        0
    }

    #[inline]
    fn find_track_backward(entries: &[u32], target: u32, last_track: usize) -> usize {
        for i in (0..=last_track).rev() {
            if entries[i] == target {
                return i;
            }
        }
        for i in (last_track + 1..entries.len()).rev() {
            if entries[i] == target {
                return i;
            }
        }
        0
    }

    fn decompress_float3(
        timepoints: &[f32],
        chan: &KeyframeChannel<Float3Key>,
        entries: &[u32],
        outdated: &mut [u8],
        values: &mut [InterpSoaVec3],
    ) {
        for (byte_i, flag_byte) in outdated.iter_mut().enumerate() {
            let mut bits = *flag_byte;
            if bits == 0 {
                continue;
            }
            *flag_byte = 0;
            for bit in 0..8 {
                let soa_i = byte_i * 8 + bit;
                if (bits & 1) != 0 && soa_i < values.len() {
                    let out = &mut values[soa_i];
                    for lane in 0..4 {
                        let right = entries[soa_i * 4 + lane] as usize;
                        let left = right - usize::from(chan.previouses[right]);
                        out.ratio[0][lane] = timepoints[usize::from(chan.ratios[left])];
                        out.ratio[1][lane] = timepoints[usize::from(chan.ratios[right])];
                        out.value[0].set_vec3(lane, chan.keys[left].decompress());
                        out.value[1].set_vec3(lane, chan.keys[right].decompress());
                    }
                }
                bits >>= 1;
            }
        }
    }

    fn decompress_quat(
        timepoints: &[f32],
        chan: &KeyframeChannel<QuaternionKey>,
        entries: &[u32],
        outdated: &mut [u8],
        values: &mut [InterpSoaQuat],
    ) {
        for (byte_i, flag_byte) in outdated.iter_mut().enumerate() {
            let mut bits = *flag_byte;
            if bits == 0 {
                continue;
            }
            *flag_byte = 0;
            for bit in 0..8 {
                let soa_i = byte_i * 8 + bit;
                if (bits & 1) != 0 && soa_i < values.len() {
                    let out = &mut values[soa_i];
                    for lane in 0..4 {
                        let right = entries[soa_i * 4 + lane] as usize;
                        let left = right - usize::from(chan.previouses[right]);
                        out.ratio[0][lane] = timepoints[usize::from(chan.ratios[left])];
                        out.ratio[1][lane] = timepoints[usize::from(chan.ratios[right])];
                        out.value[0].set_quat(lane, chan.keys[left].decompress());
                        out.value[1].set_quat(lane, chan.keys[right].decompress());
                    }
                }
                bits >>= 1;
            }
        }
    }
}

/// Sample an official `ozz-animation` v7 little-endian clip into Bunny Brawl's track-major buffer:
/// - `joints` tracks of `frames * 4` XYZW quaternions (in Ozz skeleton DFS order)
/// - followed by `frames * 3` root (joint 0) XYZ translations
/// - both endpoints `0.0` and `1.0` included (`frame / (frames - 1)`).
///
/// # Errors
/// Returns an error if the archive envelope, joint count, frame count, duration, or sampled values are invalid.
pub fn sample_clip(
    bytes: &[u8],
    joints: usize,
    frames: u16,
    duration: f32,
    output: &mut Vec<f32>,
) -> Result<()> {
    ensure!(
        (1..=256).contains(&joints),
        "joints {joints} out of range [1, 256]"
    );
    ensure!(
        (2..=1024).contains(&frames),
        "frames {frames} out of range [2, 1024]"
    );
    ensure!(
        duration.is_finite() && duration > 0.0,
        "duration must be positive finite"
    );
    let anim = OzzAnimation::from_ozz_bytes(bytes)?;
    ensure!(
        anim.num_tracks == joints,
        "ozz clip track count {} != expected {joints}",
        anim.num_tracks
    );
    ensure!(
        (anim.duration - duration).abs() <= 1e-5,
        "ozz clip duration {} != expected {duration}",
        anim.duration
    );

    let mut ctx = SamplingContext::from_animation(&anim);
    let mut pose = vec![SoaTransform::IDENTITY; anim.num_soa_tracks()];
    let stride = usize::from(frames) * 4;
    output.resize(stride * joints + usize::from(frames) * 3, 0.0);
    let (rotations, translations) = output.split_at_mut(stride * joints);
    let denom = f32::from(frames - 1);
    for frame in 0..frames {
        let ratio = f32::from(frame) / denom;
        SamplingJob::run(&anim, &mut ctx, ratio, &mut pose)?;
        let f_idx = usize::from(frame);
        for (joint, track) in rotations.chunks_exact_mut(stride).enumerate() {
            let q = pose[joint / 4].rotation.quat(joint % 4);
            track[f_idx * 4..f_idx * 4 + 4].copy_from_slice(&q.to_array());
        }
        let root_t = pose[0].translation.vec3(0);
        translations[f_idx * 3..f_idx * 3 + 3].copy_from_slice(&root_t.to_array());
    }
    ensure!(
        output.iter().all(|v| v.is_finite()),
        "sampled ozz clip contains non-finite values"
    );
    Ok(())
}

/// Runtime `ozz-skeleton` hierarchy in depth-first topological order (`parent < child`).
#[derive(Clone, Debug)]
pub struct OzzSkeleton {
    pub joint_names: Vec<String>,
    /// Parent joint index (`-1` for roots).
    pub joint_parents: Vec<i16>,
    /// Rest pose in 4-wide SoA form.
    pub joint_rest_poses: Vec<SoaTransform>,
}

impl OzzSkeleton {
    /// Parse an official `ozz-skeleton` archive v2 little-endian binary blob.
    ///
    /// # Errors
    /// Returns an error if the header, version, or payload is invalid.
    pub fn from_ozz_bytes(bytes: &[u8]) -> Result<Self> {
        ensure!(
            bytes.len() <= MAX_OZZ_ARCHIVE_BYTES && bytes.starts_with(OZZ_SKELETON_HEADER),
            "expected ozz-skeleton v2 little-endian archive"
        );
        let mut r = LeReader::new(bytes);
        let endian = r.read_u8()?;
        ensure!(endian == 1, "ozz skeleton must be little-endian");
        let tag = r.read_cstr()?;
        ensure!(tag == "ozz-skeleton", "unexpected tag {tag}");
        let version = r.read_u32()?;
        ensure!(version == 2, "unsupported ozz-skeleton version {version}");
        let num_joints = r.read_u32()? as usize;
        ensure!(num_joints <= 1024, "too many joints ({num_joints})");
        if num_joints == 0 {
            return Ok(Self {
                joint_names: Vec::new(),
                joint_parents: Vec::new(),
                joint_rest_poses: Vec::new(),
            });
        }
        let chars_count = r.read_u32()? as usize;
        ensure!(
            chars_count <= bytes.len(),
            "skeleton chars_count out of bounds"
        );
        let mut joint_parents = Vec::with_capacity(num_joints);
        for i in 0..num_joints {
            let p = r.read_i16()?;
            ensure!(
                p < i32::try_from(i).unwrap_or(i32::MAX) as i16,
                "non-topological parent"
            );
            joint_parents.push(p);
        }
        let num_soa = num_joints.div_ceil(4);
        let mut joint_rest_poses = Vec::with_capacity(num_soa);
        for _ in 0..num_soa {
            let mut tx = [0.0; 4];
            let mut ty = [0.0; 4];
            let mut tz = [0.0; 4];
            let mut rx = [0.0; 4];
            let mut ry = [0.0; 4];
            let mut rz = [0.0; 4];
            let mut rw = [0.0; 4];
            let mut sx = [0.0; 4];
            let mut sy = [0.0; 4];
            let mut sz = [0.0; 4];
            for v in &mut tx {
                *v = r.read_f32()?;
            }
            for v in &mut ty {
                *v = r.read_f32()?;
            }
            for v in &mut tz {
                *v = r.read_f32()?;
            }
            for v in &mut rx {
                *v = r.read_f32()?;
            }
            for v in &mut ry {
                *v = r.read_f32()?;
            }
            for v in &mut rz {
                *v = r.read_f32()?;
            }
            for v in &mut rw {
                *v = r.read_f32()?;
            }
            for v in &mut sx {
                *v = r.read_f32()?;
            }
            for v in &mut sy {
                *v = r.read_f32()?;
            }
            for v in &mut sz {
                *v = r.read_f32()?;
            }
            joint_rest_poses.push(SoaTransform {
                translation: SoaVec3 {
                    x: tx,
                    y: ty,
                    z: tz,
                },
                rotation: SoaQuat {
                    x: rx,
                    y: ry,
                    z: rz,
                    w: rw,
                },
                scale: SoaVec3 {
                    x: sx,
                    y: sy,
                    z: sz,
                },
            });
        }
        let name_bytes = r.read_bytes(chars_count)?;
        let mut joint_names = Vec::with_capacity(num_joints);
        let mut start = 0_usize;
        for _ in 0..num_joints {
            let rel_end = name_bytes[start..]
                .iter()
                .position(|&b| b == 0)
                .ok_or_else(|| anyhow::anyhow!("unterminated joint name in ozz skeleton"))?;
            let s = std::str::from_utf8(&name_bytes[start..start + rel_end])
                .map_err(|_| anyhow::anyhow!("invalid UTF-8 joint name"))?;
            joint_names.push(s.to_owned());
            start += rel_end + 1;
        }
        Ok(Self {
            joint_names,
            joint_parents,
            joint_rest_poses,
        })
    }

    /// Construct a topological skeleton directly from joint names, parent indices (`-1` for root),
    /// and local rest TRS `(translation, rotation, scale)` tuples.
    ///
    /// # Errors
    /// Returns an error if lengths mismatch or parents are not in topological order (`parent < i`).
    pub fn from_joints(
        joint_names: Vec<String>,
        joint_parents: Vec<i16>,
        rest_trs: &[(Vec3, Quat, Vec3)],
    ) -> Result<Self> {
        let n = joint_names.len();
        ensure!(
            joint_parents.len() == n && rest_trs.len() == n,
            "skeleton joint arrays length mismatch"
        );
        for (i, &p) in joint_parents.iter().enumerate() {
            ensure!(
                p == -1 || (p >= 0 && usize::from(p.cast_unsigned()) < i),
                "joint {i} has non-topological parent {p}"
            );
        }
        let num_soa = n.div_ceil(4);
        let mut joint_rest_poses = vec![SoaTransform::IDENTITY; num_soa];
        for (i, &(t, q, s)) in rest_trs.iter().enumerate() {
            let soa = &mut joint_rest_poses[i / 4];
            let lane = i % 4;
            soa.translation.set_vec3(lane, t);
            soa.rotation.set_quat(lane, q.normalize());
            soa.scale.set_vec3(lane, s);
        }
        Ok(Self {
            joint_names,
            joint_parents,
            joint_rest_poses,
        })
    }

    #[must_use]
    pub fn num_joints(&self) -> usize {
        self.joint_parents.len()
    }

    #[must_use]
    pub fn num_soa_joints(&self) -> usize {
        self.joint_rest_poses.len()
    }

    #[must_use]
    pub fn find_joint(&self, name: &str) -> Option<usize> {
        self.joint_names.iter().position(|n| n == name)
    }
}

/// One input layer to [`BlendingJob`].
pub struct BlendingLayer<'a> {
    pub transform: &'a [SoaTransform],
    pub weight: f32,
    /// Optional per-joint weight mask (`[f32; 4]` per SoA group; `None` = all `1.0`).
    pub joint_weights: Option<&'a [[f32; 4]]>,
}

/// Multi-layer SoA pose mixer supporting base layers, partial per-joint masks,
/// rest-pose weight threshold fallback, and additive layers (`ozz::animation::BlendingJob`).
pub struct BlendingJob;

impl BlendingJob {
    /// Blend `layers` + `additive_layers` against `rest_pose` into `output`.
    ///
    /// # Errors
    /// Returns an error if slice lengths do not match `rest_pose.len()`.
    pub fn run(
        layers: &[BlendingLayer<'_>],
        additive_layers: &[BlendingLayer<'_>],
        rest_pose: &[SoaTransform],
        threshold: f32,
        output: &mut [SoaTransform],
    ) -> Result<()> {
        let num_soa = rest_pose.len();
        ensure!(output.len() >= num_soa, "BlendingJob output too small");
        let threshold = threshold.max(1e-4);

        for soa_i in 0..num_soa {
            let mut sum_w = [0.0_f32; 4];
            let mut acc_t = SoaVec3::ZERO;
            let mut acc_r = SoaQuat {
                x: [0.0; 4],
                y: [0.0; 4],
                z: [0.0; 4],
                w: [0.0; 4],
            };
            let mut acc_s = SoaVec3::ZERO;
            let mut has_ref = [false; 4];
            let mut ref_q = SoaQuat::IDENTITY;

            for layer in layers {
                ensure!(
                    layer.transform.len() >= num_soa,
                    "layer transform too short"
                );
                let lw = layer.weight;
                if lw <= 0.0 {
                    continue;
                }
                let src = &layer.transform[soa_i];
                let jw = layer
                    .joint_weights
                    .map_or([1.0; 4], |m| m.get(soa_i).copied().unwrap_or([1.0; 4]));
                for lane in 0..4 {
                    let w = (lw * jw[lane]).max(0.0);
                    if w <= 0.0 {
                        continue;
                    }
                    sum_w[lane] += w;
                    acc_t.x[lane] += src.translation.x[lane] * w;
                    acc_t.y[lane] += src.translation.y[lane] * w;
                    acc_t.z[lane] += src.translation.z[lane] * w;
                    acc_s.x[lane] += src.scale.x[lane] * w;
                    acc_s.y[lane] += src.scale.y[lane] * w;
                    acc_s.z[lane] += src.scale.z[lane] * w;

                    let mut sign = 1.0_f32;
                    if has_ref[lane] {
                        let dot = ref_q.x[lane] * src.rotation.x[lane]
                            + ref_q.y[lane] * src.rotation.y[lane]
                            + ref_q.z[lane] * src.rotation.z[lane]
                            + ref_q.w[lane] * src.rotation.w[lane];
                        if dot < 0.0 {
                            sign = -1.0;
                        }
                    } else {
                        ref_q.x[lane] = src.rotation.x[lane];
                        ref_q.y[lane] = src.rotation.y[lane];
                        ref_q.z[lane] = src.rotation.z[lane];
                        ref_q.w[lane] = src.rotation.w[lane];
                        has_ref[lane] = true;
                    }
                    let ws = w * sign;
                    acc_r.x[lane] += src.rotation.x[lane] * ws;
                    acc_r.y[lane] += src.rotation.y[lane] * ws;
                    acc_r.z[lane] += src.rotation.z[lane] * ws;
                    acc_r.w[lane] += src.rotation.w[lane] * ws;
                }
            }

            // Fill deficit against rest pose when total weight < threshold, then normalize.
            let rest = &rest_pose[soa_i];
            let mut blended = SoaTransform::IDENTITY;
            for lane in 0..4 {
                let mut total_w = sum_w[lane];
                if total_w < threshold {
                    let deficit = threshold - total_w;
                    total_w = threshold;
                    acc_t.x[lane] += rest.translation.x[lane] * deficit;
                    acc_t.y[lane] += rest.translation.y[lane] * deficit;
                    acc_t.z[lane] += rest.translation.z[lane] * deficit;
                    acc_s.x[lane] += rest.scale.x[lane] * deficit;
                    acc_s.y[lane] += rest.scale.y[lane] * deficit;
                    acc_s.z[lane] += rest.scale.z[lane] * deficit;
                    let sign = if has_ref[lane] {
                        let dot = ref_q.x[lane] * rest.rotation.x[lane]
                            + ref_q.y[lane] * rest.rotation.y[lane]
                            + ref_q.z[lane] * rest.rotation.z[lane]
                            + ref_q.w[lane] * rest.rotation.w[lane];
                        if dot < 0.0 { -1.0 } else { 1.0 }
                    } else {
                        1.0
                    };
                    let ds = deficit * sign;
                    acc_r.x[lane] += rest.rotation.x[lane] * ds;
                    acc_r.y[lane] += rest.rotation.y[lane] * ds;
                    acc_r.z[lane] += rest.rotation.z[lane] * ds;
                    acc_r.w[lane] += rest.rotation.w[lane] * ds;
                }
                let inv_w = total_w.recip();
                blended.translation.x[lane] = acc_t.x[lane] * inv_w;
                blended.translation.y[lane] = acc_t.y[lane] * inv_w;
                blended.translation.z[lane] = acc_t.z[lane] * inv_w;
                blended.scale.x[lane] = acc_s.x[lane] * inv_w;
                blended.scale.y[lane] = acc_s.y[lane] * inv_w;
                blended.scale.z[lane] = acc_s.z[lane] * inv_w;
                blended.rotation.x[lane] = acc_r.x[lane];
                blended.rotation.y[lane] = acc_r.y[lane];
                blended.rotation.z[lane] = acc_r.z[lane];
                blended.rotation.w[lane] = acc_r.w[lane];
            }
            blended.rotation = blended.rotation.normalized();

            // Apply additive layers.
            for add in additive_layers {
                ensure!(
                    add.transform.len() >= num_soa,
                    "additive transform too short"
                );
                let lw = add.weight;
                if lw <= 0.0 {
                    continue;
                }
                let src = &add.transform[soa_i];
                let jw = add
                    .joint_weights
                    .map_or([1.0; 4], |m| m.get(soa_i).copied().unwrap_or([1.0; 4]));
                let mut w4 = [0.0_f32; 4];
                for lane in 0..4 {
                    let w = (lw * jw[lane]).clamp(0.0, 1.0);
                    w4[lane] = w;
                    blended.translation.x[lane] += src.translation.x[lane] * w;
                    blended.translation.y[lane] += src.translation.y[lane] * w;
                    blended.translation.z[lane] += src.translation.z[lane] * w;
                    blended.scale.x[lane] *= 1.0 + (src.scale.x[lane] - 1.0) * w;
                    blended.scale.y[lane] *= 1.0 + (src.scale.y[lane] - 1.0) * w;
                    blended.scale.z[lane] *= 1.0 + (src.scale.z[lane] - 1.0) * w;
                }
                let delta_q = SoaQuat::nlerp(&SoaQuat::IDENTITY, &src.rotation, w4);
                blended.rotation = SoaQuat::mul(&delta_q, &blended.rotation).normalized();
            }

            output[soa_i] = blended;
        }
        Ok(())
    }
}

/// Converts local-space [`SoaTransform`]s to model-space `Mat4` matrices along a topological skeleton.
pub struct LocalToModelJob;

impl LocalToModelJob {
    /// Compute model-space `Mat4` for every joint in `skeleton` (`output.len() >= num_joints`).
    ///
    /// # Errors
    /// Returns an error if slice lengths are insufficient.
    pub fn run(
        skeleton: &OzzSkeleton,
        input: &[SoaTransform],
        root: Option<Mat4>,
        output: &mut [Mat4],
    ) -> Result<()> {
        let n = skeleton.num_joints();
        ensure!(
            input.len() >= skeleton.num_soa_joints(),
            "input pose too short"
        );
        ensure!(output.len() >= n, "output matrix buffer too short");
        let root_m = root.unwrap_or(Mat4::IDENTITY);
        for (i, &parent) in skeleton.joint_parents.iter().enumerate() {
            let local = input[i / 4].lane_mat4(i % 4);
            output[i] = if parent < 0 {
                root_m * local
            } else {
                output[usize::from(parent.cast_unsigned())] * local
            };
        }
        Ok(())
    }
}

/// Result of [`IkTwoBoneJob::run`].
#[derive(Clone, Copy, Debug)]
pub struct IkTwoBoneOutput {
    pub start_joint_correction: Quat,
    pub mid_joint_correction: Quat,
    pub reached: bool,
}

/// Analytical 2-bone limb IK solver (`ozz::animation::IKTwoBoneJob`: foot planting, arm reach).
#[derive(Clone, Copy, Debug)]
pub struct IkTwoBoneJob {
    pub target: Vec3,
    pub pole_vector: Vec3,
    pub mid_axis: Vec3,
    pub twist_angle: f32,
    pub soften: f32,
    pub weight: f32,
    pub start_joint: Mat4,
    pub mid_joint: Mat4,
    pub end_joint: Mat4,
}

impl IkTwoBoneJob {
    /// Compute local-space quaternion corrections for `start_joint` and `mid_joint`.
    #[must_use]
    pub fn run(&self) -> IkTwoBoneOutput {
        if self.weight <= 0.0 {
            return IkTwoBoneOutput {
                start_joint_correction: Quat::IDENTITY,
                mid_joint_correction: Quat::IDENTITY,
                reached: false,
            };
        }
        let inv_start = self.start_joint.inverse();
        let inv_mid = self.mid_joint.inverse();

        let start_pos = self.start_joint.w_axis.truncate();
        let mid_pos = self.mid_joint.w_axis.truncate();
        let end_pos = self.end_joint.w_axis.truncate();

        let start_mid = mid_pos - start_pos;
        let mid_end = end_pos - mid_pos;
        let start_end = end_pos - start_pos;
        let start_target = self.target - start_pos;

        let len_sm = start_mid.length();
        let len_me = mid_end.length();
        if len_sm < 1e-6 || len_me < 1e-6 {
            return IkTwoBoneOutput {
                start_joint_correction: Quat::IDENTITY,
                mid_joint_correction: Quat::IDENTITY,
                reached: false,
            };
        }

        let max_reach = len_sm + len_me;
        let min_reach = (len_sm - len_me).abs() + 1e-4;
        let raw_dist = start_target.length();
        let soften_ratio = self.soften.clamp(0.01, 1.0);
        let soft_start = max_reach * soften_ratio;
        let target_dist = if raw_dist > soft_start && soften_ratio < 0.9999 {
            let da = max_reach - soft_start;
            soft_start + da * (1.0 - (-((raw_dist - soft_start) / da.max(1e-5))).exp())
        } else {
            raw_dist
        }
        .clamp(min_reach, max_reach - 1e-4);
        let reached = raw_dist <= max_reach + 1e-3 && raw_dist >= min_reach - 1e-3;

        // Law of cosines for hinge angle at mid joint.
        let cos_mid_target = ((len_sm * len_sm + len_me * len_me - target_dist * target_dist)
            / (2.0 * len_sm * len_me))
            .clamp(-1.0, 1.0);
        let cur_dist = start_end.length().clamp(min_reach, max_reach);
        let cos_mid_cur = ((len_sm * len_sm + len_me * len_me - cur_dist * cur_dist)
            / (2.0 * len_sm * len_me))
            .clamp(-1.0, 1.0);

        let mid_axis = self.mid_axis.normalize_or_zero();
        let world_mid_axis = (self.mid_joint.transform_vector3(mid_axis)).normalize_or_zero();
        let cur_bend_sign = if start_mid.cross(mid_end).dot(world_mid_axis) >= 0.0 {
            1.0_f32
        } else {
            -1.0_f32
        };
        let angle_delta = (cos_mid_cur.acos() - cos_mid_target.acos()) * cur_bend_sign;
        let mid_corr_full = Quat::from_axis_angle(mid_axis, angle_delta);

        // Rotate mid->end in world space by mid_corr_full to find new end effector direction.
        let world_mid_corr = Quat::from_axis_angle(world_mid_axis, angle_delta);
        let new_start_end = start_mid + world_mid_corr * mid_end;
        let dir_from = new_start_end.normalize_or_zero();
        let dir_to = start_target.normalize_or_zero();
        let align_world = if dir_from.length_squared() > 1e-8 && dir_to.length_squared() > 1e-8 {
            Quat::from_rotation_arc(dir_from, dir_to)
        } else {
            Quat::IDENTITY
        };

        // Pole vector alignment around target axis.
        let bent_mid = align_world * start_mid;
        let proj_cur = (bent_mid - dir_to * bent_mid.dot(dir_to)).normalize_or_zero();
        let pole_vec = self.pole_vector - start_pos;
        let proj_pole = (pole_vec - dir_to * pole_vec.dot(dir_to)).normalize_or_zero();
        let pole_world = if proj_cur.length_squared() > 1e-6 && proj_pole.length_squared() > 1e-6 {
            let cos_p = proj_cur.dot(proj_pole).clamp(-1.0, 1.0);
            let sin_p = proj_cur.cross(proj_pole).dot(dir_to);
            Quat::from_axis_angle(dir_to, sin_p.atan2(cos_p) + self.twist_angle)
        } else if self.twist_angle.abs() > 1e-6 {
            Quat::from_axis_angle(dir_to, self.twist_angle)
        } else {
            Quat::IDENTITY
        };

        let start_world_rot = pole_world * align_world;
        let start_basis = Quat::from_mat4(&self.start_joint).normalize();
        let start_corr_full = (start_basis.conjugate() * start_world_rot * start_basis).normalize();

        let _ = (inv_start, inv_mid);
        let w = self.weight.clamp(0.0, 1.0);
        IkTwoBoneOutput {
            start_joint_correction: Quat::IDENTITY.slerp(start_corr_full, w),
            mid_joint_correction: Quat::IDENTITY.slerp(mid_corr_full, w),
            reached,
        }
    }
}

/// Analytical single-joint Aim/Look-At IK solver (`ozz::animation::IKAimJob`: head, weapon, turret).
#[derive(Clone, Copy, Debug)]
pub struct IkAimJob {
    pub forward: Vec3,
    pub up: Vec3,
    pub pole_vector: Vec3,
    pub offset: Vec3,
    pub target: Vec3,
    pub twist_angle: f32,
    pub weight: f32,
    pub joint: Mat4,
}

impl IkAimJob {
    /// Compute local-space quaternion correction aligning `forward` (from `offset`) to `target`.
    #[must_use]
    pub fn run(&self) -> Quat {
        if self.weight <= 0.0 {
            return Quat::IDENTITY;
        }
        let inv_joint = self.joint.inverse();
        let target_local = inv_joint.transform_point3(self.target);
        let aim_dir = (target_local - self.offset).normalize_or_zero();
        let fwd = self.forward.normalize_or_zero();
        if aim_dir.length_squared() < 1e-8 || fwd.length_squared() < 1e-8 {
            return Quat::IDENTITY;
        }
        let q_fwd = Quat::from_rotation_arc(fwd, aim_dir);
        let up_after = q_fwd * self.up.normalize_or_zero();
        let pole_local = inv_joint
            .transform_vector3(self.pole_vector)
            .normalize_or_zero();
        let proj_up = (up_after - aim_dir * up_after.dot(aim_dir)).normalize_or_zero();
        let proj_pole = (pole_local - aim_dir * pole_local.dot(aim_dir)).normalize_or_zero();
        let q_roll = if proj_up.length_squared() > 1e-6 && proj_pole.length_squared() > 1e-6 {
            let cos_r = proj_up.dot(proj_pole).clamp(-1.0, 1.0);
            let sin_r = proj_up.cross(proj_pole).dot(aim_dir);
            Quat::from_axis_angle(aim_dir, sin_r.atan2(cos_r) + self.twist_angle)
        } else if self.twist_angle.abs() > 1e-6 {
            Quat::from_axis_angle(aim_dir, self.twist_angle)
        } else {
            Quat::IDENTITY
        };
        let full = (q_roll * q_fwd).normalize();
        Quat::IDENTITY.slerp(full, self.weight.clamp(0.0, 1.0))
    }
}

/// Helper to pack a slice of [`Mat4`] joint model matrices into a flat GPU skinning palette
/// `output[i] = model[i] * inv_bind[i]`.
pub fn build_skin_palette(models: &[Mat4], inv_binds: &[Mat4], out_cols: &mut [f32]) {
    let n = models.len().min(inv_binds.len()).min(out_cols.len() / 16);
    for i in 0..n {
        let m = models[i] * inv_binds[i];
        let cols: [Vec4; 4] = [m.x_axis, m.y_axis, m.z_axis, m.w_axis];
        let base = i * 16;
        for (c, v) in cols.iter().enumerate() {
            out_cols[base + c * 4..base + c * 4 + 4].copy_from_slice(&v.to_array());
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_malformed_envelopes_before_allocation() {
        let mut out = Vec::new();
        for bad in [&[][..], b"not-ozz", &[0_u8; 128]] {
            assert!(sample_clip(bad, 51, 101, 3.0, &mut out).is_err());
        }
        let mut truncated = [0_u8; 71];
        truncated[..19].copy_from_slice(OZZ_ANIMATION_HEADER);
        truncated[27..31].copy_from_slice(&u32::MAX.to_le_bytes());
        assert!(sample_clip(&truncated, 51, 101, 3.0, &mut out).is_err());
        assert!(out.is_empty());
    }

    #[test]
    fn f16_and_quaternion_key_round_trip_precision() {
        for &v in &[0.0_f32, -0.0, 1.0, -1.0, 0.5, 3.25, -12.75, 0.0005] {
            let h = f32_to_f16(v);
            let d = f16_to_f32(h);
            assert!(
                (d - v).abs() < 0.01,
                "f16 round-trip failed for {v}: got {d}"
            );
        }
        let quats = [
            Quat::IDENTITY,
            Quat::from_rotation_x(0.7),
            Quat::from_rotation_y(-1.2),
            Quat::from_rotation_z(2.4),
            Quat::from_euler(glam::EulerRot::YXZ, 0.5, -0.8, 1.1),
        ];
        for q in quats {
            let k = QuaternionKey::compress(q);
            let dq = k.decompress();
            assert!((dq.length() - 1.0).abs() < 1e-4);
            assert!(q.dot(dq).abs() > 0.9999, "quat mismatch {q:?} vs {dq:?}");
        }
    }

    #[test]
    fn dense_sampling_blending_l2m_and_ik_converge() {
        let skel = OzzSkeleton::from_joints(
            vec!["root".into(), "upper".into(), "lower".into(), "hand".into()],
            vec![-1, 0, 1, 2],
            &[
                (Vec3::ZERO, Quat::IDENTITY, Vec3::ONE),
                (Vec3::new(0.0, 1.0, 0.0), Quat::IDENTITY, Vec3::ONE),
                (Vec3::new(0.0, 1.0, 0.0), Quat::IDENTITY, Vec3::ONE),
                (Vec3::new(0.0, 1.0, 0.0), Quat::IDENTITY, Vec3::ONE),
            ],
        )
        .unwrap();

        let q0 = Quat::IDENTITY;
        let q1 = Quat::from_rotation_z(0.8);
        let anim_a = OzzAnimation::from_dense_frames(
            "wave",
            1.0,
            4,
            2,
            &[q0, q0, q0, q0, q0, q1, q0, q0],
            None,
            None,
        )
        .unwrap();
        let mut ctx = SamplingContext::from_animation(&anim_a);
        let mut pose_a = vec![SoaTransform::IDENTITY; anim_a.num_soa_tracks()];
        SamplingJob::run(&anim_a, &mut ctx, 0.5, &mut pose_a).unwrap();
        let mid_q = pose_a[0].rotation.quat(1);
        let expected_q = Quat::from_rotation_z(0.4);
        assert!(mid_q.dot(expected_q).abs() > 0.999);

        // Blend 50% pose_a + 50% rest pose -> angle ~0.2 rad.
        let mut blended = vec![SoaTransform::IDENTITY; skel.num_soa_joints()];
        BlendingJob::run(
            &[
                BlendingLayer {
                    transform: &pose_a,
                    weight: 0.5,
                    joint_weights: None,
                },
                BlendingLayer {
                    transform: &skel.joint_rest_poses,
                    weight: 0.5,
                    joint_weights: None,
                },
            ],
            &[],
            &skel.joint_rest_poses,
            0.1,
            &mut blended,
        )
        .unwrap();
        assert!(
            blended[0]
                .rotation
                .quat(1)
                .dot(Quat::from_rotation_z(0.2))
                .abs()
                > 0.999
        );

        // LocalToModelJob + 2-Bone IK reach verification.
        let mut models = vec![Mat4::IDENTITY; skel.num_joints()];
        LocalToModelJob::run(&skel, &skel.joint_rest_poses, None, &mut models).unwrap();
        assert!((models[3].w_axis.truncate() - Vec3::new(0.0, 3.0, 0.0)).length() < 1e-5);

        let target = Vec3::new(1.2, 1.8, 0.0);
        let ik = IkTwoBoneJob {
            target,
            pole_vector: Vec3::new(0.0, 2.0, 2.0),
            mid_axis: Vec3::Z,
            twist_angle: 0.0,
            soften: 1.0,
            weight: 1.0,
            start_joint: models[1],
            mid_joint: models[2],
            end_joint: models[3],
        }
        .run();
        assert!(ik.reached);
        let mut ik_pose = skel.joint_rest_poses.clone();
        ik_pose[0].rotation.set_quat(1, ik.start_joint_correction);
        ik_pose[0].rotation.set_quat(2, ik.mid_joint_correction);
        LocalToModelJob::run(&skel, &ik_pose, None, &mut models).unwrap();
        let end_after = models[3].w_axis.truncate();
        assert!(
            (end_after - target).length() < 0.02,
            "2-bone IK missed target: end={end_after:?} vs target={target:?}"
        );

        // Aim IK verification.
        let aim_q = IkAimJob {
            forward: Vec3::Z,
            up: Vec3::Y,
            pole_vector: Vec3::Y,
            offset: Vec3::ZERO,
            target: Vec3::new(1.0, 0.0, 0.0),
            twist_angle: 0.0,
            weight: 1.0,
            joint: Mat4::IDENTITY,
        }
        .run();
        let aimed = aim_q * Vec3::Z;
        assert!(
            (aimed - Vec3::X).length() < 1e-4,
            "Aim IK missed +X: {aimed:?}"
        );
    }

    #[test]
    fn real_cpp_compiled_ozz_v7_clips_sample_cleanly() {
        let dir = std::path::Path::new("/tmp/bunny-ozz-h5c0/trialclips");
        if !dir.exists() {
            return;
        }
        let mut checked = 0_usize;
        let mut out = Vec::new();
        for entry in std::fs::read_dir(dir).unwrap() {
            let path = entry.unwrap().path();
            if path.extension().and_then(|e| e.to_str()) != Some("ozz") {
                continue;
            }
            let bytes = std::fs::read(&path).unwrap();
            let anim = OzzAnimation::from_ozz_bytes(&bytes)
                .unwrap_or_else(|e| panic!("failed to parse {}: {e}", path.display()));
            assert!(anim.num_tracks() > 0 && anim.duration() > 0.0);
            let frames = 61_u16;
            sample_clip(&bytes, anim.num_tracks(), frames, anim.duration(), &mut out)
                .unwrap_or_else(|e| panic!("failed to sample {}: {e}", path.display()));
            assert_eq!(
                out.len(),
                anim.num_tracks() * usize::from(frames) * 4 + usize::from(frames) * 3
            );
            for j in 0..anim.num_tracks() {
                for f in 0..usize::from(frames) {
                    let o = j * usize::from(frames) * 4 + f * 4;
                    let len = (out[o] * out[o]
                        + out[o + 1] * out[o + 1]
                        + out[o + 2] * out[o + 2]
                        + out[o + 3] * out[o + 3])
                        .sqrt();
                    assert!(
                        (len - 1.0).abs() < 1e-3,
                        "non-unit quat in {}: len={len}",
                        path.display()
                    );
                }
            }
            checked += 1;
            if checked >= 20 {
                break;
            }
        }
        assert!(checked > 0, "expected at least one .ozz clip in trialclips");
    }
}
