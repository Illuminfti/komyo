//! Pure-Rust 3D Gaussian Splatting engine.
//!
//! Provides structure-of-arrays (`SoA`) splat storage, Antimatter15 `.splat`
//! and Inria 3DGS binary `.ply` loaders, deterministic procedural splat
//! sculpture generation, view-dependent `SH0`/`SH1` color evaluation, safe
//! `WASM` `SIMD128` frustum culling and depth projection, and a zero-allocation
//! 2-pass 8-bit O(N) radix sorter producing 64-byte `WebGL 2` / `WebGPU`
//! instanced payloads.

use anyhow::{Result, bail, ensure};
use bytemuck::{Pod, Zeroable};
use glam::{Mat4, Vec3};

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
use std::arch::wasm32::{
    f32x4, f32x4_abs, f32x4_add, f32x4_extract_lane, f32x4_gt, f32x4_le, f32x4_lt, f32x4_mul,
    f32x4_splat, f32x4_sub, i32x4_bitmask, v128_and,
};

/// Maximum number of 3D Gaussian splats accepted in a single [`SplatCloud`].
pub const MAX_SPLATS: usize = 500_000;

/// Spherical harmonics degree-0 basis constant `1 / (2 * sqrt(pi))`.
pub const SH_C0: f32 = 0.282_094_8;

/// Spherical harmonics degree-1 basis constant `sqrt(3 / (4 * pi))`.
pub const SH_C1: f32 = 0.488_602_52;

/// Byte size of one Antimatter15 `.splat` record (`pos` 12B + `scale` 12B + `rgba` 4B + `rot` 4B).
const SPLAT_RECORD_BYTES: usize = 32;

/// Minimum positive camera-space depth kept during culling.
const NEAR_CULL_Z: f32 = 0.05;

/// Conservative clip-space guard multiplier for frustum culling (`|x|, |y| <= 1.35 * w`).
const FRUSTUM_PAD: f32 = 1.35;

/// Maximum header length scanned when parsing binary `.ply` files (1 MiB).
const MAX_PLY_HEADER_BYTES: usize = 1024 * 1024;

/// 64-byte, 16-byte aligned GPU instance payload for one sorted 3D Gaussian splat.
///
/// Matches both `WebGL 2` instanced `vec4` vertex attributes and `WebGPU` storage
/// buffer layouts without padding drift.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct SplatGpuInstance {
    /// World center `(x, y, z)` and sigmoid opacity in `0.0..=1.0`.
    pub pos_opacity: [f32; 4],
    /// Upper-triangle 3D covariance entries `(c00, c01, c02, c11)`.
    pub cov_a: [f32; 4],
    /// Remaining upper-triangle 3D covariance entries `(c12, c22, pad0, pad1)`.
    pub cov_b: [f32; 4],
    /// Evaluated view-dependent linear `RGB` `(r, g, b)` and padding.
    pub color_pad: [f32; 4],
}

/// Summary metadata for a [`SplatCloud`].
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct SplatInfo {
    /// Total number of splats stored in the cloud.
    pub count: usize,
    /// Axis-aligned minimum world-space position (`[0.0; 3]` when empty).
    pub bounds_min: [f32; 3],
    /// Axis-aligned maximum world-space position (`[0.0; 3]` when empty).
    pub bounds_max: [f32; 3],
    /// Whether view-dependent `SH1` directional coefficients are populated.
    pub has_sh1: bool,
    /// Heap memory footprint of the cloud and its reusable sort buffers in bytes.
    pub memory_bytes: usize,
}

/// Structure-of-arrays (`SoA`) 3D Gaussian splat cloud with zero-allocation per-frame sorting.
#[derive(Clone, Debug, Default)]
pub struct SplatCloud {
    /// World-space X coordinates (contiguous for `f32x4` `SIMD` projection).
    pub pos_x: Vec<f32>,
    /// World-space Y coordinates (contiguous for `f32x4` `SIMD` projection).
    pub pos_y: Vec<f32>,
    /// World-space Z coordinates (contiguous for `f32x4` `SIMD` projection).
    pub pos_z: Vec<f32>,
    /// Sigmoid opacities in `0.0..=1.0`.
    pub opacities: Vec<f32>,
    /// Precomputed upper-triangle 3D covariance `[c00, c01, c02, c11, c12, c22]`.
    pub cov3d: Vec<[f32; 6]>,
    /// `SH0` DC base color decoded to linear `RGB`.
    pub base_colors: Vec<[f32; 3]>,
    /// Optional `SH1` view-dependent directional terms `[Y1,-1, Y1,0, Y1,1]` in `RGB`; empty if `SH0`-only.
    pub sh1: Vec<[[f32; 3]; 3]>,
    /// Linear Gaussian scales `(sx, sy, sz)` retained for lossless `.splat` export.
    pub scales: Vec<[f32; 3]>,
    /// Unit quaternions `(w, x, y, z)` retained for lossless `.splat` export.
    pub rotations: Vec<[f32; 4]>,
    bounds_min: [f32; 3],
    bounds_max: [f32; 3],
    vis_z: Vec<f32>,
    depths: Vec<u16>,
    indices_a: Vec<u32>,
    indices_b: Vec<u32>,
    sorted_gpu: Vec<SplatGpuInstance>,
}

/// Compute the upper-triangle 3D covariance matrix `Sigma = R * S * S^T * R^T`.
///
/// Normalizes `rot_wxyz` (`[w, x, y, z]`) to a unit quaternion (falling back to
/// identity on degenerate or non-finite inputs), builds `M = R * diag(scale)`,
/// and returns `[c00, c01, c02, c11, c12, c22]`.
#[must_use]
#[inline]
pub fn compute_cov3d(scale: Vec3, rot_wxyz: [f32; 4]) -> [f32; 6] {
    let [qw, qx, qy, qz] = normalize_quat_wxyz(rot_wxyz);
    let sx = if scale.x.is_finite() { scale.x } else { 0.0 };
    let sy = if scale.y.is_finite() { scale.y } else { 0.0 };
    let sz = if scale.z.is_finite() { scale.z } else { 0.0 };

    let xx = qx * qx;
    let yy = qy * qy;
    let zz = qz * qz;
    let xy = qx * qy;
    let xz = qx * qz;
    let yz = qy * qz;
    let wx = qw * qx;
    let wy = qw * qy;
    let wz = qw * qz;

    // Columns of M = R * diag(sx, sy, sz).
    let m00 = (1.0 - 2.0 * (yy + zz)) * sx;
    let m10 = (2.0 * (xy + wz)) * sx;
    let m20 = (2.0 * (xz - wy)) * sx;

    let m01 = (2.0 * (xy - wz)) * sy;
    let m11 = (1.0 - 2.0 * (xx + zz)) * sy;
    let m21 = (2.0 * (yz + wx)) * sy;

    let m02 = (2.0 * (xz + wy)) * sz;
    let m12 = (2.0 * (yz - wx)) * sz;
    let m22 = (1.0 - 2.0 * (xx + yy)) * sz;

    // Sigma = M * M^T (dot products of rows of M).
    let c00 = m00 * m00 + m01 * m01 + m02 * m02;
    let c01 = m00 * m10 + m01 * m11 + m02 * m12;
    let c02 = m00 * m20 + m01 * m21 + m02 * m22;
    let c11 = m10 * m10 + m11 * m11 + m12 * m12;
    let c12 = m10 * m20 + m11 * m21 + m12 * m22;
    let c22 = m20 * m20 + m21 * m21 + m22 * m22;

    [c00, c01, c02, c11, c12, c22]
}

impl SplatCloud {
    /// Allocate an empty [`SplatCloud`] with pre-sized storage and sort scratch buffers.
    fn with_capacity(count: usize, with_sh1: bool) -> Self {
        Self {
            pos_x: Vec::with_capacity(count),
            pos_y: Vec::with_capacity(count),
            pos_z: Vec::with_capacity(count),
            opacities: Vec::with_capacity(count),
            cov3d: Vec::with_capacity(count),
            base_colors: Vec::with_capacity(count),
            sh1: if with_sh1 {
                Vec::with_capacity(count)
            } else {
                Vec::new()
            },
            scales: Vec::with_capacity(count),
            rotations: Vec::with_capacity(count),
            bounds_min: [0.0; 3],
            bounds_max: [0.0; 3],
            vis_z: Vec::with_capacity(count),
            depths: vec![0u16; count],
            indices_a: Vec::with_capacity(count),
            indices_b: vec![0u32; count],
            sorted_gpu: Vec::with_capacity(count),
        }
    }

    /// Parse the standard 32-byte-per-splat Antimatter15 `.splat` binary format.
    ///
    /// Record layout: `pos: [f32; 3]` (12B), `scale: [f32; 3]` (12B),
    /// `rgba: [u8; 4]` (4B, `sRGB` decoded to linear `RGB` plus `alpha / 255`),
    /// `rot: [u8; 4]` (4B, `(b - 128) / 128` normalized to unit `(w, x, y, z)`).
    ///
    /// # Errors
    /// Returns an error if `bytes.len()` is not a multiple of 32, the splat
    /// count exceeds [`MAX_SPLATS`], or any position/scale value is non-finite
    /// or negative where non-negative is required.
    pub fn from_splat_bytes(bytes: &[u8]) -> Result<Self> {
        ensure!(
            bytes.len().is_multiple_of(SPLAT_RECORD_BYTES),
            "invalid .splat length {}: must be a multiple of {SPLAT_RECORD_BYTES} bytes",
            bytes.len()
        );
        let count = bytes.len() / SPLAT_RECORD_BYTES;
        ensure!(
            count <= MAX_SPLATS,
            "splat count {count} exceeds MAX_SPLATS ({MAX_SPLATS})"
        );
        if count == 0 {
            return Ok(Self::default());
        }

        let mut cloud = Self::with_capacity(count, false);
        let mut bmin = [f32::INFINITY; 3];
        let mut bmax = [f32::NEG_INFINITY; 3];

        for (idx, chunk) in bytes.chunks_exact(SPLAT_RECORD_BYTES).enumerate() {
            let px = read_f32_le(chunk, 0);
            let py = read_f32_le(chunk, 4);
            let pz = read_f32_le(chunk, 8);
            let sx = read_f32_le(chunk, 12);
            let sy = read_f32_le(chunk, 16);
            let sz = read_f32_le(chunk, 20);

            ensure!(
                px.is_finite() && py.is_finite() && pz.is_finite(),
                "non-finite splat position at index {idx}"
            );
            ensure!(
                sx.is_finite()
                    && sy.is_finite()
                    && sz.is_finite()
                    && sx >= 0.0
                    && sy >= 0.0
                    && sz >= 0.0,
                "invalid splat scale at index {idx}"
            );

            let color = [
                srgb_u8_to_linear(chunk[24]),
                srgb_u8_to_linear(chunk[25]),
                srgb_u8_to_linear(chunk[26]),
            ];
            let opacity = f32::from(chunk[27]) / 255.0;
            let rot = normalize_quat_wxyz([
                (f32::from(chunk[28]) - 128.0) / 128.0,
                (f32::from(chunk[29]) - 128.0) / 128.0,
                (f32::from(chunk[30]) - 128.0) / 128.0,
                (f32::from(chunk[31]) - 128.0) / 128.0,
            ]);

            cloud.push_validated([px, py, pz], [sx, sy, sz], rot, color, opacity, None);
            expand_bounds(&mut bmin, &mut bmax, [px, py, pz]);
        }

        cloud.bounds_min = bmin;
        cloud.bounds_max = bmax;
        Ok(cloud)
    }

    /// Parse an Inria 3DGS `format binary_little_endian 1.0` `.ply` buffer.
    ///
    /// Handles arbitrary vertex property ordering, `f_dc_0..2` (`0.5 + SH_C0 * dc`),
    /// optional `f_rest_*` `SH1` directional terms (supporting degree 1, 2, or 3
    /// channel-grouped layouts), `opacity` (`1 / (1 + exp(-raw))`), `scale_0..2`
    /// (`exp(raw)`), normalized `rot_0..3` `(w, x, y, z)`, and skips unknown
    /// scalar properties cleanly.
    ///
    /// # Errors
    /// Returns an error if the header is malformed, the format is not
    /// `binary_little_endian 1.0`, required `x`/`y`/`z` properties are missing,
    /// the vertex count exceeds [`MAX_SPLATS`], the binary payload is truncated,
    /// or decoded numeric values are non-finite.
    pub fn from_ply_bytes(bytes: &[u8]) -> Result<Self> {
        let header = parse_ply_header(bytes)?;
        ensure!(
            header.vertex_count <= MAX_SPLATS,
            "PLY vertex count {} exceeds MAX_SPLATS ({MAX_SPLATS})",
            header.vertex_count
        );
        if header.vertex_count == 0 {
            return Ok(Self::default());
        }
        ensure!(
            header.vertex_stride > 0,
            "PLY element vertex has zero byte stride"
        );

        let payload = bytes
            .get(header.payload_offset..)
            .ok_or_else(|| anyhow::anyhow!("PLY binary payload offset out of bounds"))?;
        let required_bytes = header
            .vertex_count
            .checked_mul(header.vertex_stride)
            .ok_or_else(|| anyhow::anyhow!("PLY vertex byte size overflow"))?;
        let data_end = header
            .pre_vertex_bytes
            .checked_add(required_bytes)
            .ok_or_else(|| anyhow::anyhow!("PLY binary offset overflow"))?;
        ensure!(
            payload.len() >= data_end,
            "truncated PLY binary payload: expected at least {data_end} bytes, got {}",
            payload.len()
        );

        let vertex_bytes = &payload[header.pre_vertex_bytes..data_end];
        let has_sh1 = header.sh1_props.is_some();
        let mut cloud = Self::with_capacity(header.vertex_count, has_sh1);
        let mut bmin = [f32::INFINITY; 3];
        let mut bmax = [f32::NEG_INFINITY; 3];

        for (idx, record) in vertex_bytes.chunks_exact(header.vertex_stride).enumerate() {
            let px = read_ply_prop(record, header.prop_x);
            let py = read_ply_prop(record, header.prop_y);
            let pz = read_ply_prop(record, header.prop_z);
            ensure!(
                px.is_finite() && py.is_finite() && pz.is_finite(),
                "non-finite PLY vertex position at index {idx}"
            );

            let color = decode_ply_color(record, &header, idx)?;
            let opacity = match header.prop_opacity {
                Some(prop) => {
                    let raw = read_ply_prop(record, prop);
                    ensure!(raw.is_finite(), "non-finite PLY opacity at index {idx}");
                    sigmoid(raw)
                }
                None => 1.0,
            };

            let scale = decode_ply_scale(record, header.prop_scale, idx)?;
            let rot = decode_ply_rot(record, header.prop_rot, idx)?;

            let sh1_item = match header.sh1_props {
                Some(sh1_grid) => {
                    let mut coeffs = [[0.0_f32; 3]; 3];
                    for basis in 0..3 {
                        for chan in 0..3 {
                            let val = read_ply_prop(record, sh1_grid[basis][chan]);
                            ensure!(
                                val.is_finite(),
                                "non-finite PLY f_rest value at index {idx}"
                            );
                            coeffs[basis][chan] = val;
                        }
                    }
                    Some(coeffs)
                }
                None => None,
            };

            cloud.push_validated([px, py, pz], scale, rot, color, opacity, sh1_item);
            expand_bounds(&mut bmin, &mut bmax, [px, py, pz]);
        }

        cloud.bounds_min = bmin;
        cloud.bounds_max = bmax;
        Ok(cloud)
    }

    /// Construct a [`SplatCloud`] directly from raw per-splat arrays.
    ///
    /// `rotations` use `[w, x, y, z]` order and are normalized automatically.
    /// `colors` are linear `RGB`; `opacities` are clamped to `0.0..=1.0`.
    ///
    /// # Errors
    /// Returns an error if input slice lengths differ, the count exceeds
    /// [`MAX_SPLATS`], or any numeric input is non-finite (or any scale is negative).
    pub fn from_raw(
        positions: &[[f32; 3]],
        scales: &[[f32; 3]],
        rotations: &[[f32; 4]],
        colors: &[[f32; 3]],
        opacities: &[f32],
    ) -> Result<Self> {
        let count = positions.len();
        ensure!(
            scales.len() == count
                && rotations.len() == count
                && colors.len() == count
                && opacities.len() == count,
            "mismatched splat slice lengths: positions={}, scales={}, rotations={}, colors={}, opacities={}",
            positions.len(),
            scales.len(),
            rotations.len(),
            colors.len(),
            opacities.len()
        );
        ensure!(
            count <= MAX_SPLATS,
            "splat count {count} exceeds MAX_SPLATS ({MAX_SPLATS})"
        );
        if count == 0 {
            return Ok(Self::default());
        }

        let mut cloud = Self::with_capacity(count, false);
        let mut bmin = [f32::INFINITY; 3];
        let mut bmax = [f32::NEG_INFINITY; 3];

        for i in 0..count {
            let pos = positions[i];
            let scl = scales[i];
            let raw_rot = rotations[i];
            let col = colors[i];
            let op = opacities[i];

            ensure!(
                pos.iter().all(|v| v.is_finite()),
                "non-finite position at index {i}"
            );
            ensure!(
                scl.iter().all(|v| v.is_finite() && *v >= 0.0),
                "invalid scale at index {i}"
            );
            ensure!(
                raw_rot.iter().all(|v| v.is_finite()),
                "non-finite rotation at index {i}"
            );
            ensure!(
                col.iter().all(|v| v.is_finite()),
                "non-finite color at index {i}"
            );
            ensure!(op.is_finite(), "non-finite opacity at index {i}");

            let rot = normalize_quat_wxyz(raw_rot);
            cloud.push_validated(pos, scl, rot, col, op.clamp(0.0, 1.0), None);
            expand_bounds(&mut bmin, &mut bmax, pos);
        }

        cloud.bounds_min = bmin;
        cloud.bounds_max = bmax;
        Ok(cloud)
    }

    /// Serialize this cloud to the 32-byte-per-splat Antimatter15 `.splat` binary format.
    #[must_use]
    pub fn to_splat_bytes(&self) -> Vec<u8> {
        let count = self.len();
        let mut out = Vec::with_capacity(count * SPLAT_RECORD_BYTES);

        for i in 0..count {
            out.extend_from_slice(&self.pos_x[i].to_le_bytes());
            out.extend_from_slice(&self.pos_y[i].to_le_bytes());
            out.extend_from_slice(&self.pos_z[i].to_le_bytes());

            let scl = self.scales.get(i).copied().unwrap_or([0.01; 3]);
            out.extend_from_slice(&scl[0].to_le_bytes());
            out.extend_from_slice(&scl[1].to_le_bytes());
            out.extend_from_slice(&scl[2].to_le_bytes());

            let col = self.base_colors[i];
            out.push(linear_to_srgb_u8(col[0]));
            out.push(linear_to_srgb_u8(col[1]));
            out.push(linear_to_srgb_u8(col[2]));
            out.push(unit_f32_to_u8(self.opacities[i]));

            let rot = normalize_quat_wxyz(
                self.rotations
                    .get(i)
                    .copied()
                    .unwrap_or([1.0, 0.0, 0.0, 0.0]),
            );
            for comp in rot {
                out.push(rot_comp_to_u8(comp));
            }
        }
        out
    }

    /// Attach or replace optional `SH1` directional coefficients (`sh1.len() == self.len()` or empty).
    ///
    /// # Errors
    /// Returns an error if `sh1` is neither empty nor equal in length to `self.len()`,
    /// or contains any non-finite value.
    pub fn set_sh1(&mut self, sh1: Vec<[[f32; 3]; 3]>) -> Result<()> {
        ensure!(
            sh1.is_empty() || sh1.len() == self.len(),
            "SH1 length {} must be 0 or match splat count {}",
            sh1.len(),
            self.len()
        );
        for (idx, basis) in sh1.iter().enumerate() {
            for rgb in basis {
                ensure!(
                    rgb.iter().all(|v| v.is_finite()),
                    "non-finite SH1 coefficient at index {idx}"
                );
            }
        }
        self.sh1 = sh1;
        Ok(())
    }

    /// Generate a deterministic colorful 3D spiral-galaxy and tilted-torus
    /// sculpture of oriented anisotropic 3D Gaussians.
    ///
    /// `count` is clamped to [`MAX_SPLATS`].
    #[must_use]
    pub fn generate_procedural(count: usize, seed: u64) -> Self {
        let count = count.min(MAX_SPLATS);
        if count == 0 {
            return Self::default();
        }

        let mut cloud = Self::with_capacity(count, false);
        let mut rng = SplitMix64::new(seed ^ 0x9E37_79B9_7F4A_7C15);
        let mut bmin = [f32::INFINITY; 3];
        let mut bmax = [f32::NEG_INFINITY; 3];

        // Scale splat footprint smoothly with point density.
        let density_scale = (20_000.0_f32 / usize_to_f32(count).max(64.0))
            .cbrt()
            .clamp(0.45, 2.2);
        let (sin_tilt, cos_tilt) = 0.48_f32.sin_cos();

        for i in 0..count {
            let (pos, tangent, normal, scale, color, opacity) =
                sample_procedural_splat(i, density_scale, sin_tilt, cos_tilt, &mut rng);
            let rot = quat_from_tangent_normal(tangent, normal);
            let p_arr = pos.to_array();
            cloud.push_validated(p_arr, scale, rot, color, opacity, None);
            expand_bounds(&mut bmin, &mut bmax, p_arr);
        }

        cloud.bounds_min = bmin;
        cloud.bounds_max = bmax;
        cloud
    }

    /// Number of 3D Gaussian splats in this cloud.
    #[must_use]
    #[inline]
    pub fn len(&self) -> usize {
        self.pos_x.len()
    }

    /// Returns `true` when this cloud contains zero splats.
    #[must_use]
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.pos_x.is_empty()
    }

    /// Return the world-space position of splat `index`, or `None` if out of bounds.
    #[must_use]
    #[inline]
    pub fn position(&self, index: usize) -> Option<[f32; 3]> {
        if index < self.len() {
            Some([self.pos_x[index], self.pos_y[index], self.pos_z[index]])
        } else {
            None
        }
    }

    /// Return `(bounds_min, bounds_max)` of the splat cloud.
    #[must_use]
    #[inline]
    pub fn bounds(&self) -> ([f32; 3], [f32; 3]) {
        (self.bounds_min, self.bounds_max)
    }

    /// Return summary metadata including count, world bounds, `SH1` presence, and memory usage.
    #[must_use]
    pub fn info(&self) -> SplatInfo {
        let memory_bytes = self.pos_x.capacity() * size_of::<f32>()
            + self.pos_y.capacity() * size_of::<f32>()
            + self.pos_z.capacity() * size_of::<f32>()
            + self.opacities.capacity() * size_of::<f32>()
            + self.cov3d.capacity() * size_of::<[f32; 6]>()
            + self.base_colors.capacity() * size_of::<[f32; 3]>()
            + self.sh1.capacity() * size_of::<[[f32; 3]; 3]>()
            + self.scales.capacity() * size_of::<[f32; 3]>()
            + self.rotations.capacity() * size_of::<[f32; 4]>()
            + self.vis_z.capacity() * size_of::<f32>()
            + self.depths.capacity() * size_of::<u16>()
            + self.indices_a.capacity() * size_of::<u32>()
            + self.indices_b.capacity() * size_of::<u32>()
            + self.sorted_gpu.capacity() * size_of::<SplatGpuInstance>();

        SplatInfo {
            count: self.len(),
            bounds_min: self.bounds_min,
            bounds_max: self.bounds_max,
            has_sh1: !self.sh1.is_empty(),
            memory_bytes,
        }
    }

    /// Access the most recently sorted GPU instance slice without re-sorting.
    #[must_use]
    #[inline]
    pub fn last_sorted(&self) -> &[SplatGpuInstance] {
        &self.sorted_gpu
    }

    /// Cull behind-camera and out-of-frustum splats, depth-sort visible splats
    /// strictly back-to-front using a zero-allocation 2-pass 8-bit O(N) radix
    /// sort, evaluate `SH1` view-dependent colors when present, and return the
    /// packed [`SplatGpuInstance`] slice ready for GPU upload.
    pub fn sort_for_camera(
        &mut self,
        view_proj: Mat4,
        camera_pos: Vec3,
        camera_fwd: Vec3,
    ) -> &[SplatGpuInstance] {
        self.sorted_gpu.clear();
        let n = self.len();
        if n == 0 || !camera_pos.is_finite() || !camera_fwd.is_finite() || !view_proj.is_finite() {
            return &self.sorted_gpu;
        }
        let fwd = camera_fwd.normalize_or_zero();
        if fwd == Vec3::ZERO {
            return &self.sorted_gpu;
        }

        // Guard scratch capacities in case public Vecs were extended manually.
        if self.depths.len() < n {
            self.depths.resize(n, 0);
        }
        if self.indices_b.len() < n {
            self.indices_b.resize(n, 0);
        }

        // Pass 1: camera-space depth projection + conservative frustum/near culling.
        let (min_z, max_z) = self.project_and_cull(view_proj, camera_pos, fwd);
        let vis_count = self.indices_a.len();
        if vis_count == 0 {
            return &self.sorted_gpu;
        }

        // Pass 2 & 3: 16-bit depth quantization + 2-pass 8-bit O(N) radix sort.
        let range = max_z - min_z;
        if vis_count > 1 && range > 1e-6 {
            self.radix_sort_visible(vis_count, max_z, range);
        }

        // Pass 4: pack sorted 64-byte GPU instances (evaluating SH1 when present).
        self.pack_sorted_gpu(camera_pos);
        &self.sorted_gpu
    }

    /// Append one pre-validated splat into the `SoA` storage.
    #[inline]
    fn push_validated(
        &mut self,
        pos: [f32; 3],
        scale: [f32; 3],
        rot: [f32; 4],
        color: [f32; 3],
        opacity: f32,
        sh1: Option<[[f32; 3]; 3]>,
    ) {
        self.pos_x.push(pos[0]);
        self.pos_y.push(pos[1]);
        self.pos_z.push(pos[2]);
        self.opacities.push(opacity);
        self.cov3d.push(compute_cov3d(Vec3::from_array(scale), rot));
        self.base_colors.push(color);
        if let Some(coeffs) = sh1 {
            self.sh1.push(coeffs);
        }
        self.scales.push(scale);
        self.rotations.push(rot);
    }

    /// Project splat centers to camera depth `dot(pos - camera_pos, fwd)` and
    /// clip space, populating `self.indices_a` and `self.vis_z` for visible splats.
    fn project_and_cull(&mut self, view_proj: Mat4, camera_pos: Vec3, fwd: Vec3) -> (f32, f32) {
        self.indices_a.clear();
        self.vis_z.clear();

        let n = self.pos_x.len();
        let r0 = [
            view_proj.x_axis.x,
            view_proj.y_axis.x,
            view_proj.z_axis.x,
            view_proj.w_axis.x,
        ];
        let r1 = [
            view_proj.x_axis.y,
            view_proj.y_axis.y,
            view_proj.z_axis.y,
            view_proj.w_axis.y,
        ];
        let r3 = [
            view_proj.x_axis.w,
            view_proj.y_axis.w,
            view_proj.z_axis.w,
            view_proj.w_axis.w,
        ];

        let mut min_z = f32::INFINITY;
        let mut max_z = f32::NEG_INFINITY;

        #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
        let mut i = self.project_and_cull_simd(camera_pos, fwd, r0, r1, r3, &mut min_z, &mut max_z);
        #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
        let mut i = 0usize;

        let px = &self.pos_x;
        let py = &self.pos_y;
        let pz = &self.pos_z;

        while i < n {
            let x = px[i];
            let y = py[i];
            let z_pos = pz[i];
            let depth = (x - camera_pos.x) * fwd.x
                + (y - camera_pos.y) * fwd.y
                + (z_pos - camera_pos.z) * fwd.z;
            if depth > NEAR_CULL_Z && depth.is_finite() {
                let clip_w = r3[0] * x + r3[1] * y + r3[2] * z_pos + r3[3];
                if clip_w > 0.0 {
                    let lim = FRUSTUM_PAD * clip_w;
                    let clip_x = r0[0] * x + r0[1] * y + r0[2] * z_pos + r0[3];
                    let clip_y = r1[0] * x + r1[1] * y + r1[2] * z_pos + r1[3];
                    if clip_x.abs() <= lim && clip_y.abs() <= lim {
                        self.indices_a.push(usize_to_u32(i));
                        self.vis_z.push(depth);
                        min_z = min_z.min(depth);
                        max_z = max_z.max(depth);
                    }
                }
            }
            i += 1;
        }

        (min_z, max_z)
    }

    /// 4-wide safe `WASM` `SIMD128` projection and frustum-cull fast path.
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    #[allow(clippy::too_many_arguments)]
    fn project_and_cull_simd(
        &mut self,
        camera_pos: Vec3,
        fwd: Vec3,
        r0: [f32; 4],
        r1: [f32; 4],
        r3: [f32; 4],
        min_z: &mut f32,
        max_z: &mut f32,
    ) -> usize {
        let px = &self.pos_x;
        let py = &self.pos_y;
        let pz = &self.pos_z;

        let vcx = f32x4_splat(camera_pos.x);
        let vcy = f32x4_splat(camera_pos.y);
        let vcz = f32x4_splat(camera_pos.z);
        let vfx = f32x4_splat(fwd.x);
        let vfy = f32x4_splat(fwd.y);
        let vfz = f32x4_splat(fwd.z);

        let vr0 = [
            f32x4_splat(r0[0]),
            f32x4_splat(r0[1]),
            f32x4_splat(r0[2]),
            f32x4_splat(r0[3]),
        ];
        let vr1 = [
            f32x4_splat(r1[0]),
            f32x4_splat(r1[1]),
            f32x4_splat(r1[2]),
            f32x4_splat(r1[3]),
        ];
        let vr3 = [
            f32x4_splat(r3[0]),
            f32x4_splat(r3[1]),
            f32x4_splat(r3[2]),
            f32x4_splat(r3[3]),
        ];

        let vnear = f32x4_splat(NEAR_CULL_Z);
        let vinf = f32x4_splat(f32::INFINITY);
        let vzero = f32x4_splat(0.0);
        let vpad = f32x4_splat(FRUSTUM_PAD);

        let simd_end = px.len() & !3;
        let mut i = 0usize;
        while i < simd_end {
            let vx = f32x4(px[i], px[i + 1], px[i + 2], px[i + 3]);
            let vy = f32x4(py[i], py[i + 1], py[i + 2], py[i + 3]);
            let vz_pos = f32x4(pz[i], pz[i + 1], pz[i + 2], pz[i + 3]);

            let vdepth = f32x4_add(
                f32x4_add(
                    f32x4_mul(f32x4_sub(vx, vcx), vfx),
                    f32x4_mul(f32x4_sub(vy, vcy), vfy),
                ),
                f32x4_mul(f32x4_sub(vz_pos, vcz), vfz),
            );

            let vclip_x = f32x4_add(
                f32x4_add(f32x4_mul(vr0[0], vx), f32x4_mul(vr0[1], vy)),
                f32x4_add(f32x4_mul(vr0[2], vz_pos), vr0[3]),
            );
            let vclip_y = f32x4_add(
                f32x4_add(f32x4_mul(vr1[0], vx), f32x4_mul(vr1[1], vy)),
                f32x4_add(f32x4_mul(vr1[2], vz_pos), vr1[3]),
            );
            let vclip_w = f32x4_add(
                f32x4_add(f32x4_mul(vr3[0], vx), f32x4_mul(vr3[1], vy)),
                f32x4_add(f32x4_mul(vr3[2], vz_pos), vr3[3]),
            );

            let vlim = f32x4_mul(vpad, vclip_w);
            let m_depth = v128_and(f32x4_gt(vdepth, vnear), f32x4_lt(vdepth, vinf));
            let m_w = f32x4_gt(vclip_w, vzero);
            let m_x = f32x4_le(f32x4_abs(vclip_x), vlim);
            let m_y = f32x4_le(f32x4_abs(vclip_y), vlim);
            let mask = i32x4_bitmask(v128_and(v128_and(m_depth, m_w), v128_and(m_x, m_y)));

            if mask != 0 {
                let zs = [
                    f32x4_extract_lane::<0>(vdepth),
                    f32x4_extract_lane::<1>(vdepth),
                    f32x4_extract_lane::<2>(vdepth),
                    f32x4_extract_lane::<3>(vdepth),
                ];
                for (lane, &z) in zs.iter().enumerate() {
                    if (mask & (1 << lane)) != 0 {
                        self.indices_a.push(usize_to_u32(i + lane));
                        self.vis_z.push(z);
                        *min_z = min_z.min(z);
                        *max_z = max_z.max(z);
                    }
                }
            }
            i += 4;
        }
        i
    }

    /// Execute a zero-allocation 2-pass 8-bit LSB-then-MSB radix sort on visible
    /// splats, mapping `[min_z, max_z]` to inverted 16-bit keys (`far -> 0`, `near -> 65535`).
    fn radix_sort_visible(&mut self, vis_count: usize, max_z: f32, range: f32) {
        let inv_range = 65_535.0 / range;
        let mut hist_lo = [0u32; 256];
        let mut hist_hi = [0u32; 256];

        for k in 0..vis_count {
            let splat_idx = self.indices_a[k] as usize;
            let key = quantize_inverted_depth(self.vis_z[k], max_z, inv_range);
            self.depths[splat_idx] = key;
            hist_lo[(key & 0xFF) as usize] += 1;
            hist_hi[(key >> 8) as usize] += 1;
        }

        let vis_u32 = usize_to_u32(vis_count);
        let first_key = self.depths[self.indices_a[0] as usize];
        let skip_lo = hist_lo[(first_key & 0xFF) as usize] == vis_u32;
        let skip_hi = hist_hi[(first_key >> 8) as usize] == vis_u32;

        if skip_lo && skip_hi {
            return;
        }

        if !skip_lo {
            prefix_sum_256(&mut hist_lo);
        }
        if !skip_hi {
            prefix_sum_256(&mut hist_hi);
        }

        if skip_lo {
            // Only high byte varies: scatter indices_a -> indices_b then swap.
            for &splat_idx in &self.indices_a[..vis_count] {
                let bucket = (self.depths[splat_idx as usize] >> 8) as usize;
                let dst = hist_hi[bucket] as usize;
                hist_hi[bucket] += 1;
                self.indices_b[dst] = splat_idx;
            }
            self.indices_a.clear();
            self.indices_a
                .extend_from_slice(&self.indices_b[..vis_count]);
        } else if skip_hi {
            // Only low byte varies: scatter indices_a -> indices_b then copy back.
            for &splat_idx in &self.indices_a[..vis_count] {
                let bucket = (self.depths[splat_idx as usize] & 0xFF) as usize;
                let dst = hist_lo[bucket] as usize;
                hist_lo[bucket] += 1;
                self.indices_b[dst] = splat_idx;
            }
            self.indices_a.clear();
            self.indices_a
                .extend_from_slice(&self.indices_b[..vis_count]);
        } else {
            // Standard 2-pass 8-bit radix sort: indices_a -> indices_b -> indices_a.
            for &splat_idx in &self.indices_a[..vis_count] {
                let bucket = (self.depths[splat_idx as usize] & 0xFF) as usize;
                let dst = hist_lo[bucket] as usize;
                hist_lo[bucket] += 1;
                self.indices_b[dst] = splat_idx;
            }
            for &splat_idx in &self.indices_b[..vis_count] {
                let bucket = (self.depths[splat_idx as usize] >> 8) as usize;
                let dst = hist_hi[bucket] as usize;
                hist_hi[bucket] += 1;
                self.indices_a[dst] = splat_idx;
            }
        }
    }

    /// Pack sorted visible splats into `self.sorted_gpu`, evaluating `SH1` when populated.
    fn pack_sorted_gpu(&mut self, camera_pos: Vec3) {
        let has_sh1 = self.sh1.len() == self.pos_x.len() && !self.sh1.is_empty();
        if has_sh1 {
            for &splat_idx in &self.indices_a {
                let idx = splat_idx as usize;
                let px = self.pos_x[idx];
                let py = self.pos_y[idx];
                let pz = self.pos_z[idx];
                let cov = self.cov3d[idx];
                let base = self.base_colors[idx];
                let sh1 = self.sh1[idx];

                let dir = Vec3::new(px - camera_pos.x, py - camera_pos.y, pz - camera_pos.z)
                    .normalize_or_zero();
                let r = (base[0]
                    + SH_C1 * (-sh1[0][0] * dir.y + sh1[1][0] * dir.z - sh1[2][0] * dir.x))
                    .max(0.0);
                let g = (base[1]
                    + SH_C1 * (-sh1[0][1] * dir.y + sh1[1][1] * dir.z - sh1[2][1] * dir.x))
                    .max(0.0);
                let b = (base[2]
                    + SH_C1 * (-sh1[0][2] * dir.y + sh1[1][2] * dir.z - sh1[2][2] * dir.x))
                    .max(0.0);

                self.sorted_gpu.push(SplatGpuInstance {
                    pos_opacity: [px, py, pz, self.opacities[idx]],
                    cov_a: [cov[0], cov[1], cov[2], cov[3]],
                    cov_b: [cov[4], cov[5], 0.0, 0.0],
                    color_pad: [r, g, b, 0.0],
                });
            }
        } else {
            for &splat_idx in &self.indices_a {
                let idx = splat_idx as usize;
                let cov = self.cov3d[idx];
                let base = self.base_colors[idx];

                self.sorted_gpu.push(SplatGpuInstance {
                    pos_opacity: [
                        self.pos_x[idx],
                        self.pos_y[idx],
                        self.pos_z[idx],
                        self.opacities[idx],
                    ],
                    cov_a: [cov[0], cov[1], cov[2], cov[3]],
                    cov_b: [cov[4], cov[5], 0.0, 0.0],
                    color_pad: [base[0].max(0.0), base[1].max(0.0), base[2].max(0.0), 0.0],
                });
            }
        }
    }
}

// ---------------------------------------------------------------------------
// PLY binary header & property decoding helpers
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug)]
enum PlyType {
    I8,
    U8,
    I16,
    U16,
    I32,
    U32,
    F32,
    F64,
}

impl PlyType {
    fn parse(token: &str) -> Option<Self> {
        match token {
            "char" | "int8" => Some(Self::I8),
            "uchar" | "uint8" => Some(Self::U8),
            "short" | "int16" => Some(Self::I16),
            "ushort" | "uint16" => Some(Self::U16),
            "int" | "int32" => Some(Self::I32),
            "uint" | "uint32" => Some(Self::U32),
            "float" | "float32" => Some(Self::F32),
            "double" | "float64" => Some(Self::F64),
            _ => None,
        }
    }

    const fn byte_size(self) -> usize {
        match self {
            Self::I8 | Self::U8 => 1,
            Self::I16 | Self::U16 => 2,
            Self::I32 | Self::U32 | Self::F32 => 4,
            Self::F64 => 8,
        }
    }
}

#[derive(Clone, Copy, Debug)]
struct PlyProp {
    offset: usize,
    ty: PlyType,
}

struct PlyHeader {
    vertex_count: usize,
    vertex_stride: usize,
    payload_offset: usize,
    pre_vertex_bytes: usize,
    prop_x: PlyProp,
    prop_y: PlyProp,
    prop_z: PlyProp,
    prop_dc: Option<[PlyProp; 3]>,
    prop_rgb: Option<[PlyProp; 3]>,
    prop_opacity: Option<PlyProp>,
    prop_scale: Option<[PlyProp; 3]>,
    prop_rot: Option<[PlyProp; 4]>,
    sh1_props: Option<[[PlyProp; 3]; 3]>,
}

#[allow(clippy::too_many_lines)]
fn parse_ply_header(bytes: &[u8]) -> Result<PlyHeader> {
    let mut cursor = 0usize;
    let mut saw_ply_magic = false;
    let mut is_binary_le = false;
    let mut saw_end_header = false;

    let mut current_element: Option<String> = None;
    let mut current_count = 0usize;
    let mut current_stride = 0usize;
    let mut saw_vertex_element = false;
    let mut pre_vertex_bytes = 0usize;

    let mut vertex_count = 0usize;
    let mut vertex_stride = 0usize;
    let mut prop_x: Option<PlyProp> = None;
    let mut prop_y: Option<PlyProp> = None;
    let mut prop_z: Option<PlyProp> = None;
    let mut prop_dc: [Option<PlyProp>; 3] = [None; 3];
    let mut prop_rgb: [Option<PlyProp>; 3] = [None; 3];
    let mut prop_opacity: Option<PlyProp> = None;
    let mut prop_scale: [Option<PlyProp>; 3] = [None; 3];
    let mut prop_rot: [Option<PlyProp>; 4] = [None; 4];
    let mut f_rest_list: Vec<(usize, PlyProp)> = Vec::new();

    while cursor < bytes.len() && cursor <= MAX_PLY_HEADER_BYTES {
        let line_start = cursor;
        while cursor < bytes.len() && bytes[cursor] != b'\n' {
            cursor += 1;
        }
        let line_end = cursor;
        if cursor < bytes.len() && bytes[cursor] == b'\n' {
            cursor += 1;
        }
        let raw_line = &bytes[line_start..line_end];
        let trimmed_bytes = raw_line.strip_suffix(b"\r").unwrap_or(raw_line);
        let line = std::str::from_utf8(trimmed_bytes)
            .map_err(|_| anyhow::anyhow!("PLY header contains non-UTF-8 bytes"))?
            .trim();

        if !saw_ply_magic {
            ensure!(line == "ply", "missing PLY magic line ('ply')");
            saw_ply_magic = true;
            continue;
        }

        if line == "end_header" {
            if let Some(prev) = current_element.take() {
                if prev == "vertex" {
                    vertex_stride = current_stride;
                } else if !saw_vertex_element {
                    pre_vertex_bytes = pre_vertex_bytes
                        .checked_add(current_count.checked_mul(current_stride).ok_or_else(
                            || anyhow::anyhow!("PLY pre-vertex element byte size overflow"),
                        )?)
                        .ok_or_else(|| anyhow::anyhow!("PLY pre-vertex byte offset overflow"))?;
                }
            }
            saw_end_header = true;
            break;
        }

        if line.is_empty() || line.starts_with("comment") || line.starts_with("obj_info") {
            continue;
        }

        let mut tokens = line.split_whitespace();
        match tokens.next() {
            Some("format") => {
                let kind = tokens.next().unwrap_or("");
                let version = tokens.next().unwrap_or("");
                ensure!(
                    kind == "binary_little_endian" && version == "1.0",
                    "unsupported PLY format '{kind} {version}': expected 'binary_little_endian 1.0'"
                );
                is_binary_le = true;
            }
            Some("element") => {
                if let Some(prev) = current_element.take() {
                    if prev == "vertex" {
                        vertex_stride = current_stride;
                    } else if !saw_vertex_element {
                        pre_vertex_bytes = pre_vertex_bytes
                            .checked_add(current_count.checked_mul(current_stride).ok_or_else(
                                || anyhow::anyhow!("PLY pre-vertex element byte size overflow"),
                            )?)
                            .ok_or_else(|| {
                                anyhow::anyhow!("PLY pre-vertex byte offset overflow")
                            })?;
                    }
                }
                let name = tokens
                    .next()
                    .ok_or_else(|| anyhow::anyhow!("PLY element line missing name"))?;
                let count_str = tokens
                    .next()
                    .ok_or_else(|| anyhow::anyhow!("PLY element '{name}' missing count"))?;
                let count: usize = count_str
                    .parse()
                    .map_err(|_| anyhow::anyhow!("invalid PLY element count '{count_str}'"))?;
                if name == "vertex" {
                    ensure!(!saw_vertex_element, "duplicate PLY 'element vertex'");
                    saw_vertex_element = true;
                    vertex_count = count;
                }
                current_element = Some(name.to_owned());
                current_count = count;
                current_stride = 0;
            }
            Some("property") => {
                let ty_tok = tokens
                    .next()
                    .ok_or_else(|| anyhow::anyhow!("PLY property missing type"))?;
                if ty_tok == "list" {
                    if current_element.as_deref() == Some("vertex") || !saw_vertex_element {
                        bail!("unsupported list property inside or before PLY vertex element");
                    }
                    continue;
                }
                let ty = PlyType::parse(ty_tok)
                    .ok_or_else(|| anyhow::anyhow!("unsupported PLY property type '{ty_tok}'"))?;
                let name = tokens
                    .next()
                    .ok_or_else(|| anyhow::anyhow!("PLY property missing name"))?;
                let prop = PlyProp {
                    offset: current_stride,
                    ty,
                };
                current_stride = current_stride
                    .checked_add(ty.byte_size())
                    .ok_or_else(|| anyhow::anyhow!("PLY vertex stride overflow"))?;

                if current_element.as_deref() == Some("vertex") {
                    match name {
                        "x" => prop_x = Some(prop),
                        "y" => prop_y = Some(prop),
                        "z" => prop_z = Some(prop),
                        "f_dc_0" => prop_dc[0] = Some(prop),
                        "f_dc_1" => prop_dc[1] = Some(prop),
                        "f_dc_2" => prop_dc[2] = Some(prop),
                        "red" => prop_rgb[0] = Some(prop),
                        "green" => prop_rgb[1] = Some(prop),
                        "blue" => prop_rgb[2] = Some(prop),
                        "opacity" => prop_opacity = Some(prop),
                        "scale_0" => prop_scale[0] = Some(prop),
                        "scale_1" => prop_scale[1] = Some(prop),
                        "scale_2" => prop_scale[2] = Some(prop),
                        "rot_0" => prop_rot[0] = Some(prop),
                        "rot_1" => prop_rot[1] = Some(prop),
                        "rot_2" => prop_rot[2] = Some(prop),
                        "rot_3" => prop_rot[3] = Some(prop),
                        other => {
                            if let Some(rest_idx) = other
                                .strip_prefix("f_rest_")
                                .and_then(|s| s.parse::<usize>().ok())
                            {
                                f_rest_list.push((rest_idx, prop));
                            }
                        }
                    }
                }
            }
            _ => {}
        }
    }

    ensure!(saw_ply_magic, "empty or invalid PLY input");
    ensure!(saw_end_header, "PLY header missing 'end_header'");
    ensure!(
        is_binary_le,
        "PLY header missing binary_little_endian format"
    );
    ensure!(saw_vertex_element, "PLY header missing 'element vertex'");

    let px = prop_x.ok_or_else(|| anyhow::anyhow!("PLY vertex element missing property 'x'"))?;
    let py = prop_y.ok_or_else(|| anyhow::anyhow!("PLY vertex element missing property 'y'"))?;
    let pz = prop_z.ok_or_else(|| anyhow::anyhow!("PLY vertex element missing property 'z'"))?;

    let dc = match prop_dc {
        [Some(c0), Some(c1), Some(c2)] => Some([c0, c1, c2]),
        _ => None,
    };
    let rgb = match prop_rgb {
        [Some(r), Some(g), Some(b)] => Some([r, g, b]),
        _ => None,
    };
    let scale = match prop_scale {
        [Some(s0), Some(s1), Some(s2)] => Some([s0, s1, s2]),
        _ => None,
    };
    let rot = match prop_rot {
        [Some(r0), Some(r1), Some(r2), Some(r3)] => Some([r0, r1, r2, r3]),
        _ => None,
    };
    let sh1_props = resolve_ply_sh1_props(&f_rest_list);

    Ok(PlyHeader {
        vertex_count,
        vertex_stride,
        payload_offset: cursor,
        pre_vertex_bytes,
        prop_x: px,
        prop_y: py,
        prop_z: pz,
        prop_dc: dc,
        prop_rgb: rgb,
        prop_opacity,
        prop_scale: scale,
        prop_rot: rot,
        sh1_props,
    })
}

/// Resolve the 9 `SH1` (`3 basis x 3 RGB channels`) property descriptors from
/// channel-grouped Inria `f_rest_*` properties (supports SH1=9, SH2=24, SH3=45).
fn resolve_ply_sh1_props(f_rest_list: &[(usize, PlyProp)]) -> Option<[[PlyProp; 3]; 3]> {
    let total = f_rest_list.len();
    if total < 9 || !total.is_multiple_of(3) {
        return None;
    }
    let stride = total / 3;
    let find = |target: usize| -> Option<PlyProp> {
        f_rest_list
            .iter()
            .find(|(idx, _)| *idx == target)
            .map(|(_, prop)| *prop)
    };

    let mut grid = [[PlyProp {
        offset: 0,
        ty: PlyType::F32,
    }; 3]; 3];
    for (basis, row) in grid.iter_mut().enumerate() {
        row[0] = find(basis)?;
        row[1] = find(stride + basis)?;
        row[2] = find(2 * stride + basis)?;
    }
    Some(grid)
}

fn decode_ply_color(record: &[u8], header: &PlyHeader, idx: usize) -> Result<[f32; 3]> {
    if let Some([p0, p1, p2]) = header.prop_dc {
        let dc0 = read_ply_prop(record, p0);
        let dc1 = read_ply_prop(record, p1);
        let dc2 = read_ply_prop(record, p2);
        ensure!(
            dc0.is_finite() && dc1.is_finite() && dc2.is_finite(),
            "non-finite PLY f_dc value at index {idx}"
        );
        return Ok([0.5 + SH_C0 * dc0, 0.5 + SH_C0 * dc1, 0.5 + SH_C0 * dc2]);
    }
    if let Some([pr, pg, pb]) = header.prop_rgb {
        let decode_chan = |prop: PlyProp| -> Result<f32> {
            if matches!(prop.ty, PlyType::U8) {
                Ok(srgb_u8_to_linear(record[prop.offset]))
            } else {
                let val = read_ply_prop(record, prop);
                ensure!(val.is_finite(), "non-finite PLY color value at index {idx}");
                Ok(srgb_to_linear(val.clamp(0.0, 1.0)))
            }
        };
        return Ok([decode_chan(pr)?, decode_chan(pg)?, decode_chan(pb)?]);
    }
    Ok([0.5, 0.5, 0.5])
}

fn decode_ply_scale(record: &[u8], props: Option<[PlyProp; 3]>, idx: usize) -> Result<[f32; 3]> {
    let Some([p0, p1, p2]) = props else {
        return Ok([0.01, 0.01, 0.01]);
    };
    let s0 = read_ply_prop(record, p0);
    let s1 = read_ply_prop(record, p1);
    let s2 = read_ply_prop(record, p2);
    ensure!(
        s0.is_finite() && s1.is_finite() && s2.is_finite(),
        "non-finite PLY scale value at index {idx}"
    );
    let e0 = s0.exp();
    let e1 = s1.exp();
    let e2 = s2.exp();
    ensure!(
        e0.is_finite() && e1.is_finite() && e2.is_finite(),
        "PLY exp(scale) overflow at index {idx}"
    );
    Ok([e0, e1, e2])
}

fn decode_ply_rot(record: &[u8], props: Option<[PlyProp; 4]>, idx: usize) -> Result<[f32; 4]> {
    let Some([p0, p1, p2, p3]) = props else {
        return Ok([1.0, 0.0, 0.0, 0.0]);
    };
    let rw = read_ply_prop(record, p0);
    let rx = read_ply_prop(record, p1);
    let ry = read_ply_prop(record, p2);
    let rz = read_ply_prop(record, p3);
    ensure!(
        rw.is_finite() && rx.is_finite() && ry.is_finite() && rz.is_finite(),
        "non-finite PLY rotation value at index {idx}"
    );
    Ok(normalize_quat_wxyz([rw, rx, ry, rz]))
}

#[allow(clippy::cast_precision_loss, clippy::cast_possible_truncation)]
#[inline]
fn read_ply_prop(record: &[u8], prop: PlyProp) -> f32 {
    let o = prop.offset;
    match prop.ty {
        PlyType::I8 => f32::from(i8::from_le_bytes([record[o]])),
        PlyType::U8 => f32::from(record[o]),
        PlyType::I16 => f32::from(i16::from_le_bytes([record[o], record[o + 1]])),
        PlyType::U16 => f32::from(u16::from_le_bytes([record[o], record[o + 1]])),
        PlyType::I32 => {
            i32::from_le_bytes([record[o], record[o + 1], record[o + 2], record[o + 3]]) as f32
        }
        PlyType::U32 => {
            u32::from_le_bytes([record[o], record[o + 1], record[o + 2], record[o + 3]]) as f32
        }
        PlyType::F32 => read_f32_le(record, o),
        PlyType::F64 => f64::from_le_bytes([
            record[o],
            record[o + 1],
            record[o + 2],
            record[o + 3],
            record[o + 4],
            record[o + 5],
            record[o + 6],
            record[o + 7],
        ]) as f32,
    }
}

// ---------------------------------------------------------------------------
// Math, color-space, quantization, and deterministic PRNG helpers
// ---------------------------------------------------------------------------

#[inline]
fn read_f32_le(bytes: &[u8], offset: usize) -> f32 {
    f32::from_le_bytes([
        bytes[offset],
        bytes[offset + 1],
        bytes[offset + 2],
        bytes[offset + 3],
    ])
}

#[inline]
fn sigmoid(x: f32) -> f32 {
    if x >= 0.0 {
        1.0 / (1.0 + (-x).exp())
    } else {
        let ex = x.exp();
        ex / (1.0 + ex)
    }
}

#[inline]
fn normalize_quat_wxyz(q: [f32; 4]) -> [f32; 4] {
    let len_sq = q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3];
    if len_sq > 1e-12 && len_sq.is_finite() {
        let inv = len_sq.sqrt().recip();
        [q[0] * inv, q[1] * inv, q[2] * inv, q[3] * inv]
    } else {
        [1.0, 0.0, 0.0, 0.0]
    }
}

#[inline]
fn srgb_to_linear(c: f32) -> f32 {
    if c <= 0.04045 {
        c / 12.92
    } else {
        ((c + 0.055) / 1.055).powf(2.4)
    }
}

#[inline]
fn linear_to_srgb(c: f32) -> f32 {
    let clamped = c.clamp(0.0, 1.0);
    if clamped <= 0.003_130_8 {
        clamped * 12.92
    } else {
        1.055 * clamped.powf(1.0 / 2.4) - 0.055
    }
}

#[inline]
fn srgb_u8_to_linear(byte: u8) -> f32 {
    srgb_to_linear(f32::from(byte) / 255.0)
}

#[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
#[inline]
fn linear_to_srgb_u8(val: f32) -> u8 {
    (linear_to_srgb(val) * 255.0).round().clamp(0.0, 255.0) as u8
}

#[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
#[inline]
fn unit_f32_to_u8(val: f32) -> u8 {
    (val.clamp(0.0, 1.0) * 255.0).round() as u8
}

#[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
#[inline]
fn rot_comp_to_u8(comp: f32) -> u8 {
    (comp * 128.0 + 128.0).round().clamp(0.0, 255.0) as u8
}

#[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
#[inline]
fn quantize_inverted_depth(z: f32, max_z: f32, inv_range: f32) -> u16 {
    ((max_z - z) * inv_range).clamp(0.0, 65_535.0) as u16
}

#[allow(clippy::cast_possible_truncation)]
#[inline]
fn usize_to_u32(value: usize) -> u32 {
    value as u32
}

#[allow(clippy::cast_precision_loss)]
#[inline]
fn usize_to_f32(value: usize) -> f32 {
    value as f32
}

#[inline]
fn prefix_sum_256(hist: &mut [u32; 256]) {
    let mut running = 0u32;
    for slot in hist.iter_mut() {
        let count = *slot;
        *slot = running;
        running += count;
    }
}

#[inline]
fn expand_bounds(bmin: &mut [f32; 3], bmax: &mut [f32; 3], pos: [f32; 3]) {
    for axis in 0..3 {
        bmin[axis] = bmin[axis].min(pos[axis]);
        bmax[axis] = bmax[axis].max(pos[axis]);
    }
}

fn sample_procedural_splat(
    index: usize,
    density_scale: f32,
    sin_tilt: f32,
    cos_tilt: f32,
    rng: &mut SplitMix64,
) -> (Vec3, Vec3, Vec3, [f32; 3], [f32; 3], f32) {
    let bucket = index % 10;
    if bucket < 7 {
        let arm = usize_to_f32(index % 3);
        let u = rng.next_f32();
        let radius = 0.18 + 3.05 * u.powf(0.72);
        let arm_angle = arm * (std::f32::consts::TAU / 3.0) + radius * 1.48;
        let angular_jitter = (rng.next_f32() - 0.5) * (0.42 + 0.16 * radius);
        let (sin_t, cos_t) = (arm_angle + angular_jitter).sin_cos();

        let thickness = 0.24 * (-radius * 0.55).exp() + 0.04;
        let y = (rng.next_f32() + rng.next_f32() - 1.0) * thickness;
        let pos = Vec3::new(radius * cos_t, y, radius * sin_t);

        let tangent = Vec3::new(
            -sin_t + 0.25 * cos_t,
            0.06 * (u - 0.5),
            cos_t + 0.25 * sin_t,
        )
        .normalize_or_zero();
        let base_s = (0.032 + 0.022 * rng.next_f32()) * density_scale;
        let scale = [base_s * 2.1, base_s * 0.72, base_s * 0.42];
        let rad_t = ((radius - 0.18) / 3.05).clamp(0.0, 1.0);
        let color = galaxy_arm_color(rad_t, rng.next_f32());
        let opacity = (0.48 + 0.38 * (1.0 - 0.5 * rad_t) * rng.next_f32()).clamp(0.25, 0.94);
        (pos, tangent, Vec3::Y, scale, color, opacity)
    } else if bucket < 9 {
        let phi = rng.next_f32() * std::f32::consts::TAU;
        let psi = rng.next_f32() * std::f32::consts::TAU;
        let major_r = 0.92;
        let minor_r = 0.18 * rng.next_f32().sqrt();
        let (sin_p, cos_p) = phi.sin_cos();
        let (sin_q, cos_q) = psi.sin_cos();

        let ring_r = major_r + minor_r * cos_q;
        let tilt_x = |v: Vec3| {
            Vec3::new(
                v.x,
                v.y * cos_tilt - v.z * sin_tilt,
                v.y * sin_tilt + v.z * cos_tilt,
            )
        };
        let pos = tilt_x(Vec3::new(ring_r * cos_p, minor_r * sin_q, ring_r * sin_p));
        let tangent = tilt_x(Vec3::new(-sin_p, 0.0, cos_p)).normalize_or_zero();
        let normal = tilt_x(Vec3::new(cos_q * cos_p, sin_q, cos_q * sin_p)).normalize_or_zero();

        let base_s = (0.026 + 0.016 * rng.next_f32()) * density_scale;
        let scale = [base_s * 1.9, base_s * 0.68, base_s * 0.45];
        let warm_t = 0.5 + 0.5 * (phi * 2.0).sin();
        let color = [
            0.96 - 0.18 * warm_t,
            0.62 + 0.24 * (1.0 - warm_t),
            0.22 + 0.62 * warm_t,
        ];
        let opacity = (0.58 + 0.34 * rng.next_f32()).clamp(0.35, 0.95);
        (pos, tangent, normal, scale, color, opacity)
    } else {
        let z_u = rng.next_f32() * 2.0 - 1.0;
        let az = rng.next_f32() * std::f32::consts::TAU;
        let r_xy = (1.0 - z_u * z_u).max(0.0).sqrt();
        let radius = 0.25 + 2.6 * rng.next_f32().powf(1.4);
        let dir = Vec3::new(r_xy * az.cos(), z_u * 0.65, r_xy * az.sin());
        let pos = dir * radius;

        let tangent = Vec3::new(-dir.z, 0.15, dir.x).normalize_or_zero();
        let normal = dir.normalize_or_zero();
        let base_s = (0.028 + 0.024 * rng.next_f32()) * density_scale;
        let scale = [base_s * 1.45, base_s * 0.85, base_s * 0.62];
        let color = if rng.next_f32() < 0.5 {
            [0.95, 0.82, 0.54]
        } else {
            [0.42, 0.78, 1.0]
        };
        let opacity = (0.32 + 0.35 * rng.next_f32()).clamp(0.2, 0.75);
        (pos, tangent, normal, scale, color, opacity)
    }
}

#[inline]
fn galaxy_arm_color(rad_t: f32, nebula_mix: f32) -> [f32; 3] {
    let core = [1.0_f32, 0.76, 0.36];
    let mid = [0.16_f32, 0.74, 0.98];
    let outer = [0.14_f32, 0.24, 0.86];
    let nebula = [0.88_f32, 0.22, 0.90];

    let base = if rad_t < 0.45 {
        let t = rad_t / 0.45;
        lerp_rgb(core, mid, t)
    } else {
        let t = (rad_t - 0.45) / 0.55;
        lerp_rgb(mid, outer, t)
    };

    if nebula_mix > 0.78 {
        let k = ((nebula_mix - 0.78) / 0.22) * 0.75;
        lerp_rgb(base, nebula, k)
    } else {
        base
    }
}

#[inline]
fn lerp_rgb(a: [f32; 3], b: [f32; 3], t: f32) -> [f32; 3] {
    [
        a[0] + (b[0] - a[0]) * t,
        a[1] + (b[1] - a[1]) * t,
        a[2] + (b[2] - a[2]) * t,
    ]
}

/// Build a unit `(w, x, y, z)` quaternion whose local +X aligns with `tangent`
/// and local +Y aligns as closely as possible with `normal`.
fn quat_from_tangent_normal(tangent: Vec3, normal: Vec3) -> [f32; 4] {
    let x_axis = if tangent.length_squared() > 1e-8 {
        tangent.normalize()
    } else {
        Vec3::X
    };
    let mut z_axis = x_axis.cross(normal);
    if z_axis.length_squared() <= 1e-8 {
        let fallback = if x_axis.y.abs() < 0.9 {
            Vec3::Y
        } else {
            Vec3::Z
        };
        z_axis = x_axis.cross(fallback);
    }
    let z_axis = z_axis.normalize();
    let y_axis = z_axis.cross(x_axis).normalize();

    let mat = glam::Mat3::from_cols(x_axis, y_axis, z_axis);
    let q = glam::Quat::from_mat3(&mat).normalize();
    [q.w, q.x, q.y, q.z]
}

/// Compact deterministic `SplitMix64` PRNG for procedural splat generation.
struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    #[inline]
    const fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    #[inline]
    fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    #[allow(clippy::cast_precision_loss)]
    #[inline]
    fn next_f32(&mut self) -> f32 {
        // 24-bit uniform float in [0.0, 1.0).
        ((self.next_u64() >> 40) as u32) as f32 * (1.0 / 16_777_216.0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f32::consts::FRAC_PI_3;

    #[test]
    fn gpu_instance_layout_is_64_bytes() {
        assert_eq!(size_of::<SplatGpuInstance>(), 64);
        assert_eq!(align_of::<SplatGpuInstance>(), 4);
    }

    #[test]
    fn srgb_u8_round_trip_is_bit_exact() {
        for byte in 0u8..=255 {
            let linear = srgb_u8_to_linear(byte);
            let encoded = linear_to_srgb_u8(linear);
            assert_eq!(encoded, byte, "sRGB round-trip mismatch at byte {byte}");
        }
    }

    #[test]
    fn covariance_matrix_is_symmetric_positive_definite_and_matches_rotation() {
        // 90-degree rotation around +Z: local +X maps to world +Y.
        let half_angle = std::f32::consts::FRAC_PI_4;
        let rot = [half_angle.cos(), 0.0, 0.0, half_angle.sin()];
        let scale = Vec3::new(3.0, 0.5, 0.25);
        let cov = compute_cov3d(scale, rot);

        // Expect world X variance = 0.5^2 = 0.25, world Y variance = 3^2 = 9.0, world Z variance = 0.25^2 = 0.0625.
        assert!((cov[0] - 0.25).abs() < 1e-5, "c00={}", cov[0]);
        assert!(cov[1].abs() < 1e-5, "c01={}", cov[1]);
        assert!(cov[2].abs() < 1e-5, "c02={}", cov[2]);
        assert!((cov[3] - 9.0).abs() < 1e-5, "c11={}", cov[3]);
        assert!(cov[4].abs() < 1e-5, "c12={}", cov[4]);
        assert!((cov[5] - 0.0625).abs() < 1e-5, "c22={}", cov[5]);

        // General oblique rotation: check Sylvester's criterion (all 3 leading principal minors > 0)
        // and determinant == (sx * sy * sz)^2.
        let oblique = [0.65, -0.31, 0.52, -0.46];
        let s = Vec3::new(1.7, 0.4, 2.3);
        let c = compute_cov3d(s, oblique);
        let m1 = c[0];
        let m2 = c[0] * c[3] - c[1] * c[1];
        let det = c[0] * (c[3] * c[5] - c[4] * c[4]) - c[1] * (c[1] * c[5] - c[4] * c[2])
            + c[2] * (c[1] * c[4] - c[3] * c[2]);
        let expected_det = (s.x * s.y * s.z).powi(2);

        assert!(m1 > 0.0, "leading minor 1 must be positive: {m1}");
        assert!(m2 > 0.0, "leading minor 2 must be positive: {m2}");
        assert!(det > 0.0, "determinant must be positive: {det}");
        assert!(
            (det - expected_det).abs() < 1e-3,
            "det {det} != expected {expected_det}"
        );
    }

    fn assert_arr3_near(actual: [f32; 3], expected: [f32; 3], eps: f32) {
        for axis in 0..3 {
            assert!(
                (actual[axis] - expected[axis]).abs() <= eps,
                "axis {axis} mismatch: actual={} expected={}",
                actual[axis],
                expected[axis]
            );
        }
    }

    #[test]
    fn splat_binary_round_trip_preserves_attributes() {
        let positions = [[-1.5, 0.25, 3.0], [2.0, -0.75, -1.25], [0.0, 4.5, 0.5]];
        let scales = [[0.2, 0.1, 0.05], [0.4, 0.15, 0.08], [0.12, 0.12, 0.12]];
        let rotations = [
            [1.0, 0.0, 0.0, 0.0],
            [0.5, 0.5, -0.5, 0.5],
            [0.707_106_77, 0.0, 0.707_106_77, 0.0],
        ];
        let colors = [
            [
                srgb_u8_to_linear(240),
                srgb_u8_to_linear(64),
                srgb_u8_to_linear(16),
            ],
            [
                srgb_u8_to_linear(32),
                srgb_u8_to_linear(200),
                srgb_u8_to_linear(255),
            ],
            [
                srgb_u8_to_linear(128),
                srgb_u8_to_linear(128),
                srgb_u8_to_linear(128),
            ],
        ];
        let opacities = [1.0, 128.0 / 255.0, 64.0 / 255.0];

        let original =
            SplatCloud::from_raw(&positions, &scales, &rotations, &colors, &opacities).unwrap();
        let bytes = original.to_splat_bytes();
        assert_eq!(bytes.len(), 3 * SPLAT_RECORD_BYTES);

        let decoded = SplatCloud::from_splat_bytes(&bytes).unwrap();
        assert_eq!(decoded.len(), 3);
        assert!(!decoded.is_empty());

        for i in 0..3 {
            assert_arr3_near(decoded.position(i).unwrap(), positions[i], 0.0);
            assert_arr3_near(decoded.scales[i], scales[i], 0.0);
            assert!((decoded.opacities[i] - opacities[i]).abs() < 1e-5);
            for (c, &expected_c) in colors[i].iter().enumerate() {
                assert!(
                    (decoded.base_colors[i][c] - expected_c).abs() < 1e-5,
                    "color mismatch at splat {i} chan {c}"
                );
            }
            for k in 0..6 {
                assert!(
                    (decoded.cov3d[i][k] - original.cov3d[i][k]).abs() < 2e-3,
                    "cov3d mismatch at splat {i} entry {k}: {} vs {}",
                    decoded.cov3d[i][k],
                    original.cov3d[i][k]
                );
            }
        }

        // Invalid length must return an error.
        assert!(SplatCloud::from_splat_bytes(&bytes[..31]).is_err());
    }

    fn build_shuffled_sh1_ply_fixture() -> Vec<u8> {
        let header = concat!(
            "ply\n",
            "format binary_little_endian 1.0\n",
            "comment synthetic 3DGS test cloud\n",
            "element vertex 2\n",
            "property uchar tag_byte\n",
            "property float rot_3\n",
            "property float y\n",
            "property int dummy_id\n",
            "property float f_dc_2\n",
            "property float scale_1\n",
            "property float x\n",
            "property double extra_meta\n",
            "property float opacity\n",
            "property float z\n",
            "property float f_dc_0\n",
            "property float f_dc_1\n",
            "property float scale_0\n",
            "property float scale_2\n",
            "property float rot_0\n",
            "property float rot_1\n",
            "property float rot_2\n",
            "property float f_rest_0\n",
            "property float f_rest_1\n",
            "property float f_rest_2\n",
            "property float f_rest_3\n",
            "property float f_rest_4\n",
            "property float f_rest_5\n",
            "property float f_rest_6\n",
            "property float f_rest_7\n",
            "property float f_rest_8\n",
            "end_header\n",
        );

        let mut buf = header.as_bytes().to_vec();
        #[allow(clippy::too_many_arguments)]
        let push_vertex = |dst: &mut Vec<u8>,
                           pos: [f32; 3],
                           dc: [f32; 3],
                           raw_opacity: f32,
                           raw_scale: [f32; 3],
                           rot: [f32; 4],
                           f_rest: [f32; 9]| {
            dst.push(42u8);
            dst.extend_from_slice(&rot[3].to_le_bytes());
            dst.extend_from_slice(&pos[1].to_le_bytes());
            dst.extend_from_slice(&(-99i32).to_le_bytes());
            dst.extend_from_slice(&dc[2].to_le_bytes());
            dst.extend_from_slice(&raw_scale[1].to_le_bytes());
            dst.extend_from_slice(&pos[0].to_le_bytes());
            dst.extend_from_slice(&123.456_f64.to_le_bytes());
            dst.extend_from_slice(&raw_opacity.to_le_bytes());
            dst.extend_from_slice(&pos[2].to_le_bytes());
            dst.extend_from_slice(&dc[0].to_le_bytes());
            dst.extend_from_slice(&dc[1].to_le_bytes());
            dst.extend_from_slice(&raw_scale[0].to_le_bytes());
            dst.extend_from_slice(&raw_scale[2].to_le_bytes());
            dst.extend_from_slice(&rot[0].to_le_bytes());
            dst.extend_from_slice(&rot[1].to_le_bytes());
            dst.extend_from_slice(&rot[2].to_le_bytes());
            for val in f_rest {
                dst.extend_from_slice(&val.to_le_bytes());
            }
        };

        push_vertex(
            &mut buf,
            [1.0, 2.0, -3.0],
            [1.0, 0.0, -1.0],
            0.0,
            [0.0, -1.0, -2.0],
            [2.0, 0.0, 0.0, 0.0],
            [0.2, 0.4, 0.6, -0.1, 0.3, -0.5, 0.05, -0.25, 0.45],
        );
        push_vertex(
            &mut buf,
            [-4.0, 0.5, 1.5],
            [0.0, 1.0, 0.5],
            3.0,
            [-0.5, -0.5, -0.5],
            [0.0, 0.0, 1.0, 0.0],
            [0.0; 9],
        );
        buf
    }

    #[test]
    fn ply_binary_parser_handles_arbitrary_property_order_and_unknown_props() {
        let buf = build_shuffled_sh1_ply_fixture();
        let cloud = SplatCloud::from_ply_bytes(&buf).unwrap();
        let info = cloud.info();

        assert_eq!(info.count, 2);
        assert!(info.has_sh1);
        assert_arr3_near(info.bounds_min, [-4.0, 0.5, -3.0], 1e-6);
        assert_arr3_near(info.bounds_max, [1.0, 2.0, 1.5], 1e-6);
        assert!(info.memory_bytes > 0);

        assert_arr3_near(cloud.position(0).unwrap(), [1.0, 2.0, -3.0], 1e-6);
        assert!((cloud.opacities[0] - 0.5).abs() < 1e-6);
        assert!((cloud.opacities[1] - sigmoid(3.0)).abs() < 1e-6);
        assert!((cloud.base_colors[0][0] - (0.5 + SH_C0)).abs() < 1e-6);
        assert!((cloud.base_colors[0][1] - 0.5).abs() < 1e-6);
        assert!((cloud.base_colors[0][2] - (0.5 - SH_C0)).abs() < 1e-6);
        assert!((cloud.scales[0][0] - 1.0).abs() < 1e-6);
        assert!((cloud.scales[0][1] - (-1.0_f32).exp()).abs() < 1e-6);
        assert!((cloud.scales[0][2] - (-2.0_f32).exp()).abs() < 1e-6);

        assert!((cloud.sh1[0][0][0] - 0.2).abs() < 1e-6);
        assert!((cloud.sh1[0][0][1] - (-0.1)).abs() < 1e-6);
        assert!((cloud.sh1[0][0][2] - 0.05).abs() < 1e-6);
        assert!((cloud.sh1[0][1][0] - 0.4).abs() < 1e-6);
        assert!((cloud.sh1[0][2][0] - 0.6).abs() < 1e-6);

        // Truncated payload and ASCII PLY must error cleanly.
        assert!(SplatCloud::from_ply_bytes(&buf[..buf.len() - 4]).is_err());
        assert!(SplatCloud::from_ply_bytes(b"ply\nformat ascii 1.0\nend_header\n").is_err());
    }

    #[test]
    fn ply_sh1_view_dependent_color_and_sh3_stride_layout() {
        let buf = build_shuffled_sh1_ply_fixture();
        let mut cloud = SplatCloud::from_ply_bytes(&buf).unwrap();

        let p0 = Vec3::new(1.0, 2.0, -3.0);
        let cam_a = p0 + Vec3::new(0.0, 0.0, 4.0);
        let cam_b = p0 + Vec3::new(0.0, 0.0, -4.0);
        let vp_a =
            Mat4::perspective_rh(FRAC_PI_3, 1.0, 0.1, 100.0) * Mat4::look_at_rh(cam_a, p0, Vec3::Y);
        let vp_b =
            Mat4::perspective_rh(FRAC_PI_3, 1.0, 0.1, 100.0) * Mat4::look_at_rh(cam_b, p0, Vec3::Y);

        let col_a = cloud
            .sort_for_camera(vp_a, cam_a, (p0 - cam_a).normalize())
            .iter()
            .find(|g| (g.pos_opacity[0] - p0.x).abs() < 1e-5)
            .unwrap()
            .color_pad;
        let col_b = cloud
            .sort_for_camera(vp_b, cam_b, (p0 - cam_b).normalize())
            .iter()
            .find(|g| (g.pos_opacity[0] - p0.x).abs() < 1e-5)
            .unwrap()
            .color_pad;

        let expected_delta_r = 2.0 * SH_C1 * 0.4;
        assert!(
            ((col_b[0] - col_a[0]) - expected_delta_r).abs() < 1e-5,
            "SH1 directional delta mismatch: {} vs {}",
            col_b[0] - col_a[0],
            expected_delta_r
        );

        // Full Inria degree-3 PLY (45 f_rest properties, stride = 15 per RGB channel).
        let mut sh3_header = String::from(
            "ply\r\nformat binary_little_endian 1.0\r\nelement vertex 1\r\n\
             property float x\r\nproperty float y\r\nproperty float z\r\n\
             property float f_dc_0\r\nproperty float f_dc_1\r\nproperty float f_dc_2\r\n",
        );
        for k in 0..45 {
            use std::fmt::Write as _;
            let _ = write!(sh3_header, "property float f_rest_{k}\r\n");
        }
        sh3_header.push_str(
            "property float opacity\r\nproperty float scale_0\r\nproperty float scale_1\r\n\
             property float scale_2\r\nproperty float rot_0\r\nproperty float rot_1\r\n\
             property float rot_2\r\nproperty float rot_3\r\nend_header\r\n",
        );
        let mut sh3_bytes = sh3_header.into_bytes();
        for val in [0.0_f32, 0.0, 0.0, 0.0, 0.0, 0.0] {
            sh3_bytes.extend_from_slice(&val.to_le_bytes());
        }
        for k in 0..45u16 {
            let val = f32::from(k) * 0.01;
            sh3_bytes.extend_from_slice(&val.to_le_bytes());
        }
        for val in [0.0_f32, -2.0, -2.0, -2.0, 1.0, 0.0, 0.0, 0.0] {
            sh3_bytes.extend_from_slice(&val.to_le_bytes());
        }

        let sh3_cloud = SplatCloud::from_ply_bytes(&sh3_bytes).unwrap();
        assert!(sh3_cloud.info().has_sh1);
        // Basis 0 reads indices 0 (R), 15 (G), 30 (B).
        assert!((sh3_cloud.sh1[0][0][0] - 0.00).abs() < 1e-6);
        assert!((sh3_cloud.sh1[0][0][1] - 0.15).abs() < 1e-6);
        assert!((sh3_cloud.sh1[0][0][2] - 0.30).abs() < 1e-6);
        // Basis 2 reads indices 2 (R), 17 (G), 32 (B).
        assert!((sh3_cloud.sh1[0][2][0] - 0.02).abs() < 1e-6);
        assert!((sh3_cloud.sh1[0][2][1] - 0.17).abs() < 1e-6);
        assert!((sh3_cloud.sh1[0][2][2] - 0.32).abs() < 1e-6);
    }

    #[test]
    fn empty_equal_depth_and_validation_edge_cases() {
        let mut empty = SplatCloud::default();
        assert!(empty.is_empty());
        assert_eq!(empty.len(), 0);
        assert_eq!(empty.info().memory_bytes, 0);
        assert!(empty.to_splat_bytes().is_empty());

        let vp = Mat4::perspective_rh(FRAC_PI_3, 1.0, 0.1, 100.0)
            * Mat4::look_at_rh(Vec3::new(0.0, 0.0, 5.0), Vec3::ZERO, Vec3::Y);
        assert!(
            empty
                .sort_for_camera(vp, Vec3::new(0.0, 0.0, 5.0), Vec3::NEG_Z)
                .is_empty()
        );

        // Equal-depth splats should stay stable without panicking or allocating.
        let mut equal_z = SplatCloud::from_raw(
            &[[-0.2, 0.0, 0.0], [0.2, 0.0, 0.0]],
            &[[0.1; 3]; 2],
            &[[1.0, 0.0, 0.0, 0.0]; 2],
            &[[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
            &[0.8, 0.8],
        )
        .unwrap();
        let sorted = equal_z.sort_for_camera(vp, Vec3::new(0.0, 0.0, 5.0), Vec3::NEG_Z);
        assert_eq!(sorted.len(), 2);
        assert_eq!(equal_z.last_sorted().len(), 2);

        // Input validation guards.
        assert!(SplatCloud::from_raw(&[[0.0; 3]], &[], &[], &[], &[]).is_err());
        assert!(
            SplatCloud::from_raw(
                &[[f32::NAN, 0.0, 0.0]],
                &[[0.1; 3]],
                &[[1.0, 0.0, 0.0, 0.0]],
                &[[1.0; 3]],
                &[1.0],
            )
            .is_err()
        );
        assert!(
            SplatCloud::from_raw(
                &[[0.0; 3]],
                &[[-0.1, 0.1, 0.1]],
                &[[1.0, 0.0, 0.0, 0.0]],
                &[[1.0; 3]],
                &[1.0],
            )
            .is_err()
        );
        assert!(equal_z.set_sh1(vec![[[0.0; 3]; 3]; 1]).is_err());
        assert!(equal_z.set_sh1(vec![[[0.0; 3]; 3]; 2]).is_ok());
        assert!(equal_z.info().has_sh1);
    }

    #[test]
    fn behind_camera_and_frustum_culling_and_180_degree_flip_sort_order() {
        // Place 6 splats along the Z axis inside view, plus 2 behind camera and 1 far outside X frustum.
        let positions = [
            [0.0, 0.0, -2.0],  // idx 0 (nearest from +Z camera)
            [0.0, 0.0, -4.0],  // idx 1
            [0.0, 0.0, -6.0],  // idx 2
            [0.0, 0.0, -8.0],  // idx 3
            [0.0, 0.0, -10.0], // idx 4 (farthest from +Z camera)
            [0.0, 0.0, 5.0],   // idx 5 (behind +Z camera at z=2)
            [0.0, 0.0, 1.98],  // idx 6 (within near cull <= 0.05 from z=2)
            [50.0, 0.0, -5.0], // idx 7 (far outside X frustum)
        ];
        let n = positions.len();
        let scales = vec![[0.1, 0.1, 0.1]; n];
        let rots = vec![[1.0, 0.0, 0.0, 0.0]; n];
        let colors: Vec<[f32; 3]> = (0..n).map(|i| [usize_to_f32(i) * 0.1, 0.5, 0.8]).collect();
        let opacities = vec![0.9; n];

        let mut cloud =
            SplatCloud::from_raw(&positions, &scales, &rots, &colors, &opacities).unwrap();

        // Camera 1 at z = +2 looking along -Z.
        let cam1 = Vec3::new(0.0, 0.0, 2.0);
        let fwd1 = Vec3::NEG_Z;
        let vp1 = Mat4::perspective_rh(FRAC_PI_3, 1.0, 0.1, 100.0)
            * Mat4::look_at_rh(cam1, cam1 + fwd1, Vec3::Y);

        let sorted1 = cloud.sort_for_camera(vp1, cam1, fwd1);
        assert_eq!(sorted1.len(), 5, "expected 5 visible splats from +Z camera");
        let z_order_1: Vec<f32> = sorted1.iter().map(|g| g.pos_opacity[2]).collect();
        // Back-to-front from z = +2 looking -Z: farthest (-10) first, nearest (-2) last.
        assert_eq!(z_order_1, vec![-10.0, -8.0, -6.0, -4.0, -2.0]);

        // Flip camera 180 degrees: place at z = -14 looking along +Z.
        // Now indices 0..=6 are all in front of the camera (idx 7 is still far off-frustum),
        // and the original 5 splats must appear in EXACTLY reversed order (-2 farthest -> -10 nearest)!
        let cam2 = Vec3::new(0.0, 0.0, -14.0);
        let fwd2 = Vec3::Z;
        let vp2 = Mat4::perspective_rh(FRAC_PI_3, 1.0, 0.1, 100.0)
            * Mat4::look_at_rh(cam2, cam2 + fwd2, Vec3::Y);

        let sorted2 = cloud.sort_for_camera(vp2, cam2, fwd2);
        assert_eq!(sorted2.len(), 7, "expected 7 visible splats from -Z camera");
        let z_order_2: Vec<f32> = sorted2.iter().map(|g| g.pos_opacity[2]).collect();
        // Back-to-front from z = -14 looking +Z: +5 farthest first, then +1.98, -2, -4, -6, -8, -10 nearest last.
        assert_eq!(z_order_2, vec![5.0, 1.98, -2.0, -4.0, -6.0, -8.0, -10.0]);
    }

    #[test]
    fn procedural_50k_splats_generation_sort_determinism_and_zero_realloc() {
        let mut cloud_a = SplatCloud::generate_procedural(50_000, 0xC0DE_5EED);
        let mut cloud_b = SplatCloud::generate_procedural(50_000, 0xC0DE_5EED);

        assert_eq!(cloud_a.len(), 50_000);
        assert_eq!(cloud_a.info(), cloud_b.info());
        assert_eq!(cloud_a.pos_x, cloud_b.pos_x);
        assert_eq!(cloud_a.cov3d, cloud_b.cov3d);

        // Snapshot scratch buffer capacities before any sort to prove zero per-frame reallocation.
        let cap_vis_z = cloud_a.vis_z.capacity();
        let cap_depths = cloud_a.depths.capacity();
        let cap_idx_a = cloud_a.indices_a.capacity();
        let cap_idx_b = cloud_a.indices_b.capacity();
        let cap_gpu = cloud_a.sorted_gpu.capacity();

        let cam = Vec3::new(0.0, 2.2, 7.5);
        let target = Vec3::ZERO;
        let fwd = (target - cam).normalize();
        let vp = Mat4::perspective_rh(FRAC_PI_3, 16.0 / 9.0, 0.1, 100.0)
            * Mat4::look_at_rh(cam, target, Vec3::Y);

        let sorted_a = cloud_a.sort_for_camera(vp, cam, fwd).to_vec();
        let sorted_b = cloud_b.sort_for_camera(vp, cam, fwd);

        assert!(!sorted_a.is_empty());
        assert_eq!(sorted_a.len(), sorted_b.len());
        assert_eq!(sorted_a.as_slice(), sorted_b);

        // Verify monotonic back-to-front depth ordering within 16-bit quantization epsilon.
        let mut prev_depth = f32::INFINITY;
        let mut max_inversion = 0.0_f32;
        for inst in &sorted_a {
            let p = Vec3::new(
                inst.pos_opacity[0],
                inst.pos_opacity[1],
                inst.pos_opacity[2],
            );
            let depth = (p - cam).dot(fwd);
            assert!(depth > NEAR_CULL_Z);
            if depth > prev_depth {
                max_inversion = max_inversion.max(depth - prev_depth);
            }
            prev_depth = depth;
        }
        // Range is ~8 units across 65,535 buckets -> max bucket width ~0.00015.
        assert!(
            max_inversion < 5e-4,
            "depth sort inversion too large: {max_inversion}"
        );

        // Run a second frame from a rotated orbit angle and verify zero buffer reallocations.
        let cam2 = Vec3::new(-6.0, -1.5, -5.0);
        let fwd2 = (target - cam2).normalize();
        let vp2 = Mat4::perspective_rh(FRAC_PI_3, 16.0 / 9.0, 0.1, 100.0)
            * Mat4::look_at_rh(cam2, target, Vec3::Y);
        let sorted_2 = cloud_a.sort_for_camera(vp2, cam2, fwd2);
        assert!(!sorted_2.is_empty());

        assert_eq!(cloud_a.vis_z.capacity(), cap_vis_z);
        assert_eq!(cloud_a.depths.capacity(), cap_depths);
        assert_eq!(cloud_a.indices_a.capacity(), cap_idx_a);
        assert_eq!(cloud_a.indices_b.capacity(), cap_idx_b);
        assert_eq!(cloud_a.sorted_gpu.capacity(), cap_gpu);
    }
}
