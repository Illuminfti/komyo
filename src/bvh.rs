//! Pure-Rust Surface-Area-Heuristic (SAH) flat BVH, instance TLAS raycaster,
//! and spatial query engine.
//!
//! Operates directly on [`crate::Geometry`] and [`crate::Scene`] with zero
//! external dependencies, zero GPU/browser coupling, and zero per-ray heap
//! allocations during traversal.

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
use std::arch::wasm32::{
    f32x4, f32x4_extract_lane, f32x4_mul, f32x4_pmax, f32x4_pmin, f32x4_splat, f32x4_sub, u32x4,
    v128, v128_bitselect,
};
use std::cmp::Ordering;

use glam::{Mat3, Mat4, Vec3, Vec3A, Vec4};
use serde::{Deserialize, Serialize};

use crate::{Geometry, Scene, affine};

/// Number of histogram bins used per axis during SAH sweep partitioning.
const SAH_BINS: usize = 8;
const SAH_BINS_F32: f32 = 8.0;
const SAH_LAST_BIN_F32: f32 = 7.0;

/// Maximum triangles stored in a BLAS leaf node before splitting.
const BLAS_LEAF_SIZE: usize = 4;

/// Maximum instances stored in a TLAS leaf node before splitting.
const TLAS_LEAF_SIZE: usize = 2;

/// Maximum BVH tree depth. Strictly below [`TRAVERSAL_STACK_SIZE`] so fixed
/// stack traversal can never overflow on degenerate geometry.
const MAX_BVH_DEPTH: usize = 60;

/// Fixed stack capacity used for zero-allocation iterative traversal.
const TRAVERSAL_STACK_SIZE: usize = 64;

/// Minimum centroid-extent threshold below which primitives are treated as
/// coincident along an axis.
const CENTROID_EPS: f32 = 1e-7;

/// Conservative slab padding factor (Ize 2013) preventing false AABB misses
/// caused by floating-point rounding on ray-box corner grazes.
const AABB_ROBUST_FACTOR: f32 = 1.0 + 4.0 * f32::EPSILON;

/// World-space ray hit against an instance in a [`Scene`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct RayHit {
    pub instance: usize,
    pub geometry: usize,
    pub triangle: usize,
    pub distance: f32,
    pub point: [f32; 3],
    pub normal: [f32; 3],
    pub barycentric: [f32; 2],
    pub front_face: bool,
}

/// Local-space ray hit against a single [`Geometry`] mesh.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct MeshRayHit {
    pub triangle: usize,
    pub distance: f32,
    pub point: [f32; 3],
    pub normal: [f32; 3],
    pub barycentric: [f32; 2],
    pub front_face: bool,
}

/// Flat cache-aligned 32-byte BVH node.
///
/// When `count == 0`, this is an interior node whose two children reside at
/// `left_or_first` and `left_or_first + 1`. When `count > 0`, this is a leaf
/// covering `indices[left_or_first .. left_or_first + count]`.
#[repr(C, align(32))]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BvhNode {
    pub min: [f32; 3],
    pub left_or_first: u32,
    pub max: [f32; 3],
    pub count: u32,
}

/// Contiguous leaf-ordered triangle vertices stored inside [`MeshBvh`] so
/// traversal reads sequential L1-hot data with zero `Geometry::indices` /
/// `Geometry::vertices` indirection.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
struct PackedTri {
    v0: [f32; 3],
    v1: [f32; 3],
    v2: [f32; 3],
    tri_idx: u32,
}

/// Bottom-level acceleration structure (BLAS) built over a [`Geometry`] mesh.
#[derive(Debug, Clone, Default)]
pub struct MeshBvh {
    nodes: Vec<BvhNode>,
    tri_indices: Vec<u32>,
    packed_tris: Vec<PackedTri>,
}

/// Cached per-instance data stored inside a [`SceneBvh`] top-level structure.
#[derive(Debug, Clone)]
struct InstanceEntry {
    instance_index: usize,
    geometry_index: usize,
    inv_transform: Mat4,
    world_min: [f32; 3],
    world_max: [f32; 3],
}

/// Two-level acceleration structure (mesh BLASes + instance TLAS) for fast
/// raycasting, screen picking, and spatial overlap queries on a [`Scene`].
#[derive(Debug, Clone, Default)]
pub struct SceneBvh {
    meshes: Vec<MeshBvh>,
    tlas_nodes: Vec<BvhNode>,
    tlas_indices: Vec<u32>,
    entries: Vec<InstanceEntry>,
}

/// Read-only SIMD-aligned primitive AABB stored during flat SAH BVH construction.
#[repr(C, align(32))]
#[derive(Clone, Copy)]
struct PrimBox {
    min: Vec3A,
    max: Vec3A,
}

/// Immutable per-primitive build arrays: 32-byte SIMD AABBs plus `SoA` doubled
/// centroid coordinates (`min + max`).
struct BuildData {
    boxes: Vec<PrimBox>,
    cx: Vec<f32>,
    cy: Vec<f32>,
    cz: Vec<f32>,
}

/// Single histogram bin accumulated during 8-bin SAH evaluation.
#[derive(Clone, Copy)]
struct SahBin {
    min: Vec3A,
    max: Vec3A,
    count: u32,
}

impl SahBin {
    const EMPTY: Self = Self {
        min: Vec3A::splat(f32::INFINITY),
        max: Vec3A::splat(f32::NEG_INFINITY),
        count: 0,
    };

    #[inline]
    fn grow(&mut self, pbox: PrimBox) {
        self.min = self.min.min(pbox.min);
        self.max = self.max.max(pbox.max);
        self.count += 1;
    }

    #[inline]
    fn merge(&mut self, other: Self) {
        if other.count > 0 {
            self.min = self.min.min(other.min);
            self.max = self.max.max(other.max);
            self.count += other.count;
        }
    }
}

/// Work item on the iterative SAH builder stack.
struct BuildTask {
    node_idx: usize,
    start: usize,
    end: usize,
    centroid_min: Vec3A,
    centroid_max: Vec3A,
    depth: u8,
}

/// Fixed-capacity stack buffer for zero-allocation iterative BVH traversal.
struct TraversalStack {
    nodes: [u32; TRAVERSAL_STACK_SIZE],
    t: [f32; TRAVERSAL_STACK_SIZE],
}

impl TraversalStack {
    #[inline]
    fn new() -> Self {
        Self {
            nodes: [0; TRAVERSAL_STACK_SIZE],
            t: [0.0; TRAVERSAL_STACK_SIZE],
        }
    }

    #[inline]
    fn pop_closer(&self, sp: &mut usize, best_t: f32) -> Option<usize> {
        while *sp > 0 {
            *sp -= 1;
            if self.t[*sp] <= best_t {
                return Some(self.nodes[*sp] as usize);
            }
        }
        None
    }
}

/// Reusable fixed-capacity TLAS + BLAS traversal stacks shared across a ray
/// batch or path-tracing loop with zero per-ray heap allocations.
pub(crate) struct TraversalScratch {
    tlas: TraversalStack,
    blas: TraversalStack,
}

impl TraversalScratch {
    #[inline]
    pub(crate) fn new() -> Self {
        Self {
            tlas: TraversalStack::new(),
            blas: TraversalStack::new(),
        }
    }
}

/// Precomputed per-ray slab and watertight triangle projection parameters.
#[derive(Clone, Copy)]
struct RayQuery {
    origin: Vec3,
    dir: Vec3,
    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
    inv_dir: Vec3,
    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
    neg_x: bool,
    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
    neg_y: bool,
    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
    neg_z: bool,
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    origin_v: v128,
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    inv_dir_v: v128,
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    neg_mask: v128,
    kx: usize,
    ky: usize,
    kz: usize,
    sx: f32,
    sy: f32,
    sz: f32,
}

/// Raw closest hit recorded during BLAS leaf testing before computing normal.
#[derive(Clone, Copy)]
struct RawTriHit {
    triangle: usize,
    distance: f32,
    bary_u: f32,
    bary_v: f32,
    front_face: bool,
}

#[inline]
#[allow(clippy::cast_possible_truncation)]
fn f64_to_f32(value: f64) -> f32 {
    value as f32
}

#[inline]
#[allow(clippy::cast_precision_loss)]
fn u32_to_f32(value: u32) -> f32 {
    value as f32
}

#[inline]
fn cross2_f64(lhs_x: f32, lhs_y: f32, rhs_x: f32, rhs_y: f32) -> f32 {
    f64_to_f32(f64::from(lhs_x) * f64::from(rhs_y) - f64::from(lhs_y) * f64::from(rhs_x))
}

#[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
#[inline]
fn slab_axis(origin: f32, inv_dir: f32, lo: f32, hi: f32, neg: bool) -> (f32, f32) {
    let (near, far) = if neg { (hi, lo) } else { (lo, hi) };
    ((near - origin) * inv_dir, (far - origin) * inv_dir)
}

/// Safe WASM SIMD128 3-axis watertight slab AABB test.
///
/// Mirrors the scalar `slab_axis` `NaN` handling bit-for-bit using `f32x4_pmax`
/// (`a < b ? b : a`) and `f32x4_pmin` (`b < a ? b : a`) with non-`NaN` first
/// operands (`0.0` and `max_t`), so `0.0 * inf` `NaN` values on boundary-aligned
/// rays never cause false misses.
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[inline]
fn intersect_aabb_simd(
    origin_v: v128,
    inv_dir_v: v128,
    neg_mask: v128,
    bmin: [f32; 3],
    bmax: [f32; 3],
    max_t: f32,
) -> Option<f32> {
    let min_v = f32x4(bmin[0], bmin[1], bmin[2], 0.0);
    let max_v = f32x4(bmax[0], bmax[1], bmax[2], 0.0);
    let near_v = v128_bitselect(max_v, min_v, neg_mask);
    let far_v = v128_bitselect(min_v, max_v, neg_mask);
    let t0 = f32x4_mul(f32x4_sub(near_v, origin_v), inv_dir_v);
    let t1 = f32x4_mul(f32x4_sub(far_v, origin_v), inv_dir_v);
    let near_clamped = f32x4_pmax(f32x4_splat(0.0), t0);
    let far_clamped = f32x4_pmin(f32x4_splat(max_t), t1);
    let t_near = f32x4_extract_lane::<0>(near_clamped)
        .max(f32x4_extract_lane::<1>(near_clamped))
        .max(f32x4_extract_lane::<2>(near_clamped));
    let t_far = f32x4_extract_lane::<0>(far_clamped)
        .min(f32x4_extract_lane::<1>(far_clamped))
        .min(f32x4_extract_lane::<2>(far_clamped));
    if t_near.is_finite() && t_near <= max_t && t_near <= t_far * AABB_ROBUST_FACTOR {
        Some(t_near)
    } else {
        None
    }
}

impl RayQuery {
    /// Build precomputed traversal and Woop-Benthin-Wald watertight triangle
    /// projection constants for an arbitrary non-zero finite ray `(origin, dir)`.
    #[inline]
    fn new(origin: Vec3, dir: Vec3) -> Option<Self> {
        if !origin.is_finite() || !dir.is_finite() {
            return None;
        }
        let abs_x = dir.x.abs();
        let abs_y = dir.y.abs();
        let abs_z = dir.z.abs();
        let max_comp = abs_x.max(abs_y).max(abs_z);
        if max_comp <= 1e-30 || !max_comp.is_finite() {
            return None;
        }

        let kz = if abs_x >= abs_y && abs_x >= abs_z {
            0
        } else if abs_y >= abs_z {
            1
        } else {
            2
        };
        let mut kx = (kz + 1) % 3;
        let mut ky = (kz + 2) % 3;
        let dir_arr = dir.to_array();
        if dir_arr[kz] < 0.0 {
            std::mem::swap(&mut kx, &mut ky);
        }
        let sz = 1.0 / dir_arr[kz];
        let sx = dir_arr[kx] * sz;
        let sy = dir_arr[ky] * sz;

        let inv_dir = Vec3::new(1.0 / dir.x, 1.0 / dir.y, 1.0 / dir.z);
        let neg_x = inv_dir.x.is_sign_negative();
        let neg_y = inv_dir.y.is_sign_negative();
        let neg_z = inv_dir.z.is_sign_negative();
        Some(Self {
            origin,
            dir,
            #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
            inv_dir,
            #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
            neg_x,
            #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
            neg_y,
            #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
            neg_z,
            #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
            origin_v: f32x4(origin.x, origin.y, origin.z, 0.0),
            #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
            inv_dir_v: f32x4(inv_dir.x, inv_dir.y, inv_dir.z, 0.0),
            #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
            neg_mask: u32x4(
                if neg_x { u32::MAX } else { 0 },
                if neg_y { u32::MAX } else { 0 },
                if neg_z { u32::MAX } else { 0 },
                0,
            ),
            kx,
            ky,
            kz,
            sx,
            sy,
            sz,
        })
    }

    /// Watertight IEEE slab test returning the ray entry parameter `t_near`
    /// when the ray intersects `[bmin, bmax]` within `[0, max_t]`.
    #[inline]
    fn intersect_aabb(&self, bmin: [f32; 3], bmax: [f32; 3], max_t: f32) -> Option<f32> {
        #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
        {
            intersect_aabb_simd(
                self.origin_v,
                self.inv_dir_v,
                self.neg_mask,
                bmin,
                bmax,
                max_t,
            )
        }
        #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
        {
            let (x0, x1) = slab_axis(self.origin.x, self.inv_dir.x, bmin[0], bmax[0], self.neg_x);
            let (y0, y1) = slab_axis(self.origin.y, self.inv_dir.y, bmin[1], bmax[1], self.neg_y);
            let (z0, z1) = slab_axis(self.origin.z, self.inv_dir.z, bmin[2], bmax[2], self.neg_z);

            // `f32::max` and `f32::min` ignore NaN (0.0 * inf on boundary-aligned
            // axis rays), preserving full-interval containment on AABB boundaries.
            let t_near = 0.0_f32.max(x0).max(y0).max(z0);
            let t_far = max_t.min(x1).min(y1).min(z1);

            if t_near.is_finite() && t_near <= max_t && t_near <= t_far * AABB_ROBUST_FACTOR {
                Some(t_near)
            } else {
                None
            }
        }
    }

    /// Watertight Woop-Benthin-Wald (2013) triangle intersection with exact
    /// `f64` tie-breaking on shared edges.
    ///
    /// Returns `(t, bary_u, bary_v, front_face)` where
    /// `point = (1 - bary_u - bary_v) * v0 + bary_u * v1 + bary_v * v2`.
    #[inline]
    fn intersect_triangle(
        &self,
        v0: Vec3,
        v1: Vec3,
        v2: Vec3,
        max_t: f32,
        double_sided: bool,
    ) -> Option<(f32, f32, f32, bool)> {
        let rel_a = (v0 - self.origin).to_array();
        let rel_b = (v1 - self.origin).to_array();
        let rel_c = (v2 - self.origin).to_array();

        let ax = rel_a[self.kx] - self.sx * rel_a[self.kz];
        let ay = rel_a[self.ky] - self.sy * rel_a[self.kz];
        let bx = rel_b[self.kx] - self.sx * rel_b[self.kz];
        let by = rel_b[self.ky] - self.sy * rel_b[self.kz];
        let cx = rel_c[self.kx] - self.sx * rel_c[self.kz];
        let cy = rel_c[self.ky] - self.sy * rel_c[self.kz];

        let mut edge_u = cx * by - cy * bx;
        let mut edge_v = ax * cy - ay * cx;
        let mut edge_w = bx * ay - by * ax;

        if edge_u == 0.0 || edge_v == 0.0 || edge_w == 0.0 {
            edge_u = cross2_f64(cx, cy, bx, by);
            edge_v = cross2_f64(ax, ay, cx, cy);
            edge_w = cross2_f64(bx, by, ax, ay);
        }

        let front_face = if edge_u >= 0.0 && edge_v >= 0.0 && edge_w >= 0.0 {
            true
        } else if double_sided && edge_u <= 0.0 && edge_v <= 0.0 && edge_w <= 0.0 {
            false
        } else {
            return None;
        };

        let det = edge_u + edge_v + edge_w;
        if det == 0.0 || !det.is_finite() {
            return None;
        }

        let az = self.sz * rel_a[self.kz];
        let bz = self.sz * rel_b[self.kz];
        let cz = self.sz * rel_c[self.kz];
        let t_scaled = edge_u * az + edge_v * bz + edge_w * cz;

        if front_face {
            if t_scaled < 0.0 || t_scaled > max_t * det {
                return None;
            }
        } else if t_scaled > 0.0 || t_scaled < max_t * det {
            return None;
        }

        let inv_det = 1.0 / det;
        let hit_t = t_scaled * inv_det;
        if !hit_t.is_finite() || hit_t < 0.0 || hit_t > max_t {
            return None;
        }

        let bary_u = (edge_v * inv_det).clamp(0.0, 1.0);
        let bary_v = (edge_w * inv_det).clamp(0.0, 1.0);
        Some((hit_t, bary_u, bary_v, front_face))
    }
}

#[inline]
#[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
fn bin_index(coord: f32, origin: f32, scale: f32) -> usize {
    let scaled = ((coord - origin) * scale).clamp(0.0, SAH_LAST_BIN_F32);
    scaled as usize
}

#[inline]
fn half_surface_area(bmin: Vec3A, bmax: Vec3A) -> f32 {
    let extent = (bmax - bmin).max(Vec3A::ZERO);
    extent.x * extent.y + extent.y * extent.z + extent.z * extent.x
}

/// Combined spatial and centroid bounds over a primitive range.
#[derive(Clone, Copy)]
struct PrimBounds {
    aabb_min: Vec3A,
    aabb_max: Vec3A,
    centroid_min: Vec3A,
    centroid_max: Vec3A,
}

impl PrimBounds {
    const EMPTY: Self = Self {
        aabb_min: Vec3A::splat(f32::INFINITY),
        aabb_max: Vec3A::splat(f32::NEG_INFINITY),
        centroid_min: Vec3A::splat(f32::INFINITY),
        centroid_max: Vec3A::splat(f32::NEG_INFINITY),
    };

    #[inline]
    fn grow_box(&mut self, pbox: PrimBox) {
        let c2 = pbox.min + pbox.max;
        self.aabb_min = self.aabb_min.min(pbox.min);
        self.aabb_max = self.aabb_max.max(pbox.max);
        self.centroid_min = self.centroid_min.min(c2);
        self.centroid_max = self.centroid_max.max(c2);
    }
}

fn compute_prim_bounds(indices: &[u32], boxes: &[PrimBox]) -> PrimBounds {
    let mut bounds = PrimBounds::EMPTY;
    for &id in indices {
        bounds.grow_box(boxes[id as usize]);
    }
    bounds
}

/// Evaluate 8-bin SAH along a single `axis` (in doubled-centroid space
/// `min + max`) and return the winning split bin in `1..SAH_BINS`, or `0`.
///
/// For very large upper nodes (`> 1024` primitives), uses deterministic
/// strided sampling (`~1024` samples) so SAH plane selection stays O(1) while
/// partitioning and child AABB computation remain 100% exact over all primitives.
#[inline]
fn evaluate_sah_axis(
    indices: &[u32],
    boxes: &[PrimBox],
    c_axis: &[f32],
    axis_origin: f32,
    axis_scale: f32,
) -> usize {
    let mut bins = [SahBin::EMPTY; SAH_BINS];
    let step = (indices.len() >> 10).max(1);
    let mut pos = 0usize;
    while pos < indices.len() {
        let idx = indices[pos] as usize;
        let b = bin_index(c_axis[idx], axis_origin, axis_scale);
        bins[b].grow(boxes[idx]);
        pos += step;
    }

    let mut left_area = [0.0_f32; SAH_BINS - 1];
    let mut left_count = [0_u32; SAH_BINS - 1];
    let mut left_acc = SahBin::EMPTY;
    for slot in 0..(SAH_BINS - 1) {
        left_acc.merge(bins[slot]);
        left_count[slot] = left_acc.count;
        left_area[slot] = if left_acc.count > 0 {
            half_surface_area(left_acc.min, left_acc.max)
        } else {
            0.0
        };
    }

    let mut best_split = 0usize;
    let mut best_cost = f32::INFINITY;
    let mut right_acc = SahBin::EMPTY;
    for slot in (0..(SAH_BINS - 1)).rev() {
        right_acc.merge(bins[slot + 1]);
        let lc = left_count[slot];
        let rc = right_acc.count;
        if lc == 0 || rc == 0 {
            continue;
        }
        let ra = half_surface_area(right_acc.min, right_acc.max);
        let cost = left_area[slot] * u32_to_f32(lc) + ra * u32_to_f32(rc);
        if cost < best_cost {
            best_cost = cost;
            best_split = slot + 1;
        }
    }

    best_split
}

/// Single-pass two-pointer Hoare partition of `indices` around `split_pos`
/// while accumulating 100% exact left and right spatial + centroid bounds.
#[inline]
fn partition_by_pos(
    indices: &mut [u32],
    boxes: &[PrimBox],
    c_axis: &[f32],
    split_pos: f32,
) -> (usize, PrimBounds, PrimBounds) {
    let mut left = 0usize;
    let mut right = indices.len();
    let mut left_bounds = PrimBounds::EMPTY;
    let mut right_bounds = PrimBounds::EMPTY;

    loop {
        while left < right && c_axis[indices[left] as usize] < split_pos {
            left_bounds.grow_box(boxes[indices[left] as usize]);
            left += 1;
        }
        while left < right && c_axis[indices[right - 1] as usize] >= split_pos {
            right -= 1;
            right_bounds.grow_box(boxes[indices[right] as usize]);
        }
        if left >= right {
            break;
        }
        right -= 1;
        indices.swap(left, right);
        left_bounds.grow_box(boxes[indices[left] as usize]);
        right_bounds.grow_box(boxes[indices[right] as usize]);
        left += 1;
    }

    if left == 0 || left == indices.len() {
        let mid = indices.len() / 2;
        (
            mid,
            compute_prim_bounds(&indices[..mid], boxes),
            compute_prim_bounds(&indices[mid..], boxes),
        )
    } else {
        (left, left_bounds, right_bounds)
    }
}

/// Split `indices` for `task` via 8-bin SAH (or centroid midpoint for tiny
/// sub-nodes), returning `(relative_mid, left_bounds, right_bounds)` or `None`
/// if the task should become a leaf.
#[inline]
fn split_task(
    indices: &mut [u32],
    data: &BuildData,
    task: &BuildTask,
    leaf_size: usize,
) -> Option<(usize, PrimBounds, PrimBounds)> {
    let count = indices.len();
    if count <= leaf_size || usize::from(task.depth) >= MAX_BVH_DEPTH {
        return None;
    }

    let extent = task.centroid_max - task.centroid_min;
    let (span, axis_origin, c_axis) = if extent.x >= extent.y && extent.x >= extent.z {
        (extent.x, task.centroid_min.x, data.cx.as_slice())
    } else if extent.y >= extent.z {
        (extent.y, task.centroid_min.y, data.cy.as_slice())
    } else {
        (extent.z, task.centroid_min.z, data.cz.as_slice())
    };
    if span <= CENTROID_EPS || !span.is_finite() {
        return None;
    }

    let split_pos = if count <= leaf_size * 4 {
        axis_origin + span * 0.5
    } else {
        let scale = SAH_BINS_F32 / span;
        let best_split = if scale > 0.0 && scale.is_finite() {
            evaluate_sah_axis(indices, &data.boxes, c_axis, axis_origin, scale)
        } else {
            0
        };
        if best_split == 0 {
            axis_origin + span * 0.5
        } else {
            axis_origin + span * (u32_to_f32(u32::try_from(best_split).unwrap_or(4)) / SAH_BINS_F32)
        }
    };

    Some(partition_by_pos(indices, &data.boxes, c_axis, split_pos))
}

/// Shared iterative 8-bin SAH flat BVH builder used for both mesh BLASes and
/// scene TLASes. Partitions `indices` in-place so zero final copy is required.
fn build_flat_sah(
    data: &BuildData,
    root: PrimBounds,
    leaf_size: usize,
    nodes: &mut Vec<BvhNode>,
    indices: &mut [u32],
) {
    nodes.clear();
    if indices.is_empty() {
        return;
    }

    let total = indices.len();
    let target_cap = (total.saturating_mul(3) / leaf_size.max(1)).saturating_add(16);
    if nodes.capacity() < target_cap {
        nodes.reserve(target_cap - nodes.len());
    }
    nodes.push(BvhNode {
        min: root.aabb_min.to_array(),
        left_or_first: 0,
        max: root.aabb_max.to_array(),
        count: u32::try_from(total).unwrap_or(u32::MAX),
    });

    let mut work = Vec::with_capacity(MAX_BVH_DEPTH + 4);
    work.push(BuildTask {
        node_idx: 0,
        start: 0,
        end: total,
        centroid_min: root.centroid_min,
        centroid_max: root.centroid_max,
        depth: 0,
    });

    while let Some(task) = work.pop() {
        let Some((rel_mid, left_bounds, right_bounds)) =
            split_task(&mut indices[task.start..task.end], data, &task, leaf_size)
        else {
            nodes[task.node_idx].left_or_first = u32::try_from(task.start).unwrap_or(u32::MAX);
            nodes[task.node_idx].count = u32::try_from(task.end - task.start).unwrap_or(u32::MAX);
            continue;
        };

        let mid = task.start + rel_mid;
        let left_idx = nodes.len();
        let left_u32 = u32::try_from(left_idx).unwrap_or(u32::MAX);
        nodes.push(BvhNode {
            min: left_bounds.aabb_min.to_array(),
            left_or_first: u32::try_from(task.start).unwrap_or(u32::MAX),
            max: left_bounds.aabb_max.to_array(),
            count: u32::try_from(mid - task.start).unwrap_or(u32::MAX),
        });
        nodes.push(BvhNode {
            min: right_bounds.aabb_min.to_array(),
            left_or_first: u32::try_from(mid).unwrap_or(u32::MAX),
            max: right_bounds.aabb_max.to_array(),
            count: u32::try_from(task.end - mid).unwrap_or(u32::MAX),
        });
        nodes[task.node_idx].left_or_first = left_u32;
        nodes[task.node_idx].count = 0;

        let next_depth = task.depth + 1;
        work.push(BuildTask {
            node_idx: left_idx + 1,
            start: mid,
            end: task.end,
            centroid_min: right_bounds.centroid_min,
            centroid_max: right_bounds.centroid_max,
            depth: next_depth,
        });
        work.push(BuildTask {
            node_idx: left_idx,
            start: task.start,
            end: mid,
            centroid_min: left_bounds.centroid_min,
            centroid_max: left_bounds.centroid_max,
            depth: next_depth,
        });
    }
}

#[inline]
fn build_mesh_hit(mesh: &Geometry, raw: RawTriHit) -> Option<MeshRayHit> {
    let base = raw.triangle * 3;
    let i0 = *mesh.indices.get(base)? as usize;
    let i1 = *mesh.indices.get(base + 1)? as usize;
    let i2 = *mesh.indices.get(base + 2)? as usize;
    let vert0 = mesh.vertices.get(i0)?;
    let vert1 = mesh.vertices.get(i1)?;
    let vert2 = mesh.vertices.get(i2)?;

    let v0 = Vec3::from(vert0.position);
    let v1 = Vec3::from(vert1.position);
    let v2 = Vec3::from(vert2.position);
    let bary_w = (1.0 - raw.bary_u - raw.bary_v).max(0.0);
    let point = v0 * bary_w + v1 * raw.bary_u + v2 * raw.bary_v;

    let interp_n = Vec3::from(vert0.normal) * bary_w
        + Vec3::from(vert1.normal) * raw.bary_u
        + Vec3::from(vert2.normal) * raw.bary_v;
    let mut normal = if interp_n.is_finite() && interp_n.length_squared() > 1e-12 {
        interp_n.normalize()
    } else {
        (v1 - v0).cross(v2 - v0).normalize_or_zero()
    };
    if !raw.front_face {
        normal = -normal;
    }

    Some(MeshRayHit {
        triangle: raw.triangle,
        distance: raw.distance,
        point: point.to_array(),
        normal: normal.to_array(),
        barycentric: [raw.bary_u, raw.bary_v],
        front_face: raw.front_face,
    })
}

#[inline]
fn test_mesh_leaf_closest(
    tris: &[PackedTri],
    ray: &RayQuery,
    double_sided: bool,
    best_t: &mut f32,
    best_raw: &mut Option<RawTriHit>,
) {
    for tri in tris {
        if let Some((hit_t, bary_u, bary_v, front_face)) = ray.intersect_triangle(
            Vec3::from(tri.v0),
            Vec3::from(tri.v1),
            Vec3::from(tri.v2),
            *best_t,
            double_sided,
        ) {
            let tri_idx = tri.tri_idx as usize;
            let is_better = match *best_raw {
                None => hit_t <= *best_t,
                Some(prev) => match hit_t.total_cmp(best_t) {
                    Ordering::Less => true,
                    Ordering::Equal => tri_idx < prev.triangle,
                    Ordering::Greater => false,
                },
            };
            if is_better {
                *best_t = hit_t;
                *best_raw = Some(RawTriHit {
                    triangle: tri_idx,
                    distance: hit_t,
                    bary_u,
                    bary_v,
                    front_face,
                });
            }
        }
    }
}

#[inline]
fn test_mesh_leaf_any(tris: &[PackedTri], ray: &RayQuery, max_t: f32, double_sided: bool) -> bool {
    for tri in tris {
        if ray
            .intersect_triangle(
                Vec3::from(tri.v0),
                Vec3::from(tri.v1),
                Vec3::from(tri.v2),
                max_t,
                double_sided,
            )
            .is_some()
        {
            return true;
        }
    }
    false
}

#[inline]
fn test_mesh_leaf_all(
    mesh: &Geometry,
    tris: &[PackedTri],
    ray: &RayQuery,
    max_t: f32,
    double_sided: bool,
    out: &mut Vec<MeshRayHit>,
) {
    for tri in tris {
        if let Some((hit_t, bary_u, bary_v, front_face)) = ray.intersect_triangle(
            Vec3::from(tri.v0),
            Vec3::from(tri.v1),
            Vec3::from(tri.v2),
            max_t,
            double_sided,
        ) {
            let raw = RawTriHit {
                triangle: tri.tri_idx as usize,
                distance: hit_t,
                bary_u,
                bary_v,
                front_face,
            };
            if let Some(hit) = build_mesh_hit(mesh, raw) {
                out.push(hit);
            }
        }
    }
}

#[inline]
fn aabb_intersects_aabb(a_min: [f32; 3], a_max: [f32; 3], b_min: Vec3, b_max: Vec3) -> bool {
    a_min[0] <= b_max.x
        && a_max[0] >= b_min.x
        && a_min[1] <= b_max.y
        && a_max[1] >= b_min.y
        && a_min[2] <= b_max.z
        && a_max[2] >= b_min.z
}

#[inline]
fn aabb_intersects_sphere(bmin: [f32; 3], bmax: [f32; 3], center: Vec3, radius_sq: f32) -> bool {
    let dx = center.x.clamp(bmin[0], bmax[0]) - center.x;
    let dy = center.y.clamp(bmin[1], bmax[1]) - center.y;
    let dz = center.z.clamp(bmin[2], bmax[2]) - center.z;
    dx * dx + dy * dy + dz * dz <= radius_sq
}

impl MeshBvh {
    /// Build a flat 8-bin SAH BVH (`leaf_size = 4`) over all valid finite
    /// triangles in `mesh`.
    #[must_use]
    pub fn build(mesh: &Geometry) -> Self {
        let raw_tris = mesh.indices.len() / 3;
        if raw_tris == 0 || mesh.vertices.is_empty() {
            return Self::default();
        }

        let mut boxes = Vec::with_capacity(raw_tris);
        let mut cx = Vec::with_capacity(raw_tris);
        let mut cy = Vec::with_capacity(raw_tris);
        let mut cz = Vec::with_capacity(raw_tris);
        let mut tri_indices = Vec::with_capacity(raw_tris);
        let mut remap: Option<Vec<u32>> = None;
        let mut root_bounds = PrimBounds::EMPTY;
        for (tri, idx_chunk) in mesh.indices.chunks_exact(3).enumerate() {
            let (Some(v0), Some(v1), Some(v2)) = (
                mesh.vertices.get(idx_chunk[0] as usize),
                mesh.vertices.get(idx_chunk[1] as usize),
                mesh.vertices.get(idx_chunk[2] as usize),
            ) else {
                if remap.is_none() {
                    remap = Some((0..u32::try_from(boxes.len()).unwrap_or(u32::MAX)).collect());
                }
                continue;
            };
            let p0 = Vec3A::from(v0.position);
            let p1 = Vec3A::from(v1.position);
            let p2 = Vec3A::from(v2.position);
            if !(p0.is_finite() && p1.is_finite() && p2.is_finite()) {
                if remap.is_none() {
                    remap = Some((0..u32::try_from(boxes.len()).unwrap_or(u32::MAX)).collect());
                }
                continue;
            }
            let pbox = PrimBox {
                min: p0.min(p1).min(p2),
                max: p0.max(p1).max(p2),
            };
            let c2 = pbox.min + pbox.max;
            root_bounds.grow_box(pbox);
            let slot = u32::try_from(boxes.len()).unwrap_or(u32::MAX);
            boxes.push(pbox);
            cx.push(c2.x);
            cy.push(c2.y);
            cz.push(c2.z);
            tri_indices.push(slot);
            if let Some(map) = &mut remap {
                map.push(u32::try_from(tri).unwrap_or(u32::MAX));
            }
        }

        let data = BuildData { boxes, cx, cy, cz };
        let mut nodes = Vec::new();
        build_flat_sah(
            &data,
            root_bounds,
            BLAS_LEAF_SIZE,
            &mut nodes,
            &mut tri_indices,
        );
        if let Some(map) = remap {
            for id in &mut tri_indices {
                *id = map[*id as usize];
            }
        }
        let mut packed_tris = Vec::with_capacity(tri_indices.len());
        for &tri_u32 in &tri_indices {
            let base = (tri_u32 as usize) * 3;
            let i0 = mesh.indices[base] as usize;
            let i1 = mesh.indices[base + 1] as usize;
            let i2 = mesh.indices[base + 2] as usize;
            packed_tris.push(PackedTri {
                v0: mesh.vertices[i0].position,
                v1: mesh.vertices[i1].position,
                v2: mesh.vertices[i2].position,
                tri_idx: tri_u32,
            });
        }
        Self {
            nodes,
            tri_indices,
            packed_tris,
        }
    }

    /// Number of flat 32-byte BVH nodes in this mesh acceleration structure.
    #[must_use]
    pub fn node_count(&self) -> usize {
        self.nodes.len()
    }

    /// Number of indexed triangles stored in this mesh acceleration structure.
    #[must_use]
    pub fn triangle_count(&self) -> usize {
        self.tri_indices.len()
    }

    /// Returns `true` when this BVH contains no triangles.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.nodes.is_empty()
    }

    /// Return the root `(min, max)` local AABB, or `None` if empty.
    #[must_use]
    pub fn bounds(&self) -> Option<(Vec3, Vec3)> {
        let root = self.nodes.first()?;
        Some((Vec3::from(root.min), Vec3::from(root.max)))
    }

    /// Cast a local-space ray against `mesh`, returning the closest hit within
    /// `[0, max_t]`.
    ///
    /// `dir` is normalized internally so `distance` and `max_t` are always
    /// Euclidean distances. Performs zero heap allocations.
    #[must_use]
    pub fn raycast(
        &self,
        mesh: &Geometry,
        origin: Vec3,
        dir: Vec3,
        max_t: f32,
        double_sided: bool,
    ) -> Option<MeshRayHit> {
        if self.nodes.is_empty() || max_t.is_nan() || max_t <= 0.0 {
            return None;
        }
        let dir_len = dir.length();
        if !dir_len.is_finite() || dir_len <= 1e-12 {
            return None;
        }
        self.raycast_unnormalized(mesh, origin, dir / dir_len, max_t, double_sided)
    }

    /// Cast a local-space ray against `mesh`, returning all hits within
    /// `[0, max_t]` sorted nearest-first.
    #[must_use]
    pub fn raycast_all(
        &self,
        mesh: &Geometry,
        origin: Vec3,
        dir: Vec3,
        max_t: f32,
        double_sided: bool,
    ) -> Vec<MeshRayHit> {
        let mut hits = Vec::new();
        if self.nodes.is_empty() || max_t.is_nan() || max_t <= 0.0 {
            return hits;
        }
        let dir_len = dir.length();
        if !dir_len.is_finite() || dir_len <= 1e-12 {
            return hits;
        }
        self.raycast_all_unnormalized(mesh, origin, dir / dir_len, max_t, double_sided, &mut hits);
        hits.sort_by(|a, b| {
            a.distance
                .total_cmp(&b.distance)
                .then_with(|| a.triangle.cmp(&b.triangle))
        });
        hits
    }

    /// Closest-hit traversal using an unnormalized direction so `SceneBvh` can
    /// transform world rays into local space and keep world-space `t` directly.
    fn raycast_unnormalized(
        &self,
        mesh: &Geometry,
        origin: Vec3,
        dir: Vec3,
        max_t: f32,
        double_sided: bool,
    ) -> Option<MeshRayHit> {
        let mut stack = TraversalStack::new();
        self.raycast_unnormalized_with_scratch(mesh, origin, dir, max_t, double_sided, &mut stack)
    }

    /// Closest-hit traversal reusing caller-provided stack memory.
    fn raycast_unnormalized_with_scratch(
        &self,
        mesh: &Geometry,
        origin: Vec3,
        dir: Vec3,
        max_t: f32,
        double_sided: bool,
        stack: &mut TraversalStack,
    ) -> Option<MeshRayHit> {
        if self.nodes.is_empty() || max_t.is_nan() || max_t <= 0.0 {
            return None;
        }
        let ray = RayQuery::new(origin, dir)?;
        ray.intersect_aabb(self.nodes[0].min, self.nodes[0].max, max_t)?;

        let mut sp = 0usize;
        let mut best_t = max_t;
        let mut best_raw: Option<RawTriHit> = None;
        let mut node_idx = 0usize;

        loop {
            let node = self.nodes[node_idx];
            if node.count > 0 {
                let first = node.left_or_first as usize;
                let end = first + node.count as usize;
                test_mesh_leaf_closest(
                    &self.packed_tris[first..end],
                    &ray,
                    double_sided,
                    &mut best_t,
                    &mut best_raw,
                );
                let Some(next) = stack.pop_closer(&mut sp, best_t) else {
                    break;
                };
                node_idx = next;
                continue;
            }

            let left_u32 = node.left_or_first;
            let right_u32 = left_u32 + 1;
            let hit_left = ray.intersect_aabb(
                self.nodes[left_u32 as usize].min,
                self.nodes[left_u32 as usize].max,
                best_t,
            );
            let hit_right = ray.intersect_aabb(
                self.nodes[right_u32 as usize].min,
                self.nodes[right_u32 as usize].max,
                best_t,
            );

            match (hit_left, hit_right) {
                (Some(tl), Some(tr)) => {
                    let (near_u32, far_u32, far_t) = if tl <= tr {
                        (left_u32, right_u32, tr)
                    } else {
                        (right_u32, left_u32, tl)
                    };
                    if sp < TRAVERSAL_STACK_SIZE {
                        stack.nodes[sp] = far_u32;
                        stack.t[sp] = far_t;
                        sp += 1;
                    }
                    node_idx = near_u32 as usize;
                }
                (Some(_), None) => node_idx = left_u32 as usize,
                (None, Some(_)) => node_idx = right_u32 as usize,
                (None, None) => {
                    let Some(next) = stack.pop_closer(&mut sp, best_t) else {
                        break;
                    };
                    node_idx = next;
                }
            }
        }

        build_mesh_hit(mesh, best_raw?)
    }

    /// Any-hit shadow traversal returning `true` on the very first triangle
    /// intersection within `[0, max_t]`, reusing caller-provided stack memory.
    fn occluded_unnormalized_with_scratch(
        &self,
        _mesh: &Geometry,
        origin: Vec3,
        dir: Vec3,
        max_t: f32,
        double_sided: bool,
        stack: &mut [u32; TRAVERSAL_STACK_SIZE],
    ) -> bool {
        if self.nodes.is_empty() || max_t.is_nan() || max_t <= 0.0 {
            return false;
        }
        let Some(ray) = RayQuery::new(origin, dir) else {
            return false;
        };
        if ray
            .intersect_aabb(self.nodes[0].min, self.nodes[0].max, max_t)
            .is_none()
        {
            return false;
        }

        let mut sp = 0usize;
        let mut node_idx = 0usize;

        loop {
            let node = self.nodes[node_idx];
            if node.count > 0 {
                let first = node.left_or_first as usize;
                let end = first + node.count as usize;
                if test_mesh_leaf_any(&self.packed_tris[first..end], &ray, max_t, double_sided) {
                    return true;
                }
                if sp == 0 {
                    return false;
                }
                sp -= 1;
                node_idx = stack[sp] as usize;
                continue;
            }

            let left_u32 = node.left_or_first;
            let right_u32 = left_u32 + 1;
            let left_hit = ray
                .intersect_aabb(
                    self.nodes[left_u32 as usize].min,
                    self.nodes[left_u32 as usize].max,
                    max_t,
                )
                .is_some();
            let right_hit = ray
                .intersect_aabb(
                    self.nodes[right_u32 as usize].min,
                    self.nodes[right_u32 as usize].max,
                    max_t,
                )
                .is_some();

            match (left_hit, right_hit) {
                (true, true) => {
                    if sp < TRAVERSAL_STACK_SIZE {
                        stack[sp] = right_u32;
                        sp += 1;
                    }
                    node_idx = left_u32 as usize;
                }
                (true, false) => node_idx = left_u32 as usize,
                (false, true) => node_idx = right_u32 as usize,
                (false, false) => {
                    if sp == 0 {
                        return false;
                    }
                    sp -= 1;
                    node_idx = stack[sp] as usize;
                }
            }
        }
    }

    /// Collect all triangle hits within `[0, max_t]` along an unnormalized ray.
    fn raycast_all_unnormalized(
        &self,
        mesh: &Geometry,
        origin: Vec3,
        dir: Vec3,
        max_t: f32,
        double_sided: bool,
        out: &mut Vec<MeshRayHit>,
    ) {
        if self.nodes.is_empty() || max_t.is_nan() || max_t <= 0.0 {
            return;
        }
        let Some(ray) = RayQuery::new(origin, dir) else {
            return;
        };
        if ray
            .intersect_aabb(self.nodes[0].min, self.nodes[0].max, max_t)
            .is_none()
        {
            return;
        }

        let mut stack = [0_u32; TRAVERSAL_STACK_SIZE];
        let mut sp = 0usize;
        let mut node_idx = 0usize;

        loop {
            let node = self.nodes[node_idx];
            if node.count > 0 {
                let first = node.left_or_first as usize;
                let end = first + node.count as usize;
                test_mesh_leaf_all(
                    mesh,
                    &self.packed_tris[first..end],
                    &ray,
                    max_t,
                    double_sided,
                    out,
                );
                if sp == 0 {
                    break;
                }
                sp -= 1;
                node_idx = stack[sp] as usize;
                continue;
            }

            let left_u32 = node.left_or_first;
            let right_u32 = left_u32 + 1;
            let left_hit = ray
                .intersect_aabb(
                    self.nodes[left_u32 as usize].min,
                    self.nodes[left_u32 as usize].max,
                    max_t,
                )
                .is_some();
            let right_hit = ray
                .intersect_aabb(
                    self.nodes[right_u32 as usize].min,
                    self.nodes[right_u32 as usize].max,
                    max_t,
                )
                .is_some();

            match (left_hit, right_hit) {
                (true, true) => {
                    if sp < TRAVERSAL_STACK_SIZE {
                        stack[sp] = right_u32;
                        sp += 1;
                    }
                    node_idx = left_u32 as usize;
                }
                (true, false) => node_idx = left_u32 as usize,
                (false, true) => node_idx = right_u32 as usize,
                (false, false) => {
                    if sp == 0 {
                        break;
                    }
                    sp -= 1;
                    node_idx = stack[sp] as usize;
                }
            }
        }
    }
}

#[inline]
fn to_world_hit(
    scene: &Scene,
    entry: &InstanceEntry,
    local_hit: MeshRayHit,
    origin: Vec3,
    dir_unit: Vec3,
) -> RayHit {
    let world_point = scene.instances.get(entry.instance_index).map_or_else(
        || origin + dir_unit * local_hit.distance,
        |inst| inst.transform.transform_point3(Vec3::from(local_hit.point)),
    );
    let normal_mat = Mat3::from_mat4(entry.inv_transform).transpose();
    let world_normal = (normal_mat * Vec3::from(local_hit.normal)).normalize_or_zero();
    RayHit {
        instance: entry.instance_index,
        geometry: entry.geometry_index,
        triangle: local_hit.triangle,
        distance: local_hit.distance,
        point: world_point.to_array(),
        normal: world_normal.to_array(),
        barycentric: local_hit.barycentric,
        front_face: local_hit.front_face,
    }
}

impl SceneBvh {
    /// Build one [`MeshBvh`] per unique geometry in `scene` and a flat SAH
    /// TLAS over all valid instances with cached inverse transforms.
    #[must_use]
    pub fn build(scene: &Scene) -> Self {
        let meshes: Vec<MeshBvh> = scene.geometries.iter().map(MeshBvh::build).collect();
        let mut bvh = Self {
            meshes,
            tlas_nodes: Vec::new(),
            tlas_indices: Vec::new(),
            entries: Vec::new(),
        };
        bvh.rebuild_tlas(scene);
        bvh
    }

    /// Rebuild only the top-level instance BVH after instance transforms move,
    /// reusing existing per-geometry [`MeshBvh`] BLASes.
    ///
    /// If new geometries were appended to `scene.geometries`, only the newly
    /// added geometries have BLASes constructed.
    pub fn rebuild_tlas(&mut self, scene: &Scene) {
        if scene.geometries.len() > self.meshes.len() {
            for geom in &scene.geometries[self.meshes.len()..] {
                self.meshes.push(MeshBvh::build(geom));
            }
        } else if scene.geometries.len() < self.meshes.len() {
            self.meshes.truncate(scene.geometries.len());
        }

        self.entries.clear();
        self.entries.reserve(scene.instances.len());
        self.tlas_indices.clear();
        self.tlas_indices.reserve(scene.instances.len());
        let mut boxes = Vec::with_capacity(scene.instances.len());
        let mut cx = Vec::with_capacity(scene.instances.len());
        let mut cy = Vec::with_capacity(scene.instances.len());
        let mut cz = Vec::with_capacity(scene.instances.len());
        let mut root_bounds = PrimBounds::EMPTY;

        for (instance_index, inst) in scene.instances.iter().enumerate() {
            let Some(mesh_bvh) = self.meshes.get(inst.geometry) else {
                continue;
            };
            let Some((local_min, local_max)) = mesh_bvh.bounds() else {
                continue;
            };
            if !affine(inst.transform) {
                continue;
            }
            let inv_transform = inst.transform.inverse();
            if !inv_transform.is_finite() {
                continue;
            }

            let center = local_min * 0.5 + local_max * 0.5;
            let half = (local_max - local_min) * 0.5;
            let world_center = inst.transform.transform_point3(center);
            let world_half = Mat3::from_mat4(inst.transform).abs() * half;
            let world_min = world_center - world_half;
            let world_max = world_center + world_half;
            if !(world_min.is_finite() && world_max.is_finite()) {
                continue;
            }

            let entry_id = u32::try_from(self.entries.len()).unwrap_or(u32::MAX);
            self.entries.push(InstanceEntry {
                instance_index,
                geometry_index: inst.geometry,
                inv_transform,
                world_min: world_min.to_array(),
                world_max: world_max.to_array(),
            });
            let pbox = PrimBox {
                min: Vec3A::from(world_min),
                max: Vec3A::from(world_max),
            };
            let c2 = pbox.min + pbox.max;
            root_bounds.grow_box(pbox);
            boxes.push(pbox);
            cx.push(c2.x);
            cy.push(c2.y);
            cz.push(c2.z);
            self.tlas_indices.push(entry_id);
        }

        let data = BuildData { boxes, cx, cy, cz };
        build_flat_sah(
            &data,
            root_bounds,
            TLAS_LEAF_SIZE,
            &mut self.tlas_nodes,
            &mut self.tlas_indices,
        );
    }

    /// Number of active instances indexed by the TLAS.
    #[must_use]
    pub fn instance_count(&self) -> usize {
        self.entries.len()
    }

    /// Number of flat 32-byte nodes in the TLAS.
    #[must_use]
    pub fn tlas_node_count(&self) -> usize {
        self.tlas_nodes.len()
    }

    /// Number of cached per-geometry BLAS structures.
    #[must_use]
    pub fn mesh_count(&self) -> usize {
        self.meshes.len()
    }

    #[inline]
    fn test_tlas_leaf_closest<const INCLUDE_TRANSMISSIVE: bool>(
        &self,
        scene: &Scene,
        entry_slice: &[u32],
        world_ray: &RayQuery,
        best_t: &mut f32,
        best: &mut Option<(usize, MeshRayHit)>,
        blas_stack: &mut TraversalStack,
    ) {
        for &entry_u32 in entry_slice {
            let entry_idx = entry_u32 as usize;
            let entry = &self.entries[entry_idx];
            if world_ray
                .intersect_aabb(entry.world_min, entry.world_max, *best_t)
                .is_none()
            {
                continue;
            }
            let (Some(inst), Some(mesh), Some(mesh_bvh)) = (
                scene.instances.get(entry.instance_index),
                scene.geometries.get(entry.geometry_index),
                self.meshes.get(entry.geometry_index),
            ) else {
                continue;
            };
            let double_sided = scene.materials.get(inst.material).is_some_and(|mat| {
                mat.double_sided || (INCLUDE_TRANSMISSIVE && mat.transmission > 0.0)
            });
            let local_origin = entry.inv_transform.transform_point3(world_ray.origin);
            let local_dir = entry.inv_transform.transform_vector3(world_ray.dir);
            if let Some(local_hit) = mesh_bvh.raycast_unnormalized_with_scratch(
                mesh,
                local_origin,
                local_dir,
                *best_t,
                double_sided,
                blas_stack,
            ) {
                let is_better = match *best {
                    None => local_hit.distance <= *best_t,
                    Some((prev_entry_idx, prev_hit)) => {
                        let prev_inst = self.entries[prev_entry_idx].instance_index;
                        match local_hit.distance.total_cmp(best_t) {
                            Ordering::Less => true,
                            Ordering::Equal => {
                                (entry.instance_index, local_hit.triangle)
                                    < (prev_inst, prev_hit.triangle)
                            }
                            Ordering::Greater => false,
                        }
                    }
                };
                if is_better {
                    *best_t = local_hit.distance;
                    *best = Some((entry_idx, local_hit));
                }
            }
        }
    }

    #[inline]
    fn test_tlas_leaf_any(
        &self,
        scene: &Scene,
        entry_slice: &[u32],
        world_ray: &RayQuery,
        max_t: f32,
        blas_stack: &mut [u32; TRAVERSAL_STACK_SIZE],
    ) -> bool {
        for &entry_u32 in entry_slice {
            let entry = &self.entries[entry_u32 as usize];
            if world_ray
                .intersect_aabb(entry.world_min, entry.world_max, max_t)
                .is_none()
            {
                continue;
            }
            let (Some(inst), Some(mesh), Some(mesh_bvh)) = (
                scene.instances.get(entry.instance_index),
                scene.geometries.get(entry.geometry_index),
                self.meshes.get(entry.geometry_index),
            ) else {
                continue;
            };
            let double_sided = scene
                .materials
                .get(inst.material)
                .is_some_and(|mat| mat.double_sided);
            let local_origin = entry.inv_transform.transform_point3(world_ray.origin);
            let local_dir = entry.inv_transform.transform_vector3(world_ray.dir);
            if mesh_bvh.occluded_unnormalized_with_scratch(
                mesh,
                local_origin,
                local_dir,
                max_t,
                double_sided,
                blas_stack,
            ) {
                return true;
            }
        }
        false
    }

    #[inline]
    fn raycast_with_scratch_mode<const INCLUDE_TRANSMISSIVE: bool>(
        &self,
        scene: &Scene,
        origin: Vec3,
        dir: Vec3,
        max_t: f32,
        scratch: &mut TraversalScratch,
    ) -> Option<RayHit> {
        if self.tlas_nodes.is_empty() || max_t.is_nan() || max_t <= 0.0 {
            return None;
        }
        let dir_len = dir.length();
        if !dir_len.is_finite() || dir_len <= 1e-12 {
            return None;
        }
        let dir_unit = dir / dir_len;
        let world_ray = RayQuery::new(origin, dir_unit)?;
        world_ray.intersect_aabb(self.tlas_nodes[0].min, self.tlas_nodes[0].max, max_t)?;

        let mut sp = 0usize;
        let mut best_t = max_t;
        let mut best: Option<(usize, MeshRayHit)> = None;
        let mut node_idx = 0usize;

        loop {
            let node = self.tlas_nodes[node_idx];
            if node.count > 0 {
                let first = node.left_or_first as usize;
                let end = first + node.count as usize;
                self.test_tlas_leaf_closest::<INCLUDE_TRANSMISSIVE>(
                    scene,
                    &self.tlas_indices[first..end],
                    &world_ray,
                    &mut best_t,
                    &mut best,
                    &mut scratch.blas,
                );
                let Some(next) = scratch.tlas.pop_closer(&mut sp, best_t) else {
                    break;
                };
                node_idx = next;
                continue;
            }

            let left_u32 = node.left_or_first;
            let right_u32 = left_u32 + 1;
            let hit_left = world_ray.intersect_aabb(
                self.tlas_nodes[left_u32 as usize].min,
                self.tlas_nodes[left_u32 as usize].max,
                best_t,
            );
            let hit_right = world_ray.intersect_aabb(
                self.tlas_nodes[right_u32 as usize].min,
                self.tlas_nodes[right_u32 as usize].max,
                best_t,
            );

            match (hit_left, hit_right) {
                (Some(tl), Some(tr)) => {
                    let (near_u32, far_u32, far_t) = if tl <= tr {
                        (left_u32, right_u32, tr)
                    } else {
                        (right_u32, left_u32, tl)
                    };
                    if sp < TRAVERSAL_STACK_SIZE {
                        scratch.tlas.nodes[sp] = far_u32;
                        scratch.tlas.t[sp] = far_t;
                        sp += 1;
                    }
                    node_idx = near_u32 as usize;
                }
                (Some(_), None) => node_idx = left_u32 as usize,
                (None, Some(_)) => node_idx = right_u32 as usize,
                (None, None) => {
                    let Some(next) = scratch.tlas.pop_closer(&mut sp, best_t) else {
                        break;
                    };
                    node_idx = next;
                }
            }
        }

        let (entry_idx, local_hit) = best?;
        Some(to_world_hit(
            scene,
            &self.entries[entry_idx],
            local_hit,
            origin,
            dir_unit,
        ))
    }

    /// Cast a world-space ray against `scene`, returning the closest hit within
    /// `[0, max_t]`.
    ///
    /// `dir` is normalized internally so `distance` and `max_t` are always
    /// world-space Euclidean distances. Performs zero heap allocations.
    #[must_use]
    pub fn raycast(&self, scene: &Scene, origin: Vec3, dir: Vec3, max_t: f32) -> Option<RayHit> {
        let mut scratch = TraversalScratch::new();
        self.raycast_with_scratch_mode::<false>(scene, origin, dir, max_t, &mut scratch)
    }

    /// Path-tracing closest-hit raycast that reuses caller scratch stacks and
    /// automatically keeps interior backfaces hit-testable on transmissive
    /// dielectric materials so refracted rays can exit cleanly.
    #[inline]
    pub(crate) fn raycast_pathtrace(
        &self,
        scene: &Scene,
        origin: Vec3,
        dir: Vec3,
        max_t: f32,
        scratch: &mut TraversalScratch,
    ) -> Option<RayHit> {
        self.raycast_with_scratch_mode::<true>(scene, origin, dir, max_t, scratch)
    }

    /// Cast a flat batch of world-space rays against `scene` with zero per-ray
    /// heap allocations, reusing a single stack traversal scratch buffer across
    /// the entire batch.
    ///
    /// - `rays_6n`: `count * 6` floats laid out as `[ox, oy, oz, dx, dy, dz]` per ray.
    /// - `out_8n`: `count * 8` floats laid out as
    ///   `[hit_flag (1.0 or 0.0), dist, px, py, pz, nx, ny, nz]` per ray.
    ///   Misses write `[0.0; 8]`.
    /// - Returns the total number of rays that hit geometry.
    pub fn raycast_batch(
        &self,
        scene: &Scene,
        rays_6n: &[f32],
        max_t: f32,
        out_8n: &mut [f32],
    ) -> usize {
        let count = (rays_6n.len() / 6).min(out_8n.len() / 8);
        if count == 0 {
            return 0;
        }
        if self.tlas_nodes.is_empty() || max_t.is_nan() || max_t <= 0.0 {
            out_8n[..count * 8].fill(0.0);
            return 0;
        }

        let mut scratch = TraversalScratch::new();
        let mut hits = 0usize;
        for (ray_in, hit_out) in rays_6n
            .chunks_exact(6)
            .zip(out_8n.chunks_exact_mut(8))
            .take(count)
        {
            let origin = Vec3::new(ray_in[0], ray_in[1], ray_in[2]);
            let dir = Vec3::new(ray_in[3], ray_in[4], ray_in[5]);
            if let Some(hit) =
                self.raycast_with_scratch_mode::<false>(scene, origin, dir, max_t, &mut scratch)
            {
                hit_out[0] = 1.0;
                hit_out[1] = hit.distance;
                hit_out[2] = hit.point[0];
                hit_out[3] = hit.point[1];
                hit_out[4] = hit.point[2];
                hit_out[5] = hit.normal[0];
                hit_out[6] = hit.normal[1];
                hit_out[7] = hit.normal[2];
                hits += 1;
            } else {
                hit_out.fill(0.0);
            }
        }
        hits
    }

    /// Test whether any triangle in `scene` intersects `(origin, dir)` within
    /// `[0, max_t]`, exiting immediately on the first hit with zero heap
    /// allocations.
    #[must_use]
    pub fn occluded(&self, scene: &Scene, origin: Vec3, dir: Vec3, max_t: f32) -> bool {
        let mut scratch = TraversalScratch::new();
        self.occluded_with_scratch(scene, origin, dir, max_t, &mut scratch)
    }

    /// Any-hit shadow occlusion test reusing caller-provided scratch stacks.
    #[inline]
    pub(crate) fn occluded_with_scratch(
        &self,
        scene: &Scene,
        origin: Vec3,
        dir: Vec3,
        max_t: f32,
        scratch: &mut TraversalScratch,
    ) -> bool {
        if self.tlas_nodes.is_empty() || max_t.is_nan() || max_t <= 0.0 {
            return false;
        }
        let dir_len = dir.length();
        if !dir_len.is_finite() || dir_len <= 1e-12 {
            return false;
        }
        let dir_unit = dir / dir_len;
        let Some(world_ray) = RayQuery::new(origin, dir_unit) else {
            return false;
        };
        if world_ray
            .intersect_aabb(self.tlas_nodes[0].min, self.tlas_nodes[0].max, max_t)
            .is_none()
        {
            return false;
        }

        let mut sp = 0usize;
        let mut node_idx = 0usize;

        loop {
            let node = self.tlas_nodes[node_idx];
            if node.count > 0 {
                let first = node.left_or_first as usize;
                let end = first + node.count as usize;
                if self.test_tlas_leaf_any(
                    scene,
                    &self.tlas_indices[first..end],
                    &world_ray,
                    max_t,
                    &mut scratch.blas.nodes,
                ) {
                    return true;
                }
                if sp == 0 {
                    return false;
                }
                sp -= 1;
                node_idx = scratch.tlas.nodes[sp] as usize;
                continue;
            }

            let left_u32 = node.left_or_first;
            let right_u32 = left_u32 + 1;
            let left_hit = world_ray
                .intersect_aabb(
                    self.tlas_nodes[left_u32 as usize].min,
                    self.tlas_nodes[left_u32 as usize].max,
                    max_t,
                )
                .is_some();
            let right_hit = world_ray
                .intersect_aabb(
                    self.tlas_nodes[right_u32 as usize].min,
                    self.tlas_nodes[right_u32 as usize].max,
                    max_t,
                )
                .is_some();

            match (left_hit, right_hit) {
                (true, true) => {
                    if sp < TRAVERSAL_STACK_SIZE {
                        scratch.tlas.nodes[sp] = right_u32;
                        sp += 1;
                    }
                    node_idx = left_u32 as usize;
                }
                (true, false) => node_idx = left_u32 as usize,
                (false, true) => node_idx = right_u32 as usize,
                (false, false) => {
                    if sp == 0 {
                        return false;
                    }
                    sp -= 1;
                    node_idx = scratch.tlas.nodes[sp] as usize;
                }
            }
        }
    }

    #[inline]
    fn test_tlas_leaf_all(
        &self,
        scene: &Scene,
        entry_slice: &[u32],
        world_ray: &RayQuery,
        max_t: f32,
        local_hits: &mut Vec<MeshRayHit>,
        hits: &mut Vec<RayHit>,
    ) {
        for &entry_u32 in entry_slice {
            let entry = &self.entries[entry_u32 as usize];
            if world_ray
                .intersect_aabb(entry.world_min, entry.world_max, max_t)
                .is_none()
            {
                continue;
            }
            let (Some(inst), Some(mesh), Some(mesh_bvh)) = (
                scene.instances.get(entry.instance_index),
                scene.geometries.get(entry.geometry_index),
                self.meshes.get(entry.geometry_index),
            ) else {
                continue;
            };
            let double_sided = scene
                .materials
                .get(inst.material)
                .is_some_and(|mat| mat.double_sided);
            let local_origin = entry.inv_transform.transform_point3(world_ray.origin);
            let local_dir = entry.inv_transform.transform_vector3(world_ray.dir);
            local_hits.clear();
            mesh_bvh.raycast_all_unnormalized(
                mesh,
                local_origin,
                local_dir,
                max_t,
                double_sided,
                local_hits,
            );
            for &local_hit in &*local_hits {
                hits.push(to_world_hit(
                    scene,
                    entry,
                    local_hit,
                    world_ray.origin,
                    world_ray.dir,
                ));
            }
        }
    }

    /// Cast a world-space ray against `scene`, returning all triangle hits
    /// within `[0, max_t]` sorted nearest-first.
    #[must_use]
    pub fn raycast_all(&self, scene: &Scene, origin: Vec3, dir: Vec3, max_t: f32) -> Vec<RayHit> {
        let mut hits = Vec::new();
        if self.tlas_nodes.is_empty() || max_t.is_nan() || max_t <= 0.0 {
            return hits;
        }
        let dir_len = dir.length();
        if !dir_len.is_finite() || dir_len <= 1e-12 {
            return hits;
        }
        let dir_unit = dir / dir_len;
        let Some(world_ray) = RayQuery::new(origin, dir_unit) else {
            return hits;
        };
        if world_ray
            .intersect_aabb(self.tlas_nodes[0].min, self.tlas_nodes[0].max, max_t)
            .is_none()
        {
            return hits;
        }

        let mut stack = [0_u32; TRAVERSAL_STACK_SIZE];
        let mut sp = 0usize;
        let mut node_idx = 0usize;
        let mut local_hits = Vec::new();

        loop {
            let node = self.tlas_nodes[node_idx];
            if node.count > 0 {
                let first = node.left_or_first as usize;
                let end = first + node.count as usize;
                self.test_tlas_leaf_all(
                    scene,
                    &self.tlas_indices[first..end],
                    &world_ray,
                    max_t,
                    &mut local_hits,
                    &mut hits,
                );
                if sp == 0 {
                    break;
                }
                sp -= 1;
                node_idx = stack[sp] as usize;
                continue;
            }

            let left_u32 = node.left_or_first;
            let right_u32 = left_u32 + 1;
            let left_hit = world_ray
                .intersect_aabb(
                    self.tlas_nodes[left_u32 as usize].min,
                    self.tlas_nodes[left_u32 as usize].max,
                    max_t,
                )
                .is_some();
            let right_hit = world_ray
                .intersect_aabb(
                    self.tlas_nodes[right_u32 as usize].min,
                    self.tlas_nodes[right_u32 as usize].max,
                    max_t,
                )
                .is_some();

            match (left_hit, right_hit) {
                (true, true) => {
                    if sp < TRAVERSAL_STACK_SIZE {
                        stack[sp] = right_u32;
                        sp += 1;
                    }
                    node_idx = left_u32 as usize;
                }
                (true, false) => node_idx = left_u32 as usize,
                (false, true) => node_idx = right_u32 as usize,
                (false, false) => {
                    if sp == 0 {
                        break;
                    }
                    sp -= 1;
                    node_idx = stack[sp] as usize;
                }
            }
        }

        hits.sort_by(|a, b| {
            a.distance
                .total_cmp(&b.distance)
                .then_with(|| a.instance.cmp(&b.instance))
                .then_with(|| a.triangle.cmp(&b.triangle))
        });
        hits
    }

    /// Pick the closest instance under screen coordinates `(ndc_x, ndc_y)` in
    /// `[-1, 1]` using Komyo's `[0, 1]` clip-space depth convention.
    #[must_use]
    pub fn pick_screen(
        &self,
        scene: &Scene,
        view_proj: Mat4,
        ndc_x: f32,
        ndc_y: f32,
    ) -> Option<RayHit> {
        let (origin, dir) = unproject_ray(view_proj, ndc_x, ndc_y)?;
        self.raycast(scene, origin, dir, f32::INFINITY)
    }

    #[inline]
    fn collect_tlas_overlap(
        &self,
        scene: &Scene,
        mut overlaps: impl FnMut([f32; 3], [f32; 3]) -> bool,
    ) -> Vec<usize> {
        let mut result = Vec::new();
        if self.tlas_nodes.is_empty() || !overlaps(self.tlas_nodes[0].min, self.tlas_nodes[0].max) {
            return result;
        }

        let mut stack = [0_u32; TRAVERSAL_STACK_SIZE];
        let mut sp = 0usize;
        let mut node_idx = 0usize;

        loop {
            let node = self.tlas_nodes[node_idx];
            if node.count > 0 {
                let first = node.left_or_first as usize;
                let end = first + node.count as usize;
                for &entry_u32 in &self.tlas_indices[first..end] {
                    let entry = &self.entries[entry_u32 as usize];
                    if entry.instance_index < scene.instances.len()
                        && overlaps(entry.world_min, entry.world_max)
                    {
                        result.push(entry.instance_index);
                    }
                }
                if sp == 0 {
                    break;
                }
                sp -= 1;
                node_idx = stack[sp] as usize;
                continue;
            }

            let left_u32 = node.left_or_first;
            let right_u32 = left_u32 + 1;
            let left_hit = overlaps(
                self.tlas_nodes[left_u32 as usize].min,
                self.tlas_nodes[left_u32 as usize].max,
            );
            let right_hit = overlaps(
                self.tlas_nodes[right_u32 as usize].min,
                self.tlas_nodes[right_u32 as usize].max,
            );

            match (left_hit, right_hit) {
                (true, true) => {
                    if sp < TRAVERSAL_STACK_SIZE {
                        stack[sp] = right_u32;
                        sp += 1;
                    }
                    node_idx = left_u32 as usize;
                }
                (true, false) => node_idx = left_u32 as usize,
                (false, true) => node_idx = right_u32 as usize,
                (false, false) => {
                    if sp == 0 {
                        break;
                    }
                    sp -= 1;
                    node_idx = stack[sp] as usize;
                }
            }
        }

        result.sort_unstable();
        result
    }

    /// Return sorted instance indices whose world-space bounds overlap the
    /// sphere `(center, radius)`.
    #[must_use]
    pub fn sphere_overlap(&self, scene: &Scene, center: Vec3, radius: f32) -> Vec<usize> {
        if !center.is_finite() || !radius.is_finite() || radius < 0.0 {
            return Vec::new();
        }
        let radius_sq = radius * radius;
        self.collect_tlas_overlap(scene, |bmin, bmax| {
            aabb_intersects_sphere(bmin, bmax, center, radius_sq)
        })
    }

    /// Return sorted instance indices whose world-space bounds overlap the
    /// axis-aligned box `[min, max]`.
    #[must_use]
    pub fn aabb_overlap(&self, scene: &Scene, min: Vec3, max: Vec3) -> Vec<usize> {
        if !min.is_finite() || !max.is_finite() || min.x > max.x || min.y > max.y || min.z > max.z {
            return Vec::new();
        }
        self.collect_tlas_overlap(scene, |bmin, bmax| {
            aabb_intersects_aabb(bmin, bmax, min, max)
        })
    }
}

/// Unproject normalized device coordinates `(ndc_x, ndc_y)` in `[-1, 1]` into a
/// world-space `(origin, direction)` ray using Komyo's `[0, 1]` `WebGPU` clip-Z
/// depth range (`z = 0` near plane, `z = 1` far plane).
///
/// Supports perspective, orthographic, and infinite-far projection matrices.
/// Returns `None` if `view_proj` is singular or any input is non-finite.
#[must_use]
pub fn unproject_ray(view_proj: Mat4, ndc_x: f32, ndc_y: f32) -> Option<(Vec3, Vec3)> {
    if !view_proj.is_finite() || !ndc_x.is_finite() || !ndc_y.is_finite() {
        return None;
    }
    let inv_vp = view_proj.inverse();
    if !inv_vp.is_finite() {
        return None;
    }

    let near_h = inv_vp * Vec4::new(ndc_x, ndc_y, 0.0, 1.0);
    if !near_h.is_finite() || near_h.w.abs() <= 1e-7 {
        return None;
    }
    let origin = near_h.truncate() / near_h.w;
    if !origin.is_finite() {
        return None;
    }

    let far_h = inv_vp * Vec4::new(ndc_x, ndc_y, 1.0, 1.0);
    let delta = if far_h.is_finite() && far_h.w.abs() > 1e-7 {
        far_h.truncate() / far_h.w - origin
    } else {
        let mid_h = inv_vp * Vec4::new(ndc_x, ndc_y, 0.5, 1.0);
        if !mid_h.is_finite() || mid_h.w.abs() <= 1e-7 {
            return None;
        }
        mid_h.truncate() / mid_h.w - origin
    };

    let len_sq = delta.length_squared();
    if !len_sq.is_finite() || len_sq <= 1e-20 {
        return None;
    }
    Some((origin, delta / len_sq.sqrt()))
}

#[cfg(test)]
mod tests {
    use std::f32::consts::{FRAC_PI_2, FRAC_PI_3, FRAC_PI_4};

    use glam::{Mat3, Mat4, Vec3};

    use super::*;
    use crate::primitives::{box_mesh, plane_mesh, sphere_mesh};
    use crate::{Geometry, Instance, Material, Scene, Vertex};

    struct SplitMix64(u64);

    impl SplitMix64 {
        fn next_u64(&mut self) -> u64 {
            self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
            let mut mixed = self.0;
            mixed = (mixed ^ (mixed >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            mixed = (mixed ^ (mixed >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            mixed ^ (mixed >> 31)
        }

        #[allow(clippy::cast_precision_loss)]
        fn next_f32(&mut self) -> f32 {
            ((self.next_u64() >> 40) as f32) / ((1_u32 << 24) as f32)
        }

        fn range(&mut self, lo: f32, hi: f32) -> f32 {
            lo + (hi - lo) * self.next_f32()
        }
    }

    /// Independent brute-force Moller-Trumbore oracle with zero BVH usage.
    fn brute_force_raycast(scene: &Scene, origin: Vec3, dir: Vec3, max_t: f32) -> Option<RayHit> {
        let dir_unit = dir.normalize_or_zero();
        if dir_unit.length_squared() <= 1e-20 || max_t <= 0.0 || max_t.is_nan() {
            return None;
        }
        let mut best_t = max_t;
        let mut best: Option<RayHit> = None;

        for (inst_idx, inst) in scene.instances.iter().enumerate() {
            let Some(mesh) = scene.geometries.get(inst.geometry) else {
                continue;
            };
            if !affine(inst.transform) {
                continue;
            }
            let inv = inst.transform.inverse();
            let local_origin = inv.transform_point3(origin);
            let local_dir = inv.transform_vector3(dir_unit);
            let double_sided = scene
                .materials
                .get(inst.material)
                .is_some_and(|m| m.double_sided);
            let normal_mat = Mat3::from_mat4(inv).transpose();

            for tri in 0..(mesh.indices.len() / 3) {
                let vert0 = &mesh.vertices[mesh.indices[tri * 3] as usize];
                let vert1 = &mesh.vertices[mesh.indices[tri * 3 + 1] as usize];
                let vert2 = &mesh.vertices[mesh.indices[tri * 3 + 2] as usize];
                let v0 = Vec3::from(vert0.position);
                let v1 = Vec3::from(vert1.position);
                let v2 = Vec3::from(vert2.position);

                let e1 = v1 - v0;
                let e2 = v2 - v0;
                let cross_dir_e2 = local_dir.cross(e2);
                let det = e1.dot(cross_dir_e2);
                if det.abs() <= 1e-12 {
                    continue;
                }
                let front_face = det > 0.0;
                if !front_face && !double_sided {
                    continue;
                }
                let inv_det = 1.0 / det;
                let origin_to_v0 = local_origin - v0;
                let bary_u = origin_to_v0.dot(cross_dir_e2) * inv_det;
                if !(0.0..=1.0).contains(&bary_u) {
                    continue;
                }
                let cross_orig_e1 = origin_to_v0.cross(e1);
                let bary_v = local_dir.dot(cross_orig_e1) * inv_det;
                if bary_v < 0.0 || bary_u + bary_v > 1.0 {
                    continue;
                }
                let dist = e2.dot(cross_orig_e1) * inv_det;
                if dist < 0.0 || dist > best_t {
                    continue;
                }
                let is_better = match best {
                    None => true,
                    Some(prev) => match dist.total_cmp(&best_t) {
                        Ordering::Less => true,
                        Ordering::Equal => (inst_idx, tri) < (prev.instance, prev.triangle),
                        Ordering::Greater => false,
                    },
                };
                if is_better {
                    best_t = dist;
                    let bary_w = (1.0 - bary_u - bary_v).max(0.0);
                    let local_point = v0 * bary_w + v1 * bary_u + v2 * bary_v;
                    let interp = Vec3::from(vert0.normal) * bary_w
                        + Vec3::from(vert1.normal) * bary_u
                        + Vec3::from(vert2.normal) * bary_v;
                    let mut local_n = if interp.length_squared() > 1e-12 {
                        interp.normalize()
                    } else {
                        e1.cross(e2).normalize_or_zero()
                    };
                    if !front_face {
                        local_n = -local_n;
                    }
                    best = Some(RayHit {
                        instance: inst_idx,
                        geometry: inst.geometry,
                        triangle: tri,
                        distance: dist,
                        point: inst.transform.transform_point3(local_point).to_array(),
                        normal: (normal_mat * local_n).normalize_or_zero().to_array(),
                        barycentric: [bary_u, bary_v],
                        front_face,
                    });
                }
            }
        }
        best
    }

    fn single_instance_scene(mesh: Geometry, transform: Mat4, double_sided: bool) -> Scene {
        Scene {
            geometries: vec![mesh],
            materials: vec![Material {
                double_sided,
                ..Material::default()
            }],
            instances: vec![Instance {
                geometry: 0,
                material: 0,
                transform,
            }],
            ..Scene::default()
        }
    }

    fn multi_instance_oracle_scene() -> Scene {
        Scene {
            geometries: vec![
                sphere_mesh(0.9, 16, 12),
                box_mesh([1.2, 0.8, 1.5]),
                plane_mesh(3.0, 3.0),
            ],
            materials: vec![
                Material {
                    double_sided: false,
                    ..Material::default()
                },
                Material {
                    double_sided: true,
                    ..Material::default()
                },
            ],
            instances: vec![
                Instance {
                    geometry: 0,
                    material: 0,
                    transform: Mat4::from_translation(Vec3::new(-2.0, 0.5, 0.0)),
                },
                Instance {
                    geometry: 1,
                    material: 0,
                    transform: Mat4::from_translation(Vec3::new(1.5, -0.2, -1.0))
                        * Mat4::from_rotation_y(0.7)
                        * Mat4::from_scale(Vec3::new(1.4, 0.7, 1.1)),
                },
                Instance {
                    geometry: 2,
                    material: 1,
                    transform: Mat4::from_translation(Vec3::new(0.0, -1.2, 0.0)),
                },
                Instance {
                    geometry: 0,
                    material: 0,
                    transform: Mat4::from_translation(Vec3::new(0.2, 1.4, -2.5))
                        * Mat4::from_scale(Vec3::new(-1.0, 1.2, 0.9)),
                },
                Instance {
                    geometry: 1,
                    material: 1,
                    transform: Mat4::from_translation(Vec3::new(-0.8, 0.0, 2.0))
                        * Mat4::from_rotation_z(0.5)
                        * Mat4::from_scale(Vec3::new(-0.8, 1.3, 0.6)),
                },
                Instance {
                    geometry: 0,
                    material: 1,
                    transform: Mat4::from_translation(Vec3::new(2.2, 1.0, 1.5))
                        * Mat4::from_scale(Vec3::splat(0.75)),
                },
            ],
            ..Scene::default()
        }
    }

    #[test]
    fn bvh_node_is_32_byte_aligned() {
        assert_eq!(std::mem::size_of::<BvhNode>(), 32);
        assert_eq!(std::mem::align_of::<BvhNode>(), 32);
    }

    #[test]
    fn mesh_bvh_empty_and_malformed_safety() {
        let empty = Geometry::default();
        let bvh = MeshBvh::build(&empty);
        assert!(bvh.is_empty());
        assert_eq!(bvh.node_count(), 0);
        assert_eq!(bvh.triangle_count(), 0);
        assert!(bvh.bounds().is_none());
        assert!(
            bvh.raycast(&empty, Vec3::Z, Vec3::NEG_Z, 10.0, true)
                .is_none()
        );
        assert!(
            bvh.raycast_all(&empty, Vec3::Z, Vec3::NEG_Z, 10.0, true)
                .is_empty()
        );

        let malformed = Geometry {
            vertices: vec![
                Vertex {
                    position: [-1.0, -1.0, 0.0],
                    ..Vertex::default()
                },
                Vertex {
                    position: [1.0, -1.0, 0.0],
                    ..Vertex::default()
                },
                Vertex {
                    position: [0.0, 1.0, 0.0],
                    ..Vertex::default()
                },
                Vertex {
                    position: [f32::NAN, 0.0, 0.0],
                    ..Vertex::default()
                },
            ],
            indices: vec![0, 1, 2, 0, 1, 3, 0, 1, 99, 0],
        };
        let bvh_mal = MeshBvh::build(&malformed);
        assert_eq!(bvh_mal.triangle_count(), 1);
        assert_eq!(bvh_mal.node_count(), 1);
        let hit = bvh_mal
            .raycast(
                &malformed,
                Vec3::new(0.0, 0.0, 3.0),
                Vec3::NEG_Z,
                10.0,
                false,
            )
            .expect("valid triangle should be hit");
        assert_eq!(hit.triangle, 0);
        assert!((hit.distance - 3.0).abs() < 1e-5);
        assert!((Vec3::from(hit.normal) - Vec3::Z).length() < 1e-5);
    }

    #[test]
    fn scene_bvh_empty_and_singular_safety() {
        let empty = Scene::default();
        let bvh = SceneBvh::build(&empty);
        assert_eq!(bvh.instance_count(), 0);
        assert_eq!(bvh.tlas_node_count(), 0);
        assert_eq!(bvh.mesh_count(), 0);
        assert!(bvh.raycast(&empty, Vec3::Z, Vec3::NEG_Z, 100.0).is_none());
        assert!(
            bvh.raycast_all(&empty, Vec3::Z, Vec3::NEG_Z, 100.0)
                .is_empty()
        );
        assert!(bvh.pick_screen(&empty, Mat4::IDENTITY, 0.0, 0.0).is_none());
        assert!(bvh.sphere_overlap(&empty, Vec3::ZERO, 5.0).is_empty());
        assert!(
            bvh.aabb_overlap(&empty, Vec3::splat(-5.0), Vec3::splat(5.0))
                .is_empty()
        );

        let scene = Scene {
            geometries: vec![box_mesh([2.0, 2.0, 2.0])],
            materials: vec![Material::default()],
            instances: vec![
                Instance {
                    geometry: 0,
                    material: 0,
                    transform: Mat4::ZERO,
                },
                Instance {
                    geometry: 0,
                    material: 0,
                    transform: Mat4::IDENTITY,
                },
            ],
            ..Scene::default()
        };
        let scene_bvh = SceneBvh::build(&scene);
        assert_eq!(scene_bvh.instance_count(), 1);
        let hit = scene_bvh
            .raycast(&scene, Vec3::new(0.0, 0.0, 5.0), Vec3::NEG_Z, 20.0)
            .expect("valid instance should be hit");
        assert_eq!(hit.instance, 1);
        assert!((hit.distance - 4.0).abs() < 1e-5);
    }

    #[test]
    fn exact_hit_on_box_sphere_and_plane() {
        let b_mesh = box_mesh([2.0, 2.0, 2.0]);
        let b_bvh = MeshBvh::build(&b_mesh);
        assert_eq!(b_bvh.triangle_count(), 12);
        let b_hit = b_bvh
            .raycast(&b_mesh, Vec3::new(0.0, 0.0, 5.0), Vec3::NEG_Z, 20.0, false)
            .expect("box front hit");
        assert!((b_hit.distance - 4.0).abs() < 1e-5);
        assert!((Vec3::from(b_hit.point) - Vec3::new(0.0, 0.0, 1.0)).length() < 1e-5);
        assert!((Vec3::from(b_hit.normal) - Vec3::Z).length() < 1e-5);
        assert!(b_hit.front_face);
        assert!(
            b_bvh
                .raycast(&b_mesh, Vec3::new(3.0, 0.0, 5.0), Vec3::NEG_Z, 20.0, false)
                .is_none()
        );

        let s_mesh = sphere_mesh(1.5, 32, 16);
        let s_bvh = MeshBvh::build(&s_mesh);
        assert!(s_bvh.node_count() > 1);
        let s_hit = s_bvh
            .raycast(&s_mesh, Vec3::new(0.0, 0.0, 6.0), Vec3::NEG_Z, 20.0, false)
            .expect("sphere equator vertex hit must be watertight");
        assert!((s_hit.distance - 4.5).abs() < 1e-3);
        assert!((Vec3::from(s_hit.point) - Vec3::new(0.0, 0.0, 1.5)).length() < 1e-3);
        assert!((Vec3::from(s_hit.normal) - Vec3::Z).length() < 1e-3);
        assert!(s_hit.front_face);

        let p_mesh = plane_mesh(4.0, 4.0);
        let p_bvh = MeshBvh::build(&p_mesh);
        let p_hit = p_bvh
            .raycast(&p_mesh, Vec3::new(0.0, 3.0, 0.0), Vec3::NEG_Y, 10.0, false)
            .expect("plane diagonal hit must be watertight");
        assert!((p_hit.distance - 3.0).abs() < 1e-5);
        assert!(Vec3::from(p_hit.point).length() < 1e-5);
        assert!((Vec3::from(p_hit.normal) - Vec3::Y).length() < 1e-5);
        assert!(p_hit.front_face);
    }

    #[test]
    fn double_sided_vs_single_sided_backface_culling() {
        let p_mesh = plane_mesh(4.0, 4.0);
        let p_bvh = MeshBvh::build(&p_mesh);
        let below_origin = Vec3::new(0.5, -2.0, 0.25);

        assert!(
            p_bvh
                .raycast(&p_mesh, below_origin, Vec3::Y, 10.0, false)
                .is_none()
        );
        let back_hit = p_bvh
            .raycast(&p_mesh, below_origin, Vec3::Y, 10.0, true)
            .expect("double-sided plane should hit from below");
        assert!(!back_hit.front_face);
        assert!((back_hit.distance - 2.0).abs() < 1e-5);
        assert!((Vec3::from(back_hit.normal) - Vec3::NEG_Y).length() < 1e-5);

        let single_scene = single_instance_scene(plane_mesh(4.0, 4.0), Mat4::IDENTITY, false);
        let single_bvh = SceneBvh::build(&single_scene);
        assert!(
            single_bvh
                .raycast(&single_scene, below_origin, Vec3::Y, 10.0)
                .is_none()
        );

        let double_scene = single_instance_scene(plane_mesh(4.0, 4.0), Mat4::IDENTITY, true);
        let double_bvh = SceneBvh::build(&double_scene);
        let scene_hit = double_bvh
            .raycast(&double_scene, below_origin, Vec3::Y, 10.0)
            .expect("double-sided scene material should hit from below");
        assert!(!scene_hit.front_face);
        assert!((scene_hit.distance - 2.0).abs() < 1e-5);
        assert!((Vec3::from(scene_hit.normal) - Vec3::NEG_Y).length() < 1e-5);
    }

    #[test]
    fn rotated_scaled_and_mirrored_instances() {
        let rotated_scaled =
            Mat4::from_rotation_y(FRAC_PI_2) * Mat4::from_scale(Vec3::new(2.0, 0.5, 1.0));
        let mirrored = Mat4::from_translation(Vec3::new(5.0, 0.0, 0.0))
            * Mat4::from_scale(Vec3::new(-1.0, 1.0, 1.0));
        let tilted_non_uniform = Mat4::from_translation(Vec3::new(-6.0, 0.0, 0.0))
            * Mat4::from_rotation_z(FRAC_PI_4)
            * Mat4::from_scale(Vec3::new(3.0, 1.0, 1.0));

        let scene = Scene {
            geometries: vec![box_mesh([2.0, 2.0, 2.0])],
            materials: vec![
                Material {
                    double_sided: false,
                    ..Material::default()
                },
                Material {
                    double_sided: true,
                    ..Material::default()
                },
            ],
            instances: vec![
                Instance {
                    geometry: 0,
                    material: 0,
                    transform: rotated_scaled,
                },
                Instance {
                    geometry: 0,
                    material: 0,
                    transform: mirrored,
                },
                Instance {
                    geometry: 0,
                    material: 0,
                    transform: tilted_non_uniform,
                },
            ],
            ..Scene::default()
        };
        let bvh = SceneBvh::build(&scene);

        let h0 = bvh
            .raycast(&scene, Vec3::new(0.0, 0.0, 6.0), Vec3::NEG_Z, 20.0)
            .expect("rotated+scaled hit");
        assert_eq!(h0.instance, 0);
        assert!((h0.distance - 4.0).abs() < 1e-4);
        assert!((Vec3::from(h0.normal) - Vec3::Z).length() < 1e-4);
        assert!(h0.front_face);

        let h1 = bvh
            .raycast(&scene, Vec3::new(5.0, 0.0, 5.0), Vec3::NEG_Z, 20.0)
            .expect("mirrored exterior hit");
        assert_eq!(h1.instance, 1);
        assert!((h1.distance - 4.0).abs() < 1e-4);
        assert!((Vec3::from(h1.normal) - Vec3::Z).length() < 1e-4);
        assert!(h1.front_face);
        assert!(
            bvh.raycast(&scene, Vec3::new(5.0, 0.0, 0.0), Vec3::Z, 20.0)
                .is_none()
        );

        let mut ds_scene = scene.clone();
        ds_scene.instances[1].material = 1;
        let inside = bvh
            .raycast(&ds_scene, Vec3::new(5.0, 0.0, 0.0), Vec3::Z, 20.0)
            .expect("mirrored interior hit when double-sided");
        assert_eq!(inside.instance, 1);
        assert!(!inside.front_face);
        assert!((inside.distance - 1.0).abs() < 1e-4);
        assert!((Vec3::from(inside.normal) - Vec3::NEG_Z).length() < 1e-4);

        let h2 = bvh
            .raycast(&scene, Vec3::new(-6.0, 6.0, 0.0), Vec3::NEG_Y, 20.0)
            .expect("tilted non-uniform hit");
        assert_eq!(h2.instance, 2);
        let n2 = Vec3::from(h2.normal);
        assert!((n2.length() - 1.0).abs() < 1e-4);
        assert!(n2.dot(Vec3::NEG_Y) < 0.0);
    }

    #[test]
    fn closest_hit_ordering_and_max_t_across_overlapping_instances() {
        let scene = Scene {
            geometries: vec![box_mesh([2.0, 2.0, 2.0])],
            materials: vec![Material::default()],
            instances: vec![
                Instance {
                    geometry: 0,
                    material: 0,
                    transform: Mat4::from_translation(Vec3::new(0.0, 0.0, -6.0)),
                },
                Instance {
                    geometry: 0,
                    material: 0,
                    transform: Mat4::from_translation(Vec3::new(0.0, 0.0, -3.0)),
                },
                Instance {
                    geometry: 0,
                    material: 0,
                    transform: Mat4::IDENTITY,
                },
            ],
            ..Scene::default()
        };
        let bvh = SceneBvh::build(&scene);
        let origin = Vec3::new(0.0, 0.0, 4.0);

        let nearest = bvh
            .raycast(&scene, origin, Vec3::NEG_Z, 100.0)
            .expect("should hit nearest box");
        assert_eq!(nearest.instance, 2);
        assert!((nearest.distance - 3.0).abs() < 1e-5);

        assert!(bvh.raycast(&scene, origin, Vec3::NEG_Z, 2.5).is_none());

        let mid_hit = bvh
            .raycast(&scene, Vec3::new(0.0, 0.0, -1.5), Vec3::NEG_Z, 100.0)
            .expect("should hit middle box");
        assert_eq!(mid_hit.instance, 1);
        assert!((mid_hit.distance - 0.5).abs() < 1e-5);
    }

    #[test]
    fn raycast_all_sorted_nearest_first() {
        let scene = Scene {
            geometries: vec![box_mesh([2.0, 2.0, 2.0])],
            materials: vec![Material {
                double_sided: true,
                ..Material::default()
            }],
            instances: vec![
                Instance {
                    geometry: 0,
                    material: 0,
                    transform: Mat4::from_translation(Vec3::new(0.0, 0.0, -6.0)),
                },
                Instance {
                    geometry: 0,
                    material: 0,
                    transform: Mat4::IDENTITY,
                },
                Instance {
                    geometry: 0,
                    material: 0,
                    transform: Mat4::from_translation(Vec3::new(0.0, 0.0, -3.0)),
                },
            ],
            ..Scene::default()
        };
        let bvh = SceneBvh::build(&scene);
        // Offset strictly off the box face diagonals (x != y, x != -y).
        let hits = bvh.raycast_all(&scene, Vec3::new(0.3, -0.2, 4.0), Vec3::NEG_Z, 100.0);

        assert_eq!(hits.len(), 6);
        let expected_distances = [3.0_f32, 5.0, 6.0, 8.0, 9.0, 11.0];
        let expected_instances = [1usize, 1, 2, 2, 0, 0];
        let expected_front = [true, false, true, false, true, false];
        for (idx, hit) in hits.iter().enumerate() {
            assert!((hit.distance - expected_distances[idx]).abs() < 1e-4);
            assert_eq!(hit.instance, expected_instances[idx]);
            assert_eq!(hit.front_face, expected_front[idx]);
        }
    }

    #[test]
    fn rebuild_tlas_tracks_moved_instances() {
        let mut scene = single_instance_scene(box_mesh([2.0, 2.0, 2.0]), Mat4::IDENTITY, false);
        let mut bvh = SceneBvh::build(&scene);
        assert!(
            bvh.raycast(&scene, Vec3::new(0.0, 0.0, 5.0), Vec3::NEG_Z, 20.0)
                .is_some()
        );
        assert!(
            bvh.raycast(&scene, Vec3::new(10.0, 0.0, 5.0), Vec3::NEG_Z, 20.0)
                .is_none()
        );

        scene.instances[0].transform = Mat4::from_translation(Vec3::new(10.0, 0.0, 0.0));
        bvh.rebuild_tlas(&scene);

        assert!(
            bvh.raycast(&scene, Vec3::new(0.0, 0.0, 5.0), Vec3::NEG_Z, 20.0)
                .is_none()
        );
        let moved = bvh
            .raycast(&scene, Vec3::new(10.0, 0.0, 5.0), Vec3::NEG_Z, 20.0)
            .expect("moved box should be hit after rebuild_tlas");
        assert!((moved.distance - 4.0).abs() < 1e-5);
        assert!((Vec3::from(moved.point) - Vec3::new(10.0, 0.0, 1.0)).length() < 1e-5);
    }

    #[test]
    fn unproject_ray_and_pick_screen_perspective_and_ortho() {
        let scene = Scene {
            geometries: vec![sphere_mesh(0.8, 24, 16), box_mesh([1.2, 1.2, 1.2])],
            materials: vec![Material::default()],
            instances: vec![
                Instance {
                    geometry: 0,
                    material: 0,
                    transform: Mat4::IDENTITY,
                },
                Instance {
                    geometry: 1,
                    material: 0,
                    transform: Mat4::from_translation(Vec3::new(3.0, 1.0, 0.0)),
                },
            ],
            ..Scene::default()
        };
        let bvh = SceneBvh::build(&scene);

        let persp_vp = Mat4::perspective_rh(FRAC_PI_3, 16.0 / 9.0, 0.1, 100.0)
            * Mat4::look_at_rh(Vec3::new(0.0, 0.0, 8.0), Vec3::ZERO, Vec3::Y);
        let center_hit = bvh
            .pick_screen(&scene, persp_vp, 0.0, 0.0)
            .expect("center screen pick should hit sphere");
        assert_eq!(center_hit.instance, 0);

        let proj_box = persp_vp.project_point3(Vec3::new(3.0, 1.0, 0.0));
        let off_center = bvh
            .pick_screen(&scene, persp_vp, proj_box.x, proj_box.y)
            .expect("projected box center should pick box");
        assert_eq!(off_center.instance, 1);

        assert!(bvh.pick_screen(&scene, persp_vp, 0.98, 0.98).is_none());
        assert!(unproject_ray(Mat4::ZERO, 0.0, 0.0).is_none());

        let inf_vp = Mat4::perspective_infinite_rh(FRAC_PI_3, 16.0 / 9.0, 0.1)
            * Mat4::look_at_rh(Vec3::new(0.0, 0.0, 8.0), Vec3::ZERO, Vec3::Y);
        let inf_hit = bvh
            .pick_screen(&scene, inf_vp, 0.0, 0.0)
            .expect("infinite-far perspective pick should hit sphere");
        assert_eq!(inf_hit.instance, 0);

        let ortho_vp = Mat4::orthographic_rh(-5.0, 5.0, -5.0, 5.0, 0.1, 50.0)
            * Mat4::look_at_rh(Vec3::new(0.0, 0.0, 10.0), Vec3::ZERO, Vec3::Y);
        let (_, dir_a) = unproject_ray(ortho_vp, -0.5, 0.25).expect("ortho ray A");
        let (_, dir_b) = unproject_ray(ortho_vp, 0.6, 0.2).expect("ortho ray B");
        assert!((dir_a - Vec3::NEG_Z).length() < 1e-5);
        assert!((dir_b - Vec3::NEG_Z).length() < 1e-5);
        let ortho_box = bvh
            .pick_screen(&scene, ortho_vp, 0.6, 0.2)
            .expect("ortho pick at x=3, y=1 should hit box");
        assert_eq!(ortho_box.instance, 1);
    }

    #[test]
    fn sphere_overlap_and_aabb_overlap_spatial_queries() {
        let scene = Scene {
            geometries: vec![box_mesh([2.0, 2.0, 2.0]), box_mesh([10.0, 10.0, 10.0])],
            materials: vec![Material::default()],
            instances: vec![
                Instance {
                    geometry: 0,
                    material: 0,
                    transform: Mat4::IDENTITY,
                },
                Instance {
                    geometry: 0,
                    material: 0,
                    transform: Mat4::from_translation(Vec3::new(10.0, 0.0, 0.0)),
                },
                Instance {
                    geometry: 1,
                    material: 0,
                    transform: Mat4::from_translation(Vec3::new(0.0, 20.0, 0.0)),
                },
                Instance {
                    geometry: 0,
                    material: 0,
                    transform: Mat4::from_translation(Vec3::new(-4.0, 0.0, 0.0))
                        * Mat4::from_rotation_y(FRAC_PI_4),
                },
            ],
            ..Scene::default()
        };
        let bvh = SceneBvh::build(&scene);

        assert_eq!(
            bvh.sphere_overlap(&scene, Vec3::new(0.0, 20.0, 0.0), 0.25),
            vec![2]
        );
        assert_eq!(
            bvh.sphere_overlap(&scene, Vec3::new(-2.0, 0.0, 0.0), 1.5),
            vec![0, 3]
        );
        assert!(bvh.sphere_overlap(&scene, Vec3::ZERO, -1.0).is_empty());
        assert!(
            bvh.sphere_overlap(&scene, Vec3::new(50.0, 50.0, 50.0), 1.0)
                .is_empty()
        );

        assert_eq!(
            bvh.aabb_overlap(&scene, Vec3::new(10.0, 0.0, 0.0), Vec3::new(10.0, 0.0, 0.0)),
            vec![1]
        );
        assert_eq!(
            bvh.aabb_overlap(
                &scene,
                Vec3::new(-5.0, -1.0, -1.0),
                Vec3::new(11.0, 1.0, 1.0)
            ),
            vec![0, 1, 3]
        );
        assert!(
            bvh.aabb_overlap(&scene, Vec3::splat(2.0), Vec3::splat(-2.0))
                .is_empty()
        );
    }

    #[test]
    fn axis_aligned_boundary_rays_are_watertight() {
        let mesh = box_mesh([2.0, 2.0, 2.0]);
        let bvh = MeshBvh::build(&mesh);

        for x in [-1.0_f32, 1.0] {
            for zero_x in [0.0_f32, -0.0] {
                let hit = bvh.raycast(
                    &mesh,
                    Vec3::new(x, 0.0, 5.0),
                    Vec3::new(zero_x, 0.0, -1.0),
                    f32::INFINITY,
                    false,
                );
                assert!(
                    hit.is_some(),
                    "boundary ray at x={x}, zero_x={zero_x:?} must not miss due to 0*inf NaN"
                );
            }
        }
    }

    #[test]
    fn coincident_degenerate_triangles_and_deep_stack_safety() {
        let mut vertices = Vec::new();
        let mut indices = Vec::new();
        for idx in 0_u32..64 {
            let base = idx * 3;
            vertices.push(Vertex {
                position: [-1.0, -1.0, 0.0],
                normal: [0.0, 0.0, 1.0],
                ..Vertex::default()
            });
            vertices.push(Vertex {
                position: [1.0, -1.0, 0.0],
                normal: [0.0, 0.0, 1.0],
                ..Vertex::default()
            });
            vertices.push(Vertex {
                position: [0.0, 1.0, 0.0],
                normal: [0.0, 0.0, 1.0],
                ..Vertex::default()
            });
            indices.extend_from_slice(&[base, base + 1, base + 2]);
        }
        let mesh = Geometry { vertices, indices };
        let bvh = MeshBvh::build(&mesh);
        assert_eq!(bvh.triangle_count(), 64);
        assert_eq!(bvh.node_count(), 1);
        let hit = bvh
            .raycast(&mesh, Vec3::new(0.0, 0.0, 3.0), Vec3::NEG_Z, 10.0, false)
            .expect("coincident leaf should still hit");
        assert_eq!(hit.triangle, 0);
        assert!((hit.distance - 3.0).abs() < 1e-5);
    }

    #[test]
    fn non_normalized_ray_dir_returns_true_world_distance() {
        let mesh = box_mesh([2.0, 2.0, 2.0]);
        let mesh_bvh = MeshBvh::build(&mesh);
        let hit_mesh = mesh_bvh
            .raycast(
                &mesh,
                Vec3::new(0.0, 0.0, 5.0),
                Vec3::new(0.0, 0.0, -5.0),
                4.5,
                false,
            )
            .expect("non-normalized dir should hit within true world max_t=4.5");
        assert!((hit_mesh.distance - 4.0).abs() < 1e-5);
        assert!(
            mesh_bvh
                .raycast(
                    &mesh,
                    Vec3::new(0.0, 0.0, 5.0),
                    Vec3::new(0.0, 0.0, -5.0),
                    3.5,
                    false
                )
                .is_none()
        );

        let scene = single_instance_scene(mesh, Mat4::IDENTITY, false);
        let scene_bvh = SceneBvh::build(&scene);
        let hit_scene = scene_bvh
            .raycast(
                &scene,
                Vec3::new(0.0, 0.0, 5.0),
                Vec3::new(0.0, 0.0, -5.0),
                4.5,
            )
            .expect("scene raycast should normalize dir");
        assert!((hit_scene.distance - 4.0).abs() < 1e-5);
    }

    #[test]
    fn serde_roundtrip_ray_hit() {
        let hit = RayHit {
            instance: 2,
            geometry: 1,
            triangle: 42,
            distance: 3.25,
            point: [1.0, 2.0, -0.5],
            normal: [0.0, 1.0, 0.0],
            barycentric: [0.25, 0.5],
            front_face: true,
        };
        let encoded = serde_json::to_string(&hit).expect("serialize RayHit");
        let decoded: RayHit = serde_json::from_str(&encoded).expect("deserialize RayHit");
        assert_eq!(decoded, hit);
    }

    #[test]
    fn brute_force_oracle_1000_random_rays_multi_instance() {
        let scene = multi_instance_oracle_scene();
        let bvh = SceneBvh::build(&scene);
        let mut rng = SplitMix64(0x5eed_cafe_b00c_1234);
        let mut hit_count = 0usize;

        for ray_idx in 0..1000 {
            let origin = Vec3::new(
                rng.range(-6.0, 6.0),
                rng.range(-4.0, 4.0),
                rng.range(-6.0, 6.0),
            );
            let target = Vec3::new(
                rng.range(-3.0, 3.0),
                rng.range(-2.0, 2.0),
                rng.range(-3.0, 3.0),
            );
            let dir = (target - origin).normalize();
            let max_t = if ray_idx % 4 == 0 {
                rng.range(1.5, 9.0)
            } else {
                f32::INFINITY
            };

            let got = bvh.raycast(&scene, origin, dir, max_t);
            let expected = brute_force_raycast(&scene, origin, dir, max_t);

            match (got, expected) {
                (None, None) => {}
                (Some(a), Some(b)) => {
                    hit_count += 1;
                    assert_eq!(a.instance, b.instance, "ray {ray_idx}: instance mismatch");
                    assert_eq!(a.geometry, b.geometry, "ray {ray_idx}: geometry mismatch");
                    assert_eq!(
                        a.front_face, b.front_face,
                        "ray {ray_idx}: front_face mismatch"
                    );
                    assert!(
                        (a.distance - b.distance).abs() < 1e-4,
                        "ray {ray_idx}: distance mismatch {} vs {}",
                        a.distance,
                        b.distance
                    );
                    assert!(
                        Vec3::from(a.point).distance(Vec3::from(b.point)) < 1e-3,
                        "ray {ray_idx}: point mismatch {:?} vs {:?}",
                        a.point,
                        b.point
                    );
                    assert!(
                        Vec3::from(a.normal).dot(Vec3::from(b.normal)) > 0.999,
                        "ray {ray_idx}: normal mismatch {:?} vs {:?}",
                        a.normal,
                        b.normal
                    );
                    let interior = a.barycentric[0] > 1e-4
                        && a.barycentric[1] > 1e-4
                        && a.barycentric[0] + a.barycentric[1] < 1.0 - 1e-4;
                    if interior {
                        assert_eq!(a.triangle, b.triangle, "ray {ray_idx}: triangle mismatch");
                    }
                }
                (got, expected) => {
                    panic!("ray {ray_idx}: hit mismatch bvh={got:?} vs brute_force={expected:?}");
                }
            }

            if ray_idx % 20 == 0 {
                let all = bvh.raycast_all(&scene, origin, dir, max_t);
                assert_eq!(
                    all.first().copied(),
                    got,
                    "ray {ray_idx}: raycast_all head mismatch"
                );
                for pair in all.windows(2) {
                    assert!(pair[0].distance <= pair[1].distance);
                }
            }
        }

        assert!(
            hit_count >= 250,
            "oracle test should hit geometry frequently, got only {hit_count} hits"
        );
    }

    #[test]
    fn raycast_batch_1000_rays_bit_exact_agreement_with_raycast() {
        let scene = multi_instance_oracle_scene();
        let bvh = SceneBvh::build(&scene);
        let mut rng = SplitMix64(0x1337_babe_cafe_9988);

        let ray_count = 1000usize;
        let mut rays_6n = Vec::with_capacity(ray_count * 6);
        for ray_idx in 0..ray_count {
            if ray_idx == 17 {
                // Degenerate zero direction must cleanly miss and zero output.
                rays_6n.extend_from_slice(&[0.0, 0.0, 5.0, 0.0, 0.0, 0.0]);
                continue;
            }
            if ray_idx == 42 {
                // Non-finite origin must cleanly miss and zero output.
                rays_6n.extend_from_slice(&[f32::NAN, 0.0, 5.0, 0.0, 0.0, -1.0]);
                continue;
            }
            let origin = Vec3::new(
                rng.range(-6.0, 6.0),
                rng.range(-4.0, 4.0),
                rng.range(-6.0, 6.0),
            );
            let target = Vec3::new(
                rng.range(-3.0, 3.0),
                rng.range(-2.0, 2.0),
                rng.range(-3.0, 3.0),
            );
            let dir = (target - origin).normalize() * rng.range(0.5, 2.5);
            rays_6n.extend_from_slice(&[origin.x, origin.y, origin.z, dir.x, dir.y, dir.z]);
        }

        for max_t in [10.0_f32, f32::INFINITY] {
            // Pre-fill with sentinel values to prove misses overwrite all 8 floats with 0.0.
            let mut out_8n = vec![999.0_f32; ray_count * 8];
            let batch_hits = bvh.raycast_batch(&scene, &rays_6n, max_t, &mut out_8n);
            let mut expected_hits = 0usize;

            for ray_idx in 0..ray_count {
                let r = &rays_6n[ray_idx * 6..ray_idx * 6 + 6];
                let o = &out_8n[ray_idx * 8..ray_idx * 8 + 8];
                let origin = Vec3::new(r[0], r[1], r[2]);
                let dir = Vec3::new(r[3], r[4], r[5]);
                let single = bvh.raycast(&scene, origin, dir, max_t);
                assert_eq!(
                    bvh.occluded(&scene, origin, dir, max_t),
                    single.is_some(),
                    "ray {ray_idx}: occluded parity mismatch at max_t={max_t}"
                );
                match single {
                    Some(hit) => {
                        expected_hits += 1;
                        assert_eq!(o[0].to_bits(), 1.0_f32.to_bits(), "ray {ray_idx}: hit_flag");
                        assert_eq!(
                            o[1].to_bits(),
                            hit.distance.to_bits(),
                            "ray {ray_idx}: distance bit mismatch"
                        );
                        assert_eq!(o[2].to_bits(), hit.point[0].to_bits());
                        assert_eq!(o[3].to_bits(), hit.point[1].to_bits());
                        assert_eq!(o[4].to_bits(), hit.point[2].to_bits());
                        assert_eq!(o[5].to_bits(), hit.normal[0].to_bits());
                        assert_eq!(o[6].to_bits(), hit.normal[1].to_bits());
                        assert_eq!(o[7].to_bits(), hit.normal[2].to_bits());
                    }
                    None => {
                        for (lane, &val) in o.iter().enumerate() {
                            assert_eq!(
                                val.to_bits(),
                                0.0_f32.to_bits(),
                                "ray {ray_idx} lane {lane}: miss must write 0.0"
                            );
                        }
                    }
                }
            }

            assert_eq!(batch_hits, expected_hits);
            assert!(
                batch_hits >= 250,
                "batch test should exercise frequent hits, got only {batch_hits}"
            );
        }
    }

    #[test]
    fn raycast_batch_edge_cases_empty_short_buffers_and_bad_max_t() {
        let empty_scene = Scene::default();
        let empty_bvh = SceneBvh::build(&empty_scene);
        let rays = [
            0.0_f32, 0.0, 5.0, 0.0, 0.0, -1.0, 1.0, 0.0, 5.0, 0.0, 0.0, -1.0,
        ];
        let mut out = [7.0_f32; 16];
        assert_eq!(
            empty_bvh.raycast_batch(&empty_scene, &rays, 100.0, &mut out),
            0
        );
        assert!(out.iter().all(|v| v.to_bits() == 0.0_f32.to_bits()));

        let scene = single_instance_scene(box_mesh([2.0, 2.0, 2.0]), Mat4::IDENTITY, false);
        let bvh = SceneBvh::build(&scene);
        out.fill(5.0);
        assert_eq!(bvh.raycast_batch(&scene, &rays, 0.0, &mut out), 0);
        assert!(out.iter().all(|v| v.to_bits() == 0.0_f32.to_bits()));
        out.fill(5.0);
        assert_eq!(bvh.raycast_batch(&scene, &rays, f32::NAN, &mut out), 0);
        assert!(out.iter().all(|v| v.to_bits() == 0.0_f32.to_bits()));

        // Short output buffer processes only complete output slots safely.
        let mut short_out = [0.0_f32; 10];
        assert_eq!(bvh.raycast_batch(&scene, &rays, 100.0, &mut short_out), 1);
        assert_eq!(short_out[0].to_bits(), 1.0_f32.to_bits());
        assert!((short_out[1] - 4.0).abs() < 1e-5);
        assert_eq!(short_out[8].to_bits(), 0.0_f32.to_bits());
        assert_eq!(short_out[9].to_bits(), 0.0_f32.to_bits());
    }
}
