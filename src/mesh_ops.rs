//! Pure-Rust mesh conditioning, spatial vertex welding, and manifold topology analysis.
//!
//! Operates directly on [`crate::Geometry`] with zero external dependencies and
//! zero GPU/browser coupling.

use std::cmp::Ordering;
use std::collections::{BinaryHeap, HashMap, HashSet};

use anyhow::{Result, bail, ensure};
use glam::{DVec2, DVec3, Vec3};
use serde::{Deserialize, Serialize};

use crate::{Geometry, Vertex};

/// Default spatial quantization tolerance used for welded edge adjacency checks.
const DEFAULT_MANIFOLD_EPS: f64 = 1e-5;
/// Squared double-triangle area threshold (`(2 * area)^2`) below which a triangle is degenerate.
const DEGEN_DOUBLE_AREA_SQ: f64 = 1e-24;
/// Cell-width multiplier (`2.5 * eps`) guaranteeing that every point within Euclidean
/// distance `eps` lies in the 8-cell octant neighborhood of its home cell.
const CELL_WIDTH_FACTOR: f64 = 2.5;
/// Maximum safe coordinate magnitude in cell units before clamping to `i64`.
const MAX_CELL_COORD: f64 = 9.0e15;
/// Maximum triangle count permitted by [`subdivide_mesh`].
const MAX_SUBDIV_TRIANGLES: usize = 500_000;
/// Minimum simplification ratio accepted by [`simplify_mesh`].
const MIN_SIMPLIFY_RATIO: f32 = 0.05;
/// Minimum dot product between old and new face normals allowed during QEM edge collapse.
const QEM_MIN_NORMAL_DOT: f64 = 0.1;
/// Weight multiplier applied to boundary constraint planes during QEM simplification.
const QEM_BOUNDARY_WEIGHT: f64 = 100.0;
/// Maximum number of triangles stored in a single SDF BVH leaf node.
const SDF_BVH_LEAF_SIZE: usize = 4;
/// Fixed traversal stack capacity for iterative SDF BVH distance queries.
const SDF_BVH_STACK_CAP: usize = 64;
/// Six right-handed Kuhn / Freudenthal tetrahedra decomposing a unit cube along the
/// `(0,0,0) -> (1,1,1)` main diagonal so all opposing cube faces share identical diagonals.
const MARCH_TETS: [[usize; 4]; 6] = [
    [0, 1, 3, 7],
    [0, 5, 1, 7],
    [0, 3, 2, 7],
    [0, 2, 6, 7],
    [0, 4, 5, 7],
    [0, 6, 4, 7],
];

/// Manifold topology and geometric summary for a [`Geometry`] mesh.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TopologyReport {
    pub vertices: usize,
    pub triangles: usize,
    pub edges: usize,
    pub boundary_edges: usize,
    pub non_manifold_edges: usize,
    pub degenerate_triangles: usize,
    pub watertight: bool,
    pub signed_volume: f32,
    pub bounds_min: [f32; 3],
    pub bounds_max: [f32; 3],
    pub centroid: [f32; 3],
}

#[inline]
#[allow(clippy::cast_possible_truncation)]
fn f64_to_f32(value: f64) -> f32 {
    value as f32
}

#[inline]
fn canonical_f32_bits(value: f32) -> u32 {
    (value + 0.0).to_bits()
}

#[inline]
fn position_is_finite(pos: [f32; 3]) -> bool {
    pos[0].is_finite() && pos[1].is_finite() && pos[2].is_finite()
}

#[inline]
fn vertex_dvec3(vertex: &Vertex) -> DVec3 {
    DVec3::new(
        f64::from(vertex.position[0]),
        f64::from(vertex.position[1]),
        f64::from(vertex.position[2]),
    )
}

/// Convert a coordinate to its spatial-hash cell index and nearest neighbor step (`-1` or `+1`).
#[inline]
#[allow(clippy::cast_possible_truncation)]
fn cell_coord(value: f64, inv_cell_width: f64) -> (i64, i64) {
    let scaled = (value * inv_cell_width).clamp(-MAX_CELL_COORD, MAX_CELL_COORD);
    let base_f = scaled.floor();
    let base = base_f as i64;
    let step = if scaled - base_f < 0.5 { -1 } else { 1 };
    (base, step)
}

/// Flat linked-list spatial hash that welds vertices within Euclidean distance `eps`
/// without grid-boundary seam misses and without per-cell `Vec` allocations.
struct SpatialWeld {
    inv_cell_width: f64,
    eps_sq: f64,
    heads: HashMap<(i64, i64, i64), u32>,
    next: Vec<u32>,
    reps: Vec<DVec3>,
}

impl SpatialWeld {
    fn with_capacity(eps: f64, capacity: usize) -> Self {
        let cell_width = eps * CELL_WIDTH_FACTOR;
        Self {
            inv_cell_width: 1.0 / cell_width,
            eps_sq: eps * eps,
            heads: HashMap::with_capacity(capacity),
            next: Vec::with_capacity(capacity),
            reps: Vec::with_capacity(capacity),
        }
    }

    fn find_in_cell(&self, key: (i64, i64, i64), pos: DVec3) -> Option<u32> {
        let mut cursor = self.heads.get(&key).copied().unwrap_or(u32::MAX);
        while cursor != u32::MAX {
            let idx = cursor as usize;
            if self.reps[idx].distance_squared(pos) <= self.eps_sq {
                return Some(cursor);
            }
            cursor = self.next[idx];
        }
        None
    }

    fn intern(&mut self, pos: DVec3) -> u32 {
        if !pos.is_finite() {
            let id = u32::try_from(self.reps.len()).unwrap_or(u32::MAX - 1);
            self.reps.push(pos);
            self.next.push(u32::MAX);
            return id;
        }
        let (cx, dx) = cell_coord(pos.x, self.inv_cell_width);
        let (cy, dy) = cell_coord(pos.y, self.inv_cell_width);
        let (cz, dz) = cell_coord(pos.z, self.inv_cell_width);

        let home = (cx, cy, cz);
        if let Some(id) = self.find_in_cell(home, pos) {
            return id;
        }

        let neighbors = [
            (cx + dx, cy, cz),
            (cx, cy + dy, cz),
            (cx, cy, cz + dz),
            (cx + dx, cy + dy, cz),
            (cx + dx, cy, cz + dz),
            (cx, cy + dy, cz + dz),
            (cx + dx, cy + dy, cz + dz),
        ];
        for cell in neighbors {
            if let Some(id) = self.find_in_cell(cell, pos) {
                return id;
            }
        }

        let id = u32::try_from(self.reps.len()).unwrap_or(u32::MAX - 1);
        self.reps.push(pos);
        let prev = self.heads.insert(home, id).unwrap_or(u32::MAX);
        self.next.push(prev);
        id
    }
}

fn finite_aabb_f64(vertices: &[Vertex]) -> Option<(DVec3, DVec3)> {
    let mut min = DVec3::splat(f64::INFINITY);
    let mut max = DVec3::splat(f64::NEG_INFINITY);
    let mut any = false;
    for v in vertices {
        if position_is_finite(v.position) {
            let p = vertex_dvec3(v);
            min = min.min(p);
            max = max.max(p);
            any = true;
        }
    }
    any.then_some((min, max))
}

fn build_position_remap(vertices: &[Vertex], eps: f64) -> (Vec<u32>, usize) {
    let mut remap = Vec::with_capacity(vertices.len());
    if eps <= 0.0 {
        let mut exact: HashMap<[u32; 3], u32> = HashMap::with_capacity(vertices.len());
        let mut next_id = 0_u32;
        for v in vertices {
            if position_is_finite(v.position) {
                let key = [
                    canonical_f32_bits(v.position[0]),
                    canonical_f32_bits(v.position[1]),
                    canonical_f32_bits(v.position[2]),
                ];
                let id = *exact.entry(key).or_insert_with(|| {
                    let current = next_id;
                    next_id = next_id.saturating_add(1);
                    current
                });
                remap.push(id);
            } else {
                let current = next_id;
                next_id = next_id.saturating_add(1);
                remap.push(current);
            }
        }
        return (remap, next_id as usize);
    }

    let mut spatial = SpatialWeld::with_capacity(eps, vertices.len());
    for v in vertices {
        remap.push(spatial.intern(vertex_dvec3(v)));
    }
    (remap, spatial.reps.len())
}

#[inline]
fn undirected_edge(a: u32, b: u32) -> (u32, u32) {
    if a < b { (a, b) } else { (b, a) }
}

struct TopologyAccum {
    edge_counts: HashMap<(u32, u32), u32>,
    degenerate_triangles: usize,
    vol6: f64,
    area2_sum: f64,
    weighted_centroid: DVec3,
}

fn accumulate_topology(mesh: &Geometry, welded_ids: &[u32], volume_origin: DVec3) -> TopologyAccum {
    let vertex_count = mesh.vertices.len();
    let triangle_count = mesh.indices.len() / 3;
    let mut accum = TopologyAccum {
        edge_counts: HashMap::with_capacity(triangle_count.saturating_mul(3) / 2),
        degenerate_triangles: 0,
        vol6: 0.0,
        area2_sum: 0.0,
        weighted_centroid: DVec3::ZERO,
    };

    for tri in mesh.indices.chunks_exact(3) {
        let (i0, i1, i2) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
        if i0 >= vertex_count || i1 >= vertex_count || i2 >= vertex_count {
            accum.degenerate_triangles += 1;
            continue;
        }
        let v0 = &mesh.vertices[i0];
        let v1 = &mesh.vertices[i1];
        let v2 = &mesh.vertices[i2];
        if !position_is_finite(v0.position)
            || !position_is_finite(v1.position)
            || !position_is_finite(v2.position)
        {
            accum.degenerate_triangles += 1;
            continue;
        }

        let w0 = welded_ids[i0];
        let w1 = welded_ids[i1];
        let w2 = welded_ids[i2];
        let p0 = vertex_dvec3(v0);
        let p1 = vertex_dvec3(v1);
        let p2 = vertex_dvec3(v2);

        let cross = (p1 - p0).cross(p2 - p0);
        let area2_sq = cross.length_squared();
        if w0 == w1
            || w1 == w2
            || w2 == w0
            || !area2_sq.is_finite()
            || area2_sq <= DEGEN_DOUBLE_AREA_SQ
        {
            accum.degenerate_triangles += 1;
            continue;
        }

        *accum
            .edge_counts
            .entry(undirected_edge(w0, w1))
            .or_insert(0) += 1;
        *accum
            .edge_counts
            .entry(undirected_edge(w1, w2))
            .or_insert(0) += 1;
        *accum
            .edge_counts
            .entry(undirected_edge(w2, w0))
            .or_insert(0) += 1;

        let q0 = p0 - volume_origin;
        let q1 = p1 - volume_origin;
        let q2 = p2 - volume_origin;
        accum.vol6 += q0.dot(q1.cross(q2));

        let area2 = area2_sq.sqrt();
        accum.area2_sum += area2;
        accum.weighted_centroid += (p0 + p1 + p2) * (area2 / 3.0);
    }

    accum
}

/// Analyze manifold topology, watertightness, signed volume, bounds, and centroid of `mesh`.
///
/// Uses spatial position welding (at `1e-5`, scaled up slightly for very large meshes)
/// to compute edge adjacency so split hard-edge and UV seams still report watertightness
/// accurately.
#[must_use]
pub fn check_manifold(mesh: &Geometry) -> TopologyReport {
    let vertex_count = mesh.vertices.len();
    let triangle_count = mesh.indices.len() / 3;

    let Some((min_d, max_d)) = finite_aabb_f64(&mesh.vertices) else {
        return TopologyReport {
            vertices: vertex_count,
            triangles: triangle_count,
            edges: 0,
            boundary_edges: 0,
            non_manifold_edges: 0,
            degenerate_triangles: triangle_count,
            watertight: false,
            signed_volume: 0.0,
            bounds_min: [0.0; 3],
            bounds_max: [0.0; 3],
            centroid: [0.0; 3],
        };
    };

    let extent = max_d - min_d;
    let max_extent = extent.x.max(extent.y).max(extent.z);
    let weld_eps = DEFAULT_MANIFOLD_EPS.max(max_extent * 1e-6);
    let (welded_ids, _) = build_position_remap(&mesh.vertices, weld_eps);
    let volume_origin = (min_d + max_d) * 0.5;
    let accum = accumulate_topology(mesh, &welded_ids, volume_origin);

    let edges = accum.edge_counts.len();
    let mut boundary_edges = 0_usize;
    let mut non_manifold_edges = 0_usize;
    for &count in accum.edge_counts.values() {
        if count == 1 {
            boundary_edges += 1;
        } else if count > 2 {
            non_manifold_edges += 1;
        }
    }

    let valid_triangles = triangle_count.saturating_sub(accum.degenerate_triangles);
    let watertight = boundary_edges == 0 && non_manifold_edges == 0 && valid_triangles > 0;
    let centroid_d = if accum.area2_sum > 0.0 {
        accum.weighted_centroid / accum.area2_sum
    } else {
        volume_origin
    };

    TopologyReport {
        vertices: vertex_count,
        triangles: triangle_count,
        edges,
        boundary_edges,
        non_manifold_edges,
        degenerate_triangles: accum.degenerate_triangles,
        watertight,
        signed_volume: f64_to_f32(accum.vol6 / 6.0),
        bounds_min: [
            f64_to_f32(min_d.x),
            f64_to_f32(min_d.y),
            f64_to_f32(min_d.z),
        ],
        bounds_max: [
            f64_to_f32(max_d.x),
            f64_to_f32(max_d.y),
            f64_to_f32(max_d.z),
        ],
        centroid: [
            f64_to_f32(centroid_d.x),
            f64_to_f32(centroid_d.y),
            f64_to_f32(centroid_d.z),
        ],
    }
}

struct ClusterAccum {
    position: DVec3,
    normal: DVec3,
    fallback_normal: Vec3,
    uv: [f64; 2],
    color: [f64; 4],
    count: u32,
}

impl ClusterAccum {
    fn new(v: &Vertex) -> Self {
        Self {
            position: vertex_dvec3(v),
            normal: DVec3::new(
                f64::from(v.normal[0]),
                f64::from(v.normal[1]),
                f64::from(v.normal[2]),
            ),
            fallback_normal: Vec3::from_array(v.normal),
            uv: [f64::from(v.uv[0]), f64::from(v.uv[1])],
            color: [
                f64::from(v.color[0]),
                f64::from(v.color[1]),
                f64::from(v.color[2]),
                f64::from(v.color[3]),
            ],
            count: 1,
        }
    }

    fn add(&mut self, v: &Vertex) {
        self.position += vertex_dvec3(v);
        self.normal += DVec3::new(
            f64::from(v.normal[0]),
            f64::from(v.normal[1]),
            f64::from(v.normal[2]),
        );
        self.uv[0] += f64::from(v.uv[0]);
        self.uv[1] += f64::from(v.uv[1]);
        for (acc, &chan) in self.color.iter_mut().zip(&v.color) {
            *acc += f64::from(chan);
        }
        self.count = self.count.saturating_add(1);
    }

    fn finalize(self) -> Vertex {
        let inv = 1.0 / f64::from(self.count.max(1));
        let pos = self.position * inv;
        let normal = if self.normal.is_finite() && self.normal.length_squared() > 1e-24 {
            self.normal.normalize().as_vec3()
        } else if self.fallback_normal.is_finite() && self.fallback_normal.length_squared() > 1e-12
        {
            self.fallback_normal.normalize()
        } else {
            Vec3::Y
        };
        Vertex {
            position: [f64_to_f32(pos.x), f64_to_f32(pos.y), f64_to_f32(pos.z)],
            normal: normal.to_array(),
            uv: [f64_to_f32(self.uv[0] * inv), f64_to_f32(self.uv[1] * inv)],
            color: [
                f64_to_f32(self.color[0] * inv),
                f64_to_f32(self.color[1] * inv),
                f64_to_f32(self.color[2] * inv),
                f64_to_f32(self.color[3] * inv),
            ],
        }
    }
}

/// Weld coincident vertices within distance `eps`, remap triangle indices, and drop
/// degenerate triangles.
#[must_use]
pub fn weld(mesh: &Geometry, eps: f32) -> Geometry {
    if mesh.vertices.is_empty() {
        return Geometry::default();
    }

    let eps_d = if eps.is_finite() && eps > 0.0 {
        f64::from(eps)
    } else {
        0.0
    };
    let (remap, cluster_count) = build_position_remap(&mesh.vertices, eps_d);
    let mut clusters: Vec<Option<ClusterAccum>> = (0..cluster_count).map(|_| None).collect();

    for (v, &cid) in mesh.vertices.iter().zip(&remap) {
        let slot = &mut clusters[cid as usize];
        match slot {
            Some(acc) => acc.add(v),
            None => *slot = Some(ClusterAccum::new(v)),
        }
    }

    let cluster_verts: Vec<Vertex> = clusters
        .into_iter()
        .map(|slot| slot.map_or_else(Vertex::default, ClusterAccum::finalize))
        .collect();

    if mesh.indices.is_empty() {
        return Geometry {
            vertices: cluster_verts,
            indices: Vec::new(),
        };
    }

    let mut raw_indices = Vec::with_capacity(mesh.indices.len());
    for tri in mesh.indices.chunks_exact(3) {
        let (i0, i1, i2) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
        if i0 >= mesh.vertices.len() || i1 >= mesh.vertices.len() || i2 >= mesh.vertices.len() {
            continue;
        }
        let a = remap[i0];
        let b = remap[i1];
        let c = remap[i2];
        if a == b || b == c || c == a {
            continue;
        }
        let p0 = vertex_dvec3(&cluster_verts[a as usize]);
        let p1 = vertex_dvec3(&cluster_verts[b as usize]);
        let p2 = vertex_dvec3(&cluster_verts[c as usize]);
        let area2_sq = (p1 - p0).cross(p2 - p0).length_squared();
        if !area2_sq.is_finite() || area2_sq <= DEGEN_DOUBLE_AREA_SQ {
            continue;
        }
        raw_indices.extend([a, b, c]);
    }

    // Compact vertices so dropped degenerate triangles do not leave unreferenced vertices.
    let mut compact_map = vec![u32::MAX; cluster_verts.len()];
    let mut vertices = Vec::with_capacity(cluster_verts.len());
    let mut indices = Vec::with_capacity(raw_indices.len());
    for old_idx in raw_indices {
        let slot = &mut compact_map[old_idx as usize];
        let new_idx = if *slot == u32::MAX {
            let assigned = u32::try_from(vertices.len()).unwrap_or(u32::MAX);
            *slot = assigned;
            vertices.push(cluster_verts[old_idx as usize]);
            assigned
        } else {
            *slot
        };
        indices.push(new_idx);
    }

    Geometry { vertices, indices }
}

/// Recompute area-weighted smooth vertex normals from triangle face cross products.
#[must_use]
pub fn recompute_normals(mesh: &Geometry) -> Geometry {
    let mut out = mesh.clone();
    let count = out.vertices.len();
    if count == 0 {
        return out;
    }

    let mut accum = vec![DVec3::ZERO; count];
    for tri in out.indices.chunks_exact(3) {
        let (i0, i1, i2) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
        if i0 >= count || i1 >= count || i2 >= count {
            continue;
        }
        let p0 = vertex_dvec3(&out.vertices[i0]);
        let p1 = vertex_dvec3(&out.vertices[i1]);
        let p2 = vertex_dvec3(&out.vertices[i2]);
        let area_normal = (p1 - p0).cross(p2 - p0);
        if area_normal.is_finite() {
            accum[i0] += area_normal;
            accum[i1] += area_normal;
            accum[i2] += area_normal;
        }
    }

    for (v, n_sum) in out.vertices.iter_mut().zip(accum) {
        if n_sum.is_finite() && n_sum.length_squared() > 1e-30 {
            v.normal = n_sum.normalize().as_vec3().to_array();
        } else {
            let prev = Vec3::from_array(v.normal);
            if prev.is_finite() && prev.length_squared() > 1e-12 {
                v.normal = prev.normalize().to_array();
            } else {
                v.normal = Vec3::Y.to_array();
            }
        }
    }

    out
}

/// Translate `mesh` so its AABB center sits at the origin `[0.0, 0.0, 0.0]`.
#[must_use]
pub fn center_mesh(mesh: &Geometry) -> Geometry {
    let mut out = mesh.clone();
    let Some((min_d, max_d)) = finite_aabb_f64(&out.vertices) else {
        return out;
    };
    let center = (min_d + max_d) * 0.5;
    for v in &mut out.vertices {
        if position_is_finite(v.position) {
            v.position = [
                f64_to_f32(f64::from(v.position[0]) - center.x),
                f64_to_f32(f64::from(v.position[1]) - center.y),
                f64_to_f32(f64::from(v.position[2]) - center.z),
            ];
        }
    }
    out
}

/// Shift `mesh` along `+Y` / `-Y` using `f64` subtraction so its minimum Y equals `0.0`
/// within `1e-12` precision.
#[must_use]
pub fn align_y0_mesh(mesh: &Geometry) -> Geometry {
    let mut out = mesh.clone();
    let Some((min_d, _)) = finite_aabb_f64(&out.vertices) else {
        return out;
    };
    let min_y = min_d.y;
    for v in &mut out.vertices {
        if v.position[1].is_finite() {
            let shifted = f64::from(v.position[1]) - min_y;
            v.position[1] = if shifted.abs() <= 1e-12 {
                0.0
            } else {
                f64_to_f32(shifted)
            };
        }
    }
    out
}

/// Uniformly scale `mesh` so its maximum AABB extent equals `target_extent`.
#[must_use]
pub fn normalize_scale_mesh(mesh: &Geometry, target_extent: f32) -> Geometry {
    let mut out = mesh.clone();
    if !target_extent.is_finite() || target_extent <= 0.0 {
        return out;
    }
    let Some((min_d, max_d)) = finite_aabb_f64(&out.vertices) else {
        return out;
    };
    let extent = max_d - min_d;
    let max_extent = extent.x.max(extent.y).max(extent.z);
    if !max_extent.is_finite() || max_extent <= 1e-12 {
        return out;
    }
    let scale = f64::from(target_extent) / max_extent;
    for v in &mut out.vertices {
        if position_is_finite(v.position) {
            v.position = [
                f64_to_f32(f64::from(v.position[0]) * scale),
                f64_to_f32(f64::from(v.position[1]) * scale),
                f64_to_f32(f64::from(v.position[2]) * scale),
            ];
        }
    }
    out
}

#[inline]
#[allow(clippy::cast_precision_loss)]
fn usize_to_f64(value: usize) -> f64 {
    value as f64
}

#[inline]
#[allow(clippy::cast_possible_truncation)]
fn f64_to_isize(value: f64) -> isize {
    value as isize
}

#[inline]
#[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
fn f64_to_usize_nonneg(value: f64) -> usize {
    value.max(0.0) as usize
}

#[inline]
fn usize_to_u32(value: usize) -> u32 {
    u32::try_from(value).unwrap_or(u32::MAX)
}

fn adaptive_weld_eps(geom: &Geometry) -> f64 {
    if let Some((min_d, max_d)) = finite_aabb_f64(&geom.vertices) {
        let ext = max_d - min_d;
        let max_ext = ext.x.max(ext.y).max(ext.z);
        DEFAULT_MANIFOLD_EPS.max(max_ext * 1e-6)
    } else {
        DEFAULT_MANIFOLD_EPS
    }
}

fn validate_mesh_input(geom: &Geometry, op_name: &str) -> Result<()> {
    ensure!(
        !geom.vertices.is_empty() && geom.indices.len() >= 3,
        "{op_name} requires at least one triangle"
    );
    ensure!(
        geom.indices.len().is_multiple_of(3),
        "{op_name} index buffer length must be a multiple of 3"
    );
    let vcount = geom.vertices.len();
    ensure!(
        geom.vertices.iter().all(|v| position_is_finite(v.position)),
        "{op_name} received non-finite vertex positions"
    );
    ensure!(
        geom.indices.iter().all(|&idx| (idx as usize) < vcount),
        "{op_name} received out-of-bounds triangle index"
    );
    Ok(())
}

/// Symmetric 4x4 error quadric stored in upper-triangular form:
/// `[a00, a01, a02, a03, a11, a12, a13, a22, a23, a33]`.
#[derive(Clone, Copy, Debug, Default)]
struct SymQuadric([f64; 10]);

impl SymQuadric {
    fn from_plane(normal: DVec3, point: DVec3, weight: f64) -> Self {
        let offset = -normal.dot(point);
        let (nx, ny, nz) = (normal.x, normal.y, normal.z);
        Self([
            weight * nx * nx,
            weight * nx * ny,
            weight * nx * nz,
            weight * nx * offset,
            weight * ny * ny,
            weight * ny * nz,
            weight * ny * offset,
            weight * nz * nz,
            weight * nz * offset,
            weight * offset * offset,
        ])
    }

    fn add(&self, other: &Self) -> Self {
        let mut out = [0.0; 10];
        for ((dst, &lhs), &rhs) in out.iter_mut().zip(&self.0).zip(&other.0) {
            *dst = lhs + rhs;
        }
        Self(out)
    }

    fn evaluate(&self, pos: DVec3) -> f64 {
        let q = &self.0;
        let (px, py, pz) = (pos.x, pos.y, pos.z);
        q[0] * px * px
            + 2.0 * q[1] * px * py
            + 2.0 * q[2] * px * pz
            + 2.0 * q[3] * px
            + q[4] * py * py
            + 2.0 * q[5] * py * pz
            + 2.0 * q[6] * py
            + q[7] * pz * pz
            + 2.0 * q[8] * pz
            + q[9]
    }

    fn solve_optimal(&self) -> Option<DVec3> {
        let q = &self.0;
        let c00 = q[4] * q[7] - q[5] * q[5];
        let c01 = q[2] * q[5] - q[1] * q[7];
        let c02 = q[1] * q[5] - q[2] * q[4];
        let c11 = q[0] * q[7] - q[2] * q[2];
        let c12 = q[1] * q[2] - q[0] * q[5];
        let c22 = q[0] * q[4] - q[1] * q[1];
        let det = q[0] * c00 + q[1] * c01 + q[2] * c02;
        let scale = q[0].abs().max(q[4].abs()).max(q[7].abs());
        if scale <= 1e-18 || det.abs() <= 1e-12 * scale * scale * scale {
            return None;
        }
        let inv_det = -1.0 / det;
        let sol = DVec3::new(
            (c00 * q[3] + c01 * q[6] + c02 * q[8]) * inv_det,
            (c01 * q[3] + c11 * q[6] + c12 * q[8]) * inv_det,
            (c02 * q[3] + c12 * q[6] + c22 * q[8]) * inv_det,
        );
        sol.is_finite().then_some(sol)
    }

    fn best_on_segment(&self, p0: DVec3, p1: DVec3) -> (DVec3, f64, f64) {
        let mid = (p0 + p1) * 0.5;
        let mut best_pos = p0;
        let mut best_t = 0.0;
        let mut best_err = self.evaluate(p0).max(0.0);

        for (cand_pos, cand_t) in [(p1, 1.0), (mid, 0.5)] {
            let err = self.evaluate(cand_pos).max(0.0);
            if err < best_err {
                best_pos = cand_pos;
                best_t = cand_t;
                best_err = err;
            }
        }

        let dir = p1 - p0;
        let q = &self.0;
        let ad_x = q[0] * dir.x + q[1] * dir.y + q[2] * dir.z;
        let ad_y = q[1] * dir.x + q[4] * dir.y + q[5] * dir.z;
        let ad_z = q[2] * dir.x + q[5] * dir.y + q[7] * dir.z;
        let quad_c2 = dir.x * ad_x + dir.y * ad_y + dir.z * ad_z;
        if quad_c2 > 1e-18 {
            let g0_x = q[0] * p0.x + q[1] * p0.y + q[2] * p0.z + q[3];
            let g0_y = q[1] * p0.x + q[4] * p0.y + q[5] * p0.z + q[6];
            let g0_z = q[2] * p0.x + q[5] * p0.y + q[7] * p0.z + q[8];
            let quad_c1 = dir.x * g0_x + dir.y * g0_y + dir.z * g0_z;
            let t_opt = (-quad_c1 / quad_c2).clamp(0.0, 1.0);
            let p_opt = p0 + dir * t_opt;
            let err = self.evaluate(p_opt).max(0.0);
            if err < best_err {
                best_pos = p_opt;
                best_t = t_opt;
                best_err = err;
            }
        }

        (best_pos, best_t, best_err)
    }
}

fn optimal_collapse_point(
    quadric: &SymQuadric,
    p0: DVec3,
    p1: DVec3,
    b0: bool,
    b1: bool,
) -> (DVec3, f64, f64) {
    if b0 && !b1 {
        return (p0, 0.0, quadric.evaluate(p0).max(0.0));
    }
    if !b0 && b1 {
        return (p1, 1.0, quadric.evaluate(p1).max(0.0));
    }
    let (mut best_pos, mut best_t, mut best_err) = quadric.best_on_segment(p0, p1);
    if !b0
        && !b1
        && let Some(opt) = quadric.solve_optimal()
    {
        let mid = (p0 + p1) * 0.5;
        let dir = p1 - p0;
        let len_sq = dir.length_squared();
        if opt.distance_squared(mid) <= 4.0 * len_sq.max(1e-12) {
            let opt_err = quadric.evaluate(opt).max(0.0);
            if opt_err < best_err {
                best_pos = opt;
                best_t = if len_sq > 1e-24 {
                    ((opt - p0).dot(dir) / len_sq).clamp(0.0, 1.0)
                } else {
                    0.5
                };
                best_err = opt_err;
            }
        }
    }
    (best_pos, best_t, best_err)
}

struct QemVertex {
    pos: DVec3,
    uv: [f64; 2],
    color: [f64; 4],
    quadric: SymQuadric,
    version: u32,
    alive: bool,
    boundary: bool,
    faces: Vec<usize>,
}

struct QemFace {
    verts: [u32; 3],
    alive: bool,
}

#[derive(Clone, Copy, Debug)]
struct CollapseCandidate {
    cost: f64,
    u: u32,
    v: u32,
    ver_u: u32,
    ver_v: u32,
    pos: DVec3,
    t: f64,
}

impl PartialEq for CollapseCandidate {
    fn eq(&self, other: &Self) -> bool {
        self.cost.total_cmp(&other.cost) == Ordering::Equal
            && self.u == other.u
            && self.v == other.v
    }
}

impl Eq for CollapseCandidate {}

impl PartialOrd for CollapseCandidate {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for CollapseCandidate {
    fn cmp(&self, other: &Self) -> Ordering {
        // Reverse ordering so BinaryHeap pops the smallest cost first.
        other
            .cost
            .total_cmp(&self.cost)
            .then_with(|| other.u.cmp(&self.u))
            .then_with(|| other.v.cmp(&self.v))
    }
}

struct QemMesh {
    verts: Vec<QemVertex>,
    faces: Vec<QemFace>,
    active_tris: usize,
    is_closed: bool,
}

impl QemMesh {
    fn from_welded(mesh: &Geometry) -> Self {
        let mut verts: Vec<QemVertex> = mesh
            .vertices
            .iter()
            .map(|v| QemVertex {
                pos: vertex_dvec3(v),
                uv: [f64::from(v.uv[0]), f64::from(v.uv[1])],
                color: [
                    f64::from(v.color[0]),
                    f64::from(v.color[1]),
                    f64::from(v.color[2]),
                    f64::from(v.color[3]),
                ],
                quadric: SymQuadric::default(),
                version: 0,
                alive: true,
                boundary: false,
                faces: Vec::new(),
            })
            .collect();

        let tri_count = mesh.indices.len() / 3;
        let mut faces = Vec::with_capacity(tri_count);
        let mut edge_faces: HashMap<(u32, u32), (u32, usize)> =
            HashMap::with_capacity(tri_count.saturating_mul(3) / 2);

        for tri in mesh.indices.chunks_exact(3) {
            let (i0, i1, i2) = (tri[0], tri[1], tri[2]);
            let p0 = verts[i0 as usize].pos;
            let p1 = verts[i1 as usize].pos;
            let p2 = verts[i2 as usize].pos;
            let cross = (p1 - p0).cross(p2 - p0);
            let area2 = cross.length();
            if !area2.is_finite() || area2 <= 1e-12 {
                continue;
            }
            let face_idx = faces.len();
            faces.push(QemFace {
                verts: [i0, i1, i2],
                alive: true,
            });
            let normal = cross / area2;
            let face_q = SymQuadric::from_plane(normal, p0, (0.5 * area2).max(1e-12));
            for vid in [i0, i1, i2] {
                let vert = &mut verts[vid as usize];
                vert.quadric = vert.quadric.add(&face_q);
                vert.faces.push(face_idx);
            }
            for (ea, eb) in [(i0, i1), (i1, i2), (i2, i0)] {
                let entry = edge_faces
                    .entry(undirected_edge(ea, eb))
                    .or_insert((0, face_idx));
                entry.0 = entry.0.saturating_add(1);
            }
        }

        let active_tris = faces.len();
        let mut qem = Self {
            verts,
            faces,
            active_tris,
            is_closed: active_tris > 0,
        };
        qem.apply_boundary_quadrics(&edge_faces);
        qem
    }

    fn apply_boundary_quadrics(&mut self, edge_faces: &HashMap<(u32, u32), (u32, usize)>) {
        for (&(ea, eb), &(count, face_idx)) in edge_faces {
            if count == 1 {
                self.is_closed = false;
                self.verts[ea as usize].boundary = true;
                self.verts[eb as usize].boundary = true;
                let fv = self.faces[face_idx].verts;
                let p0 = self.verts[fv[0] as usize].pos;
                let p1 = self.verts[fv[1] as usize].pos;
                let p2 = self.verts[fv[2] as usize].pos;
                let cross = (p1 - p0).cross(p2 - p0);
                let area2 = cross.length();
                if area2 > 1e-12 {
                    let face_n = cross / area2;
                    let pa = self.verts[ea as usize].pos;
                    let pb = self.verts[eb as usize].pos;
                    let edge_dir = (pb - pa).normalize_or_zero();
                    let perp = edge_dir.cross(face_n);
                    if perp.length_squared() > 1e-18 {
                        let bq = SymQuadric::from_plane(
                            perp.normalize(),
                            pa,
                            QEM_BOUNDARY_WEIGHT * (0.5 * area2).max(1e-6),
                        );
                        self.verts[ea as usize].quadric = self.verts[ea as usize].quadric.add(&bq);
                        self.verts[eb as usize].quadric = self.verts[eb as usize].quadric.add(&bq);
                    }
                }
            } else if count != 2 {
                self.is_closed = false;
            }
        }
    }

    fn make_candidate(&self, vert_a: u32, vert_b: u32) -> CollapseCandidate {
        let (u, v) = undirected_edge(vert_a, vert_b);
        let vu = &self.verts[u as usize];
        let vv = &self.verts[v as usize];
        let q_sum = vu.quadric.add(&vv.quadric);
        let (pos, interp, cost) =
            optimal_collapse_point(&q_sum, vu.pos, vv.pos, vu.boundary, vv.boundary);
        CollapseCandidate {
            cost,
            u,
            v,
            ver_u: vu.version,
            ver_v: vv.version,
            pos,
            t: interp,
        }
    }

    fn collect_neighbors(&self, vid: u32) -> Vec<u32> {
        let mut out = Vec::new();
        for &fidx in &self.verts[vid as usize].faces {
            if !self.faces[fidx].alive {
                continue;
            }
            for other in self.faces[fidx].verts {
                if other != vid && !out.contains(&other) {
                    out.push(other);
                }
            }
        }
        out
    }

    fn check_link_condition(&self, u: u32, v: u32, shared: &[usize]) -> Option<Vec<u32>> {
        let mut opps = Vec::with_capacity(shared.len());
        for &sf in shared {
            let opp = self.faces[sf]
                .verts
                .into_iter()
                .find(|&w| w != u && w != v)?;
            if opps.contains(&opp) {
                return None;
            }
            opps.push(opp);
        }
        let u_nbs = self.collect_neighbors(u);
        let v_nbs = self.collect_neighbors(v);
        let mut common_count = 0_usize;
        for &nb in &u_nbs {
            if v_nbs.contains(&nb) {
                if !opps.contains(&nb) {
                    return None;
                }
                common_count += 1;
            }
        }
        (common_count == opps.len()).then_some(opps)
    }

    fn try_collapse(&mut self, cand: CollapseCandidate) -> Option<Vec<u32>> {
        let (u, v) = (cand.u, cand.v);
        if u == v {
            return None;
        }
        let vu = &self.verts[u as usize];
        let vv = &self.verts[v as usize];
        if !vu.alive || !vv.alive || vu.version != cand.ver_u || vv.version != cand.ver_v {
            return None;
        }
        let both_boundary = vu.boundary && vv.boundary;

        let mut shared = Vec::new();
        let mut u_only = Vec::new();
        for &fidx in &self.verts[u as usize].faces {
            if !self.faces[fidx].alive {
                continue;
            }
            if self.faces[fidx].verts.contains(&v) {
                shared.push(fidx);
            } else {
                u_only.push(fidx);
            }
        }
        if shared.is_empty() || shared.len() > 2 || (both_boundary && shared.len() != 1) {
            return None;
        }

        let mut v_only = Vec::new();
        for &fidx in &self.verts[v as usize].faces {
            if self.faces[fidx].alive && !self.faces[fidx].verts.contains(&u) {
                v_only.push(fidx);
            }
        }

        let opps = self.check_link_condition(u, v, &shared)?;
        if !self.check_no_duplicate_or_flip(u, v, &u_only, &v_only, cand.pos) {
            return None;
        }

        self.commit_collapse(cand, &shared, &v_only, &opps);
        Some(self.collect_neighbors(u))
    }

    fn check_no_duplicate_or_flip(
        &self,
        u: u32,
        v: u32,
        u_only: &[usize],
        v_only: &[usize],
        new_pos: DVec3,
    ) -> bool {
        for &uf in u_only {
            let (ua, ub) = opposite_pair(self.faces[uf].verts, u);
            let u_edge = undirected_edge(ua, ub);
            for &vf in v_only {
                let (va, vb) = opposite_pair(self.faces[vf].verts, v);
                if u_edge == undirected_edge(va, vb) {
                    return false;
                }
            }
        }
        for &fidx in u_only.iter().chain(v_only) {
            let fv = self.faces[fidx].verts;
            let p0 = self.verts[fv[0] as usize].pos;
            let p1 = self.verts[fv[1] as usize].pos;
            let p2 = self.verts[fv[2] as usize].pos;
            let old_n = (p1 - p0).cross(p2 - p0);
            let q0 = if fv[0] == u || fv[0] == v {
                new_pos
            } else {
                p0
            };
            let q1 = if fv[1] == u || fv[1] == v {
                new_pos
            } else {
                p1
            };
            let q2 = if fv[2] == u || fv[2] == v {
                new_pos
            } else {
                p2
            };
            let new_n = (q1 - q0).cross(q2 - q0);
            if !new_n.is_finite() || new_n.length_squared() <= 1e-14 {
                return false;
            }
            if old_n.length_squared() > DEGEN_DOUBLE_AREA_SQ
                && old_n.normalize().dot(new_n.normalize()) <= QEM_MIN_NORMAL_DOT
            {
                return false;
            }
        }
        true
    }

    fn commit_collapse(
        &mut self,
        cand: CollapseCandidate,
        shared: &[usize],
        v_only: &[usize],
        opps: &[u32],
    ) {
        let (u, v, t) = (cand.u, cand.v, cand.t);
        let one_minus_t = 1.0 - t;
        let vv_uv = self.verts[v as usize].uv;
        let vv_color = self.verts[v as usize].color;
        let vv_quadric = self.verts[v as usize].quadric;
        let vv_bound = self.verts[v as usize].boundary;

        let vu = &mut self.verts[u as usize];
        vu.pos = cand.pos;
        vu.uv = [
            vu.uv[0] * one_minus_t + vv_uv[0] * t,
            vu.uv[1] * one_minus_t + vv_uv[1] * t,
        ];
        for (dst, src) in vu.color.iter_mut().zip(vv_color) {
            *dst = *dst * one_minus_t + src * t;
        }
        vu.quadric = vu.quadric.add(&vv_quadric);
        vu.boundary |= vv_bound;
        vu.version = vu.version.wrapping_add(1);

        self.verts[v as usize].alive = false;
        self.verts[v as usize].faces.clear();

        for (&sf, &opp) in shared.iter().zip(opps) {
            self.faces[sf].alive = false;
            self.active_tris = self.active_tris.saturating_sub(1);
            self.verts[opp as usize].faces.retain(|&idx| idx != sf);
        }
        self.verts[u as usize]
            .faces
            .retain(|&idx| self.faces[idx].alive);

        for &vf in v_only {
            for slot in &mut self.faces[vf].verts {
                if *slot == v {
                    *slot = u;
                }
            }
            self.verts[u as usize].faces.push(vf);
        }
    }

    fn into_geometry(self) -> Geometry {
        let mut remap = vec![u32::MAX; self.verts.len()];
        let mut vertices = Vec::with_capacity(self.verts.len());
        let mut indices = Vec::with_capacity(self.active_tris.saturating_mul(3));

        for face in &self.faces {
            if !face.alive {
                continue;
            }
            for vid in face.verts {
                let slot = &mut remap[vid as usize];
                let out_idx = if *slot == u32::MAX {
                    let assigned = usize_to_u32(vertices.len());
                    *slot = assigned;
                    let vert = &self.verts[vid as usize];
                    vertices.push(Vertex {
                        position: [
                            f64_to_f32(vert.pos.x),
                            f64_to_f32(vert.pos.y),
                            f64_to_f32(vert.pos.z),
                        ],
                        normal: [0.0, 1.0, 0.0],
                        uv: [f64_to_f32(vert.uv[0]), f64_to_f32(vert.uv[1])],
                        color: [
                            f64_to_f32(vert.color[0]),
                            f64_to_f32(vert.color[1]),
                            f64_to_f32(vert.color[2]),
                            f64_to_f32(vert.color[3]),
                        ],
                    });
                    assigned
                } else {
                    *slot
                };
                indices.push(out_idx);
            }
        }

        recompute_normals(&Geometry { vertices, indices })
    }
}

#[inline]
fn opposite_pair(tri: [u32; 3], excluded: u32) -> (u32, u32) {
    if tri[0] == excluded {
        (tri[1], tri[2])
    } else if tri[1] == excluded {
        (tri[2], tri[0])
    } else {
        (tri[0], tri[1])
    }
}

/// Simplify `geom` via Garland-Heckbert Quadric Error Metric (QEM) edge-collapse decimation.
///
/// `target_ratio` is clamped to `0.05..=1.0`. Boundary edges are constrained, normal flips
/// and non-manifold collapses are rejected via the link condition, UVs and vertex colors are
/// interpolated, and smooth area-weighted normals are recomputed.
///
/// # Errors
/// Returns an error if `geom` has no triangles, contains non-finite positions or invalid
/// indices, or if `target_ratio` is non-finite.
pub fn simplify_mesh(geom: &Geometry, target_ratio: f32) -> Result<Geometry> {
    validate_mesh_input(geom, "simplify_mesh")?;
    ensure!(
        target_ratio.is_finite(),
        "simplify_mesh target_ratio must be finite"
    );
    let ratio = target_ratio.clamp(MIN_SIMPLIFY_RATIO, 1.0);
    if ratio >= 1.0 - f32::EPSILON {
        return Ok(geom.clone());
    }

    let eps = adaptive_weld_eps(geom);
    let welded = weld(geom, f64_to_f32(eps));
    ensure!(
        welded.indices.len() >= 3,
        "simplify_mesh input contains only degenerate triangles"
    );

    let mut qem = QemMesh::from_welded(&welded);
    let start_tris = qem.active_tris;
    let min_tris = if qem.is_closed { 4 } else { 1 };
    let target_tris = f64_to_usize_nonneg((usize_to_f64(start_tris) * f64::from(ratio)).round())
        .clamp(min_tris.min(start_tris), start_tris);

    if qem.active_tris <= target_tris {
        return Ok(qem.into_geometry());
    }

    let mut heap = BinaryHeap::with_capacity(start_tris.saturating_mul(3) / 2);
    let mut seen_edges = HashSet::with_capacity(start_tris.saturating_mul(3) / 2);
    for face in &qem.faces {
        let [a, b, c] = face.verts;
        for (ea, eb) in [(a, b), (b, c), (c, a)] {
            let key = undirected_edge(ea, eb);
            if seen_edges.insert(key) {
                heap.push(qem.make_candidate(key.0, key.1));
            }
        }
    }

    while qem.active_tris > target_tris {
        let Some(cand) = heap.pop() else {
            break;
        };
        if let Some(neighbors) = qem.try_collapse(cand) {
            for nb in neighbors {
                heap.push(qem.make_candidate(cand.u, nb));
            }
        }
    }

    Ok(qem.into_geometry())
}

#[derive(Clone, Copy)]
struct SubdivEdge {
    count: u32,
    opp0: u32,
    opp1: u32,
    mid_idx: u32,
}

fn loop_subdivide_once(mesh: &Geometry) -> Geometry {
    let n_verts = mesh.vertices.len();
    let n_tris = mesh.indices.len() / 3;
    let mut edges: HashMap<(u32, u32), SubdivEdge> =
        HashMap::with_capacity(n_tris.saturating_mul(3) / 2);

    for tri in mesh.indices.chunks_exact(3) {
        let (i0, i1, i2) = (tri[0], tri[1], tri[2]);
        for (ea, eb, opp) in [(i0, i1, i2), (i1, i2, i0), (i2, i0, i1)] {
            let key = undirected_edge(ea, eb);
            let entry = edges.entry(key).or_insert(SubdivEdge {
                count: 0,
                opp0: opp,
                opp1: opp,
                mid_idx: u32::MAX,
            });
            if entry.count == 0 {
                entry.opp0 = opp;
            } else if entry.count == 1 {
                entry.opp1 = opp;
            }
            entry.count = entry.count.saturating_add(1);
        }
    }

    let mut neighbors: Vec<Vec<u32>> = vec![Vec::new(); n_verts];
    let mut boundary_nbs: Vec<Vec<u32>> = vec![Vec::new(); n_verts];
    for (&(u, v), edge) in &edges {
        neighbors[u as usize].push(v);
        neighbors[v as usize].push(u);
        if edge.count == 1 {
            boundary_nbs[u as usize].push(v);
            boundary_nbs[v as usize].push(u);
        }
    }
    for list in &mut neighbors {
        list.sort_unstable();
    }
    for list in &mut boundary_nbs {
        list.sort_unstable();
    }

    let mut vertices = Vec::with_capacity(n_verts + edges.len());
    for (idx, vert) in mesh.vertices.iter().enumerate() {
        vertices.push(loop_even_vertex(
            vert,
            &mesh.vertices,
            &neighbors[idx],
            &boundary_nbs[idx],
        ));
    }

    let mut indices = Vec::with_capacity(n_tris.saturating_mul(12));
    for tri in mesh.indices.chunks_exact(3) {
        let (i0, i1, i2) = (tri[0], tri[1], tri[2]);
        let m01 = loop_odd_vertex(i0, i1, &mesh.vertices, &mut edges, &mut vertices);
        let m12 = loop_odd_vertex(i1, i2, &mesh.vertices, &mut edges, &mut vertices);
        let m20 = loop_odd_vertex(i2, i0, &mesh.vertices, &mut edges, &mut vertices);
        indices.extend([i0, m01, m20, m01, i1, m12, m20, m12, i2, m01, m12, m20]);
    }

    Geometry { vertices, indices }
}

fn loop_even_vertex(
    vert: &Vertex,
    all_verts: &[Vertex],
    neighbors: &[u32],
    boundary_nbs: &[u32],
) -> Vertex {
    if !boundary_nbs.is_empty() {
        if boundary_nbs.len() == 2 {
            return blend_vertices(&[
                (vert, 0.75),
                (&all_verts[boundary_nbs[0] as usize], 0.125),
                (&all_verts[boundary_nbs[1] as usize], 0.125),
            ]);
        }
        return *vert;
    }

    let k = neighbors.len();
    if k == 0 {
        return *vert;
    }
    let beta = if k == 3 {
        3.0 / 16.0
    } else {
        3.0 / (8.0 * usize_to_f64(k))
    };
    let center_w = 1.0 - usize_to_f64(k) * beta;

    let mut pos = vertex_dvec3(vert) * center_w;
    let mut uv = [
        f64::from(vert.uv[0]) * center_w,
        f64::from(vert.uv[1]) * center_w,
    ];
    let mut color = [
        f64::from(vert.color[0]) * center_w,
        f64::from(vert.color[1]) * center_w,
        f64::from(vert.color[2]) * center_w,
        f64::from(vert.color[3]) * center_w,
    ];
    for &nb_idx in neighbors {
        let nb = &all_verts[nb_idx as usize];
        pos += vertex_dvec3(nb) * beta;
        uv[0] += f64::from(nb.uv[0]) * beta;
        uv[1] += f64::from(nb.uv[1]) * beta;
        for (dst, &src) in color.iter_mut().zip(&nb.color) {
            *dst += f64::from(src) * beta;
        }
    }

    Vertex {
        position: [f64_to_f32(pos.x), f64_to_f32(pos.y), f64_to_f32(pos.z)],
        normal: vert.normal,
        uv: [f64_to_f32(uv[0]), f64_to_f32(uv[1])],
        color: [
            f64_to_f32(color[0]),
            f64_to_f32(color[1]),
            f64_to_f32(color[2]),
            f64_to_f32(color[3]),
        ],
    }
}

fn loop_odd_vertex(
    a: u32,
    b: u32,
    orig_verts: &[Vertex],
    edges: &mut HashMap<(u32, u32), SubdivEdge>,
    out_verts: &mut Vec<Vertex>,
) -> u32 {
    let key = undirected_edge(a, b);
    let Some(edge) = edges.get_mut(&key) else {
        return a;
    };
    if edge.mid_idx != u32::MAX {
        return edge.mid_idx;
    }

    let va = &orig_verts[key.0 as usize];
    let vb = &orig_verts[key.1 as usize];
    let created = if edge.count == 2 {
        let vo0 = &orig_verts[edge.opp0 as usize];
        let vo1 = &orig_verts[edge.opp1 as usize];
        blend_vertices(&[(va, 0.375), (vb, 0.375), (vo0, 0.125), (vo1, 0.125)])
    } else {
        blend_vertices(&[(va, 0.5), (vb, 0.5)])
    };

    let assigned = usize_to_u32(out_verts.len());
    out_verts.push(created);
    edge.mid_idx = assigned;
    assigned
}

fn blend_vertices(weighted: &[(&Vertex, f64)]) -> Vertex {
    let mut pos = DVec3::ZERO;
    let mut uv = [0.0; 2];
    let mut color = [0.0; 4];
    for &(vert, w) in weighted {
        pos += vertex_dvec3(vert) * w;
        uv[0] += f64::from(vert.uv[0]) * w;
        uv[1] += f64::from(vert.uv[1]) * w;
        for (dst, &src) in color.iter_mut().zip(&vert.color) {
            *dst += f64::from(src) * w;
        }
    }
    Vertex {
        position: [f64_to_f32(pos.x), f64_to_f32(pos.y), f64_to_f32(pos.z)],
        normal: [0.0, 1.0, 0.0],
        uv: [f64_to_f32(uv[0]), f64_to_f32(uv[1])],
        color: [
            f64_to_f32(color[0]),
            f64_to_f32(color[1]),
            f64_to_f32(color[2]),
            f64_to_f32(color[3]),
        ],
    }
}

/// Apply Loop triangle subdivision to `geom` for `levels` iterations (clamped to `1..=3`).
///
/// Welds coincident seam positions first so closed primitives with hard-edge or UV seams
/// remain strictly watertight (`boundary_edges == 0`, `non_manifold_edges == 0`), applies
/// Warren interior vertex weights and Loop edge-midpoint weights, interpolates UVs and
/// vertex colors, and recomputes outward unit normals.
///
/// # Errors
/// Returns an error if `geom` has no valid triangles, contains non-finite positions or
/// out-of-bounds indices, or if the subdivided mesh would exceed `500_000` triangles.
pub fn subdivide_mesh(geom: &Geometry, levels: u32) -> Result<Geometry> {
    validate_mesh_input(geom, "subdivide_mesh")?;
    let clamped_levels = levels.clamp(1, 3);
    let eps = adaptive_weld_eps(geom);
    let mut current = weld(geom, f64_to_f32(eps));
    ensure!(
        current.indices.len() >= 3,
        "subdivide_mesh input contains only degenerate triangles"
    );

    let start_tris = current.indices.len() / 3;
    let factor = 1_usize << (2 * clamped_levels);
    let projected = start_tris.saturating_mul(factor);
    ensure!(
        projected <= MAX_SUBDIV_TRIANGLES,
        "subdivide_mesh would produce {projected} triangles (max {MAX_SUBDIV_TRIANGLES})"
    );

    for _ in 0..clamped_levels {
        current = loop_subdivide_once(&current);
    }

    Ok(recompute_normals(&current))
}

fn taubin_step(
    src: &[DVec3],
    dst: &mut [DVec3],
    neighbors: &[Vec<u32>],
    boundary_nbs: &[Vec<u32>],
    factor: f64,
) {
    for (idx, (&pos, out)) in src.iter().zip(dst.iter_mut()).enumerate() {
        let b_nbs = &boundary_nbs[idx];
        if !b_nbs.is_empty() {
            if b_nbs.len() == 2 {
                let avg = (src[b_nbs[0] as usize] + src[b_nbs[1] as usize]) * 0.5;
                *out = pos + (avg - pos) * factor;
            } else {
                *out = pos;
            }
            continue;
        }
        let nbs = &neighbors[idx];
        if nbs.is_empty() {
            *out = pos;
            continue;
        }
        let mut sum = DVec3::ZERO;
        for &nb in nbs {
            sum += src[nb as usize];
        }
        let avg = sum / usize_to_f64(nbs.len());
        *out = pos + (avg - pos) * factor;
    }
}

/// Apply volume-preserving Taubin smoothing (`lambda` / `mu` passes) to `geom`.
///
/// `iterations` is clamped to `1..=20`, `lambda` is clamped to `0.05..=0.7`, and
/// `mu = -lambda - 0.03`. Smoothing runs on welded position clusters and scatters positions
/// back to original vertices so UV seams, vertex colors, and closed watertight seams are
/// preserved before recomputing normals.
///
/// # Errors
/// Returns an error if `geom` has no triangles, contains non-finite positions or invalid
/// indices, or if `lambda` is non-finite.
pub fn smooth_mesh(geom: &Geometry, iterations: u32, lambda: f32) -> Result<Geometry> {
    validate_mesh_input(geom, "smooth_mesh")?;
    ensure!(lambda.is_finite(), "smooth_mesh lambda must be finite");
    let lam = f64::from(lambda.clamp(0.05, 0.7));
    let mu = -lam - 0.03;
    let iters = iterations.clamp(1, 20);

    let eps = adaptive_weld_eps(geom);
    let (remap, cluster_count) = build_position_remap(&geom.vertices, eps);
    let mut pos = vec![DVec3::ZERO; cluster_count];
    let mut counts = vec![0_u32; cluster_count];
    for (vert, &cid) in geom.vertices.iter().zip(&remap) {
        let cluster = cid as usize;
        pos[cluster] += vertex_dvec3(vert);
        counts[cluster] = counts[cluster].saturating_add(1);
    }
    for (cluster_pos, count) in pos.iter_mut().zip(counts) {
        if count > 0 {
            *cluster_pos /= f64::from(count);
        }
    }

    let mut edge_counts: HashMap<(u32, u32), u32> = HashMap::with_capacity(geom.indices.len() / 2);
    for tri in geom.indices.chunks_exact(3) {
        let w0 = remap[tri[0] as usize];
        let w1 = remap[tri[1] as usize];
        let w2 = remap[tri[2] as usize];
        if w0 == w1 || w1 == w2 || w2 == w0 {
            continue;
        }
        for (ea, eb) in [(w0, w1), (w1, w2), (w2, w0)] {
            *edge_counts.entry(undirected_edge(ea, eb)).or_insert(0) += 1;
        }
    }

    let mut neighbors = vec![Vec::new(); cluster_count];
    let mut boundary_nbs = vec![Vec::new(); cluster_count];
    for (&(va, vb), &count) in &edge_counts {
        neighbors[va as usize].push(vb);
        neighbors[vb as usize].push(va);
        if count == 1 {
            boundary_nbs[va as usize].push(vb);
            boundary_nbs[vb as usize].push(va);
        }
    }
    for list in &mut neighbors {
        list.sort_unstable();
    }
    for list in &mut boundary_nbs {
        list.sort_unstable();
    }

    let mut scratch = vec![DVec3::ZERO; cluster_count];
    for _ in 0..iters {
        taubin_step(&pos, &mut scratch, &neighbors, &boundary_nbs, lam);
        taubin_step(&scratch, &mut pos, &neighbors, &boundary_nbs, mu);
    }

    let mut out = geom.clone();
    for (vert, &cid) in out.vertices.iter_mut().zip(&remap) {
        let cluster_pos = pos[cid as usize];
        vert.position = [
            f64_to_f32(cluster_pos.x),
            f64_to_f32(cluster_pos.y),
            f64_to_f32(cluster_pos.z),
        ];
    }

    Ok(recompute_normals(&out))
}

/// Set-theoretic boolean operation for [`csg_boolean`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CsgOp {
    #[serde(alias = "Union")]
    Union,
    #[serde(alias = "Subtract", alias = "diff", alias = "difference")]
    Subtract,
    #[serde(alias = "Intersect", alias = "intersection")]
    Intersect,
}

impl CsgOp {
    /// Parse a CSG operation name case-insensitively.
    #[must_use]
    pub fn from_name(name: &str) -> Option<Self> {
        match name.trim().to_ascii_lowercase().as_str() {
            "union" | "add" | "or" => Some(Self::Union),
            "subtract" | "sub" | "diff" | "difference" => Some(Self::Subtract),
            "intersect" | "intersection" | "and" => Some(Self::Intersect),
            _ => None,
        }
    }

    /// Return the canonical `snake_case` name of this CSG operation.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Union => "union",
            Self::Subtract => "subtract",
            Self::Intersect => "intersect",
        }
    }
}

#[derive(Clone, Copy)]
struct SdfTri {
    a: DVec3,
    b: DVec3,
    c: DVec3,
    min: DVec3,
    max: DVec3,
    centroid: DVec3,
}

#[derive(Clone, Copy)]
struct SdfBvhNode {
    min: DVec3,
    max: DVec3,
    left_or_first: u32,
    right: u32,
    count: u32,
}

struct MeshSdf {
    tris: Vec<SdfTri>,
    tri_order: Vec<u32>,
    nodes: Vec<SdfBvhNode>,
    min: DVec3,
    max: DVec3,
}

fn point_triangle_dist_sq(pos: DVec3, ta: DVec3, tb: DVec3, tc: DVec3) -> f64 {
    let ab = tb - ta;
    let ac = tc - ta;
    let ap = pos - ta;
    let d1 = ab.dot(ap);
    let d2 = ac.dot(ap);
    if d1 <= 0.0 && d2 <= 0.0 {
        return ap.length_squared();
    }

    let bp = pos - tb;
    let d3 = ab.dot(bp);
    let d4 = ac.dot(bp);
    if d3 >= 0.0 && d4 <= d3 {
        return bp.length_squared();
    }

    let vc = d1 * d4 - d3 * d2;
    if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 {
        let denom = d1 - d3;
        let param = if denom > 0.0 { d1 / denom } else { 0.0 };
        return pos.distance_squared(ta + ab * param);
    }

    let cp = pos - tc;
    let d5 = ab.dot(cp);
    let d6 = ac.dot(cp);
    if d6 >= 0.0 && d5 <= d6 {
        return cp.length_squared();
    }

    let vb = d5 * d2 - d1 * d6;
    if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 {
        let denom = d2 - d6;
        let param = if denom > 0.0 { d2 / denom } else { 0.0 };
        return pos.distance_squared(ta + ac * param);
    }

    let va = d3 * d6 - d5 * d4;
    let d4_minus_d3 = d4 - d3;
    let d5_minus_d6 = d5 - d6;
    if va <= 0.0 && d4_minus_d3 >= 0.0 && d5_minus_d6 >= 0.0 {
        let denom = d4_minus_d3 + d5_minus_d6;
        let param = if denom > 0.0 {
            d4_minus_d3 / denom
        } else {
            0.0
        };
        return pos.distance_squared(tb + (tc - tb) * param);
    }

    let sum = va + vb + vc;
    if sum <= 1e-30 {
        return ap
            .length_squared()
            .min(bp.length_squared())
            .min(cp.length_squared());
    }
    let inv_sum = 1.0 / sum;
    let closest = ta + ab * (vb * inv_sum) + ac * (vc * inv_sum);
    pos.distance_squared(closest)
}

#[inline]
fn aabb_dist_sq(pos: DVec3, bmin: DVec3, bmax: DVec3) -> f64 {
    pos.distance_squared(pos.clamp(bmin, bmax))
}

/// Exact watertight 2D point-in-triangle test using symbolic perturbation `(px + eps2, py + eps1)`
/// so rays passing through shared vertices or edges never double-count or miss.
fn point_in_tri_2d_exact(px: f64, py: f64, pa: (f64, f64), pb: (f64, f64), pc: (f64, f64)) -> bool {
    let mut odd = false;
    for (u, v) in [(pa, pb), (pb, pc), (pc, pa)] {
        let u_above = u.1 > py;
        let v_above = v.1 > py;
        if u_above == v_above {
            continue;
        }
        let (lo, hi) = if v_above { (u, v) } else { (v, u) };
        let dx = hi.0 - lo.0;
        let dy = hi.1 - lo.1;
        let lhs = dx * (py - lo.1);
        let rhs = (px - lo.0) * dy;
        let crosses = match lhs.total_cmp(&rhs) {
            Ordering::Greater => true,
            Ordering::Equal => dx > 0.0,
            Ordering::Less => false,
        };
        if crosses {
            odd = !odd;
        }
    }
    odd
}

impl MeshSdf {
    fn build(geom: &Geometry) -> Result<Self> {
        let eps = adaptive_weld_eps(geom);
        let welded = weld(geom, f64_to_f32(eps));
        let mut tris = Vec::with_capacity(welded.indices.len() / 3);
        let mut min = DVec3::splat(f64::INFINITY);
        let mut max = DVec3::splat(f64::NEG_INFINITY);

        for tri in welded.indices.chunks_exact(3) {
            let ta = vertex_dvec3(&welded.vertices[tri[0] as usize]);
            let tb = vertex_dvec3(&welded.vertices[tri[1] as usize]);
            let tc = vertex_dvec3(&welded.vertices[tri[2] as usize]);
            let area2_sq = (tb - ta).cross(tc - ta).length_squared();
            if !area2_sq.is_finite() || area2_sq <= DEGEN_DOUBLE_AREA_SQ {
                continue;
            }
            let tmin = ta.min(tb).min(tc);
            let tmax = ta.max(tb).max(tc);
            min = min.min(tmin);
            max = max.max(tmax);
            tris.push(SdfTri {
                a: ta,
                b: tb,
                c: tc,
                min: tmin,
                max: tmax,
                centroid: (ta + tb + tc) * (1.0 / 3.0),
            });
        }

        ensure!(
            !tris.is_empty(),
            "csg_boolean input contains no non-degenerate triangles"
        );
        let mut tri_order: Vec<u32> = (0..tris.len()).map(usize_to_u32).collect();
        let mut nodes = Vec::with_capacity(tris.len().saturating_mul(2));
        build_sdf_bvh(&tris, &mut tri_order, 0, tris.len(), &mut nodes);

        Ok(Self {
            tris,
            tri_order,
            nodes,
            min,
            max,
        })
    }

    fn unsigned_dist(&self, pos: DVec3) -> f64 {
        let mut best_sq = f64::INFINITY;
        let mut stack = [(0_usize, 0.0_f64); SDF_BVH_STACK_CAP];
        let root = &self.nodes[0];
        let root_d = aabb_dist_sq(pos, root.min, root.max);
        stack[0] = (0, root_d);
        let mut sp = 1_usize;

        while sp > 0 {
            sp -= 1;
            let (node_idx, bound_sq) = stack[sp];
            if bound_sq >= best_sq {
                continue;
            }
            let node = self.nodes[node_idx];
            if node.count > 0 {
                let start = node.left_or_first as usize;
                let end = start + node.count as usize;
                for &ti in &self.tri_order[start..end] {
                    let tri = &self.tris[ti as usize];
                    let dsq = point_triangle_dist_sq(pos, tri.a, tri.b, tri.c);
                    if dsq < best_sq {
                        best_sq = dsq;
                    }
                }
            } else {
                let left_idx = node.left_or_first as usize;
                let right_idx = node.right as usize;
                let dl = aabb_dist_sq(pos, self.nodes[left_idx].min, self.nodes[left_idx].max);
                let dr = aabb_dist_sq(pos, self.nodes[right_idx].min, self.nodes[right_idx].max);
                // Push farther child first so the closer child pops next for tight pruning.
                let (first, d_first, second, d_second) = if dl <= dr {
                    (right_idx, dr, left_idx, dl)
                } else {
                    (left_idx, dl, right_idx, dr)
                };
                if d_first < best_sq && sp < SDF_BVH_STACK_CAP {
                    stack[sp] = (first, d_first);
                    sp += 1;
                }
                if d_second < best_sq && sp < SDF_BVH_STACK_CAP {
                    stack[sp] = (second, d_second);
                    sp += 1;
                }
            }
        }

        best_sq.sqrt()
    }

    fn rasterize_inside_grid(&self, grid: &CsgGrid) -> Vec<bool> {
        let total = grid.total_nodes();
        let mut parity_diff = vec![0_u8; total];
        let inv_h = 1.0 / grid.h;
        let limit_x = f64_to_isize(usize_to_f64(grid.nx.saturating_sub(1)));
        let limit_y = f64_to_isize(usize_to_f64(grid.ny.saturating_sub(1)));
        let nz_isize = f64_to_isize(usize_to_f64(grid.nz));

        for tri in &self.tris {
            let v0x = tri.b.x - tri.a.x;
            let v0y = tri.b.y - tri.a.y;
            let v1x = tri.c.x - tri.a.x;
            let v1y = tri.c.y - tri.a.y;
            let det2d = v0x * v1y - v0y * v1x;
            if det2d.abs() <= 1e-20 {
                continue;
            }
            let inv_det = 1.0 / det2d;
            let ix0 = f64_to_isize(((tri.min.x - grid.min.x) * inv_h).floor()).clamp(0, limit_x);
            let ix1 = f64_to_isize(((tri.max.x - grid.min.x) * inv_h).ceil()).clamp(0, limit_x);
            let iy0 = f64_to_isize(((tri.min.y - grid.min.y) * inv_h).floor()).clamp(0, limit_y);
            let iy1 = f64_to_isize(((tri.max.y - grid.min.y) * inv_h).ceil()).clamp(0, limit_y);
            let pa = (tri.a.x, tri.a.y);
            let pb = (tri.b.x, tri.b.y);
            let pc = (tri.c.x, tri.c.y);

            for ix_i in ix0..=ix1 {
                let ix = usize::try_from(ix_i).unwrap_or(0);
                let px = grid.min.x + usize_to_f64(ix) * grid.h;
                for iy_i in iy0..=iy1 {
                    let iy = usize::try_from(iy_i).unwrap_or(0);
                    let py = grid.min.y + usize_to_f64(iy) * grid.h;
                    if !point_in_tri_2d_exact(px, py, pa, pb, pc) {
                        continue;
                    }
                    let bu = ((px - tri.a.x) * v1y - (py - tri.a.y) * v1x) * inv_det;
                    let bv = (v0x * (py - tri.a.y) - v0y * (px - tri.a.x)) * inv_det;
                    let z_hit = tri.a.z + bu * (tri.b.z - tri.a.z) + bv * (tri.c.z - tri.a.z);
                    let iz_first = f64_to_isize(((z_hit - grid.min.z) * inv_h).floor()) + 1;
                    if iz_first < nz_isize {
                        let iz = usize::try_from(iz_first.max(0)).unwrap_or(0);
                        let node_idx = grid.idx(ix, iy, iz);
                        parity_diff[node_idx] ^= 1;
                    }
                }
            }
        }

        let mut inside = vec![false; total];
        for ix in 0..grid.nx {
            for iy in 0..grid.ny {
                let base = (ix * grid.ny + iy) * grid.nz;
                let mut acc = 0_u8;
                for (dst, &diff) in inside[base..base + grid.nz]
                    .iter_mut()
                    .zip(&parity_diff[base..base + grid.nz])
                {
                    acc ^= diff;
                    *dst = acc != 0;
                }
            }
        }
        inside
    }
}

fn build_sdf_bvh(
    tris: &[SdfTri],
    order: &mut [u32],
    start: usize,
    end: usize,
    nodes: &mut Vec<SdfBvhNode>,
) -> u32 {
    let mut bmin = DVec3::splat(f64::INFINITY);
    let mut bmax = DVec3::splat(f64::NEG_INFINITY);
    let mut cmin = DVec3::splat(f64::INFINITY);
    let mut cmax = DVec3::splat(f64::NEG_INFINITY);
    for &ti in &order[start..end] {
        let tri = &tris[ti as usize];
        bmin = bmin.min(tri.min);
        bmax = bmax.max(tri.max);
        cmin = cmin.min(tri.centroid);
        cmax = cmax.max(tri.centroid);
    }

    let node_idx = usize_to_u32(nodes.len());
    let count = end - start;
    if count <= SDF_BVH_LEAF_SIZE {
        nodes.push(SdfBvhNode {
            min: bmin,
            max: bmax,
            left_or_first: usize_to_u32(start),
            right: 0,
            count: usize_to_u32(count),
        });
        return node_idx;
    }

    let cext = cmax - cmin;
    let axis = if cext.x >= cext.y && cext.x >= cext.z {
        0
    } else if cext.y >= cext.z {
        1
    } else {
        2
    };
    let mid = start + count / 2;
    order[start..end].select_nth_unstable_by(mid - start, |&ia, &ib| {
        let ca = tris[ia as usize].centroid[axis];
        let cb = tris[ib as usize].centroid[axis];
        ca.total_cmp(&cb)
    });

    nodes.push(SdfBvhNode {
        min: bmin,
        max: bmax,
        left_or_first: 0,
        right: 0,
        count: 0,
    });
    let left = build_sdf_bvh(tris, order, start, mid, nodes);
    let right = build_sdf_bvh(tris, order, mid, end, nodes);
    nodes[node_idx as usize].left_or_first = left;
    nodes[node_idx as usize].right = right;
    node_idx
}

struct CsgGrid {
    min: DVec3,
    h: f64,
    nx: usize,
    ny: usize,
    nz: usize,
}

impl CsgGrid {
    fn for_domain(dom_min: DVec3, dom_max: DVec3, resolution: u32) -> Result<Self> {
        let extent = dom_max - dom_min;
        let max_ext = extent.x.max(extent.y).max(extent.z);
        ensure!(
            max_ext.is_finite() && max_ext > 1e-6,
            "csg_boolean domain has degenerate extent"
        );
        let res = resolution.clamp(16, 96);
        let inner_res = res - 2;
        // Slight non-integer denominator keeps axis-aligned box faces away from exact grid planes.
        let h = max_ext / (f64::from(inner_res) - 0.37);
        let max_inner = inner_res as usize;

        let cells_x = f64_to_usize_nonneg((extent.x / h).ceil()).clamp(2, max_inner) + 2;
        let cells_y = f64_to_usize_nonneg((extent.y / h).ceil()).clamp(2, max_inner) + 2;
        let cells_z = f64_to_usize_nonneg((extent.z / h).ceil()).clamp(2, max_inner) + 2;

        let center = (dom_min + dom_max) * 0.5;
        let half_span = DVec3::new(
            usize_to_f64(cells_x) * h * 0.5,
            usize_to_f64(cells_y) * h * 0.5,
            usize_to_f64(cells_z) * h * 0.5,
        );
        Ok(Self {
            min: center - half_span,
            h,
            nx: cells_x + 1,
            ny: cells_y + 1,
            nz: cells_z + 1,
        })
    }

    #[inline]
    fn total_nodes(&self) -> usize {
        self.nx * self.ny * self.nz
    }

    #[inline]
    fn idx(&self, ix: usize, iy: usize, iz: usize) -> usize {
        (ix * self.ny + iy) * self.nz + iz
    }

    #[inline]
    fn coords(&self, node: usize) -> (usize, usize, usize) {
        let iz = node % self.nz;
        let rem = node / self.nz;
        let iy = rem % self.ny;
        let ix = rem / self.ny;
        (ix, iy, iz)
    }

    #[inline]
    fn node_pos(&self, node: usize) -> DVec3 {
        let (ix, iy, iz) = self.coords(node);
        DVec3::new(
            self.min.x + usize_to_f64(ix) * self.h,
            self.min.y + usize_to_f64(iy) * self.h,
            self.min.z + usize_to_f64(iz) * self.h,
        )
    }

    #[inline]
    fn is_outer_face(&self, ix: usize, iy: usize, iz: usize) -> bool {
        ix == 0 || ix + 1 == self.nx || iy == 0 || iy + 1 == self.ny || iz == 0 || iz + 1 == self.nz
    }
}

fn evaluate_csg_narrow_band(
    grid: &CsgGrid,
    sdf_a: &MeshSdf,
    sdf_b: &MeshSdf,
    op: CsgOp,
) -> (Vec<f64>, Vec<(usize, usize, usize)>) {
    let inside_a = sdf_a.rasterize_inside_grid(grid);
    let inside_b = sdf_b.rasterize_inside_grid(grid);
    let total = grid.total_nodes();

    let mut inside_op = vec![false; total];
    for ix in 0..grid.nx {
        for iy in 0..grid.ny {
            for iz in 0..grid.nz {
                let idx = grid.idx(ix, iy, iz);
                if !grid.is_outer_face(ix, iy, iz) {
                    inside_op[idx] = match op {
                        CsgOp::Union => inside_a[idx] || inside_b[idx],
                        CsgOp::Subtract => inside_a[idx] && !inside_b[idx],
                        CsgOp::Intersect => inside_a[idx] && inside_b[idx],
                    };
                }
            }
        }
    }

    let mut active_cubes = Vec::new();
    let mut need_exact = vec![false; total];
    for cx in 0..grid.nx.saturating_sub(1) {
        for cy in 0..grid.ny.saturating_sub(1) {
            for cz in 0..grid.nz.saturating_sub(1) {
                let corners = cube_corners(grid, cx, cy, cz);
                let first = inside_op[corners[0]];
                if corners.iter().all(|&c| inside_op[c] == first) {
                    continue;
                }
                active_cubes.push((cx, cy, cz));
                for corner in corners {
                    mark_node_and_6_neighbors(grid, corner, &mut need_exact);
                }
            }
        }
    }

    let eps_val = 1e-9 * grid.h;
    let far_val = 2.0 * grid.h;
    let mut sdf = vec![far_val; total];
    for node in 0..total {
        if !need_exact[node] {
            sdf[node] = if inside_op[node] { -far_val } else { far_val };
            continue;
        }
        let pos = grid.node_pos(node);
        let dist_a = sdf_a.unsigned_dist(pos);
        let dist_b = sdf_b.unsigned_dist(pos);
        let da = if inside_a[node] { -dist_a } else { dist_a };
        let db = if inside_b[node] { -dist_b } else { dist_b };
        let raw = match op {
            CsgOp::Union => da.min(db),
            CsgOp::Subtract => da.max(-db),
            CsgOp::Intersect => da.max(db),
        };
        let (ix, iy, iz) = grid.coords(node);
        sdf[node] = if grid.is_outer_face(ix, iy, iz) {
            raw.max(0.5 * grid.h)
        } else if inside_op[node] {
            raw.min(-eps_val)
        } else {
            raw.max(eps_val)
        };
    }

    (sdf, active_cubes)
}

#[inline]
fn cube_corners(grid: &CsgGrid, cx: usize, cy: usize, cz: usize) -> [usize; 8] {
    [
        grid.idx(cx, cy, cz),
        grid.idx(cx + 1, cy, cz),
        grid.idx(cx, cy + 1, cz),
        grid.idx(cx + 1, cy + 1, cz),
        grid.idx(cx, cy, cz + 1),
        grid.idx(cx + 1, cy, cz + 1),
        grid.idx(cx, cy + 1, cz + 1),
        grid.idx(cx + 1, cy + 1, cz + 1),
    ]
}

fn mark_node_and_6_neighbors(grid: &CsgGrid, node: usize, mask: &mut [bool]) {
    mask[node] = true;
    let (ix, iy, iz) = grid.coords(node);
    if ix > 0 {
        mask[grid.idx(ix - 1, iy, iz)] = true;
    }
    if ix + 1 < grid.nx {
        mask[grid.idx(ix + 1, iy, iz)] = true;
    }
    if iy > 0 {
        mask[grid.idx(ix, iy - 1, iz)] = true;
    }
    if iy + 1 < grid.ny {
        mask[grid.idx(ix, iy + 1, iz)] = true;
    }
    if iz > 0 {
        mask[grid.idx(ix, iy, iz - 1)] = true;
    }
    if iz + 1 < grid.nz {
        mask[grid.idx(ix, iy, iz + 1)] = true;
    }
}

fn sdf_gradient_at_node(grid: &CsgGrid, sdf: &[f64], node: usize) -> DVec3 {
    let (ix, iy, iz) = grid.coords(node);
    let xm = ix.saturating_sub(1);
    let xp = (ix + 1).min(grid.nx - 1);
    let ym = iy.saturating_sub(1);
    let yp = (iy + 1).min(grid.ny - 1);
    let zm = iz.saturating_sub(1);
    let zp = (iz + 1).min(grid.nz - 1);

    let dx = sdf[grid.idx(xp, iy, iz)] - sdf[grid.idx(xm, iy, iz)];
    let dy = sdf[grid.idx(ix, yp, iz)] - sdf[grid.idx(ix, ym, iz)];
    let dz = sdf[grid.idx(ix, iy, zp)] - sdf[grid.idx(ix, iy, zm)];
    DVec3::new(dx, dy, dz)
}

struct MarchState<'a> {
    grid: &'a CsgGrid,
    sdf: &'a [f64],
    t_min: f64,
    uv_scale: f64,
    uv_origin: DVec3,
    edge_verts: HashMap<(u32, u32), u32>,
    vertices: Vec<Vertex>,
    grad_normals: Vec<DVec3>,
    indices: Vec<u32>,
}

impl MarchState<'_> {
    fn edge_vertex(&mut self, ga: usize, gb: usize) -> u32 {
        let (lo, hi) = if ga < gb { (ga, gb) } else { (gb, ga) };
        let key = (usize_to_u32(lo), usize_to_u32(hi));
        if let Some(&existing) = self.edge_verts.get(&key) {
            return existing;
        }

        let va = self.sdf[lo];
        let vb = self.sdf[hi];
        let denom = vb - va;
        let t = if denom.abs() > 1e-30 {
            (-va / denom).clamp(self.t_min, 1.0 - self.t_min)
        } else {
            0.5
        };
        let pos = self.grid.node_pos(lo).lerp(self.grid.node_pos(hi), t);
        let grad = sdf_gradient_at_node(self.grid, self.sdf, lo)
            .lerp(sdf_gradient_at_node(self.grid, self.sdf, hi), t);
        let norm = if grad.length_squared() > 1e-24 {
            grad.normalize()
        } else {
            DVec3::Y
        };
        let uv = triplanar_uv(pos - self.uv_origin, norm, self.uv_scale);

        let assigned = usize_to_u32(self.vertices.len());
        self.vertices.push(Vertex {
            position: [f64_to_f32(pos.x), f64_to_f32(pos.y), f64_to_f32(pos.z)],
            normal: norm.as_vec3().to_array(),
            uv,
            color: [1.0, 1.0, 1.0, 1.0],
        });
        self.grad_normals.push(grad);
        self.edge_verts.insert(key, assigned);
        assigned
    }

    fn emit_tet(&mut self, tet: [usize; 4]) {
        let mask = usize::from(self.sdf[tet[0]] < 0.0)
            | (usize::from(self.sdf[tet[1]] < 0.0) << 1)
            | (usize::from(self.sdf[tet[2]] < 0.0) << 2)
            | (usize::from(self.sdf[tet[3]] < 0.0) << 3);

        match mask {
            0b0001 => self.emit_tri_1(tet[0], tet[1], tet[2], tet[3], false),
            0b0010 => self.emit_tri_1(tet[1], tet[0], tet[3], tet[2], false),
            0b0100 => self.emit_tri_1(tet[2], tet[0], tet[1], tet[3], false),
            0b1000 => self.emit_tri_1(tet[3], tet[0], tet[2], tet[1], false),
            0b1110 => self.emit_tri_1(tet[0], tet[1], tet[2], tet[3], true),
            0b1101 => self.emit_tri_1(tet[1], tet[0], tet[3], tet[2], true),
            0b1011 => self.emit_tri_1(tet[2], tet[0], tet[1], tet[3], true),
            0b0111 => self.emit_tri_1(tet[3], tet[0], tet[2], tet[1], true),
            0b0011 => self.emit_quad_2(tet[0], tet[1], tet[2], tet[3]),
            0b0101 => self.emit_quad_2(tet[0], tet[2], tet[3], tet[1]),
            0b1001 => self.emit_quad_2(tet[0], tet[3], tet[1], tet[2]),
            0b0110 => self.emit_quad_2(tet[1], tet[2], tet[0], tet[3]),
            0b1010 => self.emit_quad_2(tet[1], tet[3], tet[2], tet[0]),
            0b1100 => self.emit_quad_2(tet[2], tet[3], tet[0], tet[1]),
            _ => {}
        }
    }

    fn emit_tri_1(&mut self, pivot: usize, o0: usize, o1: usize, o2: usize, flip: bool) {
        let e0 = self.edge_vertex(pivot, o0);
        let e1 = self.edge_vertex(pivot, o1);
        let e2 = self.edge_vertex(pivot, o2);
        if flip {
            self.indices.extend([e0, e2, e1]);
        } else {
            self.indices.extend([e0, e1, e2]);
        }
    }

    fn emit_quad_2(&mut self, i0: usize, i1: usize, o0: usize, o1: usize) {
        let e00 = self.edge_vertex(i0, o0);
        let e01 = self.edge_vertex(i0, o1);
        let e10 = self.edge_vertex(i1, o0);
        let e11 = self.edge_vertex(i1, o1);
        self.indices.extend([e00, e01, e11, e00, e11, e10]);
    }
}

fn triplanar_uv(rel_pos: DVec3, normal: DVec3, uv_scale: f64) -> [f32; 2] {
    let ax = normal.x.abs();
    let ay = normal.y.abs();
    let az = normal.z.abs();
    let (u, v) = if ax >= ay && ax >= az {
        (rel_pos.z * uv_scale + 0.5, rel_pos.y * uv_scale + 0.5)
    } else if ay >= ax && ay >= az {
        (rel_pos.x * uv_scale + 0.5, rel_pos.z * uv_scale + 0.5)
    } else {
        (rel_pos.x * uv_scale + 0.5, rel_pos.y * uv_scale + 0.5)
    };
    [f64_to_f32(u), f64_to_f32(v)]
}

/// Compute a watertight CSG boolean (`Union`, `Subtract`, or `Intersect`) between two
/// closed meshes using an exact BVH-accelerated Signed Distance Field and Marching Tetrahedra.
///
/// `resolution` is clamped to `16..=96` (36 is a fast, clean default). A padded exterior
/// margin and consistent Freudenthal 6-tetrahedra cube decomposition guarantee a strictly
/// closed, outward-oriented 2-manifold (`watertight == true`, `boundary_edges == 0`,
/// `non_manifold_edges == 0`) with smooth finite-difference SDF normals and triplanar UVs.
///
/// # Errors
/// Returns an error if either input mesh is invalid/degenerate or if the resulting boolean
/// volume is empty (for example, intersecting two disjoint meshes).
pub fn csg_boolean(a: &Geometry, b: &Geometry, op: CsgOp, resolution: u32) -> Result<Geometry> {
    validate_mesh_input(a, "csg_boolean(a)")?;
    validate_mesh_input(b, "csg_boolean(b)")?;

    let sdf_a = MeshSdf::build(a)?;
    let sdf_b = MeshSdf::build(b)?;

    let (dom_min, dom_max) = match op {
        CsgOp::Union => (sdf_a.min.min(sdf_b.min), sdf_a.max.max(sdf_b.max)),
        CsgOp::Subtract => (sdf_a.min, sdf_a.max),
        CsgOp::Intersect => {
            let imin = sdf_a.min.max(sdf_b.min);
            let imax = sdf_a.max.min(sdf_b.max);
            if imin.x >= imax.x || imin.y >= imax.y || imin.z >= imax.z {
                bail!("csg_boolean intersect produced an empty volume");
            }
            (imin, imax)
        }
    };

    let grid = CsgGrid::for_domain(dom_min, dom_max, resolution)?;
    let (sdf, active_cubes) = evaluate_csg_narrow_band(&grid, &sdf_a, &sdf_b, op);
    ensure!(
        !active_cubes.is_empty(),
        "csg_boolean produced an empty surface"
    );

    let dom_ext = dom_max - dom_min;
    let max_ext = dom_ext.x.max(dom_ext.y).max(dom_ext.z).max(1e-4);
    let manifold_eps = DEFAULT_MANIFOLD_EPS.max(max_ext * 1e-6);
    // Keep edge zero-crossings strictly separated from grid corners so check_manifold's
    // spatial weld never collapses distinct tetrahedron edge intersections together.
    let t_min = (5.0 * manifold_eps / grid.h).clamp(1e-4, 0.02);

    let est_verts = active_cubes.len().saturating_mul(3);
    let mut state = MarchState {
        grid: &grid,
        sdf: &sdf,
        t_min,
        uv_scale: 1.0 / max_ext,
        uv_origin: (dom_min + dom_max) * 0.5,
        edge_verts: HashMap::with_capacity(est_verts),
        vertices: Vec::with_capacity(est_verts),
        grad_normals: Vec::with_capacity(est_verts),
        indices: Vec::with_capacity(active_cubes.len().saturating_mul(12)),
    };

    for (cx, cy, cz) in active_cubes {
        let corners = cube_corners(&grid, cx, cy, cz);
        for tet_local in MARCH_TETS {
            state.emit_tet([
                corners[tet_local[0]],
                corners[tet_local[1]],
                corners[tet_local[2]],
                corners[tet_local[3]],
            ]);
        }
    }

    ensure!(
        !state.indices.is_empty(),
        "csg_boolean extracted zero triangles"
    );

    // Blend smooth SDF-gradient normals with area-weighted fallback when a medial axis
    // flattens or flips the finite-difference gradient.
    let raw_geom = Geometry {
        vertices: state.vertices,
        indices: state.indices,
    };
    let mut out = recompute_normals(&raw_geom);
    for (vert, grad) in out.vertices.iter_mut().zip(state.grad_normals) {
        if grad.is_finite() && grad.length_squared() > 1e-16 * grid.h * grid.h {
            let gn = grad.normalize().as_vec3();
            let geo_n = Vec3::from_array(vert.normal);
            if gn.dot(geo_n) > 0.2 {
                vert.normal = gn.to_array();
            }
        }
    }

    Ok(out)
}

// ---------------------------------------------------------------------------
// Projected Surface Decals (6-plane Sutherland-Hodgman OBB clipper)
// ---------------------------------------------------------------------------

#[derive(Clone, Copy)]
struct DecalVert {
    pos: Vec3,
    normal: Vec3,
    color: [f32; 4],
}

#[inline]
fn lerp_decal_vert(a: DecalVert, b: DecalVert, t: f32) -> DecalVert {
    let pos = a.pos.lerp(b.pos, t);
    let raw_n = a.normal.lerp(b.normal, t);
    let normal = if raw_n.length_squared() > 1e-12 {
        raw_n.normalize()
    } else {
        a.normal
    };
    let color = [
        a.color[0] + (b.color[0] - a.color[0]) * t,
        a.color[1] + (b.color[1] - a.color[1]) * t,
        a.color[2] + (b.color[2] - a.color[2]) * t,
        a.color[3] + (b.color[3] - a.color[3]) * t,
    ];
    DecalVert { pos, normal, color }
}

/// Clip a convex polygon against one axis-aligned half-space (`signed_dist >= 0.0`).
fn clip_poly_plane<F: Fn(Vec3) -> f32>(
    input: &[DecalVert],
    output: &mut Vec<DecalVert>,
    signed_dist: F,
) {
    output.clear();
    let len = input.len();
    if len < 3 {
        return;
    }
    let mut prev = input[len - 1];
    let mut prev_d = signed_dist(prev.pos);
    let mut prev_in = prev_d >= 0.0;

    for &curr in input {
        let curr_d = signed_dist(curr.pos);
        let curr_in = curr_d >= 0.0;
        if curr_in {
            if !prev_in {
                let denom = prev_d - curr_d;
                let t = if denom.abs() > 1e-12 {
                    (prev_d / denom).clamp(0.0, 1.0)
                } else {
                    0.5
                };
                output.push(lerp_decal_vert(prev, curr, t));
            }
            output.push(curr);
        } else if prev_in {
            let denom = prev_d - curr_d;
            let t = if denom.abs() > 1e-12 {
                (prev_d / denom).clamp(0.0, 1.0)
            } else {
                0.5
            };
            output.push(lerp_decal_vert(prev, curr, t));
        }
        prev = curr;
        prev_d = curr_d;
        prev_in = curr_in;
    }
}

fn build_decal_basis(normal: Vec3, up: Vec3) -> (Vec3, Vec3, Vec3) {
    let forward_z = normal.normalize();
    let up_candidate = if up.length_squared() > 1e-12 {
        up.normalize()
    } else if forward_z.y.abs() < 0.99 {
        Vec3::Y
    } else {
        Vec3::X
    };
    let raw_tangent = up_candidate.cross(forward_z);
    let tangent_x = if raw_tangent.length_squared() > 1e-10 {
        raw_tangent.normalize()
    } else {
        let fallback_up = if forward_z.y.abs() < 0.99 {
            Vec3::Y
        } else {
            Vec3::X
        };
        fallback_up.cross(forward_z).normalize()
    };
    let bitangent_y = forward_z.cross(tangent_x).normalize();
    (tangent_x, bitangent_y, forward_z)
}

struct DecalFrame {
    center: Vec3,
    tangent_x: Vec3,
    bitangent_y: Vec3,
    forward_z: Vec3,
    half: Vec3,
    inv_size_x: f32,
    inv_size_y: f32,
    offset_vec: Vec3,
}

impl DecalFrame {
    fn new(center: Vec3, normal: Vec3, up: Vec3, size: Vec3, surface_offset: f32) -> Self {
        let (tangent_x, bitangent_y, forward_z) = build_decal_basis(normal, up);
        Self {
            center,
            tangent_x,
            bitangent_y,
            forward_z,
            half: size * 0.5,
            inv_size_x: 1.0 / size.x,
            inv_size_y: 1.0 / size.y,
            offset_vec: forward_z * surface_offset,
        }
    }

    #[inline]
    fn world_to_local(&self, p: Vec3) -> Vec3 {
        let rel = p - self.center;
        Vec3::new(
            rel.dot(self.tangent_x),
            rel.dot(self.bitangent_y),
            rel.dot(self.forward_z),
        )
    }

    #[inline]
    fn dir_to_local(&self, d: Vec3) -> Vec3 {
        Vec3::new(
            d.dot(self.tangent_x),
            d.dot(self.bitangent_y),
            d.dot(self.forward_z),
        )
    }

    #[inline]
    fn local_to_world(&self, lp: Vec3) -> Vec3 {
        self.center + self.tangent_x * lp.x + self.bitangent_y * lp.y + self.forward_z * lp.z
    }

    #[inline]
    fn dir_to_world(&self, ld: Vec3) -> Vec3 {
        self.tangent_x * ld.x + self.bitangent_y * ld.y + self.forward_z * ld.z
    }

    fn clip_triangle(
        &self,
        verts: [&Vertex; 3],
        buf_a: &mut Vec<DecalVert>,
        buf_b: &mut Vec<DecalVert>,
        out_vertices: &mut Vec<Vertex>,
        out_indices: &mut Vec<u32>,
    ) {
        let lp0 = self.world_to_local(Vec3::from_array(verts[0].position));
        let lp1 = self.world_to_local(Vec3::from_array(verts[1].position));
        let lp2 = self.world_to_local(Vec3::from_array(verts[2].position));

        let tri_min = lp0.min(lp1).min(lp2);
        let tri_max = lp0.max(lp1).max(lp2);
        let h = self.half;
        if tri_max.x < -h.x
            || tri_min.x > h.x
            || tri_max.y < -h.y
            || tri_min.y > h.y
            || tri_max.z < -h.z
            || tri_min.z > h.z
        {
            return;
        }

        let face_cross = (lp1 - lp0).cross(lp2 - lp0);
        let area2_sq = face_cross.length_squared();
        if !area2_sq.is_finite() || area2_sq <= 1e-18 {
            return;
        }
        let tri_n = face_cross / area2_sq.sqrt();
        if tri_n.z <= -0.1 {
            return;
        }

        let local_n = |raw: [f32; 3]| -> Vec3 {
            let n = Vec3::from_array(raw);
            if n.is_finite() && n.length_squared() > 1e-12 {
                self.dir_to_local(n.normalize())
            } else {
                tri_n
            }
        };

        buf_a.clear();
        buf_a.push(DecalVert {
            pos: lp0,
            normal: local_n(verts[0].normal),
            color: verts[0].color,
        });
        buf_a.push(DecalVert {
            pos: lp1,
            normal: local_n(verts[1].normal),
            color: verts[1].color,
        });
        buf_a.push(DecalVert {
            pos: lp2,
            normal: local_n(verts[2].normal),
            color: verts[2].color,
        });

        clip_poly_plane(buf_a, buf_b, |p| p.x + h.x);
        clip_poly_plane(buf_b, buf_a, |p| h.x - p.x);
        clip_poly_plane(buf_a, buf_b, |p| p.y + h.y);
        clip_poly_plane(buf_b, buf_a, |p| h.y - p.y);
        clip_poly_plane(buf_a, buf_b, |p| p.z + h.z);
        clip_poly_plane(buf_b, buf_a, |p| h.z - p.z);

        if buf_a.len() < 3 {
            return;
        }

        let fallback_world_n = self.dir_to_world(tri_n).normalize_or(self.forward_z);
        let poly_base = usize_to_u32(out_vertices.len());
        let mut poly_verts_pushed = 0_u32;
        for dv in buf_a.iter() {
            let world_p = self.local_to_world(dv.pos) + self.offset_vec;
            let raw_wn = self.dir_to_world(dv.normal);
            let world_n = if raw_wn.is_finite() && raw_wn.length_squared() > 1e-12 {
                raw_wn.normalize()
            } else {
                fallback_world_n
            };
            let u = (dv.pos.x * self.inv_size_x + 0.5).clamp(0.0, 1.0);
            let v = (0.5 - dv.pos.y * self.inv_size_y).clamp(0.0, 1.0);
            out_vertices.push(Vertex {
                position: world_p.to_array(),
                normal: world_n.to_array(),
                uv: [u, v],
                color: dv.color,
            });
            poly_verts_pushed += 1;
        }

        for k in 1..(poly_verts_pushed - 1) {
            let i0 = poly_base;
            let i1 = poly_base + k;
            let i2 = poly_base + k + 1;
            let p0 = Vec3::from_array(out_vertices[i0 as usize].position);
            let p1 = Vec3::from_array(out_vertices[i1 as usize].position);
            let p2 = Vec3::from_array(out_vertices[i2 as usize].position);
            if (p1 - p0).cross(p2 - p0).length_squared() > 1e-16 {
                out_indices.extend([i0, i1, i2]);
            }
        }
    }
}

/// Project a surface decal onto `target` by clipping front-facing triangles against an oriented
/// bounding box (`OBB`) centered at `center`.
///
/// Builds a right-handed `OBB` frame `(tangent_x, bitangent_y, forward_z = normal.normalize())`
/// with half-extents `size * 0.5`, discards back-facing (`tri_n.z <= -0.1`) and non-overlapping
/// triangles, clips survivors via exact 6-plane Sutherland-Hodgman clipping against
/// `[-hx..hx, -hy..hy, -hz..hz]`, fan-triangulates clipped polygons, offsets vertices along
/// `forward_z * surface_offset` to avoid z-fighting, and assigns `[0..1]` `UV` coordinates
/// `(local.x / size.x + 0.5, 0.5 - local.y / size.y)`.
///
/// # Errors
/// Returns an error if `target` is invalid, any vector/scalar parameter is non-finite or
/// non-positive (`size`, `normal`), or no front-facing triangles intersect the decal volume.
pub fn project_decal(
    target: &Geometry,
    center: Vec3,
    normal: Vec3,
    up: Vec3,
    size: Vec3,
    surface_offset: f32,
) -> Result<Geometry> {
    validate_mesh_input(target, "project_decal")?;
    ensure!(center.is_finite(), "project_decal center must be finite");
    ensure!(
        normal.is_finite() && normal.length_squared() > 1e-12,
        "project_decal normal must be finite and non-zero"
    );
    ensure!(up.is_finite(), "project_decal up must be finite");
    ensure!(
        size.is_finite() && size.x > 0.0 && size.y > 0.0 && size.z > 0.0,
        "project_decal size components must be finite and positive"
    );
    ensure!(
        surface_offset.is_finite(),
        "project_decal surface_offset must be finite"
    );

    let frame = DecalFrame::new(center, normal, up, size, surface_offset);
    let mut vertices: Vec<Vertex> = Vec::new();
    let mut indices: Vec<u32> = Vec::new();
    let mut buf_a: Vec<DecalVert> = Vec::with_capacity(12);
    let mut buf_b: Vec<DecalVert> = Vec::with_capacity(12);

    for tri in target.indices.chunks_exact(3) {
        let verts = [
            &target.vertices[tri[0] as usize],
            &target.vertices[tri[1] as usize],
            &target.vertices[tri[2] as usize],
        ];
        frame.clip_triangle(verts, &mut buf_a, &mut buf_b, &mut vertices, &mut indices);
    }

    ensure!(
        !indices.is_empty(),
        "project_decal did not intersect any front-facing triangles"
    );

    Ok(Geometry { vertices, indices })
}

// ---------------------------------------------------------------------------
// Built-in 3D Extruded Geometric Vector Text (zero external fonts)
// ---------------------------------------------------------------------------

/// Inter-glyph horizontal tracking in normalized 0..100 glyph-cell units.
const TEXT_TRACKING: f64 = 12.0;
/// Space character horizontal advance in normalized 0..100 glyph-cell units.
const TEXT_SPACE_ADVANCE: f64 = 38.0;

struct GlyphComponent {
    outer: &'static [[f64; 2]],
    holes: &'static [&'static [[f64; 2]]],
}

struct GlyphDef {
    advance: f64,
    components: &'static [GlyphComponent],
}

macro_rules! glyph_solid {
    ($adv:expr, $outer:expr) => {
        GlyphDef {
            advance: $adv,
            components: &[GlyphComponent {
                outer: $outer,
                holes: &[],
            }],
        }
    };
}

macro_rules! glyph_holed {
    ($adv:expr, $outer:expr, $holes:expr) => {
        GlyphDef {
            advance: $adv,
            components: &[GlyphComponent {
                outer: $outer,
                holes: $holes,
            }],
        }
    };
}

#[allow(clippy::too_many_lines)]
const fn lookup_glyph(ch: char) -> Option<GlyphDef> {
    match ch {
        'A' => Some(glyph_holed!(
            68.0,
            &[
                [0.0, 0.0],
                [19.0, 0.0],
                [24.0, 22.0],
                [44.0, 22.0],
                [49.0, 0.0],
                [68.0, 0.0],
                [43.0, 100.0],
                [25.0, 100.0],
            ],
            &[&[[26.0, 38.0], [34.0, 74.0], [42.0, 38.0]]]
        )),
        'B' => Some(glyph_holed!(
            64.0,
            &[
                [0.0, 0.0],
                [52.0, 0.0],
                [64.0, 12.0],
                [64.0, 38.0],
                [56.0, 48.0],
                [56.0, 52.0],
                [62.0, 60.0],
                [62.0, 88.0],
                [50.0, 100.0],
                [0.0, 100.0],
            ],
            &[
                &[
                    [18.0, 60.0],
                    [18.0, 84.0],
                    [39.0, 84.0],
                    [44.0, 79.0],
                    [44.0, 65.0],
                    [39.0, 60.0],
                ],
                &[
                    [18.0, 16.0],
                    [18.0, 42.0],
                    [41.0, 42.0],
                    [46.0, 37.0],
                    [46.0, 21.0],
                    [41.0, 16.0],
                ],
            ]
        )),
        'C' => Some(glyph_solid!(
            62.0,
            &[
                [14.0, 0.0],
                [50.0, 0.0],
                [62.0, 12.0],
                [62.0, 30.0],
                [44.0, 30.0],
                [44.0, 22.0],
                [39.0, 17.0],
                [23.0, 17.0],
                [18.0, 22.0],
                [18.0, 78.0],
                [23.0, 83.0],
                [39.0, 83.0],
                [44.0, 78.0],
                [44.0, 70.0],
                [62.0, 70.0],
                [62.0, 88.0],
                [50.0, 100.0],
                [14.0, 100.0],
                [0.0, 86.0],
                [0.0, 14.0],
            ]
        )),
        'D' => Some(glyph_holed!(
            64.0,
            &[
                [0.0, 0.0],
                [48.0, 0.0],
                [64.0, 16.0],
                [64.0, 84.0],
                [48.0, 100.0],
                [0.0, 100.0],
            ],
            &[&[
                [18.0, 18.0],
                [18.0, 82.0],
                [40.0, 82.0],
                [46.0, 76.0],
                [46.0, 24.0],
                [40.0, 18.0],
            ]]
        )),
        'E' => Some(glyph_solid!(
            58.0,
            &[
                [0.0, 0.0],
                [58.0, 0.0],
                [58.0, 18.0],
                [18.0, 18.0],
                [18.0, 42.0],
                [52.0, 42.0],
                [52.0, 58.0],
                [18.0, 58.0],
                [18.0, 82.0],
                [58.0, 82.0],
                [58.0, 100.0],
                [0.0, 100.0],
            ]
        )),
        'F' => Some(glyph_solid!(
            56.0,
            &[
                [0.0, 0.0],
                [18.0, 0.0],
                [18.0, 42.0],
                [50.0, 42.0],
                [50.0, 58.0],
                [18.0, 58.0],
                [18.0, 82.0],
                [56.0, 82.0],
                [56.0, 100.0],
                [0.0, 100.0],
            ]
        )),
        'G' => Some(glyph_solid!(
            64.0,
            &[
                [14.0, 0.0],
                [50.0, 0.0],
                [64.0, 14.0],
                [64.0, 54.0],
                [34.0, 54.0],
                [34.0, 38.0],
                [46.0, 38.0],
                [46.0, 22.0],
                [41.0, 17.0],
                [23.0, 17.0],
                [18.0, 22.0],
                [18.0, 78.0],
                [23.0, 83.0],
                [41.0, 83.0],
                [46.0, 78.0],
                [46.0, 70.0],
                [64.0, 70.0],
                [64.0, 86.0],
                [50.0, 100.0],
                [14.0, 100.0],
                [0.0, 86.0],
                [0.0, 14.0],
            ]
        )),
        'H' => Some(glyph_solid!(
            64.0,
            &[
                [0.0, 0.0],
                [18.0, 0.0],
                [18.0, 41.0],
                [46.0, 41.0],
                [46.0, 0.0],
                [64.0, 0.0],
                [64.0, 100.0],
                [46.0, 100.0],
                [46.0, 59.0],
                [18.0, 59.0],
                [18.0, 100.0],
                [0.0, 100.0],
            ]
        )),
        'I' => Some(glyph_solid!(
            20.0,
            &[[0.0, 0.0], [20.0, 0.0], [20.0, 100.0], [0.0, 100.0]]
        )),
        'J' => Some(glyph_solid!(
            56.0,
            &[
                [12.0, 0.0],
                [44.0, 0.0],
                [56.0, 12.0],
                [56.0, 100.0],
                [38.0, 100.0],
                [38.0, 22.0],
                [33.0, 17.0],
                [22.0, 17.0],
                [17.0, 22.0],
                [17.0, 34.0],
                [0.0, 34.0],
                [0.0, 12.0],
            ]
        )),
        'K' => Some(glyph_solid!(
            64.0,
            &[
                [0.0, 0.0],
                [18.0, 0.0],
                [18.0, 38.0],
                [28.0, 48.0],
                [44.0, 0.0],
                [64.0, 0.0],
                [40.0, 56.0],
                [64.0, 100.0],
                [43.0, 100.0],
                [18.0, 56.0],
                [18.0, 100.0],
                [0.0, 100.0],
            ]
        )),
        'L' => Some(glyph_solid!(
            56.0,
            &[
                [0.0, 0.0],
                [56.0, 0.0],
                [56.0, 18.0],
                [18.0, 18.0],
                [18.0, 100.0],
                [0.0, 100.0],
            ]
        )),
        'M' => Some(glyph_solid!(
            78.0,
            &[
                [0.0, 0.0],
                [18.0, 0.0],
                [18.0, 66.0],
                [33.0, 26.0],
                [45.0, 26.0],
                [60.0, 66.0],
                [60.0, 0.0],
                [78.0, 0.0],
                [78.0, 100.0],
                [57.0, 100.0],
                [39.0, 50.0],
                [21.0, 100.0],
                [0.0, 100.0],
            ]
        )),
        'N' => Some(glyph_solid!(
            66.0,
            &[
                [0.0, 0.0],
                [18.0, 0.0],
                [18.0, 60.0],
                [46.0, 0.0],
                [66.0, 0.0],
                [66.0, 100.0],
                [48.0, 100.0],
                [48.0, 40.0],
                [20.0, 100.0],
                [0.0, 100.0],
            ]
        )),
        'O' => Some(glyph_holed!(
            66.0,
            &[
                [16.0, 0.0],
                [50.0, 0.0],
                [66.0, 16.0],
                [66.0, 84.0],
                [50.0, 100.0],
                [16.0, 100.0],
                [0.0, 84.0],
                [0.0, 16.0],
            ],
            &[&[
                [24.0, 18.0],
                [18.0, 24.0],
                [18.0, 76.0],
                [24.0, 82.0],
                [42.0, 82.0],
                [48.0, 76.0],
                [48.0, 24.0],
                [42.0, 18.0],
            ]]
        )),
        'P' => Some(glyph_holed!(
            62.0,
            &[
                [0.0, 0.0],
                [18.0, 0.0],
                [18.0, 42.0],
                [48.0, 42.0],
                [62.0, 56.0],
                [62.0, 86.0],
                [48.0, 100.0],
                [0.0, 100.0],
            ],
            &[&[
                [18.0, 58.0],
                [18.0, 84.0],
                [39.0, 84.0],
                [44.0, 79.0],
                [44.0, 63.0],
                [39.0, 58.0],
            ]]
        )),
        'Q' => Some(glyph_holed!(
            68.0,
            &[
                [16.0, 0.0],
                [68.0, 0.0],
                [68.0, 14.0],
                [58.0, 14.0],
                [64.0, 20.0],
                [64.0, 84.0],
                [48.0, 100.0],
                [16.0, 100.0],
                [0.0, 84.0],
                [0.0, 16.0],
            ],
            &[&[
                [24.0, 18.0],
                [18.0, 24.0],
                [18.0, 76.0],
                [24.0, 82.0],
                [40.0, 82.0],
                [46.0, 76.0],
                [46.0, 30.0],
                [36.0, 18.0],
            ]]
        )),
        'R' => Some(glyph_holed!(
            64.0,
            &[
                [0.0, 0.0],
                [18.0, 0.0],
                [18.0, 42.0],
                [31.0, 42.0],
                [45.0, 0.0],
                [64.0, 0.0],
                [49.0, 44.0],
                [62.0, 56.0],
                [62.0, 86.0],
                [48.0, 100.0],
                [0.0, 100.0],
            ],
            &[&[
                [18.0, 58.0],
                [18.0, 84.0],
                [39.0, 84.0],
                [44.0, 79.0],
                [44.0, 63.0],
                [39.0, 58.0],
            ]]
        )),
        'S' => Some(glyph_solid!(
            62.0,
            &[
                [12.0, 0.0],
                [48.0, 0.0],
                [62.0, 14.0],
                [62.0, 46.0],
                [48.0, 60.0],
                [22.0, 60.0],
                [18.0, 64.0],
                [18.0, 78.0],
                [22.0, 82.0],
                [40.0, 82.0],
                [44.0, 78.0],
                [44.0, 72.0],
                [62.0, 72.0],
                [62.0, 86.0],
                [48.0, 100.0],
                [14.0, 100.0],
                [0.0, 86.0],
                [0.0, 56.0],
                [14.0, 42.0],
                [40.0, 42.0],
                [44.0, 38.0],
                [44.0, 22.0],
                [40.0, 18.0],
                [22.0, 18.0],
                [18.0, 22.0],
                [18.0, 28.0],
                [0.0, 28.0],
                [0.0, 14.0],
            ]
        )),
        'T' => Some(glyph_solid!(
            62.0,
            &[
                [22.0, 0.0],
                [40.0, 0.0],
                [40.0, 82.0],
                [62.0, 82.0],
                [62.0, 100.0],
                [0.0, 100.0],
                [0.0, 82.0],
                [22.0, 82.0],
            ]
        )),
        'U' => Some(glyph_solid!(
            64.0,
            &[
                [14.0, 0.0],
                [50.0, 0.0],
                [64.0, 14.0],
                [64.0, 100.0],
                [46.0, 100.0],
                [46.0, 22.0],
                [41.0, 17.0],
                [23.0, 17.0],
                [18.0, 22.0],
                [18.0, 100.0],
                [0.0, 100.0],
                [0.0, 14.0],
            ]
        )),
        'V' => Some(glyph_solid!(
            66.0,
            &[
                [24.0, 0.0],
                [42.0, 0.0],
                [66.0, 100.0],
                [47.0, 100.0],
                [33.0, 30.0],
                [19.0, 100.0],
                [0.0, 100.0],
            ]
        )),
        'W' => Some(glyph_solid!(
            84.0,
            &[
                [15.0, 0.0],
                [32.0, 0.0],
                [42.0, 42.0],
                [52.0, 0.0],
                [69.0, 0.0],
                [84.0, 100.0],
                [66.0, 100.0],
                [58.0, 32.0],
                [48.0, 72.0],
                [36.0, 72.0],
                [26.0, 32.0],
                [18.0, 100.0],
                [0.0, 100.0],
            ]
        )),
        'X' => Some(glyph_solid!(
            64.0,
            &[
                [0.0, 0.0],
                [20.0, 0.0],
                [32.0, 33.0],
                [44.0, 0.0],
                [64.0, 0.0],
                [43.0, 50.0],
                [64.0, 100.0],
                [44.0, 100.0],
                [32.0, 67.0],
                [20.0, 100.0],
                [0.0, 100.0],
                [21.0, 50.0],
            ]
        )),
        'Y' => Some(glyph_solid!(
            66.0,
            &[
                [24.0, 0.0],
                [42.0, 0.0],
                [42.0, 44.0],
                [66.0, 100.0],
                [46.0, 100.0],
                [33.0, 64.0],
                [20.0, 100.0],
                [0.0, 100.0],
                [24.0, 44.0],
            ]
        )),
        'Z' => Some(glyph_solid!(
            62.0,
            &[
                [0.0, 0.0],
                [62.0, 0.0],
                [62.0, 18.0],
                [23.0, 18.0],
                [62.0, 82.0],
                [62.0, 100.0],
                [0.0, 100.0],
                [0.0, 82.0],
                [39.0, 82.0],
                [0.0, 18.0],
            ]
        )),
        '0' => Some(glyph_holed!(
            62.0,
            &[
                [15.0, 0.0],
                [47.0, 0.0],
                [62.0, 15.0],
                [62.0, 85.0],
                [47.0, 100.0],
                [15.0, 100.0],
                [0.0, 85.0],
                [0.0, 15.0],
            ],
            &[&[
                [23.0, 18.0],
                [18.0, 23.0],
                [18.0, 77.0],
                [23.0, 82.0],
                [39.0, 82.0],
                [44.0, 77.0],
                [44.0, 23.0],
                [39.0, 18.0],
            ]]
        )),
        '1' => Some(glyph_solid!(
            46.0,
            &[
                [2.0, 0.0],
                [46.0, 0.0],
                [46.0, 17.0],
                [33.0, 17.0],
                [33.0, 100.0],
                [16.0, 100.0],
                [0.0, 84.0],
                [0.0, 68.0],
                [15.0, 81.0],
                [15.0, 17.0],
                [2.0, 17.0],
            ]
        )),
        '2' => Some(glyph_solid!(
            62.0,
            &[
                [0.0, 0.0],
                [62.0, 0.0],
                [62.0, 18.0],
                [25.0, 18.0],
                [62.0, 55.0],
                [62.0, 86.0],
                [48.0, 100.0],
                [14.0, 100.0],
                [0.0, 86.0],
                [0.0, 70.0],
                [18.0, 70.0],
                [18.0, 78.0],
                [23.0, 83.0],
                [39.0, 83.0],
                [44.0, 78.0],
                [44.0, 62.0],
                [0.0, 18.0],
            ]
        )),
        '3' => Some(glyph_solid!(
            62.0,
            &[
                [14.0, 0.0],
                [48.0, 0.0],
                [62.0, 14.0],
                [62.0, 42.0],
                [52.0, 50.0],
                [62.0, 58.0],
                [62.0, 86.0],
                [48.0, 100.0],
                [14.0, 100.0],
                [0.0, 86.0],
                [0.0, 72.0],
                [18.0, 72.0],
                [18.0, 78.0],
                [23.0, 83.0],
                [39.0, 83.0],
                [44.0, 78.0],
                [44.0, 62.0],
                [39.0, 58.0],
                [22.0, 58.0],
                [22.0, 42.0],
                [39.0, 42.0],
                [44.0, 38.0],
                [44.0, 22.0],
                [39.0, 17.0],
                [23.0, 17.0],
                [18.0, 22.0],
                [18.0, 28.0],
                [0.0, 28.0],
                [0.0, 14.0],
            ]
        )),
        '4' => Some(glyph_holed!(
            66.0,
            &[
                [36.0, 0.0],
                [54.0, 0.0],
                [54.0, 24.0],
                [66.0, 24.0],
                [66.0, 42.0],
                [54.0, 42.0],
                [54.0, 100.0],
                [34.0, 100.0],
                [0.0, 42.0],
                [0.0, 24.0],
                [36.0, 24.0],
            ],
            &[&[[19.0, 42.0], [36.0, 73.0], [36.0, 42.0]]]
        )),
        '5' => Some(glyph_solid!(
            62.0,
            &[
                [14.0, 0.0],
                [48.0, 0.0],
                [62.0, 14.0],
                [62.0, 52.0],
                [48.0, 66.0],
                [19.0, 66.0],
                [19.0, 82.0],
                [60.0, 82.0],
                [60.0, 100.0],
                [1.0, 100.0],
                [1.0, 48.0],
                [40.0, 48.0],
                [44.0, 44.0],
                [44.0, 22.0],
                [39.0, 17.0],
                [23.0, 17.0],
                [18.0, 22.0],
                [18.0, 28.0],
                [0.0, 28.0],
                [0.0, 14.0],
            ]
        )),
        '6' => Some(glyph_holed!(
            62.0,
            &[
                [14.0, 0.0],
                [48.0, 0.0],
                [62.0, 14.0],
                [62.0, 48.0],
                [48.0, 62.0],
                [18.0, 62.0],
                [18.0, 78.0],
                [23.0, 83.0],
                [40.0, 83.0],
                [44.0, 79.0],
                [44.0, 74.0],
                [62.0, 74.0],
                [62.0, 86.0],
                [48.0, 100.0],
                [14.0, 100.0],
                [0.0, 86.0],
                [0.0, 14.0],
            ],
            &[&[
                [23.0, 17.0],
                [18.0, 22.0],
                [18.0, 40.0],
                [23.0, 45.0],
                [39.0, 45.0],
                [44.0, 40.0],
                [44.0, 22.0],
                [39.0, 17.0],
            ]]
        )),
        '7' => Some(glyph_solid!(
            60.0,
            &[
                [14.0, 0.0],
                [34.0, 0.0],
                [60.0, 82.0],
                [60.0, 100.0],
                [0.0, 100.0],
                [0.0, 82.0],
                [40.0, 82.0],
            ]
        )),
        '8' => Some(glyph_holed!(
            62.0,
            &[
                [14.0, 0.0],
                [48.0, 0.0],
                [62.0, 14.0],
                [62.0, 41.0],
                [53.0, 50.0],
                [62.0, 59.0],
                [62.0, 86.0],
                [48.0, 100.0],
                [14.0, 100.0],
                [0.0, 86.0],
                [0.0, 59.0],
                [9.0, 50.0],
                [0.0, 41.0],
                [0.0, 14.0],
            ],
            &[
                &[
                    [23.0, 59.0],
                    [18.0, 64.0],
                    [18.0, 78.0],
                    [23.0, 83.0],
                    [39.0, 83.0],
                    [44.0, 78.0],
                    [44.0, 64.0],
                    [39.0, 59.0],
                ],
                &[
                    [23.0, 17.0],
                    [18.0, 22.0],
                    [18.0, 36.0],
                    [23.0, 41.0],
                    [39.0, 41.0],
                    [44.0, 36.0],
                    [44.0, 22.0],
                    [39.0, 17.0],
                ],
            ]
        )),
        '9' => Some(glyph_holed!(
            62.0,
            &[
                [14.0, 0.0],
                [48.0, 0.0],
                [62.0, 14.0],
                [62.0, 86.0],
                [48.0, 100.0],
                [14.0, 100.0],
                [0.0, 86.0],
                [0.0, 52.0],
                [14.0, 38.0],
                [44.0, 38.0],
                [44.0, 22.0],
                [39.0, 17.0],
                [22.0, 17.0],
                [18.0, 21.0],
                [18.0, 26.0],
                [0.0, 26.0],
                [0.0, 14.0],
            ],
            &[&[
                [23.0, 55.0],
                [18.0, 60.0],
                [18.0, 78.0],
                [23.0, 83.0],
                [39.0, 83.0],
                [44.0, 78.0],
                [44.0, 60.0],
                [39.0, 55.0],
            ]]
        )),
        '-' => Some(glyph_solid!(
            46.0,
            &[[0.0, 41.0], [46.0, 41.0], [46.0, 59.0], [0.0, 59.0]]
        )),
        '.' => Some(glyph_solid!(
            20.0,
            &[[0.0, 0.0], [20.0, 0.0], [20.0, 20.0], [0.0, 20.0]]
        )),
        '!' => Some(GlyphDef {
            advance: 22.0,
            components: &[
                GlyphComponent {
                    outer: &[[1.0, 30.0], [21.0, 30.0], [21.0, 100.0], [1.0, 100.0]],
                    holes: &[],
                },
                GlyphComponent {
                    outer: &[[1.0, 0.0], [21.0, 0.0], [21.0, 20.0], [1.0, 20.0]],
                    holes: &[],
                },
            ],
        }),
        '?' => Some(GlyphDef {
            advance: 60.0,
            components: &[
                GlyphComponent {
                    outer: &[
                        [21.0, 30.0],
                        [39.0, 30.0],
                        [39.0, 44.0],
                        [60.0, 60.0],
                        [60.0, 86.0],
                        [46.0, 100.0],
                        [14.0, 100.0],
                        [0.0, 86.0],
                        [0.0, 70.0],
                        [18.0, 70.0],
                        [18.0, 78.0],
                        [23.0, 83.0],
                        [37.0, 83.0],
                        [42.0, 78.0],
                        [42.0, 66.0],
                        [21.0, 50.0],
                    ],
                    holes: &[],
                },
                GlyphComponent {
                    outer: &[[20.0, 0.0], [40.0, 0.0], [40.0, 20.0], [20.0, 20.0]],
                    holes: &[],
                },
            ],
        }),
        ':' => Some(GlyphDef {
            advance: 22.0,
            components: &[
                GlyphComponent {
                    outer: &[[1.0, 14.0], [21.0, 14.0], [21.0, 34.0], [1.0, 34.0]],
                    holes: &[],
                },
                GlyphComponent {
                    outer: &[[1.0, 62.0], [21.0, 62.0], [21.0, 82.0], [1.0, 82.0]],
                    holes: &[],
                },
            ],
        }),
        '/' => Some(glyph_solid!(
            52.0,
            &[[0.0, 0.0], [18.0, 0.0], [52.0, 100.0], [34.0, 100.0]]
        )),
        '+' => Some(glyph_solid!(
            56.0,
            &[
                [19.0, 22.0],
                [37.0, 22.0],
                [37.0, 41.0],
                [56.0, 41.0],
                [56.0, 59.0],
                [37.0, 59.0],
                [37.0, 78.0],
                [19.0, 78.0],
                [19.0, 59.0],
                [0.0, 59.0],
                [0.0, 41.0],
                [19.0, 41.0],
            ]
        )),
        '_' => Some(glyph_solid!(
            60.0,
            &[[0.0, 0.0], [60.0, 0.0], [60.0, 16.0], [0.0, 16.0]]
        )),
        '#' => Some(glyph_holed!(
            70.0,
            &[
                [14.0, 0.0],
                [28.0, 0.0],
                [28.0, 24.0],
                [42.0, 24.0],
                [42.0, 0.0],
                [56.0, 0.0],
                [56.0, 24.0],
                [70.0, 24.0],
                [70.0, 38.0],
                [56.0, 38.0],
                [56.0, 62.0],
                [70.0, 62.0],
                [70.0, 76.0],
                [56.0, 76.0],
                [56.0, 100.0],
                [42.0, 100.0],
                [42.0, 76.0],
                [28.0, 76.0],
                [28.0, 100.0],
                [14.0, 100.0],
                [14.0, 76.0],
                [0.0, 76.0],
                [0.0, 62.0],
                [14.0, 62.0],
                [14.0, 38.0],
                [0.0, 38.0],
                [0.0, 24.0],
                [14.0, 24.0],
            ],
            &[&[[28.0, 38.0], [28.0, 62.0], [42.0, 62.0], [42.0, 38.0]]]
        )),
        '&' => Some(glyph_holed!(
            68.0,
            &[
                [12.0, 0.0],
                [40.0, 0.0],
                [49.0, 10.0],
                [55.0, 0.0],
                [68.0, 0.0],
                [68.0, 14.0],
                [58.0, 24.0],
                [68.0, 42.0],
                [68.0, 52.0],
                [52.0, 52.0],
                [46.0, 39.0],
                [32.0, 55.0],
                [46.0, 68.0],
                [46.0, 88.0],
                [34.0, 100.0],
                [14.0, 100.0],
                [2.0, 88.0],
                [2.0, 68.0],
                [13.0, 56.0],
                [0.0, 42.0],
                [0.0, 12.0],
            ],
            &[
                &[
                    [16.0, 69.0],
                    [16.0, 83.0],
                    [20.0, 86.0],
                    [28.0, 86.0],
                    [32.0, 83.0],
                    [32.0, 69.0],
                    [28.0, 66.0],
                    [20.0, 66.0],
                ],
                &[
                    [19.0, 15.0],
                    [15.0, 19.0],
                    [15.0, 36.0],
                    [22.0, 43.0],
                    [39.0, 25.0],
                    [33.0, 15.0],
                ],
            ]
        )),
        '%' => Some(GlyphDef {
            advance: 74.0,
            components: &[
                GlyphComponent {
                    outer: &[[12.0, 0.0], [26.0, 0.0], [62.0, 100.0], [48.0, 100.0]],
                    holes: &[],
                },
                GlyphComponent {
                    outer: &[
                        [7.0, 64.0],
                        [25.0, 64.0],
                        [32.0, 71.0],
                        [32.0, 93.0],
                        [25.0, 100.0],
                        [7.0, 100.0],
                        [0.0, 93.0],
                        [0.0, 71.0],
                    ],
                    holes: &[&[[10.0, 74.0], [10.0, 90.0], [22.0, 90.0], [22.0, 74.0]]],
                },
                GlyphComponent {
                    outer: &[
                        [49.0, 0.0],
                        [67.0, 0.0],
                        [74.0, 7.0],
                        [74.0, 29.0],
                        [67.0, 36.0],
                        [49.0, 36.0],
                        [42.0, 29.0],
                        [42.0, 7.0],
                    ],
                    holes: &[&[[52.0, 10.0], [52.0, 26.0], [64.0, 26.0], [64.0, 10.0]]],
                },
            ],
        }),
        '=' => Some(GlyphDef {
            advance: 56.0,
            components: &[
                GlyphComponent {
                    outer: &[[0.0, 28.0], [56.0, 28.0], [56.0, 44.0], [0.0, 44.0]],
                    holes: &[],
                },
                GlyphComponent {
                    outer: &[[0.0, 56.0], [56.0, 56.0], [56.0, 72.0], [0.0, 72.0]],
                    holes: &[],
                },
            ],
        }),
        ',' => Some(glyph_solid!(
            24.0,
            &[
                [0.0, 0.0],
                [12.0, 0.0],
                [22.0, 14.0],
                [22.0, 28.0],
                [4.0, 28.0],
                [4.0, 14.0],
                [9.0, 14.0],
            ]
        )),
        '(' => Some(glyph_solid!(
            34.0,
            &[
                [18.0, 0.0],
                [34.0, 0.0],
                [18.0, 24.0],
                [18.0, 76.0],
                [34.0, 100.0],
                [18.0, 100.0],
                [0.0, 74.0],
                [0.0, 26.0],
            ]
        )),
        ')' => Some(glyph_solid!(
            34.0,
            &[
                [0.0, 0.0],
                [16.0, 0.0],
                [34.0, 26.0],
                [34.0, 74.0],
                [16.0, 100.0],
                [0.0, 100.0],
                [16.0, 76.0],
                [16.0, 24.0],
            ]
        )),
        _ => None,
    }
}

const fn glyph_kerning(prev: char, curr: char) -> f64 {
    match (prev, curr) {
        ('A' | 'L', 'V' | 'W' | 'Y' | 'T') | ('V' | 'W' | 'Y' | 'T', 'A') => -8.0,
        ('T', 'O' | '0') | ('O' | '0', 'T') | ('P' | 'F', 'A') => -5.0,
        ('Y' | 'K' | 'V', 'O' | '0')
        | ('O' | '0', 'Y' | 'V' | '.')
        | ('.', '0' | '5')
        | ('1' | '7' | 'F' | 'P' | 'T' | 'V' | 'Y', '.')
        | ('7', '4')
        | ('1', '1') => -4.0,
        _ => 0.0,
    }
}

#[inline]
fn cross_2d(a: DVec2, b: DVec2) -> f64 {
    a.x * b.y - a.y * b.x
}

fn signed_area_2d(poly: &[DVec2]) -> f64 {
    let n = poly.len();
    if n < 3 {
        return 0.0;
    }
    let mut sum = 0.0;
    for i in 0..n {
        sum += cross_2d(poly[i], poly[(i + 1) % n]);
    }
    0.5 * sum
}

fn compute_loop_inward_miters(loop_pts: &[DVec2]) -> Vec<DVec2> {
    let n = loop_pts.len();
    let mut miters = Vec::with_capacity(n);
    for i in 0..n {
        let prev = loop_pts[(i + n - 1) % n];
        let curr = loop_pts[i];
        let next = loop_pts[(i + 1) % n];
        let e0 = (curr - prev).normalize_or(DVec2::X);
        let e1 = (next - curr).normalize_or(DVec2::X);
        let n0 = DVec2::new(-e0.y, e0.x);
        let n1 = DVec2::new(-e1.y, e1.x);
        let denom = 1.0 + n0.dot(n1);
        let m = if denom > 1e-4 {
            let raw = (n0 + n1) / denom;
            let len = raw.length();
            if len > 2.5 { raw * (2.5 / len) } else { raw }
        } else {
            n1
        };
        miters.push(m);
    }
    miters
}

fn point_to_segment_dist_sq(p: DVec2, a: DVec2, b: DVec2) -> f64 {
    let ab = b - a;
    let len_sq = ab.length_squared();
    if len_sq <= 1e-24 {
        return p.distance_squared(a);
    }
    let t = ((p - a).dot(ab) / len_sq).clamp(0.0, 1.0);
    p.distance_squared(a + ab * t)
}

fn segments_intersect_strict(a: DVec2, b: DVec2, c: DVec2, d: DVec2) -> bool {
    let d1 = cross_2d(b - a, c - a);
    let d2 = cross_2d(b - a, d - a);
    let d3 = cross_2d(d - c, a - c);
    let d4 = cross_2d(d - c, b - c);
    ((d1 > 1e-12 && d2 < -1e-12) || (d1 < -1e-12 && d2 > 1e-12))
        && ((d3 > 1e-12 && d4 < -1e-12) || (d3 < -1e-12 && d4 > 1e-12))
}

fn loop_is_simple(loop_pts: &[DVec2]) -> bool {
    let n = loop_pts.len();
    if n < 3 {
        return false;
    }
    for i in 0..n {
        let a = loop_pts[i];
        let b = loop_pts[(i + 1) % n];
        if a.distance_squared(b) <= 1e-14 {
            return false;
        }
        for j in (i + 2)..n {
            if i == 0 && j + 1 == n {
                continue;
            }
            if segments_intersect_strict(a, b, loop_pts[j], loop_pts[(j + 1) % n]) {
                return false;
            }
        }
    }
    true
}

fn loops_do_not_intersect(a: &[DVec2], b: &[DVec2]) -> bool {
    for i in 0..a.len() {
        let a0 = a[i];
        let a1 = a[(i + 1) % a.len()];
        for j in 0..b.len() {
            let b0 = b[j];
            let b1 = b[(j + 1) % b.len()];
            if segments_intersect_strict(a0, a1, b0, b1) {
                return false;
            }
        }
    }
    true
}

fn point_in_poly_2d(p: DVec2, poly: &[DVec2]) -> bool {
    let mut inside = false;
    let n = poly.len();
    for i in 0..n {
        let a = poly[i];
        let b = poly[(i + 1) % n];
        if (a.y > p.y) != (b.y > p.y) {
            let x_int = a.x + (p.y - a.y) * (b.x - a.x) / (b.y - a.y);
            if p.x < x_int {
                inside = !inside;
            }
        }
    }
    inside
}

fn compute_safe_glyph_inset(
    outer: &[DVec2],
    outer_miters: &[DVec2],
    holes: &[Vec<DVec2>],
    hole_miters: &[Vec<DVec2>],
    requested: f64,
) -> f64 {
    if requested <= 1e-9 {
        return 0.0;
    }
    let mut max_inset = requested;

    let cap_edge_shrink = |pts: &[DVec2], miters: &[DVec2], limit: &mut f64| {
        let n = pts.len();
        for i in 0..n {
            let next = (i + 1) % n;
            let edge = pts[next] - pts[i];
            let len = edge.length();
            if len <= 1e-12 {
                *limit = 0.0;
                return;
            }
            let dir = edge / len;
            let shrink_rate = miters[i].dot(dir) - miters[next].dot(dir);
            if shrink_rate > 1e-6 {
                *limit = (*limit).min(0.42 * len / shrink_rate);
            }
        }
    };

    cap_edge_shrink(outer, outer_miters, &mut max_inset);
    for (h, hm) in holes.iter().zip(hole_miters) {
        cap_edge_shrink(h, hm, &mut max_inset);
        for &hp in h {
            for i in 0..outer.len() {
                let d = point_to_segment_dist_sq(hp, outer[i], outer[(i + 1) % outer.len()]).sqrt();
                max_inset = max_inset.min(d * 0.35);
            }
        }
    }
    for i in 0..holes.len() {
        for j in (i + 1)..holes.len() {
            for &hp in &holes[i] {
                for k in 0..holes[j].len() {
                    let d = point_to_segment_dist_sq(
                        hp,
                        holes[j][k],
                        holes[j][(k + 1) % holes[j].len()],
                    )
                    .sqrt();
                    max_inset = max_inset.min(d * 0.35);
                }
            }
        }
    }

    let mut candidate = max_inset;
    for _ in 0..8 {
        if candidate <= 1e-6 {
            return 0.0;
        }
        let test_outer: Vec<DVec2> = outer
            .iter()
            .zip(outer_miters)
            .map(|(&p, &m)| p + m * candidate)
            .collect();
        let mut valid = signed_area_2d(&test_outer) > 1e-10 && loop_is_simple(&test_outer);
        if valid {
            let test_holes: Vec<Vec<DVec2>> = holes
                .iter()
                .zip(hole_miters)
                .map(|(h, hm)| h.iter().zip(hm).map(|(&p, &m)| p + m * candidate).collect())
                .collect();
            for (idx, th) in test_holes.iter().enumerate() {
                if signed_area_2d(th) >= -1e-10
                    || !loop_is_simple(th)
                    || !loops_do_not_intersect(&test_outer, th)
                    || !th.iter().all(|&p| point_in_poly_2d(p, &test_outer))
                {
                    valid = false;
                    break;
                }
                for other in &test_holes[(idx + 1)..] {
                    if !loops_do_not_intersect(th, other) {
                        valid = false;
                        break;
                    }
                }
                if !valid {
                    break;
                }
            }
        }
        if valid {
            return candidate;
        }
        candidate *= 0.5;
    }
    0.0
}

fn point_in_triangle_2d(p: DVec2, a: DVec2, b: DVec2, c: DVec2) -> bool {
    let c0 = cross_2d(b - a, p - a);
    let c1 = cross_2d(c - b, p - b);
    let c2 = cross_2d(a - c, p - c);
    let all_non_neg = c0 >= -1e-12 && c1 >= -1e-12 && c2 >= -1e-12;
    let all_non_pos = c0 <= 1e-12 && c1 <= 1e-12 && c2 <= 1e-12;
    all_non_neg || all_non_pos
}

fn find_hole_bridge_vertex(ring: &[(DVec2, usize)], m_pt: DVec2) -> usize {
    let rlen = ring.len();
    let mut best_ix = f64::INFINITY;
    let mut best_p_idx = 0_usize;
    let mut exact_hit = false;

    for i in 0..rlen {
        let next = (i + 1) % rlen;
        let a = ring[i].0;
        let b = ring[next].0;
        if (a.y - m_pt.y).abs() <= 1e-10 && (b.y - m_pt.y).abs() <= 1e-10 {
            for (cand_idx, cand_pt) in [(i, a), (next, b)] {
                if cand_pt.x >= m_pt.x - 1e-10 && cand_pt.x < best_ix - 1e-10 {
                    best_ix = cand_pt.x;
                    best_p_idx = cand_idx;
                    exact_hit = true;
                }
            }
            continue;
        }
        if (a.y <= m_pt.y && b.y >= m_pt.y) || (b.y <= m_pt.y && a.y >= m_pt.y) {
            let denom = b.y - a.y;
            if denom.abs() <= 1e-14 {
                continue;
            }
            let t = ((m_pt.y - a.y) / denom).clamp(0.0, 1.0);
            let ix = a.x + t * (b.x - a.x);
            if ix < m_pt.x - 1e-10 {
                continue;
            }
            let is_vert = t <= 1e-9 || t >= 1.0 - 1e-9;
            if ix < best_ix - 1e-10 || ((ix - best_ix).abs() <= 1e-10 && is_vert && !exact_hit) {
                best_ix = ix;
                exact_hit = is_vert;
                best_p_idx = if t <= 1e-9 {
                    i
                } else if t >= 1.0 - 1e-9 {
                    next
                } else if a.x >= b.x {
                    i
                } else {
                    next
                };
            }
        }
    }

    let mut vis_idx = best_p_idx;
    if !exact_hit {
        let hit_pt = DVec2::new(best_ix, m_pt.y);
        let p_pt = ring[best_p_idx].0;
        let mut best_tan = f64::INFINITY;
        let mut best_dist_sq = f64::INFINITY;
        for (cand_idx, &(cand_pt, _)) in ring.iter().enumerate() {
            if cand_idx == best_p_idx
                || cand_pt.distance_squared(p_pt) <= 1e-18
                || cand_pt.distance_squared(m_pt) <= 1e-18
                || cand_pt.x < m_pt.x - 1e-10
            {
                continue;
            }
            if point_in_triangle_2d(cand_pt, m_pt, hit_pt, p_pt) {
                let dx = (cand_pt.x - m_pt.x).max(1e-12);
                let tan_angle = (cand_pt.y - m_pt.y).abs() / dx;
                let dist_sq = cand_pt.distance_squared(m_pt);
                if tan_angle < best_tan - 1e-10
                    || ((tan_angle - best_tan).abs() <= 1e-10 && dist_sq < best_dist_sq)
                {
                    best_tan = tan_angle;
                    best_dist_sq = dist_sq;
                    vis_idx = cand_idx;
                }
            }
        }
    }
    vis_idx
}

/// Splice CW holes into a CCW outer loop via mutually visible Eberly bridge edges, preserving
/// original vertex IDs so cap triangulation produces zero duplicate boundary vertices.
fn bridge_holes_into_outer(
    outer: &[DVec2],
    holes: &[Vec<DVec2>],
) -> (Vec<DVec2>, Vec<(DVec2, usize)>) {
    let mut all_points: Vec<DVec2> = outer.to_vec();
    let mut ring: Vec<(DVec2, usize)> =
        outer.iter().enumerate().map(|(idx, &p)| (p, idx)).collect();

    if holes.is_empty() {
        return (all_points, ring);
    }

    let mut hole_order: Vec<(usize, usize, f64)> = holes
        .iter()
        .enumerate()
        .map(|(h_idx, h)| {
            let (m_idx, max_x) = h
                .iter()
                .enumerate()
                .max_by(|(_, a), (_, b)| a.x.total_cmp(&b.x))
                .map_or((0, f64::NEG_INFINITY), |(i, p)| (i, p.x));
            (h_idx, m_idx, max_x)
        })
        .collect();
    hole_order.sort_by(|a, b| b.2.total_cmp(&a.2));

    let mut hole_bases = vec![0_usize; holes.len()];
    for (h_idx, h) in holes.iter().enumerate() {
        hole_bases[h_idx] = all_points.len();
        all_points.extend_from_slice(h);
    }

    for (h_idx, m_idx, _) in hole_order {
        let hole = &holes[h_idx];
        let hole_base = hole_bases[h_idx];
        let vis_idx = find_hole_bridge_vertex(&ring, hole[m_idx]);

        let mut next_ring = Vec::with_capacity(ring.len() + hole.len() + 2);
        next_ring.extend_from_slice(&ring[..=vis_idx]);
        for step in 0..=hole.len() {
            let k = (m_idx + step) % hole.len();
            next_ring.push((hole[k], hole_base + k));
        }
        next_ring.extend_from_slice(&ring[vis_idx..]);
        ring = next_ring;
    }

    (all_points, ring)
}

fn ear_clip_ring(ring: &[(DVec2, usize)]) -> Result<Vec<[usize; 3]>> {
    let mut work: Vec<(DVec2, usize)> = ring.to_vec();
    let mut tris = Vec::with_capacity(work.len().saturating_sub(2));
    let mut guard = work.len().saturating_mul(work.len()).max(32);

    while work.len() > 3 && guard > 0 {
        guard -= 1;
        let n = work.len();
        let mut clipped = false;
        for i in 0..n {
            let prev = work[(i + n - 1) % n];
            let curr = work[i];
            let next = work[(i + 1) % n];
            let area2 = cross_2d(curr.0 - prev.0, next.0 - prev.0);
            if area2 <= 1e-14 {
                continue;
            }
            let mut contains_other = false;
            for (k, &(pt, _)) in work.iter().enumerate() {
                if k == i || k == (i + n - 1) % n || k == (i + 1) % n {
                    continue;
                }
                if pt.distance_squared(prev.0) <= 1e-18
                    || pt.distance_squared(curr.0) <= 1e-18
                    || pt.distance_squared(next.0) <= 1e-18
                {
                    continue;
                }
                if point_in_triangle_2d(pt, prev.0, curr.0, next.0) {
                    contains_other = true;
                    break;
                }
            }
            if !contains_other {
                if prev.1 != curr.1 && curr.1 != next.1 && next.1 != prev.1 {
                    tris.push([prev.1, curr.1, next.1]);
                }
                work.remove(i);
                clipped = true;
                break;
            }
        }
        if !clipped {
            // Drop any zero-area bridge spike or collinear vertex to keep progressing.
            let mut removed = false;
            for i in 0..work.len() {
                let prev = work[(i + work.len() - 1) % work.len()];
                let curr = work[i];
                let next = work[(i + 1) % work.len()];
                if cross_2d(curr.0 - prev.0, next.0 - prev.0).abs() <= 1e-14 {
                    work.remove(i);
                    removed = true;
                    break;
                }
            }
            if !removed {
                bail!("generate_text_3d ear-clipping failed on glyph contour");
            }
        }
    }

    if work.len() == 3 {
        let (a, b, c) = (work[0], work[1], work[2]);
        if cross_2d(b.0 - a.0, c.0 - a.0) > 1e-14 && a.1 != b.1 && b.1 != c.1 && c.1 != a.1 {
            tris.push([a.1, b.1, c.1]);
        }
    }
    ensure!(
        !tris.is_empty(),
        "generate_text_3d glyph triangulation produced zero cap triangles"
    );
    Ok(tris)
}

fn emit_contour_ring_strip(
    front_loop: &[DVec2],
    front_z: f64,
    back_loop: &[DVec2],
    back_z: f64,
    vertices: &mut Vec<Vertex>,
    indices: &mut Vec<u32>,
) {
    let n = front_loop.len();
    for i in 0..n {
        let next = (i + 1) % n;
        let p00 = DVec3::new(front_loop[i].x, front_loop[i].y, front_z);
        let p10 = DVec3::new(front_loop[next].x, front_loop[next].y, front_z);
        let p11 = DVec3::new(back_loop[next].x, back_loop[next].y, back_z);
        let p01 = DVec3::new(back_loop[i].x, back_loop[i].y, back_z);

        let n_vec = (p01 - p00).cross(p11 - p00);
        let normal = if n_vec.length_squared() > 1e-24 {
            n_vec.normalize().as_vec3().to_array()
        } else {
            let alt = (p11 - p00).cross(p10 - p00);
            if alt.length_squared() > 1e-24 {
                alt.normalize().as_vec3().to_array()
            } else {
                [0.0, 1.0, 0.0]
            }
        };

        let base = usize_to_u32(vertices.len());
        vertices.push(Vertex {
            position: [f64_to_f32(p00.x), f64_to_f32(p00.y), f64_to_f32(p00.z)],
            normal,
            uv: [0.0, 0.0],
            color: [1.0, 1.0, 1.0, 1.0],
        });
        vertices.push(Vertex {
            position: [f64_to_f32(p01.x), f64_to_f32(p01.y), f64_to_f32(p01.z)],
            normal,
            uv: [0.0, 1.0],
            color: [1.0, 1.0, 1.0, 1.0],
        });
        vertices.push(Vertex {
            position: [f64_to_f32(p11.x), f64_to_f32(p11.y), f64_to_f32(p11.z)],
            normal,
            uv: [1.0, 1.0],
            color: [1.0, 1.0, 1.0, 1.0],
        });
        vertices.push(Vertex {
            position: [f64_to_f32(p10.x), f64_to_f32(p10.y), f64_to_f32(p10.z)],
            normal,
            uv: [1.0, 0.0],
            color: [1.0, 1.0, 1.0, 1.0],
        });
        indices.extend([base, base + 1, base + 2, base, base + 2, base + 3]);
    }
}

fn emit_glyph_caps(
    cap_pts: &[DVec2],
    cap_tris: &[[usize; 3]],
    half_z: f64,
    vertices: &mut Vec<Vertex>,
    indices: &mut Vec<u32>,
) {
    let front_base = usize_to_u32(vertices.len());
    for &p in cap_pts {
        vertices.push(Vertex {
            position: [f64_to_f32(p.x), f64_to_f32(p.y), f64_to_f32(half_z)],
            normal: [0.0, 0.0, 1.0],
            uv: [0.0, 0.0],
            color: [1.0, 1.0, 1.0, 1.0],
        });
    }
    for &[a, b, c] in cap_tris {
        indices.extend([
            front_base + usize_to_u32(a),
            front_base + usize_to_u32(b),
            front_base + usize_to_u32(c),
        ]);
    }

    let back_base = usize_to_u32(vertices.len());
    for &p in cap_pts {
        vertices.push(Vertex {
            position: [f64_to_f32(p.x), f64_to_f32(p.y), f64_to_f32(-half_z)],
            normal: [0.0, 0.0, -1.0],
            uv: [0.0, 0.0],
            color: [1.0, 1.0, 1.0, 1.0],
        });
    }
    for &[a, b, c] in cap_tris {
        indices.extend([
            back_base + usize_to_u32(a),
            back_base + usize_to_u32(c),
            back_base + usize_to_u32(b),
        ]);
    }
}

fn extrude_glyph_component(
    comp: &GlyphComponent,
    x_offset: f64,
    scale: f64,
    depth: f64,
    bevel: f64,
    vertices: &mut Vec<Vertex>,
    indices: &mut Vec<u32>,
) -> Result<()> {
    let outer: Vec<DVec2> = comp
        .outer
        .iter()
        .map(|&[x, y]| DVec2::new((x + x_offset) * scale, y * scale))
        .collect();
    let holes: Vec<Vec<DVec2>> = comp
        .holes
        .iter()
        .map(|h| {
            h.iter()
                .map(|&[x, y]| DVec2::new((x + x_offset) * scale, y * scale))
                .collect()
        })
        .collect();

    let half_z = depth * 0.5;
    let outer_miters = compute_loop_inward_miters(&outer);
    let hole_miters: Vec<Vec<DVec2>> = holes
        .iter()
        .map(|h| compute_loop_inward_miters(h))
        .collect();

    let req_bevel_z = bevel.min(half_z * 0.84);
    let req_inset = bevel.min(req_bevel_z * 1.5);
    let eff_inset = if req_bevel_z > 1e-6 && req_inset > 1e-6 {
        compute_safe_glyph_inset(&outer, &outer_miters, &holes, &hole_miters, req_inset)
    } else {
        0.0
    };
    let eff_bevel_z = if eff_inset > 1e-6 {
        req_bevel_z.min(eff_inset * 1.5).min(half_z * 0.84)
    } else {
        0.0
    };

    let (cap_outer, cap_holes): (Vec<DVec2>, Vec<Vec<DVec2>>) = if eff_inset > 1e-6 {
        let co = outer
            .iter()
            .zip(&outer_miters)
            .map(|(&p, &m)| p + m * eff_inset)
            .collect();
        let ch = holes
            .iter()
            .zip(&hole_miters)
            .map(|(h, hm)| h.iter().zip(hm).map(|(&p, &m)| p + m * eff_inset).collect())
            .collect();
        (co, ch)
    } else {
        (outer.clone(), holes.clone())
    };

    let (cap_pts, merged_ring) = bridge_holes_into_outer(&cap_outer, &cap_holes);
    let cap_tris = ear_clip_ring(&merged_ring)?;
    emit_glyph_caps(&cap_pts, &cap_tris, half_z, vertices, indices);

    // Side walls + optional front/back bevel strips for outer contour and every hole.
    let emit_all_strips = |base_loop: &[DVec2],
                           inset_loop: &[DVec2],
                           verts: &mut Vec<Vertex>,
                           idxs: &mut Vec<u32>| {
        if eff_inset > 1e-6 && eff_bevel_z > 1e-6 {
            let front_bevel_z = half_z - eff_bevel_z;
            let back_bevel_z = -half_z + eff_bevel_z;
            emit_contour_ring_strip(inset_loop, half_z, base_loop, front_bevel_z, verts, idxs);
            emit_contour_ring_strip(
                base_loop,
                front_bevel_z,
                base_loop,
                back_bevel_z,
                verts,
                idxs,
            );
            emit_contour_ring_strip(base_loop, back_bevel_z, inset_loop, -half_z, verts, idxs);
        } else {
            emit_contour_ring_strip(base_loop, half_z, base_loop, -half_z, verts, idxs);
        }
    };

    emit_all_strips(&outer, &cap_outer, vertices, indices);
    for (h, ch) in holes.iter().zip(&cap_holes) {
        emit_all_strips(h, ch, vertices, indices);
    }

    Ok(())
}

/// Generate clean extruded 3D vector typography with zero external font dependencies.
///
/// Uses an embedded geometric vector glyph table covering ASCII `A-Z` (lowercase characters are
/// automatically uppercased), `0-9`, space, and punctuation (`-`, `.`, `!`, `?`, `:`, `/`, `+`,
/// `_`, `#`, `&`, `%`, `=`, `,`, `(`, `)`). Each glyph is extruded to thickness `depth` with
/// crisp front/back caps, optional chamfer bevel when `bevel > 0.0`, outward `CCW` winding,
/// unit normals, optical kerning, horizontal centering on `X`, and exact grounding at `min_y == 0.0`.
///
/// # Errors
/// Returns an error if `height` or `depth` is non-finite or non-positive, `bevel` is non-finite
/// or negative, or `text` contains no renderable glyphs.
pub fn generate_text_3d(text: &str, height: f32, depth: f32, bevel: f32) -> Result<Geometry> {
    ensure!(
        height.is_finite() && height > 0.0,
        "generate_text_3d height must be finite and positive"
    );
    ensure!(
        depth.is_finite() && depth > 0.0,
        "generate_text_3d depth must be finite and positive"
    );
    ensure!(
        bevel.is_finite() && bevel >= 0.0,
        "generate_text_3d bevel must be finite and non-negative"
    );

    let scale = f64::from(height) / 100.0;
    let depth_d = f64::from(depth);
    let bevel_d = f64::from(bevel);

    let mut vertices: Vec<Vertex> = Vec::new();
    let mut indices: Vec<u32> = Vec::new();
    let mut cursor_x = 0.0_f64;
    let mut prev_char: Option<char> = None;

    for raw_ch in text.chars() {
        let ch = raw_ch.to_ascii_uppercase();
        if ch == ' ' || ch == '\t' {
            cursor_x += TEXT_SPACE_ADVANCE;
            prev_char = None;
            continue;
        }
        let Some(glyph) = lookup_glyph(ch) else {
            continue;
        };
        if let Some(prev) = prev_char {
            cursor_x += TEXT_TRACKING + glyph_kerning(prev, ch);
        }
        for comp in glyph.components {
            extrude_glyph_component(
                comp,
                cursor_x,
                scale,
                depth_d,
                bevel_d,
                &mut vertices,
                &mut indices,
            )?;
        }
        cursor_x += glyph.advance;
        prev_char = Some(ch);
    }

    ensure!(
        !vertices.is_empty() && !indices.is_empty(),
        "generate_text_3d produced zero triangles for text '{text}'"
    );

    let (min_d, max_d) = finite_aabb_f64(&vertices)
        .ok_or_else(|| anyhow::anyhow!("generate_text_3d produced non-finite bounds"))?;
    let center_x = (min_d.x + max_d.x) * 0.5;
    let min_y = min_d.y;
    let span_x = (max_d.x - min_d.x).max(1e-6);
    let span_y = (max_d.y - min_d.y).max(1e-6);

    for v in &mut vertices {
        let sx = f64::from(v.position[0]) - center_x;
        let sy = f64::from(v.position[1]) - min_y;
        let sy_clean = if sy.abs() <= 1e-12 {
            0.0
        } else {
            f64_to_f32(sy)
        };
        v.position[0] = f64_to_f32(sx);
        v.position[1] = sy_clean;
        if v.normal[2].abs() > 0.99 {
            let u = ((f64::from(v.position[0]) + span_x * 0.5) / span_x).clamp(0.0, 1.0);
            let v_uv = (1.0 - f64::from(sy_clean) / span_y).clamp(0.0, 1.0);
            v.uv = [f64_to_f32(u), f64_to_f32(v_uv)];
        }
    }

    ensure!(
        vertices.iter().all(|v| {
            position_is_finite(v.position)
                && position_is_finite(v.normal)
                && v.uv[0].is_finite()
                && v.uv[1].is_finite()
                && (Vec3::from_array(v.normal).length() - 1.0).abs() < 1e-3
        }),
        "generate_text_3d produced invalid vertex attributes"
    );

    Ok(Geometry { vertices, indices })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::primitives::{
        box_mesh, capsule_mesh, cone_mesh, cylinder_mesh, icosahedron_mesh, octahedron_mesh,
        plane_mesh, ring_mesh, sphere_mesh, torus_mesh,
    };

    fn make_vertex(pos: [f32; 3]) -> Vertex {
        Vertex {
            position: pos,
            normal: [0.0, 1.0, 0.0],
            uv: [0.0, 0.0],
            color: [1.0, 1.0, 1.0, 1.0],
        }
    }

    #[test]
    fn closed_primitives_are_watertight_with_zero_boundary_and_non_manifold_edges() {
        let cube = box_mesh([2.0, 3.0, 4.0]);
        let r_box = check_manifold(&cube);
        assert!(r_box.watertight);
        assert_eq!(r_box.boundary_edges, 0);
        assert_eq!(r_box.non_manifold_edges, 0);
        assert_eq!(r_box.degenerate_triangles, 0);
        assert_eq!(r_box.triangles, 12);
        assert_eq!(r_box.edges, 18);
        assert!((r_box.signed_volume - 24.0).abs() < 1e-4);
        assert!(r_box.centroid[0].abs() < 1e-5);
        assert!(r_box.centroid[1].abs() < 1e-5);
        assert!(r_box.centroid[2].abs() < 1e-5);

        let sphere = sphere_mesh(1.0, 24, 12);
        let r_sphere = check_manifold(&sphere);
        assert!(r_sphere.watertight);
        assert_eq!(r_sphere.boundary_edges, 0);
        assert_eq!(r_sphere.non_manifold_edges, 0);
        assert_eq!(r_sphere.degenerate_triangles, 0);
        assert!(r_sphere.signed_volume > 4.0);

        let torus = torus_mesh(1.0, 0.25, 32, 16);
        let r_torus = check_manifold(&torus);
        assert!(r_torus.watertight);
        assert_eq!(r_torus.boundary_edges, 0);
        assert_eq!(r_torus.non_manifold_edges, 0);
        assert_eq!(r_torus.degenerate_triangles, 0);
        assert!(r_torus.signed_volume > 1.1);

        let cyl = cylinder_mesh(0.5, 0.5, 2.0, 24);
        let r_cyl = check_manifold(&cyl);
        assert!(r_cyl.watertight);
        assert_eq!(r_cyl.boundary_edges, 0);
        assert_eq!(r_cyl.non_manifold_edges, 0);

        let cone = cone_mesh(0.8, 1.5, 24);
        let r_cone = check_manifold(&cone);
        assert!(r_cone.watertight);
        assert_eq!(r_cone.boundary_edges, 0);
        assert_eq!(r_cone.non_manifold_edges, 0);

        let cap = capsule_mesh(0.4, 2.0, 24);
        let r_cap = check_manifold(&cap);
        assert!(r_cap.watertight);
        assert_eq!(r_cap.boundary_edges, 0);
        assert_eq!(r_cap.non_manifold_edges, 0);

        for poly in [octahedron_mesh(1.0), icosahedron_mesh(1.0)] {
            let rep = check_manifold(&poly);
            assert!(rep.watertight);
            assert_eq!(rep.boundary_edges, 0);
            assert_eq!(rep.non_manifold_edges, 0);
            assert_eq!(rep.degenerate_triangles, 0);
            assert!(rep.signed_volume > 0.0);
        }
    }

    #[test]
    fn open_plane_and_non_manifold_fan_are_detected() {
        let plane = plane_mesh(4.0, 4.0);
        let r_plane = check_manifold(&plane);
        assert!(!r_plane.watertight);
        assert_eq!(r_plane.boundary_edges, 4);
        assert_eq!(r_plane.non_manifold_edges, 0);
        assert_eq!(r_plane.triangles, 2);
        assert_eq!(r_plane.edges, 5);

        // Three triangles sharing edge (0, 1) -> 1 non-manifold edge, 6 outer boundary edges.
        let fan = Geometry {
            vertices: vec![
                make_vertex([0.0, 0.0, 0.0]),
                make_vertex([1.0, 0.0, 0.0]),
                make_vertex([0.5, 1.0, 0.0]),
                make_vertex([0.5, 0.0, 1.0]),
                make_vertex([0.5, -1.0, 0.0]),
            ],
            indices: vec![0, 1, 2, 0, 1, 3, 0, 1, 4],
        };
        let r_fan = check_manifold(&fan);
        assert!(!r_fan.watertight);
        assert_eq!(r_fan.non_manifold_edges, 1);
        assert_eq!(r_fan.boundary_edges, 6);

        let ring = ring_mesh(0.4, 1.0, 24);
        let r_ring = check_manifold(&ring);
        assert!(!r_ring.watertight);
        assert!(r_ring.boundary_edges > 0);
        assert_eq!(r_ring.non_manifold_edges, 0);
    }

    #[test]
    fn weld_merges_hard_seams_drops_degenerate_tris_and_recomputes_normals() {
        let mut cube = box_mesh([2.0, 2.0, 2.0]);
        // Append a sliver triangle whose two vertices lie within weld eps.
        let base = u32::try_from(cube.vertices.len()).unwrap();
        cube.vertices.push(make_vertex([1.0, 1.0, 1.0]));
        cube.vertices.push(make_vertex([1.0 + 1e-6, 1.0, 1.0]));
        cube.vertices.push(make_vertex([-1.0, 1.0, 1.0]));
        cube.indices.extend([base, base + 1, base + 2]);

        let welded = weld(&cube, 1e-5);
        assert_eq!(welded.vertices.len(), 8);
        assert_eq!(welded.indices.len(), 36);
        let report = check_manifold(&welded);
        assert!(report.watertight);
        assert_eq!(report.boundary_edges, 0);
        assert_eq!(report.non_manifold_edges, 0);
        assert_eq!(report.degenerate_triangles, 0);

        // Corrupt normals and verify area-weighted recomputation restores outward unit normals.
        let mut damaged = welded;
        for v in &mut damaged.vertices {
            v.normal = [0.0, 0.0, 0.0];
        }
        let smooth = recompute_normals(&damaged);
        for v in &smooth.vertices {
            let pos = Vec3::from_array(v.position).normalize();
            let norm = Vec3::from_array(v.normal);
            assert!((norm.length() - 1.0).abs() < 1e-5);
            // Area-weighted corner normals on a diagonal-split cube have min dot 4/sqrt(18) ~= 0.943.
            assert!(pos.dot(norm) > 0.94);
            assert!(pos.x * norm.x > 0.0 && pos.y * norm.y > 0.0 && pos.z * norm.z > 0.0);
        }
    }

    #[test]
    fn center_align_y0_and_normalize_scale_are_accurate() {
        let mut shifted = box_mesh([2.0, 4.0, 1.0]);
        for v in &mut shifted.vertices {
            v.position[0] += 13.25;
            v.position[1] -= 7.123_456;
            v.position[2] += 4.5;
        }

        let grounded = align_y0_mesh(&shifted);
        let r_ground = check_manifold(&grounded);
        assert!(f64::from(r_ground.bounds_min[1]).abs() <= 1e-12);
        assert!((r_ground.bounds_max[1] - 4.0).abs() < 1e-5);

        let centered = center_mesh(&shifted);
        let r_center = check_manifold(&centered);
        for axis in 0..3 {
            let mid = (r_center.bounds_min[axis] + r_center.bounds_max[axis]) * 0.5;
            assert!(mid.abs() < 1e-5);
        }

        let scaled = normalize_scale_mesh(&grounded, 2.5);
        let r_scaled = check_manifold(&scaled);
        let max_ext = (r_scaled.bounds_max[0] - r_scaled.bounds_min[0])
            .max(r_scaled.bounds_max[1] - r_scaled.bounds_min[1])
            .max(r_scaled.bounds_max[2] - r_scaled.bounds_min[2]);
        assert!((max_ext - 2.5).abs() < 1e-5);
        // Scaling around origin preserves y=0 grounding.
        assert!(f64::from(r_scaled.bounds_min[1]).abs() <= 1e-12);
    }

    #[test]
    fn empty_mesh_returns_safe_report() {
        let empty = Geometry::default();
        let report = check_manifold(&empty);
        assert!(!report.watertight);
        assert_eq!(report.vertices, 0);
        assert_eq!(report.triangles, 0);
        assert_eq!(report.edges, 0);
        assert_eq!(report.signed_volume.to_bits(), 0.0_f32.to_bits());
    }

    #[test]
    fn simplify_mesh_reduces_triangles_within_budget_and_stays_valid() {
        let sphere = sphere_mesh(1.0, 28, 16);
        let orig_tris = sphere.indices.len() / 3;
        let simplified = simplify_mesh(&sphere, 0.4).expect("simplify sphere");
        let new_tris = simplified.indices.len() / 3;
        let target = f64_to_usize_nonneg((usize_to_f64(orig_tris) * 0.4).round());
        let diff = new_tris.abs_diff(target);
        assert!(
            diff <= target / 10 + 4,
            "expected ~{target} tris, got {new_tris} (orig {orig_tris})"
        );

        let report = check_manifold(&simplified);
        assert!(report.watertight, "simplified sphere must stay watertight");
        assert_eq!(report.boundary_edges, 0);
        assert_eq!(report.non_manifold_edges, 0);
        assert_eq!(report.degenerate_triangles, 0);
        for v in &simplified.vertices {
            assert!(position_is_finite(v.position));
            let n = Vec3::from_array(v.normal);
            assert!(n.is_finite() && (n.length() - 1.0).abs() < 1e-4);
        }
    }

    #[test]
    fn subdivide_mesh_preserves_watertightness_and_quadruples_faces() {
        let rounded = crate::curves::rounded_box_mesh([2.0, 2.0, 2.0], 0.25, 3);
        for (label, mesh) in [
            ("box", box_mesh([2.0, 2.0, 2.0])),
            ("octahedron", octahedron_mesh(1.0)),
            ("rounded_box", rounded),
        ] {
            let base_tris = weld(&mesh, 1e-5).indices.len() / 3;
            let sub1 = subdivide_mesh(&mesh, 1).expect("subdivide level 1");
            assert_eq!(sub1.indices.len() / 3, base_tris * 4, "{label} l1 tris");
            let r1 = check_manifold(&sub1);
            assert!(r1.watertight, "{label} l1 must be watertight");
            assert_eq!(r1.boundary_edges, 0, "{label} l1 boundary");
            assert_eq!(r1.non_manifold_edges, 0, "{label} l1 non-manifold");
            assert_eq!(r1.degenerate_triangles, 0, "{label} l1 degenerate");
            assert!(r1.signed_volume > 0.0, "{label} l1 positive volume");

            let sub2 = subdivide_mesh(&mesh, 2).expect("subdivide level 2");
            assert_eq!(sub2.indices.len() / 3, base_tris * 16, "{label} l2 tris");
            let r2 = check_manifold(&sub2);
            assert!(r2.watertight, "{label} l2 must be watertight");
            assert_eq!(r2.boundary_edges, 0);
            assert_eq!(r2.non_manifold_edges, 0);
        }
    }

    #[test]
    fn smooth_mesh_preserves_volume_uvs_and_watertightness() {
        let mut noisy = subdivide_mesh(&icosahedron_mesh(1.0), 2).expect("subdivide ico");
        let base_vol = check_manifold(&noisy).signed_volume;
        for (i, v) in noisy.vertices.iter_mut().enumerate() {
            let jitter = if i.is_multiple_of(2) { 1.08 } else { 0.92 };
            v.position[0] *= jitter;
            v.position[1] *= jitter;
            v.position[2] *= jitter;
        }
        let noisy_uvs: Vec<[f32; 2]> = noisy.vertices.iter().map(|v| v.uv).collect();

        let smoothed = smooth_mesh(&noisy, 8, 0.4).expect("taubin smooth");
        let rep = check_manifold(&smoothed);
        let smooth_vol = rep.signed_volume;
        assert!(rep.watertight);
        assert_eq!(rep.boundary_edges, 0);
        assert_eq!(rep.non_manifold_edges, 0);
        assert!(
            (smooth_vol - base_vol).abs() / base_vol < 0.12,
            "taubin should preserve volume: smoothed={smooth_vol} vs base={base_vol}"
        );
        for (v, orig_uv) in smoothed.vertices.iter().zip(noisy_uvs) {
            assert_eq!(v.uv[0].to_bits(), orig_uv[0].to_bits());
            assert_eq!(v.uv[1].to_bits(), orig_uv[1].to_bits());
        }
    }

    #[test]
    fn csg_boolean_union_subtract_intersect_are_strictly_watertight() {
        let cube = box_mesh([2.0, 2.0, 2.0]);
        let sphere = sphere_mesh(1.15, 24, 14);

        let sub = csg_boolean(&cube, &sphere, CsgOp::Subtract, 32).expect("box - sphere");
        let r_sub = check_manifold(&sub);
        assert!(r_sub.watertight, "subtract must be watertight");
        assert_eq!(r_sub.boundary_edges, 0);
        assert_eq!(r_sub.non_manifold_edges, 0);
        assert_eq!(r_sub.degenerate_triangles, 0);
        assert!(r_sub.signed_volume > 1.0 && r_sub.signed_volume < 7.0);

        let uni = csg_boolean(&sphere, &cube, CsgOp::Union, 32).expect("sphere U box");
        let r_uni = check_manifold(&uni);
        assert!(r_uni.watertight, "union must be watertight");
        assert_eq!(r_uni.boundary_edges, 0);
        assert_eq!(r_uni.non_manifold_edges, 0);
        assert_eq!(r_uni.degenerate_triangles, 0);
        assert!(r_uni.signed_volume > 8.0);

        let inter = csg_boolean(&cube, &sphere, CsgOp::Intersect, 32).expect("box & sphere");
        let r_int = check_manifold(&inter);
        assert!(r_int.watertight, "intersect must be watertight");
        assert_eq!(r_int.boundary_edges, 0);
        assert_eq!(r_int.non_manifold_edges, 0);
        assert_eq!(r_int.degenerate_triangles, 0);
        assert!(r_int.signed_volume > 3.5 && r_int.signed_volume < 6.8);

        for v in &sub.vertices {
            let n = Vec3::from_array(v.normal);
            assert!(n.is_finite() && (n.length() - 1.0).abs() < 1e-4);
        }
        assert_eq!(CsgOp::from_name("subtract"), Some(CsgOp::Subtract));
        assert_eq!(CsgOp::Union.name(), "union");
    }

    #[test]
    fn project_decal_clips_cube_and_sphere_with_bounded_uvs_and_surface_offset() {
        let cube = box_mesh([2.0, 2.0, 2.0]);
        let offset = 0.015_f32;
        let cube_decal = project_decal(
            &cube,
            Vec3::new(0.0, 0.0, 1.0),
            Vec3::Z,
            Vec3::Y,
            Vec3::new(0.8, 0.6, 0.4),
            offset,
        )
        .expect("project decal on cube +Z face");

        assert!(cube_decal.indices.len() >= 6);
        assert!(cube_decal.indices.len().is_multiple_of(3));
        let mut min_u = f32::INFINITY;
        let mut max_u = f32::NEG_INFINITY;
        let mut min_v = f32::INFINITY;
        let mut max_v = f32::NEG_INFINITY;
        for v in &cube_decal.vertices {
            assert!(position_is_finite(v.position));
            assert!(
                (v.position[2] - (1.0 + offset)).abs() < 1e-4,
                "decal vertex must sit on +Z face + surface_offset, got z={}",
                v.position[2]
            );
            assert!(v.position[0].abs() <= 0.4 + 1e-4);
            assert!(v.position[1].abs() <= 0.3 + 1e-4);
            assert!((0.0..=1.0).contains(&v.uv[0]));
            assert!((0.0..=1.0).contains(&v.uv[1]));
            min_u = min_u.min(v.uv[0]);
            max_u = max_u.max(v.uv[0]);
            min_v = min_v.min(v.uv[1]);
            max_v = max_v.max(v.uv[1]);
            let n = Vec3::from_array(v.normal);
            assert!((n - Vec3::Z).length() < 1e-4);
        }
        assert!(min_u < 0.01 && max_u > 0.99);
        assert!(min_v < 0.01 && max_v > 0.99);

        // Project onto a curved sphere and verify clipped patch wraps cleanly with UVs in [0, 1].
        let sphere = sphere_mesh(1.0, 24, 16);
        let sphere_decal = project_decal(
            &sphere,
            Vec3::new(0.0, 0.0, 1.0),
            Vec3::Z,
            Vec3::Y,
            Vec3::new(0.9, 0.9, 0.6),
            0.01,
        )
        .expect("project decal on sphere");
        assert!(sphere_decal.indices.len() >= 12);
        for v in &sphere_decal.vertices {
            assert!((0.0..=1.0).contains(&v.uv[0]));
            assert!((0.0..=1.0).contains(&v.uv[1]));
            let n = Vec3::from_array(v.normal);
            assert!(n.is_finite() && (n.length() - 1.0).abs() < 1e-4);
            assert!(n.z > -0.15, "back-facing sphere triangles must be culled");
        }

        // Decal aimed away from geometry returns an error.
        assert!(
            project_decal(
                &cube,
                Vec3::new(10.0, 0.0, 0.0),
                Vec3::X,
                Vec3::Y,
                Vec3::splat(0.5),
                0.01,
            )
            .is_err()
        );
    }

    #[test]
    fn generate_text_3d_komyo_and_full_glyph_table_are_watertight_and_grounded() {
        let hero = generate_text_3d("KOMYO 0.5", 1.0, 0.2, 0.02).expect("generate KOMYO 0.5");
        let rep = check_manifold(&hero);
        assert!(rep.triangles > 50, "KOMYO 0.5 must produce rich geometry");
        assert!(
            rep.watertight,
            "KOMYO 0.5 must be watertight (B={}, NM={}, degen={})",
            rep.boundary_edges, rep.non_manifold_edges, rep.degenerate_triangles
        );
        assert_eq!(rep.boundary_edges, 0);
        assert_eq!(rep.non_manifold_edges, 0);
        assert_eq!(rep.degenerate_triangles, 0);
        assert!(rep.signed_volume > 0.0, "outward CCW winding volume > 0");
        assert!(
            f64::from(rep.bounds_min[1]).abs() <= 1e-12,
            "text must be grounded at min_y == 0.0, got {}",
            rep.bounds_min[1]
        );
        assert!((rep.bounds_max[1] - 1.0).abs() < 1e-4);
        assert!((rep.bounds_max[2] - 0.1).abs() < 1e-4);
        assert!((rep.bounds_min[2] + 0.1).abs() < 1e-4);
        let center_x = (rep.bounds_min[0] + rep.bounds_max[0]) * 0.5;
        assert!(center_x.abs() < 1e-4, "text must be centered on X");
        for v in &hero.vertices {
            assert!(position_is_finite(v.position));
            let n = Vec3::from_array(v.normal);
            assert!(n.is_finite() && (n.length() - 1.0).abs() < 1e-4);
        }

        // Exhaustively verify every single supported glyph (both beveled and sharp) is watertight.
        let alphabet =
            "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-.!?: /+_#&%=,()";
        for ch in alphabet.chars() {
            if ch == ' ' {
                continue;
            }
            let s = ch.to_string();
            for bevel in [0.0_f32, 0.02_f32] {
                let geom = generate_text_3d(&s, 1.0, 0.2, bevel)
                    .unwrap_or_else(|e| panic!("glyph '{ch}' bevel={bevel} failed: {e}"));
                let g_rep = check_manifold(&geom);
                assert!(
                    g_rep.watertight,
                    "glyph '{ch}' bevel={bevel} must be watertight (B={}, NM={}, degen={})",
                    g_rep.boundary_edges, g_rep.non_manifold_edges, g_rep.degenerate_triangles
                );
                assert!(
                    g_rep.signed_volume > 0.0,
                    "glyph '{ch}' bevel={bevel} must have positive volume, got {}",
                    g_rep.signed_volume
                );
                assert!(f64::from(g_rep.bounds_min[1]).abs() <= 1e-12);
            }
        }

        // Reject invalid parameters and whitespace-only strings.
        assert!(generate_text_3d("   ", 1.0, 0.2, 0.02).is_err());
        assert!(generate_text_3d("A", 0.0, 0.2, 0.02).is_err());
        assert!(generate_text_3d("A", 1.0, -0.1, 0.02).is_err());
        assert!(generate_text_3d("A", 1.0, 0.2, -0.01).is_err());
    }
}
