//! Pure-Rust mesh conditioning, spatial vertex welding, and manifold topology analysis.
//!
//! Operates directly on [`crate::Geometry`] with zero external dependencies and
//! zero GPU/browser coupling.

use std::collections::HashMap;

use glam::{DVec3, Vec3};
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
}
