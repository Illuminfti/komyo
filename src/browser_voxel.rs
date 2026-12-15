//! WebAssembly (`wasm-bindgen`) entrypoints for the Komyo Voxel Engine
//! (`DestructionWorld` exact-bounds sparse destruction layer + `VoxelWorld` chunked SDF/blocky engine).
#![allow(clippy::missing_errors_doc)]

use std::fmt::Write as _;

use glam::Vec3;
use wasm_bindgen::prelude::*;

use crate::voxel::{
    ChunkKey, DestructionWorld as CoreDestructionWorld, VoxelMeshMode, VoxelWorld as CoreVoxelWorld,
};

fn js_err(err: impl std::fmt::Display) -> JsValue {
    JsValue::from_str(&err.to_string())
}

fn push_fixed(s: &mut String, v: f32, scale: u64, width: usize) {
    if !v.is_finite() {
        s.push('0');
        return;
    }
    #[allow(clippy::cast_possible_truncation, clippy::cast_precision_loss)]
    let q = (f64::from(v) * scale as f64).round() as i64;
    if q < 0 {
        s.push('-');
    }
    let abs = q.unsigned_abs();
    let whole = abs / scale;
    let frac = abs % scale;
    let _ = write!(s, "{whole}.{frac:0width$}");
}

fn push_vec3_5(s: &mut String, v: Vec3) {
    s.push('[');
    push_fixed(s, v.x, 100_000, 5);
    s.push(',');
    push_fixed(s, v.y, 100_000, 5);
    s.push(',');
    push_fixed(s, v.z, 100_000, 5);
    s.push(']');
}

/// Exact-bounds sparse destruction facade preserving bespoke non-grid boxes
/// (thin walls, stacked roofs, and multi-tile terrain with bedrock cap).
#[wasm_bindgen]
pub struct DestructionWorld {
    inner: CoreDestructionWorld,
}

#[wasm_bindgen]
impl DestructionWorld {
    /// Create a sparse exact-bounds destruction world (`cell_size = 0.75`, `bedrock_y = -4.5`).
    #[wasm_bindgen(constructor)]
    pub fn new(cell_size: Option<f32>, bedrock_y: Option<f32>) -> Result<Self, JsValue> {
        let cs = cell_size.unwrap_or(0.75);
        let by = bedrock_y.unwrap_or(-4.5);
        let inner = CoreDestructionWorld::new(cs, by).map_err(js_err)?;
        Ok(Self { inner })
    }

    #[wasm_bindgen(js_name = cellSize)]
    #[must_use]
    pub fn cell_size(&self) -> f32 {
        self.inner.cell_size()
    }

    #[wasm_bindgen(js_name = bedrockY)]
    #[must_use]
    pub fn bedrock_y(&self) -> f32 {
        self.inner.bedrock_y()
    }

    #[wasm_bindgen(js_name = boxCount)]
    #[must_use]
    #[allow(clippy::cast_possible_truncation)]
    pub fn box_count(&self) -> u32 {
        self.inner.box_count() as u32
    }

    /// Opt-in sparse microvoxel boundary refinement (call before `registerBoxes`).
    /// `0`/`1` disables refinement; `2..=4` selects `4^3` (`18.75 cm`); `5+` selects `8^3` (`9.375 cm`).
    /// Returns the effective subdivision factor. Preserved across `registerBoxes` resets.
    #[wasm_bindgen(js_name = enableRefinement)]
    pub fn enable_refinement(&mut self, subdivisions: u32) -> Result<u32, JsValue> {
        self.inner.enable_refinement(subdivisions).map_err(js_err)
    }

    /// Current boundary refinement subdivision factor (`1`, `4`, or `8`).
    #[must_use]
    pub fn refinement(&self) -> u32 {
        self.inner.refinement()
    }

    /// Register ordered axis-aligned boxes (`6` floats per box: `minX, minY, minZ, maxX, maxY, maxZ`).
    /// Optional `flags` (`u8` per box: `1 = anchored`, `2 = indestructible`).
    #[wasm_bindgen(js_name = registerBoxes)]
    #[allow(clippy::cast_possible_truncation, clippy::needless_pass_by_value)]
    pub fn register_boxes(
        &mut self,
        bounds: &[f32],
        flags: Option<Vec<u8>>,
    ) -> Result<u32, JsValue> {
        let n = self
            .inner
            .register_boxes(bounds, flags.as_deref())
            .map_err(js_err)?;
        Ok(n as u32)
    }

    /// Carve a spherical blast `(x, y, z, radius)`. Returns sorted dirty `sourceId`s.
    #[wasm_bindgen(js_name = carveSphere)]
    pub fn carve_sphere(&mut self, x: f32, y: f32, z: f32, radius: f32) -> Vec<u32> {
        self.inner.carve_sphere(Vec3::new(x, y, z), radius)
    }

    /// Carve a capsule tunnel `(ax, ay, az) -> (bx, by, bz)` with `radius`. Returns sorted dirty `sourceId`s.
    #[wasm_bindgen(js_name = carveCapsule)]
    #[allow(clippy::too_many_arguments)]
    pub fn carve_capsule(
        &mut self,
        ax: f32,
        ay: f32,
        az: f32,
        bx: f32,
        by: f32,
        bz: f32,
        radius: f32,
    ) -> Vec<u32> {
        self.inner
            .carve_capsule(Vec3::new(ax, ay, az), Vec3::new(bx, by, bz), radius)
    }

    /// Carve an axis-aligned box `(minX, minY, minZ) .. (maxX, maxY, maxZ)`. Returns sorted dirty `sourceId`s.
    #[wasm_bindgen(js_name = carveBox)]
    pub fn carve_box(
        &mut self,
        min_x: f32,
        min_y: f32,
        min_z: f32,
        max_x: f32,
        max_y: f32,
        max_z: f32,
    ) -> Vec<u32> {
        self.inner.carve_box(
            Vec3::new(min_x, min_y, min_z),
            Vec3::new(max_x, max_y, max_z),
        )
    }

    /// Greedy-merged solid residual AABBs (`6` floats/box) clipped to original bounds.
    #[wasm_bindgen(js_name = residualBoxes)]
    #[must_use]
    pub fn residual_boxes(&self, source_id: u32) -> Vec<f32> {
        self.inner.residual_boxes(source_id as usize)
    }

    /// Newly exposed interior cut-face vertices (`8` floats/vert: `px,py,pz, nx,ny,nz, u,v`).
    #[wasm_bindgen(js_name = cutMeshVertices)]
    #[must_use]
    pub fn cut_mesh_vertices(&self, source_id: u32) -> Vec<f32> {
        self.inner.cut_mesh_vertices(source_id as usize)
    }

    /// Triangle indices for `cutMeshVertices(sourceId)`.
    #[wasm_bindgen(js_name = cutMeshIndices)]
    #[must_use]
    pub fn cut_mesh_indices(&self, source_id: u32) -> Vec<u32> {
        self.inner.cut_mesh_indices(source_id as usize)
    }

    /// All erased global grid cell coordinates `[gx, gy, gz, ...]` for `sourceId`.
    #[wasm_bindgen(js_name = erasedCells)]
    #[must_use]
    pub fn erased_cells(&self, source_id: u32) -> Vec<i32> {
        self.inner.erased_cells(source_id as usize)
    }

    /// Grid cell coordinates `[gx, gy, gz, ...]` erased from `sourceId` by the most recent carve.
    #[wasm_bindgen(js_name = newlyErasedCells)]
    #[must_use]
    pub fn newly_erased_cells(&self, source_id: u32) -> Vec<i32> {
        self.inner.newly_erased_cells(source_id as usize).to_vec()
    }

    /// ALL global grid cells `[gx, gy, gz, ...]` fully cleared by the most recent brush
    /// (including empty air cells next to facades/decorations PLUS all removed cells of detached clusters).
    #[wasm_bindgen(js_name = newlyCarvedCells)]
    #[must_use]
    pub fn newly_carved_cells(&self) -> Vec<i32> {
        self.inner.newly_carved_cells().to_vec()
    }

    /// Sparse `8x8x8` bitmask deltas for partially carved global coarse cells from the most recent
    /// carve: repeated 19-`i32` records `[gx, gy, gz, word0, ..., word15]` (`erased = 1` at bit
    /// `sx + 8 * (sz + 8 * sy)`, 32 bits/word). All-ones (`-1` x 16) denotes a dropped/cleared page.
    #[wasm_bindgen(js_name = newlyRefinedCells)]
    #[must_use]
    pub fn newly_refined_cells(&self) -> Vec<i32> {
        self.inner.newly_refined_cells().to_vec()
    }

    /// Opt-in bounded last-carve point samples of real newly erased material quantized onto the
    /// exact global `cell_size / 100` lattice (`7.5 mm` when `cell_size = 0.75 m`): flat
    /// `[px, py, pz, nx, ny, nz, sourceId, ...]` (`7` floats/grain, zero `/100` world allocation).
    #[wasm_bindgen(js_name = newlyFracturedGrains)]
    #[must_use]
    pub fn newly_fractured_grains(&self, limit: u32) -> Vec<f32> {
        self.inner.newly_fractured_grains(limit)
    }

    /// Exact count of microvoxels (or coarse cells when `refinement == 1`) removed from `sourceId`
    /// during the most recent carve, including repeated cuts inside previously partial cells.
    #[wasm_bindgen(js_name = newlyErasedMicroCount)]
    #[must_use]
    pub fn newly_erased_micro_count(&self, source_id: u32) -> u32 {
        self.inner.newly_erased_micro_count(source_id as usize)
    }

    /// Current count of live sparse partial coarse-cell pages in the global refinement mask.
    #[wasm_bindgen(js_name = refinedPageCount)]
    #[must_use]
    #[allow(clippy::cast_possible_truncation)]
    pub fn refined_page_count(&self) -> u32 {
        self.inner.refined_page_count() as u32
    }

    /// Mask metadata `[originGx, originGy, originGz, dimX, dimY, dimZ]` for an active box (empty if intact).
    #[wasm_bindgen(js_name = boxMaskMeta)]
    #[must_use]
    pub fn box_mask_meta(&self, source_id: u32) -> Vec<i32> {
        self.inner
            .box_mask_meta(source_id as usize)
            .map_or_else(Vec::new, |m| m.to_vec())
    }

    /// Binary erased mask (`1 = erased`, `0 = solid`, length `dimX * dimY * dimZ`).
    #[wasm_bindgen(js_name = boxErasedMask)]
    #[must_use]
    pub fn box_erased_mask(&self, source_id: u32) -> Vec<u8> {
        self.inner.box_erased_mask(source_id as usize)
    }

    #[wasm_bindgen(js_name = isCompletelyRemoved)]
    #[must_use]
    pub fn is_completely_removed(&self, source_id: u32) -> bool {
        self.inner.is_completely_removed(source_id as usize)
    }

    #[wasm_bindgen(js_name = removedIds)]
    #[must_use]
    pub fn removed_ids(&self) -> Vec<u32> {
        self.inner.removed_ids()
    }

    /// Drain detached unsupported structural clusters generated since last call.
    /// Returns a JSON array of `{ id, source_id, center, half_extents, mass, voxel_count, velocity }`.
    /// Fetch each cluster's mesh via `detachedClusterVertices(id)` / `detachedClusterIndices(id)`.
    #[wasm_bindgen(js_name = takeDetachedClusters)]
    pub fn take_detached_clusters(&mut self) -> String {
        let clusters = self.inner.take_detached_clusters();
        let mut s = String::with_capacity(2 + clusters.len() * 160);
        s.push('[');
        for (i, c) in clusters.iter().enumerate() {
            if i > 0 {
                s.push(',');
            }
            let _ = write!(
                s,
                "{{\"id\":{},\"sourceId\":{},\"center\":",
                c.id, c.source_id
            );
            push_vec3_5(&mut s, c.center);
            s.push_str(",\"halfExtents\":");
            push_vec3_5(&mut s, c.half_extents);
            s.push_str(",\"mass\":");
            push_fixed(&mut s, c.mass, 1_000, 3);
            let _ = write!(s, ",\"voxelCount\":{},\"velocity\":", c.voxel_count);
            push_vec3_5(&mut s, c.velocity);
            s.push('}');
        }
        s.push(']');
        s
    }

    #[wasm_bindgen(js_name = detachedClusterVertices)]
    #[must_use]
    pub fn detached_cluster_vertices(&self, cluster_id: u32) -> Vec<f32> {
        self.inner.detached_cluster_vertices(cluster_id).to_vec()
    }

    #[wasm_bindgen(js_name = detachedClusterIndices)]
    #[must_use]
    pub fn detached_cluster_indices(&self, cluster_id: u32) -> Vec<u32> {
        self.inner.detached_cluster_indices(cluster_id).to_vec()
    }

    #[wasm_bindgen(js_name = releaseClusterMesh)]
    pub fn release_cluster_mesh(&mut self, cluster_id: u32) {
        self.inner.release_cluster_mesh(cluster_id);
    }

    /// Opt-in fracture splitter for large detached clusters: partitions the retained cluster into
    /// `1..=6` watertight sealed 6-connected sub-pieces in ONE combined render mesh (same 8-float
    /// vertex format as `detachedClusterVertices` plus per-vertex `Uint8Array` piece IDs).
    /// Returns camelCase JSON `{ clusterId, pieceCount, vertexCount, indexCount, pieces: [...] }`.
    /// Read the generated buffers via `fracturedClusterVertices()`, `fracturedClusterIndices()`,
    /// `fracturedClusterPieceIds()`, and `fracturedClusterIsFractureFace()`.
    #[wasm_bindgen(js_name = fractureCluster)]
    pub fn fracture_cluster(
        &mut self,
        cluster_id: u32,
        target_pieces: Option<u32>,
        seed: Option<u32>,
    ) -> String {
        let Some(fc) = self.inner.fracture_cluster(cluster_id, target_pieces, seed) else {
            return format!(
                "{{\"clusterId\":{cluster_id},\"pieceCount\":0,\"vertexCount\":0,\"indexCount\":0,\"pieces\":[]}}"
            );
        };
        let mut s = String::with_capacity(96 + fc.pieces.len() * 144);
        let _ = write!(
            s,
            "{{\"clusterId\":{},\"pieceCount\":{},\"vertexCount\":{},\"indexCount\":{},\"pieces\":[",
            fc.cluster_id,
            fc.pieces.len(),
            fc.vertices.len() / 8,
            fc.indices.len(),
        );
        for (i, p) in fc.pieces.iter().enumerate() {
            if i > 0 {
                s.push(',');
            }
            let _ = write!(
                s,
                "{{\"pieceId\":{},\"voxelCount\":{},\"center\":",
                p.piece_id, p.voxel_count
            );
            push_vec3_5(&mut s, p.center);
            s.push_str(",\"halfExtents\":");
            push_vec3_5(&mut s, p.half_extents);
            s.push_str(",\"massFraction\":");
            push_fixed(&mut s, p.mass_fraction, 100_000, 5);
            s.push_str(",\"impulseDir\":");
            push_vec3_5(&mut s, p.impulse_dir);
            s.push('}');
        }
        s.push_str("]}");
        s
    }

    #[wasm_bindgen(js_name = fracturedClusterVertices)]
    #[must_use]
    pub fn fractured_cluster_vertices(&self) -> Vec<f32> {
        self.inner.fractured_cluster_vertices().to_vec()
    }

    #[wasm_bindgen(js_name = fracturedClusterIndices)]
    #[must_use]
    pub fn fractured_cluster_indices(&self) -> Vec<u32> {
        self.inner.fractured_cluster_indices().to_vec()
    }

    #[wasm_bindgen(js_name = fracturedClusterPieceIds)]
    #[must_use]
    pub fn fractured_cluster_piece_ids(&self) -> Vec<u8> {
        self.inner.fractured_cluster_piece_ids().to_vec()
    }

    #[wasm_bindgen(js_name = fracturedClusterIsFractureFace)]
    #[must_use]
    pub fn fractured_cluster_is_fracture_face(&self) -> Vec<u8> {
        self.inner.fractured_cluster_is_fracture_face().to_vec()
    }

    #[wasm_bindgen(js_name = clearFractureCache)]
    pub fn clear_fracture_cache(&mut self) {
        self.inner.clear_fracture_cache();
    }

    /// Raycast against surviving intact and residual solid AABBs.
    /// Returns `[distance, px, py, pz, nx, ny, nz, sourceId]` or empty array on miss.
    #[allow(clippy::cast_precision_loss, clippy::too_many_arguments)]
    #[must_use]
    pub fn raycast(
        &self,
        ox: f32,
        oy: f32,
        oz: f32,
        dx: f32,
        dy: f32,
        dz: f32,
        max_dist: f32,
    ) -> Vec<f32> {
        let Some(hit) = self
            .inner
            .raycast(Vec3::new(ox, oy, oz), Vec3::new(dx, dy, dz), max_dist)
        else {
            return Vec::new();
        };
        vec![
            hit.distance,
            hit.position.x,
            hit.position.y,
            hit.position.z,
            hit.normal.x,
            hit.normal.y,
            hit.normal.z,
            hit.source_id as f32,
        ]
    }

    /// Sample highest solid ground surface at `(x, z)` at or below `maxY` down to `minY` (`NaN` if open void).
    #[wasm_bindgen(js_name = sampleGroundY)]
    #[must_use]
    pub fn sample_ground_y(&self, x: f32, z: f32, max_y: f32, min_y: Option<f32>) -> f32 {
        self.inner
            .sample_ground_y(x, z, max_y, min_y.unwrap_or(-64.0))
            .unwrap_or(f32::NAN)
    }
}

/// General sparse `16x16x16` chunked SDF + blocky voxel terrain & destruction world
/// (`godot_voxel` architecture with greedy AO meshing, multi-LOD Dual Surface Nets,
/// DDA raycast, capsule collision, structural collapse, and binary `KVX1` edit logs).
#[wasm_bindgen]
pub struct VoxelWorld {
    inner: CoreVoxelWorld,
    last_mesh_verts: Vec<f32>,
    last_mesh_indices: Vec<u32>,
}

#[wasm_bindgen]
impl VoxelWorld {
    #[wasm_bindgen(constructor)]
    pub fn new(voxel_size: Option<f32>) -> Result<Self, JsValue> {
        let inner = CoreVoxelWorld::new(voxel_size.unwrap_or(0.5)).map_err(js_err)?;
        Ok(Self {
            inner,
            last_mesh_verts: Vec::new(),
            last_mesh_indices: Vec::new(),
        })
    }

    #[wasm_bindgen(js_name = voxelSize)]
    #[must_use]
    pub fn voxel_size(&self) -> f32 {
        self.inner.voxel_size()
    }

    #[wasm_bindgen(js_name = stampBox)]
    #[allow(clippy::too_many_arguments, clippy::cast_possible_truncation)]
    pub fn stamp_box(
        &mut self,
        min_x: f32,
        min_y: f32,
        min_z: f32,
        max_x: f32,
        max_y: f32,
        max_z: f32,
        material: u16,
        flags: u8,
    ) -> u32 {
        self.inner.stamp_box(
            Vec3::new(min_x, min_y, min_z),
            Vec3::new(max_x, max_y, max_z),
            material,
            flags,
        )
    }

    #[wasm_bindgen(js_name = carveSphere)]
    pub fn carve_sphere(
        &mut self,
        x: f32,
        y: f32,
        z: f32,
        radius: f32,
        power: u8,
        softness: f32,
    ) -> Vec<i32> {
        let r = self
            .inner
            .carve_sphere(Vec3::new(x, y, z), radius, power, softness);
        let mut out = Vec::with_capacity(r.affected_chunks.len() * 3);
        for k in r.affected_chunks {
            out.extend_from_slice(&[k.x, k.y, k.z]);
        }
        out
    }

    #[wasm_bindgen(js_name = carveCapsule)]
    #[allow(clippy::too_many_arguments)]
    pub fn carve_capsule(
        &mut self,
        ax: f32,
        ay: f32,
        az: f32,
        bx: f32,
        by: f32,
        bz: f32,
        radius: f32,
        power: u8,
        softness: f32,
    ) -> Vec<i32> {
        let r = self.inner.carve_capsule(
            Vec3::new(ax, ay, az),
            Vec3::new(bx, by, bz),
            radius,
            power,
            softness,
        );
        let mut out = Vec::with_capacity(r.affected_chunks.len() * 3);
        for k in r.affected_chunks {
            out.extend_from_slice(&[k.x, k.y, k.z]);
        }
        out
    }

    /// Remesh chunk `(cx, cy, cz)`. `mode`: `0 = BlockyGreedy`, `1 = SmoothSurfaceNets`.
    /// Populates `lastMeshVertices()` (12 floats/vert: pos3, norm3, uv2, col4) and `lastMeshIndices()`.
    #[wasm_bindgen(js_name = remeshChunk)]
    #[allow(clippy::cast_possible_truncation)]
    pub fn remesh_chunk(&mut self, cx: i32, cy: i32, cz: i32, mode: u8, lod: u8) -> u32 {
        self.last_mesh_verts.clear();
        self.last_mesh_indices.clear();
        let m = if mode == 1 {
            VoxelMeshMode::SmoothSurfaceNets
        } else {
            VoxelMeshMode::BlockyGreedy
        };
        let Some(mesh) = self.inner.remesh_chunk(ChunkKey::new(cx, cy, cz), m, lod) else {
            return 0;
        };
        self.last_mesh_verts
            .reserve(mesh.geometry.vertices.len() * 12);
        for v in &mesh.geometry.vertices {
            self.last_mesh_verts.extend_from_slice(&v.position);
            self.last_mesh_verts.extend_from_slice(&v.normal);
            self.last_mesh_verts.extend_from_slice(&v.uv);
            self.last_mesh_verts.extend_from_slice(&v.color);
        }
        self.last_mesh_indices = mesh.geometry.indices;
        (self.last_mesh_indices.len() / 3) as u32
    }

    #[wasm_bindgen(js_name = lastMeshVertices)]
    #[must_use]
    pub fn last_mesh_vertices(&self) -> Vec<f32> {
        self.last_mesh_verts.clone()
    }

    #[wasm_bindgen(js_name = lastMeshIndices)]
    #[must_use]
    pub fn last_mesh_indices(&self) -> Vec<u32> {
        self.last_mesh_indices.clone()
    }

    #[wasm_bindgen(js_name = encodeEditLog)]
    #[must_use]
    pub fn encode_edit_log(&self) -> Vec<u8> {
        self.inner.encode_edit_log()
    }

    #[wasm_bindgen(js_name = applyEditLog)]
    #[allow(clippy::cast_possible_truncation)]
    pub fn apply_edit_log(&mut self, bytes: &[u8]) -> Result<u32, JsValue> {
        let n = self.inner.apply_edit_log_bytes(bytes).map_err(js_err)?;
        Ok(n as u32)
    }

    #[wasm_bindgen(js_name = sampleGroundY)]
    #[must_use]
    pub fn sample_ground_y(&self, x: f32, z: f32, max_y: f32, min_y: f32) -> f32 {
        self.inner
            .sample_ground_y(x, z, max_y, min_y)
            .unwrap_or(f32::NAN)
    }
}
