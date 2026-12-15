//! Group opaque draws by resource identity. Keep blended draws in camera order.
#![cfg_attr(not(feature = "full"), allow(dead_code))]
use crate::{Bounds, Scene};
use anyhow::{bail, ensure};
use bytemuck::{Pod, Zeroable};
#[cfg(test)]
use glam::EulerRot;
use glam::{Mat3, Mat4, Vec3, Vec4};
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
use std::arch::wasm32::{
    f32x4, f32x4_abs, f32x4_add, f32x4_extract_lane, f32x4_ge, f32x4_mul, f32x4_nearest, f32x4_neg,
    f32x4_pmax, f32x4_pmin, f32x4_splat, f32x4_sub, i32x4_add, i32x4_bitmask, i32x4_eq, i32x4_shl,
    i32x4_splat, i32x4_trunc_sat_f32x4, u32x4_extract_lane, u32x4_max, u32x4_shuffle, u32x4_splat,
    v128, v128_and, v128_bitselect, v128_or, v128_xor,
};
use std::ops::Range;

/// Minimum distinct single-instance opaque geometries sharing one material to auto-merge
/// into a single unified mega-buffer draw call.
#[allow(dead_code)]
pub(crate) const MEGA_BATCH_MIN_GEOMS: usize = 8;

/// Maximum submeshes packed into one mega-buffer group (bounded by texture height).
#[allow(dead_code)]
pub(crate) const MEGA_BATCH_MAX_PER_GROUP: usize = 4096;

/// Maximum merged vertices per mega-buffer group.
#[allow(dead_code)]
const MEGA_BATCH_MAX_VERTS: usize = 1_500_000;

/// Fast bitwise affine validation returning `(is_valid, has_positive_det)`.
/// Checks row 3 == `[0, 0, 0, 1]`, bitwise IEEE-754 finiteness via max-abs bits,
/// and 3x3 determinant bounds before falling back to exact `crate::affine`.
#[inline]
#[must_use]
pub(crate) fn fast_affine_raw(raw: &[f32; 16]) -> (bool, bool) {
    let row3_ok =
        raw[3] == 0.0 && raw[7] == 0.0 && raw[11] == 0.0 && raw[15].to_bits() == 1.0_f32.to_bits();
    if !row3_ok {
        return (false, false);
    }
    let mut max_abs = 0u32;
    for idx in [0usize, 1, 2, 4, 5, 6, 8, 9, 10, 12, 13, 14] {
        max_abs = max_abs.max(raw[idx].to_bits() & 0x7fff_ffff);
    }
    if max_abs >= 0x7f80_0000 {
        return (false, false);
    }
    let cross_x = raw[5] * raw[10] - raw[6] * raw[9];
    let cross_y = raw[6] * raw[8] - raw[4] * raw[10];
    let cross_z = raw[4] * raw[9] - raw[5] * raw[8];
    let det = raw[0] * cross_x + raw[1] * cross_y + raw[2] * cross_z;
    if max_abs < 1.0e7_f32.to_bits() {
        let det_abs = det.abs();
        if det_abs > 1.0e-12 && det_abs < 1.0e12 {
            return (true, det > 0.);
        }
    }
    let mat = Mat4::from_cols_array(raw);
    (crate::affine(mat), det > 0.)
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub(crate) struct Pose {
    pub(crate) model: [[f32; 4]; 4],
    pub(crate) normal: [[f32; 4]; 3],
}
impl Pose {
    /// Pose for unlit or shadow-only draws where the shader never reads the normal matrix.
    #[inline]
    #[must_use]
    pub(crate) fn from_unlit(m: Mat4) -> Self {
        Self {
            model: m.to_cols_array_2d(),
            normal: [[0.; 4]; 3],
        }
    }

    /// Compute the full pose (with inverse-transpose normal matrix) and handedness
    /// (`det > 0`) in a single cofactor pass.
    #[inline]
    #[must_use]
    pub(crate) fn from_lit_with_front(m: Mat4) -> (Self, bool) {
        let x = m.x_axis.truncate();
        let y = m.y_axis.truncate();
        let z = m.z_axis.truncate();
        let c0 = y.cross(z);
        let c1 = z.cross(x);
        let c2 = x.cross(y);
        let det = x.dot(c0);
        let inv = 1. / det;
        let pose = Self {
            model: m.to_cols_array_2d(),
            normal: [
                (c0 * inv).extend(0.).to_array(),
                (c1 * inv).extend(0.).to_array(),
                (c2 * inv).extend(0.).to_array(),
            ],
        };
        (pose, det > 0.)
    }
}
impl From<Mat4> for Pose {
    fn from(m: Mat4) -> Self {
        Self::from_lit_with_front(m).0
    }
}

pub(crate) struct Batch {
    pub geometry: usize,
    pub material: usize,
    pub range: Range<u32>,
    pub front: bool,
}

/// Static opaque heterogeneous geometry group merged into a single mega-buffer draw call.
#[derive(Clone, Debug)]
#[allow(dead_code)]
pub(crate) struct MegaBatchGroup {
    pub material: usize,
    pub instances: Vec<usize>,
    pub total_vertices: usize,
    pub total_indices: usize,
    pub bounds: Bounds,
    pub all_front: bool,
}

/// Active visible draw for one [`MegaBatchGroup`] emitted during [`Plan::collect_inner`].
#[derive(Clone, Copy, Debug)]
#[allow(dead_code)]
pub(crate) struct MegaDraw {
    pub group: usize,
    pub material: usize,
    pub front: bool,
}

#[allow(clippy::struct_excessive_bools)]
pub(crate) struct Plan {
    opaque: Vec<usize>,
    opaque_dirty: bool,
    transmissive: Vec<usize>,
    blend: Vec<usize>,
    blend_vis: Vec<usize>,
    cached_poses: Vec<Pose>,
    bounds: Vec<Bounds>,
    single_opaque_pair: Option<(usize, usize)>,
    single_scene_bounds: Option<Bounds>,
    single_all_front: Option<bool>,
    single_models_back: Vec<Mat4>,
    single_trs: Vec<f32>,
    all_white: Option<bool>,
    pub single_models: Vec<Mat4>,
    pub single_models_dirty_scene: bool,
    pub batches: Vec<Batch>,
    #[cfg(feature = "extras")]
    #[allow(dead_code)]
    pub mega_groups: Vec<MegaBatchGroup>,
    #[cfg(feature = "extras")]
    #[allow(dead_code)]
    pub mega_draws: Vec<MegaDraw>,
    pub poses: Vec<Pose>,
    #[cfg(feature = "extras")]
    pub unlit_models: Vec<Mat4>,
    pub triangles: usize,
    pub has_lit: bool,
    pub has_transmissive: bool,
    pub transmissive_range: Range<usize>,
    pub need_poses: bool,
    pub shadow_only: bool,
    shadow_frustums: Vec<[FrustumPlane; 6]>,
}
impl Plan {
    pub fn new(scene: &Scene, bounds: Vec<Bounds>) -> Self {
        let mut opaque = Vec::new();
        let mut transmissive = Vec::new();
        let mut blend = Vec::new();
        for (idx, inst) in scene.instances.iter().enumerate() {
            let mat = &scene.materials[inst.material];
            if mat.transmission > 0.01 {
                transmissive.push(idx);
            } else if mat.is_blended() {
                blend.push(idx);
            } else {
                opaque.push(idx);
            }
        }
        crate::compact_sort_by(&mut opaque, |a, b| {
            opaque_sort_key(scene, *a).cmp(&opaque_sort_key(scene, *b))
        });
        let allow_single = !scene.has_custom_instance_states()
            && scene.environment.active_layer_mask == u32::MAX
            && scene.environment.override_material.is_none();
        let single_opaque_pair = if allow_single
            && blend.is_empty()
            && transmissive.is_empty()
            && !scene.instances.is_empty()
        {
            let first = scene.instances[0];
            let first_mat = &scene.materials[first.material];
            let uniform = !first_mat.has_custom_pipeline_state()
                && first_mat.raw_shader.is_none()
                && first_mat.custom_shader.is_none()
                && scene.instances[1..]
                    .iter()
                    .all(|inst| inst.geometry == first.geometry && inst.material == first.material);
            uniform.then_some((first.geometry, first.material))
        } else {
            None
        };
        let single_models = if single_opaque_pair.is_some() {
            Vec::with_capacity(scene.instances.len())
        } else {
            Vec::new()
        };
        let mut plan = Self {
            opaque,
            opaque_dirty: false,
            transmissive,
            blend,
            blend_vis: Vec::new(),
            cached_poses: Vec::new(),
            bounds,
            single_opaque_pair,
            single_scene_bounds: None,
            single_all_front: None,
            single_models_back: Vec::new(),
            single_trs: Vec::new(),
            all_white: None,
            single_models,
            single_models_dirty_scene: false,
            batches: Vec::with_capacity(scene.instances.len()),
            #[cfg(feature = "extras")]
            mega_groups: Vec::new(),
            #[cfg(feature = "extras")]
            mega_draws: Vec::new(),
            poses: Vec::with_capacity(scene.instances.len()),
            #[cfg(feature = "extras")]
            unlit_models: Vec::new(),
            triangles: 0,
            has_lit: false,
            has_transmissive: false,
            transmissive_range: 0..0,
            need_poses: false,
            shadow_only: false,
            shadow_frustums: Vec::new(),
        };
        plan.refresh_bounds_fast(scene);
        plan
    }
    #[must_use]
    #[allow(dead_code)]
    pub fn opaque_batches(&self) -> &[Batch] {
        &self.batches[..self.transmissive_range.start]
    }
    #[must_use]
    #[allow(dead_code)]
    pub fn transmissive_batches(&self) -> &[Batch] {
        &self.batches[self.transmissive_range.clone()]
    }
    #[must_use]
    #[allow(dead_code)]
    pub fn blend_batches(&self) -> &[Batch] {
        &self.batches[self.transmissive_range.end..]
    }
    #[must_use]
    #[allow(dead_code)]
    pub fn single_opaque_info(&self) -> Option<(usize, usize, Bounds)> {
        self.single_opaque_pair
            .map(|(geom, mat)| (geom, mat, self.bounds[geom]))
    }
    #[cfg(feature = "extras")]
    #[must_use]
    #[allow(dead_code)]
    pub fn use_compact_models(&self) -> bool {
        !self.unlit_models.is_empty()
    }
    #[must_use]
    #[allow(dead_code, clippy::unused_self)]
    pub fn has_mega_groups(&self) -> bool {
        #[cfg(feature = "extras")]
        {
            !self.mega_groups.is_empty()
        }
        #[cfg(not(feature = "extras"))]
        {
            false
        }
    }
    #[must_use]
    #[allow(dead_code, clippy::unused_self)]
    pub fn mega_draws_len(&self) -> usize {
        #[cfg(feature = "extras")]
        {
            self.mega_draws.len()
        }
        #[cfg(not(feature = "extras"))]
        {
            0
        }
    }
    /// Detect static non-skinned, non-morphed opaque material groups with at least
    /// [`MEGA_BATCH_MIN_GEOMS`] distinct single-instance geometries and partition them
    /// out of `self.opaque` into [`Self::mega_groups`] so each group draws in one call.
    #[cfg(feature = "extras")]
    #[allow(dead_code, clippy::too_many_lines)]
    pub fn enable_mega_batching(
        &mut self,
        scene: &Scene,
        excluded_geoms: &[bool],
        max_group_instances: usize,
    ) {
        let had_mega = !self.mega_groups.is_empty();
        self.mega_groups.clear();
        self.mega_draws.clear();
        if had_mega {
            self.opaque.clear();
            for (idx, inst) in scene.instances.iter().enumerate() {
                let mat = &scene.materials[inst.material];
                if mat.transmission <= 0.01 && !mat.is_blended() {
                    self.opaque.push(idx);
                }
            }
            self.sort_opaque(scene);
        }
        if scene.has_custom_instance_states()
            || scene.environment.active_layer_mask != u32::MAX
            || scene.environment.override_material.is_some()
        {
            return;
        }
        let eligible_count = self
            .opaque
            .iter()
            .filter(|&&idx| {
                let inst = scene.instances[idx];
                let mat = &scene.materials[inst.material];
                !excluded_geoms.get(inst.geometry).copied().unwrap_or(false)
                    && mat.custom_shader.is_none()
                    && mat.raw_shader.is_none()
                    && !mat.has_custom_pipeline_state()
            })
            .count();
        if eligible_count < MEGA_BATCH_MIN_GEOMS {
            return;
        }

        let mut pairs: Vec<(usize, usize)> = self
            .opaque
            .iter()
            .map(|&idx| {
                let inst = scene.instances[idx];
                (inst.geometry, inst.material)
            })
            .collect();
        crate::compact_sort_by(&mut pairs, Ord::cmp);
        let mut unique_pairs: Vec<(usize, usize)> = Vec::new();
        let mut p_i = 0;
        while p_i < pairs.len() {
            let p = pairs[p_i];
            let mut p_j = p_i + 1;
            while p_j < pairs.len() && pairs[p_j] == p {
                p_j += 1;
            }
            if p_j - p_i == 1 {
                unique_pairs.push(p);
            }
            p_i = p_j;
        }
        let mut cpu_morphed = vec![false; scene.geometries.len()];
        for morph in &scene.morph_targets {
            if let Some(slot) = cpu_morphed.get_mut(morph.geometry) {
                *slot = true;
            }
        }

        let mut by_material: Vec<(usize, usize)> = Vec::new();
        for &idx in &self.opaque {
            let inst = scene.instances[idx];
            let mat = &scene.materials[inst.material];
            if mat.custom_shader.is_some() || mat.has_custom_pipeline_state() {
                continue;
            }
            if excluded_geoms.get(inst.geometry).copied().unwrap_or(false)
                || cpu_morphed.get(inst.geometry).copied().unwrap_or(false)
                || scene.morph_targets_for(inst.geometry).is_some()
            {
                continue;
            }
            if unique_pairs
                .binary_search(&(inst.geometry, inst.material))
                .is_err()
            {
                continue;
            }
            by_material.push((inst.material, idx));
        }
        crate::compact_sort_by(&mut by_material, |a, b| a.0.cmp(&b.0));

        let cap = max_group_instances.clamp(MEGA_BATCH_MIN_GEOMS, MEGA_BATCH_MAX_PER_GROUP);
        let mut mat_ranges: Vec<(usize, usize, usize)> = Vec::new();
        let mut r_i = 0;
        while r_i < by_material.len() {
            let mat_idx = by_material[r_i].0;
            let mut r_j = r_i + 1;
            while r_j < by_material.len() && by_material[r_j].0 == mat_idx {
                r_j += 1;
            }
            if r_j - r_i >= MEGA_BATCH_MIN_GEOMS {
                mat_ranges.push((mat_idx, r_i, r_j));
            }
            r_i = r_j;
        }
        if mat_ranges.is_empty() {
            return;
        }

        let mut in_mega = vec![false; scene.instances.len()];
        for (mat_idx, r_start, r_end) in mat_ranges {
            let mut cur_instances = Vec::new();
            let mut cur_verts = 0usize;
            let mut cur_indices = 0usize;
            for &(_, inst_idx) in &by_material[r_start..r_end] {
                let geom = &scene.geometries[scene.instances[inst_idx].geometry];
                let vlen = geom.vertices.len();
                let ilen = geom.indices.len();
                if vlen > MEGA_BATCH_MAX_VERTS {
                    continue;
                }
                if !cur_instances.is_empty()
                    && (cur_instances.len() >= cap || cur_verts + vlen > MEGA_BATCH_MAX_VERTS)
                {
                    let (bounds, all_front) =
                        compute_instance_group_bounds(scene, &self.bounds, &cur_instances);
                    for &id in &cur_instances {
                        in_mega[id] = true;
                    }
                    self.mega_groups.push(MegaBatchGroup {
                        material: mat_idx,
                        instances: std::mem::take(&mut cur_instances),
                        total_vertices: cur_verts,
                        total_indices: cur_indices,
                        bounds,
                        all_front,
                    });
                    cur_verts = 0;
                    cur_indices = 0;
                }
                cur_instances.push(inst_idx);
                cur_verts += vlen;
                cur_indices += ilen;
            }
            if !cur_instances.is_empty() {
                let (bounds, all_front) =
                    compute_instance_group_bounds(scene, &self.bounds, &cur_instances);
                for &id in &cur_instances {
                    in_mega[id] = true;
                }
                self.mega_groups.push(MegaBatchGroup {
                    material: mat_idx,
                    instances: cur_instances,
                    total_vertices: cur_verts,
                    total_indices: cur_indices,
                    bounds,
                    all_front,
                });
            }
        }
        if !self.mega_groups.is_empty() {
            self.opaque.retain(|&idx| !in_mega[idx]);
            self.single_opaque_pair = None;
        }
    }
    /// Refresh world AABBs and handedness flags for every active [`MegaBatchGroup`].
    #[cfg(feature = "extras")]
    #[allow(dead_code)]
    pub fn refresh_mega_bounds(&mut self, scene: &Scene) {
        for group in &mut self.mega_groups {
            let (bounds, all_front) =
                compute_instance_group_bounds(scene, &self.bounds, &group.instances);
            group.bounds = bounds;
            group.all_front = all_front;
        }
    }
    fn is_all_white(&mut self, scene: &Scene) -> bool {
        *self.all_white.get_or_insert_with(|| {
            scene.geometries.iter().all(|g| {
                g.vertices
                    .iter()
                    .all(|v| v.color.map(f32::to_bits) == [1f32.to_bits(); 4])
            })
        })
    }
    pub fn update_bound(&mut self, index: usize, bounds: Bounds) {
        self.bounds[index] = bounds;
        self.single_scene_bounds = None;
        self.single_all_front = None;
    }
    pub fn push_geometry_bound(&mut self, bounds: Bounds) {
        self.bounds.push(bounds);
        self.all_white = None;
        self.single_scene_bounds = None;
        self.single_all_front = None;
    }
    /// Disable single-pair and mega-batch fast paths when live runtime mutations
    /// alter scene topology, visibility, or materials.
    pub fn disable_fast_paths(&mut self) {
        self.single_opaque_pair = None;
        self.single_scene_bounds = None;
        self.single_all_front = None;
        self.single_models.clear();
        self.single_models_back.clear();
        self.single_trs.clear();
        self.single_models_dirty_scene = false;
    }
    /// Register a newly appended instance at `inst_idx` in O(1) without rebuilding the full plan.
    pub fn add_instance(&mut self, scene: &Scene, inst_idx: usize) {
        self.sync_single_models_to_scene_readonly(scene);
        self.disable_fast_paths();
        if let Some(slot) = self.cached_poses.get_mut(inst_idx) {
            *slot = Pose::zeroed();
        }
        let mat = &scene.materials[scene.instances[inst_idx].material];
        if mat.transmission > 0.01 {
            self.transmissive.push(inst_idx);
        } else if mat.is_blended() {
            self.blend.push(inst_idx);
        } else {
            self.opaque.push(inst_idx);
            self.opaque_dirty = true;
        }
    }
    /// Re-bucket `inst_idx` after a live material or render-order swap without full re-import.
    pub fn reclassify_instance(&mut self, scene: &Scene, inst_idx: usize) {
        self.disable_fast_paths();
        self.opaque.retain(|&i| i != inst_idx);
        self.transmissive.retain(|&i| i != inst_idx);
        self.blend.retain(|&i| i != inst_idx);
        let mat = &scene.materials[scene.instances[inst_idx].material];
        if mat.transmission > 0.01 {
            self.transmissive.push(inst_idx);
        } else if mat.is_blended() {
            self.blend.push(inst_idx);
        } else {
            self.opaque.push(inst_idx);
            self.opaque_dirty = true;
        }
    }
    fn sort_opaque(&mut self, scene: &Scene) {
        crate::compact_sort_by(&mut self.opaque, |a, b| {
            opaque_sort_key(scene, *a).cmp(&opaque_sort_key(scene, *b))
        });
    }
}

#[inline(never)]
fn cached_lit_pose(cache: &mut Vec<Pose>, idx: usize, m: Mat4) -> (Pose, bool) {
    while cache.len() <= idx {
        cache.push(Pose::zeroed());
    }
    let entry = &mut cache[idx];
    if entry.normal[0][3] != 0.0 && bytemuck::bytes_of(&entry.model) == bytemuck::bytes_of(&m) {
        return (*entry, entry.normal[0][3] > 0.0);
    }
    let (mut p, front) = Pose::from_lit_with_front(m);
    p.normal[0][3] = if front { 1.0 } else { -1.0 };
    *entry = p;
    (p, front)
}

fn opaque_sort_key(
    scene: &Scene,
    idx: usize,
) -> (i32, bool, u8, bool, Option<u32>, bool, usize, usize) {
    let x = scene.instances[idx];
    let m = &scene.materials[x.material];
    let morphed = scene.morph_targets_for(x.geometry).is_some();
    (
        scene.effective_render_order(idx),
        m.unlit,
        m.effective_cull_mode() as u8,
        m.alpha_cutoff > 0.0,
        m.raw_shader,
        morphed,
        x.geometry,
        x.material,
    )
}

impl Plan {
    fn sync_single_models_to_scene_readonly(&mut self, _scene: &Scene) {
        self.single_models_dirty_scene = false;
    }
    pub fn invalidate_scene_bounds(&mut self) {
        self.single_scene_bounds = None;
        self.single_all_front = None;
    }
    /// Copy `raw_mats` into contiguous `self.single_models` and compute the
    /// scene-wide world AABB in one contiguous pass, skipping strided writes to
    /// `scene.instances`. Call [`Self::sync_single_models_to_scene`] lazily before
    /// any path that reads `scene.instances`.
    #[allow(dead_code)]
    pub fn set_single_models_fused(
        &mut self,
        raw_mats: &[[f32; 16]],
        single_half: Vec3,
        origin_centered: bool,
        all_front: bool,
    ) {
        self.single_models.clear();
        if self.single_models.capacity() < raw_mats.len() {
            self.single_models
                .reserve(raw_mats.len() - self.single_models.capacity());
        }
        if raw_mats.is_empty() {
            self.single_scene_bounds = None;
            self.single_all_front = None;
            self.single_models_dirty_scene = true;
            return;
        }
        let local_center = self
            .single_opaque_pair
            .map_or(Vec3::ZERO, |(geom, _)| self.bounds[geom].center);
        let bounds = accumulate_models_from_raw(
            raw_mats,
            &mut self.single_models,
            local_center,
            single_half,
            origin_centered,
        );
        self.single_scene_bounds = Some(bounds);
        self.single_all_front = Some(all_front);
        self.single_models_dirty_scene = true;
    }
    /// Return a mutable `f32` staging slice of length `count * 16` backed by
    /// `single_models_back` when this plan is a `single_opaque_pair` with
    /// `count == single_models.len()`. Callers can copy a JS `Float32Array`
    /// straight into this slice and validate/commit in-place via
    /// [`Self::update_single_models_in_place`] with zero extra buffer copy.
    #[allow(dead_code)]
    pub fn single_models_staging_mut(&mut self, count: usize) -> Option<&mut [f32]> {
        self.single_opaque_pair?;
        if count != self.single_models.len() {
            return None;
        }
        if self.single_models_back.len() != count {
            self.single_models_back.resize(count, Mat4::IDENTITY);
        }
        Some(bytemuck::cast_slice_mut::<Mat4, f32>(
            &mut self.single_models_back,
        ))
    }
    /// In-place atomic validate + world AABB computation over `single_models_back`
    /// (populated via [`Self::single_models_staging_mut`]), swapping into
    /// `single_models` in O(1) on change. Returns `Ok(false)` when unchanged,
    /// `Ok(true)` when updated (`single_models_dirty_scene = true`), or `Err`
    /// without mutating `single_models`.
    ///
    /// # Errors
    /// Rejects non-finite, non-affine, or singular transforms atomically.
    #[allow(dead_code)]
    pub fn update_single_models_in_place(&mut self, count: usize) -> anyhow::Result<bool> {
        let Some((geom, _)) = self.single_opaque_pair else {
            bail!("not a single-opaque-pair plan");
        };
        ensure!(
            count == self.single_models.len() && self.single_models_back.len() == count,
            "invalid matrix count"
        );
        if count == 0 {
            return Ok(false);
        }
        if bytemuck::cast_slice::<Mat4, u32>(&self.single_models)
            == bytemuck::cast_slice::<Mat4, u32>(&self.single_models_back)
        {
            return Ok(false);
        }
        let raw_mats: &[[f32; 16]] = bytemuck::cast_slice(&self.single_models_back);
        let (bounds, all_front) = validate_and_bounds_raw(raw_mats, self.bounds[geom])?;
        std::mem::swap(&mut self.single_models, &mut self.single_models_back);
        self.single_scene_bounds = Some(bounds);
        self.single_all_front = Some(all_front);
        self.single_models_dirty_scene = true;
        Ok(true)
    }
    /// Return a mutable `f32` TRS staging slice of length `count * 9`
    /// (`[tx, ty, tz, rx, ry, rz, sx, sy, sz]` per instance, XYZ Euler radians)
    /// when this plan is a `single_opaque_pair` with `count == single_models.len()`.
    /// Lazily initialized from `single_models` on first access so initial placements
    /// and scales are preserved automatically.
    #[allow(dead_code)]
    pub fn single_trs_staging_mut(&mut self, count: usize) -> Option<&mut [f32]> {
        self.single_opaque_pair?;
        if count != self.single_models.len() {
            return None;
        }
        let target_len = count.checked_mul(9)?;
        if self.single_trs.len() != target_len {
            self.single_trs.clear();
            self.single_trs.reserve(target_len);
            for &m in &self.single_models {
                let (s, q, t) = m.to_scale_rotation_translation();
                let r = Mat3::from_quat(q);
                let sy = r.z_axis.x.clamp(-1.0, 1.0);
                let ry = sy.asin();
                let (rx, rz) = if sy.abs() < 0.999_999 {
                    (
                        (-r.z_axis.y).atan2(r.z_axis.z),
                        (-r.y_axis.x).atan2(r.x_axis.x),
                    )
                } else if sy > 0.0 {
                    (r.x_axis.y.atan2(r.y_axis.y), 0.0)
                } else {
                    ((-r.x_axis.y).atan2(r.y_axis.y), 0.0)
                };
                self.single_trs
                    .extend_from_slice(&[t.x, t.y, t.z, rx, ry, rz, s.x, s.y, s.z]);
            }
        }
        Some(&mut self.single_trs)
    }
    /// Atomically validate and compose `single_trs` (`[tx, ty, tz, rx, ry, rz, sx, sy, sz]`
    /// per instance, XYZ Euler radians) into `single_models` with fused world AABB
    /// computation using 4-wide WASM SIMD128 trig and matrix composition.
    ///
    /// # Errors
    /// Rejects non-finite, out-of-range, or zero/singular scale transforms atomically
    /// without mutating `single_models`.
    #[allow(dead_code)]
    pub fn update_single_models_from_trs(&mut self, count: usize) -> anyhow::Result<bool> {
        let Some((geom, _)) = self.single_opaque_pair else {
            bail!("not a single-opaque-pair plan");
        };
        ensure!(
            count == self.single_models.len() && self.single_trs.len() == count * 9,
            "invalid TRS buffer count"
        );
        if count == 0 {
            return Ok(false);
        }
        if self.single_models_back.len() != count {
            self.single_models_back.resize(count, Mat4::IDENTITY);
        }
        let trs: &[[f32; 9]] = bytemuck::cast_slice(&self.single_trs);
        let (bounds, all_front) =
            compose_trs_to_models(trs, &mut self.single_models_back, self.bounds[geom])?;
        std::mem::swap(&mut self.single_models, &mut self.single_models_back);
        self.single_scene_bounds = Some(bounds);
        self.single_all_front = Some(all_front);
        self.single_models_dirty_scene = true;
        Ok(true)
    }
    /// Single-pass atomic validate + contiguous copy + world AABB computation for
    /// `single_opaque_pair` scenes. Returns `Ok(false)` via contiguous `memcmp` when
    /// unchanged, `Ok(true)` when updated (`single_models_dirty_scene = true`), or
    /// `Err` without mutating `self.single_models`.
    ///
    /// # Errors
    /// Rejects non-finite, non-affine, or singular transforms atomically.
    #[allow(dead_code)]
    pub fn update_single_models_validated(
        &mut self,
        raw_mats: &[[f32; 16]],
    ) -> anyhow::Result<bool> {
        let Some((geom, _)) = self.single_opaque_pair else {
            bail!("not a single-opaque-pair plan");
        };
        ensure!(
            raw_mats.len() == self.single_models.len(),
            "invalid matrix count"
        );
        if raw_mats.is_empty() {
            return Ok(false);
        }
        if bytemuck::cast_slice::<Mat4, u32>(&self.single_models)
            == bytemuck::cast_slice::<[f32; 16], u32>(raw_mats)
        {
            return Ok(false);
        }
        let (bounds, all_front) = validate_and_bounds_raw(raw_mats, self.bounds[geom])?;
        bytemuck::cast_slice_mut::<Mat4, [f32; 16]>(&mut self.single_models)
            .copy_from_slice(raw_mats);
        self.single_scene_bounds = Some(bounds);
        self.single_all_front = Some(all_front);
        self.single_models_dirty_scene = true;
        Ok(true)
    }
    /// Lazily flush contiguous `self.single_models` back into `scene.instances`
    /// before any non-single-unlit or CPU path reads `scene.instances`.
    #[allow(dead_code)]
    pub fn sync_single_models_to_scene(&mut self, scene: &mut Scene) {
        if self.single_models_dirty_scene {
            for (inst, &model) in scene.instances.iter_mut().zip(&self.single_models) {
                inst.transform = model;
            }
            self.single_models_dirty_scene = false;
        }
    }
    /// Fast whole-scene bounds and handedness update after bulk transform edits.
    /// For single-pair opaque scenes (such as instanced cubes), computes the
    /// scene-wide world AABB in one tight SIMD-friendly pass so `collect_compact_mvp`
    /// and `collect_single_unlit` can test whole-frustum containment once.
    pub fn refresh_bounds_fast(&mut self, scene: &Scene) {
        self.refresh_bounds_fast_with_front(scene, None);
    }
    /// Variant of [`Self::refresh_bounds_fast`] that accepts a precomputed
    /// `known_all_front` hint from `set_transforms` to avoid recomputing
    /// per-instance 3x3 determinants.
    pub fn refresh_bounds_fast_with_front(&mut self, scene: &Scene, known_all_front: Option<bool>) {
        let Some((geom, mat_idx)) = self.single_opaque_pair else {
            self.single_scene_bounds = None;
            self.single_all_front = None;
            #[cfg(feature = "extras")]
            if !self.mega_groups.is_empty() {
                self.refresh_mega_bounds(scene);
            }
            return;
        };
        if scene.instances.is_empty() {
            self.single_scene_bounds = None;
            self.single_all_front = None;
            return;
        }
        if !self.single_models_dirty_scene {
            self.single_models.clear();
            if self.single_models.capacity() < scene.instances.len() {
                self.single_models
                    .reserve(scene.instances.len() - self.single_models.capacity());
            }
            self.single_models
                .extend(scene.instances.iter().map(|inst| inst.transform));
        }
        let geom_bounds = self.bounds[geom];
        let check_front = !scene.materials[mat_idx].double_sided && known_all_front.is_none();
        let (bounds, min_det) =
            compute_models_bounds(&self.single_models, geom_bounds, check_front);
        self.single_scene_bounds = Some(bounds);
        self.single_all_front = known_all_front.or_else(|| check_front.then_some(min_det > 0.));
    }
    pub fn refresh_bounds(&mut self, scene: &Scene) {
        for (b, g) in self.bounds.iter_mut().zip(&scene.geometries) {
            *b = g.bounds();
        }
        self.all_white = None;
        self.refresh_bounds_fast(scene);
    }
    /// Check whether this plan qualifies for the contiguous single-unlit fast path
    /// (zero mirrored/lit/emissive/non-white/projected fallback possible).
    #[must_use]
    #[allow(dead_code)]
    pub fn can_collect_single_unlit(
        &mut self,
        scene: &Scene,
        projected_geoms: &[bool],
        force_normals: bool,
    ) -> bool {
        if force_normals || self.single_models.is_empty() {
            return false;
        }
        let Some((geom, mat_idx)) = self.single_opaque_pair else {
            return false;
        };
        if projected_geoms.get(geom).copied().unwrap_or(false) {
            return false;
        }
        if scene.has_custom_instance_states()
            || scene.environment.active_layer_mask != u32::MAX
            || scene.environment.override_material.is_some()
        {
            return false;
        }
        let mat = &scene.materials[mat_idx];
        mat.unlit
            && !mat.is_blended()
            && !mat.has_custom_pipeline_state()
            && mat.emissive.iter().all(|&val| val == 0.)
            && (mat.double_sided || self.single_all_front == Some(true))
            && self.is_all_white(scene)
    }
    /// Fast draw collection for `single_opaque_pair` plain unlit scenes reading
    /// directly from contiguous `self.single_models` (zero strided `scene.instances`
    /// walks).
    ///
    /// Returns `true` when `!pre_multiply_mvp` and the whole scene is inside the
    /// frustum so the caller can upload `self.single_models` straight to the GPU
    /// with zero copy and zero CPU `gl_vp * model` multiplies.
    ///
    /// Returns `false` when `self.unlit_models` was populated with `gl_vp * model`
    /// from contiguous `self.single_models` (or cleared if completely offscreen).
    #[cfg(feature = "extras")]
    #[allow(dead_code)]
    pub fn collect_single_unlit(
        &mut self,
        scene: &Scene,
        wgpu_vp: Mat4,
        gl_vp: Mat4,
        pre_multiply_mvp: bool,
    ) -> bool {
        let Some((geom, mat_idx)) = self.single_opaque_pair else {
            return false;
        };
        self.batches.clear();
        self.mega_draws.clear();
        self.poses.clear();
        self.unlit_models.clear();
        self.triangles = 0;
        self.has_lit = false;
        self.has_transmissive = false;
        self.transmissive_range = 0..0;
        self.need_poses = false;

        let planes = frustum_planes(wgpu_vp);
        let double_sided = scene.materials[mat_idx].double_sided;
        let tris_per_inst = scene.geometries[geom].indices.len() / 3;
        if let Some(scene_bounds) = self.single_scene_bounds {
            if !visible_aabb(scene_bounds, &planes) {
                return false;
            }
            if completely_inside(scene_bounds, &planes)
                && (double_sided || self.single_all_front == Some(true))
            {
                let count =
                    u32::try_from(self.single_models.len()).expect("validated instance budget");
                if count == 0 {
                    return false;
                }
                if !pre_multiply_mvp {
                    self.triangles = self.single_models.len() * tris_per_inst;
                    self.batches.push(Batch {
                        geometry: geom,
                        material: mat_idx,
                        range: 0..count,
                        front: true,
                    });
                    self.transmissive_range = 1..1;
                    return true;
                }
                if self.unlit_models.capacity() < self.single_models.len() {
                    self.unlit_models
                        .reserve(self.single_models.len() - self.unlit_models.capacity());
                }
                self.unlit_models
                    .extend(self.single_models.iter().map(|&model| gl_vp * model));
                self.triangles = self.unlit_models.len() * tris_per_inst;
                self.batches.push(Batch {
                    geometry: geom,
                    material: mat_idx,
                    range: 0..count,
                    front: true,
                });
                self.transmissive_range = 1..1;
                return false;
            }
        }

        let bounds = self.bounds[geom];
        let zero_center = bounds.center.to_array().iter().all(|&val| val == 0.);
        if self.unlit_models.capacity() < self.single_models.len() {
            self.unlit_models
                .reserve(self.single_models.len() - self.unlit_models.capacity());
        }
        if zero_center {
            for &model in &self.single_models {
                if visible_origin_bounds(bounds.half, model, &planes) {
                    self.unlit_models.push(gl_vp * model);
                }
            }
        } else {
            for &model in &self.single_models {
                if visible(bounds, model, &planes) {
                    self.unlit_models.push(gl_vp * model);
                }
            }
        }
        let count = u32::try_from(self.unlit_models.len()).expect("validated instance budget");
        if count > 0 {
            self.triangles = self.unlit_models.len() * tris_per_inst;
            self.batches.push(Batch {
                geometry: geom,
                material: mat_idx,
                range: 0..count,
                front: true,
            });
            self.transmissive_range = 1..1;
        }
        false
    }
    #[allow(dead_code)]
    pub fn collect(&mut self, scene: &Scene, vp: Mat4, eye: Vec3) {
        self.collect_inner(scene, vp, eye, &[], false, None);
    }
    #[allow(dead_code)]
    pub fn collect_with_skip_poses(
        &mut self,
        scene: &Scene,
        vp: Mat4,
        eye: Vec3,
        projected_geoms: &[bool],
    ) {
        self.collect_inner(scene, vp, eye, projected_geoms, false, None);
    }
    pub fn collect_with_options(
        &mut self,
        scene: &Scene,
        vp: Mat4,
        eye: Vec3,
        projected_geoms: &[bool],
        force_normals: bool,
    ) {
        self.collect_inner(scene, vp, eye, projected_geoms, force_normals, None);
    }
    #[allow(dead_code)]
    pub fn collect_compact(
        &mut self,
        scene: &Scene,
        vp: Mat4,
        eye: Vec3,
        projected_geoms: &[bool],
        force_normals: bool,
    ) {
        self.collect_inner(
            scene,
            vp,
            eye,
            projected_geoms,
            force_normals,
            Some(CompactMode::World),
        );
    }
    /// Collect shadow-casting opaque instances against the union of light/cascade shadow frustums
    /// (never the camera frustum) so off-camera objects still cast shadows into the view.
    #[allow(dead_code)]
    pub fn collect_shadow_casters(
        &mut self,
        scene: &Scene,
        light_vps: &[Mat4],
        gl_vp: Mat4,
        eye: Vec3,
    ) {
        self.shadow_frustums.clear();
        for &vp in light_vps {
            self.shadow_frustums.push(frustum_planes(vp));
        }
        self.shadow_only = true;
        self.collect_compact_mvp(scene, Mat4::IDENTITY, gl_vp, eye, &[], false);
        self.shadow_only = false;
        self.shadow_frustums.clear();
    }

    /// Collect shadow-casting opaque instances for one specific cascade/spot light frustum,
    /// avoiding redundant draws of distant casters inside the tight near cascade.
    #[allow(dead_code)]
    pub fn collect_shadow_casters_single(
        &mut self,
        scene: &Scene,
        light_vp: Mat4,
        gl_vp: Mat4,
        eye: Vec3,
    ) {
        self.shadow_frustums.clear();
        self.shadow_frustums.push(frustum_planes(light_vp));
        self.shadow_only = true;
        self.collect_compact_mvp(scene, Mat4::IDENTITY, gl_vp, eye, &[], false);
        self.shadow_only = false;
        self.shadow_frustums.clear();
    }

    /// Collect batches and, for unlit plain non-projected scenes, write pre-multiplied
    /// `gl_vp * model` matrices directly into `unlit_models` (64B/instance) so the
    /// vertex shader performs only a single matrix-vector multiply per vertex.
    #[allow(dead_code)]
    #[allow(clippy::too_many_arguments)]
    pub fn collect_compact_mvp(
        &mut self,
        scene: &Scene,
        wgpu_vp: Mat4,
        gl_vp: Mat4,
        eye: Vec3,
        projected_geoms: &[bool],
        force_normals: bool,
    ) {
        #[cfg(not(feature = "extras"))]
        {
            let _ = gl_vp;
            self.collect_inner(scene, wgpu_vp, eye, projected_geoms, force_normals, None);
        }
        #[cfg(feature = "extras")]
        {
            if !self.shadow_only
                && !force_normals
                && !scene.has_custom_instance_states()
                && scene.environment.active_layer_mask == u32::MAX
                && scene.environment.override_material.is_none()
                && let Some((geom, mat_idx)) = self.single_opaque_pair
            {
                let mat = &scene.materials[mat_idx];
                let not_projected = !projected_geoms.get(geom).copied().unwrap_or(false);
                if mat.unlit
                    && !mat.is_blended()
                    && !mat.has_custom_pipeline_state()
                    && not_projected
                    && mat.emissive.iter().all(|&val| val == 0.)
                    && self.is_all_white(scene)
                {
                    let planes = frustum_planes(wgpu_vp);
                    if self.collect_single_unlit_mvp(scene, geom, mat_idx, gl_vp, &planes) {
                        return;
                    }
                }
            }
            let mode = if !self.shadow_only
                && !force_normals
                && scene.environment.override_material.is_none()
                && scene.materials.iter().all(|mat| {
                    mat.unlit
                        && !mat.has_custom_pipeline_state()
                        && mat.emissive.iter().all(|&val| val == 0.)
                })
                && self.is_all_white(scene)
            {
                Some(CompactMode::Mvp(gl_vp))
            } else {
                None
            };
            self.collect_inner(scene, wgpu_vp, eye, projected_geoms, force_normals, mode);
        }
    }

    #[cfg(feature = "extras")]
    fn collect_single_unlit_mvp(
        &mut self,
        scene: &Scene,
        geom: usize,
        mat_idx: usize,
        gl_vp: Mat4,
        planes: &[FrustumPlane; 6],
    ) -> bool {
        self.batches.clear();
        self.mega_draws.clear();
        self.poses.clear();
        self.unlit_models.clear();
        self.triangles = 0;
        self.has_lit = false;
        self.has_transmissive = false;
        self.transmissive_range = 0..0;
        self.need_poses = false;

        let bounds = self.bounds[geom];
        let zero_center = bounds.center.to_array().iter().all(|&val| val == 0.);
        let double_sided = scene.materials[mat_idx].double_sided;
        if self.unlit_models.capacity() < scene.instances.len() {
            self.unlit_models
                .reserve(scene.instances.len() - self.unlit_models.capacity());
        }
        if let Some(scene_bounds) = self.single_scene_bounds {
            if !visible_aabb(scene_bounds, planes) {
                return true;
            }
            if completely_inside(scene_bounds, planes)
                && (double_sided || self.single_all_front == Some(true))
            {
                if self.single_models.len() == scene.instances.len() {
                    self.unlit_models
                        .extend(self.single_models.iter().map(|&model| gl_vp * model));
                } else {
                    self.unlit_models
                        .extend(scene.instances.iter().map(|inst| gl_vp * inst.transform));
                }
                let count =
                    u32::try_from(self.unlit_models.len()).expect("validated instance budget");
                if count > 0 {
                    let tris_per_inst = scene.geometries[geom].indices.len() / 3;
                    self.triangles = self.unlit_models.len() * tris_per_inst;
                    self.batches.push(Batch {
                        geometry: geom,
                        material: mat_idx,
                        range: 0..count,
                        front: true,
                    });
                    self.transmissive_range = 1..1;
                }
                return true;
            }
        }
        for inst in &scene.instances {
            let model = inst.transform;
            let visible_inst = if zero_center {
                visible_origin_bounds(bounds.half, model, planes)
            } else {
                visible(bounds, model, planes)
            };
            if !visible_inst {
                continue;
            }
            if !double_sided {
                let ax = model.x_axis.truncate();
                let ay = model.y_axis.truncate();
                let az = model.z_axis.truncate();
                if ax.dot(ay.cross(az)) <= 0. {
                    // Mirrored single-sided draw needs fragment handedness from world model.
                    self.unlit_models.clear();
                    return false;
                }
            }
            self.unlit_models.push(gl_vp * model);
        }
        let count = u32::try_from(self.unlit_models.len()).expect("validated instance budget");
        if count > 0 {
            let tris_per_inst = scene.geometries[geom].indices.len() / 3;
            self.triangles = self.unlit_models.len() * tris_per_inst;
            self.batches.push(Batch {
                geometry: geom,
                material: mat_idx,
                range: 0..count,
                front: true,
            });
            self.transmissive_range = 1..1;
        }
        true
    }

    #[allow(clippy::too_many_lines)]
    fn collect_inner(
        &mut self,
        scene: &Scene,
        vp: Mat4,
        eye: Vec3,
        projected_geoms: &[bool],
        force_normals: bool,
        compact_mode: Option<CompactMode>,
    ) {
        if self.opaque_dirty {
            self.sort_opaque(scene);
            self.opaque_dirty = false;
        }
        let planes = frustum_planes(vp);
        let active_layer_mask = scene.environment.active_layer_mask;
        let override_mat = scene.environment.override_material;
        let has_inst_states = !scene.instance_states.is_empty();
        if !self.shadow_only && self.transmissive.len() > 1 {
            let distance = |idx: usize| {
                let inst = &scene.instances[idx];
                inst.transform
                    .transform_point3(self.bounds[inst.geometry].center)
                    .distance_squared(eye)
            };
            crate::compact_sort_by(&mut self.transmissive, |a, b| {
                scene
                    .effective_render_order(*a)
                    .cmp(&scene.effective_render_order(*b))
                    .then_with(|| distance(*b).total_cmp(&distance(*a)))
                    .then(a.cmp(b))
            });
        }
        let is_instanced_pool = |idx: usize, geom: usize| -> bool {
            scene
                .geometry_custom_attrs
                .get(geom)
                .is_some_and(|attrs| attrs.iter().any(|a| a.divisor > 0))
                || (scene.materials[scene.instances[idx].material]
                    .raw_shader
                    .is_some()
                    && !scene.instance_state(idx).frustum_culled)
        };
        self.blend_vis.clear();
        if !self.shadow_only && !self.blend.is_empty() {
            for &idx in &self.blend {
                if has_inst_states || active_layer_mask != u32::MAX {
                    let st = scene.instance_state(idx);
                    if !st.visible || (st.layer_mask & active_layer_mask) == 0 {
                        continue;
                    }
                }
                self.blend_vis.push(idx);
            }
            if self.blend_vis.len() > 1 {
                let distance = |idx: usize| {
                    let inst = &scene.instances[idx];
                    inst.transform
                        .transform_point3(self.bounds[inst.geometry].center)
                        .distance_squared(eye)
                };
                crate::compact_sort_by(&mut self.blend_vis, |a, b| {
                    let ia = &scene.instances[*a];
                    let ib = &scene.instances[*b];
                    scene
                        .effective_render_order(*a)
                        .cmp(&scene.effective_render_order(*b))
                        .then_with(|| {
                            let a_inst = is_instanced_pool(*a, ia.geometry);
                            let b_inst = is_instanced_pool(*b, ib.geometry);
                            if a_inst && b_inst {
                                ia.geometry
                                    .cmp(&ib.geometry)
                                    .then_with(|| ia.material.cmp(&ib.material))
                                    .then_with(|| a.cmp(b))
                            } else if a_inst != b_inst {
                                a_inst.cmp(&b_inst)
                            } else {
                                distance(*b).total_cmp(&distance(*a)).then(a.cmp(b))
                            }
                        })
                });
            }
        }
        self.batches.clear();
        #[cfg(feature = "extras")]
        self.mega_draws.clear();
        self.poses.clear();
        #[cfg(feature = "extras")]
        self.unlit_models.clear();
        self.triangles = 0;
        self.has_lit = false;
        self.has_transmissive = false;
        self.transmissive_range = 0..0;
        #[cfg(feature = "extras")]
        if !self.mega_groups.is_empty() {
            for (group_idx, group) in self.mega_groups.iter().enumerate() {
                let in_view = if self.shadow_only {
                    self.shadow_frustums.is_empty()
                        || self
                            .shadow_frustums
                            .iter()
                            .any(|fp| visible_aabb(group.bounds, fp))
                } else {
                    visible_aabb(group.bounds, &planes)
                };
                if !in_view {
                    continue;
                }
                let mat = &scene.materials[group.material];
                self.has_lit |= !mat.unlit;
                self.triangles += group.total_indices / 3;
                self.mega_draws.push(MegaDraw {
                    group: group_idx,
                    material: group.material,
                    front: group.all_front,
                });
            }
        }
        #[cfg(feature = "extras")]
        let (allow_skip, active_compact) = {
            let all_unlit = scene.materials.iter().all(|mat| mat.unlit);
            let allow_skip = !projected_geoms.is_empty() && !force_normals && all_unlit;
            let active_compact = if all_unlit && !force_normals && self.transmissive.is_empty() {
                compact_mode
            } else {
                None
            };
            if active_compact.is_some() && self.unlit_models.capacity() < scene.instances.len() {
                self.unlit_models
                    .reserve(scene.instances.len() - self.unlit_models.capacity());
            }
            (allow_skip, active_compact)
        };
        #[cfg(not(feature = "extras"))]
        let _ = (projected_geoms, compact_mode);
        let mut trans_start = 0usize;
        let mut trans_end = 0usize;
        for phase in 0..3u8 {
            let phase_start = self.batches.len();
            if phase == 1 {
                trans_start = phase_start;
            } else if phase == 2 {
                trans_end = phase_start;
            }
            if self.shadow_only && phase > 0 {
                continue;
            }
            let len = match phase {
                0 => self.opaque.len(),
                1 => self.transmissive.len(),
                _ => self.blend_vis.len(),
            };
            let mut last_skipped = false;
            let mut last_render_order = 0i32;
            for pos in 0..len {
                let idx = match phase {
                    0 => self.opaque[pos],
                    1 => self.transmissive[pos],
                    _ => self.blend_vis[pos],
                };
                let mut frustum_culled = true;
                if has_inst_states || active_layer_mask != u32::MAX || self.shadow_only {
                    let st = scene.instance_state(idx);
                    if !st.visible
                        || (st.layer_mask & active_layer_mask) == 0
                        || (self.shadow_only && !st.cast_shadow)
                    {
                        continue;
                    }
                    frustum_culled = st.frustum_culled;
                }
                let inst = scene.instances[idx];
                let instanced_pool = is_instanced_pool(idx, inst.geometry);
                let in_view = if instanced_pool || !frustum_culled {
                    true
                } else if self.shadow_only {
                    self.shadow_frustums.is_empty()
                        || self
                            .shadow_frustums
                            .iter()
                            .any(|fp| visible(self.bounds[inst.geometry], inst.transform, fp))
                } else {
                    visible(self.bounds[inst.geometry], inst.transform, &planes)
                };
                if !in_view {
                    continue;
                }
                let render_order = scene.effective_render_order(idx);
                let mat_idx = override_mat.unwrap_or(inst.material);
                let mat = &scene.materials[mat_idx];
                let lit = !mat.unlit;
                self.has_lit |= lit;
                #[cfg(feature = "extras")]
                let (skipped, front, base) = if let Some(mode) = active_compact {
                    let front = if mat.double_sided {
                        true
                    } else {
                        let ax = inst.transform.x_axis.truncate();
                        let ay = inst.transform.y_axis.truncate();
                        let az = inst.transform.z_axis.truncate();
                        ax.dot(ay.cross(az)) > 0.
                    };
                    if matches!(mode, CompactMode::Mvp(_)) && !mat.double_sided && !front {
                        // Mirrored single-sided draw needs fragment handedness from world model.
                        self.collect_inner(scene, vp, eye, projected_geoms, force_normals, None);
                        return;
                    }
                    let skip = allow_skip
                        && projected_geoms.get(inst.geometry).copied().unwrap_or(false)
                        && mat.emissive.iter().all(|&val| val == 0.)
                        && if mat.double_sided {
                            !mat.blend && mat.alpha_cutoff == 0.
                        } else {
                            front
                        };
                    let base =
                        u32::try_from(self.unlit_models.len()).expect("validated instance budget");
                    if !skip {
                        let matrix = match mode {
                            CompactMode::World => inst.transform,
                            CompactMode::Mvp(gl_vp) => gl_vp * inst.transform,
                        };
                        self.unlit_models.push(matrix);
                    }
                    (skip, front, base)
                } else {
                    let (pose, front) = if !self.shadow_only && (lit || force_normals) {
                        let (full_pose, is_front) =
                            cached_lit_pose(&mut self.cached_poses, idx, inst.transform);
                        (Some(full_pose), is_front)
                    } else {
                        let front = if mat.double_sided {
                            true
                        } else {
                            let ax = inst.transform.x_axis.truncate();
                            let ay = inst.transform.y_axis.truncate();
                            let az = inst.transform.z_axis.truncate();
                            ax.dot(ay.cross(az)) > 0.
                        };
                        let skip = allow_skip
                            && !mat.has_custom_pipeline_state()
                            && mat.custom_shader.is_none()
                            && mat.raw_shader.is_none()
                            && projected_geoms.get(inst.geometry).copied().unwrap_or(false)
                            && mat.emissive.iter().all(|&val| val == 0.)
                            && if mat.double_sided {
                                !mat.is_blended() && mat.alpha_cutoff == 0.
                            } else {
                                front
                            };
                        (
                            if skip {
                                None
                            } else {
                                Some(Pose::from_unlit(inst.transform))
                            },
                            front,
                        )
                    };
                    let base = u32::try_from(self.poses.len()).expect("validated instance budget");
                    let skip = pose.is_none();
                    if let Some(entry) = pose {
                        self.poses.push(entry);
                    }
                    (skip, front, base)
                };
                #[cfg(not(feature = "extras"))]
                let (skipped, front, base) = {
                    let (pose, front) = if !self.shadow_only && (lit || force_normals) {
                        cached_lit_pose(&mut self.cached_poses, idx, inst.transform)
                    } else {
                        let front = mat.double_sided
                            || inst.transform.x_axis.truncate().dot(
                                inst.transform
                                    .y_axis
                                    .truncate()
                                    .cross(inst.transform.z_axis.truncate()),
                            ) > 0.;
                        (Pose::from_unlit(inst.transform), front)
                    };
                    let base = u32::try_from(self.poses.len()).expect("validated instance budget");
                    self.poses.push(pose);
                    (false, front, base)
                };
                self.triangles += scene.geometries[inst.geometry].indices.len() / 3;
                let allow_batch = (phase == 0 && !mat.is_blended())
                    || (phase == 2
                        && (instanced_pool
                            || mat.effective_blend_mode() == crate::BlendMode::Additive));
                if self.batches.len() > phase_start
                    && let Some(last) = self.batches.last_mut()
                    && last.geometry == inst.geometry
                    && last.material == mat_idx
                    && allow_batch
                    && last_skipped == skipped
                    && last_render_order == render_order
                {
                    last.front &= front;
                    last.range.end += 1;
                } else {
                    self.batches.push(Batch {
                        geometry: inst.geometry,
                        material: mat_idx,
                        range: if skipped { 0..1 } else { base..base + 1 },
                        front,
                    });
                    last_skipped = skipped;
                    last_render_order = render_order;
                }
            }
        }
        self.transmissive_range = trans_start..trans_end;
        self.has_transmissive = trans_end > trans_start;
        self.need_poses = !self.poses.is_empty();
    }
}

#[derive(Clone, Copy)]
enum CompactMode {
    World,
    Mvp(Mat4),
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
const MODE_ZERO_UNIFORM: u8 = 0;
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
const MODE_ZERO_NONUNIFORM: u8 = 1;
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
const MODE_GENERAL: u8 = 2;
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
const EXP_LIMIT_BITS: u32 = 1.0e7_f32.to_bits();
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
const ONE_BITS: u32 = 1.0_f32.to_bits();

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
struct SimdBoundsAcc {
    min_v: v128,
    max_v: v128,
    max_col012: v128,
    max_col3: v128,
    row3_w_diff: v128,
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[inline]
fn simd_step_matrix<const MODE: u8>(
    raw: &[f32; 16],
    half: [v128; 3],
    center: [v128; 3],
    one_w: v128,
    acc: &mut SimdBoundsAcc,
) -> v128 {
    let col_x = f32x4(raw[0], raw[1], raw[2], raw[3]);
    let col_y = f32x4(raw[4], raw[5], raw[6], raw[7]);
    let col_z = f32x4(raw[8], raw[9], raw[10], raw[11]);
    let col_w = f32x4(raw[12], raw[13], raw[14], raw[15]);
    let abs_x = f32x4_abs(col_x);
    let abs_y = f32x4_abs(col_y);
    let abs_z = f32x4_abs(col_z);
    let abs_w = f32x4_abs(col_w);
    acc.max_col012 = u32x4_max(acc.max_col012, u32x4_max(u32x4_max(abs_x, abs_y), abs_z));
    acc.max_col3 = u32x4_max(acc.max_col3, abs_w);
    acc.row3_w_diff = v128_or(acc.row3_w_diff, v128_xor(col_w, one_w));
    let ext = if MODE == MODE_ZERO_UNIFORM {
        f32x4_mul(f32x4_add(f32x4_add(abs_x, abs_y), abs_z), half[0])
    } else {
        f32x4_add(
            f32x4_add(f32x4_mul(abs_x, half[0]), f32x4_mul(abs_y, half[1])),
            f32x4_mul(abs_z, half[2]),
        )
    };
    let pos = if MODE == MODE_GENERAL {
        f32x4_add(
            f32x4_add(f32x4_mul(col_x, center[0]), f32x4_mul(col_y, center[1])),
            f32x4_add(f32x4_mul(col_z, center[2]), col_w),
        )
    } else {
        col_w
    };
    acc.min_v = f32x4_pmin(acc.min_v, f32x4_sub(pos, ext));
    acc.max_v = f32x4_pmax(acc.max_v, f32x4_add(pos, ext));
    // cross(col_y, col_z) in (z, x, y) lane order: col_y * col_z.yzx - col_y.yzx * col_z.
    let rot_y = u32x4_shuffle::<1, 2, 0, 3>(col_y, col_y);
    let rot_z = u32x4_shuffle::<1, 2, 0, 3>(col_z, col_z);
    let cross_zxy = f32x4_sub(f32x4_mul(col_y, rot_z), f32x4_mul(rot_y, col_z));
    let rot_x = u32x4_shuffle::<2, 0, 1, 3>(col_x, col_x);
    f32x4_mul(rot_x, cross_zxy)
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[inline]
fn simd_det4_from_prods(p0: v128, p1: v128, p2: v128, p3: v128) -> v128 {
    let t0 = u32x4_shuffle::<0, 4, 1, 5>(p0, p1);
    let t1 = u32x4_shuffle::<0, 4, 1, 5>(p2, p3);
    let px = u32x4_shuffle::<0, 1, 4, 5>(t0, t1);
    let py = u32x4_shuffle::<2, 3, 6, 7>(t0, t1);
    let z0 = u32x4_shuffle::<2, 6, 2, 6>(p0, p1);
    let z1 = u32x4_shuffle::<2, 6, 2, 6>(p2, p3);
    let pz = u32x4_shuffle::<0, 1, 4, 5>(z0, z1);
    f32x4_add(f32x4_add(px, py), pz)
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
fn validate_and_bounds_simd_mode<const MODE: u8>(
    raw_mats: &[[f32; 16]],
    geom_bounds: Bounds,
) -> Option<(Bounds, bool)> {
    let half = [
        f32x4_splat(geom_bounds.half.x),
        f32x4_splat(geom_bounds.half.y),
        f32x4_splat(geom_bounds.half.z),
    ];
    let center = [
        f32x4_splat(geom_bounds.center.x),
        f32x4_splat(geom_bounds.center.y),
        f32x4_splat(geom_bounds.center.z),
    ];
    let one_w = u32x4_splat(ONE_BITS);
    let mut acc = SimdBoundsAcc {
        min_v: f32x4_splat(f32::INFINITY),
        max_v: f32x4_splat(f32::NEG_INFINITY),
        max_col012: u32x4_splat(0),
        max_col3: u32x4_splat(0),
        row3_w_diff: u32x4_splat(0),
    };
    let mut det_min = f32x4_splat(f32::INFINITY);
    let mut det_abs_min = f32x4_splat(f32::INFINITY);
    let mut det_abs_max = f32x4_splat(0.0);
    let chunks = raw_mats.chunks_exact(4);
    let rem = chunks.remainder();
    for group in chunks {
        let p0 = simd_step_matrix::<MODE>(&group[0], half, center, one_w, &mut acc);
        let p1 = simd_step_matrix::<MODE>(&group[1], half, center, one_w, &mut acc);
        let p2 = simd_step_matrix::<MODE>(&group[2], half, center, one_w, &mut acc);
        let p3 = simd_step_matrix::<MODE>(&group[3], half, center, one_w, &mut acc);
        let det4 = simd_det4_from_prods(p0, p1, p2, p3);
        det_min = f32x4_pmin(det_min, det4);
        let det4_abs = f32x4_abs(det4);
        det_abs_min = f32x4_pmin(det_abs_min, det4_abs);
        det_abs_max = f32x4_pmax(det_abs_max, det4_abs);
    }
    for raw in rem {
        let prod = simd_step_matrix::<MODE>(raw, half, center, one_w, &mut acc);
        let det = f32x4_extract_lane::<0>(prod)
            + f32x4_extract_lane::<1>(prod)
            + f32x4_extract_lane::<2>(prod);
        let det_v = f32x4_splat(det);
        det_min = f32x4_pmin(det_min, det_v);
        let det_abs = f32x4_abs(det_v);
        det_abs_min = f32x4_pmin(det_abs_min, det_abs);
        det_abs_max = f32x4_pmax(det_abs_max, det_abs);
    }
    let w3_ok = u32x4_extract_lane::<3>(acc.row3_w_diff) == 0;
    let row3_zero_ok = u32x4_extract_lane::<3>(acc.max_col012) == 0;
    let max_xyz = u32x4_max(acc.max_col012, acc.max_col3);
    let max_entry_bits = u32x4_extract_lane::<0>(max_xyz)
        .max(u32x4_extract_lane::<1>(max_xyz))
        .max(u32x4_extract_lane::<2>(max_xyz));
    let min_abs = f32x4_extract_lane::<0>(det_abs_min)
        .min(f32x4_extract_lane::<1>(det_abs_min))
        .min(f32x4_extract_lane::<2>(det_abs_min))
        .min(f32x4_extract_lane::<3>(det_abs_min));
    let max_abs = f32x4_extract_lane::<0>(det_abs_max)
        .max(f32x4_extract_lane::<1>(det_abs_max))
        .max(f32x4_extract_lane::<2>(det_abs_max))
        .max(f32x4_extract_lane::<3>(det_abs_max));
    if !w3_ok
        || !row3_zero_ok
        || max_entry_bits >= EXP_LIMIT_BITS
        || min_abs <= 1.0e-12
        || max_abs >= 1.0e12
    {
        return None;
    }
    let min_signed = f32x4_extract_lane::<0>(det_min)
        .min(f32x4_extract_lane::<1>(det_min))
        .min(f32x4_extract_lane::<2>(det_min))
        .min(f32x4_extract_lane::<3>(det_min));
    let world_min = Vec3::new(
        f32x4_extract_lane::<0>(acc.min_v),
        f32x4_extract_lane::<1>(acc.min_v),
        f32x4_extract_lane::<2>(acc.min_v),
    );
    let world_max = Vec3::new(
        f32x4_extract_lane::<0>(acc.max_v),
        f32x4_extract_lane::<1>(acc.max_v),
        f32x4_extract_lane::<2>(acc.max_v),
    );
    if !world_min.is_finite() || !world_max.is_finite() {
        return None;
    }
    Some((
        Bounds {
            center: (world_min + world_max) * 0.5,
            half: (world_max - world_min) * 0.5,
        },
        min_signed > 0.0,
    ))
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
fn validate_and_bounds_simd_fast(
    raw_mats: &[[f32; 16]],
    geom_bounds: Bounds,
) -> Option<(Bounds, bool)> {
    let zero_center = geom_bounds.center.to_array().iter().all(|&val| val == 0.);
    let uniform_half = geom_bounds.half.x.to_bits() == geom_bounds.half.y.to_bits()
        && geom_bounds.half.y.to_bits() == geom_bounds.half.z.to_bits();
    if zero_center && uniform_half {
        validate_and_bounds_simd_mode::<MODE_ZERO_UNIFORM>(raw_mats, geom_bounds)
    } else if zero_center {
        validate_and_bounds_simd_mode::<MODE_ZERO_NONUNIFORM>(raw_mats, geom_bounds)
    } else {
        validate_and_bounds_simd_mode::<MODE_GENERAL>(raw_mats, geom_bounds)
    }
}

fn validate_and_bounds_scalar(
    raw_mats: &[[f32; 16]],
    geom_bounds: Bounds,
) -> anyhow::Result<(Bounds, bool)> {
    let zero_center = geom_bounds.center.to_array().iter().all(|&val| val == 0.);
    let uniform_half = geom_bounds.half.x.to_bits() == geom_bounds.half.y.to_bits()
        && geom_bounds.half.y.to_bits() == geom_bounds.half.z.to_bits();
    let hx = Vec4::splat(geom_bounds.half.x);
    let hy = Vec4::splat(geom_bounds.half.y);
    let hz = Vec4::splat(geom_bounds.half.z);
    let mut min_v = Vec4::splat(f32::INFINITY);
    let mut max_v = Vec4::splat(f32::NEG_INFINITY);
    let mut all_front = true;
    if zero_center && uniform_half {
        for raw in raw_mats {
            let (valid, front) = fast_affine_raw(raw);
            ensure!(valid, "invalid matrix stream");
            all_front &= front;
            let model = Mat4::from_cols_array(raw);
            let ext = (model.x_axis.abs() + model.y_axis.abs() + model.z_axis.abs()) * hx;
            min_v = min_v.min(model.w_axis - ext);
            max_v = max_v.max(model.w_axis + ext);
        }
    } else if zero_center {
        for raw in raw_mats {
            let (valid, front) = fast_affine_raw(raw);
            ensure!(valid, "invalid matrix stream");
            all_front &= front;
            let model = Mat4::from_cols_array(raw);
            let ext = model.x_axis.abs() * hx + model.y_axis.abs() * hy + model.z_axis.abs() * hz;
            min_v = min_v.min(model.w_axis - ext);
            max_v = max_v.max(model.w_axis + ext);
        }
    } else {
        let local_center = geom_bounds.center;
        for raw in raw_mats {
            let (valid, front) = fast_affine_raw(raw);
            ensure!(valid, "invalid matrix stream");
            all_front &= front;
            let model = Mat4::from_cols_array(raw);
            let center = model.transform_point3(local_center).extend(1.);
            let ext = model.x_axis.abs() * hx + model.y_axis.abs() * hy + model.z_axis.abs() * hz;
            min_v = min_v.min(center - ext);
            max_v = max_v.max(center + ext);
        }
    }
    let world_min = min_v.truncate();
    let world_max = max_v.truncate();
    Ok((
        Bounds {
            center: (world_min + world_max) * 0.5,
            half: (world_max - world_min) * 0.5,
        },
        all_front,
    ))
}

fn validate_and_bounds_raw(
    raw_mats: &[[f32; 16]],
    geom_bounds: Bounds,
) -> anyhow::Result<(Bounds, bool)> {
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128", feature = "full"))]
    if let Some(result) = validate_and_bounds_simd_fast(raw_mats, geom_bounds) {
        return Ok(result);
    }
    validate_and_bounds_scalar(raw_mats, geom_bounds)
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[inline]
#[allow(clippy::many_single_char_names)]
fn sin_cos_f32x4(x: v128) -> (v128, v128) {
    // 3-part Cody-Waite split of PI/2 exact to f64 precision.
    const FRAC_2_PI: f32 = std::f32::consts::FRAC_2_PI;
    const PIO2_HI: f32 = 1.570_312_5;
    const PIO2_MID: f32 = 4.837_513e-4;
    const PIO2_LO: f32 = 7.549_79e-8;
    let k = f32x4_nearest(f32x4_mul(x, f32x4_splat(FRAC_2_PI)));
    let r = f32x4_sub(
        f32x4_sub(
            f32x4_sub(x, f32x4_mul(k, f32x4_splat(PIO2_HI))),
            f32x4_mul(k, f32x4_splat(PIO2_MID)),
        ),
        f32x4_mul(k, f32x4_splat(PIO2_LO)),
    );
    let r2 = f32x4_mul(r, r);
    // Degree-9 sin(r) and degree-8 cos(r) accurate to < 1e-6 on [-PI/4, PI/4].
    let s_poly = f32x4_add(
        f32x4_splat(-1.0 / 6.0),
        f32x4_mul(
            r2,
            f32x4_add(
                f32x4_splat(1.0 / 120.0),
                f32x4_mul(
                    r2,
                    f32x4_add(
                        f32x4_splat(-1.0 / 5040.0),
                        f32x4_mul(r2, f32x4_splat(1.0 / 362_880.0)),
                    ),
                ),
            ),
        ),
    );
    let s = f32x4_add(r, f32x4_mul(f32x4_mul(r, r2), s_poly));
    let c_poly = f32x4_add(
        f32x4_splat(-0.5),
        f32x4_mul(
            r2,
            f32x4_add(
                f32x4_splat(1.0 / 24.0),
                f32x4_mul(
                    r2,
                    f32x4_add(
                        f32x4_splat(-1.0 / 720.0),
                        f32x4_mul(r2, f32x4_splat(1.0 / 40_320.0)),
                    ),
                ),
            ),
        ),
    );
    let c = f32x4_add(f32x4_splat(1.0), f32x4_mul(r2, c_poly));

    let q = i32x4_trunc_sat_f32x4(k);
    let swap_mask = i32x4_eq(v128_and(q, i32x4_splat(1)), i32x4_splat(1));
    let sin_base = v128_bitselect(c, s, swap_mask);
    let cos_base = v128_bitselect(s, c, swap_mask);
    let sin_sign = i32x4_shl(v128_and(q, i32x4_splat(2)), 30);
    let cos_sign = i32x4_shl(v128_and(i32x4_add(q, i32x4_splat(1)), i32x4_splat(2)), 30);
    (v128_xor(sin_base, sin_sign), v128_xor(cos_base, cos_sign))
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[allow(clippy::too_many_lines)]
fn compose_trs_simd(
    trs: &[[f32; 9]],
    out: &mut [Mat4],
    geom_bounds: Bounds,
) -> Option<(Bounds, bool)> {
    const TRS_LIMIT_BITS: u32 = 1.0e6_f32.to_bits();
    let zero_center = geom_bounds.center.to_array().iter().all(|&v| v == 0.0);
    if !zero_center {
        return None;
    }
    let hx = f32x4_splat(geom_bounds.half.x);
    let hy = f32x4_splat(geom_bounds.half.y);
    let hz = f32x4_splat(geom_bounds.half.z);
    let mut min_x = f32x4_splat(f32::INFINITY);
    let mut min_y = f32x4_splat(f32::INFINITY);
    let mut min_z = f32x4_splat(f32::INFINITY);
    let mut max_x = f32x4_splat(f32::NEG_INFINITY);
    let mut max_y = f32x4_splat(f32::NEG_INFINITY);
    let mut max_z = f32x4_splat(f32::NEG_INFINITY);
    let mut max_abs_bits = u32x4_splat(0);
    let mut det_min = f32x4_splat(f32::INFINITY);
    let mut det_abs_min = f32x4_splat(f32::INFINITY);
    let mut det_abs_max = f32x4_splat(0.0);
    let out_raw: &mut [[f32; 16]] = bytemuck::cast_slice_mut(out);

    let chunks = trs.chunks_exact(4);
    let rem_start = trs.len() - chunks.remainder().len();
    for (ci, g) in chunks.enumerate() {
        let tx = f32x4(g[0][0], g[1][0], g[2][0], g[3][0]);
        let ty = f32x4(g[0][1], g[1][1], g[2][1], g[3][1]);
        let tz = f32x4(g[0][2], g[1][2], g[2][2], g[3][2]);
        let rx = f32x4(g[0][3], g[1][3], g[2][3], g[3][3]);
        let ry = f32x4(g[0][4], g[1][4], g[2][4], g[3][4]);
        let rz = f32x4(g[0][5], g[1][5], g[2][5], g[3][5]);
        let sx = f32x4(g[0][6], g[1][6], g[2][6], g[3][6]);
        let sy = f32x4(g[0][7], g[1][7], g[2][7], g[3][7]);
        let sz = f32x4(g[0][8], g[1][8], g[2][8], g[3][8]);

        let m0 = u32x4_max(f32x4_abs(tx), f32x4_abs(ty));
        let m1 = u32x4_max(f32x4_abs(tz), f32x4_abs(rx));
        let m2 = u32x4_max(f32x4_abs(ry), f32x4_abs(rz));
        let m3 = u32x4_max(f32x4_abs(sx), u32x4_max(f32x4_abs(sy), f32x4_abs(sz)));
        max_abs_bits = u32x4_max(
            max_abs_bits,
            u32x4_max(u32x4_max(m0, m1), u32x4_max(m2, m3)),
        );

        let det = f32x4_mul(f32x4_mul(sx, sy), sz);
        det_min = f32x4_pmin(det_min, det);
        let det_abs = f32x4_abs(det);
        det_abs_min = f32x4_pmin(det_abs_min, det_abs);
        det_abs_max = f32x4_pmax(det_abs_max, det_abs);

        let (sin_x, cos_x) = sin_cos_f32x4(rx);
        let (sin_y, cos_y) = sin_cos_f32x4(ry);
        let (sin_z, cos_z) = sin_cos_f32x4(rz);

        let sx_sy = f32x4_mul(sin_x, sin_y);
        let cx_sy = f32x4_mul(cos_x, sin_y);
        // R = Rx * Ry * Rz, scaled by diag(sx, sy, sz) per column.
        let c0x = f32x4_mul(f32x4_mul(cos_y, cos_z), sx);
        let c0y = f32x4_mul(
            f32x4_add(f32x4_mul(sx_sy, cos_z), f32x4_mul(cos_x, sin_z)),
            sx,
        );
        let c0z = f32x4_mul(
            f32x4_sub(f32x4_mul(sin_x, sin_z), f32x4_mul(cx_sy, cos_z)),
            sx,
        );

        let c1x = f32x4_mul(f32x4_neg(f32x4_mul(cos_y, sin_z)), sy);
        let c1y = f32x4_mul(
            f32x4_sub(f32x4_mul(cos_x, cos_z), f32x4_mul(sx_sy, sin_z)),
            sy,
        );
        let c1z = f32x4_mul(
            f32x4_add(f32x4_mul(cx_sy, sin_z), f32x4_mul(sin_x, cos_z)),
            sy,
        );

        let c2x = f32x4_mul(sin_y, sz);
        let c2y = f32x4_mul(f32x4_neg(f32x4_mul(sin_x, cos_y)), sz);
        let c2z = f32x4_mul(f32x4_mul(cos_x, cos_y), sz);

        let ex = f32x4_add(
            f32x4_add(f32x4_mul(f32x4_abs(c0x), hx), f32x4_mul(f32x4_abs(c1x), hy)),
            f32x4_mul(f32x4_abs(c2x), hz),
        );
        let ey = f32x4_add(
            f32x4_add(f32x4_mul(f32x4_abs(c0y), hx), f32x4_mul(f32x4_abs(c1y), hy)),
            f32x4_mul(f32x4_abs(c2y), hz),
        );
        let ez = f32x4_add(
            f32x4_add(f32x4_mul(f32x4_abs(c0z), hx), f32x4_mul(f32x4_abs(c1z), hy)),
            f32x4_mul(f32x4_abs(c2z), hz),
        );
        min_x = f32x4_pmin(min_x, f32x4_sub(tx, ex));
        max_x = f32x4_pmax(max_x, f32x4_add(tx, ex));
        min_y = f32x4_pmin(min_y, f32x4_sub(ty, ey));
        max_y = f32x4_pmax(max_y, f32x4_add(ty, ey));
        min_z = f32x4_pmin(min_z, f32x4_sub(tz, ez));
        max_z = f32x4_pmax(max_z, f32x4_add(tz, ez));

        let base = ci * 4;
        macro_rules! write_lane {
            ($lane:literal, $idx:expr) => {
                out_raw[$idx] = [
                    f32x4_extract_lane::<$lane>(c0x),
                    f32x4_extract_lane::<$lane>(c0y),
                    f32x4_extract_lane::<$lane>(c0z),
                    0.0,
                    f32x4_extract_lane::<$lane>(c1x),
                    f32x4_extract_lane::<$lane>(c1y),
                    f32x4_extract_lane::<$lane>(c1z),
                    0.0,
                    f32x4_extract_lane::<$lane>(c2x),
                    f32x4_extract_lane::<$lane>(c2y),
                    f32x4_extract_lane::<$lane>(c2z),
                    0.0,
                    f32x4_extract_lane::<$lane>(tx),
                    f32x4_extract_lane::<$lane>(ty),
                    f32x4_extract_lane::<$lane>(tz),
                    1.0,
                ];
            };
        }
        write_lane!(0, base);
        write_lane!(1, base + 1);
        write_lane!(2, base + 2);
        write_lane!(3, base + 3);
    }

    let max_entry = u32x4_extract_lane::<0>(max_abs_bits)
        .max(u32x4_extract_lane::<1>(max_abs_bits))
        .max(u32x4_extract_lane::<2>(max_abs_bits))
        .max(u32x4_extract_lane::<3>(max_abs_bits));
    let min_abs = f32x4_extract_lane::<0>(det_abs_min)
        .min(f32x4_extract_lane::<1>(det_abs_min))
        .min(f32x4_extract_lane::<2>(det_abs_min))
        .min(f32x4_extract_lane::<3>(det_abs_min));
    let max_abs = f32x4_extract_lane::<0>(det_abs_max)
        .max(f32x4_extract_lane::<1>(det_abs_max))
        .max(f32x4_extract_lane::<2>(det_abs_max))
        .max(f32x4_extract_lane::<3>(det_abs_max));
    if max_entry >= TRS_LIMIT_BITS || min_abs <= 1.0e-12 || max_abs >= 1.0e12 {
        return None;
    }

    let mut wmin = Vec3::new(
        f32x4_extract_lane::<0>(min_x)
            .min(f32x4_extract_lane::<1>(min_x))
            .min(f32x4_extract_lane::<2>(min_x))
            .min(f32x4_extract_lane::<3>(min_x)),
        f32x4_extract_lane::<0>(min_y)
            .min(f32x4_extract_lane::<1>(min_y))
            .min(f32x4_extract_lane::<2>(min_y))
            .min(f32x4_extract_lane::<3>(min_y)),
        f32x4_extract_lane::<0>(min_z)
            .min(f32x4_extract_lane::<1>(min_z))
            .min(f32x4_extract_lane::<2>(min_z))
            .min(f32x4_extract_lane::<3>(min_z)),
    );
    let mut wmax = Vec3::new(
        f32x4_extract_lane::<0>(max_x)
            .max(f32x4_extract_lane::<1>(max_x))
            .max(f32x4_extract_lane::<2>(max_x))
            .max(f32x4_extract_lane::<3>(max_x)),
        f32x4_extract_lane::<0>(max_y)
            .max(f32x4_extract_lane::<1>(max_y))
            .max(f32x4_extract_lane::<2>(max_y))
            .max(f32x4_extract_lane::<3>(max_y)),
        f32x4_extract_lane::<0>(max_z)
            .max(f32x4_extract_lane::<1>(max_z))
            .max(f32x4_extract_lane::<2>(max_z))
            .max(f32x4_extract_lane::<3>(max_z)),
    );
    let mut all_front = f32x4_extract_lane::<0>(det_min)
        .min(f32x4_extract_lane::<1>(det_min))
        .min(f32x4_extract_lane::<2>(det_min))
        .min(f32x4_extract_lane::<3>(det_min))
        > 0.0;

    if rem_start < trs.len() {
        let (rem_bounds, rem_front) =
            compose_trs_scalar(&trs[rem_start..], &mut out[rem_start..], geom_bounds).ok()?;
        wmin = wmin.min(rem_bounds.center - rem_bounds.half);
        wmax = wmax.max(rem_bounds.center + rem_bounds.half);
        all_front &= rem_front;
    }
    if !wmin.is_finite() || !wmax.is_finite() {
        return None;
    }
    Some((
        Bounds {
            center: (wmin + wmax) * 0.5,
            half: (wmax - wmin) * 0.5,
        },
        all_front,
    ))
}

fn compose_trs_scalar(
    trs: &[[f32; 9]],
    out: &mut [Mat4],
    geom_bounds: Bounds,
) -> anyhow::Result<(Bounds, bool)> {
    let mut min_v = Vec3::splat(f32::INFINITY);
    let mut max_v = Vec3::splat(f32::NEG_INFINITY);
    let mut all_front = true;
    let half = geom_bounds.half;
    let center = geom_bounds.center;
    let zero_center = center.to_array().iter().all(|&v| v == 0.0);

    for (entry, dst) in trs.iter().zip(out.iter_mut()) {
        ensure!(
            entry.iter().all(|v| v.is_finite()),
            "non-finite TRS transform value"
        );
        let [tx, ty, tz, rx, ry, rz, sx, sy, sz] = *entry;
        let det = sx * sy * sz;
        ensure!(
            det.is_finite() && det.abs() > 1.0e-12 && det.abs() < 1.0e12,
            "singular or extreme TRS scale"
        );
        all_front &= det > 0.0;
        let (sin_x, cos_x) = rx.sin_cos();
        let (sin_y, cos_y) = ry.sin_cos();
        let (sin_z, cos_z) = rz.sin_cos();
        let sx_sy = sin_x * sin_y;
        let cx_sy = cos_x * sin_y;
        let c0 = Vec3::new(
            cos_y * cos_z * sx,
            (sx_sy * cos_z + cos_x * sin_z) * sx,
            (sin_x * sin_z - cx_sy * cos_z) * sx,
        );
        let c1 = Vec3::new(
            -cos_y * sin_z * sy,
            (cos_x * cos_z - sx_sy * sin_z) * sy,
            (cx_sy * sin_z + sin_x * cos_z) * sy,
        );
        let c2 = Vec3::new(sin_y * sz, -sin_x * cos_y * sz, cos_x * cos_y * sz);
        let t = Vec3::new(tx, ty, tz);
        let mat = Mat4::from_cols(
            c0.extend(0.0),
            c1.extend(0.0),
            c2.extend(0.0),
            t.extend(1.0),
        );
        ensure!(crate::affine(mat), "invalid TRS transform");
        *dst = mat;
        let pos = if zero_center {
            t
        } else {
            mat.transform_point3(center)
        };
        let ext = c0.abs() * half.x + c1.abs() * half.y + c2.abs() * half.z;
        min_v = min_v.min(pos - ext);
        max_v = max_v.max(pos + ext);
    }
    ensure!(min_v.is_finite() && max_v.is_finite(), "invalid TRS bounds");
    Ok((
        Bounds {
            center: (min_v + max_v) * 0.5,
            half: (max_v - min_v) * 0.5,
        },
        all_front,
    ))
}

fn compose_trs_to_models(
    trs: &[[f32; 9]],
    out: &mut [Mat4],
    geom_bounds: Bounds,
) -> anyhow::Result<(Bounds, bool)> {
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128", feature = "full"))]
    if let Some(res) = compose_trs_simd(trs, out, geom_bounds) {
        return Ok(res);
    }
    compose_trs_scalar(trs, out, geom_bounds)
}

fn accumulate_models_from_raw(
    raw_mats: &[[f32; 16]],
    out: &mut Vec<Mat4>,
    local_center: Vec3,
    single_half: Vec3,
    origin_centered: bool,
) -> Bounds {
    out.resize(raw_mats.len(), Mat4::IDENTITY);
    bytemuck::cast_slice_mut::<Mat4, [f32; 16]>(out).copy_from_slice(raw_mats);
    let geom_bounds = Bounds {
        center: if origin_centered {
            Vec3::ZERO
        } else {
            local_center
        },
        half: single_half,
    };
    compute_models_bounds(out, geom_bounds, false).0
}

fn compute_models_bounds(models: &[Mat4], geom_bounds: Bounds, check_front: bool) -> (Bounds, f32) {
    let zero_center = geom_bounds.center.to_array().iter().all(|&val| val == 0.);
    let uniform_half = geom_bounds.half.x.to_bits() == geom_bounds.half.y.to_bits()
        && geom_bounds.half.y.to_bits() == geom_bounds.half.z.to_bits();
    let hx = Vec4::splat(geom_bounds.half.x);
    let hy = Vec4::splat(geom_bounds.half.y);
    let hz = Vec4::splat(geom_bounds.half.z);
    let mut min_v = Vec4::splat(f32::INFINITY);
    let mut max_v = Vec4::splat(f32::NEG_INFINITY);
    let mut min_det = f32::INFINITY;
    if zero_center && uniform_half && !check_front {
        for &model in models {
            let ext = (model.x_axis.abs() + model.y_axis.abs() + model.z_axis.abs()) * hx;
            min_v = min_v.min(model.w_axis - ext);
            max_v = max_v.max(model.w_axis + ext);
        }
    } else if zero_center {
        for &model in models {
            let ext = model.x_axis.abs() * hx + model.y_axis.abs() * hy + model.z_axis.abs() * hz;
            min_v = min_v.min(model.w_axis - ext);
            max_v = max_v.max(model.w_axis + ext);
            if check_front {
                let ax = model.x_axis.truncate();
                let ay = model.y_axis.truncate();
                let az = model.z_axis.truncate();
                min_det = min_det.min(ax.dot(ay.cross(az)));
            }
        }
    } else {
        let local_center = geom_bounds.center;
        for &model in models {
            let center = model.transform_point3(local_center).extend(1.);
            let ext = model.x_axis.abs() * hx + model.y_axis.abs() * hy + model.z_axis.abs() * hz;
            min_v = min_v.min(center - ext);
            max_v = max_v.max(center + ext);
            if check_front {
                let ax = model.x_axis.truncate();
                let ay = model.y_axis.truncate();
                let az = model.z_axis.truncate();
                min_det = min_det.min(ax.dot(ay.cross(az)));
            }
        }
    }
    let world_min = min_v.truncate();
    let world_max = max_v.truncate();
    (
        Bounds {
            center: (world_min + world_max) * 0.5,
            half: (world_max - world_min) * 0.5,
        },
        min_det,
    )
}

#[inline]
fn frustum_planes(vp: Mat4) -> [FrustumPlane; 6] {
    let row3 = vp.row(3);
    [
        FrustumPlane::new(row3 + vp.row(0)),
        FrustumPlane::new(row3 - vp.row(0)),
        FrustumPlane::new(row3 + vp.row(1)),
        FrustumPlane::new(row3 - vp.row(1)),
        FrustumPlane::new(vp.row(2)),
        FrustumPlane::new(row3 - vp.row(2)),
    ]
}

struct FrustumPlane {
    normal: Vec3,
    d: f32,
    abs_normal: Vec3,
}
impl FrustumPlane {
    #[inline]
    fn new(plane: Vec4) -> Self {
        let normal = plane.truncate();
        Self {
            normal,
            d: plane.w,
            abs_normal: normal.abs(),
        }
    }
}

#[inline]
fn visible_aabb(b: Bounds, planes: &[FrustumPlane; 6]) -> bool {
    planes
        .iter()
        .all(|p| p.normal.dot(b.center) + p.d + p.abs_normal.dot(b.half) >= 0.)
}

#[inline]
fn completely_inside(b: Bounds, planes: &[FrustumPlane; 6]) -> bool {
    planes
        .iter()
        .all(|p| p.normal.dot(b.center) + p.d - p.abs_normal.dot(b.half) >= 0.)
}

#[inline]
fn visible(b: Bounds, m: Mat4, planes: &[FrustumPlane; 6]) -> bool {
    let center = m.transform_point3(b.center);
    let half = m.x_axis.truncate().abs() * b.half.x
        + m.y_axis.truncate().abs() * b.half.y
        + m.z_axis.truncate().abs() * b.half.z;
    planes
        .iter()
        .all(|p| p.normal.dot(center) + p.d + p.abs_normal.dot(half) >= 0.)
}

#[inline]
fn visible_origin_bounds(half_extent: Vec3, m: Mat4, planes: &[FrustumPlane; 6]) -> bool {
    let center = m.w_axis.truncate();
    let half = m.x_axis.truncate().abs() * half_extent.x
        + m.y_axis.truncate().abs() * half_extent.y
        + m.z_axis.truncate().abs() * half_extent.z;
    planes
        .iter()
        .all(|p| p.normal.dot(center) + p.d + p.abs_normal.dot(half) >= 0.)
}

#[allow(dead_code)]
fn compute_instance_group_bounds(
    scene: &Scene,
    geom_bounds: &[Bounds],
    instances: &[usize],
) -> (Bounds, bool) {
    let mut min_v = Vec3::splat(f32::INFINITY);
    let mut max_v = Vec3::splat(f32::NEG_INFINITY);
    let mut all_front = true;
    for &idx in instances {
        let inst = scene.instances[idx];
        let b = geom_bounds[inst.geometry];
        let m = inst.transform;
        let center = m.transform_point3(b.center);
        let ext = m.x_axis.truncate().abs() * b.half.x
            + m.y_axis.truncate().abs() * b.half.y
            + m.z_axis.truncate().abs() * b.half.z;
        min_v = min_v.min(center - ext);
        max_v = max_v.max(center + ext);
        let ax = m.x_axis.truncate();
        let ay = m.y_axis.truncate();
        let az = m.z_axis.truncate();
        all_front &= ax.dot(ay.cross(az)) > 0.0;
    }
    if !min_v.is_finite() || !max_v.is_finite() {
        return (
            Bounds {
                center: Vec3::ZERO,
                half: Vec3::ZERO,
            },
            all_front,
        );
    }
    (
        Bounds {
            center: (min_v + max_v) * 0.5,
            half: (max_v - min_v) * 0.5,
        },
        all_front,
    )
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[inline]
fn visible_4_aabb_simd(
    cx: v128,
    cy: v128,
    cz: v128,
    hx: v128,
    hy: v128,
    hz: v128,
    planes: &[FrustumPlane; 6],
) -> u8 {
    let zero = f32x4_splat(0.0);
    let mut mask = i32x4_splat(-1);
    for p in planes {
        let dot_c = f32x4_add(
            f32x4_add(
                f32x4_mul(cx, f32x4_splat(p.normal.x)),
                f32x4_mul(cy, f32x4_splat(p.normal.y)),
            ),
            f32x4_add(f32x4_mul(cz, f32x4_splat(p.normal.z)), f32x4_splat(p.d)),
        );
        let rad = f32x4_add(
            f32x4_add(
                f32x4_mul(hx, f32x4_splat(p.abs_normal.x)),
                f32x4_mul(hy, f32x4_splat(p.abs_normal.y)),
            ),
            f32x4_mul(hz, f32x4_splat(p.abs_normal.z)),
        );
        mask = v128_and(mask, f32x4_ge(f32x4_add(dot_c, rad), zero));
    }
    i32x4_bitmask(mask)
}

/// Safe 4-wide `wasm32::simd128` (with scalar fallback) AABB frustum culling helper.
/// Appends indices of all world-space AABBs intersecting `vp`'s frustum into `out_visible`.
#[allow(dead_code)]
pub(crate) fn frustum_cull_aabbs(
    centers: &[[f32; 3]],
    halves: &[[f32; 3]],
    vp: Mat4,
    out_visible: &mut Vec<u32>,
) {
    out_visible.clear();
    let len = centers.len().min(halves.len());
    if len == 0 {
        return;
    }
    let planes = frustum_planes(vp);
    let mut i = 0usize;

    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        let simd_end = len & !3;
        while i < simd_end {
            let cx = f32x4(
                centers[i][0],
                centers[i + 1][0],
                centers[i + 2][0],
                centers[i + 3][0],
            );
            let cy = f32x4(
                centers[i][1],
                centers[i + 1][1],
                centers[i + 2][1],
                centers[i + 3][1],
            );
            let cz = f32x4(
                centers[i][2],
                centers[i + 1][2],
                centers[i + 2][2],
                centers[i + 3][2],
            );
            let hx = f32x4(
                halves[i][0],
                halves[i + 1][0],
                halves[i + 2][0],
                halves[i + 3][0],
            );
            let hy = f32x4(
                halves[i][1],
                halves[i + 1][1],
                halves[i + 2][1],
                halves[i + 3][1],
            );
            let hz = f32x4(
                halves[i][2],
                halves[i + 1][2],
                halves[i + 2][2],
                halves[i + 3][2],
            );
            let bits = visible_4_aabb_simd(cx, cy, cz, hx, hy, hz, &planes);
            for lane in 0..4usize {
                if (bits & (1u8 << lane)) != 0 {
                    out_visible
                        .push(u32::try_from(i + lane).expect("frustum cull index fits in u32"));
                }
            }
            i += 4;
        }
    }

    while i < len {
        let b = Bounds {
            center: Vec3::from_array(centers[i]),
            half: Vec3::from_array(halves[i]),
        };
        if visible_aabb(b, &planes) {
            out_visible.push(u32::try_from(i).expect("frustum cull index fits in u32"));
        }
        i += 1;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Geometry, Instance, Material};
    #[test]
    fn batches_preserve_order_and_cull_mirrors() {
        let mut scene = Scene {
            materials: vec![
                Material::default(),
                Material {
                    blend: true,
                    ..Default::default()
                },
            ],
            geometries: vec![Geometry::default()],
            ..Default::default()
        };
        for (x, z, material) in [
            (0., 0.4, 0),
            (0., 0.3, 1),
            (3., 0.4, 0),
            (-0.2, 0.2, 0),
            (0., 0.9, 1),
        ] {
            scene.instances.push(Instance {
                geometry: 0,
                material,
                transform: Mat4::from_translation(Vec3::new(x, 0., z))
                    * Mat4::from_scale(Vec3::new(-1., 1., 1.)),
            });
        }
        let mut p = Plan::new(
            &scene,
            vec![Bounds {
                center: Vec3::ZERO,
                half: Vec3::splat(0.1),
            }],
        );
        p.collect(&scene, Mat4::IDENTITY, Vec3::ZERO);
        assert_eq!(p.poses.len(), 4);
        assert_eq!(p.batches.len(), 3);
        assert_eq!(p.batches[0].range, 0..2);
        assert!((p.poses[2].model[3][2] - 0.9).abs() < f32::EPSILON);
        assert!(p.has_lit);
        assert!(p.need_poses);
    }

    #[test]
    fn unlit_and_projected_skip_normal_and_pose_work() {
        let m = Mat4::from_scale_rotation_translation(
            Vec3::new(2., -3., 0.5),
            glam::Quat::from_rotation_y(0.7),
            Vec3::new(1., 2., 3.),
        );
        let (pose, front) = Pose::from_lit_with_front(m);
        assert!(!front);
        let expected = glam::Mat3::from_mat4(m).inverse().transpose();
        for (col, exp) in
            pose.normal
                .iter()
                .zip([expected.x_axis, expected.y_axis, expected.z_axis])
        {
            assert!((Vec3::new(col[0], col[1], col[2]) - exp).length() < 1e-5);
        }

        let scene = Scene {
            materials: vec![
                Material {
                    unlit: true,
                    ..Default::default()
                },
                Material {
                    unlit: true,
                    double_sided: true,
                    ..Default::default()
                },
            ],
            geometries: vec![Geometry::default(), Geometry::default()],
            instances: vec![
                Instance {
                    geometry: 0,
                    material: 0,
                    transform: Mat4::from_translation(Vec3::new(0., 0., 0.5)),
                },
                Instance {
                    geometry: 1,
                    material: 1,
                    transform: Mat4::from_translation(Vec3::new(0., 0., 0.4)),
                },
            ],
            ..Default::default()
        };
        let bounds = vec![
            Bounds {
                center: Vec3::ZERO,
                half: Vec3::splat(0.1),
            };
            2
        ];
        let mut p = Plan::new(&scene, bounds);
        p.collect_with_skip_poses(&scene, Mat4::IDENTITY, Vec3::ZERO, &[true, false]);
        assert!(!p.has_lit);
        assert!(p.need_poses);
        assert_eq!(p.batches.len(), 2);
        assert_eq!(p.poses.len(), 1);
        assert_eq!(p.poses[0].normal, [[0.; 4]; 3]);

        p.collect_with_skip_poses(&scene, Mat4::IDENTITY, Vec3::ZERO, &[true, true]);
        assert!(!p.has_lit);
        assert!(!p.need_poses);
        assert!(!p.use_compact_models());
        assert_eq!(p.batches.len(), 2);
        assert!(p.poses.is_empty());

        // Compact unlit path populates 64B Mat4 models and leaves 112B poses empty.
        p.collect_compact(&scene, Mat4::IDENTITY, Vec3::ZERO, &[true, false], false);
        assert!(!p.has_lit);
        assert!(!p.need_poses);
        assert!(p.use_compact_models());
        assert_eq!(p.unlit_models.len(), 1);
        assert!(p.poses.is_empty());
        assert_eq!(p.batches.len(), 2);

        // Ink mode (force_normals) falls back to full Pose with normal matrices.
        p.collect_compact(&scene, Mat4::IDENTITY, Vec3::ZERO, &[], true);
        assert!(!p.use_compact_models());
        assert!(p.need_poses);
        assert_eq!(p.poses.len(), 2);
        assert!(p.unlit_models.is_empty());
    }

    #[test]
    fn opaque_sort_groups_actor_geometries_and_batches_identical_pairs() {
        let m = Material {
            unlit: true,
            ..Default::default()
        };
        let scene = Scene {
            materials: vec![m.clone(), m.clone(), m],
            geometries: vec![Geometry::default(); 4],
            instances: vec![
                // Interleaved actor 0 (geoms 0,1) and actor 1 (geoms 2,3) across materials,
                // plus a repeated (geom 0, mat 2) pair that must still batch together.
                Instance {
                    geometry: 2,
                    material: 0,
                    transform: Mat4::from_translation(Vec3::new(0., 0., 0.5)),
                },
                Instance {
                    geometry: 0,
                    material: 2,
                    transform: Mat4::from_translation(Vec3::new(0., 0., 0.5)),
                },
                Instance {
                    geometry: 3,
                    material: 1,
                    transform: Mat4::from_translation(Vec3::new(0., 0., 0.5)),
                },
                Instance {
                    geometry: 1,
                    material: 0,
                    transform: Mat4::from_translation(Vec3::new(0., 0., 0.5)),
                },
                Instance {
                    geometry: 0,
                    material: 2,
                    transform: Mat4::from_translation(Vec3::new(0., 0., 0.4)),
                },
            ],
            ..Default::default()
        };
        let bounds = vec![
            Bounds {
                center: Vec3::ZERO,
                half: Vec3::splat(0.1),
            };
            4
        ];
        let mut p = Plan::new(&scene, bounds);
        p.collect(&scene, Mat4::IDENTITY, Vec3::ZERO);
        let order: Vec<(usize, usize, u32)> = p
            .batches
            .iter()
            .map(|b| (b.geometry, b.material, b.range.end - b.range.start))
            .collect();
        assert_eq!(order, vec![(0, 2, 2), (1, 0, 1), (2, 0, 1), (3, 1, 1)]);
    }

    #[test]
    fn collect_compact_mvp_premultiplies_gl_vp_and_handles_single_batch() {
        let white_geo = Geometry {
            vertices: vec![
                crate::Vertex {
                    color: [1.; 4],
                    ..Default::default()
                };
                3
            ],
            indices: vec![0, 1, 2],
        };
        let t0 = Mat4::from_translation(Vec3::new(-0.2, 0.1, 0.5));
        let t1 = Mat4::from_translation(Vec3::new(0.3, -0.1, 0.4));
        let offscreen = Mat4::from_translation(Vec3::new(5.0, 0.0, 0.5));
        let scene = Scene {
            materials: vec![Material {
                unlit: true,
                ..Default::default()
            }],
            geometries: vec![white_geo],
            instances: vec![
                Instance {
                    geometry: 0,
                    material: 0,
                    transform: t0,
                },
                Instance {
                    geometry: 0,
                    material: 0,
                    transform: offscreen,
                },
                Instance {
                    geometry: 0,
                    material: 0,
                    transform: t1,
                },
            ],
            ..Default::default()
        };
        let bounds = vec![Bounds {
            center: Vec3::ZERO,
            half: Vec3::splat(0.1),
        }];
        let mut plan = Plan::new(&scene, bounds);
        assert_eq!(plan.single_opaque_pair, Some((0, 0)));

        let wgpu_vp = Mat4::IDENTITY;
        let gl_vp = Mat4::from_scale(Vec3::new(1., -1., 2.))
            * Mat4::from_translation(Vec3::new(0., 0., -0.5));
        plan.collect_compact_mvp(&scene, wgpu_vp, gl_vp, Vec3::ZERO, &[], false);
        assert!(plan.use_compact_models());
        assert!(!plan.need_poses);
        assert!(plan.poses.is_empty());
        assert_eq!(plan.batches.len(), 1);
        assert_eq!(plan.batches[0].range, 0..2);
        assert_eq!(plan.triangles, 2);
        assert!(plan.unlit_models[0].abs_diff_eq(gl_vp * t0, 1e-6));
        assert!(plan.unlit_models[1].abs_diff_eq(gl_vp * t1, 1e-6));

        // Mirrored single-sided instance safely falls back to full Pose for handedness.
        let mut mirrored = scene.clone();
        mirrored.instances[0].transform = t0 * Mat4::from_scale(Vec3::new(-1., 1., 1.));
        plan.refresh_bounds_fast(&mirrored);
        plan.collect_compact_mvp(&mirrored, wgpu_vp, gl_vp, Vec3::ZERO, &[], false);
        assert!(!plan.use_compact_models());
        assert!(plan.need_poses);
        assert_eq!(plan.poses.len(), 2);

        // Whole-scene-inside fast path emits all instances without per-instance culling.
        let mut all_in = scene;
        all_in.instances[1].transform = Mat4::from_translation(Vec3::new(0.0, 0.2, 0.5));
        plan.refresh_bounds_fast(&all_in);
        plan.collect_compact_mvp(&all_in, wgpu_vp, gl_vp, Vec3::ZERO, &[], false);
        assert!(plan.use_compact_models());
        assert_eq!(plan.batches.len(), 1);
        assert_eq!(plan.batches[0].range, 0..3);
        assert_eq!(plan.triangles, 3);
        assert!(plan.unlit_models[1].abs_diff_eq(gl_vp * all_in.instances[1].transform, 1e-6));

        // Whole-scene-outside fast path skips the loop and emits zero batches.
        for inst in &mut all_in.instances {
            inst.transform = Mat4::from_translation(Vec3::new(8.0, 0.0, 0.5));
        }
        plan.refresh_bounds_fast(&all_in);
        plan.collect_compact_mvp(&all_in, wgpu_vp, gl_vp, Vec3::ZERO, &[], false);
        assert!(!plan.use_compact_models());
        assert!(plan.batches.is_empty());
        assert_eq!(plan.triangles, 0);
    }

    #[test]
    fn single_models_fused_direct_raw_sw_mvp_and_lazy_sync() {
        let white_geo = Geometry {
            vertices: vec![
                crate::Vertex {
                    color: [1.; 4],
                    ..Default::default()
                };
                3
            ],
            indices: vec![0, 1, 2],
        };
        let mut scene = Scene {
            materials: vec![Material {
                unlit: true,
                ..Default::default()
            }],
            geometries: vec![white_geo],
            instances: vec![
                Instance {
                    geometry: 0,
                    material: 0,
                    transform: Mat4::from_translation(Vec3::new(-0.2, 0.0, 0.5)),
                },
                Instance {
                    geometry: 0,
                    material: 0,
                    transform: Mat4::from_translation(Vec3::new(0.2, 0.0, 0.5)),
                },
            ],
            ..Default::default()
        };
        let bounds = vec![Bounds {
            center: Vec3::ZERO,
            half: Vec3::splat(0.1),
        }];
        let mut plan = Plan::new(&scene, bounds);
        let wgpu_vp = Mat4::IDENTITY;
        let gl_vp = Mat4::from_scale(Vec3::new(1., -1., 2.))
            * Mat4::from_translation(Vec3::new(0., 0., -0.5));

        let m0 = Mat4::from_translation(Vec3::new(-0.1, 0.1, 0.4));
        let m1 = Mat4::from_translation(Vec3::new(0.3, -0.1, 0.6));
        let raw = [m0.to_cols_array(), m1.to_cols_array()];

        // Atomic validation rejects NaN without mutating single_models.
        let mut bad = raw;
        bad[1][12] = f32::NAN;
        assert!(plan.update_single_models_validated(&bad).is_err());
        assert!(!plan.single_models_dirty_scene);

        // Fused validated update writes contiguous single_models without touching scene.instances.
        assert!(plan.update_single_models_validated(&raw).unwrap());
        assert!(plan.single_models_dirty_scene);
        assert!(!plan.update_single_models_validated(&raw).unwrap());
        assert_ne!(scene.instances[0].transform, m0);

        // Hardware GPU path returns true (direct zero-copy upload of single_models).
        assert!(plan.can_collect_single_unlit(&scene, &[], false));
        assert!(plan.collect_single_unlit(&scene, wgpu_vp, gl_vp, false));
        assert!(!plan.use_compact_models());
        assert_eq!(plan.batches.len(), 1);
        assert_eq!(plan.batches[0].range, 0..2);
        assert_eq!(plan.triangles, 2);

        // Software path multiplies gl_vp * m directly from contiguous single_models.
        assert!(!plan.collect_single_unlit(&scene, wgpu_vp, gl_vp, true));
        assert!(plan.use_compact_models());
        assert!(plan.unlit_models[0].abs_diff_eq(gl_vp * m0, 1e-6));
        assert!(plan.unlit_models[1].abs_diff_eq(gl_vp * m1, 1e-6));

        // Direct set_single_models_fused + lazy sync_single_models_to_scene.
        let m2 = Mat4::from_translation(Vec3::new(0.0, 0.2, 0.5));
        let raw2 = [m2.to_cols_array(), m1.to_cols_array()];
        plan.set_single_models_fused(&raw2, Vec3::splat(0.1), true, true);
        assert!(plan.single_models_dirty_scene);
        plan.sync_single_models_to_scene(&mut scene);
        assert!(!plan.single_models_dirty_scene);
        assert!(scene.instances[0].transform.abs_diff_eq(m2, 1e-6));
        assert!(scene.instances[1].transform.abs_diff_eq(m1, 1e-6));
    }

    #[test]
    fn trs_batch_composition_matches_glam_euler_xyz_and_rejects_bad_scales() {
        let white_geo = Geometry {
            vertices: vec![
                crate::Vertex {
                    color: [1.; 4],
                    ..Default::default()
                };
                3
            ],
            indices: vec![0, 1, 2],
        };
        let scene = Scene {
            materials: vec![Material {
                unlit: true,
                ..Default::default()
            }],
            geometries: vec![white_geo],
            instances: vec![
                Instance {
                    geometry: 0,
                    material: 0,
                    transform: Mat4::IDENTITY,
                };
                5
            ],
            ..Default::default()
        };
        let bounds = vec![Bounds {
            center: Vec3::ZERO,
            half: Vec3::splat(0.5),
        }];
        let mut plan = Plan::new(&scene, bounds);
        let samples: [[f32; 9]; 5] = [
            [1.5, -2.0, 3.25, 0.7, -0.5, 0.3, 1.0, 1.0, 1.0],
            [-4.0, 0.5, -1.2, 12.34, -27.8, 0.0, 2.0, 0.5, 1.5],
            [
                0.0,
                0.0,
                0.0,
                -std::f32::consts::PI,
                std::f32::consts::FRAC_PI_2,
                -std::f32::consts::FRAC_PI_4,
                1.0,
                1.0,
                1.0,
            ],
            [2.0, 3.0, -5.0, 0.0, 0.0, 0.0, -1.0, 1.0, 1.0],
            [0.25, -0.5, 0.75, 0.42, 0.88, -1.11, 0.8, 1.2, 0.9],
        ];
        {
            let trs = plan.single_trs_staging_mut(5).expect("trs staging");
            for (i, s) in samples.iter().enumerate() {
                trs[i * 9..(i + 1) * 9].copy_from_slice(s);
            }
        }
        assert!(plan.update_single_models_from_trs(5).unwrap());
        assert_eq!(plan.single_all_front, Some(false));
        for (i, s) in samples.iter().enumerate() {
            let expected = Mat4::from_translation(Vec3::new(s[0], s[1], s[2]))
                * Mat4::from_euler(EulerRot::XYZ, s[3], s[4], s[5])
                * Mat4::from_scale(Vec3::new(s[6], s[7], s[8]));
            assert!(
                plan.single_models[i].abs_diff_eq(expected, 1e-5),
                "instance {i} mismatch:\n  got: {:?}\n  exp: {:?}",
                plan.single_models[i],
                expected
            );
        }

        // Atomic rejection of singular scale leaves single_models untouched.
        let snapshot = plan.single_models.clone();
        plan.single_trs_staging_mut(5).unwrap()[6] = 0.0;
        assert!(plan.update_single_models_from_trs(5).is_err());
        assert_eq!(plan.single_models, snapshot);
    }

    #[test]
    fn single_models_in_place_staging_validates_atomically() {
        let white_geo = Geometry {
            vertices: vec![
                crate::Vertex {
                    color: [1.; 4],
                    ..Default::default()
                };
                3
            ],
            indices: vec![0, 1, 2],
        };
        let scene = Scene {
            materials: vec![Material {
                unlit: true,
                ..Default::default()
            }],
            geometries: vec![white_geo],
            instances: (0_u8..5)
                .map(|i| Instance {
                    geometry: 0,
                    material: 0,
                    transform: Mat4::from_translation(Vec3::new(f32::from(i) * 0.1, 0.0, 0.5)),
                })
                .collect(),
            ..Default::default()
        };
        let bounds = vec![Bounds {
            center: Vec3::ZERO,
            half: Vec3::splat(0.1),
        }];
        let mut plan = Plan::new(&scene, bounds);
        assert!(plan.single_models_staging_mut(4).is_none());

        let mats: Vec<Mat4> = (0_u8..5)
            .map(|i| {
                let step = f32::from(i);
                Mat4::from_scale_rotation_translation(
                    Vec3::splat(1.0 + step * 0.1),
                    glam::Quat::from_rotation_y(step * 0.3),
                    Vec3::new(step * 0.2 - 0.4, 0.1, 0.5),
                )
            })
            .collect();
        let flat: &[f32] = bytemuck::cast_slice(&mats);
        let dst = plan.single_models_staging_mut(5).expect("staging slice");
        dst.copy_from_slice(flat);
        assert!(plan.update_single_models_in_place(5).unwrap());
        assert_eq!(plan.single_all_front, Some(true));
        // Second identical staging commit is a no-op.
        let dst = plan.single_models_staging_mut(5).expect("staging slice");
        dst.copy_from_slice(flat);
        assert!(!plan.update_single_models_in_place(5).unwrap());

        // Singular matrix in staging fails atomically without altering single_models.
        let dst = plan.single_models_staging_mut(5).expect("staging slice");
        dst.copy_from_slice(flat);
        dst[0] = 0.0;
        dst[1] = 0.0;
        dst[2] = 0.0;
        assert!(plan.update_single_models_in_place(5).is_err());
        assert!(plan.single_models[0].abs_diff_eq(mats[0], 1e-6));

        // Mirrored matrix is valid and marks single_all_front = Some(false).
        let mut mirrored = mats;
        mirrored[3] *= Mat4::from_scale(Vec3::new(-1.0, 1.0, 1.0));
        let dst = plan.single_models_staging_mut(5).expect("staging slice");
        dst.copy_from_slice(bytemuck::cast_slice(&mirrored));
        assert!(plan.update_single_models_in_place(5).unwrap());
        assert_eq!(plan.single_all_front, Some(false));
    }

    #[test]
    fn transmissive_draws_split_after_opaque_and_track_visibility() {
        let mut scene = Scene {
            materials: vec![
                Material::default(),
                Material {
                    transmission: 0.95,
                    ior: 1.5,
                    ..Default::default()
                },
                Material {
                    blend: true,
                    ..Default::default()
                },
            ],
            geometries: vec![Geometry::default()],
            instances: vec![
                Instance {
                    geometry: 0,
                    material: 2,
                    transform: Mat4::from_translation(Vec3::new(0.0, 0.0, 0.3)),
                },
                Instance {
                    geometry: 0,
                    material: 1,
                    transform: Mat4::from_translation(Vec3::new(0.0, 0.0, 0.5)),
                },
                Instance {
                    geometry: 0,
                    material: 0,
                    transform: Mat4::from_translation(Vec3::new(0.0, 0.0, 0.7)),
                },
            ],
            ..Default::default()
        };
        let bounds = vec![Bounds {
            center: Vec3::ZERO,
            half: Vec3::splat(0.1),
        }];
        let mut plan = Plan::new(&scene, bounds);
        plan.collect(&scene, Mat4::IDENTITY, Vec3::ZERO);
        assert!(plan.has_transmissive);
        assert_eq!(plan.opaque_batches().len(), 1);
        assert_eq!(plan.transmissive_batches().len(), 1);
        assert_eq!(plan.blend_batches().len(), 1);
        assert_eq!(plan.opaque_batches()[0].material, 0);
        assert_eq!(plan.transmissive_batches()[0].material, 1);
        assert_eq!(plan.blend_batches()[0].material, 2);
        assert_eq!(plan.transmissive_range, 1..2);

        // Moving the transmissive draw outside the frustum disables has_transmissive.
        scene.instances[1].transform = Mat4::from_translation(Vec3::new(5.0, 0.0, 0.5));
        plan.collect(&scene, Mat4::IDENTITY, Vec3::ZERO);
        assert!(!plan.has_transmissive);
        assert_eq!(plan.transmissive_range, 1..1);
    }

    #[test]
    fn mega_batching_merges_heterogeneous_opaque_and_preserves_exclusions() {
        let tri = Geometry {
            vertices: vec![
                crate::Vertex {
                    position: [0.0, 0.0, 0.0],
                    normal: [0.0, 0.0, 1.0],
                    uv: [0.0, 0.0],
                    color: [1.0; 4],
                },
                crate::Vertex {
                    position: [0.2, 0.0, 0.0],
                    normal: [0.0, 0.0, 1.0],
                    uv: [1.0, 0.0],
                    color: [1.0; 4],
                },
                crate::Vertex {
                    position: [0.0, 0.2, 0.0],
                    normal: [0.0, 0.0, 1.0],
                    uv: [0.0, 1.0],
                    color: [1.0; 4],
                },
            ],
            indices: vec![0, 1, 2],
        };
        let mut scene = Scene {
            materials: vec![Material::default()],
            ..Default::default()
        };
        for i in 0_u16..16 {
            scene.geometries.push(tri.clone());
            scene.instances.push(Instance {
                geometry: usize::from(i),
                material: 0,
                transform: Mat4::from_translation(Vec3::new((f32::from(i) - 8.0) * 0.05, 0.0, 0.5)),
            });
        }
        // Add a repeated instanced geometry (2 instances) that must stay in normal instancing.
        let shared_geom = scene.geometries.len();
        scene.geometries.push(tri);
        for x in [-0.1, 0.1] {
            scene.instances.push(Instance {
                geometry: shared_geom,
                material: 0,
                transform: Mat4::from_translation(Vec3::new(x, 0.2, 0.5)),
            });
        }
        let bounds: Vec<Bounds> = scene.geometries.iter().map(Geometry::bounds).collect();
        let mut excluded = vec![false; scene.geometries.len()];
        excluded[0] = true; // Simulate skinned geometry 0.

        let mut plan = Plan::new(&scene, bounds);
        plan.enable_mega_batching(&scene, &excluded, MEGA_BATCH_MAX_PER_GROUP);
        assert_eq!(plan.mega_groups.len(), 1);
        assert_eq!(plan.mega_groups[0].instances.len(), 15);
        assert_eq!(plan.mega_groups[0].total_vertices, 45);
        assert_eq!(plan.mega_groups[0].total_indices, 45);

        plan.collect(&scene, Mat4::IDENTITY, Vec3::ZERO);
        assert_eq!(plan.mega_draws.len(), 1);
        // Excluded geom 0 + repeated shared_geom (1 instanced batch) = 2 regular batches.
        assert_eq!(plan.batches.len(), 2);
        assert_eq!(plan.triangles, 18);
    }

    #[test]
    fn frustum_cull_aabbs_filters_visible_boxes() {
        let centers = [
            [0.0, 0.0, 0.5],
            [5.0, 0.0, 0.5],
            [-0.5, 0.5, 0.5],
            [0.0, 0.0, -2.0],
            [0.2, -0.2, 0.8],
        ];
        let halves = [[0.1; 3]; 5];
        let mut visible = Vec::new();
        frustum_cull_aabbs(&centers, &halves, Mat4::IDENTITY, &mut visible);
        assert_eq!(visible, vec![0, 2, 4]);
    }

    #[test]
    fn collect_shadow_casters_retains_off_camera_casters_inside_light_frustum() {
        let tri = Geometry {
            vertices: vec![
                crate::Vertex {
                    position: [-0.2, -0.2, 0.0],
                    normal: [0.0, 0.0, 1.0],
                    uv: [0.0, 0.0],
                    color: [1.0; 4],
                },
                crate::Vertex {
                    position: [0.2, -0.2, 0.0],
                    normal: [0.0, 0.0, 1.0],
                    uv: [1.0, 0.0],
                    color: [1.0; 4],
                },
                crate::Vertex {
                    position: [0.0, 0.2, 0.0],
                    normal: [0.0, 0.0, 1.0],
                    uv: [0.5, 1.0],
                    color: [1.0; 4],
                },
            ],
            indices: vec![0, 1, 2],
        };
        let scene = Scene {
            geometries: vec![tri],
            materials: vec![Material::default()],
            instances: vec![
                // Inside camera NDC (x=0), inside light frustum
                Instance {
                    geometry: 0,
                    material: 0,
                    transform: Mat4::from_translation(Vec3::new(0.0, 0.0, 0.5)),
                },
                // Outside camera NDC (x=3.0), but inside wider light frustum (scale 0.2 -> x=0.6)
                Instance {
                    geometry: 0,
                    material: 0,
                    transform: Mat4::from_translation(Vec3::new(3.0, 0.0, 0.5)),
                },
            ],
            ..Default::default()
        };
        let bounds = vec![scene.geometries[0].bounds()];
        let mut plan = Plan::new(&scene, bounds);
        plan.collect(&scene, Mat4::IDENTITY, Vec3::ZERO);
        assert_eq!(
            plan.triangles, 1,
            "camera frustum should cull off-screen caster"
        );

        let light_vp = Mat4::from_scale(Vec3::new(0.2, 0.2, 1.0));
        plan.collect_shadow_casters(&scene, &[light_vp], Mat4::IDENTITY, Vec3::ZERO);
        assert_eq!(
            plan.triangles, 2,
            "shadow caster collection must retain off-camera caster inside light frustum"
        );
    }
}
