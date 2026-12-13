//! Group opaque draws by resource identity. Keep blended draws in camera order.
use crate::{Bounds, Scene};
use anyhow::{bail, ensure};
use bytemuck::{Pod, Zeroable};
use glam::{Mat4, Vec3, Vec4};
use std::ops::Range;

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
pub(crate) struct Plan {
    opaque: Vec<usize>,
    blend: Vec<usize>,
    bounds: Vec<Bounds>,
    single_opaque_pair: Option<(usize, usize)>,
    single_scene_bounds: Option<Bounds>,
    single_all_front: Option<bool>,
    single_models_back: Vec<Mat4>,
    all_white: Option<bool>,
    pub single_models: Vec<Mat4>,
    pub single_models_dirty_scene: bool,
    pub batches: Vec<Batch>,
    pub poses: Vec<Pose>,
    pub unlit_models: Vec<Mat4>,
    pub triangles: usize,
    pub has_lit: bool,
    pub need_poses: bool,
}
impl Plan {
    pub fn new(scene: &Scene, bounds: Vec<Bounds>) -> Self {
        let (mut opaque, blend): (Vec<_>, Vec<_>) = (0..scene.instances.len())
            .partition(|i| !scene.materials[scene.instances[*i].material].blend);
        opaque.sort_unstable_by_key(|i| {
            let x = scene.instances[*i];
            let m = &scene.materials[x.material];
            // Keep opaque shader, cull state, and actor geometries together while
            // preserving adjacent (geometry, material) instance batching.
            (
                m.unlit,
                m.double_sided,
                m.alpha_cutoff > 0.,
                x.geometry,
                x.material,
            )
        });
        let single_opaque_pair = if blend.is_empty() && !scene.instances.is_empty() {
            let first = scene.instances[0];
            let uniform = scene.instances[1..]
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
            blend,
            bounds,
            single_opaque_pair,
            single_scene_bounds: None,
            single_all_front: None,
            single_models_back: Vec::new(),
            all_white: None,
            single_models,
            single_models_dirty_scene: false,
            batches: Vec::with_capacity(scene.instances.len()),
            poses: Vec::with_capacity(scene.instances.len()),
            unlit_models: Vec::new(),
            triangles: 0,
            has_lit: false,
            need_poses: false,
        };
        plan.refresh_bounds_fast(scene);
        plan
    }
    #[must_use]
    #[allow(dead_code)]
    pub fn single_opaque_info(&self) -> Option<(usize, usize, Bounds)> {
        self.single_opaque_pair
            .map(|(geom, mat)| (geom, mat, self.bounds[geom]))
    }
    #[must_use]
    #[allow(dead_code)]
    pub fn use_compact_models(&self) -> bool {
        !self.unlit_models.is_empty()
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
        if bytemuck::cast_slice::<Mat4, u32>(&self.single_models)
            == bytemuck::cast_slice::<[f32; 16], u32>(raw_mats)
        {
            return Ok(false);
        }
        let geom_bounds = self.bounds[geom];
        let zero_center = geom_bounds.center.to_array().iter().all(|&val| val == 0.);
        let uniform_half = geom_bounds.half.x.to_bits() == geom_bounds.half.y.to_bits()
            && geom_bounds.half.y.to_bits() == geom_bounds.half.z.to_bits();
        let hx = Vec4::splat(geom_bounds.half.x);
        let hy = Vec4::splat(geom_bounds.half.y);
        let hz = Vec4::splat(geom_bounds.half.z);
        self.single_models_back.clear();
        if self.single_models_back.capacity() < raw_mats.len() {
            self.single_models_back
                .reserve(raw_mats.len() - self.single_models_back.capacity());
        }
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
                self.single_models_back.push(model);
            }
        } else if zero_center {
            for raw in raw_mats {
                let (valid, front) = fast_affine_raw(raw);
                ensure!(valid, "invalid matrix stream");
                all_front &= front;
                let model = Mat4::from_cols_array(raw);
                let ext =
                    model.x_axis.abs() * hx + model.y_axis.abs() * hy + model.z_axis.abs() * hz;
                min_v = min_v.min(model.w_axis - ext);
                max_v = max_v.max(model.w_axis + ext);
                self.single_models_back.push(model);
            }
        } else {
            let local_center = geom_bounds.center;
            for raw in raw_mats {
                let (valid, front) = fast_affine_raw(raw);
                ensure!(valid, "invalid matrix stream");
                all_front &= front;
                let model = Mat4::from_cols_array(raw);
                let center = model.transform_point3(local_center).extend(1.);
                let ext =
                    model.x_axis.abs() * hx + model.y_axis.abs() * hy + model.z_axis.abs() * hz;
                min_v = min_v.min(center - ext);
                max_v = max_v.max(center + ext);
                self.single_models_back.push(model);
            }
        }
        std::mem::swap(&mut self.single_models, &mut self.single_models_back);
        let world_min = min_v.truncate();
        let world_max = max_v.truncate();
        self.single_scene_bounds = Some(Bounds {
            center: (world_min + world_max) * 0.5,
            half: (world_max - world_min) * 0.5,
        });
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
        let mat = &scene.materials[mat_idx];
        mat.unlit
            && !mat.blend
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
        self.poses.clear();
        self.unlit_models.clear();
        self.triangles = 0;
        self.has_lit = false;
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
        if !force_normals && let Some((geom, mat_idx)) = self.single_opaque_pair {
            let mat = &scene.materials[mat_idx];
            let not_projected = !projected_geoms.get(geom).copied().unwrap_or(false);
            if mat.unlit
                && !mat.blend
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
        let mode = if !force_normals
            && scene
                .materials
                .iter()
                .all(|mat| mat.unlit && mat.emissive.iter().all(|&val| val == 0.))
            && self.is_all_white(scene)
        {
            Some(CompactMode::Mvp(gl_vp))
        } else {
            None
        };
        self.collect_inner(scene, wgpu_vp, eye, projected_geoms, force_normals, mode);
    }

    fn collect_single_unlit_mvp(
        &mut self,
        scene: &Scene,
        geom: usize,
        mat_idx: usize,
        gl_vp: Mat4,
        planes: &[FrustumPlane; 6],
    ) -> bool {
        self.batches.clear();
        self.poses.clear();
        self.unlit_models.clear();
        self.triangles = 0;
        self.has_lit = false;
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
        let planes = frustum_planes(vp);
        if self.blend.len() > 1 {
            let distance = |idx: usize| {
                let inst = &scene.instances[idx];
                inst.transform
                    .transform_point3(self.bounds[inst.geometry].center)
                    .distance_squared(eye)
            };
            self.blend
                .sort_unstable_by(|a, b| distance(*b).total_cmp(&distance(*a)).then(a.cmp(b)));
        }
        self.batches.clear();
        self.poses.clear();
        self.unlit_models.clear();
        self.triangles = 0;
        self.has_lit = false;
        let all_unlit = scene.materials.iter().all(|mat| mat.unlit);
        let allow_skip = !projected_geoms.is_empty() && !force_normals && all_unlit;
        let active_compact = if all_unlit && !force_normals {
            compact_mode
        } else {
            None
        };
        if active_compact.is_some() && self.unlit_models.capacity() < scene.instances.len() {
            self.unlit_models
                .reserve(scene.instances.len() - self.unlit_models.capacity());
        }
        let mut last_skipped = false;
        for &idx in self.opaque.iter().chain(&self.blend) {
            let inst = scene.instances[idx];
            if !visible(self.bounds[inst.geometry], inst.transform, &planes) {
                continue;
            }
            let mat = &scene.materials[inst.material];
            let lit = !mat.unlit;
            self.has_lit |= lit;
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
                let (pose, front) = if lit || force_normals {
                    let (full_pose, is_front) = Pose::from_lit_with_front(inst.transform);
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
                        && projected_geoms.get(inst.geometry).copied().unwrap_or(false)
                        && mat.emissive.iter().all(|&val| val == 0.)
                        && if mat.double_sided {
                            !mat.blend && mat.alpha_cutoff == 0.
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
            self.triangles += scene.geometries[inst.geometry].indices.len() / 3;
            if let Some(last) = self.batches.last_mut()
                && last.geometry == inst.geometry
                && last.material == inst.material
                && !mat.blend
                && last_skipped == skipped
            {
                last.front &= front;
                last.range.end += 1;
            } else {
                self.batches.push(Batch {
                    geometry: inst.geometry,
                    material: inst.material,
                    range: if skipped { 0..1 } else { base..base + 1 },
                    front,
                });
                last_skipped = skipped;
            }
        }
        self.need_poses = !self.poses.is_empty();
    }
}

#[derive(Clone, Copy)]
enum CompactMode {
    World,
    Mvp(Mat4),
}

fn accumulate_models_from_raw(
    raw_mats: &[[f32; 16]],
    out: &mut Vec<Mat4>,
    local_center: Vec3,
    single_half: Vec3,
    origin_centered: bool,
) -> Bounds {
    let uniform_half = single_half.x.to_bits() == single_half.y.to_bits()
        && single_half.y.to_bits() == single_half.z.to_bits();
    let hx = Vec4::splat(single_half.x);
    let hy = Vec4::splat(single_half.y);
    let hz = Vec4::splat(single_half.z);
    let mut min_v = Vec4::splat(f32::INFINITY);
    let mut max_v = Vec4::splat(f32::NEG_INFINITY);
    if origin_centered && uniform_half {
        for raw in raw_mats {
            let model = Mat4::from_cols_array(raw);
            let ext = (model.x_axis.abs() + model.y_axis.abs() + model.z_axis.abs()) * hx;
            min_v = min_v.min(model.w_axis - ext);
            max_v = max_v.max(model.w_axis + ext);
            out.push(model);
        }
    } else if origin_centered {
        for raw in raw_mats {
            let model = Mat4::from_cols_array(raw);
            let ext = model.x_axis.abs() * hx + model.y_axis.abs() * hy + model.z_axis.abs() * hz;
            min_v = min_v.min(model.w_axis - ext);
            max_v = max_v.max(model.w_axis + ext);
            out.push(model);
        }
    } else {
        for raw in raw_mats {
            let model = Mat4::from_cols_array(raw);
            let center = model.transform_point3(local_center).extend(1.);
            let ext = model.x_axis.abs() * hx + model.y_axis.abs() * hy + model.z_axis.abs() * hz;
            min_v = min_v.min(center - ext);
            max_v = max_v.max(center + ext);
            out.push(model);
        }
    }
    let world_min = min_v.truncate();
    let world_max = max_v.truncate();
    Bounds {
        center: (world_min + world_max) * 0.5,
        half: (world_max - world_min) * 0.5,
    }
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
}
