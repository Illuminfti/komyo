#![cfg_attr(
    all(
        feature = "assets-worker",
        not(feature = "full"),
        not(feature = "webgl")
    ),
    allow(dead_code)
)]
//! Reusable hierarchy, skin bindings and staging buffers. No source GLB or
//! texture bytes are retained by a rig.
use crate::SmallMap;
use std::sync::Arc;

#[cfg(feature = "glb-parse")]
use anyhow::Context;
use anyhow::Result;
#[cfg(feature = "glb-parse")]
use glam::Vec4;
use glam::{Mat3, Mat4, Quat, Vec3};

use super::Node;
use super::flat_normal;
use super::vrm::{
    SpringBoneSolver, SpringCollider, VrmExpression, VrmLookAtConfig, VrmSpringBoneConfig,
};
#[cfg(feature = "glb-parse")]
use super::{Data, Skin, import};
use crate::{
    Scene, Vertex,
    motion::{self, Influence},
};

const NO_PARENT: u32 = u32::MAX;
const NO_MATRIX: u32 = u32::MAX;
const OVERFLOW_SAFE_BOUND: f64 = 1e30;

#[derive(Clone)]
pub(crate) struct Palette {
    pub(crate) binds: Vec<(usize, Mat4)>,
    pub(crate) matrices: Vec<Mat4>,
    pub(crate) staged: Vec<Mat4>,
}

impl Palette {
    #[cfg(feature = "glb-parse")]
    pub(super) fn new(
        source: &Skin,
        worlds: &[Option<Mat4>],
        data: &Data<'_>,
        live: bool,
    ) -> Result<Self> {
        crate::scene::check(!source.joints.is_empty(), "empty skin")?;
        let matrices = source
            .inverse_bind_matrices
            .map(|id| data.elements(id, "MAT4"))
            .transpose()?;
        if let Some(binds) = &matrices {
            crate::scene::check(
                binds.len() >= source.joints.len(),
                "too few inverse bind matrices",
            )?;
        }
        let mut binds = Vec::with_capacity(source.joints.len());
        for (i, &id) in source.joints.iter().enumerate() {
            let bind = match &matrices {
                Some(b) => Mat4::from_cols_array(&b.read(i)?),
                None => Mat4::IDENTITY,
            };
            crate::scene::check(bind.row(3) == Vec4::W, "non-affine inverse bind matrix")?;
            binds.push((id, bind));
        }
        let mut palette = Self {
            // Only a live rig needs a second buffer after the first commit.
            matrices: if live {
                vec![Mat4::IDENTITY; binds.len()]
            } else {
                Vec::new()
            },
            staged: vec![Mat4::IDENTITY; binds.len()],
            binds,
        };
        palette.stage(worlds)?;
        palette.commit();
        Ok(palette)
    }

    #[cfg(feature = "glb-parse")]
    fn stage(&mut self, worlds: &[Option<Mat4>]) -> Result<()> {
        for (&(id, bind), matrix) in self.binds.iter().zip(&mut self.staged) {
            let world = worlds
                .get(id)
                .copied()
                .flatten()
                .context("missing skin joint")?;
            *matrix = world * bind;
            crate::scene::check(matrix.is_finite(), "invalid skin transform")?;
        }
        Ok(())
    }

    fn stage_flat(&mut self, worlds: &[Mat4]) -> Result<()> {
        for (&(id, bind), matrix) in self.binds.iter().zip(&mut self.staged) {
            *matrix = worlds[id] * bind;
            crate::scene::check(matrix.is_finite(), "invalid skin transform")?;
        }
        Ok(())
    }

    fn commit(&mut self) {
        std::mem::swap(&mut self.matrices, &mut self.staged);
    }
}

#[derive(Clone)]
pub(crate) struct Binding {
    pub(crate) geometry: usize,
    pub(crate) skin: usize,
    pub(crate) palette_slot: usize,
    pub(crate) flat: bool,
    pub(crate) weighted: bool,
    pub(crate) rest: Arc<Vec<Vertex>>,
    pub(crate) influences: Arc<Vec<Influence>>,
    pub(crate) scratch: Vec<Vertex>,
}

impl Binding {
    #[cfg(feature = "glb-parse")]
    pub fn new(geometry: usize, skin: usize, flat: bool, len: usize) -> Self {
        Self {
            geometry,
            skin,
            palette_slot: usize::MAX,
            flat,
            weighted: true,
            rest: Arc::new(Vec::with_capacity(len)),
            influences: Arc::new(Vec::with_capacity(len)),
            scratch: Vec::new(),
        }
    }

    #[cfg(feature = "glb-parse")]
    pub fn push(&mut self, rest: Vertex, influence: Influence) {
        // Import validates finite attributes, joint indices and nonnegative
        // weights via skin_vertex. Zero weights have special CPU semantics.
        self.weighted &= influence.weights.iter().any(|&weight| weight > 0.0);
        Arc::make_mut(&mut self.rest).push(rest);
        Arc::make_mut(&mut self.influences).push(influence);
    }

    #[cfg(feature = "glb-parse")]
    pub(super) fn influences(&self) -> &[Influence] {
        &self.influences
    }

    #[cfg(feature = "glb-parse")]
    pub(super) fn geometry(&self) -> usize {
        self.geometry
    }

    fn stage(&mut self, palette: &[Mat4]) -> Result<()> {
        // GPU-only actors never need a second CPU pose buffer.
        self.scratch.resize(self.rest.len(), Vertex::default());
        motion::deform(
            &self.rest,
            &self.influences,
            palette,
            &[],
            &mut self.scratch,
        )?;
        if self.flat {
            for triangle in self.scratch.chunks_exact_mut(3) {
                flat_normal(triangle);
            }
        }
        Ok(())
    }
}

#[derive(Clone, Copy)]
struct CachedNode {
    id: u32,
    parent: u32,
    matrix_idx: u32,
    unit_scale: bool,
    translation: Vec3,
    scale: Vec3,
}

#[derive(Clone, Default)]
pub(super) struct NodeCache {
    nodes: Vec<CachedNode>,
    matrices: Vec<Mat4>,
    has_matrix_node: bool,
    all_unit_scale: bool,
    all_reachable: bool,
}

fn vec3_norm_f64(v: Vec3) -> f64 {
    let x = f64::from(v.x);
    let y = f64::from(v.y);
    let z = f64::from(v.z);
    (x * x + y * y + z * z).sqrt()
}

fn matrix_norms_f64(m: Mat4) -> (f64, f64) {
    let mut sum_sq = 0.0_f64;
    for col in [m.x_axis, m.y_axis, m.z_axis] {
        let x = f64::from(col.x);
        let y = f64::from(col.y);
        let z = f64::from(col.z);
        sum_sq += x * x + y * y + z * z;
    }
    let trans = vec3_norm_f64(m.w_axis.truncate());
    (sum_sq.sqrt(), trans)
}

fn build_node_cache(order: &[(usize, Option<usize>)], nodes: &[Node]) -> NodeCache {
    let mut cached_nodes = Vec::with_capacity(order.len());
    let mut matrices = Vec::new();
    let mut has_matrix_node = false;
    let mut all_unit_scale = true;
    for &(id, parent) in order {
        let node = &nodes[id];
        let id_u32 = u32::try_from(id).expect("node budget <= 65536");
        let parent_u32 = parent.map_or(NO_PARENT, |p| {
            u32::try_from(p).expect("node budget <= 65536")
        });
        if let Some(raw) = node.matrix {
            let matrix_idx = u32::try_from(matrices.len()).expect("node budget <= 65536");
            matrices.push(Mat4::from_cols_array(&raw));
            has_matrix_node = true;
            cached_nodes.push(CachedNode {
                id: id_u32,
                parent: parent_u32,
                matrix_idx,
                unit_scale: true,
                translation: Vec3::ZERO,
                scale: Vec3::ONE,
            });
        } else {
            let translation = Vec3::from_array(node.translation.unwrap_or_default());
            let scale = Vec3::from_array(node.scale.unwrap_or([1.0; 3]));
            let unit_scale = scale == Vec3::ONE;
            all_unit_scale &= unit_scale;
            cached_nodes.push(CachedNode {
                id: id_u32,
                parent: parent_u32,
                matrix_idx: NO_MATRIX,
                unit_scale,
                translation,
                scale,
            });
        }
    }
    NodeCache {
        nodes: cached_nodes,
        matrices,
        has_matrix_node,
        all_unit_scale,
        all_reachable: order.len() == nodes.len(),
    }
}

// Prove an f64 upper bound on every reachable world and skin matrix entry
// across all possible valid unit quaternions. When well below f32::MAX,
// deferred GPU posing is guaranteed finite and overflow-free.
fn is_overflow_safe(cache: &NodeCache, palettes: &[Palette], node_count: usize) -> bool {
    let mut max_lin = vec![1.0_f64; node_count];
    let mut max_trans = vec![0.0_f64; node_count];
    for node in &cache.nodes {
        let (loc_lin, loc_trans) = if node.matrix_idx == NO_MATRIX {
            let abs_scale = node.scale.abs();
            let s_max = f64::from(abs_scale.x.max(abs_scale.y).max(abs_scale.z));
            (s_max * 1.001, vec3_norm_f64(node.translation))
        } else {
            matrix_norms_f64(cache.matrices[node.matrix_idx as usize])
        };
        let (p_lin, p_trans) = if node.parent == NO_PARENT {
            (1.0, 0.0)
        } else {
            (
                max_lin[node.parent as usize],
                max_trans[node.parent as usize],
            )
        };
        let n_lin = p_lin * loc_lin * 1.001;
        let n_trans = p_trans + p_lin * loc_trans * 1.001;
        if !n_lin.is_finite()
            || !n_trans.is_finite()
            || n_lin >= OVERFLOW_SAFE_BOUND
            || n_trans >= OVERFLOW_SAFE_BOUND
        {
            return false;
        }
        max_lin[node.id as usize] = n_lin;
        max_trans[node.id as usize] = n_trans;
    }
    for palette in palettes {
        for &(node_id, bind) in &palette.binds {
            let (b_lin, b_trans) = matrix_norms_f64(bind);
            let s_lin = max_lin[node_id] * b_lin * 1.001;
            let s_trans = max_trans[node_id] + max_lin[node_id] * b_trans * 1.001;
            if !s_lin.is_finite()
                || !s_trans.is_finite()
                || s_lin >= OVERFLOW_SAFE_BOUND
                || s_trans >= OVERFLOW_SAFE_BOUND
            {
                return false;
            }
        }
    }
    true
}

fn decompose_rest_trs(node: &Node) -> (Vec3, Quat, Vec3) {
    if let Some(raw) = node.matrix {
        let mat = Mat4::from_cols_array(&raw);
        let translation = mat.w_axis.truncate();
        let sx = mat.x_axis.truncate().length();
        let sy = mat.y_axis.truncate().length();
        let sz = mat.z_axis.truncate().length();
        if sx > 1e-6 && sy > 1e-6 && sz > 1e-6 {
            let lin = Mat3::from_cols(
                mat.x_axis.truncate() / sx,
                mat.y_axis.truncate() / sy,
                mat.z_axis.truncate() / sz,
            );
            let (rot_mat, scale) = if lin.determinant() < 0.0 {
                (
                    Mat3::from_cols(-lin.x_axis, lin.y_axis, lin.z_axis),
                    Vec3::new(-sx, sy, sz),
                )
            } else {
                (lin, Vec3::new(sx, sy, sz))
            };
            let rot = Quat::from_mat3(&rot_mat);
            let rotation = if rot.is_finite() && rot.length_squared() > 1e-12 {
                rot.normalize()
            } else {
                Quat::IDENTITY
            };
            return (translation, rotation, scale);
        }
        return (translation, Quat::IDENTITY, Vec3::ONE);
    }
    let translation = Vec3::from_array(node.translation.unwrap_or_default());
    let raw_rot = Quat::from_array(node.rotation.unwrap_or([0.0, 0.0, 0.0, 1.0]));
    let rotation = if raw_rot.is_finite() && raw_rot.length_squared() > 1e-12 {
        raw_rot.normalize()
    } else {
        Quat::IDENTITY
    };
    let scale = Vec3::from_array(node.scale.unwrap_or([1.0; 3]));
    (translation, rotation, scale)
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum Skinning {
    Cpu,
    Gpu,
}

/// A reusable rotation rig for the original scene layout returned by [`rigged_glb`].
/// Skinning uses world-space bind transforms and up to four influences per vertex.
/// Node indices, including unused nodes, are in the file's order.
#[derive(Clone, Default)]
#[allow(clippy::struct_excessive_bools)]
pub struct Rig {
    pub(crate) humanoid: SmallMap<String, usize>,
    pub(crate) nodes: Vec<Node>,
    pub(crate) order: Vec<(usize, Option<usize>)>,
    // Populated during GLB import and compacted into flat caches by finalize().
    pub(crate) staged_worlds: Vec<Option<Mat4>>,
    pub(crate) palettes: Vec<Option<Palette>>,
    pub(crate) bindings: Vec<Binding>,
    // Each draw points at a geometry and, for rigid meshes, a transform node.
    pub(crate) draws: Vec<(usize, Option<usize>)>,
    // Compact flat caches (zero HashMap hashing or Option unwrapping in pose hot loops).
    pub(super) node_cache: NodeCache,
    pub(crate) committed_worlds: Vec<Mat4>,
    pub(super) scratch_worlds: Vec<Mat4>,
    pub(crate) palette_list: Vec<Palette>,
    pub(crate) skin_to_slot: Vec<usize>,
    pub(super) has_rigid_draws: bool,
    pub(super) overflow_safe: bool,
    pub(super) gpu_ok: bool,
    pub(crate) spring_bones: Option<VrmSpringBoneConfig>,
    pub(super) spring_solver: Option<SpringBoneSolver>,
    pub(super) current_rotations: Vec<f32>,
    pub(super) current_translations: Vec<Vec3>,
    pub(super) current_scales: Vec<Vec3>,
    pub(super) has_trs_overrides: bool,
    pub(super) node_parents: Vec<Option<usize>>,
    pub(super) rest_translations: Vec<Vec3>,
    pub(super) rest_rotations: Vec<Quat>,
    pub(super) rest_scales: Vec<Vec3>,
    pub(super) rest_world_rotations: Vec<Quat>,
    pub(super) hips_rest_height: f32,
    pub(crate) expressions: Vec<VrmExpression>,
    pub(super) expression_weights: SmallMap<String, f32>,
    pub(crate) look_at: Option<VrmLookAtConfig>,
    pub(super) look_at_yaw_deg: f32,
    pub(super) look_at_pitch_deg: f32,
    pub(crate) morph_target_names: SmallMap<usize, Vec<String>>,
    pub(crate) first_person_head_instances: Vec<usize>,
    /// `(local_geometry, body_index_count)` partitions for `VrmFirstPersonMode::Auto` meshes
    /// whose index buffer stores body triangles in `[0..body_index_count]` and head-weighted
    /// triangles in `[body_index_count..]` so 3rd-person renders in 1 draw with zero vertex
    /// duplication and 1st-person hides the head in O(1) via draw-range clamping.
    pub(crate) first_person_head_ranges: Vec<(usize, usize)>,
    /// `true` when imported from VRM 0.x (`extensions.VRM`), requiring VRM 1.0->0.x
    /// Y-180 handedness conversion `(-x, y, -z, w)` / `(-tx, ty, -tz)` in normalized posing.
    pub(crate) is_vrm0: bool,
    /// Number of authored base-actor nodes prior to any dynamically appended outfit spring bones.
    pub(super) base_node_count: usize,
    /// Ownership tags for `spring_bones.colliders` (`None` = base actor, `Some(tag)` = outfit).
    pub(super) spring_col_owners: Vec<Option<u32>>,
    /// Ownership tags for `spring_bones.chains` (`None` = base actor, `Some(tag)` = outfit).
    pub(super) spring_chain_owners: Vec<Option<u32>>,
    /// `(tag, node_start, node_count)` ranges appended by attached sidecar outfits.
    pub(super) sidecar_spring_node_blocks: Vec<(u32, usize, usize)>,
    pub(super) next_sidecar_tag: u32,
}

/// Decode a GLB once and keep reusable rest geometry for live poses.
/// The texture edge limit is 1024 pixels. To keep the extra memory bounded,
/// live rigs may retain up to 500,000 skinned vertices after flat shading.
///
/// # Errors
/// Returns an error if import or rig validation fails or the live pose budget
/// is exceeded. See [`crate::from_glb_with_texture_limit`] for other limits.
#[cfg(feature = "glb-parse")]
pub fn rigged_glb(bytes: &[u8]) -> Result<(Scene, Rig)> {
    let (scene, mut rig) = import(bytes, 1024, &[], true)?;
    rig.finalize();
    Ok((scene, rig))
}

impl Rig {
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn from_packed_parts(
        humanoid: SmallMap<String, usize>,
        nodes: Vec<Node>,
        order: Vec<(usize, Option<usize>)>,
        staged_worlds: Vec<Option<Mat4>>,
        palettes: Vec<Option<Palette>>,
        bindings: Vec<Binding>,
        draws: Vec<(usize, Option<usize>)>,
        expressions: Vec<VrmExpression>,
        look_at: Option<VrmLookAtConfig>,
        morph_target_names: SmallMap<usize, Vec<String>>,
        first_person_head_instances: Vec<usize>,
        first_person_head_ranges: Vec<(usize, usize)>,
        is_vrm0: bool,
        spring_bones: Option<VrmSpringBoneConfig>,
    ) -> Self {
        let mut rig = Self {
            humanoid,
            nodes,
            order,
            staged_worlds,
            palettes,
            bindings,
            draws,
            expressions,
            look_at,
            morph_target_names,
            first_person_head_instances,
            first_person_head_ranges,
            is_vrm0,
            ..Self::default()
        };
        rig.finalize();
        if let Some(sb) = spring_bones {
            rig.set_spring_bones(sb);
        }
        rig
    }

    pub(crate) fn finalize(&mut self) {
        let mut entries: Vec<(usize, Palette)> = Vec::new();
        for (skin, pal) in std::mem::take(&mut self.palettes).into_iter().enumerate() {
            if let Some(p) = pal {
                entries.push((skin, p));
            }
        }

        let max_skin = entries.last().map_or(0, |&(skin, _)| skin + 1);
        self.skin_to_slot = vec![usize::MAX; max_skin];
        self.palette_list = Vec::with_capacity(entries.len());
        for (skin, palette) in entries {
            let slot = self.palette_list.len();
            self.skin_to_slot[skin] = slot;
            self.palette_list.push(palette);
        }
        for binding in &mut self.bindings {
            binding.palette_slot = self.skin_to_slot[binding.skin];
        }

        let node_count = self.nodes.len();
        self.base_node_count = node_count;
        self.committed_worlds = vec![Mat4::IDENTITY; node_count];
        for (dst, src) in self.committed_worlds.iter_mut().zip(&self.staged_worlds) {
            if let Some(world) = src {
                *dst = *world;
            }
        }
        self.scratch_worlds = vec![Mat4::IDENTITY; node_count];
        self.staged_worlds = Vec::new();

        self.node_parents = vec![None; node_count];
        for &(id, parent) in &self.order {
            if id < node_count {
                self.node_parents[id] = parent;
            }
        }
        self.rest_translations = Vec::with_capacity(node_count);
        self.rest_rotations = Vec::with_capacity(node_count);
        self.rest_scales = Vec::with_capacity(node_count);
        for node in &self.nodes {
            let (t, r, s) = decompose_rest_trs(node);
            self.rest_translations.push(t);
            self.rest_rotations.push(r);
            self.rest_scales.push(s);
        }
        self.current_translations = self.rest_translations.clone();
        self.current_scales = self.rest_scales.clone();
        self.has_trs_overrides = false;
        self.rest_world_rotations = vec![Quat::IDENTITY; node_count];
        for &(id, parent) in &self.order {
            if id < node_count {
                let p_rot = parent
                    .and_then(|p| self.rest_world_rotations.get(p).copied())
                    .unwrap_or(Quat::IDENTITY);
                self.rest_world_rotations[id] = (p_rot * self.rest_rotations[id]).normalize();
            }
        }
        self.hips_rest_height = self
            .humanoid
            .get("hips")
            .and_then(|&id| self.committed_worlds.get(id))
            .map_or(1.0, |m| {
                let y = m.w_axis.y.abs();
                if y.is_finite() && y > 0.05 { y } else { 1.0 }
            });
        self.current_rotations = self.rotations();
        self.rebuild_spring_solver_from_rest();

        self.node_cache = build_node_cache(&self.order, &self.nodes);
        self.overflow_safe = is_overflow_safe(&self.node_cache, &self.palette_list, node_count);
        self.has_rigid_draws = self.draws.iter().any(|&(_, node)| node.is_some());

        let mut active_per_slot: Vec<Vec<bool>> = self
            .palette_list
            .iter()
            .map(|p| vec![false; p.matrices.len()])
            .collect();
        for binding in &self.bindings {
            let used = &mut active_per_slot[binding.palette_slot];
            for inf in binding.influences.iter() {
                for (joint, weight) in inf.joints.into_iter().zip(inf.weights) {
                    if weight > 0.0 {
                        let idx = usize::from(joint);
                        if idx < used.len() {
                            used[idx] = true;
                        }
                    }
                }
            }
        }
        self.gpu_ok = !self.bindings.is_empty()
            && self.bindings.iter().all(|b| !b.flat && b.weighted)
            && active_per_slot.iter().all(|used| {
                let active = used.iter().filter(|&&flag| flag).count();
                (1..=Self::GPU_MAX_JOINTS).contains(&active)
            });
    }

    /// VRM 0.x or VRM 1.0 humanoid bone names mapped to authored node indices.
    #[must_use]
    pub fn humanoid(&self) -> &SmallMap<String, usize> {
        &self.humanoid
    }

    /// Rest rotations as packed x, y, z, w values. Allocate once and edit in place.
    /// Matrix-authored nodes use an identity placeholder and cannot be rotated.
    #[must_use]
    pub fn rotations(&self) -> Vec<f32> {
        self.nodes
            .iter()
            .flat_map(|node| node.rotation.unwrap_or(Quat::IDENTITY.to_array()))
            .collect()
    }

    /// Names may be empty or repeated. Use node indices as stable identities.
    #[must_use]
    pub fn names(&self) -> Vec<String> {
        self.nodes.iter().map(|node| node.name.clone()).collect()
    }

    /// Geometry indices that need a vertex upload after a pose.
    pub fn skinned_geometries(&self) -> impl Iterator<Item = usize> + '_ {
        self.bindings.iter().map(|binding| binding.geometry)
    }

    // A 16 KiB uniform buffer can hold this many 4x4 matrices.
    pub(crate) const GPU_MAX_JOINTS: usize = 256;

    pub(crate) fn gpu_compatible(&self) -> bool {
        self.gpu_ok
    }

    pub(crate) fn can_defer_gpu_pose(&self) -> bool {
        self.gpu_ok && !self.has_rigid_draws && self.overflow_safe && !self.has_trs_overrides
    }

    /// Authored local instance indices annotated `ThirdPersonOnly` or classified all-head
    /// by `VrmFirstPersonMode::Auto`.
    #[must_use]
    pub fn first_person_head_instances(&self) -> &[usize] {
        &self.first_person_head_instances
    }

    /// `(local_geometry, body_index_count)` index-range partitions for combined body+head
    /// `VrmFirstPersonMode::Auto` meshes (body triangles live in `0..body_index_count`).
    #[must_use]
    pub fn first_person_head_ranges(&self) -> &[(usize, usize)] {
        &self.first_person_head_ranges
    }

    /// Body-only index count for `local_geom` if it was partitioned by `VrmFirstPersonMode::Auto`.
    #[must_use]
    #[allow(dead_code)]
    pub(crate) fn first_person_body_index_count(&self, local_geom: usize) -> Option<usize> {
        self.first_person_head_ranges
            .iter()
            .find_map(|&(g, cnt)| (g == local_geom).then_some(cnt))
    }

    /// Whether this rig was imported from VRM 0.x (`extensions.VRM`).
    #[must_use]
    pub const fn is_vrm0(&self) -> bool {
        self.is_vrm0
    }

    /// Parent node index in the authored glTF hierarchy (`None` for roots).
    #[must_use]
    #[allow(dead_code)]
    pub(crate) fn node_parent(&self, node: usize) -> Option<usize> {
        self.node_parents.get(node).copied().flatten()
    }

    /// Authored rest local transform matrix of `node`.
    #[must_use]
    #[allow(dead_code)]
    pub(crate) fn node_local_rest(&self, node: usize) -> Mat4 {
        let Some(nd) = self.nodes.get(node) else {
            return Mat4::IDENTITY;
        };
        if let Some(m) = nd.matrix {
            return Mat4::from_cols_array(&m);
        }
        let t = Vec3::from_array(nd.translation.unwrap_or([0.0; 3]));
        let r = Quat::from_array(nd.rotation.unwrap_or([0.0, 0.0, 0.0, 1.0])).normalize();
        let s = Vec3::from_array(nd.scale.unwrap_or([1.0; 3]));
        Mat4::from_scale_rotation_translation(s, r, t)
    }

    /// Optional parsed `VrmSpringBoneConfig` attached to this rig.
    #[must_use]
    #[allow(dead_code)]
    pub(crate) fn spring_bones_config(&self) -> Option<&VrmSpringBoneConfig> {
        self.spring_bones.as_ref()
    }

    /// Append unmatched outfit `SpringBone` chain/collider nodes onto this live rig (parented to
    /// their nearest matched actor ancestor) and merge outfit spring chains/colliders into this
    /// rig's live `SpringBoneSolver`. Updates `bone_map` in place with newly added node indices
    /// and returns an ownership tag for clean teardown in [`Self::detach_sidecar_spring_bones`].
    #[allow(dead_code, clippy::too_many_lines)]
    #[inline(never)]
    pub(crate) fn append_sidecar_spring_bones(
        &mut self,
        outfit: &Self,
        bone_map: &mut [Option<usize>],
    ) -> Option<u32> {
        let outfit_sb = outfit.spring_bones.as_ref()?;
        if outfit_sb.chains.is_empty() && outfit_sb.colliders.is_empty() {
            return None;
        }
        self.next_sidecar_tag = self.next_sidecar_tag.wrapping_add(1).max(1);
        let tag = self.next_sidecar_tag;
        // Mark all outfit nodes needed by spring chains, centers, or colliders, plus unmatched
        // ancestors up to the nearest matched actor bone.
        let on = outfit.nodes.len();
        let mut needed = vec![false; on];
        let mut mark_with_ancestors = |mut cur: usize| {
            let mut hops = 0usize;
            while cur < on && hops <= on {
                if bone_map.get(cur).copied().flatten().is_some() || needed[cur] {
                    break;
                }
                needed[cur] = true;
                let Some(p) = outfit.node_parent(cur) else {
                    break;
                };
                cur = p;
                hops += 1;
            }
        };
        for col in &outfit_sb.colliders {
            mark_with_ancestors(col.node);
        }
        for ch in &outfit_sb.chains {
            if let Some(c) = ch.center {
                mark_with_ancestors(c);
            }
            for j in &ch.joints {
                mark_with_ancestors(j.node);
            }
        }
        // Ensure current pose buffers match current node count before extending.
        let prev_n = self.nodes.len();
        if self.current_rotations.len() != 4 * prev_n {
            self.current_rotations = self.rotations();
        }
        if self.current_translations.len() != prev_n {
            self.current_translations
                .clone_from(&self.rest_translations);
        }
        if self.current_scales.len() != prev_n {
            self.current_scales.clone_from(&self.rest_scales);
        }
        if self.committed_worlds.len() != prev_n {
            self.committed_worlds.resize(prev_n, Mat4::IDENTITY);
        }
        // Walk outfit nodes in topological order (`outfit.order`) so parents are added before children.
        let fallback_hips = self.humanoid.get("hips").copied().unwrap_or(0);
        for &(o_idx, o_parent) in &outfit.order {
            if o_idx >= on || !needed[o_idx] || bone_map[o_idx].is_some() {
                continue;
            }
            let mapped_parent = o_parent
                .and_then(|p| bone_map.get(p).copied().flatten())
                .or_else(|| (prev_n > 0).then_some(fallback_hips));
            let new_idx = self.nodes.len();
            let lt = outfit.rest_translations[o_idx];
            let lr = outfit.rest_rotations[o_idx];
            let ls = outfit.rest_scales[o_idx];
            let parent_mat = mapped_parent
                .and_then(|p| self.committed_worlds.get(p).copied())
                .unwrap_or(Mat4::IDENTITY);
            let parent_rot = mapped_parent
                .and_then(|p| self.rest_world_rotations.get(p).copied())
                .unwrap_or(Quat::IDENTITY);
            self.nodes.push(outfit.nodes[o_idx].clone());
            self.order.push((new_idx, mapped_parent));
            self.node_parents.push(mapped_parent);
            self.rest_translations.push(lt);
            self.rest_rotations.push(lr);
            self.rest_scales.push(ls);
            self.current_translations.push(lt);
            self.current_scales.push(ls);
            self.current_rotations.extend_from_slice(&lr.to_array());
            self.rest_world_rotations
                .push((parent_rot * lr).normalize());
            let world_m = parent_mat * outfit.node_local_rest(o_idx);
            self.committed_worlds.push(world_m);
            self.scratch_worlds.push(world_m);
            bone_map[o_idx] = Some(new_idx);
        }
        if self.nodes.len() > prev_n {
            self.sidecar_spring_node_blocks
                .push((tag, prev_n, self.nodes.len() - prev_n));
            self.node_cache = build_node_cache(&self.order, &self.nodes);
            self.overflow_safe =
                is_overflow_safe(&self.node_cache, &self.palette_list, self.nodes.len());
        }
        // Merge outfit colliders and chains into this actor's spring bone config with exact
        // old-to-new collider index remapping so skipped unmapped colliders never shift indices.
        let mut merged = self.spring_bones.take().unwrap_or_default();
        self.spring_col_owners.resize(merged.colliders.len(), None);
        self.spring_chain_owners.resize(merged.chains.len(), None);
        let col_offset = merged.colliders.len();
        let mut old_to_new_col: Vec<Option<usize>> = Vec::with_capacity(outfit_sb.colliders.len());
        for col in &outfit_sb.colliders {
            if let Some(mapped_n) = bone_map.get(col.node).copied().flatten() {
                let new_ci = merged.colliders.len();
                merged.colliders.push(SpringCollider {
                    node: mapped_n,
                    shape: col.shape,
                });
                self.spring_col_owners.push(Some(tag));
                old_to_new_col.push(Some(new_ci));
            } else {
                old_to_new_col.push(None);
            }
        }
        for ch in &outfit_sb.chains {
            let mut joints = Vec::with_capacity(ch.joints.len());
            for j in &ch.joints {
                if let Some(mapped_n) = bone_map.get(j.node).copied().flatten() {
                    let mut nj = *j;
                    nj.node = mapped_n;
                    joints.push(nj);
                }
            }
            if joints.is_empty() {
                continue;
            }
            let center = ch.center.and_then(|c| bone_map.get(c).copied().flatten());
            let mut collider_indices = Vec::with_capacity(ch.collider_indices.len() + col_offset);
            for &ci in &ch.collider_indices {
                if let Some(Some(mapped)) = old_to_new_col.get(ci)
                    && !collider_indices.contains(mapped)
                {
                    collider_indices.push(*mapped);
                }
            }
            // Include base actor's body colliders so outfit fabrics collide with the body.
            for host_ci in 0..col_offset {
                if self
                    .spring_col_owners
                    .get(host_ci)
                    .copied()
                    .flatten()
                    .is_none()
                    && !collider_indices.contains(&host_ci)
                {
                    collider_indices.push(host_ci);
                }
            }
            merged.chains.push(super::SpringChain {
                name: ch.name.clone(),
                joints,
                collider_indices,
                center,
            });
            self.spring_chain_owners.push(Some(tag));
        }
        if !merged.is_empty() {
            self.spring_bones = Some(merged);
            self.rebuild_spring_solver_from_rest();
        }
        Some(tag)
    }

    /// Remove sidecar outfit spring chains, colliders, and trailing appended nodes owned by `tag`
    /// (or all sidecar outfits when `tag` is `None`).
    #[allow(dead_code)]
    #[inline(never)]
    pub(crate) fn detach_sidecar_spring_bones(&mut self, tag: Option<u32>) {
        let should_remove = |owner: Option<u32>| match tag {
            Some(t) => owner == Some(t),
            None => owner.is_some(),
        };
        if let Some(mut cfg) = self.spring_bones.take() {
            self.spring_col_owners.resize(cfg.colliders.len(), None);
            self.spring_chain_owners.resize(cfg.chains.len(), None);
            let mut col_remap = vec![None; cfg.colliders.len()];
            let mut dst = 0usize;
            for (i, remap) in col_remap.iter_mut().enumerate() {
                if !should_remove(self.spring_col_owners[i]) {
                    *remap = Some(dst);
                    cfg.colliders.swap(dst, i);
                    self.spring_col_owners.swap(dst, i);
                    dst += 1;
                }
            }
            cfg.colliders.truncate(dst);
            self.spring_col_owners.truncate(dst);
            let mut c_dst = 0usize;
            for i in 0..cfg.chains.len() {
                if !should_remove(self.spring_chain_owners[i]) {
                    cfg.chains[i].collider_indices.retain_mut(|ci| {
                        if let Some(Some(mapped)) = col_remap.get(*ci) {
                            *ci = *mapped;
                            true
                        } else {
                            false
                        }
                    });
                    cfg.chains.swap(c_dst, i);
                    self.spring_chain_owners.swap(c_dst, i);
                    c_dst += 1;
                }
            }
            cfg.chains.truncate(c_dst);
            self.spring_chain_owners.truncate(c_dst);
            if !cfg.is_empty() {
                self.spring_bones = Some(cfg);
            }
        }
        match tag {
            Some(t) => self
                .sidecar_spring_node_blocks
                .retain(|&(bt, _, _)| bt != t),
            None => self.sidecar_spring_node_blocks.clear(),
        }
        let base_n = self.base_node_count.min(self.nodes.len());
        let keep_n = self
            .sidecar_spring_node_blocks
            .iter()
            .map(|&(_, s, c)| s + c)
            .max()
            .unwrap_or(base_n)
            .max(base_n);
        if keep_n < self.nodes.len() {
            self.nodes.truncate(keep_n);
            self.order.retain(|&(id, _)| id < keep_n);
            self.node_parents.truncate(keep_n);
            self.rest_translations.truncate(keep_n);
            self.rest_rotations.truncate(keep_n);
            self.rest_scales.truncate(keep_n);
            self.current_translations.truncate(keep_n);
            self.current_scales.truncate(keep_n);
            self.current_rotations.truncate(4 * keep_n);
            self.rest_world_rotations.truncate(keep_n);
            self.committed_worlds.truncate(keep_n);
            self.scratch_worlds.truncate(keep_n);
            self.node_cache = build_node_cache(&self.order, &self.nodes);
            self.overflow_safe =
                is_overflow_safe(&self.node_cache, &self.palette_list, self.nodes.len());
        }
        self.rebuild_spring_solver_from_rest();
    }

    fn compute_rest_worlds(&self) -> Vec<Mat4> {
        let n = self.nodes.len();
        let mut worlds = vec![Mat4::IDENTITY; n];
        for &(id, parent) in &self.order {
            if id >= n {
                continue;
            }
            let local = self.node_local_rest(id);
            worlds[id] = match parent {
                Some(p) if p < n => worlds[p] * local,
                _ => local,
            };
        }
        worlds
    }

    fn rebuild_spring_solver_from_rest(&mut self) {
        let Some(cfg) = self.spring_bones.as_ref().filter(|c| !c.is_empty()) else {
            self.spring_solver = None;
            return;
        };
        if self.nodes.is_empty() || self.node_parents.len() != self.nodes.len() {
            self.spring_solver = None;
            return;
        }
        let rest_worlds = self.compute_rest_worlds();
        let mut solver = SpringBoneSolver::new(cfg.clone(), &rest_worlds, &self.node_parents);
        if self.committed_worlds.len() == self.nodes.len() {
            solver.reset(&self.committed_worlds);
        }
        self.spring_solver = Some(solver);
    }

    /// Re-evaluate `committed_worlds` directly from `current_rotations`/`current_translations`/`current_scales`.
    pub(crate) fn eval_current_worlds(&mut self) {
        let n = self.nodes.len();
        if self.current_rotations.len() != 4 * n {
            self.current_rotations = self.rotations();
        }
        let rots = self.current_rotations.clone();
        self.eval_committed_worlds(&rots);
    }

    /// Rebase material indices inside VRM expression `material_color_binds` when appending into a `World`.
    pub(crate) fn rebase_materials(&mut self, offset: usize) {
        if offset == 0 {
            return;
        }
        for expr in &mut self.expressions {
            for mc in &mut expr.material_color_binds {
                if let Some(m) = &mut mc.material {
                    *m += offset;
                }
            }
        }
    }

    /// Set per-bone local translation and/or scale overrides (for hip bob, crouch, jump,
    /// ragdoll pelvis sync, or squash/stretch). Pass `None` to leave either unchanged.
    ///
    /// # Errors
    /// Rejects non-finite values or mismatched array lengths.
    pub fn apply_trs_arrays(
        &mut self,
        translations: Option<&[f32]>,
        scales: Option<&[f32]>,
    ) -> Result<()> {
        let n = self.nodes.len();
        let base_n = if self.base_node_count > 0 {
            self.base_node_count.min(n)
        } else {
            n
        };
        if self.current_translations.len() != n {
            self.current_translations
                .clone_from(&self.rest_translations);
        }
        if self.current_scales.len() != n {
            self.current_scales.clone_from(&self.rest_scales);
        }
        if let Some(ts) = translations {
            crate::scene::check(
                ts.len() == 3 * n || ts.len() == 3 * base_n,
                "expected 3 floats per node for translations",
            )?;
            crate::scene::check(
                ts.iter().all(|v| v.is_finite()),
                "non-finite bone translation",
            )?;
            let count = ts.len() / 3;
            for (dst, chunk) in self.current_translations[..count]
                .iter_mut()
                .zip(ts.chunks_exact(3))
            {
                *dst = Vec3::new(chunk[0], chunk[1], chunk[2]);
            }
            self.has_trs_overrides = true;
        }
        if let Some(ss) = scales {
            crate::scene::check(
                ss.len() == 3 * n || ss.len() == 3 * base_n,
                "expected 3 floats per node for scales",
            )?;
            crate::scene::check(ss.iter().all(|v| v.is_finite()), "non-finite bone scale")?;
            let count = ss.len() / 3;
            for (dst, chunk) in self.current_scales[..count]
                .iter_mut()
                .zip(ss.chunks_exact(3))
            {
                *dst = Vec3::new(chunk[0], chunk[1], chunk[2]);
            }
            self.has_trs_overrides = true;
        }
        Ok(())
    }

    /// Set local translation, rotation, and/or scale on a single node by authored index.
    ///
    /// # Errors
    /// Rejects out-of-range node indices, non-finite values, or invalid quaternions.
    pub fn set_bone_trs(
        &mut self,
        node_idx: usize,
        translation: Option<[f32; 3]>,
        rotation: Option<[f32; 4]>,
        scale: Option<[f32; 3]>,
    ) -> Result<()> {
        let n = self.nodes.len();
        crate::scene::check(node_idx < n, "bone node index out of range")?;
        if self.current_translations.len() != n {
            self.current_translations
                .clone_from(&self.rest_translations);
        }
        if self.current_scales.len() != n {
            self.current_scales.clone_from(&self.rest_scales);
        }
        if self.current_rotations.len() != 4 * n {
            self.current_rotations = self.rotations();
        }
        if let Some(t) = translation {
            crate::scene::check(
                t.iter().all(|v| v.is_finite()),
                "non-finite bone translation",
            )?;
            self.current_translations[node_idx] = Vec3::from_array(t);
            self.has_trs_overrides = true;
        }
        if let Some(r) = rotation {
            let q = Quat::from_array(r);
            crate::scene::check(
                q.is_finite() && q.length_squared() > 1e-8,
                "invalid bone quaternion",
            )?;
            let qn = q.normalize().to_array();
            self.current_rotations[4 * node_idx..4 * node_idx + 4].copy_from_slice(&qn);
        }
        if let Some(s) = scale {
            crate::scene::check(s.iter().all(|v| v.is_finite()), "non-finite bone scale")?;
            self.current_scales[node_idx] = Vec3::from_array(s);
            self.has_trs_overrides = true;
        }
        Ok(())
    }

    /// Apply VRM 1.0 normalized humanoid local rotations (and optional hips translation delta
    /// scaled by `hips_rest_height / source_hips_height`) matching `@pixiv/three-vrm` / VRMA.
    ///
    /// # Errors
    /// Rejects non-finite quaternions, non-finite hips delta, or mismatched slice lengths.
    pub fn set_normalized_humanoid_pose(
        &mut self,
        bone_names: &[&str],
        norm_quats: &[Quat],
        hips_delta: Option<Vec3>,
        source_hips_height: f32,
    ) -> Result<()> {
        crate::scene::check(
            bone_names.len() == norm_quats.len(),
            "bone_names and norm_quats length mismatch",
        )?;
        let n = self.nodes.len();
        if self.current_rotations.len() != 4 * n {
            self.current_rotations = self.rotations();
        }
        if self.current_translations.len() != n {
            self.current_translations
                .clone_from(&self.rest_translations);
        }
        for (&name, &q_in) in bone_names.iter().zip(norm_quats.iter()) {
            crate::scene::check(q_in.is_finite(), "non-finite normalized bone quaternion")?;
            let Some(&node_id) = self.humanoid.get(name) else {
                continue;
            };
            if node_id >= n {
                continue;
            }
            // VRM 0.x models face -Z (180 deg rotated around Y relative to VRM 1.0 / VRMA +Z):
            // conjugate by Ry(pi): (x, y, z, w) -> (-x, y, -z, w).
            let q_norm = if self.is_vrm0 {
                Quat::from_xyzw(-q_in.x, q_in.y, -q_in.z, q_in.w).normalize()
            } else {
                q_in.normalize()
            };
            let parent_rest_world = self
                .node_parents
                .get(node_id)
                .copied()
                .flatten()
                .and_then(|p| self.rest_world_rotations.get(p).copied())
                .unwrap_or(Quat::IDENTITY);
            let bone_rest_world = self
                .rest_world_rotations
                .get(node_id)
                .copied()
                .unwrap_or(Quat::IDENTITY);
            let q_raw = (parent_rest_world.inverse() * q_norm * bone_rest_world).normalize();
            self.current_rotations[4 * node_id..4 * node_id + 4].copy_from_slice(&q_raw.to_array());
        }
        if let Some(delta_in) = hips_delta {
            crate::scene::check(delta_in.is_finite(), "non-finite hips translation delta")?;
            if let Some(&hips_id) = self.humanoid.get("hips")
                && hips_id < n
            {
                let delta = if self.is_vrm0 {
                    Vec3::new(-delta_in.x, delta_in.y, -delta_in.z)
                } else {
                    delta_in
                };
                let ratio = if source_hips_height.is_finite() && source_hips_height > 0.05 {
                    self.hips_rest_height / source_hips_height
                } else {
                    1.0
                };
                // Convert actor-space hips delta into hips's parent local space (handles
                // rotated or scaled parent root nodes such as 0.01x/100x FBX/Blender rigs).
                let mut parent_chain = Vec::new();
                let mut cur = self.node_parents.get(hips_id).copied().flatten();
                while let Some(p) = cur {
                    parent_chain.push(p);
                    cur = self.node_parents.get(p).copied().flatten();
                }
                let mut parent_world = Mat4::IDENTITY;
                for &p in parent_chain.iter().rev() {
                    parent_world *= self.node_local_rest(p);
                }
                let inv_parent = parent_world.inverse();
                let scaled_delta = delta * ratio;
                let local_delta = if inv_parent.is_finite() {
                    inv_parent.transform_vector3(scaled_delta)
                } else {
                    scaled_delta
                };
                self.current_translations[hips_id] = self.rest_translations[hips_id] + local_delta;
                self.has_trs_overrides = true;
            }
        }
        Ok(())
    }

    /// Reset `SpringBone` Verlet tail histories to the current committed world transforms.
    pub fn reset_spring_bones(&mut self) {
        if let Some(solver) = self.spring_solver.as_mut() {
            solver.reset(&self.committed_worlds);
        }
    }

    /// Replace or append runtime `SpringBone` colliders (bust, thigh, skirt spheres/capsules).
    pub fn set_spring_colliders(&mut self, colliders: Vec<SpringCollider>, replace: bool) {
        if let Some(cfg) = self.spring_bones.as_mut() {
            if replace {
                cfg.colliders.clone_from(&colliders);
            } else {
                cfg.colliders.extend(colliders.iter().copied());
            }
            let all_ids: Vec<usize> = (0..cfg.colliders.len()).collect();
            for ch in &mut cfg.chains {
                ch.collider_indices.clone_from(&all_ids);
            }
        }
        if let Some(solver) = self.spring_solver.as_mut() {
            solver.set_colliders(colliders, replace);
        }
    }

    /// Update external gravity/wind force across all `SpringBone` chains on this rig.
    pub fn set_spring_gravity(&mut self, dir: [f32; 3], power: f32) {
        if let Some(cfg) = self.spring_bones.as_mut()
            && dir.iter().all(|v| v.is_finite())
            && power.is_finite()
        {
            let d = Vec3::from_array(dir);
            let unit = if d.length_squared() > 1e-8 {
                d.normalize().to_array()
            } else {
                [0.0, -1.0, 0.0]
            };
            let p = power.max(0.0);
            for ch in &mut cfg.chains {
                for j in &mut ch.joints {
                    j.gravity_dir = unit;
                    j.gravity_power = p;
                }
            }
        }
        if let Some(solver) = self.spring_solver.as_mut() {
            solver.set_gravity(dir, power);
        }
    }

    /// Set a named VRM expression weight (`0.0..=1.0`, snapped to `0`/`1` when `is_binary`).
    pub fn set_expression_weight(&mut self, name: &str, weight: f32) {
        let clamped = if weight.is_finite() {
            weight.clamp(0.0, 1.0)
        } else {
            0.0
        };
        if clamped <= 0.0 {
            self.expression_weights.remove(name);
        } else {
            self.expression_weights.insert(name.to_owned(), clamped);
        }
    }

    /// Clear all active VRM expression weights.
    pub fn clear_expressions(&mut self) {
        self.expression_weights.clear();
    }

    fn expression_weight_for(&self, expr: &VrmExpression) -> f32 {
        let mut raw = self
            .expression_weights
            .get(&expr.name)
            .copied()
            .unwrap_or(0.0);
        if raw <= 0.0
            && let Some(p) = expr.preset.as_deref()
        {
            raw = self.expression_weights.get(p).copied().unwrap_or(0.0);
        }
        if expr.is_binary {
            if raw >= 0.5 { 1.0 } else { 0.0 }
        } else {
            raw.clamp(0.0, 1.0)
        }
    }

    /// Compute `(blink_mult, look_at_mult, mouth_mult)` suppression multipliers from active
    /// VRM 1.0 `overrideBlink` / `overrideLookAt` / `overrideMouth` expressions (additive blend).
    #[must_use]
    pub fn expression_override_multipliers(&self) -> (f32, f32, f32) {
        let mut blink = (false, 0.0_f32);
        let mut look_at = (false, 0.0_f32);
        let mut mouth = (false, 0.0_f32);
        let apply = |acc: &mut (bool, f32), mode: Option<&str>, w: f32| {
            if w <= 0.0 {
                return;
            }
            match mode {
                Some("block") => acc.0 = true,
                Some("blend") => acc.1 += w,
                _ => {}
            }
        };
        for expr in &self.expressions {
            let w = self.expression_weight_for(expr);
            apply(&mut blink, expr.override_blink.as_deref(), w);
            apply(&mut look_at, expr.override_look_at.as_deref(), w);
            apply(&mut mouth, expr.override_mouth.as_deref(), w);
        }
        let finish = |(blocked, sum): (bool, f32)| -> f32 {
            if blocked {
                0.0
            } else {
                (1.0 - sum).clamp(0.0, 1.0)
            }
        };
        (finish(blink), finish(look_at), finish(mouth))
    }

    /// Evaluate all active VRM expressions (respecting `is_binary` and `overrideBlink` /
    /// `overrideLookAt` / `overrideMouth`) into per-geometry morph weight vectors and
    /// material color bind updates `(material_opt, material_name_opt, kind, target_value, weight)`.
    #[must_use]
    #[allow(clippy::type_complexity)]
    pub fn evaluate_expressions(
        &self,
    ) -> (
        SmallMap<usize, Vec<f32>>,
        Vec<(Option<usize>, Option<String>, String, [f32; 4], f32)>,
    ) {
        let (blink_m, look_m, mouth_m) = self.expression_override_multipliers();
        let mut geom_weights: SmallMap<usize, Vec<f32>> = SmallMap::new();
        let mut mat_binds = Vec::new();
        for expr in &self.expressions {
            let mut w = self.expression_weight_for(expr);
            if w <= 0.0 {
                continue;
            }
            let key = expr.preset.as_deref().unwrap_or(expr.name.as_str());
            if matches!(
                key,
                "blink" | "blinkLeft" | "blinkRight" | "blink_l" | "blink_r"
            ) {
                w *= blink_m;
            } else if matches!(key, "lookUp" | "lookDown" | "lookLeft" | "lookRight") {
                w *= look_m;
            } else if matches!(
                key,
                "aa" | "ih" | "ou" | "ee" | "oh" | "a" | "i" | "u" | "e" | "o"
            ) {
                w *= mouth_m;
            }
            if w <= 0.0 {
                continue;
            }
            for bind in &expr.binds {
                if let Some(g) = bind.geometry {
                    let vec = geom_weights.entry(g).or_default();
                    if vec.len() <= bind.index {
                        vec.resize(bind.index + 1, 0.0);
                    }
                    vec[bind.index] = (vec[bind.index] + w * bind.weight).clamp(0.0, 1.0);
                }
            }
            for mc in &expr.material_color_binds {
                mat_binds.push((
                    mc.material,
                    mc.material_name.clone(),
                    mc.kind.clone(),
                    mc.target_value,
                    w,
                ));
            }
        }
        (geom_weights, mat_binds)
    }

    /// Drive VRM `lookAt` eye gaze from yaw and pitch angles in degrees. Returns `true` when eye
    /// bone rotations were updated (bone mode) or `false` when expression weights were updated.
    pub fn apply_look_at_angles(&mut self, yaw_deg: f32, pitch_deg: f32) -> bool {
        if !yaw_deg.is_finite() || !pitch_deg.is_finite() {
            return false;
        }
        let cfg = self.look_at.clone().unwrap_or_default();
        let map_curve = |deg: f32, r: super::vrm::VrmLookAtRangeMap| -> f32 {
            let max_in = r.input_max_value.abs().max(1e-3);
            (deg.abs() / max_in).clamp(0.0, 1.0) * r.output_scale
        };
        if cfg.kind.eq_ignore_ascii_case("expression") {
            // In expression mode, write raw unscaled gaze weights here so `evaluate_expressions`
            // applies `overrideLookAt` exactly ONCE (no double-suppression).
            self.look_at_yaw_deg = yaw_deg;
            self.look_at_pitch_deg = pitch_deg;
            let left_w = if yaw_deg > 0.0 {
                map_curve(yaw_deg, cfg.horizontal_outer).clamp(0.0, 1.0)
            } else {
                0.0
            };
            let right_w = if yaw_deg < 0.0 {
                map_curve(-yaw_deg, cfg.horizontal_outer).clamp(0.0, 1.0)
            } else {
                0.0
            };
            let up_w = if pitch_deg > 0.0 {
                map_curve(pitch_deg, cfg.vertical_up).clamp(0.0, 1.0)
            } else {
                0.0
            };
            let down_w = if pitch_deg < 0.0 {
                map_curve(-pitch_deg, cfg.vertical_down).clamp(0.0, 1.0)
            } else {
                0.0
            };
            self.set_expression_weight("lookLeft", left_w);
            self.set_expression_weight("lookRight", right_w);
            self.set_expression_weight("lookUp", up_w);
            self.set_expression_weight("lookDown", down_w);
            return false;
        }
        let (_, look_mult, _) = self.expression_override_multipliers();
        let eff_yaw = yaw_deg * look_mult;
        let eff_pitch = pitch_deg * look_mult;
        self.look_at_yaw_deg = eff_yaw;
        self.look_at_pitch_deg = eff_pitch;
        let pitch_rad = if eff_pitch >= 0.0 {
            map_curve(eff_pitch, cfg.vertical_up).to_radians()
        } else {
            -map_curve(-eff_pitch, cfg.vertical_down).to_radians()
        };
        let left_yaw_rad = if eff_yaw >= 0.0 {
            map_curve(eff_yaw, cfg.horizontal_outer).to_radians()
        } else {
            -map_curve(-eff_yaw, cfg.horizontal_inner).to_radians()
        };
        let right_yaw_rad = if eff_yaw >= 0.0 {
            map_curve(eff_yaw, cfg.horizontal_inner).to_radians()
        } else {
            -map_curve(-eff_yaw, cfg.horizontal_outer).to_radians()
        };
        let n = self.nodes.len();
        if self.current_rotations.len() != 4 * n {
            self.current_rotations = self.rotations();
        }
        let mut rotated = false;
        for (bone_name, yaw_r) in [("leftEye", left_yaw_rad), ("rightEye", right_yaw_rad)] {
            if let Some(&id) = self.humanoid.get(bone_name)
                && id < n
            {
                let q_vrm1 = Quat::from_rotation_y(yaw_r) * Quat::from_rotation_x(-pitch_rad);
                let delta = if self.is_vrm0 {
                    Quat::from_xyzw(-q_vrm1.x, q_vrm1.y, -q_vrm1.z, q_vrm1.w)
                } else {
                    q_vrm1
                };
                let q = (self.rest_rotations[id] * delta).normalize();
                self.current_rotations[4 * id..4 * id + 4].copy_from_slice(&q.to_array());
                rotated = true;
            }
        }
        rotated
    }

    /// Aim VRM `lookAt` gaze at a world-space point `target_world` given the actor's world placement.
    ///
    /// # Errors
    /// Rejects non-finite target coordinates or singular actor placement matrices.
    pub fn apply_look_at_world(
        &mut self,
        target_world: Vec3,
        actor_placement: Mat4,
    ) -> Result<bool> {
        crate::scene::check(target_world.is_finite(), "non-finite lookAt target")?;
        let cfg = self.look_at.clone().unwrap_or_default();
        let head_node = cfg
            .first_person_bone
            .or_else(|| self.humanoid.get("head").copied())
            .unwrap_or(0);
        let head_world = actor_placement
            * self
                .committed_worlds
                .get(head_node)
                .copied()
                .unwrap_or(Mat4::IDENTITY);
        let inv_head = head_world.inverse();
        crate::scene::check(inv_head.is_finite(), "singular head transform for lookAt")?;
        let local_target =
            inv_head.transform_point3(target_world) - Vec3::from_array(cfg.offset_from_head);
        let default_fwd = if self.is_vrm0 { Vec3::NEG_Z } else { Vec3::Z };
        let dir = local_target.try_normalize().unwrap_or(default_fwd);
        let (fwd, left) = if self.is_vrm0 {
            (-dir.z, -dir.x)
        } else {
            (dir.z, dir.x)
        };
        let yaw_deg = left.atan2(fwd).to_degrees();
        let horiz = (dir.x * dir.x + dir.z * dir.z).sqrt().max(1e-5);
        let pitch_deg = dir.y.atan2(horiz).to_degrees();
        Ok(self.apply_look_at_angles(yaw_deg, pitch_deg))
    }

    pub(crate) fn has_rigid_draws(&self) -> bool {
        self.has_rigid_draws
    }

    /// Actor-local geometry, source skin ID, unposed vertices and raw weights.
    /// As in CPU skinning, divide each weight by the vertex sum before use.
    pub(crate) fn gpu_bindings(
        &self,
    ) -> impl Iterator<Item = (usize, usize, &[Vertex], &[Influence])> {
        self.bindings.iter().map(|b| {
            (
                b.geometry,
                b.skin,
                b.rest.as_slice(),
                b.influences.as_slice(),
            )
        })
    }

    /// Last committed world transform for `node_idx`, if in range.
    #[allow(dead_code)]
    #[must_use]
    pub(crate) fn committed_world(&self, node_idx: usize) -> Option<Mat4> {
        self.committed_worlds.get(node_idx).copied()
    }

    /// Number of authored `glTF` nodes in this rig.
    #[allow(dead_code)]
    #[must_use]
    pub(crate) fn node_count(&self) -> usize {
        self.nodes.len()
    }

    /// Parsed VRM 0.x `blendShapeMaster` / VRM 1.0 `VRMC_vrm.expressions` bindings.
    #[must_use]
    pub fn expressions(&self) -> &[VrmExpression] {
        &self.expressions
    }

    /// Parsed VRM 0.x `firstPerson.lookAt*` / VRM 1.0 `VRMC_vrm.lookAt` configuration.
    #[must_use]
    pub fn look_at(&self) -> Option<&VrmLookAtConfig> {
        self.look_at.as_ref()
    }

    /// Per-geometry authored morph target names (`mesh.extras.targetNames`), keyed by scene geometry ID.
    #[must_use]
    pub fn morph_target_names(&self) -> &SmallMap<usize, Vec<String>> {
        &self.morph_target_names
    }

    /// Latest committed local-to-actor world matrices for every node in authored glTF node order.
    #[must_use]
    pub fn node_worlds(&self) -> &[Mat4] {
        &self.committed_worlds
    }

    /// Rebase geometry indices inside VRM expressions and `morph_target_names` by `offset`
    /// when appending this rig into a multi-actor [`crate::World`].
    pub(crate) fn rebase_geometries(&mut self, offset: usize) {
        if offset == 0 {
            return;
        }
        for expr in &mut self.expressions {
            for bind in &mut expr.binds {
                if let Some(g) = &mut bind.geometry {
                    *g += offset;
                }
            }
        }
        let old = std::mem::take(&mut self.morph_target_names);
        for (g, names) in old {
            self.morph_target_names.insert(g + offset, names);
        }
    }

    /// Upper bound on source skin IDs addressable in this rig.
    #[allow(dead_code)]
    #[must_use]
    pub(crate) fn skin_count(&self) -> usize {
        self.skin_to_slot.len()
    }

    /// Return `(node_idx, inverse_bind_matrix)` for `(skin, orig_joint)` if valid.
    #[allow(dead_code)]
    #[must_use]
    pub(crate) fn skin_joint_bind(&self, skin: usize, orig_joint: usize) -> Option<(usize, Mat4)> {
        let &slot = self.skin_to_slot.get(skin)?;
        self.palette_list.get(slot)?.binds.get(orig_joint).copied()
    }

    /// Returns `true` when this rig has VRM `SpringBone` secondary-motion chains configured.
    #[must_use]
    pub fn has_spring_bones(&self) -> bool {
        self.spring_bones
            .as_ref()
            .is_some_and(|cfg| !cfg.is_empty())
    }

    /// Attach or replace VRM `SpringBone` secondary-motion chains on this rig.
    /// Eagerly constructs the solver from the true rest pose and resets Verlet tails to the
    /// current live pose so `reset_spring_bones` works immediately without baking animated poses.
    pub fn set_spring_bones(&mut self, config: VrmSpringBoneConfig) {
        if config.is_empty() {
            self.spring_bones = None;
            self.spring_col_owners.clear();
            self.spring_chain_owners.clear();
            self.spring_solver = None;
        } else {
            self.spring_col_owners = vec![None; config.colliders.len()];
            self.spring_chain_owners = vec![None; config.chains.len()];
            self.spring_bones = Some(config);
            if self.current_rotations.len() != 4 * self.nodes.len() {
                self.current_rotations = self.rotations();
            }
            self.rebuild_spring_solver_from_rest();
        }
    }

    #[must_use]
    pub(crate) fn current_rotations(&self) -> &[f32] {
        &self.current_rotations
    }

    /// Advance VRM `SpringBone` secondary-motion physics by `dt` seconds.
    ///
    /// Lazily initializes [`SpringBoneSolver`] from the current node world transforms and
    /// parent hierarchy, steps Verlet physics, updates committed world transforms and skin
    /// palettes, and updates CPU vertices only when the rig requires CPU skinning.
    ///
    /// # Errors
    /// Rejects mismatched `instances` or `geometries` layouts or non-finite skin transforms.
    pub fn step_spring_bones(
        &mut self,
        dt: f32,
        instances: &mut [crate::Instance],
        geometries: &mut [crate::Geometry],
    ) -> Result<bool> {
        let Some(config) = self.spring_bones.as_ref() else {
            return Ok(false);
        };
        if config.is_empty() {
            return Ok(false);
        }
        crate::scene::check(
            instances.len() == self.draws.len(),
            "rig instance count mismatch",
        )?;
        for (&(geometry, _), instance) in self.draws.iter().zip(instances.iter()) {
            crate::scene::check(
                geometry == instance.geometry && geometry < geometries.len(),
                "rig geometry mismatch",
            )?;
        }
        for binding in &self.bindings {
            crate::scene::check(
                geometries[binding.geometry].vertices.len() == binding.rest.len(),
                "rig vertex count mismatch",
            )?;
        }

        if self.current_rotations.len() != 4 * self.nodes.len() {
            self.current_rotations = self.rotations();
        }
        let solver = self.spring_solver.get_or_insert_with(|| {
            SpringBoneSolver::new(config.clone(), &self.committed_worlds, &self.node_parents)
        });

        let trans = if self.has_trs_overrides && self.current_translations.len() == self.nodes.len()
        {
            &self.current_translations
        } else {
            &self.rest_translations
        };
        let scales = if self.has_trs_overrides && self.current_scales.len() == self.nodes.len() {
            &self.current_scales
        } else {
            &self.rest_scales
        };
        let changed = solver.step(
            dt,
            &mut self.committed_worlds,
            &mut self.current_rotations,
            &self.node_parents,
            trans,
            &self.rest_rotations,
            scales,
        );
        if !changed {
            return Ok(false);
        }

        for palette in &mut self.palette_list {
            palette.stage_flat(&self.committed_worlds)?;
        }
        if !self.gpu_ok {
            for binding in &mut self.bindings {
                binding.stage(&self.palette_list[binding.palette_slot].staged)?;
            }
        }
        for palette in &mut self.palette_list {
            palette.commit();
        }
        if !self.gpu_ok {
            for binding in &self.bindings {
                let vertices = &mut geometries[binding.geometry].vertices;
                for (dest, src) in vertices.iter_mut().zip(&binding.scratch) {
                    dest.position = src.position;
                    dest.normal = src.normal;
                }
            }
        }
        if self.has_rigid_draws {
            for (&(_, node), instance) in self.draws.iter().zip(instances.iter_mut()) {
                if let Some(id) = node {
                    instance.transform = self.committed_worlds[id];
                }
            }
        }
        Ok(true)
    }

    /// Last committed pose for a skin ID from `gpu_bindings`, before actor placement.
    pub(crate) fn palette(&self, skin: usize) -> &[Mat4] {
        let slot = self.skin_to_slot[skin];
        &self.palette_list[slot].matrices
    }

    /// Skeleton node index backing `(skin, orig_joint)`.
    pub(crate) fn joint_node(&self, skin: usize, orig_joint: usize) -> usize {
        let slot = self.skin_to_slot[skin];
        self.palette_list[slot].binds[orig_joint].0
    }

    #[inline]
    fn joint_bind(&self, skin: usize, orig_joint: usize) -> (usize, Mat4) {
        let slot = self.skin_to_slot[skin];
        self.palette_list[slot].binds[orig_joint]
    }

    /// Validate a GPU-only pose for deferred evaluation without computing
    /// hierarchy or skin matrices yet.
    pub(crate) fn validate_deferred_gpu_pose(
        &self,
        instances: &[crate::Instance],
        geometries: &[crate::Geometry],
        local_rotations: &[f32],
    ) -> Result<()> {
        crate::scene::check(self.gpu_ok, "rig requires CPU skinning")?;
        let base_n = if self.base_node_count > 0 {
            self.base_node_count.min(self.nodes.len())
        } else {
            self.nodes.len()
        };
        crate::scene::check(
            local_rotations.len() == 4 * self.nodes.len() || local_rotations.len() == 4 * base_n,
            "expected one quaternion per node",
        )?;
        let rot_nodes = local_rotations.len() / 4;
        crate::scene::check(
            instances.len() == self.draws.len(),
            "rig instance count mismatch",
        )?;
        let nc = &self.node_cache;
        if !nc.has_matrix_node && nc.all_reachable {
            for chunk in local_rotations.chunks_exact(4) {
                let len_sq = Quat::from_slice(chunk).length_squared();
                crate::scene::check((len_sq - 1.0).abs() < 0.01, "invalid node quaternion")?;
            }
        } else {
            for node in &nc.nodes {
                let id = node.id as usize;
                if id >= rot_nodes {
                    continue;
                }
                let rotation = Quat::from_slice(&local_rotations[4 * id..4 * id + 4]);
                if node.matrix_idx == NO_MATRIX {
                    crate::scene::check(
                        (rotation.length_squared() - 1.0).abs() < 0.01,
                        "invalid node quaternion",
                    )?;
                } else {
                    crate::scene::check(rotation == Quat::IDENTITY, "cannot rotate a matrix node")?;
                }
            }
        }
        for (&(geometry, _), instance) in self.draws.iter().zip(instances.iter()) {
            crate::scene::check(
                geometry == instance.geometry && geometry < geometries.len(),
                "rig geometry mismatch",
            )?;
        }
        for binding in &self.bindings {
            crate::scene::check(
                geometries[binding.geometry].vertices.len() == binding.rest.len(),
                "rig vertex count mismatch",
            )?;
        }
        Ok(())
    }

    fn sync_current_rotations(&mut self, local_rotations: &[f32]) {
        let full_len = 4 * self.nodes.len();
        if self.current_rotations.len() != full_len {
            self.current_rotations = self.rotations();
        }
        let copy_len = local_rotations.len().min(full_len);
        self.current_rotations[..copy_len].copy_from_slice(&local_rotations[..copy_len]);
    }

    fn rotation_for_node(&self, id: usize, local_rotations: &[f32]) -> Quat {
        let start = 4 * id;
        if start + 4 <= local_rotations.len() {
            Quat::from_slice(&local_rotations[start..start + 4])
        } else if start + 4 <= self.current_rotations.len() {
            Quat::from_slice(&self.current_rotations[start..start + 4])
        } else {
            self.rest_rotations
                .get(id)
                .copied()
                .unwrap_or(Quat::IDENTITY)
        }
    }

    /// Evaluate the pre-validated deferred pose directly into `committed_worlds`.
    pub(crate) fn eval_committed_worlds(&mut self, local_rotations: &[f32]) {
        let rot_nodes = local_rotations.len() / 4;
        if !self.has_trs_overrides
            && !self.node_cache.has_matrix_node
            && self.node_cache.all_unit_scale
        {
            for idx in 0..self.node_cache.nodes.len() {
                let node = self.node_cache.nodes[idx];
                let id = node.id as usize;
                let q = if id < rot_nodes {
                    Quat::from_slice(&local_rotations[4 * id..4 * id + 4]).normalize()
                } else {
                    self.rotation_for_node(id, local_rotations).normalize()
                };
                let local = Mat4::from_rotation_translation(q, node.translation);
                self.committed_worlds[id] = if node.parent == NO_PARENT {
                    local
                } else {
                    self.committed_worlds[node.parent as usize] * local
                };
            }
        } else {
            let use_trs = self.has_trs_overrides
                && self.current_translations.len() == self.nodes.len()
                && self.current_scales.len() == self.nodes.len();
            for idx in 0..self.node_cache.nodes.len() {
                let node = self.node_cache.nodes[idx];
                let id = node.id as usize;
                let local = if node.matrix_idx == NO_MATRIX {
                    let q = if id < rot_nodes {
                        Quat::from_slice(&local_rotations[4 * id..4 * id + 4]).normalize()
                    } else {
                        self.rotation_for_node(id, local_rotations).normalize()
                    };
                    let t = if use_trs {
                        self.current_translations[id]
                    } else {
                        node.translation
                    };
                    let s = if use_trs {
                        self.current_scales[id]
                    } else {
                        node.scale
                    };
                    if !use_trs && node.unit_scale {
                        Mat4::from_rotation_translation(q, t)
                    } else {
                        Mat4::from_scale_rotation_translation(s, q, t)
                    }
                } else {
                    self.node_cache.matrices[node.matrix_idx as usize]
                };
                self.committed_worlds[id] = if node.parent == NO_PARENT {
                    local
                } else {
                    self.committed_worlds[node.parent as usize] * local
                };
            }
        }
        self.sync_current_rotations(local_rotations);
    }

    /// Compute projected joint matrices `(vp_root * world[node]) * inv_bind`
    /// for each `(skin_id, orig_joint_idx)` entry into `out`.
    /// When `entries` is grouped by skeleton node (as produced by
    /// `compact_actor_joints`), `vp_root * world[node]` runs once per unique node.
    #[cfg(feature = "extras")]
    pub(crate) fn write_projected_palette(
        &self,
        entries: &[(usize, usize)],
        vp_root: Mat4,
        out: &mut [Mat4],
    ) {
        debug_assert!(out.len() >= entries.len());
        let mut last_node = usize::MAX;
        let mut vp_world = Mat4::IDENTITY;
        for (&(skin, orig_joint), dst) in entries.iter().zip(out.iter_mut()) {
            let (node_id, inv_bind) = self.joint_bind(skin, orig_joint);
            if node_id != last_node {
                vp_world = vp_root * self.committed_worlds[node_id];
                last_node = node_id;
            }
            *dst = vp_world * inv_bind;
        }
    }

    /// Compute unprojected skin matrices `world[node] * inv_bind` for each
    /// `(skin_id, orig_joint_idx)` entry into `out`.
    pub(crate) fn write_skin_palette(&self, entries: &[(usize, usize)], out: &mut [Mat4]) {
        debug_assert!(out.len() >= entries.len());
        for (&(skin, orig_joint), dst) in entries.iter().zip(out.iter_mut()) {
            let (node_id, inv_bind) = self.joint_bind(skin, orig_joint);
            *dst = self.committed_worlds[node_id] * inv_bind;
        }
    }

    /// Apply absolute local rotations in [`Self::rotations`] order. The normal
    /// path reuses all buffers. It never reloads images or compounds a prior pose.
    /// Rigid nodes update their instance transforms. Skinned geometry is baked in
    /// world space and preserves any additional instance transform.
    ///
    /// # Errors
    /// Rejects invalid rotations, numeric overflow or incompatible scene layout.
    /// The caller's scene stays unchanged on any error.
    pub fn pose(&mut self, scene: &mut Scene, local_rotations: &[f32]) -> Result<()> {
        self.pose_parts(
            &mut scene.instances,
            &mut scene.geometries,
            local_rotations,
            Mat4::IDENTITY,
            Skinning::Cpu,
        )
    }

    #[allow(clippy::too_many_lines)]
    pub(crate) fn pose_parts(
        &mut self,
        instances: &mut [crate::Instance],
        geometries: &mut [crate::Geometry],
        local_rotations: &[f32],
        root: Mat4,
        skinning: Skinning,
    ) -> Result<()> {
        crate::scene::check(
            skinning == Skinning::Cpu || self.gpu_ok,
            "rig requires CPU skinning",
        )?;
        let base_n = if self.base_node_count > 0 {
            self.base_node_count.min(self.nodes.len())
        } else {
            self.nodes.len()
        };
        crate::scene::check(
            local_rotations.len() == 4 * self.nodes.len() || local_rotations.len() == 4 * base_n,
            "expected one quaternion per node",
        )?;
        crate::scene::check(
            instances.len() == self.draws.len(),
            "rig instance count mismatch",
        )?;

        let rot_nodes = local_rotations.len() / 4;
        let use_trs = self.has_trs_overrides
            && self.current_translations.len() == self.nodes.len()
            && self.current_scales.len() == self.nodes.len();
        for idx in 0..self.node_cache.nodes.len() {
            let node = self.node_cache.nodes[idx];
            let id = node.id as usize;
            let rotation = self.rotation_for_node(id, local_rotations);
            let local = if node.matrix_idx == NO_MATRIX {
                if id < rot_nodes {
                    crate::scene::check(
                        (rotation.length_squared() - 1.0).abs() < 0.01,
                        "invalid node quaternion",
                    )?;
                }
                let q = rotation.normalize();
                let t = if use_trs {
                    self.current_translations[id]
                } else {
                    node.translation
                };
                let s = if use_trs {
                    self.current_scales[id]
                } else {
                    node.scale
                };
                if !use_trs && node.unit_scale {
                    Mat4::from_rotation_translation(q, t)
                } else {
                    Mat4::from_scale_rotation_translation(s, q, t)
                }
            } else {
                if id < rot_nodes {
                    crate::scene::check(rotation == Quat::IDENTITY, "cannot rotate a matrix node")?;
                }
                self.node_cache.matrices[node.matrix_idx as usize]
            };
            let world = if node.parent == NO_PARENT {
                local
            } else {
                self.scratch_worlds[node.parent as usize] * local
            };
            crate::scene::check(world.is_finite(), "non-finite node transform")?;
            self.scratch_worlds[id] = world;
        }

        for (&(geometry, node), instance) in self.draws.iter().zip(instances.iter()) {
            crate::scene::check(
                geometry == instance.geometry && geometry < geometries.len(),
                "rig geometry mismatch",
            )?;
            if let Some(id) = node {
                let world = self.scratch_worlds[id];
                crate::scene::check(
                    crate::scene::affine(world) && crate::scene::affine(root * world),
                    "invalid rigid transform",
                )?;
            }
        }

        for palette in &mut self.palette_list {
            palette.stage_flat(&self.scratch_worlds)?;
        }

        for binding in &mut self.bindings {
            let target = &geometries[binding.geometry];
            crate::scene::check(
                target.vertices.len() == binding.rest.len(),
                "rig vertex count mismatch",
            )?;
            if skinning == Skinning::Cpu {
                binding.stage(&self.palette_list[binding.palette_slot].staged)?;
            }
        }

        // All fallible work precedes the commit. Keep user-owned UVs and colors.
        std::mem::swap(&mut self.committed_worlds, &mut self.scratch_worlds);
        self.sync_current_rotations(local_rotations);
        for palette in &mut self.palette_list {
            palette.commit();
        }
        if skinning == Skinning::Cpu {
            for binding in &self.bindings {
                let vertices = &mut geometries[binding.geometry].vertices;
                for (dest, src) in vertices.iter_mut().zip(&binding.scratch) {
                    dest.position = src.position;
                    dest.normal = src.normal;
                }
            }
        }
        if self.has_rigid_draws {
            for (&(_, node), instance) in self.draws.iter().zip(instances.iter_mut()) {
                if let Some(id) = node {
                    instance.transform = self.committed_worlds[id];
                }
            }
        }
        Ok(())
    }
}
