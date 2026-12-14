//! Reusable hierarchy, skin bindings and staging buffers. No source GLB or
//! texture bytes are retained by a rig.
use std::collections::{BTreeMap, HashMap};
use std::sync::Arc;

use anyhow::{Context, Result, ensure};
use glam::{Mat3, Mat4, Quat, Vec3, Vec4};

use super::vrm::{SpringBoneSolver, VrmExpression, VrmLookAtConfig, VrmSpringBoneConfig};
use super::{Data, Node, Skin, flat_normal, import};
use crate::{
    Scene, Vertex,
    motion::{self, Influence},
};

const NO_PARENT: u32 = u32::MAX;
const NO_MATRIX: u32 = u32::MAX;
const OVERFLOW_SAFE_BOUND: f64 = 1e30;

#[derive(Clone)]
pub(super) struct Palette {
    binds: Vec<(usize, Mat4)>,
    pub matrices: Vec<Mat4>,
    staged: Vec<Mat4>,
}

impl Palette {
    pub fn new(
        source: &Skin,
        worlds: &[Option<Mat4>],
        data: &Data<'_>,
        live: bool,
    ) -> Result<Self> {
        ensure!(!source.joints.is_empty(), "empty skin");
        let matrices = source
            .inverse_bind_matrices
            .map(|id| data.elements(id, "MAT4"))
            .transpose()?;
        if let Some(binds) = &matrices {
            ensure!(
                binds.len() >= source.joints.len(),
                "too few inverse bind matrices"
            );
        }
        let mut binds = Vec::with_capacity(source.joints.len());
        for (i, &id) in source.joints.iter().enumerate() {
            let bind = match &matrices {
                Some(b) => Mat4::from_cols_array(&b.read(i)?),
                None => Mat4::IDENTITY,
            };
            ensure!(bind.row(3) == Vec4::W, "non-affine inverse bind matrix");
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

    fn stage(&mut self, worlds: &[Option<Mat4>]) -> Result<()> {
        for (&(id, bind), matrix) in self.binds.iter().zip(&mut self.staged) {
            let world = worlds
                .get(id)
                .copied()
                .flatten()
                .context("missing skin joint")?;
            *matrix = world * bind;
            ensure!(matrix.is_finite(), "invalid skin transform");
        }
        Ok(())
    }

    fn stage_flat(&mut self, worlds: &[Mat4]) -> Result<()> {
        for (&(id, bind), matrix) in self.binds.iter().zip(&mut self.staged) {
            *matrix = worlds[id] * bind;
            ensure!(matrix.is_finite(), "invalid skin transform");
        }
        Ok(())
    }

    fn commit(&mut self) {
        std::mem::swap(&mut self.matrices, &mut self.staged);
    }
}

#[derive(Clone)]
pub(super) struct Binding {
    geometry: usize,
    skin: usize,
    palette_slot: usize,
    flat: bool,
    weighted: bool,
    rest: Arc<Vec<Vertex>>,
    influences: Arc<Vec<Influence>>,
    scratch: Vec<Vertex>,
}

impl Binding {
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

    pub fn push(&mut self, rest: Vertex, influence: Influence) {
        // Import validates finite attributes, joint indices and nonnegative
        // weights via skin_vertex. Zero weights have special CPU semantics.
        self.weighted &= influence.weights.iter().any(|&weight| weight > 0.0);
        Arc::make_mut(&mut self.rest).push(rest);
        Arc::make_mut(&mut self.influences).push(influence);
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
pub struct Rig {
    pub(super) humanoid: std::collections::BTreeMap<String, usize>,
    pub(super) nodes: Vec<Node>,
    pub(super) order: Vec<(usize, Option<usize>)>,
    // Populated during GLB import and compacted into flat caches by finalize().
    pub(super) staged_worlds: Vec<Option<Mat4>>,
    pub(super) palettes: HashMap<usize, Palette>,
    pub(super) bindings: Vec<Binding>,
    // Each draw points at a geometry and, for rigid meshes, a transform node.
    pub(super) draws: Vec<(usize, Option<usize>)>,
    // Compact flat caches (zero HashMap hashing or Option unwrapping in pose hot loops).
    pub(super) node_cache: NodeCache,
    pub(super) committed_worlds: Vec<Mat4>,
    pub(super) scratch_worlds: Vec<Mat4>,
    pub(super) palette_list: Vec<Palette>,
    pub(super) skin_to_slot: Vec<usize>,
    pub(super) has_rigid_draws: bool,
    pub(super) overflow_safe: bool,
    pub(super) gpu_ok: bool,
    pub(super) spring_bones: Option<VrmSpringBoneConfig>,
    pub(super) spring_solver: Option<SpringBoneSolver>,
    pub(super) current_rotations: Vec<f32>,
    pub(super) node_parents: Vec<Option<usize>>,
    pub(super) rest_translations: Vec<Vec3>,
    pub(super) rest_rotations: Vec<Quat>,
    pub(super) rest_scales: Vec<Vec3>,
    pub(super) expressions: Vec<VrmExpression>,
    pub(super) look_at: Option<VrmLookAtConfig>,
    pub(super) morph_target_names: BTreeMap<usize, Vec<String>>,
}

/// Decode a GLB once and keep reusable rest geometry for live poses.
/// The texture edge limit is 1024 pixels. To keep the extra memory bounded,
/// live rigs may retain up to 500,000 skinned vertices after flat shading.
///
/// # Errors
/// Returns an error if import or rig validation fails or the live pose budget
/// is exceeded. See [`crate::from_glb_with_texture_limit`] for other limits.
pub fn rigged_glb(bytes: &[u8]) -> Result<(Scene, Rig)> {
    let (scene, mut rig) = import(bytes, 1024, &[], true)?;
    rig.finalize();
    Ok((scene, rig))
}

impl Rig {
    fn finalize(&mut self) {
        let mut entries: Vec<(usize, Palette)> =
            std::mem::take(&mut self.palettes).into_iter().collect();
        entries.sort_unstable_by_key(|&(skin, _)| skin);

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
        if self.spring_bones.is_some() {
            self.current_rotations = self.rotations();
        }
        self.spring_solver = None;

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
    pub fn humanoid(&self) -> &std::collections::BTreeMap<String, usize> {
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
        self.gpu_ok && !self.has_rigid_draws && self.overflow_safe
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
    pub fn morph_target_names(&self) -> &BTreeMap<usize, Vec<String>> {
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
    pub fn set_spring_bones(&mut self, config: VrmSpringBoneConfig) {
        if config.is_empty() {
            self.spring_bones = None;
        } else {
            self.spring_bones = Some(config);
            if self.current_rotations.len() != 4 * self.nodes.len() {
                self.current_rotations = self.rotations();
            }
        }
        self.spring_solver = None;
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
        ensure!(
            instances.len() == self.draws.len(),
            "rig instance count mismatch"
        );
        for (&(geometry, _), instance) in self.draws.iter().zip(instances.iter()) {
            ensure!(
                geometry == instance.geometry && geometry < geometries.len(),
                "rig geometry mismatch"
            );
        }
        for binding in &self.bindings {
            ensure!(
                geometries[binding.geometry].vertices.len() == binding.rest.len(),
                "rig vertex count mismatch"
            );
        }

        if self.current_rotations.len() != 4 * self.nodes.len() {
            self.current_rotations = self.rotations();
        }
        let solver = self.spring_solver.get_or_insert_with(|| {
            SpringBoneSolver::new(config.clone(), &self.committed_worlds, &self.node_parents)
        });

        let changed = solver.step(
            dt,
            &mut self.committed_worlds,
            &mut self.current_rotations,
            &self.node_parents,
            &self.rest_translations,
            &self.rest_rotations,
            &self.rest_scales,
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
        ensure!(self.gpu_ok, "rig requires CPU skinning");
        ensure!(
            local_rotations.len() == 4 * self.nodes.len(),
            "expected one quaternion per node"
        );
        ensure!(
            instances.len() == self.draws.len(),
            "rig instance count mismatch"
        );
        let nc = &self.node_cache;
        if !nc.has_matrix_node && nc.all_reachable {
            for chunk in local_rotations.chunks_exact(4) {
                let len_sq = Quat::from_slice(chunk).length_squared();
                ensure!((len_sq - 1.0).abs() < 0.01, "invalid node quaternion");
            }
        } else {
            for node in &nc.nodes {
                let id = node.id as usize;
                let rotation = Quat::from_slice(&local_rotations[4 * id..4 * id + 4]);
                if node.matrix_idx == NO_MATRIX {
                    ensure!(
                        (rotation.length_squared() - 1.0).abs() < 0.01,
                        "invalid node quaternion"
                    );
                } else {
                    ensure!(rotation == Quat::IDENTITY, "cannot rotate a matrix node");
                }
            }
        }
        for (&(geometry, _), instance) in self.draws.iter().zip(instances.iter()) {
            ensure!(
                geometry == instance.geometry && geometry < geometries.len(),
                "rig geometry mismatch"
            );
        }
        for binding in &self.bindings {
            ensure!(
                geometries[binding.geometry].vertices.len() == binding.rest.len(),
                "rig vertex count mismatch"
            );
        }
        Ok(())
    }

    fn sync_current_rotations(&mut self, local_rotations: &[f32]) {
        if self.spring_bones.is_some() {
            if self.current_rotations.len() == local_rotations.len() {
                self.current_rotations.copy_from_slice(local_rotations);
            } else {
                self.current_rotations.clear();
                self.current_rotations.extend_from_slice(local_rotations);
            }
        }
    }

    /// Evaluate the pre-validated deferred pose directly into `committed_worlds`.
    pub(crate) fn eval_committed_worlds(&mut self, local_rotations: &[f32]) {
        let nc = &self.node_cache;
        let worlds = &mut self.committed_worlds;
        if !nc.has_matrix_node && nc.all_unit_scale {
            for node in &nc.nodes {
                let id = node.id as usize;
                let q = Quat::from_slice(&local_rotations[4 * id..4 * id + 4]).normalize();
                let local = Mat4::from_rotation_translation(q, node.translation);
                worlds[id] = if node.parent == NO_PARENT {
                    local
                } else {
                    worlds[node.parent as usize] * local
                };
            }
        } else {
            for node in &nc.nodes {
                let id = node.id as usize;
                let local = if node.matrix_idx == NO_MATRIX {
                    let q = Quat::from_slice(&local_rotations[4 * id..4 * id + 4]).normalize();
                    if node.unit_scale {
                        Mat4::from_rotation_translation(q, node.translation)
                    } else {
                        Mat4::from_scale_rotation_translation(node.scale, q, node.translation)
                    }
                } else {
                    nc.matrices[node.matrix_idx as usize]
                };
                worlds[id] = if node.parent == NO_PARENT {
                    local
                } else {
                    worlds[node.parent as usize] * local
                };
            }
        }
        self.sync_current_rotations(local_rotations);
    }

    /// Compute projected joint matrices `(vp_root * world[node]) * inv_bind`
    /// for each `(skin_id, orig_joint_idx)` entry into `out`.
    /// When `entries` is grouped by skeleton node (as produced by
    /// `compact_actor_joints`), `vp_root * world[node]` runs once per unique node.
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

    pub(crate) fn pose_parts(
        &mut self,
        instances: &mut [crate::Instance],
        geometries: &mut [crate::Geometry],
        local_rotations: &[f32],
        root: Mat4,
        skinning: Skinning,
    ) -> Result<()> {
        ensure!(
            skinning == Skinning::Cpu || self.gpu_ok,
            "rig requires CPU skinning"
        );
        ensure!(
            local_rotations.len() == 4 * self.nodes.len(),
            "expected one quaternion per node"
        );
        ensure!(
            instances.len() == self.draws.len(),
            "rig instance count mismatch"
        );

        let nc = &self.node_cache;
        for node in &nc.nodes {
            let id = node.id as usize;
            let rotation = Quat::from_slice(&local_rotations[4 * id..4 * id + 4]);
            let local = if node.matrix_idx == NO_MATRIX {
                ensure!(
                    (rotation.length_squared() - 1.0).abs() < 0.01,
                    "invalid node quaternion"
                );
                let q = rotation.normalize();
                if node.unit_scale {
                    Mat4::from_rotation_translation(q, node.translation)
                } else {
                    Mat4::from_scale_rotation_translation(node.scale, q, node.translation)
                }
            } else {
                ensure!(rotation == Quat::IDENTITY, "cannot rotate a matrix node");
                nc.matrices[node.matrix_idx as usize]
            };
            let world = if node.parent == NO_PARENT {
                local
            } else {
                self.scratch_worlds[node.parent as usize] * local
            };
            ensure!(world.is_finite(), "non-finite node transform");
            self.scratch_worlds[id] = world;
        }

        for (&(geometry, node), instance) in self.draws.iter().zip(instances.iter()) {
            ensure!(
                geometry == instance.geometry && geometry < geometries.len(),
                "rig geometry mismatch"
            );
            if let Some(id) = node {
                let world = self.scratch_worlds[id];
                ensure!(
                    crate::scene::affine(world) && crate::scene::affine(root * world),
                    "invalid rigid transform"
                );
            }
        }

        for palette in &mut self.palette_list {
            palette.stage_flat(&self.scratch_worlds)?;
        }

        for binding in &mut self.bindings {
            let target = &geometries[binding.geometry];
            ensure!(
                target.vertices.len() == binding.rest.len(),
                "rig vertex count mismatch"
            );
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
