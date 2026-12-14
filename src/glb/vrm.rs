//! VRM 1.0 (`VRMC_vrm`, `VRMC_springBone`) and VRM 0.x (`VRM`) metadata decoding
//! plus a pure-Rust Verlet secondary-motion `SpringBoneSolver`.

#[cfg(feature = "glb-parse")]
use std::collections::BTreeMap;

#[cfg(feature = "glb-parse")]
use anyhow::{Context, Result, bail, ensure};
use glam::{Mat4, Quat, Vec3};
#[cfg(feature = "serde-wire")]
use serde::{Deserialize, Serialize};

#[cfg(feature = "glb-parse")]
use super::Node;
#[cfg(feature = "glb-parse")]
use crate::MToonParams;
#[cfg(feature = "glb-parse")]
use crate::mini_json::JsonVal;
use crate::{CHAR_LAYER, FIRST_PERSON_LAYER, THIRD_PERSON_LAYER};

const MAX_SUBSTEP_DT: f32 = 1.0 / 15.0;
const LEAF_TAIL_LENGTH: f32 = 0.07;

/// Collision primitive attached to a skeleton node for VRM `SpringBone` simulation.
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde-wire", derive(Serialize))]
#[cfg_attr(feature = "serde-wire", serde(tag = "type", rename_all = "snake_case"))]
pub enum SpringColliderShape {
    Sphere {
        offset: [f32; 3],
        radius: f32,
    },
    Capsule {
        offset: [f32; 3],
        tail: [f32; 3],
        radius: f32,
    },
}

#[cfg(feature = "serde-wire")]
impl<'de> Deserialize<'de> for SpringColliderShape {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        #[derive(Deserialize)]
        struct Wire {
            #[serde(rename = "type")]
            kind: String,
            offset: [f32; 3],
            radius: f32,
            tail: Option<[f32; 3]>,
        }
        let w = Wire::deserialize(deserializer)?;
        match w.kind.as_str() {
            "sphere" => Ok(Self::Sphere {
                offset: w.offset,
                radius: w.radius,
            }),
            "capsule" => Ok(Self::Capsule {
                offset: w.offset,
                tail: w
                    .tail
                    .ok_or_else(|| serde::de::Error::missing_field("tail"))?,
                radius: w.radius,
            }),
            other => Err(serde::de::Error::custom(format!(
                "unknown collider shape '{other}'"
            ))),
        }
    }
}

/// One `SpringBone` collider bound to a `glTF` node transform.
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde-wire", derive(Serialize, Deserialize))]
pub struct SpringCollider {
    pub node: usize,
    pub shape: SpringColliderShape,
}

/// Per-joint physical parameters along a VRM `SpringBone` chain.
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde-wire", derive(Serialize, Deserialize))]
pub struct SpringJoint {
    pub node: usize,
    pub hit_radius: f32,
    pub stiffness: f32,
    pub gravity_power: f32,
    pub gravity_dir: [f32; 3],
    pub drag_force: f32,
}

/// One ordered chain of `SpringBone` joints sharing collider references and an optional center frame.
#[derive(Clone, Debug, Default, PartialEq)]
#[cfg_attr(feature = "serde-wire", derive(Serialize, Deserialize))]
pub struct SpringChain {
    pub name: String,
    pub joints: Vec<SpringJoint>,
    pub collider_indices: Vec<usize>,
    pub center: Option<usize>,
}

/// Complete VRM `SpringBone` configuration extracted from VRM 1.0 or VRM 0.x.
#[derive(Clone, Debug, Default, PartialEq)]
#[cfg_attr(feature = "serde-wire", derive(Serialize, Deserialize))]
pub struct VrmSpringBoneConfig {
    pub colliders: Vec<SpringCollider>,
    pub chains: Vec<SpringChain>,
}

impl VrmSpringBoneConfig {
    /// Returns `true` when there are no spring chains configured.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.chains.is_empty()
    }
}

/// VRM first-person mesh visibility annotation mode.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde-wire", derive(Serialize, Deserialize))]
#[cfg_attr(feature = "serde-wire", serde(rename_all = "camelCase"))]
pub enum VrmFirstPersonMode {
    #[default]
    #[cfg_attr(feature = "serde-wire", serde(alias = "Auto"))]
    Auto,
    #[cfg_attr(feature = "serde-wire", serde(alias = "Both"))]
    Both,
    #[cfg_attr(feature = "serde-wire", serde(alias = "ThirdPersonOnly"))]
    ThirdPersonOnly,
    #[cfg_attr(feature = "serde-wire", serde(alias = "FirstPersonOnly"))]
    FirstPersonOnly,
}

impl VrmFirstPersonMode {
    /// Convert this first-person mode into Komyo render layer bits.
    #[must_use]
    pub const fn layer_mask(self) -> u32 {
        match self {
            Self::ThirdPersonOnly => CHAR_LAYER | THIRD_PERSON_LAYER,
            Self::FirstPersonOnly => CHAR_LAYER | FIRST_PERSON_LAYER,
            Self::Auto | Self::Both => CHAR_LAYER | FIRST_PERSON_LAYER | THIRD_PERSON_LAYER,
        }
    }
}

/// Node-indexed VRM `firstPerson` mesh visibility annotation.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde-wire", derive(Serialize, Deserialize))]
pub struct VrmFirstPersonAnnotation {
    pub node: usize,
    pub mode: VrmFirstPersonMode,
}

/// Single morph target binding inside a VRM 0.x `blendShapeGroup` or VRM 1.0 `expression`.
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde-wire", derive(Serialize, Deserialize))]
pub struct VrmExpressionBind {
    /// Authored glTF node index (populated by VRM 1.0 `VRMC_vrm.expressions`).
    #[cfg_attr(
        feature = "serde-wire",
        serde(default, skip_serializing_if = "Option::is_none")
    )]
    pub node: Option<usize>,
    /// Authored glTF mesh index (populated by VRM 0.x `VRM.blendShapeMaster`).
    #[cfg_attr(
        feature = "serde-wire",
        serde(default, skip_serializing_if = "Option::is_none")
    )]
    pub mesh: Option<usize>,
    /// Resolved Komyo `scene.geometries` index (rebased automatically when mounted in a [`crate::World`]).
    #[cfg_attr(
        feature = "serde-wire",
        serde(default, skip_serializing_if = "Option::is_none")
    )]
    pub geometry: Option<usize>,
    /// Morph target index within the target mesh/geometry.
    pub index: usize,
    /// Normalized morph target weight in `0.0..=1.0` (VRM 0.x `0..100` scaled by `0.01`).
    pub weight: f32,
}

/// Material color binding inside a VRM 1.0 `expression.materialColorBinds` or VRM 0.x `materialValues`.
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde-wire", derive(Serialize, Deserialize))]
pub struct VrmMaterialColorBind {
    /// Authored glTF material index (or resolved by material name for VRM 0.x).
    #[cfg_attr(
        feature = "serde-wire",
        serde(default, skip_serializing_if = "Option::is_none")
    )]
    pub material: Option<usize>,
    /// VRM 0.x material name fallback when `material` index is absent.
    #[cfg_attr(
        feature = "serde-wire",
        serde(default, skip_serializing_if = "Option::is_none")
    )]
    pub material_name: Option<String>,
    /// Binding channel (`"color"`, `"emissionColor"`, `"shadeColor"`, `"matcapColor"`, `"rimColor"`, `"outlineColor"`).
    pub kind: String,
    /// Target RGBA value applied proportionally to the expression weight.
    pub target_value: [f32; 4],
}

/// Parsed VRM 0.x `blendShapeGroup` or VRM 1.0 `VRMC_vrm.expressions` preset/custom entry.
#[derive(Clone, Debug, Default, PartialEq)]
#[cfg_attr(feature = "serde-wire", derive(Serialize, Deserialize))]
pub struct VrmExpression {
    pub name: String,
    #[cfg_attr(
        feature = "serde-wire",
        serde(default, skip_serializing_if = "Option::is_none")
    )]
    pub preset: Option<String>,
    #[cfg_attr(feature = "serde-wire", serde(default))]
    pub is_binary: bool,
    #[cfg_attr(
        feature = "serde-wire",
        serde(default, skip_serializing_if = "Vec::is_empty")
    )]
    pub binds: Vec<VrmExpressionBind>,
    #[cfg_attr(
        feature = "serde-wire",
        serde(default, skip_serializing_if = "Vec::is_empty")
    )]
    pub material_color_binds: Vec<VrmMaterialColorBind>,
    #[cfg_attr(
        feature = "serde-wire",
        serde(default, skip_serializing_if = "Option::is_none")
    )]
    pub override_blink: Option<String>,
    #[cfg_attr(
        feature = "serde-wire",
        serde(default, skip_serializing_if = "Option::is_none")
    )]
    pub override_look_at: Option<String>,
    #[cfg_attr(
        feature = "serde-wire",
        serde(default, skip_serializing_if = "Option::is_none")
    )]
    pub override_mouth: Option<String>,
}

/// Range-mapping parameters for one VRM eye `lookAt` axis (`inputMaxValue` -> `outputScale` degrees/weight).
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde-wire", derive(Serialize, Deserialize))]
pub struct VrmLookAtRangeMap {
    pub input_max_value: f32,
    pub output_scale: f32,
}

impl Default for VrmLookAtRangeMap {
    fn default() -> Self {
        Self {
            input_max_value: 90.0,
            output_scale: 10.0,
        }
    }
}

/// Parsed VRM 0.x `firstPerson.lookAt*` or VRM 1.0 `VRMC_vrm.lookAt` configuration.
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde-wire", derive(Serialize, Deserialize))]
pub struct VrmLookAtConfig {
    /// `"bone"` or `"expression"` (`"blendShape"` normalized to `"expression"`).
    pub kind: String,
    pub offset_from_head: [f32; 3],
    #[cfg_attr(
        feature = "serde-wire",
        serde(default, skip_serializing_if = "Option::is_none")
    )]
    pub first_person_bone: Option<usize>,
    pub horizontal_inner: VrmLookAtRangeMap,
    pub horizontal_outer: VrmLookAtRangeMap,
    pub vertical_down: VrmLookAtRangeMap,
    pub vertical_up: VrmLookAtRangeMap,
}

impl Default for VrmLookAtConfig {
    fn default() -> Self {
        Self {
            kind: "bone".to_owned(),
            offset_from_head: [0.0; 3],
            first_person_bone: None,
            horizontal_inner: VrmLookAtRangeMap::default(),
            horizontal_outer: VrmLookAtRangeMap::default(),
            vertical_down: VrmLookAtRangeMap::default(),
            vertical_up: VrmLookAtRangeMap::default(),
        }
    }
}

/// Parsed VRM 0.x `VRM.materialProperties` entry for `MToon` material overrides.
#[cfg(feature = "glb-parse")]
#[derive(Clone, Debug, Default, PartialEq)]
pub struct VrmLegacyMaterial {
    pub name: String,
    pub mtoon: Option<MToonParams>,
    pub gi_equalization: Option<f32>,
    pub shade_texture_index: Option<usize>,
    pub matcap_texture_index: Option<usize>,
}

/// Complete VRM 1.0 or VRM 0.x metadata extracted from top-level `glTF` extensions.
#[cfg(feature = "glb-parse")]
#[derive(Clone, Debug, Default, PartialEq)]
pub struct VrmMetadata {
    pub front_yaw: f32,
    pub is_vrm: bool,
    pub is_legacy: bool,
    pub humanoid: BTreeMap<String, usize>,
    pub spring_bones: VrmSpringBoneConfig,
    pub first_person: Vec<VrmFirstPersonAnnotation>,
    pub first_person_meshes: Vec<(usize, VrmFirstPersonMode)>,
    pub legacy_materials: Vec<VrmLegacyMaterial>,
    pub expressions: Vec<VrmExpression>,
    pub look_at: Option<VrmLookAtConfig>,
}

#[cfg(feature = "glb-parse")]
impl VrmMetadata {
    /// Look up a legacy VRM 0.x `materialProperties` entry by material index or name.
    #[must_use]
    pub(super) fn find_legacy_material(
        &self,
        index: usize,
        name: &str,
    ) -> Option<&VrmLegacyMaterial> {
        if let Some(entry) = self.legacy_materials.get(index)
            && (name.is_empty() || entry.name.is_empty() || entry.name == name)
        {
            return Some(entry);
        }
        if !name.is_empty()
            && let Some(entry) = self.legacy_materials.iter().find(|item| item.name == name)
        {
            return Some(entry);
        }
        self.legacy_materials.get(index)
    }

    /// Resolve the effective [`VrmFirstPersonMode`] for a renderable `(node, mesh)` pair.
    #[must_use]
    pub(super) fn first_person_mode_for(&self, node: usize, mesh: usize) -> VrmFirstPersonMode {
        if let Some(ann) = self
            .first_person
            .iter()
            .rev()
            .find(|item| item.node == node)
        {
            return ann.mode;
        }
        if let Some(&(_, mode)) = self
            .first_person_meshes
            .iter()
            .rev()
            .find(|&&(mesh_idx, _)| mesh_idx == mesh)
        {
            return mode;
        }
        VrmFirstPersonMode::Auto
    }

    /// Returns `true` when imported instances should carry VRM character/first-person layers.
    #[must_use]
    pub(super) fn has_first_person_layers(&self) -> bool {
        self.is_vrm || !self.first_person.is_empty() || !self.first_person_meshes.is_empty()
    }
}

#[derive(Clone, Debug)]
struct JointState {
    joint: SpringJoint,
    tail_node: Option<usize>,
    rest_local_dir: Vec3,
    bone_length: f32,
    prev_tail: Vec3,
    curr_tail: Vec3,
}

#[derive(Clone, Debug)]
struct ChainState {
    center: Option<usize>,
    collider_indices: Vec<usize>,
    joints: Vec<JointState>,
}

/// Verlet secondary-motion physics solver for VRM 1.0 `VRMC_springBone` and
/// VRM 0.x `VRM.secondaryAnimation` chains.
#[derive(Clone, Debug)]
pub struct SpringBoneSolver {
    config: VrmSpringBoneConfig,
    chains: Vec<ChainState>,
    affected_descendants: Vec<usize>,
}

#[inline]
fn safe_quat_normalize(q: Quat) -> Quat {
    let len_sq = q.length_squared();
    if len_sq.is_finite() && len_sq > 1e-12 {
        q / len_sq.sqrt()
    } else {
        Quat::IDENTITY
    }
}

#[inline]
fn rotation_arc(from: Vec3, to: Vec3) -> Quat {
    let dot = from.dot(to).clamp(-1.0, 1.0);
    if dot > 0.999_999 {
        return Quat::IDENTITY;
    }
    if dot < -0.999_999 {
        let ortho = if from.x.abs() < 0.9 { Vec3::X } else { Vec3::Y };
        let axis = from.cross(ortho).try_normalize().unwrap_or(Vec3::Z);
        return Quat::from_axis_angle(axis, std::f32::consts::PI);
    }
    let cross = from.cross(to);
    safe_quat_normalize(Quat::from_xyzw(cross.x, cross.y, cross.z, 1.0 + dot))
}

fn node_depth(node_idx: usize, node_parents: &[Option<usize>]) -> usize {
    let limit = node_parents.len();
    let mut depth = 0usize;
    let mut cur = node_idx;
    while depth < limit {
        match node_parents.get(cur).copied().flatten() {
            Some(parent) => {
                cur = parent;
                depth += 1;
            }
            None => break,
        }
    }
    depth
}

fn collect_affected_descendants(
    chains: &[ChainState],
    node_parents: &[Option<usize>],
) -> Vec<usize> {
    let node_count = node_parents.len();
    if node_count == 0 {
        return Vec::new();
    }
    let mut simulated_heads = vec![false; node_count];
    for chain in chains {
        for state in &chain.joints {
            if state.joint.node < node_count {
                simulated_heads[state.joint.node] = true;
            }
        }
    }

    let mut children: Vec<Vec<usize>> = vec![Vec::new(); node_count];
    for (idx, &parent) in node_parents.iter().enumerate() {
        if let Some(p) = parent
            && p < node_count
        {
            children[p].push(idx);
        }
    }

    let mut visited = vec![false; node_count];
    let mut stack = Vec::new();
    for (idx, &is_head) in simulated_heads.iter().enumerate() {
        if is_head {
            visited[idx] = true;
            stack.push(idx);
        }
    }

    let mut descendants = Vec::new();
    while let Some(cur) = stack.pop() {
        for &child in &children[cur] {
            if !visited[child] {
                visited[child] = true;
                descendants.push(child);
                stack.push(child);
            }
        }
    }

    let mut i = 1;
    while i < descendants.len() {
        let key = descendants[i];
        let key_d = (node_depth(key, node_parents), key);
        let mut j = i;
        while j > 0 {
            let prev = descendants[j - 1];
            if (node_depth(prev, node_parents), prev) <= key_d {
                break;
            }
            descendants[j] = prev;
            j -= 1;
        }
        descendants[j] = key;
        i += 1;
    }
    descendants
}

fn resolve_collider_push(
    collider: &SpringCollider,
    node_worlds: &[Mat4],
    head_pos: Vec3,
    hit_radius: f32,
    tail: Vec3,
) -> Option<Vec3> {
    let col_world = *node_worlds.get(collider.node)?;
    if !col_world.is_finite() {
        return None;
    }
    let raw_scale = col_world
        .x_axis
        .truncate()
        .length()
        .max(col_world.y_axis.truncate().length())
        .max(col_world.z_axis.truncate().length());
    let col_scale = if raw_scale.is_finite() && raw_scale > 1e-6 {
        raw_scale
    } else {
        1.0
    };

    let (closest, radius) = match collider.shape {
        SpringColliderShape::Sphere { offset, radius } => {
            (col_world.transform_point3(Vec3::from_array(offset)), radius)
        }
        SpringColliderShape::Capsule {
            offset,
            tail: cap_tail,
            radius,
        } => {
            let start = col_world.transform_point3(Vec3::from_array(offset));
            let end = col_world.transform_point3(Vec3::from_array(cap_tail));
            let seg = end - start;
            let seg_len_sq = seg.length_squared();
            let point = if seg_len_sq.is_finite() && seg_len_sq > 1e-12 {
                let param = ((tail - start).dot(seg) / seg_len_sq).clamp(0.0, 1.0);
                start + seg * param
            } else {
                start
            };
            (point, radius)
        }
    };

    let min_dist = radius.max(0.0) * col_scale + hit_radius.max(0.0);
    if !min_dist.is_finite() || min_dist <= 0.0 || !closest.is_finite() {
        return None;
    }

    let diff = tail - closest;
    let dist_sq = diff.length_squared();
    if dist_sq < min_dist * min_dist {
        let push_dir = if dist_sq > 1e-12 {
            diff / dist_sq.sqrt()
        } else {
            (head_pos - closest).try_normalize().unwrap_or(Vec3::Y)
        };
        let pushed = closest + push_dir * min_dist;
        if pushed.is_finite() {
            return Some(pushed);
        }
    }
    None
}

#[inline]
fn current_or_rest_rotation(
    node_idx: usize,
    local_rotations: &[f32],
    rest_rotations: &[Quat],
) -> Quat {
    local_rotations
        .get(4 * node_idx..4 * node_idx + 4)
        .map_or_else(
            || {
                rest_rotations
                    .get(node_idx)
                    .copied()
                    .map_or(Quat::IDENTITY, safe_quat_normalize)
            },
            |slice| safe_quat_normalize(Quat::from_slice(slice)),
        )
}

fn update_descendant_worlds(
    descendants: &[usize],
    node_worlds: &mut [Mat4],
    local_rotations: &[f32],
    node_parents: &[Option<usize>],
    rest_translations: &[Vec3],
    rest_rotations: &[Quat],
    rest_scales: &[Vec3],
) {
    for &node_idx in descendants {
        let Some(parent_idx) = node_parents.get(node_idx).copied().flatten() else {
            continue;
        };
        let Some(&parent_world) = node_worlds.get(parent_idx) else {
            continue;
        };
        if node_idx >= node_worlds.len() {
            continue;
        }
        let translation = rest_translations
            .get(node_idx)
            .copied()
            .unwrap_or(Vec3::ZERO);
        let rotation = current_or_rest_rotation(node_idx, local_rotations, rest_rotations);
        let scale = rest_scales.get(node_idx).copied().unwrap_or(Vec3::ONE);
        let world =
            parent_world * Mat4::from_scale_rotation_translation(scale, rotation, translation);
        if world.is_finite() {
            node_worlds[node_idx] = world;
        }
    }
}

fn build_chain_state(
    chain: &SpringChain,
    node_worlds: &[Mat4],
    node_parents: &[Option<usize>],
) -> Option<ChainState> {
    if chain.joints.is_empty() {
        return None;
    }
    let center_inv = chain
        .center
        .and_then(|c| node_worlds.get(c).copied())
        .filter(Mat4::is_finite)
        .map(|m| m.inverse())
        .filter(Mat4::is_finite);
    let effective_center = center_inv.and(chain.center);

    let mut joints = Vec::new();
    if chain.joints.len() >= 2 {
        for pair in chain.joints.windows(2) {
            let joint = pair[0];
            let tail_idx = pair[1].node;
            let Some(&head_world) = node_worlds.get(joint.node) else {
                continue;
            };
            let Some(&tail_world) = node_worlds.get(tail_idx) else {
                continue;
            };
            if !head_world.is_finite() || !tail_world.is_finite() {
                continue;
            }
            let head_inv = head_world.inverse();
            if !head_inv.is_finite() {
                continue;
            }
            let tail_pos = tail_world.w_axis.truncate();
            let rest_local_tail = head_inv.transform_point3(tail_pos);
            let bone_length = rest_local_tail.length();
            if !bone_length.is_finite() || bone_length <= 1e-6 {
                continue;
            }
            let rest_local_dir = rest_local_tail / bone_length;
            let stored_tail = center_inv.map_or(tail_pos, |inv| inv.transform_point3(tail_pos));
            if !stored_tail.is_finite() {
                continue;
            }
            joints.push(JointState {
                joint,
                tail_node: Some(tail_idx),
                rest_local_dir,
                bone_length,
                prev_tail: stored_tail,
                curr_tail: stored_tail,
            });
        }
    } else {
        let joint = chain.joints[0];
        if let Some(&head_world) = node_worlds.get(joint.node)
            && head_world.is_finite()
        {
            let head_inv = head_world.inverse();
            if head_inv.is_finite() {
                let head_pos = head_world.w_axis.truncate();
                let world_dir = node_parents
                    .get(joint.node)
                    .copied()
                    .flatten()
                    .and_then(|p| node_worlds.get(p).copied())
                    .filter(Mat4::is_finite)
                    .and_then(|pw| (head_pos - pw.w_axis.truncate()).try_normalize())
                    .unwrap_or(Vec3::NEG_Y);
                let tail_pos = head_pos + world_dir * LEAF_TAIL_LENGTH;
                let rest_local_tail = head_inv.transform_point3(tail_pos);
                let bone_length = rest_local_tail.length();
                let stored_tail = center_inv.map_or(tail_pos, |inv| inv.transform_point3(tail_pos));
                if bone_length.is_finite() && bone_length > 1e-6 && stored_tail.is_finite() {
                    joints.push(JointState {
                        joint,
                        tail_node: None,
                        rest_local_dir: rest_local_tail / bone_length,
                        bone_length,
                        prev_tail: stored_tail,
                        curr_tail: stored_tail,
                    });
                }
            }
        }
    }

    (!joints.is_empty()).then(|| ChainState {
        center: effective_center,
        collider_indices: chain.collider_indices.clone(),
        joints,
    })
}

impl SpringBoneSolver {
    /// Initialize Verlet tail states from rest world transforms and parent links.
    #[must_use]
    pub fn new(
        config: VrmSpringBoneConfig,
        node_worlds: &[Mat4],
        node_parents: &[Option<usize>],
    ) -> Self {
        let mut chains: Vec<ChainState> = Vec::with_capacity(config.chains.len());
        for chain in &config.chains {
            if let Some(st) = build_chain_state(chain, node_worlds, node_parents) {
                chains.push(st);
            }
        }
        for i in 1..chains.len() {
            let mut j = i;
            while j > 0
                && node_depth(chains[j].joints[0].joint.node, node_parents)
                    < node_depth(chains[j - 1].joints[0].joint.node, node_parents)
            {
                chains.swap(j - 1, j);
                j -= 1;
            }
        }
        let affected_descendants = collect_affected_descendants(&chains, node_parents);
        Self {
            config,
            chains,
            affected_descendants,
        }
    }

    /// Borrow the underlying [`VrmSpringBoneConfig`].
    #[must_use]
    pub fn config(&self) -> &VrmSpringBoneConfig {
        &self.config
    }

    /// Returns `true` when there are no active simulated spring chains.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.chains.is_empty()
    }

    /// Replace or append runtime `SpringBone` colliders (e.g. dynamic bust, thigh, or skirt
    /// sphere/capsule colliders bound to skeleton bone nodes) and wire them into all active chains.
    pub fn set_colliders(&mut self, colliders: Vec<SpringCollider>, replace: bool) {
        if replace {
            self.config.colliders = colliders;
        } else {
            self.config.colliders.extend(colliders);
        }
        let all_ids: Vec<usize> = (0..self.config.colliders.len()).collect();
        for chain in &mut self.chains {
            chain.collider_indices.clone_from(&all_ids);
        }
    }

    /// Update external gravity/wind direction and strength across all simulated spring chains.
    pub fn set_gravity(&mut self, dir: [f32; 3], power: f32) {
        if !dir.iter().all(|v| v.is_finite()) || !power.is_finite() {
            return;
        }
        let d = Vec3::from_array(dir);
        let unit = if d.length_squared() > 1e-8 {
            d.normalize().to_array()
        } else {
            [0.0, -1.0, 0.0]
        };
        let p = power.max(0.0);
        for chain in &mut self.chains {
            for st in &mut chain.joints {
                st.joint.gravity_dir = unit;
                st.joint.gravity_power = p;
            }
        }
    }

    /// Reset all Verlet tail histories to match `node_worlds` (useful after teleports).
    pub fn reset(&mut self, node_worlds: &[Mat4]) {
        for chain in &mut self.chains {
            let center_inv = chain
                .center
                .and_then(|c| node_worlds.get(c).copied())
                .filter(Mat4::is_finite)
                .map(|m| m.inverse())
                .filter(Mat4::is_finite);
            for state in &mut chain.joints {
                let Some(&head_world) = node_worlds.get(state.joint.node) else {
                    continue;
                };
                if !head_world.is_finite() {
                    continue;
                }
                let tail_world = state
                    .tail_node
                    .and_then(|t| node_worlds.get(t).copied())
                    .filter(Mat4::is_finite)
                    .map_or_else(
                        || head_world.transform_point3(state.rest_local_dir * state.bone_length),
                        |m| m.w_axis.truncate(),
                    );
                let stored = center_inv.map_or(tail_world, |inv| inv.transform_point3(tail_world));
                if stored.is_finite() {
                    state.prev_tail = stored;
                    state.curr_tail = stored;
                }
            }
        }
    }

    /// Advance Verlet secondary-motion physics by `dt` seconds, writing updated joint
    /// quaternions into `local_rotations` and updated transforms into `node_worlds`.
    ///
    /// Returns `true` if at least one spring joint updated.
    #[allow(clippy::too_many_arguments, clippy::too_many_lines)]
    pub fn step(
        &mut self,
        dt: f32,
        node_worlds: &mut [Mat4],
        local_rotations: &mut [f32],
        node_parents: &[Option<usize>],
        rest_translations: &[Vec3],
        rest_rotations: &[Quat],
        rest_scales: &[Vec3],
    ) -> bool {
        if !dt.is_finite() || dt <= 0.0 || self.chains.is_empty() || node_worlds.is_empty() {
            return false;
        }

        let clamped_dt = dt.min(MAX_SUBSTEP_DT);
        let substeps: u8 = if clamped_dt > 3.0 / 60.0 {
            4
        } else if clamped_dt > 2.0 / 60.0 {
            3
        } else if clamped_dt > 1.0 / 60.0 {
            2
        } else {
            1
        };
        let sub_dt = clamped_dt / f32::from(substeps);
        let drag_exp = sub_dt * 60.0;

        let mut any_updated = false;
        #[inline(never)]
        #[allow(clippy::items_after_statements)]
        fn fast_affine_inverse(mat: Mat4) -> Mat4 {
            let ax = mat.x_axis.truncate();
            let ay = mat.y_axis.truncate();
            let az = mat.z_axis.truncate();
            let lx = ax.length_squared();
            let ly = ay.length_squared();
            let lz = az.length_squared();
            // Fast orthogonal/rigid inverse (99.9% of VRM skeleton bones): avoids full 4x4 cofactor.
            if (lx - 1.0).abs() < 1e-4
                && (ly - 1.0).abs() < 1e-4
                && (lz - 1.0).abs() < 1e-4
                && ax.dot(ay).abs() < 1e-4
                && ay.dot(az).abs() < 1e-4
                && az.dot(ax).abs() < 1e-4
            {
                let tr = mat.w_axis.truncate();
                let inv_t = Vec3::new(-ax.dot(tr), -ay.dot(tr), -az.dot(tr));
                return Mat4::from_cols(
                    glam::Vec4::new(ax.x, ay.x, az.x, 0.0),
                    glam::Vec4::new(ax.y, ay.y, az.y, 0.0),
                    glam::Vec4::new(ax.z, ay.z, az.z, 0.0),
                    inv_t.extend(1.0),
                );
            }
            mat.inverse()
        }
        for _ in 0..substeps {
            for chain in &mut self.chains {
                let center_pair = chain.center.and_then(|c| {
                    let world = *node_worlds.get(c)?;
                    if !world.is_finite() {
                        return None;
                    }
                    let inv = fast_affine_inverse(world);
                    inv.is_finite().then_some((world, inv))
                });

                for state in &mut chain.joints {
                    let head_node = state.joint.node;
                    if head_node >= node_worlds.len() {
                        continue;
                    }
                    let parent_world = node_parents
                        .get(head_node)
                        .copied()
                        .flatten()
                        .and_then(|p| node_worlds.get(p).copied())
                        .filter(Mat4::is_finite)
                        .unwrap_or(Mat4::IDENTITY);
                    let parent_inv = fast_affine_inverse(parent_world);
                    if !parent_inv.is_finite() {
                        continue;
                    }

                    let head_t = rest_translations
                        .get(head_node)
                        .copied()
                        .unwrap_or(Vec3::ZERO);
                    let head_rest_r = rest_rotations
                        .get(head_node)
                        .copied()
                        .map_or(Quat::IDENTITY, safe_quat_normalize);
                    let head_s = rest_scales.get(head_node).copied().unwrap_or(Vec3::ONE);

                    let head_world_pos = parent_world.transform_point3(head_t);
                    let rest_world = parent_world
                        * Mat4::from_scale_rotation_translation(head_s, head_rest_r, head_t);
                    if !head_world_pos.is_finite() || !rest_world.is_finite() {
                        continue;
                    }
                    let rest_local_tail = state.rest_local_dir * state.bone_length;
                    let rest_tail_world = rest_world.transform_point3(rest_local_tail);
                    let rest_vec = rest_tail_world - head_world_pos;
                    let world_bone_length = rest_vec.length();
                    if !world_bone_length.is_finite() || world_bone_length <= 1e-6 {
                        continue;
                    }
                    let rest_world_dir = rest_vec / world_bone_length;

                    let (prev_world, curr_world) = match center_pair {
                        Some((c_world, _)) => (
                            c_world.transform_point3(state.prev_tail),
                            c_world.transform_point3(state.curr_tail),
                        ),
                        None => (state.prev_tail, state.curr_tail),
                    };
                    if !prev_world.is_finite() || !curr_world.is_finite() {
                        continue;
                    }

                    let drag = state.joint.drag_force.clamp(0.0, 1.0);
                    let keep_vel = if drag >= 1.0 {
                        0.0
                    } else if drag <= 0.0 {
                        1.0
                    } else {
                        crate::fast_powf(1.0 - drag, drag_exp)
                    };

                    let inertia = (curr_world - prev_world) * keep_vel;
                    let stiffness = state.joint.stiffness.max(0.0);
                    // Per official VRM 0.x & VRMC_springBone 1.0 spec (@pixiv/three-vrm):
                    // stiffness and gravity impulses scale linearly with `dt` (not `dt^2`).
                    let stiffness_force = rest_world_dir * (stiffness * sub_dt);
                    let gravity_dir = Vec3::from_array(state.joint.gravity_dir)
                        .try_normalize()
                        .unwrap_or(Vec3::NEG_Y);
                    let gravity_power = state.joint.gravity_power.max(0.0);
                    let gravity_force = gravity_dir * (gravity_power * sub_dt);

                    let mut next_tail = curr_world + inertia + stiffness_force + gravity_force;
                    if !next_tail.is_finite() {
                        next_tail = rest_tail_world;
                    }

                    // Constrain tail onto the bone-length sphere around head.
                    let dir = (next_tail - head_world_pos)
                        .try_normalize()
                        .unwrap_or(rest_world_dir);
                    next_tail = head_world_pos + dir * world_bone_length;

                    // Resolve sphere and capsule colliders and re-project onto bone length.
                    if !chain.collider_indices.is_empty() {
                        for _ in 0..4 {
                            let mut hit = false;
                            for &col_idx in &chain.collider_indices {
                                let Some(collider) = self.config.colliders.get(col_idx) else {
                                    continue;
                                };
                                if let Some(pushed) = resolve_collider_push(
                                    collider,
                                    node_worlds,
                                    head_world_pos,
                                    state.joint.hit_radius,
                                    next_tail,
                                ) {
                                    let constrained_dir = (pushed - head_world_pos)
                                        .try_normalize()
                                        .unwrap_or(rest_world_dir);
                                    next_tail =
                                        head_world_pos + constrained_dir * world_bone_length;
                                    hit = true;
                                }
                            }
                            if !hit {
                                break;
                            }
                        }
                    }

                    if !next_tail.is_finite() {
                        continue;
                    }

                    // Store Verlet tail history (in center-local space when a center node is set).
                    if let Some((_, c_inv)) = center_pair {
                        let next_local = c_inv.transform_point3(next_tail);
                        if next_local.is_finite() {
                            state.prev_tail = state.curr_tail;
                            state.curr_tail = next_local;
                        }
                    } else {
                        state.prev_tail = curr_world;
                        state.curr_tail = next_tail;
                    }

                    // Compute local rotation delta aligning rest bone axis to new tail direction.
                    let rest_in_parent = head_rest_r * (head_s * rest_local_tail);
                    let target_in_parent = parent_inv.transform_point3(next_tail) - head_t;
                    let Some(from_dir) = rest_in_parent.try_normalize() else {
                        continue;
                    };
                    let Some(to_dir) = target_in_parent.try_normalize() else {
                        continue;
                    };
                    let delta_rot = rotation_arc(from_dir, to_dir);
                    let new_local_rot = safe_quat_normalize(delta_rot * head_rest_r);

                    let rot_base = 4 * head_node;
                    if rot_base + 4 <= local_rotations.len() {
                        local_rotations[rot_base..rot_base + 4]
                            .copy_from_slice(&new_local_rot.to_array());
                    }

                    let new_head_world = parent_world
                        * Mat4::from_scale_rotation_translation(head_s, new_local_rot, head_t);
                    if new_head_world.is_finite() {
                        node_worlds[head_node] = new_head_world;
                        any_updated = true;

                        // Immediately propagate to a direct tail child so subsequent chain joints
                        // and tip nodes see the updated world transform.
                        if let Some(tail_idx) = state.tail_node
                            && tail_idx < node_worlds.len()
                            && node_parents.get(tail_idx).copied().flatten() == Some(head_node)
                        {
                            let tail_t = rest_translations
                                .get(tail_idx)
                                .copied()
                                .unwrap_or(Vec3::ZERO);
                            let tail_r =
                                current_or_rest_rotation(tail_idx, local_rotations, rest_rotations);
                            let tail_s = rest_scales.get(tail_idx).copied().unwrap_or(Vec3::ONE);
                            let tail_world = new_head_world
                                * Mat4::from_scale_rotation_translation(tail_s, tail_r, tail_t);
                            if tail_world.is_finite() {
                                node_worlds[tail_idx] = tail_world;
                            }
                        }
                    }
                }
            }

            if any_updated && !self.affected_descendants.is_empty() {
                update_descendant_worlds(
                    &self.affected_descendants,
                    node_worlds,
                    local_rotations,
                    node_parents,
                    rest_translations,
                    rest_rotations,
                    rest_scales,
                );
            }
        }

        any_updated
    }
}

// === VRM 1.0 and VRM 0.x JSON deserialization ===

#[cfg(feature = "glb-parse")]
const fn default_one() -> f32 {
    1.0
}

#[cfg(feature = "glb-parse")]
const fn default_gravity_dir() -> [f32; 3] {
    [0.0, -1.0, 0.0]
}

#[cfg(feature = "glb-parse")]
const fn default_drag_vrm1() -> f32 {
    0.5
}

#[cfg(feature = "glb-parse")]
const fn default_drag_vrm0() -> f32 {
    0.4
}

#[cfg(feature = "glb-parse")]
#[derive(Clone, Copy)]
enum Vec3Json {
    Array([f32; 3]),
    Object { x: f32, y: f32, z: f32 },
}

#[cfg(feature = "glb-parse")]
impl Vec3Json {
    fn from_json(v: &JsonVal) -> Result<Self> {
        if let Some(arr) = v.as_arr() {
            ensure!(arr.len() == 3, "expected 3 floats in vec3");
            return Ok(Self::Array([
                arr[0].req_f32("vec3[0]")?,
                arr[1].req_f32("vec3[1]")?,
                arr[2].req_f32("vec3[2]")?,
            ]));
        }
        let _ = v.req_obj("vec3")?;
        Ok(Self::Object {
            x: v.get("x").and_then(JsonVal::as_f32).unwrap_or(0.0),
            y: v.get("y").and_then(JsonVal::as_f32).unwrap_or(0.0),
            z: v.get("z").and_then(JsonVal::as_f32).unwrap_or(0.0),
        })
    }

    const fn to_array(self) -> [f32; 3] {
        match self {
            Self::Array(arr) => arr,
            Self::Object { x, y, z } => [x, y, z],
        }
    }
}

#[cfg(feature = "glb-parse")]
fn validate_vec3_finite(v: [f32; 3], label: &str) -> Result<[f32; 3]> {
    ensure!(v.iter().all(|c| c.is_finite()), "non-finite {label}");
    Ok(v)
}

#[cfg(feature = "glb-parse")]
fn normalize_gravity_dir(raw: [f32; 3]) -> Result<[f32; 3]> {
    let v = validate_vec3_finite(raw, "spring gravityDir")?;
    Ok(Vec3::from_array(v)
        .try_normalize()
        .map_or([0.0, -1.0, 0.0], |n| n.to_array()))
}

#[cfg(feature = "glb-parse")]
#[allow(clippy::wildcard_imports)]
mod parse_raw {
    use super::*;

    #[derive(Default)]
    pub(in crate::glb) struct RawVrm1SpringBone {
        colliders: Vec<RawVrm1Collider>,
        collider_groups: Vec<RawVrm1ColliderGroup>,
        springs: Vec<RawVrm1Spring>,
    }

    struct RawVrm1Collider {
        node: usize,
        shape: RawVrm1ColliderShape,
    }

    #[derive(Default)]
    struct RawVrm1ColliderShape {
        sphere: Option<RawVrm1Sphere>,
        capsule: Option<RawVrm1Capsule>,
    }

    #[derive(Default)]
    struct RawVrm1Sphere {
        offset: [f32; 3],
        radius: f32,
    }

    #[derive(Default)]
    struct RawVrm1Capsule {
        offset: [f32; 3],
        tail: [f32; 3],
        radius: f32,
    }

    #[derive(Default)]
    struct RawVrm1ColliderGroup {
        colliders: Vec<usize>,
    }

    #[derive(Default)]
    struct RawVrm1Spring {
        name: String,
        joints: Vec<RawVrm1Joint>,
        collider_groups: Vec<usize>,
        center: Option<usize>,
    }

    struct RawVrm1Joint {
        node: usize,
        hit_radius: f32,
        stiffness: f32,
        gravity_power: f32,
        gravity_dir: [f32; 3],
        drag_force: f32,
    }

    impl RawVrm1SpringBone {
        #[allow(clippy::too_many_lines)]
        pub(in crate::glb) fn from_json(v: &JsonVal) -> Result<Self> {
            let _ = v.req_obj("VRMC_springBone")?;
            let mut colliders = Vec::new();
            for c in v.opt_bounded_arr("colliders", 4096)? {
                let node = c
                    .get("node")
                    .context("collider missing node")?
                    .req_usize("collider.node")?;
                let sh = c.get("shape").context("collider missing shape")?;
                let sphere = sh
                    .get("sphere")
                    .filter(|x| !x.is_null())
                    .map(|s| {
                        Ok::<_, anyhow::Error>(RawVrm1Sphere {
                            offset: s
                                .get("offset")
                                .filter(|x| !x.is_null())
                                .map(|x| x.req_f32_arr("sphere.offset"))
                                .transpose()?
                                .unwrap_or([0.0; 3]),
                            radius: s.get("radius").and_then(JsonVal::as_f32).unwrap_or(0.0),
                        })
                    })
                    .transpose()?;
                let capsule = sh
                    .get("capsule")
                    .filter(|x| !x.is_null())
                    .map(|s| {
                        Ok::<_, anyhow::Error>(RawVrm1Capsule {
                            offset: s
                                .get("offset")
                                .filter(|x| !x.is_null())
                                .map(|x| x.req_f32_arr("capsule.offset"))
                                .transpose()?
                                .unwrap_or([0.0; 3]),
                            tail: s
                                .get("tail")
                                .filter(|x| !x.is_null())
                                .map(|x| x.req_f32_arr("capsule.tail"))
                                .transpose()?
                                .unwrap_or([0.0; 3]),
                            radius: s.get("radius").and_then(JsonVal::as_f32).unwrap_or(0.0),
                        })
                    })
                    .transpose()?;
                colliders.push(RawVrm1Collider {
                    node,
                    shape: RawVrm1ColliderShape { sphere, capsule },
                });
            }
            let mut collider_groups = Vec::new();
            for g in v.opt_bounded_arr("colliderGroups", 1024)? {
                let mut cols = Vec::new();
                for x in g.opt_bounded_arr("colliders", 1024)? {
                    cols.push(x.req_usize("colliderGroup.collider")?);
                }
                collider_groups.push(RawVrm1ColliderGroup { colliders: cols });
            }
            let mut springs = Vec::new();
            for sp in v.opt_bounded_arr("springs", 1024)? {
                let name = sp
                    .get("name")
                    .and_then(JsonVal::as_str)
                    .unwrap_or("")
                    .to_owned();
                let mut joints = Vec::new();
                for j in sp.opt_bounded_arr("joints", 1024)? {
                    joints.push(RawVrm1Joint {
                        node: j
                            .get("node")
                            .context("spring joint missing node")?
                            .req_usize("joint.node")?,
                        hit_radius: j.get("hitRadius").and_then(JsonVal::as_f32).unwrap_or(0.0),
                        stiffness: j
                            .get("stiffness")
                            .and_then(JsonVal::as_f32)
                            .unwrap_or(default_one()),
                        gravity_power: j
                            .get("gravityPower")
                            .and_then(JsonVal::as_f32)
                            .unwrap_or(0.0),
                        gravity_dir: j
                            .get("gravityDir")
                            .filter(|x| !x.is_null())
                            .map(|x| x.req_f32_arr("joint.gravityDir"))
                            .transpose()?
                            .unwrap_or(default_gravity_dir()),
                        drag_force: j
                            .get("dragForce")
                            .and_then(JsonVal::as_f32)
                            .unwrap_or(default_drag_vrm1()),
                    });
                }
                let mut cgs = Vec::new();
                for x in sp.opt_bounded_arr("colliderGroups", 1024)? {
                    cgs.push(x.req_usize("spring.colliderGroup")?);
                }
                let center = sp
                    .get("center")
                    .filter(|x| !x.is_null())
                    .map(|x| x.req_usize("spring.center"))
                    .transpose()?;
                springs.push(RawVrm1Spring {
                    name,
                    joints,
                    collider_groups: cgs,
                    center,
                });
            }
            Ok(Self {
                colliders,
                collider_groups,
                springs,
            })
        }
    }

    fn parse_vrm1_colliders(
        raw_colliders: Vec<RawVrm1Collider>,
        nodes: usize,
    ) -> Result<Vec<SpringCollider>> {
        let mut colliders = Vec::with_capacity(raw_colliders.len());
        for raw in raw_colliders {
            ensure!(raw.node < nodes, "invalid VRMC_springBone collider node");
            let shape = if let Some(sphere) = raw.shape.sphere {
                let offset = validate_vec3_finite(sphere.offset, "sphere collider offset")?;
                ensure!(
                    sphere.radius.is_finite() && sphere.radius >= 0.0,
                    "invalid sphere collider radius"
                );
                SpringColliderShape::Sphere {
                    offset,
                    radius: sphere.radius,
                }
            } else if let Some(capsule) = raw.shape.capsule {
                let offset = validate_vec3_finite(capsule.offset, "capsule collider offset")?;
                let tail = validate_vec3_finite(capsule.tail, "capsule collider tail")?;
                ensure!(
                    capsule.radius.is_finite() && capsule.radius >= 0.0,
                    "invalid capsule collider radius"
                );
                SpringColliderShape::Capsule {
                    offset,
                    tail,
                    radius: capsule.radius,
                }
            } else {
                bail!("VRMC_springBone collider missing sphere or capsule shape");
            };
            colliders.push(SpringCollider {
                node: raw.node,
                shape,
            });
        }
        Ok(colliders)
    }

    impl RawVrm1SpringBone {
        pub(in crate::glb) fn into_config(self, nodes: usize) -> Result<VrmSpringBoneConfig> {
            let colliders = parse_vrm1_colliders(self.colliders, nodes)?;

            for group in &self.collider_groups {
                for &col_idx in &group.colliders {
                    ensure!(
                        col_idx < colliders.len(),
                        "invalid VRMC_springBone collider index"
                    );
                }
            }

            let mut chains = Vec::with_capacity(self.springs.len());
            for spring in self.springs {
                if let Some(center) = spring.center {
                    ensure!(center < nodes, "invalid VRMC_springBone center node");
                }
                let mut collider_indices = Vec::new();
                for group_idx in spring.collider_groups {
                    let group = self
                        .collider_groups
                        .get(group_idx)
                        .context("invalid VRMC_springBone colliderGroup index")?;
                    for &col_idx in &group.colliders {
                        if !collider_indices.contains(&col_idx) {
                            collider_indices.push(col_idx);
                        }
                    }
                }

                let mut joints = Vec::with_capacity(spring.joints.len());
                for j in spring.joints {
                    ensure!(j.node < nodes, "invalid VRMC_springBone joint node");
                    ensure!(
                        j.hit_radius.is_finite() && j.hit_radius >= 0.0,
                        "invalid spring joint hitRadius"
                    );
                    ensure!(
                        j.stiffness.is_finite() && j.stiffness >= 0.0,
                        "invalid spring joint stiffness"
                    );
                    ensure!(
                        j.gravity_power.is_finite() && j.gravity_power >= 0.0,
                        "invalid spring joint gravityPower"
                    );
                    ensure!(j.drag_force.is_finite(), "invalid spring joint dragForce");
                    let gravity_dir = normalize_gravity_dir(j.gravity_dir)?;
                    joints.push(SpringJoint {
                        node: j.node,
                        hit_radius: j.hit_radius,
                        stiffness: j.stiffness,
                        gravity_power: j.gravity_power,
                        gravity_dir,
                        drag_force: j.drag_force.clamp(0.0, 1.0),
                    });
                }

                if !joints.is_empty() {
                    chains.push(SpringChain {
                        name: spring.name,
                        joints,
                        collider_indices,
                        center: spring.center,
                    });
                }
            }

            Ok(VrmSpringBoneConfig { colliders, chains })
        }
    }

    #[derive(Default)]
    pub(in crate::glb) struct RawVrm1FirstPerson {
        mesh_annotations: Vec<RawVrm1MeshAnnotation>,
    }

    struct RawVrm1MeshAnnotation {
        node: usize,
        mode: VrmFirstPersonMode,
    }

    impl RawVrm1FirstPerson {
        pub(in crate::glb) fn from_json(v: &JsonVal) -> Result<Self> {
            let _ = v.req_obj("VRMC_vrm.firstPerson")?;
            let mut mesh_annotations = Vec::new();
            for a in v.opt_bounded_arr("meshAnnotations", 16384)? {
                let node = a
                    .get("node")
                    .context("firstPerson annotation missing node")?
                    .req_usize("firstPerson.node")?;
                let mode = parse_legacy_first_person_mode(a.get("type").and_then(JsonVal::as_str))?;
                mesh_annotations.push(RawVrm1MeshAnnotation { node, mode });
            }
            Ok(Self { mesh_annotations })
        }

        pub(in crate::glb) fn into_annotations(
            self,
            nodes: usize,
        ) -> Result<Vec<VrmFirstPersonAnnotation>> {
            let mut out = Vec::with_capacity(self.mesh_annotations.len());
            for ann in self.mesh_annotations {
                ensure!(ann.node < nodes, "invalid VRMC_vrm firstPerson node");
                out.push(VrmFirstPersonAnnotation {
                    node: ann.node,
                    mode: ann.mode,
                });
            }
            Ok(out)
        }
    }

    #[derive(Default)]
    pub(in crate::glb) struct RawVrm0SecondaryAnimation {
        bone_groups: Vec<RawVrm0BoneGroup>,
        collider_groups: Vec<RawVrm0ColliderGroup>,
    }

    #[derive(Default)]
    struct RawVrm0BoneGroup {
        comment: String,
        stiffness: f32,
        gravity_power: f32,
        gravity_dir: Option<Vec3Json>,
        drag_force: f32,
        center: Option<i64>,
        hit_radius: f32,
        bones: Vec<i64>,
        collider_groups: Vec<usize>,
    }

    #[derive(Default)]
    struct RawVrm0ColliderGroup {
        node: i64,
        colliders: Vec<RawVrm0Collider>,
    }

    #[derive(Default)]
    struct RawVrm0Collider {
        offset: Option<Vec3Json>,
        radius: f32,
    }

    impl RawVrm0SecondaryAnimation {
        pub(in crate::glb) fn from_json(v: &JsonVal) -> Result<Self> {
            let _ = v.req_obj("VRM.secondaryAnimation")?;
            let mut bone_groups = Vec::new();
            for bg in v.opt_bounded_arr("boneGroups", 1024)? {
                let stiffness = bg
                    .get("stiffness")
                    .or_else(|| bg.get("stiffiness"))
                    .and_then(JsonVal::as_f32)
                    .unwrap_or(default_one());
                let mut bones = Vec::new();
                for b in bg.opt_bounded_arr("bones", 1024)? {
                    bones.push(b.req_i64("boneGroup.bone")?);
                }
                let mut cgs = Vec::new();
                for c in bg.opt_bounded_arr("colliderGroups", 1024)? {
                    cgs.push(c.req_usize("boneGroup.colliderGroup")?);
                }
                bone_groups.push(RawVrm0BoneGroup {
                    comment: bg
                        .get("comment")
                        .and_then(JsonVal::as_str)
                        .unwrap_or("")
                        .to_owned(),
                    stiffness,
                    gravity_power: bg
                        .get("gravityPower")
                        .and_then(JsonVal::as_f32)
                        .unwrap_or(0.0),
                    gravity_dir: bg
                        .get("gravityDir")
                        .filter(|x| !x.is_null())
                        .map(Vec3Json::from_json)
                        .transpose()?,
                    drag_force: bg
                        .get("dragForce")
                        .and_then(JsonVal::as_f32)
                        .unwrap_or(default_drag_vrm0()),
                    center: bg
                        .get("center")
                        .filter(|x| !x.is_null())
                        .map(|x| x.req_i64("boneGroup.center"))
                        .transpose()?,
                    hit_radius: bg.get("hitRadius").and_then(JsonVal::as_f32).unwrap_or(0.0),
                    bones,
                    collider_groups: cgs,
                });
            }
            let mut collider_groups = Vec::new();
            for cg in v.opt_bounded_arr("colliderGroups", 1024)? {
                let mut cols = Vec::new();
                for c in cg.opt_bounded_arr("colliders", 1024)? {
                    cols.push(RawVrm0Collider {
                        offset: c
                            .get("offset")
                            .filter(|x| !x.is_null())
                            .map(Vec3Json::from_json)
                            .transpose()?,
                        radius: c.get("radius").and_then(JsonVal::as_f32).unwrap_or(0.0),
                    });
                }
                collider_groups.push(RawVrm0ColliderGroup {
                    node: cg.get("node").and_then(JsonVal::as_i64).unwrap_or(0),
                    colliders: cols,
                });
            }
            Ok(Self {
                bone_groups,
                collider_groups,
            })
        }
    }

    fn parse_legacy_collider_groups(
        groups: Vec<RawVrm0ColliderGroup>,
        nodes: usize,
    ) -> Result<(Vec<SpringCollider>, Vec<Vec<usize>>)> {
        let mut colliders = Vec::new();
        let mut group_to_colliders: Vec<Vec<usize>> = Vec::with_capacity(groups.len());

        for group in groups {
            if group.node < 0 {
                group_to_colliders.push(Vec::new());
                continue;
            }
            let node_idx =
                usize::try_from(group.node).context("invalid legacy spring collider node")?;
            ensure!(node_idx < nodes, "invalid legacy spring collider node");
            let mut indices = Vec::with_capacity(group.colliders.len());
            for col in group.colliders {
                let offset = validate_vec3_finite(
                    col.offset.map_or([0.0; 3], Vec3Json::to_array),
                    "legacy collider offset",
                )?;
                ensure!(
                    col.radius.is_finite() && col.radius >= 0.0,
                    "invalid legacy collider radius"
                );
                let col_idx = colliders.len();
                colliders.push(SpringCollider {
                    node: node_idx,
                    shape: SpringColliderShape::Sphere {
                        offset,
                        radius: col.radius,
                    },
                });
                indices.push(col_idx);
            }
            group_to_colliders.push(indices);
        }

        Ok((colliders, group_to_colliders))
    }

    impl RawVrm0SecondaryAnimation {
        pub(in crate::glb) fn into_config(self, nodes: usize) -> Result<VrmSpringBoneConfig> {
            let (colliders, group_to_colliders) =
                parse_legacy_collider_groups(self.collider_groups, nodes)?;

            let mut chains = Vec::with_capacity(self.bone_groups.len());
            for group in self.bone_groups {
                ensure!(
                    group.hit_radius.is_finite() && group.hit_radius >= 0.0,
                    "invalid legacy spring hitRadius"
                );
                ensure!(
                    group.stiffness.is_finite() && group.stiffness >= 0.0,
                    "invalid legacy spring stiffness"
                );
                ensure!(
                    group.gravity_power.is_finite() && group.gravity_power >= 0.0,
                    "invalid legacy spring gravityPower"
                );
                ensure!(
                    group.drag_force.is_finite(),
                    "invalid legacy spring dragForce"
                );
                let gravity_dir = normalize_gravity_dir(
                    group
                        .gravity_dir
                        .map_or(default_gravity_dir(), Vec3Json::to_array),
                )?;
                let center = match group.center {
                    Some(c) if c >= 0 => {
                        let idx =
                            usize::try_from(c).context("invalid legacy spring center node")?;
                        ensure!(idx < nodes, "invalid legacy spring center node");
                        Some(idx)
                    }
                    _ => None,
                };

                let mut collider_indices = Vec::new();
                for group_idx in group.collider_groups {
                    let mapped = group_to_colliders
                        .get(group_idx)
                        .context("invalid legacy spring colliderGroup index")?;
                    for &col_idx in mapped {
                        if !collider_indices.contains(&col_idx) {
                            collider_indices.push(col_idx);
                        }
                    }
                }

                let mut joints = Vec::with_capacity(group.bones.len());
                for raw_node in group.bones {
                    if raw_node < 0 {
                        continue;
                    }
                    let node_idx =
                        usize::try_from(raw_node).context("invalid legacy spring bone node")?;
                    ensure!(node_idx < nodes, "invalid legacy spring bone node");
                    joints.push(SpringJoint {
                        node: node_idx,
                        hit_radius: group.hit_radius,
                        stiffness: group.stiffness,
                        gravity_power: group.gravity_power,
                        gravity_dir,
                        drag_force: group.drag_force.clamp(0.0, 1.0),
                    });
                }

                if !joints.is_empty() {
                    chains.push(SpringChain {
                        name: group.comment,
                        joints,
                        collider_indices,
                        center,
                    });
                }
            }

            Ok(VrmSpringBoneConfig { colliders, chains })
        }
    }

    /// Expand VRM 0.x `boneGroups` root bone lists along `glTF` node children into
    /// individual spring chains while preserving explicitly authored linear chains.
    pub(in crate::glb) fn expand_legacy_spring_chains(
        config: &mut VrmSpringBoneConfig,
        nodes: &[Node],
    ) {
        if config.chains.is_empty() || nodes.is_empty() {
            return;
        }

        let old_chains = std::mem::take(&mut config.chains);
        let mut expanded = Vec::with_capacity(old_chains.len());

        for chain in old_chains {
            let mut by_node: Vec<Option<SpringJoint>> = vec![None; nodes.len()];
            for &j in &chain.joints {
                if let Some(slot) = by_node.get_mut(j.node)
                    && slot.is_none()
                {
                    *slot = Some(j);
                }
            }

            // Identify nodes within this boneGroup that are direct children of another joint in it.
            let mut has_parent_in_group: Vec<bool> = vec![false; nodes.len()];
            for &j in &chain.joints {
                if let Some(node) = nodes.get(j.node) {
                    for &child in &node.children {
                        if by_node.get(child).copied().flatten().is_some() {
                            has_parent_in_group[child] = true;
                        }
                    }
                }
            }

            let mut roots = Vec::new();
            for &j in &chain.joints {
                if !has_parent_in_group.get(j.node).copied().unwrap_or(false) {
                    roots.push(j);
                }
            }
            if roots.is_empty() {
                roots.push(chain.joints[0]);
            }

            let mut visited_global: Vec<bool> = vec![false; nodes.len()];
            for root_joint in roots {
                let mut pending = vec![root_joint];
                while let Some(start_joint) = pending.pop() {
                    if start_joint.node >= nodes.len() || visited_global[start_joint.node] {
                        continue;
                    }
                    visited_global[start_joint.node] = true;
                    let mut joints = vec![start_joint];
                    let mut cur = start_joint.node;
                    while let Some(node) = nodes.get(cur) {
                        let next_children: Vec<usize> = node
                            .children
                            .iter()
                            .copied()
                            .filter(|&c| c < nodes.len() && !visited_global[c])
                            .collect();
                        let Some(&first) = next_children.first() else {
                            break;
                        };
                        for &branch in next_children.iter().skip(1) {
                            let branch_joint = by_node[branch].unwrap_or(SpringJoint {
                                node: branch,
                                ..start_joint
                            });
                            pending.push(branch_joint);
                        }
                        visited_global[first] = true;
                        let next_joint = by_node[first].unwrap_or(SpringJoint {
                            node: first,
                            ..start_joint
                        });
                        joints.push(next_joint);
                        cur = first;
                    }
                    expanded.push(SpringChain {
                        name: chain.name.clone(),
                        joints,
                        collider_indices: chain.collider_indices.clone(),
                        center: chain.center,
                    });
                }
            }
        }

        config.chains = expanded;
    }

    #[derive(Default)]
    pub(in crate::glb) struct RawVrm0FirstPerson {
        mesh_annotations: Vec<RawVrm0MeshAnnotation>,
        first_person_bone: Option<i64>,
        first_person_bone_offset: Option<Vec3Json>,
        look_at_type_name: Option<String>,
        look_at_horizontal_inner: Option<RawVrm0DegreeMap>,
        look_at_horizontal_outer: Option<RawVrm0DegreeMap>,
        look_at_vertical_down: Option<RawVrm0DegreeMap>,
        look_at_vertical_up: Option<RawVrm0DegreeMap>,
    }

    #[derive(Default)]
    struct RawVrm0DegreeMap {
        x_range: Option<f32>,
        y_range: Option<f32>,
    }

    impl RawVrm0DegreeMap {
        fn from_json(v: &JsonVal) -> Self {
            Self {
                x_range: v.get("xRange").and_then(JsonVal::as_f32),
                y_range: v.get("yRange").and_then(JsonVal::as_f32),
            }
        }

        fn to_range_map(&self) -> VrmLookAtRangeMap {
            let def = VrmLookAtRangeMap::default();
            let x = self
                .x_range
                .filter(|v| v.is_finite() && *v > 0.0)
                .unwrap_or(def.input_max_value);
            let y = self
                .y_range
                .filter(|v| v.is_finite())
                .unwrap_or(def.output_scale);
            VrmLookAtRangeMap {
                input_max_value: x,
                output_scale: y,
            }
        }
    }

    impl RawVrm0FirstPerson {
        pub(in crate::glb) fn from_json(v: &JsonVal) -> Result<Self> {
            let _ = v.req_obj("VRM.firstPerson")?;
            let mut mesh_annotations = Vec::new();
            for a in v.opt_bounded_arr("meshAnnotations", 16384)? {
                mesh_annotations.push(RawVrm0MeshAnnotation {
                    mesh: a.get("mesh").and_then(JsonVal::as_i64),
                    node: a.get("node").and_then(JsonVal::as_i64),
                    first_person_flag: a
                        .get("firstPersonFlag")
                        .or_else(|| a.get("type"))
                        .and_then(JsonVal::as_str)
                        .map(str::to_owned),
                });
            }
            Ok(Self {
                mesh_annotations,
                first_person_bone: v.get("firstPersonBone").and_then(JsonVal::as_i64),
                first_person_bone_offset: v
                    .get("firstPersonBoneOffset")
                    .filter(|x| !x.is_null())
                    .map(Vec3Json::from_json)
                    .transpose()?,
                look_at_type_name: v
                    .get("lookAtTypeName")
                    .and_then(JsonVal::as_str)
                    .map(str::to_owned),
                look_at_horizontal_inner: v
                    .get("lookAtHorizontalInner")
                    .filter(|x| !x.is_null())
                    .map(RawVrm0DegreeMap::from_json),
                look_at_horizontal_outer: v
                    .get("lookAtHorizontalOuter")
                    .filter(|x| !x.is_null())
                    .map(RawVrm0DegreeMap::from_json),
                look_at_vertical_down: v
                    .get("lookAtVerticalDown")
                    .filter(|x| !x.is_null())
                    .map(RawVrm0DegreeMap::from_json),
                look_at_vertical_up: v
                    .get("lookAtVerticalUp")
                    .filter(|x| !x.is_null())
                    .map(RawVrm0DegreeMap::from_json),
            })
        }
    }

    #[derive(Default)]
    pub(in crate::glb) struct RawVrm0BlendShapeMaster {
        blend_shape_groups: Vec<RawVrm0BlendShapeGroup>,
    }

    #[derive(Default)]
    struct RawVrm0MaterialValueBind {
        material_name: String,
        property_name: String,
        target_value: Vec<f32>,
    }

    #[derive(Default)]
    struct RawVrm0BlendShapeGroup {
        name: String,
        preset_name: Option<String>,
        binds: Vec<RawVrm0BlendShapeBind>,
        material_values: Vec<RawVrm0MaterialValueBind>,
        is_binary: bool,
    }

    #[derive(Default)]
    struct RawVrm0BlendShapeBind {
        mesh: i64,
        index: i64,
        weight: f32,
    }

    impl RawVrm0BlendShapeMaster {
        pub(in crate::glb) fn from_json(v: &JsonVal) -> Result<Self> {
            let _ = v.req_obj("VRM.blendShapeMaster")?;
            let mut blend_shape_groups = Vec::new();
            for g in v.opt_bounded_arr("blendShapeGroups", 1024)? {
                let mut binds = Vec::new();
                for b in g.opt_bounded_arr("binds", 1024)? {
                    binds.push(RawVrm0BlendShapeBind {
                        mesh: b.get("mesh").and_then(JsonVal::as_i64).unwrap_or(0),
                        index: b.get("index").and_then(JsonVal::as_i64).unwrap_or(0),
                        weight: b.get("weight").and_then(JsonVal::as_f32).unwrap_or(0.0),
                    });
                }
                let mut material_values = Vec::new();
                for mv in g.opt_bounded_arr("materialValues", 1024)? {
                    let target_value = mv
                        .get("targetValue")
                        .and_then(JsonVal::as_arr)
                        .map(|arr| arr.iter().filter_map(JsonVal::as_f32).collect())
                        .unwrap_or_default();
                    material_values.push(RawVrm0MaterialValueBind {
                        material_name: mv
                            .get("materialName")
                            .and_then(JsonVal::as_str)
                            .unwrap_or("")
                            .to_owned(),
                        property_name: mv
                            .get("propertyName")
                            .and_then(JsonVal::as_str)
                            .unwrap_or("")
                            .to_owned(),
                        target_value,
                    });
                }
                blend_shape_groups.push(RawVrm0BlendShapeGroup {
                    name: g
                        .get("name")
                        .and_then(JsonVal::as_str)
                        .unwrap_or("")
                        .to_owned(),
                    preset_name: g
                        .get("presetName")
                        .and_then(JsonVal::as_str)
                        .map(str::to_owned),
                    binds,
                    material_values,
                    is_binary: g
                        .get("isBinary")
                        .and_then(JsonVal::as_bool)
                        .unwrap_or(false),
                });
            }
            Ok(Self { blend_shape_groups })
        }
    }

    impl RawVrm0BlendShapeMaster {
        #[allow(clippy::too_many_lines)]
        pub(in crate::glb) fn into_expressions(self) -> Vec<VrmExpression> {
            let mut out = Vec::with_capacity(self.blend_shape_groups.len());
            for group in self.blend_shape_groups {
                let preset = group
                    .preset_name
                    .filter(|p| !p.is_empty() && !p.eq_ignore_ascii_case("unknown"))
                    .map(|p| match p.to_ascii_lowercase().as_str() {
                        "joy" => "happy".to_owned(),
                        "sorrow" => "sad".to_owned(),
                        "fun" => "relaxed".to_owned(),
                        "a" => "aa".to_owned(),
                        "i" => "ih".to_owned(),
                        "u" => "ou".to_owned(),
                        "e" => "ee".to_owned(),
                        "o" => "oh".to_owned(),
                        "blink_l" => "blinkLeft".to_owned(),
                        "blink_r" => "blinkRight".to_owned(),
                        "lookup" => "lookUp".to_owned(),
                        "lookdown" => "lookDown".to_owned(),
                        "lookleft" => "lookLeft".to_owned(),
                        "lookright" => "lookRight".to_owned(),
                        _ => p,
                    });
                let name = if group.name.is_empty() {
                    preset.clone().unwrap_or_default()
                } else {
                    group.name
                };
                if name.is_empty() && preset.is_none() {
                    continue;
                }
                let mut binds = Vec::with_capacity(group.binds.len());
                for b in group.binds {
                    if b.mesh < 0 || b.index < 0 || !b.weight.is_finite() {
                        continue;
                    }
                    if let (Ok(mesh), Ok(index)) =
                        (usize::try_from(b.mesh), usize::try_from(b.index))
                    {
                        binds.push(VrmExpressionBind {
                            node: None,
                            mesh: Some(mesh),
                            geometry: None,
                            index,
                            weight: (b.weight * 0.01).clamp(0.0, 1.0),
                        });
                    }
                }
                let mut material_color_binds = Vec::with_capacity(group.material_values.len());
                for mv in group.material_values {
                    if mv.material_name.is_empty()
                        || mv.target_value.len() < 3
                        || !mv.target_value.iter().all(|v| v.is_finite())
                    {
                        continue;
                    }
                    let (kind, target_value) = match mv.property_name.as_str() {
                        "_Color" => (
                            "color",
                            [
                                mv.target_value[0],
                                mv.target_value[1],
                                mv.target_value[2],
                                mv.target_value.get(3).copied().unwrap_or(1.0),
                            ],
                        ),
                        "_ShadeColor" => (
                            "shadeColor",
                            [
                                mv.target_value[0],
                                mv.target_value[1],
                                mv.target_value[2],
                                mv.target_value.get(3).copied().unwrap_or(1.0),
                            ],
                        ),
                        "_EmissionColor" => (
                            "emissionColor",
                            [
                                mv.target_value[0],
                                mv.target_value[1],
                                mv.target_value[2],
                                mv.target_value.get(3).copied().unwrap_or(1.0),
                            ],
                        ),
                        "_RimColor" => (
                            "rimColor",
                            [
                                mv.target_value[0],
                                mv.target_value[1],
                                mv.target_value[2],
                                mv.target_value.get(3).copied().unwrap_or(1.0),
                            ],
                        ),
                        "_OutlineColor" => (
                            "outlineColor",
                            [
                                mv.target_value[0],
                                mv.target_value[1],
                                mv.target_value[2],
                                mv.target_value.get(3).copied().unwrap_or(1.0),
                            ],
                        ),
                        "_MatCapColor" => (
                            "matcapColor",
                            [
                                mv.target_value[0],
                                mv.target_value[1],
                                mv.target_value[2],
                                mv.target_value.get(3).copied().unwrap_or(1.0),
                            ],
                        ),
                        "_MainTex_ST" if mv.target_value.len() >= 4 => {
                            let sx = mv.target_value[0];
                            let sy = mv.target_value[1];
                            let ox = mv.target_value[2];
                            let oy = 1.0 - sy - mv.target_value[3];
                            ("textureTransform", [sx, sy, ox, oy])
                        }
                        _ => continue,
                    };
                    material_color_binds.push(VrmMaterialColorBind {
                        material: None,
                        material_name: Some(mv.material_name),
                        kind: kind.to_owned(),
                        target_value,
                    });
                }
                out.push(VrmExpression {
                    name,
                    preset,
                    is_binary: group.is_binary,
                    binds,
                    material_color_binds,
                    override_blink: None,
                    override_look_at: None,
                    override_mouth: None,
                });
            }
            out
        }
    }

    #[derive(Default)]
    pub(in crate::glb) struct RawVrm1Expressions {
        preset: Vec<(String, RawVrm1Expression)>,
        custom: Vec<(String, RawVrm1Expression)>,
    }

    #[derive(Default)]
    struct RawVrm1MaterialColorBind {
        material: usize,
        kind: String,
        target_value: [f32; 4],
    }

    #[derive(Default)]
    struct RawVrm1Expression {
        morph_target_binds: Vec<RawVrm1MorphBind>,
        material_color_binds: Vec<RawVrm1MaterialColorBind>,
        is_binary: bool,
        override_blink: Option<String>,
        override_look_at: Option<String>,
        override_mouth: Option<String>,
    }

    #[derive(Default)]
    struct RawVrm1MorphBind {
        node: usize,
        index: usize,
        weight: f32,
    }

    impl RawVrm1Expression {
        fn from_json(v: &JsonVal) -> Result<Self> {
            let mut morph_target_binds = Vec::new();
            for b in v.opt_bounded_arr("morphTargetBinds", 1024)? {
                morph_target_binds.push(RawVrm1MorphBind {
                    node: b.get("node").and_then(JsonVal::as_usize).unwrap_or(0),
                    index: b.get("index").and_then(JsonVal::as_usize).unwrap_or(0),
                    weight: b.get("weight").and_then(JsonVal::as_f32).unwrap_or(0.0),
                });
            }
            let mut material_color_binds = Vec::new();
            for mc in v.opt_bounded_arr("materialColorBinds", 1024)? {
                material_color_binds.push(RawVrm1MaterialColorBind {
                    material: mc.get("material").and_then(JsonVal::as_usize).unwrap_or(0),
                    kind: mc
                        .get("type")
                        .and_then(JsonVal::as_str)
                        .unwrap_or("")
                        .to_owned(),
                    target_value: mc
                        .get("targetValue")
                        .and_then(|x| x.req_f32_arr("targetValue").ok())
                        .unwrap_or([0.0; 4]),
                });
            }
            for tb in v.opt_bounded_arr("textureTransformBinds", 1024)? {
                let scale: [f32; 2] = tb
                    .get("scale")
                    .and_then(|x| x.req_f32_arr("scale").ok())
                    .unwrap_or([1.0, 1.0]);
                let offset: [f32; 2] = tb
                    .get("offset")
                    .and_then(|x| x.req_f32_arr("offset").ok())
                    .unwrap_or([0.0, 0.0]);
                material_color_binds.push(RawVrm1MaterialColorBind {
                    material: tb.get("material").and_then(JsonVal::as_usize).unwrap_or(0),
                    kind: "textureTransform".to_owned(),
                    target_value: [scale[0], scale[1], offset[0], offset[1]],
                });
            }
            Ok(Self {
                morph_target_binds,
                material_color_binds,
                is_binary: v
                    .get("isBinary")
                    .and_then(JsonVal::as_bool)
                    .unwrap_or(false),
                override_blink: v
                    .get("overrideBlink")
                    .and_then(JsonVal::as_str)
                    .map(str::to_owned),
                override_look_at: v
                    .get("overrideLookAt")
                    .and_then(JsonVal::as_str)
                    .map(str::to_owned),
                override_mouth: v
                    .get("overrideMouth")
                    .and_then(JsonVal::as_str)
                    .map(str::to_owned),
            })
        }
    }

    impl RawVrm1Expressions {
        pub(in crate::glb) fn from_json(v: &JsonVal) -> Result<Self> {
            let _ = v.req_obj("VRMC_vrm.expressions")?;
            let mut preset = Vec::new();
            if let Some(p) = v.get("preset").filter(|x| !x.is_null()) {
                for (k, val) in p.req_obj("expressions.preset")? {
                    preset.push((k.clone(), RawVrm1Expression::from_json(val)?));
                }
            }
            let mut custom = Vec::new();
            if let Some(c) = v.get("custom").filter(|x| !x.is_null()) {
                for (k, val) in c.req_obj("expressions.custom")? {
                    custom.push((k.clone(), RawVrm1Expression::from_json(val)?));
                }
            }
            Ok(Self { preset, custom })
        }
    }

    impl RawVrm1Expressions {
        pub(in crate::glb) fn into_expressions(self, nodes: usize) -> Vec<VrmExpression> {
            let mut out = Vec::with_capacity(self.preset.len() + self.custom.len());
            let mut push_entry = |name: String, preset: Option<String>, raw: RawVrm1Expression| {
                let mut binds = Vec::with_capacity(raw.morph_target_binds.len());
                for b in raw.morph_target_binds {
                    if b.node < nodes && b.weight.is_finite() {
                        binds.push(VrmExpressionBind {
                            node: Some(b.node),
                            mesh: None,
                            geometry: None,
                            index: b.index,
                            weight: b.weight.clamp(0.0, 1.0),
                        });
                    }
                }
                let material_color_binds = raw
                    .material_color_binds
                    .into_iter()
                    .filter(|mc| mc.target_value.iter().all(|v| v.is_finite()))
                    .map(|mc| VrmMaterialColorBind {
                        material: Some(mc.material),
                        material_name: None,
                        kind: if mc.kind.is_empty() {
                            "color".to_owned()
                        } else {
                            mc.kind
                        },
                        target_value: mc.target_value,
                    })
                    .collect();
                out.push(VrmExpression {
                    name,
                    preset,
                    is_binary: raw.is_binary,
                    binds,
                    material_color_binds,
                    override_blink: raw.override_blink,
                    override_look_at: raw.override_look_at,
                    override_mouth: raw.override_mouth,
                });
            };
            for (k, v) in self.preset {
                push_entry(k.clone(), Some(k), v);
            }
            for (k, v) in self.custom {
                push_entry(k, None, v);
            }
            out
        }
    }

    #[derive(Default)]
    pub(in crate::glb) struct RawVrm1LookAt {
        kind: Option<String>,
        offset_from_head_bone: Option<[f32; 3]>,
        range_map_horizontal_inner: Option<RawVrm1RangeMap>,
        range_map_horizontal_outer: Option<RawVrm1RangeMap>,
        range_map_vertical_down: Option<RawVrm1RangeMap>,
        range_map_vertical_up: Option<RawVrm1RangeMap>,
    }

    #[derive(Default)]
    struct RawVrm1RangeMap {
        input_max_value: Option<f32>,
        output_scale: Option<f32>,
    }

    impl RawVrm1RangeMap {
        fn from_json(v: &JsonVal) -> Self {
            Self {
                input_max_value: v.get("inputMaxValue").and_then(JsonVal::as_f32),
                output_scale: v.get("outputScale").and_then(JsonVal::as_f32),
            }
        }

        fn to_range_map(&self) -> VrmLookAtRangeMap {
            let def = VrmLookAtRangeMap::default();
            VrmLookAtRangeMap {
                input_max_value: self
                    .input_max_value
                    .filter(|v| v.is_finite() && *v > 0.0)
                    .unwrap_or(def.input_max_value),
                output_scale: self
                    .output_scale
                    .filter(|v| v.is_finite())
                    .unwrap_or(def.output_scale),
            }
        }
    }

    impl RawVrm1LookAt {
        pub(in crate::glb) fn from_json(v: &JsonVal) -> Result<Self> {
            let _ = v.req_obj("VRMC_vrm.lookAt")?;
            Ok(Self {
                kind: v.get("type").and_then(JsonVal::as_str).map(str::to_owned),
                offset_from_head_bone: v
                    .get("offsetFromHeadBone")
                    .filter(|x| !x.is_null())
                    .map(|x| x.req_f32_arr("lookAt.offsetFromHeadBone"))
                    .transpose()?,
                range_map_horizontal_inner: v
                    .get("rangeMapHorizontalInner")
                    .filter(|x| !x.is_null())
                    .map(RawVrm1RangeMap::from_json),
                range_map_horizontal_outer: v
                    .get("rangeMapHorizontalOuter")
                    .filter(|x| !x.is_null())
                    .map(RawVrm1RangeMap::from_json),
                range_map_vertical_down: v
                    .get("rangeMapVerticalDown")
                    .filter(|x| !x.is_null())
                    .map(RawVrm1RangeMap::from_json),
                range_map_vertical_up: v
                    .get("rangeMapVerticalUp")
                    .filter(|x| !x.is_null())
                    .map(RawVrm1RangeMap::from_json),
            })
        }

        pub(in crate::glb) fn into_config(self) -> VrmLookAtConfig {
            let offset = self
                .offset_from_head_bone
                .filter(|v| v.iter().all(|c| c.is_finite()))
                .unwrap_or([0.0; 3]);
            VrmLookAtConfig {
                kind: self.kind.unwrap_or_else(|| "bone".to_owned()),
                offset_from_head: offset,
                first_person_bone: None,
                horizontal_inner: self
                    .range_map_horizontal_inner
                    .map_or_else(VrmLookAtRangeMap::default, |r| r.to_range_map()),
                horizontal_outer: self
                    .range_map_horizontal_outer
                    .map_or_else(VrmLookAtRangeMap::default, |r| r.to_range_map()),
                vertical_down: self
                    .range_map_vertical_down
                    .map_or_else(VrmLookAtRangeMap::default, |r| r.to_range_map()),
                vertical_up: self
                    .range_map_vertical_up
                    .map_or_else(VrmLookAtRangeMap::default, |r| r.to_range_map()),
            }
        }
    }

    #[derive(Default)]
    struct RawVrm0MeshAnnotation {
        mesh: Option<i64>,
        node: Option<i64>,
        first_person_flag: Option<String>,
    }

    fn parse_legacy_first_person_mode(flag: Option<&str>) -> Result<VrmFirstPersonMode> {
        let Some(raw) = flag else {
            return Ok(VrmFirstPersonMode::Auto);
        };
        if raw.is_empty() || raw.eq_ignore_ascii_case("auto") {
            Ok(VrmFirstPersonMode::Auto)
        } else if raw.eq_ignore_ascii_case("both") {
            Ok(VrmFirstPersonMode::Both)
        } else if raw.eq_ignore_ascii_case("thirdpersononly") {
            Ok(VrmFirstPersonMode::ThirdPersonOnly)
        } else if raw.eq_ignore_ascii_case("firstpersononly") {
            Ok(VrmFirstPersonMode::FirstPersonOnly)
        } else {
            bail!("invalid VRM firstPerson mode {raw}");
        }
    }

    pub(in crate::glb) type LegacyFirstPersonParsed = (
        Vec<VrmFirstPersonAnnotation>,
        Vec<(usize, VrmFirstPersonMode)>,
        Option<VrmLookAtConfig>,
    );

    impl RawVrm0FirstPerson {
        pub(in crate::glb) fn into_annotations(
            self,
            nodes: usize,
        ) -> Result<LegacyFirstPersonParsed> {
            let mut by_node = Vec::new();
            let mut by_mesh = Vec::new();
            for ann in self.mesh_annotations {
                let mode = parse_legacy_first_person_mode(ann.first_person_flag.as_deref())?;
                if let Some(raw_node) = ann.node
                    && raw_node >= 0
                {
                    let node_idx =
                        usize::try_from(raw_node).context("invalid VRM firstPerson node")?;
                    ensure!(node_idx < nodes, "invalid VRM firstPerson node");
                    by_node.push(VrmFirstPersonAnnotation {
                        node: node_idx,
                        mode,
                    });
                }
                if let Some(raw_mesh) = ann.mesh
                    && raw_mesh >= 0
                {
                    let mesh_idx =
                        usize::try_from(raw_mesh).context("invalid VRM firstPerson mesh")?;
                    by_mesh.push((mesh_idx, mode));
                }
            }
            let has_look_at = self.look_at_type_name.is_some()
                || self.first_person_bone.is_some()
                || self.look_at_horizontal_inner.is_some()
                || self.look_at_horizontal_outer.is_some()
                || self.look_at_vertical_down.is_some()
                || self.look_at_vertical_up.is_some();
            let look_at = has_look_at.then(|| {
                let kind = match self.look_at_type_name.as_deref() {
                    Some(s) if s.eq_ignore_ascii_case("blendshape") => "expression".to_owned(),
                    Some(s) if !s.is_empty() => s.to_ascii_lowercase(),
                    _ => "bone".to_owned(),
                };
                let first_person_bone = self
                    .first_person_bone
                    .and_then(|n| usize::try_from(n).ok())
                    .filter(|&n| n < nodes);
                let offset_from_head = self
                    .first_person_bone_offset
                    .map(Vec3Json::to_array)
                    .filter(|v| v.iter().all(|c| c.is_finite()))
                    .unwrap_or([0.0; 3]);
                VrmLookAtConfig {
                    kind,
                    offset_from_head,
                    first_person_bone,
                    horizontal_inner: self
                        .look_at_horizontal_inner
                        .map_or_else(VrmLookAtRangeMap::default, |m| m.to_range_map()),
                    horizontal_outer: self
                        .look_at_horizontal_outer
                        .map_or_else(VrmLookAtRangeMap::default, |m| m.to_range_map()),
                    vertical_down: self
                        .look_at_vertical_down
                        .map_or_else(VrmLookAtRangeMap::default, |m| m.to_range_map()),
                    vertical_up: self
                        .look_at_vertical_up
                        .map_or_else(VrmLookAtRangeMap::default, |m| m.to_range_map()),
                }
            });
            Ok((by_node, by_mesh, look_at))
        }
    }

    #[derive(Default)]
    pub(in crate::glb) struct RawVrm0MaterialProperty {
        name: String,
        shader: String,
        float_properties: Vec<(String, f32)>,
        vector_properties: Vec<(String, Vec<f32>)>,
        texture_properties: Vec<(String, i64)>,
    }

    impl RawVrm0MaterialProperty {
        pub(in crate::glb) fn from_json(v: &JsonVal) -> Result<Self> {
            let _ = v.req_obj("VRM.materialProperty")?;
            let mut float_properties = Vec::new();
            if let Some(fp) = v.get("floatProperties").and_then(JsonVal::as_obj) {
                for (k, val) in fp {
                    if let Some(f) = val.as_f32() {
                        float_properties.push((k.clone(), f));
                    }
                }
            }
            let mut vector_properties = Vec::new();
            if let Some(vp) = v.get("vectorProperties").and_then(JsonVal::as_obj) {
                for (k, val) in vp {
                    if let Some(arr) = val.as_arr() {
                        vector_properties
                            .push((k.clone(), arr.iter().filter_map(JsonVal::as_f32).collect()));
                    }
                }
            }
            let mut texture_properties = Vec::new();
            if let Some(tp) = v.get("textureProperties").and_then(JsonVal::as_obj) {
                for (k, val) in tp {
                    if let Some(i) = val.as_i64() {
                        texture_properties.push((k.clone(), i));
                    }
                }
            }
            Ok(Self {
                name: v
                    .get("name")
                    .and_then(JsonVal::as_str)
                    .unwrap_or("")
                    .to_owned(),
                shader: v
                    .get("shader")
                    .and_then(JsonVal::as_str)
                    .unwrap_or("")
                    .to_owned(),
                float_properties,
                vector_properties,
                texture_properties,
            })
        }
    }

    fn prop_get<'a, T>(props: &'a [(String, T)], key: &str) -> Option<&'a T> {
        props.iter().rev().find(|(k, _)| k == key).map(|(_, v)| v)
    }

    fn read_rgb_vector(props: &[(String, Vec<f32>)], key: &str) -> Result<Option<[f32; 3]>> {
        let Some(vec) = prop_get(props, key) else {
            return Ok(None);
        };
        if vec.len() < 3 {
            return Ok(None);
        }
        let rgb = [vec[0], vec[1], vec[2]];
        ensure!(rgb.iter().all(|c| c.is_finite()), "non-finite VRM {key}");
        Ok(Some(rgb.map(|c| c.max(0.0))))
    }

    fn is_legacy_mtoon_shader(shader: &str) -> bool {
        shader.eq_ignore_ascii_case("VRM/MToon")
            || shader.eq_ignore_ascii_case("MToon")
            || shader.ends_with("/MToon")
            || shader.ends_with("/mtoon")
    }

    impl RawVrm0MaterialProperty {
        pub(in crate::glb) fn into_legacy_material(self) -> Result<VrmLegacyMaterial> {
            if !is_legacy_mtoon_shader(&self.shader) {
                return Ok(VrmLegacyMaterial {
                    name: self.name,
                    mtoon: None,
                    gi_equalization: None,
                    shade_texture_index: None,
                    matcap_texture_index: None,
                });
            }

            let mut params = MToonParams::default();
            if let Some(shade_color) = read_rgb_vector(&self.vector_properties, "_ShadeColor")? {
                params.shade_color = shade_color;
            }
            if let Some(&shift) = prop_get(&self.float_properties, "_ShadeShift") {
                ensure!(shift.is_finite(), "non-finite VRM _ShadeShift");
                params.shading_shift = shift.clamp(-1.0, 1.0);
            }
            if let Some(&toony) = prop_get(&self.float_properties, "_ShadeToony") {
                ensure!(toony.is_finite(), "non-finite VRM _ShadeToony");
                params.shading_toony = toony.clamp(0.0, 1.0);
            }
            if let Some(rim_color) = read_rgb_vector(&self.vector_properties, "_RimColor")? {
                params.rim_color = rim_color;
            }
            if let Some(&fresnel) = prop_get(&self.float_properties, "_RimFresnelPower") {
                ensure!(fresnel.is_finite(), "non-finite VRM _RimFresnelPower");
                params.rim_fresnel_power = fresnel.max(0.0);
            }
            if let Some(&lift) = prop_get(&self.float_properties, "_RimLift") {
                ensure!(lift.is_finite(), "non-finite VRM _RimLift");
                params.rim_lift = lift;
            }
            let outline_mode = prop_get(&self.float_properties, "_OutlineWidthMode").copied();
            if let Some(mode) = outline_mode
                && mode.is_finite()
                && mode < 0.5
            {
                params.outline_width = 0.0;
            } else if let Some(&width) = prop_get(&self.float_properties, "_OutlineWidth") {
                ensure!(width.is_finite(), "non-finite VRM _OutlineWidth");
                let scaled = if outline_mode.is_some_and(|mode| (mode - 1.0).abs() < 0.5) {
                    width * 0.01
                } else {
                    width
                };
                params.outline_width = scaled.max(0.0);
            }
            if let Some(outline_color) = read_rgb_vector(&self.vector_properties, "_OutlineColor")?
            {
                params.outline_color = outline_color;
            }
            if let Some(&mix_val) = prop_get(&self.float_properties, "_OutlineLightingMix") {
                ensure!(mix_val.is_finite(), "non-finite VRM _OutlineLightingMix");
                params.outline_lighting_mix = mix_val.clamp(0.0, 1.0);
            }
            let shade_texture_index = prop_get(&self.texture_properties, "_ShadeTexture")
                .and_then(|&idx| usize::try_from(idx).ok());
            let matcap_texture_index = prop_get(&self.texture_properties, "_SphereAdd")
                .and_then(|&idx| usize::try_from(idx).ok());

            let gi_equalization = if let Some(&indirect) =
                prop_get(&self.float_properties, "_IndirectLightIntensity")
            {
                ensure!(
                    indirect.is_finite(),
                    "non-finite VRM _IndirectLightIntensity"
                );
                Some((1.0 - indirect).clamp(0.0, 1.0))
            } else {
                None
            };

            Ok(VrmLegacyMaterial {
                name: self.name,
                mtoon: Some(params),
                gi_equalization,
                shade_texture_index,
                matcap_texture_index,
            })
        }
    }
} // mod parse_raw

#[cfg(feature = "glb-parse")]
pub(super) use parse_raw::{
    RawVrm0BlendShapeMaster, RawVrm0FirstPerson, RawVrm0MaterialProperty,
    RawVrm0SecondaryAnimation, RawVrm1Expressions, RawVrm1FirstPerson, RawVrm1LookAt,
    RawVrm1SpringBone, expand_legacy_spring_chains,
};

#[cfg(test)]
mod tests {
    use super::*;
    use crate::glb::tests::{pack, triangle};
    use crate::{World, rigged_glb};
    use serde_json::json;

    #[test]
    #[allow(clippy::too_many_lines)]
    fn parses_vrm1_mtoon_spring_bone_and_first_person() {
        let (mut doc, bin) = triangle();
        doc["extensionsUsed"] = json!(["VRMC_vrm", "VRMC_springBone", "VRMC_materials_mtoon"]);
        doc["extensionsRequired"] = json!(["VRMC_vrm", "VRMC_springBone", "VRMC_materials_mtoon"]);
        doc["materials"] = json!([{
            "name": "AvatarSkin",
            "pbrMetallicRoughness": {"baseColorFactor": [1.0, 0.9, 0.85, 1.0]},
            "extensions": {
                "KHR_materials_unlit": {},
                "VRMC_materials_mtoon": {
                    "shadeColorFactor": [0.65, 0.45, 0.55],
                    "shadingShiftFactor": -0.15,
                    "shadingToonyFactor": 0.85,
                    "parametricRimColorFactor": [0.9, 0.7, 0.5],
                    "parametricRimFresnelPowerFactor": 4.0,
                    "parametricRimLiftFactor": 0.12,
                    "matcapFactor": [0.8, 0.85, 0.9],
                    "outlineWidthFactor": 0.004,
                    "outlineColorFactor": [0.1, 0.05, 0.12],
                    "giEqualizationFactor": 0.75
                }
            }
        }]);
        doc["meshes"][0]["primitives"][0]["material"] = json!(0);
        // Nodes:
        // 0: head (ThirdPersonOnly), 1: hands (FirstPersonOnly), 2: body (Both),
        // 3: accessory (unannotated VRM mesh), 4: hair_root, 5: hair_tip, 6: collider_host
        doc["nodes"] = json!([
            {"name": "head", "mesh": 0, "children": [4, 6]},
            {"name": "hands", "mesh": 0},
            {"name": "body", "mesh": 0},
            {"name": "accessory", "mesh": 0},
            {"name": "hair_root", "translation": [0.0, 0.2, 0.0], "children": [5]},
            {"name": "hair_tip", "translation": [0.3, 0.0, 0.0]},
            {"name": "collider_host", "translation": [0.0, 0.1, 0.0]}
        ]);
        doc["scenes"][0]["nodes"] = json!([0, 1, 2, 3]);
        doc["extensions"] = json!({
            "VRMC_vrm": {
                "specVersion": "1.0",
                "humanoid": {
                    "humanBones": {
                        "head": {"node": 0}
                    }
                },
                "firstPerson": {
                    "meshAnnotations": [
                        {"node": 0, "type": "thirdPersonOnly"},
                        {"node": 1, "type": "firstPersonOnly"},
                        {"node": 2, "type": "both"}
                    ]
                }
            },
            "VRMC_springBone": {
                "specVersion": "1.0",
                "colliders": [
                    {
                        "node": 6,
                        "shape": {"sphere": {"offset": [0.0, 0.0, 0.0], "radius": 0.12}}
                    },
                    {
                        "node": 6,
                        "shape": {"capsule": {"offset": [0.0, 0.0, 0.0], "tail": [0.0, 0.2, 0.0], "radius": 0.08}}
                    }
                ],
                "colliderGroups": [
                    {"name": "HeadGroup", "colliders": [0, 1]}
                ],
                "springs": [
                    {
                        "name": "HairStrand",
                        "joints": [
                            {
                                "node": 4,
                                "hitRadius": 0.03,
                                "stiffness": 0.8,
                                "gravityPower": 2.5,
                                "gravityDir": [0.0, -1.0, 0.0],
                                "dragForce": 0.3
                            },
                            {"node": 5}
                        ],
                        "colliderGroups": [0],
                        "center": 0
                    }
                ]
            }
        });

        let bytes = pack(doc, bin);
        let (scene, mut rig) = rigged_glb(&bytes).unwrap();
        scene.validate().unwrap();
        assert!(scene.warnings.is_empty(), "warnings: {:?}", scene.warnings);
        assert!(scene.front_yaw.abs() < f32::EPSILON);

        let mat = &scene.materials[0];
        assert!(
            mat.unlit,
            "KHR_materials_unlit must stay honored for glTF parity while VRMC_materials_mtoon metadata is preserved"
        );
        let mt = mat.mtoon.expect("mtoon populated");
        assert!((mt.shade_color[0] - 0.65).abs() < 1e-5);
        assert!((mt.shading_shift - (-0.15)).abs() < 1e-5);
        assert!((mt.shading_toony - 0.85).abs() < 1e-5);
        assert!((mt.rim_color[2] - 0.5).abs() < 1e-5);
        assert!((mt.rim_fresnel_power - 4.0).abs() < 1e-5);
        assert!((mt.rim_lift - 0.12).abs() < 1e-5);
        assert!((mt.matcap_factor[1] - 0.85).abs() < 1e-5);
        assert!((mt.outline_width - 0.004).abs() < 1e-5);
        assert!((mt.outline_color[2] - 0.12).abs() < 1e-5);
        assert!((mat.stylized_param - 0.75).abs() < 1e-5);

        // FirstPerson layers on instances: 0=head, 1=hands, 2=body, 3=accessory.
        assert_eq!(
            scene.instance_state(0).layer_mask,
            CHAR_LAYER | THIRD_PERSON_LAYER
        );
        assert_eq!(
            scene.instance_state(1).layer_mask,
            CHAR_LAYER | FIRST_PERSON_LAYER
        );
        assert_eq!(
            scene.instance_state(2).layer_mask,
            CHAR_LAYER | FIRST_PERSON_LAYER | THIRD_PERSON_LAYER
        );
        assert_eq!(
            scene.instance_state(3).layer_mask,
            CHAR_LAYER | FIRST_PERSON_LAYER | THIRD_PERSON_LAYER
        );

        assert_eq!(rig.humanoid()["head"], 0);
        assert!(rig.has_spring_bones());
        assert_eq!(rig.node_count(), 7);
        assert!(rig.committed_world(4).is_some());

        // Step spring bones on the rig directly and verify tip world moves under gravity.
        let mut scene_copy = scene.clone();
        let tip_before = rig.committed_world(5).unwrap().w_axis.truncate();
        for _ in 0..30 {
            assert!(
                rig.step_spring_bones(
                    1.0 / 60.0,
                    &mut scene_copy.instances,
                    &mut scene_copy.geometries,
                )
                .unwrap()
            );
        }
        let tip_after = rig.committed_world(5).unwrap().w_axis.truncate();
        assert!(
            tip_after.y < tip_before.y - 0.01,
            "expected gravity sag: before={tip_before:?} after={tip_after:?}"
        );

        // Verify World rebases VRM instance_states cleanly after a static scene.
        let mut world = World::default();
        let (static_doc, static_bin) = triangle();
        world
            .add_glb(&pack(static_doc, static_bin), Mat4::IDENTITY, false)
            .unwrap();
        let actor_id = world.add_glb(&bytes, Mat4::IDENTITY, true).unwrap();
        assert_eq!(world.scene().instance_state(0).layer_mask, u32::MAX);
        assert_eq!(
            world.scene().instance_state(1).layer_mask,
            CHAR_LAYER | THIRD_PERSON_LAYER
        );
        assert_eq!(
            world.scene().instance_state(2).layer_mask,
            CHAR_LAYER | FIRST_PERSON_LAYER
        );
        assert!(world.step_spring_bones(actor_id, 1.0 / 60.0).unwrap());
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn parses_vrm0_secondary_animation_first_person_and_mtoon() {
        let (mut doc, bin) = triangle();
        doc["extensionsUsed"] = json!(["VRM"]);
        doc["extensionsRequired"] = json!(["VRM"]);
        doc["materials"] = json!([
            {
                "name": "ToonBody",
                "extensions": {"KHR_materials_unlit": {}}
            }
        ]);
        doc["meshes"][0]["primitives"][0]["material"] = json!(0);
        let mesh0 = doc["meshes"][0].clone();
        doc["meshes"].as_array_mut().unwrap().push(mesh0);
        doc["nodes"] = json!([
            {"name": "head_mesh", "mesh": 0, "children": [2, 4]},
            {"name": "body_mesh", "mesh": 1},
            {"name": "skirt_root", "translation": [0.0, 1.0, 0.0], "children": [3]},
            {"name": "skirt_tip", "translation": [0.4, 0.0, 0.0]},
            {"name": "hips_col", "translation": [0.0, 0.8, 0.0]}
        ]);
        doc["scenes"][0]["nodes"] = json!([0, 1]);
        doc["extensions"] = json!({
            "VRM": {
                "humanoid": {
                    "humanBones": [{"bone": "head", "node": 0}]
                },
                "firstPerson": {
                    "meshAnnotations": [
                        {"mesh": 0, "firstPersonFlag": "ThirdPersonOnly"},
                        {"mesh": 1, "firstPersonFlag": "Both"}
                    ]
                },
                "secondaryAnimation": {
                    "colliderGroups": [
                        {
                            "node": 4,
                            "colliders": [
                                {"offset": {"x": 0.0, "y": 0.0, "z": 0.0}, "radius": 0.15}
                            ]
                        }
                    ],
                    "boneGroups": [
                        {
                            "comment": "Skirt",
                            "stiffiness": 0.7,
                            "gravityPower": 3.0,
                            "gravityDir": {"x": 0.0, "y": -1.0, "z": 0.0},
                            "dragForce": 0.35,
                            "center": -1,
                            "hitRadius": 0.02,
                            "bones": [2],
                            "colliderGroups": [0]
                        }
                    ]
                },
                "materialProperties": [
                    {
                        "name": "ToonBody",
                        "shader": "VRM/MToon",
                        "floatProperties": {
                            "_ShadeShift": -0.2,
                            "_ShadeToony": 0.8,
                            "_RimFresnelPower": 3.5,
                            "_RimLift": 0.05,
                            "_OutlineWidthMode": 1.0,
                            "_OutlineWidth": 0.5
                        },
                        "vectorProperties": {
                            "_ShadeColor": [0.5, 0.4, 0.6, 1.0],
                            "_RimColor": [0.4, 0.5, 0.6, 1.0],
                            "_OutlineColor": [0.1, 0.1, 0.15, 1.0]
                        }
                    }
                ]
            }
        });

        let bytes = pack(doc, bin);
        let (mut scene, mut rig) = rigged_glb(&bytes).unwrap();
        scene.validate().unwrap();
        assert!(scene.warnings.is_empty(), "warnings: {:?}", scene.warnings);
        assert!((scene.front_yaw - std::f32::consts::PI).abs() < 1e-5);

        let mat = &scene.materials[0];
        assert!(
            mat.unlit,
            "KHR_materials_unlit must stay honored for glTF parity while VRM 0.x MToon metadata is preserved"
        );
        let mt = mat.mtoon.expect("legacy VRM MToon parsed");
        assert!((mt.shade_color[0] - 0.5).abs() < 1e-5);
        assert!((mt.shading_shift - (-0.2)).abs() < 1e-5);
        assert!((mt.shading_toony - 0.8).abs() < 1e-5);
        assert!((mt.rim_color[2] - 0.6).abs() < 1e-5);
        assert!((mt.rim_fresnel_power - 3.5).abs() < 1e-5);
        assert!((mt.rim_lift - 0.05).abs() < 1e-5);
        assert!((mt.outline_width - 0.005).abs() < 1e-5);
        assert!((mt.outline_color[2] - 0.15).abs() < 1e-5);

        assert_eq!(
            scene.instance_state(0).layer_mask,
            CHAR_LAYER | THIRD_PERSON_LAYER
        );
        assert_eq!(
            scene.instance_state(1).layer_mask,
            CHAR_LAYER | FIRST_PERSON_LAYER | THIRD_PERSON_LAYER
        );

        assert!(rig.has_spring_bones());
        let tip_before = rig.committed_world(3).unwrap().w_axis.truncate();
        for _ in 0..30 {
            assert!(
                rig.step_spring_bones(1.0 / 60.0, &mut scene.instances, &mut scene.geometries)
                    .unwrap()
            );
        }
        let tip_after = rig.committed_world(3).unwrap().w_axis.truncate();
        assert!(tip_after.y < tip_before.y - 0.01);
    }

    #[test]
    fn spring_bone_solver_gravity_sag() {
        let rest_t = [Vec3::new(0.0, 1.0, 0.0), Vec3::new(1.0, 0.0, 0.0)];
        let rest_r = [Quat::IDENTITY, Quat::IDENTITY];
        let rest_s = [Vec3::ONE, Vec3::ONE];
        let parents = [None, Some(0)];
        let mut worlds = [
            Mat4::from_translation(rest_t[0]),
            Mat4::from_translation(rest_t[0] + rest_t[1]),
        ];
        let mut rots = [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0];

        let cfg = VrmSpringBoneConfig {
            colliders: Vec::new(),
            chains: vec![SpringChain {
                name: "hair".to_owned(),
                joints: vec![
                    SpringJoint {
                        node: 0,
                        hit_radius: 0.02,
                        stiffness: 0.5,
                        gravity_power: 9.8,
                        gravity_dir: [0.0, -1.0, 0.0],
                        drag_force: 0.2,
                    },
                    SpringJoint {
                        node: 1,
                        hit_radius: 0.02,
                        stiffness: 0.5,
                        gravity_power: 9.8,
                        gravity_dir: [0.0, -1.0, 0.0],
                        drag_force: 0.2,
                    },
                ],
                collider_indices: Vec::new(),
                center: None,
            }],
        };

        let mut solver = SpringBoneSolver::new(cfg, &worlds, &parents);
        for _ in 0..60 {
            assert!(solver.step(
                1.0 / 60.0,
                &mut worlds,
                &mut rots,
                &parents,
                &rest_t,
                &rest_r,
                &rest_s,
            ));
        }

        let head = worlds[0].w_axis.truncate();
        let tail = worlds[1].w_axis.truncate();
        assert!(
            tail.y < 0.7,
            "expected substantial gravity sag below y=1.0, got {tail:?}"
        );
        assert!(
            ((tail - head).length() - 1.0).abs() < 1e-4,
            "bone length drifted: {}",
            (tail - head).length()
        );
        let q = Quat::from_slice(&rots[0..4]);
        assert!((q.length() - 1.0).abs() < 1e-5);
        assert!(q.angle_between(Quat::IDENTITY) > 0.2);
    }

    #[test]
    fn spring_bone_solver_sphere_collider_pushout() {
        // Bone hangs down from (0, 1, 0) to (0, 0, 0); sphere sits at (0.05, 0.1, 0) with r=0.4.
        let rest_t = [
            Vec3::new(0.0, 1.0, 0.0),
            Vec3::new(0.0, -1.0, 0.0),
            Vec3::new(0.05, 0.1, 0.0),
        ];
        let rest_r = [Quat::IDENTITY; 3];
        let rest_s = [Vec3::ONE; 3];
        let parents = [None, Some(0), None];
        let mut worlds = [
            Mat4::from_translation(rest_t[0]),
            Mat4::from_translation(Vec3::ZERO),
            Mat4::from_translation(rest_t[2]),
        ];
        let mut rots = [0.0_f32; 12];
        for i in 0..3 {
            rots[4 * i + 3] = 1.0;
        }

        let sphere_radius = 0.4_f32;
        let hit_radius = 0.05_f32;
        let cfg = VrmSpringBoneConfig {
            colliders: vec![SpringCollider {
                node: 2,
                shape: SpringColliderShape::Sphere {
                    offset: [0.0; 3],
                    radius: sphere_radius,
                },
            }],
            chains: vec![SpringChain {
                name: "pendulum".to_owned(),
                joints: vec![
                    SpringJoint {
                        node: 0,
                        hit_radius,
                        stiffness: 1.0,
                        gravity_power: 4.0,
                        gravity_dir: [0.0, -1.0, 0.0],
                        drag_force: 0.3,
                    },
                    SpringJoint {
                        node: 1,
                        hit_radius,
                        stiffness: 1.0,
                        gravity_power: 4.0,
                        gravity_dir: [0.0, -1.0, 0.0],
                        drag_force: 0.3,
                    },
                ],
                collider_indices: vec![0],
                center: None,
            }],
        };

        let mut solver = SpringBoneSolver::new(cfg, &worlds, &parents);
        for _ in 0..20 {
            assert!(solver.step(
                1.0 / 60.0,
                &mut worlds,
                &mut rots,
                &parents,
                &rest_t,
                &rest_r,
                &rest_s,
            ));
        }

        let head = worlds[0].w_axis.truncate();
        let tail = worlds[1].w_axis.truncate();
        let dist = (tail - rest_t[2]).length();
        assert!(
            dist >= sphere_radius + hit_radius - 2e-3,
            "tail penetrated sphere: dist={dist} min={}",
            sphere_radius + hit_radius
        );
        assert!(((tail - head).length() - 1.0).abs() < 1e-4);
    }

    #[test]
    fn spring_bone_solver_capsule_collider_pushout() {
        let rest_t = [
            Vec3::new(0.0, 1.0, 0.0),
            Vec3::new(0.0, -1.0, 0.0),
            Vec3::new(0.0, 0.05, 0.0),
        ];
        let rest_r = [Quat::IDENTITY; 3];
        let rest_s = [Vec3::ONE; 3];
        let parents = [None, Some(0), None];
        let mut worlds = [
            Mat4::from_translation(rest_t[0]),
            Mat4::from_translation(Vec3::ZERO),
            Mat4::from_translation(rest_t[2]),
        ];
        let mut rots = [0.0_f32; 12];
        for i in 0..3 {
            rots[4 * i + 3] = 1.0;
        }

        let cap_radius = 0.3_f32;
        let hit_radius = 0.05_f32;
        let cap_a = [0.05, 0.0, -0.5];
        let cap_b = [0.05, 0.0, 0.5];
        let cfg = VrmSpringBoneConfig {
            colliders: vec![SpringCollider {
                node: 2,
                shape: SpringColliderShape::Capsule {
                    offset: cap_a,
                    tail: cap_b,
                    radius: cap_radius,
                },
            }],
            chains: vec![SpringChain {
                name: "ribbon".to_owned(),
                joints: vec![
                    SpringJoint {
                        node: 0,
                        hit_radius,
                        stiffness: 0.5,
                        gravity_power: 5.0,
                        gravity_dir: [0.0, -1.0, 0.0],
                        drag_force: 0.25,
                    },
                    SpringJoint {
                        node: 1,
                        hit_radius,
                        stiffness: 0.5,
                        gravity_power: 5.0,
                        gravity_dir: [0.0, -1.0, 0.0],
                        drag_force: 0.25,
                    },
                ],
                collider_indices: vec![0],
                center: None,
            }],
        };

        let mut solver = SpringBoneSolver::new(cfg, &worlds, &parents);
        for _ in 0..20 {
            assert!(solver.step(
                1.0 / 60.0,
                &mut worlds,
                &mut rots,
                &parents,
                &rest_t,
                &rest_r,
                &rest_s,
            ));
        }

        let head = worlds[0].w_axis.truncate();
        let tail = worlds[1].w_axis.truncate();
        let a_world = worlds[2].transform_point3(Vec3::from_array(cap_a));
        let b_world = worlds[2].transform_point3(Vec3::from_array(cap_b));
        let ab = b_world - a_world;
        let param = ((tail - a_world).dot(ab) / ab.length_squared()).clamp(0.0, 1.0);
        let closest = a_world + ab * param;
        let dist = (tail - closest).length();
        assert!(
            dist >= cap_radius + hit_radius - 2e-3,
            "tail penetrated capsule: dist={dist} min={}",
            cap_radius + hit_radius
        );
        assert!(((tail - head).length() - 1.0).abs() < 1e-4);
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn spring_bone_solver_zero_nan_stability_on_extreme_inputs() {
        // Tail starts dead-center inside both a sphere and a degenerate capsule;
        // test zero/negative/NaN/huge dt, anti-parallel gravity, and 300 steps.
        let rest_t = [
            Vec3::new(0.0, 1.0, 0.0),
            Vec3::new(0.0, -1.0, 0.0),
            Vec3::ZERO,
        ];
        let rest_r = [Quat::IDENTITY; 3];
        let rest_s = [Vec3::ONE; 3];
        let parents = [None, Some(0), None];
        let mut worlds = [
            Mat4::from_translation(rest_t[0]),
            Mat4::from_translation(Vec3::ZERO),
            Mat4::from_translation(Vec3::ZERO),
        ];
        let mut rots = [0.0_f32; 12];
        for i in 0..3 {
            rots[4 * i + 3] = 1.0;
        }

        let cfg = VrmSpringBoneConfig {
            colliders: vec![
                SpringCollider {
                    node: 2,
                    shape: SpringColliderShape::Sphere {
                        offset: [0.0; 3],
                        radius: 0.25,
                    },
                },
                SpringCollider {
                    node: 2,
                    shape: SpringColliderShape::Capsule {
                        offset: [0.0; 3],
                        tail: [0.0; 3],
                        radius: 0.25,
                    },
                },
            ],
            chains: vec![SpringChain {
                name: "extreme".to_owned(),
                joints: vec![
                    SpringJoint {
                        node: 0,
                        hit_radius: 0.05,
                        stiffness: 500.0,
                        gravity_power: 100.0,
                        gravity_dir: [0.0, 1.0, 0.0],
                        drag_force: 0.0,
                    },
                    SpringJoint {
                        node: 1,
                        hit_radius: 0.05,
                        stiffness: 500.0,
                        gravity_power: 100.0,
                        gravity_dir: [0.0, 1.0, 0.0],
                        drag_force: 0.0,
                    },
                ],
                collider_indices: vec![0, 1],
                center: None,
            }],
        };

        let mut solver = SpringBoneSolver::new(cfg, &worlds, &parents);
        assert!(!solver.step(
            0.0,
            &mut worlds,
            &mut rots,
            &parents,
            &rest_t,
            &rest_r,
            &rest_s
        ));
        assert!(!solver.step(
            -1.0,
            &mut worlds,
            &mut rots,
            &parents,
            &rest_t,
            &rest_r,
            &rest_s
        ));
        assert!(!solver.step(
            f32::NAN,
            &mut worlds,
            &mut rots,
            &parents,
            &rest_t,
            &rest_r,
            &rest_s,
        ));
        assert!(!solver.step(
            f32::INFINITY,
            &mut worlds,
            &mut rots,
            &parents,
            &rest_t,
            &rest_r,
            &rest_s,
        ));

        for dt in [10.0_f32, 0.25, 1.0 / 30.0, 1.0 / 60.0, 1.0 / 240.0] {
            for _ in 0..60 {
                assert!(solver.step(
                    dt,
                    &mut worlds,
                    &mut rots,
                    &parents,
                    &rest_t,
                    &rest_r,
                    &rest_s,
                ));
            }
        }

        assert!(worlds.iter().all(Mat4::is_finite));
        assert!(rots.iter().all(|v| v.is_finite()));
        for chunk in rots.chunks_exact(4) {
            let len = Quat::from_slice(chunk).length();
            assert!((len - 1.0).abs() < 1e-4, "non-unit quat len={len}");
        }
    }

    #[test]
    fn over_256_joint_rig_with_bounded_active_joints_is_gpu_compatible_and_populates_gpu_morphs() {
        let (mut doc, mut bin) = triangle();
        // Add smooth normals, JOINTS_0, WEIGHTS_0, and 1 morph target on a 300-joint skin
        // where only joint 0 has positive weight.
        let norm_off = bin.len();
        for _ in 0..3 {
            for val in [0.0_f32, 0.0, 1.0] {
                bin.extend(val.to_le_bytes());
            }
        }
        let joints_off = bin.len();
        bin.extend([0u8; 12]);
        let weights_off = bin.len();
        for _ in 0..3 {
            bin.extend([255u8, 0, 0, 0]);
        }
        let delta_off = bin.len();
        for _ in 0..3 {
            for val in [0.0_f32, 0.5, 0.0] {
                bin.extend(val.to_le_bytes());
            }
        }
        let views = doc["bufferViews"].as_array_mut().unwrap();
        views.push(json!({"buffer": 0, "byteOffset": norm_off, "byteLength": 36}));
        views.push(json!({"buffer": 0, "byteOffset": joints_off, "byteLength": 12}));
        views.push(json!({"buffer": 0, "byteOffset": weights_off, "byteLength": 12}));
        views.push(json!({"buffer": 0, "byteOffset": delta_off, "byteLength": 36}));
        let accessors = doc["accessors"].as_array_mut().unwrap();
        accessors.push(json!({"bufferView": 2, "componentType": 5126, "count": 3, "type": "VEC3"}));
        accessors.push(json!({"bufferView": 3, "componentType": 5121, "count": 3, "type": "VEC4"}));
        accessors.push(json!({"bufferView": 4, "componentType": 5121, "count": 3, "type": "VEC4", "normalized": true}));
        accessors.push(json!({"bufferView": 5, "componentType": 5126, "count": 3, "type": "VEC3"}));

        let prim = &mut doc["meshes"][0]["primitives"][0];
        prim["attributes"]["NORMAL"] = json!(3);
        prim["attributes"]["JOINTS_0"] = json!(4);
        prim["attributes"]["WEIGHTS_0"] = json!(5);
        prim["targets"] = json!([{"POSITION": 6}]);

        let mut nodes = vec![json!({"mesh": 0, "skin": 0})];
        let mut joints_list = Vec::with_capacity(300);
        for idx in 1..=300 {
            nodes.push(json!({"name": format!("j{idx}")}));
            joints_list.push(idx);
        }
        let roots: Vec<usize> = (0..=300).collect();
        doc["nodes"] = json!(nodes);
        doc["scenes"][0]["nodes"] = json!(roots);
        doc["skins"] = json!([{"joints": joints_list}]);

        let bytes = pack(doc, bin);
        let (scene, rig) = rigged_glb(&bytes).unwrap();
        scene.validate().unwrap();
        assert!(
            rig.gpu_compatible(),
            "300-joint rig with 1 active joint must be GPU-compatible"
        );
        assert_eq!(rig.skin_count(), 1);
        assert!(rig.skin_joint_bind(0, 299).is_some());
        assert!(rig.skin_joint_bind(0, 300).is_none());
        let gpu_morph = scene
            .morph_targets_for(0)
            .expect("GPU morph target data populated on GLB import");
        assert_eq!(gpu_morph.target_count, 1);
        assert_eq!(gpu_morph.position_deltas.len(), 3);
        assert!((gpu_morph.position_deltas[0][1] - 0.5).abs() < 1e-6);
    }

    #[test]
    fn vrm0_parses_blend_shape_master_look_at_target_names_and_uv1() {
        let (mut doc, mut bin) = triangle();
        let uv1_off = bin.len();
        for uv in [[0.25_f32, 0.75], [0.5, 0.25], [1.0, 0.0]] {
            bin.extend(uv[0].to_le_bytes());
            bin.extend(uv[1].to_le_bytes());
        }
        let delta_off = bin.len();
        for _ in 0..3 {
            for val in [0.0_f32, 0.2, 0.0] {
                bin.extend(val.to_le_bytes());
            }
        }
        let views = doc["bufferViews"].as_array_mut().unwrap();
        views.push(json!({"buffer": 0, "byteOffset": uv1_off, "byteLength": 24}));
        views.push(json!({"buffer": 0, "byteOffset": delta_off, "byteLength": 36}));
        let accessors = doc["accessors"].as_array_mut().unwrap();
        accessors.push(json!({"bufferView": 2, "componentType": 5126, "count": 3, "type": "VEC2"}));
        accessors.push(json!({"bufferView": 3, "componentType": 5126, "count": 3, "type": "VEC3"}));
        doc["meshes"][0]["extras"] = json!({"targetNames": ["Fcl_EYE_Close"]});
        let prim = &mut doc["meshes"][0]["primitives"][0];
        prim["attributes"]["TEXCOORD_1"] = json!(3);
        prim["targets"] = json!([{"POSITION": 4}]);
        doc["extensions"] = json!({
            "VRM": {
                "blendShapeMaster": {
                    "blendShapeGroups": [
                        {
                            "name": "Blink",
                            "presetName": "blink",
                            "isBinary": true,
                            "binds": [{"mesh": 0, "index": 0, "weight": 80.0}]
                        }
                    ]
                },
                "firstPerson": {
                    "firstPersonBone": 0,
                    "firstPersonBoneOffset": {"x": 0.0, "y": 0.06, "z": 0.0},
                    "lookAtTypeName": "Bone",
                    "lookAtHorizontalInner": {"xRange": 90.0, "yRange": 10.0},
                    "lookAtHorizontalOuter": {"xRange": 90.0, "yRange": 12.0},
                    "lookAtVerticalDown": {"xRange": 90.0, "yRange": 8.0},
                    "lookAtVerticalUp": {"xRange": 90.0, "yRange": 11.0}
                }
            }
        });
        let bytes = pack(doc, bin);
        let (scene, rig) = rigged_glb(&bytes).unwrap();
        scene.validate().unwrap();
        let blink = rig
            .expressions()
            .iter()
            .find(|e| e.preset.as_deref() == Some("blink"))
            .expect("blink expression");
        assert!(blink.is_binary);
        assert_eq!(blink.binds.len(), 1);
        assert!((blink.binds[0].weight - 0.8).abs() < 1e-5);
        assert_eq!(blink.binds[0].geometry, Some(0));
        let look_at = rig.look_at().expect("lookAt parsed");
        assert_eq!(look_at.kind, "bone");
        assert!((look_at.offset_from_head[1] - 0.06).abs() < 1e-6);
        assert!((look_at.horizontal_outer.output_scale - 12.0).abs() < 1e-5);
        assert_eq!(
            rig.morph_target_names().get(&0).map(Vec::as_slice),
            Some(&["Fcl_EYE_Close".to_string()][..])
        );
        let custom = scene
            .geometry_custom_attrs
            .first()
            .expect("custom attrs for geom 0");
        assert_eq!(custom.len(), 1);
        assert_eq!(custom[0].name, "a_uv1");
        assert_eq!(custom[0].divisor, 0);
        assert!((custom[0].data[0][0] - 0.25).abs() < 1e-6);
        assert!((custom[0].data[0][1] - 0.75).abs() < 1e-6);
    }

    #[test]
    fn vrm1_parses_expressions_preset_custom_and_look_at() {
        let (mut doc, mut bin) = triangle();
        let delta_off = bin.len();
        for _ in 0..3 {
            for val in [0.0_f32, 0.1, 0.0] {
                bin.extend(val.to_le_bytes());
            }
        }
        doc["bufferViews"]
            .as_array_mut()
            .unwrap()
            .push(json!({"buffer": 0, "byteOffset": delta_off, "byteLength": 36}));
        doc["accessors"]
            .as_array_mut()
            .unwrap()
            .push(json!({"bufferView": 2, "componentType": 5126, "count": 3, "type": "VEC3"}));
        doc["meshes"][0]["primitives"][0]["targets"] = json!([{"POSITION": 3}]);
        doc["extensions"] = json!({
            "VRMC_vrm": {
                "specVersion": "1.0",
                "expressions": {
                    "preset": {
                        "happy": {
                            "morphTargetBinds": [{"node": 0, "index": 0, "weight": 0.9}]
                        }
                    },
                    "custom": {
                        "blush": {
                            "isBinary": true,
                            "morphTargetBinds": [{"node": 0, "index": 0, "weight": 1.0}]
                        }
                    }
                },
                "lookAt": {
                    "type": "expression",
                    "offsetFromHeadBone": [0.0, 0.08, 0.02],
                    "rangeMapHorizontalInner": {"inputMaxValue": 90.0, "outputScale": 1.0},
                    "rangeMapHorizontalOuter": {"inputMaxValue": 90.0, "outputScale": 1.0},
                    "rangeMapVerticalDown": {"inputMaxValue": 90.0, "outputScale": 0.7},
                    "rangeMapVerticalUp": {"inputMaxValue": 90.0, "outputScale": 0.8}
                }
            }
        });
        let bytes = pack(doc, bin);
        let (_, rig) = rigged_glb(&bytes).unwrap();
        let happy = rig
            .expressions()
            .iter()
            .find(|e| e.preset.as_deref() == Some("happy"))
            .expect("preset happy");
        assert!((happy.binds[0].weight - 0.9).abs() < 1e-6);
        let blush = rig
            .expressions()
            .iter()
            .find(|e| e.name == "blush")
            .expect("custom blush");
        assert!(blush.is_binary);
        let look_at = rig.look_at().expect("vrm1 lookAt");
        assert_eq!(look_at.kind, "expression");
        assert!((look_at.offset_from_head[2] - 0.02).abs() < 1e-6);
        assert!((look_at.vertical_up.output_scale - 0.8).abs() < 1e-6);
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn vrm_runtime_expressions_overrides_look_at_trs_and_auto_head_split() {
        // Skinned 2-triangle mesh: tri 0 bound to hips (node 0), tri 1 bound to head (node 1).
        let (mut doc, mut bin) = triangle();
        // Rebuild positions (6 verts), normals (6 verts), indices (6 u16), joints (6 u16x4),
        // weights (6 f32x4), morph delta (6 vec3), inverseBindMatrices (2 mat4).
        bin.clear();
        let pos: [[f32; 3]; 6] = [
            [-0.5, 0.0, 0.0],
            [0.5, 0.0, 0.0],
            [0.0, 0.5, 0.0],
            [-0.2, 1.4, 0.0],
            [0.2, 1.4, 0.0],
            [0.0, 1.7, 0.0],
        ];
        let pos_off = bin.len();
        for p in &pos {
            for f in p {
                bin.extend(f.to_le_bytes());
            }
        }
        let nrm_off = bin.len();
        for _ in 0..6 {
            for f in [0.0_f32, 0.0, 1.0] {
                bin.extend(f.to_le_bytes());
            }
        }
        let idx_off = bin.len();
        for i in 0_u16..6 {
            bin.extend(i.to_le_bytes());
        }
        let jnt_off = bin.len();
        for v in 0..6 {
            let j = u16::from(v >= 3);
            for x in [j, 0, 0, 0] {
                bin.extend(x.to_le_bytes());
            }
        }
        let wgt_off = bin.len();
        for _ in 0..6 {
            for f in [1.0_f32, 0.0, 0.0, 0.0] {
                bin.extend(f.to_le_bytes());
            }
        }
        let dlt_off = bin.len();
        for _ in 0..6 {
            for f in [0.0_f32, 0.05, 0.0] {
                bin.extend(f.to_le_bytes());
            }
        }
        let ibm_off = bin.len();
        for _ in 0..2 {
            for f in glam::Mat4::IDENTITY.to_cols_array() {
                bin.extend(f.to_le_bytes());
            }
        }
        doc["bufferViews"] = json!([
            {"buffer": 0, "byteOffset": pos_off, "byteLength": 72},
            {"buffer": 0, "byteOffset": nrm_off, "byteLength": 72},
            {"buffer": 0, "byteOffset": idx_off, "byteLength": 12},
            {"buffer": 0, "byteOffset": jnt_off, "byteLength": 48},
            {"buffer": 0, "byteOffset": wgt_off, "byteLength": 96},
            {"buffer": 0, "byteOffset": dlt_off, "byteLength": 72},
            {"buffer": 0, "byteOffset": ibm_off, "byteLength": 128}
        ]);
        doc["accessors"] = json!([
            {"bufferView": 0, "componentType": 5126, "count": 6, "type": "VEC3", "min": [-0.5, 0.0, 0.0], "max": [0.5, 1.7, 0.0]},
            {"bufferView": 1, "componentType": 5126, "count": 6, "type": "VEC3"},
            {"bufferView": 2, "componentType": 5123, "count": 6, "type": "SCALAR"},
            {"bufferView": 3, "componentType": 5123, "count": 6, "type": "VEC4"},
            {"bufferView": 4, "componentType": 5126, "count": 6, "type": "VEC4"},
            {"bufferView": 5, "componentType": 5126, "count": 6, "type": "VEC3"},
            {"bufferView": 6, "componentType": 5126, "count": 2, "type": "MAT4"}
        ]);
        doc["materials"] = json!([{"name": "face", "pbrMetallicRoughness": {"baseColorFactor": [1.0, 1.0, 1.0, 1.0]}}]);
        doc["meshes"] = json!([{
            "primitives": [{
                "attributes": {"POSITION": 0, "NORMAL": 1, "JOINTS_0": 3, "WEIGHTS_0": 4},
                "indices": 2,
                "material": 0,
                "targets": [{"POSITION": 5}, {"POSITION": 5}]
            }]
        }]);
        doc["skins"] = json!([{"inverseBindMatrices": 6, "joints": [0, 1]}]);
        doc["nodes"] = json!([
            {"name": "hips", "translation": [0.0, 0.9, 0.0], "children": [1]},
            {"name": "head", "translation": [0.0, 0.5, 0.0], "children": [2]},
            {"name": "leftEye", "translation": [-0.03, 0.05, 0.05]},
            {"name": "body_mesh", "mesh": 0, "skin": 0}
        ]);
        doc["scenes"] = json!([{"nodes": [0, 3]}]);
        doc["extensions"] = json!({
            "VRMC_vrm": {
                "specVersion": "1.0",
                "humanoid": {
                    "humanBones": {
                        "hips": {"node": 0},
                        "head": {"node": 1},
                        "leftEye": {"node": 2}
                    }
                },
                "firstPerson": {
                    "meshAnnotations": [{"node": 3, "type": "auto"}]
                },
                "expressions": {
                    "preset": {
                        "happy": {
                            "overrideBlink": "block",
                            "morphTargetBinds": [{"node": 3, "index": 0, "weight": 0.8}],
                            "materialColorBinds": [{"material": 0, "type": "color", "targetValue": [1.0, 0.5, 0.5, 1.0]}]
                        },
                        "blink": {
                            "morphTargetBinds": [{"node": 3, "index": 1, "weight": 1.0}]
                        }
                    }
                },
                "lookAt": {
                    "type": "bone",
                    "rangeMapHorizontalInner": {"inputMaxValue": 90.0, "outputScale": 10.0},
                    "rangeMapHorizontalOuter": {"inputMaxValue": 90.0, "outputScale": 10.0},
                    "rangeMapVerticalDown": {"inputMaxValue": 90.0, "outputScale": 10.0},
                    "rangeMapVerticalUp": {"inputMaxValue": 90.0, "outputScale": 10.0}
                }
            }
        });
        let bytes = pack(doc, bin);
        let (mut scene, mut rig) = rigged_glb(&bytes).unwrap();
        // Auto first-person partitions indices in-place [body..., head...] with zero extra draws
        // or duplicated vertex buffers!
        assert_eq!(scene.instances.len(), 1);
        assert_eq!(rig.first_person_head_ranges(), &[(0, 3)]);
        assert_eq!(scene.geometries[0].indices, vec![0, 1, 2, 3, 4, 5]);
        assert!(scene.morph_targets_for(0).is_some());

        // Expression evaluator: happy blocks blink and emits material 0 base_color override.
        rig.set_expression_weight("happy", 1.0);
        rig.set_expression_weight("blink", 1.0);
        let (geom_weights, mat_binds) = rig.evaluate_expressions();
        assert_eq!(geom_weights.len(), 1);
        let w0 = &geom_weights[&0];
        assert!((w0[0] - 0.8).abs() < 1e-5);
        assert!(
            w0.get(1).copied().unwrap_or(0.0).abs() < 1e-5,
            "overrideBlink=block must suppress blink weight"
        );
        assert!(!mat_binds.is_empty());
        assert!((mat_binds[0].3[1] - 0.5).abs() < 1e-5);

        // LookAt bone mode rotates leftEye bone.
        let eye_before = rig.current_rotations()[8..12].to_vec();
        rig.apply_look_at_angles(45.0, 20.0);
        let eye_after = rig.current_rotations()[8..12].to_vec();
        assert_ne!(
            eye_before, eye_after,
            "LookAt bone mode must rotate eye bone"
        );

        // Per-bone TRS translation & scale affect world matrix.
        rig.set_bone_trs(0, Some([0.0, 1.5, 0.0]), None, Some([2.0, 2.0, 2.0]))
            .unwrap();
        let rots = rig.current_rotations().to_vec();
        rig.pose(&mut scene, &rots).unwrap();
        let worlds = rig.node_worlds();
        assert!((worlds[0].w_axis.y - 1.5).abs() < 1e-5);
        assert!((worlds[0].x_axis.length() - 2.0).abs() < 1e-5);

        // Normalized humanoid pose + hips delta scales by hips height.
        rig.set_normalized_humanoid_pose(
            &["head"],
            &[glam::Quat::from_rotation_y(0.5)],
            Some(glam::Vec3::new(0.0, 0.2, 0.0)),
            0.9,
        )
        .unwrap();
        let rots2 = rig.current_rotations().to_vec();
        rig.pose(&mut scene, &rots2).unwrap();
        let worlds2 = rig.node_worlds();
        assert!((worlds2[0].w_axis.y - 1.1).abs() < 1e-4);
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn append_sidecar_spring_bones_adds_chains_and_steps_under_gravity() {
        let mut tri_bin = Vec::new();
        for p in [[0.0_f32, 0.0, 0.0], [0.1, 0.0, 0.0], [0.0, 0.1, 0.0]] {
            for v in p {
                tri_bin.extend_from_slice(&v.to_le_bytes());
            }
        }
        let base_doc = serde_json::json!({
            "asset": { "version": "2.0" },
            "scene": 0,
            "scenes": [{ "nodes": [0] }],
            "buffers": [{ "byteLength": tri_bin.len() }],
            "bufferViews": [{ "buffer": 0, "byteOffset": 0, "byteLength": tri_bin.len() }],
            "accessors": [{
                "bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3",
                "min": [0.0, 0.0, 0.0], "max": [0.1, 0.1, 0.0]
            }],
            "meshes": [{ "primitives": [{ "attributes": { "POSITION": 0 } }] }],
            "nodes": [
                { "name": "Hips", "mesh": 0, "translation": [0.0, 0.9, 0.0] }
            ],
            "extensions": {
                "VRMC_vrm": {
                    "specVersion": "1.0",
                    "humanoid": { "humanBones": { "hips": { "node": 0 } } }
                }
            }
        });
        let outfit_doc = serde_json::json!({
            "asset": { "version": "2.0" },
            "scene": 0,
            "scenes": [{ "nodes": [0] }],
            "buffers": [{ "byteLength": tri_bin.len() }],
            "bufferViews": [{ "buffer": 0, "byteOffset": 0, "byteLength": tri_bin.len() }],
            "accessors": [{
                "bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3",
                "min": [0.0, 0.0, 0.0], "max": [0.1, 0.1, 0.0]
            }],
            "meshes": [{ "primitives": [{ "attributes": { "POSITION": 0 } }] }],
            "nodes": [
                { "name": "Hips", "mesh": 0, "translation": [0.0, 0.9, 0.0], "children": [1] },
                { "name": "Skirt_01", "translation": [0.0, -0.1, 0.2], "children": [2] },
                { "name": "Skirt_02", "translation": [0.0, -0.1, 0.2] }
            ],
            "extensions": {
                "VRMC_springBone": {
                    "specVersion": "1.0",
                    "colliders": [{ "node": 0, "shape": { "sphere": { "offset": [0.0, 0.0, 0.0], "radius": 0.1 } } }],
                    "colliderGroups": [{ "colliders": [0] }],
                    "springs": [{
                        "name": "outfit_skirt",
                        "joints": [
                            { "node": 1, "hitRadius": 0.02, "stiffness": 0.2, "gravityPower": 1.0, "gravityDir": [0.0, -1.0, 0.0], "dragForce": 0.2 },
                            { "node": 2, "hitRadius": 0.02, "stiffness": 0.2, "gravityPower": 1.0, "gravityDir": [0.0, -1.0, 0.0], "dragForce": 0.2 }
                        ],
                        "colliderGroups": [0]
                    }]
                }
            }
        });
        let base_bytes = pack(base_doc, tri_bin.clone());
        let outfit_bytes = pack(outfit_doc, tri_bin);
        let (mut base_scene, mut base_rig) = rigged_glb(&base_bytes).unwrap();
        let (_outfit_scene, outfit_rig) = rigged_glb(&outfit_bytes).unwrap();
        assert!(base_rig.spring_bones_config().is_none());
        assert!(outfit_rig.spring_bones_config().is_some());

        let base_rots = base_rig.rotations();
        let base_node_len = base_rig.node_count();
        let mut bone_map = vec![Some(0), None, None];
        let tag = base_rig.append_sidecar_spring_bones(&outfit_rig, &mut bone_map);
        assert!(tag.is_some());
        assert!(
            bone_map[1].is_some(),
            "outfit spring joint 1 must be appended and mapped"
        );
        assert!(
            bone_map[2].is_some(),
            "outfit spring joint 2 must be appended and mapped"
        );
        assert!(base_rig.spring_bones_config().is_some());
        // Base-actor pose arrays allocated BEFORE outfit attach must still succeed!
        base_rig.pose(&mut base_scene, &base_rots).unwrap();

        let sb_node = bone_map[1].unwrap();
        let before = base_rig.node_worlds()[sb_node];
        let mut moved = false;
        for _ in 0..8 {
            if base_rig
                .step_spring_bones(
                    1.0 / 60.0,
                    &mut base_scene.instances,
                    &mut base_scene.geometries,
                )
                .unwrap()
            {
                moved = true;
            }
        }
        let after = base_rig.node_worlds()[sb_node];
        assert!(moved, "appended outfit spring bones must simulate");
        assert!(
            (before.y_axis - after.y_axis).length() > 1e-3
                || (before.z_axis - after.z_axis).length() > 1e-3,
            "gravity must rotate appended outfit skirt bone"
        );
        // Detaching outfit spring bones restores base node count and clears outfit chains/colliders.
        base_rig.detach_sidecar_spring_bones(tag);
        assert_eq!(base_rig.node_count(), base_node_len);
        assert!(base_rig.spring_bones_config().is_none());
    }

    #[test]
    fn vrm0_main_tex_st_and_look_at_and_override_additive_blend() {
        use crate::glb::tests::{pack, triangle};
        use crate::rigged_glb;
        use serde_json::json;

        let (mut doc, bin) = triangle();
        doc["materials"] = json!([{ "name": "EyeMat" }]);
        doc["nodes"] = json!([
            { "name": "hips", "mesh": 0, "children": [1] },
            { "name": "head", "translation": [0.0, 1.5, 0.0], "children": [2] },
            { "name": "leftEye", "translation": [-0.03, 0.05, -0.05] }
        ]);
        doc["extensions"] = json!({
            "VRM": {
                "humanoid": {
                    "humanBones": [
                        { "bone": "hips", "node": 0 },
                        { "bone": "head", "node": 1 },
                        { "bone": "leftEye", "node": 2 }
                    ]
                },
                "firstPerson": {
                    "firstPersonBone": 1,
                    "lookAtTypeName": "Bone"
                },
                "blendShapeMaster": {
                    "blendShapeGroups": [{
                        "name": "Blink",
                        "presetName": "blink",
                        "materialValues": [
                            { "materialName": "EyeMat", "propertyName": "_MainTex_ST", "targetValue": [1.0, 1.0, 0.25, 0.0] },
                            { "materialName": "EyeMat", "propertyName": "_UnknownUnityProp", "targetValue": [0.0, 0.0, 0.0, 0.0] },
                            { "materialName": "EyeMat", "propertyName": "_MatCapColor", "targetValue": [0.5, 0.6, 0.7, 1.0] }
                        ]
                    }]
                }
            }
        });
        let (_scene, mut rig) = rigged_glb(&pack(doc, bin)).unwrap();
        assert!(rig.is_vrm0());
        let binds = &rig.expressions()[0].material_color_binds;
        // _UnknownUnityProp skipped (never mapped to "color"!), _MainTex_ST -> "textureTransform", _MatCapColor -> "matcapColor"
        assert_eq!(binds.len(), 2);
        assert_eq!(binds[0].kind, "textureTransform");
        for (got, want) in binds[0].target_value.iter().zip([1.0_f32, 1.0, 0.25, 0.0]) {
            assert!((got - want).abs() < 1e-6);
        }
        assert_eq!(binds[1].kind, "matcapColor");

        // VRM 0.x character faces -Z in rig space, rotated by Ry(PI) in World placement so world +Z is straight ahead!
        let placement = Mat4::from_rotation_y(std::f32::consts::PI);
        assert!(
            rig.apply_look_at_world(Vec3::new(0.0, 1.5, 5.0), placement)
                .unwrap()
        );
        // Straight ahead in world +Z must produce ~0 deg yaw (NOT 180 deg backwards!).
        let eye_rot = Quat::from_slice(&rig.current_rotations()[8..12]);
        assert!(
            eye_rot.dot(Quat::IDENTITY).abs() > 0.999,
            "VRM 0.x straight-ahead lookAt should be near identity, got {eye_rot:?}"
        );
    }
}
