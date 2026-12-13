//! Reusable hierarchy, skin bindings and staging buffers. No source GLB or
//! texture bytes are retained by a rig.
use std::collections::HashMap;

use anyhow::{Context, Result, ensure};
use glam::{Mat4, Quat, Vec4};

use super::{Data, Node, Skin, flat_normal, import};
use crate::{
    Scene, Vertex,
    motion::{self, Influence},
};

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

    fn commit(&mut self) {
        std::mem::swap(&mut self.matrices, &mut self.staged);
    }
}

pub(super) struct Binding {
    geometry: usize,
    skin: usize,
    flat: bool,
    weighted: bool,
    rest: Vec<Vertex>,
    influences: Vec<Influence>,
    scratch: Vec<Vertex>,
}

impl Binding {
    pub fn new(geometry: usize, skin: usize, flat: bool, len: usize) -> Self {
        Self {
            geometry,
            skin,
            flat,
            weighted: true,
            rest: Vec::with_capacity(len),
            influences: Vec::with_capacity(len),
            scratch: Vec::new(),
        }
    }

    pub fn push(&mut self, rest: Vertex, influence: Influence) {
        // Import validates finite attributes, joint indices and nonnegative
        // weights via skin_vertex. Zero weights have special CPU semantics.
        self.weighted &= influence.weights.iter().any(|&weight| weight > 0.0);
        self.rest.push(rest);
        self.influences.push(influence);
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

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum Skinning {
    Cpu,
    Gpu,
}

/// A reusable rotation rig for the original scene layout returned by [`rigged_glb`].
/// Skinning uses world-space bind transforms and up to four influences per vertex.
/// Node indices, including unused nodes, are in the file's order.
#[derive(Default)]
pub struct Rig {
    pub(super) humanoid: std::collections::BTreeMap<String, usize>,
    pub(super) nodes: Vec<Node>,
    pub(super) order: Vec<(usize, Option<usize>)>,
    // Scratch only. Every reachable node is overwritten in parent-first order.
    pub(super) staged_worlds: Vec<Option<Mat4>>,
    pub(super) palettes: HashMap<usize, Palette>,
    pub(super) bindings: Vec<Binding>,
    // Each draw points at a geometry and, for rigid meshes, a transform node.
    pub(super) draws: Vec<(usize, Option<usize>)>,
}

/// Decode a GLB once and keep reusable rest geometry for live poses.
/// The texture edge limit is 1024 pixels. To keep the extra memory bounded,
/// live rigs may retain up to 500,000 skinned vertices after flat shading.
///
/// # Errors
/// Returns an error if import or rig validation fails or the live pose budget
/// is exceeded. See [`crate::from_glb_with_texture_limit`] for other limits.
pub fn rigged_glb(bytes: &[u8]) -> Result<(Scene, Rig)> {
    import(bytes, 1024, &[], true)
}

impl Rig {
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
        !self.bindings.is_empty()
            && self.bindings.iter().all(|b| !b.flat && b.weighted)
            && self
                .palettes
                .values()
                .all(|p| (1..=Self::GPU_MAX_JOINTS).contains(&p.matrices.len()))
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

    /// Last committed pose for a skin ID from `gpu_bindings`, before actor placement.
    pub(crate) fn palette(&self, skin: usize) -> &[Mat4] {
        &self.palettes[&skin].matrices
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
            skinning == Skinning::Cpu || self.gpu_compatible(),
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
        for &(id, parent) in &self.order {
            let node = &self.nodes[id];
            let rotation = Quat::from_slice(&local_rotations[4 * id..4 * id + 4]);
            let override_rotation = if node.matrix.is_some() {
                ensure!(rotation == Quat::IDENTITY, "cannot rotate a matrix node");
                None
            } else {
                Some(rotation)
            };
            let base = parent
                .and_then(|i| self.staged_worlds[i])
                .unwrap_or(Mat4::IDENTITY);
            let world = base * node.local(override_rotation)?;
            ensure!(world.is_finite(), "non-finite node transform");
            self.staged_worlds[id] = Some(world);
        }
        for (&(geometry, node), instance) in self.draws.iter().zip(instances.iter()) {
            ensure!(
                geometry == instance.geometry && geometry < geometries.len(),
                "rig geometry mismatch"
            );
            if let Some(id) = node {
                ensure!(
                    self.staged_worlds[id]
                        .is_some_and(|world| crate::scene::affine(world)
                            && crate::scene::affine(root * world)),
                    "invalid rigid transform"
                );
            }
        }
        for palette in self.palettes.values_mut() {
            palette.stage(&self.staged_worlds)?;
        }
        for binding in &mut self.bindings {
            let target = &geometries[binding.geometry];
            ensure!(
                target.vertices.len() == binding.rest.len(),
                "rig vertex count mismatch"
            );
            if skinning == Skinning::Cpu {
                binding.stage(&self.palettes[&binding.skin].staged)?;
            }
        }

        // All fallible work precedes the commit. Keep user-owned UVs and colors.
        for palette in self.palettes.values_mut() {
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
        for (&(_, node), instance) in self.draws.iter().zip(instances.iter_mut()) {
            if let Some(world) = node.and_then(|id| self.staged_worlds[id]) {
                instance.transform = world;
            }
        }
        Ok(())
    }
}
