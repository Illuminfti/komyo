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
}

impl Palette {
    pub fn new(source: &Skin, worlds: &[Option<Mat4>], data: &Data<'_>) -> Result<Self> {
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
            matrices: vec![Mat4::IDENTITY; binds.len()],
            binds,
        };
        palette.update(worlds)?;
        Ok(palette)
    }

    fn update(&mut self, worlds: &[Option<Mat4>]) -> Result<()> {
        for (&(id, bind), matrix) in self.binds.iter().zip(&mut self.matrices) {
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
}

pub(super) struct Binding {
    geometry: usize,
    skin: usize,
    flat: bool,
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
            rest: Vec::with_capacity(len),
            influences: Vec::with_capacity(len),
            scratch: vec![Vertex::default(); len],
        }
    }

    pub fn push(&mut self, rest: Vertex, influence: Influence) {
        self.rest.push(rest);
        self.influences.push(influence);
    }
}

/// A reusable rotation rig for the original scene layout returned by [`rigged_glb`].
/// Skinning uses world-space bind transforms and up to four influences per vertex.
/// Node indices, including unused nodes, are in the file's order.
#[derive(Default)]
pub struct Rig {
    pub(super) humanoid: std::collections::BTreeMap<String, usize>,
    pub(super) nodes: Vec<Node>,
    pub(super) order: Vec<(usize, Option<usize>)>,
    pub(super) worlds: Vec<Option<Mat4>>,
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
        )
    }
    pub(crate) fn pose_parts(
        &mut self,
        instances: &mut [crate::Instance],
        geometries: &mut [crate::Geometry],
        local_rotations: &[f32],
        root: Mat4,
    ) -> Result<()> {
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
                .and_then(|i| self.worlds[i])
                .unwrap_or(Mat4::IDENTITY);
            let world = base * node.local(override_rotation)?;
            ensure!(world.is_finite(), "non-finite node transform");
            self.worlds[id] = Some(world);
        }
        for (&(geometry, node), instance) in self.draws.iter().zip(instances.iter()) {
            ensure!(
                geometry == instance.geometry && geometry < geometries.len(),
                "rig geometry mismatch"
            );
            if let Some(id) = node {
                ensure!(
                    self.worlds[id]
                        .is_some_and(|world| crate::scene::affine(world)
                            && crate::scene::affine(root * world)),
                    "invalid rigid transform"
                );
            }
        }
        for palette in self.palettes.values_mut() {
            palette.update(&self.worlds)?;
        }
        for binding in &mut self.bindings {
            let target = &geometries[binding.geometry];
            ensure!(
                target.vertices.len() == binding.rest.len(),
                "rig vertex count mismatch"
            );
            let palette = &self.palettes[&binding.skin].matrices;
            motion::deform(
                &binding.rest,
                &binding.influences,
                palette,
                &[],
                &mut binding.scratch,
            )?;
            if binding.flat {
                for triangle in binding.scratch.chunks_exact_mut(3) {
                    flat_normal(triangle);
                }
            }
        }

        // All fallible work precedes the commit. Keep user-owned UVs and colors.
        for binding in &self.bindings {
            let vertices = &mut geometries[binding.geometry].vertices;
            for (dest, src) in vertices.iter_mut().zip(&binding.scratch) {
                dest.position = src.position;
                dest.normal = src.normal;
            }
        }
        for (&(_, node), instance) in self.draws.iter().zip(instances.iter_mut()) {
            if let Some(world) = node.and_then(|id| self.worlds[id]) {
                instance.transform = world;
            }
        }
        Ok(())
    }
}
