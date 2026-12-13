//! Combine independently posed characters and scenery into a single render pass.
//! The world owns the data. A mounted world moves its buffers into the renderer.
use crate::{Instance, Rig, Scene, affine, from_glb, glb::Skinning, rigged_glb};
use anyhow::{Context, Result, ensure};
use glam::Mat4;
use std::ops::Range;

/// The index returned by [`World::add`] is stable for the lifetime of that world.
#[derive(Default)]
#[cfg_attr(target_arch = "wasm32", wasm_bindgen::prelude::wasm_bindgen)]
pub struct World {
    pub(crate) scene: Scene,
    pub(crate) actors: Vec<Actor>,
}

#[derive(Clone, Copy, PartialEq, Eq, Default)]
enum PoseState {
    #[default]
    Clean,
    EagerDirty,
    DeferredDirty,
}

pub(crate) struct Actor {
    root: Mat4,
    facing: Mat4,
    local: Vec<Instance>,
    all_local_identity: bool,
    instances: Range<usize>,
    pub geometry: Range<usize>,
    pub rig: Option<Rig>,
    staged_rotations: Vec<f32>,
    pose_state: PoseState,
}

impl Actor {
    pub(crate) fn placement(&self) -> Mat4 {
        self.root * self.facing
    }

    pub fn place(&mut self, scene: &mut Scene, root: Mat4) -> Result<()> {
        let matrix = root * self.facing;
        ensure!(
            affine(matrix)
                && (self.all_local_identity
                    || self.local.iter().all(|i| affine(matrix * i.transform))),
            "invalid actor placement"
        );
        self.root = root;
        self.write_placement(scene, matrix);
        Ok(())
    }

    fn write_placement(&self, scene: &mut Scene, matrix: Mat4) {
        if self.all_local_identity {
            for out in &mut scene.instances[self.instances.clone()] {
                out.transform = matrix;
            }
        } else {
            for (out, local) in scene.instances[self.instances.clone()]
                .iter_mut()
                .zip(&self.local)
            {
                out.transform = matrix * local.transform;
            }
        }
    }

    pub fn pose(&mut self, scene: &mut Scene, rotations: &[f32]) -> Result<()> {
        self.apply_pose(scene, rotations, Skinning::Cpu)?;
        self.pose_state = PoseState::Clean;
        Ok(())
    }

    #[cfg(test)]
    pub(crate) fn pose_gpu(&mut self, scene: &mut Scene, rotations: &[f32]) -> Result<()> {
        self.apply_pose(scene, rotations, Skinning::Gpu)?;
        self.pose_state = PoseState::Clean;
        Ok(())
    }

    /// Validate and stage a GPU pose, deferring hierarchy and palette math
    /// until [`Self::flush_pose_gpu`] when the rig has no rigid draws and is
    /// provably overflow-free. Falls back to eager atomic validation otherwise.
    pub(crate) fn stage_pose_gpu(&mut self, scene: &mut Scene, rotations: &[f32]) -> Result<()> {
        let rig = self.rig.as_ref().context("actor has no rig")?;
        ensure!(
            self.instances.end <= scene.instances.len(),
            "rig instance count mismatch"
        );
        let geometries = scene
            .geometries
            .get(self.geometry.clone())
            .context("rig geometry mismatch")?;
        if rig.can_defer_gpu_pose() {
            rig.validate_deferred_gpu_pose(&self.local, geometries, rotations)?;
            if self.staged_rotations.len() == rotations.len() {
                self.staged_rotations.copy_from_slice(rotations);
            } else {
                self.staged_rotations.clear();
                self.staged_rotations.extend_from_slice(rotations);
            }
            self.pose_state = PoseState::DeferredDirty;
            return Ok(());
        }
        self.apply_pose(scene, rotations, Skinning::Gpu)?;
        self.pose_state = PoseState::EagerDirty;
        Ok(())
    }

    /// Compute node world transforms for any staged GPU pose. Returns `true` if
    /// the pose changed since the last flush (requiring GPU palette upload).
    pub(crate) fn flush_pose_gpu(&mut self, _scene: &mut Scene) -> bool {
        match self.pose_state {
            PoseState::Clean => false,
            PoseState::EagerDirty => {
                self.pose_state = PoseState::Clean;
                true
            }
            PoseState::DeferredDirty => {
                if let Some(rig) = self.rig.as_mut() {
                    rig.eval_committed_worlds(&self.staged_rotations);
                }
                self.pose_state = PoseState::Clean;
                true
            }
        }
    }

    /// Write projected joint matrices `(vp_root * world[node]) * inv_bind` for
    /// `entries` (`(skin_id, orig_joint_idx)`) directly into `out`.
    pub(crate) fn write_projected_palette(
        &self,
        entries: &[(usize, usize)],
        vp_root: Mat4,
        out: &mut [Mat4],
    ) {
        if let Some(rig) = self.rig.as_ref() {
            rig.write_projected_palette(entries, vp_root, out);
        }
    }

    /// Write unprojected skin matrices `world[node] * inv_bind` for `entries`
    /// (`(skin_id, orig_joint_idx)`) directly into `out`.
    pub(crate) fn write_skin_palette(&self, entries: &[(usize, usize)], out: &mut [Mat4]) {
        if let Some(rig) = self.rig.as_ref() {
            rig.write_skin_palette(entries, out);
        }
    }

    fn apply_pose(
        &mut self,
        scene: &mut Scene,
        rotations: &[f32],
        skinning: Skinning,
    ) -> Result<()> {
        let matrix = self.root * self.facing;
        let rig = self.rig.as_mut().context("actor has no rig")?;
        ensure!(
            self.instances.end <= scene.instances.len(),
            "rig instance count mismatch"
        );
        rig.pose_parts(
            &mut self.local,
            scene
                .geometries
                .get_mut(self.geometry.clone())
                .context("rig geometry mismatch")?,
            rotations,
            matrix,
            skinning,
        )?;
        if rig.has_rigid_draws() {
            self.all_local_identity = self.local.iter().all(|i| i.transform == Mat4::IDENTITY);
        }
        // Placement is unchanged and pose_parts validated every moved rigid node.
        self.write_placement(scene, matrix);
        Ok(())
    }
}
impl World {
    /// Append a GLB at a world transform. A live rig costs extra CPU memory.
    /// A legacy VRM character is turned toward +Z before applying its root.
    ///
    /// # Errors
    /// Invalid assets, transforms and scene budget violations are rejected.
    pub fn add_glb(&mut self, bytes: &[u8], root: Mat4, animated: bool) -> Result<usize> {
        if animated {
            let (scene, rig) = rigged_glb(bytes)?;
            self.append(scene, Some(rig), root)
        } else {
            self.add(from_glb(bytes)?, root)
        }
    }

    /// Append a procedural scene, keeping its internal mesh and material sharing.
    ///
    /// # Errors
    /// Rejects invalid scenes, singular transforms and excessive instance counts.
    pub fn add(&mut self, scene: Scene, root: Mat4) -> Result<usize> {
        self.append(scene, None, root)
    }

    fn append(&mut self, mut src: Scene, rig: Option<Rig>, root: Mat4) -> Result<usize> {
        src.validate()?;
        let dst = &mut self.scene;
        let first = dst.instances.len();
        let end = first + src.instances.len();
        let facing = Mat4::from_rotation_y(src.front_yaw);
        let base = root * facing;
        let all_local_identity = src.instances.iter().all(|i| i.transform == Mat4::IDENTITY);
        ensure!(
            end <= 1_000_000
                && affine(base)
                && (all_local_identity || src.instances.iter().all(|i| affine(base * i.transform))),
            "invalid placement or instance count"
        );
        let g = dst.geometries.len();
        let m = dst.materials.len();
        let t = dst.textures.len();
        let actor = Actor {
            root,
            facing,
            local: src.instances,
            all_local_identity,
            instances: first..end,
            geometry: g..g + src.geometries.len(),
            rig,
            staged_rotations: Vec::new(),
            pose_state: PoseState::Clean,
        };
        for material in &mut src.materials {
            for map in [
                &mut material.base_map,
                &mut material.normal_map,
                &mut material.mr_map,
                &mut material.emissive_map,
            ]
            .into_iter()
            .flatten()
            {
                map.texture += t;
            }
        }
        dst.instances
            .extend(actor.local.iter().map(|local| Instance {
                geometry: local.geometry + g,
                material: local.material + m,
                transform: base * local.transform,
            }));
        dst.geometries.extend(src.geometries);
        dst.materials.extend(src.materials);
        dst.textures.extend(src.textures);
        dst.warnings.extend(src.warnings);
        let id = self.actors.len();
        self.actors.push(actor);
        Ok(id)
    }

    #[must_use]
    pub fn scene(&self) -> &Scene {
        &self.scene
    }
    #[must_use]
    pub fn rig(&self, id: usize) -> Option<&Rig> {
        self.actors.get(id)?.rig.as_ref()
    }

    /// # Errors
    /// Rejects unknown actors and invalid root transforms.
    pub fn place(&mut self, id: usize, root: Mat4) -> Result<()> {
        self.actors
            .get_mut(id)
            .context("unknown actor")?
            .place(&mut self.scene, root)
    }

    /// # Errors
    /// Requires a live rig and one local rotation per source node.
    pub fn pose(&mut self, id: usize, rotations: &[f32]) -> Result<()> {
        self.actors
            .get_mut(id)
            .context("unknown actor")?
            .pose(&mut self.scene, rotations)
    }

    /// Consume the world for a still render. Discards live rig bindings.
    #[must_use]
    pub fn into_scene(self) -> Scene {
        self.scene
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Geometry, Material, Texture, TextureRef, Vertex};
    use glam::{Quat, Vec3};
    use serde_json::{Value, json};

    fn pack_glb(mut doc: Value, mut bin: Vec<u8>) -> Vec<u8> {
        doc["buffers"] = json!([{"byteLength": bin.len()}]);
        let mut json_bytes = serde_json::to_vec(&doc).unwrap();
        json_bytes.resize(json_bytes.len().next_multiple_of(4), b' ');
        bin.resize(bin.len().next_multiple_of(4), 0);
        let mut out = b"glTF".to_vec();
        let word = |n: usize| u32::try_from(n).unwrap().to_le_bytes();
        out.extend(word(2));
        out.extend(word(28 + json_bytes.len() + bin.len()));
        out.extend(word(json_bytes.len()));
        out.extend(b"JSON");
        out.extend(json_bytes);
        out.extend(word(bin.len()));
        out.extend(b"BIN\0");
        out.extend(bin);
        out
    }

    fn pure_skinned_actor() -> Vec<u8> {
        let mut bin = Vec::new();
        for p in [Vec3::ZERO, Vec3::X, Vec3::Y] {
            for x in p.to_array() {
                bin.extend(x.to_le_bytes());
            }
            bin.extend([0u8, 0, 255, 255]);
        }
        bin.extend([0u8; 4]);
        // JOINTS_0 (offset 52, len 12)
        bin.extend([0u8; 12]);
        // WEIGHTS_0 (offset 64, len 12)
        for _ in 0..3 {
            bin.extend([255u8, 0, 0, 0]);
        }
        // IBM (offset 76, len 64)
        for x in Mat4::from_translation(-Vec3::X).to_cols_array() {
            bin.extend(x.to_le_bytes());
        }
        let doc = json!({
            "asset": {"version": "2.0"},
            "bufferViews": [
                {"buffer": 0, "byteOffset": 0, "byteLength": 48, "byteStride": 16},
                {"buffer": 0, "byteOffset": 52, "byteLength": 12},
                {"buffer": 0, "byteOffset": 64, "byteLength": 12},
                {"buffer": 0, "byteOffset": 76, "byteLength": 64}
            ],
            "accessors": [
                {"bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3"},
                {"bufferView": 0, "byteOffset": 12, "componentType": 5121, "normalized": true, "count": 3, "type": "VEC3"},
                {"bufferView": 1, "componentType": 5121, "count": 3, "type": "VEC4"},
                {"bufferView": 2, "componentType": 5121, "count": 3, "type": "VEC4", "normalized": true},
                {"bufferView": 3, "componentType": 5126, "count": 1, "type": "MAT4"}
            ],
            "meshes": [{"primitives": [{"attributes": {"POSITION": 0, "NORMAL": 1, "JOINTS_0": 2, "WEIGHTS_0": 3}}]}],
            "skins": [{"joints": [1], "inverseBindMatrices": 4}],
            "nodes": [{"mesh": 0, "skin": 0}, {"name": "hinge", "translation": [2, 0, 0]}],
            "scenes": [{"nodes": [0, 1]}]
        });
        pack_glb(doc, bin)
    }

    #[test]
    fn resources_are_rebased_and_placements_are_independent() {
        let scene = Scene {
            textures: vec![Texture {
                width: 1,
                height: 1,
                rgba: vec![255; 4],
            }],
            materials: vec![Material {
                base_map: Some(TextureRef::default()),
                ..Material::default()
            }],
            geometries: vec![Geometry {
                vertices: vec![Vertex::default(); 3],
                indices: vec![0, 1, 2],
            }],
            instances: vec![Instance::default()],
            ..Scene::default()
        };
        let mut world = World::default();
        world.add(scene.clone(), Mat4::IDENTITY).unwrap();
        let id = world.add(scene, Mat4::from_translation(Vec3::X)).unwrap();
        assert_eq!(id, 1);
        assert!(world.place(id, Mat4::ZERO).is_err());
        assert_eq!(
            world.scene().instances[id].transform.w_axis.x.to_bits(),
            1f32.to_bits()
        );
        world.place(id, Mat4::from_translation(Vec3::Y)).unwrap();
        let frame = world.into_scene();
        frame.validate().unwrap();
        assert_eq!(frame.instances[0].transform, Mat4::IDENTITY);
        assert_eq!(
            frame.instances[1].transform,
            Mat4::from_translation(Vec3::Y)
        );
        assert_eq!(frame.materials[1].base_map.unwrap().texture, 1);
        assert_eq!(frame.instances[1].geometry, 1);
        assert_eq!(frame.instances[1].material, 1);
    }

    #[test]
    fn deferred_gpu_pose_matches_eager_and_rejects_invalid_atomically() {
        let bytes = pure_skinned_actor();
        let root = Mat4::from_translation(Vec3::new(0.0, 2.0, 3.0));
        let vp = Mat4::perspective_rh(0.8, 1.0, 0.1, 100.0)
            * Mat4::look_at_rh(Vec3::new(0.0, 1.0, 6.0), Vec3::ZERO, Vec3::Y);

        let mut deferred_world = World::default();
        let d_id = deferred_world.add_glb(&bytes, root, true).unwrap();
        let mut eager_world = World::default();
        let e_id = eager_world.add_glb(&bytes, root, true).unwrap();

        assert!(deferred_world.actors[d_id].all_local_identity);
        assert!(deferred_world.rig(d_id).unwrap().can_defer_gpu_pose());
        assert!(!deferred_world.actors[d_id].flush_pose_gpu(&mut deferred_world.scene));

        let mut turn = deferred_world.rig(d_id).unwrap().rotations();
        turn[4..8].copy_from_slice(&Quat::from_rotation_z(0.75).to_array());

        deferred_world.actors[d_id]
            .stage_pose_gpu(&mut deferred_world.scene, &turn)
            .unwrap();
        // Invalid pose must fail atomically without disturbing the staged valid pose.
        let mut bad = turn.clone();
        bad[4] = f32::NAN;
        assert!(
            deferred_world.actors[d_id]
                .stage_pose_gpu(&mut deferred_world.scene, &bad)
                .is_err()
        );
        assert!(deferred_world.actors[d_id].flush_pose_gpu(&mut deferred_world.scene));
        assert!(!deferred_world.actors[d_id].flush_pose_gpu(&mut deferred_world.scene));

        eager_world.actors[e_id]
            .pose_gpu(&mut eager_world.scene, &turn)
            .unwrap();

        let entries = [(0usize, 0usize)];
        let mut d_skin = [Mat4::ZERO; 1];
        let mut d_proj = [Mat4::ZERO; 1];
        deferred_world.actors[d_id].write_skin_palette(&entries, &mut d_skin);
        deferred_world.actors[d_id].write_projected_palette(
            &entries,
            vp * deferred_world.actors[d_id].placement(),
            &mut d_proj,
        );

        let e_mat = eager_world.rig(e_id).unwrap().palette(0)[0];
        assert!(d_skin[0].abs_diff_eq(e_mat, 1e-6));
        let expected_proj = (vp * eager_world.actors[e_id].placement()) * e_mat;
        assert!(d_proj[0].abs_diff_eq(expected_proj, 1e-5));
    }
}
