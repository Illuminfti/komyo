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

pub(crate) struct Actor {
    root: Mat4,
    facing: Mat4,
    local: Vec<Instance>,
    instances: Range<usize>,
    pub geometry: Range<usize>,
    pub rig: Option<Rig>,
}

impl Actor {
    pub(crate) fn placement(&self) -> Mat4 {
        self.root * self.facing
    }

    pub fn place(&mut self, scene: &mut Scene, root: Mat4) -> Result<()> {
        let matrix = root * self.facing;
        ensure!(
            affine(matrix) && self.local.iter().all(|i| affine(matrix * i.transform)),
            "invalid actor placement"
        );
        self.root = root;
        self.write_placement(scene, matrix);
        Ok(())
    }

    fn write_placement(&self, scene: &mut Scene, matrix: Mat4) {
        for (out, local) in scene.instances[self.instances.clone()]
            .iter_mut()
            .zip(&self.local)
        {
            out.transform = matrix * local.transform;
        }
    }

    pub fn pose(&mut self, scene: &mut Scene, rotations: &[f32]) -> Result<()> {
        self.apply_pose(scene, rotations, Skinning::Cpu)
    }

    pub(crate) fn pose_gpu(&mut self, scene: &mut Scene, rotations: &[f32]) -> Result<()> {
        self.apply_pose(scene, rotations, Skinning::Gpu)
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
        ensure!(
            end <= 1_000_000
                && affine(base)
                && src.instances.iter().all(|i| affine(base * i.transform)),
            "invalid placement or instance count"
        );
        let g = dst.geometries.len();
        let m = dst.materials.len();
        let t = dst.textures.len();
        let actor = Actor {
            root,
            facing,
            local: src.instances,
            instances: first..end,
            geometry: g..g + src.geometries.len(),
            rig,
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
    use glam::Vec3;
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
}
