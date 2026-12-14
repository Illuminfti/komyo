//! Combine independently posed characters and scenery into a single render pass.
//! The world owns the data. A mounted world moves its buffers into the renderer.
#[cfg(feature = "glb-parse")]
use crate::Texture;
use crate::{
    EnvironmentConfig, Instance, InstanceState, MAX_SCENE_LIGHTS, MorphTargetData, Rig, Scene,
    SceneLight, TextureSampler, affine, glb::Skinning,
};
#[cfg(feature = "glb-parse")]
use crate::{
    from_glb,
    glb::{from_glb_with_images, rigged_glb_with_images},
    rigged_glb,
};
use anyhow::{Context, Result, ensure};
use glam::Mat4;
use std::ops::Range;

/// The index returned by [`World::add`] is stable for the lifetime of that world.
#[derive(Default)]
#[cfg_attr(target_arch = "wasm32", wasm_bindgen::prelude::wasm_bindgen)]
pub struct World {
    pub(crate) scene: Scene,
    pub(crate) actors: Vec<Actor>,
    #[cfg(target_arch = "wasm32")]
    pub(crate) bitmaps: Vec<Option<web_sys::ImageBitmap>>,
}

#[cfg(target_arch = "wasm32")]
impl Drop for World {
    fn drop(&mut self) {
        for bmp in self.bitmaps.drain(..).flatten() {
            bmp.close();
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Default)]
enum PoseState {
    #[default]
    Clean,
    EagerDirty,
    DeferredDirty,
}

#[allow(dead_code)]
#[derive(Clone, Debug)]
pub(crate) struct AttachedOutfit {
    pub(crate) instance_ids: Vec<usize>,
    pub(crate) geom_ids: Vec<usize>,
    pub(crate) spring_tag: Option<u32>,
}

pub(crate) struct Actor {
    root: Mat4,
    facing: Mat4,
    local: Vec<Instance>,
    all_local_identity: bool,
    pub(crate) instances: Range<usize>,
    pub geometry: Range<usize>,
    pub morphs: Range<usize>,
    pub rig: Option<Rig>,
    pub(crate) cloned_from: Option<usize>,
    pub(crate) sidecar_morph_geoms: Vec<(usize, Vec<String>)>,
    #[allow(dead_code)]
    pub(crate) attached_outfits: Vec<AttachedOutfit>,
    staged_rotations: Vec<f32>,
    pose_state: PoseState,
}

impl Actor {
    /// Compute world-space 4x4 bone socket matrices (`self.placement() * rig.node_worlds()[node]`)
    /// for `nodes` (or every node in authored order when `nodes` is empty).
    ///
    /// # Errors
    /// Rejects actors without a rig or out-of-range node indices.
    pub(crate) fn bone_worlds(&self, nodes: &[usize]) -> Result<Vec<[f32; 16]>> {
        let rig = self.rig.as_ref().context("actor has no rig")?;
        let base = self.placement();
        let worlds = rig.node_worlds();
        if nodes.is_empty() {
            Ok(worlds.iter().map(|w| (base * *w).to_cols_array()).collect())
        } else {
            let mut out = Vec::with_capacity(nodes.len());
            for &n in nodes {
                let w = worlds.get(n).context("bone node index out of range")?;
                out.push((base * *w).to_cols_array());
            }
            Ok(out)
        }
    }

    /// Compute the world-space transform of a single skeleton bone `node` on this actor.
    ///
    /// # Errors
    /// Rejects actors without a rig or out-of-range node indices.
    pub(crate) fn bone_world(&self, node: usize) -> Result<Mat4> {
        let rig = self.rig.as_ref().context("actor has no rig")?;
        let w = rig
            .node_worlds()
            .get(node)
            .context("bone node index out of range")?;
        Ok(self.placement() * *w)
    }

    pub(crate) fn placement(&self) -> Mat4 {
        self.root * self.facing
    }

    pub fn place(&mut self, scene: &mut Scene, root: Mat4) -> Result<()> {
        let matrix = root * self.facing;
        crate::scene::check(
            affine(matrix)
                && (self.all_local_identity
                    || self.local.iter().all(|i| affine(matrix * i.transform))),
            "invalid actor placement",
        )?;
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

    /// Advance VRM `SpringBone` secondary-motion physics for this actor by `dt` seconds.
    ///
    /// Flushes any pending deferred GPU pose first so spring chains observe the latest
    /// animated parent transforms, steps the rig's Verlet solver, synchronizes staged
    /// rotations, and marks the pose dirty so GPU palettes upload the spring-animated worlds.
    ///
    /// # Errors
    /// Rejects mismatched geometry ranges or non-finite skin transforms.
    pub fn step_spring_bones(&mut self, scene: &mut Scene, dt: f32) -> Result<bool> {
        let Some(rig) = self.rig.as_mut() else {
            return Ok(false);
        };
        if !rig.has_spring_bones() {
            return Ok(false);
        }
        crate::scene::check(
            self.instances.end <= scene.instances.len(),
            "rig instance count mismatch",
        )?;
        if self.pose_state == PoseState::DeferredDirty {
            rig.eval_committed_worlds(&self.staged_rotations);
            self.pose_state = PoseState::EagerDirty;
        }
        let geometries = scene
            .geometries
            .get_mut(self.geometry.clone())
            .context("rig geometry mismatch")?;
        let changed = rig.step_spring_bones(dt, &mut self.local, geometries)?;
        if !changed {
            return Ok(false);
        }
        let updated_rotations = rig.current_rotations();
        if self.staged_rotations.len() == updated_rotations.len() {
            self.staged_rotations.copy_from_slice(updated_rotations);
        } else {
            self.staged_rotations.clear();
            self.staged_rotations.extend_from_slice(updated_rotations);
        }
        self.pose_state = PoseState::EagerDirty;
        if rig.has_rigid_draws() {
            self.all_local_identity = self.local.iter().all(|i| i.transform == Mat4::IDENTITY);
            let matrix = self.root * self.facing;
            self.write_placement(scene, matrix);
        }
        Ok(true)
    }

    /// Apply morph target weights to all morph target meshes belonging to this actor
    /// and return the list of modified [`Scene::geometries`] indices.
    pub(crate) fn set_morph_weights(
        &mut self,
        scene: &mut Scene,
        weights: &[f32],
    ) -> Result<Vec<usize>> {
        crate::scene::check(
            weights.iter().all(|w| w.is_finite()),
            "non-finite morph weights",
        )?;
        #[cfg(not(feature = "extras"))]
        {
            let mut touched = Vec::new();
            for geom_idx in self.geometry.clone() {
                if scene.morph_targets_for(geom_idx).is_some() {
                    scene.set_morph_weights(geom_idx, weights)?;
                    touched.push(geom_idx);
                }
            }
            for &(side_geom, _) in &self.sidecar_morph_geoms {
                if scene.morph_targets_for(side_geom).is_some() {
                    scene.set_morph_weights(side_geom, weights)?;
                    touched.push(side_geom);
                }
            }
            if touched.is_empty() {
                crate::scene::check(weights.is_empty(), "actor has no morph targets")?;
            }
            Ok(touched)
        }
        #[cfg(feature = "extras")]
        {
            if self.morphs.is_empty() {
                let mut touched = Vec::new();
                for geom_idx in self.geometry.clone() {
                    if scene.morph_targets_for(geom_idx).is_some() {
                        scene.set_morph_weights(geom_idx, weights)?;
                        touched.push(geom_idx);
                    }
                }
                for &(side_geom, _) in &self.sidecar_morph_geoms {
                    if scene.morph_targets_for(side_geom).is_some() {
                        scene.set_morph_weights(side_geom, weights)?;
                        touched.push(side_geom);
                    }
                }
                if touched.is_empty() {
                    crate::scene::check(weights.is_empty(), "actor has no morph targets")?;
                }
                return Ok(touched);
            }
            crate::scene::check(
                self.morphs.end <= scene.morph_targets.len(),
                "morph target range mismatch",
            )?;
            let mut touched =
                Vec::with_capacity(self.morphs.len() + self.sidecar_morph_geoms.len());
            for idx in self.morphs.clone() {
                scene.apply_morph_weights(idx, weights)?;
                let geom_idx = scene.morph_targets[idx].geometry;
                if scene.morph_targets_for(geom_idx).is_some() {
                    scene.set_morph_weights(geom_idx, weights)?;
                }
                touched.push(geom_idx);
            }
            for &(side_geom, _) in &self.sidecar_morph_geoms {
                if scene.morph_targets_for(side_geom).is_some() {
                    scene.set_morph_weights(side_geom, weights)?;
                    touched.push(side_geom);
                }
            }
            Ok(touched)
        }
    }

    /// Stage a full TRS GPU pose (rotations + optional per-bone translations and/or scales).
    #[allow(dead_code)]
    pub(crate) fn stage_pose_trs_gpu(
        &mut self,
        scene: &mut Scene,
        rotations: &[f32],
        translations: Option<&[f32]>,
        scales: Option<&[f32]>,
    ) -> Result<()> {
        let rig = self.rig.as_mut().context("actor has no rig")?;
        if translations.is_some() || scales.is_some() {
            rig.apply_trs_arrays(translations, scales)?;
        }
        self.apply_pose(scene, rotations, Skinning::Gpu)?;
        self.pose_state = PoseState::EagerDirty;
        Ok(())
    }

    /// Commit any in-place `Rig` rotation/TRS changes (from normalized humanoid posing, VRMA,
    /// or `LookAt` bone rotation) immediately to `scene` and mark the GPU skin palette dirty.
    #[allow(dead_code)]
    pub(crate) fn commit_current_rig_pose(&mut self, scene: &mut Scene) -> Result<()> {
        let rots = self
            .rig
            .as_ref()
            .context("actor has no rig")?
            .current_rotations()
            .to_vec();
        self.apply_pose(scene, &rots, Skinning::Gpu)?;
        self.pose_state = PoseState::EagerDirty;
        Ok(())
    }

    /// Toggle visibility of `VrmFirstPersonMode::Auto` / `ThirdPersonOnly` split head instances.
    #[allow(dead_code)]
    pub(crate) fn set_first_person_head_visible(
        &self,
        scene: &mut Scene,
        visible: bool,
    ) -> Result<usize> {
        let rig = self.rig.as_ref().context("actor has no rig")?;
        let mut count = 0usize;
        for &local_i in rig.first_person_head_instances() {
            let global_i = self.instances.start + local_i;
            if global_i < scene.instances.len() {
                let mut st = scene.instance_state(global_i);
                st.visible = visible;
                scene.set_instance_state(global_i, st)?;
                count += 1;
            }
        }
        Ok(count)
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
        crate::scene::check(
            self.instances.end <= scene.instances.len(),
            "rig instance count mismatch",
        )?;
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
    #[cfg(feature = "extras")]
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
        crate::scene::check(
            self.instances.end <= scene.instances.len(),
            "rig instance count mismatch",
        )?;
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
fn append_dedup_textures(dst: &mut Scene, src: &mut Scene) -> Vec<usize> {
    let mut tex_remap: Vec<usize> = Vec::with_capacity(src.textures.len());
    let src_samplers = std::mem::take(&mut src.texture_samplers);
    let mut src_compressed = std::mem::take(&mut src.compressed_textures);
    let src_textures = std::mem::take(&mut src.textures);
    for (local_i, tex) in src_textures.into_iter().enumerate() {
        let samp = src_samplers.get(local_i).copied().unwrap_or_default();
        let comp = src_compressed.get_mut(local_i).and_then(Option::take);
        let dedup_eligible =
            u64::from(tex.width).saturating_mul(u64::from(tex.height)) >= 64 || comp.is_some();
        let existing = if dedup_eligible {
            dst.textures.iter().enumerate().position(|(dst_i, dt)| {
                if dt.width != tex.width || dt.height != tex.height {
                    return false;
                }
                if dst.texture_sampler(dst_i) != samp {
                    return false;
                }
                match (dst.compressed_texture_for(dst_i), comp.as_ref()) {
                    (Some(dc), Some(sc)) => {
                        dc.width == sc.width
                            && dc.height == sc.height
                            && dc.format == sc.format
                            && dc.srgb == sc.srgb
                            && dc.has_alpha == sc.has_alpha
                            && dc.levels == sc.levels
                    }
                    (None, None) => dt.rgba == tex.rgba,
                    _ => false,
                }
            })
        } else {
            None
        };
        if let Some(dst_idx) = existing {
            tex_remap.push(dst_idx);
        } else {
            let dst_idx = dst.textures.len();
            dst.textures.push(tex);
            if samp != TextureSampler::default() || !dst.texture_samplers.is_empty() {
                dst.texture_samplers
                    .resize(dst_idx, TextureSampler::default());
                dst.texture_samplers.push(samp);
            }
            if comp.is_some() || !dst.compressed_textures.is_empty() {
                dst.compressed_textures.resize(dst_idx, None);
                dst.compressed_textures.push(comp);
            }
            tex_remap.push(dst_idx);
        }
    }
    tex_remap
}

impl World {
    /// Append a GLB at a world transform. A live rig costs extra CPU memory.
    /// A legacy VRM character is turned toward +Z before applying its root.
    ///
    /// # Errors
    /// Invalid assets, transforms and scene budget violations are rejected.
    #[cfg(feature = "glb-parse")]
    pub fn add_glb(&mut self, bytes: &[u8], root: Mat4, animated: bool) -> Result<usize> {
        if animated {
            let (scene, rig) = rigged_glb(bytes)?;
            self.append_inner(scene, Some(rig), root, true)
        } else {
            self.append_inner(from_glb(bytes)?, None, root, true)
        }
    }

    /// Append a GLB using externally decoded RGBA images indexed by glTF image slot.
    /// Slots containing `None` fall back to the built-in decoder cleanly.
    ///
    /// # Errors
    /// Invalid assets, pre-decoded texture sizes, transforms, and budget violations are rejected.
    #[cfg(feature = "glb-parse")]
    pub fn add_glb_with_images(
        &mut self,
        bytes: &[u8],
        root: Mat4,
        animated: bool,
        predecoded: Vec<Option<Texture>>,
    ) -> Result<usize> {
        if animated {
            let (scene, rig) = rigged_glb_with_images(bytes, predecoded)?;
            self.append_inner(scene, Some(rig), root, true)
        } else {
            self.append_inner(from_glb_with_images(bytes, predecoded)?, None, root, true)
        }
    }

    /// Append a GLB using Worker-pretranscoded hardware-block KTX2 textures indexed by glTF image
    /// slot (`None` slots fall back to built-in decoding cleanly). Eliminates main-thread Zstd,
    /// `BasisLZ`, UASTC, and ETC1S transcoding during cold boot and live outfit swaps.
    ///
    /// # Errors
    /// Invalid assets, transforms, and scene budget violations are rejected.
    #[cfg(feature = "glb-parse")]
    pub fn add_glb_with_pretranscoded(
        &mut self,
        bytes: &[u8],
        root: Mat4,
        animated: bool,
        pretranscoded: Vec<Option<crate::CompressedTexture>>,
    ) -> Result<usize> {
        if animated {
            let (scene, rig) =
                crate::glb::rigged_glb_with_pretranscoded_ktx2(bytes, pretranscoded)?;
            self.append_inner(scene, Some(rig), root, true)
        } else {
            self.append_inner(
                crate::glb::from_glb_with_pretranscoded_ktx2(bytes, pretranscoded)?,
                None,
                root,
                true,
            )
        }
    }

    #[cfg(all(target_arch = "wasm32", feature = "glb-parse"))]
    pub(crate) fn add_glb_with_bitmaps(
        &mut self,
        bytes: &[u8],
        root: Mat4,
        animated: bool,
        bitmaps: Vec<Option<web_sys::ImageBitmap>>,
    ) -> Result<usize> {
        self.add_glb_with_media(bytes, root, animated, Vec::new(), bitmaps)
    }

    #[cfg(all(target_arch = "wasm32", feature = "glb-parse"))]
    pub(crate) fn add_glb_with_media(
        &mut self,
        bytes: &[u8],
        root: Mat4,
        animated: bool,
        pretranscoded: Vec<Option<crate::CompressedTexture>>,
        bitmaps: Vec<Option<web_sys::ImageBitmap>>,
    ) -> Result<usize> {
        let placeholders: Vec<Option<Texture>> = bitmaps
            .iter()
            .map(|slot| {
                slot.as_ref().map(|_| Texture {
                    width: 1,
                    height: 1,
                    rgba: vec![255, 255, 255, 255],
                })
            })
            .collect();
        let (scene, rig, sources) = if animated {
            let (scene, rig, sources) =
                crate::glb::rigged_glb_with_predecoded_mapped(bytes, pretranscoded, placeholders)?;
            (scene, Some(rig), sources)
        } else {
            let (scene, sources) =
                crate::glb::from_glb_with_predecoded_mapped(bytes, pretranscoded, placeholders)?;
            (scene, None, sources)
        };
        self.append_parsed_glb_with_bitmaps(scene, rig, sources, root, bitmaps)
    }

    /// Mount a pre-parsed `KMDL` binary model produced by `web/pkg-assets` off-main-thread.
    ///
    /// # Errors
    /// Rejects malformed `KMDL` buffers, non-affine roots, or scene budget violations.
    #[cfg(target_arch = "wasm32")]
    #[allow(dead_code)]
    pub(crate) fn add_packed(
        &mut self,
        packed_bytes: &[u8],
        root: Mat4,
        bitmaps: Vec<Option<web_sys::ImageBitmap>>,
    ) -> Result<usize> {
        self.add_packed_with_ktx2(packed_bytes, root, bitmaps, Vec::new())
    }

    #[cfg(target_arch = "wasm32")]
    #[allow(dead_code)]
    pub(crate) fn add_packed_with_ktx2(
        &mut self,
        packed_bytes: &[u8],
        root: Mat4,
        bitmaps: Vec<Option<web_sys::ImageBitmap>>,
        mut pretranscoded_ktx2: Vec<Option<crate::CompressedTexture>>,
    ) -> Result<usize> {
        let mut decoded = crate::bin_codec::decode_packed_model(packed_bytes)?;
        if !pretranscoded_ktx2.is_empty() {
            for (local_tex, src_img) in decoded.bitmap_sources.iter_mut().enumerate() {
                if let Some(img_idx) = *src_img
                    && let Some(ct) = pretranscoded_ktx2.get_mut(img_idx).and_then(Option::take)
                    && let Some(tex) = decoded.scene.textures.get_mut(local_tex)
                {
                    tex.width = ct.width;
                    tex.height = ct.height;
                    tex.rgba.clear();
                    if decoded.scene.compressed_textures.len() <= local_tex {
                        decoded
                            .scene
                            .compressed_textures
                            .resize(local_tex + 1, None);
                    }
                    decoded.scene.compressed_textures[local_tex] = Some(ct);
                    *src_img = None;
                }
            }
        }
        self.append_parsed_glb_with_bitmaps(
            decoded.scene,
            decoded.rig,
            decoded.bitmap_sources,
            root,
            bitmaps,
        )
    }

    #[cfg(target_arch = "wasm32")]
    pub(crate) fn append_parsed_glb_with_bitmaps(
        &mut self,
        scene: Scene,
        rig: Option<Rig>,
        sources: Vec<Option<usize>>,
        root: Mat4,
        mut bitmaps: Vec<Option<web_sys::ImageBitmap>>,
    ) -> Result<usize> {
        let tex_base = self.scene.textures.len();
        let id = self.append(scene, rig, root)?;
        for (local_tex, src_img) in sources.into_iter().enumerate() {
            if let Some(img_idx) = src_img
                && let Some(bmp) = bitmaps.get_mut(img_idx).and_then(Option::take)
                && let Some(dst_slot) = self.bitmaps.get_mut(tex_base + local_tex)
            {
                *dst_slot = Some(bmp);
            }
        }
        // Close any unused bitmaps (e.g., unreferenced VRM thumbnails).
        for bmp in bitmaps.into_iter().flatten() {
            bmp.close();
        }
        Ok(id)
    }

    /// Append a procedural scene, keeping its internal mesh and material sharing.
    ///
    /// # Errors
    /// Rejects invalid scenes, singular transforms and excessive instance counts.
    pub fn add(&mut self, scene: Scene, root: Mat4) -> Result<usize> {
        self.append(scene, None, root)
    }

    /// Append a pre-parsed scene together with its live [`Rig`].
    ///
    /// # Errors
    /// Rejects invalid scenes, singular transforms and excessive instance counts.
    pub fn add_rigged(&mut self, scene: Scene, rig: Rig, root: Mat4) -> Result<usize> {
        self.append(scene, Some(rig), root)
    }

    fn append(&mut self, src: Scene, rig: Option<Rig>, root: Mat4) -> Result<usize> {
        self.append_inner(src, rig, root, false)
    }

    fn append_inner(
        &mut self,
        mut src: Scene,
        rig: Option<Rig>,
        root: Mat4,
        prevalidated: bool,
    ) -> Result<usize> {
        if !prevalidated {
            src.validate()?;
        }
        let dst = &mut self.scene;
        let first = dst.instances.len();
        let end = first + src.instances.len();
        let facing = Mat4::from_rotation_y(src.front_yaw);
        let base = root * facing;
        let all_local_identity = src.instances.iter().all(|i| i.transform == Mat4::IDENTITY);
        crate::scene::check(
            end <= 1_000_000
                && affine(base)
                && (all_local_identity || src.instances.iter().all(|i| affine(base * i.transform))),
            "invalid placement or instance count",
        )?;
        let g = dst.geometries.len();
        let m = dst.materials.len();
        let t_before = dst.textures.len();
        let tex_remap = append_dedup_textures(dst, &mut src);
        let remap_tex = |idx: usize| tex_remap.get(idx).copied().unwrap_or(idx + t_before);
        let morph_first = dst.morph_targets.len();
        let morph_end = morph_first + src.morph_targets.len();
        let mut rig = rig;
        if let Some(r) = &mut rig {
            r.rebase_geometries(g);
            r.rebase_materials(m);
        }
        let actor = Actor {
            root,
            facing,
            local: src.instances,
            all_local_identity,
            instances: first..end,
            geometry: g..g + src.geometries.len(),
            morphs: morph_first..morph_end,
            rig,
            cloned_from: None,
            sidecar_morph_geoms: Vec::new(),
            attached_outfits: Vec::new(),
            staged_rotations: Vec::new(),
            pose_state: PoseState::Clean,
        };
        for material in &mut src.materials {
            for map in [
                &mut material.base_map,
                &mut material.normal_map,
                &mut material.mr_map,
                &mut material.emissive_map,
                &mut material.occlusion,
            ]
            .into_iter()
            .flatten()
            {
                map.texture = remap_tex(map.texture);
            }
            if let Some(mt) = material.mtoon.as_mut() {
                if let Some(map) = mt.shade_multiply_texture.as_mut() {
                    map.texture = remap_tex(map.texture);
                }
                if let Some(map) = mt.matcap_texture.as_mut() {
                    map.texture = remap_tex(map.texture);
                }
            }
        }
        for mut morph in src.morph_targets {
            morph.geometry += g;
            dst.morph_targets.push(morph);
        }
        if !src.gpu_morph_targets.is_empty() {
            dst.gpu_morph_targets.resize(g, None);
            dst.gpu_morph_targets.extend(src.gpu_morph_targets);
        }
        if !src.geometry_custom_attrs.is_empty() {
            dst.geometry_custom_attrs.resize_with(g, Vec::new);
            dst.geometry_custom_attrs.extend(src.geometry_custom_attrs);
        }
        if dst.environment.is_legacy_default() && !src.environment.is_legacy_default() {
            if let Some(hdr_idx) = &mut src.environment.hdr_env_texture {
                *hdr_idx = remap_tex(*hdr_idx);
            }
            dst.environment = src.environment;
        }
        dst.instances
            .extend(actor.local.iter().map(|local| Instance {
                geometry: local.geometry + g,
                material: local.material + m,
                transform: base * local.transform,
            }));
        if !src.instance_states.is_empty() {
            dst.instance_states.resize(first, InstanceState::default());
            dst.instance_states.extend(src.instance_states);
        }
        dst.geometries.extend(src.geometries);
        dst.materials.extend(src.materials);
        #[cfg(target_arch = "wasm32")]
        self.bitmaps.resize_with(dst.textures.len(), || None);
        dst.warnings.extend(src.warnings);
        let id = self.actors.len();
        self.actors.push(actor);
        Ok(id)
    }

    /// Clone an existing actor at `root` without re-parsing GLB bytes, re-decompressing
    /// `EXT_meshopt_compression` buffers, or re-decoding textures.
    ///
    /// Static actors share geometries, materials, and textures directly (auto-instanced into a
    /// single GPU draw). Rigged and morphed actors get independent skeletons, `SpringBone`
    /// physics, bone sockets, and facial morph weights while sharing GPU vertex/index/morph/texture
    /// buffers with `template_id` (`SkeletonUtils.clone` parity).
    ///
    /// # Errors
    /// Rejects unknown `template_id`, singular `root` transforms, or excessive instance counts.
    #[allow(clippy::too_many_lines)]
    pub fn clone_actor(&mut self, template_id: usize, root: Mat4) -> Result<usize> {
        let src = self
            .actors
            .get(template_id)
            .context("unknown template actor")?;
        let facing = src.facing;
        let base = root * facing;
        let all_local_identity = src.all_local_identity;
        let local = src.local.clone();
        let src_instances_range = src.instances.clone();
        let src_geom_range = src.geometry.clone();
        let src_morph_range = src.morphs.clone();
        let src_rig = src.rig.clone();
        let root_template = src.cloned_from.unwrap_or(template_id);

        let dst = &mut self.scene;
        let first = dst.instances.len();
        let end = first + local.len();
        crate::scene::check(
            end <= 1_000_000
                && affine(base)
                && (all_local_identity || local.iter().all(|i| affine(base * i.transform))),
            "invalid placement or instance count",
        )?;
        let has_gpu_morphs = src_geom_range
            .clone()
            .any(|gi| dst.morph_targets_for(gi).is_some());
        let is_static = src_rig.is_none() && src_morph_range.is_empty() && !has_gpu_morphs;

        let (geom_range, morph_range, rig, new_instances) = if is_static {
            let mut insts = Vec::with_capacity(local.len());
            for (local_i, loc) in local.iter().enumerate() {
                let tmpl_inst = dst.instances[src_instances_range.start + local_i];
                insts.push(Instance {
                    geometry: tmpl_inst.geometry,
                    material: tmpl_inst.material,
                    transform: base * loc.transform,
                });
            }
            (src_geom_range, 0..0, None, insts)
        } else {
            let g = dst.geometries.len();
            let old_g = src_geom_range.start;
            let geom_count = src_geom_range.len();
            dst.geometries.extend_from_within(src_geom_range.clone());

            if has_gpu_morphs {
                dst.gpu_morph_targets.resize(g, None);
                dst.gpu_morph_targets.reserve(geom_count);
                for gi in src_geom_range.clone() {
                    let item = dst.gpu_morph_targets.get(gi).cloned().flatten();
                    dst.gpu_morph_targets.push(item);
                }
            }
            if !dst.geometry_custom_attrs.is_empty()
                && src_geom_range.clone().any(|gi| {
                    dst.geometry_custom_attrs
                        .get(gi)
                        .is_some_and(|v| !v.is_empty())
                })
            {
                dst.geometry_custom_attrs.resize_with(g, Vec::new);
                dst.geometry_custom_attrs.reserve(geom_count);
                for gi in src_geom_range.clone() {
                    let item = dst
                        .geometry_custom_attrs
                        .get(gi)
                        .cloned()
                        .unwrap_or_default();
                    dst.geometry_custom_attrs.push(item);
                }
            }
            let morph_first = dst.morph_targets.len();
            dst.morph_targets.reserve(src_morph_range.len());
            for mi in src_morph_range {
                let mut mt = dst.morph_targets[mi].clone();
                mt.geometry = g + (mt.geometry - old_g);
                dst.morph_targets.push(mt);
            }
            let morph_end = dst.morph_targets.len();

            #[allow(clippy::items_after_statements)]
            #[inline(never)]
            fn clone_mat(
                mats: &mut Vec<crate::Material>,
                remap: &mut Vec<(usize, usize)>,
                old_mi: usize,
            ) -> usize {
                if let Some(&(_, mapped)) = remap.iter().find(|&&(o, _)| o == old_mi) {
                    return mapped;
                }
                let nm = mats.len();
                mats.push(mats[old_mi].clone());
                remap.push((old_mi, nm));
                nm
            }
            let mut rig = src_rig;
            // Clone ALL materials owned by this actor (body, hair, face, outfit, expression binds)
            // so per-clone material edits & expressions never bleed across clones while sharing textures.
            let mut mat_remap: Vec<(usize, usize)> = Vec::new();
            for i in src_instances_range.clone() {
                let old_mi = dst.instances[i].material;
                if old_mi < dst.materials.len() {
                    let _ = clone_mat(&mut dst.materials, &mut mat_remap, old_mi);
                }
            }
            if let Some(r) = &mut rig {
                for ex in &mut r.expressions {
                    for mc in &mut ex.material_color_binds {
                        let resolved = mc.material.or_else(|| {
                            let nm = mc.material_name.as_deref()?;
                            src_instances_range
                                .clone()
                                .map(|i| dst.instances[i].material)
                                .find(|&mi| dst.materials.get(mi).is_some_and(|m| m.name == nm))
                        });
                        if let Some(old_mi) = resolved
                            && old_mi < dst.materials.len()
                        {
                            mc.material =
                                Some(clone_mat(&mut dst.materials, &mut mat_remap, old_mi));
                        }
                    }
                }
                r.rebase_geometries(g - old_g);
            }
            let mut insts = Vec::with_capacity(local.len());
            for (local_i, loc) in local.iter().enumerate() {
                let tmpl_inst = dst.instances[src_instances_range.start + local_i];
                let mapped_mat = mat_remap
                    .iter()
                    .find_map(|&(o, n)| (o == tmpl_inst.material).then_some(n))
                    .unwrap_or(tmpl_inst.material);
                insts.push(Instance {
                    geometry: g + (tmpl_inst.geometry - old_g),
                    material: mapped_mat,
                    transform: base * loc.transform,
                });
            }
            (g..g + geom_count, morph_first..morph_end, rig, insts)
        };

        dst.instances.extend(new_instances);
        if !dst.instance_states.is_empty() {
            dst.instance_states.resize(first, InstanceState::default());
            dst.instance_states.reserve(src_instances_range.len());
            for idx in src_instances_range {
                let st = dst.instance_state(idx);
                dst.instance_states.push(st);
            }
        }
        let id = self.actors.len();
        self.actors.push(Actor {
            root,
            facing,
            local,
            all_local_identity,
            instances: first..end,
            geometry: geom_range,
            morphs: morph_range,
            rig,
            cloned_from: Some(root_template),
            sidecar_morph_geoms: Vec::new(),
            attached_outfits: Vec::new(),
            staged_rotations: Vec::new(),
            pose_state: PoseState::Clean,
        });
        Ok(id)
    }

    #[must_use]
    pub fn scene(&self) -> &Scene {
        &self.scene
    }

    pub(crate) fn into_parts(mut self) -> (Scene, Vec<Actor>) {
        (
            std::mem::take(&mut self.scene),
            std::mem::take(&mut self.actors),
        )
    }

    #[cfg(target_arch = "wasm32")]
    pub(crate) fn take_bitmaps(&mut self) -> Vec<Option<web_sys::ImageBitmap>> {
        std::mem::take(&mut self.bitmaps)
    }

    #[must_use]
    pub fn environment(&self) -> &EnvironmentConfig {
        &self.scene.environment
    }

    pub fn environment_mut(&mut self) -> &mut EnvironmentConfig {
        &mut self.scene.environment
    }

    /// Replace the world's lighting, IBL, fog, sky, bloom, `HDR`, clip-plane, and post-processing
    /// configuration.
    ///
    /// # Errors
    /// Rejects invalid environment parameters, out-of-range `hdr_env_texture` indices,
    /// or more than [`MAX_SCENE_LIGHTS`] lights.
    pub fn set_environment(&mut self, env: EnvironmentConfig) -> Result<()> {
        env.validate()?;
        if let Some(tex_idx) = env.hdr_env_texture {
            crate::scene::check(
                tex_idx < self.scene.textures.len(),
                "invalid hdr_env_texture index",
            )?;
        }
        self.scene.environment = env;
        Ok(())
    }

    /// Replace the pixel buffer and dimensions of an existing texture in place, preserving
    /// any attached [`TextureSampler`] metadata.
    ///
    /// # Errors
    /// Rejects unknown texture indices, dimensions outside `1..=4096`, or mismatched `RGBA8`
    /// byte lengths.
    pub fn update_texture(
        &mut self,
        index: usize,
        width: u32,
        height: u32,
        rgba: Vec<u8>,
    ) -> Result<()> {
        self.scene.update_texture(index, width, height, rgba)?;
        #[cfg(target_arch = "wasm32")]
        if let Some(bmp) = self.bitmaps.get_mut(index).and_then(Option::take) {
            bmp.close();
        }
        Ok(())
    }

    /// Assign [`TextureSampler`] metadata for `self.scene.textures[index]`.
    ///
    /// # Errors
    /// Rejects an out-of-range texture index.
    pub fn set_texture_sampler(&mut self, index: usize, sampler: TextureSampler) -> Result<()> {
        self.scene.set_texture_sampler(index, sampler)
    }

    /// Append a dynamic light to the world's environment and return its index.
    ///
    /// # Errors
    /// Rejects invalid light parameters or exceeding [`MAX_SCENE_LIGHTS`].
    pub fn add_light(&mut self, light: SceneLight) -> Result<usize> {
        light.validate()?;
        ensure!(
            self.scene.environment.lights.len() < MAX_SCENE_LIGHTS,
            "too many scene lights (max {MAX_SCENE_LIGHTS})"
        );
        let idx = self.scene.environment.lights.len();
        self.scene.environment.lights.push(light);
        Ok(idx)
    }

    /// Remove all dynamic scene lights, reverting to the legacy preset when other
    /// environment extensions are off.
    pub fn clear_lights(&mut self) {
        self.scene.environment.lights.clear();
    }

    #[must_use]
    pub fn rig(&self, id: usize) -> Option<&Rig> {
        self.actors.get(id)?.rig.as_ref()
    }

    /// World-space 4x4 rest/current bone socket matrices for actor `id` (`placement * node_worlds[i]`).
    #[must_use]
    pub fn actor_bone_worlds(&self, id: usize) -> Vec<[f32; 16]> {
        self.actors
            .get(id)
            .and_then(|a| a.bone_worlds(&[]).ok())
            .unwrap_or_default()
    }

    #[must_use]
    pub fn actor_geometries(&self, id: usize) -> Option<Range<usize>> {
        Some(self.actors.get(id)?.geometry.clone())
    }

    #[must_use]
    pub fn morph_target_count(&self, id: usize) -> usize {
        let Some(actor) = self.actors.get(id) else {
            return 0;
        };
        let legacy = self
            .scene
            .morph_targets
            .get(actor.morphs.clone())
            .into_iter()
            .flatten()
            .map(|m| m.targets.len())
            .max()
            .unwrap_or(0);
        let gpu = actor
            .geometry
            .clone()
            .filter_map(|geom_idx| self.scene.morph_targets_for(geom_idx))
            .map(|m| m.target_count)
            .max()
            .unwrap_or(0);
        legacy.max(gpu)
    }

    /// Attach GPU [`MorphTargetData`] to `self.scene.geometries[geom_idx]`.
    ///
    /// # Errors
    /// Rejects out-of-range geometry indices or invalid morph target buffer sizes/values.
    pub fn set_morph_targets(&mut self, geom_idx: usize, data: MorphTargetData) -> Result<()> {
        self.scene.set_morph_targets(geom_idx, data)
    }

    /// Update active GPU morph target weights directly on `self.scene.geometries[geom_idx]`.
    ///
    /// # Errors
    /// Rejects non-finite weights or a geometry without attached [`MorphTargetData`].
    pub fn set_geometry_morph_weights(&mut self, geom_idx: usize, weights: &[f32]) -> Result<()> {
        self.scene.set_morph_weights(geom_idx, weights)
    }

    /// Borrow GPU [`MorphTargetData`] attached to `geom_idx`, if present.
    #[must_use]
    pub fn morph_targets_for(&self, geom_idx: usize) -> Option<&MorphTargetData> {
        self.scene.morph_targets_for(geom_idx)
    }

    /// Apply morph target weights to all morphable meshes of actor `id`.
    ///
    /// # Errors
    /// Rejects unknown actors, non-finite weights, or actors without morph targets.
    pub fn set_morph_weights(&mut self, id: usize, weights: &[f32]) -> Result<()> {
        self.actors
            .get_mut(id)
            .context("unknown actor")?
            .set_morph_weights(&mut self.scene, weights)?;
        Ok(())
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

    /// Advance VRM `SpringBone` secondary-motion physics for actor `id` by `dt` seconds.
    ///
    /// # Errors
    /// Rejects unknown actors or invalid rig state.
    pub fn step_spring_bones(&mut self, id: usize, dt: f32) -> Result<bool> {
        self.actors
            .get_mut(id)
            .context("unknown actor")?
            .step_spring_bones(&mut self.scene, dt)
    }

    /// Consume the world for a still render. Discards live rig bindings.
    #[must_use]
    pub fn into_scene(mut self) -> Scene {
        std::mem::take(&mut self.scene)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        FogMode, Geometry, Material, MorphTarget, MorphTargetMesh, SkyMode, Texture, TextureRef,
        TonemapMode, Vertex,
    };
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
                occlusion: Some(TextureRef::default()),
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
        assert_eq!(frame.materials[1].occlusion.unwrap().texture, 1);
        assert_eq!(frame.instances[1].geometry, 1);
        assert_eq!(frame.instances[1].material, 1);
    }

    #[test]
    fn world_environment_lights_and_morph_targets() {
        let mut world = World::default();
        assert!(world.environment().is_legacy_default());

        let light_idx = world
            .add_light(SceneLight::point(
                [1.0, 2.0, 3.0],
                [1.0, 0.8, 0.5],
                4.0,
                10.0,
            ))
            .unwrap();
        assert_eq!(light_idx, 0);
        assert!(!world.environment().is_legacy_default());

        let env = EnvironmentConfig {
            fog_mode: FogMode::Exp2,
            sky_mode: SkyMode::Sunset,
            tonemap: TonemapMode::AgX,
            bloom_intensity: 0.4,
            ssao_intensity: 0.65,
            dof_aperture: 0.2,
            shadow_softness: 1.5,
            fxaa: true,
            ..EnvironmentConfig::default()
        };
        world.set_environment(env.clone()).unwrap();
        assert_eq!(world.environment(), &env);
        assert!(world.environment().needs_finish_pro());
        assert!(world.environment().needs_depth_resolve());

        world.environment_mut().saturation = 1.2;
        assert!((world.environment().saturation - 1.2).abs() < 1e-6);
        assert!(
            world
                .set_environment(EnvironmentConfig {
                    ssao_intensity: 5.0,
                    ..EnvironmentConfig::default()
                })
                .is_err()
        );

        let geom = Geometry {
            vertices: vec![
                Vertex {
                    position: [0.0, 0.0, 0.0],
                    normal: [0.0, 1.0, 0.0],
                    uv: [0.0; 2],
                    color: [1.0; 4],
                },
                Vertex {
                    position: [1.0, 0.0, 0.0],
                    normal: [0.0, 1.0, 0.0],
                    uv: [0.0; 2],
                    color: [1.0; 4],
                },
                Vertex {
                    position: [0.0, 0.0, 1.0],
                    normal: [0.0, 1.0, 0.0],
                    uv: [0.0; 2],
                    color: [1.0; 4],
                },
            ],
            indices: vec![0, 1, 2],
        };
        let scene = Scene {
            geometries: vec![geom.clone()],
            materials: vec![Material::default()],
            instances: vec![Instance::default()],
            morph_targets: vec![MorphTargetMesh {
                geometry: 0,
                base_positions: geom.vertices.iter().map(|v| v.position).collect(),
                base_normals: geom.vertices.iter().map(|v| v.normal).collect(),
                targets: vec![MorphTarget {
                    positions: vec![[0.0, 3.0, 0.0]; 3],
                    normals: Vec::new(),
                }],
                weights: vec![0.0],
            }],
            ..Scene::default()
        };
        let a0 = world.add(scene.clone(), Mat4::IDENTITY).unwrap();
        let a1 = world.add(scene, Mat4::from_translation(Vec3::X)).unwrap();
        assert_eq!(world.morph_target_count(a1), 1);
        world.set_morph_weights(a1, &[0.5]).unwrap();
        assert!(world.scene().geometries[0].vertices[0].position[1].abs() < 1e-6);
        assert!((world.scene().geometries[1].vertices[0].position[1] - 1.5).abs() < 1e-6);
        assert_eq!(world.actor_geometries(a0), Some(0..1));
        assert_eq!(world.actor_geometries(a1), Some(1..2));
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

    #[test]
    fn world_update_texture_sampler_rebasing_and_hdr_environment() {
        let mut base_scene = Scene {
            geometries: vec![Geometry {
                vertices: vec![Vertex::default(); 3],
                indices: vec![0, 1, 2],
            }],
            materials: vec![Material::default()],
            instances: vec![Instance::default()],
            ..Scene::default()
        };
        base_scene.textures.push(Texture {
            width: 1,
            height: 1,
            rgba: vec![255, 0, 0, 255],
        });

        let mut hdr_scene = base_scene.clone();
        hdr_scene
            .set_texture_sampler(0, TextureSampler::hdr_rgbm())
            .unwrap();
        hdr_scene.environment = EnvironmentConfig {
            clip_planes: vec![[0.0, -1.0, 0.0, 0.0]],
            hdr_env_texture: Some(0),
            hdr_env_intensity: 1.75,
            hdr_env_rotation: 0.5,
            shadow_map_size: 2048,
            spot_shadow_index: Some(1),
            ..EnvironmentConfig::default()
        };

        let mut world = World::default();
        world.add(base_scene, Mat4::IDENTITY).unwrap();
        world
            .add(hdr_scene, Mat4::from_translation(Vec3::X))
            .unwrap();

        // Appending hdr_scene after base_scene rebases hdr_env_texture and texture_samplers by +1.
        assert_eq!(world.environment().hdr_env_texture, Some(1));
        assert_eq!(world.scene().texture_sampler(0), TextureSampler::default());
        assert_eq!(world.scene().texture_sampler(1), TextureSampler::hdr_rgbm());

        world
            .update_texture(1, 2, 1, vec![0, 255, 0, 255, 0, 0, 255, 255])
            .unwrap();
        assert_eq!(world.scene().textures[1].width, 2);
        assert_eq!(world.scene().texture_sampler(1), TextureSampler::hdr_rgbm());

        // Reject out-of-range hdr_env_texture in set_environment.
        assert!(
            world
                .set_environment(EnvironmentConfig {
                    hdr_env_texture: Some(9),
                    ..EnvironmentConfig::default()
                })
                .is_err()
        );
        world.into_scene().validate().unwrap();
    }

    #[test]
    fn world_gpu_morph_targets_forwarding_and_rebasing() {
        let make_tri_scene = || Scene {
            geometries: vec![Geometry {
                vertices: vec![
                    Vertex {
                        position: [0.0, 0.0, 0.0],
                        normal: [0.0, 1.0, 0.0],
                        uv: [0.0; 2],
                        color: [1.0; 4],
                    },
                    Vertex {
                        position: [1.0, 0.0, 0.0],
                        normal: [0.0, 1.0, 0.0],
                        uv: [0.0; 2],
                        color: [1.0; 4],
                    },
                    Vertex {
                        position: [0.0, 0.0, 1.0],
                        normal: [0.0, 1.0, 0.0],
                        uv: [0.0; 2],
                        color: [1.0; 4],
                    },
                ],
                indices: vec![0, 1, 2],
            }],
            materials: vec![Material::default()],
            instances: vec![Instance::default()],
            ..Scene::default()
        };

        let mut world = World::default();
        let a0 = world.add(make_tri_scene(), Mat4::IDENTITY).unwrap();

        let mut morphed_scene = make_tri_scene();
        morphed_scene
            .set_morph_targets(
                0,
                MorphTargetData {
                    target_count: 1,
                    position_deltas: std::sync::Arc::new(vec![[0.0, 2.0, 0.0]; 3]),
                    normal_deltas: std::sync::Arc::new(Vec::new()),
                    weights: vec![0.0],
                },
            )
            .unwrap();
        let a1 = world
            .add(morphed_scene, Mat4::from_translation(Vec3::X))
            .unwrap();

        assert_eq!(world.morph_target_count(a0), 0);
        assert_eq!(world.morph_target_count(a1), 1);
        assert!(world.morph_targets_for(0).is_none());
        assert!(world.morph_targets_for(1).is_some());

        // Forward via World::set_morph_weights (actor id) and World::set_geometry_morph_weights.
        world.set_morph_weights(a1, &[0.75]).unwrap();
        assert!((world.morph_targets_for(1).unwrap().weights[0] - 0.75).abs() < 1e-6);

        world
            .set_morph_targets(
                0,
                MorphTargetData {
                    target_count: 1,
                    position_deltas: std::sync::Arc::new(vec![[1.0, 0.0, 0.0]; 3]),
                    normal_deltas: std::sync::Arc::new(Vec::new()),
                    weights: vec![0.0],
                },
            )
            .unwrap();
        world.set_geometry_morph_weights(0, &[0.25]).unwrap();
        assert_eq!(world.morph_target_count(a0), 1);
        assert!((world.morph_targets_for(0).unwrap().weights[0] - 0.25).abs() < 1e-6);
        world.into_scene().validate().unwrap();
    }

    #[test]
    fn world_append_rebases_compressed_textures_aligned_with_textures() {
        let make_scene = || Scene {
            geometries: vec![Geometry {
                vertices: vec![Vertex::default(); 3],
                indices: vec![0, 1, 2],
            }],
            materials: vec![Material::default()],
            instances: vec![Instance::default()],
            ..Scene::default()
        };

        let mut plain0 = make_scene();
        plain0.textures.push(Texture {
            width: 1,
            height: 1,
            rgba: vec![255, 0, 0, 255],
        });

        let bc7_a = crate::CompressedTexture {
            width: 4,
            height: 4,
            format: crate::CompressedTextureFormat::Bc7Rgba,
            srgb: true,
            has_alpha: true,
            levels: vec![crate::CompressedMipLevel {
                width: 4,
                height: 4,
                bytes: vec![0xAA; 16],
            }],
        };
        let mut comp1 = make_scene();
        let t_comp1 = comp1
            .push_compressed_texture(bc7_a.clone(), vec![255; 4 * 4 * 4])
            .unwrap();
        comp1.materials[0].base_map = Some(TextureRef {
            texture: t_comp1,
            ..TextureRef::default()
        });

        let mut plain2 = make_scene();
        plain2.textures.push(Texture {
            width: 1,
            height: 1,
            rgba: vec![0, 255, 0, 255],
        });

        let bc1_b = crate::CompressedTexture {
            width: 4,
            height: 4,
            format: crate::CompressedTextureFormat::Bc1Rgba,
            srgb: false,
            has_alpha: false,
            levels: vec![crate::CompressedMipLevel {
                width: 4,
                height: 4,
                bytes: vec![0x55; 8],
            }],
        };
        let mut comp3 = make_scene();
        let t_comp3 = comp3
            .push_compressed_texture(bc1_b.clone(), vec![128; 4 * 4 * 4])
            .unwrap();
        comp3.materials[0].base_map = Some(TextureRef {
            texture: t_comp3,
            ..TextureRef::default()
        });

        let mut world = World::default();
        world.add(plain0, Mat4::IDENTITY).unwrap();
        world.add(comp1, Mat4::from_translation(Vec3::X)).unwrap();
        world.add(plain2, Mat4::from_translation(Vec3::Y)).unwrap();
        world.add(comp3, Mat4::from_translation(Vec3::Z)).unwrap();

        let scene = world.into_scene();
        scene.validate().unwrap();
        assert_eq!(scene.textures.len(), 4);
        assert!(scene.compressed_texture_for(0).is_none());
        assert_eq!(scene.compressed_texture_for(1), Some(&bc7_a));
        assert!(scene.compressed_texture_for(2).is_none());
        assert_eq!(scene.compressed_texture_for(3), Some(&bc1_b));
        assert_eq!(scene.materials[1].base_map.unwrap().texture, 1);
        assert_eq!(scene.materials[3].base_map.unwrap().texture, 3);
    }

    #[test]
    fn clone_actor_isolates_expression_bound_materials() {
        let (mut s, mut rig) = crate::rigged_glb(&pure_skinned_actor()).unwrap();
        s.materials[0].name = "FaceMat".to_owned();
        rig.expressions.push(crate::glb::vrm::VrmExpression {
            name: "blush".to_owned(),
            material_color_binds: vec![crate::glb::vrm::VrmMaterialColorBind {
                material: Some(0),
                material_name: Some("FaceMat".to_owned()),
                kind: "color".to_owned(),
                target_value: [1.0, 0.3, 0.3, 1.0],
            }],
            ..crate::glb::vrm::VrmExpression::default()
        });
        let mut world = World::default();
        let a0 = world.add_rigged(s, rig, Mat4::IDENTITY).unwrap();
        let a1 = world
            .clone_actor(a0, Mat4::from_translation(Vec3::X))
            .unwrap();
        let m0 = world.scene.instances[world.actors[a0].instances.start].material;
        let m1 = world.scene.instances[world.actors[a1].instances.start].material;
        assert_ne!(
            m0, m1,
            "clone must receive isolated material for expression binds"
        );
        let b0 = world.actors[a0].rig.as_ref().unwrap().expressions[0].material_color_binds[0]
            .material
            .unwrap();
        let b1 = world.actors[a1].rig.as_ref().unwrap().expressions[0].material_color_binds[0]
            .material
            .unwrap();
        assert_eq!(b0, m0);
        assert_eq!(b1, m1);
    }

    #[test]
    fn clone_actor_isolates_all_owned_materials_even_without_expressions() {
        let (s, rig) = crate::rigged_glb(&pure_skinned_actor()).unwrap();
        assert!(rig.expressions.is_empty());
        let mut world = World::default();
        let a0 = world.add_rigged(s, rig, Mat4::IDENTITY).unwrap();
        let a1 = world
            .clone_actor(a0, Mat4::from_translation(Vec3::X))
            .unwrap();
        let m0 = world.scene.instances[world.actors[a0].instances.start].material;
        let m1 = world.scene.instances[world.actors[a1].instances.start].material;
        assert_ne!(
            m0, m1,
            "clone must isolate body/hair/outfit materials even with no expression binds"
        );
    }
}
