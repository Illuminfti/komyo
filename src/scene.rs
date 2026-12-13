use anyhow::{Result, ensure};
use bytemuck::{Pod, Zeroable};
use glam::{Mat4, Vec3};
use serde::Deserialize;

/// Linear colors, right-handed coordinates, +Y up, counterclockwise front faces.
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
#[repr(C)]
pub struct Vertex {
    pub position: [f32; 3],
    pub normal: [f32; 3],
    pub uv: [f32; 2],
    pub color: [f32; 4],
}

#[derive(Clone, Debug, Default)]
pub struct Geometry {
    pub vertices: Vec<Vertex>,
    pub indices: Vec<u32>,
}

#[derive(Clone, Debug, Default)]
pub struct Texture {
    pub width: u32,
    pub height: u32,
    pub rgba: Vec<u8>,
}

#[derive(Clone, Copy, Debug, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct TextureRef {
    pub texture: usize,
    pub offset: [f32; 2],
    pub scale: [f32; 2],
    pub rotation: f32,
}
impl Default for TextureRef {
    fn default() -> Self {
        Self {
            texture: 0,
            offset: [0.; 2],
            scale: [1.; 2],
            rotation: 0.,
        }
    }
}

#[derive(Clone, Debug, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Material {
    pub name: String,
    pub base_color: [f32; 4],
    pub metallic: f32,
    pub roughness: f32,
    pub emissive: [f32; 3],
    pub base_map: Option<TextureRef>,
    pub normal_map: Option<TextureRef>,
    pub mr_map: Option<TextureRef>,
    pub emissive_map: Option<TextureRef>,
    pub normal_scale: f32,
    pub alpha_cutoff: f32,
    pub blend: bool,
    pub double_sided: bool,
    pub unlit: bool,
}
impl Default for Material {
    fn default() -> Self {
        Self {
            name: String::new(),
            base_color: [1.; 4],
            metallic: 0.,
            roughness: 0.55,
            emissive: [0.; 3],
            base_map: None,
            normal_map: None,
            mr_map: None,
            emissive_map: None,
            normal_scale: 1.,
            alpha_cutoff: 0.,
            blend: false,
            double_sided: false,
            unlit: false,
        }
    }
}
impl Material {
    pub(crate) fn maps(&self) -> [Option<TextureRef>; 4] {
        [
            self.base_map,
            self.normal_map,
            self.mr_map,
            self.emissive_map,
        ]
    }
    pub(crate) fn validate(&self, textures: usize) -> Result<()> {
        ensure!(
            self.base_color
                .iter()
                .chain(&self.emissive)
                .all(|n| n.is_finite())
                && [
                    self.roughness,
                    self.metallic,
                    self.normal_scale,
                    self.alpha_cutoff
                ]
                .into_iter()
                .all(f32::is_finite),
            "non-finite material"
        );
        for t in self.maps().into_iter().flatten() {
            ensure!(
                t.texture < textures
                    && t.rotation.is_finite()
                    && t.offset.into_iter().chain(t.scale).all(f32::is_finite),
                "invalid texture reference"
            );
        }
        Ok(())
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub struct Instance {
    pub geometry: usize,
    pub material: usize,
    pub transform: Mat4,
}

#[derive(Clone, Debug, Default)]
pub struct Scene {
    /// Added to the automatic orbit camera only. Legacy VRM faces negative Z.
    pub front_yaw: f32,
    pub geometries: Vec<Geometry>,
    pub textures: Vec<Texture>,
    pub materials: Vec<Material>,
    pub instances: Vec<Instance>,
    pub warnings: Vec<String>,
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct Bounds {
    pub center: Vec3,
    pub half: Vec3,
}

impl Geometry {
    pub(crate) fn bounds(&self) -> Bounds {
        let (min, max) = self.vertices.iter().map(|v| Vec3::from(v.position)).fold(
            (Vec3::splat(f32::INFINITY), Vec3::splat(f32::NEG_INFINITY)),
            |(lo, hi), p| (lo.min(p), hi.max(p)),
        );
        Bounds {
            center: (max + min) * 0.5,
            half: (max - min) * 0.5,
        }
    }
}

#[inline]
pub(crate) fn affine(m: Mat4) -> bool {
    if !m.is_finite() || m.row(3) != glam::Vec4::W {
        return false;
    }
    let abs_det = glam::Mat3::from_mat4(m).determinant().abs();
    if abs_det > 1e-12 && abs_det < 1e12 {
        let max_entry = m
            .x_axis
            .abs()
            .max(m.y_axis.abs())
            .max(m.z_axis.abs())
            .max(m.w_axis.abs())
            .max_element();
        if max_entry < 1e7 {
            return true;
        }
    }
    m.inverse().is_finite()
}

impl Scene {
    /// Check all ranges before changing the resident scene.
    /// # Errors
    /// Rejects invalid resource references, non-finite geometry and excess data.
    pub fn validate(&self) -> Result<()> {
        ensure!(self.front_yaw.is_finite(), "invalid scene orientation");
        ensure!(!self.instances.is_empty(), "scene has no mesh instances");
        ensure!(self.instances.len() <= 1_000_000, "too many instances");
        for g in &self.geometries {
            ensure!(
                !g.vertices.is_empty() && g.vertices.len() <= 2_000_000,
                "invalid vertex count"
            );
            ensure!(
                !g.indices.is_empty() && g.indices.len() <= 9_000_000 && g.indices.len() % 3 == 0,
                "invalid triangle count"
            );
            ensure!(
                g.indices.iter().all(|i| (*i as usize) < g.vertices.len()),
                "index outside geometry"
            );
            ensure!(
                bytemuck::cast_slice::<_, f32>(&g.vertices)
                    .iter()
                    .all(|v| v.is_finite()),
                "non-finite vertex"
            );
        }
        for t in &self.textures {
            ensure!(
                (1..=4096).contains(&t.width)
                    && (1..=4096).contains(&t.height)
                    && t.rgba.len() == (4 * t.width * t.height) as usize,
                "invalid RGBA texture"
            );
        }
        for m in &self.materials {
            m.validate(self.textures.len())?;
        }
        for i in &self.instances {
            ensure!(
                i.geometry < self.geometries.len() && i.material < self.materials.len(),
                "invalid instance reference"
            );
            ensure!(affine(i.transform), "singular or invalid transform");
        }
        Ok(())
    }

    /// The local AABBs are transformed using the absolute linear transform,
    /// so mirrored and non-uniformly scaled instances fit the same camera.
    pub(crate) fn extent(&self, bounds: &[Bounds]) -> Bounds {
        let mut min = Vec3::splat(f32::INFINITY);
        let mut max = -min;
        for i in &self.instances {
            let b = bounds[i.geometry];
            let c = i.transform.transform_point3(b.center);
            let e = glam::Mat3::from_mat4(i.transform).abs() * b.half;
            min = min.min(c - e);
            max = max.max(c + e);
        }
        Bounds {
            center: (max + min) * 0.5,
            half: (max - min) * 0.5,
        }
    }
    /// Make a local override. Edits to the old handle still affect all other users.
    /// # Errors
    /// Rejects missing instances or materials.
    pub fn local_material(&mut self, instance: usize) -> Result<usize> {
        let i = self
            .instances
            .get_mut(instance)
            .ok_or_else(|| anyhow::anyhow!("unknown instance"))?;
        let m = self
            .materials
            .get(i.material)
            .ok_or_else(|| anyhow::anyhow!("unknown material"))?
            .clone();
        i.material = self.materials.len();
        self.materials.push(m);
        Ok(i.material)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn sharing_is_explicit() {
        let mut scene = Scene {
            instances: vec![Instance::default(); 58],
            materials: vec![Material::default()],
            ..Scene::default()
        };
        let id = scene.local_material(0).unwrap();
        scene.materials[id].roughness = 0.1;
        assert_eq!(
            scene.instances.iter().filter(|v| v.material == 0).count(),
            57
        );
        assert!(scene.local_material(58).is_err());
    }
    #[test]
    fn invalid_input_fails() {
        let mut scene = Scene::default();
        assert!(scene.validate().is_err());
        scene.instances.push(Instance::default());
        scene.materials.push(Material::default());
        scene.geometries.push(Geometry {
            vertices: vec![Vertex::default(); 3],
            indices: vec![0, 1, 3],
        });
        assert!(scene.validate().is_err());
        scene.geometries[0].indices[2] = 2;
        scene.validate().unwrap();
        scene.instances[0].transform = Mat4::ZERO;
        assert!(scene.validate().is_err());
    }

    #[test]
    fn affine_fast_path_matches_exact_inverse_on_all_edge_cases() {
        let reference =
            |m: Mat4| m.is_finite() && m.row(3) == glam::Vec4::W && m.inverse().is_finite();
        let mut bad_row = Mat4::IDENTITY;
        bad_row.x_axis.w = 0.5;
        let mut huge_overflow = Mat4::from_scale(Vec3::new(1e30, 1e-30, 1.0));
        huge_overflow.w_axis = glam::Vec4::new(1e30, 0.0, 0.0, 1.0);
        let cases = [
            Mat4::IDENTITY,
            Mat4::ZERO,
            Mat4::from_translation(Vec3::new(100.0, -50.0, 25.0)),
            Mat4::from_scale(Vec3::new(-1.0, 2.5, 0.25)),
            Mat4::from_scale(Vec3::splat(1e-6)),
            Mat4::from_scale(Vec3::splat(1e6)),
            Mat4::from_scale(Vec3::new(1.0, 0.0, 1.0)),
            Mat4::from_scale(Vec3::new(2e38, 1.0, 1.0)),
            bad_row,
            huge_overflow,
            Mat4::from_translation(Vec3::new(f32::NAN, 0.0, 0.0)),
            Mat4::from_translation(Vec3::new(f32::INFINITY, 0.0, 0.0)),
        ];
        for m in cases {
            assert_eq!(affine(m), reference(m), "mismatch on {m:?}");
        }
    }
}
