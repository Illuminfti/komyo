//! Group opaque draws by resource identity. Keep blended draws in camera order.
use crate::{Bounds, Scene};
use bytemuck::{Pod, Zeroable};
use glam::{Mat3, Mat4, Vec3, Vec4};
use std::ops::Range;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub(super) struct Pose {
    model: [[f32; 4]; 4],
    normal: [[f32; 4]; 3],
}
impl From<Mat4> for Pose {
    fn from(m: Mat4) -> Self {
        let n = Mat3::from_mat4(m).inverse().transpose();
        Self {
            model: m.to_cols_array_2d(),
            normal: [
                n.x_axis.extend(0.).to_array(),
                n.y_axis.extend(0.).to_array(),
                n.z_axis.extend(0.).to_array(),
            ],
        }
    }
}

pub(super) struct Batch {
    pub geometry: usize,
    pub material: usize,
    pub range: Range<u32>,
    pub front: bool,
}
pub(super) struct Plan {
    opaque: Vec<usize>,
    blend: Vec<usize>,
    bounds: Vec<Bounds>,
    pub batches: Vec<Batch>,
    pub poses: Vec<Pose>,
    pub triangles: usize,
}
impl Plan {
    pub fn new(scene: &Scene, bounds: Vec<Bounds>) -> Self {
        let (mut opaque, blend): (Vec<_>, Vec<_>) = (0..scene.instances.len())
            .partition(|i| !scene.materials[scene.instances[*i].material].blend);
        opaque.sort_unstable_by_key(|i| {
            let x = scene.instances[*i];
            let m = &scene.materials[x.material];
            // Keep opaque shader and cull state together. Transparency keeps
            // its camera-dependent order in collect().
            (
                m.unlit,
                m.double_sided,
                m.alpha_cutoff > 0.,
                x.material,
                x.geometry,
            )
        });
        Self {
            opaque,
            blend,
            bounds,
            batches: Vec::with_capacity(scene.instances.len()),
            poses: Vec::with_capacity(scene.instances.len()),
            triangles: 0,
        }
    }
    pub fn update_bound(&mut self, index: usize, bounds: Bounds) {
        self.bounds[index] = bounds;
    }
    pub fn refresh_bounds(&mut self, scene: &Scene) {
        for (b, g) in self.bounds.iter_mut().zip(&scene.geometries) {
            *b = g.bounds();
        }
    }
    pub fn collect(&mut self, scene: &Scene, vp: Mat4, eye: Vec3) {
        let w = vp.row(3);
        let planes = [
            w + vp.row(0),
            w - vp.row(0),
            w + vp.row(1),
            w - vp.row(1),
            vp.row(2),
            w - vp.row(2),
        ];
        let distance = |idx: usize| {
            let i = &scene.instances[idx];
            i.transform
                .transform_point3(self.bounds[i.geometry].center)
                .distance_squared(eye)
        };
        self.blend
            .sort_unstable_by(|a, b| distance(*b).total_cmp(&distance(*a)).then(a.cmp(b)));
        self.batches.clear();
        self.poses.clear();
        self.triangles = 0;
        for &idx in self.opaque.iter().chain(&self.blend) {
            let i = scene.instances[idx];
            if !visible(self.bounds[i.geometry], i.transform, &planes) {
                continue;
            }
            let n = u32::try_from(self.poses.len()).expect("validated instance budget");
            let front = Mat3::from_mat4(i.transform).determinant() > 0.;
            self.poses.push(Pose::from(i.transform));
            self.triangles += scene.geometries[i.geometry].indices.len() / 3;
            if let Some(last) = self.batches.last_mut()
                && last.geometry == i.geometry
                && last.material == i.material
                && !scene.materials[i.material].blend
            {
                last.front &= front;
                last.range.end += 1;
            } else {
                self.batches.push(Batch {
                    geometry: i.geometry,
                    material: i.material,
                    range: n..n + 1,
                    front,
                });
            }
        }
    }
}

fn visible(b: Bounds, m: Mat4, planes: &[Vec4; 6]) -> bool {
    let center = m.transform_point3(b.center).extend(1.);
    let half = Mat3::from_mat4(m).abs() * b.half;
    planes
        .iter()
        .all(|p| p.dot(center) + p.truncate().abs().dot(half) >= 0.)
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
    }
}
