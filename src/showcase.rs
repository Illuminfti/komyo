//! An animated armillary built entirely from shared meshes.
//!
//! Five independently turning assemblies demonstrate the distinction between
//! a geometry, its material, and the many poses in which it can appear.

mod geometry;

use std::f32::consts::{FRAC_PI_4, TAU};
use std::ops::Range;

use glam::{Mat4, Vec3};

use crate::{Geometry, Instance, Material, Scene};

/// Animation data for the sample returned by [`showcase_with_motion`].
/// The order of its instances must be preserved while playing the animation.
#[derive(Clone, Debug)]
pub struct Armillary {
    local: Vec<Mat4>,
    groups: Vec<Group>,
}

#[derive(Clone, Debug)]
struct Group {
    parts: Range<usize>,
    frame: fn(f32) -> Mat4,
}

impl Armillary {
    /// Set an absolute pose in seconds. Seeking and reverse playback do not
    /// accumulate drift. An incompatible instance count leaves the scene alone.
    pub fn pose(&self, scene: &mut Scene, seconds: f32) {
        if scene.instances.len() != self.local.len() || !seconds.is_finite() {
            return;
        }
        for group in &self.groups {
            let frame = (group.frame)(seconds);
            let instances = &mut scene.instances[group.parts.clone()];
            for (instance, local) in instances.iter_mut().zip(&self.local[group.parts.clone()]) {
                instance.transform = frame * *local;
            }
        }
    }
}

/// Construct the armillary at its initial pose.
#[must_use]
pub fn showcase() -> Scene {
    showcase_with_motion().0
}

/// Construct a complete sample with no filesystem or network dependency.
#[must_use]
pub fn showcase_with_motion() -> (Scene, Armillary) {
    let mut shop = Workshop::new();
    shop.group(dial, |t| {
        Mat4::from_rotation_y(-0.15)
            * Mat4::from_rotation_x(0.12)
            * Mat4::from_rotation_z(-0.035 * t)
    });
    shop.group(ecliptic, |t| {
        orbit(-0.65 + 0.18 * (t * 0.26).sin(), 0.665, 0.14 * t)
    });
    shop.group(lunar, |t| {
        orbit(1.05 - 0.26 * (t * 0.29).sin(), 1.05, -0.23 * t)
    });
    shop.group(equator, |t| {
        orbit(0.21 + 0.32 * (t * 0.21).sin(), 1.83, 0.36 * t)
    });
    shop.group(sun, |t| {
        Mat4::from_rotation_y(0.23 + 0.20 * (0.32 * t).sin())
            * Mat4::from_rotation_x(-0.13)
            * Mat4::from_rotation_z(-0.095 * t)
    });
    let mut scene = shop.scene;
    let motion = Armillary {
        local: scene
            .instances
            .iter()
            .map(|instance| instance.transform)
            .collect(),
        groups: shop.groups,
    };
    motion.pose(&mut scene, 0.0);
    (scene, motion)
}

fn orbit(azimuth: f32, tilt: f32, spin: f32) -> Mat4 {
    Mat4::from_rotation_z(azimuth) * Mat4::from_rotation_x(tilt) * Mat4::from_rotation_z(spin)
}

fn radial(index: u16, count: u16) -> Mat4 {
    Mat4::from_rotation_z(TAU * f32::from(index) / f32::from(count))
}

fn at(rotation: Mat4, radius: f32, z: f32) -> Mat4 {
    rotation * Mat4::from_translation(Vec3::new(radius, 0.0, z))
}

struct Workshop {
    scene: Scene,
    groups: Vec<Group>,
    stamp: usize,
    bead: usize,
    black: usize,
    gold: usize,
    brass: usize,
    red: usize,
    ivory: usize,
}

impl Workshop {
    fn new() -> Self {
        let mut scene = Scene::default();
        let mut finish = |name: &str, [r, g, b]: [f32; 3], metallic, roughness| {
            let index = scene.materials.len();
            scene.materials.push(Material {
                name: name.into(),
                base_color: [r, g, b, 1.0],
                metallic,
                roughness,
                ..Material::default()
            });
            index
        };
        let black = finish("Obsidian", [0.018, 0.023, 0.032], 0.54, 0.24);
        let gold = finish("Polished gold", [0.96, 0.57, 0.18], 0.92, 0.21);
        let brass = finish("Brushed brass", [0.56, 0.28, 0.08], 0.81, 0.35);
        let red = finish("Vermilion lacquer", [0.79, 0.033, 0.012], 0.19, 0.20);
        let ivory = finish("Porcelain", [0.96, 0.87, 0.70], 0.03, 0.28);
        let stamp = add_mesh(&mut scene, geometry::stamp());
        let bead = add_mesh(&mut scene, geometry::pearl(16));
        Self {
            scene,
            groups: Vec::new(),
            stamp,
            bead,
            black,
            gold,
            brass,
            red,
            ivory,
        }
    }

    fn group(&mut self, builder: fn(&mut Self), frame: fn(f32) -> Mat4) {
        let start = self.scene.instances.len();
        builder(self);
        self.groups.push(Group {
            parts: start..self.scene.instances.len(),
            frame,
        });
    }

    fn put(&mut self, geometry: usize, material: usize, transform: Mat4) {
        self.scene.instances.push(Instance {
            geometry,
            material,
            transform,
        });
    }

    fn block(&mut self, material: usize, placement: Mat4, size: [f32; 3]) {
        self.put(
            self.stamp,
            material,
            placement * Mat4::from_scale(size.into()),
        );
    }

    fn jewel(&mut self, material: usize, placement: Mat4, radius: f32) {
        self.put(
            self.bead,
            material,
            placement * Mat4::from_scale(Vec3::splat(radius)),
        );
    }

    fn hoop(&mut self, material: usize, radius: f32, width: f32, depth: f32, offsets: &[f32]) {
        let mesh = add_mesh(&mut self.scene, geometry::hoop(radius, width, depth));
        for &z in offsets {
            self.put(mesh, material, Mat4::from_translation(Vec3::Z * z));
        }
    }
}

fn add_mesh(scene: &mut Scene, mesh: Geometry) -> usize {
    let index = scene.geometries.len();
    scene.geometries.push(mesh);
    index
}

// A two-sided dial with twelve raised hour cartouches and a gilded rim.
fn dial(w: &mut Workshop) {
    w.hoop(w.black, 2.74, 0.32, 0.215, &[0.0]);
    w.hoop(w.brass, 2.895, 0.035, 0.075, &[0.0]);
    for radius in [2.615, 2.865] {
        w.hoop(w.gold, radius, 0.034, 0.032, &[0.105, -0.105]);
    }
    for i in 0..120 {
        let angle = radial(i, 120);
        for side in [-1.0, 1.0] {
            if i % 10 == 0 {
                w.block(w.gold, at(angle, 2.74, 0.115 * side), [0.198, 0.104, 0.042]);
                w.block(w.red, at(angle, 2.74, 0.14 * side), [0.164, 0.064, 0.022]);
            } else {
                let (length, width) = if i % 5 == 0 {
                    (0.14, 0.044)
                } else {
                    (0.068, 0.022)
                };
                w.block(
                    w.ivory,
                    at(angle, 2.819 - length * 0.5, 0.11 * side),
                    [length, width, 0.018],
                );
            }
        }
    }
    for i in 0..4 {
        let spoke = radial(i, 4);
        w.block(w.brass, at(spoke, 2.94, 0.0), [0.13, 0.285, 0.145]);
        w.block(w.black, at(spoke, 2.997, 0.0), [0.075, 0.19, 0.12]);
        w.jewel(w.gold, at(spoke, 2.95, 0.07), 0.058);
    }
}

// Lacquer between parallel gold rails, punctuated with porcelain lozenges.
fn ecliptic(w: &mut Workshop) {
    w.hoop(w.red, 2.31, 0.21, 0.154, &[0.0]);
    for radius in [2.212, 2.408] {
        w.hoop(w.gold, radius, 0.028, 0.164, &[0.0]);
    }
    for i in 0..24 {
        let angle = radial(i, 24);
        for side in [-1.0, 1.0] {
            let mark = at(angle, 2.31, 0.08 * side) * Mat4::from_rotation_z(FRAC_PI_4);
            w.block(w.gold, mark, [0.103, 0.103, 0.027]);
            if i % 3 == 0 {
                w.block(w.ivory, mark, [0.075, 0.075, 0.048]);
            }
        }
    }
}

// An open ladder of brass and gold carries a single pearl counterweight.
fn lunar(w: &mut Workshop) {
    for radius in [1.804, 2.01] {
        w.hoop(w.gold, radius, 0.055, 0.10, &[0.0]);
    }
    for i in 0..24 {
        let angle = radial(i, 24);
        w.block(w.brass, at(angle, 1.907, 0.0), [0.215, 0.055, 0.078]);
        if i % 3 == 0 {
            w.jewel(w.black, at(angle, 1.907, 0.0), 0.09);
            w.jewel(w.gold, at(angle, 1.907, 0.082), 0.035);
        }
    }
    let moon = add_mesh(&mut w.scene, geometry::pearl(32));
    let frame = at(radial(7, 24), 1.907, 0.0);
    w.put(moon, w.ivory, frame * Mat4::from_scale(Vec3::splat(0.195)));
}

// The nearly edge-on innermost race passes in front of the sun.
fn equator(w: &mut Workshop) {
    w.hoop(w.black, 1.47, 0.10, 0.105, &[0.0]);
    w.hoop(w.gold, 1.521, 0.018, 0.049, &[0.0]);
    for i in 0..12 {
        let axis = radial(i, 12);
        w.block(w.brass, at(axis, 1.47, 0.0), [0.137, 0.115, 0.133]);
        w.jewel(w.red, at(axis, 1.526, 0.0), 0.052);
    }
}

fn sun(w: &mut Workshop) {
    let sphere = add_mesh(&mut w.scene, geometry::pearl(64));
    w.put(sphere, w.red, Mat4::from_scale(Vec3::splat(0.86)));
    w.hoop(w.brass, 0.876, 0.077, 0.146, &[0.0]);
    w.hoop(w.gold, 0.921, 0.038, 0.08, &[0.0]);
    for i in 0..48 {
        let axis = radial(i, 48);
        let length = if i % 4 == 0 {
            0.313
        } else if i % 2 == 0 {
            0.215
        } else {
            0.12
        };
        w.block(
            w.gold,
            at(axis, 0.925 + length * 0.5, 0.0),
            [length, 0.051, 0.051],
        );
    }
    w.hoop(w.gold, 0.243, 0.043, 0.047, &[0.822, -0.822]);
    for side in [-1.0, 1.0] {
        for i in 0..8 {
            let axis = radial(i, 8);
            let petal = at(axis, 0.122, 0.847 * side) * Mat4::from_rotation_y(0.16 * side);
            w.block(w.gold, petal, [0.108, 0.053, 0.032]);
        }
        w.jewel(
            w.ivory,
            Mat4::from_translation(Vec3::Z * (0.849 * side)),
            0.051,
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;

    #[test]
    fn meshes_are_closed_and_face_outwards() {
        let scene = showcase();
        scene.validate().unwrap();
        assert!(scene.instances.len() > scene.geometries.len() * 10);
        for mesh in &scene.geometries {
            // Weld coincident positions for the edge test. The milled parts
            // deliberately split vertex normals across sharp edges.
            let mut edges = HashMap::new();
            for indices in mesh.indices.chunks_exact(3) {
                let tri = [0, 1, 2].map(|i| &mesh.vertices[indices[i] as usize]);
                let [a, b, c] = tri.map(|v| Vec3::from_array(v.position));
                let normal = (b - a).cross(c - a);
                for i in 0..3 {
                    let vertex_normal = Vec3::from_array(tri[i].normal);
                    assert!(vertex_normal.is_normalized() && normal.dot(vertex_normal) > 0.0);
                    let key = |k: usize| tri[k].position.map(|x| (x + 0.0).to_bits());
                    let (from, to) = (key(i), key((i + 1) % 3));
                    let counts = edges
                        .entry((from.min(to), from.max(to)))
                        .or_insert([0_u8; 2]);
                    counts[usize::from(from < to)] += 1;
                }
            }
            assert!(edges.values().all(|pair| *pair == [1, 1]));
        }
    }

    #[test]
    fn seeking_restores_the_original_pose() {
        let (mut scene, motion) = showcase_with_motion();
        let initial = scene.instances.clone();
        motion.pose(&mut scene, 4.0);
        scene.validate().unwrap();
        assert_ne!(scene.instances[0].transform, initial[0].transform);
        motion.pose(&mut scene, 0.0);
        for (now, before) in scene.instances.iter().zip(initial) {
            assert_eq!(now.transform, before.transform);
        }
    }
}
