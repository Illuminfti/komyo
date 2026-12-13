//! Hoshi, a small fixed-step game shared by the terminal and browser examples.
//! Submit one steering event per press and advance time on each animation frame.
//! The scene keeps instance slots stable so only matrices need to cross to the renderer.

use anyhow::Result;
use std::time::Duration;
#[cfg(target_arch = "wasm32")]
use wasm_bindgen::prelude::*;

use crate::{
    Geometry, Instance, Material, Scene, Vertex,
    effects::{Burst, SparkPool},
    motion::{Feedback, FixedClock, JointPose, Skeleton},
    render::Camera,
};
use glam::{Mat4, Quat, Vec3};

const STARS: [i16; 12] = [1, 2, 1, -1, -2, -1, 0, 0, 2, 1, 0, -1];

const BEAT: u16 = 25; // 500 ms at 50 Hz
const SPARKS: usize = 32;
const GUIDES: usize = 5;
const BODY: usize = 1;
const WING: usize = 2;
const STAR: usize = 3;
const SPARK: usize = 4;
const SPARK_START: usize = GUIDES + 6 + 8;
const SLOTS: usize = SPARK_START + SPARKS;

/// One run of Hoshi. Lane positions are integers from -2 through 2.
#[cfg_attr(target_arch = "wasm32", wasm_bindgen)]
pub struct Hoshi {
    clock: FixedClock,
    feedback: Feedback,
    sparks: SparkPool,
    bird: Skeleton,
    scene: Scene,
    camera: Camera,
    beat: usize,
    tick: u16,
    lane: i16,
    x: f32,
    caught: usize,
}

impl Hoshi {
    /// Build a fresh stage and pose the bird at the middle lane.
    ///
    /// # Errors
    /// Returns any initialization error from the motion system.
    pub fn new() -> Result<Self> {
        let mut game = Self {
            clock: FixedClock::new(50, 4)?,
            feedback: Feedback::default(),
            sparks: SparkPool::new(SPARKS, 1),
            bird: Skeleton::new(vec![None, Some(0), Some(0)], vec![Mat4::IDENTITY; 3])?,
            scene: stage(),
            camera: Camera::default(),
            beat: 0,
            tick: 0,
            lane: 0,
            x: 0.,
            caught: 0,
        };
        game.frame(Duration::ZERO)?;
        Ok(game)
    }

    /// Current scene, ready to render or capture.
    #[must_use]
    pub fn scene(&self) -> &Scene {
        &self.scene
    }

    /// Camera including the brief response after a catch.
    #[must_use]
    pub fn camera(&self) -> Camera {
        self.camera
    }

    /// Remaining lanes, closest star first.
    #[must_use]
    pub fn upcoming(&self) -> &[i16] {
        &STARS[self.beat..]
    }

    /// Advance the simulation and update the pose, with at most four ticks per frame.
    ///
    /// # Errors
    /// Propagates invalid animation or particle data.
    pub fn frame(&mut self, elapsed: Duration) -> Result<()> {
        // Particles and the camera continue through the brief freeze on a catch.
        self.sparks.advance(elapsed);
        let response = self.feedback.advance(elapsed);
        self.camera = Camera {
            pitch: 0.12 + response.pitch_yaw.x,
            yaw: response.pitch_yaw.y,
            distance: 0.94 + response.fov_delta,
            light: 2,
            ..Camera::default()
        };
        for _ in 0..self.clock.advance(response.simulation_delta).steps {
            if self.beat == STARS.len() {
                break;
            }
            self.x += (f32::from(self.lane) - self.x).clamp(-0.125, 0.125);
            self.tick += 1;
            if self.tick == BEAT {
                if (self.x - f32::from(STARS[self.beat])).abs() < 0.45 {
                    self.caught += 1;
                    self.feedback.trigger(1.);
                    self.sparks.emit(Burst {
                        seed: self.beat as u64,
                        count: SPARKS,
                        origin: Vec3::new(self.x, 0.15, 0.2),
                        spread: 3.8,
                        size: 0.058,
                        lifetime: Duration::from_millis(420),
                        ..Burst::default()
                    })?;
                }
                self.beat += 1;
                self.tick = 0;
            }
        }
        self.pose()
    }

    fn pose(&mut self) -> Result<()> {
        let phase = f32::from(self.tick) / f32::from(BEAT);
        let flap = 0.38 + 0.24 * (phase * std::f32::consts::TAU).cos();
        let wing = |side: f32| JointPose {
            rotation: Quat::from_rotation_z(side * flap),
            ..JointPose::default()
        };
        let root = JointPose {
            translation: Vec3::X * self.x,
            rotation: Quat::from_rotation_z(0.25 * (self.x - f32::from(self.lane))),
            ..JointPose::default()
        };
        self.bird
            .pose(&[root, wing(-1.), wing(1.)], Mat4::IDENTITY)?;

        // Keep the five lane guides and reuse the dynamic instance allocation.
        let instances = &mut self.scene.instances;
        instances.truncate(GUIDES);
        let mut gem = |material, parent, offset, scale| {
            instances.push(Instance {
                geometry: 0,
                material,
                transform: parent * Mat4::from_translation(offset) * Mat4::from_scale(scale),
            });
        };
        let bird = self.bird.world();
        gem(BODY, bird[0], Vec3::ZERO, Vec3::new(0.15, 0.34, 0.18));
        gem(
            STAR,
            bird[0],
            Vec3::new(0., 0.29, 0.08),
            Vec3::new(0.07, 0.13, 0.07),
        );
        for (side, joint) in [(-1., bird[1]), (1., bird[2])] {
            gem(
                WING,
                joint,
                Vec3::X * (side * 0.34),
                Vec3::new(0.42, 0.14, 0.1),
            );
            gem(
                BODY,
                joint,
                Vec3::new(side * 0.25, -0.09, -0.03),
                Vec3::new(0.30, 0.08, 0.08),
            );
        }
        for (row, &lane) in [1., 2., 3., 4.].into_iter().zip(&STARS[self.beat..]) {
            let y = row - phase;
            let position = Mat4::from_translation(Vec3::new(f32::from(lane), y, 0.))
                * Mat4::from_rotation_y(1.7 * y);
            gem(STAR, position, Vec3::ZERO, Vec3::new(0.14, 0.29, 0.14));
            gem(STAR, position, Vec3::ZERO, Vec3::new(0.24, 0.08, 0.24));
        }

        // Unused slots sit inside the center guide. Keeping them invertible
        // preserves the normal matrices, the camera fit and the draw layout.
        let parked = |material| Instance {
            geometry: 0,
            material,
            transform: Mat4::from_translation(Vec3::new(0., 1.9, -0.3))
                * Mat4::from_scale(Vec3::splat(1e-4)),
        };
        instances.resize(SPARK_START, parked(STAR));

        // A shared opaque tint batches the whole burst. Fade by shrinking each
        // spark rather than sorting and drawing a transparent mesh per spark.
        let facing =
            Quat::from_rotation_y(self.camera.yaw) * Quat::from_rotation_x(-self.camera.pitch);
        for (i, spark) in self.sparks.billboards(facing)?.enumerate() {
            let streak = Mat4::from_scale(Vec3::new(0.35, [0.65, 0.95, 1.25, 1.55][i % 4], 0.35));
            instances.push(Instance {
                geometry: 0,
                material: SPARK,
                transform: spark.transform * streak,
            });
        }
        instances.resize(SLOTS, parked(SPARK));
        Ok(())
    }
}

fn stage() -> Scene {
    // All the guides, stars, wings and sparks share one flat-shaded octahedron.
    let mut mesh = Geometry::default();
    for x in [-Vec3::X, Vec3::X] {
        for y in [-Vec3::Y, Vec3::Y] {
            for z in [-Vec3::Z, Vec3::Z] {
                let normal = (x + y + z).normalize();
                let face = if x.cross(y).dot(z) > 0. {
                    [x, y, z]
                } else {
                    [y, x, z]
                };
                for point in face {
                    mesh.vertices.push(Vertex {
                        position: point.to_array(),
                        normal: normal.to_array(),
                        color: [1.; 4],
                        ..Vertex::default()
                    });
                }
            }
        }
    }
    mesh.indices.extend(0..24);
    let paint = |base_color| Material {
        base_color,
        roughness: 0.32,
        ..Material::default()
    };
    let mut scene = Scene {
        geometries: vec![mesh],
        materials: vec![
            paint([0.06, 0.16, 0.24, 1.]),
            paint([0.88, 0.96, 1., 1.]),
            paint([0.04, 0.68, 0.88, 1.]),
            Material {
                emissive: [0.72, 0.16, 0.02],
                ..paint([1., 0.55, 0.06, 1.])
            },
            Material {
                base_color: [1.9, 1.04, 0.32, 1.],
                unlit: true,
                ..Material::default()
            },
        ],
        instances: Vec::with_capacity(SLOTS),
        ..Scene::default()
    };
    for lane in -2_i16..=2 {
        scene.instances.push(Instance {
            geometry: 0,
            material: 0,
            transform: Mat4::from_translation(Vec3::new(f32::from(lane), 1.9, -0.3))
                * Mat4::from_scale(Vec3::new(0.024, 2.4, 0.024)),
        });
    }
    scene
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen)]
impl Hoshi {
    /// Move the bird's destination one lane left or right. Zero leaves it unchanged.
    pub fn steer(&mut self, direction: i16) {
        if self.beat < STARS.len() {
            self.lane = (self.lane + direction.signum()).clamp(-2, 2);
        }
    }

    /// Number of completed beats.
    #[must_use]
    pub fn beat(&self) -> usize {
        self.beat
    }

    /// Tick within this beat.
    #[must_use]
    pub fn tick(&self) -> u16 {
        self.tick
    }

    /// Number of stars in a round.
    #[must_use]
    pub fn total(&self) -> usize {
        STARS.len()
    }

    /// Number of successful catches.
    #[must_use]
    pub fn caught(&self) -> usize {
        self.caught
    }

    /// Bird's destination lane.
    #[must_use]
    pub fn lane(&self) -> i16 {
        self.lane
    }
}

#[cfg(target_arch = "wasm32")]
mod browser {
    use super::{Duration, Hoshi, JsValue, Mat4, Result, SLOTS, wasm_bindgen};
    use crate::browser::Viewer;

    #[allow(clippy::needless_pass_by_value)] // map_err receives the owned error.
    fn error(err: anyhow::Error) -> JsValue {
        JsValue::from_str(&err.to_string())
    }

    #[wasm_bindgen]
    impl Hoshi {
        /// Upload the shared geometry and fixed-size instance stream once.
        /// # Errors
        /// Returns a JavaScript error on invalid simulation or renderer state.
        #[wasm_bindgen(constructor)]
        pub fn attach(viewer: &mut Viewer) -> Result<Hoshi, JsValue> {
            let game = Hoshi::new().map_err(error)?;
            viewer.renderer().load(game.scene.clone()).map_err(error)?;
            Ok(game)
        }

        /// Leave the resident renderer resources in place for another round.
        /// # Errors
        /// Returns a JavaScript error on invalid simulation or renderer state.
        pub fn restart(&mut self) -> Result<(), JsValue> {
            *self = Self::new().map_err(error)?;
            Ok(())
        }

        /// Update matrices in place. The host can render with its own camera.
        /// # Errors
        /// Returns a JavaScript error on invalid simulation or renderer state.
        pub fn step(&mut self, viewer: &mut Viewer, millis: f64) -> Result<(), JsValue> {
            let elapsed = Duration::try_from_secs_f64(millis * 0.001)
                .map_err(|_| JsValue::from_str("invalid frame duration"))?;
            self.frame(elapsed).map_err(error)?;
            let mut transforms = [Mat4::IDENTITY; SLOTS];
            for (matrix, instance) in transforms.iter_mut().zip(&self.scene.instances) {
                *matrix = instance.transform;
            }
            viewer
                .renderer()
                .set_transforms(bytemuck::cast_slice(&transforms))
                .map_err(error)
        }

        #[must_use]
        pub fn pitch(&self) -> f32 {
            self.camera.pitch
        }
        #[must_use]
        pub fn yaw(&self) -> f32 {
            self.camera.yaw
        }
        #[must_use]
        pub fn distance(&self) -> f32 {
            self.camera.distance
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_star_is_reachable_in_real_time() -> Result<()> {
        let mut game = Hoshi::new()?;
        for (beat, lane) in STARS.into_iter().enumerate() {
            while game.lane() != lane {
                game.steer(lane - game.lane());
            }
            while game.beat() == beat {
                game.frame(Duration::from_millis(16))?;
            }
        }
        assert_eq!(game.caught(), game.total());
        Ok(())
    }

    #[test]
    fn a_catch_freezes_the_bird_but_not_its_sparks() -> Result<()> {
        let mut game = Hoshi::new()?;
        game.steer(1);
        for _ in 0..BEAT {
            game.frame(Duration::from_millis(20))?;
        }
        assert_eq!(game.caught, 1);
        let last = game.scene.instances.last().unwrap().transform;
        game.steer(-1);
        game.frame(Duration::from_millis(32))?;
        assert_eq!(game.tick, 0);
        assert_ne!(last, game.scene.instances.last().unwrap().transform);
        for _ in 0..20 {
            game.frame(Duration::from_millis(20))?;
        }
        assert!(game.x.abs() < f32::EPSILON);
        assert_eq!(game.sparks.billboards(Quat::IDENTITY)?.len(), 0);
        Ok(())
    }
}
