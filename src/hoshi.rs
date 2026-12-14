//! Hoshi, a small fixed-step game shared by the terminal and browser examples.
//! Submit one steering event per press and advance time on each animation frame.
//! The scene keeps instance slots stable so only matrices need to cross to the renderer.

use anyhow::Result;
use std::f32::consts::{FRAC_PI_2, TAU};
use std::time::Duration;
#[cfg(target_arch = "wasm32")]
use wasm_bindgen::prelude::*;

use crate::{
    EnvironmentConfig, Geometry, IBL_SUNSET, Instance, Material, Scene, SceneLight, SkyMode,
    TonemapMode, Vertex,
    effects::{Burst, SparkPool},
    motion::{Feedback, FixedClock, JointPose, Skeleton},
    render::Camera,
};
use glam::{Mat4, Quat, Vec3};

const STARS: [i16; 12] = [1, 2, 1, -1, -2, -1, 0, 0, 2, 1, 0, -1];

const BEAT: u16 = 25; // 500 ms at 50 Hz
const SPARKS: usize = 32;
const STATIC_SLOTS: usize = 16;
const BIRD_SLOTS: usize = 9;
const STAR_SLOTS: usize = 8;
const SPARK_START: usize = STATIC_SLOTS + BIRD_SLOTS + STAR_SLOTS;
const SLOTS: usize = SPARK_START + SPARKS;

const GEOM_OCTA: usize = 0;
const GEOM_STAR: usize = 1;
const GEOM_WING_L: usize = 2;
const GEOM_WING_R: usize = 3;
const GEOM_RING: usize = 4;

const MAT_GUIDE: usize = 0;
const MAT_HORIZON: usize = 1;
const MAT_NODE: usize = 2;
const MAT_BEACON: usize = 3;
const MAT_BODY: usize = 4;
const MAT_WING: usize = 5;
const MAT_STAR: usize = 6;
const MAT_STAR_CORE: usize = 7;
const MAT_SPARK: usize = 8;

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
            pitch: 0.235 + response.pitch_yaw.x,
            yaw: self.x * 0.022 + response.pitch_yaw.y,
            distance: 0.88 + response.fov_delta,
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
                        spread: 4.1,
                        size: 0.068,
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
        let beat_pulse = (phase * TAU).cos();
        let flap = 0.08 + 0.24 * (phase * TAU).sin();
        let bank = 0.26 * (self.x - f32::from(self.lane));
        let wing = |side: f32| JointPose {
            rotation: Quat::from_rotation_z(side * flap),
            ..JointPose::default()
        };
        let root = JointPose {
            translation: Vec3::new(self.x, 0.02 * (phase * TAU).sin(), 0.04),
            rotation: Quat::from_rotation_z(bank) * Quat::from_rotation_y(-0.22 * bank),
            ..JointPose::default()
        };
        self.bird
            .pose(&[root, wing(-1.), wing(1.)], Mat4::IDENTITY)?;

        // Keep static stage guides/nodes and reuse the dynamic instance allocation.
        let instances = &mut self.scene.instances;
        instances.truncate(STATIC_SLOTS);
        push_bird_instances(
            instances,
            self.bird.world(),
            self.x,
            self.beat,
            phase,
            beat_pulse,
        );
        push_star_instances(instances, self.beat, phase);

        // Update dynamic point lights in the scene environment so native renders match browser.
        if self.scene.environment.lights.len() >= 3 {
            self.scene.environment.lights[1].position = [self.x, 0.15, 0.65];
            if let Some(&next_lane) = STARS.get(self.beat) {
                self.scene.environment.lights[2].position =
                    [f32::from(next_lane), 1.0 - phase, 0.55];
            }
        }

        // A shared opaque tint batches the whole burst. Fade by shrinking each
        // spark rather than sorting and drawing a transparent mesh per spark.
        let facing =
            Quat::from_rotation_y(self.camera.yaw) * Quat::from_rotation_x(-self.camera.pitch);
        for (i, spark) in self.sparks.billboards(facing)?.enumerate() {
            let streak = Mat4::from_scale(Vec3::new(0.38, [0.75, 1.05, 1.4, 1.75][i % 4], 0.38));
            instances.push(Instance {
                geometry: GEOM_OCTA,
                material: MAT_SPARK,
                transform: spark.transform * streak,
            });
        }
        instances.resize(SLOTS, parked_instance(GEOM_OCTA, MAT_SPARK));
        Ok(())
    }
}

fn parked_transform() -> Mat4 {
    Mat4::from_translation(Vec3::new(0., 1.9, -0.3)) * Mat4::from_scale(Vec3::splat(1e-4))
}

fn parked_instance(geometry: usize, material: usize) -> Instance {
    Instance {
        geometry,
        material,
        transform: parked_transform(),
    }
}

fn push_bird_instances(
    instances: &mut Vec<Instance>,
    bird: &[Mat4],
    bird_x: f32,
    beat: usize,
    phase: f32,
    beat_pulse: f32,
) {
    let mut push = |geometry, material, transform| {
        instances.push(Instance {
            geometry,
            material,
            transform,
        });
    };
    let halo_scale = 0.54 + 0.03 * (0.5 + 0.5 * beat_pulse);
    let beat_f = f32::from(u8::try_from(beat).unwrap_or(u8::MAX));
    let halo_spin = (beat_f + phase) * 0.9;
    push(
        GEOM_RING,
        MAT_BEACON,
        Mat4::from_translation(Vec3::new(bird_x, -0.19, -0.16))
            * Mat4::from_rotation_x(1.32)
            * Mat4::from_rotation_z(halo_spin)
            * Mat4::from_scale(Vec3::new(halo_scale, halo_scale, 0.12)),
    );
    push(
        GEOM_OCTA,
        MAT_BODY,
        bird[0] * Mat4::from_scale(Vec3::new(0.14, 0.36, 0.18)),
    );
    push(
        GEOM_STAR,
        MAT_STAR,
        bird[0]
            * Mat4::from_translation(Vec3::new(0.0, 0.31, 0.09))
            * Mat4::from_scale(Vec3::new(0.105, 0.135, 0.085)),
    );
    push(
        GEOM_OCTA,
        MAT_WING,
        bird[0]
            * Mat4::from_translation(Vec3::new(0.0, 0.04, 0.12))
            * Mat4::from_scale(Vec3::new(0.08, 0.15, 0.07)),
    );
    push(
        GEOM_OCTA,
        MAT_BODY,
        bird[0]
            * Mat4::from_translation(Vec3::new(0.0, -0.30, -0.04))
            * Mat4::from_scale(Vec3::new(0.12, 0.19, 0.065)),
    );
    push(
        GEOM_WING_L,
        MAT_WING,
        bird[1]
            * Mat4::from_translation(Vec3::new(-0.06, 0.02, 0.0))
            * Mat4::from_scale(Vec3::new(0.76, 0.50, 0.54)),
    );
    push(
        GEOM_WING_L,
        MAT_BODY,
        bird[1]
            * Mat4::from_translation(Vec3::new(-0.05, -0.07, -0.04))
            * Mat4::from_scale(Vec3::new(0.50, 0.34, 0.42)),
    );
    push(
        GEOM_WING_R,
        MAT_WING,
        bird[2]
            * Mat4::from_translation(Vec3::new(0.06, 0.02, 0.0))
            * Mat4::from_scale(Vec3::new(0.76, 0.50, 0.54)),
    );
    push(
        GEOM_WING_R,
        MAT_BODY,
        bird[2]
            * Mat4::from_translation(Vec3::new(0.05, -0.07, -0.04))
            * Mat4::from_scale(Vec3::new(0.50, 0.34, 0.42)),
    );
}

fn push_star_instances(instances: &mut Vec<Instance>, beat: usize, phase: f32) {
    // Four upcoming falling stars: outer 8-point HDR crystal + inner white-gold core.
    for (idx, row) in [1.0_f32, 2.0, 3.0, 4.0].into_iter().enumerate() {
        if let Some(&lane) = STARS.get(beat + idx) {
            let y = row - phase;
            let proximity = 1.0 - (y * 0.25).clamp(0.0, 1.0);
            let swell = 1.0 + 0.16 * proximity * proximity + 0.05 * (phase * TAU).sin().abs();
            let center = Mat4::from_translation(Vec3::new(f32::from(lane), y, 0.0));
            instances.push(Instance {
                geometry: GEOM_STAR,
                material: MAT_STAR,
                transform: center
                    * Mat4::from_rotation_y(1.65 * y + 0.45 * row)
                    * Mat4::from_rotation_z(0.14 * (y * 2.1).sin())
                    * Mat4::from_scale(Vec3::new(0.35, 0.40, 0.22) * swell),
            });
            instances.push(Instance {
                geometry: GEOM_OCTA,
                material: MAT_STAR_CORE,
                transform: center
                    * Mat4::from_rotation_y(-2.4 * y)
                    * Mat4::from_scale(Vec3::new(0.095, 0.145, 0.095) * swell),
            });
        } else {
            instances.push(parked_instance(GEOM_STAR, MAT_STAR));
            instances.push(parked_instance(GEOM_OCTA, MAT_STAR_CORE));
        }
    }
}

fn push_tri(mesh: &mut Geometry, a: Vec3, b: Vec3, c: Vec3) {
    let normal = (b - a).cross(c - a).normalize();
    let base = u32::try_from(mesh.vertices.len()).expect("hoshi mesh vertex count fits u32");
    for point in [a, b, c] {
        mesh.vertices.push(Vertex {
            position: point.to_array(),
            normal: normal.to_array(),
            color: [1.; 4],
            ..Vertex::default()
        });
    }
    mesh.indices.extend([base, base + 1, base + 2]);
}

fn octahedron_mesh() -> Geometry {
    let mut mesh = Geometry::default();
    for x in [-Vec3::X, Vec3::X] {
        for y in [-Vec3::Y, Vec3::Y] {
            for z in [-Vec3::Z, Vec3::Z] {
                let face = if x.cross(y).dot(z) > 0. {
                    [x, y, z]
                } else {
                    [y, x, z]
                };
                push_tri(&mut mesh, face[0], face[1], face[2]);
            }
        }
    }
    mesh
}

fn star_mesh() -> Geometry {
    let mut mesh = Geometry::default();
    let mut ring = [Vec3::ZERO; 16];
    for (i, slot) in ring.iter_mut().enumerate() {
        let angle = FRAC_PI_2 + f32::from(u8::try_from(i).expect("16 fits u8")) * (TAU / 16.0);
        let radius = match i % 4 {
            0 if i % 8 == 0 => 1.0,
            0 => 0.84,
            2 => 0.56,
            _ => 0.23,
        };
        *slot = Vec3::new(radius * angle.cos(), radius * angle.sin(), 0.0);
    }
    let front = Vec3::new(0.0, 0.0, 0.34);
    let back = Vec3::new(0.0, 0.0, -0.34);
    for i in 0..16 {
        let p0 = ring[i];
        let p1 = ring[(i + 1) % 16];
        push_tri(&mut mesh, front, p0, p1);
        push_tri(&mut mesh, back, p1, p0);
    }
    mesh
}

fn origami_wing_mesh(side: f32) -> Geometry {
    let mut mesh = Geometry::default();
    let root = Vec3::ZERO;
    let trail = Vec3::new(0.42 * side, -0.18, -0.04);
    let tip = Vec3::new(side, 0.14, -0.06);
    let lead = Vec3::new(0.48 * side, 0.22, 0.04);
    let ridge_f = Vec3::new(0.44 * side, 0.02, 0.13);
    let ridge_b = Vec3::new(0.44 * side, -0.01, -0.11);
    let ring = if side >= 0.0 {
        [root, trail, tip, lead]
    } else {
        [root, lead, tip, trail]
    };
    for i in 0..4 {
        let p0 = ring[i];
        let p1 = ring[(i + 1) % 4];
        push_tri(&mut mesh, ridge_f, p0, p1);
        push_tri(&mut mesh, ridge_b, p1, p0);
    }
    mesh
}

fn octa_ring_mesh() -> Geometry {
    let mut mesh = Geometry::default();
    let outer_r = 1.0_f32;
    let inner_r = 0.945_f32;
    let mid_r = 0.9725_f32;
    let half_z = 0.042_f32;
    let mut outer = [Vec3::ZERO; 8];
    let mut inner = [Vec3::ZERO; 8];
    let mut front = [Vec3::ZERO; 8];
    let mut back = [Vec3::ZERO; 8];
    for i in 0..8 {
        let angle = f32::from(u8::try_from(i).expect("8 fits u8")) * (TAU / 8.0) + (TAU / 16.0);
        let (sin_a, cos_a) = angle.sin_cos();
        outer[i] = Vec3::new(outer_r * cos_a, outer_r * sin_a, 0.0);
        inner[i] = Vec3::new(inner_r * cos_a, inner_r * sin_a, 0.0);
        front[i] = Vec3::new(mid_r * cos_a, mid_r * sin_a, half_z);
        back[i] = Vec3::new(mid_r * cos_a, mid_r * sin_a, -half_z);
    }
    for i in 0..8 {
        let j = (i + 1) % 8;
        push_tri(&mut mesh, outer[i], outer[j], front[j]);
        push_tri(&mut mesh, outer[i], front[j], front[i]);
        push_tri(&mut mesh, front[i], front[j], inner[j]);
        push_tri(&mut mesh, front[i], inner[j], inner[i]);
        push_tri(&mut mesh, inner[i], inner[j], back[j]);
        push_tri(&mut mesh, inner[i], back[j], back[i]);
        push_tri(&mut mesh, back[i], back[j], outer[j]);
        push_tri(&mut mesh, back[i], outer[j], outer[i]);
    }
    mesh
}

fn celestial_environment() -> EnvironmentConfig {
    EnvironmentConfig {
        lights: vec![
            SceneLight::directional([-0.35, -0.82, -0.45], [0.68, 0.82, 1.0], 2.3),
            SceneLight::point([0.0, 0.15, 0.65], [0.22, 0.84, 1.0], 4.2, 4.6),
            SceneLight::point([1.0, 1.0, 0.55], [1.0, 0.74, 0.20], 5.0, 4.8),
        ],
        ambient_sky: [0.10, 0.20, 0.42],
        ambient_ground: [0.025, 0.035, 0.08],
        ambient_intensity: 0.50,
        ibl_intensity: 0.65,
        ibl_preset: IBL_SUNSET,
        sky_mode: SkyMode::Backdrop,
        sun_direction: [0.26, 0.15, -0.95],
        bloom_intensity: 0.48,
        bloom_threshold: 0.85,
        bloom_radius: 0.92,
        bloom_mip_levels: 5,
        tonemap: TonemapMode::Aces,
        exposure: 1.06,
        vignette: 0.24,
        saturation: 1.08,
        contrast: 1.04,
        ..EnvironmentConfig::default()
    }
}

fn stage_materials() -> Vec<Material> {
    vec![
        // MAT_GUIDE: glowing celestial lane filaments
        Material {
            base_color: [0.10, 0.24, 0.46, 1.0],
            metallic: 0.72,
            roughness: 0.22,
            emissive: [0.022, 0.075, 0.18],
            ..Material::default()
        },
        // MAT_HORIZON: quieter cool sapphire-steel catch-plane rail at y = 0
        Material {
            base_color: [0.10, 0.24, 0.44, 1.0],
            metallic: 0.78,
            roughness: 0.22,
            emissive: [0.025, 0.085, 0.18],
            ..Material::default()
        },
        // MAT_NODE: 5 catch-horizon diamond nodes & upper spawn finials
        Material {
            base_color: [0.20, 0.62, 0.94, 1.0],
            metallic: 0.58,
            roughness: 0.16,
            emissive: [0.10, 0.34, 0.64],
            ..Material::default()
        },
        // MAT_BEACON: razor-thin, dark-centered orbital rim beneath the bird belly
        Material {
            base_color: [0.08, 0.48, 0.84, 1.0],
            metallic: 0.62,
            roughness: 0.18,
            emissive: [0.04, 0.24, 0.48],
            ..Material::default()
        },
        // MAT_BODY: crisp pearl-silver metallic origami bird fuselage
        Material {
            base_color: [0.92, 0.96, 1.0, 1.0],
            metallic: 0.44,
            roughness: 0.22,
            emissive: [0.04, 0.08, 0.15],
            clearcoat: 0.55,
            clearcoat_roughness: 0.14,
            ..Material::default()
        },
        // MAT_WING: vibrant sapphire-cyan origami wings with crisp facet shading
        Material {
            base_color: [0.05, 0.66, 0.96, 1.0],
            metallic: 0.38,
            roughness: 0.19,
            emissive: [0.06, 0.32, 0.58],
            clearcoat: 0.45,
            clearcoat_roughness: 0.14,
            iridescence: 0.45,
            ..Material::default()
        },
        // MAT_STAR: sculpted 8-point molten-gold stars preserving sharp origami facets
        Material {
            base_color: [1.0, 0.72, 0.18, 1.0],
            metallic: 0.72,
            roughness: 0.16,
            emissive: [1.15, 0.62, 0.12],
            ..Material::default()
        },
        // MAT_STAR_CORE: incandescent champagne-gold inner star heart
        Material {
            base_color: [1.0, 0.90, 0.56, 1.0],
            metallic: 0.40,
            roughness: 0.12,
            emissive: [2.4, 1.55, 0.36],
            ..Material::default()
        },
        // MAT_SPARK: incandescent catch sparks
        Material {
            base_color: [3.2, 2.0, 0.52, 1.0],
            unlit: true,
            ..Material::default()
        },
    ]
}

fn stage() -> Scene {
    let mut scene = Scene {
        geometries: vec![
            octahedron_mesh(),
            star_mesh(),
            origami_wing_mesh(-1.0),
            origami_wing_mesh(1.0),
            octa_ring_mesh(),
        ],
        materials: stage_materials(),
        instances: Vec::with_capacity(SLOTS),
        environment: celestial_environment(),
        ..Scene::default()
    };

    // 5 vertical celestial lane rails extending softly below y = 0 so the catch plane
    // sits cleanly higher above the bottom control bar (slots 0..5).
    for lane in -2_i16..=2 {
        scene.instances.push(Instance {
            geometry: GEOM_OCTA,
            material: MAT_GUIDE,
            transform: Mat4::from_translation(Vec3::new(f32::from(lane), 1.78, -0.32))
                * Mat4::from_scale(Vec3::new(0.017, 2.78, 0.017)),
        });
    }
    // Horizontal catch-horizon crystal bar at y = 0 (slot 5)
    scene.instances.push(Instance {
        geometry: GEOM_OCTA,
        material: MAT_HORIZON,
        transform: Mat4::from_translation(Vec3::new(0.0, 0.0, -0.30))
            * Mat4::from_scale(Vec3::new(2.26, 0.014, 0.014)),
    });
    // 5 glowing catch-horizon diamond nodes at y = 0 (slots 6..11)
    for lane in -2_i16..=2 {
        scene.instances.push(Instance {
            geometry: GEOM_OCTA,
            material: MAT_NODE,
            transform: Mat4::from_translation(Vec3::new(f32::from(lane), 0.0, -0.25))
                * Mat4::from_scale(Vec3::new(0.088, 0.088, 0.055)),
        });
    }
    // 5 upper star-gate finial crystals crowning each lane cleanly above row 4 (slots 11..16)
    for lane in -2_i16..=2 {
        scene.instances.push(Instance {
            geometry: GEOM_OCTA,
            material: MAT_NODE,
            transform: Mat4::from_translation(Vec3::new(f32::from(lane), 4.58, -0.32))
                * Mat4::from_scale(Vec3::new(0.068, 0.118, 0.055)),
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

    /// Bird's current smoothed horizontal position.
    #[must_use]
    #[cfg_attr(target_arch = "wasm32", wasm_bindgen(js_name = birdX))]
    pub fn bird_x(&self) -> f32 {
        self.x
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
            viewer.load_scene(game.scene.clone()).map_err(error)?;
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
                .apply_transforms(bytemuck::cast_slice(&transforms))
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
