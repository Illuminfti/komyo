//! Declarative agent-first scene authoring, atomic patch transactions,
//! content-addressed revision snapshots, and CPU-only spatial oracle diagnostics.
//!
//! A [`Stage`] holds a serializable [`SceneSpec`] (plus optional per-entity
//! conditioned mesh overrides), validates every mutation transactionally,
//! predicts viewport visibility in WebGPU `[0, 1]` clip depth, and compiles
//! cleanly to a standard [`Scene`] or [`World`] with zero GPU or browser
//! dependencies.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::fmt;

use glam::{EulerRot, Mat3, Mat4, Quat, Vec3, Vec4};
use serde::{Deserialize, Serialize};

use crate::assets::load_asset_by_format;
use crate::bvh::{RayHit, SceneBvh};
use crate::curves::{
    CatmullRom3, extrude_polygon_mesh, lathe_mesh, rounded_box_mesh, terrain_heightfield_mesh,
    torus_knot_mesh, tube_mesh,
};
use crate::hdr::{IblPrefilter, PMREM_MIPS, decode_exr_hdr, decode_rgbe_hdr, generate_studio_hdr};
use crate::ksl::{CompiledKslMaterial, CompiledKslPost, KslGraph, KslKind};
use crate::mesh_ops::{
    CsgOp, csg_boolean, generate_text_3d, project_decal, simplify_mesh, smooth_mesh, subdivide_mesh,
};
use crate::pathtrace::{PathTraceConfig, PathTraceResult, render_pathtraced_scene};
use crate::physics::{ColliderShape, PhysicsConfig, PhysicsStats, PhysicsWorld, RigidBodyDesc};
use crate::primitives::{
    MaterialPreset, box_mesh, capsule_mesh, cone_mesh, cylinder_mesh, grid_mesh, icosahedron_mesh,
    octahedron_mesh, plane_mesh, ring_mesh, sphere_mesh, torus_mesh,
};
use crate::textures::{ProceduralTexture, generate_pbr_textures};
use crate::{
    Bounds, EnvironmentConfig, FogMode, Geometry, IBL_NIGHT, Instance, LineVertex, MAX_CLIP_PLANES,
    MAX_CUSTOM_SHADERS, MAX_SCENE_LIGHTS, Material, STYLIZED_DISSOLVE, STYLIZED_HOLOGRAM,
    STYLIZED_PBR, STYLIZED_TOON, STYLIZED_WATER, Scene, SceneLight, SkyMode, Texture, TextureRef,
    TextureSampler, TonemapMode, Vertex, World, affine,
};

const DEFAULT_FOV_DEG: f32 = 38.0;
const ORBIT_FOV_RAD: f32 = 0.66;
const MIN_SCALE_ABS: f32 = 1e-6;
const MIN_CLIP_W: f32 = 1e-5;
const TINY_COVERAGE_PCT: f32 = 0.5;
const OVERSIZED_COVERAGE_PCT: f32 = 92.0;
const PROCEDURAL_TEX_SIZE: u32 = 256;
const PROCEDURAL_TEX_SEED: u32 = 1;

const fn default_box_size() -> [f32; 3] {
    [1.0, 1.0, 1.0]
}
const fn default_plane_extent() -> f32 {
    10.0
}
const fn default_radius() -> f32 {
    0.5
}
const fn default_height() -> f32 {
    1.0
}
const fn default_capsule_radius() -> f32 {
    0.35
}
const fn default_capsule_height() -> f32 {
    1.6
}
const fn default_major_radius() -> f32 {
    0.6
}
const fn default_minor_radius() -> f32 {
    0.2
}
const fn default_ring_inner() -> f32 {
    0.35
}
const fn default_ring_outer() -> f32 {
    0.7
}
const fn default_grid_divisions() -> u32 {
    10
}
const fn default_segments() -> u32 {
    32
}
const fn default_rings() -> u32 {
    16
}
const fn default_capsule_segments() -> u32 {
    24
}
const fn default_major_segments() -> u32 {
    36
}
const fn default_minor_segments() -> u32 {
    18
}
const fn default_bevel_radius() -> f32 {
    0.1
}
const fn default_rounded_segments() -> u32 {
    4
}
const fn default_knot_p() -> u32 {
    2
}
const fn default_knot_q() -> u32 {
    3
}
const fn default_knot_radius() -> f32 {
    0.8
}
const fn default_tube_radius() -> f32 {
    0.1
}
const fn default_tube_segments() -> u32 {
    64
}
const fn default_tubular_segments() -> u32 {
    128
}
const fn default_radial_segments() -> u32 {
    16
}
const fn default_extrude_depth() -> f32 {
    0.4
}
const fn default_bevel_size() -> f32 {
    0.05
}
const fn default_bevel_segments() -> u32 {
    2
}
const fn default_terrain_size() -> f32 {
    20.0
}
const fn default_terrain_divisions() -> u32 {
    64
}
const fn default_terrain_height() -> f32 {
    3.0
}
const fn default_terrain_seed() -> u64 {
    1
}
const fn default_terrain_octaves() -> u32 {
    5
}
const fn default_csg_resolution() -> u32 {
    36
}
const fn default_subdivide_levels() -> u32 {
    1
}
const fn default_simplify_ratio() -> f32 {
    0.5
}
const fn default_smooth_iterations() -> u32 {
    3
}
const fn default_smooth_lambda() -> f32 {
    0.4
}
const DEFAULT_PICK_ASPECT: f32 = 16.0 / 9.0;
const fn default_auto_yaw() -> f32 {
    22.0
}
const fn default_auto_pitch() -> f32 {
    14.0
}
const fn default_fill() -> f32 {
    0.72
}
const fn default_orbit_yaw() -> f32 {
    18.0
}
const fn default_orbit_pitch() -> f32 {
    11.0
}
const fn default_orbit_distance() -> f32 {
    1.0
}
const fn default_fov_deg() -> f32 {
    DEFAULT_FOV_DEG
}
const fn default_true() -> bool {
    true
}
const fn default_one() -> f32 {
    1.0
}
const fn default_text3d_height() -> f32 {
    1.0
}
const fn default_text3d_depth() -> f32 {
    0.2
}
const fn default_text3d_bevel() -> f32 {
    0.02
}
const fn default_decal_normal() -> [f32; 3] {
    [0.0, 0.0, 1.0]
}
const fn default_decal_up() -> [f32; 3] {
    [0.0, 1.0, 0.0]
}
const fn default_decal_size() -> [f32; 3] {
    [1.0, 1.0, 1.0]
}
const fn default_decal_offset() -> f32 {
    0.005
}
const fn default_area_dir() -> [f32; 3] {
    [0.0, -1.0, 0.0]
}
const fn default_white_rgb() -> [f32; 3] {
    [1.0, 1.0, 1.0]
}
#[allow(clippy::trivially_copy_pass_by_ref)]
const fn is_true(v: &bool) -> bool {
    *v
}
#[allow(clippy::trivially_copy_pass_by_ref)]
const fn is_false(v: &bool) -> bool {
    !*v
}

/// Built-in lighting presets matching the renderer's light indices.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LightPreset {
    #[default]
    Studio,
    Sunset,
    Moon,
    Ink,
}

impl LightPreset {
    /// Numeric preset index (`0..4`) accepted by the renderer camera uniform.
    #[must_use]
    pub const fn as_u32(self) -> u32 {
        match self {
            Self::Studio => 0,
            Self::Sunset => 1,
            Self::Moon => 2,
            Self::Ink => 3,
        }
    }

    /// Lowercase canonical preset name.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Studio => "studio",
            Self::Sunset => "sunset",
            Self::Moon => "moon",
            Self::Ink => "ink",
        }
    }

    /// Parse a lighting preset name (case-insensitive).
    #[must_use]
    pub fn from_name(name: &str) -> Option<Self> {
        match name.trim().to_ascii_lowercase().as_str() {
            "studio" => Some(Self::Studio),
            "sunset" => Some(Self::Sunset),
            "moon" => Some(Self::Moon),
            "ink" => Some(Self::Ink),
            _ => None,
        }
    }
}

/// Declarative camera specification for a [`Stage`].
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "mode", rename_all = "snake_case", deny_unknown_fields)]
pub enum CameraSpec {
    /// Automatically frame the whole scene at the requested angle and viewport fill.
    AutoFrame {
        #[serde(default = "default_auto_yaw")]
        yaw_deg: f32,
        #[serde(default = "default_auto_pitch")]
        pitch_deg: f32,
        #[serde(default = "default_fill")]
        fill: f32,
    },
    /// Orbit around the scene bounds center using the renderer's exact orbit formula.
    Orbit {
        #[serde(default = "default_orbit_yaw")]
        yaw_deg: f32,
        #[serde(default = "default_orbit_pitch")]
        pitch_deg: f32,
        #[serde(default = "default_orbit_distance")]
        distance: f32,
    },
    /// Explicit perspective camera defined by eye position, look target, and vertical FOV.
    LookAt {
        eye: [f32; 3],
        target: [f32; 3],
        #[serde(default = "default_fov_deg")]
        fov_deg: f32,
    },
}

impl Default for CameraSpec {
    fn default() -> Self {
        Self::AutoFrame {
            yaw_deg: default_auto_yaw(),
            pitch_deg: default_auto_pitch(),
            fill: default_fill(),
        }
    }
}

/// Procedural shape specification for an entity.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case", deny_unknown_fields)]
pub enum ShapeSpec {
    Box {
        #[serde(default = "default_box_size")]
        size: [f32; 3],
    },
    Plane {
        #[serde(default = "default_plane_extent")]
        width: f32,
        #[serde(default = "default_plane_extent")]
        depth: f32,
    },
    Grid {
        #[serde(default = "default_plane_extent")]
        size: f32,
        #[serde(default = "default_grid_divisions")]
        divisions: u32,
    },
    Ring {
        #[serde(default = "default_ring_inner")]
        inner_radius: f32,
        #[serde(default = "default_ring_outer")]
        outer_radius: f32,
        #[serde(default = "default_segments")]
        segments: u32,
    },
    Sphere {
        #[serde(default = "default_radius")]
        radius: f32,
        #[serde(default = "default_segments")]
        segments: u32,
        #[serde(default = "default_rings")]
        rings: u32,
    },
    Cylinder {
        #[serde(default = "default_radius")]
        radius_top: f32,
        #[serde(default = "default_radius")]
        radius_bottom: f32,
        #[serde(default = "default_height")]
        height: f32,
        #[serde(default = "default_segments")]
        segments: u32,
    },
    Cone {
        #[serde(default = "default_radius")]
        radius: f32,
        #[serde(default = "default_height")]
        height: f32,
        #[serde(default = "default_segments")]
        segments: u32,
    },
    Capsule {
        #[serde(default = "default_capsule_radius")]
        radius: f32,
        #[serde(default = "default_capsule_height")]
        height: f32,
        #[serde(default = "default_capsule_segments")]
        segments: u32,
    },
    Torus {
        #[serde(default = "default_major_radius")]
        major_radius: f32,
        #[serde(default = "default_minor_radius")]
        minor_radius: f32,
        #[serde(default = "default_major_segments")]
        major_segments: u32,
        #[serde(default = "default_minor_segments")]
        minor_segments: u32,
    },
    Octahedron {
        #[serde(default = "default_radius")]
        radius: f32,
    },
    Icosahedron {
        #[serde(default = "default_radius")]
        radius: f32,
    },
    RoundedBox {
        #[serde(default = "default_box_size")]
        size: [f32; 3],
        #[serde(default = "default_bevel_radius")]
        radius: f32,
        #[serde(default = "default_rounded_segments")]
        segments: u32,
    },
    TorusKnot {
        #[serde(default = "default_knot_p")]
        p: u32,
        #[serde(default = "default_knot_q")]
        q: u32,
        #[serde(default = "default_knot_radius")]
        radius: f32,
        #[serde(default = "default_minor_radius")]
        tube: f32,
        #[serde(default = "default_tubular_segments")]
        tubular_segments: u32,
        #[serde(default = "default_radial_segments")]
        radial_segments: u32,
    },
    Tube {
        points: Vec<[f32; 3]>,
        #[serde(default = "default_tube_radius")]
        radius: f32,
        #[serde(default = "default_tube_segments")]
        tubular_segments: u32,
        #[serde(default = "default_radial_segments")]
        radial_segments: u32,
        #[serde(default)]
        closed: bool,
    },
    Lathe {
        points: Vec<[f32; 2]>,
        #[serde(default = "default_segments")]
        segments: u32,
    },
    Extrude {
        points: Vec<[f32; 2]>,
        #[serde(default = "default_extrude_depth")]
        depth: f32,
        #[serde(default = "default_bevel_size")]
        bevel: f32,
        #[serde(default = "default_bevel_segments")]
        bevel_segments: u32,
    },
    Terrain {
        #[serde(default = "default_terrain_size")]
        size: f32,
        #[serde(default = "default_terrain_divisions")]
        divisions: u32,
        #[serde(default = "default_terrain_height")]
        height: f32,
        #[serde(default = "default_terrain_seed")]
        seed: u64,
        #[serde(default = "default_terrain_octaves")]
        octaves: u32,
    },
    Csg {
        op: CsgOp,
        a: Box<Self>,
        b: Box<Self>,
        #[serde(default = "default_csg_resolution")]
        resolution: u32,
    },
    #[serde(alias = "text_3d")]
    Text3d {
        text: String,
        #[serde(default = "default_text3d_height")]
        height: f32,
        #[serde(default = "default_text3d_depth")]
        depth: f32,
        #[serde(default = "default_text3d_bevel")]
        bevel: f32,
    },
    Decal {
        target: String,
        #[serde(default)]
        center: [f32; 3],
        #[serde(default = "default_decal_normal")]
        normal: [f32; 3],
        #[serde(default = "default_decal_up")]
        up: [f32; 3],
        #[serde(default = "default_decal_size")]
        size: [f32; 3],
        #[serde(default = "default_decal_offset")]
        offset: f32,
    },
}

impl Default for ShapeSpec {
    fn default() -> Self {
        Self::Box {
            size: default_box_size(),
        }
    }
}

impl ShapeSpec {
    /// Shorthand for a box with `[width, height, depth]`.
    #[must_use]
    pub const fn box_xyz(width: f32, height: f32, depth: f32) -> Self {
        Self::Box {
            size: [width, height, depth],
        }
    }

    /// Shorthand for a cube of edge length `side`.
    #[must_use]
    pub const fn cube(side: f32) -> Self {
        Self::Box {
            size: [side, side, side],
        }
    }

    /// Shorthand for an XZ ground plane.
    #[must_use]
    pub const fn plane(width: f32, depth: f32) -> Self {
        Self::Plane { width, depth }
    }

    /// Shorthand for a subdivided XZ ground grid.
    #[must_use]
    pub const fn grid(size: f32, divisions: u32) -> Self {
        Self::Grid { size, divisions }
    }

    /// Shorthand for an XZ annular ring with default tessellation.
    #[must_use]
    pub const fn ring(inner_radius: f32, outer_radius: f32) -> Self {
        Self::Ring {
            inner_radius,
            outer_radius,
            segments: default_segments(),
        }
    }

    /// Shorthand for a sphere with default tessellation.
    #[must_use]
    pub const fn sphere(radius: f32) -> Self {
        Self::Sphere {
            radius,
            segments: default_segments(),
            rings: default_rings(),
        }
    }

    /// Shorthand for a cylinder or cone with default tessellation.
    #[must_use]
    pub const fn cylinder(radius_top: f32, radius_bottom: f32, height: f32) -> Self {
        Self::Cylinder {
            radius_top,
            radius_bottom,
            height,
            segments: default_segments(),
        }
    }

    /// Shorthand for a closed Y-axis cone with default tessellation.
    #[must_use]
    pub const fn cone(radius: f32, height: f32) -> Self {
        Self::Cone {
            radius,
            height,
            segments: default_segments(),
        }
    }

    /// Shorthand for a capsule with default tessellation.
    #[must_use]
    pub const fn capsule(radius: f32, height: f32) -> Self {
        Self::Capsule {
            radius,
            height,
            segments: default_capsule_segments(),
        }
    }

    /// Shorthand for an XZ-plane torus with default tessellation.
    #[must_use]
    pub const fn torus(major_radius: f32, minor_radius: f32) -> Self {
        Self::Torus {
            major_radius,
            minor_radius,
            major_segments: default_major_segments(),
            minor_segments: default_minor_segments(),
        }
    }

    /// Shorthand for a regular octahedron of `radius`.
    #[must_use]
    pub const fn octahedron(radius: f32) -> Self {
        Self::Octahedron { radius }
    }

    /// Shorthand for a regular icosahedron of `radius`.
    #[must_use]
    pub const fn icosahedron(radius: f32) -> Self {
        Self::Icosahedron { radius }
    }

    /// Shorthand for a beveled rounded box with default corner tessellation.
    #[must_use]
    pub const fn rounded_box(size: [f32; 3], radius: f32) -> Self {
        Self::RoundedBox {
            size,
            radius,
            segments: default_rounded_segments(),
        }
    }

    /// Shorthand for a `(p, q)` torus knot with default tessellation.
    #[must_use]
    pub const fn torus_knot(p: u32, q: u32, radius: f32, tube: f32) -> Self {
        Self::TorusKnot {
            p,
            q,
            radius,
            tube,
            tubular_segments: default_tubular_segments(),
            radial_segments: default_radial_segments(),
        }
    }

    /// Shorthand for a Bishop-frame Catmull-Rom tube along 3D control `points`.
    #[must_use]
    pub const fn tube(points: Vec<[f32; 3]>, radius: f32, closed: bool) -> Self {
        Self::Tube {
            points,
            radius,
            tubular_segments: default_tube_segments(),
            radial_segments: default_radial_segments(),
            closed,
        }
    }

    /// Shorthand for a revolved 2D `(radius, y)` lathe mesh.
    #[must_use]
    pub const fn lathe(points: Vec<[f32; 2]>, segments: u32) -> Self {
        Self::Lathe { points, segments }
    }

    /// Shorthand for a beveled extruded 2D polygon mesh.
    #[must_use]
    pub const fn extrude(points: Vec<[f32; 2]>, depth: f32, bevel: f32) -> Self {
        Self::Extrude {
            points,
            depth,
            bevel,
            bevel_segments: default_bevel_segments(),
        }
    }

    /// Shorthand for a seeded multi-octave fBM terrain heightfield.
    #[must_use]
    pub const fn terrain(size: f32, divisions: u32, height: f32, seed: u64) -> Self {
        Self::Terrain {
            size,
            divisions,
            height,
            seed,
            octaves: default_terrain_octaves(),
        }
    }

    /// Shorthand for a watertight SDF Marching-Tetrahedra CSG boolean shape.
    #[must_use]
    pub fn csg(op: CsgOp, a: Self, b: Self, resolution: u32) -> Self {
        Self::Csg {
            op,
            a: Box::new(a),
            b: Box::new(b),
            resolution,
        }
    }

    /// Shorthand for a watertight 3D extruded geometric vector text mesh.
    #[must_use]
    pub fn text_3d(text: impl Into<String>, height: f32, depth: f32, bevel: f32) -> Self {
        Self::Text3d {
            text: text.into(),
            height,
            depth,
            bevel,
        }
    }

    /// Shorthand for an oriented-bounding-box surface decal projected onto `target`.
    #[must_use]
    pub fn decal(
        target: impl Into<String>,
        center: [f32; 3],
        normal: [f32; 3],
        up: [f32; 3],
        size: [f32; 3],
        offset: f32,
    ) -> Self {
        Self::Decal {
            target: target.into(),
            center,
            normal,
            up,
            size,
            offset,
        }
    }

    fn validate(&self, path: &str) -> Result<(), StageError> {
        match self {
            Self::Box { size } => validate_box_size(*size, path),
            Self::Plane { width, depth } => {
                require_positive(*width, &format!("{path}.width"), "plane width", "10.0")?;
                require_positive(*depth, &format!("{path}.depth"), "plane depth", "10.0")
            }
            Self::Grid { size, divisions } => {
                require_positive(*size, &format!("{path}.size"), "grid size", "10.0")?;
                require_min_div(
                    *divisions,
                    1,
                    &format!("{path}.divisions"),
                    "grid divisions",
                )
            }
            Self::Ring {
                inner_radius,
                outer_radius,
                segments,
            } => validate_ordered_radii(
                *inner_radius,
                *outer_radius,
                *segments,
                path,
                "ring",
                "inner_radius",
                "outer_radius",
            ),
            Self::Sphere {
                radius,
                segments,
                rings,
            } => {
                require_positive(*radius, &format!("{path}.radius"), "sphere radius", "0.5")?;
                require_min_div(*segments, 3, &format!("{path}.segments"), "sphere segments")?;
                require_min_div(*rings, 2, &format!("{path}.rings"), "sphere rings")
            }
            Self::Cylinder {
                radius_top,
                radius_bottom,
                height,
                segments,
            } => validate_cylinder(*radius_top, *radius_bottom, *height, *segments, path),
            Self::Cone {
                radius,
                height,
                segments,
            } => {
                require_positive(*radius, &format!("{path}.radius"), "cone radius", "0.5")?;
                require_positive(*height, &format!("{path}.height"), "cone height", "1.0")?;
                require_min_div(*segments, 3, &format!("{path}.segments"), "cone segments")
            }
            Self::Capsule {
                radius,
                height,
                segments,
            } => {
                require_positive(*radius, &format!("{path}.radius"), "capsule radius", "0.35")?;
                require_positive(*height, &format!("{path}.height"), "capsule height", "1.6")?;
                require_min_div(
                    *segments,
                    3,
                    &format!("{path}.segments"),
                    "capsule segments",
                )
            }
            Self::Torus {
                major_radius,
                minor_radius,
                major_segments,
                minor_segments,
            } => validate_torus(
                *major_radius,
                *minor_radius,
                *major_segments,
                *minor_segments,
                path,
            ),
            Self::Octahedron { radius } => require_positive(
                *radius,
                &format!("{path}.radius"),
                "octahedron radius",
                "0.5",
            ),
            Self::Icosahedron { radius } => require_positive(
                *radius,
                &format!("{path}.radius"),
                "icosahedron radius",
                "0.5",
            ),
            Self::RoundedBox { .. }
            | Self::TorusKnot { .. }
            | Self::Tube { .. }
            | Self::Lathe { .. }
            | Self::Extrude { .. }
            | Self::Terrain { .. }
            | Self::Csg { .. }
            | Self::Text3d { .. }
            | Self::Decal { .. } => self.validate_procedural(path),
        }
    }

    fn validate_procedural(&self, path: &str) -> Result<(), StageError> {
        match self {
            Self::RoundedBox {
                size,
                radius,
                segments,
            } => {
                validate_box_size(*size, path)?;
                require_non_negative(
                    *radius,
                    &format!("{path}.radius"),
                    "rounded_box radius",
                    "0.1",
                )?;
                require_min_div(
                    *segments,
                    1,
                    &format!("{path}.segments"),
                    "rounded_box segments",
                )
            }
            Self::TorusKnot {
                p,
                q,
                radius,
                tube,
                tubular_segments,
                radial_segments,
            } => validate_torus_knot(
                *p,
                *q,
                *radius,
                *tube,
                *tubular_segments,
                *radial_segments,
                path,
            ),
            Self::Tube {
                points,
                radius,
                tubular_segments,
                radial_segments,
                closed,
            } => validate_tube(
                points,
                *radius,
                *tubular_segments,
                *radial_segments,
                *closed,
                path,
            ),
            Self::Lathe { points, segments } => validate_lathe(points, *segments, path),
            Self::Extrude {
                points,
                depth,
                bevel,
                ..
            } => validate_extrude(points, *depth, *bevel, path),
            Self::Terrain {
                size,
                divisions,
                height,
                octaves,
                ..
            } => validate_terrain(*size, *divisions, *height, *octaves, path),
            Self::Csg {
                a, b, resolution, ..
            } => {
                a.validate(&format!("{path}.a"))?;
                b.validate(&format!("{path}.b"))?;
                validate_csg_resolution(*resolution, &format!("{path}.resolution"))
            }
            Self::Text3d {
                text,
                height,
                depth,
                bevel,
            } => validate_text_3d(text, *height, *depth, *bevel, path),
            Self::Decal {
                target,
                center,
                normal,
                up,
                size,
                offset,
            } => validate_decal(target, *center, *normal, *up, *size, *offset, path),
            _ => unreachable!(),
        }
    }

    fn build_geometry(&self) -> Geometry {
        match self {
            Self::Box { size } => box_mesh(*size),
            Self::Plane { width, depth } => plane_mesh(*width, *depth),
            Self::Grid { size, divisions } => grid_mesh(*size, *divisions),
            Self::Ring {
                inner_radius,
                outer_radius,
                segments,
            } => ring_mesh(*inner_radius, *outer_radius, *segments),
            Self::Sphere {
                radius,
                segments,
                rings,
            } => sphere_mesh(*radius, *segments, *rings),
            Self::Cylinder {
                radius_top,
                radius_bottom,
                height,
                segments,
            } => cylinder_mesh(*radius_top, *radius_bottom, *height, *segments),
            Self::Cone {
                radius,
                height,
                segments,
            } => cone_mesh(*radius, *height, *segments),
            Self::Capsule {
                radius,
                height,
                segments,
            } => capsule_mesh(*radius, *height, *segments),
            Self::Torus {
                major_radius,
                minor_radius,
                major_segments,
                minor_segments,
            } => torus_mesh(
                *major_radius,
                *minor_radius,
                *major_segments,
                *minor_segments,
            ),
            Self::Octahedron { radius } => octahedron_mesh(*radius),
            Self::Icosahedron { radius } => icosahedron_mesh(*radius),
            Self::RoundedBox { .. }
            | Self::TorusKnot { .. }
            | Self::Tube { .. }
            | Self::Lathe { .. }
            | Self::Extrude { .. }
            | Self::Terrain { .. }
            | Self::Csg { .. }
            | Self::Text3d { .. }
            | Self::Decal { .. } => self.build_procedural_geometry(),
        }
    }

    fn build_procedural_geometry(&self) -> Geometry {
        match self {
            Self::RoundedBox {
                size,
                radius,
                segments,
            } => rounded_box_mesh(*size, *radius, *segments),
            Self::TorusKnot {
                p,
                q,
                radius,
                tube,
                tubular_segments,
                radial_segments,
            } => torus_knot_mesh(*p, *q, *radius, *tube, *tubular_segments, *radial_segments),
            Self::Tube {
                points,
                radius,
                tubular_segments,
                radial_segments,
                closed,
            } => {
                let pts: Vec<Vec3> = points.iter().copied().map(Vec3::from_array).collect();
                tube_mesh(&pts, *radius, *tubular_segments, *radial_segments, *closed)
                    .unwrap_or_else(|_| box_mesh([1.0, 1.0, 1.0]))
            }
            Self::Lathe { points, segments } => {
                lathe_mesh(points, *segments).unwrap_or_else(|_| box_mesh([1.0, 1.0, 1.0]))
            }
            Self::Extrude {
                points,
                depth,
                bevel,
                bevel_segments,
            } => extrude_polygon_mesh(points, *depth, *bevel, *bevel_segments)
                .unwrap_or_else(|_| box_mesh([1.0, 1.0, 1.0])),
            Self::Terrain {
                size,
                divisions,
                height,
                seed,
                octaves,
            } => terrain_heightfield_mesh(*size, *divisions, *height, *seed, *octaves),
            Self::Csg {
                op,
                a,
                b,
                resolution,
            } => {
                let ga = a.build_geometry();
                let gb = b.build_geometry();
                csg_boolean(&ga, &gb, *op, *resolution)
                    .unwrap_or_else(|_| box_mesh([1.0, 1.0, 1.0]))
            }
            Self::Text3d {
                text,
                height,
                depth,
                bevel,
            } => generate_text_3d(text, *height, *depth, *bevel)
                .unwrap_or_else(|_| box_mesh([1.0, 1.0, 1.0])),
            Self::Decal { .. } => box_mesh([1.0, 1.0, 1.0]),
            _ => unreachable!(),
        }
    }

    fn key(&self) -> ShapeKey {
        match self {
            Self::Box { size } => ShapeKey::Box(size.map(f32_bits)),
            Self::Plane { width, depth } => ShapeKey::Plane(f32_bits(*width), f32_bits(*depth)),
            Self::Grid { size, divisions } => ShapeKey::Grid(f32_bits(*size), *divisions),
            Self::Ring {
                inner_radius,
                outer_radius,
                segments,
            } => ShapeKey::Ring(f32_bits(*inner_radius), f32_bits(*outer_radius), *segments),
            Self::Sphere {
                radius,
                segments,
                rings,
            } => ShapeKey::Sphere(f32_bits(*radius), *segments, *rings),
            Self::Cylinder {
                radius_top,
                radius_bottom,
                height,
                segments,
            } => ShapeKey::Cylinder(
                f32_bits(*radius_top),
                f32_bits(*radius_bottom),
                f32_bits(*height),
                *segments,
            ),
            Self::Cone {
                radius,
                height,
                segments,
            } => ShapeKey::Cone(f32_bits(*radius), f32_bits(*height), *segments),
            Self::Capsule {
                radius,
                height,
                segments,
            } => ShapeKey::Capsule(f32_bits(*radius), f32_bits(*height), *segments),
            Self::Torus {
                major_radius,
                minor_radius,
                major_segments,
                minor_segments,
            } => ShapeKey::Torus(
                f32_bits(*major_radius),
                f32_bits(*minor_radius),
                *major_segments,
                *minor_segments,
            ),
            Self::Octahedron { radius } => ShapeKey::Octahedron(f32_bits(*radius)),
            Self::Icosahedron { radius } => ShapeKey::Icosahedron(f32_bits(*radius)),
            Self::RoundedBox { .. }
            | Self::TorusKnot { .. }
            | Self::Tube { .. }
            | Self::Lathe { .. }
            | Self::Extrude { .. }
            | Self::Terrain { .. }
            | Self::Csg { .. }
            | Self::Text3d { .. }
            | Self::Decal { .. } => self.procedural_key(),
        }
    }

    fn procedural_key(&self) -> ShapeKey {
        match self {
            Self::RoundedBox {
                size,
                radius,
                segments,
            } => ShapeKey::RoundedBox(size.map(f32_bits), f32_bits(*radius), *segments),
            Self::TorusKnot {
                p,
                q,
                radius,
                tube,
                tubular_segments,
                radial_segments,
            } => ShapeKey::TorusKnot(
                *p,
                *q,
                f32_bits(*radius),
                f32_bits(*tube),
                *tubular_segments,
                *radial_segments,
            ),
            Self::Tube {
                points,
                radius,
                tubular_segments,
                radial_segments,
                closed,
            } => ShapeKey::Tube(
                points.iter().map(|p| p.map(f32_bits)).collect(),
                f32_bits(*radius),
                *tubular_segments,
                *radial_segments,
                *closed,
            ),
            Self::Lathe { points, segments } => {
                ShapeKey::Lathe(points.iter().map(|p| p.map(f32_bits)).collect(), *segments)
            }
            Self::Extrude {
                points,
                depth,
                bevel,
                bevel_segments,
            } => ShapeKey::Extrude(
                points.iter().map(|p| p.map(f32_bits)).collect(),
                f32_bits(*depth),
                f32_bits(*bevel),
                *bevel_segments,
            ),
            Self::Terrain {
                size,
                divisions,
                height,
                seed,
                octaves,
            } => ShapeKey::Terrain(
                f32_bits(*size),
                *divisions,
                f32_bits(*height),
                *seed,
                *octaves,
            ),
            Self::Csg {
                op,
                a,
                b,
                resolution,
            } => ShapeKey::Csg(*op, Box::new(a.key()), Box::new(b.key()), *resolution),
            Self::Text3d {
                text,
                height,
                depth,
                bevel,
            } => ShapeKey::Text3d(
                text.clone(),
                f32_bits(*height),
                f32_bits(*depth),
                f32_bits(*bevel),
            ),
            Self::Decal {
                target,
                center,
                normal,
                up,
                size,
                offset,
            } => ShapeKey::Decal(
                target.clone(),
                center.map(f32_bits),
                normal.map(f32_bits),
                up.map(f32_bits),
                size.map(f32_bits),
                f32_bits(*offset),
            ),
            _ => unreachable!(),
        }
    }
}

#[derive(Clone, PartialEq, Eq, Hash)]
enum ShapeKey {
    Box([u32; 3]),
    Plane(u32, u32),
    Grid(u32, u32),
    Ring(u32, u32, u32),
    Sphere(u32, u32, u32),
    Cylinder(u32, u32, u32, u32),
    Cone(u32, u32, u32),
    Capsule(u32, u32, u32),
    Torus(u32, u32, u32, u32),
    Octahedron(u32),
    Icosahedron(u32),
    RoundedBox([u32; 3], u32, u32),
    TorusKnot(u32, u32, u32, u32, u32, u32),
    Tube(Vec<[u32; 3]>, u32, u32, u32, bool),
    Lathe(Vec<[u32; 2]>, u32),
    Extrude(Vec<[u32; 2]>, u32, u32, u32),
    Terrain(u32, u32, u32, u64, u32),
    Csg(CsgOp, Box<Self>, Box<Self>, u32),
    Text3d(String, u32, u32, u32),
    Decal(String, [u32; 3], [u32; 3], [u32; 3], [u32; 3], u32),
}

/// Declarative mesh modifier applied sequentially when building an entity mesh.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "op", rename_all = "snake_case", deny_unknown_fields)]
pub enum MeshModifier {
    Subdivide {
        #[serde(default = "default_subdivide_levels")]
        levels: u32,
    },
    Simplify {
        #[serde(default = "default_simplify_ratio")]
        ratio: f32,
    },
    Smooth {
        #[serde(default = "default_smooth_iterations")]
        iterations: u32,
        #[serde(default = "default_smooth_lambda")]
        lambda: f32,
    },
}

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
enum ModifierKey {
    Subdivide(u32),
    Simplify(u32),
    Smooth(u32, u32),
}

impl MeshModifier {
    fn validate(self, path: &str) -> Result<(), StageError> {
        match self {
            Self::Subdivide { levels } => validate_subdivide_levels(levels, path),
            Self::Simplify { ratio } => validate_simplify_ratio(ratio, path),
            Self::Smooth { iterations, lambda } => validate_smooth_params(iterations, lambda, path),
        }
    }

    fn apply(self, geom: &Geometry, path: &str) -> Result<Geometry, StageError> {
        self.validate(path)?;
        let res = match self {
            Self::Subdivide { levels } => subdivide_mesh(geom, levels),
            Self::Simplify { ratio } => simplify_mesh(geom, ratio),
            Self::Smooth { iterations, lambda } => smooth_mesh(geom, iterations, lambda),
        };
        res.map_err(|err| {
            StageError::new(
                "MESH_OP_FAILED",
                path,
                err.to_string(),
                "ensure the entity geometry is valid and modifier parameters are within bounds",
            )
        })
    }

    fn key(self) -> ModifierKey {
        match self {
            Self::Subdivide { levels } => ModifierKey::Subdivide(levels),
            Self::Simplify { ratio } => ModifierKey::Simplify(f32_bits(ratio)),
            Self::Smooth { iterations, lambda } => {
                ModifierKey::Smooth(iterations, f32_bits(lambda))
            }
        }
    }
}

fn validate_csg_resolution(resolution: u32, path: &str) -> Result<(), StageError> {
    if (16..=96).contains(&resolution) {
        Ok(())
    } else {
        Err(StageError::new(
            "INVALID_DIMENSION",
            path,
            format!("CSG resolution must be in 16..=96, got {resolution}"),
            "set CSG resolution between 16 and 96 (default 36)",
        ))
    }
}

fn validate_text_3d(
    text: &str,
    height: f32,
    depth: f32,
    bevel: f32,
    path: &str,
) -> Result<(), StageError> {
    if text.trim().is_empty() {
        return Err(StageError::new(
            "INVALID_DIMENSION",
            format!("{path}.text"),
            "text3d text must contain at least one visible glyph",
            "provide non-empty ASCII text such as \"KOMYO\"",
        ));
    }
    require_positive(height, &format!("{path}.height"), "text3d height", "1.0")?;
    require_positive(depth, &format!("{path}.depth"), "text3d depth", "0.2")?;
    require_non_negative(bevel, &format!("{path}.bevel"), "text3d bevel", "0.02")?;
    generate_text_3d(text, height, depth, bevel).map_err(|err| {
        StageError::new(
            "INVALID_DIMENSION",
            path,
            err.to_string(),
            "use supported ASCII characters (A-Z, 0-9, punctuation) and finite positive height/depth",
        )
    })?;
    Ok(())
}

fn validate_decal(
    target: &str,
    center: [f32; 3],
    normal: [f32; 3],
    up: [f32; 3],
    size: [f32; 3],
    offset: f32,
    path: &str,
) -> Result<(), StageError> {
    if target.trim().is_empty() {
        return Err(StageError::new(
            "INVALID_ID",
            format!("{path}.target"),
            "decal target entity id must be non-empty",
            "pass the id of an existing target entity",
        ));
    }
    if !Vec3::from_array(center).is_finite() {
        return Err(StageError::new(
            "INVALID_DIMENSION",
            format!("{path}.center"),
            format!("decal center must be finite, got {center:?}"),
            "provide finite [x, y, z] coordinates",
        ));
    }
    let n = Vec3::from_array(normal);
    if !(n.is_finite() && n.length_squared() > 1e-12) {
        return Err(StageError::new(
            "INVALID_DIMENSION",
            format!("{path}.normal"),
            format!("decal normal must be finite and non-zero, got {normal:?}"),
            "provide a non-zero normal such as [0.0, 0.0, 1.0]",
        ));
    }
    let u = Vec3::from_array(up);
    if !(u.is_finite() && u.length_squared() > 1e-12) {
        return Err(StageError::new(
            "INVALID_DIMENSION",
            format!("{path}.up"),
            format!("decal up must be finite and non-zero, got {up:?}"),
            "provide a non-zero up vector such as [0.0, 1.0, 0.0]",
        ));
    }
    if !size.into_iter().all(|v| v.is_finite() && v > 0.0) {
        return Err(StageError::new(
            "INVALID_DIMENSION",
            format!("{path}.size"),
            format!("decal size components must be finite and positive, got {size:?}"),
            "provide positive [width, height, depth] values such as [1.0, 1.0, 0.5]",
        ));
    }
    if !offset.is_finite() {
        return Err(StageError::new(
            "INVALID_DIMENSION",
            format!("{path}.offset"),
            format!("decal offset must be finite, got {offset}"),
            "provide a small finite surface offset such as 0.005",
        ));
    }
    Ok(())
}

/// Compute an orthonormal `(right, up)` tangent basis for a rectangular area light emitting
/// along `dir`, preserving explicit `right`/`up` overrides when supplied.
#[must_use]
pub fn area_light_basis(
    dir: [f32; 3],
    right: Option<[f32; 3]>,
    up: Option<[f32; 3]>,
) -> ([f32; 3], [f32; 3]) {
    if let (Some(r), Some(u)) = (right, up) {
        return (r, u);
    }
    let d_vec = Vec3::from_array(dir);
    let fwd = if d_vec.is_finite() && d_vec.length_squared() > 1e-12 {
        d_vec.normalize()
    } else {
        Vec3::NEG_Y
    };
    let ref_up = if fwd.y.abs() > 0.99 {
        if fwd.y < 0.0 { Vec3::NEG_Z } else { Vec3::Z }
    } else {
        Vec3::Y
    };
    match (right, up) {
        (Some(r_raw), None) => {
            let r_v = Vec3::from_array(r_raw);
            let r = if r_v.is_finite() && r_v.length_squared() > 1e-12 {
                r_v.normalize()
            } else {
                fwd.cross(ref_up).normalize()
            };
            let u = r.cross(fwd);
            let u_norm = if u.length_squared() > 1e-12 {
                u.normalize()
            } else {
                ref_up
            };
            (r.to_array(), u_norm.to_array())
        }
        (None, Some(u_raw)) => {
            let u_v = Vec3::from_array(u_raw);
            let u_cand = if u_v.is_finite() && u_v.length_squared() > 1e-12 {
                u_v.normalize()
            } else {
                ref_up
            };
            let r_raw = fwd.cross(u_cand);
            let r = if r_raw.length_squared() > 1e-12 {
                r_raw.normalize()
            } else {
                fwd.cross(ref_up).normalize()
            };
            let u = r.cross(fwd).normalize();
            (r.to_array(), u.to_array())
        }
        _ => {
            let r = fwd.cross(ref_up).normalize();
            let u = r.cross(fwd).normalize();
            (r.to_array(), u.to_array())
        }
    }
}

fn validate_custom_shader_graph(slot: u32, graph: &KslGraph, path: &str) -> Result<(), StageError> {
    if slot >= MAX_CUSTOM_SHADERS {
        return Err(StageError::new(
            "INVALID_SHADER",
            path,
            format!("custom shader slot must be in 0..{MAX_CUSTOM_SHADERS}, got {slot}"),
            "choose a custom shader slot between 0 and 15",
        ));
    }
    if graph.kind != KslKind::Material {
        return Err(StageError::new(
            "INVALID_SHADER",
            path,
            format!(
                "custom shader slot {slot} requires a material KSL graph, got {:?}",
                graph.kind
            ),
            "use KslKind::Material for surface shaders or Stage::set_post_shader for post graphs",
        ));
    }
    graph.validate().map_err(|err| {
        StageError::new(
            "INVALID_SHADER",
            format!("{path}.{}", err.code),
            err.message,
            err.hint,
        )
    })?;
    Ok(())
}

fn validate_post_shader_graph(graph: &KslGraph, path: &str) -> Result<(), StageError> {
    if graph.kind != KslKind::Post {
        return Err(StageError::new(
            "INVALID_SHADER",
            path,
            format!(
                "post_shader requires a post-process KSL graph, got {:?}",
                graph.kind
            ),
            "set graph.kind = KslKind::Post (e.g. ksl::preset_graph(\"retro_crt\"))",
        ));
    }
    graph.validate().map_err(|err| {
        StageError::new(
            "INVALID_SHADER",
            format!("{path}.{}", err.code),
            err.message,
            err.hint,
        )
    })?;
    Ok(())
}

fn validate_subdivide_levels(levels: u32, path: &str) -> Result<(), StageError> {
    if (1..=3).contains(&levels) {
        Ok(())
    } else {
        Err(StageError::new(
            "INVALID_ARGUMENT",
            path,
            format!("subdivide levels must be in 1..=3, got {levels}"),
            "set subdivide levels to 1, 2, or 3",
        ))
    }
}

fn validate_simplify_ratio(ratio: f32, path: &str) -> Result<(), StageError> {
    if ratio.is_finite() && (0.05..=1.0).contains(&ratio) {
        Ok(())
    } else {
        Err(StageError::new(
            "INVALID_ARGUMENT",
            path,
            format!("simplify ratio must be in [0.05, 1.0], got {ratio}"),
            "set simplify ratio between 0.05 and 1.0, e.g. 0.5",
        ))
    }
}

fn validate_smooth_params(iterations: u32, lambda: f32, path: &str) -> Result<(), StageError> {
    if !(1..=20).contains(&iterations) {
        return Err(StageError::new(
            "INVALID_ARGUMENT",
            format!("{path}.iterations"),
            format!("smooth iterations must be in 1..=20, got {iterations}"),
            "set smooth iterations between 1 and 20, e.g. 3",
        ));
    }
    if !(lambda.is_finite() && (0.05..=0.7).contains(&lambda)) {
        return Err(StageError::new(
            "INVALID_ARGUMENT",
            format!("{path}.lambda"),
            format!("smooth lambda must be in [0.05, 0.7], got {lambda}"),
            "set smooth lambda between 0.05 and 0.7, e.g. 0.4",
        ));
    }
    Ok(())
}

fn f32_bits(v: f32) -> u32 {
    (v + 0.0).to_bits()
}

fn validate_torus(
    major_radius: f32,
    minor_radius: f32,
    major_segments: u32,
    minor_segments: u32,
    path: &str,
) -> Result<(), StageError> {
    validate_ordered_radii(
        minor_radius,
        major_radius,
        major_segments,
        path,
        "torus",
        "minor_radius",
        "major_radius",
    )?;
    require_min_div(
        minor_segments,
        3,
        &format!("{path}.minor_segments"),
        "torus minor_segments",
    )
}

fn validate_lathe(points: &[[f32; 2]], segments: u32, path: &str) -> Result<(), StageError> {
    require_min_div(segments, 3, &format!("{path}.segments"), "lathe segments")?;
    lathe_mesh(points, 3).map_err(|msg| {
        StageError::new(
            "INVALID_DIMENSION",
            format!("{path}.points"),
            msg,
            "provide >= 2 finite [radius, y] points with radius >= 0 and at least one radius > 0",
        )
    })?;
    Ok(())
}

fn validate_extrude(
    points: &[[f32; 2]],
    depth: f32,
    bevel: f32,
    path: &str,
) -> Result<(), StageError> {
    require_positive(depth, &format!("{path}.depth"), "extrude depth", "0.4")?;
    require_non_negative(bevel, &format!("{path}.bevel"), "extrude bevel", "0.05")?;
    extrude_polygon_mesh(points, depth, 0.0, 0).map_err(|msg| {
        StageError::new(
            "INVALID_DIMENSION",
            format!("{path}.points"),
            msg,
            "provide >= 3 finite 2D [x, y] vertices forming a simple non-self-intersecting polygon",
        )
    })?;
    Ok(())
}

fn validate_terrain(
    size: f32,
    divisions: u32,
    height: f32,
    octaves: u32,
    path: &str,
) -> Result<(), StageError> {
    require_positive(size, &format!("{path}.size"), "terrain size", "20.0")?;
    require_min_div(
        divisions,
        1,
        &format!("{path}.divisions"),
        "terrain divisions",
    )?;
    require_non_negative(height, &format!("{path}.height"), "terrain height", "3.0")?;
    require_min_div(octaves, 1, &format!("{path}.octaves"), "terrain octaves")
}

fn validate_torus_knot(
    p: u32,
    q: u32,
    radius: f32,
    tube: f32,
    tubular_segments: u32,
    radial_segments: u32,
    path: &str,
) -> Result<(), StageError> {
    require_min_div(p, 1, &format!("{path}.p"), "torus_knot p")?;
    require_min_div(q, 1, &format!("{path}.q"), "torus_knot q")?;
    require_positive(
        radius,
        &format!("{path}.radius"),
        "torus_knot radius",
        "0.8",
    )?;
    require_positive(tube, &format!("{path}.tube"), "torus_knot tube", "0.2")?;
    require_min_div(
        tubular_segments,
        8,
        &format!("{path}.tubular_segments"),
        "torus_knot tubular_segments",
    )?;
    require_min_div(
        radial_segments,
        3,
        &format!("{path}.radial_segments"),
        "torus_knot radial_segments",
    )
}

fn validate_tube(
    points: &[[f32; 3]],
    radius: f32,
    tubular_segments: u32,
    radial_segments: u32,
    closed: bool,
    path: &str,
) -> Result<(), StageError> {
    require_positive(radius, &format!("{path}.radius"), "tube radius", "0.1")?;
    require_min_div(
        tubular_segments,
        if closed { 3 } else { 2 },
        &format!("{path}.tubular_segments"),
        "tube tubular_segments",
    )?;
    require_min_div(
        radial_segments,
        3,
        &format!("{path}.radial_segments"),
        "tube radial_segments",
    )?;
    let pts: Vec<Vec3> = points.iter().copied().map(Vec3::from_array).collect();
    CatmullRom3::new(pts, closed).map_err(|msg| {
        StageError::new(
            "INVALID_DIMENSION",
            format!("{path}.points"),
            msg,
            "provide at least 2 distinct finite 3D points (3 for closed=true)",
        )
    })?;
    Ok(())
}

fn validate_box_size(size: [f32; 3], path: &str) -> Result<(), StageError> {
    if size.into_iter().all(|v| v.is_finite() && v > 0.0) {
        Ok(())
    } else {
        Err(StageError::new(
            "INVALID_DIMENSION",
            format!("{path}.size"),
            format!("box size must have finite positive components, got {size:?}"),
            "provide three positive numbers [width, height, depth] such as [1.0, 1.0, 1.0]",
        ))
    }
}

fn validate_cylinder(
    radius_top: f32,
    radius_bottom: f32,
    height: f32,
    segments: u32,
    path: &str,
) -> Result<(), StageError> {
    let valid_radii = radius_top.is_finite()
        && radius_bottom.is_finite()
        && radius_top >= 0.0
        && radius_bottom >= 0.0
        && (radius_top > 0.0 || radius_bottom > 0.0);
    if !valid_radii {
        return Err(StageError::new(
            "INVALID_DIMENSION",
            path,
            format!(
                "cylinder radii must be finite non-negative with at least one positive, got top={radius_top}, bottom={radius_bottom}"
            ),
            "set radius_top >= 0, radius_bottom >= 0 with at least one > 0",
        ));
    }
    require_positive(height, &format!("{path}.height"), "cylinder height", "1.0")?;
    require_min_div(
        segments,
        3,
        &format!("{path}.segments"),
        "cylinder segments",
    )
}

fn validate_ordered_radii(
    small: f32,
    large: f32,
    segments: u32,
    path: &str,
    kind: &str,
    small_name: &str,
    large_name: &str,
) -> Result<(), StageError> {
    if !(small.is_finite() && small > 0.0 && large.is_finite() && large > small) {
        return Err(StageError::new(
            "INVALID_DIMENSION",
            path,
            format!("{kind} requires 0 < {small_name} ({small}) < {large_name} ({large})"),
            format!("set {large_name} > {small_name} > 0"),
        ));
    }
    require_min_div(
        segments,
        3,
        &format!("{path}.segments"),
        &format!("{kind} segments"),
    )
}

fn require_positive(value: f32, path: &str, label: &str, example: &str) -> Result<(), StageError> {
    if value.is_finite() && value > 0.0 {
        Ok(())
    } else {
        Err(StageError::new(
            "INVALID_DIMENSION",
            path,
            format!("{label} must be finite and positive, got {value}"),
            format!("set {label} > 0.0, e.g. {example}"),
        ))
    }
}

fn require_non_negative(
    value: f32,
    path: &str,
    label: &str,
    example: &str,
) -> Result<(), StageError> {
    if value.is_finite() && value >= 0.0 {
        Ok(())
    } else {
        Err(StageError::new(
            "INVALID_DIMENSION",
            path,
            format!("{label} must be finite and non-negative, got {value}"),
            format!("set {label} >= 0.0, e.g. {example}"),
        ))
    }
}

fn require_min_div(value: u32, min: u32, path: &str, label: &str) -> Result<(), StageError> {
    if value >= min {
        Ok(())
    } else {
        Err(StageError::new(
            "INVALID_DIMENSION",
            path,
            format!("{label} must be >= {min}, got {value}"),
            format!("set {label} to at least {min}"),
        ))
    }
}

/// Uniform scalar or non-uniform 3-axis scale.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum ScaleSpec {
    Uniform(f32),
    Vec3([f32; 3]),
}

impl Default for ScaleSpec {
    fn default() -> Self {
        Self::Uniform(1.0)
    }
}

impl ScaleSpec {
    /// Convert to a 3D scale vector.
    #[must_use]
    pub const fn as_vec3(self) -> Vec3 {
        match self {
            Self::Uniform(s) => Vec3::splat(s),
            Self::Vec3([x, y, z]) => Vec3::new(x, y, z),
        }
    }
}

impl From<f32> for ScaleSpec {
    fn from(value: f32) -> Self {
        Self::Uniform(value)
    }
}

impl From<[f32; 3]> for ScaleSpec {
    fn from(value: [f32; 3]) -> Self {
        Self::Vec3(value)
    }
}

/// Linear RGB/RGBA color or `#rrggbb` / `#rrggbbaa` sRGB hex string.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum ColorSpec {
    Rgba([f32; 4]),
    Rgb([f32; 3]),
    Hex(String),
}

impl ColorSpec {
    fn to_linear_rgba(&self, path: &str) -> Result<[f32; 4], StageError> {
        match self {
            Self::Rgba(rgba) => {
                if !rgba.iter().all(|&c| c.is_finite() && c >= 0.0) {
                    return Err(StageError::new(
                        "INVALID_MATERIAL",
                        path,
                        format!(
                            "color RGBA must contain finite non-negative numbers, got {rgba:?}"
                        ),
                        "provide linear RGBA values >= 0.0, e.g. [0.8, 0.2, 0.1, 1.0]",
                    ));
                }
                Ok(*rgba)
            }
            Self::Rgb(rgb) => {
                if !rgb.iter().all(|&c| c.is_finite() && c >= 0.0) {
                    return Err(StageError::new(
                        "INVALID_MATERIAL",
                        path,
                        format!("color RGB must contain finite non-negative numbers, got {rgb:?}"),
                        "provide linear RGB values >= 0.0, e.g. [0.8, 0.2, 0.1]",
                    ));
                }
                Ok([rgb[0], rgb[1], rgb[2], 1.0])
            }
            Self::Hex(hex) => parse_hex_color(hex, path),
        }
    }
}

impl From<[f32; 3]> for ColorSpec {
    fn from(rgb: [f32; 3]) -> Self {
        Self::Rgb(rgb)
    }
}

impl From<[f32; 4]> for ColorSpec {
    fn from(rgba: [f32; 4]) -> Self {
        Self::Rgba(rgba)
    }
}

impl From<&str> for ColorSpec {
    fn from(hex: &str) -> Self {
        Self::Hex(hex.to_owned())
    }
}

fn srgb_to_linear(c: f32) -> f32 {
    if c <= 0.04045 {
        c / 12.92
    } else {
        ((c + 0.055) / 1.055).powf(2.4)
    }
}

fn parse_hex_color(raw: &str, path: &str) -> Result<[f32; 4], StageError> {
    let trimmed = raw.strip_prefix('#').unwrap_or(raw);
    let parse_byte = |slice: &str| {
        u8::from_str_radix(slice, 16).map_err(|_| {
            StageError::new(
                "INVALID_MATERIAL",
                path,
                format!("invalid hex color '{raw}'"),
                "use #rgb, #rrggbb, or #rrggbbaa hex syntax, e.g. \"#ff6633\"",
            )
        })
    };
    let (r, g, b, a) = match trimmed.len() {
        3 => {
            let expand = |ch: &str| -> Result<u8, StageError> {
                let n = parse_byte(ch)?;
                Ok(n * 17)
            };
            (
                expand(&trimmed[0..1])?,
                expand(&trimmed[1..2])?,
                expand(&trimmed[2..3])?,
                255_u8,
            )
        }
        6 => (
            parse_byte(&trimmed[0..2])?,
            parse_byte(&trimmed[2..4])?,
            parse_byte(&trimmed[4..6])?,
            255_u8,
        ),
        8 => (
            parse_byte(&trimmed[0..2])?,
            parse_byte(&trimmed[2..4])?,
            parse_byte(&trimmed[4..6])?,
            parse_byte(&trimmed[6..8])?,
        ),
        _ => {
            return Err(StageError::new(
                "INVALID_MATERIAL",
                path,
                format!("invalid hex color length in '{raw}'"),
                "use #rgb, #rrggbb, or #rrggbbaa hex syntax, e.g. \"#ff6633\"",
            ));
        }
    };
    Ok([
        srgb_to_linear(f32::from(r) / 255.0),
        srgb_to_linear(f32::from(g) / 255.0),
        srgb_to_linear(f32::from(b) / 255.0),
        f32::from(a) / 255.0,
    ])
}

/// Sheen intensity scalar (`0.0..=1.0`, expanded to `[s, s, s]`) or linear/hex RGB color.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum SheenSpec {
    Scalar(f32),
    Color(ColorSpec),
}

impl SheenSpec {
    fn to_linear_rgb(&self, path: &str) -> Result<[f32; 3], StageError> {
        match self {
            Self::Scalar(value) => {
                if value.is_finite() && (0.0..=1.0).contains(value) {
                    Ok([*value, *value, *value])
                } else {
                    Err(StageError::new(
                        "INVALID_MATERIAL",
                        path,
                        format!("sheen intensity must be in [0.0, 1.0], got {value}"),
                        "set sheen to a scalar in 0.0..=1.0 or a color such as \"#ff88aa\"",
                    ))
                }
            }
            Self::Color(color) => {
                let rgba = color.to_linear_rgba(path)?;
                Ok([rgba[0], rgba[1], rgba[2]])
            }
        }
    }
}

impl From<f32> for SheenSpec {
    fn from(value: f32) -> Self {
        Self::Scalar(value)
    }
}

impl From<[f32; 3]> for SheenSpec {
    fn from(rgb: [f32; 3]) -> Self {
        Self::Color(ColorSpec::Rgb(rgb))
    }
}

impl From<&str> for SheenSpec {
    fn from(hex: &str) -> Self {
        Self::Color(ColorSpec::Hex(hex.to_owned()))
    }
}

impl From<ColorSpec> for SheenSpec {
    fn from(color: ColorSpec) -> Self {
        Self::Color(color)
    }
}

/// Parse a stylized shading mode name into its canonical [`Material::stylized_mode`] constant.
#[must_use]
pub fn parse_stylized_mode(raw: &str) -> Option<u8> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "pbr" | "0" => Some(STYLIZED_PBR),
        "toon" | "cel" | "1" => Some(STYLIZED_TOON),
        "hologram" | "holo" | "2" => Some(STYLIZED_HOLOGRAM),
        "water" | "3" => Some(STYLIZED_WATER),
        "dissolve" | "4" => Some(STYLIZED_DISSOLVE),
        _ => None,
    }
}

/// Canonical string name for a [`Material::stylized_mode`] constant.
#[must_use]
pub const fn stylized_mode_name(mode: u8) -> &'static str {
    match mode {
        STYLIZED_TOON => "toon",
        STYLIZED_HOLOGRAM => "hologram",
        STYLIZED_WATER => "water",
        STYLIZED_DISSOLVE => "dissolve",
        _ => "pbr",
    }
}

/// Custom PBR material overrides, optionally layered over a named preset.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct CustomMaterialSpec {
    pub preset: Option<MaterialPreset>,
    pub name: Option<String>,
    pub color: Option<ColorSpec>,
    pub metallic: Option<f32>,
    pub roughness: Option<f32>,
    pub emissive: Option<[f32; 3]>,
    pub unlit: Option<bool>,
    pub blend: Option<bool>,
    pub double_sided: Option<bool>,
    pub clearcoat: Option<f32>,
    pub clearcoat_roughness: Option<f32>,
    #[serde(alias = "sheen_color")]
    pub sheen: Option<SheenSpec>,
    pub sheen_roughness: Option<f32>,
    pub transmission: Option<f32>,
    pub ior: Option<f32>,
    pub iridescence: Option<f32>,
    pub anisotropy: Option<f32>,
    pub anisotropy_rotation: Option<f32>,
    #[serde(alias = "specular")]
    pub specular_intensity: Option<f32>,
    pub specular_color: Option<ColorSpec>,
    pub thickness: Option<f32>,
    #[serde(alias = "attenuation")]
    pub attenuation_color: Option<ColorSpec>,
    #[serde(alias = "attenuation_dist")]
    pub attenuation_distance: Option<f32>,
    #[serde(alias = "style")]
    pub stylized_mode: Option<String>,
    #[serde(alias = "style_param")]
    pub stylized_param: Option<f32>,
    #[serde(alias = "time")]
    pub time_phase: Option<f32>,
    #[serde(alias = "tex")]
    pub texture: Option<String>,
    #[serde(alias = "tex_scale")]
    pub texture_scale: Option<f32>,
    #[serde(alias = "shader")]
    pub custom_shader: Option<u32>,
    #[serde(alias = "params")]
    pub custom_params: Option<[f32; 8]>,
}

/// Either a named preset string or a [`CustomMaterialSpec`] object.
#[allow(clippy::large_enum_variant)]
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum MaterialSpec {
    Preset(MaterialPreset),
    Named(String),
    Custom(CustomMaterialSpec),
}

impl Default for MaterialSpec {
    fn default() -> Self {
        Self::Preset(MaterialPreset::Clay)
    }
}

impl From<MaterialPreset> for MaterialSpec {
    fn from(preset: MaterialPreset) -> Self {
        Self::Preset(preset)
    }
}

impl From<CustomMaterialSpec> for MaterialSpec {
    fn from(custom: CustomMaterialSpec) -> Self {
        Self::Custom(custom)
    }
}

impl MaterialSpec {
    /// Reference any built-in or extended preset by name (e.g. `"brushed_titanium"`).
    #[must_use]
    pub fn named(name: impl Into<String>) -> Self {
        Self::Named(name.into())
    }

    /// Resolve and validate this specification into a concrete [`Material`].
    fn resolve(&self, path: &str) -> Result<Material, StageError> {
        match self {
            Self::Preset(preset) => Ok(preset.to_material()),
            Self::Named(name) => MaterialPreset::from_name(name).ok_or_else(|| {
                StageError::new(
                    "INVALID_MATERIAL",
                    path,
                    format!("unknown material preset '{name}'"),
                    "use matte, metal, gold, chrome, unlit, glass, emissive, clay, brushed_titanium, matte_clay, anodized_dark, obsidian, ceramic, neon_cyan, neon_amber, car_paint, velvet, crystal, or holographic",
                )
            }),
            Self::Custom(spec) => resolve_custom_material(spec, path),
        }
    }
}

fn require_material_range(
    value: f32,
    min: f32,
    max: f32,
    path: &str,
    field: &str,
    hint: &str,
) -> Result<(), StageError> {
    if value.is_finite() && (min..=max).contains(&value) {
        Ok(())
    } else {
        Err(StageError::new(
            "INVALID_MATERIAL",
            path,
            format!("{field} must be in [{min}, {max}], got {value}"),
            hint,
        ))
    }
}

fn resolve_procedural_texture_custom(
    spec: &CustomMaterialSpec,
    path: &str,
) -> Result<Option<(ProceduralTexture, f32)>, StageError> {
    if let Some(scale) = spec.texture_scale
        && !(scale.is_finite() && scale > 0.0)
    {
        return Err(StageError::new(
            "INVALID_MATERIAL",
            format!("{path}.texture_scale"),
            format!("texture_scale must be finite and positive, got {scale}"),
            "set texture_scale > 0.0, e.g. 2.0",
        ));
    }
    let Some(raw) = &spec.texture else {
        return Ok(None);
    };
    let kind = ProceduralTexture::from_name(raw).ok_or_else(|| {
        StageError::new(
            "INVALID_MATERIAL",
            format!("{path}.texture"),
            format!("unknown procedural texture '{raw}'"),
            "use one of: checker, brick, wood, marble, brushed_metal, carbon_fiber, hex_grid, concrete",
        )
    })?;
    Ok(Some((kind, spec.texture_scale.unwrap_or(1.0))))
}

fn resolve_procedural_texture(
    spec: &MaterialSpec,
    path: &str,
) -> Result<Option<(ProceduralTexture, f32)>, StageError> {
    match spec {
        MaterialSpec::Custom(custom) => resolve_procedural_texture_custom(custom, path),
        MaterialSpec::Preset(_) | MaterialSpec::Named(_) => Ok(None),
    }
}

fn resolve_custom_material(spec: &CustomMaterialSpec, path: &str) -> Result<Material, StageError> {
    let proc_tex = resolve_procedural_texture_custom(spec, path)?;
    let mut mat = spec
        .preset
        .map_or_else(Material::default, MaterialPreset::to_material);
    if proc_tex.is_some() && spec.preset.is_none() {
        mat.metallic = 1.0;
        mat.roughness = 1.0;
    }
    if let Some(name) = &spec.name {
        mat.name.clone_from(name);
    }
    if let Some(color) = &spec.color {
        mat.base_color = color.to_linear_rgba(&format!("{path}.color"))?;
    }
    if let Some(metallic) = spec.metallic {
        require_material_range(
            metallic,
            0.0,
            1.0,
            &format!("{path}.metallic"),
            "metallic",
            "set metallic between 0.0 (dielectric) and 1.0 (metal)",
        )?;
        mat.metallic = metallic;
    }
    if let Some(roughness) = spec.roughness {
        require_material_range(
            roughness,
            0.0,
            1.0,
            &format!("{path}.roughness"),
            "roughness",
            "set roughness between 0.0 (mirror) and 1.0 (diffuse)",
        )?;
        mat.roughness = roughness;
    }
    if let Some(emissive) = spec.emissive {
        if !emissive.into_iter().all(|c| c.is_finite() && c >= 0.0) {
            return Err(StageError::new(
                "INVALID_MATERIAL",
                format!("{path}.emissive"),
                format!("emissive RGB must contain finite non-negative values, got {emissive:?}"),
                "provide three non-negative linear floats, e.g. [1.0, 0.5, 0.1]",
            ));
        }
        mat.emissive = emissive;
    }
    if let Some(unlit) = spec.unlit {
        mat.unlit = unlit;
    }
    if let Some(blend) = spec.blend {
        mat.blend = blend;
    }
    if let Some(double_sided) = spec.double_sided {
        mat.double_sided = double_sided;
    }
    apply_physical_material_spec(&mut mat, spec, path)?;
    Ok(mat)
}

fn apply_physical_material_spec(
    mat: &mut Material,
    spec: &CustomMaterialSpec,
    path: &str,
) -> Result<(), StageError> {
    if let Some(clearcoat) = spec.clearcoat {
        require_material_range(
            clearcoat,
            0.0,
            1.0,
            &format!("{path}.clearcoat"),
            "clearcoat",
            "set clearcoat between 0.0 and 1.0",
        )?;
        mat.clearcoat = clearcoat;
    }
    if let Some(clearcoat_roughness) = spec.clearcoat_roughness {
        require_material_range(
            clearcoat_roughness,
            0.0,
            1.0,
            &format!("{path}.clearcoat_roughness"),
            "clearcoat_roughness",
            "set clearcoat_roughness between 0.04 and 1.0",
        )?;
        mat.clearcoat_roughness = clearcoat_roughness.max(0.04);
    }
    if let Some(sheen) = &spec.sheen {
        mat.sheen_color = sheen.to_linear_rgb(&format!("{path}.sheen"))?;
    }
    if let Some(sheen_roughness) = spec.sheen_roughness {
        require_material_range(
            sheen_roughness,
            0.0,
            1.0,
            &format!("{path}.sheen_roughness"),
            "sheen_roughness",
            "set sheen_roughness between 0.04 and 1.0",
        )?;
        mat.sheen_roughness = sheen_roughness.max(0.04);
    }
    if let Some(transmission) = spec.transmission {
        require_material_range(
            transmission,
            0.0,
            1.0,
            &format!("{path}.transmission"),
            "transmission",
            "set transmission between 0.0 (opaque) and 1.0 (fully transmissive)",
        )?;
        mat.transmission = transmission;
    }
    if let Some(ior) = spec.ior {
        require_material_range(
            ior,
            1.0,
            2.5,
            &format!("{path}.ior"),
            "ior",
            "set ior between 1.0 (air) and 2.5 (diamond), e.g. 1.5 for glass",
        )?;
        mat.ior = ior;
    }
    if let Some(iridescence) = spec.iridescence {
        require_material_range(
            iridescence,
            0.0,
            1.0,
            &format!("{path}.iridescence"),
            "iridescence",
            "set iridescence between 0.0 and 1.0",
        )?;
        mat.iridescence = iridescence;
    }
    apply_pbr_next_and_stylized_spec(mat, spec, path)
}

fn apply_pbr_next_and_stylized_spec(
    mat: &mut Material,
    spec: &CustomMaterialSpec,
    path: &str,
) -> Result<(), StageError> {
    if let Some(anisotropy) = spec.anisotropy {
        require_material_range(
            anisotropy,
            0.0,
            1.0,
            &format!("{path}.anisotropy"),
            "anisotropy",
            "set anisotropy between 0.0 and 1.0",
        )?;
        mat.anisotropy = anisotropy;
    }
    if let Some(aniso_rot) = spec.anisotropy_rotation {
        if !aniso_rot.is_finite() {
            return Err(StageError::new(
                "INVALID_MATERIAL",
                format!("{path}.anisotropy_rotation"),
                format!("anisotropy_rotation must be finite radians, got {aniso_rot}"),
                "pass a finite angle in radians, e.g. 0.0 or 1.57",
            ));
        }
        mat.anisotropy_rotation = aniso_rot;
    }
    if let Some(specular_intensity) = spec.specular_intensity {
        require_material_range(
            specular_intensity,
            0.0,
            2.0,
            &format!("{path}.specular_intensity"),
            "specular_intensity",
            "set specular_intensity between 0.0 and 2.0",
        )?;
        mat.specular_intensity = specular_intensity;
    }
    if let Some(spec_color) = &spec.specular_color {
        let rgba = spec_color.to_linear_rgba(&format!("{path}.specular_color"))?;
        mat.specular_color = [rgba[0], rgba[1], rgba[2]];
    }
    if let Some(thickness) = spec.thickness {
        if !(thickness.is_finite() && thickness >= 0.0) {
            return Err(StageError::new(
                "INVALID_MATERIAL",
                format!("{path}.thickness"),
                format!("thickness must be finite and >= 0.0, got {thickness}"),
                "set thickness >= 0.0, e.g. 0.5",
            ));
        }
        mat.thickness = thickness;
    }
    apply_volume_and_stylized_spec(mat, spec, path)
}

fn apply_volume_and_stylized_spec(
    mat: &mut Material,
    spec: &CustomMaterialSpec,
    path: &str,
) -> Result<(), StageError> {
    if let Some(att_color) = &spec.attenuation_color {
        let rgba = att_color.to_linear_rgba(&format!("{path}.attenuation_color"))?;
        let rgb = [rgba[0], rgba[1], rgba[2]];
        if !rgb.iter().all(|c| c.is_finite() && (0.0..=1.0).contains(c)) {
            return Err(StageError::new(
                "INVALID_MATERIAL",
                format!("{path}.attenuation_color"),
                format!("attenuation_color RGB must be in [0.0, 1.0], got {rgb:?}"),
                "use a hex color or linear RGB values in 0.0..=1.0",
            ));
        }
        mat.attenuation_color = rgb;
    }
    if let Some(att_dist) = spec.attenuation_distance {
        if !(att_dist.is_finite() && att_dist >= 0.0) {
            return Err(StageError::new(
                "INVALID_MATERIAL",
                format!("{path}.attenuation_distance"),
                format!("attenuation_distance must be finite and >= 0.0, got {att_dist}"),
                "set attenuation_distance >= 0.0 (0.0 disables volume attenuation)",
            ));
        }
        mat.attenuation_distance = att_dist;
    }
    if let Some(mode_str) = &spec.stylized_mode {
        let Some(mode) = parse_stylized_mode(mode_str) else {
            return Err(StageError::new(
                "INVALID_MATERIAL",
                format!("{path}.stylized_mode"),
                format!("unknown stylized_mode '{mode_str}'"),
                "use one of: \"pbr\", \"toon\", \"hologram\", \"water\", \"dissolve\"",
            ));
        };
        mat.stylized_mode = mode;
    }
    if let Some(param) = spec.stylized_param {
        if !param.is_finite() {
            return Err(StageError::new(
                "INVALID_MATERIAL",
                format!("{path}.stylized_param"),
                format!("stylized_param must be finite, got {param}"),
                "pass a finite float such as 0.5",
            ));
        }
        mat.stylized_param = param;
    }
    if let Some(phase) = spec.time_phase {
        if !phase.is_finite() {
            return Err(StageError::new(
                "INVALID_MATERIAL",
                format!("{path}.time_phase"),
                format!("time_phase must be finite, got {phase}"),
                "pass a finite float time offset such as 0.0",
            ));
        }
        mat.time_phase = phase;
    }
    if let Some(slot) = spec.custom_shader {
        if slot >= MAX_CUSTOM_SHADERS {
            return Err(StageError::new(
                "INVALID_MATERIAL",
                format!("{path}.custom_shader"),
                format!("custom_shader slot must be in 0..{MAX_CUSTOM_SHADERS}, got {slot}"),
                "assign a custom shader slot between 0 and 15",
            ));
        }
        mat.custom_shader = Some(slot);
    }
    if let Some(params) = spec.custom_params {
        if !params.iter().all(|v| v.is_finite()) {
            return Err(StageError::new(
                "INVALID_MATERIAL",
                format!("{path}.custom_params"),
                format!("custom_params must contain finite floats, got {params:?}"),
                "pass up to 8 finite float parameters",
            ));
        }
        mat.custom_params = params;
    }
    Ok(())
}

/// Declarative specification for a single stage entity.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct EntitySpec {
    pub id: String,
    pub shape: ShapeSpec,
    pub at: [f32; 3],
    /// `YXZ` Euler rotation in degrees (`[pitch_x, yaw_y, roll_z]`).
    pub rot_deg: [f32; 3],
    pub scale: ScaleSpec,
    pub look_at: Option<[f32; 3]>,
    pub material: MaterialSpec,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub modifiers: Vec<MeshModifier>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub parent: Option<String>,
    #[serde(default = "default_true", skip_serializing_if = "is_true")]
    pub visible: bool,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub lod_distances: Vec<(f32, f32)>,
}

impl Default for EntitySpec {
    fn default() -> Self {
        Self {
            id: String::new(),
            shape: ShapeSpec::default(),
            at: [0.0; 3],
            rot_deg: [0.0; 3],
            scale: ScaleSpec::default(),
            look_at: None,
            material: MaterialSpec::default(),
            modifiers: Vec::new(),
            parent: None,
            visible: true,
            lod_distances: Vec::new(),
        }
    }
}

impl EntitySpec {
    /// Start building an entity with a unique `id` and procedural `shape`.
    #[must_use]
    pub fn new(id: impl Into<String>, shape: ShapeSpec) -> Self {
        Self {
            id: id.into(),
            shape,
            ..Self::default()
        }
    }

    /// Place the entity at world coordinates `[x, y, z]`.
    #[must_use]
    pub const fn at(mut self, at: [f32; 3]) -> Self {
        self.at = at;
        self
    }

    /// Set `YXZ` Euler rotation in degrees `[pitch_x, yaw_y, roll_z]`.
    #[must_use]
    pub const fn rot_deg(mut self, rot_deg: [f32; 3]) -> Self {
        self.rot_deg = rot_deg;
        self
    }

    /// Set uniform or per-axis scale.
    #[must_use]
    pub fn scale(mut self, scale: impl Into<ScaleSpec>) -> Self {
        self.scale = scale.into();
        self
    }

    /// Aim the entity's local `+Z` axis toward world point `target`.
    #[must_use]
    pub const fn look_at(mut self, target: [f32; 3]) -> Self {
        self.look_at = Some(target);
        self
    }

    /// Set a material preset or custom PBR specification.
    #[must_use]
    pub fn material(mut self, material: impl Into<MaterialSpec>) -> Self {
        self.material = material.into();
        self
    }

    /// Append a declarative [`MeshModifier`] (subdivide, simplify, or smooth) to this entity.
    #[must_use]
    pub fn with_modifier(mut self, modifier: MeshModifier) -> Self {
        self.modifiers.push(modifier);
        self
    }

    /// Attach this entity as a child of `parent` for hierarchical world-transform propagation.
    #[must_use]
    pub fn parent(mut self, parent: impl Into<String>) -> Self {
        self.parent = Some(parent.into());
        self
    }

    /// Set whether this entity (and its descendants) is visible in compiled scenes.
    #[must_use]
    pub const fn visible(mut self, visible: bool) -> Self {
        self.visible = visible;
        self
    }

    /// Configure distance-driven `QEM` auto-`LOD` thresholds `[(distance, simplify_ratio)]`.
    #[must_use]
    pub fn lod_distances(mut self, levels: Vec<(f32, f32)>) -> Self {
        self.lod_distances = levels;
        self
    }
}

fn is_default_env(env: &EnvironmentConfig) -> bool {
    *env == EnvironmentConfig::default()
}

/// Complete declarative stage specification.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct SceneSpec {
    pub light: LightPreset,
    pub camera: CameraSpec,
    #[serde(default, skip_serializing_if = "is_default_env")]
    pub environment: EnvironmentConfig,
    #[serde(default, skip_serializing_if = "is_false")]
    pub hdr_studio: bool,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub custom_shaders: BTreeMap<u32, KslGraph>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub post_shader: Option<KslGraph>,
    pub entities: Vec<EntitySpec>,
}

/// Atomic mutation operation applied via [`Stage::apply_ops`].
#[allow(clippy::large_enum_variant)]
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "op", rename_all = "snake_case", deny_unknown_fields)]
pub enum StageOp {
    Spawn(EntitySpec),
    Move {
        id: String,
        at: [f32; 3],
    },
    RotateDeg {
        id: String,
        rot_deg: [f32; 3],
    },
    Scale {
        id: String,
        scale: ScaleSpec,
    },
    LookAt {
        id: String,
        target: [f32; 3],
    },
    SetMaterial {
        id: String,
        material: MaterialSpec,
    },
    SetLight {
        light: LightPreset,
    },
    SetEnvironment {
        environment: EnvironmentConfig,
    },
    AddLight {
        light: SceneLight,
    },
    ClearLights,
    SetCamera {
        camera: CameraSpec,
    },
    Focus {
        id: String,
        #[serde(default = "default_fill")]
        fill: f32,
        #[serde(default = "default_auto_yaw")]
        yaw_deg: f32,
        #[serde(default = "default_auto_pitch")]
        pitch_deg: f32,
    },
    Remove {
        id: String,
    },
    Parent {
        id: String,
        #[serde(default)]
        parent: Option<String>,
    },
    #[serde(alias = "set_visible")]
    Visible {
        id: String,
        visible: bool,
    },
    ClipPlanes {
        planes: Vec<[f32; 4]>,
    },
    HdrStudio {
        #[serde(default = "default_one")]
        intensity: f32,
        #[serde(default)]
        rotation: f32,
    },
    ShadowSize {
        size: u32,
    },
    AreaLight {
        #[serde(alias = "pos", alias = "at")]
        position: [f32; 3],
        #[serde(default = "default_area_dir", alias = "dir")]
        direction: [f32; 3],
        #[serde(default, alias = "area_right")]
        right: Option<[f32; 3]>,
        #[serde(default, alias = "area_up")]
        up: Option<[f32; 3]>,
        #[serde(default = "default_one", alias = "area_width")]
        width: f32,
        #[serde(default = "default_one", alias = "area_height")]
        height: f32,
        #[serde(default = "default_white_rgb")]
        color: [f32; 3],
        #[serde(default = "default_one")]
        intensity: f32,
    },
    ShadowCascades {
        #[serde(alias = "cascades")]
        count: u8,
    },
    PointShadow {
        #[serde(default)]
        index: Option<u32>,
    },
    Ssr {
        intensity: f32,
        #[serde(default)]
        max_steps: Option<u32>,
    },
    Oit {
        enabled: bool,
    },
    BloomMipLevels {
        #[serde(alias = "mips")]
        levels: u8,
    },
    SetCustomShader {
        slot: u32,
        graph: KslGraph,
    },
    ClearCustomShader {
        slot: u32,
    },
    SetPostShader {
        #[serde(default)]
        graph: Option<KslGraph>,
    },
}

/// World-space ray hit against a named entity in a [`Stage`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct StageRayHit {
    pub entity: String,
    pub instance: usize,
    pub geometry: usize,
    pub triangle: usize,
    pub distance: f32,
    pub point: [f32; 3],
    pub normal: [f32; 3],
    pub barycentric: [f32; 2],
    pub front_face: bool,
}

impl StageRayHit {
    fn from_ray_hit(
        hit: RayHit,
        entities: &[EntitySpec],
        instance_to_entity: &[usize],
    ) -> Option<Self> {
        let entity_idx = *instance_to_entity.get(hit.instance)?;
        let entity = entities.get(entity_idx)?.id.clone();
        Some(Self {
            entity,
            instance: hit.instance,
            geometry: hit.geometry,
            triangle: hit.triangle,
            distance: hit.distance,
            point: hit.point,
            normal: hit.normal,
            barycentric: hit.barycentric,
            front_face: hit.front_face,
        })
    }
}

/// Machine-readable error with exact field path and actionable fix hint.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct StageError {
    pub code: &'static str,
    pub path: String,
    pub message: String,
    pub hint: String,
}

impl StageError {
    /// Construct a structured stage error with machine-readable code, path, message, and hint.
    #[must_use]
    pub fn new(
        code: &'static str,
        path: impl Into<String>,
        message: impl Into<String>,
        hint: impl Into<String>,
    ) -> Self {
        Self {
            code,
            path: path.into(),
            message: message.into(),
            hint: hint.into(),
        }
    }
}

impl fmt::Display for StageError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "[{}] {}: {} (hint: {})",
            self.code, self.path, self.message, self.hint
        )
    }
}

impl std::error::Error for StageError {}

/// Severity level for spatial oracle [`Diagnostic`] entries.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Severity {
    Error,
    Warn,
    Info,
}

/// Actionable spatial health diagnostic produced by [`Stage::inspect`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct Diagnostic {
    pub code: &'static str,
    pub severity: Severity,
    pub entity: Option<String>,
    pub message: String,
    pub fix: String,
}

/// Per-entity world bounds and viewport projection report.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct EntityReport {
    pub id: String,
    pub world_min: [f32; 3],
    pub world_max: [f32; 3],
    pub center: [f32; 3],
    pub distance: f32,
    /// Clamped `[x0, y0, x1, y1]` in `[0..1]` viewport space (`y=0` at top), or `None` if offscreen.
    pub screen_box: Option<[f32; 4]>,
    /// Percentage (`0..100`) of viewport area covered by the visible screen box.
    pub coverage_pct: f32,
    pub in_view: bool,
    pub clipped: bool,
    pub behind_camera: bool,
    pub triangles: usize,
}

/// Full spatial oracle report returned by [`Stage::inspect`].
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct StageReport {
    pub viewport: [u32; 2],
    pub entity_count: usize,
    pub triangles: usize,
    pub materials: usize,
    pub bounds_min: [f32; 3],
    pub bounds_max: [f32; 3],
    pub camera_eye: [f32; 3],
    pub light_preset: LightPreset,
    pub entities: Vec<EntityReport>,
    pub diagnostics: Vec<Diagnostic>,
}

impl StageReport {
    /// Returns `true` if any diagnostic has [`Severity::Error`].
    #[must_use]
    pub fn has_errors(&self) -> bool {
        self.diagnostics
            .iter()
            .any(|diag| diag.severity == Severity::Error)
    }

    /// Returns `true` when there are no error or warning diagnostics.
    #[must_use]
    pub fn is_healthy(&self) -> bool {
        self.diagnostics
            .iter()
            .all(|diag| diag.severity == Severity::Info)
    }
}

/// Content-addressed revision metadata recorded by [`Stage::commit_rev`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct StageRevision {
    pub rev: String,
    pub parent: Option<String>,
    pub label: String,
    pub entities: usize,
}

#[derive(Clone, Debug)]
struct StageSnapshot {
    spec: SceneSpec,
    mesh_overrides: HashMap<String, Geometry>,
    lod_base_meshes: HashMap<String, Geometry>,
    lod_applied: HashSet<String>,
    hdr_env_data: Option<(Texture, TextureSampler)>,
    ibl_prefilter: Option<IblPrefilter>,
    lines: Vec<LineVertex>,
}

/// Declarative, transactionally validated 3D stage with built-in spatial oracle
/// and `<1ms` content-addressed revision snapshots.
#[derive(Clone, Debug, Default)]
pub struct Stage {
    spec: SceneSpec,
    mesh_overrides: HashMap<String, Geometry>,
    lod_base_meshes: HashMap<String, Geometry>,
    lod_applied: HashSet<String>,
    hdr_env_data: Option<(Texture, TextureSampler)>,
    ibl_prefilter: Option<IblPrefilter>,
    pub lines: Vec<LineVertex>,
    revs: Vec<StageRevision>,
    snapshots: HashMap<String, StageSnapshot>,
    head_rev: Option<String>,
}

impl PartialEq for Stage {
    fn eq(&self, other: &Self) -> bool {
        self.spec == other.spec
            && mesh_maps_eq(&self.mesh_overrides, &other.mesh_overrides)
            && hdr_env_eq(self.hdr_env_data.as_ref(), other.hdr_env_data.as_ref())
            && self.lines == other.lines
    }
}

fn hdr_env_eq(
    a: Option<&(Texture, TextureSampler)>,
    b: Option<&(Texture, TextureSampler)>,
) -> bool {
    match (a, b) {
        (None, None) => true,
        (Some((ta, sa)), Some((tb, sb))) => {
            sa == sb && ta.width == tb.width && ta.height == tb.height && ta.rgba == tb.rgba
        }
        _ => false,
    }
}

fn geometry_eq(a: &Geometry, b: &Geometry) -> bool {
    a.indices == b.indices
        && a.vertices.len() == b.vertices.len()
        && bytemuck::cast_slice::<Vertex, u8>(&a.vertices)
            == bytemuck::cast_slice::<Vertex, u8>(&b.vertices)
}

fn mesh_maps_eq(a: &HashMap<String, Geometry>, b: &HashMap<String, Geometry>) -> bool {
    a.len() == b.len()
        && a.iter()
            .all(|(k, v)| b.get(k).is_some_and(|other| geometry_eq(v, other)))
}

impl Stage {
    /// Create an empty stage with default studio lighting and auto-frame camera.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Build a validated stage from an in-memory [`SceneSpec`].
    ///
    /// # Errors
    /// Returns a structured [`StageError`] if any entity, transform, material, or camera is invalid.
    pub fn from_spec(mut spec: SceneSpec) -> Result<Self, StageError> {
        validate_spec(&spec)?;
        let (hdr_env_data, ibl_prefilter) = if spec.hdr_studio {
            spec.environment.hdr_env_texture = Some(0);
            let studio = generate_studio_hdr(128, 64);
            (
                Some(studio.to_rgbm_texture_with_sampler()),
                Some(studio.build_pmrem_atlas(128, 64, PMREM_MIPS)),
            )
        } else {
            (None, None)
        };
        let stage = Self {
            spec,
            hdr_env_data,
            ibl_prefilter,
            ..Self::default()
        };
        validate_decal_projections(&stage.spec.entities, &stage.mesh_overrides)?;
        Ok(stage)
    }

    /// Parse and validate a stage from a `JSON` [`SceneSpec`].
    ///
    /// # Errors
    /// Returns `INVALID_JSON` on syntax/schema errors or a validation [`StageError`].
    pub fn from_json(json: &str) -> Result<Self, StageError> {
        let spec: SceneSpec = serde_json::from_str(json).map_err(|err| {
            StageError::new(
                "INVALID_JSON",
                format!("line {}:{}", err.line(), err.column()),
                err.to_string(),
                "check JSON syntax and allowed SceneSpec fields (light, camera, environment, entities)",
            )
        })?;
        Self::from_spec(spec)
    }

    /// Replace the stage specification from `JSON`, clearing mesh overrides while keeping revision history.
    ///
    /// # Errors
    /// Leaves the stage untouched on invalid JSON or validation failure.
    pub fn replace_from_json(&mut self, json: &str) -> Result<(), StageError> {
        let parsed = Self::from_json(json)?;
        self.spec = parsed.spec;
        self.mesh_overrides.clear();
        self.lod_base_meshes.clear();
        self.lod_applied.clear();
        self.hdr_env_data = parsed.hdr_env_data;
        self.ibl_prefilter = parsed.ibl_prefilter;
        self.lines.clear();
        Ok(())
    }

    /// Serialize the stage back into pretty-printed `JSON`.
    ///
    /// # Errors
    /// Returns `INVALID_JSON` if serialization fails.
    pub fn to_json(&self) -> Result<String, StageError> {
        serde_json::to_string_pretty(&self.spec).map_err(|err| {
            StageError::new(
                "INVALID_JSON",
                "stage",
                err.to_string(),
                "ensure all numeric fields in the stage are finite",
            )
        })
    }

    /// Read-only view of the underlying [`SceneSpec`].
    #[must_use]
    pub const fn spec(&self) -> &SceneSpec {
        &self.spec
    }

    /// Look up an entity specification by its unique id.
    #[must_use]
    pub fn entity(&self, id: &str) -> Option<&EntitySpec> {
        self.spec.entities.iter().find(|e| e.id == id)
    }

    /// Return `true` if an entity with `id` exists on the stage.
    #[must_use]
    pub fn has_entity(&self, id: &str) -> bool {
        self.entity(id).is_some()
    }

    /// List all entity ids currently on the stage in insertion order.
    #[must_use]
    pub fn entity_ids(&self) -> Vec<&str> {
        self.spec.entities.iter().map(|e| e.id.as_str()).collect()
    }

    /// Current camera specification.
    #[must_use]
    pub const fn camera_state(&self) -> CameraSpec {
        self.spec.camera
    }

    /// Current lighting preset name (`"studio" | "sunset" | "moon" | "ink"`).
    #[must_use]
    pub const fn lighting_name(&self) -> &'static str {
        self.spec.light.as_str()
    }

    /// Set the lighting preset by name (`"studio" | "sunset" | "moon" | "ink"`).
    ///
    /// # Errors
    /// Returns `INVALID_LIGHT` if `name` is not a recognized preset.
    pub fn set_lighting_by_name(&mut self, name: &str) -> Result<&mut Self, StageError> {
        let preset = LightPreset::from_name(name).ok_or_else(|| {
            StageError::new(
                "INVALID_LIGHT",
                "light",
                format!("unknown lighting preset '{name}'"),
                "use one of: \"studio\", \"sunset\", \"moon\", \"ink\"",
            )
        })?;
        self.spec.light = preset;
        Ok(self)
    }

    /// Validate and append an entity to the stage.
    ///
    /// # Errors
    /// Fails atomically without mutating the stage if the id is empty/duplicate
    /// or any entity attribute is invalid.
    pub fn spawn(&mut self, entity: EntitySpec) -> Result<&mut Self, StageError> {
        self.apply_ops(&[StageOp::Spawn(entity)])?;
        Ok(self)
    }

    /// Validate and append an entity backed by an explicit custom [`Geometry`] mesh.
    ///
    /// # Errors
    /// Fails atomically if `entity` is invalid, `entity.id` already exists, or `mesh` is malformed.
    pub fn spawn_mesh(
        &mut self,
        entity: EntitySpec,
        mesh: Geometry,
    ) -> Result<&mut Self, StageError> {
        validate_geometry(&mesh, &format!("entity('{}').mesh", entity.id))?;
        let id = entity.id.clone();
        self.spawn(entity)?;
        self.mesh_overrides.insert(id, mesh);
        Ok(self)
    }

    /// Clone an existing entity (including any custom mesh override) under `new_id`.
    ///
    /// # Errors
    /// Returns `UNKNOWN_ENTITY` if `source_id` is missing or `DUPLICATE_ID`/`INVALID_ID` for `new_id`.
    pub fn clone_entity(
        &mut self,
        source_id: &str,
        new_id: impl Into<String>,
    ) -> Result<&mut Self, StageError> {
        let target_id = new_id.into();
        let Some(mut cloned) = self.entity(source_id).cloned() else {
            return Err(StageError::new(
                "UNKNOWN_ENTITY",
                "clone.source",
                format!("cannot clone unknown entity '{source_id}'"),
                available_ids_hint(&self.spec, source_id),
            ));
        };
        cloned.id.clone_from(&target_id);
        let mesh_copy = self.mesh_overrides.get(source_id).cloned();
        self.spawn(cloned)?;
        if let Some(mesh) = mesh_copy {
            self.mesh_overrides.insert(target_id, mesh);
        }
        Ok(self)
    }

    /// Remove an entity (and any custom mesh override) by id.
    ///
    /// # Errors
    /// Returns `UNKNOWN_ENTITY` if `id` does not exist.
    pub fn remove_entity(&mut self, id: &str) -> Result<(), StageError> {
        self.apply_ops(&[StageOp::Remove { id: id.to_owned() }])
    }

    /// Frame the camera cleanly around entity `id` at the requested viewport fill and angles.
    ///
    /// # Errors
    /// Returns `UNKNOWN_ENTITY` or `CAMERA_DEGENERATE` on invalid inputs.
    pub fn focus_entity(
        &mut self,
        id: &str,
        fill: f32,
        yaw_deg: f32,
        pitch_deg: f32,
    ) -> Result<&mut Self, StageError> {
        self.apply_ops(&[StageOp::Focus {
            id: id.to_owned(),
            fill,
            yaw_deg,
            pitch_deg,
        }])?;
        Ok(self)
    }

    /// Set the lighting preset.
    pub fn set_light(&mut self, light: LightPreset) -> &mut Self {
        self.spec.light = light;
        self
    }

    /// Borrow the active [`EnvironmentConfig`] (multi-lights, IBL, sky, fog, bloom, tonemap).
    #[must_use]
    pub const fn environment(&self) -> &EnvironmentConfig {
        &self.spec.environment
    }

    /// Validate and replace the stage's [`EnvironmentConfig`].
    ///
    /// # Errors
    /// Returns `INVALID_ENVIRONMENT` if any light, fog, sky, bloom, IBL, or tonemap field is invalid.
    pub fn set_environment(&mut self, env: EnvironmentConfig) -> Result<&mut Self, StageError> {
        validate_environment(&env, "environment")?;
        if env.hdr_env_texture.is_none() {
            self.hdr_env_data = None;
            self.ibl_prefilter = None;
            self.spec.hdr_studio = false;
        }
        self.spec.environment = env;
        Ok(self)
    }

    /// Validate and append a dynamic [`SceneLight`] to the stage environment, returning its index.
    ///
    /// # Errors
    /// Returns `INVALID_ENVIRONMENT` if the light is invalid or [`MAX_SCENE_LIGHTS`] is exceeded.
    pub fn add_light(&mut self, light: SceneLight) -> Result<usize, StageError> {
        light.validate().map_err(|err| {
            StageError::new(
                "INVALID_ENVIRONMENT",
                "environment.lights",
                err.to_string(),
                "ensure direction is non-zero, colors/intensity are >= 0, point/spot range > 0, area width/height > 0, and 0 <= inner_cone <= outer_cone <= pi/2",
            )
        })?;
        if self.spec.environment.lights.len() >= MAX_SCENE_LIGHTS {
            return Err(StageError::new(
                "INVALID_ENVIRONMENT",
                "environment.lights",
                format!("too many scene lights (max {MAX_SCENE_LIGHTS})"),
                format!(
                    "remove or clear lights before adding more than {MAX_SCENE_LIGHTS} dynamic lights"
                ),
            ));
        }
        let idx = self.spec.environment.lights.len();
        self.spec.environment.lights.push(light);
        Ok(idx)
    }

    /// Validate and append a rectangular area light (`LightKind::Area`), returning its light index.
    ///
    /// # Errors
    /// Returns `INVALID_ENVIRONMENT` if any vector/scalar is invalid or [`MAX_SCENE_LIGHTS`] is exceeded.
    #[allow(clippy::too_many_arguments)]
    pub fn add_area_light(
        &mut self,
        pos: [f32; 3],
        dir: [f32; 3],
        right: [f32; 3],
        up: [f32; 3],
        width: f32,
        height: f32,
        color: [f32; 3],
        intensity: f32,
    ) -> Result<usize, StageError> {
        self.add_light(SceneLight::rect_area(
            pos, dir, right, up, width, height, color, intensity,
        ))
    }

    /// Clear all dynamic lights from the stage environment.
    pub fn clear_lights(&mut self) -> &mut Self {
        self.spec.environment.lights.clear();
        self
    }

    /// Configure the procedural sky mode and optional solid/tint color.
    ///
    /// # Errors
    /// Returns `INVALID_ENVIRONMENT` if `color` contains negative or non-finite values.
    pub fn set_sky(
        &mut self,
        mode: SkyMode,
        color: Option<[f32; 3]>,
    ) -> Result<&mut Self, StageError> {
        let mut env = self.spec.environment.clone();
        env.sky_mode = mode;
        if let Some(c) = color {
            env.sky_color = c;
        }
        self.set_environment(env)
    }

    /// Configure atmospheric distance and height fog parameters.
    ///
    /// # Errors
    /// Returns `INVALID_ENVIRONMENT` if any fog parameter is negative, non-finite, or `far <= near` for linear fog.
    pub fn set_fog(
        &mut self,
        mode: FogMode,
        color: Option<[f32; 3]>,
        near: Option<f32>,
        far: Option<f32>,
        density: Option<f32>,
        height_falloff: Option<f32>,
    ) -> Result<&mut Self, StageError> {
        let mut env = self.spec.environment.clone();
        env.fog_mode = mode;
        if let Some(c) = color {
            env.fog_color = c;
        }
        if let Some(n) = near {
            env.fog_near = n;
        }
        if let Some(f) = far {
            env.fog_far = f;
        }
        if let Some(d) = density {
            env.fog_density = d;
        }
        if let Some(hf) = height_falloff {
            env.fog_height_falloff = hf;
        }
        self.set_environment(env)
    }

    /// Configure Dual-Kawase HDR bloom intensity, threshold, and spread radius.
    ///
    /// # Errors
    /// Returns `INVALID_ENVIRONMENT` if any bloom parameter is negative or non-finite.
    pub fn set_bloom(
        &mut self,
        intensity: f32,
        threshold: f32,
        radius: f32,
    ) -> Result<&mut Self, StageError> {
        let mut env = self.spec.environment.clone();
        env.bloom_intensity = intensity;
        env.bloom_threshold = threshold;
        env.bloom_radius = radius;
        self.set_environment(env)
    }

    /// Configure display tonemapping curve, exposure, vignette, and chromatic aberration.
    ///
    /// # Errors
    /// Returns `INVALID_ENVIRONMENT` if any scalar parameter is negative or non-finite.
    pub fn set_tonemap(
        &mut self,
        mode: TonemapMode,
        exposure: f32,
        vignette: f32,
        chromatic_aberration: f32,
    ) -> Result<&mut Self, StageError> {
        let mut env = self.spec.environment.clone();
        env.tonemap = mode;
        env.exposure = exposure;
        env.vignette = vignette;
        env.chromatic_aberration = chromatic_aberration;
        self.set_environment(env)
    }

    /// Configure analytic image-based lighting preset (`0..=3`) and intensity.
    ///
    /// # Errors
    /// Returns `INVALID_ENVIRONMENT` if `preset > 3` or `intensity` is negative or non-finite.
    pub fn set_ibl(&mut self, preset: u8, intensity: f32) -> Result<&mut Self, StageError> {
        if preset > IBL_NIGHT {
            return Err(StageError::new(
                "INVALID_ENVIRONMENT",
                "environment.ibl_preset",
                format!("unknown IBL preset index {preset}"),
                "use 0 (studio), 1 (sky), 2 (sunset), or 3 (night)",
            ));
        }
        let mut env = self.spec.environment.clone();
        env.ibl_preset = preset;
        env.ibl_intensity = intensity;
        self.set_environment(env)
    }

    /// Configure real-time screen-space ambient occlusion intensity (`0.0..=2.0`) and radius (`0.05..=5.0`).
    ///
    /// # Errors
    /// Returns `INVALID_ENVIRONMENT` if `intensity` or `radius` is out of range or non-finite.
    pub fn set_ssao(&mut self, intensity: f32, radius: f32) -> Result<&mut Self, StageError> {
        let mut env = self.spec.environment.clone();
        env.ssao_intensity = intensity;
        env.ssao_radius = radius;
        self.set_environment(env)
    }

    /// Configure bokeh depth-of-field focus distance (`0.1..=500.0`), aperture (`0.0..=1.0`), and max blur (`0.0..=12.0`).
    ///
    /// # Errors
    /// Returns `INVALID_ENVIRONMENT` if any depth-of-field parameter is out of range or non-finite.
    pub fn set_dof(
        &mut self,
        focus: f32,
        aperture: f32,
        max_blur: f32,
    ) -> Result<&mut Self, StageError> {
        let mut env = self.spec.environment.clone();
        env.dof_focus = focus;
        env.dof_aperture = aperture;
        env.dof_max_blur = max_blur;
        self.set_environment(env)
    }

    /// Configure display color grading saturation (`0.0..=2.5`), contrast (`0.5..=2.0`), and temperature (`-1.0..=1.0`).
    ///
    /// # Errors
    /// Returns `INVALID_ENVIRONMENT` if any color-grading parameter is out of range or non-finite.
    pub fn set_color_grade(
        &mut self,
        saturation: f32,
        contrast: f32,
        temperature: f32,
    ) -> Result<&mut Self, StageError> {
        let mut env = self.spec.environment.clone();
        env.saturation = saturation;
        env.contrast = contrast;
        env.temperature = temperature;
        self.set_environment(env)
    }

    /// Enable or disable post-tonemap `FXAA` antialiasing.
    pub fn set_fxaa(&mut self, enabled: bool) -> &mut Self {
        self.spec.environment.fxaa = enabled;
        self
    }

    /// Configure Vogel-disk soft shadow radius (`0.0..=4.0`; `0.0` keeps legacy 4-tap PCF).
    ///
    /// # Errors
    /// Returns `INVALID_ENVIRONMENT` if `softness` is outside `0.0..=4.0` or non-finite.
    pub fn set_shadow_softness(&mut self, softness: f32) -> Result<&mut Self, StageError> {
        let mut env = self.spec.environment.clone();
        env.shadow_softness = softness;
        self.set_environment(env)
    }

    /// Attach `child_id` under `parent_id` for hierarchical world-transform propagation.
    ///
    /// # Errors
    /// Returns `UNKNOWN_ENTITY` if either entity is missing or `CYCLE_DETECTED` if parenting forms a cycle.
    pub fn parent(&mut self, child_id: &str, parent_id: &str) -> Result<&mut Self, StageError> {
        self.apply_ops(&[StageOp::Parent {
            id: child_id.to_owned(),
            parent: Some(parent_id.to_owned()),
        }])?;
        Ok(self)
    }

    /// Detach `child_id` from its parent entity, returning it to world root space.
    ///
    /// # Errors
    /// Returns `UNKNOWN_ENTITY` if `child_id` does not exist.
    pub fn unparent(&mut self, child_id: &str) -> Result<&mut Self, StageError> {
        self.apply_ops(&[StageOp::Parent {
            id: child_id.to_owned(),
            parent: None,
        }])?;
        Ok(self)
    }

    /// Toggle visibility of entity `id` (hiding an entity also hides all of its descendants).
    ///
    /// # Errors
    /// Returns `UNKNOWN_ENTITY` if `id` does not exist.
    pub fn set_visible(&mut self, id: &str, visible: bool) -> Result<&mut Self, StageError> {
        self.apply_ops(&[StageOp::Visible {
            id: id.to_owned(),
            visible,
        }])?;
        Ok(self)
    }

    /// Configure distance-driven `QEM` auto-`LOD` thresholds `[(distance, simplify_ratio)]` for entity `id`.
    ///
    /// # Errors
    /// Returns `UNKNOWN_ENTITY` if `id` is missing or `INVALID_ARGUMENT` if any distance or ratio is invalid.
    pub fn set_lod(
        &mut self,
        id: &str,
        mut levels: Vec<(f32, f32)>,
    ) -> Result<&mut Self, StageError> {
        validate_lod_levels(&levels, "set_lod.levels")?;
        levels.sort_by(|(a, _), (b, _)| a.total_cmp(b));
        let entity = find_entity_mut(&mut self.spec, id, "set_lod")?;
        entity.lod_distances = levels;
        Ok(self)
    }

    /// Evaluate distance-based `QEM` auto-`LOD` for every entity with configured `lod_distances`
    /// relative to the active stage camera, replacing or restoring entity meshes in place.
    ///
    /// # Errors
    /// Returns `CAMERA_DEGENERATE`, `CYCLE_DETECTED`, or `MESH_OP_FAILED` on invalid state.
    pub fn select_lod_for_camera(&mut self) -> Result<&mut Self, StageError> {
        if self.spec.entities.is_empty()
            || self
                .spec
                .entities
                .iter()
                .all(|e| e.lod_distances.is_empty())
        {
            return Ok(self);
        }
        let (_, eye) = self.view_projection(DEFAULT_PICK_ASPECT)?;
        let hier = resolve_hierarchy(&self.spec.entities)?;
        let mut updates: Vec<(String, Option<Geometry>, Option<Geometry>)> = Vec::new();
        for (idx, entity) in self.spec.entities.iter().enumerate() {
            if entity.lod_distances.is_empty() {
                continue;
            }
            let base_mesh = if let Some(saved) = self.lod_base_meshes.get(&entity.id) {
                saved.clone()
            } else if let Some(existing) = self.mesh_overrides.get(&entity.id) {
                existing.clone()
            } else {
                build_entity_geometry_for_stage(
                    &self.spec.entities,
                    &self.mesh_overrides,
                    &hier,
                    entity,
                    &format!("entities[{idx}]"),
                )?
            };
            let (wmin, wmax) = transformed_vertex_aabb(&base_mesh, hier.world_transforms[idx]);
            let center = (wmin + wmax) * 0.5;
            let dist = eye.distance(center);
            let chosen = entity
                .lod_distances
                .iter()
                .copied()
                .filter(|(threshold, _)| dist >= *threshold)
                .max_by(|(a, _), (b, _)| a.total_cmp(b));
            if let Some((_, ratio)) = chosen {
                let simplified = simplify_mesh(&base_mesh, ratio).map_err(|err| {
                    StageError::new(
                        "MESH_OP_FAILED",
                        format!("select_lod('{}')", entity.id),
                        err.to_string(),
                        "ensure entity mesh is valid and LOD ratio is in [0.05, 1.0]",
                    )
                })?;
                let save_base = if !self.lod_base_meshes.contains_key(&entity.id)
                    && self.mesh_overrides.contains_key(&entity.id)
                    && !self.lod_applied.contains(&entity.id)
                {
                    Some(base_mesh)
                } else {
                    None
                };
                updates.push((entity.id.clone(), Some(simplified), save_base));
            } else {
                updates.push((entity.id.clone(), None, None));
            }
        }
        for (id, lod_mesh, save_base) in updates {
            if let Some(base) = save_base {
                self.lod_base_meshes.insert(id.clone(), base);
            }
            if let Some(mesh) = lod_mesh {
                self.mesh_overrides.insert(id.clone(), mesh);
                self.lod_applied.insert(id);
            } else if self.lod_applied.remove(&id) {
                if let Some(base) = self.lod_base_meshes.remove(&id) {
                    self.mesh_overrides.insert(id, base);
                } else {
                    self.mesh_overrides.remove(&id);
                }
            }
        }
        Ok(self)
    }

    /// Decode a Radiance `RGBE` (`.hdr`) buffer, prefilter `SH9` + `GGX` `PMREM`,
    /// pack it as an `RGBM` environment texture, and mount it on the stage environment.
    ///
    /// # Errors
    /// Returns `INVALID_ENVIRONMENT` for invalid intensity/rotation or `INVALID_HDR` for malformed `.hdr` data.
    pub fn load_hdr_bytes(
        &mut self,
        bytes: &[u8],
        intensity: f32,
        rotation: f32,
    ) -> Result<&mut Self, StageError> {
        validate_hdr_params(intensity, rotation, "hdr")?;
        let img = decode_rgbe_hdr(bytes).map_err(|err| {
            StageError::new(
                "INVALID_HDR",
                "hdr",
                err.to_string(),
                "provide a valid Radiance RGBE (.hdr) file with FORMAT=32-bit_rle_rgbe",
            )
        })?;
        self.hdr_env_data = Some(img.to_rgbm_texture_with_sampler());
        self.ibl_prefilter = Some(img.build_pmrem_atlas(128, 64, PMREM_MIPS));
        self.spec.hdr_studio = false;
        self.spec.environment.hdr_env_texture = Some(0);
        self.spec.environment.hdr_env_intensity = intensity;
        self.spec.environment.hdr_env_rotation = rotation;
        Ok(self)
    }

    /// Decode an `OpenEXR` (`.exr`) environment buffer, prefilter `SH9` + `GGX` `PMREM`,
    /// pack it as an `RGBM` environment texture, and mount it on the stage environment.
    ///
    /// # Errors
    /// Returns `INVALID_ENVIRONMENT` for invalid intensity/rotation or `INVALID_HDR` for malformed `.exr` data.
    pub fn load_exr_bytes(
        &mut self,
        bytes: &[u8],
        intensity: f32,
        rotation: f32,
    ) -> Result<(), StageError> {
        validate_hdr_params(intensity, rotation, "exr")?;
        let img = decode_exr_hdr(bytes).map_err(|err| {
            StageError::new(
                "INVALID_HDR",
                "exr",
                err.to_string(),
                "provide a valid uncompressed or RLE scanline OpenEXR (.exr) environment image",
            )
        })?;
        self.hdr_env_data = Some(img.to_rgbm_texture_with_sampler());
        self.ibl_prefilter = Some(img.build_pmrem_atlas(128, 64, PMREM_MIPS));
        self.spec.hdr_studio = false;
        self.spec.environment.hdr_env_texture = Some(0);
        self.spec.environment.hdr_env_intensity = intensity;
        self.spec.environment.hdr_env_rotation = rotation;
        Ok(())
    }

    /// Generate and mount the built-in procedural studio `HDR` (`128x64`) environment panorama
    /// along with its prefiltered `SH9` + `GGX` `PMREM` atlas.
    ///
    /// # Errors
    /// Returns `INVALID_ENVIRONMENT` if `intensity` is outside `0.0..=10.0` or `rotation` is non-finite.
    pub fn set_studio_hdr(
        &mut self,
        intensity: f32,
        rotation: f32,
    ) -> Result<&mut Self, StageError> {
        validate_hdr_params(intensity, rotation, "hdr_studio")?;
        let studio = generate_studio_hdr(128, 64);
        self.hdr_env_data = Some(studio.to_rgbm_texture_with_sampler());
        self.ibl_prefilter = Some(studio.build_pmrem_atlas(128, 64, PMREM_MIPS));
        self.spec.hdr_studio = true;
        self.spec.environment.hdr_env_texture = Some(0);
        self.spec.environment.hdr_env_intensity = intensity;
        self.spec.environment.hdr_env_rotation = rotation;
        Ok(self)
    }

    /// Return the prefiltered `SH9` + `GGX` `PMREM` probe for the active `HDR`/`EXR` environment, if any.
    #[must_use]
    pub const fn ibl_prefilter(&self) -> Option<&IblPrefilter> {
        self.ibl_prefilter.as_ref()
    }

    /// Replace world-space clipping planes (up to [`MAX_CLIP_PLANES`] = `4`, each `[nx, ny, nz, d]`).
    ///
    /// # Errors
    /// Returns `INVALID_ENVIRONMENT` if more than 4 planes or any non-finite value is provided.
    pub fn set_clip_planes(&mut self, planes: Vec<[f32; 4]>) -> Result<&mut Self, StageError> {
        let mut env = self.spec.environment.clone();
        env.clip_planes = planes;
        self.set_environment(env)
    }

    /// Append one world-space clipping plane `[nx, ny, nz, d]` to the stage environment, returning its index.
    ///
    /// # Errors
    /// Returns `INVALID_ENVIRONMENT` if [`MAX_CLIP_PLANES`] is exceeded or plane values are non-finite.
    pub fn add_clip_plane(&mut self, plane: [f32; 4]) -> Result<usize, StageError> {
        if self.spec.environment.clip_planes.len() >= MAX_CLIP_PLANES {
            return Err(StageError::new(
                "INVALID_ENVIRONMENT",
                "environment.clip_planes",
                format!("too many clip planes (max {MAX_CLIP_PLANES})"),
                "call clear_clip_planes() or keep at most 4 clipping planes",
            ));
        }
        let mut env = self.spec.environment.clone();
        env.clip_planes.push(plane);
        let idx = env.clip_planes.len() - 1;
        self.set_environment(env)?;
        Ok(idx)
    }

    /// Remove all active world clipping planes.
    pub fn clear_clip_planes(&mut self) -> &mut Self {
        self.spec.environment.clip_planes.clear();
        self
    }

    /// Configure directional/spot shadow map resolution (`512`, `1024`, or `2048`).
    ///
    /// # Errors
    /// Returns `INVALID_ENVIRONMENT` if `size` is not `512`, `1024`, or `2048`.
    pub fn set_shadow_map_size(&mut self, size: u32) -> Result<&mut Self, StageError> {
        let mut env = self.spec.environment.clone();
        env.shadow_map_size = size;
        self.set_environment(env)
    }

    /// Select an optional [`SceneLight`] index (`0..128`) for perspective spot shadow casting.
    ///
    /// # Errors
    /// Returns `INVALID_ENVIRONMENT` if `index` is `>= 128`.
    pub fn set_spot_shadow(&mut self, index: Option<u8>) -> Result<&mut Self, StageError> {
        let mut env = self.spec.environment.clone();
        env.spot_shadow_index = index;
        self.set_environment(env)
    }

    /// Configure directional cascaded shadow map count (`1` or `3`).
    ///
    /// # Errors
    /// Returns `INVALID_ENVIRONMENT` if `count` is not `1` or `3`.
    pub fn set_shadow_cascades(&mut self, count: u8) -> Result<&mut Self, StageError> {
        let mut env = self.spec.environment.clone();
        env.shadow_cascades = count;
        self.set_environment(env)
    }

    /// Select an optional [`SceneLight`] index (`0..128`) for omnidirectional point-light shadow casting.
    ///
    /// # Errors
    /// Returns `INVALID_ENVIRONMENT` if `index` is `>= 128`.
    pub fn set_point_shadow(&mut self, index: Option<u32>) -> Result<&mut Self, StageError> {
        let mut env = self.spec.environment.clone();
        env.point_shadow_index = index;
        self.set_environment(env)
    }

    /// Configure screen-space reflections (`SSR`) intensity (`0.0..=1.0`) and optional raymarch step count (`4..=64`).
    ///
    /// # Errors
    /// Returns `INVALID_ENVIRONMENT` if `intensity` or `max_steps` is out of range or non-finite.
    pub fn set_ssr(
        &mut self,
        intensity: f32,
        max_steps: Option<u32>,
    ) -> Result<&mut Self, StageError> {
        let mut env = self.spec.environment.clone();
        env.ssr_intensity = intensity;
        if let Some(steps) = max_steps {
            env.ssr_max_steps = steps;
        }
        self.set_environment(env)
    }

    /// Enable or disable weighted blended order-independent transparency (`WBOIT`).
    pub fn set_oit(&mut self, enabled: bool) -> &mut Self {
        self.spec.environment.oit_enabled = enabled;
        self
    }

    /// Configure Dual-Kawase HDR bloom mip pyramid depth (`1..=5`).
    ///
    /// # Errors
    /// Returns `INVALID_ENVIRONMENT` if `levels` is outside `1..=5`.
    pub fn set_bloom_mip_levels(&mut self, levels: u8) -> Result<&mut Self, StageError> {
        let mut env = self.spec.environment.clone();
        env.bloom_mip_levels = levels;
        self.set_environment(env)
    }

    /// Validate and register a custom `KSL` material shader graph in `slot` (`0..16`).
    ///
    /// # Errors
    /// Returns `INVALID_SHADER` if `slot >= 16`, `graph.kind != KslKind::Material`, or KSL validation fails.
    pub fn set_custom_shader(&mut self, slot: u32, graph: KslGraph) -> Result<(), StageError> {
        validate_custom_shader_graph(slot, &graph, "custom_shaders")?;
        self.spec.custom_shaders.insert(slot, graph);
        Ok(())
    }

    /// Remove any custom `KSL` material shader registered in `slot`.
    pub fn clear_custom_shader(&mut self, slot: u32) -> &mut Self {
        self.spec.custom_shaders.remove(&slot);
        self
    }

    /// Register a validated `KSL` material graph in an existing identical slot or the lowest free slot (`0..16`).
    ///
    /// # Errors
    /// Returns `INVALID_SHADER` if validation fails or all 16 custom shader slots are occupied.
    pub fn register_custom_shader_auto(&mut self, graph: KslGraph) -> Result<u32, StageError> {
        validate_custom_shader_graph(0, &graph, "custom_shaders")?;
        for (&slot, existing) in &self.spec.custom_shaders {
            if *existing == graph {
                return Ok(slot);
            }
        }
        for slot in 0..MAX_CUSTOM_SHADERS {
            if let std::collections::btree_map::Entry::Vacant(entry) =
                self.spec.custom_shaders.entry(slot)
            {
                entry.insert(graph);
                return Ok(slot);
            }
        }
        Err(StageError::new(
            "INVALID_SHADER",
            "custom_shaders",
            format!("all {MAX_CUSTOM_SHADERS} custom shader slots are full"),
            "reuse an existing slot number or clear a custom shader slot before registering another",
        ))
    }

    /// Read-only view of registered custom `KSL` material shader graphs keyed by slot (`0..16`).
    #[must_use]
    pub const fn custom_shaders(&self) -> &BTreeMap<u32, KslGraph> {
        &self.spec.custom_shaders
    }

    /// Look up the custom `KSL` material graph bound to `slot`, if any.
    #[must_use]
    pub fn custom_shader(&self, slot: u32) -> Option<&KslGraph> {
        self.spec.custom_shaders.get(&slot)
    }

    /// Compile all registered custom `KSL` material graphs to dual-target `GLSL 300 es` + `WGSL`.
    ///
    /// # Errors
    /// Returns `INVALID_SHADER` if any stored graph fails KSL compilation.
    pub fn compiled_custom_shaders(
        &self,
    ) -> Result<BTreeMap<u32, CompiledKslMaterial>, StageError> {
        let mut out = BTreeMap::new();
        for (&slot, graph) in &self.spec.custom_shaders {
            let compiled = graph.compile_material().map_err(|err| {
                StageError::new(
                    "INVALID_SHADER",
                    format!("custom_shaders[{slot}].{}", err.code),
                    err.message,
                    err.hint,
                )
            })?;
            out.insert(slot, compiled);
        }
        Ok(out)
    }

    /// Validate and set (or clear when `None`) the stage's custom `KSL` post-process shader graph.
    ///
    /// # Errors
    /// Returns `INVALID_SHADER` if `graph.kind != KslKind::Post` or KSL validation fails.
    pub fn set_post_shader(&mut self, graph: Option<KslGraph>) -> Result<(), StageError> {
        if let Some(ref g) = graph {
            validate_post_shader_graph(g, "post_shader")?;
        }
        self.spec.post_shader = graph;
        Ok(())
    }

    /// Borrow the active custom `KSL` post-process shader graph, if any.
    #[must_use]
    pub const fn post_shader(&self) -> Option<&KslGraph> {
        self.spec.post_shader.as_ref()
    }

    /// Compile the active custom `KSL` post-process graph to `GLSL 300 es` + `WGSL`, if set.
    ///
    /// # Errors
    /// Returns `INVALID_SHADER` if KSL compilation fails.
    pub fn compiled_post_shader(&self) -> Result<Option<CompiledKslPost>, StageError> {
        self.spec
            .post_shader
            .as_ref()
            .map(|graph| {
                graph.compile_post().map_err(|err| {
                    StageError::new(
                        "INVALID_SHADER",
                        format!("post_shader.{}", err.code),
                        err.message,
                        err.hint,
                    )
                })
            })
            .transpose()
    }

    /// Load an `.obj`, `.stl`, `.ply`, or `.glb` asset buffer and spawn it on the stage under `id`.
    ///
    /// # Errors
    /// Returns `INVALID_ID`, `DUPLICATE_ID`, `INVALID_ARGUMENT`, or `LOAD_FAILED` on invalid input.
    pub fn load_asset_bytes(
        &mut self,
        id: &str,
        bytes: &[u8],
        format: &str,
    ) -> Result<(), StageError> {
        if id.trim().is_empty() {
            return Err(StageError::new(
                "INVALID_ID",
                "load_asset_bytes.id",
                "entity id must be non-empty",
                "provide a unique non-empty entity id such as \"model\"",
            ));
        }
        if self.has_entity(id) {
            return Err(StageError::new(
                "DUPLICATE_ID",
                "load_asset_bytes.id",
                format!("entity '{id}' already exists"),
                "choose a unique entity id or remove the existing entity first",
            ));
        }
        let fmt = format.trim().trim_start_matches('.').to_ascii_lowercase();
        let scene = match fmt.as_str() {
            "obj" | "stl" | "ply" => load_asset_by_format(bytes, &fmt),
            "glb" => crate::from_glb(bytes),
            _ => {
                return Err(StageError::new(
                    "INVALID_ARGUMENT",
                    "load_asset_bytes.format",
                    format!("unsupported 3D asset format '{format}'"),
                    "use one of: \"obj\", \"stl\", \"ply\", or \"glb\"",
                ));
            }
        }
        .map_err(|err| {
            StageError::new(
                "LOAD_FAILED",
                format!("load_asset_bytes('{id}')"),
                err.to_string(),
                "ensure the byte buffer is a valid OBJ, STL, PLY, or GLB mesh asset",
            )
        })?;
        let (merged, mat_spec) = merge_scene_to_stage_mesh(&scene, "load_asset_bytes")?;
        let mut entity = EntitySpec::new(id, ShapeSpec::cube(1.0));
        if let Some(m) = mat_spec {
            entity.material = m;
        }
        self.spawn_mesh(entity, merged)?;
        Ok(())
    }

    /// Project an oriented-bounding-box surface decal onto `target_id` and spawn it under `id`.
    ///
    /// # Errors
    /// Returns `INVALID_ID`, `DUPLICATE_ID`, `UNKNOWN_ENTITY`, `INVALID_DIMENSION`, or `MESH_OP_FAILED`.
    #[allow(clippy::too_many_arguments)]
    pub fn project_decal_entity(
        &mut self,
        id: &str,
        target_id: &str,
        center: [f32; 3],
        normal: [f32; 3],
        up: [f32; 3],
        size: [f32; 3],
        offset: f32,
    ) -> Result<&mut Self, StageError> {
        if id.trim().is_empty() {
            return Err(StageError::new(
                "INVALID_ID",
                "project_decal_entity.id",
                "decal entity id must be non-empty",
                "provide a unique non-empty entity id such as \"badge\"",
            ));
        }
        if id == target_id {
            return Err(StageError::new(
                "INVALID_ARGUMENT",
                "project_decal_entity.target",
                format!("decal entity '{id}' cannot target itself"),
                "choose a fresh entity id distinct from target_id",
            ));
        }
        if self.has_entity(id) {
            return Err(StageError::new(
                "DUPLICATE_ID",
                "project_decal_entity.id",
                format!("entity '{id}' already exists"),
                "choose a unique entity id for the projected decal",
            ));
        }
        validate_decal(
            target_id,
            center,
            normal,
            up,
            size,
            offset,
            "project_decal_entity",
        )?;
        let target_world = self.entity_world_mesh(target_id)?;
        let decal_geom = project_decal(
            &target_world,
            Vec3::from_array(center),
            Vec3::from_array(normal),
            Vec3::from_array(up),
            Vec3::from_array(size),
            offset,
        )
        .map_err(|err| {
            StageError::new(
                "MESH_OP_FAILED",
                format!("project_decal_entity('{id}')"),
                err.to_string(),
                "position the decal OBB so it overlaps front-facing triangles on target_id",
            )
        })?;
        let entity = EntitySpec::new(
            id,
            ShapeSpec::decal(target_id, center, normal, up, size, offset),
        );
        self.spawn_mesh(entity, decal_geom)
    }

    /// Spawn a watertight extruded 3D vector text entity (`ShapeSpec::Text3d`) grounded at `y = 0`.
    ///
    /// # Errors
    /// Returns `INVALID_ID`, `DUPLICATE_ID`, or `INVALID_DIMENSION` on invalid text or dimensions.
    pub fn spawn_text_3d(
        &mut self,
        id: &str,
        text: &str,
        height: f32,
        depth: f32,
        bevel: f32,
    ) -> Result<&mut Self, StageError> {
        self.spawn(EntitySpec::new(
            id,
            ShapeSpec::text_3d(text, height, depth, bevel),
        ))
    }

    /// Append raw [`LineVertex`] pairs to the stage debug line buffer.
    pub fn add_lines(&mut self, verts: &[LineVertex]) -> &mut Self {
        self.lines.extend_from_slice(verts);
        self
    }

    /// Append world-origin `RGB` `X`/`Y`/`Z` coordinate axes of length `size` to `self.lines`.
    pub fn add_axes(&mut self, size: f32) -> &mut Self {
        let len = if size.is_finite() && size > 0.0 {
            size
        } else {
            1.0
        };
        let origin = [0.0, 0.0, 0.0];
        self.lines.extend_from_slice(&[
            LineVertex {
                position: origin,
                color: [1.0, 0.0, 0.0, 1.0],
            },
            LineVertex {
                position: [len, 0.0, 0.0],
                color: [1.0, 0.0, 0.0, 1.0],
            },
            LineVertex {
                position: origin,
                color: [0.0, 1.0, 0.0, 1.0],
            },
            LineVertex {
                position: [0.0, len, 0.0],
                color: [0.0, 1.0, 0.0, 1.0],
            },
            LineVertex {
                position: origin,
                color: [0.0, 0.0, 1.0, 1.0],
            },
            LineVertex {
                position: [0.0, 0.0, len],
                color: [0.0, 0.0, 1.0, 1.0],
            },
        ]);
        self
    }

    /// Append a centered `XZ` ground reference grid of width `size` and `divisions` cells to `self.lines`.
    #[allow(clippy::cast_precision_loss)]
    pub fn add_grid_lines(&mut self, size: f32, divisions: u32) -> &mut Self {
        let extent = if size.is_finite() && size > 0.0 {
            size
        } else {
            10.0
        };
        let divs = divisions.clamp(1, 256);
        let half = extent * 0.5;
        let step = extent / (divs as f32);
        self.lines.reserve(((divs as usize) + 1) * 4);
        for i in 0..=divs {
            let offset = -half + (i as f32) * step;
            let color = if i.saturating_mul(2) == divs {
                [0.55, 0.55, 0.62, 1.0]
            } else {
                [0.32, 0.34, 0.38, 1.0]
            };
            self.lines.push(LineVertex {
                position: [-half, 0.0, offset],
                color,
            });
            self.lines.push(LineVertex {
                position: [half, 0.0, offset],
                color,
            });
            self.lines.push(LineVertex {
                position: [offset, 0.0, -half],
                color,
            });
            self.lines.push(LineVertex {
                position: [offset, 0.0, half],
                color,
            });
        }
        self
    }

    /// Clear all accumulated debug lines from `self.lines`.
    pub fn clear_lines(&mut self) -> &mut Self {
        self.lines.clear();
        self
    }

    /// Compute the composed hierarchical world transform matrix for entity `id`.
    ///
    /// # Errors
    /// Returns `UNKNOWN_ENTITY`, `CYCLE_DETECTED`, or `SINGULAR_TRANSFORM`.
    pub fn entity_world_transform(&self, id: &str) -> Result<Mat4, StageError> {
        let Some(pos) = self.spec.entities.iter().position(|e| e.id == id) else {
            return Err(StageError::new(
                "UNKNOWN_ENTITY",
                "entity_world_transform.id",
                format!("no entity found with id '{id}'"),
                available_ids_hint(&self.spec, id),
            ));
        };
        let hier = resolve_hierarchy(&self.spec.entities)?;
        Ok(hier.world_transforms[pos])
    }

    /// Cast a world-space ray against the stage using [`SceneBvh`] and return the closest entity hit.
    ///
    /// # Errors
    /// Returns `INVALID_RAY` if `origin` or `dir` is non-finite or `dir` has zero length.
    pub fn raycast(
        &self,
        origin: [f32; 3],
        dir: [f32; 3],
    ) -> Result<Option<StageRayHit>, StageError> {
        let (ray_origin, ray_dir) = validate_ray(origin, dir, "raycast")?;
        if self.spec.entities.is_empty() {
            return Ok(None);
        }
        let (scene, instance_map) = self.compile_scene_with_map()?;
        if scene.instances.is_empty() {
            return Ok(None);
        }
        let bvh = SceneBvh::build(&scene);
        Ok(bvh
            .raycast(&scene, ray_origin, ray_dir, f32::INFINITY)
            .and_then(|hit| StageRayHit::from_ray_hit(hit, &self.spec.entities, &instance_map)))
    }

    /// Cast a world-space ray against the stage using [`SceneBvh`] and return all hits sorted nearest-first.
    ///
    /// # Errors
    /// Returns `INVALID_RAY` if `origin` or `dir` is non-finite or `dir` has zero length.
    pub fn raycast_all(
        &self,
        origin: [f32; 3],
        dir: [f32; 3],
    ) -> Result<Vec<StageRayHit>, StageError> {
        let (ray_origin, ray_dir) = validate_ray(origin, dir, "raycast_all")?;
        if self.spec.entities.is_empty() {
            return Ok(Vec::new());
        }
        let (scene, instance_map) = self.compile_scene_with_map()?;
        if scene.instances.is_empty() {
            return Ok(Vec::new());
        }
        let bvh = SceneBvh::build(&scene);
        Ok(bvh
            .raycast_all(&scene, ray_origin, ray_dir, f32::INFINITY)
            .into_iter()
            .filter_map(|hit| StageRayHit::from_ray_hit(hit, &self.spec.entities, &instance_map))
            .collect())
    }

    /// Pick the closest entity under normalized device coordinates (`ndc_x`, `ndc_y`) in `[-1, 1]`
    /// using the default `16:9` aspect ratio and [`SceneBvh::pick_screen`].
    ///
    /// # Errors
    /// Returns `INVALID_RAY` if NDC coordinates are non-finite, or `CAMERA_DEGENERATE` if the camera is invalid.
    pub fn pick(&self, ndc_x: f32, ndc_y: f32) -> Result<Option<StageRayHit>, StageError> {
        self.pick_with_aspect(ndc_x, ndc_y, DEFAULT_PICK_ASPECT)
    }

    /// Pick the closest entity under normalized device coordinates (`ndc_x`, `ndc_y`) for a specific `aspect` ratio.
    ///
    /// # Errors
    /// Returns `INVALID_RAY` for non-finite NDC values or `CAMERA_DEGENERATE` for invalid aspect/camera.
    pub fn pick_with_aspect(
        &self,
        ndc_x: f32,
        ndc_y: f32,
        aspect: f32,
    ) -> Result<Option<StageRayHit>, StageError> {
        if !(ndc_x.is_finite() && ndc_y.is_finite()) {
            return Err(StageError::new(
                "INVALID_RAY",
                "pick",
                format!("NDC coordinates must be finite, got ({ndc_x}, {ndc_y})"),
                "pass finite NDC coordinates in [-1.0, 1.0]",
            ));
        }
        if self.spec.entities.is_empty() {
            return Ok(None);
        }
        let (vp, _) = self.view_projection(aspect)?;
        let (scene, instance_map) = self.compile_scene_with_map()?;
        if scene.instances.is_empty() {
            return Ok(None);
        }
        let bvh = SceneBvh::build(&scene);
        Ok(bvh
            .pick_screen(&scene, vp, ndc_x, ndc_y)
            .and_then(|hit| StageRayHit::from_ray_hit(hit, &self.spec.entities, &instance_map)))
    }

    /// Return entity IDs whose world bounds overlap the query sphere `(center, radius)` via [`SceneBvh`].
    ///
    /// # Errors
    /// Returns `INVALID_DIMENSION` if `center` is non-finite or `radius` is negative/non-finite.
    pub fn sphere_overlap(&self, center: [f32; 3], radius: f32) -> Result<Vec<String>, StageError> {
        let c = Vec3::from_array(center);
        if !c.is_finite() || !radius.is_finite() || radius < 0.0 {
            return Err(StageError::new(
                "INVALID_DIMENSION",
                "sphere_overlap",
                format!("invalid sphere query center={center:?}, radius={radius}"),
                "provide a finite center [x, y, z] and finite radius >= 0.0",
            ));
        }
        if self.spec.entities.is_empty() {
            return Ok(Vec::new());
        }
        let (scene, instance_map) = self.compile_scene_with_map()?;
        if scene.instances.is_empty() {
            return Ok(Vec::new());
        }
        let bvh = SceneBvh::build(&scene);
        Ok(bvh
            .sphere_overlap(&scene, c, radius)
            .into_iter()
            .filter_map(|inst_idx| {
                instance_map
                    .get(inst_idx)
                    .and_then(|&entity_idx| self.spec.entities.get(entity_idx))
                    .map(|e| e.id.clone())
            })
            .collect())
    }

    /// Return entity IDs whose world bounds overlap the axis-aligned box `[min, max]` via [`SceneBvh`].
    ///
    /// # Errors
    /// Returns `INVALID_DIMENSION` if `min` or `max` contains non-finite values.
    pub fn aabb_overlap(&self, min: [f32; 3], max: [f32; 3]) -> Result<Vec<String>, StageError> {
        let lo = Vec3::from_array(min);
        let hi = Vec3::from_array(max);
        if !(lo.is_finite() && hi.is_finite()) {
            return Err(StageError::new(
                "INVALID_DIMENSION",
                "aabb_overlap",
                format!("AABB bounds must be finite, got min={min:?}, max={max:?}"),
                "provide finite [x, y, z] vectors for min and max",
            ));
        }
        if self.spec.entities.is_empty() {
            return Ok(Vec::new());
        }
        let (scene, instance_map) = self.compile_scene_with_map()?;
        if scene.instances.is_empty() {
            return Ok(Vec::new());
        }
        let bvh = SceneBvh::build(&scene);
        Ok(bvh
            .aabb_overlap(&scene, lo.min(hi), lo.max(hi))
            .into_iter()
            .filter_map(|inst_idx| {
                instance_map
                    .get(inst_idx)
                    .and_then(|&entity_idx| self.spec.entities.get(entity_idx))
                    .map(|e| e.id.clone())
            })
            .collect())
    }

    /// Validate and replace the stage camera.
    ///
    /// # Errors
    /// Fails atomically if the camera parameters are degenerate or non-finite.
    pub fn set_camera(&mut self, camera: CameraSpec) -> Result<&mut Self, StageError> {
        validate_camera(camera, "camera")?;
        self.spec.camera = camera;
        Ok(self)
    }

    /// Retrieve the local-space [`Geometry`] for entity `id` (custom override or procedural shape).
    ///
    /// # Errors
    /// Returns `UNKNOWN_ENTITY` if `id` is not found or `MESH_OP_FAILED` if a modifier fails.
    pub fn entity_mesh(&self, id: &str) -> Result<Geometry, StageError> {
        let Some(entity) = self.entity(id) else {
            return Err(StageError::new(
                "UNKNOWN_ENTITY",
                "entity_mesh.id",
                format!("no entity found with id '{id}'"),
                available_ids_hint(&self.spec, id),
            ));
        };
        if let Some(custom) = self.mesh_overrides.get(id) {
            return Ok(custom.clone());
        }
        if matches!(entity.shape, ShapeSpec::Decal { .. }) {
            let hier = resolve_hierarchy(&self.spec.entities)?;
            return build_entity_geometry_for_stage(
                &self.spec.entities,
                &self.mesh_overrides,
                &hier,
                entity,
                &format!("entity('{id}')"),
            );
        }
        build_entity_geometry(entity, &format!("entity('{id}')"))
    }

    /// Retrieve the world-transformed [`Geometry`] for entity `id`.
    ///
    /// # Errors
    /// Returns `UNKNOWN_ENTITY`, `CYCLE_DETECTED`, or `SINGULAR_TRANSFORM` on failure.
    pub fn entity_world_mesh(&self, id: &str) -> Result<Geometry, StageError> {
        let transform = self.entity_world_transform(id)?;
        let normal_mat = Mat3::from_mat4(transform).inverse().transpose();
        let mut geom = self.entity_mesh(id)?;
        for v in &mut geom.vertices {
            let p = transform.transform_point3(Vec3::from_array(v.position));
            let n = (normal_mat * Vec3::from_array(v.normal)).normalize_or_zero();
            v.position = p.to_array();
            v.normal = if n.length_squared() > 0.0 {
                n.to_array()
            } else {
                [0.0, 1.0, 0.0]
            };
        }
        Ok(geom)
    }

    /// Replace the local-space [`Geometry`] backing entity `id` (for conditioned or imported meshes).
    ///
    /// # Errors
    /// Returns `UNKNOWN_ENTITY` if `id` is missing or `INVALID_MESH` if `mesh` fails validation.
    pub fn replace_entity_mesh(&mut self, id: &str, mesh: Geometry) -> Result<(), StageError> {
        if !self.has_entity(id) {
            return Err(StageError::new(
                "UNKNOWN_ENTITY",
                "replace_entity_mesh.id",
                format!("cannot replace mesh on unknown entity '{id}'"),
                available_ids_hint(&self.spec, id),
            ));
        }
        validate_geometry(&mesh, &format!("entity('{id}').mesh"))?;
        self.lod_base_meshes.remove(id);
        self.lod_applied.remove(id);
        self.mesh_overrides.insert(id.to_owned(), mesh);
        Ok(())
    }

    /// Compute the exact world-space AABB `(world_min, world_max)` for entity `id`.
    ///
    /// # Errors
    /// Returns `UNKNOWN_ENTITY`, `CYCLE_DETECTED`, or `SINGULAR_TRANSFORM` on invalid transform.
    pub fn entity_world_bounds(&self, id: &str) -> Result<([f32; 3], [f32; 3]), StageError> {
        let transform = self.entity_world_transform(id)?;
        let geom = self.entity_mesh(id)?;
        let (min, max) = transformed_vertex_aabb(&geom, transform);
        Ok((min.to_array(), max.to_array()))
    }

    fn world_delta_to_local(&self, id: &str, delta: Vec3) -> Result<Vec3, StageError> {
        let parent_id = self.entity(id).and_then(|e| e.parent.as_deref());
        if let Some(pid) = parent_id {
            let parent_world = self.entity_world_transform(pid)?;
            Ok(Mat3::from_mat4(parent_world).inverse() * delta)
        } else {
            Ok(delta)
        }
    }

    /// Shift entity `id` vertically so its world minimum `Y` rests cleanly on `y = 0.0`.
    ///
    /// Returns the applied vertical offset `dy`.
    ///
    /// # Errors
    /// Returns `UNKNOWN_ENTITY` if `id` does not exist.
    #[allow(clippy::cast_possible_truncation)]
    pub fn align_y0(&mut self, id: &str) -> Result<f32, StageError> {
        let (world_min, _) = self.entity_world_bounds(id)?;
        let dy = -f64::from(world_min[1]);
        let local_delta = self.world_delta_to_local(id, Vec3::new(0.0, dy as f32, 0.0))?;
        let entity = find_entity_mut(&mut self.spec, id, "align_y0")?;
        if entity.parent.is_some() {
            entity.at = (Vec3::from_array(entity.at) + local_delta).to_array();
        } else {
            let new_y = (f64::from(entity.at[1]) + dy) as f32;
            entity.at[1] = new_y;
        }
        validate_entity(entity, "align_y0")?;
        Ok(dy as f32)
    }

    /// Snap entity `id` flush against `target`'s world AABB on `side`.
    ///
    /// Supported sides: `"top"`, `"bottom"`, `"left"` (`-X`), `"right"` (`+X`),
    /// `"front"` (`+Z`), `"back"` (`-Z`). Returns the entity's new `[x, y, z]` position.
    ///
    /// # Errors
    /// Returns `UNKNOWN_ENTITY` for missing ids or `INVALID_ARGUMENT` for unknown sides / self-snap.
    pub fn snap_to(&mut self, id: &str, target: &str, side: &str) -> Result<[f32; 3], StageError> {
        if id == target {
            return Err(StageError::new(
                "INVALID_ARGUMENT",
                "snap_to",
                format!("cannot snap entity '{id}' onto itself"),
                "specify a different target entity id",
            ));
        }
        let (src_min_a, src_max_a) = self.entity_world_bounds(id)?;
        let (dst_min_a, dst_max_a) = self.entity_world_bounds(target)?;
        let src_min = Vec3::from_array(src_min_a);
        let src_max = Vec3::from_array(src_max_a);
        let dst_min = Vec3::from_array(dst_min_a);
        let dst_max = Vec3::from_array(dst_max_a);
        let src_center = (src_min + src_max) * 0.5;
        let dst_center = (dst_min + dst_max) * 0.5;

        let delta = match side.trim().to_ascii_lowercase().as_str() {
            "top" => Vec3::new(
                dst_center.x - src_center.x,
                dst_max.y - src_min.y,
                dst_center.z - src_center.z,
            ),
            "bottom" => Vec3::new(
                dst_center.x - src_center.x,
                dst_min.y - src_max.y,
                dst_center.z - src_center.z,
            ),
            "right" => Vec3::new(
                dst_max.x - src_min.x,
                dst_center.y - src_center.y,
                dst_center.z - src_center.z,
            ),
            "left" => Vec3::new(
                dst_min.x - src_max.x,
                dst_center.y - src_center.y,
                dst_center.z - src_center.z,
            ),
            "front" => Vec3::new(
                dst_center.x - src_center.x,
                dst_center.y - src_center.y,
                dst_max.z - src_min.z,
            ),
            "back" => Vec3::new(
                dst_center.x - src_center.x,
                dst_center.y - src_center.y,
                dst_min.z - src_max.z,
            ),
            _ => {
                return Err(StageError::new(
                    "INVALID_ARGUMENT",
                    "snap_to.side",
                    format!("unknown snap side '{side}'"),
                    "use one of: \"top\", \"bottom\", \"left\", \"right\", \"front\", \"back\"",
                ));
            }
        };

        let local_delta = self.world_delta_to_local(id, delta)?;
        let entity = find_entity_mut(&mut self.spec, id, "snap_to")?;
        let new_at = (Vec3::from_array(entity.at) + local_delta).to_array();
        entity.at = new_at;
        validate_entity(entity, "snap_to")?;
        Ok(new_at)
    }

    /// Place `entity_id`'s bottom (`min_y`) flush onto `target_id`'s top (`max_y`), centered on `target_id`'s XZ.
    ///
    /// # Errors
    /// Returns `UNKNOWN_ENTITY` for missing ids or `INVALID_ARGUMENT` when `entity_id == target_id`.
    pub fn place_on(&mut self, entity_id: &str, target_id: &str) -> Result<[f32; 3], StageError> {
        self.snap_to(entity_id, target_id, "top")
    }

    /// Apply Loop triangle subdivision (`levels` in `1..=3`) in place on entity `id`.
    ///
    /// # Errors
    /// Returns `UNKNOWN_ENTITY`, `INVALID_ARGUMENT`, or `MESH_OP_FAILED` on invalid input or triangle budget overflow.
    pub fn subdivide(&mut self, id: &str, levels: u32) -> Result<&mut Self, StageError> {
        validate_subdivide_levels(levels, "subdivide.levels")?;
        let mesh = self.entity_mesh(id)?;
        let out = subdivide_mesh(&mesh, levels).map_err(|err| {
            StageError::new(
                "MESH_OP_FAILED",
                format!("subdivide('{id}')"),
                err.to_string(),
                "ensure the mesh is valid and stays under the 500,000 triangle subdivision cap",
            )
        })?;
        self.replace_entity_mesh(id, out)?;
        Ok(self)
    }

    /// Apply Garland-Heckbert QEM auto-LOD decimation (`ratio` in `0.05..=1.0`) in place on entity `id`.
    ///
    /// # Errors
    /// Returns `UNKNOWN_ENTITY`, `INVALID_ARGUMENT`, or `MESH_OP_FAILED` on invalid ratio or mesh.
    pub fn simplify(&mut self, id: &str, ratio: f32) -> Result<&mut Self, StageError> {
        validate_simplify_ratio(ratio, "simplify.ratio")?;
        let mesh = self.entity_mesh(id)?;
        let out = simplify_mesh(&mesh, ratio).map_err(|err| {
            StageError::new(
                "MESH_OP_FAILED",
                format!("simplify('{id}')"),
                err.to_string(),
                "ensure the mesh has valid triangles and ratio is in [0.05, 1.0]",
            )
        })?;
        self.replace_entity_mesh(id, out)?;
        Ok(self)
    }

    /// Apply volume-preserving Taubin smoothing (`iterations` in `1..=20`, `lambda` in `0.05..=0.7`) in place on entity `id`.
    ///
    /// # Errors
    /// Returns `UNKNOWN_ENTITY`, `INVALID_ARGUMENT`, or `MESH_OP_FAILED` on invalid parameters or mesh.
    pub fn smooth(
        &mut self,
        id: &str,
        iterations: u32,
        lambda: f32,
    ) -> Result<&mut Self, StageError> {
        validate_smooth_params(iterations, lambda, "smooth")?;
        let mesh = self.entity_mesh(id)?;
        let out = smooth_mesh(&mesh, iterations, lambda).map_err(|err| {
            StageError::new(
                "MESH_OP_FAILED",
                format!("smooth('{id}')"),
                err.to_string(),
                "ensure the mesh is valid and iterations/lambda are in range",
            )
        })?;
        self.replace_entity_mesh(id, out)?;
        Ok(self)
    }

    /// Compute a guaranteed-watertight SDF Marching-Tetrahedra CSG boolean (`op`) between `a_id` and `b_id`.
    ///
    /// Evaluates both operands in world space. When `id == a_id`, replaces `a_id`'s local mesh in place
    /// (preserving `a_id`'s authored transform). Otherwise spawns a new entity `id` inheriting `a_id`'s material.
    ///
    /// # Errors
    /// Returns `INVALID_ID`, `INVALID_DIMENSION`, `UNKNOWN_ENTITY`, `DUPLICATE_ID`, or `CSG_FAILED`.
    pub fn csg(
        &mut self,
        id: &str,
        op: CsgOp,
        a_id: &str,
        b_id: &str,
        resolution: u32,
    ) -> Result<&mut Self, StageError> {
        if id.trim().is_empty() {
            return Err(StageError::new(
                "INVALID_ID",
                "csg.id",
                "CSG target entity id must be non-empty",
                "provide a non-empty entity id such as \"carved\"",
            ));
        }
        validate_csg_resolution(resolution, "csg.resolution")?;
        let world_a = self.entity_world_mesh(a_id)?;
        let world_b = self.entity_world_mesh(b_id)?;
        let result = csg_boolean(&world_a, &world_b, op, resolution).map_err(|err| {
            StageError::new(
                "CSG_FAILED",
                format!("csg('{id}')"),
                err.to_string(),
                "ensure both operands are valid closed meshes with a non-empty boolean result",
            )
        })?;

        if id == a_id {
            let transform_a = self.entity_world_transform(a_id)?;
            let local = transform_geometry(&result, transform_a.inverse());
            self.replace_entity_mesh(id, local)?;
            return Ok(self);
        }

        if self.has_entity(id) {
            return Err(StageError::new(
                "DUPLICATE_ID",
                "csg.id",
                format!("entity '{id}' already exists"),
                "choose a fresh entity id or pass id == a_id to replace the left operand in place",
            ));
        }
        let mat_a = self
            .entity(a_id)
            .map_or_else(MaterialSpec::default, |e| e.material.clone());
        let spawned = EntitySpec::new(id, ShapeSpec::cube(1.0)).material(mat_a);
        self.spawn_mesh(spawned, result)?;
        Ok(self)
    }

    /// Run built-in deterministic rigid-body physics settling on all stage entities with gravity,
    /// floor (`y = 0`), and entity-entity collision, updating dynamic entity positions in place.
    ///
    /// Open ground surfaces (`Plane`, `Grid`, `Terrain`) remain stationary; solid entities settle
    /// downward without floating or interpenetrating.
    ///
    /// # Errors
    /// Returns `INVALID_ARGUMENT` if `dt` is non-positive/non-finite or `PHYSICS_FAILED` on setup error.
    pub fn settle_physics(&mut self, steps: usize, dt: f32) -> Result<PhysicsStats, StageError> {
        if !(dt.is_finite() && dt > 0.0) {
            return Err(StageError::new(
                "INVALID_ARGUMENT",
                "settle_physics.dt",
                format!("settle_physics dt must be finite and positive, got {dt}"),
                "pass a positive timestep such as 1.0 / 60.0",
            ));
        }
        if self.spec.entities.is_empty() || steps == 0 {
            return Ok(PhysicsStats::default());
        }

        let (mut world, dynamic_bodies) = build_settle_world(self)?;
        let stats = world.settle(steps, dt);

        for (body_idx, entity_idx, init_center) in dynamic_bodies {
            if let Some((settled_pos, _)) = world.body_pose(body_idx) {
                let delta = Vec3::from_array(settled_pos) - init_center;
                if delta.is_finite() {
                    let cur = Vec3::from_array(self.spec.entities[entity_idx].at);
                    self.spec.entities[entity_idx].at = (cur + delta).to_array();
                }
            }
        }
        Ok(stats)
    }

    /// Build a [`PathTraceConfig`] matching the stage's active camera and depth-of-field settings.
    ///
    /// # Errors
    /// Returns `INVALID_ARGUMENT` for zero dimensions/samples or `CAMERA_DEGENERATE` on invalid camera.
    #[allow(clippy::cast_precision_loss)]
    pub fn pathtrace_config(
        &self,
        width: u32,
        height: u32,
        spp: u32,
    ) -> Result<PathTraceConfig, StageError> {
        if width == 0 || height == 0 {
            return Err(StageError::new(
                "INVALID_ARGUMENT",
                "pathtrace.viewport",
                format!("pathtrace dimensions must be non-zero, got {width}x{height}"),
                "pass positive width and height, e.g. 256x192",
            ));
        }
        if spp == 0 {
            return Err(StageError::new(
                "INVALID_ARGUMENT",
                "pathtrace.spp",
                "pathtrace samples per pixel must be >= 1",
                "pass spp >= 1, e.g. 16",
            ));
        }
        let aspect = width as f32 / height as f32;
        let evaluated = evaluate_entities(&self.spec.entities, &self.mesh_overrides)?;
        let (eye, target, fov_deg) =
            compute_camera_eye_target_fov(self.spec.camera, &evaluated, aspect)?;
        let env = &self.spec.environment;
        let (aperture, focus_dist) = if env.dof_aperture > 0.0 {
            (env.dof_aperture * 0.25, env.dof_focus)
        } else {
            (0.0, eye.distance(target).max(0.1))
        };
        Ok(PathTraceConfig {
            width,
            height,
            samples_per_pixel: spp,
            eye: eye.to_array(),
            target: target.to_array(),
            fov_deg,
            aperture,
            focus_dist,
            ..PathTraceConfig::default()
        })
    }

    /// Render the stage with Komyo's pure-Rust hardware-independent Monte Carlo global-illumination
    /// path tracer and 3-pass A-Trous bilateral denoiser (zero GPU required).
    ///
    /// # Errors
    /// Returns `EMPTY_STAGE`, `INVALID_ARGUMENT`, `CAMERA_DEGENERATE`, or `PATHTRACE_FAILED`.
    pub fn render_pathtraced(
        &self,
        width: u32,
        height: u32,
        spp: u32,
    ) -> Result<PathTraceResult, StageError> {
        let cfg = self.pathtrace_config(width, height, spp)?;
        let scene = self.to_scene()?;
        render_pathtraced_scene(&scene, &cfg).map_err(|err| {
            StageError::new(
                "PATHTRACE_FAILED",
                "pathtrace",
                err.to_string(),
                "ensure the stage contains valid geometry and finite camera settings",
            )
        })
    }

    /// Commit an immutable content-addressed snapshot of the current stage state.
    pub fn commit_rev(&mut self, label: impl Into<String>) -> StageRevision {
        let label = label.into();
        let rev = hash_stage_state(&self.spec, &self.mesh_overrides, self.head_rev.as_deref());
        let entry = StageRevision {
            rev: rev.clone(),
            parent: self.head_rev.clone(),
            label,
            entities: self.spec.entities.len(),
        };
        self.snapshots.insert(
            rev.clone(),
            StageSnapshot {
                spec: self.spec.clone(),
                mesh_overrides: self.mesh_overrides.clone(),
                lod_base_meshes: self.lod_base_meshes.clone(),
                lod_applied: self.lod_applied.clone(),
                hdr_env_data: self.hdr_env_data.clone(),
                ibl_prefilter: self.ibl_prefilter.clone(),
                lines: self.lines.clone(),
            },
        );
        self.revs.push(entry.clone());
        self.head_rev = Some(rev);
        entry
    }

    /// Restore the stage to a previously committed revision id (exact or unique prefix).
    ///
    /// # Errors
    /// Returns `UNKNOWN_REVISION` if no revision matches or the prefix is ambiguous.
    pub fn revert_rev(&mut self, rev: &str) -> Result<StageRevision, StageError> {
        let needle = rev.trim();
        let matched = if self.snapshots.contains_key(needle) {
            Some(needle.to_owned())
        } else {
            let candidates: Vec<&String> = self
                .snapshots
                .keys()
                .filter(|k| k.starts_with(needle))
                .collect();
            match candidates.as_slice() {
                [only] => Some((*only).clone()),
                [] => None,
                _ => {
                    return Err(StageError::new(
                        "AMBIGUOUS_REVISION",
                        "revert_rev",
                        format!("revision prefix '{needle}' matches multiple commits"),
                        "provide more hex characters from Stage::rev_log()",
                    ));
                }
            }
        };

        let Some(full_rev) = matched else {
            let known: Vec<&str> = self.revs.iter().map(|r| r.rev.as_str()).collect();
            return Err(StageError::new(
                "UNKNOWN_REVISION",
                "revert_rev",
                format!("no committed revision matches '{needle}'"),
                format!("available revisions: {known:?}"),
            ));
        };

        if let Some(snap) = self.snapshots.get(&full_rev).cloned() {
            self.spec = snap.spec;
            self.mesh_overrides = snap.mesh_overrides;
            self.lod_base_meshes = snap.lod_base_meshes;
            self.lod_applied = snap.lod_applied;
            self.hdr_env_data = snap.hdr_env_data;
            self.ibl_prefilter = snap.ibl_prefilter;
            self.lines = snap.lines;
        }
        self.head_rev = Some(full_rev.clone());
        let found = self
            .revs
            .iter()
            .rev()
            .find(|r| r.rev == full_rev)
            .cloned()
            .unwrap_or(StageRevision {
                rev: full_rev,
                parent: None,
                label: "reverted".into(),
                entities: self.spec.entities.len(),
            });
        Ok(found)
    }

    /// Return the chronological revision log for this stage.
    #[must_use]
    pub fn rev_log(&self) -> &[StageRevision] {
        &self.revs
    }

    /// Current head revision id, if at least one commit exists.
    #[must_use]
    pub fn head_rev(&self) -> Option<&str> {
        self.head_rev.as_deref()
    }

    /// Apply a sequence of [`StageOp`] mutations atomically.
    ///
    /// All operations and the resulting scene are validated before committing.
    /// If any operation fails, the stage remains untouched.
    ///
    /// # Errors
    /// Returns a [`StageError`] identifying the failing operation index and field path.
    pub fn apply_ops(&mut self, ops: &[StageOp]) -> Result<(), StageError> {
        let mut staged = self.spec.clone();
        let mut staged_meshes = self.mesh_overrides.clone();
        let mut staged_hdr = self.hdr_env_data.clone();
        let mut staged_ibl = self.ibl_prefilter.clone();
        for (idx, op) in ops.iter().enumerate() {
            let prefix = format!("ops[{idx}]");
            apply_single_op(
                &mut staged,
                &mut staged_meshes,
                &mut staged_hdr,
                &mut staged_ibl,
                op,
                &prefix,
            )?;
        }
        validate_spec(&staged)?;
        validate_decal_projections(&staged.entities, &staged_meshes)?;
        self.spec = staged;
        self.mesh_overrides = staged_meshes;
        self.hdr_env_data = staged_hdr;
        self.ibl_prefilter = staged_ibl;
        let active_ids: HashSet<&str> = self.spec.entities.iter().map(|e| e.id.as_str()).collect();
        self.lod_base_meshes
            .retain(|id, _| active_ids.contains(id.as_str()));
        self.lod_applied
            .retain(|id| active_ids.contains(id.as_str()));
        Ok(())
    }

    /// Parse a `JSON` array of [`StageOp`]s and apply them atomically.
    ///
    /// # Errors
    /// Returns `INVALID_JSON` on parse failure or the first failing operation's [`StageError`].
    pub fn apply_ops_json(&mut self, json: &str) -> Result<(), StageError> {
        let ops: Vec<StageOp> = serde_json::from_str(json).map_err(|err| {
            StageError::new(
                "INVALID_JSON",
                format!("ops line {}:{}", err.line(), err.column()),
                err.to_string(),
                "provide a JSON array of StageOp objects tagged with \"op\"",
            )
        })?;
        self.apply_ops(&ops)
    }

    /// Compute the WebGPU `[0, 1]` clip-depth view-projection matrix and camera eye.
    ///
    /// # Errors
    /// Returns `CAMERA_DEGENERATE` if `aspect` is not finite/positive or camera
    /// parameters cannot produce an invertible projection.
    pub fn view_projection(&self, aspect: f32) -> Result<(Mat4, Vec3), StageError> {
        if !(aspect.is_finite() && aspect > 0.0) {
            return Err(StageError::new(
                "CAMERA_DEGENERATE",
                "viewport",
                format!("aspect ratio must be finite and positive, got {aspect}"),
                "pass a positive viewport width and height",
            ));
        }
        let evaluated = evaluate_entities(&self.spec.entities, &self.mesh_overrides)?;
        compute_camera_vp(self.spec.camera, &evaluated, aspect)
    }

    /// Run the CPU spatial oracle for the given `[width, height]` viewport.
    ///
    /// # Errors
    /// Returns `CAMERA_DEGENERATE` if either viewport dimension is zero or the
    /// stage camera is degenerate.
    #[allow(clippy::cast_precision_loss)]
    pub fn inspect(&self, viewport: [u32; 2]) -> Result<StageReport, StageError> {
        if viewport[0] == 0 || viewport[1] == 0 {
            return Err(StageError::new(
                "CAMERA_DEGENERATE",
                "viewport",
                format!("viewport dimensions must be non-zero, got {viewport:?}"),
                "pass positive [width, height] dimensions such as [1280, 720]",
            ));
        }
        let aspect = viewport[0] as f32 / viewport[1] as f32;
        let evaluated = evaluate_entities(&self.spec.entities, &self.mesh_overrides)?;
        let (vp, eye) = compute_camera_vp(self.spec.camera, &evaluated, aspect)?;

        let mut diagnostics = Vec::new();
        if evaluated.is_empty() {
            diagnostics.push(Diagnostic {
                code: "EMPTY_STAGE",
                severity: Severity::Error,
                entity: None,
                message: "stage contains no entities".into(),
                fix: "spawn at least one entity with Stage::spawn or StageOp::Spawn".into(),
            });
            return Ok(StageReport {
                viewport,
                entity_count: 0,
                triangles: 0,
                materials: 0,
                bounds_min: [0.0; 3],
                bounds_max: [0.0; 3],
                camera_eye: eye.to_array(),
                light_preset: self.spec.light,
                entities: Vec::new(),
                diagnostics,
            });
        }

        let mut scene_min = Vec3::splat(f32::INFINITY);
        let mut scene_max = Vec3::splat(f32::NEG_INFINITY);
        let mut total_triangles = 0_usize;
        let mut unique_materials = HashSet::new();
        let mut entity_reports = Vec::with_capacity(evaluated.len());

        for item in &evaluated {
            scene_min = scene_min.min(item.world_min);
            scene_max = scene_max.max(item.world_max);
            total_triangles += item.triangles;
            unique_materials.insert(material_key(&item.material, item.proc_tex));

            let center = (item.world_min + item.world_max) * 0.5;
            let distance = eye.distance(center);
            let proj = project_aabb(item.world_min, item.world_max, vp);
            collect_entity_diagnostics(item, eye, &proj, &mut diagnostics);

            entity_reports.push(EntityReport {
                id: item.id.clone(),
                world_min: item.world_min.to_array(),
                world_max: item.world_max.to_array(),
                center: center.to_array(),
                distance,
                screen_box: proj.screen_box,
                coverage_pct: proj.coverage_pct,
                in_view: proj.in_view,
                clipped: proj.clipped,
                behind_camera: proj.behind_camera,
                triangles: item.triangles,
            });
        }

        Ok(StageReport {
            viewport,
            entity_count: entity_reports.len(),
            triangles: total_triangles,
            materials: unique_materials.len(),
            bounds_min: scene_min.to_array(),
            bounds_max: scene_max.to_array(),
            camera_eye: eye.to_array(),
            light_preset: self.spec.light,
            entities: entity_reports,
            diagnostics,
        })
    }

    /// Convenience shortcut returning only the [`Diagnostic`] list from [`Stage::inspect`].
    ///
    /// # Errors
    /// Propagates viewport or camera errors from [`Stage::inspect`].
    pub fn diagnose(&self, viewport: [u32; 2]) -> Result<Vec<Diagnostic>, StageError> {
        Ok(self.inspect(viewport)?.diagnostics)
    }

    /// Compile this stage into a deduplicated, validated [`Scene`] ready for rendering.
    ///
    /// Identical procedural shapes and identical materials (including `custom_shader` and
    /// `custom_params`) are automatically shared across instances so the renderer batches them
    /// with zero overhead.
    ///
    /// # Errors
    /// Returns `EMPTY_STAGE` if there are no entities, or a validation [`StageError`].
    pub fn to_scene(&self) -> Result<Scene, StageError> {
        self.compile_scene_with_map().map(|(scene, _)| scene)
    }

    /// Alias for [`Stage::to_scene`], compiling the validated [`Scene`] with wired `HDR`
    /// environment, `custom_shader` material slots, and deduplicated geometry.
    ///
    /// # Errors
    /// Propagates any error from [`Stage::to_scene`].
    pub fn build_scene(&self) -> Result<Scene, StageError> {
        self.to_scene()
    }

    /// Compile the validated [`Scene`] together with the active prefiltered `SH9` + `GGX` `PMREM`
    /// [`IblPrefilter`] (auto-generated when `hdr_studio` is enabled) and compiled custom `KSL`
    /// material shaders.
    ///
    /// # Errors
    /// Propagates any error from [`Stage::to_scene`] or `KSL` shader compilation.
    pub fn build_scene_with_ibl(&self) -> Result<BuiltStageScene, StageError> {
        let scene = self.to_scene()?;
        let ibl_prefilter = self.ibl_prefilter.clone().or_else(|| {
            self.spec
                .hdr_studio
                .then(|| generate_studio_hdr(128, 64).build_pmrem_atlas(128, 64, PMREM_MIPS))
        });
        let custom_shaders = self.compiled_custom_shaders()?;
        Ok(BuiltStageScene {
            scene,
            ibl_prefilter,
            custom_shaders,
        })
    }

    fn compile_scene_with_map(&self) -> Result<(Scene, Vec<usize>), StageError> {
        if self.spec.entities.is_empty() {
            return Err(StageError::new(
                "EMPTY_STAGE",
                "entities",
                "cannot compile an empty stage into a Scene",
                "spawn at least one entity before calling Stage::to_scene",
            ));
        }
        validate_spec(&self.spec)?;
        let hier = resolve_hierarchy(&self.spec.entities)?;

        let mut scene = Scene {
            environment: self.spec.environment.clone(),
            ..Scene::default()
        };
        attach_stage_hdr_env(&mut scene, self.hdr_env_data.as_ref(), self.spec.hdr_studio);

        let mut geom_map: HashMap<GeometryKey, usize> = HashMap::new();
        let mut mat_map: HashMap<MaterialKey, usize> = HashMap::new();
        let mut proc_tex_map: HashMap<ProceduralTexture, (usize, usize, usize)> = HashMap::new();
        let mut instance_map: Vec<usize> = Vec::with_capacity(self.spec.entities.len());

        for (idx, entity) in self.spec.entities.iter().enumerate() {
            if !hier.world_visible[idx] {
                continue;
            }
            let path = format!("entities[{idx}]");
            let mat_path = format!("{path}.material");
            let mut material = entity.material.resolve(&mat_path)?;
            let proc_tex = resolve_procedural_texture(&entity.material, &mat_path)?;
            if let Some((kind, uv_scale)) = proc_tex {
                attach_procedural_pbr_maps(
                    &mut scene,
                    &mut proc_tex_map,
                    &mut material,
                    kind,
                    uv_scale,
                );
            }
            let geometry_idx = resolve_compiled_geometry(
                &mut scene,
                &mut geom_map,
                &self.spec.entities,
                &self.mesh_overrides,
                &hier,
                entity,
                &path,
            )?;
            let m_key = material_key(&material, proc_tex);
            let material_idx = if let Some(&existing) = mat_map.get(&m_key) {
                existing
            } else {
                let next = scene.materials.len();
                scene.materials.push(material);
                mat_map.insert(m_key, next);
                next
            };
            scene.instances.push(Instance {
                geometry: geometry_idx,
                material: material_idx,
                transform: hier.world_transforms[idx],
            });
            instance_map.push(idx);
        }

        validate_compiled_scene(&scene)?;
        Ok((scene, instance_map))
    }

    /// Snapshot alias for [`Stage::to_scene`], returning a validated compiled [`Scene`].
    ///
    /// # Errors
    /// Propagates any error from [`Stage::to_scene`].
    pub fn scene_snapshot(&self) -> Result<Scene, StageError> {
        self.to_scene()
    }

    /// Compile this stage into a [`World`] with one root actor containing the stage scene.
    ///
    /// # Errors
    /// Propagates any error from [`Stage::to_scene`] or [`World::add`].
    pub fn to_world(&self) -> Result<World, StageError> {
        let scene = self.to_scene()?;
        let mut world = World::default();
        world.add(scene, Mat4::IDENTITY).map_err(|err| {
            StageError::new(
                "WORLD_INVALID",
                "entities",
                err.to_string(),
                "verify all entity transforms are affine and within instance budgets",
            )
        })?;
        Ok(world)
    }

    /// Convenience alias for [`Stage::to_world`].
    ///
    /// # Errors
    /// Propagates any error from [`Stage::to_world`].
    pub fn world(&self) -> Result<World, StageError> {
        self.to_world()
    }
}

/// Compiled [`Scene`] bundled with optional prefiltered `IBL` probe and compiled `KSL` shaders.
#[derive(Clone, Debug)]
pub struct BuiltStageScene {
    pub scene: Scene,
    pub ibl_prefilter: Option<IblPrefilter>,
    pub custom_shaders: BTreeMap<u32, CompiledKslMaterial>,
}

#[derive(Clone, PartialEq, Eq, Hash)]
struct GeometryKey {
    shape: ShapeKey,
    modifiers: Vec<ModifierKey>,
}

fn attach_stage_hdr_env(
    scene: &mut Scene,
    hdr_env_data: Option<&(Texture, TextureSampler)>,
    hdr_studio: bool,
) {
    if let Some((tex, sampler)) = hdr_env_data {
        let hdr_idx = scene.push_texture_with_sampler(tex.clone(), *sampler);
        scene.environment.hdr_env_texture = Some(hdr_idx);
    } else if hdr_studio {
        let (tex, sampler) = generate_studio_hdr(128, 64).to_rgbm_texture_with_sampler();
        let hdr_idx = scene.push_texture_with_sampler(tex, sampler);
        scene.environment.hdr_env_texture = Some(hdr_idx);
    } else {
        scene.environment.hdr_env_texture = None;
    }
}

fn resolve_compiled_geometry(
    scene: &mut Scene,
    geom_map: &mut HashMap<GeometryKey, usize>,
    entities: &[EntitySpec],
    mesh_overrides: &HashMap<String, Geometry>,
    hier: &ResolvedHierarchy,
    entity: &EntitySpec,
    path: &str,
) -> Result<usize, StageError> {
    if let Some(override_mesh) = mesh_overrides.get(&entity.id) {
        let next = scene.geometries.len();
        scene.geometries.push(override_mesh.clone());
        return Ok(next);
    }
    if matches!(entity.shape, ShapeSpec::Decal { .. }) {
        let next = scene.geometries.len();
        scene.geometries.push(build_entity_geometry_for_stage(
            entities,
            mesh_overrides,
            hier,
            entity,
            path,
        )?);
        return Ok(next);
    }
    let geom_key = entity_geometry_key(entity);
    if let Some(&existing) = geom_map.get(&geom_key) {
        return Ok(existing);
    }
    let next = scene.geometries.len();
    scene.geometries.push(build_entity_geometry(entity, path)?);
    geom_map.insert(geom_key, next);
    Ok(next)
}

fn validate_compiled_scene(scene: &Scene) -> Result<(), StageError> {
    if scene.instances.is_empty() {
        scene.environment.validate().map_err(|err| {
            StageError::new(
                "SCENE_INVALID",
                "environment",
                err.to_string(),
                "verify environment settings are valid",
            )
        })
    } else {
        scene.validate().map_err(|err| {
            StageError::new(
                "SCENE_INVALID",
                "entities",
                err.to_string(),
                "verify all entities have finite dimensions, materials, and invertible transforms",
            )
        })
    }
}

fn entity_geometry_key(entity: &EntitySpec) -> GeometryKey {
    GeometryKey {
        shape: entity.shape.key(),
        modifiers: entity
            .modifiers
            .iter()
            .copied()
            .map(MeshModifier::key)
            .collect(),
    }
}

fn build_entity_geometry(entity: &EntitySpec, path: &str) -> Result<Geometry, StageError> {
    let mut geom = entity.shape.build_geometry();
    for (idx, modifier) in entity.modifiers.iter().enumerate() {
        geom = modifier.apply(&geom, &format!("{path}.modifiers[{idx}]"))?;
    }
    Ok(geom)
}

fn build_entity_geometry_for_stage(
    entities: &[EntitySpec],
    mesh_overrides: &HashMap<String, Geometry>,
    hier: &ResolvedHierarchy,
    entity: &EntitySpec,
    path: &str,
) -> Result<Geometry, StageError> {
    if let ShapeSpec::Decal {
        target,
        center,
        normal,
        up,
        size,
        offset,
    } = &entity.shape
    {
        if target == &entity.id {
            return Err(StageError::new(
                "INVALID_ARGUMENT",
                format!("{path}.shape.target"),
                format!("decal entity '{}' cannot target itself", entity.id),
                "reference a different entity id as decal target",
            ));
        }
        let Some(target_idx) = entities.iter().position(|e| e.id == *target) else {
            return Err(StageError::new(
                "UNKNOWN_ENTITY",
                format!("{path}.shape.target"),
                format!("decal '{}' references unknown target '{target}'", entity.id),
                available_ids_hint_slice(entities, target),
            ));
        };
        let target_entity = &entities[target_idx];
        let target_local = if let Some(ov) = mesh_overrides.get(target) {
            ov.clone()
        } else if matches!(target_entity.shape, ShapeSpec::Decal { .. }) {
            return Err(StageError::new(
                "INVALID_ARGUMENT",
                format!("{path}.shape.target"),
                format!(
                    "decal '{}' cannot project onto another declarative decal '{target}'",
                    entity.id
                ),
                "project decals onto a solid or procedural target mesh",
            ));
        } else {
            build_entity_geometry(target_entity, &format!("entities[{target_idx}]"))?
        };
        let target_world = transform_geometry(&target_local, hier.world_transforms[target_idx]);
        let mut geom = project_decal(
            &target_world,
            Vec3::from_array(*center),
            Vec3::from_array(*normal),
            Vec3::from_array(*up),
            Vec3::from_array(*size),
            *offset,
        )
        .map_err(|err| {
            StageError::new(
                "MESH_OP_FAILED",
                format!("{path}.shape"),
                err.to_string(),
                "position the decal OBB so it intersects front-facing triangles on target",
            )
        })?;
        for (idx, modifier) in entity.modifiers.iter().enumerate() {
            geom = modifier.apply(&geom, &format!("{path}.modifiers[{idx}]"))?;
        }
        return Ok(geom);
    }
    build_entity_geometry(entity, path)
}

fn validate_decal_projections(
    entities: &[EntitySpec],
    mesh_overrides: &HashMap<String, Geometry>,
) -> Result<(), StageError> {
    let has_unbaked_decal = entities
        .iter()
        .any(|e| matches!(e.shape, ShapeSpec::Decal { .. }) && !mesh_overrides.contains_key(&e.id));
    if !has_unbaked_decal {
        return Ok(());
    }
    let hier = resolve_hierarchy(entities)?;
    for (idx, entity) in entities.iter().enumerate() {
        if matches!(entity.shape, ShapeSpec::Decal { .. })
            && !mesh_overrides.contains_key(&entity.id)
        {
            let _ = build_entity_geometry_for_stage(
                entities,
                mesh_overrides,
                &hier,
                entity,
                &format!("entities[{idx}]"),
            )?;
        }
    }
    Ok(())
}

fn material_to_stage_custom_spec(mat: &Material) -> CustomMaterialSpec {
    CustomMaterialSpec {
        preset: None,
        name: (!mat.name.is_empty()).then(|| mat.name.clone()),
        color: Some(ColorSpec::Rgba(mat.base_color)),
        metallic: Some(mat.metallic),
        roughness: Some(mat.roughness),
        emissive: Some(mat.emissive),
        unlit: Some(mat.unlit),
        blend: Some(mat.blend),
        double_sided: Some(mat.double_sided),
        clearcoat: Some(mat.clearcoat),
        clearcoat_roughness: Some(mat.clearcoat_roughness),
        sheen: Some(SheenSpec::from(mat.sheen_color)),
        sheen_roughness: Some(mat.sheen_roughness),
        transmission: Some(mat.transmission),
        ior: Some(mat.ior),
        iridescence: Some(mat.iridescence),
        anisotropy: Some(mat.anisotropy),
        anisotropy_rotation: Some(mat.anisotropy_rotation),
        specular_intensity: Some(mat.specular_intensity),
        specular_color: Some(ColorSpec::Rgb(mat.specular_color)),
        thickness: Some(mat.thickness),
        attenuation_color: Some(ColorSpec::Rgb(mat.attenuation_color)),
        attenuation_distance: Some(mat.attenuation_distance),
        stylized_mode: Some(stylized_mode_name(mat.stylized_mode).to_owned()),
        stylized_param: Some(mat.stylized_param),
        time_phase: Some(mat.time_phase),
        texture: None,
        texture_scale: None,
        custom_shader: mat.custom_shader,
        custom_params: mat
            .custom_params
            .iter()
            .any(|&v| v.abs() > 0.0)
            .then_some(mat.custom_params),
    }
}

fn merge_scene_to_stage_mesh(
    scene: &Scene,
    path: &str,
) -> Result<(Geometry, Option<MaterialSpec>), StageError> {
    let mut vertices = Vec::new();
    let mut indices = Vec::new();
    let mut first_mat: Option<MaterialSpec> = None;

    for inst in &scene.instances {
        let Some(geom) = scene.geometries.get(inst.geometry) else {
            continue;
        };
        if first_mat.is_none()
            && let Some(m) = scene.materials.get(inst.material)
        {
            first_mat = Some(MaterialSpec::Custom(material_to_stage_custom_spec(m)));
        }

        let base = u32::try_from(vertices.len()).map_err(|_| {
            StageError::new(
                "LOAD_FAILED",
                path,
                "loaded mesh vertex count exceeds u32 index range",
                "decimate the mesh before loading into Stage",
            )
        })?;
        let transformed = transform_geometry(geom, inst.transform);
        vertices.extend_from_slice(&transformed.vertices);
        for tri in transformed.indices.chunks_exact(3) {
            indices.extend([base + tri[0], base + tri[1], base + tri[2]]);
        }
    }

    if vertices.is_empty() || indices.is_empty() {
        return Err(StageError::new(
            "LOAD_FAILED",
            path,
            "loaded asset contains no mesh triangles",
            "verify the asset contains at least one triangle primitive",
        ));
    }

    Ok((Geometry { vertices, indices }, first_mat))
}

fn transform_geometry(geom: &Geometry, mat: Mat4) -> Geometry {
    if mat == Mat4::IDENTITY {
        return geom.clone();
    }
    let linear = Mat3::from_mat4(mat);
    let det = linear.determinant();
    let normal_mat = if det.abs() > 1e-12 {
        linear.inverse().transpose()
    } else {
        Mat3::IDENTITY
    };
    let flip = det < 0.0;
    let vertices = geom
        .vertices
        .iter()
        .map(|v| {
            let p = mat.transform_point3(Vec3::from_array(v.position));
            let n = normal_mat * Vec3::from_array(v.normal);
            let normal = if n.length_squared() > 1e-12 {
                n.normalize().to_array()
            } else {
                [0.0, 1.0, 0.0]
            };
            Vertex {
                position: p.to_array(),
                normal,
                uv: v.uv,
                color: v.color,
            }
        })
        .collect();
    let mut indices = geom.indices.clone();
    if flip {
        for tri in indices.chunks_exact_mut(3) {
            tri.swap(1, 2);
        }
    }
    Geometry { vertices, indices }
}

fn attach_procedural_pbr_maps(
    scene: &mut Scene,
    cache: &mut HashMap<ProceduralTexture, (usize, usize, usize)>,
    material: &mut Material,
    kind: ProceduralTexture,
    uv_scale: f32,
) {
    let (albedo_idx, normal_idx, mr_idx) = *cache.entry(kind).or_insert_with(|| {
        let set = generate_pbr_textures(kind, PROCEDURAL_TEX_SIZE, PROCEDURAL_TEX_SEED);
        let a = scene.textures.len();
        scene.textures.push(set.albedo);
        let n = scene.textures.len();
        scene.textures.push(set.normal);
        let m = scene.textures.len();
        scene.textures.push(set.mr);
        (a, n, m)
    });
    let make_ref = |texture: usize| TextureRef {
        texture,
        offset: [0.0, 0.0],
        scale: [uv_scale, uv_scale],
        rotation: 0.0,
    };
    material.base_map = Some(make_ref(albedo_idx));
    material.normal_map = Some(make_ref(normal_idx));
    material.mr_map = Some(make_ref(mr_idx));
}

struct SettleRecord {
    entity_idx: usize,
    is_ground: bool,
    wmin: Vec3,
    wmax: Vec3,
    center: Vec3,
}

fn add_settle_body(
    stage: &Stage,
    world: &mut PhysicsWorld,
    rec: &SettleRecord,
) -> Result<Option<(usize, usize, Vec3)>, StageError> {
    let half = (rec.wmax - rec.wmin) * 0.5;
    if rec.is_ground {
        if rec.wmax.y > 1e-4 {
            let slab = RigidBodyDesc {
                position: [rec.center.x, rec.wmax.y - 0.05, rec.center.z],
                shape: ColliderShape::Box {
                    half_extents: [half.x.max(0.05), 0.05, half.z.max(0.05)],
                },
                mass: 0.0,
                restitution: 0.05,
                friction: 0.7,
                ..RigidBodyDesc::default()
            };
            world.add_body(slab).map_err(|err| {
                StageError::new(
                    "PHYSICS_FAILED",
                    "settle_physics",
                    err.to_string(),
                    "ensure ground entity dimensions are finite and positive",
                )
            })?;
        }
        return Ok(None);
    }
    let entity = &stage.spec.entities[rec.entity_idx];
    let is_sphere = matches!(entity.shape, ShapeSpec::Sphere { .. })
        && !stage.mesh_overrides.contains_key(&entity.id)
        && entity.modifiers.is_empty()
        && (half.x - half.y).abs() < 1e-3
        && (half.x - half.z).abs() < 1e-3;
    let shape = if is_sphere {
        ColliderShape::Sphere {
            radius: half.x.max(1e-3),
        }
    } else {
        ColliderShape::Box {
            half_extents: [half.x.max(1e-3), half.y.max(1e-3), half.z.max(1e-3)],
        }
    };
    let mass = (half.x * half.y * half.z * 8.0).clamp(0.1, 1000.0);
    let body_idx = world
        .add_body(RigidBodyDesc {
            position: rec.center.to_array(),
            shape,
            mass,
            restitution: 0.05,
            friction: 0.7,
            linear_damping: 0.25,
            angular_damping: 500.0,
            ..RigidBodyDesc::default()
        })
        .map_err(|err| {
            StageError::new(
                "PHYSICS_FAILED",
                "settle_physics",
                err.to_string(),
                "ensure all dynamic entities have finite positive dimensions",
            )
        })?;
    Ok(Some((body_idx, rec.entity_idx, rec.center)))
}

type SettleWorldBuilt = (PhysicsWorld, Vec<(usize, usize, Vec3)>);

fn build_settle_world(stage: &Stage) -> Result<SettleWorldBuilt, StageError> {
    let mut records = Vec::with_capacity(stage.spec.entities.len());
    let mut max_diam = 0.5_f32;
    for (entity_idx, entity) in stage.spec.entities.iter().enumerate() {
        let (min_a, max_a) = stage.entity_world_bounds(&entity.id)?;
        let wmin = Vec3::from_array(min_a);
        let wmax = Vec3::from_array(max_a);
        let is_ground = matches!(
            entity.shape,
            ShapeSpec::Plane { .. }
                | ShapeSpec::Grid { .. }
                | ShapeSpec::Terrain { .. }
                | ShapeSpec::Decal { .. }
        ) && !stage.mesh_overrides.contains_key(&entity.id);
        if !is_ground {
            let ext = wmax - wmin;
            max_diam = max_diam.max(ext.x.max(ext.y).max(ext.z));
        }
        records.push(SettleRecord {
            entity_idx,
            is_ground,
            wmin,
            wmax,
            center: (wmin + wmax) * 0.5,
        });
    }

    let cfg = PhysicsConfig {
        gravity: [0.0, -9.81, 0.0],
        floor_y: Some(0.0),
        floor_restitution: 0.05,
        floor_friction: 0.7,
        cell_size: max_diam.clamp(0.5, 8.0),
        substeps: 4,
        ..PhysicsConfig::default()
    };
    let mut world = PhysicsWorld::with_capacity(cfg, records.len()).map_err(|err| {
        StageError::new(
            "PHYSICS_FAILED",
            "settle_physics",
            err.to_string(),
            "ensure stage entity bounds are finite",
        )
    })?;

    let mut dynamic_bodies = Vec::with_capacity(records.len());
    for rec in &records {
        if let Some(entry) = add_settle_body(stage, &mut world, rec)? {
            dynamic_bodies.push(entry);
        }
    }
    Ok((world, dynamic_bodies))
}

fn validate_geometry(mesh: &Geometry, path: &str) -> Result<(), StageError> {
    if mesh.vertices.is_empty() || mesh.vertices.len() > 2_000_000 {
        return Err(StageError::new(
            "INVALID_MESH",
            path,
            format!("invalid vertex count: {}", mesh.vertices.len()),
            "provide a mesh with 1..=2_000_000 vertices",
        ));
    }
    if mesh.indices.is_empty()
        || mesh.indices.len() > 9_000_000
        || !mesh.indices.len().is_multiple_of(3)
    {
        return Err(StageError::new(
            "INVALID_MESH",
            path,
            format!("invalid triangle index count: {}", mesh.indices.len()),
            "provide a non-empty multiple-of-3 index buffer",
        ));
    }
    if !mesh
        .indices
        .iter()
        .all(|&idx| (idx as usize) < mesh.vertices.len())
    {
        return Err(StageError::new(
            "INVALID_MESH",
            path,
            "mesh index out of bounds",
            "ensure all triangle indices are strictly less than vertices.len()",
        ));
    }
    if !bytemuck::cast_slice::<Vertex, f32>(&mesh.vertices)
        .iter()
        .all(|v| v.is_finite())
    {
        return Err(StageError::new(
            "INVALID_MESH",
            path,
            "mesh contains non-finite vertex attribute",
            "ensure all vertex positions, normals, UVs, and colors are finite",
        ));
    }
    Ok(())
}

fn hash_stage_state(
    spec: &SceneSpec,
    meshes: &HashMap<String, Geometry>,
    parent: Option<&str>,
) -> String {
    let mut payload = serde_json::to_vec(spec).unwrap_or_default();
    if let Some(p) = parent {
        payload.extend_from_slice(b"|parent:");
        payload.extend_from_slice(p.as_bytes());
    }
    let mut keys: Vec<&String> = meshes.keys().collect();
    keys.sort();
    for key in keys {
        if let Some(mesh) = meshes.get(key) {
            payload.extend_from_slice(b"|mesh:");
            payload.extend_from_slice(key.as_bytes());
            payload.extend_from_slice(&(mesh.vertices.len() as u64).to_le_bytes());
            payload.extend_from_slice(bytemuck::cast_slice::<Vertex, u8>(&mesh.vertices));
            payload.extend_from_slice(&(mesh.indices.len() as u64).to_le_bytes());
            payload.extend_from_slice(bytemuck::cast_slice::<u32, u8>(&mesh.indices));
        }
    }
    sha256_short_hex(&payload)
}

#[allow(clippy::unreadable_literal)]
const SHA256_K: [u32; 64] = [
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
    0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
    0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
    0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
    0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
    0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
    0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
    0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
];

fn sha256_short_hex(data: &[u8]) -> String {
    let mut state: [u32; 8] = [
        0x6a09_e667,
        0xbb67_ae85,
        0x3c6e_f372,
        0xa54f_f53a,
        0x510e_527f,
        0x9b05_688c,
        0x1f83_d9ab,
        0x5be0_cd19,
    ];
    let bit_len = (data.len() as u64).wrapping_mul(8);
    let mut padded = Vec::with_capacity(data.len() + 72);
    padded.extend_from_slice(data);
    padded.push(0x80);
    while (padded.len() % 64) != 56 {
        padded.push(0);
    }
    padded.extend_from_slice(&bit_len.to_be_bytes());

    for block in padded.chunks_exact(64) {
        let mut words = [0_u32; 64];
        for (idx, chunk) in block.chunks_exact(4).enumerate() {
            words[idx] = u32::from_be_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
        }
        for idx in 16..64 {
            let s0 = words[idx - 15].rotate_right(7)
                ^ words[idx - 15].rotate_right(18)
                ^ (words[idx - 15] >> 3);
            let s1 = words[idx - 2].rotate_right(17)
                ^ words[idx - 2].rotate_right(19)
                ^ (words[idx - 2] >> 10);
            words[idx] = words[idx - 16]
                .wrapping_add(s0)
                .wrapping_add(words[idx - 7])
                .wrapping_add(s1);
        }

        let [
            mut r0,
            mut r1,
            mut r2,
            mut r3,
            mut r4,
            mut r5,
            mut r6,
            mut r7,
        ] = state;
        for idx in 0..64 {
            let sig1 = r4.rotate_right(6) ^ r4.rotate_right(11) ^ r4.rotate_right(25);
            let ch = (r4 & r5) ^ ((!r4) & r6);
            let temp1 = r7
                .wrapping_add(sig1)
                .wrapping_add(ch)
                .wrapping_add(SHA256_K[idx])
                .wrapping_add(words[idx]);
            let sig0 = r0.rotate_right(2) ^ r0.rotate_right(13) ^ r0.rotate_right(22);
            let maj = (r0 & r1) ^ (r0 & r2) ^ (r1 & r2);
            let temp2 = sig0.wrapping_add(maj);

            r7 = r6;
            r6 = r5;
            r5 = r4;
            r4 = r3.wrapping_add(temp1);
            r3 = r2;
            r2 = r1;
            r1 = r0;
            r0 = temp1.wrapping_add(temp2);
        }
        let delta = [r0, r1, r2, r3, r4, r5, r6, r7];
        for (slot, add) in state.iter_mut().zip(delta) {
            *slot = slot.wrapping_add(add);
        }
    }

    format!("{:08x}{:08x}", state[0], state[1])
}

#[derive(Clone, PartialEq, Eq, Hash)]
struct MaterialKey {
    name: String,
    base_color: [u32; 4],
    metallic: u32,
    roughness: u32,
    emissive: [u32; 3],
    unlit: bool,
    blend: bool,
    double_sided: bool,
    clearcoat: u32,
    clearcoat_roughness: u32,
    sheen_color: [u32; 3],
    sheen_roughness: u32,
    transmission: u32,
    ior: u32,
    iridescence: u32,
    anisotropy: u32,
    anisotropy_rotation: u32,
    specular_intensity: u32,
    specular_color: [u32; 3],
    thickness: u32,
    attenuation_color: [u32; 3],
    attenuation_distance: u32,
    stylized_mode: u8,
    stylized_param: u32,
    time_phase: u32,
    custom_shader: Option<u32>,
    custom_params: [u32; 8],
    texture: Option<ProceduralTexture>,
    texture_scale: Option<u32>,
}

fn material_key(m: &Material, proc_tex: Option<(ProceduralTexture, f32)>) -> MaterialKey {
    MaterialKey {
        name: m.name.clone(),
        base_color: m.base_color.map(f32_bits),
        metallic: f32_bits(m.metallic),
        roughness: f32_bits(m.roughness),
        emissive: m.emissive.map(f32_bits),
        unlit: m.unlit,
        blend: m.blend,
        double_sided: m.double_sided,
        clearcoat: f32_bits(m.clearcoat),
        clearcoat_roughness: f32_bits(m.clearcoat_roughness),
        sheen_color: m.sheen_color.map(f32_bits),
        sheen_roughness: f32_bits(m.sheen_roughness),
        transmission: f32_bits(m.transmission),
        ior: f32_bits(m.ior),
        iridescence: f32_bits(m.iridescence),
        anisotropy: f32_bits(m.anisotropy),
        anisotropy_rotation: f32_bits(m.anisotropy_rotation),
        specular_intensity: f32_bits(m.specular_intensity),
        specular_color: m.specular_color.map(f32_bits),
        thickness: f32_bits(m.thickness),
        attenuation_color: m.attenuation_color.map(f32_bits),
        attenuation_distance: f32_bits(m.attenuation_distance),
        stylized_mode: m.stylized_mode,
        stylized_param: f32_bits(m.stylized_param),
        time_phase: f32_bits(m.time_phase),
        custom_shader: m.custom_shader,
        custom_params: m.custom_params.map(f32_bits),
        texture: proc_tex.map(|(kind, _)| kind),
        texture_scale: proc_tex.map(|(_, scale)| f32_bits(scale)),
    }
}

struct ResolvedHierarchy {
    world_transforms: Vec<Mat4>,
    world_visible: Vec<bool>,
}

fn available_ids_hint_slice(entities: &[EntitySpec], missing: &str) -> String {
    if entities.is_empty() {
        format!("stage is empty; spawn '{missing}' first")
    } else {
        let ids: Vec<&str> = entities.iter().map(|e| e.id.as_str()).collect();
        format!("use an existing id ({ids:?}) or spawn '{missing}' first")
    }
}

fn resolve_hierarchy(entities: &[EntitySpec]) -> Result<ResolvedHierarchy, StageError> {
    let count = entities.len();
    let mut id_to_idx: HashMap<&str, usize> = HashMap::with_capacity(count);
    let mut local_transforms = Vec::with_capacity(count);
    for (idx, entity) in entities.iter().enumerate() {
        id_to_idx.insert(entity.id.as_str(), idx);
        local_transforms.push(build_transform(entity, &format!("entities[{idx}]"))?);
    }

    let mut visit_state = vec![0_u8; count]; // 0 = unvisited, 1 = on_stack, 2 = resolved
    let mut world_transforms = vec![Mat4::IDENTITY; count];
    let mut world_visible = vec![true; count];
    let mut chain: Vec<usize> = Vec::new();

    for start in 0..count {
        if visit_state[start] == 2 {
            continue;
        }
        chain.clear();
        let mut cur = start;
        loop {
            if visit_state[cur] == 1 {
                return Err(StageError::new(
                    "CYCLE_DETECTED",
                    format!("entities[{cur}].parent"),
                    format!(
                        "parent hierarchy cycle detected involving entity '{}'",
                        entities[cur].id
                    ),
                    "break the cycle by unparenting one of the entities in the loop",
                ));
            }
            if visit_state[cur] == 2 {
                break;
            }
            visit_state[cur] = 1;
            chain.push(cur);
            if let Some(parent_id) = entities[cur].parent.as_deref() {
                let Some(&parent_slot) = id_to_idx.get(parent_id) else {
                    return Err(StageError::new(
                        "UNKNOWN_ENTITY",
                        format!("entities[{cur}].parent"),
                        format!(
                            "entity '{}' references unknown parent '{parent_id}'",
                            entities[cur].id
                        ),
                        available_ids_hint_slice(entities, parent_id),
                    ));
                };
                cur = parent_slot;
            } else {
                break;
            }
        }
        while let Some(idx) = chain.pop() {
            let (parent_world, parent_vis) =
                if let Some(parent_id) = entities[idx].parent.as_deref() {
                    let parent_slot = id_to_idx[parent_id];
                    (world_transforms[parent_slot], world_visible[parent_slot])
                } else {
                    (Mat4::IDENTITY, true)
                };
            let world = parent_world * local_transforms[idx];
            if !affine(world) {
                return Err(StageError::new(
                    "SINGULAR_TRANSFORM",
                    format!("entities[{idx}]"),
                    format!(
                        "entity '{}' produced a singular or non-finite world transform",
                        entities[idx].id
                    ),
                    "ensure ancestor and local transforms are finite and invertible",
                ));
            }
            world_transforms[idx] = world;
            world_visible[idx] = parent_vis && entities[idx].visible;
            visit_state[idx] = 2;
        }
    }

    Ok(ResolvedHierarchy {
        world_transforms,
        world_visible,
    })
}

fn validate_hdr_params(intensity: f32, rotation: f32, path: &str) -> Result<(), StageError> {
    if !(intensity.is_finite() && (0.0..=10.0).contains(&intensity)) {
        return Err(StageError::new(
            "INVALID_ENVIRONMENT",
            format!("{path}.intensity"),
            format!("HDR intensity must be in [0.0, 10.0], got {intensity}"),
            "pass an intensity in 0.0..=10.0, e.g. 1.0",
        ));
    }
    if !rotation.is_finite() {
        return Err(StageError::new(
            "INVALID_ENVIRONMENT",
            format!("{path}.rotation"),
            format!("HDR rotation must be finite radians, got {rotation}"),
            "pass a finite rotation angle in radians, e.g. 0.0",
        ));
    }
    Ok(())
}

fn validate_lod_levels(levels: &[(f32, f32)], path: &str) -> Result<(), StageError> {
    for (idx, &(dist, ratio)) in levels.iter().enumerate() {
        if !(dist.is_finite() && dist > 0.0) {
            return Err(StageError::new(
                "INVALID_ARGUMENT",
                format!("{path}[{idx}].distance"),
                format!("LOD distance must be finite and positive, got {dist}"),
                "pass positive distances such as (10.0, 0.4)",
            ));
        }
        validate_simplify_ratio(ratio, &format!("{path}[{idx}].ratio"))?;
    }
    Ok(())
}

struct EvaluatedEntity {
    id: String,
    world_min: Vec3,
    world_max: Vec3,
    local_bounds: Bounds,
    transform: Mat4,
    triangles: usize,
    material: Material,
    proc_tex: Option<(ProceduralTexture, f32)>,
}

fn evaluate_entities(
    entities: &[EntitySpec],
    mesh_overrides: &HashMap<String, Geometry>,
) -> Result<Vec<EvaluatedEntity>, StageError> {
    let hier = resolve_hierarchy(entities)?;
    let mut cache: HashMap<GeometryKey, Geometry> = HashMap::new();
    let mut out = Vec::with_capacity(entities.len());

    for (idx, entity) in entities.iter().enumerate() {
        if !hier.world_visible[idx] {
            continue;
        }
        let path = format!("entities[{idx}]");
        let transform = hier.world_transforms[idx];
        let mat_path = format!("{path}.material");
        let material = entity.material.resolve(&mat_path)?;
        let proc_tex = resolve_procedural_texture(&entity.material, &mat_path)?;
        let owned_decal;
        let geom: &Geometry = if let Some(custom) = mesh_overrides.get(&entity.id) {
            custom
        } else if matches!(entity.shape, ShapeSpec::Decal { .. }) {
            owned_decal =
                build_entity_geometry_for_stage(entities, mesh_overrides, &hier, entity, &path)?;
            &owned_decal
        } else {
            let key = entity_geometry_key(entity);
            match cache.entry(key) {
                std::collections::hash_map::Entry::Occupied(entry) => entry.into_mut(),
                std::collections::hash_map::Entry::Vacant(entry) => {
                    entry.insert(build_entity_geometry(entity, &path)?)
                }
            }
        };

        let (world_min, world_max) = transformed_vertex_aabb(geom, transform);
        out.push(EvaluatedEntity {
            id: entity.id.clone(),
            world_min,
            world_max,
            local_bounds: geom.bounds(),
            transform,
            triangles: geom.indices.len() / 3,
            material,
            proc_tex,
        });
    }
    Ok(out)
}

fn transformed_vertex_aabb(geom: &Geometry, transform: Mat4) -> (Vec3, Vec3) {
    let mut min = Vec3::splat(f32::INFINITY);
    let mut max = Vec3::splat(f32::NEG_INFINITY);
    for v in &geom.vertices {
        let p = transform.transform_point3(Vec3::from_array(v.position));
        min = min.min(p);
        max = max.max(p);
    }
    (min, max)
}

fn build_transform(entity: &EntitySpec, path: &str) -> Result<Mat4, StageError> {
    let pos = Vec3::from_array(entity.at);
    if !pos.is_finite() {
        return Err(StageError::new(
            "SINGULAR_TRANSFORM",
            format!("{path}.at"),
            format!("position contains non-finite coordinates: {:?}", entity.at),
            "provide finite [x, y, z] coordinates",
        ));
    }

    let scale = entity.scale.as_vec3();
    if !(scale.is_finite()
        && scale.x.abs() >= MIN_SCALE_ABS
        && scale.y.abs() >= MIN_SCALE_ABS
        && scale.z.abs() >= MIN_SCALE_ABS)
    {
        return Err(StageError::new(
            "INVALID_SCALE",
            format!("{path}.scale"),
            format!("scale must be finite with non-zero components, got {scale:?}"),
            "use a non-zero uniform scalar (e.g. 1.0) or [sx, sy, sz] with |s| >= 1e-6",
        ));
    }

    if !entity.rot_deg.into_iter().all(f32::is_finite) {
        return Err(StageError::new(
            "SINGULAR_TRANSFORM",
            format!("{path}.rot_deg"),
            format!("rotation contains non-finite angles: {:?}", entity.rot_deg),
            "provide finite Euler degrees [pitch_x, yaw_y, roll_z]",
        ));
    }

    // YXZ Euler convention: apply Z (roll), then X (pitch), then Y (yaw).
    let euler_rot = Quat::from_euler(
        EulerRot::YXZ,
        entity.rot_deg[1].to_radians(),
        entity.rot_deg[0].to_radians(),
        entity.rot_deg[2].to_radians(),
    );

    let rotation = if let Some(target_arr) = entity.look_at {
        let target = Vec3::from_array(target_arr);
        if !target.is_finite() {
            return Err(StageError::new(
                "SINGULAR_TRANSFORM",
                format!("{path}.look_at"),
                format!("look_at target contains non-finite values: {target_arr:?}"),
                "provide a finite [x, y, z] target distinct from entity position",
            ));
        }
        let delta = target - pos;
        if delta.length_squared() < 1e-10 {
            return Err(StageError::new(
                "SINGULAR_TRANSFORM",
                format!("{path}.look_at"),
                format!(
                    "look_at target {target_arr:?} coincides with entity position {:?}",
                    entity.at
                ),
                "choose a look_at target distinct from the entity's `at` position",
            ));
        }
        let forward = delta.normalize();
        let up_ref = if forward.y.abs() > 0.999 {
            Vec3::Z
        } else {
            Vec3::Y
        };
        let right = up_ref.cross(forward).normalize();
        let up = forward.cross(right);
        let look_rot = Quat::from_mat3(&Mat3::from_cols(right, up, forward));
        look_rot * euler_rot
    } else {
        euler_rot
    };

    let matrix = Mat4::from_scale_rotation_translation(scale, rotation, pos);
    if !affine(matrix) {
        return Err(StageError::new(
            "SINGULAR_TRANSFORM",
            path,
            format!(
                "entity '{}' produced a singular or non-finite transform",
                entity.id
            ),
            "ensure position, rotation, and non-zero scale produce an invertible transform",
        ));
    }
    Ok(matrix)
}

fn validate_entity(entity: &EntitySpec, path: &str) -> Result<(), StageError> {
    if entity.id.trim().is_empty() {
        return Err(StageError::new(
            "INVALID_ID",
            format!("{path}.id"),
            "entity id must be non-empty",
            "assign a unique non-empty string id such as \"hero\"",
        ));
    }
    if let Some(parent_id) = &entity.parent {
        if parent_id.trim().is_empty() {
            return Err(StageError::new(
                "INVALID_ID",
                format!("{path}.parent"),
                "parent entity id must be non-empty",
                "omit parent or pass a valid parent entity id",
            ));
        }
        if parent_id == &entity.id {
            return Err(StageError::new(
                "CYCLE_DETECTED",
                format!("{path}.parent"),
                format!("entity '{}' cannot be its own parent", entity.id),
                "set parent to a different entity id or clear parent",
            ));
        }
    }
    entity.shape.validate(&format!("{path}.shape"))?;
    for (idx, modifier) in entity.modifiers.iter().enumerate() {
        modifier.validate(&format!("{path}.modifiers[{idx}]"))?;
    }
    validate_lod_levels(&entity.lod_distances, &format!("{path}.lod_distances"))?;
    let _ = build_transform(entity, path)?;
    let _ = entity.material.resolve(&format!("{path}.material"))?;
    Ok(())
}

fn validate_camera(camera: CameraSpec, path: &str) -> Result<(), StageError> {
    match camera {
        CameraSpec::AutoFrame {
            yaw_deg,
            pitch_deg,
            fill,
        } => {
            if !(yaw_deg.is_finite()
                && pitch_deg.is_finite()
                && (-89.5..=89.5).contains(&pitch_deg))
            {
                return Err(StageError::new(
                    "CAMERA_DEGENERATE",
                    path,
                    format!(
                        "auto_frame angles must be finite with pitch_deg in [-89.5, 89.5], got yaw={yaw_deg}, pitch={pitch_deg}"
                    ),
                    "keep yaw_deg finite and pitch_deg between -89 and 89 degrees",
                ));
            }
            if !(fill.is_finite() && (0.05..=0.98).contains(&fill)) {
                return Err(StageError::new(
                    "CAMERA_DEGENERATE",
                    format!("{path}.fill"),
                    format!("auto_frame fill must be in [0.05, 0.98], got {fill}"),
                    "set fill to a value such as 0.72",
                ));
            }
        }
        CameraSpec::Orbit {
            yaw_deg,
            pitch_deg,
            distance,
        } => {
            if !(yaw_deg.is_finite() && pitch_deg.is_finite()) {
                return Err(StageError::new(
                    "CAMERA_DEGENERATE",
                    path,
                    format!("orbit angles must be finite, got yaw={yaw_deg}, pitch={pitch_deg}"),
                    "provide finite yaw_deg and pitch_deg values",
                ));
            }
            if !(distance.is_finite() && distance > 0.0) {
                return Err(StageError::new(
                    "CAMERA_DEGENERATE",
                    format!("{path}.distance"),
                    format!("orbit distance must be finite and positive, got {distance}"),
                    "set distance > 0.0 (1.0 frames the full scene)",
                ));
            }
        }
        CameraSpec::LookAt {
            eye,
            target,
            fov_deg,
        } => {
            let eye_v = Vec3::from_array(eye);
            let target_v = Vec3::from_array(target);
            if !(eye_v.is_finite() && target_v.is_finite()) {
                return Err(StageError::new(
                    "CAMERA_DEGENERATE",
                    path,
                    format!("look_at eye ({eye:?}) and target ({target:?}) must be finite"),
                    "provide finite 3D coordinates for eye and target",
                ));
            }
            if eye_v.distance_squared(target_v) < 1e-10 {
                return Err(StageError::new(
                    "CAMERA_DEGENERATE",
                    path,
                    format!("look_at eye {eye:?} and target {target:?} coincide"),
                    "separate eye and target by at least 1e-4 units",
                ));
            }
            if !(fov_deg.is_finite() && fov_deg > 1.0 && fov_deg < 179.0) {
                return Err(StageError::new(
                    "CAMERA_DEGENERATE",
                    format!("{path}.fov_deg"),
                    format!("look_at fov_deg must be in (1.0, 179.0), got {fov_deg}"),
                    "use a standard vertical FOV such as 38.0 or 45.0 degrees",
                ));
            }
        }
    }
    Ok(())
}

fn validate_ray(origin: [f32; 3], dir: [f32; 3], path: &str) -> Result<(Vec3, Vec3), StageError> {
    let o = Vec3::from_array(origin);
    let d = Vec3::from_array(dir);
    if !(o.is_finite() && d.is_finite()) {
        return Err(StageError::new(
            "INVALID_RAY",
            path,
            format!("ray origin ({origin:?}) and direction ({dir:?}) must be finite"),
            "provide finite 3D vectors for origin and direction",
        ));
    }
    if d.length_squared() <= 1e-12 {
        return Err(StageError::new(
            "INVALID_RAY",
            path,
            format!("ray direction must be non-zero, got {dir:?}"),
            "provide a non-zero direction vector such as [0.0, 0.0, -1.0]",
        ));
    }
    Ok((o, d.normalize()))
}

fn validate_environment(env: &EnvironmentConfig, path: &str) -> Result<(), StageError> {
    env.validate().map_err(|err| {
        StageError::new(
            "INVALID_ENVIRONMENT",
            path,
            err.to_string(),
            format!(
                "verify lights (<= {MAX_SCENE_LIGHTS}), shadow_cascades (1|3), ssr_intensity (0..=1), bloom_mip_levels (1..=5), non-negative colors/exposure/bloom/fog, IBL preset in 0..=3, and linear fog far > near"
            ),
        )
    })
}

fn validate_spec(spec: &SceneSpec) -> Result<(), StageError> {
    validate_camera(spec.camera, "camera")?;
    validate_environment(&spec.environment, "environment")?;
    for (&slot, graph) in &spec.custom_shaders {
        validate_custom_shader_graph(slot, graph, &format!("custom_shaders[{slot}]"))?;
    }
    if let Some(ref post) = spec.post_shader {
        validate_post_shader_graph(post, "post_shader")?;
    }
    let mut seen = HashSet::with_capacity(spec.entities.len());
    for (idx, entity) in spec.entities.iter().enumerate() {
        let path = format!("entities[{idx}]");
        validate_entity(entity, &path)?;
        if let ShapeSpec::Decal { target, .. } = &entity.shape
            && target == &entity.id
        {
            return Err(StageError::new(
                "INVALID_ARGUMENT",
                format!("{path}.shape.target"),
                format!("decal entity '{}' cannot target itself", entity.id),
                "reference a different target entity id",
            ));
        }
        if !seen.insert(entity.id.as_str()) {
            return Err(StageError::new(
                "DUPLICATE_ID",
                format!("{path}.id"),
                format!("duplicate entity id '{}'", entity.id),
                "give every entity a unique id or update the existing entity with Move/Scale/SetMaterial",
            ));
        }
    }
    let _ = resolve_hierarchy(&spec.entities)?;
    Ok(())
}

fn available_ids_hint(spec: &SceneSpec, missing: &str) -> String {
    if spec.entities.is_empty() {
        format!("stage is empty; spawn '{missing}' first")
    } else {
        let ids: Vec<&str> = spec.entities.iter().map(|e| e.id.as_str()).collect();
        format!("use an existing id ({ids:?}) or spawn '{missing}' first")
    }
}

fn find_entity_mut<'a>(
    spec: &'a mut SceneSpec,
    id: &str,
    path: &str,
) -> Result<&'a mut EntitySpec, StageError> {
    let hint = available_ids_hint(spec, id);
    spec.entities
        .iter_mut()
        .find(|e| e.id == id)
        .ok_or_else(|| {
            StageError::new(
                "UNKNOWN_ENTITY",
                format!("{path}.id"),
                format!("no entity found with id '{id}'"),
                hint,
            )
        })
}

fn apply_remove_op(
    spec: &mut SceneSpec,
    meshes: &mut HashMap<String, Geometry>,
    id: &str,
    path: &str,
) -> Result<(), StageError> {
    let Some(pos) = spec.entities.iter().position(|e| e.id == id) else {
        return Err(StageError::new(
            "UNKNOWN_ENTITY",
            format!("{path}.id"),
            format!("cannot remove unknown entity '{id}'"),
            available_ids_hint(spec, id),
        ));
    };
    spec.entities.remove(pos);
    meshes.remove(id);
    for child in &mut spec.entities {
        if child.parent.as_deref() == Some(id) {
            child.parent = None;
        }
    }
    Ok(())
}

fn apply_single_op(
    spec: &mut SceneSpec,
    meshes: &mut HashMap<String, Geometry>,
    hdr_env: &mut Option<(Texture, TextureSampler)>,
    ibl_prefilter: &mut Option<IblPrefilter>,
    op: &StageOp,
    path: &str,
) -> Result<(), StageError> {
    match op {
        StageOp::Spawn(entity) => {
            validate_entity(entity, path)?;
            if spec.entities.iter().any(|e| e.id == entity.id) {
                return Err(StageError::new(
                    "DUPLICATE_ID",
                    format!("{path}.id"),
                    format!("entity '{}' already exists", entity.id),
                    "choose a new unique id or remove/update the existing entity",
                ));
            }
            spec.entities.push(entity.clone());
        }
        StageOp::Move { id, at } => {
            let entity = find_entity_mut(spec, id, path)?;
            entity.at = *at;
            validate_entity(entity, path)?;
        }
        StageOp::RotateDeg { id, rot_deg } => {
            let entity = find_entity_mut(spec, id, path)?;
            entity.rot_deg = *rot_deg;
            entity.look_at = None;
            validate_entity(entity, path)?;
        }
        StageOp::Scale { id, scale } => {
            let entity = find_entity_mut(spec, id, path)?;
            entity.scale = *scale;
            validate_entity(entity, path)?;
        }
        StageOp::LookAt { id, target } => {
            let entity = find_entity_mut(spec, id, path)?;
            entity.look_at = Some(*target);
            entity.rot_deg = [0.0, 0.0, 0.0];
            validate_entity(entity, path)?;
        }
        StageOp::SetMaterial { id, material } => {
            let entity = find_entity_mut(spec, id, path)?;
            entity.material = material.clone();
            validate_entity(entity, path)?;
        }
        StageOp::Parent { id, parent } => {
            let entity = find_entity_mut(spec, id, path)?;
            entity.parent.clone_from(parent);
            validate_entity(entity, path)?;
        }
        StageOp::Visible { id, visible } => {
            find_entity_mut(spec, id, path)?.visible = *visible;
        }
        StageOp::SetLight { light } => spec.light = *light,
        StageOp::SetCamera { camera } => {
            validate_camera(*camera, path)?;
            spec.camera = *camera;
        }
        StageOp::Focus {
            id,
            fill,
            yaw_deg,
            pitch_deg,
        } => apply_focus_op(spec, meshes, id, *fill, *yaw_deg, *pitch_deg, path)?,
        StageOp::Remove { id } => apply_remove_op(spec, meshes, id, path)?,
        StageOp::SetEnvironment { .. }
        | StageOp::AddLight { .. }
        | StageOp::ClearLights
        | StageOp::ClipPlanes { .. }
        | StageOp::HdrStudio { .. }
        | StageOp::ShadowSize { .. }
        | StageOp::AreaLight { .. }
        | StageOp::ShadowCascades { .. }
        | StageOp::PointShadow { .. }
        | StageOp::Ssr { .. }
        | StageOp::Oit { .. }
        | StageOp::BloomMipLevels { .. }
        | StageOp::SetCustomShader { .. }
        | StageOp::ClearCustomShader { .. }
        | StageOp::SetPostShader { .. } => apply_env_op(spec, hdr_env, ibl_prefilter, op, path)?,
    }
    Ok(())
}

fn apply_env_op(
    spec: &mut SceneSpec,
    hdr_env: &mut Option<(Texture, TextureSampler)>,
    ibl_prefilter: &mut Option<IblPrefilter>,
    op: &StageOp,
    path: &str,
) -> Result<(), StageError> {
    match op {
        StageOp::SetEnvironment { environment } => {
            validate_environment(environment, path)?;
            if environment.hdr_env_texture.is_none() {
                *hdr_env = None;
                *ibl_prefilter = None;
                spec.hdr_studio = false;
            }
            spec.environment = environment.clone();
        }
        StageOp::AddLight { light } => append_validated_light(spec, *light, path)?,
        StageOp::ClearLights => spec.environment.lights.clear(),
        StageOp::ClipPlanes { planes } => {
            let mut env = spec.environment.clone();
            env.clip_planes.clone_from(planes);
            validate_environment(&env, path)?;
            spec.environment = env;
        }
        StageOp::HdrStudio {
            intensity,
            rotation,
        } => {
            validate_hdr_params(*intensity, *rotation, path)?;
            let studio = generate_studio_hdr(128, 64);
            *hdr_env = Some(studio.to_rgbm_texture_with_sampler());
            *ibl_prefilter = Some(studio.build_pmrem_atlas(128, 64, PMREM_MIPS));
            spec.hdr_studio = true;
            spec.environment.hdr_env_texture = Some(0);
            spec.environment.hdr_env_intensity = *intensity;
            spec.environment.hdr_env_rotation = *rotation;
        }
        StageOp::ShadowSize { size } => {
            let mut env = spec.environment.clone();
            env.shadow_map_size = *size;
            validate_environment(&env, path)?;
            spec.environment = env;
        }
        StageOp::AreaLight {
            position,
            direction,
            right,
            up,
            width,
            height,
            color,
            intensity,
        } => {
            let (r, u) = area_light_basis(*direction, *right, *up);
            let light = SceneLight::rect_area(
                *position, *direction, r, u, *width, *height, *color, *intensity,
            );
            append_validated_light(spec, light, path)?;
        }
        StageOp::ShadowCascades { count } => {
            let mut env = spec.environment.clone();
            env.shadow_cascades = *count;
            validate_environment(&env, path)?;
            spec.environment = env;
        }
        StageOp::PointShadow { index } => {
            let mut env = spec.environment.clone();
            env.point_shadow_index = *index;
            validate_environment(&env, path)?;
            spec.environment = env;
        }
        StageOp::Ssr {
            intensity,
            max_steps,
        } => {
            let mut env = spec.environment.clone();
            env.ssr_intensity = *intensity;
            if let Some(steps) = *max_steps {
                env.ssr_max_steps = steps;
            }
            validate_environment(&env, path)?;
            spec.environment = env;
        }
        StageOp::Oit { enabled } => spec.environment.oit_enabled = *enabled,
        StageOp::BloomMipLevels { levels } => {
            let mut env = spec.environment.clone();
            env.bloom_mip_levels = *levels;
            validate_environment(&env, path)?;
            spec.environment = env;
        }
        StageOp::SetCustomShader { slot, graph } => {
            validate_custom_shader_graph(*slot, graph, path)?;
            spec.custom_shaders.insert(*slot, graph.clone());
        }
        StageOp::ClearCustomShader { slot } => {
            spec.custom_shaders.remove(slot);
        }
        StageOp::SetPostShader { graph } => {
            if let Some(g) = graph {
                validate_post_shader_graph(g, path)?;
            }
            spec.post_shader.clone_from(graph);
        }
        _ => {}
    }
    Ok(())
}

fn append_validated_light(
    spec: &mut SceneSpec,
    light: SceneLight,
    path: &str,
) -> Result<(), StageError> {
    light.validate().map_err(|err| {
        StageError::new(
            "INVALID_ENVIRONMENT",
            format!("{path}.light"),
            err.to_string(),
            "provide valid finite light parameters with non-zero direction and positive range/cone/area",
        )
    })?;
    if spec.environment.lights.len() >= MAX_SCENE_LIGHTS {
        return Err(StageError::new(
            "INVALID_ENVIRONMENT",
            format!("{path}.light"),
            format!("too many scene lights (max {MAX_SCENE_LIGHTS})"),
            format!("limit dynamic lights to {MAX_SCENE_LIGHTS} or call ClearLights first"),
        ));
    }
    spec.environment.lights.push(light);
    Ok(())
}

fn apply_focus_op(
    spec: &mut SceneSpec,
    meshes: &HashMap<String, Geometry>,
    id: &str,
    fill: f32,
    yaw_deg: f32,
    pitch_deg: f32,
    path: &str,
) -> Result<(), StageError> {
    validate_camera(
        CameraSpec::AutoFrame {
            yaw_deg,
            pitch_deg,
            fill,
        },
        path,
    )?;
    let Some(pos) = spec.entities.iter().position(|e| e.id == id) else {
        return Err(StageError::new(
            "UNKNOWN_ENTITY",
            format!("{path}.id"),
            format!("cannot focus unknown entity '{id}'"),
            available_ids_hint(spec, id),
        ));
    };
    let hier = resolve_hierarchy(&spec.entities)?;
    let entity = &spec.entities[pos];
    let transform = hier.world_transforms[pos];
    let owned_geom;
    let geom = if let Some(custom) = meshes.get(id) {
        custom
    } else {
        owned_geom = build_entity_geometry_for_stage(&spec.entities, meshes, &hier, entity, path)?;
        &owned_geom
    };
    let (world_min, world_max) = transformed_vertex_aabb(geom, transform);
    let (eye, target) = frame_aabb_eye_target(
        world_min,
        world_max,
        yaw_deg,
        pitch_deg,
        fill,
        DEFAULT_FOV_DEG,
        1.0,
    );
    spec.camera = CameraSpec::LookAt {
        eye: eye.to_array(),
        target: target.to_array(),
        fov_deg: DEFAULT_FOV_DEG,
    };
    Ok(())
}

fn aabb_corners(min: Vec3, max: Vec3) -> [Vec3; 8] {
    [
        Vec3::new(min.x, min.y, min.z),
        Vec3::new(max.x, min.y, min.z),
        Vec3::new(min.x, max.y, min.z),
        Vec3::new(max.x, max.y, min.z),
        Vec3::new(min.x, min.y, max.z),
        Vec3::new(max.x, min.y, max.z),
        Vec3::new(min.x, max.y, max.z),
        Vec3::new(max.x, max.y, max.z),
    ]
}

fn frame_aabb_eye_target(
    world_min: Vec3,
    world_max: Vec3,
    yaw_deg: f32,
    pitch_deg: f32,
    fill: f32,
    fov_deg: f32,
    aspect: f32,
) -> (Vec3, Vec3) {
    let target = (world_min + world_max) * 0.5;
    let half = (world_max - world_min) * 0.5;
    let radius = half.length().max(1e-3);

    let yaw = yaw_deg.to_radians();
    let pitch = pitch_deg.to_radians().clamp(-1.55, 1.55);
    let direction = Vec3::new(
        yaw.sin() * pitch.cos(),
        pitch.sin(),
        yaw.cos() * pitch.cos(),
    )
    .normalize();

    let fwd = -direction;
    let up_ref = if fwd.y.abs() > 0.999 {
        Vec3::Z
    } else {
        Vec3::Y
    };
    let right = fwd.cross(up_ref).normalize();
    let up = right.cross(fwd);

    let tan_half_y = (fov_deg.to_radians() * 0.5).tan();
    let tan_half_x = tan_half_y * aspect;

    let corners = aabb_corners(world_min, world_max);
    let mut rel_corners = [(0.0_f32, 0.0_f32, 0.0_f32); 8];
    let mut lo = radius * 0.25;
    let mut hi = lo;
    for (slot, corner) in rel_corners.iter_mut().zip(corners) {
        let rel = corner - target;
        let rx = rel.dot(right);
        let ry = rel.dot(up);
        let rz = rel.dot(fwd);
        *slot = (rx, ry, rz);
        let clear = -rz + radius * 0.25;
        let bound_x = rx.abs() / (fill * tan_half_x) - rz;
        let bound_y = ry.abs() / (fill * tan_half_y) - rz;
        lo = lo.max(clear);
        hi = hi.max(clear).max(bound_x).max(bound_y);
    }

    let fits = |d: f32| -> bool {
        let mut min_x = f32::INFINITY;
        let mut max_x = f32::NEG_INFINITY;
        let mut min_y = f32::INFINITY;
        let mut max_y = f32::NEG_INFINITY;
        for (rx, ry, rz) in rel_corners {
            let depth = d + rz;
            if depth <= 1e-5 {
                return false;
            }
            let nx = rx / (depth * tan_half_x);
            let ny = ry / (depth * tan_half_y);
            min_x = min_x.min(nx);
            max_x = max_x.max(nx);
            min_y = min_y.min(ny);
            max_y = max_y.max(ny);
        }
        let span_x = (max_x - min_x) * 0.5;
        let span_y = (max_y - min_y) * 0.5;
        let max_abs = min_x
            .abs()
            .max(max_x.abs())
            .max(min_y.abs())
            .max(max_y.abs());
        span_x <= fill && span_y <= fill && max_abs <= 0.98
    };

    while !fits(hi) {
        hi *= 2.0;
    }
    let distance = if fits(lo) {
        lo
    } else {
        for _ in 0..24 {
            let mid = 0.5 * (lo + hi);
            if fits(mid) {
                hi = mid;
            } else {
                lo = mid;
            }
        }
        hi
    };

    let eye = target + direction * distance;
    (eye, target)
}

fn compute_camera_eye_target_fov(
    camera: CameraSpec,
    entities: &[EvaluatedEntity],
    aspect: f32,
) -> Result<(Vec3, Vec3, f32), StageError> {
    validate_camera(camera, "camera")?;

    let (scene_min, scene_max) = if entities.is_empty() {
        (Vec3::splat(-1.0), Vec3::splat(1.0))
    } else {
        let mut lo = Vec3::splat(f32::INFINITY);
        let mut hi = Vec3::splat(f32::NEG_INFINITY);
        for item in entities {
            lo = lo.min(item.world_min);
            hi = hi.max(item.world_max);
        }
        (lo, hi)
    };

    let (eye, target, fov_deg) = match camera {
        CameraSpec::AutoFrame {
            yaw_deg,
            pitch_deg,
            fill,
        } => {
            let (eye, target) = frame_aabb_eye_target(
                scene_min,
                scene_max,
                yaw_deg,
                pitch_deg,
                fill,
                DEFAULT_FOV_DEG,
                aspect,
            );
            (eye, target, DEFAULT_FOV_DEG)
        }
        CameraSpec::Orbit {
            yaw_deg,
            pitch_deg,
            distance,
        } => {
            let bounds = if entities.is_empty() {
                Bounds {
                    center: Vec3::ZERO,
                    half: Vec3::ONE,
                }
            } else {
                let mut lo = Vec3::splat(f32::INFINITY);
                let mut hi = Vec3::splat(f32::NEG_INFINITY);
                for item in entities {
                    let c = item.transform.transform_point3(item.local_bounds.center);
                    let e = Mat3::from_mat4(item.transform).abs() * item.local_bounds.half;
                    lo = lo.min(c - e);
                    hi = hi.max(c + e);
                }
                Bounds {
                    center: (hi + lo) * 0.5,
                    half: (hi - lo) * 0.5,
                }
            };
            let yaw = yaw_deg.to_radians();
            let pitch = pitch_deg.to_radians().clamp(-1.55, 1.55);
            let direction = Vec3::new(
                yaw.sin() * pitch.cos(),
                pitch.sin(),
                yaw.cos() * pitch.cos(),
            );
            let radius = bounds.half.length().max(0.0001);
            let fit = bounds.half.max_element().max(radius * 0.68);
            let dist = fit / (0.79 * (ORBIT_FOV_RAD * 0.5).tan() * aspect.min(1.0))
                * distance.clamp(0.05, 25.0);
            let eye = bounds.center + direction * dist;
            (eye, bounds.center, ORBIT_FOV_RAD.to_degrees())
        }
        CameraSpec::LookAt {
            eye,
            target,
            fov_deg,
        } => (Vec3::from_array(eye), Vec3::from_array(target), fov_deg),
    };

    if !(eye.is_finite() && target.is_finite() && eye.distance_squared(target) >= 1e-10) {
        return Err(StageError::new(
            "CAMERA_DEGENERATE",
            "camera",
            "camera produced degenerate eye/target coordinates",
            "ensure eye and target are finite and distinct",
        ));
    }
    Ok((eye, target, fov_deg))
}

fn compute_camera_vp(
    camera: CameraSpec,
    entities: &[EvaluatedEntity],
    aspect: f32,
) -> Result<(Mat4, Vec3), StageError> {
    validate_camera(camera, "camera")?;

    let (scene_min, scene_max) = if entities.is_empty() {
        (Vec3::splat(-1.0), Vec3::splat(1.0))
    } else {
        let mut lo = Vec3::splat(f32::INFINITY);
        let mut hi = Vec3::splat(f32::NEG_INFINITY);
        for item in entities {
            lo = lo.min(item.world_min);
            hi = hi.max(item.world_max);
        }
        (lo, hi)
    };

    let (vp, eye) = match camera {
        CameraSpec::AutoFrame {
            yaw_deg,
            pitch_deg,
            fill,
        } => {
            let (eye, target) = frame_aabb_eye_target(
                scene_min,
                scene_max,
                yaw_deg,
                pitch_deg,
                fill,
                DEFAULT_FOV_DEG,
                aspect,
            );
            let vp = look_at_vp(eye, target, DEFAULT_FOV_DEG, aspect, scene_min, scene_max);
            (vp, eye)
        }
        CameraSpec::Orbit {
            yaw_deg,
            pitch_deg,
            distance,
        } => {
            // Exact match to renderer Frame::new orbit math and Scene::extent bounds.
            let bounds = if entities.is_empty() {
                Bounds {
                    center: Vec3::ZERO,
                    half: Vec3::ONE,
                }
            } else {
                let mut lo = Vec3::splat(f32::INFINITY);
                let mut hi = Vec3::splat(f32::NEG_INFINITY);
                for item in entities {
                    let c = item.transform.transform_point3(item.local_bounds.center);
                    let e = Mat3::from_mat4(item.transform).abs() * item.local_bounds.half;
                    lo = lo.min(c - e);
                    hi = hi.max(c + e);
                }
                Bounds {
                    center: (hi + lo) * 0.5,
                    half: (hi - lo) * 0.5,
                }
            };
            let yaw = yaw_deg.to_radians();
            let pitch = pitch_deg.to_radians().clamp(-1.55, 1.55);
            let direction = Vec3::new(
                yaw.sin() * pitch.cos(),
                pitch.sin(),
                yaw.cos() * pitch.cos(),
            );
            let radius = bounds.half.length().max(0.0001);
            let fit = bounds.half.max_element().max(radius * 0.68);
            let dist = fit / (0.79 * (ORBIT_FOV_RAD * 0.5).tan() * aspect.min(1.0))
                * distance.clamp(0.05, 25.0);
            let eye = bounds.center + direction * dist;
            let near = (dist - radius * 1.05).max(radius * 0.001);
            let far = dist + radius * 2.5;
            let vp = Mat4::perspective_rh(ORBIT_FOV_RAD, aspect, near, far)
                * Mat4::look_at_rh(eye, bounds.center, Vec3::Y);
            (vp, eye)
        }
        CameraSpec::LookAt {
            eye,
            target,
            fov_deg,
        } => {
            let eye_v = Vec3::from_array(eye);
            let target_v = Vec3::from_array(target);
            let vp = look_at_vp(eye_v, target_v, fov_deg, aspect, scene_min, scene_max);
            (vp, eye_v)
        }
    };

    if !(eye.is_finite() && vp.is_finite() && vp.inverse().is_finite()) {
        return Err(StageError::new(
            "CAMERA_DEGENERATE",
            "camera",
            "camera produced a non-invertible or non-finite view-projection matrix",
            "check eye, target, fov_deg, and viewport aspect",
        ));
    }

    Ok((vp, eye))
}

fn look_at_vp(
    eye: Vec3,
    target: Vec3,
    fov_deg: f32,
    aspect: f32,
    scene_min: Vec3,
    scene_max: Vec3,
) -> Mat4 {
    let dir = (target - eye).normalize();
    let up = if dir.y.abs() > 0.999 {
        Vec3::Z
    } else {
        Vec3::Y
    };
    let dist = eye.distance(target);
    let max_corner_dist = aabb_corners(scene_min, scene_max)
        .into_iter()
        .map(|c| eye.distance(c))
        .fold(dist, f32::max);
    let near = (dist * 0.01).clamp(1e-4, 0.25);
    let far = (max_corner_dist * 2.5).max(dist * 10.0).max(near + 100.0);
    Mat4::perspective_rh(fov_deg.to_radians(), aspect, near, far)
        * Mat4::look_at_rh(eye, target, up)
}

fn collect_entity_diagnostics(
    item: &EvaluatedEntity,
    eye: Vec3,
    proj: &AabbProjection,
    diagnostics: &mut Vec<Diagnostic>,
) {
    let inside_aabb = eye.x >= item.world_min.x
        && eye.x <= item.world_max.x
        && eye.y >= item.world_min.y
        && eye.y <= item.world_max.y
        && eye.z >= item.world_min.z
        && eye.z <= item.world_max.z;

    if inside_aabb {
        diagnostics.push(Diagnostic {
            code: "CAMERA_INSIDE_BOUNDS",
            severity: Severity::Error,
            entity: Some(item.id.clone()),
            message: format!("camera eye {eye:?} lies inside entity '{}' bounds", item.id),
            fix: format!(
                "move camera outside [{:?}, {:?}] or apply Focus on '{}'",
                item.world_min.to_array(),
                item.world_max.to_array(),
                item.id
            ),
        });
    }

    if proj.behind_camera {
        diagnostics.push(Diagnostic {
            code: "BEHIND_CAMERA",
            severity: Severity::Error,
            entity: Some(item.id.clone()),
            message: format!("entity '{}' is completely behind the camera", item.id),
            fix: format!(
                "apply StageOp::Focus on '{}' or switch camera mode to auto_frame",
                item.id
            ),
        });
        return;
    }

    if !proj.in_view {
        diagnostics.push(Diagnostic {
            code: "OFFSCREEN_ENTITY",
            severity: Severity::Error,
            entity: Some(item.id.clone()),
            message: format!("entity '{}' falls outside the viewport frustum", item.id),
            fix: format!(
                "apply StageOp::Focus on '{}' or move it toward the camera target",
                item.id
            ),
        });
        return;
    }

    if proj.clipped {
        diagnostics.push(Diagnostic {
            code: "CLIPPED_SUBJECT",
            severity: Severity::Warn,
            entity: Some(item.id.clone()),
            message: format!(
                "entity '{}' is partially clipped by the viewport edges or near plane",
                item.id
            ),
            fix: format!(
                "pull the camera back or apply StageOp::Focus on '{}' with fill <= 0.8",
                item.id
            ),
        });
    }
    if proj.coverage_pct < TINY_COVERAGE_PCT {
        diagnostics.push(Diagnostic {
            code: "TINY_SUBJECT",
            severity: Severity::Warn,
            entity: Some(item.id.clone()),
            message: format!(
                "entity '{}' covers only {:.2}% of the viewport",
                item.id, proj.coverage_pct
            ),
            fix: format!(
                "scale up '{}' or apply StageOp::Focus to bring it closer",
                item.id
            ),
        });
    }
    if proj.coverage_pct > OVERSIZED_COVERAGE_PCT {
        diagnostics.push(Diagnostic {
            code: "OVERSIZED_SUBJECT",
            severity: Severity::Warn,
            entity: Some(item.id.clone()),
            message: format!(
                "entity '{}' covers {:.1}% of the viewport",
                item.id, proj.coverage_pct
            ),
            fix: format!(
                "move camera farther back or apply StageOp::Focus on '{}' with fill ~0.7",
                item.id
            ),
        });
    }
}

struct AabbProjection {
    screen_box: Option<[f32; 4]>,
    coverage_pct: f32,
    in_view: bool,
    clipped: bool,
    behind_camera: bool,
}

const AABB_EDGES: [(usize, usize); 12] = [
    (0, 1),
    (2, 3),
    (4, 5),
    (6, 7),
    (0, 2),
    (1, 3),
    (4, 6),
    (5, 7),
    (0, 4),
    (1, 5),
    (2, 6),
    (3, 7),
];

fn clip_to_screen(c: Vec4) -> [f32; 2] {
    let inv_w = 1.0 / c.w;
    let ndc_x = c.x * inv_w;
    let ndc_y = c.y * inv_w;
    [(ndc_x + 1.0) * 0.5, (1.0 - ndc_y) * 0.5]
}

fn project_aabb(world_min: Vec3, world_max: Vec3, vp: Mat4) -> AabbProjection {
    let corners = aabb_corners(world_min, world_max);
    let clips = corners.map(|p| vp * Vec4::new(p.x, p.y, p.z, 1.0));

    if clips.iter().all(|c| c.w <= MIN_CLIP_W) {
        return AabbProjection {
            screen_box: None,
            coverage_pct: 0.0,
            in_view: false,
            clipped: false,
            behind_camera: true,
        };
    }

    if clips.iter().all(|c| c.z > c.w && c.w > MIN_CLIP_W) {
        return AabbProjection {
            screen_box: None,
            coverage_pct: 0.0,
            in_view: false,
            clipped: false,
            behind_camera: false,
        };
    }

    let mut min_x = f32::INFINITY;
    let mut min_y = f32::INFINITY;
    let mut max_x = f32::NEG_INFINITY;
    let mut max_y = f32::NEG_INFINITY;
    let mut any_point = false;
    let mut clipped_near = false;

    let mut include_point = |c: Vec4| {
        if c.w > MIN_CLIP_W {
            let [sx, sy] = clip_to_screen(c);
            min_x = min_x.min(sx);
            min_y = min_y.min(sy);
            max_x = max_x.max(sx);
            max_y = max_y.max(sy);
            any_point = true;
        }
    };

    for c in clips {
        if c.w > MIN_CLIP_W && c.z >= 0.0 {
            include_point(c);
        } else {
            clipped_near = true;
        }
    }

    // Clip AABB edges against the WebGPU z = 0 near plane in homogeneous clip space.
    for (i, j) in AABB_EDGES {
        let a = clips[i];
        let b = clips[j];
        let a_in = a.w > MIN_CLIP_W && a.z >= 0.0;
        let b_in = b.w > MIN_CLIP_W && b.z >= 0.0;
        if a_in != b_in {
            let denom = b.z - a.z;
            if denom.abs() > 1e-12 {
                let t = (-a.z / denom).clamp(0.0, 1.0);
                include_point(a.lerp(b, t));
            }
        }
    }

    if !any_point || max_x <= 0.0 || min_x >= 1.0 || max_y <= 0.0 || min_y >= 1.0 {
        return AabbProjection {
            screen_box: None,
            coverage_pct: 0.0,
            in_view: false,
            clipped: false,
            behind_camera: false,
        };
    }

    let cx0 = min_x.clamp(0.0, 1.0);
    let cy0 = min_y.clamp(0.0, 1.0);
    let cx1 = max_x.clamp(0.0, 1.0);
    let cy1 = max_y.clamp(0.0, 1.0);
    let w = (cx1 - cx0).max(0.0);
    let h = (cy1 - cy0).max(0.0);
    let in_view = w > 1e-6 && h > 1e-6;
    let clipped = in_view
        && (clipped_near
            || min_x < -1e-4
            || min_y < -1e-4
            || max_x > 1.0 + 1e-4
            || max_y > 1.0 + 1e-4);

    AabbProjection {
        screen_box: if in_view {
            Some([cx0, cy0, cx1, cy1])
        } else {
            None
        },
        coverage_pct: w * h * 100.0,
        in_view,
        clipped,
        behind_camera: false,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn json_roundtrip_and_fluent_builder_compile_valid_scene_and_world() {
        let json = r##"{
            "light": "sunset",
            "camera": { "mode": "auto_frame", "yaw_deg": 24.0, "pitch_deg": 18.0, "fill": 0.72 },
            "entities": [
                {
                    "id": "floor",
                    "shape": { "type": "plane", "width": 6.0, "depth": 6.0 },
                    "at": [0.0, 0.0, 0.0],
                    "material": "clay"
                },
                {
                    "id": "hero",
                    "shape": { "type": "box", "size": [1.0, 1.4, 1.0] },
                    "at": [0.0, 0.7, 0.0],
                    "rot_deg": [0.0, 30.0, 0.0],
                    "scale": 1.0,
                    "material": "gold"
                },
                {
                    "id": "orb",
                    "shape": { "type": "sphere", "radius": 0.4 },
                    "at": [1.4, 0.4, 0.4],
                    "scale": [1.0, 1.2, 1.0],
                    "material": { "preset": "metal", "color": "#ff6633", "roughness": 0.25 }
                }
            ]
        }"##;

        let mut stage = Stage::from_json(json).expect("valid stage JSON");
        assert_eq!(stage.spec().light.as_u32(), 1);
        assert_eq!(stage.spec().entities.len(), 3);

        stage
            .spawn(
                EntitySpec::new("ring", ShapeSpec::torus(0.5, 0.12))
                    .at([-1.2, 0.5, 0.2])
                    .material(MaterialPreset::Chrome),
            )
            .expect("spawn ring");

        let serialized = stage.to_json().expect("serialize");
        let reparsed = Stage::from_json(&serialized).expect("reparse");
        assert_eq!(stage, reparsed);

        let scene = stage.scene_snapshot().expect("scene_snapshot");
        scene.validate().expect("scene validates");
        assert_eq!(scene.instances.len(), 4);

        let world = stage.world().expect("world");
        assert_eq!(world.scene().instances.len(), 4);

        let report = stage.inspect([1280, 720]).expect("inspect");
        assert_eq!(report.entity_count, 4);
        assert!(
            !report.has_errors(),
            "unexpected errors: {:?}",
            report.diagnostics
        );
    }

    #[test]
    fn yxz_euler_rotation_matches_explicit_matrix_product() {
        let rot = [25.0_f32, 40.0, -15.0];
        let entity = EntitySpec::new("box", ShapeSpec::cube(1.0)).rot_deg(rot);
        let built = build_transform(&entity, "entities[0]").expect("transform");
        let expected = Mat4::from_rotation_y(rot[1].to_radians())
            * Mat4::from_rotation_x(rot[0].to_radians())
            * Mat4::from_rotation_z(rot[2].to_radians());
        assert!(built.abs_diff_eq(expected, 1e-5));
    }

    #[test]
    fn transactional_ops_rollback_atomically_and_report_structured_errors() {
        let mut stage = Stage::new();
        stage
            .spawn(EntitySpec::new("hero", ShapeSpec::cube(1.0)).at([0.0, 0.5, 0.0]))
            .expect("initial spawn");
        let snapshot = stage.clone();

        // First op is valid, second op has invalid zero scale -> whole batch must rollback.
        let err = stage
            .apply_ops(&[
                StageOp::Move {
                    id: "hero".into(),
                    at: [5.0, 5.0, 5.0],
                },
                StageOp::Scale {
                    id: "hero".into(),
                    scale: ScaleSpec::Uniform(0.0),
                },
            ])
            .expect_err("zero scale must fail");

        assert_eq!(err.code, "INVALID_SCALE");
        assert!(err.path.starts_with("ops[1]"));
        assert!(!err.hint.is_empty());
        assert_eq!(
            stage, snapshot,
            "stage must remain 100% untouched on rollback"
        );

        // Unknown entity error must include actionable hint and preserve stage.
        let unknown_err = stage
            .apply_ops_json(r#"[{"op": "move", "id": "ghost", "at": [1, 2, 3]}]"#)
            .expect_err("unknown id must fail");
        assert_eq!(unknown_err.code, "UNKNOWN_ENTITY");
        assert!(unknown_err.hint.contains("hero"));
        assert_eq!(stage, snapshot);

        // Duplicate id error must fail cleanly.
        let dup_err = stage
            .apply_ops(&[StageOp::Spawn(EntitySpec::new(
                "hero",
                ShapeSpec::sphere(0.5),
            ))])
            .expect_err("duplicate id must fail");
        assert_eq!(dup_err.code, "DUPLICATE_ID");
        assert_eq!(stage, snapshot);
    }

    #[test]
    fn focus_frames_offscreen_entity_cleanly_without_clipping() {
        let mut stage = Stage::new();
        stage
            .spawn(EntitySpec::new("origin_cube", ShapeSpec::cube(1.0)).at([0.0, 0.5, 0.0]))
            .expect("origin");
        stage
            .spawn(EntitySpec::new("distant_cube", ShapeSpec::cube(1.5)).at([30.0, 4.0, -20.0]))
            .expect("distant");
        stage
            .set_camera(CameraSpec::LookAt {
                eye: [0.0, 1.5, 5.0],
                target: [0.0, 0.5, 0.0],
                fov_deg: 38.0,
            })
            .expect("camera");

        let before = stage.inspect([800, 800]).expect("inspect before");
        let distant_before = before
            .entities
            .iter()
            .find(|e| e.id == "distant_cube")
            .expect("distant report");
        assert!(!distant_before.in_view);
        assert!(before.diagnostics.iter().any(|d| {
            d.code == "OFFSCREEN_ENTITY" && d.entity.as_deref() == Some("distant_cube")
        }));

        // Apply Focus op to bring distant_cube cleanly into view.
        stage
            .apply_ops(&[StageOp::Focus {
                id: "distant_cube".into(),
                fill: 0.78,
                yaw_deg: 25.0,
                pitch_deg: 18.0,
            }])
            .expect("focus op");

        let after = stage.inspect([800, 800]).expect("inspect after");
        let distant_after = after
            .entities
            .iter()
            .find(|e| e.id == "distant_cube")
            .expect("distant report after");
        assert!(distant_after.in_view, "focused entity must be in view");
        assert!(!distant_after.clipped, "focused entity must not be clipped");
        assert!(!distant_after.behind_camera);
        assert!(
            (50.0..=80.0).contains(&distant_after.coverage_pct),
            "expected ~50-80% viewport coverage, got {:.2}%",
            distant_after.coverage_pct
        );
    }

    #[test]
    fn oracle_detects_behind_camera_clipped_tiny_oversized_inside_and_empty() {
        // Empty stage emits EMPTY_STAGE error.
        let empty = Stage::new();
        let empty_report = empty.inspect([640, 480]).expect("empty inspect");
        assert!(empty_report.has_errors());
        assert_eq!(empty_report.diagnostics[0].code, "EMPTY_STAGE");

        // Multi-hazard stage with explicit LookAt camera.
        let mut stage = Stage::new();
        stage
            .set_camera(CameraSpec::LookAt {
                eye: [0.0, 1.0, 5.0],
                target: [0.0, 1.0, 0.0],
                fov_deg: 40.0,
            })
            .expect("camera");
        stage
            .spawn(EntitySpec::new("behind", ShapeSpec::cube(1.0)).at([0.0, 1.0, 12.0]))
            .expect("behind");
        stage
            .spawn(EntitySpec::new("offscreen", ShapeSpec::cube(1.0)).at([18.0, 1.0, 0.0]))
            .expect("offscreen");
        stage
            .spawn(
                EntitySpec::new("clipped", ShapeSpec::box_xyz(6.0, 1.0, 1.0)).at([3.0, 1.0, 0.0]),
            )
            .expect("clipped");
        stage
            .spawn(EntitySpec::new("tiny", ShapeSpec::cube(0.05)).at([0.0, 1.0, -10.0]))
            .expect("tiny");
        stage
            .spawn(EntitySpec::new("wall", ShapeSpec::box_xyz(8.0, 8.0, 0.2)).at([0.0, 1.0, 4.2]))
            .expect("wall");
        stage
            .spawn(EntitySpec::new("shell", ShapeSpec::cube(3.0)).at([0.0, 1.0, 5.0]))
            .expect("shell");

        let diags = stage.diagnose([800, 600]).expect("diagnose");
        let has = |code: &str, id: &str| {
            diags
                .iter()
                .any(|d| d.code == code && d.entity.as_deref() == Some(id))
        };

        assert!(has("BEHIND_CAMERA", "behind"), "diags: {diags:?}");
        assert!(has("OFFSCREEN_ENTITY", "offscreen"), "diags: {diags:?}");
        assert!(has("CLIPPED_SUBJECT", "clipped"), "diags: {diags:?}");
        assert!(has("TINY_SUBJECT", "tiny"), "diags: {diags:?}");
        assert!(has("OVERSIZED_SUBJECT", "wall"), "diags: {diags:?}");
        assert!(has("CAMERA_INSIDE_BOUNDS", "shell"), "diags: {diags:?}");
    }

    #[test]
    fn shared_shapes_and_materials_deduplicate_in_compiled_scene() {
        let mut stage = Stage::new();
        for idx in 0..5 {
            #[allow(clippy::cast_precision_loss)]
            let x = idx as f32 * 1.5;
            stage
                .spawn(
                    EntitySpec::new(format!("pillar_{idx}"), ShapeSpec::cube(1.0))
                        .at([x, 0.5, 0.0])
                        .material(MaterialPreset::Gold),
                )
                .expect("spawn pillar");
        }
        let scene = stage.to_scene().expect("compile scene");
        assert_eq!(scene.geometries.len(), 1);
        assert_eq!(scene.materials.len(), 1);
        assert_eq!(scene.instances.len(), 5);

        let report = stage.inspect([1280, 720]).expect("inspect");
        assert_eq!(report.materials, 1);
        assert_eq!(report.triangles, 12 * 5);
    }

    #[test]
    fn align_y0_snap_to_mesh_override_and_revisions_work() {
        let mut stage = Stage::new();
        stage
            .spawn(
                EntitySpec::new("ped", ShapeSpec::box_xyz(2.0, 0.6, 2.0))
                    .at([1.0, 3.0, -2.0])
                    .material(MaterialSpec::named("brushed_titanium")),
            )
            .expect("ped");
        stage.align_y0("ped").expect("align_y0");
        let (ped_min, ped_max) = stage.entity_world_bounds("ped").expect("ped bounds");
        assert!(ped_min[1].abs() < 1e-5, "min_y={}", ped_min[1]);
        assert!((ped_max[1] - 0.6).abs() < 1e-5);

        stage
            .spawn(EntitySpec::new("gem", ShapeSpec::octahedron(0.4)))
            .expect("gem");
        stage.snap_to("gem", "ped", "top").expect("snap top");
        let (gem_min, _) = stage.entity_world_bounds("gem").expect("gem bounds");
        assert!((gem_min[1] - ped_max[1]).abs() < 1e-5);

        let r1 = stage.commit_rev("initial");
        assert_eq!(stage.rev_log().len(), 1);
        assert_eq!(stage.lighting_name(), "studio");
        stage.set_lighting_by_name("ink").expect("ink lighting");
        assert_eq!(stage.lighting_name(), "ink");

        // Replace mesh override with icosahedron and verify it compiles and reverts cleanly.
        let ico = icosahedron_mesh(0.5);
        stage.replace_entity_mesh("gem", ico).expect("replace mesh");
        assert_eq!(stage.entity_mesh("gem").expect("mesh").vertices.len(), 60);
        let _r2 = stage.commit_rev("ico_override");
        assert_eq!(stage.rev_log().len(), 2);

        stage.revert_rev(&r1.rev).expect("revert");
        assert_eq!(stage.lighting_name(), "studio");
        assert_eq!(stage.entity_mesh("gem").expect("mesh").vertices.len(), 24);
    }

    #[test]
    fn all_ops_orbit_camera_and_error_paths_work() {
        let mut stage = Stage::new();
        stage
            .apply_ops_json(
                r#"[
                    { "op": "spawn", "id": "a", "shape": { "type": "capsule", "radius": 0.3, "height": 1.4 }, "at": [0, 0.7, 0], "material": "clay" },
                    { "op": "spawn", "id": "b", "shape": { "type": "cylinder", "radius_top": 0.2, "radius_bottom": 0.4, "height": 1.0 }, "at": [2, 0.5, 0], "material": "matte" },
                    { "op": "look_at", "id": "a", "target": [2, 0.7, 0] },
                    { "op": "rotate_deg", "id": "b", "rot_deg": [0, 45, 0] },
                    { "op": "set_material", "id": "b", "material": { "color": [0.1, 0.4, 0.9], "metallic": 0.5, "roughness": 0.3 } },
                    { "op": "set_light", "light": "moon" },
                    { "op": "set_camera", "camera": { "mode": "orbit", "yaw_deg": 20.0, "pitch_deg": 15.0, "distance": 1.1 } },
                    { "op": "remove", "id": "b" }
                ]"#,
            )
            .expect("full ops batch");

        assert_eq!(stage.spec().light, LightPreset::Moon);
        assert_eq!(stage.spec().light.as_u32(), 2);
        assert!(stage.entity("a").is_some());
        assert!(stage.entity("b").is_none());

        let (vp, eye) = stage.view_projection(16.0 / 9.0).expect("orbit vp");
        assert!(vp.is_finite() && eye.is_finite());

        // Unknown JSON field rejected with INVALID_JSON.
        let bad_json = Stage::from_json(r#"{"unknown_key": 1}"#).expect_err("unknown field");
        assert_eq!(bad_json.code, "INVALID_JSON");

        // Degenerate look_at on entity rejected with SINGULAR_TRANSFORM.
        let bad_look = stage
            .apply_ops(&[StageOp::LookAt {
                id: "a".into(),
                target: [0.0, 0.7, 0.0],
            }])
            .expect_err("coincident look_at");
        assert_eq!(bad_look.code, "SINGULAR_TRANSFORM");

        // Degenerate camera / zero viewport rejected with CAMERA_DEGENERATE.
        let bad_cam = stage
            .set_camera(CameraSpec::LookAt {
                eye: [1.0, 1.0, 1.0],
                target: [1.0, 1.0, 1.0],
                fov_deg: 40.0,
            })
            .expect_err("coincident eye/target");
        assert_eq!(bad_cam.code, "CAMERA_DEGENERATE");
        assert_eq!(
            stage.inspect([0, 720]).expect_err("zero width").code,
            "CAMERA_DEGENERATE"
        );
    }

    #[test]
    fn procedural_shapes_and_physical_pbr_compile_and_roundtrip() {
        let mut stage = Stage::new();
        stage
            .spawn(
                EntitySpec::new("rbox", ShapeSpec::rounded_box([1.2, 1.0, 0.8], 0.12))
                    .at([0.0, 0.5, 0.0])
                    .material(MaterialSpec::named("car_paint")),
            )
            .expect("rounded_box")
            .spawn(
                EntitySpec::new("knot", ShapeSpec::torus_knot(2, 3, 0.6, 0.15))
                    .at([3.0, 1.0, 0.0])
                    .material(MaterialSpec::named("holographic")),
            )
            .expect("torus_knot")
            .spawn(
                EntitySpec::new(
                    "pipe",
                    ShapeSpec::tube(
                        vec![[0.0, 0.0, -3.0], [1.0, 0.8, -3.0], [2.0, 0.0, -3.0]],
                        0.12,
                        false,
                    ),
                )
                .material(MaterialSpec::named("velvet")),
            )
            .expect("tube")
            .spawn(
                EntitySpec::new(
                    "vase",
                    ShapeSpec::lathe(vec![[0.0, 0.0], [0.4, 0.0], [0.25, 0.8], [0.0, 0.8]], 24),
                )
                .at([-3.0, 0.0, 0.0])
                .material(MaterialSpec::named("crystal")),
            )
            .expect("lathe")
            .spawn(
                EntitySpec::new(
                    "plate",
                    ShapeSpec::extrude(
                        vec![[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]],
                        0.3,
                        0.04,
                    ),
                )
                .at([0.0, 2.5, -2.0])
                .material(CustomMaterialSpec {
                    color: Some(ColorSpec::from("#2266dd")),
                    clearcoat: Some(0.9),
                    clearcoat_roughness: Some(0.08),
                    sheen: Some(SheenSpec::from("#aaddff")),
                    sheen_roughness: Some(0.4),
                    transmission: Some(0.5),
                    ior: Some(1.45),
                    iridescence: Some(0.6),
                    ..CustomMaterialSpec::default()
                }),
            )
            .expect("extrude")
            .spawn(
                EntitySpec::new("ground", ShapeSpec::terrain(16.0, 16, 1.5, 7))
                    .at([0.0, -2.0, 0.0]),
            )
            .expect("terrain");

        let json = stage.to_json().expect("json");
        assert_eq!(stage, Stage::from_json(&json).expect("reparse"));
        stage
            .to_scene()
            .expect("to_scene")
            .validate()
            .expect("scene validates");
    }

    #[test]
    fn environment_and_bvh_raycast_queries_work() {
        let mut stage = Stage::new();
        stage
            .spawn(
                EntitySpec::new("rbox", ShapeSpec::rounded_box([1.2, 1.0, 0.8], 0.12))
                    .at([0.0, 0.5, 0.0]),
            )
            .expect("rbox")
            .spawn(
                EntitySpec::new("knot", ShapeSpec::torus_knot(2, 3, 0.6, 0.15)).at([3.0, 1.0, 0.0]),
            )
            .expect("knot");

        stage
            .add_light(SceneLight::point(
                [2.0, 4.0, 2.0],
                [1.0, 0.8, 0.5],
                4.0,
                12.0,
            ))
            .expect("point light");
        stage
            .set_sky(SkyMode::Atmospheric, None)
            .expect("sky")
            .set_fog(
                FogMode::Exp2,
                Some([0.6, 0.7, 0.8]),
                None,
                None,
                Some(0.02),
                Some(0.1),
            )
            .expect("fog")
            .set_bloom(0.5, 1.0, 1.0)
            .expect("bloom")
            .set_tonemap(TonemapMode::AgX, 1.1, 0.15, 0.002)
            .expect("tonemap")
            .set_ibl(1, 0.8)
            .expect("ibl");
        stage
            .set_camera(CameraSpec::LookAt {
                eye: [0.0, 0.5, 5.0],
                target: [0.0, 0.5, 0.0],
                fov_deg: 38.0,
            })
            .expect("camera");

        let scene = stage.to_scene().expect("to_scene");
        scene.validate().expect("scene validates");
        assert_eq!(scene.environment.lights.len(), 1);
        assert_eq!(scene.environment.sky_mode, SkyMode::Atmospheric);
        assert_eq!(scene.environment.fog_mode, FogMode::Exp2);
        assert_eq!(scene.environment.tonemap, TonemapMode::AgX);

        let hit = stage
            .raycast([0.0, 0.5, 5.0], [0.0, 0.0, -1.0])
            .expect("raycast")
            .expect("should hit rbox");
        assert_eq!(hit.entity, "rbox");
        assert!(
            (hit.distance - 4.6).abs() < 0.05,
            "distance={}",
            hit.distance
        );

        let picked = stage.pick(0.0, 0.0).expect("pick").expect("center hit");
        assert_eq!(picked.entity, "rbox");

        let near_ids = stage.sphere_overlap([0.0, 0.5, 0.0], 1.0).expect("overlap");
        assert!(near_ids.contains(&"rbox".to_owned()));
        assert!(!near_ids.contains(&"knot".to_owned()));
    }

    #[test]
    fn csg_subdivide_simplify_and_smooth_preserve_watertightness_and_validity() {
        let mut stage = Stage::new();
        stage
            .spawn(EntitySpec::new("cube", ShapeSpec::cube(1.2)).at([0.0, 0.6, 0.0]))
            .expect("cube")
            .spawn(EntitySpec::new("cutter", ShapeSpec::sphere(0.65)).at([0.25, 0.85, 0.25]))
            .expect("cutter")
            .spawn(
                EntitySpec::new(
                    "orb",
                    ShapeSpec::Sphere {
                        radius: 0.5,
                        segments: 24,
                        rings: 12,
                    },
                )
                .at([3.0, 0.5, 0.0]),
            )
            .expect("orb")
            .spawn(
                EntitySpec::new(
                    "declarative_csg",
                    ShapeSpec::csg(
                        CsgOp::Subtract,
                        ShapeSpec::cube(1.0),
                        ShapeSpec::sphere(0.55),
                        24,
                    ),
                )
                .at([-3.0, 0.5, 0.0])
                .with_modifier(MeshModifier::Smooth {
                    iterations: 2,
                    lambda: 0.35,
                }),
            )
            .expect("declarative_csg");

        stage
            .csg("carved", CsgOp::Subtract, "cube", "cutter", 24)
            .expect("csg subtract");
        let carved_mesh = stage.entity_mesh("carved").expect("carved mesh");
        let carved_topo = crate::mesh_ops::check_manifold(&carved_mesh);
        assert!(
            carved_topo.watertight
                && carved_topo.boundary_edges == 0
                && carved_topo.non_manifold_edges == 0,
            "CSG subtract must be strictly watertight: {carved_topo:?}"
        );

        let before_cube_tris = stage.entity_mesh("cube").expect("cube").indices.len() / 3;
        stage.subdivide("cube", 1).expect("subdivide");
        let after_cube_mesh = stage.entity_mesh("cube").expect("cube subdivided");
        assert_eq!(after_cube_mesh.indices.len() / 3, before_cube_tris * 4);
        assert!(crate::mesh_ops::check_manifold(&after_cube_mesh).watertight);

        stage.smooth("cube", 2, 0.4).expect("smooth");
        assert!(
            crate::mesh_ops::check_manifold(&stage.entity_mesh("cube").expect("smoothed"))
                .watertight
        );

        let before_orb_tris = stage.entity_mesh("orb").expect("orb").indices.len() / 3;
        stage.simplify("orb", 0.45).expect("simplify");
        let after_orb_tris = stage
            .entity_mesh("orb")
            .expect("orb simplified")
            .indices
            .len()
            / 3;
        assert!(
            after_orb_tris < before_orb_tris,
            "expected triangle reduction: {before_orb_tris} -> {after_orb_tris}"
        );

        let json = stage.to_json().expect("serialize");
        let reparsed = Stage::from_json(&json).expect("reparse");
        assert_eq!(reparsed.spec().entities.len(), stage.spec().entities.len());
        stage
            .to_scene()
            .expect("to_scene")
            .validate()
            .expect("scene validates");
    }

    #[test]
    fn procedural_pbr_textures_cache_and_attach_cleanly() {
        let mut stage = Stage::new();
        stage
            .spawn(
                EntitySpec::new("cf_a", ShapeSpec::cube(1.0))
                    .at([-1.5, 0.5, 0.0])
                    .material(CustomMaterialSpec {
                        texture: Some("carbon_fiber".into()),
                        texture_scale: Some(2.0),
                        ..CustomMaterialSpec::default()
                    }),
            )
            .expect("cf_a")
            .spawn(
                EntitySpec::new("cf_b", ShapeSpec::cube(1.0))
                    .at([0.0, 0.5, 0.0])
                    .material(CustomMaterialSpec {
                        texture: Some("carbon_fiber".into()),
                        ..CustomMaterialSpec::default()
                    }),
            )
            .expect("cf_b")
            .spawn(
                EntitySpec::new("wall", ShapeSpec::cube(1.0))
                    .at([1.5, 0.5, 0.0])
                    .material(CustomMaterialSpec {
                        texture: Some("brick".into()),
                        texture_scale: Some(3.0),
                        ..CustomMaterialSpec::default()
                    }),
            )
            .expect("wall");

        let scene = stage.to_scene().expect("to_scene");
        scene.validate().expect("scene validates");
        assert_eq!(
            scene.textures.len(),
            6,
            "2 unique presets x 3 maps (albedo/normal/mr)"
        );
        assert_eq!(scene.materials.len(), 3);
        let mat_a = &scene.materials[scene.instances[0].material];
        let mat_b = &scene.materials[scene.instances[1].material];
        assert_eq!(
            mat_a.base_map.expect("a base").texture,
            mat_b.base_map.expect("b base").texture
        );
        let scale_a = mat_a.base_map.expect("a base").scale;
        assert!((scale_a[0] - 2.0).abs() < 1e-6 && (scale_a[1] - 2.0).abs() < 1e-6);
        assert!(mat_a.normal_map.is_some() && mat_a.mr_map.is_some());

        let report = stage.inspect([800, 600]).expect("inspect");
        assert_eq!(report.materials, 3);

        let err = stage
            .spawn(
                EntitySpec::new("bad", ShapeSpec::cube(1.0)).material(CustomMaterialSpec {
                    texture: Some("not_a_texture".into()),
                    ..CustomMaterialSpec::default()
                }),
            )
            .expect_err("unknown procedural texture must fail");
        assert_eq!(err.code, "INVALID_MATERIAL");
    }

    #[test]
    fn post_fx_place_on_settle_physics_and_pathtrace_work() {
        let mut stage = Stage::new();
        stage
            .spawn(EntitySpec::new("floor", ShapeSpec::plane(10.0, 10.0)))
            .expect("floor")
            .spawn(
                EntitySpec::new("base", ShapeSpec::box_xyz(2.0, 0.6, 2.0))
                    .at([1.0, 0.3, -0.5])
                    .material(MaterialPreset::Gold),
            )
            .expect("base")
            .spawn(
                EntitySpec::new("top", ShapeSpec::cube(0.8))
                    .at([0.0, 5.0, 0.0])
                    .material(MaterialSpec::named("ceramic")),
            )
            .expect("top")
            .spawn(
                EntitySpec::new("dropper", ShapeSpec::sphere(0.4))
                    .at([-2.0, 2.0, 0.0])
                    .material(MaterialPreset::Chrome),
            )
            .expect("dropper");

        stage
            .set_ssao(0.7, 0.5)
            .expect("ssao")
            .set_dof(5.0, 0.25, 4.0)
            .expect("dof")
            .set_color_grade(1.1, 1.05, 0.05)
            .expect("grade")
            .set_fxaa(true)
            .set_shadow_softness(1.5)
            .expect("shadow_softness");

        assert!(stage.environment().needs_finish_pro());
        assert!(stage.environment().needs_depth_resolve());
        assert!((stage.environment().ssao_intensity - 0.7).abs() < 1e-6);
        assert!((stage.environment().dof_aperture - 0.25).abs() < 1e-6);
        assert!((stage.environment().saturation - 1.1).abs() < 1e-6);
        assert!(stage.environment().fxaa);
        assert!((stage.environment().shadow_softness - 1.5).abs() < 1e-6);

        stage.place_on("top", "base").expect("place_on");
        let (base_min, base_max) = stage.entity_world_bounds("base").expect("base bounds");
        let (top_min, top_max) = stage.entity_world_bounds("top").expect("top bounds");
        assert!((top_min[1] - base_max[1]).abs() < 1e-4);
        let base_cx = (base_min[0] + base_max[0]) * 0.5;
        let top_cx = (top_min[0] + top_max[0]) * 0.5;
        assert!((top_cx - base_cx).abs() < 1e-4);

        let stats = stage
            .settle_physics(90, 1.0 / 60.0)
            .expect("settle_physics");
        assert!(stats.body_count >= 3);
        let (drop_min, _) = stage.entity_world_bounds("dropper").expect("drop bounds");
        assert!(
            drop_min[1].abs() < 0.05,
            "dropper should settle onto floor y=0, got min_y={}",
            drop_min[1]
        );
        let (floor_min, _) = stage.entity_world_bounds("floor").expect("floor bounds");
        assert!(floor_min[1].abs() < 1e-5, "static floor must not fall");

        let pt = stage
            .render_pathtraced(32, 24, 2)
            .expect("render_pathtraced");
        assert_eq!(pt.width, 32);
        assert_eq!(pt.height, 24);
        assert_eq!(pt.samples, 2);
        assert!(pt.rays_traced > 0);
        assert_eq!(pt.rgba.len(), 32 * 24 * 4);
        assert!(
            pt.rgba
                .chunks_exact(4)
                .any(|p| p[0] > 0 || p[1] > 0 || p[2] > 0)
        );
    }

    #[test]
    fn scene_graph_hierarchy_visibility_cycle_rejection_and_raycast_mapping() {
        let mut stage = Stage::new();
        stage
            .spawn(
                EntitySpec::new("root", ShapeSpec::cube(1.0))
                    .at([2.0, 0.5, 0.0])
                    .rot_deg([0.0, 90.0, 0.0]),
            )
            .expect("root")
            .spawn(
                EntitySpec::new("child", ShapeSpec::sphere(0.4))
                    .at([1.0, 0.0, 0.0])
                    .parent("root"),
            )
            .expect("child")
            .spawn(
                EntitySpec::new("grandchild", ShapeSpec::cube(0.2))
                    .at([0.0, 1.0, 0.0])
                    .parent("child"),
            )
            .expect("grandchild")
            .spawn(EntitySpec::new("solo", ShapeSpec::cube(1.0)).at([0.0, 0.5, 0.0]))
            .expect("solo");

        // R_y(+90 deg) * (1, 0, 0) = (0, 0, -1), offset by root at (2, 0.5, 0).
        let (child_min, child_max) = stage.entity_world_bounds("child").expect("child bounds");
        let child_center = [
            (child_min[0] + child_max[0]) * 0.5,
            (child_min[1] + child_max[1]) * 0.5,
            (child_min[2] + child_max[2]) * 0.5,
        ];
        assert!((child_center[0] - 2.0).abs() < 1e-4);
        assert!((child_center[1] - 0.5).abs() < 1e-4);
        assert!((child_center[2] + 1.0).abs() < 1e-4);

        let (grand_min, grand_max) = stage
            .entity_world_bounds("grandchild")
            .expect("grandchild bounds");
        let grand_center_y = (grand_min[1] + grand_max[1]) * 0.5;
        assert!((grand_center_y - 1.5).abs() < 1e-4);

        // Cycle rejection leaves stage untouched.
        let snap = stage.clone();
        let cycle_err = stage
            .parent("root", "grandchild")
            .expect_err("ancestor cycle must be rejected");
        assert_eq!(cycle_err.code, "CYCLE_DETECTED");
        assert_eq!(stage, snap);
        let self_err = stage
            .parent("root", "root")
            .expect_err("self-parent must be rejected");
        assert_eq!(self_err.code, "CYCLE_DETECTED");

        // Hiding root omits root, child, and grandchild while keeping solo pickable.
        stage.set_visible("root", false).expect("hide root");
        let scene = stage.to_scene().expect("compile visible subset");
        scene.validate().expect("scene validates");
        assert_eq!(scene.instances.len(), 1);
        let hit = stage
            .raycast([0.0, 0.5, 5.0], [0.0, 0.0, -1.0])
            .expect("raycast")
            .expect("solo should still hit");
        assert_eq!(hit.entity, "solo");
        assert!(
            stage
                .raycast([2.0, 0.5, 5.0], [0.0, 0.0, -1.0])
                .expect("raycast hidden")
                .is_none()
        );

        // Unparenting child makes child + grandchild visible again.
        stage.unparent("child").expect("unparent child");
        assert_eq!(stage.to_scene().expect("recompiled").instances.len(), 3);
    }

    #[test]
    fn hdr_clip_planes_shadow_lod_lines_and_pbr_next_materials_work() {
        let mut stage = Stage::new();
        stage
            .spawn(
                EntitySpec::new(
                    "hero",
                    ShapeSpec::Sphere {
                        radius: 0.5,
                        segments: 32,
                        rings: 16,
                    },
                )
                .at([0.0, 0.5, 0.0])
                .material(CustomMaterialSpec {
                    color: Some(ColorSpec::from("#aaddff")),
                    anisotropy: Some(0.85),
                    anisotropy_rotation: Some(0.5),
                    specular_intensity: Some(1.5),
                    specular_color: Some(ColorSpec::from("#ffddaa")),
                    thickness: Some(0.6),
                    attenuation_color: Some(ColorSpec::from("#22cc88")),
                    attenuation_distance: Some(2.5),
                    stylized_mode: Some("hologram".into()),
                    stylized_param: Some(0.75),
                    time_phase: Some(1.25),
                    ..CustomMaterialSpec::default()
                }),
            )
            .expect("hero");

        let full_tris = stage.entity_mesh("hero").expect("full").indices.len() / 3;
        stage
            .set_lod("hero", vec![(10.0, 0.35)])
            .expect("set_lod")
            .set_camera(CameraSpec::LookAt {
                eye: [0.0, 0.5, 20.0],
                target: [0.0, 0.5, 0.0],
                fov_deg: 40.0,
            })
            .expect("far cam")
            .select_lod_for_camera()
            .expect("select far lod");
        let far_tris = stage.entity_mesh("hero").expect("far").indices.len() / 3;
        assert!(
            far_tris < (full_tris * 6) / 10,
            "expected LOD reduction: {full_tris} -> {far_tris}"
        );

        stage
            .set_camera(CameraSpec::LookAt {
                eye: [0.0, 0.5, 3.0],
                target: [0.0, 0.5, 0.0],
                fov_deg: 40.0,
            })
            .expect("near cam")
            .select_lod_for_camera()
            .expect("restore near lod");
        assert_eq!(
            stage.entity_mesh("hero").expect("restored").indices.len() / 3,
            full_tris
        );

        stage
            .set_studio_hdr(1.4, 0.25)
            .expect("studio hdr")
            .set_clip_planes(vec![[0.0, -1.0, 0.0, 0.0]])
            .expect("clip planes")
            .set_shadow_map_size(2048)
            .expect("shadow size")
            .set_spot_shadow(Some(0))
            .expect("spot shadow");
        stage.add_axes(2.0).add_grid_lines(10.0, 4);
        assert_eq!(stage.lines.len(), 6 + 20);
        stage.clear_lines();
        assert!(stage.lines.is_empty());

        let json = stage.to_json().expect("to_json");
        let reparsed = Stage::from_json(&json).expect("from_json");
        assert_eq!(reparsed.environment().shadow_map_size, 2048);
        assert_eq!(reparsed.environment().clip_planes.len(), 1);
        assert_eq!(reparsed.environment().spot_shadow_index, Some(0));

        let scene_studio = reparsed.to_scene().expect("studio scene");
        scene_studio.validate().expect("studio scene validates");
        assert_eq!(scene_studio.environment.hdr_env_texture, Some(0));
        assert!(scene_studio.texture_sampler(0).is_hdr_rgbm);
        let mat = &scene_studio.materials[scene_studio.instances[0].material];
        assert!((mat.anisotropy - 0.85).abs() < 1e-5);
        assert!((mat.specular_intensity - 1.5).abs() < 1e-5);
        assert!((mat.thickness - 0.6).abs() < 1e-5);
        assert!((mat.attenuation_distance - 2.5).abs() < 1e-5);
        assert_eq!(mat.stylized_mode, STYLIZED_HOLOGRAM);
        assert!((mat.stylized_param - 0.75).abs() < 1e-5);
        assert!((mat.time_phase - 1.25).abs() < 1e-5);

        // Round-trip explicit Radiance RGBE .hdr bytes via load_hdr_bytes.
        let hdr_bytes = crate::hdr::encode_rgbe_hdr(&generate_studio_hdr(16, 8));
        stage
            .load_hdr_bytes(&hdr_bytes, 1.8, 0.5)
            .expect("load_hdr_bytes");
        let scene_hdr = stage.to_scene().expect("hdr scene");
        scene_hdr.validate().expect("hdr scene validates");
        assert_eq!(scene_hdr.environment.hdr_env_texture, Some(0));
        assert!((scene_hdr.environment.hdr_env_intensity - 1.8).abs() < 1e-5);
        stage.clear_clip_planes();
        assert!(stage.environment().clip_planes.is_empty());
    }

    #[test]
    fn apex_v1_text3d_decal_area_ksl_and_stage_ops_work() {
        let mut stage = Stage::new();
        stage
            .spawn(EntitySpec::new("wall", ShapeSpec::box_xyz(2.0, 2.0, 0.5)).at([0.0, 1.0, 0.0]))
            .expect("wall")
            .spawn_text_3d("logo", "KOMYO", 1.0, 0.2, 0.02)
            .expect("text3d");

        let logo_mesh = stage.entity_mesh("logo").expect("logo mesh");
        assert!(crate::mesh_ops::check_manifold(&logo_mesh).watertight);
        let (logo_min, _) = stage.entity_world_bounds("logo").expect("logo bounds");
        assert!(logo_min[1].abs() < 1e-4, "text3d must be grounded at y=0");

        stage
            .project_decal_entity(
                "badge",
                "wall",
                [0.0, 1.0, 0.25],
                [0.0, 0.0, 1.0],
                [0.0, 1.0, 0.0],
                [0.8, 0.8, 0.2],
                0.005,
            )
            .expect("decal");
        let badge = stage.entity_mesh("badge").expect("badge mesh");
        assert!(!badge.indices.is_empty());

        let area_idx = stage
            .add_area_light(
                [0.0, 3.0, 2.0],
                [0.0, -1.0, 0.0],
                [1.0, 0.0, 0.0],
                [0.0, 0.0, -1.0],
                3.0,
                1.0,
                [1.0, 0.95, 0.9],
                6.0,
            )
            .expect("area light");
        assert_eq!(area_idx, 0);
        assert_eq!(stage.environment().lights[0].kind, crate::LightKind::Area);

        stage
            .set_shadow_cascades(3)
            .expect("cascades")
            .set_point_shadow(Some(0))
            .expect("point shadow")
            .set_ssr(0.65, Some(32))
            .expect("ssr")
            .set_oit(true)
            .set_bloom_mip_levels(4)
            .expect("bloom mips");

        let plasma = crate::ksl::preset_graph("plasma").expect("plasma");
        let crt = crate::ksl::preset_graph("retro_crt").expect("retro_crt");
        stage.set_custom_shader(2, plasma).expect("custom shader");
        stage.set_post_shader(Some(crt)).expect("post shader");
        let custom_mat = CustomMaterialSpec {
            custom_shader: Some(2),
            custom_params: Some([1.5, 0.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]),
            ..CustomMaterialSpec::default()
        };
        stage
            .apply_ops(&[StageOp::SetMaterial {
                id: "logo".into(),
                material: MaterialSpec::Custom(custom_mat),
            }])
            .expect("apply custom shader material");

        let crt_as_mat = crate::ksl::preset_graph("retro_crt").expect("retro_crt");
        let bad_err = stage
            .set_custom_shader(3, crt_as_mat)
            .expect_err("post graph in material slot must fail");
        assert_eq!(bad_err.code, "INVALID_SHADER");

        let built = stage.build_scene_with_ibl().expect("build_scene_with_ibl");
        built.scene.validate().expect("scene validates");
        assert!(built.custom_shaders.contains_key(&2));
        let has_shader_mat = built
            .scene
            .materials
            .iter()
            .any(|m| m.custom_shader == Some(2) && (m.custom_params[0] - 1.5).abs() < 1e-5);
        assert!(has_shader_mat);
        let env = &built.scene.environment;
        assert_eq!(env.shadow_cascades, 3);
        assert_eq!(env.point_shadow_index, Some(0));
        assert!((env.ssr_intensity - 0.65).abs() < 1e-5);
        assert!(env.oit_enabled);
        assert_eq!(env.bloom_mip_levels, 4);

        let json = stage.to_json().expect("to_json");
        let reparsed = Stage::from_json(&json).expect("from_json");
        assert_eq!(reparsed.custom_shaders().len(), 1);
        assert!(reparsed.post_shader().is_some());
        let reparsed_badge = reparsed.entity_mesh("badge").expect("reparsed decal");
        assert!(!reparsed_badge.indices.is_empty());
        reparsed.build_scene().expect("reparsed build_scene");
    }

    #[test]
    fn apex_v1_exr_assets_128_lights_and_ops_json_work() {
        let mut stage = Stage::new();

        // Load OpenEXR HDR environment -> populates RGBM texture + SH9 + 5-mip PMREM.
        let exr_bytes = crate::hdr::encode_exr_hdr(&generate_studio_hdr(16, 8));
        stage
            .load_exr_bytes(&exr_bytes, 1.4, 0.2)
            .expect("load_exr_bytes");
        let prefilter = stage.ibl_prefilter().expect("ibl prefilter populated");
        assert_eq!(prefilter.mip_count, PMREM_MIPS);

        // Load OBJ, ASCII STL, and ASCII PLY assets via load_asset_bytes.
        let obj = b"v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n";
        let stl = b"solid tri\nfacet normal 0 0 1\nouter loop\nvertex 0 0 0\nvertex 1 0 0\nvertex 0 1 0\nendloop\nendfacet\nendsolid tri\n";
        let ply = b"ply\nformat ascii 1.0\nelement vertex 3\nproperty float x\nproperty float y\nproperty float z\nelement face 1\nproperty list uchar int vertex_indices\nend_header\n0 0 0\n1 0 0\n0 1 0\n3 0 1 2\n";
        stage
            .load_asset_bytes("mesh_obj", obj, "obj")
            .expect("load obj");
        stage
            .load_asset_bytes("mesh_stl", stl, ".stl")
            .expect("load stl");
        stage
            .load_asset_bytes("mesh_ply", ply, "PLY")
            .expect("load ply");

        let built = stage.build_scene_with_ibl().expect("build_scene_with_ibl");
        built.scene.validate().expect("scene validates");
        assert!(built.ibl_prefilter.is_some());

        // JSON round-trip clears dangling binary HDR texture index cleanly.
        let reparsed = Stage::from_json(&stage.to_json().expect("to_json")).expect("from_json");
        reparsed.build_scene().expect("reparsed build_scene");

        // Verify 128-light capacity (MAX_SCENE_LIGHTS = 128) and 129th light rejection.
        for idx in 0..MAX_SCENE_LIGHTS {
            #[allow(clippy::cast_precision_loss)]
            let x = (idx as f32) * 0.25;
            stage
                .add_light(SceneLight::point([x, 2.0, 0.0], [1.0, 1.0, 1.0], 1.0, 5.0))
                .expect("add light within 128 budget");
        }
        assert_eq!(stage.environment().lights.len(), MAX_SCENE_LIGHTS);
        assert_eq!(
            stage
                .add_light(SceneLight::point(
                    [0.0, 2.0, 0.0],
                    [1.0, 1.0, 1.0],
                    1.0,
                    5.0
                ))
                .expect_err("129th light must fail")
                .code,
            "INVALID_ENVIRONMENT"
        );

        // Verify new StageOp JSON variants.
        let mut ops_stage = Stage::new();
        ops_stage
            .apply_ops_json(
                r#"[
                    { "op": "spawn", "id": "t", "shape": { "type": "text3d", "text": "HI", "height": 1.0, "depth": 0.2, "bevel": 0.01 } },
                    { "op": "area_light", "position": [0, 3, 2], "direction": [0, -1, 0], "width": 2.0, "height": 1.0, "color": [1, 1, 1], "intensity": 5.0 },
                    { "op": "shadow_cascades", "count": 3 },
                    { "op": "point_shadow", "index": 0 },
                    { "op": "ssr", "intensity": 0.5, "max_steps": 24 },
                    { "op": "oit", "enabled": true },
                    { "op": "bloom_mip_levels", "levels": 5 }
                ]"#,
            )
            .expect("apex StageOps");
        assert_eq!(ops_stage.environment().lights.len(), 1);
        assert_eq!(
            ops_stage.environment().lights[0].kind,
            crate::LightKind::Area
        );
        assert_eq!(ops_stage.environment().shadow_cascades, 3);
        assert_eq!(ops_stage.environment().point_shadow_index, Some(0));
        assert!((ops_stage.environment().ssr_intensity - 0.5).abs() < 1e-5);
        assert!(ops_stage.environment().oit_enabled);
        assert_eq!(ops_stage.environment().bloom_mip_levels, 5);
    }
}
