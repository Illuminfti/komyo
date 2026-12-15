//! Bare-metal chunked sparse voxel destruction, smooth SDF sculpting, and
//! real-time physics query engine (`#![forbid(unsafe_code)]`).
//!
//! Architecture follows `Zylann/godot_voxel`'s core separation of concerns:
//! - Sparse `16x16x16` chunked volume (`VoxelWorld`) with automatic uniform-chunk
//!   compression (air or solid chunks occupy 4 bytes instead of 16 KiB) and `SoA`
//!   8-bit fixed-point SDF (`i8`, negative = solid, positive = air), `u16`
//!   material ID, and `u8` structural/damage flag channels.
//! - Dual meshers:
//!   1. `VoxelMeshMode::BlockyGreedy`: face-culled 2D greedy quad merger with
//!      4-level baked voxel ambient occlusion and diagonal-flip anisotropy fix.
//!   2. `VoxelMeshMode::SmoothSurfaceNets`: smooth SDF dual surface-nets
//!      isosurface extractor with analytic central-difference normals and
//!      multi-LOD (`lod = 0..=2`) boundary skirt stitching.
//! - Real-time CSG destruction brushes (`stamp_box`, `stamp_hollow_building`,
//!   `stamp_heightfield`, `carve_sphere`, `carve_capsule`, `carve_box`,
//!   `add_sphere`, `add_box`), deterministic binary edit-op replication log,
//!   bounded BFS structural connectivity collapse (`extract_detached_islands`),
//!   and sub-microsecond gameplay queries (`raycast` via Amanatides-Woo 3D DDA,
//!   `sample_ground_y`, `resolve_capsule`, `sweep_capsule`).

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss,
    clippy::comparison_chain,
    clippy::doc_markdown,
    clippy::items_after_statements,
    clippy::many_single_char_names,
    clippy::similar_names,
    clippy::too_many_arguments,
    clippy::too_many_lines,
    clippy::type_complexity
)]

use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap, HashSet, VecDeque};

use anyhow::{Result, ensure};
use glam::{IVec3, Vec3};

#[cfg(not(all(
    feature = "voxel-wasm",
    not(feature = "full"),
    not(feature = "webgl"),
    not(feature = "assets-worker")
)))]
use crate::{Geometry, Vertex};

#[cfg(all(
    feature = "voxel-wasm",
    not(feature = "full"),
    not(feature = "webgl"),
    not(feature = "assets-worker")
))]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Vertex {
    pub position: [f32; 3],
    pub normal: [f32; 3],
    pub uv: [f32; 2],
    pub color: [f32; 4],
}

#[cfg(all(
    feature = "voxel-wasm",
    not(feature = "full"),
    not(feature = "webgl"),
    not(feature = "assets-worker")
))]
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Geometry {
    pub vertices: Vec<Vertex>,
    pub indices: Vec<u32>,
}

/// Cubic chunk dimension along each axis (`16x16x16 = 4096` voxels).
pub const CHUNK_SIZE: usize = 16;
/// Bit shift corresponding to [`CHUNK_SIZE`].
pub const CHUNK_SHIFT: i32 = 4;
/// Bit mask for local voxel coordinates `0..16`.
pub const CHUNK_MASK: i32 = 15;
/// Total voxels per dense chunk.
pub const CHUNK_VOLUME: usize = CHUNK_SIZE * CHUNK_SIZE * CHUNK_SIZE;
/// Quantized SDF scale: `32` units = `1.0` voxel width (clamped to `[-127, 127]`).
pub const SDF_SCALE: f32 = 32.0;
/// Inverse quantized SDF scale (`1.0 / 32.0`).
pub const INV_SDF_SCALE: f32 = 1.0 / SDF_SCALE;
/// Air SDF value (maximum positive distance outside surface).
pub const SDF_AIR: i8 = 127;
/// Deep solid SDF value (maximum negative distance inside surface).
pub const SDF_SOLID: i8 = -127;

/// Material ID reserved for empty air.
pub const MAT_AIR: u16 = 0;

/// Voxel flag: structurally anchored to ground/foundation (never detaches).
pub const FLAG_ANCHORED: u8 = 1 << 0;
/// Voxel flag: scorched/cracked rim adjacent to a blast crater.
pub const FLAG_DAMAGED: u8 = 1 << 1;
/// Voxel flag: brittle facade/glass element.
pub const FLAG_BRITTLE: u8 = 1 << 2;

/// Binary edit-log magic header (`KVX1`).
const EDIT_LOG_MAGIC: [u8; 4] = *b"KVX1";

/// Built-in Shibuya urban material IDs matching [`VoxelMaterialPalette::shibuya_default`].
pub mod shibuya_mat {
    pub const ASPHALT: u16 = 1;
    pub const CONCRETE: u16 = 2;
    pub const REINFORCED: u16 = 3;
    pub const GLASS: u16 = 4;
    pub const BRICK: u16 = 5;
    pub const NEON_FACADE: u16 = 6;
    pub const STEEL: u16 = 7;
    pub const WOOD: u16 = 8;
    pub const RUBBLE: u16 = 9;
    pub const BEDROCK: u16 = 10;
    pub const FOLIAGE: u16 = 11;
    pub const FLOOR_SLAB: u16 = 12;
}

/// Chunk grid coordinate `(cx, cy, cz)`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct ChunkKey {
    pub x: i32,
    pub y: i32,
    pub z: i32,
}

impl ChunkKey {
    #[must_use]
    pub const fn new(x: i32, y: i32, z: i32) -> Self {
        Self { x, y, z }
    }

    #[must_use]
    pub const fn from_voxel(vx: i32, vy: i32, vz: i32) -> Self {
        Self {
            x: vx >> CHUNK_SHIFT,
            y: vy >> CHUNK_SHIFT,
            z: vz >> CHUNK_SHIFT,
        }
    }
}

/// Physical and visual descriptor for a single voxel material ID.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct VoxelMaterialDef {
    /// Linear RGBA albedo color.
    pub color: [f32; 4],
    /// Surface roughness in `[0, 1]`.
    pub roughness: f32,
    /// Metallic factor in `[0, 1]`.
    pub metallic: f32,
    /// Blast resistance (`0..=254` destructible, `255` indestructible bedrock).
    pub hardness: u8,
    /// Material painted onto surviving crater rims (`0` keeps original material).
    pub scorched_mat: u16,
    /// Mass density in `kg / m^3` for detached structural debris.
    pub density: f32,
}

impl Default for VoxelMaterialDef {
    fn default() -> Self {
        Self {
            color: [0.65, 0.65, 0.68, 1.0],
            roughness: 0.78,
            metallic: 0.0,
            hardness: 40,
            scorched_mat: shibuya_mat::RUBBLE,
            density: 2200.0,
        }
    }
}

/// Palette of voxel materials indexed by `u16` material ID (`0` = air).
#[derive(Clone, Debug)]
pub struct VoxelMaterialPalette {
    defs: Vec<VoxelMaterialDef>,
}

impl Default for VoxelMaterialPalette {
    fn default() -> Self {
        Self::shibuya_default()
    }
}

impl VoxelMaterialPalette {
    /// Curated Shibuya urban destruction palette (asphalt, concrete, glass,
    /// steel, neon facade, brick, wood, rubble, indestructible bedrock).
    #[must_use]
    pub fn shibuya_default() -> Self {
        let mut defs = vec![
            VoxelMaterialDef {
                color: [0.0, 0.0, 0.0, 0.0],
                roughness: 1.0,
                metallic: 0.0,
                hardness: 0,
                scorched_mat: 0,
                density: 0.0,
            };
            13
        ];
        defs[usize::from(shibuya_mat::ASPHALT)] = VoxelMaterialDef {
            color: [0.06, 0.065, 0.08, 1.0],
            roughness: 0.55,
            metallic: 0.0,
            hardness: 60,
            scorched_mat: shibuya_mat::RUBBLE,
            density: 2300.0,
        };
        defs[usize::from(shibuya_mat::CONCRETE)] = VoxelMaterialDef {
            color: [0.44, 0.43, 0.47, 1.0],
            roughness: 0.85,
            metallic: 0.0,
            hardness: 45,
            scorched_mat: shibuya_mat::RUBBLE,
            density: 2400.0,
        };
        defs[usize::from(shibuya_mat::REINFORCED)] = VoxelMaterialDef {
            color: [0.28, 0.29, 0.34, 1.0],
            roughness: 0.72,
            metallic: 0.25,
            hardness: 95,
            scorched_mat: shibuya_mat::RUBBLE,
            density: 2800.0,
        };
        defs[usize::from(shibuya_mat::GLASS)] = VoxelMaterialDef {
            color: [0.22, 0.62, 0.88, 1.0],
            roughness: 0.12,
            metallic: 0.15,
            hardness: 10,
            scorched_mat: shibuya_mat::GLASS,
            density: 1500.0,
        };
        defs[usize::from(shibuya_mat::BRICK)] = VoxelMaterialDef {
            color: [0.54, 0.24, 0.20, 1.0],
            roughness: 0.88,
            metallic: 0.0,
            hardness: 35,
            scorched_mat: shibuya_mat::RUBBLE,
            density: 1950.0,
        };
        defs[usize::from(shibuya_mat::NEON_FACADE)] = VoxelMaterialDef {
            color: [0.95, 0.18, 0.56, 1.0],
            roughness: 0.35,
            metallic: 0.2,
            hardness: 20,
            scorched_mat: shibuya_mat::RUBBLE,
            density: 1200.0,
        };
        defs[usize::from(shibuya_mat::STEEL)] = VoxelMaterialDef {
            color: [0.34, 0.36, 0.42, 1.0],
            roughness: 0.38,
            metallic: 0.85,
            hardness: 130,
            scorched_mat: shibuya_mat::STEEL,
            density: 7800.0,
        };
        defs[usize::from(shibuya_mat::WOOD)] = VoxelMaterialDef {
            color: [0.42, 0.26, 0.14, 1.0],
            roughness: 0.82,
            metallic: 0.0,
            hardness: 15,
            scorched_mat: shibuya_mat::RUBBLE,
            density: 700.0,
        };
        defs[usize::from(shibuya_mat::RUBBLE)] = VoxelMaterialDef {
            color: [0.16, 0.15, 0.17, 1.0],
            roughness: 0.94,
            metallic: 0.0,
            hardness: 25,
            scorched_mat: shibuya_mat::RUBBLE,
            density: 1800.0,
        };
        defs[usize::from(shibuya_mat::BEDROCK)] = VoxelMaterialDef {
            color: [0.09, 0.09, 0.11, 1.0],
            roughness: 0.92,
            metallic: 0.0,
            hardness: 255,
            scorched_mat: shibuya_mat::BEDROCK,
            density: 4000.0,
        };
        defs[usize::from(shibuya_mat::FOLIAGE)] = VoxelMaterialDef {
            color: [0.95, 0.52, 0.68, 1.0],
            roughness: 0.85,
            metallic: 0.0,
            hardness: 5,
            scorched_mat: shibuya_mat::RUBBLE,
            density: 350.0,
        };
        defs[usize::from(shibuya_mat::FLOOR_SLAB)] = VoxelMaterialDef {
            color: [0.36, 0.35, 0.40, 1.0],
            roughness: 0.74,
            metallic: 0.05,
            hardness: 50,
            scorched_mat: shibuya_mat::RUBBLE,
            density: 2400.0,
        };
        Self { defs }
    }

    /// Register or overwrite a material ID in the palette.
    pub fn set(&mut self, id: u16, def: VoxelMaterialDef) {
        let idx = usize::from(id);
        if idx >= self.defs.len() {
            self.defs.resize(idx + 1, VoxelMaterialDef::default());
        }
        self.defs[idx] = def;
    }

    #[inline]
    #[must_use]
    pub fn get(&self, id: u16) -> VoxelMaterialDef {
        self.defs.get(usize::from(id)).copied().unwrap_or_default()
    }
}

/// Meshing algorithm selection (matching `godot_voxel`'s dual blocky + smooth design).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum VoxelMeshMode {
    /// Face-culled 2D greedy quad merger with 4-level baked voxel ambient occlusion.
    #[default]
    BlockyGreedy,
    /// Smooth 8-bit SDF dual surface-nets extractor with central-difference normals
    /// and optional multi-LOD transition skirts (`lod = 0..=2`).
    SmoothSurfaceNets,
}

/// Multi-story destructible architectural building specification.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BuildingStamp {
    /// Center X in world meters.
    pub x: f32,
    /// Center Z in world meters.
    pub z: f32,
    /// Half-width along X in meters.
    pub hx: f32,
    /// Half-depth along Z in meters.
    pub hz: f32,
    /// Ground / foundation base Y in meters.
    pub base_y: f32,
    /// Rooftop top Y in meters.
    pub top_y: f32,
    /// Exterior wall thickness in meters (clamped to `>= voxel_size`).
    pub wall_thickness: f32,
    /// Story height between interior floor slabs in meters (0 disables interior slabs).
    pub floor_height: f32,
    /// Exterior facade wall material ID.
    pub wall_mat: u16,
    /// Interior floor slab & rooftop material ID.
    pub floor_mat: u16,
    /// Brittle window-bay glass material ID (`0` disables windows).
    pub window_mat: u16,
    /// Corner structural steel pillar material ID.
    pub pillar_mat: u16,
    /// Whether the bottom foundation layer is structurally anchored (`FLAG_ANCHORED`).
    pub anchor_foundation: bool,
}

impl Default for BuildingStamp {
    fn default() -> Self {
        Self {
            x: 0.0,
            z: 0.0,
            hx: 4.0,
            hz: 4.0,
            base_y: 0.0,
            top_y: 12.0,
            wall_thickness: 0.5,
            floor_height: 3.5,
            wall_mat: shibuya_mat::CONCRETE,
            floor_mat: shibuya_mat::FLOOR_SLAB,
            window_mat: shibuya_mat::GLASS,
            pillar_mat: shibuya_mat::STEEL,
            anchor_foundation: true,
        }
    }
}

/// Deterministic network-replicable voxel mutation operation.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum VoxelEditOp {
    CarveSphere {
        center: [f32; 3],
        radius: f32,
        power: u8,
        scorch_thickness: f32,
    },
    CarveCapsule {
        a: [f32; 3],
        b: [f32; 3],
        radius: f32,
        power: u8,
        scorch_thickness: f32,
    },
    CarveBox {
        min: [f32; 3],
        max: [f32; 3],
        power: u8,
    },
    AddSphere {
        center: [f32; 3],
        radius: f32,
        mat: u16,
        flags: u8,
    },
    AddBox {
        min: [f32; 3],
        max: [f32; 3],
        mat: u16,
        flags: u8,
    },
}

/// Receipt returned by a destruction or sculpting brush.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct CarveReceipt {
    pub removed_voxels: u32,
    pub added_voxels: u32,
    pub scorched_voxels: u32,
    pub affected_chunks: Vec<ChunkKey>,
    pub debris_center: Vec3,
    pub dominant_removed_mat: u16,
}

/// Detached unsupported structural island extracted by [`VoxelWorld::extract_detached_islands`].
#[derive(Clone, Debug)]
pub struct DetachedCluster {
    pub id: u32,
    /// Center of mass in world meters.
    pub center: Vec3,
    /// Bounding-box half extents in meters.
    pub half_extents: Vec3,
    /// Total mass in kilograms computed from material densities.
    pub mass: f32,
    /// Number of solid voxels in the falling cluster.
    pub voxel_count: u32,
    /// Suggested initial linear velocity (m/s) away from blast center.
    pub velocity: Vec3,
    /// Suggested initial angular velocity (rad/s).
    pub angular_velocity: Vec3,
    /// Most frequent material ID inside the cluster.
    pub dominant_mat: u16,
    /// Local-space greedy-meshed geometry centered at [`Self::center`].
    pub geometry: Geometry,
}

/// Result of a 3D DDA raycast against live solid voxels.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct VoxelRayHit {
    pub distance: f32,
    pub position: Vec3,
    pub normal: Vec3,
    pub voxel: IVec3,
    pub chunk: ChunkKey,
    pub material: u16,
    pub flags: u8,
}

/// Result of resolving a vertical character capsule against live solid voxels.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CapsuleResolution {
    /// Corrected capsule bottom center in world meters.
    pub base: Vec3,
    /// True if the capsule rests on solid voxel ground.
    pub grounded: bool,
    /// True if pushed horizontally out of a solid voxel wall.
    pub hit_wall: bool,
    /// True if blocked from above by a voxel ceiling.
    pub hit_ceiling: bool,
    /// Outward horizontal wall normal (unit XZ vector if `hit_wall`, else `Vec3::ZERO`).
    pub wall_normal: Vec3,
    /// Material directly underneath the capsule base (`0` if airborne).
    pub support_material: u16,
}

/// Cached chunk mesh generated by [`VoxelWorld::remesh_chunk`] or [`VoxelWorld::remesh_dirty`].
#[derive(Clone, Debug)]
pub struct ChunkMesh {
    pub key: ChunkKey,
    pub lod: u8,
    pub revision: u64,
    pub geometry: Geometry,
    pub bounds_min: Vec3,
    pub bounds_max: Vec3,
}

/// World-level voxel storage and remesh telemetry.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct VoxelStats {
    pub total_chunks: usize,
    pub dense_chunks: usize,
    pub uniform_chunks: usize,
    pub dirty_chunks: usize,
    pub total_solid_voxels: u64,
    pub edit_log_len: usize,
    pub memory_bytes: usize,
}

#[derive(Clone)]
enum ChunkStorage {
    Uniform {
        sdf: i8,
        mat: u16,
        flags: u8,
    },
    Dense {
        sdf: Box<[i8; CHUNK_VOLUME]>,
        mat: Box<[u16; CHUNK_VOLUME]>,
        flags: Box<[u8; CHUNK_VOLUME]>,
        solid_count: u16,
    },
}

#[derive(Clone)]
struct VoxelChunk {
    storage: ChunkStorage,
    revision: u64,
    dirty: bool,
}

impl VoxelChunk {
    const fn new_air() -> Self {
        Self {
            storage: ChunkStorage::Uniform {
                sdf: SDF_AIR,
                mat: MAT_AIR,
                flags: 0,
            },
            revision: 0,
            dirty: false,
        }
    }

    #[inline]
    const fn local_index(lx: usize, ly: usize, lz: usize) -> usize {
        lx | (lz << 4) | (ly << 8)
    }

    #[inline]
    fn get_voxel(&self, lx: usize, ly: usize, lz: usize) -> (i8, u16, u8) {
        match &self.storage {
            ChunkStorage::Uniform { sdf, mat, flags } => (*sdf, *mat, *flags),
            ChunkStorage::Dense {
                sdf, mat, flags, ..
            } => {
                let idx = Self::local_index(lx, ly, lz);
                (sdf[idx], mat[idx], flags[idx])
            }
        }
    }

    #[inline]
    fn is_uniform_air(&self) -> bool {
        matches!(
            self.storage,
            ChunkStorage::Uniform {
                sdf,
                mat: MAT_AIR,
                ..
            } if sdf >= 0
        )
    }

    #[inline]
    fn solid_count(&self) -> u16 {
        match &self.storage {
            ChunkStorage::Uniform { sdf, mat, .. } => {
                if *sdf < 0 && *mat != MAT_AIR {
                    4096
                } else {
                    0
                }
            }
            ChunkStorage::Dense { solid_count, .. } => *solid_count,
        }
    }

    fn ensure_dense(&mut self) {
        if let ChunkStorage::Uniform { sdf, mat, flags } = self.storage {
            let solid_count = if sdf < 0 && mat != MAT_AIR { 4096 } else { 0 };
            self.storage = ChunkStorage::Dense {
                sdf: Box::new([sdf; CHUNK_VOLUME]),
                mat: Box::new([mat; CHUNK_VOLUME]),
                flags: Box::new([flags; CHUNK_VOLUME]),
                solid_count,
            };
        }
    }

    #[inline]
    fn set_voxel(&mut self, lx: usize, ly: usize, lz: usize, sdf_v: i8, mat_v: u16, flags_v: u8) {
        if let ChunkStorage::Uniform { sdf, mat, flags } = self.storage
            && sdf == sdf_v
            && mat == mat_v
            && flags == flags_v
        {
            return;
        }
        self.ensure_dense();
        if let ChunkStorage::Dense {
            sdf,
            mat,
            flags,
            solid_count,
        } = &mut self.storage
        {
            let idx = Self::local_index(lx, ly, lz);
            let was_solid = sdf[idx] < 0 && mat[idx] != MAT_AIR;
            let now_solid = sdf_v < 0 && mat_v != MAT_AIR;
            sdf[idx] = sdf_v;
            mat[idx] = mat_v;
            flags[idx] = flags_v;
            if was_solid && !now_solid {
                *solid_count = solid_count.saturating_sub(1);
            } else if !was_solid && now_solid {
                *solid_count = solid_count.saturating_add(1);
            }
        }
    }

    fn try_compress(&mut self) {
        if let ChunkStorage::Dense {
            sdf,
            mat,
            flags,
            solid_count,
        } = &self.storage
        {
            let s0 = sdf[0];
            let m0 = mat[0];
            let f0 = flags[0];
            if (*solid_count == 0 || *solid_count == 4096)
                && sdf.iter().all(|&v| v == s0)
                && mat.iter().all(|&v| v == m0)
                && flags.iter().all(|&v| v == f0)
            {
                self.storage = ChunkStorage::Uniform {
                    sdf: s0,
                    mat: m0,
                    flags: f0,
                };
            }
        }
    }
}

/// Sparse destructible voxel world with dual blocky/smooth meshers, structural
/// collapse extraction, deterministic edit log, and real-time collision queries.
pub struct VoxelWorld {
    voxel_size: f32,
    inv_voxel_size: f32,
    ground_y: f32,
    palette: VoxelMaterialPalette,
    chunks: HashMap<ChunkKey, VoxelChunk>,
    dirty_set: HashSet<ChunkKey>,
    dirty_queue: Vec<ChunkKey>,
    meshes: HashMap<ChunkKey, ChunkMesh>,
    edit_log: Vec<VoxelEditOp>,
    next_cluster_id: u32,
    global_revision: u64,
}

impl VoxelWorld {
    /// Create an empty destructible voxel world.
    ///
    /// # Errors
    /// Returns an error if `voxel_size` is not finite or `<= 0.01`.
    pub fn new(voxel_size: f32) -> Result<Self> {
        ensure!(
            voxel_size.is_finite() && (0.05..=8.0).contains(&voxel_size),
            "voxel_size must be finite in [0.05, 8.0]"
        );
        Ok(Self {
            voxel_size,
            inv_voxel_size: 1.0 / voxel_size,
            ground_y: 0.0,
            palette: VoxelMaterialPalette::shibuya_default(),
            chunks: HashMap::new(),
            dirty_set: HashSet::new(),
            dirty_queue: Vec::new(),
            meshes: HashMap::new(),
            edit_log: Vec::new(),
            next_cluster_id: 1,
            global_revision: 1,
        })
    }

    #[must_use]
    pub const fn voxel_size(&self) -> f32 {
        self.voxel_size
    }

    #[must_use]
    pub const fn ground_y(&self) -> f32 {
        self.ground_y
    }

    /// Set the structural foundation anchor plane Y in world meters.
    pub fn set_ground_y(&mut self, y: f32) {
        if y.is_finite() {
            self.ground_y = y;
        }
    }

    /// Access the material palette mutably.
    pub fn palette_mut(&mut self) -> &mut VoxelMaterialPalette {
        &mut self.palette
    }

    /// Access the material palette.
    #[must_use]
    pub const fn palette(&self) -> &VoxelMaterialPalette {
        &self.palette
    }

    /// Convert world meters into integer voxel coordinates.
    #[inline]
    #[must_use]
    #[allow(clippy::cast_possible_truncation)]
    pub fn world_to_voxel(&self, p: Vec3) -> IVec3 {
        IVec3::new(
            (p.x * self.inv_voxel_size).floor() as i32,
            (p.y * self.inv_voxel_size).floor() as i32,
            (p.z * self.inv_voxel_size).floor() as i32,
        )
    }

    /// Convert integer voxel coordinates to world-space voxel center in meters.
    #[inline]
    #[must_use]
    #[allow(clippy::cast_precision_loss)]
    pub fn voxel_to_world_center(&self, v: IVec3) -> Vec3 {
        Vec3::new(
            (v.x as f32 + 0.5) * self.voxel_size,
            (v.y as f32 + 0.5) * self.voxel_size,
            (v.z as f32 + 0.5) * self.voxel_size,
        )
    }

    /// Fetch raw `(sdf, material, flags)` at an integer voxel coordinate.
    #[inline]
    #[must_use]
    #[allow(clippy::cast_sign_loss)]
    pub fn get_voxel(&self, vx: i32, vy: i32, vz: i32) -> (i8, u16, u8) {
        let key = ChunkKey::from_voxel(vx, vy, vz);
        let Some(chunk) = self.chunks.get(&key) else {
            return (SDF_AIR, MAT_AIR, 0);
        };
        let lx = (vx & CHUNK_MASK) as usize;
        let ly = (vy & CHUNK_MASK) as usize;
        let lz = (vz & CHUNK_MASK) as usize;
        chunk.get_voxel(lx, ly, lz)
    }

    /// True if the voxel at `(vx, vy, vz)` is solid (`sdf < 0 && mat != 0`).
    #[inline]
    #[must_use]
    pub fn is_solid_voxel(&self, vx: i32, vy: i32, vz: i32) -> bool {
        let (sdf, mat, _) = self.get_voxel(vx, vy, vz);
        sdf < 0 && mat != MAT_AIR
    }

    /// True if the world-space point `p` lies inside a solid voxel.
    #[inline]
    #[must_use]
    pub fn is_solid_at(&self, p: Vec3) -> bool {
        let v = self.world_to_voxel(p);
        self.is_solid_voxel(v.x, v.y, v.z)
    }

    /// Material ID at world-space point `p` (`0` = air).
    #[inline]
    #[must_use]
    pub fn material_at(&self, p: Vec3) -> u16 {
        let v = self.world_to_voxel(p);
        let (sdf, mat, _) = self.get_voxel(v.x, v.y, v.z);
        if sdf < 0 { mat } else { MAT_AIR }
    }

    /// Trilinearly interpolated signed distance (in meters) at world point `p`.
    #[must_use]
    #[allow(clippy::cast_possible_truncation, clippy::cast_precision_loss)]
    pub fn sdf_at(&self, p: Vec3) -> f32 {
        let fx = p.x * self.inv_voxel_size - 0.5;
        let fy = p.y * self.inv_voxel_size - 0.5;
        let fz = p.z * self.inv_voxel_size - 0.5;
        let x0 = fx.floor() as i32;
        let y0 = fy.floor() as i32;
        let z0 = fz.floor() as i32;
        let tx = fx - x0 as f32;
        let ty = fy - y0 as f32;
        let tz = fz - z0 as f32;

        let s = |dx: i32, dy: i32, dz: i32| -> f32 {
            f32::from(self.get_voxel(x0 + dx, y0 + dy, z0 + dz).0) * INV_SDF_SCALE
        };
        let c00 = s(0, 0, 0) + (s(1, 0, 0) - s(0, 0, 0)) * tx;
        let c10 = s(0, 1, 0) + (s(1, 1, 0) - s(0, 1, 0)) * tx;
        let c01 = s(0, 0, 1) + (s(1, 0, 1) - s(0, 0, 1)) * tx;
        let c11 = s(0, 1, 1) + (s(1, 1, 1) - s(0, 1, 1)) * tx;
        let c0 = c00 + (c10 - c00) * ty;
        let c1 = c01 + (c11 - c01) * ty;
        (c0 + (c1 - c0) * tz) * self.voxel_size
    }

    #[inline]
    fn mark_chunk_dirty(&mut self, key: ChunkKey) {
        if let Some(ch) = self.chunks.get_mut(&key) {
            self.global_revision = self.global_revision.wrapping_add(1);
            ch.revision = self.global_revision;
            ch.dirty = true;
        }
        if self.dirty_set.insert(key) {
            self.dirty_queue.push(key);
        }
    }

    fn mark_voxel_and_neighbors_dirty(&mut self, vx: i32, vy: i32, vz: i32) {
        let ck = ChunkKey::from_voxel(vx, vy, vz);
        self.mark_chunk_dirty(ck);
        let lx = vx & CHUNK_MASK;
        let ly = vy & CHUNK_MASK;
        let lz = vz & CHUNK_MASK;
        if lx == 0 {
            self.mark_chunk_dirty(ChunkKey::new(ck.x - 1, ck.y, ck.z));
        } else if lx == CHUNK_MASK {
            self.mark_chunk_dirty(ChunkKey::new(ck.x + 1, ck.y, ck.z));
        }
        if ly == 0 {
            self.mark_chunk_dirty(ChunkKey::new(ck.x, ck.y - 1, ck.z));
        } else if ly == CHUNK_MASK {
            self.mark_chunk_dirty(ChunkKey::new(ck.x, ck.y + 1, ck.z));
        }
        if lz == 0 {
            self.mark_chunk_dirty(ChunkKey::new(ck.x, ck.y, ck.z - 1));
        } else if lz == CHUNK_MASK {
            self.mark_chunk_dirty(ChunkKey::new(ck.x, ck.y, ck.z + 1));
        }
    }

    #[inline]
    #[allow(clippy::cast_sign_loss)]
    fn set_voxel_raw(&mut self, vx: i32, vy: i32, vz: i32, sdf_v: i8, mat_v: u16, flags_v: u8) {
        let key = ChunkKey::from_voxel(vx, vy, vz);
        if sdf_v == SDF_AIR && mat_v == MAT_AIR && !self.chunks.contains_key(&key) {
            return;
        }
        let lx = (vx & CHUNK_MASK) as usize;
        let ly = (vy & CHUNK_MASK) as usize;
        let lz = (vz & CHUNK_MASK) as usize;
        let chunk = self.chunks.entry(key).or_insert_with(VoxelChunk::new_air);
        chunk.set_voxel(lx, ly, lz, sdf_v, mat_v, flags_v);
    }

    #[inline]
    #[allow(clippy::cast_possible_truncation)]
    fn quantize_sdf_voxels(dist_voxels: f32) -> i8 {
        (dist_voxels * SDF_SCALE).round().clamp(-127.0, 127.0) as i8
    }

    /// Stamp a solid axis-aligned box in world meters (writing exact box SDF).
    #[allow(clippy::cast_possible_truncation, clippy::cast_precision_loss)]
    pub fn stamp_box(&mut self, min: Vec3, max: Vec3, mat: u16, flags: u8) -> u32 {
        if mat == MAT_AIR || min.x >= max.x || min.y >= max.y || min.z >= max.z {
            return 0;
        }
        let pad = 2.0 * self.voxel_size;
        let vmin = self.world_to_voxel(min - Vec3::splat(pad));
        let vmax = self.world_to_voxel(max + Vec3::splat(pad));
        let half = (max - min) * 0.5;
        let center = (min + max) * 0.5;
        let mut added = 0_u32;
        let mut touched: HashSet<ChunkKey> = HashSet::new();

        for vy in vmin.y..=vmax.y {
            let wy = (vy as f32 + 0.5) * self.voxel_size;
            let dy = (wy - center.y).abs() - half.y;
            for vz in vmin.z..=vmax.z {
                let wz = (vz as f32 + 0.5) * self.voxel_size;
                let dz = (wz - center.z).abs() - half.z;
                for vx in vmin.x..=vmax.x {
                    let wx = (vx as f32 + 0.5) * self.voxel_size;
                    let dx = (wx - center.x).abs() - half.x;
                    let outside = Vec3::new(dx.max(0.0), dy.max(0.0), dz.max(0.0)).length();
                    let inside = dx.max(dy).max(dz).min(0.0);
                    let dist_v = (outside + inside) * self.inv_voxel_size;
                    let q = Self::quantize_sdf_voxels(dist_v);
                    if q == SDF_AIR {
                        continue;
                    }
                    let (old_s, old_m, old_f) = self.get_voxel(vx, vy, vz);
                    let new_s = old_s.min(q);
                    if new_s < 0 {
                        let was_solid = old_s < 0 && old_m != MAT_AIR;
                        let new_m = if q < 0 { mat } else { old_m };
                        let new_f = if q < 0 { flags | old_f } else { old_f };
                        self.set_voxel_raw(vx, vy, vz, new_s, new_m, new_f);
                        if !was_solid {
                            added += 1;
                        }
                        touched.insert(ChunkKey::from_voxel(vx, vy, vz));
                    } else if new_s < old_s {
                        self.set_voxel_raw(vx, vy, vz, new_s, old_m, old_f);
                        touched.insert(ChunkKey::from_voxel(vx, vy, vz));
                    }
                }
            }
        }
        self.finalize_touched_chunks(&touched);
        added
    }

    /// Stamp a multi-story hollow destructible building with foundation, walls,
    /// interior floor slabs, corner steel pillars, brittle glass windows, and roof.
    #[allow(clippy::cast_possible_truncation, clippy::cast_precision_loss)]
    pub fn stamp_hollow_building(&mut self, spec: BuildingStamp) -> u32 {
        let min = Vec3::new(spec.x - spec.hx, spec.base_y, spec.z - spec.hz);
        let max = Vec3::new(spec.x + spec.hx, spec.top_y, spec.z + spec.hz);
        if min.x >= max.x || min.y >= max.y || min.z >= max.z {
            return 0;
        }
        let vs = self.voxel_size;
        let wall_t = spec.wall_thickness.max(vs);
        let vmin = self.world_to_voxel(min);
        let vmax = self.world_to_voxel(max - Vec3::splat(1e-4));
        let mut added = 0_u32;
        let mut touched: HashSet<ChunkKey> = HashSet::new();

        for vy in vmin.y..=vmax.y {
            let wy = (vy as f32 + 0.5) * vs;
            let rel_y = wy - spec.base_y;
            let is_foundation = vy == vmin.y;
            let is_roof = vy == vmax.y;
            let is_floor_slab = spec.floor_height > vs * 2.0
                && !is_foundation
                && !is_roof
                && (rel_y % spec.floor_height) < vs;
            let story_y = if spec.floor_height > 0.5 {
                rel_y % spec.floor_height
            } else {
                rel_y
            };
            let is_window_band = spec.window_mat != MAT_AIR
                && !is_foundation
                && !is_roof
                && !is_floor_slab
                && rel_y > 1.0
                && story_y > 0.9
                && story_y < (spec.floor_height - 0.8).max(1.6);

            for vz in vmin.z..=vmax.z {
                let wz = (vz as f32 + 0.5) * vs;
                let dist_z = (spec.hz - (wz - spec.z).abs()).max(0.0);
                let on_z_wall = dist_z < wall_t;
                for vx in vmin.x..=vmax.x {
                    let wx = (vx as f32 + 0.5) * vs;
                    let dist_x = (spec.hx - (wx - spec.x).abs()).max(0.0);
                    let on_x_wall = dist_x < wall_t;
                    let is_corner = dist_x < wall_t * 1.4 && dist_z < wall_t * 1.4;
                    let is_shell = on_x_wall || on_z_wall;

                    let (mat, flags) = if is_foundation {
                        let f = if spec.anchor_foundation {
                            FLAG_ANCHORED
                        } else {
                            0
                        };
                        (spec.floor_mat, f)
                    } else if is_roof || is_floor_slab {
                        (spec.floor_mat, 0)
                    } else if is_corner {
                        (spec.pillar_mat, 0)
                    } else if is_shell {
                        let along = if on_x_wall {
                            (wz - min.z) / (vs * 2.0)
                        } else {
                            (wx - min.x) / (vs * 2.0)
                        };
                        let window_col = (along.floor() as i32).rem_euclid(3) == 1;
                        if is_window_band && window_col {
                            (spec.window_mat, FLAG_BRITTLE)
                        } else {
                            (spec.wall_mat, 0)
                        }
                    } else {
                        continue;
                    };

                    let (old_s, old_m, _) = self.get_voxel(vx, vy, vz);
                    let was_solid = old_s < 0 && old_m != MAT_AIR;
                    self.set_voxel_raw(vx, vy, vz, -SDF_SCALE as i8, mat, flags);
                    if !was_solid {
                        added += 1;
                    }
                    touched.insert(ChunkKey::from_voxel(vx, vy, vz));
                }
            }
        }
        self.finalize_touched_chunks(&touched);
        added
    }

    /// Stamp a continuous heightfield terrain or street surface (`heights.len() == nx * nz`).
    ///
    /// # Errors
    /// Returns an error if `heights.len() != nx * nz` or `cell_size <= 0.0`.
    #[allow(clippy::cast_possible_truncation, clippy::cast_precision_loss)]
    pub fn stamp_heightfield(
        &mut self,
        min_x: f32,
        min_z: f32,
        nx: usize,
        nz: usize,
        cell_size: f32,
        heights: &[f32],
        surface_mat: u16,
        bedrock_y: f32,
    ) -> Result<u32> {
        ensure!(
            nx >= 2 && nz >= 2 && heights.len() == nx * nz,
            "heightfield dimensions must match heights.len() (min 2x2)"
        );
        ensure!(
            cell_size.is_finite() && cell_size > 0.0,
            "cell_size must be positive"
        );
        let max_x = min_x + (nx - 1) as f32 * cell_size;
        let max_z = min_z + (nz - 1) as f32 * cell_size;
        let max_h = heights
            .iter()
            .copied()
            .filter(|v| v.is_finite())
            .fold(bedrock_y, f32::max);
        let vmin = self.world_to_voxel(Vec3::new(min_x, bedrock_y, min_z));
        let vmax = self.world_to_voxel(Vec3::new(max_x, max_h + 2.0 * self.voxel_size, max_z));
        let mut added = 0_u32;
        let mut touched: HashSet<ChunkKey> = HashSet::new();

        for vz in vmin.z..=vmax.z {
            let wz = (vz as f32 + 0.5) * self.voxel_size;
            let gz = ((wz - min_z) / cell_size).clamp(0.0, (nz - 1) as f32);
            let z0 = (gz.floor() as usize).min(nz - 2);
            let tz = gz - z0 as f32;
            for vx in vmin.x..=vmax.x {
                let wx = (vx as f32 + 0.5) * self.voxel_size;
                let gx = ((wx - min_x) / cell_size).clamp(0.0, (nx - 1) as f32);
                let x0 = (gx.floor() as usize).min(nx - 2);
                let tx = gx - x0 as f32;
                let h00 = heights[z0 * nx + x0];
                let h10 = heights[z0 * nx + x0 + 1];
                let h01 = heights[(z0 + 1) * nx + x0];
                let h11 = heights[(z0 + 1) * nx + x0 + 1];
                let h0 = h00 + (h10 - h00) * tx;
                let h1 = h01 + (h11 - h01) * tx;
                let surface_y = h0 + (h1 - h0) * tz;

                for vy in vmin.y..=vmax.y {
                    let wy = (vy as f32 + 0.5) * self.voxel_size;
                    let dist_v = (wy - surface_y) * self.inv_voxel_size;
                    let q = Self::quantize_sdf_voxels(dist_v);
                    if q == SDF_AIR {
                        continue;
                    }
                    let is_bedrock = wy <= bedrock_y + self.voxel_size;
                    let mat = if is_bedrock {
                        shibuya_mat::BEDROCK
                    } else {
                        surface_mat
                    };
                    let flags = if is_bedrock { FLAG_ANCHORED } else { 0 };
                    let (old_s, old_m, old_f) = self.get_voxel(vx, vy, vz);
                    let new_s = old_s.min(q);
                    if new_s < 0 {
                        let was_solid = old_s < 0 && old_m != MAT_AIR;
                        let new_m = if q < 0 { mat } else { old_m };
                        self.set_voxel_raw(vx, vy, vz, new_s, new_m, flags | old_f);
                        if !was_solid {
                            added += 1;
                        }
                        touched.insert(ChunkKey::from_voxel(vx, vy, vz));
                    } else if new_s < old_s {
                        self.set_voxel_raw(vx, vy, vz, new_s, old_m, old_f);
                        touched.insert(ChunkKey::from_voxel(vx, vy, vz));
                    }
                }
            }
        }
        self.finalize_touched_chunks(&touched);
        Ok(added)
    }

    /// Carve a spherical explosion crater, scorching surviving boundary voxels.
    pub fn carve_sphere(
        &mut self,
        center: Vec3,
        radius: f32,
        power: u8,
        scorch_thickness: f32,
    ) -> CarveReceipt {
        let op = VoxelEditOp::CarveSphere {
            center: center.to_array(),
            radius,
            power,
            scorch_thickness,
        };
        self.edit_log.push(op);
        self.apply_edit_inner(op)
    }

    /// Carve a cylindrical/capsule tunnel from `a` to `b` (railgun, laser, dash breach).
    pub fn carve_capsule(
        &mut self,
        a: Vec3,
        b: Vec3,
        radius: f32,
        power: u8,
        scorch_thickness: f32,
    ) -> CarveReceipt {
        let op = VoxelEditOp::CarveCapsule {
            a: a.to_array(),
            b: b.to_array(),
            radius,
            power,
            scorch_thickness,
        };
        self.edit_log.push(op);
        self.apply_edit_inner(op)
    }

    /// Carve an axis-aligned rectangular doorway or breach cutout.
    pub fn carve_box(&mut self, min: Vec3, max: Vec3, power: u8) -> CarveReceipt {
        let op = VoxelEditOp::CarveBox {
            min: min.to_array(),
            max: max.to_array(),
            power,
        };
        self.edit_log.push(op);
        self.apply_edit_inner(op)
    }

    /// Add a smooth solid sphere (terrain sculpting or tactical cover).
    pub fn add_sphere(&mut self, center: Vec3, radius: f32, mat: u16, flags: u8) -> CarveReceipt {
        let op = VoxelEditOp::AddSphere {
            center: center.to_array(),
            radius,
            mat,
            flags,
        };
        self.edit_log.push(op);
        self.apply_edit_inner(op)
    }

    /// Add a solid box and record it in the deterministic edit log.
    pub fn add_box(&mut self, min: Vec3, max: Vec3, mat: u16, flags: u8) -> CarveReceipt {
        let op = VoxelEditOp::AddBox {
            min: min.to_array(),
            max: max.to_array(),
            mat,
            flags,
        };
        self.edit_log.push(op);
        self.apply_edit_inner(op)
    }

    /// Apply a previously recorded [`VoxelEditOp`] (e.g. from network replication).
    pub fn apply_edit(&mut self, op: VoxelEditOp) -> CarveReceipt {
        self.edit_log.push(op);
        self.apply_edit_inner(op)
    }

    #[allow(
        clippy::cast_possible_truncation,
        clippy::cast_precision_loss,
        clippy::too_many_lines
    )]
    fn apply_edit_inner(&mut self, op: VoxelEditOp) -> CarveReceipt {
        let mut receipt = CarveReceipt::default();
        let mut touched: HashSet<ChunkKey> = HashSet::new();
        let mut removed_pos_sum = Vec3::ZERO;
        let mut mat_counts: HashMap<u16, u32> = HashMap::new();

        match op {
            VoxelEditOp::CarveSphere {
                center,
                radius,
                power,
                scorch_thickness,
            } => {
                if !radius.is_finite() || radius <= 0.0 {
                    return receipt;
                }
                let c = Vec3::from_array(center);
                let scorch = scorch_thickness.max(0.0);
                let pad = radius + scorch + self.voxel_size * 1.5;
                let vmin = self.world_to_voxel(c - Vec3::splat(pad));
                let vmax = self.world_to_voxel(c + Vec3::splat(pad));
                for vy in vmin.y..=vmax.y {
                    let wy = (vy as f32 + 0.5) * self.voxel_size;
                    for vz in vmin.z..=vmax.z {
                        let wz = (vz as f32 + 0.5) * self.voxel_size;
                        for vx in vmin.x..=vmax.x {
                            let wx = (vx as f32 + 0.5) * self.voxel_size;
                            let dist = Vec3::new(wx - c.x, wy - c.y, wz - c.z).length();
                            if dist > radius + scorch + self.voxel_size {
                                continue;
                            }
                            let (old_s, old_m, old_f) = self.get_voxel(vx, vy, vz);
                            if old_m == MAT_AIR && old_s == SDF_AIR {
                                continue;
                            }
                            let def = self.palette.get(old_m);
                            if old_m != MAT_AIR && (def.hardness == 255 || power < def.hardness) {
                                continue;
                            }
                            // Subtract sphere: carve SDF = radius - dist (positive inside sphere).
                            let carve_sdf_v = (radius - dist) * self.inv_voxel_size;
                            let carve_q = Self::quantize_sdf_voxels(carve_sdf_v);
                            if dist <= radius {
                                let new_s = old_s.max(carve_q).max(1);
                                let was_solid = old_s < 0 && old_m != MAT_AIR;
                                self.set_voxel_raw(vx, vy, vz, new_s, MAT_AIR, 0);
                                if was_solid {
                                    receipt.removed_voxels += 1;
                                    removed_pos_sum += Vec3::new(wx, wy, wz);
                                    *mat_counts.entry(old_m).or_insert(0) += 1;
                                }
                                touched.insert(ChunkKey::from_voxel(vx, vy, vz));
                                self.mark_voxel_and_neighbors_dirty(vx, vy, vz);
                            } else if old_s < 0 && old_m != MAT_AIR {
                                let new_s = old_s.max(carve_q);
                                let in_scorch = dist <= radius + scorch;
                                let new_m = if in_scorch && def.scorched_mat != MAT_AIR {
                                    def.scorched_mat
                                } else {
                                    old_m
                                };
                                let new_f = if in_scorch {
                                    old_f | FLAG_DAMAGED
                                } else {
                                    old_f
                                };
                                if new_s != old_s || new_m != old_m || new_f != old_f {
                                    self.set_voxel_raw(vx, vy, vz, new_s, new_m, new_f);
                                    if in_scorch {
                                        receipt.scorched_voxels += 1;
                                    }
                                    touched.insert(ChunkKey::from_voxel(vx, vy, vz));
                                    self.mark_voxel_and_neighbors_dirty(vx, vy, vz);
                                }
                            }
                        }
                    }
                }
            }
            VoxelEditOp::CarveCapsule {
                a,
                b,
                radius,
                power,
                scorch_thickness,
            } => {
                if !radius.is_finite() || radius <= 0.0 {
                    return receipt;
                }
                let pa = Vec3::from_array(a);
                let pb = Vec3::from_array(b);
                let ab = pb - pa;
                let ab_len_sq = ab.length_squared();
                let scorch = scorch_thickness.max(0.0);
                let pad = radius + scorch + self.voxel_size * 1.5;
                let vmin = self.world_to_voxel(pa.min(pb) - Vec3::splat(pad));
                let vmax = self.world_to_voxel(pa.max(pb) + Vec3::splat(pad));
                for vy in vmin.y..=vmax.y {
                    let wy = (vy as f32 + 0.5) * self.voxel_size;
                    for vz in vmin.z..=vmax.z {
                        let wz = (vz as f32 + 0.5) * self.voxel_size;
                        for vx in vmin.x..=vmax.x {
                            let wx = (vx as f32 + 0.5) * self.voxel_size;
                            let p = Vec3::new(wx, wy, wz);
                            let t = if ab_len_sq > 1e-8 {
                                ((p - pa).dot(ab) / ab_len_sq).clamp(0.0, 1.0)
                            } else {
                                0.0
                            };
                            let dist = (p - (pa + ab * t)).length();
                            if dist > radius + scorch + self.voxel_size {
                                continue;
                            }
                            let (old_s, old_m, old_f) = self.get_voxel(vx, vy, vz);
                            if old_m == MAT_AIR && old_s == SDF_AIR {
                                continue;
                            }
                            let def = self.palette.get(old_m);
                            if old_m != MAT_AIR && (def.hardness == 255 || power < def.hardness) {
                                continue;
                            }
                            let carve_q =
                                Self::quantize_sdf_voxels((radius - dist) * self.inv_voxel_size);
                            if dist <= radius {
                                let was_solid = old_s < 0 && old_m != MAT_AIR;
                                self.set_voxel_raw(
                                    vx,
                                    vy,
                                    vz,
                                    old_s.max(carve_q).max(1),
                                    MAT_AIR,
                                    0,
                                );
                                if was_solid {
                                    receipt.removed_voxels += 1;
                                    removed_pos_sum += p;
                                    *mat_counts.entry(old_m).or_insert(0) += 1;
                                }
                                touched.insert(ChunkKey::from_voxel(vx, vy, vz));
                                self.mark_voxel_and_neighbors_dirty(vx, vy, vz);
                            } else if old_s < 0 && old_m != MAT_AIR {
                                let new_s = old_s.max(carve_q);
                                let in_scorch = dist <= radius + scorch;
                                let new_m = if in_scorch && def.scorched_mat != MAT_AIR {
                                    def.scorched_mat
                                } else {
                                    old_m
                                };
                                let new_f = if in_scorch {
                                    old_f | FLAG_DAMAGED
                                } else {
                                    old_f
                                };
                                if new_s != old_s || new_m != old_m || new_f != old_f {
                                    self.set_voxel_raw(vx, vy, vz, new_s, new_m, new_f);
                                    if in_scorch {
                                        receipt.scorched_voxels += 1;
                                    }
                                    touched.insert(ChunkKey::from_voxel(vx, vy, vz));
                                    self.mark_voxel_and_neighbors_dirty(vx, vy, vz);
                                }
                            }
                        }
                    }
                }
            }
            VoxelEditOp::CarveBox { min, max, power } => {
                let bmin = Vec3::from_array(min);
                let bmax = Vec3::from_array(max);
                if bmin.x >= bmax.x || bmin.y >= bmax.y || bmin.z >= bmax.z {
                    return receipt;
                }
                let vmin = self.world_to_voxel(bmin);
                let vmax = self.world_to_voxel(bmax - Vec3::splat(1e-4));
                for vy in vmin.y..=vmax.y {
                    let wy = (vy as f32 + 0.5) * self.voxel_size;
                    for vz in vmin.z..=vmax.z {
                        let wz = (vz as f32 + 0.5) * self.voxel_size;
                        for vx in vmin.x..=vmax.x {
                            let (old_s, old_m, _) = self.get_voxel(vx, vy, vz);
                            if old_s >= 0 || old_m == MAT_AIR {
                                continue;
                            }
                            let def = self.palette.get(old_m);
                            if def.hardness == 255 || power < def.hardness {
                                continue;
                            }
                            self.set_voxel_raw(vx, vy, vz, SDF_AIR, MAT_AIR, 0);
                            receipt.removed_voxels += 1;
                            removed_pos_sum +=
                                Vec3::new((vx as f32 + 0.5) * self.voxel_size, wy, wz);
                            *mat_counts.entry(old_m).or_insert(0) += 1;
                            touched.insert(ChunkKey::from_voxel(vx, vy, vz));
                            self.mark_voxel_and_neighbors_dirty(vx, vy, vz);
                        }
                    }
                }
            }
            VoxelEditOp::AddSphere {
                center,
                radius,
                mat,
                flags,
            } => {
                if mat == MAT_AIR || !radius.is_finite() || radius <= 0.0 {
                    return receipt;
                }
                let c = Vec3::from_array(center);
                let pad = radius + self.voxel_size * 1.5;
                let vmin = self.world_to_voxel(c - Vec3::splat(pad));
                let vmax = self.world_to_voxel(c + Vec3::splat(pad));
                for vy in vmin.y..=vmax.y {
                    let wy = (vy as f32 + 0.5) * self.voxel_size;
                    for vz in vmin.z..=vmax.z {
                        let wz = (vz as f32 + 0.5) * self.voxel_size;
                        for vx in vmin.x..=vmax.x {
                            let wx = (vx as f32 + 0.5) * self.voxel_size;
                            let dist = Vec3::new(wx - c.x, wy - c.y, wz - c.z).length();
                            let q =
                                Self::quantize_sdf_voxels((dist - radius) * self.inv_voxel_size);
                            if q == SDF_AIR {
                                continue;
                            }
                            let (old_s, old_m, old_f) = self.get_voxel(vx, vy, vz);
                            let new_s = old_s.min(q);
                            if new_s < 0 {
                                let was_solid = old_s < 0 && old_m != MAT_AIR;
                                let new_m = if q < 0 { mat } else { old_m };
                                self.set_voxel_raw(vx, vy, vz, new_s, new_m, flags | old_f);
                                if !was_solid {
                                    receipt.added_voxels += 1;
                                }
                                touched.insert(ChunkKey::from_voxel(vx, vy, vz));
                                self.mark_voxel_and_neighbors_dirty(vx, vy, vz);
                            } else if new_s < old_s {
                                self.set_voxel_raw(vx, vy, vz, new_s, old_m, old_f);
                                touched.insert(ChunkKey::from_voxel(vx, vy, vz));
                                self.mark_voxel_and_neighbors_dirty(vx, vy, vz);
                            }
                        }
                    }
                }
            }
            VoxelEditOp::AddBox {
                min,
                max,
                mat,
                flags,
            } => {
                receipt.added_voxels =
                    self.stamp_box(Vec3::from_array(min), Vec3::from_array(max), mat, flags);
                return receipt;
            }
        }

        for &ck in &touched {
            if let Some(ch) = self.chunks.get_mut(&ck) {
                ch.try_compress();
            }
        }
        let mut affected: Vec<ChunkKey> = touched.into_iter().collect();
        affected.sort_unstable();
        receipt.affected_chunks = affected;
        if receipt.removed_voxels > 0 {
            receipt.debris_center = removed_pos_sum / receipt.removed_voxels as f32;
            receipt.dominant_removed_mat = mat_counts
                .into_iter()
                .max_by_key(|&(_, count)| count)
                .map_or(MAT_AIR, |(m, _)| m);
        }
        receipt
    }

    fn finalize_touched_chunks(&mut self, touched: &HashSet<ChunkKey>) {
        for &ck in touched {
            if let Some(ch) = self.chunks.get_mut(&ck) {
                ch.try_compress();
            }
            self.mark_chunk_dirty(ck);
            for (dx, dy, dz) in [
                (-1, 0, 0),
                (1, 0, 0),
                (0, -1, 0),
                (0, 1, 0),
                (0, 0, -1),
                (0, 0, 1),
            ] {
                let nk = ChunkKey::new(ck.x + dx, ck.y + dy, ck.z + dz);
                if self.chunks.contains_key(&nk) {
                    self.mark_chunk_dirty(nk);
                }
            }
        }
    }

    /// Detect and detach unsupported floating structural islands inside a bounded
    /// world box around `region_center` (`half_extents`), removing them from the
    /// static voxel grid and returning ready-to-render rigid-body [`DetachedCluster`]s.
    ///
    /// A voxel is considered supported if it reaches any voxel that:
    /// - has `FLAG_ANCHORED`, OR
    /// - lies at or below `ground_y + voxel_size`, OR
    /// - touches the outer boundary of the search box (so distant intact
    ///   structures outside the local blast neighborhood stay anchored).
    #[allow(
        clippy::cast_possible_truncation,
        clippy::cast_precision_loss,
        clippy::cast_sign_loss,
        clippy::too_many_lines
    )]
    pub fn extract_detached_islands(
        &mut self,
        region_center: Vec3,
        half_extents: Vec3,
        blast_origin: Vec3,
        impulse_speed: f32,
        max_clusters: usize,
    ) -> Vec<DetachedCluster> {
        let bmin = self.world_to_voxel(region_center - half_extents);
        let bmax = self.world_to_voxel(region_center + half_extents);
        let sx = (bmax.x - bmin.x + 1).clamp(1, 96) as usize;
        let sy = (bmax.y - bmin.y + 1).clamp(1, 96) as usize;
        let sz = (bmax.z - bmin.z + 1).clamp(1, 96) as usize;
        let total = sx * sy * sz;
        let ground_vy = (self.ground_y * self.inv_voxel_size).floor() as i32;

        // 0 = empty, 1 = solid unvisited, 2 = anchored/supported, 3 = visited detached
        let mut state = vec![0_u8; total];
        let mut queue: VecDeque<usize> = VecDeque::new();
        let idx_of = |x: usize, y: usize, z: usize| -> usize { (y * sz + z) * sx + x };

        for y in 0..sy {
            let vy = bmin.y + y as i32;
            for z in 0..sz {
                let vz = bmin.z + z as i32;
                for x in 0..sx {
                    let vx = bmin.x + x as i32;
                    let (sdf, mat, flags) = self.get_voxel(vx, vy, vz);
                    if sdf < 0 && mat != MAT_AIR {
                        let i = idx_of(x, y, z);
                        let on_boundary =
                            x == 0 || x + 1 == sx || y == 0 || y + 1 == sy || z == 0 || z + 1 == sz;
                        let anchored =
                            (flags & FLAG_ANCHORED) != 0 || vy <= ground_vy || on_boundary;
                        if anchored {
                            state[i] = 2;
                            queue.push_back(i);
                        } else {
                            state[i] = 1;
                        }
                    }
                }
            }
        }

        // 1) Flood-fill all structurally supported voxels from anchors/boundaries.
        let stride_z = sx;
        let stride_y = sx * sz;
        while let Some(cur) = queue.pop_front() {
            let x = cur % sx;
            let rem = cur / sx;
            let z = rem % sz;
            let y = rem / sz;
            if x > 0 && state[cur - 1] == 1 {
                state[cur - 1] = 2;
                queue.push_back(cur - 1);
            }
            if x + 1 < sx && state[cur + 1] == 1 {
                state[cur + 1] = 2;
                queue.push_back(cur + 1);
            }
            if z > 0 && state[cur - stride_z] == 1 {
                state[cur - stride_z] = 2;
                queue.push_back(cur - stride_z);
            }
            if z + 1 < sz && state[cur + stride_z] == 1 {
                state[cur + stride_z] = 2;
                queue.push_back(cur + stride_z);
            }
            if y > 0 && state[cur - stride_y] == 1 {
                state[cur - stride_y] = 2;
                queue.push_back(cur - stride_y);
            }
            if y + 1 < sy && state[cur + stride_y] == 1 {
                state[cur + stride_y] = 2;
                queue.push_back(cur + stride_y);
            }
        }

        // 2) Extract each remaining unsupported connected component as a detached rigid body.
        let mut clusters = Vec::new();
        let mut comp_voxels: Vec<(IVec3, u16, u8)> = Vec::new();
        let mut touched_chunks: HashSet<ChunkKey> = HashSet::new();

        for start in 0..total {
            if state[start] != 1 {
                continue;
            }
            if clusters.len() >= max_clusters {
                break;
            }
            comp_voxels.clear();
            state[start] = 3;
            queue.push_back(start);

            let mut min_v = IVec3::splat(i32::MAX);
            let mut max_v = IVec3::splat(i32::MIN);
            let mut mass = 0.0_f32;
            let mut weighted_pos = Vec3::ZERO;
            let mut mat_counts: HashMap<u16, u32> = HashMap::new();
            let v_vol = self.voxel_size * self.voxel_size * self.voxel_size;

            while let Some(cur) = queue.pop_front() {
                let x = cur % sx;
                let rem = cur / sx;
                let z = rem % sz;
                let y = rem / sz;
                let v = IVec3::new(bmin.x + x as i32, bmin.y + y as i32, bmin.z + z as i32);
                let (_, mat, flags) = self.get_voxel(v.x, v.y, v.z);
                let dm = (self.palette.get(mat).density * v_vol).max(1.0);
                let wp = self.voxel_to_world_center(v);
                mass += dm;
                weighted_pos += wp * dm;
                min_v = min_v.min(v);
                max_v = max_v.max(v);
                *mat_counts.entry(mat).or_insert(0) += 1;
                comp_voxels.push((v, mat, flags));

                if x > 0 && state[cur - 1] == 1 {
                    state[cur - 1] = 3;
                    queue.push_back(cur - 1);
                }
                if x + 1 < sx && state[cur + 1] == 1 {
                    state[cur + 1] = 3;
                    queue.push_back(cur + 1);
                }
                if z > 0 && state[cur - stride_z] == 1 {
                    state[cur - stride_z] = 3;
                    queue.push_back(cur - stride_z);
                }
                if z + 1 < sz && state[cur + stride_z] == 1 {
                    state[cur + stride_z] = 3;
                    queue.push_back(cur + stride_z);
                }
                if y > 0 && state[cur - stride_y] == 1 {
                    state[cur - stride_y] = 3;
                    queue.push_back(cur - stride_y);
                }
                if y + 1 < sy && state[cur + stride_y] == 1 {
                    state[cur + stride_y] = 3;
                    queue.push_back(cur + stride_y);
                }
            }

            // Remove detached voxels from static world.
            for &(v, _, _) in &comp_voxels {
                self.set_voxel_raw(v.x, v.y, v.z, SDF_AIR, MAT_AIR, 0);
                touched_chunks.insert(ChunkKey::from_voxel(v.x, v.y, v.z));
                self.mark_voxel_and_neighbors_dirty(v.x, v.y, v.z);
            }

            let center = weighted_pos / mass.max(1e-3);
            let half_extents = Vec3::new(
                (max_v.x - min_v.x + 1) as f32,
                (max_v.y - min_v.y + 1) as f32,
                (max_v.z - min_v.z + 1) as f32,
            ) * (self.voxel_size * 0.5);
            let dominant_mat = mat_counts
                .into_iter()
                .max_by_key(|&(_, c)| c)
                .map_or(shibuya_mat::RUBBLE, |(m, _)| m);
            let geometry = self.mesh_detached_cluster(&comp_voxels, min_v, max_v, center);
            let out_dir = (center - blast_origin + Vec3::new(0.0, 0.35, 0.0)).normalize_or_zero();
            let id = self.next_cluster_id;
            self.next_cluster_id = self.next_cluster_id.wrapping_add(1);
            let spin = Vec3::new(
                ((id.wrapping_mul(37) % 100) as f32 / 50.0 - 1.0) * 2.5,
                ((id.wrapping_mul(73) % 100) as f32 / 50.0 - 1.0) * 1.5,
                ((id.wrapping_mul(113) % 100) as f32 / 50.0 - 1.0) * 2.5,
            );

            clusters.push(DetachedCluster {
                id,
                center,
                half_extents,
                mass,
                voxel_count: comp_voxels.len() as u32,
                velocity: out_dir * impulse_speed,
                angular_velocity: spin,
                dominant_mat,
                geometry,
            });
        }

        for &ck in &touched_chunks {
            if let Some(ch) = self.chunks.get_mut(&ck) {
                ch.try_compress();
            }
        }
        clusters
    }

    #[allow(
        clippy::cast_possible_truncation,
        clippy::cast_precision_loss,
        clippy::cast_sign_loss
    )]
    fn mesh_detached_cluster(
        &self,
        voxels: &[(IVec3, u16, u8)],
        min_v: IVec3,
        max_v: IVec3,
        center: Vec3,
    ) -> Geometry {
        let sx = (max_v.x - min_v.x + 1) as usize;
        let sy = (max_v.y - min_v.y + 1) as usize;
        let sz = (max_v.z - min_v.z + 1) as usize;
        let mut grid = vec![(0_u16, 0_u8); sx * sy * sz];
        let gidx = |x: usize, y: usize, z: usize| (y * sz + z) * sx + x;
        for &(v, m, f) in voxels {
            grid[gidx(
                (v.x - min_v.x) as usize,
                (v.y - min_v.y) as usize,
                (v.z - min_v.z) as usize,
            )] = (m, f);
        }
        let mut vertices = Vec::with_capacity(voxels.len() * 8);
        let mut indices = Vec::with_capacity(voxels.len() * 12);
        let vs = self.voxel_size;
        let is_solid = |x: isize, y: isize, z: isize| -> bool {
            if x < 0 || y < 0 || z < 0 || x >= sx as isize || y >= sy as isize || z >= sz as isize {
                return false;
            }
            grid[gidx(x as usize, y as usize, z as usize)].0 != MAT_AIR
        };
        let dirs: [([isize; 3], [f32; 3], [[f32; 3]; 4]); 6] = [
            (
                [1, 0, 0],
                [1.0, 0.0, 0.0],
                [
                    [1.0, 0.0, 1.0],
                    [1.0, 0.0, 0.0],
                    [1.0, 1.0, 0.0],
                    [1.0, 1.0, 1.0],
                ],
            ),
            (
                [-1, 0, 0],
                [-1.0, 0.0, 0.0],
                [
                    [0.0, 0.0, 0.0],
                    [0.0, 0.0, 1.0],
                    [0.0, 1.0, 1.0],
                    [0.0, 1.0, 0.0],
                ],
            ),
            (
                [0, 1, 0],
                [0.0, 1.0, 0.0],
                [
                    [0.0, 1.0, 1.0],
                    [1.0, 1.0, 1.0],
                    [1.0, 1.0, 0.0],
                    [0.0, 1.0, 0.0],
                ],
            ),
            (
                [0, -1, 0],
                [0.0, -1.0, 0.0],
                [
                    [0.0, 0.0, 0.0],
                    [1.0, 0.0, 0.0],
                    [1.0, 0.0, 1.0],
                    [0.0, 0.0, 1.0],
                ],
            ),
            (
                [0, 0, 1],
                [0.0, 0.0, 1.0],
                [
                    [0.0, 0.0, 1.0],
                    [1.0, 0.0, 1.0],
                    [1.0, 1.0, 1.0],
                    [0.0, 1.0, 1.0],
                ],
            ),
            (
                [0, 0, -1],
                [0.0, 0.0, -1.0],
                [
                    [1.0, 0.0, 0.0],
                    [0.0, 0.0, 0.0],
                    [0.0, 1.0, 0.0],
                    [1.0, 1.0, 0.0],
                ],
            ),
        ];
        for &(v, mat, flags) in voxels {
            let x = (v.x - min_v.x) as isize;
            let y = (v.y - min_v.y) as isize;
            let z = (v.z - min_v.z) as isize;
            let mut col = self.palette.get(mat).color;
            if (flags & FLAG_DAMAGED) != 0 {
                col[0] *= 0.68;
                col[1] *= 0.65;
                col[2] *= 0.65;
            }
            let base_p = Vec3::new(v.x as f32 * vs, v.y as f32 * vs, v.z as f32 * vs) - center;
            for &(d, normal, corners) in &dirs {
                if is_solid(x + d[0], y + d[1], z + d[2]) {
                    continue;
                }
                let base_i = vertices.len() as u32;
                let uvs = [[0.0, 0.0], [vs, 0.0], [vs, vs], [0.0, vs]];
                for (ci, c) in corners.iter().enumerate() {
                    vertices.push(Vertex {
                        position: [
                            base_p.x + c[0] * vs,
                            base_p.y + c[1] * vs,
                            base_p.z + c[2] * vs,
                        ],
                        normal,
                        uv: uvs[ci],
                        color: col,
                    });
                }
                indices.extend_from_slice(&[
                    base_i,
                    base_i + 1,
                    base_i + 2,
                    base_i,
                    base_i + 2,
                    base_i + 3,
                ]);
            }
        }
        Geometry { vertices, indices }
    }

    /// Return the list of currently dirty chunks awaiting remesh.
    #[must_use]
    pub fn dirty_chunks(&self) -> &[ChunkKey] {
        &self.dirty_queue
    }

    /// Remesh up to `budget` dirty chunks (prioritizing those closest to `focus`),
    /// returning the updated chunk keys.
    #[allow(clippy::cast_precision_loss)]
    pub fn remesh_dirty(
        &mut self,
        budget: usize,
        mode: VoxelMeshMode,
        lod: u8,
        focus: Vec3,
    ) -> Vec<ChunkKey> {
        if self.dirty_queue.is_empty() || budget == 0 {
            return Vec::new();
        }
        let chunk_world = CHUNK_SIZE as f32 * self.voxel_size;
        let fc = focus / chunk_world;
        self.dirty_queue.sort_by(|a, b| {
            let da = (a.x as f32 + 0.5 - fc.x).powi(2)
                + (a.y as f32 + 0.5 - fc.y).powi(2)
                + (a.z as f32 + 0.5 - fc.z).powi(2);
            let db = (b.x as f32 + 0.5 - fc.x).powi(2)
                + (b.y as f32 + 0.5 - fc.y).powi(2)
                + (b.z as f32 + 0.5 - fc.z).powi(2);
            db.total_cmp(&da) // nearest at end for O(1) pop
        });
        let count = budget.min(self.dirty_queue.len());
        let mut updated = Vec::with_capacity(count);
        for _ in 0..count {
            if let Some(key) = self.dirty_queue.pop() {
                self.dirty_set.remove(&key);
                if let Some(mesh) = self.remesh_chunk(key, mode, lod) {
                    self.meshes.insert(key, mesh);
                } else {
                    self.meshes.remove(&key);
                }
                if let Some(ch) = self.chunks.get_mut(&key) {
                    ch.dirty = false;
                }
                updated.push(key);
            }
        }
        updated
    }

    /// Get the cached [`ChunkMesh`] for a chunk, if non-empty.
    #[must_use]
    pub fn chunk_mesh(&self, key: ChunkKey) -> Option<&ChunkMesh> {
        self.meshes.get(&key)
    }

    /// Iterate all non-empty cached chunk meshes.
    pub fn all_chunk_meshes(&self) -> impl Iterator<Item = &ChunkMesh> {
        self.meshes.values()
    }

    /// Build a renderable mesh for one chunk using the chosen [`VoxelMeshMode`].
    #[must_use]
    pub fn remesh_chunk(&self, key: ChunkKey, mode: VoxelMeshMode, lod: u8) -> Option<ChunkMesh> {
        let ch = self.chunks.get(&key)?;
        if ch.is_uniform_air() && mode == VoxelMeshMode::BlockyGreedy {
            return None;
        }
        let geom = match mode {
            VoxelMeshMode::BlockyGreedy => self.mesh_chunk_blocky_greedy(key),
            VoxelMeshMode::SmoothSurfaceNets => self.mesh_chunk_surface_nets(key, lod.min(2)),
        };
        if geom.indices.is_empty() {
            return None;
        }
        #[allow(clippy::cast_precision_loss)]
        let chunk_world = CHUNK_SIZE as f32 * self.voxel_size;
        #[allow(clippy::cast_precision_loss)]
        let bounds_min = Vec3::new(
            key.x as f32 * chunk_world,
            key.y as f32 * chunk_world,
            key.z as f32 * chunk_world,
        );
        Some(ChunkMesh {
            key,
            lod: if mode == VoxelMeshMode::SmoothSurfaceNets {
                lod.min(2)
            } else {
                0
            },
            revision: ch.revision,
            geometry: geom,
            bounds_min,
            bounds_max: bounds_min + Vec3::splat(chunk_world),
        })
    }

    /// 2D Greedy Quad Merger with 4-level baked voxel ambient occlusion and
    /// cross-chunk border culling (18x18x18 padded neighborhood).
    #[allow(
        clippy::cast_possible_truncation,
        clippy::cast_precision_loss,
        clippy::cast_sign_loss,
        clippy::too_many_lines
    )]
    fn mesh_chunk_blocky_greedy(&self, key: ChunkKey) -> Geometry {
        const P: usize = CHUNK_SIZE + 2; // 18
        let mut mat_pad = [0_u16; P * P * P];
        let mut flag_pad = [0_u8; P * P * P];
        let base_x = key.x * CHUNK_SIZE as i32;
        let base_y = key.y * CHUNK_SIZE as i32;
        let base_z = key.z * CHUNK_SIZE as i32;
        let pidx = |x: usize, y: usize, z: usize| -> usize { (y * P + z) * P + x };

        let mut any_solid = false;
        for py in 0..P {
            let vy = base_y + py as i32 - 1;
            for pz in 0..P {
                let vz = base_z + pz as i32 - 1;
                for px in 0..P {
                    let vx = base_x + px as i32 - 1;
                    let (sdf, mat, flags) = self.get_voxel(vx, vy, vz);
                    if sdf < 0 && mat != MAT_AIR {
                        let i = pidx(px, py, pz);
                        mat_pad[i] = mat;
                        flag_pad[i] = flags;
                        if (1..=CHUNK_SIZE).contains(&px)
                            && (1..=CHUNK_SIZE).contains(&py)
                            && (1..=CHUNK_SIZE).contains(&pz)
                        {
                            any_solid = true;
                        }
                    }
                }
            }
        }
        if !any_solid {
            return Geometry {
                vertices: Vec::new(),
                indices: Vec::new(),
            };
        }

        let solid = |x: usize, y: usize, z: usize| -> bool { mat_pad[pidx(x, y, z)] != MAT_AIR };
        let vertex_ao = |s1: bool, s2: bool, corner: bool| -> u8 {
            if s1 && s2 {
                0
            } else {
                3 - u8::from(s1) - u8::from(s2) - u8::from(corner)
            }
        };

        #[derive(Clone, Copy, PartialEq, Eq, Default)]
        struct MaskCell {
            mat: u16,
            damaged: bool,
            ao: [u8; 4],
        }

        let mut vertices = Vec::with_capacity(512);
        let mut indices = Vec::with_capacity(768);
        let mut mask = [MaskCell::default(); CHUNK_SIZE * CHUNK_SIZE];
        let vs = self.voxel_size;
        let origin = Vec3::new(base_x as f32 * vs, base_y as f32 * vs, base_z as f32 * vs);

        // 6 face directions: (axis, sign, u_axis, v_axis, normal)
        let faces: [(usize, i32, usize, usize, [f32; 3]); 6] = [
            (0, 1, 2, 1, [1.0, 0.0, 0.0]),
            (0, -1, 2, 1, [-1.0, 0.0, 0.0]),
            (1, 1, 0, 2, [0.0, 1.0, 0.0]),
            (1, -1, 0, 2, [0.0, -1.0, 0.0]),
            (2, 1, 0, 1, [0.0, 0.0, 1.0]),
            (2, -1, 0, 1, [0.0, 0.0, -1.0]),
        ];
        const AO_LUT: [f32; 4] = [0.48, 0.68, 0.85, 1.0];

        for &(axis, sign, u_ax, v_ax, normal) in &faces {
            for slice in 0..CHUNK_SIZE {
                for v in 0..CHUNK_SIZE {
                    for u in 0..CHUNK_SIZE {
                        let mut c = [0_usize; 3];
                        c[axis] = slice + 1;
                        c[u_ax] = u + 1;
                        c[v_ax] = v + 1;
                        let ci = pidx(c[0], c[1], c[2]);
                        let m = mat_pad[ci];
                        if m == MAT_AIR {
                            mask[v * CHUNK_SIZE + u] = MaskCell::default();
                            continue;
                        }
                        let mut n = c;
                        n[axis] = (n[axis] as i32 + sign) as usize;
                        if mat_pad[pidx(n[0], n[1], n[2])] != MAT_AIR {
                            mask[v * CHUNK_SIZE + u] = MaskCell::default();
                            continue;
                        }
                        // Compute 4 corner AO levels on the neighbor plane `n`.
                        let mut ao = [3_u8; 4];
                        let corner_offsets: [(i32, i32); 4] = [(-1, -1), (1, -1), (1, 1), (-1, 1)];
                        for (k, &(du, dv)) in corner_offsets.iter().enumerate() {
                            let mut s1 = n;
                            s1[u_ax] = (s1[u_ax] as i32 + du) as usize;
                            let mut s2 = n;
                            s2[v_ax] = (s2[v_ax] as i32 + dv) as usize;
                            let mut cn = n;
                            cn[u_ax] = (cn[u_ax] as i32 + du) as usize;
                            cn[v_ax] = (cn[v_ax] as i32 + dv) as usize;
                            ao[k] = vertex_ao(
                                solid(s1[0], s1[1], s1[2]),
                                solid(s2[0], s2[1], s2[2]),
                                solid(cn[0], cn[1], cn[2]),
                            );
                        }
                        mask[v * CHUNK_SIZE + u] = MaskCell {
                            mat: m,
                            damaged: (flag_pad[ci] & FLAG_DAMAGED) != 0,
                            ao,
                        };
                    }
                }

                // 2D greedy merge over mask[v][u].
                for v in 0..CHUNK_SIZE {
                    let mut u = 0;
                    while u < CHUNK_SIZE {
                        let cell = mask[v * CHUNK_SIZE + u];
                        if cell.mat == MAT_AIR {
                            u += 1;
                            continue;
                        }
                        let mut w = 1;
                        while u + w < CHUNK_SIZE && mask[v * CHUNK_SIZE + u + w] == cell {
                            w += 1;
                        }
                        let mut h = 1;
                        'grow_h: while v + h < CHUNK_SIZE {
                            for du in 0..w {
                                if mask[(v + h) * CHUNK_SIZE + u + du] != cell {
                                    break 'grow_h;
                                }
                            }
                            h += 1;
                        }
                        for dv in 0..h {
                            for du in 0..w {
                                mask[(v + dv) * CHUNK_SIZE + u + du] = MaskCell::default();
                            }
                        }

                        // Emit quad with exact outward CCW winding.
                        let plane = slice as f32 + if sign > 0 { 1.0 } else { 0.0 };
                        let p_of = |uu: f32, vv: f32| -> [f32; 3] {
                            let mut p = [0.0_f32; 3];
                            p[axis] = plane;
                            p[u_ax] = uu;
                            p[v_ax] = vv;
                            [
                                origin.x + p[0] * vs,
                                origin.y + p[1] * vs,
                                origin.z + p[2] * vs,
                            ]
                        };
                        let u0 = u as f32;
                        let u1 = (u + w) as f32;
                        let v0 = v as f32;
                        let v1 = (v + h) as f32;
                        let pts = [p_of(u0, v0), p_of(u1, v0), p_of(u1, v1), p_of(u0, v1)];
                        let uvs = [
                            [u0 * vs, v0 * vs],
                            [u1 * vs, v0 * vs],
                            [u1 * vs, v1 * vs],
                            [u0 * vs, v1 * vs],
                        ];
                        let base_col = self.palette.get(cell.mat).color;
                        let dmg = if cell.damaged { 0.68 } else { 1.0 };
                        let base_i = vertices.len() as u32;
                        for k in 0..4 {
                            let shade = AO_LUT[usize::from(cell.ao[k])] * dmg;
                            vertices.push(Vertex {
                                position: pts[k],
                                normal,
                                uv: uvs[k],
                                color: [
                                    base_col[0] * shade,
                                    base_col[1] * shade,
                                    base_col[2] * shade,
                                    base_col[3],
                                ],
                            });
                        }
                        // Verify winding against outward `normal`: cross(p1-p0, p2-p0) . normal > 0.
                        let e1 = Vec3::from_array(pts[1]) - Vec3::from_array(pts[0]);
                        let e2 = Vec3::from_array(pts[2]) - Vec3::from_array(pts[0]);
                        let ccw = e1.cross(e2).dot(Vec3::from_array(normal)) >= 0.0;
                        let flip_diag = (cell.ao[0] + cell.ao[2]) < (cell.ao[1] + cell.ao[3]);
                        match (ccw, flip_diag) {
                            (true, false) => indices.extend_from_slice(&[
                                base_i,
                                base_i + 1,
                                base_i + 2,
                                base_i,
                                base_i + 2,
                                base_i + 3,
                            ]),
                            (true, true) => indices.extend_from_slice(&[
                                base_i + 1,
                                base_i + 2,
                                base_i + 3,
                                base_i + 1,
                                base_i + 3,
                                base_i,
                            ]),
                            (false, false) => indices.extend_from_slice(&[
                                base_i,
                                base_i + 2,
                                base_i + 1,
                                base_i,
                                base_i + 3,
                                base_i + 2,
                            ]),
                            (false, true) => indices.extend_from_slice(&[
                                base_i + 1,
                                base_i + 3,
                                base_i + 2,
                                base_i + 1,
                                base_i,
                                base_i + 3,
                            ]),
                        }
                        u += w;
                    }
                }
            }
        }
        Geometry { vertices, indices }
    }

    /// Smooth Dual Surface Nets extractor operating directly on the 8-bit SDF channel,
    /// supporting multi-LOD (`lod = 0..=2`, cell step `1 << lod`) with analytic
    /// central-difference normals and watertight cross-chunk boundary vertices.
    #[allow(
        clippy::cast_possible_truncation,
        clippy::cast_precision_loss,
        clippy::cast_sign_loss,
        clippy::too_many_lines
    )]
    fn mesh_chunk_surface_nets(&self, key: ChunkKey, lod: u8) -> Geometry {
        let step = 1_usize << lod.min(2);
        let n = CHUNK_SIZE / step; // 16, 8, or 4
        let g = n + 3; // sample grid: -1 .. n+1 (inclusive) so gradients & dual cells stay seamless
        let base_x = key.x * CHUNK_SIZE as i32;
        let base_y = key.y * CHUNK_SIZE as i32;
        let base_z = key.z * CHUNK_SIZE as i32;
        let sidx = |x: usize, y: usize, z: usize| -> usize { (y * g + z) * g + x };
        let mut sdfs = vec![f32::from(SDF_AIR); g * g * g];
        let mut mats = vec![MAT_AIR; g * g * g];
        let mut flgs = vec![0_u8; g * g * g];

        let mut has_neg = false;
        let mut has_pos = false;
        for gy in 0..g {
            let vy = base_y + (gy as i32 - 1) * step as i32;
            for gz in 0..g {
                let vz = base_z + (gz as i32 - 1) * step as i32;
                for gx in 0..g {
                    let vx = base_x + (gx as i32 - 1) * step as i32;
                    let (s, m, f) = self.get_voxel(vx, vy, vz);
                    let i = sidx(gx, gz, gy); // keep layout consistent below
                    let _ = i;
                    let j = sidx(gx, gy, gz);
                    sdfs[j] = f32::from(s);
                    mats[j] = m;
                    flgs[j] = f;
                    if s < 0 {
                        has_neg = true;
                    } else {
                        has_pos = true;
                    }
                }
            }
        }
        if !has_neg || !has_pos {
            return Geometry {
                vertices: Vec::new(),
                indices: Vec::new(),
            };
        }

        // Cells span 0..=n along each axis (`n + 1` cells so dual quads cross chunk border cleanly).
        let cn = n + 1;
        let cidx = |x: usize, y: usize, z: usize| -> usize { (y * cn + z) * cn + x };
        let mut cell_vert = vec![u32::MAX; cn * cn * cn];
        let mut vertices = Vec::with_capacity(512);
        let mut indices = Vec::with_capacity(1024);
        let step_world = step as f32 * self.voxel_size;
        let origin = Vec3::new(
            base_x as f32 * self.voxel_size,
            base_y as f32 * self.voxel_size,
            base_z as f32 * self.voxel_size,
        );

        const CORNERS: [[usize; 3]; 8] = [
            [0, 0, 0],
            [1, 0, 0],
            [0, 1, 0],
            [1, 1, 0],
            [0, 0, 1],
            [1, 0, 1],
            [0, 1, 1],
            [1, 1, 1],
        ];
        const EDGES: [[usize; 2]; 12] = [
            [0, 1],
            [2, 3],
            [4, 5],
            [6, 7],
            [0, 2],
            [1, 3],
            [4, 6],
            [5, 7],
            [0, 4],
            [1, 5],
            [2, 6],
            [3, 7],
        ];

        for cy in 0..cn {
            for cz in 0..cn {
                for cx in 0..cn {
                    let mut vals = [0.0_f32; 8];
                    let mut mask = 0_u8;
                    let mut dom_mat = MAT_AIR;
                    let mut dom_dmg = false;
                    for (ci, off) in CORNERS.iter().enumerate() {
                        let gi = sidx(cx + off[0] + 1, cy + off[1] + 1, cz + off[2] + 1);
                        vals[ci] = sdfs[gi];
                        if vals[ci] < 0.0 {
                            mask |= 1 << ci;
                            if dom_mat == MAT_AIR && mats[gi] != MAT_AIR {
                                dom_mat = mats[gi];
                                dom_dmg = (flgs[gi] & FLAG_DAMAGED) != 0;
                            }
                        }
                    }
                    if mask == 0 || mask == 255 {
                        continue;
                    }
                    let mut avg = Vec3::ZERO;
                    let mut crossings = 0_u32;
                    for &[a, b] in &EDGES {
                        let va = vals[a];
                        let vb = vals[b];
                        if (va < 0.0) != (vb < 0.0) {
                            let denom = va - vb;
                            let t = if denom.abs() > 1e-6 {
                                (va / denom).clamp(0.0, 1.0)
                            } else {
                                0.5
                            };
                            let pa = Vec3::new(
                                CORNERS[a][0] as f32,
                                CORNERS[a][1] as f32,
                                CORNERS[a][2] as f32,
                            );
                            let pb = Vec3::new(
                                CORNERS[b][0] as f32,
                                CORNERS[b][1] as f32,
                                CORNERS[b][2] as f32,
                            );
                            avg += pa + (pb - pa) * t;
                            crossings += 1;
                        }
                    }
                    if crossings == 0 {
                        continue;
                    }
                    let local_pos = (Vec3::new(cx as f32, cy as f32, cz as f32)
                        + avg / crossings as f32
                        + Vec3::splat(0.5))
                        * step_world;
                    let world_pos = origin + local_pos;
                    // Analytic central-difference SDF gradient at cell corner.
                    let gx = cx + 1;
                    let gy = cy + 1;
                    let gz = cz + 1;
                    let grad = Vec3::new(
                        sdfs[sidx(gx + 1, gy, gz)] - sdfs[sidx(gx - 1, gy, gz)],
                        sdfs[sidx(gx, gy + 1, gz)] - sdfs[sidx(gx, gy - 1, gz)],
                        sdfs[sidx(gx, gy, gz + 1)] - sdfs[sidx(gx, gy, gz - 1)],
                    );
                    let normal = grad.try_normalize().unwrap_or(Vec3::Y);
                    let mut col = self.palette.get(dom_mat).color;
                    if dom_dmg {
                        col[0] *= 0.68;
                        col[1] *= 0.65;
                        col[2] *= 0.65;
                    }
                    let vi = vertices.len() as u32;
                    cell_vert[cidx(cx, cy, cz)] = vi;
                    vertices.push(Vertex {
                        position: world_pos.to_array(),
                        normal: normal.to_array(),
                        uv: [world_pos.x + world_pos.z, world_pos.y],
                        color: col,
                    });
                }
            }
        }

        // Emit dual quads for every sign-changing grid edge interior to `1..=n`.
        let emit_quad = |indices: &mut Vec<u32>,
                         verts: &[Vertex],
                         v0: u32,
                         v1: u32,
                         v2: u32,
                         v3: u32,
                         flip: bool| {
            if v0 == u32::MAX || v1 == u32::MAX || v2 == u32::MAX || v3 == u32::MAX {
                return;
            }
            let _ = verts;
            if flip {
                indices.extend_from_slice(&[v0, v2, v1, v0, v3, v2]);
            } else {
                indices.extend_from_slice(&[v0, v1, v2, v0, v2, v3]);
            }
        };

        for y in 1..cn {
            for z in 1..cn {
                for x in 1..cn {
                    let s0 = sdfs[sidx(x + 1, y + 1, z + 1)] < 0.0;
                    // X edge: (x, y, z) -> (x+1, y, z)
                    if x < n {
                        let sx = sdfs[sidx(x + 2, y + 1, z + 1)] < 0.0;
                        if s0 != sx {
                            emit_quad(
                                &mut indices,
                                &vertices,
                                cell_vert[cidx(x, y - 1, z - 1)],
                                cell_vert[cidx(x, y, z - 1)],
                                cell_vert[cidx(x, y, z)],
                                cell_vert[cidx(x, y - 1, z)],
                                !s0,
                            );
                        }
                    }
                    // Y edge: (x, y, z) -> (x, y+1, z)
                    if y < n {
                        let sy = sdfs[sidx(x + 1, y + 2, z + 1)] < 0.0;
                        if s0 != sy {
                            emit_quad(
                                &mut indices,
                                &vertices,
                                cell_vert[cidx(x - 1, y, z - 1)],
                                cell_vert[cidx(x - 1, y, z)],
                                cell_vert[cidx(x, y, z)],
                                cell_vert[cidx(x, y, z - 1)],
                                !s0,
                            );
                        }
                    }
                    // Z edge: (x, y, z) -> (x, y, z+1)
                    if z < n {
                        let sz = sdfs[sidx(x + 1, y + 1, z + 2)] < 0.0;
                        if s0 != sz {
                            emit_quad(
                                &mut indices,
                                &vertices,
                                cell_vert[cidx(x - 1, y - 1, z)],
                                cell_vert[cidx(x, y - 1, z)],
                                cell_vert[cidx(x, y, z)],
                                cell_vert[cidx(x - 1, y, z)],
                                !s0,
                            );
                        }
                    }
                }
            }
        }
        Geometry { vertices, indices }
    }

    /// Exact Amanatides & Woo 3D DDA raycast against live solid voxels.
    #[must_use]
    #[allow(clippy::cast_possible_truncation, clippy::cast_precision_loss)]
    pub fn raycast(&self, origin: Vec3, dir: Vec3, max_dist: f32) -> Option<VoxelRayHit> {
        let len = dir.length();
        if !len.is_finite() || len < 1e-8 || !max_dist.is_finite() || max_dist <= 0.0 {
            return None;
        }
        let d = dir / len;
        let max_v_dist = max_dist * self.inv_voxel_size;
        let p = origin * self.inv_voxel_size;
        let mut vx = p.x.floor() as i32;
        let mut vy = p.y.floor() as i32;
        let mut vz = p.z.floor() as i32;

        let (s0, m0, f0) = self.get_voxel(vx, vy, vz);
        if s0 < 0 && m0 != MAT_AIR {
            return Some(VoxelRayHit {
                distance: 0.0,
                position: origin,
                normal: -d,
                voxel: IVec3::new(vx, vy, vz),
                chunk: ChunkKey::from_voxel(vx, vy, vz),
                material: m0,
                flags: f0,
            });
        }

        let step_x = if d.x > 0.0 {
            1
        } else if d.x < 0.0 {
            -1
        } else {
            0
        };
        let step_y = if d.y > 0.0 {
            1
        } else if d.y < 0.0 {
            -1
        } else {
            0
        };
        let step_z = if d.z > 0.0 {
            1
        } else if d.z < 0.0 {
            -1
        } else {
            0
        };

        let t_delta_x = if d.x.abs() > 1e-8 {
            1.0 / d.x.abs()
        } else {
            f32::INFINITY
        };
        let t_delta_y = if d.y.abs() > 1e-8 {
            1.0 / d.y.abs()
        } else {
            f32::INFINITY
        };
        let t_delta_z = if d.z.abs() > 1e-8 {
            1.0 / d.z.abs()
        } else {
            f32::INFINITY
        };

        let mut t_max_x = if step_x > 0 {
            (vx as f32 + 1.0 - p.x) * t_delta_x
        } else if step_x < 0 {
            (p.x - vx as f32) * t_delta_x
        } else {
            f32::INFINITY
        };
        let mut t_max_y = if step_y > 0 {
            (vy as f32 + 1.0 - p.y) * t_delta_y
        } else if step_y < 0 {
            (p.y - vy as f32) * t_delta_y
        } else {
            f32::INFINITY
        };
        let mut t_max_z = if step_z > 0 {
            (vz as f32 + 1.0 - p.z) * t_delta_z
        } else if step_z < 0 {
            (p.z - vz as f32) * t_delta_z
        } else {
            f32::INFINITY
        };

        let max_steps = (max_v_dist * 3.0).ceil() as u32 + 8;
        for _ in 0..max_steps {
            let t;
            let normal;
            if t_max_x <= t_max_y && t_max_x <= t_max_z {
                t = t_max_x;
                t_max_x += t_delta_x;
                vx += step_x;
                normal = Vec3::new(-(step_x as f32), 0.0, 0.0);
            } else if t_max_y <= t_max_z {
                t = t_max_y;
                t_max_y += t_delta_y;
                vy += step_y;
                normal = Vec3::new(0.0, -(step_y as f32), 0.0);
            } else {
                t = t_max_z;
                t_max_z += t_delta_z;
                vz += step_z;
                normal = Vec3::new(0.0, 0.0, -(step_z as f32));
            }
            if t > max_v_dist {
                return None;
            }
            let (s, m, f) = self.get_voxel(vx, vy, vz);
            if s < 0 && m != MAT_AIR {
                let world_t = t * self.voxel_size;
                return Some(VoxelRayHit {
                    distance: world_t,
                    position: origin + d * world_t,
                    normal,
                    voxel: IVec3::new(vx, vy, vz),
                    chunk: ChunkKey::from_voxel(vx, vy, vz),
                    material: m,
                    flags: f,
                });
            }
        }
        None
    }

    /// Sample the highest walkable solid voxel top Y beneath `max_y` down to `min_y`
    /// at world column `(x, z)` (skipping uniform-air chunks in O(1)).
    #[must_use]
    #[allow(clippy::cast_possible_truncation, clippy::cast_precision_loss)]
    pub fn sample_ground_y(&self, x: f32, z: f32, max_y: f32, min_y: f32) -> Option<f32> {
        if !x.is_finite() || !z.is_finite() || max_y < min_y {
            return None;
        }
        let vx = (x * self.inv_voxel_size).floor() as i32;
        let vz = (z * self.inv_voxel_size).floor() as i32;
        let mut vy = (max_y * self.inv_voxel_size).floor() as i32;
        let vy_min = (min_y * self.inv_voxel_size).floor() as i32;
        while vy >= vy_min {
            let ck = ChunkKey::from_voxel(vx, vy, vz);
            match self.chunks.get(&ck) {
                None => {
                    vy = (ck.y << CHUNK_SHIFT) - 1;
                }
                Some(ch) if ch.is_uniform_air() => {
                    vy = (ck.y << CHUNK_SHIFT) - 1;
                }
                Some(_) => {
                    if self.is_solid_voxel(vx, vy, vz) {
                        return Some((vy as f32 + 1.0) * self.voxel_size);
                    }
                    vy -= 1;
                }
            }
        }
        None
    }

    /// Resolve a vertical character capsule (`base` bottom center, `height`, `radius`)
    /// against live solid voxels via exact minimum-translation-vector separation.
    #[must_use]
    #[allow(clippy::cast_possible_truncation, clippy::cast_precision_loss)]
    pub fn resolve_capsule(&self, base: Vec3, height: f32, radius: f32) -> CapsuleResolution {
        let r = radius.max(0.05);
        let h = height.max(r * 2.0);
        let mut pos = base;
        let mut grounded = false;
        let mut hit_wall = false;
        let mut hit_ceiling = false;
        let mut wall_normal = Vec3::ZERO;
        let mut support_material = MAT_AIR;
        let vs = self.voxel_size;

        for _ in 0..4 {
            let seg_a = Vec3::new(pos.x, pos.y + r, pos.z);
            let seg_b = Vec3::new(pos.x, pos.y + h - r, pos.z);
            let vmin = self.world_to_voxel(Vec3::new(pos.x - r, pos.y, pos.z - r));
            let vmax = self.world_to_voxel(Vec3::new(pos.x + r, pos.y + h, pos.z + r));
            let mut moved = false;

            for vy in vmin.y..=vmax.y {
                let by0 = vy as f32 * vs;
                let by1 = by0 + vs;
                for vz in vmin.z..=vmax.z {
                    let bz0 = vz as f32 * vs;
                    let bz1 = bz0 + vs;
                    for vx in vmin.x..=vmax.x {
                        let (s, m, _) = self.get_voxel(vx, vy, vz);
                        if s >= 0 || m == MAT_AIR {
                            continue;
                        }
                        let bx0 = vx as f32 * vs;
                        let bx1 = bx0 + vs;
                        // Closest point on vertical capsule segment to voxel AABB.
                        let cy = ((by0 + by1) * 0.5).clamp(seg_a.y, seg_b.y);
                        let cap_pt = Vec3::new(pos.x, cy, pos.z);
                        let closest = Vec3::new(
                            cap_pt.x.clamp(bx0, bx1),
                            cap_pt.y.clamp(by0, by1),
                            cap_pt.z.clamp(bz0, bz1),
                        );
                        let diff = cap_pt - closest;
                        let dist_sq = diff.length_squared();
                        if dist_sq >= r * r - 1e-7 {
                            continue;
                        }
                        let push = if dist_sq > 1e-10 {
                            let dist = dist_sq.sqrt();
                            (diff / dist) * (r - dist)
                        } else {
                            // Segment center is inside the voxel AABB: push along shallowest face.
                            let dx_lo = (cap_pt.x - bx0).abs();
                            let dx_hi = (bx1 - cap_pt.x).abs();
                            let dy_lo = (cap_pt.y - by0).abs();
                            let dy_hi = (by1 - cap_pt.y).abs();
                            let dz_lo = (cap_pt.z - bz0).abs();
                            let dz_hi = (bz1 - cap_pt.z).abs();
                            let min_d =
                                dx_lo.min(dx_hi).min(dy_lo).min(dy_hi).min(dz_lo).min(dz_hi);
                            if (min_d - dy_hi).abs() < 1e-6 {
                                Vec3::new(0.0, dy_hi + r, 0.0)
                            } else if (min_d - dy_lo).abs() < 1e-6 {
                                Vec3::new(0.0, -(dy_lo + r), 0.0)
                            } else if (min_d - dx_lo).abs() < 1e-6 {
                                Vec3::new(-(dx_lo + r), 0.0, 0.0)
                            } else if (min_d - dx_hi).abs() < 1e-6 {
                                Vec3::new(dx_hi + r, 0.0, 0.0)
                            } else if (min_d - dz_lo).abs() < 1e-6 {
                                Vec3::new(0.0, 0.0, -(dz_lo + r))
                            } else {
                                Vec3::new(0.0, 0.0, dz_hi + r)
                            }
                        };
                        pos += push;
                        moved = true;
                        let n = push.normalize_or_zero();
                        if n.y > 0.55 {
                            grounded = true;
                            support_material = m;
                        } else if n.y < -0.55 {
                            hit_ceiling = true;
                        } else {
                            hit_wall = true;
                            wall_normal = Vec3::new(n.x, 0.0, n.z).normalize_or_zero();
                        }
                    }
                }
            }
            if !moved {
                break;
            }
        }

        // Ground-contact probe within 2cm below capsule base so standing on intact floors stays grounded.
        if !grounded {
            let probe = self.world_to_voxel(Vec3::new(pos.x, pos.y - 0.02, pos.z));
            let (s, m, _) = self.get_voxel(probe.x, probe.y, probe.z);
            if s < 0 && m != MAT_AIR && ((probe.y as f32 + 1.0) * vs - pos.y).abs() <= 0.04 {
                grounded = true;
                support_material = m;
            }
        }

        CapsuleResolution {
            base: pos,
            grounded,
            hit_wall,
            hit_ceiling,
            wall_normal,
            support_material,
        }
    }

    /// Sweep a character capsule by `delta` meters using substepped resolution so
    /// high-speed dashes never tunnel through thin walls while passing cleanly through
    /// blasted holes.
    #[must_use]
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    pub fn sweep_capsule(
        &self,
        base: Vec3,
        delta: Vec3,
        height: f32,
        radius: f32,
    ) -> CapsuleResolution {
        let dist = delta.length();
        let max_step = (radius * 0.5).max(0.12);
        let steps = ((dist / max_step).ceil() as usize).clamp(1, 32);
        let step_delta = delta / steps as f32;
        let mut cur = base;
        let mut last = CapsuleResolution {
            base,
            grounded: false,
            hit_wall: false,
            hit_ceiling: false,
            wall_normal: Vec3::ZERO,
            support_material: MAT_AIR,
        };
        for _ in 0..steps {
            let res = self.resolve_capsule(cur + step_delta, height, radius);
            cur = res.base;
            last.base = cur;
            last.grounded = res.grounded;
            last.hit_wall |= res.hit_wall;
            last.hit_ceiling |= res.hit_ceiling;
            if res.hit_wall {
                last.wall_normal = res.wall_normal;
            }
            if res.grounded {
                last.support_material = res.support_material;
            }
        }
        last
    }

    /// Encode the deterministic edit log to a compact binary payload (`KVX1`).
    #[must_use]
    #[allow(clippy::cast_possible_truncation)]
    pub fn encode_edit_log(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(8 + self.edit_log.len() * 32);
        out.extend_from_slice(&EDIT_LOG_MAGIC);
        out.extend_from_slice(&(self.edit_log.len() as u32).to_le_bytes());
        for &op in &self.edit_log {
            match op {
                VoxelEditOp::CarveSphere {
                    center,
                    radius,
                    power,
                    scorch_thickness,
                } => {
                    out.push(1);
                    for c in center {
                        out.extend_from_slice(&c.to_le_bytes());
                    }
                    out.extend_from_slice(&radius.to_le_bytes());
                    out.push(power);
                    out.extend_from_slice(&scorch_thickness.to_le_bytes());
                }
                VoxelEditOp::CarveCapsule {
                    a,
                    b,
                    radius,
                    power,
                    scorch_thickness,
                } => {
                    out.push(2);
                    for c in a {
                        out.extend_from_slice(&c.to_le_bytes());
                    }
                    for c in b {
                        out.extend_from_slice(&c.to_le_bytes());
                    }
                    out.extend_from_slice(&radius.to_le_bytes());
                    out.push(power);
                    out.extend_from_slice(&scorch_thickness.to_le_bytes());
                }
                VoxelEditOp::CarveBox { min, max, power } => {
                    out.push(3);
                    for c in min {
                        out.extend_from_slice(&c.to_le_bytes());
                    }
                    for c in max {
                        out.extend_from_slice(&c.to_le_bytes());
                    }
                    out.push(power);
                }
                VoxelEditOp::AddSphere {
                    center,
                    radius,
                    mat,
                    flags,
                } => {
                    out.push(4);
                    for c in center {
                        out.extend_from_slice(&c.to_le_bytes());
                    }
                    out.extend_from_slice(&radius.to_le_bytes());
                    out.extend_from_slice(&mat.to_le_bytes());
                    out.push(flags);
                }
                VoxelEditOp::AddBox {
                    min,
                    max,
                    mat,
                    flags,
                } => {
                    out.push(5);
                    for c in min {
                        out.extend_from_slice(&c.to_le_bytes());
                    }
                    for c in max {
                        out.extend_from_slice(&c.to_le_bytes());
                    }
                    out.extend_from_slice(&mat.to_le_bytes());
                    out.push(flags);
                }
            }
        }
        out
    }

    /// Decode and replay a binary `KVX1` edit log onto this world.
    ///
    /// # Errors
    /// Returns an error if the header or payload is malformed or truncated.
    pub fn apply_edit_log_bytes(&mut self, bytes: &[u8]) -> Result<usize> {
        ensure!(
            bytes.len() >= 8 && bytes[..4] == EDIT_LOG_MAGIC,
            "invalid KVX1 voxel edit log header"
        );
        let count = u32::from_le_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]) as usize;
        let mut cursor = 8_usize;
        let read_u8 = |c: &mut usize| -> Result<u8> {
            ensure!(*c < bytes.len(), "truncated KVX1 edit log");
            let v = bytes[*c];
            *c += 1;
            Ok(v)
        };
        let read_u16 = |c: &mut usize| -> Result<u16> {
            ensure!(*c + 2 <= bytes.len(), "truncated KVX1 edit log");
            let v = u16::from_le_bytes([bytes[*c], bytes[*c + 1]]);
            *c += 2;
            Ok(v)
        };
        let read_f32 = |c: &mut usize| -> Result<f32> {
            ensure!(*c + 4 <= bytes.len(), "truncated KVX1 edit log");
            let v = f32::from_le_bytes([bytes[*c], bytes[*c + 1], bytes[*c + 2], bytes[*c + 3]]);
            *c += 4;
            Ok(v)
        };
        let read_vec3 =
            |c: &mut usize| -> Result<[f32; 3]> { Ok([read_f32(c)?, read_f32(c)?, read_f32(c)?]) };

        for _ in 0..count {
            let tag = read_u8(&mut cursor)?;
            let op = match tag {
                1 => VoxelEditOp::CarveSphere {
                    center: read_vec3(&mut cursor)?,
                    radius: read_f32(&mut cursor)?,
                    power: read_u8(&mut cursor)?,
                    scorch_thickness: read_f32(&mut cursor)?,
                },
                2 => VoxelEditOp::CarveCapsule {
                    a: read_vec3(&mut cursor)?,
                    b: read_vec3(&mut cursor)?,
                    radius: read_f32(&mut cursor)?,
                    power: read_u8(&mut cursor)?,
                    scorch_thickness: read_f32(&mut cursor)?,
                },
                3 => VoxelEditOp::CarveBox {
                    min: read_vec3(&mut cursor)?,
                    max: read_vec3(&mut cursor)?,
                    power: read_u8(&mut cursor)?,
                },
                4 => VoxelEditOp::AddSphere {
                    center: read_vec3(&mut cursor)?,
                    radius: read_f32(&mut cursor)?,
                    mat: read_u16(&mut cursor)?,
                    flags: read_u8(&mut cursor)?,
                },
                5 => VoxelEditOp::AddBox {
                    min: read_vec3(&mut cursor)?,
                    max: read_vec3(&mut cursor)?,
                    mat: read_u16(&mut cursor)?,
                    flags: read_u8(&mut cursor)?,
                },
                _ => anyhow::bail!("unknown KVX1 edit op tag {tag}"),
            };
            self.apply_edit(op);
        }
        Ok(count)
    }

    /// Snapshot memory, chunk, and solid-voxel telemetry.
    #[must_use]
    pub fn stats(&self) -> VoxelStats {
        let mut dense = 0;
        let mut uniform = 0;
        let mut solids = 0_u64;
        for ch in self.chunks.values() {
            match ch.storage {
                ChunkStorage::Dense { .. } => dense += 1,
                ChunkStorage::Uniform { .. } => uniform += 1,
            }
            solids += u64::from(ch.solid_count());
        }
        let memory_bytes = dense * (CHUNK_VOLUME * 4)
            + uniform * 16
            + self
                .meshes
                .values()
                .map(|m| {
                    m.geometry.vertices.len() * size_of::<Vertex>() + m.geometry.indices.len() * 4
                })
                .sum::<usize>();
        VoxelStats {
            total_chunks: self.chunks.len(),
            dense_chunks: dense,
            uniform_chunks: uniform,
            dirty_chunks: self.dirty_queue.len(),
            total_solid_voxels: solids,
            edit_log_len: self.edit_log.len(),
            memory_bytes,
        }
    }
}

// ============================================================================
// Exact-Bounds Sparse Destruction Layer (`DestructionWorld`)
// Preserves bespoke non-grid boxes (down to thin 0.12m panels and 12m terrain
// tiles) with zero upfront voxel allocation until a blast hits them.
// ============================================================================

/// Flag for [`DestructionWorld::register_boxes`]: always structurally anchored.
pub const DESTRUCT_ANCHORED: u8 = 1 << 0;
/// Flag for [`DestructionWorld::register_boxes`]: indestructible (cannot be carved).
pub const DESTRUCT_INDESTRUCTIBLE: u8 = 1 << 1;

/// Detached unsupported structural cluster produced by [`DestructionWorld`].
#[derive(Clone, Debug)]
pub struct DestructionCluster {
    pub id: u32,
    pub source_id: u32,
    pub center: Vec3,
    pub half_extents: Vec3,
    pub mass: f32,
    pub voxel_count: u32,
    pub velocity: Vec3,
    /// Interleaved 8 floats/vertex: `[px, py, pz, nx, ny, nz, u, v]` centered at `center`.
    pub vertices: Vec<f32>,
    pub indices: Vec<u32>,
}

/// Metadata for one sealed sub-piece produced by [`DestructionWorld::fracture_cluster`].
#[derive(Clone, Copy, Debug)]
pub struct FracturedPieceInfo {
    pub piece_id: u8,
    pub voxel_count: u32,
    /// Piece center of mass relative to the parent cluster's `center`.
    pub center: Vec3,
    pub half_extents: Vec3,
    pub mass_fraction: f32,
    /// Unit outward separation direction from the parent cluster center.
    pub impulse_dir: Vec3,
}

/// Single combined render mesh containing `1..=6` watertight sealed sub-pieces of a detached
/// [`DestructionCluster`], preserving original exterior positions/normals/UVs plus newly exposed
/// internal fracture faces and a 1-byte per-vertex piece ID.
#[derive(Clone, Debug, Default)]
pub struct FracturedCluster {
    pub cluster_id: u32,
    pub pieces: Vec<FracturedPieceInfo>,
    /// Interleaved `8` floats/vertex (`[px, py, pz, nx, ny, nz, u, v]`) in cluster-local coords.
    pub vertices: Vec<f32>,
    /// Triangle indices with outward CCW winding for every sealed piece.
    pub indices: Vec<u32>,
    /// Per-vertex piece ID (`0..pieces.len()-1`), length `vertices.len() / 8`.
    pub piece_ids: Vec<u8>,
    /// Per-vertex fracture-seam mask (`0 = original exterior`, `1 = internal fracture cut`),
    /// length `vertices.len() / 8`.
    pub is_fracture_face: Vec<u8>,
}

#[derive(Clone, Debug)]
struct RetainedClusterVoxels {
    source_id: u32,
    origin: IVec3,
    box_min: Vec3,
    box_max: Vec3,
    center: Vec3,
    cells: Vec<[u32; 3]>,
}

/// Result of a raycast against [`DestructionWorld`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DestructionRayHit {
    pub distance: f32,
    pub position: Vec3,
    pub normal: Vec3,
    pub source_id: u32,
}

const BRICK_EMPTY: [u64; 8] = [0; 8];
const BRICK_FULL: [u64; 8] = [u64::MAX; 8];

#[inline]
const fn brick_is_empty(b: &[u64; 8]) -> bool {
    (b[0] | b[1] | b[2] | b[3] | b[4] | b[5] | b[6] | b[7]) == 0
}

#[inline]
const fn brick_is_full(b: &[u64; 8]) -> bool {
    (b[0] & b[1] & b[2] & b[3] & b[4] & b[5] & b[6] & b[7]) == u64::MAX
}

#[inline]
const fn brick_popcount(b: &[u64; 8]) -> u32 {
    b[0].count_ones()
        + b[1].count_ones()
        + b[2].count_ones()
        + b[3].count_ones()
        + b[4].count_ones()
        + b[5].count_ones()
        + b[6].count_ones()
        + b[7].count_ones()
}

#[inline]
fn brick_or_diff(dst: &mut [u64; 8], src: &[u64; 8]) -> ([u64; 8], u32) {
    let mut diff = BRICK_EMPTY;
    let mut added = 0_u32;
    for sy in 0..8 {
        let newly = src[sy] & !dst[sy];
        if newly != 0 {
            dst[sy] |= newly;
            diff[sy] = newly;
            added += newly.count_ones();
        }
    }
    (diff, added)
}

#[inline]
fn brick_or_changed(dst: &mut [u64; 8], src: &[u64; 8]) -> u32 {
    brick_or_diff(dst, src).1
}

#[inline]
fn brick_covers_all(erased: &[u64; 8], valid: &[u64; 8]) -> bool {
    for sy in 0..8 {
        if (erased[sy] & valid[sy]) != valid[sy] {
            return false;
        }
    }
    true
}

#[inline]
fn axis_sub_range(g: i32, cs: f32, bmin: f32, bmax: f32) -> (u8, u8, u8) {
    let base = g as f32 * cs;
    if base >= bmin - 1e-5 && base + cs <= bmax + 1e-5 {
        return (0xFF, 0, 7);
    }
    let fine = cs * 0.125;
    let mut mask = 0_u8;
    let mut lo = 8_u8;
    let mut hi = 0_u8;
    for s in 0..8_u8 {
        let m0 = (base + f32::from(s) * fine).max(bmin);
        let m1 = (base + f32::from(s + 1) * fine).min(bmax);
        if m1 > m0 + 1e-5 {
            mask |= 1 << s;
            if lo == 8 {
                lo = s;
            }
            hi = s;
        }
    }
    (mask, lo, hi)
}

#[inline]
fn valid_xz_mask(x_mask: u8, z_mask: u8) -> u64 {
    if x_mask == 0xFF && z_mask == 0xFF {
        return u64::MAX;
    }
    let mut out = 0_u64;
    let row = u64::from(x_mask);
    for sz in 0..8 {
        if (z_mask & (1 << sz)) != 0 {
            out |= row << (sz * 8);
        }
    }
    out
}

#[inline(never)]
fn cell_valid_bricks(
    g: IVec3,
    cs: f32,
    bmin: Vec3,
    bmax: Vec3,
    is_terrain: bool,
    bedrock_y: f32,
) -> ([u64; 8], [u64; 8]) {
    let (xm, _, _) = axis_sub_range(g.x, cs, bmin.x, bmax.x);
    let (ym, _, _) = axis_sub_range(g.y, cs, bmin.y, bmax.y);
    let (zm, _, _) = axis_sub_range(g.z, cs, bmin.z, bmax.z);
    if xm == 0 || ym == 0 || zm == 0 {
        return (BRICK_EMPTY, BRICK_EMPTY);
    }
    let xz = valid_xz_mask(xm, zm);
    let base_y = g.y as f32 * cs;
    let fine = cs * 0.125;
    let mut solid_valid = BRICK_EMPTY;
    let mut carvable_valid = BRICK_EMPTY;
    for sy in 0..8 {
        if (ym & (1 << sy)) == 0 {
            continue;
        }
        solid_valid[sy] = xz;
        let my1 = (base_y + (sy + 1) as f32 * fine).min(bmax.y);
        if !is_terrain || my1 > bedrock_y + 1e-4 {
            carvable_valid[sy] = xz;
        }
    }
    (solid_valid, carvable_valid)
}

#[inline(never)]
fn aabb_to_brick_mask(g: IVec3, cs: f32, qmin: Vec3, qmax: Vec3) -> [u64; 8] {
    let fine = cs * 0.125;
    let axis_bits = |coord: i32, lo: f32, hi: f32| -> u8 {
        let base = coord as f32 * cs;
        let mut m = 0_u8;
        for s in 0..8_u8 {
            let a = base + f32::from(s) * fine;
            let b = a + fine;
            if a <= hi && b >= lo {
                m |= 1 << s;
            }
        }
        m
    };
    let xm = axis_bits(g.x, qmin.x, qmax.x);
    let ym = axis_bits(g.y, qmin.y, qmax.y);
    let zm = axis_bits(g.z, qmin.z, qmax.z);
    if xm == 0 || ym == 0 || zm == 0 {
        return BRICK_EMPTY;
    }
    let xz = valid_xz_mask(xm, zm);
    let mut out = BRICK_EMPTY;
    for (sy, slot) in out.iter_mut().enumerate() {
        if (ym & (1 << sy)) != 0 {
            *slot = xz;
        }
    }
    out
}

#[inline]
fn brick_is_x_uniform(s: &[u64; 8]) -> bool {
    s.iter()
        .all(|&w| ((w ^ (w >> 1)) & 0x7F7F_7F7F_7F7F_7F7F) == 0)
}

#[inline]
fn brick_is_z_uniform(s: &[u64; 8]) -> bool {
    s.iter()
        .all(|&w| w == (w & 0xFF).wrapping_mul(0x0101_0101_0101_0101))
}

#[inline]
fn brick_is_y_uniform(s: &[u64; 8]) -> bool {
    s[1..].iter().all(|&w| w == s[0])
}

#[inline]
fn x_slice_at(b: &[u64; 8], sx: usize) -> u64 {
    let mut out = 0_u64;
    for (sy, &lane) in b.iter().enumerate() {
        let col = (lane >> sx) & 0x0101_0101_0101_0101;
        let byte = (col.wrapping_mul(0x0102_0408_1020_4080) >> 56) & 0xFF;
        out |= byte << (sy << 3);
    }
    out
}

#[inline]
fn z_slice_at(b: &[u64; 8], sz: usize) -> u64 {
    let mut out = 0_u64;
    let sh = sz << 3;
    for (sy, &lane) in b.iter().enumerate() {
        out |= ((lane >> sh) & 0xFF) << (sy << 3);
    }
    out
}

/// Extract an 8x8 face slice matching `greedy_2d` `(u, v)` ordering:
/// - `0 (+X)` / `1 (-X)`: `u = sz`, `v = sy` -> bit `(sy << 3) | sz`
/// - `2 (+Y)` / `3 (-Y)`: `u = sx`, `v = sz` -> bit `(sz << 3) | sx`
/// - `4 (+Z)` / `5 (-Z)`: `u = sx`, `v = sy` -> bit `(sy << 3) | sx`
#[inline(never)]
fn face_slice(b: &[u64; 8], dir: usize) -> u64 {
    match dir {
        0 => x_slice_at(b, 7),
        1 => x_slice_at(b, 0),
        2 => b[7],
        3 => b[0],
        4 => z_slice_at(b, 7),
        _ => z_slice_at(b, 0),
    }
}

#[inline(never)]
fn or_face_slice(dst: &mut [u64; 8], dir: usize, mask: u64) -> bool {
    if mask == 0 {
        return false;
    }
    let mut added = false;
    match dir {
        0 | 1 => {
            let sx = if dir == 0 { 7 } else { 0 };
            let mut m = mask;
            while m != 0 {
                let bit = m.trailing_zeros() as usize;
                m &= m - 1;
                let sy = bit >> 3;
                let sz = bit & 7;
                let b = 1_u64 << ((sz << 3) | sx);
                if (dst[sy] & b) == 0 {
                    dst[sy] |= b;
                    added = true;
                }
            }
        }
        2 => {
            if (mask & !dst[7]) != 0 {
                dst[7] |= mask;
                added = true;
            }
        }
        3 => {
            if (mask & !dst[0]) != 0 {
                dst[0] |= mask;
                added = true;
            }
        }
        4 => {
            for (sy, slot) in dst.iter_mut().enumerate() {
                let row = ((mask >> (sy << 3)) & 0xFF) << 56;
                if (row & !*slot) != 0 {
                    *slot |= row;
                    added = true;
                }
            }
        }
        _ => {
            for (sy, slot) in dst.iter_mut().enumerate() {
                let row = (mask >> (sy << 3)) & 0xFF;
                if (row & !*slot) != 0 {
                    *slot |= row;
                    added = true;
                }
            }
        }
    }
    added
}

#[inline(never)]
fn brick_flood_fill(solid: &[u64; 8], reached: &mut [u64; 8]) -> bool {
    let mut any_new = false;
    for sy in 0..8 {
        reached[sy] &= solid[sy];
    }
    loop {
        let mut changed = false;
        for sy in 0..8 {
            let s = solid[sy];
            if s == 0 {
                continue;
            }
            let r = reached[sy];
            let mut grow = r
                | ((r & 0x7F7F_7F7F_7F7F_7F7F) << 1)
                | ((r & 0xFEFE_FEFE_FEFE_FEFE) >> 1)
                | (r << 8)
                | (r >> 8);
            if sy > 0 {
                grow |= reached[sy - 1];
            }
            if sy < 7 {
                grow |= reached[sy + 1];
            }
            let next = grow & s;
            if next != r {
                reached[sy] = next;
                changed = true;
                any_new = true;
            }
        }
        if !changed {
            break;
        }
    }
    any_new
}

#[inline(never)]
fn brick_solid_bounds(
    g: IVec3,
    cs: f32,
    bmin: Vec3,
    bmax: Vec3,
    solid: &[u64; 8],
) -> Option<(Vec3, Vec3)> {
    let mut min_y = 8_u32;
    let mut max_y = 0_u32;
    let mut xz_or = 0_u64;
    for (sy, &w) in solid.iter().enumerate() {
        if w != 0 {
            if min_y == 8 {
                min_y = sy as u32;
            }
            max_y = sy as u32;
            xz_or |= w;
        }
    }
    if xz_or == 0 {
        return None;
    }
    let min_z = xz_or.trailing_zeros() >> 3;
    let max_z = (63 - xz_or.leading_zeros()) >> 3;
    let x_or = (xz_or | (xz_or >> 32)) as u32;
    let x_or = (x_or | (x_or >> 16)) as u16;
    let x_or = (x_or | (x_or >> 8)) as u8;
    let min_x = x_or.trailing_zeros();
    let max_x = 7 - x_or.leading_zeros();
    let fine = cs * 0.125;
    let bx = g.x as f32 * cs;
    let by = g.y as f32 * cs;
    let bz = g.z as f32 * cs;
    let mn = Vec3::new(
        (bx + min_x as f32 * fine).max(bmin.x),
        (by + min_y as f32 * fine).max(bmin.y),
        (bz + min_z as f32 * fine).max(bmin.z),
    );
    let mx = Vec3::new(
        (bx + (max_x + 1) as f32 * fine).min(bmax.x),
        (by + (max_y + 1) as f32 * fine).min(bmax.y),
        (bz + (max_z + 1) as f32 * fine).min(bmax.z),
    );
    Some((mn, mx))
}

#[inline(never)]
fn emit_greedy_slice(
    mask: &mut [u8],
    nu: usize,
    nv: usize,
    dir: usize,
    plane: f32,
    bedrock_plane: f32,
    us: &[(f32, f32)],
    vs: &[(f32, f32)],
    verts: &mut Vec<f32>,
) {
    for v in 0..nv {
        let row_off = v * nu;
        let mut u = 0;
        while u < nu {
            let tag = mask[row_off + u];
            if tag == 0 {
                u += 1;
                continue;
            }
            let mut w = 1;
            while u + w < nu && mask[row_off + u + w] == tag {
                w += 1;
            }
            let mut h = 1;
            'grow_v: while v + h < nv {
                let next_off = (v + h) * nu;
                for du in 0..w {
                    if mask[next_off + u + du] != tag {
                        break 'grow_v;
                    }
                }
                h += 1;
            }
            for dv in 0..h {
                let clear_off = (v + dv) * nu + u;
                mask[clear_off..clear_off + w].fill(0);
            }
            let u0 = us[u].0;
            let u1 = us[u + w - 1].1;
            let v0 = vs[v].0;
            let v1 = vs[v + h - 1].1;
            if u1 > u0 + 1e-5 && v1 > v0 + 1e-5 {
                let p = if tag == 2 { bedrock_plane } else { plane };
                emit_quad_verts(verts, dir, p, u0, u1, v0, v1);
            }
            u += w;
        }
    }
}

#[inline(never)]
fn propagate_coarse_cell(
    dims: [usize; 3],
    cur: usize,
    st: &mut [u8],
    pushed: &mut [usize; 6],
) -> usize {
    let [dx, dy, dz] = dims;
    let stride_z = dx;
    let stride_y = dx * dz;
    let lx = cur % dx;
    let rem = cur / dx;
    let lz = rem % dz;
    let ly = rem / dz;
    let mut n = 0_usize;
    let mut try_push = |nidx: usize| {
        if st[nidx] == 1 {
            st[nidx] = 2;
            pushed[n] = nidx;
            n += 1;
        }
    };
    if lx > 0 {
        try_push(cur - 1);
    }
    if lx + 1 < dx {
        try_push(cur + 1);
    }
    if lz > 0 {
        try_push(cur - stride_z);
    }
    if lz + 1 < dz {
        try_push(cur + stride_z);
    }
    if ly > 0 {
        try_push(cur - stride_y);
    }
    if ly + 1 < dy {
        try_push(cur + stride_y);
    }
    n
}

#[inline(never)]
fn propagate_intra_box_cell(
    grid: &ActiveBoxGrid,
    bmin: Vec3,
    bmax: Vec3,
    cs: f32,
    cur: usize,
    st: &mut [u8],
    partial_reached: &mut SparseBricks,
    pushed: &mut [usize; 6],
) -> usize {
    let [dx, dy, dz] = grid.dims;
    let stride_z = dx;
    let stride_y = dx * dz;
    let lx = cur % dx;
    let rem = cur / dx;
    let lz = rem % dz;
    let ly = rem / dz;
    let cur_partial = grid.cells[cur] == 3;
    let cur_brick = if cur_partial {
        if st[cur] == 4 {
            grid.solid_brick_at(bmin, bmax, cs, cur, lx, ly, lz)
        } else {
            partial_reached.get(cur).copied().unwrap_or(BRICK_EMPTY)
        }
    } else {
        BRICK_EMPTY
    };
    let cur_inner = lx > 0 && lx + 1 < dx && ly > 0 && ly + 1 < dy && lz > 0 && lz + 1 < dz;
    let dirs: [(bool, usize, usize, usize, usize, usize); 6] = [
        (lx + 1 < dx, cur + 1, lx + 1, ly, lz, 0),
        (lx > 0, cur.wrapping_sub(1), lx.wrapping_sub(1), ly, lz, 1),
        (ly + 1 < dy, cur + stride_y, lx, ly + 1, lz, 2),
        (
            ly > 0,
            cur.wrapping_sub(stride_y),
            lx,
            ly.wrapping_sub(1),
            lz,
            3,
        ),
        (lz + 1 < dz, cur + stride_z, lx, ly, lz + 1, 4),
        (
            lz > 0,
            cur.wrapping_sub(stride_z),
            lx,
            ly,
            lz.wrapping_sub(1),
            5,
        ),
    ];
    let mut n_pushed = 0_usize;
    for &(ok, nidx, nlx, nly, nlz, dir) in &dirs {
        if !ok || st[nidx] == 0 || st[nidx] == 4 {
            continue;
        }
        let nb_partial = grid.cells[nidx] == 3;
        if !cur_partial && !nb_partial {
            if st[nidx] == 1 {
                st[nidx] = 2;
                pushed[n_pushed] = nidx;
                n_pushed += 1;
            }
            continue;
        }
        if !nb_partial && st[nidx] != 1 {
            continue;
        }
        let src_face = if cur_partial {
            face_slice(&cur_brick, dir)
        } else if cur_inner {
            u64::MAX
        } else {
            let sb = grid.solid_brick_at(bmin, bmax, cs, cur, lx, ly, lz);
            face_slice(&sb, dir)
        };
        if src_face == 0 {
            continue;
        }
        if !nb_partial {
            let nb_inner =
                nlx > 0 && nlx + 1 < dx && nly > 0 && nly + 1 < dy && nlz > 0 && nlz + 1 < dz;
            let contact = if nb_inner {
                src_face
            } else {
                let nb_solid = grid.solid_brick_at(bmin, bmax, cs, nidx, nlx, nly, nlz);
                src_face & face_slice(&nb_solid, dir ^ 1)
            };
            if contact != 0 {
                st[nidx] = 2;
                pushed[n_pushed] = nidx;
                n_pushed += 1;
            }
            continue;
        }
        let nb_solid = grid.solid_brick_at(bmin, bmax, cs, nidx, nlx, nly, nlz);
        let contact = src_face & face_slice(&nb_solid, dir ^ 1);
        if contact == 0 {
            continue;
        }
        if st[nidx] == 1 {
            // First touch of partial brick: flood on stack first; if 100% reached (`tmp == nb_solid`),
            // mark `st[nidx] = 4` and skip inserting into `partial_reached` altogether!
            let mut tmp = BRICK_EMPTY;
            or_face_slice(&mut tmp, dir ^ 1, contact);
            brick_flood_fill(&nb_solid, &mut tmp);
            if tmp == nb_solid {
                st[nidx] = 4;
            } else {
                partial_reached.insert(nidx, tmp);
                st[nidx] = 2;
            }
            pushed[n_pushed] = nidx;
            n_pushed += 1;
        } else {
            let entry = partial_reached.get_or_insert_empty(nidx);
            if or_face_slice(entry, dir ^ 1, contact) {
                brick_flood_fill(&nb_solid, entry);
                if *entry == nb_solid {
                    st[nidx] = 4;
                } else {
                    st[nidx] = 2;
                }
                pushed[n_pushed] = nidx;
                n_pushed += 1;
            }
        }
    }
    n_pushed
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn grow_uniform_brick_run(
    grid: &ActiveBoxGrid,
    bmin: Vec3,
    bmax: Vec3,
    cs: f32,
    lx: usize,
    ly: usize,
    lz: usize,
    solid: &[u64; 8],
    x_uni: bool,
    y_uni: bool,
    z_uni: bool,
    vis: &[u8],
    vis_mask: u8,
) -> (usize, usize, usize) {
    let [dx, dy, dz] = grid.dims;
    let cidx = |x: usize, y: usize, z: usize| (y * dz + z) * dx + x;
    let matches = |x: usize, y: usize, z: usize| -> bool {
        let j = cidx(x, y, z);
        grid.cells[j] == 3
            && (vis[j] & vis_mask) == 0
            && grid.solid_brick_at(bmin, bmax, cs, j, x, y, z) == *solid
    };
    let mut wx = 1_usize;
    if x_uni {
        while lx + wx < dx && matches(lx + wx, ly, lz) {
            wx += 1;
        }
    }
    let mut wz = 1_usize;
    if z_uni {
        'gz: while lz + wz < dz {
            for x in lx..(lx + wx) {
                if !matches(x, ly, lz + wz) {
                    break 'gz;
                }
            }
            wz += 1;
        }
    }
    let mut wy = 1_usize;
    if y_uni {
        'gy: while ly + wy < dy {
            for z in lz..(lz + wz) {
                for x in lx..(lx + wx) {
                    if !matches(x, ly + wy, z) {
                        break 'gy;
                    }
                }
            }
            wy += 1;
        }
    }
    (wx, wy, wz)
}

#[inline(never)]
#[allow(
    clippy::too_many_arguments,
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss
)]
fn sample_grain_in_micro(
    g: IVec3,
    sx: usize,
    sy: usize,
    sz: usize,
    cs: f32,
    bmin: Vec3,
    bmax: Vec3,
    bedrock_y: f32,
    brush: CarveBrush,
    dir_opt: Option<usize>,
    seed: u32,
) -> Option<(Vec3, [i32; 3])> {
    #[inline]
    fn mix(mut x: u32) -> u32 {
        x ^= x >> 16;
        x = x.wrapping_mul(0x7FEB_352D);
        x ^= x >> 15;
        x = x.wrapping_mul(0x846C_A68B);
        x ^ (x >> 16)
    }
    let fine = cs * 0.125;
    let grain_f64 = f64::from(cs) * 0.01;
    let inv_grain_f64 = 1.0 / grain_f64;
    let bx = g.x as f32 * cs;
    let by = g.y as f32 * cs;
    let bz = g.z as f32 * cs;
    let mx0 = (bx + sx as f32 * fine).max(bmin.x);
    let mx1 = (bx + (sx + 1) as f32 * fine).min(bmax.x);
    let my0 = (by + sy as f32 * fine).max(bmin.y).max(bedrock_y);
    let my1 = (by + (sy + 1) as f32 * fine).min(bmax.y);
    let mz0 = (bz + sz as f32 * fine).max(bmin.z);
    let mz1 = (bz + (sz + 1) as f32 * fine).min(bmax.z);
    if mx1 <= mx0 + 1e-5 || my1 <= my0 + 1e-5 || mz1 <= mz0 + 1e-5 {
        return None;
    }
    let axis_range = |lo: f32, hi: f32| -> Option<(i32, i32)> {
        let k0 = (((f64::from(lo) + 1e-6) * inv_grain_f64) - 0.5).ceil() as i32;
        let k1 = (((f64::from(hi) - 1e-6) * inv_grain_f64) - 0.5).floor() as i32;
        (k0 <= k1).then_some((k0, k1))
    };
    let (kx0, kx1) = axis_range(mx0, mx1)?;
    let (ky0, ky1) = axis_range(my0, my1)?;
    let (kz0, kz1) = axis_range(mz0, mz1)?;

    let valid_pt = |ix: i32, iy: i32, iz: i32| -> Option<(Vec3, [i32; 3])> {
        let p = Vec3::new(
            ((f64::from(ix) + 0.5) * grain_f64) as f32,
            ((f64::from(iy) + 0.5) * grain_f64) as f32,
            ((f64::from(iz) + 0.5) * grain_f64) as f32,
        );
        if p.x >= bmin.x
            && p.x <= bmax.x
            && p.y >= bmin.y
            && p.y <= bmax.y
            && p.z >= bmin.z
            && p.z <= bmax.z
            && p.y >= bedrock_y
            && brush.contains_point(p)
        {
            Some((p, [ix, iy, iz]))
        } else {
            None
        }
    };

    let h1 = mix(seed);
    let h2 = mix(h1 ^ 0x9E37_79B9);
    let h3 = mix(h2 ^ 0x85EB_CA6B);
    let pick = |lo: i32, hi: i32, h: u32| -> i32 { lo + (h % (hi - lo + 1) as u32) as i32 };

    if let Some(dir) = dir_opt {
        let (lo, hi) = match dir {
            0 | 1 => (kx0, kx1),
            2 | 3 => (ky0, ky1),
            _ => (kz0, kz1),
        };
        let rev = (dir & 1) != 0;
        let scan_ray = |u: i32, v: i32| -> Option<(Vec3, [i32; 3])> {
            let mut k = if rev { hi } else { lo };
            loop {
                let (ix, iy, iz) = match dir {
                    0 | 1 => (k, v, u),
                    2 | 3 => (u, k, v),
                    _ => (u, v, k),
                };
                if let Some(hit) = valid_pt(ix, iy, iz) {
                    return Some(hit);
                }
                if rev {
                    if k <= lo {
                        return None;
                    }
                    k -= 1;
                } else {
                    if k >= hi {
                        return None;
                    }
                    k += 1;
                }
            }
        };
        let (u_pick, v_pick, u_mid, v_mid) = match dir {
            0 | 1 => (
                pick(kz0, kz1, h1),
                pick(ky0, ky1, h2),
                i32::midpoint(kz0, kz1),
                i32::midpoint(ky0, ky1),
            ),
            2 | 3 => (
                pick(kx0, kx1, h1),
                pick(kz0, kz1, h2),
                i32::midpoint(kx0, kx1),
                i32::midpoint(kz0, kz1),
            ),
            _ => (
                pick(kx0, kx1, h1),
                pick(ky0, ky1, h2),
                i32::midpoint(kx0, kx1),
                i32::midpoint(ky0, ky1),
            ),
        };
        scan_ray(u_pick, v_pick).or_else(|| scan_ray(u_mid, v_mid))
    } else {
        let ix = pick(kx0, kx1, h1);
        let iy = pick(ky0, ky1, h2);
        let iz = pick(kz0, kz1, h3);
        valid_pt(ix, iy, iz).or_else(|| {
            valid_pt(
                i32::midpoint(kx0, kx1),
                i32::midpoint(ky0, ky1),
                i32::midpoint(kz0, kz1),
            )
        })
    }
}

#[inline(never)]
fn emit_quad_verts(
    verts: &mut Vec<f32>,
    dir: usize,
    plane: f32,
    u0: f32,
    u1: f32,
    v0: f32,
    v1: f32,
) {
    let (n, pts, uvs) = match dir {
        0 => (
            [1.0, 0.0, 0.0],
            [
                [plane, v0, u1],
                [plane, v0, u0],
                [plane, v1, u0],
                [plane, v1, u1],
            ],
            [[u1, v0], [u0, v0], [u0, v1], [u1, v1]],
        ),
        1 => (
            [-1.0, 0.0, 0.0],
            [
                [plane, v0, u0],
                [plane, v0, u1],
                [plane, v1, u1],
                [plane, v1, u0],
            ],
            [[u0, v0], [u1, v0], [u1, v1], [u0, v1]],
        ),
        2 => (
            [0.0, 1.0, 0.0],
            [
                [u0, plane, v1],
                [u1, plane, v1],
                [u1, plane, v0],
                [u0, plane, v0],
            ],
            [[u0, v1], [u1, v1], [u1, v0], [u0, v0]],
        ),
        3 => (
            [0.0, -1.0, 0.0],
            [
                [u0, plane, v0],
                [u1, plane, v0],
                [u1, plane, v1],
                [u0, plane, v1],
            ],
            [[u0, v0], [u1, v0], [u1, v1], [u0, v1]],
        ),
        4 => (
            [0.0, 0.0, 1.0],
            [
                [u0, v0, plane],
                [u1, v0, plane],
                [u1, v1, plane],
                [u0, v1, plane],
            ],
            [[u0, v0], [u1, v0], [u1, v1], [u0, v1]],
        ),
        _ => (
            [0.0, 0.0, -1.0],
            [
                [u1, v0, plane],
                [u0, v0, plane],
                [u0, v1, plane],
                [u1, v1, plane],
            ],
            [[u1, v0], [u0, v0], [u0, v1], [u1, v1]],
        ),
    };
    let quad = [
        pts[0][0], pts[0][1], pts[0][2], n[0], n[1], n[2], uvs[0][0], uvs[0][1], pts[1][0],
        pts[1][1], pts[1][2], n[0], n[1], n[2], uvs[1][0], uvs[1][1], pts[2][0], pts[2][1],
        pts[2][2], n[0], n[1], n[2], uvs[2][0], uvs[2][1], pts[3][0], pts[3][1], pts[3][2], n[0],
        n[1], n[2], uvs[3][0], uvs[3][1],
    ];
    verts.extend_from_slice(&quad);
}

#[inline]
fn emit_quad(
    verts: &mut Vec<f32>,
    idxs: &mut Vec<u32>,
    dir: usize,
    plane: f32,
    u0: f32,
    u1: f32,
    v0: f32,
    v1: f32,
) {
    let bi = (verts.len() / 8) as u32;
    emit_quad_verts(verts, dir, plane, u0, u1, v0, v1);
    idxs.extend_from_slice(&[bi, bi + 1, bi + 2, bi, bi + 2, bi + 3]);
}

#[inline(never)]
fn emit_face_mask_8x8(
    verts: &mut Vec<f32>,
    dir: usize,
    plane: f32,
    us: &[(f32, f32); 8],
    vs: &[(f32, f32); 8],
    exposed_bits: u64,
) {
    let mut rem = exposed_bits;
    while rem != 0 {
        let first = rem.trailing_zeros() as usize;
        let u = first & 7;
        let v = first >> 3;
        let row = ((rem >> (v << 3)) as u8) >> u;
        let w = (!row).trailing_zeros().min((8 - u) as u32) as usize;
        let row_mask = ((1_u64 << w) - 1) << u;
        let mut h = 1_usize;
        while v + h < 8 && ((rem >> ((v + h) << 3)) & row_mask) == row_mask {
            h += 1;
        }
        let mut rect = 0_u64;
        for dv in 0..h {
            rect |= row_mask << ((v + dv) << 3);
        }
        rem &= !rect;
        let u0 = us[u].0;
        let u1 = us[u + w - 1].1;
        let v0 = vs[v].0;
        let v1 = vs[v + h - 1].1;
        if u1 > u0 + 1e-5 && v1 > v0 + 1e-5 {
            emit_quad_verts(verts, dir, plane, u0, u1, v0, v1);
        }
    }
}

#[derive(Clone, Copy)]
enum CarveBrush {
    Sphere {
        center: Vec3,
        radius: f32,
        r2: f32,
    },
    Capsule {
        a: Vec3,
        b: Vec3,
        ab: Vec3,
        inv_ab_len_sq: f32,
        radius: f32,
        r2: f32,
    },
    Box {
        min: Vec3,
        max: Vec3,
    },
}

impl CarveBrush {
    #[inline]
    fn intersects_aabb(self, min: Vec3, max: Vec3) -> bool {
        match self {
            Self::Sphere { center, radius, .. } => {
                DestructionWorld::box_intersects_sphere(min, max, center, radius)
            }
            Self::Capsule { a, b, radius, .. } => {
                DestructionWorld::box_intersects_capsule(min, max, a, b, radius)
            }
            Self::Box {
                min: bmin,
                max: bmax,
            } => DestructionWorld::box_intersects_aabb(min, max, bmin, bmax),
        }
    }

    #[inline]
    fn point_inside_capsule(p: Vec3, a: Vec3, ab: Vec3, inv_ab_len_sq: f32, r2: f32) -> bool {
        let t = if inv_ab_len_sq > 0.0 {
            ((p - a).dot(ab) * inv_ab_len_sq).clamp(0.0, 1.0)
        } else {
            0.0
        };
        (p - (a + ab * t)).length_squared() <= r2
    }

    #[inline]
    fn contains_aabb(self, min: Vec3, max: Vec3) -> bool {
        match self {
            Self::Sphere { center, r2, .. } => {
                let dx = (center.x - min.x).abs().max((max.x - center.x).abs());
                let dy = (center.y - min.y).abs().max((max.y - center.y).abs());
                let dz = (center.z - min.z).abs().max((max.z - center.z).abs());
                dx * dx + dy * dy + dz * dz <= r2
            }
            Self::Capsule {
                a,
                ab,
                inv_ab_len_sq,
                r2,
                ..
            } => {
                for &x in &[min.x, max.x] {
                    for &y in &[min.y, max.y] {
                        for &z in &[min.z, max.z] {
                            if !Self::point_inside_capsule(
                                Vec3::new(x, y, z),
                                a,
                                ab,
                                inv_ab_len_sq,
                                r2,
                            ) {
                                return false;
                            }
                        }
                    }
                }
                true
            }
            Self::Box {
                min: bmin,
                max: bmax,
            } => {
                min.x >= bmin.x
                    && max.x <= bmax.x
                    && min.y >= bmin.y
                    && max.y <= bmax.y
                    && min.z >= bmin.z
                    && max.z <= bmax.z
            }
        }
    }

    /// Evaluate exact `8x8x8` (or `4x4x4` expanded 2x2x2) erased microvoxel bitmask inside coarse
    /// cell `g`, respecting `bedrock_y` protection.
    #[inline(never)]
    fn eval_brick(self, g: IVec3, cs: f32, sub: u8, bedrock_y: f32) -> [u64; 8] {
        let bx = g.x as f32 * cs;
        let by = g.y as f32 * cs;
        let bz = g.z as f32 * cs;
        let fine8 = cs * 0.125;
        let mut out = BRICK_EMPTY;

        if let Self::Box { min, max } = self {
            let step = if sub <= 4 { cs * 0.25 } else { fine8 };
            let n = if sub <= 4 { 4_usize } else { 8_usize };
            let axis_bits = |base: f32, lo: f32, hi: f32| -> u8 {
                let mut m = 0_u8;
                for s in 0..n {
                    let a = base + s as f32 * step;
                    let b = a + step;
                    if a + 1e-5 < hi && b - 1e-5 > lo {
                        if n == 4 {
                            m |= 0b11 << (s * 2);
                        } else {
                            m |= 1 << s;
                        }
                    }
                }
                m
            };
            let xm = axis_bits(bx, min.x, max.x);
            let ym = axis_bits(by, min.y, max.y);
            let zm = axis_bits(bz, min.z, max.z);
            if xm == 0 || ym == 0 || zm == 0 {
                return BRICK_EMPTY;
            }
            let xz = valid_xz_mask(xm, zm);
            for (sy, slot) in out.iter_mut().enumerate() {
                if (ym & (1 << sy)) == 0 {
                    continue;
                }
                let my1 = by + (sy + 1) as f32 * fine8;
                if my1 <= bedrock_y + 1e-4 {
                    continue;
                }
                *slot = xz;
            }
            return out;
        }

        if sub <= 4 {
            let fine4 = cs * 0.25;
            for fy in 0..4_usize {
                let my1 = by + (fy + 1) as f32 * fine4;
                if my1 <= bedrock_y + 1e-4 {
                    continue;
                }
                let cy = by + (fy as f32 + 0.5) * fine4;
                for fz in 0..4_usize {
                    let cz = bz + (fz as f32 + 0.5) * fine4;
                    let mut row_blk = 0_u64;
                    for fx in 0..4_usize {
                        let cx = bx + (fx as f32 + 0.5) * fine4;
                        let hit = match self {
                            Self::Sphere { center, r2, .. } => {
                                let dx = cx - center.x;
                                let dy = cy - center.y;
                                let dz = cz - center.z;
                                dx * dx + dy * dy + dz * dz <= r2
                            }
                            Self::Capsule {
                                a,
                                ab,
                                inv_ab_len_sq,
                                r2,
                                ..
                            } => Self::point_inside_capsule(
                                Vec3::new(cx, cy, cz),
                                a,
                                ab,
                                inv_ab_len_sq,
                                r2,
                            ),
                            Self::Box { .. } => unreachable!(),
                        };
                        if hit {
                            let pair = 0b11_u64 << (fx * 2);
                            row_blk |= (pair | (pair << 8)) << (fz * 16);
                        }
                    }
                    if row_blk != 0 {
                        out[fy * 2] |= row_blk;
                        out[fy * 2 + 1] |= row_blk;
                    }
                }
            }
            return out;
        }

        // Exact 8x8x8 microvoxel evaluation (9.375 cm at cell_size = 0.75 m).
        let mut xs = [0.0_f32; 8];
        let mut zs = [0.0_f32; 8];
        for s in 0..8 {
            let off = (s as f32 + 0.5) * fine8;
            xs[s] = bx + off;
            zs[s] = bz + off;
        }
        // Shared separable quadratic kernel for spheres and axis-aligned horizontal capsules.
        let mut eval_sep = |dx2: &[f32; 8], dz2: &[f32; 8], cy0: f32, r2: f32| {
            for (sy, slot) in out.iter_mut().enumerate() {
                let my1 = by + (sy + 1) as f32 * fine8;
                if my1 <= bedrock_y + 1e-4 {
                    continue;
                }
                let dy = by + (sy as f32 + 0.5) * fine8 - cy0;
                let dy2 = dy * dy;
                if dy2 > r2 {
                    continue;
                }
                let mut lane = 0_u64;
                for (sz, &dz2_s) in dz2.iter().enumerate() {
                    let rem = r2 - dy2 - dz2_s;
                    if rem < 0.0 {
                        continue;
                    }
                    let mut row = 0_u64;
                    if dx2[0] <= rem && dx2[7] <= rem {
                        row = 0xFF;
                    } else {
                        for (sx, &dx2_s) in dx2.iter().enumerate() {
                            if dx2_s <= rem {
                                row |= 1_u64 << sx;
                            }
                        }
                    }
                    lane |= row << (sz << 3);
                }
                *slot = lane;
            }
        };
        match self {
            Self::Sphere { center, r2, .. } => {
                let mut dx2 = [0.0_f32; 8];
                let mut dz2 = [0.0_f32; 8];
                for s in 0..8 {
                    let dx = xs[s] - center.x;
                    let dz = zs[s] - center.z;
                    dx2[s] = dx * dx;
                    dz2[s] = dz * dz;
                }
                eval_sep(&dx2, &dz2, center.y, r2);
            }
            Self::Capsule {
                a,
                ab,
                inv_ab_len_sq,
                r2,
                ..
            } => {
                if ab.y == 0.0 && (ab.z == 0.0 || ab.x == 0.0) {
                    let mut dx2 = [0.0_f32; 8];
                    let mut dz2 = [0.0_f32; 8];
                    let along_x = ab.z == 0.0;
                    for s in 0..8 {
                        let dx = if along_x {
                            let t = ((xs[s] - a.x) * ab.x * inv_ab_len_sq).clamp(0.0, 1.0);
                            xs[s] - (a.x + ab.x * t)
                        } else {
                            xs[s] - a.x
                        };
                        let dz = if along_x {
                            zs[s] - a.z
                        } else {
                            let t = ((zs[s] - a.z) * ab.z * inv_ab_len_sq).clamp(0.0, 1.0);
                            zs[s] - (a.z + ab.z * t)
                        };
                        dx2[s] = dx * dx;
                        dz2[s] = dz * dz;
                    }
                    eval_sep(&dx2, &dz2, a.y, r2);
                } else {
                    let ab_inv = ab * inv_ab_len_sq;
                    let mut dx_a = [0.0_f32; 8];
                    let mut dz_a = [0.0_f32; 8];
                    let mut tx_a = [0.0_f32; 8];
                    let mut tz_a = [0.0_f32; 8];
                    for s in 0..8 {
                        dx_a[s] = xs[s] - a.x;
                        dz_a[s] = zs[s] - a.z;
                        tx_a[s] = dx_a[s] * ab_inv.x;
                        tz_a[s] = dz_a[s] * ab_inv.z;
                    }
                    for (sy, slot) in out.iter_mut().enumerate() {
                        let my1 = by + (sy + 1) as f32 * fine8;
                        if my1 <= bedrock_y + 1e-4 {
                            continue;
                        }
                        let dy_a = by + (sy as f32 + 0.5) * fine8 - a.y;
                        let ty_a = dy_a * ab_inv.y;
                        let mut lane = 0_u64;
                        for sz in 0..8 {
                            let dz = dz_a[sz];
                            let tyz = ty_a + tz_a[sz];
                            let mut row = 0_u64;
                            for sx in 0..8 {
                                let t = (tx_a[sx] + tyz).clamp(0.0, 1.0);
                                let rx = dx_a[sx] - ab.x * t;
                                let ry = dy_a - ab.y * t;
                                let rz = dz - ab.z * t;
                                if rx * rx + ry * ry + rz * rz <= r2 {
                                    row |= 1_u64 << sx;
                                }
                            }
                            lane |= row << (sz << 3);
                        }
                        *slot = lane;
                    }
                }
            }
            Self::Box { .. } => unreachable!(),
        }
        out
    }

    #[inline]
    fn contains_point(self, p: Vec3) -> bool {
        match self {
            Self::Sphere { center, r2, .. } => (p - center).length_squared() <= r2,
            Self::Capsule {
                a,
                ab,
                inv_ab_len_sq,
                r2,
                ..
            } => Self::point_inside_capsule(p, a, ab, inv_ab_len_sq, r2),
            Self::Box { min, max } => {
                p.x >= min.x
                    && p.x <= max.x
                    && p.y >= min.y
                    && p.y <= max.y
                    && p.z >= min.z
                    && p.z <= max.z
            }
        }
    }

    #[inline]
    fn cavity_target(self, p: Vec3) -> Vec3 {
        match self {
            Self::Sphere { center, .. } => center,
            Self::Capsule {
                a,
                ab,
                inv_ab_len_sq,
                ..
            } => {
                let t = if inv_ab_len_sq > 0.0 {
                    ((p - a).dot(ab) * inv_ab_len_sq).clamp(0.0, 1.0)
                } else {
                    0.0
                };
                a + ab * t
            }
            Self::Box { min, max } => (min + max) * 0.5,
        }
    }
}

/// Compact O(1) open-addressed sparse storage mapping local cell index (`u32`) to an `8x8x8`
/// bitmask (`64 B`), avoiding `HashMap<usize, [u64; 8]>` codegen and `O(K^2)` `Vec::insert` shifts.
#[derive(Clone, Debug, Default)]
struct SparseBricks {
    entries: Vec<(u32, [u64; 8])>,
    /// Open-addressed hash table storing `slot + 1` (`0` = empty); power-of-2 length when non-empty.
    table: Vec<u32>,
    unsorted: bool,
}

impl SparseBricks {
    #[inline]
    const fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    #[inline]
    const fn hash(key: u32, mask: usize) -> usize {
        ((key ^ (key >> 16)).wrapping_mul(0x045D_9F3B) as usize) & mask
    }

    #[inline(never)]
    fn rebuild_table_cap(&mut self, cap: usize) {
        self.table.clear();
        self.table.resize(cap, 0);
        let mask = cap - 1;
        for (slot, &(k, _)) in self.entries.iter().enumerate() {
            let mut p = Self::hash(k, mask);
            while self.table[p] != 0 {
                p = (p + 1) & mask;
            }
            self.table[p] = (slot as u32) + 1;
        }
    }

    #[inline(never)]
    fn sort_and_reindex(&mut self) {
        if !self.unsorted {
            return;
        }
        // Compact Ciura-gap shellsort avoids monomorphizing `driftsort` for 72-byte `(u32, [u64; 8])`
        // while running near-linear on our mostly-sorted brick arrays.
        let n = self.entries.len();
        const GAPS: [usize; 9] = [1750, 701, 301, 132, 57, 23, 10, 4, 1];
        for &gap in &GAPS {
            if gap >= n {
                continue;
            }
            for i in gap..n {
                let mut j = i;
                while j >= gap && self.entries[j - gap].0 > self.entries[j].0 {
                    self.entries.swap(j - gap, j);
                    j -= gap;
                }
            }
        }
        if n == 0 {
            self.table.clear();
        } else {
            let cap = (n * 2).next_power_of_two().max(16);
            self.rebuild_table_cap(cap);
        }
        self.unsorted = false;
    }

    #[inline(never)]
    fn get(&self, idx: usize) -> Option<&[u64; 8]> {
        if self.entries.is_empty() {
            return None;
        }
        let key = idx as u32;
        let mask = self.table.len() - 1;
        let mut p = Self::hash(key, mask);
        loop {
            let s = self.table[p];
            if s == 0 {
                return None;
            }
            let entry = &self.entries[(s - 1) as usize];
            if entry.0 == key {
                return Some(&entry.1);
            }
            p = (p + 1) & mask;
        }
    }

    #[inline]
    fn insert(&mut self, idx: usize, val: [u64; 8]) {
        *self.get_or_insert_empty(idx) = val;
    }

    #[inline(never)]
    fn get_or_insert_empty(&mut self, idx: usize) -> &mut [u64; 8] {
        if self.entries.len() * 2 >= self.table.len() {
            let new_cap = (self.table.len() * 2).max(16);
            self.rebuild_table_cap(new_cap);
        }
        let key = idx as u32;
        let mask = self.table.len() - 1;
        let mut p = Self::hash(key, mask);
        loop {
            let s = self.table[p];
            if s == 0 {
                let slot = self.entries.len();
                if let Some(&(prev_k, _)) = self.entries.last()
                    && prev_k > key
                {
                    self.unsorted = true;
                }
                self.entries.push((key, BRICK_EMPTY));
                self.table[p] = (slot as u32) + 1;
                return &mut self.entries[slot].1;
            }
            let slot = (s - 1) as usize;
            if self.entries[slot].0 == key {
                return &mut self.entries[slot].1;
            }
            p = (p + 1) & mask;
        }
    }

    #[inline(never)]
    fn remove(&mut self, idx: usize) -> Option<[u64; 8]> {
        if self.entries.is_empty() {
            return None;
        }
        let key = idx as u32;
        let mask = self.table.len() - 1;
        let mut pos = Self::hash(key, mask);
        let slot = loop {
            let s = self.table[pos];
            if s == 0 {
                return None;
            }
            let sl = (s - 1) as usize;
            if self.entries[sl].0 == key {
                break sl;
            }
            pos = (pos + 1) & mask;
        };
        // Backward-shift deletion preserves probe chains with zero tombstones.
        let mut hole = pos;
        let mut cur = (hole + 1) & mask;
        loop {
            let cv = self.table[cur];
            if cv == 0 {
                self.table[hole] = 0;
                break;
            }
            let home = Self::hash(self.entries[(cv - 1) as usize].0, mask);
            if (hole.wrapping_sub(home) & mask) < (cur.wrapping_sub(home) & mask) {
                self.table[hole] = cv;
                hole = cur;
            }
            cur = (cur + 1) & mask;
        }
        let last_slot = self.entries.len() - 1;
        let (_, removed_val) = self.entries.swap_remove(slot);
        if slot != last_slot {
            let moved_key = self.entries[slot].0;
            let mut mp = Self::hash(moved_key, mask);
            loop {
                if self.table[mp] == (last_slot as u32) + 1 {
                    self.table[mp] = (slot as u32) + 1;
                    break;
                }
                mp = (mp + 1) & mask;
            }
            self.unsorted = true;
        }
        Some(removed_val)
    }

    #[inline]
    fn shrink_if_empty(&mut self) {
        if self.entries.is_empty() {
            if self.entries.capacity() > 0 {
                self.entries.shrink_to_fit();
            }
            if !self.table.is_empty() || self.table.capacity() > 0 {
                self.table.clear();
                self.table.shrink_to_fit();
            }
            self.unsorted = false;
        }
    }
}

#[derive(Clone, Debug)]
struct ActiveBoxGrid {
    origin: IVec3,
    dims: [usize; 3],
    /// `0 = solid`, `1 = erased`, `2 = bedrock (solid, uncarvable below bedrock_y)`,
    /// `3 = partially carved refined cell (erased bitmask in `bricks`)`.
    cells: Vec<u8>,
    /// Sparse `8x8x8` erased bitmasks (`1 = erased`, `0 = solid`, 64 B each) for state-`3` cells only.
    bricks: SparseBricks,
    solid_count: u32,
    residual_aabbs: Vec<f32>,
}

/// Bit-packed 8x8x8 sparse cell set (`1 bit / cell`, 64 B per 512 cells) replacing `HashSet<IVec3>`
/// so multi-million-cell destruction sessions stay in low single-digit MiB instead of hundreds of MiB.
#[derive(Clone, Debug, Default)]
struct BitCellSet {
    chunks: HashMap<IVec3, [u64; 8]>,
}

impl BitCellSet {
    #[inline]
    fn key_and_bit(g: IVec3) -> (IVec3, usize, u64) {
        let ck = IVec3::new(g.x.div_euclid(8), g.y.div_euclid(8), g.z.div_euclid(8));
        #[allow(clippy::cast_sign_loss)]
        let lx = g.x.rem_euclid(8) as usize;
        #[allow(clippy::cast_sign_loss)]
        let ly = g.y.rem_euclid(8) as usize;
        #[allow(clippy::cast_sign_loss)]
        let lz = g.z.rem_euclid(8) as usize;
        (ck, ly, 1_u64 << ((lz << 3) | lx))
    }

    #[inline]
    fn insert(&mut self, g: IVec3) {
        let (ck, ly, bit) = Self::key_and_bit(g);
        self.chunks.entry(ck).or_insert([0; 8])[ly] |= bit;
    }

    #[inline]
    fn contains(&self, g: IVec3) -> bool {
        let (ck, ly, bit) = Self::key_and_bit(g);
        self.chunks.get(&ck).is_some_and(|w| (w[ly] & bit) != 0)
    }

    fn clear(&mut self) {
        self.chunks.clear();
        self.chunks.shrink_to_fit();
    }

    fn push_sorted_coords(&self, out: &mut Vec<i32>) {
        if self.chunks.is_empty() {
            return;
        }
        let mut keys: Vec<IVec3> = self.chunks.keys().copied().collect();
        keys.sort_unstable_by_key(|k| (k.y, k.z, k.x));
        for ck in keys {
            let Some(words) = self.chunks.get(&ck) else {
                continue;
            };
            let bx = ck.x * 8;
            let by = ck.y * 8;
            let bz = ck.z * 8;
            for (ly, &w0) in words.iter().enumerate() {
                let mut w = w0;
                #[allow(clippy::cast_possible_truncation, clippy::cast_possible_wrap)]
                let gy = by + ly as i32;
                while w != 0 {
                    let tz = w.trailing_zeros();
                    w &= w - 1;
                    #[allow(clippy::cast_possible_wrap)]
                    let lx = (tz & 7) as i32;
                    #[allow(clippy::cast_possible_wrap)]
                    let lz = (tz >> 3) as i32;
                    out.extend_from_slice(&[bx + lx, gy, bz + lz]);
                }
            }
        }
    }
}

impl ActiveBoxGrid {
    #[inline]
    const fn idx(&self, lx: usize, ly: usize, lz: usize) -> usize {
        (ly * self.dims[2] + lz) * self.dims[0] + lx
    }

    #[inline]
    fn solid_brick_at(
        &self,
        box_min: Vec3,
        box_max: Vec3,
        cs: f32,
        idx: usize,
        lx: usize,
        ly: usize,
        lz: usize,
    ) -> [u64; 8] {
        let cell = self.cells[idx];
        if cell == 1 {
            return BRICK_EMPTY;
        }
        let interior = lx > 0
            && lx + 1 < self.dims[0]
            && ly > 0
            && ly + 1 < self.dims[1]
            && lz > 0
            && lz + 1 < self.dims[2];
        let solid_valid = if interior {
            BRICK_FULL
        } else {
            let g = IVec3::new(
                self.origin.x + lx as i32,
                self.origin.y + ly as i32,
                self.origin.z + lz as i32,
            );
            cell_valid_bricks(g, cs, box_min, box_max, false, f32::NEG_INFINITY).0
        };
        if cell != 3 {
            return solid_valid;
        }
        let Some(erased) = self.bricks.get(idx) else {
            return solid_valid;
        };
        let mut out = BRICK_EMPTY;
        for sy in 0..8 {
            out[sy] = solid_valid[sy] & !erased[sy];
        }
        out
    }

    #[inline]
    fn is_point_solid(&self, cs: f32, probe: Vec3, lx: usize, ly: usize, lz: usize) -> bool {
        let idx = self.idx(lx, ly, lz);
        let cell = self.cells[idx];
        if cell == 1 {
            return false;
        }
        if cell != 3 {
            return true;
        }
        let Some(erased) = self.bricks.get(idx) else {
            return true;
        };
        let fine = cs * 0.125;
        let gx = self.origin.x + lx as i32;
        let gy = self.origin.y + ly as i32;
        let gz = self.origin.z + lz as i32;
        let sx = (((probe.x - gx as f32 * cs) / fine).floor() as i32).clamp(0, 7) as usize;
        let sy = (((probe.y - gy as f32 * cs) / fine).floor() as i32).clamp(0, 7) as usize;
        let sz = (((probe.z - gz as f32 * cs) / fine).floor() as i32).clamp(0, 7) as usize;
        (erased[sy] & (1_u64 << ((sz << 3) | sx))) == 0
    }

    #[inline]
    fn clipped_cell_bounds(
        &self,
        box_min: Vec3,
        box_max: Vec3,
        cell_size: f32,
        lx: usize,
        ly: usize,
        lz: usize,
    ) -> (Vec3, Vec3) {
        #[allow(clippy::cast_precision_loss, clippy::cast_possible_truncation)]
        let gx = (self.origin.x + lx as i32) as f32;
        #[allow(clippy::cast_precision_loss, clippy::cast_possible_truncation)]
        let gy = (self.origin.y + ly as i32) as f32;
        #[allow(clippy::cast_precision_loss, clippy::cast_possible_truncation)]
        let gz = (self.origin.z + lz as i32) as f32;
        let cmin = Vec3::new(
            (gx * cell_size).max(box_min.x),
            (gy * cell_size).max(box_min.y),
            (gz * cell_size).max(box_min.z),
        );
        let cmax = Vec3::new(
            ((gx + 1.0) * cell_size).min(box_max.x),
            ((gy + 1.0) * cell_size).min(box_max.y),
            ((gz + 1.0) * cell_size).min(box_max.z),
        );
        (cmin, cmax)
    }

    #[inline]
    fn tight_cell_bounds(
        &self,
        box_min: Vec3,
        box_max: Vec3,
        cell_size: f32,
        lx: usize,
        ly: usize,
        lz: usize,
    ) -> Option<(Vec3, Vec3)> {
        let idx = self.idx(lx, ly, lz);
        let cell = self.cells[idx];
        if cell == 1 {
            return None;
        }
        if cell != 3 {
            return Some(self.clipped_cell_bounds(box_min, box_max, cell_size, lx, ly, lz));
        }
        let g = IVec3::new(
            self.origin.x + lx as i32,
            self.origin.y + ly as i32,
            self.origin.z + lz as i32,
        );
        let solid = self.solid_brick_at(box_min, box_max, cell_size, idx, lx, ly, lz);
        brick_solid_bounds(g, cell_size, box_min, box_max, &solid)
    }
}

#[derive(Clone, Debug)]
struct RegisteredBox {
    min: Vec3,
    max: Vec3,
    flags: u8,
    active: Option<ActiveBoxGrid>,
    completely_removed: bool,
    /// Indices of boxes directly underneath this box (`other.max.y ~= self.min.y` and XZ overlap).
    supported_by: Vec<usize>,
    /// Indices of boxes resting directly on top of this box.
    supports: Vec<usize>,
    /// Indices of adjacent/touching boxes (for cross-seam solid lookups).
    neighbors: Vec<usize>,
}

/// Exact-bounds sparse destruction layer preserving bespoke non-grid boxes
/// (thin walls, stacked roofs, and multi-tile terrain with bedrock cap).
pub struct DestructionWorld {
    cell_size: f32,
    inv_cell_size: f32,
    bedrock_y: f32,
    ground_y: f32,
    /// Sparse microvoxel refinement factor (`1` = coarse default, `4` = 4^3, `8` = 8^3 = 512x vol).
    refinement: u8,
    boxes: Vec<RegisteredBox>,
    /// Global bit-packed set of fully erased `(gx, gy, gz)` coarse cells across all blasts.
    global_carved: BitCellSet,
    /// Global sparse `8x8x8` erased bitmasks for partially carved boundary coarse cells only.
    global_refined: HashMap<IVec3, [u64; 8]>,
    /// Packed `[gx, gy, gz, ...]` fully cleared coarse cells from the most recent carve.
    last_newly_carved: Vec<i32>,
    /// Packed `[gx, gy, gz, word0, ..., word15, ...]` (19 i32s/record) updated partial coarse cells
    /// (plus all-ones `-1` x 16 for pages dropped on transition to fully cleared) from the most recent carve.
    last_newly_refined: Vec<i32>,
    /// Per-source `[gx, gy, gz, ...]` coarse cells that lost material during the most recent carve.
    last_newly_erased: HashMap<usize, Vec<i32>>,
    /// Per-source count of microvoxels (or coarse cells when `refinement == 1`) removed in the most recent carve.
    last_newly_erased_micro: Vec<u32>,
    /// Most recent carve brush + blast origin for opt-in `/100` grain sampling (`newly_fractured_grains`).
    last_brush: Option<(CarveBrush, Vec3)>,
    /// Per-source newly erased `8x8x8` bitmasks from the most recent carve only (`(source_id, g, new_bits)`).
    last_erased_bricks: Vec<(u32, IVec3, [u64; 8])>,
    pending_clusters: Vec<DestructionCluster>,
    retained_cluster_meshes: HashMap<u32, (Vec<f32>, Vec<u32>)>,
    retained_cluster_voxels: HashMap<u32, RetainedClusterVoxels>,
    last_fracture: FracturedCluster,
    drained_cluster_ids: Vec<u32>,
    next_cluster_id: u32,
}

impl DestructionWorld {
    /// Create a new sparse exact-bounds destruction world (`cell_size = 0.75`, `bedrock_y = -4.5`).
    ///
    /// # Errors
    /// Returns an error if `cell_size` is non-finite or outside `[0.05, 8.0]`.
    pub fn new(cell_size: f32, bedrock_y: f32) -> Result<Self> {
        ensure!(
            cell_size.is_finite() && (0.05..=8.0).contains(&cell_size),
            "cell_size must be finite in [0.05, 8.0]"
        );
        ensure!(bedrock_y.is_finite(), "bedrock_y must be finite");
        Ok(Self {
            cell_size,
            inv_cell_size: 1.0 / cell_size,
            bedrock_y,
            ground_y: 0.0,
            refinement: 1,
            boxes: Vec::new(),
            global_carved: BitCellSet::default(),
            global_refined: HashMap::new(),
            last_newly_carved: Vec::new(),
            last_newly_refined: Vec::new(),
            last_newly_erased: HashMap::new(),
            last_newly_erased_micro: Vec::new(),
            last_brush: None,
            last_erased_bricks: Vec::new(),
            pending_clusters: Vec::new(),
            retained_cluster_meshes: HashMap::new(),
            retained_cluster_voxels: HashMap::new(),
            last_fracture: FracturedCluster::default(),
            drained_cluster_ids: Vec::new(),
            next_cluster_id: 1,
        })
    }

    /// Opt-in sparse boundary microvoxel refinement (call before [`Self::register_boxes`]).
    /// `0` or `1` disables refinement; `2..=4` selects `4^3` (`18.75 cm`); `5+` selects `8^3` (`9.375 cm`).
    /// Preserved across subsequent [`Self::register_boxes`] resets.
    ///
    /// # Errors
    /// Returns an error if called after boxes have already been registered.
    pub fn enable_refinement(&mut self, subdivisions: u32) -> Result<u32> {
        ensure!(
            self.boxes.is_empty(),
            "enable_refinement must be called before register_boxes"
        );
        let eff = match subdivisions {
            0 | 1 => 1_u8,
            2..=4 => 4_u8,
            _ => 8_u8,
        };
        self.refinement = eff;
        Ok(u32::from(eff))
    }

    #[must_use]
    pub const fn refinement(&self) -> u32 {
        self.refinement as u32
    }

    #[must_use]
    pub const fn cell_size(&self) -> f32 {
        self.cell_size
    }

    #[must_use]
    pub const fn bedrock_y(&self) -> f32 {
        self.bedrock_y
    }

    #[must_use]
    pub fn box_count(&self) -> usize {
        self.boxes.len()
    }

    /// Global grid coordinate using exact `floor(world / cell_size)`.
    #[inline]
    #[must_use]
    #[allow(clippy::cast_possible_truncation)]
    pub fn world_to_cell(&self, p: Vec3) -> IVec3 {
        IVec3::new(
            (p.x * self.inv_cell_size).floor() as i32,
            (p.y * self.inv_cell_size).floor() as i32,
            (p.z * self.inv_cell_size).floor() as i32,
        )
    }

    /// Register ordered axis-aligned boxes (`6` floats per box: `minX, minY, minZ, maxX, maxY, maxZ`).
    /// Indices are stable `source_id`s (`0..N-1`). Unchanged boxes allocate zero cells.
    ///
    /// # Errors
    /// Returns an error if `bounds.len()` is not a multiple of 6 or contains non-finite values.
    pub fn register_boxes(&mut self, bounds: &[f32], flags: Option<&[u8]>) -> Result<usize> {
        ensure!(
            bounds.len().is_multiple_of(6),
            "bounds length must be a multiple of 6"
        );
        let n = bounds.len() / 6;
        if let Some(f) = flags {
            ensure!(f.len() == n, "flags length must match box count");
        }
        self.boxes.clear();
        self.boxes.reserve(n);
        self.global_carved.clear();
        self.global_refined.clear();
        self.global_refined.shrink_to_fit();
        self.last_newly_carved.clear();
        self.last_newly_refined.clear();
        self.last_newly_erased.clear();
        self.last_newly_erased_micro.clear();
        self.last_newly_erased_micro.resize(n, 0);
        self.last_brush = None;
        self.last_erased_bricks.clear();
        if self.last_erased_bricks.capacity() > 4096 {
            self.last_erased_bricks.shrink_to_fit();
        }
        self.pending_clusters.clear();
        self.retained_cluster_meshes.clear();
        self.retained_cluster_voxels.clear();
        self.last_fracture = FracturedCluster::default();
        self.drained_cluster_ids.clear();
        self.next_cluster_id = 1;

        for i in 0..n {
            let o = i * 6;
            let min = Vec3::new(bounds[o], bounds[o + 1], bounds[o + 2]);
            let max = Vec3::new(bounds[o + 3], bounds[o + 4], bounds[o + 5]);
            ensure!(
                min.is_finite()
                    && max.is_finite()
                    && min.x <= max.x
                    && min.y <= max.y
                    && min.z <= max.z,
                "invalid box bounds at index {i}"
            );
            let f = flags.map_or(0, |fl| fl[i]);
            self.boxes.push(RegisteredBox {
                min,
                max,
                flags: f,
                active: None,
                completely_removed: false,
                supported_by: Vec::new(),
                supports: Vec::new(),
                neighbors: Vec::new(),
            });
        }

        // Build lightweight static neighbor & inter-source vertical support adjacency (`O(N^2)` for ~600 boxes < 0.2ms).
        let seam_eps = 0.08_f32;
        let support_eps = 0.12_f32;
        for i in 0..n {
            let (ai_min, ai_max) = (self.boxes[i].min, self.boxes[i].max);
            for j in (i + 1)..n {
                let (aj_min, aj_max) = (self.boxes[j].min, self.boxes[j].max);
                let overlap_x = ai_min.x <= aj_max.x + seam_eps && aj_min.x <= ai_max.x + seam_eps;
                let overlap_y = ai_min.y <= aj_max.y + seam_eps && aj_min.y <= ai_max.y + seam_eps;
                let overlap_z = ai_min.z <= aj_max.z + seam_eps && aj_min.z <= ai_max.z + seam_eps;
                if overlap_x && overlap_y && overlap_z {
                    self.boxes[i].neighbors.push(j);
                    self.boxes[j].neighbors.push(i);
                }
                let xz_overlap = ai_min.x < aj_max.x - 1e-4
                    && aj_min.x < ai_max.x - 1e-4
                    && ai_min.z < aj_max.z - 1e-4
                    && aj_min.z < ai_max.z - 1e-4;
                if xz_overlap {
                    // Check if j sits on top of i (`j.min.y ~= i.max.y`, or overlaps vertically into i).
                    if aj_min.y >= ai_min.y - support_eps
                        && aj_min.y <= ai_max.y + support_eps
                        && aj_max.y > ai_max.y + 1e-3
                    {
                        self.boxes[j].supported_by.push(i);
                        self.boxes[i].supports.push(j);
                    }
                    if ai_min.y >= aj_min.y - support_eps
                        && ai_min.y <= aj_max.y + support_eps
                        && ai_max.y > aj_max.y + 1e-3
                    {
                        self.boxes[i].supported_by.push(j);
                        self.boxes[j].supports.push(i);
                    }
                }
            }
        }
        Ok(n)
    }

    #[inline]
    #[allow(clippy::cast_sign_loss)]
    fn box_grid_extents(&self, bmin: Vec3, bmax: Vec3) -> (IVec3, [usize; 3]) {
        let origin = self.world_to_cell(bmin);
        let max_cell = self.world_to_cell(Vec3::new(
            (bmax.x - 1e-4).max(bmin.x),
            (bmax.y - 1e-4).max(bmin.y),
            (bmax.z - 1e-4).max(bmin.z),
        ));
        let dx = (max_cell.x - origin.x + 1).max(1) as usize;
        let dy = (max_cell.y - origin.y + 1).max(1) as usize;
        let dz = (max_cell.z - origin.z + 1).max(1) as usize;
        (origin, [dx, dy, dz])
    }

    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    fn activate_box(&mut self, id: usize) {
        if self.boxes[id].active.is_some() || self.boxes[id].completely_removed {
            return;
        }
        let bmin = self.boxes[id].min;
        let bmax = self.boxes[id].max;
        let (origin, [dx, dy, dz]) = self.box_grid_extents(bmin, bmax);
        let total = dx * dy * dz;
        let mut cells = vec![0_u8; total];
        let is_terrain = bmin.y < -0.05;
        let is_indestructible = (self.boxes[id].flags & DESTRUCT_INDESTRUCTIBLE) != 0;
        let mut solid_count = 0_u32;
        #[allow(clippy::cast_precision_loss)]
        for ly in 0..dy {
            let cell_top = ((origin.y + ly as i32 + 1) as f32 * self.cell_size).min(bmax.y);
            let is_bedrock_cell =
                is_indestructible || (is_terrain && cell_top <= self.bedrock_y + 1e-4);
            let val = if is_bedrock_cell { 2_u8 } else { 0_u8 };
            for lz in 0..dz {
                let row = (ly * dz + lz) * dx;
                for lx in 0..dx {
                    cells[row + lx] = val;
                    solid_count += 1;
                }
            }
        }
        self.boxes[id].active = Some(ActiveBoxGrid {
            origin,
            dims: [dx, dy, dz],
            cells,
            bricks: SparseBricks::default(),
            solid_count,
            residual_aabbs: vec![bmin.x, bmin.y, bmin.z, bmax.x, bmax.y, bmax.z],
        });
    }

    #[inline]
    fn box_intersects_sphere(min: Vec3, max: Vec3, center: Vec3, radius: f32) -> bool {
        let closest = center.clamp(min, max);
        (closest - center).length_squared() <= radius * radius
    }

    #[inline]
    fn box_intersects_aabb(min_a: Vec3, max_a: Vec3, min_b: Vec3, max_b: Vec3) -> bool {
        min_a.x <= max_b.x
            && max_a.x >= min_b.x
            && min_a.y <= max_b.y
            && max_a.y >= min_b.y
            && min_a.z <= max_b.z
            && max_a.z >= min_b.z
    }

    #[inline]
    fn box_intersects_capsule(min: Vec3, max: Vec3, a: Vec3, b: Vec3, radius: f32) -> bool {
        let cap_min = a.min(b) - Vec3::splat(radius);
        let cap_max = a.max(b) + Vec3::splat(radius);
        if !Self::box_intersects_aabb(min, max, cap_min, cap_max) {
            return false;
        }
        let ab = b - a;
        let ab_len_sq = ab.length_squared();
        let center = (min + max) * 0.5;
        let t = if ab_len_sq > 1e-8 {
            ((center - a).dot(ab) / ab_len_sq).clamp(0.0, 1.0)
        } else {
            0.0
        };
        let seg_pt = a + ab * t;
        let closest = seg_pt.clamp(min, max);
        // Refine t against closest box point.
        let t2 = if ab_len_sq > 1e-8 {
            ((closest - a).dot(ab) / ab_len_sq).clamp(0.0, 1.0)
        } else {
            0.0
        };
        let seg_pt2 = a + ab * t2;
        let closest2 = seg_pt2.clamp(min, max);
        (closest2 - seg_pt2).length_squared() <= radius * radius
    }

    #[inline(never)]
    fn mark_global_full(
        &mut self,
        g: IVec3,
        newly_carved: &mut BitCellSet,
        refined_touched: &mut Vec<IVec3>,
    ) {
        if self.global_carved.contains(g) {
            return;
        }
        if self.global_refined.remove(&g).is_some() {
            refined_touched.push(g);
        }
        self.global_carved.insert(g);
        newly_carved.insert(g);
    }

    #[inline(never)]
    fn mark_global_bits(
        &mut self,
        g: IVec3,
        bits: &[u64; 8],
        newly_carved: &mut BitCellSet,
        refined_touched: &mut Vec<IVec3>,
    ) {
        if self.global_carved.contains(g) || brick_is_empty(bits) {
            return;
        }
        if brick_is_full(bits) {
            self.mark_global_full(g, newly_carved, refined_touched);
            return;
        }
        let entry = self.global_refined.entry(g).or_insert(BRICK_EMPTY);
        if brick_or_changed(entry, bits) == 0 {
            return;
        }
        if brick_is_full(entry) {
            self.global_refined.remove(&g);
            self.global_carved.insert(g);
            newly_carved.insert(g);
        }
        refined_touched.push(g);
    }

    #[inline]
    fn scale_micro_units(&self, bits: u32) -> u32 {
        if self.refinement == 4 {
            bits.div_ceil(8)
        } else {
            bits
        }
    }

    /// Carve a spherical blast into registered boxes. Returns sorted dirty `source_id`s.
    pub fn carve_sphere(&mut self, center: Vec3, radius: f32) -> Vec<u32> {
        if !center.is_finite() || !radius.is_finite() || radius <= 0.0 {
            self.last_newly_carved.clear();
            self.last_newly_refined.clear();
            self.last_newly_erased.clear();
            self.last_newly_erased_micro.fill(0);
            self.last_brush = None;
            self.last_erased_bricks.clear();
            return Vec::new();
        }
        let bmin = center - Vec3::splat(radius);
        let bmax = center + Vec3::splat(radius);
        self.carve_with_brush(
            bmin,
            bmax,
            center,
            CarveBrush::Sphere {
                center,
                radius,
                r2: radius * radius,
            },
        )
    }

    /// Carve a capsule tunnel (`a -> b`, `radius`) into registered boxes. Returns dirty `source_id`s.
    pub fn carve_capsule(&mut self, a: Vec3, b: Vec3, radius: f32) -> Vec<u32> {
        if !a.is_finite() || !b.is_finite() || !radius.is_finite() || radius <= 0.0 {
            self.last_newly_carved.clear();
            self.last_newly_refined.clear();
            self.last_newly_erased.clear();
            self.last_newly_erased_micro.fill(0);
            self.last_brush = None;
            self.last_erased_bricks.clear();
            return Vec::new();
        }
        let bmin = a.min(b) - Vec3::splat(radius);
        let bmax = a.max(b) + Vec3::splat(radius);
        let center = (a + b) * 0.5;
        let ab = b - a;
        let ab_len_sq = ab.length_squared();
        let inv_ab_len_sq = if ab_len_sq > 1e-8 {
            1.0 / ab_len_sq
        } else {
            0.0
        };
        self.carve_with_brush(
            bmin,
            bmax,
            center,
            CarveBrush::Capsule {
                a,
                b,
                ab,
                inv_ab_len_sq,
                radius,
                r2: radius * radius,
            },
        )
    }

    /// Carve an axis-aligned box into registered boxes. Returns dirty `source_id`s.
    pub fn carve_box(&mut self, min: Vec3, max: Vec3) -> Vec<u32> {
        if !min.is_finite()
            || !max.is_finite()
            || min.x >= max.x
            || min.y >= max.y
            || min.z >= max.z
        {
            self.last_newly_carved.clear();
            self.last_newly_refined.clear();
            self.last_newly_erased.clear();
            self.last_newly_erased_micro.fill(0);
            self.last_brush = None;
            self.last_erased_bricks.clear();
            return Vec::new();
        }
        let center = (min + max) * 0.5;
        self.carve_with_brush(min, max, center, CarveBrush::Box { min, max })
    }

    #[allow(
        clippy::cast_possible_truncation,
        clippy::cast_precision_loss,
        clippy::too_many_lines
    )]
    fn carve_with_brush(
        &mut self,
        brush_min: Vec3,
        brush_max: Vec3,
        blast_origin: Vec3,
        brush: CarveBrush,
    ) -> Vec<u32> {
        // Release meshes from clusters drained on a prior frame so memory stays bounded.
        for cid in self.drained_cluster_ids.drain(..) {
            self.retained_cluster_meshes.remove(&cid);
            self.retained_cluster_voxels.remove(&cid);
        }
        self.last_newly_carved.clear();
        self.last_newly_refined.clear();
        self.last_newly_erased.clear();
        self.last_newly_erased_micro.fill(0);
        self.last_brush = Some((brush, blast_origin));
        self.last_erased_bricks.clear();
        let mut newly_carved_set = BitCellSet::default();
        let mut refined_touched: Vec<IVec3> = Vec::new();

        // 1) Record EVERY global grid cell touched by the brush (including empty air next to facades).
        let gmin = self.world_to_cell(brush_min);
        let gmax = self.world_to_cell(brush_max);
        let cs = self.cell_size;
        let refined = self.refinement > 1;
        let mut brush_full = BitCellSet::default();
        let mut brush_masks: HashMap<IVec3, [u64; 8]> = HashMap::new();

        for gy in gmin.y..=gmax.y {
            let cy0 = gy as f32 * cs;
            let cy1 = cy0 + cs;
            if cy1 <= self.bedrock_y + 1e-4 {
                continue;
            }
            let straddles_bedrock = cy0 < self.bedrock_y - 1e-4;
            for gz in gmin.z..=gmax.z {
                let cz0 = gz as f32 * cs;
                let cz1 = cz0 + cs;
                for gx in gmin.x..=gmax.x {
                    let cx0 = gx as f32 * cs;
                    let cx1 = cx0 + cs;
                    let cmin = Vec3::new(cx0, cy0, cz0);
                    let cmax = Vec3::new(cx1, cy1, cz1);
                    if !brush.intersects_aabb(cmin, cmax) {
                        continue;
                    }
                    let g = IVec3::new(gx, gy, gz);
                    if !refined {
                        newly_carved_set.insert(g);
                        self.global_carved.insert(g);
                    } else if !straddles_bedrock && brush.contains_aabb(cmin, cmax) {
                        brush_full.insert(g);
                        self.mark_global_full(g, &mut newly_carved_set, &mut refined_touched);
                    } else {
                        let bits = brush.eval_brick(g, cs, self.refinement, self.bedrock_y);
                        if !brick_is_empty(&bits) {
                            if brick_is_full(&bits) {
                                brush_full.insert(g);
                                self.mark_global_full(
                                    g,
                                    &mut newly_carved_set,
                                    &mut refined_touched,
                                );
                            } else {
                                self.mark_global_bits(
                                    g,
                                    &bits,
                                    &mut newly_carved_set,
                                    &mut refined_touched,
                                );
                                brush_masks.insert(g, bits);
                            }
                        }
                    }
                }
            }
        }

        // 2) Carve intersecting boxes using clamped brush-to-grid cell ranges.
        let n_boxes = self.boxes.len();
        let mut dirty_mask = vec![false; n_boxes];
        let mut dirty_any = false;
        let sub = self.refinement;
        let bedrock_y = self.bedrock_y;
        for (i, dirty_slot) in dirty_mask.iter_mut().enumerate() {
            if self.boxes[i].completely_removed
                || (self.boxes[i].flags & DESTRUCT_INDESTRUCTIBLE) != 0
            {
                continue;
            }
            if !brush.intersects_aabb(self.boxes[i].min, self.boxes[i].max) {
                continue;
            }
            self.activate_box(i);
            let bmin = self.boxes[i].min;
            let bmax = self.boxes[i].max;
            let is_terrain = bmin.y < -0.05;
            let mut changed = false;
            let mut micro_removed = 0_u32;
            if let Some(grid) = &mut self.boxes[i].active {
                let [dx, dy, dz] = grid.dims;
                #[allow(clippy::cast_possible_wrap)]
                let x0 = (gmin.x - grid.origin.x).clamp(0, dx as i32);
                #[allow(clippy::cast_possible_wrap)]
                let x1 = (gmax.x - grid.origin.x).clamp(-1, dx as i32 - 1);
                #[allow(clippy::cast_possible_wrap)]
                let y0 = (gmin.y - grid.origin.y).clamp(0, dy as i32);
                #[allow(clippy::cast_possible_wrap)]
                let y1 = (gmax.y - grid.origin.y).clamp(-1, dy as i32 - 1);
                #[allow(clippy::cast_possible_wrap)]
                let z0 = (gmin.z - grid.origin.z).clamp(0, dz as i32);
                #[allow(clippy::cast_possible_wrap)]
                let z1 = (gmax.z - grid.origin.z).clamp(-1, dz as i32 - 1);
                if x0 <= x1 && y0 <= y1 && z0 <= z1 {
                    let mut erased_buf = Vec::new();
                    #[allow(clippy::cast_sign_loss)]
                    for ly in (y0 as usize)..=(y1 as usize) {
                        for lz in (z0 as usize)..=(z1 as usize) {
                            for lx in (x0 as usize)..=(x1 as usize) {
                                let idx = grid.idx(lx, ly, lz);
                                let cell = grid.cells[idx];
                                if refined {
                                    if cell == 1 || cell == 2 {
                                        continue;
                                    }
                                    let gx = grid.origin.x + lx as i32;
                                    let gy = grid.origin.y + ly as i32;
                                    let gz = grid.origin.z + lz as i32;
                                    let gv = IVec3::new(gx, gy, gz);
                                    let inner = lx > 0
                                        && lx + 1 < dx
                                        && ly > 0
                                        && ly + 1 < dy
                                        && lz > 0
                                        && lz + 1 < dz
                                        && (!is_terrain || (gy as f32 * cs) >= bedrock_y + 1e-4);
                                    if brush_full.contains(gv) {
                                        let (sv, cv) = if inner {
                                            (BRICK_FULL, BRICK_FULL)
                                        } else {
                                            cell_valid_bricks(
                                                gv, cs, bmin, bmax, is_terrain, bedrock_y,
                                            )
                                        };
                                        if brick_is_empty(&cv) {
                                            continue;
                                        }
                                        if brick_covers_all(&cv, &sv) {
                                            let prev = if cell == 3 {
                                                grid.bricks.remove(idx).unwrap_or(BRICK_EMPTY)
                                            } else {
                                                BRICK_EMPTY
                                            };
                                            let mut rem_bits = 0_u32;
                                            let mut new_bits = BRICK_EMPTY;
                                            for sy in 0..8 {
                                                let nb = sv[sy] & !prev[sy];
                                                new_bits[sy] = nb;
                                                rem_bits += nb.count_ones();
                                            }
                                            grid.cells[idx] = 1;
                                            grid.solid_count = grid.solid_count.saturating_sub(1);
                                            if rem_bits > 0 {
                                                erased_buf.extend_from_slice(&[gx, gy, gz]);
                                                self.last_erased_bricks
                                                    .push((i as u32, gv, new_bits));
                                                micro_removed += rem_bits;
                                                changed = true;
                                            }
                                        } else {
                                            // Bedrock straddles this cell: only carve `cv`.
                                            let entry = grid.bricks.get_or_insert_empty(idx);
                                            let (new_bits, newly) = brick_or_diff(entry, &cv);
                                            if newly > 0 {
                                                grid.cells[idx] = 3;
                                                erased_buf.extend_from_slice(&[gx, gy, gz]);
                                                self.last_erased_bricks
                                                    .push((i as u32, gv, new_bits));
                                                micro_removed += newly;
                                                changed = true;
                                            }
                                        }
                                    } else if let Some(bits) = brush_masks.get(&gv) {
                                        let (sv, cv) = if inner {
                                            (BRICK_FULL, BRICK_FULL)
                                        } else {
                                            cell_valid_bricks(
                                                gv, cs, bmin, bmax, is_terrain, bedrock_y,
                                            )
                                        };
                                        let mut eff = BRICK_EMPTY;
                                        for sy in 0..8 {
                                            eff[sy] = bits[sy] & cv[sy];
                                        }
                                        if brick_is_empty(&eff) {
                                            continue;
                                        }
                                        if cell == 0 {
                                            let newly = brick_popcount(&eff);
                                            if brick_covers_all(&eff, &sv) {
                                                grid.cells[idx] = 1;
                                                grid.solid_count =
                                                    grid.solid_count.saturating_sub(1);
                                            } else {
                                                grid.cells[idx] = 3;
                                                grid.bricks.insert(idx, eff);
                                            }
                                            erased_buf.extend_from_slice(&[gx, gy, gz]);
                                            self.last_erased_bricks.push((i as u32, gv, eff));
                                            micro_removed += newly;
                                            changed = true;
                                        } else {
                                            let entry = grid.bricks.get_or_insert_empty(idx);
                                            let (new_bits, newly) = brick_or_diff(entry, &eff);
                                            if newly == 0 {
                                                continue;
                                            }
                                            if brick_covers_all(entry, &sv) {
                                                grid.bricks.remove(idx);
                                                grid.cells[idx] = 1;
                                                grid.solid_count =
                                                    grid.solid_count.saturating_sub(1);
                                            }
                                            erased_buf.extend_from_slice(&[gx, gy, gz]);
                                            self.last_erased_bricks.push((i as u32, gv, new_bits));
                                            micro_removed += newly;
                                            changed = true;
                                        }
                                    }
                                } else {
                                    if cell != 0 {
                                        continue;
                                    }
                                    let (cmin, cmax) =
                                        grid.clipped_cell_bounds(bmin, bmax, cs, lx, ly, lz);
                                    if is_terrain && cmax.y <= bedrock_y + 1e-4 {
                                        continue;
                                    }
                                    if brush.intersects_aabb(cmin, cmax) {
                                        grid.cells[idx] = 1;
                                        grid.solid_count = grid.solid_count.saturating_sub(1);
                                        let gx = grid.origin.x + lx as i32;
                                        let gy = grid.origin.y + ly as i32;
                                        let gz = grid.origin.z + lz as i32;
                                        erased_buf.extend_from_slice(&[gx, gy, gz]);
                                        let gv = IVec3::new(gx, gy, gz);
                                        self.last_erased_bricks.push((i as u32, gv, BRICK_FULL));
                                        newly_carved_set.insert(gv);
                                        self.global_carved.insert(gv);
                                        micro_removed += 1;
                                        changed = true;
                                    }
                                }
                            }
                        }
                    }
                    if !erased_buf.is_empty() {
                        self.last_newly_erased.insert(i, erased_buf);
                    }
                    if micro_removed > 0 {
                        let scaled = if sub == 4 {
                            micro_removed.div_ceil(8)
                        } else {
                            micro_removed
                        };
                        self.last_newly_erased_micro[i] = scaled;
                    }
                }
            }
            if changed {
                *dirty_slot = true;
                dirty_any = true;
            }
        }

        if !dirty_any {
            self.finalize_newly_carved(&newly_carved_set);
            self.finalize_newly_refined(&mut refined_touched);
            return Vec::new();
        }

        // 3) Deterministic fixed-point inter-source structural support propagation:
        //    (a) Resolve carved terrain tiles (`min.y < -0.05`) in stable ascending `source_id`
        //        order so terrain overhangs detach before buildings above query them.
        let mut terrain_queue: Vec<usize> = (0..n_boxes)
            .filter(|&id| dirty_mask[id] && self.boxes[id].min.y < -0.05)
            .collect();
        while !terrain_queue.is_empty() {
            terrain_queue.sort_unstable();
            terrain_queue.dedup();
            let batch = std::mem::take(&mut terrain_queue);
            for id in batch {
                if self.resolve_box_structural_support(
                    id,
                    blast_origin,
                    &mut newly_carved_set,
                    &mut refined_touched,
                ) {
                    for &nb in &self.boxes[id].neighbors {
                        if self.boxes[nb].min.y < -0.05
                            && self.boxes[nb].active.is_some()
                            && !self.boxes[nb].completely_removed
                            && (self.boxes[nb].flags
                                & (DESTRUCT_ANCHORED | DESTRUCT_INDESTRUCTIBLE))
                                == 0
                        {
                            dirty_mask[nb] = true;
                            terrain_queue.push(nb);
                        }
                    }
                }
            }
        }

        //    (b) Resolve non-terrain active components via a joint cross-box groundedness BFS so
        //        interdependent overlapping/adjacent active boxes (e.g. L-shaped skyscrapers or
        //        multi-story stacks) resolve to a unique, order-independent fixed point with zero
        //        floating orphans from severed neighbor upper halves. Repeat whenever newly
        //        unsupported intact boxes stacked above (`supports`) are activated.
        // Exact Local Support Invariance fast-path: if a dirty non-terrain box is grounded at y<=0,
        // none of its newly erased cells touch any other active non-terrain neighbor, and every
        // surviving cell inside the box itself remains 6-connected to ground (zero detached cells),
        // then no other active neighbor's grounded path could have been broken -> skip expanding
        // the full multi-building component BFS!
        let cell_list_touches_box = |erased_slice: &[i32], o_min: Vec3, o_max: Vec3| -> bool {
            if erased_slice.is_empty() {
                return false;
            }
            let pad = cs + 0.08;
            erased_slice.chunks_exact(3).any(|c| {
                let cx0 = c[0] as f32 * cs;
                let cy0 = c[1] as f32 * cs;
                let cz0 = c[2] as f32 * cs;
                cx0 + pad >= o_min.x
                    && cx0 - 0.08 <= o_max.x
                    && cy0 + pad >= o_min.y
                    && cy0 - 0.08 <= o_max.y
                    && cz0 + pad >= o_min.z
                    && cz0 - 0.08 <= o_max.z
            })
        };
        let mut support_seeds: Vec<usize> = Vec::new();
        for (id, &is_dirty) in dirty_mask.iter().enumerate() {
            if !is_dirty {
                continue;
            }
            let b = &self.boxes[id];
            let erased_slice = self
                .last_newly_erased
                .get(&id)
                .map_or(&[][..], Vec::as_slice);
            if b.min.y < -0.05 {
                // Only wake buildings standing on this terrain tile whose footprint was actually touched!
                let touches_supported = b.supports.iter().any(|&up_id| {
                    let u = &self.boxes[up_id];
                    !u.completely_removed
                        && (u.flags & (DESTRUCT_ANCHORED | DESTRUCT_INDESTRUCTIBLE)) == 0
                        && cell_list_touches_box(erased_slice, u.min, u.max)
                });
                if touches_supported {
                    support_seeds.push(id);
                }
                continue;
            }
            if b.completely_removed
                || b.active.is_none()
                || (b.flags & (DESTRUCT_ANCHORED | DESTRUCT_INDESTRUCTIBLE)) != 0
            {
                continue;
            }
            let touches_active_nb = b.neighbors.iter().any(|&nb| {
                let o = &self.boxes[nb];
                o.min.y >= -0.05
                    && o.active.is_some()
                    && !o.completely_removed
                    && cell_list_touches_box(erased_slice, o.min, o.max)
            });
            let can_fast_check = !touches_active_nb
                && b.min.y <= self.ground_y + 0.06
                && b.supports.iter().all(|&up_id| {
                    self.boxes[up_id].completely_removed
                        || self.boxes[up_id].active.is_some()
                        || self.box_has_live_support_below(up_id)
                });
            if can_fast_check
                && self.verify_box_self_grounded(id, &mut newly_carved_set, &mut refined_touched)
            {
                continue;
            }
            support_seeds.push(id);
        }
        let mut in_comp = vec![false; n_boxes];
        let mut comp_vec: Vec<usize> = Vec::new();
        let mut expand: VecDeque<usize> = VecDeque::new();
        let mut next_seeds: Vec<usize> = Vec::new();
        loop {
            let mut activated: Vec<usize> = Vec::new();
            for &id in &support_seeds {
                let above: Vec<usize> = self.boxes[id].supports.clone();
                for up_id in above {
                    if !self.boxes[up_id].completely_removed
                        && self.boxes[up_id].active.is_none()
                        && (self.boxes[up_id].flags & (DESTRUCT_ANCHORED | DESTRUCT_INDESTRUCTIBLE))
                            == 0
                        && !self.box_has_live_support_below(up_id)
                    {
                        self.activate_box(up_id);
                        dirty_mask[up_id] = true;
                        activated.push(up_id);
                    }
                }
            }
            support_seeds.extend(activated);

            comp_vec.clear();
            expand.clear();
            for &id in &support_seeds {
                let b = &self.boxes[id];
                if b.min.y >= -0.05
                    && !b.completely_removed
                    && b.active.is_some()
                    && (b.flags & (DESTRUCT_ANCHORED | DESTRUCT_INDESTRUCTIBLE)) == 0
                    && !in_comp[id]
                {
                    in_comp[id] = true;
                    comp_vec.push(id);
                    expand.push_back(id);
                } else if b.min.y < -0.05 {
                    let erased_slice = self
                        .last_newly_erased
                        .get(&id)
                        .map_or(&[][..], Vec::as_slice);
                    for &up_id in &b.supports {
                        let ub = &self.boxes[up_id];
                        if ub.min.y >= -0.05
                            && !ub.completely_removed
                            && ub.active.is_some()
                            && (ub.flags & (DESTRUCT_ANCHORED | DESTRUCT_INDESTRUCTIBLE)) == 0
                            && !in_comp[up_id]
                            && cell_list_touches_box(erased_slice, ub.min, ub.max)
                        {
                            in_comp[up_id] = true;
                            comp_vec.push(up_id);
                            expand.push_back(up_id);
                        }
                    }
                }
            }
            while let Some(id) = expand.pop_front() {
                for &nb in &self.boxes[id].neighbors {
                    let b = &self.boxes[nb];
                    if b.min.y >= -0.05
                        && !b.completely_removed
                        && b.active.is_some()
                        && (b.flags & (DESTRUCT_ANCHORED | DESTRUCT_INDESTRUCTIBLE)) == 0
                        && !in_comp[nb]
                    {
                        in_comp[nb] = true;
                        comp_vec.push(nb);
                        expand.push_back(nb);
                    }
                }
            }
            comp_vec.sort_unstable();

            if !comp_vec.is_empty() {
                let detached_ids = self.resolve_active_component_structural_support(
                    &comp_vec,
                    &in_comp,
                    blast_origin,
                    &mut newly_carved_set,
                    &mut refined_touched,
                );
                for id in detached_ids {
                    dirty_mask[id] = true;
                }
            }

            next_seeds.clear();
            for &id in &comp_vec {
                in_comp[id] = false;
                let above: Vec<usize> = self.boxes[id].supports.clone();
                for up_id in above {
                    if !self.boxes[up_id].completely_removed
                        && self.boxes[up_id].active.is_none()
                        && (self.boxes[up_id].flags & (DESTRUCT_ANCHORED | DESTRUCT_INDESTRUCTIBLE))
                            == 0
                        && !self.box_has_live_support_below(up_id)
                    {
                        self.activate_box(up_id);
                        dirty_mask[up_id] = true;
                        next_seeds.push(up_id);
                    }
                }
            }
            if next_seeds.is_empty() {
                break;
            }
            next_seeds.sort_unstable();
            next_seeds.dedup();
            std::mem::swap(&mut support_seeds, &mut next_seeds);
        }

        // Also mark adjacent seam neighbors of dirty boxes whose shared boundary actually borders a
        // newly erased cell (including untouched neighbor boxes such as an adjacent terrain tile).
        let mut seam_mask = vec![false; n_boxes];
        let mut untouched_mask = vec![false; n_boxes];
        for (id, &is_dirty) in dirty_mask.iter().enumerate() {
            if !is_dirty {
                continue;
            }
            let erased_slice = self
                .last_newly_erased
                .get(&id)
                .map_or(&[][..], Vec::as_slice);
            if erased_slice.is_empty() {
                continue;
            }
            let seam_pad = cs + 0.08;
            for &nb in &self.boxes[id].neighbors {
                if self.boxes[nb].completely_removed || dirty_mask[nb] || seam_mask[nb] {
                    continue;
                }
                let omin = self.boxes[nb].min;
                let omax = self.boxes[nb].max;
                let touches_seam = erased_slice.chunks_exact(3).any(|c| {
                    let cx0 = c[0] as f32 * cs;
                    let cy0 = c[1] as f32 * cs;
                    let cz0 = c[2] as f32 * cs;
                    cx0 + seam_pad >= omin.x
                        && cx0 - 0.08 <= omax.x
                        && cy0 + seam_pad >= omin.y
                        && cy0 - 0.08 <= omax.y
                        && cz0 + seam_pad >= omin.z
                        && cz0 - 0.08 <= omax.z
                });
                if touches_seam {
                    seam_mask[nb] = true;
                    if self.boxes[nb].active.is_none() {
                        untouched_mask[nb] = true;
                    }
                }
            }
        }
        for (nb, &want) in untouched_mask.iter().enumerate() {
            if want && self.boxes[nb].active.is_none() && !self.boxes[nb].completely_removed {
                self.activate_box(nb);
            }
        }

        // 4) Rebuild greedy residual AABBs ONLY for boxes that lost solid material (cut meshes are
        //    generated on-demand by `cut_mesh_vertices` so zero stale mesh memory accumulates!).
        let mut out = Vec::new();
        for id in 0..n_boxes {
            if dirty_mask[id] {
                self.rebuild_residual_aabbs(id);
            }
            if dirty_mask[id] || seam_mask[id] {
                out.push(id as u32);
            }
        }

        self.finalize_newly_carved(&newly_carved_set);
        self.finalize_newly_refined(&mut refined_touched);
        out
    }

    fn finalize_newly_carved(&mut self, set: &BitCellSet) {
        set.push_sorted_coords(&mut self.last_newly_carved);
    }

    #[inline(never)]
    fn finalize_newly_refined(&mut self, touched: &mut Vec<IVec3>) {
        if touched.is_empty() {
            return;
        }
        touched.sort_unstable_by_key(|g| (g.y, g.z, g.x));
        touched.dedup();
        self.last_newly_refined.reserve(touched.len() * 19);
        for &g in touched.iter() {
            self.last_newly_refined.extend_from_slice(&[g.x, g.y, g.z]);
            if let Some(brick) = self.global_refined.get(&g) {
                for &lane in brick {
                    self.last_newly_refined.push((lane as u32) as i32);
                    self.last_newly_refined.push(((lane >> 32) as u32) as i32);
                }
            } else {
                self.last_newly_refined.extend_from_slice(&[-1_i32; 16]);
            }
        }
    }

    /// True if registered box `id` has at least one live solid cell directly beneath its footprint
    /// (from ground, bedrock, anchored box, intact supporting box, or solid cells of an active supporter).
    #[allow(clippy::cast_precision_loss)]
    fn box_has_live_support_below(&self, id: usize) -> bool {
        let b = &self.boxes[id];
        if (b.flags & DESTRUCT_ANCHORED) != 0 || b.min.y <= self.ground_y + 0.06 {
            return true;
        }
        for &sup in &b.supported_by {
            let s = &self.boxes[sup];
            if s.completely_removed {
                continue;
            }
            if s.active.is_none() {
                if self.is_box_transitively_grounded(sup, Some(id), &mut HashSet::new()) {
                    return true;
                }
                continue;
            }
            // Active supporter: O(1) clamped slice over cells touching `b`'s bottom footprint.
            if let Some(grid) = &s.active {
                let [dx, dy, dz] = grid.dims;
                let lo =
                    self.world_to_cell(Vec3::new(b.min.x - 0.02, b.min.y - 0.14, b.min.z - 0.02));
                let hi =
                    self.world_to_cell(Vec3::new(b.max.x + 0.02, b.min.y + 0.14, b.max.z + 0.02));
                #[allow(clippy::cast_possible_wrap)]
                let x0 = (lo.x - grid.origin.x).clamp(0, dx as i32);
                #[allow(clippy::cast_possible_wrap)]
                let x1 = (hi.x - grid.origin.x).clamp(-1, dx as i32 - 1);
                #[allow(clippy::cast_possible_wrap)]
                let y0 = (lo.y - grid.origin.y).clamp(0, dy as i32);
                #[allow(clippy::cast_possible_wrap)]
                let y1 = (hi.y - grid.origin.y).clamp(-1, dy as i32 - 1);
                #[allow(clippy::cast_possible_wrap)]
                let z0 = (lo.z - grid.origin.z).clamp(0, dz as i32);
                #[allow(clippy::cast_possible_wrap)]
                let z1 = (hi.z - grid.origin.z).clamp(-1, dz as i32 - 1);
                if x0 <= x1 && y0 <= y1 && z0 <= z1 {
                    #[allow(clippy::cast_sign_loss)]
                    for ly in (y0 as usize)..=(y1 as usize) {
                        for lz in (z0 as usize)..=(z1 as usize) {
                            for lx in (x0 as usize)..=(x1 as usize) {
                                let Some((cmin, cmax)) = grid.tight_cell_bounds(
                                    s.min,
                                    s.max,
                                    self.cell_size,
                                    lx,
                                    ly,
                                    lz,
                                ) else {
                                    continue;
                                };
                                if cmax.y >= b.min.y - 0.12
                                    && cmin.y <= b.min.y + 0.12
                                    && cmax.x > b.min.x + 1e-4
                                    && cmin.x < b.max.x - 1e-4
                                    && cmax.z > b.min.z + 1e-4
                                    && cmin.z < b.max.z - 1e-4
                                {
                                    return true;
                                }
                            }
                        }
                    }
                }
            }
        }
        false
    }

    fn is_box_transitively_grounded(
        &self,
        id: usize,
        exclude: Option<usize>,
        visited: &mut HashSet<usize>,
    ) -> bool {
        if exclude == Some(id) || !visited.insert(id) {
            return false;
        }
        self.is_box_transitively_grounded_inner(id, &[], exclude, visited)
    }

    fn is_box_transitively_grounded_excluding(
        &self,
        id: usize,
        excluded_mask: &[bool],
        visited: &mut HashSet<usize>,
    ) -> bool {
        if excluded_mask.get(id).copied().unwrap_or(false) || !visited.insert(id) {
            return false;
        }
        self.is_box_transitively_grounded_inner(id, excluded_mask, None, visited)
    }

    fn is_box_transitively_grounded_inner(
        &self,
        id: usize,
        excluded_mask: &[bool],
        exclude_one: Option<usize>,
        visited: &mut HashSet<usize>,
    ) -> bool {
        let b = &self.boxes[id];
        if b.completely_removed {
            return false;
        }
        if (b.flags & DESTRUCT_ANCHORED) != 0 {
            return true;
        }
        if b.min.y <= self.ground_y + 0.06 {
            // If `id` was already carved, verify it still has at least one live grounded cell.
            if let Some(grid) = &b.active {
                let [dx, dy, dz] = grid.dims;
                let is_terrain = b.min.y < -0.05;
                for ly in 0..dy {
                    for lz in 0..dz {
                        for lx in 0..dx {
                            let val = grid.cells[grid.idx(lx, ly, lz)];
                            if val == 1 {
                                continue;
                            }
                            let Some((cmin, _)) =
                                grid.tight_cell_bounds(b.min, b.max, self.cell_size, lx, ly, lz)
                            else {
                                continue;
                            };
                            if val == 2
                                || (is_terrain && cmin.y <= self.bedrock_y + 0.08)
                                || (!is_terrain && cmin.y <= self.ground_y + 0.06)
                            {
                                return true;
                            }
                        }
                    }
                }
                return false;
            }
            return true;
        }
        for &sup in &b.supported_by {
            if exclude_one != Some(sup)
                && !excluded_mask.get(sup).copied().unwrap_or(false)
                && visited.insert(sup)
                && self.is_box_transitively_grounded_inner(sup, excluded_mask, exclude_one, visited)
            {
                return true;
            }
        }
        false
    }

    /// Check if cell `(cmin..cmax)` of box `id` touches a solid supported face of any grounded neighbor box.
    /// Uses O(1) clamped `world_to_cell` lookup so 25,000+ voxel towers resolve in linear time.
    fn cell_supported_by_grounded_neighbors(
        &self,
        grounded_neighbors: &[usize],
        cmin: Vec3,
        cmax: Vec3,
    ) -> bool {
        let eps = 0.08_f32;
        let qmin = cmin - Vec3::splat(eps);
        let qmax = cmax + Vec3::splat(eps);
        for &nb in grounded_neighbors {
            let other = &self.boxes[nb];
            if !Self::box_intersects_aabb(qmin, qmax, other.min, other.max) {
                continue;
            }
            let Some(ogrid) = &other.active else {
                return true; // intact grounded neighbor supports this cell
            };
            let [odx, ody, odz] = ogrid.dims;
            let lo = self.world_to_cell(qmin);
            let hi = self.world_to_cell(qmax);
            #[allow(clippy::cast_possible_wrap)]
            let x0 = (lo.x - ogrid.origin.x).clamp(0, odx as i32);
            #[allow(clippy::cast_possible_wrap)]
            let x1 = (hi.x - ogrid.origin.x).clamp(-1, odx as i32 - 1);
            #[allow(clippy::cast_possible_wrap)]
            let y0 = (lo.y - ogrid.origin.y).clamp(0, ody as i32);
            #[allow(clippy::cast_possible_wrap)]
            let y1 = (hi.y - ogrid.origin.y).clamp(-1, ody as i32 - 1);
            #[allow(clippy::cast_possible_wrap)]
            let z0 = (lo.z - ogrid.origin.z).clamp(0, odz as i32);
            #[allow(clippy::cast_possible_wrap)]
            let z1 = (hi.z - ogrid.origin.z).clamp(-1, odz as i32 - 1);
            if x0 > x1 || y0 > y1 || z0 > z1 {
                continue;
            }
            #[allow(clippy::cast_sign_loss)]
            for ly in (y0 as usize)..=(y1 as usize) {
                for lz in (z0 as usize)..=(z1 as usize) {
                    for lx in (x0 as usize)..=(x1 as usize) {
                        let Some((omin, omax)) = ogrid.tight_cell_bounds(
                            other.min,
                            other.max,
                            self.cell_size,
                            lx,
                            ly,
                            lz,
                        ) else {
                            continue;
                        };
                        // Gravity acts downward: a neighbor cell strictly above `cmin` cannot suspend `id` in tension.
                        if omin.y <= cmin.y + 0.08
                            && Self::box_intersects_aabb(qmin, qmax, omin, omax)
                        {
                            return true;
                        }
                    }
                }
            }
        }
        false
    }

    /// Seed grounded microvoxels inside a partial (`cells[idx] == 3`) cell from ground/bedrock and
    /// externally grounded neighbors, then flood-fill within the `8x8x8` solid brick.
    #[inline(never)]
    fn seed_partial_cell_support(
        &self,
        id: usize,
        lx: usize,
        ly: usize,
        lz: usize,
        solid: &[u64; 8],
        grounded_neighbors: &[usize],
    ) -> [u64; 8] {
        let b = &self.boxes[id];
        let Some(grid) = b.active.as_ref() else {
            return BRICK_EMPTY;
        };
        let cs = self.cell_size;
        let fine = cs * 0.125;
        let is_terrain = b.min.y < -0.05;
        let g = IVec3::new(
            grid.origin.x + lx as i32,
            grid.origin.y + ly as i32,
            grid.origin.z + lz as i32,
        );
        let by = g.y as f32 * cs;
        let mut seed = BRICK_EMPTY;
        for sy in 0..8 {
            if solid[sy] == 0 {
                continue;
            }
            let my0 = (by + sy as f32 * fine).max(b.min.y);
            let my1 = (by + (sy + 1) as f32 * fine).min(b.max.y);
            if (is_terrain && (my1 <= self.bedrock_y + 1e-4 || my0 <= self.bedrock_y + 0.08))
                || (!is_terrain && my0 <= self.ground_y + 0.06)
            {
                seed[sy] |= solid[sy];
            }
        }
        if !grounded_neighbors.is_empty()
            && let Some((smin, smax)) = brick_solid_bounds(g, cs, b.min, b.max, solid)
        {
            let eps = 0.08_f32;
            let qmin = smin - Vec3::splat(eps);
            let qmax = smax + Vec3::splat(eps);
            for &nb in grounded_neighbors {
                let other = &self.boxes[nb];
                if !Self::box_intersects_aabb(qmin, qmax, other.min, other.max) {
                    continue;
                }
                if let Some(ogrid) = &other.active {
                    let [odx, ody, odz] = ogrid.dims;
                    let lo = self.world_to_cell(qmin);
                    let hi = self.world_to_cell(qmax);
                    let x0 = (lo.x - ogrid.origin.x).clamp(0, odx as i32);
                    let x1 = (hi.x - ogrid.origin.x).clamp(-1, odx as i32 - 1);
                    let y0 = (lo.y - ogrid.origin.y).clamp(0, ody as i32);
                    let y1 = (hi.y - ogrid.origin.y).clamp(-1, ody as i32 - 1);
                    let z0 = (lo.z - ogrid.origin.z).clamp(0, odz as i32);
                    let z1 = (hi.z - ogrid.origin.z).clamp(-1, odz as i32 - 1);
                    if x0 <= x1 && y0 <= y1 && z0 <= z1 {
                        for oly in (y0 as usize)..=(y1 as usize) {
                            for olz in (z0 as usize)..=(z1 as usize) {
                                for olx in (x0 as usize)..=(x1 as usize) {
                                    let Some((omin, omax)) = ogrid
                                        .tight_cell_bounds(other.min, other.max, cs, olx, oly, olz)
                                    else {
                                        continue;
                                    };
                                    if !Self::box_intersects_aabb(qmin, qmax, omin, omax) {
                                        continue;
                                    }
                                    let mask = aabb_to_brick_mask(
                                        g,
                                        cs,
                                        omin - Vec3::splat(eps),
                                        omax + Vec3::splat(eps),
                                    );
                                    for sy in 0..8 {
                                        let my0 = (by + sy as f32 * fine).max(b.min.y);
                                        if omin.y <= my0 + eps {
                                            seed[sy] |= solid[sy] & mask[sy];
                                        }
                                    }
                                }
                            }
                        }
                    }
                } else {
                    let mask = aabb_to_brick_mask(
                        g,
                        cs,
                        other.min - Vec3::splat(eps),
                        other.max + Vec3::splat(eps),
                    );
                    for sy in 0..8 {
                        let my0 = (by + sy as f32 * fine).max(b.min.y);
                        if other.min.y <= my0 + eps {
                            seed[sy] |= solid[sy] & mask[sy];
                        }
                    }
                }
            }
        }
        if !brick_is_empty(&seed) {
            brick_flood_fill(solid, &mut seed);
        }
        seed
    }

    /// Strip disconnected floating microvoxel specks from partially supported state-`3` cells so
    /// zero ungrounded fine slivers remain after support BFS.
    #[inline(never)]
    fn strip_floating_microvoxels_for_box(
        &mut self,
        id: usize,
        state: &[u8],
        partial_reached: &SparseBricks,
        newly_carved_set: &mut BitCellSet,
        refined_touched: &mut Vec<IVec3>,
    ) -> bool {
        if self.refinement <= 1 {
            return false;
        }
        let bmin = self.boxes[id].min;
        let bmax = self.boxes[id].max;
        let cs = self.cell_size;
        let Some(grid) = self.boxes[id].active.as_ref() else {
            return false;
        };
        if grid.bricks.is_empty() {
            return false;
        }
        let [dx, _, dz] = grid.dims;
        let origin = grid.origin;
        let mut strips: Vec<(usize, IVec3, [u64; 8], u32)> = Vec::new();
        for &(idx_u32, _) in &grid.bricks.entries {
            let idx = idx_u32 as usize;
            if grid.cells[idx] != 3 || state[idx] != 2 {
                continue;
            }
            let lx = idx % dx;
            let rem = idx / dx;
            let lz = rem % dz;
            let ly = rem / dz;
            let solid = grid.solid_brick_at(bmin, bmax, cs, idx, lx, ly, lz);
            let reached = partial_reached.get(idx).copied().unwrap_or(BRICK_EMPTY);
            let mut floating = BRICK_EMPTY;
            for sy in 0..8 {
                floating[sy] = solid[sy] & !reached[sy];
            }
            let pop = brick_popcount(&floating);
            if pop > 0 {
                let g = IVec3::new(
                    origin.x + lx as i32,
                    origin.y + ly as i32,
                    origin.z + lz as i32,
                );
                strips.push((idx, g, floating, pop));
            }
        }
        if strips.is_empty() {
            return false;
        }
        for i in 1..strips.len() {
            let mut j = i;
            while j > 0 && strips[j - 1].0 > strips[j].0 {
                strips.swap(j - 1, j);
                j -= 1;
            }
        }
        for (idx, g, floating, pop) in strips {
            if let Some(grid) = &mut self.boxes[id].active {
                let entry = grid.bricks.get_or_insert_empty(idx);
                let _ = brick_or_changed(entry, &floating);
                let (sv, _) = cell_valid_bricks(g, cs, bmin, bmax, false, f32::NEG_INFINITY);
                if brick_covers_all(entry, &sv) {
                    grid.bricks.remove(idx);
                    grid.cells[idx] = 1;
                    grid.solid_count = grid.solid_count.saturating_sub(1);
                }
            }
            let erased_entry = self.last_newly_erased.entry(id).or_default();
            if !erased_entry.chunks_exact(3).any(|c| c == [g.x, g.y, g.z]) {
                erased_entry.extend_from_slice(&[g.x, g.y, g.z]);
            }
            let scaled = self.scale_micro_units(pop);
            self.last_newly_erased_micro[id] += scaled;
            self.mark_global_bits(g, &floating, newly_carved_set, refined_touched);
        }
        true
    }

    /// Verify that every surviving solid cell of a ground-resting box `id` is 6-connected to
    /// `y <= ground_y` purely within `id` itself (stripping any disconnected intra-cell microvoxel
    /// slivers if `refinement > 1`). Returns `true` iff zero coarse cells are unsupported.
    #[inline(never)]
    fn verify_box_self_grounded(
        &mut self,
        id: usize,
        newly_carved_set: &mut BitCellSet,
        refined_touched: &mut Vec<IVec3>,
    ) -> bool {
        let bmin = self.boxes[id].min;
        let bmax = self.boxes[id].max;
        let cs = self.cell_size;
        let Some(grid) = self.boxes[id].active.as_ref() else {
            return true;
        };
        if grid.solid_count == 0 {
            self.boxes[id].completely_removed = true;
            return true;
        }
        let [dx, dy, dz] = grid.dims;
        let total = dx * dy * dz;
        let has_partials = self.refinement > 1 && !grid.bricks.is_empty();
        let mut state = vec![0_u8; total];
        let mut partial_reached = SparseBricks::default();
        let mut queue: VecDeque<usize> = VecDeque::new();
        let mut solid_cells = 0_u32;
        for ly in 0..dy {
            let cy0 = ((grid.origin.y + ly as i32) as f32 * cs).max(bmin.y);
            let layer_grounded = cy0 <= self.ground_y + 0.06;
            for lz in 0..dz {
                for lx in 0..dx {
                    let idx = (ly * dz + lz) * dx + lx;
                    let cell_val = grid.cells[idx];
                    if cell_val == 1 {
                        continue;
                    }
                    solid_cells += 1;
                    if cell_val == 3 {
                        if layer_grounded {
                            let solid = grid.solid_brick_at(bmin, bmax, cs, idx, lx, ly, lz);
                            let seed = self.seed_partial_cell_support(id, lx, ly, lz, &solid, &[]);
                            if !brick_is_empty(&seed) {
                                if seed == solid {
                                    state[idx] = 4;
                                } else {
                                    partial_reached.insert(idx, seed);
                                    state[idx] = 2;
                                }
                                queue.push_back(idx);
                                continue;
                            }
                        }
                        state[idx] = 1;
                    } else if cell_val == 2 || layer_grounded {
                        state[idx] = 2;
                        queue.push_back(idx);
                    } else {
                        state[idx] = 1;
                    }
                }
            }
        }
        let mut reached_cells = queue.len() as u32;
        let mut pushed = [0_usize; 6];
        if has_partials {
            while let Some(cur) = queue.pop_front() {
                let n_p = propagate_intra_box_cell(
                    grid,
                    bmin,
                    bmax,
                    cs,
                    cur,
                    &mut state,
                    &mut partial_reached,
                    &mut pushed,
                );
                for &nidx in &pushed[..n_p] {
                    queue.push_back(nidx);
                }
            }
            if state.contains(&1) {
                return false;
            }
        } else {
            while let Some(cur) = queue.pop_front() {
                let n_p = propagate_coarse_cell([dx, dy, dz], cur, &mut state, &mut pushed);
                reached_cells += n_p as u32;
                for &nidx in &pushed[..n_p] {
                    queue.push_back(nidx);
                }
            }
            if reached_cells < solid_cells {
                return false;
            }
        }
        if has_partials {
            let _ = self.strip_floating_microvoxels_for_box(
                id,
                &state,
                &partial_reached,
                newly_carved_set,
                refined_touched,
            );
        }
        true
    }

    /// Run local BFS inside active box `id` to detach any unsupported connected solid
    /// components (including standalone floating slabs!) into [`DestructionCluster`]s.
    #[allow(
        clippy::cast_possible_truncation,
        clippy::cast_precision_loss,
        clippy::too_many_lines
    )]
    #[inline(never)]
    fn resolve_box_structural_support(
        &mut self,
        id: usize,
        blast_origin: Vec3,
        newly_carved_set: &mut BitCellSet,
        refined_touched: &mut Vec<IVec3>,
    ) -> bool {
        if self.boxes[id].completely_removed {
            return false;
        }
        let bmin = self.boxes[id].min;
        let bmax = self.boxes[id].max;
        let flags = self.boxes[id].flags;
        let Some(grid) = self.boxes[id].active.as_ref() else {
            return false;
        };
        if grid.solid_count == 0 {
            self.boxes[id].completely_removed = true;
            return false;
        }
        if (flags & DESTRUCT_ANCHORED) != 0 || (flags & DESTRUCT_INDESTRUCTIBLE) != 0 {
            return false;
        }

        let [dx, dy, dz] = grid.dims;
        let total = dx * dy * dz;
        let cs = self.cell_size;
        let is_terrain = bmin.y < -0.05;
        let has_partials = self.refinement > 1 && !grid.bricks.is_empty();

        // Pre-compute independently grounded neighbors once (O(deg)) instead of per-voxel.
        // Exclude any box supported ON TOP of `id` (`self.boxes[id].supports`) and exclude `id`
        // from the transitive ground search so a roof cap sitting on a tower can NEVER hold up
        // the severed upper half of that tower via circular grounding!
        let grounded_neighbors: Vec<usize> = self.boxes[id]
            .neighbors
            .iter()
            .copied()
            .filter(|&nb| {
                !self.boxes[nb].completely_removed
                    && !self.boxes[id].supports.contains(&nb)
                    && self.boxes[nb].min.y < bmax.y - 0.05
                    && self.is_box_transitively_grounded(nb, Some(id), &mut HashSet::new())
            })
            .collect();

        // Pre-seed anchored/supported solid cells.
        let mut state = vec![0_u8; total]; // 0=erased, 1=solid unvisited, 2=supported, 3=detached
        let mut partial_reached = SparseBricks::default();
        let mut queue: VecDeque<usize> = VecDeque::new();
        for ly in 0..dy {
            for lz in 0..dz {
                for lx in 0..dx {
                    let idx = (ly * dz + lz) * dx + lx;
                    let cell_val = grid.cells[idx];
                    if cell_val == 1 {
                        continue;
                    }
                    if cell_val == 3 {
                        let solid = grid.solid_brick_at(bmin, bmax, cs, idx, lx, ly, lz);
                        let seed = self.seed_partial_cell_support(
                            id,
                            lx,
                            ly,
                            lz,
                            &solid,
                            &grounded_neighbors,
                        );
                        if brick_is_empty(&seed) {
                            state[idx] = 1;
                        } else {
                            if seed == solid {
                                state[idx] = 4;
                            } else {
                                partial_reached.insert(idx, seed);
                                state[idx] = 2;
                            }
                            queue.push_back(idx);
                        }
                        continue;
                    }
                    let (cmin, cmax) = grid.clipped_cell_bounds(bmin, bmax, cs, lx, ly, lz);
                    let grounded = cell_val == 2
                        || (is_terrain && cmin.y <= self.bedrock_y + 0.08)
                        || (!is_terrain && cmin.y <= self.ground_y + 0.06);
                    let supported = grounded
                        || (!grounded_neighbors.is_empty()
                            && self.cell_supported_by_grounded_neighbors(
                                &grounded_neighbors,
                                cmin,
                                cmax,
                            ));
                    if supported {
                        state[idx] = 2;
                        queue.push_back(idx);
                    } else {
                        state[idx] = 1;
                    }
                }
            }
        }

        // Flood-fill support within this box.
        let mut pushed = [0_usize; 6];
        while let Some(cur) = queue.pop_front() {
            let n_p = if has_partials {
                propagate_intra_box_cell(
                    grid,
                    bmin,
                    bmax,
                    cs,
                    cur,
                    &mut state,
                    &mut partial_reached,
                    &mut pushed,
                )
            } else {
                propagate_coarse_cell([dx, dy, dz], cur, &mut state, &mut pushed)
            };
            for &nidx in &pushed[..n_p] {
                queue.push_back(nidx);
            }
        }

        let stripped = if has_partials {
            self.strip_floating_microvoxels_for_box(
                id,
                &state,
                &partial_reached,
                newly_carved_set,
                refined_touched,
            )
        } else {
            false
        };
        let detached = self.detach_unsupported_components_for_box(
            id,
            &mut state,
            blast_origin,
            newly_carved_set,
            refined_touched,
        );
        stripped || detached
    }

    /// Joint order-independent groundedness BFS across an active non-terrain component.
    /// Support propagates between active neighbors ONLY from cells already proven reachable from
    /// true ground, bedrock, or an externally grounded intact/anchored/terrain neighbor, so
    /// severed upper halves of adjacent boxes can never mutually or transiently prop each other up.
    #[inline(never)]
    fn resolve_active_component_structural_support(
        &mut self,
        comp_vec: &[usize],
        in_comp: &[bool],
        blast_origin: Vec3,
        newly_carved_set: &mut BitCellSet,
        refined_touched: &mut Vec<IVec3>,
    ) -> Vec<usize> {
        let n_comp = comp_vec.len();
        let mut id_to_ci = vec![u32::MAX; self.boxes.len()];
        for (ci, &id) in comp_vec.iter().enumerate() {
            id_to_ci[id] = ci as u32;
        }

        let cs = self.cell_size;
        let eps = 0.08_f32;
        let mut states: Vec<Vec<u8>> = Vec::with_capacity(n_comp);
        let mut partial_reached: Vec<SparseBricks> = vec![SparseBricks::default(); n_comp];
        let mut queue: VecDeque<(usize, usize)> = VecDeque::new();
        let mut comp_neighbors: Vec<Vec<usize>> = vec![Vec::new(); n_comp];
        let mut any_partials = false;

        for (ci, &id) in comp_vec.iter().enumerate() {
            let b = &self.boxes[id];
            let bmin = b.min;
            let bmax = b.max;
            let Some(grid) = b.active.as_ref() else {
                states.push(Vec::new());
                continue;
            };
            if grid.solid_count == 0 {
                states.push(Vec::new());
                continue;
            }
            if self.refinement > 1 && !grid.bricks.is_empty() {
                any_partials = true;
            }

            for &nb in &b.neighbors {
                let cj_u32 = id_to_ci[nb];
                if cj_u32 != u32::MAX {
                    // Gravity acts downward: `id` may propagate support to `nb` unless `nb`
                    // sits underneath `id` (`nb.supports.contains(&id)`).
                    if !self.boxes[nb].supports.contains(&id)
                        && bmin.y < self.boxes[nb].max.y - 0.05
                    {
                        comp_neighbors[ci].push(cj_u32 as usize);
                    }
                }
            }

            let ext_grounded: Vec<usize> = b
                .neighbors
                .iter()
                .copied()
                .filter(|&nb| {
                    !in_comp[nb]
                        && !self.boxes[nb].completely_removed
                        && !b.supports.contains(&nb)
                        && self.boxes[nb].min.y < bmax.y - 0.05
                        && self.is_box_transitively_grounded_excluding(
                            nb,
                            in_comp,
                            &mut HashSet::new(),
                        )
                })
                .collect();

            let mut ext_min = Vec3::splat(f32::INFINITY);
            let mut ext_max = Vec3::splat(f32::NEG_INFINITY);
            for &nb in &ext_grounded {
                ext_min = ext_min.min(self.boxes[nb].min);
                ext_max = ext_max.max(self.boxes[nb].max);
            }
            let ext_pad = Vec3::splat(eps);

            let [dx, dy, dz] = grid.dims;
            let total = dx * dy * dz;
            let mut st = vec![0_u8; total];
            for ly in 0..dy {
                for lz in 0..dz {
                    for lx in 0..dx {
                        let idx = (ly * dz + lz) * dx + lx;
                        let cell_val = grid.cells[idx];
                        if cell_val == 1 {
                            continue;
                        }
                        if cell_val == 3 {
                            let (cmin, cmax) = grid.clipped_cell_bounds(bmin, bmax, cs, lx, ly, lz);
                            let hit_ext = !ext_grounded.is_empty()
                                && Self::box_intersects_aabb(
                                    cmin - ext_pad,
                                    cmax + ext_pad,
                                    ext_min,
                                    ext_max,
                                );
                            let gnd_layer = cmin.y <= self.ground_y + 0.06;
                            if !gnd_layer && !hit_ext {
                                st[idx] = 1;
                                continue;
                            }
                            let solid = grid.solid_brick_at(bmin, bmax, cs, idx, lx, ly, lz);
                            let nb_slice = if hit_ext { &ext_grounded[..] } else { &[] };
                            let seed =
                                self.seed_partial_cell_support(id, lx, ly, lz, &solid, nb_slice);
                            if brick_is_empty(&seed) {
                                st[idx] = 1;
                            } else {
                                if seed == solid {
                                    st[idx] = 4;
                                } else {
                                    partial_reached[ci].insert(idx, seed);
                                    st[idx] = 2;
                                }
                                queue.push_back((ci, idx));
                            }
                            continue;
                        }
                        let (cmin, cmax) = grid.clipped_cell_bounds(bmin, bmax, cs, lx, ly, lz);
                        let grounded = cell_val == 2 || cmin.y <= self.ground_y + 0.06;
                        let supported = grounded
                            || (!ext_grounded.is_empty()
                                && Self::box_intersects_aabb(
                                    cmin - ext_pad,
                                    cmax + ext_pad,
                                    ext_min,
                                    ext_max,
                                )
                                && self.cell_supported_by_grounded_neighbors(
                                    &ext_grounded,
                                    cmin,
                                    cmax,
                                ));
                        if supported {
                            st[idx] = 2;
                            queue.push_back((ci, idx));
                        } else {
                            st[idx] = 1;
                        }
                    }
                }
            }
            states.push(st);
        }

        // Phase 1: Fast intra-box 6-connected propagation inside each box first (ZERO cross-box
        // checks while cells reach ground within their own box!).
        let mut pushed = [0_usize; 6];
        while let Some((ci, cur)) = queue.pop_front() {
            let id = comp_vec[ci];
            let b = &self.boxes[id];
            let Some(grid) = b.active.as_ref() else {
                continue;
            };
            let n_p = if any_partials && !grid.bricks.is_empty() {
                propagate_intra_box_cell(
                    grid,
                    b.min,
                    b.max,
                    cs,
                    cur,
                    &mut states[ci],
                    &mut partial_reached[ci],
                    &mut pushed,
                )
            } else {
                propagate_coarse_cell(grid.dims, cur, &mut states[ci], &mut pushed)
            };
            for &nidx in &pushed[..n_p] {
                queue.push_back((ci, nidx));
            }
        }

        // Compute which boxes STILL have unreached coarse cells or partially reached bricks.
        // If ZERO boxes need cross-box support (the 99% common case!), skip Phase 2 completely!
        let mut needs_cross = vec![false; n_comp];
        let mut target_bounds: Vec<(Vec3, Vec3)> =
            vec![(Vec3::splat(f32::INFINITY), Vec3::splat(f32::NEG_INFINITY)); n_comp];
        let mut any_needs_cross = false;
        for (ci, &id) in comp_vec.iter().enumerate() {
            let b = &self.boxes[id];
            let Some(grid) = b.active.as_ref() else {
                continue;
            };
            if states[ci].is_empty() {
                continue;
            }
            let [dx, _dy, dz] = grid.dims;
            let mut tmin = Vec3::splat(f32::INFINITY);
            let mut tmax = Vec3::splat(f32::NEG_INFINITY);
            let mut need = false;
            for (idx, &s) in states[ci].iter().enumerate() {
                if s == 1 {
                    let lx = idx % dx;
                    let rem = idx / dx;
                    let lz = rem % dz;
                    let ly = rem / dz;
                    let (mn, mx) = grid.clipped_cell_bounds(b.min, b.max, cs, lx, ly, lz);
                    tmin = tmin.min(mn);
                    tmax = tmax.max(mx);
                    need = true;
                }
            }
            if any_partials && !grid.bricks.is_empty() {
                for &(idx_u32, _) in &grid.bricks.entries {
                    let idx = idx_u32 as usize;
                    if states[ci][idx] != 2 {
                        continue;
                    }
                    let lx = idx % dx;
                    let rem = idx / dx;
                    let lz = rem % dz;
                    let ly = rem / dz;
                    let solid = grid.solid_brick_at(b.min, b.max, cs, idx, lx, ly, lz);
                    let reached = partial_reached[ci].get(idx).copied().unwrap_or(BRICK_EMPTY);
                    if solid != reached {
                        let (mn, mx) = grid.clipped_cell_bounds(b.min, b.max, cs, lx, ly, lz);
                        tmin = tmin.min(mn);
                        tmax = tmax.max(mx);
                        need = true;
                    }
                }
            }
            if need {
                needs_cross[ci] = true;
                target_bounds[ci] = (tmin - Vec3::splat(eps), tmax + Vec3::splat(eps));
                any_needs_cross = true;
            }
        }

        // Phase 2: Cross-box propagation ONLY into boxes that still have unreached cells/microvoxels,
        // pruned tightly to their unreached bounding boxes!
        if any_needs_cross {
            for (ci, &id) in comp_vec.iter().enumerate() {
                if comp_neighbors[ci].is_empty() || states[ci].is_empty() {
                    continue;
                }
                let b = &self.boxes[id];
                let Some(grid) = b.active.as_ref() else {
                    continue;
                };
                // Union of active unreached neighbor target bounds overlapping `b`.
                let mut qmin = Vec3::splat(f32::INFINITY);
                let mut qmax = Vec3::splat(f32::NEG_INFINITY);
                let mut has_target = false;
                for &cj in &comp_neighbors[ci] {
                    if needs_cross[cj]
                        && Self::box_intersects_aabb(
                            b.min,
                            b.max,
                            target_bounds[cj].0,
                            target_bounds[cj].1,
                        )
                    {
                        qmin = qmin.min(target_bounds[cj].0);
                        qmax = qmax.max(target_bounds[cj].1);
                        has_target = true;
                    }
                }
                if !has_target {
                    continue;
                }
                let [dx, dy, dz] = grid.dims;
                let lo = self.world_to_cell(qmin);
                let hi = self.world_to_cell(qmax);
                let x0 = (lo.x - grid.origin.x).clamp(0, dx as i32);
                let x1 = (hi.x - grid.origin.x).clamp(-1, dx as i32 - 1);
                let y0 = (lo.y - grid.origin.y).clamp(0, dy as i32);
                let y1 = (hi.y - grid.origin.y).clamp(-1, dy as i32 - 1);
                let z0 = (lo.z - grid.origin.z).clamp(0, dz as i32);
                let z1 = (hi.z - grid.origin.z).clamp(-1, dz as i32 - 1);
                if x0 <= x1 && y0 <= y1 && z0 <= z1 {
                    for ly in (y0 as usize)..=(y1 as usize) {
                        for lz in (z0 as usize)..=(z1 as usize) {
                            for lx in (x0 as usize)..=(x1 as usize) {
                                let idx = grid.idx(lx, ly, lz);
                                if states[ci][idx] >= 2 {
                                    queue.push_back((ci, idx));
                                }
                            }
                        }
                    }
                }
            }

            while let Some((ci, cur)) = queue.pop_front() {
                let id = comp_vec[ci];
                let b = &self.boxes[id];
                let Some(grid) = b.active.as_ref() else {
                    continue;
                };
                let [dx, _dy, dz] = grid.dims;
                let lx = cur % dx;
                let rem = cur / dx;
                let lz = rem % dz;
                let ly = rem / dz;
                let n_p = if any_partials && !grid.bricks.is_empty() {
                    propagate_intra_box_cell(
                        grid,
                        b.min,
                        b.max,
                        cs,
                        cur,
                        &mut states[ci],
                        &mut partial_reached[ci],
                        &mut pushed,
                    )
                } else {
                    propagate_coarse_cell(grid.dims, cur, &mut states[ci], &mut pushed)
                };
                for &nidx in &pushed[..n_p] {
                    queue.push_back((ci, nidx));
                }

                if comp_neighbors[ci].is_empty() {
                    continue;
                }
                let (umin, umax) = if grid.cells[cur] == 3 {
                    let g = IVec3::new(
                        grid.origin.x + lx as i32,
                        grid.origin.y + ly as i32,
                        grid.origin.z + lz as i32,
                    );
                    let reached = if states[ci][cur] == 4 {
                        grid.solid_brick_at(b.min, b.max, cs, cur, lx, ly, lz)
                    } else {
                        partial_reached[ci].get(cur).copied().unwrap_or(BRICK_EMPTY)
                    };
                    let Some(bounds) = brick_solid_bounds(g, cs, b.min, b.max, &reached) else {
                        continue;
                    };
                    bounds
                } else {
                    grid.clipped_cell_bounds(b.min, b.max, cs, lx, ly, lz)
                };
                let qmin = umin - Vec3::splat(eps);
                let qmax = umax + Vec3::splat(eps);
                for &cj in &comp_neighbors[ci] {
                    if !needs_cross[cj] {
                        continue;
                    }
                    if !Self::box_intersects_aabb(
                        umin,
                        umax,
                        target_bounds[cj].0,
                        target_bounds[cj].1,
                    ) {
                        continue;
                    }
                    let nid = comp_vec[cj];
                    let other = &self.boxes[nid];
                    let Some(ogrid) = other.active.as_ref() else {
                        continue;
                    };
                    if states[cj].is_empty() {
                        continue;
                    }
                    let [odx, ody, odz] = ogrid.dims;
                    let lo = self.world_to_cell(qmin);
                    let hi = self.world_to_cell(qmax);
                    let x0 = (lo.x - ogrid.origin.x).clamp(0, odx as i32);
                    let x1 = (hi.x - ogrid.origin.x).clamp(-1, odx as i32 - 1);
                    let y0 = (lo.y - ogrid.origin.y).clamp(0, ody as i32);
                    let y1 = (hi.y - ogrid.origin.y).clamp(-1, ody as i32 - 1);
                    let z0 = (lo.z - ogrid.origin.z).clamp(0, odz as i32);
                    let z1 = (hi.z - ogrid.origin.z).clamp(-1, odz as i32 - 1);
                    if x0 > x1 || y0 > y1 || z0 > z1 {
                        continue;
                    }
                    let ost = &mut states[cj];
                    let fine = cs * 0.125;
                    for oly in (y0 as usize)..=(y1 as usize) {
                        for olz in (z0 as usize)..=(z1 as usize) {
                            for olx in (x0 as usize)..=(x1 as usize) {
                                let nidx = ogrid.idx(olx, oly, olz);
                                let nb_partial = ogrid.cells[nidx] == 3;
                                if !nb_partial {
                                    if ost[nidx] != 1 {
                                        continue;
                                    }
                                    let (vmin, vmax) = ogrid.clipped_cell_bounds(
                                        other.min, other.max, cs, olx, oly, olz,
                                    );
                                    if umin.y <= vmin.y + eps
                                        && Self::box_intersects_aabb(qmin, qmax, vmin, vmax)
                                    {
                                        ost[nidx] = 2;
                                        queue.push_back((cj, nidx));
                                    }
                                } else if ost[nidx] != 0 && ost[nidx] != 4 {
                                    let ng = IVec3::new(
                                        ogrid.origin.x + olx as i32,
                                        ogrid.origin.y + oly as i32,
                                        ogrid.origin.z + olz as i32,
                                    );
                                    let nb_solid = ogrid.solid_brick_at(
                                        other.min, other.max, cs, nidx, olx, oly, olz,
                                    );
                                    let overlap = aabb_to_brick_mask(ng, cs, qmin, qmax);
                                    let by = ng.y as f32 * cs;
                                    let mut add = BRICK_EMPTY;
                                    for sy in 0..8 {
                                        let my0 = (by + sy as f32 * fine).max(other.min.y);
                                        if umin.y <= my0 + eps {
                                            add[sy] = nb_solid[sy] & overlap[sy];
                                        }
                                    }
                                    if !brick_is_empty(&add) {
                                        if ost[nidx] == 1 {
                                            brick_flood_fill(&nb_solid, &mut add);
                                            if add == nb_solid {
                                                ost[nidx] = 4;
                                            } else {
                                                partial_reached[cj].insert(nidx, add);
                                                ost[nidx] = 2;
                                            }
                                            queue.push_back((cj, nidx));
                                        } else {
                                            let entry =
                                                partial_reached[cj].get_or_insert_empty(nidx);
                                            if brick_or_changed(entry, &add) > 0 {
                                                brick_flood_fill(&nb_solid, entry);
                                                if *entry == nb_solid {
                                                    ost[nidx] = 4;
                                                } else {
                                                    ost[nidx] = 2;
                                                }
                                                queue.push_back((cj, nidx));
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }

        let mut detached_ids = Vec::new();
        for (ci, &id) in comp_vec.iter().enumerate() {
            if states[ci].is_empty() {
                if self.boxes[id]
                    .active
                    .as_ref()
                    .is_some_and(|g| g.solid_count == 0)
                {
                    self.boxes[id].completely_removed = true;
                }
                continue;
            }
            let stripped = if any_partials {
                self.strip_floating_microvoxels_for_box(
                    id,
                    &states[ci],
                    &partial_reached[ci],
                    newly_carved_set,
                    refined_touched,
                )
            } else {
                false
            };
            let detached = self.detach_unsupported_components_for_box(
                id,
                &mut states[ci],
                blast_origin,
                newly_carved_set,
                refined_touched,
            );
            if stripped || detached {
                detached_ids.push(id);
            }
        }
        detached_ids
    }

    #[inline(never)]
    fn detach_unsupported_components_for_box(
        &mut self,
        id: usize,
        state: &mut [u8],
        blast_origin: Vec3,
        newly_carved_set: &mut BitCellSet,
        refined_touched: &mut Vec<IVec3>,
    ) -> bool {
        let bmin = self.boxes[id].min;
        let bmax = self.boxes[id].max;
        let cs = self.cell_size;
        let refined = self.refinement > 1;
        let Some(grid) = self.boxes[id].active.as_ref() else {
            return false;
        };
        let [dx, dy, dz] = grid.dims;
        let total = dx * dy * dz;
        let stride_z = dx;
        let stride_y = dx * dz;
        let origin = grid.origin;

        // Extract unsupported components into DestructionClusters in deterministic cell order.
        let mut any_detached = false;
        let mut queue: VecDeque<usize> = VecDeque::new();
        let mut comp: Vec<(usize, usize, usize, Vec3, Vec3)> = Vec::new();
        for start in 0..total {
            if state[start] != 1 {
                continue;
            }
            any_detached = true;
            comp.clear();
            state[start] = 3;
            queue.push_back(start);
            let mut c_min = Vec3::splat(f32::INFINITY);
            let mut c_max = Vec3::splat(f32::NEG_INFINITY);
            let mut vol_sum = 0.0_f32;
            let mut weighted_center = Vec3::ZERO;

            while let Some(cur) = queue.pop_front() {
                let lx = cur % dx;
                let rem = cur / dx;
                let lz = rem % dz;
                let ly = rem / dz;
                let (mn, mx) = {
                    let g = self.boxes[id].active.as_ref().unwrap();
                    g.clipped_cell_bounds(bmin, bmax, cs, lx, ly, lz)
                };
                let sz = (mx - mn).max(Vec3::splat(1e-3));
                let vol = sz.x * sz.y * sz.z;
                vol_sum += vol;
                weighted_center += ((mn + mx) * 0.5) * vol;
                c_min = c_min.min(mn);
                c_max = c_max.max(mx);
                comp.push((lx, ly, lz, mn, mx));

                if lx > 0 && state[cur - 1] == 1 {
                    state[cur - 1] = 3;
                    queue.push_back(cur - 1);
                }
                if lx + 1 < dx && state[cur + 1] == 1 {
                    state[cur + 1] = 3;
                    queue.push_back(cur + 1);
                }
                if lz > 0 && state[cur - stride_z] == 1 {
                    state[cur - stride_z] = 3;
                    queue.push_back(cur - stride_z);
                }
                if lz + 1 < dz && state[cur + stride_z] == 1 {
                    state[cur + stride_z] = 3;
                    queue.push_back(cur + stride_z);
                }
                if ly > 0 && state[cur - stride_y] == 1 {
                    state[cur - stride_y] = 3;
                    queue.push_back(cur - stride_y);
                }
                if ly + 1 < dy && state[cur + stride_y] == 1 {
                    state[cur + stride_y] = 3;
                    queue.push_back(cur + stride_y);
                }
            }

            // Erase detached cells from the source box + record them in global mask.
            let mut detached_global: Vec<(IVec3, [u64; 8], bool)> = Vec::new();
            let mut detached_micro = 0_u32;
            if let Some(g) = &mut self.boxes[id].active {
                let erased_entry = self.last_newly_erased.entry(id).or_default();
                for &(lx, ly, lz, _, _) in &comp {
                    let idx = g.idx(lx, ly, lz);
                    let cell_val = g.cells[idx];
                    if cell_val != 1 {
                        let gx = origin.x + lx as i32;
                        let gy = origin.y + ly as i32;
                        let gz = origin.z + lz as i32;
                        let gv = IVec3::new(gx, gy, gz);
                        let prev = if cell_val == 3 {
                            g.bricks.remove(idx)
                        } else {
                            None
                        };
                        g.cells[idx] = 1;
                        g.solid_count = g.solid_count.saturating_sub(1);
                        if cell_val != 3 || !erased_entry.chunks_exact(3).any(|c| c == [gx, gy, gz])
                        {
                            erased_entry.extend_from_slice(&[gx, gy, gz]);
                        }
                        if refined {
                            let (sv, _) =
                                cell_valid_bricks(gv, cs, bmin, bmax, false, f32::NEG_INFINITY);
                            let mut rem_bits = 0_u32;
                            let prev_b = prev.unwrap_or(BRICK_EMPTY);
                            for sy in 0..8 {
                                rem_bits += (sv[sy] & !prev_b[sy]).count_ones();
                            }
                            detached_micro += rem_bits;
                            detached_global.push((gv, sv, brick_is_full(&sv)));
                        } else {
                            detached_micro += 1;
                            newly_carved_set.insert(gv);
                            self.global_carved.insert(gv);
                        }
                    }
                }
            }
            if detached_micro > 0 {
                let scaled = self.scale_micro_units(detached_micro);
                self.last_newly_erased_micro[id] += scaled;
            }
            if refined {
                for (gv, sv, is_full_cell) in detached_global {
                    if is_full_cell {
                        self.mark_global_full(gv, newly_carved_set, refined_touched);
                    } else {
                        let c0 = Vec3::new(gv.x as f32 * cs, gv.y as f32 * cs, gv.z as f32 * cs);
                        let c1 = c0 + Vec3::splat(cs);
                        let other_box_in_cell = self.boxes[id].neighbors.iter().any(|&nb| {
                            let o = &self.boxes[nb];
                            !o.completely_removed
                                && o.min.x < c1.x - 1e-4
                                && o.max.x > c0.x + 1e-4
                                && o.min.y < c1.y - 1e-4
                                && o.max.y > c0.y + 1e-4
                                && o.min.z < c1.z - 1e-4
                                && o.max.z > c0.z + 1e-4
                        });
                        if other_box_in_cell {
                            self.mark_global_bits(gv, &sv, newly_carved_set, refined_touched);
                        } else {
                            self.mark_global_full(gv, newly_carved_set, refined_touched);
                        }
                    }
                }
            }

            let center = weighted_center / vol_sum.max(1e-5);
            let half_extents = ((c_max - c_min) * 0.5).max(Vec3::splat(0.05));
            let mass = (vol_sum * 2200.0).max(5.0);
            let out_dir = (center - blast_origin + Vec3::new(0.0, 0.35, 0.0)).normalize_or_zero();
            let (vertices, indices) = Self::build_cluster_mesh(&comp, center);
            let cid = self.next_cluster_id;
            self.next_cluster_id = self.next_cluster_id.wrapping_add(1);
            self.retained_cluster_meshes
                .insert(cid, (vertices.clone(), indices.clone()));
            let cells: Vec<[u32; 3]> = comp
                .iter()
                .map(|&(lx, ly, lz, _, _)| [lx as u32, ly as u32, lz as u32])
                .collect();
            self.retained_cluster_voxels.insert(
                cid,
                RetainedClusterVoxels {
                    source_id: id as u32,
                    origin,
                    box_min: bmin,
                    box_max: bmax,
                    center,
                    cells,
                },
            );
            self.pending_clusters.push(DestructionCluster {
                id: cid,
                source_id: id as u32,
                center,
                half_extents,
                mass,
                voxel_count: comp.len() as u32,
                velocity: out_dir * 4.5,
                vertices,
                indices,
            });
        }

        if let Some(g) = &self.boxes[id].active
            && g.solid_count == 0
        {
            self.boxes[id].completely_removed = true;
        }
        any_detached
    }

    #[allow(clippy::cast_possible_truncation)]
    fn build_cluster_mesh(
        comp: &[(usize, usize, usize, Vec3, Vec3)],
        center: Vec3,
    ) -> (Vec<f32>, Vec<u32>) {
        if comp.is_empty() {
            return (Vec::new(), Vec::new());
        }
        // Build a compact local occupancy grid (zero HashSet overhead) and cull interior faces
        // BEFORE allocating vertex/index buffers so 25,000+ voxel detached towers never over-allocate.
        let mut min_x = usize::MAX;
        let mut min_y = usize::MAX;
        let mut min_z = usize::MAX;
        let mut max_x = 0_usize;
        let mut max_y = 0_usize;
        let mut max_z = 0_usize;
        for &(lx, ly, lz, _, _) in comp {
            min_x = min_x.min(lx);
            min_y = min_y.min(ly);
            min_z = min_z.min(lz);
            max_x = max_x.max(lx);
            max_y = max_y.max(ly);
            max_z = max_z.max(lz);
        }
        let sx = max_x - min_x + 1;
        let sy = max_y - min_y + 1;
        let sz = max_z - min_z + 1;
        let mut occ = vec![false; sx * sy * sz];
        let oidx = |x: usize, y: usize, z: usize| (y * sz + z) * sx + x;
        for &(lx, ly, lz, _, _) in comp {
            occ[oidx(lx - min_x, ly - min_y, lz - min_z)] = true;
        }
        // Pass 1: count exposed exterior faces only.
        let mut exposed_faces = 0_usize;
        for &(lx, ly, lz, _, _) in comp {
            let x = lx - min_x;
            let y = ly - min_y;
            let z = lz - min_z;
            if x + 1 >= sx || !occ[oidx(x + 1, y, z)] {
                exposed_faces += 1;
            }
            if x == 0 || !occ[oidx(x - 1, y, z)] {
                exposed_faces += 1;
            }
            if y + 1 >= sy || !occ[oidx(x, y + 1, z)] {
                exposed_faces += 1;
            }
            if y == 0 || !occ[oidx(x, y - 1, z)] {
                exposed_faces += 1;
            }
            if z + 1 >= sz || !occ[oidx(x, y, z + 1)] {
                exposed_faces += 1;
            }
            if z == 0 || !occ[oidx(x, y, z - 1)] {
                exposed_faces += 1;
            }
        }
        let mut verts = Vec::with_capacity(exposed_faces * 32);
        let mut idxs = Vec::with_capacity(exposed_faces * 6);
        for &(lx, ly, lz, mn, mx) in comp {
            let x = lx - min_x;
            let y = ly - min_y;
            let z = lz - min_z;
            let p0 = mn - center;
            let p1 = mx - center;
            if x + 1 >= sx || !occ[oidx(x + 1, y, z)] {
                emit_quad(&mut verts, &mut idxs, 0, p1.x, p0.z, p1.z, p0.y, p1.y);
            }
            if x == 0 || !occ[oidx(x - 1, y, z)] {
                emit_quad(&mut verts, &mut idxs, 1, p0.x, p0.z, p1.z, p0.y, p1.y);
            }
            if y + 1 >= sy || !occ[oidx(x, y + 1, z)] {
                emit_quad(&mut verts, &mut idxs, 2, p1.y, p0.x, p1.x, p0.z, p1.z);
            }
            if y == 0 || !occ[oidx(x, y - 1, z)] {
                emit_quad(&mut verts, &mut idxs, 3, p0.y, p0.x, p1.x, p0.z, p1.z);
            }
            if z + 1 >= sz || !occ[oidx(x, y, z + 1)] {
                emit_quad(&mut verts, &mut idxs, 4, p1.z, p0.x, p1.x, p0.y, p1.y);
            }
            if z == 0 || !occ[oidx(x, y, z - 1)] {
                emit_quad(&mut verts, &mut idxs, 5, p0.z, p0.x, p1.x, p0.y, p1.y);
            }
        }
        (verts, idxs)
    }

    #[inline]
    fn had_neighbor_box(&self, id: usize, probe: Vec3) -> bool {
        self.boxes[id].neighbors.iter().any(|&nb| {
            let o = &self.boxes[nb];
            probe.x >= o.min.x - 0.02
                && probe.x <= o.max.x + 0.02
                && probe.y >= o.min.y - 0.02
                && probe.y <= o.max.y + 0.02
                && probe.z >= o.min.z - 0.02
                && probe.z <= o.max.z + 0.02
        })
    }

    #[inline]
    fn has_partial_neighbor_at(&self, id: usize, g: IVec3) -> bool {
        for &nb in &self.boxes[id].neighbors {
            let other = &self.boxes[nb];
            if other.completely_removed {
                continue;
            }
            let Some(ogrid) = &other.active else {
                continue;
            };
            if ogrid.bricks.is_empty() {
                continue;
            }
            let lx = g.x - ogrid.origin.x;
            let ly = g.y - ogrid.origin.y;
            let lz = g.z - ogrid.origin.z;
            if lx >= 0
                && ly >= 0
                && lz >= 0
                && (lx as usize) < ogrid.dims[0]
                && (ly as usize) < ogrid.dims[1]
                && (lz as usize) < ogrid.dims[2]
                && ogrid.cells[ogrid.idx(lx as usize, ly as usize, lz as usize)] == 3
            {
                return true;
            }
        }
        false
    }

    /// Check whether a world point just outside a face lies inside a solid cell (or solid microvoxel)
    /// of any neighbor box (for cross-tile terrain seams such as the 4-tile corner at `x = -6, z = -6`).
    fn is_solid_in_any_neighbor(&self, id: usize, probe: Vec3) -> bool {
        for &nb in &self.boxes[id].neighbors {
            let other = &self.boxes[nb];
            if other.completely_removed {
                continue;
            }
            if probe.x < other.min.x
                || probe.x > other.max.x
                || probe.y < other.min.y
                || probe.y > other.max.y
                || probe.z < other.min.z
                || probe.z > other.max.z
            {
                continue;
            }
            let Some(ogrid) = &other.active else {
                return true; // intact neighbor box covers this point
            };
            let cell = self.world_to_cell(probe);
            let lx = cell.x - ogrid.origin.x;
            let ly = cell.y - ogrid.origin.y;
            let lz = cell.z - ogrid.origin.z;
            #[allow(clippy::cast_sign_loss)]
            if lx >= 0
                && ly >= 0
                && lz >= 0
                && (lx as usize) < ogrid.dims[0]
                && (ly as usize) < ogrid.dims[1]
                && (lz as usize) < ogrid.dims[2]
                && ogrid.is_point_solid(
                    self.cell_size,
                    probe,
                    lx as usize,
                    ly as usize,
                    lz as usize,
                )
            {
                return true;
            }
        }
        false
    }

    #[inline(never)]
    #[allow(
        clippy::cast_possible_truncation,
        clippy::cast_precision_loss,
        clippy::cast_sign_loss
    )]
    fn emit_box_boundary_seam_8x8(
        &self,
        id: usize,
        verts: &mut Vec<f32>,
        dir: usize,
        plane: f32,
        us: &[(f32, f32); 8],
        vs: &[(f32, f32); 8],
        solid_face_bits: u64,
    ) {
        if solid_face_bits == 0 || self.boxes[id].neighbors.is_empty() {
            return;
        }
        let mut valid_u = 0_u8;
        let mut valid_v = 0_u8;
        let mut mu = [0.0_f32; 8];
        let mut mv = [0.0_f32; 8];
        for s in 0..8 {
            if us[s].1 > us[s].0 + 1e-5 {
                valid_u |= 1 << s;
                mu[s] = (us[s].0 + us[s].1) * 0.5;
            }
            if vs[s].1 > vs[s].0 + 1e-5 {
                valid_v |= 1 << s;
                mv[s] = (vs[s].0 + vs[s].1) * 0.5;
            }
        }
        let mut cand = solid_face_bits & valid_xz_mask(valid_u, valid_v);
        if cand == 0 {
            return;
        }
        let cs = self.cell_size;
        let fine = cs * 0.125;
        let probe_eps = (fine * 0.4).min(0.04);
        let probe_n = if (dir & 1) == 0 {
            plane + probe_eps
        } else {
            plane - probe_eps
        };
        let first = cand.trailing_zeros() as usize;
        let su = mu[first & 7];
        let sv = mv[first >> 3];
        let sample_probe = match dir {
            0 | 1 => Vec3::new(probe_n, sv, su),
            2 | 3 => Vec3::new(su, probe_n, sv),
            _ => Vec3::new(su, sv, probe_n),
        };
        let pg = self.world_to_cell(sample_probe);
        let p_n = match dir {
            0 | 1 => (((probe_n - pg.x as f32 * cs) / fine).floor() as i32).clamp(0, 7) as usize,
            2 | 3 => (((probe_n - pg.y as f32 * cs) / fine).floor() as i32).clamp(0, 7) as usize,
            _ => (((probe_n - pg.z as f32 * cs) / fine).floor() as i32).clamp(0, 7) as usize,
        };
        let slice_at_pn = |br: &[u64; 8]| -> u64 {
            match dir {
                0 | 1 => x_slice_at(br, p_n),
                2 | 3 => br[p_n],
                _ => z_slice_at(br, p_n),
            }
        };

        let global_mask = if self.global_carved.contains(pg) {
            u64::MAX
        } else if let Some(gb) = self.global_refined.get(&pg) {
            slice_at_pn(gb)
        } else {
            return;
        };
        cand &= global_mask;
        if cand == 0 {
            return;
        }

        let mut had_nb_mask = 0_u64;
        let mut solid_nb_mask = 0_u64;
        for &nb in &self.boxes[id].neighbors {
            let o = &self.boxes[nb];
            let (on_lo, on_hi, ou_lo, ou_hi, ov_lo, ov_hi) = match dir {
                0 | 1 => (o.min.x, o.max.x, o.min.z, o.max.z, o.min.y, o.max.y),
                2 | 3 => (o.min.y, o.max.y, o.min.x, o.max.x, o.min.z, o.max.z),
                _ => (o.min.z, o.max.z, o.min.x, o.max.x, o.min.y, o.max.y),
            };
            if probe_n < on_lo - 0.02 || probe_n > on_hi + 0.02 {
                continue;
            }
            let mut u_had = 0_u8;
            let mut v_had = 0_u8;
            for s in 0..8 {
                if (valid_u & (1 << s)) != 0 && mu[s] >= ou_lo - 0.02 && mu[s] <= ou_hi + 0.02 {
                    u_had |= 1 << s;
                }
                if (valid_v & (1 << s)) != 0 && mv[s] >= ov_lo - 0.02 && mv[s] <= ov_hi + 0.02 {
                    v_had |= 1 << s;
                }
            }
            if u_had == 0 || v_had == 0 {
                continue;
            }
            had_nb_mask |= valid_xz_mask(u_had, v_had);
            if !o.completely_removed && probe_n >= on_lo && probe_n <= on_hi {
                let mut u_in = 0_u8;
                let mut v_in = 0_u8;
                for s in 0..8 {
                    if (u_had & (1 << s)) != 0 && mu[s] >= ou_lo && mu[s] <= ou_hi {
                        u_in |= 1 << s;
                    }
                    if (v_had & (1 << s)) != 0 && mv[s] >= ov_lo && mv[s] <= ov_hi {
                        v_in |= 1 << s;
                    }
                }
                let in_mask = valid_xz_mask(u_in, v_in);
                if in_mask != 0 {
                    if let Some(ogrid) = &o.active {
                        let olx = pg.x - ogrid.origin.x;
                        let oly = pg.y - ogrid.origin.y;
                        let olz = pg.z - ogrid.origin.z;
                        if olx >= 0
                            && oly >= 0
                            && olz >= 0
                            && (olx as usize) < ogrid.dims[0]
                            && (oly as usize) < ogrid.dims[1]
                            && (olz as usize) < ogrid.dims[2]
                        {
                            let nidx = ogrid.idx(olx as usize, oly as usize, olz as usize);
                            let cell = ogrid.cells[nidx];
                            if cell == 0 || cell == 2 {
                                solid_nb_mask |= in_mask;
                            } else if cell == 3 {
                                let nb_erased = ogrid.bricks.get(nidx).map_or(0_u64, slice_at_pn);
                                solid_nb_mask |= in_mask & !nb_erased;
                            }
                        }
                    } else {
                        solid_nb_mask |= in_mask;
                    }
                }
            }
            if (cand & !solid_nb_mask) == 0 {
                return;
            }
        }
        emit_face_mask_8x8(
            verts,
            dir,
            plane,
            us,
            vs,
            cand & had_nb_mask & !solid_nb_mask,
        );
    }

    /// Rebuild greedy-merged clipped residual AABBs for box `id` (freed immediately if empty).
    #[inline(never)]
    #[allow(
        clippy::cast_possible_truncation,
        clippy::cast_precision_loss,
        clippy::too_many_lines
    )]
    fn rebuild_residual_aabbs(&mut self, id: usize) {
        let bmin = self.boxes[id].min;
        let bmax = self.boxes[id].max;
        let cs = self.cell_size;
        let fine = cs * 0.125;
        if let Some(grid) = &mut self.boxes[id].active {
            if grid.solid_count == 0 {
                self.boxes[id].completely_removed = true;
                self.boxes[id].active = None;
                return;
            }
            grid.bricks.sort_and_reindex();
        } else {
            return;
        }
        let Some(grid_ro) = self.boxes[id].active.as_ref() else {
            return;
        };
        let [dx, dy, dz] = grid_ro.dims;
        let origin = grid_ro.origin;
        let cells_snapshot = &grid_ro.cells;
        let bricks_snapshot = &grid_ro.bricks;

        let micro_intervals = |g_coord: i32, lo_b: f32, hi_b: f32| -> [(f32, f32); 8] {
            let base = g_coord as f32 * cs;
            let mut out = [(0.0_f32, 0.0_f32); 8];
            for (s, slot) in out.iter_mut().enumerate() {
                let a = (base + s as f32 * fine).max(lo_b);
                let b = (base + (s + 1) as f32 * fine).min(hi_b);
                *slot = (a, b);
            }
            out
        };

        let mut visited = vec![0_u8; dx * dy * dz];
        let mut residual_aabbs = Vec::new();
        let cidx = |x: usize, y: usize, z: usize| (y * dz + z) * dx + x;
        for ly in 0..dy {
            for lz in 0..dz {
                for lx in 0..dx {
                    let i = cidx(lx, ly, lz);
                    if (cells_snapshot[i] & 1) != 0 || visited[i] != 0 {
                        continue;
                    }
                    let mut wx = 1;
                    while lx + wx < dx {
                        let j = cidx(lx + wx, ly, lz);
                        if (cells_snapshot[j] & 1) != 0 || visited[j] != 0 {
                            break;
                        }
                        wx += 1;
                    }
                    let mut wz = 1;
                    'grow_z: while lz + wz < dz {
                        for x in lx..(lx + wx) {
                            let j = cidx(x, ly, lz + wz);
                            if (cells_snapshot[j] & 1) != 0 || visited[j] != 0 {
                                break 'grow_z;
                            }
                        }
                        wz += 1;
                    }
                    let mut wy = 1;
                    'grow_y: while ly + wy < dy {
                        for z in lz..(lz + wz) {
                            for x in lx..(lx + wx) {
                                let j = cidx(x, ly + wy, z);
                                if (cells_snapshot[j] & 1) != 0 || visited[j] != 0 {
                                    break 'grow_y;
                                }
                            }
                        }
                        wy += 1;
                    }
                    for y in ly..(ly + wy) {
                        for z in lz..(lz + wz) {
                            for x in lx..(lx + wx) {
                                visited[cidx(x, y, z)] = 1;
                            }
                        }
                    }
                    let mn_x = ((origin.x + lx as i32) as f32 * cs).max(bmin.x);
                    let mn_y = ((origin.y + ly as i32) as f32 * cs).max(bmin.y);
                    let mn_z = ((origin.z + lz as i32) as f32 * cs).max(bmin.z);
                    let mx_x = ((origin.x + (lx + wx) as i32) as f32 * cs).min(bmax.x);
                    let mx_y = ((origin.y + (ly + wy) as i32) as f32 * cs).min(bmax.y);
                    let mx_z = ((origin.z + (lz + wz) as i32) as f32 * cs).min(bmax.z);
                    if mx_x > mn_x + 1e-5 && mx_y > mn_y + 1e-5 && mx_z > mn_z + 1e-5 {
                        residual_aabbs.extend_from_slice(&[mn_x, mn_y, mn_z, mx_x, mx_y, mx_z]);
                    }
                }
            }
        }

        // Sparse direct iteration over partial `8x8x8` bricks in deterministic sorted order,
        // greedily merging adjacent identical uniform bricks across X, Z, and Y with 100% exact bounds.
        for &(idx_u32, _) in &bricks_snapshot.entries {
            let i = idx_u32 as usize;
            if cells_snapshot[i] != 3 || visited[i] != 0 {
                continue;
            }
            let lx = i % dx;
            let rem = i / dx;
            let lz = rem % dz;
            let ly = rem / dz;
            let solid = grid_ro.solid_brick_at(bmin, bmax, cs, i, lx, ly, lz);
            if brick_is_empty(&solid) {
                visited[i] = 1;
                continue;
            }
            let x_uni = brick_is_x_uniform(&solid);
            let y_uni = brick_is_y_uniform(&solid);
            let z_uni = brick_is_z_uniform(&solid);
            let (wx, wy, wz) = if x_uni || y_uni || z_uni {
                grow_uniform_brick_run(
                    grid_ro, bmin, bmax, cs, lx, ly, lz, &solid, x_uni, y_uni, z_uni, &visited, 1,
                )
            } else {
                (1, 1, 1)
            };
            for y in ly..(ly + wy) {
                for z in lz..(lz + wz) {
                    for x in lx..(lx + wx) {
                        visited[cidx(x, y, z)] = 1;
                    }
                }
            }
            let gx = origin.x + lx as i32;
            let gy = origin.y + ly as i32;
            let gz = origin.z + lz as i32;
            let mxs = micro_intervals(gx, bmin.x, bmax.x);
            let mys = micro_intervals(gy, bmin.y, bmax.y);
            let mzs = micro_intervals(gz, bmin.z, bmax.z);
            let span_x = (
                (gx as f32 * cs).max(bmin.x),
                ((gx + wx as i32) as f32 * cs).min(bmax.x),
            );
            let span_y = (
                (gy as f32 * cs).max(bmin.y),
                ((gy + wy as i32) as f32 * cs).min(bmax.y),
            );
            let span_z = (
                (gz as f32 * cs).max(bmin.z),
                ((gz + wz as i32) as f32 * cs).min(bmax.z),
            );
            let mut bvis = BRICK_EMPTY;
            for sy in 0..8 {
                let mut rem_y = solid[sy] & !bvis[sy];
                if rem_y == 0 {
                    continue;
                }
                for sz in 0..8 {
                    let mut row = ((rem_y >> (sz << 3)) & 0xFF) as u8;
                    while row != 0 {
                        let sx = row.trailing_zeros() as usize;
                        let shifted = row >> sx;
                        let bwx = (!shifted).trailing_zeros().min((8 - sx) as u32) as usize;
                        let row_mask = ((1_u64 << bwx) - 1) << sx;
                        row &= !(row_mask as u8);
                        let mut bwz = 1;
                        while sz + bwz < 8 && ((rem_y >> ((sz + bwz) << 3)) & row_mask) == row_mask
                        {
                            bwz += 1;
                        }
                        let mut rect_mask = 0_u64;
                        for dz_i in 0..bwz {
                            rect_mask |= row_mask << ((sz + dz_i) << 3);
                        }
                        let mut bwy = 1;
                        while sy + bwy < 8
                            && ((solid[sy + bwy] & !bvis[sy + bwy]) & rect_mask) == rect_mask
                        {
                            bwy += 1;
                        }
                        for dy_i in 0..bwy {
                            bvis[sy + dy_i] |= rect_mask;
                        }
                        rem_y &= !rect_mask;
                        let (mn_x, mx_x) = if wx > 1 {
                            span_x
                        } else {
                            (mxs[sx].0, mxs[sx + bwx - 1].1)
                        };
                        let (mn_y, mx_y) = if wy > 1 {
                            span_y
                        } else {
                            (mys[sy].0, mys[sy + bwy - 1].1)
                        };
                        let (mn_z, mx_z) = if wz > 1 {
                            span_z
                        } else {
                            (mzs[sz].0, mzs[sz + bwz - 1].1)
                        };
                        if mx_x > mn_x + 1e-5 && mx_y > mn_y + 1e-5 && mx_z > mn_z + 1e-5 {
                            residual_aabbs.extend_from_slice(&[mn_x, mn_y, mn_z, mx_x, mx_y, mx_z]);
                        }
                    }
                }
            }
        }

        if let Some(grid) = &mut self.boxes[id].active {
            grid.bricks.shrink_if_empty();
            grid.residual_aabbs = residual_aabbs;
        }
    }

    /// Compute newly exposed INTERIOR cut-face vertices on demand (`8` floats/vert:
    /// `px,py,pz, nx,ny,nz, u,v`, pure 4-vertex quads matching `[v,v+1,v+2,v,v+2,v+3]`)
    /// so zero stale cut-mesh buffers accumulate in memory over long sessions.
    #[inline(never)]
    #[must_use]
    #[allow(
        clippy::cast_possible_truncation,
        clippy::cast_precision_loss,
        clippy::too_many_lines
    )]
    pub fn cut_mesh_vertices(&self, source_id: usize) -> Vec<f32> {
        let Some(b) = self.boxes.get(source_id) else {
            return Vec::new();
        };
        if b.completely_removed {
            return Vec::new();
        }
        let Some(grid_ro) = b.active.as_ref() else {
            return Vec::new();
        };
        let id = source_id;
        let bmin = b.min;
        let bmax = b.max;
        let cs = self.cell_size;
        let fine = cs * 0.125;
        let is_terrain = bmin.y < -0.05;
        let refined = self.refinement > 1;
        let [dx, dy, dz] = grid_ro.dims;
        let origin = grid_ro.origin;
        let cells_snapshot = &grid_ro.cells;
        let bricks_snapshot = &grid_ro.bricks;
        let cidx = |x: usize, y: usize, z: usize| (y * dz + z) * dx + x;

        let micro_intervals = |g_coord: i32, lo_b: f32, hi_b: f32| -> [(f32, f32); 8] {
            let base = g_coord as f32 * cs;
            let mut out = [(0.0_f32, 0.0_f32); 8];
            for (s, slot) in out.iter_mut().enumerate() {
                let a = (base + s as f32 * fine).max(lo_b);
                let b = (base + (s + 1) as f32 * fine).min(hi_b);
                *slot = (a, b);
            }
            out
        };
        let solid_brick_snap = |idx: usize, lx: usize, ly: usize, lz: usize| -> [u64; 8] {
            let cell = cells_snapshot[idx];
            if cell == 1 {
                return BRICK_EMPTY;
            }
            let interior = lx > 0 && lx + 1 < dx && ly > 0 && ly + 1 < dy && lz > 0 && lz + 1 < dz;
            let sv = if interior {
                BRICK_FULL
            } else {
                cell_valid_bricks(
                    IVec3::new(
                        origin.x + lx as i32,
                        origin.y + ly as i32,
                        origin.z + lz as i32,
                    ),
                    cs,
                    bmin,
                    bmax,
                    false,
                    f32::NEG_INFINITY,
                )
                .0
            };
            if cell != 3 {
                return sv;
            }
            let Some(erased) = bricks_snapshot.get(idx) else {
                return sv;
            };
            let mut out = BRICK_EMPTY;
            for sy in 0..8 {
                out[sy] = sv[sy] & !erased[sy];
            }
            out
        };

        let est_floats = (bricks_snapshot.entries.len() * 384).min(1 << 20);
        let mut cut_vertices = Vec::with_capacity(est_floats);
        let has_neighbors = !b.neighbors.is_empty();
        let stride_z = dx;
        let stride_y = dx * dz;

        let mut xs = Vec::with_capacity(dx);
        for lx in 0..dx {
            let gx = origin.x + lx as i32;
            xs.push((
                (gx as f32 * cs).max(bmin.x),
                ((gx + 1) as f32 * cs).min(bmax.x),
            ));
        }
        let mut ys = Vec::with_capacity(dy);
        for ly in 0..dy {
            let gy = origin.y + ly as i32;
            ys.push((
                (gy as f32 * cs).max(bmin.y),
                ((gy + 1) as f32 * cs).min(bmax.y),
            ));
        }
        let mut zs = Vec::with_capacity(dz);
        for lz in 0..dz {
            let gz = origin.z + lz as i32;
            zs.push((
                (gz as f32 * cs).max(bmin.z),
                ((gz + 1) as f32 * cs).min(bmax.z),
            ));
        }

        // Face flag bits: 0=+X, 1=-X, 2=+Y, 3=-Y, 4=+Z, 5=-Z, 6=bedrock_cap (+Y clamped to bedrock_y).
        let mut face_flags = vec![0_u8; dx * dy * dz];
        let mut slice_x = vec![0_u8; dx];
        let mut slice_y = vec![0_u8; dy];
        let mut slice_z = vec![0_u8; dz];
        let probe_eps = if refined {
            (fine * 0.4).min(0.04)
        } else {
            0.04
        };

        for (ly, &(y0, y1)) in ys.iter().enumerate() {
            if y1 <= y0 + 1e-5 {
                continue;
            }
            let gy = origin.y + ly as i32;
            let mid_y = (y0 + y1) * 0.5;
            let y_inner = ly > 0 && ly + 1 < dy;
            for (lz, &(z0, z1)) in zs.iter().enumerate() {
                if z1 <= z0 + 1e-5 {
                    continue;
                }
                let gz = origin.z + lz as i32;
                let mid_z = (z0 + z1) * 0.5;
                let yz_inner = y_inner && lz > 0 && lz + 1 < dz;
                let row_base = (ly * dz + lz) * dx;
                for (lx, &(x0, x1)) in xs.iter().enumerate() {
                    let i = row_base + lx;
                    let cell = cells_snapshot[i];
                    if (cell & 1) != 0 || x1 <= x0 + 1e-5 {
                        continue;
                    }
                    let inner = yz_inner && lx > 0 && lx + 1 < dx;
                    if inner
                        && ((cells_snapshot[i + 1]
                            | cells_snapshot[i - 1]
                            | cells_snapshot[i + stride_y]
                            | cells_snapshot[i - stride_y]
                            | cells_snapshot[i + stride_z]
                            | cells_snapshot[i - stride_z])
                            & 1)
                            == 0
                    {
                        continue;
                    }
                    let gx = origin.x + lx as i32;
                    let mid_x = (x0 + x1) * 0.5;
                    let mut f = 0_u8;
                    let dirs: [(i32, i32, i32, usize); 6] = [
                        (1, 0, 0, 0),
                        (-1, 0, 0, 1),
                        (0, 1, 0, 2),
                        (0, -1, 0, 3),
                        (0, 0, 1, 4),
                        (0, 0, -1, 5),
                    ];
                    for &(dlx, dly, dlz, dir) in &dirs {
                        let nx = lx as i32 + dlx;
                        let ny = ly as i32 + dly;
                        let nz = lz as i32 + dlz;
                        if nx >= 0
                            && ny >= 0
                            && nz >= 0
                            && (nx as usize) < dx
                            && (ny as usize) < dy
                            && (nz as usize) < dz
                        {
                            let nidx = cidx(nx as usize, ny as usize, nz as usize);
                            let nb = cells_snapshot[nidx];
                            if nb == 1 {
                                f |= 1 << dir;
                                if dir == 2 && is_terrain && cell == 2 {
                                    f |= 1 << 6;
                                }
                            } else if nb == 3 {
                                let nb_solid =
                                    solid_brick_snap(nidx, nx as usize, ny as usize, nz as usize);
                                let exposed = if inner {
                                    !face_slice(&nb_solid, dir ^ 1)
                                } else {
                                    let self_solid = solid_brick_snap(i, lx, ly, lz);
                                    face_slice(&self_solid, dir) & !face_slice(&nb_solid, dir ^ 1)
                                };
                                if exposed != 0 {
                                    let mxs = micro_intervals(gx, bmin.x, bmax.x);
                                    let mys = micro_intervals(gy, bmin.y, bmax.y);
                                    let mzs = micro_intervals(gz, bmin.z, bmax.z);
                                    let (plane, us, vs) = match dir {
                                        0 => (x1, &mzs, &mys),
                                        1 => (x0, &mzs, &mys),
                                        2 => (
                                            if is_terrain && cell == 2 {
                                                y1.min(self.bedrock_y)
                                            } else {
                                                y1
                                            },
                                            &mxs,
                                            &mzs,
                                        ),
                                        3 => (y0, &mxs, &mzs),
                                        4 => (z1, &mxs, &mys),
                                        _ => (z0, &mxs, &mys),
                                    };
                                    emit_face_mask_8x8(
                                        &mut cut_vertices,
                                        dir,
                                        plane,
                                        us,
                                        vs,
                                        exposed,
                                    );
                                }
                            }
                            continue;
                        }
                        if !has_neighbors {
                            continue;
                        }
                        let probe = Vec3::new(
                            if dlx > 0 {
                                x1 + probe_eps
                            } else if dlx < 0 {
                                x0 - probe_eps
                            } else {
                                mid_x
                            },
                            if dly > 0 {
                                y1 + probe_eps
                            } else if dly < 0 {
                                y0 - probe_eps
                            } else {
                                mid_y
                            },
                            if dlz > 0 {
                                z1 + probe_eps
                            } else if dlz < 0 {
                                z0 - probe_eps
                            } else {
                                mid_z
                            },
                        );
                        if refined {
                            let pg = self.world_to_cell(probe);
                            let full_global = self.global_carved.contains(pg);
                            let partial_global =
                                !full_global && self.global_refined.contains_key(&pg);
                            if !full_global && !partial_global {
                                continue;
                            }
                            if full_global && !self.has_partial_neighbor_at(id, pg) {
                                if self.had_neighbor_box(id, probe)
                                    && !self.is_solid_in_any_neighbor(id, probe)
                                {
                                    f |= 1 << dir;
                                    if dir == 2 && is_terrain && cell == 2 {
                                        f |= 1 << 6;
                                    }
                                }
                            } else {
                                let self_solid = solid_brick_snap(i, lx, ly, lz);
                                let self_face = face_slice(&self_solid, dir);
                                if self_face != 0 {
                                    let mxs = micro_intervals(gx, bmin.x, bmax.x);
                                    let mys = micro_intervals(gy, bmin.y, bmax.y);
                                    let mzs = micro_intervals(gz, bmin.z, bmax.z);
                                    let (plane, us, vs) = match dir {
                                        0 => (x1, &mzs, &mys),
                                        1 => (x0, &mzs, &mys),
                                        2 => (
                                            if is_terrain && cell == 2 {
                                                y1.min(self.bedrock_y)
                                            } else {
                                                y1
                                            },
                                            &mxs,
                                            &mzs,
                                        ),
                                        3 => (y0, &mxs, &mzs),
                                        4 => (z1, &mxs, &mys),
                                        _ => (z0, &mxs, &mys),
                                    };
                                    self.emit_box_boundary_seam_8x8(
                                        id,
                                        &mut cut_vertices,
                                        dir,
                                        plane,
                                        us,
                                        vs,
                                        self_face,
                                    );
                                }
                            }
                        } else {
                            let ng = IVec3::new(gx + dlx, gy + dly, gz + dlz);
                            if self.global_carved.contains(ng)
                                && self.had_neighbor_box(id, probe)
                                && !self.is_solid_in_any_neighbor(id, probe)
                            {
                                f |= 1 << dir;
                                if dir == 2 && is_terrain && cell == 2 {
                                    f |= 1 << 6;
                                }
                            }
                        }
                    }
                    if f != 0 {
                        face_flags[i] = f;
                        slice_x[lx] |= f & 0b00_0011;
                        slice_y[ly] |= f & 0b00_1100;
                        slice_z[lz] |= f & 0b11_0000;
                    }
                }
            }
        }

        let max_slice = (dx * dz).max(dy * dz).max(dx * dy);
        let mut mask = vec![0_u8; max_slice];

        // +X and -X slices (u = lz, v = ly)
        for (lx, &sf) in slice_x.iter().enumerate() {
            if sf == 0 {
                continue;
            }
            for (bit, dir, x) in [(1 << 0, 0, xs[lx].1), (1 << 1, 1, xs[lx].0)] {
                if (sf & bit) != 0 {
                    let sl = &mut mask[..dz * dy];
                    for ly in 0..dy {
                        for lz in 0..dz {
                            sl[ly * dz + lz] = u8::from((face_flags[cidx(lx, ly, lz)] & bit) != 0);
                        }
                    }
                    emit_greedy_slice(sl, dz, dy, dir, x, x, &zs, &ys, &mut cut_vertices);
                }
            }
        }

        // +Y and -Y slices (u = lx, v = lz)
        for (ly, &sf) in slice_y.iter().enumerate() {
            if sf == 0 {
                continue;
            }
            if (sf & (1 << 2)) != 0 {
                let y_hi = ys[ly].1;
                let sl = &mut mask[..dx * dz];
                for lz in 0..dz {
                    for lx in 0..dx {
                        let f = face_flags[cidx(lx, ly, lz)];
                        sl[lz * dx + lx] = if (f & (1 << 2)) != 0 {
                            if (f & (1 << 6)) != 0 { 2 } else { 1 }
                        } else {
                            0
                        };
                    }
                }
                emit_greedy_slice(
                    sl,
                    dx,
                    dz,
                    2,
                    y_hi,
                    y_hi.min(self.bedrock_y),
                    &xs,
                    &zs,
                    &mut cut_vertices,
                );
            }
            if (sf & (1 << 3)) != 0 {
                let y = ys[ly].0;
                let sl = &mut mask[..dx * dz];
                for lz in 0..dz {
                    for lx in 0..dx {
                        sl[lz * dx + lx] = u8::from((face_flags[cidx(lx, ly, lz)] & (1 << 3)) != 0);
                    }
                }
                emit_greedy_slice(sl, dx, dz, 3, y, y, &xs, &zs, &mut cut_vertices);
            }
        }

        // +Z and -Z slices (u = lx, v = ly)
        for (lz, &sf) in slice_z.iter().enumerate() {
            if sf == 0 {
                continue;
            }
            for (bit, dir, z) in [(1 << 4, 4, zs[lz].1), (1 << 5, 5, zs[lz].0)] {
                if (sf & bit) != 0 {
                    let sl = &mut mask[..dx * dy];
                    for ly in 0..dy {
                        for lx in 0..dx {
                            sl[ly * dx + lx] = u8::from((face_flags[cidx(lx, ly, lz)] & bit) != 0);
                        }
                    }
                    emit_greedy_slice(sl, dx, dy, dir, z, z, &xs, &ys, &mut cut_vertices);
                }
            }
        }

        // Type 3: Direct sparse iteration over partial `8x8x8` bricks in deterministic order,
        // greedily merging adjacent identical uniform bricks and using SWAR slice skipping.
        if !bricks_snapshot.is_empty() {
            for &(idx_u32, erased) in &bricks_snapshot.entries {
                let i = idx_u32 as usize;
                if cells_snapshot[i] != 3 || (face_flags[i] & 0x80) != 0 {
                    continue;
                }
                let lx = i % dx;
                let rem = i / dx;
                let lz = rem % dz;
                let ly = rem / dz;
                let gx = origin.x + lx as i32;
                let gy = origin.y + ly as i32;
                let gz = origin.z + lz as i32;
                let inner = lx > 0 && lx + 1 < dx && ly > 0 && ly + 1 < dy && lz > 0 && lz + 1 < dz;
                let (x_lo, x_hi, y_lo, y_hi, z_lo, z_hi, solid) = if inner {
                    let mut s = BRICK_EMPTY;
                    for sy in 0..8 {
                        s[sy] = !erased[sy];
                    }
                    (0_usize, 7_usize, 0_usize, 7_usize, 0_usize, 7_usize, s)
                } else {
                    let (xm, x_lo_u8, x_hi_u8) = axis_sub_range(gx, cs, bmin.x, bmax.x);
                    let (ym, y_lo_u8, y_hi_u8) = axis_sub_range(gy, cs, bmin.y, bmax.y);
                    let (zm, z_lo_u8, z_hi_u8) = axis_sub_range(gz, cs, bmin.z, bmax.z);
                    if xm == 0 || ym == 0 || zm == 0 {
                        face_flags[i] |= 0x80;
                        continue;
                    }
                    let (x_lo, x_hi) = (usize::from(x_lo_u8), usize::from(x_hi_u8));
                    let (y_lo, y_hi) = (usize::from(y_lo_u8), usize::from(y_hi_u8));
                    let (z_lo, z_hi) = (usize::from(z_lo_u8), usize::from(z_hi_u8));
                    let xz = valid_xz_mask(xm, zm);
                    let mut s = BRICK_EMPTY;
                    for sy in y_lo..=y_hi {
                        s[sy] = xz & !erased[sy];
                    }
                    (x_lo, x_hi, y_lo, y_hi, z_lo, z_hi, s)
                };
                if brick_is_empty(&solid) {
                    face_flags[i] |= 0x80;
                    continue;
                }

                let x_uni = brick_is_x_uniform(&solid);
                let z_uni = brick_is_z_uniform(&solid);
                let y_uni =
                    brick_is_y_uniform(&solid) && (!is_terrain || ys[ly].0 > self.bedrock_y + 1e-4);

                let (wx, wy, wz) = if x_uni || y_uni || z_uni {
                    grow_uniform_brick_run(
                        grid_ro,
                        bmin,
                        bmax,
                        cs,
                        lx,
                        ly,
                        lz,
                        &solid,
                        x_uni,
                        y_uni,
                        z_uni,
                        &face_flags,
                        0x80,
                    )
                } else {
                    (1, 1, 1)
                };
                for y in ly..(ly + wy) {
                    for z in lz..(lz + wz) {
                        for x in lx..(lx + wx) {
                            face_flags[cidx(x, y, z)] |= 0x80;
                        }
                    }
                }

                let mut mxs = micro_intervals(gx, bmin.x, bmax.x);
                let mut mys = micro_intervals(gy, bmin.y, bmax.y);
                let mut mzs = micro_intervals(gz, bmin.z, bmax.z);
                if wx > 1 {
                    mxs[0].0 = xs[lx].0;
                    mxs[7].1 = xs[lx + wx - 1].1;
                }
                if wy > 1 {
                    mys[0].0 = ys[ly].0;
                    mys[7].1 = ys[ly + wy - 1].1;
                }
                if wz > 1 {
                    mzs[0].0 = zs[lz].0;
                    mzs[7].1 = zs[lz + wz - 1].1;
                }

                // Internal X faces (skip completely when x_uni, or skip empty sx planes via diff_x).
                let mut x_sl = [0_u64; 8];
                let mut x_sl_ready = 0_u8;
                if !x_uni && x_lo < x_hi {
                    let mut diff_x = 0_u8;
                    for &s in &solid[y_lo..=y_hi] {
                        let d = (s ^ (s >> 1)) & 0x7F7F_7F7F_7F7F_7F7F;
                        let f = (d | (d >> 32)) as u32;
                        let f = (f | (f >> 16)) as u16;
                        diff_x |= (f | (f >> 8)) as u8;
                    }
                    let mut dm = diff_x & (((1_u16 << x_hi) - (1_u16 << x_lo)) as u8);
                    while dm != 0 {
                        let sx = dm.trailing_zeros() as usize;
                        dm &= dm - 1;
                        if (x_sl_ready & (1 << sx)) == 0 {
                            x_sl[sx] = x_slice_at(&solid, sx);
                            x_sl_ready |= 1 << sx;
                        }
                        if (x_sl_ready & (1 << (sx + 1))) == 0 {
                            x_sl[sx + 1] = x_slice_at(&solid, sx + 1);
                            x_sl_ready |= 1 << (sx + 1);
                        }
                        let exp_px = x_sl[sx] & !x_sl[sx + 1];
                        if exp_px != 0 {
                            emit_face_mask_8x8(&mut cut_vertices, 0, mxs[sx].1, &mzs, &mys, exp_px);
                        }
                        let exp_nx = x_sl[sx + 1] & !x_sl[sx];
                        if exp_nx != 0 {
                            emit_face_mask_8x8(
                                &mut cut_vertices,
                                1,
                                mxs[sx + 1].0,
                                &mzs,
                                &mys,
                                exp_nx,
                            );
                        }
                    }
                }
                if (x_sl_ready & (1 << x_lo)) == 0 {
                    x_sl[x_lo] = x_slice_at(&solid, x_lo);
                }
                if (x_sl_ready & (1 << x_hi)) == 0 {
                    x_sl[x_hi] = x_slice_at(&solid, x_hi);
                }

                // Internal Y faces (skip completely when y_uni or adjacent lanes equal).
                if !y_uni && y_lo < y_hi {
                    for sy in y_lo..y_hi {
                        let s0 = solid[sy];
                        let s1 = solid[sy + 1];
                        if s0 == s1 {
                            continue;
                        }
                        let exp_py = s0 & !s1;
                        if exp_py != 0 {
                            let py = if is_terrain && mys[sy].1 <= self.bedrock_y + 1e-4 {
                                mys[sy].1.min(self.bedrock_y)
                            } else {
                                mys[sy].1
                            };
                            emit_face_mask_8x8(&mut cut_vertices, 2, py, &mxs, &mzs, exp_py);
                        }
                        let exp_ny = s1 & !s0;
                        if exp_ny != 0 {
                            emit_face_mask_8x8(
                                &mut cut_vertices,
                                3,
                                mys[sy + 1].0,
                                &mxs,
                                &mzs,
                                exp_ny,
                            );
                        }
                    }
                }

                // Internal Z faces (skip completely when z_uni, or skip empty sz planes via diff_z).
                let mut z_sl = [0_u64; 8];
                let mut z_sl_ready = 0_u8;
                if !z_uni && z_lo < z_hi {
                    let mut diff_z = 0_u64;
                    for &s in &solid[y_lo..=y_hi] {
                        diff_z |= s ^ (s >> 8);
                    }
                    for sz in z_lo..z_hi {
                        if (diff_z >> (sz << 3)).trailing_zeros() >= 8 {
                            continue;
                        }
                        if (z_sl_ready & (1 << sz)) == 0 {
                            z_sl[sz] = z_slice_at(&solid, sz);
                            z_sl_ready |= 1 << sz;
                        }
                        if (z_sl_ready & (1 << (sz + 1))) == 0 {
                            z_sl[sz + 1] = z_slice_at(&solid, sz + 1);
                            z_sl_ready |= 1 << (sz + 1);
                        }
                        let exp_pz = z_sl[sz] & !z_sl[sz + 1];
                        if exp_pz != 0 {
                            emit_face_mask_8x8(&mut cut_vertices, 4, mzs[sz].1, &mxs, &mys, exp_pz);
                        }
                        let exp_nz = z_sl[sz + 1] & !z_sl[sz];
                        if exp_nz != 0 {
                            emit_face_mask_8x8(
                                &mut cut_vertices,
                                5,
                                mzs[sz + 1].0,
                                &mxs,
                                &mys,
                                exp_nz,
                            );
                        }
                    }
                }
                if (z_sl_ready & (1 << z_lo)) == 0 {
                    z_sl[z_lo] = z_slice_at(&solid, z_lo);
                }
                if (z_sl_ready & (1 << z_hi)) == 0 {
                    z_sl[z_hi] = z_slice_at(&solid, z_hi);
                }

                // Outer 6 boundary faces of the `wx x wy x wz` super-brick (fast-path when uniform erased/solid).
                let top_plane = {
                    let y_top = if wy > 1 {
                        ys[ly + wy - 1].1
                    } else {
                        mys[y_hi].1
                    };
                    if is_terrain && y_top <= self.bedrock_y + 1e-4 {
                        y_top.min(self.bedrock_y)
                    } else {
                        y_top
                    }
                };
                let bot_plane = if wy > 1 { ys[ly].0 } else { mys[y_lo].0 };
                let x_hi_plane = if wx > 1 {
                    xs[lx + wx - 1].1
                } else {
                    mxs[x_hi].1
                };
                let x_lo_plane = if wx > 1 { xs[lx].0 } else { mxs[x_lo].0 };
                let z_hi_plane = if wz > 1 {
                    zs[lz + wz - 1].1
                } else {
                    mzs[z_hi].1
                };
                let z_lo_plane = if wz > 1 { zs[lz].0 } else { mzs[z_lo].0 };

                let boundary_faces: [(i32, i32, i32, usize, u64, f32); 6] = [
                    (1, 0, 0, 0, x_sl[x_hi], x_hi_plane),
                    (-1, 0, 0, 1, x_sl[x_lo], x_lo_plane),
                    (0, 1, 0, 2, solid[y_hi], top_plane),
                    (0, -1, 0, 3, solid[y_lo], bot_plane),
                    (0, 0, 1, 4, z_sl[z_hi], z_hi_plane),
                    (0, 0, -1, 5, z_sl[z_lo], z_lo_plane),
                ];

                for &(dlx, dly, dlz, dir, face_bits, plane) in &boundary_faces {
                    if face_bits == 0 {
                        continue;
                    }
                    let (us, vs) = match dir {
                        0 | 1 => (&mzs, &mys),
                        2 | 3 => (&mxs, &mzs),
                        _ => (&mxs, &mys),
                    };
                    // Coordinate range of cells on this outer face of the super-brick.
                    let (rx0, rx1) = match dir {
                        0 => (lx + wx - 1, lx + wx),
                        1 => (lx, lx + 1),
                        _ => (lx, lx + wx),
                    };
                    let (ry0, ry1) = match dir {
                        2 => (ly + wy - 1, ly + wy),
                        3 => (ly, ly + 1),
                        _ => (ly, ly + wy),
                    };
                    let (rz0, rz1) = match dir {
                        4 => (lz + wz - 1, lz + wz),
                        5 => (lz, lz + 1),
                        _ => (lz, lz + wz),
                    };
                    let in_bounds = match dir {
                        0 => lx + wx < dx,
                        1 => lx > 0,
                        2 => ly + wy < dy,
                        3 => ly > 0,
                        4 => lz + wz < dz,
                        _ => lz > 0,
                    };
                    if in_bounds {
                        let single = wx == 1 && wy == 1 && wz == 1;
                        if !single {
                            let mut all_erased = true;
                            let mut all_coarse_solid = true;
                            for cy in ry0..ry1 {
                                let ny = (cy as i32 + dly) as usize;
                                for cz in rz0..rz1 {
                                    let nz = (cz as i32 + dlz) as usize;
                                    for cx in rx0..rx1 {
                                        let nx = (cx as i32 + dlx) as usize;
                                        let nc = cells_snapshot[cidx(nx, ny, nz)];
                                        if nc != 1 {
                                            all_erased = false;
                                        }
                                        if (nc & 1) != 0 {
                                            all_coarse_solid = false;
                                        }
                                    }
                                }
                            }
                            if all_coarse_solid {
                                continue;
                            }
                            if all_erased {
                                emit_face_mask_8x8(
                                    &mut cut_vertices,
                                    dir,
                                    plane,
                                    us,
                                    vs,
                                    face_bits,
                                );
                                continue;
                            }
                        }
                        for cy in ry0..ry1 {
                            let ny = (cy as i32 + dly) as usize;
                            let c_mys = if single {
                                mys
                            } else {
                                micro_intervals(origin.y + cy as i32, bmin.y, bmax.y)
                            };
                            for cz in rz0..rz1 {
                                let nz = (cz as i32 + dlz) as usize;
                                let c_mzs = if single {
                                    mzs
                                } else {
                                    micro_intervals(origin.z + cz as i32, bmin.z, bmax.z)
                                };
                                for cx in rx0..rx1 {
                                    let nx = (cx as i32 + dlx) as usize;
                                    let nidx = cidx(nx, ny, nz);
                                    let nc = cells_snapshot[nidx];
                                    if (nc & 1) == 0 {
                                        continue;
                                    }
                                    let c_mxs = if single {
                                        mxs
                                    } else {
                                        micro_intervals(origin.x + cx as i32, bmin.x, bmax.x)
                                    };
                                    let (cus, cvs) = match dir {
                                        0 | 1 => (&c_mzs, &c_mys),
                                        2 | 3 => (&c_mxs, &c_mzs),
                                        _ => (&c_mxs, &c_mys),
                                    };
                                    let exp = if nc == 1 {
                                        face_bits
                                    } else {
                                        let nb_solid = solid_brick_snap(nidx, nx, ny, nz);
                                        face_bits & !face_slice(&nb_solid, dir ^ 1)
                                    };
                                    if exp != 0 {
                                        emit_face_mask_8x8(
                                            &mut cut_vertices,
                                            dir,
                                            plane,
                                            cus,
                                            cvs,
                                            exp,
                                        );
                                    }
                                }
                            }
                        }
                    } else if has_neighbors {
                        for cy in ry0..ry1 {
                            let c_mys = micro_intervals(origin.y + cy as i32, bmin.y, bmax.y);
                            for cz in rz0..rz1 {
                                let c_mzs = micro_intervals(origin.z + cz as i32, bmin.z, bmax.z);
                                for cx in rx0..rx1 {
                                    let c_mxs =
                                        micro_intervals(origin.x + cx as i32, bmin.x, bmax.x);
                                    let (cus, cvs) = match dir {
                                        0 | 1 => (&c_mzs, &c_mys),
                                        2 | 3 => (&c_mxs, &c_mzs),
                                        _ => (&c_mxs, &c_mys),
                                    };
                                    self.emit_box_boundary_seam_8x8(
                                        id,
                                        &mut cut_vertices,
                                        dir,
                                        plane,
                                        cus,
                                        cvs,
                                        face_bits,
                                    );
                                }
                            }
                        }
                    }
                }
            }
        }

        cut_vertices
    }

    /// Greedy-merged solid residual AABBs (`6` floats/box) clipped to original bounds.
    /// Returns the original 6-float box if untouched, or empty slice if completely removed.
    #[must_use]
    pub fn residual_boxes(&self, source_id: usize) -> Vec<f32> {
        let Some(b) = self.boxes.get(source_id) else {
            return Vec::new();
        };
        if b.completely_removed {
            return Vec::new();
        }
        match &b.active {
            None => vec![b.min.x, b.min.y, b.min.z, b.max.x, b.max.y, b.max.z],
            Some(g) => g.residual_aabbs.clone(),
        }
    }

    /// Triangle indices for [`Self::cut_mesh_vertices`] (`[v, v+1, v+2, v, v+2, v+3]` per quad).
    #[must_use]
    pub fn cut_mesh_indices(&self, source_id: usize) -> Vec<u32> {
        let n_quads = self.cut_mesh_vertices(source_id).len() / 32;
        let mut out = Vec::with_capacity(n_quads * 6);
        for q in 0..n_quads {
            let bi = (q * 4) as u32;
            out.extend_from_slice(&[bi, bi + 1, bi + 2, bi, bi + 2, bi + 3]);
        }
        out
    }

    /// All erased global cell coordinates `[gx, gy, gz, ...]` for `source_id`.
    #[must_use]
    #[allow(clippy::cast_possible_truncation, clippy::cast_possible_wrap)]
    pub fn erased_cells(&self, source_id: usize) -> Vec<i32> {
        let Some(b) = self.boxes.get(source_id) else {
            return Vec::new();
        };
        if let Some(g) = &b.active {
            let [dx, dy, dz] = g.dims;
            let mut out = Vec::new();
            for ly in 0..dy {
                for lz in 0..dz {
                    for lx in 0..dx {
                        if g.cells[(ly * dz + lz) * dx + lx] == 1 {
                            out.extend_from_slice(&[
                                g.origin.x + lx as i32,
                                g.origin.y + ly as i32,
                                g.origin.z + lz as i32,
                            ]);
                        }
                    }
                }
            }
            return out;
        }
        if b.completely_removed {
            let (origin, [dx, dy, dz]) = self.box_grid_extents(b.min, b.max);
            let mut out = Vec::with_capacity(dx * dy * dz * 3);
            for ly in 0..dy {
                for lz in 0..dz {
                    for lx in 0..dx {
                        out.extend_from_slice(&[
                            origin.x + lx as i32,
                            origin.y + ly as i32,
                            origin.z + lz as i32,
                        ]);
                    }
                }
            }
            return out;
        }
        Vec::new()
    }

    /// Cell coordinates `[gx, gy, gz, ...]` erased from `source_id` by the most recent carve.
    #[must_use]
    pub fn newly_erased_cells(&self, source_id: usize) -> &[i32] {
        self.last_newly_erased
            .get(&source_id)
            .map_or(&[], Vec::as_slice)
    }

    /// ALL global grid cells `[gx, gy, gz, ...]` fully cleared by the most recent carve brush,
    /// INCLUDING empty air cells next to facades/decorations PLUS all removed cells of
    /// detached structural clusters.
    #[must_use]
    pub fn newly_carved_cells(&self) -> &[i32] {
        &self.last_newly_carved
    }

    /// Sparse `8x8x8` bitmask deltas for partially carved global coarse cells touched by the most
    /// recent carve: repeated 19-`i32` records `[gx, gy, gz, word0, ..., word15]` in sorted
    /// `(gy, gz, gx)` order (`erased = 1` at bit `sx + 8 * (sz + 8 * sy)`, 32 bits per word).
    /// All-ones (`-1` x 16) marks a previously partial page that transitioned to fully cleared.
    #[must_use]
    pub fn newly_refined_cells(&self) -> &[i32] {
        &self.last_newly_refined
    }

    /// Opt-in bounded last-carve point samples of real newly erased material quantized onto the
    /// exact global `cell_size / 100` lattice (`7.5 mm` when `cell_size = 0.75 m`), returning flat
    /// `[px, py, pz, nx, ny, nz, source_id, ...]` (`7` floats per grain, zero `/100` world allocation).
    /// Strictly clipped to exact solid bounds, brush, and bedrock, with unit normals pointing out
    /// into the cavity, preferring surviving freshly exposed edges on through-cuts and distributing
    /// deterministically across sources and directions. Returns empty on empty/repeated carves.
    #[inline(never)]
    #[must_use]
    #[allow(
        clippy::cast_possible_truncation,
        clippy::cast_precision_loss,
        clippy::cast_sign_loss,
        clippy::too_many_lines
    )]
    pub fn newly_fractured_grains(&self, limit: u32) -> Vec<f32> {
        let cap = (limit as usize).min(1024);
        if cap == 0 || self.last_erased_bricks.is_empty() {
            return Vec::new();
        }
        let Some((brush, blast_origin)) = self.last_brush else {
            return Vec::new();
        };

        const DIR_NORMALS: [Vec3; 6] = [
            Vec3::X,
            Vec3::NEG_X,
            Vec3::Y,
            Vec3::NEG_Y,
            Vec3::Z,
            Vec3::NEG_Z,
        ];
        const NEG_OFFSETS: [(i32, i32, i32); 6] = [
            (-1, 0, 0),
            (1, 0, 0),
            (0, -1, 0),
            (0, 1, 0),
            (0, 0, -1),
            (0, 0, 1),
        ];

        #[inline]
        fn mix32(mut x: u32) -> u32 {
            x ^= x >> 16;
            x = x.wrapping_mul(0x7FEB_352D);
            x ^= x >> 15;
            x = x.wrapping_mul(0x846C_A68B);
            x ^ (x >> 16)
        }

        let cs = self.cell_size;
        let bedrock_y = self.bedrock_y;

        // Partition contiguous per-source ranges (Pass 2 records in ascending `source_id` order).
        let mut src_ranges: Vec<(usize, usize, usize)> = Vec::new();
        {
            let mut start = 0_usize;
            while start < self.last_erased_bricks.len() {
                let sid = self.last_erased_bricks[start].0;
                let mut end = start + 1;
                while end < self.last_erased_bricks.len() && self.last_erased_bricks[end].0 == sid {
                    end += 1;
                }
                src_ranges.push((sid as usize, start, end));
                start = end;
            }
        }
        let n_sources = src_ranges.len();
        if n_sources == 0 {
            return Vec::new();
        }

        // Single flat candidate buffer indexed by bucket `(s * 6 + d) * 2 + is_fb`
        // avoids `Vec<Vec<...>>` nested allocation and drop codegen.
        type GrainCand = (u32, u32, [i32; 3], [f32; 7]);
        let n_buckets = n_sources * 12;
        let mut cands: Vec<GrainCand> = Vec::new();
        let mut bucket_counts = vec![0_u16; n_buckets];
        let mut has_rim = vec![false; n_sources];
        let max_per_bucket = (cap / (n_sources * 2).max(1)).clamp(8, 36) as u16;

        for (s_idx, &(sid, start, end)) in src_ranges.iter().enumerate() {
            let Some(b) = self.boxes.get(sid) else {
                continue;
            };
            let bmin = b.min;
            let bmax = b.max;
            let slice = &self.last_erased_bricks[start..end];
            let n_bricks = slice.len();
            let samples_per_micro = if n_bricks <= 6 {
                6_u32
            } else if n_bricks <= 24 {
                3_u32
            } else {
                1_u32
            };
            let max_micro_per_dir = if n_bricks <= 12 {
                8_usize
            } else if n_bricks <= 64 {
                3_usize
            } else {
                2_usize
            };

            let mut rim_total = 0_usize;
            // 1) Collect Priority-1 surviving freshly exposed rim edge samples when source survives.
            if !b.completely_removed
                && let Some(grid) = b.active.as_ref()
            {
                let [dx, dy, dz] = grid.dims;
                let stride_z = dx;
                let stride_y = dx * dz;
                let mut rim_brick_indices: Vec<usize> = Vec::new();
                for (bi, &(_, g, _)) in slice.iter().enumerate() {
                    let lx = g.x - grid.origin.x;
                    let ly = g.y - grid.origin.y;
                    let lz = g.z - grid.origin.z;
                    if lx < 0
                        || ly < 0
                        || lz < 0
                        || (lx as usize) >= dx
                        || (ly as usize) >= dy
                        || (lz as usize) >= dz
                    {
                        continue;
                    }
                    let (lx, ly, lz) = (lx as usize, ly as usize, lz as usize);
                    let idx = grid.idx(lx, ly, lz);
                    let cell = grid.cells[idx];
                    if cell == 3
                        || (lx > 0 && grid.cells[idx - 1] != 1)
                        || (lx + 1 < dx && grid.cells[idx + 1] != 1)
                        || (ly > 0 && grid.cells[idx - stride_y] != 1)
                        || (ly + 1 < dy && grid.cells[idx + stride_y] != 1)
                        || (lz > 0 && grid.cells[idx - stride_z] != 1)
                        || (lz + 1 < dz && grid.cells[idx + stride_z] != 1)
                    {
                        rim_brick_indices.push(bi);
                    }
                }
                let n_rim = rim_brick_indices.len();
                let visit_cap = n_rim.min(256);
                for k in 0..visit_cap {
                    let bi = rim_brick_indices[(k * n_rim) / visit_cap];
                    let (_, g, new_bits) = slice[bi];
                    let lx = (g.x - grid.origin.x) as usize;
                    let ly = (g.y - grid.origin.y) as usize;
                    let lz = (g.z - grid.origin.z) as usize;
                    let idx = grid.idx(lx, ly, lz);
                    let cell = grid.cells[idx];
                    let solid_here = if cell == 1 {
                        BRICK_EMPTY
                    } else {
                        grid.solid_brick_at(bmin, bmax, cs, idx, lx, ly, lz)
                    };
                    let base_hash = mix32(
                        (sid as u32).wrapping_mul(0x9E37_79B9)
                            ^ (g.x as u32).wrapping_mul(0x85EB_CA6B)
                            ^ (g.y as u32).wrapping_mul(0xC2B2_AE35)
                            ^ (g.z as u32).wrapping_mul(0x27D4_EB2F),
                    );
                    for (dir, &(dlx, dly, dlz)) in NEG_OFFSETS.iter().enumerate() {
                        let bk = (s_idx * 6 + dir) * 2;
                        if bucket_counts[bk] >= max_per_bucket * 2 {
                            continue;
                        }
                        let mut rim_mask = BRICK_EMPTY;
                        if cell == 3 {
                            for sy in 0..8 {
                                rim_mask[sy] = match dir {
                                    0 => (solid_here[sy] << 1) & 0xFEFE_FEFE_FEFE_FEFE,
                                    1 => (solid_here[sy] >> 1) & 0x7F7F_7F7F_7F7F_7F7F,
                                    2 => {
                                        if sy > 0 {
                                            solid_here[sy - 1]
                                        } else {
                                            0
                                        }
                                    }
                                    3 => {
                                        if sy < 7 {
                                            solid_here[sy + 1]
                                        } else {
                                            0
                                        }
                                    }
                                    4 => solid_here[sy] << 8,
                                    _ => solid_here[sy] >> 8,
                                } & new_bits[sy];
                            }
                        }
                        let nlx = lx as i32 + dlx;
                        let nly = ly as i32 + dly;
                        let nlz = lz as i32 + dlz;
                        if nlx >= 0
                            && nly >= 0
                            && nlz >= 0
                            && (nlx as usize) < dx
                            && (nly as usize) < dy
                            && (nlz as usize) < dz
                        {
                            let nidx = grid.idx(nlx as usize, nly as usize, nlz as usize);
                            if grid.cells[nidx] != 1 {
                                let nb_solid = grid.solid_brick_at(
                                    bmin,
                                    bmax,
                                    cs,
                                    nidx,
                                    nlx as usize,
                                    nly as usize,
                                    nlz as usize,
                                );
                                let nb_face = face_slice(&nb_solid, dir);
                                if nb_face != 0 {
                                    let mut border = BRICK_EMPTY;
                                    or_face_slice(&mut border, dir ^ 1, nb_face);
                                    for sy in 0..8 {
                                        rim_mask[sy] |= border[sy] & new_bits[sy];
                                    }
                                }
                            }
                        }
                        if brick_is_empty(&rim_mask) {
                            continue;
                        }
                        let mut picked = 0_usize;
                        let dh = mix32(base_hash ^ ((dir as u32 + 1).wrapping_mul(0x517C_C1B7)));
                        let y_start = (dh as usize) & 7;
                        let n = DIR_NORMALS[dir];
                        for dy_off in 0..8 {
                            if picked >= max_micro_per_dir {
                                break;
                            }
                            let sy = (y_start + dy_off) & 7;
                            let mut lane = rim_mask[sy];
                            while lane != 0 && picked < max_micro_per_dir {
                                let rot = mix32(dh ^ ((sy as u32) << 8) ^ (picked as u32)) & 63;
                                let bit =
                                    ((lane.rotate_right(rot).trailing_zeros() + rot) & 63) as usize;
                                lane &= !(1_u64 << bit);
                                let sx = bit & 7;
                                let sz = bit >> 3;
                                let mut emitted_here = false;
                                for rep in 0..samples_per_micro {
                                    let seed = mix32(
                                        dh ^ ((sy as u32) << 16)
                                            ^ ((bit as u32) << 8)
                                            ^ rep.wrapping_mul(0x9E37_79B9),
                                    );
                                    if let Some((p, key)) = sample_grain_in_micro(
                                        g,
                                        sx,
                                        sy,
                                        sz,
                                        cs,
                                        bmin,
                                        bmax,
                                        bedrock_y,
                                        brush,
                                        Some(dir),
                                        seed,
                                    ) {
                                        cands.push((
                                            bk as u32,
                                            seed,
                                            key,
                                            [p.x, p.y, p.z, n.x, n.y, n.z, sid as f32],
                                        ));
                                        bucket_counts[bk] = bucket_counts[bk].saturating_add(1);
                                        rim_total += 1;
                                        has_rim[s_idx] = true;
                                        emitted_here = true;
                                    }
                                }
                                if emitted_here {
                                    picked += 1;
                                }
                            }
                        }
                    }
                }
            }

            // 2) Collect Priority-2 fallback samples ONLY when rim evidence is scarce.
            if rim_total < cap / n_sources.max(1) {
                let visit_cap = n_bricks.min(96);
                for k in 0..visit_cap {
                    let (_, g, new_bits) = slice[(k * n_bricks) / visit_cap];
                    if brick_is_empty(&new_bits) {
                        continue;
                    }
                    let base_hash = mix32(
                        (sid as u32).wrapping_mul(0x9E37_79B9)
                            ^ (g.x as u32).wrapping_mul(0x85EB_CA6B)
                            ^ (g.y as u32).wrapping_mul(0xC2B2_AE35)
                            ^ (g.z as u32).wrapping_mul(0x27D4_EB2F),
                    );
                    let mut shell = BRICK_EMPTY;
                    for sy in 0..8 {
                        let s = new_bits[sy];
                        if s == 0 {
                            continue;
                        }
                        let inner_x =
                            ((s << 1) & 0xFEFE_FEFE_FEFE_FEFE) & ((s >> 1) & 0x7F7F_7F7F_7F7F_7F7F);
                        let inner_z = (s << 8) & (s >> 8);
                        let inner_y = if sy > 0 && sy < 7 {
                            new_bits[sy - 1] & new_bits[sy + 1]
                        } else {
                            0
                        };
                        shell[sy] = s & !(inner_x & inner_z & inner_y);
                    }
                    let src_mask = if brick_is_empty(&shell) {
                        new_bits
                    } else {
                        shell
                    };
                    let mut picked = 0_usize;
                    let y_start = (base_hash as usize) & 7;
                    for dy_off in 0..8 {
                        if picked >= 4 {
                            break;
                        }
                        let sy = (y_start + dy_off) & 7;
                        let mut lane = src_mask[sy];
                        while lane != 0 && picked < 4 {
                            let rot = mix32(base_hash ^ ((sy as u32) << 8) ^ (picked as u32)) & 63;
                            let bit =
                                ((lane.rotate_right(rot).trailing_zeros() + rot) & 63) as usize;
                            lane &= !(1_u64 << bit);
                            let sx = bit & 7;
                            let sz = bit >> 3;
                            for rep in 0..samples_per_micro.min(3) {
                                let seed = mix32(
                                    base_hash
                                        ^ ((sy as u32) << 16)
                                        ^ ((bit as u32) << 8)
                                        ^ rep.wrapping_mul(0x632B_E59B),
                                );
                                if let Some((p, key)) = sample_grain_in_micro(
                                    g, sx, sy, sz, cs, bmin, bmax, bedrock_y, brush, None, seed,
                                ) {
                                    let mut n = (brush.cavity_target(p) - p).normalize_or_zero();
                                    if n.length_squared() < 0.5 {
                                        n = (blast_origin - p).normalize_or_zero();
                                    }
                                    if n.length_squared() < 0.5 {
                                        n = Vec3::Y;
                                    }
                                    let ax = n.x.abs();
                                    let ay = n.y.abs();
                                    let az = n.z.abs();
                                    let db = if ax >= ay && ax >= az {
                                        usize::from(n.x < 0.0)
                                    } else if ay >= az {
                                        2 + usize::from(n.y < 0.0)
                                    } else {
                                        4 + usize::from(n.z < 0.0)
                                    };
                                    let bk = (s_idx * 6 + db) * 2 + 1;
                                    cands.push((
                                        bk as u32,
                                        seed,
                                        key,
                                        [p.x, p.y, p.z, n.x, n.y, n.z, sid as f32],
                                    ));
                                    bucket_counts[bk] = bucket_counts[bk].saturating_add(1);
                                }
                            }
                            picked += 1;
                        }
                    }
                }
            }
        }

        // Group candidates by `(bucket, hash, key)` via compact shellsort (zero driftsort bloat!).
        let cn = cands.len();
        const GAPS: [usize; 7] = [301, 132, 57, 23, 10, 4, 1];
        for &gap in &GAPS {
            if gap >= cn {
                continue;
            }
            for i in gap..cn {
                let mut j = i;
                while j >= gap
                    && (cands[j - gap].0, cands[j - gap].1, cands[j - gap].2)
                        > (cands[j].0, cands[j].1, cands[j].2)
                {
                    cands.swap(j - gap, j);
                    j -= gap;
                }
            }
        }

        let mut b_cur = vec![0_usize; n_buckets];
        let mut b_end = vec![0_usize; n_buckets];
        {
            let mut off = 0_usize;
            for (bk, &cnt) in bucket_counts.iter().enumerate() {
                b_cur[bk] = off;
                off += usize::from(cnt);
                b_end[bk] = off;
            }
        }

        let mut out = Vec::with_capacity(cap * 7);
        let mut emitted_keys: Vec<[i32; 3]> = Vec::with_capacity(cap);
        for pass in 0..2 {
            let mut round = 0_usize;
            while emitted_keys.len() < cap {
                let mut progressed = false;
                for d_off in 0..6 {
                    if emitted_keys.len() >= cap {
                        break;
                    }
                    for (s, &s_has_rim) in has_rim.iter().enumerate() {
                        if emitted_keys.len() >= cap {
                            break;
                        }
                        let d = (d_off + s + round) % 6;
                        if pass == 1 && !s_has_rim {
                            continue;
                        }
                        let is_fb =
                            usize::from((pass == 0 && !s_has_rim) || (pass == 1 && s_has_rim));
                        let bk = (s * 6 + d) * 2 + is_fb;
                        while b_cur[bk] < b_end[bk] {
                            let c = &cands[b_cur[bk]];
                            b_cur[bk] += 1;
                            if !emitted_keys.contains(&c.2) {
                                emitted_keys.push(c.2);
                                out.extend_from_slice(&c.3);
                                progressed = true;
                                break;
                            }
                        }
                    }
                }
                if !progressed {
                    break;
                }
                round += 1;
            }
        }

        out
    }

    /// Number of microvoxels (or coarse cells when `refinement == 1`) removed from `source_id`
    /// during the most recent carve, including additional cuts inside previously partial cells.
    #[must_use]
    pub fn newly_erased_micro_count(&self, source_id: usize) -> u32 {
        self.last_newly_erased_micro
            .get(source_id)
            .copied()
            .unwrap_or(0)
    }

    /// Current count of live sparse partial coarse-cell pages in the global mask.
    #[must_use]
    pub fn refined_page_count(&self) -> usize {
        self.global_refined.len()
    }

    /// Mask metadata `[origin_gx, origin_gy, origin_gz, dim_x, dim_y, dim_z]` for an activated or removed box.
    #[must_use]
    #[allow(clippy::cast_possible_truncation, clippy::cast_possible_wrap)]
    pub fn box_mask_meta(&self, source_id: usize) -> Option<[i32; 6]> {
        let b = self.boxes.get(source_id)?;
        if let Some(g) = b.active.as_ref() {
            return Some([
                g.origin.x,
                g.origin.y,
                g.origin.z,
                g.dims[0] as i32,
                g.dims[1] as i32,
                g.dims[2] as i32,
            ]);
        }
        if b.completely_removed {
            let (origin, dims) = self.box_grid_extents(b.min, b.max);
            return Some([
                origin.x,
                origin.y,
                origin.z,
                dims[0] as i32,
                dims[1] as i32,
                dims[2] as i32,
            ]);
        }
        None
    }

    /// Binary erased mask (`1 = erased`, `0 = solid`, length `dim_x * dim_y * dim_z`) for shader discard.
    #[must_use]
    pub fn box_erased_mask(&self, source_id: usize) -> Vec<u8> {
        let Some(b) = self.boxes.get(source_id) else {
            return Vec::new();
        };
        if let Some(g) = b.active.as_ref() {
            return g.cells.iter().map(|&c| u8::from(c == 1)).collect();
        }
        if b.completely_removed {
            let (_, [dx, dy, dz]) = self.box_grid_extents(b.min, b.max);
            return vec![1_u8; dx * dy * dz];
        }
        Vec::new()
    }

    /// True if all solid cells of `source_id` have been removed or detached.
    #[must_use]
    pub fn is_completely_removed(&self, source_id: usize) -> bool {
        self.boxes
            .get(source_id)
            .is_some_and(|b| b.completely_removed)
    }

    /// All `source_id`s that have been completely removed.
    #[must_use]
    #[allow(clippy::cast_possible_truncation)]
    pub fn removed_ids(&self) -> Vec<u32> {
        self.boxes
            .iter()
            .enumerate()
            .filter_map(|(i, b)| b.completely_removed.then_some(i as u32))
            .collect()
    }

    /// Drain all detached unsupported structural clusters generated since the last call.
    /// Retained cluster meshes remain readable until the next carve (or explicit [`Self::release_cluster_mesh`]).
    pub fn take_detached_clusters(&mut self) -> Vec<DestructionCluster> {
        let out = std::mem::take(&mut self.pending_clusters);
        for c in &out {
            self.drained_cluster_ids.push(c.id);
        }
        out
    }

    /// Explicitly release a retained detached cluster mesh after uploading it to the GPU.
    pub fn release_cluster_mesh(&mut self, cluster_id: u32) {
        self.retained_cluster_meshes.remove(&cluster_id);
        self.retained_cluster_voxels.remove(&cluster_id);
    }

    /// Clear the scratch buffer held for the most recent [`Self::fracture_cluster`] call.
    pub fn clear_fracture_cache(&mut self) {
        self.last_fracture = FracturedCluster::default();
    }

    /// Opt-in fracture splitter for large detached clusters: partitions the cluster's voxels into
    /// `1..=6` deterministic 6-connected sealed sub-pieces and builds ONE combined render mesh
    /// with the exact same `8`-float vertex layout (`[px, py, pz, nx, ny, nz, u, v]`), original
    /// exterior positions/normals/UVs, sealed internal fracture faces, and a 1-byte per-vertex
    /// piece ID (`0..piece_count-1`).
    ///
    /// Leaves raycasts, residual boxes, cut faces, edit logs, and detached island counts untouched.
    pub fn fracture_cluster(
        &mut self,
        cluster_id: u32,
        target_pieces: Option<u32>,
        seed: Option<u32>,
    ) -> Option<&FracturedCluster> {
        let rv = self.retained_cluster_voxels.get(&cluster_id)?.clone();
        if rv.cells.is_empty() {
            return None;
        }
        let n = rv.cells.len();
        let requested = match target_pieces {
            Some(req) => req.clamp(1, 6) as usize,
            None => {
                if n < 8 {
                    1
                } else if n <= 48 {
                    3
                } else if n <= 160 {
                    4
                } else if n <= 480 {
                    5
                } else {
                    6
                }
            }
        };
        let piece_count = requested.min(n).max(1);

        let mut min_x = usize::MAX;
        let mut min_y = usize::MAX;
        let mut min_z = usize::MAX;
        let mut max_x = 0_usize;
        let mut max_y = 0_usize;
        let mut max_z = 0_usize;
        for &[lx, ly, lz] in &rv.cells {
            let (lx, ly, lz) = (lx as usize, ly as usize, lz as usize);
            min_x = min_x.min(lx);
            min_y = min_y.min(ly);
            min_z = min_z.min(lz);
            max_x = max_x.max(lx);
            max_y = max_y.max(ly);
            max_z = max_z.max(lz);
        }
        let sx = max_x - min_x + 1;
        let sy = max_y - min_y + 1;
        let sz = max_z - min_z + 1;
        let oidx = |x: usize, y: usize, z: usize| (y * sz + z) * sx + x;

        let cs = self.cell_size;
        let mut occ_idx = vec![-1_i32; sx * sy * sz];
        let mut bounds_local: Vec<(Vec3, Vec3)> = Vec::with_capacity(n);
        let mut cell_centers: Vec<Vec3> = Vec::with_capacity(n);
        let mut cell_vols: Vec<f32> = Vec::with_capacity(n);
        let mut cmin_all = Vec3::splat(f32::INFINITY);
        let mut cmax_all = Vec3::splat(f32::NEG_INFINITY);

        for (i, &[lx, ly, lz]) in rv.cells.iter().enumerate() {
            let x = lx as usize - min_x;
            let y = ly as usize - min_y;
            let z = lz as usize - min_z;
            occ_idx[oidx(x, y, z)] = i as i32;
            let gx = (rv.origin.x + lx as i32) as f32;
            let gy = (rv.origin.y + ly as i32) as f32;
            let gz = (rv.origin.z + lz as i32) as f32;
            let mn = Vec3::new(
                (gx * cs).max(rv.box_min.x),
                (gy * cs).max(rv.box_min.y),
                (gz * cs).max(rv.box_min.z),
            );
            let mx = Vec3::new(
                ((gx + 1.0) * cs).min(rv.box_max.x),
                ((gy + 1.0) * cs).min(rv.box_max.y),
                ((gz + 1.0) * cs).min(rv.box_max.z),
            );
            let p0 = mn - rv.center;
            let p1 = mx - rv.center;
            let sz_v = (mx - mn).max(Vec3::splat(1e-3));
            let vol = sz_v.x * sz_v.y * sz_v.z;
            let mid = (p0 + p1) * 0.5;
            cmin_all = cmin_all.min(p0);
            cmax_all = cmax_all.max(p1);
            bounds_local.push((p0, p1));
            cell_centers.push(mid);
            cell_vols.push(vol);
        }

        let splitmix32 = |mut x: u32| -> u32 {
            x = x.wrapping_add(0x9e37_79b9);
            x = (x ^ (x >> 16)).wrapping_mul(0x85eb_ca6b);
            x = (x ^ (x >> 13)).wrapping_mul(0xc2b2_ae35);
            x ^ (x >> 16)
        };
        let hash01 =
            |v: u32| -> f32 { (splitmix32(v) & 0x00ff_ffff) as f32 * (1.0 / 16_777_216.0) };
        // Derive the fracture seed strictly from cluster-invariant geometry + source_id + explicit
        // seed (never transient `cluster_id`), so identical detached clusters produce bit-identical
        // fracture patterns across worlds, replays, and discovery orders.
        let gmin_x = (rv.origin.x + min_x as i32) as u32;
        let gmin_y = (rv.origin.y + min_y as i32) as u32;
        let gmin_z = (rv.origin.z + min_z as i32) as u32;
        let gmax_x = (rv.origin.x + max_x as i32) as u32;
        let gmax_y = (rv.origin.y + max_y as i32) as u32;
        let gmax_z = (rv.origin.z + max_z as i32) as u32;
        let geom_hash = splitmix32(
            rv.source_id.wrapping_mul(0x9e37_79b9)
                ^ (n as u32).wrapping_mul(0x85eb_ca6b)
                ^ splitmix32(gmin_x ^ gmin_y.rotate_left(11) ^ gmin_z.rotate_left(22))
                ^ splitmix32(gmax_x ^ gmax_y.rotate_left(7) ^ gmax_z.rotate_left(17))
                    .wrapping_mul(0xc2b2_ae35),
        );
        let base_seed = splitmix32(geom_hash ^ seed.unwrap_or(0).wrapping_mul(0x7feb_352d));

        let mut piece_of = vec![0_u8; n];
        if piece_count > 1 {
            // Pick `piece_count` well-separated seeds via deterministic jittered farthest-point sampling,
            // starting near an extremity along the cluster's longest world axis.
            let span = (cmax_all - cmin_all).max(Vec3::splat(1e-4));
            let major_axis = if span.x >= span.y && span.x >= span.z {
                0
            } else if span.y >= span.z {
                1
            } else {
                2
            };
            let axis_val = |p: Vec3| match major_axis {
                0 => p.x,
                1 => p.y,
                _ => p.z,
            };
            let mut seed0 = 0_usize;
            let mut best0 = f32::NEG_INFINITY;
            for (i, &c) in cell_centers.iter().enumerate() {
                let jitter = (hash01(base_seed ^ (i as u32).wrapping_mul(0x27d4_eb2d)) - 0.5)
                    * (span[major_axis] * 0.12);
                let score = axis_val(c) + jitter;
                if score > best0 {
                    best0 = score;
                    seed0 = i;
                }
            }
            let mut seeds: Vec<usize> = Vec::with_capacity(piece_count);
            seeds.push(seed0);
            let mut last_seed = seed0;
            let mut min_d2 = vec![f32::INFINITY; n];
            while seeds.len() < piece_count {
                let last_c = cell_centers[last_seed];
                for (i, &c) in cell_centers.iter().enumerate() {
                    let d2 = c.distance_squared(last_c);
                    if d2 < min_d2[i] {
                        min_d2[i] = d2;
                    }
                }
                let s_salt = base_seed ^ (seeds.len() as u32).wrapping_mul(0x1656_67b1);
                let mut best_i = 0_usize;
                let mut best_score = -1.0_f32;
                for (i, &d2) in min_d2.iter().enumerate() {
                    if d2 <= 0.0 && seeds.contains(&i) {
                        continue;
                    }
                    let jitter =
                        0.82 + 0.36 * hash01(s_salt ^ (i as u32).wrapping_mul(0x27d4_eb2d));
                    let score = d2 * jitter;
                    if score > best_score {
                        best_score = score;
                        best_i = i;
                    }
                }
                last_seed = best_i;
                seeds.push(best_i);
            }

            // Grow `piece_count` strictly 6-connected regions via deterministic jittered Dijkstra.
            piece_of.fill(u8::MAX);
            let mut heap: BinaryHeap<Reverse<(u32, usize, u8)>> =
                BinaryHeap::with_capacity(n.min(4096));
            for (pid, &s_idx) in seeds.iter().enumerate() {
                heap.push(Reverse((0, s_idx, pid as u8)));
            }
            while let Some(Reverse((dist_q, u, pid))) = heap.pop() {
                if piece_of[u] != u8::MAX {
                    continue;
                }
                piece_of[u] = pid;
                let [lx, ly, lz] = rv.cells[u];
                let x = lx as usize - min_x;
                let y = ly as usize - min_y;
                let z = lz as usize - min_z;
                let mut try_push = |nx: usize, ny: usize, nz: usize| {
                    let v = occ_idx[oidx(nx, ny, nz)];
                    if v >= 0 {
                        let vu = v as usize;
                        if piece_of[vu] == u8::MAX {
                            let h = splitmix32(
                                base_seed
                                    ^ (vu as u32).wrapping_mul(0x9e37_79b9)
                                    ^ u32::from(pid).wrapping_mul(0x517c_c1b7),
                            );
                            let step = 100 + (h % 95);
                            heap.push(Reverse((dist_q.saturating_add(step), vu, pid)));
                        }
                    }
                };
                if x > 0 {
                    try_push(x - 1, y, z);
                }
                if x + 1 < sx {
                    try_push(x + 1, y, z);
                }
                if y > 0 {
                    try_push(x, y - 1, z);
                }
                if y + 1 < sy {
                    try_push(x, y + 1, z);
                }
                if z > 0 {
                    try_push(x, y, z - 1);
                }
                if z + 1 < sz {
                    try_push(x, y, z + 1);
                }
            }
            // Defensive fallback if any cell remained unassigned.
            for (i, slot) in piece_of.iter_mut().enumerate() {
                if *slot == u8::MAX {
                    let mut best_p = 0_u8;
                    let mut best_d = f32::INFINITY;
                    let c = cell_centers[i];
                    for (pid, &s_idx) in seeds.iter().enumerate() {
                        let d = c.distance_squared(cell_centers[s_idx]);
                        if d < best_d {
                            best_d = d;
                            best_p = pid as u8;
                        }
                    }
                    *slot = best_p;
                }
            }
        }

        // Build per-voxel piece grid (`0 = empty`, `1..=piece_count = piece_id + 1`).
        let mut piece_grid = vec![0_u8; sx * sy * sz];
        for (i, &[lx, ly, lz]) in rv.cells.iter().enumerate() {
            piece_grid[oidx(
                lx as usize - min_x,
                ly as usize - min_y,
                lz as usize - min_z,
            )] = piece_of[i] + 1;
        }

        // Compute per-piece physical properties (center, half_extents, mass_fraction, impulse_dir).
        let mut p_voxels = vec![0_u32; piece_count];
        let mut p_vol = vec![0.0_f32; piece_count];
        let mut p_wcenter = vec![Vec3::ZERO; piece_count];
        let mut p_min = vec![Vec3::splat(f32::INFINITY); piece_count];
        let mut p_max = vec![Vec3::splat(f32::NEG_INFINITY); piece_count];
        let mut total_vol = 0.0_f32;
        for i in 0..n {
            let pid = piece_of[i] as usize;
            let vol = cell_vols[i];
            let (p0, p1) = bounds_local[i];
            p_voxels[pid] += 1;
            p_vol[pid] += vol;
            total_vol += vol;
            p_wcenter[pid] += cell_centers[i] * vol;
            p_min[pid] = p_min[pid].min(p0);
            p_max[pid] = p_max[pid].max(p1);
        }
        let inv_total_vol = 1.0 / total_vol.max(1e-5);
        let mut pieces = Vec::with_capacity(piece_count);
        for pid in 0..piece_count {
            let pc = p_wcenter[pid] / p_vol[pid].max(1e-5);
            let phe = ((p_max[pid] - p_min[pid]) * 0.5).max(Vec3::splat(0.05));
            let impulse = (pc + Vec3::new(0.0, 0.25, 0.0)).normalize_or_zero();
            pieces.push(FracturedPieceInfo {
                piece_id: pid as u8,
                voxel_count: p_voxels[pid],
                center: pc,
                half_extents: phe,
                mass_fraction: p_vol[pid] * inv_total_vol,
                impulse_dir: impulse,
            });
        }

        // Pass 1: count all exterior + sealed internal fracture faces.
        let mut total_faces = 0_usize;
        for (i, &[lx, ly, lz]) in rv.cells.iter().enumerate() {
            let x = lx as usize - min_x;
            let y = ly as usize - min_y;
            let z = lz as usize - min_z;
            let my_val = piece_of[i] + 1;
            if x + 1 >= sx || piece_grid[oidx(x + 1, y, z)] != my_val {
                total_faces += 1;
            }
            if x == 0 || piece_grid[oidx(x - 1, y, z)] != my_val {
                total_faces += 1;
            }
            if y + 1 >= sy || piece_grid[oidx(x, y + 1, z)] != my_val {
                total_faces += 1;
            }
            if y == 0 || piece_grid[oidx(x, y - 1, z)] != my_val {
                total_faces += 1;
            }
            if z + 1 >= sz || piece_grid[oidx(x, y, z + 1)] != my_val {
                total_faces += 1;
            }
            if z == 0 || piece_grid[oidx(x, y, z - 1)] != my_val {
                total_faces += 1;
            }
        }

        // Pass 2: emit single combined render mesh with exact same 8-float vertex format + 1B piece_id.
        let mut verts = Vec::with_capacity(total_faces * 32);
        let mut idxs = Vec::with_capacity(total_faces * 6);
        let mut piece_ids = Vec::with_capacity(total_faces * 4);
        let mut is_fracture_face = Vec::with_capacity(total_faces * 4);
        let mut emit =
            |pid: u8, frac: u8, dir: usize, plane: f32, u0: f32, u1: f32, v0: f32, v1: f32| {
                emit_quad(&mut verts, &mut idxs, dir, plane, u0, u1, v0, v1);
                piece_ids.extend_from_slice(&[pid, pid, pid, pid]);
                is_fracture_face.extend_from_slice(&[frac, frac, frac, frac]);
            };

        for (i, &[lx, ly, lz]) in rv.cells.iter().enumerate() {
            let x = lx as usize - min_x;
            let y = ly as usize - min_y;
            let z = lz as usize - min_z;
            let pid = piece_of[i];
            let my_val = pid + 1;
            let (p0, p1) = bounds_local[i];

            let nb_px = if x + 1 < sx {
                piece_grid[oidx(x + 1, y, z)]
            } else {
                0
            };
            if nb_px != my_val {
                emit(pid, u8::from(nb_px != 0), 0, p1.x, p0.z, p1.z, p0.y, p1.y);
            }
            let nb_nx = if x > 0 {
                piece_grid[oidx(x - 1, y, z)]
            } else {
                0
            };
            if nb_nx != my_val {
                emit(pid, u8::from(nb_nx != 0), 1, p0.x, p0.z, p1.z, p0.y, p1.y);
            }
            let nb_py = if y + 1 < sy {
                piece_grid[oidx(x, y + 1, z)]
            } else {
                0
            };
            if nb_py != my_val {
                emit(pid, u8::from(nb_py != 0), 2, p1.y, p0.x, p1.x, p0.z, p1.z);
            }
            let nb_ny = if y > 0 {
                piece_grid[oidx(x, y - 1, z)]
            } else {
                0
            };
            if nb_ny != my_val {
                emit(pid, u8::from(nb_ny != 0), 3, p0.y, p0.x, p1.x, p0.z, p1.z);
            }
            let nb_pz = if z + 1 < sz {
                piece_grid[oidx(x, y, z + 1)]
            } else {
                0
            };
            if nb_pz != my_val {
                emit(pid, u8::from(nb_pz != 0), 4, p1.z, p0.x, p1.x, p0.y, p1.y);
            }
            let nb_nz = if z > 0 {
                piece_grid[oidx(x, y, z - 1)]
            } else {
                0
            };
            if nb_nz != my_val {
                emit(pid, u8::from(nb_nz != 0), 5, p0.z, p0.x, p1.x, p0.y, p1.y);
            }
        }

        self.last_fracture = FracturedCluster {
            cluster_id,
            pieces,
            vertices: verts,
            indices: idxs,
            piece_ids,
            is_fracture_face,
        };
        Some(&self.last_fracture)
    }

    /// Access the most recent [`Self::fracture_cluster`] interleaved vertices (`8` floats/vert).
    #[must_use]
    pub fn fractured_cluster_vertices(&self) -> &[f32] {
        &self.last_fracture.vertices
    }

    /// Access the most recent [`Self::fracture_cluster`] triangle indices.
    #[must_use]
    pub fn fractured_cluster_indices(&self) -> &[u32] {
        &self.last_fracture.indices
    }

    /// Access the most recent [`Self::fracture_cluster`] per-vertex piece IDs (`0..piece_count-1`).
    #[must_use]
    pub fn fractured_cluster_piece_ids(&self) -> &[u8] {
        &self.last_fracture.piece_ids
    }

    /// Access the most recent [`Self::fracture_cluster`] per-vertex fracture-face mask
    /// (`0 = original exterior/facade`, `1 = newly exposed internal fracture seam`).
    #[must_use]
    pub fn fractured_cluster_is_fracture_face(&self) -> &[u8] {
        &self.last_fracture.is_fracture_face
    }

    /// Number of cluster meshes currently retained in memory (for tests/telemetry).
    #[must_use]
    pub fn retained_cluster_mesh_count(&self) -> usize {
        self.retained_cluster_meshes.len()
    }

    /// Access retained interleaved vertices (`8` floats/vert) for a detached cluster by ID.
    #[must_use]
    pub fn detached_cluster_vertices(&self, cluster_id: u32) -> &[f32] {
        self.retained_cluster_meshes
            .get(&cluster_id)
            .map_or(&[], |(v, _)| v)
    }

    /// Access retained triangle indices for a detached cluster by ID.
    #[must_use]
    pub fn detached_cluster_indices(&self, cluster_id: u32) -> &[u32] {
        self.retained_cluster_meshes
            .get(&cluster_id)
            .map_or(&[], |(_, i)| i)
    }

    /// Raycast against all surviving intact and residual solid AABBs.
    #[must_use]
    #[allow(clippy::cast_possible_truncation)]
    pub fn raycast(&self, origin: Vec3, dir: Vec3, max_dist: f32) -> Option<DestructionRayHit> {
        let len = dir.length();
        if !len.is_finite() || len < 1e-8 || !max_dist.is_finite() || max_dist <= 0.0 {
            return None;
        }
        let d = dir / len;
        let inv = Vec3::new(
            if d.x.abs() > 1e-8 {
                1.0 / d.x
            } else {
                f32::INFINITY
            },
            if d.y.abs() > 1e-8 {
                1.0 / d.y
            } else {
                f32::INFINITY
            },
            if d.z.abs() > 1e-8 {
                1.0 / d.z
            } else {
                f32::INFINITY
            },
        );
        let mut best: Option<DestructionRayHit> = None;
        let mut best_t = max_dist;
        let mut test_aabb = |min: Vec3, max: Vec3, sid: u32| {
            let t1 = (min - origin) * inv;
            let t2 = (max - origin) * inv;
            let tmin_v = t1.min(t2);
            let tmax_v = t1.max(t2);
            let t_enter = tmin_v.x.max(tmin_v.y).max(tmin_v.z);
            let t_exit = tmax_v.x.min(tmax_v.y).min(tmax_v.z);
            if t_exit >= t_enter.max(0.0) && t_enter <= best_t {
                let t_hit = t_enter.max(0.0);
                let normal = if (t_enter - tmin_v.x).abs() < 1e-5 {
                    Vec3::new(-d.x.signum(), 0.0, 0.0)
                } else if (t_enter - tmin_v.y).abs() < 1e-5 {
                    Vec3::new(0.0, -d.y.signum(), 0.0)
                } else {
                    Vec3::new(0.0, 0.0, -d.z.signum())
                };
                best_t = t_hit;
                best = Some(DestructionRayHit {
                    distance: t_hit,
                    position: origin + d * t_hit,
                    normal,
                    source_id: sid,
                });
            }
        };

        for (i, b) in self.boxes.iter().enumerate() {
            if b.completely_removed {
                continue;
            }
            if let Some(g) = &b.active {
                for aabb in g.residual_aabbs.chunks_exact(6) {
                    test_aabb(
                        Vec3::new(aabb[0], aabb[1], aabb[2]),
                        Vec3::new(aabb[3], aabb[4], aabb[5]),
                        i as u32,
                    );
                }
            } else {
                test_aabb(b.min, b.max, i as u32);
            }
        }
        best
    }

    /// Sample highest surviving solid surface Y beneath `max_y` down to `min_y` at `(x, z)`.
    #[must_use]
    pub fn sample_ground_y(&self, x: f32, z: f32, max_y: f32, min_y: f32) -> Option<f32> {
        let mut best: Option<f32> = None;
        let mut consider = |mn_x: f32, mn_y: f32, mn_z: f32, mx_x: f32, mx_y: f32, mx_z: f32| {
            if x >= mn_x
                && x <= mx_x
                && z >= mn_z
                && z <= mx_z
                && mx_y <= max_y + 1e-4
                && mx_y >= min_y
                && mn_y <= max_y
            {
                best = Some(best.map_or(mx_y, |cur| cur.max(mx_y)));
            }
        };
        for b in &self.boxes {
            if b.completely_removed {
                continue;
            }
            if let Some(g) = &b.active {
                for aabb in g.residual_aabbs.chunks_exact(6) {
                    consider(aabb[0], aabb[1], aabb[2], aabb[3], aabb[4], aabb[5]);
                }
            } else {
                consider(b.min.x, b.min.y, b.min.z, b.max.x, b.max.y, b.max.z);
            }
        }
        best
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wall_breach_allows_capsule_walkthrough_and_floor_blast_drops_character() {
        let mut w = VoxelWorld::new(0.5).unwrap();
        // Ground street slab (anchored bedrock + asphalt).
        w.stamp_box(
            Vec3::new(-16.0, -1.0, -16.0),
            Vec3::new(16.0, 0.0, 16.0),
            shibuya_mat::ASPHALT,
            FLAG_ANCHORED,
        );
        // 3-story hollow Shibuya building with foundation flush with y = 0.0 street.
        let added = w.stamp_hollow_building(BuildingStamp {
            x: 0.0,
            z: 0.0,
            hx: 4.0,
            hz: 4.0,
            base_y: -0.5,
            top_y: 10.5,
            wall_thickness: 0.5,
            floor_height: 3.5,
            ..BuildingStamp::default()
        });
        assert!(added > 500);

        // 1) Intact south wall at z = +4.0 blocks fighter walking north from z = +5.5 -> +2.0.
        let blocked = w.sweep_capsule(
            Vec3::new(0.0, 0.0, 5.5),
            Vec3::new(0.0, 0.0, -3.5),
            1.7,
            0.38,
        );
        assert!(blocked.hit_wall, "intact building wall must block fighter");
        assert!(
            blocked.base.z > 3.8,
            "fighter must stop outside intact wall, got z={}",
            blocked.base.z
        );

        // 2) Blast a clean wall doorway -> fighter runs straight inside!
        let blast = w.carve_sphere(Vec3::new(0.0, 1.3, 4.0), 1.85, 150, 0.35);
        assert!(blast.removed_voxels > 20);
        assert!(blast.scorched_voxels > 0);
        let thru = w.sweep_capsule(
            Vec3::new(0.0, 0.0, 5.5),
            Vec3::new(0.0, 0.0, -4.5),
            1.7,
            0.38,
        );
        assert!(
            thru.base.z < 1.5,
            "fighter must walk cleanly through blasted wall hole, got z={}",
            thru.base.z
        );

        // 3) Standing on the 2nd-story floor slab at y = 4.0 -> grounded; blast floor -> drops!
        let roof_y = w.sample_ground_y(0.0, 0.0, 12.0, 0.0).unwrap();
        assert!(
            roof_y >= 10.0,
            "intact rooftop should be >= 10.0m, got {roof_y}"
        );
        let on_roof = w.resolve_capsule(Vec3::new(0.0, roof_y, 0.0), 1.7, 0.38);
        assert!(on_roof.grounded);

        w.carve_sphere(Vec3::new(0.0, roof_y - 0.25, 0.0), 1.8, 150, 0.4);
        let after_roof_blast = w.sample_ground_y(0.0, 0.0, 12.0, 0.0).unwrap();
        assert!(
            after_roof_blast < roof_y - 2.0,
            "blasting roof must drop walkable height to lower floor: before={roof_y}, after={after_roof_blast}"
        );
        let falling = w.resolve_capsule(Vec3::new(0.0, roof_y, 0.0), 1.7, 0.38);
        assert!(
            !falling.grounded,
            "fighter standing over blasted roof hole must no longer be grounded"
        );
    }

    #[test]
    fn structural_collapse_detaches_unsupported_upper_wall_into_debris() {
        let mut w = VoxelWorld::new(0.5).unwrap();
        // Tall concrete pillar anchored at y = 0..1, rising to y = 6.0.
        w.stamp_box(
            Vec3::new(-0.5, 0.0, -0.5),
            Vec3::new(0.5, 0.5, 0.5),
            shibuya_mat::CONCRETE,
            FLAG_ANCHORED,
        );
        w.stamp_box(
            Vec3::new(-0.5, 0.5, -0.5),
            Vec3::new(0.5, 6.0, 0.5),
            shibuya_mat::CONCRETE,
            0,
        );
        // Sever the middle section y = 1.5..3.0 completely.
        w.carve_box(Vec3::new(-1.0, 1.5, -1.0), Vec3::new(1.0, 3.0, 1.0), 200);

        let clusters = w.extract_detached_islands(
            Vec3::new(0.0, 3.5, 0.0),
            Vec3::new(4.0, 5.0, 4.0),
            Vec3::new(0.0, 2.0, 0.0),
            6.0,
            8,
        );
        assert_eq!(
            clusters.len(),
            1,
            "upper severed pillar must detach as 1 island"
        );
        let c = &clusters[0];
        assert!(c.voxel_count >= 20 && c.mass > 100.0);
        assert!(!c.geometry.indices.is_empty());
        assert!(
            !w.is_solid_at(Vec3::new(0.0, 4.5, 0.0)),
            "detached upper pillar must be removed from static voxel grid"
        );
        assert!(
            w.is_solid_at(Vec3::new(0.0, 0.75, 0.0)),
            "anchored lower stump must remain intact"
        );
    }

    #[test]
    fn dual_meshers_greedy_and_smooth_surface_nets_produce_valid_watertight_geometry() {
        let mut w = VoxelWorld::new(0.5).unwrap();
        w.stamp_box(
            Vec3::new(0.0, 0.0, 0.0),
            Vec3::new(4.0, 4.0, 4.0),
            shibuya_mat::CONCRETE,
            FLAG_ANCHORED,
        );
        let greedy = w
            .remesh_chunk(ChunkKey::new(0, 0, 0), VoxelMeshMode::BlockyGreedy, 0)
            .expect("greedy mesh");
        // An 8x8x8 solid cube greedy-merged into 6 quads = 12 triangles = 36 indices!
        assert_eq!(
            greedy.geometry.indices.len(),
            36,
            "greedy merger must collapse flat 8x8x8 cube into 12 triangles (36 indices), got {}",
            greedy.geometry.indices.len()
        );
        for v in &greedy.geometry.vertices {
            let n = Vec3::from_array(v.normal);
            assert!((n.length() - 1.0).abs() < 1e-4);
        }

        // Smooth crater + dual surface nets at LOD 0 and LOD 1.
        w.carve_sphere(Vec3::new(2.0, 4.0, 2.0), 1.6, 150, 0.4);
        let smooth0 = w
            .remesh_chunk(ChunkKey::new(0, 0, 0), VoxelMeshMode::SmoothSurfaceNets, 0)
            .expect("smooth lod0 mesh");
        let smooth1 = w
            .remesh_chunk(ChunkKey::new(0, 0, 0), VoxelMeshMode::SmoothSurfaceNets, 1)
            .expect("smooth lod1 mesh");
        assert!(smooth0.geometry.indices.len() > smooth1.geometry.indices.len());
        assert!(!smooth1.geometry.indices.is_empty());
        for v in &smooth0.geometry.vertices {
            let n = Vec3::from_array(v.normal);
            assert!((n.length() - 1.0).abs() < 1e-3);
        }
    }

    #[test]
    fn dda_raycast_and_binary_edit_log_replay_are_exact() {
        let mut a = VoxelWorld::new(0.5).unwrap();
        let mut b = VoxelWorld::new(0.5).unwrap();
        for w in [&mut a, &mut b] {
            w.stamp_box(
                Vec3::new(-2.0, 0.0, -2.0),
                Vec3::new(2.0, 4.0, 2.0),
                shibuya_mat::CONCRETE,
                0,
            );
        }
        let hit_before = a
            .raycast(Vec3::new(0.0, 2.0, 6.0), Vec3::new(0.0, 0.0, -1.0), 20.0)
            .expect("ray hits intact wall");
        assert!((hit_before.distance - 4.0).abs() < 0.05);
        assert_eq!(hit_before.normal, Vec3::Z);

        // Punch a railgun capsule hole straight through the block and replay on world `b`.
        a.carve_capsule(
            Vec3::new(0.0, 2.0, 4.0),
            Vec3::new(0.0, 2.0, -4.0),
            1.0,
            150,
            0.3,
        );
        let hit_after = a.raycast(Vec3::new(0.0, 2.0, 6.0), Vec3::new(0.0, 0.0, -1.0), 20.0);
        assert!(
            hit_after.is_none(),
            "ray must pass cleanly through blasted tunnel"
        );

        let bytes = a.encode_edit_log();
        assert_eq!(b.apply_edit_log_bytes(&bytes).unwrap(), 1);
        assert_eq!(a.stats().total_solid_voxels, b.stats().total_solid_voxels);
        assert!(
            b.raycast(Vec3::new(0.0, 2.0, 6.0), Vec3::new(0.0, 0.0, -1.0), 20.0)
                .is_none()
        );
    }

    #[test]
    fn heightfield_and_bedrock_hardness_hold() {
        let mut w = VoxelWorld::new(0.5).unwrap();
        let heights = [0.5_f32; 16];
        let n = w
            .stamp_heightfield(-2.0, -2.0, 4, 4, 1.5, &heights, shibuya_mat::ASPHALT, -1.0)
            .unwrap();
        assert!(n > 0);
        // Carve through asphalt down to bedrock; bedrock (hardness 255) must survive!
        w.carve_sphere(Vec3::new(0.0, 0.0, 0.0), 2.0, 250, 0.25);
        assert!(
            w.is_solid_at(Vec3::new(0.0, -0.75, 0.0)),
            "indestructible bedrock must survive 250-power blast"
        );
        assert!(
            !w.is_solid_at(Vec3::new(0.0, 0.25, 0.0)),
            "asphalt above bedrock must be carved away"
        );
    }

    #[test]
    fn destruction_world_thin_wall_clipping_and_empty_air_carved_cells() {
        let mut dw = DestructionWorld::new(0.75, -4.5).unwrap();
        // 0.12m thin bespoke storefront wall at x in [0.0, 0.12], y in [0.0, 3.0], z in [0.0, 6.0].
        let n = dw
            .register_boxes(&[0.0, 0.0, 0.0, 0.12, 3.0, 6.0], None)
            .unwrap();
        assert_eq!(n, 1);
        let dirty = dw.carve_sphere(Vec3::new(0.06, 1.5, 3.0), 1.0);
        assert_eq!(dirty, vec![0]);

        // Residual AABBs must stay strictly clipped to the original 0.12m thickness!
        let residuals = dw.residual_boxes(0);
        assert!(!residuals.is_empty());
        for b in residuals.chunks_exact(6) {
            assert!(
                b[0] >= -1e-5 && b[3] <= 0.12 + 1e-5,
                "residual x must stay within 0..0.12: {b:?}"
            );
            assert!(b[1] >= -1e-5 && b[4] <= 3.0 + 1e-5);
            assert!(b[2] >= -1e-5 && b[5] <= 6.0 + 1e-5);
        }

        // newly_carved_cells must include empty air cells adjacent to the thin wall (gx = -1 and gx = 1)!
        let all_carved = dw.newly_carved_cells();
        let has_air_neg_x = all_carved.chunks_exact(3).any(|c| c[0] < 0);
        let has_air_pos_x = all_carved.chunks_exact(3).any(|c| c[0] > 0);
        assert!(
            has_air_neg_x && has_air_pos_x,
            "newly_carved_cells must include adjacent empty air cells"
        );

        // Interior cut faces must exist and stay within original bounds.
        let cv = dw.cut_mesh_vertices(0);
        assert!(!cv.is_empty());
        assert!(!dw.cut_mesh_indices(0).is_empty());
        for v in cv.chunks_exact(8) {
            assert!(v[0] >= -1e-4 && v[0] <= 0.12 + 1e-4);
        }
    }

    #[test]
    fn destruction_world_four_tile_corner_bedrock_cap_and_untouched_seam_wall() {
        let mut dw = DestructionWorld::new(0.75, -4.5).unwrap();
        // Register 4 12m terrain tiles meeting at (-6, -6), extending down to -5.25 (one cell below bedrock -4.5).
        #[rustfmt::skip]
        let tiles = [
            -18.0, -5.25, -18.0, -6.0, 0.0, -6.0, // tile 0: SW
            -6.0,  -5.25, -18.0,  6.0, 0.0, -6.0, // tile 1: SE
            -18.0, -5.25,  -6.0, -6.0, 0.0,  6.0, // tile 2: NW
            -6.0,  -5.25,  -6.0,  6.0, 0.0,  6.0, // tile 3: NE
        ];
        assert_eq!(dw.register_boxes(&tiles, None).unwrap(), 4);

        // 1) Carve wholly inside tile 0 ending flush at x = -6.0 (tile 1 untouched by sphere).
        //    Adjacent untouched tile 1 must activate and emit an inward-facing (-X) seam wall!
        let dirty_seam = dw.carve_box(Vec3::new(-7.5, -1.5, -12.0), Vec3::new(-6.01, 0.0, -10.5));
        assert!(dirty_seam.contains(&0), "carved tile 0 must be dirty");
        assert!(
            dirty_seam.contains(&1),
            "untouched neighbor tile 1 bordering flush seam must be dirty, got {dirty_seam:?}"
        );
        assert!(
            dw.erased_cells(1).is_empty(),
            "untouched neighbor tile 1 must have 0 erased cells"
        );
        let t1_verts = dw.cut_mesh_vertices(1);
        assert!(
            !t1_verts.is_empty(),
            "untouched neighbor tile 1 must emit inward seam wall"
        );
        let has_inward_wall = t1_verts
            .chunks_exact(8)
            .any(|v| (v[0] - (-6.0)).abs() < 1e-3 && v[3] < -0.9);
        assert!(has_inward_wall, "tile 1 seam wall must face -X at x = -6.0");

        // 2) Deep crater centered right at the 4-tile corner (-6, -6) down past -4.5 bedrock.
        let dirty_corner = dw.carve_sphere(Vec3::new(-6.0, -2.5, -6.0), 3.0);
        assert_eq!(dirty_corner, vec![0, 1, 2, 3]);
        // Every tile must emit a bedrock cap at y == -4.5 (+Y normal) and keep its -5.25..-4.5 bedrock solid!
        for tid in 0..4 {
            let cv = dw.cut_mesh_vertices(tid);
            let has_bedrock_cap = cv
                .chunks_exact(8)
                .any(|v| (v[1] - (-4.5)).abs() < 1e-3 && v[4] > 0.9);
            assert!(
                has_bedrock_cap,
                "tile {tid} missing bedrock cap at y = -4.5"
            );
            let ground_y = dw.sample_ground_y(
                if tid % 2 == 0 { -6.3 } else { -5.7 },
                if tid < 2 { -6.3 } else { -5.7 },
                1.0,
                -10.0,
            );
            assert!(
                ground_y.is_some_and(|y| (y - (-4.5)).abs() < 0.05),
                "tile {tid} bedrock ground must survive at -4.5, got {ground_y:?}"
            );
        }
    }

    #[test]
    fn destruction_world_stacked_roof_detach_floating_slab_and_cluster_cleanup() {
        let mut dw = DestructionWorld::new(0.75, -4.5).unwrap();
        #[rustfmt::skip]
        let boxes = [
            0.0, 0.0, 0.0, 1.5, 1.5, 1.5, // 0: grounded pillar
            0.0, 1.5, 0.0, 1.5, 2.25, 1.5, // 1: stacked roof on pillar
            10.0, 3.0, 10.0, 11.5, 3.75, 11.5, // 2: standalone floating slab
        ];
        dw.register_boxes(&boxes, None).unwrap();

        // Blast out pillar base (strictly inside y=0..0.75 cell) -> pillar upper + stacked roof both detach!
        let dirty = dw.carve_box(Vec3::new(-0.1, 0.0, -0.1), Vec3::new(1.6, 0.70, 1.6));
        assert!(dirty.contains(&0) && dirty.contains(&1));
        assert!(dw.is_completely_removed(0));
        assert!(dw.is_completely_removed(1));
        let clusters = dw.take_detached_clusters();
        assert!(
            clusters.len() >= 2,
            "expected pillar + stacked roof clusters, got {}",
            clusters.len()
        );
        let first_cid = clusters[0].id;
        assert!(!dw.detached_cluster_vertices(first_cid).is_empty());
        // Interior faces inside 2x1x2 detached roof (4 voxels) must be culled: 16 exposed faces instead of 24!
        let roof_cluster = clusters
            .iter()
            .find(|c| c.source_id == 1)
            .expect("roof cluster");
        assert_eq!(roof_cluster.voxel_count, 4);
        assert_eq!(
            roof_cluster.indices.len() / 6,
            16,
            "interior faces of 2x1x2 detached roof must be culled to 16 quads"
        );

        // Next carve hits floating slab -> clears previously drained cluster meshes + removes floating slab!
        let dirty2 = dw.carve_sphere(Vec3::new(10.2, 3.2, 10.2), 0.5);
        assert!(dirty2.contains(&2));
        assert!(dw.is_completely_removed(2));
        assert!(
            dw.detached_cluster_vertices(first_cid).is_empty(),
            "previously drained cluster meshes must be freed on next carve"
        );
    }

    #[test]
    fn destruction_world_handles_large_25k_voxel_tower() {
        let mut dw = DestructionWorld::new(0.75, -4.5).unwrap();
        // 18m x 60m x 18m tower = 24 x 80 x 24 = 46,080 voxels (> 25,000!).
        dw.register_boxes(&[0.0, 0.0, 0.0, 18.0, 60.0, 18.0], None)
            .unwrap();
        let dirty = dw.carve_sphere(Vec3::new(9.0, 30.0, 9.0), 2.25);
        assert_eq!(dirty, vec![0]);
        assert!(!dw.is_completely_removed(0));
        assert!(!dw.erased_cells(0).is_empty());
        assert!(!dw.cut_mesh_vertices(0).is_empty());
    }

    #[test]
    fn destruction_world_roof_cap_does_not_circularly_ground_severed_tower() {
        let mut dw = DestructionWorld::new(0.75, -4.5).unwrap();
        // Exact Bunny Brawl regression (sources 10 & 208): tower (-49.75, 0, -20.5)..(-42.75, 12.25, -11)
        // with a roof cap sitting directly on top at y = 12.25..13.0.
        #[rustfmt::skip]
        let boxes = [
            -49.75,  0.0,  -20.5, -42.75, 12.25, -11.0, // 0: tower
            -49.75, 12.25, -20.5, -42.75, 13.0,  -11.0, // 1: roof cap supported by tower
        ];
        dw.register_boxes(&boxes, None).unwrap();

        // Slice completely through the lower shaft y = 0.85..3.8.
        let dirty = dw.carve_box(
            Vec3::new(-49.95, 0.85, -20.7),
            Vec3::new(-42.55, 3.8, -10.8),
        );
        assert!(
            dirty.contains(&0) && dirty.contains(&1),
            "both tower and roof cap must be dirty: {dirty:?}"
        );
        let clusters = dw.take_detached_clusters();
        let tower_cluster = clusters
            .iter()
            .find(|c| c.source_id == 0)
            .expect("severed upper tower must detach");
        assert!(
            tower_cluster.voxel_count >= 1000,
            "expected full upper tower (~1540 voxels) to detach, got {}",
            tower_cluster.voxel_count
        );
        assert!(
            dw.is_completely_removed(1),
            "unsupported roof cap above severed tower must also detach completely"
        );
    }

    #[test]
    fn destruction_world_real_bunny_brawl_2915_box_map_detaches_tower_and_roof() {
        let path = std::path::Path::new("/tmp/bb-takeover/rust-trial/map.bin");
        if !path.exists() {
            return;
        }
        let raw = std::fs::read(path).unwrap();
        assert_eq!(raw.len() % 24, 0);
        let n = raw.len() / 24;
        let mut bounds = Vec::with_capacity(n * 6);
        for chunk in raw.chunks_exact(4) {
            bounds.push(f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
        }
        let mut flags = vec![0_u8; n];
        for f in flags.iter_mut().skip(890) {
            *f = DESTRUCT_ANCHORED;
        }
        let mut dw = DestructionWorld::new(0.75, -4.5).unwrap();
        assert_eq!(dw.register_boxes(&bounds, Some(&flags)).unwrap(), n);
        let dirty = dw.carve_box(
            Vec3::new(-49.95, 0.85, -20.7),
            Vec3::new(-42.55, 3.8, -10.8),
        );
        assert!(dirty.contains(&10), "tower source 10 must be dirty");
        assert!(dirty.contains(&208), "roof cap source 208 must be dirty");
        let clusters = dw.take_detached_clusters();
        let tower_c = clusters
            .iter()
            .find(|c| c.source_id == 10)
            .expect("tower 10 upper shaft must detach on full 2915-box map");
        assert!(
            tower_c.voxel_count >= 1000,
            "expected ~1540 detached tower voxels, got {}",
            tower_c.voxel_count
        );
        assert!(
            dw.is_completely_removed(208),
            "roof cap 208 must detach completely when tower 10 collapses"
        );
    }

    #[test]
    fn destruction_world_greedily_merges_bedrock_tiles_and_cut_walls_per_source() {
        let mut dw = DestructionWorld::new(0.75, -4.5).unwrap();
        // Two adjacent 12x12m (16x16 cell) terrain tiles down to -5.25 + one non-grid building block.
        let bounds = [
            0.0, -5.25, 0.0, 12.0, 0.0, 12.0, // tile 0
            12.0, -5.25, 0.0, 24.0, 0.0, 12.0, // tile 1
            0.1, 0.0, 20.1, 9.8, 6.0, 29.8, // non-grid building 2
        ];
        let flags = [DESTRUCT_ANCHORED, DESTRUCT_ANCHORED, 0];
        assert_eq!(dw.register_boxes(&bounds, Some(&flags)).unwrap(), 3);

        // Carve all overburden on both terrain tiles down to -4.5 bedrock.
        let dirty = dw.carve_box(Vec3::new(-1.0, -4.49, -1.0), Vec3::new(25.0, 1.0, 13.0));
        assert_eq!(dirty, vec![0, 1]);

        for (tid, (x_lo, x_hi)) in [(0, (0.0_f32, 12.0_f32)), (1, (12.0_f32, 24.0_f32))] {
            let cv = dw.cut_mesh_vertices(tid);
            let ci = dw.cut_mesh_indices(tid);
            assert_eq!(
                cv.len(),
                32,
                "intact 16x16 flat bedrock tile {tid} must merge into exactly 1 quad (32 floats), got {}",
                cv.len()
            );
            assert_eq!(ci, &[0, 1, 2, 0, 2, 3]);
            // Verify exact bounds, +Y normal, world UVs, and CCW winding.
            let p = |k: usize| Vec3::new(cv[k * 8], cv[k * 8 + 1], cv[k * 8 + 2]);
            let cross = (p(1) - p(0)).cross(p(2) - p(0));
            assert!(cross.y > 140.0, "expected +Y CCW area ~144, got {cross:?}");
            for v in cv.chunks_exact(8) {
                assert!(
                    (v[1] - (-4.5)).abs() < 1e-4,
                    "expected y=-4.5, got {}",
                    v[1]
                );
                assert!(v[3].abs() < 1e-6 && (v[4] - 1.0).abs() < 1e-6 && v[5].abs() < 1e-6);
                assert!((v[6] - v[0]).abs() < 1e-4 && (v[7] - v[2]).abs() < 1e-4);
                assert!(v[0] >= x_lo - 1e-4 && v[0] <= x_hi + 1e-4);
                assert!(v[2] >= -1e-4 && v[2] <= 12.0 + 1e-4);
            }
        }

        // Carve a rectangular tunnel through building 2: flat cut walls & ceiling must greedily merge
        // and stay strictly clipped to [0.1..9.8] x [0.0..6.0] x [20.1..29.8].
        let dirty2 = dw.carve_box(Vec3::new(1.5, 0.0, 19.0), Vec3::new(7.5, 3.75, 31.0));
        assert_eq!(dirty2, vec![2]);
        let cv2 = dw.cut_mesh_vertices(2);
        let quads2 = cv2.len() / 32;
        // 3 flat cut faces (+X left wall, -X right wall, -Y ceiling) -> 3 merged quads instead of 200+!
        assert_eq!(
            quads2, 3,
            "3 flat rectangular tunnel cut faces must greedily merge into 3 quads, got {quads2}"
        );
        for v in cv2.chunks_exact(8) {
            assert!(v[0] >= 0.1 - 1e-4 && v[0] <= 9.8 + 1e-4);
            assert!(v[1] >= -1e-4 && v[1] <= 6.0 + 1e-4);
            assert!(v[2] >= 20.1 - 1e-4 && v[2] <= 29.8 + 1e-4);
        }
    }

    #[test]
    fn destruction_world_fracture_cluster_seals_pieces_preserves_exterior_and_stays_isolated() {
        let mut dw = DestructionWorld::new(0.75, -4.5).unwrap();
        let bounds = [
            -49.75, 0.0, -20.5, -42.75, 12.25, -11.0, // shop/tower slab
            -60.0, -5.25, -30.0, -30.0, 0.0, 0.0, // anchored ground
        ];
        let flags = [0, DESTRUCT_ANCHORED];
        assert_eq!(dw.register_boxes(&bounds, Some(&flags)).unwrap(), 2);

        let dirty = dw.carve_box(
            Vec3::new(-49.95, 0.85, -20.7),
            Vec3::new(-42.55, 3.8, -10.8),
        );
        assert!(dirty.contains(&0));
        let clusters = dw.take_detached_clusters();
        let tower = clusters
            .iter()
            .find(|c| c.source_id == 0)
            .expect("upper shop slab must detach");
        let cid = tower.id;
        let orig_verts = dw.detached_cluster_vertices(cid).to_vec();
        let orig_idxs = dw.detached_cluster_indices(cid).to_vec();
        let orig_res = dw.residual_boxes(0);
        let orig_cut = dw.cut_mesh_vertices(0);
        let orig_ray = dw.raycast(Vec3::new(-46.0, 0.4, -25.0), Vec3::new(0.0, 0.0, 1.0), 30.0);

        // 1) target_pieces=1 must be bit-identical to detached_cluster_vertices/indices.
        let one = dw
            .fracture_cluster(cid, Some(1), Some(0))
            .expect("cluster must fracture into 1 piece")
            .clone();
        assert_eq!(one.pieces.len(), 1);
        assert_eq!(one.vertices, orig_verts);
        assert_eq!(one.indices, orig_idxs);
        assert!(one.piece_ids.iter().all(|&p| p == 0));
        assert!(one.is_fracture_face.iter().all(|&f| f == 0));

        // 2) Multi-piece (5 pieces) must seal every piece watertightly, preserve exact exterior quads,
        //    stay deterministic, and leave raycast/residuals/cut faces completely untouched.
        let five = dw
            .fracture_cluster(cid, Some(5), Some(42))
            .expect("cluster must fracture into 5 pieces")
            .clone();
        let five_repeat = dw
            .fracture_cluster(cid, Some(5), Some(42))
            .expect("fracture must be deterministic")
            .clone();
        assert_eq!(five.vertices, five_repeat.vertices);
        assert_eq!(five.indices, five_repeat.indices);
        assert_eq!(five.piece_ids, five_repeat.piece_ids);
        assert_eq!(five.is_fracture_face, five_repeat.is_fracture_face);

        assert_eq!(five.pieces.len(), 5);
        let sum_vox: u32 = five.pieces.iter().map(|p| p.voxel_count).sum();
        assert_eq!(sum_vox, tower.voxel_count);
        let sum_mass: f32 = five.pieces.iter().map(|p| p.mass_fraction).sum();
        assert!(
            (sum_mass - 1.0).abs() < 1e-4,
            "mass_fraction sum={sum_mass}"
        );
        for (i, p) in five.pieces.iter().enumerate() {
            assert_eq!(usize::from(p.piece_id), i);
            assert!(p.voxel_count > 50, "piece {i} too small: {}", p.voxel_count);
            assert!(
                p.center.is_finite() && p.half_extents.is_finite() && p.impulse_dir.is_finite()
            );
        }

        let vcount = five.vertices.len() / 8;
        assert_eq!(five.piece_ids.len(), vcount);
        assert_eq!(five.is_fracture_face.len(), vcount);

        // Divergence-theorem closure check per piece + exact exterior quad preservation + seam pairing.
        let mut piece_flux = [Vec3::ZERO; 5];
        let mut fracture_flux = Vec3::ZERO;
        let mut piece_frac_quads = [0_usize; 5];
        let mut ext_verts_collected = Vec::with_capacity(orig_verts.len());
        for q in 0..(vcount / 4) {
            let v0 = q * 4;
            let pid = five.piece_ids[v0] as usize;
            let is_frac = five.is_fracture_face[v0];
            assert!(pid < 5);
            for k in 1..4 {
                assert_eq!(five.piece_ids[v0 + k] as usize, pid);
                assert_eq!(five.is_fracture_face[v0 + k], is_frac);
            }
            let pt = |k: usize| {
                let o = (v0 + k) * 8;
                Vec3::new(five.vertices[o], five.vertices[o + 1], five.vertices[o + 2])
            };
            let p0 = pt(0);
            let p1 = pt(1);
            let p2 = pt(2);
            let p3 = pt(3);
            let nrm = Vec3::new(
                five.vertices[v0 * 8 + 3],
                five.vertices[v0 * 8 + 4],
                five.vertices[v0 * 8 + 5],
            );
            let area_vec = 0.5 * ((p1 - p0).cross(p2 - p0) + (p2 - p0).cross(p3 - p0));
            assert!(
                area_vec.dot(nrm) > 0.0,
                "quad {q} winding must align with outward normal {nrm:?}, got {area_vec:?}"
            );
            piece_flux[pid] += area_vec;
            if is_frac == 1 {
                fracture_flux += area_vec;
                piece_frac_quads[pid] += 1;
            } else {
                ext_verts_collected.extend_from_slice(&five.vertices[(v0 * 8)..((v0 + 4) * 8)]);
            }
        }
        assert_eq!(
            ext_verts_collected, orig_verts,
            "all exterior quads (is_fracture_face=0) must be bit-identical to detached_cluster_vertices"
        );
        for (pid, &flux) in piece_flux.iter().enumerate() {
            assert!(
                flux.length() < 1e-3,
                "piece {pid} must be watertight closed (flux={flux:?})"
            );
            assert!(
                piece_frac_quads[pid] > 0,
                "piece {pid} must have sealed internal fracture faces"
            );
        }
        assert!(
            fracture_flux.length() < 1e-3,
            "opposing internal fracture faces must cancel out (flux={fracture_flux:?})"
        );

        // Verify zero side effects on existing APIs.
        assert_eq!(dw.detached_cluster_vertices(cid), orig_verts.as_slice());
        assert_eq!(dw.detached_cluster_indices(cid), orig_idxs.as_slice());
        assert_eq!(dw.residual_boxes(0), orig_res);
        assert_eq!(dw.cut_mesh_vertices(0), orig_cut);
        assert_eq!(
            dw.raycast(Vec3::new(-46.0, 0.4, -25.0), Vec3::new(0.0, 0.0, 1.0), 30.0,),
            orig_ray
        );

        // Verify auto piece count (None -> 6 for >480 voxels) and bounded lifecycle cleanup.
        let auto = dw
            .fracture_cluster(cid, None, None)
            .expect("auto fracture must succeed");
        assert_eq!(auto.pieces.len(), 6);

        // Verify cross-world determinism independent of transient cluster_id handle numbering:
        // World B detaches an unrelated slab first so the identical shop slab gets a different cid.
        let mut dw_b = DestructionWorld::new(0.75, -4.5).unwrap();
        let bounds_b = [
            -49.75, 0.0, -20.5, -42.75, 12.25, -11.0, // identical source 0
            -60.0, -5.25, -30.0, -30.0, 0.0, 0.0, // anchored ground
            10.0, 2.0, 10.0, 13.0, 5.0,
            13.0, // unrelated floating slab to advance next_cluster_id
        ];
        let flags_b = [0, DESTRUCT_ANCHORED, 0];
        assert_eq!(dw_b.register_boxes(&bounds_b, Some(&flags_b)).unwrap(), 3);
        let _ = dw_b.carve_box(Vec3::new(9.5, 1.5, 9.5), Vec3::new(11.0, 3.0, 11.0));
        let pre_clusters = dw_b.take_detached_clusters();
        assert!(
            !pre_clusters.is_empty(),
            "pre-carve must advance cluster_id"
        );
        let _ = dw_b.carve_box(
            Vec3::new(-49.95, 0.85, -20.7),
            Vec3::new(-42.55, 3.8, -10.8),
        );
        let clusters_b = dw_b.take_detached_clusters();
        let tower_b = clusters_b
            .iter()
            .find(|c| c.source_id == 0)
            .expect("tower must detach in world B");
        assert_ne!(
            tower_b.id, cid,
            "test must exercise distinct transient cluster_id handles"
        );
        let five_b = dw_b
            .fracture_cluster(tower_b.id, Some(5), Some(42))
            .expect("world B fracture must succeed")
            .clone();
        assert_eq!(five_b.vertices, five.vertices);
        assert_eq!(five_b.indices, five.indices);
        assert_eq!(five_b.piece_ids, five.piece_ids);
        assert_eq!(five_b.is_fracture_face, five.is_fracture_face);
        let auto_b = dw_b
            .fracture_cluster(tower_b.id, None, None)
            .expect("world B auto fracture must succeed");
        assert_eq!(auto_b.piece_ids, auto.piece_ids);
        assert_eq!(auto_b.vertices, auto.vertices);

        dw.release_cluster_mesh(cid);
        assert!(dw.fracture_cluster(cid, Some(4), None).is_none());
        dw.clear_fracture_cache();
        assert!(dw.fractured_cluster_vertices().is_empty());
    }

    #[test]
    fn destruction_world_overlapping_l_wings_detach_orphan_and_replay_deterministically() {
        // Exact minimized 2-box / 3-capsule repro from Shibuya plan23.dat IDs [0, 6]:
        // Box 0's severed upper half must detach completely even though Box 6 retains a ground
        // foot below the cut, and repeated register_boxes resets must produce bit-identical
        // residuals, cut meshes, and cluster signatures on every run.
        let bounds = [
            -20.5_f32,
            0.0,
            -20.5,
            -11.0,
            21.5,
            -13.565_407,
            -20.5,
            0.0,
            -20.5,
            -13.565_407,
            21.5,
            -11.0,
        ];
        let zs = [-17.032_703_f32, -20.0, -13.907_703];
        let mut dw = DestructionWorld::new(0.75, -4.5).unwrap();
        let mut baseline_res0: Option<Vec<f32>> = None;
        let mut baseline_res1: Option<Vec<f32>> = None;
        let mut baseline_cut1: Option<Vec<f32>> = None;
        let mut baseline_clusters: Option<Vec<(u32, u32)>> = None;

        for run in 0..32 {
            assert_eq!(dw.register_boxes(&bounds, None).unwrap(), 2);
            let mut run_clusters = Vec::new();
            for &z in &zs {
                let _ =
                    dw.carve_capsule(Vec3::new(-20.5, 4.015, z), Vec3::new(3.5, 4.015, z), 3.99);
                for cl in dw.take_detached_clusters() {
                    run_clusters.push((cl.source_id, cl.voxel_count));
                    dw.release_cluster_mesh(cl.id);
                }
            }
            assert!(
                dw.is_completely_removed(0),
                "run {run}: orphan box 0 must be completely removed after cut 3"
            );
            let r0 = dw.residual_boxes(0);
            let r1 = dw.residual_boxes(1);
            let c1 = dw.cut_mesh_vertices(1);
            assert_eq!(r0.len(), 0, "run {run}: box 0 must have 0 residual boxes");
            assert_eq!(
                r1.len() / 6,
                1,
                "run {run}: box 1 must retain only its grounded foot (1 residual box)"
            );
            // Remaining foot of box 1 must sit at ground level (`y_max < 2.0`), never floating above cut.
            assert!(
                r1[4] < 2.0,
                "run {run}: surviving residual box 1 must be grounded foot, got y_max={}",
                r1[4]
            );
            if let Some(b0) = &baseline_res0 {
                assert_eq!(&r0, b0, "run {run}: residual 0 diverged");
                assert_eq!(
                    &r1,
                    baseline_res1.as_ref().unwrap(),
                    "run {run}: residual 1 diverged"
                );
                assert_eq!(
                    &c1,
                    baseline_cut1.as_ref().unwrap(),
                    "run {run}: cut mesh 1 diverged"
                );
                assert_eq!(
                    &run_clusters,
                    baseline_clusters.as_ref().unwrap(),
                    "run {run}: cluster sequence diverged"
                );
            } else {
                baseline_res0 = Some(r0);
                baseline_res1 = Some(r1);
                baseline_cut1 = Some(c1);
                baseline_clusters = Some(run_clusters);
            }
        }
    }

    #[test]
    fn destruction_world_refined_8_enclosed_cavity_is_watertight_and_exact_volume() {
        let mut dw = DestructionWorld::new(0.75, -4.5).unwrap();
        assert_eq!(dw.refinement(), 1);
        assert_eq!(dw.enable_refinement(8).unwrap(), 8);
        assert_eq!(dw.refinement(), 8);
        assert_eq!(
            dw.register_boxes(&[0.0, 0.0, 0.0, 6.0, 6.0, 6.0], Some(&[DESTRUCT_ANCHORED]))
                .unwrap(),
            1
        );
        // Calling enable_refinement after register_boxes must error.
        assert!(dw.enable_refinement(4).is_err());

        // Enclosed sphere strictly inside [0..6]^3 -> cut mesh itself must be a closed watertight surface!
        let center = Vec3::new(3.0, 3.0, 3.0);
        let radius = 1.6_f32;
        let dirty = dw.carve_sphere(center, radius);
        assert_eq!(dirty, vec![0]);

        let verts = dw.cut_mesh_vertices(0);
        let idxs = dw.cut_mesh_indices(0);
        assert!(!verts.is_empty());
        assert_eq!(verts.len() % 32, 0, "cut mesh must be pure 4-vert quads");
        let n_quads = verts.len() / 32;
        assert_eq!(idxs.len(), n_quads * 6);

        let mut flux = Vec3::ZERO;
        let mut signed_vol = 0.0_f32;
        let mut has_subgrid_coord = false;
        for q in 0..n_quads {
            let v0 = (q * 4) as u32;
            assert_eq!(
                &idxs[q * 6..q * 6 + 6],
                &[v0, v0 + 1, v0 + 2, v0, v0 + 2, v0 + 3],
                "quad {q} must obey static [v,v+1,v+2,v,v+2,v+3] contract"
            );
            let pt = |k: usize| {
                let o = (q * 4 + k) * 8;
                Vec3::new(verts[o], verts[o + 1], verts[o + 2])
            };
            let p0 = pt(0);
            let p1 = pt(1);
            let p2 = pt(2);
            let p3 = pt(3);
            let nrm = Vec3::new(verts[q * 32 + 3], verts[q * 32 + 4], verts[q * 32 + 5]);
            for p in [p0, p1, p2, p3] {
                assert!(p.x >= -1e-4 && p.x <= 6.0 + 1e-4);
                assert!(p.y >= -1e-4 && p.y <= 6.0 + 1e-4);
                assert!(p.z >= -1e-4 && p.z <= 6.0 + 1e-4);
                // Must NEVER emit exterior art faces on [0..6]^3 outer walls.
                let leaked_ext = (p.x < 1e-4 && nrm.x < -0.5)
                    || (p.x > 6.0 - 1e-4 && nrm.x > 0.5)
                    || (p.y < 1e-4 && nrm.y < -0.5)
                    || (p.y > 6.0 - 1e-4 && nrm.y > 0.5)
                    || (p.z < 1e-4 && nrm.z < -0.5)
                    || (p.z > 6.0 - 1e-4 && nrm.z > 0.5);
                assert!(!leaked_ext, "leaked exterior wall face at {p:?} n={nrm:?}");
                let rem_x = (p.x / 0.75).fract().abs();
                if rem_x > 0.05 && rem_x < 0.95 {
                    has_subgrid_coord = true;
                }
            }
            let area_vec = 0.5 * ((p1 - p0).cross(p2 - p0) + (p2 - p0).cross(p3 - p0));
            assert!(
                area_vec.dot(nrm) > 0.0,
                "quad {q} winding must match normal {nrm:?}"
            );
            flux += area_vec;
            signed_vol += p0.dot(area_vec) / 3.0;
        }
        assert!(
            has_subgrid_coord,
            "refined cut mesh must contain true 9.375 cm sub-grid coordinates"
        );
        assert!(
            flux.length() < 1e-3,
            "enclosed refined sphere cavity must be 100% watertight (flux={flux:?})"
        );

        let micro_vol = 0.09375_f32.powi(3);
        let removed_micro = dw.newly_erased_micro_count(0);
        let expected_carved_vol = removed_micro as f32 * micro_vol;
        // Cavity normals point INWARD toward the empty sphere, so signed_vol == -expected_carved_vol!
        assert!(
            (signed_vol + expected_carved_vol).abs() < 1e-2,
            "cavity mesh volume ({signed_vol}) must match -erased microvoxel volume (-{expected_carved_vol})"
        );

        // Residual AABBs must form an exact non-overlapping partition of the remaining solid volume!
        let residuals = dw.residual_boxes(0);
        let mut residual_vol = 0.0_f32;
        for b in residuals.chunks_exact(6) {
            assert!(b[0] < b[3] && b[1] < b[4] && b[2] < b[5]);
            residual_vol += (b[3] - b[0]) * (b[4] - b[1]) * (b[5] - b[2]);
        }
        assert!(
            ((residual_vol + expected_carved_vol) - 216.0).abs() < 1e-2,
            "residual_vol ({residual_vol}) + carved_vol ({expected_carved_vol}) must equal 216.0"
        );

        // Overlapping capsule carve inside the same block must also remain watertight!
        let dirty2 = dw.carve_capsule(Vec3::new(2.0, 3.0, 3.0), Vec3::new(4.2, 3.0, 3.0), 1.1);
        assert_eq!(dirty2, vec![0]);
        assert!(dw.newly_erased_micro_count(0) > 0);
        let verts2 = dw.cut_mesh_vertices(0);
        let mut flux2 = Vec3::ZERO;
        for q in 0..(verts2.len() / 32) {
            let pt = |k: usize| {
                let o = (q * 4 + k) * 8;
                Vec3::new(verts2[o], verts2[o + 1], verts2[o + 2])
            };
            let (p0, p1, p2, p3) = (pt(0), pt(1), pt(2), pt(3));
            flux2 += 0.5 * ((p1 - p0).cross(p2 - p0) + (p2 - p0).cross(p3 - p0));
        }
        assert!(
            flux2.length() < 1e-3,
            "overlapping refined sphere+capsule cavity must stay watertight (flux={flux2:?})"
        );
    }

    #[test]
    fn destruction_world_refined_bitmask_deltas_negative_coords_and_page_drops() {
        let mut dw = DestructionWorld::new(0.75, -4.5).unwrap();
        assert_eq!(dw.enable_refinement(8).unwrap(), 8);
        // Thin 0.12m storefront wall in negative coordinates + solid block beside it.
        dw.register_boxes(
            &[
                -0.12, 0.0, -3.0, 0.0, 3.0, 0.0, // 0: thin negative-X wall
                -4.5, -5.25, -4.5, 0.0, 0.0, 0.0, // 1: negative-coord terrain tile
            ],
            Some(&[DESTRUCT_ANCHORED, DESTRUCT_ANCHORED]),
        )
        .unwrap();

        // Carve 1: small sphere straddling negative coords and empty air next to thin wall.
        let c1 = Vec3::new(-0.06, 1.5, -1.5);
        let r1 = 0.55_f32;
        let d1 = dw.carve_sphere(c1, r1);
        assert_eq!(d1, vec![0]);
        assert!(dw.newly_erased_cells(0).len() >= 3);
        assert!(dw.newly_erased_micro_count(0) > 0);
        assert!(dw.refined_page_count() > 0);

        let ref1 = dw.newly_refined_cells().to_vec();
        let full1 = dw.newly_carved_cells().to_vec();
        assert_eq!(ref1.len() % 19, 0);
        assert!(!ref1.is_empty());

        // Verify exact bit-order `sx + 8 * (sz + 8 * sy)` and empty-air coverage in positive X (`gx >= 0`)!
        let mut prev_key = (i32::MIN, i32::MIN, i32::MIN);
        let mut saw_positive_air = false;
        let mut partial_cells_1: HashSet<IVec3> = HashSet::new();
        for rec in ref1.chunks_exact(19) {
            let (gx, gy, gz) = (rec[0], rec[1], rec[2]);
            let key = (gy, gz, gx);
            assert!(key > prev_key, "newlyRefinedCells must be strictly sorted");
            prev_key = key;
            if gx >= 0 {
                saw_positive_air = true;
            }
            let words = &rec[3..19];
            let all_ones = words.iter().all(|&w| w == -1);
            assert!(!all_ones, "first carve should not emit dropped pages");
            partial_cells_1.insert(IVec3::new(gx, gy, gz));
            for sy in 0..8_usize {
                for sz in 0..8_usize {
                    for sx in 0..8_usize {
                        let bit = sx + 8 * (sz + 8 * sy);
                        let got = ((words[bit >> 5] as u32) >> (bit & 31)) & 1;
                        let mc = Vec3::new(
                            gx as f32 * 0.75 + (sx as f32 + 0.5) * 0.09375,
                            gy as f32 * 0.75 + (sy as f32 + 0.5) * 0.09375,
                            gz as f32 * 0.75 + (sz as f32 + 0.5) * 0.09375,
                        );
                        let expect = u32::from(mc.distance_squared(c1) <= r1 * r1);
                        assert_eq!(
                            got, expect,
                            "bit mismatch at cell ({gx},{gy},{gz}) sub ({sx},{sy},{sz})"
                        );
                    }
                }
            }
        }
        assert!(
            saw_positive_air,
            "refined mask must cover empty air cells next to facades"
        );
        // Full coarse cells must NEVER overlap active partial cells.
        for c in full1.chunks_exact(3) {
            assert!(!partial_cells_1.contains(&IVec3::new(c[0], c[1], c[2])));
        }

        // Carve 2: tiny nudge carving ONLY extra microvoxels inside already-partial coarse cells!
        let d2 = dw.carve_sphere(Vec3::new(-0.06, 1.5, -1.4), 0.55);
        assert!(
            d2.contains(&0),
            "partial->partial repeat carve must mark source dirty"
        );
        assert!(
            !dw.newly_erased_cells(0).is_empty(),
            "partial->partial repeat carve must report non-empty newlyErasedCells"
        );
        assert!(
            dw.newly_erased_micro_count(0) > 0,
            "partial->partial repeat carve must report non-zero microvoxel delta"
        );
        assert!(!dw.newly_refined_cells().is_empty());

        // Carve 3: large sphere completely engulfing the previously partial thin-wall cells.
        let pages_before = dw.refined_page_count();
        let d3 = dw.carve_sphere(c1, 2.2);
        assert!(d3.contains(&0));
        let ref3 = dw.newly_refined_cells();
        let full3 = dw.newly_carved_cells();
        let mut dropped_pages: HashSet<IVec3> = HashSet::new();
        for rec in ref3.chunks_exact(19) {
            if rec[3..19].iter().all(|&w| w == -1) {
                dropped_pages.insert(IVec3::new(rec[0], rec[1], rec[2]));
            }
        }
        assert!(
            !dropped_pages.is_empty(),
            "engulfed partial pages must emit all-ones (-1 x 16) drop records"
        );
        let full3_set: HashSet<IVec3> = full3
            .chunks_exact(3)
            .map(|c| IVec3::new(c[0], c[1], c[2]))
            .collect();
        for g in &dropped_pages {
            assert!(
                full3_set.contains(g),
                "dropped page {g:?} must also appear in newlyCarvedCells"
            );
        }
        assert!(pages_before > 0);

        // Carve 4: identical repeat of Carve 3 must be a complete no-op!
        let d4 = dw.carve_sphere(c1, 2.2);
        assert!(d4.is_empty());
        assert!(dw.newly_carved_cells().is_empty());
        assert!(dw.newly_refined_cells().is_empty());
        assert_eq!(dw.newly_erased_micro_count(0), 0);

        // Carve 5: engulf the rest of thin wall 0 -> completely removed with zero phantom solids.
        let _ = dw.carve_sphere(Vec3::new(-0.06, 1.5, -1.5), 4.0);
        assert!(dw.is_completely_removed(0));
        assert!(dw.residual_boxes(0).is_empty());
        assert!(dw.cut_mesh_vertices(0).is_empty());
    }

    #[test]
    fn destruction_world_refined_cross_tile_seam_bedrock_and_greedy_collapse() {
        let mut dw = DestructionWorld::new(0.75, -4.5).unwrap();
        assert_eq!(dw.enable_refinement(8).unwrap(), 8);
        #[rustfmt::skip]
        let tiles = [
            -18.0, -5.25, -18.0, -6.0, 0.0, -6.0, // 0: SW
            -6.0,  -5.25, -18.0,  6.0, 0.0, -6.0, // 1: SE
            -18.0, -5.25,  -6.0, -6.0, 0.0,  6.0, // 2: NW
            -6.0,  -5.25,  -6.0,  6.0, 0.0,  6.0, // 3: NE
        ];
        let flags = [DESTRUCT_ANCHORED; 4];
        assert_eq!(dw.register_boxes(&tiles, Some(&flags)).unwrap(), 4);

        // Sphere wholly inside tile 0 that partially nibbles tile 0's edge cell right up to x = -6.0
        // without touching tile 1 (`-7.0 + 0.99 = -6.01 < -6.0`).
        let d_seam = dw.carve_sphere(Vec3::new(-7.0, -1.5, -12.0), 0.99);
        assert!(d_seam.contains(&0));
        assert!(
            d_seam.contains(&1),
            "untouched neighbor tile 1 must activate on flush partial seam: {d_seam:?}"
        );
        assert!(
            dw.newly_erased_cells(1).is_empty(),
            "untouched neighbor tile 1 must have 0 newlyErasedCells"
        );
        assert_eq!(dw.newly_erased_micro_count(1), 0);
        let t1_verts = dw.cut_mesh_vertices(1);
        assert!(
            t1_verts
                .chunks_exact(8)
                .any(|v| (v[0] - (-6.0)).abs() < 1e-3 && v[3] < -0.9),
            "untouched neighbor tile 1 must emit fine inward -X seam wall at x = -6.0"
        );

        // Deep corner crater down past bedrock -4.5 across all 4 tiles.
        let d_corner = dw.carve_sphere(Vec3::new(-6.0, -2.5, -6.0), 3.0);
        assert_eq!(d_corner, vec![0, 1, 2, 3]);
        for tid in 0..4 {
            let cv = dw.cut_mesh_vertices(tid);
            assert!(
                cv.chunks_exact(8)
                    .any(|v| (v[1] - (-4.5)).abs() < 1e-3 && v[4] > 0.9),
                "tile {tid} missing bedrock cap at y=-4.5"
            );
            let gy = dw.sample_ground_y(
                if tid % 2 == 0 { -6.2 } else { -5.8 },
                if tid < 2 { -6.2 } else { -5.8 },
                1.0,
                -10.0,
            );
            assert!(
                gy.is_some_and(|y| (y - (-4.5)).abs() < 1e-3),
                "tile {tid} bedrock must survive at -4.5, got {gy:?}"
            );
        }

        // Clearing all overburden on tile 0 must free all its partial bricks and greedily merge its
        // flat 16x16 bedrock cap into 1 quad (32 floats)!
        let _ = dw.carve_box(Vec3::new(-18.5, -4.49, -18.5), Vec3::new(-5.99, 1.0, -5.99));
        let t0_top_quads = dw
            .cut_mesh_vertices(0)
            .chunks_exact(32)
            .filter(|q| (q[1] - (-4.5)).abs() < 1e-3 && q[4] > 0.9)
            .count();
        assert_eq!(
            t0_top_quads, 1,
            "fully cleared flat 16x16 bedrock tile must merge into 1 quad, got {t0_top_quads}"
        );
    }

    #[test]
    fn destruction_world_refined_collapse_strips_floating_slivers_and_replays_deterministically() {
        let mut dw = DestructionWorld::new(0.75, -4.5).unwrap();
        assert_eq!(dw.enable_refinement(8).unwrap(), 8);
        #[rustfmt::skip]
        let boxes = [
            -49.75,  0.0,  -20.5, -42.75, 12.25, -11.0, // 0: Shibuya tower
            -49.75, 12.25, -20.5, -42.75, 13.0,  -11.0, // 1: roof cap
            0.0,     0.0,    0.0,   0.75,  3.0,    0.75, // 2: slender 1-coarse-cell pillar
        ];
        assert_eq!(dw.register_boxes(&boxes, None).unwrap(), 3);

        // 1) Slice slender 1-coarse-cell pillar (`z in 0..0.75`) completely through the MIDDLE of
        //    coarse cell `gy=1` (`y=0.75..1.5`) with a 0.45m-radius capsule at `y=1.125, z=0.375`:
        //    at `z=0.047` and `z=0.703`, bottom layer `sy=0` stays grounded while top layer `sy=7`
        //    inside the SAME coarse cell `gy=1` AND upper cells `gy=2..3` are severed and must NOT float!
        let d_pillar = dw.carve_capsule(
            Vec3::new(-1.0, 1.125, 0.375),
            Vec3::new(2.0, 1.125, 0.375),
            0.45,
        );
        assert!(d_pillar.contains(&2));
        for b in dw.residual_boxes(2).chunks_exact(6) {
            assert!(
                b[4] <= 1.125 + 1e-3,
                "no floating microvoxel sliver may survive above y=1.125 cut, got y_max={}",
                b[4]
            );
        }

        // 2) Slice tower shaft with a capsule -> upper tower + roof cap detach cleanly with zero
        //    floating false solids and zero stale pages above the cut.
        let _ = dw.take_detached_clusters();
        let d_tower = dw.carve_capsule(
            Vec3::new(-50.0, 2.4, -15.75),
            Vec3::new(-42.0, 2.4, -15.75),
            5.2,
        );
        assert!(d_tower.contains(&0) && d_tower.contains(&1));
        assert!(
            dw.is_completely_removed(1),
            "roof cap must detach when refined tower shaft is severed"
        );
        let clusters = dw.take_detached_clusters();
        assert!(clusters.iter().any(|c| c.source_id == 0));
        for b in dw.residual_boxes(0).chunks_exact(6) {
            assert!(
                b[4] < 2.5,
                "surviving tower residual must be grounded below cut, got y_max={}",
                b[4]
            );
        }

        // 3) Verify 16x repeated worlds (reset via register_boxes preserving refinement=8) are bit-identical!
        let mut base_verts: Option<Vec<f32>> = None;
        let mut base_res: Option<Vec<f32>> = None;
        let mut base_ref: Option<Vec<i32>> = None;
        let mut base_full: Option<Vec<i32>> = None;
        for run in 0..16 {
            assert_eq!(dw.register_boxes(&boxes, None).unwrap(), 3);
            assert_eq!(
                dw.refinement(),
                8,
                "register_boxes must preserve refinement"
            );
            assert_eq!(
                dw.refined_page_count(),
                0,
                "register_boxes must clear pages"
            );
            let _ = dw.carve_sphere(Vec3::new(-46.25, 2.0, -15.75), 2.1);
            let _ = dw.carve_capsule(
                Vec3::new(-48.0, 2.3, -16.0),
                Vec3::new(-44.0, 2.3, -15.0),
                1.4,
            );
            let v = dw.cut_mesh_vertices(0);
            let r = dw.residual_boxes(0);
            let rf = dw.newly_refined_cells().to_vec();
            let fl = dw.newly_carved_cells().to_vec();
            if let Some(bv) = &base_verts {
                assert_eq!(&v, bv, "run {run}: cut_mesh_vertices diverged");
                assert_eq!(
                    &r,
                    base_res.as_ref().unwrap(),
                    "run {run}: residual_boxes diverged"
                );
                assert_eq!(
                    &rf,
                    base_ref.as_ref().unwrap(),
                    "run {run}: newly_refined diverged"
                );
                assert_eq!(
                    &fl,
                    base_full.as_ref().unwrap(),
                    "run {run}: newly_carved diverged"
                );
            } else {
                base_verts = Some(v);
                base_res = Some(r);
                base_ref = Some(rf);
                base_full = Some(fl);
            }
        }
    }

    #[test]
    fn destruction_world_refined_4_clamping_and_2x2x2_mask_expansion() {
        let mut dw = DestructionWorld::new(0.75, -4.5).unwrap();
        assert_eq!(dw.enable_refinement(3).unwrap(), 4);
        assert_eq!(dw.refinement(), 4);
        dw.register_boxes(&[0.0, 0.0, 0.0, 4.5, 4.5, 4.5], Some(&[DESTRUCT_ANCHORED]))
            .unwrap();
        let d = dw.carve_sphere(Vec3::new(2.25, 2.25, 2.25), 1.3);
        assert_eq!(d, vec![0]);
        let rf = dw.newly_refined_cells();
        assert!(!rf.is_empty() && rf.len().is_multiple_of(19));
        // Every 2x2x2 block in the 8x8x8 bitmask must be uniform (all 0 or all 1) when refinement == 4!
        for rec in rf.chunks_exact(19) {
            let w = &rec[3..19];
            for fy in 0..4 {
                for fz in 0..4 {
                    for fx in 0..4 {
                        let bit0 = (fx * 2) + 8 * ((fz * 2) + 8 * (fy * 2));
                        let b0 = ((w[bit0 >> 5] as u32) >> (bit0 & 31)) & 1;
                        for dy in 0..2 {
                            for dz in 0..2 {
                                for dx in 0..2 {
                                    let bit =
                                        (fx * 2 + dx) + 8 * ((fz * 2 + dz) + 8 * (fy * 2 + dy));
                                    let b = ((w[bit >> 5] as u32) >> (bit & 31)) & 1;
                                    assert_eq!(
                                        b, b0,
                                        "refinement=4 must emit uniform 2x2x2 blocks"
                                    );
                                }
                            }
                        }
                    }
                }
            }
        }
        // Cavity must also be watertight!
        let verts = dw.cut_mesh_vertices(0);
        let mut flux = Vec3::ZERO;
        for q in 0..(verts.len() / 32) {
            let pt = |k: usize| {
                let o = (q * 4 + k) * 8;
                Vec3::new(verts[o], verts[o + 1], verts[o + 2])
            };
            let (p0, p1, p2, p3) = (pt(0), pt(1), pt(2), pt(3));
            flux += 0.5 * ((p1 - p0).cross(p2 - p0) + (p2 - p0).cross(p3 - p0));
        }
        assert!(
            flux.length() < 1e-3,
            "refinement=4 cavity must be watertight (flux={flux:?})"
        );
    }

    #[test]
    fn destruction_world_newly_fractured_grains_lattice_clip_through_cut_and_determinism() {
        let mut dw = DestructionWorld::new(0.75, -4.5).unwrap();
        assert_eq!(dw.enable_refinement(8).unwrap(), 8);
        let grain = 0.75_f64 * 0.01;

        // 1) Through-cut on a thin wall at negative coordinates: grains must sit on the surviving
        //    freshly exposed rim at exact cell_size/100 (7.5 mm) lattice centers with outward normals.
        let wall = [-12.0_f32, 0.0, -6.0, -6.0, 6.0, -5.25];
        dw.register_boxes(&wall, Some(&[DESTRUCT_ANCHORED]))
            .unwrap();
        assert!(dw.newly_fractured_grains(192).is_empty());

        let cap_a = Vec3::new(-9.0, 3.0, -7.0);
        let cap_b = Vec3::new(-9.0, 3.0, -4.2);
        let cap_r = 1.6_f32;
        let dirty = dw.carve_capsule(cap_a, cap_b, cap_r);
        assert_eq!(dirty, vec![0]);
        assert!(dw.newly_fractured_grains(0).is_empty());

        let grains = dw.newly_fractured_grains(192);
        assert!(!grains.is_empty() && grains.len().is_multiple_of(7));
        assert!(grains.len() <= 192 * 7);
        assert!(
            grains.len() >= 48 * 7,
            "through-cut should produce rich rim grains, got {}",
            grains.len() / 7
        );

        let mut dir_bits = 0_u8;
        let mut unique_keys = std::collections::HashSet::new();
        for g in grains.chunks_exact(7) {
            let p = Vec3::new(g[0], g[1], g[2]);
            let n = Vec3::new(g[3], g[4], g[5]);
            let sid = g[6] as u32;
            assert_eq!(sid, 0);
            // Exact global /100 lattice verification (including negative coords).
            for c in [p.x, p.y, p.z] {
                let q = f64::from(c) / grain - 0.5;
                let err = (q - q.round()).abs();
                assert!(
                    err < 2e-3,
                    "grain coord {c} not on exact cell_size/100 lattice (q={q}, err={err})"
                );
            }
            let key = [
                (f64::from(p.x) / grain - 0.5).round() as i32,
                (f64::from(p.y) / grain - 0.5).round() as i32,
                (f64::from(p.z) / grain - 0.5).round() as i32,
            ];
            assert!(
                unique_keys.insert(key),
                "duplicate /100 lattice grain {key:?}"
            );
            // Exact solid bounds & bedrock clipping.
            assert!(
                p.x >= wall[0]
                    && p.x <= wall[3]
                    && p.y >= wall[1]
                    && p.y <= wall[4]
                    && p.z >= wall[2]
                    && p.z <= wall[5],
                "grain {p:?} outside solid bounds"
            );
            assert!(p.y >= -4.5, "grain below bedrock: {p:?}");
            // Exact brush containment (within capsule).
            let ab = cap_b - cap_a;
            let t = ((p - cap_a).dot(ab) / ab.length_squared()).clamp(0.0, 1.0);
            let axis_pt = cap_a + ab * t;
            assert!(
                (p - axis_pt).length() <= cap_r + 1e-4,
                "grain {p:?} outside capsule brush"
            );
            // Unit normal pointing out into the cavity.
            assert!((n.length() - 1.0).abs() < 1e-4, "non-unit normal {n:?}");
            assert!(
                n.dot(axis_pt - p) > 0.0,
                "normal {n:?} must point into cavity toward {axis_pt:?} from {p:?}"
            );
            // Surviving rim evidence: radial distance from hole center must be near outer rim (>= r - 0.25),
            // NOT scattered in the empty center of the through-cut!
            let radial = ((p.x - cap_a.x).powi(2) + (p.y - cap_a.y).powi(2)).sqrt();
            assert!(
                radial >= cap_r - 0.25,
                "through-cut grain should hug surviving rim (radial={radial}, r={cap_r})"
            );
            if n.x > 0.5 {
                dir_bits |= 1 << 0;
            } else if n.x < -0.5 {
                dir_bits |= 1 << 1;
            } else if n.y > 0.5 {
                dir_bits |= 1 << 2;
            } else if n.y < -0.5 {
                dir_bits |= 1 << 3;
            }
        }
        assert_eq!(
            dir_bits, 0b1111,
            "through-cut rim must distribute across all 4 wall-plane cavity directions (+X,-X,+Y,-Y), got {dir_bits:#b}"
        );

        // Repeated identical carve & empty-air carve must emit ZERO grains.
        assert!(dw.carve_capsule(cap_a, cap_b, cap_r).is_empty());
        assert!(dw.newly_fractured_grains(192).is_empty());
        assert!(
            dw.carve_sphere(Vec3::new(100.0, 20.0, 100.0), 2.0)
                .is_empty()
        );
        assert!(dw.newly_fractured_grains(192).is_empty());

        // 2) Multi-source distribution + bedrock clipping + wiped small slab fallback + determinism.
        let multi = [
            -6.0_f32, -5.25, -6.0, 0.0, 0.0, 6.0, // tile 0 (terrain)
            0.0, -5.25, -6.0, 6.0, 0.0, 6.0, // tile 1 (terrain)
            -0.6, 0.0, -0.6, 0.6, 0.6, 0.6, // small block 2 (completely wiped by sphere)
        ];
        let mut baseline: Option<Vec<f32>> = None;
        for run in 0..8 {
            dw.register_boxes(&multi, Some(&[DESTRUCT_ANCHORED; 3]))
                .unwrap();
            assert!(dw.newly_fractured_grains(192).is_empty());
            let _ = dw.carve_sphere(Vec3::new(0.0, -2.5, 0.0), 3.6);
            let out = dw.newly_fractured_grains(192);
            assert_eq!(out.len(), 192 * 7);
            let mut seen_src = [0_usize; 3];
            for g in out.chunks_exact(7) {
                let sid = g[6] as usize;
                assert!(sid < 3);
                seen_src[sid] += 1;
                assert!(g[1] >= -4.5, "terrain grain violated bedrock: y={}", g[1]);
                let n = Vec3::new(g[3], g[4], g[5]);
                assert!((n.length() - 1.0).abs() < 1e-4);
            }
            assert!(
                seen_src[0] > 0 && seen_src[1] > 0 && seen_src[2] > 0,
                "grains must distribute across all hit sources (incl. wiped source 2): {seen_src:?}"
            );
            if let Some(base) = &baseline {
                assert_eq!(&out, base, "run {run}: newly_fractured_grains diverged");
            } else {
                baseline = Some(out);
            }
        }
    }

    #[test]
    fn destruction_world_refined_uniform_capsule_merges_residuals_and_stays_watertight() {
        let mut dw = DestructionWorld::new(0.75, -4.5).unwrap();
        assert_eq!(dw.enable_refinement(8).unwrap(), 8);
        let slab = [0.0_f32, 0.0, 0.0, 24.0, 12.0, 12.0];
        // Short 2m capsule vs long 14m capsule: the extra 12m (16 coarse cells) of cylindrical shaft
        // must merge across uniform X bricks so residual & quad counts barely grow!
        dw.register_boxes(&slab, Some(&[DESTRUCT_ANCHORED]))
            .unwrap();
        let _ = dw.carve_capsule(Vec3::new(11.0, 6.0, 6.0), Vec3::new(13.0, 6.0, 6.0), 2.8);
        let short_res = dw.residual_boxes(0).len() / 6;
        let short_quads = dw.cut_mesh_vertices(0).len() / 32;

        dw.register_boxes(&slab, Some(&[DESTRUCT_ANCHORED]))
            .unwrap();
        let dirty = dw.carve_capsule(Vec3::new(5.0, 6.0, 6.0), Vec3::new(19.0, 6.0, 6.0), 2.8);
        assert_eq!(dirty, vec![0]);

        let long_res = dw.residual_boxes(0).len() / 6;
        let verts = dw.cut_mesh_vertices(0);
        let long_quads = verts.len() / 32;
        assert!(
            long_res <= short_res + 200,
            "uniform cross-brick merging must collapse 12m shaft residuals (short={short_res}, long={long_res})"
        );
        assert!(
            long_quads <= short_quads + 400,
            "uniform cross-brick merging must collapse 12m shaft quads (short={short_quads}, long={long_quads})"
        );

        // Enclosed capsule cavity MUST remain strictly watertight (zero net signed area flux)!
        let mut flux = Vec3::ZERO;
        for q in 0..long_quads {
            let pt = |k: usize| {
                let o = (q * 4 + k) * 8;
                Vec3::new(verts[o], verts[o + 1], verts[o + 2])
            };
            let (p0, p1, p2, p3) = (pt(0), pt(1), pt(2), pt(3));
            flux += 0.5 * ((p1 - p0).cross(p2 - p0) + (p2 - p0).cross(p3 - p0));
        }
        assert!(
            flux.length() < 1e-2,
            "merged uniform capsule cavity must be watertight (flux={flux:?})"
        );
    }
}
