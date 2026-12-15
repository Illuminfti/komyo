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

#[derive(Clone, Debug)]
struct ActiveBoxGrid {
    origin: IVec3,
    dims: [usize; 3],
    /// `0 = solid`, `1 = erased`, `2 = bedrock (solid, uncarvable below bedrock_y)`
    cells: Vec<u8>,
    solid_count: u32,
    residual_aabbs: Vec<f32>,
    cut_vertices: Vec<f32>,
    cut_indices: Vec<u32>,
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
    fn is_solid(&self, lx: usize, ly: usize, lz: usize) -> bool {
        self.cells[self.idx(lx, ly, lz)] != 1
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
    boxes: Vec<RegisteredBox>,
    /// Global bit-packed set of erased `(gx, gy, gz)` grid cells across all blasts (for cross-seam checks).
    global_carved: BitCellSet,
    /// Packed `[gx, gy, gz, ...]` touched by the most recent carve (including empty air + detached).
    last_newly_carved: Vec<i32>,
    /// Per-source `[gx, gy, gz, ...]` erased during the most recent carve only (cleared on next carve).
    last_newly_erased: HashMap<usize, Vec<i32>>,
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
            boxes: Vec::new(),
            global_carved: BitCellSet::default(),
            last_newly_carved: Vec::new(),
            last_newly_erased: HashMap::new(),
            pending_clusters: Vec::new(),
            retained_cluster_meshes: HashMap::new(),
            retained_cluster_voxels: HashMap::new(),
            last_fracture: FracturedCluster::default(),
            drained_cluster_ids: Vec::new(),
            next_cluster_id: 1,
        })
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
        self.last_newly_carved.clear();
        self.last_newly_erased.clear();
        self.pending_clusters.clear();
        self.retained_cluster_meshes.clear();
        self.retained_cluster_voxels.clear();
        self.last_fracture = FracturedCluster::default();
        self.drained_cluster_ids.clear();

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
            solid_count,
            residual_aabbs: Vec::new(),
            cut_vertices: Vec::new(),
            cut_indices: Vec::new(),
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

    /// Carve a spherical blast into registered boxes. Returns sorted dirty `source_id`s.
    pub fn carve_sphere(&mut self, center: Vec3, radius: f32) -> Vec<u32> {
        if !center.is_finite() || !radius.is_finite() || radius <= 0.0 {
            self.last_newly_carved.clear();
            return Vec::new();
        }
        let bmin = center - Vec3::splat(radius);
        let bmax = center + Vec3::splat(radius);
        self.carve_with_predicate(
            bmin,
            bmax,
            center,
            |mn, mx| Self::box_intersects_sphere(mn, mx, center, radius),
            |cmin, cmax| Self::box_intersects_sphere(cmin, cmax, center, radius),
        )
    }

    /// Carve a capsule tunnel (`a -> b`, `radius`) into registered boxes. Returns dirty `source_id`s.
    pub fn carve_capsule(&mut self, a: Vec3, b: Vec3, radius: f32) -> Vec<u32> {
        if !a.is_finite() || !b.is_finite() || !radius.is_finite() || radius <= 0.0 {
            self.last_newly_carved.clear();
            return Vec::new();
        }
        let bmin = a.min(b) - Vec3::splat(radius);
        let bmax = a.max(b) + Vec3::splat(radius);
        let center = (a + b) * 0.5;
        self.carve_with_predicate(
            bmin,
            bmax,
            center,
            |mn, mx| Self::box_intersects_capsule(mn, mx, a, b, radius),
            |cmin, cmax| Self::box_intersects_capsule(cmin, cmax, a, b, radius),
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
            return Vec::new();
        }
        let center = (min + max) * 0.5;
        self.carve_with_predicate(
            min,
            max,
            center,
            |mn, mx| Self::box_intersects_aabb(mn, mx, min, max),
            |cmin, cmax| Self::box_intersects_aabb(cmin, cmax, min, max),
        )
    }

    #[allow(
        clippy::cast_possible_truncation,
        clippy::cast_precision_loss,
        clippy::too_many_lines
    )]
    fn carve_with_predicate<FB, FC>(
        &mut self,
        brush_min: Vec3,
        brush_max: Vec3,
        blast_origin: Vec3,
        box_hit: FB,
        cell_hit: FC,
    ) -> Vec<u32>
    where
        FB: Fn(Vec3, Vec3) -> bool,
        FC: Fn(Vec3, Vec3) -> bool,
    {
        // Release meshes from clusters drained on a prior frame so memory stays bounded.
        for cid in self.drained_cluster_ids.drain(..) {
            self.retained_cluster_meshes.remove(&cid);
            self.retained_cluster_voxels.remove(&cid);
        }
        self.last_newly_carved.clear();
        self.last_newly_erased.clear();
        let mut newly_carved_set = BitCellSet::default();

        // 1) Record EVERY global grid cell touched by the brush (including empty air next to facades).
        let gmin = self.world_to_cell(brush_min);
        let gmax = self.world_to_cell(brush_max);
        let cs = self.cell_size;
        for gy in gmin.y..=gmax.y {
            let cy0 = gy as f32 * cs;
            let cy1 = cy0 + cs;
            if cy1 <= self.bedrock_y + 1e-4 {
                continue;
            }
            for gz in gmin.z..=gmax.z {
                let cz0 = gz as f32 * cs;
                let cz1 = cz0 + cs;
                for gx in gmin.x..=gmax.x {
                    let cx0 = gx as f32 * cs;
                    let cx1 = cx0 + cs;
                    if cell_hit(Vec3::new(cx0, cy0, cz0), Vec3::new(cx1, cy1, cz1)) {
                        let g = IVec3::new(gx, gy, gz);
                        newly_carved_set.insert(g);
                        self.global_carved.insert(g);
                    }
                }
            }
        }

        // 2) Carve intersecting boxes using clamped brush-to-grid cell ranges.
        let n_boxes = self.boxes.len();
        let mut dirty_mask = vec![false; n_boxes];
        let mut dirty_any = false;
        for (i, dirty_slot) in dirty_mask.iter_mut().enumerate() {
            if self.boxes[i].completely_removed
                || (self.boxes[i].flags & DESTRUCT_INDESTRUCTIBLE) != 0
            {
                continue;
            }
            if !box_hit(self.boxes[i].min, self.boxes[i].max) {
                continue;
            }
            self.activate_box(i);
            let bmin = self.boxes[i].min;
            let bmax = self.boxes[i].max;
            let is_terrain = bmin.y < -0.05;
            let mut changed = false;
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
                                if grid.cells[idx] != 0 {
                                    continue; // already erased (1) or bedrock (2)
                                }
                                let (cmin, cmax) =
                                    grid.clipped_cell_bounds(bmin, bmax, cs, lx, ly, lz);
                                if is_terrain && cmax.y <= self.bedrock_y + 1e-4 {
                                    continue;
                                }
                                if cell_hit(cmin, cmax) {
                                    grid.cells[idx] = 1;
                                    grid.solid_count = grid.solid_count.saturating_sub(1);
                                    let gx = grid.origin.x + lx as i32;
                                    let gy = grid.origin.y + ly as i32;
                                    let gz = grid.origin.z + lz as i32;
                                    erased_buf.extend_from_slice(&[gx, gy, gz]);
                                    let gv = IVec3::new(gx, gy, gz);
                                    newly_carved_set.insert(gv);
                                    self.global_carved.insert(gv);
                                    changed = true;
                                }
                            }
                        }
                    }
                    if !erased_buf.is_empty() {
                        self.last_newly_erased.insert(i, erased_buf);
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
                if self.resolve_box_structural_support(id, blast_origin, &mut newly_carved_set) {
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
        let mut support_seeds: Vec<usize> = (0..n_boxes).filter(|&id| dirty_mask[id]).collect();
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
                    for &up_id in &b.supports {
                        let ub = &self.boxes[up_id];
                        if ub.min.y >= -0.05
                            && !ub.completely_removed
                            && ub.active.is_some()
                            && (ub.flags & (DESTRUCT_ANCHORED | DESTRUCT_INDESTRUCTIBLE)) == 0
                            && !in_comp[up_id]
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

        // Also mark adjacent seam neighbors of dirty boxes so cross-seam cut faces update accurately,
        // INCLUDING untouched neighbor boxes whose seam face borders a newly carved cell (e.g. carve
        // wholly within one terrain tile ending flush at its shared edge with an untouched neighbor).
        let mut rebuild_mask = dirty_mask.clone();
        let mut untouched_mask = vec![false; n_boxes];
        for (id, &is_dirty) in dirty_mask.iter().enumerate() {
            if !is_dirty {
                continue;
            }
            let erased_slice = self
                .last_newly_erased
                .get(&id)
                .map_or(&[][..], Vec::as_slice);
            for &nb in &self.boxes[id].neighbors {
                if self.boxes[nb].completely_removed {
                    continue;
                }
                if self.boxes[nb].active.is_some() {
                    rebuild_mask[nb] = true;
                } else if !erased_slice.is_empty() && !untouched_mask[nb] {
                    let omin = self.boxes[nb].min;
                    let omax = self.boxes[nb].max;
                    let seam_pad = cs + 0.08;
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
                        untouched_mask[nb] = true;
                    }
                }
            }
        }
        for (nb, &want) in untouched_mask.iter().enumerate() {
            if want && self.boxes[nb].active.is_none() && !self.boxes[nb].completely_removed {
                self.activate_box(nb);
                rebuild_mask[nb] = true;
            }
        }

        // 4) Rebuild greedy residual AABBs, interior cut-face meshes, and erased cell lists
        //    in strict ascending `source_id` order.
        let mut out = Vec::new();
        for id in 0..n_boxes {
            if rebuild_mask[id] {
                self.rebuild_box_outputs(id);
                dirty_mask[id] = true;
            }
            if dirty_mask[id] {
                out.push(id as u32);
            }
        }

        self.finalize_newly_carved(&newly_carved_set);
        out
    }

    fn finalize_newly_carved(&mut self, set: &BitCellSet) {
        set.push_sorted_coords(&mut self.last_newly_carved);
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
                                if !grid.is_solid(lx, ly, lz) {
                                    continue;
                                }
                                let (cmin, cmax) = grid.clipped_cell_bounds(
                                    s.min,
                                    s.max,
                                    self.cell_size,
                                    lx,
                                    ly,
                                    lz,
                                );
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
                            let (cmin, _) =
                                grid.clipped_cell_bounds(b.min, b.max, self.cell_size, lx, ly, lz);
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
                        if !ogrid.is_solid(lx, ly, lz) {
                            continue;
                        }
                        let (omin, omax) = ogrid.clipped_cell_bounds(
                            other.min,
                            other.max,
                            self.cell_size,
                            lx,
                            ly,
                            lz,
                        );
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

    /// Run local BFS inside active box `id` to detach any unsupported connected solid
    /// components (including standalone floating slabs!) into [`DestructionCluster`]s.
    #[allow(
        clippy::cast_possible_truncation,
        clippy::cast_precision_loss,
        clippy::too_many_lines
    )]
    fn resolve_box_structural_support(
        &mut self,
        id: usize,
        blast_origin: Vec3,
        newly_carved_set: &mut BitCellSet,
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
        let mut queue: VecDeque<usize> = VecDeque::new();
        for ly in 0..dy {
            for lz in 0..dz {
                for lx in 0..dx {
                    let idx = (ly * dz + lz) * dx + lx;
                    let cell_val = grid.cells[idx];
                    if cell_val == 1 {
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
        let stride_z = dx;
        let stride_y = dx * dz;
        while let Some(cur) = queue.pop_front() {
            let lx = cur % dx;
            let rem = cur / dx;
            let lz = rem % dz;
            let ly = rem / dz;
            if lx > 0 && state[cur - 1] == 1 {
                state[cur - 1] = 2;
                queue.push_back(cur - 1);
            }
            if lx + 1 < dx && state[cur + 1] == 1 {
                state[cur + 1] = 2;
                queue.push_back(cur + 1);
            }
            if lz > 0 && state[cur - stride_z] == 1 {
                state[cur - stride_z] = 2;
                queue.push_back(cur - stride_z);
            }
            if lz + 1 < dz && state[cur + stride_z] == 1 {
                state[cur + stride_z] = 2;
                queue.push_back(cur + stride_z);
            }
            if ly > 0 && state[cur - stride_y] == 1 {
                state[cur - stride_y] = 2;
                queue.push_back(cur - stride_y);
            }
            if ly + 1 < dy && state[cur + stride_y] == 1 {
                state[cur + stride_y] = 2;
                queue.push_back(cur + stride_y);
            }
        }

        self.detach_unsupported_components_for_box(id, &mut state, blast_origin, newly_carved_set)
    }

    /// Joint order-independent groundedness BFS across an active non-terrain component.
    /// Support propagates between active neighbors ONLY from cells already proven reachable from
    /// true ground, bedrock, or an externally grounded intact/anchored/terrain neighbor, so
    /// severed upper halves of adjacent boxes can never mutually or transiently prop each other up.
    fn resolve_active_component_structural_support(
        &mut self,
        comp_vec: &[usize],
        in_comp: &[bool],
        blast_origin: Vec3,
        newly_carved_set: &mut BitCellSet,
    ) -> Vec<usize> {
        let n_comp = comp_vec.len();
        let mut id_to_ci = vec![u32::MAX; self.boxes.len()];
        for (ci, &id) in comp_vec.iter().enumerate() {
            id_to_ci[id] = ci as u32;
        }

        let cs = self.cell_size;
        let eps = 0.08_f32;
        let mut states: Vec<Vec<u8>> = Vec::with_capacity(n_comp);
        let mut queue: VecDeque<(usize, usize)> = VecDeque::new();
        let mut comp_neighbors: Vec<Vec<usize>> = vec![Vec::new(); n_comp];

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
                        let (cmin, cmax) = grid.clipped_cell_bounds(bmin, bmax, cs, lx, ly, lz);
                        let grounded = cell_val == 2 || cmin.y <= self.ground_y + 0.06;
                        let supported = grounded
                            || (!ext_grounded.is_empty()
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

        // Joint BFS: intra-box 6-connected propagation + cross-box propagation from proven-grounded cells.
        while let Some((ci, cur)) = queue.pop_front() {
            let id = comp_vec[ci];
            let b = &self.boxes[id];
            let Some(grid) = b.active.as_ref() else {
                continue;
            };
            let [dx, dy, dz] = grid.dims;
            let stride_z = dx;
            let stride_y = dx * dz;
            let lx = cur % dx;
            let rem = cur / dx;
            let lz = rem % dz;
            let ly = rem / dz;

            {
                let st = &mut states[ci];
                if lx > 0 && st[cur - 1] == 1 {
                    st[cur - 1] = 2;
                    queue.push_back((ci, cur - 1));
                }
                if lx + 1 < dx && st[cur + 1] == 1 {
                    st[cur + 1] = 2;
                    queue.push_back((ci, cur + 1));
                }
                if lz > 0 && st[cur - stride_z] == 1 {
                    st[cur - stride_z] = 2;
                    queue.push_back((ci, cur - stride_z));
                }
                if lz + 1 < dz && st[cur + stride_z] == 1 {
                    st[cur + stride_z] = 2;
                    queue.push_back((ci, cur + stride_z));
                }
                if ly > 0 && st[cur - stride_y] == 1 {
                    st[cur - stride_y] = 2;
                    queue.push_back((ci, cur - stride_y));
                }
                if ly + 1 < dy && st[cur + stride_y] == 1 {
                    st[cur + stride_y] = 2;
                    queue.push_back((ci, cur + stride_y));
                }
            }

            if comp_neighbors[ci].is_empty() {
                continue;
            }
            let (umin, umax) = grid.clipped_cell_bounds(b.min, b.max, cs, lx, ly, lz);
            let qmin = umin - Vec3::splat(eps);
            let qmax = umax + Vec3::splat(eps);
            for &cj in &comp_neighbors[ci] {
                let nid = comp_vec[cj];
                let other = &self.boxes[nid];
                if !Self::box_intersects_aabb(qmin, qmax, other.min, other.max) {
                    continue;
                }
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
                for oly in (y0 as usize)..=(y1 as usize) {
                    for olz in (z0 as usize)..=(z1 as usize) {
                        for olx in (x0 as usize)..=(x1 as usize) {
                            let nidx = ogrid.idx(olx, oly, olz);
                            if ost[nidx] != 1 {
                                continue;
                            }
                            let (vmin, vmax) =
                                ogrid.clipped_cell_bounds(other.min, other.max, cs, olx, oly, olz);
                            if umin.y <= vmin.y + eps
                                && Self::box_intersects_aabb(qmin, qmax, vmin, vmax)
                            {
                                ost[nidx] = 2;
                                queue.push_back((cj, nidx));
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
            if self.detach_unsupported_components_for_box(
                id,
                &mut states[ci],
                blast_origin,
                newly_carved_set,
            ) {
                detached_ids.push(id);
            }
        }
        detached_ids
    }

    fn detach_unsupported_components_for_box(
        &mut self,
        id: usize,
        state: &mut [u8],
        blast_origin: Vec3,
        newly_carved_set: &mut BitCellSet,
    ) -> bool {
        let bmin = self.boxes[id].min;
        let bmax = self.boxes[id].max;
        let cs = self.cell_size;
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

            // Erase detached cells from the source box + record them in newly_carved_set.
            if let Some(g) = &mut self.boxes[id].active {
                let erased_entry = self.last_newly_erased.entry(id).or_default();
                for &(lx, ly, lz, _, _) in &comp {
                    let idx = g.idx(lx, ly, lz);
                    if g.cells[idx] != 1 {
                        g.cells[idx] = 1;
                        g.solid_count = g.solid_count.saturating_sub(1);
                        let gx = origin.x + lx as i32;
                        let gy = origin.y + ly as i32;
                        let gz = origin.z + lz as i32;
                        erased_entry.extend_from_slice(&[gx, gy, gz]);
                        let gv = IVec3::new(gx, gy, gz);
                        newly_carved_set.insert(gv);
                        self.global_carved.insert(gv);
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
        let mut emit = |n: [f32; 3], pts: [[f32; 3]; 4], uvs: [[f32; 2]; 4]| {
            let bi = (verts.len() / 8) as u32;
            for k in 0..4 {
                verts.extend_from_slice(&[
                    pts[k][0], pts[k][1], pts[k][2], n[0], n[1], n[2], uvs[k][0], uvs[k][1],
                ]);
            }
            idxs.extend_from_slice(&[bi, bi + 1, bi + 2, bi, bi + 2, bi + 3]);
        };
        for &(lx, ly, lz, mn, mx) in comp {
            let x = lx - min_x;
            let y = ly - min_y;
            let z = lz - min_z;
            let p0 = mn - center;
            let p1 = mx - center;
            if x + 1 >= sx || !occ[oidx(x + 1, y, z)] {
                emit(
                    [1.0, 0.0, 0.0],
                    [
                        [p1.x, p0.y, p1.z],
                        [p1.x, p0.y, p0.z],
                        [p1.x, p1.y, p0.z],
                        [p1.x, p1.y, p1.z],
                    ],
                    [[p1.z, p0.y], [p0.z, p0.y], [p0.z, p1.y], [p1.z, p1.y]],
                );
            }
            if x == 0 || !occ[oidx(x - 1, y, z)] {
                emit(
                    [-1.0, 0.0, 0.0],
                    [
                        [p0.x, p0.y, p0.z],
                        [p0.x, p0.y, p1.z],
                        [p0.x, p1.y, p1.z],
                        [p0.x, p1.y, p0.z],
                    ],
                    [[p0.z, p0.y], [p1.z, p0.y], [p1.z, p1.y], [p0.z, p1.y]],
                );
            }
            if y + 1 >= sy || !occ[oidx(x, y + 1, z)] {
                emit(
                    [0.0, 1.0, 0.0],
                    [
                        [p0.x, p1.y, p1.z],
                        [p1.x, p1.y, p1.z],
                        [p1.x, p1.y, p0.z],
                        [p0.x, p1.y, p0.z],
                    ],
                    [[p0.x, p1.z], [p1.x, p1.z], [p1.x, p0.z], [p0.x, p0.z]],
                );
            }
            if y == 0 || !occ[oidx(x, y - 1, z)] {
                emit(
                    [0.0, -1.0, 0.0],
                    [
                        [p0.x, p0.y, p0.z],
                        [p1.x, p0.y, p0.z],
                        [p1.x, p0.y, p1.z],
                        [p0.x, p0.y, p1.z],
                    ],
                    [[p0.x, p0.z], [p1.x, p0.z], [p1.x, p1.z], [p0.x, p1.z]],
                );
            }
            if z + 1 >= sz || !occ[oidx(x, y, z + 1)] {
                emit(
                    [0.0, 0.0, 1.0],
                    [
                        [p0.x, p0.y, p1.z],
                        [p1.x, p0.y, p1.z],
                        [p1.x, p1.y, p1.z],
                        [p0.x, p1.y, p1.z],
                    ],
                    [[p0.x, p0.y], [p1.x, p0.y], [p1.x, p1.y], [p0.x, p1.y]],
                );
            }
            if z == 0 || !occ[oidx(x, y, z - 1)] {
                emit(
                    [0.0, 0.0, -1.0],
                    [
                        [p1.x, p0.y, p0.z],
                        [p0.x, p0.y, p0.z],
                        [p0.x, p1.y, p0.z],
                        [p1.x, p1.y, p0.z],
                    ],
                    [[p1.x, p0.y], [p0.x, p0.y], [p0.x, p1.y], [p1.x, p1.y]],
                );
            }
        }
        (verts, idxs)
    }

    /// Check whether a world point just outside a face lies inside a solid cell of any neighbor box
    /// (for cross-tile terrain seams such as the 4-tile corner at `x = -6, z = -6`).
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
                && ogrid.is_solid(lx as usize, ly as usize, lz as usize)
            {
                return true;
            }
        }
        false
    }

    /// Rebuild greedy-merged clipped residual AABBs, newly exposed interior cut-face
    /// mesh ONLY (no exterior art faces, plus rendered bedrock cap at `bedrock_y`),
    /// and complete erased cell coordinate list for box `id`.
    #[allow(
        clippy::cast_possible_truncation,
        clippy::cast_precision_loss,
        clippy::too_many_lines
    )]
    fn rebuild_box_outputs(&mut self, id: usize) {
        let bmin = self.boxes[id].min;
        let bmax = self.boxes[id].max;
        let cs = self.cell_size;
        let is_terrain = bmin.y < -0.05;
        let Some(grid_ro) = self.boxes[id].active.as_ref() else {
            return;
        };
        if grid_ro.solid_count == 0 {
            self.boxes[id].completely_removed = true;
            // Free per-box grid & mesh buffers immediately once fully demolished.
            self.boxes[id].active = None;
            return;
        }
        let [dx, dy, dz] = grid_ro.dims;
        let origin = grid_ro.origin;
        let cells_snapshot = grid_ro.cells.clone();

        // 1) 3D greedy AABB merger over remaining solid cells (clipped strictly to [bmin..bmax]).
        let mut visited = vec![false; dx * dy * dz];
        let mut residual_aabbs = Vec::new();
        let cidx = |x: usize, y: usize, z: usize| (y * dz + z) * dx + x;
        for ly in 0..dy {
            for lz in 0..dz {
                for lx in 0..dx {
                    let i = cidx(lx, ly, lz);
                    if cells_snapshot[i] == 1 || visited[i] {
                        continue;
                    }
                    let mut wx = 1;
                    while lx + wx < dx
                        && cells_snapshot[cidx(lx + wx, ly, lz)] != 1
                        && !visited[cidx(lx + wx, ly, lz)]
                    {
                        wx += 1;
                    }
                    let mut wz = 1;
                    'grow_z: while lz + wz < dz {
                        for x in lx..(lx + wx) {
                            let j = cidx(x, ly, lz + wz);
                            if cells_snapshot[j] == 1 || visited[j] {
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
                                if cells_snapshot[j] == 1 || visited[j] {
                                    break 'grow_y;
                                }
                            }
                        }
                        wy += 1;
                    }
                    for y in ly..(ly + wy) {
                        for z in lz..(lz + wz) {
                            for x in lx..(lx + wx) {
                                visited[cidx(x, y, z)] = true;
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

        // 3) Newly exposed INTERIOR cut-face quads ONLY (plus bedrock cap at bedrock_y),
        //    greedily merged per cardinal orientation within this source only,
        //    strictly clipped to original [bmin..bmax], with cross-seam tile continuity!
        let mut cut_vertices = Vec::new();
        let mut cut_indices = Vec::new();
        let emit_face = |verts: &mut Vec<f32>,
                         idxs: &mut Vec<u32>,
                         n: [f32; 3],
                         pts: [[f32; 3]; 4],
                         uvs: [[f32; 2]; 4]| {
            let bi = (verts.len() / 8) as u32;
            for k in 0..4 {
                verts.extend_from_slice(&[
                    pts[k][0], pts[k][1], pts[k][2], n[0], n[1], n[2], uvs[k][0], uvs[k][1],
                ]);
            }
            idxs.extend_from_slice(&[bi, bi + 1, bi + 2, bi, bi + 2, bi + 3]);
        };

        let mut xs = Vec::with_capacity(dx);
        for lx in 0..dx {
            let gx = origin.x + lx as i32;
            let a = (gx as f32 * cs).max(bmin.x);
            let b = ((gx + 1) as f32 * cs).min(bmax.x);
            xs.push((a, b, b > a + 1e-5));
        }
        let mut ys = Vec::with_capacity(dy);
        for ly in 0..dy {
            let gy = origin.y + ly as i32;
            let a = (gy as f32 * cs).max(bmin.y);
            let b = ((gy + 1) as f32 * cs).min(bmax.y);
            ys.push((a, b, b > a + 1e-5));
        }
        let mut zs = Vec::with_capacity(dz);
        for lz in 0..dz {
            let gz = origin.z + lz as i32;
            let a = (gz as f32 * cs).max(bmin.z);
            let b = ((gz + 1) as f32 * cs).min(bmax.z);
            zs.push((a, b, b > a + 1e-5));
        }

        // Face flag bits: 0=+X, 1=-X, 2=+Y, 3=-Y, 4=+Z, 5=-Z, 6=bedrock_cap (+Y clamped to bedrock_y).
        let mut face_flags = vec![0_u8; dx * dy * dz];
        let mut slice_x = vec![0_u8; dx];
        let mut slice_y = vec![0_u8; dy];
        let mut slice_z = vec![0_u8; dz];

        for (ly, &(y0, y1, y_ok)) in ys.iter().enumerate() {
            if !y_ok {
                continue;
            }
            let gy = origin.y + ly as i32;
            let mid_y = (y0 + y1) * 0.5;
            for (lz, &(z0, z1, z_ok)) in zs.iter().enumerate() {
                if !z_ok {
                    continue;
                }
                let gz = origin.z + lz as i32;
                let mid_z = (z0 + z1) * 0.5;
                for (lx, &(x0, x1, x_ok)) in xs.iter().enumerate() {
                    if !x_ok {
                        continue;
                    }
                    let i = cidx(lx, ly, lz);
                    let cell = cells_snapshot[i];
                    if cell == 1 {
                        continue;
                    }
                    let gx = origin.x + lx as i32;
                    let mid_x = (x0 + x1) * 0.5;
                    let should_emit = |dlx: i32, dly: i32, dlz: i32| -> bool {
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
                            // Inside this box: emit ONLY if neighbor cell was erased!
                            #[allow(clippy::cast_sign_loss)]
                            return cells_snapshot[cidx(nx as usize, ny as usize, nz as usize)]
                                == 1;
                        }
                        // At box boundary: emit ONLY if adjacent global cell was carved
                        // AND no intact/solid neighbor box still covers that seam!
                        let ng = IVec3::new(gx + dlx, gy + dly, gz + dlz);
                        if !self.global_carved.contains(ng) {
                            return false;
                        }
                        let probe = Vec3::new(
                            if dlx > 0 {
                                x1 + 0.04
                            } else if dlx < 0 {
                                x0 - 0.04
                            } else {
                                mid_x
                            },
                            if dly > 0 {
                                y1 + 0.04
                            } else if dly < 0 {
                                y0 - 0.04
                            } else {
                                mid_y
                            },
                            if dlz > 0 {
                                z1 + 0.04
                            } else if dlz < 0 {
                                z0 - 0.04
                            } else {
                                mid_z
                            },
                        );
                        // Only emit seam wall when another box originally bordered this face (cross-tile seam),
                        // NOT on free exterior walls that already have bespoke art!
                        let had_neighbor_box = self.boxes[id].neighbors.iter().any(|&nb| {
                            let o = &self.boxes[nb];
                            probe.x >= o.min.x - 0.02
                                && probe.x <= o.max.x + 0.02
                                && probe.y >= o.min.y - 0.02
                                && probe.y <= o.max.y + 0.02
                                && probe.z >= o.min.z - 0.02
                                && probe.z <= o.max.z + 0.02
                        });
                        had_neighbor_box && !self.is_solid_in_any_neighbor(id, probe)
                    };

                    let mut f = 0_u8;
                    if should_emit(1, 0, 0) {
                        f |= 1 << 0;
                    }
                    if should_emit(-1, 0, 0) {
                        f |= 1 << 1;
                    }
                    if should_emit(0, 1, 0) {
                        f |= 1 << 2;
                        if is_terrain && cell == 2 {
                            f |= 1 << 6;
                        }
                    }
                    if should_emit(0, -1, 0) {
                        f |= 1 << 3;
                    }
                    if should_emit(0, 0, 1) {
                        f |= 1 << 4;
                    }
                    if should_emit(0, 0, -1) {
                        f |= 1 << 5;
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

        fn greedy_2d(
            mask: &mut [u8],
            nu: usize,
            nv: usize,
            mut on_rect: impl FnMut(usize, usize, usize, usize, u8),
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
                    on_rect(u, v, w, h, tag);
                    u += w;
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
            if (sf & (1 << 0)) != 0 {
                let x = xs[lx].1;
                let sl = &mut mask[..dz * dy];
                for ly in 0..dy {
                    for lz in 0..dz {
                        sl[ly * dz + lz] = u8::from((face_flags[cidx(lx, ly, lz)] & (1 << 0)) != 0);
                    }
                }
                greedy_2d(sl, dz, dy, |u, v, w, h, _| {
                    let (z0, z1) = (zs[u].0, zs[u + w - 1].1);
                    let (y0, y1) = (ys[v].0, ys[v + h - 1].1);
                    emit_face(
                        &mut cut_vertices,
                        &mut cut_indices,
                        [1.0, 0.0, 0.0],
                        [[x, y0, z1], [x, y0, z0], [x, y1, z0], [x, y1, z1]],
                        [[z1, y0], [z0, y0], [z0, y1], [z1, y1]],
                    );
                });
            }
            if (sf & (1 << 1)) != 0 {
                let x = xs[lx].0;
                let sl = &mut mask[..dz * dy];
                for ly in 0..dy {
                    for lz in 0..dz {
                        sl[ly * dz + lz] = u8::from((face_flags[cidx(lx, ly, lz)] & (1 << 1)) != 0);
                    }
                }
                greedy_2d(sl, dz, dy, |u, v, w, h, _| {
                    let (z0, z1) = (zs[u].0, zs[u + w - 1].1);
                    let (y0, y1) = (ys[v].0, ys[v + h - 1].1);
                    emit_face(
                        &mut cut_vertices,
                        &mut cut_indices,
                        [-1.0, 0.0, 0.0],
                        [[x, y0, z0], [x, y0, z1], [x, y1, z1], [x, y1, z0]],
                        [[z0, y0], [z1, y0], [z1, y1], [z0, y1]],
                    );
                });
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
                greedy_2d(sl, dx, dz, |u, v, w, h, tag| {
                    let (x0, x1) = (xs[u].0, xs[u + w - 1].1);
                    let (z0, z1) = (zs[v].0, zs[v + h - 1].1);
                    let y_cap = if tag == 2 {
                        y_hi.min(self.bedrock_y)
                    } else {
                        y_hi
                    };
                    emit_face(
                        &mut cut_vertices,
                        &mut cut_indices,
                        [0.0, 1.0, 0.0],
                        [
                            [x0, y_cap, z1],
                            [x1, y_cap, z1],
                            [x1, y_cap, z0],
                            [x0, y_cap, z0],
                        ],
                        [[x0, z1], [x1, z1], [x1, z0], [x0, z0]],
                    );
                });
            }
            if (sf & (1 << 3)) != 0 {
                let y = ys[ly].0;
                let sl = &mut mask[..dx * dz];
                for lz in 0..dz {
                    for lx in 0..dx {
                        sl[lz * dx + lx] = u8::from((face_flags[cidx(lx, ly, lz)] & (1 << 3)) != 0);
                    }
                }
                greedy_2d(sl, dx, dz, |u, v, w, h, _| {
                    let (x0, x1) = (xs[u].0, xs[u + w - 1].1);
                    let (z0, z1) = (zs[v].0, zs[v + h - 1].1);
                    emit_face(
                        &mut cut_vertices,
                        &mut cut_indices,
                        [0.0, -1.0, 0.0],
                        [[x0, y, z0], [x1, y, z0], [x1, y, z1], [x0, y, z1]],
                        [[x0, z0], [x1, z0], [x1, z1], [x0, z1]],
                    );
                });
            }
        }

        // +Z and -Z slices (u = lx, v = ly)
        for (lz, &sf) in slice_z.iter().enumerate() {
            if sf == 0 {
                continue;
            }
            if (sf & (1 << 4)) != 0 {
                let z = zs[lz].1;
                let sl = &mut mask[..dx * dy];
                for ly in 0..dy {
                    for lx in 0..dx {
                        sl[ly * dx + lx] = u8::from((face_flags[cidx(lx, ly, lz)] & (1 << 4)) != 0);
                    }
                }
                greedy_2d(sl, dx, dy, |u, v, w, h, _| {
                    let (x0, x1) = (xs[u].0, xs[u + w - 1].1);
                    let (y0, y1) = (ys[v].0, ys[v + h - 1].1);
                    emit_face(
                        &mut cut_vertices,
                        &mut cut_indices,
                        [0.0, 0.0, 1.0],
                        [[x0, y0, z], [x1, y0, z], [x1, y1, z], [x0, y1, z]],
                        [[x0, y0], [x1, y0], [x1, y1], [x0, y1]],
                    );
                });
            }
            if (sf & (1 << 5)) != 0 {
                let z = zs[lz].0;
                let sl = &mut mask[..dx * dy];
                for ly in 0..dy {
                    for lx in 0..dx {
                        sl[ly * dx + lx] = u8::from((face_flags[cidx(lx, ly, lz)] & (1 << 5)) != 0);
                    }
                }
                greedy_2d(sl, dx, dy, |u, v, w, h, _| {
                    let (x0, x1) = (xs[u].0, xs[u + w - 1].1);
                    let (y0, y1) = (ys[v].0, ys[v + h - 1].1);
                    emit_face(
                        &mut cut_vertices,
                        &mut cut_indices,
                        [0.0, 0.0, -1.0],
                        [[x1, y0, z], [x0, y0, z], [x0, y1, z], [x1, y1, z]],
                        [[x1, y0], [x0, y0], [x0, y1], [x1, y1]],
                    );
                });
            }
        }

        if let Some(grid) = &mut self.boxes[id].active {
            grid.residual_aabbs = residual_aabbs;
            grid.cut_vertices = cut_vertices;
            grid.cut_indices = cut_indices;
        }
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

    /// Newly exposed interior cut-face vertices (`8` floats/vert: `px,py,pz, nx,ny,nz, u,v`).
    #[must_use]
    pub fn cut_mesh_vertices(&self, source_id: usize) -> &[f32] {
        self.boxes
            .get(source_id)
            .and_then(|b| b.active.as_ref())
            .map_or(&[], |g| &g.cut_vertices)
    }

    /// Triangle indices for [`Self::cut_mesh_vertices`].
    #[must_use]
    pub fn cut_mesh_indices(&self, source_id: usize) -> &[u32] {
        self.boxes
            .get(source_id)
            .and_then(|b| b.active.as_ref())
            .map_or(&[], |g| &g.cut_indices)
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

    /// ALL global grid cells `[gx, gy, gz, ...]` touched by the most recent carve brush,
    /// INCLUDING empty air cells next to facades/decorations PLUS all removed cells of
    /// detached structural clusters.
    #[must_use]
    pub fn newly_carved_cells(&self) -> &[i32] {
        &self.last_newly_carved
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
            |pid: u8, frac: u8, nrm: [f32; 3], pts: [[f32; 3]; 4], uvs: [[f32; 2]; 4]| {
                let bi = (verts.len() / 8) as u32;
                for k in 0..4 {
                    verts.extend_from_slice(&[
                        pts[k][0], pts[k][1], pts[k][2], nrm[0], nrm[1], nrm[2], uvs[k][0],
                        uvs[k][1],
                    ]);
                }
                idxs.extend_from_slice(&[bi, bi + 1, bi + 2, bi, bi + 2, bi + 3]);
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
                emit(
                    pid,
                    u8::from(nb_px != 0),
                    [1.0, 0.0, 0.0],
                    [
                        [p1.x, p0.y, p1.z],
                        [p1.x, p0.y, p0.z],
                        [p1.x, p1.y, p0.z],
                        [p1.x, p1.y, p1.z],
                    ],
                    [[p1.z, p0.y], [p0.z, p0.y], [p0.z, p1.y], [p1.z, p1.y]],
                );
            }
            let nb_nx = if x > 0 {
                piece_grid[oidx(x - 1, y, z)]
            } else {
                0
            };
            if nb_nx != my_val {
                emit(
                    pid,
                    u8::from(nb_nx != 0),
                    [-1.0, 0.0, 0.0],
                    [
                        [p0.x, p0.y, p0.z],
                        [p0.x, p0.y, p1.z],
                        [p0.x, p1.y, p1.z],
                        [p0.x, p1.y, p0.z],
                    ],
                    [[p0.z, p0.y], [p1.z, p0.y], [p1.z, p1.y], [p0.z, p1.y]],
                );
            }
            let nb_py = if y + 1 < sy {
                piece_grid[oidx(x, y + 1, z)]
            } else {
                0
            };
            if nb_py != my_val {
                emit(
                    pid,
                    u8::from(nb_py != 0),
                    [0.0, 1.0, 0.0],
                    [
                        [p0.x, p1.y, p1.z],
                        [p1.x, p1.y, p1.z],
                        [p1.x, p1.y, p0.z],
                        [p0.x, p1.y, p0.z],
                    ],
                    [[p0.x, p1.z], [p1.x, p1.z], [p1.x, p0.z], [p0.x, p0.z]],
                );
            }
            let nb_ny = if y > 0 {
                piece_grid[oidx(x, y - 1, z)]
            } else {
                0
            };
            if nb_ny != my_val {
                emit(
                    pid,
                    u8::from(nb_ny != 0),
                    [0.0, -1.0, 0.0],
                    [
                        [p0.x, p0.y, p0.z],
                        [p1.x, p0.y, p0.z],
                        [p1.x, p0.y, p1.z],
                        [p0.x, p0.y, p1.z],
                    ],
                    [[p0.x, p0.z], [p1.x, p0.z], [p1.x, p1.z], [p0.x, p1.z]],
                );
            }
            let nb_pz = if z + 1 < sz {
                piece_grid[oidx(x, y, z + 1)]
            } else {
                0
            };
            if nb_pz != my_val {
                emit(
                    pid,
                    u8::from(nb_pz != 0),
                    [0.0, 0.0, 1.0],
                    [
                        [p0.x, p0.y, p1.z],
                        [p1.x, p0.y, p1.z],
                        [p1.x, p1.y, p1.z],
                        [p0.x, p1.y, p1.z],
                    ],
                    [[p0.x, p0.y], [p1.x, p0.y], [p1.x, p1.y], [p0.x, p1.y]],
                );
            }
            let nb_nz = if z > 0 {
                piece_grid[oidx(x, y, z - 1)]
            } else {
                0
            };
            if nb_nz != my_val {
                emit(
                    pid,
                    u8::from(nb_nz != 0),
                    [0.0, 0.0, -1.0],
                    [
                        [p1.x, p0.y, p0.z],
                        [p0.x, p0.y, p0.z],
                        [p0.x, p1.y, p0.z],
                        [p1.x, p1.y, p0.z],
                    ],
                    [[p1.x, p0.y], [p0.x, p0.y], [p0.x, p1.y], [p1.x, p1.y]],
                );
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
        let orig_cut = dw.cut_mesh_vertices(0).to_vec();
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
        assert_eq!(dw.cut_mesh_vertices(0), orig_cut.as_slice());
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
            let c1 = dw.cut_mesh_vertices(1).to_vec();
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
}
