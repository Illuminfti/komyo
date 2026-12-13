//! Zero-copy deterministic `SoA` spatial-hash rigid-body physics engine.
//!
//! Pure Rust with zero GPU, browser, or per-step heap allocations. Bodies are
//! stored in flat Structure-of-Arrays buffers, accelerated by an `O(1)`-clear
//! 3D spatial grid hash (using a generation stamp instead of clearing buckets)
//! and 4-wide safe `WASM` `SIMD128` integration when built with `+simd128`.

use anyhow::{Result, ensure};
use glam::{Mat3, Mat4, Quat, Vec3};
use serde::{Deserialize, Serialize};

const MAX_BODIES: usize = 1_000_000;
const MIN_TABLE_SIZE: usize = 4096;
const MAX_STEP_DT: f32 = 0.05;
const MAX_SUBSTEPS: u32 = 16;
const POSITION_SLOP: f32 = 0.002;
const POSITION_PERCENT: f32 = 0.8;
const SLEEP_LIN_SPEED_SQ: f32 = 0.04 * 0.04;
const SLEEP_ANG_SPEED_SQ: f32 = 0.05 * 0.05;
const SLEEP_TIME_THRESHOLD: f32 = 0.45;
const WAKE_SPEED_SQ: f32 = 0.05 * 0.05;
const EPSILON_SQ: f32 = 1e-12;
const TANGENT_EPS_SQ: f32 = 1e-10;
const PARALLEL_CROSS_EPS_SQ: f32 = 1e-6;
const FACE_SUPPORT_DOT: f32 = 0.05;
const EDGE_AXIS_BIAS: f32 = 1.02;

const SNAPSHOT_MAGIC: [u8; 4] = *b"KMP1";
const SNAPSHOT_VERSION: u32 = 1;
const SNAPSHOT_HEADER_BYTES: usize = 88;
const SNAPSHOT_PLANE_BYTES: usize = 24;
const SNAPSHOT_BODY_BYTES: usize = 100;
const MAX_SNAPSHOT_PLANES: usize = 65_536;

const CFG_FLAG_FLOOR_Y: u32 = 1 << 0;
const CFG_FLAG_BOUNDS_MIN: u32 = 1 << 1;
const CFG_FLAG_BOUNDS_MAX: u32 = 1 << 2;
const CFG_FLAGS_MASK: u32 = CFG_FLAG_FLOOR_Y | CFG_FLAG_BOUNDS_MIN | CFG_FLAG_BOUNDS_MAX;

const BODY_FLAG_IS_BOX: u32 = 1 << 0;
const BODY_FLAG_ACTIVE: u32 = 1 << 1;
const BODY_FLAG_IN_GRID: u32 = 1 << 2;
const BODY_FLAGS_MASK: u32 = BODY_FLAG_IS_BOX | BODY_FLAG_ACTIVE | BODY_FLAG_IN_GRID;

const FNV1A_OFFSET_BASIS: u64 = 0xcbf2_9ce4_8422_2325;
const FNV1A_PRIME: u64 = 0x0100_0000_01b3;

/// Strictly lexicographically positive half-neighborhood cell offsets.
///
/// Pairing the center cell `(0, 0, 0)` (with `j > i`) and these 13 forward
/// neighbor cells visits every adjacent grid-body pair at most once with half
/// the bucket lookups of a full 27-cell scan.
const HALF_NEIGHBORS: [(i32, i32, i32); 13] = [
    (0, 0, 1),
    (0, 1, -1),
    (0, 1, 0),
    (0, 1, 1),
    (1, -1, -1),
    (1, -1, 0),
    (1, -1, 1),
    (1, 0, -1),
    (1, 0, 0),
    (1, 0, 1),
    (1, 1, -1),
    (1, 1, 0),
    (1, 1, 1),
];

/// Rigid-body collision primitive shape.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum ColliderShape {
    /// Solid sphere with positive `radius`.
    #[serde(alias = "Sphere")]
    Sphere { radius: f32 },
    /// Oriented solid box with positive local `half_extents` (`[hx, hy, hz]`).
    #[serde(alias = "Box")]
    Box { half_extents: [f32; 3] },
}

impl Default for ColliderShape {
    fn default() -> Self {
        Self::Sphere { radius: 0.5 }
    }
}

/// Serializable descriptor for adding a rigid body to [`PhysicsWorld`].
///
/// Set `mass` to `0.0` for an immovable static collider.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct RigidBodyDesc {
    pub position: [f32; 3],
    pub velocity: [f32; 3],
    /// Unit quaternion in `[x, y, z, w]` layout (defaults to identity `[0, 0, 0, 1]`).
    pub rotation: [f32; 4],
    pub angular_velocity: [f32; 3],
    pub shape: ColliderShape,
    /// Body mass in kilograms (`0.0` marks a static immovable body).
    pub mass: f32,
    /// Coefficient of restitution in `0.0..=1.0`.
    pub restitution: f32,
    /// Non-negative Coulomb friction coefficient.
    pub friction: f32,
    /// Non-negative linear velocity damping per second.
    pub linear_damping: f32,
    /// Non-negative angular velocity damping per second.
    pub angular_damping: f32,
}

impl Default for RigidBodyDesc {
    fn default() -> Self {
        Self {
            position: [0.0, 0.0, 0.0],
            velocity: [0.0, 0.0, 0.0],
            rotation: [0.0, 0.0, 0.0, 1.0],
            angular_velocity: [0.0, 0.0, 0.0],
            shape: ColliderShape::default(),
            mass: 1.0,
            restitution: 0.45,
            friction: 0.5,
            linear_damping: 0.02,
            angular_damping: 0.02,
        }
    }
}

/// Infinite immovable half-space plane defined by `dot(normal, p) >= offset`.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct StaticPlane {
    pub normal: [f32; 3],
    pub offset: f32,
    pub restitution: f32,
    pub friction: f32,
}

impl Default for StaticPlane {
    fn default() -> Self {
        Self {
            normal: [0.0, 1.0, 0.0],
            offset: 0.0,
            restitution: 0.45,
            friction: 0.5,
        }
    }
}

/// Simulation settings for [`PhysicsWorld`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct PhysicsConfig {
    pub gravity: [f32; 3],
    pub floor_y: Option<f32>,
    pub floor_restitution: f32,
    pub floor_friction: f32,
    pub bounds_min: Option<[f32; 3]>,
    pub bounds_max: Option<[f32; 3]>,
    pub cell_size: f32,
    pub substeps: u32,
}

impl Default for PhysicsConfig {
    fn default() -> Self {
        Self {
            gravity: [0.0, -9.81, 0.0],
            floor_y: Some(0.0),
            floor_restitution: 0.45,
            floor_friction: 0.5,
            bounds_min: None,
            bounds_max: None,
            cell_size: 1.0,
            substeps: 2,
        }
    }
}

impl PhysicsConfig {
    /// Validate finiteness and range invariants on all configuration fields.
    ///
    /// # Errors
    /// Returns an error if any floating-point field is non-finite, `cell_size <= 0.0`,
    /// `substeps == 0`, restitution is outside `0.0..=1.0`, friction is negative, or
    /// `bounds_min` is not strictly less than `bounds_max` along every axis.
    pub fn validate(&self) -> Result<()> {
        ensure!(
            all_finite_3(self.gravity),
            "physics gravity contains non-finite values"
        );
        if let Some(floor_y) = self.floor_y {
            ensure!(floor_y.is_finite(), "physics floor_y must be finite");
        }
        ensure!(
            self.floor_restitution.is_finite() && (0.0..=1.0).contains(&self.floor_restitution),
            "physics floor_restitution must be in 0.0..=1.0"
        );
        ensure!(
            self.floor_friction.is_finite() && self.floor_friction >= 0.0,
            "physics floor_friction must be finite and non-negative"
        );
        if let Some(min_b) = self.bounds_min {
            ensure!(
                all_finite_3(min_b),
                "physics bounds_min contains non-finite values"
            );
        }
        if let Some(max_b) = self.bounds_max {
            ensure!(
                all_finite_3(max_b),
                "physics bounds_max contains non-finite values"
            );
        }
        if let (Some(min_b), Some(max_b)) = (self.bounds_min, self.bounds_max) {
            for axis in 0..3 {
                ensure!(
                    min_b[axis] < max_b[axis],
                    "physics bounds_min[{axis}] must be strictly less than bounds_max[{axis}]"
                );
            }
        }
        ensure!(
            self.cell_size.is_finite() && self.cell_size > 0.0,
            "physics cell_size must be finite and positive"
        );
        ensure!(self.substeps >= 1, "physics substeps must be at least 1");
        Ok(())
    }
}

/// Summary metrics reported by [`PhysicsWorld::step`] and [`PhysicsWorld::settle`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
pub struct PhysicsStats {
    pub body_count: usize,
    pub dynamic_count: usize,
    pub contacts_resolved: usize,
    pub sleeping_count: usize,
    pub total_kinetic_energy: f32,
}

#[derive(Clone, Copy)]
struct Contact {
    normal: Vec3,
    point: Vec3,
    penetration: f32,
}

#[derive(Clone, Copy)]
struct Obb {
    center: Vec3,
    axes: [Vec3; 3],
    half: Vec3,
}

#[derive(Clone, Copy)]
struct PlaneSpec {
    normal: Vec3,
    offset: f32,
    restitution: f32,
    friction: f32,
}

#[derive(Clone, Copy)]
struct ValidatedBody {
    desc: RigidBodyDesc,
    unit_quat: Quat,
    is_box: u8,
    radius: f32,
    half_extents: [f32; 3],
    inv_mass: f32,
    inv_inertia: f32,
    active: u8,
}

#[derive(Clone, Copy)]
struct SatBest {
    overlap: f32,
    normal: Vec3,
    kind: u8,
}

#[derive(Clone, Copy)]
struct PairMotion {
    vel_a: Vec3,
    vel_b: Vec3,
    ang_a: Vec3,
    ang_b: Vec3,
}

#[allow(clippy::struct_field_names)]
#[derive(Clone, Copy)]
struct PairInertia {
    inv_mass_a: f32,
    inv_mass_b: f32,
    inv_inertia_a: f32,
    inv_inertia_b: f32,
    inv_mass_sum: f32,
}

/// Deterministic Structure-of-Arrays (`SoA`) 3D rigid-body physics world.
///
/// Pre-allocates spatial hash tables and body arrays during setup so [`Self::step`],
/// [`Self::settle`], and [`Self::write_models`] perform zero per-step heap allocations.
#[derive(Debug, Clone)]
pub struct PhysicsWorld {
    config: PhysicsConfig,
    tick: u64,
    planes: Vec<StaticPlane>,
    px: Vec<f32>,
    py: Vec<f32>,
    pz: Vec<f32>,
    vx: Vec<f32>,
    vy: Vec<f32>,
    vz: Vec<f32>,
    qx: Vec<f32>,
    qy: Vec<f32>,
    qz: Vec<f32>,
    qw: Vec<f32>,
    wx: Vec<f32>,
    wy: Vec<f32>,
    wz: Vec<f32>,
    inv_mass: Vec<f32>,
    inv_inertia: Vec<f32>,
    radius: Vec<f32>,
    hx: Vec<f32>,
    hy: Vec<f32>,
    hz: Vec<f32>,
    restitution: Vec<f32>,
    friction: Vec<f32>,
    lin_damp: Vec<f32>,
    ang_damp: Vec<f32>,
    is_box: Vec<u8>,
    active: Vec<u8>,
    sleep_timer: Vec<f32>,
    in_grid: Vec<u8>,
    cell_xyz: Vec<[i32; 3]>,
    pos_rad: Vec<[f32; 4]>,
    has_boxes: bool,
    oversized: Vec<u32>,
    effective_cell_size: f32,
    table_size: usize,
    table_mask: usize,
    cell_head: Vec<i32>,
    cell_stamp: Vec<u32>,
    current_stamp: u32,
    next_entry: Vec<i32>,
    entry_body: Vec<u32>,
}

#[inline]
fn all_finite_3(values: [f32; 3]) -> bool {
    values[0].is_finite() && values[1].is_finite() && values[2].is_finite()
}

#[inline]
fn all_finite_4(values: [f32; 4]) -> bool {
    values[0].is_finite() && values[1].is_finite() && values[2].is_finite() && values[3].is_finite()
}

#[inline]
#[allow(clippy::cast_possible_truncation)]
fn cell_coord(pos: f32, inv_cell: f32) -> i32 {
    (pos * inv_cell).floor() as i32
}

#[inline]
fn hash_cell(cx: i32, cy: i32, cz: i32, mask: usize) -> usize {
    let mixed = cx.cast_unsigned().wrapping_mul(73_856_093)
        ^ cy.cast_unsigned().wrapping_mul(19_349_663)
        ^ cz.cast_unsigned().wrapping_mul(83_492_791);
    (mixed as usize) & mask
}

#[inline]
#[allow(clippy::cast_possible_truncation, clippy::cast_possible_wrap)]
fn usize_to_i32(value: usize) -> i32 {
    value as i32
}

#[inline]
#[allow(clippy::cast_possible_truncation)]
fn usize_to_u32(value: usize) -> u32 {
    value as u32
}

#[inline]
fn substeps_to_f32(substeps: u32) -> f32 {
    f32::from(u16::try_from(substeps).unwrap_or(16))
}

#[inline]
fn table_size_for(body_count: usize) -> usize {
    body_count
        .saturating_mul(4)
        .max(MIN_TABLE_SIZE)
        .next_power_of_two()
}

#[inline]
fn canonical_f32_bits(value: f32) -> u32 {
    if value == 0.0 {
        0.0f32.to_bits()
    } else if value.is_nan() {
        f32::NAN.to_bits()
    } else {
        value.to_bits()
    }
}

#[inline]
fn fnv1a_update(mut hash: u64, bytes: &[u8]) -> u64 {
    for &byte in bytes {
        hash ^= u64::from(byte);
        hash = hash.wrapping_mul(FNV1A_PRIME);
    }
    hash
}

#[inline]
fn fnv1a_f32(hash: u64, value: f32) -> u64 {
    fnv1a_update(hash, &canonical_f32_bits(value).to_le_bytes())
}

#[inline]
fn push_u32_le(out: &mut Vec<u8>, value: u32) {
    out.extend_from_slice(&value.to_le_bytes());
}

#[inline]
fn push_u64_le(out: &mut Vec<u8>, value: u64) {
    out.extend_from_slice(&value.to_le_bytes());
}

#[inline]
fn push_f32_le(out: &mut Vec<u8>, value: f32) {
    out.extend_from_slice(&value.to_bits().to_le_bytes());
}

#[inline]
fn push_f32_3_le(out: &mut Vec<u8>, values: [f32; 3]) {
    push_f32_le(out, values[0]);
    push_f32_le(out, values[1]);
    push_f32_le(out, values[2]);
}

struct ByteReader<'a> {
    bytes: &'a [u8],
    offset: usize,
}

impl<'a> ByteReader<'a> {
    #[inline]
    fn new(bytes: &'a [u8]) -> Self {
        Self { bytes, offset: 0 }
    }

    #[inline]
    fn read_array<const N: usize>(&mut self) -> Result<[u8; N]> {
        let end = self
            .offset
            .checked_add(N)
            .ok_or_else(|| anyhow::anyhow!("physics snapshot offset overflow"))?;
        let slice = self
            .bytes
            .get(self.offset..end)
            .ok_or_else(|| anyhow::anyhow!("physics snapshot truncated"))?;
        self.offset = end;
        let mut out = [0u8; N];
        out.copy_from_slice(slice);
        Ok(out)
    }

    #[inline]
    fn read_u32(&mut self) -> Result<u32> {
        Ok(u32::from_le_bytes(self.read_array::<4>()?))
    }

    #[inline]
    fn read_u64(&mut self) -> Result<u64> {
        Ok(u64::from_le_bytes(self.read_array::<8>()?))
    }

    #[inline]
    fn read_f32(&mut self) -> Result<f32> {
        Ok(f32::from_bits(self.read_u32()?))
    }

    #[inline]
    fn read_f32_3(&mut self) -> Result<[f32; 3]> {
        Ok([self.read_f32()?, self.read_f32()?, self.read_f32()?])
    }

    #[inline]
    fn read_f32_4(&mut self) -> Result<[f32; 4]> {
        Ok([
            self.read_f32()?,
            self.read_f32()?,
            self.read_f32()?,
            self.read_f32()?,
        ])
    }
}

#[derive(Clone, Copy)]
struct ParsedSnapshotHeader {
    config: PhysicsConfig,
    tick: u64,
    effective_cell_size: f32,
    plane_count: usize,
    body_count: usize,
}

#[derive(Clone, Copy)]
struct ParsedSnapshotBody {
    pos: [f32; 3],
    vel: [f32; 3],
    quat: [f32; 4],
    ang: [f32; 3],
    inv_mass: f32,
    inv_inertia: f32,
    radius: f32,
    half: [f32; 3],
    restitution: f32,
    friction: f32,
    lin_damp: f32,
    ang_damp: f32,
    sleep_timer: f32,
    flags: u32,
}

fn parse_snapshot_header(
    reader: &mut ByteReader<'_>,
    total_len: usize,
) -> Result<ParsedSnapshotHeader> {
    ensure!(
        total_len >= SNAPSHOT_HEADER_BYTES,
        "physics snapshot too short ({total_len} bytes)"
    );
    let magic = reader.read_array::<4>()?;
    ensure!(magic == SNAPSHOT_MAGIC, "invalid physics snapshot magic");
    let version = reader.read_u32()?;
    ensure!(
        version == SNAPSHOT_VERSION,
        "unsupported physics snapshot version {version}"
    );
    let tick = reader.read_u64()?;
    let gravity = reader.read_f32_3()?;
    let substeps = reader.read_u32()?;
    let floor_restitution = reader.read_f32()?;
    let floor_friction = reader.read_f32()?;
    let cell_size = reader.read_f32()?;
    let effective_cell_size = reader.read_f32()?;
    let config_flags = reader.read_u32()?;
    ensure!(
        config_flags & !CFG_FLAGS_MASK == 0,
        "physics snapshot contains unknown config flags"
    );
    let floor_y_raw = reader.read_f32()?;
    let bounds_min_raw = reader.read_f32_3()?;
    let bounds_max_raw = reader.read_f32_3()?;
    let plane_count = usize::try_from(reader.read_u32()?).map_err(|_| {
        anyhow::anyhow!("physics snapshot plane count exceeds platform address space")
    })?;
    let body_count = usize::try_from(reader.read_u32()?).map_err(|_| {
        anyhow::anyhow!("physics snapshot body count exceeds platform address space")
    })?;

    ensure!(
        plane_count <= MAX_SNAPSHOT_PLANES,
        "physics snapshot plane count ({plane_count}) exceeds limit ({MAX_SNAPSHOT_PLANES})"
    );
    ensure!(
        body_count <= MAX_BODIES,
        "physics snapshot body count ({body_count}) exceeds limit ({MAX_BODIES})"
    );
    ensure!(
        effective_cell_size.is_finite() && effective_cell_size > 0.0,
        "physics snapshot effective_cell_size must be finite and positive"
    );

    let config = PhysicsConfig {
        gravity,
        floor_y: (config_flags & CFG_FLAG_FLOOR_Y != 0).then_some(floor_y_raw),
        floor_restitution,
        floor_friction,
        bounds_min: (config_flags & CFG_FLAG_BOUNDS_MIN != 0).then_some(bounds_min_raw),
        bounds_max: (config_flags & CFG_FLAG_BOUNDS_MAX != 0).then_some(bounds_max_raw),
        cell_size,
        substeps,
    };
    config.validate()?;

    let planes_bytes = plane_count
        .checked_mul(SNAPSHOT_PLANE_BYTES)
        .ok_or_else(|| anyhow::anyhow!("physics snapshot plane byte length overflow"))?;
    let bodies_bytes = body_count
        .checked_mul(SNAPSHOT_BODY_BYTES)
        .ok_or_else(|| anyhow::anyhow!("physics snapshot body byte length overflow"))?;
    let expected_len = SNAPSHOT_HEADER_BYTES
        .checked_add(planes_bytes)
        .and_then(|v| v.checked_add(bodies_bytes))
        .ok_or_else(|| anyhow::anyhow!("physics snapshot total byte length overflow"))?;
    ensure!(
        total_len == expected_len,
        "physics snapshot length mismatch: expected {expected_len} bytes, got {total_len}"
    );

    Ok(ParsedSnapshotHeader {
        config,
        tick,
        effective_cell_size,
        plane_count,
        body_count,
    })
}

fn read_snapshot_plane(reader: &mut ByteReader<'_>) -> Result<StaticPlane> {
    let normal = reader.read_f32_3()?;
    let offset = reader.read_f32()?;
    let restitution = reader.read_f32()?;
    let friction = reader.read_f32()?;
    ensure!(
        all_finite_3(normal) && Vec3::from_array(normal).length_squared() > EPSILON_SQ,
        "physics snapshot static plane normal must be finite and non-zero"
    );
    ensure!(
        offset.is_finite(),
        "physics snapshot plane offset must be finite"
    );
    ensure!(
        restitution.is_finite() && (0.0..=1.0).contains(&restitution),
        "physics snapshot plane restitution must be in 0.0..=1.0"
    );
    ensure!(
        friction.is_finite() && friction >= 0.0,
        "physics snapshot plane friction must be finite and non-negative"
    );
    Ok(StaticPlane {
        normal,
        offset,
        restitution,
        friction,
    })
}

fn read_snapshot_body(reader: &mut ByteReader<'_>) -> Result<ParsedSnapshotBody> {
    let pos = reader.read_f32_3()?;
    let vel = reader.read_f32_3()?;
    let quat = reader.read_f32_4()?;
    let ang = reader.read_f32_3()?;
    let inv_mass = reader.read_f32()?;
    let inv_inertia = reader.read_f32()?;
    let radius = reader.read_f32()?;
    let half = reader.read_f32_3()?;
    let restitution = reader.read_f32()?;
    let friction = reader.read_f32()?;
    let lin_damp = reader.read_f32()?;
    let ang_damp = reader.read_f32()?;
    let sleep_timer = reader.read_f32()?;
    let flags = reader.read_u32()?;

    ensure!(
        all_finite_3(pos) && all_finite_3(vel) && all_finite_4(quat) && all_finite_3(ang),
        "physics snapshot body kinematics contain non-finite values"
    );
    let q_len_sq = quat[0] * quat[0] + quat[1] * quat[1] + quat[2] * quat[2] + quat[3] * quat[3];
    ensure!(
        q_len_sq > EPSILON_SQ,
        "physics snapshot body quaternion has zero norm"
    );
    ensure!(
        inv_mass.is_finite()
            && inv_mass >= 0.0
            && inv_inertia.is_finite()
            && inv_inertia >= 0.0
            && ((inv_mass == 0.0) == (inv_inertia == 0.0)),
        "physics snapshot body inertia properties are invalid"
    );
    ensure!(
        radius.is_finite()
            && radius > 0.0
            && all_finite_3(half)
            && half[0] > 0.0
            && half[1] > 0.0
            && half[2] > 0.0,
        "physics snapshot body shape dimensions must be finite and positive"
    );
    ensure!(
        restitution.is_finite() && (0.0..=1.0).contains(&restitution),
        "physics snapshot body restitution must be in 0.0..=1.0"
    );
    ensure!(
        friction.is_finite()
            && friction >= 0.0
            && lin_damp.is_finite()
            && lin_damp >= 0.0
            && ang_damp.is_finite()
            && ang_damp >= 0.0
            && sleep_timer.is_finite()
            && sleep_timer >= 0.0,
        "physics snapshot body material or sleep state is invalid"
    );
    ensure!(
        flags & !BODY_FLAGS_MASK == 0,
        "physics snapshot body contains unknown flags"
    );

    Ok(ParsedSnapshotBody {
        pos,
        vel,
        quat,
        ang,
        inv_mass,
        inv_inertia,
        radius,
        half,
        restitution,
        friction,
        lin_damp,
        ang_damp,
        sleep_timer,
        flags,
    })
}

fn validate_body_desc(desc: RigidBodyDesc) -> Result<ValidatedBody> {
    ensure!(
        all_finite_3(desc.position)
            && all_finite_3(desc.velocity)
            && all_finite_4(desc.rotation)
            && all_finite_3(desc.angular_velocity),
        "rigid body transform or velocity contains non-finite values"
    );
    ensure!(
        desc.mass.is_finite() && desc.mass >= 0.0,
        "rigid body mass must be finite and non-negative"
    );
    ensure!(
        desc.restitution.is_finite() && (0.0..=1.0).contains(&desc.restitution),
        "rigid body restitution must be in 0.0..=1.0"
    );
    ensure!(
        desc.friction.is_finite() && desc.friction >= 0.0,
        "rigid body friction must be finite and non-negative"
    );
    ensure!(
        desc.linear_damping.is_finite()
            && desc.linear_damping >= 0.0
            && desc.angular_damping.is_finite()
            && desc.angular_damping >= 0.0,
        "rigid body damping must be finite and non-negative"
    );

    let raw_quat = Quat::from_xyzw(
        desc.rotation[0],
        desc.rotation[1],
        desc.rotation[2],
        desc.rotation[3],
    );
    let quat_len_sq = raw_quat.length_squared();
    ensure!(
        quat_len_sq > EPSILON_SQ,
        "rigid body rotation quaternion must have non-zero norm"
    );
    let unit_quat = raw_quat / quat_len_sq.sqrt();

    let (is_box, radius, half_extents, inertia_factor) = match desc.shape {
        ColliderShape::Sphere { radius } => {
            ensure!(
                radius.is_finite() && radius > 0.0,
                "sphere radius must be finite and positive"
            );
            (0u8, radius, [radius; 3], 0.4 * radius * radius)
        }
        ColliderShape::Box { half_extents } => {
            ensure!(
                all_finite_3(half_extents)
                    && half_extents[0] > 0.0
                    && half_extents[1] > 0.0
                    && half_extents[2] > 0.0,
                "box half_extents must be finite and positive"
            );
            let sq_sum = half_extents[0] * half_extents[0]
                + half_extents[1] * half_extents[1]
                + half_extents[2] * half_extents[2];
            (1u8, sq_sum.sqrt(), half_extents, (2.0 / 9.0) * sq_sum)
        }
    };

    let (inv_mass, inv_inertia, active) = if desc.mass > 0.0 {
        let inertia = (desc.mass * inertia_factor).max(1e-6);
        (1.0 / desc.mass, 1.0 / inertia, 1u8)
    } else {
        (0.0, 0.0, 0u8)
    };

    Ok(ValidatedBody {
        desc,
        unit_quat,
        is_box,
        radius,
        half_extents,
        inv_mass,
        inv_inertia,
        active,
    })
}

impl PhysicsWorld {
    /// Construct an empty physics world using `config`.
    ///
    /// # Errors
    /// Fails if [`PhysicsConfig::validate`] rejects `config`.
    pub fn new(config: PhysicsConfig) -> Result<Self> {
        Self::with_capacity(config, 0)
    }

    /// Construct a physics world pre-allocated for at least `capacity` bodies.
    ///
    /// # Errors
    /// Fails if [`PhysicsConfig::validate`] rejects `config` or `capacity` exceeds `1_000_000`.
    pub fn with_capacity(config: PhysicsConfig, capacity: usize) -> Result<Self> {
        config.validate()?;
        ensure!(
            capacity <= MAX_BODIES,
            "physics capacity must not exceed {MAX_BODIES}"
        );
        let table_size = table_size_for(capacity);
        Ok(Self {
            effective_cell_size: config.cell_size,
            config,
            tick: 0,
            planes: Vec::new(),
            px: Vec::with_capacity(capacity),
            py: Vec::with_capacity(capacity),
            pz: Vec::with_capacity(capacity),
            vx: Vec::with_capacity(capacity),
            vy: Vec::with_capacity(capacity),
            vz: Vec::with_capacity(capacity),
            qx: Vec::with_capacity(capacity),
            qy: Vec::with_capacity(capacity),
            qz: Vec::with_capacity(capacity),
            qw: Vec::with_capacity(capacity),
            wx: Vec::with_capacity(capacity),
            wy: Vec::with_capacity(capacity),
            wz: Vec::with_capacity(capacity),
            inv_mass: Vec::with_capacity(capacity),
            inv_inertia: Vec::with_capacity(capacity),
            radius: Vec::with_capacity(capacity),
            hx: Vec::with_capacity(capacity),
            hy: Vec::with_capacity(capacity),
            hz: Vec::with_capacity(capacity),
            restitution: Vec::with_capacity(capacity),
            friction: Vec::with_capacity(capacity),
            lin_damp: Vec::with_capacity(capacity),
            ang_damp: Vec::with_capacity(capacity),
            is_box: Vec::with_capacity(capacity),
            active: Vec::with_capacity(capacity),
            sleep_timer: Vec::with_capacity(capacity),
            in_grid: Vec::with_capacity(capacity),
            cell_xyz: Vec::with_capacity(capacity),
            pos_rad: Vec::with_capacity(capacity),
            has_boxes: false,
            oversized: Vec::new(),
            table_size,
            table_mask: table_size - 1,
            cell_head: vec![-1; table_size],
            cell_stamp: vec![0; table_size],
            current_stamp: 0,
            next_entry: Vec::with_capacity(capacity),
            entry_body: Vec::with_capacity(capacity),
        })
    }

    /// Return the active [`PhysicsConfig`].
    #[must_use]
    pub fn config(&self) -> &PhysicsConfig {
        &self.config
    }

    /// Return the number of completed simulation ticks since creation or clear.
    #[must_use]
    pub fn tick(&self) -> u64 {
        self.tick
    }

    /// Return the total number of bodies in the world.
    #[must_use]
    pub fn len(&self) -> usize {
        self.px.len()
    }

    /// Return `true` when the world contains no bodies.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.px.is_empty()
    }

    /// Update world gravity and wake all dynamic bodies.
    ///
    /// # Errors
    /// Returns an error if `gravity` contains non-finite values.
    pub fn set_gravity(&mut self, gravity: [f32; 3]) -> Result<()> {
        ensure!(
            all_finite_3(gravity),
            "physics gravity contains non-finite values"
        );
        self.config.gravity = gravity;
        self.wake_all();
        Ok(())
    }

    /// Wake every dynamic body so it resumes integration.
    pub fn wake_all(&mut self) {
        for idx in 0..self.px.len() {
            if self.inv_mass[idx] > 0.0 {
                self.active[idx] = 1;
                self.sleep_timer[idx] = 0.0;
            }
        }
    }

    /// Remove all bodies while keeping pre-allocated buffer capacities intact.
    pub fn clear(&mut self) {
        self.px.clear();
        self.py.clear();
        self.pz.clear();
        self.vx.clear();
        self.vy.clear();
        self.vz.clear();
        self.qx.clear();
        self.qy.clear();
        self.qz.clear();
        self.qw.clear();
        self.wx.clear();
        self.wy.clear();
        self.wz.clear();
        self.inv_mass.clear();
        self.inv_inertia.clear();
        self.radius.clear();
        self.hx.clear();
        self.hy.clear();
        self.hz.clear();
        self.restitution.clear();
        self.friction.clear();
        self.lin_damp.clear();
        self.ang_damp.clear();
        self.is_box.clear();
        self.active.clear();
        self.sleep_timer.clear();
        self.in_grid.clear();
        self.cell_xyz.clear();
        self.pos_rad.clear();
        self.has_boxes = false;
        self.oversized.clear();
        self.next_entry.clear();
        self.entry_body.clear();
        self.effective_cell_size = self.config.cell_size;
        self.tick = 0;
    }

    /// Add an infinite immovable [`StaticPlane`] collider and return its index.
    ///
    /// # Errors
    /// Returns an error if the normal is zero or non-finite, offset is non-finite,
    /// restitution is outside `0.0..=1.0`, or friction is negative.
    pub fn add_plane(&mut self, mut plane: StaticPlane) -> Result<usize> {
        ensure!(
            all_finite_3(plane.normal),
            "static plane normal contains non-finite values"
        );
        let normal = Vec3::from_array(plane.normal);
        let len_sq = normal.length_squared();
        ensure!(
            len_sq > EPSILON_SQ,
            "static plane normal must have non-zero length"
        );
        ensure!(
            plane.offset.is_finite(),
            "static plane offset must be finite"
        );
        ensure!(
            plane.restitution.is_finite() && (0.0..=1.0).contains(&plane.restitution),
            "static plane restitution must be in 0.0..=1.0"
        );
        ensure!(
            plane.friction.is_finite() && plane.friction >= 0.0,
            "static plane friction must be finite and non-negative"
        );
        plane.normal = (normal / len_sq.sqrt()).to_array();
        let idx = self.planes.len();
        self.planes.push(plane);
        Ok(idx)
    }

    /// Add a rigid body to the world and return its body index.
    ///
    /// # Errors
    /// Returns an error if any input value is non-finite, shape extents or radius
    /// are non-positive, mass/friction/damping are negative, restitution is outside
    /// `0.0..=1.0`, rotation quaternion has near-zero norm, or the world is full.
    pub fn add_body(&mut self, desc: RigidBodyDesc) -> Result<usize> {
        ensure!(
            self.px.len() < MAX_BODIES,
            "physics world body limit ({MAX_BODIES}) reached"
        );
        let body = validate_body_desc(desc)?;
        let idx = self.push_validated_body(body);
        if body.radius <= 0.5 * self.effective_cell_size {
            self.in_grid.push(1);
        } else {
            self.in_grid.push(0);
            self.oversized.push(usize_to_u32(idx));
            if self.oversized.len() > 32 && self.oversized.len() * 4 > self.px.len() {
                self.reclassify_grid_bodies();
            }
        }
        self.ensure_table_capacity();
        Ok(idx)
    }

    fn push_validated_body(&mut self, body: ValidatedBody) -> usize {
        let idx = self.px.len();
        let desc = body.desc;
        let is_dynamic = body.inv_mass > 0.0;
        let vel = if is_dynamic { desc.velocity } else { [0.0; 3] };
        let ang = if is_dynamic {
            desc.angular_velocity
        } else {
            [0.0; 3]
        };

        self.px.push(desc.position[0]);
        self.py.push(desc.position[1]);
        self.pz.push(desc.position[2]);
        self.vx.push(vel[0]);
        self.vy.push(vel[1]);
        self.vz.push(vel[2]);
        self.qx.push(body.unit_quat.x);
        self.qy.push(body.unit_quat.y);
        self.qz.push(body.unit_quat.z);
        self.qw.push(body.unit_quat.w);
        self.wx.push(ang[0]);
        self.wy.push(ang[1]);
        self.wz.push(ang[2]);
        self.inv_mass.push(body.inv_mass);
        self.inv_inertia.push(body.inv_inertia);
        self.radius.push(body.radius);
        self.hx.push(body.half_extents[0]);
        self.hy.push(body.half_extents[1]);
        self.hz.push(body.half_extents[2]);
        self.restitution.push(desc.restitution);
        self.friction.push(desc.friction);
        self.lin_damp.push(desc.linear_damping);
        self.ang_damp.push(desc.angular_damping);
        self.is_box.push(body.is_box);
        if body.is_box != 0 {
            self.has_boxes = true;
        }
        self.active.push(body.active);
        self.sleep_timer.push(0.0);
        self.cell_xyz.push([0, 0, 0]);
        self.pos_rad.push([
            desc.position[0],
            desc.position[1],
            desc.position[2],
            body.radius,
        ]);
        self.next_entry.push(-1);
        self.entry_body.push(0);
        idx
    }

    fn ensure_table_capacity(&mut self) {
        let needed = table_size_for(self.px.len());
        if needed > self.table_size {
            self.table_size = needed;
            self.table_mask = needed - 1;
            self.cell_head.resize(needed, -1);
            self.cell_stamp.resize(needed, 0);
        }
    }

    fn reclassify_grid_bodies(&mut self) {
        let mut min_dyn_r = f32::INFINITY;
        for idx in 0..self.px.len() {
            if self.inv_mass[idx] > 0.0 {
                min_dyn_r = min_dyn_r.min(self.radius[idx]);
            }
        }
        if !min_dyn_r.is_finite() {
            for &rad in &self.radius {
                min_dyn_r = min_dyn_r.min(rad);
            }
        }
        let max_typical = min_dyn_r * 8.0;
        let mut target_r = min_dyn_r;
        for &rad in &self.radius {
            if rad <= max_typical {
                target_r = target_r.max(rad);
            }
        }
        let new_cell = self.config.cell_size.max(target_r * 2.01);
        self.effective_cell_size = new_cell;
        let half_cell = 0.5 * new_cell;
        self.oversized.clear();
        for idx in 0..self.px.len() {
            if self.radius[idx] <= half_cell {
                self.in_grid[idx] = 1;
            } else {
                self.in_grid[idx] = 0;
                self.oversized.push(usize_to_u32(idx));
            }
        }
    }

    /// Return slices of all body positions `(px, py, pz)` in `SoA` order.
    #[must_use]
    pub fn positions(&self) -> (&[f32], &[f32], &[f32]) {
        (&self.px, &self.py, &self.pz)
    }

    /// Return `(position, rotation_xyzw)` for `index`, or `None` if out of bounds.
    #[must_use]
    pub fn body_pose(&self, index: usize) -> Option<([f32; 3], [f32; 4])> {
        if index >= self.px.len() {
            return None;
        }
        Some((
            [self.px[index], self.py[index], self.pz[index]],
            [
                self.qx[index],
                self.qy[index],
                self.qz[index],
                self.qw[index],
            ],
        ))
    }

    /// Return `(linear_velocity, angular_velocity)` for `index`, or `None` if out of bounds.
    #[must_use]
    pub fn body_velocity(&self, index: usize) -> Option<([f32; 3], [f32; 3])> {
        if index >= self.px.len() {
            return None;
        }
        Some((
            [self.vx[index], self.vy[index], self.vz[index]],
            [self.wx[index], self.wy[index], self.wz[index]],
        ))
    }

    /// Set linear and angular velocity on a dynamic body and wake it.
    ///
    /// # Errors
    /// Returns an error if `index` is out of bounds or any velocity component is non-finite.
    pub fn set_body_velocity(
        &mut self,
        index: usize,
        linear: [f32; 3],
        angular: [f32; 3],
    ) -> Result<()> {
        ensure!(
            index < self.px.len(),
            "rigid body index {index} out of bounds"
        );
        ensure!(
            all_finite_3(linear) && all_finite_3(angular),
            "rigid body velocity contains non-finite values"
        );
        if self.inv_mass[index] > 0.0 {
            self.vx[index] = linear[0];
            self.vy[index] = linear[1];
            self.vz[index] = linear[2];
            self.wx[index] = angular[0];
            self.wy[index] = angular[1];
            self.wz[index] = angular[2];
            self.active[index] = 1;
            self.sleep_timer[index] = 0.0;
        }
        Ok(())
    }

    /// Apply a deterministic world-space linear impulse (`dv = impulse * inv_mass`) to a
    /// dynamic body and wake it when the impulse is non-zero.
    ///
    /// Static bodies (`inv_mass == 0.0`) ignore impulses after bounds and finiteness checks.
    ///
    /// # Errors
    /// Returns an error if `body_id` is out of bounds or `impulse` contains non-finite values.
    pub fn apply_impulse(&mut self, body_id: usize, impulse: [f32; 3]) -> Result<()> {
        ensure!(
            body_id < self.px.len(),
            "rigid body index {body_id} out of bounds"
        );
        ensure!(
            all_finite_3(impulse),
            "rigid body impulse contains non-finite values"
        );
        let inv_m = self.inv_mass[body_id];
        if inv_m > 0.0 && (impulse[0] != 0.0 || impulse[1] != 0.0 || impulse[2] != 0.0) {
            self.vx[body_id] += impulse[0] * inv_m;
            self.vy[body_id] += impulse[1] * inv_m;
            self.vz[body_id] += impulse[2] * inv_m;
            self.active[body_id] = 1;
            self.sleep_timer[body_id] = 0.0;
        }
        Ok(())
    }

    /// Serialize the complete physics world state into a compact, deterministic little-endian
    /// `KMP1` binary snapshot suitable for bit-exact rollback and replay.
    #[must_use]
    pub fn snapshot_bytes(&self) -> Vec<u8> {
        let plane_count = self.planes.len();
        let body_count = self.px.len();
        let total_bytes = SNAPSHOT_HEADER_BYTES
            + plane_count * SNAPSHOT_PLANE_BYTES
            + body_count * SNAPSHOT_BODY_BYTES;
        let mut out = Vec::with_capacity(total_bytes);

        let mut cfg_flags = 0u32;
        if self.config.floor_y.is_some() {
            cfg_flags |= CFG_FLAG_FLOOR_Y;
        }
        if self.config.bounds_min.is_some() {
            cfg_flags |= CFG_FLAG_BOUNDS_MIN;
        }
        if self.config.bounds_max.is_some() {
            cfg_flags |= CFG_FLAG_BOUNDS_MAX;
        }

        out.extend_from_slice(&SNAPSHOT_MAGIC);
        push_u32_le(&mut out, SNAPSHOT_VERSION);
        push_u64_le(&mut out, self.tick);
        push_f32_3_le(&mut out, self.config.gravity);
        push_u32_le(&mut out, self.config.substeps);
        push_f32_le(&mut out, self.config.floor_restitution);
        push_f32_le(&mut out, self.config.floor_friction);
        push_f32_le(&mut out, self.config.cell_size);
        push_f32_le(&mut out, self.effective_cell_size);
        push_u32_le(&mut out, cfg_flags);
        push_f32_le(&mut out, self.config.floor_y.unwrap_or(0.0));
        push_f32_3_le(&mut out, self.config.bounds_min.unwrap_or([0.0; 3]));
        push_f32_3_le(&mut out, self.config.bounds_max.unwrap_or([0.0; 3]));
        push_u32_le(&mut out, usize_to_u32(plane_count));
        push_u32_le(&mut out, usize_to_u32(body_count));

        for plane in &self.planes {
            push_f32_3_le(&mut out, plane.normal);
            push_f32_le(&mut out, plane.offset);
            push_f32_le(&mut out, plane.restitution);
            push_f32_le(&mut out, plane.friction);
        }

        for idx in 0..body_count {
            push_f32_3_le(&mut out, [self.px[idx], self.py[idx], self.pz[idx]]);
            push_f32_3_le(&mut out, [self.vx[idx], self.vy[idx], self.vz[idx]]);
            push_f32_le(&mut out, self.qx[idx]);
            push_f32_le(&mut out, self.qy[idx]);
            push_f32_le(&mut out, self.qz[idx]);
            push_f32_le(&mut out, self.qw[idx]);
            push_f32_3_le(&mut out, [self.wx[idx], self.wy[idx], self.wz[idx]]);
            push_f32_le(&mut out, self.inv_mass[idx]);
            push_f32_le(&mut out, self.inv_inertia[idx]);
            push_f32_le(&mut out, self.radius[idx]);
            push_f32_3_le(&mut out, [self.hx[idx], self.hy[idx], self.hz[idx]]);
            push_f32_le(&mut out, self.restitution[idx]);
            push_f32_le(&mut out, self.friction[idx]);
            push_f32_le(&mut out, self.lin_damp[idx]);
            push_f32_le(&mut out, self.ang_damp[idx]);
            push_f32_le(&mut out, self.sleep_timer[idx]);
            let mut flags = 0u32;
            if self.is_box[idx] != 0 {
                flags |= BODY_FLAG_IS_BOX;
            }
            if self.active[idx] != 0 {
                flags |= BODY_FLAG_ACTIVE;
            }
            if self.in_grid[idx] != 0 {
                flags |= BODY_FLAG_IN_GRID;
            }
            push_u32_le(&mut out, flags);
        }

        out
    }

    /// Validate and atomically restore a `KMP1` binary snapshot bit-for-bit.
    ///
    /// Reuses pre-allocated `SoA` buffers when restoring into a world of equal or larger
    /// capacity, and leaves `self` untouched if validation fails.
    ///
    /// # Errors
    /// Returns an error if `bytes` has invalid magic/version/length, non-finite values,
    /// degenerate quaternions or plane normals, or out-of-range parameters.
    pub fn restore_snapshot(&mut self, bytes: &[u8]) -> Result<()> {
        let mut validator = ByteReader::new(bytes);
        let header = parse_snapshot_header(&mut validator, bytes.len())?;
        for _ in 0..header.plane_count {
            let _ = read_snapshot_plane(&mut validator)?;
        }
        for _ in 0..header.body_count {
            let _ = read_snapshot_body(&mut validator)?;
        }

        self.clear();
        self.planes.clear();
        self.config = header.config;
        self.tick = header.tick;
        self.effective_cell_size = header.effective_cell_size;
        self.reserve_body_capacity(header.body_count);
        if self.planes.capacity() < header.plane_count {
            self.planes.reserve(header.plane_count - self.planes.len());
        }

        let mut reader = ByteReader {
            bytes,
            offset: SNAPSHOT_HEADER_BYTES,
        };
        for _ in 0..header.plane_count {
            self.planes.push(read_snapshot_plane(&mut reader)?);
        }
        for idx in 0..header.body_count {
            let body = read_snapshot_body(&mut reader)?;
            self.push_snapshot_body(idx, body);
        }

        self.ensure_table_capacity();
        self.current_stamp = 0;
        self.cell_head.fill(-1);
        self.cell_stamp.fill(0);
        Ok(())
    }

    fn reserve_body_capacity(&mut self, needed: usize) {
        if needed <= self.px.capacity() {
            return;
        }
        let add = needed.saturating_sub(self.px.len());
        self.px.reserve(add);
        self.py.reserve(add);
        self.pz.reserve(add);
        self.vx.reserve(add);
        self.vy.reserve(add);
        self.vz.reserve(add);
        self.qx.reserve(add);
        self.qy.reserve(add);
        self.qz.reserve(add);
        self.qw.reserve(add);
        self.wx.reserve(add);
        self.wy.reserve(add);
        self.wz.reserve(add);
        self.inv_mass.reserve(add);
        self.inv_inertia.reserve(add);
        self.radius.reserve(add);
        self.hx.reserve(add);
        self.hy.reserve(add);
        self.hz.reserve(add);
        self.restitution.reserve(add);
        self.friction.reserve(add);
        self.lin_damp.reserve(add);
        self.ang_damp.reserve(add);
        self.is_box.reserve(add);
        self.active.reserve(add);
        self.sleep_timer.reserve(add);
        self.in_grid.reserve(add);
        self.cell_xyz.reserve(add);
        self.pos_rad.reserve(add);
        self.next_entry.reserve(add);
        self.entry_body.reserve(add);
    }

    fn push_snapshot_body(&mut self, idx: usize, body: ParsedSnapshotBody) {
        let is_box = u8::from(body.flags & BODY_FLAG_IS_BOX != 0);
        let active = u8::from(body.flags & BODY_FLAG_ACTIVE != 0);
        let in_grid = u8::from(body.flags & BODY_FLAG_IN_GRID != 0);

        self.px.push(body.pos[0]);
        self.py.push(body.pos[1]);
        self.pz.push(body.pos[2]);
        self.vx.push(body.vel[0]);
        self.vy.push(body.vel[1]);
        self.vz.push(body.vel[2]);
        self.qx.push(body.quat[0]);
        self.qy.push(body.quat[1]);
        self.qz.push(body.quat[2]);
        self.qw.push(body.quat[3]);
        self.wx.push(body.ang[0]);
        self.wy.push(body.ang[1]);
        self.wz.push(body.ang[2]);
        self.inv_mass.push(body.inv_mass);
        self.inv_inertia.push(body.inv_inertia);
        self.radius.push(body.radius);
        self.hx.push(body.half[0]);
        self.hy.push(body.half[1]);
        self.hz.push(body.half[2]);
        self.restitution.push(body.restitution);
        self.friction.push(body.friction);
        self.lin_damp.push(body.lin_damp);
        self.ang_damp.push(body.ang_damp);
        self.is_box.push(is_box);
        if is_box != 0 {
            self.has_boxes = true;
        }
        self.active.push(active);
        self.sleep_timer.push(body.sleep_timer);
        self.in_grid.push(in_grid);
        if in_grid == 0 {
            self.oversized.push(usize_to_u32(idx));
        }
        self.cell_xyz.push([0, 0, 0]);
        self.pos_rad
            .push([body.pos[0], body.pos[1], body.pos[2], body.radius]);
        self.next_entry.push(-1);
        self.entry_body.push(0);
    }

    /// Compute a fast deterministic FNV-1a 64-bit hash of the world simulation state.
    ///
    /// Canonicalizes IEEE-754 `-0.0` to `+0.0` across all body kinematics so multiplayer
    /// peers can verify synchronization in 8 bytes.
    #[must_use]
    pub fn state_hash(&self) -> u64 {
        let mut hash = FNV1A_OFFSET_BASIS;
        hash = fnv1a_update(hash, &self.tick.to_le_bytes());
        let body_count = u64::try_from(self.px.len()).unwrap_or(u64::MAX);
        hash = fnv1a_update(hash, &body_count.to_le_bytes());
        for idx in 0..self.px.len() {
            hash = fnv1a_f32(hash, self.px[idx]);
            hash = fnv1a_f32(hash, self.py[idx]);
            hash = fnv1a_f32(hash, self.pz[idx]);
            hash = fnv1a_f32(hash, self.vx[idx]);
            hash = fnv1a_f32(hash, self.vy[idx]);
            hash = fnv1a_f32(hash, self.vz[idx]);
            hash = fnv1a_f32(hash, self.qx[idx]);
            hash = fnv1a_f32(hash, self.qy[idx]);
            hash = fnv1a_f32(hash, self.qz[idx]);
            hash = fnv1a_f32(hash, self.qw[idx]);
            hash = fnv1a_f32(hash, self.wx[idx]);
            hash = fnv1a_f32(hash, self.wy[idx]);
            hash = fnv1a_f32(hash, self.wz[idx]);
            hash = fnv1a_update(hash, &[self.active[idx]]);
            hash = fnv1a_f32(hash, self.sleep_timer[idx]);
        }
        hash
    }

    /// Compute current world statistics without stepping the simulation.
    #[must_use]
    pub fn stats(&self) -> PhysicsStats {
        self.collect_stats(0)
    }

    /// Advance the simulation by `dt` seconds (clamped to `0.0..=0.05`) with zero allocations.
    pub fn step(&mut self, dt: f32) -> PhysicsStats {
        if !dt.is_finite() || dt <= 0.0 || self.px.is_empty() {
            return self.collect_stats(0);
        }
        let clamped_dt = dt.clamp(0.0, MAX_STEP_DT);
        let substeps = self.config.substeps.clamp(1, MAX_SUBSTEPS);
        let sub_dt = clamped_dt / substeps_to_f32(substeps);
        let gravity_mag = Vec3::from_array(self.config.gravity).length();
        let rest_vel_threshold = 2.0 * gravity_mag * sub_dt;

        let mut contacts_resolved = 0usize;
        for _ in 0..substeps {
            self.integrate_bodies(sub_dt);
            self.rebuild_spatial_grid();
            contacts_resolved += self.solve_grid_pairs(rest_vel_threshold);
            contacts_resolved += self.solve_oversized_pairs(rest_vel_threshold);
            contacts_resolved += self.solve_environment_planes(rest_vel_threshold);
            self.update_sleeping(sub_dt);
        }
        self.tick = self.tick.wrapping_add(1);
        self.collect_stats(contacts_resolved)
    }

    /// Step the world `steps` times with timestep `dt` to physically ground bodies.
    pub fn settle(&mut self, steps: usize, dt: f32) -> PhysicsStats {
        if steps == 0 || !dt.is_finite() || dt <= 0.0 || self.px.is_empty() {
            return self.collect_stats(0);
        }
        let mut last = self.collect_stats(0);
        for _ in 0..steps {
            last = self.step(dt);
            if last.dynamic_count > 0 && last.sleeping_count == last.dynamic_count {
                break;
            }
        }
        last
    }

    /// Write rigid-body transform matrices (`scale = [1, 1, 1]`) directly into `out`.
    pub fn write_models(&self, out: &mut [Mat4]) {
        self.write_models_scaled(out, false);
    }

    /// Write rigid-body transform matrices directly into `out`, optionally scaling
    /// unit primitives to each body's collider shape.
    ///
    /// When `apply_shape_scale` is `true`, spheres scale by `[radius, radius, radius]`
    /// (matching a unit-radius sphere mesh) and boxes scale by
    /// `[2 * hx, 2 * hy, 2 * hz]` (matching a unit `1x1x1` cube mesh).
    pub fn write_models_scaled(&self, out: &mut [Mat4], apply_shape_scale: bool) {
        let count = self.px.len().min(out.len());
        for (idx, dst) in out.iter_mut().take(count).enumerate() {
            *dst = self.body_model_matrix(idx, apply_shape_scale);
        }
    }

    /// Write column-major 4x4 transform matrices directly into a flat `&mut [f32]` buffer
    /// (16 floats per body, zero alignment assumptions, directly compatible with
    /// `single_models_staging_mut`).
    pub fn write_models_f32(&self, out: &mut [f32], apply_shape_scale: bool) {
        for (idx, chunk) in out.chunks_exact_mut(16).take(self.px.len()).enumerate() {
            let mat = self.body_model_matrix(idx, apply_shape_scale);
            chunk.copy_from_slice(&mat.to_cols_array());
        }
    }

    #[inline]
    fn body_model_matrix(&self, idx: usize, apply_shape_scale: bool) -> Mat4 {
        let scale = if apply_shape_scale {
            if self.is_box[idx] != 0 {
                Vec3::new(self.hx[idx] * 2.0, self.hy[idx] * 2.0, self.hz[idx] * 2.0)
            } else {
                Vec3::splat(self.radius[idx])
            }
        } else {
            Vec3::ONE
        };
        let rot = Quat::from_xyzw(self.qx[idx], self.qy[idx], self.qz[idx], self.qw[idx]);
        let pos = Vec3::new(self.px[idx], self.py[idx], self.pz[idx]);
        Mat4::from_scale_rotation_translation(scale, rot, pos)
    }

    fn collect_stats(&self, contacts_resolved: usize) -> PhysicsStats {
        let body_count = self.px.len();
        let mut dynamic_count = 0usize;
        let mut sleeping_count = 0usize;
        let mut total_kinetic_energy = 0.0f32;
        for idx in 0..body_count {
            let inv_m = self.inv_mass[idx];
            if inv_m > 0.0 {
                dynamic_count += 1;
                if self.active[idx] == 0 {
                    sleeping_count += 1;
                } else {
                    let mass = 1.0 / inv_m;
                    let lin_sq = self.vx[idx] * self.vx[idx]
                        + self.vy[idx] * self.vy[idx]
                        + self.vz[idx] * self.vz[idx];
                    let ang_sq = self.wx[idx] * self.wx[idx]
                        + self.wy[idx] * self.wy[idx]
                        + self.wz[idx] * self.wz[idx];
                    let inertia = 1.0 / self.inv_inertia[idx];
                    total_kinetic_energy += 0.5 * mass * lin_sq + 0.5 * inertia * ang_sq;
                }
            }
        }
        PhysicsStats {
            body_count,
            dynamic_count,
            contacts_resolved,
            sleeping_count,
            total_kinetic_energy,
        }
    }

    #[inline]
    fn integrate_body_scalar(&mut self, idx: usize, sub_dt: f32, half_dt: f32, grav_dt: [f32; 3]) {
        if self.active[idx] == 0 || self.inv_mass[idx] <= 0.0 {
            return;
        }
        let lin_scale = (1.0 - self.lin_damp[idx] * sub_dt).max(0.0);
        let ang_scale = (1.0 - self.ang_damp[idx] * sub_dt).max(0.0);

        let nvx = (self.vx[idx] + grav_dt[0]) * lin_scale;
        let nvy = (self.vy[idx] + grav_dt[1]) * lin_scale;
        let nvz = (self.vz[idx] + grav_dt[2]) * lin_scale;
        self.vx[idx] = nvx;
        self.vy[idx] = nvy;
        self.vz[idx] = nvz;
        self.px[idx] += nvx * sub_dt;
        self.py[idx] += nvy * sub_dt;
        self.pz[idx] += nvz * sub_dt;

        let nwx = self.wx[idx] * ang_scale;
        let nwy = self.wy[idx] * ang_scale;
        let nwz = self.wz[idx] * ang_scale;
        self.wx[idx] = nwx;
        self.wy[idx] = nwy;
        self.wz[idx] = nwz;

        let qx = self.qx[idx];
        let qy = self.qy[idx];
        let qz = self.qz[idx];
        let qw = self.qw[idx];
        let nqx = qx + half_dt * (nwx * qw + nwy * qz - nwz * qy);
        let nqy = qy + half_dt * (nwy * qw + nwz * qx - nwx * qz);
        let nqz = qz + half_dt * (nwz * qw + nwx * qy - nwy * qx);
        let nqw = qw + half_dt * (-nwx * qx - nwy * qy - nwz * qz);
        let len_sq = nqx * nqx + nqy * nqy + nqz * nqz + nqw * nqw;
        if len_sq > EPSILON_SQ {
            let inv_len = 1.0 / len_sq.sqrt();
            self.qx[idx] = nqx * inv_len;
            self.qy[idx] = nqy * inv_len;
            self.qz[idx] = nqz * inv_len;
            self.qw[idx] = nqw * inv_len;
        } else {
            self.qx[idx] = 0.0;
            self.qy[idx] = 0.0;
            self.qz[idx] = 0.0;
            self.qw[idx] = 1.0;
        }
    }

    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
    fn integrate_bodies(&mut self, sub_dt: f32) {
        let len = self.px.len();
        let half_dt = 0.5 * sub_dt;
        let grav_dt = [
            self.config.gravity[0] * sub_dt,
            self.config.gravity[1] * sub_dt,
            self.config.gravity[2] * sub_dt,
        ];
        for idx in 0..len {
            self.integrate_body_scalar(idx, sub_dt, half_dt, grav_dt);
        }
    }

    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    fn integrate_bodies(&mut self, sub_dt: f32) {
        let len = self.px.len();
        let half_dt = 0.5 * sub_dt;
        let grav_dt = [
            self.config.gravity[0] * sub_dt,
            self.config.gravity[1] * sub_dt,
            self.config.gravity[2] * sub_dt,
        ];
        let simd_end = len & !3;
        let mut base = 0usize;
        while base < simd_end {
            self.integrate_four_lanes(base, sub_dt, half_dt, grav_dt);
            base += 4;
        }
        for idx in simd_end..len {
            self.integrate_body_scalar(idx, sub_dt, half_dt, grav_dt);
        }
    }

    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    #[inline]
    fn integrate_four_lanes(&mut self, base: usize, sub_dt: f32, half_dt: f32, grav_dt: [f32; 3]) {
        use std::arch::wasm32::{f32x4, f32x4_gt, f32x4_mul, f32x4_pmax, f32x4_splat, f32x4_sub};

        let zero_v = f32x4_splat(0.0);
        let one_v = f32x4_splat(1.0);
        let dt_v = f32x4_splat(sub_dt);
        let mask = f32x4_gt(
            f32x4(
                dyn_lane_flag(self.active[base], self.inv_mass[base]),
                dyn_lane_flag(self.active[base + 1], self.inv_mass[base + 1]),
                dyn_lane_flag(self.active[base + 2], self.inv_mass[base + 2]),
                dyn_lane_flag(self.active[base + 3], self.inv_mass[base + 3]),
            ),
            zero_v,
        );

        let lin_scale = f32x4_pmax(
            zero_v,
            f32x4_sub(one_v, f32x4_mul(simd_load4(&self.lin_damp, base), dt_v)),
        );
        let ang_scale = f32x4_pmax(
            zero_v,
            f32x4_sub(one_v, f32x4_mul(simd_load4(&self.ang_damp, base), dt_v)),
        );

        simd_step_linear_axis(
            &mut self.px,
            &mut self.vx,
            base,
            grav_dt[0],
            lin_scale,
            dt_v,
            mask,
        );
        simd_step_linear_axis(
            &mut self.py,
            &mut self.vy,
            base,
            grav_dt[1],
            lin_scale,
            dt_v,
            mask,
        );
        simd_step_linear_axis(
            &mut self.pz,
            &mut self.vz,
            base,
            grav_dt[2],
            lin_scale,
            dt_v,
            mask,
        );

        let omega = [
            simd_step_angular_axis(&mut self.wx, base, ang_scale, mask),
            simd_step_angular_axis(&mut self.wy, base, ang_scale, mask),
            simd_step_angular_axis(&mut self.wz, base, ang_scale, mask),
        ];
        let quat_in = [
            simd_load4(&self.qx, base),
            simd_load4(&self.qy, base),
            simd_load4(&self.qz, base),
            simd_load4(&self.qw, base),
        ];
        let quat_out = simd_step_quat(quat_in, omega, half_dt, mask);
        simd_store4(&mut self.qx, base, quat_out[0]);
        simd_store4(&mut self.qy, base, quat_out[1]);
        simd_store4(&mut self.qz, base, quat_out[2]);
        simd_store4(&mut self.qw, base, quat_out[3]);
    }

    fn rebuild_spatial_grid(&mut self) {
        self.current_stamp = self.current_stamp.wrapping_add(1);
        if self.current_stamp == 0 {
            self.cell_stamp.fill(0);
            self.current_stamp = 1;
        }
        let stamp = self.current_stamp;
        let inv_cell = 1.0 / self.effective_cell_size;
        let mask = self.table_mask;
        let body_count = self.px.len();

        let mut entry_count = 0usize;
        for idx in 0..body_count {
            let x = self.px[idx];
            let y = self.py[idx];
            let z = self.pz[idx];
            self.pos_rad[idx] = [x, y, z, self.radius[idx]];
            if self.in_grid[idx] == 0 {
                continue;
            }
            let cx = cell_coord(x, inv_cell);
            let cy = cell_coord(y, inv_cell);
            let cz = cell_coord(z, inv_cell);
            self.cell_xyz[idx] = [cx, cy, cz];

            let bucket = hash_cell(cx, cy, cz, mask);
            let prev_head = if self.cell_stamp[bucket] == stamp {
                self.cell_head[bucket]
            } else {
                self.cell_stamp[bucket] = stamp;
                -1
            };
            self.next_entry[entry_count] = prev_head;
            self.entry_body[entry_count] = usize_to_u32(idx);
            self.cell_head[bucket] = usize_to_i32(entry_count);
            entry_count += 1;
        }
    }

    fn solve_grid_pairs(&mut self, rest_vel_threshold: f32) -> usize {
        if !self.has_boxes {
            return self.solve_grid_pairs_spheres(rest_vel_threshold);
        }
        let body_count = self.px.len();
        let mut contacts = 0usize;

        for body_a in 0..body_count {
            if self.in_grid[body_a] == 0 {
                continue;
            }
            let [cx, cy, cz] = self.cell_xyz[body_a];

            // Center cell: test only j > body_a so each same-cell pair runs once.
            contacts += self.scan_cell_pairs(body_a, cx, cy, cz, true, rest_vel_threshold);

            // 13 forward half-neighborhood cells: each cross-cell pair runs once.
            for (dx, dy, dz) in HALF_NEIGHBORS {
                contacts += self.scan_cell_pairs(
                    body_a,
                    cx.wrapping_add(dx),
                    cy.wrapping_add(dy),
                    cz.wrapping_add(dz),
                    false,
                    rest_vel_threshold,
                );
            }
        }
        contacts
    }

    fn solve_grid_pairs_spheres(&mut self, rest_vel_threshold: f32) -> usize {
        let body_count = self.px.len();
        let mask = self.table_mask;
        let stamp = self.current_stamp;
        let mut contacts = 0usize;

        for body_a in 0..body_count {
            if self.in_grid[body_a] == 0 {
                continue;
            }
            let [cx, cy, cz] = self.cell_xyz[body_a];
            let inv_mass_a = self.inv_mass[body_a];
            let mut active_a = self.active[body_a];
            let mut pa = self.pos_rad[body_a];

            // Center cell (j > body_a) + 13 forward half-neighborhood cells.
            for step in 0..14 {
                let (target, same_cell) = if step == 0 {
                    ([cx, cy, cz], true)
                } else {
                    let (ox, oy, oz) = HALF_NEIGHBORS[step - 1];
                    (
                        [
                            cx.wrapping_add(ox),
                            cy.wrapping_add(oy),
                            cz.wrapping_add(oz),
                        ],
                        false,
                    )
                };
                let bucket = hash_cell(target[0], target[1], target[2], mask);
                if self.cell_stamp[bucket] != stamp {
                    continue;
                }
                let mut entry = self.cell_head[bucket];
                while entry >= 0 {
                    let entry_idx = entry.cast_unsigned() as usize;
                    let body_b = self.entry_body[entry_idx] as usize;
                    entry = self.next_entry[entry_idx];

                    if same_cell && body_b <= body_a {
                        continue;
                    }
                    if self.cell_xyz[body_b] != target {
                        continue;
                    }
                    let inv_mass_b = self.inv_mass[body_b];
                    if inv_mass_a <= 0.0 && inv_mass_b <= 0.0 {
                        continue;
                    }
                    if active_a == 0 && self.active[body_b] == 0 {
                        continue;
                    }
                    let pb = self.pos_rad[body_b];
                    let dx = pb[0] - pa[0];
                    let dy = pb[1] - pa[1];
                    let dz = pb[2] - pa[2];
                    let rad_sum = pa[3] + pb[3];
                    let dist_sq = dx * dx + dy * dy + dz * dz;
                    if dist_sq >= rad_sum * rad_sum {
                        continue;
                    }
                    self.apply_sphere_sphere_contact(
                        body_a,
                        body_b,
                        [dx, dy, dz],
                        dist_sq,
                        rad_sum,
                        rest_vel_threshold,
                    );
                    pa = self.pos_rad[body_a];
                    active_a = self.active[body_a];
                    contacts += 1;
                }
            }
        }
        contacts
    }

    #[inline]
    #[allow(clippy::too_many_lines)]
    fn apply_sphere_sphere_contact(
        &mut self,
        body_a: usize,
        body_b: usize,
        delta: [f32; 3],
        dist_sq: f32,
        rad_sum: f32,
        rest_vel_threshold: f32,
    ) {
        let inv_mass_a = self.inv_mass[body_a];
        let inv_mass_b = self.inv_mass[body_b];
        let inv_mass_sum = inv_mass_a + inv_mass_b;
        if inv_mass_sum <= 0.0 {
            return;
        }
        let (nx, ny, nz, penetration) = if dist_sq > EPSILON_SQ {
            let dist = dist_sq.sqrt();
            let inv_dist = 1.0 / dist;
            (
                delta[0] * inv_dist,
                delta[1] * inv_dist,
                delta[2] * inv_dist,
                rad_sum - dist,
            )
        } else {
            (0.0, 1.0, 0.0, rad_sum)
        };

        let corr_mag = ((penetration - POSITION_SLOP).max(0.0) * POSITION_PERCENT) / inv_mass_sum;
        if corr_mag > 0.0 {
            let ca = corr_mag * inv_mass_a;
            let cb = corr_mag * inv_mass_b;
            let nax = self.px[body_a] - nx * ca;
            let nay = self.py[body_a] - ny * ca;
            let naz = self.pz[body_a] - nz * ca;
            self.px[body_a] = nax;
            self.py[body_a] = nay;
            self.pz[body_a] = naz;
            self.pos_rad[body_a][0] = nax;
            self.pos_rad[body_a][1] = nay;
            self.pos_rad[body_a][2] = naz;

            let nbx = self.px[body_b] + nx * cb;
            let nby = self.py[body_b] + ny * cb;
            let nbz = self.pz[body_b] + nz * cb;
            self.px[body_b] = nbx;
            self.py[body_b] = nby;
            self.pz[body_b] = nbz;
            self.pos_rad[body_b][0] = nbx;
            self.pos_rad[body_b][1] = nby;
            self.pos_rad[body_b][2] = nbz;
        }

        let rad_a = self.radius[body_a];
        let rad_b = self.radius[body_b];
        let mut vax = self.vx[body_a];
        let mut vay = self.vy[body_a];
        let mut vaz = self.vz[body_a];
        let mut vbx = self.vx[body_b];
        let mut vby = self.vy[body_b];
        let mut vbz = self.vz[body_b];
        let mut wax = self.wx[body_a];
        let mut way = self.wy[body_a];
        let mut waz = self.wz[body_a];
        let mut wbx = self.wx[body_b];
        let mut wby = self.wy[body_b];
        let mut wbz = self.wz[body_b];

        // For spheres, arm_a = +n * rad_a and arm_b = -n * rad_b, so
        // w_b x arm_b - w_a x arm_a = -(rad_b * w_b + rad_a * w_a) x n.
        let sx = rad_b * wbx + rad_a * wax;
        let sy = rad_b * wby + rad_a * way;
        let sz = rad_b * wbz + rad_a * waz;
        let rvx = (vbx - vax) - (sy * nz - sz * ny);
        let rvy = (vby - vay) - (sz * nx - sx * nz);
        let rvz = (vbz - vaz) - (sx * ny - sy * nx);

        if rvx * rvx + rvy * rvy + rvz * rvz > WAKE_SPEED_SQ || penetration > POSITION_SLOP * 2.0 {
            self.wake_body_if_dynamic(body_a);
            self.wake_body_if_dynamic(body_b);
        }

        let vel_n = rvx * nx + rvy * ny + rvz * nz;
        if vel_n >= 0.0 {
            return;
        }

        let eff_rest = if -vel_n < rest_vel_threshold {
            0.0
        } else {
            self.restitution[body_a].max(self.restitution[body_b])
        };

        // arm x n == 0 identically for spheres -> denom_n = inv_mass_sum, zero normal torque.
        let normal_j = -(1.0 + eff_rest) * vel_n / inv_mass_sum;
        let jna = normal_j * inv_mass_a;
        let jnb = normal_j * inv_mass_b;
        vax -= nx * jna;
        vay -= ny * jna;
        vaz -= nz * jna;
        vbx += nx * jnb;
        vby += ny * jnb;
        vbz += nz * jnb;

        // Tangential friction (exact analytical denom_t for spheres).
        let tx = rvx - nx * vel_n;
        let ty = rvy - ny * vel_n;
        let tz = rvz - nz * vel_n;
        let t_len_sq = tx * tx + ty * ty + tz * tz;
        if t_len_sq > EPSILON_SQ {
            let t_len = t_len_sq.sqrt();
            let inv_t = 1.0 / t_len;
            let ux = tx * inv_t;
            let uy = ty * inv_t;
            let uz = tz * inv_t;

            let inv_inertia_a = self.inv_inertia[body_a];
            let inv_inertia_b = self.inv_inertia[body_b];
            let denom_t =
                inv_mass_sum + rad_a * rad_a * inv_inertia_a + rad_b * rad_b * inv_inertia_b;
            if denom_t > EPSILON_SQ {
                let fric_a = self.friction[body_a];
                let fric_b = self.friction[body_b];
                let mu = if (fric_a - fric_b).abs() < 1e-6 {
                    fric_a
                } else {
                    (fric_a * fric_b).sqrt()
                };
                let max_jt = normal_j * mu;
                let jt = (-t_len / denom_t).clamp(-max_jt, max_jt);
                let jtx = ux * jt;
                let jty = uy * jt;
                let jtz = uz * jt;

                vax -= jtx * inv_mass_a;
                vay -= jty * inv_mass_a;
                vaz -= jtz * inv_mass_a;
                vbx += jtx * inv_mass_b;
                vby += jty * inv_mass_b;
                vbz += jtz * inv_mass_b;

                // n x j_t = (ny*jtz - nz*jty, nz*jtx - nx*jtz, nx*jty - ny*jtx)
                let cx = ny * jtz - nz * jty;
                let cy = nz * jtx - nx * jtz;
                let cz = nx * jty - ny * jtx;
                let spin_a = rad_a * inv_inertia_a;
                let spin_b = rad_b * inv_inertia_b;
                wax -= cx * spin_a;
                way -= cy * spin_a;
                waz -= cz * spin_a;
                wbx -= cx * spin_b;
                wby -= cy * spin_b;
                wbz -= cz * spin_b;
            }
        }

        self.vx[body_a] = vax;
        self.vy[body_a] = vay;
        self.vz[body_a] = vaz;
        self.wx[body_a] = wax;
        self.wy[body_a] = way;
        self.wz[body_a] = waz;
        self.vx[body_b] = vbx;
        self.vy[body_b] = vby;
        self.vz[body_b] = vbz;
        self.wx[body_b] = wbx;
        self.wy[body_b] = wby;
        self.wz[body_b] = wbz;
    }

    fn scan_cell_pairs(
        &mut self,
        body_a: usize,
        target_x: i32,
        target_y: i32,
        target_z: i32,
        same_cell: bool,
        rest_vel_threshold: f32,
    ) -> usize {
        let target = [target_x, target_y, target_z];
        let bucket = hash_cell(target_x, target_y, target_z, self.table_mask);
        if self.cell_stamp[bucket] != self.current_stamp {
            return 0;
        }
        let mut contacts = 0usize;
        let mut entry = self.cell_head[bucket];
        while entry >= 0 {
            let entry_idx = entry.cast_unsigned() as usize;
            let body_b = self.entry_body[entry_idx] as usize;
            entry = self.next_entry[entry_idx];

            if same_cell && body_b <= body_a {
                continue;
            }
            if self.cell_xyz[body_b] != target {
                continue;
            }
            if self.resolve_body_pair(body_a, body_b, rest_vel_threshold) {
                contacts += 1;
            }
        }
        contacts
    }

    fn solve_oversized_pairs(&mut self, rest_vel_threshold: f32) -> usize {
        let oversized_len = self.oversized.len();
        if oversized_len == 0 {
            return 0;
        }
        let body_count = self.px.len();
        let mut contacts = 0usize;
        for slot in 0..oversized_len {
            let body_a = self.oversized[slot] as usize;
            for body_b in 0..body_count {
                if body_b == body_a {
                    continue;
                }
                if self.in_grid[body_b] == 0 && body_b <= body_a {
                    continue;
                }
                if self.resolve_body_pair(body_a, body_b, rest_vel_threshold) {
                    contacts += 1;
                }
            }
        }
        contacts
    }

    fn resolve_body_pair(&mut self, body_a: usize, body_b: usize, rest_vel_threshold: f32) -> bool {
        if self.inv_mass[body_a] <= 0.0 && self.inv_mass[body_b] <= 0.0 {
            return false;
        }
        if self.active[body_a] == 0 && self.active[body_b] == 0 {
            return false;
        }

        let dx = self.px[body_b] - self.px[body_a];
        let dy = self.py[body_b] - self.py[body_a];
        let dz = self.pz[body_b] - self.pz[body_a];
        let rad_sum = self.radius[body_a] + self.radius[body_b];
        let dist_sq = dx * dx + dy * dy + dz * dz;
        if dist_sq >= rad_sum * rad_sum {
            return false;
        }

        let contact = match (self.is_box[body_a] != 0, self.is_box[body_b] != 0) {
            (false, false) => Some(sphere_sphere_contact(
                Vec3::new(self.px[body_a], self.py[body_a], self.pz[body_a]),
                self.radius[body_a],
                Vec3::new(dx, dy, dz),
                dist_sq,
                rad_sum,
            )),
            (true, false) => box_sphere_contact(
                self.body_obb(body_a),
                Vec3::new(self.px[body_b], self.py[body_b], self.pz[body_b]),
                self.radius[body_b],
            ),
            (false, true) => box_sphere_contact(
                self.body_obb(body_b),
                Vec3::new(self.px[body_a], self.py[body_a], self.pz[body_a]),
                self.radius[body_a],
            )
            .map(|hit| Contact {
                normal: -hit.normal,
                point: hit.point,
                penetration: hit.penetration,
            }),
            (true, true) => box_box_sat_contact(self.body_obb(body_a), self.body_obb(body_b)),
        };

        let Some(hit) = contact else {
            return false;
        };
        self.apply_pair_contact(body_a, body_b, hit, rest_vel_threshold);
        true
    }

    #[inline]
    fn body_obb(&self, idx: usize) -> Obb {
        let rot = Mat3::from_quat(Quat::from_xyzw(
            self.qx[idx],
            self.qy[idx],
            self.qz[idx],
            self.qw[idx],
        ));
        Obb {
            center: Vec3::new(self.px[idx], self.py[idx], self.pz[idx]),
            axes: [rot.x_axis, rot.y_axis, rot.z_axis],
            half: Vec3::new(self.hx[idx], self.hy[idx], self.hz[idx]),
        }
    }

    fn apply_pair_contact(
        &mut self,
        body_a: usize,
        body_b: usize,
        hit: Contact,
        rest_vel_threshold: f32,
    ) {
        let inertia = PairInertia {
            inv_mass_a: self.inv_mass[body_a],
            inv_mass_b: self.inv_mass[body_b],
            inv_inertia_a: self.inv_inertia[body_a],
            inv_inertia_b: self.inv_inertia[body_b],
            inv_mass_sum: self.inv_mass[body_a] + self.inv_mass[body_b],
        };
        if inertia.inv_mass_sum <= 0.0 {
            return;
        }

        let normal = hit.normal;
        let corr_mag =
            ((hit.penetration - POSITION_SLOP).max(0.0) * POSITION_PERCENT) / inertia.inv_mass_sum;
        if corr_mag > 0.0 {
            let corr_a = normal * (corr_mag * inertia.inv_mass_a);
            let corr_b = normal * (corr_mag * inertia.inv_mass_b);
            self.px[body_a] -= corr_a.x;
            self.py[body_a] -= corr_a.y;
            self.pz[body_a] -= corr_a.z;
            self.px[body_b] += corr_b.x;
            self.py[body_b] += corr_b.y;
            self.pz[body_b] += corr_b.z;
        }

        let arm_a = hit.point - Vec3::new(self.px[body_a], self.py[body_a], self.pz[body_a]);
        let arm_b = hit.point - Vec3::new(self.px[body_b], self.py[body_b], self.pz[body_b]);
        let mut motion = PairMotion {
            vel_a: Vec3::new(self.vx[body_a], self.vy[body_a], self.vz[body_a]),
            vel_b: Vec3::new(self.vx[body_b], self.vy[body_b], self.vz[body_b]),
            ang_a: Vec3::new(self.wx[body_a], self.wy[body_a], self.wz[body_a]),
            ang_b: Vec3::new(self.wx[body_b], self.wy[body_b], self.wz[body_b]),
        };

        let rel_vel =
            (motion.vel_b + motion.ang_b.cross(arm_b)) - (motion.vel_a + motion.ang_a.cross(arm_a));
        if rel_vel.length_squared() > WAKE_SPEED_SQ || hit.penetration > POSITION_SLOP * 2.0 {
            self.wake_body_if_dynamic(body_a);
            self.wake_body_if_dynamic(body_b);
        }

        let vel_n = rel_vel.dot(normal);
        if vel_n >= 0.0 {
            return;
        }

        let eff_rest = if -vel_n < rest_vel_threshold {
            0.0
        } else {
            self.restitution[body_a].max(self.restitution[body_b])
        };
        let cross_norm_a = arm_a.cross(normal);
        let cross_norm_b = arm_b.cross(normal);
        let denom_n = inertia.inv_mass_sum
            + cross_norm_a.length_squared() * inertia.inv_inertia_a
            + cross_norm_b.length_squared() * inertia.inv_inertia_b;
        if denom_n <= EPSILON_SQ {
            return;
        }

        let normal_j = -(1.0 + eff_rest) * vel_n / denom_n;
        let impulse_n = normal * normal_j;
        motion.vel_a -= impulse_n * inertia.inv_mass_a;
        motion.vel_b += impulse_n * inertia.inv_mass_b;
        motion.ang_a -= arm_a.cross(impulse_n) * inertia.inv_inertia_a;
        motion.ang_b += arm_b.cross(impulse_n) * inertia.inv_inertia_b;

        let mu = (self.friction[body_a] * self.friction[body_b]).sqrt();
        apply_pair_friction(&mut motion, inertia, normal, arm_a, arm_b, normal_j * mu);
        self.store_pair_motion(body_a, body_b, motion);
    }

    #[inline]
    fn wake_body_if_dynamic(&mut self, idx: usize) {
        if self.inv_mass[idx] > 0.0 && self.active[idx] == 0 {
            self.active[idx] = 1;
            self.sleep_timer[idx] = 0.0;
        }
    }

    #[inline]
    fn store_pair_motion(&mut self, body_a: usize, body_b: usize, motion: PairMotion) {
        self.vx[body_a] = motion.vel_a.x;
        self.vy[body_a] = motion.vel_a.y;
        self.vz[body_a] = motion.vel_a.z;
        self.wx[body_a] = motion.ang_a.x;
        self.wy[body_a] = motion.ang_a.y;
        self.wz[body_a] = motion.ang_a.z;
        self.vx[body_b] = motion.vel_b.x;
        self.vy[body_b] = motion.vel_b.y;
        self.vz[body_b] = motion.vel_b.z;
        self.wx[body_b] = motion.ang_b.x;
        self.wy[body_b] = motion.ang_b.y;
        self.wz[body_b] = motion.ang_b.z;
    }

    fn solve_environment_planes(&mut self, rest_vel_threshold: f32) -> usize {
        let mut contacts = 0usize;
        let body_count = self.px.len();
        let floor_rest = self.config.floor_restitution;
        let floor_fric = self.config.floor_friction;

        if let Some(floor_y) = self.config.floor_y {
            let floor_plane = PlaneSpec {
                normal: Vec3::Y,
                offset: floor_y,
                restitution: floor_rest,
                friction: floor_fric,
            };
            for idx in 0..body_count {
                if self.inv_mass[idx] > 0.0
                    && self.active[idx] != 0
                    && self.py[idx] - self.radius[idx] < floor_y
                    && self.resolve_body_plane(idx, floor_plane, rest_vel_threshold)
                {
                    contacts += 1;
                }
            }
        }

        if let Some(min_b) = self.config.bounds_min {
            contacts += self.solve_bounds_min(min_b, floor_rest, floor_fric, rest_vel_threshold);
        }
        if let Some(max_b) = self.config.bounds_max {
            contacts += self.solve_bounds_max(max_b, floor_rest, floor_fric, rest_vel_threshold);
        }

        let plane_count = self.planes.len();
        for p_idx in 0..plane_count {
            let raw = self.planes[p_idx];
            let plane = PlaneSpec {
                normal: Vec3::from_array(raw.normal),
                offset: raw.offset,
                restitution: raw.restitution,
                friction: raw.friction,
            };
            for idx in 0..body_count {
                if self.inv_mass[idx] > 0.0
                    && self.active[idx] != 0
                    && self.resolve_body_plane(idx, plane, rest_vel_threshold)
                {
                    contacts += 1;
                }
            }
        }
        contacts
    }

    fn solve_bounds_min(
        &mut self,
        min_b: [f32; 3],
        restitution: f32,
        friction: f32,
        rest_vel_threshold: f32,
    ) -> usize {
        let planes = [
            PlaneSpec {
                normal: Vec3::X,
                offset: min_b[0],
                restitution,
                friction,
            },
            PlaneSpec {
                normal: Vec3::Y,
                offset: min_b[1],
                restitution,
                friction,
            },
            PlaneSpec {
                normal: Vec3::Z,
                offset: min_b[2],
                restitution,
                friction,
            },
        ];
        let mut contacts = 0usize;
        for idx in 0..self.px.len() {
            if self.inv_mass[idx] <= 0.0 || self.active[idx] == 0 {
                continue;
            }
            let rad = self.radius[idx];
            if self.px[idx] - rad < min_b[0]
                && self.resolve_body_plane(idx, planes[0], rest_vel_threshold)
            {
                contacts += 1;
            }
            if self.py[idx] - rad < min_b[1]
                && self.resolve_body_plane(idx, planes[1], rest_vel_threshold)
            {
                contacts += 1;
            }
            if self.pz[idx] - rad < min_b[2]
                && self.resolve_body_plane(idx, planes[2], rest_vel_threshold)
            {
                contacts += 1;
            }
        }
        contacts
    }

    fn solve_bounds_max(
        &mut self,
        max_b: [f32; 3],
        restitution: f32,
        friction: f32,
        rest_vel_threshold: f32,
    ) -> usize {
        let planes = [
            PlaneSpec {
                normal: Vec3::NEG_X,
                offset: -max_b[0],
                restitution,
                friction,
            },
            PlaneSpec {
                normal: Vec3::NEG_Y,
                offset: -max_b[1],
                restitution,
                friction,
            },
            PlaneSpec {
                normal: Vec3::NEG_Z,
                offset: -max_b[2],
                restitution,
                friction,
            },
        ];
        let mut contacts = 0usize;
        for idx in 0..self.px.len() {
            if self.inv_mass[idx] <= 0.0 || self.active[idx] == 0 {
                continue;
            }
            let rad = self.radius[idx];
            if self.px[idx] + rad > max_b[0]
                && self.resolve_body_plane(idx, planes[0], rest_vel_threshold)
            {
                contacts += 1;
            }
            if self.py[idx] + rad > max_b[1]
                && self.resolve_body_plane(idx, planes[1], rest_vel_threshold)
            {
                contacts += 1;
            }
            if self.pz[idx] + rad > max_b[2]
                && self.resolve_body_plane(idx, planes[2], rest_vel_threshold)
            {
                contacts += 1;
            }
        }
        contacts
    }

    fn resolve_body_plane(
        &mut self,
        idx: usize,
        plane: PlaneSpec,
        rest_vel_threshold: f32,
    ) -> bool {
        let mut pos = Vec3::new(self.px[idx], self.py[idx], self.pz[idx]);
        let normal = plane.normal;
        let center_dist = normal.dot(pos) - plane.offset;

        let (pen, contact_offset, flat_support) = if self.is_box[idx] == 0 {
            let rad = self.radius[idx];
            let pen = rad - center_dist;
            if pen <= 0.0 {
                return false;
            }
            (pen, -normal * rad, false)
        } else {
            let obb = self.body_obb(idx);
            let ext = obb.axes[0].dot(normal).abs() * obb.half.x
                + obb.axes[1].dot(normal).abs() * obb.half.y
                + obb.axes[2].dot(normal).abs() * obb.half.z;
            let max_pen = ext - center_dist;
            if max_pen <= 0.0 {
                return false;
            }
            let (weighted_offset, support_corners) =
                box_plane_support(obb, normal, center_dist, max_pen);
            (max_pen, weighted_offset, support_corners >= 2)
        };

        // Exact hard projection keeps spheres and rotated boxes strictly inside bounds/floor.
        pos += normal * pen;
        self.px[idx] = pos.x;
        self.py[idx] = pos.y;
        self.pz[idx] = pos.z;

        let inv_m = self.inv_mass[idx];
        let inv_i = self.inv_inertia[idx];
        let mut vel = Vec3::new(self.vx[idx], self.vy[idx], self.vz[idx]);
        let mut ang = Vec3::new(self.wx[idx], self.wy[idx], self.wz[idx]);

        let vel_n = (vel + ang.cross(contact_offset)).dot(normal);
        if vel_n < 0.0 {
            let eff_rest = if -vel_n < rest_vel_threshold {
                0.0
            } else {
                self.restitution[idx].max(plane.restitution)
            };
            let arm_n = contact_offset.cross(normal);
            let denom_n = inv_m + arm_n.length_squared() * inv_i;
            if denom_n > EPSILON_SQ {
                let normal_j = -(1.0 + eff_rest) * vel_n / denom_n;
                let impulse_n = normal * normal_j;
                vel += impulse_n * inv_m;
                ang += contact_offset.cross(impulse_n) * inv_i;
                let mu = (self.friction[idx] * plane.friction).sqrt();
                apply_plane_friction(
                    &mut vel,
                    &mut ang,
                    normal,
                    contact_offset,
                    inv_m,
                    inv_i,
                    normal_j * mu,
                );
            }
            if flat_support && eff_rest <= 0.0 {
                ang *= 0.7;
            }
        }

        self.vx[idx] = vel.x;
        self.vy[idx] = vel.y;
        self.vz[idx] = vel.z;
        self.wx[idx] = ang.x;
        self.wy[idx] = ang.y;
        self.wz[idx] = ang.z;
        true
    }

    fn update_sleeping(&mut self, sub_dt: f32) {
        let len = self.px.len();
        for idx in 0..len {
            if self.inv_mass[idx] <= 0.0 || self.active[idx] == 0 {
                continue;
            }
            let lin_sq = self.vx[idx] * self.vx[idx]
                + self.vy[idx] * self.vy[idx]
                + self.vz[idx] * self.vz[idx];
            let ang_sq = self.wx[idx] * self.wx[idx]
                + self.wy[idx] * self.wy[idx]
                + self.wz[idx] * self.wz[idx];
            if lin_sq < SLEEP_LIN_SPEED_SQ && ang_sq < SLEEP_ANG_SPEED_SQ {
                let elapsed = self.sleep_timer[idx] + sub_dt;
                self.sleep_timer[idx] = elapsed;
                if elapsed >= SLEEP_TIME_THRESHOLD {
                    self.active[idx] = 0;
                    self.vx[idx] = 0.0;
                    self.vy[idx] = 0.0;
                    self.vz[idx] = 0.0;
                    self.wx[idx] = 0.0;
                    self.wy[idx] = 0.0;
                    self.wz[idx] = 0.0;
                }
            } else {
                self.sleep_timer[idx] = 0.0;
            }
        }
    }
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[inline]
fn dyn_lane_flag(active: u8, inv_mass: f32) -> f32 {
    if active != 0 && inv_mass > 0.0 {
        1.0
    } else {
        0.0
    }
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[inline]
fn simd_load4(slice: &[f32], base: usize) -> std::arch::wasm32::v128 {
    std::arch::wasm32::f32x4(
        slice[base],
        slice[base + 1],
        slice[base + 2],
        slice[base + 3],
    )
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[inline]
fn simd_store4(slice: &mut [f32], base: usize, vec: std::arch::wasm32::v128) {
    use std::arch::wasm32::f32x4_extract_lane;
    slice[base] = f32x4_extract_lane::<0>(vec);
    slice[base + 1] = f32x4_extract_lane::<1>(vec);
    slice[base + 2] = f32x4_extract_lane::<2>(vec);
    slice[base + 3] = f32x4_extract_lane::<3>(vec);
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[inline]
fn simd_step_linear_axis(
    pos: &mut [f32],
    vel: &mut [f32],
    base: usize,
    grav_dt_axis: f32,
    lin_scale: std::arch::wasm32::v128,
    dt_v: std::arch::wasm32::v128,
    mask: std::arch::wasm32::v128,
) {
    use std::arch::wasm32::{f32x4_add, f32x4_mul, f32x4_splat, v128_bitselect};
    let old_vel = simd_load4(vel, base);
    let new_vel = v128_bitselect(
        f32x4_mul(f32x4_add(old_vel, f32x4_splat(grav_dt_axis)), lin_scale),
        old_vel,
        mask,
    );
    simd_store4(vel, base, new_vel);
    let old_pos = simd_load4(pos, base);
    let new_pos = v128_bitselect(f32x4_add(old_pos, f32x4_mul(new_vel, dt_v)), old_pos, mask);
    simd_store4(pos, base, new_pos);
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[inline]
fn simd_step_angular_axis(
    ang: &mut [f32],
    base: usize,
    ang_scale: std::arch::wasm32::v128,
    mask: std::arch::wasm32::v128,
) -> std::arch::wasm32::v128 {
    use std::arch::wasm32::{f32x4_mul, v128_bitselect};
    let old_ang = simd_load4(ang, base);
    let new_ang = v128_bitselect(f32x4_mul(old_ang, ang_scale), old_ang, mask);
    simd_store4(ang, base, new_ang);
    new_ang
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[inline]
fn simd_step_quat(
    quat: [std::arch::wasm32::v128; 4],
    omega: [std::arch::wasm32::v128; 3],
    half_dt: f32,
    mask: std::arch::wasm32::v128,
) -> [std::arch::wasm32::v128; 4] {
    use std::arch::wasm32::{
        f32x4_add, f32x4_div, f32x4_gt, f32x4_mul, f32x4_pmax, f32x4_splat, f32x4_sqrt, f32x4_sub,
        v128_bitselect,
    };

    let zero_v = f32x4_splat(0.0);
    let one_v = f32x4_splat(1.0);
    let half_dt_v = f32x4_splat(half_dt);
    let eps_v = f32x4_splat(EPSILON_SQ);

    let dqx = f32x4_sub(
        f32x4_add(f32x4_mul(omega[0], quat[3]), f32x4_mul(omega[1], quat[2])),
        f32x4_mul(omega[2], quat[1]),
    );
    let dqy = f32x4_sub(
        f32x4_add(f32x4_mul(omega[1], quat[3]), f32x4_mul(omega[2], quat[0])),
        f32x4_mul(omega[0], quat[2]),
    );
    let dqz = f32x4_sub(
        f32x4_add(f32x4_mul(omega[2], quat[3]), f32x4_mul(omega[0], quat[1])),
        f32x4_mul(omega[1], quat[0]),
    );
    let dqw = f32x4_sub(
        zero_v,
        f32x4_add(
            f32x4_add(f32x4_mul(omega[0], quat[0]), f32x4_mul(omega[1], quat[1])),
            f32x4_mul(omega[2], quat[2]),
        ),
    );

    let cand = [
        f32x4_add(quat[0], f32x4_mul(half_dt_v, dqx)),
        f32x4_add(quat[1], f32x4_mul(half_dt_v, dqy)),
        f32x4_add(quat[2], f32x4_mul(half_dt_v, dqz)),
        f32x4_add(quat[3], f32x4_mul(half_dt_v, dqw)),
    ];
    let len_sq = f32x4_add(
        f32x4_add(f32x4_mul(cand[0], cand[0]), f32x4_mul(cand[1], cand[1])),
        f32x4_add(f32x4_mul(cand[2], cand[2]), f32x4_mul(cand[3], cand[3])),
    );
    let inv_len = f32x4_div(one_v, f32x4_sqrt(f32x4_pmax(len_sq, eps_v)));
    let valid_q = f32x4_gt(len_sq, eps_v);

    [
        v128_bitselect(
            v128_bitselect(f32x4_mul(cand[0], inv_len), zero_v, valid_q),
            quat[0],
            mask,
        ),
        v128_bitselect(
            v128_bitselect(f32x4_mul(cand[1], inv_len), zero_v, valid_q),
            quat[1],
            mask,
        ),
        v128_bitselect(
            v128_bitselect(f32x4_mul(cand[2], inv_len), zero_v, valid_q),
            quat[2],
            mask,
        ),
        v128_bitselect(
            v128_bitselect(f32x4_mul(cand[3], inv_len), one_v, valid_q),
            quat[3],
            mask,
        ),
    ]
}

#[inline]
fn apply_pair_friction(
    motion: &mut PairMotion,
    inertia: PairInertia,
    normal: Vec3,
    arm_a: Vec3,
    arm_b: Vec3,
    max_friction_j: f32,
) {
    let post_rel =
        (motion.vel_b + motion.ang_b.cross(arm_b)) - (motion.vel_a + motion.ang_a.cross(arm_a));
    let tangent_raw = post_rel - normal * post_rel.dot(normal);
    let tangent_sq = tangent_raw.length_squared();
    if tangent_sq <= TANGENT_EPS_SQ {
        return;
    }
    let tangent = tangent_raw / tangent_sq.sqrt();
    let cross_tang_a = arm_a.cross(tangent);
    let cross_tang_b = arm_b.cross(tangent);
    let denom_t = inertia.inv_mass_sum
        + cross_tang_a.length_squared() * inertia.inv_inertia_a
        + cross_tang_b.length_squared() * inertia.inv_inertia_b;
    if denom_t <= EPSILON_SQ {
        return;
    }
    let tangent_j = (-post_rel.dot(tangent) / denom_t).clamp(-max_friction_j, max_friction_j);
    let impulse_t = tangent * tangent_j;
    motion.vel_a -= impulse_t * inertia.inv_mass_a;
    motion.vel_b += impulse_t * inertia.inv_mass_b;
    motion.ang_a -= arm_a.cross(impulse_t) * inertia.inv_inertia_a;
    motion.ang_b += arm_b.cross(impulse_t) * inertia.inv_inertia_b;
}

#[inline]
fn apply_plane_friction(
    vel: &mut Vec3,
    ang: &mut Vec3,
    normal: Vec3,
    contact_offset: Vec3,
    inv_m: f32,
    inv_i: f32,
    max_friction_j: f32,
) {
    let post_vel = *vel + ang.cross(contact_offset);
    let tangent_raw = post_vel - normal * post_vel.dot(normal);
    let tangent_sq = tangent_raw.length_squared();
    if tangent_sq <= TANGENT_EPS_SQ {
        return;
    }
    let tangent = tangent_raw / tangent_sq.sqrt();
    let arm_t = contact_offset.cross(tangent);
    let denom_t = inv_m + arm_t.length_squared() * inv_i;
    if denom_t <= EPSILON_SQ {
        return;
    }
    let tangent_j = (-post_vel.dot(tangent) / denom_t).clamp(-max_friction_j, max_friction_j);
    let impulse_t = tangent * tangent_j;
    *vel += impulse_t * inv_m;
    *ang += contact_offset.cross(impulse_t) * inv_i;
}

#[inline]
fn sphere_sphere_contact(
    pos_a: Vec3,
    rad_a: f32,
    delta: Vec3,
    dist_sq: f32,
    rad_sum: f32,
) -> Contact {
    if dist_sq > EPSILON_SQ {
        let dist = dist_sq.sqrt();
        let normal = delta / dist;
        let penetration = rad_sum - dist;
        Contact {
            normal,
            point: pos_a + normal * (rad_a - 0.5 * penetration),
            penetration,
        }
    } else {
        Contact {
            normal: Vec3::Y,
            point: pos_a,
            penetration: rad_sum,
        }
    }
}

fn box_sphere_contact(obb: Obb, sphere_center: Vec3, sphere_radius: f32) -> Option<Contact> {
    let rel = sphere_center - obb.center;
    let local_s = Vec3::new(
        rel.dot(obb.axes[0]),
        rel.dot(obb.axes[1]),
        rel.dot(obb.axes[2]),
    );
    let closest_local = local_s.clamp(-obb.half, obb.half);
    let diff_local = local_s - closest_local;
    let dist_sq = diff_local.length_squared();

    if dist_sq > EPSILON_SQ {
        if dist_sq >= sphere_radius * sphere_radius {
            return None;
        }
        let dist = dist_sq.sqrt();
        let normal_local = diff_local / dist;
        let normal = obb.axes[0] * normal_local.x
            + obb.axes[1] * normal_local.y
            + obb.axes[2] * normal_local.z;
        let point = obb.center
            + obb.axes[0] * closest_local.x
            + obb.axes[1] * closest_local.y
            + obb.axes[2] * closest_local.z;
        return Some(Contact {
            normal,
            point,
            penetration: sphere_radius - dist,
        });
    }

    // Sphere center lies inside the box: push out through the nearest face.
    let pen_x = obb.half.x - local_s.x.abs();
    let pen_y = obb.half.y - local_s.y.abs();
    let pen_z = obb.half.z - local_s.z.abs();
    let (normal, face_local, pen) = if pen_x <= pen_y && pen_x <= pen_z {
        let sign = if local_s.x >= 0.0 { 1.0 } else { -1.0 };
        (
            obb.axes[0] * sign,
            Vec3::new(sign * obb.half.x, local_s.y, local_s.z),
            pen_x + sphere_radius,
        )
    } else if pen_y <= pen_z {
        let sign = if local_s.y >= 0.0 { 1.0 } else { -1.0 };
        (
            obb.axes[1] * sign,
            Vec3::new(local_s.x, sign * obb.half.y, local_s.z),
            pen_y + sphere_radius,
        )
    } else {
        let sign = if local_s.z >= 0.0 { 1.0 } else { -1.0 };
        (
            obb.axes[2] * sign,
            Vec3::new(local_s.x, local_s.y, sign * obb.half.z),
            pen_z + sphere_radius,
        )
    };
    let point = obb.center
        + obb.axes[0] * face_local.x
        + obb.axes[1] * face_local.y
        + obb.axes[2] * face_local.z;
    Some(Contact {
        normal,
        point,
        penetration: pen,
    })
}

fn obb_support_point(obb: Obb, dir: Vec3, ref_center: Vec3) -> Vec3 {
    let half = [obb.half.x, obb.half.y, obb.half.z];
    let to_ref = ref_center - obb.center;
    let mut result = obb.center;
    for (axis, ext) in obb.axes.iter().copied().zip(half) {
        let proj = dir.dot(axis);
        let coord = if proj > FACE_SUPPORT_DOT {
            ext
        } else if proj < -FACE_SUPPORT_DOT {
            -ext
        } else {
            to_ref.dot(axis).clamp(-ext, ext)
        };
        result += axis * coord;
    }
    result
}

fn sat_edge_axes(obb_a: Obb, obb_b: Obb, delta: Vec3, best: &mut SatBest) -> bool {
    let half_a = [obb_a.half.x, obb_a.half.y, obb_a.half.z];
    let half_b = [obb_b.half.x, obb_b.half.y, obb_b.half.z];
    for row in 0..3 {
        for col in 0..3 {
            let raw_axis = obb_a.axes[row].cross(obb_b.axes[col]);
            let len_sq = raw_axis.length_squared();
            if len_sq < PARALLEL_CROSS_EPS_SQ {
                continue;
            }
            let axis = raw_axis / len_sq.sqrt();
            let rad_a = half_a[0] * axis.dot(obb_a.axes[0]).abs()
                + half_a[1] * axis.dot(obb_a.axes[1]).abs()
                + half_a[2] * axis.dot(obb_a.axes[2]).abs();
            let rad_b = half_b[0] * axis.dot(obb_b.axes[0]).abs()
                + half_b[1] * axis.dot(obb_b.axes[1]).abs()
                + half_b[2] * axis.dot(obb_b.axes[2]).abs();
            let proj_t = delta.dot(axis);
            let overlap = rad_a + rad_b - proj_t.abs();
            if overlap <= 0.0 {
                return false;
            }
            if overlap * EDGE_AXIS_BIAS < best.overlap {
                best.overlap = overlap;
                best.normal = if proj_t < 0.0 { -axis } else { axis };
                best.kind = 2;
            }
        }
    }
    true
}

fn box_box_sat_contact(obb_a: Obb, obb_b: Obb) -> Option<Contact> {
    let delta = obb_b.center - obb_a.center;
    let half_a = [obb_a.half.x, obb_a.half.y, obb_a.half.z];
    let half_b = [obb_b.half.x, obb_b.half.y, obb_b.half.z];

    let mut abs_rot = [[0.0f32; 3]; 3];
    for (row, dst_row) in abs_rot.iter_mut().enumerate() {
        for (col, dst_cell) in dst_row.iter_mut().enumerate() {
            *dst_cell = obb_a.axes[row].dot(obb_b.axes[col]).abs() + 1e-6;
        }
    }

    let mut best = SatBest {
        overlap: f32::INFINITY,
        normal: Vec3::Y,
        kind: 0,
    };

    for row in 0..3 {
        let axis = obb_a.axes[row];
        let proj_t = delta.dot(axis);
        let rad_b =
            half_b[0] * abs_rot[row][0] + half_b[1] * abs_rot[row][1] + half_b[2] * abs_rot[row][2];
        let overlap = half_a[row] + rad_b - proj_t.abs();
        if overlap <= 0.0 {
            return None;
        }
        if overlap < best.overlap {
            best.overlap = overlap;
            best.normal = if proj_t < 0.0 { -axis } else { axis };
            best.kind = 0;
        }
    }

    for col in 0..3 {
        let axis = obb_b.axes[col];
        let proj_t = delta.dot(axis);
        let rad_a =
            half_a[0] * abs_rot[0][col] + half_a[1] * abs_rot[1][col] + half_a[2] * abs_rot[2][col];
        let overlap = rad_a + half_b[col] - proj_t.abs();
        if overlap <= 0.0 {
            return None;
        }
        if overlap < best.overlap {
            best.overlap = overlap;
            best.normal = if proj_t < 0.0 { -axis } else { axis };
            best.kind = 1;
        }
    }

    if !sat_edge_axes(obb_a, obb_b, delta, &mut best) {
        return None;
    }

    let point = match best.kind {
        0 => {
            obb_support_point(obb_b, -best.normal, obb_a.center)
                + best.normal * (0.5 * best.overlap)
        }
        1 => {
            obb_support_point(obb_a, best.normal, obb_b.center) - best.normal * (0.5 * best.overlap)
        }
        _ => {
            let sup_a = obb_support_point(obb_a, best.normal, obb_b.center);
            let sup_b = obb_support_point(obb_b, -best.normal, obb_a.center);
            (sup_a + sup_b) * 0.5
        }
    };

    Some(Contact {
        normal: best.normal,
        point,
        penetration: best.overlap,
    })
}

fn box_plane_support(obb: Obb, normal: Vec3, center_dist: f32, max_pen: f32) -> (Vec3, u32) {
    let mut weighted_offset = Vec3::ZERO;
    let mut total_weight = 0.0f32;
    let mut support_corners = 0u32;
    let deep_cutoff = (max_pen - 0.005).max(0.0);

    for sx in [-1.0f32, 1.0] {
        let ox = obb.axes[0] * (sx * obb.half.x);
        for sy in [-1.0f32, 1.0] {
            let oxy = ox + obb.axes[1] * (sy * obb.half.y);
            for sz in [-1.0f32, 1.0] {
                let corner_offset = oxy + obb.axes[2] * (sz * obb.half.z);
                let corner_pen = -(center_dist + corner_offset.dot(normal));
                if corner_pen > 0.0 {
                    weighted_offset += corner_offset * corner_pen;
                    total_weight += corner_pen;
                    if corner_pen >= deep_cutoff {
                        support_corners += 1;
                    }
                }
            }
        }
    }

    if total_weight > EPSILON_SQ {
        (weighted_offset / total_weight, support_corners)
    } else {
        let sign_x = if obb.axes[0].dot(normal) >= 0.0 {
            -1.0
        } else {
            1.0
        };
        let sign_y = if obb.axes[1].dot(normal) >= 0.0 {
            -1.0
        } else {
            1.0
        };
        let sign_z = if obb.axes[2].dot(normal) >= 0.0 {
            -1.0
        } else {
            1.0
        };
        let fallback = obb.axes[0] * (sign_x * obb.half.x)
            + obb.axes[1] * (sign_y * obb.half.y)
            + obb.axes[2] * (sign_z * obb.half.z);
        (fallback, 1)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn box_min_y(world: &PhysicsWorld, idx: usize) -> f32 {
        let (pos, rot) = world.body_pose(idx).expect("body must exist");
        let quat = Quat::from_xyzw(rot[0], rot[1], rot[2], rot[3]);
        let mat = Mat3::from_quat(quat);
        let ext_y = mat.x_axis.y.abs() * world.hx[idx]
            + mat.y_axis.y.abs() * world.hy[idx]
            + mat.z_axis.y.abs() * world.hz[idx];
        pos[1] - ext_y
    }

    #[derive(Debug, PartialEq, Eq)]
    struct BufferSnapshot {
        px_ptr: *const f32,
        px_cap: usize,
        head_ptr: *const i32,
        head_cap: usize,
        stamp_ptr: *const u32,
        stamp_cap: usize,
        next_ptr: *const i32,
        next_cap: usize,
        entry_ptr: *const u32,
        entry_cap: usize,
    }

    fn buffer_snapshot(world: &PhysicsWorld) -> BufferSnapshot {
        BufferSnapshot {
            px_ptr: world.px.as_ptr(),
            px_cap: world.px.capacity(),
            head_ptr: world.cell_head.as_ptr(),
            head_cap: world.cell_head.capacity(),
            stamp_ptr: world.cell_stamp.as_ptr(),
            stamp_cap: world.cell_stamp.capacity(),
            next_ptr: world.next_entry.as_ptr(),
            next_cap: world.next_entry.capacity(),
            entry_ptr: world.entry_body.as_ptr(),
            entry_cap: world.entry_body.capacity(),
        }
    }

    fn populate_arena_spheres(world: &mut PhysicsWorld, count: u16, radius: f32) {
        let mut added = 0u16;
        'fill: for layer in 0u16..10 {
            for row in 0u16..16 {
                for col in 0u16..16 {
                    if added >= count {
                        break 'fill;
                    }
                    let px = -7.5 + f32::from(col) * 1.0 + f32::from((layer + row) % 3) * 0.07;
                    let py = 0.5 + f32::from(layer) * 0.58;
                    let pz = -7.5 + f32::from(row) * 1.0 - f32::from((layer + col) % 3) * 0.07;
                    let vx = -(f32::from(col) - 7.5) * 0.6;
                    let vz = -(f32::from(row) - 7.5) * 0.6;
                    world
                        .add_body(RigidBodyDesc {
                            position: [px, py, pz],
                            velocity: [vx, -1.0, vz],
                            shape: ColliderShape::Sphere { radius },
                            mass: 1.0,
                            ..RigidBodyDesc::default()
                        })
                        .expect("add sphere");
                    added += 1;
                }
            }
        }
    }

    #[test]
    fn gravity_fall_and_floor_bounce_containment_and_restitution() {
        let floor_y = 0.0f32;
        let restitution = 0.8f32;
        let radius = 0.5f32;
        let drop_height = 4.0f32;

        let mut world = PhysicsWorld::new(PhysicsConfig {
            gravity: [0.0, -9.81, 0.0],
            floor_y: Some(floor_y),
            floor_restitution: restitution,
            floor_friction: 0.4,
            substeps: 4,
            ..PhysicsConfig::default()
        })
        .expect("valid config");

        let sphere_idx = world
            .add_body(RigidBodyDesc {
                position: [0.0, floor_y + radius + drop_height, 0.0],
                shape: ColliderShape::Sphere { radius },
                restitution,
                friction: 0.4,
                linear_damping: 0.0,
                angular_damping: 0.0,
                ..RigidBodyDesc::default()
            })
            .expect("add sphere");

        let tilt = Quat::from_euler(glam::EulerRot::XYZ, 0.45, 0.3, 0.55);
        let box_idx = world
            .add_body(RigidBodyDesc {
                position: [4.0, 3.0, 0.0],
                rotation: [tilt.x, tilt.y, tilt.z, tilt.w],
                shape: ColliderShape::Box {
                    half_extents: [0.5, 0.4, 0.6],
                },
                mass: 2.0,
                restitution: 0.5,
                friction: 0.5,
                linear_damping: 0.01,
                angular_damping: 0.01,
                ..RigidBodyDesc::default()
            })
            .expect("add rotated box");

        let mut hit_floor = false;
        let mut post_bounce_peak = 0.0f32;
        let mut prev_vy = 0.0f32;
        let mut box_spun = false;

        for _ in 0..240 {
            world.step(1.0 / 60.0);
            let (s_pos, _) = world.body_pose(sphere_idx).expect("sphere pose");
            let (s_vel, _) = world.body_velocity(sphere_idx).expect("sphere vel");
            assert!(s_pos[1] - radius >= floor_y - 1e-4);
            assert!(box_min_y(&world, box_idx) >= floor_y - 1e-4);

            let (_, b_ang) = world.body_velocity(box_idx).expect("box vel");
            if Vec3::from_array(b_ang).length() > 0.2 {
                box_spun = true;
            }
            if !hit_floor && prev_vy < -1.0 && s_vel[1] > 0.5 {
                hit_floor = true;
            }
            if hit_floor {
                post_bounce_peak = post_bounce_peak.max(s_pos[1] - radius - floor_y);
            }
            prev_vy = s_vel[1];
        }

        assert!(hit_floor, "sphere never bounced off floor");
        assert!(
            box_spun,
            "rotated box should acquire realistic rolling torque"
        );
        let expected_peak = restitution * restitution * drop_height;
        let rel_err = (post_bounce_peak - expected_peak).abs() / expected_peak;
        assert!(
            rel_err < 0.06,
            "bounce peak {post_bounce_peak:.4} deviated from e^2 * h = {expected_peak:.4}"
        );
    }

    #[test]
    fn elastic_head_on_sphere_collision_conserves_momentum_and_energy() {
        let mut world = PhysicsWorld::new(PhysicsConfig {
            gravity: [0.0, 0.0, 0.0],
            floor_y: None,
            cell_size: 2.0,
            substeps: 4,
            ..PhysicsConfig::default()
        })
        .expect("valid config");

        let mass_a = 1.5f32;
        let mass_b = 3.0f32;
        let init_vel_a = 6.0f32;
        let init_vel_b = -2.0f32;

        let idx_a = world
            .add_body(RigidBodyDesc {
                position: [-1.2, 0.0, 0.0],
                velocity: [init_vel_a, 0.0, 0.0],
                shape: ColliderShape::Sphere { radius: 0.5 },
                mass: mass_a,
                restitution: 1.0,
                friction: 0.0,
                linear_damping: 0.0,
                angular_damping: 0.0,
                ..RigidBodyDesc::default()
            })
            .expect("add body a");

        let idx_b = world
            .add_body(RigidBodyDesc {
                position: [1.2, 0.0, 0.0],
                velocity: [init_vel_b, 0.0, 0.0],
                shape: ColliderShape::Sphere { radius: 0.5 },
                mass: mass_b,
                restitution: 1.0,
                friction: 0.0,
                linear_damping: 0.0,
                angular_damping: 0.0,
                ..RigidBodyDesc::default()
            })
            .expect("add body b");

        let init_momentum = mass_a * init_vel_a + mass_b * init_vel_b;
        let init_energy =
            0.5 * mass_a * init_vel_a * init_vel_a + 0.5 * mass_b * init_vel_b * init_vel_b;

        let mut total_contacts = 0usize;
        for _ in 0..30 {
            total_contacts += world.step(1.0 / 60.0).contacts_resolved;
        }

        assert!(total_contacts >= 1, "head-on spheres must collide");
        let (first_vel, _) = world.body_velocity(idx_a).expect("vel a");
        let (second_vel, _) = world.body_velocity(idx_b).expect("vel b");
        assert!(first_vel[0] < 0.0 && second_vel[0] > 0.0);

        let final_momentum = mass_a * first_vel[0] + mass_b * second_vel[0];
        let final_energy = 0.5 * mass_a * first_vel[0] * first_vel[0]
            + 0.5 * mass_b * second_vel[0] * second_vel[0];
        assert!((final_momentum - init_momentum).abs() < 1e-3);
        assert!((final_energy - init_energy).abs() / init_energy < 1e-3);
    }

    #[test]
    fn arena_2500_colliding_spheres_zero_nan_zero_escapes_zero_allocs() {
        let bounds_min = [-10.0f32, 0.0, -10.0];
        let bounds_max = [10.0f32, 16.0, 10.0];
        let radius = 0.28f32;
        let mut world = PhysicsWorld::with_capacity(
            PhysicsConfig {
                gravity: [0.0, -9.81, 0.0],
                floor_y: Some(0.0),
                floor_restitution: 0.45,
                floor_friction: 0.4,
                bounds_min: Some(bounds_min),
                bounds_max: Some(bounds_max),
                cell_size: 0.8,
                substeps: 2,
            },
            2500,
        )
        .expect("valid world");

        populate_arena_spheres(&mut world, 2500, radius);
        assert_eq!(world.len(), 2500);
        let snap = buffer_snapshot(&world);

        let mut total_contacts = 0usize;
        for _ in 0..24 {
            let stats = world.step(1.0 / 60.0);
            assert_eq!(stats.body_count, 2500);
            assert_eq!(stats.dynamic_count, 2500);
            assert!(stats.total_kinetic_energy.is_finite());
            total_contacts += stats.contacts_resolved;
        }

        assert!(
            total_contacts > 500,
            "expected substantial real contact resolution, got {total_contacts}"
        );
        assert_eq!(
            snap,
            buffer_snapshot(&world),
            "step() must perform zero heap allocations"
        );

        let (pxs, pys, pzs) = world.positions();
        for idx in 0..world.len() {
            assert!(pxs[idx].is_finite() && pys[idx].is_finite() && pzs[idx].is_finite());
            assert!(
                pxs[idx] >= bounds_min[0] + radius - 1e-4
                    && pxs[idx] <= bounds_max[0] - radius + 1e-4
                    && pys[idx] >= bounds_min[1] + radius - 1e-4
                    && pys[idx] <= bounds_max[1] - radius + 1e-4
                    && pzs[idx] >= bounds_min[2] + radius - 1e-4
                    && pzs[idx] <= bounds_max[2] - radius + 1e-4
            );
            let (_, rot) = world.body_pose(idx).expect("pose");
            let q_len = Quat::from_xyzw(rot[0], rot[1], rot[2], rot[3]).length();
            assert!((q_len - 1.0).abs() < 1e-3);
        }
    }

    #[test]
    fn settle_grounds_stacked_spheres_with_minimal_residual_velocity() {
        let mut world = PhysicsWorld::new(PhysicsConfig {
            gravity: [0.0, -9.81, 0.0],
            floor_y: Some(0.0),
            floor_restitution: 0.25,
            floor_friction: 0.7,
            cell_size: 1.5,
            substeps: 3,
            ..PhysicsConfig::default()
        })
        .expect("valid config");

        let radius = 0.5f32;
        for level in 0u16..3 {
            world
                .add_body(RigidBodyDesc {
                    position: [0.0, 1.0 + f32::from(level) * 1.15, 0.0],
                    shape: ColliderShape::Sphere { radius },
                    restitution: 0.2,
                    friction: 0.8,
                    linear_damping: 0.05,
                    angular_damping: 0.08,
                    ..RigidBodyDesc::default()
                })
                .expect("add stacked sphere");
        }

        let stats = world.settle(240, 1.0 / 60.0);
        assert_eq!(stats.body_count, 3);
        assert!(stats.total_kinetic_energy < 0.05);

        let mut ys = Vec::new();
        for idx in 0..3 {
            let (pos, _) = world.body_pose(idx).expect("pose");
            let (vel, _) = world.body_velocity(idx).expect("vel");
            assert!(pos[1] >= radius - 1e-3);
            assert!(
                Vec3::from_array(vel).length() < 0.15,
                "settled sphere {idx} retained velocity {vel:?}"
            );
            ys.push(pos[1]);
        }
        assert!(ys[0] < 0.55);
        assert!(ys[1] > ys[0] + 0.85);
        assert!(ys[2] > ys[1] + 0.85);
    }

    #[test]
    fn static_box_collider_box_box_sat_and_write_models_work() {
        let mut world = PhysicsWorld::new(PhysicsConfig::default()).expect("valid config");

        let pedestal = world
            .add_body(RigidBodyDesc {
                position: [0.0, 1.0, 0.0],
                shape: ColliderShape::Box {
                    half_extents: [3.0, 0.5, 3.0],
                },
                mass: 0.0,
                restitution: 0.2,
                friction: 0.6,
                ..RigidBodyDesc::default()
            })
            .expect("add static pedestal");

        let cube = world
            .add_body(RigidBodyDesc {
                position: [0.0, 3.0, 0.0],
                shape: ColliderShape::Box {
                    half_extents: [0.5, 0.5, 0.5],
                },
                restitution: 0.15,
                friction: 0.7,
                ..RigidBodyDesc::default()
            })
            .expect("add dynamic cube");

        let sphere = world
            .add_body(RigidBodyDesc {
                position: [1.5, 3.0, 0.0],
                shape: ColliderShape::Sphere { radius: 0.4 },
                restitution: 0.2,
                friction: 0.6,
                ..RigidBodyDesc::default()
            })
            .expect("add dynamic sphere");

        world.settle(180, 1.0 / 60.0);

        let (ped_pos, _) = world.body_pose(pedestal).expect("pedestal");
        assert!((ped_pos[1] - 1.0).abs() < 1e-6);

        let (cube_pos, _) = world.body_pose(cube).expect("cube");
        assert!(cube_pos[1] >= 1.95 && cube_pos[1] <= 2.1);

        let (sphere_pos, _) = world.body_pose(sphere).expect("sphere");
        assert!(sphere_pos[1] >= 1.85 && sphere_pos[1] <= 2.0);

        let mut mats = vec![Mat4::IDENTITY; world.len()];
        world.write_models_scaled(&mut mats, true);
        assert!((mats[pedestal].x_axis.length() - 6.0).abs() < 1e-4);
        assert!((mats[pedestal].y_axis.length() - 1.0).abs() < 1e-4);
        assert!((mats[sphere].x_axis.length() - 0.4).abs() < 1e-4);

        let mut raw = vec![0.0f32; world.len() * 16];
        world.write_models_f32(&mut raw, true);
        assert_eq!(&raw[0..16], &mats[0].to_cols_array());
        assert_eq!(&raw[32..48], &mats[2].to_cols_array());
    }

    #[test]
    fn serde_defaults_and_validation_reject_invalid_inputs() {
        let body: RigidBodyDesc = serde_json::from_str(
            r#"{"position":[1.0,2.0,3.0],"shape":{"type":"sphere","radius":0.4}}"#,
        )
        .expect("deserialize rigid body defaults");
        assert!(body.velocity.iter().all(|v| v.abs() < 1e-6));
        assert!(
            (body.rotation[0]).abs() < 1e-6
                && (body.rotation[1]).abs() < 1e-6
                && (body.rotation[2]).abs() < 1e-6
                && (body.rotation[3] - 1.0).abs() < 1e-6
        );
        assert!(body.angular_velocity.iter().all(|v| v.abs() < 1e-6));
        assert!((body.restitution - 0.45).abs() < 1e-6);
        assert!((body.friction - 0.5).abs() < 1e-6);
        assert!((body.linear_damping - 0.02).abs() < 1e-6);
        assert!((body.angular_damping - 0.02).abs() < 1e-6);

        let cfg: PhysicsConfig = serde_json::from_str("{}").expect("default physics config");
        assert!(
            cfg.gravity[0].abs() < 1e-6
                && (cfg.gravity[1] + 9.81).abs() < 1e-5
                && cfg.gravity[2].abs() < 1e-6
        );
        assert_eq!(cfg.floor_y, Some(0.0));
        assert!((cfg.cell_size - 1.0).abs() < 1e-6);
        assert_eq!(cfg.substeps, 2);

        let mut world = PhysicsWorld::new(cfg).expect("valid world");
        assert!(
            world
                .add_body(RigidBodyDesc {
                    shape: ColliderShape::Sphere { radius: 0.0 },
                    ..RigidBodyDesc::default()
                })
                .is_err()
        );
        assert!(
            world
                .add_body(RigidBodyDesc {
                    mass: -1.0,
                    ..RigidBodyDesc::default()
                })
                .is_err()
        );
        assert!(
            world
                .add_body(RigidBodyDesc {
                    position: [f32::NAN, 0.0, 0.0],
                    ..RigidBodyDesc::default()
                })
                .is_err()
        );
        assert!(
            world
                .add_body(RigidBodyDesc {
                    rotation: [0.0, 0.0, 0.0, 0.0],
                    ..RigidBodyDesc::default()
                })
                .is_err()
        );
        assert!(
            PhysicsWorld::new(PhysicsConfig {
                cell_size: -1.0,
                ..PhysicsConfig::default()
            })
            .is_err()
        );
    }

    #[derive(Debug, Clone, Copy)]
    struct BodyKinematics {
        pos: [f32; 3],
        rot: [f32; 4],
        vel: [f32; 3],
        ang: [f32; 3],
    }

    fn build_rollback_test_world() -> PhysicsWorld {
        let cfg = PhysicsConfig {
            gravity: [0.0, -9.81, 0.0],
            floor_y: Some(0.0),
            floor_restitution: 0.5,
            floor_friction: 0.45,
            bounds_min: Some([-6.0, 0.0, -6.0]),
            bounds_max: Some([6.0, 14.0, 6.0]),
            cell_size: 1.0,
            substeps: 3,
        };
        let mut world = PhysicsWorld::with_capacity(cfg, 100).expect("valid world");
        world
            .add_plane(StaticPlane {
                normal: [0.15, 1.0, 0.0],
                offset: -0.25,
                restitution: 0.4,
                friction: 0.5,
            })
            .expect("add ramp plane");

        // 1 static pedestal + 99 dynamic spheres and rotated boxes = 100 bodies.
        world
            .add_body(RigidBodyDesc {
                position: [0.0, 0.5, 0.0],
                shape: ColliderShape::Box {
                    half_extents: [1.6, 0.35, 1.6],
                },
                mass: 0.0,
                restitution: 0.3,
                friction: 0.6,
                ..RigidBodyDesc::default()
            })
            .expect("add static pedestal");

        for i in 1u16..100 {
            let row = (i - 1) / 10;
            let col = (i - 1) % 10;
            let layer = (i - 1) / 25;
            let px = -3.2 + f32::from(col) * 0.68 + f32::from(layer) * 0.11;
            let py = 1.4 + f32::from(layer) * 0.95 + f32::from(row % 3) * 0.25;
            let pz = -3.0 + f32::from(row) * 0.65 - f32::from(layer) * 0.09;
            let shape = if i % 3 == 0 {
                ColliderShape::Box {
                    half_extents: [0.24, 0.2, 0.26],
                }
            } else {
                ColliderShape::Sphere { radius: 0.26 }
            };
            let q = Quat::from_euler(
                glam::EulerRot::XYZ,
                f32::from(i) * 0.13,
                f32::from(i) * 0.21,
                f32::from(i) * 0.07,
            );
            world
                .add_body(RigidBodyDesc {
                    position: [px, py, pz],
                    velocity: [-px * 0.55, -0.8, -pz * 0.55],
                    rotation: [q.x, q.y, q.z, q.w],
                    angular_velocity: [0.3, -0.4, 0.2],
                    shape,
                    mass: 1.0 + f32::from(i % 4) * 0.5,
                    restitution: 0.45,
                    friction: 0.5,
                    ..RigidBodyDesc::default()
                })
                .expect("add dynamic body");
        }
        world
    }

    fn capture_body_kinematics(world: &PhysicsWorld) -> Vec<BodyKinematics> {
        (0..world.len())
            .map(|idx| {
                let (pos, rot) = world.body_pose(idx).expect("pose");
                let (vel, ang) = world.body_velocity(idx).expect("vel");
                BodyKinematics { pos, rot, vel, ang }
            })
            .collect()
    }

    fn apply_rollback_test_inputs(world: &mut PhysicsWorld, frame: usize) {
        if frame == 12 {
            world.apply_impulse(1, [4.5, 6.0, -2.5]).expect("f12");
            world.apply_impulse(3, [-3.0, 5.0, 2.0]).expect("f12b");
        } else if frame == 18 {
            world.apply_impulse(10, [0.0, 8.0, 3.5]).expect("f18");
        } else if frame == 25 {
            world.apply_impulse(42, [-5.0, 4.0, -4.0]).expect("f25");
        }
    }

    #[test]
    fn rollback_snapshot_100_colliding_bodies_is_bit_exact() {
        let mut world = build_rollback_test_world();
        assert_eq!(world.len(), 100);

        let dt = 1.0 / 60.0;
        let mut total_contacts = 0usize;
        let mut snap_frame_10 = Vec::new();
        let mut hash_frame_10 = 0u64;
        for frame in 0..30 {
            if frame == 10 {
                snap_frame_10 = world.snapshot_bytes();
                hash_frame_10 = world.state_hash();
                assert_eq!(world.tick(), 10);
                assert_eq!(&snap_frame_10[0..4], b"KMP1");
            }
            apply_rollback_test_inputs(&mut world, frame);
            total_contacts += world.step(dt).contacts_resolved;
        }
        assert_eq!(world.tick(), 30);
        assert!(
            total_contacts > 40,
            "expected real rigid-body contacts across 100 bodies, got {total_contacts}"
        );

        let ref_hash_30 = world.state_hash();
        let ref_state_30 = capture_body_kinematics(&world);

        // Rollback in-place with zero buffer reallocation and replay frames 10..30.
        let buf_before = buffer_snapshot(&world);
        world
            .restore_snapshot(&snap_frame_10)
            .expect("restore snapshot at frame 10");
        assert_eq!(
            buf_before,
            buffer_snapshot(&world),
            "in-place rollback restore must reuse pre-allocated SoA buffers"
        );
        assert_eq!(world.tick(), 10);
        assert_eq!(world.state_hash(), hash_frame_10);

        for frame in 10..30 {
            apply_rollback_test_inputs(&mut world, frame);
            world.step(dt);
        }

        assert_eq!(world.tick(), 30);
        assert_eq!(world.state_hash(), ref_hash_30);
        let replayed = capture_body_kinematics(&world);
        for (got, expected) in replayed.iter().zip(ref_state_30.iter()) {
            assert_eq!(got.pos.map(f32::to_bits), expected.pos.map(f32::to_bits));
            assert_eq!(got.rot.map(f32::to_bits), expected.rot.map(f32::to_bits));
            assert_eq!(got.vel.map(f32::to_bits), expected.vel.map(f32::to_bits));
            assert_eq!(got.ang.map(f32::to_bits), expected.ang.map(f32::to_bits));
            for axis in 0..3 {
                assert!((got.pos[axis] - expected.pos[axis]).abs() <= 0.0);
                assert!((got.vel[axis] - expected.vel[axis]).abs() <= 0.0);
            }
        }

        // Also restore into a brand-new peer world and prove identical convergence.
        let mut peer = PhysicsWorld::new(PhysicsConfig::default()).expect("fresh peer");
        peer.restore_snapshot(&snap_frame_10).expect("peer restore");
        assert_eq!(peer.state_hash(), hash_frame_10);
        for frame in 10..30 {
            apply_rollback_test_inputs(&mut peer, frame);
            peer.step(dt);
        }
        assert_eq!(peer.state_hash(), ref_hash_30);
    }

    #[test]
    fn state_hash_normalizes_negative_zero_and_detects_desync() {
        let mut world_pos = PhysicsWorld::new(PhysicsConfig::default()).expect("world_pos");
        let mut world_neg = PhysicsWorld::new(PhysicsConfig::default()).expect("world_neg");
        world_pos
            .add_body(RigidBodyDesc {
                position: [0.0, 1.0, 0.0],
                velocity: [0.0, 0.0, 0.0],
                ..RigidBodyDesc::default()
            })
            .expect("add pos body");
        world_neg
            .add_body(RigidBodyDesc {
                position: [-0.0, 1.0, -0.0],
                velocity: [-0.0, -0.0, -0.0],
                ..RigidBodyDesc::default()
            })
            .expect("add neg body");

        assert_eq!(world_pos.state_hash(), world_neg.state_hash());
        let before = world_pos.state_hash();
        world_pos
            .apply_impulse(0, [1e-4, 0.0, 0.0])
            .expect("apply tiny impulse");
        assert_ne!(world_pos.state_hash(), before);
    }

    #[test]
    fn apply_impulse_wakes_sleeping_body_and_validates_inputs() {
        let mut world = PhysicsWorld::new(PhysicsConfig::default()).expect("valid world");
        let static_id = world
            .add_body(RigidBodyDesc {
                position: [0.0, 0.5, 0.0],
                mass: 0.0,
                ..RigidBodyDesc::default()
            })
            .expect("add static");
        let dyn_id = world
            .add_body(RigidBodyDesc {
                position: [2.0, 0.5, 0.0],
                mass: 2.0,
                ..RigidBodyDesc::default()
            })
            .expect("add dynamic");

        world.settle(120, 1.0 / 60.0);
        assert_eq!(world.stats().sleeping_count, 1);

        world
            .apply_impulse(static_id, [10.0, 5.0, 0.0])
            .expect("static ignores impulse");
        let (static_vel, _) = world.body_velocity(static_id).expect("static vel");
        assert_eq!(static_vel.map(f32::to_bits), [0.0f32; 3].map(f32::to_bits));

        world
            .apply_impulse(dyn_id, [4.0, 6.0, -2.0])
            .expect("dynamic receives impulse");
        assert_eq!(world.stats().sleeping_count, 0);
        let (dyn_vel, _) = world.body_velocity(dyn_id).expect("dyn vel");
        assert!((dyn_vel[0] - 2.0).abs() < 1e-6);
        assert!((dyn_vel[1] - 3.0).abs() < 1e-6);
        assert!((dyn_vel[2] + 1.0).abs() < 1e-6);

        assert!(world.apply_impulse(99, [1.0, 0.0, 0.0]).is_err());
        assert!(world.apply_impulse(dyn_id, [f32::NAN, 0.0, 0.0]).is_err());
        assert!(
            world
                .apply_impulse(dyn_id, [0.0, f32::INFINITY, 0.0])
                .is_err()
        );
    }

    #[test]
    fn restore_snapshot_rejects_corrupt_blobs_atomically() {
        let mut world = PhysicsWorld::new(PhysicsConfig::default()).expect("valid world");
        world
            .add_body(RigidBodyDesc {
                position: [1.0, 2.0, 3.0],
                velocity: [0.5, -0.2, 0.1],
                ..RigidBodyDesc::default()
            })
            .expect("add body");
        world.step(1.0 / 60.0);
        let good = world.snapshot_bytes();
        let orig_hash = world.state_hash();
        let orig_tick = world.tick();

        let mut bad_magic = good.clone();
        bad_magic[0] = b'X';
        assert!(world.restore_snapshot(&bad_magic).is_err());

        let mut bad_version = good.clone();
        bad_version[4..8].copy_from_slice(&99u32.to_le_bytes());
        assert!(world.restore_snapshot(&bad_version).is_err());

        let truncated = &good[..good.len() - 4];
        assert!(world.restore_snapshot(truncated).is_err());

        let mut trailing = good.clone();
        trailing.push(0);
        assert!(world.restore_snapshot(&trailing).is_err());

        let mut nan_body = good.clone();
        nan_body[SNAPSHOT_HEADER_BYTES..SNAPSHOT_HEADER_BYTES + 4]
            .copy_from_slice(&f32::NAN.to_bits().to_le_bytes());
        assert!(world.restore_snapshot(&nan_body).is_err());

        assert_eq!(world.len(), 1);
        assert_eq!(world.tick(), orig_tick);
        assert_eq!(world.state_hash(), orig_hash);
    }
}
