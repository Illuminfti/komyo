//! Zero-asset pure-Rust procedural PBR texture synthesizer.
//!
//! Generates seamless, tileable `RGBA8` albedo, tangent-space `Sobel` normal, and
//! `glTF` metallic-roughness (`R = AO`, `G = roughness`, `B = metallic`) texture
//! sets with zero external assets and zero GPU or browser dependencies.
#![forbid(unsafe_code)]

use std::f32::consts::{PI, TAU};

use glam::Vec3;
use serde::{Deserialize, Serialize};

use crate::Texture;

/// Minimum generated texture edge length in pixels.
const MIN_TEXTURE_SIZE: u32 = 32;
/// Maximum generated texture edge length in pixels.
const MAX_TEXTURE_SIZE: u32 = 512;
/// Ratio of vertical to horizontal row pitch in a regular hexagon (`sqrt(3) / 2`).
const HEX_ROW_SCALE: f32 = 0.866_025_4;

/// Built-in procedural PBR material preset.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ProceduralTexture {
    #[serde(alias = "Checker")]
    Checker,
    #[serde(alias = "Brick")]
    Brick,
    #[serde(alias = "Wood")]
    Wood,
    #[serde(alias = "Marble")]
    Marble,
    #[serde(alias = "BrushedMetal", alias = "brushed-metal", alias = "metal")]
    BrushedMetal,
    #[serde(alias = "CarbonFiber", alias = "carbon-fiber", alias = "carbon")]
    CarbonFiber,
    #[serde(alias = "HexGrid", alias = "hex-grid", alias = "hex")]
    HexGrid,
    #[serde(alias = "Concrete")]
    Concrete,
}

impl ProceduralTexture {
    /// All built-in procedural PBR texture presets in canonical order.
    pub const ALL: [Self; 8] = [
        Self::Checker,
        Self::Brick,
        Self::Wood,
        Self::Marble,
        Self::BrushedMetal,
        Self::CarbonFiber,
        Self::HexGrid,
        Self::Concrete,
    ];

    /// Parse a procedural texture preset name case-insensitively.
    #[must_use]
    pub fn from_name(name: &str) -> Option<Self> {
        let normalized = name.trim().to_ascii_lowercase().replace(['-', ' '], "_");
        match normalized.as_str() {
            "checker" | "checkerboard" => Some(Self::Checker),
            "brick" | "bricks" | "masonry" => Some(Self::Brick),
            "wood" | "timber" | "oak" | "walnut" => Some(Self::Wood),
            "marble" | "stone" => Some(Self::Marble),
            "brushed_metal" | "brushedmetal" | "metal" | "steel" | "titanium" => {
                Some(Self::BrushedMetal)
            }
            "carbon_fiber" | "carbonfiber" | "carbon" => Some(Self::CarbonFiber),
            "hex_grid" | "hexgrid" | "hex" | "hexagon" => Some(Self::HexGrid),
            "concrete" | "cement" => Some(Self::Concrete),
            _ => None,
        }
    }

    /// Return the canonical `snake_case` name for this procedural texture preset.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Checker => "checker",
            Self::Brick => "brick",
            Self::Wood => "wood",
            Self::Marble => "marble",
            Self::BrushedMetal => "brushed_metal",
            Self::CarbonFiber => "carbon_fiber",
            Self::HexGrid => "hex_grid",
            Self::Concrete => "concrete",
        }
    }
}

/// Complete PBR texture triple synthesized for one procedural material.
///
/// - `albedo`: `sRGB`-ready `RGBA8` base color (`A = 255`).
/// - `normal`: tangent-space normal encoded in `[0..=255]` (`A = 255`).
/// - `mr`: `glTF` metallic-roughness (`R = AO`, `G = roughness`, `B = metallic`, `A = 255`).
#[derive(Clone, Debug)]
pub struct PbrTextureSet {
    pub albedo: Texture,
    pub normal: Texture,
    pub mr: Texture,
}

#[derive(Clone, Copy)]
struct TexSample {
    albedo: [f32; 3],
    height: f32,
    roughness: f32,
    metallic: f32,
    ao: f32,
}

#[inline]
#[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
fn unit_to_u8(value: f32) -> u8 {
    (value.clamp(0.0, 1.0) * 255.0).round() as u8
}

#[inline]
#[allow(clippy::cast_precision_loss)]
fn u32_to_f32(value: u32) -> f32 {
    value as f32
}

#[inline]
#[allow(clippy::cast_precision_loss)]
fn i32_to_f32(value: i32) -> f32 {
    value as f32
}

#[inline]
#[allow(clippy::cast_precision_loss)]
fn usize_to_f32(value: usize) -> f32 {
    value as f32
}

#[inline]
#[allow(clippy::cast_possible_truncation)]
fn f32_to_i32_floor(value: f32) -> i32 {
    value.floor() as i32
}

#[inline]
fn rem_euclid_u32(value: i32, period: i32) -> u32 {
    u32::try_from(value.rem_euclid(period)).unwrap_or(0)
}

#[inline]
fn hash_u32(mut x: u32) -> u32 {
    x ^= x >> 16;
    x = x.wrapping_mul(0x7feb_352d);
    x ^= x >> 15;
    x = x.wrapping_mul(0x846c_a68b);
    x ^= x >> 16;
    x
}

#[inline]
fn hash_to_unit(h: u32) -> f32 {
    u32_to_f32(h >> 8) * (1.0 / 16_777_216.0)
}

#[inline]
fn lerp(a: f32, b: f32, t: f32) -> f32 {
    a + (b - a) * t
}

#[inline]
fn lerp_rgb(a: [f32; 3], b: [f32; 3], t: f32) -> [f32; 3] {
    [
        lerp(a[0], b[0], t),
        lerp(a[1], b[1], t),
        lerp(a[2], b[2], t),
    ]
}

#[inline]
fn smoothstep(edge0: f32, edge1: f32, x: f32) -> f32 {
    let denom = edge1 - edge0;
    if denom.abs() <= 1e-8 {
        return if x >= edge1 { 1.0 } else { 0.0 };
    }
    let t = ((x - edge0) / denom).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

#[inline]
fn quintic(t: f32) -> f32 {
    t * t * t * (t * (t * 6.0 - 15.0) + 10.0)
}

#[inline]
fn lattice_rand(ix: i32, iy: i32, px: i32, py: i32, seed: u32) -> f32 {
    let wx = rem_euclid_u32(ix, px);
    let wy = rem_euclid_u32(iy, py);
    let mixed = wx.wrapping_mul(0x9e37_79b1) ^ wy.wrapping_mul(0x85eb_ca77) ^ seed;
    hash_to_unit(hash_u32(mixed))
}

fn periodic_value_noise(u: f32, v: f32, px: i32, py: i32, seed: u32) -> f32 {
    let sx = u * i32_to_f32(px);
    let sy = v * i32_to_f32(py);
    let ix = f32_to_i32_floor(sx);
    let iy = f32_to_i32_floor(sy);
    let fx = quintic(sx - i32_to_f32(ix));
    let fy = quintic(sy - i32_to_f32(iy));

    let v00 = lattice_rand(ix, iy, px, py, seed);
    let v10 = lattice_rand(ix + 1, iy, px, py, seed);
    let v01 = lattice_rand(ix, iy + 1, px, py, seed);
    let v11 = lattice_rand(ix + 1, iy + 1, px, py, seed);
    lerp(lerp(v00, v10, fx), lerp(v01, v11, fx), fy)
}

fn periodic_fbm(u: f32, v: f32, period_u: i32, period_v: i32, octaves: u32, seed: u32) -> f32 {
    let mut sum = 0.0_f32;
    let mut norm = 0.0_f32;
    let mut amp = 0.5_f32;
    let mut px = period_u;
    let mut py = period_v;
    for oct in 0..octaves {
        let oct_seed = seed.wrapping_add(oct.wrapping_mul(0x9e37_79b9));
        sum += amp * periodic_value_noise(u, v, px, py, oct_seed);
        norm += amp;
        amp *= 0.5;
        px = px.saturating_mul(2);
        py = py.saturating_mul(2);
    }
    if norm > 0.0 { sum / norm } else { 0.5 }
}

fn periodic_worley_d1(u: f32, v: f32, cells: i32, seed: u32) -> f32 {
    let cells_f = i32_to_f32(cells);
    let sx = u * cells_f;
    let sy = v * cells_f;
    let base_x = f32_to_i32_floor(sx);
    let base_y = f32_to_i32_floor(sy);
    let fx = sx - i32_to_f32(base_x);
    let fy = sy - i32_to_f32(base_y);

    let mut min_sq = f32::INFINITY;
    for dy in -1..=1 {
        for dx in -1..=1 {
            let wx = rem_euclid_u32(base_x + dx, cells);
            let wy = rem_euclid_u32(base_y + dy, cells);
            let cell_h =
                hash_u32(wx.wrapping_mul(0x27d4_eb2d) ^ wy.wrapping_mul(0x1656_67b1) ^ seed);
            let jx = 0.1 + 0.8 * hash_to_unit(cell_h);
            let jy = 0.1 + 0.8 * hash_to_unit(hash_u32(cell_h ^ 0x517c_c1b7));
            let ddx = i32_to_f32(dx) + jx - fx;
            let ddy = i32_to_f32(dy) + jy - fy;
            let dsq = ddx * ddx + ddy * ddy;
            if dsq < min_sq {
                min_sq = dsq;
            }
        }
    }
    min_sq.sqrt()
}

fn sample_checker(u: f32, v: f32, seed: u32) -> TexSample {
    const TILES: f32 = 8.0;
    let gx = u * TILES;
    let gy = v * TILES;
    let cx = f32_to_i32_floor(gx);
    let cy = f32_to_i32_floor(gy);
    let fx = gx - i32_to_f32(cx);
    let fy = gy - i32_to_f32(cy);

    let edge = fx.min(1.0 - fx).min(fy.min(1.0 - fy));
    let tile_mask = smoothstep(0.025, 0.065, edge);
    let grain = periodic_fbm(u, v, 16, 16, 3, seed) - 0.5;

    let is_light = ((cx + cy) & 1) == 0;
    let tile_col = if is_light {
        [
            0.88 + grain * 0.05,
            0.87 + grain * 0.05,
            0.84 + grain * 0.04,
        ]
    } else {
        [
            0.14 + grain * 0.04,
            0.16 + grain * 0.04,
            0.20 + grain * 0.05,
        ]
    };
    let grout_col = [
        0.42 + grain * 0.06,
        0.41 + grain * 0.06,
        0.39 + grain * 0.05,
    ];

    TexSample {
        albedo: lerp_rgb(grout_col, tile_col, tile_mask),
        height: lerp(0.22, 0.86 + grain * 0.05, tile_mask),
        roughness: lerp(0.80, if is_light { 0.26 } else { 0.32 }, tile_mask),
        metallic: 0.0,
        ao: lerp(0.68, 1.0, tile_mask),
    }
}

fn sample_brick(u: f32, v: f32, seed: u32) -> TexSample {
    const COLS: i32 = 4;
    const ROWS: i32 = 8;
    let gy = v * i32_to_f32(ROWS);
    let row = f32_to_i32_floor(gy);
    let fy = gy - i32_to_f32(row);

    let stagger = if (row & 1) != 0 { 0.5 } else { 0.0 };
    let gx = u * i32_to_f32(COLS) + stagger;
    let col = f32_to_i32_floor(gx);
    let fx = gx - i32_to_f32(col);

    let b_col = rem_euclid_u32(col, COLS);
    let b_row = rem_euclid_u32(row, ROWS);
    let brick_h =
        hash_u32(b_col.wrapping_mul(0x9e37_79b1) ^ b_row.wrapping_mul(0x85eb_ca77) ^ seed);
    let tint = hash_to_unit(brick_h);
    let shade = hash_to_unit(hash_u32(brick_h ^ 0x6c8e_9cf5));

    let chip = (periodic_fbm(u, v, 16, 16, 3, seed.wrapping_add(13)) - 0.5) * 0.025;
    let edge_x = fx.min(1.0 - fx) + chip;
    let edge_y = fy.min(1.0 - fy) + chip * 1.4;
    let brick_mask = smoothstep(0.032, 0.068, edge_x) * smoothstep(0.064, 0.118, edge_y);

    let clay_fine = periodic_fbm(u, v, 16, 32, 4, seed.wrapping_add(29));
    let mortar_sand = periodic_fbm(u, v, 32, 32, 3, seed.wrapping_add(67));

    let warm_red = [0.64, 0.24, 0.16];
    let kiln_dark = [0.43, 0.18, 0.14];
    let base_brick = lerp_rgb(kiln_dark, warm_red, tint);
    let mod_scale = 0.80 + 0.34 * clay_fine + (shade - 0.5) * 0.14;
    let brick_col = [
        base_brick[0] * mod_scale,
        base_brick[1] * mod_scale,
        base_brick[2] * mod_scale,
    ];
    let mortar_col = [
        0.58 + 0.16 * mortar_sand,
        0.56 + 0.15 * mortar_sand,
        0.51 + 0.14 * mortar_sand,
    ];

    TexSample {
        albedo: lerp_rgb(mortar_col, brick_col, brick_mask),
        height: lerp(
            0.14 + 0.10 * mortar_sand,
            0.68 + 0.24 * clay_fine,
            brick_mask,
        ),
        roughness: lerp(0.95, 0.72 + 0.18 * (1.0 - clay_fine), brick_mask),
        metallic: 0.0,
        ao: lerp(0.60, 0.90 + 0.10 * clay_fine, brick_mask),
    }
}

fn sample_wood(u: f32, v: f32, seed: u32) -> TexSample {
    let warp_lo = periodic_fbm(u, v, 3, 2, 3, seed);
    let warp_hi = periodic_fbm(u, v, 6, 4, 3, seed.wrapping_add(17));
    let phase = (u * 9.0 + 0.55 * warp_lo + 0.18 * warp_hi) * TAU;
    let ring = (0.5 + 0.5 * phase.sin()).powf(1.7);

    let fiber = periodic_fbm(u, v, 48, 6, 3, seed.wrapping_add(53));
    let pore = smoothstep(
        0.68,
        0.92,
        periodic_value_noise(u, v, 64, 8, seed.wrapping_add(97)),
    );

    let latewood = [0.22, 0.13, 0.07];
    let earlywood = [0.58, 0.38, 0.20];
    let mut albedo = lerp_rgb(latewood, earlywood, ring);
    let fiber_mod = 0.86 + 0.24 * fiber - 0.16 * pore;
    albedo[0] *= fiber_mod;
    albedo[1] *= fiber_mod;
    albedo[2] *= fiber_mod;

    let height = 0.42 + 0.30 * ring + 0.14 * fiber - 0.20 * pore;
    TexSample {
        albedo,
        height,
        roughness: 0.34 + 0.20 * (1.0 - ring) + 0.18 * pore,
        metallic: 0.0,
        ao: 0.82 + 0.18 * ring - 0.14 * pore,
    }
}

fn sample_marble(u: f32, v: f32, seed: u32) -> TexSample {
    let warp_a = periodic_fbm(u, v, 4, 4, 4, seed);
    let warp_b = periodic_fbm(u, v, 8, 8, 3, seed.wrapping_add(31));
    let warp = 1.65 * warp_a + 0.65 * warp_b;

    let primary_wave = ((u * 2.0 + v * 2.0) * TAU + warp * 4.4).sin().abs();
    let vein_primary = (1.0 - primary_wave).powf(5.0);

    let secondary_wave = ((u * 4.0 - v * 2.0) * TAU + warp * 6.8).sin().abs();
    let vein_secondary = (1.0 - secondary_wave).powf(8.0);

    let cloud = periodic_fbm(u, v, 6, 6, 4, seed.wrapping_add(89));
    let stone_ivory = [0.93, 0.92, 0.90];
    let stone_dove = [0.76, 0.78, 0.81];
    let vein_charcoal = [0.25, 0.27, 0.32];
    let vein_gold = [0.65, 0.54, 0.37];

    let mut albedo = lerp_rgb(stone_dove, stone_ivory, cloud);
    albedo = lerp_rgb(albedo, vein_charcoal, (vein_primary * 0.88).clamp(0.0, 1.0));
    albedo = lerp_rgb(albedo, vein_gold, (vein_secondary * 0.65).clamp(0.0, 1.0));

    let fissure = (vein_primary * 0.75 + vein_secondary * 0.45).clamp(0.0, 1.0);
    TexSample {
        albedo,
        height: 0.68 + 0.08 * cloud - 0.22 * fissure,
        roughness: 0.12 + 0.10 * (1.0 - cloud) + 0.24 * fissure,
        metallic: 0.0,
        ao: 1.0 - 0.22 * fissure,
    }
}

fn sample_brushed_metal(u: f32, v: f32, seed: u32) -> TexSample {
    let streaks_fine = periodic_fbm(u, v, 4, 64, 3, seed);
    let streaks_micro = periodic_value_noise(u, v, 8, 128, seed.wrapping_add(19));
    let mill_sheen = periodic_fbm(u, v, 4, 8, 3, seed.wrapping_add(71));

    let groove = 0.58 * streaks_fine + 0.27 * streaks_micro + 0.15 * mill_sheen;
    let tint = 0.68 + 0.54 * groove;
    let albedo = [0.68 * tint, 0.71 * tint, 0.75 * tint];

    TexSample {
        albedo,
        height: 0.24 + 0.62 * groove,
        roughness: 0.20 + 0.24 * (1.0 - groove),
        metallic: 0.90 + 0.08 * mill_sheen,
        ao: 0.84 + 0.16 * groove,
    }
}

fn sample_carbon_fiber(u: f32, v: f32, seed: u32) -> TexSample {
    const CELLS: i32 = 12;
    let gx = u * i32_to_f32(CELLS);
    let gy = v * i32_to_f32(CELLS);
    let cx = f32_to_i32_floor(gx);
    let cy = f32_to_i32_floor(gy);
    let lx = gx - i32_to_f32(cx);
    let ly = gy - i32_to_f32(cy);

    let twill = (cx + cy).rem_euclid(4);
    let is_warp = twill < 2;
    let (along_2, across) = if is_warp {
        ((i32_to_f32(twill) + lx) * 0.5, ly)
    } else {
        ((i32_to_f32(twill - 2) + ly) * 0.5, lx)
    };

    let arch_along = (PI * along_2).sin().max(0.0).powf(0.55);
    let arch_across = (PI * across).sin().max(0.0).powf(0.65);
    let crown = arch_along * arch_across;
    let filaments = 0.5 + 0.5 * (across * 7.0 * TAU).sin();
    let micro_var = periodic_value_noise(u, v, 24, 24, seed) - 0.5;

    let resin_col = [0.025, 0.028, 0.034];
    let tow_base = if is_warp {
        [0.22, 0.23, 0.26]
    } else {
        [0.095, 0.105, 0.122]
    };
    let tow_lit = [
        tow_base[0] * (0.76 + 0.36 * filaments + 0.08 * micro_var),
        tow_base[1] * (0.76 + 0.36 * filaments + 0.08 * micro_var),
        tow_base[2] * (0.78 + 0.36 * filaments + 0.08 * micro_var),
    ];

    TexSample {
        albedo: lerp_rgb(resin_col, tow_lit, crown),
        height: 0.12 + 0.78 * crown + 0.06 * crown * filaments,
        roughness: lerp(0.16, 0.24 + 0.14 * (1.0 - filaments), crown),
        metallic: lerp(0.10, if is_warp { 0.42 } else { 0.28 }, crown),
        ao: lerp(0.54, 1.0, crown),
    }
}

fn sample_hex_grid(u: f32, v: f32, seed: u32) -> TexSample {
    const HEX_COLS: i32 = 7;
    const HEX_ROWS: i32 = 8;
    let cols_f = i32_to_f32(HEX_COLS);
    let rows_f = i32_to_f32(HEX_ROWS);
    let gx = u * cols_f;
    let gy = v * rows_f;
    let base_col = f32_to_i32_floor(gx);
    let base_row = f32_to_i32_floor(gy);

    let mut d1 = f32::INFINITY;
    let mut d2 = f32::INFINITY;
    let mut best_col = 0_u32;
    let mut best_row = 0_u32;

    for dr in -1..=1 {
        let row = base_row + dr;
        let rw = row.rem_euclid(HEX_ROWS);
        let row_shift = if (rw & 1) != 0 { 0.5 } else { 0.0 };
        let cy = i32_to_f32(rw) + 0.5;
        let mut dy = gy - cy;
        if dy > rows_f * 0.5 {
            dy -= rows_f;
        } else if dy < -rows_f * 0.5 {
            dy += rows_f;
        }
        let sy = dy * HEX_ROW_SCALE;

        for dc in -2..=1 {
            let cw = (base_col + dc).rem_euclid(HEX_COLS);
            let cx = i32_to_f32(cw) + row_shift;
            let mut dx = gx - cx;
            if dx > cols_f * 0.5 {
                dx -= cols_f;
            } else if dx < -cols_f * 0.5 {
                dx += cols_f;
            }
            let dist = (dx * dx + sy * sy).sqrt();
            if dist < d1 {
                d2 = d1;
                d1 = dist;
                best_col = rem_euclid_u32(cw, HEX_COLS);
                best_row = rem_euclid_u32(rw, HEX_ROWS);
            } else if dist < d2 {
                d2 = dist;
            }
        }
    }

    let edge = (d2 - d1).max(0.0);
    let plate = smoothstep(0.045, 0.135, edge);
    let rim = smoothstep(0.03, 0.075, edge) * (1.0 - smoothstep(0.09, 0.15, edge));

    let hex_h =
        hash_u32(best_col.wrapping_mul(0x9e37_79b1) ^ best_row.wrapping_mul(0x85eb_ca77) ^ seed);
    let hex_var = hash_to_unit(hex_h);
    let micro = periodic_fbm(u, v, 24, 24, 3, seed.wrapping_add(41));

    let seam_col = [0.045, 0.070, 0.095];
    let plate_col = [
        0.16 + 0.08 * hex_var + 0.05 * micro,
        0.21 + 0.08 * hex_var + 0.05 * micro,
        0.27 + 0.09 * hex_var + 0.06 * micro,
    ];
    let accent_col = [0.24, 0.48, 0.58];
    let mut albedo = lerp_rgb(seam_col, plate_col, plate);
    albedo = lerp_rgb(albedo, accent_col, rim * 0.45);

    TexSample {
        albedo,
        height: lerp(0.12, 0.78 + 0.10 * hex_var + 0.04 * micro, plate),
        roughness: lerp(0.84, 0.25 + 0.14 * (1.0 - hex_var), plate),
        metallic: lerp(0.08, 0.78, plate),
        ao: lerp(0.55, 0.96, plate),
    }
}

fn sample_concrete(u: f32, v: f32, seed: u32) -> TexSample {
    let base_noise = periodic_fbm(u, v, 4, 4, 4, seed);
    let fine_grain = periodic_fbm(u, v, 32, 32, 3, seed.wrapping_add(37));
    let mottle = periodic_fbm(u, v, 8, 8, 3, seed.wrapping_add(73));
    let pit_d = periodic_worley_d1(u, v, 12, seed.wrapping_add(113));
    let pit = 1.0 - smoothstep(0.06, 0.17, pit_d);

    let tone = (0.38 + 0.24 * base_noise + 0.10 * fine_grain - 0.07 * mottle - 0.18 * pit)
        .clamp(0.14, 0.76);
    let albedo = [tone * 1.02, tone * 1.00, tone * 0.96];
    let height = (0.44 + 0.24 * base_noise + 0.14 * fine_grain - 0.36 * pit).clamp(0.04, 0.96);

    TexSample {
        albedo,
        height,
        roughness: (0.78 + 0.16 * (1.0 - base_noise) + 0.06 * pit).clamp(0.70, 0.98),
        metallic: 0.0,
        ao: (0.86 + 0.14 * base_noise - 0.32 * pit).clamp(0.45, 1.0),
    }
}

#[inline]
const fn normal_strength(kind: ProceduralTexture) -> f32 {
    match kind {
        ProceduralTexture::Checker => 2.2,
        ProceduralTexture::Brick => 4.0,
        ProceduralTexture::Wood => 1.8,
        ProceduralTexture::Marble => 1.2,
        ProceduralTexture::BrushedMetal => 1.6,
        ProceduralTexture::CarbonFiber => 3.4,
        ProceduralTexture::HexGrid => 4.2,
        ProceduralTexture::Concrete => 3.0,
    }
}

fn sample_material(kind: ProceduralTexture, u: f32, v: f32, seed: u32) -> TexSample {
    match kind {
        ProceduralTexture::Checker => sample_checker(u, v, seed),
        ProceduralTexture::Brick => sample_brick(u, v, seed),
        ProceduralTexture::Wood => sample_wood(u, v, seed),
        ProceduralTexture::Marble => sample_marble(u, v, seed),
        ProceduralTexture::BrushedMetal => sample_brushed_metal(u, v, seed),
        ProceduralTexture::CarbonFiber => sample_carbon_fiber(u, v, seed),
        ProceduralTexture::HexGrid => sample_hex_grid(u, v, seed),
        ProceduralTexture::Concrete => sample_concrete(u, v, seed),
    }
}

fn build_sobel_normal_map(heights: &[f32], dim: usize, strength: f32) -> Vec<u8> {
    let mut normal_rgba = vec![0_u8; dim * dim * 4];
    let scale = strength * (usize_to_f32(dim) / 256.0) * 0.125;

    for py in 0..dim {
        let ym = if py == 0 { dim - 1 } else { py - 1 };
        let yp = if py + 1 == dim { 0 } else { py + 1 };
        let row_prev = ym * dim;
        let row_curr = py * dim;
        let row_next = yp * dim;

        for px in 0..dim {
            let xm = if px == 0 { dim - 1 } else { px - 1 };
            let xp = if px + 1 == dim { 0 } else { px + 1 };

            let tl = heights[row_prev + xm];
            let tc = heights[row_prev + px];
            let tr = heights[row_prev + xp];
            let ml = heights[row_curr + xm];
            let mr = heights[row_curr + xp];
            let bl = heights[row_next + xm];
            let bc = heights[row_next + px];
            let br = heights[row_next + xp];

            let gx = ((tr + 2.0 * mr + br) - (tl + 2.0 * ml + bl)) * scale;
            let gy = ((bl + 2.0 * bc + br) - (tl + 2.0 * tc + tr)) * scale;
            let norm = Vec3::new(-gx, -gy, 1.0).normalize();

            let off = (row_curr + px) * 4;
            normal_rgba[off] = unit_to_u8(norm.x * 0.5 + 0.5);
            normal_rgba[off + 1] = unit_to_u8(norm.y * 0.5 + 0.5);
            normal_rgba[off + 2] = unit_to_u8(norm.z * 0.5 + 0.5);
            normal_rgba[off + 3] = 255;
        }
    }

    normal_rgba
}

/// Synthesize a seamless, tileable PBR texture set (`albedo`, tangent-space `normal`,
/// and `glTF` `mr`) for `kind`.
///
/// `size` is clamped to `32..=512` (256 is the recommended default). Output is 100%
/// deterministic for a given `(kind, size, seed)`.
#[must_use]
pub fn generate_pbr_textures(kind: ProceduralTexture, size: u32, seed: u32) -> PbrTextureSet {
    let dim_u32 = size.clamp(MIN_TEXTURE_SIZE, MAX_TEXTURE_SIZE);
    let dim = dim_u32 as usize;
    let inv_dim = 1.0 / u32_to_f32(dim_u32);
    let pixel_count = dim * dim;

    let mut albedo_rgba = vec![0_u8; pixel_count * 4];
    let mut mr_rgba = vec![0_u8; pixel_count * 4];
    let mut heights = vec![0.0_f32; pixel_count];

    for px_y in 0..dim {
        let v_coord = (usize_to_f32(px_y) + 0.5) * inv_dim;
        let row_base = px_y * dim;
        for px_x in 0..dim {
            let u_coord = (usize_to_f32(px_x) + 0.5) * inv_dim;
            let sample = sample_material(kind, u_coord, v_coord, seed);
            let idx = row_base + px_x;
            let off = idx * 4;

            albedo_rgba[off] = unit_to_u8(sample.albedo[0]);
            albedo_rgba[off + 1] = unit_to_u8(sample.albedo[1]);
            albedo_rgba[off + 2] = unit_to_u8(sample.albedo[2]);
            albedo_rgba[off + 3] = 255;

            mr_rgba[off] = unit_to_u8(sample.ao);
            mr_rgba[off + 1] = unit_to_u8(sample.roughness);
            mr_rgba[off + 2] = unit_to_u8(sample.metallic);
            mr_rgba[off + 3] = 255;

            heights[idx] = sample.height;
        }
    }

    let normal_rgba = build_sobel_normal_map(&heights, dim, normal_strength(kind));
    PbrTextureSet {
        albedo: Texture {
            width: dim_u32,
            height: dim_u32,
            rgba: albedo_rgba,
        },
        normal: Texture {
            width: dim_u32,
            height: dim_u32,
            rgba: normal_rgba,
        },
        mr: Texture {
            width: dim_u32,
            height: dim_u32,
            rgba: mr_rgba,
        },
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mean_channel_delta(a: &[u8], b: &[u8]) -> f32 {
        let dr = (f32::from(a[0]) - f32::from(b[0])).abs();
        let dg = (f32::from(a[1]) - f32::from(b[1])).abs();
        let db = (f32::from(a[2]) - f32::from(b[2])).abs();
        (dr + dg + db) / 3.0
    }

    fn verify_preset_invariants(kind: ProceduralTexture) {
        let name = kind.name();
        let dim = 128_usize;
        let set = generate_pbr_textures(kind, 128, 42);
        let expected_bytes = dim * dim * 4;
        for tex in [&set.albedo, &set.normal, &set.mr] {
            assert_eq!(tex.width, 128);
            assert_eq!(tex.height, 128);
            assert_eq!(tex.rgba.len(), expected_bytes);
            assert!(tex.rgba.chunks_exact(4).all(|px| px[3] == 255));
        }

        // Verify non-uniform albedo luminance variance.
        let mut luma_sum = 0.0_f64;
        let mut luma_sq = 0.0_f64;
        let count_f = f64::from(128_u32 * 128_u32);
        for px in set.albedo.rgba.chunks_exact(4) {
            let luma =
                0.2126 * f64::from(px[0]) + 0.7152 * f64::from(px[1]) + 0.0722 * f64::from(px[2]);
            luma_sum += luma;
            luma_sq += luma * luma;
        }
        let mean = luma_sum / count_f;
        let std_dev = (luma_sq / count_f - mean * mean).max(0.0).sqrt();
        assert!(
            std_dev > 4.0,
            "{name} albedo variance too low: std_dev={std_dev}"
        );

        // Verify unit-length decoded tangent normals with non-flat relief.
        let mut non_flat = 0_usize;
        for px in set.normal.rgba.chunks_exact(4) {
            let nx = f32::from(px[0]) / 255.0 * 2.0 - 1.0;
            let ny = f32::from(px[1]) / 255.0 * 2.0 - 1.0;
            let nz = f32::from(px[2]) / 255.0 * 2.0 - 1.0;
            let len = (nx * nx + ny * ny + nz * nz).sqrt();
            assert!(
                len.is_finite() && (len - 1.0).abs() < 0.03 && nz > 0.0,
                "{name} invalid normal ({nx}, {ny}, {nz}) len={len}"
            );
            if nx.abs() > 0.03 || ny.abs() > 0.03 {
                non_flat += 1;
            }
        }
        assert!(non_flat > 256, "{name} normal map looks flat");

        // Verify seamless wrap across both U and V borders compared to interior step deltas.
        let mut horiz_seam = 0.0_f32;
        let mut horiz_inner = 0.0_f32;
        let mut vert_seam = 0.0_f32;
        let mut vert_inner = 0.0_f32;
        let px_at = |x: usize, y: usize| -> &[u8] {
            let off = (y * dim + x) * 4;
            &set.albedo.rgba[off..off + 4]
        };
        for i in 0..dim {
            horiz_seam += mean_channel_delta(px_at(0, i), px_at(dim - 1, i));
            horiz_inner += mean_channel_delta(px_at(0, i), px_at(1, i));
            vert_seam += mean_channel_delta(px_at(i, 0), px_at(i, dim - 1));
            vert_inner += mean_channel_delta(px_at(i, 0), px_at(i, 1));
        }
        let dim_f = usize_to_f32(dim);
        horiz_seam /= dim_f;
        horiz_inner /= dim_f;
        vert_seam /= dim_f;
        vert_inner /= dim_f;
        assert!(
            horiz_seam <= horiz_inner * 2.5 + 6.0 && horiz_seam < 24.0,
            "{name} horizontal wrap discontinuity: seam={horiz_seam} inner={horiz_inner}"
        );
        assert!(
            vert_seam <= vert_inner * 2.5 + 6.0 && vert_seam < 24.0,
            "{name} vertical wrap discontinuity: seam={vert_seam} inner={vert_inner}"
        );
    }

    #[test]
    fn all_procedural_presets_satisfy_pbr_and_seamless_invariants() {
        for kind in ProceduralTexture::ALL {
            assert_eq!(ProceduralTexture::from_name(kind.name()), Some(kind));
            verify_preset_invariants(kind);
        }
        assert_eq!(
            ProceduralTexture::from_name("carbon-fiber"),
            Some(ProceduralTexture::CarbonFiber)
        );
        assert_eq!(
            ProceduralTexture::from_name("Brushed Metal"),
            Some(ProceduralTexture::BrushedMetal)
        );
        assert_eq!(ProceduralTexture::from_name("unknown_tex"), None);
    }

    #[test]
    fn size_clamping_determinism_and_metallic_semantics_hold() {
        let small = generate_pbr_textures(ProceduralTexture::Checker, 8, 7);
        assert_eq!(small.albedo.width, MIN_TEXTURE_SIZE);
        assert_eq!(small.albedo.height, MIN_TEXTURE_SIZE);

        let large = generate_pbr_textures(ProceduralTexture::Checker, 2048, 7);
        assert_eq!(large.albedo.width, MAX_TEXTURE_SIZE);
        assert_eq!(large.albedo.height, MAX_TEXTURE_SIZE);

        let a = generate_pbr_textures(ProceduralTexture::CarbonFiber, 64, 99);
        let b = generate_pbr_textures(ProceduralTexture::CarbonFiber, 64, 99);
        assert_eq!(a.albedo.rgba, b.albedo.rgba);
        assert_eq!(a.normal.rgba, b.normal.rgba);
        assert_eq!(a.mr.rgba, b.mr.rgba);

        let metal = generate_pbr_textures(ProceduralTexture::BrushedMetal, 64, 1);
        let brick = generate_pbr_textures(ProceduralTexture::Brick, 64, 1);
        let metal_mean_b: f64 = metal
            .mr
            .rgba
            .chunks_exact(4)
            .map(|px| f64::from(px[2]))
            .sum::<f64>()
            / f64::from(64_u32 * 64_u32);
        let brick_mean_b: f64 = brick
            .mr
            .rgba
            .chunks_exact(4)
            .map(|px| f64::from(px[2]))
            .sum::<f64>()
            / f64::from(64_u32 * 64_u32);
        assert!(metal_mean_b > 220.0, "brushed metal should be metallic");
        assert!(brick_mean_b < 5.0, "brick should be dielectric");
    }
}
