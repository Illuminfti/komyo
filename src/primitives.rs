//! Procedural mesh primitives and physically based material presets.
//!
//! All geometry follows right-handed coordinates (+Y up, counterclockwise
//! outward front faces), unit outward normals, clean UVs, and white `[1, 1, 1, 1]`
//! vertex colors. Closed primitives (box, sphere, cylinder, cone, capsule,
//! torus, octahedron, icosahedron) are strictly watertight (`B=0`, `NM=0`).

use std::f32::consts::{FRAC_PI_2, PI, TAU};

use glam::Vec3;
use serde::{Deserialize, Serialize};

use crate::{Geometry, Material, Vertex};

const MIN_EXTENT: f32 = 1e-4;
const MAX_SEGMENTS: u32 = 512;

fn positive(value: f32, fallback: f32) -> f32 {
    if value.is_finite() && value > 0.0 {
        value
    } else {
        fallback
    }
}

fn non_negative(value: f32) -> f32 {
    if value.is_finite() && value > 0.0 {
        value
    } else {
        0.0
    }
}

fn finite_channel(value: f32) -> f32 {
    if value.is_finite() {
        value.max(0.0)
    } else {
        0.0
    }
}

fn clean_rgb(color: [f32; 3]) -> [f32; 3] {
    [
        finite_channel(color[0]),
        finite_channel(color[1]),
        finite_channel(color[2]),
    ]
}

fn vertex(position: Vec3, normal: Vec3, uv: [f32; 2]) -> Vertex {
    Vertex {
        position: position.to_array(),
        normal: normal.to_array(),
        uv,
        color: [1.0, 1.0, 1.0, 1.0],
    }
}

fn clamp_divisions(value: u32, min: u32) -> u16 {
    u16::try_from(value.clamp(min, MAX_SEGMENTS)).unwrap_or(512)
}

fn circle_sin_cos(index: u16, segments: u16) -> (f32, f32) {
    if index == 0 || index == segments {
        (0.0, 1.0)
    } else {
        (f32::from(index) / f32::from(segments) * TAU).sin_cos()
    }
}

/// Build an axis-aligned box centered at the origin with sharp face normals.
///
/// Produces 24 vertices and 36 indices (two counterclockwise triangles per face).
#[must_use]
pub fn box_mesh(size: [f32; 3]) -> Geometry {
    let hx = positive(size[0], MIN_EXTENT) * 0.5;
    let hy = positive(size[1], MIN_EXTENT) * 0.5;
    let hz = positive(size[2], MIN_EXTENT) * 0.5;

    let faces: [([Vec3; 4], Vec3); 6] = [
        // +Z
        (
            [
                Vec3::new(-hx, -hy, hz),
                Vec3::new(hx, -hy, hz),
                Vec3::new(hx, hy, hz),
                Vec3::new(-hx, hy, hz),
            ],
            Vec3::Z,
        ),
        // -Z
        (
            [
                Vec3::new(hx, -hy, -hz),
                Vec3::new(-hx, -hy, -hz),
                Vec3::new(-hx, hy, -hz),
                Vec3::new(hx, hy, -hz),
            ],
            Vec3::NEG_Z,
        ),
        // +X
        (
            [
                Vec3::new(hx, -hy, hz),
                Vec3::new(hx, -hy, -hz),
                Vec3::new(hx, hy, -hz),
                Vec3::new(hx, hy, hz),
            ],
            Vec3::X,
        ),
        // -X
        (
            [
                Vec3::new(-hx, -hy, -hz),
                Vec3::new(-hx, -hy, hz),
                Vec3::new(-hx, hy, hz),
                Vec3::new(-hx, hy, -hz),
            ],
            Vec3::NEG_X,
        ),
        // +Y
        (
            [
                Vec3::new(-hx, hy, hz),
                Vec3::new(hx, hy, hz),
                Vec3::new(hx, hy, -hz),
                Vec3::new(-hx, hy, -hz),
            ],
            Vec3::Y,
        ),
        // -Y
        (
            [
                Vec3::new(-hx, -hy, -hz),
                Vec3::new(hx, -hy, -hz),
                Vec3::new(hx, -hy, hz),
                Vec3::new(-hx, -hy, hz),
            ],
            Vec3::NEG_Y,
        ),
    ];

    let uvs = [[0.0, 1.0], [1.0, 1.0], [1.0, 0.0], [0.0, 0.0]];
    let mut vertices = Vec::with_capacity(24);
    let mut indices = Vec::with_capacity(36);

    for (corners, normal) in faces {
        let base = u32::try_from(vertices.len()).unwrap_or(0);
        for (corner, uv) in corners.into_iter().zip(uvs) {
            vertices.push(vertex(corner, normal, uv));
        }
        indices.extend([base, base + 1, base + 2, base, base + 2, base + 3]);
    }

    Geometry { vertices, indices }
}

/// Build an XZ ground plane centered at the origin facing `+Y`.
#[must_use]
pub fn plane_mesh(width: f32, depth: f32) -> Geometry {
    let hw = positive(width, MIN_EXTENT) * 0.5;
    let hd = positive(depth, MIN_EXTENT) * 0.5;
    let vertices = vec![
        vertex(Vec3::new(-hw, 0.0, hd), Vec3::Y, [0.0, 1.0]),
        vertex(Vec3::new(hw, 0.0, hd), Vec3::Y, [1.0, 1.0]),
        vertex(Vec3::new(hw, 0.0, -hd), Vec3::Y, [1.0, 0.0]),
        vertex(Vec3::new(-hw, 0.0, -hd), Vec3::Y, [0.0, 0.0]),
    ];
    Geometry {
        vertices,
        indices: vec![0, 1, 2, 0, 2, 3],
    }
}

/// Build a subdivided XZ ground grid of side `size` with `divisions` cells per axis facing `+Y`.
#[must_use]
pub fn grid_mesh(size: f32, divisions: u32) -> Geometry {
    let extent = positive(size, MIN_EXTENT);
    let half = extent * 0.5;
    let divs = clamp_divisions(divisions, 1);
    let divs_f = f32::from(divs);
    let stride = u32::from(divs) + 1;

    let mut vertices = Vec::with_capacity((usize::from(divs) + 1) * (usize::from(divs) + 1));
    for row in 0..=divs {
        let v = f32::from(row) / divs_f;
        let z = -half + v * extent;
        for col in 0..=divs {
            let u = f32::from(col) / divs_f;
            let x = -half + u * extent;
            vertices.push(vertex(Vec3::new(x, 0.0, z), Vec3::Y, [u, v]));
        }
    }

    let mut indices = Vec::with_capacity(usize::from(divs) * usize::from(divs) * 6);
    for row in 0..u32::from(divs) {
        let r0 = row * stride;
        let r1 = (row + 1) * stride;
        for col in 0..u32::from(divs) {
            let tl = r0 + col;
            let tr = r0 + col + 1;
            let bl = r1 + col;
            let br = r1 + col + 1;
            indices.extend([bl, br, tr, bl, tr, tl]);
        }
    }

    Geometry { vertices, indices }
}

/// Build an XZ annular ring centered at the origin facing `+Y`.
#[must_use]
pub fn ring_mesh(inner_radius: f32, outer_radius: f32, segments: u32) -> Geometry {
    let mut outer = positive(outer_radius, MIN_EXTENT * 2.0);
    let mut inner = positive(inner_radius, MIN_EXTENT);
    if inner >= outer {
        std::mem::swap(&mut inner, &mut outer);
        if inner >= outer * 0.999 {
            inner = outer * 0.5;
        }
    }
    let segs = clamp_divisions(segments, 3);
    let segs_u32 = u32::from(segs);
    let inv_diameter = 0.5 / outer;

    let mut vertices = Vec::with_capacity((usize::from(segs) + 1) * 2);
    for s in 0..=segs {
        let (sin_t, cos_t) = circle_sin_cos(s, segs);
        let in_p = Vec3::new(inner * sin_t, 0.0, inner * cos_t);
        let out_p = Vec3::new(outer * sin_t, 0.0, outer * cos_t);
        vertices.push(vertex(
            in_p,
            Vec3::Y,
            [0.5 + in_p.x * inv_diameter, 0.5 - in_p.z * inv_diameter],
        ));
        vertices.push(vertex(
            out_p,
            Vec3::Y,
            [0.5 + out_p.x * inv_diameter, 0.5 - out_p.z * inv_diameter],
        ));
    }

    let mut indices = Vec::with_capacity(usize::from(segs) * 6);
    for s in 0..segs_u32 {
        let in_i = s * 2;
        let out_i = in_i + 1;
        let in_next = in_i + 2;
        let out_next = in_i + 3;
        indices.extend([in_i, out_i, out_next, in_i, out_next, in_next]);
    }

    Geometry { vertices, indices }
}

struct ProfileRing {
    y: f32,
    radius: f32,
    ny: f32,
    nr: f32,
    v: f32,
    pole: bool,
}

fn revolve_profile(profile: &[ProfileRing], segments: u16) -> Geometry {
    let segs_f = f32::from(segments);
    let segs_u32 = u32::from(segments);

    let mut vertices = Vec::with_capacity(profile.len() * (usize::from(segments) + 1));
    let mut row_starts = Vec::with_capacity(profile.len());

    for ring in profile {
        let start = u32::try_from(vertices.len()).unwrap_or(0);
        row_starts.push(start);
        if ring.pole {
            let pos = Vec3::new(0.0, ring.y, 0.0);
            let normal = Vec3::new(0.0, ring.ny, 0.0);
            for s in 0..segments {
                let u = (f32::from(s) + 0.5) / segs_f;
                vertices.push(vertex(pos, normal, [u, ring.v]));
            }
        } else {
            for s in 0..=segments {
                let u = f32::from(s) / segs_f;
                let (sin_t, cos_t) = circle_sin_cos(s, segments);
                let pos = Vec3::new(ring.radius * sin_t, ring.y, ring.radius * cos_t);
                let normal = Vec3::new(ring.nr * sin_t, ring.ny, ring.nr * cos_t).normalize();
                vertices.push(vertex(pos, normal, [u, ring.v]));
            }
        }
    }

    let mut indices =
        Vec::with_capacity(profile.len().saturating_sub(1) * usize::from(segments) * 6);
    for idx in 0..profile.len().saturating_sub(1) {
        let top = &profile[idx];
        let bot = &profile[idx + 1];
        let top_start = row_starts[idx];
        let bot_start = row_starts[idx + 1];

        if top.pole && !bot.pole {
            for s in 0..segs_u32 {
                indices.extend([top_start + s, bot_start + s, bot_start + s + 1]);
            }
        } else if !top.pole && bot.pole {
            for s in 0..segs_u32 {
                indices.extend([top_start + s, bot_start + s, top_start + s + 1]);
            }
        } else if !top.pole && !bot.pole {
            for s in 0..segs_u32 {
                let top_i = top_start + s;
                let bot_i = bot_start + s;
                let bot_next = bot_start + s + 1;
                let top_next = top_start + s + 1;
                indices.extend([top_i, bot_i, bot_next, top_i, bot_next, top_next]);
            }
        }
    }

    Geometry { vertices, indices }
}

/// Build a UV sphere centered at the origin with outward unit normals and pole fans.
#[must_use]
pub fn sphere_mesh(radius: f32, segments: u32, rings: u32) -> Geometry {
    let r = positive(radius, MIN_EXTENT);
    let segs = clamp_divisions(segments, 3);
    let ring_count = clamp_divisions(rings, 2);
    let rings_f = f32::from(ring_count);

    let mut profile = Vec::with_capacity(usize::from(ring_count) + 1);
    for i in 0..=ring_count {
        let v = f32::from(i) / rings_f;
        if i == 0 {
            profile.push(ProfileRing {
                y: r,
                radius: 0.0,
                ny: 1.0,
                nr: 0.0,
                v: 0.0,
                pole: true,
            });
        } else if i == ring_count {
            profile.push(ProfileRing {
                y: -r,
                radius: 0.0,
                ny: -1.0,
                nr: 0.0,
                v: 1.0,
                pole: true,
            });
        } else {
            let (sin_p, cos_p) = (v * PI).sin_cos();
            profile.push(ProfileRing {
                y: r * cos_p,
                radius: r * sin_p,
                ny: cos_p,
                nr: sin_p,
                v,
                pole: false,
            });
        }
    }

    revolve_profile(&profile, segs)
}

/// Build a Y-axis cylinder (or cone when one radius is zero) centered at the origin.
///
/// Uses sharp normals between the side wall and end caps.
#[must_use]
pub fn cylinder_mesh(radius_top: f32, radius_bottom: f32, height: f32, segments: u32) -> Geometry {
    let mut rt = non_negative(radius_top);
    let mut rb = non_negative(radius_bottom);
    if rt == 0.0 && rb == 0.0 {
        rt = MIN_EXTENT;
        rb = MIN_EXTENT;
    }
    let cyl_h = positive(height, MIN_EXTENT);
    let hy = cyl_h * 0.5;
    let segs = clamp_divisions(segments, 3);
    let segs_f = f32::from(segs);
    let segs_u32 = u32::from(segs);

    let slope = (rb - rt) / cyl_h;
    let mut vertices = Vec::with_capacity((usize::from(segs) + 1) * 4 + 2);
    let mut indices = Vec::with_capacity(usize::from(segs) * 12);

    // Side wall
    let top_start = 0_u32;
    for s in 0..=segs {
        let u = f32::from(s) / segs_f;
        let (sin_t, cos_t) = circle_sin_cos(s, segs);
        let normal = Vec3::new(sin_t, slope, cos_t).normalize();
        vertices.push(vertex(
            Vec3::new(rt * sin_t, hy, rt * cos_t),
            normal,
            [u, 0.0],
        ));
    }
    let bot_start = u32::try_from(vertices.len()).unwrap_or(0);
    for s in 0..=segs {
        let u = f32::from(s) / segs_f;
        let (sin_t, cos_t) = circle_sin_cos(s, segs);
        let normal = Vec3::new(sin_t, slope, cos_t).normalize();
        vertices.push(vertex(
            Vec3::new(rb * sin_t, -hy, rb * cos_t),
            normal,
            [u, 1.0],
        ));
    }

    for s in 0..segs_u32 {
        let top_i = top_start + s;
        let bot_i = bot_start + s;
        let bot_next = bot_start + s + 1;
        let top_next = top_start + s + 1;
        if rb > 0.0 {
            indices.extend([top_i, bot_i, bot_next]);
        }
        if rt > 0.0 {
            if rb > 0.0 {
                indices.extend([top_i, bot_next, top_next]);
            } else {
                indices.extend([top_i, bot_i, top_next]);
            }
        }
    }

    // Top cap (+Y)
    if rt > 0.0 {
        let center = u32::try_from(vertices.len()).unwrap_or(0);
        vertices.push(vertex(Vec3::new(0.0, hy, 0.0), Vec3::Y, [0.5, 0.5]));
        let rim = u32::try_from(vertices.len()).unwrap_or(0);
        for s in 0..=segs {
            let (sin_t, cos_t) = circle_sin_cos(s, segs);
            vertices.push(vertex(
                Vec3::new(rt * sin_t, hy, rt * cos_t),
                Vec3::Y,
                [0.5 + 0.5 * sin_t, 0.5 - 0.5 * cos_t],
            ));
        }
        for s in 0..segs_u32 {
            indices.extend([center, rim + s, rim + s + 1]);
        }
    }

    // Bottom cap (-Y)
    if rb > 0.0 {
        let center = u32::try_from(vertices.len()).unwrap_or(0);
        vertices.push(vertex(Vec3::new(0.0, -hy, 0.0), Vec3::NEG_Y, [0.5, 0.5]));
        let rim = u32::try_from(vertices.len()).unwrap_or(0);
        for s in 0..=segs {
            let (sin_t, cos_t) = circle_sin_cos(s, segs);
            vertices.push(vertex(
                Vec3::new(rb * sin_t, -hy, rb * cos_t),
                Vec3::NEG_Y,
                [0.5 + 0.5 * sin_t, 0.5 + 0.5 * cos_t],
            ));
        }
        for s in 0..segs_u32 {
            indices.extend([center, rim + s + 1, rim + s]);
        }
    }

    Geometry { vertices, indices }
}

/// Build a closed Y-axis cone centered at the origin with apex at `+height / 2`.
#[must_use]
pub fn cone_mesh(radius: f32, height: f32, segments: u32) -> Geometry {
    cylinder_mesh(0.0, positive(radius, MIN_EXTENT), height, segments)
}

/// Build a Y-axis capsule centered at the origin with total height `height.max(2.0 * radius)`.
#[must_use]
pub fn capsule_mesh(radius: f32, height: f32, segments: u32) -> Geometry {
    let r = positive(radius, MIN_EXTENT);
    let total_h = positive(height, 2.0 * r).max(2.0 * r);
    let half_cyl = (total_h * 0.5 - r).max(0.0);
    let segs = clamp_divisions(segments, 3);
    let hemi_rings = (segs / 4).max(4);
    let hemi_f = f32::from(hemi_rings);

    let mut profile = Vec::with_capacity(usize::from(hemi_rings) * 2 + 2);
    // Top pole
    profile.push(ProfileRing {
        y: half_cyl + r,
        radius: 0.0,
        ny: 1.0,
        nr: 0.0,
        v: 0.0,
        pole: true,
    });
    // Upper hemisphere down to top equator
    for k in 1..=hemi_rings {
        let (sin_p, cos_p) = (FRAC_PI_2 * f32::from(k) / hemi_f).sin_cos();
        let y = half_cyl + r * cos_p;
        profile.push(ProfileRing {
            y,
            radius: r * sin_p,
            ny: cos_p,
            nr: sin_p,
            v: 0.5 - y / total_h,
            pole: false,
        });
    }
    // Lower hemisphere starting at bottom equator (skip duplicate equator if pure sphere)
    let start_k = u16::from(half_cyl == 0.0);
    for k in start_k..hemi_rings {
        let phi = FRAC_PI_2 + FRAC_PI_2 * f32::from(k) / hemi_f;
        let (sin_p, cos_p) = phi.sin_cos();
        let y = -half_cyl + r * cos_p;
        profile.push(ProfileRing {
            y,
            radius: r * sin_p,
            ny: cos_p,
            nr: sin_p,
            v: 0.5 - y / total_h,
            pole: false,
        });
    }
    // Bottom pole
    profile.push(ProfileRing {
        y: -(half_cyl + r),
        radius: 0.0,
        ny: -1.0,
        nr: 0.0,
        v: 1.0,
        pole: true,
    });

    revolve_profile(&profile, segs)
}

/// Build a torus in the XZ plane (axis of symmetry `+Y`) centered at the origin.
#[must_use]
pub fn torus_mesh(
    major_radius: f32,
    minor_radius: f32,
    major_segments: u32,
    minor_segments: u32,
) -> Geometry {
    let major_r = positive(major_radius, MIN_EXTENT * 2.0);
    let minor_r = positive(minor_radius, MIN_EXTENT).min(major_r * 0.999);
    let maj_segs = clamp_divisions(major_segments, 3);
    let min_segs = clamp_divisions(minor_segments, 3);
    let maj_f = f32::from(maj_segs);
    let min_f = f32::from(min_segs);
    let ring_stride = u32::from(min_segs) + 1;

    let mut vertices =
        Vec::with_capacity((usize::from(maj_segs) + 1) * (usize::from(min_segs) + 1));
    for i in 0..=maj_segs {
        let u = f32::from(i) / maj_f;
        let (sin_u, cos_u) = circle_sin_cos(i, maj_segs);
        let radial = Vec3::new(sin_u, 0.0, cos_u);
        for j in 0..=min_segs {
            let v = f32::from(j) / min_f;
            let (sin_v, cos_v) = circle_sin_cos(j, min_segs);
            let normal = (radial * cos_v + Vec3::Y * sin_v).normalize();
            let pos = radial * major_r + normal * minor_r;
            vertices.push(vertex(pos, normal, [u, v]));
        }
    }

    let mut indices = Vec::with_capacity(usize::from(maj_segs) * usize::from(min_segs) * 6);
    for i in 0..u32::from(maj_segs) {
        let row = i * ring_stride;
        let next_row = (i + 1) * ring_stride;
        for j in 0..u32::from(min_segs) {
            let v0 = row + j;
            let v1 = next_row + j;
            let v2 = next_row + j + 1;
            let v3 = row + j + 1;
            indices.extend([v0, v1, v2, v0, v2, v3]);
        }
    }

    Geometry { vertices, indices }
}

fn flat_polyhedron(positions: &[Vec3], faces: &[[usize; 3]]) -> Geometry {
    let mut vertices = Vec::with_capacity(faces.len() * 3);
    let mut indices = Vec::with_capacity(faces.len() * 3);
    let tri_uvs = [[0.0, 1.0], [1.0, 1.0], [0.5, 0.0]];

    for &[i0, i1, i2] in faces {
        let p0 = positions[i0];
        let p1 = positions[i1];
        let p2 = positions[i2];
        let normal = (p1 - p0).cross(p2 - p0).normalize();
        let base = u32::try_from(vertices.len()).unwrap_or(0);
        vertices.push(vertex(p0, normal, tri_uvs[0]));
        vertices.push(vertex(p1, normal, tri_uvs[1]));
        vertices.push(vertex(p2, normal, tri_uvs[2]));
        indices.extend([base, base + 1, base + 2]);
    }

    Geometry { vertices, indices }
}

/// Build a closed flat-shaded regular octahedron inscribed in a sphere of `radius`.
#[must_use]
pub fn octahedron_mesh(radius: f32) -> Geometry {
    let r = positive(radius, MIN_EXTENT);
    let positions = [
        Vec3::new(0.0, r, 0.0),  // 0: +Y
        Vec3::new(0.0, -r, 0.0), // 1: -Y
        Vec3::new(r, 0.0, 0.0),  // 2: +X
        Vec3::new(-r, 0.0, 0.0), // 3: -X
        Vec3::new(0.0, 0.0, r),  // 4: +Z
        Vec3::new(0.0, 0.0, -r), // 5: -Z
    ];
    let faces = [
        [0, 4, 2],
        [0, 2, 5],
        [0, 5, 3],
        [0, 3, 4],
        [1, 2, 4],
        [1, 5, 2],
        [1, 3, 5],
        [1, 4, 3],
    ];
    flat_polyhedron(&positions, &faces)
}

/// Build a closed flat-shaded regular icosahedron inscribed in a sphere of `radius`.
#[must_use]
pub fn icosahedron_mesh(radius: f32) -> Geometry {
    let r = positive(radius, MIN_EXTENT);
    let phi = 0.5 * (1.0 + 5.0_f32.sqrt());
    let raw = [
        Vec3::new(-1.0, phi, 0.0),
        Vec3::new(1.0, phi, 0.0),
        Vec3::new(-1.0, -phi, 0.0),
        Vec3::new(1.0, -phi, 0.0),
        Vec3::new(0.0, -1.0, phi),
        Vec3::new(0.0, 1.0, phi),
        Vec3::new(0.0, -1.0, -phi),
        Vec3::new(0.0, 1.0, -phi),
        Vec3::new(phi, 0.0, -1.0),
        Vec3::new(phi, 0.0, 1.0),
        Vec3::new(-phi, 0.0, -1.0),
        Vec3::new(-phi, 0.0, 1.0),
    ];
    let positions = raw.map(|v| v.normalize() * r);
    let faces = [
        [0, 11, 5],
        [0, 5, 1],
        [0, 1, 7],
        [0, 7, 10],
        [0, 10, 11],
        [1, 5, 9],
        [5, 11, 4],
        [11, 10, 2],
        [10, 7, 6],
        [7, 1, 8],
        [3, 9, 4],
        [3, 4, 2],
        [3, 2, 6],
        [3, 6, 8],
        [3, 8, 9],
        [4, 9, 5],
        [2, 4, 11],
        [6, 2, 10],
        [8, 6, 7],
        [9, 8, 1],
    ];
    flat_polyhedron(&positions, &faces)
}

/// Named physically based material presets for zero-boilerplate scene setup.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MaterialPreset {
    Matte,
    Metal,
    Gold,
    Chrome,
    Unlit,
    Glass,
    Emissive,
    Clay,
}

impl MaterialPreset {
    /// Matte dielectric finish with high roughness and zero metalness.
    #[must_use]
    pub fn matte(color: [f32; 3]) -> Material {
        let [r, g, b] = clean_rgb(color);
        Material {
            name: "matte".into(),
            base_color: [r, g, b, 1.0],
            metallic: 0.0,
            roughness: 0.85,
            ..Material::default()
        }
    }

    /// Conductive metal finish with configurable roughness clamped to `[0.065, 1.0]`.
    #[must_use]
    pub fn metal(color: [f32; 3], roughness: f32) -> Material {
        let [r, g, b] = clean_rgb(color);
        let rough = if roughness.is_finite() {
            roughness.clamp(0.065, 1.0)
        } else {
            0.28
        };
        Material {
            name: "metal".into(),
            base_color: [r, g, b, 1.0],
            metallic: 0.95,
            roughness: rough,
            ..Material::default()
        }
    }

    /// Warm polished gold metallic finish.
    #[must_use]
    pub fn gold() -> Material {
        Material {
            name: "gold".into(),
            base_color: [0.96, 0.62, 0.18, 1.0],
            metallic: 0.95,
            roughness: 0.22,
            ..Material::default()
        }
    }

    /// Mirror-like brushed chrome finish.
    #[must_use]
    pub fn chrome() -> Material {
        Material {
            name: "chrome".into(),
            base_color: [0.92, 0.94, 0.97, 1.0],
            metallic: 1.0,
            roughness: 0.08,
            ..Material::default()
        }
    }

    /// Flat unlit material unaffected by scene lights.
    #[must_use]
    pub fn unlit(color: [f32; 3]) -> Material {
        let [r, g, b] = clean_rgb(color);
        Material {
            name: "unlit".into(),
            base_color: [r, g, b, 1.0],
            metallic: 0.0,
            roughness: 1.0,
            unlit: true,
            ..Material::default()
        }
    }

    /// Alpha-blended double-sided architectural glass material.
    #[must_use]
    pub fn glass(color: [f32; 3], alpha: f32) -> Material {
        let [r, g, b] = clean_rgb(color);
        let a = if alpha.is_finite() {
            alpha.clamp(0.05, 0.95)
        } else {
            0.32
        };
        Material {
            name: "glass".into(),
            base_color: [r, g, b, a],
            metallic: 0.0,
            roughness: 0.08,
            blend: true,
            double_sided: true,
            ..Material::default()
        }
    }

    /// Self-illuminated emissive surface scaled by `strength`.
    #[must_use]
    pub fn emissive(color: [f32; 3], strength: f32) -> Material {
        let [r, g, b] = clean_rgb(color);
        let s = finite_channel(strength);
        Material {
            name: "emissive".into(),
            base_color: [r, g, b, 1.0],
            metallic: 0.0,
            roughness: 0.4,
            emissive: [r * s, g * s, b * s],
            ..Material::default()
        }
    }

    /// Sculptural studio clay finish with soft diffuse falloff.
    #[must_use]
    pub fn clay(color: [f32; 3]) -> Material {
        let [r, g, b] = clean_rgb(color);
        Material {
            name: "clay".into(),
            base_color: [r, g, b, 1.0],
            metallic: 0.0,
            roughness: 0.72,
            ..Material::default()
        }
    }

    /// Metallic flake automotive lacquer with glossy clearcoat.
    #[must_use]
    pub fn car_paint(color: [f32; 3]) -> Material {
        let [r, g, b] = clean_rgb(color);
        Material {
            name: "car_paint".into(),
            base_color: [r, g, b, 1.0],
            metallic: 0.65,
            roughness: 0.28,
            clearcoat: 1.0,
            clearcoat_roughness: 0.06,
            ..Material::default()
        }
    }

    /// Soft cloth finish with grazing-angle microfiber sheen.
    #[must_use]
    pub fn velvet(color: [f32; 3]) -> Material {
        let [r, g, b] = clean_rgb(color);
        let sheen = [
            (r + 0.45).min(1.0),
            (g + 0.45).min(1.0),
            (b + 0.45).min(1.0),
        ];
        Material {
            name: "velvet".into(),
            base_color: [r, g, b, 1.0],
            metallic: 0.0,
            roughness: 0.88,
            sheen_color: sheen,
            sheen_roughness: 0.35,
            ..Material::default()
        }
    }

    /// High-clarity refractive optical crystal with thin clearcoat.
    #[must_use]
    pub fn crystal(color: [f32; 3]) -> Material {
        let [r, g, b] = clean_rgb(color);
        Material {
            name: "crystal".into(),
            base_color: [r, g, b, 1.0],
            metallic: 0.0,
            roughness: 0.05,
            clearcoat: 0.6,
            clearcoat_roughness: 0.05,
            transmission: 0.92,
            ior: 1.54,
            double_sided: true,
            ..Material::default()
        }
    }

    /// Iridescent metallic foil with thin-film rainbow interference.
    #[must_use]
    pub fn holographic(color: [f32; 3]) -> Material {
        let [r, g, b] = clean_rgb(color);
        Material {
            name: "holographic".into(),
            base_color: [r, g, b, 1.0],
            metallic: 0.85,
            roughness: 0.16,
            clearcoat: 0.75,
            clearcoat_roughness: 0.08,
            iridescence: 1.0,
            ..Material::default()
        }
    }

    /// Resolve any built-in or Komyo-Pipe named PBR preset to a [`Material`].
    #[must_use]
    pub fn from_name(name: &str) -> Option<Material> {
        let lower = name.trim().to_ascii_lowercase();
        let mat = match lower.as_str() {
            "matte" => Self::Matte.to_material(),
            "metal" => Self::Metal.to_material(),
            "gold" => Self::gold(),
            "chrome" => Self::chrome(),
            "unlit" => Self::Unlit.to_material(),
            "glass" => Self::Glass.to_material(),
            "emissive" => Self::Emissive.to_material(),
            "clay" | "matte_clay" => Material {
                name: "matte_clay".into(),
                ..Self::clay([0.82, 0.74, 0.64])
            },
            "brushed_titanium" => Material {
                name: "brushed_titanium".into(),
                base_color: [0.64, 0.67, 0.72, 1.0],
                metallic: 0.92,
                roughness: 0.30,
                ..Material::default()
            },
            "anodized_dark" => Material {
                name: "anodized_dark".into(),
                base_color: [0.06, 0.07, 0.09, 1.0],
                metallic: 0.85,
                roughness: 0.32,
                ..Material::default()
            },
            "obsidian" => Material {
                name: "obsidian".into(),
                base_color: [0.018, 0.023, 0.032, 1.0],
                metallic: 0.25,
                roughness: 0.14,
                ..Material::default()
            },
            "ceramic" => Material {
                name: "ceramic".into(),
                base_color: [0.92, 0.90, 0.86, 1.0],
                metallic: 0.0,
                roughness: 0.20,
                ..Material::default()
            },
            "neon_cyan" => Material {
                name: "neon_cyan".into(),
                base_color: [0.12, 0.92, 1.0, 1.0],
                metallic: 0.0,
                roughness: 0.25,
                emissive: [0.3, 2.4, 2.8],
                ..Material::default()
            },
            "neon_amber" => Material {
                name: "neon_amber".into(),
                base_color: [1.0, 0.62, 0.12, 1.0],
                metallic: 0.0,
                roughness: 0.25,
                emissive: [2.8, 1.5, 0.22],
                ..Material::default()
            },
            "car_paint" | "car-paint" => Self::car_paint([0.72, 0.04, 0.06]),
            "velvet" => Self::velvet([0.28, 0.04, 0.14]),
            "crystal" => Self::crystal([0.90, 0.96, 1.0]),
            "holographic" => Self::holographic([0.82, 0.86, 0.94]),
            _ => return None,
        };
        Some(mat)
    }

    /// Materialize this preset variant using its default palette color.
    #[must_use]
    pub fn to_material(self) -> Material {
        match self {
            Self::Matte => Self::matte([0.72, 0.72, 0.72]),
            Self::Metal => Self::metal([0.76, 0.78, 0.82], 0.28),
            Self::Gold => Self::gold(),
            Self::Chrome => Self::chrome(),
            Self::Unlit => Self::unlit([0.95, 0.95, 0.95]),
            Self::Glass => Self::glass([0.78, 0.90, 0.96], 0.32),
            Self::Emissive => Self::emissive([1.0, 0.82, 0.45], 2.0),
            Self::Clay => Self::clay([0.82, 0.74, 0.64]),
        }
    }
}

impl From<MaterialPreset> for Material {
    fn from(preset: MaterialPreset) -> Self {
        preset.to_material()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Instance, Scene};
    use std::collections::HashMap;

    fn assert_valid_mesh(mesh: &Geometry, expected_min: Vec3, expected_max: Vec3, tol: f32) {
        assert!(!mesh.vertices.is_empty());
        assert!(!mesh.indices.is_empty());
        assert_eq!(mesh.indices.len() % 3, 0);

        let scene = Scene {
            geometries: vec![mesh.clone()],
            materials: vec![Material::default()],
            instances: vec![Instance::default()],
            ..Scene::default()
        };
        scene.validate().expect("scene validation should pass");

        let mut min = Vec3::splat(f32::INFINITY);
        let mut max = Vec3::splat(f32::NEG_INFINITY);
        for v in &mesh.vertices {
            let p = Vec3::from_array(v.position);
            let n = Vec3::from_array(v.normal);
            assert!(p.is_finite());
            assert!(n.is_finite());
            assert!((n.length() - 1.0).abs() < 1e-4, "non-unit normal: {n:?}");
            assert!(v.uv[0].is_finite() && v.uv[1].is_finite());
            assert_eq!(v.color.map(f32::to_bits), [1.0_f32; 4].map(f32::to_bits));
            min = min.min(p);
            max = max.max(p);
        }

        assert!(
            min.abs_diff_eq(expected_min, tol),
            "min mismatch: got {min:?}, expected {expected_min:?}"
        );
        assert!(
            max.abs_diff_eq(expected_max, tol),
            "max mismatch: got {max:?}, expected {expected_max:?}"
        );

        for tri in mesh.indices.chunks_exact(3) {
            let v0 = &mesh.vertices[tri[0] as usize];
            let v1 = &mesh.vertices[tri[1] as usize];
            let v2 = &mesh.vertices[tri[2] as usize];
            let a = Vec3::from_array(v0.position);
            let b = Vec3::from_array(v1.position);
            let c = Vec3::from_array(v2.position);
            let face_normal = (b - a).cross(c - a);
            assert!(
                face_normal.length_squared() > 1e-12,
                "degenerate triangle: {a:?}, {b:?}, {c:?}"
            );
            for v in [v0, v1, v2] {
                let vn = Vec3::from_array(v.normal);
                assert!(
                    face_normal.dot(vn) > 0.0,
                    "inverted winding: face {face_normal:?} vs vertex {vn:?}"
                );
            }
        }
    }

    #[allow(clippy::cast_possible_truncation)]
    fn assert_watertight(mesh: &Geometry) {
        let mut edges: HashMap<([i64; 3], [i64; 3]), [u32; 2]> = HashMap::new();
        let quant = |p: [f32; 3]| -> [i64; 3] {
            [
                (f64::from(p[0]) * 1e5).round() as i64,
                (f64::from(p[1]) * 1e5).round() as i64,
                (f64::from(p[2]) * 1e5).round() as i64,
            ]
        };
        for tri in mesh.indices.chunks_exact(3) {
            let pts = [
                quant(mesh.vertices[tri[0] as usize].position),
                quant(mesh.vertices[tri[1] as usize].position),
                quant(mesh.vertices[tri[2] as usize].position),
            ];
            for i in 0..3 {
                let a = pts[i];
                let b = pts[(i + 1) % 3];
                assert_ne!(a, b, "zero-length edge in closed mesh");
                let key = if a < b { (a, b) } else { (b, a) };
                let entry = edges.entry(key).or_insert([0, 0]);
                entry[usize::from(a < b)] += 1;
            }
        }
        for (edge, counts) in edges {
            assert_eq!(counts, [1, 1], "non-watertight edge {edge:?}: {counts:?}");
        }
    }

    fn signed_volume(mesh: &Geometry) -> f32 {
        mesh.indices
            .chunks_exact(3)
            .map(|tri| {
                let a = Vec3::from_array(mesh.vertices[tri[0] as usize].position);
                let b = Vec3::from_array(mesh.vertices[tri[1] as usize].position);
                let c = Vec3::from_array(mesh.vertices[tri[2] as usize].position);
                a.dot(b.cross(c)) / 6.0
            })
            .sum()
    }

    #[test]
    fn box_mesh_has_exact_layout_bounds_and_volume() {
        let mesh = box_mesh([2.0, 3.0, 4.0]);
        assert_eq!(mesh.vertices.len(), 24);
        assert_eq!(mesh.indices.len(), 36);
        assert_valid_mesh(
            &mesh,
            Vec3::new(-1.0, -1.5, -2.0),
            Vec3::new(1.0, 1.5, 2.0),
            1e-5,
        );
        assert_watertight(&mesh);
        assert!((signed_volume(&mesh) - 24.0).abs() < 1e-4);
    }

    #[test]
    fn plane_grid_and_ring_face_positive_y() {
        let plane = plane_mesh(6.0, 4.0);
        assert_eq!(plane.vertices.len(), 4);
        assert_eq!(plane.indices.len(), 6);
        assert_valid_mesh(
            &plane,
            Vec3::new(-3.0, 0.0, -2.0),
            Vec3::new(3.0, 0.0, 2.0),
            1e-5,
        );
        for v in &plane.vertices {
            assert!(Vec3::from_array(v.normal).abs_diff_eq(Vec3::Y, 1e-6));
        }

        let grid = grid_mesh(4.0, 4);
        assert_eq!(grid.vertices.len(), 25);
        assert_eq!(grid.indices.len(), 96);
        assert_valid_mesh(
            &grid,
            Vec3::new(-2.0, 0.0, -2.0),
            Vec3::new(2.0, 0.0, 2.0),
            1e-5,
        );

        let ring = ring_mesh(0.4, 1.0, 32);
        assert_valid_mesh(
            &ring,
            Vec3::new(-1.0, 0.0, -1.0),
            Vec3::new(1.0, 0.0, 1.0),
            1e-4,
        );
    }

    #[test]
    fn sphere_mesh_is_watertight_outward_and_matches_radius() {
        let mesh = sphere_mesh(1.25, 32, 16);
        assert_valid_mesh(&mesh, Vec3::splat(-1.25), Vec3::splat(1.25), 1e-4);
        assert_watertight(&mesh);
        for v in &mesh.vertices {
            let p = Vec3::from_array(v.position);
            let n = Vec3::from_array(v.normal);
            assert!((p.length() - 1.25).abs() < 1e-4);
            assert!(p.normalize().dot(n) > 0.9999);
        }
        assert!(signed_volume(&mesh) > 7.5);
    }

    #[test]
    fn cylinder_and_cone_meshes_are_watertight_and_outward() {
        let cyl = cylinder_mesh(0.5, 0.5, 2.0, 32);
        assert_valid_mesh(
            &cyl,
            Vec3::new(-0.5, -1.0, -0.5),
            Vec3::new(0.5, 1.0, 0.5),
            1e-4,
        );
        assert_watertight(&cyl);
        assert!((signed_volume(&cyl) - PI * 0.25 * 2.0).abs() < 0.05);

        let cone = cone_mesh(0.8, 1.5, 32);
        assert_valid_mesh(
            &cone,
            Vec3::new(-0.8, -0.75, -0.8),
            Vec3::new(0.8, 0.75, 0.8),
            1e-4,
        );
        assert_watertight(&cone);
        assert!((signed_volume(&cone) - PI * 0.64 * 1.5 / 3.0).abs() < 0.05);
    }

    #[test]
    fn capsule_mesh_is_watertight_and_respects_total_height() {
        let cap = capsule_mesh(0.4, 2.0, 24);
        assert_valid_mesh(
            &cap,
            Vec3::new(-0.4, -1.0, -0.4),
            Vec3::new(0.4, 1.0, 0.4),
            1e-4,
        );
        assert_watertight(&cap);
        assert!(signed_volume(&cap) > 0.8);

        let sphere_like = capsule_mesh(0.5, 0.5, 24);
        assert_valid_mesh(&sphere_like, Vec3::splat(-0.5), Vec3::splat(0.5), 1e-4);
        assert_watertight(&sphere_like);
    }

    #[test]
    fn torus_mesh_is_watertight_and_matches_bounds() {
        let mesh = torus_mesh(1.0, 0.25, 36, 20);
        assert_valid_mesh(
            &mesh,
            Vec3::new(-1.25, -0.25, -1.25),
            Vec3::new(1.25, 0.25, 1.25),
            1e-4,
        );
        assert_watertight(&mesh);
        let expected_vol = 2.0 * PI * PI * 1.0 * 0.25 * 0.25;
        assert!((signed_volume(&mesh) - expected_vol).abs() < 0.1);
    }

    #[test]
    fn octahedron_and_icosahedron_are_watertight_and_outward() {
        let oct = octahedron_mesh(1.0);
        assert_eq!(oct.vertices.len(), 24);
        assert_eq!(oct.indices.len(), 24);
        assert_valid_mesh(&oct, Vec3::splat(-1.0), Vec3::splat(1.0), 1e-5);
        assert_watertight(&oct);
        assert!((signed_volume(&oct) - 4.0 / 3.0).abs() < 1e-4);

        let ico = icosahedron_mesh(1.0);
        assert_eq!(ico.vertices.len(), 60);
        assert_eq!(ico.indices.len(), 60);
        let phi = 0.5 * (1.0 + 5.0_f32.sqrt());
        let max_coord = phi / (1.0 + phi * phi).sqrt();
        assert_valid_mesh(&ico, Vec3::splat(-max_coord), Vec3::splat(max_coord), 1e-4);
        assert_watertight(&ico);
        assert!(signed_volume(&ico) > 2.5);
    }

    #[test]
    fn material_presets_all_validate() {
        let presets = [
            MaterialPreset::matte([0.3, 0.4, 0.5]),
            MaterialPreset::metal([0.8, 0.8, 0.9], 0.2),
            MaterialPreset::gold(),
            MaterialPreset::chrome(),
            MaterialPreset::unlit([1.0, 0.2, 0.2]),
            MaterialPreset::glass([0.7, 0.9, 1.0], 0.3),
            MaterialPreset::emissive([0.2, 0.8, 1.0], 3.0),
            MaterialPreset::clay([0.85, 0.78, 0.7]),
            MaterialPreset::Matte.to_material(),
            MaterialPreset::Metal.to_material(),
            MaterialPreset::Gold.to_material(),
            MaterialPreset::Chrome.to_material(),
            MaterialPreset::Unlit.to_material(),
            MaterialPreset::Glass.to_material(),
            MaterialPreset::Emissive.to_material(),
            MaterialPreset::Clay.to_material(),
        ];
        for mat in presets {
            mat.validate(0).expect("preset material must validate");
        }
        for name in [
            "brushed_titanium",
            "matte_clay",
            "anodized_dark",
            "gold",
            "chrome",
            "glass",
            "obsidian",
            "ceramic",
            "neon_cyan",
            "neon_amber",
            "car_paint",
            "car-paint",
            "velvet",
            "crystal",
            "holographic",
        ] {
            let mat = MaterialPreset::from_name(name).expect("named preset");
            mat.validate(0).expect("named preset validates");
        }
        assert!(MaterialPreset::car_paint([0.7, 0.05, 0.05]).clearcoat > 0.9);
        assert!(MaterialPreset::velvet([0.3, 0.05, 0.15]).sheen_color[0] > 0.5);
        assert!(MaterialPreset::crystal([0.9, 0.96, 1.0]).transmission > 0.8);
        assert!(MaterialPreset::holographic([0.8, 0.85, 0.95]).iridescence > 0.9);
        assert!(MaterialPreset::unlit([1.0, 1.0, 1.0]).unlit);
        assert!(MaterialPreset::glass([1.0, 1.0, 1.0], 0.4).blend);
        assert!(MaterialPreset::glass([1.0, 1.0, 1.0], 0.4).double_sided);
        assert!(MaterialPreset::emissive([1.0, 0.5, 0.0], 2.0).emissive[0] > 1.5);
    }
}
