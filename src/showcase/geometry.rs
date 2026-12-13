//! Turned and milled parts for the sample. The lathe axis is local +Z.

use std::f32::consts::{FRAC_PI_2, TAU};

use glam::{Vec2, Vec3};

use crate::{Geometry, Vertex};

fn vertex(p: Vec3, n: Vec3) -> Vertex {
    Vertex {
        position: p.to_array(),
        normal: n.to_array(),
        uv: [0.0; 2],
        color: [1.0; 4],
    }
}

/// Revolve a counterclockwise (radius, depth) profile. A pole shares one vertex
/// across the whole fan, avoiding both zero-area triangles and a split seam.
fn lathe(profile: &[(Vec2, Vec2)], slices: u16, closed: bool) -> Geometry {
    let count = profile.len() * usize::from(slices);
    let mut vertices = Vec::with_capacity(count);
    let mut indices = Vec::with_capacity(count * 6);
    let mut rows = Vec::with_capacity(profile.len());
    for &(point, normal) in profile {
        let span = if point.x == 0.0 { 1 } else { slices };
        rows.push((u32::try_from(vertices.len()).unwrap(), u32::from(span)));
        for i in 0..span {
            let (sin, cos) = (TAU * f32::from(i) / f32::from(slices)).sin_cos();
            let radial = Vec3::new(cos, sin, 0.0);
            vertices.push(vertex(
                radial * point.x + Vec3::Z * point.y,
                radial * normal.x + Vec3::Z * normal.y,
            ));
        }
    }
    let edges = rows.len() - usize::from(!closed);
    for row in 0..edges {
        let (a, na) = rows[row];
        let (b, nb) = rows[(row + 1) % rows.len()];
        for i in 0..u32::from(slices) {
            let here = a + i % na;
            let next = b + (i + 1) % nb;
            if na > 1 {
                indices.extend([here, a + (i + 1) % na, next]);
            }
            if nb > 1 {
                indices.extend([here, next, b + i % nb]);
            }
        }
    }
    Geometry { vertices, indices }
}

/// Rounded shoulders on a rectangular billet catch a continuous strip of light.
pub(super) fn hoop(radius: f32, width: f32, depth: f32) -> Geometry {
    let bevel = 0.26 * width.min(depth);
    let half = Vec2::new(width, depth) * 0.5 - Vec2::splat(bevel);
    let mut profile = Vec::with_capacity(12);
    for quadrant in 0..4_u8 {
        let sign = Vec2::new(
            if quadrant == 0 || quadrant == 3 {
                1.0
            } else {
                -1.0
            },
            if quadrant < 2 { 1.0 } else { -1.0 },
        );
        let corner = Vec2::X * radius + half * sign;
        for i in 0..=2_u8 {
            let normal = Vec2::from_angle(FRAC_PI_2 * (f32::from(quadrant) + 0.5 * f32::from(i)));
            profile.push((corner + bevel * normal, normal));
        }
    }
    lathe(&profile, 128, true)
}

pub(super) fn pearl(slices: u16) -> Geometry {
    let segments = slices / 2;
    let mut profile = Vec::with_capacity(usize::from(segments) + 1);
    profile.push((Vec2::NEG_Y, Vec2::NEG_Y));
    for i in 1..segments {
        let point = Vec2::from_angle(FRAC_PI_2 * (2.0 * f32::from(i) / f32::from(segments) - 1.0));
        profile.push((point, point));
    }
    profile.push((Vec2::Y, Vec2::Y));
    lathe(&profile, slices, false)
}

// Flat shading on each face, including the edge strips and corner triangles.
fn facet(mesh: &mut Geometry, points: &[Vec3]) {
    let base = u32::try_from(mesh.vertices.len()).unwrap();
    let normal = (points[1] - points[0])
        .cross(points[2] - points[0])
        .normalize();
    let reverse = normal.dot(points[0]) < 0.0;
    for &p in points {
        mesh.vertices
            .push(vertex(p, if reverse { -normal } else { normal }));
    }
    for i in 2..u32::try_from(points.len()).unwrap() {
        let mut face = [base, base + i - 1, base + i];
        if reverse {
            face.swap(1, 2);
        }
        mesh.indices.extend(face);
    }
}

/// One chamfered unit block, shared by every graduation and bridge.
pub(super) fn stamp() -> Geometry {
    let mut mesh = Geometry::default();
    let inset = 0.39;
    for [u, v, w] in [
        [Vec3::X, Vec3::Y, Vec3::Z],
        [Vec3::Y, Vec3::Z, Vec3::X],
        [Vec3::Z, Vec3::X, Vec3::Y],
    ] {
        for z in [w, -w] {
            let a = u * inset;
            let b = v * inset;
            let c = z * 0.5;
            facet(&mut mesh, &[c - a - b, c + a - b, c + a + b, c - a + b]);
            for x in [u, -u] {
                let end = c + x * inset;
                let start = x * 0.5 + z * inset;
                facet(&mut mesh, &[end - b, start - b, start + b, end + b]);
            }
        }
    }
    for x in [Vec3::X, Vec3::NEG_X] {
        for y in [Vec3::Y, Vec3::NEG_Y] {
            for z in [Vec3::Z, Vec3::NEG_Z] {
                let p = (x + y + z) * inset;
                facet(
                    &mut mesh,
                    &[
                        p + x * (0.5 - inset),
                        p + y * (0.5 - inset),
                        p + z * (0.5 - inset),
                    ],
                );
            }
        }
    }
    mesh
}
