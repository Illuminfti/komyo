//! Procedural mesh primitives and physically based material presets.
//!
//! All geometry follows right-handed coordinates (+Y up, counterclockwise
//! outward front faces), unit outward normals, clean UVs, and white `[1, 1, 1, 1]`
//! vertex colors.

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
    let stride = segs_u32 + 1;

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
                let (sin_t, cos_t) = (u * TAU).sin_cos();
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
            debug_assert!(stride == segs_u32 + 1);
            for s in 0..segs_u32 {
                let a = top_start + s;
                let b = bot_start + s;
                let c = bot_start + s + 1;
                let d = top_start + s + 1;
                indices.extend([a, b, c, a, c, d]);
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
        let (sin_t, cos_t) = (u * TAU).sin_cos();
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
        let (sin_t, cos_t) = (u * TAU).sin_cos();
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
            let (sin_t, cos_t) = (f32::from(s) / segs_f * TAU).sin_cos();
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
            let (sin_t, cos_t) = (f32::from(s) / segs_f * TAU).sin_cos();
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
        let (sin_u, cos_u) = (u * TAU).sin_cos();
        let radial = Vec3::new(sin_u, 0.0, cos_u);
        for j in 0..=min_segs {
            let v = f32::from(j) / min_f;
            let (sin_v, cos_v) = (v * TAU).sin_cos();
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
            let a = row + j;
            let b = next_row + j;
            let c = next_row + j + 1;
            let d = row + j + 1;
            indices.extend([a, b, c, a, c, d]);
        }
    }

    Geometry { vertices, indices }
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
        assert!((signed_volume(&mesh) - 24.0).abs() < 1e-4);
    }

    #[test]
    fn plane_mesh_faces_positive_y() {
        let mesh = plane_mesh(6.0, 4.0);
        assert_eq!(mesh.vertices.len(), 4);
        assert_eq!(mesh.indices.len(), 6);
        assert_valid_mesh(
            &mesh,
            Vec3::new(-3.0, 0.0, -2.0),
            Vec3::new(3.0, 0.0, 2.0),
            1e-5,
        );
        for v in &mesh.vertices {
            assert!(Vec3::from_array(v.normal).abs_diff_eq(Vec3::Y, 1e-6));
        }
    }

    #[test]
    fn sphere_mesh_is_outward_and_matches_radius() {
        let mesh = sphere_mesh(1.25, 32, 16);
        assert_valid_mesh(&mesh, Vec3::splat(-1.25), Vec3::splat(1.25), 1e-4);
        for v in &mesh.vertices {
            let p = Vec3::from_array(v.position);
            let n = Vec3::from_array(v.normal);
            assert!((p.length() - 1.25).abs() < 1e-4);
            assert!(p.normalize().dot(n) > 0.9999);
        }
        assert!(signed_volume(&mesh) > 7.5);
    }

    #[test]
    fn cylinder_and_cone_meshes_are_closed_and_outward() {
        let cyl = cylinder_mesh(0.5, 0.5, 2.0, 32);
        assert_valid_mesh(
            &cyl,
            Vec3::new(-0.5, -1.0, -0.5),
            Vec3::new(0.5, 1.0, 0.5),
            1e-4,
        );
        assert!((signed_volume(&cyl) - PI * 0.25 * 2.0).abs() < 0.05);

        let cone = cylinder_mesh(0.0, 0.8, 1.5, 32);
        assert_valid_mesh(
            &cone,
            Vec3::new(-0.8, -0.75, -0.8),
            Vec3::new(0.8, 0.75, 0.8),
            1e-4,
        );
        assert!((signed_volume(&cone) - PI * 0.64 * 1.5 / 3.0).abs() < 0.05);
    }

    #[test]
    fn capsule_mesh_respects_total_height_and_outward_normals() {
        let cap = capsule_mesh(0.4, 2.0, 24);
        assert_valid_mesh(
            &cap,
            Vec3::new(-0.4, -1.0, -0.4),
            Vec3::new(0.4, 1.0, 0.4),
            1e-4,
        );
        assert!(signed_volume(&cap) > 0.8);

        let sphere_like = capsule_mesh(0.5, 0.5, 24);
        assert_valid_mesh(&sphere_like, Vec3::splat(-0.5), Vec3::splat(0.5), 1e-4);
    }

    #[test]
    fn torus_mesh_matches_bounds_and_positive_volume() {
        let mesh = torus_mesh(1.0, 0.25, 36, 20);
        assert_valid_mesh(
            &mesh,
            Vec3::new(-1.25, -0.25, -1.25),
            Vec3::new(1.25, 0.25, 1.25),
            1e-4,
        );
        let expected_vol = 2.0 * PI * PI * 1.0 * 0.25 * 0.25;
        assert!((signed_volume(&mesh) - expected_vol).abs() < 0.1);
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
        assert!(MaterialPreset::unlit([1.0, 1.0, 1.0]).unlit);
        assert!(MaterialPreset::glass([1.0, 1.0, 1.0], 0.4).blend);
        assert!(MaterialPreset::glass([1.0, 1.0, 1.0], 0.4).double_sided);
        assert!(MaterialPreset::emissive([1.0, 0.5, 0.0], 2.0).emissive[0] > 1.5);
    }
}
