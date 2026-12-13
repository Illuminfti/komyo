//! Procedural 3D splines, twist-free Bishop frames, and watertight geometry builders.
//!
//! All geometry follows Kōmyō's right-handed convention (`+Y` up, `+Z` toward viewer,
//! counterclockwise outward front faces, finite unit normals, and clean UVs). Closed
//! solids (`rounded_box_mesh`, `torus_knot_mesh`, `tube_mesh`, closed `lathe_mesh`,
//! and `extrude_polygon_mesh`) are strictly watertight (`B=0`, `NM=0`).
#![forbid(unsafe_code)]

use std::f32::consts::{FRAC_PI_2, FRAC_PI_4, TAU};

use glam::{Quat, Vec2, Vec3};

use crate::{Geometry, Vertex};

const MIN_EXTENT: f32 = 1e-4;
const KNOT_EPS: f32 = 1e-5;
const MAX_TUBE_SEGMENTS: u32 = 1024;
const MAX_RADIAL_SEGMENTS: u32 = 128;
const MAX_BEVEL_SEGMENTS: u32 = 32;
const MAX_ROUNDED_SEGMENTS: u32 = 64;
const MAX_TERRAIN_DIVISIONS: u32 = 512;
const MAX_LATHE_SEGMENTS: u32 = 512;

/// Orthonormal parallel-transport frame evaluated along a 3D curve.
///
/// Forms a right-handed basis where `tangent.cross(normal) == binormal`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CurveFrame {
    pub position: Vec3,
    pub tangent: Vec3,
    pub normal: Vec3,
    pub binormal: Vec3,
}

#[inline]
fn positive(value: f32, fallback: f32) -> f32 {
    if value.is_finite() && value > 0.0 {
        value
    } else {
        fallback
    }
}

#[inline]
fn vertex(position: Vec3, normal: Vec3, uv: [f32; 2]) -> Vertex {
    Vertex {
        position: position.to_array(),
        normal: normal.to_array(),
        uv,
        color: [1.0, 1.0, 1.0, 1.0],
    }
}

#[inline]
fn colored_vertex(position: Vec3, normal: Vec3, uv: [f32; 2], color: [f32; 4]) -> Vertex {
    Vertex {
        position: position.to_array(),
        normal: normal.to_array(),
        uv,
        color,
    }
}

#[inline]
#[allow(clippy::cast_precision_loss)]
fn usize_to_f32(value: usize) -> f32 {
    value as f32
}

#[inline]
#[allow(clippy::cast_precision_loss)]
fn u32_to_f32(value: u32) -> f32 {
    value as f32
}

#[inline]
#[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
fn floor_to_usize(value: f32) -> usize {
    value.max(0.0).floor() as usize
}

#[inline]
fn circle_sin_cos(index: u32, segments: u32) -> (f32, f32) {
    if index == 0 || index == segments {
        (0.0, 1.0)
    } else {
        (u32_to_f32(index) / u32_to_f32(segments) * TAU).sin_cos()
    }
}

#[inline]
const fn gcd_u32(mut a: u32, mut b: u32) -> u32 {
    while b != 0 {
        let r = a % b;
        a = b;
        b = r;
    }
    a
}

#[inline]
fn initial_normal_for_tangent(tangent: Vec3, up_hint: Option<Vec3>) -> Vec3 {
    let t = tangent.normalize_or(Vec3::X);
    if let Some(hint) = up_hint
        && hint.is_finite()
        && hint.length_squared() > 1e-12
    {
        let proj = hint - t * hint.dot(t);
        if proj.length_squared() > 1e-8 {
            return proj.normalize();
        }
    }
    let candidate = if t.y.abs() < 0.9 { Vec3::Y } else { Vec3::X };
    (candidate - t * candidate.dot(t)).normalize_or(Vec3::Z)
}

/// Build twist-free Bishop parallel-transport frames from sampled positions and unit tangents.
///
/// When `closed` is true, any accumulated holonomy twist around the loop is distributed
/// uniformly across segments so the final frame matches the first frame identically.
fn build_bishop_frames(
    positions: &[Vec3],
    tangents: &[Vec3],
    closed: bool,
    up_hint: Option<Vec3>,
) -> Vec<CurveFrame> {
    let count = positions.len();
    if count == 0 {
        return Vec::new();
    }

    let mut frames = Vec::with_capacity(count);
    let t0 = tangents[0].normalize_or(Vec3::X);
    let n0 = initial_normal_for_tangent(t0, up_hint);
    let b0 = t0.cross(n0).normalize_or(Vec3::Z);
    frames.push(CurveFrame {
        position: positions[0],
        tangent: t0,
        normal: n0,
        binormal: b0,
    });

    for i in 1..count {
        let prev = frames[i - 1];
        let t_curr = tangents[i].normalize_or(prev.tangent);
        let axis = prev.tangent.cross(t_curr);
        let sin_len = axis.length();
        let n_transported = if sin_len > 1e-6 {
            let dot = prev.tangent.dot(t_curr).clamp(-1.0, 1.0);
            let angle = sin_len.atan2(dot);
            Quat::from_axis_angle(axis / sin_len, angle) * prev.normal
        } else if prev.tangent.dot(t_curr) < 0.0 {
            -prev.normal
        } else {
            prev.normal
        };
        let proj_n = n_transported - t_curr * n_transported.dot(t_curr);
        let n_curr = if proj_n.length_squared() > 1e-12 {
            proj_n.normalize()
        } else {
            initial_normal_for_tangent(t_curr, Some(prev.normal))
        };
        let b_curr = t_curr.cross(n_curr).normalize_or(prev.binormal);
        frames.push(CurveFrame {
            position: positions[i],
            tangent: t_curr,
            normal: n_curr,
            binormal: b_curr,
        });
    }

    if closed && count > 2 {
        let last = frames[count - 1];
        let first = frames[0];
        let cos_err = first.normal.dot(last.normal).clamp(-1.0, 1.0);
        let sin_err = first.normal.dot(last.binormal).clamp(-1.0, 1.0);
        let delta = sin_err.atan2(cos_err);
        let denom = usize_to_f32(count - 1);
        for (i, frame) in frames.iter_mut().enumerate().take(count - 1).skip(1) {
            let (s, c) = (delta * usize_to_f32(i) / denom).sin_cos();
            let n_fixed = (frame.normal * c + frame.binormal * s).normalize_or(frame.normal);
            let b_fixed = frame.tangent.cross(n_fixed).normalize_or(frame.binormal);
            frame.normal = n_fixed;
            frame.binormal = b_fixed;
        }
        frames[count - 1] = frames[0];
    }

    frames
}

// ---------------------------------------------------------------------------
// Spline curves: CatmullRom3 & CubicBezier3
// ---------------------------------------------------------------------------

/// Centripetal Catmull-Rom 3D spline (`alpha = 0.5` default), open or closed loop.
#[derive(Debug, Clone, PartialEq)]
pub struct CatmullRom3 {
    points: Vec<Vec3>,
    closed: bool,
    alpha: f32,
}

impl CatmullRom3 {
    /// Create a centripetal (`alpha = 0.5`) Catmull-Rom spline from control points.
    ///
    /// # Errors
    /// Returns an error if any point is non-finite, or if fewer than 2 distinct points
    /// are provided for an open curve (or fewer than 3 for a closed loop).
    pub fn new(points: Vec<Vec3>, closed: bool) -> Result<Self, String> {
        Self::with_alpha(points, closed, 0.5)
    }

    /// Create a Catmull-Rom spline with a custom knot exponent `alpha` in `[0.0, 1.0]`.
    ///
    /// # Errors
    /// Returns an error if `alpha` or any control point is non-finite, or if too few
    /// distinct points remain after collapsing consecutive duplicates.
    pub fn with_alpha(points: Vec<Vec3>, closed: bool, alpha: f32) -> Result<Self, String> {
        if !alpha.is_finite() || !(0.0..=1.0).contains(&alpha) {
            return Err("CatmullRom3 alpha must be finite and in [0.0, 1.0]".into());
        }
        if points.iter().any(|p| !p.is_finite()) {
            return Err("CatmullRom3 points must all be finite".into());
        }

        let mut cleaned: Vec<Vec3> = Vec::with_capacity(points.len());
        for p in points {
            if cleaned
                .last()
                .is_none_or(|prev| prev.distance_squared(p) > 1e-12)
            {
                cleaned.push(p);
            }
        }
        if closed
            && cleaned.len() > 1
            && cleaned
                .first()
                .zip(cleaned.last())
                .is_some_and(|(a, b)| a.distance_squared(*b) <= 1e-12)
        {
            cleaned.pop();
        }

        let min_points = if closed { 3 } else { 2 };
        if cleaned.len() < min_points {
            return Err(format!(
                "CatmullRom3 requires at least {min_points} distinct points for {} curve",
                if closed { "closed" } else { "open" }
            ));
        }

        Ok(Self {
            points: cleaned,
            closed,
            alpha,
        })
    }

    /// Access the cleaned control points.
    #[must_use]
    pub fn points(&self) -> &[Vec3] {
        &self.points
    }

    /// Whether this spline forms a closed loop.
    #[must_use]
    pub const fn is_closed(&self) -> bool {
        self.closed
    }

    /// Knot parameterization exponent (`0.0` uniform, `0.5` centripetal, `1.0` chordal).
    #[must_use]
    pub const fn alpha(&self) -> f32 {
        self.alpha
    }

    fn segment_controls(&self, seg: usize) -> (Vec3, Vec3, Vec3, Vec3) {
        let n = self.points.len();
        if self.closed {
            let p0 = self.points[(seg + n - 1) % n];
            let p1 = self.points[seg % n];
            let p2 = self.points[(seg + 1) % n];
            let p3 = self.points[(seg + 2) % n];
            (p0, p1, p2, p3)
        } else {
            let p1 = self.points[seg];
            let p2 = self.points[seg + 1];
            let p0 = if seg == 0 {
                p1 + (p1 - p2)
            } else {
                self.points[seg - 1]
            };
            let p3 = if seg + 2 >= n {
                p2 + (p2 - p1)
            } else {
                self.points[seg + 2]
            };
            (p0, p1, p2, p3)
        }
    }

    fn map_param(&self, t: f32) -> (usize, f32) {
        let seg_count = if self.closed {
            self.points.len()
        } else {
            self.points.len() - 1
        };
        let norm_t = if !t.is_finite() {
            0.0
        } else if self.closed {
            t.rem_euclid(1.0)
        } else {
            t.clamp(0.0, 1.0)
        };
        if !self.closed && norm_t >= 1.0 {
            return (seg_count - 1, 1.0);
        }
        let scaled = norm_t * usize_to_f32(seg_count);
        let seg = floor_to_usize(scaled).min(seg_count - 1);
        let local_u = (scaled - usize_to_f32(seg)).clamp(0.0, 1.0);
        (seg, local_u)
    }

    fn eval_point_and_deriv(&self, t: f32) -> (Vec3, Vec3) {
        let (seg, local_u) = self.map_param(t);
        let (p0, p1, p2, p3) = self.segment_controls(seg);

        let dt01 = p0.distance(p1).powf(self.alpha).max(KNOT_EPS);
        let dt12 = p1.distance(p2).powf(self.alpha).max(KNOT_EPS);
        let dt23 = p2.distance(p3).powf(self.alpha).max(KNOT_EPS);

        let t0 = 0.0_f32;
        let t1 = dt01;
        let t2 = t1 + dt12;
        let t3 = t2 + dt23;
        let param = t1 + local_u * dt12;

        let a1 = ((t1 - param) * p0 + (param - t0) * p1) / dt01;
        let a2 = ((t2 - param) * p1 + (param - t1) * p2) / dt12;
        let a3 = ((t3 - param) * p2 + (param - t2) * p3) / dt23;

        let da1 = (p1 - p0) / dt01;
        let da2 = (p2 - p1) / dt12;
        let da3 = (p3 - p2) / dt23;

        let dt02 = t2 - t0;
        let dt13 = t3 - t1;
        let b1 = ((t2 - param) * a1 + (param - t0) * a2) / dt02;
        let b2 = ((t3 - param) * a2 + (param - t1) * a3) / dt13;

        let db1 = ((a2 - a1) + (t2 - param) * da1 + (param - t0) * da2) / dt02;
        let db2 = ((a3 - a2) + (t3 - param) * da2 + (param - t1) * da3) / dt13;

        let pos = ((t2 - param) * b1 + (param - t1) * b2) / dt12;
        let deriv = ((b2 - b1) + (t2 - param) * db1 + (param - t1) * db2) / dt12;
        let tangent = if deriv.length_squared() > 1e-12 {
            deriv.normalize()
        } else {
            (p2 - p1).normalize_or(Vec3::X)
        };
        (pos, tangent)
    }

    /// Evaluate a point on the spline at normalized parameter `t` in `[0, 1]`.
    #[must_use]
    pub fn point(&self, t: f32) -> Vec3 {
        self.eval_point_and_deriv(t).0
    }

    /// Evaluate the unit tangent vector on the spline at normalized parameter `t` in `[0, 1]`.
    #[must_use]
    pub fn tangent(&self, t: f32) -> Vec3 {
        self.eval_point_and_deriv(t).1
    }

    /// Sample `segments + 1` points uniformly in parameter space along `[0, 1]`.
    #[must_use]
    pub fn sample(&self, segments: u32) -> Vec<Vec3> {
        let segs = segments.max(1);
        let inv = 1.0 / u32_to_f32(segs);
        let mut out = Vec::with_capacity(segs as usize + 1);
        for i in 0..=segs {
            let t = if i == segs { 1.0 } else { u32_to_f32(i) * inv };
            out.push(self.point(t));
        }
        out
    }

    /// Compute `segments + 1` twist-free Bishop parallel-transport frames along the spline.
    #[must_use]
    pub fn frames(&self, segments: u32) -> Vec<CurveFrame> {
        let segs = segments.max(1);
        let inv = 1.0 / u32_to_f32(segs);
        let mut positions = Vec::with_capacity(segs as usize + 1);
        let mut tangents = Vec::with_capacity(segs as usize + 1);
        for i in 0..=segs {
            let t = if i == segs { 1.0 } else { u32_to_f32(i) * inv };
            let (p, tan) = self.eval_point_and_deriv(t);
            positions.push(p);
            tangents.push(tan);
        }
        if self.closed && positions.len() > 1 {
            positions[segs as usize] = positions[0];
            tangents[segs as usize] = tangents[0];
        }
        build_bishop_frames(&positions, &tangents, self.closed, None)
    }

    /// Approximate total arc length using `segments` chord subdivisions.
    #[must_use]
    pub fn arc_length(&self, segments: u32) -> f32 {
        let pts = self.sample(segments);
        pts.windows(2).map(|w| w[0].distance(w[1])).sum()
    }
}

/// 3D cubic Bezier curve defined by four control points.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CubicBezier3 {
    pub p0: Vec3,
    pub p1: Vec3,
    pub p2: Vec3,
    pub p3: Vec3,
}

impl CubicBezier3 {
    /// Construct a cubic Bezier curve from four control points.
    #[must_use]
    pub const fn new(p0: Vec3, p1: Vec3, p2: Vec3, p3: Vec3) -> Self {
        Self { p0, p1, p2, p3 }
    }

    /// Evaluate a point on the curve at `t` clamped to `[0, 1]`.
    #[must_use]
    pub fn point(&self, t: f32) -> Vec3 {
        let s = if t.is_finite() {
            t.clamp(0.0, 1.0)
        } else {
            0.0
        };
        let u = 1.0 - s;
        let u2 = u * u;
        let s2 = s * s;
        self.p0 * (u2 * u)
            + self.p1 * (3.0 * u2 * s)
            + self.p2 * (3.0 * u * s2)
            + self.p3 * (s2 * s)
    }

    /// Evaluate the unit tangent vector on the curve at `t` clamped to `[0, 1]`.
    #[must_use]
    pub fn tangent(&self, t: f32) -> Vec3 {
        let s = if t.is_finite() {
            t.clamp(0.0, 1.0)
        } else {
            0.0
        };
        let u = 1.0 - s;
        let d1 = (self.p1 - self.p0) * (3.0 * u * u)
            + (self.p2 - self.p1) * (6.0 * u * s)
            + (self.p3 - self.p2) * (3.0 * s * s);
        if d1.length_squared() > 1e-12 {
            return d1.normalize();
        }
        let d2 = (self.p2 - 2.0 * self.p1 + self.p0) * (6.0 * u)
            + (self.p3 - 2.0 * self.p2 + self.p1) * (6.0 * s);
        if d2.length_squared() > 1e-12 {
            let signed = if s < 0.5 { d2 } else { -d2 };
            return signed.normalize();
        }
        (self.p3 - self.p0).normalize_or(Vec3::X)
    }

    /// Sample `segments + 1` points uniformly in parameter space along `[0, 1]`.
    #[must_use]
    pub fn sample(&self, segments: u32) -> Vec<Vec3> {
        let segs = segments.max(1);
        let inv = 1.0 / u32_to_f32(segs);
        let mut out = Vec::with_capacity(segs as usize + 1);
        for i in 0..=segs {
            let t = if i == segs { 1.0 } else { u32_to_f32(i) * inv };
            out.push(self.point(t));
        }
        out
    }

    /// Compute `segments + 1` twist-free Bishop parallel-transport frames along the curve.
    #[must_use]
    pub fn frames(&self, segments: u32) -> Vec<CurveFrame> {
        let segs = segments.max(1);
        let inv = 1.0 / u32_to_f32(segs);
        let mut positions = Vec::with_capacity(segs as usize + 1);
        let mut tangents = Vec::with_capacity(segs as usize + 1);
        for i in 0..=segs {
            let t = if i == segs { 1.0 } else { u32_to_f32(i) * inv };
            positions.push(self.point(t));
            tangents.push(self.tangent(t));
        }
        build_bishop_frames(&positions, &tangents, false, None)
    }
}

// ---------------------------------------------------------------------------
// 1. Rounded box mesh (exact corner spheres, edge cylinders, flat faces)
// ---------------------------------------------------------------------------

#[derive(Clone, Copy)]
struct AxisStop {
    core: f32,
    cube: f32,
}

fn build_axis_stops(inner_half: f32, bevel_segs: u32, merge_eps: f32) -> Vec<AxisStop> {
    let segs_f = u32_to_f32(bevel_segs);
    let collapsed = inner_half <= merge_eps;
    let total = if collapsed {
        bevel_segs as usize * 2 + 1
    } else {
        bevel_segs as usize * 2 + 2
    };
    let mut stops = Vec::with_capacity(total);

    for i in 0..bevel_segs {
        let frac = u32_to_f32(bevel_segs - i) / segs_f;
        stops.push(AxisStop {
            core: if collapsed { 0.0 } else { -inner_half },
            cube: -(frac * FRAC_PI_4).tan(),
        });
    }
    if collapsed {
        stops.push(AxisStop {
            core: 0.0,
            cube: 0.0,
        });
    } else {
        stops.push(AxisStop {
            core: -inner_half,
            cube: 0.0,
        });
        stops.push(AxisStop {
            core: inner_half,
            cube: 0.0,
        });
    }
    for i in 1..=bevel_segs {
        let frac = u32_to_f32(i) / segs_f;
        stops.push(AxisStop {
            core: if collapsed { 0.0 } else { inner_half },
            cube: (frac * FRAC_PI_4).tan(),
        });
    }
    stops
}

struct RoundedBoxFaceSpec {
    right_axis: usize,
    right_rev: bool,
    up_axis: usize,
    up_rev: bool,
    out_axis: usize,
    out_sign: f32,
}

#[allow(clippy::too_many_arguments)]
fn emit_rounded_box_face(
    spec: &RoundedBoxFaceSpec,
    stops: &[Vec<AxisStop>; 3],
    inner: [f32; 3],
    outer: [f32; 3],
    radius: f32,
    vertices: &mut Vec<Vertex>,
    indices: &mut Vec<u32>,
) {
    let u_stops = &stops[spec.right_axis];
    let v_stops = &stops[spec.up_axis];
    let cols = u_stops.len();
    let rows = v_stops.len();
    let out_stop = AxisStop {
        core: spec.out_sign * inner[spec.out_axis],
        cube: spec.out_sign,
    };

    let inv_right_ext = 0.5 / outer[spec.right_axis].max(MIN_EXTENT);
    let inv_up_ext = 0.5 / outer[spec.up_axis].max(MIN_EXTENT);
    let u_sign = if spec.right_rev { -1.0 } else { 1.0 };
    let v_sign = if spec.up_rev { -1.0 } else { 1.0 };
    let base = u32::try_from(vertices.len()).unwrap_or(0);

    for row in 0..rows {
        let sv = if spec.up_rev {
            v_stops[rows - 1 - row]
        } else {
            v_stops[row]
        };
        for col in 0..cols {
            let su = if spec.right_rev {
                u_stops[cols - 1 - col]
            } else {
                u_stops[col]
            };

            let mut core = [0.0_f32; 3];
            let mut cube = [0.0_f32; 3];
            core[spec.right_axis] = su.core;
            core[spec.up_axis] = sv.core;
            core[spec.out_axis] = out_stop.core;
            cube[spec.right_axis] = su.cube;
            cube[spec.up_axis] = sv.cube;
            cube[spec.out_axis] = out_stop.cube;

            let normal = Vec3::from_array(cube).normalize();
            let pos = Vec3::from_array(core) + normal * radius;
            let u = 0.5 + pos[spec.right_axis] * u_sign * inv_right_ext;
            let v = 0.5 - pos[spec.up_axis] * v_sign * inv_up_ext;
            vertices.push(vertex(pos, normal, [u, v]));
        }
    }

    let stride = u32::try_from(cols).unwrap_or(0);
    for row in 0..u32::try_from(rows.saturating_sub(1)).unwrap_or(0) {
        let r0 = base + row * stride;
        let r1 = r0 + stride;
        for col in 0..u32::try_from(cols.saturating_sub(1)).unwrap_or(0) {
            let v00 = r0 + col;
            let v10 = r0 + col + 1;
            let v11 = r1 + col + 1;
            let v01 = r1 + col;
            indices.extend([v00, v10, v11, v00, v11, v01]);
        }
    }
}

/// Build a strictly watertight rounded box centered at the origin with exact corner
/// spheres, edge cylinders, and flat faces.
#[must_use]
pub fn rounded_box_mesh(size: [f32; 3], radius: f32, segments: u32) -> Geometry {
    let hx = positive(size[0], MIN_EXTENT) * 0.5;
    let hy = positive(size[1], MIN_EXTENT) * 0.5;
    let hz = positive(size[2], MIN_EXTENT) * 0.5;

    let min_half = hx.min(hy).min(hz);
    let max_half = hx.max(hy).max(hz);
    if !radius.is_finite() || radius <= MIN_EXTENT * 0.1 {
        return crate::primitives::box_mesh(size);
    }

    let r = radius.min(min_half);
    let bevel_segs = segments.clamp(1, MAX_ROUNDED_SEGMENTS);
    let merge_eps = 1e-4_f32.max(max_half * 1e-4);

    let raw_inner = [(hx - r).max(0.0), (hy - r).max(0.0), (hz - r).max(0.0)];
    let inner = raw_inner.map(|v| if v <= merge_eps { 0.0 } else { v });
    let outer = [inner[0] + r, inner[1] + r, inner[2] + r];
    let stops = [
        build_axis_stops(inner[0], bevel_segs, merge_eps),
        build_axis_stops(inner[1], bevel_segs, merge_eps),
        build_axis_stops(inner[2], bevel_segs, merge_eps),
    ];

    let faces = [
        // +Z: right=+X, up=+Y
        RoundedBoxFaceSpec {
            right_axis: 0,
            right_rev: false,
            up_axis: 1,
            up_rev: false,
            out_axis: 2,
            out_sign: 1.0,
        },
        // -Z: right=-X, up=+Y
        RoundedBoxFaceSpec {
            right_axis: 0,
            right_rev: true,
            up_axis: 1,
            up_rev: false,
            out_axis: 2,
            out_sign: -1.0,
        },
        // +X: right=-Z, up=+Y
        RoundedBoxFaceSpec {
            right_axis: 2,
            right_rev: true,
            up_axis: 1,
            up_rev: false,
            out_axis: 0,
            out_sign: 1.0,
        },
        // -X: right=+Z, up=+Y
        RoundedBoxFaceSpec {
            right_axis: 2,
            right_rev: false,
            up_axis: 1,
            up_rev: false,
            out_axis: 0,
            out_sign: -1.0,
        },
        // +Y: right=+X, up=-Z
        RoundedBoxFaceSpec {
            right_axis: 0,
            right_rev: false,
            up_axis: 2,
            up_rev: true,
            out_axis: 1,
            out_sign: 1.0,
        },
        // -Y: right=+X, up=+Z
        RoundedBoxFaceSpec {
            right_axis: 0,
            right_rev: false,
            up_axis: 2,
            up_rev: false,
            out_axis: 1,
            out_sign: -1.0,
        },
    ];

    let est_side = bevel_segs as usize * 2 + 2;
    let mut vertices = Vec::with_capacity(6 * est_side * est_side);
    let mut indices = Vec::with_capacity(6 * est_side * est_side * 6);
    for face in &faces {
        emit_rounded_box_face(face, &stops, inner, outer, r, &mut vertices, &mut indices);
    }

    Geometry { vertices, indices }
}

// ---------------------------------------------------------------------------
// 2 & 3. Torus knot and Catmull-Rom tube (Bishop-frame sweeps)
// ---------------------------------------------------------------------------

fn push_tube_cap(
    frame: &CurveFrame,
    radius: f32,
    radial_segs: u32,
    is_end: bool,
    vertices: &mut Vec<Vertex>,
    indices: &mut Vec<u32>,
) {
    let normal = if is_end {
        frame.tangent
    } else {
        -frame.tangent
    };
    let center = u32::try_from(vertices.len()).unwrap_or(0);
    vertices.push(vertex(frame.position, normal, [0.5, 0.5]));
    let rim = u32::try_from(vertices.len()).unwrap_or(0);
    for j in 0..=radial_segs {
        let (sin_p, cos_p) = circle_sin_cos(j, radial_segs);
        let offset = (frame.normal * cos_p + frame.binormal * sin_p) * radius;
        let uv = [0.5 + 0.5 * cos_p, 0.5 + 0.5 * sin_p];
        vertices.push(vertex(frame.position + offset, normal, uv));
    }
    for j in 0..radial_segs {
        if is_end {
            indices.extend([center, rim + j, rim + j + 1]);
        } else {
            indices.extend([center, rim + j + 1, rim + j]);
        }
    }
}

fn sweep_tube_frames(
    frames: &[CurveFrame],
    radius: f32,
    radial_segs: u32,
    closed: bool,
) -> Geometry {
    let ring_count = frames.len();
    let ring_stride = radial_segs + 1;
    let cap_verts = if closed {
        0
    } else {
        2 * (radial_segs as usize + 2)
    };
    let cap_inds = if closed {
        0
    } else {
        2 * radial_segs as usize * 3
    };

    let mut vertices = Vec::with_capacity(ring_count * ring_stride as usize + cap_verts);
    let mut indices =
        Vec::with_capacity(ring_count.saturating_sub(1) * radial_segs as usize * 6 + cap_inds);

    let inv_rings = 1.0 / usize_to_f32(ring_count.saturating_sub(1).max(1));
    let inv_rad = 1.0 / u32_to_f32(radial_segs);

    for (i, frame) in frames.iter().enumerate() {
        let u = usize_to_f32(i) * inv_rings;
        for j in 0..=radial_segs {
            let v = u32_to_f32(j) * inv_rad;
            let (sin_p, cos_p) = circle_sin_cos(j, radial_segs);
            let out_dir = (frame.normal * cos_p + frame.binormal * sin_p).normalize();
            let pos = frame.position + out_dir * radius;
            vertices.push(vertex(pos, out_dir, [u, v]));
        }
    }

    for i in 0..u32::try_from(ring_count.saturating_sub(1)).unwrap_or(0) {
        let row0 = i * ring_stride;
        let row1 = (i + 1) * ring_stride;
        for j in 0..radial_segs {
            let a = row0 + j;
            let b = row1 + j;
            let c = row1 + j + 1;
            let d = row0 + j + 1;
            indices.extend([a, d, c, a, c, b]);
        }
    }

    if !closed && ring_count >= 2 {
        push_tube_cap(
            &frames[0],
            radius,
            radial_segs,
            false,
            &mut vertices,
            &mut indices,
        );
        push_tube_cap(
            &frames[ring_count - 1],
            radius,
            radial_segs,
            true,
            &mut vertices,
            &mut indices,
        );
    }

    Geometry { vertices, indices }
}

/// Build a strictly watertight `(p, q)` torus knot centered at the origin with `+Y`
/// symmetry axis, using closed holonomy-corrected Bishop parallel-transport frames.
#[must_use]
pub fn torus_knot_mesh(
    p: u32,
    q: u32,
    radius: f32,
    tube: f32,
    tubular_segments: u32,
    radial_segments: u32,
) -> Geometry {
    let raw_p = p.max(1);
    let raw_q = q.max(1);
    let divisor = gcd_u32(raw_p, raw_q).max(1);
    let pf = u32_to_f32(raw_p / divisor);
    let qf = u32_to_f32(raw_q / divisor);

    let r = positive(radius, 0.5);
    let tube_r = positive(tube, MIN_EXTENT);
    let tub_segs = tubular_segments.clamp(8, MAX_TUBE_SEGMENTS);
    let rad_segs = radial_segments.clamp(3, MAX_RADIAL_SEGMENTS);
    let inv_tub = 1.0 / u32_to_f32(tub_segs);

    let mut positions = Vec::with_capacity(tub_segs as usize + 1);
    let mut tangents = Vec::with_capacity(tub_segs as usize + 1);

    for i in 0..=tub_segs {
        let u = if i == tub_segs {
            0.0
        } else {
            u32_to_f32(i) * inv_tub * TAU
        };
        let (sin_p, cos_p) = (pf * u).sin_cos();
        let (sin_q, cos_q) = (qf * u).sin_cos();

        let cs = 0.5 * (2.0 + cos_q);
        let d_cs = -0.5 * qf * sin_q;

        let pos = Vec3::new(r * cs * cos_p, r * 0.5 * sin_q, r * cs * sin_p);
        let deriv = Vec3::new(
            r * (d_cs * cos_p - cs * pf * sin_p),
            r * 0.5 * qf * cos_q,
            r * (d_cs * sin_p + cs * pf * cos_p),
        );
        positions.push(pos);
        tangents.push(deriv.normalize_or(Vec3::X));
    }

    let frames = build_bishop_frames(&positions, &tangents, true, None);
    sweep_tube_frames(&frames, tube_r, rad_segs, true)
}

/// Sweep a circular cross-section along a centripetal Catmull-Rom spline using twist-free
/// Bishop frames. Adds clean flat end caps when `closed == false` so both open and closed
/// tubes are strictly watertight.
///
/// # Errors
/// Returns an error if `radius` is non-finite or non-positive, or if `points` cannot form
/// a valid [`CatmullRom3`] spline.
pub fn tube_mesh(
    points: &[Vec3],
    radius: f32,
    tubular_segments: u32,
    radial_segments: u32,
    closed: bool,
) -> Result<Geometry, String> {
    if !radius.is_finite() || radius <= 0.0 {
        return Err("tube radius must be finite and positive".into());
    }
    let curve = CatmullRom3::new(points.to_vec(), closed)?;
    let min_tub = if closed { 3 } else { 2 };
    let tub_segs = tubular_segments.clamp(min_tub, MAX_TUBE_SEGMENTS);
    let rad_segs = radial_segments.clamp(3, MAX_RADIAL_SEGMENTS);
    let frames = curve.frames(tub_segs);
    Ok(sweep_tube_frames(&frames, radius, rad_segs, closed))
}

// ---------------------------------------------------------------------------
// 4. Lathe mesh (2D (radius, y) profile revolution with seam & pole handling)
// ---------------------------------------------------------------------------

struct LatheRing {
    radius: f32,
    y: f32,
    nr: f32,
    ny: f32,
    v: f32,
    pole: bool,
}

fn clean_lathe_profile(profile_rz: &[[f32; 2]]) -> Result<Vec<[f32; 2]>, String> {
    if profile_rz.len() < 2 {
        return Err("lathe profile requires at least 2 points".into());
    }
    let mut cleaned: Vec<[f32; 2]> = Vec::with_capacity(profile_rz.len());
    for &[raw_r, y] in profile_rz {
        if !raw_r.is_finite() || !y.is_finite() {
            return Err("lathe profile points must be finite".into());
        }
        if raw_r < -1e-6 {
            return Err("lathe profile radius must be non-negative".into());
        }
        let r = if raw_r <= 1e-6 { 0.0 } else { raw_r };
        if cleaned.last().is_none_or(|prev| {
            let dr = r - prev[0];
            let dy = y - prev[1];
            dr * dr + dy * dy > 1e-12
        }) {
            cleaned.push([r, y]);
        }
    }
    if cleaned.len() < 2 {
        return Err("lathe profile requires at least 2 distinct points".into());
    }
    if cleaned.iter().all(|p| p[0] <= 1e-6) {
        return Err("lathe profile must have at least one point with positive radius".into());
    }
    Ok(cleaned)
}

fn orient_lathe_profile(profile: &mut [[f32; 2]]) {
    let mut vol_score = 0.0_f64;
    for pair in profile.windows(2) {
        let ra = f64::from(pair[0][0]);
        let ya = f64::from(pair[0][1]);
        let rb = f64::from(pair[1][0]);
        let yb = f64::from(pair[1][1]);
        vol_score += (ya - yb) * (ra * ra + ra * rb + rb * rb);
    }
    let first = profile[0];
    let last = profile[profile.len() - 1];
    let should_reverse = if vol_score.abs() > 1e-12 {
        vol_score < 0.0
    } else {
        last[0] < first[0]
    };
    if should_reverse {
        profile.reverse();
    }
}

fn build_lathe_rings(pts: &[[f32; 2]]) -> Vec<(LatheRing, LatheRing)> {
    let seg_count = pts.len() - 1;
    let mut arc_v = Vec::with_capacity(pts.len());
    arc_v.push(0.0_f32);
    let mut total_len = 0.0_f32;
    for pair in pts.windows(2) {
        let dr = pair[1][0] - pair[0][0];
        let dy = pair[1][1] - pair[0][1];
        total_len += dr.hypot(dy);
        arc_v.push(total_len);
    }
    let inv_len = if total_len > 1e-12 {
        1.0 / total_len
    } else {
        1.0
    };
    for v in &mut arc_v {
        *v *= inv_len;
    }

    let mut seg_normals = Vec::with_capacity(seg_count);
    for pair in pts.windows(2) {
        let dr = pair[1][0] - pair[0][0];
        let dy = pair[1][1] - pair[0][1];
        let n = Vec2::new(-dy, dr).normalize_or(Vec2::X);
        seg_normals.push(n);
    }

    let is_loop = pts.len() >= 4
        && pts[0][0] > 1e-6
        && (pts[0][0] - pts[seg_count][0]).hypot(pts[0][1] - pts[seg_count][1]) <= 1e-5;

    let mut pairs = Vec::with_capacity(seg_count);
    for k in 0..seg_count {
        let n_curr = seg_normals[k];
        let start_pole = pts[k][0] <= 1e-6;
        let end_pole = pts[k + 1][0] <= 1e-6;
        if start_pole && end_pole {
            continue;
        }

        let n_start = if start_pole {
            Vec2::new(0.0, 1.0)
        } else if k > 0 && n_curr.dot(seg_normals[k - 1]) >= 0.5 {
            (n_curr + seg_normals[k - 1]).normalize_or(n_curr)
        } else if k == 0 && is_loop && n_curr.dot(seg_normals[seg_count - 1]) >= 0.5 {
            (n_curr + seg_normals[seg_count - 1]).normalize_or(n_curr)
        } else {
            n_curr
        };

        let n_end = if end_pole {
            Vec2::new(0.0, -1.0)
        } else if k + 1 < seg_count && n_curr.dot(seg_normals[k + 1]) >= 0.5 {
            (n_curr + seg_normals[k + 1]).normalize_or(n_curr)
        } else if k + 1 == seg_count && is_loop && n_curr.dot(seg_normals[0]) >= 0.5 {
            (n_curr + seg_normals[0]).normalize_or(n_curr)
        } else {
            n_curr
        };

        let top = LatheRing {
            radius: pts[k][0],
            y: pts[k][1],
            nr: n_start.x,
            ny: n_start.y,
            v: arc_v[k],
            pole: start_pole,
        };
        let bot = LatheRing {
            radius: pts[k + 1][0],
            y: pts[k + 1][1],
            nr: n_end.x,
            ny: n_end.y,
            v: arc_v[k + 1],
            pole: end_pole,
        };
        pairs.push((top, bot));
    }
    pairs
}

fn push_lathe_ring(ring: &LatheRing, segs: u32, vertices: &mut Vec<Vertex>) -> u32 {
    let start = u32::try_from(vertices.len()).unwrap_or(0);
    let segs_f = u32_to_f32(segs);
    if ring.pole {
        let pos = Vec3::new(0.0, ring.y, 0.0);
        let normal = Vec3::new(0.0, ring.ny, 0.0);
        for s in 0..segs {
            let u = (u32_to_f32(s) + 0.5) / segs_f;
            vertices.push(vertex(pos, normal, [u, ring.v]));
        }
    } else {
        for s in 0..=segs {
            let u = u32_to_f32(s) / segs_f;
            let (sin_t, cos_t) = circle_sin_cos(s, segs);
            let pos = Vec3::new(ring.radius * sin_t, ring.y, ring.radius * cos_t);
            let normal = Vec3::new(ring.nr * sin_t, ring.ny, ring.nr * cos_t).normalize_or(Vec3::Y);
            vertices.push(vertex(pos, normal, [u, ring.v]));
        }
    }
    start
}

/// Revolve a 2D `(radius, y)` profile around the `+Y` axis with exact seam closure,
/// automatic outward winding, crease-aware normals, and clean pole fans.
///
/// Closed profiles (endpoints on the axis `radius == 0`, or closed loops `first == last`)
/// produce strictly watertight meshes (`B=0`, `NM=0`).
///
/// # Errors
/// Returns an error if fewer than 2 distinct finite points are provided, any radius is
/// negative, or all profile radii are zero.
pub fn lathe_mesh(profile_rz: &[[f32; 2]], segments: u32) -> Result<Geometry, String> {
    let mut cleaned = clean_lathe_profile(profile_rz)?;
    orient_lathe_profile(&mut cleaned);
    let segs = segments.clamp(3, MAX_LATHE_SEGMENTS);
    let bands = build_lathe_rings(&cleaned);
    if bands.is_empty() {
        return Err("lathe profile produced no valid segments".into());
    }

    let mut vertices = Vec::with_capacity(bands.len() * 2 * (segs as usize + 1));
    let mut indices = Vec::with_capacity(bands.len() * segs as usize * 6);

    for (top, bot) in &bands {
        let top_start = push_lathe_ring(top, segs, &mut vertices);
        let bot_start = push_lathe_ring(bot, segs, &mut vertices);
        if top.pole && !bot.pole {
            for s in 0..segs {
                indices.extend([top_start + s, bot_start + s, bot_start + s + 1]);
            }
        } else if !top.pole && bot.pole {
            for s in 0..segs {
                indices.extend([top_start + s, bot_start + s, top_start + s + 1]);
            }
        } else if !top.pole && !bot.pole {
            for s in 0..segs {
                let t0 = top_start + s;
                let b0 = bot_start + s;
                let b1 = bot_start + s + 1;
                let t1 = top_start + s + 1;
                indices.extend([t0, b0, b1, t0, b1, t1]);
            }
        }
    }

    Ok(Geometry { vertices, indices })
}

// ---------------------------------------------------------------------------
// 5. Extruded 2D polygon mesh (concave ear-clipping + beveled front/back caps)
// ---------------------------------------------------------------------------

#[inline]
fn cross2(a: Vec2, b: Vec2) -> f32 {
    a.x * b.y - a.y * b.x
}

fn polygon_signed_area2(poly: &[Vec2]) -> f32 {
    let n = poly.len();
    let mut sum = 0.0_f64;
    for i in 0..n {
        let a = poly[i];
        let b = poly[(i + 1) % n];
        sum += f64::from(a.x) * f64::from(b.y) - f64::from(b.x) * f64::from(a.y);
    }
    #[allow(clippy::cast_possible_truncation)]
    {
        sum as f32
    }
}

fn clean_polygon_2d(points_2d: &[[f32; 2]]) -> Result<Vec<Vec2>, String> {
    if points_2d.len() < 3 {
        return Err("extrude polygon requires at least 3 points".into());
    }
    let mut raw: Vec<Vec2> = Vec::with_capacity(points_2d.len());
    for &[x, y] in points_2d {
        if !x.is_finite() || !y.is_finite() {
            return Err("extrude polygon points must be finite".into());
        }
        let p = Vec2::new(x, y);
        if raw
            .last()
            .is_none_or(|prev| prev.distance_squared(p) > 1e-12)
        {
            raw.push(p);
        }
    }
    if raw.len() > 1
        && raw
            .first()
            .zip(raw.last())
            .is_some_and(|(a, b)| a.distance_squared(*b) <= 1e-12)
    {
        raw.pop();
    }

    // Remove redundant strictly collinear interior vertices on straight edges.
    let mut cleaned = Vec::with_capacity(raw.len());
    let m = raw.len();
    for i in 0..m {
        let prev = raw[(i + m - 1) % m];
        let curr = raw[i];
        let next = raw[(i + 1) % m];
        let d_prev = (prev - curr).normalize_or_zero();
        let d_next = (next - curr).normalize_or_zero();
        let collinear_straight = cross2(d_prev, d_next).abs() <= 1e-6 && d_prev.dot(d_next) < -0.99;
        if !collinear_straight {
            cleaned.push(curr);
        }
    }

    if cleaned.len() < 3 {
        return Err("extrude polygon requires at least 3 non-collinear points".into());
    }
    let area2 = polygon_signed_area2(&cleaned);
    if area2.abs() <= 1e-10 {
        return Err("extrude polygon has zero area".into());
    }
    if area2 < 0.0 {
        cleaned.reverse();
    }
    Ok(cleaned)
}

fn segments_intersect_2d(a0: Vec2, a1: Vec2, b0: Vec2, b1: Vec2) -> bool {
    let dir_a = a1 - a0;
    let dir_b = b1 - b0;
    let denom = cross2(dir_a, dir_b);
    if denom.abs() <= 1e-12 {
        return false;
    }
    let delta = b0 - a0;
    let t_a = cross2(delta, dir_b) / denom;
    let t_b = cross2(delta, dir_a) / denom;
    (0.0..=1.0).contains(&t_a) && (0.0..=1.0).contains(&t_b)
}

fn polygon_is_simple_ccw(poly: &[Vec2]) -> bool {
    let n = poly.len();
    if n < 3 || polygon_signed_area2(poly) <= 1e-8 {
        return false;
    }
    for i in 0..n {
        let a = poly[i];
        let b = poly[(i + 1) % n];
        if a.distance_squared(b) <= 1e-10 {
            return false;
        }
        for j in (i + 2)..n {
            if i == 0 && j == n - 1 {
                continue;
            }
            if segments_intersect_2d(a, b, poly[j], poly[(j + 1) % n]) {
                return false;
            }
        }
    }
    true
}

fn compute_inward_miters(poly: &[Vec2]) -> Vec<Vec2> {
    let n = poly.len();
    let mut miters = Vec::with_capacity(n);
    for i in 0..n {
        let prev = poly[(i + n - 1) % n];
        let curr = poly[i];
        let next = poly[(i + 1) % n];
        let e_prev = (curr - prev).normalize_or(Vec2::X);
        let e_next = (next - curr).normalize_or(Vec2::X);
        let n_prev = Vec2::new(-e_prev.y, e_prev.x);
        let n_next = Vec2::new(-e_next.y, e_next.x);
        let denom = 1.0 + n_prev.dot(n_next);
        let mut miter = if denom > 1e-4 {
            (n_prev + n_next) / denom
        } else {
            (n_prev + n_next).normalize_or(n_prev)
        };
        let len = miter.length();
        if len > 4.0 {
            miter *= 4.0 / len;
        }
        miters.push(miter);
    }
    miters
}

fn safe_bevel_inset(poly: &[Vec2], miters: &[Vec2], requested: f32) -> f32 {
    if requested <= 1e-6 {
        return 0.0;
    }
    let n = poly.len();
    let mut limit = requested;
    for i in 0..n {
        let next = (i + 1) % n;
        let edge = poly[next] - poly[i];
        let edge_len = edge.length();
        if edge_len <= 1e-6 {
            return 0.0;
        }
        let dir = edge / edge_len;
        let shrink_rate = -(miters[next] - miters[i]).dot(dir);
        if shrink_rate > 1e-6 {
            limit = limit.min(0.45 * edge_len / shrink_rate);
        }
    }

    let mut inset = limit;
    for _ in 0..16 {
        if inset <= 1e-6 {
            return 0.0;
        }
        let candidate: Vec<Vec2> = poly
            .iter()
            .zip(miters)
            .map(|(&p, &m)| p + m * inset)
            .collect();
        if polygon_is_simple_ccw(&candidate) {
            return inset;
        }
        inset *= 0.5;
    }
    0.0
}

fn point_in_triangle_2d(p: Vec2, a: Vec2, b: Vec2, c: Vec2) -> bool {
    let eps = -1e-9_f32;
    cross2(b - a, p - a) >= eps && cross2(c - b, p - b) >= eps && cross2(a - c, p - c) >= eps
}

fn ear_clip_triangulate(poly: &[Vec2]) -> Result<Vec<[usize; 3]>, String> {
    let vert_count = poly.len();
    if vert_count < 3 {
        return Err("triangulation requires at least 3 vertices".into());
    }
    let mut rem: Vec<usize> = (0..vert_count).collect();
    let mut tris = Vec::with_capacity(vert_count - 2);

    while rem.len() > 3 {
        let active_len = rem.len();
        let mut best: Option<(usize, f32)> = None;

        for idx in 0..active_len {
            let prev = rem[(idx + active_len - 1) % active_len];
            let curr = rem[idx];
            let next = rem[(idx + 1) % active_len];
            let p_prev = poly[prev];
            let p_curr = poly[curr];
            let p_next = poly[next];
            let area2 = cross2(p_curr - p_prev, p_next - p_prev);
            if area2 <= 1e-10 {
                continue;
            }
            let mut blocked = false;
            for (k_pos, &vi) in rem.iter().enumerate() {
                if k_pos == (idx + active_len - 1) % active_len
                    || k_pos == idx
                    || k_pos == (idx + 1) % active_len
                {
                    continue;
                }
                if point_in_triangle_2d(poly[vi], p_prev, p_curr, p_next) {
                    blocked = true;
                    break;
                }
            }
            if !blocked {
                let perim_sq = p_prev.distance_squared(p_curr)
                    + p_curr.distance_squared(p_next)
                    + p_next.distance_squared(p_prev);
                let quality = area2 / perim_sq.max(1e-12);
                if best.is_none_or(|(_, q)| quality > q) {
                    best = Some((idx, quality));
                }
            }
        }

        let Some((ear_pos, _)) = best else {
            return Err("polygon is self-intersecting or invalid for ear-clipping".into());
        };
        let prev = rem[(ear_pos + active_len - 1) % active_len];
        let curr = rem[ear_pos];
        let next = rem[(ear_pos + 1) % active_len];
        tris.push([prev, curr, next]);
        rem.remove(ear_pos);
    }

    if rem.len() == 3 {
        let p0 = poly[rem[0]];
        let p1 = poly[rem[1]];
        let p2 = poly[rem[2]];
        if cross2(p1 - p0, p2 - p0) > 1e-12 {
            tris.push([rem[0], rem[1], rem[2]]);
        }
    }

    if tris.is_empty() {
        return Err("polygon triangulation produced no triangles".into());
    }
    Ok(tris)
}

#[derive(Clone, Copy)]
struct ExtrudeRingSpec {
    inset: f32,
    z: f32,
    n_out: f32,
    n_z: f32,
    v: f32,
}

fn build_extrude_ring_specs(
    half_z: f32,
    bevel_inset: f32,
    bevel_z: f32,
    bevel_segs: u32,
) -> Vec<ExtrudeRingSpec> {
    if bevel_inset <= 1e-6 || bevel_segs == 0 {
        return vec![
            ExtrudeRingSpec {
                inset: 0.0,
                z: -half_z,
                n_out: 1.0,
                n_z: 0.0,
                v: 0.0,
            },
            ExtrudeRingSpec {
                inset: 0.0,
                z: half_z,
                n_out: 1.0,
                n_z: 0.0,
                v: 1.0,
            },
        ];
    }

    let flat_half_z = half_z - bevel_z;
    let total_rings = bevel_segs as usize * 2 + 2;
    let mut rings = Vec::with_capacity(total_rings);
    let segs_f = u32_to_f32(bevel_segs);

    // Back bevel: k = 0..=bevel_segs
    for k in 0..=bevel_segs {
        let phi = (u32_to_f32(k) / segs_f) * FRAC_PI_2;
        let (sin_p, cos_p) = phi.sin_cos();
        let n_vec = Vec2::new(bevel_z * sin_p, -bevel_inset * cos_p).normalize_or(Vec2::X);
        let z = -flat_half_z - bevel_z * cos_p;
        rings.push(ExtrudeRingSpec {
            inset: bevel_inset * (1.0 - sin_p),
            z,
            n_out: n_vec.x,
            n_z: n_vec.y,
            v: (z + half_z) / (2.0 * half_z),
        });
    }
    // Front bevel: k = 0..=bevel_segs
    for k in 0..=bevel_segs {
        let phi = (u32_to_f32(k) / segs_f) * FRAC_PI_2;
        let (sin_p, cos_p) = phi.sin_cos();
        let n_vec = Vec2::new(bevel_z * cos_p, bevel_inset * sin_p).normalize_or(Vec2::X);
        let z = flat_half_z + bevel_z * sin_p;
        rings.push(ExtrudeRingSpec {
            inset: bevel_inset * (1.0 - cos_p),
            z,
            n_out: n_vec.x,
            n_z: n_vec.y,
            v: (z + half_z) / (2.0 * half_z),
        });
    }
    rings
}

#[allow(clippy::too_many_arguments)]
fn emit_extrude_walls(
    poly: &[Vec2],
    miters: &[Vec2],
    rings: &[ExtrudeRingSpec],
    flat_chamfer: bool,
    vertices: &mut Vec<Vertex>,
    indices: &mut Vec<u32>,
) {
    let vert_count = poly.len();
    let mut u_acc = 0.0_f32;
    let total_perim: f32 = (0..vert_count)
        .map(|i| poly[i].distance(poly[(i + 1) % vert_count]))
        .sum();
    let inv_perim = if total_perim > 1e-12 {
        1.0 / total_perim
    } else {
        1.0
    };

    for i in 0..vert_count {
        let next = (i + 1) % vert_count;
        let p0 = poly[i];
        let p1 = poly[next];
        let edge_len = p0.distance(p1);
        let u0 = u_acc * inv_perim;
        u_acc += edge_len;
        let u1 = u_acc * inv_perim;

        let edge_dir = (p1 - p0).normalize_or(Vec2::X);
        let out_2d = Vec2::new(edge_dir.y, -edge_dir.x);

        if flat_chamfer {
            for pair in rings.windows(2) {
                let r0 = pair[0];
                let r1 = pair[1];
                let q0 = p0 + miters[i] * r0.inset;
                let q1 = p1 + miters[next] * r0.inset;
                let q2 = p1 + miters[next] * r1.inset;
                let q3 = p0 + miters[i] * r1.inset;
                let pa = Vec3::new(q0.x, q0.y, r0.z);
                let pb = Vec3::new(q1.x, q1.y, r0.z);
                let pc = Vec3::new(q2.x, q2.y, r1.z);
                let pd = Vec3::new(q3.x, q3.y, r1.z);
                let normal = (pb - pa)
                    .cross(pc - pa)
                    .normalize_or(Vec3::new(out_2d.x, out_2d.y, 0.0));
                let base = u32::try_from(vertices.len()).unwrap_or(0);
                vertices.push(vertex(pa, normal, [u0, r0.v]));
                vertices.push(vertex(pb, normal, [u1, r0.v]));
                vertices.push(vertex(pc, normal, [u1, r1.v]));
                vertices.push(vertex(pd, normal, [u0, r1.v]));
                indices.extend([base, base + 1, base + 2, base, base + 2, base + 3]);
            }
        } else {
            let base = u32::try_from(vertices.len()).unwrap_or(0);
            for ring in rings {
                let q0 = p0 + miters[i] * ring.inset;
                let q1 = p1 + miters[next] * ring.inset;
                let normal =
                    Vec3::new(out_2d.x * ring.n_out, out_2d.y * ring.n_out, ring.n_z).normalize();
                vertices.push(vertex(Vec3::new(q0.x, q0.y, ring.z), normal, [u0, ring.v]));
                vertices.push(vertex(Vec3::new(q1.x, q1.y, ring.z), normal, [u1, ring.v]));
            }
            for r in 0..u32::try_from(rings.len().saturating_sub(1)).unwrap_or(0) {
                let va = base + r * 2;
                let vb = va + 1;
                let vd = va + 2;
                let vc = va + 3;
                indices.extend([va, vb, vc, va, vc, vd]);
            }
        }
    }
}

/// Extrude a simple 2D polygon (convex or concave) along `Z` centered at the origin,
/// with optional miter-safe front and back bevels. Produces a strictly watertight solid.
///
/// # Errors
/// Returns an error if `depth` is non-positive or non-finite, `bevel_size` is negative
/// or non-finite, or `points_2d` does not define a valid simple non-degenerate polygon.
pub fn extrude_polygon_mesh(
    points_2d: &[[f32; 2]],
    depth: f32,
    bevel_size: f32,
    bevel_segments: u32,
) -> Result<Geometry, String> {
    if !depth.is_finite() || depth <= 0.0 {
        return Err("extrude depth must be finite and positive".into());
    }
    if !bevel_size.is_finite() || bevel_size < 0.0 {
        return Err("extrude bevel_size must be finite and non-negative".into());
    }

    let poly = clean_polygon_2d(points_2d)?;
    if !polygon_is_simple_ccw(&poly) {
        return Err("extrude polygon must be simple (non-self-intersecting)".into());
    }

    let mut min_xy = Vec2::splat(f32::INFINITY);
    let mut max_xy = Vec2::splat(f32::NEG_INFINITY);
    for &p in &poly {
        min_xy = min_xy.min(p);
        max_xy = max_xy.max(p);
    }
    let span = (max_xy - min_xy).max(Vec2::splat(MIN_EXTENT));
    let max_extent = span.x.max(span.y).max(depth);
    let min_bevel_step = 2e-5_f32.max(max_extent * 2e-5);

    let half_z = depth * 0.5;
    let miters = compute_inward_miters(&poly);
    let b_segs = if bevel_size > min_bevel_step && bevel_segments > 0 {
        bevel_segments.clamp(1, MAX_BEVEL_SEGMENTS)
    } else {
        0
    };
    let eff_inset = if b_segs > 0 {
        let raw_inset = safe_bevel_inset(&poly, &miters, bevel_size);
        if raw_inset > min_bevel_step {
            raw_inset
        } else {
            0.0
        }
    } else {
        0.0
    };
    let bevel_z = eff_inset.min(half_z * 0.45);
    let active_segs = if eff_inset > min_bevel_step && bevel_z > min_bevel_step {
        let max_by_step = floor_to_usize((eff_inset.min(bevel_z) / min_bevel_step).min(32.0));
        let capped = u32::try_from(max_by_step).unwrap_or(1).max(1);
        b_segs.min(capped)
    } else {
        0
    };
    let final_inset = if active_segs > 0 { eff_inset } else { 0.0 };

    let cap_poly: Vec<Vec2> = poly
        .iter()
        .zip(&miters)
        .map(|(&p, &m)| p + m * final_inset)
        .collect();
    let cap_tris = ear_clip_triangulate(&cap_poly)?;

    let rings = build_extrude_ring_specs(half_z, final_inset, bevel_z, active_segs);
    let flat_chamfer = active_segs <= 1;

    let mut vertices = Vec::with_capacity(poly.len() * (rings.len() * 2 + 2));
    let mut indices = Vec::with_capacity(poly.len() * rings.len() * 6 + cap_tris.len() * 6);

    emit_extrude_walls(
        &poly,
        &miters,
        &rings,
        flat_chamfer,
        &mut vertices,
        &mut indices,
    );

    // Front cap (+Z)
    let front_base = u32::try_from(vertices.len()).unwrap_or(0);
    for &p in &cap_poly {
        let uv = [(p.x - min_xy.x) / span.x, 1.0 - (p.y - min_xy.y) / span.y];
        vertices.push(vertex(Vec3::new(p.x, p.y, half_z), Vec3::Z, uv));
    }
    for &[i0, i1, i2] in &cap_tris {
        indices.extend([
            front_base + u32::try_from(i0).unwrap_or(0),
            front_base + u32::try_from(i1).unwrap_or(0),
            front_base + u32::try_from(i2).unwrap_or(0),
        ]);
    }

    // Back cap (-Z)
    let back_base = u32::try_from(vertices.len()).unwrap_or(0);
    for &p in &cap_poly {
        let uv = [
            1.0 - (p.x - min_xy.x) / span.x,
            1.0 - (p.y - min_xy.y) / span.y,
        ];
        vertices.push(vertex(Vec3::new(p.x, p.y, -half_z), Vec3::NEG_Z, uv));
    }
    for &[i0, i1, i2] in &cap_tris {
        indices.extend([
            back_base + u32::try_from(i0).unwrap_or(0),
            back_base + u32::try_from(i2).unwrap_or(0),
            back_base + u32::try_from(i1).unwrap_or(0),
        ]);
    }

    Ok(Geometry { vertices, indices })
}

// ---------------------------------------------------------------------------
// 6. Seeded multi-octave fBM terrain heightfield with analytical normals & biomes
// ---------------------------------------------------------------------------

const GRADIENT_LUT: [[f32; 2]; 16] = [
    [1.0, 0.0],
    [0.923_879_5, 0.382_683_43],
    [0.707_106_77, 0.707_106_77],
    [0.382_683_43, 0.923_879_5],
    [0.0, 1.0],
    [-0.382_683_43, 0.923_879_5],
    [-0.707_106_77, 0.707_106_77],
    [-0.923_879_5, 0.382_683_43],
    [-1.0, 0.0],
    [-0.923_879_5, -0.382_683_43],
    [-0.707_106_77, -0.707_106_77],
    [-0.382_683_43, -0.923_879_5],
    [0.0, -1.0],
    [0.382_683_43, -0.923_879_5],
    [0.707_106_77, -0.707_106_77],
    [0.923_879_5, -0.382_683_43],
];

#[inline]
const fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9e37_79b9_7f4a_7c15);
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}

#[inline]
fn lattice_grad(ix: i64, iz: i64, seed: u64) -> Vec2 {
    let h0 = splitmix64(ix.cast_unsigned().wrapping_mul(0x517c_c1b7_2722_0a95) ^ seed);
    let h1 = splitmix64(iz.cast_unsigned().wrapping_mul(0x2545_f491_4f6c_dd1d) ^ h0);
    let idx = (h1 & 15) as usize;
    Vec2::from_array(GRADIENT_LUT[idx])
}

/// Evaluate 2D quintic Perlin gradient noise and its exact analytical partial derivatives.
#[allow(clippy::cast_possible_truncation)]
fn gradient_noise_2d(x: f32, z: f32, seed: u64) -> (f32, f32, f32) {
    let x_floor = x.floor();
    let z_floor = z.floor();
    let ix = x_floor as i64;
    let iz = z_floor as i64;
    let fx = x - x_floor;
    let fz = z - z_floor;

    let u = fx * fx * fx * (fx * (fx * 6.0 - 15.0) + 10.0);
    let du = 30.0 * fx * fx * (fx - 1.0) * (fx - 1.0);
    let v = fz * fz * fz * (fz * (fz * 6.0 - 15.0) + 10.0);
    let dv = 30.0 * fz * fz * (fz - 1.0) * (fz - 1.0);

    let g00 = lattice_grad(ix, iz, seed);
    let g10 = lattice_grad(ix + 1, iz, seed);
    let g01 = lattice_grad(ix, iz + 1, seed);
    let g11 = lattice_grad(ix + 1, iz + 1, seed);

    let n00 = g00.dot(Vec2::new(fx, fz));
    let n10 = g10.dot(Vec2::new(fx - 1.0, fz));
    let n01 = g01.dot(Vec2::new(fx, fz - 1.0));
    let n11 = g11.dot(Vec2::new(fx - 1.0, fz - 1.0));

    let k1 = n10 - n00;
    let k2 = n01 - n00;
    let k3 = n00 - n10 - n01 + n11;
    let val = n00 + k1 * u + k2 * v + k3 * u * v;

    let grad_east =
        g00.x + (g10.x - g00.x) * u + (g01.x - g00.x) * v + (g00.x - g10.x - g01.x + g11.x) * u * v;
    let grad_south =
        g00.y + (g10.y - g00.y) * u + (g01.y - g00.y) * v + (g00.y - g10.y - g01.y + g11.y) * u * v;

    let slope_east = grad_east + du * (k1 + k3 * v);
    let slope_south = grad_south + dv * (k2 + k3 * u);
    (val, slope_east, slope_south)
}

fn eval_fbm_with_derivs(x: f32, z: f32, seed: u64, octaves: u32) -> (f32, f32, f32) {
    let mut sum = 0.0_f32;
    let mut slope_east = 0.0_f32;
    let mut slope_south = 0.0_f32;
    let mut amp = 1.0_f32;
    let mut freq = 1.0_f32;
    let mut amp_sum = 0.0_f32;

    for oct in 0..octaves {
        let oct_seed = splitmix64(seed ^ u64::from(oct).wrapping_mul(0x9e37_79b9_7f4a_7c15));
        let (n, east, south) = gradient_noise_2d(x * freq, z * freq, oct_seed);
        sum += amp * n;
        slope_east += amp * freq * east;
        slope_south += amp * freq * south;
        amp_sum += amp;
        amp *= 0.5;
        freq *= 2.0;
    }

    let inv_amp = 1.0 / amp_sum.max(1e-6);
    let raw = sum * inv_amp;
    let gain = 2.6_f32;
    let th = (raw * gain).tanh();
    let height_norm = (0.5 + 0.5 * th).clamp(0.0, 1.0);
    let d_norm_d_raw = 0.5 * gain * (1.0 - th * th);
    (
        height_norm,
        slope_east * inv_amp * d_norm_d_raw,
        slope_south * inv_amp * d_norm_d_raw,
    )
}

#[inline]
fn lerp_rgb(a: [f32; 3], b: [f32; 3], t: f32) -> [f32; 3] {
    let s = t.clamp(0.0, 1.0);
    [
        a[0] + (b[0] - a[0]) * s,
        a[1] + (b[1] - a[1]) * s,
        a[2] + (b[2] - a[2]) * s,
    ]
}

fn terrain_biome_color(height_norm: f32, normal_y: f32) -> [f32; 4] {
    let valley_grass = [0.06, 0.22, 0.05];
    let meadow_grass = [0.15, 0.34, 0.09];
    let rock = [0.30, 0.29, 0.27];
    let alpine_snow = [0.88, 0.91, 0.96];

    let elev_rgb = if height_norm < 0.30 {
        lerp_rgb(valley_grass, meadow_grass, height_norm / 0.30)
    } else if height_norm < 0.60 {
        lerp_rgb(meadow_grass, rock, (height_norm - 0.30) / 0.30)
    } else if height_norm < 0.78 {
        lerp_rgb(rock, alpine_snow, (height_norm - 0.60) / 0.18)
    } else {
        alpine_snow
    };

    // Steep cliff slopes reveal underlying rock even at mid/high elevations.
    let cliff_factor = ((0.78 - normal_y) / 0.35).clamp(0.0, 0.75);
    let rgb = lerp_rgb(elev_rgb, rock, cliff_factor);
    [rgb[0], rgb[1], rgb[2], 1.0]
}

/// Build a deterministic seeded multi-octave fBM terrain heightfield centered in XZ
/// with analytical smooth unit normals and elevation biome vertex colors (valley grass,
/// alpine rock, and snow peaks).
#[must_use]
pub fn terrain_heightfield_mesh(
    size: f32,
    divisions: u32,
    height_scale: f32,
    seed: u64,
    octaves: u32,
) -> Geometry {
    let extent = positive(size, 1.0);
    let half = extent * 0.5;
    let divs = divisions.clamp(1, MAX_TERRAIN_DIVISIONS);
    let divs_f = u32_to_f32(divs);
    let h_scale = if height_scale.is_finite() {
        height_scale.max(0.0)
    } else {
        1.0
    };
    let oct = octaves.clamp(1, 10);
    let base_freq = 3.0_f32;
    let domain_scale = base_freq / extent;
    let stride = divs + 1;

    let vert_count = (divs as usize + 1) * (divs as usize + 1);
    let mut vertices = Vec::with_capacity(vert_count);

    for row in 0..=divs {
        let uv_v = u32_to_f32(row) / divs_f;
        let world_z = -half + uv_v * extent;
        let noise_z = uv_v * base_freq;
        for col in 0..=divs {
            let uv_u = u32_to_f32(col) / divs_f;
            let world_x = -half + uv_u * extent;
            let noise_x = uv_u * base_freq;

            let (h_norm, grad_east, grad_south) = eval_fbm_with_derivs(noise_x, noise_z, seed, oct);
            let elev = h_norm * h_scale;
            let slope_x = h_scale * grad_east * domain_scale;
            let slope_z = h_scale * grad_south * domain_scale;
            let normal = Vec3::new(-slope_x, 1.0, -slope_z).normalize();
            let color = terrain_biome_color(h_norm, normal.y);

            vertices.push(colored_vertex(
                Vec3::new(world_x, elev, world_z),
                normal,
                [uv_u, uv_v],
                color,
            ));
        }
    }

    let mut indices = Vec::with_capacity(divs as usize * divs as usize * 6);
    for row in 0..divs {
        let r0 = row * stride;
        let r1 = (row + 1) * stride;
        for col in 0..divs {
            let tl = r0 + col;
            let tr = r0 + col + 1;
            let bl = r1 + col;
            let br = r1 + col + 1;
            indices.extend([bl, br, tr, bl, tr, tl]);
        }
    }

    Geometry { vertices, indices }
}

// ---------------------------------------------------------------------------
// 7. Ribbon / trail strip mesh with arc-length UV coordinates
// ---------------------------------------------------------------------------

/// Build a smooth 3D ribbon/trail strip along `points` with per-point (or single uniform)
/// widths, twist-free parallel-transport normals seeded by `up_hint`, and `u` UV distance
/// along the arc.
///
/// # Errors
/// Returns an error if fewer than 2 distinct finite points are provided, if `widths` is
/// empty or has a length other than `1` or `points.len()`, or if any width is negative
/// or non-finite.
pub fn ribbon_mesh(points: &[Vec3], widths: &[f32], up_hint: Vec3) -> Result<Geometry, String> {
    if points.len() < 2 {
        return Err("ribbon requires at least 2 points".into());
    }
    if points.iter().any(|p| !p.is_finite()) {
        return Err("ribbon points must all be finite".into());
    }
    if widths.is_empty() || (widths.len() != 1 && widths.len() != points.len()) {
        return Err("ribbon widths must have length 1 or match points.len()".into());
    }
    if widths.iter().any(|w| !w.is_finite() || *w < 0.0) {
        return Err("ribbon widths must be finite and non-negative".into());
    }

    let mut clean_pts = Vec::with_capacity(points.len());
    let mut clean_w = Vec::with_capacity(points.len());
    for (i, &p) in points.iter().enumerate() {
        let w = if widths.len() == 1 {
            widths[0]
        } else {
            widths[i]
        };
        if clean_pts
            .last()
            .is_none_or(|prev: &Vec3| prev.distance_squared(p) > 1e-12)
        {
            clean_pts.push(p);
            clean_w.push(w.max(1e-5));
        }
    }
    if clean_pts.len() < 2 {
        return Err("ribbon requires at least 2 distinct points".into());
    }

    let n = clean_pts.len();
    let mut tangents = Vec::with_capacity(n);
    for i in 0..n {
        let tan = if i == 0 {
            (clean_pts[1] - clean_pts[0]).normalize_or(Vec3::X)
        } else if i + 1 == n {
            (clean_pts[n - 1] - clean_pts[n - 2]).normalize_or(Vec3::X)
        } else {
            let t_prev = (clean_pts[i] - clean_pts[i - 1]).normalize_or(Vec3::X);
            let t_next = (clean_pts[i + 1] - clean_pts[i]).normalize_or(t_prev);
            let avg = t_prev + t_next;
            if avg.length_squared() > 1e-10 {
                avg.normalize()
            } else {
                (clean_pts[i + 1] - clean_pts[i - 1]).normalize_or(t_next)
            }
        };
        tangents.push(tan);
    }

    let hint = if up_hint.is_finite() && up_hint.length_squared() > 1e-12 {
        Some(up_hint.normalize())
    } else {
        Some(Vec3::Y)
    };
    let frames = build_bishop_frames(&clean_pts, &tangents, false, hint);

    let mut vertices = Vec::with_capacity(n * 2);
    let mut indices = Vec::with_capacity((n - 1) * 6);
    let mut arc_dist = 0.0_f32;

    for i in 0..n {
        if i > 0 {
            arc_dist += clean_pts[i].distance(clean_pts[i - 1]);
        }
        let frame = frames[i];
        let half_w = clean_w[i] * 0.5;
        let left_pos = frame.position - frame.binormal * half_w;
        let right_pos = frame.position + frame.binormal * half_w;
        vertices.push(vertex(left_pos, frame.normal, [arc_dist, 0.0]));
        vertices.push(vertex(right_pos, frame.normal, [arc_dist, 1.0]));
    }

    for i in 0..u32::try_from(n - 1).unwrap_or(0) {
        let l0 = i * 2;
        let r0 = l0 + 1;
        let l1 = l0 + 2;
        let r1 = l0 + 3;
        indices.extend([l0, r0, r1, l0, r1, l1]);
    }

    Ok(Geometry { vertices, indices })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mesh_ops::check_manifold;
    use crate::{Instance, Material, Scene};

    fn assert_valid_geometry(mesh: &Geometry) {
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

        for v in &mesh.vertices {
            let p = Vec3::from_array(v.position);
            let n = Vec3::from_array(v.normal);
            assert!(p.is_finite(), "non-finite position: {p:?}");
            assert!(n.is_finite(), "non-finite normal: {n:?}");
            assert!((n.length() - 1.0).abs() < 1e-4, "non-unit normal: {n:?}");
            assert!(v.uv[0].is_finite() && v.uv[1].is_finite());
            assert!(v.color.iter().all(|c| c.is_finite()));
        }

        for tri in mesh.indices.chunks_exact(3) {
            let v0 = &mesh.vertices[tri[0] as usize];
            let v1 = &mesh.vertices[tri[1] as usize];
            let v2 = &mesh.vertices[tri[2] as usize];
            let a = Vec3::from_array(v0.position);
            let b = Vec3::from_array(v1.position);
            let c = Vec3::from_array(v2.position);
            let face_n = (b - a).cross(c - a);
            assert!(
                face_n.length_squared() > 1e-12,
                "degenerate triangle: {a:?}, {b:?}, {c:?}"
            );
            for v in [v0, v1, v2] {
                let vn = Vec3::from_array(v.normal);
                assert!(
                    face_n.dot(vn) > 0.0,
                    "inverted winding: face {face_n:?} vs vertex {vn:?}"
                );
            }
        }
    }

    fn assert_strictly_watertight(mesh: &Geometry, label: &str) {
        assert_valid_geometry(mesh);
        let report = check_manifold(mesh);
        assert!(
            report.watertight,
            "{label} should be watertight: {report:?}"
        );
        assert_eq!(
            report.boundary_edges, 0,
            "{label} had boundary edges: {report:?}"
        );
        assert_eq!(
            report.non_manifold_edges, 0,
            "{label} had non-manifold edges: {report:?}"
        );
        assert_eq!(
            report.degenerate_triangles, 0,
            "{label} had degenerate triangles: {report:?}"
        );
        assert!(
            report.signed_volume > 0.0,
            "{label} should have positive outward volume, got {}",
            report.signed_volume
        );
    }

    #[test]
    fn bishop_frames_have_zero_flip_across_s_curve_inflection() {
        let pts = vec![
            Vec3::new(-4.0, 0.0, 0.0),
            Vec3::new(-2.0, 1.8, 0.0),
            Vec3::new(0.0, 0.0, 0.0),
            Vec3::new(2.0, -1.8, 0.0),
            Vec3::new(4.0, 0.0, 0.0),
        ];
        let curve = CatmullRom3::new(pts.clone(), false).expect("valid S-curve");
        assert!(curve.point(0.0).abs_diff_eq(pts[0], 1e-5));
        assert!(curve.point(1.0).abs_diff_eq(pts[4], 1e-5));
        assert_eq!(curve.sample(40).len(), 41);

        let frames = curve.frames(80);
        assert_eq!(frames.len(), 81);
        for frame in &frames {
            assert!((frame.tangent.length() - 1.0).abs() < 1e-4);
            assert!((frame.normal.length() - 1.0).abs() < 1e-4);
            assert!((frame.binormal.length() - 1.0).abs() < 1e-4);
            assert!(frame.tangent.dot(frame.normal).abs() < 1e-4);
            assert!(
                frame
                    .tangent
                    .cross(frame.normal)
                    .abs_diff_eq(frame.binormal, 1e-4)
            );
        }
        for pair in frames.windows(2) {
            assert!(
                pair[0].normal.dot(pair[1].normal) > 0.95,
                "Bishop normal flipped across S-curve inflection: {:?} -> {:?}",
                pair[0].normal,
                pair[1].normal
            );
            assert!(
                pair[0].binormal.dot(pair[1].binormal) > 0.95,
                "Bishop binormal flipped across S-curve inflection"
            );
        }
    }

    #[test]
    fn cubic_bezier3_evaluates_endpoints_tangents_and_samples() {
        let bez = CubicBezier3 {
            p0: Vec3::new(0.0, 0.0, 0.0),
            p1: Vec3::new(0.0, 2.0, 0.0),
            p2: Vec3::new(2.0, 2.0, 0.0),
            p3: Vec3::new(2.0, 0.0, 0.0),
        };
        assert!(bez.point(0.0).abs_diff_eq(bez.p0, 1e-5));
        assert!(bez.point(1.0).abs_diff_eq(bez.p3, 1e-5));
        assert!(bez.point(0.5).abs_diff_eq(Vec3::new(1.0, 1.5, 0.0), 1e-5));
        assert!(bez.tangent(0.0).abs_diff_eq(Vec3::Y, 1e-5));
        assert!(bez.tangent(0.5).abs_diff_eq(Vec3::X, 1e-5));
        assert!(bez.tangent(1.0).abs_diff_eq(Vec3::NEG_Y, 1e-5));
        let sampled = bez.sample(16);
        assert_eq!(sampled.len(), 17);
        assert!(sampled[0].abs_diff_eq(bez.p0, 1e-5));
        assert!(sampled[16].abs_diff_eq(bez.p3, 1e-5));
    }

    #[test]
    fn rounded_box_mesh_is_strictly_watertight_across_modes() {
        let box_bevel = rounded_box_mesh([2.0, 1.2, 0.8], 0.15, 4);
        assert_strictly_watertight(&box_bevel, "rounded_box_mesh");
        let rep = check_manifold(&box_bevel);
        assert!((rep.bounds_min[0] + 1.0).abs() < 1e-4);
        assert!((rep.bounds_max[0] - 1.0).abs() < 1e-4);
        assert!((rep.bounds_min[1] + 0.6).abs() < 1e-4);
        assert!((rep.bounds_max[1] - 0.6).abs() < 1e-4);
        assert!((rep.bounds_min[2] + 0.4).abs() < 1e-4);
        assert!((rep.bounds_max[2] - 0.4).abs() < 1e-4);
        assert!(rep.signed_volume < 2.0 * 1.2 * 0.8);
        assert!(rep.signed_volume > 1.6);

        // Full-radius cube collapses smoothly to a watertight cubed sphere.
        let sphere_like = rounded_box_mesh([2.0, 2.0, 2.0], 1.0, 4);
        assert_strictly_watertight(&sphere_like, "rounded_box_mesh sphere limit");

        // Zero-radius fallback stays watertight.
        let sharp = rounded_box_mesh([1.0, 2.0, 3.0], 0.0, 3);
        assert_strictly_watertight(&sharp, "rounded_box_mesh zero radius");
    }

    #[test]
    fn torus_knot_mesh_is_strictly_watertight() {
        let trefoil = torus_knot_mesh(2, 3, 0.8, 0.18, 96, 16);
        assert_strictly_watertight(&trefoil, "torus_knot_mesh (2,3)");

        let cinque = torus_knot_mesh(3, 5, 1.0, 0.14, 128, 12);
        assert_strictly_watertight(&cinque, "torus_knot_mesh (3,5)");

        // Non-coprime (p, q) reduces cleanly via gcd without overlapping surfaces.
        let reduced = torus_knot_mesh(2, 4, 0.8, 0.15, 64, 12);
        assert_strictly_watertight(&reduced, "torus_knot_mesh (2,4)");
    }

    #[test]
    fn tube_mesh_open_and_closed_are_strictly_watertight() {
        let open_pts = vec![
            Vec3::new(-2.0, 0.0, 0.0),
            Vec3::new(-0.7, 1.1, 0.4),
            Vec3::new(0.7, -0.9, -0.3),
            Vec3::new(2.0, 0.2, 0.5),
        ];
        let open_tube = tube_mesh(&open_pts, 0.12, 48, 16, false).expect("open tube");
        assert_strictly_watertight(&open_tube, "tube_mesh open capped");

        let loop_pts = vec![
            Vec3::new(1.0, 0.0, 0.0),
            Vec3::new(0.0, 0.4, 1.0),
            Vec3::new(-1.0, 0.0, 0.0),
            Vec3::new(0.0, -0.4, -1.0),
        ];
        let closed_tube = tube_mesh(&loop_pts, 0.14, 64, 16, true).expect("closed tube");
        assert_strictly_watertight(&closed_tube, "tube_mesh closed loop");
    }

    #[test]
    fn lathe_mesh_closed_profiles_are_strictly_watertight() {
        // Bottom-to-top closed pawn/vase profile ending on the Y axis at both poles.
        let vase_profile = [
            [0.0, 0.0],
            [0.6, 0.0],
            [0.75, 0.35],
            [0.35, 0.85],
            [0.55, 1.3],
            [0.3, 1.6],
            [0.0, 1.75],
        ];
        let vase = lathe_mesh(&vase_profile, 32).expect("lathe vase");
        assert_strictly_watertight(&vase, "lathe_mesh closed poles");

        // Closed off-axis polygon loop (revolved rectangular ring).
        let ring_profile = [
            [0.6, -0.2],
            [1.0, -0.2],
            [1.0, 0.2],
            [0.6, 0.2],
            [0.6, -0.2],
        ];
        let ring = lathe_mesh(&ring_profile, 32).expect("lathe closed loop");
        assert_strictly_watertight(&ring, "lathe_mesh closed loop");
    }

    #[test]
    fn extrude_polygon_convex_and_concave_with_bevel_are_strictly_watertight() {
        // Convex square with smooth bevel
        let square = [[-1.0, -1.0], [1.0, -1.0], [1.0, 1.0], [-1.0, 1.0]];
        let sq_beveled =
            extrude_polygon_mesh(&square, 0.6, 0.08, 3).expect("beveled square extrude");
        assert_strictly_watertight(&sq_beveled, "extrude_polygon_mesh square beveled");

        // Concave L-shape with bevel (and intentionally CW input to verify auto-orient)
        let l_shape = [
            [0.0, 0.0],
            [0.0, 2.0],
            [0.8, 2.0],
            [0.8, 0.8],
            [2.0, 0.8],
            [2.0, 0.0],
        ];
        let l_beveled =
            extrude_polygon_mesh(&l_shape, 0.5, 0.06, 3).expect("beveled L-shape extrude");
        assert_strictly_watertight(&l_beveled, "extrude_polygon_mesh concave L beveled");

        // Concave L-shape without bevel
        let l_sharp = extrude_polygon_mesh(&l_shape, 0.5, 0.0, 0).expect("sharp L-shape extrude");
        assert_strictly_watertight(&l_sharp, "extrude_polygon_mesh concave L sharp");
        let rep = check_manifold(&l_sharp);
        // Area of L-shape = 2*0.8 + 1.2*0.8 = 2.56; volume = 2.56 * 0.5 = 1.28.
        assert!((rep.signed_volume - 1.28).abs() < 1e-4);
    }

    #[test]
    fn terrain_heightfield_is_deterministic_finite_and_colored_by_elevation() {
        let a = terrain_heightfield_mesh(20.0, 48, 4.0, 42, 5);
        let b = terrain_heightfield_mesh(20.0, 48, 4.0, 42, 5);
        let c = terrain_heightfield_mesh(20.0, 48, 4.0, 99, 5);

        assert_valid_geometry(&a);
        assert_eq!(a.vertices.len(), 49 * 49);
        assert_eq!(a.indices.len(), 48 * 48 * 6);

        // Exact determinism for same seed.
        for (va, vb) in a.vertices.iter().zip(&b.vertices) {
            assert_eq!(va.position.map(f32::to_bits), vb.position.map(f32::to_bits));
            assert_eq!(va.normal.map(f32::to_bits), vb.normal.map(f32::to_bits));
            assert_eq!(va.color.map(f32::to_bits), vb.color.map(f32::to_bits));
        }

        // Different seed produces distinct elevation.
        let diff: f32 = a
            .vertices
            .iter()
            .zip(&c.vertices)
            .map(|(va, vc)| (va.position[1] - vc.position[1]).abs())
            .sum();
        assert!(diff > 10.0, "different seeds must produce distinct terrain");

        // Elevation stays within [0.0, height_scale] and spans meaningful relief + biomes.
        let mut min_y = f32::INFINITY;
        let mut max_y = f32::NEG_INFINITY;
        let mut saw_green_valley = false;
        let mut saw_bright_peak = false;
        for v in &a.vertices {
            let y = v.position[1];
            assert!((0.0..=4.0).contains(&y), "terrain y out of range: {y}");
            assert!(v.normal[1] > 0.0, "terrain normal should face upward");
            min_y = min_y.min(y);
            max_y = max_y.max(y);
            if v.color[1] > v.color[0] * 1.4 && v.color[1] > v.color[2] * 1.4 {
                saw_green_valley = true;
            }
            if v.color[0] > 0.7 && v.color[1] > 0.7 && v.color[2] > 0.75 {
                saw_bright_peak = true;
            }
        }
        assert!(
            max_y - min_y > 1.5,
            "terrain relief too flat: {min_y}..{max_y}"
        );
        assert!(saw_green_valley, "expected green valley biome colors");
        assert!(saw_bright_peak, "expected bright snow peak biome colors");
    }

    #[test]
    fn ribbon_mesh_has_arc_length_uvs_and_unit_normals() {
        let pts = [
            Vec3::new(0.0, 0.0, 0.0),
            Vec3::new(1.0, 0.2, 0.5),
            Vec3::new(2.0, 0.5, 0.0),
            Vec3::new(3.0, 0.1, -0.6),
        ];
        let widths = [0.2, 0.35, 0.3, 0.1];
        let mesh = ribbon_mesh(&pts, &widths, Vec3::Y).expect("valid ribbon");
        assert_valid_geometry(&mesh);
        assert_eq!(mesh.vertices.len(), pts.len() * 2);
        assert_eq!(mesh.indices.len(), (pts.len() - 1) * 6);

        let expected_arc: f32 = pts.windows(2).map(|w| w[0].distance(w[1])).sum();
        assert!((mesh.vertices[0].uv[0] - 0.0).abs() < 1e-6);
        assert!((mesh.vertices[mesh.vertices.len() - 1].uv[0] - expected_arc).abs() < 1e-4);

        // Uniform width shorthand also works.
        let uniform = ribbon_mesh(&pts, &[0.25], Vec3::Y).expect("uniform ribbon");
        assert_valid_geometry(&uniform);

        // Vertical loop passing directly parallel to up_hint stays smooth and valid.
        let vertical_pts = [
            Vec3::new(0.0, 0.0, 0.0),
            Vec3::new(0.0, 1.0, 0.0),
            Vec3::new(0.5, 2.0, 0.0),
            Vec3::new(1.5, 2.0, 0.0),
            Vec3::new(2.0, 1.0, 0.0),
        ];
        let vertical_ribbon = ribbon_mesh(&vertical_pts, &[0.2], Vec3::Y).expect("vertical ribbon");
        assert_valid_geometry(&vertical_ribbon);

        assert!(ribbon_mesh(&[Vec3::ZERO], &[0.1], Vec3::Y).is_err());
        assert!(ribbon_mesh(&pts, &[0.1, 0.2], Vec3::Y).is_err());
        assert!(ribbon_mesh(&pts, &[-0.1], Vec3::Y).is_err());
    }

    #[test]
    fn closed_bishop_frames_eliminate_holonomy_seam_twist() {
        // Non-planar twisted 3D loop that accumulates geometric holonomy.
        let pts = vec![
            Vec3::new(1.5, 0.0, 0.0),
            Vec3::new(0.5, 0.9, 1.2),
            Vec3::new(-1.3, 0.4, 0.7),
            Vec3::new(-0.8, -0.8, -1.1),
            Vec3::new(0.9, -0.5, -1.0),
        ];
        let loop_curve = CatmullRom3::new(pts, true).expect("valid 3D loop");
        assert!(loop_curve.is_closed());
        assert!(
            loop_curve
                .point(0.0)
                .abs_diff_eq(loop_curve.point(1.0), 1e-5)
        );
        assert!(loop_curve.arc_length(64) > 8.0);

        let frames = loop_curve.frames(96);
        assert_eq!(frames[0], frames[96]);
        for pair in frames.windows(2) {
            assert!(
                pair[0].normal.dot(pair[1].normal) > 0.9,
                "twist discontinuity on closed loop: {:?} -> {:?}",
                pair[0].normal,
                pair[1].normal
            );
        }

        // Open 2-point straight spline and error handling.
        let line = CatmullRom3::new(vec![Vec3::ZERO, Vec3::new(3.0, 4.0, 0.0)], false)
            .expect("2-point open spline");
        assert!((line.arc_length(10) - 5.0).abs() < 1e-4);
        assert!(CatmullRom3::new(vec![Vec3::ZERO], false).is_err());
        assert!(CatmullRom3::new(vec![Vec3::ZERO, Vec3::X], true).is_err());
        assert!(CatmullRom3::new(vec![Vec3::NAN, Vec3::X], false).is_err());
    }

    #[test]
    fn extrude_star_oversized_bevel_and_lathe_variants_are_watertight() {
        // 5-pointed star (10 vertices, 5 deep concave reflex vertices) with bevel.
        let mut star = Vec::with_capacity(10);
        for i in 0..10_u32 {
            let angle = u32_to_f32(i) / 10.0 * TAU;
            let rad = if i % 2 == 0 { 1.4 } else { 0.55 };
            let (s, c) = angle.sin_cos();
            star.push([rad * c, rad * s]);
        }
        let star_mesh = extrude_polygon_mesh(&star, 0.5, 0.08, 3).expect("star extrude");
        assert_strictly_watertight(&star_mesh, "extrude_polygon_mesh 5-point star");

        // Oversized bevel auto-clamps cleanly without self-intersection.
        let u_shape = [
            [0.0, 0.0],
            [2.0, 0.0],
            [2.0, 2.0],
            [1.4, 2.0],
            [1.4, 0.6],
            [0.6, 0.6],
            [0.6, 2.0],
            [0.0, 2.0],
        ];
        let u_clamped = extrude_polygon_mesh(&u_shape, 0.4, 5.0, 2).expect("clamped U bevel");
        assert_strictly_watertight(&u_clamped, "extrude_polygon_mesh clamped U bevel");

        // Flat single-step 45-deg chamfer.
        let chamfer = extrude_polygon_mesh(&u_shape, 0.4, 0.05, 1).expect("chamfer U");
        assert_strictly_watertight(&chamfer, "extrude_polygon_mesh 1-seg chamfer");

        // Self-intersecting bowtie is cleanly rejected.
        let bowtie = [[0.0, 0.0], [1.0, 1.0], [1.0, 0.0], [0.0, 1.0]];
        assert!(extrude_polygon_mesh(&bowtie, 0.5, 0.0, 0).is_err());

        // Top-to-bottom sharp cylinder lathe matches exact volume pi * r^2 * h.
        let cyl_profile = [[0.0, 2.0], [1.0, 2.0], [1.0, 0.0], [0.0, 0.0]];
        let cyl = lathe_mesh(&cyl_profile, 48).expect("lathe cylinder");
        assert_strictly_watertight(&cyl, "lathe_mesh sharp cylinder");
        let rep = check_manifold(&cyl);
        assert!((rep.signed_volume - TAU).abs() < 0.05);

        // Open lathe shell (lamp shade) is valid and manifold with 0 non-manifold edges.
        let shade = lathe_mesh(&[[0.8, 0.0], [0.55, 0.8], [0.3, 1.5]], 24).expect("open shade");
        assert_valid_geometry(&shade);
        assert_eq!(check_manifold(&shade).non_manifold_edges, 0);

        // Stadium/pill rounded box (one axis collapsed to 0, two flat axes intact).
        let pill_slab = rounded_box_mesh([3.0, 0.8, 1.8], 0.4, 4);
        assert_strictly_watertight(&pill_slab, "rounded_box_mesh pill slab");
    }

    #[test]
    fn terrain_analytical_normals_match_discrete_surface_gradients() {
        // Verify exact analytical derivatives of multi-octave fBM against fine central differences.
        let eps = 1e-3_f32;
        for step_i in 1..12_u32 {
            let nx = u32_to_f32(step_i) * 0.27;
            let nz = u32_to_f32(step_i) * 0.19 + 0.4;
            let (_, analytic_x, analytic_z) = eval_fbm_with_derivs(nx, nz, 7, 5);
            let (east_plus, _, _) = eval_fbm_with_derivs(nx + eps, nz, 7, 5);
            let (east_minus, _, _) = eval_fbm_with_derivs(nx - eps, nz, 7, 5);
            let (south_plus, _, _) = eval_fbm_with_derivs(nx, nz + eps, 7, 5);
            let (south_minus, _, _) = eval_fbm_with_derivs(nx, nz - eps, 7, 5);
            let fd_x = (east_plus - east_minus) / (2.0 * eps);
            let fd_z = (south_plus - south_minus) / (2.0 * eps);
            assert!(
                (analytic_x - fd_x).abs() < 2e-3,
                "dx mismatch: {analytic_x} vs {fd_x}"
            );
            assert!(
                (analytic_z - fd_z).abs() < 2e-3,
                "dz mismatch: {analytic_z} vs {fd_z}"
            );
        }

        // Verify terrain mesh normals align tightly with discrete grid geometry.
        let divs = 64_u32;
        let size = 16.0_f32;
        let mesh = terrain_heightfield_mesh(size, divs, 3.5, 7, 2);
        let stride = (divs + 1) as usize;
        let step = size / u32_to_f32(divs);

        let mut min_dot = 1.0_f32;
        for row in 1..(divs as usize) {
            for col in 1..(divs as usize) {
                let idx = row * stride + col;
                let y_left = mesh.vertices[idx - 1].position[1];
                let y_right = mesh.vertices[idx + 1].position[1];
                let y_back = mesh.vertices[idx - stride].position[1];
                let y_front = mesh.vertices[idx + stride].position[1];
                let fd_x = (y_right - y_left) / (2.0 * step);
                let fd_z = (y_front - y_back) / (2.0 * step);
                let fd_normal = Vec3::new(-fd_x, 1.0, -fd_z).normalize();
                let analytic = Vec3::from_array(mesh.vertices[idx].normal);
                min_dot = min_dot.min(analytic.dot(fd_normal));
            }
        }
        assert!(
            min_dot > 0.99,
            "analytical terrain normals diverged from discrete surface: min_dot={min_dot}"
        );

        // Zero height scale yields a flat +Y plane.
        let flat = terrain_heightfield_mesh(10.0, 8, 0.0, 1, 3);
        assert_valid_geometry(&flat);
        for v in &flat.vertices {
            assert!(v.position[1].abs() < 1e-6);
            assert!(Vec3::from_array(v.normal).abs_diff_eq(Vec3::Y, 1e-6));
        }
    }
}
