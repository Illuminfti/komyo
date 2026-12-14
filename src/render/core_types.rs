//! Core backend-agnostic camera, view, and frame-uniform types shared by WebGPU and WebGL 2.

use crate::Bounds;
use anyhow::{Result, ensure};
use bytemuck::{Pod, Zeroable};
use glam::{Mat4, Vec3, Vec4};

/// Orbit angles in radians. A distance of one fits the loaded scene.
/// Light presets are studio, sunset, moon and ink, in that order.
#[derive(Clone, Copy, Debug)]
pub struct Camera {
    pub yaw: f32,
    pub pitch: f32,
    pub distance: f32,
    pub light: u32,
    pub wireframe: bool,
}
impl Default for Camera {
    fn default() -> Self {
        Self {
            yaw: 0.31,
            pitch: 0.19,
            distance: 1.,
            light: 0,
            wireframe: false,
        }
    }
}

/// A game-controlled camera. Matrices use column vectors, right-handed
/// coordinates and a WebGPU clip-space depth range of zero to one.
#[derive(Clone, Copy, Debug)]
pub struct View {
    view_projection: Mat4,
    eye: Vec3,
}
impl View {
    /// # Errors
    /// The matrix must be invertible. Both arguments must be finite.
    pub fn new(view_projection: Mat4, eye: Vec3) -> Result<Self> {
        ensure!(
            eye.is_finite() && view_projection.is_finite() && view_projection.inverse().is_finite(),
            "invalid view-projection or eye"
        );
        Ok(Self {
            view_projection,
            eye,
        })
    }

    #[must_use]
    pub(crate) fn view_projection(&self) -> Mat4 {
        self.view_projection
    }

    #[must_use]
    pub(crate) fn eye(&self) -> Vec3 {
        self.eye
    }
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable, PartialEq)]
pub(crate) struct Frame {
    pub(crate) view_proj: [[f32; 4]; 4],
    pub(crate) light_proj: [[f32; 4]; 4],
    pub(crate) eye: [f32; 4],
    pub(crate) sun: [f32; 4],
    pub(crate) options: [f32; 4],
    pub(crate) view: [[f32; 4]; 4],
    pub(crate) proj: [[f32; 4]; 4],
}
impl Frame {
    /// Derive exact orthonormal right-handed view matrix `V` (upright camera space with camera at
    /// origin) from `(wgpu_vp, eye)` and matching projection matrix `P = gl_vp * V^-1` so
    /// `P * V == gl_vp` for both perspective and orthographic cameras.
    #[must_use]
    #[inline(never)]
    #[allow(dead_code)]
    pub(crate) fn derive_view_proj(wgpu_vp: Mat4, gl_vp: Mat4, eye: Vec3) -> (Mat4, Mat4) {
        let r0 = wgpu_vp.row(0).truncate();
        let r1 = wgpu_vp.row(1).truncate();
        let r2 = wgpu_vp.row(2).truncate();
        let r3 = wgpu_vp.row(3).truncate();
        let back = if r3.length_squared() > 1e-10 {
            (-r3).normalize_or(Vec3::Z)
        } else {
            (-r2).normalize_or(Vec3::Z)
        };
        let mut right = (r0 - back * r0.dot(back)).normalize_or(Vec3::X);
        if right.length_squared() < 1e-8 {
            right = if back.y.abs() < 0.99 {
                Vec3::Y
            } else {
                Vec3::X
            }
            .cross(back)
            .normalize_or(Vec3::X);
        }
        let mut up = back.cross(right).normalize_or(Vec3::Y);
        let r1_perp = r1 - back * r1.dot(back);
        if r1_perp.length_squared() > 1e-10 && up.dot(r1_perp) < 0.0 {
            up = -up;
            right = up.cross(back).normalize_or(Vec3::X);
        }
        let view = Mat4::from_cols(
            Vec4::new(right.x, up.x, back.x, 0.0),
            Vec4::new(right.y, up.y, back.y, 0.0),
            Vec4::new(right.z, up.z, back.z, 0.0),
            Vec4::new(-right.dot(eye), -up.dot(eye), -back.dot(eye), 1.0),
        );
        let view_inv = Mat4::from_cols(
            right.extend(0.0),
            up.extend(0.0),
            back.extend(0.0),
            eye.extend(1.0),
        );
        let proj = gl_vp * view_inv;
        (view, proj)
    }

    #[inline(never)]
    #[allow(dead_code)]
    pub(crate) fn set_gl_view_proj(
        &mut self,
        wgpu_vp: Mat4,
        gl_vp: Mat4,
        eye: Vec3,
        explicit: Option<(Mat4, Mat4)>,
    ) {
        self.view_proj = gl_vp.to_cols_array_2d();
        let (view, proj) = if let Some((v, p)) = explicit {
            let v_inv = v.inverse();
            let mut ok =
                v_inv.is_finite() && (v_inv.w_axis.truncate() - eye).length_squared() < 1e-2;
            if ok {
                let pv = p * v;
                for c in 0..4 {
                    let mut u = wgpu_vp.col(c);
                    u.z = u.z * 2.0 - u.w;
                    if pv.col(c).distance(u) > 0.05 * (1.0 + u.length()) {
                        ok = false;
                        break;
                    }
                }
            }
            if ok {
                (v, gl_vp * v_inv)
            } else {
                Self::derive_view_proj(wgpu_vp, gl_vp, eye)
            }
        } else {
            Self::derive_view_proj(wgpu_vp, gl_vp, eye)
        };
        self.view = view.to_cols_array_2d();
        self.proj = proj.to_cols_array_2d();
    }

    // Viewport edges are limited to 8192 and the preset is in 0..4.
    #[inline(never)]
    #[allow(clippy::cast_precision_loss)]
    pub(crate) fn new(camera: Camera, b: Bounds, size: [u32; 2], srgb: bool) -> Self {
        let aspect = size[0] as f32 / size[1] as f32;
        let fov = 0.66_f32;
        let pitch = camera.pitch.clamp(-1.55, 1.55);
        let direction = Vec3::new(
            camera.yaw.sin() * pitch.cos(),
            pitch.sin(),
            camera.yaw.cos() * pitch.cos(),
        );
        let radius = b.half.length().max(0.0001);
        let fit = b.half.max_element().max(radius * 0.68);
        let distance =
            fit / (0.79 * (fov * 0.5).tan() * aspect.min(1.)) * camera.distance.clamp(0.05, 25.);
        let eye = b.center + direction * distance;
        let near = (distance - radius * 1.05).max(radius * 0.001);
        let view_mat = Mat4::look_at_rh(eye, b.center, Vec3::Y);
        let proj_mat = Mat4::perspective_rh(fov, aspect, near, distance + radius * 2.5);
        let view_proj = proj_mat * view_mat;
        let sun = match camera.light {
            1 => Vec3::new(-1., 0.38, 0.42),
            2 => Vec3::new(0.8, 1., 0.15),
            _ => Vec3::new(-0.65, 0.95, 0.7),
        }
        .normalize();
        let light_proj = Mat4::orthographic_rh(
            -radius,
            radius,
            -radius,
            radius,
            0.01 * radius,
            4.0 * radius,
        ) * Mat4::look_at_rh(b.center + sun * radius * 2., b.center, Vec3::Y);
        Self {
            view_proj: view_proj.to_cols_array_2d(),
            light_proj: light_proj.to_cols_array_2d(),
            eye: eye.extend(camera.light as f32).to_array(),
            sun: sun.extend(f32::from(camera.wireframe)).to_array(),
            options: [
                1. / size[0] as f32,
                1. / size[1] as f32,
                f32::from(srgb),
                aspect,
            ],
            view: view_mat.to_cols_array_2d(),
            proj: proj_mat.to_cols_array_2d(),
        }
    }
}

pub(crate) fn check_size(max_texture_size: u32, size: [u32; 2]) -> Result<()> {
    let cap = max_texture_size.min(8192);
    ensure!(
        size.into_iter().all(|n| (1..=cap).contains(&n)) && size[0] * size[1] <= 16_777_216,
        "viewport exceeds device or area limit"
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn derive_view_proj_recovers_true_view_space_and_preserves_vp_product() {
        let eye = Vec3::new(20.0, 0.0, 3.0);
        let target = Vec3::new(20.0, 0.0, 0.0);
        let true_v = Mat4::look_at_rh(eye, target, Vec3::Y);
        let true_p_wgpu = Mat4::perspective_rh(60.0_f32.to_radians(), 16.0 / 9.0, 0.1, 100.0);
        let wgpu_vp = true_p_wgpu * true_v;
        // Simulate OpenGL NDC + Y-flip (drawCamera)
        let flip_gl = Mat4::from_cols(
            glam::Vec4::new(1.0, 0.0, 0.0, 0.0),
            glam::Vec4::new(0.0, -1.0, 0.0, 0.0),
            glam::Vec4::new(0.0, 0.0, 2.0, 0.0),
            glam::Vec4::new(0.0, 0.0, -1.0, 1.0),
        );
        let gl_vp = flip_gl * wgpu_vp;

        let (v, p) = Frame::derive_view_proj(wgpu_vp, gl_vp, eye);
        // Surface at (20, 0, 1) must be 2.0m from camera in view space, NOT 25.6m!
        let surface_view = (v * glam::Vec4::new(20.0, 0.0, 1.0, 1.0)).truncate();
        assert!(
            (surface_view.length() - 2.0).abs() < 1e-3,
            "expected view dist 2.0, got {}",
            surface_view.length()
        );
        // Product P * V must match gl_vp identically.
        let prod = p * v;
        let max_err = prod
            .to_cols_array()
            .iter()
            .zip(gl_vp.to_cols_array())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        assert!(max_err < 1e-3, "P*V mismatch: max_err={max_err}");

        // Stale explicit_view_proj from a different camera MUST be ignored in favor of derived V/P!
        let stale_eye = Vec3::new(-50.0, 10.0, -30.0);
        let stale_v = Mat4::look_at_rh(stale_eye, Vec3::ZERO, Vec3::Y);
        let stale_p = Mat4::perspective_rh_gl(60.0_f32.to_radians(), 16.0 / 9.0, 0.1, 100.0);
        let mut frame = Frame::zeroed();
        frame.set_gl_view_proj(wgpu_vp, gl_vp, eye, Some((stale_v, stale_p)));
        let chosen_v = Mat4::from_cols_array_2d(&frame.view);
        let chosen_dist = (chosen_v * glam::Vec4::new(20.0, 0.0, 1.0, 1.0))
            .truncate()
            .length();
        assert!(
            (chosen_dist - 2.0).abs() < 1e-3,
            "stale explicit_view_proj leaked into secondary pass: dist={chosen_dist}"
        );
    }
}
