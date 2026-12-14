//! Core backend-agnostic camera, view, and frame-uniform types shared by WebGPU and WebGL 2.

use crate::Bounds;
use anyhow::{Result, ensure};
use bytemuck::{Pod, Zeroable};
use glam::{Mat4, Vec3};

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
}
impl Frame {
    // Viewport edges are limited to 8192 and the preset is in 0..4.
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
        let view_proj = Mat4::perspective_rh(fov, aspect, near, distance + radius * 2.5)
            * Mat4::look_at_rh(eye, b.center, Vec3::Y);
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
