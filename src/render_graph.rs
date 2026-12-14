//! Composable multi-pass render graph descriptors (`RenderTarget` + `RenderPass` + `BlitPostPass`).
//!
//! Pure GPU-independent data layer used identically by both the WebGL 2 and WebGPU renderers
//! for `CHAR_LAYER`-isolated selective bloom, custom depth/G-buffer passes, and 3D LUT grading.

use crate::{BlendMode, MAX_RAW_SHADERS, TextureBindingSource, UniformValue};
use anyhow::{Result, ensure};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

/// Maximum number of concurrent user-allocated render targets (`0..32`).
pub const MAX_USER_RENDER_TARGETS: usize = 32;
/// Maximum number of cached named render-graph templates (`0..16`).
pub const MAX_SAVED_RENDER_GRAPHS: usize = 16;

/// Color attachment pixel format for a user [`RenderTargetDesc`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RenderTargetFormat {
    /// Standard 8-bit unsigned normalized RGBA (`RGBA8` / `Rgba8Unorm`).
    #[default]
    Rgba8Unorm,
    /// Half-float linear HDR RGBA (`RGBA16F` / `Rgba16Float`).
    Rgba16Float,
    /// Two-channel 32-bit float (`RG32F` / `Rg32Float`, e.g. motion vectors or moments).
    Rg32Float,
}

/// Specification for allocating an offscreen render target with optional readable depth.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct RenderTargetDesc {
    pub width: u32,
    pub height: u32,
    pub format: RenderTargetFormat,
    /// When `true`, allocates a sampleable depth texture readable via
    /// [`TextureBindingSource::RenderTargetDepth`].
    pub depth: bool,
}

impl Default for RenderTargetDesc {
    fn default() -> Self {
        Self {
            width: 512,
            height: 512,
            format: RenderTargetFormat::Rgba16Float,
            depth: true,
        }
    }
}

impl RenderTargetDesc {
    /// Validate target dimensions (`1..=4096`).
    ///
    /// # Errors
    /// Rejects zero or oversized target dimensions.
    pub fn validate(&self) -> Result<()> {
        ensure!(
            (1..=4096).contains(&self.width) && (1..=4096).contains(&self.height),
            "render target dimensions must be in 1..=4096"
        );
        Ok(())
    }
}

/// One scene geometry pass targeting either a user render target (`Some(id)`) or the screen (`None`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct RenderPassDesc {
    /// Destination render target ID, or `None` to draw directly to the canvas/swapchain.
    pub target: Option<usize>,
    /// Optional RGBA clear color (`None` preserves existing target contents).
    pub clear_color: Option<[f32; 4]>,
    /// Optional depth clear value in `[0.0, 1.0]` (`None` preserves existing depth).
    pub clear_depth: Option<f32>,
    /// Optional 32-bit render layer bitmask override for this pass (e.g. `1 << 11` for `CHAR_LAYER`).
    pub layer_mask: Option<u32>,
    /// Optional scene-wide material index override for this pass.
    pub override_material: Option<usize>,
    /// Optional 19-float column-major view-projection `[0..16]` + eye `[16..19]`.
    pub view: Option<[f32; 19]>,
    /// Animation / shader clock in seconds.
    pub seconds: f32,
    /// Studio lighting preset (`0..=3`).
    pub light: u32,
    /// Wireframe rendering toggle.
    pub wireframe: bool,
}

impl Default for RenderPassDesc {
    fn default() -> Self {
        Self {
            target: None,
            clear_color: Some([0.0, 0.0, 0.0, 0.0]),
            clear_depth: Some(1.0),
            layer_mask: None,
            override_material: None,
            view: None,
            seconds: 0.0,
            light: 0,
            wireframe: false,
        }
    }
}

impl RenderPassDesc {
    /// Validate finite clear values, light preset, clock, and optional camera view floats.
    ///
    /// # Errors
    /// Rejects non-finite values, out-of-range clear depth, or invalid light indices.
    pub fn validate(&self) -> Result<()> {
        if let Some(c) = self.clear_color {
            ensure!(c.iter().all(|v| v.is_finite()), "non-finite clear_color");
        }
        if let Some(d) = self.clear_depth {
            ensure!(
                d.is_finite() && (0.0..=1.0).contains(&d),
                "clear_depth must be finite in 0..=1"
            );
        }
        if let Some(v) = self.view {
            ensure!(v.iter().all(|x| x.is_finite()), "non-finite pass view");
        }
        ensure!(self.seconds.is_finite(), "non-finite pass seconds");
        ensure!(self.light <= 3, "pass light preset must be in 0..=3");
        Ok(())
    }
}

/// Fullscreen post-processing / composite pass running a mounted raw shader slot (`0..128`).
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct BlitPostPassDesc {
    /// Destination render target ID, or `None` to draw to the canvas/swapchain.
    pub target: Option<usize>,
    /// Raw shader slot (`0..128`) mounted via `set_raw_shader`.
    pub shader_slot: usize,
    /// Optional RGBA clear color (`None` preserves existing destination contents for blending).
    pub clear_color: Option<[f32; 4]>,
    /// Blending equation used when compositing into the destination target.
    pub blend_mode: BlendMode,
    /// Optional per-pass texture binding overrides (`RenderTargetColor`, `RenderTargetDepth`, `Scene3D`, etc.).
    pub textures: BTreeMap<String, TextureBindingSource>,
    /// Optional per-pass uniform overrides applied to `shader_slot` before drawing.
    pub uniforms: BTreeMap<String, UniformValue>,
}

impl BlitPostPassDesc {
    /// Validate shader slot, clear color, and custom uniform values.
    ///
    /// # Errors
    /// Rejects out-of-range shader slots or non-finite clear/uniform values.
    pub fn validate(&self) -> Result<()> {
        ensure!(
            self.shader_slot < MAX_RAW_SHADERS,
            "blit post shader_slot out of range (max {MAX_RAW_SHADERS})"
        );
        if let Some(c) = self.clear_color {
            ensure!(c.iter().all(|v| v.is_finite()), "non-finite clear_color");
        }
        for (name, val) in &self.uniforms {
            ensure!(
                !name.is_empty() && name.len() <= 64,
                "invalid blit uniform name"
            );
            val.validate()?;
        }
        Ok(())
    }
}

/// Unified render-graph command accepted by `Viewer::renderGraph(cmdJson)` and both renderers.
#[derive(Clone, Debug, PartialEq, Serialize)]
#[serde(tag = "op", rename_all = "snake_case")]
pub enum RenderGraphCommand {
    CreateTarget(RenderTargetDesc),
    DestroyTarget {
        id: usize,
    },
    RenderPass(Box<RenderPassDesc>),
    BlitPostPass(Box<BlitPostPassDesc>),
    Execute {
        commands: Vec<RenderGraphCommand>,
    },
    DefineGraph {
        id: usize,
        commands: Vec<RenderGraphCommand>,
    },
    RunGraph {
        id: usize,
        seconds: Option<f32>,
        view: Option<[f32; 19]>,
    },
}

impl<'de> Deserialize<'de> for RenderGraphCommand {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        #[derive(Deserialize)]
        struct Wire {
            op: String,
            width: Option<u32>,
            height: Option<u32>,
            format: Option<RenderTargetFormat>,
            depth: Option<bool>,
            id: Option<usize>,
            target: Option<usize>,
            clear_color: Option<[f32; 4]>,
            clear_depth: Option<f32>,
            layer_mask: Option<u32>,
            override_material: Option<usize>,
            view: Option<[f32; 19]>,
            seconds: Option<f32>,
            light: Option<u32>,
            wireframe: Option<bool>,
            shader_slot: Option<usize>,
            blend_mode: Option<BlendMode>,
            #[serde(default)]
            textures: BTreeMap<String, TextureBindingSource>,
            #[serde(default)]
            uniforms: BTreeMap<String, UniformValue>,
            #[serde(default)]
            commands: Vec<RenderGraphCommand>,
        }
        let w = Wire::deserialize(deserializer)?;
        match w.op.as_str() {
            "create_target" => {
                let def = RenderTargetDesc::default();
                Ok(Self::CreateTarget(RenderTargetDesc {
                    width: w.width.unwrap_or(def.width),
                    height: w.height.unwrap_or(def.height),
                    format: w.format.unwrap_or(def.format),
                    depth: w.depth.unwrap_or(def.depth),
                }))
            }
            "destroy_target" => Ok(Self::DestroyTarget {
                id: w.id.ok_or_else(|| serde::de::Error::missing_field("id"))?,
            }),
            "render_pass" => {
                let def = RenderPassDesc::default();
                Ok(Self::RenderPass(Box::new(RenderPassDesc {
                    target: w.target,
                    clear_color: w.clear_color.or(def.clear_color),
                    clear_depth: w.clear_depth.or(def.clear_depth),
                    layer_mask: w.layer_mask,
                    override_material: w.override_material,
                    view: w.view,
                    seconds: w.seconds.unwrap_or(def.seconds),
                    light: w.light.unwrap_or(def.light),
                    wireframe: w.wireframe.unwrap_or(def.wireframe),
                })))
            }
            "blit_post_pass" => Ok(Self::BlitPostPass(Box::new(BlitPostPassDesc {
                target: w.target,
                shader_slot: w.shader_slot.unwrap_or(0),
                clear_color: w.clear_color,
                blend_mode: w.blend_mode.unwrap_or_default(),
                textures: w.textures,
                uniforms: w.uniforms,
            }))),
            "execute" => Ok(Self::Execute {
                commands: w.commands,
            }),
            "define_graph" => Ok(Self::DefineGraph {
                id: w.id.ok_or_else(|| serde::de::Error::missing_field("id"))?,
                commands: w.commands,
            }),
            "run_graph" => Ok(Self::RunGraph {
                id: w.id.ok_or_else(|| serde::de::Error::missing_field("id"))?,
                seconds: w.seconds,
                view: w.view,
            }),
            other => Err(serde::de::Error::custom(format!(
                "unknown render_graph op '{other}'"
            ))),
        }
    }
}

/// Receipt returned from executing one [`RenderGraphCommand`] or batch.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct RenderGraphReceipt {
    pub created_targets: Vec<usize>,
    pub passes_executed: usize,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn render_graph_command_serde_and_validation() {
        let cmd = RenderGraphCommand::Execute {
            commands: vec![
                RenderGraphCommand::CreateTarget(RenderTargetDesc {
                    width: 1280,
                    height: 720,
                    format: RenderTargetFormat::Rgba16Float,
                    depth: true,
                }),
                RenderGraphCommand::RenderPass(Box::new(RenderPassDesc {
                    target: Some(0),
                    layer_mask: Some(crate::CHAR_LAYER),
                    ..RenderPassDesc::default()
                })),
                RenderGraphCommand::BlitPostPass(Box::new(BlitPostPassDesc {
                    target: None,
                    shader_slot: 4,
                    blend_mode: BlendMode::Additive,
                    textures: BTreeMap::from([
                        ("u_scene".into(), TextureBindingSource::RenderTargetColor(0)),
                        ("u_depth".into(), TextureBindingSource::RenderTargetDepth(0)),
                        ("u_lut".into(), TextureBindingSource::Scene3D(0)),
                    ]),
                    uniforms: BTreeMap::from([("u_gain".into(), UniformValue::Float(1.25))]),
                    ..BlitPostPassDesc::default()
                })),
            ],
        };
        let json = serde_json::to_string(&cmd).unwrap();
        let parsed: RenderGraphCommand = serde_json::from_str(&json).unwrap();
        assert_eq!(parsed, cmd);

        assert!(
            RenderTargetDesc {
                width: 0,
                height: 64,
                format: RenderTargetFormat::Rgba8Unorm,
                depth: false,
            }
            .validate()
            .is_err()
        );
        assert!(
            BlitPostPassDesc {
                shader_slot: MAX_RAW_SHADERS,
                ..BlitPostPassDesc::default()
            }
            .validate()
            .is_err()
        );
    }
}
