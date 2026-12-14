//! Composable multi-pass render graph descriptors (`RenderTarget` + `RenderPass` + `BlitPostPass`
//! + `GenerateMipmap` + `ReadPixels`).
//!
//! Pure GPU-independent data layer used identically by both the WebGL 2 and WebGPU renderers
//! for 4x MSAA HDR targets, MRT G-buffers, `CHAR_LAYER`-isolated selective bloom, stencil masking,
//! `color_write: false` depth partitioning, Hi-Z mip pyramids, 3D LUT grading, and pixel readback.

use crate::{BlendMode, MAX_RAW_SHADERS, StencilState, TextureBindingSource, UniformValue};
use anyhow::{Result, ensure};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

/// Maximum number of concurrent user-allocated render targets (`0..32`).
pub const MAX_USER_RENDER_TARGETS: usize = 32;
/// Maximum number of cached named render-graph templates (`0..16`).
pub const MAX_SAVED_RENDER_GRAPHS: usize = 16;
/// Maximum simultaneous MRT color attachments per user render target (`1..=4`).
pub const MAX_MRT_ATTACHMENTS: usize = 4;
/// Maximum pixel count returned by a single [`RenderGraphCommand::ReadPixels`] readback (`256 x 256`).
pub const MAX_READ_PIXELS: u32 = 65_536;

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
    /// Single-channel 8-bit unsigned normalized (`R8` / `R8Unorm`, e.g. AO/mask targets).
    R8Unorm,
    /// Single-channel 16-bit float (`R16F` / `R16Float`, e.g. linear depth / Hi-Z).
    R16Float,
    /// Two-channel 16-bit float (`RG16F` / `Rg16Float`, e.g. half-res motion / normal XY).
    Rg16Float,
    /// Four-channel 32-bit unsigned integer (`RGBA32UI` / `Rgba32Uint`, e.g. visibility/ID buffers).
    Rgba32Uint,
}

/// Specification for allocating an offscreen render target with optional MSAA, MRT, mipmaps,
/// readable depth, and stencil buffer.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct RenderTargetDesc {
    pub width: u32,
    pub height: u32,
    pub format: RenderTargetFormat,
    /// When `true`, allocates a sampleable depth texture readable via
    /// [`TextureBindingSource::RenderTargetDepth`].
    pub depth: bool,
    /// Multisample anti-aliasing sample count (`1`, `2`, or `4`). When `> 1`, automatically
    /// resolves into sampleable 2D texture(s) at the end of each pass targeting this RT.
    pub samples: u32,
    /// When `true` alongside `depth: true`, uses a combined `DEPTH24_STENCIL8` buffer.
    pub stencil: bool,
    /// When `true`, enables mipmap filtering (`LINEAR_MIPMAP_LINEAR`) for `GenerateMipmap` pyramids.
    pub mipmaps: bool,
    /// Optional MRT attachment format list (`1..=4`). When empty, allocates one attachment of `format`.
    pub color_attachments: Vec<RenderTargetFormat>,
}

impl Default for RenderTargetDesc {
    fn default() -> Self {
        Self {
            width: 512,
            height: 512,
            format: RenderTargetFormat::Rgba16Float,
            depth: true,
            samples: 1,
            stencil: false,
            mipmaps: false,
            color_attachments: Vec::new(),
        }
    }
}

impl RenderTargetDesc {
    /// Effective color attachment formats (`1..=4`).
    #[must_use]
    pub fn effective_formats(&self) -> Vec<RenderTargetFormat> {
        if self.color_attachments.is_empty() {
            vec![self.format]
        } else {
            self.color_attachments.clone()
        }
    }

    /// Validate target dimensions (`1..=4096`), MSAA sample count (`1`, `2`, or `4`),
    /// and MRT attachment count (`<= 4`).
    ///
    /// # Errors
    /// Rejects invalid dimensions, unsupported sample counts, or excessive MRT attachments.
    pub fn validate(&self) -> Result<()> {
        ensure!(
            (1..=4096).contains(&self.width) && (1..=4096).contains(&self.height),
            "render target dimensions must be in 1..=4096"
        );
        ensure!(
            matches!(self.samples, 1 | 2 | 4),
            "render target samples must be 1, 2, or 4"
        );
        ensure!(
            self.color_attachments.len() <= MAX_MRT_ATTACHMENTS,
            "render target exceeds {MAX_MRT_ATTACHMENTS} MRT color attachments"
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
    /// Optional stencil clear value (`0..=255`, `None` preserves existing stencil).
    pub clear_stencil: Option<i32>,
    /// Optional pass-wide color write override (`Some(false)` for depth-only / `fpPartitionDepth`).
    pub color_write: Option<bool>,
    /// Optional pass-wide stencil state override.
    pub stencil: Option<StencilState>,
    /// Optional viewport rectangle `[x, y, width, height]` in target pixels.
    pub viewport: Option<[u32; 4]>,
    /// Optional scissor rectangle `[x, y, width, height]` in target pixels.
    pub scissor: Option<[u32; 4]>,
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
            clear_stencil: None,
            color_write: None,
            stencil: None,
            viewport: None,
            scissor: None,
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
    /// Validate finite clear values, viewport/scissor rectangles, light preset, clock, and view.
    ///
    /// # Errors
    /// Rejects non-finite values, out-of-range clear depth/stencil, zero viewport/scissor extents,
    /// or invalid light indices.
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
        if let Some(s) = self.clear_stencil {
            ensure!((0..=255).contains(&s), "clear_stencil must be in 0..=255");
        }
        if let Some(vp) = self.viewport {
            ensure!(vp[2] > 0 && vp[3] > 0, "viewport width/height must be > 0");
        }
        if let Some(sc) = self.scissor {
            ensure!(sc[2] > 0 && sc[3] > 0, "scissor width/height must be > 0");
        }
        if let Some(v) = self.view {
            ensure!(v.iter().all(|x| x.is_finite()), "non-finite pass view");
        }
        ensure!(self.seconds.is_finite(), "non-finite pass seconds");
        ensure!(self.light <= 3, "pass light preset must be in 0..=3");
        Ok(())
    }
}

/// Fullscreen post-processing / composite pass running a mounted raw shader slot (`0..1024`).
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct BlitPostPassDesc {
    /// Destination render target ID, or `None` to draw to the canvas/swapchain.
    pub target: Option<usize>,
    /// Raw shader slot (`0..1024`) mounted via `set_raw_shader`.
    pub shader_slot: usize,
    /// Optional RGBA clear color (`None` preserves existing destination contents for blending).
    pub clear_color: Option<[f32; 4]>,
    /// Blending equation used when compositing into the destination target.
    pub blend_mode: BlendMode,
    /// Optional pass color write toggle (`None` = `true`).
    pub color_write: Option<bool>,
    /// Optional pass stencil test/write state.
    pub stencil: Option<StencilState>,
    /// Optional viewport rectangle `[x, y, width, height]` in target pixels.
    pub viewport: Option<[u32; 4]>,
    /// Optional scissor rectangle `[x, y, width, height]` in target pixels.
    pub scissor: Option<[u32; 4]>,
    /// Optional per-pass texture binding overrides (`RenderTargetColor`, `RenderTargetAttachment`,
    /// `RenderTargetDepth`, `Scene3D`, etc.).
    pub textures: BTreeMap<String, TextureBindingSource>,
    /// Optional per-pass uniform overrides applied to `shader_slot` before drawing.
    pub uniforms: BTreeMap<String, UniformValue>,
}

impl BlitPostPassDesc {
    /// Validate shader slot, clear color, viewport/scissor, and custom uniform values.
    ///
    /// # Errors
    /// Rejects out-of-range shader slots, invalid rectangles, or non-finite clear/uniform values.
    pub fn validate(&self) -> Result<()> {
        ensure!(
            self.shader_slot < MAX_RAW_SHADERS,
            "blit post shader_slot out of range (max {MAX_RAW_SHADERS})"
        );
        if let Some(c) = self.clear_color {
            ensure!(c.iter().all(|v| v.is_finite()), "non-finite clear_color");
        }
        if let Some(vp) = self.viewport {
            ensure!(vp[2] > 0 && vp[3] > 0, "viewport width/height must be > 0");
        }
        if let Some(sc) = self.scissor {
            ensure!(sc[2] > 0 && sc[3] > 0, "scissor width/height must be > 0");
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
    /// Generate mipmaps for color attachment `attachment.unwrap_or(0)` of user render target `target`.
    GenerateMipmap {
        target: usize,
        attachment: Option<usize>,
    },
    /// Synchronous RGBA8 pixel readback from `target` (or canvas when `None`) into
    /// [`RenderGraphReceipt::read_pixels`].
    ReadPixels {
        target: Option<usize>,
        attachment: Option<usize>,
        x: u32,
        y: u32,
        width: u32,
        height: u32,
    },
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

enum StencilField {
    Bool(bool),
    State(StencilState),
}

impl<'de> Deserialize<'de> for StencilField {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct Vis;
        impl<'de> serde::de::Visitor<'de> for Vis {
            type Value = StencilField;
            fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                f.write_str("bool or StencilState object")
            }
            fn visit_bool<E: serde::de::Error>(self, v: bool) -> Result<Self::Value, E> {
                Ok(StencilField::Bool(v))
            }
            fn visit_map<A: serde::de::MapAccess<'de>>(
                self,
                map: A,
            ) -> Result<Self::Value, A::Error> {
                StencilState::deserialize(serde::de::value::MapAccessDeserializer::new(map))
                    .map(StencilField::State)
            }
        }
        deserializer.deserialize_any(Vis)
    }
}

#[derive(Default)]
enum WireClear<T> {
    #[default]
    Omitted,
    Null,
    Value(T),
}

impl<T> WireClear<T> {
    fn resolve(self, default_val: Option<T>) -> Option<T> {
        match self {
            Self::Omitted => default_val,
            Self::Null => None,
            Self::Value(v) => Some(v),
        }
    }

    fn into_option(self) -> Option<T> {
        match self {
            Self::Omitted | Self::Null => None,
            Self::Value(v) => Some(v),
        }
    }
}

fn deserialize_wire_clear<'de, T, D>(deserializer: D) -> Result<WireClear<T>, D::Error>
where
    T: Deserialize<'de>,
    D: serde::Deserializer<'de>,
{
    Ok(match Option::<T>::deserialize(deserializer)? {
        Some(v) => WireClear::Value(v),
        None => WireClear::Null,
    })
}

impl<'de> Deserialize<'de> for RenderGraphCommand {
    #[allow(clippy::too_many_lines)]
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        #[derive(Deserialize)]
        struct Wire {
            op: String,
            width: Option<u32>,
            height: Option<u32>,
            format: Option<RenderTargetFormat>,
            depth: Option<bool>,
            samples: Option<u32>,
            stencil: Option<StencilField>,
            mipmaps: Option<bool>,
            #[serde(default)]
            color_attachments: Vec<RenderTargetFormat>,
            id: Option<usize>,
            target: Option<usize>,
            attachment: Option<usize>,
            x: Option<u32>,
            y: Option<u32>,
            #[serde(default, deserialize_with = "deserialize_wire_clear")]
            clear_color: WireClear<[f32; 4]>,
            #[serde(default, deserialize_with = "deserialize_wire_clear")]
            clear_depth: WireClear<f32>,
            clear_stencil: Option<i32>,
            color_write: Option<bool>,
            viewport: Option<[u32; 4]>,
            scissor: Option<[u32; 4]>,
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
        let parse_stencil_state =
            |val: Option<StencilField>| -> Result<Option<StencilState>, D::Error> {
                match val {
                    None => Ok(None),
                    Some(StencilField::State(st)) => Ok(Some(st)),
                    Some(StencilField::Bool(_)) => Err(serde::de::Error::custom(
                        "pass stencil must be a StencilState object",
                    )),
                }
            };
        match w.op.as_str() {
            "create_target" => {
                let def = RenderTargetDesc::default();
                let stencil_flag = match w.stencil {
                    Some(StencilField::Bool(b)) => b,
                    None => def.stencil,
                    Some(StencilField::State(_)) => {
                        return Err(serde::de::Error::custom(
                            "create_target stencil must be bool",
                        ));
                    }
                };
                Ok(Self::CreateTarget(RenderTargetDesc {
                    width: w.width.unwrap_or(def.width),
                    height: w.height.unwrap_or(def.height),
                    format: w.format.unwrap_or(def.format),
                    depth: w.depth.unwrap_or(def.depth),
                    samples: w.samples.unwrap_or(def.samples),
                    stencil: stencil_flag,
                    mipmaps: w.mipmaps.unwrap_or(def.mipmaps),
                    color_attachments: w.color_attachments,
                }))
            }
            "destroy_target" => Ok(Self::DestroyTarget {
                id: w.id.ok_or_else(|| serde::de::Error::missing_field("id"))?,
            }),
            "render_pass" => {
                let def = RenderPassDesc::default();
                Ok(Self::RenderPass(Box::new(RenderPassDesc {
                    target: w.target,
                    clear_color: w.clear_color.resolve(def.clear_color),
                    clear_depth: w.clear_depth.resolve(def.clear_depth),
                    clear_stencil: w.clear_stencil,
                    color_write: w.color_write,
                    stencil: parse_stencil_state(w.stencil)?,
                    viewport: w.viewport,
                    scissor: w.scissor,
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
                clear_color: w.clear_color.into_option(),
                blend_mode: w.blend_mode.unwrap_or_default(),
                color_write: w.color_write,
                stencil: parse_stencil_state(w.stencil)?,
                viewport: w.viewport,
                scissor: w.scissor,
                textures: w.textures,
                uniforms: w.uniforms,
            }))),
            "generate_mipmap" => Ok(Self::GenerateMipmap {
                target: w
                    .target
                    .or(w.id)
                    .ok_or_else(|| serde::de::Error::missing_field("target"))?,
                attachment: w.attachment,
            }),
            "read_pixels" => Ok(Self::ReadPixels {
                target: w.target,
                attachment: w.attachment,
                x: w.x.unwrap_or(0),
                y: w.y.unwrap_or(0),
                width: w.width.unwrap_or(1),
                height: w.height.unwrap_or(1),
            }),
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
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub read_pixels: Vec<Vec<u8>>,
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{StencilFunc, StencilOp};

    #[test]
    fn render_graph_command_serde_and_validation() {
        let cmd = RenderGraphCommand::Execute {
            commands: vec![
                RenderGraphCommand::CreateTarget(RenderTargetDesc {
                    width: 1280,
                    height: 720,
                    format: RenderTargetFormat::Rgba16Float,
                    depth: true,
                    samples: 4,
                    stencil: true,
                    mipmaps: true,
                    color_attachments: vec![
                        RenderTargetFormat::Rgba16Float,
                        RenderTargetFormat::Rg16Float,
                    ],
                }),
                RenderGraphCommand::RenderPass(Box::new(RenderPassDesc {
                    target: Some(0),
                    layer_mask: Some(crate::CHAR_LAYER),
                    color_write: Some(false),
                    clear_stencil: Some(0),
                    stencil: Some(StencilState {
                        func: StencilFunc::Always,
                        reference: 1,
                        zpass_op: StencilOp::Replace,
                        ..StencilState::default()
                    }),
                    viewport: Some([0, 0, 640, 360]),
                    scissor: Some([10, 10, 620, 340]),
                    ..RenderPassDesc::default()
                })),
                RenderGraphCommand::GenerateMipmap {
                    target: 0,
                    attachment: Some(0),
                },
                RenderGraphCommand::BlitPostPass(Box::new(BlitPostPassDesc {
                    target: None,
                    shader_slot: 4,
                    blend_mode: BlendMode::Additive,
                    textures: BTreeMap::from([
                        ("u_scene".into(), TextureBindingSource::RenderTargetColor(0)),
                        (
                            "u_normal".into(),
                            TextureBindingSource::RenderTargetAttachment {
                                target: 0,
                                attachment: 1,
                            },
                        ),
                        ("u_depth".into(), TextureBindingSource::RenderTargetDepth(0)),
                        ("u_lut".into(), TextureBindingSource::Scene3D(0)),
                    ]),
                    uniforms: BTreeMap::from([("u_gain".into(), UniformValue::Float(1.25))]),
                    ..BlitPostPassDesc::default()
                })),
                RenderGraphCommand::ReadPixels {
                    target: Some(0),
                    attachment: Some(0),
                    x: 0,
                    y: 0,
                    width: 4,
                    height: 4,
                },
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
                ..RenderTargetDesc::default()
            }
            .validate()
            .is_err()
        );
        assert!(
            RenderTargetDesc {
                samples: 8,
                ..RenderTargetDesc::default()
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

    #[test]
    fn render_pass_explicit_null_clears_preserve_buffers() {
        let preserve: RenderGraphCommand = serde_json::from_str(
            r#"{"op":"render_pass","target":1,"clear_color":null,"clear_depth":null}"#,
        )
        .unwrap();
        match preserve {
            RenderGraphCommand::RenderPass(p) => {
                assert_eq!(p.clear_color, None);
                assert_eq!(p.clear_depth, None);
            }
            other => panic!("expected RenderPass, got {other:?}"),
        }
        let defaults: RenderGraphCommand =
            serde_json::from_str(r#"{"op":"render_pass","target":1}"#).unwrap();
        match defaults {
            RenderGraphCommand::RenderPass(p) => {
                assert_eq!(p.clear_color, Some([0.0, 0.0, 0.0, 0.0]));
                assert_eq!(p.clear_depth, Some(1.0));
            }
            other => panic!("expected RenderPass, got {other:?}"),
        }
    }
}
