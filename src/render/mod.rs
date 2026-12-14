//! Shared rendering path for browser surfaces and native texture targets.
mod core_types;
pub use core_types::{Camera, View};
pub(crate) use core_types::{Frame, check_size};
#[cfg(all(target_arch = "wasm32", feature = "webgl"))]
mod gl_cmd;
pub(crate) mod meshopt;
#[cfg(all(not(target_arch = "wasm32"), feature = "webgpu", feature = "extras"))]
mod native;
pub(crate) mod plan;
#[cfg(feature = "webgpu")]
mod skin;
#[cfg(all(target_arch = "wasm32", feature = "webgl"))]
pub(crate) mod webgl;
#[cfg(all(target_arch = "wasm32", feature = "webgl"))]
mod webgl_shaders;
#[cfg(all(not(target_arch = "wasm32"), feature = "webgpu", feature = "extras"))]
pub use native::{save_frame, save_png};
#[cfg(feature = "webgpu")]
mod pipelines;
#[cfg(feature = "webgpu")]
mod resources;
#[cfg(feature = "webgpu")]
mod wgpu_backend;
#[cfg(feature = "webgpu")]
use crate::{Material, Vertex};
#[cfg(feature = "webgpu")]
use plan::Pose;
#[cfg(feature = "webgpu")]
use wgpu::{self as gpu, TextureFormat as Format};
#[cfg(feature = "webgpu")]
pub use wgpu_backend::{Renderer, request_device};
#[cfg(feature = "webgpu")]
const DEPTH: Format = Format::Depth24Plus;
