//! Kōmyō, a small Rust scene renderer.
#![forbid(unsafe_code)]
pub use glam;
mod world;
pub use world::World;
mod scene;
pub use scene::*;
mod glb;
pub use glb::{Rig, from_glb, from_glb_with_pose, from_glb_with_texture_limit, rigged_glb};
mod showcase;
pub use showcase::{Armillary, showcase, showcase_with_motion};
pub mod cas;
pub mod clip;
pub mod effects;
pub mod export_glb;
pub mod hoshi;
pub mod mcp;
pub mod mesh_ops;
pub mod motion;
pub mod oracle;
pub mod pipe;
pub mod primitives;
pub mod render;
pub mod stage;
mod streams;
pub use streams::from_streams;
#[cfg(target_arch = "wasm32")]
mod browser;
