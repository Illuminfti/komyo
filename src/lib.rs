//! Kōmyō, a small Rust scene renderer.
#![forbid(unsafe_code)]
pub use glam;
mod world;
pub use world::World;
mod scene;
pub use scene::*;
mod glb;
pub use glb::{
    Rig, SpringBoneSolver, SpringChain, SpringCollider, SpringColliderShape, SpringJoint,
    VrmFirstPersonAnnotation, VrmFirstPersonMode, VrmSpringBoneConfig, extract_glb_image_slices,
    from_glb, from_glb_with_images, from_glb_with_pose, from_glb_with_texture_limit, rigged_glb,
    rigged_glb_with_images,
};
mod showcase;
pub use showcase::{Armillary, showcase, showcase_with_motion};
pub mod assets;
pub mod bvh;
pub mod cas;
pub mod clip;
pub mod curves;
pub mod effects;
pub mod export_glb;
pub mod hdr;
pub use hdr::{HdrImage, IblPrefilter};
pub mod hoshi;
pub mod ksl;
pub use ksl::{CompiledKslMaterial, CompiledKslPost, KslGraph};
pub mod raw_shader;
pub use raw_shader::{
    MAX_CUSTOM_VERTEX_ATTRS, MAX_RAW_SHADER_TEXTURES, MAX_RAW_SHADERS, RawShaderDesc,
    TextureBindingSource, UniformValue,
};
#[cfg(not(target_arch = "wasm32"))]
pub mod mcp;
pub mod mesh_ops;
pub use mesh_ops::CsgOp;
pub mod motion;
pub mod oracle;
pub mod particles;
pub use particles::ParticleInstance;
pub mod pathtrace;
pub use pathtrace::{PathTraceConfig, PathTraceResult};
pub mod physics;
pub use physics::PhysicsWorld;
pub mod pipe;
pub mod primitives;
pub mod render;
pub mod splat;
pub use splat::{SplatCloud, SplatGpuInstance, SplatInfo};
pub mod stage;
mod streams;
pub use streams::from_streams;
pub mod textures;
pub use textures::ProceduralTexture;
#[cfg(target_arch = "wasm32")]
mod browser;
