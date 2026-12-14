//! Kōmyō, a small Rust scene renderer.
#![forbid(unsafe_code)]
pub use glam;
mod world;
pub use world::World;
mod scene;
pub use scene::*;
mod glb;
pub use glb::{
    DracoPrimitiveInfo, Rig, SpringBoneSolver, SpringChain, SpringCollider, SpringColliderShape,
    SpringJoint, VrmExpression, VrmExpressionBind, VrmFirstPersonAnnotation, VrmFirstPersonMode,
    VrmLookAtConfig, VrmLookAtRangeMap, VrmSpringBoneConfig, decode_index_buffer,
    decode_index_sequence, decode_vertex_buffer, extract_glb_image_slices, extract_glb_ktx2_slices,
    from_glb, from_glb_with_images, from_glb_with_pose, from_glb_with_pretranscoded_ktx2,
    from_glb_with_texture_limit, inspect_draco_primitives, rigged_glb, rigged_glb_with_images,
    rigged_glb_with_pretranscoded_ktx2,
};
#[cfg(feature = "extras")]
mod showcase;
#[cfg(feature = "extras")]
pub use showcase::{Armillary, showcase, showcase_with_motion};
#[cfg(feature = "extras")]
pub mod assets;
#[cfg(feature = "extras")]
pub mod bvh;
#[cfg(feature = "extras")]
pub mod cas;
pub mod clip;
#[cfg(feature = "extras")]
pub mod curves;
#[cfg(feature = "extras")]
pub mod effects;
#[cfg(feature = "extras")]
pub mod export_glb;
pub mod hdr;
pub use hdr::{HdrImage, IblPrefilter};
#[cfg(feature = "extras")]
pub mod hoshi;
#[cfg(feature = "extras")]
pub mod ksl;
#[cfg(feature = "extras")]
pub use ksl::{CompiledKslMaterial, CompiledKslPost, KslGraph};
pub mod raw_shader;
pub use raw_shader::{
    MAX_CUSTOM_VERTEX_ATTRS, MAX_RAW_SHADER_TEXTURES, MAX_RAW_SHADERS, RawShaderDesc, ShaderHooks,
    TextureBindingSource, UniformValue,
};
pub mod render_graph;
pub use render_graph::{
    BlitPostPassDesc, MAX_MRT_ATTACHMENTS, MAX_READ_PIXELS, MAX_SAVED_RENDER_GRAPHS,
    MAX_USER_RENDER_TARGETS, RenderGraphCommand, RenderGraphReceipt, RenderPassDesc,
    RenderTargetDesc, RenderTargetFormat,
};
pub mod ktx2;
pub use ktx2::{
    CompressedMipLevel, CompressedTexture, CompressedTextureFormat, Ktx2Decoded,
    Ktx2Supercompression, decode_ktx2, decode_ktx2_lazy, encode_ktx2, transcode_ktx2_packed,
    unpack_pretranscoded_ktx2,
};
#[cfg(all(not(target_arch = "wasm32"), feature = "extras"))]
pub mod mcp;
#[cfg(feature = "extras")]
pub mod mesh_ops;
#[cfg(feature = "extras")]
pub use mesh_ops::CsgOp;
pub mod motion;
#[cfg(feature = "extras")]
pub mod oracle;
pub mod particles;
pub use particles::ParticleInstance;
#[cfg(feature = "extras")]
pub mod pathtrace;
#[cfg(feature = "extras")]
pub use pathtrace::{PathTraceConfig, PathTraceResult};
#[cfg(feature = "extras")]
pub mod physics;
#[cfg(feature = "extras")]
pub use physics::PhysicsWorld;
#[cfg(feature = "extras")]
pub mod pipe;
#[cfg(feature = "extras")]
pub mod primitives;
pub mod render;
#[cfg(feature = "extras")]
pub mod splat;
#[cfg(feature = "extras")]
pub use splat::{SplatCloud, SplatGpuInstance, SplatInfo};
#[cfg(feature = "extras")]
pub mod stage;
mod streams;
pub use streams::from_streams;
#[cfg(feature = "extras")]
pub mod textures;
#[cfg(feature = "extras")]
pub use textures::ProceduralTexture;
#[cfg(all(target_arch = "wasm32", feature = "full"))]
mod browser;
#[cfg(all(target_arch = "wasm32", feature = "webgl", not(feature = "full")))]
mod browser_core;
