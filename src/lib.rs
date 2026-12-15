//! Kōmyō, a small Rust scene renderer.
#![forbid(unsafe_code)]
#[cfg(not(all(
    any(feature = "voxel-wasm", feature = "ozz-wasm"),
    not(feature = "full"),
    not(feature = "webgl"),
    not(feature = "assets-worker")
)))]
pub(crate) mod bin_codec;
#[cfg(not(all(
    any(
        feature = "assets-worker",
        feature = "voxel-wasm",
        feature = "ozz-wasm"
    ),
    not(feature = "full"),
    not(feature = "webgl")
)))]
pub(crate) mod core_json;
#[cfg(not(all(
    any(feature = "voxel-wasm", feature = "ozz-wasm"),
    not(feature = "full"),
    not(feature = "webgl"),
    not(feature = "assets-worker")
)))]
pub(crate) mod mini_json;
#[cfg(not(all(
    any(feature = "voxel-wasm", feature = "ozz-wasm"),
    not(feature = "full"),
    not(feature = "webgl"),
    not(feature = "assets-worker")
)))]
pub(crate) mod small_map;
pub use glam;
#[cfg(not(all(
    any(feature = "voxel-wasm", feature = "ozz-wasm"),
    not(feature = "full"),
    not(feature = "webgl"),
    not(feature = "assets-worker")
)))]
pub use small_map::SmallMap;
#[cfg(not(all(
    any(
        feature = "assets-worker",
        feature = "voxel-wasm",
        feature = "ozz-wasm"
    ),
    not(feature = "full"),
    not(feature = "webgl")
)))]
mod world;
#[cfg(not(all(
    any(
        feature = "assets-worker",
        feature = "voxel-wasm",
        feature = "ozz-wasm"
    ),
    not(feature = "full"),
    not(feature = "webgl")
)))]
pub use world::World;
#[cfg(not(all(
    any(feature = "voxel-wasm", feature = "ozz-wasm"),
    not(feature = "full"),
    not(feature = "webgl"),
    not(feature = "assets-worker")
)))]
mod scene;
#[cfg(not(all(
    any(feature = "voxel-wasm", feature = "ozz-wasm"),
    not(feature = "full"),
    not(feature = "webgl"),
    not(feature = "assets-worker")
)))]
pub use scene::*;
#[cfg(not(all(
    any(feature = "voxel-wasm", feature = "ozz-wasm"),
    not(feature = "full"),
    not(feature = "webgl"),
    not(feature = "assets-worker")
)))]
mod glb;
#[cfg(feature = "glb-parse")]
pub use glb::{
    DracoPrimitiveInfo, decode_index_buffer, decode_index_sequence, decode_vertex_buffer,
    extract_glb_image_slices, extract_glb_ktx2_slices, from_glb, from_glb_with_images,
    from_glb_with_pose, from_glb_with_pretranscoded_ktx2, from_glb_with_texture_limit,
    inspect_draco_primitives, rigged_glb, rigged_glb_with_images,
    rigged_glb_with_pretranscoded_ktx2,
};
#[cfg(not(all(
    any(feature = "voxel-wasm", feature = "ozz-wasm"),
    not(feature = "full"),
    not(feature = "webgl"),
    not(feature = "assets-worker")
)))]
pub use glb::{
    Rig, SpringBoneSolver, SpringChain, SpringCollider, SpringColliderShape, SpringJoint,
    VrmExpression, VrmExpressionBind, VrmFirstPersonAnnotation, VrmFirstPersonMode,
    VrmLookAtConfig, VrmLookAtRangeMap, VrmMaterialColorBind, VrmSpringBoneConfig, VrmaClip,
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
#[cfg(not(all(
    any(feature = "voxel-wasm", feature = "ozz-wasm"),
    not(feature = "full"),
    not(feature = "webgl"),
    not(feature = "assets-worker")
)))]
pub mod clip;
#[cfg(feature = "extras")]
pub mod curves;
#[cfg(feature = "extras")]
pub mod effects;
#[cfg(feature = "extras")]
pub mod export_glb;
#[cfg(not(all(
    any(feature = "voxel-wasm", feature = "ozz-wasm"),
    not(feature = "full"),
    not(feature = "webgl"),
    not(feature = "assets-worker")
)))]
pub mod hdr;
#[cfg(not(all(
    any(feature = "voxel-wasm", feature = "ozz-wasm"),
    not(feature = "full"),
    not(feature = "webgl"),
    not(feature = "assets-worker")
)))]
pub use hdr::{HdrImage, IblPrefilter};
#[cfg(feature = "extras")]
pub mod hoshi;
#[cfg(feature = "extras")]
pub mod ksl;
#[cfg(feature = "extras")]
pub use ksl::{CompiledKslMaterial, CompiledKslPost, KslGraph};
#[cfg(not(all(
    any(feature = "voxel-wasm", feature = "ozz-wasm"),
    not(feature = "full"),
    not(feature = "webgl"),
    not(feature = "assets-worker")
)))]
pub mod raw_shader;
#[cfg(not(all(
    any(feature = "voxel-wasm", feature = "ozz-wasm"),
    not(feature = "full"),
    not(feature = "webgl"),
    not(feature = "assets-worker")
)))]
pub use raw_shader::{
    MAX_CUSTOM_VERTEX_ATTRS, MAX_RAW_SHADER_TEXTURES, MAX_RAW_SHADERS, RawShaderDesc, ShaderHooks,
    TextureBindingSource, UniformValue,
};
#[cfg(not(all(
    any(feature = "voxel-wasm", feature = "ozz-wasm"),
    not(feature = "full"),
    not(feature = "webgl"),
    not(feature = "assets-worker")
)))]
pub mod render_graph;
#[cfg(not(all(
    any(feature = "voxel-wasm", feature = "ozz-wasm"),
    not(feature = "full"),
    not(feature = "webgl"),
    not(feature = "assets-worker")
)))]
pub use render_graph::{
    BlitPostPassDesc, FrontFace, MAX_MRT_ATTACHMENTS, MAX_READ_PIXELS, MAX_SAVED_RENDER_GRAPHS,
    MAX_USER_RENDER_TARGETS, RenderGraphCommand, RenderGraphReceipt, RenderPassDesc,
    RenderTargetDesc, RenderTargetFormat,
};
#[cfg(not(all(
    any(feature = "voxel-wasm", feature = "ozz-wasm"),
    not(feature = "full"),
    not(feature = "webgl"),
    not(feature = "assets-worker")
)))]
pub mod ktx2;
#[cfg(feature = "ktx2-transcode")]
pub use ktx2::transcode_ktx2_packed;
#[cfg(not(all(
    any(feature = "voxel-wasm", feature = "ozz-wasm"),
    not(feature = "full"),
    not(feature = "webgl"),
    not(feature = "assets-worker")
)))]
pub use ktx2::{
    CompressedMipLevel, CompressedTexture, CompressedTextureFormat, Ktx2Decoded,
    Ktx2Supercompression, unpack_pretranscoded_ktx2,
};
#[cfg(any(feature = "glb-parse", feature = "ktx2-transcode", feature = "extras"))]
pub use ktx2::{decode_ktx2, decode_ktx2_lazy, encode_ktx2};
#[cfg(all(not(target_arch = "wasm32"), feature = "extras"))]
pub mod mcp;
#[cfg(feature = "extras")]
pub mod mesh_ops;
#[cfg(feature = "extras")]
pub use mesh_ops::CsgOp;
#[cfg(not(all(
    any(feature = "voxel-wasm", feature = "ozz-wasm"),
    not(feature = "full"),
    not(feature = "webgl"),
    not(feature = "assets-worker")
)))]
pub mod motion;
#[cfg(feature = "extras")]
pub mod oracle;
#[cfg(not(all(
    any(
        feature = "assets-worker",
        feature = "voxel-wasm",
        feature = "ozz-wasm"
    ),
    not(feature = "full"),
    not(feature = "webgl")
)))]
pub mod particles;
#[cfg(not(all(
    any(
        feature = "assets-worker",
        feature = "voxel-wasm",
        feature = "ozz-wasm"
    ),
    not(feature = "full"),
    not(feature = "webgl")
)))]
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
#[cfg(not(all(
    any(
        feature = "assets-worker",
        feature = "voxel-wasm",
        feature = "ozz-wasm"
    ),
    not(feature = "full"),
    not(feature = "webgl")
)))]
pub mod render;
#[cfg(feature = "extras")]
pub mod splat;
#[cfg(feature = "extras")]
pub use splat::{SplatCloud, SplatGpuInstance, SplatInfo};
#[cfg(feature = "extras")]
pub mod stage;
#[cfg(not(all(
    any(
        feature = "assets-worker",
        feature = "voxel-wasm",
        feature = "ozz-wasm"
    ),
    not(feature = "full"),
    not(feature = "webgl")
)))]
mod streams;
#[cfg(not(all(
    any(
        feature = "assets-worker",
        feature = "voxel-wasm",
        feature = "ozz-wasm"
    ),
    not(feature = "full"),
    not(feature = "webgl")
)))]
pub use streams::from_streams;
#[cfg(feature = "extras")]
pub mod textures;
#[cfg(feature = "extras")]
pub use textures::ProceduralTexture;
#[cfg(feature = "voxel")]
pub mod voxel;
#[cfg(feature = "voxel")]
pub use voxel::{
    BuildingStamp, CapsuleResolution, CarveReceipt, ChunkKey, ChunkMesh, DESTRUCT_ANCHORED,
    DESTRUCT_INDESTRUCTIBLE, DestructionCluster, DestructionRayHit, DestructionWorld,
    DetachedCluster, FracturedCluster, FracturedPieceInfo, VoxelEditOp, VoxelMaterialDef,
    VoxelMaterialPalette, VoxelMeshMode, VoxelRayHit, VoxelStats, VoxelWorld, shibuya_mat,
};
#[cfg(feature = "ozz")]
pub mod ozz;
#[cfg(feature = "ozz")]
pub use ozz::{
    BlendingJob, BlendingLayer, IkAimJob, IkTwoBoneJob, IkTwoBoneOutput, LocalToModelJob,
    OzzAnimation, OzzSkeleton, SamplingContext, SamplingJob, SoaQuat, SoaTransform, SoaVec3,
    build_skin_palette, sample_clip,
};
#[cfg(all(target_arch = "wasm32", feature = "full"))]
mod browser;
#[cfg(all(
    target_arch = "wasm32",
    feature = "assets-worker",
    not(feature = "full"),
    not(feature = "webgl")
))]
mod browser_assets;
#[cfg(all(target_arch = "wasm32", feature = "webgl", not(feature = "full")))]
mod browser_core;
#[cfg(all(
    target_arch = "wasm32",
    feature = "ozz-wasm",
    not(feature = "full"),
    not(feature = "webgl")
))]
mod browser_ozz;
#[cfg(all(
    target_arch = "wasm32",
    feature = "voxel-wasm",
    not(feature = "full"),
    not(feature = "webgl")
))]
mod browser_voxel;

/// Compact `f32::powf` delegating to native `Math.pow` on slim `core-webgl` WASM to avoid
/// pulling in `libm::powf` (~1.6 KiB).
#[cfg(all(target_arch = "wasm32", feature = "webgl", not(feature = "full")))]
#[inline]
#[allow(clippy::cast_possible_truncation)]
pub(crate) fn fast_powf(base: f32, exp: f32) -> f32 {
    js_sys::Math::pow(f64::from(base), f64::from(exp)) as f32
}

/// Compact `f32::powf` (standard `f32::powf` outside slim `core-webgl`).
#[cfg(not(all(target_arch = "wasm32", feature = "webgl", not(feature = "full"))))]
#[inline]
#[allow(dead_code)]
pub(crate) fn fast_powf(base: f32, exp: f32) -> f32 {
    base.powf(exp)
}

/// Compact `O(n log n)` in-place heapsort avoiding stdlib `driftSort` monomorphization bloat
/// (~54 KiB raw in `wasm32` `core-webgl`).
#[allow(dead_code)]
pub(crate) fn compact_sort_by<T, F>(slice: &mut [T], mut cmp: F)
where
    F: FnMut(&T, &T) -> std::cmp::Ordering,
{
    fn sift_down<T, F>(s: &mut [T], mut root: usize, end: usize, cmp: &mut F)
    where
        F: FnMut(&T, &T) -> std::cmp::Ordering,
    {
        loop {
            let child = root * 2 + 1;
            if child >= end {
                break;
            }
            let mut swap = root;
            if cmp(&s[swap], &s[child]).is_lt() {
                swap = child;
            }
            if child + 1 < end && cmp(&s[swap], &s[child + 1]).is_lt() {
                swap = child + 1;
            }
            if swap == root {
                break;
            }
            s.swap(root, swap);
            root = swap;
        }
    }
    let len = slice.len();
    if len <= 1 {
        return;
    }
    let mut start = len / 2;
    while start > 0 {
        start -= 1;
        sift_down(slice, start, len, &mut cmp);
    }
    let mut end = len;
    while end > 1 {
        end -= 1;
        slice.swap(0, end);
        sift_down(slice, 0, end, &mut cmp);
    }
}
