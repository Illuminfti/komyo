//! Slim WebGL 2 game-runtime WASM binding (`--no-default-features --features core-webgl`).
//!
//! Exposes 100% of production game-engine capabilities (Gates 1-6: unrestricted raw GLSL 300 es
//! shaders, full GPU pipeline state, 3D LUTs, render layers, `MToon`, shadow ergonomics,
//! simultaneous GPU skinning + 256 sparse GPU morphs, live mutable scene graph, streaming cloth
//! vertex sub-uploads, VRM 1.0/0.x + `SpringBone` physics, multi-pass `RenderTarget` graph, KTX2
//! GPU-compressed textures, `EXT_meshopt_compression`, `KHR_draco_mesh_compression` inspection,
//! `KHR_parallel_shader_compile` async prewarm, and zero-copy WASM transform views) without
//! offline pathtracer, 3DGS splats, physics, CSG, KSL, or showcase bloat (`<= 450 KiB` gzipped).

use crate::core_json::{
    parse_environment, parse_instance_state, parse_raw_shader_desc, parse_render_graph_cmd,
    parse_sampler_filter, parse_sampler_wrap, parse_scene_mutations, parse_sidecar_skin_spec,
    parse_texture_sampler, parse_uniforms_map, patch_material_json, write_core_rig_info,
    write_core_stats, write_mutation_receipt, write_render_graph_receipt, write_sidecar_receipt,
};
#[cfg(feature = "glb-parse")]
use crate::core_json::{write_draco_primitives, write_image_slices, write_ktx2_slices};
#[cfg(feature = "glb-parse")]
use crate::from_glb;
use crate::mini_json::{JsonVal, parse as parse_json};
use crate::{
    CustomVertexAttr, EnvironmentConfig, Geometry, Instance, MAX_CUSTOM_VERTEX_ATTRS,
    MAX_MORPH_TARGETS, MAX_RAW_SHADERS, Material, MorphTargetData, Scene, SpringCollider,
    SpringColliderShape, Texture, Texture3D, Texture3DFormat, TextureFormat2D, TextureSampler,
    UniformValue, Vertex, VrmaClip, World, from_streams,
    render::{
        Camera, View,
        webgl::{ContextOptions, WebGl2Renderer},
    },
};
use wasm_bindgen::{JsCast, prelude::*};

const TRANSFORM_CACHE_MAX_FLOATS: usize = 8192;

#[inline(never)]
#[allow(clippy::needless_pass_by_value)]
fn error(e: anyhow::Error) -> JsValue {
    JsValue::from_str(&e.to_string())
}

#[inline(never)]
fn err_str(msg: &str) -> JsValue {
    JsValue::from_str(msg)
}

#[inline(never)]
fn to_u32(n: usize) -> Result<u32, JsValue> {
    u32::try_from(n).map_err(|_| err_str("integer overflow"))
}

#[inline(never)]
fn copy_f32<'a>(scratch: &'a mut Vec<f32>, src: &js_sys::Float32Array) -> &'a [f32] {
    let n = src.length() as usize;
    scratch.resize(n, 0.0);
    src.copy_to(scratch);
    scratch
}

#[inline(never)]
fn copy_vec3_js(src: &js_sys::Float32Array) -> Result<Vec<[f32; 3]>, JsValue> {
    let len = src.length() as usize;
    if !len.is_multiple_of(3) {
        return Err(err_str("expected flat vec3 Float32Array"));
    }
    let mut flat = vec![0.0_f32; len];
    src.copy_to(&mut flat);
    Ok(bytemuck::cast_slice(&flat).to_vec())
}

#[inline(never)]
fn copy_vec4_js(src: &js_sys::Float32Array) -> Result<Vec<[f32; 4]>, JsValue> {
    let len = src.length() as usize;
    if !len.is_multiple_of(4) {
        return Err(err_str("expected flat vec4 Float32Array"));
    }
    let mut flat = vec![0.0_f32; len];
    src.copy_to(&mut flat);
    Ok(bytemuck::cast_slice(&flat).to_vec())
}

#[inline(never)]
fn matrix(root: &[f32]) -> Result<glam::Mat4, JsValue> {
    if root.len() != 16 {
        return Err(err_str("expected a column-major 4x4 transform"));
    }
    Ok(glam::Mat4::from_cols_slice(root))
}

#[inline(never)]
fn matrix_js(root: &js_sys::Float32Array) -> Result<glam::Mat4, JsValue> {
    if root.length() != 16 {
        return Err(err_str("expected a column-major 4x4 transform"));
    }
    let mut arr = [0.0_f32; 16];
    root.copy_to(&mut arr);
    Ok(glam::Mat4::from_cols_array(&arr))
}

#[inline(never)]
fn copy_opt_f32_slice(
    arr: Option<&js_sys::Float32Array>,
    dst: &mut [f32],
    msg: &str,
) -> Result<bool, JsValue> {
    let Some(a) = arr else {
        return Ok(false);
    };
    if a.length() == 0 {
        return Ok(false);
    }
    if (a.length() as usize) != dst.len() {
        return Err(err_str(msg));
    }
    a.copy_to(dst);
    Ok(true)
}

#[inline]
fn copy_opt_f32_arr<const N: usize>(
    arr: Option<&js_sys::Float32Array>,
    msg: &str,
) -> Result<Option<[f32; N]>, JsValue> {
    let mut v = [0.0_f32; N];
    if copy_opt_f32_slice(arr, &mut v, msg)? {
        Ok(Some(v))
    } else {
        Ok(None)
    }
}

#[inline(never)]
fn parse_opt_sampler(
    sampler_json: Option<&str>,
    default_mips: bool,
) -> Result<TextureSampler, JsValue> {
    match sampler_json {
        Some(s) if !s.trim().is_empty() => {
            let mut parsed = parse_texture_sampler(s).map_err(error)?;
            if !s.contains("\"mipmaps\"") && !parsed.is_hdr_rgbm && default_mips {
                parsed.mipmaps = true;
            }
            Ok(parsed)
        }
        _ => Ok(TextureSampler {
            mipmaps: default_mips,
            ..TextureSampler::default()
        }),
    }
}

#[inline(never)]
fn wasm_f32_view(staging: &[f32]) -> Option<js_sys::Float32Array> {
    let byte_offset = u32::try_from(staging.as_ptr() as usize).ok()?;
    let length = u32::try_from(staging.len()).ok()?;
    let mem: js_sys::WebAssembly::Memory = wasm_bindgen::memory().dyn_into().ok()?;
    Some(js_sys::Float32Array::new_with_byte_offset_and_length(
        &mem.buffer(),
        byte_offset,
        length,
    ))
}

#[inline(never)]
fn usize_to_u32_js(ids: Vec<usize>) -> Result<js_sys::Uint32Array, JsValue> {
    let mut out = Vec::with_capacity(ids.len());
    for i in ids {
        out.push(to_u32(i)?);
    }
    Ok(js_sys::Uint32Array::from(out.as_slice()))
}

fn placeholder_scene() -> Scene {
    Scene {
        geometries: vec![Geometry {
            vertices: vec![
                Vertex {
                    position: [0.0, 0.0, 0.0],
                    normal: [0.0, 0.0, 1.0],
                    uv: [0.0, 0.0],
                    color: [1.0; 4],
                },
                Vertex {
                    position: [0.001, 0.0, 0.0],
                    normal: [0.0, 0.0, 1.0],
                    uv: [1.0, 0.0],
                    color: [1.0; 4],
                },
                Vertex {
                    position: [0.0, 0.001, 0.0],
                    normal: [0.0, 0.0, 1.0],
                    uv: [0.0, 1.0],
                    color: [1.0; 4],
                },
            ],
            indices: vec![0, 1, 2],
        }],
        materials: vec![Material {
            unlit: true,
            ..Material::default()
        }],
        textures: Vec::new(),
        texture_samplers: Vec::new(),
        instances: vec![Instance {
            geometry: 0,
            material: 0,
            transform: glam::Mat4::IDENTITY,
        }],
        instance_states: Vec::new(),
        environment: EnvironmentConfig::default(),
        morph_targets: Vec::new(),
        gpu_morph_targets: Vec::new(),
        geometry_custom_attrs: Vec::new(),
        textures_3d: Vec::new(),
        compressed_textures: Vec::new(),
        texture_formats: Vec::new(),
        front_yaw: 0.0,
        warnings: Vec::new(),
    }
}

#[inline(never)]
fn apply_stream_samplers(layout: &str, scene: &mut Scene) -> Result<(), anyhow::Error> {
    let Ok(root) = parse_json(layout) else {
        return Ok(());
    };
    let Some(textures) = root.get("textures").and_then(JsonVal::as_arr) else {
        return Ok(());
    };
    for (idx, item) in textures.iter().enumerate() {
        if idx >= scene.textures.len() {
            break;
        }
        let wrap_u = item.opt("wrap_u").and_then(|x| parse_sampler_wrap(x).ok());
        let wrap_v = item.opt("wrap_v").and_then(|x| parse_sampler_wrap(x).ok());
        let filter = item
            .opt("filter")
            .and_then(|x| parse_sampler_filter(x).ok());
        let is_hdr_rgbm = item.get("is_hdr_rgbm").and_then(JsonVal::as_bool);
        let linear = item.get("linear").and_then(JsonVal::as_bool);
        let mipmaps = item.get("mipmaps").and_then(JsonVal::as_bool);
        let anisotropy = item
            .get("anisotropy")
            .and_then(|x| x.req_u32("anisotropy").ok())
            .map(|a| u8::try_from(a.min(16)).unwrap_or(16));
        if wrap_u.is_some()
            || wrap_v.is_some()
            || filter.is_some()
            || is_hdr_rgbm.is_some()
            || linear.is_some()
            || mipmaps.is_some()
            || anisotropy.is_some()
        {
            let sampler = TextureSampler {
                wrap_u: wrap_u.unwrap_or_default(),
                wrap_v: wrap_v.unwrap_or_default(),
                filter: filter.unwrap_or_default(),
                is_hdr_rgbm: is_hdr_rgbm.unwrap_or(false),
                linear: linear.unwrap_or(false),
                mipmaps: mipmaps.unwrap_or(false),
                anisotropy: anisotropy.unwrap_or(0),
            };
            scene.set_texture_sampler(idx, sampler)?;
        }
    }
    Ok(())
}

#[inline(never)]
fn decode_ktx2_array(
    arr: &js_sys::Array,
) -> Result<Vec<Option<crate::CompressedTexture>>, JsValue> {
    let len = arr.length();
    let mut out = Vec::with_capacity(len as usize);
    for i in 0..len {
        let entry = arr.get(i);
        if entry.is_null() || entry.is_undefined() {
            out.push(None);
            continue;
        }
        let u8a = entry
            .dyn_into::<js_sys::Uint8Array>()
            .map_err(|_| err_str("expected Uint8Array or null in ktx2 array"))?;
        let ct = crate::ktx2::unpack_pretranscoded_ktx2(&u8a.to_vec()).map_err(error)?;
        out.push(Some(ct));
    }
    Ok(out)
}

#[inline(never)]
fn decode_bitmaps_array(arr: &js_sys::Array) -> Result<Vec<Option<web_sys::ImageBitmap>>, JsValue> {
    let len = arr.length();
    let mut out = Vec::with_capacity(len as usize);
    for i in 0..len {
        let entry = arr.get(i);
        if entry.is_null() || entry.is_undefined() {
            out.push(None);
            continue;
        }
        let bmp = entry
            .dyn_into::<web_sys::ImageBitmap>()
            .map_err(|_| err_str("expected ImageBitmap or null"))?;
        out.push(Some(bmp));
    }
    Ok(out)
}

/// Inspect a GLB for `KHR_draco_mesh_compression` primitives and return JSON metadata
/// (`mesh_index`, `primitive_index`, `buffer_view`, `byte_offset`, `byte_length`, `attributes`)
/// for a JS Draco decoder bridge.
#[cfg(feature = "glb-parse")]
#[wasm_bindgen(js_name = inspectDracoPrimitives)]
pub fn inspect_draco_primitives_js(bytes: &[u8]) -> Result<String, JsValue> {
    let prims = crate::inspect_draco_primitives(bytes).map_err(error)?;
    Ok(write_draco_primitives(&prims))
}

#[wasm_bindgen]
pub struct Viewer {
    gpu: Box<WebGl2Renderer>,
    vrma_clips: Vec<VrmaClip>,
    scratch_f32: Vec<f32>,
    scratch_u32: Vec<u32>,
    prev_transforms: Vec<f32>,
    transforms_cached: bool,
    last_view: Option<([u32; 19], View)>,
}

#[inline(never)]
#[allow(clippy::needless_pass_by_value)]
fn build_viewer(
    canvas: web_sys::HtmlCanvasElement,
    opts: ContextOptions,
) -> Result<Viewer, JsValue> {
    let gpu =
        WebGl2Renderer::new_with_options(&canvas, placeholder_scene(), opts).map_err(error)?;
    Ok(Viewer {
        gpu: Box::new(gpu),
        vrma_clips: Vec::new(),
        scratch_f32: Vec::new(),
        scratch_u32: Vec::new(),
        prev_transforms: Vec::new(),
        transforms_cached: false,
        last_view: None,
    })
}

#[inline(never)]
fn parse_context_options(json: &str) -> Result<ContextOptions, JsValue> {
    let v = parse_json(json).map_err(error)?;
    let _ = v.req_obj("ContextOptions").map_err(error)?;
    let mut opts = ContextOptions::default();
    let mut parse_inner = || -> Result<(), anyhow::Error> {
        v.set_bool("antialias", &mut opts.antialias)?;
        v.set_bool("alpha", &mut opts.alpha)?;
        v.set_bool("depth", &mut opts.depth)?;
        v.set_bool("stencil", &mut opts.stencil)?;
        v.set_bool("preserveDrawingBuffer", &mut opts.preserve_drawing_buffer)?;
        v.set_bool("preserve_drawing_buffer", &mut opts.preserve_drawing_buffer)?;
        if let Some(x) = v
            .get("powerPreference")
            .or_else(|| v.get("power_preference"))
            .filter(|x| !x.is_null())
        {
            x.req_str("powerPreference")?
                .clone_into(&mut opts.power_preference);
        }
        Ok(())
    };
    parse_inner().map_err(error)?;
    Ok(opts)
}

#[wasm_bindgen]
impl Viewer {
    fn sync_context_state(&mut self) -> Result<(), JsValue> {
        if self.gpu.poll_context_restored() {
            self.gpu.restore_gpu_resources().map_err(error)?;
            self.transforms_cached = false;
        }
        Ok(())
    }

    /// Create a slim WebGL 2 core game renderer bound to `canvas`.
    ///
    /// Returns a resolved/rejected `Promise<Viewer>` synchronously so callers can `await`
    /// identically without pulling `wasm_bindgen_futures` into the slim core bundle.
    #[wasm_bindgen(js_name = create)]
    pub fn create(canvas: web_sys::HtmlCanvasElement) -> js_sys::Promise {
        match build_viewer(canvas, ContextOptions::default()) {
            Ok(viewer) => js_sys::Promise::resolve(&JsValue::from(viewer)),
            Err(err) => js_sys::Promise::reject(&err),
        }
    }

    /// Create a slim WebGL 2 core game renderer with explicit WebGL context creation options
    /// (`antialias`, `alpha`, `depth`, `stencil`, `preserveDrawingBuffer`, `powerPreference`).
    #[wasm_bindgen(js_name = createWithOptions)]
    pub fn create_with_options(
        canvas: web_sys::HtmlCanvasElement,
        options_json: &str,
    ) -> js_sys::Promise {
        let res = (|| -> Result<Viewer, JsValue> {
            let opts = if options_json.trim().is_empty() {
                ContextOptions::default()
            } else {
                parse_context_options(options_json)?
            };
            build_viewer(canvas, opts)
        })();
        match res {
            Ok(viewer) => js_sys::Promise::resolve(&JsValue::from(viewer)),
            Err(err) => js_sys::Promise::reject(&err),
        }
    }

    /// Returns `true` while the WebGL 2 context is lost.
    #[must_use]
    #[wasm_bindgen(js_name = isContextLost)]
    pub fn is_context_lost(&self) -> bool {
        self.gpu.is_context_lost()
    }

    /// Rebuild all WebGL 2 GPU resources from retained CPU descriptors after context restoration.
    ///
    /// # Errors
    /// Returns an error if the context is still lost or GPU resource restoration fails.
    #[wasm_bindgen(js_name = restoreContext)]
    pub fn restore_context(&mut self) -> Result<(), JsValue> {
        self.gpu.clear_context_event_state();
        self.gpu.restore_gpu_resources().map_err(error)?;
        self.transforms_cached = false;
        Ok(())
    }

    #[cfg(feature = "glb-parse")]
    pub fn load(&mut self, bytes: &[u8]) -> Result<(), JsValue> {
        let scene = from_glb(bytes).map_err(error)?;
        self.gpu.load(scene).map_err(error)?;
        self.transforms_cached = false;
        Ok(())
    }

    #[cfg(feature = "glb-parse")]
    #[wasm_bindgen(js_name = loadRig)]
    pub fn load_rig(&mut self, bytes: &[u8]) -> Result<String, JsValue> {
        let mut world = World::default();
        let id = world
            .add_glb(bytes, glam::Mat4::IDENTITY, true)
            .map_err(error)?;
        let info = world.rig_info(id)?;
        self.mount(world)?;
        Ok(info)
    }

    #[wasm_bindgen(js_name = setPose)]
    pub fn set_pose(&mut self, rotations: &js_sys::Float32Array) -> Result<(), JsValue> {
        self.pose_actor(0, rotations)
    }

    pub fn mount(&mut self, world: World) -> Result<(), JsValue> {
        self.gpu.mount(world).map_err(error)?;
        self.transforms_cached = false;
        Ok(())
    }

    #[wasm_bindgen(js_name = poseActor)]
    pub fn pose_actor(
        &mut self,
        id: usize,
        rotations: &js_sys::Float32Array,
    ) -> Result<(), JsValue> {
        let data = copy_f32(&mut self.scratch_f32, rotations);
        self.gpu.pose_actor(id, data).map_err(error)?;
        self.transforms_cached = false;
        Ok(())
    }

    #[wasm_bindgen(js_name = transformsBuffer)]
    pub fn transforms_buffer(&mut self) -> Option<js_sys::Float32Array> {
        let count = self.gpu.scene().instances.len();
        if count == 0 {
            return None;
        }
        let staging = self.gpu.single_models_staging_mut(count)?;
        wasm_f32_view(staging)
    }

    #[wasm_bindgen(js_name = commitTransforms)]
    pub fn commit_transforms(&mut self) -> Result<(), JsValue> {
        let count = self.gpu.scene().instances.len();
        self.gpu
            .commit_single_models_in_place(count)
            .map_err(error)?;
        self.transforms_cached = false;
        Ok(())
    }

    #[wasm_bindgen(js_name = trsBuffer)]
    pub fn trs_buffer(&mut self) -> Option<js_sys::Float32Array> {
        let count = self.gpu.scene().instances.len();
        if count == 0 {
            return None;
        }
        let staging = self.gpu.single_trs_staging_mut(count)?;
        wasm_f32_view(staging)
    }

    #[wasm_bindgen(js_name = commitTrs)]
    pub fn commit_trs(&mut self) -> Result<(), JsValue> {
        let count = self.gpu.scene().instances.len();
        self.gpu.commit_single_trs_in_place(count).map_err(error)?;
        self.transforms_cached = false;
        Ok(())
    }

    #[wasm_bindgen(js_name = moveActor)]
    pub fn move_actor(&mut self, id: usize, root: &js_sys::Float32Array) -> Result<(), JsValue> {
        let root = matrix_js(root)?;
        self.gpu.move_actor(id, root).map_err(error)?;
        self.transforms_cached = false;
        Ok(())
    }

    #[wasm_bindgen(js_name = setMorphWeights)]
    pub fn set_morph_weights(
        &mut self,
        actor: u32,
        weights: &js_sys::Float32Array,
    ) -> Result<(), JsValue> {
        let data = copy_f32(&mut self.scratch_f32, weights);
        self.gpu
            .set_morph_weights(actor as usize, data)
            .map_err(error)
    }

    /// Unambiguously set facial/blendshape morph weights for every morphed geometry (and sidecar
    /// outfits) belonging to `actor_id`.
    ///
    /// # Errors
    /// Rejects unknown actors or non-finite morph weights.
    #[wasm_bindgen(js_name = setActorMorphWeights)]
    pub fn set_actor_morph_weights(
        &mut self,
        actor_id: u32,
        weights: &js_sys::Float32Array,
    ) -> Result<(), JsValue> {
        let data = copy_f32(&mut self.scratch_f32, weights);
        self.gpu
            .set_actor_morph_weights(actor_id as usize, data)
            .map_err(error)
    }

    /// Unambiguously set GPU morph weights directly on geometry `geom_id`.
    ///
    /// # Errors
    /// Rejects unknown geometries or geometries without GPU morph targets.
    #[wasm_bindgen(js_name = setGeometryMorphWeights)]
    pub fn set_geometry_morph_weights(
        &mut self,
        geom_id: u32,
        weights: &js_sys::Float32Array,
    ) -> Result<(), JsValue> {
        let data = copy_f32(&mut self.scratch_f32, weights);
        self.gpu
            .set_geometry_morph_weights(geom_id as usize, data)
            .map_err(error)
    }

    #[allow(clippy::needless_pass_by_value)]
    #[wasm_bindgen(js_name = setMorphTargets)]
    pub fn set_morph_targets(
        &mut self,
        geom_index: u32,
        target_count: u32,
        pos_deltas: &js_sys::Float32Array,
        normal_deltas: Option<js_sys::Float32Array>,
    ) -> Result<(), JsValue> {
        let tc = target_count as usize;
        if tc == 0 || tc > MAX_MORPH_TARGETS {
            return Err(err_str("morph target_count out of range"));
        }
        let pos_vec = copy_vec3_js(pos_deltas)?;
        let norm_vec = match normal_deltas {
            Some(ref arr) if arr.length() > 0 => copy_vec3_js(arr)?,
            _ => Vec::new(),
        };
        let data = MorphTargetData {
            target_count: tc,
            position_deltas: std::sync::Arc::new(pos_vec),
            normal_deltas: std::sync::Arc::new(norm_vec),
            weights: vec![0.0; tc],
        };
        self.gpu
            .set_morph_targets(geom_index as usize, data)
            .map_err(error)
    }

    pub fn upload(
        &mut self,
        layout: &str,
        vertices: &[f32],
        indices: &[u32],
        rgba: &[u8],
        matrices: &[f32],
    ) -> Result<(), JsValue> {
        let mut scene = from_streams(layout, vertices, indices, rgba, matrices).map_err(error)?;
        apply_stream_samplers(layout, &mut scene).map_err(error)?;
        self.gpu.load(scene).map_err(error)?;
        if matrices.len() <= TRANSFORM_CACHE_MAX_FLOATS {
            self.prev_transforms.clear();
            self.prev_transforms.extend_from_slice(matrices);
            self.transforms_cached = true;
        } else {
            self.transforms_cached = false;
        }
        Ok(())
    }

    #[wasm_bindgen(js_name = setTransforms)]
    pub fn set_transforms(&mut self, matrices: &js_sys::Float32Array) -> Result<(), JsValue> {
        let len = matrices.length() as usize;
        if len > TRANSFORM_CACHE_MAX_FLOATS && len.is_multiple_of(16) {
            let count = len / 16;
            if let Some(staging) = self.gpu.single_models_staging_mut(count) {
                matrices.copy_to(staging);
                self.gpu
                    .commit_single_models_in_place(count)
                    .map_err(error)?;
                self.transforms_cached = false;
                return Ok(());
            }
        }
        let data = copy_f32(&mut self.scratch_f32, matrices);
        if self.transforms_cached
            && bytemuck::cast_slice::<f32, u8>(data)
                == bytemuck::cast_slice::<f32, u8>(&self.prev_transforms)
        {
            return Ok(());
        }
        self.gpu.set_transforms(data).map_err(error)?;
        if self.scratch_f32.len() <= TRANSFORM_CACHE_MAX_FLOATS {
            std::mem::swap(&mut self.scratch_f32, &mut self.prev_transforms);
            self.transforms_cached = true;
        } else {
            self.transforms_cached = false;
        }
        Ok(())
    }

    #[wasm_bindgen(js_name = updateGeometryVertices)]
    pub fn update_geometry_vertices(
        &mut self,
        geom_id: u32,
        vertices: &js_sys::Float32Array,
        vertex_offset: u32,
    ) -> Result<(), JsValue> {
        let data = copy_f32(&mut self.scratch_f32, vertices);
        if (vertex_offset & 0x8000_0000) != 0 {
            self.gpu
                .update_geometry_pos_normal(
                    geom_id as usize,
                    data,
                    (vertex_offset & 0x7fff_ffff) as usize,
                )
                .map_err(error)
        } else {
            self.gpu
                .update_geometry_vertices(geom_id as usize, data, vertex_offset as usize)
                .map_err(error)
        }
    }

    #[wasm_bindgen(js_name = updateGeometryIndices)]
    pub fn update_geometry_indices(
        &mut self,
        geom_id: u32,
        indices: &js_sys::Uint32Array,
        index_offset: u32,
    ) -> Result<(), JsValue> {
        let count = indices.length() as usize;
        self.scratch_u32.resize(count, 0);
        indices.copy_to(&mut self.scratch_u32);
        self.gpu
            .update_geometry_indices(geom_id as usize, index_offset as usize, &self.scratch_u32)
            .map_err(error)
    }

    #[wasm_bindgen(js_name = addGeometry)]
    pub fn add_geometry(
        &mut self,
        vertices: &js_sys::Float32Array,
        indices: &js_sys::Uint32Array,
    ) -> Result<u32, JsValue> {
        let vdata = copy_f32(&mut self.scratch_f32, vertices);
        let icount = indices.length() as usize;
        self.scratch_u32.resize(icount, 0);
        indices.copy_to(&mut self.scratch_u32);
        let geom_id = self
            .gpu
            .add_geometry_raw(vdata, &self.scratch_u32)
            .map_err(error)?;
        u32::try_from(geom_id).map_err(|_| JsValue::from_str("geometry id overflow"))
    }

    #[wasm_bindgen(js_name = mutateScene)]
    pub fn mutate_scene(&mut self, ops_json: &str) -> Result<String, JsValue> {
        let ops = parse_scene_mutations(ops_json).map_err(error)?;
        let receipt = self.gpu.mutate_scene(ops).map_err(error)?;
        Ok(write_mutation_receipt(&receipt))
    }

    #[wasm_bindgen(js_name = attachSkinnedMesh)]
    pub fn attach_skinned_mesh(
        &mut self,
        spec_json: &str,
        vertices: &js_sys::Float32Array,
        indices: &js_sys::Uint32Array,
        joints: &js_sys::Uint16Array,
        weights: &js_sys::Float32Array,
    ) -> Result<String, JsValue> {
        let spec = parse_sidecar_skin_spec(spec_json).map_err(error)?;
        let v = vertices.to_vec();
        let idx = indices.to_vec();
        let j = joints.to_vec();
        let w = weights.to_vec();
        let receipt = self
            .gpu
            .attach_skinned_mesh(spec, &v, &idx, &j, &w)
            .map_err(error)?;
        Ok(write_sidecar_receipt(&receipt))
    }

    #[wasm_bindgen(js_name = setSkinMatrices)]
    pub fn set_skin_matrices(
        &mut self,
        skin_id: u32,
        matrices: &js_sys::Float32Array,
    ) -> Result<(), JsValue> {
        let data = copy_f32(&mut self.scratch_f32, matrices);
        self.gpu
            .set_skin_matrices(skin_id as usize, data)
            .map_err(error)
    }

    #[wasm_bindgen(js_name = renderGraph)]
    pub fn render_graph(&mut self, cmd_json: &str) -> Result<String, JsValue> {
        self.sync_context_state()?;
        let cmd = parse_render_graph_cmd(cmd_json).map_err(error)?;
        let receipt = self.gpu.execute_render_graph(cmd).map_err(error)?;
        Ok(write_render_graph_receipt(&receipt))
    }

    /// Execute a saved render graph (`DefineGraph`) directly with zero JSON serialization.
    ///
    /// # Errors
    /// Rejects undefined graph IDs, invalid view lengths, or GPU errors.
    #[allow(clippy::needless_pass_by_value)]
    #[wasm_bindgen(js_name = runGraph)]
    pub fn run_graph(
        &mut self,
        graph_id: u32,
        seconds: f32,
        view: Option<js_sys::Float32Array>,
    ) -> Result<(), JsValue> {
        self.sync_context_state()?;
        let view_arr =
            copy_opt_f32_arr::<19>(view.as_ref(), "expected 19 floats for runGraph view")?;
        self.gpu
            .run_saved_graph(graph_id as usize, seconds, view_arr)
            .map_err(error)
    }

    /// Patch the 19-float camera view override on the `pass_index`-th `RenderPass` inside a saved
    /// graph (e.g. oblique planar mirror reflection pass) with zero JSON serialization.
    ///
    /// # Errors
    /// Rejects undefined graph IDs, out-of-range pass indices, or invalid view lengths.
    #[allow(clippy::needless_pass_by_value)]
    #[wasm_bindgen(js_name = setGraphPassView)]
    pub fn set_graph_pass_view(
        &mut self,
        graph_id: u32,
        pass_index: u32,
        view: Option<js_sys::Float32Array>,
    ) -> Result<(), JsValue> {
        let view_arr =
            copy_opt_f32_arr::<19>(view.as_ref(), "expected 19 floats for setGraphPassView")?;
        self.gpu
            .set_graph_pass_view(graph_id as usize, pass_index as usize, view_arr)
            .map_err(error)
    }

    /// Resize an existing user `RenderTarget` in place with zero JSON serialization.
    ///
    /// # Errors
    /// Rejects unknown target IDs or out-of-range dimensions.
    #[wasm_bindgen(js_name = resizeRenderTarget)]
    pub fn resize_render_target(
        &mut self,
        target_id: u32,
        width: u32,
        height: u32,
    ) -> Result<(), JsValue> {
        self.gpu
            .resize_render_target(target_id as usize, width, height)
            .map_err(error)
    }

    /// Set the active index draw range of `geom_id` directly with zero JSON serialization.
    ///
    /// # Errors
    /// Rejects unknown geometry IDs or out-of-range index slices.
    #[wasm_bindgen(js_name = setGeometryDrawRange)]
    pub fn set_geometry_draw_range(
        &mut self,
        geom_id: u32,
        start: u32,
        count: u32,
    ) -> Result<(), JsValue> {
        self.gpu
            .set_geometry_draw_range(geom_id as usize, start as usize, count as usize)
            .map_err(error)
    }

    /// Toggle an instance's visibility directly with zero JSON serialization.
    ///
    /// # Errors
    /// Rejects unknown instance indices.
    #[wasm_bindgen(js_name = setInstanceVisible)]
    pub fn set_instance_visible(&mut self, index: u32, visible: bool) -> Result<(), JsValue> {
        self.gpu
            .set_instance_visible(index as usize, visible)
            .map_err(error)
    }

    /// Update active visible instance count `[start..start + active_count)` out of
    /// `[start..start + capacity)` with zero JSON serialization (`InstancedMesh.count`).
    ///
    /// # Errors
    /// Rejects ranges exceeding scene instance count.
    #[wasm_bindgen(js_name = setInstanceRangeVisible)]
    pub fn set_instance_range_visible(
        &mut self,
        start: u32,
        active_count: u32,
        capacity: u32,
    ) -> Result<(), JsValue> {
        self.gpu
            .set_instance_range_visible(start as usize, active_count as usize, capacity as usize)
            .map_err(error)
    }

    /// Write column-major bone world matrices (`16` floats/bone) for `node_indices` of `actor_id`
    /// directly into `out_matrices` with zero JSON serialization.
    ///
    /// # Errors
    /// Rejects unknown actors, invalid node indices, or undersized output buffers.
    #[wasm_bindgen(js_name = queryBoneWorldsInto)]
    pub fn query_bone_worlds_into(
        &mut self,
        actor_id: u32,
        node_indices: &js_sys::Uint32Array,
        out_matrices: &js_sys::Float32Array,
    ) -> Result<u32, JsValue> {
        let count = node_indices.length() as usize;
        if (out_matrices.length() as usize) < count * 16 {
            return Err(err_str("outMatrices Float32Array too small"));
        }
        self.scratch_u32.resize(count, 0);
        node_indices.copy_to(&mut self.scratch_u32);
        self.scratch_f32.resize(count * 16, 0.0);
        let written = self
            .gpu
            .query_bone_worlds_into(actor_id as usize, &self.scratch_u32, &mut self.scratch_f32)
            .map_err(error)?;
        let out_slice = &self.scratch_f32[..written * 16];
        out_matrices
            .subarray(0, to_u32(out_slice.len())?)
            .copy_from(out_slice);
        to_u32(written)
    }

    /// Update a scalar float uniform on a registered raw shader with zero JSON serialization.
    ///
    /// # Errors
    /// Rejects empty slots, invalid uniform names, or non-finite values.
    #[wasm_bindgen(js_name = setRawShaderFloat)]
    pub fn set_raw_shader_float(&mut self, slot: u32, name: &str, v: f32) -> Result<(), JsValue> {
        self.gpu
            .set_raw_shader_uniform(slot as usize, name, UniformValue::Float(v))
            .map_err(error)
    }

    /// Update a `vec4` uniform on a registered raw shader with zero JSON serialization.
    ///
    /// # Errors
    /// Rejects empty slots, invalid uniform names, or non-finite values.
    #[wasm_bindgen(js_name = setRawShaderVec4)]
    pub fn set_raw_shader_vec4(
        &mut self,
        slot: u32,
        name: &str,
        x: f32,
        y: f32,
        z: f32,
        w: f32,
    ) -> Result<(), JsValue> {
        self.gpu
            .set_raw_shader_uniform(slot as usize, name, UniformValue::Vec4([x, y, z, w]))
            .map_err(error)
    }

    /// Update a `mat4` uniform (`16` floats) on a registered raw shader with zero JSON serialization.
    ///
    /// # Errors
    /// Rejects empty slots, invalid uniform names, or non-finite values.
    #[wasm_bindgen(js_name = setRawShaderMat4)]
    pub fn set_raw_shader_mat4(
        &mut self,
        slot: u32,
        name: &str,
        mat: &js_sys::Float32Array,
    ) -> Result<(), JsValue> {
        if mat.length() != 16 {
            return Err(err_str("expected 16 floats for mat4 uniform"));
        }
        let mut arr = [0.0_f32; 16];
        mat.copy_to(&mut arr);
        let cols = glam::Mat4::from_cols_array(&arr).to_cols_array_2d();
        self.gpu
            .set_raw_shader_uniform(slot as usize, name, UniformValue::Mat4(cols))
            .map_err(error)
    }

    #[cfg(any(feature = "glb-parse", feature = "ktx2-transcode"))]
    #[wasm_bindgen(js_name = uploadKtx2)]
    pub fn upload_ktx2(&mut self, bytes: &[u8]) -> Result<u32, JsValue> {
        let id = self.gpu.upload_ktx2(bytes).map_err(error)?;
        to_u32(id)
    }

    #[wasm_bindgen(js_name = stepSpringBones)]
    pub fn step_spring_bones(&mut self, actor_id: u32, dt: f32) -> Result<bool, JsValue> {
        self.gpu
            .step_spring_bones(actor_id as usize, dt)
            .map_err(error)
    }

    #[wasm_bindgen(js_name = setVertices)]
    pub fn set_vertices(&mut self, vertices: &js_sys::Float32Array) -> Result<(), JsValue> {
        let data = copy_f32(&mut self.scratch_f32, vertices);
        self.gpu.set_vertices(data).map_err(error)
    }

    #[wasm_bindgen(js_name = setMaterial)]
    pub fn set_material(&mut self, index: usize, json: &str) -> Result<(), JsValue> {
        let mut material = Material::default();
        patch_material_json(&mut material, json).map_err(error)?;
        self.gpu.set_material(index, material).map_err(error)
    }

    #[wasm_bindgen(js_name = setEnvironment)]
    pub fn set_environment(&mut self, json: &str) -> Result<(), JsValue> {
        let env = parse_environment(json).map_err(error)?;
        self.gpu.set_environment(env).map_err(error)
    }

    #[wasm_bindgen(js_name = setLightPositions)]
    pub fn set_light_positions(&mut self, positions: &js_sys::Float32Array) -> Result<(), JsValue> {
        self.gpu.set_light_positions_f32(positions).map_err(error)
    }

    #[wasm_bindgen(js_name = setRawShader)]
    pub fn set_raw_shader(&mut self, slot: u32, desc_json: &str) -> Result<(), JsValue> {
        let idx = slot as usize;
        if idx >= MAX_RAW_SHADERS {
            return Err(err_str("raw shader slot out of range"));
        }
        let desc = parse_raw_shader_desc(desc_json).map_err(error)?;
        self.gpu.set_raw_shader(idx, desc).map_err(error)
    }

    #[wasm_bindgen(js_name = setRawShaderUniforms)]
    pub fn set_raw_shader_uniforms(
        &mut self,
        slot: u32,
        uniforms_json: &str,
    ) -> Result<(), JsValue> {
        let idx = slot as usize;
        if idx >= MAX_RAW_SHADERS {
            return Err(err_str("raw shader slot out of range"));
        }
        let uniforms = parse_uniforms_map(uniforms_json).map_err(error)?;
        self.gpu
            .set_raw_shader_uniforms(idx, uniforms)
            .map_err(error)
    }

    #[wasm_bindgen(js_name = clearRawShader)]
    pub fn clear_raw_shader(&mut self, slot: u32) {
        let idx = slot as usize;
        if idx < MAX_RAW_SHADERS {
            self.gpu.clear_raw_shader(idx);
        }
    }

    /// Free GPU and CPU storage for a geometry (`kind == 0`) or 2D texture (`kind == 1`) while
    /// preserving slot indices across rapid VRM/outfit hot-swapping.
    #[wasm_bindgen(js_name = releaseResource)]
    pub fn release_resource(&mut self, kind: u32, id: u32) {
        self.gpu.release_resource(kind, id as usize);
    }

    /// Zero-copy binary RGBA8 (`is_float == false`) or RGBA32F (`is_float == true`) readback from
    /// a user render target (`target_id >= 0`) or FBO 0 (`target_id < 0`). Returns `0` on direct
    /// read, `1` if the target is float/half and needs a `Float32Array`, or `2` if RGBA8 (`Uint8Array`).
    ///
    /// # Errors
    /// Rejects invalid targets or out-of-bounds rectangles.
    #[allow(clippy::too_many_arguments)]
    #[wasm_bindgen(js_name = readTargetPixels)]
    pub fn read_target_pixels(
        &mut self,
        target_id: i32,
        attachment: u32,
        x: u32,
        y: u32,
        width: u32,
        height: u32,
        is_float: bool,
        dst: &js_sys::Object,
    ) -> Result<u32, JsValue> {
        let target = usize::try_from(target_id).ok();
        self.gpu
            .read_target_pixels_direct(
                target,
                attachment as usize,
                [x, y, width, height],
                is_float,
                dst,
            )
            .map_err(error)
    }

    #[wasm_bindgen(js_name = prewarmShaders)]
    pub fn prewarm_shaders(&mut self) -> Result<u32, JsValue> {
        self.gpu.prewarm_shaders().map_err(error)
    }

    #[wasm_bindgen(js_name = pendingShaderCompiles)]
    pub fn pending_shader_compiles(&mut self) -> u32 {
        self.gpu.pending_shader_compiles()
    }

    #[allow(clippy::needless_pass_by_value)]
    #[wasm_bindgen(js_name = uploadTexture3D)]
    pub fn upload_texture_3d(
        &mut self,
        width: u32,
        height: u32,
        depth: u32,
        format: &str,
        data: &[u8],
        sampler_json: Option<String>,
    ) -> Result<u32, JsValue> {
        let fmt = match format.trim().to_ascii_lowercase().as_str() {
            "rgba8" | "rgba8_unorm" | "rgba8unorm" => Texture3DFormat::Rgba8Unorm,
            "rgba16f" | "rgba16_float" | "rgba16float" => Texture3DFormat::Rgba16Float,
            "rg32f" | "rg32_float" | "rg32float" => Texture3DFormat::Rg32Float,
            _ => return Err(err_str("unsupported 3D texture format")),
        };
        let mut tex = Texture3D::new(width, height, depth, fmt, data.to_vec());
        if let Some(s) = sampler_json.as_deref()
            && !s.trim().is_empty()
        {
            let v = crate::mini_json::parse(s).map_err(error)?;
            if let Some(x) = v.opt("wrap_u") {
                tex.wrap_u = parse_sampler_wrap(x).map_err(error)?;
            }
            if let Some(x) = v.opt("wrap_v") {
                tex.wrap_v = parse_sampler_wrap(x).map_err(error)?;
            }
            if let Some(x) = v.opt("wrap_w") {
                tex.wrap_w = parse_sampler_wrap(x).map_err(error)?;
            }
            if let Some(x) = v.opt("filter") {
                tex.filter = parse_sampler_filter(x).map_err(error)?;
            }
        }
        let idx = self.gpu.push_texture_3d(tex).map_err(error)?;
        to_u32(idx)
    }

    #[wasm_bindgen(js_name = setGeometryCustomAttr)]
    pub fn set_geometry_custom_attr(
        &mut self,
        geom_idx: u32,
        slot: u32,
        name: &str,
        data: &js_sys::Float32Array,
    ) -> Result<(), JsValue> {
        self.set_geometry_custom_attr_ex(geom_idx, slot, name, data, 0)
    }

    /// Upload a per-vertex (`divisor == 0`) or per-instance (`divisor >= 1`) `vec4` custom vertex
    /// attribute directly with zero JSON serialization.
    ///
    /// # Errors
    /// Rejects out-of-range slots, invalid attribute names, or malformed float arrays.
    #[wasm_bindgen(js_name = setGeometryCustomAttrEx)]
    pub fn set_geometry_custom_attr_ex(
        &mut self,
        geom_idx: u32,
        slot: u32,
        name: &str,
        data: &js_sys::Float32Array,
        divisor: u32,
    ) -> Result<(), JsValue> {
        let s = slot as usize;
        if s >= MAX_CUSTOM_VERTEX_ATTRS {
            return Err(err_str("custom vertex attribute slot out of range"));
        }
        let mut attr =
            CustomVertexAttr::from_name_and_data(name, copy_vec4_js(data)?).map_err(error)?;
        if divisor != 0 {
            attr.divisor = divisor;
        }
        self.gpu
            .set_geometry_custom_attr(geom_idx as usize, s, attr)
            .map_err(error)
    }

    /// Stage a full per-bone TRS pose (rotations `4*N`, optional translations `3*N`, optional
    /// scales `3*N`) for `actor_id` with zero JSON serialization.
    ///
    /// # Errors
    /// Rejects unknown actors or malformed/non-finite TRS buffers.
    #[allow(clippy::needless_pass_by_value)]
    #[wasm_bindgen(js_name = poseActorTrs)]
    pub fn pose_actor_trs(
        &mut self,
        actor_id: u32,
        rotations: &js_sys::Float32Array,
        translations: Option<js_sys::Float32Array>,
        scales: Option<js_sys::Float32Array>,
    ) -> Result<(), JsValue> {
        let rots = rotations.to_vec();
        let trans = translations.filter(|a| a.length() > 0).map(|a| a.to_vec());
        let sc = scales.filter(|a| a.length() > 0).map(|a| a.to_vec());
        self.gpu
            .pose_actor_trs(actor_id as usize, &rots, trans.as_deref(), sc.as_deref())
            .map_err(error)?;
        self.transforms_cached = false;
        Ok(())
    }

    /// Set local translation, rotation, and/or scale on a single bone `node_idx` of `actor_id`.
    ///
    /// # Errors
    /// Rejects unknown actors, invalid node indices, or malformed array lengths.
    #[allow(clippy::needless_pass_by_value)]
    #[wasm_bindgen(js_name = setActorBoneTrs)]
    pub fn set_actor_bone_trs(
        &mut self,
        actor_id: u32,
        node_idx: u32,
        translation: Option<js_sys::Float32Array>,
        rotation: Option<js_sys::Float32Array>,
        scale: Option<js_sys::Float32Array>,
    ) -> Result<(), JsValue> {
        let t = copy_opt_f32_arr::<3>(
            translation.as_ref(),
            "expected 3 floats for bone translation",
        )?;
        let r = copy_opt_f32_arr::<4>(rotation.as_ref(), "expected 4 floats for bone rotation")?;
        let s = copy_opt_f32_arr::<3>(scale.as_ref(), "expected 3 floats for bone scale")?;
        self.gpu
            .set_actor_bone_trs(actor_id as usize, node_idx as usize, t, r, s)
            .map_err(error)?;
        self.transforms_cached = false;
        Ok(())
    }

    /// Apply VRM 1.0 normalized humanoid rotations (`bone_names_json` array of humanoid bone names,
    /// `quats` flat `4*N` XYZW quaternions, optional `hips_delta` `[dx, dy, dz]`, and
    /// `source_hips_height` in meters).
    ///
    /// # Errors
    /// Rejects unknown actors, malformed JSON/arrays, or non-finite inputs.
    #[allow(clippy::needless_pass_by_value)]
    #[wasm_bindgen(js_name = applyActorNormalizedPose)]
    pub fn apply_actor_normalized_pose(
        &mut self,
        actor_id: u32,
        bone_names_json: &str,
        quats: &js_sys::Float32Array,
        hips_delta: Option<js_sys::Float32Array>,
        source_hips_height: f32,
    ) -> Result<(), JsValue> {
        let names = parse_json(bone_names_json)
            .and_then(|v| v.req_vec_string("bone_names"))
            .map_err(error)?;
        let q_raw = copy_vec4_js(quats)?;
        if q_raw.len() != names.len() {
            return Err(err_str(
                "bone names count does not match quaternions length",
            ));
        }
        let q_slice: &[glam::Quat] = bytemuck::cast_slice(&q_raw);
        let name_refs: Vec<&str> = names.iter().map(String::as_str).collect();
        let h_delta =
            copy_opt_f32_arr::<3>(hips_delta.as_ref(), "expected 3 floats for hips_delta")?
                .map(glam::Vec3::from_array);
        self.gpu
            .apply_actor_normalized_pose(
                actor_id as usize,
                &name_refs,
                q_slice,
                h_delta,
                source_hips_height,
            )
            .map_err(error)?;
        self.transforms_cached = false;
        Ok(())
    }

    /// Parse a `VRMC_vrm_animation` (`.vrma`) clip and return its clip handle ID.
    ///
    /// # Errors
    /// Rejects malformed `.vrma` files or invalid clip indices.
    #[cfg(feature = "glb-parse")]
    #[wasm_bindgen(js_name = loadVrma)]
    pub fn load_vrma(
        &mut self,
        bytes: &[u8],
        clip_index: u32,
        looping: bool,
    ) -> Result<u32, JsValue> {
        let clip = VrmaClip::from_glb(bytes, clip_index as usize, looping).map_err(error)?;
        let id = self.vrma_clips.len();
        self.vrma_clips.push(clip);
        u32::try_from(id).map_err(|_| err_str("clip id overflow"))
    }

    /// Register a Worker-parsed `KVRM` animation clip (`web/pkg-assets` `parseVrmaToPacked`)
    /// and return its clip handle ID.
    ///
    /// # Errors
    /// Rejects malformed `KVRM` buffers.
    #[wasm_bindgen(js_name = loadPackedVrma)]
    pub fn load_packed_vrma(&mut self, packed_bytes: &[u8]) -> Result<u32, JsValue> {
        let clip = crate::bin_codec::decode_packed_vrma(packed_bytes).map_err(error)?;
        let id = self.vrma_clips.len();
        self.vrma_clips.push(clip);
        u32::try_from(id).map_err(|_| err_str("clip id overflow"))
    }

    /// Sample and retarget a loaded `.vrma` clip (`vrma_id`) at `seconds` onto `actor_id`.
    ///
    /// # Errors
    /// Rejects unknown actors or unknown `vrma_id` handles.
    #[wasm_bindgen(js_name = applyVrma)]
    pub fn apply_vrma(&mut self, actor_id: u32, vrma_id: u32, seconds: f32) -> Result<(), JsValue> {
        let clip = self
            .vrma_clips
            .get(vrma_id as usize)
            .ok_or_else(|| err_str("unknown VRMA clip id"))?;
        self.gpu
            .apply_actor_vrma(actor_id as usize, clip, seconds)
            .map_err(error)?;
        self.transforms_cached = false;
        Ok(())
    }

    /// Reset `SpringBone` Verlet tails on `actor_id` to rest pose (eliminates teleport spikes).
    ///
    /// # Errors
    /// Rejects unknown actors or actors without a rig.
    #[wasm_bindgen(js_name = resetActorSpringBones)]
    pub fn reset_actor_spring_bones(&mut self, actor_id: u32) -> Result<(), JsValue> {
        self.gpu
            .reset_actor_spring_bones(actor_id as usize)
            .map_err(error)
    }

    /// Inject or replace runtime `SpringBone` colliders on `actor_id`:
    /// - `spheres`: flat `5` floats/collider `[node, ox, oy, oz, radius]`
    /// - `capsules`: flat `8` floats/collider `[node, ox, oy, oz, tx, ty, tz, radius]`
    ///
    /// # Errors
    /// Rejects unknown actors or malformed collider arrays.
    #[allow(clippy::needless_pass_by_value)]
    #[wasm_bindgen(js_name = setActorSpringColliders)]
    pub fn set_actor_spring_colliders(
        &mut self,
        actor_id: u32,
        spheres: Option<js_sys::Float32Array>,
        capsules: Option<js_sys::Float32Array>,
        replace: bool,
    ) -> Result<(), JsValue> {
        let mut colliders = Vec::new();
        for (opt_arr, stride) in [(spheres, 5usize), (capsules, 8usize)] {
            let Some(arr) = opt_arr else {
                continue;
            };
            let flat = copy_f32(&mut self.scratch_f32, &arr);
            if !flat.len().is_multiple_of(stride) {
                return Err(err_str("invalid spring collider stride"));
            }
            for c in flat.chunks_exact(stride) {
                let rad = c[stride - 1];
                if !c.iter().all(|x| x.is_finite()) || c[0] < 0.0 || rad < 0.0 {
                    return Err(err_str("invalid spring collider values"));
                }
                #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
                let node = c[0] as usize;
                let shape = if stride == 5 {
                    SpringColliderShape::Sphere {
                        offset: [c[1], c[2], c[3]],
                        radius: rad,
                    }
                } else {
                    SpringColliderShape::Capsule {
                        offset: [c[1], c[2], c[3]],
                        tail: [c[4], c[5], c[6]],
                        radius: rad,
                    }
                };
                colliders.push(SpringCollider { node, shape });
            }
        }
        self.gpu
            .set_actor_spring_colliders(actor_id as usize, colliders, replace)
            .map_err(error)
    }

    /// Override `SpringBone` external gravity/wind vector and power on `actor_id`.
    ///
    /// # Errors
    /// Rejects unknown actors or non-finite gravity vectors.
    #[wasm_bindgen(js_name = setActorSpringGravity)]
    pub fn set_actor_spring_gravity(
        &mut self,
        actor_id: u32,
        gx: f32,
        gy: f32,
        gz: f32,
        power: f32,
    ) -> Result<(), JsValue> {
        self.gpu
            .set_actor_spring_gravity(actor_id as usize, [gx, gy, gz], power)
            .map_err(error)
    }

    /// Set a VRM expression preset or custom weight on `actor_id` (`0.0..=1.0`).
    ///
    /// # Errors
    /// Rejects unknown actors.
    #[wasm_bindgen(js_name = setActorExpression)]
    pub fn set_actor_expression(
        &mut self,
        actor_id: u32,
        name: &str,
        weight: f32,
    ) -> Result<(), JsValue> {
        self.gpu
            .set_actor_expression(actor_id as usize, name, weight)
            .map_err(error)
    }

    /// Evaluate all active VRM expressions on `actor_id` (enforcing `isBinary`, `overrideBlink`,
    /// `overrideLookAt`, `overrideMouth`, morph binds across split/sidecar meshes, and material
    /// color binds).
    ///
    /// # Errors
    /// Rejects unknown actors or GPU upload errors.
    #[wasm_bindgen(js_name = applyActorExpressions)]
    pub fn apply_actor_expressions(&mut self, actor_id: u32) -> Result<(), JsValue> {
        self.gpu
            .apply_actor_expressions(actor_id as usize)
            .map_err(error)
    }

    /// Drive VRM `LookAt` toward world point `(x, y, z)` on `actor_id` (both `bone` and
    /// `expression` modes).
    ///
    /// # Errors
    /// Rejects unknown actors or non-finite coordinates.
    #[wasm_bindgen(js_name = setActorLookAt)]
    pub fn set_actor_look_at(
        &mut self,
        actor_id: u32,
        x: f32,
        y: f32,
        z: f32,
    ) -> Result<(), JsValue> {
        self.gpu
            .set_actor_look_at(actor_id as usize, glam::Vec3::new(x, y, z))
            .map_err(error)
    }

    /// Drive VRM `LookAt` directly by yaw/pitch angles in degrees on `actor_id`.
    ///
    /// # Errors
    /// Rejects unknown actors or non-finite angles.
    #[wasm_bindgen(js_name = setActorLookAtAngles)]
    pub fn set_actor_look_at_angles(
        &mut self,
        actor_id: u32,
        yaw_deg: f32,
        pitch_deg: f32,
    ) -> Result<(), JsValue> {
        self.gpu
            .set_actor_look_at_angles(actor_id as usize, yaw_deg, pitch_deg)
            .map_err(error)
    }

    /// Toggle VRM first-person head hiding (`enabled == true` hides `ThirdPersonOnly` and
    /// `VrmFirstPersonMode::Auto` split head sub-meshes while keeping body/bust visible).
    ///
    /// # Errors
    /// Rejects unknown actors.
    #[wasm_bindgen(js_name = setActorFirstPerson)]
    pub fn set_actor_first_person(&mut self, actor_id: u32, enabled: bool) -> Result<u32, JsValue> {
        let count = self
            .gpu
            .set_actor_first_person(actor_id as usize, enabled)
            .map_err(error)?;
        to_u32(count)
    }

    /// Load a rigged `.outfit.glb` and directly re-skin every primitive onto `actor_id`'s live
    /// skeleton (matching bones by exact/case-insensitive name or VRM humanoid mapping) and forward
    /// morph targets, returning the created instance IDs.
    ///
    /// # Errors
    /// Rejects unknown actors, invalid GLB bytes, or GPU allocation failures.
    #[cfg(feature = "glb-parse")]
    #[allow(clippy::needless_pass_by_value)]
    #[wasm_bindgen(js_name = attachOutfitGlb)]
    pub fn attach_outfit_glb(
        &mut self,
        actor_id: u32,
        bytes: &[u8],
        pretranscoded: Option<js_sys::Array>,
        bitmaps: Option<js_sys::Array>,
    ) -> Result<js_sys::Uint32Array, JsValue> {
        let mut pre_vec: Vec<Option<Vec<u8>>> = Vec::new();
        if let Some(arr) = pretranscoded {
            let len = arr.length();
            pre_vec.reserve(len as usize);
            for i in 0..len {
                let entry = arr.get(i);
                if entry.is_null() || entry.is_undefined() {
                    pre_vec.push(None);
                } else {
                    let u8a = entry.dyn_into::<js_sys::Uint8Array>().map_err(|_| {
                        err_str("expected Uint8Array or null in pretranscoded array")
                    })?;
                    pre_vec.push(Some(u8a.to_vec()));
                }
            }
        }
        let bmp_vec = match bitmaps {
            Some(ref arr) => decode_bitmaps_array(arr)?,
            None => Vec::new(),
        };
        let ids = self
            .gpu
            .attach_outfit_glb(actor_id as usize, bytes, &pre_vec, &bmp_vec)
            .map_err(error)?;
        usize_to_u32_js(ids)
    }

    /// Attach a Worker-parsed `KMDL` outfit (`web/pkg-assets` `parseGlbToPacked`) directly onto
    /// `actor_id`'s live skeleton, forwarding morph targets and uploading optional `ImageBitmap`s.
    ///
    /// # Errors
    /// Rejects unknown actors, malformed `KMDL` buffers, or GPU allocation failures.
    #[allow(clippy::needless_pass_by_value)]
    #[wasm_bindgen(js_name = attachPackedOutfit)]
    pub fn attach_packed_outfit(
        &mut self,
        actor_id: u32,
        packed_bytes: &[u8],
        bitmaps: Option<js_sys::Array>,
    ) -> Result<js_sys::Uint32Array, JsValue> {
        let bmp_vec = match bitmaps {
            Some(ref arr) => decode_bitmaps_array(arr)?,
            None => Vec::new(),
        };
        let ids = self
            .gpu
            .attach_packed_outfit(actor_id as usize, packed_bytes, &bmp_vec)
            .map_err(error)?;
        usize_to_u32_js(ids)
    }

    /// Detach one or all sidecar outfits attached onto `actor_id`, hiding instances, releasing
    /// sidecar GPU skins/morph forwarding, and removing appended outfit `SpringBone` chains/nodes.
    ///
    /// # Errors
    /// Rejects unknown actors.
    #[allow(clippy::needless_pass_by_value)]
    #[wasm_bindgen(js_name = detachOutfit)]
    pub fn detach_outfit(
        &mut self,
        actor_id: u32,
        instance_ids: Option<js_sys::Uint32Array>,
    ) -> Result<u32, JsValue> {
        let ids: Option<Vec<usize>> = instance_ids.map(|arr| {
            let mut v = vec![0u32; arr.length() as usize];
            arr.copy_to(&mut v);
            v.into_iter().map(|i| i as usize).collect()
        });
        let removed = self
            .gpu
            .detach_outfit(actor_id as usize, ids.as_deref())
            .map_err(error)?;
        to_u32(removed)
    }

    #[wasm_bindgen(js_name = setInstanceState)]
    pub fn set_instance_state(&mut self, index: u32, state_json: &str) -> Result<(), JsValue> {
        let state = parse_instance_state(state_json).map_err(error)?;
        self.gpu
            .set_instance_state(index as usize, state)
            .map_err(error)
    }

    #[wasm_bindgen(js_name = setMaterialState)]
    pub fn set_material_state(&mut self, index: u32, patch_json: &str) -> Result<(), JsValue> {
        let idx = index as usize;
        let mut updated = self
            .gpu
            .scene()
            .materials
            .get(idx)
            .cloned()
            .ok_or_else(|| err_str("material index out of range"))?;
        patch_material_json(&mut updated, patch_json).map_err(error)?;
        self.gpu.update_material_state(idx, updated).map_err(error)
    }

    #[wasm_bindgen(js_name = setActiveLayerMask)]
    pub fn set_active_layer_mask(&mut self, mask: u32) -> Result<(), JsValue> {
        self.gpu.set_active_layer_mask(mask).map_err(error)
    }

    #[wasm_bindgen(js_name = setOverrideMaterial)]
    pub fn set_override_material(&mut self, mat_idx: Option<u32>) -> Result<(), JsValue> {
        self.gpu
            .set_override_material(mat_idx.map(|i| i as usize))
            .map_err(error)
    }

    #[wasm_bindgen(js_name = setShadowConfig)]
    pub fn set_shadow_config(&mut self, config_json: &str) -> Result<(), JsValue> {
        (|| -> anyhow::Result<()> {
            let v = parse_json(config_json)?;
            v.reject_unknown(
                &[
                    "auto_update",
                    "needs_update",
                    "bounds",
                    "clear_bounds",
                    "cascades",
                ],
                "ShadowConfig",
            )?;
            let mut auto_update = None;
            let mut needs_update = None;
            let mut bounds = None;
            v.set_opt_bool("auto_update", &mut auto_update)?;
            v.set_opt_bool("needs_update", &mut needs_update)?;
            let clear_bounds = v.get("clear_bounds").and_then(JsonVal::as_bool) == Some(true);
            if !clear_bounds {
                v.opt_f32_arr("bounds", &mut bounds)?;
            }
            let cascades = v
                .opt("cascades")
                .map(|x| x.req_u8("cascades"))
                .transpose()?;
            self.gpu
                .set_shadow_config(auto_update, needs_update, clear_bounds, bounds, cascades)
        })()
        .map_err(error)
    }

    #[allow(clippy::needless_pass_by_value)]
    #[wasm_bindgen(js_name = addTexture)]
    pub fn add_texture(
        &mut self,
        width: u32,
        height: u32,
        rgba: &[u8],
        sampler_json: Option<String>,
    ) -> Result<u32, JsValue> {
        let sampler = parse_opt_sampler(sampler_json.as_deref(), true)?;
        let idx = self
            .gpu
            .add_texture(
                Texture {
                    width,
                    height,
                    rgba: rgba.to_vec(),
                },
                sampler,
            )
            .map_err(error)?;
        to_u32(idx)
    }

    #[wasm_bindgen(js_name = updateTexture)]
    pub fn update_texture(
        &mut self,
        index: u32,
        width: u32,
        height: u32,
        rgba: &[u8],
    ) -> Result<(), JsValue> {
        self.gpu
            .update_texture(index as usize, width, height, rgba.to_vec())
            .map_err(error)
    }

    pub fn resize(&mut self, width: u32, height: u32) -> Result<(), JsValue> {
        self.gpu.resize([width, height]).map_err(error)
    }

    pub fn draw(
        &mut self,
        yaw: f32,
        pitch: f32,
        distance: f32,
        seconds: f32,
        light: u32,
        wireframe: bool,
    ) -> Result<(), JsValue> {
        self.sync_context_state()?;
        if ![yaw, pitch, distance, seconds]
            .into_iter()
            .all(f32::is_finite)
            || light > 3
        {
            return Err(err_str("invalid camera or time"));
        }
        self.gpu
            .render_from(
                Camera {
                    yaw,
                    pitch,
                    distance,
                    light,
                    wireframe,
                },
                seconds,
                None,
            )
            .map_err(error)
    }

    /// Supply explicit column-major `view` and OpenGL `proj` 4x4 matrices (`16` floats each)
    /// for exact `u_view` / `u_proj` / `viewMatrix` / `projectionMatrix` in raw shaders.
    /// Pass `null`/`undefined` to revert to automatic derivation from the 19-float `View`.
    ///
    /// # Errors
    /// Rejects malformed matrix arrays or non-finite entries.
    #[allow(clippy::needless_pass_by_value)]
    #[wasm_bindgen(js_name = setCameraViewProj)]
    pub fn set_camera_view_proj(
        &mut self,
        view: Option<js_sys::Float32Array>,
        proj: Option<js_sys::Float32Array>,
    ) -> Result<(), JsValue> {
        let pair = match (view, proj) {
            (Some(v), Some(p)) => {
                let vm = matrix_js(&v)?;
                let pm = matrix_js(&p)?;
                if !vm.is_finite() || !pm.is_finite() {
                    return Err(err_str("non-finite camera view/proj matrix"));
                }
                Some((vm, pm))
            }
            (None, None) => None,
            _ => {
                return Err(err_str(
                    "expected both 16-float view and proj matrices, or null",
                ));
            }
        };
        self.gpu.set_camera_view_proj(pair);
        Ok(())
    }

    #[wasm_bindgen(js_name = drawCamera)]
    pub fn draw_camera(
        &mut self,
        view: &js_sys::Float32Array,
        seconds: f32,
        light: u32,
        wireframe: bool,
    ) -> Result<(), JsValue> {
        self.sync_context_state()?;
        if view.length() != 19 || !seconds.is_finite() || light > 3 {
            return Err(err_str(
                "expected 19 view floats, finite time and light 0..3",
            ));
        }
        let mut arr = [0.0_f32; 19];
        view.copy_to(&mut arr);
        let bits = arr.map(f32::to_bits);
        let parsed = match self.last_view {
            Some((prev_bits, prev_view)) if prev_bits == bits => prev_view,
            _ => {
                let v = View::new(
                    glam::Mat4::from_cols_slice(&arr[..16]),
                    glam::Vec3::from_slice(&arr[16..]),
                )
                .map_err(error)?;
                self.last_view = Some((bits, v));
                v
            }
        };
        self.gpu
            .render_from(
                Camera {
                    light,
                    wireframe,
                    ..Default::default()
                },
                seconds,
                Some(parsed),
            )
            .map_err(error)
    }

    #[must_use]
    #[wasm_bindgen(js_name = lastDrawCalls)]
    pub fn last_draw_calls(&self) -> u32 {
        u32::try_from(self.gpu.draws()).unwrap_or(u32::MAX)
    }

    #[must_use]
    #[wasm_bindgen(js_name = lastTriangles)]
    pub fn last_triangles(&self) -> u32 {
        u32::try_from(self.gpu.triangles()).unwrap_or(u32::MAX)
    }

    #[must_use]
    pub fn stats(&self) -> String {
        let scene = self.gpu.scene();
        write_core_stats(
            "WebGL 2 (core)",
            self.gpu.palette_bytes(),
            scene.instances.len(),
            scene.geometries.len(),
            self.gpu.triangles(),
            scene.materials.len(),
            self.gpu.draws(),
            &scene.warnings,
        )
    }

    /// Append a typed 2D `DataTexture` (`"rgba8"`, `"rgba32f"`, `"rgba16f"`, `"r8"`, `"rg8"`)
    /// and upload it immediately to GPU memory (supports linear HDR `PMREM` baking and per-frame
    /// `RGBA32F` VFX data streams).
    ///
    /// # Errors
    /// Rejects invalid format strings, sampler JSON, dimensions outside `1..=4096`, or byte-length mismatches.
    #[allow(clippy::needless_pass_by_value)]
    #[wasm_bindgen(js_name = addDataTexture)]
    pub fn add_data_texture(
        &mut self,
        width: u32,
        height: u32,
        format: &str,
        data: &[u8],
        sampler_json: Option<String>,
    ) -> Result<usize, JsValue> {
        let fmt = TextureFormat2D::parse_wire(format).map_err(error)?;
        let sampler = parse_opt_sampler(sampler_json.as_deref(), fmt != TextureFormat2D::Rgba32f)?;
        self.gpu
            .add_typed_texture(width, height, fmt, data.to_vec(), sampler)
            .map_err(error)
    }

    /// Update an existing 2D `DataTexture` in place with typed bytes (`"rgba8"`, `"rgba32f"`,
    /// `"rgba16f"`, `"r8"`, `"rg8"`) via fast GPU `texSubImage2D`.
    ///
    /// # Errors
    /// Rejects unknown texture indices, invalid format strings, or mismatched byte lengths.
    #[wasm_bindgen(js_name = updateDataTexture)]
    pub fn update_data_texture(
        &mut self,
        index: usize,
        width: u32,
        height: u32,
        format: &str,
        data: &[u8],
    ) -> Result<(), JsValue> {
        let fmt = TextureFormat2D::parse_wire(format).map_err(error)?;
        self.gpu
            .update_typed_texture(index, width, height, fmt, data.to_vec())
            .map_err(error)
    }

    /// Zero-copy GPU texture update directly from `HTMLCanvasElement`, `OffscreenCanvas`,
    /// `ImageBitmap`, or `HTMLImageElement` (zero CPU `getImageData` readback).
    ///
    /// # Errors
    /// Rejects unknown texture indices, unsupported DOM source types, or WebGL upload failures.
    #[wasm_bindgen(js_name = updateTextureFromSource)]
    pub fn update_texture_from_source(
        &mut self,
        index: usize,
        source: &JsValue,
    ) -> Result<(), JsValue> {
        self.gpu
            .update_texture_from_source(index, source)
            .map_err(error)
    }

    /// Return the optimal Worker KTX2 transcode target string matching this GPU's hardware
    /// compressed-texture extensions (pass to `transcodeKtx2` inside a Web Worker).
    #[must_use]
    #[wasm_bindgen(js_name = supportedKtx2Target)]
    pub fn supported_ktx2_target(&self) -> String {
        self.gpu.supported_ktx2_target()
    }

    /// Upload a Worker-pretranscoded `KTXP` texture buffer (from `transcodeKtx2`) directly to
    /// VRAM with zero main-thread Zstd/Basis transcode cost.
    ///
    /// # Errors
    /// Rejects malformed `KTXP` buffers or GPU upload failures.
    #[allow(clippy::needless_pass_by_value)]
    #[wasm_bindgen(js_name = uploadPretranscodedKtx2)]
    pub fn upload_pretranscoded_ktx2(
        &mut self,
        packed: &[u8],
        sampler_json: Option<String>,
    ) -> Result<usize, JsValue> {
        let sampler = parse_opt_sampler(sampler_json.as_deref(), true)?;
        self.gpu
            .upload_pretranscoded_ktx2_with_sampler(packed, sampler)
            .map_err(error)
    }

    /// Upload a native GPU `GL_LINES` batch (`7` floats/vertex: `[x, y, z, r, g, b, a]`).
    ///
    /// # Errors
    /// Rejects out-of-range slots, invalid vertex float counts, or GPU allocation failures.
    #[wasm_bindgen(js_name = setLines)]
    pub fn set_lines(
        &mut self,
        slot: usize,
        vertices: &js_sys::Float32Array,
    ) -> Result<(), JsValue> {
        self.gpu.set_line_batch_f32(slot, vertices).map_err(error)
    }

    /// Upload a native GPU camera-facing billboard sprite batch (`12` floats/sprite:
    /// `[x, y, z, size, r, g, b, a, u0, v0, u1, v1]`).
    ///
    /// # Errors
    /// Rejects out-of-range slots, invalid sprite float counts, or unknown texture indices.
    #[wasm_bindgen(js_name = setSprites)]
    pub fn set_sprites(
        &mut self,
        slot: usize,
        sprites: &js_sys::Float32Array,
        texture: Option<usize>,
    ) -> Result<(), JsValue> {
        self.gpu
            .set_sprite_batch_f32(slot, sprites, texture)
            .map_err(error)
    }

    /// Upload a native GPU `GL_POINTS` batch (`8` floats/point: `[x, y, z, size, r, g, b, a]`).
    ///
    /// # Errors
    /// Rejects out-of-range slots, invalid point float counts, or GPU allocation failures.
    #[wasm_bindgen(js_name = setPoints)]
    pub fn set_points(
        &mut self,
        slot: usize,
        points: &js_sys::Float32Array,
    ) -> Result<(), JsValue> {
        self.gpu.set_point_batch_f32(slot, points).map_err(error)
    }

    /// Clear all GPU line, sprite, and point overlay batches.
    #[wasm_bindgen(js_name = clearOverlays)]
    pub fn clear_overlays(&mut self) {
        self.gpu.clear_line_batches();
        self.gpu.clear_sprite_batches();
        self.gpu.clear_point_batches();
    }
}

/// Stateless, Web-Worker-safe KTX2 + Basis Universal (`Zstd UASTC` / `BasisLZ ETC1S`) transcoder.
///
/// Only compiled when `ktx2-transcode` is enabled; slim `pkg-core` splits Basis/Zstd transcoding
/// into the lazy worker-only `pkg-ktx2/komyo_ktx2_bg.wasm` bundle.
///
/// # Errors
/// Rejects malformed KTX2 containers or unsupported target format strings.
#[cfg(feature = "ktx2-transcode")]
#[wasm_bindgen(js_name = transcodeKtx2)]
pub fn transcode_ktx2(bytes: &[u8], target_format: &str) -> Result<js_sys::Uint8Array, JsValue> {
    let packed = crate::transcode_ktx2_packed(bytes, target_format).map_err(error)?;
    Ok(js_sys::Uint8Array::from(packed.as_slice()))
}

/// Extract `[byteOffset, byteLength]` slices (JSON array indexed by glTF image index, with `null`
/// for unused or non-KTX2 images) for all material-referenced KTX2 textures inside a GLB so a Web
/// Worker pool running `pkg-ktx2` can transcode them in parallel before calling
/// `world.addGlbWithPretranscoded` or `world.addGlbWithMedia`.
///
/// # Errors
/// Rejects malformed GLB headers or invalid glTF JSON.
#[cfg(feature = "glb-parse")]
#[wasm_bindgen(js_name = extractGlbKtx2)]
pub fn extract_glb_ktx2(bytes: &[u8]) -> Result<String, JsValue> {
    let slices = crate::extract_glb_ktx2_slices(bytes).map_err(error)?;
    Ok(write_ktx2_slices(&slices))
}

#[cfg(feature = "glb-parse")]
#[wasm_bindgen(js_name = extractGlbImages)]
pub fn extract_glb_images(bytes: &[u8]) -> Result<String, JsValue> {
    let slices = crate::extract_glb_image_slices(bytes).map_err(error)?;
    Ok(write_image_slices(&slices))
}

#[wasm_bindgen]
impl World {
    #[must_use]
    #[wasm_bindgen(constructor)]
    pub fn new() -> World {
        Self::default()
    }

    /// Mount a Worker-parsed `KMDL` model (`web/pkg-assets` `parseGlbToPacked`) plus optional
    /// browser-decoded `ImageBitmap` textures at `root`, returning its actor ID.
    ///
    /// # Errors
    /// Rejects malformed `KMDL` buffers, singular root matrices, or bitmap array errors.
    #[allow(clippy::needless_pass_by_value)]
    #[wasm_bindgen(js_name = addPacked)]
    pub fn add_packed_model(
        &mut self,
        packed_bytes: &[u8],
        root: &js_sys::Float32Array,
        bitmaps: Option<js_sys::Array>,
        ktx2_buffers: Option<js_sys::Array>,
    ) -> Result<u32, JsValue> {
        let mat = matrix_js(root)?;
        let decoded = match bitmaps {
            Some(ref arr) => decode_bitmaps_array(arr)?,
            None => Vec::new(),
        };
        let ktx2 = match ktx2_buffers {
            Some(ref arr) => decode_ktx2_array(arr)?,
            None => Vec::new(),
        };
        let id = self
            .add_packed_with_ktx2(packed_bytes, mat, decoded, ktx2)
            .map_err(error)?;
        u32::try_from(id).map_err(|_| err_str("actor id overflow"))
    }

    #[cfg(feature = "glb-parse")]
    #[wasm_bindgen(js_name = addGlb)]
    pub fn add_model(
        &mut self,
        bytes: &[u8],
        root: &[f32],
        animated: bool,
    ) -> Result<usize, JsValue> {
        self.add_glb(bytes, matrix(root)?, animated).map_err(error)
    }

    #[cfg(feature = "glb-parse")]
    #[wasm_bindgen(js_name = addGlbWithPretranscoded)]
    pub fn add_model_pretranscoded(
        &mut self,
        bytes: &[u8],
        root: &[f32],
        animated: bool,
        pretranscoded: &js_sys::Array,
    ) -> Result<usize, JsValue> {
        let len = pretranscoded.length();
        let mut unpacked = Vec::with_capacity(len as usize);
        for i in 0..len {
            let entry = pretranscoded.get(i);
            if entry.is_null() || entry.is_undefined() {
                unpacked.push(None);
                continue;
            }
            let arr = entry
                .dyn_into::<js_sys::Uint8Array>()
                .map_err(|_| err_str("expected Uint8Array or null in pretranscoded KTX2 array"))?;
            let ct = crate::unpack_pretranscoded_ktx2(&arr.to_vec()).map_err(error)?;
            unpacked.push(Some(ct));
        }
        self.add_glb_with_pretranscoded(bytes, matrix(root)?, animated, unpacked)
            .map_err(error)
    }

    #[allow(clippy::missing_errors_doc)]
    #[wasm_bindgen(js_name = cloneActor)]
    pub fn clone_model(&mut self, template_id: usize, root: &[f32]) -> Result<usize, JsValue> {
        self.clone_actor(template_id, matrix(root)?).map_err(error)
    }

    #[cfg(feature = "glb-parse")]
    #[wasm_bindgen(js_name = addGlbBitmaps)]
    pub fn add_glb_bitmaps(
        &mut self,
        bytes: &[u8],
        root: &js_sys::Float32Array,
        rigged: bool,
        bitmaps: &js_sys::Array,
    ) -> Result<u32, JsValue> {
        let mat = matrix_js(root)?;
        let decoded = decode_bitmaps_array(bitmaps)?;
        let id = self
            .add_glb_with_bitmaps(bytes, mat, rigged, decoded)
            .map_err(error)?;
        u32::try_from(id).map_err(|_| err_str("actor id overflow"))
    }

    #[cfg(feature = "glb-parse")]
    #[allow(clippy::needless_pass_by_value)]
    #[wasm_bindgen(js_name = addGlbWithMedia)]
    pub fn add_glb_with_media_js(
        &mut self,
        bytes: &[u8],
        root: &js_sys::Float32Array,
        rigged: bool,
        pretranscoded: Option<js_sys::Array>,
        bitmaps: Option<js_sys::Array>,
    ) -> Result<u32, JsValue> {
        let mat = matrix_js(root)?;
        let mut unpacked = Vec::new();
        if let Some(arr) = pretranscoded {
            let len = arr.length();
            unpacked.reserve(len as usize);
            for i in 0..len {
                let entry = arr.get(i);
                if entry.is_null() || entry.is_undefined() {
                    unpacked.push(None);
                } else {
                    let u8a = entry.dyn_into::<js_sys::Uint8Array>().map_err(|_| {
                        err_str("expected Uint8Array or null in pretranscoded array")
                    })?;
                    let ct = crate::unpack_pretranscoded_ktx2(&u8a.to_vec()).map_err(error)?;
                    unpacked.push(Some(ct));
                }
            }
        }
        let decoded = match bitmaps {
            Some(ref arr) => decode_bitmaps_array(arr)?,
            None => Vec::new(),
        };
        let id = self
            .add_glb_with_media(bytes, mat, rigged, unpacked, decoded)
            .map_err(error)?;
        u32::try_from(id).map_err(|_| err_str("actor id overflow"))
    }

    /// Read bone names, rest rotations, and VRM humanoid mapping for `id`.
    ///
    /// # Errors
    /// Rejects unknown actors or actors without a skeleton rig.
    #[wasm_bindgen(js_name = rigInfo)]
    pub fn rig_info(&self, id: usize) -> Result<String, JsValue> {
        let rig = self.rig(id).ok_or_else(|| err_str("actor has no rig"))?;
        let names = rig.names();
        let rotations = rig.rotations();
        let bone_worlds = self.actor_bone_worlds(id);
        Ok(write_core_rig_info(
            &names,
            &rotations,
            rig.humanoid(),
            rig.expressions(),
            rig.look_at(),
            rig.morph_target_names(),
            &bone_worlds,
        ))
    }
}
