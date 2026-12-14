//! Slim WebGL 2 game-runtime WASM binding (`--no-default-features --features core-webgl`).
//!
//! Exposes 100% of production game-engine capabilities (Gates 1-6: unrestricted raw GLSL 300 es
//! shaders, full GPU pipeline state, 3D LUTs, render layers, `MToon`, shadow ergonomics,
//! simultaneous GPU skinning + 256 sparse GPU morphs, live mutable scene graph, streaming cloth
//! vertex sub-uploads, VRM 1.0/0.x + `SpringBone` physics, multi-pass `RenderTarget` graph, KTX2
//! GPU-compressed textures, `EXT_meshopt_compression`, `KHR_draco_mesh_compression` inspection,
//! `KHR_parallel_shader_compile` async prewarm, and zero-copy WASM transform views) without
//! offline pathtracer, 3DGS splats, physics, CSG, KSL, or showcase bloat (`<= 450 KiB` gzipped).

use crate::{
    CustomVertexAttr, EnvironmentConfig, Geometry, Instance, InstanceState,
    MAX_CUSTOM_VERTEX_ATTRS, MAX_MORPH_TARGETS, MAX_RAW_SHADERS, Material, MorphTargetData,
    RawShaderDesc, RenderGraphCommand, SamplerFilter, SamplerWrap, Scene, SceneMutation,
    SidecarSkinSpec, Texture, Texture3D, Texture3DFormat, TextureFormat2D, TextureSampler,
    UniformValue, Vertex, VrmExpression, VrmLookAtConfig, World, from_glb, from_streams,
    render::{Camera, View, webgl::WebGl2Renderer},
};
use serde::{Deserialize, Serialize, de::DeserializeSeed};
use wasm_bindgen::{JsCast, prelude::*};

struct MaterialPatchSeed<'a>(&'a mut Material);

impl<'de> DeserializeSeed<'de> for MaterialPatchSeed<'_> {
    type Value = ();
    fn deserialize<D: serde::Deserializer<'de>>(self, deserializer: D) -> Result<(), D::Error> {
        struct Vis<'a>(&'a mut Material);
        impl<'de> serde::de::Visitor<'de> for Vis<'_> {
            type Value = ();
            fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                f.write_str("material JSON object")
            }
            #[allow(clippy::too_many_lines)]
            fn visit_map<A: serde::de::MapAccess<'de>>(self, mut map: A) -> Result<(), A::Error> {
                let m = self.0;
                while let Some(k) = map.next_key::<&str>()? {
                    match k {
                        "name" => m.name = map.next_value()?,
                        "base_color" => m.base_color = map.next_value()?,
                        "metallic" => m.metallic = map.next_value()?,
                        "roughness" => m.roughness = map.next_value()?,
                        "emissive" => m.emissive = map.next_value()?,
                        "base_map" => m.base_map = map.next_value()?,
                        "normal_map" => m.normal_map = map.next_value()?,
                        "mr_map" => m.mr_map = map.next_value()?,
                        "emissive_map" => m.emissive_map = map.next_value()?,
                        "normal_scale" => m.normal_scale = map.next_value()?,
                        "alpha_cutoff" => m.alpha_cutoff = map.next_value()?,
                        "blend" => m.blend = map.next_value()?,
                        "double_sided" => m.double_sided = map.next_value()?,
                        "unlit" => m.unlit = map.next_value()?,
                        "clearcoat" => m.clearcoat = map.next_value()?,
                        "clearcoat_roughness" => m.clearcoat_roughness = map.next_value()?,
                        "sheen_color" => m.sheen_color = map.next_value()?,
                        "sheen_roughness" => m.sheen_roughness = map.next_value()?,
                        "transmission" => m.transmission = map.next_value()?,
                        "ior" => m.ior = map.next_value()?,
                        "iridescence" => m.iridescence = map.next_value()?,
                        "occlusion" => m.occlusion = map.next_value()?,
                        "occlusion_strength" => m.occlusion_strength = map.next_value()?,
                        "anisotropy" => m.anisotropy = map.next_value()?,
                        "anisotropy_rotation" => m.anisotropy_rotation = map.next_value()?,
                        "specular_intensity" => m.specular_intensity = map.next_value()?,
                        "specular_color" => m.specular_color = map.next_value()?,
                        "thickness" => m.thickness = map.next_value()?,
                        "attenuation_color" => m.attenuation_color = map.next_value()?,
                        "attenuation_distance" => m.attenuation_distance = map.next_value()?,
                        "stylized_mode" => m.stylized_mode = map.next_value()?,
                        "stylized_param" => m.stylized_param = map.next_value()?,
                        "time_phase" => m.time_phase = map.next_value()?,
                        "custom_shader" => m.custom_shader = map.next_value()?,
                        "custom_params" => m.custom_params = map.next_value()?,
                        "cull_mode" => m.cull_mode = map.next_value()?,
                        "blend_mode" => m.blend_mode = map.next_value()?,
                        "depth_write" => m.depth_write = map.next_value()?,
                        "depth_test" => m.depth_test = map.next_value()?,
                        "depth_func" => m.depth_func = map.next_value()?,
                        "color_write" => m.color_write = map.next_value()?,
                        "stencil" => m.stencil = map.next_value()?,
                        "polygon_offset" => m.polygon_offset = map.next_value()?,
                        "render_order" => m.render_order = map.next_value()?,
                        "raw_shader" => m.raw_shader = map.next_value()?,
                        "custom_depth_shader" => m.custom_depth_shader = map.next_value()?,
                        "mtoon" => m.mtoon = map.next_value()?,
                        _ => {
                            let _ = map.next_value::<serde::de::IgnoredAny>()?;
                        }
                    }
                }
                Ok(())
            }
        }
        deserializer.deserialize_map(Vis(self.0))
    }
}

fn patch_material_json(mat: &mut Material, json: &str) -> Result<(), JsValue> {
    let mut de = serde_json::Deserializer::from_str(json);
    MaterialPatchSeed(mat).deserialize(&mut de).map_err(error)?;
    de.end().map_err(error)
}

#[derive(Serialize)]
struct CoreStats<'a> {
    backend: &'static str,
    #[serde(rename = "paletteBytes")]
    palette_bytes: usize,
    instances: usize,
    geometries: usize,
    triangles: usize,
    materials: usize,
    draws: usize,
    warnings: &'a [String],
}

#[derive(Serialize)]
struct CoreRigInfo<'a> {
    names: &'a [String],
    rotations: &'a [f32],
    humanoid: &'a std::collections::BTreeMap<String, usize>,
    expressions: &'a [VrmExpression],
    look_at: Option<&'a VrmLookAtConfig>,
    morph_target_names: &'a std::collections::BTreeMap<usize, Vec<String>>,
    bone_worlds: &'a [[f32; 16]],
}

const TRANSFORM_CACHE_MAX_FLOATS: usize = 8192;

fn error(e: impl std::fmt::Display) -> JsValue {
    JsValue::from_str(&format!("{e:#}"))
}

fn copy_f32<'a>(scratch: &'a mut Vec<f32>, src: &js_sys::Float32Array) -> &'a [f32] {
    let n = src.length() as usize;
    scratch.resize(n, 0.0);
    src.copy_to(scratch);
    scratch
}

fn copy_vec3_js(src: &js_sys::Float32Array) -> Result<Vec<[f32; 3]>, JsValue> {
    let len = src.length() as usize;
    if !len.is_multiple_of(3) {
        return Err(error("expected flat vec3 Float32Array"));
    }
    let mut flat = vec![0.0_f32; len];
    src.copy_to(&mut flat);
    Ok(flat.chunks_exact(3).map(|c| [c[0], c[1], c[2]]).collect())
}

fn copy_vec4_js(src: &js_sys::Float32Array) -> Result<Vec<[f32; 4]>, JsValue> {
    let len = src.length() as usize;
    if !len.is_multiple_of(4) {
        return Err(error("expected flat vec4 Float32Array"));
    }
    let mut flat = vec![0.0_f32; len];
    src.copy_to(&mut flat);
    Ok(flat
        .chunks_exact(4)
        .map(|c| [c[0], c[1], c[2], c[3]])
        .collect())
}

fn matrix(root: &[f32]) -> Result<glam::Mat4, JsValue> {
    if root.len() != 16 {
        return Err(error("expected a column-major 4x4 transform"));
    }
    Ok(glam::Mat4::from_cols_slice(root))
}

fn matrix_js(root: &js_sys::Float32Array) -> Result<glam::Mat4, JsValue> {
    if root.length() != 16 {
        return Err(error("expected a column-major 4x4 transform"));
    }
    let mut arr = [0.0_f32; 16];
    root.copy_to(&mut arr);
    Ok(glam::Mat4::from_cols_array(&arr))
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

#[derive(Deserialize)]
struct StreamSamplers {
    #[serde(default)]
    textures: Vec<StreamTextureSampler>,
}

#[derive(Deserialize, Default)]
#[serde(default)]
struct StreamTextureSampler {
    wrap_u: Option<SamplerWrap>,
    wrap_v: Option<SamplerWrap>,
    filter: Option<SamplerFilter>,
    is_hdr_rgbm: Option<bool>,
}

fn apply_stream_samplers(layout: &str, scene: &mut Scene) -> Result<(), anyhow::Error> {
    let Ok(parsed) = serde_json::from_str::<StreamSamplers>(layout) else {
        return Ok(());
    };
    for (idx, item) in parsed.textures.into_iter().enumerate() {
        if idx >= scene.textures.len() {
            break;
        }
        let has_override = item.wrap_u.is_some()
            || item.wrap_v.is_some()
            || item.filter.is_some()
            || item.is_hdr_rgbm.is_some();
        if has_override {
            let sampler = TextureSampler {
                wrap_u: item.wrap_u.unwrap_or_default(),
                wrap_v: item.wrap_v.unwrap_or_default(),
                filter: item.filter.unwrap_or_default(),
                is_hdr_rgbm: item.is_hdr_rgbm.unwrap_or(false),
            };
            scene.set_texture_sampler(idx, sampler)?;
        }
    }
    Ok(())
}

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
            .map_err(|_| error("expected ImageBitmap or null"))?;
        out.push(Some(bmp));
    }
    Ok(out)
}

/// Inspect a GLB for `KHR_draco_mesh_compression` primitives and return JSON metadata
/// (`mesh_index`, `primitive_index`, `buffer_view`, `byte_offset`, `byte_length`, `attributes`)
/// for a JS Draco decoder bridge.
#[wasm_bindgen(js_name = inspectDracoPrimitives)]
pub fn inspect_draco_primitives_js(bytes: &[u8]) -> Result<String, JsValue> {
    let prims = crate::inspect_draco_primitives(bytes).map_err(error)?;
    serde_json::to_string(&prims).map_err(error)
}

#[wasm_bindgen]
pub struct Viewer {
    gpu: Box<WebGl2Renderer>,
    scratch_f32: Vec<f32>,
    prev_transforms: Vec<f32>,
    transforms_cached: bool,
    last_view: Option<([u32; 19], View)>,
}

#[wasm_bindgen]
impl Viewer {
    /// Create a slim WebGL 2 core game renderer bound to `canvas`.
    ///
    /// # Errors
    /// Rejects canvases that cannot initialize a WebGL 2 context.
    #[allow(clippy::unused_async)]
    #[wasm_bindgen(js_name = create)]
    pub async fn create(canvas: web_sys::HtmlCanvasElement) -> Result<Viewer, JsValue> {
        std::panic::set_hook(Box::new(|p| web_sys::console::error_1(&error(p))));
        let gpu = WebGl2Renderer::new(&canvas, placeholder_scene()).map_err(error)?;
        Ok(Self {
            gpu: Box::new(gpu),
            scratch_f32: Vec::new(),
            prev_transforms: Vec::new(),
            transforms_cached: false,
            last_view: None,
        })
    }

    pub fn load(&mut self, bytes: &[u8]) -> Result<(), JsValue> {
        let scene = from_glb(bytes).map_err(error)?;
        self.gpu.load(scene).map_err(error)?;
        self.transforms_cached = false;
        Ok(())
    }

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
        let byte_offset = u32::try_from(staging.as_ptr() as usize).ok()?;
        let length = u32::try_from(staging.len()).ok()?;
        let mem: js_sys::WebAssembly::Memory = wasm_bindgen::memory().dyn_into().ok()?;
        Some(js_sys::Float32Array::new_with_byte_offset_and_length(
            &mem.buffer(),
            byte_offset,
            length,
        ))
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
        let byte_offset = u32::try_from(staging.as_ptr() as usize).ok()?;
        let length = u32::try_from(staging.len()).ok()?;
        let mem: js_sys::WebAssembly::Memory = wasm_bindgen::memory().dyn_into().ok()?;
        Some(js_sys::Float32Array::new_with_byte_offset_and_length(
            &mem.buffer(),
            byte_offset,
            length,
        ))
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
            return Err(error("morph target_count out of range"));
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

    #[wasm_bindgen(js_name = mutateScene)]
    pub fn mutate_scene(&mut self, ops_json: &str) -> Result<String, JsValue> {
        let ops: Vec<SceneMutation> = serde_json::from_str(ops_json).map_err(error)?;
        let receipt = self.gpu.mutate_scene(ops).map_err(error)?;
        serde_json::to_string(&receipt).map_err(error)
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
        let spec: SidecarSkinSpec = serde_json::from_str(spec_json).map_err(error)?;
        let v = vertices.to_vec();
        let idx = indices.to_vec();
        let j = joints.to_vec();
        let w = weights.to_vec();
        let receipt = self
            .gpu
            .attach_skinned_mesh(spec, &v, &idx, &j, &w)
            .map_err(error)?;
        serde_json::to_string(&receipt).map_err(error)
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
        let cmd: RenderGraphCommand = serde_json::from_str(cmd_json).map_err(error)?;
        let receipt = self.gpu.execute_render_graph(cmd).map_err(error)?;
        serde_json::to_string(&receipt).map_err(error)
    }

    #[wasm_bindgen(js_name = uploadKtx2)]
    pub fn upload_ktx2(&mut self, bytes: &[u8]) -> Result<u32, JsValue> {
        let id = self.gpu.upload_ktx2(bytes).map_err(error)?;
        u32::try_from(id).map_err(error)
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
        patch_material_json(&mut material, json)?;
        self.gpu.set_material(index, material).map_err(error)
    }

    #[wasm_bindgen(js_name = setEnvironment)]
    pub fn set_environment(&mut self, json: &str) -> Result<(), JsValue> {
        let env: EnvironmentConfig = serde_json::from_str(json).map_err(error)?;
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
            return Err(error("raw shader slot out of range"));
        }
        let desc: RawShaderDesc = serde_json::from_str(desc_json).map_err(error)?;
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
            return Err(error("raw shader slot out of range"));
        }
        let uniforms: std::collections::BTreeMap<String, UniformValue> =
            serde_json::from_str(uniforms_json).map_err(error)?;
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

    #[wasm_bindgen(js_name = prewarmShaders)]
    pub fn prewarm_shaders(&mut self) -> Result<u32, JsValue> {
        self.gpu.prewarm_shaders().map_err(error)
    }

    #[wasm_bindgen(js_name = pendingShaderCompiles)]
    pub fn pending_shader_compiles(&mut self) -> u32 {
        self.gpu.pending_shader_compiles()
    }

    #[wasm_bindgen(js_name = uploadTexture3D)]
    pub fn upload_texture_3d(
        &mut self,
        width: u32,
        height: u32,
        depth: u32,
        format: &str,
        data: &[u8],
    ) -> Result<u32, JsValue> {
        let fmt = match format.trim().to_ascii_lowercase().as_str() {
            "rgba8" | "rgba8_unorm" | "rgba8unorm" => Texture3DFormat::Rgba8Unorm,
            "rgba16f" | "rgba16_float" | "rgba16float" => Texture3DFormat::Rgba16Float,
            "rg32f" | "rg32_float" | "rg32float" => Texture3DFormat::Rg32Float,
            other => return Err(error(format!("unsupported 3D texture format '{other}'"))),
        };
        let tex = Texture3D {
            width,
            height,
            depth,
            format: fmt,
            data: data.to_vec(),
        };
        let idx = self.gpu.push_texture_3d(tex).map_err(error)?;
        u32::try_from(idx).map_err(error)
    }

    #[wasm_bindgen(js_name = setGeometryCustomAttr)]
    pub fn set_geometry_custom_attr(
        &mut self,
        geom_idx: u32,
        slot: u32,
        name: &str,
        data: &js_sys::Float32Array,
    ) -> Result<(), JsValue> {
        let s = slot as usize;
        if s >= MAX_CUSTOM_VERTEX_ATTRS {
            return Err(error("custom vertex attribute slot out of range"));
        }
        let attr =
            CustomVertexAttr::from_name_and_data(name, copy_vec4_js(data)?).map_err(error)?;
        self.gpu
            .set_geometry_custom_attr(geom_idx as usize, s, attr)
            .map_err(error)
    }

    #[wasm_bindgen(js_name = setInstanceState)]
    pub fn set_instance_state(&mut self, index: u32, state_json: &str) -> Result<(), JsValue> {
        let state: InstanceState = serde_json::from_str(state_json).map_err(error)?;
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
            .ok_or_else(|| error("material index out of range"))?;
        patch_material_json(&mut updated, patch_json)?;
        self.gpu.update_material_state(idx, updated).map_err(error)
    }

    #[wasm_bindgen(js_name = setActiveLayerMask)]
    pub fn set_active_layer_mask(&mut self, mask: u32) -> Result<(), JsValue> {
        let mut env = self.gpu.scene().environment.clone();
        env.active_layer_mask = mask;
        self.gpu.set_environment(env).map_err(error)
    }

    #[wasm_bindgen(js_name = setOverrideMaterial)]
    pub fn set_override_material(&mut self, mat_idx: Option<u32>) -> Result<(), JsValue> {
        let mut env = self.gpu.scene().environment.clone();
        env.override_material = mat_idx.map(|i| i as usize);
        self.gpu.set_environment(env).map_err(error)
    }

    #[wasm_bindgen(js_name = setShadowConfig)]
    pub fn set_shadow_config(&mut self, config_json: &str) -> Result<(), JsValue> {
        #[derive(Deserialize)]
        #[serde(deny_unknown_fields)]
        struct ShadowCfg {
            auto_update: Option<bool>,
            needs_update: Option<bool>,
            bounds: Option<[f32; 6]>,
            clear_bounds: Option<bool>,
            cascades: Option<u8>,
        }
        let cfg: ShadowCfg = serde_json::from_str(config_json).map_err(error)?;
        let mut env = self.gpu.scene().environment.clone();
        if let Some(a) = cfg.auto_update {
            env.shadow_auto_update = a;
        }
        if let Some(n) = cfg.needs_update {
            env.shadow_needs_update = n;
        }
        if cfg.clear_bounds == Some(true) {
            env.shadow_bounds = None;
        } else if let Some(b) = cfg.bounds {
            env.shadow_bounds = Some(b);
        }
        if let Some(c) = cfg.cascades {
            env.shadow_cascades = c;
        }
        self.gpu.set_environment(env).map_err(error)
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
        let sampler = match sampler_json.as_deref() {
            Some(s) if !s.trim().is_empty() => serde_json::from_str(s).map_err(error)?,
            _ => TextureSampler::default(),
        };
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
        u32::try_from(idx).map_err(error)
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
        if ![yaw, pitch, distance, seconds]
            .into_iter()
            .all(f32::is_finite)
            || light > 3
        {
            return Err(error("invalid camera or time"));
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

    #[wasm_bindgen(js_name = drawCamera)]
    pub fn draw_camera(
        &mut self,
        view: &js_sys::Float32Array,
        seconds: f32,
        light: u32,
        wireframe: bool,
    ) -> Result<(), JsValue> {
        if view.length() != 19 || !seconds.is_finite() || light > 3 {
            return Err(error("expected 19 view floats, finite time and light 0..3"));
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
    pub fn stats(&self) -> String {
        let scene = self.gpu.scene();
        let st = CoreStats {
            backend: "WebGL 2 (core)",
            palette_bytes: self.gpu.palette_bytes(),
            instances: scene.instances.len(),
            geometries: scene.geometries.len(),
            triangles: self.gpu.triangles(),
            materials: scene.materials.len(),
            draws: self.gpu.draws(),
            warnings: &scene.warnings,
        };
        serde_json::to_string(&st).unwrap_or_else(|_| "{}".to_string())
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
        let sampler = match sampler_json {
            Some(ref json) if !json.trim().is_empty() => {
                serde_json::from_str::<TextureSampler>(json).map_err(error)?
            }
            _ => TextureSampler::default(),
        };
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
    #[wasm_bindgen(js_name = uploadPretranscodedKtx2)]
    pub fn upload_pretranscoded_ktx2(&mut self, packed: &[u8]) -> Result<usize, JsValue> {
        self.gpu.upload_pretranscoded_ktx2(packed).map_err(error)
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
/// Call inside a Web Worker (no WebGL context required) with `target_format` from
/// `viewer.supportedKtx2Target()` (or `"auto"`, `"bc7"`, `"etc2"`, `"s3tc"`, `"rgba8"`), then
/// transfer the returned `Uint8Array.buffer` to the main thread and pass to
/// `viewer.uploadPretranscodedKtx2(packed)`.
///
/// # Errors
/// Rejects malformed KTX2 containers or unsupported target format strings.
#[wasm_bindgen(js_name = transcodeKtx2)]
pub fn transcode_ktx2(bytes: &[u8], target_format: &str) -> Result<js_sys::Uint8Array, JsValue> {
    let packed = crate::transcode_ktx2_packed(bytes, target_format).map_err(error)?;
    Ok(js_sys::Uint8Array::from(packed.as_slice()))
}

/// Extract `[byteOffset, byteLength]` slices (JSON array indexed by glTF image index, with `null`
/// for unused or non-KTX2 images) for all material-referenced KTX2 textures inside a GLB so a Web
/// Worker pool can transcode them in parallel via `transcodeKtx2` before calling
/// `world.addGlbWithPretranscoded`.
///
/// # Errors
/// Rejects malformed GLB headers or invalid glTF JSON.
#[wasm_bindgen(js_name = extractGlbKtx2)]
pub fn extract_glb_ktx2(bytes: &[u8]) -> Result<String, JsValue> {
    let slices = crate::extract_glb_ktx2_slices(bytes).map_err(error)?;
    serde_json::to_string(&slices).map_err(error)
}

#[wasm_bindgen]
impl World {
    #[must_use]
    #[wasm_bindgen(constructor)]
    pub fn new() -> World {
        Self::default()
    }

    /// Append a GLB asset into this world and return its actor ID.
    ///
    /// # Errors
    /// Rejects invalid GLB data or singular root matrices.
    #[wasm_bindgen(js_name = addGlb)]
    pub fn add_model(
        &mut self,
        bytes: &[u8],
        root: &[f32],
        animated: bool,
    ) -> Result<usize, JsValue> {
        self.add_glb(bytes, matrix(root)?, animated).map_err(error)
    }

    /// Append a GLB asset using Worker-pretranscoded `KTXP` buffers (JS `Array` of `Uint8Array` or
    /// `null` indexed by glTF image slot from `extractGlbKtx2` + `transcodeKtx2`), eliminating
    /// synchronous main-thread Basis/Zstd transcoding during boot and live outfit swaps.
    ///
    /// # Errors
    /// Rejects invalid GLB data, malformed `KTXP` entries, or singular root matrices.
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
                .map_err(|_| error("expected Uint8Array or null in pretranscoded KTX2 array"))?;
            let ct = crate::unpack_pretranscoded_ktx2(&arr.to_vec()).map_err(error)?;
            unpacked.push(Some(ct));
        }
        self.add_glb_with_pretranscoded(bytes, matrix(root)?, animated, unpacked)
            .map_err(error)
    }

    /// Clone an existing actor at `root` without re-parsing GLB bytes or re-decoding textures.
    /// Shares GPU vertex/index/morph/texture buffers with `template_id` while giving rigged and
    /// morphed clones independent skeletons, `SpringBone` physics, bone sockets, and morph weights.
    ///
    /// # Errors
    /// Rejects unknown `template_id` or singular `root` transforms.
    #[wasm_bindgen(js_name = cloneActor)]
    pub fn clone_model(&mut self, template_id: usize, root: &[f32]) -> Result<usize, JsValue> {
        self.clone_actor(template_id, matrix(root)?).map_err(error)
    }

    /// Append a GLB asset with browser-decoded `ImageBitmap` textures.
    ///
    /// # Errors
    /// Rejects invalid GLB data, root matrices, or bitmap arrays.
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
        u32::try_from(id).map_err(error)
    }

    /// Read bone names, rest rotations, and VRM humanoid mapping for `id`.
    ///
    /// # Errors
    /// Rejects unknown actors or actors without a skeleton rig.
    #[wasm_bindgen(js_name = rigInfo)]
    pub fn rig_info(&self, id: usize) -> Result<String, JsValue> {
        let rig = self.rig(id).ok_or_else(|| error("actor has no rig"))?;
        let names = rig.names();
        let rotations = rig.rotations();
        let bone_worlds = self.actor_bone_worlds(id);
        let info = CoreRigInfo {
            names: &names,
            rotations: &rotations,
            humanoid: rig.humanoid(),
            expressions: rig.expressions(),
            look_at: rig.look_at(),
            morph_target_names: rig.morph_target_names(),
            bone_worlds: &bone_worlds,
        };
        serde_json::to_string(&info).map_err(error)
    }
}
