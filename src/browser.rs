use crate::{
    CustomVertexAttr, EnvironmentConfig, Geometry, Instance, InstanceState, LineVertex,
    MAX_CLIP_PLANES, MAX_CUSTOM_SHADERS, MAX_CUSTOM_VERTEX_ATTRS, MAX_MORPH_TARGETS,
    MAX_RAW_SHADERS, Material, MorphTargetData, RawShaderDesc, RenderGraphCommand, SamplerFilter,
    SamplerWrap, Scene, SceneMutation, SidecarSkinSpec, SpriteInstance, Texture, Texture3D,
    Texture3DFormat, TextureSampler, UniformValue, Vertex, World,
    bvh::SceneBvh,
    from_glb, from_streams,
    hdr::{HdrImage, PMREM_MIPS, decode_exr_hdr, decode_rgbe_hdr, generate_studio_hdr},
    ksl::{KslGraph, preset_graph},
    mesh_ops::CsgOp,
    particles::{ParticleEmitterConfig, ParticleInstance, ParticleSystem},
    pathtrace::PathTraceConfig,
    physics::{PhysicsConfig, PhysicsWorld, RigidBodyDesc, StaticPlane},
    render::{Camera, Renderer, View, request_device},
    showcase_with_motion,
    splat::{MAX_SPLATS, SplatCloud, SplatInfo},
    textures::ProceduralTexture,
};
use serde::Deserialize;
use wasm_bindgen::{JsCast, prelude::*};
use wgpu::{CurrentSurfaceTexture as Current, SurfaceConfiguration};

const TRANSFORM_CACHE_MAX_FLOATS: usize = 8192;
const MAX_WASM_PARTICLES: usize = 100_000;

fn set_prop(obj: &JsValue, key: &str, val: &JsValue) {
    let _ = js_sys::Reflect::set(obj, &JsValue::from_str(key), val);
}

fn make_blob(slice: &js_sys::Uint8Array, mime: &str) -> Result<JsValue, JsValue> {
    let ctor = js_sys::Reflect::get(&js_sys::global(), &JsValue::from_str("Blob"))?
        .dyn_into::<js_sys::Function>()
        .map_err(|_| error("Blob constructor unavailable"))?;
    let parts = js_sys::Array::of1(slice);
    let opts = js_sys::Object::new();
    set_prop(&opts, "type", &JsValue::from_str(mime));
    let args = js_sys::Array::of2(&parts, &opts);
    js_sys::Reflect::construct(&ctor, &args)
}

fn call_create_image_bitmap(
    create_fn: &js_sys::Function,
    source: &JsValue,
    w0: u32,
    h0: u32,
    limit: u32,
) -> Result<js_sys::Promise, JsValue> {
    let opts = js_sys::Object::new();
    set_prop(&opts, "colorSpaceConversion", &JsValue::from_str("none"));
    set_prop(&opts, "premultiplyAlpha", &JsValue::from_str("none"));
    if w0 > limit || h0 > limit {
        let scale = f64::from(limit) / f64::from(w0.max(h0));
        let rw = (f64::from(w0) * scale).round().max(1.0);
        let rh = (f64::from(h0) * scale).round().max(1.0);
        set_prop(&opts, "resizeWidth", &JsValue::from_f64(rw));
        set_prop(&opts, "resizeHeight", &JsValue::from_f64(rh));
        set_prop(&opts, "resizeQuality", &JsValue::from_str("low"));
    }
    let promise = create_fn
        .call2(&JsValue::UNDEFINED, source, &opts)
        .or_else(|_| create_fn.call1(&JsValue::UNDEFINED, source))?;
    promise
        .dyn_into::<js_sys::Promise>()
        .map_err(|_| error("createImageBitmap did not return a Promise"))
}

fn decode_glb_bitmaps_from_slices(
    bytes: &js_sys::Uint8Array,
    raw: &[u8],
    slices: &[Option<(usize, usize, String)>],
    max_edge: u32,
) -> Result<(js_sys::Promise, bool), JsValue> {
    let limit = max_edge.clamp(1, 4096);
    let create_val =
        js_sys::Reflect::get(&js_sys::global(), &JsValue::from_str("createImageBitmap"))
            .unwrap_or(JsValue::UNDEFINED);
    let Ok(create_fn) = create_val.dyn_into::<js_sys::Function>() else {
        return Ok((js_sys::Promise::resolve(&JsValue::NULL), false));
    };
    if !slices.iter().any(Option::is_some) {
        return Ok((js_sys::Promise::resolve(&JsValue::NULL), false));
    }
    let promises = js_sys::Array::new_with_length(u32::try_from(slices.len()).map_err(error)?);
    for (idx, entry) in slices.iter().enumerate() {
        let slot = u32::try_from(idx).map_err(error)?;
        let Some((offset, len, mime)) = entry.as_ref() else {
            promises.set(slot, js_sys::Promise::resolve(&JsValue::NULL).into());
            continue;
        };
        let (w0, h0) = raw
            .get(*offset..*offset + *len)
            .map_or((0, 0), |s| crate::glb::peek_image_dimensions(s, mime));
        let start = u32::try_from(*offset).map_err(error)?;
        let end = u32::try_from(*offset + *len).map_err(error)?;
        let sub = bytes.subarray(start, end);
        let blob = make_blob(&sub, mime)?;
        let p = call_create_image_bitmap(&create_fn, &blob, w0, h0, limit)?;
        promises.set(slot, p.into());
    }
    let all = js_sys::Promise::all(&promises);
    let prom = wasm_bindgen_futures::future_to_promise(async move {
        let resolved = wasm_bindgen_futures::JsFuture::from(all).await?;
        let arr: js_sys::Array = resolved
            .dyn_into()
            .map_err(|_| error("expected bitmap array"))?;
        for i in 0..arr.length() {
            let v = arr.get(i);
            if let Ok(bmp) = v.dyn_into::<web_sys::ImageBitmap>() {
                let w = bmp.width();
                let h = bmp.height();
                if w > limit || h > limit {
                    let replacement =
                        if let Ok(rp) = call_create_image_bitmap(&create_fn, &bmp, w, h, limit) {
                            wasm_bindgen_futures::JsFuture::from(rp)
                                .await
                                .unwrap_or(JsValue::NULL)
                        } else {
                            JsValue::NULL
                        };
                    bmp.close();
                    arr.set(i, replacement);
                }
            }
        }
        Ok(arr.into())
    });
    Ok((prom, true))
}

fn decode_glb_bitmaps_pure(
    bytes: &js_sys::Uint8Array,
    raw: &[u8],
    max_edge: u32,
) -> Result<js_sys::Promise, JsValue> {
    let slices = crate::glb::extract_glb_image_slices(raw).map_err(error)?;
    Ok(decode_glb_bitmaps_from_slices(bytes, raw, &slices, max_edge)?.0)
}

fn create_2d_surface(
    oc_ctor: Option<&js_sys::Function>,
    w: u32,
    h: u32,
) -> Result<(JsValue, JsValue), JsValue> {
    let s = if let Some(ctor) = oc_ctor {
        js_sys::Reflect::construct(
            ctor,
            &js_sys::Array::of2(
                &JsValue::from_f64(f64::from(w)),
                &JsValue::from_f64(f64::from(h)),
            ),
        )?
    } else {
        let doc = js_sys::Reflect::get(&js_sys::global(), &JsValue::from_str("document"))?;
        let create_el = js_sys::Reflect::get(&doc, &JsValue::from_str("createElement"))?
            .dyn_into::<js_sys::Function>()
            .map_err(|_| error("document.createElement unavailable"))?;
        let el = create_el.call1(&doc, &JsValue::from_str("canvas"))?;
        set_prop(&el, "width", &JsValue::from_f64(f64::from(w)));
        set_prop(&el, "height", &JsValue::from_f64(f64::from(h)));
        el
    };
    let ctx_opts = js_sys::Object::new();
    set_prop(&ctx_opts, "willReadFrequently", &JsValue::TRUE);
    let get_ctx = js_sys::Reflect::get(&s, &JsValue::from_str("getContext"))?
        .dyn_into::<js_sys::Function>()
        .map_err(|_| error("canvas.getContext unavailable"))?;
    let c = get_ctx.call2(&s, &JsValue::from_str("2d"), &ctx_opts)?;
    Ok((s, c))
}

fn rasterize_bitmaps_pure(
    bitmaps: Vec<Option<web_sys::ImageBitmap>>,
) -> Result<Vec<Option<Texture>>, JsValue> {
    let mut out = Vec::with_capacity(bitmaps.len());
    let mut surface: Option<(JsValue, JsValue, u32, u32)> = None;
    let oc_ctor = js_sys::Reflect::get(&js_sys::global(), &JsValue::from_str("OffscreenCanvas"))
        .ok()
        .and_then(|v| v.dyn_into::<js_sys::Function>().ok());

    for slot in bitmaps {
        let Some(bmp) = slot else {
            out.push(None);
            continue;
        };
        let (w, h) = (bmp.width(), bmp.height());
        if w == 0 || h == 0 {
            bmp.close();
            out.push(None);
            continue;
        }
        let res = (|| -> Result<Texture, JsValue> {
            if surface.is_none() {
                let (s, c) = create_2d_surface(oc_ctor.as_ref(), w, h)?;
                surface = Some((s, c, w, h));
            }
            let (s, c, cur_w, cur_h) = surface.as_mut().ok_or_else(|| error("canvas missing"))?;
            let rect = js_sys::Array::of4(
                &JsValue::from_f64(0.0),
                &JsValue::from_f64(0.0),
                &JsValue::from_f64(f64::from(w)),
                &JsValue::from_f64(f64::from(h)),
            );
            if *cur_w != w || *cur_h != h {
                set_prop(s, "width", &JsValue::from_f64(f64::from(w)));
                set_prop(s, "height", &JsValue::from_f64(f64::from(h)));
                *cur_w = w;
                *cur_h = h;
            } else {
                let clear = js_sys::Reflect::get(c, &JsValue::from_str("clearRect"))?
                    .dyn_into::<js_sys::Function>()
                    .map_err(|_| error("clearRect unavailable"))?;
                clear.apply(c, &rect)?;
            }
            let draw = js_sys::Reflect::get(c, &JsValue::from_str("drawImage"))?
                .dyn_into::<js_sys::Function>()
                .map_err(|_| error("drawImage unavailable"))?;
            let draw_args = js_sys::Array::of5(
                &bmp,
                &JsValue::from_f64(0.0),
                &JsValue::from_f64(0.0),
                &JsValue::from_f64(f64::from(w)),
                &JsValue::from_f64(f64::from(h)),
            );
            draw.apply(c, &draw_args)?;
            let get_img = js_sys::Reflect::get(c, &JsValue::from_str("getImageData"))?
                .dyn_into::<js_sys::Function>()
                .map_err(|_| error("getImageData unavailable"))?;
            let img_data = get_img.apply(c, &rect)?;
            let data = js_sys::Reflect::get(&img_data, &JsValue::from_str("data"))?;
            let rgba = copy_rgba_js(&data, (w as usize) * (h as usize) * 4)?;
            Ok(Texture {
                width: w,
                height: h,
                rgba,
            })
        })();
        bmp.close();
        out.push(Some(res?));
    }
    Ok(out)
}

/// Load a GLB into a `World` using parallel multi-threaded `createImageBitmap` decoding
/// and direct GPU `ImageBitmap` texture upload on WebGL 2 (zero CPU pixel readback).
/// Safe to invoke concurrently via `Promise.all` on the same `World`.
struct ParsedGlbStash {
    scene: crate::Scene,
    rig: Option<crate::Rig>,
    sources: Vec<Option<usize>>,
}

thread_local! {
    static PARSED_GLB_STASH: std::cell::RefCell<Vec<Option<ParsedGlbStash>>> =
        const { std::cell::RefCell::new(Vec::new()) };
}

struct StashGuard(usize);
impl Drop for StashGuard {
    fn drop(&mut self) {
        PARSED_GLB_STASH.with(|cell| {
            let mut v = cell.borrow_mut();
            if let Some(slot) = v.get_mut(self.0) {
                *slot = None;
            }
        });
    }
}

fn stash_parsed_glb(item: ParsedGlbStash) -> StashGuard {
    let idx = PARSED_GLB_STASH.with(|cell| {
        let mut v = cell.borrow_mut();
        if let Some(pos) = v.iter().position(Option::is_none) {
            v[pos] = Some(item);
            pos
        } else {
            v.push(Some(item));
            v.len() - 1
        }
    });
    StashGuard(idx)
}

fn take_stashed_glb(idx: usize) -> Option<ParsedGlbStash> {
    PARSED_GLB_STASH.with(|cell| cell.borrow_mut().get_mut(idx).and_then(Option::take))
}

#[wasm_bindgen(js_name = addGlbAsync)]
pub fn add_glb_async(
    world: JsValue,
    bytes: js_sys::Uint8Array,
    root: js_sys::Float32Array,
    rigged: bool,
    max_edge: Option<u32>,
) -> js_sys::Promise {
    let limit = max_edge.unwrap_or(1024);
    let raw = bytes.to_vec();
    let prep = crate::glb::extract_glb_image_slices(&raw)
        .map_err(error)
        .and_then(|slices| {
            let (prom, has_bitmaps) = decode_glb_bitmaps_from_slices(&bytes, &raw, &slices, limit)?;
            Ok((slices, prom, has_bitmaps))
        });
    wasm_bindgen_futures::future_to_promise(async move {
        let (slices, bitmaps_prom, has_bitmaps) = prep?;
        if has_bitmaps {
            let bitmaps = wasm_bindgen_futures::JsFuture::from(bitmaps_prom).await?;
            if let Ok(arr) = bitmaps.clone().dyn_into::<js_sys::Array>() {
                let all_present = slices.iter().enumerate().all(|(i, s)| {
                    if s.is_none() {
                        return true;
                    }
                    u32::try_from(i)
                        .ok()
                        .is_some_and(|idx| arr.get(idx).dyn_into::<web_sys::ImageBitmap>().is_ok())
                });
                if all_present {
                    let placeholders: Vec<Option<crate::Texture>> = slices
                        .iter()
                        .map(|slot| {
                            slot.as_ref().map(|_| crate::Texture {
                                width: 1,
                                height: 1,
                                rgba: vec![255, 255, 255, 255],
                            })
                        })
                        .collect();
                    let parsed = if rigged {
                        crate::glb::rigged_glb_with_predecoded_mapped(
                            &raw,
                            Vec::new(),
                            placeholders,
                        )
                        .map(|(scene, rig, sources)| ParsedGlbStash {
                            scene,
                            rig: Some(rig),
                            sources,
                        })
                        .map_err(error)?
                    } else {
                        crate::glb::from_glb_with_predecoded_mapped(&raw, Vec::new(), placeholders)
                            .map(|(scene, sources)| ParsedGlbStash {
                                scene,
                                rig: None,
                                sources,
                            })
                            .map_err(error)?
                    };
                    let guard = stash_parsed_glb(parsed);
                    let attach_fn =
                        js_sys::Reflect::get(&world, &JsValue::from_str("_attachParsedGlb"))?
                            .dyn_into::<js_sys::Function>()
                            .map_err(|_| error("world._attachParsedGlb unavailable"))?;
                    let slot_val =
                        JsValue::from_f64(f64::from(u32::try_from(guard.0).map_err(error)?));
                    let args = js_sys::Array::of3(&slot_val, &root, &bitmaps);
                    return attach_fn.apply(&world, &args);
                }
            }
            if !bitmaps.is_null() && !bitmaps.is_undefined() {
                let add_fn = js_sys::Reflect::get(&world, &JsValue::from_str("addGlbBitmaps"))?
                    .dyn_into::<js_sys::Function>()
                    .map_err(|_| error("world.addGlbBitmaps unavailable"))?;
                let args = js_sys::Array::of4(&bytes, &root, &JsValue::from_bool(rigged), &bitmaps);
                return add_fn.apply(&world, &args);
            }
        }
        let add_fn = js_sys::Reflect::get(&world, &JsValue::from_str("addGlb"))?
            .dyn_into::<js_sys::Function>()
            .map_err(|_| error("world.addGlb unavailable"))?;
        let args = js_sys::Array::of3(&bytes, &root, &JsValue::from_bool(rigged));
        add_fn.apply(&world, &args)
    })
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct PhysicalPatch {
    clearcoat: Option<f32>,
    #[serde(alias = "clearcoatRoughness")]
    clearcoat_roughness: Option<f32>,
    #[serde(alias = "sheenColor")]
    sheen_color: Option<[f32; 3]>,
    #[serde(alias = "sheenRoughness")]
    sheen_roughness: Option<f32>,
    transmission: Option<f32>,
    ior: Option<f32>,
    iridescence: Option<f32>,
    #[serde(alias = "occlusionStrength")]
    occlusion_strength: Option<f32>,
    anisotropy: Option<f32>,
    #[serde(alias = "anisotropyRotation")]
    anisotropy_rotation: Option<f32>,
    #[serde(alias = "specularIntensity")]
    specular_intensity: Option<f32>,
    #[serde(alias = "specularColor")]
    specular_color: Option<[f32; 3]>,
    thickness: Option<f32>,
    #[serde(alias = "attenuationColor")]
    attenuation_color: Option<[f32; 3]>,
    #[serde(alias = "attenuationDistance")]
    attenuation_distance: Option<f32>,
    #[serde(alias = "stylizedMode")]
    stylized_mode: Option<u8>,
    #[serde(alias = "stylizedParam")]
    stylized_param: Option<f32>,
    #[serde(alias = "timePhase")]
    time_phase: Option<f32>,
    #[serde(
        default,
        alias = "customShader",
        deserialize_with = "deserialize_shader_patch"
    )]
    custom_shader: CustomShaderPatch,
    #[serde(default, alias = "customParams")]
    custom_params: Option<Vec<f32>>,
}

#[derive(Default)]
enum CustomShaderPatch {
    #[default]
    Unchanged,
    Clear,
    Slot(u32),
}

fn deserialize_shader_patch<'de, D>(deserializer: D) -> Result<CustomShaderPatch, D::Error>
where
    D: serde::Deserializer<'de>,
{
    Ok(match Option::<u32>::deserialize(deserializer)? {
        Some(slot) => CustomShaderPatch::Slot(slot),
        None => CustomShaderPatch::Clear,
    })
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
    linear: Option<bool>,
    mipmaps: Option<bool>,
    anisotropy: Option<u8>,
}

struct ParticleSlot {
    system: ParticleSystem,
    instances: Vec<ParticleInstance>,
    additive: bool,
}

struct PhysicsState {
    world: PhysicsWorld,
    scale_by_shape: bool,
    instance_offset: usize,
    body_instances: Vec<usize>,
}

struct PhysicsExtras {
    scale_by_shape: bool,
    instance_offset: usize,
    body_instances: Vec<usize>,
    bodies: Vec<RigidBodyDesc>,
    planes: Vec<StaticPlane>,
}

#[derive(Deserialize)]
struct PathTracePatch {
    eye: Option<[f32; 3]>,
    target: Option<[f32; 3]>,
    #[serde(alias = "fovDeg")]
    fov_deg: Option<f32>,
    #[serde(alias = "maxBounces")]
    max_bounces: Option<u32>,
    denoise: Option<bool>,
    seed: Option<u64>,
    aperture: Option<f32>,
    #[serde(alias = "focusDist")]
    focus_dist: Option<f32>,
}

#[derive(Deserialize)]
struct MeshOpRequest {
    op: String,
    ratio: Option<f32>,
    levels: Option<u32>,
    iterations: Option<u32>,
    lambda: Option<f32>,
    resolution: Option<u32>,
    center: Option<[f32; 3]>,
    #[serde(alias = "at")]
    pos: Option<[f32; 3]>,
    normal: Option<[f32; 3]>,
    up: Option<[f32; 3]>,
    size: Option<[f32; 3]>,
    #[serde(alias = "surfaceOffset")]
    offset: Option<f32>,
    text: Option<String>,
    height: Option<f32>,
    depth: Option<f32>,
    bevel: Option<f32>,
}

fn render_graph_touches_screen(cmd: &RenderGraphCommand) -> bool {
    match cmd {
        RenderGraphCommand::CreateTarget(_)
        | RenderGraphCommand::ResizeTarget { .. }
        | RenderGraphCommand::DestroyTarget { .. }
        | RenderGraphCommand::GenerateMipmap { .. }
        | RenderGraphCommand::DefineGraph { .. } => false,
        RenderGraphCommand::ReadPixels { target, .. } => target.is_none(),
        RenderGraphCommand::RunGraph { .. } => true,
        RenderGraphCommand::RenderPass(p) => p.target.is_none(),
        RenderGraphCommand::BlitPostPass(p) => p.target.is_none(),
        RenderGraphCommand::Execute { commands } => {
            commands.iter().any(render_graph_touches_screen)
        }
    }
}

fn error(e: impl std::fmt::Display) -> JsValue {
    JsValue::from_str(&format!("{e:#}"))
}

fn copy_f32<'a>(buf: &'a mut Vec<f32>, src: &js_sys::Float32Array) -> &'a [f32] {
    let len = src.length() as usize;
    if buf.len() != len {
        buf.resize(len, 0.0);
    }
    if len > 0 {
        src.copy_to(buf);
    }
    buf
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
                    position: [1.0, 0.0, 0.0],
                    normal: [0.0, 0.0, 1.0],
                    uv: [1.0, 0.0],
                    color: [1.0; 4],
                },
                Vertex {
                    position: [0.0, 1.0, 0.0],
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
        instances: vec![Instance::default()],
        ..Scene::default()
    }
}

enum Backend {
    WebGpu {
        gpu: Box<Renderer>,
        surface: wgpu::Surface<'static>,
        config: SurfaceConfiguration,
    },
    #[cfg(feature = "webgl")]
    WebGl2(Box<crate::render::webgl::WebGl2Renderer>),
}

async fn has_webgpu() -> bool {
    let has_prop = web_sys::window().is_some_and(|win| {
        let nav = win.navigator();
        js_sys::Reflect::get(&nav, &JsValue::from_str("gpu"))
            .is_ok_and(|val| !val.is_undefined() && !val.is_null())
    });
    if !has_prop {
        return false;
    }
    wgpu::util::is_browser_webgpu_supported().await
}

async fn create_webgpu(
    canvas: web_sys::HtmlCanvasElement,
    width: u32,
    height: u32,
) -> Result<Viewer, JsValue> {
    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
    let surface = instance
        .create_surface(wgpu::SurfaceTarget::Canvas(canvas))
        .map_err(error)?;
    let adapter = instance
        .request_adapter(&wgpu::RequestAdapterOptions {
            compatible_surface: Some(&surface),
            ..Default::default()
        })
        .await
        .map_err(error)?;
    let (device, queue) = request_device(&adapter).await.map_err(error)?;
    let config = surface
        .get_default_config(&adapter, width, height)
        .ok_or_else(|| error("No compatible canvas format"))?;
    let gpu = Renderer::new(
        device,
        queue,
        config.format,
        [width, height],
        placeholder_scene(),
    )
    .map_err(error)?;
    surface.configure(gpu.device(), &config);
    Ok(Viewer {
        backend: Backend::WebGpu {
            gpu: Box::new(gpu),
            surface,
            config,
        },
        label: "WebGPU",
        showcase_pending: true,
        scratch_f32: Vec::new(),
        ray_in_scratch: Vec::new(),
        ray_out_scratch: Vec::new(),
        physics_scratch: Vec::new(),
        prev_transforms: Vec::new(),
        transforms_cached: false,
        last_view: None,
        bvh: None,
        bvh_tlas_dirty: false,
        particles: Vec::new(),
        physics: None,
    })
}

#[wasm_bindgen]
pub struct Viewer {
    backend: Backend,
    label: &'static str,
    showcase_pending: bool,
    scratch_f32: Vec<f32>,
    ray_in_scratch: Vec<f32>,
    ray_out_scratch: Vec<f32>,
    physics_scratch: Vec<f32>,
    prev_transforms: Vec<f32>,
    transforms_cached: bool,
    last_view: Option<([u32; 19], View)>,
    bvh: Option<SceneBvh>,
    bvh_tlas_dirty: bool,
    particles: Vec<ParticleSlot>,
    physics: Option<PhysicsState>,
}
#[wasm_bindgen]
impl Viewer {
    /// Prefer WebGPU and fall back to direct WebGL 2 when compiled with the webgl feature.
    #[wasm_bindgen(js_name=create)]
    pub async fn create(canvas: web_sys::HtmlCanvasElement) -> Result<Viewer, JsValue> {
        std::panic::set_hook(Box::new(|p| web_sys::console::error_1(&error(p))));
        let width = canvas.width().max(1);
        let height = canvas.height().max(1);
        if has_webgpu().await {
            #[cfg(feature = "webgl")]
            if let Ok(viewer) = create_webgpu(canvas.clone(), width, height).await {
                return Ok(viewer);
            }
            #[cfg(not(feature = "webgl"))]
            return create_webgpu(canvas, width, height).await;
        }
        #[cfg(feature = "webgl")]
        {
            let gpu = crate::render::webgl::WebGl2Renderer::new(&canvas, placeholder_scene())
                .map_err(error)?;
            Ok(Self {
                backend: Backend::WebGl2(Box::new(gpu)),
                label: "WebGL 2",
                showcase_pending: true,
                scratch_f32: Vec::new(),
                ray_in_scratch: Vec::new(),
                ray_out_scratch: Vec::new(),
                physics_scratch: Vec::new(),
                prev_transforms: Vec::new(),
                transforms_cached: false,
                last_view: None,
                bvh: None,
                bvh_tlas_dirty: false,
                particles: Vec::new(),
                physics: None,
            })
        }
        #[cfg(not(feature = "webgl"))]
        {
            Err(error("WebGPU is not available in this browser."))
        }
    }
    pub fn load(&mut self, bytes: &[u8]) -> Result<(), JsValue> {
        self.load_scene(from_glb(bytes).map_err(error)?)
            .map_err(error)
    }
    /// Load once. The result is JSON containing names and rest rotations in node order.
    #[wasm_bindgen(js_name=loadRig)]
    pub fn load_rig(&mut self, bytes: &[u8]) -> Result<String, JsValue> {
        let mut world = World::default();
        let id = world
            .add_glb(bytes, glam::Mat4::IDENTITY, true)
            .map_err(error)?;
        let info = world.rig_info(id)?;
        self.mount(world)?;
        Ok(info)
    }
    /// Absolute local XYZW quaternions, one per node.
    #[wasm_bindgen(js_name=setPose)]
    pub fn set_pose(&mut self, rotations: &js_sys::Float32Array) -> Result<(), JsValue> {
        self.pose_actor(0, rotations)
    }
    /// Transfer a built world. The world handle is consumed.
    pub fn mount(&mut self, mut world: World) -> Result<(), JsValue> {
        match &mut self.backend {
            Backend::WebGpu { gpu, .. } => {
                materialize_bitmaps_for_webgpu(&mut world)?;
                gpu.mount(world).map_err(error)?;
            }
            #[cfg(feature = "webgl")]
            Backend::WebGl2(gpu) => gpu.mount(world).map_err(error)?,
        }
        self.showcase_pending = false;
        self.transforms_cached = false;
        self.bvh = None;
        self.bvh_tlas_dirty = false;
        self.clear_particles();
        self.clear_line_batches();
        self.clear_sprite_batches();
        self.physics = None;
        Ok(())
    }
    #[wasm_bindgen(js_name=poseActor)]
    pub fn pose_actor(
        &mut self,
        id: usize,
        rotations: &js_sys::Float32Array,
    ) -> Result<(), JsValue> {
        let data = copy_f32(&mut self.scratch_f32, rotations);
        match &mut self.backend {
            Backend::WebGpu { gpu, .. } => gpu.pose_actor(id, data).map_err(error)?,
            #[cfg(feature = "webgl")]
            Backend::WebGl2(gpu) => gpu.pose_actor(id, data).map_err(error)?,
        }
        self.transforms_cached = false;
        self.bvh = None;
        self.bvh_tlas_dirty = false;
        Ok(())
    }
    /// Return a zero-copy `Float32Array` view backed directly by WASM linear memory
    /// for single-batch instanced scenes (`count * 16` floats). Write matrices in place,
    /// then call `commitTransforms()` to validate and publish atomically with zero copy.
    /// Returns `undefined` when the mounted scene is not a single-batch instanced scene.
    #[wasm_bindgen(js_name=transformsBuffer)]
    pub fn transforms_buffer(&mut self) -> Option<js_sys::Float32Array> {
        let count = self.backend_scene().instances.len();
        if count == 0 {
            return None;
        }
        let staging = match &mut self.backend {
            Backend::WebGpu { gpu, .. } => gpu.single_models_staging_mut(count)?,
            #[cfg(feature = "webgl")]
            Backend::WebGl2(gpu) => gpu.single_models_staging_mut(count)?,
        };
        let byte_offset = u32::try_from(staging.as_ptr() as usize).ok()?;
        let length = u32::try_from(staging.len()).ok()?;
        let mem: js_sys::WebAssembly::Memory = wasm_bindgen::memory().dyn_into().ok()?;
        Some(js_sys::Float32Array::new_with_byte_offset_and_length(
            &mem.buffer(),
            byte_offset,
            length,
        ))
    }
    /// Atomically validate and publish matrices written into `transformsBuffer()`
    /// with zero JS-to-WASM buffer copy.
    ///
    /// # Errors
    /// Rejects non-finite, non-affine, or singular transforms without mutating the scene.
    #[wasm_bindgen(js_name=commitTransforms)]
    pub fn commit_transforms(&mut self) -> Result<(), JsValue> {
        let count = self.backend_scene().instances.len();
        match &mut self.backend {
            Backend::WebGpu { gpu, .. } => {
                gpu.commit_single_models_in_place(count).map_err(error)?;
            }
            #[cfg(feature = "webgl")]
            Backend::WebGl2(gpu) => {
                gpu.commit_single_models_in_place(count).map_err(error)?;
            }
        }
        self.transforms_cached = false;
        if self.bvh.is_some() {
            self.bvh_tlas_dirty = true;
        }
        Ok(())
    }
    /// Return a zero-copy `Float32Array` view (`count * 9` floats:
    /// `[tx, ty, tz, rx, ry, rz, sx, sy, sz]` per instance, XYZ Euler radians)
    /// backed directly by WASM linear memory for single-batch instanced scenes.
    /// Write TRS values in place, then call `commitTrs()` to compose 4x4 matrices
    /// and world bounds in Rust WASM SIMD128 with zero buffer copy.
    #[wasm_bindgen(js_name=trsBuffer)]
    pub fn trs_buffer(&mut self) -> Option<js_sys::Float32Array> {
        let count = self.backend_scene().instances.len();
        if count == 0 {
            return None;
        }
        let staging = match &mut self.backend {
            Backend::WebGpu { gpu, .. } => gpu.single_trs_staging_mut(count)?,
            #[cfg(feature = "webgl")]
            Backend::WebGl2(gpu) => gpu.single_trs_staging_mut(count)?,
        };
        let byte_offset = u32::try_from(staging.as_ptr() as usize).ok()?;
        let length = u32::try_from(staging.len()).ok()?;
        let mem: js_sys::WebAssembly::Memory = wasm_bindgen::memory().dyn_into().ok()?;
        Some(js_sys::Float32Array::new_with_byte_offset_and_length(
            &mem.buffer(),
            byte_offset,
            length,
        ))
    }
    /// Atomically validate and compose TRS transforms written into `trsBuffer()`
    /// into 4x4 instance matrices using Rust WASM SIMD128.
    ///
    /// # Errors
    /// Rejects non-finite or zero/singular scales without mutating the scene.
    #[wasm_bindgen(js_name=commitTrs)]
    pub fn commit_trs(&mut self) -> Result<(), JsValue> {
        let count = self.backend_scene().instances.len();
        match &mut self.backend {
            Backend::WebGpu { gpu, .. } => {
                gpu.commit_single_trs_in_place(count).map_err(error)?;
            }
            #[cfg(feature = "webgl")]
            Backend::WebGl2(gpu) => {
                gpu.commit_single_trs_in_place(count).map_err(error)?;
            }
        }
        self.transforms_cached = false;
        if self.bvh.is_some() {
            self.bvh_tlas_dirty = true;
        }
        Ok(())
    }
    #[wasm_bindgen(js_name=moveActor)]
    pub fn move_actor(&mut self, id: usize, root: &js_sys::Float32Array) -> Result<(), JsValue> {
        let root = matrix_js(root)?;
        match &mut self.backend {
            Backend::WebGpu { gpu, .. } => gpu.move_actor(id, root).map_err(error)?,
            #[cfg(feature = "webgl")]
            Backend::WebGl2(gpu) => gpu.move_actor(id, root).map_err(error)?,
        }
        self.transforms_cached = false;
        if self.bvh.is_some() {
            self.bvh_tlas_dirty = true;
        }
        Ok(())
    }
    #[wasm_bindgen(js_name=setMorphWeights)]
    pub fn set_morph_weights(
        &mut self,
        actor: u32,
        weights: &js_sys::Float32Array,
    ) -> Result<(), JsValue> {
        let data = copy_f32(&mut self.scratch_f32, weights);
        match &mut self.backend {
            Backend::WebGpu { gpu, .. } => {
                gpu.set_morph_weights(actor as usize, data).map_err(error)?;
            }
            #[cfg(feature = "webgl")]
            Backend::WebGl2(gpu) => {
                gpu.set_morph_weights(actor as usize, data).map_err(error)?;
            }
        }
        self.bvh = None;
        self.bvh_tlas_dirty = false;
        Ok(())
    }
    /// Upload resident GPU morph target position (and optional normal) deltas for `geom_index`.
    #[allow(clippy::needless_pass_by_value)]
    #[wasm_bindgen(js_name=setMorphTargets)]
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
        match &mut self.backend {
            Backend::WebGpu { gpu, .. } => gpu
                .set_morph_targets(geom_index as usize, data)
                .map_err(error)?,
            #[cfg(feature = "webgl")]
            Backend::WebGl2(gpu) => gpu
                .set_morph_targets(geom_index as usize, data)
                .map_err(error)?,
        }
        self.bvh = None;
        self.bvh_tlas_dirty = false;
        Ok(())
    }
    pub fn showcase(&mut self) -> Result<(), JsValue> {
        let (scene, animation) = showcase_with_motion();
        match &mut self.backend {
            Backend::WebGpu { gpu, .. } => {
                gpu.load(scene).map_err(error)?;
                gpu.animation(animation);
            }
            #[cfg(feature = "webgl")]
            Backend::WebGl2(gpu) => {
                gpu.load(scene).map_err(error)?;
                gpu.animation(animation);
            }
        }
        self.showcase_pending = false;
        self.transforms_cached = false;
        self.bvh = None;
        self.bvh_tlas_dirty = false;
        self.clear_particles();
        self.clear_line_batches();
        self.clear_sprite_batches();
        self.physics = None;
        Ok(())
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
        self.load_scene(scene).map_err(error)?;
        if matrices.len() <= TRANSFORM_CACHE_MAX_FLOATS {
            self.prev_transforms.clear();
            self.prev_transforms.extend_from_slice(matrices);
            self.transforms_cached = true;
        }
        Ok(())
    }
    #[wasm_bindgen(js_name=setTransforms)]
    pub fn set_transforms(&mut self, matrices: &js_sys::Float32Array) -> Result<(), JsValue> {
        let len = matrices.length() as usize;
        if len > TRANSFORM_CACHE_MAX_FLOATS && len.is_multiple_of(16) {
            let count = len / 16;
            if try_set_transforms_in_place(&mut self.backend, matrices, count)? {
                self.transforms_cached = false;
                if self.bvh.is_some() {
                    self.bvh_tlas_dirty = true;
                }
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
        match &mut self.backend {
            Backend::WebGpu { gpu, .. } => gpu.set_transforms(data).map_err(error)?,
            #[cfg(feature = "webgl")]
            Backend::WebGl2(gpu) => gpu.set_transforms(data).map_err(error)?,
        }
        if self.scratch_f32.len() <= TRANSFORM_CACHE_MAX_FLOATS {
            std::mem::swap(&mut self.scratch_f32, &mut self.prev_transforms);
            self.transforms_cached = true;
        } else {
            self.transforms_cached = false;
        }
        if self.bvh.is_some() {
            self.bvh_tlas_dirty = true;
        }
        Ok(())
    }
    /// Update a subrange of vertices on one geometry in O(1) (for streaming 120 Hz cloth/ribbons)
    /// without reallocating buffers or invalidating GPU skins.
    ///
    /// Set the high bit of `vertex_offset` (`vertex_offset | 0x8000_0000`) to stream compact
    /// 6-float `[px, py, pz, nx, ny, nz]` updates (preserving UVs and vertex colors).
    #[wasm_bindgen(js_name=updateGeometryVertices)]
    pub fn update_geometry_vertices(
        &mut self,
        geom_id: u32,
        vertices: &js_sys::Float32Array,
        vertex_offset: u32,
    ) -> Result<(), JsValue> {
        let data = copy_f32(&mut self.scratch_f32, vertices);
        let compact = (vertex_offset & 0x8000_0000) != 0;
        let offset = (vertex_offset & 0x7fff_ffff) as usize;
        match &mut self.backend {
            Backend::WebGpu { gpu, .. } => {
                if compact {
                    gpu.update_geometry_pos_normal(geom_id as usize, data, offset)
                        .map_err(error)?;
                } else {
                    gpu.update_geometry_vertices(geom_id as usize, data, offset)
                        .map_err(error)?;
                }
            }
            #[cfg(feature = "webgl")]
            Backend::WebGl2(gpu) => {
                if compact {
                    gpu.update_geometry_pos_normal(geom_id as usize, data, offset)
                        .map_err(error)?;
                } else {
                    gpu.update_geometry_vertices(geom_id as usize, data, offset)
                        .map_err(error)?;
                }
            }
        }
        self.bvh = None;
        self.bvh_tlas_dirty = false;
        Ok(())
    }
    /// Sub-upload a contiguous slice of `u32` triangle indices into `geom_id` starting at `index_offset`
    /// without JSON serialization (for dynamic frustum-culled arena index streaming like `CityIndex`).
    #[wasm_bindgen(js_name=updateGeometryIndices)]
    pub fn update_geometry_indices(
        &mut self,
        geom_id: u32,
        indices: &js_sys::Uint32Array,
        index_offset: u32,
    ) -> Result<(), JsValue> {
        let mut buf = vec![0_u32; indices.length() as usize];
        indices.copy_to(&mut buf);
        match &mut self.backend {
            Backend::WebGpu { gpu, .. } => gpu
                .update_geometry_indices(geom_id as usize, index_offset as usize, &buf)
                .map_err(error)?,
            #[cfg(feature = "webgl")]
            Backend::WebGl2(gpu) => gpu
                .update_geometry_indices(geom_id as usize, index_offset as usize, &buf)
                .map_err(error)?,
        }
        self.bvh = None;
        self.bvh_tlas_dirty = false;
        Ok(())
    }
    #[wasm_bindgen(js_name=addGeometry)]
    pub fn add_geometry(
        &mut self,
        vertices: &js_sys::Float32Array,
        indices: &js_sys::Uint32Array,
    ) -> Result<u32, JsValue> {
        let mut vbuf = vec![0_f32; vertices.length() as usize];
        vertices.copy_to(&mut vbuf);
        let mut ibuf = vec![0_u32; indices.length() as usize];
        indices.copy_to(&mut ibuf);
        let geom_id = match &mut self.backend {
            Backend::WebGpu { gpu, .. } => gpu.add_geometry_raw(&vbuf, &ibuf).map_err(error)?,
            #[cfg(feature = "webgl")]
            Backend::WebGl2(gpu) => gpu.add_geometry_raw(&vbuf, &ibuf).map_err(error)?,
        };
        self.bvh = None;
        self.bvh_tlas_dirty = false;
        u32::try_from(geom_id).map_err(|_| JsValue::from_str("geometry id overflow"))
    }
    /// Apply a batch of O(1) live scene mutations (`add_geometry`, `add_material`, `add_instance`,
    /// `remove_instance`, `set_instance_material`, `set_instance_visible`, `set_instance_state`,
    /// `set_instance_range_visible`) and return JSON `MutationReceipt`.
    #[wasm_bindgen(js_name=mutateScene)]
    pub fn mutate_scene(&mut self, ops_json: &str) -> Result<String, JsValue> {
        let ops: Vec<SceneMutation> = serde_json::from_str(ops_json).map_err(error)?;
        let receipt = match &mut self.backend {
            Backend::WebGpu { gpu, .. } => gpu.mutate_scene(ops).map_err(error)?,
            #[cfg(feature = "webgl")]
            Backend::WebGl2(gpu) => gpu.mutate_scene(ops).map_err(error)?,
        };
        self.bvh = None;
        self.bvh_tlas_dirty = false;
        serde_json::to_string(&receipt).map_err(error)
    }
    /// Attach a runtime GPU-skinned mesh onto an existing actor's live skeleton (`actor_id: Some(..)`)
    /// or allocate a standalone GPU skin palette (`actor_id: None`, driven via `setSkinMatrices`).
    #[wasm_bindgen(js_name=attachSkinnedMesh)]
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
        let receipt = match &mut self.backend {
            Backend::WebGpu { gpu, .. } => gpu
                .attach_skinned_mesh(spec, &v, &idx, &j, &w)
                .map_err(error)?,
            #[cfg(feature = "webgl")]
            Backend::WebGl2(gpu) => gpu
                .attach_skinned_mesh(spec, &v, &idx, &j, &w)
                .map_err(error)?,
        };
        self.bvh = None;
        self.bvh_tlas_dirty = false;
        serde_json::to_string(&receipt).map_err(error)
    }
    /// Upload live column-major bone matrices (`16 * joint_count` floats) for a standalone GPU skin.
    #[wasm_bindgen(js_name=setSkinMatrices)]
    pub fn set_skin_matrices(
        &mut self,
        skin_id: u32,
        matrices: &js_sys::Float32Array,
    ) -> Result<(), JsValue> {
        let data = copy_f32(&mut self.scratch_f32, matrices);
        match &mut self.backend {
            Backend::WebGpu { gpu, .. } => {
                gpu.set_skin_matrices(skin_id as usize, data).map_err(error)
            }
            #[cfg(feature = "webgl")]
            Backend::WebGl2(gpu) => gpu.set_skin_matrices(skin_id as usize, data).map_err(error),
        }
    }
    /// Execute a composable multi-pass render-graph command or batch (`create_target`,
    /// `destroy_target`, `render_pass`, `blit_post_pass`, `execute`) and return JSON receipt.
    #[wasm_bindgen(js_name=renderGraph)]
    pub fn render_graph(&mut self, cmd_json: &str) -> Result<String, JsValue> {
        let cmd: RenderGraphCommand = serde_json::from_str(cmd_json).map_err(error)?;
        let needs_screen = render_graph_touches_screen(&cmd);
        let receipt = match &mut self.backend {
            Backend::WebGpu {
                gpu,
                surface,
                config,
            } => {
                if needs_screen {
                    let mut frame_opt = None;
                    for _ in 0..2 {
                        match surface.get_current_texture() {
                            Current::Success(frame) | Current::Suboptimal(frame) => {
                                frame_opt = Some(frame);
                                break;
                            }
                            Current::Occluded | Current::Timeout => {
                                return serde_json::to_string(&crate::RenderGraphReceipt::default())
                                    .map_err(error);
                            }
                            Current::Outdated => surface.configure(gpu.device(), config),
                            Current::Validation | Current::Lost => {
                                return Err(error("Canvas lost. Recreate the viewer."));
                            }
                        }
                    }
                    let frame = frame_opt.ok_or_else(|| error("Canvas resize failed"))?;
                    let view = frame
                        .texture
                        .create_view(&wgpu::TextureViewDescriptor::default());
                    let r = gpu.execute_render_graph(cmd, Some(&view)).map_err(error)?;
                    gpu.queue().present(frame);
                    r
                } else {
                    gpu.execute_render_graph(cmd, None).map_err(error)?
                }
            }
            #[cfg(feature = "webgl")]
            Backend::WebGl2(gpu) => gpu.execute_render_graph(cmd).map_err(error)?,
        };
        serde_json::to_string(&receipt).map_err(error)
    }
    /// Decode a Khronos KTX2 buffer (`BC1`/`BC3`/`BC7`/`ETC2`/`ASTC`/`UASTC`/`RGBA8`) and upload it
    /// directly as a GPU-compressed texture (falling back to RGBA8 if unsupported), returning its ID.
    #[wasm_bindgen(js_name=uploadKtx2)]
    pub fn upload_ktx2(&mut self, bytes: &[u8]) -> Result<u32, JsValue> {
        let id = match &mut self.backend {
            Backend::WebGpu { gpu, .. } => gpu.upload_ktx2(bytes).map_err(error)?,
            #[cfg(feature = "webgl")]
            Backend::WebGl2(gpu) => gpu.upload_ktx2(bytes).map_err(error)?,
        };
        u32::try_from(id).map_err(error)
    }
    /// Step VRM `VRMC_springBone` secondary-motion physics on `actor_id` by `dt` seconds.
    #[wasm_bindgen(js_name=stepSpringBones)]
    pub fn step_spring_bones(&mut self, actor_id: u32, dt: f32) -> Result<bool, JsValue> {
        match &mut self.backend {
            Backend::WebGpu { gpu, .. } => {
                gpu.step_spring_bones(actor_id as usize, dt).map_err(error)
            }
            #[cfg(feature = "webgl")]
            Backend::WebGl2(gpu) => gpu.step_spring_bones(actor_id as usize, dt).map_err(error),
        }
    }
    #[wasm_bindgen(js_name=setVertices)]
    pub fn set_vertices(&mut self, vertices: &js_sys::Float32Array) -> Result<(), JsValue> {
        let data = copy_f32(&mut self.scratch_f32, vertices);
        match &mut self.backend {
            Backend::WebGpu { gpu, .. } => gpu.set_vertices(data).map_err(error)?,
            #[cfg(feature = "webgl")]
            Backend::WebGl2(gpu) => gpu.set_vertices(data).map_err(error)?,
        }
        self.bvh = None;
        self.bvh_tlas_dirty = false;
        Ok(())
    }
    #[wasm_bindgen(js_name=setMaterial)]
    pub fn set_material(&mut self, index: usize, json: &str) -> Result<(), JsValue> {
        let material = serde_json::from_str(json).map_err(error)?;
        match &mut self.backend {
            Backend::WebGpu { gpu, .. } => gpu.set_material(index, material).map_err(error),
            #[cfg(feature = "webgl")]
            Backend::WebGl2(gpu) => gpu.set_material(index, material).map_err(error),
        }
    }
    /// Update environment lighting, fog, sky, IBL, bloom, and tonemapping with zero shader recompile.
    #[wasm_bindgen(js_name=setEnvironment)]
    pub fn set_environment(&mut self, json: &str) -> Result<(), JsValue> {
        let env: EnvironmentConfig = serde_json::from_str(json).map_err(error)?;
        match &mut self.backend {
            Backend::WebGpu { gpu, .. } => gpu.set_environment(env).map_err(error),
            #[cfg(feature = "webgl")]
            Backend::WebGl2(gpu) => gpu.set_environment(env).map_err(error),
        }
    }
    /// Update positions of active scene lights directly from a flat `Float32Array` (`[x,y,z,...]`).
    ///
    /// # Errors
    /// Rejects non-multiple-of-3 lengths, out-of-range light counts, or non-finite coordinates.
    #[wasm_bindgen(js_name=setLightPositions)]
    pub fn set_light_positions(&mut self, positions: &js_sys::Float32Array) -> Result<(), JsValue> {
        match &mut self.backend {
            Backend::WebGpu { gpu, .. } => {
                let mut buf = vec![0.0_f32; positions.length() as usize];
                positions.copy_to(&mut buf);
                gpu.set_light_positions(&buf).map_err(error)
            }
            #[cfg(feature = "webgl")]
            Backend::WebGl2(gpu) => gpu.set_light_positions_f32(positions).map_err(error),
        }
    }
    /// Patch physical `PBR-Next` and stylized fields on a material.
    ///
    /// # Errors
    /// Rejects invalid JSON, unknown fields, out-of-range material indices, or invalid parameters.
    #[wasm_bindgen(js_name=setMaterialPhysical)]
    pub fn set_material_physical(&mut self, index: u32, json: &str) -> Result<(), JsValue> {
        let patch: PhysicalPatch = serde_json::from_str(json).map_err(error)?;
        let idx = index as usize;
        let mut updated = self
            .backend_scene()
            .materials
            .get(idx)
            .cloned()
            .ok_or_else(|| error("material out of range"))?;
        apply_physical_patch(&mut updated, &patch)?;
        match &mut self.backend {
            Backend::WebGpu { gpu, .. } => gpu.set_material(idx, updated).map_err(error),
            #[cfg(feature = "webgl")]
            Backend::WebGl2(gpu) => gpu.set_material(idx, updated).map_err(error),
        }
    }
    /// Compile and mount a `KSL` material shader graph (JSON or preset name) into `slot` (`0..16`).
    #[wasm_bindgen(js_name=setCustomShader)]
    pub fn set_custom_shader(&mut self, slot: u32, ksl_json: &str) -> Result<(), JsValue> {
        if slot >= MAX_CUSTOM_SHADERS {
            return Err(error("custom shader slot out of range"));
        }
        let graph = parse_ksl_graph(ksl_json)?;
        let compiled = graph.compile_material().map_err(error)?;
        match &mut self.backend {
            Backend::WebGpu { gpu, .. } => gpu
                .set_custom_shader(slot as usize, compiled)
                .map_err(error),
            #[cfg(feature = "webgl")]
            Backend::WebGl2(gpu) => gpu
                .set_custom_shader(slot as usize, compiled)
                .map_err(error),
        }
    }
    /// Remove any compiled `KSL` custom material shader bound to `slot`.
    #[wasm_bindgen(js_name=clearCustomShader)]
    pub fn clear_custom_shader(&mut self, slot: u32) {
        match &mut self.backend {
            Backend::WebGpu { gpu, .. } => gpu.clear_custom_shader(slot as usize),
            #[cfg(feature = "webgl")]
            Backend::WebGl2(gpu) => gpu.clear_custom_shader(slot as usize),
        }
    }
    /// Compile and mount an unrestricted raw GLSL/WGSL shader descriptor into `slot` (`0..128`).
    #[wasm_bindgen(js_name=setRawShader)]
    pub fn set_raw_shader(&mut self, slot: u32, desc_json: &str) -> Result<(), JsValue> {
        let idx = slot as usize;
        if idx >= MAX_RAW_SHADERS {
            return Err(error("raw shader slot out of range"));
        }
        let desc: RawShaderDesc = serde_json::from_str(desc_json).map_err(error)?;
        match &mut self.backend {
            Backend::WebGpu { gpu, .. } => gpu.set_raw_shader(idx, desc).map_err(error),
            #[cfg(feature = "webgl")]
            Backend::WebGl2(gpu) => gpu.set_raw_shader(idx, desc).map_err(error),
        }
    }
    /// Update named uniforms on a mounted raw shader slot without recompiling.
    #[wasm_bindgen(js_name=setRawShaderUniforms)]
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
        match &mut self.backend {
            Backend::WebGpu { gpu, .. } => {
                gpu.set_raw_shader_uniforms(idx, uniforms).map_err(error)
            }
            #[cfg(feature = "webgl")]
            Backend::WebGl2(gpu) => gpu.set_raw_shader_uniforms(idx, uniforms).map_err(error),
        }
    }
    /// Remove any mounted raw shader in `slot`.
    #[wasm_bindgen(js_name=clearRawShader)]
    pub fn clear_raw_shader(&mut self, slot: u32) {
        let idx = slot as usize;
        if idx < MAX_RAW_SHADERS {
            match &mut self.backend {
                Backend::WebGpu { gpu, .. } => gpu.clear_raw_shader(idx),
                #[cfg(feature = "webgl")]
                Backend::WebGl2(gpu) => gpu.clear_raw_shader(idx),
            }
        }
    }
    /// Free GPU and CPU storage for a geometry (`kind == 0`) or 2D texture (`kind == 1`).
    #[wasm_bindgen(js_name=releaseResource)]
    pub fn release_resource(&mut self, kind: u32, id: u32) {
        #[cfg(feature = "webgl")]
        if let Backend::WebGl2(gpu) = &mut self.backend {
            gpu.release_resource(kind, id as usize);
        }
        #[cfg(not(feature = "webgl"))]
        let _ = (kind, id);
    }
    /// Zero-copy binary RGBA8 (`is_float == false`) or RGBA32F (`is_float == true`) readback from
    /// a user render target (`target_id >= 0`) or FBO 0 (`target_id < 0`), with automatic MSAA resolve.
    /// # Errors
    /// Rejects invalid targets, out-of-bounds rectangles, or unsupported backends.
    #[allow(clippy::too_many_arguments)]
    #[wasm_bindgen(js_name=readTargetPixels)]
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
        match &mut self.backend {
            #[cfg(feature = "webgl")]
            Backend::WebGl2(gpu) => gpu
                .read_target_pixels_direct(
                    usize::try_from(target_id).ok(),
                    attachment as usize,
                    [x, y, width, height],
                    is_float,
                    dst,
                )
                .map_err(error),
            Backend::WebGpu { .. } => Err(error("binary target pixel readback requires WebGL2")),
        }
    }
    /// Initiate async/parallel shader prewarming (`KHR_parallel_shader_compile` on WebGL 2).
    #[wasm_bindgen(js_name=prewarmShaders)]
    pub fn prewarm_shaders(&mut self) -> Result<u32, JsValue> {
        match &mut self.backend {
            Backend::WebGpu { gpu, .. } => gpu.prewarm_shaders().map_err(error),
            #[cfg(feature = "webgl")]
            Backend::WebGl2(gpu) => gpu.prewarm_shaders().map_err(error),
        }
    }
    /// Return the number of shader programs still compiling asynchronously (`0` when ready).
    #[wasm_bindgen(js_name=pendingShaderCompiles)]
    pub fn pending_shader_compiles(&mut self) -> u32 {
        match &mut self.backend {
            Backend::WebGpu { gpu, .. } => gpu.pending_shader_compiles(),
            #[cfg(feature = "webgl")]
            Backend::WebGl2(gpu) => gpu.pending_shader_compiles(),
        }
    }
    /// Upload a volumetric `Data3DTexture` (`rgba8_unorm`, `rgba16_float`, or `rg32_float`)
    /// with optional JSON sampler (`{ wrap_u, wrap_v, wrap_w, filter }`) and return its index.
    #[allow(clippy::needless_pass_by_value)]
    #[wasm_bindgen(js_name=uploadTexture3D)]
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
            other => return Err(error(format!("unsupported 3D texture format '{other}'"))),
        };
        let mut tex = Texture3D::new(width, height, depth, fmt, data.to_vec());
        if let Some(s) = sampler_json.as_deref()
            && !s.trim().is_empty()
        {
            let v = crate::mini_json::parse(s).map_err(error)?;
            if let Some(x) = v.get("wrap_u").filter(|x| !x.is_null()) {
                tex.wrap_u = crate::core_json::parse_sampler_wrap(x).map_err(error)?;
            }
            if let Some(x) = v.get("wrap_v").filter(|x| !x.is_null()) {
                tex.wrap_v = crate::core_json::parse_sampler_wrap(x).map_err(error)?;
            }
            if let Some(x) = v.get("wrap_w").filter(|x| !x.is_null()) {
                tex.wrap_w = crate::core_json::parse_sampler_wrap(x).map_err(error)?;
            }
            if let Some(x) = v.get("filter").filter(|x| !x.is_null()) {
                tex.filter = crate::core_json::parse_sampler_filter(x).map_err(error)?;
            }
        }
        let idx = match &mut self.backend {
            Backend::WebGpu { gpu, .. } => gpu.push_texture_3d(tex).map_err(error)?,
            #[cfg(feature = "webgl")]
            Backend::WebGl2(gpu) => gpu.push_texture_3d(tex).map_err(error)?,
        };
        u32::try_from(idx).map_err(error)
    }
    /// Attach or update a custom per-vertex `vec4` attribute stream (`slot` in `0..3`, locations `13..15`).
    #[wasm_bindgen(js_name=setGeometryCustomAttr)]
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
        match &mut self.backend {
            Backend::WebGpu { gpu, .. } => gpu
                .set_geometry_custom_attr(geom_idx as usize, s, attr)
                .map_err(error),
            #[cfg(feature = "webgl")]
            Backend::WebGl2(gpu) => gpu
                .set_geometry_custom_attr(geom_idx as usize, s, attr)
                .map_err(error),
        }
    }
    /// Update per-instance visibility, layer mask, and render order in O(1) via JSON.
    #[wasm_bindgen(js_name=setInstanceState)]
    pub fn set_instance_state(&mut self, index: u32, state_json: &str) -> Result<(), JsValue> {
        let state: InstanceState = serde_json::from_str(state_json).map_err(error)?;
        match &mut self.backend {
            Backend::WebGpu { gpu, .. } => {
                gpu.set_instance_state(index as usize, state).map_err(error)
            }
            #[cfg(feature = "webgl")]
            Backend::WebGl2(gpu) => gpu.set_instance_state(index as usize, state).map_err(error),
        }
    }
    /// Patch any material pipeline/shader/MToon fields in place without reloading the scene.
    #[wasm_bindgen(js_name=setMaterialState)]
    pub fn set_material_state(&mut self, index: u32, patch_json: &str) -> Result<(), JsValue> {
        let idx = index as usize;
        let current = backend_scene_ref(&self.backend)
            .materials
            .get(idx)
            .cloned()
            .ok_or_else(|| error("material index out of range"))?;
        let mut base = serde_json::to_value(&current).map_err(error)?;
        let patch: serde_json::Value = serde_json::from_str(patch_json).map_err(error)?;
        let (Some(base_obj), Some(patch_obj)) = (base.as_object_mut(), patch.as_object()) else {
            return Err(error("material patch must be a JSON object"));
        };
        for (k, v) in patch_obj {
            base_obj.insert(k.clone(), v.clone());
        }
        let updated: Material = serde_json::from_value(base).map_err(error)?;
        match &mut self.backend {
            Backend::WebGpu { gpu, .. } => gpu.update_material_state(idx, updated).map_err(error),
            #[cfg(feature = "webgl")]
            Backend::WebGl2(gpu) => gpu.update_material_state(idx, updated).map_err(error),
        }
    }
    /// Set the active 32-bit render layer bitmask (e.g. `1 << 11` for `CHAR_LAYER`).
    #[wasm_bindgen(js_name=setActiveLayerMask)]
    pub fn set_active_layer_mask(&mut self, mask: u32) -> Result<(), JsValue> {
        let mut env = backend_scene_ref(&self.backend).environment.clone();
        env.active_layer_mask = mask;
        match &mut self.backend {
            Backend::WebGpu { gpu, .. } => gpu.set_environment(env).map_err(error),
            #[cfg(feature = "webgl")]
            Backend::WebGl2(gpu) => gpu.set_environment(env).map_err(error),
        }
    }
    /// Set or clear a scene-wide override material index.
    #[wasm_bindgen(js_name=setOverrideMaterial)]
    pub fn set_override_material(&mut self, mat_idx: Option<u32>) -> Result<(), JsValue> {
        let mut env = backend_scene_ref(&self.backend).environment.clone();
        env.override_material = mat_idx.map(|i| i as usize);
        match &mut self.backend {
            Backend::WebGpu { gpu, .. } => gpu.set_environment(env).map_err(error),
            #[cfg(feature = "webgl")]
            Backend::WebGl2(gpu) => gpu.set_environment(env).map_err(error),
        }
    }
    /// Configure shadow update cadence (`auto_update`, `needs_update`) and optional texel-snapped `bounds`.
    #[wasm_bindgen(js_name=setShadowConfig)]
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
        let mut env = backend_scene_ref(&self.backend).environment.clone();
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
        match &mut self.backend {
            Backend::WebGpu { gpu, .. } => gpu.set_environment(env).map_err(error),
            #[cfg(feature = "webgl")]
            Backend::WebGl2(gpu) => gpu.set_environment(env).map_err(error),
        }
    }
    /// Compile and mount a custom `KSL` post-process shader (or clear when `null`/empty).
    #[allow(clippy::needless_pass_by_value)]
    #[wasm_bindgen(js_name=setPostShader)]
    pub fn set_post_shader(&mut self, ksl_json: Option<String>) -> Result<(), JsValue> {
        let compiled = match ksl_json.as_deref().map(str::trim) {
            None | Some("") => None,
            Some(s) => Some(parse_ksl_graph(s)?.compile_post().map_err(error)?),
        };
        match &mut self.backend {
            Backend::WebGpu { gpu, .. } => gpu.set_post_shader(compiled).map_err(error),
            #[cfg(feature = "webgl")]
            Backend::WebGl2(gpu) => gpu.set_post_shader(compiled).map_err(error),
        }
    }
    /// Load a `.splat` or Inria 3DGS `.ply` cloud onto the GPU and return JSON `SplatInfo`.
    #[wasm_bindgen(js_name=loadSplats)]
    pub fn load_splats(&mut self, bytes: &[u8], format: &str) -> Result<String, JsValue> {
        let fmt = format.trim().trim_start_matches('.').to_ascii_lowercase();
        let cloud = match fmt.as_str() {
            "ply" => SplatCloud::from_ply_bytes(bytes).map_err(error)?,
            "splat" => SplatCloud::from_splat_bytes(bytes).map_err(error)?,
            "auto" | "" => {
                if bytes.starts_with(b"ply\n") || bytes.starts_with(b"ply\r\n") {
                    SplatCloud::from_ply_bytes(bytes).map_err(error)?
                } else {
                    SplatCloud::from_splat_bytes(bytes).map_err(error)?
                }
            }
            other => return Err(error(format!("unsupported splat format '{other}'"))),
        };
        self.mount_splat_cloud(cloud)
    }
    /// Generate a deterministic procedural 3D Gaussian Splat cloud, mount it, and return JSON `SplatInfo`.
    #[wasm_bindgen(js_name=generateSplats)]
    pub fn generate_splats(&mut self, count: u32, seed: u32) -> Result<String, JsValue> {
        let n = count as usize;
        if n > MAX_SPLATS {
            return Err(error("splat count exceeds maximum"));
        }
        let cloud = SplatCloud::generate_procedural(n, u64::from(seed));
        self.mount_splat_cloud(cloud)
    }
    /// Mount explicit raw 3D Gaussian Splat arrays onto the GPU and return JSON `SplatInfo`.
    #[wasm_bindgen(js_name=setRawSplats)]
    pub fn set_raw_splats(
        &mut self,
        positions: &js_sys::Float32Array,
        scales: &js_sys::Float32Array,
        rotations: &js_sys::Float32Array,
        colors: &js_sys::Float32Array,
        opacities: &js_sys::Float32Array,
    ) -> Result<String, JsValue> {
        let pos = copy_vec3_js(positions)?;
        let scl = copy_vec3_js(scales)?;
        let rot = copy_vec4_js(rotations)?;
        let col = copy_vec3_js(colors)?;
        let mut opa = vec![0.0_f32; opacities.length() as usize];
        if !opa.is_empty() {
            opacities.copy_to(&mut opa);
        }
        let cloud = SplatCloud::from_raw(&pos, &scl, &rot, &col, &opa).map_err(error)?;
        self.mount_splat_cloud(cloud)
    }
    /// Remove any mounted 3D Gaussian Splat cloud.
    #[wasm_bindgen(js_name=clearSplats)]
    pub fn clear_splats(&mut self) {
        match &mut self.backend {
            Backend::WebGpu { gpu, .. } => gpu.clear_splats(),
            #[cfg(feature = "webgl")]
            Backend::WebGl2(gpu) => gpu.clear_splats(),
        }
    }
    /// Render the scene off-screen from a 19-float `cameraView` buffer into live texture `tex_id`.
    #[wasm_bindgen(js_name=renderToTexture)]
    pub fn render_to_texture(
        &mut self,
        tex_id: u32,
        camera_f32: &js_sys::Float32Array,
        width: u32,
        height: u32,
    ) -> Result<(), JsValue> {
        if camera_f32.length() != 19 {
            return Err(error("expected 19 view floats [vp16, eye3]"));
        }
        let mut arr = [0.0_f32; 19];
        camera_f32.copy_to(&mut arr);
        let view = View::new(
            glam::Mat4::from_cols_slice(&arr[..16]),
            glam::Vec3::from_slice(&arr[16..]),
        )
        .map_err(error)?;
        self.ensure_showcase()?;
        match &mut self.backend {
            Backend::WebGpu { gpu, .. } => gpu
                .render_to_texture(tex_id as usize, &view, width, height)
                .map_err(error),
            #[cfg(feature = "webgl")]
            Backend::WebGl2(gpu) => gpu
                .render_to_texture(tex_id as usize, &view, width, height)
                .map_err(error),
        }
    }
    /// Capture a live 6-face reflection probe at `(x, y, z)`, mount PMREM+SH9 IBL, and return its texture ID.
    #[wasm_bindgen(js_name=captureReflectionProbe)]
    pub fn capture_reflection_probe(
        &mut self,
        x: f32,
        y: f32,
        z: f32,
        resolution: u32,
    ) -> Result<u32, JsValue> {
        if !x.is_finite() || !y.is_finite() || !z.is_finite() {
            return Err(error("non-finite reflection probe center"));
        }
        self.ensure_showcase()?;
        let center = glam::Vec3::new(x, y, z);
        let tex_id = match &mut self.backend {
            Backend::WebGpu { gpu, .. } => gpu
                .capture_reflection_probe(center, resolution)
                .map_err(error)?,
            #[cfg(feature = "webgl")]
            Backend::WebGl2(gpu) => gpu
                .capture_reflection_probe(center, resolution)
                .map_err(error)?,
        };
        u32::try_from(tex_id).map_err(error)
    }
    /// Load `.obj`/`.stl`/`.ply`/`.glb` mesh into the resident scene, or `.exr`/`.hdr` into live PMREM+SH9 IBL.
    #[allow(clippy::needless_pass_by_value)]
    #[wasm_bindgen(js_name=loadAsset)]
    pub fn load_asset(
        &mut self,
        bytes: &[u8],
        format: &str,
        aux_bytes: Option<js_sys::Uint8Array>,
    ) -> Result<String, JsValue> {
        let mut fmt = format.trim().trim_start_matches('.').to_ascii_lowercase();
        if (fmt.is_empty() || fmt == "auto") && bytes.starts_with(&[0x76, 0x2f, 0x31, 0x01]) {
            fmt = String::from("exr");
        }
        match fmt.as_str() {
            "exr" => {
                let img = decode_exr_hdr(bytes).map_err(error)?;
                let tex_id = self.mount_hdr_image(&img, None, None)?;
                Ok(serde_json::json!({
                    "kind": "exr",
                    "texture_id": tex_id,
                    "width": img.width,
                    "height": img.height,
                })
                .to_string())
            }
            "hdr" | "rgbe" => {
                let img = decode_rgbe_hdr(bytes).map_err(error)?;
                let tex_id = self.mount_hdr_image(&img, None, None)?;
                Ok(serde_json::json!({
                    "kind": "hdr",
                    "texture_id": tex_id,
                    "width": img.width,
                    "height": img.height,
                })
                .to_string())
            }
            "obj" | "stl" | "ply" | "glb" => {
                let scene = if fmt == "glb" {
                    from_glb(bytes).map_err(error)?
                } else if fmt == "obj" {
                    let mtl = aux_bytes.map(|a| a.to_vec());
                    crate::assets::load_obj(bytes, mtl.as_deref()).map_err(error)?
                } else {
                    crate::assets::load_asset_by_format(bytes, &fmt).map_err(error)?
                };
                let (bmin, bmax, tris) = scene_summary_bounds(&scene);
                let geoms = scene.geometries.len();
                let mats = scene.materials.len();
                let insts = scene.instances.len();
                self.load_scene(scene).map_err(error)?;
                Ok(serde_json::json!({
                    "kind": fmt,
                    "geometries": geoms,
                    "materials": mats,
                    "instances": insts,
                    "triangles": tris,
                    "bounds_min": bmin,
                    "bounds_max": bmax,
                })
                .to_string())
            }
            other => Err(error(format!("unsupported asset format '{other}'"))),
        }
    }
    /// Decode a Radiance `.hdr` (`RGBE`) buffer, pack to `RGBM`, mount on GPU, and return its texture ID.
    ///
    /// # Errors
    /// Rejects invalid `.hdr` bytes, out-of-range intensity, or non-finite rotation.
    #[wasm_bindgen(js_name=loadHdrEnvironment)]
    pub fn load_hdr_environment(
        &mut self,
        bytes: &[u8],
        intensity: Option<f32>,
        rotation: Option<f32>,
    ) -> Result<u32, JsValue> {
        let img = decode_rgbe_hdr(bytes).map_err(error)?;
        self.mount_hdr_image(&img, intensity, rotation)
    }
    /// Generate and mount the built-in `128x64` studio `HDR` `RGBM` environment and return its texture ID.
    ///
    /// # Errors
    /// Rejects out-of-range intensity or non-finite rotation.
    #[wasm_bindgen(js_name=setStudioHdr)]
    pub fn set_studio_hdr(
        &mut self,
        intensity: Option<f32>,
        rotation: Option<f32>,
    ) -> Result<u32, JsValue> {
        let img = generate_studio_hdr(128, 64);
        self.mount_hdr_image(&img, intensity, rotation)
    }
    /// Append a live `RGBA8` texture (with optional JSON `TextureSampler`) and return its texture ID.
    ///
    /// # Errors
    /// Rejects invalid dimensions, mismatched `RGBA8` length, or malformed sampler JSON.
    #[allow(clippy::needless_pass_by_value)]
    #[wasm_bindgen(js_name=addTexture)]
    pub fn add_texture(
        &mut self,
        width: u32,
        height: u32,
        rgba: &[u8],
        sampler_json: Option<String>,
    ) -> Result<u32, JsValue> {
        let sampler = match sampler_json.as_deref() {
            Some(s) if !s.trim().is_empty() => {
                let mut parsed: TextureSampler = serde_json::from_str(s).map_err(error)?;
                if !s.contains("\"mipmaps\"") && !parsed.is_hdr_rgbm {
                    parsed.mipmaps = true;
                }
                parsed
            }
            _ => TextureSampler::linear_mipmapped(),
        };
        let tex = Texture {
            width,
            height,
            rgba: rgba.to_vec(),
        };
        let id = match &mut self.backend {
            Backend::WebGpu { gpu, .. } => gpu.add_texture(tex, sampler).map_err(error)?,
            #[cfg(feature = "webgl")]
            Backend::WebGl2(gpu) => gpu.add_texture(tex, sampler).map_err(error)?,
        };
        u32::try_from(id).map_err(error)
    }
    /// Update an existing GPU texture in place (fast sub-image upload when size matches).
    ///
    /// # Errors
    /// Rejects out-of-range texture IDs, invalid dimensions, or mismatched `RGBA8` lengths.
    #[wasm_bindgen(js_name=updateTexture)]
    pub fn update_texture(
        &mut self,
        tex_id: u32,
        width: u32,
        height: u32,
        rgba: &[u8],
    ) -> Result<(), JsValue> {
        let idx = tex_id as usize;
        match &mut self.backend {
            Backend::WebGpu { gpu, .. } => gpu
                .update_texture(idx, width, height, rgba.to_vec())
                .map_err(error),
            #[cfg(feature = "webgl")]
            Backend::WebGl2(gpu) => gpu
                .update_texture(idx, width, height, rgba.to_vec())
                .map_err(error),
        }
    }
    /// Upload a native GPU line-list batch (`7` floats per vertex: `[x, y, z, r, g, b, a]`).
    ///
    /// # Errors
    /// Rejects non-multiple-of-7 buffers, out-of-range slots, or oversized batches.
    #[wasm_bindgen(js_name=setLineBatch)]
    pub fn set_line_batch(
        &mut self,
        slot: u32,
        vertices: &js_sys::Float32Array,
    ) -> Result<(), JsValue> {
        let idx = slot as usize;
        match &mut self.backend {
            Backend::WebGpu { gpu, .. } => {
                let data = copy_f32(&mut self.scratch_f32, vertices);
                if !data.len().is_multiple_of(7) {
                    return Err(error("expected 7 floats per line vertex [x,y,z,r,g,b,a]"));
                }
                let verts: &[LineVertex] = bytemuck::cast_slice(data);
                let even = &verts[..(verts.len() & !1)];
                gpu.set_line_batch(idx, even).map_err(error)
            }
            #[cfg(feature = "webgl")]
            Backend::WebGl2(gpu) => gpu.set_line_batch_f32(idx, vertices).map_err(error),
        }
    }
    /// Remove all native GPU line batches.
    #[wasm_bindgen(js_name=clearLineBatches)]
    pub fn clear_line_batches(&mut self) {
        match &mut self.backend {
            Backend::WebGpu { gpu, .. } => gpu.clear_line_batches(),
            #[cfg(feature = "webgl")]
            Backend::WebGl2(gpu) => gpu.clear_line_batches(),
        }
    }
    /// Upload a native GPU billboard sprite batch (`12` floats per sprite:
    /// `[x, y, z, size, r, g, b, a, u0, v0, u1, v1]`) with optional scene `texture_id`.
    ///
    /// # Errors
    /// Rejects non-multiple-of-12 buffers, invalid slots, or out-of-range texture IDs.
    #[wasm_bindgen(js_name=setSpriteBatch)]
    pub fn set_sprite_batch(
        &mut self,
        slot: u32,
        sprites: &js_sys::Float32Array,
        texture_id: Option<u32>,
    ) -> Result<(), JsValue> {
        let idx = slot as usize;
        let tex = texture_id.map(|id| id as usize);
        match &mut self.backend {
            Backend::WebGpu { gpu, .. } => {
                let data = copy_f32(&mut self.scratch_f32, sprites);
                if !data.len().is_multiple_of(12) {
                    return Err(error(
                        "expected 12 floats per sprite [x,y,z,size,r,g,b,a,u0,v0,u1,v1]",
                    ));
                }
                let instances: &[SpriteInstance] = bytemuck::cast_slice(data);
                gpu.set_sprite_batch(idx, instances, tex).map_err(error)
            }
            #[cfg(feature = "webgl")]
            Backend::WebGl2(gpu) => gpu.set_sprite_batch_f32(idx, sprites, tex).map_err(error),
        }
    }
    /// Remove all native GPU billboard sprite batches.
    #[wasm_bindgen(js_name=clearSpriteBatches)]
    pub fn clear_sprite_batches(&mut self) {
        match &mut self.backend {
            Backend::WebGpu { gpu, .. } => gpu.clear_sprite_batches(),
            #[cfg(feature = "webgl")]
            Backend::WebGl2(gpu) => gpu.clear_sprite_batches(),
        }
    }
    /// Set up to 4 world clipping planes (`4` floats per plane `[nx, ny, nz, d]`; empty clears).
    ///
    /// # Errors
    /// Rejects non-multiple-of-4 buffers, more than 4 planes, or non-finite values.
    #[wasm_bindgen(js_name=setClipPlanes)]
    pub fn set_clip_planes(&mut self, planes: &js_sys::Float32Array) -> Result<(), JsValue> {
        let data = copy_f32(&mut self.scratch_f32, planes);
        if !data.len().is_multiple_of(4) {
            return Err(error("expected 4 floats per clip plane [nx,ny,nz,d]"));
        }
        let count = data.len() / 4;
        if count > MAX_CLIP_PLANES {
            return Err(error("at most 4 clip planes are supported"));
        }
        let mut parsed = Vec::with_capacity(count);
        for chunk in data.chunks_exact(4) {
            parsed.push([chunk[0], chunk[1], chunk[2], chunk[3]]);
        }
        let mut env = self.backend_scene().environment.clone();
        env.clip_planes = parsed;
        match &mut self.backend {
            Backend::WebGpu { gpu, .. } => gpu.set_environment(env).map_err(error),
            #[cfg(feature = "webgl")]
            Backend::WebGl2(gpu) => gpu.set_environment(env).map_err(error),
        }
    }
    /// Raycast `[ox, oy, oz, dx, dy, dz]` (or optional 7th `max_t`) via lazy cached SAH-BVH.
    /// Returns JSON `RayHit` or `"null"`.
    #[wasm_bindgen(js_name=raycast)]
    pub fn raycast(&mut self, origin_dir: &js_sys::Float32Array) -> Result<String, JsValue> {
        let len = origin_dir.length();
        if len != 6 && len != 7 {
            return Err(error(
                "expected 6 or 7 floats [ox, oy, oz, dx, dy, dz(, max_t)]",
            ));
        }
        let mut raw = [0.0_f32; 7];
        origin_dir.copy_to(&mut raw[..len as usize]);
        if !raw[..6].iter().copied().all(f32::is_finite) {
            return Err(error("non-finite ray parameters"));
        }
        let max_t = if len == 7 {
            if raw[6].is_nan() || raw[6] <= 0.0 {
                return Err(error("ray max_t must be positive"));
            }
            raw[6]
        } else {
            f32::INFINITY
        };
        self.ensure_showcase()?;
        let (scene, bvh) = self.synced_scene_and_bvh();
        let origin = glam::Vec3::new(raw[0], raw[1], raw[2]);
        let dir = glam::Vec3::new(raw[3], raw[4], raw[5]);
        match bvh.raycast(scene, origin, dir, max_t) {
            Some(hit) => serde_json::to_string(&hit).map_err(error),
            None => Ok(String::from("null")),
        }
    }
    /// Screen-space click picking using a 16-float column-major view-projection matrix
    /// (or 19-float `cameraView` buffer) and NDC coordinates in `[-1, 1]`.
    #[wasm_bindgen(js_name=pick)]
    pub fn pick(
        &mut self,
        view_proj: &js_sys::Float32Array,
        ndc_x: f32,
        ndc_y: f32,
    ) -> Result<String, JsValue> {
        let len = view_proj.length();
        if (len != 16 && len != 19) || !ndc_x.is_finite() || !ndc_y.is_finite() {
            return Err(error(
                "expected 16 or 19 view-projection floats and finite NDC",
            ));
        }
        let mut raw = [0.0_f32; 19];
        view_proj.copy_to(&mut raw[..len as usize]);
        let vp = glam::Mat4::from_cols_slice(&raw[..16]);
        if !vp.is_finite() {
            return Err(error("non-finite view-projection matrix"));
        }
        self.ensure_showcase()?;
        let (scene, bvh) = self.synced_scene_and_bvh();
        match bvh.pick_screen(scene, vp, ndc_x, ndc_y) {
            Some(hit) => serde_json::to_string(&hit).map_err(error),
            None => Ok(String::from("null")),
        }
    }
    /// Batched SAH-BVH raycast over `count * 6` floats (`[ox, oy, oz, dx, dy, dz]` per ray).
    /// Returns a `Float32Array` of `count * 8` floats (`[hit, dist, px, py, pz, nx, ny, nz]`).
    ///
    /// # Errors
    /// Rejects non-positive `max_t` or input lengths that are not multiples of 6.
    #[wasm_bindgen(js_name=raycastBatch)]
    pub fn raycast_batch(
        &mut self,
        rays: &js_sys::Float32Array,
        max_t: Option<f32>,
    ) -> Result<js_sys::Float32Array, JsValue> {
        let max_dist = max_t.unwrap_or(f32::INFINITY);
        if max_dist.is_nan() || max_dist <= 0.0 {
            return Err(error("ray max_t must be positive"));
        }
        let len = rays.length() as usize;
        if !len.is_multiple_of(6) {
            return Err(error("expected 6 floats per ray [ox, oy, oz, dx, dy, dz]"));
        }
        let count = len / 6;
        if count == 0 {
            return Ok(js_sys::Float32Array::new_with_length(0));
        }
        let out_len = count
            .checked_mul(8)
            .ok_or_else(|| error("ray batch too large"))?;
        let out_u32 = u32::try_from(out_len).map_err(error)?;
        self.ensure_showcase()?;
        if self.ray_in_scratch.len() != len {
            self.ray_in_scratch.resize(len, 0.0);
        }
        rays.copy_to(&mut self.ray_in_scratch);
        if self.ray_out_scratch.len() != out_len {
            self.ray_out_scratch.resize(out_len, 0.0);
        }
        let (scene, bvh) =
            sync_scene_and_bvh(&mut self.backend, &mut self.bvh, &mut self.bvh_tlas_dirty);
        let _hits = bvh.raycast_batch(
            scene,
            &self.ray_in_scratch,
            max_dist,
            &mut self.ray_out_scratch,
        );
        let out = js_sys::Float32Array::new_with_length(out_u32);
        out.copy_from(&self.ray_out_scratch);
        Ok(out)
    }
    /// Create a pure-Rust `SoA` GPU-instanced billboard particle emitter from
    /// `ParticleEmitterConfig` JSON (plus optional `"burst": count`) and return its slot ID.
    ///
    /// # Errors
    /// Rejects invalid JSON, out-of-range particle counts, or exceeding 256 emitter slots.
    #[wasm_bindgen(js_name=createParticles)]
    pub fn create_particles(&mut self, json: &str) -> Result<u32, JsValue> {
        let mut val: serde_json::Value = serde_json::from_str(json).map_err(error)?;
        let burst = match val.as_object_mut().and_then(|obj| obj.remove("burst")) {
            Some(b) => parse_burst(&b)?,
            None => 0,
        };
        let config: ParticleEmitterConfig = serde_json::from_value(val).map_err(error)?;
        if config.max_particles == 0 || config.max_particles > MAX_WASM_PARTICLES {
            return Err(error("particle max_particles must be in 1..=100000"));
        }
        if self.particles.len() >= 256 {
            return Err(error("too many particle emitters (max 256)"));
        }
        let additive = config.additive;
        let origin = config.origin;
        let mut system = ParticleSystem::new(config).map_err(error)?;
        if burst > 0 {
            system.burst(burst);
        }
        let mut instances = Vec::with_capacity(system.max_particles());
        system.write_instances(&mut instances);

        if self.showcase_pending {
            let env = self.backend_scene().environment.clone();
            self.load_scene_keep_particles(invisible_particle_holder_scene(origin, env))
                .map_err(error)?;
        }
        let id = self.particles.len();
        set_backend_particle_batch(&mut self.backend, id, &instances, additive)?;
        self.particles.push(ParticleSlot {
            system,
            instances,
            additive,
        });
        u32::try_from(id).map_err(error)
    }
    /// Advance all attached particle emitters by `dt` seconds and upload compact 32-byte
    /// GPU instances. Returns total active particle count across all emitters.
    ///
    /// # Errors
    /// Rejects non-finite or negative `dt`, or GPU buffer upload failures.
    #[wasm_bindgen(js_name=stepParticles)]
    pub fn step_particles(&mut self, dt: f32) -> Result<u32, JsValue> {
        if !dt.is_finite() || dt < 0.0 {
            return Err(error("invalid particle dt"));
        }
        if self.particles.is_empty() {
            return Ok(0);
        }
        let mut total_active = 0usize;
        for (slot_idx, slot) in self.particles.iter_mut().enumerate() {
            total_active += slot.system.step(dt);
            slot.system.write_instances(&mut slot.instances);
            set_backend_particle_batch(
                &mut self.backend,
                slot_idx,
                &slot.instances,
                slot.additive,
            )?;
        }
        u32::try_from(total_active).map_err(error)
    }
    /// Initialize the built-in deterministic Rust rigid-body `PhysicsWorld` from JSON
    /// (`PhysicsConfig` fields plus optional `"bodies"`, `"planes"`, `"scale_by_shape"`,
    /// `"instance_offset"`, `"instance_indices"`). Returns initial body count.
    ///
    /// # Errors
    /// Rejects invalid JSON, invalid physics parameters, or invalid collider descriptors.
    #[wasm_bindgen(js_name=createPhysics)]
    pub fn create_physics(&mut self, json: &str) -> Result<u32, JsValue> {
        let mut val: serde_json::Value = serde_json::from_str(json).map_err(error)?;
        let extras = extract_physics_extras(&mut val)?;
        let config: PhysicsConfig = serde_json::from_value(val).map_err(error)?;
        let mut world =
            PhysicsWorld::with_capacity(config, extras.bodies.len().max(16)).map_err(error)?;
        for plane in extras.planes {
            world.add_plane(plane).map_err(error)?;
        }
        for desc in extras.bodies {
            world.add_body(desc).map_err(error)?;
        }
        let count = world.len();
        self.physics = Some(PhysicsState {
            world,
            scale_by_shape: extras.scale_by_shape,
            instance_offset: extras.instance_offset,
            body_instances: extras.body_instances,
        });
        self.sync_physics_transforms()?;
        u32::try_from(count).map_err(error)
    }
    /// Append one or an array of `RigidBodyDesc` JSON entries to the active physics world.
    /// Returns the new total body count.
    ///
    /// # Errors
    /// Rejects missing physics worlds, malformed JSON, or invalid rigid-body descriptors.
    #[wasm_bindgen(js_name=addPhysicsBodies)]
    pub fn add_physics_bodies(&mut self, json: &str) -> Result<u32, JsValue> {
        let val: serde_json::Value = serde_json::from_str(json).map_err(error)?;
        let bodies: Vec<RigidBodyDesc> = if val.is_array() {
            serde_json::from_value(val).map_err(error)?
        } else {
            vec![serde_json::from_value(val).map_err(error)?]
        };
        let count = {
            let state = self
                .physics
                .as_mut()
                .ok_or_else(|| error("physics world not created; call createPhysics first"))?;
            for desc in bodies {
                state.world.add_body(desc).map_err(error)?;
            }
            state.world.len()
        };
        self.sync_physics_transforms()?;
        u32::try_from(count).map_err(error)
    }
    /// Advance the built-in rigid-body physics world by `dt` seconds and write updated
    /// 4x4 matrices directly into GPU staging inside WASM linear memory (zero JS copy).
    /// Returns JSON `PhysicsStats`.
    ///
    /// # Errors
    /// Rejects non-finite or negative `dt`, missing physics worlds, or transform commit errors.
    #[wasm_bindgen(js_name=stepPhysics)]
    pub fn step_physics(&mut self, dt: f32) -> Result<String, JsValue> {
        if !dt.is_finite() || dt < 0.0 {
            return Err(error("invalid physics dt"));
        }
        let stats = {
            let state = self
                .physics
                .as_mut()
                .ok_or_else(|| error("physics world not created; call createPhysics first"))?;
            state.world.step(dt)
        };
        self.sync_physics_transforms()?;
        serde_json::to_string(&stats).map_err(error)
    }
    /// Return packed `[px, py, pz, qx, qy, qz, qw]` (`7 * N` floats) for every physics body.
    ///
    /// # Errors
    /// Rejects missing physics worlds or overflowing buffer lengths.
    #[wasm_bindgen(js_name=physicsPoses)]
    pub fn physics_poses(&self) -> Result<js_sys::Float32Array, JsValue> {
        let state = self
            .physics
            .as_ref()
            .ok_or_else(|| error("physics world not created; call createPhysics first"))?;
        let count = state.world.len();
        let len = count
            .checked_mul(7)
            .ok_or_else(|| error("physics pose buffer too large"))?;
        let mut buf = vec![0.0_f32; len];
        for i in 0..count {
            if let Some((pos, rot)) = state.world.body_pose(i) {
                let off = i * 7;
                buf[off..off + 3].copy_from_slice(&pos);
                buf[off + 3..off + 7].copy_from_slice(&rot);
            }
        }
        let out = js_sys::Float32Array::new_with_length(u32::try_from(len).map_err(error)?);
        out.copy_from(&buf);
        Ok(out)
    }
    /// Serialize the active physics world state into a deterministic binary rollback blob.
    #[wasm_bindgen(js_name=physicsSnapshot)]
    pub fn physics_snapshot(&self) -> Result<js_sys::Uint8Array, JsValue> {
        let state = self
            .physics
            .as_ref()
            .ok_or_else(|| error("physics world not created; call createPhysics first"))?;
        bytes_to_u8_array(&state.world.snapshot_bytes())
    }
    /// Restore the active physics world bit-for-bit from a `physicsSnapshot()` blob.
    #[wasm_bindgen(js_name=physicsRestore)]
    pub fn physics_restore(&mut self, bytes: &[u8]) -> Result<(), JsValue> {
        {
            let state = self
                .physics
                .as_mut()
                .ok_or_else(|| error("physics world not created; call createPhysics first"))?;
            state.world.restore_snapshot(bytes).map_err(error)?;
        }
        self.sync_physics_transforms()?;
        Ok(())
    }
    /// Return a deterministic 16-hex 64-bit hash of the active physics world state.
    #[wasm_bindgen(js_name=physicsHash)]
    pub fn physics_hash(&self) -> Result<String, JsValue> {
        let state = self
            .physics
            .as_ref()
            .ok_or_else(|| error("physics world not created; call createPhysics first"))?;
        Ok(format!("{:016x}", state.world.state_hash()))
    }
    /// Apply a deterministic linear impulse `(ix, iy, iz)` to physics body `body_id`.
    #[wasm_bindgen(js_name=physicsApplyImpulse)]
    pub fn physics_apply_impulse(
        &mut self,
        body_id: u32,
        ix: f32,
        iy: f32,
        iz: f32,
    ) -> Result<(), JsValue> {
        let state = self
            .physics
            .as_mut()
            .ok_or_else(|| error("physics world not created; call createPhysics first"))?;
        state
            .world
            .apply_impulse(body_id as usize, [ix, iy, iz])
            .map_err(error)
    }
    /// Render the currently mounted scene with Komyo's pure-Rust hardware-independent
    /// Monte Carlo global-illumination path tracer + 3-pass A-Trous denoiser (zero GPU calls).
    /// Returns RGBA8 `Uint8Array` of length `width * height * 4`.
    ///
    /// # Errors
    /// Rejects invalid `config_json`, invalid dimensions/samples, or path-tracer failures.
    #[allow(clippy::needless_pass_by_value)]
    #[wasm_bindgen(js_name=renderPathTraced)]
    pub fn render_path_traced(
        &mut self,
        width: u32,
        height: u32,
        spp: u32,
        config_json: Option<String>,
    ) -> Result<js_sys::Uint8Array, JsValue> {
        if width == 0 || height == 0 || spp == 0 {
            return Err(error("width, height, and spp must be positive"));
        }
        let patch: Option<PathTracePatch> = match config_json.as_deref() {
            Some(s) if !s.trim().is_empty() => Some(serde_json::from_str(s).map_err(error)?),
            _ => None,
        };
        self.ensure_showcase()?;
        let last_view = self.last_view.map(|(_, v)| v);
        let (scene, bvh) =
            sync_scene_and_bvh(&mut self.backend, &mut self.bvh, &mut self.bvh_tlas_dirty);
        let mut cfg = PathTraceConfig::framed_for_scene(scene, width, height, spp);
        if let Some(view) = last_view {
            apply_view_to_pathtrace(view, &mut cfg);
        }
        if let Some(ref p) = patch {
            apply_pathtrace_patch(&mut cfg, p);
        }
        let result = crate::pathtrace::render_pathtraced(scene, bvh, &cfg).map_err(error)?;
        bytes_to_u8_array(&result.rgba)
    }
    pub fn resize(&mut self, width: u32, height: u32) -> Result<(), JsValue> {
        match &mut self.backend {
            Backend::WebGpu {
                gpu,
                surface,
                config,
            } => {
                gpu.resize([width, height]).map_err(error)?;
                config.width = width;
                config.height = height;
                surface.configure(gpu.device(), config);
                Ok(())
            }
            #[cfg(feature = "webgl")]
            Backend::WebGl2(gpu) => gpu.resize([width, height]).map_err(error),
        }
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
        self.ensure_showcase()?;
        self.present(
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
    }
    /// Supply explicit column-major `view` and OpenGL `proj` 4x4 matrices (`16` floats each)
    /// for exact `u_view` / `u_proj` / `viewMatrix` / `projectionMatrix` in raw shaders.
    #[allow(clippy::needless_pass_by_value)]
    #[wasm_bindgen(js_name=setCameraViewProj)]
    pub fn set_camera_view_proj(
        &mut self,
        view: Option<js_sys::Float32Array>,
        proj: Option<js_sys::Float32Array>,
    ) -> Result<(), JsValue> {
        let pair = match (view, proj) {
            (Some(v), Some(p)) if v.length() == 16 && p.length() == 16 => {
                let mut va = [0.0_f32; 16];
                let mut pa = [0.0_f32; 16];
                v.copy_to(&mut va);
                p.copy_to(&mut pa);
                if !va.iter().all(|x| x.is_finite()) || !pa.iter().all(|x| x.is_finite()) {
                    return Err(error("non-finite camera view/proj matrix"));
                }
                Some((
                    glam::Mat4::from_cols_array(&va),
                    glam::Mat4::from_cols_array(&pa),
                ))
            }
            (None, None) => None,
            _ => {
                return Err(error(
                    "expected both 16-float view and proj matrices, or null",
                ));
            }
        };
        match &mut self.backend {
            Backend::WebGpu { .. } => Ok(()),
            #[cfg(feature = "webgl")]
            Backend::WebGl2(gpu) => {
                gpu.set_camera_view_proj(pair);
                Ok(())
            }
        }
    }
    /// Column-major view-projection with zero-to-one depth, followed by eye xyz.
    #[wasm_bindgen(js_name=drawCamera)]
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
        let view = match self.last_view {
            Some((prev_bits, prev_view)) if prev_bits == bits => prev_view,
            _ => {
                let parsed = View::new(
                    glam::Mat4::from_cols_slice(&arr[..16]),
                    glam::Vec3::from_slice(&arr[16..]),
                )
                .map_err(error)?;
                self.last_view = Some((bits, parsed));
                parsed
            }
        };
        self.ensure_showcase()?;
        self.present(
            Camera {
                light,
                wireframe,
                ..Default::default()
            },
            seconds,
            Some(view),
        )
    }
    #[wasm_bindgen(js_name=lastDrawCalls)]
    pub fn last_draw_calls(&self) -> u32 {
        let draws = match &self.backend {
            Backend::WebGpu { gpu, .. } => gpu.draws(),
            #[cfg(feature = "webgl")]
            Backend::WebGl2(gpu) => gpu.draws(),
        };
        u32::try_from(draws).unwrap_or(u32::MAX)
    }
    #[wasm_bindgen(js_name=lastTriangles)]
    pub fn last_triangles(&self) -> u32 {
        let tris = match &self.backend {
            Backend::WebGpu { gpu, .. } => gpu.triangles(),
            #[cfg(feature = "webgl")]
            Backend::WebGl2(gpu) => gpu.triangles(),
        };
        u32::try_from(tris).unwrap_or(u32::MAX)
    }
    pub fn stats(&mut self) -> Result<String, JsValue> {
        self.ensure_showcase()?;
        let (scene, palette_bytes, triangles, draws) = match &self.backend {
            Backend::WebGpu { gpu, .. } => (
                gpu.scene(),
                gpu.palette_bytes(),
                gpu.triangles(),
                gpu.draws(),
            ),
            #[cfg(feature = "webgl")]
            Backend::WebGl2(gpu) => (
                gpu.scene(),
                gpu.palette_bytes(),
                gpu.triangles(),
                gpu.draws(),
            ),
        };
        Ok(serde_json::json!({
            "backend": self.label,
            "paletteBytes": palette_bytes,
            "instances": scene.instances.len(),
            "geometries": scene.geometries.len(),
            "triangles": triangles,
            "materials": scene.materials.len(),
            "draws": draws,
            "warnings": scene.warnings
        })
        .to_string())
    }
}

impl Viewer {
    fn backend_scene(&self) -> &Scene {
        backend_scene_ref(&self.backend)
    }
    fn synced_scene_and_bvh(&mut self) -> (&Scene, &SceneBvh) {
        sync_scene_and_bvh(&mut self.backend, &mut self.bvh, &mut self.bvh_tlas_dirty)
    }
    fn mount_hdr_image(
        &mut self,
        img: &HdrImage,
        intensity: Option<f32>,
        rotation: Option<f32>,
    ) -> Result<u32, JsValue> {
        let inten = intensity.unwrap_or(1.0);
        let rot = rotation.unwrap_or(0.0);
        if !inten.is_finite() || !(0.0..=10.0).contains(&inten) || !rot.is_finite() {
            return Err(error("invalid HDR intensity or rotation"));
        }
        let (tex, sampler) = img.to_rgbm_texture_with_sampler();
        let reuse = {
            let scene = self.backend_scene();
            scene
                .environment
                .hdr_env_texture
                .filter(|&i| i < scene.textures.len() && scene.texture_sampler(i).is_hdr_rgbm)
        };
        let tex_id = if let Some(existing) = reuse {
            match &mut self.backend {
                Backend::WebGpu { gpu, .. } => {
                    gpu.update_texture(existing, tex.width, tex.height, tex.rgba)
                        .map_err(error)?;
                }
                #[cfg(feature = "webgl")]
                Backend::WebGl2(gpu) => {
                    gpu.update_texture(existing, tex.width, tex.height, tex.rgba)
                        .map_err(error)?;
                }
            }
            existing
        } else {
            match &mut self.backend {
                Backend::WebGpu { gpu, .. } => gpu.add_texture(tex, sampler).map_err(error)?,
                #[cfg(feature = "webgl")]
                Backend::WebGl2(gpu) => gpu.add_texture(tex, sampler).map_err(error)?,
            }
        };
        let prefilter = img.build_pmrem_atlas(128, 64, PMREM_MIPS);
        let mut env = self.backend_scene().environment.clone();
        env.hdr_env_texture = Some(tex_id);
        env.hdr_env_intensity = inten;
        env.hdr_env_rotation = rot;
        match &mut self.backend {
            Backend::WebGpu { gpu, .. } => {
                gpu.set_environment(env).map_err(error)?;
                gpu.set_ibl_prefilter(prefilter).map_err(error)?;
            }
            #[cfg(feature = "webgl")]
            Backend::WebGl2(gpu) => {
                gpu.set_environment(env).map_err(error)?;
                gpu.set_ibl_prefilter(prefilter).map_err(error)?;
            }
        }
        u32::try_from(tex_id).map_err(error)
    }
    fn mount_splat_cloud(&mut self, cloud: SplatCloud) -> Result<String, JsValue> {
        let info = cloud.info();
        if self.showcase_pending {
            let env = self.backend_scene().environment.clone();
            let holder = invisible_bounds_holder_scene(info.bounds_min, info.bounds_max, env);
            self.load_scene_keep_particles(holder).map_err(error)?;
        }
        match &mut self.backend {
            Backend::WebGpu { gpu, .. } => gpu.set_splats(cloud).map_err(error)?,
            #[cfg(feature = "webgl")]
            Backend::WebGl2(gpu) => gpu.set_splats(cloud).map_err(error)?,
        }
        Ok(splat_info_json(info))
    }
    fn clear_particles(&mut self) {
        self.particles.clear();
        match &mut self.backend {
            Backend::WebGpu { gpu, .. } => gpu.clear_particle_batches(),
            #[cfg(feature = "webgl")]
            Backend::WebGl2(gpu) => gpu.clear_particle_batches(),
        }
    }
    fn sync_physics_transforms(&mut self) -> Result<(), JsValue> {
        if self.showcase_pending {
            return Ok(());
        }
        let Some(state) = self.physics.as_ref() else {
            return Ok(());
        };
        let body_count = state.world.len();
        let total_instances = backend_scene_ref(&self.backend).instances.len();
        if body_count == 0 || total_instances == 0 {
            return Ok(());
        }
        if state.body_instances.is_empty()
            && state.instance_offset == 0
            && body_count == total_instances
            && try_write_physics_in_place(&mut self.backend, &state.world, state.scale_by_shape)?
        {
            self.transforms_cached = false;
            if self.bvh.is_some() {
                self.bvh_tlas_dirty = true;
            }
            return Ok(());
        }
        let needed = total_instances
            .checked_mul(16)
            .ok_or_else(|| error("too many instances"))?;
        if self.scratch_f32.len() != needed {
            self.scratch_f32.resize(needed, 0.0);
        }
        for (idx, inst) in backend_scene_ref(&self.backend)
            .instances
            .iter()
            .enumerate()
        {
            let off = idx * 16;
            self.scratch_f32[off..off + 16].copy_from_slice(&inst.transform.to_cols_array());
        }
        let mut updated = false;
        if state.body_instances.is_empty() {
            if state.instance_offset.saturating_add(body_count) <= total_instances {
                let start = state.instance_offset * 16;
                let end = start + body_count * 16;
                state
                    .world
                    .write_models_f32(&mut self.scratch_f32[start..end], state.scale_by_shape);
                updated = true;
            }
        } else {
            let body_floats = body_count * 16;
            if self.physics_scratch.len() != body_floats {
                self.physics_scratch.resize(body_floats, 0.0);
            }
            state
                .world
                .write_models_f32(&mut self.physics_scratch, state.scale_by_shape);
            for (body_idx, &inst_idx) in state.body_instances.iter().take(body_count).enumerate() {
                if inst_idx < total_instances {
                    let src = body_idx * 16;
                    let dst = inst_idx * 16;
                    self.scratch_f32[dst..dst + 16]
                        .copy_from_slice(&self.physics_scratch[src..src + 16]);
                    updated = true;
                }
            }
        }
        if !updated {
            return Ok(());
        }
        match &mut self.backend {
            Backend::WebGpu { gpu, .. } => gpu.set_transforms(&self.scratch_f32).map_err(error)?,
            #[cfg(feature = "webgl")]
            Backend::WebGl2(gpu) => gpu.set_transforms(&self.scratch_f32).map_err(error)?,
        }
        self.transforms_cached = false;
        if self.bvh.is_some() {
            self.bvh_tlas_dirty = true;
        }
        Ok(())
    }
    fn ensure_showcase(&mut self) -> Result<(), JsValue> {
        if self.showcase_pending {
            self.showcase()?;
        }
        Ok(())
    }
    fn load_scene_keep_particles(&mut self, scene: Scene) -> anyhow::Result<()> {
        match &mut self.backend {
            Backend::WebGpu { gpu, .. } => gpu.load(scene)?,
            #[cfg(feature = "webgl")]
            Backend::WebGl2(gpu) => gpu.load(scene)?,
        }
        self.showcase_pending = false;
        self.transforms_cached = false;
        self.bvh = None;
        self.bvh_tlas_dirty = false;
        Ok(())
    }
    pub(crate) fn load_scene(&mut self, scene: Scene) -> anyhow::Result<()> {
        self.load_scene_keep_particles(scene)?;
        self.clear_particles();
        self.clear_line_batches();
        self.clear_sprite_batches();
        self.physics = None;
        Ok(())
    }
    pub(crate) fn apply_transforms(&mut self, matrices: &[f32]) -> anyhow::Result<()> {
        self.transforms_cached = false;
        match &mut self.backend {
            Backend::WebGpu { gpu, .. } => gpu.set_transforms(matrices)?,
            #[cfg(feature = "webgl")]
            Backend::WebGl2(gpu) => gpu.set_transforms(matrices)?,
        }
        if self.bvh.is_some() {
            self.bvh_tlas_dirty = true;
        }
        Ok(())
    }
    fn present(&mut self, camera: Camera, seconds: f32, view: Option<View>) -> Result<(), JsValue> {
        match &mut self.backend {
            Backend::WebGpu {
                gpu,
                surface,
                config,
            } => {
                for _ in 0..2 {
                    match surface.get_current_texture() {
                        Current::Success(frame) | Current::Suboptimal(frame) => {
                            gpu.render_from(
                                &frame
                                    .texture
                                    .create_view(&wgpu::TextureViewDescriptor::default()),
                                camera,
                                seconds,
                                view,
                            );
                            gpu.queue().present(frame);
                            return Ok(());
                        }
                        Current::Occluded | Current::Timeout => return Ok(()),
                        Current::Outdated => surface.configure(gpu.device(), config),
                        Current::Validation | Current::Lost => {
                            return Err(error("Canvas lost. Recreate the viewer."));
                        }
                    }
                }
                Err(error("Canvas resize failed"))
            }
            #[cfg(feature = "webgl")]
            Backend::WebGl2(gpu) => gpu.render_from(camera, seconds, view).map_err(error),
        }
    }
}

fn apply_physical_patch(dst: &mut Material, patch: &PhysicalPatch) -> Result<(), JsValue> {
    if let Some(v) = patch.clearcoat {
        dst.clearcoat = v;
    }
    if let Some(v) = patch.clearcoat_roughness {
        dst.clearcoat_roughness = v;
    }
    if let Some(v) = patch.sheen_color {
        dst.sheen_color = v;
    }
    if let Some(v) = patch.sheen_roughness {
        dst.sheen_roughness = v;
    }
    if let Some(v) = patch.transmission {
        dst.transmission = v;
    }
    if let Some(v) = patch.ior {
        dst.ior = v;
    }
    if let Some(v) = patch.iridescence {
        dst.iridescence = v;
    }
    if let Some(v) = patch.occlusion_strength {
        dst.occlusion_strength = v;
    }
    if let Some(v) = patch.anisotropy {
        dst.anisotropy = v;
    }
    if let Some(v) = patch.anisotropy_rotation {
        dst.anisotropy_rotation = v;
    }
    if let Some(v) = patch.specular_intensity {
        dst.specular_intensity = v;
    }
    if let Some(v) = patch.specular_color {
        dst.specular_color = v;
    }
    if let Some(v) = patch.thickness {
        dst.thickness = v;
    }
    if let Some(v) = patch.attenuation_color {
        dst.attenuation_color = v;
    }
    if let Some(v) = patch.attenuation_distance {
        dst.attenuation_distance = v;
    }
    if let Some(v) = patch.stylized_mode {
        dst.stylized_mode = v;
    }
    if let Some(v) = patch.stylized_param {
        dst.stylized_param = v;
    }
    if let Some(v) = patch.time_phase {
        dst.time_phase = v;
    }
    match patch.custom_shader {
        CustomShaderPatch::Unchanged => {}
        CustomShaderPatch::Clear => dst.custom_shader = None,
        CustomShaderPatch::Slot(slot) => {
            if slot >= MAX_CUSTOM_SHADERS {
                return Err(error("custom_shader slot out of range"));
            }
            dst.custom_shader = Some(slot);
        }
    }
    if let Some(ref params) = patch.custom_params {
        if params.len() > 8 || !params.iter().copied().all(f32::is_finite) {
            return Err(error("custom_params expects up to 8 finite floats"));
        }
        dst.custom_params = [0.0; 8];
        dst.custom_params[..params.len()].copy_from_slice(params);
    }
    Ok(())
}

fn parse_ksl_graph(input: &str) -> Result<KslGraph, JsValue> {
    let trimmed = input.trim();
    if trimmed.starts_with('{') {
        KslGraph::from_json(trimmed).map_err(error)
    } else {
        preset_graph(trimmed)
            .ok_or_else(|| error(format!("unknown KSL preset or invalid JSON '{trimmed}'")))
    }
}

fn splat_info_json(info: SplatInfo) -> String {
    serde_json::json!({
        "count": info.count,
        "bounds_min": info.bounds_min,
        "bounds_max": info.bounds_max,
        "has_sh1": info.has_sh1,
        "memory_bytes": info.memory_bytes,
    })
    .to_string()
}

fn copy_vec3_js(src: &js_sys::Float32Array) -> Result<Vec<[f32; 3]>, JsValue> {
    let len = src.length() as usize;
    if !len.is_multiple_of(3) {
        return Err(error("expected Float32Array with length divisible by 3"));
    }
    let mut flat = vec![0.0_f32; len];
    if len > 0 {
        src.copy_to(&mut flat);
    }
    let mut out = Vec::with_capacity(len / 3);
    for c in flat.chunks_exact(3) {
        out.push([c[0], c[1], c[2]]);
    }
    Ok(out)
}

fn copy_vec4_js(src: &js_sys::Float32Array) -> Result<Vec<[f32; 4]>, JsValue> {
    let len = src.length() as usize;
    if !len.is_multiple_of(4) {
        return Err(error("expected Float32Array with length divisible by 4"));
    }
    let mut flat = vec![0.0_f32; len];
    if len > 0 {
        src.copy_to(&mut flat);
    }
    let mut out = Vec::with_capacity(len / 4);
    for c in flat.chunks_exact(4) {
        out.push([c[0], c[1], c[2], c[3]]);
    }
    Ok(out)
}

fn scene_summary_bounds(scene: &Scene) -> ([f32; 3], [f32; 3], usize) {
    let mut bmin = glam::Vec3::splat(f32::INFINITY);
    let mut bmax = glam::Vec3::splat(f32::NEG_INFINITY);
    let mut tris = 0usize;
    for inst in &scene.instances {
        if let Some(geom) = scene.geometries.get(inst.geometry) {
            tris += geom.indices.len() / 3;
            let b = geom.bounds();
            let corners = [
                glam::Vec3::new(-b.half.x, -b.half.y, -b.half.z),
                glam::Vec3::new(b.half.x, -b.half.y, -b.half.z),
                glam::Vec3::new(-b.half.x, b.half.y, -b.half.z),
                glam::Vec3::new(b.half.x, b.half.y, -b.half.z),
                glam::Vec3::new(-b.half.x, -b.half.y, b.half.z),
                glam::Vec3::new(b.half.x, -b.half.y, b.half.z),
                glam::Vec3::new(-b.half.x, b.half.y, b.half.z),
                glam::Vec3::new(b.half.x, b.half.y, b.half.z),
            ];
            for off in corners {
                let p = inst.transform.transform_point3(b.center + off);
                bmin = bmin.min(p);
                bmax = bmax.max(p);
            }
        }
    }
    if !bmin.is_finite() || !bmax.is_finite() {
        return ([-1.0; 3], [1.0; 3], tris);
    }
    (bmin.to_array(), bmax.to_array(), tris)
}

fn invisible_bounds_holder_scene(
    bmin: [f32; 3],
    bmax: [f32; 3],
    environment: EnvironmentConfig,
) -> Scene {
    let lo = glam::Vec3::from_array(bmin);
    let hi = glam::Vec3::from_array(bmax);
    let center = if lo.is_finite() && hi.is_finite() {
        (lo + hi) * 0.5
    } else {
        glam::Vec3::ZERO
    };
    let half = if lo.is_finite() && hi.is_finite() {
        ((hi - lo) * 0.5).max(glam::Vec3::splat(1.0))
    } else {
        glam::Vec3::ONE
    };
    let make = |p: glam::Vec3| Vertex {
        position: p.to_array(),
        normal: [0.0, 1.0, 0.0],
        uv: [0.0, 0.0],
        color: [0.0; 4],
    };
    Scene {
        geometries: vec![Geometry {
            vertices: vec![
                make(center - half),
                make(center + glam::Vec3::new(half.x, -half.y, half.z)),
                make(center + glam::Vec3::new(0.0, half.y, 0.0)),
            ],
            indices: vec![0, 1, 2],
        }],
        materials: vec![Material {
            base_color: [0.0; 4],
            alpha_cutoff: 0.5,
            unlit: true,
            ..Material::default()
        }],
        instances: vec![Instance::default()],
        environment,
        ..Scene::default()
    }
}

fn apply_stream_samplers(layout: &str, scene: &mut Scene) -> anyhow::Result<()> {
    if !layout.contains("wrap_")
        && !layout.contains("filter")
        && !layout.contains("is_hdr_rgbm")
        && !layout.contains("linear")
        && !layout.contains("mipmaps")
        && !layout.contains("anisotropy")
    {
        return Ok(());
    }
    let parsed: StreamSamplers = serde_json::from_str(layout)?;
    for (idx, item) in parsed.textures.into_iter().enumerate() {
        if item.wrap_u.is_none()
            && item.wrap_v.is_none()
            && item.filter.is_none()
            && item.is_hdr_rgbm.is_none()
            && item.linear.is_none()
            && item.mipmaps.is_none()
            && item.anisotropy.is_none()
        {
            continue;
        }
        let sampler = TextureSampler {
            wrap_u: item.wrap_u.unwrap_or_default(),
            wrap_v: item.wrap_v.unwrap_or_default(),
            filter: item.filter.unwrap_or_default(),
            is_hdr_rgbm: item.is_hdr_rgbm.unwrap_or(false),
            linear: item.linear.unwrap_or(false),
            mipmaps: item.mipmaps.unwrap_or(false),
            anisotropy: item.anisotropy.unwrap_or(0).min(16),
        };
        scene.set_texture_sampler(idx, sampler)?;
    }
    Ok(())
}

fn backend_scene_ref(backend: &Backend) -> &Scene {
    match backend {
        Backend::WebGpu { gpu, .. } => gpu.scene(),
        #[cfg(feature = "webgl")]
        Backend::WebGl2(gpu) => gpu.scene(),
    }
}

fn sync_scene_and_bvh<'a>(
    backend: &'a mut Backend,
    bvh_slot: &'a mut Option<SceneBvh>,
    tlas_dirty: &mut bool,
) -> (&'a Scene, &'a SceneBvh) {
    let scene = match backend {
        Backend::WebGpu { gpu, .. } => gpu.synced_scene(),
        #[cfg(feature = "webgl")]
        Backend::WebGl2(gpu) => gpu.synced_scene(),
    };
    if let Some(bvh) = bvh_slot {
        if *tlas_dirty {
            bvh.rebuild_tlas(scene);
            *tlas_dirty = false;
        }
    } else {
        *bvh_slot = Some(SceneBvh::build(scene));
        *tlas_dirty = false;
    }
    (scene, bvh_slot.as_ref().expect("bvh initialized"))
}

fn set_backend_particle_batch(
    backend: &mut Backend,
    slot: usize,
    instances: &[ParticleInstance],
    additive: bool,
) -> Result<(), JsValue> {
    match backend {
        Backend::WebGpu { gpu, .. } => gpu
            .set_particle_batch(slot, instances, additive)
            .map_err(error),
        #[cfg(feature = "webgl")]
        Backend::WebGl2(gpu) => gpu
            .set_particle_batch(slot, instances, additive)
            .map_err(error),
    }
}

fn invisible_particle_holder_scene(origin: [f32; 3], environment: EnvironmentConfig) -> Scene {
    let [ox, oy, oz] = origin;
    let make = |position| Vertex {
        position,
        normal: [0.0, 1.0, 0.0],
        uv: [0.0, 0.0],
        color: [0.0; 4],
    };
    Scene {
        geometries: vec![Geometry {
            vertices: vec![
                make([ox - 1.0, oy - 1.0, oz - 1.0]),
                make([ox + 1.0, oy - 1.0, oz + 1.0]),
                make([ox, oy + 1.0, oz]),
            ],
            indices: vec![0, 1, 2],
        }],
        materials: vec![Material {
            base_color: [0.0; 4],
            alpha_cutoff: 0.5,
            unlit: true,
            ..Material::default()
        }],
        instances: vec![Instance::default()],
        environment,
        ..Scene::default()
    }
}

fn try_write_physics_in_place(
    backend: &mut Backend,
    world: &PhysicsWorld,
    scale_by_shape: bool,
) -> Result<bool, JsValue> {
    let count = world.len();
    match backend {
        Backend::WebGpu { gpu, .. } => {
            let Some(dst) = gpu.single_models_staging_mut(count) else {
                return Ok(false);
            };
            world.write_models_f32(dst, scale_by_shape);
            gpu.commit_single_models_in_place(count).map_err(error)?;
            Ok(true)
        }
        #[cfg(feature = "webgl")]
        Backend::WebGl2(gpu) => {
            let Some(dst) = gpu.single_models_staging_mut(count) else {
                return Ok(false);
            };
            world.write_models_f32(dst, scale_by_shape);
            gpu.commit_single_models_in_place(count).map_err(error)?;
            Ok(true)
        }
    }
}

fn extract_physics_extras(val: &mut serde_json::Value) -> Result<PhysicsExtras, JsValue> {
    let Some(obj) = val.as_object_mut() else {
        return Err(error("createPhysics expects a JSON object"));
    };
    let scale_by_shape = obj
        .remove("scale_by_shape")
        .or_else(|| obj.remove("scaleByShape"))
        .map_or(Ok(true), |v| {
            v.as_bool()
                .ok_or_else(|| error("scale_by_shape must be boolean"))
        })?;
    let instance_offset = obj
        .remove("instance_offset")
        .or_else(|| obj.remove("instanceOffset"))
        .map_or(Ok(0usize), |v| parse_burst(&v))?;
    let body_instances: Vec<usize> = obj
        .remove("instance_indices")
        .or_else(|| obj.remove("instanceIndices"))
        .map_or_else(|| Ok(Vec::new()), serde_json::from_value)
        .map_err(error)?;
    let bodies: Vec<RigidBodyDesc> = obj
        .remove("bodies")
        .map_or_else(|| Ok(Vec::new()), serde_json::from_value)
        .map_err(error)?;
    let planes: Vec<StaticPlane> = obj
        .remove("planes")
        .map_or_else(|| Ok(Vec::new()), serde_json::from_value)
        .map_err(error)?;
    Ok(PhysicsExtras {
        scale_by_shape,
        instance_offset,
        body_instances,
        bodies,
        planes,
    })
}

fn apply_view_to_pathtrace(view: View, cfg: &mut PathTraceConfig) {
    let eye = view.eye();
    let inv_vp = view.view_projection().inverse();
    let unproject = |x: f32, y: f32| -> Option<glam::Vec3> {
        let p = inv_vp * glam::Vec4::new(x, y, 0.5, 1.0);
        if p.w.abs() <= 1e-6 || !p.is_finite() {
            return None;
        }
        Some(p.truncate() / p.w)
    };
    let Some(center_pt) = unproject(0.0, 0.0) else {
        return;
    };
    let fwd = (center_pt - eye).normalize_or_zero();
    if fwd.length_squared() <= 1e-6 {
        return;
    }
    let scene_center = glam::Vec3::from_array(cfg.target);
    let dist = (scene_center - eye).dot(fwd).max(1.0);
    cfg.eye = eye.to_array();
    cfg.target = (eye + fwd * dist).to_array();
    cfg.focus_dist = dist;
    if let Some(top_pt) = unproject(0.0, 1.0) {
        let dir_top = (top_pt - eye).normalize_or_zero();
        if dir_top.length_squared() > 1e-6 {
            let half_fov = fwd.dot(dir_top).clamp(-1.0, 1.0).acos();
            let deg = (2.0 * half_fov).to_degrees();
            if deg.is_finite() && (5.0..=150.0).contains(&deg) {
                cfg.fov_deg = deg;
            }
        }
    }
}

fn apply_pathtrace_patch(cfg: &mut PathTraceConfig, p: &PathTracePatch) {
    if let Some(eye) = p.eye {
        cfg.eye = eye;
    }
    if let Some(target) = p.target {
        cfg.target = target;
    }
    if let Some(fov) = p.fov_deg {
        cfg.fov_deg = fov;
    }
    if let Some(bounces) = p.max_bounces {
        cfg.max_bounces = bounces;
    }
    if let Some(denoise) = p.denoise {
        cfg.denoise = denoise;
    }
    if let Some(seed) = p.seed {
        cfg.seed = seed;
    }
    if let Some(aperture) = p.aperture {
        cfg.aperture = aperture;
    }
    if let Some(focus_dist) = p.focus_dist {
        cfg.focus_dist = focus_dist;
    }
}

fn bytes_to_u8_array(data: &[u8]) -> Result<js_sys::Uint8Array, JsValue> {
    let len = u32::try_from(data.len()).map_err(error)?;
    let arr = js_sys::Uint8Array::new_with_length(len);
    arr.copy_from(data);
    Ok(arr)
}

fn geometry_from_slices(vertices: &[f32], indices: &[u32]) -> Result<Geometry, JsValue> {
    let verts: &[Vertex] =
        bytemuck::try_cast_slice(vertices).map_err(|_| error("expected 12 floats per vertex"))?;
    if verts.is_empty() || indices.is_empty() || !indices.len().is_multiple_of(3) {
        return Err(error("expected non-empty triangle mesh"));
    }
    if indices.iter().any(|&i| (i as usize) >= verts.len()) {
        return Err(error("mesh index out of range"));
    }
    Ok(Geometry {
        vertices: verts.to_vec(),
        indices: indices.to_vec(),
    })
}

/// Run pure-Rust mesh processing (`simplify`, `subdivide`, `smooth`, `csg_union`,
/// `csg_subtract`, `csg_intersect`) on packed 12-float vertex streams.
/// Returns `[Float32Array(vertices), Uint32Array(indices)]`.
///
/// # Errors
/// Rejects malformed `op_json`, unknown ops, invalid vertex/index slices, or mesh-op failures.
#[wasm_bindgen(js_name = meshOp)]
pub fn mesh_op(
    op_json: &str,
    vertices_a: &[f32],
    indices_a: &[u32],
    vertices_b: &[f32],
    indices_b: &[u32],
) -> Result<JsValue, JsValue> {
    let req: MeshOpRequest = serde_json::from_str(op_json).map_err(error)?;
    let out_geom = match req.op.trim().to_ascii_lowercase().as_str() {
        "simplify" => {
            let geom_a = geometry_from_slices(vertices_a, indices_a)?;
            crate::mesh_ops::simplify_mesh(&geom_a, req.ratio.unwrap_or(0.5)).map_err(error)?
        }
        "subdivide" => {
            let geom_a = geometry_from_slices(vertices_a, indices_a)?;
            crate::mesh_ops::subdivide_mesh(&geom_a, req.levels.unwrap_or(1)).map_err(error)?
        }
        "smooth" => {
            let geom_a = geometry_from_slices(vertices_a, indices_a)?;
            crate::mesh_ops::smooth_mesh(
                &geom_a,
                req.iterations.unwrap_or(3),
                req.lambda.unwrap_or(0.4),
            )
            .map_err(error)?
        }
        "csg_union" | "union" => {
            let geom_a = geometry_from_slices(vertices_a, indices_a)?;
            let geom_b = geometry_from_slices(vertices_b, indices_b)?;
            crate::mesh_ops::csg_boolean(
                &geom_a,
                &geom_b,
                CsgOp::Union,
                req.resolution.unwrap_or(36),
            )
            .map_err(error)?
        }
        "csg_subtract" | "subtract" | "diff" | "difference" => {
            let geom_a = geometry_from_slices(vertices_a, indices_a)?;
            let geom_b = geometry_from_slices(vertices_b, indices_b)?;
            crate::mesh_ops::csg_boolean(
                &geom_a,
                &geom_b,
                CsgOp::Subtract,
                req.resolution.unwrap_or(36),
            )
            .map_err(error)?
        }
        "csg_intersect" | "intersect" | "intersection" => {
            let geom_a = geometry_from_slices(vertices_a, indices_a)?;
            let geom_b = geometry_from_slices(vertices_b, indices_b)?;
            crate::mesh_ops::csg_boolean(
                &geom_a,
                &geom_b,
                CsgOp::Intersect,
                req.resolution.unwrap_or(36),
            )
            .map_err(error)?
        }
        "decal" | "project_decal" => {
            let geom_a = geometry_from_slices(vertices_a, indices_a)?;
            let center = glam::Vec3::from_array(req.center.or(req.pos).unwrap_or([0.0; 3]));
            let normal = glam::Vec3::from_array(req.normal.unwrap_or([0.0, 0.0, 1.0]));
            let up = glam::Vec3::from_array(req.up.unwrap_or([0.0, 1.0, 0.0]));
            let size = glam::Vec3::from_array(req.size.unwrap_or([1.0; 3]));
            let offset = req.offset.unwrap_or(0.004);
            crate::mesh_ops::project_decal(&geom_a, center, normal, up, size, offset)
                .map_err(error)?
        }
        "text3d" | "text_3d" => {
            let text = req
                .text
                .as_deref()
                .ok_or_else(|| error("text3d requires 'text'"))?;
            let height = req.height.unwrap_or(1.0);
            let depth = req.depth.unwrap_or(0.2);
            let bevel = req.bevel.unwrap_or(0.02);
            crate::mesh_ops::generate_text_3d(text, height, depth, bevel).map_err(error)?
        }
        other => return Err(error(format!("unknown meshOp '{other}'"))),
    };
    let v_f32: &[f32] = bytemuck::cast_slice(&out_geom.vertices);
    let v_arr = js_sys::Float32Array::new_with_length(u32::try_from(v_f32.len()).map_err(error)?);
    v_arr.copy_from(v_f32);
    let i_arr =
        js_sys::Uint32Array::new_with_length(u32::try_from(out_geom.indices.len()).map_err(error)?);
    i_arr.copy_from(&out_geom.indices);
    let out = js_sys::Array::of2(&v_arr, &i_arr);
    set_prop(&out, "vertices", &v_arr);
    set_prop(&out, "indices", &i_arr);
    Ok(out.into())
}

/// Synthesize seamless procedural PBR RGBA8 textures (`[albedo, normal, mr]`) for one of the
/// 8 built-in presets (`checker`, `brick`, `wood`, `marble`, `brushed_metal`, `carbon_fiber`,
/// `hex_grid`, `concrete`).
///
/// # Errors
/// Rejects unknown texture preset names.
#[wasm_bindgen(js_name = proceduralTexture)]
pub fn procedural_texture(kind: &str, size: u32, seed: u32) -> Result<JsValue, JsValue> {
    let preset = ProceduralTexture::from_name(kind)
        .ok_or_else(|| error(format!("unknown procedural texture '{kind}'")))?;
    let set = crate::textures::generate_pbr_textures(preset, size, seed);
    let albedo = bytes_to_u8_array(&set.albedo.rgba)?;
    let normal = bytes_to_u8_array(&set.normal.rgba)?;
    let mr = bytes_to_u8_array(&set.mr.rgba)?;
    Ok(js_sys::Array::of3(&albedo, &normal, &mr).into())
}

fn try_set_transforms_in_place(
    backend: &mut Backend,
    matrices: &js_sys::Float32Array,
    count: usize,
) -> Result<bool, JsValue> {
    match backend {
        Backend::WebGpu { gpu, .. } => {
            let Some(dst) = gpu.single_models_staging_mut(count) else {
                return Ok(false);
            };
            matrices.copy_to(dst);
            gpu.commit_single_models_in_place(count).map_err(error)?;
            Ok(true)
        }
        #[cfg(feature = "webgl")]
        Backend::WebGl2(gpu) => {
            let Some(dst) = gpu.single_models_staging_mut(count) else {
                return Ok(false);
            };
            matrices.copy_to(dst);
            gpu.commit_single_models_in_place(count).map_err(error)?;
            Ok(true)
        }
    }
}

fn parse_burst(val: &serde_json::Value) -> Result<usize, JsValue> {
    if let Some(n) = val.as_u64() {
        return usize::try_from(n).map_err(error);
    }
    if let Some(f) = val.as_f64()
        && f.is_finite()
        && f.fract() == 0.0
        && (0.0..=1_000_000.0).contains(&f)
    {
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        return Ok(f as usize);
    }
    Err(error("invalid particle burst count"))
}

fn parse_dim(val: &JsValue) -> Result<u32, JsValue> {
    let n = val
        .as_f64()
        .ok_or_else(|| error("expected numeric image dimension"))?;
    if !n.is_finite() || n.fract() != 0.0 || !(1.0..=4096.0).contains(&n) {
        return Err(error("image dimension must be an integer in 1..=4096"));
    }
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    Ok(n as u32)
}

fn copy_rgba_js(val: &JsValue, expected: usize) -> Result<Vec<u8>, JsValue> {
    if let Some(arr) = val.dyn_ref::<js_sys::Uint8Array>() {
        if arr.length() as usize != expected {
            return Err(error("predecoded RGBA byte length mismatch"));
        }
        let mut out = vec![0u8; expected];
        arr.copy_to(&mut out);
        return Ok(out);
    }
    if let Some(arr) = val.dyn_ref::<js_sys::Uint8ClampedArray>() {
        if arr.length() as usize != expected {
            return Err(error("predecoded RGBA byte length mismatch"));
        }
        let mut out = vec![0u8; expected];
        arr.copy_to(&mut out);
        return Ok(out);
    }
    Err(error(
        "expected Uint8Array or Uint8ClampedArray for RGBA pixels",
    ))
}

fn decode_predecoded_images(images: &js_sys::Array) -> Result<Vec<Option<Texture>>, JsValue> {
    let count = images.length();
    if count > 4096 {
        return Err(error("too many predecoded images"));
    }
    let mut out = Vec::with_capacity(count as usize);
    for i in 0..count {
        let item = images.get(i);
        if item.is_null() || item.is_undefined() {
            out.push(None);
            continue;
        }
        let tuple = item
            .dyn_into::<js_sys::Array>()
            .map_err(|_| error("expected null or [width, height, rgba]"))?;
        if tuple.length() != 3 {
            return Err(error("expected [width, height, rgba] image tuple"));
        }
        let width = parse_dim(&tuple.get(0))?;
        let height = parse_dim(&tuple.get(1))?;
        let expected = (width as usize) * (height as usize) * 4;
        let rgba = copy_rgba_js(&tuple.get(2), expected)?;
        out.push(Some(Texture {
            width,
            height,
            rgba,
        }));
    }
    Ok(out)
}

fn materialize_bitmaps_for_webgpu(world: &mut World) -> Result<(), JsValue> {
    if !world.bitmaps.iter().any(Option::is_some) {
        return Ok(());
    }
    let bitmaps = world.take_bitmaps();
    let decoded = rasterize_bitmaps_pure(bitmaps)?;
    for (idx, tex) in decoded.into_iter().enumerate() {
        if let Some(tex) = tex
            && let Some(dst) = world.scene.textures.get_mut(idx)
        {
            *dst = tex;
        }
    }
    Ok(())
}

fn decode_bitmaps_array(
    images: &js_sys::Array,
) -> Result<Vec<Option<web_sys::ImageBitmap>>, JsValue> {
    let len = images.length() as usize;
    if len > 4096 {
        return Err(error("too many predecoded image entries"));
    }
    let mut out = Vec::with_capacity(len);
    for i in 0..images.length() {
        let entry = images.get(i);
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

#[wasm_bindgen]
impl World {
    #[must_use]
    #[wasm_bindgen(constructor)]
    pub fn new() -> World {
        Self::default()
    }
    /// Extract embedded image byte slices `(offset, length, mime, width, height)` for
    /// material-referenced GLB images only. Unreferenced images map to `null`.
    ///
    /// # Errors
    /// Rejects invalid GLB framing or metadata.
    #[wasm_bindgen(js_name=extractGlbImages)]
    pub fn extract_glb_images(bytes: &[u8]) -> Result<JsValue, JsValue> {
        let slices = crate::glb::extract_glb_image_slices(bytes).map_err(error)?;
        let arr = js_sys::Array::new_with_length(u32::try_from(slices.len()).map_err(error)?);
        for (idx, entry) in slices.into_iter().enumerate() {
            let slot = u32::try_from(idx).map_err(error)?;
            match entry {
                Some((offset, len, mime)) => {
                    let (w, h) = bytes.get(offset..offset + len).map_or((0, 0), |slice| {
                        crate::glb::peek_image_dimensions(slice, &mime)
                    });
                    let tuple = js_sys::Array::new_with_length(5);
                    tuple.set(
                        0,
                        JsValue::from_f64(f64::from(u32::try_from(offset).map_err(error)?)),
                    );
                    tuple.set(
                        1,
                        JsValue::from_f64(f64::from(u32::try_from(len).map_err(error)?)),
                    );
                    tuple.set(2, JsValue::from_str(&mime));
                    tuple.set(3, JsValue::from_f64(f64::from(w)));
                    tuple.set(4, JsValue::from_f64(f64::from(h)));
                    arr.set(slot, tuple.into());
                }
                None => arr.set(slot, JsValue::NULL),
            }
        }
        Ok(arr.into())
    }
    /// Decode embedded GLB images in parallel across browser worker threads into
    /// GPU-ready `ImageBitmap` handles (zero CPU pixel readback).
    ///
    /// # Errors
    /// Rejects invalid GLB framing or metadata.
    #[wasm_bindgen(js_name=decodeGlbBitmaps)]
    pub fn decode_glb_bitmaps(
        bytes: &js_sys::Uint8Array,
        max_edge: Option<u32>,
    ) -> Result<js_sys::Promise, JsValue> {
        let raw = bytes.to_vec();
        decode_glb_bitmaps_pure(bytes, &raw, max_edge.unwrap_or(1024))
    }
    /// Append a GLB using GPU-ready `ImageBitmap` textures (from `World.decodeGlbBitmaps`),
    /// skipping CPU PNG/JPEG decoding and CPU-side RGBA copies completely on WebGL 2.
    ///
    /// # Errors
    /// Rejects invalid GLB data, world matrices, or bitmap arrays.
    #[wasm_bindgen(js_name=addGlbBitmaps)]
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
    /// Internal fast path used by `addGlbAsync` to attach a GLB whose geometry/rig was
    /// parsed concurrently while `createImageBitmap` decoded embedded images off-thread.
    ///
    /// # Errors
    /// Rejects invalid world matrices, missing stash slots, or invalid bitmap arrays.
    #[wasm_bindgen(js_name = _attachParsedGlb, skip_typescript)]
    pub fn attach_parsed_glb(
        &mut self,
        slot: u32,
        root: &js_sys::Float32Array,
        bitmaps: &js_sys::Array,
    ) -> Result<u32, JsValue> {
        let mat = matrix_js(root)?;
        let decoded = decode_bitmaps_array(bitmaps)?;
        let parsed = take_stashed_glb(slot as usize)
            .ok_or_else(|| error("parsed GLB stash entry missing"))?;
        let id = self
            .append_parsed_glb_with_bitmaps(parsed.scene, parsed.rig, parsed.sources, mat, decoded)
            .map_err(error)?;
        u32::try_from(id).map_err(error)
    }
    /// Append a model and return its actor ID. Pass true for a live rig.
    /// # Errors
    /// Rejects invalid GLB data or world matrices.
    #[wasm_bindgen(js_name=addGlb)]
    pub fn add_model(
        &mut self,
        bytes: &[u8],
        root: &[f32],
        animated: bool,
    ) -> Result<usize, JsValue> {
        self.add_glb(bytes, matrix(root)?, animated).map_err(error)
    }
    /// Append a GLB using externally decoded `[width, height, Uint8Array]` images
    /// (typically decoded in parallel via `Promise.all(createImageBitmap + OffscreenCanvas)`).
    /// Entries set to `null` fall back to the built-in decoder.
    ///
    /// # Errors
    /// Rejects invalid GLB data, world matrices, or predecoded RGBA buffers.
    #[wasm_bindgen(js_name=addGlbPredecoded)]
    pub fn add_glb_predecoded(
        &mut self,
        bytes: &[u8],
        root: &js_sys::Float32Array,
        rigged: bool,
        images: &js_sys::Array,
    ) -> Result<u32, JsValue> {
        let mat = matrix_js(root)?;
        let predecoded = decode_predecoded_images(images)?;
        let id = self
            .add_glb_with_images(bytes, mat, rigged, predecoded)
            .map_err(error)?;
        u32::try_from(id).map_err(error)
    }
    /// Read names, rest rotations, humanoid bindings, VRM expressions, lookAt config,
    /// morph target names, and rest bone world matrices before mounting.
    /// # Errors
    /// Rejects unknown actors and models without a live rig.
    #[wasm_bindgen(js_name=rigInfo)]
    pub fn rig_info(&self, id: usize) -> Result<String, JsValue> {
        let rig = self.rig(id).ok_or_else(|| error("actor has no rig"))?;
        let bone_worlds = self.actor_bone_worlds(id);
        Ok(serde_json::json!({
            "names": rig.names(),
            "rotations": rig.rotations(),
            "humanoid": rig.humanoid(),
            "expressions": rig.expressions(),
            "look_at": rig.look_at(),
            "morph_target_names": rig.morph_target_names(),
            "bone_worlds": bone_worlds,
        })
        .to_string())
    }
}
