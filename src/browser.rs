use crate::{
    EnvironmentConfig, Geometry, Instance, Material, Scene, Texture, Vertex, World,
    bvh::SceneBvh,
    from_glb, from_streams,
    particles::{ParticleEmitterConfig, ParticleSystem},
    render::{Camera, Renderer, View, request_device},
    showcase_with_motion,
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
        set_prop(&opts, "resizeQuality", &JsValue::from_str("high"));
    }
    let promise = create_fn
        .call2(&JsValue::UNDEFINED, source, &opts)
        .or_else(|_| create_fn.call1(&JsValue::UNDEFINED, source))?;
    promise
        .dyn_into::<js_sys::Promise>()
        .map_err(|_| error("createImageBitmap did not return a Promise"))
}

fn decode_glb_bitmaps_pure(
    bytes: &js_sys::Uint8Array,
    raw: &[u8],
    max_edge: u32,
) -> Result<js_sys::Promise, JsValue> {
    let limit = max_edge.clamp(1, 4096);
    let slices = crate::glb::extract_glb_image_slices(raw).map_err(error)?;
    let create_val =
        js_sys::Reflect::get(&js_sys::global(), &JsValue::from_str("createImageBitmap"))
            .unwrap_or(JsValue::UNDEFINED);
    let Ok(create_fn) = create_val.dyn_into::<js_sys::Function>() else {
        return Ok(js_sys::Promise::resolve(&JsValue::NULL));
    };
    if !slices.iter().any(Option::is_some) {
        return Ok(js_sys::Promise::resolve(&JsValue::NULL));
    }
    let promises = js_sys::Array::new_with_length(u32::try_from(slices.len()).map_err(error)?);
    for (idx, entry) in slices.into_iter().enumerate() {
        let slot = u32::try_from(idx).map_err(error)?;
        let Some((offset, len, mime)) = entry else {
            promises.set(slot, js_sys::Promise::resolve(&JsValue::NULL).into());
            continue;
        };
        let (w0, h0) = raw
            .get(offset..offset + len)
            .map_or((0, 0), |s| crate::glb::peek_image_dimensions(s, &mime));
        let start = u32::try_from(offset).map_err(error)?;
        let end = u32::try_from(offset + len).map_err(error)?;
        let sub = bytes.subarray(start, end);
        let blob = make_blob(&sub, &mime)?;
        let p = call_create_image_bitmap(&create_fn, &blob, w0, h0, limit)?;
        promises.set(slot, p.into());
    }
    let all = js_sys::Promise::all(&promises);
    Ok(wasm_bindgen_futures::future_to_promise(async move {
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
    }))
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
#[wasm_bindgen(js_name = addGlbAsync)]
pub fn add_glb_async(
    world: JsValue,
    bytes: js_sys::Uint8Array,
    root: js_sys::Float32Array,
    rigged: bool,
    max_edge: Option<u32>,
) -> js_sys::Promise {
    wasm_bindgen_futures::future_to_promise(async move {
        let bitmaps = match World::decode_glb_bitmaps(&bytes, max_edge) {
            Ok(p) => wasm_bindgen_futures::JsFuture::from(p).await?,
            Err(e) => return Err(e),
        };
        if !bitmaps.is_null() && !bitmaps.is_undefined() {
            let add_fn = js_sys::Reflect::get(&world, &JsValue::from_str("addGlbBitmaps"))?
                .dyn_into::<js_sys::Function>()
                .map_err(|_| error("world.addGlbBitmaps unavailable"))?;
            let args = js_sys::Array::of4(&bytes, &root, &JsValue::from_bool(rigged), &bitmaps);
            return add_fn.apply(&world, &args);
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
}

struct ParticleSlot {
    system: ParticleSystem,
    geometry: usize,
    vertices: Vec<Vertex>,
    indices_scratch: Vec<u32>,
}

fn error(e: impl std::fmt::Display) -> JsValue {
    JsValue::from_str(&e.to_string())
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
        prev_transforms: Vec::new(),
        transforms_cached: false,
        last_view: None,
        bvh: None,
        bvh_tlas_dirty: false,
        particles: Vec::new(),
    })
}

#[wasm_bindgen]
pub struct Viewer {
    backend: Backend,
    label: &'static str,
    showcase_pending: bool,
    scratch_f32: Vec<f32>,
    prev_transforms: Vec<f32>,
    transforms_cached: bool,
    last_view: Option<([u32; 19], View)>,
    bvh: Option<SceneBvh>,
    bvh_tlas_dirty: bool,
    particles: Vec<ParticleSlot>,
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
                prev_transforms: Vec::new(),
                transforms_cached: false,
                last_view: None,
                bvh: None,
                bvh_tlas_dirty: false,
                particles: Vec::new(),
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
        self.particles.clear();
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
        if !self.particles.is_empty() {
            return None;
        }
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
        if !self.particles.is_empty() {
            return None;
        }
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
        self.particles.clear();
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
        self.load_scene(from_streams(layout, vertices, indices, rgba, matrices).map_err(error)?)
            .map_err(error)?;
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
        if self.particles.is_empty() && len > TRANSFORM_CACHE_MAX_FLOATS && len.is_multiple_of(16) {
            let count = len / 16;
            if try_set_transforms_in_place(&mut self.backend, matrices, count)? {
                self.transforms_cached = false;
                if self.bvh.is_some() {
                    self.bvh_tlas_dirty = true;
                }
                return Ok(());
            }
        }
        let particle_count = self.particles.len();
        let data = if particle_count > 0 {
            let total_instances = self.backend_scene().instances.len();
            let base_floats = total_instances.saturating_sub(particle_count) * 16;
            if len == base_floats {
                self.scratch_f32.resize(total_instances * 16, 0.0);
                if len > 0 {
                    matrices.copy_to(&mut self.scratch_f32[..len]);
                }
                let ident = glam::Mat4::IDENTITY.to_cols_array();
                for slot in 0..particle_count {
                    let off = len + slot * 16;
                    self.scratch_f32[off..off + 16].copy_from_slice(&ident);
                }
                self.scratch_f32.as_slice()
            } else {
                copy_f32(&mut self.scratch_f32, matrices)
            }
        } else {
            copy_f32(&mut self.scratch_f32, matrices)
        };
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
    /// Patch physical PBR fields (clearcoat, sheen, iridescence, transmission, IOR) on a material.
    #[wasm_bindgen(js_name=setMaterialPhysical)]
    pub fn set_material_physical(&mut self, index: u32, json: &str) -> Result<(), JsValue> {
        let patch: PhysicalPatch = serde_json::from_str(json).map_err(error)?;
        let idx = index as usize;
        let current = self
            .backend_scene()
            .materials
            .get(idx)
            .ok_or_else(|| error("material out of range"))?;
        let clearcoat = patch.clearcoat.unwrap_or(current.clearcoat);
        let clearcoat_roughness = patch
            .clearcoat_roughness
            .unwrap_or(current.clearcoat_roughness);
        let sheen_color = patch.sheen_color.unwrap_or(current.sheen_color);
        let sheen_roughness = patch.sheen_roughness.unwrap_or(current.sheen_roughness);
        let transmission = patch.transmission.unwrap_or(current.transmission);
        let ior = patch.ior.unwrap_or(current.ior);
        let iridescence = patch.iridescence.unwrap_or(current.iridescence);
        if let Some(occ_strength) = patch.occlusion_strength {
            let mut updated = current.clone();
            updated.clearcoat = clearcoat;
            updated.clearcoat_roughness = clearcoat_roughness;
            updated.sheen_color = sheen_color;
            updated.sheen_roughness = sheen_roughness;
            updated.transmission = transmission;
            updated.ior = ior;
            updated.iridescence = iridescence;
            updated.occlusion_strength = occ_strength;
            return match &mut self.backend {
                Backend::WebGpu { gpu, .. } => gpu.set_material(idx, updated).map_err(error),
                #[cfg(feature = "webgl")]
                Backend::WebGl2(gpu) => gpu.set_material(idx, updated).map_err(error),
            };
        }
        match &mut self.backend {
            Backend::WebGpu { gpu, .. } => gpu
                .set_material_physical(
                    idx,
                    clearcoat,
                    clearcoat_roughness,
                    sheen_color,
                    sheen_roughness,
                    transmission,
                    ior,
                    iridescence,
                )
                .map_err(error),
            #[cfg(feature = "webgl")]
            Backend::WebGl2(gpu) => gpu
                .set_material_physical(
                    idx,
                    clearcoat,
                    clearcoat_roughness,
                    sheen_color,
                    sheen_roughness,
                    transmission,
                    ior,
                    iridescence,
                )
                .map_err(error),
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
    /// Create a pure-Rust `SoA` billboard particle emitter from `ParticleEmitterConfig` JSON
    /// (plus optional `"burst": count`) and attach its dynamic geometry to the viewer.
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
        let mut system = ParticleSystem::new(config).map_err(error)?;
        if burst > 0 {
            system.burst(burst);
        }
        let max_particles = system.max_particles();
        let mut indices = Vec::with_capacity(max_particles * 6);
        for i in 0..max_particles {
            let base = u32::try_from(i * 4).map_err(error)?;
            indices.extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
        }
        let eye = self.particle_eye();
        let mut vertices = Vec::with_capacity(max_particles * 4);
        let mut indices_scratch = Vec::with_capacity(max_particles * 6);
        system.write_billboard_geometry(eye, glam::Vec3::Y, &mut vertices, &mut indices_scratch);
        pad_particle_vertices(&mut vertices, max_particles * 4, system.config().origin);

        let mut scene = if self.showcase_pending {
            Scene {
                environment: self.backend_scene().environment.clone(),
                ..Scene::default()
            }
        } else {
            self.backend_synced_scene().clone()
        };
        let geom_idx = scene.geometries.len();
        let mat_idx = scene.materials.len();
        scene.geometries.push(Geometry {
            vertices: vertices.clone(),
            indices,
        });
        scene.materials.push(Material {
            base_color: [1.0; 4],
            unlit: true,
            blend: true,
            double_sided: true,
            ..Material::default()
        });
        scene.instances.push(Instance {
            geometry: geom_idx,
            material: mat_idx,
            transform: glam::Mat4::IDENTITY,
        });
        self.load_scene_keep_particles(scene).map_err(error)?;
        let id = self.particles.len();
        self.particles.push(ParticleSlot {
            system,
            geometry: geom_idx,
            vertices,
            indices_scratch,
        });
        u32::try_from(id).map_err(error)
    }
    /// Advance all attached particle emitters by `dt` seconds and upload updated billboards.
    /// Returns total active particle count across all emitters.
    #[wasm_bindgen(js_name=stepParticles)]
    pub fn step_particles(&mut self, dt: f32) -> Result<u32, JsValue> {
        if !dt.is_finite() || dt < 0.0 {
            return Err(error("invalid particle dt"));
        }
        if self.particles.is_empty() {
            return Ok(0);
        }
        let eye = self.particle_eye();
        let mut total_active = 0usize;
        for slot in &mut self.particles {
            slot.system.step(dt);
            total_active += slot.system.active_count();
            let cap = slot.system.max_particles() * 4;
            slot.system.write_billboard_geometry(
                eye,
                glam::Vec3::Y,
                &mut slot.vertices,
                &mut slot.indices_scratch,
            );
            pad_particle_vertices(&mut slot.vertices, cap, slot.system.config().origin);
            match &mut self.backend {
                Backend::WebGpu { gpu, .. } => gpu
                    .update_geometry_vertices(slot.geometry, &slot.vertices)
                    .map_err(error)?,
                #[cfg(feature = "webgl")]
                Backend::WebGl2(gpu) => gpu
                    .update_geometry_vertices(slot.geometry, &slot.vertices)
                    .map_err(error)?,
            }
        }
        if self.bvh.is_some() {
            self.bvh = None;
            self.bvh_tlas_dirty = false;
        }
        u32::try_from(total_active).map_err(error)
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
        match &self.backend {
            Backend::WebGpu { gpu, .. } => gpu.scene(),
            #[cfg(feature = "webgl")]
            Backend::WebGl2(gpu) => gpu.scene(),
        }
    }
    fn backend_synced_scene(&mut self) -> &Scene {
        match &mut self.backend {
            Backend::WebGpu { gpu, .. } => gpu.synced_scene(),
            #[cfg(feature = "webgl")]
            Backend::WebGl2(gpu) => gpu.synced_scene(),
        }
    }
    fn synced_scene_and_bvh(&mut self) -> (&Scene, &SceneBvh) {
        let scene = match &mut self.backend {
            Backend::WebGpu { gpu, .. } => gpu.synced_scene(),
            #[cfg(feature = "webgl")]
            Backend::WebGl2(gpu) => gpu.synced_scene(),
        };
        if let Some(bvh) = &mut self.bvh {
            if self.bvh_tlas_dirty {
                bvh.rebuild_tlas(scene);
                self.bvh_tlas_dirty = false;
            }
        } else {
            self.bvh = Some(SceneBvh::build(scene));
            self.bvh_tlas_dirty = false;
        }
        (scene, self.bvh.as_ref().expect("bvh initialized"))
    }
    fn particle_eye(&self) -> glam::Vec3 {
        self.last_view
            .map_or(glam::Vec3::new(0.0, 1.5, 5.0), |(_, view)| view.eye())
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
        self.particles.clear();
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

fn pad_particle_vertices(vertices: &mut Vec<Vertex>, target_len: usize, origin: [f32; 3]) {
    if vertices.len() > target_len {
        vertices.truncate(target_len);
    } else if vertices.len() < target_len {
        vertices.resize(
            target_len,
            Vertex {
                position: origin,
                normal: [0.0, 0.0, 1.0],
                uv: [0.0, 0.0],
                color: [0.0; 4],
            },
        );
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
    /// Read names, rest rotations and humanoid bindings before mounting.
    /// # Errors
    /// Rejects unknown actors and models without a live rig.
    #[wasm_bindgen(js_name=rigInfo)]
    pub fn rig_info(&self, id: usize) -> Result<String, JsValue> {
        let rig = self.rig(id).ok_or_else(|| error("actor has no rig"))?;
        Ok(serde_json::json!({"names":rig.names(),"rotations":rig.rotations(),"humanoid":rig.humanoid()}).to_string())
    }
}
