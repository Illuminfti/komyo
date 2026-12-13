use crate::{
    Geometry, Instance, Material, Scene, Vertex, World, from_glb, from_streams,
    render::{Camera, Renderer, View, request_device},
    showcase_with_motion,
};
use wasm_bindgen::prelude::*;
use wgpu::{CurrentSurfaceTexture as Current, SurfaceConfiguration};

const TRANSFORM_CACHE_MAX_FLOATS: usize = 8192;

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
    pub fn mount(&mut self, world: World) -> Result<(), JsValue> {
        match &mut self.backend {
            Backend::WebGpu { gpu, .. } => gpu.mount(world).map_err(error)?,
            #[cfg(feature = "webgl")]
            Backend::WebGl2(gpu) => gpu.mount(world).map_err(error)?,
        }
        self.showcase_pending = false;
        self.transforms_cached = false;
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
        Ok(())
    }
    #[wasm_bindgen(js_name=setVertices)]
    pub fn set_vertices(&mut self, vertices: &js_sys::Float32Array) -> Result<(), JsValue> {
        let data = copy_f32(&mut self.scratch_f32, vertices);
        match &mut self.backend {
            Backend::WebGpu { gpu, .. } => gpu.set_vertices(data).map_err(error),
            #[cfg(feature = "webgl")]
            Backend::WebGl2(gpu) => gpu.set_vertices(data).map_err(error),
        }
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
    fn ensure_showcase(&mut self) -> Result<(), JsValue> {
        if self.showcase_pending {
            self.showcase()?;
        }
        Ok(())
    }
    pub(crate) fn load_scene(&mut self, scene: Scene) -> anyhow::Result<()> {
        match &mut self.backend {
            Backend::WebGpu { gpu, .. } => gpu.load(scene)?,
            #[cfg(feature = "webgl")]
            Backend::WebGl2(gpu) => gpu.load(scene)?,
        }
        self.showcase_pending = false;
        self.transforms_cached = false;
        Ok(())
    }
    pub(crate) fn apply_transforms(&mut self, matrices: &[f32]) -> anyhow::Result<()> {
        self.transforms_cached = false;
        match &mut self.backend {
            Backend::WebGpu { gpu, .. } => gpu.set_transforms(matrices),
            #[cfg(feature = "webgl")]
            Backend::WebGl2(gpu) => gpu.set_transforms(matrices),
        }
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
    /// Read names, rest rotations and humanoid bindings before mounting.
    /// # Errors
    /// Rejects unknown actors and models without a live rig.
    #[wasm_bindgen(js_name=rigInfo)]
    pub fn rig_info(&self, id: usize) -> Result<String, JsValue> {
        let rig = self.rig(id).ok_or_else(|| error("actor has no rig"))?;
        Ok(serde_json::json!({"names":rig.names(),"rotations":rig.rotations(),"humanoid":rig.humanoid()}).to_string())
    }
}
