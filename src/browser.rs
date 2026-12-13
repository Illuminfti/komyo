use crate::{
    World, from_glb, from_streams,
    render::{Camera, Renderer, View, request_device},
    showcase_with_motion,
};
use wasm_bindgen::prelude::*;
use wgpu::{CurrentSurfaceTexture as Current, SurfaceConfiguration};

fn error(e: impl std::fmt::Display) -> JsValue {
    JsValue::from_str(&e.to_string())
}

#[wasm_bindgen]
pub struct Viewer {
    gpu: Renderer,
    surface: wgpu::Surface<'static>,
    config: SurfaceConfiguration,
    backend: String,
}
#[wasm_bindgen]
impl Viewer {
    /// Prefer WebGPU and try WebGL 2 if compiled with the webgl feature.
    #[wasm_bindgen(js_name=create)]
    pub async fn create(canvas: web_sys::HtmlCanvasElement) -> Result<Viewer, JsValue> {
        std::panic::set_hook(Box::new(|p| web_sys::console::error_1(&error(p))));
        let width = canvas.width().max(1);
        let height = canvas.height().max(1);
        let instance = wgpu::util::new_instance_with_webgpu_detection(
            wgpu::InstanceDescriptor::new_without_display_handle(),
        )
        .await;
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
        let backend = match adapter.get_info().backend {
            wgpu::Backend::BrowserWebGpu => "WebGPU",
            wgpu::Backend::Gl => "WebGL 2",
            _ => "wgpu",
        }
        .to_owned();
        let (device, queue) = request_device(&adapter).await.map_err(error)?;
        let config = surface
            .get_default_config(&adapter, width, height)
            .ok_or_else(|| error("No compatible canvas format"))?;
        let (scene, animation) = showcase_with_motion();
        let mut gpu =
            Renderer::new(device, queue, config.format, [width, height], scene).map_err(error)?;
        gpu.animation(animation);
        surface.configure(gpu.device(), &config);
        Ok(Self {
            gpu,
            surface,
            config,
            backend,
        })
    }
    pub fn load(&mut self, bytes: &[u8]) -> Result<(), JsValue> {
        self.gpu
            .load(from_glb(bytes).map_err(error)?)
            .map_err(error)?;
        Ok(())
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
    pub fn set_pose(&mut self, rotations: &[f32]) -> Result<(), JsValue> {
        self.pose_actor(0, rotations)
    }
    /// Transfer a built world. The world handle is consumed.
    pub fn mount(&mut self, world: World) -> Result<(), JsValue> {
        self.gpu.mount(world).map_err(error)
    }
    #[wasm_bindgen(js_name=poseActor)]
    pub fn pose_actor(&mut self, id: usize, rotations: &[f32]) -> Result<(), JsValue> {
        self.gpu.pose_actor(id, rotations).map_err(error)
    }
    #[wasm_bindgen(js_name=moveActor)]
    pub fn move_actor(&mut self, id: usize, root: &[f32]) -> Result<(), JsValue> {
        self.gpu.move_actor(id, matrix(root)?).map_err(error)
    }
    pub fn showcase(&mut self) -> Result<(), JsValue> {
        let (scene, animation) = showcase_with_motion();
        self.gpu.load(scene).map_err(error)?;
        self.gpu.animation(animation);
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
        self.gpu
            .load(from_streams(layout, vertices, indices, rgba, matrices).map_err(error)?)
            .map_err(error)?;
        Ok(())
    }
    #[wasm_bindgen(js_name=setTransforms)]
    pub fn set_transforms(&mut self, matrices: &[f32]) -> Result<(), JsValue> {
        self.gpu.set_transforms(matrices).map_err(error)
    }
    #[wasm_bindgen(js_name=setVertices)]
    pub fn set_vertices(&mut self, vertices: &[f32]) -> Result<(), JsValue> {
        self.gpu.set_vertices(vertices).map_err(error)
    }
    #[wasm_bindgen(js_name=setMaterial)]
    pub fn set_material(&mut self, index: usize, json: &str) -> Result<(), JsValue> {
        let material = serde_json::from_str(json).map_err(error)?;
        self.gpu.set_material(index, material).map_err(error)
    }
    pub fn resize(&mut self, width: u32, height: u32) -> Result<(), JsValue> {
        self.gpu.resize([width, height]).map_err(error)?;
        self.config.width = width;
        self.config.height = height;
        self.surface.configure(self.gpu.device(), &self.config);
        Ok(())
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
        view: &[f32],
        seconds: f32,
        light: u32,
        wireframe: bool,
    ) -> Result<(), JsValue> {
        if view.len() != 19 || !seconds.is_finite() || light > 3 {
            return Err(error("expected 19 view floats, finite time and light 0..3"));
        }
        let view = View::new(
            glam::Mat4::from_cols_slice(&view[..16]),
            glam::Vec3::from_slice(&view[16..]),
        )
        .map_err(error)?;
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
    pub fn stats(&self) -> String {
        let scene = self.gpu.scene();
        serde_json::json!({"backend":self.backend,"paletteBytes":self.gpu.palette_bytes(),"instances":scene.instances.len(),"geometries":scene.geometries.len(),
            "triangles":self.gpu.triangles(),"materials":scene.materials.len(),"draws":self.gpu.draws(),"warnings":scene.warnings}).to_string()
    }
}

impl Viewer {
    pub(crate) fn renderer(&mut self) -> &mut Renderer {
        &mut self.gpu
    }
    fn present(&mut self, camera: Camera, seconds: f32, view: Option<View>) -> Result<(), JsValue> {
        for _ in 0..2 {
            match self.surface.get_current_texture() {
                Current::Success(frame) | Current::Suboptimal(frame) => {
                    self.gpu.render_from(
                        &frame
                            .texture
                            .create_view(&wgpu::TextureViewDescriptor::default()),
                        camera,
                        seconds,
                        view,
                    );
                    self.gpu.queue().present(frame);
                    return Ok(());
                }
                Current::Occluded | Current::Timeout => return Ok(()),
                Current::Outdated => self.surface.configure(self.gpu.device(), &self.config),
                Current::Validation | Current::Lost => {
                    return Err(error("Canvas lost. Recreate the viewer."));
                }
            }
        }
        Err(error("Canvas resize failed"))
    }
}

fn matrix(root: &[f32]) -> Result<glam::Mat4, JsValue> {
    if root.len() != 16 {
        return Err(error("expected a column-major 4x4 transform"));
    }
    Ok(glam::Mat4::from_cols_slice(root))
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
