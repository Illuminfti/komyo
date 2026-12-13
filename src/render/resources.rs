use crate::{
    EnvironmentConfig, Geometry, MAX_CLIP_PLANES, MAX_SCENE_LIGHTS, Material, SamplerFilter,
    SamplerWrap, Scene, Texture, TextureRef, TextureSampler, Vertex,
};
use bytemuck::{Pod, Zeroable};
use glam::{Mat4, Vec3};
use std::sync::OnceLock;
use wgpu::{
    AddressMode, BindGroup, BindGroupDescriptor, BindGroupEntry, BindGroupLayout,
    BindGroupLayoutDescriptor, BindGroupLayoutEntry, BindingResource, BindingType, Buffer,
    BufferBindingType, BufferDescriptor, BufferUsages, Device, Extent3d, FilterMode, Queue,
    Sampler, SamplerBindingType, SamplerDescriptor, ShaderStages, TexelCopyBufferLayout,
    TextureDescriptor, TextureDimension, TextureFormat, TextureSampleType, TextureUsages,
    TextureView, TextureViewDescriptor, TextureViewDimension, util, util::DeviceExt,
};

pub(super) struct Mesh {
    pub vertices: Buffer,
    pub solid: Buffer,
    pub format: wgpu::IndexFormat,
    wire: OnceLock<Buffer>,
    reordered_indices: Option<Vec<u32>>,
    pub count: u32,
    pub white: bool,
    pub reordered: bool,
}
impl Mesh {
    pub fn new(d: &Device, g: &Geometry) -> Self {
        let (solid, format) = index_buffer(d, &g.indices, g.vertices.len());
        Self {
            vertices: d.create_buffer_init(&util::BufferInitDescriptor {
                label: None,
                contents: bytemuck::cast_slice(&g.vertices),
                usage: BufferUsages::VERTEX | BufferUsages::COPY_DST,
            }),
            solid,
            format,
            wire: OnceLock::new(),
            reordered_indices: None,
            white: g
                .vertices
                .iter()
                .all(|v| v.color.map(f32::to_bits) == [1f32.to_bits(); 4]),
            count: u32::try_from(g.indices.len()).expect("validated index budget"),
            reordered: false,
        }
    }

    pub fn wire(&self, d: &Device, fallback_indices: &[u32]) -> &Buffer {
        self.wire.get_or_init(|| {
            let src = self
                .reordered_indices
                .as_deref()
                .unwrap_or(fallback_indices);
            build_wire_buffer(d, src)
        })
    }

    pub fn replace_reordered(
        &mut self,
        d: &Device,
        q: &Queue,
        vertices: &[Vertex],
        indices: &[u32],
    ) {
        q.write_buffer(&self.vertices, 0, bytemuck::cast_slice(vertices));
        let (solid, format) = index_buffer(d, indices, vertices.len());
        self.solid = solid;
        self.format = format;
        self.wire = OnceLock::new();
        self.reordered_indices = Some(indices.to_vec());
        self.reordered = true;
    }

    pub fn restore_indices(&mut self, d: &Device, g: &Geometry) {
        if self.reordered {
            let (solid, format) = index_buffer(d, &g.indices, g.vertices.len());
            self.solid = solid;
            self.format = format;
            self.wire = OnceLock::new();
            self.reordered_indices = None;
            self.reordered = false;
        }
    }
}

fn build_wire_buffer(d: &Device, indices: &[u32]) -> Buffer {
    let mut lines = Vec::with_capacity(indices.len() * 2);
    for tri in indices.chunks_exact(3) {
        let [first, second, third] = [tri[0], tri[1], tri[2]];
        lines.extend_from_slice(&[first, second, second, third, third, first]);
    }
    d.create_buffer_init(&util::BufferInitDescriptor {
        label: None,
        contents: bytemuck::cast_slice(&lines),
        usage: BufferUsages::INDEX,
    })
}

pub(super) fn uniform(d: &Device, size: usize) -> Buffer {
    d.create_buffer(&BufferDescriptor {
        label: None,
        size: size as u64,
        usage: BufferUsages::UNIFORM | BufferUsages::COPY_DST,
        mapped_at_creation: false,
    })
}

pub(super) fn uniform_entry_at(binding: u32, visibility: ShaderStages) -> BindGroupLayoutEntry {
    BindGroupLayoutEntry {
        binding,
        visibility,
        ty: BindingType::Buffer {
            ty: BufferBindingType::Uniform,
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

pub(super) fn uniform_entry() -> BindGroupLayoutEntry {
    uniform_entry_at(0, ShaderStages::VERTEX_FRAGMENT)
}
pub(super) fn texture_entry(binding: u32, shadow: bool) -> BindGroupLayoutEntry {
    let sample_type = if shadow {
        TextureSampleType::Depth
    } else {
        TextureSampleType::Float { filterable: true }
    };
    BindGroupLayoutEntry {
        binding,
        visibility: ShaderStages::FRAGMENT,
        ty: BindingType::Texture {
            sample_type,
            view_dimension: TextureViewDimension::D2,
            multisampled: false,
        },
        count: None,
    }
}
pub(super) fn unfilterable_texture_entry(binding: u32) -> BindGroupLayoutEntry {
    BindGroupLayoutEntry {
        binding,
        visibility: ShaderStages::FRAGMENT,
        ty: BindingType::Texture {
            sample_type: TextureSampleType::Float { filterable: false },
            view_dimension: TextureViewDimension::D2,
            multisampled: false,
        },
        count: None,
    }
}
pub(super) fn depth_msaa_entry(binding: u32) -> BindGroupLayoutEntry {
    BindGroupLayoutEntry {
        binding,
        visibility: ShaderStages::FRAGMENT,
        ty: BindingType::Texture {
            sample_type: TextureSampleType::Depth,
            view_dimension: TextureViewDimension::D2,
            multisampled: true,
        },
        count: None,
    }
}
pub(super) fn sampler_entry(binding: u32, shadow: bool) -> BindGroupLayoutEntry {
    let mode = if shadow {
        SamplerBindingType::Comparison
    } else {
        SamplerBindingType::Filtering
    };
    BindGroupLayoutEntry {
        binding,
        visibility: ShaderStages::FRAGMENT,
        ty: BindingType::Sampler(mode),
        count: None,
    }
}
pub(super) fn layout(d: &Device, entries: &[BindGroupLayoutEntry]) -> BindGroupLayout {
    d.create_bind_group_layout(&BindGroupLayoutDescriptor {
        label: None,
        entries,
    })
}
pub(super) fn bind(
    d: &Device,
    layout: &BindGroupLayout,
    resources: &[BindingResource],
) -> BindGroup {
    let entries: Vec<_> = resources
        .iter()
        .cloned()
        .enumerate()
        .map(|(i, resource)| BindGroupEntry {
            binding: u32::try_from(i).expect("fixed binding layout"),
            resource,
        })
        .collect();
    d.create_bind_group(&BindGroupDescriptor {
        label: None,
        layout,
        entries: &entries,
    })
}
pub(super) fn image_view(
    d: &Device,
    size: [u32; 2],
    format: TextureFormat,
    samples: u32,
    readable: bool,
) -> TextureView {
    let mut usage = TextureUsages::RENDER_ATTACHMENT;
    if readable {
        usage |= TextureUsages::TEXTURE_BINDING;
    }
    d.create_texture(&TextureDescriptor {
        label: None,
        size: Extent3d {
            width: size[0],
            height: size[1],
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: samples,
        dimension: TextureDimension::D2,
        format,
        usage,
        view_formats: &[],
    })
    .create_view(&TextureViewDescriptor::default())
}
struct UploadedTexture {
    texture: wgpu::Texture,
    view: TextureView,
    size: [u32; 2],
}

fn write_texture_data(q: &Queue, tex: &wgpu::Texture, t: &Texture) {
    let size = Extent3d {
        width: t.width,
        height: t.height,
        depth_or_array_layers: 1,
    };
    q.write_texture(
        tex.as_image_copy(),
        &t.rgba,
        TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(4 * t.width),
            rows_per_image: None,
        },
        size,
    );
}

fn upload_texture_owned(
    d: &Device,
    q: &Queue,
    t: &Texture,
    format: TextureFormat,
) -> UploadedTexture {
    let size = Extent3d {
        width: t.width,
        height: t.height,
        depth_or_array_layers: 1,
    };
    let texture = d.create_texture(&TextureDescriptor {
        label: None,
        size,
        mip_level_count: 1,
        sample_count: 1,
        dimension: TextureDimension::D2,
        format,
        usage: TextureUsages::COPY_DST | TextureUsages::TEXTURE_BINDING,
        view_formats: &[],
    });
    write_texture_data(q, &texture, t);
    let view = texture.create_view(&TextureViewDescriptor::default());
    UploadedTexture {
        texture,
        view,
        size: [t.width, t.height],
    }
}

fn upload_texture(d: &Device, q: &Queue, t: &Texture, format: TextureFormat) -> TextureView {
    upload_texture_owned(d, q, t, format).view
}
pub(super) fn black_view(d: &Device, q: &Queue) -> TextureView {
    let black = Texture {
        width: 1,
        height: 1,
        rgba: vec![0; 4],
    };
    upload_texture(d, q, &black, TextureFormat::Rgba8Unorm)
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable, PartialEq)]
pub(super) struct GpuLight {
    pub pos_kind: [f32; 4],
    pub dir_range: [f32; 4],
    pub color_intensity: [f32; 4],
    pub cone: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable, PartialEq)]
pub(super) struct EnvBlock {
    pub inv_vp: [[f32; 4]; 4],
    pub lighting: [f32; 4],
    pub ambient_sky: [f32; 4],
    pub ambient_ground: [f32; 4],
    pub fog_color_near: [f32; 4],
    pub fog_sky: [f32; 4],
    pub sky_color_exp: [f32; 4],
    pub sun_tonemap: [f32; 4],
    pub post_fx: [f32; 4],
    pub post_extra: [f32; 4],
    pub cam_right_shadow: [f32; 4],
    pub cam_up_fxaa: [f32; 4],
    pub ssao_dof: [f32; 4],
    pub grade_dof: [f32; 4],
    pub depth_flags: [f32; 4],
    pub hdr_env_params: [f32; 4],
    pub clip_info: [f32; 4],
    pub clip_planes: [[f32; 4]; MAX_CLIP_PLANES],
    pub lights: [GpuLight; MAX_SCENE_LIGHTS],
}

#[derive(Clone, Copy)]
pub(super) struct EnvPackOpts {
    pub has_bloom_tex: bool,
    pub has_depth_tex: bool,
    pub hdr_mode: f32,
    pub shadow_light_idx: f32,
    pub shadow_map_size: u32,
}

impl Default for EnvPackOpts {
    fn default() -> Self {
        Self {
            has_bloom_tex: false,
            has_depth_tex: false,
            hdr_mode: 0.0,
            shadow_light_idx: -1.0,
            shadow_map_size: 1024,
        }
    }
}

fn unproject(inv_vp: Mat4, ndc: Vec3) -> Option<Vec3> {
    let p = inv_vp * ndc.extend(1.0);
    if p.w.is_finite() && p.w.abs() > 1e-6 {
        let xyz = Vec3::new(p.x, p.y, p.z) / p.w;
        xyz.is_finite().then_some(xyz)
    } else {
        None
    }
}

fn camera_basis(inv_vp: Mat4) -> (Vec3, Vec3, Vec3) {
    let right = match (
        unproject(inv_vp, Vec3::new(-1.0, 0.0, 0.5)),
        unproject(inv_vp, Vec3::new(1.0, 0.0, 0.5)),
    ) {
        (Some(left), Some(right_pt)) => (right_pt - left).try_normalize().unwrap_or(Vec3::X),
        _ => Vec3::X,
    };
    let up_raw = match (
        unproject(inv_vp, Vec3::new(0.0, -1.0, 0.5)),
        unproject(inv_vp, Vec3::new(0.0, 1.0, 0.5)),
    ) {
        (Some(bottom), Some(top)) => (top - bottom).try_normalize().unwrap_or(Vec3::Y),
        _ => Vec3::Y,
    };
    let up = (up_raw - right * up_raw.dot(right))
        .try_normalize()
        .unwrap_or(Vec3::Y);
    let fwd = match (
        unproject(inv_vp, Vec3::new(0.0, 0.0, 0.25)),
        unproject(inv_vp, Vec3::new(0.0, 0.0, 0.75)),
    ) {
        (Some(near_pt), Some(far_pt)) => (far_pt - near_pt)
            .try_normalize()
            .unwrap_or_else(|| up.cross(right).try_normalize().unwrap_or(Vec3::NEG_Z)),
        _ => up.cross(right).try_normalize().unwrap_or(Vec3::NEG_Z),
    };
    (right, up, fwd)
}

fn pack_lights(env: &EnvironmentConfig) -> [GpuLight; MAX_SCENE_LIGHTS] {
    let mut lights = [GpuLight::zeroed(); MAX_SCENE_LIGHTS];
    for (dst, src) in lights.iter_mut().zip(&env.lights) {
        let dir = src.normalized_direction();
        *dst = GpuLight {
            pos_kind: [
                src.position[0],
                src.position[1],
                src.position[2],
                f32::from(src.kind as u8),
            ],
            dir_range: [dir[0], dir[1], dir[2], src.range],
            color_intensity: [
                src.color[0] * src.intensity,
                src.color[1] * src.intensity,
                src.color[2] * src.intensity,
                src.intensity,
            ],
            cone: [src.inner_cone.cos(), src.outer_cone.cos(), 0.0, 0.0],
        };
    }
    lights
}

fn vec4(rgb: [f32; 3], w: f32) -> [f32; 4] {
    [rgb[0], rgb[1], rgb[2], w]
}

fn pack_clip_planes(env: &EnvironmentConfig) -> (f32, [[f32; 4]; MAX_CLIP_PLANES]) {
    let count = env.clip_planes.len().min(MAX_CLIP_PLANES);
    let count_u8 = u8::try_from(count).expect("max 4 clip planes");
    let mut planes = [[0.0_f32; 4]; MAX_CLIP_PLANES];
    for (dst, src) in planes.iter_mut().zip(&env.clip_planes) {
        *dst = *src;
    }
    (f32::from(count_u8), planes)
}

impl EnvBlock {
    #[allow(clippy::cast_precision_loss)]
    pub fn from_env(env: &EnvironmentConfig, vp: Mat4, opts: EnvPackOpts) -> Self {
        let inv = vp.inverse();
        let inv_mat = if inv.is_finite() { inv } else { Mat4::IDENTITY };
        let (cam_right, cam_up, cam_fwd) = camera_basis(inv_mat);
        let count_u8 = u8::try_from(env.lights.len().min(MAX_SCENE_LIGHTS)).expect("max 16 lights");
        let use_env = !env.lights.is_empty()
            || env.ambient_intensity > 0.0
            || env.ibl_intensity > 0.0
            || opts.hdr_mode > 0.5;
        let sun = env.normalized_sun_direction();
        let (clip_count, clip_planes) = pack_clip_planes(env);
        let shadow_dim = if opts.shadow_map_size > 0 {
            opts.shadow_map_size
        } else {
            env.shadow_map_size
        };
        let inv_shadow = 1.0 / (shadow_dim.max(1) as f32);
        Self {
            inv_vp: inv_mat.to_cols_array_2d(),
            lighting: [
                f32::from(count_u8),
                f32::from(use_env),
                env.ibl_intensity,
                f32::from(env.ibl_preset),
            ],
            ambient_sky: vec4(env.ambient_sky, env.ambient_intensity),
            ambient_ground: vec4(env.ambient_ground, f32::from(env.fog_mode as u8)),
            fog_color_near: vec4(env.fog_color, env.fog_near),
            fog_sky: [
                env.fog_far,
                env.fog_density,
                env.fog_height_falloff,
                f32::from(env.sky_mode as u8),
            ],
            sky_color_exp: vec4(env.sky_color, env.exposure),
            sun_tonemap: vec4(sun, f32::from(env.tonemap as u8)),
            post_fx: [
                env.bloom_intensity,
                env.bloom_threshold,
                env.bloom_radius,
                env.vignette,
            ],
            post_extra: [
                env.chromatic_aberration,
                f32::from(env.is_legacy_default()),
                f32::from(env.needs_finish_pro()),
                f32::from(opts.has_bloom_tex),
            ],
            cam_right_shadow: [cam_right.x, cam_right.y, cam_right.z, env.shadow_softness],
            cam_up_fxaa: [cam_up.x, cam_up.y, cam_up.z, f32::from(env.fxaa)],
            ssao_dof: [
                env.ssao_intensity,
                env.ssao_radius,
                env.dof_focus,
                env.dof_aperture,
            ],
            grade_dof: [
                env.dof_max_blur,
                env.saturation,
                env.contrast,
                env.temperature,
            ],
            depth_flags: [
                cam_fwd.x,
                cam_fwd.y,
                cam_fwd.z,
                f32::from(opts.has_depth_tex),
            ],
            hdr_env_params: [
                opts.hdr_mode,
                env.hdr_env_intensity,
                env.hdr_env_rotation,
                opts.shadow_light_idx,
            ],
            clip_info: [clip_count, inv_shadow, 0.0, 0.0],
            clip_planes,
            lights: pack_lights(env),
        }
    }
}

#[derive(Clone, Copy, Pod, Zeroable)]
#[repr(C)]
struct SurfaceParams {
    base: [f32; 4],
    emission: [f32; 4],
    options: [f32; 4],
    flags: [f32; 4],
    physical: [f32; 4],
    sheen: [f32; 4],
    extra: [f32; 4],
    aniso_spec: [f32; 4],
    spec_color_att_dist: [f32; 4],
    attenuation_style: [f32; 4],
    stylized: [f32; 4],
    uv: [[f32; 4]; 10],
}
impl From<&Material> for SurfaceParams {
    fn from(m: &Material) -> Self {
        let mut uv = [[0.; 4]; 10];
        for (i, t) in m
            .maps()
            .into_iter()
            .chain(std::iter::once(m.occlusion))
            .enumerate()
        {
            let t = t.unwrap_or_default();
            let (s, c) = t.rotation.sin_cos();
            uv[i * 2] = [t.scale[0] * c, -t.scale[1] * s, t.offset[0], 0.];
            uv[i * 2 + 1] = [t.scale[0] * s, t.scale[1] * c, t.offset[1], 0.];
        }
        Self {
            base: m.base_color,
            emission: [m.emissive[0], m.emissive[1], m.emissive[2], m.normal_scale],
            options: [
                m.metallic,
                m.roughness,
                m.alpha_cutoff,
                if m.normal_map.is_some() { 1. } else { 0. },
            ],
            flags: [
                f32::from(m.unlit),
                f32::from(m.blend),
                f32::from(m.double_sided),
                0.,
            ],
            physical: [m.clearcoat, m.clearcoat_roughness, m.transmission, m.ior],
            sheen: [
                m.sheen_color[0],
                m.sheen_color[1],
                m.sheen_color[2],
                m.sheen_roughness,
            ],
            extra: [
                m.iridescence,
                m.occlusion_strength,
                f32::from(m.occlusion.is_some()),
                f32::from(m.has_physical()),
            ],
            aniso_spec: [
                m.anisotropy,
                m.anisotropy_rotation,
                m.specular_intensity,
                m.thickness,
            ],
            spec_color_att_dist: [
                m.specular_color[0],
                m.specular_color[1],
                m.specular_color[2],
                m.attenuation_distance,
            ],
            attenuation_style: [
                m.attenuation_color[0],
                m.attenuation_color[1],
                m.attenuation_color[2],
                f32::from(m.stylized_mode),
            ],
            stylized: [m.stylized_param, m.time_phase, 0.0, 0.0],
            uv,
        }
    }
}
pub(super) struct SurfaceGroups {
    pub full: BindGroup,
    pub base: Option<BindGroup>,
}

impl SurfaceGroups {
    pub fn select(&self, projected: bool) -> &BindGroup {
        if projected {
            self.base.as_ref().expect("projected material is unlit")
        } else {
            &self.full
        }
    }
}

struct SamplerCache {
    entries: [Option<Sampler>; 18],
}

impl SamplerCache {
    fn new(d: &Device) -> Self {
        let mut cache = Self {
            entries: std::array::from_fn(|_| None),
        };
        cache.ensure(d, TextureSampler::default());
        cache
    }

    fn key(s: TextureSampler) -> usize {
        let horiz = match s.wrap_u {
            SamplerWrap::Repeat => 0,
            SamplerWrap::ClampToEdge => 1,
            SamplerWrap::MirroredRepeat => 2,
        };
        let vert = match s.wrap_v {
            SamplerWrap::Repeat => 0,
            SamplerWrap::ClampToEdge => 1,
            SamplerWrap::MirroredRepeat => 2,
        };
        let filter = match s.filter {
            SamplerFilter::Linear => 0,
            SamplerFilter::Nearest => 1,
        };
        horiz * 6 + vert * 2 + filter
    }

    fn address(wrap: SamplerWrap) -> AddressMode {
        match wrap {
            SamplerWrap::Repeat => AddressMode::Repeat,
            SamplerWrap::ClampToEdge => AddressMode::ClampToEdge,
            SamplerWrap::MirroredRepeat => AddressMode::MirrorRepeat,
        }
    }

    fn filter(filter: SamplerFilter) -> FilterMode {
        match filter {
            SamplerFilter::Linear => FilterMode::Linear,
            SamplerFilter::Nearest => FilterMode::Nearest,
        }
    }

    fn ensure(&mut self, d: &Device, s: TextureSampler) {
        let idx = Self::key(s);
        if self.entries[idx].is_none() {
            let mode = Self::filter(s.filter);
            self.entries[idx] = Some(d.create_sampler(&SamplerDescriptor {
                address_mode_u: Self::address(s.wrap_u),
                address_mode_v: Self::address(s.wrap_v),
                mag_filter: mode,
                min_filter: mode,
                ..Default::default()
            }));
        }
    }

    fn get(&self, s: TextureSampler) -> &Sampler {
        self.entries[Self::key(s)]
            .as_ref()
            .expect("cached texture sampler")
    }
}

fn bind_sprite(
    d: &Device,
    layout: &BindGroupLayout,
    sampler: &Sampler,
    view: &TextureView,
) -> BindGroup {
    d.create_bind_group(&BindGroupDescriptor {
        label: Some("sprite texture"),
        layout,
        entries: &[
            BindGroupEntry {
                binding: 1,
                resource: BindingResource::Sampler(sampler),
            },
            BindGroupEntry {
                binding: 2,
                resource: BindingResource::TextureView(view),
            },
        ],
    })
}

fn material_uses_texture(m: &Material, index: usize) -> bool {
    m.maps()
        .into_iter()
        .chain(std::iter::once(m.occlusion))
        .flatten()
        .any(|t| t.texture == index)
}

#[derive(Default)]
struct TextureSlot {
    srgb: Option<UploadedTexture>,
    linear: Option<UploadedTexture>,
}

pub(super) struct Surfaces {
    slots: Vec<TextureSlot>,
    sprite_groups: Vec<Option<BindGroup>>,
    white_srgb: TextureView,
    white_linear: TextureView,
    white_sprite: BindGroup,
    samplers: SamplerCache,
    pub groups: Vec<SurfaceGroups>,
}
impl Surfaces {
    pub fn new(d: &Device, q: &Queue, layout: &MaterialLayout, scene: &Scene) -> Self {
        let white = Texture {
            width: 1,
            height: 1,
            rgba: vec![255; 4],
        };
        let white_srgb = upload_texture(d, q, &white, TextureFormat::Rgba8UnormSrgb);
        let white_linear = upload_texture(d, q, &white, TextureFormat::Rgba8Unorm);
        let samplers = SamplerCache::new(d);
        let white_sprite = bind_sprite(
            d,
            &layout.sprite,
            samplers.get(TextureSampler::default()),
            &white_srgb,
        );
        let mut slots = Vec::with_capacity(scene.textures.len());
        slots.resize_with(scene.textures.len(), TextureSlot::default);
        let mut sprite_groups = Vec::with_capacity(scene.textures.len());
        sprite_groups.resize_with(scene.textures.len(), || None);
        let mut s = Self {
            slots,
            sprite_groups,
            white_srgb,
            white_linear,
            white_sprite,
            samplers,
            groups: Vec::with_capacity(scene.materials.len()),
        };
        for m in &scene.materials {
            let group = s.make(d, q, layout, &scene.textures, &scene.texture_samplers, m);
            s.groups.push(group);
        }
        s
    }

    pub fn push_texture_slot(&mut self) {
        self.slots.push(TextureSlot::default());
        self.sprite_groups.push(None);
    }

    fn sampler_for(samplers: &[TextureSampler], map: Option<TextureRef>) -> TextureSampler {
        map.and_then(|t| samplers.get(t.texture).copied())
            .unwrap_or_default()
    }

    fn ensure_slot(&mut self, d: &Device, q: &Queue, tex: &Texture, index: usize, srgb: bool) {
        let slot = &mut self.slots[index];
        let entry = if srgb {
            &mut slot.srgb
        } else {
            &mut slot.linear
        };
        if entry.is_none() {
            let format = if srgb {
                TextureFormat::Rgba8UnormSrgb
            } else {
                TextureFormat::Rgba8Unorm
            };
            *entry = Some(upload_texture_owned(d, q, tex, format));
        }
    }

    pub fn ensure_env_view(
        &mut self,
        d: &Device,
        q: &Queue,
        scene: &Scene,
        index: usize,
        is_rgbm: bool,
    ) {
        self.ensure_slot(d, q, &scene.textures[index], index, !is_rgbm);
    }

    pub fn env_view(&self, index: usize, is_rgbm: bool) -> Option<&TextureView> {
        let slot = self.slots.get(index)?;
        if is_rgbm {
            slot.linear.as_ref().map(|u| &u.view)
        } else {
            slot.srgb.as_ref().map(|u| &u.view)
        }
    }

    pub fn ensure_sprite_group(
        &mut self,
        d: &Device,
        q: &Queue,
        layout: &MaterialLayout,
        scene: &Scene,
        index: usize,
    ) {
        if self.sprite_groups[index].is_some() {
            return;
        }
        let tex_sampler = scene.texture_sampler(index);
        self.samplers.ensure(d, tex_sampler);
        self.ensure_slot(d, q, &scene.textures[index], index, true);
        let view = &self.slots[index]
            .srgb
            .as_ref()
            .expect("uploaded sprite texture")
            .view;
        let sampler = self.samplers.get(tex_sampler);
        self.sprite_groups[index] = Some(bind_sprite(d, &layout.sprite, sampler, view));
    }

    pub fn sprite_group(&self, texture: Option<usize>) -> &BindGroup {
        texture
            .and_then(|idx| self.sprite_groups.get(idx))
            .and_then(Option::as_ref)
            .unwrap_or(&self.white_sprite)
    }

    /// Update an uploaded texture slot in place when dimensions match, or recreate its GPU
    /// textures and dependent bind groups when resized. Returns `true` if recreated.
    pub fn update_texture(
        &mut self,
        d: &Device,
        q: &Queue,
        layout: &MaterialLayout,
        scene: &Scene,
        index: usize,
    ) -> bool {
        let tex = &scene.textures[index];
        let new_size = [tex.width, tex.height];
        let mut recreated = false;
        let slot = &mut self.slots[index];
        if let Some(up) = &mut slot.srgb {
            if up.size == new_size {
                write_texture_data(q, &up.texture, tex);
            } else {
                *up = upload_texture_owned(d, q, tex, TextureFormat::Rgba8UnormSrgb);
                recreated = true;
            }
        }
        if let Some(up) = &mut slot.linear {
            if up.size == new_size {
                write_texture_data(q, &up.texture, tex);
            } else {
                *up = upload_texture_owned(d, q, tex, TextureFormat::Rgba8Unorm);
                recreated = true;
            }
        }
        if recreated {
            if self.sprite_groups[index].is_some() {
                self.sprite_groups[index] = None;
                self.ensure_sprite_group(d, q, layout, scene, index);
            }
            for (mat_idx, mat) in scene.materials.iter().enumerate() {
                if material_uses_texture(mat, index) {
                    let group =
                        self.make(d, q, layout, &scene.textures, &scene.texture_samplers, mat);
                    self.groups[mat_idx] = group;
                }
            }
        }
        recreated
    }

    pub fn make(
        &mut self,
        device: &Device,
        queue: &Queue,
        layout: &MaterialLayout,
        textures: &[Texture],
        texture_samplers: &[TextureSampler],
        material: &Material,
    ) -> SurfaceGroups {
        let params = SurfaceParams::from(material);
        let buf = device.create_buffer_init(&util::BufferInitDescriptor {
            label: None,
            contents: bytemuck::bytes_of(&params),
            usage: BufferUsages::UNIFORM,
        });
        for (idx, map) in material
            .maps()
            .into_iter()
            .chain(std::iter::once(material.occlusion))
            .enumerate()
        {
            let ts = Self::sampler_for(texture_samplers, map);
            self.samplers.ensure(device, ts);
            if let Some(tex_ref) = map {
                let srgb = matches!(idx, 0 | 3);
                self.ensure_slot(
                    device,
                    queue,
                    &textures[tex_ref.texture],
                    tex_ref.texture,
                    srgb,
                );
            }
        }
        let view = |map: Option<TextureRef>, srgb: bool| {
            let tex_view = match map {
                Some(tex_ref) => {
                    let slot = &self.slots[tex_ref.texture];
                    if srgb {
                        slot.srgb.as_ref().map(|u| &u.view)
                    } else {
                        slot.linear.as_ref().map(|u| &u.view)
                    }
                    .expect("uploaded texture slot")
                }
                None => {
                    if srgb {
                        &self.white_srgb
                    } else {
                        &self.white_linear
                    }
                }
            };
            BindingResource::TextureView(tex_view)
        };
        let sampler = |map: Option<TextureRef>| {
            BindingResource::Sampler(self.samplers.get(Self::sampler_for(texture_samplers, map)))
        };
        let entries = [
            buf.as_entire_binding(),
            sampler(material.base_map),
            view(material.base_map, true),
            view(material.normal_map, false),
            view(material.mr_map, false),
            view(material.emissive_map, true),
            view(material.occlusion, false),
            sampler(material.normal_map),
            sampler(material.mr_map),
            sampler(material.emissive_map),
            sampler(material.occlusion),
        ];
        SurfaceGroups {
            full: bind(device, &layout.full, &entries),
            base: material
                .unlit
                .then(|| bind(device, &layout.base, &entries[..3])),
        }
    }
}

pub(super) struct MaterialLayout {
    pub full: BindGroupLayout,
    pub base: BindGroupLayout,
    pub sprite: BindGroupLayout,
}

pub(super) fn material_layout(d: &Device) -> MaterialLayout {
    let entries = [
        uniform_entry(),
        sampler_entry(1, false),
        texture_entry(2, false),
        texture_entry(3, false),
        texture_entry(4, false),
        texture_entry(5, false),
        texture_entry(6, false),
        sampler_entry(7, false),
        sampler_entry(8, false),
        sampler_entry(9, false),
        sampler_entry(10, false),
    ];
    MaterialLayout {
        full: layout(d, &entries),
        base: layout(d, &entries[..3]),
        sprite: layout(d, &entries[1..3]),
    }
}

pub(super) fn skin_layout(d: &Device) -> BindGroupLayout {
    let vertex_only = |binding| BindGroupLayoutEntry {
        binding,
        visibility: ShaderStages::VERTEX,
        ..uniform_entry()
    };
    layout(d, &[uniform_entry(), vertex_only(1), vertex_only(2)])
}

pub(super) fn index_buffer(
    d: &Device,
    indices: &[u32],
    count: usize,
) -> (Buffer, wgpu::IndexFormat) {
    let upload = |contents: &[u8]| {
        d.create_buffer_init(&util::BufferInitDescriptor {
            label: None,
            contents,
            usage: BufferUsages::INDEX,
        })
    };
    if compact_indices(count) {
        let compact: Vec<_> = indices
            .iter()
            .map(|&i| u16::try_from(i).expect("validated index"))
            .collect();
        (
            upload(bytemuck::cast_slice(&compact)),
            wgpu::IndexFormat::Uint16,
        )
    } else {
        (
            upload(bytemuck::cast_slice(indices)),
            wgpu::IndexFormat::Uint32,
        )
    }
}

// WebGL 2 reserves 0xffff for primitive restart, even for triangle lists.
// Keep the highest possible vertex index strictly below that sentinel.
fn compact_indices(vertex_count: usize) -> bool {
    u16::try_from(vertex_count).is_ok()
}

#[test]
fn webgl_restart_index_uses_a_wider_buffer() {
    assert!(compact_indices(65_535));
    assert!(!compact_indices(65_536));
}

#[test]
fn uniform_block_layouts_are_16_byte_aligned() {
    assert_eq!(size_of::<GpuLight>(), 64);
    assert_eq!(size_of::<EnvBlock>(), 1408);
    assert_eq!(size_of::<SurfaceParams>(), 336);
    assert_eq!(size_of::<EnvBlock>() % 16, 0);
    assert_eq!(size_of::<SurfaceParams>() % 16, 0);
    let env = EnvironmentConfig::default();
    let vp = Mat4::perspective_rh(0.8, 1.5, 0.1, 100.0)
        * Mat4::look_at_rh(Vec3::new(0.0, 2.0, 6.0), Vec3::ZERO, Vec3::Y);
    let block = EnvBlock::from_env(&env, vp, EnvPackOpts::default());
    assert_eq!(block.lighting[0].to_bits(), 0.0_f32.to_bits());
    assert_eq!(block.lighting[1].to_bits(), 0.0_f32.to_bits());
    assert_eq!(block.post_extra[1].to_bits(), 1.0_f32.to_bits());
    assert_eq!(block.post_extra[2].to_bits(), 0.0_f32.to_bits());
    assert_eq!(block.cam_right_shadow[3].to_bits(), 0.0_f32.to_bits());
    assert_eq!(block.cam_up_fxaa[3].to_bits(), 0.0_f32.to_bits());
    assert_eq!(block.depth_flags[3].to_bits(), 0.0_f32.to_bits());
    assert_eq!(block.hdr_env_params[0].to_bits(), 0.0_f32.to_bits());
    assert_eq!(block.clip_info[0].to_bits(), 0.0_f32.to_bits());
    let right = Vec3::from_slice(&block.cam_right_shadow[..3]);
    let up = Vec3::from_slice(&block.cam_up_fxaa[..3]);
    let fwd = Vec3::from_slice(&block.depth_flags[..3]);
    assert!((right.length() - 1.0).abs() < 1e-4);
    assert!((up.length() - 1.0).abs() < 1e-4);
    assert!((fwd.length() - 1.0).abs() < 1e-4);
    assert!(right.dot(Vec3::X) > 0.99);
    assert!(right.dot(up).abs() < 1e-4);
    assert!(fwd.dot((Vec3::ZERO - Vec3::new(0.0, 2.0, 6.0)).normalize()) > 0.99);
}
