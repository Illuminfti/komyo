use crate::{Geometry, Material, Scene, Texture};
use bytemuck::{Pod, Zeroable};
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
    pub wire: Buffer,
    pub count: u32,
}
impl Mesh {
    pub fn new(d: &Device, g: &Geometry) -> Self {
        let mut lines = Vec::with_capacity(g.indices.len() * 2);
        for tri in g.indices.chunks_exact(3) {
            let [first, second, third] = [tri[0], tri[1], tri[2]];
            lines.extend_from_slice(&[first, second, second, third, third, first]);
        }
        let buffer = |contents, usage| {
            d.create_buffer_init(&util::BufferInitDescriptor {
                label: None,
                contents,
                usage,
            })
        };
        Self {
            vertices: buffer(
                bytemuck::cast_slice(&g.vertices),
                BufferUsages::VERTEX | BufferUsages::COPY_DST,
            ),
            solid: buffer(bytemuck::cast_slice(&g.indices), BufferUsages::INDEX),
            wire: buffer(bytemuck::cast_slice(&lines), BufferUsages::INDEX),
            count: u32::try_from(g.indices.len()).expect("validated index budget"),
        }
    }
}

pub(super) fn uniform(d: &Device, size: usize) -> Buffer {
    d.create_buffer(&BufferDescriptor {
        label: None,
        size: size as u64,
        usage: BufferUsages::UNIFORM | BufferUsages::COPY_DST,
        mapped_at_creation: false,
    })
}

pub(super) fn uniform_entry() -> BindGroupLayoutEntry {
    BindGroupLayoutEntry {
        binding: 0,
        visibility: ShaderStages::VERTEX_FRAGMENT,
        ty: BindingType::Buffer {
            ty: BufferBindingType::Uniform,
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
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
fn upload_texture(d: &Device, q: &Queue, t: &Texture) -> TextureView {
    let size = Extent3d {
        width: t.width,
        height: t.height,
        depth_or_array_layers: 1,
    };
    let tex = d.create_texture(&TextureDescriptor {
        label: None,
        size,
        mip_level_count: 1,
        sample_count: 1,
        dimension: TextureDimension::D2,
        format: TextureFormat::Rgba8Unorm,
        usage: TextureUsages::COPY_DST | TextureUsages::TEXTURE_BINDING,
        view_formats: &[],
    });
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
    tex.create_view(&TextureViewDescriptor::default())
}
#[derive(Clone, Copy, Pod, Zeroable)]
#[repr(C)]
struct SurfaceParams {
    base: [f32; 4],
    emission: [f32; 4],
    options: [f32; 4],
    flags: [f32; 4],
    uv: [[f32; 4]; 8],
}
impl From<&Material> for SurfaceParams {
    fn from(m: &Material) -> Self {
        let mut uv = [[0.; 4]; 8];
        for (i, t) in m.maps().into_iter().enumerate() {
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
            uv,
        }
    }
}
pub(super) struct Surfaces {
    textures: Vec<TextureView>,
    sampler: Sampler,
    pub groups: Vec<BindGroup>,
}
impl Surfaces {
    pub fn new(d: &Device, q: &Queue, layout: &BindGroupLayout, scene: &Scene) -> Self {
        let mut textures: Vec<_> = scene
            .textures
            .iter()
            .map(|t| upload_texture(d, q, t))
            .collect();
        textures.push(upload_texture(
            d,
            q,
            &Texture {
                width: 1,
                height: 1,
                rgba: vec![255; 4],
            },
        ));
        let sampler = d.create_sampler(&SamplerDescriptor {
            address_mode_u: AddressMode::Repeat,
            address_mode_v: AddressMode::Repeat,
            mag_filter: FilterMode::Linear,
            min_filter: FilterMode::Linear,
            ..Default::default()
        });
        let mut s = Self {
            textures,
            sampler,
            groups: Vec::with_capacity(scene.materials.len()),
        };
        for m in &scene.materials {
            s.groups.push(s.make(d, layout, m));
        }
        s
    }
    pub fn make(&self, d: &Device, layout: &BindGroupLayout, m: &Material) -> BindGroup {
        let params = SurfaceParams::from(m);
        let b = d.create_buffer_init(&util::BufferInitDescriptor {
            label: None,
            contents: bytemuck::bytes_of(&params),
            usage: BufferUsages::UNIFORM,
        });
        let [color, normal, packed, emissive] = m.maps().map(|v| {
            BindingResource::TextureView(
                &self.textures[v.map_or(self.textures.len() - 1, |t| t.texture)],
            )
        });
        bind(
            d,
            layout,
            &[
                b.as_entire_binding(),
                BindingResource::Sampler(&self.sampler),
                color,
                normal,
                packed,
                emissive,
            ],
        )
    }
}
