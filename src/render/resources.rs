use super::plan::Pose;
use crate::{
    CompressedTexture, CompressedTextureFormat, CullMode, EnvironmentConfig, Geometry,
    MAX_CLIP_PLANES, MAX_SCENE_LIGHTS, MORPH_PAIR_VEC4S, Material, MorphTargetData,
    RenderTargetDesc, RenderTargetFormat, SamplerFilter, SamplerWrap, Scene, TILE_GRID_X,
    TILE_GRID_Y, Texture, Texture3D, Texture3DFormat, TextureRef, TextureSampler, Vertex,
    build_tile_light_grid, pack_sparse_morph_weights,
};
use anyhow::{Result, ensure};
use bytemuck::{Pod, Zeroable};
use glam::{Mat4, Vec3};
use std::collections::HashSet;
use std::sync::OnceLock;
use wgpu::{
    AddressMode, BindGroup, BindGroupDescriptor, BindGroupEntry, BindGroupLayout,
    BindGroupLayoutDescriptor, BindGroupLayoutEntry, BindingResource, BindingType, Buffer,
    BufferBindingType, BufferDescriptor, BufferUsages, Device, Extent3d, FilterMode, Queue,
    Sampler, SamplerBindingType, SamplerDescriptor, ShaderStages, TexelCopyBufferLayout,
    TextureDescriptor, TextureDimension, TextureFormat, TextureSampleType, TextureUsages,
    TextureView, TextureViewDescriptor, TextureViewDimension, util, util::DeviceExt,
};

pub(super) const MEGA_BATCH_MIN_GEOMS: usize = 8;
const MAX_MEGA_VERTICES: usize = 2_000_000;
const MAX_MEGA_INDICES: usize = 6_000_000;

pub(super) struct Mesh {
    pub vertices: Buffer,
    pub solid: Buffer,
    pub format: wgpu::IndexFormat,
    wire: OnceLock<Buffer>,
    reordered_indices: Option<Vec<u32>>,
    pub count: u32,
    pub draw_start: u32,
    pub draw_count: u32,
    pub white: bool,
    pub reordered: bool,
}
impl Mesh {
    pub fn new(d: &Device, g: &Geometry) -> Self {
        let (solid, format) = index_buffer(d, &g.indices, g.vertices.len());
        let count = u32::try_from(g.indices.len()).expect("validated index budget");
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
            count,
            draw_start: 0,
            draw_count: count,
            reordered: false,
        }
    }

    pub fn update_indices(&mut self, d: &Device, indices: &[u32], vert_count: usize) {
        let (solid, format) = index_buffer(d, indices, vert_count);
        let count = u32::try_from(indices.len()).expect("validated index budget");
        self.solid = solid;
        self.format = format;
        self.wire = OnceLock::new();
        self.reordered_indices = None;
        self.reordered = false;
        self.count = count;
        if self.draw_start >= count {
            self.draw_start = 0;
            self.draw_count = count;
        } else if self.draw_start.saturating_add(self.draw_count) > count {
            self.draw_count = count - self.draw_start;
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

pub(super) fn storage_ro_entry(binding: u32, visibility: ShaderStages) -> BindGroupLayoutEntry {
    BindGroupLayoutEntry {
        binding,
        visibility,
        ty: BindingType::Buffer {
            ty: BufferBindingType::Storage { read_only: true },
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

pub(super) fn storage_rw_entry(binding: u32, visibility: ShaderStages) -> BindGroupLayoutEntry {
    BindGroupLayoutEntry {
        binding,
        visibility,
        ty: BindingType::Buffer {
            ty: BufferBindingType::Storage { read_only: false },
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

pub(super) fn texture_array_entry(binding: u32) -> BindGroupLayoutEntry {
    BindGroupLayoutEntry {
        binding,
        visibility: ShaderStages::FRAGMENT,
        ty: BindingType::Texture {
            sample_type: TextureSampleType::Float { filterable: true },
            view_dimension: TextureViewDimension::D2Array,
            multisampled: false,
        },
        count: None,
    }
}

pub(super) fn texture_3d_entry(binding: u32) -> BindGroupLayoutEntry {
    BindGroupLayoutEntry {
        binding,
        visibility: ShaderStages::FRAGMENT,
        ty: BindingType::Texture {
            sample_type: TextureSampleType::Float { filterable: true },
            view_dimension: TextureViewDimension::D3,
            multisampled: false,
        },
        count: None,
    }
}

pub(super) fn raw_shader_layout(d: &Device) -> BindGroupLayout {
    layout(
        d,
        &[
            uniform_entry(),
            sampler_entry(1, false),
            texture_entry(2, false),
            texture_entry(3, false),
            texture_entry(4, false),
            texture_entry(5, false),
            sampler_entry(6, false),
            texture_3d_entry(7),
            texture_entry(8, false),
            texture_entry(9, false),
            texture_entry(10, false),
            texture_entry(11, false),
        ],
    )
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

pub(super) struct UserRenderTarget {
    pub desc: RenderTargetDesc,
    pub width: u32,
    pub height: u32,
    pub format: TextureFormat,
    pub has_depth: bool,
    #[allow(dead_code)]
    pub has_stencil: bool,
    #[allow(dead_code)]
    pub samples: u32,
    #[allow(dead_code)]
    pub mipmaps: bool,
    #[allow(dead_code)]
    pub color_tex: wgpu::Texture,
    pub color_view: TextureView,
    #[allow(dead_code)]
    pub extra_color_texs: Vec<wgpu::Texture>,
    pub extra_color_views: Vec<TextureView>,
    pub msaa_view: TextureView,
    pub depth_msaa_view: TextureView,
    #[allow(dead_code)]
    pub depth_resolved_tex: Option<wgpu::Texture>,
    pub depth_resolved_view: Option<TextureView>,
    pub depth_resolve_group: Option<BindGroup>,
    pub scratch_resolved_view: Option<TextureView>,
    pub copy_group: Option<BindGroup>,
}

fn map_rt_format(fmt: RenderTargetFormat, is_gl: bool) -> TextureFormat {
    match fmt {
        RenderTargetFormat::Rgba8Unorm => TextureFormat::Rgba8Unorm,
        RenderTargetFormat::Rgba16Float => TextureFormat::Rgba16Float,
        RenderTargetFormat::Rgba32Float => {
            if is_gl {
                TextureFormat::Rgba16Float
            } else {
                TextureFormat::Rgba32Float
            }
        }
        RenderTargetFormat::Rg32Float => {
            if is_gl {
                TextureFormat::Rgba16Float
            } else {
                TextureFormat::Rg32Float
            }
        }
        RenderTargetFormat::R8Unorm => TextureFormat::R8Unorm,
        RenderTargetFormat::R16Float => TextureFormat::R16Float,
        RenderTargetFormat::Rg16Float => TextureFormat::Rg16Float,
        RenderTargetFormat::Rgba32Uint => TextureFormat::Rgba32Uint,
    }
}

impl UserRenderTarget {
    /// Allocate a user offscreen render target with 4x MSAA scene rendering support and
    /// optional resolved `R32Float` depth texture, MRT attachments, and stencil.
    ///
    /// # Errors
    /// Rejects invalid dimensions or targets exceeding the device 2D texture limit.
    #[allow(clippy::too_many_lines)]
    pub fn new(
        d: &Device,
        desc: &RenderTargetDesc,
        depth_resolve_layout: &BindGroupLayout,
    ) -> Result<Self> {
        desc.validate()?;
        let max_dim = d.limits().max_texture_dimension_2d.min(4096);
        ensure!(
            desc.width <= max_dim && desc.height <= max_dim,
            "render target exceeds device texture dimension limit"
        );
        let is_gl = d.adapter_info().backend == wgpu::Backend::Gl;
        let effective = desc.effective_formats();
        let format = map_rt_format(effective[0], is_gl);
        let msaa_color = if is_gl {
            TextureFormat::Rgba8Unorm
        } else {
            TextureFormat::Rgba16Float
        };
        let size = Extent3d {
            width: desc.width,
            height: desc.height,
            depth_or_array_layers: 1,
        };
        let color_tex = d.create_texture(&TextureDescriptor {
            label: Some("user render target color"),
            size,
            mip_level_count: 1,
            sample_count: 1,
            dimension: TextureDimension::D2,
            format,
            usage: TextureUsages::RENDER_ATTACHMENT
                | TextureUsages::TEXTURE_BINDING
                | TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let color_view = color_tex.create_view(&TextureViewDescriptor::default());
        let mut extra_color_texs = Vec::new();
        let mut extra_color_views = Vec::new();
        for &extra_fmt in effective.iter().skip(1) {
            let wf = map_rt_format(extra_fmt, is_gl);
            let tex = d.create_texture(&TextureDescriptor {
                label: Some("user render target mrt color"),
                size,
                mip_level_count: 1,
                sample_count: 1,
                dimension: TextureDimension::D2,
                format: wf,
                usage: TextureUsages::RENDER_ATTACHMENT
                    | TextureUsages::TEXTURE_BINDING
                    | TextureUsages::COPY_SRC,
                view_formats: &[],
            });
            let view = tex.create_view(&TextureViewDescriptor::default());
            extra_color_texs.push(tex);
            extra_color_views.push(view);
        }
        let msaa_view = image_view(d, [desc.width, desc.height], msaa_color, 4, false);
        let scratch_resolved_view = (format != msaa_color && format != TextureFormat::Rgba32Uint)
            .then(|| image_view(d, [desc.width, desc.height], msaa_color, 1, true));
        let depth_resolve_supported = !is_gl;
        let depth_msaa_view = image_view(
            d,
            [desc.width, desc.height],
            TextureFormat::Depth24Plus,
            4,
            desc.depth && depth_resolve_supported,
        );
        let (depth_resolved_tex, depth_resolved_view, depth_resolve_group) =
            if desc.depth && depth_resolve_supported {
                let d_tex = d.create_texture(&TextureDescriptor {
                    label: Some("user render target depth resolved"),
                    size,
                    mip_level_count: 1,
                    sample_count: 1,
                    dimension: TextureDimension::D2,
                    format: TextureFormat::R32Float,
                    usage: TextureUsages::RENDER_ATTACHMENT | TextureUsages::TEXTURE_BINDING,
                    view_formats: &[],
                });
                let d_view = d_tex.create_view(&TextureViewDescriptor::default());
                let d_group = bind(
                    d,
                    depth_resolve_layout,
                    &[BindingResource::TextureView(&depth_msaa_view)],
                );
                (Some(d_tex), Some(d_view), Some(d_group))
            } else {
                (None, None, None)
            };
        Ok(Self {
            desc: desc.clone(),
            width: desc.width,
            height: desc.height,
            format,
            has_depth: desc.depth,
            has_stencil: desc.stencil,
            samples: desc.samples,
            mipmaps: desc.mipmaps,
            color_tex,
            color_view,
            extra_color_texs,
            extra_color_views,
            msaa_view,
            depth_msaa_view,
            depth_resolved_tex,
            depth_resolved_view,
            depth_resolve_group,
            scratch_resolved_view,
            copy_group: None,
        })
    }

    pub fn ensure_copy_group(
        &mut self,
        d: &Device,
        copy_layout: &BindGroupLayout,
        sampler: &Sampler,
    ) {
        if self.copy_group.is_none()
            && let Some(scratch) = &self.scratch_resolved_view
        {
            self.copy_group = Some(bind(
                d,
                copy_layout,
                &[
                    BindingResource::TextureView(scratch),
                    BindingResource::Sampler(sampler),
                ],
            ));
        }
    }
}

struct UploadedTexture {
    texture: wgpu::Texture,
    view: TextureView,
    size: [u32; 2],
    render_target: bool,
    compressed: bool,
}

fn map_compressed_format(
    d: &Device,
    format: CompressedTextureFormat,
    srgb: bool,
) -> Option<TextureFormat> {
    let features = d.features();
    match format {
        CompressedTextureFormat::Bc1Rgba => features
            .contains(wgpu::Features::TEXTURE_COMPRESSION_BC)
            .then_some(if srgb {
                TextureFormat::Bc1RgbaUnormSrgb
            } else {
                TextureFormat::Bc1RgbaUnorm
            }),
        CompressedTextureFormat::Bc3Rgba => features
            .contains(wgpu::Features::TEXTURE_COMPRESSION_BC)
            .then_some(if srgb {
                TextureFormat::Bc3RgbaUnormSrgb
            } else {
                TextureFormat::Bc3RgbaUnorm
            }),
        CompressedTextureFormat::Bc7Rgba => features
            .contains(wgpu::Features::TEXTURE_COMPRESSION_BC)
            .then_some(if srgb {
                TextureFormat::Bc7RgbaUnormSrgb
            } else {
                TextureFormat::Bc7RgbaUnorm
            }),
        CompressedTextureFormat::Etc2Rgb8 => features
            .contains(wgpu::Features::TEXTURE_COMPRESSION_ETC2)
            .then_some(if srgb {
                TextureFormat::Etc2Rgb8UnormSrgb
            } else {
                TextureFormat::Etc2Rgb8Unorm
            }),
        CompressedTextureFormat::Etc2Rgba8 => features
            .contains(wgpu::Features::TEXTURE_COMPRESSION_ETC2)
            .then_some(if srgb {
                TextureFormat::Etc2Rgba8UnormSrgb
            } else {
                TextureFormat::Etc2Rgba8Unorm
            }),
        CompressedTextureFormat::Astc4x4Rgba => features
            .contains(wgpu::Features::TEXTURE_COMPRESSION_ASTC)
            .then_some(TextureFormat::Astc {
                block: wgpu::AstcBlock::B4x4,
                channel: if srgb {
                    wgpu::AstcChannel::UnormSrgb
                } else {
                    wgpu::AstcChannel::Unorm
                },
            }),
        CompressedTextureFormat::Rgba8Unorm
        | CompressedTextureFormat::Rgba16Float
        | CompressedTextureFormat::BasisUastc
        | CompressedTextureFormat::BasisEtc1s
        | CompressedTextureFormat::BasisEtc1sRgba => None,
    }
}

fn upload_compressed_texture_owned(
    d: &Device,
    q: &Queue,
    ct: &CompressedTexture,
    gpu_format: TextureFormat,
) -> UploadedTexture {
    let base_extent = Extent3d {
        width: ct.width,
        height: ct.height,
        depth_or_array_layers: 1,
    };
    let max_mips = base_extent.max_mips(TextureDimension::D2);
    let mip_count = u32::try_from(ct.levels.len())
        .unwrap_or(1)
        .clamp(1, max_mips);
    let texture = d.create_texture(&TextureDescriptor {
        label: Some("ktx2 compressed texture"),
        size: base_extent,
        mip_level_count: mip_count,
        sample_count: 1,
        dimension: TextureDimension::D2,
        format: gpu_format,
        usage: TextureUsages::COPY_DST | TextureUsages::TEXTURE_BINDING,
        view_formats: &[],
    });
    let (bw, bh) = ct.format.block_dims();
    let bytes_per_block = u32::try_from(ct.format.bytes_per_block()).unwrap_or(16);
    for (lvl_idx, lvl) in ct.levels.iter().take(mip_count as usize).enumerate() {
        let mip_level = u32::try_from(lvl_idx).unwrap_or(0);
        let logical_size = Extent3d {
            width: (ct.width >> mip_level).max(1),
            height: (ct.height >> mip_level).max(1),
            depth_or_array_layers: 1,
        };
        let copy_size = logical_size.physical_size(gpu_format);
        let blocks_x = copy_size.width / bw;
        let blocks_y = copy_size.height / bh;
        let bytes_per_row = blocks_x * bytes_per_block;
        let needed = (bytes_per_row as usize).saturating_mul(blocks_y as usize);
        let slice = &lvl.bytes[..needed.min(lvl.bytes.len())];
        q.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &texture,
                mip_level,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            slice,
            TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(bytes_per_row),
                rows_per_image: Some(blocks_y),
            },
            copy_size,
        );
    }
    let view = texture.create_view(&TextureViewDescriptor::default());
    UploadedTexture {
        texture,
        view,
        size: [ct.width, ct.height],
        render_target: false,
        compressed: true,
    }
}

fn upload_slot_texture(
    d: &Device,
    q: &Queue,
    tex: &Texture,
    compressed: Option<&CompressedTexture>,
    srgb: bool,
) -> UploadedTexture {
    if let Some(ct) = compressed {
        let features = d.features();
        let has_bc = features.contains(wgpu::Features::TEXTURE_COMPRESSION_BC);
        let has_etc = features.contains(wgpu::Features::TEXTURE_COMPRESSION_ETC2);
        let transcoded = if ct.format.is_basis_universal() {
            ct.choose_basis_target(srgb, has_bc, has_bc, has_bc, has_etc)
                .and_then(|dst| ct.transcode_basis(dst))
        } else {
            None
        };
        let upload_ct = transcoded.as_ref().unwrap_or(ct);
        if let Some(gpu_format) = map_compressed_format(d, upload_ct.format, srgb) {
            let (bw, bh) = upload_ct.format.block_dims();
            let base_extent = Extent3d {
                width: upload_ct.width,
                height: upload_ct.height,
                depth_or_array_layers: 1,
            };
            let max_mips = base_extent.max_mips(TextureDimension::D2) as usize;
            let mip_count = upload_ct.levels.len().min(max_mips);
            let mips_valid = mip_count > 0
                && upload_ct.width.is_multiple_of(bw)
                && upload_ct.height.is_multiple_of(bh)
                && upload_ct
                    .levels
                    .iter()
                    .take(mip_count)
                    .enumerate()
                    .all(|(i, lvl)| {
                        let lw = (upload_ct.width >> i).max(1);
                        let lh = (upload_ct.height >> i).max(1);
                        lvl.bytes.len() >= upload_ct.format.expected_level_bytes(lw, lh)
                    });
            if mips_valid {
                return upload_compressed_texture_owned(d, q, upload_ct, gpu_format);
            }
        }
    }
    let fallback_format = if srgb {
        TextureFormat::Rgba8UnormSrgb
    } else {
        TextureFormat::Rgba8Unorm
    };
    let expected_rgba = (tex.width as usize)
        .saturating_mul(tex.height as usize)
        .saturating_mul(4);
    if tex.rgba.len() == expected_rgba {
        upload_texture_owned(d, q, tex, fallback_format)
    } else if let Some(ct) = compressed {
        let decoded = Texture {
            width: ct.width,
            height: ct.height,
            rgba: ct.decode_level0_rgba8(),
        };
        upload_texture_owned(d, q, &decoded, fallback_format)
    } else {
        upload_texture_owned(d, q, tex, fallback_format)
    }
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
        render_target: false,
        compressed: false,
    }
}

fn create_render_target_texture(
    d: &Device,
    width: u32,
    height: u32,
    format: TextureFormat,
) -> UploadedTexture {
    let texture = d.create_texture(&TextureDescriptor {
        label: Some("rtt texture"),
        size: Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: TextureDimension::D2,
        format,
        usage: TextureUsages::RENDER_ATTACHMENT
            | TextureUsages::TEXTURE_BINDING
            | TextureUsages::COPY_DST,
        view_formats: &[],
    });
    let view = texture.create_view(&TextureViewDescriptor::default());
    UploadedTexture {
        texture,
        view,
        size: [width, height],
        render_target: true,
        compressed: false,
    }
}

pub(super) fn upload_rgbm_view(d: &Device, q: &Queue, t: &Texture) -> TextureView {
    upload_texture_owned(d, q, t, TextureFormat::Rgba8Unorm).view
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

#[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
fn f32_to_f16(val: f32) -> u16 {
    let bits = val.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff).cast_signed();
    let frac = bits & 0x007f_ffff;
    if exp == 0xff {
        let nan_bit = if frac != 0 { 0x0200_u16 } else { 0 };
        return sign | 0x7c00 | nan_bit;
    }
    let new_exp = exp - 127 + 15;
    if new_exp >= 31 {
        return sign | 0x7c00;
    }
    if new_exp <= 0 {
        if new_exp < -10 {
            return sign;
        }
        let shift = (14 - new_exp) as u32;
        let mant = (frac | 0x0080_0000) >> shift;
        return sign | (mant as u16);
    }
    let rounded = frac + 0x0000_1000;
    if rounded >= 0x0080_0000 {
        let inc_exp = new_exp + 1;
        if inc_exp >= 31 {
            return sign | 0x7c00;
        }
        return sign | ((inc_exp as u16) << 10);
    }
    sign | ((new_exp as u16) << 10) | ((rounded >> 13) as u16)
}

pub(super) struct Texture3DGpu {
    #[allow(dead_code)]
    pub texture: wgpu::Texture,
    pub view: TextureView,
    pub sampler: Sampler,
    #[allow(dead_code)]
    pub dims: [u32; 3],
    #[allow(dead_code)]
    pub format: Texture3DFormat,
}

impl Texture3DGpu {
    pub fn new(d: &Device, q: &Queue, t: &Texture3D) -> Self {
        let (gpu_format, bpp, owned_buf): (TextureFormat, u32, Option<Vec<u8>>) = match t.format {
            Texture3DFormat::Rgba8Unorm => (TextureFormat::Rgba8Unorm, 4, None),
            Texture3DFormat::Rgba16Float => (TextureFormat::Rgba16Float, 8, None),
            Texture3DFormat::Rg32Float => {
                if d.features().contains(wgpu::Features::FLOAT32_FILTERABLE) {
                    (TextureFormat::Rg32Float, 8, None)
                } else {
                    // Convert RG32F to filterable RG16F so Linear ClampToEdge works on every WebGPU device.
                    let mut half = Vec::with_capacity(t.data.len() / 2);
                    for chunk in t.data.chunks_exact(4) {
                        let f = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
                        half.extend_from_slice(&f32_to_f16(f).to_le_bytes());
                    }
                    (TextureFormat::Rg16Float, 4, Some(half))
                }
            }
        };
        let size = Extent3d {
            width: t.width,
            height: t.height,
            depth_or_array_layers: t.depth,
        };
        let texture = d.create_texture(&TextureDescriptor {
            label: Some("texture 3d"),
            size,
            mip_level_count: 1,
            sample_count: 1,
            dimension: TextureDimension::D3,
            format: gpu_format,
            usage: TextureUsages::COPY_DST | TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        let bytes = owned_buf.as_deref().unwrap_or(&t.data);
        q.write_texture(
            texture.as_image_copy(),
            bytes,
            TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(t.width * bpp),
                rows_per_image: Some(t.height),
            },
            size,
        );
        let view = texture.create_view(&TextureViewDescriptor {
            dimension: Some(TextureViewDimension::D3),
            ..Default::default()
        });
        let sampler = d.create_sampler(&SamplerDescriptor {
            label: Some("texture 3d linear clamp"),
            address_mode_u: AddressMode::ClampToEdge,
            address_mode_v: AddressMode::ClampToEdge,
            address_mode_w: AddressMode::ClampToEdge,
            mag_filter: FilterMode::Linear,
            min_filter: FilterMode::Linear,
            ..Default::default()
        });
        Self {
            texture,
            view,
            sampler,
            dims: [t.width, t.height, t.depth],
            format: t.format,
        }
    }

    pub fn dummy(d: &Device, q: &Queue) -> Self {
        let tex = Texture3D::new(
            1,
            1,
            1,
            Texture3DFormat::Rgba8Unorm,
            vec![255, 255, 255, 255],
        );
        Self::new(d, q, &tex)
    }
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable, PartialEq)]
pub(super) struct GpuLight {
    pub pos_kind: [f32; 4],
    pub dir_range: [f32; 4],
    pub color_intensity: [f32; 4],
    pub cone_area: [f32; 4],
    pub area_right: [f32; 4],
    pub area_up: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable, PartialEq)]
pub(super) struct LightCluster {
    pub lights: [GpuLight; MAX_SCENE_LIGHTS],
    pub tile_masks: [[u32; 4]; TILE_GRID_X * TILE_GRID_Y],
}

impl LightCluster {
    pub fn from_env(env: &EnvironmentConfig, view: Mat4, proj: Mat4) -> Self {
        let mut lights = [GpuLight::zeroed(); MAX_SCENE_LIGHTS];
        for (dst, src) in lights.iter_mut().zip(&env.lights) {
            let dir = src.normalized_direction();
            let right = src.normalized_area_right();
            let up = src.normalized_area_up();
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
                cone_area: [
                    src.inner_cone.cos(),
                    src.outer_cone.cos(),
                    src.area_width,
                    src.area_height,
                ],
                area_right: [right[0], right[1], right[2], 0.0],
                area_up: [up[0], up[1], up[2], 0.0],
            };
        }
        let tile_masks = if env.lights.len() > 8 {
            build_tile_light_grid(&env.lights, view, proj).masks
        } else {
            [[0; 4]; TILE_GRID_X * TILE_GRID_Y]
        };
        Self { lights, tile_masks }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable, PartialEq)]
pub(super) struct EnvBlock {
    pub inv_vp: [[f32; 4]; 4],
    pub csm_vp: [[[f32; 4]; 4]; 3],
    pub sh9: [[f32; 4]; 9],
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
    pub csm_splits: [f32; 4],
    pub point_shadow_pos_range: [f32; 4],
    pub point_shadow_meta: [f32; 4],
    pub pmrem_info: [f32; 4],
    pub post_ksl_p0: [f32; 4],
    pub post_ksl_p1: [f32; 4],
    pub clip_planes: [[f32; 4]; MAX_CLIP_PLANES],
}

#[derive(Clone, Copy)]
#[allow(clippy::struct_excessive_bools)]
pub(super) struct EnvPackOpts {
    pub has_bloom_tex: bool,
    pub has_depth_tex: bool,
    pub hdr_mode: f32,
    pub shadow_light_idx: f32,
    pub shadow_map_size: u32,
    pub time_sec: f32,
    pub has_custom_post: bool,
    pub csm_vp: [[[f32; 4]; 4]; 3],
    pub csm_splits: [f32; 4],
    pub point_shadow_pos_range: [f32; 4],
    pub point_shadow_idx: f32,
    pub point_shadow_near: f32,
    pub sh9: [[f32; 3]; 9],
    pub pmrem_mip_count: u32,
    pub pmrem_band_h: u32,
    pub pmrem_active: bool,
    pub gpu_probe_diffuse: bool,
}

impl Default for EnvPackOpts {
    fn default() -> Self {
        let ident = Mat4::IDENTITY.to_cols_array_2d();
        Self {
            has_bloom_tex: false,
            has_depth_tex: false,
            hdr_mode: 0.0,
            shadow_light_idx: -1.0,
            shadow_map_size: 1024,
            time_sec: 0.0,
            has_custom_post: false,
            csm_vp: [ident; 3],
            csm_splits: [0.0, 0.0, 0.0, 1.0],
            point_shadow_pos_range: [0.0, 0.0, 0.0, 10.0],
            point_shadow_idx: -1.0,
            point_shadow_near: 0.05,
            sh9: [[0.0; 3]; 9],
            pmrem_mip_count: 1,
            pmrem_band_h: 1,
            pmrem_active: false,
            gpu_probe_diffuse: false,
        }
    }
}

pub(super) fn unproject(inv_vp: Mat4, ndc: Vec3) -> Option<Vec3> {
    let p = inv_vp * ndc.extend(1.0);
    if p.w.is_finite() && p.w.abs() > 1e-6 {
        let xyz = Vec3::new(p.x, p.y, p.z) / p.w;
        xyz.is_finite().then_some(xyz)
    } else {
        None
    }
}

pub(super) fn camera_basis(inv_vp: Mat4) -> (Vec3, Vec3, Vec3) {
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
    #[allow(clippy::cast_precision_loss, clippy::too_many_lines)]
    pub fn from_env(env: &EnvironmentConfig, vp: Mat4, opts: &EnvPackOpts) -> Self {
        let inv = vp.inverse();
        let inv_mat = if inv.is_finite() { inv } else { Mat4::IDENTITY };
        let (cam_right, cam_up, cam_fwd) = camera_basis(inv_mat);
        let count_u8 =
            u8::try_from(env.lights.len().min(MAX_SCENE_LIGHTS)).expect("max 128 lights");
        let use_env = !env.lights.is_empty()
            || env.ambient_intensity > 0.0
            || env.ibl_intensity > 0.0
            || opts.hdr_mode > 0.5
            || opts.pmrem_active;
        let sun = env.normalized_sun_direction();
        let (clip_count, clip_planes) = pack_clip_planes(env);
        let shadow_dim = if opts.shadow_map_size > 0 {
            opts.shadow_map_size
        } else {
            env.shadow_map_size
        };
        let inv_shadow = 1.0 / (shadow_dim.max(1) as f32);
        let sh9 = std::array::from_fn(|i| [opts.sh9[i][0], opts.sh9[i][1], opts.sh9[i][2], 0.0]);
        let needs_pro = env.needs_finish_pro() || opts.has_custom_post;
        Self {
            inv_vp: inv_mat.to_cols_array_2d(),
            csm_vp: opts.csm_vp,
            sh9,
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
                f32::from(env.is_legacy_default() && !opts.has_custom_post && !opts.pmrem_active),
                f32::from(needs_pro),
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
            clip_info: [
                clip_count,
                inv_shadow,
                opts.time_sec,
                f32::from(opts.has_custom_post),
            ],
            csm_splits: opts.csm_splits,
            point_shadow_pos_range: opts.point_shadow_pos_range,
            point_shadow_meta: [
                opts.point_shadow_idx,
                opts.point_shadow_near,
                env.ssr_intensity,
                env.ssr_max_steps as f32,
            ],
            pmrem_info: [
                opts.pmrem_mip_count.max(1) as f32,
                opts.pmrem_band_h.max(1) as f32,
                f32::from(opts.pmrem_active),
                f32::from(opts.gpu_probe_diffuse),
            ],
            post_ksl_p0: [0.0; 4],
            post_ksl_p1: [0.0; 4],
            clip_planes,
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
    custom_p0: [f32; 4],
    custom_p1: [f32; 4],
    uv: [[f32; 4]; 10],
}
fn pack_stylized_params(m: &Material) -> (f32, f32, f32, [f32; 4], [f32; 4]) {
    if let Some(mt) = m.mtoon
        && m.custom_shader.is_none()
    {
        (
            5.0_f32,
            mt.shading_toony,
            mt.rim_lift,
            [
                mt.shade_color[0],
                mt.shade_color[1],
                mt.shade_color[2],
                mt.shading_shift,
            ],
            [
                mt.rim_color[0],
                mt.rim_color[1],
                mt.rim_color[2],
                mt.rim_fresnel_power,
            ],
        )
    } else {
        (
            f32::from(m.stylized_mode),
            0.0,
            0.0,
            [
                m.custom_params[0],
                m.custom_params[1],
                m.custom_params[2],
                m.custom_params[3],
            ],
            [
                m.custom_params[4],
                m.custom_params[5],
                m.custom_params[6],
                m.custom_params[7],
            ],
        )
    }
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
        let cull = m.effective_cull_mode();
        let (stylized_mode, stylized_z, stylized_w, custom_p0, custom_p1) = pack_stylized_params(m);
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
                f32::from(m.is_blended()),
                f32::from(cull == CullMode::None),
                f32::from(cull == CullMode::Front),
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
                stylized_mode,
            ],
            stylized: [m.stylized_param, m.time_phase, stylized_z, stylized_w],
            custom_p0,
            custom_p1,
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

pub(super) fn material_uses_texture(m: &Material, index: usize) -> bool {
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
    pub textures_3d: Vec<Texture3DGpu>,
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
        let textures_3d = scene
            .textures_3d
            .iter()
            .map(|tex| Texture3DGpu::new(d, q, tex))
            .collect();
        let mut s = Self {
            slots,
            sprite_groups,
            white_srgb,
            white_linear,
            white_sprite,
            samplers,
            textures_3d,
            groups: Vec::with_capacity(scene.materials.len()),
        };
        for m in &scene.materials {
            let group = s.make(d, q, layout, scene, m);
            s.groups.push(group);
        }
        s
    }

    pub fn push_texture_3d(&mut self, d: &Device, q: &Queue, tex: &Texture3D) {
        self.textures_3d.push(Texture3DGpu::new(d, q, tex));
    }

    pub fn texture_3d(&self, index: usize) -> Option<&Texture3DGpu> {
        self.textures_3d.get(index)
    }

    pub fn ensure_srgb_view(
        &mut self,
        d: &Device,
        q: &Queue,
        scene: &Scene,
        index: usize,
    ) -> Option<&TextureView> {
        if index >= scene.textures.len() || index >= self.slots.len() {
            return None;
        }
        self.ensure_slot(
            d,
            q,
            &scene.textures[index],
            scene.compressed_texture_for(index),
            index,
            true,
        );
        self.slots[index].srgb.as_ref().map(|u| &u.view)
    }

    pub fn upload_compressed_slot(&mut self, d: &Device, q: &Queue, scene: &Scene, index: usize) {
        if index >= scene.textures.len() || index >= self.slots.len() {
            return;
        }
        let ct = scene.compressed_texture_for(index);
        let srgb = ct.is_none_or(|c| c.srgb);
        self.ensure_slot(d, q, &scene.textures[index], ct, index, srgb);
    }

    #[cfg(all(test, not(target_arch = "wasm32")))]
    pub fn has_uploaded_texture(&self, index: usize) -> bool {
        self.slots
            .get(index)
            .is_some_and(|s| s.srgb.is_some() || s.linear.is_some())
    }

    pub fn push_texture_slot(&mut self) {
        self.slots.push(TextureSlot::default());
        self.sprite_groups.push(None);
    }

    pub fn push_material(
        &mut self,
        d: &Device,
        q: &Queue,
        layout: &MaterialLayout,
        scene: &Scene,
        material: &Material,
    ) {
        let group = self.make(d, q, layout, scene, material);
        self.groups.push(group);
    }

    pub fn install_probe_linear_texture(
        &mut self,
        index: usize,
        texture: wgpu::Texture,
        size: [u32; 2],
    ) {
        let view = texture.create_view(&TextureViewDescriptor::default());
        self.slots[index].linear = Some(UploadedTexture {
            texture,
            view,
            size,
            render_target: true,
            compressed: false,
        });
    }

    /// Ensure texture slot `index` has an `Rgba8UnormSrgb` render-target texture of
    /// `[width, height]`. Rebuilds dependent material and sprite bind groups when
    /// recreated. Returns the `TextureView` to render into.
    pub fn ensure_render_target(
        &mut self,
        d: &Device,
        q: &Queue,
        layout: &MaterialLayout,
        scene: &Scene,
        index: usize,
        target_size: [u32; 2],
    ) -> bool {
        let needs_create = self.slots[index]
            .srgb
            .as_ref()
            .is_none_or(|up| !up.render_target || up.size != target_size);
        if needs_create {
            self.slots[index].srgb = Some(create_render_target_texture(
                d,
                target_size[0],
                target_size[1],
                TextureFormat::Rgba8UnormSrgb,
            ));
            if self.sprite_groups[index].is_some() {
                self.sprite_groups[index] = None;
                self.ensure_sprite_group(d, q, layout, scene, index);
            }
            for (mat_idx, mat) in scene.materials.iter().enumerate() {
                if material_uses_texture(mat, index) {
                    let group = self.make(d, q, layout, scene, mat);
                    self.groups[mat_idx] = group;
                }
            }
        }
        needs_create
    }

    pub fn srgb_view(&self, index: usize) -> Option<&TextureView> {
        self.slots.get(index)?.srgb.as_ref().map(|u| &u.view)
    }

    fn sampler_for(samplers: &[TextureSampler], map: Option<TextureRef>) -> TextureSampler {
        map.and_then(|t| samplers.get(t.texture).copied())
            .unwrap_or_default()
    }

    fn ensure_slot(
        &mut self,
        d: &Device,
        q: &Queue,
        tex: &Texture,
        compressed: Option<&CompressedTexture>,
        index: usize,
        srgb: bool,
    ) {
        let slot = &mut self.slots[index];
        let entry = if srgb {
            &mut slot.srgb
        } else {
            &mut slot.linear
        };
        if entry.is_none() {
            *entry = Some(upload_slot_texture(d, q, tex, compressed, srgb));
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
        self.ensure_slot(
            d,
            q,
            &scene.textures[index],
            scene.compressed_texture_for(index),
            index,
            !is_rgbm,
        );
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
        self.ensure_slot(
            d,
            q,
            &scene.textures[index],
            scene.compressed_texture_for(index),
            index,
            true,
        );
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
            if up.size == new_size && !up.compressed {
                write_texture_data(q, &up.texture, tex);
            } else {
                *up = upload_texture_owned(d, q, tex, TextureFormat::Rgba8UnormSrgb);
                recreated = true;
            }
        }
        if let Some(up) = &mut slot.linear {
            if up.size == new_size && !up.compressed {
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
                    let group = self.make(d, q, layout, scene, mat);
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
        scene: &Scene,
        material: &Material,
    ) -> SurfaceGroups {
        let textures = &scene.textures;
        let texture_samplers = &scene.texture_samplers;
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
                    scene.compressed_texture_for(tex_ref.texture),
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

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub(super) struct MorphParams {
    pub pairs: [[f32; 4]; MORPH_PAIR_VEC4S],
    pub counts: [u32; 4],
}

impl MorphParams {
    pub fn new(
        weights: &[f32],
        vertex_count: usize,
        target_count: usize,
        has_normals: bool,
    ) -> Self {
        let (pairs, active_count) = pack_sparse_morph_weights(weights, target_count);
        Self {
            pairs,
            counts: [
                u32::try_from(vertex_count).unwrap_or(0),
                active_count,
                u32::from(has_normals),
                u32::try_from(target_count).unwrap_or(0),
            ],
        }
    }
}

pub(super) struct MorphGpu {
    pub params: Buffer,
    pub group: BindGroup,
    pub vertex_count: usize,
    pub target_count: usize,
    pub has_normals: bool,
}

impl MorphGpu {
    pub fn new(
        d: &Device,
        morph_layout: &BindGroupLayout,
        data: &MorphTargetData,
        vertex_count: usize,
        new_to_old: Option<&[usize]>,
    ) -> Self {
        let permuted;
        let src = if let Some(map) = new_to_old {
            permuted = data.reordered(map, vertex_count);
            &permuted
        } else {
            data
        };
        let out_vertex_count = new_to_old.map_or(vertex_count, <[usize]>::len);
        let has_normals = !src.normal_deltas.is_empty();
        let mut packed: Vec<[f32; 4]> =
            Vec::with_capacity(src.position_deltas.len() + src.normal_deltas.len() + 1);
        for &dp in src.position_deltas.iter() {
            packed.push([dp[0], dp[1], dp[2], 0.0]);
        }
        for &dn in src.normal_deltas.iter() {
            packed.push([dn[0], dn[1], dn[2], 0.0]);
        }
        if packed.is_empty() {
            packed.push([0.0; 4]);
        }
        let deltas = d.create_buffer_init(&util::BufferInitDescriptor {
            label: Some("morph deltas"),
            contents: bytemuck::cast_slice(&packed),
            usage: BufferUsages::STORAGE,
        });
        let init_params = MorphParams::new(
            &src.weights,
            out_vertex_count,
            src.target_count,
            has_normals,
        );
        let params = d.create_buffer_init(&util::BufferInitDescriptor {
            label: Some("morph params"),
            contents: bytemuck::bytes_of(&init_params),
            usage: BufferUsages::UNIFORM | BufferUsages::COPY_DST,
        });
        let group = bind(
            d,
            morph_layout,
            &[deltas.as_entire_binding(), params.as_entire_binding()],
        );
        Self {
            params,
            group,
            vertex_count: out_vertex_count,
            target_count: src.target_count,
            has_normals,
        }
    }

    pub fn write_weights(&self, q: &Queue, weights: &[f32]) {
        let p = MorphParams::new(
            weights,
            self.vertex_count,
            self.target_count,
            self.has_normals,
        );
        q.write_buffer(&self.params, 0, bytemuck::bytes_of(&p));
    }
}

pub(super) fn morph_layout(d: &Device) -> BindGroupLayout {
    layout(
        d,
        &[
            storage_ro_entry(0, ShaderStages::VERTEX),
            uniform_entry_at(1, ShaderStages::VERTEX),
        ],
    )
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub(super) struct MegaVertex {
    pub position: [f32; 3],
    pub normal: [f32; 3],
    pub uv: [f32; 2],
    pub color: [f32; 4],
    pub draw_id: u32,
}

pub(super) struct MegaBatch {
    pub material: usize,
    pub vertices: Buffer,
    pub indices: Buffer,
    pub index_count: u32,
    pub poses_buf: Buffer,
    pub pose_group: BindGroup,
    pub instances: Vec<usize>,
    pub has_lit: bool,
}

#[derive(Default)]
pub(super) struct BatchArena {
    pub batches: Vec<MegaBatch>,
    pub covered_material: Vec<bool>,
    pub poses_dirty: bool,
}

fn build_material_mega_batch(
    d: &Device,
    mega_layout: &BindGroupLayout,
    scene: &Scene,
    mat_idx: usize,
    inst_list: Vec<usize>,
) -> Option<MegaBatch> {
    let distinct_geoms: HashSet<usize> = inst_list
        .iter()
        .map(|&idx| scene.instances[idx].geometry)
        .collect();
    if distinct_geoms.len() < MEGA_BATCH_MIN_GEOMS {
        return None;
    }
    let total_verts: usize = inst_list
        .iter()
        .map(|&idx| {
            scene.geometries[scene.instances[idx].geometry]
                .vertices
                .len()
        })
        .sum();
    let total_indices: usize = inst_list
        .iter()
        .map(|&idx| {
            scene.geometries[scene.instances[idx].geometry]
                .indices
                .len()
        })
        .sum();
    if total_verts == 0
        || total_indices == 0
        || total_verts > MAX_MEGA_VERTICES
        || total_indices > MAX_MEGA_INDICES
    {
        return None;
    }

    let mut verts = Vec::with_capacity(total_verts);
    let mut indices = Vec::with_capacity(total_indices);
    let mut poses = Vec::with_capacity(inst_list.len());
    for (draw_slot, &inst_idx) in inst_list.iter().enumerate() {
        let inst = &scene.instances[inst_idx];
        let geom = &scene.geometries[inst.geometry];
        let base_vert = u32::try_from(verts.len()).expect("mega vertex budget");
        let draw_id = u32::try_from(draw_slot).expect("mega draw budget");
        for v in &geom.vertices {
            verts.push(MegaVertex {
                position: v.position,
                normal: v.normal,
                uv: v.uv,
                color: v.color,
                draw_id,
            });
        }
        indices.extend(geom.indices.iter().map(|&idx| idx + base_vert));
        poses.push(Pose::from_lit_with_front(inst.transform).0);
    }

    let vertices = d.create_buffer_init(&util::BufferInitDescriptor {
        label: Some("mega vertices"),
        contents: bytemuck::cast_slice(&verts),
        usage: BufferUsages::VERTEX,
    });
    let indices_buf = d.create_buffer_init(&util::BufferInitDescriptor {
        label: Some("mega indices"),
        contents: bytemuck::cast_slice(&indices),
        usage: BufferUsages::INDEX,
    });
    let poses_buf = d.create_buffer_init(&util::BufferInitDescriptor {
        label: Some("mega poses"),
        contents: bytemuck::cast_slice(&poses),
        usage: BufferUsages::STORAGE | BufferUsages::COPY_DST,
    });
    let pose_group = d.create_bind_group(&BindGroupDescriptor {
        label: Some("mega poses"),
        layout: mega_layout,
        entries: &[BindGroupEntry {
            binding: 2,
            resource: poses_buf.as_entire_binding(),
        }],
    });
    Some(MegaBatch {
        material: mat_idx,
        vertices,
        indices: indices_buf,
        index_count: u32::try_from(indices.len()).expect("mega index budget"),
        poses_buf,
        pose_group,
        instances: inst_list,
        has_lit: !scene.materials[mat_idx].unlit,
    })
}

impl BatchArena {
    pub fn build(
        d: &Device,
        mega_layout: &BindGroupLayout,
        scene: &Scene,
        skinned_geoms: &[bool],
    ) -> Self {
        let mut covered_material = vec![false; scene.materials.len()];
        if d.limits().max_storage_buffers_per_shader_stage == 0
            || scene.instances.len() < MEGA_BATCH_MIN_GEOMS
            || scene.has_custom_instance_states()
            || scene.environment.active_layer_mask != u32::MAX
            || scene.environment.override_material.is_some()
        {
            return Self {
                batches: Vec::new(),
                covered_material,
                poses_dirty: false,
            };
        }
        let mut by_mat: Vec<Vec<usize>> = vec![Vec::new(); scene.materials.len()];
        let mut disqualified = vec![false; scene.materials.len()];
        for (inst_idx, inst) in scene.instances.iter().enumerate() {
            let mat = &scene.materials[inst.material];
            let is_skinned = skinned_geoms.get(inst.geometry).copied().unwrap_or(false);
            let is_morphed = scene.morph_targets_for(inst.geometry).is_some();
            let has_custom_attrs = scene
                .geometry_custom_attrs
                .get(inst.geometry)
                .is_some_and(|a| !a.is_empty());
            if mat.is_blended()
                || mat.transmission > 0.01
                || mat.custom_shader.is_some()
                || mat.raw_shader.is_some()
                || mat.has_custom_pipeline_state()
                || is_skinned
                || is_morphed
                || has_custom_attrs
            {
                disqualified[inst.material] = true;
                continue;
            }
            by_mat[inst.material].push(inst_idx);
        }

        let mut batches = Vec::new();
        for (mat_idx, inst_list) in by_mat.into_iter().enumerate() {
            if disqualified[mat_idx] || inst_list.len() < MEGA_BATCH_MIN_GEOMS {
                continue;
            }
            if let Some(batch) =
                build_material_mega_batch(d, mega_layout, scene, mat_idx, inst_list)
            {
                covered_material[mat_idx] = true;
                batches.push(batch);
            }
        }

        Self {
            batches,
            covered_material,
            poses_dirty: false,
        }
    }

    pub fn covers_material(&self, mat: usize) -> bool {
        self.covered_material.get(mat).copied().unwrap_or(false)
    }

    pub fn covers_geometry(&self, scene: &Scene, geom_idx: usize) -> bool {
        self.batches.iter().any(|b| {
            b.instances
                .iter()
                .any(|&inst_idx| scene.instances[inst_idx].geometry == geom_idx)
        })
    }

    pub fn clear(&mut self) {
        self.batches.clear();
        self.covered_material.fill(false);
        self.poses_dirty = false;
    }

    pub fn sync_poses(&mut self, q: &Queue, scene: &Scene) {
        if !self.poses_dirty || self.batches.is_empty() {
            return;
        }
        let mut scratch = Vec::new();
        for batch in &self.batches {
            scratch.clear();
            scratch.reserve(batch.instances.len());
            for &inst_idx in &batch.instances {
                scratch.push(Pose::from_lit_with_front(scene.instances[inst_idx].transform).0);
            }
            q.write_buffer(&batch.poses_buf, 0, bytemuck::cast_slice(&scratch));
        }
        self.poses_dirty = false;
    }
}

pub(super) fn mega_layout(d: &Device) -> BindGroupLayout {
    layout(d, &[storage_ro_entry(2, ShaderStages::VERTEX)])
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
    assert_eq!(size_of::<GpuLight>(), 96);
    assert_eq!(size_of::<LightCluster>(), 15_360);
    assert_eq!(size_of::<EnvBlock>(), 816);
    assert_eq!(size_of::<SurfaceParams>(), 368);
    assert_eq!(size_of::<MorphParams>(), 272);
    assert_eq!(size_of::<MegaVertex>(), 52);
    assert_eq!(size_of::<LightCluster>() % 16, 0);
    assert_eq!(size_of::<EnvBlock>() % 16, 0);
    assert_eq!(size_of::<SurfaceParams>() % 16, 0);
    assert_eq!(size_of::<MorphParams>() % 16, 0);
    let env = EnvironmentConfig::default();
    let vp = Mat4::perspective_rh(0.8, 1.5, 0.1, 100.0)
        * Mat4::look_at_rh(Vec3::new(0.0, 2.0, 6.0), Vec3::ZERO, Vec3::Y);
    let block = EnvBlock::from_env(&env, vp, &EnvPackOpts::default());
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

#[test]
fn surface_params_packs_mtoon_and_cull_blend_flags() {
    use crate::{BlendMode, MToonParams};

    let m = Material {
        cull_mode: CullMode::Front,
        blend_mode: BlendMode::Additive,
        mtoon: Some(MToonParams {
            shade_color: [0.3, 0.25, 0.4],
            shading_shift: -0.15,
            shading_toony: 0.85,
            rim_color: [0.9, 0.7, 0.5],
            rim_fresnel_power: 4.0,
            rim_lift: 0.1,
            ..MToonParams::default()
        }),
        ..Material::default()
    };
    let p = SurfaceParams::from(&m);
    assert_eq!(p.flags[1].to_bits(), 1.0_f32.to_bits());
    assert_eq!(p.flags[2].to_bits(), 0.0_f32.to_bits());
    assert_eq!(p.flags[3].to_bits(), 1.0_f32.to_bits());
    assert_eq!(p.attenuation_style[3].to_bits(), 5.0_f32.to_bits());
    assert_eq!(p.stylized[2].to_bits(), 0.85_f32.to_bits());
    assert_eq!(p.stylized[3].to_bits(), 0.1_f32.to_bits());
    assert_eq!(
        p.custom_p0.map(f32::to_bits),
        [0.3_f32, 0.25, 0.4, -0.15].map(f32::to_bits)
    );
    assert_eq!(
        p.custom_p1.map(f32::to_bits),
        [0.9_f32, 0.7, 0.5, 4.0].map(f32::to_bits)
    );

    // f32 -> f16 IEEE-754 spot checks.
    assert_eq!(f32_to_f16(0.0), 0x0000);
    assert_eq!(f32_to_f16(1.0), 0x3c00);
    assert_eq!(f32_to_f16(-2.0), 0xc000);
    assert_eq!(f32_to_f16(0.5), 0x3800);
    assert_eq!(f32_to_f16(1.5), 0x3e00);
}

#[test]
fn morph_params_packs_256_sparse_targets() {
    let mut weights = vec![0.0_f32; 65];
    weights[0] = 0.25;
    weights[64] = 0.75;
    let params = MorphParams::new(&weights, 128, 65, true);
    assert_eq!(params.counts, [128, 2, 1, 65]);
    assert_eq!(
        params.pairs[0].map(f32::to_bits),
        [0.0_f32, 0.25, 64.0, 0.75].map(f32::to_bits)
    );
}
