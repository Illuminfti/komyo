//! Pure-Rust binary glTF 2.0 (`.glb`) exporter for [`crate::Scene`].
//!
//! Produces self-contained, 4-byte-aligned GLB files with embedded geometry,
//! PBR materials, optional textures, and instance transforms that round-trip
//! cleanly through [`crate::from_glb`].

use std::collections::{BTreeSet, HashMap};

use image::ImageEncoder;
use serde::Serialize;

use crate::{
    Geometry, Material, SamplerFilter, SamplerWrap, Scene, Texture, TextureRef, TextureSampler,
};

const GLB_MAGIC: &[u8; 4] = b"glTF";
const GLB_VERSION: u32 = 2;
const CHUNK_JSON: &[u8; 4] = b"JSON";
const CHUNK_BIN: &[u8; 4] = b"BIN\0";

const COMPONENT_UNSIGNED_SHORT: u32 = 5123;
const COMPONENT_UNSIGNED_INT: u32 = 5125;
const COMPONENT_FLOAT: u32 = 5126;

const TARGET_ARRAY_BUFFER: u32 = 34_962;
const TARGET_ELEMENT_ARRAY_BUFFER: u32 = 34_963;
const MODE_TRIANGLES: u32 = 4;
const WRAP_REPEAT: u32 = 10_497;
const WRAP_CLAMP_TO_EDGE: u32 = 33_071;
const WRAP_MIRRORED_REPEAT: u32 = 33_648;
const FILTER_NEAREST: u32 = 9728;
const FILTER_LINEAR: u32 = 9729;

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct GltfDocument {
    asset: GltfAsset,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    extensions_used: Vec<String>,
    scene: usize,
    scenes: Vec<GltfScene>,
    nodes: Vec<GltfNode>,
    meshes: Vec<GltfMesh>,
    materials: Vec<GltfMaterial>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    samplers: Vec<GltfSampler>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    textures: Vec<GltfTexture>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    images: Vec<GltfImage>,
    accessors: Vec<GltfAccessor>,
    buffer_views: Vec<GltfBufferView>,
    buffers: Vec<GltfBuffer>,
}

#[derive(Serialize)]
struct GltfAsset {
    version: &'static str,
    generator: &'static str,
}

#[derive(Serialize)]
struct GltfScene {
    nodes: Vec<usize>,
}

#[derive(Serialize)]
struct GltfNode {
    mesh: usize,
    matrix: [f32; 16],
}

#[derive(Serialize)]
struct GltfMesh {
    primitives: Vec<GltfPrimitive>,
}

#[derive(Serialize)]
struct GltfPrimitive {
    attributes: GltfAttributes,
    indices: usize,
    mode: u32,
    material: usize,
}

#[derive(Clone, Copy, Serialize)]
struct GltfAttributes {
    #[serde(rename = "POSITION")]
    position: usize,
    #[serde(rename = "NORMAL")]
    normal: usize,
    #[serde(rename = "TEXCOORD_0")]
    texcoord_0: usize,
    #[serde(rename = "COLOR_0")]
    color_0: usize,
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct GltfBuffer {
    byte_length: usize,
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct GltfBufferView {
    buffer: usize,
    byte_offset: usize,
    byte_length: usize,
    #[serde(skip_serializing_if = "Option::is_none")]
    target: Option<u32>,
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct GltfAccessor {
    buffer_view: usize,
    component_type: u32,
    count: usize,
    #[serde(rename = "type")]
    accessor_type: &'static str,
    #[serde(skip_serializing_if = "Option::is_none")]
    min: Option<[f32; 3]>,
    #[serde(skip_serializing_if = "Option::is_none")]
    max: Option<[f32; 3]>,
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct GltfImage {
    buffer_view: usize,
    mime_type: &'static str,
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct GltfSampler {
    #[serde(skip_serializing_if = "Option::is_none")]
    mag_filter: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    min_filter: Option<u32>,
    wrap_s: u32,
    wrap_t: u32,
}

#[derive(Serialize)]
struct GltfTexture {
    #[serde(skip_serializing_if = "Option::is_none")]
    sampler: Option<usize>,
    source: usize,
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct GltfUvTransform {
    offset: [f32; 2],
    rotation: f32,
    scale: [f32; 2],
}

#[derive(Serialize)]
struct GltfTextureExtensions {
    #[serde(rename = "KHR_texture_transform")]
    transform: GltfUvTransform,
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct GltfTextureInfo {
    index: usize,
    #[serde(skip_serializing_if = "Option::is_none")]
    extensions: Option<GltfTextureExtensions>,
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct GltfNormalTextureInfo {
    index: usize,
    scale: f32,
    #[serde(skip_serializing_if = "Option::is_none")]
    extensions: Option<GltfTextureExtensions>,
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct GltfOcclusionTextureInfo {
    index: usize,
    #[serde(skip_serializing_if = "Option::is_none")]
    strength: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    extensions: Option<GltfTextureExtensions>,
}

#[derive(Serialize)]
struct EmptyObject {}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct EmissiveStrength {
    emissive_strength: f32,
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct ClearcoatExt {
    clearcoat_factor: f32,
    clearcoat_roughness_factor: f32,
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct SheenExt {
    sheen_color_factor: [f32; 3],
    sheen_roughness_factor: f32,
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct TransmissionExt {
    transmission_factor: f32,
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct IorExt {
    ior: f32,
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct IridescenceExt {
    iridescence_factor: f32,
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct SpecularExt {
    specular_factor: f32,
    specular_color_factor: [f32; 3],
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct VolumeExt {
    thickness_factor: f32,
    attenuation_color: [f32; 3],
    #[serde(skip_serializing_if = "Option::is_none")]
    attenuation_distance: Option<f32>,
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct AnisotropyExt {
    anisotropy_strength: f32,
    anisotropy_rotation: f32,
}

#[derive(Default, Serialize)]
struct GltfMaterialExtensions {
    #[serde(
        rename = "KHR_materials_unlit",
        skip_serializing_if = "Option::is_none"
    )]
    unlit: Option<EmptyObject>,
    #[serde(
        rename = "KHR_materials_emissive_strength",
        skip_serializing_if = "Option::is_none"
    )]
    emissive_strength: Option<EmissiveStrength>,
    #[serde(
        rename = "KHR_materials_clearcoat",
        skip_serializing_if = "Option::is_none"
    )]
    clearcoat: Option<ClearcoatExt>,
    #[serde(
        rename = "KHR_materials_sheen",
        skip_serializing_if = "Option::is_none"
    )]
    sheen: Option<SheenExt>,
    #[serde(
        rename = "KHR_materials_transmission",
        skip_serializing_if = "Option::is_none"
    )]
    transmission: Option<TransmissionExt>,
    #[serde(rename = "KHR_materials_ior", skip_serializing_if = "Option::is_none")]
    ior: Option<IorExt>,
    #[serde(
        rename = "KHR_materials_iridescence",
        skip_serializing_if = "Option::is_none"
    )]
    iridescence: Option<IridescenceExt>,
    #[serde(
        rename = "KHR_materials_specular",
        skip_serializing_if = "Option::is_none"
    )]
    specular: Option<SpecularExt>,
    #[serde(
        rename = "KHR_materials_volume",
        skip_serializing_if = "Option::is_none"
    )]
    volume: Option<VolumeExt>,
    #[serde(
        rename = "KHR_materials_anisotropy",
        skip_serializing_if = "Option::is_none"
    )]
    anisotropy: Option<AnisotropyExt>,
}

impl GltfMaterialExtensions {
    fn is_empty(&self) -> bool {
        self.unlit.is_none()
            && self.emissive_strength.is_none()
            && self.clearcoat.is_none()
            && self.sheen.is_none()
            && self.transmission.is_none()
            && self.ior.is_none()
            && self.iridescence.is_none()
            && self.specular.is_none()
            && self.volume.is_none()
            && self.anisotropy.is_none()
    }
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct GltfPbrMetallicRoughness {
    base_color_factor: [f32; 4],
    metallic_factor: f32,
    roughness_factor: f32,
    #[serde(skip_serializing_if = "Option::is_none")]
    base_color_texture: Option<GltfTextureInfo>,
    #[serde(skip_serializing_if = "Option::is_none")]
    metallic_roughness_texture: Option<GltfTextureInfo>,
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct GltfMaterial {
    #[serde(skip_serializing_if = "Option::is_none")]
    name: Option<String>,
    pbr_metallic_roughness: GltfPbrMetallicRoughness,
    #[serde(skip_serializing_if = "Option::is_none")]
    normal_texture: Option<GltfNormalTextureInfo>,
    #[serde(skip_serializing_if = "Option::is_none")]
    occlusion_texture: Option<GltfOcclusionTextureInfo>,
    #[serde(skip_serializing_if = "Option::is_none")]
    emissive_texture: Option<GltfTextureInfo>,
    emissive_factor: [f32; 3],
    alpha_mode: &'static str,
    #[serde(skip_serializing_if = "Option::is_none")]
    alpha_cutoff: Option<f32>,
    double_sided: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    extensions: Option<GltfMaterialExtensions>,
}

#[inline]
fn clean_f32(value: f32) -> f32 {
    value + 0.0
}

fn align4(bin: &mut Vec<u8>) {
    let aligned = bin.len().next_multiple_of(4);
    bin.resize(aligned, 0);
}

fn push_view(
    bin: &mut Vec<u8>,
    views: &mut Vec<GltfBufferView>,
    target: Option<u32>,
    write: impl FnOnce(&mut Vec<u8>),
) -> usize {
    align4(bin);
    let byte_offset = bin.len();
    write(bin);
    let byte_length = bin.len() - byte_offset;
    let id = views.len();
    views.push(GltfBufferView {
        buffer: 0,
        byte_offset,
        byte_length,
        target,
    });
    id
}

#[derive(Clone, Copy)]
struct GeometryAccessors {
    attributes: GltfAttributes,
    indices: usize,
}

fn write_float_attribute<const N: usize>(
    geom: &Geometry,
    accessor_type: &'static str,
    bin: &mut Vec<u8>,
    views: &mut Vec<GltfBufferView>,
    accessors: &mut Vec<GltfAccessor>,
    extract: impl Fn(&crate::Vertex) -> [f32; N],
) -> usize {
    let view = push_view(bin, views, Some(TARGET_ARRAY_BUFFER), |buf| {
        for v in &geom.vertices {
            for c in extract(v) {
                buf.extend_from_slice(&clean_f32(c).to_le_bytes());
            }
        }
    });
    let id = accessors.len();
    accessors.push(GltfAccessor {
        buffer_view: view,
        component_type: COMPONENT_FLOAT,
        count: geom.vertices.len(),
        accessor_type,
        min: None,
        max: None,
    });
    id
}

fn write_indices(
    geom: &Geometry,
    bin: &mut Vec<u8>,
    views: &mut Vec<GltfBufferView>,
    accessors: &mut Vec<GltfAccessor>,
) -> Result<usize, String> {
    // Reserve u16::MAX (65535) for WebGL/glTF primitive restart, so use u16 only when
    // every valid vertex index is strictly less than 65535 (vcount <= 65535).
    let use_u16 = u16::try_from(geom.vertices.len()).is_ok();
    let idx_component_type = if use_u16 {
        COMPONENT_UNSIGNED_SHORT
    } else {
        COMPONENT_UNSIGNED_INT
    };
    let mut index_overflow = false;
    let idx_view = push_view(bin, views, Some(TARGET_ELEMENT_ARRAY_BUFFER), |buf| {
        if use_u16 {
            for &idx in &geom.indices {
                if let Ok(idx16) = u16::try_from(idx) {
                    buf.extend_from_slice(&idx16.to_le_bytes());
                } else {
                    index_overflow = true;
                    break;
                }
            }
        } else {
            for &idx in &geom.indices {
                buf.extend_from_slice(&idx.to_le_bytes());
            }
        }
    });
    if index_overflow {
        return Err("index exceeded u16 range".to_owned());
    }
    let id = accessors.len();
    accessors.push(GltfAccessor {
        buffer_view: idx_view,
        component_type: idx_component_type,
        count: geom.indices.len(),
        accessor_type: "SCALAR",
        min: None,
        max: None,
    });
    Ok(id)
}

fn write_geometry(
    geom: &Geometry,
    bin: &mut Vec<u8>,
    views: &mut Vec<GltfBufferView>,
    accessors: &mut Vec<GltfAccessor>,
) -> Result<GeometryAccessors, String> {
    let mut pos_min = [f32::INFINITY; 3];
    let mut pos_max = [f32::NEG_INFINITY; 3];

    let pos_view = push_view(bin, views, Some(TARGET_ARRAY_BUFFER), |buf| {
        for v in &geom.vertices {
            for axis in 0..3 {
                let c = clean_f32(v.position[axis]);
                if c < pos_min[axis] {
                    pos_min[axis] = c;
                }
                if c > pos_max[axis] {
                    pos_max[axis] = c;
                }
                buf.extend_from_slice(&c.to_le_bytes());
            }
        }
    });
    let position = accessors.len();
    accessors.push(GltfAccessor {
        buffer_view: pos_view,
        component_type: COMPONENT_FLOAT,
        count: geom.vertices.len(),
        accessor_type: "VEC3",
        min: Some(pos_min),
        max: Some(pos_max),
    });

    let normal = write_float_attribute(geom, "VEC3", bin, views, accessors, |v| v.normal);
    let texcoord_0 = write_float_attribute(geom, "VEC2", bin, views, accessors, |v| v.uv);
    let color_0 = write_float_attribute(geom, "VEC4", bin, views, accessors, |v| v.color);
    let indices = write_indices(geom, bin, views, accessors)?;

    Ok(GeometryAccessors {
        attributes: GltfAttributes {
            position,
            normal,
            texcoord_0,
            color_0,
        },
        indices,
    })
}

const fn wrap_code(wrap: SamplerWrap) -> u32 {
    match wrap {
        SamplerWrap::Repeat => WRAP_REPEAT,
        SamplerWrap::ClampToEdge => WRAP_CLAMP_TO_EDGE,
        SamplerWrap::MirroredRepeat => WRAP_MIRRORED_REPEAT,
    }
}

const fn filter_code(filter: SamplerFilter) -> u32 {
    match filter {
        SamplerFilter::Linear => FILTER_LINEAR,
        SamplerFilter::Nearest => FILTER_NEAREST,
    }
}

fn sampler_index(
    sampler: TextureSampler,
    samplers: &mut Vec<GltfSampler>,
    cache: &mut HashMap<(SamplerWrap, SamplerWrap, SamplerFilter), usize>,
) -> Option<usize> {
    if sampler.wrap_u == SamplerWrap::Repeat
        && sampler.wrap_v == SamplerWrap::Repeat
        && sampler.filter == SamplerFilter::Linear
    {
        return None;
    }
    let key = (sampler.wrap_u, sampler.wrap_v, sampler.filter);
    let idx = *cache.entry(key).or_insert_with(|| {
        let id = samplers.len();
        let filter = filter_code(sampler.filter);
        samplers.push(GltfSampler {
            mag_filter: Some(filter),
            min_filter: Some(filter),
            wrap_s: wrap_code(sampler.wrap_u),
            wrap_t: wrap_code(sampler.wrap_v),
        });
        id
    });
    Some(idx)
}

fn write_texture(
    tex: &Texture,
    sampler: Option<usize>,
    bin: &mut Vec<u8>,
    views: &mut Vec<GltfBufferView>,
    images: &mut Vec<GltfImage>,
    textures: &mut Vec<GltfTexture>,
) -> Result<(), String> {
    let mut png = Vec::new();
    image::codecs::png::PngEncoder::new(&mut png)
        .write_image(
            &tex.rgba,
            tex.width,
            tex.height,
            image::ExtendedColorType::Rgba8,
        )
        .map_err(|err| format!("failed to encode PNG texture: {err}"))?;

    let view_idx = push_view(bin, views, None, |buf| {
        buf.extend_from_slice(&png);
    });
    let image_idx = images.len();
    images.push(GltfImage {
        buffer_view: view_idx,
        mime_type: "image/png",
    });
    textures.push(GltfTexture {
        sampler,
        source: image_idx,
    });
    Ok(())
}

fn texture_extensions(
    tr: TextureRef,
    extensions_used: &mut BTreeSet<&'static str>,
) -> Option<GltfTextureExtensions> {
    let zero_bits = 0.0_f32.to_bits();
    let one_bits = 1.0_f32.to_bits();
    let has_transform = clean_f32(tr.offset[0]).to_bits() != zero_bits
        || clean_f32(tr.offset[1]).to_bits() != zero_bits
        || clean_f32(tr.scale[0]).to_bits() != one_bits
        || clean_f32(tr.scale[1]).to_bits() != one_bits
        || clean_f32(tr.rotation).to_bits() != zero_bits;
    if !has_transform {
        return None;
    }
    extensions_used.insert("KHR_texture_transform");
    Some(GltfTextureExtensions {
        transform: GltfUvTransform {
            offset: [clean_f32(tr.offset[0]), clean_f32(tr.offset[1])],
            rotation: clean_f32(tr.rotation),
            scale: [clean_f32(tr.scale[0]), clean_f32(tr.scale[1])],
        },
    })
}

fn build_texture_info(
    tr: Option<TextureRef>,
    extensions_used: &mut BTreeSet<&'static str>,
) -> Option<GltfTextureInfo> {
    tr.map(|t| GltfTextureInfo {
        index: t.texture,
        extensions: texture_extensions(t, extensions_used),
    })
}

fn build_material_extensions(
    mat: &Material,
    emissive_strength: Option<EmissiveStrength>,
    extensions_used: &mut BTreeSet<&'static str>,
) -> Option<GltfMaterialExtensions> {
    let mut ext = GltfMaterialExtensions {
        emissive_strength,
        ..GltfMaterialExtensions::default()
    };
    if mat.unlit {
        extensions_used.insert("KHR_materials_unlit");
        ext.unlit = Some(EmptyObject {});
    }
    if mat.clearcoat > 0.0 {
        extensions_used.insert("KHR_materials_clearcoat");
        ext.clearcoat = Some(ClearcoatExt {
            clearcoat_factor: clean_f32(mat.clearcoat),
            clearcoat_roughness_factor: clean_f32(mat.clearcoat_roughness),
        });
    }
    if mat.sheen_color.iter().any(|&c| c > 0.0) {
        extensions_used.insert("KHR_materials_sheen");
        ext.sheen = Some(SheenExt {
            sheen_color_factor: mat.sheen_color.map(clean_f32),
            sheen_roughness_factor: clean_f32(mat.sheen_roughness),
        });
    }
    if mat.transmission > 0.0 {
        extensions_used.insert("KHR_materials_transmission");
        ext.transmission = Some(TransmissionExt {
            transmission_factor: clean_f32(mat.transmission),
        });
    }
    if (mat.ior - 1.5).abs() > 1e-5 {
        extensions_used.insert("KHR_materials_ior");
        ext.ior = Some(IorExt {
            ior: clean_f32(mat.ior),
        });
    }
    if mat.iridescence > 0.0 {
        extensions_used.insert("KHR_materials_iridescence");
        ext.iridescence = Some(IridescenceExt {
            iridescence_factor: clean_f32(mat.iridescence),
        });
    }
    if (mat.specular_intensity - 1.0).abs() > 1e-5
        || mat.specular_color.iter().any(|&c| (c - 1.0).abs() > 1e-5)
    {
        extensions_used.insert("KHR_materials_specular");
        ext.specular = Some(SpecularExt {
            specular_factor: clean_f32(mat.specular_intensity),
            specular_color_factor: mat.specular_color.map(clean_f32),
        });
    }
    if mat.thickness > 0.0
        || mat.attenuation_distance > 0.0
        || mat
            .attenuation_color
            .iter()
            .any(|&c| (c - 1.0).abs() > 1e-5)
    {
        extensions_used.insert("KHR_materials_volume");
        ext.volume = Some(VolumeExt {
            thickness_factor: clean_f32(mat.thickness),
            attenuation_color: mat.attenuation_color.map(clean_f32),
            attenuation_distance: (mat.attenuation_distance > 0.0)
                .then_some(clean_f32(mat.attenuation_distance)),
        });
    }
    if mat.anisotropy > 0.0 {
        extensions_used.insert("KHR_materials_anisotropy");
        ext.anisotropy = Some(AnisotropyExt {
            anisotropy_strength: clean_f32(mat.anisotropy),
            anisotropy_rotation: clean_f32(mat.anisotropy_rotation),
        });
    }
    (!ext.is_empty()).then_some(ext)
}

fn build_material(mat: &Material, extensions_used: &mut BTreeSet<&'static str>) -> GltfMaterial {
    let raw_emissive = mat.emissive.map(|c| clean_f32(c.max(0.0)));
    let max_emissive = raw_emissive[0].max(raw_emissive[1]).max(raw_emissive[2]);
    let (emissive_factor, emissive_strength) = if max_emissive > 1.0 {
        extensions_used.insert("KHR_materials_emissive_strength");
        (
            [
                clean_f32(raw_emissive[0] / max_emissive),
                clean_f32(raw_emissive[1] / max_emissive),
                clean_f32(raw_emissive[2] / max_emissive),
            ],
            Some(EmissiveStrength {
                emissive_strength: clean_f32(max_emissive),
            }),
        )
    } else {
        (raw_emissive, None)
    };

    let extensions = build_material_extensions(mat, emissive_strength, extensions_used);

    let (alpha_mode, alpha_cutoff) = if mat.blend {
        ("BLEND", None)
    } else if mat.alpha_cutoff > 0.0 {
        ("MASK", Some(clean_f32(mat.alpha_cutoff)))
    } else {
        ("OPAQUE", None)
    };

    let normal_texture = mat.normal_map.map(|t| GltfNormalTextureInfo {
        index: t.texture,
        scale: clean_f32(mat.normal_scale),
        extensions: texture_extensions(t, extensions_used),
    });

    let occlusion_texture = mat.occlusion.map(|t| {
        let strength = clean_f32(mat.occlusion_strength);
        GltfOcclusionTextureInfo {
            index: t.texture,
            strength: ((strength - 1.0).abs() > 1e-6).then_some(strength),
            extensions: texture_extensions(t, extensions_used),
        }
    });

    GltfMaterial {
        name: (!mat.name.is_empty()).then(|| mat.name.clone()),
        pbr_metallic_roughness: GltfPbrMetallicRoughness {
            base_color_factor: mat.base_color.map(clean_f32),
            metallic_factor: clean_f32(mat.metallic.clamp(0.0, 1.0)),
            roughness_factor: clean_f32(mat.roughness.clamp(0.0, 1.0)),
            base_color_texture: build_texture_info(mat.base_map, extensions_used),
            metallic_roughness_texture: build_texture_info(mat.mr_map, extensions_used),
        },
        normal_texture,
        occlusion_texture,
        emissive_texture: build_texture_info(mat.emissive_map, extensions_used),
        emissive_factor,
        alpha_mode,
        alpha_cutoff,
        double_sided: mat.double_sided,
        extensions,
    }
}

fn assemble_glb(doc: &GltfDocument, bin: &[u8]) -> Result<Vec<u8>, String> {
    let mut json =
        serde_json::to_vec(doc).map_err(|err| format!("failed to serialize glTF JSON: {err}"))?;
    let padded_json_len = json.len().next_multiple_of(4);
    json.resize(padded_json_len, b' ');

    let json_len_u32 =
        u32::try_from(json.len()).map_err(|_| "glTF JSON chunk exceeds u32 length".to_owned())?;
    let bin_len_u32 =
        u32::try_from(bin.len()).map_err(|_| "glTF BIN chunk exceeds u32 length".to_owned())?;
    let total_len = 28_usize
        .checked_add(json.len())
        .and_then(|n| n.checked_add(bin.len()))
        .ok_or_else(|| "GLB size overflow".to_owned())?;
    let total_len_u32 =
        u32::try_from(total_len).map_err(|_| "GLB exceeds 4 GiB limit".to_owned())?;

    let mut glb = Vec::with_capacity(total_len);
    glb.extend_from_slice(GLB_MAGIC);
    glb.extend_from_slice(&GLB_VERSION.to_le_bytes());
    glb.extend_from_slice(&total_len_u32.to_le_bytes());
    glb.extend_from_slice(&json_len_u32.to_le_bytes());
    glb.extend_from_slice(CHUNK_JSON);
    glb.extend_from_slice(&json);
    glb.extend_from_slice(&bin_len_u32.to_le_bytes());
    glb.extend_from_slice(CHUNK_BIN);
    glb.extend_from_slice(bin);
    Ok(glb)
}

type WrittenTextures = (Vec<GltfSampler>, Vec<GltfTexture>, Vec<GltfImage>);

fn write_textures(
    scene: &Scene,
    bin: &mut Vec<u8>,
    views: &mut Vec<GltfBufferView>,
) -> Result<WrittenTextures, String> {
    let mut images = Vec::with_capacity(scene.textures.len());
    let mut textures = Vec::with_capacity(scene.textures.len());
    let mut samplers = Vec::new();
    let mut sampler_cache: HashMap<(SamplerWrap, SamplerWrap, SamplerFilter), usize> =
        HashMap::new();
    for (index, tex) in scene.textures.iter().enumerate() {
        let sampler = sampler_index(
            scene.texture_sampler(index),
            &mut samplers,
            &mut sampler_cache,
        );
        write_texture(tex, sampler, bin, views, &mut images, &mut textures)?;
    }
    Ok((samplers, textures, images))
}

/// Export a validated [`Scene`] into a self-contained binary `glTF` 2.0 (`.glb`) byte buffer.
///
/// Exports all geometries (`POSITION` with `min`/`max`, `NORMAL`, `TEXCOORD_0`, `COLOR_0`,
/// and `u16`/`u32` indices), materials (`baseColorFactor`, `metallicFactor`, `roughnessFactor`,
/// `emissiveFactor`, `occlusionTexture`, `alphaMode`/`alphaCutoff`, `doubleSided`,
/// `KHR_materials_unlit`, `KHR_materials_emissive_strength`, and `KHR_materials_*`
/// physical material extensions), embedded PNG textures with custom `samplers` when non-default, and every
/// instance as a scene node with its 4x4 column-major transform matrix.
///
/// # Errors
/// Returns an error if [`Scene::validate`] fails, a texture cannot be PNG-encoded,
/// JSON serialization fails, or the binary payload exceeds 32-bit GLB chunk limits.
pub fn export_scene_glb(scene: &Scene) -> Result<Vec<u8>, String> {
    scene.validate().map_err(|err| err.to_string())?;

    let estimated_bin: usize = scene
        .geometries
        .iter()
        .map(|g| g.vertices.len().saturating_mul(48) + g.indices.len().saturating_mul(4) + 32)
        .sum();
    let mut bin = Vec::with_capacity(estimated_bin);
    let mut buffer_views = Vec::with_capacity(scene.geometries.len() * 5 + scene.textures.len());
    let mut accessors = Vec::with_capacity(scene.geometries.len() * 5);

    let mut geom_accessors = Vec::with_capacity(scene.geometries.len());
    for geom in &scene.geometries {
        geom_accessors.push(write_geometry(
            geom,
            &mut bin,
            &mut buffer_views,
            &mut accessors,
        )?);
    }

    let (samplers, textures, images) = write_textures(scene, &mut bin, &mut buffer_views)?;

    let mut extensions_used = BTreeSet::new();
    let materials: Vec<GltfMaterial> = scene
        .materials
        .iter()
        .map(|m| build_material(m, &mut extensions_used))
        .collect();

    let mut mesh_cache: HashMap<(usize, usize), usize> =
        HashMap::with_capacity(scene.instances.len());
    let mut meshes = Vec::with_capacity(scene.geometries.len());
    let mut nodes = Vec::with_capacity(scene.instances.len());

    for inst in &scene.instances {
        let mesh_idx = *mesh_cache
            .entry((inst.geometry, inst.material))
            .or_insert_with(|| {
                let id = meshes.len();
                let acc = geom_accessors[inst.geometry];
                meshes.push(GltfMesh {
                    primitives: vec![GltfPrimitive {
                        attributes: acc.attributes,
                        indices: acc.indices,
                        mode: MODE_TRIANGLES,
                        material: inst.material,
                    }],
                });
                id
            });
        nodes.push(GltfNode {
            mesh: mesh_idx,
            matrix: inst.transform.to_cols_array().map(clean_f32),
        });
    }

    let raw_bin_len = bin.len();
    align4(&mut bin);

    let doc = GltfDocument {
        asset: GltfAsset {
            version: "2.0",
            generator: "komyo",
        },
        extensions_used: extensions_used.into_iter().map(str::to_owned).collect(),
        scene: 0,
        scenes: vec![GltfScene {
            nodes: (0..nodes.len()).collect(),
        }],
        nodes,
        meshes,
        materials,
        samplers,
        textures,
        images,
        accessors,
        buffer_views,
        buffers: vec![GltfBuffer {
            byte_length: raw_bin_len,
        }],
    };

    assemble_glb(&doc, &bin)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::primitives::{MaterialPreset, box_mesh, sphere_mesh};
    use crate::{Instance, Vertex, from_glb};
    use glam::{Mat4, Quat, Vec3};

    fn total_triangles(scene: &Scene) -> usize {
        scene
            .instances
            .iter()
            .map(|inst| scene.geometries[inst.geometry].indices.len() / 3)
            .sum()
    }

    fn build_roundtrip_scene() -> Scene {
        let mut colored_box = box_mesh([1.0, 2.0, 3.0]);
        colored_box.vertices[0].color = [0.25, 0.5, 0.75, 1.0];
        let sphere = sphere_mesh(0.6, 16, 8);

        let mat_mask = Material {
            name: "cutout".to_owned(),
            base_color: [0.3, 0.7, 0.4, 1.0],
            metallic: 0.1,
            roughness: 0.6,
            alpha_cutoff: 0.45,
            double_sided: true,
            ..Material::default()
        };

        Scene {
            geometries: vec![colored_box, sphere],
            materials: vec![
                MaterialPreset::gold(),
                MaterialPreset::glass([0.4, 0.8, 0.9], 0.35),
                MaterialPreset::unlit([0.9, 0.2, 0.1]),
                MaterialPreset::emissive([1.0, 0.6, 0.2], 2.5),
                mat_mask,
            ],
            instances: vec![
                Instance {
                    geometry: 0,
                    material: 0,
                    transform: Mat4::from_translation(Vec3::new(1.5, 0.0, -2.0)),
                },
                Instance {
                    geometry: 0,
                    material: 1,
                    transform: Mat4::from_scale_rotation_translation(
                        Vec3::new(1.2, 0.8, 1.5),
                        Quat::from_rotation_y(0.75),
                        Vec3::new(-3.0, 1.0, 0.5),
                    ),
                },
                Instance {
                    geometry: 1,
                    material: 2,
                    transform: Mat4::from_translation(Vec3::new(0.0, 2.0, 0.0)),
                },
                Instance {
                    geometry: 1,
                    material: 3,
                    transform: Mat4::from_scale(Vec3::new(-1.0, 1.0, 1.0)),
                },
                Instance {
                    geometry: 0,
                    material: 4,
                    transform: Mat4::from_translation(Vec3::new(4.0, 0.5, 1.0)),
                },
            ],
            ..Scene::default()
        }
    }

    fn parse_glb_json(bytes: &[u8]) -> serde_json::Value {
        assert_eq!(&bytes[0..4], b"glTF");
        assert_eq!(u32::from_le_bytes(bytes[4..8].try_into().unwrap()), 2);
        let declared_len = u32::from_le_bytes(bytes[8..12].try_into().unwrap()) as usize;
        assert_eq!(declared_len, bytes.len());
        let json_len = u32::from_le_bytes(bytes[12..16].try_into().unwrap()) as usize;
        assert!(json_len.is_multiple_of(4));
        assert_eq!(&bytes[16..20], b"JSON");
        let bin_hdr = 20 + json_len;
        let bin_len = u32::from_le_bytes(bytes[bin_hdr..bin_hdr + 4].try_into().unwrap()) as usize;
        assert!(bin_len.is_multiple_of(4));
        assert_eq!(&bytes[bin_hdr + 4..bin_hdr + 8], b"BIN\0");
        assert_eq!(bin_hdr + 8 + bin_len, bytes.len());
        serde_json::from_slice(&bytes[20..20 + json_len]).unwrap()
    }

    #[test]
    fn export_scene_glb_round_trips_geometries_materials_and_transforms() {
        let scene = build_roundtrip_scene();
        let bytes = export_scene_glb(&scene).expect("GLB export should succeed");
        let doc = parse_glb_json(&bytes);
        assert!(doc["accessors"][0]["min"].is_array());
        assert!(doc["accessors"][0]["max"].is_array());
        assert_eq!(
            doc["accessors"][4]["componentType"],
            COMPONENT_UNSIGNED_SHORT
        );

        let loaded = from_glb(&bytes).expect("exported GLB must round-trip via from_glb");
        assert!(
            loaded.warnings.is_empty(),
            "unexpected warnings: {:?}",
            loaded.warnings
        );
        assert_eq!(loaded.instances.len(), scene.instances.len());
        assert_eq!(loaded.geometries.len(), scene.geometries.len());
        assert_eq!(loaded.materials.len(), scene.materials.len());
        assert_eq!(total_triangles(&loaded), total_triangles(&scene));

        let c0 = loaded.geometries[0].vertices[0].color;
        assert!((c0[0] - 0.25).abs() < 1e-6);
        assert!((c0[1] - 0.5).abs() < 1e-6);
        assert!((c0[2] - 0.75).abs() < 1e-6);

        for (orig, rt) in scene.instances.iter().zip(&loaded.instances) {
            for (x, y) in orig
                .transform
                .to_cols_array()
                .into_iter()
                .zip(rt.transform.to_cols_array())
            {
                assert!((x - y).abs() < 1e-5, "transform mismatch: {x} vs {y}");
            }
        }

        let m_glass = &loaded.materials[loaded.instances[1].material];
        assert!(m_glass.blend && m_glass.double_sided);
        assert!((m_glass.base_color[3] - 0.35).abs() < 1e-5);
        assert!(loaded.materials[loaded.instances[2].material].unlit);

        let m_emissive = &loaded.materials[loaded.instances[3].material];
        assert!((m_emissive.emissive[0] - 2.5).abs() < 1e-4);
        assert!((m_emissive.emissive[1] - 1.5).abs() < 1e-4);
        assert!((m_emissive.emissive[2] - 0.5).abs() < 1e-4);

        let m_mask = &loaded.materials[loaded.instances[4].material];
        assert!(!m_mask.blend && m_mask.double_sided);
        assert!((m_mask.alpha_cutoff - 0.45).abs() < 1e-5);
    }

    #[test]
    fn export_scene_glb_uses_u32_indices_for_large_meshes_and_embeds_textures() {
        // 65,538 vertices (> 65,535) forces UNSIGNED_INT (5125) indices.
        let vcount = 65_538_usize;
        let mut vertices = vec![
            Vertex {
                position: [0.0, 0.0, 0.0],
                normal: [0.0, 0.0, 1.0],
                uv: [0.0, 0.0],
                color: [1.0, 1.0, 1.0, 1.0],
            };
            vcount
        ];
        vertices[65_536].position = [1.0, 0.0, 0.0];
        vertices[65_537].position = [0.0, 1.0, 0.0];
        let geom = Geometry {
            vertices,
            indices: vec![0, 65_536, 65_537],
        };

        let tex = Texture {
            width: 2,
            height: 2,
            rgba: vec![
                255, 0, 0, 255, 0, 255, 0, 255, 0, 0, 255, 255, 255, 255, 255, 255,
            ],
        };
        let mat = Material {
            name: "textured".to_owned(),
            base_map: Some(TextureRef {
                texture: 0,
                offset: [0.25, 0.5],
                scale: [2.0, 2.0],
                rotation: 0.5,
            }),
            normal_map: Some(TextureRef::default()),
            normal_scale: 0.75,
            ..Material::default()
        };

        let scene = Scene {
            geometries: vec![geom],
            textures: vec![tex],
            materials: vec![mat],
            instances: vec![Instance {
                geometry: 0,
                material: 0,
                transform: Mat4::IDENTITY,
            }],
            ..Scene::default()
        };

        let bytes = export_scene_glb(&scene).expect("large textured GLB export should succeed");
        let doc = parse_glb_json(&bytes);
        assert_eq!(doc["accessors"][4]["componentType"], COMPONENT_UNSIGNED_INT);

        let loaded = from_glb(&bytes).expect("large textured GLB should round-trip");
        assert!(loaded.warnings.is_empty());
        assert_eq!(loaded.instances.len(), 1);
        assert_eq!(loaded.geometries[0].vertices.len(), vcount);
        assert_eq!(loaded.geometries[0].indices, vec![0, 65_536, 65_537]);
        assert_eq!(loaded.textures.len(), 1);
        assert_eq!(loaded.textures[0].rgba, scene.textures[0].rgba);
        let rt_base = loaded.materials[0].base_map.unwrap();
        assert!((rt_base.offset[0] - 0.25).abs() < 1e-6);
        assert!((rt_base.scale[0] - 2.0).abs() < 1e-6);
        assert!((rt_base.rotation - 0.5).abs() < 1e-6);
        assert!((loaded.materials[0].normal_scale - 0.75).abs() < 1e-6);
    }

    #[test]
    fn export_scene_glb_rejects_empty_scene() {
        let err = export_scene_glb(&Scene::default()).unwrap_err();
        assert!(!err.is_empty());
    }

    fn build_pbr_next_roundtrip_scene() -> Scene {
        let pixel_tex = |rgba: [u8; 4]| Texture {
            width: 2,
            height: 2,
            rgba: rgba.repeat(4),
        };
        let pbr_mat = Material {
            name: "pbr_next_full".to_owned(),
            base_color: [0.8, 0.7, 0.6, 1.0],
            metallic: 0.15,
            roughness: 0.25,
            base_map: Some(TextureRef {
                texture: 0,
                ..TextureRef::default()
            }),
            normal_map: Some(TextureRef {
                texture: 1,
                ..TextureRef::default()
            }),
            occlusion: Some(TextureRef {
                texture: 2,
                offset: [0.1, 0.2],
                scale: [1.5, 2.0],
                rotation: 0.25,
            }),
            occlusion_strength: 0.65,
            clearcoat: 0.85,
            clearcoat_roughness: 0.18,
            sheen_color: [0.7, 0.3, 0.9],
            sheen_roughness: 0.42,
            transmission: 0.75,
            ior: 1.33,
            iridescence: 0.6,
            specular_intensity: 0.8,
            specular_color: [0.95, 0.85, 0.75],
            thickness: 0.55,
            attenuation_color: [0.2, 0.85, 0.65],
            attenuation_distance: 2.25,
            anisotropy: 0.7,
            anisotropy_rotation: 0.5,
            ..Material::default()
        };
        let default_occ_mat = Material {
            name: "default_occ_and_volume".to_owned(),
            occlusion: Some(TextureRef {
                texture: 2,
                ..TextureRef::default()
            }),
            occlusion_strength: 1.0,
            thickness: 0.4,
            attenuation_distance: 0.0,
            ..Material::default()
        };
        let mut scene = Scene {
            geometries: vec![box_mesh([1.0, 1.0, 1.0])],
            materials: vec![pbr_mat, default_occ_mat],
            instances: vec![
                Instance {
                    geometry: 0,
                    material: 0,
                    transform: Mat4::IDENTITY,
                },
                Instance {
                    geometry: 0,
                    material: 1,
                    transform: Mat4::from_translation(Vec3::new(2.0, 0.0, 0.0)),
                },
            ],
            ..Scene::default()
        };
        scene.push_texture_with_sampler(
            pixel_tex([220, 40, 40, 255]),
            TextureSampler {
                wrap_u: SamplerWrap::ClampToEdge,
                wrap_v: SamplerWrap::MirroredRepeat,
                filter: SamplerFilter::Nearest,
                is_hdr_rgbm: false,
                linear: false,
                mipmaps: false,
                anisotropy: 0,
            },
        );
        scene.push_texture_with_sampler(
            pixel_tex([128, 128, 255, 255]),
            TextureSampler {
                wrap_u: SamplerWrap::MirroredRepeat,
                wrap_v: SamplerWrap::ClampToEdge,
                filter: SamplerFilter::Linear,
                is_hdr_rgbm: false,
                linear: false,
                mipmaps: false,
                anisotropy: 0,
            },
        );
        scene.push_texture_with_sampler(pixel_tex([180, 180, 180, 255]), TextureSampler::default());
        scene
    }

    fn assert_pbr_next_matches(orig: &Material, loaded: &Material) {
        let near = |a: f32, b: f32| (a - b).abs() < 1e-5;
        assert!(near(loaded.occlusion_strength, orig.occlusion_strength));
        assert!(near(loaded.clearcoat, orig.clearcoat));
        assert!(near(loaded.clearcoat_roughness, orig.clearcoat_roughness));
        assert!(near(loaded.sheen_roughness, orig.sheen_roughness));
        assert!(near(loaded.transmission, orig.transmission));
        assert!(near(loaded.ior, orig.ior));
        assert!(near(loaded.iridescence, orig.iridescence));
        assert!(near(loaded.specular_intensity, orig.specular_intensity));
        assert!(near(loaded.thickness, orig.thickness));
        assert!(near(loaded.attenuation_distance, orig.attenuation_distance));
        assert!(near(loaded.anisotropy, orig.anisotropy));
        assert!(near(loaded.anisotropy_rotation, orig.anisotropy_rotation));
        for i in 0..3 {
            assert!(near(loaded.sheen_color[i], orig.sheen_color[i]));
            assert!(near(loaded.specular_color[i], orig.specular_color[i]));
            assert!(near(loaded.attenuation_color[i], orig.attenuation_color[i]));
        }
        let orig_occ = orig.occlusion.expect("orig occlusion");
        let rt_occ = loaded.occlusion.expect("round-tripped occlusion");
        assert!(near(rt_occ.offset[0], orig_occ.offset[0]));
        assert!(near(rt_occ.offset[1], orig_occ.offset[1]));
        assert!(near(rt_occ.scale[0], orig_occ.scale[0]));
        assert!(near(rt_occ.scale[1], orig_occ.scale[1]));
        assert!(near(rt_occ.rotation, orig_occ.rotation));
    }

    #[test]
    fn export_scene_glb_round_trips_pbr_next_occlusion_and_samplers() {
        let scene = build_pbr_next_roundtrip_scene();
        let bytes = export_scene_glb(&scene).expect("PBR-Next GLB export should succeed");
        let doc = parse_glb_json(&bytes);

        let exts: Vec<&str> = doc["extensionsUsed"]
            .as_array()
            .expect("extensionsUsed array")
            .iter()
            .filter_map(serde_json::Value::as_str)
            .collect();
        for expected in [
            "KHR_materials_anisotropy",
            "KHR_materials_clearcoat",
            "KHR_materials_ior",
            "KHR_materials_iridescence",
            "KHR_materials_sheen",
            "KHR_materials_specular",
            "KHR_materials_transmission",
            "KHR_materials_volume",
            "KHR_texture_transform",
        ] {
            assert!(exts.contains(&expected), "missing {expected} in {exts:?}");
        }
        assert_eq!(doc["samplers"].as_array().expect("samplers").len(), 2);
        assert!(doc["textures"][2]["sampler"].is_null());
        assert!(doc["materials"][0]["occlusionTexture"]["strength"].is_number());
        assert!(doc["materials"][1]["occlusionTexture"]["strength"].is_null());
        assert!(
            doc["materials"][1]["extensions"]["KHR_materials_volume"]["attenuationDistance"]
                .is_null()
        );

        let loaded = from_glb(&bytes).expect("PBR-Next GLB must round-trip losslessly");
        assert!(
            loaded.warnings.is_empty(),
            "unexpected warnings: {:?}",
            loaded.warnings
        );
        let rt_pbr = &loaded.materials[loaded.instances[0].material];
        assert_pbr_next_matches(&scene.materials[0], rt_pbr);

        let rt_occ_mat = &loaded.materials[loaded.instances[1].material];
        assert!((rt_occ_mat.occlusion_strength - 1.0).abs() < 1e-5);
        assert!((rt_occ_mat.thickness - 0.4).abs() < 1e-5);
        assert!(rt_occ_mat.attenuation_distance.abs() < 1e-5);

        assert_eq!(
            loaded.texture_sampler(rt_pbr.base_map.unwrap().texture),
            TextureSampler {
                wrap_u: SamplerWrap::ClampToEdge,
                wrap_v: SamplerWrap::MirroredRepeat,
                filter: SamplerFilter::Nearest,
                is_hdr_rgbm: false,
                linear: false,
                mipmaps: false,
                anisotropy: 0,
            }
        );
        assert_eq!(
            loaded.texture_sampler(rt_pbr.normal_map.unwrap().texture),
            TextureSampler {
                wrap_u: SamplerWrap::MirroredRepeat,
                wrap_v: SamplerWrap::ClampToEdge,
                filter: SamplerFilter::Linear,
                is_hdr_rgbm: false,
                linear: false,
                mipmaps: false,
                anisotropy: 0,
            }
        );
        assert_eq!(
            loaded.texture_sampler(rt_occ_mat.occlusion.unwrap().texture),
            TextureSampler::default()
        );
    }
}
