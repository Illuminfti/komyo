#![cfg_attr(not(feature = "full"), allow(dead_code))]
#[cfg(feature = "cpu-images")]
use std::io::Cursor;

#[cfg(all(
    target_arch = "wasm32",
    target_feature = "simd128",
    feature = "cpu-images"
))]
use std::arch::wasm32::{
    i8x16_add, i8x16_swizzle, i16x8, i16x8_add, i16x8_extract_lane, i16x8_le, i16x8_max, i16x8_min,
    i16x8_shl, i16x8_sub, u8x16, u8x16_narrow_i16x8, u16x8_extend_high_u8x16,
    u16x8_extend_low_u8x16, u16x8_shr, u32x4, u64x2, u64x2_extract_lane, v128, v128_and,
    v128_bitselect, v128_or,
};

use anyhow::{Context, Result, bail, ensure};
#[cfg(feature = "cpu-images")]
use image::{ColorType, DynamicImage, ImageDecoder, ImageFormat, ImageReader, Limits};

use super::Importer;
use crate::mini_json::{JsonVal, parse_slice as parse_json_slice};
use crate::{Material, SamplerFilter, SamplerWrap, Texture, TextureRef, TextureSampler};

const LIT_BITS: usize = 11;
const LIT_SIZE: usize = 1 << LIT_BITS;
const LIT_MASK: usize = LIT_SIZE - 1;
const DIST_BITS: usize = 9;
const DIST_SIZE: usize = 1 << DIST_BITS;
const DIST_MASK: usize = DIST_SIZE - 1;
const RAW_SLOP: usize = 512;

const LEN_BASE: [u16; 29] = [
    3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99, 115, 131,
    163, 195, 227, 258,
];
const LEN_EXTRA: [u8; 29] = [
    0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0,
];
const DIST_BASE: [u16; 30] = [
    1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193, 257, 385, 513, 769, 1025, 1537,
    2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577,
];
const DIST_EXTRA: [u8; 30] = [
    0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13,
    13,
];
const CL_ORDER: [usize; 19] = [
    16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15,
];

// Packed 32-bit Huffman table entry:
// - Fast literal (FLAG_SUB == 0, kind == KIND_LIT):
//   bits 0..4 = bit len, bit 10 = FLAG_DBL (2 bytes), bits 16..24 = byte0, bits 24..32 = byte1.
// - Subtable (FLAG_SUB != 0):
//   bits 0..4 = root_bits, bits 4..8 = sub_bits, bits 16..32 = sub_offset.
// - EOB: kind == KIND_EOB.
// - Length / Distance: bits 0..4 = bit len, bits 4..8 = extra bits, bits 16..32 = base value.
const FLAG_SUB: u32 = 1 << 15;
const FLAG_DBL: u32 = 1 << 10;
const KIND_LIT: u32 = 0;
const KIND_EOB: u32 = 1 << 8;
const KIND_LEN: u32 = 2 << 8;
const FAST_LIT_MASK: u32 = FLAG_SUB | (3 << 8);

#[derive(Default)]
struct HuffBuildScratch {
    sub_max: Vec<u8>,
    short_lits: Vec<(u8, u8, usize)>,
    sym_codes: Vec<(usize, u8, usize)>,
}

#[derive(Clone, Copy)]
struct HuffSpec {
    root_bits: usize,
    is_lit: bool,
    allow_dbl: bool,
}

/// Reusable scratch buffers shared across all PNG decodes in one GLB import.
#[cfg(feature = "cpu-images")]
#[derive(Default)]
pub(super) struct PngScratch {
    raw_buf: Vec<u8>,
    lit_table: Vec<u32>,
    dist_table: Vec<u32>,
    cl_table: Vec<u32>,
    huff_build: HuffBuildScratch,
    lengths: Vec<u8>,
    zero_rgba: Vec<u8>,
    row_a: Vec<u8>,
    row_b: Vec<u8>,
    prev_small: Vec<u8>,
    cur_small: Vec<u8>,
}

#[cfg(not(feature = "cpu-images"))]
#[derive(Default)]
pub(super) struct PngScratch;

pub(super) struct Image {
    buffer_view: usize,
    mime_type: String,
}

impl Image {
    pub(super) fn from_json(v: &JsonVal) -> Result<Self> {
        let _ = v.req_obj("image")?;
        Ok(Self {
            buffer_view: v
                .get("bufferView")
                .context("image missing bufferView")?
                .req_usize("image.bufferView")?,
            mime_type: v
                .get("mimeType")
                .and_then(JsonVal::as_str)
                .unwrap_or("")
                .to_owned(),
        })
    }
}

#[derive(Default)]
pub(super) struct Sampler {
    mag_filter: Option<u32>,
    min_filter: Option<u32>,
    wrap_s: Option<u32>,
    wrap_t: Option<u32>,
}

impl Sampler {
    pub(super) fn from_json(v: &JsonVal) -> Result<Self> {
        let _ = v.req_obj("sampler")?;
        Ok(Self {
            mag_filter: v
                .get("magFilter")
                .filter(|x| !x.is_null())
                .map(|x| x.req_u32("sampler.magFilter"))
                .transpose()?,
            min_filter: v
                .get("minFilter")
                .filter(|x| !x.is_null())
                .map(|x| x.req_u32("sampler.minFilter"))
                .transpose()?,
            wrap_s: v
                .get("wrapS")
                .filter(|x| !x.is_null())
                .map(|x| x.req_u32("sampler.wrapS"))
                .transpose()?,
            wrap_t: v
                .get("wrapT")
                .filter(|x| !x.is_null())
                .map(|x| x.req_u32("sampler.wrapT"))
                .transpose()?,
        })
    }
}

#[allow(clippy::struct_field_names)]
pub(super) struct Source {
    sampler: Option<usize>,
    source: Option<usize>,
    extensions: SourceExtensions,
}

#[derive(Default)]
struct SourceExtensions {
    basisu: Option<ImageIndex>,
    webp: Option<ImageIndex>,
}

impl Source {
    pub(super) fn from_json(v: &JsonVal) -> Result<Self> {
        let _ = v.req_obj("texture")?;
        let ext_v = v.get("extensions").filter(|x| !x.is_null());
        let basisu = ext_v
            .and_then(|e| e.get("KHR_texture_basisu"))
            .filter(|x| !x.is_null())
            .map(ImageIndex::from_json)
            .transpose()?;
        let webp = ext_v
            .and_then(|e| e.get("EXT_texture_webp"))
            .filter(|x| !x.is_null())
            .map(ImageIndex::from_json)
            .transpose()?;
        Ok(Self {
            sampler: v
                .get("sampler")
                .filter(|x| !x.is_null())
                .map(|x| x.req_usize("texture.sampler"))
                .transpose()?,
            source: v
                .get("source")
                .filter(|x| !x.is_null())
                .map(|x| x.req_usize("texture.source"))
                .transpose()?,
            extensions: SourceExtensions { basisu, webp },
        })
    }

    fn image_index(&self) -> Option<usize> {
        self.extensions
            .basisu
            .as_ref()
            .or(self.extensions.webp.as_ref())
            .map(|ext| ext.source)
            .or(self.source)
    }
}

struct ImageIndex {
    source: usize,
}

impl ImageIndex {
    fn from_json(v: &JsonVal) -> Result<Self> {
        let _ = v.req_obj("texture.extension")?;
        Ok(Self {
            source: v
                .get("source")
                .context("texture extension missing source")?
                .req_usize("texture.extension.source")?,
        })
    }
}

struct Map {
    index: usize,
    tex_coord: usize,
    scale: Option<f32>,
    strength: Option<f32>,
    extensions: MapExtensions,
}

#[derive(Default)]
struct MapExtensions {
    transform: Option<UvTransform>,
}

struct UvTransform {
    tex_coord: Option<usize>,
    offset: Option<[f32; 2]>,
    rotation: Option<f32>,
    scale: Option<[f32; 2]>,
}

impl Map {
    fn from_json(v: &JsonVal) -> Result<Self> {
        let _ = v.req_obj("textureInfo")?;
        let transform = v
            .get("extensions")
            .and_then(|e| e.get("KHR_texture_transform"))
            .filter(|x| !x.is_null())
            .map(|t| {
                let _ = t.req_obj("KHR_texture_transform")?;
                Ok::<_, anyhow::Error>(UvTransform {
                    tex_coord: t
                        .get("texCoord")
                        .filter(|x| !x.is_null())
                        .map(|x| x.req_usize("transform.texCoord"))
                        .transpose()?,
                    offset: t
                        .get("offset")
                        .filter(|x| !x.is_null())
                        .map(|x| x.req_f32_arr("transform.offset"))
                        .transpose()?,
                    rotation: t
                        .get("rotation")
                        .filter(|x| !x.is_null())
                        .map(|x| x.req_f32("transform.rotation"))
                        .transpose()?,
                    scale: t
                        .get("scale")
                        .filter(|x| !x.is_null())
                        .map(|x| x.req_f32_arr("transform.scale"))
                        .transpose()?,
                })
            })
            .transpose()?;
        Ok(Self {
            index: v
                .get("index")
                .context("textureInfo missing index")?
                .req_usize("textureInfo.index")?,
            tex_coord: v
                .get("texCoord")
                .filter(|x| !x.is_null())
                .map(|x| x.req_usize("textureInfo.texCoord"))
                .transpose()?
                .unwrap_or(0),
            scale: v
                .get("scale")
                .filter(|x| !x.is_null())
                .map(|x| x.req_f32("textureInfo.scale"))
                .transpose()?,
            strength: v
                .get("strength")
                .filter(|x| !x.is_null())
                .map(|x| x.req_f32("textureInfo.strength"))
                .transpose()?,
            extensions: MapExtensions { transform },
        })
    }
}

#[derive(Default)]
struct Pbr {
    base_color_factor: Option<[f32; 4]>,
    metallic_factor: Option<f32>,
    roughness_factor: Option<f32>,
    base_color_texture: Option<Map>,
    metallic_roughness_texture: Option<Map>,
}

#[derive(Default)]
struct Extensions {
    unlit: Option<()>,
    strength: Option<Strength>,
    clearcoat: Option<Clearcoat>,
    sheen: Option<Sheen>,
    transmission: Option<Transmission>,
    ior: Option<Ior>,
    iridescence: Option<Iridescence>,
    specular: Option<Specular>,
    volume: Option<Volume>,
    anisotropy: Option<Anisotropy>,
    mtoon: Option<MToonExt>,
}

struct Strength {
    value: Option<f32>,
}

#[derive(Default)]
struct Clearcoat {
    clearcoat_factor: Option<f32>,
    clearcoat_roughness_factor: Option<f32>,
}

#[derive(Default)]
struct Sheen {
    sheen_color_factor: Option<[f32; 3]>,
    sheen_roughness_factor: Option<f32>,
}

#[derive(Default)]
struct Transmission {
    transmission_factor: Option<f32>,
}

#[derive(Default)]
struct Ior {
    ior: Option<f32>,
}

#[derive(Default)]
struct Iridescence {
    iridescence_factor: Option<f32>,
}

#[derive(Default)]
struct Specular {
    specular_factor: Option<f32>,
    specular_color_factor: Option<[f32; 3]>,
}

#[derive(Default)]
struct Volume {
    thickness_factor: Option<f32>,
    attenuation_color: Option<[f32; 3]>,
    attenuation_distance: Option<f32>,
}

#[derive(Default)]
struct Anisotropy {
    anisotropy_strength: Option<f32>,
    anisotropy_rotation: Option<f32>,
}

#[allow(clippy::struct_field_names)]
#[derive(Default)]
struct MToonExt {
    shade_color_factor: Option<[f32; 3]>,
    shade_multiply_texture: Option<Map>,
    shading_shift_factor: Option<f32>,
    shading_toony_factor: Option<f32>,
    parametric_rim_color_factor: Option<[f32; 3]>,
    parametric_rim_fresnel_power_factor: Option<f32>,
    parametric_rim_lift_factor: Option<f32>,
    matcap_factor: Option<[f32; 3]>,
    matcap_texture: Option<Map>,
    outline_width_factor: Option<f32>,
    outline_color_factor: Option<[f32; 3]>,
    outline_lighting_mix_factor: Option<f32>,
    gi_equalization_factor: Option<f32>,
}

#[derive(Default)]
pub(super) struct Description {
    name: String,
    pbr_metallic_roughness: Pbr,
    double_sided: bool,
    alpha_mode: Option<String>,
    alpha_cutoff: Option<f32>,
    emissive_factor: [f32; 3],
    normal_texture: Option<Map>,
    emissive_texture: Option<Map>,
    occlusion_texture: Option<Map>,
    extensions: Extensions,
}

impl Description {
    #[allow(clippy::too_many_lines)]
    pub(super) fn from_json(v: &JsonVal) -> Result<Self> {
        let _ = v.req_obj("material")?;
        let opt_f32 = |o: &JsonVal, k: &str| -> Result<Option<f32>> {
            o.get(k)
                .filter(|x| !x.is_null())
                .map(|x| x.req_f32(k))
                .transpose()
        };
        let opt_f32_3 = |o: &JsonVal, k: &str| -> Result<Option<[f32; 3]>> {
            o.get(k)
                .filter(|x| !x.is_null())
                .map(|x| x.req_f32_arr(k))
                .transpose()
        };
        let opt_map = |o: &JsonVal, k: &str| -> Result<Option<Map>> {
            o.get(k)
                .filter(|x| !x.is_null())
                .map(Map::from_json)
                .transpose()
        };
        let pbr_metallic_roughness =
            if let Some(p) = v.get("pbrMetallicRoughness").filter(|x| !x.is_null()) {
                let _ = p.req_obj("pbrMetallicRoughness")?;
                Pbr {
                    base_color_factor: p
                        .get("baseColorFactor")
                        .filter(|x| !x.is_null())
                        .map(|x| x.req_f32_arr("baseColorFactor"))
                        .transpose()?,
                    metallic_factor: opt_f32(p, "metallicFactor")?,
                    roughness_factor: opt_f32(p, "roughnessFactor")?,
                    base_color_texture: opt_map(p, "baseColorTexture")?,
                    metallic_roughness_texture: opt_map(p, "metallicRoughnessTexture")?,
                }
            } else {
                Pbr::default()
            };
        let mut extensions = Extensions::default();
        if let Some(e) = v.get("extensions").filter(|x| !x.is_null()) {
            let _ = e.req_obj("material.extensions")?;
            if e.get("KHR_materials_unlit").is_some_and(|x| !x.is_null()) {
                extensions.unlit = Some(());
            }
            if let Some(s) = e
                .get("KHR_materials_emissive_strength")
                .filter(|x| !x.is_null())
            {
                extensions.strength = Some(Strength {
                    value: opt_f32(s, "emissiveStrength")?,
                });
            }
            if let Some(c) = e.get("KHR_materials_clearcoat").filter(|x| !x.is_null()) {
                extensions.clearcoat = Some(Clearcoat {
                    clearcoat_factor: opt_f32(c, "clearcoatFactor")?,
                    clearcoat_roughness_factor: opt_f32(c, "clearcoatRoughnessFactor")?,
                });
            }
            if let Some(s) = e.get("KHR_materials_sheen").filter(|x| !x.is_null()) {
                extensions.sheen = Some(Sheen {
                    sheen_color_factor: opt_f32_3(s, "sheenColorFactor")?,
                    sheen_roughness_factor: opt_f32(s, "sheenRoughnessFactor")?,
                });
            }
            if let Some(t) = e.get("KHR_materials_transmission").filter(|x| !x.is_null()) {
                extensions.transmission = Some(Transmission {
                    transmission_factor: opt_f32(t, "transmissionFactor")?,
                });
            }
            if let Some(i) = e.get("KHR_materials_ior").filter(|x| !x.is_null()) {
                extensions.ior = Some(Ior {
                    ior: opt_f32(i, "ior")?,
                });
            }
            if let Some(ir) = e.get("KHR_materials_iridescence").filter(|x| !x.is_null()) {
                extensions.iridescence = Some(Iridescence {
                    iridescence_factor: opt_f32(ir, "iridescenceFactor")?,
                });
            }
            if let Some(sp) = e.get("KHR_materials_specular").filter(|x| !x.is_null()) {
                extensions.specular = Some(Specular {
                    specular_factor: opt_f32(sp, "specularFactor")?,
                    specular_color_factor: opt_f32_3(sp, "specularColorFactor")?,
                });
            }
            if let Some(vol) = e.get("KHR_materials_volume").filter(|x| !x.is_null()) {
                extensions.volume = Some(Volume {
                    thickness_factor: opt_f32(vol, "thicknessFactor")?,
                    attenuation_color: opt_f32_3(vol, "attenuationColor")?,
                    attenuation_distance: opt_f32(vol, "attenuationDistance")?,
                });
            }
            if let Some(an) = e.get("KHR_materials_anisotropy").filter(|x| !x.is_null()) {
                extensions.anisotropy = Some(Anisotropy {
                    anisotropy_strength: opt_f32(an, "anisotropyStrength")?,
                    anisotropy_rotation: opt_f32(an, "anisotropyRotation")?,
                });
            }
            if let Some(mt) = e.get("VRMC_materials_mtoon").filter(|x| !x.is_null()) {
                extensions.mtoon = Some(MToonExt {
                    shade_color_factor: opt_f32_3(mt, "shadeColorFactor")?,
                    shade_multiply_texture: opt_map(mt, "shadeMultiplyTexture")?,
                    shading_shift_factor: opt_f32(mt, "shadingShiftFactor")?,
                    shading_toony_factor: opt_f32(mt, "shadingToonyFactor")?,
                    parametric_rim_color_factor: opt_f32_3(mt, "parametricRimColorFactor")?,
                    parametric_rim_fresnel_power_factor: opt_f32(
                        mt,
                        "parametricRimFresnelPowerFactor",
                    )?,
                    parametric_rim_lift_factor: opt_f32(mt, "parametricRimLiftFactor")?,
                    matcap_factor: opt_f32_3(mt, "matcapFactor")?,
                    matcap_texture: opt_map(mt, "matcapTexture")?,
                    outline_width_factor: opt_f32(mt, "outlineWidthFactor")?,
                    outline_color_factor: opt_f32_3(mt, "outlineColorFactor")?,
                    outline_lighting_mix_factor: opt_f32(mt, "outlineLightingMixFactor")?,
                    gi_equalization_factor: opt_f32(mt, "giEqualizationFactor")?,
                });
            }
        }
        Ok(Self {
            name: v
                .get("name")
                .and_then(JsonVal::as_str)
                .unwrap_or("")
                .to_owned(),
            pbr_metallic_roughness,
            double_sided: v
                .get("doubleSided")
                .filter(|x| !x.is_null())
                .map(|x| x.req_bool("material.doubleSided"))
                .transpose()?
                .unwrap_or(false),
            alpha_mode: v
                .get("alphaMode")
                .filter(|x| !x.is_null())
                .map(|x| x.req_str("material.alphaMode").map(str::to_owned))
                .transpose()?,
            alpha_cutoff: opt_f32(v, "alphaCutoff")?,
            emissive_factor: opt_f32_3(v, "emissiveFactor")?.unwrap_or([0.0; 3]),
            normal_texture: opt_map(v, "normalTexture")?,
            emissive_texture: opt_map(v, "emissiveTexture")?,
            occlusion_texture: opt_map(v, "occlusionTexture")?,
            extensions,
        })
    }
}

fn clamp_ext_roughness(val: f32) -> f32 {
    if val.is_finite() && (0.0..=1.0).contains(&val) {
        val.max(0.04)
    } else {
        val
    }
}

fn clamp_finite(val: f32, min: f32, max: f32) -> f32 {
    if val.is_finite() {
        val.clamp(min, max)
    } else {
        val
    }
}

fn clamp_non_neg(val: f32) -> f32 {
    if val.is_finite() { val.max(0.0) } else { val }
}

fn clamp_non_neg_rgb(rgb: [f32; 3]) -> [f32; 3] {
    rgb.map(clamp_non_neg)
}

fn apply_pbr_extensions(material: &mut Material, ext: &Extensions) {
    if let Some(coat) = &ext.clearcoat {
        material.clearcoat = coat.clearcoat_factor.unwrap_or(0.0);
        material.clearcoat_roughness =
            clamp_ext_roughness(coat.clearcoat_roughness_factor.unwrap_or(0.0));
    }
    if let Some(sheen) = &ext.sheen {
        material.sheen_color = sheen.sheen_color_factor.unwrap_or([0.0; 3]);
        material.sheen_roughness = clamp_ext_roughness(sheen.sheen_roughness_factor.unwrap_or(0.0));
    }
    if let Some(trans) = &ext.transmission {
        material.transmission = trans.transmission_factor.unwrap_or(0.0);
    }
    if let Some(ior_ext) = &ext.ior {
        let val = ior_ext.ior.unwrap_or(1.5);
        material.ior = if val.is_finite() && val >= 0.0 {
            val.clamp(1.0, 2.5)
        } else {
            val
        };
    }
    if let Some(irid) = &ext.iridescence {
        material.iridescence = irid.iridescence_factor.unwrap_or(0.0);
    }
    if let Some(spec) = &ext.specular {
        material.specular_intensity = spec.specular_factor.unwrap_or(1.0);
        material.specular_color = spec.specular_color_factor.unwrap_or([1.0; 3]);
    }
    if let Some(vol) = &ext.volume {
        material.thickness = vol.thickness_factor.unwrap_or(0.0);
        material.attenuation_color = vol.attenuation_color.unwrap_or([1.0; 3]);
        material.attenuation_distance = vol.attenuation_distance.unwrap_or(0.0);
    }
    if let Some(aniso) = &ext.anisotropy {
        material.anisotropy = aniso.anisotropy_strength.unwrap_or(0.0);
        material.anisotropy_rotation = aniso.anisotropy_rotation.unwrap_or(0.0);
    }
    if let Some(mt) = &ext.mtoon {
        let def = crate::MToonParams::default();
        material.mtoon = Some(crate::MToonParams {
            shade_color: clamp_non_neg_rgb(mt.shade_color_factor.unwrap_or(def.shade_color)),
            shading_shift: clamp_finite(
                mt.shading_shift_factor.unwrap_or(def.shading_shift),
                -1.0,
                1.0,
            ),
            shading_toony: clamp_finite(
                mt.shading_toony_factor.unwrap_or(def.shading_toony),
                0.0,
                1.0,
            ),
            rim_color: clamp_non_neg_rgb(mt.parametric_rim_color_factor.unwrap_or(def.rim_color)),
            rim_fresnel_power: clamp_non_neg(
                mt.parametric_rim_fresnel_power_factor
                    .unwrap_or(def.rim_fresnel_power),
            ),
            rim_lift: mt.parametric_rim_lift_factor.unwrap_or(def.rim_lift),
            matcap_factor: clamp_non_neg_rgb(mt.matcap_factor.unwrap_or(def.matcap_factor)),
            outline_width: clamp_non_neg(mt.outline_width_factor.unwrap_or(def.outline_width)),
            outline_color: clamp_non_neg_rgb(mt.outline_color_factor.unwrap_or(def.outline_color)),
            outline_lighting_mix: clamp_finite(
                mt.outline_lighting_mix_factor
                    .unwrap_or(def.outline_lighting_mix),
                0.0,
                1.0,
            ),
            shade_multiply_texture: None,
            matcap_texture: None,
        });
        if let Some(gi) = mt.gi_equalization_factor {
            material.stylized_param = clamp_finite(gi, 0.0, 1.0);
        }
    }
}

fn parse_sampler_wrap(code: Option<u32>) -> Result<SamplerWrap> {
    match code.unwrap_or(10_497) {
        10_497 => Ok(SamplerWrap::Repeat),
        33_071 => Ok(SamplerWrap::ClampToEdge),
        33_648 => Ok(SamplerWrap::MirroredRepeat),
        _ => bail!("invalid sampler wrap mode"),
    }
}

fn is_nearest_mag_filter(code: Option<u32>) -> Result<bool> {
    match code {
        None | Some(9729) => Ok(false),
        Some(9728) => Ok(true),
        Some(_) => bail!("invalid sampler magFilter"),
    }
}

fn is_nearest_min_filter(code: Option<u32>) -> Result<bool> {
    match code {
        None | Some(9729 | 9985 | 9987) => Ok(false),
        Some(9728 | 9984 | 9986) => Ok(true),
        Some(_) => bail!("invalid sampler minFilter"),
    }
}

impl Importer<'_> {
    #[allow(clippy::too_many_lines)]
    pub(super) fn material(&mut self, index: Option<usize>) -> Result<usize> {
        let cached = match index {
            Some(i) => self.materials.get(i).copied().flatten(),
            None => self.default_material,
        };
        if let Some(id) = cached {
            return Ok(id);
        }
        let default = Description::default();
        let desc = match index {
            Some(i) => self
                .doc
                .materials
                .get(i)
                .context("invalid material index")?,
            None => &default,
        };
        let pbr = &desc.pbr_metallic_roughness;
        let strength = desc
            .extensions
            .strength
            .as_ref()
            .and_then(|s| s.value)
            .unwrap_or(1.);
        let emissive = desc.emissive_factor.map(|v| v * strength);
        ensure!(
            emissive.iter().all(|n| n.is_finite() && *n >= 0.),
            "invalid emissive factor"
        );
        let (alpha_cutoff, blend) = match desc.alpha_mode.as_deref().unwrap_or("OPAQUE") {
            "OPAQUE" => (0., false),
            "MASK" => (desc.alpha_cutoff.unwrap_or(0.5), false),
            "BLEND" => (0., true),
            _ => bail!("invalid material alpha mode"),
        };
        let mut material = Material {
            name: desc.name.clone(),
            base_color: pbr.base_color_factor.unwrap_or([1.; 4]),
            metallic: pbr.metallic_factor.unwrap_or(1.),
            roughness: pbr.roughness_factor.unwrap_or(1.),
            emissive,
            base_map: self.map(pbr.base_color_texture.as_ref())?,
            normal_map: self.map(desc.normal_texture.as_ref())?,
            mr_map: self.map(pbr.metallic_roughness_texture.as_ref())?,
            emissive_map: self.map(desc.emissive_texture.as_ref())?,
            normal_scale: desc
                .normal_texture
                .as_ref()
                .and_then(|m| m.scale)
                .unwrap_or(1.),
            occlusion: self.map(desc.occlusion_texture.as_ref())?,
            occlusion_strength: desc
                .occlusion_texture
                .as_ref()
                .and_then(|m| m.strength)
                .unwrap_or(1.),
            alpha_cutoff,
            blend,
            double_sided: desc.double_sided,
            unlit: desc.extensions.unlit.is_some(),
            ..Material::default()
        };
        apply_pbr_extensions(&mut material, &desc.extensions);
        if let Some(mt_ext) = &desc.extensions.mtoon
            && let Some(mt) = material.mtoon.as_mut()
        {
            mt.shade_multiply_texture = self.map(mt_ext.shade_multiply_texture.as_ref())?;
            mt.matcap_texture = self.map(mt_ext.matcap_texture.as_ref())?;
        }
        if material.mtoon.is_none()
            && let Some(mat_idx) = index
            && let Some(legacy) = self.vrm.find_legacy_material(mat_idx, &desc.name).cloned()
            && let Some(mut mtoon) = legacy.mtoon
        {
            if let Some(tex_idx) = legacy.shade_texture_index
                && tex_idx < self.doc.textures.len()
            {
                let tmp = Map {
                    index: tex_idx,
                    tex_coord: 0,
                    scale: None,
                    strength: None,
                    extensions: MapExtensions::default(),
                };
                mtoon.shade_multiply_texture = self.map(Some(&tmp))?;
            }
            if let Some(tex_idx) = legacy.matcap_texture_index
                && tex_idx < self.doc.textures.len()
            {
                let tmp = Map {
                    index: tex_idx,
                    tex_coord: 0,
                    scale: None,
                    strength: None,
                    extensions: MapExtensions::default(),
                };
                mtoon.matcap_texture = self.map(Some(&tmp))?;
            }
            material.mtoon = Some(mtoon);
            if let Some(gi) = legacy.gi_equalization {
                material.stylized_param = gi;
            }
        }
        material.validate(self.scene.textures.len())?;
        let id = self.scene.materials.len();
        self.scene.materials.push(material);
        match index {
            Some(i) => self.materials[i] = Some(id),
            None => self.default_material = Some(id),
        }
        Ok(id)
    }

    fn resolve_sampler(&self, sampler: Option<usize>) -> Result<TextureSampler> {
        let Some(index) = sampler else {
            return Ok(if self.honor_mipmaps {
                TextureSampler::linear_mipmapped()
            } else {
                TextureSampler::default()
            });
        };
        let s = self
            .doc
            .samplers
            .get(index)
            .context("invalid sampler index")?;
        let filter = if is_nearest_mag_filter(s.mag_filter)? || is_nearest_min_filter(s.min_filter)?
        {
            SamplerFilter::Nearest
        } else {
            SamplerFilter::Linear
        };
        let mipmaps = self.honor_mipmaps && matches!(s.min_filter, None | Some(9984..=9987));
        Ok(TextureSampler {
            wrap_u: parse_sampler_wrap(s.wrap_s)?,
            wrap_v: parse_sampler_wrap(s.wrap_t)?,
            filter,
            is_hdr_rgbm: false,
            linear: false,
            mipmaps,
            anisotropy: 0,
        })
    }

    fn map(&mut self, map: Option<&Map>) -> Result<Option<TextureRef>> {
        let Some(map) = map else { return Ok(None) };
        let tr = map.extensions.transform.as_ref();
        let uv = tr.and_then(|t| t.tex_coord).unwrap_or(map.tex_coord);
        ensure!(uv <= 1, "only TEXCOORD_0 and TEXCOORD_1 are supported");
        let src = self
            .doc
            .textures
            .get(map.index)
            .context("invalid texture index")?;
        let image = src
            .image_index()
            .context("texture has no supported source")?;
        let sampler = self.resolve_sampler(src.sampler)?;

        // The same image can have many independent UV transforms and color usages,
        // while differing samplers require distinct Scene::textures slots.
        let texture = if let Some(&(_, id)) =
            self.images.iter().find(|(k, _)| *k == (image, sampler))
        {
            id
        } else {
            let id = if let Some(existing) = self.decoded_images.get(image).copied().flatten()
                && self
                    .predecoded_sources
                    .get(existing)
                    .is_some_and(Option::is_none)
            {
                ensure!(
                    self.scene.textures.len() < 2048,
                    "too many resident textures"
                );
                if let Some(existing_ct) = self.scene.compressed_texture_for(existing).cloned() {
                    let fallback = self.scene.textures[existing].rgba.clone();
                    let held = existing_ct.byte_len().saturating_add(fallback.len());
                    self.held_bytes = self
                        .held_bytes
                        .checked_sub(held)
                        .context("texture memory budget exceeded")?;
                    let id = push_compressed_with_sampler(
                        &mut self.scene,
                        existing_ct,
                        fallback,
                        sampler,
                    )?;
                    self.predecoded_sources.push(None);
                    id
                } else {
                    let cloned = self.scene.textures[existing].clone();
                    self.held_bytes = self
                        .held_bytes
                        .checked_sub(cloned.rgba.len())
                        .context("texture memory budget exceeded")?;
                    let id = self.scene.push_texture_with_sampler(cloned, sampler);
                    self.predecoded_sources.push(None);
                    id
                }
            } else {
                match self
                    .decode(image)
                    .with_context(|| format!("image {image}"))?
                {
                    DecodedImage::Rgba {
                        texture: pixels,
                        from_predecoded,
                    } => {
                        let id = self.scene.push_texture_with_sampler(pixels, sampler);
                        self.predecoded_sources
                            .push(from_predecoded.then_some(image));
                        id
                    }
                    DecodedImage::Compressed {
                        texture: ct,
                        fallback_rgba,
                    } => {
                        let id = push_compressed_with_sampler(
                            &mut self.scene,
                            ct,
                            fallback_rgba,
                            sampler,
                        )?;
                        self.predecoded_sources.push(None);
                        id
                    }
                }
            };
            self.images.push(((image, sampler), id));
            if let Some(slot) = self.decoded_images.get_mut(image)
                && slot.is_none()
            {
                *slot = Some(id);
            }
            id
        };
        Ok(Some(TextureRef {
            texture,
            offset: tr.and_then(|t| t.offset).unwrap_or_default(),
            scale: tr.and_then(|t| t.scale).unwrap_or([1.; 2]),
            rotation: tr.and_then(|t| t.rotation).unwrap_or_default(),
        }))
    }

    #[allow(clippy::too_many_lines)]
    fn decode(&mut self, index: usize) -> Result<DecodedImage> {
        let image = self.doc.images.get(index).context("invalid image index")?;
        let buffer_view = image.buffer_view;
        let mime_type = image.mime_type.as_str();
        ensure!(
            self.scene.textures.len() < 2048,
            "too many resident textures"
        );
        let data = self.data.image(buffer_view)?;
        ensure!(data.len() <= 64 << 20, "image payload exceeds 64 MiB");
        self.encoded_bytes_left = self
            .encoded_bytes_left
            .checked_sub(data.len())
            .context("encoded image budget exceeded")?;

        if mime_type == "image/ktx2" || data.starts_with(&crate::ktx2::KTX2_MAGIC) {
            if let Some(pre_ct) = self
                .pretranscoded_ktx2
                .get_mut(index)
                .and_then(Option::take)
            {
                let held: usize = pre_ct.levels.iter().map(|l| l.bytes.len()).sum();
                self.held_bytes = self
                    .held_bytes
                    .checked_sub(held)
                    .context("texture memory budget exceeded")?;
                return Ok(DecodedImage::Compressed {
                    texture: pre_ct,
                    fallback_rgba: Vec::new(),
                });
            }
            if let Some(pre) = self.predecoded.get_mut(index).and_then(Option::take) {
                return Ok(DecodedImage::Rgba {
                    texture: accept_predecoded(
                        pre,
                        self.edge,
                        &mut self.pixel_budget,
                        &mut self.held_bytes,
                        &mut self.scene.warnings,
                    )?,
                    from_predecoded: true,
                });
            }
            return decode_ktx2_image(data, &mut self.pixel_budget, &mut self.held_bytes);
        }

        let format = match mime_type {
            "image/png" => EmbeddedFormat::Png,
            "image/jpeg" => EmbeddedFormat::Jpeg,
            "image/webp" => EmbeddedFormat::WebP,
            _ => bail!("unsupported embedded image format"),
        };

        if let Some(pre) = self.predecoded.get_mut(index).and_then(Option::take) {
            return Ok(DecodedImage::Rgba {
                texture: accept_predecoded(
                    pre,
                    self.edge,
                    &mut self.pixel_budget,
                    &mut self.held_bytes,
                    &mut self.scene.warnings,
                )?,
                from_predecoded: true,
            });
        }

        if format == EmbeddedFormat::Png
            && let Some(parsed) = parse_fast_png(data)
        {
            let pw = parsed.width;
            let ph = parsed.height;
            let decoded_bytes = u64::from(pw) * u64::from(ph) * u64::from(parsed.bpp);
            ensure!(decoded_bytes <= 128 << 20, "decoded image exceeds 128 MiB");
            let px_count = u64::from(pw) * u64::from(ph);
            let next_budget = self
                .pixel_budget
                .checked_sub(px_count)
                .context("decoded image budget exceeded")?;
            if let Some((mut raw, mut width, mut height)) =
                decode_fast_png(&parsed, self.edge, &mut self.png_scratch)
            {
                self.pixel_budget = next_budget;
                if pw.max(ph) > self.edge {
                    push_warning(
                        &mut self.scene.warnings,
                        "Large textures were downsampled to the configured size limit",
                    );
                    if width.max(height) > self.edge {
                        (raw, width, height) = downsample_rgba(raw, width, height, self.edge);
                    }
                }
                self.held_bytes = self
                    .held_bytes
                    .checked_sub(raw.len())
                    .context("texture memory budget exceeded")?;
                return Ok(DecodedImage::Rgba {
                    texture: Texture {
                        width,
                        height,
                        rgba: raw,
                    },
                    from_predecoded: false,
                });
            }
        }

        #[cfg(feature = "cpu-images")]
        {
            let img_fmt = match format {
                EmbeddedFormat::Png => ImageFormat::Png,
                EmbeddedFormat::Jpeg => ImageFormat::Jpeg,
                EmbeddedFormat::WebP => ImageFormat::WebP,
            };
            Ok(DecodedImage::Rgba {
                texture: decode_via_image_crate(
                    data,
                    img_fmt,
                    self.edge,
                    &mut self.pixel_budget,
                    &mut self.held_bytes,
                    &mut self.scene.warnings,
                )?,
                from_predecoded: false,
            })
        }
        #[cfg(all(not(feature = "cpu-images"), feature = "webp"))]
        if format == EmbeddedFormat::WebP {
            return Ok(DecodedImage::Rgba {
                texture: decode_via_webp_crate(
                    data,
                    self.edge,
                    &mut self.pixel_budget,
                    &mut self.held_bytes,
                    &mut self.scene.warnings,
                )?,
                from_predecoded: false,
            });
        }
        #[cfg(not(feature = "cpu-images"))]
        {
            let _ = format;
            bail!(
                "CPU JPEG/interlaced-PNG decoding is disabled in core-webgl; use KTX2 (KHR_texture_basisu), WebP (EXT_texture_webp), 8-bit PNG, or browser ImageBitmap (World.addGlbBitmaps)"
            )
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum EmbeddedFormat {
    Png,
    Jpeg,
    WebP,
}

enum DecodedImage {
    Rgba {
        texture: Texture,
        from_predecoded: bool,
    },
    Compressed {
        texture: crate::ktx2::CompressedTexture,
        fallback_rgba: Vec<u8>,
    },
}

fn push_compressed_with_sampler(
    scene: &mut crate::Scene,
    ct: crate::ktx2::CompressedTexture,
    fallback_rgba: Vec<u8>,
    sampler: TextureSampler,
) -> Result<usize> {
    let id = scene.push_compressed_texture(ct, fallback_rgba)?;
    if sampler != TextureSampler::default() || !scene.texture_samplers.is_empty() {
        scene.set_texture_sampler(id, sampler)?;
    }
    Ok(id)
}

fn decode_ktx2_image(
    data: &[u8],
    pixel_budget: &mut u64,
    held_bytes: &mut usize,
) -> Result<DecodedImage> {
    let decoded = crate::ktx2::decode_ktx2_lazy(data)?;
    let px_count = u64::from(decoded.texture.width) * u64::from(decoded.texture.height);
    *pixel_budget = pixel_budget
        .checked_sub(px_count)
        .context("decoded image budget exceeded")?;
    let held = decoded
        .texture
        .byte_len()
        .saturating_add(decoded.fallback_rgba.len());
    *held_bytes = held_bytes
        .checked_sub(held)
        .context("texture memory budget exceeded")?;
    Ok(DecodedImage::Compressed {
        texture: decoded.texture,
        fallback_rgba: decoded.fallback_rgba,
    })
}

#[cfg(all(not(feature = "cpu-images"), feature = "webp"))]
fn decode_via_webp_crate(
    data: &[u8],
    edge: u32,
    pixel_budget: &mut u64,
    held_bytes: &mut usize,
    warnings: &mut Vec<String>,
) -> Result<Texture> {
    let mut decoder = image_webp::WebPDecoder::new(std::io::Cursor::new(data))
        .context("invalid embedded WebP image")?;
    let (width, height) = decoder.dimensions();
    ensure!(
        (1..=4096).contains(&width) && (1..=4096).contains(&height),
        "WebP image dimensions out of 1..=4096 range"
    );
    let px_count = u64::from(width) * u64::from(height);
    let out_bytes = decoder
        .output_buffer_size()
        .context("WebP decoded size overflow")?;
    ensure!(out_bytes <= 128 << 20, "decoded WebP exceeds 128 MiB");
    *pixel_budget = pixel_budget
        .checked_sub(px_count)
        .context("decoded image budget exceeded")?;
    let has_alpha = decoder.has_alpha();
    let mut raw = vec![0_u8; out_bytes];
    decoder
        .read_image(&mut raw)
        .context("failed to decode embedded WebP image")?;
    let mut rgba = if has_alpha {
        raw
    } else {
        let mut expanded = Vec::with_capacity(usize::try_from(px_count * 4).unwrap_or(0));
        for px in raw.chunks_exact(3) {
            expanded.extend_from_slice(&[px[0], px[1], px[2], 255]);
        }
        expanded
    };
    let (mut out_w, mut out_h) = (width, height);
    if out_w.max(out_h) > edge {
        push_warning(
            warnings,
            "Large textures were downsampled to the configured size limit",
        );
        (rgba, out_w, out_h) = downsample_rgba(rgba, out_w, out_h, edge);
    }
    *held_bytes = held_bytes
        .checked_sub(rgba.len())
        .context("texture memory budget exceeded")?;
    Ok(Texture {
        width: out_w,
        height: out_h,
        rgba,
    })
}

fn push_warning(warnings: &mut Vec<String>, warning: &str) {
    if !warnings.iter().any(|w| w == warning) {
        warnings.push(warning.to_owned());
    }
}

fn accept_predecoded(
    tex: Texture,
    edge: u32,
    pixel_budget: &mut u64,
    held_bytes: &mut usize,
    warnings: &mut Vec<String>,
) -> Result<Texture> {
    let Texture {
        mut width,
        mut height,
        mut rgba,
    } = tex;
    ensure!(
        (1..=4096).contains(&width) && (1..=4096).contains(&height),
        "invalid predecoded image dimensions"
    );
    let px_count = u64::from(width) * u64::from(height);
    let expected = usize::try_from(px_count * 4).context("decoded image too large")?;
    ensure!(
        rgba.len() == expected && expected <= (128 << 20),
        "invalid predecoded RGBA buffer"
    );
    *pixel_budget = pixel_budget
        .checked_sub(px_count)
        .context("decoded image budget exceeded")?;
    if width.max(height) > edge {
        push_warning(
            warnings,
            "Large textures were downsampled to the configured size limit",
        );
        (rgba, width, height) = downsample_rgba(rgba, width, height, edge);
    }
    *held_bytes = held_bytes
        .checked_sub(rgba.len())
        .context("texture memory budget exceeded")?;
    Ok(Texture {
        width,
        height,
        rgba,
    })
}

#[cfg(feature = "cpu-images")]
fn decode_via_image_crate(
    data: &[u8],
    format: ImageFormat,
    edge: u32,
    pixel_budget: &mut u64,
    held_bytes: &mut usize,
    warnings: &mut Vec<String>,
) -> Result<Texture> {
    let mut reader = ImageReader::with_format(Cursor::new(data), format);
    let mut limits = Limits::default();
    limits.max_image_width = Some(4096);
    limits.max_image_height = Some(4096);
    limits.max_alloc = Some(128 << 20);
    reader.limits(limits);
    let decoder = reader.into_decoder()?;
    ensure!(
        decoder.total_bytes() <= 128 << 20,
        "decoded image exceeds 128 MiB"
    );
    let (width, height) = decoder.dimensions();
    ensure!(width > 0 && height > 0, "empty image");
    *pixel_budget = pixel_budget
        .checked_sub(u64::from(width) * u64::from(height))
        .context("decoded image budget exceeded")?;

    let (mut raw, mut out_w, mut out_h) = decode_decoder_to_rgba(decoder, width, height)?;
    if out_w.max(out_h) > edge {
        push_warning(
            warnings,
            "Large textures were downsampled to the configured size limit",
        );
        (raw, out_w, out_h) = downsample_rgba(raw, out_w, out_h, edge);
    }
    *held_bytes = held_bytes
        .checked_sub(raw.len())
        .context("texture memory budget exceeded")?;
    Ok(Texture {
        width: out_w,
        height: out_h,
        rgba: raw,
    })
}

#[cfg(feature = "cpu-images")]
fn decode_decoder_to_rgba<D: ImageDecoder>(
    decoder: D,
    width: u32,
    height: u32,
) -> Result<(Vec<u8>, u32, u32)> {
    let color = decoder.color_type();
    let total = usize::try_from(decoder.total_bytes()).context("decoded image too large")?;
    let pixels = (width as usize) * (height as usize);
    match color {
        ColorType::Rgba8 => {
            let mut raw = vec![0u8; total];
            decoder.read_image(&mut raw)?;
            Ok((raw, width, height))
        }
        ColorType::Rgb8 => {
            let mut raw = Vec::with_capacity(pixels * 4);
            raw.resize(total, 0);
            decoder.read_image(&mut raw)?;
            raw.resize(pixels * 4, 255);
            let mut src_off = pixels * 3;
            let mut dst_off = pixels * 4;
            while src_off > 0 {
                src_off -= 3;
                dst_off -= 4;
                let r = raw[src_off];
                let g = raw[src_off + 1];
                let b = raw[src_off + 2];
                raw[dst_off] = r;
                raw[dst_off + 1] = g;
                raw[dst_off + 2] = b;
                raw[dst_off + 3] = 255;
            }
            Ok((raw, width, height))
        }
        _ => {
            let rgba = DynamicImage::from_decoder(decoder)?.into_rgba8();
            let (out_w, out_h) = (rgba.width(), rgba.height());
            Ok((rgba.into_raw(), out_w, out_h))
        }
    }
}

// === Fast Safe-Rust Streaming Fused PNG Decoder (8-bit non-interlaced) ===

struct FastPngHeader<'a> {
    width: u32,
    height: u32,
    color_type: u8,
    bpp: u8,
    single_idat: Option<&'a [u8]>,
    multi_idat: Vec<u8>,
    palette: [[u8; 4]; 256],
}

fn parse_fast_png(png: &[u8]) -> Option<FastPngHeader<'_>> {
    if png.len() < 33 || &png[..8] != b"\x89PNG\r\n\x1a\n" {
        return None;
    }
    let ihdr_len = u32::from_be_bytes(png[8..12].try_into().ok()?);
    if ihdr_len != 13 || &png[12..16] != b"IHDR" {
        return None;
    }
    let width = u32::from_be_bytes(png[16..20].try_into().ok()?);
    let height = u32::from_be_bytes(png[20..24].try_into().ok()?);
    let bit_depth = png[24];
    let color_type = png[25];
    if bit_depth != 8
        || png[26] != 0
        || png[27] != 0
        || png[28] != 0
        || width == 0
        || height == 0
        || width > 4096
        || height > 4096
    {
        return None;
    }
    let bpp = match color_type {
        0 | 3 => 1,
        2 => 3,
        4 => 2,
        6 => 4,
        _ => return None,
    };

    let mut pos = 33usize;
    let mut single_idat: Option<&[u8]> = None;
    let mut multi_idat: Vec<u8> = Vec::new();
    let mut plte: Option<&[u8]> = None;
    let mut trns: Option<&[u8]> = None;
    let mut saw_iend = false;

    while pos + 12 <= png.len() {
        let clen = u32::from_be_bytes(png[pos..pos + 4].try_into().ok()?) as usize;
        let ctype = &png[pos + 4..pos + 8];
        let cstart = pos + 8;
        let cend = cstart.checked_add(clen)?;
        if cend + 4 > png.len() {
            return None;
        }
        let chunk = &png[cstart..cend];
        match ctype {
            b"PLTE" => plte = Some(chunk),
            b"tRNS" => trns = Some(chunk),
            b"IDAT" => {
                if multi_idat.is_empty() {
                    if let Some(first) = single_idat {
                        multi_idat.reserve(first.len() + chunk.len());
                        multi_idat.extend_from_slice(first);
                        multi_idat.extend_from_slice(chunk);
                        single_idat = None;
                    } else {
                        single_idat = Some(chunk);
                    }
                } else {
                    multi_idat.extend_from_slice(chunk);
                }
            }
            b"IEND" => {
                saw_iend = true;
                break;
            }
            _ => {}
        }
        pos = cend + 4;
    }
    if !saw_iend || (color_type != 3 && trns.is_some()) {
        return None;
    }
    if multi_idat.is_empty() && single_idat.is_none() {
        return None;
    }
    let mut palette = [[0u8; 4]; 256];
    if color_type == 3 {
        let pal = plte?;
        if pal.is_empty() || !pal.len().is_multiple_of(3) || pal.len() > 768 {
            return None;
        }
        for (idx, rgb) in pal.chunks_exact(3).enumerate() {
            let alpha = trns.and_then(|t| t.get(idx).copied()).unwrap_or(255);
            palette[idx] = [rgb[0], rgb[1], rgb[2], alpha];
        }
    }
    Some(FastPngHeader {
        width,
        height,
        color_type,
        bpp,
        single_idat,
        multi_idat,
        palette,
    })
}

#[cfg(feature = "cpu-images")]
mod fast_png_simd {
    #[allow(clippy::wildcard_imports)]
    use super::*;
    #[inline]
    fn reverse_bits(val: u32, count: u32) -> usize {
        (val.reverse_bits() >> (32 - count)) as usize
    }

    #[inline]
    fn encode_huff_symbol(sym: usize, len: u32, is_lit: bool) -> Option<u32> {
        if is_lit {
            if sym < 256 {
                let sym_u32 = u32::try_from(sym).ok()?;
                Some(len | KIND_LIT | (sym_u32 << 16))
            } else if sym == 256 {
                Some(len | KIND_EOB)
            } else if sym <= 285 {
                let idx = sym - 257;
                Some(
                    len | KIND_LEN
                        | (u32::from(LEN_EXTRA[idx]) << 4)
                        | (u32::from(LEN_BASE[idx]) << 16),
                )
            } else {
                None
            }
        } else if sym < 30 {
            Some(len | (u32::from(DIST_EXTRA[sym]) << 4) | (u32::from(DIST_BASE[sym]) << 16))
        } else {
            None
        }
    }

    fn fill_double_literals(
        root_bits: usize,
        short_lits: &[(u8, u8, usize)],
        table: &mut [u32],
    ) -> Option<()> {
        let root_size = 1usize << root_bits;
        for &(s1, l1, r1) in short_lits {
            for &(s2, l2, r2) in short_lits {
                let tot = usize::from(l1) + usize::from(l2);
                if tot <= root_bits {
                    let tot_u32 = u32::try_from(tot).ok()?;
                    let entry = tot_u32
                        | KIND_LIT
                        | FLAG_DBL
                        | (u32::from(s1) << 16)
                        | (u32::from(s2) << 24);
                    let step = 1usize << tot;
                    let mut idx = r1 | (r2 << l1);
                    while idx < root_size {
                        table[idx] = entry;
                        idx += step;
                    }
                }
            }
        }
        Some(())
    }

    fn fill_huff_subtables(
        spec: HuffSpec,
        build: &HuffBuildScratch,
        table: &mut Vec<u32>,
    ) -> Option<()> {
        let root_size = 1usize << spec.root_bits;
        let root_bits_u32 = u32::try_from(spec.root_bits).ok()?;
        for (prefix, &sub_b) in build.sub_max.iter().enumerate() {
            if sub_b > 0 {
                let sub_off = table.len();
                let sub_off_u32 = u32::try_from(sub_off).ok()?;
                table[prefix] =
                    FLAG_SUB | root_bits_u32 | (u32::from(sub_b) << 4) | (sub_off_u32 << 16);
                table.resize(sub_off + (1usize << sub_b), 0);
            }
        }
        for &(sym, len, rev) in &build.sym_codes {
            let prefix = rev & (root_size - 1);
            let root_entry = table[prefix];
            let sub_bits = ((root_entry >> 4) & 15) as usize;
            let sub_off = (root_entry >> 16) as usize;
            let sub_len = usize::from(len) - spec.root_bits;
            let sub_len_u32 = u32::try_from(sub_len).ok()?;
            let entry = encode_huff_symbol(sym, sub_len_u32, spec.is_lit)?;
            let step = 1usize << sub_len;
            let sub_size = 1usize << sub_bits;
            let mut idx = rev >> spec.root_bits;
            while idx < sub_size {
                table[sub_off + idx] = entry;
                idx += step;
            }
        }
        Some(())
    }

    fn build_huff_into(
        lengths: &[u8],
        spec: HuffSpec,
        table: &mut Vec<u32>,
        build: &mut HuffBuildScratch,
    ) -> Option<()> {
        let mut count = [0u32; 16];
        let mut max_len = 0usize;
        for &len in lengths {
            if len > 15 {
                return None;
            }
            if len > 0 {
                count[usize::from(len)] += 1;
                max_len = max_len.max(usize::from(len));
            }
        }
        let root_size = 1usize << spec.root_bits;
        table.clear();
        table.resize(root_size, 0);
        if max_len == 0 {
            return Some(());
        }
        let mut next_code = [0u32; 16];
        let mut code = 0u32;
        for bits in 1..=15 {
            code = (code + count[bits - 1]) << 1;
            next_code[bits] = code;
        }
        if code + count[15] > (1 << 15) {
            return None;
        }

        build.sub_max.clear();
        build.sub_max.resize(root_size, 0);
        build.short_lits.clear();
        build.sym_codes.clear();

        let root_bits_u8 = u8::try_from(spec.root_bits).ok()?;
        for (sym, &len) in lengths.iter().enumerate() {
            if len == 0 {
                continue;
            }
            let assigned = next_code[usize::from(len)];
            next_code[usize::from(len)] += 1;
            let rev = reverse_bits(assigned, u32::from(len));
            if usize::from(len) <= spec.root_bits {
                let entry = encode_huff_symbol(sym, u32::from(len), spec.is_lit)?;
                if spec.allow_dbl && sym < 256 && usize::from(len) < spec.root_bits {
                    let sym_u8 = u8::try_from(sym).ok()?;
                    build.short_lits.push((sym_u8, len, rev));
                }
                let step = 1usize << len;
                let mut idx = rev;
                while idx < root_size {
                    table[idx] = entry;
                    idx += step;
                }
            } else {
                let prefix = rev & (root_size - 1);
                let sub_b = len - root_bits_u8;
                if sub_b > build.sub_max[prefix] {
                    build.sub_max[prefix] = sub_b;
                }
                build.sym_codes.push((sym, len, rev));
            }
        }

        if spec.allow_dbl && !build.short_lits.is_empty() {
            fill_double_literals(spec.root_bits, &build.short_lits, table)?;
        }
        fill_huff_subtables(spec, build, table)
    }

    struct BitReader<'a> {
        src: &'a [u8],
        pos: usize,
        buf: u64,
        bits: u32,
    }

    impl<'a> BitReader<'a> {
        fn new(src: &'a [u8]) -> Self {
            Self {
                src,
                pos: 0,
                buf: 0,
                bits: 0,
            }
        }

        #[inline]
        fn refill_fast(&mut self) {
            let word = u64::from_le_bytes(self.src[self.pos..self.pos + 8].try_into().unwrap());
            self.buf |= word << self.bits;
            let bytes = (63 - self.bits) >> 3;
            self.pos += bytes as usize;
            self.bits |= 0x38;
        }

        #[inline]
        fn refill(&mut self) {
            if self.pos + 8 <= self.src.len() {
                self.refill_fast();
            } else {
                while self.bits < 56 && self.pos < self.src.len() {
                    self.buf |= u64::from(self.src[self.pos]) << self.bits;
                    self.pos += 1;
                    self.bits += 8;
                }
            }
        }

        #[inline]
        fn read_bits(&mut self, count: u32) -> Option<u32> {
            if self.bits < count {
                self.refill();
            }
            if self.bits < count {
                return None;
            }
            #[allow(clippy::cast_possible_truncation)]
            let val = (self.buf & ((1u64 << count) - 1)) as u32;
            self.buf >>= count;
            self.bits -= count;
            Some(val)
        }

        #[inline]
        fn decode_table(&mut self, table: &[u32], mask: usize) -> Option<u32> {
            #[allow(clippy::cast_possible_truncation)]
            let mut entry = table[(self.buf as usize) & mask];
            if (entry & FLAG_SUB) != 0 {
                let root_b = entry & 15;
                self.buf >>= root_b;
                self.bits = self.bits.checked_sub(root_b)?;
                let sub_b = (entry >> 4) & 15;
                let off = (entry >> 16) as usize;
                #[allow(clippy::cast_possible_truncation)]
                let sub_idx = (self.buf as usize) & ((1usize << sub_b) - 1);
                entry = table[off + sub_idx];
            }
            let len = entry & 15;
            if len == 0 || self.bits < len {
                return None;
            }
            self.buf >>= len;
            self.bits -= len;
            Some(entry)
        }
    }

    fn read_dynamic_tables(br: &mut BitReader<'_>, scratch: &mut PngScratch) -> Option<()> {
        let hlit = br.read_bits(5)? as usize + 257;
        let hdist = br.read_bits(5)? as usize + 1;
        let hclen = br.read_bits(4)? as usize + 4;
        if hlit > 286 || hdist > 30 {
            return None;
        }
        let mut cl = [0u8; 19];
        for &slot in &CL_ORDER[..hclen] {
            #[allow(clippy::cast_possible_truncation)]
            {
                cl[slot] = br.read_bits(3)? as u8;
            }
        }
        build_huff_into(
            &cl,
            HuffSpec {
                root_bits: 7,
                is_lit: true,
                allow_dbl: false,
            },
            &mut scratch.cl_table,
            &mut scratch.huff_build,
        )?;

        let total_syms = hlit + hdist;
        scratch.lengths.clear();
        scratch.lengths.resize(total_syms, 0);
        let mut idx = 0usize;
        while idx < total_syms {
            br.refill();
            let entry = br.decode_table(&scratch.cl_table, 127)?;
            #[allow(clippy::cast_possible_truncation)]
            let sym = (entry >> 16) as u8;
            match sym {
                0..=15 => {
                    scratch.lengths[idx] = sym;
                    idx += 1;
                }
                16 => {
                    if idx == 0 {
                        return None;
                    }
                    let prev = scratch.lengths[idx - 1];
                    let rep = br.read_bits(2)? as usize + 3;
                    if idx + rep > total_syms {
                        return None;
                    }
                    scratch.lengths[idx..idx + rep].fill(prev);
                    idx += rep;
                }
                17 => {
                    let rep = br.read_bits(3)? as usize + 3;
                    if idx + rep > total_syms {
                        return None;
                    }
                    idx += rep;
                }
                18 => {
                    let rep = br.read_bits(7)? as usize + 11;
                    if idx + rep > total_syms {
                        return None;
                    }
                    idx += rep;
                }
                _ => return None,
            }
        }
        build_huff_into(
            &scratch.lengths[..hlit],
            HuffSpec {
                root_bits: LIT_BITS,
                is_lit: true,
                allow_dbl: true,
            },
            &mut scratch.lit_table,
            &mut scratch.huff_build,
        )?;
        build_huff_into(
            &scratch.lengths[hlit..total_syms],
            HuffSpec {
                root_bits: DIST_BITS,
                is_lit: false,
                allow_dbl: false,
            },
            &mut scratch.dist_table,
            &mut scratch.huff_build,
        )
    }

    #[inline]
    fn copy_lz77_arr16(out: &mut [u8], wp: usize, dist: usize, len: usize) {
        let start = wp - dist;
        if dist == 1 {
            let byte = out[start];
            if len <= 16 {
                out[wp..wp + 16].copy_from_slice(&[byte; 16]);
            } else {
                out[wp..wp + len].fill(byte);
            }
        } else if dist >= 16 {
            let c0: [u8; 16] = out[start..start + 16].try_into().unwrap();
            out[wp..wp + 16].copy_from_slice(&c0);
            if len > 16 {
                let mut off = 16;
                while off < len {
                    let chunk: [u8; 16] = out[start + off..start + off + 16].try_into().unwrap();
                    out[wp + off..wp + off + 16].copy_from_slice(&chunk);
                    off += 16;
                }
            }
        } else {
            let c0: [u8; 16] = out[start..start + 16].try_into().unwrap();
            out[wp..wp + 16].copy_from_slice(&c0);
            let mut off = dist;
            while off < len {
                let chunk: [u8; 16] = out[start + off..start + off + 16].try_into().unwrap();
                out[wp + off..wp + off + 16].copy_from_slice(&chunk);
                off += dist;
            }
        }
    }

    #[inline]
    fn copy_lz77_exact(out: &mut [u8], wp: usize, dist: usize, len: usize) {
        let src = wp - dist;
        if dist == 1 {
            let byte = out[src];
            out[wp..wp + len].fill(byte);
        } else if dist >= len {
            out.copy_within(src..src + len, wp);
        } else {
            let mut copied = dist;
            out.copy_within(src..src + dist, wp);
            while copied < len {
                let step = copied.min(len - copied);
                out.copy_within(wp..wp + step, wp + copied);
                copied += step;
            }
        }
    }

    #[inline]
    fn refill_inline(src: &[u8], pos: &mut usize, buf: &mut u64, nbits: &mut u32) {
        let word = u64::from_le_bytes(src[*pos..*pos + 8].try_into().unwrap());
        *buf |= word << *nbits;
        let adv = (63 - *nbits) >> 3;
        *pos += adv as usize;
        *nbits += adv * 8;
    }

    #[inline]
    fn decode_sub_fast(table: &[u32], entry: u32, cur_bits: &mut u64, used: &mut u32) -> u32 {
        let root_b = entry & 15;
        *cur_bits >>= root_b;
        *used += root_b;
        let sub_b = (entry >> 4) & 15;
        let off = (entry >> 16) as usize;
        #[allow(clippy::cast_possible_truncation)]
        let sub_idx = (*cur_bits as usize) & ((1usize << sub_b) - 1);
        table[off + sub_idx]
    }

    #[inline]
    #[allow(clippy::cast_possible_truncation)]
    fn emit_lit_pair(entry: u32, out: &mut [u8], wp: &mut usize) {
        out[*wp] = (entry >> 16) as u8;
        out[*wp + 1] = (entry >> 24) as u8;
        *wp += 1 + usize::from((entry & FLAG_DBL) != 0);
    }

    #[inline]
    #[allow(clippy::cast_possible_truncation)]
    fn decode_dist_fast(
        dt: &[u32],
        dt_root: &[u32; DIST_SIZE],
        cur_bits: &mut u64,
        used: &mut u32,
    ) -> Option<usize> {
        let mut dist_e = dt_root[(*cur_bits as usize) & DIST_MASK];
        if (dist_e & FLAG_SUB) != 0 {
            dist_e = decode_sub_fast(dt, dist_e, cur_bits, used);
        }
        let dist_bits = dist_e & 15;
        if dist_bits == 0 {
            return None;
        }
        *cur_bits >>= dist_bits;
        *used += dist_bits;
        let extra_d = (dist_e >> 4) & 15;
        let dist = (dist_e >> 16) as usize + ((*cur_bits & ((1u64 << extra_d) - 1)) as usize);
        *used += extra_d;
        Some(dist)
    }

    #[allow(clippy::cast_possible_truncation)]
    fn inflate_block_fast_flat(
        br: &mut BitReader<'_>,
        lt: &[u32],
        dt: &[u32],
        out: &mut [u8],
        wpos: &mut usize,
        expected_len: usize,
    ) -> Option<bool> {
        let lt_root: &[u32; LIT_SIZE] = lt.get(..LIT_SIZE)?.try_into().ok()?;
        let dt_root: &[u32; DIST_SIZE] = dt.get(..DIST_SIZE)?.try_into().ok()?;
        let src = br.src;
        let src_safe = src.len().saturating_sub(16);
        if br.pos >= src_safe || *wpos >= expected_len {
            return Some(false);
        }
        br.refill_fast();
        let mut pos = br.pos;
        let mut buf = br.buf;
        let mut nbits = br.bits;
        let mut wp = *wpos;
        let mut entry = lt_root[(buf as usize) & LIT_MASK];
        let mut hit_eob = false;

        while pos < src_safe && wp < expected_len {
            let mut cur_bits;
            if (entry & FAST_LIT_MASK) == 0 {
                let b1 = entry & 15;
                let e2 = lt_root[((buf >> b1) as usize) & LIT_MASK];
                let b2 = e2 & 15;
                let e3 = lt_root[((buf >> (b1 + b2)) as usize) & LIT_MASK];
                let b3 = e3 & 15;
                let e4 = lt_root[((buf >> (b1 + b2 + b3)) as usize) & LIT_MASK];
                emit_lit_pair(entry, out, &mut wp);
                if (e2 & FAST_LIT_MASK) == 0 {
                    emit_lit_pair(e2, out, &mut wp);
                    if (e3 & FAST_LIT_MASK) == 0 {
                        emit_lit_pair(e3, out, &mut wp);
                        let tot = b1 + b2 + b3;
                        buf >>= tot;
                        nbits -= tot;
                        refill_inline(src, &mut pos, &mut buf, &mut nbits);
                        entry = e4;
                        continue;
                    }
                    let tot = b1 + b2;
                    buf >>= tot;
                    nbits -= tot;
                    refill_inline(src, &mut pos, &mut buf, &mut nbits);
                    entry = e3;
                    cur_bits = buf;
                } else {
                    buf >>= b1;
                    nbits -= b1;
                    if nbits < 48 {
                        refill_inline(src, &mut pos, &mut buf, &mut nbits);
                    }
                    entry = e2;
                    cur_bits = buf;
                }
            } else {
                cur_bits = buf;
            }

            let mut used = 0u32;
            if (entry & FLAG_SUB) != 0 {
                entry = decode_sub_fast(lt, entry, &mut cur_bits, &mut used);
            }
            let lit_bits = entry & 15;
            if lit_bits == 0 {
                return None;
            }
            cur_bits >>= lit_bits;
            used += lit_bits;
            let kind = entry & (3 << 8);
            if kind == KIND_LIT {
                let lit_byte = (entry >> 16) as u8;
                buf >>= used;
                nbits -= used;
                refill_inline(src, &mut pos, &mut buf, &mut nbits);
                entry = lt_root[(buf as usize) & LIT_MASK];
                out[wp] = lit_byte;
                wp += 1;
                continue;
            }
            if kind == KIND_EOB {
                buf >>= used;
                nbits -= used;
                hit_eob = true;
                break;
            }

            let extra_l = (entry >> 4) & 15;
            let len = (entry >> 16) as usize + ((cur_bits & ((1u64 << extra_l) - 1)) as usize);
            cur_bits >>= extra_l;
            used += extra_l;
            let dist = decode_dist_fast(dt, dt_root, &mut cur_bits, &mut used)?;
            if dist == 0 || dist > wp || wp + len > expected_len {
                return None;
            }
            buf >>= used;
            nbits -= used;
            refill_inline(src, &mut pos, &mut buf, &mut nbits);
            entry = lt_root[(buf as usize) & LIT_MASK];

            copy_lz77_arr16(out, wp, dist, len);
            wp += len;
        }

        br.pos = pos;
        br.buf = buf;
        br.bits = nbits;
        *wpos = wp;
        (wp <= expected_len).then_some(hit_eob)
    }

    fn inflate_block_tail_flat(
        br: &mut BitReader<'_>,
        lt: &[u32],
        dt: &[u32],
        out: &mut [u8],
        wpos: &mut usize,
        expected_len: usize,
    ) -> Option<()> {
        loop {
            br.refill();
            let entry = br.decode_table(lt, LIT_MASK)?;
            let kind = entry & (3 << 8);
            if kind == KIND_LIT {
                let count = 1 + usize::from((entry & FLAG_DBL) != 0);
                if *wpos + count > expected_len {
                    return None;
                }
                #[allow(clippy::cast_possible_truncation)]
                {
                    out[*wpos] = (entry >> 16) as u8;
                    *wpos += 1;
                    if count == 2 {
                        out[*wpos] = (entry >> 24) as u8;
                        *wpos += 1;
                    }
                }
                continue;
            }
            if kind == KIND_EOB {
                return Some(());
            }
            let extra_l = (entry >> 4) & 15;
            let len = (entry >> 16) as usize + br.read_bits(extra_l)? as usize;
            br.refill();
            let dist_e = br.decode_table(dt, DIST_MASK)?;
            let extra_d = (dist_e >> 4) & 15;
            let dist = (dist_e >> 16) as usize + br.read_bits(extra_d)? as usize;
            if dist == 0 || dist > *wpos || *wpos + len > expected_len {
                return None;
            }
            copy_lz77_exact(out, *wpos, dist, len);
            *wpos += len;
        }
    }

    fn build_fixed_tables(scratch: &mut PngScratch) -> Option<()> {
        let mut ll = [0u8; 288];
        ll[0..144].fill(8);
        ll[144..256].fill(9);
        ll[256..280].fill(7);
        ll[280..288].fill(8);
        let dl = [5u8; 30];
        build_huff_into(
            &ll,
            HuffSpec {
                root_bits: LIT_BITS,
                is_lit: true,
                allow_dbl: true,
            },
            &mut scratch.lit_table,
            &mut scratch.huff_build,
        )?;
        build_huff_into(
            &dl,
            HuffSpec {
                root_bits: DIST_BITS,
                is_lit: false,
                allow_dbl: false,
            },
            &mut scratch.dist_table,
            &mut scratch.huff_build,
        )
    }

    fn inflate_stored_block_flat(
        br: &mut BitReader<'_>,
        out: &mut [u8],
        wpos: &mut usize,
        expected_len: usize,
    ) -> Option<()> {
        let drop = br.bits & 7;
        br.buf >>= drop;
        br.bits -= drop;
        let len = br.read_bits(16)? as usize;
        let nlen = br.read_bits(16)? as usize;
        if (len ^ 0xffff) != nlen {
            return None;
        }
        let unread = (br.bits / 8) as usize;
        br.pos -= unread;
        br.buf = 0;
        br.bits = 0;
        if br.pos + len > br.src.len() || *wpos + len > expected_len {
            return None;
        }
        out[*wpos..*wpos + len].copy_from_slice(&br.src[br.pos..br.pos + len]);
        br.pos += len;
        *wpos += len;
        Some(())
    }

    fn inflate_zlib_flat(zlib: &[u8], expected_len: usize, scratch: &mut PngScratch) -> Option<()> {
        if zlib.len() < 6 {
            return None;
        }
        let cmf = zlib[0];
        let flg = zlib[1];
        if (cmf & 0x0f) != 8
            || (cmf >> 4) > 7
            || !((u16::from(cmf) << 8) | u16::from(flg)).is_multiple_of(31)
            || (flg & 0x20) != 0
        {
            return None;
        }

        let needed = expected_len.checked_add(RAW_SLOP)?;
        if scratch.raw_buf.len() < needed {
            scratch.raw_buf.resize(needed, 0);
        }
        let mut br = BitReader::new(&zlib[2..]);
        let mut wpos = 0usize;

        loop {
            let bfinal = br.read_bits(1)?;
            let btype = br.read_bits(2)?;
            if btype == 0 {
                inflate_stored_block_flat(&mut br, &mut scratch.raw_buf, &mut wpos, expected_len)?;
            } else if btype == 1 || btype == 2 {
                if btype == 1 {
                    build_fixed_tables(scratch)?;
                } else {
                    read_dynamic_tables(&mut br, scratch)?;
                }
                let hit_eob = inflate_block_fast_flat(
                    &mut br,
                    &scratch.lit_table,
                    &scratch.dist_table,
                    &mut scratch.raw_buf,
                    &mut wpos,
                    expected_len,
                )?;
                if !hit_eob {
                    inflate_block_tail_flat(
                        &mut br,
                        &scratch.lit_table,
                        &scratch.dist_table,
                        &mut scratch.raw_buf,
                        &mut wpos,
                        expected_len,
                    )?;
                }
            } else {
                return None;
            }
            if bfinal != 0 {
                break;
            }
        }
        (wpos == expected_len).then_some(())
    }

    #[inline]
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    fn paeth_i16(left: i16, up: i16, up_left: i16) -> u8 {
        // Public-domain branch-free Paeth formulation (identical to PNG spec for all u8 triples).
        let thresh = up_left * 3 - (left + up);
        let lo = left.min(up);
        let hi = left.max(up);
        let t0 = if hi <= thresh { lo } else { up_left };
        let t1 = if thresh <= lo { hi } else { t0 };
        t1 as u8
    }

    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
    #[inline]
    const fn swar_add_u8x8(a: u64, b: u64) -> u64 {
        const LO7: u64 = 0x7f7f_7f7f_7f7f_7f7f;
        const HI1: u64 = 0x8080_8080_8080_8080;
        ((a & LO7) + (b & LO7)) ^ ((a ^ b) & HI1)
    }

    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    #[inline]
    fn load_v128(bytes: &[u8; 16]) -> v128 {
        u64x2(
            u64::from_le_bytes([
                bytes[0], bytes[1], bytes[2], bytes[3], bytes[4], bytes[5], bytes[6], bytes[7],
            ]),
            u64::from_le_bytes([
                bytes[8], bytes[9], bytes[10], bytes[11], bytes[12], bytes[13], bytes[14],
                bytes[15],
            ]),
        )
    }

    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    #[inline]
    fn store_v128(vec: v128, dst: &mut [u8; 16]) {
        dst[..8].copy_from_slice(&u64x2_extract_lane::<0>(vec).to_le_bytes());
        dst[8..].copy_from_slice(&u64x2_extract_lane::<1>(vec).to_le_bytes());
    }

    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    #[inline]
    fn paeth_step_simd(a: v128, b: v128, c: v128, sv: v128, mask_ff: v128) -> v128 {
        let c3_minus_b = i16x8_sub(i16x8_add(i16x8_shl(c, 1), c), b);
        let thresh = i16x8_sub(c3_minus_b, a);
        let lo = i16x8_min(a, b);
        let hi = i16x8_max(a, b);
        let t0 = v128_bitselect(lo, c, i16x8_le(hi, thresh));
        let pred = v128_bitselect(hi, t0, i16x8_le(thresh, lo));
        v128_and(i16x8_add(sv, pred), mask_ff)
    }

    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    #[inline]
    fn rgb12_to_v128(src12: &[u8; 12], swiz: v128) -> v128 {
        let packed = u32x4(
            u32::from_le_bytes([src12[0], src12[1], src12[2], src12[3]]),
            u32::from_le_bytes([src12[4], src12[5], src12[6], src12[7]]),
            u32::from_le_bytes([src12[8], src12[9], src12[10], src12[11]]),
            0,
        );
        i8x16_swizzle(packed, swiz)
    }

    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    fn unfilter_rgb_paeth_simd(src: &[u8], prev_rgba: &[u8], dst_rgba: &mut [u8]) {
        let (dc, dr) = dst_rgba.as_chunks_mut::<16>();
        let (sc, sr) = src.as_chunks::<12>();
        let (pc, pr) = prev_rgba.as_chunks::<16>();
        let swiz = u8x16(0, 1, 2, 15, 3, 4, 5, 15, 6, 7, 8, 15, 9, 10, 11, 15);
        let mask_ff = i16x8(0xff, 0xff, 0xff, 0, 0, 0, 0, 0);
        let hi_to_lo = u8x16(8, 9, 10, 11, 12, 13, 14, 15, 8, 9, 10, 11, 12, 13, 14, 15);
        let pack4 = u8x16(0, 1, 2, 3, 8, 9, 10, 11, 0, 1, 2, 3, 8, 9, 10, 11);
        let alpha2 = u64x2(0xff00_0000_ff00_0000, 0xff00_0000_ff00_0000);
        let mut left_v = i16x8(0, 0, 0, 0, 0, 0, 0, 0);
        let mut up_left_v = i16x8(0, 0, 0, 0, 0, 0, 0, 0);
        for ((dst_blk, src_blk), prev_blk) in dc.iter_mut().zip(sc).zip(pc) {
            let sv4 = rgb12_to_v128(src_blk, swiz);
            let pv4 = load_v128(prev_blk);
            let b0 = u16x8_extend_low_u8x16(pv4);
            let b2 = u16x8_extend_high_u8x16(pv4);
            let b1 = i8x16_swizzle(b0, hi_to_lo);
            let b3 = i8x16_swizzle(b2, hi_to_lo);
            let s0 = u16x8_extend_low_u8x16(sv4);
            let s2 = u16x8_extend_high_u8x16(sv4);
            let s1 = i8x16_swizzle(s0, hi_to_lo);
            let s3 = i8x16_swizzle(s2, hi_to_lo);
            let a0 = paeth_step_simd(left_v, b0, up_left_v, s0, mask_ff);
            let a1 = paeth_step_simd(a0, b1, b0, s1, mask_ff);
            let a2 = paeth_step_simd(a1, b2, b1, s2, mask_ff);
            let a3 = paeth_step_simd(a2, b3, b2, s3, mask_ff);
            left_v = a3;
            up_left_v = b3;
            let p01 = v128_or(i8x16_swizzle(u8x16_narrow_i16x8(a0, a1), pack4), alpha2);
            let p23 = v128_or(i8x16_swizzle(u8x16_narrow_i16x8(a2, a3), pack4), alpha2);
            dst_blk[..8].copy_from_slice(&u64x2_extract_lane::<0>(p01).to_le_bytes());
            dst_blk[8..].copy_from_slice(&u64x2_extract_lane::<0>(p23).to_le_bytes());
        }
        if !dr.is_empty() {
            let mut left = [
                i16x8_extract_lane::<0>(left_v),
                i16x8_extract_lane::<1>(left_v),
                i16x8_extract_lane::<2>(left_v),
            ];
            let mut up_left = [
                i16x8_extract_lane::<0>(up_left_v),
                i16x8_extract_lane::<1>(up_left_v),
                i16x8_extract_lane::<2>(up_left_v),
            ];
            let (dp, _) = dr.as_chunks_mut::<4>();
            let (sp, _) = sr.as_chunks::<3>();
            let (pp, _) = pr.as_chunks::<4>();
            for ((dst, raw), prev) in dp.iter_mut().zip(sp).zip(pp) {
                let up = [i16::from(prev[0]), i16::from(prev[1]), i16::from(prev[2])];
                let red = raw[0].wrapping_add(paeth_i16(left[0], up[0], up_left[0]));
                let grn = raw[1].wrapping_add(paeth_i16(left[1], up[1], up_left[1]));
                let blu = raw[2].wrapping_add(paeth_i16(left[2], up[2], up_left[2]));
                *dst = [red, grn, blu, 255];
                left = [i16::from(red), i16::from(grn), i16::from(blu)];
                up_left = up;
            }
        }
    }

    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    fn unfilter_rgba_paeth_simd(src: &[u8], prev: &[u8], dst: &mut [u8]) {
        let (dc, dr) = dst.as_chunks_mut::<16>();
        let (sc, sr) = src.as_chunks::<16>();
        let (pc, pr) = prev.as_chunks::<16>();
        let mask_ff = i16x8(0xff, 0xff, 0xff, 0xff, 0, 0, 0, 0);
        let hi_to_lo = u8x16(8, 9, 10, 11, 12, 13, 14, 15, 8, 9, 10, 11, 12, 13, 14, 15);
        let pack4 = u8x16(0, 1, 2, 3, 8, 9, 10, 11, 0, 1, 2, 3, 8, 9, 10, 11);
        let mut left_v = i16x8(0, 0, 0, 0, 0, 0, 0, 0);
        let mut up_left_v = i16x8(0, 0, 0, 0, 0, 0, 0, 0);
        for ((dst_blk, src_blk), prev_blk) in dc.iter_mut().zip(sc).zip(pc) {
            let sv4 = load_v128(src_blk);
            let pv4 = load_v128(prev_blk);
            let b0 = u16x8_extend_low_u8x16(pv4);
            let b2 = u16x8_extend_high_u8x16(pv4);
            let b1 = i8x16_swizzle(b0, hi_to_lo);
            let b3 = i8x16_swizzle(b2, hi_to_lo);
            let s0 = u16x8_extend_low_u8x16(sv4);
            let s2 = u16x8_extend_high_u8x16(sv4);
            let s1 = i8x16_swizzle(s0, hi_to_lo);
            let s3 = i8x16_swizzle(s2, hi_to_lo);
            let a0 = paeth_step_simd(left_v, b0, up_left_v, s0, mask_ff);
            let a1 = paeth_step_simd(a0, b1, b0, s1, mask_ff);
            let a2 = paeth_step_simd(a1, b2, b1, s2, mask_ff);
            let a3 = paeth_step_simd(a2, b3, b2, s3, mask_ff);
            left_v = a3;
            up_left_v = b3;
            let p01 = i8x16_swizzle(u8x16_narrow_i16x8(a0, a1), pack4);
            let p23 = i8x16_swizzle(u8x16_narrow_i16x8(a2, a3), pack4);
            dst_blk[..8].copy_from_slice(&u64x2_extract_lane::<0>(p01).to_le_bytes());
            dst_blk[8..].copy_from_slice(&u64x2_extract_lane::<0>(p23).to_le_bytes());
        }
        if !dr.is_empty() {
            let mut left = [
                i16x8_extract_lane::<0>(left_v),
                i16x8_extract_lane::<1>(left_v),
                i16x8_extract_lane::<2>(left_v),
                i16x8_extract_lane::<3>(left_v),
            ];
            let mut up_left = [
                i16x8_extract_lane::<0>(up_left_v),
                i16x8_extract_lane::<1>(up_left_v),
                i16x8_extract_lane::<2>(up_left_v),
                i16x8_extract_lane::<3>(up_left_v),
            ];
            let (dp, _) = dr.as_chunks_mut::<4>();
            let (sp, _) = sr.as_chunks::<4>();
            let (pp, _) = pr.as_chunks::<4>();
            for ((out, raw), above) in dp.iter_mut().zip(sp).zip(pp) {
                let up = [
                    i16::from(above[0]),
                    i16::from(above[1]),
                    i16::from(above[2]),
                    i16::from(above[3]),
                ];
                let o0 = raw[0].wrapping_add(paeth_i16(left[0], up[0], up_left[0]));
                let o1 = raw[1].wrapping_add(paeth_i16(left[1], up[1], up_left[1]));
                let o2 = raw[2].wrapping_add(paeth_i16(left[2], up[2], up_left[2]));
                let o3 = raw[3].wrapping_add(paeth_i16(left[3], up[3], up_left[3]));
                *out = [o0, o1, o2, o3];
                left = [i16::from(o0), i16::from(o1), i16::from(o2), i16::from(o3)];
                up_left = up;
            }
        }
    }

    #[inline]
    fn unfilter_rgb_none(src: &[u8], dst_rgba: &mut [u8]) {
        #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
        {
            let (dc, dr) = dst_rgba.as_chunks_mut::<16>();
            let (sc, sr) = src.as_chunks::<12>();
            let swiz = u8x16(0, 1, 2, 15, 3, 4, 5, 15, 6, 7, 8, 15, 9, 10, 11, 15);
            let alpha = u32x4(0xff00_0000, 0xff00_0000, 0xff00_0000, 0xff00_0000);
            for (dst_blk, src_blk) in dc.iter_mut().zip(sc) {
                store_v128(v128_or(rgb12_to_v128(src_blk, swiz), alpha), dst_blk);
            }
            let (dp, _) = dr.as_chunks_mut::<4>();
            let (sp, _) = sr.as_chunks::<3>();
            for (dst, raw) in dp.iter_mut().zip(sp) {
                *dst = [raw[0], raw[1], raw[2], 255];
            }
        }
        #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
        {
            let (dst_px, _) = dst_rgba.as_chunks_mut::<4>();
            let (src_px, _) = src.as_chunks::<3>();
            for (dst, raw) in dst_px.iter_mut().zip(src_px) {
                *dst = [raw[0], raw[1], raw[2], 255];
            }
        }
    }

    #[inline]
    fn unfilter_rgb_up(src: &[u8], prev_rgba: &[u8], dst_rgba: &mut [u8]) {
        #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
        {
            let (dc, dr) = dst_rgba.as_chunks_mut::<16>();
            let (sc, sr) = src.as_chunks::<12>();
            let (pc, pr) = prev_rgba.as_chunks::<16>();
            let swiz = u8x16(0, 1, 2, 15, 3, 4, 5, 15, 6, 7, 8, 15, 9, 10, 11, 15);
            let alpha = u32x4(0xff00_0000, 0xff00_0000, 0xff00_0000, 0xff00_0000);
            for ((dst_blk, src_blk), prev_blk) in dc.iter_mut().zip(sc).zip(pc) {
                let sv = rgb12_to_v128(src_blk, swiz);
                store_v128(v128_or(i8x16_add(sv, load_v128(prev_blk)), alpha), dst_blk);
            }
            let (dp, _) = dr.as_chunks_mut::<4>();
            let (sp, _) = sr.as_chunks::<3>();
            let (pp, _) = pr.as_chunks::<4>();
            for ((dst, raw), prev) in dp.iter_mut().zip(sp).zip(pp) {
                *dst = [
                    raw[0].wrapping_add(prev[0]),
                    raw[1].wrapping_add(prev[1]),
                    raw[2].wrapping_add(prev[2]),
                    255,
                ];
            }
        }
        #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
        {
            let (dst_px, _) = dst_rgba.as_chunks_mut::<4>();
            let (src_px, _) = src.as_chunks::<3>();
            let (prev_px, _) = prev_rgba.as_chunks::<4>();
            for ((dst, raw), prev) in dst_px.iter_mut().zip(src_px).zip(prev_px) {
                *dst = [
                    raw[0].wrapping_add(prev[0]),
                    raw[1].wrapping_add(prev[1]),
                    raw[2].wrapping_add(prev[2]),
                    255,
                ];
            }
        }
    }

    fn unfilter_rgb_to_rgba(
        filter: u8,
        src: &[u8],
        prev_rgba: &[u8],
        dst_rgba: &mut [u8],
    ) -> Option<()> {
        match filter {
            0 => unfilter_rgb_none(src, dst_rgba),
            1 => {
                let (dst_px, _) = dst_rgba.as_chunks_mut::<4>();
                let (src_px, _) = src.as_chunks::<3>();
                let (mut a0, mut a1, mut a2) = (0u8, 0u8, 0u8);
                for (dst, raw) in dst_px.iter_mut().zip(src_px) {
                    a0 = raw[0].wrapping_add(a0);
                    a1 = raw[1].wrapping_add(a1);
                    a2 = raw[2].wrapping_add(a2);
                    *dst = [a0, a1, a2, 255];
                }
            }
            2 => unfilter_rgb_up(src, prev_rgba, dst_rgba),
            3 => {
                let (dst_px, _) = dst_rgba.as_chunks_mut::<4>();
                let (src_px, _) = src.as_chunks::<3>();
                let (prev_px, _) = prev_rgba.as_chunks::<4>();
                let (mut a0, mut a1, mut a2) = (0u8, 0u8, 0u8);
                for ((dst, raw), prev) in dst_px.iter_mut().zip(src_px).zip(prev_px) {
                    #[allow(clippy::cast_possible_truncation)]
                    {
                        a0 = raw[0].wrapping_add(((u16::from(a0) + u16::from(prev[0])) >> 1) as u8);
                        a1 = raw[1].wrapping_add(((u16::from(a1) + u16::from(prev[1])) >> 1) as u8);
                        a2 = raw[2].wrapping_add(((u16::from(a2) + u16::from(prev[2])) >> 1) as u8);
                    }
                    *dst = [a0, a1, a2, 255];
                }
            }
            4 => {
                #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
                {
                    unfilter_rgb_paeth_simd(src, prev_rgba, dst_rgba);
                }
                #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
                {
                    let (dst_px, _) = dst_rgba.as_chunks_mut::<4>();
                    let (src_px, _) = src.as_chunks::<3>();
                    let (prev_px, _) = prev_rgba.as_chunks::<4>();
                    let mut left = [0i16; 3];
                    let mut up_left = [0i16; 3];
                    for ((dst, raw), prev) in dst_px.iter_mut().zip(src_px).zip(prev_px) {
                        let up = [i16::from(prev[0]), i16::from(prev[1]), i16::from(prev[2])];
                        let r = raw[0].wrapping_add(paeth_i16(left[0], up[0], up_left[0]));
                        let g = raw[1].wrapping_add(paeth_i16(left[1], up[1], up_left[1]));
                        let b = raw[2].wrapping_add(paeth_i16(left[2], up[2], up_left[2]));
                        *dst = [r, g, b, 255];
                        left = [i16::from(r), i16::from(g), i16::from(b)];
                        up_left = up;
                    }
                }
            }
            _ => return None,
        }
        Some(())
    }

    fn unfilter_rgba_direct(filter: u8, src: &[u8], prev: &[u8], dst: &mut [u8]) -> Option<()> {
        match filter {
            0 => dst.copy_from_slice(src),
            1 => {
                let (dst_px, _) = dst.as_chunks_mut::<4>();
                let (src_px, _) = src.as_chunks::<4>();
                let (mut a0, mut a1, mut a2, mut a3) = (0u8, 0u8, 0u8, 0u8);
                for (out, raw) in dst_px.iter_mut().zip(src_px) {
                    a0 = raw[0].wrapping_add(a0);
                    a1 = raw[1].wrapping_add(a1);
                    a2 = raw[2].wrapping_add(a2);
                    a3 = raw[3].wrapping_add(a3);
                    *out = [a0, a1, a2, a3];
                }
            }
            2 => {
                #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
                {
                    let (dc, dr) = dst.as_chunks_mut::<16>();
                    let (sc, sr) = src.as_chunks::<16>();
                    let (pc, pr) = prev.as_chunks::<16>();
                    for ((d, s), p) in dc.iter_mut().zip(sc).zip(pc) {
                        store_v128(i8x16_add(load_v128(s), load_v128(p)), d);
                    }
                    for ((out, &raw), &above) in dr.iter_mut().zip(sr).zip(pr) {
                        *out = raw.wrapping_add(above);
                    }
                }
                #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
                {
                    let (dc, dr) = dst.as_chunks_mut::<8>();
                    let (sc, sr) = src.as_chunks::<8>();
                    let (pc, pr) = prev.as_chunks::<8>();
                    for ((d, s), p) in dc.iter_mut().zip(sc).zip(pc) {
                        *d = swar_add_u8x8(u64::from_ne_bytes(*s), u64::from_ne_bytes(*p))
                            .to_ne_bytes();
                    }
                    for ((out, &raw), &above) in dr.iter_mut().zip(sr).zip(pr) {
                        *out = raw.wrapping_add(above);
                    }
                }
            }
            3 => {
                let (dst_px, _) = dst.as_chunks_mut::<4>();
                let (src_px, _) = src.as_chunks::<4>();
                let (prev_px, _) = prev.as_chunks::<4>();
                let (mut a0, mut a1, mut a2, mut a3) = (0u8, 0u8, 0u8, 0u8);
                for ((out, raw), above) in dst_px.iter_mut().zip(src_px).zip(prev_px) {
                    #[allow(clippy::cast_possible_truncation)]
                    {
                        a0 =
                            raw[0].wrapping_add(((u16::from(a0) + u16::from(above[0])) >> 1) as u8);
                        a1 =
                            raw[1].wrapping_add(((u16::from(a1) + u16::from(above[1])) >> 1) as u8);
                        a2 =
                            raw[2].wrapping_add(((u16::from(a2) + u16::from(above[2])) >> 1) as u8);
                        a3 =
                            raw[3].wrapping_add(((u16::from(a3) + u16::from(above[3])) >> 1) as u8);
                    }
                    *out = [a0, a1, a2, a3];
                }
            }
            4 => {
                #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
                {
                    unfilter_rgba_paeth_simd(src, prev, dst);
                }
                #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
                {
                    let (dst_px, _) = dst.as_chunks_mut::<4>();
                    let (src_px, _) = src.as_chunks::<4>();
                    let (prev_px, _) = prev.as_chunks::<4>();
                    let mut left = [0i16; 4];
                    let mut up_left = [0i16; 4];
                    for ((out, raw), above) in dst_px.iter_mut().zip(src_px).zip(prev_px) {
                        let up = [
                            i16::from(above[0]),
                            i16::from(above[1]),
                            i16::from(above[2]),
                            i16::from(above[3]),
                        ];
                        let o0 = raw[0].wrapping_add(paeth_i16(left[0], up[0], up_left[0]));
                        let o1 = raw[1].wrapping_add(paeth_i16(left[1], up[1], up_left[1]));
                        let o2 = raw[2].wrapping_add(paeth_i16(left[2], up[2], up_left[2]));
                        let o3 = raw[3].wrapping_add(paeth_i16(left[3], up[3], up_left[3]));
                        *out = [o0, o1, o2, o3];
                        left = [i16::from(o0), i16::from(o1), i16::from(o2), i16::from(o3)];
                        up_left = up;
                    }
                }
            }
            _ => return None,
        }
        Some(())
    }

    fn unfilter_scanline(
        filter: u8,
        bpp: usize,
        raw_row: &[u8],
        prev_small: &[u8],
        cur_small: &mut [u8],
    ) -> Option<()> {
        cur_small.copy_from_slice(raw_row);
        match filter {
            0 => {}
            1 => {
                for i in bpp..cur_small.len() {
                    cur_small[i] = cur_small[i].wrapping_add(cur_small[i - bpp]);
                }
            }
            2 => {
                for (cur, &prev) in cur_small.iter_mut().zip(prev_small.iter()) {
                    *cur = cur.wrapping_add(prev);
                }
            }
            3 => {
                for i in 0..bpp.min(cur_small.len()) {
                    cur_small[i] = cur_small[i].wrapping_add(prev_small[i] >> 1);
                }
                for i in bpp..cur_small.len() {
                    #[allow(clippy::cast_possible_truncation)]
                    let avg =
                        ((u16::from(cur_small[i - bpp]) + u16::from(prev_small[i])) >> 1) as u8;
                    cur_small[i] = cur_small[i].wrapping_add(avg);
                }
            }
            4 => {
                for i in 0..bpp.min(cur_small.len()) {
                    cur_small[i] =
                        cur_small[i].wrapping_add(paeth_i16(0, i16::from(prev_small[i]), 0));
                }
                for i in bpp..cur_small.len() {
                    let pred = paeth_i16(
                        i16::from(cur_small[i - bpp]),
                        i16::from(prev_small[i]),
                        i16::from(prev_small[i - bpp]),
                    );
                    cur_small[i] = cur_small[i].wrapping_add(pred);
                }
            }
            _ => return None,
        }
        Some(())
    }

    fn expand_small_to_rgba(
        color_type: u8,
        cur_small: &[u8],
        palette: &[[u8; 4]; 256],
        dst_rgba: &mut [u8],
    ) -> Option<()> {
        let (dst_px, _) = dst_rgba.as_chunks_mut::<4>();
        match color_type {
            3 => {
                for (out, &idx) in dst_px.iter_mut().zip(cur_small.iter()) {
                    *out = palette[usize::from(idx)];
                }
            }
            0 => {
                for (out, &gray) in dst_px.iter_mut().zip(cur_small.iter()) {
                    *out = [gray, gray, gray, 255];
                }
            }
            4 => {
                let (src_ga, _) = cur_small.as_chunks::<2>();
                for (out, ga) in dst_px.iter_mut().zip(src_ga) {
                    *out = [ga[0], ga[0], ga[0], ga[1]];
                }
            }
            _ => return None,
        }
        Some(())
    }

    pub(super) fn average_row_pair_2x2(row_a: &[u8], row_b: &[u8], dst_row: &mut [u8]) {
        #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
        {
            let (dc, dr) = dst_row.as_chunks_mut::<8>();
            let (ac, ar) = row_a.as_chunks::<16>();
            let (bc, br) = row_b.as_chunks::<16>();
            let two = i16x8(2, 2, 2, 2, 2, 2, 2, 2);
            let hi_to_lo = u8x16(8, 9, 10, 11, 12, 13, 14, 15, 8, 9, 10, 11, 12, 13, 14, 15);
            let pack = u8x16(0, 1, 2, 3, 8, 9, 10, 11, 0, 1, 2, 3, 8, 9, 10, 11);
            for ((out, a), b) in dc.iter_mut().zip(ac).zip(bc) {
                let va = load_v128(a);
                let vb = load_v128(b);
                let s01 = i16x8_add(u16x8_extend_low_u8x16(va), u16x8_extend_low_u8x16(vb));
                let p0 = u16x8_shr(
                    i16x8_add(i16x8_add(s01, i8x16_swizzle(s01, hi_to_lo)), two),
                    2,
                );
                let s23 = i16x8_add(u16x8_extend_high_u8x16(va), u16x8_extend_high_u8x16(vb));
                let p1 = u16x8_shr(
                    i16x8_add(i16x8_add(s23, i8x16_swizzle(s23, hi_to_lo)), two),
                    2,
                );
                let packed = i8x16_swizzle(u8x16_narrow_i16x8(p0, p1), pack);
                out.copy_from_slice(&u64x2_extract_lane::<0>(packed).to_le_bytes());
            }
            let (dst_px, _) = dr.as_chunks_mut::<4>();
            let (top_pairs, _) = ar.as_chunks::<8>();
            let (bot_pairs, _) = br.as_chunks::<8>();
            for ((out, p0), p1) in dst_px.iter_mut().zip(top_pairs).zip(bot_pairs) {
                for chan in 0..4 {
                    let sum = u16::from(p0[chan])
                        + u16::from(p0[chan + 4])
                        + u16::from(p1[chan])
                        + u16::from(p1[chan + 4])
                        + 2;
                    #[allow(clippy::cast_possible_truncation)]
                    {
                        out[chan] = (sum >> 2) as u8;
                    }
                }
            }
        }
        #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
        {
            let (dst_px, _) = dst_row.as_chunks_mut::<4>();
            let (top_pairs, _) = row_a.as_chunks::<8>();
            let (bot_pairs, _) = row_b.as_chunks::<8>();
            for ((out, p0), p1) in dst_px.iter_mut().zip(top_pairs).zip(bot_pairs) {
                for chan in 0..4 {
                    let sum = u16::from(p0[chan])
                        + u16::from(p0[chan + 4])
                        + u16::from(p1[chan])
                        + u16::from(p1[chan + 4])
                        + 2;
                    #[allow(clippy::cast_possible_truncation)]
                    {
                        out[chan] = (sum >> 2) as u8;
                    }
                }
            }
        }
    }

    #[inline]
    fn unfilter_row_to_rgba(
        hdr: &FastPngHeader<'_>,
        scanline: &[u8],
        prev_rgba: &[u8],
        dst_rgba: &mut [u8],
        prev_small: &mut [u8],
        cur_small: &mut [u8],
    ) -> Option<()> {
        let filter = scanline[0];
        let raw_row = &scanline[1..];
        match hdr.color_type {
            6 => unfilter_rgba_direct(filter, raw_row, prev_rgba, dst_rgba),
            2 => unfilter_rgb_to_rgba(filter, raw_row, prev_rgba, dst_rgba),
            _ => {
                unfilter_scanline(filter, usize::from(hdr.bpp), raw_row, prev_small, cur_small)?;
                expand_small_to_rgba(hdr.color_type, cur_small, &hdr.palette, dst_rgba)?;
                prev_small.copy_from_slice(cur_small);
                Some(())
            }
        }
    }

    pub(super) fn decode_fast_png(
        hdr: &FastPngHeader<'_>,
        max_edge: u32,
        scratch: &mut PngScratch,
    ) -> Option<(Vec<u8>, u32, u32)> {
        let row_bytes = (hdr.width as usize) * usize::from(hdr.bpp);
        let stride = row_bytes + 1;
        let expected = stride * (hdr.height as usize);
        let idat = if hdr.multi_idat.is_empty() {
            hdr.single_idat?
        } else {
            hdr.multi_idat.as_slice()
        };
        inflate_zlib_flat(idat, expected, scratch)?;

        let (target_w, target_h) = if hdr.width.max(hdr.height) > max_edge {
            fit_dimensions(hdr.width, hdr.height, max_edge)
        } else {
            (hdr.width, hdr.height)
        };
        let fused_2x2 = hdr.width >= target_w * 2
            && hdr.height >= target_h * 2
            && hdr.width.is_multiple_of(2)
            && hdr.height.is_multiple_of(2);
        let (out_w, out_h) = if fused_2x2 {
            (hdr.width / 2, hdr.height / 2)
        } else {
            (hdr.width, hdr.height)
        };
        let rgba_row_bytes = (hdr.width as usize) * 4;
        let dst_stride = (out_w as usize) * 4;

        if scratch.zero_rgba.len() < rgba_row_bytes {
            scratch.zero_rgba.resize(rgba_row_bytes, 0);
        }
        let zero_rgba = &scratch.zero_rgba[..rgba_row_bytes];
        if fused_2x2 {
            if scratch.row_a.len() < rgba_row_bytes {
                scratch.row_a.resize(rgba_row_bytes, 0);
            }
            if scratch.row_b.len() < rgba_row_bytes {
                scratch.row_b.resize(rgba_row_bytes, 0);
            }
        }
        let small_len = if hdr.color_type == 2 || hdr.color_type == 6 {
            0
        } else {
            scratch.prev_small.clear();
            scratch.prev_small.resize(row_bytes, 0);
            if scratch.cur_small.len() < row_bytes {
                scratch.cur_small.resize(row_bytes, 0);
            }
            row_bytes
        };

        let mut out = vec![0u8; (out_w as usize) * (out_h as usize) * 4];
        let raw = &scratch.raw_buf[..expected];
        let row_a = &mut scratch.row_a[..if fused_2x2 { rgba_row_bytes } else { 0 }];
        let row_b = &mut scratch.row_b[..if fused_2x2 { rgba_row_bytes } else { 0 }];
        let prev_small = &mut scratch.prev_small[..small_len];
        let cur_small = &mut scratch.cur_small[..small_len];

        for (row_y, scanline) in raw.chunks_exact(stride).enumerate() {
            if fused_2x2 {
                let (prev_r, dst_r): (&[u8], &mut [u8]) = if row_y == 0 {
                    (zero_rgba, row_a)
                } else if row_y.is_multiple_of(2) {
                    (&*row_b, row_a)
                } else {
                    (&*row_a, row_b)
                };
                unfilter_row_to_rgba(hdr, scanline, prev_r, dst_r, prev_small, cur_small)?;
                if !row_y.is_multiple_of(2) {
                    let dy = row_y / 2;
                    average_row_pair_2x2(
                        row_a,
                        row_b,
                        &mut out[dy * dst_stride..(dy + 1) * dst_stride],
                    );
                }
            } else {
                let (head, tail) = out.split_at_mut(row_y * dst_stride);
                let prev_rgba = if row_y == 0 {
                    zero_rgba
                } else {
                    &head[(row_y - 1) * dst_stride..row_y * dst_stride]
                };
                unfilter_row_to_rgba(
                    hdr,
                    scanline,
                    prev_rgba,
                    &mut tail[..dst_stride],
                    prev_small,
                    cur_small,
                )?;
            }
        }

        Some((out, out_w, out_h))
    }
}

#[cfg(feature = "cpu-images")]
use fast_png_simd::{average_row_pair_2x2, decode_fast_png};

#[cfg(not(feature = "cpu-images"))]
fn average_row_pair_2x2(row_a: &[u8], row_b: &[u8], dst_row: &mut [u8]) {
    let (dst_px, _) = dst_row.as_chunks_mut::<4>();
    let (top_pairs, _) = row_a.as_chunks::<8>();
    let (bot_pairs, _) = row_b.as_chunks::<8>();
    for ((out, p0), p1) in dst_px.iter_mut().zip(top_pairs).zip(bot_pairs) {
        for chan in 0..4 {
            let sum = u16::from(p0[chan])
                + u16::from(p0[chan + 4])
                + u16::from(p1[chan])
                + u16::from(p1[chan + 4])
                + 2;
            #[allow(clippy::cast_possible_truncation)]
            {
                out[chan] = (sum >> 2) as u8;
            }
        }
    }
}

#[cfg(not(feature = "cpu-images"))]
fn decode_fast_png(
    hdr: &FastPngHeader<'_>,
    _max_edge: u32,
    _scratch: &mut PngScratch,
) -> Option<(Vec<u8>, u32, u32)> {
    let width = hdr.width as usize;
    let height = hdr.height as usize;
    let bpp = usize::from(hdr.bpp);
    let stride = width.checked_mul(bpp)?;
    let expected = (stride + 1).checked_mul(height)?;
    let zlib = hdr.single_idat.unwrap_or(&hdr.multi_idat);
    let raw = crate::ktx2::inflate_zlib(zlib, expected).ok()?;
    if raw.len() < expected {
        return None;
    }
    let mut prev = vec![0_u8; stride];
    let mut cur = vec![0_u8; stride];
    let mut rgba = vec![255_u8; width.checked_mul(height)?.checked_mul(4)?];
    for y in 0..height {
        let row = &raw[y * (stride + 1)..(y + 1) * (stride + 1)];
        let filter = row[0];
        let src_row = &row[1..];
        for x in 0..stride {
            let left = if x >= bpp { cur[x - bpp] } else { 0 };
            let up = prev[x];
            let up_left = if x >= bpp { prev[x - bpp] } else { 0 };
            let recon = match filter {
                0 => src_row[x],
                1 => src_row[x].wrapping_add(left),
                2 => src_row[x].wrapping_add(up),
                3 => src_row[x].wrapping_add(u8::midpoint(left, up)),
                4 => {
                    let pa = i16::from(up) - i16::from(up_left);
                    let pb = i16::from(left) - i16::from(up_left);
                    let pc = pa + pb;
                    let pr = if pa.abs() <= pb.abs() && pa.abs() <= pc.abs() {
                        left
                    } else if pb.abs() <= pc.abs() {
                        up
                    } else {
                        up_left
                    };
                    src_row[x].wrapping_add(pr)
                }
                _ => return None,
            };
            cur[x] = recon;
        }
        let dst_row = &mut rgba[y * width * 4..(y + 1) * width * 4];
        match hdr.color_type {
            6 => dst_row.copy_from_slice(&cur),
            2 => {
                for px in 0..width {
                    dst_row[px * 4] = cur[px * 3];
                    dst_row[px * 4 + 1] = cur[px * 3 + 1];
                    dst_row[px * 4 + 2] = cur[px * 3 + 2];
                    dst_row[px * 4 + 3] = 255;
                }
            }
            3 => {
                for px in 0..width {
                    dst_row[px * 4..px * 4 + 4].copy_from_slice(&hdr.palette[usize::from(cur[px])]);
                }
            }
            0 => {
                for px in 0..width {
                    let gray = cur[px];
                    dst_row[px * 4..px * 4 + 4].copy_from_slice(&[gray, gray, gray, 255]);
                }
            }
            4 => {
                for px in 0..width {
                    let gray = cur[px * 2];
                    let alpha = cur[px * 2 + 1];
                    dst_row[px * 4..px * 4 + 4].copy_from_slice(&[gray, gray, gray, alpha]);
                }
            }
            _ => return None,
        }
        std::mem::swap(&mut prev, &mut cur);
    }
    Some((rgba, hdr.width, hdr.height))
}

fn fit_dimensions(width: u32, height: u32, max_edge: u32) -> (u32, u32) {
    let wratio = f64::from(max_edge) / f64::from(width);
    let hratio = f64::from(max_edge) / f64::from(height);
    let ratio = wratio.min(hratio);
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    let target_w = ((f64::from(width) * ratio).round() as u32).clamp(1, max_edge);
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    let target_h = ((f64::from(height) * ratio).round() as u32).clamp(1, max_edge);
    (target_w, target_h)
}

fn downsample_2x2_rgba(src: &[u8], src_w: u32, src_h: u32) -> Vec<u8> {
    let dst_w = (src_w / 2) as usize;
    let dst_h = (src_h / 2) as usize;
    let row_bytes = (src_w as usize) * 4;
    let mut dst = vec![0u8; dst_w * dst_h * 4];
    for (row_idx, dst_row) in dst.chunks_exact_mut(dst_w * 4).enumerate() {
        let r0 = &src[(2 * row_idx) * row_bytes..(2 * row_idx + 1) * row_bytes];
        let r1 = &src[(2 * row_idx + 1) * row_bytes..(2 * row_idx + 2) * row_bytes];
        average_row_pair_2x2(r0, r1, dst_row);
    }
    dst
}

#[inline]
fn bilinear_tap(dst_coord: u32, src_len: u32, dst_len: u32) -> (usize, usize, u32) {
    let num = (2 * u64::from(dst_coord) + 1) * u64::from(src_len) * 256;
    let den = 2 * u64::from(dst_len);
    let max_pos = u64::from(src_len.saturating_sub(1)) * 256;
    let pos = (num / den).saturating_sub(128).min(max_pos);
    let idx0 = usize::try_from(pos >> 8).expect("image dimension <= 4096");
    let idx1 = (idx0 + 1).min((src_len - 1) as usize);
    #[allow(clippy::cast_possible_truncation)]
    let frac = (pos & 255) as u32;
    (idx0, idx1, frac)
}

fn downsample_bilinear_rgba(src: &[u8], src_w: u32, src_h: u32, dst_w: u32, dst_h: u32) -> Vec<u8> {
    let row_bytes = (src_w as usize) * 4;
    let x_taps: Vec<(usize, usize, u32)> = (0..dst_w)
        .map(|dx| {
            let (x0, x1, wx) = bilinear_tap(dx, src_w, dst_w);
            (x0 * 4, x1 * 4, wx)
        })
        .collect();
    let mut dst = vec![0u8; (dst_w as usize) * (dst_h as usize) * 4];
    for (dy, dst_row) in dst.chunks_exact_mut((dst_w as usize) * 4).enumerate() {
        let dy_u32 = u32::try_from(dy).expect("image dimension <= 4096");
        let (y0, y1, row_weight) = bilinear_tap(dy_u32, src_h, dst_h);
        let row_inv = 256 - row_weight;
        let r0 = &src[y0 * row_bytes..(y0 + 1) * row_bytes];
        let r1 = &src[y1 * row_bytes..(y1 + 1) * row_bytes];
        for (out, &(x0, x1, col_weight)) in dst_row.chunks_exact_mut(4).zip(&x_taps) {
            let col_inv = 256 - col_weight;
            for chan in 0..4 {
                let top =
                    u32::from(r0[x0 + chan]) * col_inv + u32::from(r0[x1 + chan]) * col_weight;
                let bot =
                    u32::from(r1[x0 + chan]) * col_inv + u32::from(r1[x1 + chan]) * col_weight;
                #[allow(clippy::cast_possible_truncation)]
                {
                    out[chan] = ((top * row_inv + bot * row_weight + 32_768) >> 16) as u8;
                }
            }
        }
    }
    dst
}

fn downsample_rgba(
    mut raw: Vec<u8>,
    mut width: u32,
    mut height: u32,
    max_edge: u32,
) -> (Vec<u8>, u32, u32) {
    let (target_w, target_h) = fit_dimensions(width, height, max_edge);
    while width >= target_w * 2
        && height >= target_h * 2
        && width.is_multiple_of(2)
        && height.is_multiple_of(2)
    {
        raw = downsample_2x2_rgba(&raw, width, height);
        width /= 2;
        height /= 2;
    }
    if width != target_w || height != target_h {
        raw = downsample_bilinear_rgba(&raw, width, height, target_w, target_h);
        width = target_w;
        height = target_h;
    }
    (raw, width, height)
}

struct SliceAsset {
    version: String,
}

#[derive(Default)]
struct SliceBufferExt {
    meshopt: Option<SliceMeshoptBufferExt>,
}

#[derive(Default)]
struct SliceMeshoptBufferExt {
    fallback: bool,
}

struct SliceBuffer {
    byte_length: usize,
    uri: Option<String>,
    extensions: SliceBufferExt,
}

struct SliceBufferView {
    buffer: usize,
    byte_offset: usize,
    byte_length: usize,
    byte_stride: Option<usize>,
}

struct SliceScene {
    nodes: Vec<usize>,
}

#[derive(Default)]
struct SliceNode {
    mesh: Option<usize>,
    children: Vec<usize>,
}

#[derive(Default)]
struct SliceMesh {
    primitives: Vec<SlicePrimitive>,
}

#[derive(Default)]
struct SlicePrimitive {
    mode: Option<u32>,
    material: Option<usize>,
}

#[derive(Default)]
struct SliceImage {
    buffer_view: Option<usize>,
    mime_type: Option<String>,
}

struct SliceDoc {
    asset: SliceAsset,
    buffers: Vec<SliceBuffer>,
    buffer_views: Vec<SliceBufferView>,
    scenes: Vec<SliceScene>,
    scene: usize,
    nodes: Vec<SliceNode>,
    meshes: Vec<SliceMesh>,
    materials: Vec<Description>,
    textures: Vec<Source>,
    images: Vec<SliceImage>,
}

impl SliceDoc {
    #[allow(clippy::too_many_lines)]
    fn from_json(v: &JsonVal) -> Result<Self> {
        let _ = v.req_obj("glTF")?;
        let version = v
            .get("asset")
            .and_then(|a| a.get("version"))
            .context("missing asset.version")?
            .req_str("asset.version")?
            .to_owned();
        let mut buffers = Vec::new();
        for b in v.opt_bounded_arr("buffers", 64)? {
            let meshopt = b
                .get("extensions")
                .and_then(|e| e.get("EXT_meshopt_compression"))
                .filter(|x| !x.is_null())
                .map(|m| SliceMeshoptBufferExt {
                    fallback: m
                        .get("fallback")
                        .and_then(JsonVal::as_bool)
                        .unwrap_or(false),
                });
            buffers.push(SliceBuffer {
                byte_length: b
                    .get("byteLength")
                    .context("buffer missing byteLength")?
                    .req_usize("buffer.byteLength")?,
                uri: b.get("uri").and_then(JsonVal::as_str).map(str::to_owned),
                extensions: SliceBufferExt { meshopt },
            });
        }
        let mut buffer_views = Vec::new();
        for bv in v.opt_bounded_arr("bufferViews", 131_072)? {
            buffer_views.push(SliceBufferView {
                buffer: bv
                    .get("buffer")
                    .context("bufferView missing buffer")?
                    .req_usize("bufferView.buffer")?,
                byte_offset: bv
                    .get("byteOffset")
                    .and_then(JsonVal::as_usize)
                    .unwrap_or(0),
                byte_length: bv
                    .get("byteLength")
                    .context("bufferView missing byteLength")?
                    .req_usize("bufferView.byteLength")?,
                byte_stride: bv.get("byteStride").and_then(JsonVal::as_usize),
            });
        }
        let mut scenes = Vec::new();
        for sc in v.opt_bounded_arr("scenes", 1024)? {
            let mut nodes = Vec::new();
            for n in sc.opt_bounded_arr("nodes", 65_536)? {
                nodes.push(n.req_usize("scene.node")?);
            }
            scenes.push(SliceScene { nodes });
        }
        let scene = v.get("scene").and_then(JsonVal::as_usize).unwrap_or(0);
        let mut nodes = Vec::new();
        for nd in v.opt_bounded_arr("nodes", 65_536)? {
            let mut children = Vec::new();
            for c in nd.opt_bounded_arr("children", 65_536)? {
                children.push(c.req_usize("node.child")?);
            }
            nodes.push(SliceNode {
                mesh: nd.get("mesh").and_then(JsonVal::as_usize),
                children,
            });
        }
        let mut meshes = Vec::new();
        for ms in v.opt_bounded_arr("meshes", 16_384)? {
            let mut primitives = Vec::new();
            for p in ms.opt_bounded_arr("primitives", 16_384)? {
                primitives.push(SlicePrimitive {
                    mode: p.get("mode").and_then(JsonVal::as_u32),
                    material: p.get("material").and_then(JsonVal::as_usize),
                });
            }
            meshes.push(SliceMesh { primitives });
        }
        let mut materials = Vec::new();
        for m in v.opt_bounded_arr("materials", 8192)? {
            materials.push(Description::from_json(m)?);
        }
        let mut textures = Vec::new();
        for t in v.opt_bounded_arr("textures", 8192)? {
            textures.push(Source::from_json(t)?);
        }
        let mut images = Vec::new();
        for im in v.opt_bounded_arr("images", 4096)? {
            images.push(SliceImage {
                buffer_view: im.get("bufferView").and_then(JsonVal::as_usize),
                mime_type: im
                    .get("mimeType")
                    .and_then(JsonVal::as_str)
                    .map(str::to_owned),
            });
        }
        Ok(Self {
            asset: SliceAsset { version },
            buffers,
            buffer_views,
            scenes,
            scene,
            nodes,
            meshes,
            materials,
            textures,
            images,
        })
    }
}

fn collect_used_materials(doc: &SliceDoc, roots: &[usize]) -> Vec<bool> {
    let mut visited = vec![false; doc.nodes.len()];
    let mut stack: Vec<usize> = roots.iter().rev().copied().collect();
    let mut used = vec![false; doc.materials.len()];
    while let Some(node_id) = stack.pop() {
        let Some(node) = doc.nodes.get(node_id) else {
            continue;
        };
        if visited[node_id] {
            continue;
        }
        visited[node_id] = true;
        if let Some(mesh_idx) = node.mesh
            && let Some(mesh) = doc.meshes.get(mesh_idx)
        {
            for prim in &mesh.primitives {
                if prim.mode.unwrap_or(4) == 4
                    && let Some(mat_idx) = prim.material
                    && let Some(slot) = used.get_mut(mat_idx)
                {
                    *slot = true;
                }
            }
        }
        for &child in node.children.iter().rev() {
            if child < visited.len() && !visited[child] {
                stack.push(child);
            }
        }
    }
    used
}

fn collect_used_images(doc: &SliceDoc, used_materials: &[bool]) -> Vec<bool> {
    let mut used = vec![false; doc.images.len()];
    for (mat_idx, &active) in used_materials.iter().enumerate() {
        if !active {
            continue;
        }
        let desc = &doc.materials[mat_idx];
        let pbr = &desc.pbr_metallic_roughness;
        let mtoon = desc.extensions.mtoon.as_ref();
        let maps = [
            pbr.base_color_texture.as_ref(),
            desc.normal_texture.as_ref(),
            pbr.metallic_roughness_texture.as_ref(),
            desc.emissive_texture.as_ref(),
            desc.occlusion_texture.as_ref(),
            mtoon.and_then(|m| m.shade_multiply_texture.as_ref()),
            mtoon.and_then(|m| m.matcap_texture.as_ref()),
        ];
        for map in maps.into_iter().flatten() {
            let tr = map.extensions.transform.as_ref();
            let uv = tr.and_then(|t| t.tex_coord).unwrap_or(map.tex_coord);
            if uv != 0 {
                continue;
            }
            if let Some(src) = doc.textures.get(map.index) {
                let image_idx = src.image_index();
                if let Some(img_idx) = image_idx
                    && let Some(slot) = used.get_mut(img_idx)
                {
                    *slot = true;
                }
            }
        }
    }
    used
}

fn parse_glb_slice_doc(bytes: &[u8]) -> Result<(SliceDoc, usize, usize, Vec<bool>)> {
    let (json, bin) = super::data::split(bytes)?;
    let bin_offset = 28usize
        .checked_add(json.len())
        .context("GLB offset overflow")?;
    let val = parse_json_slice(json).context("invalid glTF JSON")?;
    let doc = SliceDoc::from_json(&val).context("invalid glTF JSON")?;
    ensure!(doc.asset.version == "2.0", "expected glTF 2.0");
    ensure!(
        doc.buffer_views.len() <= 131_072
            && doc.nodes.len() <= 65_536
            && doc.meshes.len() <= 16_384
            && doc.materials.len() <= 8_192
            && doc.textures.len() <= 8_192
            && doc.images.len() <= 4_096,
        "GLB metadata exceeds limits"
    );
    let Some((buffer, extra_buffers)) = doc.buffers.split_first() else {
        bail!("expected a single embedded buffer");
    };
    ensure!(buffer.uri.is_none(), "external buffers are unsupported");
    ensure!(
        !buffer
            .extensions
            .meshopt
            .as_ref()
            .is_some_and(|ext| ext.fallback),
        "buffer 0 cannot be a meshopt fallback buffer"
    );
    for extra in extra_buffers {
        ensure!(
            extra.uri.is_none()
                && extra
                    .extensions
                    .meshopt
                    .as_ref()
                    .is_some_and(|ext| ext.fallback),
            "expected a single embedded buffer"
        );
    }
    ensure!(
        buffer.byte_length <= bin.len() && bin.len() - buffer.byte_length < 4,
        "truncated binary buffer"
    );
    let buf_len = buffer.byte_length;
    if doc.images.is_empty() {
        return Ok((doc, bin_offset, buf_len, Vec::new()));
    }
    let roots = doc.scenes.get(doc.scene).context("invalid scene index")?;
    let used_materials = collect_used_materials(&doc, &roots.nodes);
    let used_images = collect_used_images(&doc, &used_materials);
    Ok((doc, bin_offset, buf_len, used_images))
}

fn glb_image_byte_range(
    bytes_len: usize,
    bin_offset: usize,
    buf_len: usize,
    doc: &SliceDoc,
    img: &SliceImage,
) -> Option<(usize, usize)> {
    let bv = doc.buffer_views.get(img.buffer_view?)?;
    if bv.buffer != 0 || bv.byte_stride.is_some() || bv.byte_length > (64 << 20) {
        return None;
    }
    let bin_end = bv.byte_offset.checked_add(bv.byte_length)?;
    if bin_end > buf_len {
        return None;
    }
    let glb_offset = bin_offset.checked_add(bv.byte_offset)?;
    let glb_end = glb_offset.checked_add(bv.byte_length)?;
    (glb_end <= bytes_len).then_some((glb_offset, bv.byte_length))
}

/// Extract `(glb_byte_offset, byte_len, mime_type)` slices for embedded images
/// referenced by materials on reachable nodes in the active glTF scene.
/// Unreferenced images (such as VRM thumbnails) map to `None`.
///
/// # Errors
/// Returns an error if GLB framing, JSON, buffer layout, or collection limits are invalid.
pub fn extract_glb_image_slices(bytes: &[u8]) -> Result<Vec<Option<(usize, usize, String)>>> {
    let (doc, bin_offset, buf_len, used_images) = parse_glb_slice_doc(bytes)?;
    if doc.images.is_empty() {
        return Ok(Vec::new());
    }
    let mut out = vec![None; doc.images.len()];
    for (idx, img) in doc.images.iter().enumerate() {
        if !used_images[idx] {
            continue;
        }
        let Some(mime) = img.mime_type.as_deref() else {
            continue;
        };
        if !matches!(mime, "image/png" | "image/jpeg" | "image/webp") {
            continue;
        }
        if let Some((glb_offset, byte_len)) =
            glb_image_byte_range(bytes.len(), bin_offset, buf_len, &doc, img)
        {
            out[idx] = Some((glb_offset, byte_len, mime.to_owned()));
        }
    }
    Ok(out)
}

/// Extract `(glb_byte_offset, byte_len)` slices for embedded `image/ktx2` textures referenced by
/// materials on reachable nodes in the active glTF scene (for parallel Web Worker transcoding via
/// `transcodeKtx2` + `World::add_glb_with_pretranscoded`). Unreferenced and non-KTX2 images map
/// to `None`.
///
/// # Errors
/// Returns an error if GLB framing, JSON, buffer layout, or collection limits are invalid.
pub fn extract_glb_ktx2_slices(bytes: &[u8]) -> Result<Vec<Option<(usize, usize)>>> {
    let (doc, bin_offset, buf_len, used_images) = parse_glb_slice_doc(bytes)?;
    if doc.images.is_empty() {
        return Ok(Vec::new());
    }
    let mut out = vec![None; doc.images.len()];
    for (idx, img) in doc.images.iter().enumerate() {
        if !used_images[idx] {
            continue;
        }
        let Some((glb_offset, byte_len)) =
            glb_image_byte_range(bytes.len(), bin_offset, buf_len, &doc, img)
        else {
            continue;
        };
        let is_ktx2 = img.mime_type.as_deref() == Some("image/ktx2")
            || bytes[glb_offset..glb_offset + byte_len].starts_with(&crate::ktx2::KTX2_MAGIC);
        if is_ktx2 {
            out[idx] = Some((glb_offset, byte_len));
        }
    }
    Ok(out)
}

/// Fast header-only dimension peek for PNG, JPEG, and WebP payloads.
/// Returns `(0, 0)` when dimensions cannot be determined from headers.
#[cfg(any(target_arch = "wasm32", test))]
#[must_use]
pub(crate) fn peek_image_dimensions(bytes: &[u8], mime: &str) -> (u32, u32) {
    match mime {
        "image/png" => {
            if bytes.len() >= 24 && &bytes[..8] == b"\x89PNG\r\n\x1a\n" && &bytes[12..16] == b"IHDR"
            {
                let w = u32::from_be_bytes([bytes[16], bytes[17], bytes[18], bytes[19]]);
                let h = u32::from_be_bytes([bytes[20], bytes[21], bytes[22], bytes[23]]);
                return (w, h);
            }
            (0, 0)
        }
        "image/jpeg" => peek_jpeg_dimensions(bytes).unwrap_or((0, 0)),
        "image/webp" => peek_webp_dimensions(bytes).unwrap_or((0, 0)),
        _ => (0, 0),
    }
}

#[cfg(any(target_arch = "wasm32", test))]
fn peek_jpeg_dimensions(bytes: &[u8]) -> Option<(u32, u32)> {
    if bytes.len() < 4 || bytes[0] != 0xFF || bytes[1] != 0xD8 {
        return None;
    }
    let mut i = 2usize;
    while i + 3 < bytes.len() {
        while i < bytes.len() && bytes[i] != 0xFF {
            i += 1;
        }
        while i < bytes.len() && bytes[i] == 0xFF {
            i += 1;
        }
        if i >= bytes.len() {
            break;
        }
        let marker = bytes[i];
        i += 1;
        if marker == 0xD9 || marker == 0xDA {
            break;
        }
        if matches!(marker, 0xD0..=0xD8 | 0x01) {
            continue;
        }
        if i + 1 >= bytes.len() {
            break;
        }
        let seg_len = usize::from(u16::from_be_bytes([bytes[i], bytes[i + 1]]));
        if seg_len < 2 || i + seg_len > bytes.len() {
            break;
        }
        if matches!(
            marker,
            0xC0 | 0xC1
                | 0xC2
                | 0xC3
                | 0xC5
                | 0xC6
                | 0xC7
                | 0xC9
                | 0xCA
                | 0xCB
                | 0xCD
                | 0xCE
                | 0xCF
        ) && seg_len >= 7
        {
            let h = u32::from(u16::from_be_bytes([bytes[i + 3], bytes[i + 4]]));
            let w = u32::from(u16::from_be_bytes([bytes[i + 5], bytes[i + 6]]));
            return Some((w, h));
        }
        i += seg_len;
    }
    None
}

#[cfg(any(target_arch = "wasm32", test))]
fn peek_webp_dimensions(bytes: &[u8]) -> Option<(u32, u32)> {
    if bytes.len() < 30 || &bytes[0..4] != b"RIFF" || &bytes[8..12] != b"WEBP" {
        return None;
    }
    match &bytes[12..16] {
        b"VP8 " if bytes.len() >= 30 => {
            let w = u32::from(u16::from_le_bytes([bytes[26], bytes[27]]) & 0x3FFF);
            let h = u32::from(u16::from_le_bytes([bytes[28], bytes[29]]) & 0x3FFF);
            Some((w, h))
        }
        b"VP8L" if bytes.len() >= 25 => {
            let bits = u32::from_le_bytes([bytes[21], bytes[22], bytes[23], bytes[24]]);
            Some(((bits & 0x3FFF) + 1, ((bits >> 14) & 0x3FFF) + 1))
        }
        b"VP8X" if bytes.len() >= 30 => {
            let w =
                (u32::from(bytes[24]) | (u32::from(bytes[25]) << 8) | (u32::from(bytes[26]) << 16))
                    + 1;
            let h =
                (u32::from(bytes[27]) | (u32::from(bytes[28]) << 8) | (u32::from(bytes[29]) << 16))
                    + 1;
            Some((w, h))
        }
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn peek_dimensions_reads_png_jpeg_and_webp_headers() {
        let mut png = Vec::new();
        png.extend_from_slice(b"\x89PNG\r\n\x1a\n");
        png.extend_from_slice(&13u32.to_be_bytes());
        png.extend_from_slice(b"IHDR");
        png.extend_from_slice(&2048u32.to_be_bytes());
        png.extend_from_slice(&1024u32.to_be_bytes());
        assert_eq!(peek_image_dimensions(&png, "image/png"), (2048, 1024));

        // Minimal JPEG SOI + SOF0 (h=512, w=768).
        let jpeg = [
            0xFF, 0xD8, 0xFF, 0xC0, 0x00, 0x0B, 0x08, 0x02, 0x00, 0x03, 0x00, 0x01, 0x01, 0x11,
            0x00,
        ];
        assert_eq!(peek_image_dimensions(&jpeg, "image/jpeg"), (768, 512));
        assert_eq!(peek_image_dimensions(&[], "image/png"), (0, 0));
    }

    #[test]
    fn downsample_2x2_and_bilinear_are_exact_and_bounded() {
        let mut src = vec![0u8; 4 * 4 * 4];
        for y in 0..4 {
            for x in 0..4 {
                let val = if (x + y) % 2 == 0 { 0u8 } else { 200u8 };
                let off = (y * 4 + x) * 4;
                src[off..off + 4].copy_from_slice(&[val, val, val, 255]);
            }
        }
        let (out2, w2, h2) = downsample_rgba(src, 4, 4, 2);
        assert_eq!((w2, h2, out2.len()), (2, 2, 16));
        for px in out2.chunks_exact(4) {
            assert_eq!(px, [100, 100, 100, 255]);
        }

        let flat = [42u8, 128, 255, 200].repeat(5 * 4);
        let (out3, w3, h3) = downsample_rgba(flat, 5, 4, 3);
        assert_eq!((w3, h3, out3.len()), (3, 2, 24));
        for px in out3.chunks_exact(4) {
            assert_eq!(px, [42, 128, 255, 200]);
        }
    }

    #[test]
    fn fast_png_decoder_matches_image_crate_across_color_types_and_filters() {
        let mut scratch = PngScratch::default();
        // Test RGB8 and RGBA8 synthetic patterns with gradients and edges to exercise Paeth/Sub/Up.
        let mut rgb = image::RgbImage::new(32, 24);
        let mut rgba = image::RgbaImage::new(32, 24);
        for y in 0..24u32 {
            for x in 0..32u32 {
                #[allow(clippy::cast_possible_truncation)]
                let r = ((x * 9 + y * 5) & 255) as u8;
                #[allow(clippy::cast_possible_truncation)]
                let g = (((x * 3) ^ (y * 11)) & 255) as u8;
                #[allow(clippy::cast_possible_truncation)]
                let b = ((x.wrapping_mul(y) + 17) & 255) as u8;
                #[allow(clippy::cast_possible_truncation)]
                let a = (255 - ((x + y) * 4).min(255)) as u8;
                rgb.put_pixel(x, y, image::Rgb([r, g, b]));
                rgba.put_pixel(x, y, image::Rgba([r, g, b, a]));
            }
        }
        for (dyn_img, edge) in [
            (DynamicImage::ImageRgb8(rgb), 64u32),
            (DynamicImage::ImageRgba8(rgba.clone()), 64u32),
            (DynamicImage::ImageRgba8(rgba), 16u32),
        ] {
            let mut png_bytes = Cursor::new(Vec::new());
            dyn_img.write_to(&mut png_bytes, ImageFormat::Png).unwrap();
            let raw_png = png_bytes.into_inner();
            let parsed = parse_fast_png(&raw_png).expect("parsed fast png");
            let (fast_raw, fw, fh) = decode_fast_png(&parsed, edge, &mut scratch).expect("decoded");

            let expected = dyn_img.into_rgba8();
            let (ew0, eh0) = (expected.width(), expected.height());
            let (exp_raw, ew, eh) = if ew0.max(eh0) > edge {
                downsample_rgba(expected.into_raw(), ew0, eh0, edge)
            } else {
                (expected.into_raw(), ew0, eh0)
            };
            assert_eq!((fw, fh), (ew, eh));
            assert_eq!(fast_raw, exp_raw);
        }
    }

    #[test]
    fn extract_glb_image_slices_skips_unused_images_and_matches_predecoded_import() {
        let (mut doc, mut bin) = super::super::tests::triangle();
        let mut png_used = Cursor::new(Vec::new());
        let used_img = image::RgbaImage::from_pixel(2, 2, image::Rgba([12, 34, 56, 255]));
        used_img.write_to(&mut png_used, ImageFormat::Png).unwrap();
        let used_bytes = png_used.into_inner();
        let mut png_unused = Cursor::new(Vec::new());
        image::RgbaImage::from_pixel(2, 2, image::Rgba([99, 88, 77, 255]))
            .write_to(&mut png_unused, ImageFormat::Png)
            .unwrap();
        let unused_bytes = png_unused.into_inner();

        let used_off = bin.len();
        bin.extend_from_slice(&used_bytes);
        let unused_off = bin.len();
        bin.extend_from_slice(&unused_bytes);

        let views = doc["bufferViews"].as_array_mut().unwrap();
        views.push(serde_json::json!({
            "buffer": 0,
            "byteOffset": used_off,
            "byteLength": used_bytes.len()
        }));
        views.push(serde_json::json!({
            "buffer": 0,
            "byteOffset": unused_off,
            "byteLength": unused_bytes.len()
        }));
        doc["images"] = serde_json::json!([
            {"mimeType": "image/png", "bufferView": 2},
            {"mimeType": "image/png", "bufferView": 3}
        ]);
        doc["textures"] = serde_json::json!([{"source": 0}]);
        doc["materials"] = serde_json::json!([{
            "pbrMetallicRoughness": {"baseColorTexture": {"index": 0}}
        }]);
        doc["meshes"][0]["primitives"][0]["material"] = serde_json::json!(0);

        let glb = super::super::tests::pack(doc, bin);
        let slices = extract_glb_image_slices(&glb).unwrap();
        assert_eq!(slices.len(), 2);
        let (off, len, mime) = slices[0].as_ref().expect("referenced image slice");
        assert_eq!(mime, "image/png");
        assert_eq!(&glb[*off..*off + *len], used_bytes.as_slice());
        assert!(slices[1].is_none(), "unused image must be skipped");

        let sync_scene = super::super::from_glb(&glb).unwrap();
        let pre = vec![
            Some(Texture {
                width: 2,
                height: 2,
                rgba: used_img.into_raw(),
            }),
            None,
        ];
        let async_scene = super::super::from_glb_with_images(&glb, pre).unwrap();
        assert_eq!(sync_scene.textures.len(), async_scene.textures.len());
        assert_eq!(sync_scene.textures[0].rgba, async_scene.textures[0].rgba);
    }
}
