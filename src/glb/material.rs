use std::io::Cursor;

use anyhow::{Context, Result, bail, ensure};
use image::{DynamicImage, ImageDecoder, ImageFormat, ImageReader, Limits};
use serde::Deserialize;

use super::Importer;
use crate::{Material, Texture, TextureRef};

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
pub(super) struct Image {
    buffer_view: usize,
    mime_type: String,
}

#[derive(Deserialize)]
pub(super) struct Source {
    source: Option<usize>,
    #[serde(default)]
    extensions: Webp,
}

#[derive(Default, Deserialize)]
struct Webp {
    #[serde(rename = "EXT_texture_webp")]
    webp: Option<ImageIndex>,
}

#[derive(Deserialize)]
struct ImageIndex {
    source: usize,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct Map {
    index: usize,
    #[serde(default)]
    tex_coord: usize,
    scale: Option<f32>,
    #[serde(default)]
    extensions: MapExtensions,
}

#[derive(Default, Deserialize)]
struct MapExtensions {
    #[serde(rename = "KHR_texture_transform")]
    transform: Option<UvTransform>,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct UvTransform {
    tex_coord: Option<usize>,
    offset: Option<[f32; 2]>,
    rotation: Option<f32>,
    scale: Option<[f32; 2]>,
}

#[derive(Default, Deserialize)]
#[serde(default, rename_all = "camelCase")]
struct Pbr {
    base_color_factor: Option<[f32; 4]>,
    metallic_factor: Option<f32>,
    roughness_factor: Option<f32>,
    base_color_texture: Option<Map>,
    metallic_roughness_texture: Option<Map>,
}

#[derive(Default, Deserialize)]
struct Extensions {
    #[serde(rename = "KHR_materials_unlit")]
    unlit: Option<serde::de::IgnoredAny>,
    #[serde(rename = "KHR_materials_emissive_strength")]
    strength: Option<Strength>,
}

#[derive(Deserialize)]
struct Strength {
    #[serde(rename = "emissiveStrength")]
    value: Option<f32>,
}

#[derive(Default, Deserialize)]
#[serde(default, rename_all = "camelCase")]
pub(super) struct Description {
    name: String,
    pbr_metallic_roughness: Pbr,
    double_sided: bool,
    alpha_mode: Option<String>,
    alpha_cutoff: Option<f32>,
    emissive_factor: [f32; 3],
    normal_texture: Option<Map>,
    emissive_texture: Option<Map>,
    occlusion_texture: Option<serde::de::IgnoredAny>,
    extensions: Extensions,
}

impl Importer<'_> {
    pub(super) fn material(&mut self, index: Option<usize>) -> Result<usize> {
        if let Some(&id) = self.materials.get(&index) {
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
        if desc.occlusion_texture.is_some() {
            self.warn("Occlusion maps are ignored");
        }
        let material = Material {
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
            alpha_cutoff,
            blend,
            double_sided: desc.double_sided,
            unlit: desc.extensions.unlit.is_some(),
        };
        let id = self.scene.materials.len();
        self.scene.materials.push(material);
        self.materials.insert(index, id);
        Ok(id)
    }

    fn map(&mut self, map: Option<&Map>) -> Result<Option<TextureRef>> {
        let Some(map) = map else { return Ok(None) };
        let tr = map.extensions.transform.as_ref();
        let uv = tr.and_then(|t| t.tex_coord).unwrap_or(map.tex_coord);
        ensure!(uv == 0, "only TEXCOORD_0 is supported");
        let src = self
            .doc
            .textures
            .get(map.index)
            .context("invalid texture index")?;
        let image = src
            .extensions
            .webp
            .as_ref()
            .map(|webp| webp.source)
            .or(src.source)
            .context("texture has no supported source")?;

        // The same image can have many independent UV transforms and color usages.
        let texture = if let Some(&id) = self.images.get(&image) {
            id
        } else {
            let pixels = self
                .decode(image)
                .with_context(|| format!("image {image}"))?;
            let id = self.scene.textures.len();
            self.scene.textures.push(pixels);
            self.images.insert(image, id);
            id
        };
        Ok(Some(TextureRef {
            texture,
            offset: tr.and_then(|t| t.offset).unwrap_or_default(),
            scale: tr.and_then(|t| t.scale).unwrap_or([1.; 2]),
            rotation: tr.and_then(|t| t.rotation).unwrap_or_default(),
        }))
    }

    fn decode(&mut self, index: usize) -> Result<Texture> {
        let image = self.doc.images.get(index).context("invalid image index")?;
        let format = match image.mime_type.as_str() {
            "image/png" => ImageFormat::Png,
            "image/jpeg" => ImageFormat::Jpeg,
            "image/webp" => ImageFormat::WebP,
            _ => bail!("unsupported embedded image format"),
        };
        ensure!(
            self.scene.textures.len() < 512,
            "too many resident textures"
        );
        let data = self.data.image(image.buffer_view)?;
        ensure!(data.len() <= 64 << 20, "image payload exceeds 64 MiB");
        self.encoded_bytes_left = self
            .encoded_bytes_left
            .checked_sub(data.len())
            .context("encoded image budget exceeded")?;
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
        let (w, h) = decoder.dimensions();
        ensure!(w > 0 && h > 0, "empty image");
        self.pixel_budget = self
            .pixel_budget
            .checked_sub(u64::from(w) * u64::from(h))
            .context("decoded image budget exceeded")?;
        let rgba = DynamicImage::from_decoder(decoder)?.into_rgba8();
        let (mut width, mut height) = (rgba.width(), rgba.height());
        let mut raw = rgba.into_raw();
        if width.max(height) > self.edge {
            self.warn("Large textures were downsampled to the configured size limit");
            (raw, width, height) = downsample_rgba(raw, width, height, self.edge);
        }
        self.held_bytes = self
            .held_bytes
            .checked_sub(raw.len())
            .context("texture memory budget exceeded")?;
        Ok(Texture {
            width,
            height,
            rgba: raw,
        })
    }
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
        for ((out, p0), p1) in dst_row
            .chunks_exact_mut(4)
            .zip(r0.chunks_exact(8))
            .zip(r1.chunks_exact(8))
        {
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn downsample_2x2_and_bilinear_are_exact_and_bounded() {
        // 4x4 checkerboard of 0 and 200 -> 2x2 averages to exact 100 in every channel.
        let mut src = vec![0u8; 4 * 4 * 4];
        for y in 0..4 {
            for x in 0..4 {
                let val = if (x + y) % 2 == 0 { 0u8 } else { 200u8 };
                let off = (y * 4 + x) * 4;
                src[off..off + 4].copy_from_slice(&[val, val, val, 255]);
            }
        }
        let (out2, w2, h2) = downsample_rgba(src.clone(), 4, 4, 2);
        assert_eq!((w2, h2, out2.len()), (2, 2, 16));
        for px in out2.chunks_exact(4) {
            assert_eq!(px, [100, 100, 100, 255]);
        }

        // Non-power-of-two bilinear downscale 6x4 -> 3x2 (exact 2x2) and 5x4 -> 3x2 (bilinear).
        let flat = [42u8, 128, 255, 200].repeat(5 * 4);
        let (out3, w3, h3) = downsample_rgba(flat, 5, 4, 3);
        assert_eq!((w3, h3, out3.len()), (3, 2, 24));
        for px in out3.chunks_exact(4) {
            assert_eq!(px, [42, 128, 255, 200]);
        }
    }
}
