//! Radiance `RGBE` (`.hdr`) and `OpenEXR` (`.exr`) decoding/encoding, `RGBM` packing,
//! `L2` spherical harmonics (`SH9`), split-sum `GGX` `PMREM` prefiltering, and equirectangular
//! sampling.

use crate::{SamplerFilter, SamplerWrap, Texture, TextureSampler};
use anyhow::{Context, Result, bail, ensure};
use glam::Vec3;
use std::f32::consts::{PI, TAU};

/// Maximum linear radiance encoded by `RGBA8` `RGBM` environment textures.
pub const HDR_RGBM_MAX_RANGE: f32 = 16.0;

/// Maximum accepted `HDR` image width in pixels.
pub const HDR_MAX_WIDTH: u32 = 4096;

/// Maximum accepted `HDR` image height in pixels.
pub const HDR_MAX_HEIGHT: u32 = 2048;

/// Default number of vertical roughness mip bands stacked in a `PMREM` atlas.
pub const PMREM_MIPS: u32 = 5;

const MAX_HEADER_BYTES: usize = 65_536;
const EXR_MAGIC: [u8; 4] = [0x76, 0x2f, 0x31, 0x01];
const EXR_FLAG_TILED: u32 = 0x0200;
const EXR_FLAG_NON_IMAGE: u32 = 0x0800;
const EXR_FLAG_MULTIPART: u32 = 0x1000;
const EXR_COMPRESSION_NONE: u8 = 0;
const EXR_COMPRESSION_RLE: u8 = 1;
const EXR_PIXEL_UINT: i32 = 0;
const EXR_PIXEL_HALF: i32 = 1;
const EXR_PIXEL_FLOAT: i32 = 2;

const SH_Y0: f32 = 0.282_094_8;
const SH_Y1: f32 = 0.488_602_52;
const SH_Y2_XY: f32 = 1.092_548_5;
const SH_Y2_Z2: f32 = 0.315_391_57;
const SH_Y2_X2Y2: f32 = 0.546_274_24;

/// Pre-integrated `L2` spherical harmonics (`SH9`) diffuse irradiance and stacked split-sum
/// `GGX` specular `PMREM` atlas.
///
/// The `pmrem_atlas` packs `mip_count` equirectangular bands vertically (`width = base_width`,
/// `height = base_height * mip_count`). Band `mip` occupies rows
/// `[mip * base_height .. (mip + 1) * base_height]` and corresponds to GGX alpha
/// `r = (mip / (mip_count - 1))^2`.
#[derive(Clone, Debug)]
pub struct IblPrefilter {
    pub sh9: [[f32; 3]; 9],
    pub pmrem_atlas: Texture,
    pub pmrem_sampler: TextureSampler,
    pub base_width: u32,
    pub base_height: u32,
    pub mip_count: u32,
}

/// Linear-light `HDR` image with `[r, g, b]` radiance pixels in row-major top-to-bottom order.
#[derive(Clone, Debug, PartialEq)]
pub struct HdrImage {
    pub width: u32,
    pub height: u32,
    pub rgb: Vec<[f32; 3]>,
}

#[derive(Clone, Copy)]
struct HeaderSpec {
    width: u32,
    height: u32,
    flip_horiz: bool,
    flip_vert: bool,
}

#[inline]
#[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
fn clamp_u8_round(val: f32) -> u8 {
    val.round().clamp(0.0, 255.0) as u8
}

#[inline]
#[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
fn clamp_u8_ceil(val: f32) -> u8 {
    val.ceil().clamp(0.0, 255.0) as u8
}

#[inline]
fn sanitize_non_neg(val: f32) -> f32 {
    if val.is_finite() { val.max(0.0) } else { 0.0 }
}

/// Convert one Radiance `RGBE` pixel `[r, g, b, e]` into linear `[r, g, b]` radiance.
#[inline]
#[must_use]
pub fn rgbe_to_rgb(px: [u8; 4]) -> [f32; 3] {
    if px[3] == 0 {
        return [0.0; 3];
    }
    let scale = 2.0_f32.powi(i32::from(px[3]) - 136);
    [
        f32::from(px[0]) * scale,
        f32::from(px[1]) * scale,
        f32::from(px[2]) * scale,
    ]
}

/// Convert one linear `[r, g, b]` radiance pixel into Radiance `RGBE` `[r, g, b, e]`.
#[inline]
#[must_use]
pub fn rgb_to_rgbe(rgb: [f32; 3]) -> [u8; 4] {
    let red = sanitize_non_neg(rgb[0]);
    let green = sanitize_non_neg(rgb[1]);
    let blue = sanitize_non_neg(rgb[2]);
    let peak = red.max(green).max(blue);
    if peak < 1e-32 {
        return [0; 4];
    }
    let biased = i32::try_from((peak.to_bits() >> 23) & 0xff).unwrap_or(0);
    let exp = biased - 126;
    let exp_u8 = u8::try_from((exp + 128).clamp(1, 255)).unwrap_or(255);
    let scale = 2.0_f32.powi(136 - i32::from(exp_u8));
    [
        clamp_u8_round(red * scale),
        clamp_u8_round(green * scale),
        clamp_u8_round(blue * scale),
        exp_u8,
    ]
}

/// Pack a linear `HDR` `[r, g, b]` pixel into `RGBA8` `RGBM` with range [`HDR_RGBM_MAX_RANGE`].
#[inline]
#[must_use]
pub fn encode_rgbm_pixel(rgb: [f32; 3]) -> [u8; 4] {
    let inv_range = 1.0 / HDR_RGBM_MAX_RANGE;
    let nr = (sanitize_non_neg(rgb[0]) * inv_range).clamp(0.0, 1.0);
    let ng = (sanitize_non_neg(rgb[1]) * inv_range).clamp(0.0, 1.0);
    let nb = (sanitize_non_neg(rgb[2]) * inv_range).clamp(0.0, 1.0);
    let peak = nr.max(ng).max(nb);
    if peak <= 1e-6 {
        return [0; 4];
    }
    let mult_u8 = clamp_u8_ceil(peak * 255.0).max(1);
    let mult = f32::from(mult_u8) / 255.0;
    let inv_mult = 255.0 / mult;
    [
        clamp_u8_round(nr * inv_mult),
        clamp_u8_round(ng * inv_mult),
        clamp_u8_round(nb * inv_mult),
        mult_u8,
    ]
}

/// Exact inverse of [`encode_rgbm_pixel`]: unpack `RGBA8` `RGBM` back to linear `HDR` `[r, g, b]`.
#[inline]
#[must_use]
pub fn decode_rgbm_pixel(px: [u8; 4]) -> [f32; 3] {
    let scale = (f32::from(px[3]) / 255.0) * HDR_RGBM_MAX_RANGE / 255.0;
    [
        f32::from(px[0]) * scale,
        f32::from(px[1]) * scale,
        f32::from(px[2]) * scale,
    ]
}

fn read_header_line<'a>(bytes: &'a [u8], cursor: &mut usize) -> Option<&'a [u8]> {
    let limit = bytes.len().min(MAX_HEADER_BYTES);
    if *cursor >= limit {
        return None;
    }
    let rest = &bytes[*cursor..limit];
    let nl = rest.iter().position(|&b| b == b'\n')?;
    let line = rest[..nl].strip_suffix(b"\r").unwrap_or(&rest[..nl]);
    *cursor += nl + 1;
    Some(line)
}

fn parse_hdr_header(bytes: &[u8]) -> Result<(HeaderSpec, usize)> {
    let mut cursor = 0usize;
    let magic = read_header_line(bytes, &mut cursor).context("missing HDR magic line")?;
    crate::scene::check(
        magic.starts_with(b"#?RADIANCE") || magic.starts_with(b"#?RGBE"),
        "invalid HDR magic header (expected #?RADIANCE or #?RGBE)",
    )?;

    let mut saw_format = false;
    loop {
        let line = read_header_line(bytes, &mut cursor).context("unterminated HDR header")?;
        if line.is_empty() {
            break;
        }
        if line.starts_with(b"#") {
            continue;
        }
        if let Some(eq_pos) = line.iter().position(|&b| b == b'=') {
            let key = line[..eq_pos].trim_ascii();
            let val = line[eq_pos + 1..].trim_ascii();
            if key == b"FORMAT" {
                crate::scene::check(
                    val == b"32-bit_rle_rgbe",
                    "unsupported HDR format (expected 32-bit_rle_rgbe)",
                )?;
                saw_format = true;
            }
        }
    }
    crate::scene::check(saw_format, "HDR header missing FORMAT=32-bit_rle_rgbe")?;

    let res_line = read_header_line(bytes, &mut cursor).context("missing HDR resolution line")?;
    let res_str = std::str::from_utf8(res_line).context("non-UTF-8 HDR resolution line")?;
    let mut tokens = res_str.split_ascii_whitespace();
    let (Some(vert_axis), Some(vert_dim), Some(horiz_axis), Some(horiz_dim), None) = (
        tokens.next(),
        tokens.next(),
        tokens.next(),
        tokens.next(),
        tokens.next(),
    ) else {
        bail!("invalid HDR resolution line");
    };

    let flip_vert = match vert_axis {
        "-Y" => false,
        "+Y" => true,
        _ => bail!("unsupported HDR Y orientation"),
    };
    let flip_horiz = match horiz_axis {
        "+X" => false,
        "-X" => true,
        _ => bail!("unsupported HDR X orientation"),
    };
    let height: u32 = vert_dim.parse().context("invalid HDR height")?;
    let width: u32 = horiz_dim.parse().context("invalid HDR width")?;
    ensure!(
        (1..=HDR_MAX_WIDTH).contains(&width) && (1..=HDR_MAX_HEIGHT).contains(&height),
        "HDR dimensions out of bounds (max {HDR_MAX_WIDTH}x{HDR_MAX_HEIGHT})"
    );
    Ok((
        HeaderSpec {
            width,
            height,
            flip_horiz,
            flip_vert,
        },
        cursor,
    ))
}

fn decode_adaptive_rle_scanline(
    data: &[u8],
    cursor: &mut usize,
    scanline: &mut [[u8; 4]],
) -> Result<()> {
    let width = scanline.len();
    for channel in 0..4 {
        let mut col = 0usize;
        while col < width {
            let code = *data.get(*cursor).context("truncated HDR RLE stream")?;
            *cursor += 1;
            if code > 128 {
                let run = usize::from(code - 128);
                crate::scene::check(
                    run > 0 && col + run <= width,
                    "HDR adaptive RLE run exceeds scanline width",
                )?;
                let val = *data.get(*cursor).context("truncated HDR RLE run value")?;
                *cursor += 1;
                for px in &mut scanline[col..col + run] {
                    px[channel] = val;
                }
                col += run;
            } else {
                let count = usize::from(code);
                crate::scene::check(
                    count > 0 && col + count <= width,
                    "HDR adaptive RLE literal exceeds scanline width",
                )?;
                let end = *cursor + count;
                crate::scene::check(end <= data.len(), "truncated HDR RLE literal payload")?;
                for (px, &val) in scanline[col..col + count]
                    .iter_mut()
                    .zip(&data[*cursor..end])
                {
                    px[channel] = val;
                }
                *cursor = end;
                col += count;
            }
        }
    }
    Ok(())
}

fn decode_legacy_scanline(data: &[u8], cursor: &mut usize, scanline: &mut [[u8; 4]]) -> Result<()> {
    let width = scanline.len();
    let mut col = 0usize;
    let mut rshift = 0u32;
    while col < width {
        crate::scene::check(
            *cursor + 4 <= data.len(),
            "truncated HDR uncompressed or old-RLE scanline",
        )?;
        let px = [
            data[*cursor],
            data[*cursor + 1],
            data[*cursor + 2],
            data[*cursor + 3],
        ];
        *cursor += 4;
        if px[0] == 1 && px[1] == 1 && px[2] == 1 {
            crate::scene::check(col > 0, "HDR old-style RLE repeat at scanline start")?;
            crate::scene::check(rshift < 24, "HDR old-style RLE shift overflow")?;
            let count = usize::from(px[3]) << rshift;
            crate::scene::check(
                col + count <= width,
                "HDR old-style RLE run exceeds scanline width",
            )?;
            let prev = scanline[col - 1];
            scanline[col..col + count].fill(prev);
            col += count;
            rshift += 8;
        } else {
            scanline[col] = px;
            col += 1;
            rshift = 0;
        }
    }
    Ok(())
}

/// Decode a Radiance `RGBE` (`.hdr`) image from bytes.
///
/// Supports `#?RADIANCE` and `#?RGBE` headers, `FORMAT=32-bit_rle_rgbe`, `-Y/+Y` and `+X/-X`
/// orientations, new-style adaptive RLE scanlines, old-style RLE scanlines, and uncompressed
/// `RGBE` scanlines up to `4096x2048`.
///
/// # Errors
/// Rejects malformed headers, unsupported formats or orientations, out-of-bounds dimensions,
/// and truncated or overflowing scanline streams.
pub fn decode_rgbe_hdr(bytes: &[u8]) -> Result<HdrImage> {
    let (spec, mut cursor) = parse_hdr_header(bytes)?;
    let width = usize::try_from(spec.width).context("HDR width overflow")?;
    let height = usize::try_from(spec.height).context("HDR height overflow")?;
    let total_pixels = width
        .checked_mul(height)
        .context("HDR pixel count overflow")?;

    let mut rgb = vec![[0.0; 3]; total_pixels];
    let mut scanline = vec![[0u8; 4]; width];

    for row in 0..height {
        crate::scene::check(cursor + 4 <= bytes.len(), "truncated HDR scanline header")?;
        let head = [
            bytes[cursor],
            bytes[cursor + 1],
            bytes[cursor + 2],
            bytes[cursor + 3],
        ];
        if (8..=32_767).contains(&width) && head[0] == 2 && head[1] == 2 && (head[2] & 0x80) == 0 {
            let coded_width = (usize::from(head[2]) << 8) | usize::from(head[3]);
            crate::scene::check(
                coded_width == width,
                "HDR adaptive RLE scanline width mismatch",
            )?;
            cursor += 4;
            decode_adaptive_rle_scanline(bytes, &mut cursor, &mut scanline)?;
        } else {
            decode_legacy_scanline(bytes, &mut cursor, &mut scanline)?;
        }

        let dst_y = if spec.flip_vert {
            height - 1 - row
        } else {
            row
        };
        let row_offset = dst_y * width;
        if spec.flip_horiz {
            for (col, &px) in scanline.iter().enumerate() {
                rgb[row_offset + (width - 1 - col)] = rgbe_to_rgb(px);
            }
        } else {
            for (col, &px) in scanline.iter().enumerate() {
                rgb[row_offset + col] = rgbe_to_rgb(px);
            }
        }
    }

    Ok(HdrImage {
        width: spec.width,
        height: spec.height,
        rgb,
    })
}

fn encode_rle_channel(plane: &[u8], out: &mut Vec<u8>) {
    let len = plane.len();
    let mut idx = 0usize;
    while idx < len {
        let mut run = 1usize;
        while idx + run < len && run < 127 && plane[idx + run] == plane[idx] {
            run += 1;
        }
        if run >= 4 {
            out.push(128 + u8::try_from(run).unwrap_or(127));
            out.push(plane[idx]);
            idx += run;
            continue;
        }
        let start = idx;
        idx += 1;
        while idx < len && idx - start < 128 {
            if idx + 3 < len
                && plane[idx] == plane[idx + 1]
                && plane[idx] == plane[idx + 2]
                && plane[idx] == plane[idx + 3]
            {
                break;
            }
            idx += 1;
        }
        let lit_len = idx - start;
        out.push(u8::try_from(lit_len).unwrap_or(128));
        out.extend_from_slice(&plane[start..idx]);
    }
}

/// Encode an [`HdrImage`] into a Radiance `RGBE` (`.hdr`) byte buffer.
///
/// Uses new-style adaptive RLE for widths in `8..=32_767` and uncompressed `RGBE` scanlines
/// otherwise.
#[must_use]
pub fn encode_rgbe_hdr(img: &HdrImage) -> Vec<u8> {
    if img.width == 0 || img.height == 0 {
        return Vec::new();
    }
    let width = img.width as usize;
    let height = img.height as usize;
    let header = format!(
        "#?RADIANCE\nFORMAT=32-bit_rle_rgbe\n\n-Y {} +X {}\n",
        img.height, img.width
    );
    let mut out = Vec::with_capacity(header.len() + width.saturating_mul(height).saturating_mul(2));
    out.extend_from_slice(header.as_bytes());

    let use_rle = (8..=32_767).contains(&width);
    let mut planes = if use_rle {
        [
            Vec::with_capacity(width),
            Vec::with_capacity(width),
            Vec::with_capacity(width),
            Vec::with_capacity(width),
        ]
    } else {
        [Vec::new(), Vec::new(), Vec::new(), Vec::new()]
    };

    for row in 0..height {
        let base = row * width;
        if use_rle {
            let hi = u8::try_from((width >> 8) & 0x7f).unwrap_or(0);
            let lo = u8::try_from(width & 0xff).unwrap_or(0);
            out.extend_from_slice(&[2, 2, hi, lo]);
            for plane in &mut planes {
                plane.clear();
            }
            for idx in base..base + width {
                let linear = img.rgb.get(idx).copied().unwrap_or([0.0; 3]);
                let rgbe = rgb_to_rgbe(linear);
                planes[0].push(rgbe[0]);
                planes[1].push(rgbe[1]);
                planes[2].push(rgbe[2]);
                planes[3].push(rgbe[3]);
            }
            for plane in &planes {
                encode_rle_channel(plane, &mut out);
            }
        } else {
            for idx in base..base + width {
                let linear = img.rgb.get(idx).copied().unwrap_or([0.0; 3]);
                out.extend_from_slice(&rgb_to_rgbe(linear));
            }
        }
    }
    out
}

fn eval_studio_radiance(dir: Vec3) -> [f32; 3] {
    let up = dir.y.clamp(-1.0, 1.0);
    // Smooth studio dome base with subtle horizon contrast and warm floor bounce.
    let sky_t = (up * 0.5 + 0.5).clamp(0.0, 1.0);
    let mut red = 0.14 + 0.20 * sky_t;
    let mut green = 0.13 + 0.24 * sky_t;
    let mut blue = 0.12 + 0.32 * sky_t;

    #[cfg(feature = "extras")]
    {
        if up < 0.0 {
            let floor_t = crate::fast_powf(-up, 0.6);
            red += 0.10 * floor_t;
            green += 0.08 * floor_t;
            blue += 0.06 * floor_t;
        }

        // Warm key softbox (upper front-right).
        let key_dir = Vec3::new(0.65, 0.55, 0.52).normalize();
        let key_dot = dir.dot(key_dir).max(0.0);
        let key_box = ((key_dot - 0.86) / 0.12).clamp(0.0, 1.0);
        let key_glow = key_box * key_box * (3.0 - 2.0 * key_box);
        red += 8.5 * key_glow;
        green += 7.1 * key_glow;
        blue += 5.2 * key_glow;

        // Cool rim fill softbox (mid-back-left).
        let rim_dir = Vec3::new(-0.75, 0.32, -0.58).normalize();
        let rim_dot = dir.dot(rim_dir).max(0.0);
        let rim_box = ((rim_dot - 0.88) / 0.10).clamp(0.0, 1.0);
        let rim_glow = rim_box * rim_box * (3.0 - 2.0 * rim_box);
        red += 2.2 * rim_glow;
        green += 3.5 * rim_glow;
        blue += 5.4 * rim_glow;

        // Overhead studio light strip along X near zenith.
        let strip_zenith = ((up - 0.82) / 0.14).clamp(0.0, 1.0);
        let strip_band = (1.0 - (dir.z.abs() / 0.30)).clamp(0.0, 1.0);
        let strip = strip_zenith * strip_zenith * strip_band;
        red += 6.0 * strip;
        green += 6.2 * strip;
        blue += 6.6 * strip;
    }
    #[cfg(not(feature = "extras"))]
    {
        let _ = (&mut red, &mut green, &mut blue);
    }

    [red, green, blue]
}

/// Generate a procedural studio `HDR` equirectangular panorama with warm key softbox,
/// cool rim fill, bright overhead strip, and soft floor bounce.
#[must_use]
#[allow(clippy::cast_precision_loss)]
pub fn generate_studio_hdr(width: u32, height: u32) -> HdrImage {
    let width = width.clamp(1, HDR_MAX_WIDTH);
    let height = height.clamp(1, HDR_MAX_HEIGHT);
    let cols = width as usize;
    let rows = height as usize;
    let inv_width = 1.0 / (width as f32);
    let inv_height = 1.0 / (height as f32);
    let mut rgb = Vec::with_capacity(cols * rows);

    for py in 0..rows {
        let polar_v = (py as f32 + 0.5) * inv_height;
        let theta = polar_v * PI;
        let sin_theta = theta.sin();
        let cos_theta = theta.cos();
        for px in 0..cols {
            let azimuth_u = (px as f32 + 0.5) * inv_width;
            let phi = (azimuth_u - 0.5) * TAU;
            let dir = Vec3::new(sin_theta * phi.cos(), cos_theta, sin_theta * phi.sin());
            rgb.push(eval_studio_radiance(dir));
        }
    }

    HdrImage { width, height, rgb }
}

impl HdrImage {
    /// Canonical [`TextureSampler`] metadata for an equirectangular `RGBM` environment texture:
    /// `wrap_u = Repeat`, `wrap_v = ClampToEdge`, `filter = Linear`, `is_hdr_rgbm = true`.
    #[must_use]
    pub const fn rgbm_sampler() -> TextureSampler {
        TextureSampler {
            wrap_u: SamplerWrap::Repeat,
            wrap_v: SamplerWrap::ClampToEdge,
            filter: SamplerFilter::Linear,
            is_hdr_rgbm: true,
            linear: false,
            mipmaps: false,
            anisotropy: 0,
        }
    }

    /// Pack linear `HDR` radiance into an `RGBA8` `RGBM` [`Texture`] decoded in shaders via
    /// `rgb * (a * 16.0)`. Pair with [`Self::rgbm_sampler`] via [`crate::Scene::push_texture_with_sampler`].
    #[must_use]
    pub fn to_rgbm_texture(&self) -> Texture {
        let pixel_count = (self.width as usize).saturating_mul(self.height as usize);
        let mut rgba = Vec::with_capacity(pixel_count.saturating_mul(4));
        let present = pixel_count.min(self.rgb.len());
        for &linear in &self.rgb[..present] {
            rgba.extend_from_slice(&encode_rgbm_pixel(linear));
        }
        rgba.resize(pixel_count.saturating_mul(4), 0);
        Texture {
            width: self.width,
            height: self.height,
            rgba,
        }
    }

    /// Convenience helper returning both the packed `RGBM` [`Texture`] and [`Self::rgbm_sampler`].
    #[must_use]
    pub fn to_rgbm_texture_with_sampler(&self) -> (Texture, TextureSampler) {
        (self.to_rgbm_texture(), Self::rgbm_sampler())
    }

    /// Reconstruct a linear-light [`HdrImage`] from a scene texture (linear `RGBA32F` / `RGBA16F`,
    /// `RGBA8`/`RGBM`, or lazy `KTX2`), suitable for runtime `PMREM` + `SH9` prefiltering.
    #[must_use]
    pub fn from_scene_texture(scene: &crate::Scene, tex_idx: usize) -> Self {
        let Some(tex) = scene.textures.get(tex_idx) else {
            return generate_studio_hdr(64, 32);
        };
        let fmt = scene.texture_format(tex_idx);
        if fmt == crate::TextureFormat2D::Rgba32f {
            let count = (tex.width as usize).saturating_mul(tex.height as usize);
            if tex.width > 0 && tex.height > 0 && tex.rgba.len() >= count.saturating_mul(16) {
                let mut rgb = Vec::with_capacity(count);
                for px in tex.rgba[..count * 16].chunks_exact(16) {
                    let r = f32::from_le_bytes([px[0], px[1], px[2], px[3]]);
                    let g = f32::from_le_bytes([px[4], px[5], px[6], px[7]]);
                    let b = f32::from_le_bytes([px[8], px[9], px[10], px[11]]);
                    rgb.push([
                        sanitize_non_neg(r),
                        sanitize_non_neg(g),
                        sanitize_non_neg(b),
                    ]);
                }
                return Self {
                    width: tex.width,
                    height: tex.height,
                    rgb,
                };
            }
        } else if fmt == crate::TextureFormat2D::Rgba16f {
            let count = (tex.width as usize).saturating_mul(tex.height as usize);
            if tex.width > 0 && tex.height > 0 && tex.rgba.len() >= count.saturating_mul(8) {
                let mut rgb = Vec::with_capacity(count);
                for px in tex.rgba[..count * 8].chunks_exact(8) {
                    let r = f16_to_f32(u16::from_le_bytes([px[0], px[1]]));
                    let g = f16_to_f32(u16::from_le_bytes([px[2], px[3]]));
                    let b = f16_to_f32(u16::from_le_bytes([px[4], px[5]]));
                    rgb.push([
                        sanitize_non_neg(r),
                        sanitize_non_neg(g),
                        sanitize_non_neg(b),
                    ]);
                }
                return Self {
                    width: tex.width,
                    height: tex.height,
                    rgb,
                };
            }
        }
        let decoded_ktx;
        let (width, height, rgba): (u32, u32, &[u8]) =
            if let Some(comp) = scene.compressed_texture_for(tex_idx) {
                decoded_ktx = comp.decode_level0_rgba8();
                (comp.width, comp.height, &decoded_ktx)
            } else {
                (tex.width, tex.height, &tex.rgba)
            };
        let count = (width as usize).saturating_mul(height as usize);
        if width == 0 || height == 0 || rgba.len() < count.saturating_mul(4) {
            return generate_studio_hdr(64, 32);
        }
        let is_rgbm = scene.texture_sampler(tex_idx).is_hdr_rgbm;
        let mut rgb = Vec::with_capacity(count);
        for px in rgba[..count * 4].chunks_exact(4) {
            let lin = if is_rgbm {
                decode_rgbm_pixel([px[0], px[1], px[2], px[3]])
            } else {
                let srgb_to_lin = |c: u8| -> f32 {
                    let s = f32::from(c) / 255.0;
                    if s <= 0.04045 {
                        s / 12.92
                    } else {
                        crate::fast_powf((s + 0.055) / 1.055, 2.4)
                    }
                };
                [srgb_to_lin(px[0]), srgb_to_lin(px[1]), srgb_to_lin(px[2])]
            };
            rgb.push(lin);
        }
        Self { width, height, rgb }
    }

    /// Bilinear equirectangular lookup along world direction `dir` for CPU path tracing.
    ///
    /// Matches GPU equirectangular mapping `u = atan2(d.z, d.x) / (2*PI) + 0.5` (repeat)
    /// and `v = acos(clamp(d.y, -1, 1)) / PI` (clamp-to-edge).
    #[must_use]
    #[allow(
        clippy::cast_precision_loss,
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss
    )]
    pub fn sample_equirect(&self, dir: Vec3) -> [f32; 3] {
        let cols = self.width as usize;
        let rows = self.height as usize;
        let Some(expected) = cols.checked_mul(rows) else {
            return [0.0; 3];
        };
        if cols == 0 || rows == 0 || self.rgb.len() < expected {
            return [0.0; 3];
        }

        let unit = if dir.is_finite() && dir.length_squared() > 1e-12 {
            dir.normalize()
        } else {
            Vec3::Y
        };
        let raw_u = unit.z.atan2(unit.x) / TAU + 0.5;
        let azimuth_u = raw_u - raw_u.floor();
        let polar_v = (unit.y.clamp(-1.0, 1.0).acos() / PI).clamp(0.0, 1.0);

        let fx = azimuth_u * (cols as f32) - 0.5;
        let fy = polar_v * (rows as f32) - 0.5;

        let x_floor = fx.floor();
        let tx = fx - x_floor;
        let x0 = (x_floor as i64).rem_euclid(i64::from(self.width)) as usize;
        let x1 = (x0 + 1) % cols;

        let fy_clamped = fy.clamp(0.0, (rows - 1) as f32);
        let y0 = (fy_clamped.floor() as usize).min(rows - 1);
        let y1 = (y0 + 1).min(rows - 1);
        let ty = fy_clamped - (y0 as f32);

        let tl = self.rgb[y0 * cols + x0];
        let tr = self.rgb[y0 * cols + x1];
        let bl = self.rgb[y1 * cols + x0];
        let br = self.rgb[y1 * cols + x1];

        std::array::from_fn(|ch| {
            let top = tl[ch] + (tr[ch] - tl[ch]) * tx;
            let bot = bl[ch] + (br[ch] - bl[ch]) * tx;
            top + (bot - top) * ty
        })
    }

    /// Integrate `L2` 9-band cosine-convolved diffuse spherical harmonics (`SH9`) over the
    /// equirectangular sphere weighted by `sin(theta) * dtheta * dphi`.
    ///
    /// Normalized by `1 / pi` so a uniform radiance `[r, g, b]` evaluates to `[r, g, b]` via
    /// [`eval_sh9`], ready for direct `PBR` diffuse `IBL` (`albedo * eval_sh9(sh9, N)`).
    #[must_use]
    #[allow(clippy::cast_precision_loss, clippy::cast_possible_truncation)]
    pub fn compute_sh9(&self) -> [[f32; 3]; 9] {
        let cols = self.width as usize;
        let rows = self.height as usize;
        let Some(expected) = cols.checked_mul(rows) else {
            return [[0.0; 3]; 9];
        };
        if cols == 0 || rows == 0 || self.rgb.len() < expected {
            return [[0.0; 3]; 9];
        }

        let step_x = (cols / 256).max(1);
        let step_y = (rows / 128).max(1);
        let inv_cols = 1.0 / (cols as f64);
        let inv_rows = 1.0 / (rows as f64);
        let dphi = std::f64::consts::TAU * (step_x as f64) * inv_cols;

        let mut acc = [[0.0_f64; 3]; 9];
        let mut weight_sum = 0.0_f64;

        let mut py = 0usize;
        while py < rows {
            let py_end = (py + step_y).min(rows);
            let theta0 = (py as f32) * (inv_rows as f32) * PI;
            let theta1 = (py_end as f32) * (inv_rows as f32) * PI;
            let c0 = f64::from(theta0.cos());
            let c1 = f64::from(theta1.cos());
            let d_cos = (c0 - c1).max(0.0);
            let dw = d_cos * dphi;
            let theta_mid = 0.5 * (theta0 + theta1);
            let sin_mid = f64::from(theta_mid.sin());
            let avg_cos = 0.5 * (c0 + c1);
            let avg_cos2 = (c0 * c0 + c0 * c1 + c1 * c1) / 3.0;
            let avg_sin2 = (1.0 - avg_cos2).max(0.0);
            let row_offset = py * cols;

            let mut px = 0usize;
            while px < cols {
                let azimuth_u = (px as f32 + 0.5) * (inv_cols as f32);
                let phi = (azimuth_u - 0.5) * TAU;
                let (sin_phi_f, cos_phi_f) = phi.sin_cos();
                let cos_phi = f64::from(cos_phi_f);
                let sin_phi = f64::from(sin_phi_f);

                let basis = [
                    f64::from(SH_Y0),
                    f64::from(SH_Y1) * avg_cos,
                    f64::from(SH_Y1) * (sin_mid * sin_phi),
                    f64::from(SH_Y1) * (sin_mid * cos_phi),
                    f64::from(SH_Y2_XY) * (sin_mid * cos_phi * avg_cos),
                    f64::from(SH_Y2_XY) * (avg_cos * sin_mid * sin_phi),
                    f64::from(SH_Y2_Z2) * (3.0 * avg_sin2 * sin_phi * sin_phi - 1.0),
                    f64::from(SH_Y2_XY) * (avg_sin2 * cos_phi * sin_phi),
                    f64::from(SH_Y2_X2Y2) * (avg_sin2 * cos_phi * cos_phi - avg_cos2),
                ];
                let pixel = self.rgb[row_offset + px];
                let red = f64::from(sanitize_non_neg(pixel[0]));
                let green = f64::from(sanitize_non_neg(pixel[1]));
                let blue = f64::from(sanitize_non_neg(pixel[2]));
                weight_sum += dw;

                for (slot, &b_val) in acc.iter_mut().zip(&basis) {
                    let w = b_val * dw;
                    slot[0] += red * w;
                    slot[1] += green * w;
                    slot[2] += blue * w;
                }
                px += step_x;
            }
            py += step_y;
        }

        if weight_sum <= 1e-12 {
            return [[0.0; 3]; 9];
        }
        let norm = (4.0 * std::f64::consts::PI) / weight_sum;
        let band_scale = [
            1.0_f64,
            2.0 / 3.0,
            2.0 / 3.0,
            2.0 / 3.0,
            0.25,
            0.25,
            0.25,
            0.25,
            0.25,
        ];
        std::array::from_fn(|k| {
            let factor = norm * band_scale[k];
            [
                (acc[k][0] * factor) as f32,
                (acc[k][1] * factor) as f32,
                (acc[k][2] * factor) as f32,
            ]
        })
    }

    /// Build a combined `SH9` diffuse irradiance probe and vertically stacked split-sum `GGX`
    /// specular `PMREM` `RGBM` atlas (`base_w x (base_h * mip_count)`).
    ///
    /// Mip `0` is a sharp copy; mips `1..mip_count` are convolved with Hammersley `GGX`
    /// importance sampling for roughness `r = (mip / (mip_count - 1))^2`.
    #[must_use]
    #[allow(clippy::cast_precision_loss)]
    pub fn build_pmrem_atlas(&self, base_w: u32, base_h: u32, mip_count: u32) -> IblPrefilter {
        let mip_count = mip_count.clamp(1, 8);
        let base_w = base_w.clamp(1, HDR_MAX_WIDTH);
        let max_base_h = (4096 / mip_count).clamp(1, HDR_MAX_HEIGHT);
        let base_h = base_h.clamp(1, max_base_h);

        let sh9 = self.compute_sh9();
        let level0 = resample_equirect_image(self, base_w, base_h);

        // Build a compact box-filtered source pyramid for filtered importance sampling
        // so rough GGX lobes integrate bright small sun peaks without aliasing.
        let mut pyramid = Vec::with_capacity(4);
        pyramid.push(level0);
        for _ in 0..3 {
            let Some(prev) = pyramid.last() else {
                break;
            };
            if prev.width <= 8 || prev.height <= 4 {
                break;
            }
            pyramid.push(downsample_half_equirect(prev));
        }

        let atlas_height = base_h * mip_count;
        let band_pixels = (base_w as usize) * (base_h as usize);
        let mut rgba = Vec::with_capacity(band_pixels * (mip_count as usize) * 4);

        // Mip 0: sharp base copy.
        for &px in &pyramid[0].rgb {
            rgba.extend_from_slice(&encode_rgbm_pixel(px));
        }

        // Mips 1..mip_count: Hammersley GGX lobe convolution computed at mip-matched resolution
        // (half-res for medium mips, quarter-res for broad rough lobes) and bilinearly upsampled.
        let half_w = if base_w >= 32 { base_w / 2 } else { base_w };
        let half_h = if base_h >= 16 { base_h / 2 } else { base_h };
        let quarter_w = if base_w >= 64 { base_w / 4 } else { half_w };
        let quarter_h = if base_h >= 32 { base_h / 4 } else { half_h };
        let denom = (mip_count - 1).max(1) as f32;

        for mip in 1..mip_count {
            let linear_t = (mip as f32) / denom;
            let roughness = linear_t * linear_t;
            let (work_w, work_h, sample_count) = if mip <= 2 {
                (half_w, half_h, 20_u32)
            } else {
                (quarter_w, quarter_h, 24_u32)
            };
            let src_idx = ((mip - 1) as usize).min(pyramid.len() - 1);
            let convolved =
                convolve_ggx_equirect(&pyramid[src_idx], work_w, work_h, roughness, sample_count);
            write_upsampled_rgbm_band(&convolved, base_w, base_h, &mut rgba);
        }

        IblPrefilter {
            sh9,
            pmrem_atlas: Texture {
                width: base_w,
                height: atlas_height,
                rgba,
            },
            pmrem_sampler: Self::rgbm_sampler(),
            base_width: base_w,
            base_height: base_h,
            mip_count,
        }
    }
}

/// Evaluate `L2` 9-band spherical harmonics diffuse radiance along world direction `dir`.
///
/// Negative ringing lobes are clamped to `0.0` per channel.
#[must_use]
pub fn eval_sh9(sh9: &[[f32; 3]; 9], dir: Vec3) -> [f32; 3] {
    let unit = if dir.is_finite() && dir.length_squared() > 1e-12 {
        dir.normalize()
    } else {
        Vec3::Y
    };
    let basis = [
        SH_Y0,
        SH_Y1 * unit.y,
        SH_Y1 * unit.z,
        SH_Y1 * unit.x,
        SH_Y2_XY * unit.x * unit.y,
        SH_Y2_XY * unit.y * unit.z,
        SH_Y2_Z2 * (3.0 * unit.z * unit.z - 1.0),
        SH_Y2_XY * unit.x * unit.z,
        SH_Y2_X2Y2 * (unit.x * unit.x - unit.y * unit.y),
    ];
    std::array::from_fn(|ch| {
        let mut sum = 0.0_f32;
        for (coeff, &b_val) in sh9.iter().zip(&basis) {
            sum += coeff[ch] * b_val;
        }
        if sum.is_finite() { sum.max(0.0) } else { 0.0 }
    })
}

#[inline]
#[allow(clippy::cast_precision_loss)]
fn radical_inverse_vdc(bits: u32) -> f32 {
    (bits.reverse_bits() as f32) * 2.328_306_4e-10
}

#[inline]
#[allow(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss
)]
fn sample_equirect_uv(img: &HdrImage, azimuth_u: f32, polar_v: f32) -> [f32; 3] {
    let cols = img.width as usize;
    let rows = img.height as usize;
    if cols == 0 || rows == 0 || img.rgb.len() < cols * rows {
        return [0.0; 3];
    }
    let cols_f = cols as f32;
    let mut u_unit = azimuth_u - azimuth_u.floor();
    if !(0.0..1.0).contains(&u_unit) {
        u_unit = 0.0;
    }
    let mut fx = u_unit * cols_f - 0.5;
    if fx < 0.0 {
        fx += cols_f;
    }
    let x0 = (fx as usize).min(cols - 1);
    let tx = (fx - (x0 as f32)).clamp(0.0, 1.0);
    let x1 = if x0 + 1 == cols { 0 } else { x0 + 1 };

    let fy = (polar_v.clamp(0.0, 1.0) * (rows as f32) - 0.5).clamp(0.0, (rows - 1) as f32);
    let y0 = (fy as usize).min(rows - 1);
    let y1 = (y0 + 1).min(rows - 1);
    let ty = fy - (y0 as f32);

    let off_top = y0 * cols;
    let off_bot = y1 * cols;
    let tl = img.rgb[off_top + x0];
    let tr = img.rgb[off_top + x1];
    let bl = img.rgb[off_bot + x0];
    let br = img.rgb[off_bot + x1];

    let top_r = tl[0] + (tr[0] - tl[0]) * tx;
    let bot_r = bl[0] + (br[0] - bl[0]) * tx;
    let top_g = tl[1] + (tr[1] - tl[1]) * tx;
    let bot_g = bl[1] + (br[1] - bl[1]) * tx;
    let top_b = tl[2] + (tr[2] - tl[2]) * tx;
    let bot_b = bl[2] + (br[2] - bl[2]) * tx;
    [
        top_r + (bot_r - top_r) * ty,
        top_g + (bot_g - top_g) * ty,
        top_b + (bot_b - top_b) * ty,
    ]
}

#[allow(clippy::cast_precision_loss)]
fn resample_equirect_image(src: &HdrImage, dst_w: u32, dst_h: u32) -> HdrImage {
    let cols = dst_w as usize;
    let rows = dst_h as usize;
    if src.width == dst_w && src.height == dst_h && src.rgb.len() >= cols * rows {
        let mut rgb = Vec::with_capacity(cols * rows);
        for &px in &src.rgb[..cols * rows] {
            rgb.push([
                sanitize_non_neg(px[0]),
                sanitize_non_neg(px[1]),
                sanitize_non_neg(px[2]),
            ]);
        }
        return HdrImage {
            width: dst_w,
            height: dst_h,
            rgb,
        };
    }

    let inv_w = 1.0 / (dst_w as f32);
    let inv_h = 1.0 / (dst_h as f32);
    let mut rgb = Vec::with_capacity(cols * rows);
    for py in 0..rows {
        let polar_v = (py as f32 + 0.5) * inv_h;
        for px in 0..cols {
            let azimuth_u = (px as f32 + 0.5) * inv_w;
            let c = sample_equirect_uv(src, azimuth_u, polar_v);
            rgb.push([
                sanitize_non_neg(c[0]),
                sanitize_non_neg(c[1]),
                sanitize_non_neg(c[2]),
            ]);
        }
    }
    HdrImage {
        width: dst_w,
        height: dst_h,
        rgb,
    }
}

fn downsample_half_equirect(src: &HdrImage) -> HdrImage {
    let src_w = src.width as usize;
    let src_h = src.height as usize;
    let dst_w = (src_w / 2).max(1);
    let dst_h = (src_h / 2).max(1);
    let mut rgb = Vec::with_capacity(dst_w * dst_h);

    for py in 0..dst_h {
        let y0 = (py * 2).min(src_h - 1);
        let y1 = (y0 + 1).min(src_h - 1);
        let row0 = y0 * src_w;
        let row1 = y1 * src_w;
        for px in 0..dst_w {
            let x0 = (px * 2).min(src_w - 1);
            let x1 = (x0 + 1) % src_w;
            let c00 = src.rgb[row0 + x0];
            let c10 = src.rgb[row0 + x1];
            let c01 = src.rgb[row1 + x0];
            let c11 = src.rgb[row1 + x1];
            rgb.push([
                0.25 * (c00[0] + c10[0] + c01[0] + c11[0]),
                0.25 * (c00[1] + c10[1] + c01[1] + c11[1]),
                0.25 * (c00[2] + c10[2] + c01[2] + c11[2]),
            ]);
        }
    }
    HdrImage {
        width: u32::try_from(dst_w).unwrap_or(1),
        height: u32::try_from(dst_h).unwrap_or(1),
        rgb,
    }
}

#[derive(Clone, Copy)]
struct GgxKernelSample {
    hx: f32,
    hy: f32,
    hz: f32,
    two_hz: f32,
    ndotl: f32,
}

#[allow(clippy::cast_precision_loss)]
fn build_ggx_kernel(roughness: f32, sample_count: u32) -> Vec<GgxKernelSample> {
    let alpha = roughness.clamp(0.02, 1.0);
    let a2 = alpha * alpha;
    let inv_n = 1.0 / (sample_count.max(1) as f32);
    let mut kernel = Vec::with_capacity(sample_count as usize);
    for idx in 0..sample_count {
        let xi1 = (idx as f32) * inv_n;
        let xi2 = radical_inverse_vdc(idx);
        let phi = TAU * xi1;
        let denom = 1.0 + (a2 - 1.0) * xi2;
        let cos_theta = ((1.0 - xi2) / denom.max(1e-6)).max(0.0).sqrt();
        let sin_theta = (1.0 - cos_theta * cos_theta).max(0.0).sqrt();
        let ndotl = 2.0 * cos_theta * cos_theta - 1.0;
        if ndotl > 1e-4 {
            kernel.push(GgxKernelSample {
                hx: phi.cos() * sin_theta,
                hy: phi.sin() * sin_theta,
                hz: cos_theta,
                two_hz: 2.0 * cos_theta,
                ndotl,
            });
        }
    }
    kernel
}

#[allow(clippy::cast_precision_loss)]
fn convolve_ggx_equirect(
    src: &HdrImage,
    out_w: u32,
    out_h: u32,
    roughness: f32,
    sample_count: u32,
) -> HdrImage {
    let cols = out_w as usize;
    let rows = out_h as usize;
    let inv_w = 1.0 / (out_w as f32);
    let inv_h = 1.0 / (out_h as f32);
    let kernel = build_ggx_kernel(roughness, sample_count);

    let mut azimuth_cs = Vec::with_capacity(cols);
    for px in 0..cols {
        let phi = ((px as f32 + 0.5) * inv_w - 0.5) * TAU;
        azimuth_cs.push((phi.cos(), phi.sin()));
    }

    let mut rgb = Vec::with_capacity(cols * rows);
    for py in 0..rows {
        let theta = ((py as f32 + 0.5) * inv_h) * PI;
        let sin_theta = theta.sin();
        let cos_theta = theta.cos();
        for &(cos_phi, sin_phi) in &azimuth_cs {
            let normal = Vec3::new(sin_theta * cos_phi, cos_theta, sin_theta * sin_phi);
            let up = if normal.y.abs() < 0.999 {
                Vec3::Y
            } else {
                Vec3::X
            };
            let tangent = up.cross(normal).normalize();
            let bitangent = normal.cross(tangent);

            let mut acc_r = 0.0_f32;
            let mut acc_g = 0.0_f32;
            let mut acc_b = 0.0_f32;
            let mut weight_sum = 0.0_f32;

            let inv_tau = 1.0 / TAU;
            let inv_pi = 1.0 / PI;
            for sample in &kernel {
                let half = tangent * sample.hx + bitangent * sample.hy + normal * sample.hz;
                let light_dir = half * sample.two_hz - normal;
                let azimuth_u = light_dir.z.atan2(light_dir.x) * inv_tau + 0.5;
                let polar_v = light_dir.y.clamp(-1.0, 1.0).acos() * inv_pi;
                let col = sample_equirect_uv(src, azimuth_u, polar_v);
                acc_r += col[0] * sample.ndotl;
                acc_g += col[1] * sample.ndotl;
                acc_b += col[2] * sample.ndotl;
                weight_sum += sample.ndotl;
            }
            if weight_sum > 1e-6 {
                let inv = 1.0 / weight_sum;
                rgb.push([acc_r * inv, acc_g * inv, acc_b * inv]);
            } else {
                rgb.push(src.sample_equirect(normal));
            }
        }
    }

    HdrImage {
        width: out_w,
        height: out_h,
        rgb,
    }
}

#[allow(clippy::cast_precision_loss)]
fn write_upsampled_rgbm_band(src: &HdrImage, dst_w: u32, dst_h: u32, out_rgba: &mut Vec<u8>) {
    let cols = dst_w as usize;
    let rows = dst_h as usize;
    if src.width == dst_w && src.height == dst_h {
        for &px in &src.rgb {
            out_rgba.extend_from_slice(&encode_rgbm_pixel(px));
        }
        return;
    }
    let inv_w = 1.0 / (dst_w as f32);
    let inv_h = 1.0 / (dst_h as f32);
    for py in 0..rows {
        let polar_v = (py as f32 + 0.5) * inv_h;
        for px in 0..cols {
            let azimuth_u = (px as f32 + 0.5) * inv_w;
            let px_rgb = sample_equirect_uv(src, azimuth_u, polar_v);
            out_rgba.extend_from_slice(&encode_rgbm_pixel(px_rgb));
        }
    }
}

/// Convert IEEE 754 binary16 (`HALF`) bits to `f32`.
#[inline]
#[must_use]
fn f16_to_f32(bits: u16) -> f32 {
    let sign = u32::from(bits & 0x8000) << 16;
    let exp = u32::from((bits >> 10) & 0x1f);
    let mant = u32::from(bits & 0x03ff);
    if exp == 0 {
        if mant == 0 {
            return f32::from_bits(sign);
        }
        let shift = mant.leading_zeros() - 21;
        let f_exp = (127 - 14 - shift) << 23;
        let f_mant = ((mant << shift) & 0x03ff) << 13;
        f32::from_bits(sign | f_exp | f_mant)
    } else if exp == 31 {
        f32::from_bits(sign | 0x7f80_0000 | (mant << 13))
    } else {
        f32::from_bits(sign | ((exp + 112) << 23) | (mant << 13))
    }
}

/// Convert `f32` to IEEE 754 binary16 (`HALF`) with round-to-nearest-even.
///
/// Finite values exceeding `65504.0` clamp to max finite half (`0x7bff`) to avoid introducing
/// spurious infinities when exporting `HDR` environments.
#[inline]
#[must_use]
#[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
pub(crate) fn f32_to_f16(val: f32) -> u16 {
    let bits = val.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff).cast_signed();
    let mant = bits & 0x007f_ffff;

    if exp == 255 {
        if mant == 0 {
            return sign | 0x7c00;
        }
        return sign | 0x7e00 | (((mant >> 13) as u16).max(1));
    }

    let unbiased = exp - 127;
    if unbiased > 15 {
        return sign | 0x7bff;
    }
    if unbiased < -25 {
        return sign;
    }
    if unbiased < -14 {
        let full_mant = 0x0080_0000 | mant;
        let shift = (-14 - unbiased) as u32 + 13;
        let half_lsb = 1_u32 << (shift - 1);
        let mask = (1_u32 << shift) - 1;
        let rem = full_mant & mask;
        let shifted = full_mant >> shift;
        let rounded = if rem > half_lsb || (rem == half_lsb && (shifted & 1) != 0) {
            shifted + 1
        } else {
            shifted
        };
        return sign | (rounded as u16);
    }

    let h_exp = (unbiased + 15) as u32;
    let rem = mant & 0x1fff;
    let shifted = mant >> 13;
    let rounded = if rem > 0x1000 || (rem == 0x1000 && (shifted & 1) != 0) {
        shifted + 1
    } else {
        shifted
    };
    if rounded >= 0x0400 {
        if h_exp + 1 >= 31 {
            sign | 0x7bff
        } else {
            sign | (((h_exp + 1) << 10) as u16)
        }
    } else {
        sign | (((h_exp << 10) | rounded) as u16)
    }
}

#[derive(Clone, Debug)]
struct ExrChannel {
    name: String,
    pixel_type: i32,
    byte_width: usize,
}

fn read_exr_cstr<'a>(bytes: &'a [u8], cursor: &mut usize, limit: usize) -> Result<&'a str> {
    let end = bytes.len().min(limit);
    crate::scene::check(*cursor < end, "unexpected EOF reading EXR header string")?;
    let slice = &bytes[*cursor..end];
    let nul = slice
        .iter()
        .position(|&b| b == 0)
        .context("unterminated EXR null-terminated string")?;
    let text = std::str::from_utf8(&slice[..nul]).context("non-UTF-8 EXR header string")?;
    *cursor += nul + 1;
    Ok(text)
}

fn read_le_i32(bytes: &[u8], cursor: &mut usize) -> Result<i32> {
    crate::scene::check(*cursor + 4 <= bytes.len(), "truncated EXR i32 field")?;
    let val = i32::from_le_bytes([
        bytes[*cursor],
        bytes[*cursor + 1],
        bytes[*cursor + 2],
        bytes[*cursor + 3],
    ]);
    *cursor += 4;
    Ok(val)
}

fn read_le_u64(bytes: &[u8], cursor: &mut usize) -> Result<u64> {
    crate::scene::check(*cursor + 8 <= bytes.len(), "truncated EXR u64 field")?;
    let val = u64::from_le_bytes([
        bytes[*cursor],
        bytes[*cursor + 1],
        bytes[*cursor + 2],
        bytes[*cursor + 3],
        bytes[*cursor + 4],
        bytes[*cursor + 5],
        bytes[*cursor + 6],
        bytes[*cursor + 7],
    ]);
    *cursor += 8;
    Ok(val)
}

fn parse_exr_chlist(payload: &[u8]) -> Result<Vec<ExrChannel>> {
    let mut pos = 0usize;
    let mut channels = Vec::new();
    while pos < payload.len() {
        if payload[pos] == 0 {
            return Ok(channels);
        }
        let name = read_exr_cstr(payload, &mut pos, payload.len())?.to_owned();
        crate::scene::check(pos + 16 <= payload.len(), "truncated EXR chlist entry")?;
        let pixel_type = read_le_i32(payload, &mut pos)?;
        // Skip pLinear (1B) and reserved (3B).
        pos += 4;
        let x_sampling = read_le_i32(payload, &mut pos)?;
        let y_sampling = read_le_i32(payload, &mut pos)?;
        crate::scene::check(
            x_sampling == 1 && y_sampling == 1,
            "subsampled EXR channels are not supported",
        )?;
        let byte_width = match pixel_type {
            EXR_PIXEL_UINT | EXR_PIXEL_FLOAT => 4,
            EXR_PIXEL_HALF => 2,
            _ => bail!("unsupported EXR channel pixel type {pixel_type}"),
        };
        channels.push(ExrChannel {
            name,
            pixel_type,
            byte_width,
        });
    }
    bail!("unterminated EXR channels attribute");
}

fn decode_exr_rle_scanline(packed: &[u8], raw_len: usize, scratch: &mut Vec<u8>) -> Result<()> {
    scratch.clear();
    scratch.reserve(raw_len);
    let mut pos = 0usize;
    while pos < packed.len() {
        let count = i8::from_le_bytes([packed[pos]]);
        pos += 1;
        if count < 0 {
            let lit_len = usize::from(count.unsigned_abs());
            crate::scene::check(
                pos + lit_len <= packed.len(),
                "truncated EXR RLE literal payload",
            )?;
            crate::scene::check(
                scratch.len() + lit_len <= raw_len,
                "EXR RLE literal run overflows scanline",
            )?;
            scratch.extend_from_slice(&packed[pos..pos + lit_len]);
            pos += lit_len;
        } else {
            let run_len = usize::from(count.unsigned_abs()) + 1;
            let val = *packed.get(pos).context("truncated EXR RLE repeat value")?;
            pos += 1;
            crate::scene::check(
                scratch.len() + run_len <= raw_len,
                "EXR RLE repeat run overflows scanline",
            )?;
            scratch.resize(scratch.len() + run_len, val);
        }
    }
    ensure!(
        scratch.len() == raw_len,
        "EXR RLE decoded length mismatch (got {}, expected {raw_len})",
        scratch.len()
    );

    // Undo OpenEXR horizontal byte predictor.
    for idx in 1..scratch.len() {
        let sum = i32::from(scratch[idx - 1]) + i32::from(scratch[idx]) - 128;
        scratch[idx] = u8::try_from(sum.rem_euclid(256)).unwrap_or(0);
    }

    // Undo OpenEXR even/odd byte reordering.
    let half = raw_len.div_ceil(2);
    let mut reordered = vec![0u8; raw_len];
    let mut t1 = 0usize;
    let mut t2 = half;
    let mut dst = 0usize;
    while dst < raw_len {
        reordered[dst] = scratch[t1];
        dst += 1;
        t1 += 1;
        if dst < raw_len {
            reordered[dst] = scratch[t2];
            dst += 1;
            t2 += 1;
        }
    }
    *scratch = reordered;
    Ok(())
}

struct ExrHeader {
    width: u32,
    height: u32,
    y_min: i32,
    y_max: i32,
    compression: u8,
    channels: Vec<ExrChannel>,
}

fn parse_exr_header(bytes: &[u8]) -> Result<(ExrHeader, usize)> {
    crate::scene::check(bytes.len() >= 8, "truncated EXR file header")?;
    crate::scene::check(bytes[0..4] == EXR_MAGIC, "invalid OpenEXR magic bytes")?;
    let version_field = u32::from_le_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]);
    let version = version_field & 0xff;
    ensure!(version == 2, "unsupported OpenEXR version {version}");
    crate::scene::check(
        (version_field & (EXR_FLAG_TILED | EXR_FLAG_NON_IMAGE | EXR_FLAG_MULTIPART)) == 0,
        "only single-part scanline OpenEXR images are supported",
    )?;

    let mut cursor = 8usize;
    let header_limit = bytes.len().min(MAX_HEADER_BYTES);
    let mut channels: Option<Vec<ExrChannel>> = None;
    let mut compression: Option<u8> = None;
    let mut data_window: Option<(i32, i32, i32, i32)> = None;

    loop {
        crate::scene::check(cursor < header_limit, "unterminated OpenEXR header")?;
        if bytes[cursor] == 0 {
            cursor += 1;
            break;
        }
        let attr_name = read_exr_cstr(bytes, &mut cursor, header_limit)?;
        let _attr_type = read_exr_cstr(bytes, &mut cursor, header_limit)?;
        let attr_size_i32 = read_le_i32(bytes, &mut cursor)?;
        let attr_size = usize::try_from(attr_size_i32)
            .ok()
            .context("negative EXR attribute size")?;
        let end = cursor
            .checked_add(attr_size)
            .context("EXR attribute size overflow")?;
        crate::scene::check(end <= bytes.len(), "truncated EXR attribute payload")?;
        let payload = &bytes[cursor..end];
        cursor = end;

        match attr_name {
            "channels" => {
                channels = Some(parse_exr_chlist(payload)?);
            }
            "compression" => {
                crate::scene::check(payload.len() == 1, "invalid EXR compression attribute")?;
                compression = Some(payload[0]);
            }
            "dataWindow" => {
                crate::scene::check(payload.len() == 16, "invalid EXR dataWindow attribute")?;
                let mut pos = 0usize;
                let x_min = read_le_i32(payload, &mut pos)?;
                let y_min = read_le_i32(payload, &mut pos)?;
                let x_max = read_le_i32(payload, &mut pos)?;
                let y_max = read_le_i32(payload, &mut pos)?;
                data_window = Some((x_min, y_min, x_max, y_max));
            }
            _ => {}
        }
    }

    let channels = channels.context("EXR header missing channels attribute")?;
    crate::scene::check(!channels.is_empty(), "EXR header has empty channel list")?;
    let compression = compression.context("EXR header missing compression attribute")?;
    ensure!(
        matches!(compression, EXR_COMPRESSION_NONE | EXR_COMPRESSION_RLE),
        "unsupported EXR compression {compression} (expected 0=NO_COMPRESSION or 1=RLE)"
    );
    let (x_min, y_min, x_max, y_max) =
        data_window.context("EXR header missing dataWindow attribute")?;
    crate::scene::check(x_max >= x_min && y_max >= y_min, "inverted EXR dataWindow")?;

    let width_i64 = i64::from(x_max) - i64::from(x_min) + 1;
    let height_i64 = i64::from(y_max) - i64::from(y_min) + 1;
    let width = u32::try_from(width_i64).context("EXR width overflow")?;
    let height = u32::try_from(height_i64).context("EXR height overflow")?;
    ensure!(
        (1..=HDR_MAX_WIDTH).contains(&width) && (1..=HDR_MAX_HEIGHT).contains(&height),
        "EXR dimensions out of bounds (max {HDR_MAX_WIDTH}x{HDR_MAX_HEIGHT})"
    );

    Ok((
        ExrHeader {
            width,
            height,
            y_min,
            y_max,
            compression,
            channels,
        },
        cursor,
    ))
}

fn read_exr_channel_sample(slice: &[u8], col: usize, pixel_type: i32) -> f32 {
    let val = match pixel_type {
        EXR_PIXEL_HALF => {
            let off = col * 2;
            f16_to_f32(u16::from_le_bytes([slice[off], slice[off + 1]]))
        }
        EXR_PIXEL_FLOAT => {
            let off = col * 4;
            f32::from_le_bytes([slice[off], slice[off + 1], slice[off + 2], slice[off + 3]])
        }
        _ => 0.0,
    };
    sanitize_non_neg(val)
}

#[derive(Clone, Copy)]
struct ExrRgbLayout {
    r: (usize, i32),
    g: (usize, i32),
    b: (usize, i32),
    raw_line_bytes: usize,
}

fn resolve_exr_rgb_layout(channels: &[ExrChannel], width: usize) -> Result<ExrRgbLayout> {
    let mut ch_r: Option<(usize, i32)> = None;
    let mut ch_g: Option<(usize, i32)> = None;
    let mut ch_b: Option<(usize, i32)> = None;
    let mut ch_y: Option<(usize, i32)> = None;
    let mut raw_line_bytes = 0usize;
    for ch in channels {
        let plane_bytes = width
            .checked_mul(ch.byte_width)
            .context("EXR scanline byte size overflow")?;
        let offset = raw_line_bytes;
        raw_line_bytes = raw_line_bytes
            .checked_add(plane_bytes)
            .context("EXR scanline total byte size overflow")?;
        match ch.name.as_str() {
            "R" => ch_r = Some((offset, ch.pixel_type)),
            "G" => ch_g = Some((offset, ch.pixel_type)),
            "B" => ch_b = Some((offset, ch.pixel_type)),
            "Y" => ch_y = Some((offset, ch.pixel_type)),
            _ => {}
        }
    }

    let (r, g, b) = match (ch_r, ch_g, ch_b, ch_y) {
        (Some(r), Some(g), Some(b), _) => (r, g, b),
        (_, _, _, Some(y)) => (y, y, y),
        _ => bail!("EXR image missing required R, G, B (or Y) channels"),
    };
    for (_, ptype) in [r, g, b] {
        crate::scene::check(
            matches!(ptype, EXR_PIXEL_HALF | EXR_PIXEL_FLOAT),
            "EXR color channels must be HALF or FLOAT",
        )?;
    }
    Ok(ExrRgbLayout {
        r,
        g,
        b,
        raw_line_bytes,
    })
}

/// Decode a single-part scanline `OpenEXR` (`.exr`) `HDR` image from bytes.
///
/// Supports version 2 single-part scanline images with `NO_COMPRESSION` (`0`) or
/// `RLE_COMPRESSION` (`1`), `R`/`G`/`B` (optional `A` or grayscale `Y`) in `HALF` (16-bit
/// IEEE 754 float) or `FLOAT` (32-bit), up to `4096x2048`.
///
/// # Errors
/// Rejects invalid magic or version flags, tiled/multipart/deep files, unsupported compression,
/// missing `R`/`G`/`B` channels, out-of-bounds dimensions, or truncated/corrupt scanlines.
pub fn decode_exr_hdr(bytes: &[u8]) -> Result<HdrImage> {
    let (header, mut cursor) = parse_exr_header(bytes)?;
    let width = header.width as usize;
    let height = header.height as usize;
    let layout = resolve_exr_rgb_layout(&header.channels, width)?;

    let table_bytes = height
        .checked_mul(8)
        .context("EXR offset table size overflow")?;
    crate::scene::check(
        cursor + table_bytes <= bytes.len(),
        "truncated EXR scanline offset table",
    )?;
    let mut offsets = Vec::with_capacity(height);
    for _ in 0..height {
        let off_u64 = read_le_u64(bytes, &mut cursor)?;
        let off = usize::try_from(off_u64).context("EXR chunk offset overflow")?;
        offsets.push(off);
    }

    let total_pixels = width
        .checked_mul(height)
        .context("EXR pixel count overflow")?;
    let mut rgb = vec![[0.0_f32; 3]; total_pixels];
    let mut seen_rows = vec![false; height];
    let mut rle_scratch = Vec::new();

    for offset in offsets {
        crate::scene::check(offset + 8 <= bytes.len(), "truncated EXR scanline header")?;
        let mut pos = offset;
        let y_coord = read_le_i32(bytes, &mut pos)?;
        let packed_size_i32 = read_le_i32(bytes, &mut pos)?;
        ensure!(
            (header.y_min..=header.y_max).contains(&y_coord),
            "EXR scanline y={y_coord} outside dataWindow"
        );
        let packed_size = usize::try_from(packed_size_i32)
            .ok()
            .context("negative EXR scanline packed size")?;
        let end = pos
            .checked_add(packed_size)
            .context("EXR scanline payload overflow")?;
        crate::scene::check(end <= bytes.len(), "truncated EXR scanline payload")?;
        let packed = &bytes[pos..end];

        let raw_line: &[u8] = if header.compression == EXR_COMPRESSION_NONE
            || packed.len() == layout.raw_line_bytes
        {
            crate::scene::check(
                packed.len() == layout.raw_line_bytes,
                "uncompressed EXR scanline length mismatch",
            )?;
            packed
        } else {
            decode_exr_rle_scanline(packed, layout.raw_line_bytes, &mut rle_scratch)?;
            &rle_scratch
        };

        let row = usize::try_from(i64::from(y_coord) - i64::from(header.y_min))
            .context("EXR scanline row index overflow")?;
        ensure!(!seen_rows[row], "duplicate EXR scanline row {y_coord}");
        seen_rows[row] = true;

        let r_slice = &raw_line[layout.r.0..];
        let g_slice = &raw_line[layout.g.0..];
        let b_slice = &raw_line[layout.b.0..];
        let dst_row = row * width;
        for col in 0..width {
            rgb[dst_row + col] = [
                read_exr_channel_sample(r_slice, col, layout.r.1),
                read_exr_channel_sample(g_slice, col, layout.g.1),
                read_exr_channel_sample(b_slice, col, layout.b.1),
            ];
        }
    }

    Ok(HdrImage {
        width: header.width,
        height: header.height,
        rgb,
    })
}

fn push_exr_attr(out: &mut Vec<u8>, name: &str, attr_type: &str, payload: &[u8]) {
    out.extend_from_slice(name.as_bytes());
    out.push(0);
    out.extend_from_slice(attr_type.as_bytes());
    out.push(0);
    let len = i32::try_from(payload.len()).unwrap_or(0);
    out.extend_from_slice(&len.to_le_bytes());
    out.extend_from_slice(payload);
}

/// Encode an [`HdrImage`] into an uncompressed 16-bit `HALF` `RGB` single-part scanline
/// `OpenEXR` (`.exr`) byte buffer.
#[must_use]
pub fn encode_exr_hdr(img: &HdrImage) -> Vec<u8> {
    if img.width == 0 || img.height == 0 {
        return Vec::new();
    }
    let width = img.width as usize;
    let height = img.height as usize;
    let x_max = i32::try_from(img.width - 1).unwrap_or(0);
    let y_max = i32::try_from(img.height - 1).unwrap_or(0);

    let mut chlist = Vec::with_capacity(64);
    // OpenEXR stores channels in alphabetical order: B, G, R.
    for name in ["B", "G", "R"] {
        chlist.extend_from_slice(name.as_bytes());
        chlist.push(0);
        chlist.extend_from_slice(&EXR_PIXEL_HALF.to_le_bytes());
        chlist.extend_from_slice(&[0u8; 4]); // pLinear + 3 reserved bytes
        chlist.extend_from_slice(&1_i32.to_le_bytes()); // xSampling
        chlist.extend_from_slice(&1_i32.to_le_bytes()); // ySampling
    }
    chlist.push(0);

    let mut box2i = [0u8; 16];
    box2i[8..12].copy_from_slice(&x_max.to_le_bytes());
    box2i[12..16].copy_from_slice(&y_max.to_le_bytes());

    let row_bytes = width.saturating_mul(6);
    let chunk_bytes = 8usize.saturating_add(row_bytes);
    let mut out =
        Vec::with_capacity(256 + height.saturating_mul(8) + height.saturating_mul(chunk_bytes));
    out.extend_from_slice(&EXR_MAGIC);
    out.extend_from_slice(&2_u32.to_le_bytes());

    push_exr_attr(&mut out, "channels", "chlist", &chlist);
    push_exr_attr(
        &mut out,
        "compression",
        "compression",
        &[EXR_COMPRESSION_NONE],
    );
    push_exr_attr(&mut out, "dataWindow", "box2i", &box2i);
    push_exr_attr(&mut out, "displayWindow", "box2i", &box2i);
    push_exr_attr(&mut out, "lineOrder", "lineOrder", &[0u8]);
    push_exr_attr(
        &mut out,
        "pixelAspectRatio",
        "float",
        &1.0_f32.to_le_bytes(),
    );
    push_exr_attr(&mut out, "screenWindowCenter", "v2f", &[0u8; 8]);
    push_exr_attr(
        &mut out,
        "screenWindowWidth",
        "float",
        &1.0_f32.to_le_bytes(),
    );
    out.push(0); // end of header

    let first_chunk_offset = out.len() + height * 8;
    for row in 0..height {
        let off = u64::try_from(first_chunk_offset + row * chunk_bytes).unwrap_or(0);
        out.extend_from_slice(&off.to_le_bytes());
    }

    let row_bytes_i32 = i32::try_from(row_bytes).unwrap_or(0);
    for row in 0..height {
        let y_i32 = i32::try_from(row).unwrap_or(0);
        out.extend_from_slice(&y_i32.to_le_bytes());
        out.extend_from_slice(&row_bytes_i32.to_le_bytes());
        let base = row * width;
        // Planar channel order matching chlist: B, G, R.
        for ch_idx in [2usize, 1, 0] {
            for col in 0..width {
                let linear = img.rgb.get(base + col).copied().unwrap_or([0.0; 3]);
                let half = f32_to_f16(sanitize_non_neg(linear[ch_idx]));
                out.extend_from_slice(&half.to_le_bytes());
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rgbe_encode_decode_roundtrip_adaptive_rle_and_raw() {
        // Adaptive RLE path (width >= 8).
        let studio = generate_studio_hdr(32, 16);
        let encoded = encode_rgbe_hdr(&studio);
        let decoded = decode_rgbe_hdr(&encoded).expect("adaptive RLE HDR should decode");
        assert_eq!(decoded.width, 32);
        assert_eq!(decoded.height, 16);
        assert_eq!(decoded.rgb.len(), studio.rgb.len());
        for (orig, dec) in studio.rgb.iter().zip(&decoded.rgb) {
            for (&orig_val, &dec_val) in orig.iter().zip(dec) {
                let err = (orig_val - dec_val).abs();
                let tol = (orig_val.abs() * 0.02).max(1e-3);
                assert!(
                    err <= tol,
                    "RLE mismatch: orig={orig_val} dec={dec_val} err={err}"
                );
            }
        }

        // Uncompressed raw path (width < 8).
        let tiny = HdrImage {
            width: 4,
            height: 2,
            rgb: vec![
                [0.0, 0.0, 0.0],
                [1.0, 0.5, 0.25],
                [4.0, 2.0, 1.0],
                [12.0, 8.0, 0.1],
                [0.2, 3.0, 6.0],
                [0.01, 0.02, 0.03],
                [2.5, 2.5, 2.5],
                [15.0, 1.0, 0.5],
            ],
        };
        let raw_encoded = encode_rgbe_hdr(&tiny);
        let raw_decoded = decode_rgbe_hdr(&raw_encoded).expect("raw HDR should decode");
        assert_eq!(raw_decoded.width, 4);
        assert_eq!(raw_decoded.height, 2);
        for (orig, dec) in tiny.rgb.iter().zip(&raw_decoded.rgb) {
            let peak = orig[0].max(orig[1]).max(orig[2]);
            // Shared 8-bit Radiance RGBE exponent quantizes every channel to <= 0.5 * peak / 128.
            let tol = (peak * 0.01).max(1e-3);
            for (&orig_val, &dec_val) in orig.iter().zip(dec) {
                let err = (orig_val - dec_val).abs();
                assert!(err <= tol, "raw mismatch: orig={orig_val} dec={dec_val}");
            }
        }

        // Old-style RLE scanline + flipped +Y -X orientation.
        let mut old_rle = b"#?RGBE\nFORMAT=32-bit_rle_rgbe\n\n+Y 2 -X 4\n".to_vec();
        let bottom_px = rgb_to_rgbe([2.0, 1.0, 0.5]);
        let top_px = rgb_to_rgbe([0.5, 4.0, 8.0]);
        // Row 0 (bottom due to +Y): 1 pixel + repeat 3 via old-style RLE [1, 1, 1, 3].
        old_rle.extend_from_slice(&bottom_px);
        old_rle.extend_from_slice(&[1, 1, 1, 3]);
        // Row 1 (top due to +Y): 2 distinct pixels + repeat 2.
        old_rle.extend_from_slice(&top_px);
        old_rle.extend_from_slice(&bottom_px);
        old_rle.extend_from_slice(&[1, 1, 1, 2]);

        let flipped = decode_rgbe_hdr(&old_rle).expect("old-style RLE HDR should decode");
        assert_eq!(flipped.width, 4);
        assert_eq!(flipped.height, 2);
        // Because of +Y (vertical flip) and -X (horizontal flip), top_px at (row=1, col=0)
        // lands at top row (y=0), rightmost column (x=3).
        assert!((flipped.rgb[3][1] - 4.0).abs() < 0.1);
        assert!((flipped.rgb[3][2] - 8.0).abs() < 0.2);
        // Row 0 landed at bottom row (y=1).
        assert!((flipped.rgb[4][0] - 2.0).abs() < 0.1);
    }

    #[test]
    fn rgbm_pack_and_decode_accuracy_across_hdr_range() {
        let samples = [
            [0.0, 0.0, 0.0],
            [0.05, 0.02, 0.01],
            [0.5, 0.25, 0.125],
            [1.0, 1.0, 1.0],
            [3.5, 1.2, 0.4],
            [8.0, 4.0, 2.0],
            [12.0, 6.0, 0.5],
        ];
        let img = HdrImage {
            width: 7,
            height: 1,
            rgb: samples.to_vec(),
        };
        let (tex, tex_sampler) = img.to_rgbm_texture_with_sampler();
        assert_eq!(tex.width, 7);
        assert_eq!(tex.height, 1);
        assert_eq!(tex.rgba.len(), 28);
        assert_eq!(tex_sampler.wrap_u, SamplerWrap::Repeat);
        assert_eq!(tex_sampler.wrap_v, SamplerWrap::ClampToEdge);
        assert_eq!(tex_sampler.filter, SamplerFilter::Linear);
        assert!(tex_sampler.is_hdr_rgbm);

        for (idx, expected) in samples.iter().enumerate() {
            let off = idx * 4;
            let px = [
                tex.rgba[off],
                tex.rgba[off + 1],
                tex.rgba[off + 2],
                tex.rgba[off + 3],
            ];
            let got = decode_rgbm_pixel(px);
            for (&exp_val, &got_val) in expected.iter().zip(&got) {
                let err = (got_val - exp_val).abs();
                let tol = (exp_val.abs() * 0.025).max(0.05);
                assert!(
                    err <= tol,
                    "RGBM mismatch at sample {idx}: expected={exp_val} got={got_val} err={err}"
                );
            }
        }
    }

    #[test]
    fn sample_equirect_direction_mapping_is_consistent() {
        // 4x2 equirectangular map: top row = magenta, bottom row = cyan.
        let poles = HdrImage {
            width: 4,
            height: 2,
            rgb: vec![
                [4.0, 0.0, 4.0],
                [4.0, 0.0, 4.0],
                [4.0, 0.0, 4.0],
                [4.0, 0.0, 4.0],
                [0.0, 3.0, 3.0],
                [0.0, 3.0, 3.0],
                [0.0, 3.0, 3.0],
                [0.0, 3.0, 3.0],
            ],
        };
        let zenith = poles.sample_equirect(Vec3::Y);
        assert!((zenith[0] - 4.0).abs() < 1e-4 && zenith[1].abs() < 1e-4);
        let nadir = poles.sample_equirect(Vec3::NEG_Y);
        assert!(nadir[0].abs() < 1e-4 && (nadir[1] - 3.0).abs() < 1e-4);

        // Place a distinct gold beacon at +X (u = 0.5 -> columns 3..4, equator).
        let mut beacon = HdrImage {
            width: 8,
            height: 4,
            rgb: vec![[0.0; 3]; 32],
        };
        for row in 1..3 {
            beacon.rgb[row * 8 + 3] = [10.0, 8.0, 2.0];
            beacon.rgb[row * 8 + 4] = [10.0, 8.0, 2.0];
        }
        let plus_x = beacon.sample_equirect(Vec3::X);
        let minus_x = beacon.sample_equirect(Vec3::NEG_X);
        assert!(plus_x[0] > 9.0 && plus_x[1] > 7.0);
        assert!(minus_x[0] < 0.1 && minus_x[1] < 0.1);
    }

    #[test]
    fn decode_rejects_malformed_headers_and_oversized_dims() {
        // Wrong magic.
        assert!(
            decode_rgbe_hdr(b"NOT_HDR\nFORMAT=32-bit_rle_rgbe\n\n-Y 1 +X 1\n\0\0\0\0").is_err()
        );
        // Missing FORMAT line.
        assert!(decode_rgbe_hdr(b"#?RADIANCE\n\n-Y 1 +X 1\n\0\0\0\0").is_err());
        // Wrong FORMAT value.
        assert!(
            decode_rgbe_hdr(b"#?RADIANCE\nFORMAT=32-bit_rle_xyze\n\n-Y 1 +X 1\n\0\0\0\0").is_err()
        );
        // Oversized dimensions (> 4096x2048).
        assert!(
            decode_rgbe_hdr(b"#?RADIANCE\nFORMAT=32-bit_rle_rgbe\n\n-Y 1 +X 5000\n\0\0\0\0")
                .is_err()
        );
        assert!(
            decode_rgbe_hdr(b"#?RADIANCE\nFORMAT=32-bit_rle_rgbe\n\n-Y 3000 +X 1\n\0\0\0\0")
                .is_err()
        );
        // Truncated pixel payload.
        assert!(decode_rgbe_hdr(b"#?RADIANCE\nFORMAT=32-bit_rle_rgbe\n\n-Y 2 +X 2\n\0\0").is_err());
    }

    #[test]
    fn sh9_energy_conservation_and_hemisphere_directionality() {
        // Uniform constant radiance must evaluate identically along every direction.
        let constant = HdrImage {
            width: 32,
            height: 16,
            rgb: vec![[2.5, 1.25, 0.5]; 32 * 16],
        };
        let sh_const = constant.compute_sh9();
        for dir in [
            Vec3::Y,
            Vec3::NEG_Y,
            Vec3::X,
            Vec3::NEG_X,
            Vec3::Z,
            Vec3::new(1.0, 2.0, -3.0),
        ] {
            let got = eval_sh9(&sh_const, dir);
            assert!((got[0] - 2.5).abs() < 1e-3, "R mismatch: {got:?}");
            assert!((got[1] - 1.25).abs() < 1e-3, "G mismatch: {got:?}");
            assert!((got[2] - 0.5).abs() < 1e-3, "B mismatch: {got:?}");
        }

        // Upper-hemisphere sky = [4.0, 2.0, 1.0], lower hemisphere = [0.0; 3].
        let mut hemi = HdrImage {
            width: 64,
            height: 32,
            rgb: vec![[0.0; 3]; 64 * 32],
        };
        for py in 0..16 {
            for px in 0..64 {
                hemi.rgb[py * 64 + px] = [4.0, 2.0, 1.0];
            }
        }
        let sh_hemi = hemi.compute_sh9();
        let up = eval_sh9(&sh_hemi, Vec3::Y);
        let horiz = eval_sh9(&sh_hemi, Vec3::X);
        let down = eval_sh9(&sh_hemi, Vec3::NEG_Y);
        assert!((up[0] - 4.0).abs() < 0.08, "up={up:?}");
        assert!((horiz[0] - 2.0).abs() < 0.05, "horiz={horiz:?}");
        assert!(down[0] < 0.08, "down={down:?}");
        assert!(up[0] > horiz[0] * 1.8 && horiz[0] > down[0] + 1.5);
    }

    #[test]
    fn pmrem_atlas_roughness_mips_decrease_variance_monotonically() {
        let studio = generate_studio_hdr(128, 64);
        let prefilter = studio.build_pmrem_atlas(128, 64, PMREM_MIPS);
        assert_eq!(prefilter.base_width, 128);
        assert_eq!(prefilter.base_height, 64);
        assert_eq!(prefilter.mip_count, PMREM_MIPS);
        assert_eq!(prefilter.pmrem_atlas.width, 128);
        assert_eq!(prefilter.pmrem_atlas.height, 64 * PMREM_MIPS);
        assert_eq!(
            prefilter.pmrem_atlas.rgba.len(),
            (128 * 64 * PMREM_MIPS * 4) as usize
        );
        assert!(prefilter.pmrem_sampler.is_hdr_rgbm);

        // Compute luminance variance in each stacked mip band 0..PMREM_MIPS.
        let band_pixels = (prefilter.base_width * prefilter.base_height) as usize;
        let mut variances = Vec::with_capacity(PMREM_MIPS as usize);
        for mip in 0..PMREM_MIPS as usize {
            let start = mip * band_pixels * 4;
            let mut lums = Vec::with_capacity(band_pixels);
            for p in 0..band_pixels {
                let off = start + p * 4;
                let rgb = decode_rgbm_pixel([
                    prefilter.pmrem_atlas.rgba[off],
                    prefilter.pmrem_atlas.rgba[off + 1],
                    prefilter.pmrem_atlas.rgba[off + 2],
                    prefilter.pmrem_atlas.rgba[off + 3],
                ]);
                let lum = 0.2126 * rgb[0] + 0.7152 * rgb[1] + 0.0722 * rgb[2];
                lums.push(lum);
            }
            #[allow(clippy::cast_precision_loss)]
            let mean = lums.iter().copied().sum::<f32>() / (lums.len() as f32);
            #[allow(clippy::cast_precision_loss)]
            let var =
                lums.iter().map(|&l| (l - mean) * (l - mean)).sum::<f32>() / (lums.len() as f32);
            assert!(mean > 0.1, "mip {mip} lost energy: mean={mean}");
            variances.push(var);
        }
        for pair in variances.windows(2) {
            assert!(
                pair[0] > pair[1],
                "PMREM variance must decrease monotonically across mips: {variances:?}"
            );
        }
    }

    fn exr_rle_compress_line(raw: &[u8]) -> Vec<u8> {
        let len = raw.len();
        let half = len.div_ceil(2);
        let mut buf = vec![0u8; len];
        let mut t1 = 0usize;
        let mut t2 = half;
        let mut idx = 0usize;
        while idx < len {
            buf[t1] = raw[idx];
            t1 += 1;
            idx += 1;
            if idx < len {
                buf[t2] = raw[idx];
                t2 += 1;
                idx += 1;
            }
        }
        for i in (1..len).rev() {
            let diff = i32::from(buf[i]) - i32::from(buf[i - 1]) + 384;
            buf[i] = u8::try_from(diff & 0xff).unwrap_or(0);
        }
        let mut packed = Vec::new();
        let mut pos = 0usize;
        while pos < len {
            let mut run = 1usize;
            while pos + run < len && run < 128 && buf[pos + run] == buf[pos] {
                run += 1;
            }
            if run >= 3 {
                packed.push(u8::try_from(run - 1).unwrap_or(127));
                packed.push(buf[pos]);
                pos += run;
            } else {
                let start = pos;
                pos += 1;
                while pos < len && pos - start < 128 {
                    if pos + 2 < len && buf[pos] == buf[pos + 1] && buf[pos] == buf[pos + 2] {
                        break;
                    }
                    pos += 1;
                }
                let lit = pos - start;
                let neg = i8::try_from(-(i16::try_from(lit).unwrap_or(1))).unwrap_or(-1);
                packed.push(neg.to_le_bytes()[0]);
                packed.extend_from_slice(&buf[start..pos]);
            }
        }
        if packed.len() >= len {
            raw.to_vec()
        } else {
            packed
        }
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn exr_half_float_and_rle_encode_decode_roundtrip() {
        // 1. Uncompressed 16-bit HALF RGB round-trip via encode_exr_hdr + decode_exr_hdr.
        let studio = generate_studio_hdr(16, 8);
        let encoded = encode_exr_hdr(&studio);
        assert_eq!(&encoded[0..4], &EXR_MAGIC);
        let decoded = decode_exr_hdr(&encoded).expect("HALF EXR should decode");
        assert_eq!(decoded.width, 16);
        assert_eq!(decoded.height, 8);
        assert_eq!(decoded.rgb.len(), studio.rgb.len());
        for (orig, dec) in studio.rgb.iter().zip(&decoded.rgb) {
            for (&o, &d) in orig.iter().zip(dec) {
                let tol = (o.abs() * 0.002).max(1e-3);
                assert!((o - d).abs() <= tol, "HALF EXR mismatch: orig={o} dec={d}");
            }
        }

        // 2. 32-bit FLOAT RGBA + RLE compression + non-zero dataWindow origin.
        let width = 12usize;
        let height = 4usize;
        let mut expected = Vec::with_capacity(width * height);
        for row in 0..height {
            for col in 0..width {
                #[allow(clippy::cast_precision_loss)]
                let r = if col < 6 {
                    3.25
                } else {
                    (row * width + col) as f32 * 0.5
                };
                #[allow(clippy::cast_precision_loss)]
                let g = if col < 6 { 1.5 } else { (row as f32) + 0.125 };
                let b = 0.75;
                expected.push([r, g, b]);
            }
        }

        let mut chlist = Vec::new();
        for name in ["A", "B", "G", "R"] {
            chlist.extend_from_slice(name.as_bytes());
            chlist.push(0);
            chlist.extend_from_slice(&EXR_PIXEL_FLOAT.to_le_bytes());
            chlist.extend_from_slice(&[0u8; 4]);
            chlist.extend_from_slice(&1_i32.to_le_bytes());
            chlist.extend_from_slice(&1_i32.to_le_bytes());
        }
        chlist.push(0);

        let mut box2i = [0u8; 16];
        box2i[0..4].copy_from_slice(&10_i32.to_le_bytes());
        box2i[4..8].copy_from_slice(&20_i32.to_le_bytes());
        box2i[8..12].copy_from_slice(&21_i32.to_le_bytes());
        box2i[12..16].copy_from_slice(&23_i32.to_le_bytes());

        let mut exr = Vec::new();
        exr.extend_from_slice(&EXR_MAGIC);
        exr.extend_from_slice(&2_u32.to_le_bytes());
        push_exr_attr(&mut exr, "channels", "chlist", &chlist);
        push_exr_attr(
            &mut exr,
            "compression",
            "compression",
            &[EXR_COMPRESSION_RLE],
        );
        push_exr_attr(&mut exr, "dataWindow", "box2i", &box2i);
        exr.push(0);

        let mut chunks = Vec::with_capacity(height);
        for row in 0..height {
            let mut raw = Vec::with_capacity(width * 16);
            // A channel = 1.0
            for _ in 0..width {
                raw.extend_from_slice(&1.0_f32.to_le_bytes());
            }
            // B, G, R channels
            for ch_idx in [2usize, 1, 0] {
                for col in 0..width {
                    raw.extend_from_slice(&expected[row * width + col][ch_idx].to_le_bytes());
                }
            }
            let packed = exr_rle_compress_line(&raw);
            assert!(
                packed.len() < raw.len(),
                "test scanline should actually exercise RLE decompression"
            );
            chunks.push((20 + i32::try_from(row).unwrap(), packed));
        }

        let mut cur_off = exr.len() + height * 8;
        for (_, packed) in &chunks {
            exr.extend_from_slice(&(u64::try_from(cur_off).unwrap()).to_le_bytes());
            cur_off += 8 + packed.len();
        }
        for (y_coord, packed) in chunks {
            exr.extend_from_slice(&y_coord.to_le_bytes());
            exr.extend_from_slice(&(i32::try_from(packed.len()).unwrap()).to_le_bytes());
            exr.extend_from_slice(&packed);
        }

        let decoded_rle = decode_exr_hdr(&exr).expect("FLOAT RLE EXR should decode");
        assert_eq!(decoded_rle.width, 12);
        assert_eq!(decoded_rle.height, 4);
        for (exp_px, got_px) in expected.iter().zip(&decoded_rle.rgb) {
            for (&e, &g) in exp_px.iter().zip(got_px) {
                assert!((e - g).abs() < 1e-6, "FLOAT RLE mismatch: exp={e} got={g}");
            }
        }

        // 3. Reject malformed EXR headers (bad magic, tiled flag, unsupported compression).
        assert!(decode_exr_hdr(b"NOT_EXR!").is_err());
        let mut tiled = encoded.clone();
        tiled[5] |= 0x02; // set TILED bit (0x0200)
        assert!(decode_exr_hdr(&tiled).is_err());
        let mut bad_zip = encoded;
        if let Some(pos) = bad_zip
            .windows(b"compression\0compression\0".len())
            .position(|w| w == b"compression\0compression\0")
        {
            bad_zip[pos + b"compression\0compression\0".len() + 4] = 3; // ZIP
            assert!(decode_exr_hdr(&bad_zip).is_err());
        }
    }
}
