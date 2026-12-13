//! Radiance `RGBE` (`.hdr`) decoding, encoding, `RGBM` packing, and equirectangular sampling.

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

const MAX_HEADER_BYTES: usize = 65_536;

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
    ensure!(
        magic.starts_with(b"#?RADIANCE") || magic.starts_with(b"#?RGBE"),
        "invalid HDR magic header (expected #?RADIANCE or #?RGBE)"
    );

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
                ensure!(
                    val == b"32-bit_rle_rgbe",
                    "unsupported HDR format (expected 32-bit_rle_rgbe)"
                );
                saw_format = true;
            }
        }
    }
    ensure!(saw_format, "HDR header missing FORMAT=32-bit_rle_rgbe");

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
                ensure!(
                    run > 0 && col + run <= width,
                    "HDR adaptive RLE run exceeds scanline width"
                );
                let val = *data.get(*cursor).context("truncated HDR RLE run value")?;
                *cursor += 1;
                for px in &mut scanline[col..col + run] {
                    px[channel] = val;
                }
                col += run;
            } else {
                let count = usize::from(code);
                ensure!(
                    count > 0 && col + count <= width,
                    "HDR adaptive RLE literal exceeds scanline width"
                );
                let end = *cursor + count;
                ensure!(end <= data.len(), "truncated HDR RLE literal payload");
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
        ensure!(
            *cursor + 4 <= data.len(),
            "truncated HDR uncompressed or old-RLE scanline"
        );
        let px = [
            data[*cursor],
            data[*cursor + 1],
            data[*cursor + 2],
            data[*cursor + 3],
        ];
        *cursor += 4;
        if px[0] == 1 && px[1] == 1 && px[2] == 1 {
            ensure!(col > 0, "HDR old-style RLE repeat at scanline start");
            ensure!(rshift < 24, "HDR old-style RLE shift overflow");
            let count = usize::from(px[3]) << rshift;
            ensure!(
                col + count <= width,
                "HDR old-style RLE run exceeds scanline width"
            );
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
        ensure!(cursor + 4 <= bytes.len(), "truncated HDR scanline header");
        let head = [
            bytes[cursor],
            bytes[cursor + 1],
            bytes[cursor + 2],
            bytes[cursor + 3],
        ];
        if (8..=32_767).contains(&width) && head[0] == 2 && head[1] == 2 && (head[2] & 0x80) == 0 {
            let coded_width = (usize::from(head[2]) << 8) | usize::from(head[3]);
            ensure!(
                coded_width == width,
                "HDR adaptive RLE scanline width mismatch"
            );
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

    if up < 0.0 {
        let floor_t = (-up).powf(0.6);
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
        let azimuth_u = (unit.z.atan2(unit.x) / TAU + 0.5).rem_euclid(1.0);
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
}
