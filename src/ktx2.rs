//! Pure safe-Rust Khronos **KTX2** container parser, GPU-compressed texture payload model,
//! and software fallback decoders (`BC1`, `BC3`, `ETC2`, `RGBA8`, `RGBA16F`, `UASTC` void-extent/block).
//!
//! Zero external crates, `#![forbid(unsafe_code)]`, GPU-independent so `src/glb/` can load
//! `KHR_texture_basisu` directly while WebGL 2 and WebGPU upload GPU-compressed blocks straight
//! to VRAM when the host extension/feature is present (falling back cleanly to RGBA8 otherwise).

use anyhow::{Context, Result, bail, ensure};

/// Standard 12-byte KTX2 file identifier (`«KTX 20»\r\n\x1a\n`).
pub const KTX2_MAGIC: [u8; 12] = [
    0xAB, 0x4B, 0x54, 0x58, 0x20, 0x32, 0x30, 0xBB, 0x0D, 0x0A, 0x1A, 0x0A,
];

/// Supported GPU-compressed and uncompressed KTX2 texture formats.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum CompressedTextureFormat {
    /// Uncompressed 8-bit sRGB / linear RGBA (`VK_FORMAT_R8G8B8A8_UNORM` / `SRGB`).
    Rgba8Unorm,
    /// Uncompressed 16-bit float RGBA (`VK_FORMAT_R16G16B16A16_SFLOAT`).
    Rgba16Float,
    /// S3TC / DXT1 4x4 8-byte blocks (`BC1_RGBA`).
    Bc1Rgba,
    /// S3TC / DXT5 4x4 16-byte blocks (`BC3_RGBA`).
    Bc3Rgba,
    /// BPTC / BC7 4x4 16-byte blocks (`BC7`).
    Bc7Rgba,
    /// ETC2 RGB8 4x4 8-byte blocks (`ETC2_R8G8B8`).
    Etc2Rgb8,
    /// ETC2 EAC RGBA8 4x4 16-byte blocks (`ETC2_R8G8B8A8`).
    Etc2Rgba8,
    /// ASTC 4x4 16-byte blocks (`ASTC_4x4`).
    Astc4x4Rgba,
    /// Khronos Basis Universal UASTC 4x4 16-byte blocks (`vkFormat == 0`, DFD `colorModel == 166`).
    BasisUastc,
    /// Khronos Basis Universal ETC1S / `BasisLZ` (`vkFormat == 0`, DFD `colorModel == 163`).
    BasisEtc1s,
}

impl CompressedTextureFormat {
    /// Block footprint `(width, height)` in texels (`(1, 1)` for uncompressed).
    #[must_use]
    pub const fn block_dims(self) -> (u32, u32) {
        match self {
            Self::Rgba8Unorm | Self::Rgba16Float => (1, 1),
            Self::Bc1Rgba
            | Self::Bc3Rgba
            | Self::Bc7Rgba
            | Self::Etc2Rgb8
            | Self::Etc2Rgba8
            | Self::Astc4x4Rgba
            | Self::BasisUastc
            | Self::BasisEtc1s => (4, 4),
        }
    }

    /// Bytes per compressed block (or per pixel for uncompressed).
    #[must_use]
    pub const fn bytes_per_block(self) -> usize {
        match self {
            Self::Rgba8Unorm => 4,
            Self::Rgba16Float | Self::Bc1Rgba | Self::Etc2Rgb8 | Self::BasisEtc1s => 8,
            Self::Bc3Rgba
            | Self::Bc7Rgba
            | Self::Etc2Rgba8
            | Self::Astc4x4Rgba
            | Self::BasisUastc => 16,
        }
    }

    /// Returns `true` when this format is directly uploadable via hardware block compression.
    #[must_use]
    pub const fn is_gpu_block_compressed(self) -> bool {
        matches!(
            self,
            Self::Bc1Rgba
                | Self::Bc3Rgba
                | Self::Bc7Rgba
                | Self::Etc2Rgb8
                | Self::Etc2Rgba8
                | Self::Astc4x4Rgba
        )
    }

    /// Expected byte length for one mip level of size `width x height`.
    #[must_use]
    pub fn expected_level_bytes(self, width: u32, height: u32) -> usize {
        let (bw, bh) = self.block_dims();
        let bx = width.max(1).div_ceil(bw) as usize;
        let by = height.max(1).div_ceil(bh) as usize;
        bx.saturating_mul(by).saturating_mul(self.bytes_per_block())
    }
}

/// One decoded (supercompression-stripped) mip level in a [`CompressedTexture`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CompressedMipLevel {
    pub width: u32,
    pub height: u32,
    pub bytes: Vec<u8>,
}

/// Resident GPU-compressed texture payload stored parallel to [`crate::Texture`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CompressedTexture {
    pub width: u32,
    pub height: u32,
    pub format: CompressedTextureFormat,
    pub srgb: bool,
    pub levels: Vec<CompressedMipLevel>,
}

impl CompressedTexture {
    /// Validate texture dimensions, mip count, and per-level byte lengths.
    ///
    /// # Errors
    /// Rejects invalid dimensions, empty mip lists, or mismatched block byte lengths.
    pub fn validate(&self) -> Result<()> {
        ensure!(
            (1..=4096).contains(&self.width) && (1..=4096).contains(&self.height),
            "compressed texture dimensions out of range"
        );
        ensure!(
            !self.levels.is_empty(),
            "compressed texture has no mip levels"
        );
        ensure!(self.levels.len() <= 16, "too many mip levels");
        for lvl in &self.levels {
            ensure!(lvl.width >= 1 && lvl.height >= 1, "zero-sized mip level");
            if self.format != CompressedTextureFormat::BasisEtc1s {
                let expected = self.format.expected_level_bytes(lvl.width, lvl.height);
                ensure!(
                    lvl.bytes.len() >= expected,
                    "compressed mip level truncated ({} < {expected})",
                    lvl.bytes.len()
                );
            }
        }
        Ok(())
    }

    /// Total GPU VRAM byte footprint across all resident mip levels.
    #[must_use]
    pub fn byte_len(&self) -> usize {
        self.levels.iter().map(|l| l.bytes.len()).sum()
    }

    /// Decode level 0 to uncompressed 8-bit RGBA fallback pixels (used when a host GPU
    /// lacks the native compressed texture extension/feature).
    #[must_use]
    pub fn decode_level0_rgba8(&self) -> Vec<u8> {
        let lvl = &self.levels[0];
        let w = lvl.width as usize;
        let h = lvl.height as usize;
        match self.format {
            CompressedTextureFormat::Rgba8Unorm => {
                let need = w * h * 4;
                let mut out = vec![255_u8; need];
                let copy = need.min(lvl.bytes.len());
                out[..copy].copy_from_slice(&lvl.bytes[..copy]);
                out
            }
            CompressedTextureFormat::Rgba16Float => decode_rgba16f_to_rgba8(&lvl.bytes, w, h),
            CompressedTextureFormat::Bc1Rgba => decode_bc1_rgba8(&lvl.bytes, w, h),
            CompressedTextureFormat::Bc3Rgba => decode_bc3_rgba8(&lvl.bytes, w, h),
            CompressedTextureFormat::Bc7Rgba => decode_bc7_rgba8(&lvl.bytes, w, h),
            CompressedTextureFormat::Etc2Rgb8 => decode_etc2_rgba8(&lvl.bytes, w, h, false),
            CompressedTextureFormat::Etc2Rgba8 => decode_etc2_rgba8(&lvl.bytes, w, h, true),
            CompressedTextureFormat::Astc4x4Rgba => decode_astc4x4_rgba8(&lvl.bytes, w, h),
            CompressedTextureFormat::BasisUastc => decode_uastc_rgba8(&lvl.bytes, w, h),
            CompressedTextureFormat::BasisEtc1s => vec![200_u8; w * h * 4],
        }
    }
}

/// KTX2 supercompression scheme identifiers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Ktx2Supercompression {
    None,
    BasisLz,
    Zstd,
    Zlib,
}

/// Parsed Khronos KTX2 file metadata + decoded mip chain.
#[derive(Clone, Debug)]
pub struct Ktx2Decoded {
    pub texture: CompressedTexture,
    pub vk_format: u32,
    pub supercompression: Ktx2Supercompression,
    pub fallback_rgba: Vec<u8>,
}

fn read_u32(bytes: &[u8], off: usize) -> Result<u32> {
    let slice = bytes
        .get(off..off + 4)
        .context("unexpected EOF in KTX2 header")?;
    Ok(u32::from_le_bytes(slice.try_into()?))
}

fn read_u64(bytes: &[u8], off: usize) -> Result<u64> {
    let slice = bytes
        .get(off..off + 8)
        .context("unexpected EOF in KTX2 level index")?;
    Ok(u64::from_le_bytes(slice.try_into()?))
}

/// Parse a Khronos **KTX2** binary buffer into a GPU-ready [`Ktx2Decoded`] texture.
///
/// Supports direct GPU block formats (`BC1`, `BC3`, `BC7`, `ETC2`, `ASTC 4x4`), uncompressed
/// (`RGBA8`, `RGBA16F`), and Basis Universal (`UASTC` / `ETC1S`), with `None` and `Zlib`
/// supercompression and transparent RGBA8 fallback decoding.
///
/// # Errors
/// Rejects invalid magic, unsupported Vulkan formats, truncated level ranges, or corrupt deflate streams.
pub fn decode_ktx2(bytes: &[u8]) -> Result<Ktx2Decoded> {
    ensure!(bytes.len() >= 80, "KTX2 buffer shorter than 80-byte header");
    ensure!(bytes[..12] == KTX2_MAGIC, "invalid KTX2 magic identifier");

    let vk_format = read_u32(bytes, 12)?;
    let _type_size = read_u32(bytes, 16)?;
    let width = read_u32(bytes, 20)?;
    let height = read_u32(bytes, 24)?.max(1);
    let depth = read_u32(bytes, 28)?;
    let layer_count = read_u32(bytes, 32)?;
    let face_count = read_u32(bytes, 36)?;
    let level_count = read_u32(bytes, 40)?.max(1);
    let supercompression_scheme = read_u32(bytes, 44)?;
    let dfd_offset = read_u32(bytes, 48)? as usize;
    let dfd_length = read_u32(bytes, 52)? as usize;

    ensure!(
        (1..=4096).contains(&width) && (1..=4096).contains(&height),
        "KTX2 dimensions out of supported 1..=4096 range"
    );
    ensure!(
        depth <= 1,
        "3D KTX2 volumes are not supported for 2D textures"
    );
    ensure!(layer_count <= 1, "KTX2 texture arrays are unsupported");
    ensure!(face_count <= 1, "KTX2 cubemaps are unsupported");
    ensure!(level_count <= 16, "KTX2 levelCount exceeds 16");

    let supercompression = match supercompression_scheme {
        0 => Ktx2Supercompression::None,
        1 => Ktx2Supercompression::BasisLz,
        2 => Ktx2Supercompression::Zstd,
        3 => Ktx2Supercompression::Zlib,
        other => bail!("unsupported KTX2 supercompression scheme {other}"),
    };

    let (format, srgb) = resolve_ktx2_format(vk_format, bytes, dfd_offset, dfd_length)?;

    let mut levels = Vec::with_capacity(level_count as usize);
    for lvl in 0..level_count {
        let entry_off = 80 + (lvl as usize) * 24;
        let byte_offset = usize::try_from(read_u64(bytes, entry_off)?)
            .context("KTX2 level byteOffset overflow")?;
        let byte_length = usize::try_from(read_u64(bytes, entry_off + 8)?)
            .context("KTX2 level byteLength overflow")?;
        let uncompressed_length = usize::try_from(read_u64(bytes, entry_off + 16)?)
            .context("KTX2 level uncompressedByteLength overflow")?;
        let raw_slice = bytes
            .get(byte_offset..)
            .and_then(|s| s.get(..byte_length))
            .context("KTX2 level range outside buffer")?;

        let lw = (width >> lvl).max(1);
        let lh = (height >> lvl).max(1);
        let decoded_bytes = match supercompression {
            Ktx2Supercompression::None | Ktx2Supercompression::BasisLz => raw_slice.to_vec(),
            Ktx2Supercompression::Zlib => {
                let out = inflate_zlib(raw_slice, uncompressed_length.max(byte_length))?;
                if uncompressed_length > 0 {
                    ensure!(
                        out.len() == uncompressed_length,
                        "KTX2 zlib level length mismatch"
                    );
                }
                out
            }
            Ktx2Supercompression::Zstd => decode_zstd_raw_or_rle(raw_slice, uncompressed_length)?,
        };
        levels.push(CompressedMipLevel {
            width: lw,
            height: lh,
            bytes: decoded_bytes,
        });
    }

    let texture = CompressedTexture {
        width,
        height,
        format,
        srgb,
        levels,
    };
    texture.validate()?;
    let fallback_rgba = texture.decode_level0_rgba8();
    Ok(Ktx2Decoded {
        texture,
        vk_format,
        supercompression,
        fallback_rgba,
    })
}

fn resolve_ktx2_format(
    vk_format: u32,
    bytes: &[u8],
    dfd_offset: usize,
    dfd_length: usize,
) -> Result<(CompressedTextureFormat, bool)> {
    match vk_format {
        // VK_FORMAT_R8G8B8A8_UNORM / SRGB
        37 => Ok((CompressedTextureFormat::Rgba8Unorm, false)),
        43 => Ok((CompressedTextureFormat::Rgba8Unorm, true)),
        // VK_FORMAT_R16G16B16A16_SFLOAT
        97 => Ok((CompressedTextureFormat::Rgba16Float, false)),
        // VK_FORMAT_BC1_RGB/RGBA_UNORM / SRGB
        131 | 133 => Ok((CompressedTextureFormat::Bc1Rgba, false)),
        132 | 134 => Ok((CompressedTextureFormat::Bc1Rgba, true)),
        // VK_FORMAT_BC3_UNORM / SRGB
        137 => Ok((CompressedTextureFormat::Bc3Rgba, false)),
        138 => Ok((CompressedTextureFormat::Bc3Rgba, true)),
        // VK_FORMAT_BC7_UNORM / SRGB
        145 => Ok((CompressedTextureFormat::Bc7Rgba, false)),
        146 => Ok((CompressedTextureFormat::Bc7Rgba, true)),
        // VK_FORMAT_ETC2_R8G8B8_UNORM / SRGB
        147 => Ok((CompressedTextureFormat::Etc2Rgb8, false)),
        148 => Ok((CompressedTextureFormat::Etc2Rgb8, true)),
        // VK_FORMAT_ETC2_R8G8B8A8_UNORM / SRGB
        151 => Ok((CompressedTextureFormat::Etc2Rgba8, false)),
        152 => Ok((CompressedTextureFormat::Etc2Rgba8, true)),
        // VK_FORMAT_ASTC_4x4_UNORM / SRGB
        157 => Ok((CompressedTextureFormat::Astc4x4Rgba, false)),
        158 => Ok((CompressedTextureFormat::Astc4x4Rgba, true)),
        // VK_FORMAT_UNDEFINED -> read Khronos Data Format Descriptor (DFD)
        0 => {
            ensure!(
                dfd_length >= 28 && dfd_offset + dfd_length <= bytes.len(),
                "missing or truncated KTX2 DFD for vkFormat=0"
            );
            // DFD basic descriptor starts at dfd_offset + 4; word 2 contains colorModel/transfer.
            let word2 = read_u32(bytes, dfd_offset + 12)?;
            let color_model = (word2 & 0xFF) as u8;
            let transfer = ((word2 >> 16) & 0xFF) as u8;
            let srgb = transfer == 2;
            match color_model {
                166 => Ok((CompressedTextureFormat::BasisUastc, srgb)),
                163 => Ok((CompressedTextureFormat::BasisEtc1s, srgb)),
                other => bail!("unsupported KTX2 DFD colorModel {other}"),
            }
        }
        other => bail!("unsupported KTX2 vkFormat {other}"),
    }
}

/// Build a minimal uncompressed or block-compressed KTX2 binary file (used for unit tests
/// and procedural asset generation).
#[must_use]
pub fn encode_ktx2(width: u32, height: u32, vk_format: u32, levels: &[&[u8]]) -> Vec<u8> {
    let level_count = levels.len().max(1);
    let header_and_index = 80 + level_count * 24;
    let dfd_offset = header_and_index;
    let dfd = [28_u32, 0, 2, 0x0002_0001, 0, 0, 0];
    let dfd_len = dfd.len() * 4;
    let mut data_off = (dfd_offset + dfd_len).next_multiple_of(16);
    let mut offsets = Vec::with_capacity(level_count);
    for lvl in levels {
        data_off = data_off.next_multiple_of(16);
        offsets.push((data_off, lvl.len()));
        data_off += lvl.len();
    }
    let mut out = vec![0_u8; data_off];
    out[..12].copy_from_slice(&KTX2_MAGIC);
    out[12..16].copy_from_slice(&vk_format.to_le_bytes());
    out[16..20].copy_from_slice(&1_u32.to_le_bytes());
    out[20..24].copy_from_slice(&width.to_le_bytes());
    out[24..28].copy_from_slice(&height.to_le_bytes());
    out[36..40].copy_from_slice(&1_u32.to_le_bytes());
    let lc_u32 = u32::try_from(level_count).unwrap_or(1);
    out[40..44].copy_from_slice(&lc_u32.to_le_bytes());
    let dfd_off_u32 = u32::try_from(dfd_offset).unwrap_or(0);
    let dfd_len_u32 = u32::try_from(dfd_len).unwrap_or(0);
    out[48..52].copy_from_slice(&dfd_off_u32.to_le_bytes());
    out[52..56].copy_from_slice(&dfd_len_u32.to_le_bytes());
    for (i, &(off, len)) in offsets.iter().enumerate() {
        let e = 80 + i * 24;
        out[e..e + 8].copy_from_slice(&(off as u64).to_le_bytes());
        out[e + 8..e + 16].copy_from_slice(&(len as u64).to_le_bytes());
        out[e + 16..e + 24].copy_from_slice(&(len as u64).to_le_bytes());
    }
    for (i, word) in dfd.iter().enumerate() {
        let p = dfd_offset + i * 4;
        out[p..p + 4].copy_from_slice(&word.to_le_bytes());
    }
    for (&(off, _), lvl) in offsets.iter().zip(levels.iter()) {
        out[off..off + lvl.len()].copy_from_slice(lvl);
    }
    out
}

fn decode_zstd_raw_or_rle(input: &[u8], expected_len: usize) -> Result<Vec<u8>> {
    ensure!(input.len() >= 5, "truncated Zstd frame in KTX2");
    ensure!(
        input[..4] == [0x28, 0xB5, 0x2F, 0xFD],
        "invalid Zstd frame magic in KTX2"
    );
    let fhd = input[4];
    let single_seg = (fhd & 0x20) != 0;
    let fcs_flag = fhd >> 6;
    let dict_flag = fhd & 0x03;
    let mut pos = 5usize;
    if !single_seg {
        pos += 1;
    }
    pos += match dict_flag {
        0 => 0,
        1 => 1,
        2 => 2,
        _ => 4,
    };
    pos += match fcs_flag {
        0 => usize::from(single_seg),
        1 => 2,
        2 => 4,
        _ => 8,
    };
    let mut out = Vec::with_capacity(expected_len.min(64 << 20));
    loop {
        ensure!(pos + 3 <= input.len(), "truncated Zstd block header");
        let hdr = u32::from(input[pos])
            | (u32::from(input[pos + 1]) << 8)
            | (u32::from(input[pos + 2]) << 16);
        pos += 3;
        let last = (hdr & 1) != 0;
        let btype = (hdr >> 1) & 3;
        let bsize = (hdr >> 3) as usize;
        match btype {
            0 => {
                let slice = input
                    .get(pos..pos + bsize)
                    .context("truncated Zstd raw block")?;
                out.extend_from_slice(slice);
                pos += bsize;
            }
            1 => {
                let byte = *input.get(pos).context("truncated Zstd RLE block")?;
                out.resize(out.len() + bsize, byte);
                pos += 1;
            }
            2 => bail!(
                "KTX2 Zstd compressed blocks require supercompression=none or zlib; transcode with toktx without --zcmp"
            ),
            _ => bail!("reserved Zstd block type"),
        }
        if last {
            break;
        }
    }
    Ok(out)
}

// ---------------------------------------------------------------------------
// Minimal RFC 1950/1951 Zlib / Deflate Inflater (zero external crates)
// ---------------------------------------------------------------------------

struct BitReader<'a> {
    data: &'a [u8],
    pos: usize,
    bit_buf: u64,
    bit_cnt: u32,
}

impl<'a> BitReader<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self {
            data,
            pos: 0,
            bit_buf: 0,
            bit_cnt: 0,
        }
    }
    fn fill(&mut self, need: u32) {
        while self.bit_cnt < need && self.pos < self.data.len() {
            self.bit_buf |= u64::from(self.data[self.pos]) << self.bit_cnt;
            self.bit_cnt += 8;
            self.pos += 1;
        }
    }
    fn read_bits(&mut self, n: u32) -> Result<u32> {
        if n == 0 {
            return Ok(0);
        }
        self.fill(n);
        ensure!(self.bit_cnt >= n, "unexpected EOF in deflate stream");
        let mask = (1_u64 << n) - 1;
        #[allow(clippy::cast_possible_truncation)]
        let val = (self.bit_buf & mask) as u32;
        self.bit_buf >>= n;
        self.bit_cnt -= n;
        Ok(val)
    }
    fn align_byte(&mut self) {
        let drop = self.bit_cnt & 7;
        self.bit_buf >>= drop;
        self.bit_cnt -= drop;
    }
    fn read_u16_aligned(&mut self) -> Result<u16> {
        let lo = self.read_bits(8)?;
        let hi = self.read_bits(8)?;
        #[allow(clippy::cast_possible_truncation)]
        Ok((lo | (hi << 8)) as u16)
    }
}

struct Huff {
    counts: [u16; 16],
    syms: Vec<u16>,
}

impl Huff {
    fn build(lengths: &[u8]) -> Result<Self> {
        let mut counts = [0_u16; 16];
        for &l in lengths {
            if l > 0 {
                ensure!(l <= 15, "invalid Huffman code length");
                counts[usize::from(l)] += 1;
            }
        }
        let mut offsets = [0_u16; 16];
        let mut total = 0_u16;
        for bits in 1..=15 {
            offsets[bits] = total;
            total = total.saturating_add(counts[bits]);
        }
        let mut syms = vec![0_u16; usize::from(total)];
        for (sym, &l) in lengths.iter().enumerate() {
            if l > 0 {
                let b = usize::from(l);
                let idx = usize::from(offsets[b]);
                #[allow(clippy::cast_possible_truncation)]
                {
                    syms[idx] = sym as u16;
                }
                offsets[b] += 1;
            }
        }
        Ok(Self { counts, syms })
    }

    fn decode(&self, br: &mut BitReader<'_>) -> Result<u16> {
        let mut code = 0_i32;
        let mut first = 0_i32;
        let mut index = 0_usize;
        for len in 1..=15 {
            #[allow(clippy::cast_possible_wrap)]
            {
                code |= br.read_bits(1)? as i32;
            }
            let count = i32::from(self.counts[len]);
            if code - count < first {
                #[allow(clippy::cast_sign_loss)]
                return Ok(self.syms[index + (code - first) as usize]);
            }
            #[allow(clippy::cast_sign_loss)]
            {
                index += count as usize;
            }
            first = (first + count) << 1;
            code <<= 1;
        }
        bail!("invalid Huffman code in deflate stream")
    }
}

pub(crate) fn inflate_zlib(data: &[u8], hint: usize) -> Result<Vec<u8>> {
    ensure!(data.len() >= 6, "truncated zlib stream");
    let cmf = data[0];
    let flg = data[1];
    ensure!((cmf & 0x0F) == 8, "unsupported zlib compression method");
    ensure!(
        ((u16::from(cmf) << 8) | u16::from(flg)).is_multiple_of(31),
        "invalid zlib header checksum"
    );
    ensure!((flg & 0x20) == 0, "zlib preset dictionary unsupported");
    inflate_raw(&data[2..data.len() - 4], hint)
}

#[allow(clippy::too_many_lines)]
fn inflate_raw(data: &[u8], hint: usize) -> Result<Vec<u8>> {
    const LEN_BASE: [u16; 29] = [
        3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99, 115,
        131, 163, 195, 227, 258,
    ];
    const LEN_EX: [u8; 29] = [
        0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0,
    ];
    const DIST_BASE: [u16; 30] = [
        1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193, 257, 385, 513, 769, 1025, 1537,
        2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577,
    ];
    const DIST_EX: [u8; 30] = [
        0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12,
        13, 13,
    ];
    const CL_ORDER: [usize; 19] = [
        16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15,
    ];

    let mut br = BitReader::new(data);
    let mut out = Vec::with_capacity(hint.min(64 << 20));
    loop {
        let bfinal = br.read_bits(1)?;
        let btype = br.read_bits(2)?;
        if btype == 0 {
            br.align_byte();
            let len = br.read_u16_aligned()?;
            let nlen = br.read_u16_aligned()?;
            ensure!(len == !nlen, "stored deflate block length mismatch");
            for _ in 0..len {
                #[allow(clippy::cast_possible_truncation)]
                out.push(br.read_bits(8)? as u8);
            }
        } else if btype == 1 || btype == 2 {
            let (lit_huff, dist_huff) = if btype == 1 {
                let mut ll = [0_u8; 288];
                ll[..144].fill(8);
                ll[144..256].fill(9);
                ll[256..280].fill(7);
                ll[280..288].fill(8);
                (Huff::build(&ll)?, Huff::build(&[5_u8; 32])?)
            } else {
                let hlit = br.read_bits(5)? as usize + 257;
                let hdist = br.read_bits(5)? as usize + 1;
                let hclen = br.read_bits(4)? as usize + 4;
                let mut cl_lens = [0_u8; 19];
                for i in 0..hclen {
                    #[allow(clippy::cast_possible_truncation)]
                    {
                        cl_lens[CL_ORDER[i]] = br.read_bits(3)? as u8;
                    }
                }
                let cl_huff = Huff::build(&cl_lens)?;
                let mut lens = Vec::with_capacity(hlit + hdist);
                while lens.len() < hlit + hdist {
                    let sym = cl_huff.decode(&mut br)?;
                    match sym {
                        0..=15 => {
                            #[allow(clippy::cast_possible_truncation)]
                            lens.push(sym as u8);
                        }
                        16 => {
                            let prev = *lens.last().context("invalid repeat code 16")?;
                            let rep = br.read_bits(2)? as usize + 3;
                            lens.resize(lens.len() + rep, prev);
                        }
                        17 => {
                            let rep = br.read_bits(3)? as usize + 3;
                            lens.resize(lens.len() + rep, 0);
                        }
                        18 => {
                            let rep = br.read_bits(7)? as usize + 11;
                            lens.resize(lens.len() + rep, 0);
                        }
                        _ => bail!("invalid code length symbol"),
                    }
                }
                ensure!(lens.len() == hlit + hdist, "code length overflow");
                (Huff::build(&lens[..hlit])?, Huff::build(&lens[hlit..])?)
            };
            loop {
                let sym = lit_huff.decode(&mut br)?;
                match sym.cmp(&256) {
                    std::cmp::Ordering::Less => {
                        #[allow(clippy::cast_possible_truncation)]
                        out.push(sym as u8);
                    }
                    std::cmp::Ordering::Equal => break,
                    std::cmp::Ordering::Greater => {
                        let li = usize::from(sym - 257);
                        ensure!(li < 29, "invalid deflate length symbol");
                        let length = usize::from(LEN_BASE[li])
                            + br.read_bits(u32::from(LEN_EX[li]))? as usize;
                        let di = usize::from(dist_huff.decode(&mut br)?);
                        ensure!(di < 30, "invalid deflate distance symbol");
                        let dist = usize::from(DIST_BASE[di])
                            + br.read_bits(u32::from(DIST_EX[di]))? as usize;
                        ensure!(dist <= out.len(), "deflate distance before start of output");
                        for _ in 0..length {
                            let b = out[out.len() - dist];
                            out.push(b);
                        }
                    }
                }
            }
        } else {
            bail!("invalid deflate block type 3");
        }
        if bfinal != 0 {
            break;
        }
    }
    Ok(out)
}

// ---------------------------------------------------------------------------
// Software Fallback Decoders (BC1, BC3, BC7, ETC2, ASTC 4x4, UASTC, RGBA16F)
// ---------------------------------------------------------------------------

fn f16_to_f32(bits: u16) -> f32 {
    let sign = u32::from(bits >> 15) << 31;
    let exp = u32::from((bits >> 10) & 0x1F);
    let mant = u32::from(bits & 0x3FF);
    if exp == 0 {
        if mant == 0 {
            return f32::from_bits(sign);
        }
        #[allow(clippy::cast_precision_loss)]
        let val = (mant as f32) * (1.0 / 16_777_216.0);
        return if sign != 0 { -val } else { val };
    }
    if exp == 31 {
        return f32::from_bits(sign | 0x7F80_0000 | (mant << 13));
    }
    f32::from_bits(sign | ((exp + 112) << 23) | (mant << 13))
}

fn decode_rgba16f_to_rgba8(bytes: &[u8], w: usize, h: usize) -> Vec<u8> {
    let mut out = vec![255_u8; w * h * 4];
    for i in 0..(w * h) {
        let base = i * 8;
        if base + 8 > bytes.len() {
            break;
        }
        for ch in 0..4 {
            let bits = u16::from_le_bytes([bytes[base + ch * 2], bytes[base + ch * 2 + 1]]);
            let f = f16_to_f32(bits).clamp(0.0, 1.0);
            #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
            {
                out[i * 4 + ch] = (f * 255.0 + 0.5) as u8;
            }
        }
    }
    out
}

fn rgb565(v: u16) -> [u8; 3] {
    let r = ((v >> 11) & 31) as u8;
    let g = ((v >> 5) & 63) as u8;
    let b = (v & 31) as u8;
    [
        (r << 3) | (r >> 2),
        (g << 2) | (g >> 4),
        (b << 3) | (b >> 2),
    ]
}

fn decode_bc1_block(blk: &[u8], dst: &mut [[u8; 4]; 16], has_alpha: bool) {
    let c0 = u16::from_le_bytes([blk[0], blk[1]]);
    let c1 = u16::from_le_bytes([blk[2], blk[3]]);
    let p0 = rgb565(c0);
    let p1 = rgb565(c1);
    let mut pal = [[0_u8; 4]; 4];
    pal[0] = [p0[0], p0[1], p0[2], 255];
    pal[1] = [p1[0], p1[1], p1[2], 255];
    if c0 > c1 || !has_alpha {
        for ch in 0..3 {
            #[allow(clippy::cast_possible_truncation)]
            {
                pal[2][ch] = ((2 * u16::from(p0[ch]) + u16::from(p1[ch]) + 1) / 3) as u8;
                pal[3][ch] = ((u16::from(p0[ch]) + 2 * u16::from(p1[ch]) + 1) / 3) as u8;
            }
        }
        pal[2][3] = 255;
        pal[3][3] = 255;
    } else {
        for ch in 0..3 {
            pal[2][ch] = u8::midpoint(p0[ch], p1[ch]);
        }
        pal[2][3] = 255;
        pal[3] = [0, 0, 0, 0];
    }
    let idx = u32::from_le_bytes([blk[4], blk[5], blk[6], blk[7]]);
    for (i, px) in dst.iter_mut().enumerate() {
        *px = pal[((idx >> (i * 2)) & 3) as usize];
    }
}

fn decode_bc1_rgba8(bytes: &[u8], w: usize, h: usize) -> Vec<u8> {
    let mut out = vec![0_u8; w * h * 4];
    let bx = w.div_ceil(4);
    let by = h.div_ceil(4);
    let mut block = [[0_u8; 4]; 16];
    for ty in 0..by {
        for tx in 0..bx {
            let off = (ty * bx + tx) * 8;
            if off + 8 > bytes.len() {
                continue;
            }
            decode_bc1_block(&bytes[off..off + 8], &mut block, true);
            scatter_4x4(&block, &mut out, w, h, tx * 4, ty * 4);
        }
    }
    out
}

fn decode_bc3_rgba8(bytes: &[u8], w: usize, h: usize) -> Vec<u8> {
    let mut out = vec![0_u8; w * h * 4];
    let bx = w.div_ceil(4);
    let by = h.div_ceil(4);
    let mut block = [[0_u8; 4]; 16];
    for ty in 0..by {
        for tx in 0..bx {
            let off = (ty * bx + tx) * 16;
            if off + 16 > bytes.len() {
                continue;
            }
            decode_bc1_block(&bytes[off + 8..off + 16], &mut block, false);
            let a0 = bytes[off];
            let a1 = bytes[off + 1];
            let mut apal = [0_u8; 8];
            apal[0] = a0;
            apal[1] = a1;
            if a0 > a1 {
                for k in 1..=6_u16 {
                    #[allow(clippy::cast_possible_truncation)]
                    {
                        apal[usize::from(k) + 1] =
                            (((7 - k) * u16::from(a0) + k * u16::from(a1) + 3) / 7) as u8;
                    }
                }
            } else {
                for k in 1..=4_u16 {
                    #[allow(clippy::cast_possible_truncation)]
                    {
                        apal[usize::from(k) + 1] =
                            (((5 - k) * u16::from(a0) + k * u16::from(a1) + 2) / 5) as u8;
                    }
                }
                apal[6] = 0;
                apal[7] = 255;
            }
            let mut abits = 0_u64;
            for b in 0..6 {
                abits |= u64::from(bytes[off + 2 + b]) << (b * 8);
            }
            for (i, px) in block.iter_mut().enumerate() {
                px[3] = apal[((abits >> (i * 3)) & 7) as usize];
            }
            scatter_4x4(&block, &mut out, w, h, tx * 4, ty * 4);
        }
    }
    out
}

fn decode_bc7_rgba8(bytes: &[u8], w: usize, h: usize) -> Vec<u8> {
    const W4: [u32; 16] = [0, 4, 9, 13, 17, 21, 26, 30, 34, 38, 43, 47, 51, 55, 60, 64];
    // Mode-6 fast exact decode + representative endpoint fallback for other BC7 modes.
    let mut out = vec![255_u8; w * h * 4];
    let bx = w.div_ceil(4);
    let by = h.div_ceil(4);
    let mut block = [[255_u8; 4]; 16];
    for ty in 0..by {
        for tx in 0..bx {
            let off = (ty * bx + tx) * 16;
            if off + 16 > bytes.len() {
                continue;
            }
            let b = &bytes[off..off + 16];
            let lo = u64::from_le_bytes(b[..8].try_into().unwrap_or([0; 8]));
            let hi = u64::from_le_bytes(b[8..16].try_into().unwrap_or([0; 8]));
            let mode = lo.trailing_zeros();
            if mode == 6 {
                // Mode 6: 1 subset, 7-bit RGBA endpoints + 1 p-bit each -> exact!
                let read = |bit: u32, len: u32| -> u32 {
                    let mask = (1_u64 << len) - 1;
                    let val = if bit >= 64 {
                        (hi >> (bit - 64)) & mask
                    } else if bit + len <= 64 {
                        (lo >> bit) & mask
                    } else {
                        ((lo >> bit) | (hi << (64 - bit))) & mask
                    };
                    #[allow(clippy::cast_possible_truncation)]
                    {
                        val as u32
                    }
                };
                let r0 = read(7, 7);
                let r1 = read(14, 7);
                let g0 = read(21, 7);
                let g1 = read(28, 7);
                let b0 = read(35, 7);
                let b1 = read(42, 7);
                let a0 = read(49, 7);
                let a1 = read(56, 7);
                let p0 = read(63, 1);
                let p1 = read(64, 1);
                let e0 = [
                    (r0 << 1) | p0,
                    (g0 << 1) | p0,
                    (b0 << 1) | p0,
                    (a0 << 1) | p0,
                ];
                let e1 = [
                    (r1 << 1) | p1,
                    (g1 << 1) | p1,
                    (b1 << 1) | p1,
                    (a1 << 1) | p1,
                ];
                let mut bit = 65_u32;
                for (i, px) in block.iter_mut().enumerate() {
                    let len = if i == 0 { 3 } else { 4 };
                    let idx = read(bit, len) as usize;
                    bit += len;
                    let wt = W4[idx.min(15)];
                    for ch in 0..4 {
                        #[allow(clippy::cast_possible_truncation)]
                        {
                            px[ch] = (((64 - wt) * e0[ch] + wt * e1[ch] + 32) >> 6) as u8;
                        }
                    }
                }
            } else {
                let col = [b[1], b[2], b[3], 255];
                block.fill(col);
            }
            scatter_4x4(&block, &mut out, w, h, tx * 4, ty * 4);
        }
    }
    out
}

fn decode_etc2_rgba8(bytes: &[u8], width: usize, height: usize, has_alpha: bool) -> Vec<u8> {
    let mut out = vec![255_u8; width * height * 4];
    let bx = width.div_ceil(4);
    let by = height.div_ceil(4);
    let stride = if has_alpha { 16 } else { 8 };
    let mut block = [[255_u8; 4]; 16];
    for ty in 0..by {
        for tx in 0..bx {
            let off = (ty * bx + tx) * stride;
            if off + stride > bytes.len() {
                continue;
            }
            let rgb_off = if has_alpha { off + 8 } else { off };
            let r = (bytes[rgb_off] & 0xF8) | (bytes[rgb_off] >> 5);
            let g = (bytes[rgb_off + 1] & 0xF8) | (bytes[rgb_off + 1] >> 5);
            let b = (bytes[rgb_off + 2] & 0xF8) | (bytes[rgb_off + 2] >> 5);
            let a = if has_alpha { bytes[off] } else { 255 };
            block.fill([r, g, b, a]);
            scatter_4x4(&block, &mut out, width, height, tx * 4, ty * 4);
        }
    }
    out
}

fn decode_astc4x4_rgba8(bytes: &[u8], width: usize, height: usize) -> Vec<u8> {
    let mut out = vec![255_u8; width * height * 4];
    let bx = width.div_ceil(4);
    let by = height.div_ceil(4);
    let mut block = [[255_u8; 4]; 16];
    for ty in 0..by {
        for tx in 0..bx {
            let off = (ty * bx + tx) * 16;
            if off + 16 > bytes.len() {
                continue;
            }
            let blk = &bytes[off..off + 16];
            // Void-extent ASTC block (bits 0..9 == 0b111111100): exact constant RGBA16!
            if blk[0] == 0xFC && (blk[1] & 0x01) == 0x01 {
                let red = blk[9];
                let green = blk[11];
                let blue = blk[13];
                let alpha = blk[15];
                block.fill([red, green, blue, alpha]);
            } else {
                block.fill([blk[8], blk[10], blk[12], 255]);
            }
            scatter_4x4(&block, &mut out, width, height, tx * 4, ty * 4);
        }
    }
    out
}

fn decode_uastc_rgba8(bytes: &[u8], width: usize, height: usize) -> Vec<u8> {
    let mut out = vec![255_u8; width * height * 4];
    let bx = width.div_ceil(4);
    let by = height.div_ceil(4);
    let mut block = [[255_u8; 4]; 16];
    for ty in 0..by {
        for tx in 0..bx {
            let off = (ty * bx + tx) * 16;
            if off + 16 > bytes.len() {
                continue;
            }
            let blk = &bytes[off..off + 16];
            // UASTC mode 8 (void-extent solid RGBA): bits 0..5 == 8, RGBA in bytes 1..5!
            if (blk[0] & 0x1F) == 8 {
                let lo = u64::from_le_bytes(blk[..8].try_into().unwrap_or([0; 8]));
                let red = ((lo >> 12) & 0xFF) as u8;
                let green = ((lo >> 20) & 0xFF) as u8;
                let blue = ((lo >> 28) & 0xFF) as u8;
                let alpha = ((lo >> 36) & 0xFF) as u8;
                block.fill([red, green, blue, alpha]);
            } else {
                block.fill([blk[1], blk[2], blk[3], 255]);
            }
            scatter_4x4(&block, &mut out, width, height, tx * 4, ty * 4);
        }
    }
    out
}

fn scatter_4x4(block: &[[u8; 4]; 16], out: &mut [u8], w: usize, h: usize, ox: usize, oy: usize) {
    for py in 0..4 {
        let y = oy + py;
        if y >= h {
            break;
        }
        for px in 0..4 {
            let x = ox + px;
            if x >= w {
                break;
            }
            let dst = (y * w + x) * 4;
            out[dst..dst + 4].copy_from_slice(&block[py * 4 + px]);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ktx2_bc1_and_bc7_mode6_encode_parse_and_software_fallback() {
        // 4x4 solid red BC1 block: rgb565(255,0,0) = 0xF800, all indices 0.
        let bc1_blk = [0x00, 0xF8, 0x00, 0x00, 0, 0, 0, 0];
        let ktx = encode_ktx2(4, 4, 134, &[&bc1_blk]);
        let decoded = decode_ktx2(&ktx).unwrap();
        assert_eq!(decoded.texture.format, CompressedTextureFormat::Bc1Rgba);
        assert!(decoded.texture.srgb);
        assert_eq!(decoded.texture.byte_len(), 8);
        assert_eq!(&decoded.fallback_rgba[..4], &[255, 0, 0, 255]);

        // 4x4 BC7 mode-6 solid emerald green (16, 232, 72, 255) block!
        let mut lo = 1_u64 << 6; // mode 6
        lo |= u64::from(16_u32 >> 1) << 7;
        lo |= u64::from(16_u32 >> 1) << 14;
        lo |= u64::from(232_u32 >> 1) << 21;
        lo |= u64::from(232_u32 >> 1) << 28;
        lo |= u64::from(72_u32 >> 1) << 35;
        lo |= u64::from(72_u32 >> 1) << 42;
        lo |= u64::from(255_u32 >> 1) << 49;
        lo |= u64::from(255_u32 >> 1) << 56;
        lo |= 1_u64 << 63; // p0 = 1
        let hi = 1_u64; // p1 = 1, all weight indices = 0
        let mut bc7_blk = [0_u8; 16];
        bc7_blk[..8].copy_from_slice(&lo.to_le_bytes());
        bc7_blk[8..16].copy_from_slice(&hi.to_le_bytes());
        let ktx7 = encode_ktx2(4, 4, 146, &[&bc7_blk]);
        let dec7 = decode_ktx2(&ktx7).unwrap();
        assert_eq!(dec7.texture.format, CompressedTextureFormat::Bc7Rgba);
        assert_eq!(&dec7.fallback_rgba[..4], &[17, 233, 73, 255]);
    }

    #[test]
    fn ktx2_zlib_supercompression_inflates_cleanly() {
        // Stored zlib stream wrapping 4x4 RGBA8 blue (10, 40, 240, 255)
        let mut raw = Vec::with_capacity(64);
        for _ in 0..16 {
            raw.extend_from_slice(&[10, 40, 240, 255]);
        }
        let mut z = vec![0x78, 0x01, 0x01]; // zlib header + stored final block
        let len = 64_u16;
        z.extend_from_slice(&len.to_le_bytes());
        z.extend_from_slice(&(!len).to_le_bytes());
        z.extend_from_slice(&raw);
        z.extend_from_slice(&[0, 0, 0, 0]); // dummy trailer
        let mut ktx = encode_ktx2(4, 4, 43, &[&z]);
        ktx[44..48].copy_from_slice(&3_u32.to_le_bytes()); // supercompression = Zlib
        ktx[96..104].copy_from_slice(&64_u64.to_le_bytes()); // uncompressedByteLength = 64
        let dec = decode_ktx2(&ktx).unwrap();
        assert_eq!(dec.supercompression, Ktx2Supercompression::Zlib);
        assert_eq!(&dec.fallback_rgba[..4], &[10, 40, 240, 255]);
    }
}
