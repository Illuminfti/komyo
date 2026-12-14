//! Pure safe-Rust Khronos **KTX2** container parser, **Basis Universal** (`Zstd UASTC 4x4`
//! and `BasisLZ ETC1S`) decoder & hardware block transcoder (`BC7`, `BC3`, `BC1`, `ETC2`),
//! and software fallback decoders (`BC1`, `BC3`, `BC7`, `ETC2`, `UASTC`, `ETC1S`, `RGBA8`, `RGBA16F`).
//!
//! Zero external crates, `#![forbid(unsafe_code)]`, GPU-independent so `src/glb/` can load
//! `KHR_texture_basisu` directly while WebGL 2 and WebGPU transcode Basis Universal payloads
//! straight to the host GPU's native block-compressed format and upload all mip levels to VRAM.

#[cfg(feature = "ktx2-transcode")]
pub mod etc1s;
#[cfg(feature = "ktx2-transcode")]
pub mod uastc;
#[cfg(feature = "ktx2-transcode")]
pub mod zstd;

#[cfg(any(feature = "glb-parse", feature = "ktx2-transcode", feature = "extras"))]
use anyhow::{Context, bail};
use anyhow::{Result, ensure};

#[cfg(feature = "ktx2-transcode")]
use self::uastc::{EAC_ALPHA_MOD, scatter_4x4};

/// Standard 12-byte KTX2 file identifier (`«KTX 20»\r\n\x1a\n`).
pub const KTX2_MAGIC: [u8; 12] = [
    0xAB, 0x4B, 0x54, 0x58, 0x20, 0x32, 0x30, 0xBB, 0x0D, 0x0A, 0x1A, 0x0A,
];

/// Supported GPU-compressed and Basis Universal KTX2 texture formats.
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
    /// Khronos Basis Universal ETC1S opaque 8-byte blocks (`vkFormat == 0`, DFD `colorModel == 163`, 1 slice).
    BasisEtc1s,
    /// Khronos Basis Universal ETC1S color + alpha 16-byte block pairs (`vkFormat == 0`, DFD `colorModel == 163`, 2 slices).
    BasisEtc1sRgba,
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
            | Self::BasisEtc1s
            | Self::BasisEtc1sRgba => (4, 4),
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
            | Self::BasisUastc
            | Self::BasisEtc1sRgba => 16,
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

    /// Returns `true` when this format is a Basis Universal intermediate that must be transcoded
    /// to a host-supported hardware block format (or RGBA8 fallback) before GPU upload.
    #[must_use]
    pub const fn is_basis_universal(self) -> bool {
        matches!(
            self,
            Self::BasisUastc | Self::BasisEtc1s | Self::BasisEtc1sRgba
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
    pub has_alpha: bool,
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
            let expected = self.format.expected_level_bytes(lvl.width, lvl.height);
            ensure!(
                lvl.bytes.len() >= expected,
                "compressed mip level truncated ({} < {expected})",
                lvl.bytes.len()
            );
        }
        Ok(())
    }

    /// Total GPU VRAM byte footprint across all resident mip levels.
    #[must_use]
    pub fn byte_len(&self) -> usize {
        self.levels.iter().map(|l| l.bytes.len()).sum()
    }

    /// Select the optimal hardware-supported GPU block format for transcoding a Basis Universal
    /// texture given the host GPU's compressed texture capabilities.
    ///
    /// Preserves 4 bpp (`BC1` / `ETC2_RGB8`) for opaque `ETC1S` and high-fidelity 8 bpp (`BC7` /
    /// `ETC2_RGBA8` / `BC3`) for `UASTC` and alpha `ETC1S`, matching Khronos `KTX2Loader` VRAM.
    #[must_use]
    #[allow(clippy::fn_params_excessive_bools)]
    pub const fn choose_basis_target(
        &self,
        requested_srgb: bool,
        bptc: bool,
        s3tc: bool,
        s3tc_srgb: bool,
        etc: bool,
    ) -> Option<CompressedTextureFormat> {
        let can_s3tc = s3tc && (!requested_srgb || s3tc_srgb);
        match self.format {
            CompressedTextureFormat::BasisUastc => {
                if bptc {
                    Some(CompressedTextureFormat::Bc7Rgba)
                } else if etc {
                    if self.has_alpha {
                        Some(CompressedTextureFormat::Etc2Rgba8)
                    } else {
                        Some(CompressedTextureFormat::Etc2Rgb8)
                    }
                } else if can_s3tc {
                    if self.has_alpha {
                        Some(CompressedTextureFormat::Bc3Rgba)
                    } else {
                        Some(CompressedTextureFormat::Bc1Rgba)
                    }
                } else {
                    None
                }
            }
            CompressedTextureFormat::BasisEtc1s => {
                if can_s3tc {
                    Some(CompressedTextureFormat::Bc1Rgba)
                } else if etc {
                    Some(CompressedTextureFormat::Etc2Rgb8)
                } else if bptc {
                    Some(CompressedTextureFormat::Bc7Rgba)
                } else {
                    None
                }
            }
            CompressedTextureFormat::BasisEtc1sRgba => {
                if can_s3tc {
                    Some(CompressedTextureFormat::Bc3Rgba)
                } else if etc {
                    Some(CompressedTextureFormat::Etc2Rgba8)
                } else if bptc {
                    Some(CompressedTextureFormat::Bc7Rgba)
                } else {
                    None
                }
            }
            _ => None,
        }
    }

    /// Transcode all mip levels of a Basis Universal texture (`BasisUastc`, `BasisEtc1s`, or
    /// `BasisEtc1sRgba`) into a directly uploadable hardware block format (`Bc7Rgba`, `Bc3Rgba`,
    /// `Bc1Rgba`, `Etc2Rgb8`, or `Etc2Rgba8`).
    #[must_use]
    #[cfg(feature = "ktx2-transcode")]
    pub fn transcode_basis(&self, target: CompressedTextureFormat) -> Option<Self> {
        if !self.format.is_basis_universal() {
            return None;
        }
        let mut out_levels = Vec::with_capacity(self.levels.len());
        for lvl in &self.levels {
            let bytes = match (self.format, target) {
                (CompressedTextureFormat::BasisUastc, CompressedTextureFormat::Bc7Rgba) => {
                    uastc::transcode_uastc_to_bc7(&lvl.bytes, lvl.width, lvl.height)
                }
                (CompressedTextureFormat::BasisUastc, CompressedTextureFormat::Etc2Rgb8) => {
                    uastc::transcode_uastc_to_etc2(
                        &lvl.bytes, lvl.width, lvl.height, self.srgb, false,
                    )
                }
                (CompressedTextureFormat::BasisUastc, CompressedTextureFormat::Etc2Rgba8) => {
                    uastc::transcode_uastc_to_etc2(
                        &lvl.bytes, lvl.width, lvl.height, self.srgb, true,
                    )
                }
                (CompressedTextureFormat::BasisUastc, CompressedTextureFormat::Bc1Rgba) => {
                    uastc::transcode_uastc_to_bc1_or_bc3(
                        &lvl.bytes, lvl.width, lvl.height, self.srgb, false,
                    )
                }
                (CompressedTextureFormat::BasisUastc, CompressedTextureFormat::Bc3Rgba) => {
                    uastc::transcode_uastc_to_bc1_or_bc3(
                        &lvl.bytes, lvl.width, lvl.height, self.srgb, true,
                    )
                }
                (
                    CompressedTextureFormat::BasisEtc1s | CompressedTextureFormat::BasisEtc1sRgba,
                    CompressedTextureFormat::Etc2Rgb8,
                ) => etc1s::transcode_etc1s_to_etc2(&lvl.bytes, lvl.width, lvl.height, false),
                (
                    CompressedTextureFormat::BasisEtc1s | CompressedTextureFormat::BasisEtc1sRgba,
                    CompressedTextureFormat::Etc2Rgba8,
                ) => etc1s::transcode_etc1s_to_etc2(
                    &lvl.bytes,
                    lvl.width,
                    lvl.height,
                    self.format == CompressedTextureFormat::BasisEtc1sRgba,
                ),
                (
                    CompressedTextureFormat::BasisEtc1s | CompressedTextureFormat::BasisEtc1sRgba,
                    CompressedTextureFormat::Bc1Rgba,
                ) => etc1s::transcode_etc1s_to_bc1_or_bc3(
                    &lvl.bytes,
                    lvl.width,
                    lvl.height,
                    self.format == CompressedTextureFormat::BasisEtc1sRgba,
                    false,
                ),
                (
                    CompressedTextureFormat::BasisEtc1s | CompressedTextureFormat::BasisEtc1sRgba,
                    CompressedTextureFormat::Bc3Rgba,
                ) => etc1s::transcode_etc1s_to_bc1_or_bc3(
                    &lvl.bytes,
                    lvl.width,
                    lvl.height,
                    self.format == CompressedTextureFormat::BasisEtc1sRgba,
                    true,
                ),
                (
                    CompressedTextureFormat::BasisEtc1s | CompressedTextureFormat::BasisEtc1sRgba,
                    CompressedTextureFormat::Bc7Rgba,
                ) => etc1s::transcode_etc1s_to_bc7(
                    &lvl.bytes,
                    lvl.width,
                    lvl.height,
                    self.format == CompressedTextureFormat::BasisEtc1sRgba,
                ),
                _ => return None,
            };
            out_levels.push(CompressedMipLevel {
                width: lvl.width,
                height: lvl.height,
                bytes,
            });
        }
        Some(Self {
            width: self.width,
            height: self.height,
            format: target,
            srgb: self.srgb,
            has_alpha: self.has_alpha,
            levels: out_levels,
        })
    }

    #[must_use]
    #[cfg(not(feature = "ktx2-transcode"))]
    pub fn transcode_basis(&self, _target: CompressedTextureFormat) -> Option<Self> {
        None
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
            #[cfg(feature = "ktx2-transcode")]
            CompressedTextureFormat::Bc1Rgba => decode_bc1_rgba8(&lvl.bytes, w, h),
            #[cfg(feature = "ktx2-transcode")]
            CompressedTextureFormat::Bc3Rgba => decode_bc3_rgba8(&lvl.bytes, w, h),
            #[cfg(feature = "ktx2-transcode")]
            CompressedTextureFormat::Bc7Rgba => uastc::decode_bc7_rgba8(&lvl.bytes, w, h),
            #[cfg(feature = "ktx2-transcode")]
            CompressedTextureFormat::Etc2Rgb8 => decode_etc2_rgba8(&lvl.bytes, w, h, false),
            #[cfg(feature = "ktx2-transcode")]
            CompressedTextureFormat::Etc2Rgba8 => decode_etc2_rgba8(&lvl.bytes, w, h, true),
            #[cfg(feature = "ktx2-transcode")]
            CompressedTextureFormat::Astc4x4Rgba => decode_astc4x4_rgba8(&lvl.bytes, w, h),
            #[cfg(feature = "ktx2-transcode")]
            CompressedTextureFormat::BasisUastc => {
                uastc::decode_uastc_rgba8(&lvl.bytes, w, h, self.srgb)
            }
            #[cfg(feature = "ktx2-transcode")]
            CompressedTextureFormat::BasisEtc1s => {
                etc1s::decode_etc1s_rgba8(&lvl.bytes, w, h, false)
            }
            #[cfg(feature = "ktx2-transcode")]
            CompressedTextureFormat::BasisEtc1sRgba => {
                etc1s::decode_etc1s_rgba8(&lvl.bytes, w, h, true)
            }
            #[cfg(not(feature = "ktx2-transcode"))]
            _ => vec![255_u8; w * h * 4],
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

#[cfg(any(feature = "glb-parse", feature = "ktx2-transcode", feature = "extras"))]
fn read_u32(bytes: &[u8], off: usize) -> Result<u32> {
    let slice = bytes
        .get(off..off + 4)
        .context("unexpected EOF in KTX2 header")?;
    Ok(u32::from_le_bytes(slice.try_into()?))
}

#[cfg(any(feature = "glb-parse", feature = "ktx2-transcode", feature = "extras"))]
fn read_u64(bytes: &[u8], off: usize) -> Result<u64> {
    let slice = bytes
        .get(off..off + 8)
        .context("unexpected EOF in KTX2 level index")?;
    Ok(u64::from_le_bytes(slice.try_into()?))
}

/// Parse a Khronos **KTX2** binary buffer into a GPU-ready [`Ktx2Decoded`] texture AND eagerly
/// decode level 0 to `fallback_rgba`.
///
/// Supports direct GPU block formats (`BC1`, `BC3`, `BC7`, `ETC2`, `ASTC 4x4`), uncompressed
/// (`RGBA8`, `RGBA16F`), and full Basis Universal (`Zstd UASTC 4x4` and `BasisLZ ETC1S`).
///
/// # Errors
/// Rejects invalid magic, unsupported Vulkan formats, truncated level ranges, or corrupt streams.
#[cfg(any(feature = "glb-parse", feature = "ktx2-transcode", feature = "extras"))]
pub fn decode_ktx2(bytes: &[u8]) -> Result<Ktx2Decoded> {
    let mut dec = decode_ktx2_lazy(bytes)?;
    dec.fallback_rgba = dec.texture.decode_level0_rgba8();
    Ok(dec)
}

/// Parse a Khronos **KTX2** binary buffer without eagerly allocating an uncompressed level-0
/// RGBA8 fallback (saves 4x-8x CPU RAM on GPU-compressed uploads; renderers fall back lazily
/// via [`CompressedTexture::decode_level0_rgba8`] only when hardware block compression is absent).
///
/// # Errors
/// Rejects invalid magic, unsupported Vulkan formats, truncated level ranges, or corrupt streams.
#[cfg(any(feature = "glb-parse", feature = "ktx2-transcode", feature = "extras"))]
#[allow(clippy::too_many_lines)]
pub fn decode_ktx2_lazy(bytes: &[u8]) -> Result<Ktx2Decoded> {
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
    let sgd_offset =
        usize::try_from(read_u64(bytes, 64)?).context("KTX2 sgdByteOffset overflow")?;
    let sgd_length =
        usize::try_from(read_u64(bytes, 72)?).context("KTX2 sgdByteLength overflow")?;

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

    #[allow(unused_mut)]
    let (mut format, srgb, mut has_alpha) =
        resolve_ktx2_format(vk_format, bytes, dfd_offset, dfd_length)?;

    let mut level_ranges = Vec::with_capacity(level_count as usize);
    let mut level_uncomp = Vec::with_capacity(level_count as usize);
    for lvl in 0..level_count {
        let entry_off = 80 + (lvl as usize) * 24;
        let byte_offset = usize::try_from(read_u64(bytes, entry_off)?)
            .context("KTX2 level byteOffset overflow")?;
        let byte_length = usize::try_from(read_u64(bytes, entry_off + 8)?)
            .context("KTX2 level byteLength overflow")?;
        let uncompressed_length = usize::try_from(read_u64(bytes, entry_off + 16)?)
            .context("KTX2 level uncompressedByteLength overflow")?;
        level_ranges.push((byte_offset, byte_length));
        level_uncomp.push(uncompressed_length);
    }

    #[cfg(not(feature = "ktx2-transcode"))]
    let _ = (sgd_offset, sgd_length);
    let levels = if supercompression == Ktx2Supercompression::BasisLz {
        #[cfg(feature = "ktx2-transcode")]
        {
            let (decoded_levels, slice_alpha) = etc1s::decode_basislz_ktx2(
                bytes,
                width,
                height,
                level_count,
                sgd_offset,
                sgd_length,
                &level_ranges,
            )?;
            has_alpha = slice_alpha;
            format = if slice_alpha {
                CompressedTextureFormat::BasisEtc1sRgba
            } else {
                CompressedTextureFormat::BasisEtc1s
            };
            decoded_levels
        }
        #[cfg(not(feature = "ktx2-transcode"))]
        {
            bail!(
                "BasisLZ KTX2 requires worker pretranscoding (pkg-ktx2 transcodeKtx2 -> uploadPretranscodedKtx2 / addGlbWithMedia)"
            );
        }
    } else {
        let mut out_levels = Vec::with_capacity(level_count as usize);
        for lvl in 0..level_count {
            let idx = lvl as usize;
            let (byte_offset, byte_length) = level_ranges[idx];
            let uncompressed_length = level_uncomp[idx];
            let raw_slice = bytes
                .get(byte_offset..)
                .and_then(|s| s.get(..byte_length))
                .context("KTX2 level range outside buffer")?;

            let lw = (width >> lvl).max(1);
            let lh = (height >> lvl).max(1);
            let decoded_bytes = match supercompression {
                Ktx2Supercompression::None => raw_slice.to_vec(),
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
                Ktx2Supercompression::Zstd => {
                    #[cfg(feature = "ktx2-transcode")]
                    {
                        let out = zstd::decompress(raw_slice, uncompressed_length)?;
                        if uncompressed_length > 0 {
                            ensure!(
                                out.len() == uncompressed_length,
                                "KTX2 zstd level {lvl} length mismatch ({} != {uncompressed_length})",
                                out.len()
                            );
                        }
                        out
                    }
                    #[cfg(not(feature = "ktx2-transcode"))]
                    {
                        let _ = uncompressed_length;
                        bail!(
                            "Zstd KTX2 requires worker pretranscoding (pkg-ktx2 transcodeKtx2 -> uploadPretranscodedKtx2 / addGlbWithMedia)"
                        );
                    }
                }
                Ktx2Supercompression::BasisLz => unreachable!(),
            };
            out_levels.push(CompressedMipLevel {
                width: lw,
                height: lh,
                bytes: decoded_bytes,
            });
        }
        out_levels
    };

    let texture = CompressedTexture {
        width,
        height,
        format,
        srgb,
        has_alpha,
        levels,
    };
    texture.validate()?;
    Ok(Ktx2Decoded {
        texture,
        vk_format,
        supercompression,
        fallback_rgba: Vec::new(),
    })
}

#[cfg(any(feature = "glb-parse", feature = "ktx2-transcode", feature = "extras"))]
fn resolve_ktx2_format(
    vk_format: u32,
    bytes: &[u8],
    dfd_offset: usize,
    dfd_length: usize,
) -> Result<(CompressedTextureFormat, bool, bool)> {
    match vk_format {
        // VK_FORMAT_R8G8B8A8_UNORM / SRGB
        37 => Ok((CompressedTextureFormat::Rgba8Unorm, false, true)),
        43 => Ok((CompressedTextureFormat::Rgba8Unorm, true, true)),
        // VK_FORMAT_R16G16B16A16_SFLOAT
        97 => Ok((CompressedTextureFormat::Rgba16Float, false, true)),
        // VK_FORMAT_BC1_RGB/RGBA_UNORM / SRGB
        131 => Ok((CompressedTextureFormat::Bc1Rgba, false, false)),
        132 => Ok((CompressedTextureFormat::Bc1Rgba, true, false)),
        133 => Ok((CompressedTextureFormat::Bc1Rgba, false, true)),
        134 => Ok((CompressedTextureFormat::Bc1Rgba, true, true)),
        // VK_FORMAT_BC3_UNORM / SRGB
        137 => Ok((CompressedTextureFormat::Bc3Rgba, false, true)),
        138 => Ok((CompressedTextureFormat::Bc3Rgba, true, true)),
        // VK_FORMAT_BC7_UNORM / SRGB
        145 => Ok((CompressedTextureFormat::Bc7Rgba, false, true)),
        146 => Ok((CompressedTextureFormat::Bc7Rgba, true, true)),
        // VK_FORMAT_ETC2_R8G8B8_UNORM / SRGB
        147 => Ok((CompressedTextureFormat::Etc2Rgb8, false, false)),
        148 => Ok((CompressedTextureFormat::Etc2Rgb8, true, false)),
        // VK_FORMAT_ETC2_R8G8B8A8_UNORM / SRGB
        151 => Ok((CompressedTextureFormat::Etc2Rgba8, false, true)),
        152 => Ok((CompressedTextureFormat::Etc2Rgba8, true, true)),
        // VK_FORMAT_ASTC_4x4_UNORM / SRGB
        157 => Ok((CompressedTextureFormat::Astc4x4Rgba, false, true)),
        158 => Ok((CompressedTextureFormat::Astc4x4Rgba, true, true)),
        // VK_FORMAT_UNDEFINED -> read Khronos Data Format Descriptor (DFD)
        0 => {
            ensure!(
                dfd_length >= 28 && dfd_offset + dfd_length <= bytes.len(),
                "missing or truncated KTX2 DFD for vkFormat=0"
            );
            let word1 = read_u32(bytes, dfd_offset + 8)?;
            let desc_block_size = ((word1 >> 16) & 0xFFFF) as usize;
            let num_samples = desc_block_size.saturating_sub(24) / 16;
            let word2 = read_u32(bytes, dfd_offset + 12)?;
            let color_model = (word2 & 0xFF) as u8;
            let transfer = ((word2 >> 16) & 0xFF) as u8;
            let srgb = transfer == 2;
            let sample0_chan = if num_samples >= 1 && dfd_offset + 28 + 4 <= bytes.len() {
                ((read_u32(bytes, dfd_offset + 28)? >> 24) & 0x0F) as u8
            } else {
                0
            };
            match color_model {
                166 => {
                    // KHR_DF_CHANNEL_UASTC_RGBA (3) or RRRG (5) carries alpha/G in channel A.
                    let has_alpha = sample0_chan == 3 || sample0_chan == 5;
                    Ok((CompressedTextureFormat::BasisUastc, srgb, has_alpha))
                }
                163 => {
                    let has_alpha = num_samples >= 2;
                    let fmt = if has_alpha {
                        CompressedTextureFormat::BasisEtc1sRgba
                    } else {
                        CompressedTextureFormat::BasisEtc1s
                    };
                    Ok((fmt, srgb, has_alpha))
                }
                other => bail!("unsupported KTX2 DFD colorModel {other}"),
            }
        }
        other => bail!("unsupported KTX2 vkFormat {other}"),
    }
}

/// Build a minimal uncompressed or block-compressed KTX2 binary file (used for unit tests
/// and procedural asset generation).
#[cfg(any(feature = "glb-parse", feature = "ktx2-transcode", feature = "extras"))]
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

/// Binary magic header for stateless Worker-pretranscoded KTX2 buffers (`KTXP`).
pub const KTXP_MAGIC: [u8; 4] = *b"KTXP";

#[cfg(feature = "ktx2-transcode")]
const fn format_to_ktxp_id(fmt: CompressedTextureFormat) -> Option<u8> {
    match fmt {
        CompressedTextureFormat::Rgba8Unorm => Some(0),
        CompressedTextureFormat::Rgba16Float => Some(1),
        CompressedTextureFormat::Bc1Rgba => Some(2),
        CompressedTextureFormat::Bc3Rgba => Some(3),
        CompressedTextureFormat::Bc7Rgba => Some(4),
        CompressedTextureFormat::Etc2Rgb8 => Some(5),
        CompressedTextureFormat::Etc2Rgba8 => Some(6),
        CompressedTextureFormat::Astc4x4Rgba => Some(7),
        CompressedTextureFormat::BasisUastc
        | CompressedTextureFormat::BasisEtc1s
        | CompressedTextureFormat::BasisEtc1sRgba => None,
    }
}

const fn ktxp_id_to_format(id: u8) -> Option<CompressedTextureFormat> {
    match id {
        0 => Some(CompressedTextureFormat::Rgba8Unorm),
        1 => Some(CompressedTextureFormat::Rgba16Float),
        2 => Some(CompressedTextureFormat::Bc1Rgba),
        3 => Some(CompressedTextureFormat::Bc3Rgba),
        4 => Some(CompressedTextureFormat::Bc7Rgba),
        5 => Some(CompressedTextureFormat::Etc2Rgb8),
        6 => Some(CompressedTextureFormat::Etc2Rgba8),
        7 => Some(CompressedTextureFormat::Astc4x4Rgba),
        _ => None,
    }
}

/// Stateless, Web-Worker-safe KTX2 + Basis Universal (`Zstd UASTC` / `BasisLZ ETC1S`) transcoder.
///
/// Parses `bytes`, transcodes Basis Universal payloads off the main thread to `target`
/// (`"auto"`, `"bc7"`, `"etc2"`, `"s3tc"`, `"bc1"`, `"bc3"`, `"rgba8"`, or `"caps:<bitmask>"`
/// where `bit0=bptc`, `bit1=s3tc`, `bit2=s3tc_srgb`, `bit3=etc`), and serializes a zero-copy
/// transferable `KTXP` buffer ready for `Viewer::uploadPretranscodedKtx2`.
///
/// # Errors
/// Rejects malformed KTX2 containers or unknown target format strings.
#[cfg(feature = "ktx2-transcode")]
pub fn transcode_ktx2_packed(bytes: &[u8], target: &str) -> Result<Vec<u8>> {
    let ct = decode_ktx2_lazy(bytes)?.texture;
    let t = target.trim().to_ascii_lowercase();
    let final_ct = if ct.format.is_basis_universal() {
        let chosen = if let Some(rest) = t.strip_prefix("caps:") {
            let mask: u32 = rest
                .parse()
                .map_err(|_| anyhow::anyhow!("invalid caps bitmask '{rest}'"))?;
            ct.choose_basis_target(
                ct.srgb,
                (mask & 1) != 0,
                (mask & 2) != 0,
                (mask & 4) != 0,
                (mask & 8) != 0,
            )
        } else {
            match t.as_str() {
                "auto" | "bc7" => ct.choose_basis_target(ct.srgb, true, true, true, false),
                "bc7_strict" => Some(CompressedTextureFormat::Bc7Rgba),
                "s3tc" => ct.choose_basis_target(ct.srgb, false, true, true, false),
                "bc1" => Some(CompressedTextureFormat::Bc1Rgba),
                "bc3" => Some(CompressedTextureFormat::Bc3Rgba),
                "etc2" => Some(if ct.has_alpha {
                    CompressedTextureFormat::Etc2Rgba8
                } else {
                    CompressedTextureFormat::Etc2Rgb8
                }),
                "rgba8" | "rgba" => None,
                other => bail!("unsupported transcode_ktx2 target '{other}'"),
            }
        };
        if let Some(gpu_fmt) = chosen
            && let Some(transcoded) = ct.transcode_basis(gpu_fmt)
        {
            transcoded
        } else {
            let rgba = ct.decode_level0_rgba8();
            CompressedTexture {
                width: ct.width,
                height: ct.height,
                format: CompressedTextureFormat::Rgba8Unorm,
                srgb: ct.srgb,
                has_alpha: ct.has_alpha,
                levels: vec![CompressedMipLevel {
                    width: ct.width,
                    height: ct.height,
                    bytes: rgba,
                }],
            }
        }
    } else {
        ct
    };
    let fmt_id = format_to_ktxp_id(final_ct.format)
        .ok_or_else(|| anyhow::anyhow!("pretranscoded texture still in Basis intermediate form"))?;
    let level_count =
        u16::try_from(final_ct.levels.len()).map_err(|_| anyhow::anyhow!("too many mip levels"))?;
    let total_payload: usize = final_ct.levels.iter().map(|l| 12 + l.bytes.len()).sum();
    let mut out = Vec::with_capacity(16 + total_payload);
    out.extend_from_slice(&KTXP_MAGIC);
    out.extend_from_slice(&final_ct.width.to_le_bytes());
    out.extend_from_slice(&final_ct.height.to_le_bytes());
    out.push(fmt_id);
    out.push(u8::from(final_ct.srgb) | (u8::from(final_ct.has_alpha) << 1));
    out.extend_from_slice(&level_count.to_le_bytes());
    for lvl in &final_ct.levels {
        let len = u32::try_from(lvl.bytes.len())
            .map_err(|_| anyhow::anyhow!("mip level exceeds u32 length"))?;
        out.extend_from_slice(&lvl.width.to_le_bytes());
        out.extend_from_slice(&lvl.height.to_le_bytes());
        out.extend_from_slice(&len.to_le_bytes());
        out.extend_from_slice(&lvl.bytes);
    }
    Ok(out)
}

/// Unpack a Worker-pretranscoded `KTXP` buffer produced by [`transcode_ktx2_packed`].
///
/// # Errors
/// Rejects invalid magic headers, unknown format IDs, truncated buffers, or invalid mip dimensions.
pub fn unpack_pretranscoded_ktx2(packed: &[u8]) -> Result<CompressedTexture> {
    ensure!(
        packed.len() >= 16 && packed[..4] == KTXP_MAGIC,
        "invalid KTXP pretranscoded header"
    );
    let width = u32::from_le_bytes([packed[4], packed[5], packed[6], packed[7]]);
    let height = u32::from_le_bytes([packed[8], packed[9], packed[10], packed[11]]);
    let format =
        ktxp_id_to_format(packed[12]).ok_or_else(|| anyhow::anyhow!("unknown KTXP format id"))?;
    let flags = packed[13];
    let srgb = (flags & 1) != 0;
    let has_alpha = (flags & 2) != 0;
    let level_count = usize::from(u16::from_le_bytes([packed[14], packed[15]]));
    ensure!((1..=16).contains(&level_count), "invalid KTXP level count");
    let mut pos = 16usize;
    let mut levels = Vec::with_capacity(level_count);
    for _ in 0..level_count {
        ensure!(pos + 12 <= packed.len(), "truncated KTXP mip header");
        let w = u32::from_le_bytes([
            packed[pos],
            packed[pos + 1],
            packed[pos + 2],
            packed[pos + 3],
        ]);
        let h = u32::from_le_bytes([
            packed[pos + 4],
            packed[pos + 5],
            packed[pos + 6],
            packed[pos + 7],
        ]);
        let len = u32::from_le_bytes([
            packed[pos + 8],
            packed[pos + 9],
            packed[pos + 10],
            packed[pos + 11],
        ]) as usize;
        pos += 12;
        ensure!(pos + len <= packed.len(), "truncated KTXP mip payload");
        levels.push(CompressedMipLevel {
            width: w,
            height: h,
            bytes: packed[pos..pos + len].to_vec(),
        });
        pos += len;
    }
    let ct = CompressedTexture {
        width,
        height,
        format,
        srgb,
        has_alpha,
        levels,
    };
    ct.validate()?;
    Ok(ct)
}

// ---------------------------------------------------------------------------
// Minimal RFC 1950/1951 Zlib / Deflate Inflater (zero external crates)
// ---------------------------------------------------------------------------

#[cfg(any(feature = "glb-parse", feature = "ktx2-transcode", feature = "extras"))]
struct BitReader<'a> {
    data: &'a [u8],
    pos: usize,
    bit_buf: u64,
    bit_cnt: u32,
}

#[cfg(any(feature = "glb-parse", feature = "ktx2-transcode", feature = "extras"))]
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

#[cfg(any(feature = "glb-parse", feature = "ktx2-transcode", feature = "extras"))]
struct Huff {
    counts: [u16; 16],
    syms: Vec<u16>,
}

#[cfg(any(feature = "glb-parse", feature = "ktx2-transcode", feature = "extras"))]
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

#[cfg(any(feature = "glb-parse", feature = "ktx2-transcode", feature = "extras"))]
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

#[cfg(any(feature = "glb-parse", feature = "ktx2-transcode", feature = "extras"))]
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
// Software Fallback Decoders (BC1, BC3, ETC2, ASTC 4x4, RGBA16F)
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

#[cfg(feature = "ktx2-transcode")]
mod sw_blocks {
    use super::{EAC_ALPHA_MOD, etc1s, scatter_4x4};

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

    pub(super) fn decode_bc1_rgba8(bytes: &[u8], w: usize, h: usize) -> Vec<u8> {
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

    pub(super) fn decode_bc3_rgba8(bytes: &[u8], w: usize, h: usize) -> Vec<u8> {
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

    fn decode_eac_alpha_block(blk: [u8; 8]) -> [u8; 16] {
        let word = u64::from_be_bytes(blk);
        let base = i32::from(blk[0]);
        let mult = i32::from((blk[1] >> 4) & 15);
        let tbl = usize::from(blk[1] & 15);
        let mut out = [255_u8; 16];
        for x in 0..4_usize {
            for y in 0..4_usize {
                #[allow(clippy::cast_possible_truncation)]
                let etc_idx = (x * 4 + y) as u32;
                let idx = ((word >> (45 - etc_idx * 3)) & 7) as usize;
                let m = EAC_ALPHA_MOD[tbl][idx];
                #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
                {
                    out[y * 4 + x] = (base + m * mult).clamp(0, 255) as u8;
                }
            }
        }
        out
    }

    pub(super) fn decode_etc2_rgba8(
        bytes: &[u8],
        width: usize,
        height: usize,
        has_alpha: bool,
    ) -> Vec<u8> {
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
                let rgb_blk: [u8; 8] = bytes[rgb_off..rgb_off + 8].try_into().unwrap_or([0; 8]);
                let rgb = etc1s::decode_etc1_block_rgb(rgb_blk);
                let alphas = if has_alpha {
                    let a_blk: [u8; 8] = bytes[off..off + 8].try_into().unwrap_or([0; 8]);
                    decode_eac_alpha_block(a_blk)
                } else {
                    [255_u8; 16]
                };
                for i in 0..16 {
                    block[i] = [rgb[i][0], rgb[i][1], rgb[i][2], alphas[i]];
                }
                scatter_4x4(&block, &mut out, width, height, tx * 4, ty * 4);
            }
        }
        out
    }

    pub(super) fn decode_astc4x4_rgba8(bytes: &[u8], width: usize, height: usize) -> Vec<u8> {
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
                if blk[0] == 0xFC && (blk[1] & 0x01) == 0x01 {
                    block.fill([blk[9], blk[11], blk[13], blk[15]]);
                } else {
                    block.fill([blk[8], blk[10], blk[12], 255]);
                }
                scatter_4x4(&block, &mut out, width, height, tx * 4, ty * 4);
            }
        }
        out
    }
} // mod sw_blocks

#[cfg(feature = "ktx2-transcode")]
use sw_blocks::{decode_astc4x4_rgba8, decode_bc1_rgba8, decode_bc3_rgba8, decode_etc2_rgba8};

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ktx2_bc1_and_bc7_mode6_encode_parse_and_software_fallback() {
        let bc1_blk = [0x00, 0xF8, 0x00, 0x00, 0, 0, 0, 0];
        let ktx = encode_ktx2(4, 4, 134, &[&bc1_blk]);
        let decoded = decode_ktx2(&ktx).unwrap();
        assert_eq!(decoded.texture.format, CompressedTextureFormat::Bc1Rgba);
        assert!(decoded.texture.srgb);
        assert_eq!(decoded.texture.byte_len(), 8);
        assert_eq!(&decoded.fallback_rgba[..4], &[255, 0, 0, 255]);

        let mut lo = 1_u64 << 6;
        lo |= u64::from(16_u32 >> 1) << 7;
        lo |= u64::from(16_u32 >> 1) << 14;
        lo |= u64::from(232_u32 >> 1) << 21;
        lo |= u64::from(232_u32 >> 1) << 28;
        lo |= u64::from(72_u32 >> 1) << 35;
        lo |= u64::from(72_u32 >> 1) << 42;
        lo |= u64::from(255_u32 >> 1) << 49;
        lo |= u64::from(255_u32 >> 1) << 56;
        lo |= 1_u64 << 63;
        let hi = 1_u64;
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
        let mut raw = Vec::with_capacity(64);
        for _ in 0..16 {
            raw.extend_from_slice(&[10, 40, 240, 255]);
        }
        let mut z = vec![0x78, 0x01, 0x01];
        let len = 64_u16;
        z.extend_from_slice(&len.to_le_bytes());
        z.extend_from_slice(&(!len).to_le_bytes());
        z.extend_from_slice(&raw);
        z.extend_from_slice(&[0, 0, 0, 0]);
        let mut ktx = encode_ktx2(4, 4, 43, &[&z]);
        ktx[44..48].copy_from_slice(&3_u32.to_le_bytes());
        ktx[96..104].copy_from_slice(&64_u64.to_le_bytes());
        let dec = decode_ktx2(&ktx).unwrap();
        assert_eq!(dec.supercompression, Ktx2Supercompression::Zlib);
        assert_eq!(&dec.fallback_rgba[..4], &[10, 40, 240, 255]);
    }

    #[test]
    fn uastc_mode8_solid_block_decodes_and_transcodes_to_bc7_exact() {
        // UASTC Mode 8 prefix = 0x17 (5 bits), R=180, G=90, B=240, A=200
        let mut lo: u64 = 0x17;
        lo |= u64::from(180_u8) << 5;
        lo |= u64::from(90_u8) << 13;
        lo |= u64::from(240_u8) << 21;
        lo |= u64::from(200_u8) << 29;
        let mut blk = [0_u8; 16];
        blk[..8].copy_from_slice(&lo.to_le_bytes());
        let px = uastc::decode_uastc_block_rgba8(&blk, true);
        assert_eq!(px[0], [180, 90, 240, 200]);
        assert_eq!(px[15], [180, 90, 240, 200]);
        let bc7 = uastc::transcode_uastc_block_to_bc7(&blk);
        let bc7_px = uastc::decode_bc7_block_rgba8(&bc7);
        assert_eq!(bc7_px[0], [180, 90, 240, 200]);
        assert_eq!(bc7_px[15], [180, 90, 240, 200]);
    }
}
