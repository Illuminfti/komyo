//! Pure safe-Rust Khronos **KTX2 `BasisLZ` / ETC1S** decoder (`supercompressionScheme = 1`)
//! and direct GPU transcoders (`ETC2 RGB8/RGBA8`, `BC1`, `BC3`, `BC7`) plus exact RGBA8
//! software decode (`#![forbid(unsafe_code)]`, zero external crates).

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::too_many_lines
)]

use anyhow::{Context, Result, bail, ensure};

use super::CompressedMipLevel;
use super::uastc::{
    BlockWriter, ETC1_MOD, encode_bc1_block, encode_bc4_alpha_block, encode_eac_alpha_block,
    scatter_4x4,
};

const HUFF_CODES_ORDER: [usize; 21] = [
    17, 18, 19, 20, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15, 16,
];
const ENDPOINT_PRED_TOTAL_SYMBOLS: u32 = 257;
const ENDPOINT_PRED_REPEAT_LAST_SYMBOL: u32 = 256;
const ENDPOINT_PRED_MIN_REPEAT_COUNT: u32 = 3;
const SELECTOR_HISTORY_BUF_RLE_COUNT_THRESH: u32 = 3;
const SELECTOR_HISTORY_BUF_RLE_COUNT_TOTAL: u32 = 64;

/// Forward LSB-first bitstream reader used across `BasisLZ` SGD and slice bitstreams.
struct BasisBits<'a> {
    data: &'a [u8],
    pos: usize,
    bit_buf: u64,
    bit_cnt: u32,
}

impl<'a> BasisBits<'a> {
    const fn new(data: &'a [u8]) -> Self {
        Self {
            data,
            pos: 0,
            bit_buf: 0,
            bit_cnt: 0,
        }
    }

    #[inline]
    fn fill(&mut self, need: u32) {
        while self.bit_cnt < need && self.pos < self.data.len() {
            self.bit_buf |= u64::from(self.data[self.pos]) << self.bit_cnt;
            self.bit_cnt += 8;
            self.pos += 1;
        }
    }

    #[inline]
    fn read_bits(&mut self, n: u32) -> u32 {
        if n == 0 {
            return 0;
        }
        self.fill(n);
        // BasisLZ bitstreams may be zero-padded at end of slice.
        let mask = (1_u64 << n) - 1;
        let val = (self.bit_buf & mask) as u32;
        if self.bit_cnt >= n {
            self.bit_buf >>= n;
            self.bit_cnt -= n;
        } else {
            self.bit_buf = 0;
            self.bit_cnt = 0;
        }
        val
    }

    fn decode_vlc4(&mut self) -> u32 {
        let mut v = 0_u32;
        let mut ofs = 0_u32;
        loop {
            let s = self.read_bits(5);
            v |= (s & 0x0F) << ofs;
            ofs += 4;
            if (s & 0x10) == 0 || ofs >= 32 {
                break;
            }
        }
        v
    }

    fn decode_vlc7(&mut self) -> u32 {
        let mut v = 0_u32;
        let mut ofs = 0_u32;
        loop {
            let s = self.read_bits(8);
            v |= (s & 0x7F) << ofs;
            ofs += 7;
            if (s & 0x80) == 0 || ofs >= 32 {
                break;
            }
        }
        v
    }
}

/// Fast canonical Huffman decoder supporting up to 16-bit codes (`BasisLZ` spec §1).
/// Uses a 10-bit direct LUT for codes <= 10 bits and canonical fallback for 11..=16 bits.
struct BasisHuff {
    lut_sym: [u16; 1024],
    lut_len: [u8; 1024],
    counts: [u16; 17],
    syms: Vec<u16>,
    single_sym: Option<u16>,
}

impl BasisHuff {
    fn from_lengths(lengths: &[u8]) -> Result<Self> {
        let mut counts = [0_u16; 17];
        let mut non_zero = 0usize;
        let mut last_sym = 0_u16;
        for (sym, &l) in lengths.iter().enumerate() {
            if l > 0 {
                ensure!(l <= 16, "BasisLZ Huffman code length > 16");
                counts[usize::from(l)] = counts[usize::from(l)]
                    .checked_add(1)
                    .context("BasisLZ Huffman count overflow")?;
                non_zero += 1;
                last_sym = sym as u16;
            }
        }
        if non_zero == 0 {
            return Ok(Self {
                lut_sym: [0; 1024],
                lut_len: [0; 1024],
                counts,
                syms: Vec::new(),
                single_sym: Some(0),
            });
        }

        let mut offsets = [0_u16; 17];
        let mut first_code = [0_u32; 17];
        let mut total = 0_u16;
        let mut code = 0_u32;
        for bits in 1..=16 {
            offsets[bits] = total;
            total = total.saturating_add(counts[bits]);
            code = (code + u32::from(counts[bits - 1])) << 1;
            first_code[bits] = code;
        }
        let mut syms = vec![0_u16; usize::from(total)];
        let mut next_code = first_code;
        let mut lut_sym = [0_u16; 1024];
        let mut lut_len = [0_u8; 1024];

        for (sym, &l) in lengths.iter().enumerate() {
            if l == 0 {
                continue;
            }
            let b = usize::from(l);
            let idx = usize::from(offsets[b]);
            syms[idx] = sym as u16;
            offsets[b] += 1;

            let c = next_code[b];
            next_code[b] += 1;
            if b <= 10 {
                let rev = (c.reverse_bits() >> (32 - b)) as usize;
                let step = 1usize << b;
                let mut fill = rev;
                while fill < 1024 {
                    lut_sym[fill] = sym as u16;
                    lut_len[fill] = l;
                    fill += step;
                }
            }
        }

        Ok(Self {
            lut_sym,
            lut_len,
            counts,
            syms,
            single_sym: (non_zero == 1 && counts[1] == 0).then_some(last_sym),
        })
    }

    fn read(br: &mut BasisBits<'_>) -> Result<Self> {
        let total_used_syms = br.read_bits(14) as usize;
        ensure!(
            total_used_syms <= 16383,
            "BasisLZ Huffman total_used_syms out of range"
        );
        if total_used_syms == 0 {
            return Self::from_lengths(&[]);
        }
        let num_codelength_codes = br.read_bits(5) as usize;
        ensure!(
            (1..=21).contains(&num_codelength_codes),
            "BasisLZ Huffman invalid num_codelength_codes {num_codelength_codes}"
        );
        let mut cl_sizes = [0_u8; 21];
        for i in 0..num_codelength_codes {
            cl_sizes[HUFF_CODES_ORDER[i]] = br.read_bits(3) as u8;
        }
        let cl_huff = Self::from_lengths(&cl_sizes)?;
        let mut code_lens = Vec::with_capacity(total_used_syms);
        while code_lens.len() < total_used_syms {
            let sym = cl_huff.decode(br)?;
            match sym {
                0..=16 => code_lens.push(sym as u8),
                17 => {
                    let rep = br.read_bits(3) as usize + 3;
                    code_lens.resize(code_lens.len() + rep, 0);
                }
                18 => {
                    let rep = br.read_bits(7) as usize + 11;
                    code_lens.resize(code_lens.len() + rep, 0);
                }
                19 => {
                    let prev = *code_lens
                        .last()
                        .filter(|&&v| v > 0)
                        .context("BasisLZ invalid repeat code 19")?;
                    let rep = br.read_bits(2) as usize + 3;
                    code_lens.resize(code_lens.len() + rep, prev);
                }
                20 => {
                    let prev = *code_lens
                        .last()
                        .filter(|&&v| v > 0)
                        .context("BasisLZ invalid repeat code 20")?;
                    let rep = br.read_bits(7) as usize + 7;
                    code_lens.resize(code_lens.len() + rep, prev);
                }
                _ => bail!("BasisLZ invalid codelength symbol {sym}"),
            }
            ensure!(
                code_lens.len() <= total_used_syms,
                "BasisLZ Huffman codelength overrun"
            );
        }
        Self::from_lengths(&code_lens)
    }

    #[inline]
    fn decode(&self, br: &mut BasisBits<'_>) -> Result<u16> {
        if let Some(s) = self.single_sym {
            return Ok(s);
        }
        br.fill(16);
        let peek10 = (br.bit_buf & 0x3FF) as usize;
        let len = self.lut_len[peek10];
        if len > 0 {
            let l = u32::from(len);
            if br.bit_cnt >= l {
                br.bit_buf >>= l;
                br.bit_cnt -= l;
            } else {
                br.bit_buf = 0;
                br.bit_cnt = 0;
            }
            return Ok(self.lut_sym[peek10]);
        }

        // Canonical decode for 11..=16-bit codes (bits arrive LSB-first = reversed canonical MSB-first).
        let mut code = 0_i32;
        let mut first = 0_i32;
        let mut index = 0_usize;
        for bits in 1..=16 {
            let b = br.read_bits(1) as i32;
            code |= b;
            let count = i32::from(self.counts[bits]);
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
        bail!("invalid BasisLZ Huffman code")
    }
}

#[derive(Clone, Copy)]
struct Etc1sEndpoint {
    r5: u8,
    g5: u8,
    b5: u8,
    inten: u8,
}

/// Approximate Move-to-Front selector history buffer (`BasisLZ` spec §5.1).
struct ApproxMtf {
    values: Vec<u16>,
    rover: usize,
}

impl ApproxMtf {
    fn new(n: usize) -> Self {
        Self {
            values: vec![0; n],
            rover: n / 2,
        }
    }

    fn add(&mut self, val: u16) {
        if self.values.is_empty() {
            return;
        }
        self.values[self.rover] = val;
        self.rover += 1;
        if self.rover == self.values.len() {
            self.rover = self.values.len() / 2;
        }
    }

    fn use_idx(&mut self, idx: usize) {
        if idx > 0 {
            let half = idx / 2;
            self.values.swap(half, idx);
        }
    }
}

struct ImageDesc {
    rgb_offset: usize,
    rgb_len: usize,
    alpha_offset: usize,
    alpha_len: usize,
}

fn read_u16_le(b: &[u8], off: usize) -> Result<u16> {
    let s = b.get(off..off + 2).context("BasisLZ SGD truncated u16")?;
    Ok(u16::from_le_bytes([s[0], s[1]]))
}

fn read_u32_le(b: &[u8], off: usize) -> Result<u32> {
    let s = b.get(off..off + 4).context("BasisLZ SGD truncated u32")?;
    Ok(u32::from_le_bytes([s[0], s[1], s[2], s[3]]))
}

/// Pack one ETC1S `(endpoint, selector_4x4)` pair into a standard 8-byte ETC1 block.
///
/// `BasisLZ` selector bytes `sel[y]` hold 4x 2-bit selectors for row `y` (LSB = `x=0`).
/// ETC1 stores column-major pixel index bits (`etc_idx = x * 4 + y`) in big-endian bytes 4..8.
#[inline]
fn pack_etc1s_block(ep: Etc1sEndpoint, sel: [u8; 4]) -> [u8; 8] {
    // Selector value -> (ETC1 MSB, ETC1 LSB): 0->(1,1), 1->(1,0), 2->(0,0), 3->(0,1).
    const MSB_MAP: [u32; 4] = [1, 1, 0, 0];
    const LSB_MAP: [u32; 4] = [1, 0, 0, 1];
    let hi: u32 = (u32::from(ep.r5 & 31) << 27)
        | (u32::from(ep.g5 & 31) << 19)
        | (u32::from(ep.b5 & 31) << 11)
        | (u32::from(ep.inten & 7) << 5)
        | (u32::from(ep.inten & 7) << 2)
        | (1 << 1); // diff = 1, flip = 0, dR = dG = dB = 0
    let mut lo = 0_u32;
    for (y, &row) in sel.iter().enumerate() {
        for x in 0..4_usize {
            let s = usize::from((row >> (x * 2)) & 3);
            let etc_idx = (x * 4 + y) as u32;
            lo |= (MSB_MAP[s] << (16 + etc_idx)) | (LSB_MAP[s] << etc_idx);
        }
    }
    ((u64::from(hi) << 32) | u64::from(lo)).to_be_bytes()
}

struct SliceDecoders<'a> {
    endpoints: &'a [Etc1sEndpoint],
    selectors: &'a [[u8; 4]],
    endpoint_pred_model: &'a BasisHuff,
    endpoint_delta_model: &'a BasisHuff,
    selector_model: &'a BasisHuff,
    selector_rle_model: &'a BasisHuff,
    selector_history_buf_size: usize,
}

fn decode_etc1s_slice(
    slice_bytes: &[u8],
    bx: usize,
    by: usize,
    dec: &SliceDecoders<'_>,
) -> Result<Vec<[u8; 8]>> {
    let endpoint_count = dec.endpoints.len();
    let selector_count = dec.selectors.len();
    ensure!(
        endpoint_count > 0 && selector_count > 0,
        "empty BasisLZ codebook"
    );

    let mut br = BasisBits::new(slice_bytes);
    let mut block_ep_preds = [vec![0_u16; bx], vec![0_u16; bx]];
    let mut block_pred_bits = vec![0_u8; bx.div_ceil(2)];
    let mut history = ApproxMtf::new(dec.selector_history_buf_size);

    let rle_sym_idx = selector_count + dec.selector_history_buf_size;
    let mut cur_selector_rle_count = 0_u32;
    let mut cur_pred_bits = 0_u32;
    let mut prev_ep_pred_sym = 0_u32;
    let mut ep_pred_repeat_count = 0_u32;
    let mut prev_ep_idx = 0_usize;

    let mut out = Vec::with_capacity(bx * by);

    for block_y in 0..by {
        let cur_row = block_y & 1;
        for block_x in 0..bx {
            if (block_x & 1) == 0 {
                if (block_y & 1) == 0 {
                    if ep_pred_repeat_count > 0 {
                        ep_pred_repeat_count -= 1;
                        cur_pred_bits = prev_ep_pred_sym;
                    } else {
                        cur_pred_bits = u32::from(dec.endpoint_pred_model.decode(&mut br)?);
                        ensure!(
                            cur_pred_bits < ENDPOINT_PRED_TOTAL_SYMBOLS,
                            "BasisLZ invalid endpoint pred symbol"
                        );
                        if cur_pred_bits == ENDPOINT_PRED_REPEAT_LAST_SYMBOL {
                            ep_pred_repeat_count =
                                br.decode_vlc4() + ENDPOINT_PRED_MIN_REPEAT_COUNT - 1;
                            cur_pred_bits = prev_ep_pred_sym;
                        } else {
                            prev_ep_pred_sym = cur_pred_bits;
                        }
                    }
                    block_pred_bits[block_x >> 1] = (cur_pred_bits >> 4) as u8;
                } else {
                    cur_pred_bits = u32::from(block_pred_bits[block_x >> 1]);
                }
            }

            let pred = cur_pred_bits & 3;
            cur_pred_bits >>= 2;

            let ep_idx = match pred {
                0 => prev_ep_idx,
                1 => {
                    ensure!(block_y > 0, "BasisLZ pred=1 on top row");
                    usize::from(block_ep_preds[cur_row ^ 1][block_x])
                }
                2 => {
                    ensure!(block_x > 0 && block_y > 0, "BasisLZ pred=2 on border");
                    usize::from(block_ep_preds[cur_row ^ 1][block_x - 1])
                }
                _ => {
                    let delta = usize::from(dec.endpoint_delta_model.decode(&mut br)?);
                    let mut idx = delta + prev_ep_idx;
                    if idx >= endpoint_count {
                        idx -= endpoint_count;
                    }
                    ensure!(idx < endpoint_count, "BasisLZ endpoint index out of range");
                    idx
                }
            };
            block_ep_preds[cur_row][block_x] = ep_idx as u16;
            prev_ep_idx = ep_idx;

            let sel_sym = if cur_selector_rle_count > 0 {
                cur_selector_rle_count -= 1;
                selector_count
            } else {
                let s = usize::from(dec.selector_model.decode(&mut br)?);
                if s == rle_sym_idx {
                    let run_sym = u32::from(dec.selector_rle_model.decode(&mut br)?);
                    if run_sym == SELECTOR_HISTORY_BUF_RLE_COUNT_TOTAL - 1 {
                        cur_selector_rle_count =
                            br.decode_vlc7() + SELECTOR_HISTORY_BUF_RLE_COUNT_THRESH;
                    } else {
                        cur_selector_rle_count = run_sym + SELECTOR_HISTORY_BUF_RLE_COUNT_THRESH;
                    }
                    cur_selector_rle_count -= 1;
                    selector_count
                } else {
                    s
                }
            };

            let sel_idx = if sel_sym >= selector_count {
                let hidx = sel_sym - selector_count;
                ensure!(
                    hidx < history.values.len(),
                    "BasisLZ selector history index {hidx} out of bounds"
                );
                let v = usize::from(history.values[hidx]);
                history.use_idx(hidx);
                v
            } else {
                if dec.selector_history_buf_size > 0 {
                    history.add(sel_sym as u16);
                }
                sel_sym
            };
            ensure!(
                sel_idx < selector_count,
                "BasisLZ selector index out of range"
            );

            out.push(pack_etc1s_block(
                dec.endpoints[ep_idx],
                dec.selectors[sel_idx],
            ));
        }
    }

    Ok(out)
}

/// Decode all mip levels of a `supercompressionScheme = 1` (`BasisLZ` / `ETC1S`) KTX2 file.
///
/// Returns `(levels, has_alpha)` where each mip level's `bytes` contains tightly packed
/// 8-byte ETC1S blocks (when `!has_alpha`) or interleaved 16-byte `[rgb_etc1s, alpha_etc1s]`
/// pairs (when `has_alpha`).
///
/// # Errors
/// Rejects truncated SGD, invalid Huffman codebooks, or corrupt slice streams.
pub fn decode_basislz_ktx2(
    file_bytes: &[u8],
    width: u32,
    height: u32,
    level_count: u32,
    sgd_offset: usize,
    sgd_length: usize,
    level_ranges: &[(usize, usize)],
) -> Result<(Vec<CompressedMipLevel>, bool)> {
    ensure!(
        sgd_length >= 20 && sgd_offset.saturating_add(sgd_length) <= file_bytes.len(),
        "BasisLZ SGD range outside KTX2 file"
    );
    let sgd = &file_bytes[sgd_offset..sgd_offset + sgd_length];
    let endpoint_count = usize::from(read_u16_le(sgd, 0)?);
    let selector_count = usize::from(read_u16_le(sgd, 2)?);
    let endpoints_byte_len = read_u32_le(sgd, 4)? as usize;
    let selectors_byte_len = read_u32_le(sgd, 8)? as usize;
    let tables_byte_len = read_u32_le(sgd, 12)? as usize;
    let extended_byte_len = read_u32_le(sgd, 16)? as usize;

    let image_count = level_count as usize;
    let expected_sgd = 20usize
        .saturating_add(20 * image_count)
        .saturating_add(endpoints_byte_len)
        .saturating_add(selectors_byte_len)
        .saturating_add(tables_byte_len)
        .saturating_add(extended_byte_len);
    ensure!(
        expected_sgd <= sgd.len(),
        "BasisLZ SGD truncated ({expected_sgd} > {})",
        sgd.len()
    );

    let mut image_descs = Vec::with_capacity(image_count);
    let mut has_alpha = false;
    for i in 0..image_count {
        let base = 20 + i * 20;
        let flags = read_u32_le(sgd, base)?;
        ensure!(
            (flags & 0x02) == 0,
            "BasisLZ video P-frames are unsupported"
        );
        let rgb_offset = read_u32_le(sgd, base + 4)? as usize;
        let rgb_len = read_u32_le(sgd, base + 8)? as usize;
        let alpha_offset = read_u32_le(sgd, base + 12)? as usize;
        let alpha_len = read_u32_le(sgd, base + 16)? as usize;
        if alpha_len > 0 {
            has_alpha = true;
        }
        image_descs.push(ImageDesc {
            rgb_offset,
            rgb_len,
            alpha_offset,
            alpha_len,
        });
    }

    let ep_off = 20 + 20 * image_count;
    let sel_off = ep_off + endpoints_byte_len;
    let tbl_off = sel_off + selectors_byte_len;
    let ep_data = &sgd[ep_off..sel_off];
    let sel_data = &sgd[sel_off..tbl_off];
    let tbl_data = &sgd[tbl_off..tbl_off + tables_byte_len];

    // 1. Decode Endpoint Codebook.
    let mut ep_br = BasisBits::new(ep_data);
    let color_delta_m0 = BasisHuff::read(&mut ep_br)?;
    let color_delta_m1 = BasisHuff::read(&mut ep_br)?;
    let color_delta_m2 = BasisHuff::read(&mut ep_br)?;
    let inten_delta_m = BasisHuff::read(&mut ep_br)?;
    let is_grayscale = ep_br.read_bits(1) != 0;

    let mut endpoints = Vec::with_capacity(endpoint_count);
    let mut prev_inten = 0_u8;
    let mut prev_r = 16_u8;
    let mut prev_g = 16_u8;
    let mut prev_b = 16_u8;
    let pick_model = |prev: u8| -> &BasisHuff {
        if prev <= 9 {
            &color_delta_m0
        } else if prev <= 21 {
            &color_delta_m1
        } else {
            &color_delta_m2
        }
    };
    for _ in 0..endpoint_count {
        let id = inten_delta_m.decode(&mut ep_br)? as u8;
        let inten = prev_inten.wrapping_add(id) & 7;
        prev_inten = inten;
        if is_grayscale {
            let ld = pick_model(prev_r).decode(&mut ep_br)? as u8;
            let l = prev_r.wrapping_add(ld) & 31;
            prev_r = l;
            prev_g = l;
            prev_b = l;
            endpoints.push(Etc1sEndpoint {
                r5: l,
                g5: l,
                b5: l,
                inten,
            });
        } else {
            let rd = pick_model(prev_r).decode(&mut ep_br)? as u8;
            let gd = pick_model(prev_g).decode(&mut ep_br)? as u8;
            let bd = pick_model(prev_b).decode(&mut ep_br)? as u8;
            prev_r = prev_r.wrapping_add(rd) & 31;
            prev_g = prev_g.wrapping_add(gd) & 31;
            prev_b = prev_b.wrapping_add(bd) & 31;
            endpoints.push(Etc1sEndpoint {
                r5: prev_r,
                g5: prev_g,
                b5: prev_b,
                inten,
            });
        }
    }

    // 2. Decode Selector Codebook.
    let mut sel_br = BasisBits::new(sel_data);
    let zeros = sel_br.read_bits(2);
    ensure!(zeros == 0, "BasisLZ non-zero reserved selector bits");
    let is_uncompressed = sel_br.read_bits(1) != 0;
    let mut selectors = vec![[0_u8; 4]; selector_count];
    if is_uncompressed {
        for sel in &mut selectors {
            for b in sel.iter_mut() {
                *b = sel_br.read_bits(8) as u8;
            }
        }
    } else if selector_count > 0 {
        let delta_sel_m = BasisHuff::read(&mut sel_br)?;
        for b in &mut selectors[0] {
            *b = sel_br.read_bits(8) as u8;
        }
        for i in 1..selector_count {
            let prev = selectors[i - 1];
            for j in 0..4 {
                let d = delta_sel_m.decode(&mut sel_br)? as u8;
                selectors[i][j] = d ^ prev[j];
            }
        }
    }

    // 3. Decode Slice Huffman Tables.
    let mut tbl_br = BasisBits::new(tbl_data);
    let endpoint_pred_model = BasisHuff::read(&mut tbl_br)?;
    let endpoint_delta_model = BasisHuff::read(&mut tbl_br)?;
    let selector_model = BasisHuff::read(&mut tbl_br)?;
    let selector_rle_model = BasisHuff::read(&mut tbl_br)?;
    let selector_history_buf_size = tbl_br.read_bits(13) as usize;

    let decoders = SliceDecoders {
        endpoints: &endpoints,
        selectors: &selectors,
        endpoint_pred_model: &endpoint_pred_model,
        endpoint_delta_model: &endpoint_delta_model,
        selector_model: &selector_model,
        selector_rle_model: &selector_rle_model,
        selector_history_buf_size,
    };

    // 4. Decode all mip levels.
    let mut levels = Vec::with_capacity(image_count);
    for (lvl, (&(lvl_off, lvl_len), desc)) in
        level_ranges.iter().zip(image_descs.iter()).enumerate()
    {
        let lw = (width >> lvl).max(1);
        let lh = (height >> lvl).max(1);
        let bx = lw.div_ceil(4) as usize;
        let by = lh.div_ceil(4) as usize;

        let lvl_slice = file_bytes
            .get(lvl_off..lvl_off + lvl_len)
            .context("BasisLZ level range outside file")?;
        let rgb_slice = lvl_slice
            .get(desc.rgb_offset..desc.rgb_offset + desc.rgb_len)
            .context("BasisLZ RGB slice outside level")?;
        let rgb_blocks = decode_etc1s_slice(rgb_slice, bx, by, &decoders)?;

        let bytes = if has_alpha {
            let alpha_blocks = if desc.alpha_len > 0 {
                let alpha_slice = lvl_slice
                    .get(desc.alpha_offset..desc.alpha_offset + desc.alpha_len)
                    .context("BasisLZ alpha slice outside level")?;
                Some(decode_etc1s_slice(alpha_slice, bx, by, &decoders)?)
            } else {
                None
            };
            let mut packed = Vec::with_capacity(rgb_blocks.len() * 16);
            for (i, rgb) in rgb_blocks.iter().enumerate() {
                packed.extend_from_slice(rgb);
                if let Some(ref ab) = alpha_blocks {
                    packed.extend_from_slice(&ab[i]);
                } else {
                    // Solid 255 alpha ETC1S block (r5=31, g5=31, b5=31, inten=0, sel=+8)
                    packed.extend_from_slice(&[0xF8, 0xF8, 0xF8, 0x02, 0x00, 0x00, 0xFF, 0xFF]);
                }
            }
            packed
        } else {
            let mut packed = Vec::with_capacity(rgb_blocks.len() * 8);
            for rgb in &rgb_blocks {
                packed.extend_from_slice(rgb);
            }
            packed
        };

        levels.push(CompressedMipLevel {
            width: lw,
            height: lh,
            bytes,
        });
    }

    Ok((levels, has_alpha))
}

// ---------------------------------------------------------------------------
// ETC1S Block Decoding & Hardware Block Transcoding (ETC2, BC1, BC3, BC7)
// ---------------------------------------------------------------------------

/// Decode one 8-byte ETC1S (or ETC1 individual/differential) block to 16 RGB8 pixels (`y*4+x`).
pub(crate) fn decode_etc1_block_rgb(blk: [u8; 8]) -> [[u8; 3]; 16] {
    // Map ETC1 (msb<<1 | lsb) to modifier table index [0=-b, 1=-a, 2=+a, 3=+b]:
    // (0,0)->+a(2), (0,1)->+b(3), (1,0)->-a(1), (1,1)->-b(0).
    const IDX_MAP: [usize; 4] = [2, 3, 1, 0];
    let word = u64::from_be_bytes(blk);
    let hi = (word >> 32) as u32;
    let lo = word as u32;
    let flip = (hi & 1) != 0;
    let diff = (hi & 2) != 0;
    let t0 = ((hi >> 5) & 7) as usize;
    let t1 = ((hi >> 2) & 7) as usize;

    let (b0, b1) = if diff {
        let r0 = ((hi >> 27) & 31) as i32;
        let dr = (((hi >> 24) & 7) as i32) - if ((hi >> 26) & 1) != 0 { 8 } else { 0 };
        let g0 = ((hi >> 19) & 31) as i32;
        let dg = (((hi >> 16) & 7) as i32) - if ((hi >> 18) & 1) != 0 { 8 } else { 0 };
        let bl0 = ((hi >> 11) & 31) as i32;
        let db = (((hi >> 8) & 7) as i32) - if ((hi >> 10) & 1) != 0 { 8 } else { 0 };
        let r1 = (r0 + dr).clamp(0, 31);
        let g1 = (g0 + dg).clamp(0, 31);
        let bl1 = (bl0 + db).clamp(0, 31);
        (
            [
                (r0 << 3) | (r0 >> 2),
                (g0 << 3) | (g0 >> 2),
                (bl0 << 3) | (bl0 >> 2),
            ],
            [
                (r1 << 3) | (r1 >> 2),
                (g1 << 3) | (g1 >> 2),
                (bl1 << 3) | (bl1 >> 2),
            ],
        )
    } else {
        let r0 = ((hi >> 28) & 15) as i32;
        let r1 = ((hi >> 24) & 15) as i32;
        let g0 = ((hi >> 20) & 15) as i32;
        let g1 = ((hi >> 16) & 15) as i32;
        let bl0 = ((hi >> 12) & 15) as i32;
        let bl1 = ((hi >> 8) & 15) as i32;
        (
            [(r0 << 4) | r0, (g0 << 4) | g0, (bl0 << 4) | bl0],
            [(r1 << 4) | r1, (g1 << 4) | g1, (bl1 << 4) | bl1],
        )
    };

    let mut out = [[0_u8; 3]; 16];
    for x in 0..4_usize {
        for y in 0..4_usize {
            let etc_idx = (x * 4 + y) as u32;
            let lsb = ((lo >> etc_idx) & 1) as usize;
            let msb = ((lo >> (16 + etc_idx)) & 1) as usize;
            let m_idx = IDX_MAP[(msb << 1) | lsb];
            let sb = if flip { y >= 2 } else { x >= 2 };
            let (base, tbl) = if sb { (b1, t1) } else { (b0, t0) };
            let m = ETC1_MOD[tbl][m_idx];
            out[y * 4 + x] = [
                (base[0] + m).clamp(0, 255) as u8,
                (base[1] + m).clamp(0, 255) as u8,
                (base[2] + m).clamp(0, 255) as u8,
            ];
        }
    }
    out
}

/// Decode one ETC1S mip level (8 B/block opaque, or 16 B/block `[rgb, alpha]`) into RGBA8.
#[must_use]
pub fn decode_etc1s_rgba8(bytes: &[u8], width: usize, height: usize, has_alpha: bool) -> Vec<u8> {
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
            let rgb_blk: [u8; 8] = bytes[off..off + 8].try_into().unwrap_or([0; 8]);
            let rgb = decode_etc1_block_rgb(rgb_blk);
            if has_alpha {
                let a_blk: [u8; 8] = bytes[off + 8..off + 16].try_into().unwrap_or([0; 8]);
                let a_rgb = decode_etc1_block_rgb(a_blk);
                for i in 0..16 {
                    block[i] = [rgb[i][0], rgb[i][1], rgb[i][2], a_rgb[i][1]];
                }
            } else {
                for i in 0..16 {
                    block[i] = [rgb[i][0], rgb[i][1], rgb[i][2], 255];
                }
            }
            scatter_4x4(&block, &mut out, width, height, tx * 4, ty * 4);
        }
    }
    out
}

/// Transcode ETC1S mip level to hardware `ETC2_RGB8` (`!has_alpha`: zero-loss copy!) or `ETC2_RGBA8`.
#[must_use]
pub fn transcode_etc1s_to_etc2(bytes: &[u8], width: u32, height: u32, has_alpha: bool) -> Vec<u8> {
    let bx = width.max(1).div_ceil(4) as usize;
    let by = height.max(1).div_ceil(4) as usize;
    let total = bx * by;
    if !has_alpha {
        let need = total * 8;
        let mut out = vec![0_u8; need];
        let copy = need.min(bytes.len());
        out[..copy].copy_from_slice(&bytes[..copy]);
        return out;
    }
    let mut out = vec![0_u8; total * 16];
    for i in 0..total {
        let off = i * 16;
        if off + 16 > bytes.len() {
            break;
        }
        let a_blk: [u8; 8] = bytes[off + 8..off + 16].try_into().unwrap_or([0; 8]);
        let a_rgb = decode_etc1_block_rgb(a_blk);
        let mut alphas = [255_u8; 16];
        let mut mn = 255_u8;
        let mut mx = 0_u8;
        for k in 0..16 {
            let a = a_rgb[k][1];
            alphas[k] = a;
            mn = mn.min(a);
            mx = mx.max(a);
        }
        let span = u32::from(mx - mn);
        // Pick optimal multiplier for EAC table 0 (range -15..+14 = 29).
        let mult = ((span + 14) / 29).clamp(1, 15) as u8;
        let eac = encode_eac_alpha_block(&alphas, 0, mult);
        out[off..off + 8].copy_from_slice(&eac);
        out[off + 8..off + 16].copy_from_slice(&bytes[off..off + 8]);
    }
    out
}

#[inline]
fn rgb8_to_rgb565(c: [i32; 3]) -> u16 {
    let r = ((c[0] * 31 + 127) / 255) as u16;
    let g = ((c[1] * 63 + 127) / 255) as u16;
    let b = ((c[2] * 31 + 127) / 255) as u16;
    (r << 11) | (g << 5) | b
}

#[inline]
fn rgb565_to_rgb8(v: u16) -> [i32; 3] {
    let r = i32::from((v >> 11) & 31);
    let g = i32::from((v >> 5) & 63);
    let b = i32::from(v & 31);
    [
        (r << 3) | (r >> 2),
        (g << 2) | (g >> 4),
        (b << 3) | (b >> 2),
    ]
}

/// Fast direct ETC1S -> BC1 block transcoder for standard single-color ETC1S blocks.
/// Returns `None` for non-ETC1S dual-subblock ETC1 blocks so callers can fall back to pixel encoding.
#[inline]
fn try_transcode_etc1s_block_to_bc1(blk: [u8; 8]) -> Option<[u8; 8]> {
    const IDX_MAP: [usize; 4] = [2, 3, 1, 0];
    let hi = u32::from_be_bytes([blk[0], blk[1], blk[2], blk[3]]);
    // Standard ETC1S block: flip=0, diff=1, dr=dg=db=0, t0=t1.
    if (hi & 3) != 2 || ((hi >> 24) & 7) != 0 || ((hi >> 16) & 7) != 0 || ((hi >> 8) & 7) != 0 {
        return None;
    }
    let tbl = ((hi >> 5) & 7) as usize;
    if ((hi >> 2) & 7) as usize != tbl {
        return None;
    }
    let lo = u32::from_be_bytes([blk[4], blk[5], blk[6], blk[7]]);
    let r5 = ((hi >> 27) & 31) as i32;
    let g5 = ((hi >> 19) & 31) as i32;
    let b5 = ((hi >> 11) & 31) as i32;
    let br = (r5 << 3) | (r5 >> 2);
    let bg = (g5 << 3) | (g5 >> 2);
    let bb = (b5 << 3) | (b5 >> 2);
    let mods = ETC1_MOD[tbl];

    let ep = [
        [
            (br + mods[0]).clamp(0, 255),
            (bg + mods[0]).clamp(0, 255),
            (bb + mods[0]).clamp(0, 255),
        ],
        [
            (br + mods[1]).clamp(0, 255),
            (bg + mods[1]).clamp(0, 255),
            (bb + mods[1]).clamp(0, 255),
        ],
        [
            (br + mods[2]).clamp(0, 255),
            (bg + mods[2]).clamp(0, 255),
            (bb + mods[2]).clamp(0, 255),
        ],
        [
            (br + mods[3]).clamp(0, 255),
            (bg + mods[3]).clamp(0, 255),
            (bb + mods[3]).clamp(0, 255),
        ],
    ];
    let mut c0 = rgb8_to_rgb565(ep[3]);
    let mut c1 = rgb8_to_rgb565(ep[0]);
    if c0 == c1 {
        let c0b = c0.to_le_bytes();
        return Some([c0b[0], c0b[1], c0b[0], c0b[1], 0, 0, 0, 0]);
    }
    if c0 < c1 {
        core::mem::swap(&mut c0, &mut c1);
    }
    let p0 = rgb565_to_rgb8(c0);
    let p1 = rgb565_to_rgb8(c1);
    let pal = [
        p0,
        p1,
        [
            (2 * p0[0] + p1[0] + 1) / 3,
            (2 * p0[1] + p1[1] + 1) / 3,
            (2 * p0[2] + p1[2] + 1) / 3,
        ],
        [
            (p0[0] + 2 * p1[0] + 1) / 3,
            (p0[1] + 2 * p1[1] + 1) / 3,
            (p0[2] + 2 * p1[2] + 1) / 3,
        ],
    ];
    let mut map = [0_u32; 4];
    for (etc_code, slot) in map.iter_mut().enumerate() {
        let src = ep[IDX_MAP[etc_code]];
        let mut best_k = 0_u32;
        let mut best_d = i32::MAX;
        for (k, pv) in pal.iter().enumerate() {
            let dr = src[0] - pv[0];
            let dg = src[1] - pv[1];
            let db = src[2] - pv[2];
            let d = dr * dr + dg * dg + db * db;
            if d < best_d {
                best_d = d;
                best_k = k as u32;
            }
        }
        *slot = best_k;
    }
    // Transpose column-major ETC1S bit order (x*4+y) into row-major BC1 bit order (y*4+x).
    let mut idx_bits = 0_u32;
    for y in 0..4_u32 {
        for x in 0..4_u32 {
            let etc_idx = x * 4 + y;
            let code = (((lo >> (16 + etc_idx)) & 1) << 1) | ((lo >> etc_idx) & 1);
            idx_bits |= map[code as usize] << ((y * 4 + x) * 2);
        }
    }
    let c0b = c0.to_le_bytes();
    let c1b = c1.to_le_bytes();
    let ib = idx_bits.to_le_bytes();
    Some([c0b[0], c0b[1], c1b[0], c1b[1], ib[0], ib[1], ib[2], ib[3]])
}

/// Fast direct ETC1S alpha-slice -> BC4 alpha block transcoder.
#[inline]
fn try_transcode_etc1s_block_to_bc4_alpha(blk: [u8; 8]) -> Option<[u8; 8]> {
    const IDX_MAP: [usize; 4] = [2, 3, 1, 0];
    let hi = u32::from_be_bytes([blk[0], blk[1], blk[2], blk[3]]);
    if (hi & 3) != 2 || ((hi >> 16) & 7) != 0 {
        return None;
    }
    let tbl = ((hi >> 5) & 7) as usize;
    if ((hi >> 2) & 7) as usize != tbl {
        return None;
    }
    let g5 = ((hi >> 19) & 31) as i32;
    let bg = (g5 << 3) | (g5 >> 2);
    let mods = ETC1_MOD[tbl];
    let ea = [
        (bg + mods[0]).clamp(0, 255),
        (bg + mods[1]).clamp(0, 255),
        (bg + mods[2]).clamp(0, 255),
        (bg + mods[3]).clamp(0, 255),
    ];
    if ea[0] == ea[3] {
        let a = ea[0] as u8;
        return Some([a, a, 0, 0, 0, 0, 0, 0]);
    }
    let a0 = ea[3];
    let a1 = ea[0];
    let mut pal = [0_i32; 8];
    pal[0] = a0;
    pal[1] = a1;
    for k in 1..=6_i32 {
        pal[k as usize + 1] = ((7 - k) * a0 + k * a1 + 3) / 7;
    }
    let mut amap = [0_u64; 4];
    for (etc_code, slot) in amap.iter_mut().enumerate() {
        let src = ea[IDX_MAP[etc_code]];
        let mut best_k = 0_u64;
        let mut best_d = i32::MAX;
        for (k, &pv) in pal.iter().enumerate() {
            let d = (src - pv).abs();
            if d < best_d {
                best_d = d;
                best_k = k as u64;
            }
        }
        *slot = best_k;
    }
    let lo = u32::from_be_bytes([blk[4], blk[5], blk[6], blk[7]]);
    let mut bits = 0_u64;
    for y in 0..4_u32 {
        for x in 0..4_u32 {
            let etc_idx = x * 4 + y;
            let code = (((lo >> (16 + etc_idx)) & 1) << 1) | ((lo >> etc_idx) & 1);
            bits |= amap[code as usize] << ((y * 4 + x) * 3);
        }
    }
    let bb = bits.to_le_bytes();
    Some([a0 as u8, a1 as u8, bb[0], bb[1], bb[2], bb[3], bb[4], bb[5]])
}

/// Transcode ETC1S mip level to hardware `BC1` (8 B/block, opaque) or `BC3` (16 B/block, alpha).
#[must_use]
pub fn transcode_etc1s_to_bc1_or_bc3(
    bytes: &[u8],
    width: u32,
    height: u32,
    src_has_alpha: bool,
    dst_bc3: bool,
) -> Vec<u8> {
    let bx = width.max(1).div_ceil(4) as usize;
    let by = height.max(1).div_ceil(4) as usize;
    let total = bx * by;
    let src_stride = if src_has_alpha { 16 } else { 8 };
    let dst_stride = if dst_bc3 { 16 } else { 8 };
    let mut out = vec![0_u8; total * dst_stride];
    let mut rgba = [[255_u8; 4]; 16];
    let mut alphas = [255_u8; 16];

    for i in 0..total {
        let src_off = i * src_stride;
        if src_off + src_stride > bytes.len() {
            break;
        }
        let rgb_blk: [u8; 8] = bytes[src_off..src_off + 8].try_into().unwrap_or([0; 8]);
        let bc1 = if let Some(fast) = try_transcode_etc1s_block_to_bc1(rgb_blk) {
            fast
        } else {
            let rgb = decode_etc1_block_rgb(rgb_blk);
            for k in 0..16 {
                rgba[k] = [rgb[k][0], rgb[k][1], rgb[k][2], 255];
            }
            encode_bc1_block(&rgba)
        };
        let dst_off = i * dst_stride;
        if dst_bc3 {
            let bc4 = if src_has_alpha {
                let a_blk: [u8; 8] = bytes[src_off + 8..src_off + 16]
                    .try_into()
                    .unwrap_or([0; 8]);
                if let Some(fast_a) = try_transcode_etc1s_block_to_bc4_alpha(a_blk) {
                    fast_a
                } else {
                    let a_rgb = decode_etc1_block_rgb(a_blk);
                    for k in 0..16 {
                        alphas[k] = a_rgb[k][1];
                    }
                    encode_bc4_alpha_block(&alphas)
                }
            } else {
                [255, 255, 0, 0, 0, 0, 0, 0]
            };
            out[dst_off..dst_off + 8].copy_from_slice(&bc4);
            out[dst_off + 8..dst_off + 16].copy_from_slice(&bc1);
        } else {
            out[dst_off..dst_off + 8].copy_from_slice(&bc1);
        }
    }
    out
}

/// Transcode ETC1S mip level to hardware `BC7` (Mode 5 dual-plane: exact RGB + independent Alpha).
#[must_use]
pub fn transcode_etc1s_to_bc7(
    bytes: &[u8],
    width: u32,
    height: u32,
    src_has_alpha: bool,
) -> Vec<u8> {
    let bx = width.max(1).div_ceil(4) as usize;
    let by = height.max(1).div_ceil(4) as usize;
    let total = bx * by;
    let src_stride = if src_has_alpha { 16 } else { 8 };
    let mut out = vec![0_u8; total * 16];

    for i in 0..total {
        let src_off = i * src_stride;
        if src_off + src_stride > bytes.len() {
            break;
        }
        let rgb_blk: [u8; 8] = bytes[src_off..src_off + 8].try_into().unwrap_or([0; 8]);
        let (mut rgb_lo, mut rgb_hi, mut w0) = etc1s_endpoints_and_weights(rgb_blk);
        let (mut a_lo, mut a_hi, mut w1) = if src_has_alpha {
            let a_blk: [u8; 8] = bytes[src_off + 8..src_off + 16]
                .try_into()
                .unwrap_or([0; 8]);
            let (al, ah, aw) = etc1s_endpoints_and_weights(a_blk);
            (al[1], ah[1], aw)
        } else {
            (255_u8, 255_u8, [0_u8; 16])
        };

        if w0[0] >= 2 {
            core::mem::swap(&mut rgb_lo, &mut rgb_hi);
            for w in &mut w0 {
                *w = 3 - *w;
            }
        }
        if w1[0] >= 2 {
            core::mem::swap(&mut a_lo, &mut a_hi);
            for w in &mut w1 {
                *w = 3 - *w;
            }
        }

        let mut bw = BlockWriter::new();
        bw.write(1 << 5, 6); // Mode 5 (1 subset, dual-plane, RGB7 A8)
        bw.write(0, 2); // rotation = 0
        for c in 0..3 {
            bw.write((u32::from(rgb_lo[c]) * 127 + 127) / 255, 7);
            bw.write((u32::from(rgb_hi[c]) * 127 + 127) / 255, 7);
        }
        bw.write(u32::from(a_lo), 8);
        bw.write(u32::from(a_hi), 8);
        bw.write(u32::from(w0[0]), 1);
        for &w in &w0[1..] {
            bw.write(u32::from(w), 2);
        }
        bw.write(u32::from(w1[0]), 1);
        for &w in &w1[1..] {
            bw.write(u32::from(w), 2);
        }
        out[i * 16..i * 16 + 16].copy_from_slice(&bw.finish());
    }
    out
}

/// Extract `(lo_rgb, hi_rgb, 2bit_weights)` directly from one ETC1S block for near-lossless BC7 Mode 5.
fn etc1s_endpoints_and_weights(blk: [u8; 8]) -> ([u8; 3], [u8; 3], [u8; 16]) {
    const IDX_MAP: [u8; 4] = [2, 3, 1, 0];
    let word = u64::from_be_bytes(blk);
    let hi = (word >> 32) as u32;
    let lo = word as u32;
    let r5 = ((hi >> 27) & 31) as i32;
    let g5 = ((hi >> 19) & 31) as i32;
    let b5 = ((hi >> 11) & 31) as i32;
    let base = [
        (r5 << 3) | (r5 >> 2),
        (g5 << 3) | (g5 >> 2),
        (b5 << 3) | (b5 >> 2),
    ];
    let tbl = ((hi >> 5) & 7) as usize;
    let m_lo = ETC1_MOD[tbl][0];
    let m_hi = ETC1_MOD[tbl][3];
    let ep_lo = [
        (base[0] + m_lo).clamp(0, 255) as u8,
        (base[1] + m_lo).clamp(0, 255) as u8,
        (base[2] + m_lo).clamp(0, 255) as u8,
    ];
    let ep_hi = [
        (base[0] + m_hi).clamp(0, 255) as u8,
        (base[1] + m_hi).clamp(0, 255) as u8,
        (base[2] + m_hi).clamp(0, 255) as u8,
    ];
    let mut w = [0_u8; 16];
    for x in 0..4_usize {
        for y in 0..4_usize {
            let etc_idx = (x * 4 + y) as u32;
            let lsb = ((lo >> etc_idx) & 1) as usize;
            let msb = ((lo >> (16 + etc_idx)) & 1) as usize;
            w[y * 4 + x] = IDX_MAP[(msb << 1) | lsb];
        }
    }
    (ep_lo, ep_hi, w)
}
