//! Pure safe-Rust RFC 8878 Zstandard decompressor (`#![forbid(unsafe_code)]`, zero external crates).
//!
//! Decodes standard Zstd frames (raw, RLE, and full FSE + Huffman compressed blocks with
//! 1-stream/4-stream literals and repeat offsets) used by KTX2 `supercompressionScheme = 2`
//! (`ZSTD` + UASTC 4x4) assets.

use anyhow::{Context, Result, bail, ensure};

const ZSTD_MAGIC: [u8; 4] = [0x28, 0xB5, 0x2F, 0xFD];
const MAX_BLOCK_SIZE: usize = 128 * 1024;
const MAX_DECOMPRESSED_BYTES: usize = 128 << 20;

// RFC 8878 §3.1.1.3.2.2 predefined FSE distributions.
const PREDEF_LL_LOG: u8 = 6;
const PREDEF_LL_DIST: [i16; 36] = [
    4, 3, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2, 2, 3, 2, 1, 1, 1, 1, 1,
    -1, -1, -1, -1,
];

const PREDEF_OF_LOG: u8 = 5;
const PREDEF_OF_DIST: [i16; 29] = [
    1, 1, 1, 1, 1, 1, 2, 2, 2, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, -1, -1, -1, -1, -1,
];

const PREDEF_ML_LOG: u8 = 6;
const PREDEF_ML_DIST: [i16; 53] = [
    1, 4, 3, 2, 2, 2, 2, 2, 2, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
    1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, -1, -1, -1, -1, -1, -1, -1,
];

// RFC 8878 §3.1.1.3.2.1.1 Literals Length baselines & extra bit counts.
const LL_BASE: [u32; 36] = [
    0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 18, 20, 22, 24, 28, 32, 40, 48, 64,
    128, 256, 512, 1024, 2048, 4096, 8192, 16384, 32768, 65536,
];
const LL_BITS: [u8; 36] = [
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 3, 3, 4, 6, 7, 8, 9, 10, 11,
    12, 13, 14, 15, 16,
];

// RFC 8878 §3.1.1.3.2.1.2 Match Length baselines & extra bit counts.
const ML_BASE: [u32; 53] = [
    3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27,
    28, 29, 30, 31, 32, 33, 34, 35, 37, 39, 41, 43, 47, 51, 59, 67, 83, 99, 131, 259, 515, 1027,
    2051, 4099, 8195, 16387, 32771, 65539,
];
const ML_BITS: [u8; 53] = [
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    1, 1, 1, 1, 2, 2, 3, 3, 4, 4, 5, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16,
];

/// Reverse MSB-first bitstream reader used by Zstd FSE and Huffman streams (RFC 8878 §4).
struct RevBits<'a> {
    data: &'a [u8],
    bit_pos: usize, // remaining unread bits (0..=total_bits)
}

impl<'a> RevBits<'a> {
    fn new(data: &'a [u8]) -> Result<Self> {
        ensure!(!data.is_empty(), "empty Zstd reverse bitstream");
        let last = data[data.len() - 1];
        ensure!(last != 0, "invalid Zstd bitstream sentinel byte (0)");
        let leading = last.leading_zeros() as usize;
        // Total bits excluding the trailing 1-bit sentinel and padding above it.
        let total_bits = data.len() * 8 - 1 - leading;
        Ok(Self {
            data,
            bit_pos: total_bits,
        })
    }

    const fn remaining(&self) -> usize {
        self.bit_pos
    }

    fn read_bits(&mut self, n: u8) -> Result<u32> {
        let n = usize::from(n);
        if n == 0 {
            return Ok(0);
        }
        ensure!(n <= 32, "Zstd reverse bit read > 32 bits");
        ensure!(self.bit_pos >= n, "Zstd reverse bitstream underflow");
        let start = self.bit_pos - n;
        self.bit_pos = start;
        let byte_idx = start >> 3;
        let bit_off = start & 7;
        // Pull up to 5 bytes starting at byte_idx (little-endian).
        let mut raw = 0u64;
        let end = (byte_idx + 5).min(self.data.len());
        for (k, &b) in self.data[byte_idx..end].iter().enumerate() {
            raw |= u64::from(b) << (k * 8);
        }
        let mask = if n == 32 {
            u64::from(u32::MAX)
        } else {
            (1u64 << n) - 1
        };
        #[allow(clippy::cast_possible_truncation)]
        Ok(((raw >> bit_off) & mask) as u32)
    }

    /// Peek top `n` bits (zero-padded on the LSB side when fewer than `n` bits remain).
    fn peek_bits_padded(&self, n: u8) -> u32 {
        let n = usize::from(n);
        if n == 0 || self.bit_pos == 0 {
            return 0;
        }
        if self.bit_pos >= n {
            let start = self.bit_pos - n;
            let byte_idx = start >> 3;
            let bit_off = start & 7;
            let mut raw = 0u64;
            let end = (byte_idx + 4).min(self.data.len());
            for (k, &b) in self.data[byte_idx..end].iter().enumerate() {
                raw |= u64::from(b) << (k * 8);
            }
            let mask = (1u64 << n) - 1;
            #[allow(clippy::cast_possible_truncation)]
            return ((raw >> bit_off) & mask) as u32;
        }
        // Fewer than n bits left: read remaining bits into the high positions.
        let rem = self.bit_pos;
        let mut raw = 0u64;
        let end = 4.min(self.data.len());
        for (k, &b) in self.data[..end].iter().enumerate() {
            raw |= u64::from(b) << (k * 8);
        }
        let mask = (1u64 << rem) - 1;
        #[allow(clippy::cast_possible_truncation)]
        let val = (raw & mask) as u32;
        val << (n - rem)
    }

    fn consume(&mut self, n: u8) -> Result<()> {
        let n = usize::from(n);
        ensure!(self.bit_pos >= n, "Zstd Huffman bitstream underflow");
        self.bit_pos -= n;
        Ok(())
    }
}

/// Forward LSB-first bit reader for FSE table headers (RFC 8878 §4.1.1).
struct FwdBits<'a> {
    data: &'a [u8],
    bit_pos: usize,
}

impl<'a> FwdBits<'a> {
    const fn new(data: &'a [u8]) -> Self {
        Self { data, bit_pos: 0 }
    }

    fn bytes_consumed(&self) -> usize {
        self.bit_pos.div_ceil(8)
    }

    #[allow(clippy::cast_possible_truncation)]
    fn peek(&self, n: u32) -> u32 {
        if n == 0 {
            return 0;
        }
        let byte_idx = self.bit_pos >> 3;
        let bit_off = self.bit_pos & 7;
        let mut raw = 0u64;
        let end = (byte_idx + 5).min(self.data.len());
        for (k, &b) in self.data[byte_idx..end].iter().enumerate() {
            raw |= u64::from(b) << (k * 8);
        }
        let mask = (1u64 << n) - 1;
        ((raw >> bit_off) & mask) as u32
    }

    fn read(&mut self, n: u32) -> Result<u32> {
        ensure!(
            self.bit_pos + (n as usize) <= self.data.len() * 8,
            "Zstd FSE header truncated"
        );
        let v = self.peek(n);
        self.bit_pos += n as usize;
        Ok(v)
    }
}

#[derive(Clone, Copy, Default)]
struct FseEntry {
    symbol: u8,
    num_bits: u8,
    baseline: u16,
}

#[derive(Clone)]
struct FseTable {
    acc_log: u8,
    entries: Vec<FseEntry>,
}

impl FseTable {
    fn from_rle(symbol: u8) -> Self {
        Self {
            acc_log: 0,
            entries: vec![FseEntry {
                symbol,
                num_bits: 0,
                baseline: 0,
            }],
        }
    }

    fn from_distribution(acc_log: u8, norm: &[i16]) -> Result<Self> {
        let size = 1usize << acc_log;
        ensure!(size <= 4096, "Zstd FSE accuracy log too large");
        let mut syms = vec![0u8; size];
        let mut high = size;
        let mut total = 0i32;

        // Place low-probability (-1) symbols at the end of the table.
        for (sym, &p) in norm.iter().enumerate() {
            if p == -1 {
                ensure!(high > 0, "Zstd FSE table overflow");
                high -= 1;
                syms[high] = u8::try_from(sym).context("Zstd FSE symbol > 255")?;
                total += 1;
            } else if p > 0 {
                total += i32::from(p);
            }
        }
        ensure!(
            usize::try_from(total).ok() == Some(size),
            "Zstd FSE normalized probabilities do not sum to table size"
        );

        let step = (size >> 1) + (size >> 3) + 3;
        let mask = size - 1;
        let mut pos = 0usize;
        for (sym, &p) in norm.iter().enumerate() {
            if p <= 0 {
                continue;
            }
            let sym_u8 = u8::try_from(sym).context("Zstd FSE symbol > 255")?;
            for _ in 0..p {
                syms[pos] = sym_u8;
                pos = (pos + step) & mask;
                while pos >= high {
                    pos = (pos + step) & mask;
                }
            }
        }
        ensure!(pos == 0, "Zstd FSE spread did not wrap to 0");

        let mut next_state = vec![0u16; norm.len()];
        for (sym, &p) in norm.iter().enumerate() {
            if p == -1 {
                next_state[sym] = 1;
            } else if p > 0 {
                next_state[sym] = u16::try_from(p).context("Zstd FSE prob overflow")?;
            }
        }

        let mut entries = vec![FseEntry::default(); size];
        for (i, &sym) in syms.iter().enumerate() {
            let s = usize::from(sym);
            let cur = u32::from(next_state[s]);
            next_state[s] = next_state[s].saturating_add(1);
            let high_bit = 31 - cur.leading_zeros();
            let num_bits = u8::try_from(u32::from(acc_log).saturating_sub(high_bit)).unwrap_or(0);
            let baseline =
                u16::try_from((cur << num_bits).saturating_sub(u32::try_from(size).unwrap_or(0)))
                    .unwrap_or(0);
            entries[i] = FseEntry {
                symbol: sym,
                num_bits,
                baseline,
            };
        }
        Ok(Self { acc_log, entries })
    }

    fn read_header(data: &[u8], max_acc: u8, max_symbol: usize) -> Result<(Self, usize)> {
        let mut br = FwdBits::new(data);
        let acc_log = u8::try_from(br.read(4)? + 5).unwrap_or(16);
        ensure!(acc_log <= max_acc, "Zstd FSE accuracy log exceeds max");
        let table_size = 1i32 << acc_log;
        let mut remaining = table_size + 1;
        let mut threshold = table_size;
        let mut num_bits = u32::from(acc_log) + 1;
        let mut norm = Vec::with_capacity(max_symbol + 1);
        let mut prev_zero = false;

        while remaining > 1 && norm.len() <= max_symbol {
            if prev_zero {
                loop {
                    let r = br.read(2)?;
                    norm.resize(norm.len() + r as usize, 0);
                    if r < 3 {
                        break;
                    }
                }
                if norm.len() > max_symbol {
                    break;
                }
            }
            let max_val = (2 * threshold - 1) - remaining;
            let small_bits = num_bits - 1;
            let raw_small = i32::try_from(br.peek(small_bits)).unwrap_or(0);
            let value = if raw_small < max_val {
                br.read(small_bits)?;
                raw_small
            } else {
                let raw_full = i32::try_from(br.read(num_bits)?).unwrap_or(0);
                if raw_full >= threshold {
                    raw_full - max_val
                } else {
                    raw_full
                }
            };
            let prob = value - 1;
            remaining -= if prob < 0 { -prob } else { prob };
            ensure!(
                remaining >= 1,
                "Zstd FSE probability sum exceeded table size"
            );
            norm.push(i16::try_from(prob).context("Zstd FSE prob out of i16")?);
            prev_zero = prob == 0;
            while remaining < threshold {
                num_bits -= 1;
                threshold >>= 1;
            }
        }
        ensure!(remaining == 1, "Zstd FSE table did not terminate cleanly");
        ensure!(norm.len() <= max_symbol + 1, "Zstd FSE too many symbols");
        let consumed = br.bytes_consumed();
        ensure!(consumed <= data.len(), "Zstd FSE header overran input");
        let table = Self::from_distribution(acc_log, &norm)?;
        Ok((table, consumed))
    }

    fn peek_symbol(&self, state: usize) -> Result<u8> {
        Ok(self
            .entries
            .get(state)
            .context("Zstd FSE state out of bounds")?
            .symbol)
    }

    fn update_state(&self, state: &mut usize, bits: &mut RevBits<'_>) -> Result<()> {
        let e = *self
            .entries
            .get(*state)
            .context("Zstd FSE state out of bounds")?;
        let extra = bits.read_bits(e.num_bits)? as usize;
        *state = usize::from(e.baseline) + extra;
        Ok(())
    }
}

#[derive(Clone)]
struct HuffTable {
    max_bits: u8,
    symbols: Vec<u8>,
    bit_lens: Vec<u8>,
}

impl HuffTable {
    fn from_weights(weights: &[u8]) -> Result<Self> {
        ensure!(
            !weights.is_empty() && weights.len() <= 255,
            "invalid Zstd Huffman weight count"
        );
        let mut weight_sum = 0u32;
        for &w in weights {
            ensure!(w <= 11, "Zstd Huffman weight > 11");
            if w > 0 {
                weight_sum += 1u32 << (w - 1);
            }
        }
        ensure!(weight_sum > 0, "Zstd Huffman empty weight table");
        let max_bits = u8::try_from(32 - weight_sum.leading_zeros()).unwrap_or(12);
        ensure!(max_bits <= 11, "Zstd Huffman max_bits > 11");
        let total = 1u32 << max_bits;
        let leftover = total
            .checked_sub(weight_sum)
            .context("Zstd Huffman weight overflow")?;
        ensure!(
            leftover > 0 && leftover.is_power_of_two(),
            "Zstd Huffman leftover is not a power of two"
        );
        let last_weight = u8::try_from(leftover.trailing_zeros() + 1).unwrap_or(1);

        let mut all_weights = Vec::with_capacity(weights.len() + 1);
        all_weights.extend_from_slice(weights);
        all_weights.push(last_weight);

        let mut rank_count = [0u32; 13];
        for &w in &all_weights {
            rank_count[usize::from(w)] += 1;
        }
        let table_size = 1usize << max_bits;
        let mut rank_idx = [0usize; 13];
        let mut cur = 0usize;
        for w in 1..=usize::from(max_bits) {
            rank_idx[w] = cur;
            cur += (rank_count[w] as usize) << (w - 1);
        }
        ensure!(cur == table_size, "Zstd Huffman table fill mismatch");

        let mut symbols = vec![0u8; table_size];
        let mut bit_lens = vec![0u8; table_size];
        for (sym, &w) in all_weights.iter().enumerate() {
            if w == 0 {
                continue;
            }
            let wu = usize::from(w);
            let span = 1usize << (wu - 1);
            let bl = max_bits + 1 - w;
            let start = rank_idx[wu];
            rank_idx[wu] += span;
            let sym_u8 = u8::try_from(sym).context("Zstd Huffman symbol > 255")?;
            for k in 0..span {
                symbols[start + k] = sym_u8;
                bit_lens[start + k] = bl;
            }
        }
        Ok(Self {
            max_bits,
            symbols,
            bit_lens,
        })
    }

    fn read_description(data: &[u8]) -> Result<(Self, usize)> {
        let hb = *data.first().context("truncated Zstd Huffman header")?;
        if hb >= 128 {
            let num_weights = usize::from(hb - 127);
            let byte_len = num_weights.div_ceil(2);
            ensure!(byte_len < data.len(), "truncated direct Huffman weights");
            let mut weights = Vec::with_capacity(num_weights);
            for i in 0..num_weights {
                let b = data[1 + (i >> 1)];
                let w = if (i & 1) == 0 { b >> 4 } else { b & 0x0F };
                weights.push(w);
            }
            return Ok((Self::from_weights(&weights)?, 1 + byte_len));
        }
        let comp_len = usize::from(hb);
        ensure!(
            comp_len >= 2 && comp_len < data.len(),
            "truncated FSE Huffman weights"
        );
        let slice = &data[1..=comp_len];
        let (fse, hdr_len) = FseTable::read_header(slice, 6, 12)?;
        ensure!(
            hdr_len < slice.len(),
            "missing FSE Huffman weight bitstream"
        );
        let mut bits = RevBits::new(&slice[hdr_len..])?;
        let mut s1 = bits.read_bits(fse.acc_log)? as usize;
        let mut s2 = bits.read_bits(fse.acc_log)? as usize;
        let mut weights = Vec::with_capacity(256);
        loop {
            let e1 = *fse.entries.get(s1).context("FSE weight state1 OOB")?;
            weights.push(e1.symbol);
            if bits.remaining() < usize::from(e1.num_bits) {
                let e2 = *fse.entries.get(s2).context("FSE weight state2 OOB")?;
                weights.push(e2.symbol);
                break;
            }
            s1 = usize::from(e1.baseline) + bits.read_bits(e1.num_bits)? as usize;

            let e2 = *fse.entries.get(s2).context("FSE weight state2 OOB")?;
            weights.push(e2.symbol);
            if bits.remaining() < usize::from(e2.num_bits) {
                let e1_last = *fse.entries.get(s1).context("FSE weight state1 OOB")?;
                weights.push(e1_last.symbol);
                break;
            }
            s2 = usize::from(e2.baseline) + bits.read_bits(e2.num_bits)? as usize;
            ensure!(weights.len() <= 255, "too many Zstd Huffman weights");
        }
        Ok((Self::from_weights(&weights)?, 1 + comp_len))
    }

    fn decode_stream(&self, data: &[u8], out: &mut Vec<u8>, expected: usize) -> Result<()> {
        let mut bits = RevBits::new(data)?;
        let start_len = out.len();
        out.reserve(expected);
        while bits.remaining() > 0 {
            let idx = bits.peek_bits_padded(self.max_bits) as usize;
            let sym = self.symbols[idx];
            let bl = self.bit_lens[idx];
            ensure!(bl > 0, "invalid zero-length Zstd Huffman code");
            bits.consume(bl)?;
            out.push(sym);
            ensure!(
                out.len() - start_len <= expected,
                "Zstd Huffman stream exceeded regenerated literal count"
            );
        }
        ensure!(
            out.len() - start_len == expected,
            "Zstd Huffman stream decoded {} literals, expected {expected}",
            out.len() - start_len
        );
        Ok(())
    }
}

struct FrameState {
    huff: Option<HuffTable>,
    ll_table: Option<FseTable>,
    of_table: Option<FseTable>,
    ml_table: Option<FseTable>,
    rep: [usize; 3],
}

impl FrameState {
    const fn new() -> Self {
        Self {
            huff: None,
            ll_table: None,
            of_table: None,
            ml_table: None,
            rep: [1, 4, 8],
        }
    }

    #[allow(clippy::too_many_lines, clippy::similar_names)]
    fn decode_compressed_block(&mut self, block: &[u8], out: &mut Vec<u8>) -> Result<()> {
        ensure!(!block.is_empty(), "empty Zstd compressed block");
        let b0 = block[0];
        let lit_type = b0 & 3;
        let size_fmt = (b0 >> 2) & 3;

        // 1. Decode Literals Section.
        let mut literals = Vec::new();
        let seq_pos = match lit_type {
            0 | 1 => {
                let (hdr_len, regen_size) = match size_fmt {
                    0 | 2 => (1usize, usize::from(b0 >> 3)),
                    1 => {
                        ensure!(block.len() >= 2, "truncated Zstd literals header");
                        (2, usize::from(b0 >> 4) | (usize::from(block[1]) << 4))
                    }
                    _ => {
                        ensure!(block.len() >= 3, "truncated Zstd literals header");
                        (
                            3,
                            usize::from(b0 >> 4)
                                | (usize::from(block[1]) << 4)
                                | (usize::from(block[2]) << 12),
                        )
                    }
                };
                if lit_type == 0 {
                    let end = hdr_len + regen_size;
                    ensure!(end <= block.len(), "truncated Zstd raw literals");
                    literals.extend_from_slice(&block[hdr_len..end]);
                    end
                } else {
                    ensure!(hdr_len < block.len(), "truncated Zstd RLE literal");
                    literals.resize(regen_size, block[hdr_len]);
                    hdr_len + 1
                }
            }
            2 | 3 => {
                let (hdr_len, streams, regen_size, comp_size) = match size_fmt {
                    0 | 1 => {
                        ensure!(
                            block.len() >= 3,
                            "truncated Zstd compressed literals header"
                        );
                        let v = u32::from(block[0])
                            | (u32::from(block[1]) << 8)
                            | (u32::from(block[2]) << 16);
                        let regen = ((v >> 4) & 0x3FF) as usize;
                        let comp = ((v >> 14) & 0x3FF) as usize;
                        (3usize, if size_fmt == 0 { 1usize } else { 4 }, regen, comp)
                    }
                    2 => {
                        ensure!(
                            block.len() >= 4,
                            "truncated Zstd compressed literals header"
                        );
                        let v = u32::from_le_bytes([block[0], block[1], block[2], block[3]]);
                        let regen = ((v >> 4) & 0x3FFF) as usize;
                        let comp = ((v >> 18) & 0x3FFF) as usize;
                        (4, 4, regen, comp)
                    }
                    _ => {
                        ensure!(
                            block.len() >= 5,
                            "truncated Zstd compressed literals header"
                        );
                        let v = u64::from(block[0])
                            | (u64::from(block[1]) << 8)
                            | (u64::from(block[2]) << 16)
                            | (u64::from(block[3]) << 24)
                            | (u64::from(block[4]) << 32);
                        #[allow(clippy::cast_possible_truncation)]
                        let regen = ((v >> 4) & 0x3_FFFF) as usize;
                        #[allow(clippy::cast_possible_truncation)]
                        let comp = ((v >> 22) & 0x3_FFFF) as usize;
                        (5, 4, regen, comp)
                    }
                };
                let lit_end = hdr_len + comp_size;
                ensure!(
                    lit_end <= block.len(),
                    "Zstd compressed literals overrun block"
                );
                let mut payload = &block[hdr_len..lit_end];
                if lit_type == 2 {
                    let (table, used) = HuffTable::read_description(payload)?;
                    self.huff = Some(table);
                    payload = &payload[used..];
                }
                let huff = self
                    .huff
                    .as_ref()
                    .context("Zstd treeless literals without prior Huffman table")?;
                literals.reserve(regen_size);
                if streams == 1 {
                    huff.decode_stream(payload, &mut literals, regen_size)?;
                } else {
                    ensure!(payload.len() >= 6, "truncated Zstd 4-stream jump table");
                    let s1 = usize::from(u16::from_le_bytes([payload[0], payload[1]]));
                    let s2 = usize::from(u16::from_le_bytes([payload[2], payload[3]]));
                    let s3 = usize::from(u16::from_le_bytes([payload[4], payload[5]]));
                    let off1 = 6;
                    let off2 = off1 + s1;
                    let off3 = off2 + s2;
                    let off4 = off3 + s3;
                    ensure!(off4 <= payload.len(), "Zstd 4-stream jump table overrun");
                    let chunk = regen_size.div_ceil(4);
                    let rem = regen_size.saturating_sub(chunk * 3);
                    huff.decode_stream(&payload[off1..off2], &mut literals, chunk)?;
                    huff.decode_stream(&payload[off2..off3], &mut literals, chunk)?;
                    huff.decode_stream(&payload[off3..off4], &mut literals, chunk)?;
                    huff.decode_stream(&payload[off4..], &mut literals, rem)?;
                }
                lit_end
            }
            _ => bail!("invalid Zstd literals block type"),
        };

        // 2. Decode Sequences Section.
        ensure!(seq_pos < block.len(), "missing Zstd sequences header");
        let seq = &block[seq_pos..];
        let (num_seqs, mut sp) = match seq[0] {
            0 => (0usize, 1usize),
            1..=127 => (usize::from(seq[0]), 1),
            128..=254 => {
                ensure!(seq.len() >= 2, "truncated Zstd sequence count");
                (((usize::from(seq[0]) - 128) << 8) + usize::from(seq[1]), 2)
            }
            255 => {
                ensure!(seq.len() >= 3, "truncated Zstd sequence count");
                (
                    usize::from(u16::from_le_bytes([seq[1], seq[2]])) + 0x7F00,
                    3,
                )
            }
        };

        if num_seqs == 0 {
            out.extend_from_slice(&literals);
            return Ok(());
        }

        ensure!(sp < seq.len(), "missing Zstd compression modes byte");
        let modes = seq[sp];
        sp += 1;
        ensure!(
            modes.trailing_zeros() >= 2,
            "Zstd reserved sequence mode bits non-zero"
        );
        let ll_mode = (modes >> 6) & 3;
        let of_mode = (modes >> 4) & 3;
        let ml_mode = (modes >> 2) & 3;

        self.ll_table = Some(load_seq_table(
            ll_mode,
            &seq[sp..],
            &mut sp,
            self.ll_table.as_ref(),
            PREDEF_LL_LOG,
            &PREDEF_LL_DIST,
            9,
            35,
        )?);
        self.of_table = Some(load_seq_table(
            of_mode,
            &seq[sp..],
            &mut sp,
            self.of_table.as_ref(),
            PREDEF_OF_LOG,
            &PREDEF_OF_DIST,
            8,
            31,
        )?);
        self.ml_table = Some(load_seq_table(
            ml_mode,
            &seq[sp..],
            &mut sp,
            self.ml_table.as_ref(),
            PREDEF_ML_LOG,
            &PREDEF_ML_DIST,
            9,
            52,
        )?);

        let ll_tbl = self.ll_table.as_ref().expect("LL table initialized");
        let of_tbl = self.of_table.as_ref().expect("OF table initialized");
        let ml_tbl = self.ml_table.as_ref().expect("ML table initialized");

        let mut bits = RevBits::new(&seq[sp..])?;
        let mut ll_state = bits.read_bits(ll_tbl.acc_log)? as usize;
        let mut of_state = bits.read_bits(of_tbl.acc_log)? as usize;
        let mut ml_state = bits.read_bits(ml_tbl.acc_log)? as usize;

        let mut lit_pos = 0usize;
        let block_out_start = out.len();

        for idx in 0..num_seqs {
            let ll_code = usize::from(ll_tbl.peek_symbol(ll_state)?);
            let of_code = usize::from(of_tbl.peek_symbol(of_state)?);
            let ml_code = usize::from(ml_tbl.peek_symbol(ml_state)?);
            ensure!(ll_code < LL_BASE.len(), "Zstd LL code > 35");
            ensure!(of_code <= 31, "Zstd OF code > 31");
            ensure!(ml_code < ML_BASE.len(), "Zstd ML code > 52");

            // Extra bits order: OF, ML, LL (RFC 8878 §3.1.1.3.2.1).
            let of_extra = bits.read_bits(u8::try_from(of_code).unwrap_or(0))?;
            let offset_val = (1u64 << of_code) + u64::from(of_extra);
            let ml = ML_BASE[ml_code] as usize + bits.read_bits(ML_BITS[ml_code])? as usize;
            let ll = LL_BASE[ll_code] as usize + bits.read_bits(LL_BITS[ll_code])? as usize;

            // State update order: LL, ML, OF.
            if idx + 1 < num_seqs {
                ll_tbl.update_state(&mut ll_state, &mut bits)?;
                ml_tbl.update_state(&mut ml_state, &mut bits)?;
                of_tbl.update_state(&mut of_state, &mut bits)?;
            }

            let offset = if offset_val > 3 {
                let off = usize::try_from(offset_val - 3).context("Zstd offset overflow")?;
                self.rep = [off, self.rep[0], self.rep[1]];
                off
            } else {
                let rep_idx = usize::try_from(offset_val).unwrap_or(0) - 1 + usize::from(ll == 0);
                match rep_idx {
                    0 => self.rep[0],
                    1 => {
                        self.rep.swap(0, 1);
                        self.rep[0]
                    }
                    2 => {
                        let v = self.rep[2];
                        self.rep[2] = self.rep[1];
                        self.rep[1] = self.rep[0];
                        self.rep[0] = v;
                        v
                    }
                    _ => {
                        ensure!(self.rep[0] > 1, "invalid Zstd repeat offset 0");
                        let v = self.rep[0] - 1;
                        self.rep[2] = self.rep[1];
                        self.rep[1] = self.rep[0];
                        self.rep[0] = v;
                        v
                    }
                }
            };

            ensure!(
                lit_pos + ll <= literals.len(),
                "Zstd sequence literal length exceeds decoded literals"
            );
            out.extend_from_slice(&literals[lit_pos..lit_pos + ll]);
            lit_pos += ll;

            ensure!(
                offset > 0 && offset <= out.len(),
                "Zstd match offset {offset} out of history ({})",
                out.len()
            );
            ensure!(
                out.len() + ml - block_out_start <= MAX_BLOCK_SIZE
                    && out.len() + ml <= MAX_DECOMPRESSED_BYTES,
                "Zstd decompressed size exceeds limit"
            );
            out.reserve(ml);
            for _ in 0..ml {
                let b = out[out.len() - offset];
                out.push(b);
            }
        }

        if lit_pos < literals.len() {
            out.extend_from_slice(&literals[lit_pos..]);
        }
        Ok(())
    }
}

#[allow(clippy::too_many_arguments)]
fn load_seq_table(
    mode: u8,
    slice: &[u8],
    sp: &mut usize,
    prev: Option<&FseTable>,
    predef_log: u8,
    predef_dist: &[i16],
    max_acc: u8,
    max_sym: usize,
) -> Result<FseTable> {
    match mode {
        0 => FseTable::from_distribution(predef_log, predef_dist),
        1 => {
            let sym = *slice
                .first()
                .context("truncated Zstd RLE sequence symbol")?;
            *sp += 1;
            Ok(FseTable::from_rle(sym))
        }
        2 => {
            let (tbl, used) = FseTable::read_header(slice, max_acc, max_sym)?;
            *sp += used;
            Ok(tbl)
        }
        3 => prev
            .cloned()
            .context("Zstd repeat sequence mode without prior table"),
        _ => bail!("invalid Zstd sequence mode"),
    }
}

/// Decompress one or more concatenated RFC 8878 Zstd frames.
///
/// # Errors
/// Rejects corrupt headers, unsupported dictionaries, invalid FSE/Huffman codes, or truncated payloads.
#[allow(clippy::too_many_lines)]
pub fn decompress(input: &[u8], expected_len: usize) -> Result<Vec<u8>> {
    ensure!(input.len() >= 4, "truncated Zstd stream");
    let mut out = Vec::with_capacity(expected_len.min(MAX_DECOMPRESSED_BYTES));
    let mut pos = 0usize;

    while pos < input.len() {
        ensure!(pos + 4 <= input.len(), "truncated Zstd frame magic");
        let magic =
            u32::from_le_bytes([input[pos], input[pos + 1], input[pos + 2], input[pos + 3]]);
        // Skippable frame: 0x184D2A50..=0x184D2A5F
        if (magic & 0xFFFF_FFF0) == 0x184D_2A50 {
            ensure!(pos + 8 <= input.len(), "truncated Zstd skippable frame");
            let skip = u32::from_le_bytes([
                input[pos + 4],
                input[pos + 5],
                input[pos + 6],
                input[pos + 7],
            ]) as usize;
            pos = pos
                .checked_add(8 + skip)
                .context("Zstd skippable overflow")?;
            ensure!(pos <= input.len(), "Zstd skippable frame overrun");
            continue;
        }
        ensure!(
            input[pos..pos + 4] == ZSTD_MAGIC,
            "invalid Zstd frame magic 0x{magic:08x}"
        );
        pos += 4;
        ensure!(pos < input.len(), "truncated Zstd frame header descriptor");
        let fhd = input[pos];
        pos += 1;
        let fcs_flag = fhd >> 6;
        let single_seg = (fhd & 0x20) != 0;
        let checksum_flag = (fhd & 0x04) != 0;
        let dict_flag = fhd & 0x03;
        ensure!((fhd & 0x08) == 0, "Zstd reserved frame header bit set");
        if !single_seg {
            ensure!(pos < input.len(), "truncated Zstd window descriptor");
            pos += 1;
        }
        let dict_len = match dict_flag {
            0 => 0usize,
            1 => 1,
            2 => 2,
            _ => 4,
        };
        ensure!(dict_len == 0, "Zstd custom dictionaries are unsupported");
        let fcs_len = match fcs_flag {
            0 => usize::from(single_seg),
            1 => 2,
            2 => 4,
            _ => 8,
        };
        ensure!(pos + fcs_len <= input.len(), "truncated Zstd FCS field");
        pos += fcs_len;

        let mut state = FrameState::new();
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
                    ensure!(
                        out.len() + bsize <= MAX_DECOMPRESSED_BYTES,
                        "Zstd output limit exceeded"
                    );
                    out.extend_from_slice(slice);
                    pos += bsize;
                }
                1 => {
                    let byte = *input.get(pos).context("truncated Zstd RLE block")?;
                    ensure!(
                        out.len() + bsize <= MAX_DECOMPRESSED_BYTES,
                        "Zstd output limit exceeded"
                    );
                    out.resize(out.len() + bsize, byte);
                    pos += 1;
                }
                2 => {
                    let block = input
                        .get(pos..pos + bsize)
                        .context("truncated Zstd compressed block")?;
                    state.decode_compressed_block(block, &mut out)?;
                    pos += bsize;
                }
                _ => bail!("reserved Zstd block type"),
            }
            if last {
                break;
            }
        }
        if checksum_flag {
            ensure!(pos + 4 <= input.len(), "truncated Zstd content checksum");
            pos += 4;
        }
    }
    Ok(out)
}
