//! Pure safe-Rust Khronos **UASTC 4x4** (Data Format Specification §23) 19-mode block decoder
//! and direct GPU transcoders (`BC7`, `ETC2 RGB8/RGBA8`, `BC1`, `BC3`), plus full 8-mode
//! `BC7` software decoder (`#![forbid(unsafe_code)]`, zero external crates).

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss,
    clippy::many_single_char_names,
    clippy::needless_range_loop,
    clippy::similar_names,
    clippy::too_many_lines
)]

/// Error color returned for reserved mode 19 or invalid `PAT`/`ETC2M` blocks per Khronos spec.
const ERROR_COLOR: [u8; 4] = [255, 0, 255, 255];

/// UASTC weight unquantization tables (`num_wbits` in `1..=5`, values in `0..=64`).
const W1: [u32; 2] = [0, 64];
const W2: [u32; 4] = [0, 21, 43, 64];
const W3: [u32; 8] = [0, 9, 18, 27, 37, 46, 55, 64];
const W4: [u32; 16] = [0, 4, 8, 12, 17, 21, 25, 29, 35, 39, 43, 47, 52, 56, 60, 64];
const W5: [u32; 32] = [
    0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30, 34, 36, 38, 40, 42, 44, 46, 48, 50,
    52, 54, 56, 58, 60, 62, 64,
];

/// BC7 interpolation weight tables (2-, 3-, 4-bit indices -> `0..=64`).
const BC7_W2: [u32; 4] = [0, 21, 43, 64];
const BC7_W3: [u32; 8] = [0, 9, 18, 27, 37, 46, 55, 64];
const BC7_W4: [u32; 16] = [0, 4, 9, 13, 17, 21, 26, 30, 34, 38, 43, 47, 51, 55, 60, 64];

/// UASTC 2-subset anchor indices for modes 2, 4, 9, 16 (`PAT` in `0..30`).
const ANCHOR_24916: [[u8; 2]; 30] = [
    [0, 2],
    [0, 3],
    [1, 0],
    [0, 3],
    [7, 0],
    [0, 2],
    [3, 0],
    [7, 0],
    [0, 11],
    [2, 0],
    [0, 7],
    [11, 0],
    [3, 0],
    [8, 0],
    [0, 4],
    [12, 0],
    [1, 0],
    [8, 0],
    [0, 1],
    [0, 2],
    [0, 4],
    [8, 0],
    [1, 0],
    [0, 2],
    [4, 0],
    [0, 1],
    [4, 0],
    [1, 0],
    [4, 0],
    [1, 0],
];

/// UASTC 3-subset anchor indices for mode 3 (`PAT` in `0..11`).
const ANCHOR_3: [[u8; 3]; 11] = [
    [0, 8, 10],
    [8, 0, 12],
    [4, 0, 12],
    [8, 0, 4],
    [3, 0, 2],
    [0, 1, 3],
    [0, 2, 1],
    [1, 9, 0],
    [1, 2, 0],
    [4, 0, 8],
    [0, 6, 2],
];

/// UASTC 2-subset anchor indices for mode 7 (`PAT` in `0..19`).
const ANCHOR_7: [[u8; 2]; 19] = [
    [0, 4],
    [0, 2],
    [2, 0],
    [0, 7],
    [8, 0],
    [0, 1],
    [0, 3],
    [0, 1],
    [2, 0],
    [0, 1],
    [0, 8],
    [2, 0],
    [0, 1],
    [0, 7],
    [12, 0],
    [2, 0],
    [9, 0],
    [0, 2],
    [4, 0],
];

/// UASTC 2-subset partition bitmasks for mode 7 (`bit i` = subset of pixel `i`).
const PAT_7: [u16; 19] = [
    0x00F0, 0x4444, 0x0133, 0xCC80, 0xF0FF, 0x2222, 0xFFC8, 0xCCCE, 0x3C03, 0x00EE, 0x7700, 0x3003,
    0x00CE, 0xFF80, 0x6FFF, 0x1333, 0x11FF, 0x136C, 0x00EF,
];

/// UASTC 2-subset partition bitmasks for modes 2, 4, 9, 16.
const PAT_24916: [u16; 30] = [
    0xCCCC, 0x8888, 0x1111, 0xECC8, 0x377F, 0xFEEC, 0x0137, 0x137F, 0xC800, 0x0013, 0xFE80, 0x17FF,
    0x0017, 0x00FF, 0xFFF0, 0x0FFF, 0xFF71, 0x8EFF, 0x08CE, 0x008C, 0x7310, 0xCEFF, 0x7331, 0x088C,
    0xCEEF, 0x6666, 0xF00F, 0x5555, 0x0F0F, 0x36C9,
];

/// UASTC 3-subset partition 2-bit-per-pixel masks for mode 3.
const PAT_3: [u32; 11] = [
    0xA5A5_0000,
    0xAA00_5555,
    0xAA00_0055,
    0x0000_AA55,
    0x2525_2525,
    0x9494_9494,
    0x5858_5858,
    0x5656_0202,
    0x9292_9292,
    0x55AA_0055,
    0xA050_50A0,
];

/// BC7 2-subset partition bitmasks (`64` patterns, `bit i` = subset of pixel `i`).
const BC7_P2: [u16; 64] = [
    0xCCCC, 0x8888, 0xEEEE, 0xECC8, 0xC880, 0xFEEC, 0xFEC8, 0xEC80, 0xC800, 0xFFEC, 0xFE80, 0xE800,
    0xFFE8, 0xFF00, 0xFFF0, 0xF000, 0xF710, 0x008E, 0x7100, 0x08CE, 0x008C, 0x7310, 0x3100, 0x8CCE,
    0x088C, 0x3110, 0x6666, 0x366C, 0x17E8, 0x0FF0, 0x718E, 0x399C, 0xAAAA, 0xF0F0, 0x5A5A, 0x33CC,
    0x3C3C, 0x55AA, 0x9696, 0xA55A, 0x73CE, 0x13C8, 0x324C, 0x3BDC, 0x6996, 0xC33C, 0x9966, 0x0660,
    0x0272, 0x04E4, 0x4E40, 0x2720, 0xC936, 0x936C, 0x39C6, 0x639C, 0x9336, 0x9CC6, 0x817E, 0xE718,
    0xCCF0, 0x0FCC, 0x7744, 0xEE22,
];

/// BC7 3-subset partition 2-bit-per-pixel masks (`64` patterns).
const BC7_P3: [u32; 64] = [
    0xAA68_5050,
    0x6A5A_5040,
    0x5A5A_4200,
    0x5450_A0A8,
    0xA5A5_0000,
    0xA0A0_5050,
    0x5555_A0A0,
    0x5A5A_5050,
    0xAA55_0000,
    0xAA55_5500,
    0xAAAA_5500,
    0x9090_9090,
    0x9494_9494,
    0xA4A4_A4A4,
    0xA9A5_9450,
    0x2A0A_4250,
    0xA594_5040,
    0x0A42_5054,
    0xA5A5_A500,
    0x55A0_A0A0,
    0xA8A8_5454,
    0x6A6A_4040,
    0xA4A4_5000,
    0x1A1A_0500,
    0x0050_A4A4,
    0xAAA5_9090,
    0x1469_6914,
    0x6969_1400,
    0xA085_85A0,
    0xAA82_1414,
    0x50A4_A450,
    0x6A5A_0200,
    0xA9A5_8000,
    0x5090_A0A8,
    0xA8A0_9050,
    0x2424_2424,
    0x00AA_5500,
    0x2492_4924,
    0x2449_9224,
    0x50A5_0A50,
    0x500A_A550,
    0xAAAA_4444,
    0x6666_0000,
    0xA5A0_A5A0,
    0x50A0_50A0,
    0x6928_6928,
    0x44AA_AA44,
    0x6666_6600,
    0xAA44_4444,
    0x54A8_54A8,
    0x9580_9580,
    0x9696_9600,
    0xA854_54A8,
    0x8095_9580,
    0xAA14_1414,
    0x9696_0000,
    0xAAAA_1414,
    0xA050_50A0,
    0xA0A5_A5A0,
    0x9600_0000,
    0x4080_4080,
    0xA9A8_A9A8,
    0xAAAA_AA44,
    0x2A4A_5254,
];

/// BC7 anchor index for subset 1 of 2-subset partitions.
const BC7_ANCHOR_2: [u8; 64] = [
    15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 2, 8, 2, 2, 8, 8, 15, 2, 8,
    2, 2, 8, 8, 2, 2, 15, 15, 6, 8, 2, 8, 15, 15, 2, 8, 2, 2, 2, 15, 15, 6, 6, 2, 6, 8, 15, 15, 2,
    2, 15, 15, 15, 15, 15, 2, 2, 15,
];

/// BC7 anchor indices for subsets 1 and 2 of 3-subset partitions.
const BC7_ANCHOR_3_2: [u8; 64] = [
    3, 3, 15, 15, 8, 3, 15, 15, 8, 8, 6, 6, 6, 5, 3, 3, 3, 3, 8, 15, 3, 3, 6, 10, 5, 8, 8, 6, 8, 5,
    15, 15, 8, 15, 3, 5, 6, 10, 8, 15, 15, 3, 15, 5, 15, 15, 15, 15, 3, 15, 5, 5, 5, 8, 5, 10, 5,
    10, 8, 13, 15, 12, 3, 3,
];
const BC7_ANCHOR_3_3: [u8; 64] = [
    15, 8, 8, 3, 15, 15, 3, 8, 15, 15, 15, 15, 15, 15, 15, 8, 15, 8, 15, 3, 15, 8, 15, 8, 3, 15, 6,
    10, 15, 15, 10, 8, 15, 3, 15, 10, 10, 8, 9, 10, 6, 15, 8, 15, 3, 6, 6, 8, 15, 3, 15, 15, 15,
    15, 15, 15, 15, 15, 15, 15, 3, 15, 15, 8,
];

/// UASTC modes 2, 4, 9, 16 -> `(bc7_partition, [uastc_sub_for_bc7_sub0, uastc_sub_for_bc7_sub1])`.
const UASTC_BC7_24916: [(u8, [u8; 2]); 30] = [
    (0, [0, 1]),
    (1, [0, 1]),
    (2, [1, 0]),
    (3, [0, 1]),
    (4, [1, 0]),
    (5, [0, 1]),
    (6, [1, 0]),
    (7, [1, 0]),
    (8, [0, 1]),
    (9, [1, 0]),
    (10, [0, 1]),
    (11, [1, 0]),
    (12, [1, 0]),
    (13, [1, 0]),
    (14, [0, 1]),
    (15, [1, 0]),
    (17, [1, 0]),
    (18, [1, 0]),
    (19, [0, 1]),
    (20, [0, 1]),
    (21, [0, 1]),
    (22, [1, 0]),
    (23, [1, 0]),
    (24, [0, 1]),
    (25, [1, 0]),
    (26, [0, 1]),
    (29, [1, 0]),
    (32, [1, 0]),
    (33, [1, 0]),
    (52, [1, 0]),
];

/// UASTC mode 3 -> `(bc7_3subset_partition, [uastc_sub_for_bc7_0, 1, 2])`.
const UASTC_BC7_3: [(u8, [u8; 3]); 11] = [
    (4, [0, 1, 2]),
    (8, [1, 0, 2]),
    (9, [1, 0, 2]),
    (10, [1, 2, 0]),
    (11, [1, 2, 0]),
    (12, [0, 1, 2]),
    (13, [0, 2, 1]),
    (20, [2, 0, 1]),
    (35, [2, 0, 1]),
    (36, [1, 0, 2]),
    (57, [0, 1, 2]),
];

/// UASTC mode 7 -> `(bc7_3subset_partition, [uastc_sub_for_bc7_0, 1, 2])`.
const UASTC_BC7_7: [(u8, [u8; 3]); 19] = [
    (10, [0, 1, 0]),
    (11, [0, 1, 0]),
    (0, [1, 0, 0]),
    (2, [0, 1, 0]),
    (8, [1, 0, 1]),
    (13, [0, 1, 0]),
    (1, [0, 1, 1]),
    (33, [0, 1, 1]),
    (40, [1, 0, 0]),
    (20, [0, 1, 0]),
    (21, [0, 0, 1]),
    (58, [1, 0, 0]),
    (3, [0, 0, 1]),
    (32, [0, 1, 1]),
    (59, [1, 1, 0]),
    (34, [1, 0, 0]),
    (20, [1, 1, 0]),
    (14, [0, 1, 0]),
    (31, [1, 0, 0]),
];

/// ETC1 intensity modifier tables (`table 0..8`, selector order `0=-b, 1=-a, 2=+a, 3=+b`).
pub(crate) const ETC1_MOD: [[i32; 4]; 8] = [
    [-8, -2, 2, 8],
    [-17, -5, 5, 17],
    [-29, -9, 9, 29],
    [-42, -13, 13, 42],
    [-60, -18, 18, 60],
    [-80, -24, 24, 80],
    [-106, -33, 33, 106],
    [-183, -47, 47, 183],
];

/// ETC2 EAC Alpha modifier tables (`table 0..16`, index `0..8`).
pub(crate) const EAC_ALPHA_MOD: [[i32; 8]; 16] = [
    [-3, -6, -9, -15, 2, 5, 8, 14],
    [-3, -7, -10, -13, 2, 6, 9, 12],
    [-2, -5, -8, -13, 1, 4, 7, 12],
    [-2, -4, -6, -13, 1, 3, 5, 12],
    [-3, -6, -8, -12, 2, 5, 7, 11],
    [-3, -7, -9, -11, 2, 6, 8, 10],
    [-4, -7, -8, -11, 3, 6, 7, 10],
    [-3, -5, -8, -11, 2, 4, 7, 10],
    [-2, -6, -8, -10, 1, 5, 7, 9],
    [-2, -5, -8, -10, 1, 4, 7, 9],
    [-2, -4, -8, -10, 1, 3, 7, 9],
    [-2, -5, -7, -10, 1, 4, 6, 9],
    [-3, -4, -7, -10, 2, 3, 6, 9],
    [-1, -2, -3, -10, 0, 1, 2, 9],
    [-4, -6, -8, -9, 3, 5, 7, 8],
    [-3, -5, -7, -9, 2, 4, 6, 8],
];

/// Center-of-range ratios `c` for ETC2 EAC alpha base codeword calculation.
const EAC_ALPHA_CENTER: [f32; 16] = [
    15.0 / 29.0,
    13.0 / 25.0,
    13.0 / 25.0,
    13.0 / 25.0,
    12.0 / 23.0,
    11.0 / 21.0,
    11.0 / 21.0,
    11.0 / 21.0,
    10.0 / 19.0,
    10.0 / 19.0,
    10.0 / 19.0,
    10.0 / 19.0,
    10.0 / 19.0,
    10.0 / 19.0,
    9.0 / 17.0,
    9.0 / 17.0,
];

/// LSB-first 128-bit bit reader for UASTC and BC7 blocks.
struct BlockBits {
    lo: u64,
    hi: u64,
    pos: u32,
}

impl BlockBits {
    fn from_block(blk: &[u8; 16]) -> Self {
        let lo = u64::from_le_bytes([
            blk[0], blk[1], blk[2], blk[3], blk[4], blk[5], blk[6], blk[7],
        ]);
        let hi = u64::from_le_bytes([
            blk[8], blk[9], blk[10], blk[11], blk[12], blk[13], blk[14], blk[15],
        ]);
        Self { lo, hi, pos: 0 }
    }

    fn read_at(&self, bit: u32, n: u32) -> u32 {
        if n == 0 {
            return 0;
        }
        let mask = (1_u64 << n) - 1;
        let v = if bit >= 64 {
            (self.hi >> (bit - 64)) & mask
        } else if bit + n <= 64 {
            (self.lo >> bit) & mask
        } else {
            ((self.lo >> bit) | (self.hi << (64 - bit))) & mask
        };
        v as u32
    }

    fn read(&mut self, n: u32) -> u32 {
        let v = self.read_at(self.pos, n);
        self.pos += n;
        v
    }
}

/// LSB-first 128-bit bit writer for BC7 blocks.
pub(crate) struct BlockWriter {
    lo: u64,
    hi: u64,
    pos: u32,
}

impl BlockWriter {
    pub(crate) const fn new() -> Self {
        Self {
            lo: 0,
            hi: 0,
            pos: 0,
        }
    }

    pub(crate) fn write(&mut self, val: u32, n: u32) {
        if n == 0 {
            return;
        }
        let v = u64::from(val) & ((1_u64 << n) - 1);
        let bit = self.pos;
        if bit >= 64 {
            self.hi |= v << (bit - 64);
        } else if bit + n <= 64 {
            self.lo |= v << bit;
        } else {
            self.lo |= v << bit;
            self.hi |= v >> (64 - bit);
        }
        self.pos += n;
    }

    pub(crate) fn finish(self) -> [u8; 16] {
        let mut out = [0_u8; 16];
        out[..8].copy_from_slice(&self.lo.to_le_bytes());
        out[8..16].copy_from_slice(&self.hi.to_le_bytes());
        out
    }
}

/// Decode UASTC Huffman mode prefix (`0..=19`) and its bit length (`2..=7`).
const fn decode_uastc_mode(b0: u8) -> (u8, u32) {
    if b0.trailing_zeros() >= 2 {
        return (11, 2);
    }
    match b0 & 0x07 {
        0x02 => return (10, 3),
        0x06 => return (12, 3),
        _ => {}
    }
    match b0 & 0x0F {
        0x01 => return (0, 4),
        0x09 => return (18, 4),
        _ => {}
    }
    match b0 & 0x1F {
        0x03 => return (3, 5),
        0x07 => return (7, 5),
        0x0B => return (5, 5),
        0x0D => return (14, 5),
        0x0F => return (9, 5),
        0x13 => return (4, 5),
        0x17 => return (8, 5),
        0x1B => return (6, 5),
        0x1D => return (2, 5),
        0x1F => return (13, 5),
        _ => {}
    }
    match b0 & 0x3F {
        0x15 => return (16, 6),
        0x25 => return (17, 6),
        0x35 => return (1, 6),
        _ => {}
    }
    if (b0 & 0x7F) == 0x05 {
        (15, 7)
    } else {
        (19, 7)
    }
}

/// Exact ASTC/UASTC endpoint unquantization for trit (`is_quint=false`) and quint (`is_quint=true`)
/// ranges (verified 0/452 mismatches against Khronos Data Format Spec Tables 23.8..23.12).
#[inline]
const fn unquant_endpoint_tq(is_quint: bool, num_ebits: u32, tq: u32, bits: u32) -> u8 {
    let a = if (bits & 1) != 0 { 0x1FF_u32 } else { 0 };
    let x = bits >> 1;
    let (b, c) = if !is_quint {
        match num_ebits {
            2 => ((x << 8) | (x << 4) | (x << 2) | (x << 1), 93),
            4 => ((x << 6) | x, 22),
            _ => ((x << 4) | (x >> 4), 5),
        }
    } else if num_ebits == 3 {
        ((x << 7) | (x << 1), 26)
    } else {
        ((x << 5) | (x >> 3), 6)
    };
    let mut t = tq * c + b;
    t ^= a;
    ((a & 0x80) | (t >> 2)) as u8
}

/// Bit-replication unquantization for pure-bit UASTC endpoints (`num_ebits` in `4, 5, 8`).
#[inline]
const fn unquant_endpoint_bits(bits: u32, num_ebits: u32) -> u8 {
    match num_ebits {
        5 => ((bits << 3) | (bits >> 2)) as u8,
        4 => ((bits << 4) | bits) as u8,
        _ => bits as u8,
    }
}

/// Parsed UASTC 4x4 block with unquantized 8-bit endpoints (`lo`, `hi` per subset) and raw weights.
struct ParsedUastc {
    mode: u8,
    solid: Option<[u8; 4]>,
    solid_etc: [u8; 6], // [etc1d, etc1i, etc1s, etc1r, etc1g, etc1b]
    subsets: usize,
    dual_plane: bool,
    has_alpha: bool,
    csel: u8,
    pat: u8,
    num_wbits: u32,
    etc1f: u8,
    etc1d: u8,
    etci0: u8,
    etci1: u8,
    etcbi: Option<u8>,
    etc2t: u8,
    etc2m: u8,
    ep_lo: [[u8; 4]; 3],
    ep_hi: [[u8; 4]; 3],
    weights0: [u8; 16],
    weights1: [u8; 16],
}

fn parse_uastc_block(blk: &[u8; 16]) -> Option<ParsedUastc> {
    let mut br = BlockBits::from_block(blk);
    let (mode, mode_bits) = decode_uastc_mode(blk[0]);
    if mode >= 19 {
        return None;
    }
    br.pos = mode_bits;

    if mode == 8 {
        let r = br.read(8) as u8;
        let g = br.read(8) as u8;
        let b = br.read(8) as u8;
        let a = br.read(8) as u8;
        let etc1d = br.read(1) as u8;
        let etc1i = br.read(3) as u8;
        let etc1s = br.read(2) as u8;
        let etc1r = br.read(5) as u8;
        let etc1g = br.read(5) as u8;
        let etc1b = br.read(5) as u8;
        return Some(ParsedUastc {
            mode: 8,
            solid: Some([r, g, b, a]),
            solid_etc: [etc1d, etc1i, etc1s, etc1r, etc1g, etc1b],
            subsets: 1,
            dual_plane: false,
            has_alpha: true,
            csel: 0,
            pat: 0,
            num_wbits: 0,
            etc1f: 0,
            etc1d,
            etci0: etc1i,
            etci1: etc1i,
            etcbi: None,
            etc2t: 13,
            etc2m: 1,
            ep_lo: [[r, g, b, a]; 3],
            ep_hi: [[r, g, b, a]; 3],
            weights0: [0; 16],
            weights1: [0; 16],
        });
    }

    // Configuration fields per Khronos Table `uastc-block-configuration`.
    let _bc1h0 = br.read(1);
    let has_bc1h1 = !matches!(mode, 10..=12);
    if has_bc1h1 {
        let _bc1h1 = br.read(1);
    }
    let etc1f = br.read(1) as u8;
    let etc1d = br.read(1) as u8;
    let etci0 = br.read(3) as u8;
    let etci1 = br.read(3) as u8;
    let etcbi = if has_bc1h1 {
        Some(br.read(5) as u8)
    } else {
        None
    };
    let has_alpha = matches!(mode, 9..=17);
    let (etc2t, etc2m) = if has_alpha {
        let t = br.read(4) as u8;
        let m = br.read(4) as u8;
        if m == 0 {
            return None;
        }
        (t, m)
    } else {
        (13, 1)
    };
    let pat = match mode {
        3 => {
            let p = br.read(4) as u8;
            if p >= 11 {
                return None;
            }
            p
        }
        2 | 4 | 9 | 16 => {
            let p = br.read(5) as u8;
            if p >= 30 {
                return None;
            }
            p
        }
        7 => {
            let p = br.read(5) as u8;
            if p >= 19 {
                return None;
            }
            p
        }
        _ => 0,
    };
    let dual_plane = matches!(mode, 6 | 11 | 13 | 17);
    let csel = match mode {
        6 | 11 | 13 => br.read(2) as u8,
        17 => 3,
        _ => 0,
    };

    let num_ebits: u32 = match mode {
        0 | 12 => 6,
        1 | 5 | 13..=17 => 8,
        2 | 9..=11 => 4,
        3 => 2,
        4 | 7 => 3,
        6 | 18 => 5,
        _ => 0,
    };
    let subsets: usize = match mode {
        2 | 4 | 7 | 9 | 16 => 2,
        3 => 3,
        _ => 1,
    };
    let is_la = matches!(mode, 15..=17);
    let comps_per_subset: usize = if is_la {
        2
    } else if has_alpha {
        4
    } else {
        3
    };
    let num_ep_vals = subsets * comps_per_subset * 2;

    // Unpack optional trits (ET) or quints (EQ) in endpoint order.
    let mut tq = [0_u32; 18];
    let mut is_quint = false;
    let mut has_tq = false;
    match mode {
        0 => {
            has_tq = true;
            let et0 = br.read(8);
            let et1 = br.read(2);
            unpack_trits5(et0, &mut tq[0..5]);
            tq[5] = et1 % 3;
        }
        3 => {
            has_tq = true;
            let et0 = br.read(8);
            let et1 = br.read(8);
            let et2 = br.read(8);
            let et3 = br.read(5);
            unpack_trits5(et0, &mut tq[0..5]);
            unpack_trits5(et1, &mut tq[5..10]);
            unpack_trits5(et2, &mut tq[10..15]);
            tq[15] = et3 % 3;
            tq[16] = (et3 % 9) / 3;
            tq[17] = (et3 % 27) / 9;
        }
        10..=12 => {
            has_tq = true;
            let et0 = br.read(8);
            let et1 = br.read(5);
            unpack_trits5(et0, &mut tq[0..5]);
            tq[5] = et1 % 3;
            tq[6] = (et1 % 9) / 3;
            tq[7] = (et1 % 27) / 9;
        }
        6 => {
            has_tq = true;
            is_quint = true;
            let eq0 = br.read(7);
            let eq1 = br.read(7);
            unpack_quints3(eq0, &mut tq[0..3]);
            unpack_quints3(eq1, &mut tq[3..6]);
        }
        4 | 7 => {
            has_tq = true;
            is_quint = true;
            for g in 0..4 {
                let eq = br.read(7);
                unpack_quints3(eq, &mut tq[g * 3..g * 3 + 3]);
            }
        }
        _ => {}
    }

    // Read raw endpoint bits and unquantize into `ep_raw[0..num_ep_vals]`.
    let mut ep_raw = [0_u8; 18];
    for i in 0..num_ep_vals {
        let bits = br.read(num_ebits);
        ep_raw[i] = if has_tq {
            unquant_endpoint_tq(is_quint, num_ebits, tq[i], bits)
        } else {
            unquant_endpoint_bits(bits, num_ebits)
        };
    }

    let mut ep_lo = [[0, 0, 0, 255]; 3];
    let mut ep_hi = [[0, 0, 0, 255]; 3];
    if is_la {
        // Order: LL0, LH0, AL0, AH0 [, LL1, LH1, AL1, AH1]
        for s in 0..subsets {
            let base = s * 4;
            let ll = ep_raw[base];
            let lh = ep_raw[base + 1];
            let al = ep_raw[base + 2];
            let ah = ep_raw[base + 3];
            ep_lo[s] = [ll, ll, ll, al];
            ep_hi[s] = [lh, lh, lh, ah];
        }
    } else if has_alpha {
        // Order: RL0, RH0, GL0, GH0, BL0, BH0, AL0, AH0 [, ...]
        for s in 0..subsets {
            let base = s * 8;
            ep_lo[s] = [
                ep_raw[base],
                ep_raw[base + 2],
                ep_raw[base + 4],
                ep_raw[base + 6],
            ];
            ep_hi[s] = [
                ep_raw[base + 1],
                ep_raw[base + 3],
                ep_raw[base + 5],
                ep_raw[base + 7],
            ];
        }
    } else {
        // Order: RL0, RH0, GL0, GH0, BL0, BH0 [, ...]
        for s in 0..subsets {
            let base = s * 6;
            ep_lo[s] = [ep_raw[base], ep_raw[base + 2], ep_raw[base + 4], 255];
            ep_hi[s] = [ep_raw[base + 1], ep_raw[base + 3], ep_raw[base + 5], 255];
        }
    }

    let num_wbits: u32 = match mode {
        0 | 10 | 15 => 4,
        1 | 3 | 4 | 6 | 7 | 9 | 11 | 14 | 16 | 17 => 2,
        2 | 5 | 12 => 3,
        13 => 1,
        18 => 5,
        _ => 0,
    };

    let mut anchors = [255_u8; 3];
    match mode {
        2 | 4 | 9 | 16 => {
            let a = ANCHOR_24916[usize::from(pat)];
            anchors[0] = a[0];
            anchors[1] = a[1];
        }
        3 => {
            let a = ANCHOR_3[usize::from(pat)];
            anchors = a;
        }
        7 => {
            let a = ANCHOR_7[usize::from(pat)];
            anchors[0] = a[0];
            anchors[1] = a[1];
        }
        _ => {
            anchors[0] = 0;
        }
    }

    let mut weights0 = [0_u8; 16];
    let mut weights1 = [0_u8; 16];
    for i in 0..16_u8 {
        let is_anchor = i == anchors[0] || i == anchors[1] || i == anchors[2];
        let bits = if is_anchor { num_wbits - 1 } else { num_wbits };
        weights0[usize::from(i)] = br.read(bits) as u8;
        if dual_plane {
            weights1[usize::from(i)] = br.read(bits) as u8;
        }
    }

    Some(ParsedUastc {
        mode,
        solid: None,
        solid_etc: [0; 6],
        subsets,
        dual_plane,
        has_alpha,
        csel,
        pat,
        num_wbits,
        etc1f,
        etc1d,
        etci0,
        etci1,
        etcbi,
        etc2t,
        etc2m,
        ep_lo,
        ep_hi,
        weights0,
        weights1,
    })
}

#[inline]
const fn unpack_trits5(et: u32, dst: &mut [u32]) {
    dst[0] = et % 3;
    dst[1] = (et % 9) / 3;
    dst[2] = (et % 27) / 9;
    dst[3] = (et % 81) / 27;
    dst[4] = (et % 243) / 81;
}

#[inline]
const fn unpack_quints3(eq: u32, dst: &mut [u32]) {
    dst[0] = eq % 5;
    dst[1] = (eq % 25) / 5;
    dst[2] = (eq % 125) / 25;
}

#[inline]
const fn unquant_weight(w: u8, num_wbits: u32) -> u32 {
    let idx = w as usize;
    match num_wbits {
        1 => W1[idx & 1],
        2 => W2[idx & 3],
        3 => W3[idx & 7],
        4 => W4[idx & 15],
        _ => W5[idx & 31],
    }
}

#[inline]
const fn uastc_pixel_subset(mode: u8, pat: u8, i: usize) -> usize {
    match mode {
        2 | 4 | 9 | 16 => ((PAT_24916[pat as usize] >> i) & 1) as usize,
        7 => ((PAT_7[pat as usize] >> i) & 1) as usize,
        3 => ((PAT_3[pat as usize] >> (i * 2)) & 3) as usize,
        _ => 0,
    }
}

/// Decode one 128-bit UASTC 4x4 block into 16 RGBA8 pixels (`row-major y*4+x`).
#[must_use]
pub fn decode_uastc_block_rgba8(blk: &[u8; 16], srgb: bool) -> [[u8; 4]; 16] {
    let Some(p) = parse_uastc_block(blk) else {
        return [ERROR_COLOR; 16];
    };
    decode_parsed_uastc(&p, srgb)
}

fn decode_parsed_uastc(p: &ParsedUastc, srgb: bool) -> [[u8; 4]; 16] {
    if let Some(rgba) = p.solid {
        return [rgba; 16];
    }
    let mut out = [[0_u8; 4]; 16];
    let mut lo16 = [[0_u32; 4]; 3];
    let mut hi16 = [[0_u32; 4]; 3];
    for s in 0..p.subsets {
        for c in 0..4 {
            let l = u32::from(p.ep_lo[s][c]);
            let h = u32::from(p.ep_hi[s][c]);
            // Per Khronos spec §23.5.2.5: sRGB expands with `| 0x80` on RGB (and A), linear replicates.
            lo16[s][c] = (l << 8) | if srgb { 0x80 } else { l };
            hi16[s][c] = (h << 8) | if srgb { 0x80 } else { h };
        }
    }
    for (i, px) in out.iter_mut().enumerate() {
        let sub = uastc_pixel_subset(p.mode, p.pat, i);
        let w0 = unquant_weight(p.weights0[i], p.num_wbits);
        let w1 = if p.dual_plane {
            unquant_weight(p.weights1[i], p.num_wbits)
        } else {
            w0
        };
        for (c, dst) in px.iter_mut().enumerate() {
            let w = if p.dual_plane && c == usize::from(p.csel) {
                w1
            } else {
                w0
            };
            let v = ((lo16[sub][c] * (64 - w) + hi16[sub][c] * w + 32) >> 6) >> 8;
            *dst = v as u8;
        }
    }
    out
}

/// Decode a full UASTC 4x4 mip level into tightly packed `width * height * 4` RGBA8 bytes.
#[must_use]
pub fn decode_uastc_rgba8(bytes: &[u8], width: usize, height: usize, srgb: bool) -> Vec<u8> {
    let mut out = vec![255_u8; width * height * 4];
    let bx = width.div_ceil(4);
    let by = height.div_ceil(4);
    for ty in 0..by {
        for tx in 0..bx {
            let off = (ty * bx + tx) * 16;
            if off + 16 > bytes.len() {
                continue;
            }
            let blk: [u8; 16] = bytes[off..off + 16].try_into().unwrap_or([0; 16]);
            let pixels = decode_uastc_block_rgba8(&blk, srgb);
            scatter_4x4(&pixels, &mut out, width, height, tx * 4, ty * 4);
        }
    }
    out
}

// ---------------------------------------------------------------------------
// Direct UASTC -> BC7 Transcoder (Khronos Data Format Specification §23.6.2)
// ---------------------------------------------------------------------------

/// Compute optimal shared subset p-bit and 6-bit RGB endpoints for BC7 Mode 1.
#[inline]
fn opt_bc7_subset_pbit(lo: [u8; 3], hi: [u8; 3]) -> ([u8; 3], [u8; 3], u8) {
    let mut best_err = u32::MAX;
    let mut best_lo = [0_u8; 3];
    let mut best_hi = [0_u8; 3];
    let mut best_p = 0_u8;
    for p in 0..=1_u32 {
        let mut qlo = [0_u8; 3];
        let mut qhi = [0_u8; 3];
        let mut err = 0_u32;
        let bias = 255 * (1 - p);
        let hi_lim = 126 + p;
        for c in 0..3 {
            let vl = u32::from(lo[c]);
            let vh = u32::from(hi[c]);
            let ml = (((vl * 127 + bias) / 510) * 2 + p).min(hi_lim);
            let mh = (((vh * 127 + bias) / 510) * 2 + p).min(hi_lim);
            let sl = (ml << 1) | (ml >> 6);
            let sh = (mh << 1) | (mh >> 6);
            let dl = sl.abs_diff(vl);
            let dh = sh.abs_diff(vh);
            err += dl * dl + dh * dh;
            qlo[c] = (ml >> 1) as u8;
            qhi[c] = (mh >> 1) as u8;
        }
        if err < best_err {
            best_err = err;
            best_lo = qlo;
            best_hi = qhi;
            best_p = p as u8;
        }
    }
    (best_lo, best_hi, best_p)
}

/// Compute independent optimal endpoint p-bits for BC7 Modes 3 (`comps=3, bits=7`),
/// 6 (`comps=4, bits=7`), and 7 (`comps=4, bits=5`).
#[inline]
fn opt_bc7_endpoint_pbits(
    lo: [u8; 4],
    hi: [u8; 4],
    comps: usize,
    comp_bits: u32,
) -> ([u8; 4], [u8; 4], [u8; 2]) {
    if comp_bits == 7 {
        // Fast exact integer path for 7-bit + 1 p-bit = 8-bit full precision (BC7 Modes 3 & 6):
        // each channel has error 0 when its LSB equals p, else error 1 (exact match to float path).
        let mut odd0 = 0_u32;
        let mut odd1 = 0_u32;
        for c in 0..comps {
            odd0 += u32::from(lo[c] & 1);
            odd1 += u32::from(hi[c] & 1);
        }
        let p0 = u8::from(odd0 * 2 > comps as u32);
        let p1 = u8::from(odd1 * 2 > comps as u32);
        let mut qlo = [0_u8; 4];
        let mut qhi = [0_u8; 4];
        let add0 = 1 - p0;
        let add1 = 1 - p1;
        for c in 0..comps {
            qlo[c] = lo[c].saturating_add(add0).min(254 + p0) >> 1;
            qhi[c] = hi[c].saturating_add(add1).min(254 + p1) >> 1;
        }
        return (qlo, qhi, [p0, p1]);
    }
    let total_bits = comp_bits + 1;
    let iscalep = (1_u32 << total_bits) - 1;
    let shift = 8 - total_bits;
    let mut best_err0 = u32::MAX;
    let mut best_err1 = u32::MAX;
    let mut best_lo = [0_u8; 4];
    let mut best_hi = [0_u8; 4];
    let mut best_p = [0_u8; 2];

    for p in 0..=1_u32 {
        let mut qlo = [0_u8; 4];
        let mut qhi = [0_u8; 4];
        let mut err0 = 0_u32;
        let mut err1 = 0_u32;
        let bias = 255 * (1 - p);
        let hi_lim = iscalep - 1 + p;
        for c in 0..comps {
            let vl = u32::from(lo[c]);
            let vh = u32::from(hi[c]);
            let ml = (((vl * iscalep + bias) / 510) * 2 + p).min(hi_lim);
            let mh = (((vh * iscalep + bias) / 510) * 2 + p).min(hi_lim);
            let sl = ((ml << shift) | ((ml << shift) >> total_bits)) & 0xFF;
            let sh = ((mh << shift) | ((mh << shift) >> total_bits)) & 0xFF;
            let dl = sl.abs_diff(vl);
            let dh = sh.abs_diff(vh);
            err0 += dl * dl;
            err1 += dh * dh;
            qlo[c] = (ml >> 1) as u8;
            qhi[c] = (mh >> 1) as u8;
        }
        if err0 < best_err0 {
            best_err0 = err0;
            best_lo = qlo;
            best_p[0] = p as u8;
        }
        if err1 < best_err1 {
            best_err1 = err1;
            best_hi = qhi;
            best_p[1] = p as u8;
        }
    }
    (best_lo, best_hi, best_p)
}

/// Encode a solid RGBA8 block into lossless BC7 Mode 5 (exact for all RGBA including 0+255 mix).
pub(crate) fn encode_bc7_solid(rgba: [u8; 4]) -> [u8; 16] {
    let mut bw = BlockWriter::new();
    bw.write(1 << 5, 6); // Mode 5
    bw.write(0, 2); // rotation = 0
    for c in 0..3 {
        let v = u32::from(rgba[c]);
        let e0 = v >> 1;
        let e1 = if v < 128 && (v & 1) == 1 {
            e0 + 1
        } else if v > 127 && (v & 1) == 0 {
            e0 - 1
        } else {
            e0
        };
        bw.write(e0, 7);
        bw.write(e1, 7);
    }
    bw.write(u32::from(rgba[3]), 8);
    bw.write(u32::from(rgba[3]), 8);
    // Primary (color) indices: all 1 (weight 21); anchor 0 has 1 bit (value 1).
    bw.write(1, 1);
    for _ in 1..16 {
        bw.write(1, 2);
    }
    // Secondary (alpha) indices: all 0.
    bw.write(0, 1);
    for _ in 1..16 {
        bw.write(0, 2);
    }
    bw.finish()
}

/// Transcode one 128-bit UASTC 4x4 block directly to a 128-bit BC7 block.
#[must_use]
pub fn transcode_uastc_block_to_bc7(blk: &[u8; 16]) -> [u8; 16] {
    const W2_TO_4: [u8; 4] = [0, 5, 10, 15];
    const W3_TO_4: [u8; 8] = [0, 2, 4, 6, 9, 11, 13, 15];
    const W5_TO_4: [u8; 32] = [
        0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 6, 7, 8, 9, 9, 9, 10, 10, 11, 11, 12, 12, 13, 13,
        14, 14, 15, 15,
    ];

    let Some(p) = parse_uastc_block(blk) else {
        return encode_bc7_solid(ERROR_COLOR);
    };
    if let Some(rgba) = p.solid {
        return encode_bc7_solid(rgba);
    }

    let mut bw = BlockWriter::new();
    match p.mode {
        // BC7 Mode 6 (1 subset, RGBA 7777 + endpoint p-bits, 4-bit weights)
        0 | 5 | 10 | 12 | 14 | 15 | 18 => {
            let mut ep_lo = p.ep_lo[0];
            let mut ep_hi = p.ep_hi[0];
            let mut w4 = [0_u8; 16];
            for i in 0..16 {
                let w = usize::from(p.weights0[i]);
                w4[i] = match p.mode {
                    0 | 10 | 15 => w as u8,
                    5 | 12 => W3_TO_4[w & 7],
                    14 => W2_TO_4[w & 3],
                    _ => W5_TO_4[w & 31],
                };
            }
            if w4[0] >= 8 {
                core::mem::swap(&mut ep_lo, &mut ep_hi);
                for w in &mut w4 {
                    *w = 15 - *w;
                }
            }
            let (qlo, qhi, pbits) = opt_bc7_endpoint_pbits(ep_lo, ep_hi, 4, 7);
            bw.write(1 << 6, 7); // Mode 6
            for c in 0..4 {
                bw.write(u32::from(qlo[c]), 7);
                bw.write(u32::from(qhi[c]), 7);
            }
            bw.write(u32::from(pbits[0]), 1);
            bw.write(u32::from(pbits[1]), 1);
            bw.write(u32::from(w4[0]), 3);
            for &w in &w4[1..] {
                bw.write(u32::from(w), 4);
            }
            bw.finish()
        }
        // BC7 Mode 5 (1 subset, dual-plane, RGB7 A8, 2-bit color + 2-bit alpha weights)
        6 | 11 | 13 | 17 => {
            let rot: u32 = if p.mode == 17 {
                0
            } else {
                match p.csel {
                    0 => 1,
                    1 => 2,
                    2 => 3,
                    _ => 0,
                }
            };
            let mut ep_lo = p.ep_lo[0];
            let mut ep_hi = p.ep_hi[0];
            if rot != 0 {
                let ch = (rot - 1) as usize;
                ep_lo.swap(ch, 3);
                ep_hi.swap(ch, 3);
            }
            let mut w0 = p.weights0;
            let mut w1 = p.weights1;
            if p.mode == 13 {
                for i in 0..16 {
                    w0[i] = if w0[i] != 0 { 3 } else { 0 };
                    w1[i] = if w1[i] != 0 { 3 } else { 0 };
                }
            }
            if w0[0] >= 2 {
                for c in 0..3 {
                    core::mem::swap(&mut ep_lo[c], &mut ep_hi[c]);
                }
                for w in &mut w0 {
                    *w = 3 - *w;
                }
            }
            if w1[0] >= 2 {
                core::mem::swap(&mut ep_lo[3], &mut ep_hi[3]);
                for w in &mut w1 {
                    *w = 3 - *w;
                }
            }
            bw.write(1 << 5, 6); // Mode 5
            bw.write(rot, 2);
            for c in 0..3 {
                let q0 = (u32::from(ep_lo[c]) * 127 + 127) / 255;
                let q1 = (u32::from(ep_hi[c]) * 127 + 127) / 255;
                bw.write(q0, 7);
                bw.write(q1, 7);
            }
            bw.write(u32::from(ep_lo[3]), 8);
            bw.write(u32::from(ep_hi[3]), 8);
            bw.write(u32::from(w0[0]), 1);
            for &w in &w0[1..] {
                bw.write(u32::from(w), 2);
            }
            bw.write(u32::from(w1[0]), 1);
            for &w in &w1[1..] {
                bw.write(u32::from(w), 2);
            }
            bw.finish()
        }
        // BC7 Mode 1 (2 subsets, RGB6 + subset p-bits, 3-bit weights)
        2 => {
            let (bc7_part, order) = UASTC_BC7_24916[usize::from(p.pat)];
            let mut ep_lo = [
                p.ep_lo[usize::from(order[0])],
                p.ep_lo[usize::from(order[1])],
            ];
            let mut ep_hi = [
                p.ep_hi[usize::from(order[0])],
                p.ep_hi[usize::from(order[1])],
            ];
            let mut w = p.weights0;
            let pmask = BC7_P2[usize::from(bc7_part)];
            let anchor1 = usize::from(BC7_ANCHOR_2[usize::from(bc7_part)]);
            if w[0] >= 4 {
                core::mem::swap(&mut ep_lo[0], &mut ep_hi[0]);
                for i in 0..16 {
                    if ((pmask >> i) & 1) == 0 {
                        w[i] = 7 - w[i];
                    }
                }
            }
            if w[anchor1] >= 4 {
                core::mem::swap(&mut ep_lo[1], &mut ep_hi[1]);
                for i in 0..16 {
                    if ((pmask >> i) & 1) == 1 {
                        w[i] = 7 - w[i];
                    }
                }
            }
            let (q0l, q0h, pb0) = opt_bc7_subset_pbit(
                [ep_lo[0][0], ep_lo[0][1], ep_lo[0][2]],
                [ep_hi[0][0], ep_hi[0][1], ep_hi[0][2]],
            );
            let (q1l, q1h, pb1) = opt_bc7_subset_pbit(
                [ep_lo[1][0], ep_lo[1][1], ep_lo[1][2]],
                [ep_hi[1][0], ep_hi[1][1], ep_hi[1][2]],
            );
            bw.write(1 << 1, 2); // Mode 1
            bw.write(u32::from(bc7_part), 6);
            for c in 0..3 {
                bw.write(u32::from(q0l[c]), 6);
                bw.write(u32::from(q0h[c]), 6);
                bw.write(u32::from(q1l[c]), 6);
                bw.write(u32::from(q1h[c]), 6);
            }
            bw.write(u32::from(pb0), 1);
            bw.write(u32::from(pb1), 1);
            for i in 0..16 {
                let bits = if i == 0 || i == anchor1 { 2 } else { 3 };
                bw.write(u32::from(w[i]), bits);
            }
            bw.finish()
        }
        // BC7 Mode 3 (2 subsets, RGB7 + endpoint p-bits, 2-bit weights)
        1 | 4 => {
            let (bc7_part, order) = if p.mode == 1 {
                (0_u8, [0_u8, 0_u8])
            } else {
                UASTC_BC7_24916[usize::from(p.pat)]
            };
            let mut ep_lo = [
                p.ep_lo[usize::from(order[0])],
                p.ep_lo[usize::from(order[1])],
            ];
            let mut ep_hi = [
                p.ep_hi[usize::from(order[0])],
                p.ep_hi[usize::from(order[1])],
            ];
            let mut w = p.weights0;
            let pmask = BC7_P2[usize::from(bc7_part)];
            let anchor1 = usize::from(BC7_ANCHOR_2[usize::from(bc7_part)]);
            if w[0] >= 2 {
                core::mem::swap(&mut ep_lo[0], &mut ep_hi[0]);
                for i in 0..16 {
                    if ((pmask >> i) & 1) == 0 {
                        w[i] = 3 - w[i];
                    }
                }
            }
            if w[anchor1] >= 2 {
                core::mem::swap(&mut ep_lo[1], &mut ep_hi[1]);
                for i in 0..16 {
                    if ((pmask >> i) & 1) == 1 {
                        w[i] = 3 - w[i];
                    }
                }
            }
            let (q0l, q0h, pb0) = opt_bc7_endpoint_pbits(ep_lo[0], ep_hi[0], 3, 7);
            let (q1l, q1h, pb1) = opt_bc7_endpoint_pbits(ep_lo[1], ep_hi[1], 3, 7);
            bw.write(1 << 3, 4); // Mode 3
            bw.write(u32::from(bc7_part), 6);
            for c in 0..3 {
                bw.write(u32::from(q0l[c]), 7);
                bw.write(u32::from(q0h[c]), 7);
                bw.write(u32::from(q1l[c]), 7);
                bw.write(u32::from(q1h[c]), 7);
            }
            bw.write(u32::from(pb0[0]), 1);
            bw.write(u32::from(pb0[1]), 1);
            bw.write(u32::from(pb1[0]), 1);
            bw.write(u32::from(pb1[1]), 1);
            for i in 0..16 {
                let bits = if i == 0 || i == anchor1 { 1 } else { 2 };
                bw.write(u32::from(w[i]), bits);
            }
            bw.finish()
        }
        // BC7 Mode 2 (3 subsets, RGB5, no p-bits, 2-bit weights)
        3 | 7 => {
            let (bc7_part, order) = if p.mode == 3 {
                UASTC_BC7_3[usize::from(p.pat)]
            } else {
                UASTC_BC7_7[usize::from(p.pat)]
            };
            let mut ep_lo = [
                p.ep_lo[usize::from(order[0])],
                p.ep_lo[usize::from(order[1])],
                p.ep_lo[usize::from(order[2])],
            ];
            let mut ep_hi = [
                p.ep_hi[usize::from(order[0])],
                p.ep_hi[usize::from(order[1])],
                p.ep_hi[usize::from(order[2])],
            ];
            let mut w = p.weights0;
            let pmask = BC7_P3[usize::from(bc7_part)];
            let a1 = usize::from(BC7_ANCHOR_3_2[usize::from(bc7_part)]);
            let a2 = usize::from(BC7_ANCHOR_3_3[usize::from(bc7_part)]);
            let anchors = [0usize, a1, a2];
            for s in 0..3 {
                if w[anchors[s]] >= 2 {
                    core::mem::swap(&mut ep_lo[s], &mut ep_hi[s]);
                    for i in 0..16 {
                        if ((pmask >> (i * 2)) & 3) as usize == s {
                            w[i] = 3 - w[i];
                        }
                    }
                }
            }
            bw.write(1 << 2, 3); // Mode 2
            bw.write(u32::from(bc7_part), 6);
            for c in 0..3 {
                for s in 0..3 {
                    bw.write((u32::from(ep_lo[s][c]) * 31 + 127) / 255, 5);
                    bw.write((u32::from(ep_hi[s][c]) * 31 + 127) / 255, 5);
                }
            }
            for i in 0..16 {
                let bits = if i == 0 || i == a1 || i == a2 { 1 } else { 2 };
                bw.write(u32::from(w[i]), bits);
            }
            bw.finish()
        }
        // BC7 Mode 7 (2 subsets, RGBA5555 + endpoint p-bits, 2-bit weights)
        9 | 16 => {
            let (bc7_part, order) = UASTC_BC7_24916[usize::from(p.pat)];
            let mut ep_lo = [
                p.ep_lo[usize::from(order[0])],
                p.ep_lo[usize::from(order[1])],
            ];
            let mut ep_hi = [
                p.ep_hi[usize::from(order[0])],
                p.ep_hi[usize::from(order[1])],
            ];
            let mut w = p.weights0;
            let pmask = BC7_P2[usize::from(bc7_part)];
            let anchor1 = usize::from(BC7_ANCHOR_2[usize::from(bc7_part)]);
            if w[0] >= 2 {
                core::mem::swap(&mut ep_lo[0], &mut ep_hi[0]);
                for i in 0..16 {
                    if ((pmask >> i) & 1) == 0 {
                        w[i] = 3 - w[i];
                    }
                }
            }
            if w[anchor1] >= 2 {
                core::mem::swap(&mut ep_lo[1], &mut ep_hi[1]);
                for i in 0..16 {
                    if ((pmask >> i) & 1) == 1 {
                        w[i] = 3 - w[i];
                    }
                }
            }
            let (q0l, q0h, pb0) = opt_bc7_endpoint_pbits(ep_lo[0], ep_hi[0], 4, 5);
            let (q1l, q1h, pb1) = opt_bc7_endpoint_pbits(ep_lo[1], ep_hi[1], 4, 5);
            bw.write(1 << 7, 8); // Mode 7
            bw.write(u32::from(bc7_part), 6);
            for c in 0..4 {
                bw.write(u32::from(q0l[c]), 5);
                bw.write(u32::from(q0h[c]), 5);
                bw.write(u32::from(q1l[c]), 5);
                bw.write(u32::from(q1h[c]), 5);
            }
            bw.write(u32::from(pb0[0]), 1);
            bw.write(u32::from(pb0[1]), 1);
            bw.write(u32::from(pb1[0]), 1);
            bw.write(u32::from(pb1[1]), 1);
            for i in 0..16 {
                let bits = if i == 0 || i == anchor1 { 1 } else { 2 };
                bw.write(u32::from(w[i]), bits);
            }
            bw.finish()
        }
        _ => encode_bc7_solid(ERROR_COLOR),
    }
}

/// Transcode a full UASTC 4x4 mip level directly into BC7 4x4 blocks (`16 B/block`).
#[must_use]
pub fn transcode_uastc_to_bc7(bytes: &[u8], width: u32, height: u32) -> Vec<u8> {
    let bx = width.max(1).div_ceil(4) as usize;
    let by = height.max(1).div_ceil(4) as usize;
    let total = bx * by;
    let mut out = vec![0_u8; total * 16];
    for i in 0..total {
        let off = i * 16;
        if off + 16 > bytes.len() {
            break;
        }
        let blk: [u8; 16] = bytes[off..off + 16].try_into().unwrap_or([0; 16]);
        let bc7 = transcode_uastc_block_to_bc7(&blk);
        out[off..off + 16].copy_from_slice(&bc7);
    }
    out
}

// ---------------------------------------------------------------------------
// Direct UASTC -> ETC2 RGB8 / RGBA8 Transcoder (Khronos Spec §23.6.3)
// ---------------------------------------------------------------------------

fn apply_etcbi(block_color: &mut [u8; 3], subblock: usize, limit: i32, bias: u8) {
    const DIVS: [i32; 3] = [1, 3, 9];
    for (c, col) in block_color.iter_mut().enumerate() {
        let sb = subblock != 0;
        let delta: i32 = match bias {
            2 => -i32::from(!sb && c == 0),
            5 => -i32::from(!sb && c == 1),
            6 => -i32::from(!sb && c == 2),
            7 => i32::from(!sb && c == 0),
            11 => i32::from(!sb && c == 1),
            15 => i32::from(!sb && c == 2),
            18 => -i32::from(sb && c == 0),
            19 => -i32::from(sb && c == 1),
            20 => -i32::from(sb && c == 2),
            21 => i32::from(sb && c == 0),
            24 => i32::from(sb && c == 1),
            8 => i32::from(sb && c == 2),
            10 => -2,
            27 => -i32::from(!sb),
            28 => {
                if sb {
                    -1
                } else {
                    1
                }
            }
            29 => i32::from(sb),
            30 => -i32::from(sb),
            31 => i32::from(!sb),
            _ => ((i32::from(bias) / DIVS[c]) % 3) - 1,
        };
        let mut v = i32::from(*col);
        if v == 0 {
            v = if delta == -2 { 3 } else { delta + 1 };
        } else if v == limit {
            v += delta - 1;
        } else {
            v += delta;
            if v < 0 || v > limit {
                v = (v - delta) - delta;
            }
        }
        *col = v.clamp(0, limit) as u8;
    }
}

/// Encode 16 RGBA8 pixels into an 8-byte ETC2 EAC Alpha block using hinted `(table, mult)`.
pub(crate) fn encode_eac_alpha_block(alphas: &[u8; 16], table: u8, mult: u8) -> [u8; 8] {
    let mut mn = 255_u8;
    let mut mx = 0_u8;
    for &a in alphas {
        mn = mn.min(a);
        mx = mx.max(a);
    }
    if mn == mx {
        // Constant alpha: base = mn, mult = 1, table = 13, all pixel indices = 4 (modifier 0).
        let mut word = (u64::from(mn) << 56) | (1_u64 << 52) | (13_u64 << 48);
        for etc_idx in 0..16_u32 {
            word |= 4_u64 << (45 - etc_idx * 3);
        }
        return word.to_be_bytes();
    }
    let tbl = usize::from(table & 15);
    let m = i32::from(mult.clamp(1, 15));
    #[allow(clippy::cast_sign_loss)]
    let base = (f32::from(mn) + f32::from(mx - mn) * EAC_ALPHA_CENTER[tbl])
        .round()
        .clamp(0.0, 255.0) as i32;
    let mut pal = [0_i32; 8];
    for k in 0..8 {
        pal[k] = (base + EAC_ALPHA_MOD[tbl][k] * m).clamp(0, 255);
    }
    let mut word =
        (u64::from(base as u8) << 56) | (u64::from(m as u8) << 52) | (u64::from(tbl as u8) << 48);
    // EAC alpha pixel order is column-major `etc_idx = x * 4 + y`, MSB-first (`a` at bits 47..45).
    for x in 0..4_usize {
        for y in 0..4_usize {
            let a = i32::from(alphas[y * 4 + x]);
            let mut best_k = 0_u64;
            let mut best_d = i32::MAX;
            for (k, &pv) in pal.iter().enumerate() {
                let d = (a - pv).abs();
                if d < best_d {
                    best_d = d;
                    best_k = k as u64;
                }
            }
            let etc_idx = (x * 4 + y) as u32;
            word |= best_k << (45 - etc_idx * 3);
        }
    }
    word.to_be_bytes()
}

fn transcode_uastc_block_to_etc1(p: &ParsedUastc, pixels: &[[u8; 4]; 16], srgb: bool) -> [u8; 8] {
    const SEL_TO_ETC1_BITS: [(u32, u32); 4] = [(1, 1), (1, 0), (0, 0), (0, 1)];
    if p.solid.is_some() {
        let [etc1d, etc1i, etc1s, etc1r, etc1g, etc1b] = p.solid_etc;
        let hi: u32 = if etc1d != 0 {
            (u32::from(etc1r & 31) << 27)
                | (u32::from(etc1g & 31) << 19)
                | (u32::from(etc1b & 31) << 11)
                | (u32::from(etc1i & 7) << 5)
                | (u32::from(etc1i & 7) << 2)
                | (1 << 1)
        } else {
            let r4 = u32::from(etc1r & 15);
            let g4 = u32::from(etc1g & 15);
            let b4 = u32::from(etc1b & 15);
            (r4 << 28)
                | (r4 << 24)
                | (g4 << 20)
                | (g4 << 16)
                | (b4 << 12)
                | (b4 << 8)
                | (u32::from(etc1i & 7) << 5)
                | (u32::from(etc1i & 7) << 2)
        };
        let (msb, lsb) = SEL_TO_ETC1_BITS[usize::from(etc1s & 3)];
        let lo: u32 =
            (if msb != 0 { 0xFFFF_0000 } else { 0 }) | (if lsb != 0 { 0x0000_FFFF } else { 0 });
        return ((u64::from(hi) << 32) | u64::from(lo)).to_be_bytes();
    }

    let flip = p.etc1f != 0;
    let diff = p.etc1d != 0;
    let mut sum = [[0_u32; 3]; 2];
    for y in 0..4_usize {
        for x in 0..4_usize {
            let sb = usize::from(if flip { y >= 2 } else { x >= 2 });
            let px = pixels[y * 4 + x];
            sum[sb][0] += u32::from(px[0]);
            sum[sb][1] += u32::from(px[1]);
            sum[sb][2] += u32::from(px[2]);
        }
    }

    let (hi, base8) = if diff {
        let mut c0 = [
            ((sum[0][0] * 31 + 1020) / (8 * 255)) as u8,
            ((sum[0][1] * 31 + 1020) / (8 * 255)) as u8,
            ((sum[0][2] * 31 + 1020) / (8 * 255)) as u8,
        ];
        let mut c1 = [
            ((sum[1][0] * 31 + 1020) / (8 * 255)) as u8,
            ((sum[1][1] * 31 + 1020) / (8 * 255)) as u8,
            ((sum[1][2] * 31 + 1020) / (8 * 255)) as u8,
        ];
        if let Some(bias) = p.etcbi {
            apply_etcbi(&mut c0, 0, 31, bias);
            apply_etcbi(&mut c1, 1, 31, bias);
        }
        let mut d = [0_i32; 3];
        let mut c1_clamped = [0_u8; 3];
        for ch in 0..3 {
            d[ch] = (i32::from(c1[ch]) - i32::from(c0[ch])).clamp(-4, 3);
            c1_clamped[ch] = (i32::from(c0[ch]) + d[ch]).clamp(0, 31) as u8;
        }
        let hi = (u32::from(c0[0]) << 27)
            | ((d[0] as u32 & 7) << 24)
            | (u32::from(c0[1]) << 19)
            | ((d[1] as u32 & 7) << 16)
            | (u32::from(c0[2]) << 11)
            | ((d[2] as u32 & 7) << 8)
            | (u32::from(p.etci0 & 7) << 5)
            | (u32::from(p.etci1 & 7) << 2)
            | (1 << 1)
            | u32::from(flip);
        let b0 = [
            (c0[0] << 3) | (c0[0] >> 2),
            (c0[1] << 3) | (c0[1] >> 2),
            (c0[2] << 3) | (c0[2] >> 2),
        ];
        let b1 = [
            (c1_clamped[0] << 3) | (c1_clamped[0] >> 2),
            (c1_clamped[1] << 3) | (c1_clamped[1] >> 2),
            (c1_clamped[2] << 3) | (c1_clamped[2] >> 2),
        ];
        (hi, [b0, b1])
    } else {
        let mut c0 = [
            ((sum[0][0] * 15 + 1020) / (8 * 255)) as u8,
            ((sum[0][1] * 15 + 1020) / (8 * 255)) as u8,
            ((sum[0][2] * 15 + 1020) / (8 * 255)) as u8,
        ];
        let mut c1 = [
            ((sum[1][0] * 15 + 1020) / (8 * 255)) as u8,
            ((sum[1][1] * 15 + 1020) / (8 * 255)) as u8,
            ((sum[1][2] * 15 + 1020) / (8 * 255)) as u8,
        ];
        if let Some(bias) = p.etcbi {
            apply_etcbi(&mut c0, 0, 15, bias);
            apply_etcbi(&mut c1, 1, 15, bias);
        }
        let hi = (u32::from(c0[0]) << 28)
            | (u32::from(c1[0]) << 24)
            | (u32::from(c0[1]) << 20)
            | (u32::from(c1[1]) << 16)
            | (u32::from(c0[2]) << 12)
            | (u32::from(c1[2]) << 8)
            | (u32::from(p.etci0 & 7) << 5)
            | (u32::from(p.etci1 & 7) << 2)
            | u32::from(flip);
        let b0 = [
            (c0[0] << 4) | c0[0],
            (c0[1] << 4) | c0[1],
            (c0[2] << 4) | c0[2],
        ];
        let b1 = [
            (c1[0] << 4) | c1[0],
            (c1[1] << 4) | c1[1],
            (c1[2] << 4) | c1[2],
        ];
        (hi, [b0, b1])
    };

    let intens = [usize::from(p.etci0 & 7), usize::from(p.etci1 & 7)];
    let mut pals = [[[0_i32; 3]; 4]; 2];
    for sb in 0..2 {
        for k in 0..4 {
            let m = ETC1_MOD[intens[sb]][k];
            for ch in 0..3 {
                pals[sb][k][ch] = (i32::from(base8[sb][ch]) + m).clamp(0, 255);
            }
        }
    }
    let (wr, wg, wb) = if srgb { (2, 4, 1) } else { (1, 1, 1) };
    let mut lo = 0_u32;
    for x in 0..4_usize {
        for y in 0..4_usize {
            let sb = usize::from(if flip { y >= 2 } else { x >= 2 });
            let px = pixels[y * 4 + x];
            let mut best_k = 0;
            let mut best_e = i32::MAX;
            for (k, pal) in pals[sb].iter().enumerate() {
                let dr = i32::from(px[0]) - pal[0];
                let dg = i32::from(px[1]) - pal[1];
                let db = i32::from(px[2]) - pal[2];
                let e = wr * dr * dr + wg * dg * dg + wb * db * db;
                if e < best_e {
                    best_e = e;
                    best_k = k;
                }
            }
            let (msb, lsb) = SEL_TO_ETC1_BITS[best_k];
            let etc_idx = (x * 4 + y) as u32;
            lo |= (msb << (16 + etc_idx)) | (lsb << etc_idx);
        }
    }
    ((u64::from(hi) << 32) | u64::from(lo)).to_be_bytes()
}

/// Transcode a full UASTC 4x4 mip level into ETC2 RGB8 (`8 B/block`) or ETC2 RGBA8 (`16 B/block`).
#[must_use]
pub fn transcode_uastc_to_etc2(
    bytes: &[u8],
    width: u32,
    height: u32,
    srgb: bool,
    with_alpha: bool,
) -> Vec<u8> {
    let bx = width.max(1).div_ceil(4) as usize;
    let by = height.max(1).div_ceil(4) as usize;
    let total = bx * by;
    let stride = if with_alpha { 16 } else { 8 };
    let mut out = vec![0_u8; total * stride];
    for i in 0..total {
        let src_off = i * 16;
        if src_off + 16 > bytes.len() {
            break;
        }
        let blk: [u8; 16] = bytes[src_off..src_off + 16].try_into().unwrap_or([0; 16]);
        let dst_off = i * stride;
        if let Some(p) = parse_uastc_block(&blk) {
            let pixels = decode_parsed_uastc(&p, srgb);
            let rgb_blk = transcode_uastc_block_to_etc1(&p, &pixels, srgb);
            if with_alpha {
                let mut alphas = [255_u8; 16];
                if p.has_alpha {
                    for (k, px) in pixels.iter().enumerate() {
                        alphas[k] = px[3];
                    }
                }
                let alpha_blk = encode_eac_alpha_block(&alphas, p.etc2t, p.etc2m);
                out[dst_off..dst_off + 8].copy_from_slice(&alpha_blk);
                out[dst_off + 8..dst_off + 16].copy_from_slice(&rgb_blk);
            } else {
                out[dst_off..dst_off + 8].copy_from_slice(&rgb_blk);
            }
        }
    }
    out
}

// ---------------------------------------------------------------------------
// Fast High-Quality BC1 / BC3 Encoders (shared by UASTC and ETC1S fallback)
// ---------------------------------------------------------------------------

#[inline]
fn pack_rgb565(r: u8, g: u8, b: u8) -> u16 {
    let r5 = ((u16::from(r) * 31 + 127) / 255) & 31;
    let g6 = ((u16::from(g) * 63 + 127) / 255) & 63;
    let b5 = ((u16::from(b) * 31 + 127) / 255) & 31;
    (r5 << 11) | (g6 << 5) | b5
}

#[inline]
const fn unpack_rgb565(v: u16) -> [i32; 3] {
    let r = ((v >> 11) & 31) as i32;
    let g = ((v >> 5) & 63) as i32;
    let b = (v & 31) as i32;
    [
        (r << 3) | (r >> 2),
        (g << 2) | (g >> 4),
        (b << 3) | (b >> 2),
    ]
}

/// Encode 16 RGBA8 pixels to an 8-byte opaque BC1 block (4-color mode, bbox + inset + projection).
pub(crate) fn encode_bc1_block(pixels: &[[u8; 4]; 16]) -> [u8; 8] {
    let mut mn = [255_u8; 3];
    let mut mx = [0_u8; 3];
    for px in pixels {
        for c in 0..3 {
            mn[c] = mn[c].min(px[c]);
            mx[c] = mx[c].max(px[c]);
        }
    }
    // Find farthest pair along dominant axis for cleaner color-line fit than raw AABB corners.
    let dr = i32::from(mx[0] - mn[0]);
    let dg = i32::from(mx[1] - mn[1]);
    let db = i32::from(mx[2] - mn[2]);
    let mut lo_px = mn;
    let mut hi_px = mx;
    if dr > 0 || dg > 0 || db > 0 {
        // Pick principal axis as max-variance diagonal from AABB.
        let mut best_lo = i32::MAX;
        let mut best_hi = i32::MIN;
        for px in pixels {
            let dot = i32::from(px[0]) * dr + i32::from(px[1]) * dg + i32::from(px[2]) * db;
            if dot < best_lo {
                best_lo = dot;
                lo_px = [px[0], px[1], px[2]];
            }
            if dot > best_hi {
                best_hi = dot;
                hi_px = [px[0], px[1], px[2]];
            }
        }
    }
    let mut c0 = pack_rgb565(hi_px[0], hi_px[1], hi_px[2]);
    let mut c1 = pack_rgb565(lo_px[0], lo_px[1], lo_px[2]);
    if c0 < c1 {
        core::mem::swap(&mut c0, &mut c1);
    }
    if c0 == c1 {
        let mut out = [0_u8; 8];
        out[0..2].copy_from_slice(&c0.to_le_bytes());
        out[2..4].copy_from_slice(&c1.to_le_bytes());
        return out;
    }
    let p0 = unpack_rgb565(c0);
    let p1 = unpack_rgb565(c1);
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
    let mut indices = 0_u32;
    for (i, px) in pixels.iter().enumerate() {
        let mut best_k = 0_u32;
        let mut best_e = i32::MAX;
        for (k, pv) in pal.iter().enumerate() {
            let er = i32::from(px[0]) - pv[0];
            let eg = i32::from(px[1]) - pv[1];
            let eb = i32::from(px[2]) - pv[2];
            let e = er * er + eg * eg + eb * eb;
            if e < best_e {
                best_e = e;
                best_k = k as u32;
            }
        }
        indices |= best_k << (i * 2);
    }
    let mut out = [0_u8; 8];
    out[0..2].copy_from_slice(&c0.to_le_bytes());
    out[2..4].copy_from_slice(&c1.to_le_bytes());
    out[4..8].copy_from_slice(&indices.to_le_bytes());
    out
}

/// Encode 16 alpha values to an 8-byte BC4 / BC3-alpha block.
pub(crate) fn encode_bc4_alpha_block(alphas: &[u8; 16]) -> [u8; 8] {
    let mut mn = 255_u8;
    let mut mx = 0_u8;
    for &a in alphas {
        mn = mn.min(a);
        mx = mx.max(a);
    }
    if mn == mx {
        return [mx, mx, 0, 0, 0, 0, 0, 0];
    }
    let a0 = mx;
    let a1 = mn;
    let mut pal = [0_i32; 8];
    pal[0] = i32::from(a0);
    pal[1] = i32::from(a1);
    for k in 1..=6_i32 {
        pal[k as usize + 1] = ((7 - k) * pal[0] + k * pal[1] + 3) / 7;
    }
    let mut bits = 0_u64;
    for (i, &a) in alphas.iter().enumerate() {
        let ai = i32::from(a);
        let mut best_k = 0_u64;
        let mut best_d = i32::MAX;
        for (k, &pv) in pal.iter().enumerate() {
            let d = (ai - pv).abs();
            if d < best_d {
                best_d = d;
                best_k = k as u64;
            }
        }
        bits |= best_k << (i * 3);
    }
    let mut out = [0_u8; 8];
    out[0] = a0;
    out[1] = a1;
    for b in 0..6 {
        out[2 + b] = ((bits >> (b * 8)) & 0xFF) as u8;
    }
    out
}

/// Transcode a full UASTC 4x4 mip level into BC1 (`8 B/block`) or BC3 (`16 B/block`).
#[must_use]
pub fn transcode_uastc_to_bc1_or_bc3(
    bytes: &[u8],
    width: u32,
    height: u32,
    srgb: bool,
    with_alpha: bool,
) -> Vec<u8> {
    let bx = width.max(1).div_ceil(4) as usize;
    let by = height.max(1).div_ceil(4) as usize;
    let total = bx * by;
    let stride = if with_alpha { 16 } else { 8 };
    let mut out = vec![0_u8; total * stride];
    for i in 0..total {
        let src_off = i * 16;
        if src_off + 16 > bytes.len() {
            break;
        }
        let blk: [u8; 16] = bytes[src_off..src_off + 16].try_into().unwrap_or([0; 16]);
        let pixels = decode_uastc_block_rgba8(&blk, srgb);
        let rgb = encode_bc1_block(&pixels);
        let dst_off = i * stride;
        if with_alpha {
            let mut alphas = [255_u8; 16];
            for (k, px) in pixels.iter().enumerate() {
                alphas[k] = px[3];
            }
            out[dst_off..dst_off + 8].copy_from_slice(&encode_bc4_alpha_block(&alphas));
            out[dst_off + 8..dst_off + 16].copy_from_slice(&rgb);
        } else {
            out[dst_off..dst_off + 8].copy_from_slice(&rgb);
        }
    }
    out
}

// ---------------------------------------------------------------------------
// Complete 8-Mode BC7 Software Decoder (for fallback + transcoder verification)
// ---------------------------------------------------------------------------

#[inline]
const fn bc7_interp(e0: u32, e1: u32, w: u32) -> u8 {
    (((64 - w) * e0 + w * e1 + 32) >> 6) as u8
}

/// Decode any valid BC7 block (all 8 modes `0..=7`) into 16 RGBA8 pixels.
#[must_use]
pub fn decode_bc7_block_rgba8(blk: &[u8; 16]) -> [[u8; 4]; 16] {
    let mut br = BlockBits::from_block(blk);
    let mode = br.lo.trailing_zeros();
    if mode > 7 {
        return [[0, 0, 0, 0]; 16];
    }
    br.pos = mode + 1;

    let (ns, pbits_len, rot_len, idx_sel_len, cb, ab, epb, spb, ib0, ib1) = match mode {
        0 => (
            3usize, 4u32, 0u32, 0u32, 4u32, 0u32, true, false, 3u32, 0u32,
        ),
        1 => (2, 6, 0, 0, 6, 0, false, true, 3, 0),
        2 => (3, 6, 0, 0, 5, 0, false, false, 2, 0),
        3 => (2, 6, 0, 0, 7, 0, true, false, 2, 0),
        4 => (1, 0, 2, 1, 5, 6, false, false, 2, 3),
        5 => (1, 0, 2, 0, 7, 8, false, false, 2, 2),
        6 => (1, 0, 0, 0, 7, 7, true, false, 4, 0),
        _ => (2, 6, 0, 0, 5, 5, true, false, 2, 0),
    };

    let part = br.read(pbits_len) as usize;
    let rot = br.read(rot_len);
    let idx_sel = br.read(idx_sel_len);

    let mut raw_ep = [[0_u32; 4]; 6];
    for ch in 0..3 {
        for s in 0..(ns * 2) {
            raw_ep[s][ch] = br.read(cb);
        }
    }
    if ab > 0 {
        for s in 0..(ns * 2) {
            raw_ep[s][3] = br.read(ab);
        }
    }
    let mut pbits = [0_u32; 6];
    if epb {
        for p in pbits.iter_mut().take(ns * 2) {
            *p = br.read(1);
        }
    } else if spb {
        for s in 0..ns {
            let p = br.read(1);
            pbits[s * 2] = p;
            pbits[s * 2 + 1] = p;
        }
    }

    let mut ep = [[0_u32; 4]; 6];
    let has_p = epb || spb;
    let c_tot = cb + u32::from(has_p);
    let a_tot = ab + u32::from(has_p && ab > 0);
    for s in 0..(ns * 2) {
        for ch in 0..3 {
            let v = if has_p {
                (raw_ep[s][ch] << 1) | pbits[s]
            } else {
                raw_ep[s][ch]
            };
            ep[s][ch] = (v << (8 - c_tot)) | (v >> (2 * c_tot - 8));
        }
        ep[s][3] = if ab == 0 {
            255
        } else {
            let v = if has_p {
                (raw_ep[s][3] << 1) | pbits[s]
            } else {
                raw_ep[s][3]
            };
            (v << (8 - a_tot)) | (v >> (2 * a_tot - 8))
        };
    }

    let a1 = match ns {
        2 => usize::from(BC7_ANCHOR_2[part & 63]),
        3 => usize::from(BC7_ANCHOR_3_2[part & 63]),
        _ => 255,
    };
    let a2 = if ns == 3 {
        usize::from(BC7_ANCHOR_3_3[part & 63])
    } else {
        255
    };

    let mut idx0 = [0_usize; 16];
    for (i, dst) in idx0.iter_mut().enumerate() {
        let bits = if i == 0 || i == a1 || i == a2 {
            ib0 - 1
        } else {
            ib0
        };
        *dst = br.read(bits) as usize;
    }
    let mut idx1 = [0_usize; 16];
    if ib1 > 0 {
        for (i, dst) in idx1.iter_mut().enumerate() {
            let bits = if i == 0 { ib1 - 1 } else { ib1 };
            *dst = br.read(bits) as usize;
        }
    }

    let wtab = |bits: u32, idx: usize| -> u32 {
        match bits {
            2 => BC7_W2[idx & 3],
            3 => BC7_W3[idx & 7],
            _ => BC7_W4[idx & 15],
        }
    };

    let mut out = [[0_u8; 4]; 16];
    for (i, px) in out.iter_mut().enumerate() {
        let sub = match ns {
            2 => ((BC7_P2[part & 63] >> i) & 1) as usize,
            3 => ((BC7_P3[part & 63] >> (i * 2)) & 3) as usize,
            _ => 0,
        };
        let e0 = ep[sub * 2];
        let e1 = ep[sub * 2 + 1];
        let (wc, wa) = if ib1 == 0 {
            let w = wtab(ib0, idx0[i]);
            (w, w)
        } else if idx_sel == 0 {
            (wtab(ib0, idx0[i]), wtab(ib1, idx1[i]))
        } else {
            (wtab(ib1, idx1[i]), wtab(ib0, idx0[i]))
        };
        px[0] = bc7_interp(e0[0], e1[0], wc);
        px[1] = bc7_interp(e0[1], e1[1], wc);
        px[2] = bc7_interp(e0[2], e1[2], wc);
        px[3] = bc7_interp(e0[3], e1[3], wa);
        match rot {
            1 => px.swap(0, 3),
            2 => px.swap(1, 3),
            3 => px.swap(2, 3),
            _ => {}
        }
    }
    out
}

/// Decode a full BC7 mip level into RGBA8 pixels (all 8 BC7 modes).
#[must_use]
pub fn decode_bc7_rgba8(bytes: &[u8], width: usize, height: usize) -> Vec<u8> {
    let mut out = vec![255_u8; width * height * 4];
    let bx = width.div_ceil(4);
    let by = height.div_ceil(4);
    for ty in 0..by {
        for tx in 0..bx {
            let off = (ty * bx + tx) * 16;
            if off + 16 > bytes.len() {
                continue;
            }
            let blk: [u8; 16] = bytes[off..off + 16].try_into().unwrap_or([0; 16]);
            let pixels = decode_bc7_block_rgba8(&blk);
            scatter_4x4(&pixels, &mut out, width, height, tx * 4, ty * 4);
        }
    }
    out
}

pub(crate) fn scatter_4x4(
    block: &[[u8; 4]; 16],
    out: &mut [u8],
    w: usize,
    h: usize,
    ox: usize,
    oy: usize,
) {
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
