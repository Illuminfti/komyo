//! Pure safe-Rust `EXT_meshopt_compression` decoder matching the `meshoptimizer` v0/v1 wire format.
//!
//! Zero external crates, zero unsafe code, and GPU-independent so `src/glb/` can decode
//! meshopt-compressed vertex buffers, triangle index buffers, index sequences, and
//! post-filters (`OCTAHEDRAL`, `QUATERNION`, `EXPONENTIAL`, `COLOR`) natively on both
//! native and `WebAssembly` targets.

use anyhow::{Context, Result, bail, ensure};

const VERTEX_HEADER: u8 = 0xA0;
const INDEX_HEADER: u8 = 0xE0;
const SEQUENCE_HEADER: u8 = 0xD0;

const HEADER_MODES: [[u8; 4]; 3] = [
    [0, 2, 4, 8], // v0
    [0, 1, 2, 4], // v1, control_mode == 0
    [1, 2, 4, 8], // v1, control_mode == 1
];

#[inline]
const fn dezig_u8(v: u8) -> u8 {
    (v >> 1) ^ 0_u8.wrapping_sub(v & 1)
}

#[inline]
const fn dezig_u16(v: u16) -> u16 {
    (v >> 1) ^ 0_u16.wrapping_sub(v & 1)
}

#[inline]
const fn dezig_u32(v: u32) -> u32 {
    (v >> 1) ^ 0_u32.wrapping_sub(v & 1)
}

fn read_byte(data: &[u8], pos: &mut usize) -> Result<u8> {
    let byte = *data
        .get(*pos)
        .context("truncated meshopt compressed stream")?;
    *pos += 1;
    Ok(byte)
}

fn read_vbyte(data: &[u8], pos: &mut usize) -> Result<u32> {
    let mut value = 0_u32;
    for shift in (0_u32..35).step_by(7) {
        let byte = read_byte(data, pos)?;
        if shift == 28 && (byte & 0xF0) != 0 {
            bail!("meshopt varint overflow");
        }
        value |= u32::from(byte & 0x7F) << shift;
        if byte < 0x80 {
            return Ok(value);
        }
    }
    bail!("meshopt varint exceeds 5 bytes")
}

fn decode_group(
    encoded: &[u8],
    src_offs: &mut usize,
    data_end: usize,
    mode_bits: u8,
    dst: &mut [u8],
) -> Result<()> {
    match mode_bits {
        0 => Ok(()),
        1 => {
            ensure!(
                *src_offs + 2 <= data_end,
                "truncated meshopt 1-bit vertex group"
            );
            let mask0 = encoded[*src_offs];
            let mask1 = encoded[*src_offs + 1];
            *src_offs += 2;
            for (idx, slot) in dst.iter_mut().take(16).enumerate() {
                let mask = if idx < 8 { mask0 } else { mask1 };
                if ((mask >> (idx & 7)) & 1) != 0 {
                    ensure!(
                        *src_offs < data_end,
                        "truncated meshopt 1-bit vertex sentinel"
                    );
                    *slot = encoded[*src_offs];
                    *src_offs += 1;
                }
            }
            Ok(())
        }
        2 => {
            ensure!(
                *src_offs + 4 <= data_end,
                "truncated meshopt 2-bit vertex group"
            );
            let packed = [
                encoded[*src_offs],
                encoded[*src_offs + 1],
                encoded[*src_offs + 2],
                encoded[*src_offs + 3],
            ];
            *src_offs += 4;
            for (idx, slot) in dst.iter_mut().take(16).enumerate() {
                let shift = 6 - ((idx & 3) << 1);
                let mut delta = (packed[idx >> 2] >> shift) & 3;
                if delta == 3 {
                    ensure!(
                        *src_offs < data_end,
                        "truncated meshopt 2-bit vertex sentinel"
                    );
                    delta = encoded[*src_offs];
                    *src_offs += 1;
                }
                *slot = delta;
            }
            Ok(())
        }
        4 => {
            ensure!(
                *src_offs + 8 <= data_end,
                "truncated meshopt 4-bit vertex group"
            );
            let base = *src_offs;
            *src_offs += 8;
            for (idx, slot) in dst.iter_mut().take(16).enumerate() {
                let shift = 4 - ((idx & 1) << 2);
                let mut delta = (encoded[base + (idx >> 1)] >> shift) & 0x0F;
                if delta == 0x0F {
                    ensure!(
                        *src_offs < data_end,
                        "truncated meshopt 4-bit vertex sentinel"
                    );
                    delta = encoded[*src_offs];
                    *src_offs += 1;
                }
                *slot = delta;
            }
            Ok(())
        }
        8 => {
            ensure!(
                *src_offs + 16 <= data_end,
                "truncated meshopt 8-bit vertex group"
            );
            dst[..16].copy_from_slice(&encoded[*src_offs..*src_offs + 16]);
            *src_offs += 16;
            Ok(())
        }
        _ => bail!("invalid meshopt vertex group bit width"),
    }
}

fn apply_vertex_block(
    target: &mut [u8],
    temp_data: &mut [u8],
    deltas: &[u8],
    channels: Option<&[u8]>,
    vertex_size: usize,
    block_elems: usize,
    block_stride: usize,
) -> Result<()> {
    for elem in 0..block_elems {
        let dst_row = elem * vertex_size;
        for group_idx in 0..(vertex_size / 4) {
            let bg = group_idx * 4;
            let chan_byte = channels.map_or(0, |ch| ch[group_idx]);
            match chan_byte & 3 {
                0 => {
                    for off in 0..4 {
                        let byte_idx = bg + off;
                        let delta = dezig_u8(deltas[byte_idx * block_stride + elem]);
                        let val = temp_data[byte_idx].wrapping_add(delta);
                        temp_data[byte_idx] = val;
                        target[dst_row + byte_idx] = val;
                    }
                }
                1 => {
                    for pair in [0_usize, 2] {
                        let byte_idx = bg + pair;
                        let raw_delta = u16::from_le_bytes([
                            deltas[byte_idx * block_stride + elem],
                            deltas[(byte_idx + 1) * block_stride + elem],
                        ]);
                        let prev =
                            u16::from_le_bytes([temp_data[byte_idx], temp_data[byte_idx + 1]]);
                        let next = prev.wrapping_add(dezig_u16(raw_delta)).to_le_bytes();
                        temp_data[byte_idx] = next[0];
                        temp_data[byte_idx + 1] = next[1];
                        target[dst_row + byte_idx] = next[0];
                        target[dst_row + byte_idx + 1] = next[1];
                    }
                }
                2 => {
                    let raw_delta = u32::from_le_bytes([
                        deltas[bg * block_stride + elem],
                        deltas[(bg + 1) * block_stride + elem],
                        deltas[(bg + 2) * block_stride + elem],
                        deltas[(bg + 3) * block_stride + elem],
                    ]);
                    let prev = u32::from_le_bytes([
                        temp_data[bg],
                        temp_data[bg + 1],
                        temp_data[bg + 2],
                        temp_data[bg + 3],
                    ]);
                    let rot = u32::from(chan_byte >> 4);
                    let next = (prev ^ raw_delta.rotate_right(rot)).to_le_bytes();
                    temp_data[bg..bg + 4].copy_from_slice(&next);
                    target[dst_row + bg..dst_row + bg + 4].copy_from_slice(&next);
                }
                _ => bail!("invalid meshopt vertex channel mode 3"),
            }
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn decode_vertex_block_channels(
    encoded: &[u8],
    src_offs: &mut usize,
    data_end: usize,
    version: u8,
    vertex_size: usize,
    block_elems: usize,
    block_stride: usize,
    deltas: &mut [u8],
) -> Result<()> {
    let group_count = block_stride / 16;
    let header_byte_count = group_count.div_ceil(4);
    let control_bits_offs = *src_offs;
    if version == 1 {
        let ctrl_len = vertex_size / 4;
        ensure!(
            *src_offs + ctrl_len <= data_end,
            "truncated meshopt v1 control bits"
        );
        *src_offs += ctrl_len;
    }

    deltas[..vertex_size * block_stride].fill(0);

    for byte_idx in 0..vertex_size {
        let delta_base = byte_idx * block_stride;
        let control_mode = if version == 0 {
            0_u8
        } else {
            (encoded[control_bits_offs + (byte_idx >> 2)] >> ((byte_idx & 3) << 1)) & 3
        };
        if control_mode == 2 {
            continue;
        }
        if control_mode == 3 {
            let raw_end = src_offs
                .checked_add(block_elems)
                .context("meshopt uncompressed channel overflow")?;
            ensure!(
                raw_end <= data_end,
                "truncated meshopt uncompressed channel"
            );
            deltas[delta_base..delta_base + block_elems]
                .copy_from_slice(&encoded[*src_offs..raw_end]);
            *src_offs = raw_end;
            continue;
        }

        let header_bits_offs = *src_offs;
        let after_hdr = src_offs
            .checked_add(header_byte_count)
            .context("meshopt header length overflow")?;
        ensure!(after_hdr <= data_end, "truncated meshopt group headers");
        *src_offs = after_hdr;

        let mode_table = HEADER_MODES[if version == 0 {
            0
        } else {
            usize::from(control_mode) + 1
        }];
        for group in 0..group_count {
            let mode = (encoded[header_bits_offs + (group >> 2)] >> ((group & 3) << 1)) & 3;
            let mode_bits = mode_table[usize::from(mode)];
            let delta_offs = delta_base + (group << 4);
            decode_group(
                encoded,
                src_offs,
                data_end,
                mode_bits,
                &mut deltas[delta_offs..delta_offs + 16],
            )?;
        }
    }
    Ok(())
}

/// Decode a `meshoptimizer` v0/v1 compressed vertex buffer (`ATTRIBUTES` mode).
///
/// Supports version 0 (`0xA0`) and version 1 (`0xA1`) streams, including 0/1/2/4/8-bit
/// sentinel-coded 16-vertex groups, per-channel control modes, 8-bit/16-bit zigzag deltas,
/// and 32-bit rotated XOR channels with cross-block carry-over.
///
/// # Errors
/// Rejects invalid header magic/version, unsupported `vertex_size` (must be a multiple of 4
/// in `4..=256`), truncated streams, invalid channel modes, or trailing bytes.
pub fn decode_vertex_buffer(
    encoded: &[u8],
    vertex_count: usize,
    vertex_size: usize,
) -> Result<Vec<u8>> {
    ensure!(
        (4..=256).contains(&vertex_size) && vertex_size.is_multiple_of(4),
        "meshopt vertex_size must be a multiple of 4 in 4..=256"
    );
    let header = *encoded.first().context("empty meshopt vertex buffer")?;
    ensure!(
        (header & 0xF0) == VERTEX_HEADER,
        "invalid meshopt vertex buffer header"
    );
    let version = header & 0x0F;
    ensure!(version <= 1, "unsupported meshopt vertex buffer version");

    let tail_size = if version == 0 {
        vertex_size
    } else {
        vertex_size + vertex_size / 4
    };
    let tail_size_padded = tail_size.max(if version == 0 { 32 } else { 24 });
    ensure!(
        encoded.len() > tail_size_padded,
        "truncated meshopt vertex buffer tail"
    );

    let data_end = encoded.len() - tail_size_padded;
    let tail_offs = encoded.len() - tail_size;
    let mut temp_data = [0_u8; 256];
    temp_data[..vertex_size].copy_from_slice(&encoded[tail_offs..tail_offs + vertex_size]);
    let channels = (version == 1).then(|| &encoded[tail_offs + vertex_size..tail_offs + tail_size]);

    let out_len = vertex_count
        .checked_mul(vertex_size)
        .context("meshopt vertex output size overflow")?;
    let mut target = vec![0_u8; out_len];

    let max_block_elements = ((0x2000 / vertex_size) & !0x0F).min(0x100);
    let mut deltas = vec![0_u8; max_block_elements * vertex_size];
    let mut src_offs = 1_usize;

    let mut dst_elem_base = 0_usize;
    while dst_elem_base < vertex_count {
        let block_elems = (vertex_count - dst_elem_base).min(max_block_elements);
        let block_stride = block_elems.div_ceil(16) * 16;
        decode_vertex_block_channels(
            encoded,
            &mut src_offs,
            data_end,
            version,
            vertex_size,
            block_elems,
            block_stride,
            &mut deltas,
        )?;
        let dst_start = dst_elem_base * vertex_size;
        let dst_end = dst_start + block_elems * vertex_size;
        apply_vertex_block(
            &mut target[dst_start..dst_end],
            &mut temp_data[..vertex_size],
            &deltas,
            channels,
            vertex_size,
            block_elems,
            block_stride,
        )?;
        dst_elem_base += block_elems;
    }

    ensure!(
        src_offs == data_end,
        "meshopt vertex buffer length mismatch"
    );
    Ok(target)
}

struct IndexFifoState {
    edge_fifo: [[u32; 2]; 16],
    edge_offset: usize,
    vertex_fifo: [u32; 16],
    vertex_offset: usize,
    next: u32,
    last: u32,
}

impl IndexFifoState {
    const fn new() -> Self {
        Self {
            edge_fifo: [[u32::MAX; 2]; 16],
            edge_offset: 0,
            vertex_fifo: [u32::MAX; 16],
            vertex_offset: 0,
            next: 0,
            last: 0,
        }
    }

    #[inline]
    fn push_edge(&mut self, first: u32, second: u32) {
        self.edge_fifo[self.edge_offset] = [first, second];
        self.edge_offset = (self.edge_offset + 1) & 15;
    }

    #[inline]
    fn read_edge(&self, index: u8) -> [u32; 2] {
        self.edge_fifo[self.edge_offset.wrapping_sub(1 + usize::from(index)) & 15]
    }

    #[inline]
    fn push_vertex(&mut self, vertex: u32) {
        self.vertex_fifo[self.vertex_offset] = vertex;
        self.vertex_offset = (self.vertex_offset + 1) & 15;
    }

    #[inline]
    fn read_vertex(&self, index: u8) -> u32 {
        self.vertex_fifo[self.vertex_offset.wrapping_sub(1 + usize::from(index)) & 15]
    }

    #[inline]
    fn next_vertex(&mut self) -> u32 {
        let val = self.next;
        self.next = self.next.wrapping_add(1);
        val
    }

    #[inline]
    fn decode_delta(&mut self, encoded_delta: u32) -> u32 {
        self.last = self.last.wrapping_add(dezig_u32(encoded_delta));
        self.last
    }

    fn decode_edge_tri(
        &mut self,
        edge_code: u8,
        vert_code: u8,
        fec_max: u8,
        data: &[u8],
        data_pos: &mut usize,
    ) -> Result<[u32; 3]> {
        let [idx_a, idx_b] = self.read_edge(edge_code);
        let idx_c = if vert_code == 0 {
            let val = self.next_vertex();
            self.push_vertex(val);
            val
        } else if vert_code < fec_max {
            self.read_vertex(vert_code)
        } else if vert_code == 0x0D {
            self.last = self.last.wrapping_sub(1);
            self.push_vertex(self.last);
            self.last
        } else if vert_code == 0x0E {
            self.last = self.last.wrapping_add(1);
            self.push_vertex(self.last);
            self.last
        } else {
            let raw = read_vbyte(data, data_pos)?;
            let val = self.decode_delta(raw);
            self.push_vertex(val);
            val
        };
        self.push_edge(idx_c, idx_b);
        self.push_edge(idx_a, idx_c);
        Ok([idx_a, idx_b, idx_c])
    }

    fn decode_full_tri(
        &mut self,
        vert_code: u8,
        codeaux_table: &[u8],
        data: &[u8],
        data_pos: &mut usize,
    ) -> Result<[u32; 3]> {
        let (idx_a, idx_b, idx_c) = if vert_code < 0x0E {
            let aux = codeaux_table[usize::from(vert_code)];
            let z_code = aux >> 4;
            let w_code = aux & 0x0F;
            let idx_a = self.next_vertex();
            let idx_b = if z_code == 0 {
                self.next_vertex()
            } else {
                self.read_vertex(z_code - 1)
            };
            let idx_c = if w_code == 0 {
                self.next_vertex()
            } else {
                self.read_vertex(w_code - 1)
            };
            self.push_vertex(idx_a);
            if z_code == 0 {
                self.push_vertex(idx_b);
            }
            if w_code == 0 {
                self.push_vertex(idx_c);
            }
            (idx_a, idx_b, idx_c)
        } else {
            let aux = read_byte(data, data_pos)?;
            if aux == 0 {
                self.next = 0;
            }
            let z_code = aux >> 4;
            let w_code = aux & 0x0F;
            let idx_a = if vert_code == 0x0E {
                self.next_vertex()
            } else {
                let raw = read_vbyte(data, data_pos)?;
                self.decode_delta(raw)
            };
            let idx_b = if z_code == 0 {
                self.next_vertex()
            } else if z_code == 0x0F {
                let raw = read_vbyte(data, data_pos)?;
                self.decode_delta(raw)
            } else {
                self.read_vertex(z_code - 1)
            };
            let idx_c = if w_code == 0 {
                self.next_vertex()
            } else if w_code == 0x0F {
                let raw = read_vbyte(data, data_pos)?;
                self.decode_delta(raw)
            } else {
                self.read_vertex(w_code - 1)
            };
            self.push_vertex(idx_a);
            if z_code == 0 || z_code == 0x0F {
                self.push_vertex(idx_b);
            }
            if w_code == 0 || w_code == 0x0F {
                self.push_vertex(idx_c);
            }
            (idx_a, idx_b, idx_c)
        };
        self.push_edge(idx_b, idx_a);
        self.push_edge(idx_c, idx_b);
        self.push_edge(idx_a, idx_c);
        Ok([idx_a, idx_b, idx_c])
    }
}

fn write_index(out: &mut Vec<u8>, value: u32, index_size: usize) {
    if index_size == 2 {
        #[allow(clippy::cast_possible_truncation)]
        out.extend_from_slice(&(value as u16).to_le_bytes());
    } else {
        out.extend_from_slice(&value.to_le_bytes());
    }
}

/// Decode a `meshoptimizer` v0/v1 compressed triangle index buffer (`TRIANGLES` mode).
///
/// Supports version 0 (`0xE0`) and version 1 (`0xE1`) streams with 16-entry edge and vertex
/// FIFOs, trailing 16-byte `codeaux` table, varint zigzag deltas, and 16-bit or 32-bit
/// little-endian output indices.
///
/// # Errors
/// Rejects invalid header magic/version, non-triangle `index_count` (`% 3 != 0`),
/// unsupported `index_size` (must be 2 or 4), truncated streams, varint overflow, or trailing bytes.
pub fn decode_index_buffer(
    encoded: &[u8],
    index_count: usize,
    index_size: usize,
) -> Result<Vec<u8>> {
    ensure!(
        index_count.is_multiple_of(3),
        "meshopt triangle index_count must be a multiple of 3"
    );
    ensure!(
        index_size == 2 || index_size == 4,
        "meshopt index_size must be 2 or 4"
    );
    let header = *encoded.first().context("empty meshopt index buffer")?;
    ensure!(
        (header & 0xF0) == INDEX_HEADER,
        "invalid meshopt index buffer header"
    );
    let version = header & 0x0F;
    ensure!(version <= 1, "unsupported meshopt index buffer version");

    let tri_count = index_count / 3;
    let min_len = 1_usize
        .checked_add(tri_count)
        .and_then(|n| n.checked_add(16))
        .context("meshopt index buffer length overflow")?;
    ensure!(encoded.len() >= min_len, "truncated meshopt index buffer");

    let codes = &encoded[1..=tri_count];
    let data = &encoded[1 + tri_count..encoded.len() - 16];
    let codeaux_table = &encoded[encoded.len() - 16..];
    let fec_max = if version >= 1 { 13_u8 } else { 15_u8 };

    let out_len = index_count
        .checked_mul(index_size)
        .context("meshopt index output size overflow")?;
    let mut out = Vec::with_capacity(out_len);
    let mut state = IndexFifoState::new();
    let mut data_pos = 0_usize;

    for &code in codes {
        let edge_code = code >> 4;
        let vert_code = code & 0x0F;
        let tri = if edge_code < 0x0F {
            state.decode_edge_tri(edge_code, vert_code, fec_max, data, &mut data_pos)?
        } else {
            state.decode_full_tri(vert_code, codeaux_table, data, &mut data_pos)?
        };
        for idx in tri {
            write_index(&mut out, idx, index_size);
        }
    }

    ensure!(
        data_pos == data.len(),
        "meshopt index buffer trailing bytes"
    );
    Ok(out)
}

/// Decode a `meshoptimizer` v0/v1 compressed general index sequence (`INDICES` mode).
///
/// Decodes two-channel (`last[0]` / `last[1]`) varint zigzag-delta streams into 16-bit or
/// 32-bit little-endian indices.
///
/// # Errors
/// Rejects invalid header magic/version, unsupported `index_size` (must be 2 or 4),
/// truncated streams, varint overflow, or trailing bytes.
pub fn decode_index_sequence(
    encoded: &[u8],
    index_count: usize,
    index_size: usize,
) -> Result<Vec<u8>> {
    ensure!(
        index_size == 2 || index_size == 4,
        "meshopt index_size must be 2 or 4"
    );
    let header = *encoded.first().context("empty meshopt index sequence")?;
    ensure!(
        (header & 0xF0) == SEQUENCE_HEADER,
        "invalid meshopt index sequence header"
    );
    let version = header & 0x0F;
    ensure!(version <= 1, "unsupported meshopt index sequence version");
    ensure!(encoded.len() >= 5, "truncated meshopt index sequence");

    let data = &encoded[1..encoded.len() - 4];
    let out_len = index_count
        .checked_mul(index_size)
        .context("meshopt index sequence output size overflow")?;
    let mut out = Vec::with_capacity(out_len);
    let mut last = [0_u32; 2];
    let mut pos = 0_usize;

    for _ in 0..index_count {
        let raw = read_vbyte(data, &mut pos)?;
        let bank = usize::from((raw & 1) != 0);
        let delta = dezig_u32(raw >> 1);
        last[bank] = last[bank].wrapping_add(delta);
        write_index(&mut out, last[bank], index_size);
    }

    ensure!(pos == data.len(), "meshopt index sequence trailing bytes");
    Ok(out)
}

/// Apply the `meshoptimizer` `OCTAHEDRAL` post-filter in place.
///
/// Supports `stride == 4` (four `i8` lanes) and `stride == 8` (four `i16` lanes), decoding
/// octahedral unit vectors into the first three signed normalized lanes while preserving
/// the fourth lane verbatim.
///
/// # Errors
/// Rejects strides other than 4 or 8, buffer length mismatches, or zero scale components.
pub fn apply_filter_oct(data: &mut [u8], count: usize, stride: usize) -> Result<()> {
    ensure!(
        stride == 4 || stride == 8,
        "meshopt OCTAHEDRAL filter requires stride 4 or 8"
    );
    let expected = count
        .checked_mul(stride)
        .context("meshopt OCTAHEDRAL filter size overflow")?;
    ensure!(
        data.len() == expected,
        "meshopt OCTAHEDRAL filter buffer length mismatch"
    );

    if stride == 4 {
        for chunk in data.chunks_exact_mut(4) {
            let one = f32::from(i8::from_le_bytes([chunk[2]]));
            ensure!(one != 0.0, "zero scale in meshopt OCTAHEDRAL filter");
            let mut x = f32::from(i8::from_le_bytes([chunk[0]])) / one;
            let mut y = f32::from(i8::from_le_bytes([chunk[1]])) / one;
            let z = 1.0 - x.abs() - y.abs();
            let fold = (-z).max(0.0);
            x -= if x >= 0.0 { fold } else { -fold };
            y -= if y >= 0.0 { fold } else { -fold };
            let scale = 127.0 / (x * x + y * y + z * z).sqrt();
            #[allow(clippy::cast_possible_truncation)]
            {
                chunk[0] = ((x * scale).round().clamp(-127.0, 127.0) as i8).to_le_bytes()[0];
                chunk[1] = ((y * scale).round().clamp(-127.0, 127.0) as i8).to_le_bytes()[0];
                chunk[2] = ((z * scale).round().clamp(-127.0, 127.0) as i8).to_le_bytes()[0];
            }
        }
    } else {
        for chunk in data.chunks_exact_mut(8) {
            let one = f32::from(i16::from_le_bytes([chunk[4], chunk[5]]));
            ensure!(one != 0.0, "zero scale in meshopt OCTAHEDRAL filter");
            let mut x = f32::from(i16::from_le_bytes([chunk[0], chunk[1]])) / one;
            let mut y = f32::from(i16::from_le_bytes([chunk[2], chunk[3]])) / one;
            let z = 1.0 - x.abs() - y.abs();
            let fold = (-z).max(0.0);
            x -= if x >= 0.0 { fold } else { -fold };
            y -= if y >= 0.0 { fold } else { -fold };
            let scale = 32767.0 / (x * x + y * y + z * z).sqrt();
            #[allow(clippy::cast_possible_truncation)]
            let out_x = (x * scale).round().clamp(-32767.0, 32767.0) as i16;
            #[allow(clippy::cast_possible_truncation)]
            let out_y = (y * scale).round().clamp(-32767.0, 32767.0) as i16;
            #[allow(clippy::cast_possible_truncation)]
            let out_z = (z * scale).round().clamp(-32767.0, 32767.0) as i16;
            chunk[0..2].copy_from_slice(&out_x.to_le_bytes());
            chunk[2..4].copy_from_slice(&out_y.to_le_bytes());
            chunk[4..6].copy_from_slice(&out_z.to_le_bytes());
        }
    }
    Ok(())
}

/// Apply the `meshoptimizer` `QUATERNION` post-filter in place (`stride == 8`, four `i16` lanes).
///
/// Reconstructs unit quaternions from smallest-three signed normalized components and the
/// 2-bit dominant-component tag stored in the low bits of lane 3.
///
/// # Errors
/// Rejects strides other than 8 or buffer length mismatches.
pub fn apply_filter_quat(data: &mut [u8], count: usize, stride: usize) -> Result<()> {
    ensure!(stride == 8, "meshopt QUATERNION filter requires stride 8");
    let expected = count
        .checked_mul(stride)
        .context("meshopt QUATERNION filter size overflow")?;
    ensure!(
        data.len() == expected,
        "meshopt QUATERNION filter buffer length mismatch"
    );

    for chunk in data.chunks_exact_mut(8) {
        let input_w = i16::from_le_bytes([chunk[6], chunk[7]]);
        #[allow(clippy::cast_sign_loss)]
        let max_comp = (input_w & 0x03) as usize;
        let scale = std::f32::consts::FRAC_1_SQRT_2 / f32::from(input_w | 0x03);
        let qx = f32::from(i16::from_le_bytes([chunk[0], chunk[1]])) * scale;
        let qy = f32::from(i16::from_le_bytes([chunk[2], chunk[3]])) * scale;
        let qz = f32::from(i16::from_le_bytes([chunk[4], chunk[5]])) * scale;
        let qw = (1.0 - qx * qx - qy * qy - qz * qz).max(0.0).sqrt();

        let mut out = [0_i16; 4];
        #[allow(clippy::cast_possible_truncation)]
        {
            out[(max_comp + 1) & 3] = (qx * 32767.0).round().clamp(-32767.0, 32767.0) as i16;
            out[(max_comp + 2) & 3] = (qy * 32767.0).round().clamp(-32767.0, 32767.0) as i16;
            out[(max_comp + 3) & 3] = (qz * 32767.0).round().clamp(-32767.0, 32767.0) as i16;
            out[max_comp] = (qw * 32767.0).round().clamp(-32767.0, 32767.0) as i16;
        }
        for (lane, val) in out.into_iter().enumerate() {
            chunk[lane * 2..lane * 2 + 2].copy_from_slice(&val.to_le_bytes());
        }
    }
    Ok(())
}

/// Apply the `meshoptimizer` `EXPONENTIAL` post-filter in place (`stride` multiple of 4).
///
/// Converts each 32-bit lane containing an 8-bit signed exponent (high byte) and a 24-bit
/// signed mantissa (low 3 bytes) into an IEEE-754 `f32`.
///
/// # Errors
/// Rejects zero or non-4-aligned strides or buffer length mismatches.
pub fn apply_filter_exp(data: &mut [u8], count: usize, stride: usize) -> Result<()> {
    ensure!(
        stride > 0 && stride.is_multiple_of(4),
        "meshopt EXPONENTIAL filter requires positive 4-byte-aligned stride"
    );
    let expected = count
        .checked_mul(stride)
        .context("meshopt EXPONENTIAL filter size overflow")?;
    ensure!(
        data.len() == expected,
        "meshopt EXPONENTIAL filter buffer length mismatch"
    );

    for chunk in data.chunks_exact_mut(4) {
        let word = i32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
        let exp = word >> 24;
        let mantissa = (word << 8) >> 8;
        #[allow(clippy::cast_sign_loss)]
        let pow2 = f64::from_bits(((i64::from(exp) + 1023) as u64) << 52);
        #[allow(clippy::cast_possible_truncation)]
        let value = (f64::from(mantissa) * pow2) as f32;
        chunk.copy_from_slice(&value.to_le_bytes());
    }
    Ok(())
}

/// Apply the `meshoptimizer` `COLOR` (`YCoCg` + high-bit alpha scale) post-filter in place.
///
/// Supports `stride == 4` (4x `u8`) and `stride == 8` (4x `u16`).
///
/// # Errors
/// Rejects strides other than 4 or 8, buffer length mismatches, or zero alpha scale inputs.
pub(super) fn apply_filter_color(data: &mut [u8], count: usize, stride: usize) -> Result<()> {
    ensure!(
        stride == 4 || stride == 8,
        "meshopt COLOR filter requires stride 4 or 8"
    );
    let expected = count
        .checked_mul(stride)
        .context("meshopt COLOR filter size overflow")?;
    ensure!(
        data.len() == expected,
        "meshopt COLOR filter buffer length mismatch"
    );

    if stride == 4 {
        for chunk in data.chunks_exact_mut(4) {
            let y_val = i32::from(chunk[0]);
            let co = i32::from(i8::from_le_bytes([chunk[1]]));
            let cg = i32::from(i8::from_le_bytes([chunk[2]]));
            let alpha_in = u32::from(chunk[3]);
            ensure!(alpha_in > 0, "zero alpha scale in meshopt COLOR filter");
            let alpha_bit = 31 - alpha_in.leading_zeros();
            let alpha_scale = (1_u32 << (alpha_bit + 1)) - 1;
            let red = y_val + co - cg;
            let green = y_val + cg;
            let blue = y_val - co - cg;
            let mut alpha = alpha_in & (alpha_scale >> 1);
            alpha = (alpha << 1) | (alpha & 1);
            let factor = 255.0_f64 / f64::from(alpha_scale);
            #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
            {
                chunk[0] = (f64::from(red) * factor).round().clamp(0.0, 255.0) as u8;
                chunk[1] = (f64::from(green) * factor).round().clamp(0.0, 255.0) as u8;
                chunk[2] = (f64::from(blue) * factor).round().clamp(0.0, 255.0) as u8;
                chunk[3] = (f64::from(alpha) * factor).round().clamp(0.0, 255.0) as u8;
            }
        }
    } else {
        for chunk in data.chunks_exact_mut(8) {
            let y_val = i32::from(u16::from_le_bytes([chunk[0], chunk[1]]));
            let co = i32::from(i16::from_le_bytes([chunk[2], chunk[3]]));
            let cg = i32::from(i16::from_le_bytes([chunk[4], chunk[5]]));
            let alpha_in = u32::from(u16::from_le_bytes([chunk[6], chunk[7]]));
            ensure!(alpha_in > 0, "zero alpha scale in meshopt COLOR filter");
            let alpha_bit = 31 - alpha_in.leading_zeros();
            let alpha_scale = (1_u32 << (alpha_bit + 1)) - 1;
            let red = y_val + co - cg;
            let green = y_val + cg;
            let blue = y_val - co - cg;
            let mut alpha = alpha_in & (alpha_scale >> 1);
            alpha = (alpha << 1) | (alpha & 1);
            let factor = 65535.0_f64 / f64::from(alpha_scale);
            #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
            let out_r = (f64::from(red) * factor).round().clamp(0.0, 65535.0) as u16;
            #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
            let out_g = (f64::from(green) * factor).round().clamp(0.0, 65535.0) as u16;
            #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
            let out_b = (f64::from(blue) * factor).round().clamp(0.0, 65535.0) as u16;
            #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
            let out_a = (f64::from(alpha) * factor).round().clamp(0.0, 65535.0) as u16;
            chunk[0..2].copy_from_slice(&out_r.to_le_bytes());
            chunk[2..4].copy_from_slice(&out_g.to_le_bytes());
            chunk[4..6].copy_from_slice(&out_b.to_le_bytes());
            chunk[6..8].copy_from_slice(&out_a.to_le_bytes());
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::glb::{from_glb, inspect_draco_primitives};
    use crate::ktx2::{CompressedTextureFormat, encode_ktx2};
    use serde_json::json;

    // -----------------------------------------------------------------------
    // Test-only reference encoders for round-trip & end-to-end GLB tests
    // -----------------------------------------------------------------------

    fn zig_u8(v: u8) -> u8 {
        let signed = i8::from_le_bytes([v]);
        #[allow(clippy::cast_sign_loss)]
        let shifted = ((signed << 1) ^ (signed >> 7)) as u8;
        shifted
    }

    fn zig_u32(v: i32) -> u32 {
        #[allow(clippy::cast_sign_loss)]
        let out = ((v << 1) ^ (v >> 31)) as u32;
        out
    }

    fn write_vbyte(out: &mut Vec<u8>, mut val: u32) {
        loop {
            #[allow(clippy::cast_possible_truncation)]
            let mut byte = (val & 0x7F) as u8;
            val >>= 7;
            if val != 0 {
                byte |= 0x80;
            }
            out.push(byte);
            if val == 0 {
                break;
            }
        }
    }

    fn encode_vertex_buffer_v0(raw: &[u8], vertex_count: usize, vertex_size: usize) -> Vec<u8> {
        assert_eq!(raw.len(), vertex_count * vertex_size);
        let mut out = vec![VERTEX_HEADER];
        let mut last = vec![0_u8; vertex_size];
        let max_block = ((0x2000 / vertex_size) & !0x0F).min(0x100);

        let mut base = 0_usize;
        while base < vertex_count {
            let count = (vertex_count - base).min(max_block);
            let groups = count.div_ceil(16);
            let hdr_bytes = groups.div_ceil(4);

            let mut block_deltas = vec![0_u8; vertex_size * groups * 16];
            for elem in 0..count {
                let row = (base + elem) * vertex_size;
                for b in 0..vertex_size {
                    let cur = raw[row + b];
                    let diff = cur.wrapping_sub(last[b]);
                    last[b] = cur;
                    block_deltas[b * groups * 16 + elem] = zig_u8(diff);
                }
            }

            for b in 0..vertex_size {
                let chan = &block_deltas[b * groups * 16..(b + 1) * groups * 16];
                let mut hdr = vec![0_u8; hdr_bytes];
                let mut body = Vec::new();
                for g in 0..groups {
                    let grp = &chan[g * 16..(g + 1) * 16];
                    let max_d = grp.iter().copied().max().unwrap_or(0);
                    let mode: u8 = if max_d == 0 {
                        0
                    } else if max_d < 3 {
                        1
                    } else if max_d < 15 {
                        2
                    } else {
                        3
                    };
                    hdr[g >> 2] |= mode << ((g & 3) << 1);
                    match mode {
                        0 => {}
                        1 => {
                            for chunk in grp.chunks_exact(4) {
                                body.push(
                                    (chunk[0] << 6) | (chunk[1] << 4) | (chunk[2] << 2) | chunk[3],
                                );
                            }
                        }
                        2 => {
                            for chunk in grp.chunks_exact(2) {
                                body.push((chunk[0] << 4) | chunk[1]);
                            }
                        }
                        _ => body.extend_from_slice(grp),
                    }
                }
                out.extend_from_slice(&hdr);
                out.extend_from_slice(&body);
            }
            base += count;
        }

        let tail_padded = vertex_size.max(32);
        out.resize(out.len() + tail_padded, 0);
        out
    }

    fn encode_index_buffer_v1(indices: &[u32]) -> Vec<u8> {
        assert!(indices.len().is_multiple_of(3));
        let tri_count = indices.len() / 3;
        let mut out = Vec::with_capacity(1 + tri_count + indices.len() * 2 + 16);
        out.push(INDEX_HEADER | 1);
        out.resize(1 + tri_count, 0xFF);
        let mut last = 0_u32;
        for tri in indices.chunks_exact(3) {
            out.push(0xFF);
            for &idx in tri {
                #[allow(clippy::cast_possible_wrap)]
                let delta = idx.wrapping_sub(last) as i32;
                last = idx;
                write_vbyte(&mut out, zig_u32(delta));
            }
        }
        out.extend_from_slice(&[0_u8; 16]);
        out
    }

    fn encode_index_sequence_v1(indices: &[u32]) -> Vec<u8> {
        let mut out = vec![SEQUENCE_HEADER | 1];
        let mut last = 0_u32;
        for &idx in indices {
            #[allow(clippy::cast_possible_wrap)]
            let delta = idx.wrapping_sub(last) as i32;
            last = idx;
            let v = zig_u32(delta) << 1;
            write_vbyte(&mut out, v);
        }
        out.extend_from_slice(&[0_u8; 4]);
        out
    }

    fn pack_glb_raw(doc: &serde_json::Value, mut bin: Vec<u8>) -> Vec<u8> {
        let mut json_bytes = serde_json::to_vec(doc).unwrap();
        json_bytes.resize(json_bytes.len().next_multiple_of(4), b' ');
        bin.resize(bin.len().next_multiple_of(4), 0);
        let word = |n: usize| u32::try_from(n).unwrap().to_le_bytes();
        let mut out = b"glTF".to_vec();
        out.extend(word(2));
        out.extend(word(28 + json_bytes.len() + bin.len()));
        out.extend(word(json_bytes.len()));
        out.extend(b"JSON");
        out.extend(json_bytes);
        out.extend(word(bin.len()));
        out.extend(b"BIN\0");
        out.extend(bin);
        out
    }

    fn u16_slice_to_bytes(vals: &[u16]) -> Vec<u8> {
        vals.iter().flat_map(|v| v.to_le_bytes()).collect()
    }

    fn u32_slice_to_bytes(vals: &[u32]) -> Vec<u8> {
        vals.iter().flat_map(|v| v.to_le_bytes()).collect()
    }

    // -----------------------------------------------------------------------
    // Official meshoptimizer v0 & v1 reference vector tests
    // -----------------------------------------------------------------------

    #[test]
    fn decodes_official_vertex_v0_vectors() {
        let encoded = [
            0xa0, 0x01, 0x3f, 0x00, 0x00, 0x00, 0x58, 0x57, 0x58, 0x01, 0x26, 0x00, 0x00, 0x00,
            0x01, 0x0c, 0x00, 0x00, 0x00, 0x58, 0x01, 0x08, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
            0x00, 0x01, 0x3f, 0x00, 0x00, 0x00, 0x17, 0x18, 0x17, 0x01, 0x26, 0x00, 0x00, 0x00,
            0x01, 0x0c, 0x00, 0x00, 0x00, 0x17, 0x01, 0x08, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
            0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
            0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
            0x00,
        ];
        let expected = [
            0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 44, 1, 0, 0, 0, 0, 0, 0, 244, 1, 0, 0, 0, 0, 44, 1,
            0, 0, 0, 0, 0, 0, 244, 1, 44, 1, 44, 1, 0, 0, 0, 0, 244, 1, 244, 1,
        ];
        assert_eq!(decode_vertex_buffer(&encoded, 4, 12).unwrap(), expected);

        let encoded_more = [
            0xa0, 0x00, 0x01, 0x2a, 0xaa, 0xaa, 0xaa, 0x02, 0x04, 0x44, 0x44, 0x44, 0x44, 0x44,
            0x44, 0x44, 0x03, 0x00, 0x10, 0x10, 0x10, 0x10, 0x10, 0x10, 0x10, 0x10, 0x10, 0x10,
            0x10, 0x10, 0x10, 0x10, 0x10, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
            0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
            0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        ];
        let expected_more = [
            0, 0, 0, 0, 0, 1, 2, 8, 0, 2, 4, 16, 0, 3, 6, 24, 0, 4, 8, 32, 0, 5, 10, 40, 0, 6, 12,
            48, 0, 7, 14, 56, 0, 8, 16, 64, 0, 9, 18, 72, 0, 10, 20, 80, 0, 11, 22, 88, 0, 12, 24,
            96, 0, 13, 26, 104, 0, 14, 28, 112, 0, 15, 30, 120,
        ];
        assert_eq!(
            decode_vertex_buffer(&encoded_more, 16, 4).unwrap(),
            expected_more
        );
    }

    #[test]
    fn decodes_official_vertex_v1_vectors_including_16bit_deltas_and_xor_rotate() {
        let encoded_v1 = [
            0xa1, 0xee, 0xaa, 0xee, 0x00, 0x4b, 0x4b, 0x4b, 0x00, 0x00, 0x4b, 0x00, 0x00, 0x7d,
            0x7d, 0x7d, 0x00, 0x00, 0x7d, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
            0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x62,
            0x00, 0x62,
        ];
        let expected_v1 = [
            0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 44, 1, 0, 0, 0, 0, 0, 0, 244, 1, 0, 0, 0, 0, 44, 1,
            0, 0, 0, 0, 0, 0, 244, 1, 44, 1, 44, 1, 0, 0, 0, 0, 244, 1, 244, 1,
        ];
        assert_eq!(
            decode_vertex_buffer(&encoded_v1, 4, 12).unwrap(),
            expected_v1
        );

        let encoded_custom = [
            0xa1, 0xd4, 0x94, 0xd4, 0x01, 0x0e, 0x00, 0x58, 0x57, 0x58, 0x02, 0x02, 0x12, 0x00,
            0x00, 0x00, 0x00, 0x00, 0x00, 0x03, 0x00, 0x00, 0x58, 0x00, 0x00, 0x00, 0x00, 0x00,
            0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x02, 0x00, 0x00, 0x01,
            0x00, 0x00, 0x00, 0x00, 0x02, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x03,
            0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x0e, 0x00, 0x7d, 0x7d, 0x7d,
            0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x7d, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
            0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
            0x00, 0x00, 0x00, 0x01, 0x62,
        ];
        assert_eq!(
            decode_vertex_buffer(&encoded_custom, 4, 12).unwrap(),
            expected_v1
        );

        let encoded_deltas16 = [
            0xa1, 0x99, 0x99, 0x01, 0x2a, 0xaa, 0xaa, 0xaa, 0x02, 0x04, 0x44, 0x44, 0x44, 0x43,
            0x33, 0x33, 0x33, 0x02, 0x06, 0x66, 0x66, 0x66, 0x66, 0x66, 0x66, 0x66, 0x02, 0x08,
            0x88, 0x88, 0x88, 0x87, 0x77, 0x77, 0x77, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
            0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0xf8, 0x00, 0xf8, 0x00, 0xf0, 0x00, 0xf0,
            0x00, 0x01, 0x01,
        ];
        let expected_deltas16 = u16_slice_to_bytes(&[
            248, 248, 240, 240, 249, 250, 243, 244, 250, 252, 246, 248, 251, 254, 249, 252, 252,
            256, 252, 256, 253, 258, 255, 260, 254, 260, 258, 264, 255, 262, 261, 268, 256, 264,
            264, 272, 257, 262, 267, 268, 258, 260, 270, 264, 259, 258, 273, 260, 260, 256, 276,
            256, 261, 254, 279, 252, 262, 252, 282, 248, 263, 250, 285, 244,
        ]);
        assert_eq!(
            decode_vertex_buffer(&encoded_deltas16, 16, 8).unwrap(),
            expected_deltas16
        );

        let encoded_xor = [
            0xa1, 0xab, 0xab, 0xfa, 0xff, 0x00, 0x02, 0x02, 0x02, 0x00, 0xa5, 0xc2, 0x3a, 0x00,
            0xab, 0xf9, 0x57, 0x00, 0x95, 0x42, 0x85, 0x00, 0xdd, 0xca, 0x6d, 0x00, 0xac, 0x1a,
            0x50, 0x00, 0x5c, 0x99, 0xfe, 0x00, 0x4d, 0x0c, 0x39, 0x00, 0x00, 0x00, 0x00, 0x00,
            0x00, 0x00, 0x00, 0x70, 0x00, 0x00, 0x00, 0x00, 0x80, 0x07, 0x0c, 0x22, 0x26, 0x3b,
            0x86, 0x00, 0x00, 0x12, 0x00,
        ];
        let expected_xor = u32_slice_to_bytes(&[
            0,
            112,
            201_818_112,
            2_252_023_330,
            1,
            29,
            1_188_167_680,
            1_600_748_723,
            2,
            126,
            1_739_489_280,
            1_696_368_920,
            3,
            155,
            621_084_672,
            1_218_163_169,
        ]);
        assert_eq!(
            decode_vertex_buffer(&encoded_xor, 4, 16).unwrap(),
            expected_xor
        );
    }

    #[test]
    fn vertex_buffer_carries_state_across_multiple_blocks() {
        let count = 300_usize;
        let stride = 12_usize;
        let mut raw = Vec::with_capacity(count * stride);
        for i in 0..count {
            #[allow(clippy::cast_precision_loss)]
            let v = [i as f32 * 0.25, (i as f32).sin(), (i as f32).cos()];
            for comp in v {
                raw.extend_from_slice(&comp.to_le_bytes());
            }
        }
        let encoded = encode_vertex_buffer_v0(&raw, count, stride);
        let decoded = decode_vertex_buffer(&encoded, count, stride).unwrap();
        assert_eq!(decoded, raw);
    }

    #[test]
    fn decodes_official_index_buffer_and_sequence_vectors() {
        let enc_v0 = [
            0xe0, 0xf0, 0x10, 0xfe, 0xff, 0xf0, 0x0c, 0xff, 0x02, 0x02, 0x02, 0x00, 0x76, 0x87,
            0x56, 0x67, 0x78, 0xa9, 0x86, 0x65, 0x89, 0x68, 0x98, 0x01, 0x69, 0x00, 0x00,
        ];
        assert_eq!(
            decode_index_buffer(&enc_v0, 12, 2).unwrap(),
            u16_slice_to_bytes(&[0, 1, 2, 2, 1, 3, 4, 6, 5, 7, 8, 9])
        );
        assert_eq!(
            decode_index_buffer(&enc_v0, 12, 4).unwrap(),
            u32_slice_to_bytes(&[0, 1, 2, 2, 1, 3, 4, 6, 5, 7, 8, 9])
        );

        let enc_v1 = [
            0xe1, 0xf0, 0x10, 0xfe, 0x1f, 0x3d, 0x00, 0x0a, 0x00, 0x76, 0x87, 0x56, 0x67, 0x78,
            0xa9, 0x86, 0x65, 0x89, 0x68, 0x98, 0x01, 0x69, 0x00, 0x00,
        ];
        assert_eq!(
            decode_index_buffer(&enc_v1, 15, 4).unwrap(),
            u32_slice_to_bytes(&[0, 1, 2, 2, 1, 3, 0, 1, 2, 2, 1, 5, 2, 1, 4])
        );

        let enc_3edges = [
            0xe1, 0xf0, 0x20, 0x30, 0x40, 0x00, 0x76, 0x87, 0x56, 0x67, 0x78, 0xa9, 0x86, 0x65,
            0x89, 0x68, 0x98, 0x01, 0x69, 0x00, 0x00,
        ];
        assert_eq!(
            decode_index_buffer(&enc_3edges, 12, 4).unwrap(),
            u32_slice_to_bytes(&[0, 1, 2, 1, 0, 3, 2, 1, 4, 0, 2, 5])
        );

        let enc_seq = [
            0xd1, 0x00, 0x04, 0xcd, 0x01, 0x04, 0x07, 0x98, 0x1f, 0x00, 0x00, 0x00, 0x00,
        ];
        assert_eq!(
            decode_index_sequence(&enc_seq, 6, 4).unwrap(),
            u32_slice_to_bytes(&[0, 1, 51, 2, 49, 1000])
        );
        assert_eq!(
            decode_index_sequence(&enc_seq, 6, 2).unwrap(),
            u16_slice_to_bytes(&[0, 1, 51, 2, 49, 1000])
        );

        // Round-trip via test encoders
        let tris = [0_u32, 1, 2, 5, 4, 3, 100, 200, 150];
        let enc_rt = encode_index_buffer_v1(&tris);
        assert_eq!(
            decode_index_buffer(&enc_rt, tris.len(), 4).unwrap(),
            u32_slice_to_bytes(&tris)
        );
        let seq = [7_u32, 8, 500, 12, 100_000, 99_999];
        let enc_seq_rt = encode_index_sequence_v1(&seq);
        assert_eq!(
            decode_index_sequence(&enc_seq_rt, seq.len(), 4).unwrap(),
            u32_slice_to_bytes(&seq)
        );
    }

    #[test]
    fn decodes_official_post_filter_vectors() {
        // OCTAHEDRAL 8-bit
        let enc_oct8 = [
            0xa0, 0x01, 0x07, 0x00, 0x00, 0x00, 0x1e, 0x01, 0x3f, 0x00, 0x00, 0x00, 0x8b, 0x8c,
            0xfd, 0x00, 0x01, 0x26, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
            0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
            0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x01, 0x7f, 0x00,
        ];
        let mut oct8 = decode_vertex_buffer(&enc_oct8, 4, 4).unwrap();
        apply_filter_oct(&mut oct8, 4, 4).unwrap();
        assert_eq!(
            oct8,
            [0, 1, 127, 0, 0, 159, 82, 1, 255, 1, 127, 0, 1, 130, 241, 1]
        );

        // OCTAHEDRAL 16-bit
        let enc_oct12 = [
            0xa0, 0x01, 0x0f, 0x00, 0x00, 0x00, 0x3d, 0x5a, 0x01, 0x0f, 0x00, 0x00, 0x00, 0x0e,
            0x0d, 0x01, 0x3f, 0x00, 0x00, 0x00, 0x9a, 0x99, 0x26, 0x01, 0x3f, 0x00, 0x00, 0x00,
            0x0e, 0x0d, 0x0a, 0x00, 0x00, 0x01, 0x26, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
            0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
            0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x01, 0x00, 0xff, 0x07, 0x00,
            0x00,
        ];
        let mut oct12 = decode_vertex_buffer(&enc_oct12, 4, 8).unwrap();
        apply_filter_oct(&mut oct12, 4, 8).unwrap();
        assert_eq!(
            oct12,
            u16_slice_to_bytes(&[
                0, 16, 32767, 0, 0, 32621, 3088, 1, 32764, 16, 471, 0, 307, 28541, 16093, 1,
            ])
        );

        // QUATERNION 16-bit
        let enc_quat12 = [
            0xa0, 0x01, 0x0f, 0x00, 0x00, 0x00, 0x3d, 0x5a, 0x01, 0x0f, 0x00, 0x00, 0x00, 0x0e,
            0x0d, 0x01, 0x3f, 0x00, 0x00, 0x00, 0x9a, 0x99, 0x26, 0x01, 0x3f, 0x00, 0x00, 0x00,
            0x0e, 0x0d, 0x0a, 0x00, 0x00, 0x01, 0x2a, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
            0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
            0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0xfc,
            0x07,
        ];
        let mut quat12 = decode_vertex_buffer(&enc_quat12, 4, 8).unwrap();
        apply_filter_quat(&mut quat12, 4, 8).unwrap();
        assert_eq!(
            quat12,
            u16_slice_to_bytes(&[
                32767, 0, 11, 0, 0, 25013, 0, 21166, 11, 0, 23504, 22830, 158, 14715, 0, 29277,
            ])
        );

        // EXPONENTIAL
        let enc_exp = [
            0xa0, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
            0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
            0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x03, 0x00, 0x00, 0xff, 0xf7,
            0xff, 0xff, 0x02, 0xff, 0xff, 0x7f, 0xfe,
        ];
        let mut exp_data = decode_vertex_buffer(&enc_exp, 1, 16).unwrap();
        apply_filter_exp(&mut exp_data, 1, 16).unwrap();
        assert_eq!(
            exp_data,
            u32_slice_to_bytes(&[0, 0x3fc0_0000, 0xc210_0000, 0x49ff_fffe])
        );

        // COLOR 8-bit & 12-bit
        let enc_col8 = [
            0xa0, 0x01, 0x3f, 0x00, 0x00, 0x00, 0x7e, 0x7d, 0x4c, 0x01, 0x3f, 0x00, 0x00, 0x00,
            0xfd, 0xfd, 0xfe, 0x01, 0x3f, 0x00, 0x00, 0x00, 0x83, 0x82, 0x80, 0x01, 0x3f, 0x00,
            0x00, 0x00, 0x7d, 0x3f, 0x7e, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
            0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
            0x00, 0x00, 0x00, 0x00, 0x00, 0x40, 0x7f, 0xc1, 0xff,
        ];
        let mut col8 = decode_vertex_buffer(&enc_col8, 4, 4).unwrap();
        apply_filter_color(&mut col8, 4, 4).unwrap();
        assert_eq!(
            col8,
            [
                254, 1, 0, 255, 0, 254, 0, 128, 1, 0, 255, 64, 102, 102, 102, 191
            ]
        );
    }

    #[test]
    fn rejects_malformed_inputs_across_all_codecs_and_filters() {
        assert!(decode_vertex_buffer(&[], 1, 4).is_err());
        assert!(decode_vertex_buffer(&[0xB0; 40], 1, 4).is_err());
        assert!(decode_vertex_buffer(&[0xA2; 40], 1, 4).is_err());
        assert!(decode_vertex_buffer(&[0xA0; 40], 1, 3).is_err());
        assert!(decode_vertex_buffer(&[0xA0; 40], 1, 260).is_err());
        assert!(decode_vertex_buffer(&[0xA0; 10], 1, 4).is_err());
        // Invalid channel mode 3 in v1 tail
        let mut bad_chan = vec![0_u8; 1 + 1 + 24];
        bad_chan[0] = 0xA1;
        bad_chan[1] = 0xAA; // all channels controlMode=2 (zero)
        let last_idx = bad_chan.len() - 1;
        bad_chan[last_idx] = 0x03;
        assert!(decode_vertex_buffer(&bad_chan, 1, 4).is_err());

        assert!(decode_index_buffer(&[], 3, 2).is_err());
        assert!(decode_index_buffer(&[0xE1; 20], 4, 2).is_err());
        assert!(decode_index_buffer(&[0xE1; 20], 3, 1).is_err());
        assert!(decode_index_buffer(&[0xE2; 20], 3, 2).is_err());
        assert!(decode_index_buffer(&[0xE1; 10], 3, 2).is_err());

        assert!(decode_index_sequence(&[], 1, 2).is_err());
        assert!(decode_index_sequence(&[0xD2; 8], 1, 2).is_err());
        assert!(decode_index_sequence(&[0xD1; 4], 1, 2).is_err());
        assert!(decode_index_sequence(&[0xD1, 0x00, 0x00, 0, 0, 0, 0], 1, 2).is_err());
        // Varint overflow (5th byte has upper bits set)
        assert!(
            decode_index_sequence(&[0xD1, 0x80, 0x80, 0x80, 0x80, 0x10, 0, 0, 0, 0], 1, 4).is_err()
        );

        assert!(apply_filter_oct(&mut [0; 4], 1, 4).is_err()); // zero scale
        assert!(apply_filter_oct(&mut [0; 12], 1, 12).is_err());
        assert!(apply_filter_quat(&mut [0; 4], 1, 4).is_err());
        assert!(apply_filter_exp(&mut [0; 6], 1, 6).is_err());
    }

    fn build_meshopt_ktx2_glb() -> Vec<u8> {
        let positions: [[f32; 3]; 3] = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]];
        let mut raw_pos = Vec::with_capacity(36);
        for p in positions {
            for c in p {
                raw_pos.extend_from_slice(&c.to_le_bytes());
            }
        }
        let comp_pos = encode_vertex_buffer_v0(&raw_pos, 3, 12);
        let raw_oct_norms: [u8; 12] = [0, 0, 127, 0, 0, 0, 127, 0, 0, 0, 127, 0];
        let comp_norms = encode_vertex_buffer_v0(&raw_oct_norms, 3, 4);
        let comp_idx = encode_index_buffer_v1(&[0, 1, 2]);
        let bc7_block = [
            0x40, 0xFF, 0x00, 0x00, 0xFF, 0x00, 0x00, 0xFF, 0, 0, 0, 0, 0, 0, 0, 0,
        ];
        let ktx2_bytes = encode_ktx2(4, 4, 146, &[&bc7_block]);

        let mut bin = Vec::new();
        let pos_off = bin.len();
        bin.extend_from_slice(&comp_pos);
        let norm_off = bin.len();
        bin.extend_from_slice(&comp_norms);
        let idx_off = bin.len();
        bin.extend_from_slice(&comp_idx);
        bin.resize(bin.len().next_multiple_of(4), 0);
        let ktx2_off = bin.len();
        bin.extend_from_slice(&ktx2_bytes);

        let doc = json!({
            "asset": {"version": "2.0"},
            "extensionsUsed": ["EXT_meshopt_compression", "KHR_texture_basisu"],
            "extensionsRequired": ["EXT_meshopt_compression", "KHR_texture_basisu"],
            "buffers": [
                {"byteLength": bin.len()},
                {"byteLength": 54, "extensions": {"EXT_meshopt_compression": {"fallback": true}}}
            ],
            "bufferViews": [
                {
                    "buffer": 1, "byteOffset": 0, "byteLength": 36, "byteStride": 12,
                    "extensions": {"EXT_meshopt_compression": {
                        "buffer": 0, "byteOffset": pos_off, "byteLength": comp_pos.len(),
                        "byteStride": 12, "count": 3, "mode": "ATTRIBUTES"
                    }}
                },
                {
                    "buffer": 1, "byteOffset": 36, "byteLength": 12, "byteStride": 4,
                    "extensions": {"EXT_meshopt_compression": {
                        "buffer": 0, "byteOffset": norm_off, "byteLength": comp_norms.len(),
                        "byteStride": 4, "count": 3, "mode": "ATTRIBUTES", "filter": "OCTAHEDRAL"
                    }}
                },
                {
                    "buffer": 1, "byteOffset": 48, "byteLength": 6,
                    "extensions": {"EXT_meshopt_compression": {
                        "buffer": 0, "byteOffset": idx_off, "byteLength": comp_idx.len(),
                        "byteStride": 2, "count": 3, "mode": "TRIANGLES"
                    }}
                },
                {"buffer": 0, "byteOffset": ktx2_off, "byteLength": ktx2_bytes.len()}
            ],
            "accessors": [
                {"bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3"},
                {"bufferView": 1, "componentType": 5120, "normalized": true, "count": 3, "type": "VEC3"},
                {"bufferView": 2, "componentType": 5123, "count": 3, "type": "SCALAR"}
            ],
            "images": [{"bufferView": 3, "mimeType": "image/ktx2"}],
            "samplers": [{"magFilter": 9728, "minFilter": 9728, "wrapS": 33071, "wrapT": 33071}],
            "textures": [{"sampler": 0, "extensions": {"KHR_texture_basisu": {"source": 0}}}],
            "materials": [{"pbrMetallicRoughness": {"baseColorTexture": {"index": 0}}}],
            "meshes": [{"primitives": [{"attributes": {"POSITION": 0, "NORMAL": 1}, "indices": 2, "material": 0}]}],
            "nodes": [{"mesh": 0}],
            "scenes": [{"nodes": [0]}]
        });
        pack_glb_raw(&doc, bin)
    }

    #[test]
    fn imports_glb_with_meshopt_compression_fallback_buffer_and_ktx2_bc7() {
        let glb = build_meshopt_ktx2_glb();
        let scene = from_glb(&glb).unwrap();
        scene.validate().unwrap();
        assert_eq!(scene.geometries.len(), 1);
        assert_eq!(scene.geometries[0].indices, vec![0, 1, 2]);
        assert_eq!(scene.geometries[0].vertices.len(), 3);
        let expected_pos = [[0.0_f32, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]];
        for (v, exp) in scene.geometries[0].vertices.iter().zip(expected_pos) {
            for (a, b) in v.position.into_iter().zip(exp) {
                assert!((a - b).abs() < 1e-6);
            }
        }
        for v in &scene.geometries[0].vertices {
            assert!((v.normal[2] - 1.0).abs() < 1e-5);
        }

        let ct = scene
            .compressed_texture_for(0)
            .expect("compressed KTX2 texture must be resident");
        assert_eq!(ct.format, CompressedTextureFormat::Bc7Rgba);
        assert!(ct.srgb);
        assert_eq!((ct.width, ct.height), (4, 4));
        assert!(scene.textures[0].rgba.is_empty());
        assert_eq!(ct.decode_level0_rgba8().len(), 4 * 4 * 4);
        assert_eq!(scene.texture_samplers.len(), 1);
        assert_eq!(
            scene.texture_sampler(0).filter,
            crate::SamplerFilter::Nearest
        );
        assert_eq!(
            scene.texture_sampler(0).wrap_u,
            crate::SamplerWrap::ClampToEdge
        );
        assert!(
            scene.warnings.iter().all(
                |w| !w.contains("EXT_meshopt_compression") && !w.contains("KHR_texture_basisu")
            )
        );
    }

    #[test]
    fn draco_glb_reports_structured_diagnostic_and_inspect_helper_finds_primitives() {
        let draco_payload = b"DRACO_FAKE_BITSTREAM".to_vec();
        let doc = json!({
            "asset": {"version": "2.0"},
            "extensionsUsed": ["KHR_draco_mesh_compression"],
            "extensionsRequired": ["KHR_draco_mesh_compression"],
            "buffers": [{"byteLength": draco_payload.len()}],
            "bufferViews": [{"buffer": 0, "byteOffset": 0, "byteLength": draco_payload.len()}],
            "accessors": [
                {"componentType": 5126, "count": 3, "type": "VEC3"},
                {"componentType": 5123, "count": 3, "type": "SCALAR"}
            ],
            "meshes": [
                {
                    "primitives": [
                        {
                            "attributes": {"POSITION": 0},
                            "indices": 1,
                            "extensions": {
                                "KHR_draco_mesh_compression": {
                                    "bufferView": 0,
                                    "attributes": {"POSITION": 0}
                                }
                            }
                        }
                    ]
                }
            ],
            "nodes": [{"mesh": 0}],
            "scenes": [{"nodes": [0]}]
        });

        let glb = pack_glb_raw(&doc, draco_payload.clone());
        let info = inspect_draco_primitives(&glb).unwrap();
        assert_eq!(info.len(), 1);
        assert_eq!(info[0].mesh_index, 0);
        assert_eq!(info[0].primitive_index, 0);
        assert_eq!(info[0].buffer_view, 0);
        assert_eq!(info[0].byte_length, draco_payload.len());
        assert_eq!(info[0].indices_accessor, Some(1));
        assert_eq!(info[0].attributes.get("POSITION"), Some(&0));
        let off = info[0].glb_byte_offset.expect("embedded Draco offset");
        assert_eq!(
            &glb[off..off + info[0].byte_length],
            draco_payload.as_slice()
        );

        let err = from_glb(&glb).unwrap_err().to_string();
        assert!(err.contains("KHR_draco_mesh_compression"), "err was: {err}");
        assert!(err.contains("bufferView=0"), "err was: {err}");
        assert!(err.contains("POSITION:0"), "err was: {err}");
    }
}
