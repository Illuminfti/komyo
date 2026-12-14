//! Checked GLB byte ranges. No network, filesystem or host-endian casts.
use crate::mini_json::JsonVal;
use anyhow::{Context, Result, bail, ensure};

use super::meshopt_decode;

const MAX_FILE: usize = 256 << 20;
const MAX_JSON: usize = 8 << 20;

fn take<'a>(input: &mut &'a [u8], count: usize) -> Result<&'a [u8]> {
    let (bytes, rest) = input.split_at_checked(count).context("truncated GLB")?;
    *input = rest;
    Ok(bytes)
}

fn word(input: &mut &[u8]) -> Result<u32> {
    Ok(u32::from_le_bytes(take(input, 4)?.try_into()?))
}

fn chunk<'a>(input: &mut &'a [u8]) -> Result<([u8; 4], &'a [u8])> {
    let len = word(input)? as usize;
    ensure!(len.is_multiple_of(4), "unaligned GLB chunk");
    Ok((take(input, 4)?.try_into()?, take(input, len)?))
}

pub(super) fn split(mut input: &[u8]) -> Result<(&[u8], &[u8])> {
    let len = input.len();
    ensure!(len <= MAX_FILE, "GLB exceeds 256 MiB");
    ensure!(take(&mut input, 4)? == b"glTF", "expected a binary GLB");
    ensure!(word(&mut input)? == 2, "expected GLB version 2");
    ensure!(word(&mut input)? as usize == len, "incorrect GLB length");

    let (kind, json) = chunk(&mut input)?;
    ensure!(
        &kind == b"JSON" && json.len() <= MAX_JSON,
        "expected JSON chunk (max 8 MiB)"
    );
    let (kind, bin) = chunk(&mut input)?;
    ensure!(&kind == b"BIN\0", "expected embedded binary chunk");
    // GLB readers must skip extension chunks after the standard chunks.
    while !input.is_empty() {
        let (kind, _) = chunk(&mut input)?;
        ensure!(
            &kind != b"JSON" && &kind != b"BIN\0",
            "duplicate standard GLB chunk"
        );
    }
    Ok((json, bin))
}

#[derive(Default)]
struct BufferExt {
    meshopt: Option<MeshoptBufferExt>,
}

#[derive(Default)]
struct MeshoptBufferExt {
    fallback: bool,
}

pub(super) struct Buffer {
    byte_length: usize,
    uri: Option<String>,
    extensions: BufferExt,
}

impl Buffer {
    pub(super) fn from_json(v: &JsonVal) -> Result<Self> {
        let _ = v.req_obj("buffer")?;
        let byte_length = v
            .get("byteLength")
            .context("buffer missing byteLength")?
            .req_usize("buffer.byteLength")?;
        let uri = v
            .get("uri")
            .filter(|x| !x.is_null())
            .map(|x| x.req_str("buffer.uri").map(str::to_owned))
            .transpose()?;
        let meshopt = v
            .get("extensions")
            .and_then(|e| e.get("EXT_meshopt_compression"))
            .filter(|x| !x.is_null())
            .map(|m| {
                let fallback = m
                    .get("fallback")
                    .filter(|x| !x.is_null())
                    .map(|x| x.req_bool("meshopt.fallback"))
                    .transpose()?
                    .unwrap_or(false);
                Ok::<_, anyhow::Error>(MeshoptBufferExt { fallback })
            })
            .transpose()?;
        Ok(Self {
            byte_length,
            uri,
            extensions: BufferExt { meshopt },
        })
    }

    fn is_meshopt_fallback(&self) -> bool {
        self.extensions
            .meshopt
            .as_ref()
            .is_some_and(|ext| ext.fallback)
    }
}

#[derive(Default)]
struct ViewExt {
    meshopt: Option<MeshoptViewExt>,
}

struct MeshoptViewExt {
    buffer: usize,
    byte_offset: usize,
    byte_length: usize,
    byte_stride: usize,
    count: usize,
    mode: String,
    filter: Option<String>,
}

pub(super) struct View {
    buffer: usize,
    byte_offset: usize,
    byte_length: usize,
    byte_stride: Option<usize>,
    extensions: ViewExt,
}

impl View {
    pub(super) fn from_json(v: &JsonVal) -> Result<Self> {
        let _ = v.req_obj("bufferView")?;
        let buffer = v
            .get("buffer")
            .context("bufferView missing buffer")?
            .req_usize("bufferView.buffer")?;
        let byte_offset = v
            .get("byteOffset")
            .filter(|x| !x.is_null())
            .map(|x| x.req_usize("bufferView.byteOffset"))
            .transpose()?
            .unwrap_or(0);
        let byte_length = v
            .get("byteLength")
            .context("bufferView missing byteLength")?
            .req_usize("bufferView.byteLength")?;
        let byte_stride = v
            .get("byteStride")
            .filter(|x| !x.is_null())
            .map(|x| x.req_usize("bufferView.byteStride"))
            .transpose()?;
        let meshopt = v
            .get("extensions")
            .and_then(|e| e.get("EXT_meshopt_compression"))
            .filter(|x| !x.is_null())
            .map(|m| {
                let _ = m.req_obj("EXT_meshopt_compression")?;
                Ok::<_, anyhow::Error>(MeshoptViewExt {
                    buffer: m
                        .get("buffer")
                        .context("meshopt missing buffer")?
                        .req_usize("meshopt.buffer")?,
                    byte_offset: m
                        .get("byteOffset")
                        .filter(|x| !x.is_null())
                        .map(|x| x.req_usize("meshopt.byteOffset"))
                        .transpose()?
                        .unwrap_or(0),
                    byte_length: m
                        .get("byteLength")
                        .context("meshopt missing byteLength")?
                        .req_usize("meshopt.byteLength")?,
                    byte_stride: m
                        .get("byteStride")
                        .context("meshopt missing byteStride")?
                        .req_usize("meshopt.byteStride")?,
                    count: m
                        .get("count")
                        .context("meshopt missing count")?
                        .req_usize("meshopt.count")?,
                    mode: m
                        .get("mode")
                        .context("meshopt missing mode")?
                        .req_str("meshopt.mode")?
                        .to_owned(),
                    filter: m
                        .get("filter")
                        .filter(|x| !x.is_null())
                        .map(|x| x.req_str("meshopt.filter").map(str::to_owned))
                        .transpose()?,
                })
            })
            .transpose()?;
        Ok(Self {
            buffer,
            byte_offset,
            byte_length,
            byte_stride,
            extensions: ViewExt { meshopt },
        })
    }
}

pub(super) struct SparseIndices {
    buffer_view: usize,
    byte_offset: usize,
    component_type: u32,
}

pub(super) struct SparseValues {
    buffer_view: usize,
    byte_offset: usize,
}

pub(super) struct Sparse {
    count: usize,
    indices: SparseIndices,
    values: SparseValues,
}

pub(super) struct Accessor {
    buffer_view: Option<usize>,
    byte_offset: usize,
    component_type: u32,
    count: usize,
    shape: String,
    normalized: bool,
    sparse: Option<Sparse>,
}

impl Accessor {
    pub(super) fn from_json(v: &JsonVal) -> Result<Self> {
        let _ = v.req_obj("accessor")?;
        let buffer_view = v
            .get("bufferView")
            .filter(|x| !x.is_null())
            .map(|x| x.req_usize("accessor.bufferView"))
            .transpose()?;
        let byte_offset = v
            .get("byteOffset")
            .filter(|x| !x.is_null())
            .map(|x| x.req_usize("accessor.byteOffset"))
            .transpose()?
            .unwrap_or(0);
        let component_type = v
            .get("componentType")
            .context("accessor missing componentType")?
            .req_u32("accessor.componentType")?;
        let count = v
            .get("count")
            .context("accessor missing count")?
            .req_usize("accessor.count")?;
        let shape = v
            .get("type")
            .context("accessor missing type")?
            .req_str("accessor.type")?
            .to_owned();
        let normalized = v
            .get("normalized")
            .filter(|x| !x.is_null())
            .map(|x| x.req_bool("accessor.normalized"))
            .transpose()?
            .unwrap_or(false);
        let sparse = v
            .get("sparse")
            .filter(|x| !x.is_null())
            .map(|sp| {
                let _ = sp.req_obj("accessor.sparse")?;
                let sp_count = sp
                    .get("count")
                    .context("sparse missing count")?
                    .req_usize("sparse.count")?;
                let idx_v = sp.get("indices").context("sparse missing indices")?;
                let val_v = sp.get("values").context("sparse missing values")?;
                Ok::<_, anyhow::Error>(Sparse {
                    count: sp_count,
                    indices: SparseIndices {
                        buffer_view: idx_v
                            .get("bufferView")
                            .context("sparse.indices missing bufferView")?
                            .req_usize("sparse.indices.bufferView")?,
                        byte_offset: idx_v
                            .get("byteOffset")
                            .filter(|x| !x.is_null())
                            .map(|x| x.req_usize("sparse.indices.byteOffset"))
                            .transpose()?
                            .unwrap_or(0),
                        component_type: idx_v
                            .get("componentType")
                            .context("sparse.indices missing componentType")?
                            .req_u32("sparse.indices.componentType")?,
                    },
                    values: SparseValues {
                        buffer_view: val_v
                            .get("bufferView")
                            .context("sparse.values missing bufferView")?
                            .req_usize("sparse.values.bufferView")?,
                        byte_offset: val_v
                            .get("byteOffset")
                            .filter(|x| !x.is_null())
                            .map(|x| x.req_usize("sparse.values.byteOffset"))
                            .transpose()?
                            .unwrap_or(0),
                    },
                })
            })
            .transpose()?;
        Ok(Self {
            buffer_view,
            byte_offset,
            component_type,
            count,
            shape,
            normalized,
            sparse,
        })
    }
}

pub(super) struct Data<'a> {
    bytes: &'a [u8],
    views: &'a [View],
    accessors: &'a [Accessor],
    decoded_views: Vec<Option<Vec<u8>>>,
}

pub(super) struct Elements<'a> {
    accessor: &'a Accessor,
    src: &'a [u8],
    stride: usize,
    width: usize,
    dimensions: usize,
}

fn decode_meshopt_view(
    bytes: &[u8],
    view: &View,
    ext: &MeshoptViewExt,
    buffer_count: usize,
    decoded_budget: &mut usize,
) -> Result<Vec<u8>> {
    ensure!(ext.buffer == 0, "external meshopt buffer view");
    ensure!(
        view.buffer < buffer_count,
        "invalid buffer index in meshopt view"
    );
    let encoded = bytes
        .get(ext.byte_offset..)
        .and_then(|b| b.get(..ext.byte_length))
        .context("meshopt buffer view outside binary buffer")?;
    let expected_len = ext
        .count
        .checked_mul(ext.byte_stride)
        .context("meshopt decoded byte length overflow")?;
    ensure!(
        expected_len == view.byte_length,
        "meshopt decoded size does not match bufferView byteLength"
    );
    *decoded_budget = decoded_budget
        .checked_sub(expected_len)
        .context("meshopt decoded buffer budget exceeded")?;

    let mut decoded = match ext.mode.as_str() {
        "ATTRIBUTES" => meshopt_decode::decode_vertex_buffer(encoded, ext.count, ext.byte_stride)?,
        "TRIANGLES" => meshopt_decode::decode_index_buffer(encoded, ext.count, ext.byte_stride)?,
        "INDICES" => meshopt_decode::decode_index_sequence(encoded, ext.count, ext.byte_stride)?,
        other => bail!("unsupported EXT_meshopt_compression mode {other}"),
    };
    match ext.filter.as_deref() {
        None | Some("NONE") => {}
        Some("OCTAHEDRAL") => {
            meshopt_decode::apply_filter_oct(&mut decoded, ext.count, ext.byte_stride)?;
        }
        Some("QUATERNION") => {
            meshopt_decode::apply_filter_quat(&mut decoded, ext.count, ext.byte_stride)?;
        }
        Some("EXPONENTIAL") => {
            meshopt_decode::apply_filter_exp(&mut decoded, ext.count, ext.byte_stride)?;
        }
        Some("COLOR") => {
            meshopt_decode::apply_filter_color(&mut decoded, ext.count, ext.byte_stride)?;
        }
        Some(other) => bail!("unsupported EXT_meshopt_compression filter {other}"),
    }
    Ok(decoded)
}

impl<'a> Data<'a> {
    pub fn new(
        bin: &'a [u8],
        buffers: &[Buffer],
        views: &'a [View],
        accessors: &'a [Accessor],
    ) -> Result<Self> {
        let Some((primary, rest)) = buffers.split_first() else {
            bail!("expected a single embedded buffer");
        };
        ensure!(primary.uri.is_none(), "external buffers are unsupported");
        ensure!(
            !primary.is_meshopt_fallback(),
            "buffer 0 cannot be a meshopt fallback buffer"
        );
        for extra in rest {
            ensure!(
                extra.uri.is_none() && extra.is_meshopt_fallback(),
                "expected a single embedded buffer"
            );
        }
        let bytes = bin
            .get(..primary.byte_length)
            .context("truncated binary buffer")?;
        ensure!(bin.len() - bytes.len() < 4, "invalid binary padding");

        let has_meshopt = views.iter().any(|v| v.extensions.meshopt.is_some());
        let mut decoded_views = if has_meshopt {
            vec![None; views.len()]
        } else {
            Vec::new()
        };
        if has_meshopt {
            let mut decoded_budget = MAX_FILE;
            for (idx, view) in views.iter().enumerate() {
                if let Some(ext) = view.extensions.meshopt.as_ref() {
                    let decoded =
                        decode_meshopt_view(bytes, view, ext, buffers.len(), &mut decoded_budget)
                            .with_context(|| format!("bufferView {idx}"))?;
                    decoded_views[idx] = Some(decoded);
                }
            }
        }
        Ok(Self {
            bytes,
            views,
            accessors,
            decoded_views,
        })
    }

    fn view(&self, index: usize) -> Result<(&View, &[u8])> {
        let view = self.views.get(index).context("invalid buffer view index")?;
        if let Some(decoded) = self.decoded_views.get(index).and_then(Option::as_deref) {
            return Ok((view, decoded));
        }
        ensure!(view.buffer == 0, "external buffer view");
        let bytes = self
            .bytes
            .get(view.byte_offset..)
            .and_then(|b| b.get(..view.byte_length))
            .context("buffer view outside binary buffer")?;
        Ok((view, bytes))
    }

    pub fn image(&self, index: usize) -> Result<&[u8]> {
        let (view, bytes) = self.view(index)?;
        ensure!(view.byte_stride.is_none(), "image must be contiguous");
        Ok(bytes)
    }

    pub fn elements(&self, index: usize, shape: &str) -> Result<Elements<'_>> {
        let a = self
            .accessors
            .get(index)
            .context("invalid accessor index")?;
        ensure!(a.sparse.is_none(), "sparse accessors are unsupported");
        let (view, data) = self.view(a.buffer_view.context("missing buffer view")?)?;
        let width = match a.component_type {
            5120 | 5121 => 1,
            5122 | 5123 => 2,
            5125 | 5126 => 4,
            _ => bail!("invalid component type"),
        };
        let dimensions = match a.shape.as_str() {
            "SCALAR" => 1,
            "VEC2" => 2,
            "VEC3" => 3,
            "VEC4" => 4,
            "MAT4" => 16,
            _ => bail!("unsupported accessor type"),
        };
        ensure!(
            a.count > 0
                && (a.shape == shape
                    || (shape == "TIME" && a.shape == "SCALAR")
                    || (shape == "ROTATION" && a.shape == "VEC4")
                    || (shape == "COLOR" && matches!(dimensions, 3 | 4))
                    || (shape == "JOINTS" && dimensions == 4)),
            "unexpected {shape} accessor"
        );
        if matches!(shape, "TIME" | "ROTATION") {
            let float = a.component_type == 5126 && !a.normalized;
            let packed =
                shape == "ROTATION" && matches!(a.component_type, 5120..=5123) && a.normalized;
            ensure!(
                (float || packed)
                    && view.byte_stride.is_none()
                    && view.byte_offset.is_multiple_of(width)
                    && a.byte_offset.is_multiple_of(width),
                "invalid animation {shape} accessor"
            );
        } else if shape == "SCALAR" {
            ensure!(
                matches!(a.component_type, 5121 | 5123 | 5125)
                    && !a.normalized
                    && view.byte_stride.is_none(),
                "invalid index accessor"
            );
        } else if shape == "MAT4" {
            ensure!(
                a.component_type == 5126 && !a.normalized,
                "inverse binds must be floats"
            );
        } else if shape == "JOINTS" {
            ensure!(
                matches!(a.component_type, 5121 | 5123) && !a.normalized,
                "invalid joint indices"
            );
        } else {
            ensure!(
                a.component_type != 5125 && !(a.normalized && a.component_type == 5126),
                "invalid vertex accessor"
            );
        }

        let bytes = width * dimensions;
        let stride = view.byte_stride.unwrap_or(bytes);
        if view.byte_stride.is_some() {
            ensure!(
                (bytes..=252).contains(&stride) && stride.is_multiple_of(4),
                "invalid vertex stride"
            );
        }
        let src = data.get(a.byte_offset..).context("accessor outside view")?;
        // Limit the last element, including its whole width, to the *view*.
        let end = (a.count - 1)
            .checked_mul(stride)
            .and_then(|n| n.checked_add(bytes));
        ensure!(end.is_some_and(|n| n <= src.len()), "truncated accessor");
        Ok(Elements {
            accessor: a,
            src,
            stride,
            width,
            dimensions,
        })
    }

    /// Read a `VEC3` morph-target delta accessor, supporting glTF 2.0
    /// zero-initialized accessors (no `bufferView`), sparse-only accessors,
    /// and dense+sparse overlay accessors. Returns an empty `Vec` when the
    /// accessor has neither a `bufferView` nor any sparse entries.
    pub fn read_morph_vec3(
        &self,
        index: usize,
        vertex_count: usize,
        flat: bool,
        source_indices: Option<&[u32]>,
    ) -> Result<Vec<[f32; 3]>> {
        let a = self
            .accessors
            .get(index)
            .context("invalid accessor index")?;
        ensure!(a.shape == "VEC3", "unexpected morph VEC3 accessor");
        ensure!(a.count == vertex_count, "mismatched morph target count");
        let width = match a.component_type {
            5120 | 5121 => 1,
            5122 | 5123 => 2,
            5126 => 4,
            _ => bail!("invalid morph component type"),
        };
        ensure!(
            !(a.normalized && a.component_type == 5126),
            "invalid morph accessor"
        );
        let sparse = a.sparse.as_ref().filter(|s| s.count > 0);
        if a.buffer_view.is_none() && sparse.is_none() {
            return Ok(Vec::new());
        }

        let mut base = if let Some(view_id) = a.buffer_view {
            let (view, data) = self.view(view_id)?;
            let bytes = width * 3;
            let stride = view.byte_stride.unwrap_or(bytes);
            if view.byte_stride.is_some() {
                ensure!(
                    (bytes..=252).contains(&stride) && stride.is_multiple_of(4),
                    "invalid morph stride"
                );
            }
            let src = data.get(a.byte_offset..).context("accessor outside view")?;
            let end = vertex_count
                .checked_sub(1)
                .and_then(|n| n.checked_mul(stride))
                .and_then(|n| n.checked_add(bytes));
            ensure!(
                vertex_count == 0 || end.is_some_and(|n| n <= src.len()),
                "truncated morph accessor"
            );
            let mut out = Vec::with_capacity(vertex_count);
            for i in 0..vertex_count {
                let start = i * stride;
                out.push(read_vec3_bytes(
                    &src[start..start + bytes],
                    a.component_type,
                    width,
                    a.normalized,
                )?);
            }
            out
        } else {
            vec![[0.0; 3]; vertex_count]
        };

        if let Some(s) = sparse {
            self.apply_sparse_vec3(a, width, s, &mut base)?;
        }

        if flat && let Some(indices) = source_indices {
            let mut out = Vec::with_capacity(indices.len());
            for &orig in indices {
                out.push(base[orig as usize]);
            }
            Ok(out)
        } else {
            Ok(base)
        }
    }

    fn apply_sparse_vec3(
        &self,
        a: &Accessor,
        width: usize,
        s: &Sparse,
        out: &mut [[f32; 3]],
    ) -> Result<()> {
        ensure!(s.count <= out.len(), "sparse count exceeds accessor count");
        let (idx_view, idx_bytes) = self.view(s.indices.buffer_view)?;
        let idx_width = match s.indices.component_type {
            5121 => 1,
            5123 => 2,
            5125 => 4,
            _ => bail!("invalid sparse index component type"),
        };
        let idx_stride = idx_view.byte_stride.unwrap_or(idx_width);
        ensure!(idx_stride >= idx_width, "invalid sparse index stride");
        let idx_end = (s.count - 1)
            .checked_mul(idx_stride)
            .and_then(|n| n.checked_add(idx_width));
        let idx_src = idx_bytes
            .get(s.indices.byte_offset..)
            .context("sparse indices outside view")?;
        ensure!(
            idx_end.is_some_and(|n| n <= idx_src.len()),
            "truncated sparse indices"
        );

        let (val_view, val_bytes) = self.view(s.values.buffer_view)?;
        let val_bytes_len = width * 3;
        let val_stride = val_view.byte_stride.unwrap_or(val_bytes_len);
        if val_view.byte_stride.is_some() {
            ensure!(
                (val_bytes_len..=252).contains(&val_stride) && val_stride.is_multiple_of(4),
                "invalid sparse value stride"
            );
        }
        let val_end = (s.count - 1)
            .checked_mul(val_stride)
            .and_then(|n| n.checked_add(val_bytes_len));
        let val_src = val_bytes
            .get(s.values.byte_offset..)
            .context("sparse values outside view")?;
        ensure!(
            val_end.is_some_and(|n| n <= val_src.len()),
            "truncated sparse values"
        );

        let mut prev: Option<usize> = None;
        for i in 0..s.count {
            let ib = &idx_src[i * idx_stride..i * idx_stride + idx_width];
            let target_idx = match ib {
                [b0] => usize::from(*b0),
                [b0, b1] => usize::from(u16::from_le_bytes([*b0, *b1])),
                [b0, b1, b2, b3] => u32::from_le_bytes([*b0, *b1, *b2, *b3]) as usize,
                _ => bail!("invalid sparse index width"),
            };
            ensure!(target_idx < out.len(), "sparse index out of range");
            if let Some(p) = prev {
                ensure!(target_idx > p, "sparse indices must be strictly increasing");
            }
            prev = Some(target_idx);
            let vb = &val_src[i * val_stride..i * val_stride + val_bytes_len];
            out[target_idx] = read_vec3_bytes(vb, a.component_type, width, a.normalized)?;
        }
        Ok(())
    }
}

impl Elements<'_> {
    pub fn len(&self) -> usize {
        self.accessor.count
    }

    fn at(&self, i: usize) -> &[u8] {
        // The entire range was checked on construction. Only called for i < len().
        let start = i * self.stride;
        &self.src[start..start + self.dimensions * self.width]
    }

    pub fn joints(&self, i: usize) -> [u16; 4] {
        let mut out = [0; 4];
        for (v, b) in out.iter_mut().zip(self.at(i).chunks_exact(self.width)) {
            *v = match b {
                [lo, hi] => u16::from_le_bytes([*lo, *hi]),
                _ => u16::from(b[0]),
            };
        }
        out
    }

    pub fn indices(&self, vertices: usize) -> Result<Vec<u32>> {
        (0..self.len())
            .map(|i| {
                let index = match self.at(i) {
                    [a] => u32::from(*a),
                    [a, b] => u32::from(u16::from_le_bytes([*a, *b])),
                    bytes => u32::from_le_bytes(bytes.try_into()?),
                };
                ensure!((index as usize) < vertices, "index outside vertex array");
                Ok(index)
            })
            .collect()
    }

    pub fn read<const N: usize>(&self, i: usize) -> Result<[f32; N]> {
        let mut out = [1.0; N]; // COLOR_0 as VEC3 inherits opaque alpha.
        let n = self.accessor.normalized;
        for (v, b) in out.iter_mut().zip(self.at(i).chunks_exact(self.width)) {
            *v = match self.accessor.component_type {
                5120 => signed(f32::from(i8::from_le_bytes([b[0]])), 127., n),
                5121 => f32::from(b[0]) / if n { 255. } else { 1. },
                5122 => signed(f32::from(i16::from_le_bytes(b.try_into()?)), 32767., n),
                5123 => f32::from(u16::from_le_bytes(b.try_into()?)) / if n { 65535. } else { 1. },
                5126 => f32::from_le_bytes(b.try_into()?),
                _ => bail!("invalid vertex component"),
            };
            ensure!(v.is_finite(), "non-finite vertex data");
        }
        Ok(out)
    }
}

fn read_vec3_bytes(
    bytes: &[u8],
    component_type: u32,
    width: usize,
    normalized: bool,
) -> Result<[f32; 3]> {
    let mut out = [0.0; 3];
    for (v, b) in out.iter_mut().zip(bytes.chunks_exact(width)) {
        *v = match component_type {
            5120 => signed(f32::from(i8::from_le_bytes([b[0]])), 127., normalized),
            5121 => f32::from(b[0]) / if normalized { 255. } else { 1. },
            5122 => signed(
                f32::from(i16::from_le_bytes(b.try_into()?)),
                32767.,
                normalized,
            ),
            5123 => {
                f32::from(u16::from_le_bytes(b.try_into()?)) / if normalized { 65535. } else { 1. }
            }
            5126 => f32::from_le_bytes(b.try_into()?),
            _ => bail!("invalid morph component"),
        };
        ensure!(v.is_finite(), "non-finite morph delta");
    }
    Ok(out)
}

fn signed(value: f32, divisor: f32, normalized: bool) -> f32 {
    if normalized {
        (value / divisor).max(-1.)
    } else {
        value
    }
}
