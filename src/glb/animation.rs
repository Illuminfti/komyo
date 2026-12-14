//! `glTF` 2.0 animation import for [`RotationClip`] and [`FullClip`].
//! Keep geometry, images and texture decoding out of this path and leave
//! regular scene imports independent of animation data.

use super::{Accessor, Asset, Buffer, Data, Node, Rig, SUPPORTED, View, bounded, data};
use crate::clip::{ClipInterpolation, FullClip, RotationClip, RotationInterpolation};
use anyhow::{Context, Result, bail, ensure};
use glam::{Quat, Vec3, Vec4};
use serde::Deserialize;

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct AnimationDocument {
    asset: Asset,
    #[serde(default, deserialize_with = "bounded::<_, _, 256>")]
    extensions_required: Vec<String>,
    #[serde(deserialize_with = "bounded::<_, _, 1>")]
    buffers: Vec<Buffer>,
    #[serde(deserialize_with = "bounded::<_, _, 131072>")]
    buffer_views: Vec<View>,
    #[serde(deserialize_with = "bounded::<_, _, 131072>")]
    accessors: Vec<Accessor>,
    #[serde(deserialize_with = "bounded::<_, _, 65536>")]
    nodes: Vec<Node>,
    #[serde(deserialize_with = "bounded::<_, _, 1024>")]
    animations: Vec<Animation>,
}

#[derive(Deserialize)]
struct Animation {
    #[serde(deserialize_with = "bounded::<_, _, 65536>")]
    channels: Vec<Channel>,
    #[serde(deserialize_with = "bounded::<_, _, 65536>")]
    samplers: Vec<Sampler>,
}

#[derive(Deserialize)]
struct Channel {
    sampler: usize,
    target: Target,
}

#[derive(Deserialize)]
struct Target {
    node: Option<usize>,
    path: String,
}

#[derive(Deserialize)]
struct Sampler {
    input: usize,
    output: usize,
    #[serde(default)]
    interpolation: Interpolation,
}

#[derive(Default, Deserialize)]
enum Interpolation {
    #[default]
    #[serde(rename = "LINEAR")]
    Linear,
    #[serde(other)]
    Unsupported,
}

impl RotationClip {
    /// Decode one zero-based animation from a self-contained GLB without
    /// importing geometry or textures. Use the same model for playback.
    /// Input times are float seconds, outputs are float or normalized integer
    /// XYZW rotations. glTF LINEAR rotation tracks use shortest-arc slerp.
    ///
    /// # Errors
    /// Rejects invalid clip data, duplicate or matrix-node targets, nonrotation
    /// channels, non-LINEAR interpolation, zero duration or sparse accessors.
    /// In addition to the GLB size limits, the decoder accepts at most 1,024
    /// animations and 1,000,000 keys across the selected animation's tracks.
    pub fn from_glb(bytes: &[u8], index: usize, looping: bool) -> Result<Self> {
        let (json, bin) = data::split(bytes)?;
        let json_str = std::str::from_utf8(json).context("invalid UTF-8 in animation JSON")?;
        let doc: AnimationDocument =
            serde_json::from_str(json_str).context("invalid animation JSON")?;
        ensure!(doc.asset.version == "2.0", "expected glTF 2.0");
        for name in &doc.extensions_required {
            ensure!(
                name.len() <= 256 && SUPPORTED.contains(&name.as_str()),
                "unsupported required GLB extension"
            );
        }
        let animation = doc
            .animations
            .get(index)
            .context("animation index out of range")?;
        ensure!(!animation.channels.is_empty(), "empty animation");
        let data = Data::new(bin, &doc.buffers, &doc.buffer_views, &doc.accessors)?;

        // Charge reused samplers once per target, before allocating key storage.
        let mut keys_left = 1_000_000_usize;
        let mut duration = 0.0_f32;
        let mut tracks = Vec::with_capacity(animation.channels.len());
        for channel in &animation.channels {
            ensure!(
                channel.target.path == "rotation",
                "only rotation channels are supported"
            );
            let id = channel
                .target
                .node
                .context("missing animation target node")?;
            let node = doc.nodes.get(id).context("invalid animation target node")?;
            ensure!(node.matrix.is_none(), "cannot animate a matrix node");
            let sampler = animation
                .samplers
                .get(channel.sampler)
                .context("invalid animation sampler")?;
            ensure!(
                matches!(sampler.interpolation, Interpolation::Linear),
                "only LINEAR rotation interpolation is supported"
            );
            let input = data.elements(sampler.input, "TIME")?;
            let output = data.elements(sampler.output, "ROTATION")?;
            ensure!(input.len() == output.len(), "animation key count mismatch");
            keys_left = keys_left
                .checked_sub(input.len())
                .context("animation key budget exceeded")?;
            duration = duration.max(input.read::<1>(input.len() - 1)?[0]);
            tracks.push((id, input, output));
        }

        let rig = Rig {
            nodes: doc.nodes,
            ..Rig::default()
        };
        let mut clip = Self::new(&rig.rotations(), duration, looping)?;
        let mut times = Vec::new();
        let mut rotations = Vec::new();
        for (id, input, output) in tracks {
            times.clear();
            rotations.clear();
            times.reserve(input.len());
            rotations.reserve(input.len());
            for i in 0..input.len() {
                times.push(input.read::<1>(i)?[0]);
                rotations.push(output.read::<4>(i)?);
            }
            clip.add_track(
                id,
                &times,
                rotations.as_flattened(),
                RotationInterpolation::Slerp,
            )?;
        }
        Ok(clip)
    }
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct FullAnimationDocument {
    asset: Asset,
    #[serde(default, deserialize_with = "bounded::<_, _, 256>")]
    extensions_required: Vec<String>,
    #[serde(deserialize_with = "bounded::<_, _, 1>")]
    buffers: Vec<RawBuffer>,
    #[serde(deserialize_with = "bounded::<_, _, 131072>")]
    buffer_views: Vec<RawView>,
    #[serde(deserialize_with = "bounded::<_, _, 131072>")]
    accessors: Vec<RawAccessor>,
    #[serde(deserialize_with = "bounded::<_, _, 65536>")]
    nodes: Vec<FullAnimNode>,
    #[serde(default, deserialize_with = "bounded::<_, _, 16384>")]
    meshes: Vec<FullAnimMesh>,
    #[serde(default, deserialize_with = "bounded::<_, _, 1024>")]
    animations: Vec<FullAnimation>,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct RawBuffer {
    byte_length: usize,
    uri: Option<String>,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct RawView {
    buffer: usize,
    #[serde(default)]
    byte_offset: usize,
    byte_length: usize,
    byte_stride: Option<usize>,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct RawAccessor {
    buffer_view: Option<usize>,
    #[serde(default)]
    byte_offset: usize,
    component_type: u32,
    count: usize,
    #[serde(rename = "type")]
    shape: String,
    #[serde(default)]
    normalized: bool,
    sparse: Option<serde::de::IgnoredAny>,
}

#[derive(Default, Deserialize)]
#[serde(default)]
struct FullAnimNode {
    mesh: Option<usize>,
    matrix: Option<[f32; 16]>,
    translation: Option<[f32; 3]>,
    rotation: Option<[f32; 4]>,
    scale: Option<[f32; 3]>,
    #[serde(deserialize_with = "bounded::<_, _, 256>")]
    weights: Vec<f32>,
}

#[derive(Default, Deserialize)]
#[serde(default)]
struct FullAnimMesh {
    #[serde(deserialize_with = "bounded::<_, _, 16384>")]
    primitives: Vec<FullAnimPrimitive>,
    #[serde(deserialize_with = "bounded::<_, _, 256>")]
    weights: Vec<f32>,
}

#[derive(Default, Deserialize)]
#[serde(default)]
struct FullAnimPrimitive {
    #[serde(deserialize_with = "bounded::<_, _, 256>")]
    targets: Vec<serde::de::IgnoredAny>,
}

#[derive(Deserialize)]
struct FullAnimation {
    #[serde(deserialize_with = "bounded::<_, _, 65536>")]
    channels: Vec<Channel>,
    #[serde(deserialize_with = "bounded::<_, _, 65536>")]
    samplers: Vec<FullSampler>,
}

#[derive(Deserialize)]
struct FullSampler {
    input: usize,
    output: usize,
    #[serde(default)]
    interpolation: FullInterpolation,
}

#[derive(Clone, Copy, Default, Deserialize)]
enum FullInterpolation {
    #[serde(rename = "STEP")]
    Step,
    #[default]
    #[serde(rename = "LINEAR")]
    Linear,
    #[serde(rename = "CUBICSPLINE")]
    CubicSpline,
    #[serde(other)]
    Unsupported,
}

#[derive(Clone, Copy)]
enum AnimAccessorKind {
    Time,
    Vec3,
    Rotation,
    Weights,
}

struct AnimData<'a> {
    bytes: &'a [u8],
    views: &'a [RawView],
    accessors: &'a [RawAccessor],
}

struct AnimElements<'a> {
    src: &'a [u8],
    count: usize,
    component_type: u32,
    normalized: bool,
    width: usize,
    dimensions: usize,
}

impl<'a> AnimData<'a> {
    fn new(
        bin: &'a [u8],
        buffers: &[RawBuffer],
        views: &'a [RawView],
        accessors: &'a [RawAccessor],
    ) -> Result<Self> {
        let [buffer] = buffers else {
            bail!("expected a single embedded buffer");
        };
        ensure!(buffer.uri.is_none(), "external buffers are unsupported");
        let bytes = bin
            .get(..buffer.byte_length)
            .context("truncated binary buffer")?;
        ensure!(bin.len() - bytes.len() < 4, "invalid binary padding");
        Ok(Self {
            bytes,
            views,
            accessors,
        })
    }

    fn elements(&self, index: usize, kind: AnimAccessorKind) -> Result<AnimElements<'a>> {
        let accessor = self
            .accessors
            .get(index)
            .context("invalid accessor index")?;
        ensure!(
            accessor.sparse.is_none(),
            "sparse accessors are unsupported"
        );
        ensure!(accessor.count > 0, "empty animation accessor");
        let view_idx = accessor.buffer_view.context("missing buffer view")?;
        let view = self
            .views
            .get(view_idx)
            .context("invalid buffer view index")?;
        ensure!(view.buffer == 0, "external buffer view");
        ensure!(
            view.byte_stride.is_none(),
            "animation accessor must be tightly packed"
        );
        let width = match accessor.component_type {
            5120 | 5121 => 1,
            5122 | 5123 => 2,
            5126 => 4,
            _ => bail!("invalid animation component type"),
        };
        let (expected_shape, dimensions, allow_packed) = match kind {
            AnimAccessorKind::Time => ("SCALAR", 1, false),
            AnimAccessorKind::Vec3 => ("VEC3", 3, false),
            AnimAccessorKind::Rotation => ("VEC4", 4, true),
            AnimAccessorKind::Weights => ("SCALAR", 1, true),
        };
        ensure!(
            accessor.shape == expected_shape,
            "unexpected animation accessor type"
        );
        let is_float = accessor.component_type == 5126 && !accessor.normalized;
        let is_packed =
            allow_packed && matches!(accessor.component_type, 5120..=5123) && accessor.normalized;
        ensure!(
            (is_float || is_packed)
                && view.byte_offset.is_multiple_of(width)
                && accessor.byte_offset.is_multiple_of(width),
            "invalid animation accessor format"
        );
        let view_bytes = self
            .bytes
            .get(view.byte_offset..)
            .and_then(|slice| slice.get(..view.byte_length))
            .context("buffer view outside binary buffer")?;
        let elem_bytes = width * dimensions;
        let total_bytes = accessor
            .count
            .checked_mul(elem_bytes)
            .context("animation accessor size overflow")?;
        let src = view_bytes
            .get(accessor.byte_offset..)
            .and_then(|slice| slice.get(..total_bytes))
            .context("truncated animation accessor")?;
        Ok(AnimElements {
            src,
            count: accessor.count,
            component_type: accessor.component_type,
            normalized: accessor.normalized,
            width,
            dimensions,
        })
    }
}

impl AnimElements<'_> {
    fn len(&self) -> usize {
        self.count
    }

    fn component(&self, elem: usize, comp: usize) -> Result<f32> {
        let offset = (elem * self.dimensions + comp) * self.width;
        let bytes = &self.src[offset..offset + self.width];
        let val = match self.component_type {
            5120 => {
                let raw = f32::from(i8::from_le_bytes([bytes[0]]));
                if self.normalized {
                    (raw / 127.0).max(-1.0)
                } else {
                    raw
                }
            }
            5121 => f32::from(bytes[0]) / if self.normalized { 255.0 } else { 1.0 },
            5122 => {
                let raw = f32::from(i16::from_le_bytes(bytes.try_into()?));
                if self.normalized {
                    (raw / 32767.0).max(-1.0)
                } else {
                    raw
                }
            }
            5123 => {
                f32::from(u16::from_le_bytes(bytes.try_into()?))
                    / if self.normalized { 65535.0 } else { 1.0 }
            }
            5126 => f32::from_le_bytes(bytes.try_into()?),
            _ => bail!("invalid animation component"),
        };
        ensure!(val.is_finite(), "non-finite animation value");
        Ok(val)
    }

    fn read_scalar(&self, elem: usize) -> Result<f32> {
        self.component(elem, 0)
    }

    fn read_vec3(&self, elem: usize) -> Result<Vec3> {
        Ok(Vec3::new(
            self.component(elem, 0)?,
            self.component(elem, 1)?,
            self.component(elem, 2)?,
        ))
    }

    fn read_vec4(&self, elem: usize) -> Result<Vec4> {
        Ok(Vec4::new(
            self.component(elem, 0)?,
            self.component(elem, 1)?,
            self.component(elem, 2)?,
            self.component(elem, 3)?,
        ))
    }
}

#[derive(Clone, Copy)]
enum ParsedKind {
    Translation,
    Rotation,
    Scale,
    Weights(usize),
}

struct ParsedChannel<'a> {
    node: usize,
    kind: ParsedKind,
    interpolation: ClipInterpolation,
    input: AnimElements<'a>,
    output: AnimElements<'a>,
}

fn mesh_morph_count(doc: &FullAnimationDocument, node: &FullAnimNode) -> usize {
    if let Some(mesh_idx) = node.mesh
        && let Some(mesh) = doc.meshes.get(mesh_idx)
    {
        let prim_targets = mesh.primitives.first().map_or(0, |p| p.targets.len());
        if prim_targets > 0 {
            return prim_targets;
        }
        if !mesh.weights.is_empty() {
            return mesh.weights.len();
        }
    }
    node.weights.len()
}

fn parse_channel_output<'a>(
    doc: &FullAnimationDocument,
    node: &FullAnimNode,
    path: &str,
    output_idx: usize,
    key_count: usize,
    factor: usize,
    data: &AnimData<'a>,
) -> Result<(ParsedKind, AnimElements<'a>)> {
    match path {
        "translation" => {
            ensure!(node.matrix.is_none(), "cannot animate a matrix node");
            let out = data.elements(output_idx, AnimAccessorKind::Vec3)?;
            ensure!(
                key_count.checked_mul(factor) == Some(out.len()),
                "animation key count mismatch"
            );
            Ok((ParsedKind::Translation, out))
        }
        "rotation" => {
            ensure!(node.matrix.is_none(), "cannot animate a matrix node");
            let out = data.elements(output_idx, AnimAccessorKind::Rotation)?;
            ensure!(
                key_count.checked_mul(factor) == Some(out.len()),
                "animation key count mismatch"
            );
            Ok((ParsedKind::Rotation, out))
        }
        "scale" => {
            ensure!(node.matrix.is_none(), "cannot animate a matrix node");
            let out = data.elements(output_idx, AnimAccessorKind::Vec3)?;
            ensure!(
                key_count.checked_mul(factor) == Some(out.len()),
                "animation key count mismatch"
            );
            Ok((ParsedKind::Scale, out))
        }
        "weights" => {
            let out = data.elements(output_idx, AnimAccessorKind::Weights)?;
            let denom = key_count
                .checked_mul(factor)
                .context("animation key count overflow")?;
            ensure!(
                denom > 0 && out.len().is_multiple_of(denom),
                "animation morph weight count mismatch"
            );
            let target_count = out.len() / denom;
            ensure!(
                (1..=256).contains(&target_count),
                "invalid morph target count"
            );
            let mesh_count = mesh_morph_count(doc, node);
            if mesh_count > 0 {
                ensure!(
                    target_count == mesh_count,
                    "animation morph target count mismatch"
                );
            }
            Ok((ParsedKind::Weights(target_count), out))
        }
        _ => bail!("unsupported animation channel path"),
    }
}

fn parse_full_channels<'a>(
    doc: &FullAnimationDocument,
    animation: &FullAnimation,
    data: &AnimData<'a>,
) -> Result<(Vec<ParsedChannel<'a>>, f32)> {
    let mut keys_left = 1_000_000_usize;
    let mut duration = 0.0_f32;
    let mut parsed = Vec::with_capacity(animation.channels.len());

    for channel in &animation.channels {
        let Some(node_id) = channel.target.node else {
            continue;
        };
        let node = doc
            .nodes
            .get(node_id)
            .context("invalid animation target node")?;
        let sampler = animation
            .samplers
            .get(channel.sampler)
            .context("invalid animation sampler")?;
        let interpolation = match sampler.interpolation {
            FullInterpolation::Step => ClipInterpolation::Step,
            FullInterpolation::Linear => ClipInterpolation::Linear,
            FullInterpolation::CubicSpline => ClipInterpolation::CubicSpline,
            FullInterpolation::Unsupported => bail!("unsupported animation interpolation"),
        };
        let factor = if interpolation == ClipInterpolation::CubicSpline {
            3
        } else {
            1
        };
        let input = data.elements(sampler.input, AnimAccessorKind::Time)?;
        let key_count = input.len();
        let (kind, output) = parse_channel_output(
            doc,
            node,
            channel.target.path.as_str(),
            sampler.output,
            key_count,
            factor,
            data,
        )?;
        keys_left = keys_left
            .checked_sub(output.len())
            .context("animation key budget exceeded")?;
        duration = duration.max(input.read_scalar(key_count - 1)?);
        parsed.push(ParsedChannel {
            node: node_id,
            kind,
            interpolation,
            input,
            output,
        });
    }
    ensure!(!parsed.is_empty(), "empty animation");
    Ok((parsed, duration))
}

impl FullClip {
    /// Decode one zero-based `glTF` 2.0 animation from a self-contained GLB.
    /// Supports `STEP`, `LINEAR`, and `CUBICSPLINE` interpolation across
    /// `translation`, `rotation`, `scale`, and `weights` channels.
    ///
    /// # Errors
    /// Rejects invalid GLB framing, unsupported required extensions, out-of-range
    /// clip indices, matrix-node TRS targets, unsupported paths or interpolations,
    /// budget violations, zero duration, or sparse accessors.
    pub fn from_glb(bytes: &[u8], clip_index: usize, looping: bool) -> Result<Self> {
        let (json, bin) = data::split(bytes)?;
        let json_str = std::str::from_utf8(json).context("invalid UTF-8 in animation JSON")?;
        let doc: FullAnimationDocument =
            serde_json::from_str(json_str).context("invalid animation JSON")?;
        ensure!(doc.asset.version == "2.0", "expected glTF 2.0");
        for name in &doc.extensions_required {
            ensure!(
                name.len() <= 256 && SUPPORTED.contains(&name.as_str()),
                "unsupported required GLB extension"
            );
        }
        let animation = doc
            .animations
            .get(clip_index)
            .context("animation index out of range")?;
        ensure!(!animation.channels.is_empty(), "empty animation");
        ensure!(!doc.nodes.is_empty(), "GLB has no nodes");

        let anim_data = AnimData::new(bin, &doc.buffers, &doc.buffer_views, &doc.accessors)?;
        let (channels, duration) = parse_full_channels(&doc, animation, &anim_data)?;

        let mut rest_t = Vec::with_capacity(doc.nodes.len());
        let mut rest_r = Vec::with_capacity(doc.nodes.len());
        let mut rest_s = Vec::with_capacity(doc.nodes.len());
        for node in &doc.nodes {
            if node.matrix.is_some() {
                rest_t.push(Vec3::ZERO);
                rest_r.push(Quat::IDENTITY);
                rest_s.push(Vec3::ONE);
            } else {
                rest_t.push(node.translation.map_or(Vec3::ZERO, Vec3::from_array));
                rest_r.push(node.rotation.map_or(Quat::IDENTITY, Quat::from_array));
                rest_s.push(node.scale.map_or(Vec3::ONE, Vec3::from_array));
            }
        }
        let mut clip = Self::new(&rest_t, &rest_r, &rest_s, duration, looping)?;
        register_rest_morph_weights(&doc, &channels, &mut clip)?;
        populate_full_tracks(channels, &mut clip)?;
        Ok(clip)
    }
}

fn register_rest_morph_weights(
    doc: &FullAnimationDocument,
    channels: &[ParsedChannel<'_>],
    clip: &mut FullClip,
) -> Result<()> {
    // Register rest morph weights for all morphed nodes in deterministic node order
    // so separate clips from the same GLB share identical weight layouts for crossfade.
    let mut node_target_counts = vec![0usize; doc.nodes.len()];
    for (node_idx, node) in doc.nodes.iter().enumerate() {
        node_target_counts[node_idx] = mesh_morph_count(doc, node);
    }
    for chan in channels {
        if let ParsedKind::Weights(count) = chan.kind
            && node_target_counts[chan.node] == 0
        {
            node_target_counts[chan.node] = count;
        }
    }
    let mut rest_w_buf = Vec::new();
    for (node_idx, &count) in node_target_counts.iter().enumerate() {
        if count == 0 {
            continue;
        }
        rest_w_buf.clear();
        rest_w_buf.resize(count, 0.0);
        let node = &doc.nodes[node_idx];
        let source_weights = if !node.weights.is_empty() {
            node.weights.as_slice()
        } else if let Some(mesh_idx) = node.mesh
            && let Some(mesh) = doc.meshes.get(mesh_idx)
            && !mesh.weights.is_empty()
        {
            mesh.weights.as_slice()
        } else {
            &[]
        };
        let copy_len = source_weights.len().min(count);
        rest_w_buf[..copy_len].copy_from_slice(&source_weights[..copy_len]);
        clip.set_node_rest_weights(node_idx, &rest_w_buf)?;
    }
    Ok(())
}

fn populate_full_tracks(channels: Vec<ParsedChannel<'_>>, clip: &mut FullClip) -> Result<()> {
    let mut times = Vec::new();
    let mut vec3s = Vec::new();
    let mut vec4s = Vec::new();
    let mut weights = Vec::new();
    for chan in channels {
        times.clear();
        times.reserve(chan.input.len());
        for idx in 0..chan.input.len() {
            times.push(chan.input.read_scalar(idx)?);
        }
        match chan.kind {
            ParsedKind::Translation => {
                vec3s.clear();
                vec3s.reserve(chan.output.len());
                for idx in 0..chan.output.len() {
                    vec3s.push(chan.output.read_vec3(idx)?);
                }
                clip.add_translation_track(chan.node, &times, &vec3s, chan.interpolation)?;
            }
            ParsedKind::Rotation => {
                vec4s.clear();
                vec4s.reserve(chan.output.len());
                for idx in 0..chan.output.len() {
                    vec4s.push(chan.output.read_vec4(idx)?);
                }
                clip.add_rotation_track(chan.node, &times, &vec4s, chan.interpolation)?;
            }
            ParsedKind::Scale => {
                vec3s.clear();
                vec3s.reserve(chan.output.len());
                for idx in 0..chan.output.len() {
                    vec3s.push(chan.output.read_vec3(idx)?);
                }
                clip.add_scale_track(chan.node, &times, &vec3s, chan.interpolation)?;
            }
            ParsedKind::Weights(target_count) => {
                weights.clear();
                weights.reserve(chan.output.len());
                for idx in 0..chan.output.len() {
                    weights.push(chan.output.read_scalar(idx)?);
                }
                clip.add_weights_track(
                    chan.node,
                    &times,
                    &weights,
                    target_count,
                    chan.interpolation,
                )?;
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::RotationClip;
    use crate::{
        glb::tests::{pack, triangle},
        rigged_glb,
    };
    use glam::{Mat4, Quat, Vec3};
    use serde_json::{Value, json};
    use std::f32::consts::FRAC_1_SQRT_2;

    fn animated() -> (Value, Vec<u8>) {
        let (mut doc, mut bin) = triangle();
        let start = bin.len();
        let arrays = doc["bufferViews"].as_array_mut().unwrap();
        arrays.push(json!({"buffer":0, "byteOffset":start, "byteLength":8}));
        arrays.push(json!({"buffer":0, "byteOffset":start+8, "byteLength":32}));
        let accessors = doc["accessors"].as_array_mut().unwrap();
        accessors.push(json!({"bufferView":2, "componentType":5126, "count":2, "type":"SCALAR", "min":[0], "max":[2]}));
        accessors.push(json!({"bufferView":3, "componentType":5126, "count":2, "type":"VEC4"}));
        bin.extend(
            [
                0.,
                2.,
                0.,
                0.,
                0.,
                1.,
                0.,
                0.,
                -FRAC_1_SQRT_2,
                -FRAC_1_SQRT_2,
            ]
            .into_iter()
            .flat_map(f32::to_le_bytes),
        );
        doc["animations"] = json!([{
            "channels":[{"sampler":0, "target":{"node":0, "path":"rotation"}}],
            "samplers":[{"input":3, "output":4}]
        }]);
        (doc, bin)
    }

    #[test]
    fn embedded_clip_drives_the_imported_rig_and_returns_to_rest() {
        let (mut doc, bin) = animated();
        let mut ignored = doc["animations"][0].clone();
        ignored["samplers"][0]["interpolation"] = json!("STEP");
        doc["animations"].as_array_mut().unwrap().insert(0, ignored);
        let bytes = pack(doc, bin);
        assert!(RotationClip::from_glb(&bytes, 0, true).is_err());
        assert!(RotationClip::from_glb(&bytes, 2, true).is_err());
        let clip = RotationClip::from_glb(&bytes, 1, true).unwrap();
        let (mut scene, mut rig) = rigged_glb(&bytes).unwrap();
        assert_eq!(clip.node_count(), 1);
        assert!((clip.duration() - 2.).abs() < f32::EPSILON);
        let mut pose = rig.rotations();
        clip.sample(1., &mut pose).unwrap();
        rig.pose(&mut scene, &pose).unwrap();
        let x = scene.instances[0].transform.transform_vector3(Vec3::X);
        assert!(x.abs_diff_eq((Vec3::X + Vec3::Y).normalize(), 1e-5));
        clip.sample(2., &mut pose).unwrap();
        rig.pose(&mut scene, &pose).unwrap();
        assert_eq!(scene.instances[0].transform, Mat4::IDENTITY);
    }

    #[test]
    fn normalized_integer_outputs_and_shared_sampler_targets() {
        let (mut doc, mut bin) = animated();
        doc["nodes"] = json!([{"mesh":0, "children":[1]}, {}]);
        doc["animations"][0]["channels"]
            .as_array_mut()
            .unwrap()
            .push(json!({"sampler":0, "target":{"node":1, "path":"rotation"}}));
        doc["animations"][0]["samplers"][0]["interpolation"] = json!("LINEAR");
        doc["accessors"][4]["componentType"] = json!(5120);
        doc["accessors"][4]["normalized"] = json!(true);
        doc["bufferViews"][3]["byteLength"] = json!(8);
        bin.truncate(bin.len() - 32);
        bin.extend([0, 0, 0, 127, 0, 0, 127, 0]);
        let clip = RotationClip::from_glb(&pack(doc, bin), 0, false).unwrap();
        let mut pose = [0.; 8];
        clip.sample(1., &mut pose).unwrap();
        for xyzw in pose.chunks_exact(4) {
            assert!((Quat::from_slice(xyzw) * Vec3::X).abs_diff_eq(Vec3::Y, 1e-5));
        }
    }

    #[test]
    fn rejects_partial_or_invalid_animations() {
        let (doc, mut bin) = animated();
        let channel = &doc["animations"][0]["channels"][0];
        for path in ["translation", "scale", "weights", "pointer"] {
            let mut mixed = doc.clone();
            mixed["animations"][0]["channels"]
                .as_array_mut()
                .unwrap()
                .push(json!({"sampler":0, "target":{"node":0, "path":path}}));
            let err = RotationClip::from_glb(&pack(mixed, bin.clone()), 0, false).unwrap_err();
            assert!(err.to_string().contains("rotation channels"));
        }
        for (path, bad) in [
            ("/animations/0/channels", json!([channel, channel])),
            ("/animations/0/channels/0/sampler", json!(1)),
            ("/animations/0/channels/0/target/node", json!(1)),
            (
                "/animations/0/samplers/0",
                json!({"input":3, "output":4, "interpolation":"CUBICSPLINE"}),
            ),
            ("/nodes/0", json!({"matrix":Mat4::IDENTITY.to_cols_array()})),
            ("/accessors/4/count", json!(1)),
            ("/accessors/4/componentType", json!(5120)),
            ("/accessors/3/componentType", json!(5125)),
            ("/bufferViews/3/byteLength", json!(31)),
        ] {
            let mut invalid = doc.clone();
            *invalid.pointer_mut(path).unwrap() = bad;
            assert!(
                RotationClip::from_glb(&pack(invalid, bin.clone()), 0, false).is_err(),
                "accepted {path}"
            );
        }
        let start = bin.len() - 40;
        for t in [f32::NAN, -1., 2., 3.] {
            bin[start..start + 4].copy_from_slice(&t.to_le_bytes());
            assert!(RotationClip::from_glb(&pack(doc.clone(), bin.clone()), 0, false).is_err());
        }
    }

    #[test]
    fn full_clip_glb_decodes_trs_weights_cubicspline_and_drives_morph_mesh() {
        use crate::clip::FullClip;
        use crate::from_glb;

        let (mut doc, mut bin) = triangle();
        // Append morph target POSITION delta (3 VEC3 floats = 36 bytes) moving every vertex by +Y.
        let delta_off = bin.len();
        for _ in 0..3 {
            for val in [0.0_f32, 2.0, 0.0] {
                bin.extend(val.to_le_bytes());
            }
        }
        // Keyframe times [0.0, 2.0] (8 bytes).
        let time_off = bin.len();
        for val in [0.0_f32, 2.0] {
            bin.extend(val.to_le_bytes());
        }
        // STEP translation: [0,0,0] -> [4,0,0] (24 bytes).
        let trans_off = bin.len();
        for val in [0.0_f32, 0.0, 0.0, 4.0, 0.0, 0.0] {
            bin.extend(val.to_le_bytes());
        }
        // LINEAR scale: [1,1,1] -> [3,3,3] (24 bytes).
        let scale_off = bin.len();
        for val in [1.0_f32, 1.0, 1.0, 3.0, 3.0, 3.0] {
            bin.extend(val.to_le_bytes());
        }
        // CUBICSPLINE rotation (0 -> pi/2 around Z with zero tangents, 6 VEC4 = 96 bytes).
        let rot_off = bin.len();
        let rot_end = Quat::from_rotation_z(std::f32::consts::FRAC_PI_2).to_array();
        for quad in [
            [0.0_f32; 4],
            [0.0, 0.0, 0.0, 1.0],
            [0.0; 4],
            [0.0; 4],
            rot_end,
            [0.0; 4],
        ] {
            for val in quad {
                bin.extend(val.to_le_bytes());
            }
        }
        // CUBICSPLINE morph weight (1 target, 2 keys => 6 scalars = 24 bytes):
        // key 0: in=0, val=0, out=0.5; key 1: in=-0.5, val=1, out=0 -> at t=1 (s=0.5): 0.75.
        let weight_off = bin.len();
        for val in [0.0_f32, 0.0, 0.5, -0.5, 1.0, 0.0] {
            bin.extend(val.to_le_bytes());
        }

        let views = doc["bufferViews"].as_array_mut().unwrap();
        views.push(json!({"buffer": 0, "byteOffset": delta_off, "byteLength": 36}));
        views.push(json!({"buffer": 0, "byteOffset": time_off, "byteLength": 8}));
        views.push(json!({"buffer": 0, "byteOffset": trans_off, "byteLength": 24}));
        views.push(json!({"buffer": 0, "byteOffset": scale_off, "byteLength": 24}));
        views.push(json!({"buffer": 0, "byteOffset": rot_off, "byteLength": 96}));
        views.push(json!({"buffer": 0, "byteOffset": weight_off, "byteLength": 24}));

        let accessors = doc["accessors"].as_array_mut().unwrap();
        accessors.push(json!({"bufferView": 2, "componentType": 5126, "count": 3, "type": "VEC3"}));
        accessors
            .push(json!({"bufferView": 3, "componentType": 5126, "count": 2, "type": "SCALAR"}));
        accessors.push(json!({"bufferView": 4, "componentType": 5126, "count": 2, "type": "VEC3"}));
        accessors.push(json!({"bufferView": 5, "componentType": 5126, "count": 2, "type": "VEC3"}));
        accessors.push(json!({"bufferView": 6, "componentType": 5126, "count": 6, "type": "VEC4"}));
        accessors
            .push(json!({"bufferView": 7, "componentType": 5126, "count": 6, "type": "SCALAR"}));

        doc["meshes"][0]["primitives"][0]["targets"] = json!([{"POSITION": 3}]);
        doc["meshes"][0]["weights"] = json!([0.0]);
        doc["animations"] = json!([{
            "channels": [
                {"sampler": 0, "target": {"node": 0, "path": "translation"}},
                {"sampler": 1, "target": {"node": 0, "path": "scale"}},
                {"sampler": 2, "target": {"node": 0, "path": "rotation"}},
                {"sampler": 3, "target": {"node": 0, "path": "weights"}}
            ],
            "samplers": [
                {"input": 4, "output": 5, "interpolation": "STEP"},
                {"input": 4, "output": 6, "interpolation": "LINEAR"},
                {"input": 4, "output": 7, "interpolation": "CUBICSPLINE"},
                {"input": 4, "output": 8, "interpolation": "CUBICSPLINE"}
            ]
        }]);

        let bytes = pack(doc, bin);
        let clip = FullClip::from_glb(&bytes, 0, false).unwrap();
        assert_eq!(clip.node_count(), 1);
        assert_eq!(clip.weight_count(), 1);
        assert!((clip.duration() - 2.0).abs() < 1e-6);

        let mut pose = clip.rest_pose();
        clip.sample(1.0, &mut pose).unwrap();
        assert_eq!(pose.translations[0], Vec3::ZERO);
        assert!(pose.scales[0].abs_diff_eq(Vec3::splat(2.0), 1e-5));
        assert!(
            pose.rotations[0].abs_diff_eq(Quat::from_rotation_z(std::f32::consts::FRAC_PI_4), 1e-5)
        );
        assert!((pose.weights[0] - 0.75).abs() < 1e-5);

        // Apply sampled morph weight directly to the imported GLB scene, then restore rest!
        let mut scene = from_glb(&bytes).unwrap();
        scene.validate().unwrap();
        assert_eq!(scene.morph_targets.len(), 1);
        scene.apply_morph_weights(0, &pose.weights).unwrap();
        // Base vertex 0 is (0, 0, 0), delta is (0, 2, 0), weight 0.75 => (0, 1.5, 0).
        assert!(
            Vec3::from_array(scene.geometries[0].vertices[0].position)
                .abs_diff_eq(Vec3::new(0.0, 1.5, 0.0), 1e-5)
        );
        clip.sample(0.0, &mut pose).unwrap();
        scene.apply_morph_weights(0, &pose.weights).unwrap();
        assert_eq!(
            Vec3::from_array(scene.geometries[0].vertices[0].position),
            Vec3::ZERO
        );
    }

    #[test]
    fn full_clip_glb_supports_normalized_u8_weights_and_rejects_bad_matrix_trs() {
        use crate::clip::FullClip;

        let (mut doc, mut bin) = triangle();
        let time_off = bin.len();
        for val in [0.0_f32, 1.0] {
            bin.extend(val.to_le_bytes());
        }
        let weight_off = bin.len();
        bin.extend([0u8, 255u8, 0, 0]);
        let views = doc["bufferViews"].as_array_mut().unwrap();
        views.push(json!({"buffer": 0, "byteOffset": time_off, "byteLength": 8}));
        views.push(json!({"buffer": 0, "byteOffset": weight_off, "byteLength": 2}));
        let accessors = doc["accessors"].as_array_mut().unwrap();
        accessors
            .push(json!({"bufferView": 2, "componentType": 5126, "count": 2, "type": "SCALAR"}));
        accessors.push(json!({"bufferView": 3, "componentType": 5121, "normalized": true, "count": 2, "type": "SCALAR"}));
        doc["animations"] = json!([{
            "channels": [{"sampler": 0, "target": {"node": 0, "path": "weights"}}],
            "samplers": [{"input": 3, "output": 4, "interpolation": "LINEAR"}]
        }]);
        let bytes = pack(doc.clone(), bin.clone());
        let clip = FullClip::from_glb(&bytes, 0, true).unwrap();
        let mut pose = clip.rest_pose();
        clip.sample(0.5, &mut pose).unwrap();
        assert!((pose.weights[0] - 0.5).abs() < 1e-5);

        // Matrix node cannot have TRS animation.
        let mut bad_doc = doc;
        bad_doc["nodes"][0] = json!({"matrix": Mat4::IDENTITY.to_cols_array()});
        bad_doc["animations"][0]["channels"][0]["target"]["path"] = json!("translation");
        assert!(FullClip::from_glb(&pack(bad_doc, bin), 0, false).is_err());
    }
}
