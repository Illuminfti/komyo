//! `glTF` 2.0 animation import for [`RotationClip`] and [`FullClip`].
//! Keep geometry, images and texture decoding out of this path and leave
//! regular scene imports independent of animation data.

use super::Rig;
#[cfg(feature = "glb-parse")]
use super::{Accessor, Asset, Buffer, Data, Node, SUPPORTED, View, data};
use crate::clip::FullClip;
#[cfg(feature = "glb-parse")]
use crate::clip::{ClipInterpolation, RotationClip, RotationInterpolation};
#[cfg(feature = "glb-parse")]
use crate::mini_json::{JsonVal, parse_slice as parse_json_slice};
use anyhow::Result;
#[cfg(feature = "glb-parse")]
use anyhow::{Context, bail, ensure};
#[cfg(feature = "glb-parse")]
use glam::Vec4;
use glam::{Mat4, Quat, Vec3};

#[cfg(feature = "glb-parse")]
#[allow(clippy::wildcard_imports)]
mod glb_parse_anim {
    use super::*;

    struct AnimationDocument {
        asset: Asset,
        extensions_required: Vec<String>,
        buffers: Vec<Buffer>,
        buffer_views: Vec<View>,
        accessors: Vec<Accessor>,
        nodes: Vec<Node>,
        animations: Vec<Animation>,
    }

    struct Animation {
        channels: Vec<Channel>,
        samplers: Vec<Sampler>,
    }

    struct Channel {
        sampler: usize,
        target: Target,
    }

    struct Target {
        node: Option<usize>,
        path: String,
    }

    struct Sampler {
        input: usize,
        output: usize,
        interpolation: Interpolation,
    }

    #[derive(Default)]
    enum Interpolation {
        #[default]
        Linear,
        Unsupported,
    }

    impl Channel {
        pub(super) fn from_json(v: &JsonVal) -> Result<Self> {
            let _ = v.req_obj("channel")?;
            let t = v.get("target").context("channel missing target")?;
            let _ = t.req_obj("channel.target")?;
            Ok(Self {
                sampler: v
                    .get("sampler")
                    .context("channel missing sampler")?
                    .req_usize("channel.sampler")?,
                target: Target {
                    node: t
                        .get("node")
                        .filter(|x| !x.is_null())
                        .map(|x| x.req_usize("target.node"))
                        .transpose()?,
                    path: t
                        .get("path")
                        .context("target missing path")?
                        .req_str("target.path")?
                        .to_owned(),
                },
            })
        }
    }

    impl AnimationDocument {
        pub(super) fn from_json(v: &JsonVal) -> Result<Self> {
            let _ = v.req_obj("animationDoc")?;
            let asset = Asset::from_json(v.get("asset").context("missing asset")?)?;
            let mut extensions_required = Vec::new();
            for e in v.opt_bounded_arr("extensionsRequired", 256)? {
                extensions_required.push(e.req_str("extensionsRequired")?.to_owned());
            }
            let mut buffers = Vec::new();
            for b in v.req_bounded_arr("buffers", 1)? {
                buffers.push(Buffer::from_json(b)?);
            }
            let mut buffer_views = Vec::new();
            for bv in v.req_bounded_arr("bufferViews", 131_072)? {
                buffer_views.push(View::from_json(bv)?);
            }
            let mut accessors = Vec::new();
            for ac in v.req_bounded_arr("accessors", 131_072)? {
                accessors.push(Accessor::from_json(ac)?);
            }
            let mut nodes = Vec::new();
            for nd in v.req_bounded_arr("nodes", 65_536)? {
                nodes.push(Node::from_json(nd)?);
            }
            let mut animations = Vec::new();
            for an in v.req_bounded_arr("animations", 1024)? {
                let mut channels = Vec::new();
                for ch in an.req_bounded_arr("channels", 65_536)? {
                    channels.push(Channel::from_json(ch)?);
                }
                let mut samplers = Vec::new();
                for sp in an.req_bounded_arr("samplers", 65_536)? {
                    let interp = match sp.get("interpolation").and_then(JsonVal::as_str) {
                        None | Some("LINEAR") => Interpolation::Linear,
                        Some(_) => Interpolation::Unsupported,
                    };
                    samplers.push(Sampler {
                        input: sp
                            .get("input")
                            .context("sampler missing input")?
                            .req_usize("sampler.input")?,
                        output: sp
                            .get("output")
                            .context("sampler missing output")?
                            .req_usize("sampler.output")?,
                        interpolation: interp,
                    });
                }
                animations.push(Animation { channels, samplers });
            }
            Ok(Self {
                asset,
                extensions_required,
                buffers,
                buffer_views,
                accessors,
                nodes,
                animations,
            })
        }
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
            let val = parse_json_slice(json).context("invalid animation JSON")?;
            let doc = AnimationDocument::from_json(&val).context("invalid animation JSON")?;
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

    struct FullAnimationDocument {
        asset: Asset,
        extensions_required: Vec<String>,
        buffers: Vec<RawBuffer>,
        buffer_views: Vec<RawView>,
        accessors: Vec<RawAccessor>,
        nodes: Vec<FullAnimNode>,
        meshes: Vec<FullAnimMesh>,
        animations: Vec<FullAnimation>,
    }

    struct RawBuffer {
        byte_length: usize,
        uri: Option<String>,
    }

    struct RawView {
        buffer: usize,
        byte_offset: usize,
        byte_length: usize,
        byte_stride: Option<usize>,
    }

    struct RawAccessor {
        buffer_view: Option<usize>,
        byte_offset: usize,
        component_type: u32,
        count: usize,
        shape: String,
        normalized: bool,
        sparse: Option<()>,
    }

    #[derive(Default)]
    struct FullAnimNode {
        mesh: Option<usize>,
        matrix: Option<[f32; 16]>,
        translation: Option<[f32; 3]>,
        rotation: Option<[f32; 4]>,
        scale: Option<[f32; 3]>,
        weights: Vec<f32>,
    }

    #[derive(Default)]
    struct FullAnimMesh {
        primitives: Vec<FullAnimPrimitive>,
        weights: Vec<f32>,
    }

    #[derive(Default)]
    struct FullAnimPrimitive {
        targets: Vec<()>,
    }

    struct FullAnimation {
        channels: Vec<Channel>,
        samplers: Vec<FullSampler>,
    }

    struct FullSampler {
        input: usize,
        output: usize,
        interpolation: FullInterpolation,
    }

    #[derive(Clone, Copy, Default)]
    enum FullInterpolation {
        Step,
        #[default]
        Linear,
        CubicSpline,
        Unsupported,
    }

    impl FullAnimationDocument {
        #[allow(clippy::too_many_lines)]
        pub(super) fn from_json(v: &JsonVal) -> Result<Self> {
            let _ = v.req_obj("fullAnimDoc")?;
            let asset = Asset::from_json(v.get("asset").context("missing asset")?)?;
            let mut extensions_required = Vec::new();
            for e in v.opt_bounded_arr("extensionsRequired", 256)? {
                extensions_required.push(e.req_str("extensionsRequired")?.to_owned());
            }
            let mut buffers = Vec::new();
            for b in v.req_bounded_arr("buffers", 1)? {
                buffers.push(RawBuffer {
                    byte_length: b
                        .get("byteLength")
                        .context("buffer missing byteLength")?
                        .req_usize("buffer.byteLength")?,
                    uri: b.get("uri").and_then(JsonVal::as_str).map(str::to_owned),
                });
            }
            let mut buffer_views = Vec::new();
            for bv in v.req_bounded_arr("bufferViews", 131_072)? {
                buffer_views.push(RawView {
                    buffer: bv
                        .get("buffer")
                        .context("bufferView missing buffer")?
                        .req_usize("bufferView.buffer")?,
                    byte_offset: bv
                        .get("byteOffset")
                        .and_then(JsonVal::as_usize)
                        .unwrap_or(0),
                    byte_length: bv
                        .get("byteLength")
                        .context("bufferView missing byteLength")?
                        .req_usize("bufferView.byteLength")?,
                    byte_stride: bv.get("byteStride").and_then(JsonVal::as_usize),
                });
            }
            let mut accessors = Vec::new();
            for ac in v.req_bounded_arr("accessors", 131_072)? {
                accessors.push(RawAccessor {
                    buffer_view: ac.get("bufferView").and_then(JsonVal::as_usize),
                    byte_offset: ac
                        .get("byteOffset")
                        .and_then(JsonVal::as_usize)
                        .unwrap_or(0),
                    component_type: ac
                        .get("componentType")
                        .context("accessor missing componentType")?
                        .req_u32("accessor.componentType")?,
                    count: ac
                        .get("count")
                        .context("accessor missing count")?
                        .req_usize("accessor.count")?,
                    shape: ac
                        .get("type")
                        .context("accessor missing type")?
                        .req_str("accessor.type")?
                        .to_owned(),
                    normalized: ac
                        .get("normalized")
                        .and_then(JsonVal::as_bool)
                        .unwrap_or(false),
                    sparse: ac.get("sparse").filter(|x| !x.is_null()).map(|_| ()),
                });
            }
            let mut nodes = Vec::new();
            for nd in v.req_bounded_arr("nodes", 65_536)? {
                let mut weights = Vec::new();
                for w in nd.opt_bounded_arr("weights", 256)? {
                    weights.push(w.req_f32("node.weight")?);
                }
                nodes.push(FullAnimNode {
                    mesh: nd.get("mesh").and_then(JsonVal::as_usize),
                    matrix: nd
                        .get("matrix")
                        .filter(|x| !x.is_null())
                        .map(|x| x.req_f32_arr("node.matrix"))
                        .transpose()?,
                    translation: nd
                        .get("translation")
                        .filter(|x| !x.is_null())
                        .map(|x| x.req_f32_arr("node.translation"))
                        .transpose()?,
                    rotation: nd
                        .get("rotation")
                        .filter(|x| !x.is_null())
                        .map(|x| x.req_f32_arr("node.rotation"))
                        .transpose()?,
                    scale: nd
                        .get("scale")
                        .filter(|x| !x.is_null())
                        .map(|x| x.req_f32_arr("node.scale"))
                        .transpose()?,
                    weights,
                });
            }
            let mut meshes = Vec::new();
            for ms in v.opt_bounded_arr("meshes", 16_384)? {
                let mut primitives = Vec::new();
                for p in ms.opt_bounded_arr("primitives", 16_384)? {
                    let targets = vec![(); p.opt_bounded_arr("targets", 256)?.len()];
                    primitives.push(FullAnimPrimitive { targets });
                }
                let mut weights = Vec::new();
                for w in ms.opt_bounded_arr("weights", 256)? {
                    weights.push(w.req_f32("mesh.weight")?);
                }
                meshes.push(FullAnimMesh {
                    primitives,
                    weights,
                });
            }
            let mut animations = Vec::new();
            for an in v.opt_bounded_arr("animations", 1024)? {
                let mut channels = Vec::new();
                for ch in an.req_bounded_arr("channels", 65_536)? {
                    channels.push(Channel::from_json(ch)?);
                }
                let mut samplers = Vec::new();
                for sp in an.req_bounded_arr("samplers", 65_536)? {
                    let interp = match sp.get("interpolation").and_then(JsonVal::as_str) {
                        None | Some("LINEAR") => FullInterpolation::Linear,
                        Some("STEP") => FullInterpolation::Step,
                        Some("CUBICSPLINE") => FullInterpolation::CubicSpline,
                        Some(_) => FullInterpolation::Unsupported,
                    };
                    samplers.push(FullSampler {
                        input: sp
                            .get("input")
                            .context("sampler missing input")?
                            .req_usize("sampler.input")?,
                        output: sp
                            .get("output")
                            .context("sampler missing output")?
                            .req_usize("sampler.output")?,
                        interpolation: interp,
                    });
                }
                animations.push(FullAnimation { channels, samplers });
            }
            Ok(Self {
                asset,
                extensions_required,
                buffers,
                buffer_views,
                accessors,
                nodes,
                meshes,
                animations,
            })
        }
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
            let is_packed = allow_packed
                && matches!(accessor.component_type, 5120..=5123)
                && accessor.normalized;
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
            let val = parse_json_slice(json).context("invalid animation JSON")?;
            let doc = FullAnimationDocument::from_json(&val).context("invalid animation JSON")?;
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

    #[derive(Default)]
    pub(super) struct VrmaDocument {
        pub(super) nodes: Vec<Node>,
        pub(super) extensions: VrmaDocExtensions,
    }

    #[derive(Default)]
    pub(super) struct VrmaDocExtensions {
        pub(super) vrma: Option<VrmaExt>,
    }

    #[derive(Default)]
    pub(super) struct VrmaExt {
        pub(super) humanoid: Option<VrmaHumanoid>,
        pub(super) expressions: Vec<(String, usize)>,
        pub(super) look_at_node: Option<usize>,
    }

    #[derive(Default)]
    pub(super) struct VrmaHumanoid {
        pub(super) human_bones: std::collections::BTreeMap<String, VrmaBoneRef>,
    }

    pub(super) struct VrmaBoneRef {
        pub(super) node: usize,
    }

    impl VrmaDocument {
        pub(super) fn from_json(v: &JsonVal) -> Result<Self> {
            let _ = v.req_obj("VRMA")?;
            let mut nodes = Vec::new();
            for nd in v.opt_bounded_arr("nodes", 65_536)? {
                nodes.push(Node::from_json(nd)?);
            }
            let vrma = v
                .get("extensions")
                .and_then(|e| e.get("VRMC_vrm_animation"))
                .filter(|x| !x.is_null())
                .map(|ext| {
                    let humanoid = ext
                        .get("humanoid")
                        .filter(|x| !x.is_null())
                        .map(|h| {
                            let mut human_bones = std::collections::BTreeMap::new();
                            if let Some(hb) = h.get("humanBones").filter(|x| !x.is_null()) {
                                for (k, val) in hb.req_obj("VRMA.humanBones")? {
                                    let node = val
                                        .get("node")
                                        .context("VRMA bone missing node")?
                                        .req_usize("VRMA.bone.node")?;
                                    human_bones.insert(k.clone(), VrmaBoneRef { node });
                                }
                            }
                            Ok::<_, anyhow::Error>(VrmaHumanoid { human_bones })
                        })
                        .transpose()?;
                    let mut expressions = Vec::new();
                    if let Some(exprs) = ext.get("expressions").filter(|x| !x.is_null()) {
                        for group in ["preset", "custom"] {
                            if let Some(map) = exprs.get(group).filter(|x| !x.is_null()) {
                                for (k, val) in map.req_obj("VRMA.expressions")? {
                                    if let Some(node_val) = val.get("node") {
                                        let node = node_val.req_usize("VRMA.expression.node")?;
                                        expressions.push((k.clone(), node));
                                    }
                                }
                            }
                        }
                    }
                    let look_at_node = ext
                        .get("lookAt")
                        .and_then(|la| la.get("node"))
                        .filter(|x| !x.is_null())
                        .map(|x| x.req_usize("VRMA.lookAt.node"))
                        .transpose()?;
                    Ok::<_, anyhow::Error>(VrmaExt {
                        humanoid,
                        expressions,
                        look_at_node,
                    })
                })
                .transpose()?;
            Ok(Self {
                nodes,
                extensions: VrmaDocExtensions { vrma },
            })
        }
    }
} // mod glb_parse_anim

/// Decoded VRM 1.0 animation (`VRMC_vrm_animation` / `.vrma`) retargetable onto any VRM [`Rig`]
/// via VRM normalized humanoid bone space.
#[derive(Clone)]
pub struct VrmaClip {
    pub(crate) clip: FullClip,
    pub(crate) human_bones: Vec<(String, usize)>,
    pub(crate) rest_world_rotations: Vec<Quat>,
    pub(crate) rest_hips_translation: Vec3,
    pub(crate) hips_parent_world_mat: Mat4,
    pub(crate) hips_node: Option<usize>,
    pub(crate) source_hips_height: f32,
    pub(crate) node_parents: Vec<Option<usize>>,
    /// `(expression_name, node_id)` pairs from `VRMC_vrm_animation.expressions.{preset,custom}`.
    pub(crate) expression_nodes: Vec<(String, usize)>,
    /// Optional gaze target node index from `VRMC_vrm_animation.lookAt.node`.
    pub(crate) look_at_node: Option<usize>,
}

impl VrmaClip {
    /// Decode one `VRMC_vrm_animation` clip from a `.vrma` GLB buffer.
    ///
    /// # Errors
    /// Rejects malformed GLBs, missing `VRMC_vrm_animation` metadata, or invalid animation tracks.
    #[cfg(feature = "glb-parse")]
    #[allow(clippy::too_many_lines)]
    pub fn from_glb(bytes: &[u8], clip_index: usize, looping: bool) -> Result<Self> {
        let clip = FullClip::from_glb(bytes, clip_index, looping)?;
        let (json, _) = data::split(bytes)?;
        let val = parse_json_slice(json).context("invalid VRMA JSON")?;
        let doc = glb_parse_anim::VrmaDocument::from_json(&val).context("invalid VRMA JSON")?;
        let vrma_ext = doc
            .extensions
            .vrma
            .context("GLB lacks VRMC_vrm_animation extension")?;
        let raw_bones = vrma_ext
            .humanoid
            .map(|h| h.human_bones)
            .context("GLB lacks VRMC_vrm_animation humanoid bone mapping")?;
        let raw_expressions = vrma_ext.expressions;
        let raw_look_at_node = vrma_ext.look_at_node;
        ensure!(!raw_bones.is_empty(), "VRMA has no humanoid bones");
        let n = doc.nodes.len();
        let mut node_parents = vec![None; n];
        for (parent_id, node) in doc.nodes.iter().enumerate() {
            for &child in &node.children {
                if child < n {
                    node_parents[child] = Some(parent_id);
                }
            }
        }
        let decompose_node = |nd: &super::Node| -> (Vec3, Quat, glam::Mat4) {
            if let Some(raw) = nd.matrix {
                let mat = glam::Mat4::from_cols_array(&raw);
                let t = mat.w_axis.truncate();
                let sx = mat.x_axis.truncate().length();
                let sy = mat.y_axis.truncate().length();
                let sz = mat.z_axis.truncate().length();
                let r = if sx > 1e-6 && sy > 1e-6 && sz > 1e-6 {
                    let mut lin = glam::Mat3::from_cols(
                        mat.x_axis.truncate() / sx,
                        mat.y_axis.truncate() / sy,
                        mat.z_axis.truncate() / sz,
                    );
                    if lin.determinant() < 0.0 {
                        lin.x_axis = -lin.x_axis;
                    }
                    let q = Quat::from_mat3(&lin);
                    if q.is_finite() && q.length_squared() > 1e-12 {
                        q.normalize()
                    } else {
                        Quat::IDENTITY
                    }
                } else {
                    Quat::IDENTITY
                };
                (t, r, mat)
            } else {
                let t = Vec3::from_array(nd.translation.unwrap_or([0.0; 3]));
                let r = Quat::from_array(nd.rotation.unwrap_or([0.0, 0.0, 0.0, 1.0])).normalize();
                let s = Vec3::from_array(nd.scale.unwrap_or([1.0; 3]));
                (t, r, glam::Mat4::from_scale_rotation_translation(s, r, t))
            }
        };
        let mut rest_world_rotations = vec![Quat::IDENTITY; n];
        let mut rest_world_mats = vec![glam::Mat4::IDENTITY; n];
        let mut rest_local_trans = vec![Vec3::ZERO; n];
        // Simple iterative depth pass to compute rest world rotations & full scaled transforms.
        let mut visited = vec![false; n];
        for _ in 0..n.max(1) {
            let mut progress = false;
            for i in 0..n {
                if visited[i] {
                    continue;
                }
                let ready = node_parents[i].is_none_or(|p| visited[p]);
                if ready {
                    let (lt, lr, lmat) = decompose_node(&doc.nodes[i]);
                    rest_local_trans[i] = lt;
                    if let Some(p) = node_parents[i] {
                        rest_world_rotations[i] = (rest_world_rotations[p] * lr).normalize();
                        rest_world_mats[i] = rest_world_mats[p] * lmat;
                    } else {
                        rest_world_rotations[i] = lr;
                        rest_world_mats[i] = lmat;
                    }
                    visited[i] = true;
                    progress = true;
                }
            }
            if !progress {
                break;
            }
        }
        let mut human_bones = Vec::with_capacity(raw_bones.len());
        let mut hips_node = None;
        for (name, bref) in raw_bones {
            if bref.node < n {
                if name == "hips" {
                    hips_node = Some(bref.node);
                }
                human_bones.push((name, bref.node));
            }
        }
        let rest_hips_translation = hips_node.map_or(Vec3::ZERO, |h| rest_local_trans[h]);
        let hips_parent_world_mat = hips_node
            .and_then(|h| node_parents.get(h).copied().flatten())
            .and_then(|p| rest_world_mats.get(p).copied())
            .unwrap_or(Mat4::IDENTITY);
        let source_hips_height = hips_node
            .map(|h| rest_world_mats[h].w_axis.y.abs())
            .filter(|&y| y.is_finite() && y > 0.05)
            .unwrap_or(1.0);
        let expression_nodes: Vec<(String, usize)> = raw_expressions
            .into_iter()
            .filter(|(_, node_id)| *node_id < n)
            .collect();
        let look_at_node = raw_look_at_node.filter(|&node_id| node_id < n);
        Ok(Self {
            clip,
            human_bones,
            rest_world_rotations,
            rest_hips_translation,
            hips_parent_world_mat,
            hips_node,
            source_hips_height,
            node_parents,
            expression_nodes,
            look_at_node,
        })
    }

    /// Clip duration in seconds.
    #[must_use]
    pub fn duration(&self) -> f32 {
        self.clip.duration()
    }

    /// Whether this VRMA clip drives VRM expressions or gaze `lookAt`.
    #[must_use]
    #[allow(dead_code)]
    pub fn has_expressions_or_look_at(&self) -> bool {
        !self.expression_nodes.is_empty() || self.look_at_node.is_some()
    }

    /// Sample normalized humanoid bone rotations and hips translation delta at `seconds` and
    /// apply them directly onto `target_rig`.
    ///
    /// # Errors
    /// Rejects invalid bone pose transfers.
    pub fn sample_into_rig(&self, seconds: f32, target_rig: &mut Rig) -> Result<()> {
        let mut sampled =
            crate::clip::FullPose::new(self.clip.node_count(), self.clip.weight_count());
        self.clip.sample(seconds, &mut sampled)?;
        let mut names: Vec<&str> = Vec::with_capacity(self.human_bones.len());
        let mut quats: Vec<Quat> = Vec::with_capacity(self.human_bones.len());
        for (name, node_id) in &self.human_bones {
            let Some(&raw_q) = sampled.rotations.get(*node_id) else {
                continue;
            };
            let parent_rw = self
                .node_parents
                .get(*node_id)
                .copied()
                .flatten()
                .and_then(|p| self.rest_world_rotations.get(p).copied())
                .unwrap_or(Quat::IDENTITY);
            let bone_rw = self
                .rest_world_rotations
                .get(*node_id)
                .copied()
                .unwrap_or(Quat::IDENTITY);
            let q_norm = (parent_rw * raw_q.normalize() * bone_rw.inverse()).normalize();
            names.push(name.as_str());
            quats.push(q_norm);
        }
        let hips_delta = self.hips_node.and_then(|h| {
            sampled.translations.get(h).map(|&t| {
                self.hips_parent_world_mat
                    .transform_vector3(t - self.rest_hips_translation)
            })
        });
        target_rig.set_normalized_humanoid_pose(
            &names,
            &quats,
            hips_delta,
            self.source_hips_height,
        )?;
        // Per VRMC_vrm_animation 1.0 spec, each expression node's `translation.x` drives weight in [0, 1].
        for (expr_name, node_id) in &self.expression_nodes {
            if let Some(t) = sampled.translations.get(*node_id) {
                target_rig.set_expression_weight(expr_name, t.x.clamp(0.0, 1.0));
            }
        }
        // Per VRMC_vrm_animation 1.0 spec, lookAt node's translation defines the gaze target.
        // Update `committed_worlds` first so `apply_look_at_world` observes the newly posed head!
        if let Some(la_node) = self.look_at_node
            && let Some(&target_in) = sampled.translations.get(la_node)
            && target_in.is_finite()
        {
            target_rig.eval_current_worlds();
            let target = if target_rig.is_vrm0() {
                Vec3::new(-target_in.x, target_in.y, -target_in.z)
            } else {
                target_in
            };
            let _ = target_rig.apply_look_at_world(target, glam::Mat4::IDENTITY);
        }
        Ok(())
    }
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

    #[test]
    fn vrma_clip_retargets_normalized_humanoid_rotation_and_hips() {
        let (mut doc, bin) = animated();
        doc["nodes"] = json!([{"name": "hips", "translation": [0.0, 1.0, 0.0]}]);
        doc["extensions"] = json!({
            "VRMC_vrm_animation": {
                "specVersion": "1.0",
                "humanoid": {
                    "humanBones": {
                        "hips": {"node": 0}
                    }
                }
            }
        });
        let vrma_bytes = pack(doc.clone(), bin.clone());
        let vrma = super::VrmaClip::from_glb(&vrma_bytes, 0, true).unwrap();
        assert!((vrma.duration() - 2.0).abs() < 1e-5);

        let mut target_doc = doc;
        target_doc["nodes"] = json!([{"name": "hips", "mesh": 0, "translation": [0.0, 0.8, 0.0]}]);
        target_doc["extensions"] = json!({
            "VRMC_vrm": {
                "specVersion": "1.0",
                "humanoid": {
                    "humanBones": {
                        "hips": {"node": 0}
                    }
                }
            }
        });
        let target_bytes = pack(target_doc, bin);
        let (_, mut target_rig) = rigged_glb(&target_bytes).unwrap();
        vrma.sample_into_rig(1.0, &mut target_rig).unwrap();
        let rots = target_rig.current_rotations();
        let q = Quat::from_slice(&rots[0..4]);
        assert!((q * Vec3::X).abs_diff_eq((Vec3::X + Vec3::Y).normalize(), 1e-4));
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn vrma_clip_handles_vrm0_axis_flip_and_expression_look_at_tracks_and_bin_roundtrip() {
        let (mut doc, mut bin) = triangle();
        // Node 0: hips (translation + rotation), Node 1: happy expr (translation.x = 0.75), Node 2: lookAt target
        let t_off = bin.len();
        for v in [0.0_f32, 1.0] {
            bin.extend(v.to_le_bytes());
        }
        let hips_r_off = bin.len();
        let q_90x = Quat::from_rotation_x(std::f32::consts::FRAC_PI_2);
        for q in [Quat::IDENTITY, q_90x] {
            for c in q.to_array() {
                bin.extend(c.to_le_bytes());
            }
        }
        let hips_pos_off = bin.len();
        for p in [[0.0_f32, 1.0, 0.0], [0.2, 1.1, 0.4]] {
            for c in p {
                bin.extend(c.to_le_bytes());
            }
        }
        let expr_t_off = bin.len();
        for p in [[0.0_f32, 0.0, 0.0], [0.75, 0.0, 0.0]] {
            for c in p {
                bin.extend(c.to_le_bytes());
            }
        }
        let look_t_off = bin.len();
        for p in [[0.0_f32, 1.5, 2.0], [0.6, 1.5, 2.0]] {
            for c in p {
                bin.extend(c.to_le_bytes());
            }
        }
        let views = doc["bufferViews"].as_array_mut().unwrap();
        views.push(json!({"buffer": 0, "byteOffset": t_off, "byteLength": 8})); // 2
        views.push(json!({"buffer": 0, "byteOffset": hips_r_off, "byteLength": 32})); // 3
        views.push(json!({"buffer": 0, "byteOffset": hips_pos_off, "byteLength": 24})); // 4
        views.push(json!({"buffer": 0, "byteOffset": expr_t_off, "byteLength": 24})); // 5
        views.push(json!({"buffer": 0, "byteOffset": look_t_off, "byteLength": 24})); // 6
        let accessors = doc["accessors"].as_array_mut().unwrap();
        accessors
            .push(json!({"bufferView": 2, "componentType": 5126, "count": 2, "type": "SCALAR"})); // 3
        accessors.push(json!({"bufferView": 3, "componentType": 5126, "count": 2, "type": "VEC4"})); // 4
        accessors.push(json!({"bufferView": 4, "componentType": 5126, "count": 2, "type": "VEC3"})); // 5
        accessors.push(json!({"bufferView": 5, "componentType": 5126, "count": 2, "type": "VEC3"})); // 6
        accessors.push(json!({"bufferView": 6, "componentType": 5126, "count": 2, "type": "VEC3"})); // 7
        doc["nodes"] = json!([
            {"name": "hips", "translation": [0.0, 1.0, 0.0]},
            {"name": "expr_happy", "translation": [0.0, 0.0, 0.0]},
            {"name": "look_target", "translation": [0.0, 1.5, 2.0]}
        ]);
        doc["animations"] = json!([{
            "channels": [
                {"sampler": 0, "target": {"node": 0, "path": "rotation"}},
                {"sampler": 1, "target": {"node": 0, "path": "translation"}},
                {"sampler": 2, "target": {"node": 1, "path": "translation"}},
                {"sampler": 3, "target": {"node": 2, "path": "translation"}}
            ],
            "samplers": [
                {"input": 3, "output": 4},
                {"input": 3, "output": 5},
                {"input": 3, "output": 6},
                {"input": 3, "output": 7}
            ]
        }]);
        doc["extensions"] = json!({
            "VRMC_vrm_animation": {
                "specVersion": "1.0",
                "humanoid": { "humanBones": { "hips": {"node": 0} } },
                "expressions": { "preset": { "happy": {"node": 1} } },
                "lookAt": { "node": 2 }
            }
        });
        let vrma_bytes = pack(doc.clone(), bin.clone());
        let vrma_raw = super::VrmaClip::from_glb(&vrma_bytes, 0, false).unwrap();
        assert!(vrma_raw.has_expressions_or_look_at());
        // Round-trip through bin_codec KVRM!
        let packed = crate::bin_codec::encode_packed_vrma(&vrma_raw);
        let vrma = crate::bin_codec::decode_packed_vrma(&packed).unwrap();
        assert!(vrma.has_expressions_or_look_at());

        // Legacy VRM 0.x target rig!
        let mut target_doc = doc;
        target_doc["nodes"] = json!([{"name": "hips", "mesh": 0, "translation": [0.0, 1.0, 0.0]}]);
        target_doc["animations"] = json!([]);
        target_doc["extensions"] = json!({
            "VRM": {
                "humanoid": { "humanBones": [{ "bone": "hips", "node": 0 }] },
                "blendShapeMaster": {
                    "blendShapeGroups": [{
                        "name": "Joy",
                        "presetName": "joy",
                        "binds": [{ "mesh": 0, "index": 0, "weight": 100 }]
                    }]
                }
            }
        });
        let target_bytes = pack(target_doc, bin);
        let (mut target_scene, mut rig_vrm0) = rigged_glb(&target_bytes).unwrap();
        assert!(rig_vrm0.is_vrm0());
        vrma.sample_into_rig(1.0, &mut rig_vrm0).unwrap();
        let rots_now = rig_vrm0.current_rotations().to_vec();
        rig_vrm0.pose(&mut target_scene, &rots_now).unwrap();
        // VRM 0.x flips X/Z of normalized rotation: +90 deg X becomes -90 deg X!
        let q = Quat::from_slice(&rig_vrm0.current_rotations()[0..4]);
        let expected = Quat::from_xyzw(-q_90x.x, q_90x.y, -q_90x.z, q_90x.w);
        assert!(
            q.dot(expected).abs() > 0.999,
            "VRM 0.x rotation axis flip failed: got {q:?}, expected {expected:?}"
        );
        // VRM 0.x flips X/Z of hips delta: (+0.2, +0.1, +0.4) -> (-0.2, +0.1, -0.4)
        let hips_w = rig_vrm0.node_worlds()[0].w_axis.truncate();
        assert!(
            hips_w.abs_diff_eq(Vec3::new(-0.2, 1.1, -0.4), 1e-4),
            "VRM 0.x hips delta flip failed: got {hips_w:?}"
        );
        // Expression track `happy` (VRM 0.x preset `joy` -> canonical `happy`) drove weight 0.75!
        let (gw, _) = rig_vrm0.evaluate_expressions();
        let happy_w = gw.get(&0).and_then(|v| v.first()).copied().unwrap_or(0.0);
        assert!(
            (happy_w - 0.75).abs() < 1e-4,
            "VRMA expression weight expected 0.75, got {happy_w}"
        );
    }

    #[test]
    fn vrma_hips_delta_transforms_from_parent_local_to_world_space() {
        // Source VRMA has root parent rotated +90 deg around Y and scaled 2x;
        // hips local +X delta (+0.5) must become world -Z delta (-1.0) after parent transform!
        let mut vrma = super::VrmaClip {
            clip: super::FullClip::new(
                &[Vec3::new(0.0, 0.5, 0.0)],
                &[Quat::IDENTITY],
                &[Vec3::ONE],
                1.0,
                false,
            )
            .unwrap(),
            human_bones: Vec::new(),
            rest_world_rotations: Vec::new(),
            rest_hips_translation: Vec3::new(0.0, 0.5, 0.0),
            hips_parent_world_mat: Mat4::from_scale_rotation_translation(
                Vec3::splat(2.0),
                Quat::from_rotation_y(std::f32::consts::FRAC_PI_2),
                Vec3::ZERO,
            ),
            hips_node: Some(0),
            source_hips_height: 1.0,
            node_parents: vec![None],
            expression_nodes: Vec::new(),
            look_at_node: None,
        };
        let packed = crate::bin_codec::encode_packed_vrma(&vrma);
        vrma = crate::bin_codec::decode_packed_vrma(&packed).unwrap();
        let world_delta = vrma
            .hips_parent_world_mat
            .transform_vector3(Vec3::new(0.5, 0.0, 0.0));
        assert!(
            world_delta.abs_diff_eq(Vec3::new(0.0, 0.0, -1.0), 1e-4),
            "parent-local hips delta failed transform: got {world_delta:?}"
        );
    }
}
