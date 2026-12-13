//! Rotation-only animation import. Keep geometry, images and texture decoding
//! out of this path and leave regular scene imports independent of animation data.

use super::{Accessor, Asset, Buffer, Data, Node, Rig, SUPPORTED, View, bounded, data};
use crate::clip::{RotationClip, RotationInterpolation};
use anyhow::{Context, Result, ensure};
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
        let doc: AnimationDocument =
            serde_json::from_slice(json).context("invalid animation JSON")?;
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
}
