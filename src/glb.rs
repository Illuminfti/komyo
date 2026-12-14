//! Binary glTF 2.0 import for rigid and skinned scenes.
//!
//! Only the selected scene is traversed. Two nodes that reference a mesh share
//! its geometry, and the same authored material always has one editable handle.
//! No external resources are fetched. Required extensions without support fail.
pub(crate) mod animation;
#[cfg(feature = "glb-parse")]
mod data;
#[cfg(feature = "glb-parse")]
mod humanoid;
#[cfg(feature = "glb-parse")]
mod material;
#[cfg(feature = "glb-parse")]
mod meshopt_decode;
pub(crate) mod rig;
pub(crate) mod vrm;

pub use animation::VrmaClip;
#[cfg(all(target_arch = "wasm32", feature = "full"))]
pub(crate) use material::peek_image_dimensions;
#[cfg(feature = "glb-parse")]
pub use material::{extract_glb_image_slices, extract_glb_ktx2_slices};
#[cfg(feature = "glb-parse")]
pub use meshopt_decode::{decode_index_buffer, decode_index_sequence, decode_vertex_buffer};
pub use rig::Rig;
#[cfg(not(all(
    feature = "assets-worker",
    not(feature = "full"),
    not(feature = "webgl")
)))]
pub(crate) use rig::Skinning;
#[cfg(feature = "glb-parse")]
pub use rig::rigged_glb;
#[cfg(feature = "glb-parse")]
use rig::{Binding, Palette};
pub use vrm::{
    SpringBoneSolver, SpringChain, SpringCollider, SpringColliderShape, SpringJoint, VrmExpression,
    VrmExpressionBind, VrmFirstPersonAnnotation, VrmFirstPersonMode, VrmLookAtConfig,
    VrmLookAtRangeMap, VrmMaterialColorBind, VrmSpringBoneConfig,
};

#[cfg(all(test, feature = "glb-parse"))]
mod tests;

#[cfg(feature = "glb-parse")]
use std::cell::RefCell;
#[cfg(feature = "glb-parse")]
use std::collections::BTreeMap;
#[cfg(feature = "glb-parse")]
use std::fmt::Write as _;

#[cfg(feature = "glb-parse")]
use anyhow::{Context, Result, bail, ensure};
use glam::Vec3;
#[cfg(feature = "glb-parse")]
use glam::{Mat3, Mat4, Quat, Vec4};

use crate::Vertex;
#[cfg(feature = "glb-parse")]
use crate::mini_json::{JsonVal, parse_slice as parse_json_slice};
#[cfg(feature = "glb-parse")]
use crate::{
    Geometry, Instance, InstanceState, MorphTarget, MorphTargetData, MorphTargetMesh, Scene,
    Texture, TextureSampler,
};
#[cfg(feature = "glb-parse")]
use data::{Accessor, Buffer, Data, Elements, View};

#[derive(Clone, Default)]
pub(crate) struct Node {
    pub(crate) name: String,
    #[cfg(feature = "glb-parse")]
    pub(crate) mesh: Option<usize>,
    #[cfg(feature = "glb-parse")]
    pub(crate) children: Vec<usize>,
    pub(crate) matrix: Option<[f32; 16]>,
    pub(crate) rotation: Option<[f32; 4]>,
    pub(crate) scale: Option<[f32; 3]>,
    pub(crate) translation: Option<[f32; 3]>,
    #[cfg(feature = "glb-parse")]
    pub(crate) skin: Option<usize>,
    #[cfg(feature = "glb-parse")]
    pub(crate) weights: Vec<f32>,
}

impl Node {
    #[cfg(feature = "glb-parse")]
    pub(crate) fn from_json(v: &JsonVal) -> Result<Self> {
        let _ = v.req_obj("node")?;
        let mut children = Vec::new();
        for c in v.opt_bounded_arr("children", 65_536)? {
            children.push(c.req_usize("node.child")?);
        }
        let mut weights = Vec::new();
        for w in v.opt_bounded_arr("weights", 256)? {
            weights.push(w.req_f32("node.weight")?);
        }
        Ok(Self {
            name: v
                .get("name")
                .and_then(JsonVal::as_str)
                .unwrap_or("")
                .to_owned(),
            mesh: v
                .get("mesh")
                .filter(|x| !x.is_null())
                .map(|x| x.req_usize("node.mesh"))
                .transpose()?,
            children,
            matrix: v
                .get("matrix")
                .filter(|x| !x.is_null())
                .map(|x| x.req_f32_arr("node.matrix"))
                .transpose()?,
            rotation: v
                .get("rotation")
                .filter(|x| !x.is_null())
                .map(|x| x.req_f32_arr("node.rotation"))
                .transpose()?,
            scale: v
                .get("scale")
                .filter(|x| !x.is_null())
                .map(|x| x.req_f32_arr("node.scale"))
                .transpose()?,
            translation: v
                .get("translation")
                .filter(|x| !x.is_null())
                .map(|x| x.req_f32_arr("node.translation"))
                .transpose()?,
            skin: v
                .get("skin")
                .filter(|x| !x.is_null())
                .map(|x| x.req_usize("node.skin"))
                .transpose()?,
            weights,
        })
    }

    #[cfg(feature = "glb-parse")]
    pub(crate) fn local(&self, rotation: Option<Quat>) -> Result<Mat4> {
        if let Some(matrix) = self.matrix {
            ensure!(
                rotation.is_none(),
                "cannot override rotation of a matrix node"
            );
            ensure!(
                self.translation.is_none() && self.rotation.is_none() && self.scale.is_none(),
                "node mixes matrix and TRS"
            );
            let mat = Mat4::from_cols_array(&matrix);
            ensure!(mat.row(3) == Vec4::W, "expected affine node transform");
            return Ok(mat);
        }
        let rotation =
            rotation.unwrap_or_else(|| Quat::from_array(self.rotation.unwrap_or([0., 0., 0., 1.])));
        ensure!(
            (rotation.length_squared() - 1.).abs() < 0.01,
            "invalid node quaternion"
        );
        Ok(Mat4::from_scale_rotation_translation(
            Vec3::from_array(self.scale.unwrap_or([1.; 3])),
            rotation.normalize(),
            Vec3::from_array(self.translation.unwrap_or_default()),
        ))
    }
}

pub(crate) fn flat_normal(triangle: &mut [Vertex]) {
    let [a, b, c] = [0, 1, 2].map(|i| Vec3::from_array(triangle[i].position));
    let normal = (b - a).cross(c - a).try_normalize().unwrap_or(Vec3::Y);
    for v in triangle {
        v.normal = normal.to_array();
    }
}

#[cfg(feature = "glb-parse")]
mod parser {
    use super::*;

    pub(super) const SUPPORTED: &[&str] = &[
        "KHR_materials_unlit",
        "KHR_materials_emissive_strength",
        "KHR_materials_clearcoat",
        "KHR_materials_sheen",
        "KHR_materials_transmission",
        "KHR_materials_ior",
        "KHR_materials_iridescence",
        "KHR_materials_specular",
        "KHR_materials_volume",
        "KHR_materials_anisotropy",
        "KHR_texture_transform",
        "EXT_texture_webp",
        "EXT_meshopt_compression",
        "KHR_texture_basisu",
        "KHR_mesh_quantization",
        "VRMC_materials_mtoon",
        "VRMC_springBone",
        "VRMC_vrm",
        "VRMC_vrm_animation",
        "VRM",
    ];

    pub(super) struct Document {
        pub(super) extensions: humanoid::Extensions,
        pub(super) asset: Asset,
        pub(super) buffers: Vec<Buffer>,
        pub(super) buffer_views: Vec<View>,
        pub(super) accessors: Vec<Accessor>,
        pub(super) scenes: Vec<Roots>,
        pub(super) scene: usize,
        pub(super) nodes: Vec<Node>,
        pub(super) meshes: Vec<Mesh>,
        pub(super) skins: Vec<Skin>,
        pub(super) materials: Vec<material::Description>,
        pub(super) images: Vec<material::Image>,
        pub(super) textures: Vec<material::Source>,
        pub(super) extensions_required: Vec<String>,
        pub(super) extensions_used: Vec<String>,
        pub(super) animations: Option<()>,
        pub(super) samplers: Vec<material::Sampler>,
    }

    pub(super) struct Asset {
        pub(super) version: String,
    }

    impl Asset {
        pub(super) fn from_json(v: &JsonVal) -> Result<Self> {
            let _ = v.req_obj("asset")?;
            Ok(Self {
                version: v
                    .get("version")
                    .context("asset missing version")?
                    .req_str("asset.version")?
                    .to_owned(),
            })
        }
    }

    pub(super) struct Roots {
        pub(super) nodes: Vec<usize>,
    }

    pub(super) struct Skin {
        pub(super) joints: Vec<usize>,
        pub(super) inverse_bind_matrices: Option<usize>,
    }

    #[derive(Default)]
    struct MeshExtras {
        target_names: Vec<String>,
    }

    pub(super) struct Mesh {
        primitives: Vec<Primitive>,
        weights: Vec<f32>,
        extras: MeshExtras,
    }

    struct Primitive {
        attributes: Attributes,
        indices: Option<usize>,
        mode: Option<u32>,
        material: Option<usize>,
        targets: Vec<MorphAttributes>,
        extensions: PrimitiveExtensions,
    }

    #[derive(Default)]
    struct PrimitiveExtensions {
        draco: Option<DracoPrimitiveExt>,
    }

    struct DracoPrimitiveExt {
        buffer_view: usize,
        attributes: BTreeMap<String, u32>,
    }

    impl DracoPrimitiveExt {
        fn from_json(v: &JsonVal) -> Result<Self> {
            let _ = v.req_obj("KHR_draco_mesh_compression")?;
            let buffer_view = v
                .get("bufferView")
                .context("draco missing bufferView")?
                .req_usize("draco.bufferView")?;
            let mut attributes = BTreeMap::new();
            if let Some(a) = v.get("attributes").filter(|x| !x.is_null()) {
                for (k, val) in a.req_obj("draco.attributes")? {
                    attributes.insert(k.clone(), val.req_u32("draco.attribute")?);
                }
            }
            Ok(Self {
                buffer_view,
                attributes,
            })
        }
    }

    impl Document {
        #[allow(clippy::too_many_lines)]
        fn from_json(v: &JsonVal) -> Result<Self> {
            let _ = v.req_obj("glTF")?;
            let asset = Asset::from_json(v.get("asset").context("missing asset")?)?;
            let extensions = match v.get("extensions").filter(|x| !x.is_null()) {
                Some(e) => humanoid::Extensions::from_json(e)?,
                None => humanoid::Extensions::default(),
            };
            let mut buffers = Vec::new();
            for b in v.req_bounded_arr("buffers", 64)? {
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
            let mut scenes = Vec::new();
            for sc in v.req_bounded_arr("scenes", 1024)? {
                let mut nodes = Vec::new();
                for n in sc.req_bounded_arr("nodes", 65_536)? {
                    nodes.push(n.req_usize("scene.node")?);
                }
                scenes.push(Roots { nodes });
            }
            let scene = v
                .get("scene")
                .filter(|x| !x.is_null())
                .map(|x| x.req_usize("scene"))
                .transpose()?
                .unwrap_or(0);
            let mut nodes = Vec::new();
            for nd in v.req_bounded_arr("nodes", 65_536)? {
                nodes.push(Node::from_json(nd)?);
            }
            let mut meshes = Vec::new();
            for ms in v.req_bounded_arr("meshes", 16_384)? {
                let mut primitives = Vec::new();
                for p in ms.req_bounded_arr("primitives", 16_384)? {
                    let attrs = Attributes::from_json(
                        p.get("attributes")
                            .context("primitive missing attributes")?,
                    )?;
                    let mut targets = Vec::new();
                    for t in p.opt_bounded_arr("targets", 256)? {
                        targets.push(MorphAttributes::from_json(t)?);
                    }
                    let draco = p
                        .get("extensions")
                        .and_then(|e| e.get("KHR_draco_mesh_compression"))
                        .filter(|x| !x.is_null())
                        .map(DracoPrimitiveExt::from_json)
                        .transpose()?;
                    primitives.push(Primitive {
                        attributes: attrs,
                        indices: p
                            .get("indices")
                            .filter(|x| !x.is_null())
                            .map(|x| x.req_usize("primitive.indices"))
                            .transpose()?,
                        mode: p
                            .get("mode")
                            .filter(|x| !x.is_null())
                            .map(|x| x.req_u32("primitive.mode"))
                            .transpose()?,
                        material: p
                            .get("material")
                            .filter(|x| !x.is_null())
                            .map(|x| x.req_usize("primitive.material"))
                            .transpose()?,
                        targets,
                        extensions: PrimitiveExtensions { draco },
                    });
                }
                let mut weights = Vec::new();
                for w in ms.opt_bounded_arr("weights", 256)? {
                    weights.push(w.req_f32("mesh.weight")?);
                }
                let mut target_names = Vec::new();
                if let Some(ex) = ms.get("extras").filter(|x| !x.is_null()) {
                    for nm in ex.opt_bounded_arr("targetNames", 256)? {
                        target_names.push(nm.req_str("mesh.extras.targetName")?.to_owned());
                    }
                }
                meshes.push(Mesh {
                    primitives,
                    weights,
                    extras: MeshExtras { target_names },
                });
            }
            let mut skins = Vec::new();
            for sk in v.opt_bounded_arr("skins", 1024)? {
                let mut joints = Vec::new();
                for j in sk.req_bounded_arr("joints", 65_536)? {
                    joints.push(j.req_usize("skin.joint")?);
                }
                skins.push(Skin {
                    joints,
                    inverse_bind_matrices: sk
                        .get("inverseBindMatrices")
                        .filter(|x| !x.is_null())
                        .map(|x| x.req_usize("skin.inverseBindMatrices"))
                        .transpose()?,
                });
            }
            let mut materials = Vec::new();
            for m in v.opt_bounded_arr("materials", 8192)? {
                materials.push(material::Description::from_json(m)?);
            }
            let mut images = Vec::new();
            for im in v.opt_bounded_arr("images", 4096)? {
                images.push(material::Image::from_json(im)?);
            }
            let mut textures = Vec::new();
            for t in v.opt_bounded_arr("textures", 8192)? {
                textures.push(material::Source::from_json(t)?);
            }
            let mut extensions_required = Vec::new();
            for e in v.opt_bounded_arr("extensionsRequired", 256)? {
                extensions_required.push(e.req_str("extensionsRequired")?.to_owned());
            }
            let mut extensions_used = Vec::new();
            for e in v.opt_bounded_arr("extensionsUsed", 256)? {
                extensions_used.push(e.req_str("extensionsUsed")?.to_owned());
            }
            let animations = v.get("animations").filter(|x| !x.is_null()).map(|_| ());
            let mut samplers = Vec::new();
            for s in v.opt_bounded_arr("samplers", 8192)? {
                samplers.push(material::Sampler::from_json(s)?);
            }
            Ok(Self {
                extensions,
                asset,
                buffers,
                buffer_views,
                accessors,
                scenes,
                scene,
                nodes,
                meshes,
                skins,
                materials,
                images,
                textures,
                extensions_required,
                extensions_used,
                animations,
                samplers,
            })
        }
    }

    /// Metadata describing one `KHR_draco_mesh_compression` primitive inside a GLB,
    /// allowing external (e.g. browser Draco WASM) pre-decoding before scene import.
    #[derive(Clone, Debug, PartialEq, Eq)]
    #[cfg_attr(feature = "serde-wire", derive(serde::Serialize))]
    pub struct DracoPrimitiveInfo {
        pub mesh_index: usize,
        pub primitive_index: usize,
        pub buffer_view: usize,
        pub glb_byte_offset: Option<usize>,
        pub byte_length: usize,
        pub indices_accessor: Option<usize>,
        pub attributes: BTreeMap<String, u32>,
    }

    struct DracoInspectBufferView {
        buffer: usize,
        byte_offset: usize,
        byte_length: usize,
    }

    #[derive(Default)]
    struct DracoInspectPrimitive {
        indices: Option<usize>,
        extensions: PrimitiveExtensions,
    }

    #[derive(Default)]
    struct DracoInspectMesh {
        primitives: Vec<DracoInspectPrimitive>,
    }

    struct DracoInspectDoc {
        asset: Asset,
        buffer_views: Vec<DracoInspectBufferView>,
        meshes: Vec<DracoInspectMesh>,
    }

    impl DracoInspectDoc {
        fn from_json(v: &JsonVal) -> Result<Self> {
            let _ = v.req_obj("glTF")?;
            let asset = Asset::from_json(v.get("asset").context("missing asset")?)?;
            let mut buffer_views = Vec::new();
            for bv in v.opt_bounded_arr("bufferViews", 131_072)? {
                buffer_views.push(DracoInspectBufferView {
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
                });
            }
            let mut meshes = Vec::new();
            for ms in v.opt_bounded_arr("meshes", 16_384)? {
                let mut primitives = Vec::new();
                for p in ms.opt_bounded_arr("primitives", 16_384)? {
                    let draco = p
                        .get("extensions")
                        .and_then(|e| e.get("KHR_draco_mesh_compression"))
                        .filter(|x| !x.is_null())
                        .map(DracoPrimitiveExt::from_json)
                        .transpose()?;
                    primitives.push(DracoInspectPrimitive {
                        indices: p.get("indices").and_then(JsonVal::as_usize),
                        extensions: PrimitiveExtensions { draco },
                    });
                }
                meshes.push(DracoInspectMesh { primitives });
            }
            Ok(Self {
                asset,
                buffer_views,
                meshes,
            })
        }
    }

    /// Inspect a GLB for `KHR_draco_mesh_compression` primitives and return their `bufferView`,
    /// byte slice locations, and Draco attribute IDs so callers (such as the JS browser loader)
    /// can pre-decode them via Draco WASM before scene import.
    ///
    /// # Errors
    /// Rejects malformed GLB framing, invalid JSON, unsupported `glTF` versions, excessive metadata
    /// counts, or out-of-range Draco `bufferView` indices and byte ranges.
    pub fn inspect_draco_primitives(bytes: &[u8]) -> Result<Vec<DracoPrimitiveInfo>> {
        let (json, bin) = data::split(bytes)?;
        let bin_offset = 28_usize
            .checked_add(json.len())
            .context("GLB offset overflow")?;
        let val = parse_json_slice(json).context("invalid glTF JSON")?;
        let doc = DracoInspectDoc::from_json(&val).context("invalid glTF JSON")?;
        ensure!(doc.asset.version == "2.0", "expected glTF 2.0");
        ensure!(
            doc.buffer_views.len() <= 131_072 && doc.meshes.len() <= 16_384,
            "GLB metadata exceeds limits"
        );

        let mut out = Vec::new();
        for (mesh_index, mesh) in doc.meshes.into_iter().enumerate() {
            for (primitive_index, prim) in mesh.primitives.into_iter().enumerate() {
                let Some(draco) = prim.extensions.draco else {
                    continue;
                };
                ensure!(draco.attributes.len() <= 64, "too many Draco attributes");
                let bv = doc
                    .buffer_views
                    .get(draco.buffer_view)
                    .context("invalid Draco bufferView index")?;
                let glb_byte_offset = if bv.buffer == 0 {
                    let bin_end = bv
                        .byte_offset
                        .checked_add(bv.byte_length)
                        .context("Draco bufferView overflow")?;
                    ensure!(bin_end <= bin.len(), "Draco bufferView outside BIN chunk");
                    let glb_off = bin_offset
                        .checked_add(bv.byte_offset)
                        .context("Draco GLB offset overflow")?;
                    ensure!(
                        glb_off
                            .checked_add(bv.byte_length)
                            .is_some_and(|end| end <= bytes.len()),
                        "Draco bufferView outside GLB"
                    );
                    Some(glb_off)
                } else {
                    None
                };
                out.push(DracoPrimitiveInfo {
                    mesh_index,
                    primitive_index,
                    buffer_view: draco.buffer_view,
                    glb_byte_offset,
                    byte_length: bv.byte_length,
                    indices_accessor: prim.indices,
                    attributes: draco.attributes,
                });
            }
        }
        Ok(out)
    }

    fn format_draco_attrs(attrs: &BTreeMap<String, u32>) -> String {
        let mut out = String::new();
        for (idx, (name, id)) in attrs.iter().enumerate() {
            if idx > 0 {
                out.push_str(", ");
            }
            let _ = write!(out, "{name}:{id}");
        }
        out
    }

    fn format_draco_diagnostics(primitives: &[DracoPrimitiveInfo]) -> String {
        if primitives.is_empty() {
            return "KHR_draco_mesh_compression requires pre-decoding via Draco WASM before import"
                .to_owned();
        }
        let mut msg = format!(
            "KHR_draco_mesh_compression requires pre-decoding ({} primitive(s): ",
            primitives.len()
        );
        for (idx, prim) in primitives.iter().enumerate() {
            if idx > 0 {
                msg.push_str("; ");
            }
            let attrs = format_draco_attrs(&prim.attributes);
            let _ = write!(
                msg,
                "mesh {} primitive {} bufferView={} byteLength={} glbOffset={:?} indices={:?} attributes=[{attrs}]",
                prim.mesh_index,
                prim.primitive_index,
                prim.buffer_view,
                prim.byte_length,
                prim.glb_byte_offset,
                prim.indices_accessor
            );
        }
        msg.push_str("); use inspect_draco_primitives to decode via Draco WASM");
        msg
    }

    fn format_single_draco_error(mesh_idx: usize, draco: &DracoPrimitiveExt) -> String {
        let attrs = format_draco_attrs(&draco.attributes);
        format!(
            "KHR_draco_mesh_compression requires pre-decoding (mesh {mesh_idx} bufferView={} attributes=[{attrs}]); use inspect_draco_primitives to decode via Draco WASM",
            draco.buffer_view
        )
    }

    #[derive(Hash, Clone, Copy, PartialEq, Eq)]
    struct MorphAttributes {
        position: Option<usize>,
        normal: Option<usize>,
    }

    impl MorphAttributes {
        fn from_json(v: &JsonVal) -> Result<Self> {
            let _ = v.req_obj("morphTarget")?;
            Ok(Self {
                position: v
                    .get("POSITION")
                    .filter(|x| !x.is_null())
                    .map(|x| x.req_usize("morphTarget.POSITION"))
                    .transpose()?,
                normal: v
                    .get("NORMAL")
                    .filter(|x| !x.is_null())
                    .map(|x| x.req_usize("morphTarget.NORMAL"))
                    .transpose()?,
            })
        }
    }

    #[derive(Hash, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
    struct Attributes {
        position: usize,
        normal: Option<usize>,
        uv: Option<usize>,
        uv1: Option<usize>,
        color: Option<usize>,
        joints: Option<usize>,
        weights: Option<usize>,
        more_joints: Option<usize>,
    }

    impl Attributes {
        fn from_json(v: &JsonVal) -> Result<Self> {
            let _ = v.req_obj("attributes")?;
            let opt = |k: &str| -> Result<Option<usize>> {
                v.get(k)
                    .filter(|x| !x.is_null())
                    .map(|x| x.req_usize(k))
                    .transpose()
            };
            Ok(Self {
                position: v
                    .get("POSITION")
                    .context("primitive attributes missing POSITION")?
                    .req_usize("POSITION")?,
                normal: opt("NORMAL")?,
                uv: opt("TEXCOORD_0")?,
                uv1: opt("TEXCOORD_1")?,
                color: opt("COLOR_0")?,
                joints: opt("JOINTS_0")?,
                weights: opt("WEIGHTS_0")?,
                more_joints: opt("JOINTS_1")?,
            })
        }
    }

    pub(super) struct Importer<'a> {
        pub(super) doc: &'a Document,
        pub(super) data: Data<'a>,
        pub(super) scene: Scene,
        pub(super) vrm: vrm::VrmMetadata,
        #[allow(clippy::type_complexity)]
        geometries: Vec<((Attributes, Option<usize>, Option<usize>), usize)>,
        mesh_geometries: Vec<Vec<usize>>,
        node_geometries: Vec<Vec<usize>>,
        rig: Rig,
        palette_normals: Vec<Option<Vec<Mat3>>>,
        retain_rig: bool,
        pub(super) honor_mipmaps: bool,
        rig_vertices_left: usize,
        pub(super) materials: Vec<Option<usize>>,
        pub(super) default_material: Option<usize>,
        pub(super) images: Vec<((usize, TextureSampler), usize)>,
        pub(super) decoded_images: Vec<Option<usize>>,
        pub(super) predecoded: Vec<Option<Texture>>,
        pub(super) pretranscoded_ktx2: Vec<Option<crate::CompressedTexture>>,
        pub(super) predecoded_sources: Vec<Option<usize>>,
        pub(super) png_scratch: material::PngScratch,
        pub(super) edge: u32,
        pub(super) pixel_budget: u64,
        pub(super) held_bytes: usize,
        pub(super) encoded_bytes_left: usize,
        submitted_indices_left: usize,
        vertices_left: usize,
        indices_left: usize,
        morph_deltas_left: usize,
    }

    thread_local! {
        static PREDECODED_SLOT: RefCell<Vec<Option<Texture>>> = const { RefCell::new(Vec::new()) };
        static PRETRANSCODED_KTX2_SLOT: RefCell<Vec<Option<crate::CompressedTexture>>> =
            const { RefCell::new(Vec::new()) };
        static PREDECODED_SOURCES: RefCell<Vec<Option<usize>>> = const { RefCell::new(Vec::new()) };
    }

    struct PredecodedGuard;

    impl Drop for PredecodedGuard {
        fn drop(&mut self) {
            PREDECODED_SLOT.with(|slot| slot.borrow_mut().clear());
            PRETRANSCODED_KTX2_SLOT.with(|slot| slot.borrow_mut().clear());
            PREDECODED_SOURCES.with(|slot| slot.borrow_mut().clear());
        }
    }

    /// Load a self-contained binary `glTF` using externally pretranscoded KTX2 textures indexed by
    /// `glTF` image slot (`None` slots fall back to built-in decoding).
    ///
    /// # Errors
    /// Returns an error on malformed input, invalid pre-transcoded textures, unsupported required
    /// features, or budget exhaustion.
    pub fn from_glb_with_pretranscoded_ktx2(
        bytes: &[u8],
        pretranscoded: Vec<Option<crate::CompressedTexture>>,
    ) -> Result<Scene> {
        PRETRANSCODED_KTX2_SLOT.with(|slot| *slot.borrow_mut() = pretranscoded);
        let _guard = PredecodedGuard;
        from_glb(bytes)
    }

    /// Decode a rigged GLB using externally pretranscoded KTX2 textures indexed by `glTF` image slot
    /// (`None` slots fall back to built-in decoding).
    ///
    /// # Errors
    /// Returns an error if import, rig validation, or budget checks fail.
    pub fn rigged_glb_with_pretranscoded_ktx2(
        bytes: &[u8],
        pretranscoded: Vec<Option<crate::CompressedTexture>>,
    ) -> Result<(Scene, Rig)> {
        PRETRANSCODED_KTX2_SLOT.with(|slot| *slot.borrow_mut() = pretranscoded);
        let _guard = PredecodedGuard;
        rigged_glb(bytes)
    }

    /// Load a self-contained binary `glTF` using externally decoded RGBA images
    /// indexed by `glTF` image slot (`None` slots fall back to built-in decoding).
    ///
    /// # Errors
    /// Returns an error on malformed input, invalid pre-decoded textures,
    /// unsupported required features, or budget exhaustion.
    pub fn from_glb_with_images(bytes: &[u8], predecoded: Vec<Option<Texture>>) -> Result<Scene> {
        Ok(import_with_images(bytes, 1024, &[], false, predecoded, false)?.0)
    }

    /// Decode a rigged GLB using externally decoded RGBA images indexed by `glTF`
    /// image slot (`None` slots fall back to built-in decoding).
    ///
    /// # Errors
    /// Returns an error if import, pre-decoded texture validation, or rig
    /// validation fails or budgets are exceeded.
    pub fn rigged_glb_with_images(
        bytes: &[u8],
        predecoded: Vec<Option<Texture>>,
    ) -> Result<(Scene, Rig)> {
        PREDECODED_SLOT.with(|slot| *slot.borrow_mut() = predecoded);
        let _guard = PredecodedGuard;
        rigged_glb(bytes)
    }

    #[cfg(target_arch = "wasm32")]
    pub(crate) fn from_glb_with_predecoded_mapped(
        bytes: &[u8],
        pretranscoded: Vec<Option<crate::CompressedTexture>>,
        predecoded: Vec<Option<Texture>>,
    ) -> Result<(Scene, Vec<Option<usize>>)> {
        PRETRANSCODED_KTX2_SLOT.with(|slot| *slot.borrow_mut() = pretranscoded);
        let _guard = PredecodedGuard;
        let scene = import_with_images(bytes, 1024, &[], false, predecoded, true)?.0;
        let sources = PREDECODED_SOURCES.with(RefCell::take);
        Ok((scene, sources))
    }

    #[cfg(target_arch = "wasm32")]
    pub(crate) fn rigged_glb_with_predecoded_mapped(
        bytes: &[u8],
        pretranscoded: Vec<Option<crate::CompressedTexture>>,
        predecoded: Vec<Option<Texture>>,
    ) -> Result<(Scene, Rig, Vec<Option<usize>>)> {
        PRETRANSCODED_KTX2_SLOT.with(|slot| *slot.borrow_mut() = pretranscoded);
        let _guard = PredecodedGuard;
        let (scene, mut rig) = import_with_images(bytes, 1024, &[], true, predecoded, true)?;
        rig.finalize();
        let sources = PREDECODED_SOURCES.with(RefCell::take);
        Ok((scene, rig, sources))
    }

    /// Load a self-contained binary glTF file with a 1024-pixel texture edge limit.
    ///
    /// # Errors
    /// Returns an error on malformed input, unsupported required features or budget exhaustion.
    pub fn from_glb(bytes: &[u8]) -> Result<Scene> {
        from_glb_with_texture_limit(bytes, 1024)
    }

    /// Load binary glTF, shrinking textures to fit within `max_edge` pixels.
    ///
    /// Input limits are 256 MiB total, 8 MiB JSON, 4096 pixels per image edge,
    /// 128 megapixels decoded, and 128 MiB of retained texture pixels. Geometry
    /// budgets count 2M vertices and 12M indices across distinct buffers, with
    /// at most 262,144 instances or 32M triangles after instancing. At most 65,536
    /// nodes, 16,384 unique geometries and 512 resident textures are accepted.
    ///
    /// # Errors
    /// Fails for `max_edge` outside 1..=4096, invalid ranges, over-budget assets,
    /// external data, or unsupported features such as sparse accessors.
    pub fn from_glb_with_texture_limit(bytes: &[u8], max_edge: u32) -> Result<Scene> {
        from_glb_with_pose(bytes, max_edge, &[])
    }

    /// Load one pose, replacing local TRS rotations by glTF node index.
    ///
    /// Skinned vertices are baked in world coordinates with up to four influences.
    /// This API is for pose snapshots. It reimports textures and geometry on each call.
    ///
    /// # Errors
    /// In addition to [`from_glb_with_texture_limit`] errors, rejects duplicate or
    /// unreachable overrides, non-unit quaternions and overrides of matrix nodes.
    pub fn from_glb_with_pose(
        bytes: &[u8],
        max_edge: u32,
        rotations: &[(usize, Quat)],
    ) -> Result<Scene> {
        Ok(import(bytes, max_edge, rotations, false)?.0)
    }

    pub(super) fn import(
        bytes: &[u8],
        max_edge: u32,
        rotations: &[(usize, Quat)],
        retain_rig: bool,
    ) -> Result<(Scene, Rig)> {
        let predecoded = PREDECODED_SLOT.with(RefCell::take);
        import_with_images(bytes, max_edge, rotations, retain_rig, predecoded, false)
    }

    #[allow(clippy::too_many_lines)]
    fn import_with_images(
        bytes: &[u8],
        max_edge: u32,
        rotations: &[(usize, Quat)],
        retain_rig: bool,
        predecoded: Vec<Option<Texture>>,
        honor_mipmaps: bool,
    ) -> Result<(Scene, Rig)> {
        ensure!(
            (1..=4096).contains(&max_edge),
            "texture edge must be in 1..=4096"
        );
        let (json, bin) = data::split(bytes)?;
        let val = parse_json_slice(json).context("invalid glTF JSON")?;
        let mut doc = Document::from_json(&val).context("invalid glTF JSON")?;
        ensure!(doc.asset.version == "2.0", "expected glTF 2.0");
        ensure!(
            doc.extensions_required
                .iter()
                .chain(&doc.extensions_used)
                .all(|name| name.len() <= 256),
            "excessive extension name"
        );
        let joint_count: usize = doc.skins.iter().map(|s| s.joints.len()).sum();
        ensure!(joint_count <= 131_072, "skin matrix budget exceeded");
        for name in &doc.extensions_required {
            if name == "KHR_draco_mesh_compression" {
                let draco_primitives = inspect_draco_primitives(bytes)?;
                bail!("{}", format_draco_diagnostics(&draco_primitives));
            }
            ensure!(
                SUPPORTED.contains(&name.as_str()),
                "unsupported required extension {name}"
            );
        }
        let vrm = std::mem::take(&mut doc.extensions).extract_vrm(doc.nodes.len())?;
        let front_yaw = vrm.front_yaw;
        ensure!(front_yaw.is_finite(), "invalid scene orientation");
        let mut scene = Scene {
            front_yaw,
            ..Scene::default()
        };
        let mut used_exts: Vec<&str> = doc.extensions_used.iter().map(String::as_str).collect();
        crate::compact_sort_by(&mut used_exts, Ord::cmp);
        used_exts.dedup();
        for name in used_exts {
            if !SUPPORTED.contains(&name) {
                scene
                    .warnings
                    .push(format!("Ignored optional extension {name}"));
            }
        }
        let pretranscoded_ktx2 = PRETRANSCODED_KTX2_SLOT.with(RefCell::take);
        let mut importer = Importer {
            doc: &doc,
            data: Data::new(bin, &doc.buffers, &doc.buffer_views, &doc.accessors)?,
            scene,
            vrm,
            geometries: Vec::new(),
            mesh_geometries: vec![Vec::new(); doc.meshes.len()],
            node_geometries: vec![Vec::new(); doc.nodes.len()],
            rig: Rig::default(),
            palette_normals: vec![None; doc.skins.len()],
            retain_rig,
            honor_mipmaps,
            rig_vertices_left: 500_000,
            materials: vec![None; doc.materials.len()],
            default_material: None,
            images: Vec::new(),
            decoded_images: vec![None; doc.images.len()],
            predecoded,
            pretranscoded_ktx2,
            predecoded_sources: Vec::new(),
            #[allow(clippy::default_constructed_unit_structs)]
            png_scratch: material::PngScratch::default(),
            edge: max_edge,
            pixel_budget: 128 << 20,
            held_bytes: 128 << 20,
            encoded_bytes_left: 256 << 20,
            submitted_indices_left: 96_000_000,
            vertices_left: 2_000_000,
            indices_left: 12_000_000,
            morph_deltas_left: 16_000_000,
        };
        if doc.animations.is_some() {
            importer.warn("Animations are ignored. Using the default pose");
        }
        importer.walk(rotations)?;
        let Importer {
            scene,
            mut rig,
            mut vrm,
            mesh_geometries,
            node_geometries,
            materials,
            predecoded_sources,
            ..
        } = importer;
        PREDECODED_SOURCES.with(|slot| *slot.borrow_mut() = predecoded_sources);
        if retain_rig {
            for expr in &mut vrm.expressions {
                let mut expanded = Vec::with_capacity(expr.binds.len());
                for bind in expr.binds.drain(..) {
                    if bind.geometry.is_some() {
                        expanded.push(bind);
                        continue;
                    }
                    let via_node = bind
                        .node
                        .and_then(|n| node_geometries.get(n))
                        .filter(|v| !v.is_empty());
                    let via_node_mesh = bind
                        .node
                        .and_then(|n| doc.nodes.get(n))
                        .and_then(|nd| nd.mesh)
                        .and_then(|m| mesh_geometries.get(m))
                        .filter(|v| !v.is_empty());
                    let via_mesh = bind
                        .mesh
                        .and_then(|m| mesh_geometries.get(m))
                        .filter(|v| !v.is_empty());
                    if let Some(geoms) = via_node.or(via_node_mesh).or(via_mesh)
                        && !geoms.is_empty()
                    {
                        let mut pushed = false;
                        for &g in geoms {
                            if scene.morph_targets_for(g).is_some()
                                || scene.morph_targets.iter().any(|mt| mt.geometry == g)
                            {
                                let mut b = bind.clone();
                                b.geometry = Some(g);
                                expanded.push(b);
                                pushed = true;
                            }
                        }
                        if !pushed {
                            let mut b = bind;
                            b.geometry = Some(geoms[0]);
                            expanded.push(b);
                        }
                    } else {
                        expanded.push(bind);
                    }
                }
                expr.binds = expanded;
                for mc in &mut expr.material_color_binds {
                    if let Some(m) = mc.material {
                        mc.material = materials.get(m).copied().flatten();
                    } else if let Some(name) = mc.material_name.as_deref() {
                        mc.material = scene.materials.iter().position(|mat| mat.name == name);
                    }
                }
            }
            rig.nodes = doc.nodes;
            rig.humanoid = vrm.humanoid;
            rig.expressions = vrm.expressions;
            rig.look_at = vrm.look_at;
            rig.is_vrm0 = vrm.is_legacy;
            if !vrm.spring_bones.is_empty() {
                let mut spring_bones = vrm.spring_bones;
                if vrm.is_legacy {
                    vrm::expand_legacy_spring_chains(&mut spring_bones, &rig.nodes);
                }
                rig.set_spring_bones(spring_bones);
            }
        }
        Ok((scene, rig))
    }

    fn palette_is_identity(palette: &[Mat4]) -> bool {
        const EPS: f32 = 1e-5;
        let ident = Mat4::IDENTITY.to_cols_array();
        palette.iter().all(|mat| {
            let cols = mat.to_cols_array();
            cols.iter()
                .zip(ident)
                .all(|(&val, target)| (val - target).abs() <= EPS)
        })
    }

    fn precompute_normal_matrices(palette: &[Mat4]) -> Vec<Mat3> {
        palette
            .iter()
            .map(|&mat| {
                let linear = Mat3::from_mat4(mat);
                let det = linear.determinant();
                if det.is_finite() && det != 0.0 {
                    linear.inverse().transpose()
                } else {
                    linear
                }
            })
            .collect()
    }

    #[inline]
    fn skin_vertex_fast(
        vertex: &mut Vertex,
        palette: &[Mat4],
        normal_mats: &[Mat3],
        joints: [u16; 4],
        weights: [f32; 4],
        transform_normal: bool,
    ) -> Result<()> {
        let pal_len = palette.len();
        ensure!(
            usize::from(joints[0]) < pal_len
                && usize::from(joints[1]) < pal_len
                && usize::from(joints[2]) < pal_len
                && usize::from(joints[3]) < pal_len,
            "joint index outside skin palette"
        );
        ensure!(
            weights[0] >= 0.0
                && weights[1] >= 0.0
                && weights[2] >= 0.0
                && weights[3] >= 0.0
                && weights[0].is_finite()
                && weights[1].is_finite()
                && weights[2].is_finite()
                && weights[3].is_finite(),
            "invalid skin weight"
        );
        let sum = weights[0] + weights[1] + weights[2] + weights[3];
        ensure!(sum.is_finite(), "skin weight sum overflow");
        if sum == 0.0 {
            return Ok(());
        }
        if normal_mats.is_empty() {
            return Ok(());
        }

        let pos = Vec3::from_array(vertex.position);
        let normal = Vec3::from_array(vertex.normal);

        // Fast path for single-bone vertices (~40% of rigged characters):
        // avoids Mat4 blending and Mat3 cofactor/inversion completely.
        let single_slot = if weights[1] == 0.0 && weights[2] == 0.0 && weights[3] == 0.0 {
            Some(usize::from(joints[0]))
        } else if weights[0] == 0.0 && weights[2] == 0.0 && weights[3] == 0.0 {
            Some(usize::from(joints[1]))
        } else if weights[0] == 0.0 && weights[1] == 0.0 && weights[3] == 0.0 {
            Some(usize::from(joints[2]))
        } else if weights[0] == 0.0 && weights[1] == 0.0 && weights[2] == 0.0 {
            Some(usize::from(joints[3]))
        } else {
            None
        };

        if let Some(joint) = single_slot {
            let position = palette[joint].transform_point3(pos);
            ensure!(position.is_finite(), "invalid skinned position");
            if transform_normal {
                ensure!(normal.is_finite(), "invalid skin normal");
                let transformed = normal_mats[joint] * normal;
                vertex.normal = transformed.try_normalize().unwrap_or(normal).to_array();
            }
            vertex.position = position.to_array();
            return Ok(());
        }

        // Multi-bone path: blend only the 3x4 affine columns (every palette entry has
        // row 3 == Vec4::W validated on construction) and use division-free cofactors.
        let inv_sum = 1.0 / sum;
        let mut col_x = Vec3::ZERO;
        let mut col_y = Vec3::ZERO;
        let mut col_z = Vec3::ZERO;
        let mut col_t = Vec3::ZERO;
        for (joint, weight) in joints.into_iter().zip(weights) {
            if weight > 0.0 {
                let mat = palette[usize::from(joint)];
                let scaled = weight * inv_sum;
                col_x += mat.x_axis.truncate() * scaled;
                col_y += mat.y_axis.truncate() * scaled;
                col_z += mat.z_axis.truncate() * scaled;
                col_t += mat.w_axis.truncate() * scaled;
            }
        }
        ensure!(
            col_x.is_finite() && col_y.is_finite() && col_z.is_finite() && col_t.is_finite(),
            "invalid skin transform"
        );
        let position = col_x * pos.x + col_y * pos.y + col_z * pos.z + col_t;
        ensure!(position.is_finite(), "invalid skinned position");
        if transform_normal {
            ensure!(normal.is_finite(), "invalid skin normal");
            let adj_x = col_y.cross(col_z);
            let adj_y = col_z.cross(col_x);
            let adj_z = col_x.cross(col_y);
            let det = col_x.dot(adj_x);
            let transformed = if det.is_finite() && det != 0.0 {
                (adj_x * normal.x + adj_y * normal.y + adj_z * normal.z) * det.signum()
            } else {
                col_x * normal.x + col_y * normal.y + col_z * normal.z
            };
            vertex.normal = transformed.try_normalize().unwrap_or(normal).to_array();
        }
        vertex.position = position.to_array();
        Ok(())
    }

    impl Importer<'_> {
        fn warn(&mut self, warning: &str) {
            if !self.scene.warnings.iter().any(|w| w == warning) {
                self.scene.warnings.push(warning.to_owned());
            }
        }

        fn walk(&mut self, rotations: &[(usize, Quat)]) -> Result<()> {
            let doc = self.doc;
            let roots = doc.scenes.get(doc.scene).context("invalid scene index")?;
            let mut overrides: Vec<Option<Quat>> = vec![None; doc.nodes.len()];
            let mut override_rem = 0usize;
            for &(id, q) in rotations {
                ensure!(
                    id < doc.nodes.len() && overrides[id].is_none(),
                    "invalid or repeated rotation index"
                );
                overrides[id] = Some(q);
                override_rem += 1;
            }
            let mut worlds = vec![None; doc.nodes.len()];
            let mut renderables = Vec::new();
            let mut stack: Vec<_> = roots
                .nodes
                .iter()
                .rev()
                .map(|&id| (id, None::<usize>))
                .collect();
            while let Some((id, parent)) = stack.pop() {
                let node = doc.nodes.get(id).context("invalid node index")?;
                ensure!(worlds[id].is_none(), "cycle or repeated node {id}");
                let base = parent.and_then(|i| worlds[i]).unwrap_or(Mat4::IDENTITY);
                let ov = overrides[id].take();
                if ov.is_some() {
                    override_rem -= 1;
                }
                let world = base * node.local(ov)?;
                if self.retain_rig {
                    self.rig.order.push((id, parent));
                }
                worlds[id] = Some(world);
                ensure!(world.is_finite(), "non-finite world transform");
                if let Some(mesh) = node.mesh {
                    renderables.push((id, mesh, node.skin, world));
                }
                ensure!(
                    node.children.len() <= doc.nodes.len().saturating_sub(stack.len()),
                    "invalid node hierarchy"
                );
                stack.extend(node.children.iter().rev().map(|&child| (child, Some(id))));
            }
            ensure!(
                override_rem == 0,
                "rotation targets a node outside this scene"
            );
            // Resolve joints after walking all roots, including siblings that
            // appear later than the mesh in the file.
            if self.rig.palettes.len() < doc.skins.len() {
                self.rig.palettes.resize_with(doc.skins.len(), || None);
            }
            for (id, mesh, skin, world) in renderables {
                if let Some(index) = skin {
                    let source = doc.skins.get(index).context("invalid skin index")?;
                    if self.rig.palettes[index].is_none() {
                        let palette = Palette::new(source, &worlds, &self.data, self.retain_rig)?;
                        let normals = if palette_is_identity(&palette.matrices) {
                            Vec::new()
                        } else {
                            precompute_normal_matrices(&palette.matrices)
                        };
                        self.rig.palettes[index] = Some(palette);
                        self.palette_normals[index] = Some(normals);
                    }
                }
                let mesh_idx = mesh;
                let mesh = doc.meshes.get(mesh_idx).context("invalid mesh index")?;
                let initial_weights = if doc.nodes[id].weights.is_empty() {
                    mesh.weights.as_slice()
                } else {
                    doc.nodes[id].weights.as_slice()
                };
                for primitive in &mesh.primitives {
                    self.add(primitive, id, mesh_idx, world, skin, initial_weights)
                        .with_context(|| format!("node {id}"))?;
                }
            }
            if self.retain_rig {
                self.rig.staged_worlds = worlds;
            }
            ensure!(!self.scene.instances.is_empty(), "scene has no triangles");
            Ok(())
        }

        fn add_morphed_geometry(
            &mut self,
            p: &Primitive,
            skin: Option<usize>,
            initial_weights: &[f32],
        ) -> Result<usize> {
            ensure!(self.scene.geometries.len() < 16_384, "too many geometries");
            let (mut geometry, morph, uv1_attr) = self.geometry(p, skin, initial_weights)?;
            let id = self.scene.geometries.len();
            let mut gpu_morph_data = None;
            if let Some(mut morph_mesh) = morph {
                morph_mesh.geometry = id;
                if (1..=crate::MAX_MORPH_TARGETS).contains(&morph_mesh.targets.len()) {
                    gpu_morph_data =
                        Some(build_gpu_morph_data(&morph_mesh, geometry.vertices.len()));
                }
                if morph_mesh.weights.iter().any(|&w| w.abs() > f32::EPSILON) {
                    let init = morph_mesh.weights.clone();
                    morph_mesh.apply_weights(&mut geometry, &init)?;
                    if p.attributes.normal.is_none() && morph_mesh.base_normals.is_empty() {
                        for triangle in geometry.vertices.chunks_exact_mut(3) {
                            flat_normal(triangle);
                        }
                    }
                }
                self.scene.morph_targets.push(morph_mesh);
            }
            self.scene.geometries.push(geometry);
            if let Some(uv1_data) = uv1_attr {
                self.scene.set_geometry_custom_attr(
                    id,
                    0,
                    crate::CustomVertexAttr {
                        name: "a_uv1".to_owned(),
                        data: uv1_data,
                        divisor: 0,
                    },
                )?;
            }
            if let Some(data) = gpu_morph_data {
                self.scene.set_morph_targets(id, data)?;
            }
            Ok(id)
        }

        #[allow(clippy::too_many_lines)]
        fn add(
            &mut self,
            p: &Primitive,
            node: usize,
            mesh_idx: usize,
            world: Mat4,
            skin: Option<usize>,
            initial_weights: &[f32],
        ) -> Result<()> {
            if let Some(draco) = &p.extensions.draco {
                bail!("{}", format_single_draco_error(mesh_idx, draco));
            }
            ensure!(
                self.scene.instances.len() < 262_144,
                "instance budget exceeded"
            );
            ensure!(
                p.mode.unwrap_or(4) == 4,
                "only triangle lists are supported"
            );
            let geometry = if p.targets.is_empty() {
                let key = (p.attributes, p.indices, skin);
                if let Some(&(_, id)) = self.geometries.iter().find(|(k, _)| *k == key) {
                    id
                } else {
                    ensure!(self.scene.geometries.len() < 16_384, "too many geometries");
                    let (geometry, _, uv1_attr) = self.geometry(p, skin, &[])?;
                    let id = self.scene.geometries.len();
                    self.scene.geometries.push(geometry);
                    if let Some(uv1_data) = uv1_attr {
                        self.scene.set_geometry_custom_attr(
                            id,
                            0,
                            crate::CustomVertexAttr {
                                name: "a_uv1".to_owned(),
                                data: uv1_data,
                                divisor: 0,
                            },
                        )?;
                    }
                    self.geometries.push((key, id));
                    id
                }
            } else {
                self.add_morphed_geometry(p, skin, initial_weights)?
            };
            let mg = &mut self.mesh_geometries[mesh_idx];
            if !mg.contains(&geometry) {
                mg.push(geometry);
            }
            let ng = &mut self.node_geometries[node];
            if !ng.contains(&geometry) {
                ng.push(geometry);
            }
            if self.retain_rig
                && !p.targets.is_empty()
                && !self.doc.meshes[mesh_idx].extras.target_names.is_empty()
            {
                self.rig
                    .morph_target_names
                    .entry(geometry)
                    .or_insert_with(|| self.doc.meshes[mesh_idx].extras.target_names.clone());
            }
            self.submitted_indices_left = self
                .submitted_indices_left
                .checked_sub(self.scene.geometries[geometry].indices.len())
                .context("instanced triangle budget exceeded")?;
            let material = self.material(p.material)?;
            let m = &self.scene.materials[material];
            if p.attributes.uv.is_none()
                && (m.base_map.is_some()
                    || m.normal_map.is_some()
                    || m.mr_map.is_some()
                    || m.emissive_map.is_some()
                    || m.occlusion.is_some())
            {
                self.warn("Missing TEXCOORD_0 on textured geometry. Using (0, 0)");
            }
            let transform = if skin.is_some() {
                Mat4::IDENTITY
            } else {
                ensure!(crate::affine(world), "singular or invalid transform");
                world
            };
            if self.retain_rig {
                self.rig
                    .draws
                    .push((geometry, skin.is_none().then_some(node)));
            }
            self.scene.instances.push(Instance {
                geometry,
                material,
                transform,
            });
            if self.vrm.has_first_person_layers() {
                let inst_idx = self.scene.instances.len() - 1;
                let mode = self.vrm.first_person_mode_for(node, mesh_idx);
                if mode == VrmFirstPersonMode::Auto
                    && let Some(skin_id) = skin
                    && let Some(split_res) = self.try_split_first_person_head(geometry, skin_id)
                {
                    match split_res {
                        FirstPersonSplit::AllHead => {
                            self.scene.set_instance_state(
                                inst_idx,
                                InstanceState {
                                    layer_mask: VrmFirstPersonMode::ThirdPersonOnly.layer_mask(),
                                    ..InstanceState::default()
                                },
                            )?;
                            if self.retain_rig {
                                self.rig.first_person_head_instances.push(inst_idx);
                            }
                        }
                        FirstPersonSplit::Partitioned => {
                            self.scene.set_instance_state(
                                inst_idx,
                                InstanceState {
                                    layer_mask: VrmFirstPersonMode::Both.layer_mask(),
                                    ..InstanceState::default()
                                },
                            )?;
                        }
                    }
                } else {
                    self.scene.set_instance_state(
                        inst_idx,
                        InstanceState {
                            layer_mask: mode.layer_mask(),
                            ..InstanceState::default()
                        },
                    )?;
                    if mode == VrmFirstPersonMode::ThirdPersonOnly && self.retain_rig {
                        self.rig.first_person_head_instances.push(inst_idx);
                    }
                }
            }
            Ok(())
        }

        fn collect_head_subtree(&self) -> Vec<bool> {
            let mut set = vec![false; self.doc.nodes.len()];
            let head_root = self
                .vrm
                .humanoid
                .get("head")
                .copied()
                .or_else(|| self.vrm.look_at.as_ref().and_then(|l| l.first_person_bone));
            let Some(root) = head_root else {
                return set;
            };
            let mut stack = vec![root];
            while let Some(id) = stack.pop() {
                if let Some(slot) = set.get_mut(id)
                    && !*slot
                {
                    *slot = true;
                    if let Some(n) = self.doc.nodes.get(id) {
                        for &child in &n.children {
                            stack.push(child);
                        }
                    }
                }
            }
            set
        }

        fn try_split_first_person_head(
            &mut self,
            geometry: usize,
            skin_id: usize,
        ) -> Option<FirstPersonSplit> {
            if !self.retain_rig {
                return None;
            }
            let head_nodes = self.collect_head_subtree();
            if !head_nodes.iter().any(|&v| v) {
                return None;
            }
            let skin_def = self.doc.skins.get(skin_id)?;
            let binding_idx = self
                .rig
                .bindings
                .iter()
                .rposition(|b| b.geometry() == geometry)?;
            let is_head_joint: Vec<bool> = skin_def
                .joints
                .iter()
                .map(|&j_node| head_nodes.get(j_node).copied().unwrap_or(false))
                .collect();
            let influences = self.rig.bindings[binding_idx].influences();
            let is_head_vert = |vi: u32| -> bool {
                let Some(inf) = influences.get(vi as usize) else {
                    return false;
                };
                inf.joints.iter().zip(inf.weights.iter()).any(|(&j, &w)| {
                    w > 1e-4 && is_head_joint.get(usize::from(j)).copied().unwrap_or(false)
                })
            };
            let src_indices = &self.scene.geometries[geometry].indices;
            let mut body_indices = Vec::with_capacity(src_indices.len());
            let mut head_indices = Vec::new();
            for tri in src_indices.chunks_exact(3) {
                if is_head_vert(tri[0]) || is_head_vert(tri[1]) || is_head_vert(tri[2]) {
                    head_indices.extend_from_slice(tri);
                } else {
                    body_indices.extend_from_slice(tri);
                }
            }
            if head_indices.is_empty() {
                return None;
            }
            if body_indices.is_empty() {
                return Some(FirstPersonSplit::AllHead);
            }
            let body_count = body_indices.len();
            body_indices.extend_from_slice(&head_indices);
            self.scene.geometries[geometry].indices = body_indices;
            self.rig
                .first_person_head_ranges
                .push((geometry, body_count));
            Some(FirstPersonSplit::Partitioned)
        }

        #[allow(clippy::type_complexity, clippy::too_many_lines)]
        fn geometry(
            &mut self,
            p: &Primitive,
            skin: Option<usize>,
            initial_weights: &[f32],
        ) -> Result<(Geometry, Option<MorphTargetMesh>, Option<Vec<[f32; 4]>>)> {
            let attributes = p.attributes;
            let position = self.data.elements(attributes.position, "VEC3")?;
            let vertex_count = position.len();
            let normal = checked_attr(&self.data, attributes.normal, "VEC3", vertex_count)?;
            let uv = checked_attr(&self.data, attributes.uv, "VEC2", vertex_count)?;
            let uv1 = checked_attr(&self.data, attributes.uv1, "VEC2", vertex_count)?;
            let color = checked_attr(&self.data, attributes.color, "COLOR", vertex_count)?;
            let skin_accessors = if let Some(id) = skin {
                ensure!(
                    attributes.more_joints.is_none(),
                    "at most four influences per vertex are supported"
                );
                let joints = checked_attr(&self.data, attributes.joints, "JOINTS", vertex_count)?
                    .context("missing JOINTS_0")?;
                let weights = checked_attr(&self.data, attributes.weights, "VEC4", vertex_count)?
                    .context("missing WEIGHTS_0")?;
                Some((id, joints, weights))
            } else {
                None
            };
            let flat = normal.is_none();
            let mut indices = read_indices(
                &self.data,
                p,
                vertex_count,
                flat,
                &mut self.indices_left,
                &mut self.vertices_left,
            )?;
            let source_indices =
                (flat && (!p.targets.is_empty() || uv1.is_some())).then(|| indices.clone());
            let count = indices.len();
            let bind_len = if flat { count } else { vertex_count };
            let mut binding = make_binding(
                skin.filter(|_| self.retain_rig),
                self.scene.geometries.len(),
                flat,
                bind_len,
                &mut self.rig_vertices_left,
            )?;
            let skinning = skin_accessors.map(|(id, joints, weights)| {
                (
                    &self.rig.palettes[id]
                        .as_ref()
                        .expect("skin palette")
                        .matrices,
                    self.palette_normals[id].as_ref().expect("skin normals"),
                    joints,
                    weights,
                )
            });

            let mut read = |i| -> Result<Vertex> {
                let mut vertex = Vertex {
                    position: position.read(i)?,
                    normal: match &normal {
                        Some(v) => v.read(i)?,
                        None => [0.; 3],
                    },
                    uv: match &uv {
                        Some(v) => v.read(i)?,
                        None => [0.; 2],
                    },
                    color: match &color {
                        Some(v) => v.read(i)?,
                        None => [1.; 4],
                    },
                };
                if let Some((palette, normal_mats, joints, weights)) = &skinning {
                    let influence = crate::motion::Influence {
                        joints: joints.joints(i),
                        weights: weights.read(i)?,
                    };
                    if let Some(binding) = binding.as_mut() {
                        binding.push(vertex, influence);
                    }
                    skin_vertex_fast(
                        &mut vertex,
                        palette,
                        normal_mats,
                        influence.joints,
                        influence.weights,
                        !flat,
                    )?;
                }
                Ok(vertex)
            };
            let vertices = collect_vertices(flat, count, vertex_count, &mut indices, &mut read)?;
            if let Some(binding) = binding {
                self.rig.bindings.push(binding);
            }
            let uv1_attr = if let Some(uv1_el) = uv1 {
                let mut out = Vec::with_capacity(vertices.len());
                if flat && let Some(src) = source_indices.as_deref() {
                    for &idx in src {
                        let v: [f32; 2] = uv1_el.read(idx as usize)?;
                        out.push([v[0], v[1], 0.0, 0.0]);
                    }
                } else {
                    for i in 0..vertex_count {
                        let v: [f32; 2] = uv1_el.read(i)?;
                        out.push([v[0], v[1], 0.0, 0.0]);
                    }
                }
                Some(out)
            } else {
                None
            };
            let morph = (!p.targets.is_empty())
                .then(|| {
                    self.build_morph_mesh(
                        p,
                        vertex_count,
                        flat,
                        source_indices.as_deref(),
                        &vertices,
                        initial_weights,
                    )
                })
                .transpose()?;
            Ok((Geometry { vertices, indices }, morph, uv1_attr))
        }

        fn build_morph_mesh(
            &mut self,
            p: &Primitive,
            vertex_count: usize,
            flat: bool,
            source_indices: Option<&[u32]>,
            vertices: &[Vertex],
            initial_weights: &[f32],
        ) -> Result<MorphTargetMesh> {
            ensure!(
                initial_weights.iter().all(|w| w.is_finite()),
                "non-finite morph weight"
            );

            let mut targets = Vec::with_capacity(p.targets.len());
            let mut has_normal_deltas = false;
            for target in &p.targets {
                let positions = if let Some(pos_id) = target.position {
                    self.data
                        .read_morph_vec3(pos_id, vertex_count, flat, source_indices)?
                } else {
                    Vec::new()
                };
                let normals = if let Some(norm_id) = target.normal {
                    let n =
                        self.data
                            .read_morph_vec3(norm_id, vertex_count, flat, source_indices)?;
                    if !n.is_empty() {
                        has_normal_deltas = true;
                    }
                    n
                } else {
                    Vec::new()
                };
                let used = positions.len().saturating_add(normals.len());
                self.morph_deltas_left = self
                    .morph_deltas_left
                    .checked_sub(used)
                    .context("morph target budget exceeded")?;
                targets.push(MorphTarget { positions, normals });
            }

            let base_positions = vertices.iter().map(|v| v.position).collect();
            let base_normals = if has_normal_deltas {
                vertices.iter().map(|v| v.normal).collect()
            } else {
                Vec::new()
            };
            let mut weights = vec![0.0_f32; targets.len()];
            let copy_len = initial_weights.len().min(weights.len());
            weights[..copy_len].copy_from_slice(&initial_weights[..copy_len]);

            Ok(MorphTargetMesh {
                geometry: 0,
                base_positions,
                base_normals,
                targets,
                weights,
            })
        }
    }

    enum FirstPersonSplit {
        AllHead,
        Partitioned,
    }

    fn build_gpu_morph_data(morph_mesh: &MorphTargetMesh, vertex_count: usize) -> MorphTargetData {
        let target_count = morph_mesh.targets.len();
        let mut position_deltas = Vec::with_capacity(target_count.saturating_mul(vertex_count));
        let has_normals = morph_mesh
            .targets
            .iter()
            .any(|t| t.normals.len() == vertex_count);
        let mut normal_deltas = if has_normals {
            Vec::with_capacity(target_count.saturating_mul(vertex_count))
        } else {
            Vec::new()
        };
        for target in &morph_mesh.targets {
            if target.positions.len() == vertex_count {
                position_deltas.extend_from_slice(&target.positions);
            } else {
                position_deltas.resize(position_deltas.len() + vertex_count, [0.0; 3]);
            }
            if has_normals {
                if target.normals.len() == vertex_count {
                    normal_deltas.extend_from_slice(&target.normals);
                } else {
                    normal_deltas.resize(normal_deltas.len() + vertex_count, [0.0; 3]);
                }
            }
        }
        MorphTargetData {
            target_count,
            position_deltas: std::sync::Arc::new(position_deltas),
            normal_deltas: std::sync::Arc::new(normal_deltas),
            weights: morph_mesh.weights.clone(),
        }
    }

    fn read_indices(
        data: &Data<'_>,
        p: &Primitive,
        vertex_count: usize,
        flat: bool,
        indices_left: &mut usize,
        vertices_left: &mut usize,
    ) -> Result<Vec<u32>> {
        let elements = p
            .indices
            .map(|id| data.elements(id, "SCALAR"))
            .transpose()?;
        let count = elements.as_ref().map_or(vertex_count, Elements::len);
        ensure!(
            count > 0 && count <= 9_000_000 && count.is_multiple_of(3),
            "incomplete triangle"
        );
        *indices_left = indices_left
            .checked_sub(count)
            .context("index budget exceeded")?;
        let needed = if flat {
            count.max(vertex_count)
        } else {
            vertex_count
        };
        *vertices_left = vertices_left
            .checked_sub(needed)
            .context("vertex budget exceeded")?;

        match elements {
            Some(data) => data.indices(vertex_count),
            None => Ok((0..u32::try_from(vertex_count)?).collect()),
        }
    }

    fn make_binding(
        skin: Option<usize>,
        geometry_index: usize,
        flat: bool,
        len: usize,
        rig_vertices_left: &mut usize,
    ) -> Result<Option<Binding>> {
        let Some(id) = skin else {
            return Ok(None);
        };
        *rig_vertices_left = rig_vertices_left
            .checked_sub(len)
            .context("live rig vertex budget exceeded")?;
        Ok(Some(Binding::new(geometry_index, id, flat, len)))
    }

    fn checked_attr<'a>(
        data: &'a Data<'_>,
        idx: Option<usize>,
        ty: &str,
        vertex_count: usize,
    ) -> Result<Option<Elements<'a>>> {
        let Some(id) = idx else { return Ok(None) };
        let attr = data.elements(id, ty)?;
        ensure!(attr.len() == vertex_count, "mismatched attribute counts");
        Ok(Some(attr))
    }

    fn collect_vertices(
        flat: bool,
        count: usize,
        vertex_count: usize,
        indices: &mut [u32],
        read: &mut impl FnMut(usize) -> Result<Vertex>,
    ) -> Result<Vec<Vertex>> {
        if flat {
            // glTF requires flat normals here. A shared point can belong to
            // faces with different normals, so split it at each triangle.
            let mut out = Vec::with_capacity(count);
            for triangle in indices.chunks_exact_mut(3) {
                let offset = out.len();
                for index in triangle {
                    let v = read(*index as usize)?;
                    *index = u32::try_from(out.len())?;
                    out.push(v);
                }
                flat_normal(&mut out[offset..]);
            }
            Ok(out)
        } else {
            let mut out = Vec::with_capacity(vertex_count);
            for i in 0..vertex_count {
                out.push(read(i)?);
            }
            Ok(out)
        }
    }
} // mod parser

#[cfg(feature = "glb-parse")]
pub(crate) use parser::*;
#[cfg(feature = "glb-parse")]
pub use parser::{
    DracoPrimitiveInfo, from_glb, from_glb_with_images, from_glb_with_pose,
    from_glb_with_pretranscoded_ktx2, from_glb_with_texture_limit, inspect_draco_primitives,
    rigged_glb_with_images, rigged_glb_with_pretranscoded_ktx2,
};

#[cfg(all(test, feature = "glb-parse"))]
mod morph_tests {
    use super::tests::{pack, triangle};
    use super::{from_glb, from_glb_with_images, rigged_glb_with_images};
    use glam::Vec3;
    use serde_json::json;

    #[test]
    fn imports_smooth_position_and_normal_morph_targets_with_node_weight_override() {
        let (mut doc, mut bin) = triangle();
        // Add base smooth normals (3 VEC3 = 36 bytes) at offset 52.
        let norm_off = bin.len();
        for _ in 0..3 {
            for val in [0.0_f32, 0.0, 1.0] {
                bin.extend(val.to_le_bytes());
            }
        }
        // Target 0 POSITION delta (+Z by 2.0) and NORMAL delta (+X by 1.0).
        let pos_delta_off = bin.len();
        for _ in 0..3 {
            for val in [0.0_f32, 0.0, 2.0] {
                bin.extend(val.to_le_bytes());
            }
        }
        let norm_delta_off = bin.len();
        for _ in 0..3 {
            for val in [1.0_f32, 0.0, 0.0] {
                bin.extend(val.to_le_bytes());
            }
        }
        let views = doc["bufferViews"].as_array_mut().unwrap();
        views.push(json!({"buffer": 0, "byteOffset": norm_off, "byteLength": 36}));
        views.push(json!({"buffer": 0, "byteOffset": pos_delta_off, "byteLength": 36}));
        views.push(json!({"buffer": 0, "byteOffset": norm_delta_off, "byteLength": 36}));
        let accessors = doc["accessors"].as_array_mut().unwrap();
        accessors.push(json!({"bufferView": 2, "componentType": 5126, "count": 3, "type": "VEC3"}));
        accessors.push(json!({"bufferView": 3, "componentType": 5126, "count": 3, "type": "VEC3"}));
        accessors.push(json!({"bufferView": 4, "componentType": 5126, "count": 3, "type": "VEC3"}));

        doc["meshes"][0]["primitives"][0]["attributes"]["NORMAL"] = json!(3);
        doc["meshes"][0]["primitives"][0]["targets"] = json!([{"POSITION": 4, "NORMAL": 5}]);
        doc["meshes"][0]["weights"] = json!([0.25]);
        doc["nodes"][0]["weights"] = json!([0.5]);

        let bytes = pack(doc, bin);
        let mut scene = from_glb(&bytes).unwrap();
        scene.validate().unwrap();
        assert_eq!(scene.morph_targets.len(), 1);
        assert!(scene.warnings.is_empty());
        // Node weight 0.5 overrides mesh weight 0.25 => vertex 0 starts at (0, 0, 1.0).
        assert!(
            Vec3::from_array(scene.geometries[0].vertices[0].position).abs_diff_eq(Vec3::Z, 1e-5)
        );
        // Normal (0, 0, 1) + 0.5 * (1, 0, 0) normalized.
        let expected_n = Vec3::new(0.5, 0.0, 1.0).normalize();
        assert!(
            Vec3::from_array(scene.geometries[0].vertices[0].normal).abs_diff_eq(expected_n, 1e-5)
        );
        // Driving weight back to 0.0 restores exact rest base position and normal.
        scene.apply_morph_weights(0, &[0.0]).unwrap();
        assert_eq!(
            Vec3::from_array(scene.geometries[0].vertices[0].position),
            Vec3::ZERO
        );
        assert_eq!(
            Vec3::from_array(scene.geometries[0].vertices[0].normal),
            Vec3::Z
        );
    }

    #[test]
    fn imports_sparse_and_zero_initialized_morph_targets() {
        let (mut doc, mut bin) = triangle();
        // Sparse index [1] (u16 = 2 bytes, pad to 4) and sparse value [0, 3, 0] (12 bytes).
        let idx_off = bin.len();
        bin.extend(1u16.to_le_bytes());
        bin.extend([0u8; 2]);
        let val_off = bin.len();
        for val in [0.0_f32, 3.0, 0.0] {
            bin.extend(val.to_le_bytes());
        }
        let views = doc["bufferViews"].as_array_mut().unwrap();
        views.push(json!({"buffer": 0, "byteOffset": idx_off, "byteLength": 2}));
        views.push(json!({"buffer": 0, "byteOffset": val_off, "byteLength": 12}));
        let accessors = doc["accessors"].as_array_mut().unwrap();
        // Accessor 3: sparse-only VEC3 (no bufferView).
        accessors.push(json!({
            "componentType": 5126,
            "count": 3,
            "type": "VEC3",
            "sparse": {
                "count": 1,
                "indices": {"bufferView": 2, "componentType": 5123},
                "values": {"bufferView": 3}
            }
        }));
        // Accessor 4: zero-initialized VEC3 (no bufferView, no sparse).
        accessors.push(json!({"componentType": 5126, "count": 3, "type": "VEC3"}));

        doc["meshes"][0]["primitives"][0]["targets"] = json!([{"POSITION": 3}, {"POSITION": 4}]);
        let bytes = pack(doc, bin);
        let mut scene = from_glb(&bytes).unwrap();
        scene.validate().unwrap();
        assert_eq!(scene.morph_targets.len(), 1);
        assert!(scene.morph_targets[0].targets[1].positions.is_empty());
        scene.apply_morph_weights(0, &[1.0, 1.0]).unwrap();
        assert!(
            Vec3::from_array(scene.geometries[0].vertices[0].position)
                .abs_diff_eq(Vec3::ZERO, 1e-6)
        );
        assert!(
            Vec3::from_array(scene.geometries[0].vertices[1].position)
                .abs_diff_eq(Vec3::new(1.0, 3.0, 0.0), 1e-6)
        );
        assert!(
            Vec3::from_array(scene.geometries[0].vertices[2].position).abs_diff_eq(Vec3::Y, 1e-6)
        );
    }

    #[test]
    fn with_images_hooks_work_for_static_and_rigged_glb() {
        let (doc, bin) = triangle();
        let bytes = pack(doc, bin);
        let scene = from_glb_with_images(&bytes, Vec::new()).unwrap();
        scene.validate().unwrap();
        let (rig_scene, rig) = rigged_glb_with_images(&bytes, Vec::new()).unwrap();
        rig_scene.validate().unwrap();
        assert_eq!(rig.rotations().len(), 4);
    }
}
