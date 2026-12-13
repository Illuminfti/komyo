//! Binary glTF 2.0 import for rigid and skinned scenes.
//!
//! Only the selected scene is traversed. Two nodes that reference a mesh share
//! its geometry, and the same authored material always has one editable handle.
//! No external resources are fetched. Required extensions without support fail.
mod animation;
mod data;
mod humanoid;
mod material;
mod rig;

pub(crate) use rig::Skinning;
use rig::{Binding, Palette};
pub use rig::{Rig, rigged_glb};

#[cfg(test)]
mod tests;

use std::collections::{BTreeSet, HashMap};

use anyhow::{Context, Result, ensure};
use glam::{Mat3, Mat4, Quat, Vec3, Vec4};
use serde::{
    Deserialize, Deserializer,
    de::{self, SeqAccess, Visitor},
};

use crate::{Geometry, Instance, Scene, Vertex};
use data::{Accessor, Buffer, Data, Elements, View};

const SUPPORTED: &[&str] = &[
    "KHR_materials_unlit",
    "KHR_materials_emissive_strength",
    "KHR_texture_transform",
    "EXT_texture_webp",
    "KHR_mesh_quantization",
];

// A small JSON object such as an empty material can expand into hundreds
// of bytes. Enforce each collection limit during parsing, before allocating
// for the entire array. Do not reserve based on untrusted size hints.
fn bounded<'de, D, T, const MAX: usize>(input: D) -> Result<Vec<T>, D::Error>
where
    D: Deserializer<'de>,
    T: Deserialize<'de>,
{
    struct Capped<T, const MAX: usize>(std::marker::PhantomData<T>);

    impl<'de, T: Deserialize<'de>, const MAX: usize> Visitor<'de> for Capped<T, MAX> {
        type Value = Vec<T>;

        fn expecting(&self, out: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            write!(out, "an array with at most {MAX} items")
        }

        fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<Vec<T>, A::Error> {
            let mut items = Vec::new();
            while let Some(item) = seq.next_element()? {
                if items.len() == MAX {
                    return Err(de::Error::invalid_length(MAX + 1, &self));
                }
                items.push(item);
            }
            Ok(items)
        }
    }

    input.deserialize_seq(Capped::<T, MAX>(std::marker::PhantomData))
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct Document {
    #[serde(default)]
    extensions: humanoid::Extensions,
    asset: Asset,
    #[serde(deserialize_with = "bounded::<_, _, 1>")]
    buffers: Vec<Buffer>,
    #[serde(deserialize_with = "bounded::<_, _, 131072>")]
    buffer_views: Vec<View>,
    #[serde(deserialize_with = "bounded::<_, _, 131072>")]
    accessors: Vec<Accessor>,
    #[serde(deserialize_with = "bounded::<_, _, 1024>")]
    scenes: Vec<Roots>,
    #[serde(default)]
    scene: usize,
    #[serde(deserialize_with = "bounded::<_, _, 65536>")]
    nodes: Vec<Node>,
    #[serde(deserialize_with = "bounded::<_, _, 16384>")]
    meshes: Vec<Mesh>,
    #[serde(default)]
    #[serde(deserialize_with = "bounded::<_, _, 1024>")]
    skins: Vec<Skin>,
    #[serde(default)]
    #[serde(deserialize_with = "bounded::<_, _, 8192>")]
    materials: Vec<material::Description>,
    #[serde(default)]
    #[serde(deserialize_with = "bounded::<_, _, 4096>")]
    images: Vec<material::Image>,
    #[serde(default)]
    #[serde(deserialize_with = "bounded::<_, _, 8192>")]
    textures: Vec<material::Source>,
    #[serde(default)]
    #[serde(deserialize_with = "bounded::<_, _, 256>")]
    extensions_required: Vec<String>,
    #[serde(default)]
    #[serde(deserialize_with = "bounded::<_, _, 256>")]
    extensions_used: Vec<String>,
    animations: Option<serde::de::IgnoredAny>,
    samplers: Option<serde::de::IgnoredAny>,
}

#[derive(Deserialize)]
struct Asset {
    version: String,
}

#[derive(Deserialize)]
struct Roots {
    #[serde(deserialize_with = "bounded::<_, _, 65536>")]
    nodes: Vec<usize>,
}

#[derive(Default, Deserialize)]
#[serde(default)]
struct Node {
    name: String,
    mesh: Option<usize>,
    #[serde(deserialize_with = "bounded::<_, _, 65536>")]
    children: Vec<usize>,
    matrix: Option<[f32; 16]>,
    rotation: Option<[f32; 4]>,
    scale: Option<[f32; 3]>,
    translation: Option<[f32; 3]>,
    skin: Option<usize>,
}

impl Node {
    fn local(&self, rotation: Option<Quat>) -> Result<Mat4> {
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

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct Skin {
    #[serde(deserialize_with = "bounded::<_, _, 65536>")]
    joints: Vec<usize>,
    inverse_bind_matrices: Option<usize>,
}

#[derive(Deserialize)]
struct Mesh {
    #[serde(deserialize_with = "bounded::<_, _, 16384>")]
    primitives: Vec<Primitive>,
}

#[derive(Deserialize)]
struct Primitive {
    attributes: Attributes,
    indices: Option<usize>,
    mode: Option<u32>,
    material: Option<usize>,
    targets: Option<serde::de::IgnoredAny>,
}

#[derive(Hash, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "SCREAMING_SNAKE_CASE")]
struct Attributes {
    position: usize,
    normal: Option<usize>,
    #[serde(rename = "TEXCOORD_0")]
    uv: Option<usize>,
    #[serde(rename = "COLOR_0")]
    color: Option<usize>,
    #[serde(rename = "JOINTS_0")]
    joints: Option<usize>,
    #[serde(rename = "WEIGHTS_0")]
    weights: Option<usize>,
    #[serde(rename = "JOINTS_1")]
    more_joints: Option<usize>,
}

struct Importer<'a> {
    doc: &'a Document,
    data: Data<'a>,
    scene: Scene,
    geometries: HashMap<(Attributes, Option<usize>, Option<usize>), usize>,
    rig: Rig,
    palette_normals: HashMap<usize, Vec<Mat3>>,
    retain_rig: bool,
    rig_vertices_left: usize,
    materials: HashMap<Option<usize>, usize>,
    images: HashMap<usize, usize>,
    png_scratch: material::PngScratch,
    edge: u32,
    pixel_budget: u64,
    held_bytes: usize,
    encoded_bytes_left: usize,
    submitted_indices_left: usize,
    vertices_left: usize,
    indices_left: usize,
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

fn import(
    bytes: &[u8],
    max_edge: u32,
    rotations: &[(usize, Quat)],
    retain_rig: bool,
) -> Result<(Scene, Rig)> {
    ensure!(
        (1..=4096).contains(&max_edge),
        "texture edge must be in 1..=4096"
    );
    let (json, bin) = data::split(bytes)?;
    let mut doc: Document = serde_json::from_slice(json).context("invalid glTF JSON")?;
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
        ensure!(
            SUPPORTED.contains(&name.as_str()),
            "unsupported required extension {name}"
        );
    }
    let (front_yaw, humanoid) = std::mem::take(&mut doc.extensions).humanoid(doc.nodes.len())?;
    ensure!(front_yaw.is_finite(), "invalid scene orientation");
    let mut scene = Scene {
        front_yaw,
        ..Scene::default()
    };
    for name in doc.extensions_used.iter().collect::<BTreeSet<_>>() {
        if matches!(name.as_str(), "VRM" | "VRMC_vrm") {
            scene.warnings.push(format!(
                "{name} imports orientation and humanoid bindings only"
            ));
        } else if !SUPPORTED.contains(&name.as_str()) {
            scene
                .warnings
                .push(format!("Ignored optional extension {name}"));
        }
    }
    let mut importer = Importer {
        doc: &doc,
        data: Data::new(bin, &doc.buffers, &doc.buffer_views, &doc.accessors)?,
        scene,
        geometries: HashMap::new(),
        rig: Rig::default(),
        palette_normals: HashMap::new(),
        retain_rig,
        rig_vertices_left: 500_000,
        materials: HashMap::new(),
        images: HashMap::new(),
        png_scratch: material::PngScratch::default(),
        edge: max_edge,
        pixel_budget: 128 << 20,
        held_bytes: 128 << 20,
        encoded_bytes_left: 256 << 20,
        submitted_indices_left: 96_000_000,
        vertices_left: 2_000_000,
        indices_left: 12_000_000,
    };
    if doc.animations.is_some() {
        importer.warn("Animations are ignored. Using the default pose");
    }
    if doc.samplers.is_some() {
        importer.warn("Texture samplers use renderer defaults");
    }
    importer.walk(rotations)?;
    let Importer { scene, mut rig, .. } = importer;
    if retain_rig {
        rig.nodes = doc.nodes;
        rig.humanoid = humanoid;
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
        let mut overrides = HashMap::new();
        for &(id, q) in rotations {
            ensure!(
                id < doc.nodes.len() && overrides.insert(id, q).is_none(),
                "invalid or repeated rotation index"
            );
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
            let world = base * node.local(overrides.remove(&id))?;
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
            overrides.is_empty(),
            "rotation targets a node outside this scene"
        );
        // Resolve joints after walking all roots, including siblings that
        // appear later than the mesh in the file.
        for (id, mesh, skin, world) in renderables {
            if let Some(index) = skin
                && let std::collections::hash_map::Entry::Vacant(slot) =
                    self.rig.palettes.entry(index)
            {
                let source = doc.skins.get(index).context("invalid skin index")?;
                let palette = Palette::new(source, &worlds, &self.data, self.retain_rig)?;
                let normals = if palette_is_identity(&palette.matrices) {
                    Vec::new()
                } else {
                    precompute_normal_matrices(&palette.matrices)
                };
                slot.insert(palette);
                self.palette_normals.insert(index, normals);
            }
            let mesh = doc.meshes.get(mesh).context("invalid mesh index")?;
            for primitive in &mesh.primitives {
                self.add(primitive, id, world, skin)
                    .with_context(|| format!("node {id}"))?;
            }
        }
        if self.retain_rig {
            self.rig.staged_worlds = worlds;
        }
        ensure!(!self.scene.instances.is_empty(), "scene has no triangles");
        Ok(())
    }

    fn add(&mut self, p: &Primitive, node: usize, world: Mat4, skin: Option<usize>) -> Result<()> {
        ensure!(
            self.scene.instances.len() < 262_144,
            "instance budget exceeded"
        );
        ensure!(
            p.mode.unwrap_or(4) == 4,
            "only triangle lists are supported"
        );
        if p.targets.is_some() {
            self.warn("Morph targets are ignored. Using the base geometry");
        }
        let key = (p.attributes, p.indices, skin);
        let geometry = if let Some(&id) = self.geometries.get(&key) {
            id
        } else {
            ensure!(self.scene.geometries.len() < 16_384, "too many geometries");
            let geometry = self.geometry(p, skin)?;
            let id = self.scene.geometries.len();
            self.scene.geometries.push(geometry);
            self.geometries.insert(key, id);
            id
        };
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
                || m.emissive_map.is_some())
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
        Ok(())
    }

    fn indices(&mut self, p: &Primitive, vertex_count: usize, flat: bool) -> Result<Vec<u32>> {
        let elements = p
            .indices
            .map(|id| self.data.elements(id, "SCALAR"))
            .transpose()?;
        let count = elements.as_ref().map_or(vertex_count, Elements::len);
        ensure!(
            count > 0 && count <= 9_000_000 && count.is_multiple_of(3),
            "incomplete triangle"
        );
        self.indices_left = self
            .indices_left
            .checked_sub(count)
            .context("index budget exceeded")?;
        let needed = if flat {
            count.max(vertex_count)
        } else {
            vertex_count
        };
        self.vertices_left = self
            .vertices_left
            .checked_sub(needed)
            .context("vertex budget exceeded")?;

        match elements {
            Some(data) => data.indices(vertex_count),
            None => Ok((0..u32::try_from(vertex_count)?).collect()),
        }
    }

    fn binding(
        &mut self,
        skin: Option<usize>,
        flat: bool,
        index_count: usize,
        vertex_count: usize,
    ) -> Result<Option<Binding>> {
        let Some(id) = skin.filter(|_| self.retain_rig) else {
            return Ok(None);
        };
        let len = if flat { index_count } else { vertex_count };
        self.rig_vertices_left = self
            .rig_vertices_left
            .checked_sub(len)
            .context("live rig vertex budget exceeded")?;
        Ok(Some(Binding::new(
            self.scene.geometries.len(),
            id,
            flat,
            len,
        )))
    }

    fn geometry(&mut self, p: &Primitive, skin: Option<usize>) -> Result<Geometry> {
        let attributes = p.attributes;
        let position = self.data.elements(attributes.position, "VEC3")?;
        let vertex_count = position.len();
        let other = |idx: Option<usize>, ty| -> Result<Option<Elements<'_>>> {
            let Some(id) = idx else { return Ok(None) };
            let attr = self.data.elements(id, ty)?;
            ensure!(attr.len() == vertex_count, "mismatched attribute counts");
            Ok(Some(attr))
        };
        let normal = other(attributes.normal, "VEC3")?;
        let uv = other(attributes.uv, "VEC2")?;
        let color = other(attributes.color, "COLOR")?;
        let skin_accessors = if let Some(id) = skin {
            ensure!(
                attributes.more_joints.is_none(),
                "at most four influences per vertex are supported"
            );
            let joints = other(attributes.joints, "JOINTS")?.context("missing JOINTS_0")?;
            let weights = other(attributes.weights, "VEC4")?.context("missing WEIGHTS_0")?;
            Some((id, joints, weights))
        } else {
            None
        };
        let flat = normal.is_none();
        let mut indices = self.indices(p, vertex_count, flat)?;
        let count = indices.len();
        let mut binding = self.binding(skin, flat, count, vertex_count)?;
        let skinning = skin_accessors.map(|(id, joints, weights)| {
            (
                &self.rig.palettes[&id].matrices,
                &self.palette_normals[&id],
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
        let vertices = if flat {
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
            out
        } else {
            let mut out = Vec::with_capacity(vertex_count);
            for i in 0..vertex_count {
                out.push(read(i)?);
            }
            out
        };
        if let Some(binding) = binding {
            self.rig.bindings.push(binding);
        }
        Ok(Geometry { vertices, indices })
    }
}

fn flat_normal(triangle: &mut [Vertex]) {
    let [a, b, c] = [0, 1, 2].map(|i| Vec3::from_array(triangle[i].position));
    let normal = (b - a).cross(c - a).try_normalize().unwrap_or(Vec3::Y);
    for v in triangle {
        v.normal = normal.to_array();
    }
}
