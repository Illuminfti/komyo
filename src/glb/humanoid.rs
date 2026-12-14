//! Decode VRM 0.x (`VRM`) and VRM 1.0 (`VRMC_vrm`, `VRMC_springBone`) top-level
//! extensions without changing authored transforms.
use super::bounded;
use super::vrm::{
    RawVrm0BlendShapeMaster, RawVrm0FirstPerson, RawVrm0MaterialProperty,
    RawVrm0SecondaryAnimation, RawVrm1Expressions, RawVrm1FirstPerson, RawVrm1LookAt,
    RawVrm1SpringBone, VrmMetadata,
};
use anyhow::{Result, ensure};
use serde::Deserialize;
use std::collections::BTreeMap;

#[derive(Default, Deserialize)]
pub(super) struct Extensions {
    #[serde(rename = "VRM")]
    legacy: Option<Legacy>,
    #[serde(rename = "VRMC_vrm")]
    modern: Option<Modern>,
    #[serde(rename = "VRMC_springBone")]
    spring_bone: Option<RawVrm1SpringBone>,
}

#[derive(Default, Deserialize)]
#[serde(default, rename_all = "camelCase")]
struct Legacy {
    humanoid: Option<LegacySkeleton>,
    secondary_animation: Option<RawVrm0SecondaryAnimation>,
    first_person: Option<RawVrm0FirstPerson>,
    blend_shape_master: Option<RawVrm0BlendShapeMaster>,
    #[serde(deserialize_with = "bounded::<_, _, 8192>")]
    material_properties: Vec<RawVrm0MaterialProperty>,
}

#[derive(Default, Deserialize)]
struct LegacySkeleton {
    #[serde(
        default,
        rename = "humanBones",
        deserialize_with = "bounded::<_, _, 256>"
    )]
    bones: Vec<NamedBone>,
}

#[derive(Deserialize)]
struct NamedBone {
    bone: String,
    node: usize,
}

#[derive(Default, Deserialize)]
#[serde(default, rename_all = "camelCase")]
struct Modern {
    humanoid: Option<ModernSkeleton>,
    first_person: Option<RawVrm1FirstPerson>,
    expressions: Option<RawVrm1Expressions>,
    look_at: Option<RawVrm1LookAt>,
}

#[derive(Default, Deserialize)]
struct ModernSkeleton {
    #[serde(default, rename = "humanBones")]
    bones: BTreeMap<String, Bone>,
}

#[derive(Deserialize)]
struct Bone {
    node: usize,
}

fn insert_humanoid_bone(
    table: &mut BTreeMap<String, usize>,
    name: String,
    node: usize,
    nodes: usize,
) -> Result<()> {
    ensure!(
        node < nodes && !name.is_empty() && name.len() <= 128,
        "invalid humanoid bone"
    );
    ensure!(
        table.insert(name, node).is_none(),
        "duplicate humanoid bone"
    );
    Ok(())
}

impl Extensions {
    /// Extract validated VRM 1.0 or VRM 0.x metadata (orientation, humanoid table,
    /// `SpringBone` chains, `firstPerson` annotations, and legacy `MToon` properties).
    pub fn extract_vrm(self, nodes: usize) -> Result<VrmMetadata> {
        let mut meta = VrmMetadata::default();

        if let Some(v) = self.modern {
            meta.is_vrm = true;
            meta.is_legacy = false;
            if let Some(humanoid) = v.humanoid {
                ensure!(humanoid.bones.len() <= 256, "too many humanoid bones");
                for (bone, reference) in humanoid.bones {
                    insert_humanoid_bone(&mut meta.humanoid, bone, reference.node, nodes)?;
                }
            }
            if let Some(fp) = v.first_person {
                meta.first_person = fp.into_annotations(nodes)?;
            }
            if let Some(expr) = v.expressions {
                meta.expressions = expr.into_expressions(nodes);
            }
            if let Some(la) = v.look_at {
                meta.look_at = Some(la.into_config());
            }
        } else if let Some(v) = self.legacy {
            meta.is_vrm = true;
            meta.is_legacy = true;
            meta.front_yaw = std::f32::consts::PI;
            if let Some(humanoid) = v.humanoid {
                for named in humanoid.bones {
                    insert_humanoid_bone(&mut meta.humanoid, named.bone, named.node, nodes)?;
                }
            }
            if let Some(fp) = v.first_person {
                let (by_node, by_mesh, look_at) = fp.into_annotations(nodes)?;
                meta.first_person = by_node;
                meta.first_person_meshes = by_mesh;
                meta.look_at = look_at;
            }
            if let Some(bs) = v.blend_shape_master {
                meta.expressions = bs.into_expressions();
            }
            if let Some(sec) = v.secondary_animation {
                meta.spring_bones = sec.into_config(nodes)?;
            }
            if !v.material_properties.is_empty() {
                let mut legacy_mats = Vec::with_capacity(v.material_properties.len());
                for prop in v.material_properties {
                    legacy_mats.push(prop.into_legacy_material()?);
                }
                meta.legacy_materials = legacy_mats;
            }
        }

        if let Some(sb) = self.spring_bone {
            meta.spring_bones = sb.into_config(nodes)?;
        }

        Ok(meta)
    }

    #[allow(dead_code)]
    pub fn humanoid(self, nodes: usize) -> Result<(f32, BTreeMap<String, usize>)> {
        let meta = self.extract_vrm(nodes)?;
        Ok((meta.front_yaw, meta.humanoid))
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn generations_keep_authored_indices() {
        let legacy: Extensions = serde_json::from_str(
            r#"{"VRM":{"humanoid":{"humanBones":[{"bone":"head","node":2}]}}}"#,
        )
        .unwrap();
        let modern: Extensions =
            serde_json::from_str(r#"{"VRMC_vrm":{"humanoid":{"humanBones":{"head":{"node":1}}}}}"#)
                .unwrap();
        let (yaw, a) = legacy.humanoid(3).unwrap();
        assert!(yaw > 3.);
        assert_eq!(a["head"], 2);
        let (yaw, b) = modern.humanoid(3).unwrap();
        assert!(yaw.abs() < f32::EPSILON);
        assert_eq!(b["head"], 1);
    }
    #[test]
    fn indices_are_checked() {
        let v: Extensions = serde_json::from_str(
            r#"{"VRMC_vrm":{"humanoid":{"humanBones":{"head":{"node":12}}}}}"#,
        )
        .unwrap();
        assert!(v.humanoid(3).is_err());
    }
}
