//! Decode VRM 0.x (`VRM`) and VRM 1.0 (`VRMC_vrm`, `VRMC_springBone`) top-level
//! extensions without changing authored transforms.
use super::vrm::{
    RawVrm0BlendShapeMaster, RawVrm0FirstPerson, RawVrm0MaterialProperty,
    RawVrm0SecondaryAnimation, RawVrm1Expressions, RawVrm1FirstPerson, RawVrm1LookAt,
    RawVrm1SpringBone, VrmMetadata,
};
use crate::mini_json::JsonVal;
use anyhow::{Context, Result, ensure};
use std::collections::BTreeMap;

#[derive(Default)]
pub(super) struct Extensions {
    legacy: Option<Legacy>,
    modern: Option<Modern>,
    spring_bone: Option<RawVrm1SpringBone>,
}

#[derive(Default)]
struct Legacy {
    humanoid: Option<LegacySkeleton>,
    secondary_animation: Option<RawVrm0SecondaryAnimation>,
    first_person: Option<RawVrm0FirstPerson>,
    blend_shape_master: Option<RawVrm0BlendShapeMaster>,
    material_properties: Vec<RawVrm0MaterialProperty>,
}

#[derive(Default)]
struct LegacySkeleton {
    bones: Vec<NamedBone>,
}

struct NamedBone {
    bone: String,
    node: usize,
}

#[derive(Default)]
struct Modern {
    humanoid: Option<ModernSkeleton>,
    first_person: Option<RawVrm1FirstPerson>,
    expressions: Option<RawVrm1Expressions>,
    look_at: Option<RawVrm1LookAt>,
}

#[derive(Default)]
struct ModernSkeleton {
    bones: Vec<(String, usize)>,
}

impl Extensions {
    pub(super) fn from_json(v: &JsonVal) -> Result<Self> {
        let _ = v.req_obj("extensions")?;
        let legacy = v
            .get("VRM")
            .filter(|x| !x.is_null())
            .map(Legacy::from_json)
            .transpose()?;
        let modern = v
            .get("VRMC_vrm")
            .filter(|x| !x.is_null())
            .map(Modern::from_json)
            .transpose()?;
        let spring_bone = v
            .get("VRMC_springBone")
            .filter(|x| !x.is_null())
            .map(RawVrm1SpringBone::from_json)
            .transpose()?;
        Ok(Self {
            legacy,
            modern,
            spring_bone,
        })
    }
}

impl Legacy {
    fn from_json(v: &JsonVal) -> Result<Self> {
        let _ = v.req_obj("VRM")?;
        let humanoid = v
            .get("humanoid")
            .filter(|x| !x.is_null())
            .map(|h| {
                let mut bones = Vec::new();
                for item in h.opt_bounded_arr("humanBones", 256)? {
                    let bone = item
                        .get("bone")
                        .context("VRM humanBone missing bone")?
                        .req_str("humanBone.bone")?
                        .to_owned();
                    let node = item
                        .get("node")
                        .context("VRM humanBone missing node")?
                        .req_usize("humanBone.node")?;
                    bones.push(NamedBone { bone, node });
                }
                Ok::<_, anyhow::Error>(LegacySkeleton { bones })
            })
            .transpose()?;
        let secondary_animation = v
            .get("secondaryAnimation")
            .filter(|x| !x.is_null())
            .map(RawVrm0SecondaryAnimation::from_json)
            .transpose()?;
        let first_person = v
            .get("firstPerson")
            .filter(|x| !x.is_null())
            .map(RawVrm0FirstPerson::from_json)
            .transpose()?;
        let blend_shape_master = v
            .get("blendShapeMaster")
            .filter(|x| !x.is_null())
            .map(RawVrm0BlendShapeMaster::from_json)
            .transpose()?;
        let mut material_properties = Vec::new();
        for item in v.opt_bounded_arr("materialProperties", 8192)? {
            material_properties.push(RawVrm0MaterialProperty::from_json(item)?);
        }
        Ok(Self {
            humanoid,
            secondary_animation,
            first_person,
            blend_shape_master,
            material_properties,
        })
    }
}

impl Modern {
    fn from_json(v: &JsonVal) -> Result<Self> {
        let _ = v.req_obj("VRMC_vrm")?;
        let humanoid = v
            .get("humanoid")
            .filter(|x| !x.is_null())
            .map(|h| {
                let mut bones = Vec::new();
                if let Some(hb) = h.get("humanBones").filter(|x| !x.is_null()) {
                    for (k, val) in hb.req_obj("humanBones")? {
                        let node = val
                            .get("node")
                            .context("VRMC_vrm humanBone missing node")?
                            .req_usize("humanBone.node")?;
                        bones.push((k.clone(), node));
                    }
                }
                Ok::<_, anyhow::Error>(ModernSkeleton { bones })
            })
            .transpose()?;
        let first_person = v
            .get("firstPerson")
            .filter(|x| !x.is_null())
            .map(RawVrm1FirstPerson::from_json)
            .transpose()?;
        let expressions = v
            .get("expressions")
            .filter(|x| !x.is_null())
            .map(RawVrm1Expressions::from_json)
            .transpose()?;
        let look_at = v
            .get("lookAt")
            .filter(|x| !x.is_null())
            .map(RawVrm1LookAt::from_json)
            .transpose()?;
        Ok(Self {
            humanoid,
            first_person,
            expressions,
            look_at,
        })
    }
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
                for (bone, node) in humanoid.bones {
                    insert_humanoid_bone(&mut meta.humanoid, bone, node, nodes)?;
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
    use crate::mini_json::parse;
    #[test]
    fn generations_keep_authored_indices() {
        let legacy = Extensions::from_json(
            &parse(r#"{"VRM":{"humanoid":{"humanBones":[{"bone":"head","node":2}]}}}"#).unwrap(),
        )
        .unwrap();
        let modern = Extensions::from_json(
            &parse(r#"{"VRMC_vrm":{"humanoid":{"humanBones":{"head":{"node":1}}}}}"#).unwrap(),
        )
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
        let v = Extensions::from_json(
            &parse(r#"{"VRMC_vrm":{"humanoid":{"humanBones":{"head":{"node":12}}}}}"#).unwrap(),
        )
        .unwrap();
        assert!(v.humanoid(3).is_err());
    }
}
