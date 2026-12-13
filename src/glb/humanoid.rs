//! Decode the two humanoid bone tables without changing authored transforms.
use super::bounded;
use anyhow::{Result, ensure};
use serde::Deserialize;
use std::collections::BTreeMap;

#[derive(Default, Deserialize)]
pub(super) struct Extensions {
    #[serde(rename = "VRM")]
    legacy: Option<Legacy>,
    #[serde(rename = "VRMC_vrm")]
    modern: Option<Modern>,
}

#[derive(Deserialize)]
struct Legacy {
    humanoid: LegacySkeleton,
}
#[derive(Deserialize)]
struct LegacySkeleton {
    #[serde(rename = "humanBones", deserialize_with = "bounded::<_, _, 256>")]
    bones: Vec<NamedBone>,
}
#[derive(Deserialize)]
struct NamedBone {
    bone: String,
    node: usize,
}
#[derive(Deserialize)]
struct Modern {
    humanoid: ModernSkeleton,
}
#[derive(Deserialize)]
struct ModernSkeleton {
    #[serde(rename = "humanBones")]
    bones: BTreeMap<String, Bone>,
}
#[derive(Deserialize)]
struct Bone {
    node: usize,
}

impl Extensions {
    pub fn humanoid(self, nodes: usize) -> Result<(f32, BTreeMap<String, usize>)> {
        let mut table = BTreeMap::new();
        let mut insert = |name: String, node: usize| -> Result<()> {
            ensure!(
                node < nodes && !name.is_empty() && name.len() <= 128,
                "invalid humanoid bone"
            );
            ensure!(
                table.insert(name, node).is_none(),
                "duplicate humanoid bone"
            );
            Ok(())
        };
        let mut yaw = 0.;
        if let Some(v) = self.modern {
            ensure!(v.humanoid.bones.len() <= 256, "too many humanoid bones");
            for (bone, reference) in v.humanoid.bones {
                insert(bone, reference.node)?;
            }
        } else if let Some(v) = self.legacy {
            yaw = std::f32::consts::PI;
            for named in v.humanoid.bones {
                insert(named.bone, named.node)?;
            }
        }
        Ok((yaw, table))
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
