//! Compact scene interchange. JSON describes topology only. Geometry, texture
//! and transform data cross the Wasm boundary once as contiguous typed arrays.
use crate::{Geometry, Instance, InstanceState, Material, Scene, Texture, Vertex};
use anyhow::{Context, Result, ensure};
use glam::Mat4;
use serde::Deserialize;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Description {
    geometries: Vec<Mesh>,
    materials: Vec<Material>,
    textures: Vec<Image>,
    instances: Vec<Placement>,
    #[serde(default)]
    instance_states: Vec<InstanceState>,
}
#[derive(Deserialize)]
struct Mesh {
    vertex_count: usize,
    index_count: usize,
}
#[derive(Deserialize)]
struct Image {
    width: u32,
    height: u32,
    #[serde(default)]
    ktx2_bytes: usize,
}
#[derive(Deserialize)]
struct Placement {
    geometry: usize,
    material: usize,
}
fn take<'a, T>(data: &mut &'a [T], n: usize) -> Result<&'a [T]> {
    let (a, b) = data.split_at_checked(n).context("truncated stream")?;
    *data = b;
    Ok(a)
}
/// Build a scene from a JSON layout with parallel packed streams.
/// Each vertex uses 12 floats. Matrices are column-major, indices are local.
/// # Errors
/// Rejects invalid layouts, inconsistent stream lengths and invalid scene data.
pub fn from_streams(
    description: &str,
    vertices: &[f32],
    mut indices: &[u32],
    mut rgba: &[u8],
    matrices: &[f32],
) -> Result<Scene> {
    ensure!(
        description.len() <= 32 * 1024 * 1024,
        "scene description too large"
    );
    let desc: Description = serde_json::from_str(description)?;
    ensure!(
        desc.instances.len() <= 1_000_000 && desc.instances.len() * 16 == matrices.len(),
        "invalid transform count"
    );
    ensure!(
        desc.materials.len() <= 65536
            && desc.geometries.len() <= 65536
            && desc.textures.len() <= 2048,
        "too many resources"
    );
    let mut scene = Scene {
        materials: desc.materials,
        instance_states: desc.instance_states,
        ..Default::default()
    };
    let mut vs: &[Vertex] = bytemuck::try_cast_slice(vertices)
        .map_err(|_| anyhow::anyhow!("expected 12 floats per vertex"))?;
    for mesh in desc.geometries {
        scene.geometries.push(Geometry {
            vertices: take(&mut vs, mesh.vertex_count)?.to_vec(),
            indices: take(&mut indices, mesh.index_count)?.to_vec(),
        });
    }
    for Image {
        width,
        height,
        ktx2_bytes,
    } in desc.textures
    {
        if ktx2_bytes > 0 {
            let raw = take(&mut rgba, ktx2_bytes)?;
            let ktx = crate::ktx2::decode_ktx2_lazy(raw)?;
            scene.push_compressed_texture(ktx.texture, ktx.fallback_rgba)?;
        } else {
            ensure!(
                (1..=4096).contains(&width) && (1..=4096).contains(&height),
                "invalid texture size"
            );
            scene.textures.push(Texture {
                width,
                height,
                rgba: take(&mut rgba, (width * height * 4) as usize)?.to_vec(),
            });
        }
    }
    ensure!(
        vs.is_empty() && indices.is_empty() && rgba.is_empty(),
        "unexpected trailing data"
    );
    for (p, m) in desc.instances.into_iter().zip(matrices.chunks_exact(16)) {
        scene.instances.push(Instance {
            geometry: p.geometry,
            material: p.material,
            transform: Mat4::from_cols_slice(m),
        });
    }
    scene.validate()?;
    Ok(scene)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn packed_limits() {
        let spec = r#"{"geometries":[{"vertex_count":3,"index_count":3}],"instances":[{"geometry":0,"material":0}],"materials":[{}],"textures":[]}"#;
        let matrix = Mat4::IDENTITY.to_cols_array();
        let read = |v: &[f32], i: &[u32]| from_streams(spec, v, i, &[], &matrix);
        read(&[0.; 36], &[0, 1, 2]).unwrap();
        for n in 0..36 {
            assert!(read(&vec![0.; n], &[0, 1, 2]).is_err());
        }
        assert!(read(&[0.; 36], &[0, 1, 3]).is_err());
        assert!(read(&[0.; 36], &[0, 1, 2, 3]).is_err());
        assert!(read(&[0.; 48], &[0, 1, 2]).is_err());
    }
}
