use super::{from_glb, from_glb_with_pose, from_glb_with_texture_limit};
use glam::{Mat4, Quat, Vec3};
use serde_json::{Value, json};
use std::io::Cursor;

pub(super) fn pack(mut doc: Value, mut bin: Vec<u8>) -> Vec<u8> {
    doc["buffers"] = json!([{"byteLength":bin.len()}]);
    let mut json = serde_json::to_vec(&doc).unwrap();
    json.resize(json.len().next_multiple_of(4), b' ');
    bin.resize(bin.len().next_multiple_of(4), 0);
    let mut output = b"glTF".to_vec();
    let word = |n: usize| u32::try_from(n).unwrap().to_le_bytes();
    output.extend(word(2));
    output.extend(word(28 + json.len() + bin.len()));
    output.extend(word(json.len()));
    output.extend(b"JSON");
    output.extend(json);
    output.extend(word(bin.len()));
    output.extend(b"BIN\0");
    output.extend(bin);
    output
}

// Three little-endian positions interleaved with a normalized opaque RGB
// attribute, a padding byte, and a separate index view. No external fixtures.
pub(super) fn triangle() -> (Value, Vec<u8>) {
    let mut bin = Vec::new();
    for p in [Vec3::ZERO, Vec3::X, Vec3::Y] {
        for x in p.to_array() {
            bin.extend(x.to_le_bytes());
        }
        bin.extend([255, 0, 128, 255]);
    }
    bin.extend([0, 1, 2, 0]);
    (
        json!({
            "asset":{"version":"2.0"},
            "bufferViews":[
                {"buffer":0, "byteOffset":0, "byteLength":48, "byteStride":16},
                {"buffer":0, "byteOffset":48, "byteLength":3}
            ],
            "accessors":[
                {"bufferView":0,"componentType":5126,"count":3,"type":"VEC3"},
                {"bufferView":0,"byteOffset":12,"componentType":5121,"normalized":true,"count":3,"type":"VEC3"},
                {"bufferView":1,"componentType":5121,"count":3,"type":"SCALAR"}
            ],
            "meshes":[{"primitives":[{"attributes":{"POSITION":0,"COLOR_0":1},"indices":2}]}],
            "nodes":[{"mesh":0}],
            "scenes":[{"nodes":[0]}]
        }),
        bin,
    )
}

#[test]
fn shared_mesh_preserves_instance_order_and_material_identity() {
    let (mut doc, bin) = triangle();
    doc["nodes"] = json!([
        {"translation":[2,0,0],"children":[2,1]},
        {"mesh":0},
        {"mesh":0,"matrix":Mat4::from_translation(Vec3::Y).to_cols_array()}
    ]);
    let s = from_glb(&pack(doc, bin)).unwrap();
    assert_eq!(
        (s.instances.len(), s.geometries.len(), s.materials.len()),
        (2, 1, 1)
    );
    let v = &s.geometries[0].vertices[1];
    assert_eq!(Vec3::from(v.normal), Vec3::Z);
    assert_eq!(Vec3::from(v.position), Vec3::X);
    assert!((v.color[2] - 128. / 255.).abs() < 1e-6 && (v.color[3] - 1.).abs() < 1e-6);
    assert_eq!(
        s.instances[0].transform.transform_point3(Vec3::ZERO),
        Vec3::new(2., 1., 0.)
    );
    assert_eq!(
        s.instances[1].transform.transform_point3(Vec3::ZERO),
        Vec3::new(2., 0., 0.)
    );
}

#[test]
fn rejects_truncated_chunks_bad_ranges_and_cycles() {
    let (doc, mut bin) = triangle();
    let bytes = pack(doc.clone(), bin.clone());
    for end in 0..bytes.len() {
        assert!(from_glb(&bytes[..end]).is_err());
    }
    for (path, bad) in [
        ("/bufferViews/0/byteLength", json!(46)),
        ("/bufferViews/0/byteOffset", json!(u64::MAX)),
        ("/accessors/0/count", json!(u64::MAX)),
        ("/accessors/1/count", json!(2)),
        ("/accessors/2/bufferView", json!(20)),
        ("/nodes/0", json!({"children":[0]})),
    ] {
        let mut d = doc.clone();
        *d.pointer_mut(path).unwrap() = bad;
        assert!(from_glb(&pack(d, bin.clone())).is_err(), "accepted {path}");
    }
    bin[50] = 3;
    assert!(from_glb(&pack(doc.clone(), bin.clone())).is_err());
    bin[50] = 2;
    bin[..4].copy_from_slice(&f32::NAN.to_le_bytes());
    assert!(from_glb(&pack(doc, bin)).is_err());
}

#[test]
fn unsupported_extensions_are_explicit() {
    let (mut doc, bin) = triangle();
    doc["extensionsUsed"] = json!(["VENDOR_unavailable"]);
    let scene = from_glb(&pack(doc.clone(), bin.clone())).unwrap();
    assert!(
        scene
            .warnings
            .iter()
            .any(|w| w.contains("VENDOR_unavailable"))
    );
    doc["extensionsRequired"] = doc["extensionsUsed"].clone();
    assert!(from_glb(&pack(doc, bin)).is_err());
}

#[test]
fn one_embedded_image_can_back_two_independent_maps() {
    let (mut doc, mut bin) = triangle();
    let mut png = Cursor::new(Vec::new());
    image::RgbaImage::new(2, 2)
        .write_to(&mut png, image::ImageFormat::Png)
        .unwrap();
    let bytes = png.into_inner();
    doc["bufferViews"]
        .as_array_mut()
        .unwrap()
        .push(json!({"buffer":0,"byteOffset":bin.len(),"byteLength":bytes.len()}));
    bin.extend(bytes);
    doc["images"] = json!([{"mimeType":"image/png","bufferView":2}]);
    doc["textures"] = json!([{"source":0},{"source":0}]);
    doc["materials"] = json!([{
        "normalTexture":{"index":1},
        "pbrMetallicRoughness":{"baseColorTexture":{
            "index":0,"extensions":{"KHR_texture_transform":{"offset":[0.25,0.5]}}
        }}
    }]);
    doc["meshes"][0]["primitives"][0]["material"] = json!(0);
    let s = from_glb_with_texture_limit(&pack(doc, bin), 1).unwrap();
    assert_eq!(s.textures.len(), 1);
    assert_eq!(s.textures[0].rgba.len(), 4);
    let m = &s.materials[0];
    assert!((m.base_map.unwrap().offset[0] - 0.25).abs() < 1e-6);
    assert!(m.normal_map.unwrap().offset[0].abs() < 1e-6);
    assert!(s.warnings.iter().any(|w| w.contains("downsampled")));
    assert!(s.warnings.iter().any(|w| w.contains("TEXCOORD_0")));
}

fn skinned_triangle() -> Vec<u8> {
    let (doc, bin) = skin_data();
    pack(doc, bin)
}

fn skin_data() -> (Value, Vec<u8>) {
    let (mut doc, mut bin) = triangle();
    doc["nodes"] =
        json!([{"mesh":0,"skin":0,"translation":[9,0,0]}, {"name":"hinge","translation":[1,0,0]}]);
    doc["scenes"][0]["nodes"] = json!([0, 1]);
    doc["skins"] = json!([{"joints":[1],"inverseBindMatrices":5}]);
    let p = &mut doc["meshes"][0]["primitives"][0];
    p.as_object_mut().unwrap().remove("indices");
    p["attributes"]["JOINTS_0"] = json!(3);
    p["attributes"]["WEIGHTS_0"] = json!(4);
    doc["bufferViews"]
        .as_array_mut()
        .unwrap()
        .push(json!({"buffer":0,"byteOffset":52,"byteLength":12}));
    doc["bufferViews"]
        .as_array_mut()
        .unwrap()
        .push(json!({"buffer":0,"byteOffset":64,"byteLength":12}));
    doc["bufferViews"]
        .as_array_mut()
        .unwrap()
        .push(json!({"buffer":0,"byteOffset":76,"byteLength":64}));
    doc["accessors"]
        .as_array_mut()
        .unwrap()
        .push(json!({"bufferView":2,"componentType":5121,"count":3,"type":"VEC4"}));
    doc["accessors"].as_array_mut().unwrap().push(
        json!({"bufferView":3,"componentType":5121,"count":3,"type":"VEC4","normalized":true}),
    );
    doc["accessors"]
        .as_array_mut()
        .unwrap()
        .push(json!({"bufferView":4,"componentType":5126,"count":1,"type":"MAT4"}));
    bin.extend([0; 12]);
    for _ in 0..3 {
        bin.extend([255, 0, 0, 0]);
    }
    for x in Mat4::from_translation(-Vec3::X).to_cols_array() {
        bin.extend(x.to_le_bytes());
    }
    (doc, bin)
}

// A smooth primitive with a rigid attachment on the hinge. The authored
// position, initial baked position and rotated position are all different.
fn smooth_actor() -> (Value, Vec<u8>) {
    let (mut doc, mut bin) = skin_data();
    doc["nodes"][1]["translation"] = json!([2, 0, 0]);
    doc["nodes"][1]["children"] = json!([2]);
    doc["nodes"]
        .as_array_mut()
        .unwrap()
        .push(json!({"mesh":0,"translation":[0,1,0]}));
    doc["meshes"][0]["primitives"][0]["attributes"]["NORMAL"] = json!(1);
    for i in 0..3 {
        bin[16 * i + 12..16 * i + 15].copy_from_slice(&[0, 0, 255]);
        bin[64 + 4 * i] = 128; // Positive non-unit sums are normalized during upload.
    }
    (doc, bin)
}

#[test]
fn gpu_pose_matches_cpu_palette_and_moves_only_rigid_instances() {
    let (doc, bin) = smooth_actor();
    let bytes = pack(doc, bin);
    let root = Mat4::from_translation(3.0 * Vec3::Z);
    let mut world = crate::World::default();
    world.add_glb(&bytes, Mat4::IDENTITY, false).unwrap();
    let id = world.add_glb(&bytes, root, true).unwrap();
    let rig = world.rig(id).unwrap();
    assert!(rig.gpu_compatible());
    let (geometry, skin, rest, influences) = rig.gpu_bindings().next().unwrap();
    assert_eq!((geometry, skin, rest.len(), influences.len()), (0, 0, 3, 3));
    assert_eq!(Vec3::from(rest[0].position), Vec3::ZERO);
    assert_eq!(rig.palette(skin), &[Mat4::from_translation(Vec3::X)]);
    let offset = world.actors[id].geometry.start;
    let baked = &world.scene().geometries[offset].vertices;
    assert_eq!(Vec3::from(baked[0].position), Vec3::X);
    let original = bytemuck::cast_slice::<_, u8>(baked).to_vec();
    let mut turn = rig.rotations();
    turn[4..8].copy_from_slice(&Quat::from_rotation_z(1.0).to_array());
    world.actors[id].pose_gpu(&mut world.scene, &turn).unwrap();
    let rig = world.rig(id).unwrap();
    let (mut cpu, mut reference) = super::rigged_glb(&bytes).unwrap();
    reference.pose(&mut cpu, &turn).unwrap();
    assert_eq!(rig.palette(skin), reference.palette(skin));
    assert_eq!(world.scene().instances[2].transform, root);
    assert_eq!(
        world.scene().instances[3].transform,
        root * cpu.instances[1].transform
    );
    let resident = &world.scene().geometries[offset].vertices;
    assert_eq!(bytemuck::cast_slice::<_, u8>(resident), original);
    let (_, _, rest, influences) = rig.gpu_bindings().next().unwrap();
    let mut output = [crate::Vertex::default(); 3];
    crate::motion::deform(rest, influences, rig.palette(skin), &[], &mut output).unwrap();
    assert_eq!(
        bytemuck::cast_slice::<_, u8>(&output),
        bytemuck::cast_slice::<_, u8>(&cpu.geometries[0].vertices)
    );
}

#[test]
fn failed_joint_update_keeps_last_palette_and_rigid_attachment() {
    let (mut doc, mut bin) = smooth_actor();
    // Rotating joint 4 maps the doubled Y axis of its inverse bind onto
    // the parent's large X scale. Only the second palette entry overflows.
    doc["nodes"]
        .as_array_mut()
        .unwrap()
        .extend([json!({"scale":[2e38,1,1],"children":[4]}), json!({})]);
    doc["scenes"][0]["nodes"] = json!([0, 1, 3]);
    doc["skins"][0]["joints"] = json!([1, 4]);
    doc["accessors"][5]["count"] = json!(2);
    doc["bufferViews"][4]["byteLength"] = json!(128);
    for x in Mat4::from_scale(Vec3::new(1., 2., 1.)).to_cols_array() {
        bin.extend(x.to_le_bytes());
    }
    let mut world = crate::World::default();
    let id = world
        .add_glb(&pack(doc, bin), Mat4::IDENTITY, true)
        .unwrap();
    let rig = world.rig(id).unwrap();
    let old = rig.palette(0).to_vec();
    let attachment = world.scene().instances[1].transform;
    let mut turn = rig.rotations();
    let rotation = Quat::from_rotation_z(std::f32::consts::FRAC_PI_2).to_array();
    turn[4..8].copy_from_slice(&rotation);
    turn[16..20].copy_from_slice(&rotation);
    let err = world.actors[id]
        .pose_gpu(&mut world.scene, &turn)
        .unwrap_err();
    assert_eq!(err.to_string(), "invalid skin transform");
    assert_eq!(world.rig(id).unwrap().palette(0), old);
    assert_eq!(world.scene().instances[1].transform, attachment);
    turn[16..20].copy_from_slice(&Quat::IDENTITY.to_array());
    world.actors[id].pose_gpu(&mut world.scene, &turn).unwrap();
    assert_ne!(world.rig(id).unwrap().palette(0), old);
    assert_ne!(world.scene().instances[1].transform, attachment);
}

#[test]
fn gpu_eligibility_requires_smooth_weighted_geometry_and_bounded_palettes() {
    assert!(!super::Rig::default().gpu_compatible());
    assert!(
        !super::rigged_glb(&skinned_triangle())
            .unwrap()
            .1
            .gpu_compatible()
    );
    let (mut doc, mut bin) = smooth_actor();
    bin[64] = 0;
    let (mut scene, mut rig) = super::rigged_glb(&pack(doc.clone(), bin.clone())).unwrap();
    assert!(!rig.gpu_compatible());
    rig.pose(&mut scene, &rig.rotations()).unwrap();
    bin[64] = 255;
    for count in [256, 257] {
        doc["skins"][0] = json!({"joints":vec![1; count]});
        let (_, rig) = super::rigged_glb(&pack(doc.clone(), bin.clone())).unwrap();
        assert_eq!(rig.gpu_compatible(), count == 256);
    }
}

#[test]
fn pose_uses_inverse_bind_and_joints_from_a_later_root() {
    let bytes = skinned_triangle();
    let rest = from_glb(&bytes).unwrap();
    assert_eq!(rest.instances[0].transform, Mat4::IDENTITY);
    assert_eq!(
        Vec3::from(rest.geometries[0].vertices[0].position),
        Vec3::ZERO
    );
    let q = Quat::from_rotation_z(std::f32::consts::FRAC_PI_2);
    let s = from_glb_with_pose(&bytes, 1024, &[(1, q)]).unwrap();
    let p = Vec3::from(s.geometries[0].vertices[0].position);
    assert!(p.abs_diff_eq(Vec3::X - Vec3::Y, 1e-5));
    assert!(from_glb_with_pose(&bytes, 1024, &[(1, q), (1, q)]).is_err());
}

#[test]
fn rejects_amplifying_metadata_before_scene_construction() {
    let (mut doc, bin) = triangle();
    doc["nodes"] = Value::Array(vec![json!({}); 65_537]);
    let err = from_glb(&pack(doc, bin)).unwrap_err();
    assert!(format!("{err:#}").contains("at most 65536 items"));
}

#[test]
fn live_skin_returns_to_rest_in_place_and_rejects_bad_poses() {
    let bytes = skinned_triangle();
    let (mut scene, mut rig) = super::rigged_glb(&bytes).unwrap();
    let rest = rig.rotations();
    assert_eq!(rig.names(), ["", "hinge"]);
    assert_eq!(rig.skinned_geometries().collect::<Vec<_>>(), [0]);
    let vertices = scene.geometries[0].vertices.as_ptr();
    scene.geometries[0].vertices[0].uv = [0.25, 0.75];
    let mut angles = rest.clone();
    for sign in [1.0, -1.0] {
        let q = Quat::from_rotation_z(sign * std::f32::consts::FRAC_PI_2);
        angles[4..8].copy_from_slice(&q.to_array());
        rig.pose(&mut scene, &angles).unwrap();
        let pos = Vec3::from(scene.geometries[0].vertices[0].position);
        assert!(pos.abs_diff_eq(Vec3::X - sign * Vec3::Y, 1e-5));
        assert_eq!(vertices, scene.geometries[0].vertices.as_ptr());
    }
    let previous = Vec3::from(scene.geometries[0].vertices[0].position);
    angles[4] = f32::NAN;
    assert!(rig.pose(&mut scene, &angles).is_err());
    assert!(rig.pose(&mut scene, &rest[4..]).is_err());
    assert_eq!(
        Vec3::from(scene.geometries[0].vertices[0].position),
        previous
    );
    rig.pose(&mut scene, &rest).unwrap();
    let v = &scene.geometries[0].vertices[0];
    assert_eq!(Vec3::from(v.position), Vec3::ZERO);
    assert_eq!(Vec3::from(v.normal), Vec3::Z);
    assert_eq!(glam::Vec2::from(v.uv), glam::Vec2::new(0.25, 0.75));
    assert_eq!(vertices, scene.geometries[0].vertices.as_ptr());
    scene.geometries[0].vertices.pop();
    let palette = rig.palette(0).to_vec();
    angles[4..8].copy_from_slice(&Quat::from_rotation_z(1.0).to_array());
    assert!(rig.pose(&mut scene, &angles).is_err());
    assert_eq!(rig.palette(0), palette);
}

#[test]
fn live_rigid_hierarchy_updates_only_instance_transforms() {
    let (mut doc, bin) = triangle();
    doc["nodes"] = json!([
        {"children":[1]},
        {"mesh":0,"matrix":Mat4::from_translation(Vec3::X).to_cols_array()}
    ]);
    let (mut scene, mut rig) = super::rigged_glb(&pack(doc, bin)).unwrap();
    assert_eq!(rig.skinned_geometries().count(), 0);
    let mut angles = rig.rotations();
    let turn = Quat::from_rotation_z(std::f32::consts::FRAC_PI_2).to_array();
    angles[..4].copy_from_slice(&turn);
    rig.pose(&mut scene, &angles).unwrap();
    let world = scene.instances[0].transform;
    assert!(
        world
            .transform_point3(Vec3::ZERO)
            .abs_diff_eq(Vec3::Y, 1e-5)
    );
    assert_eq!(
        Vec3::from(scene.geometries[0].vertices[1].position),
        Vec3::X
    );
    angles[4..].copy_from_slice(&turn);
    assert!(rig.pose(&mut scene, &angles).is_err());
    assert_eq!(scene.instances[0].transform, world);
}
