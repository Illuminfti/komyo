import assert from 'node:assert/strict';
import test from 'node:test';
import * as T from 'three';
import { importThree, cameraView } from '../web/three-adapter.js';

// Capture the exact typed arrays at the Wasm boundary without requiring a GPU.
class Capture {
  transforms = 0;
  poses = 0;
  upload(json, vertices, indices, rgba, matrices) {
    assert.ok(vertices instanceof Float32Array && matrices instanceof Float32Array);
    assert.ok(indices instanceof Uint32Array && rgba instanceof Uint8Array);
    this.scene = JSON.parse(json);
    this.vertices = vertices;
    this.indices = indices;
    this.rgba = rgba;
    this.matrices = matrices;
  }
  setTransforms(array) {
    assert.equal(array, this.matrices);
    this.transforms++;
  }
  setVertices(array) {
    assert.equal(array, this.vertices);
    this.poses++;
  }
}

function triangle() {
  const g = new T.BufferGeometry();
  g.setAttribute('position', new T.Float32BufferAttribute([1,0,0, 0,1,0, 0,0,0], 3));
  g.computeVertexNormals();
  return g;
}

test('retains shared handles, prunes invisible subtrees and updates world transforms', () => {
  const parent = new T.Group(), root = new T.Group(), hidden = new T.Group();
  parent.add(root);
  parent.position.x = 2;
  root.position.z = 3;
  const g = triangle(), m = new T.MeshStandardMaterial({ roughness: 0.25 });
  hidden.visible = false;
  hidden.add(new T.Mesh(g, m.clone()));
  const a = new T.Mesh(g, m);
  a.position.x = 4;
  root.add(a, new T.Mesh(g, m), new T.Mesh(g, m.clone()), hidden);
  const target = new Capture();
  const bridge = importThree(target, root);
  assert.deepEqual(bridge.warnings, []);
  assert.deepEqual(target.scene.geometries, [{ vertex_count: 3, index_count: 3 }]);
  assert.deepEqual(target.scene.instances.map(i => i.material), [0, 0, 1]);
  assert.equal(target.scene.materials.length, 2);
  assert.equal(target.scene.materials[0].roughness, 0.25);
  assert.equal(target.matrices[12], 6);
  assert.equal(target.matrices[14], 3);
  parent.position.x = 3;
  bridge.sync();
  assert.equal(target.matrices[12], 7);
  assert.equal(target.transforms, 1);
  assert.equal(target.poses, 0);
});

test('draw groups respect clipping, material visibility and normalized interleaved colors', () => {
  const g = new T.PlaneGeometry(1, 1);
  g.setIndex([0,2,1, 2,3,1, 0,2,1, 2,3,1]);
  g.addGroup(0, 6, 0);
  g.addGroup(6, 3, 1);
  g.addGroup(9, 3, 2);
  g.setDrawRange(3, 9);
  const colors = new T.InterleavedBuffer(new Uint8Array([
    0,255,255,255,255, 0,255,0,0,255, 0,0,255,0,51, 0,0,0,255,255,
  ]), 5);
  g.setAttribute('color', new T.InterleavedBufferAttribute(colors, 4, 1, true));
  const mesh = new T.Mesh(g, [
    new T.MeshBasicMaterial({ vertexColors: true }),
    new T.MeshBasicMaterial({ visible: false }),
    new T.MeshBasicMaterial(),
  ]);
  const target = new Capture();
  importThree(target, mesh);
  assert.deepEqual(Array.from(target.indices), [0,1,2, 0,1,2]);
  assert.equal(target.scene.geometries.length, 2);
  assert.equal(target.scene.materials.length, 2);
  assert.equal(target.scene.materials[0].unlit, true);
  assert.deepEqual(Array.from(target.vertices.slice(6,12)), [0,0,0,1,0,Math.fround(0.2)]);
  assert.deepEqual(Array.from(target.vertices.slice(44,48)), [1,1,1,1]);
});

test('instancing composes local matrices in world order and shares matching tints', () => {
  const m = new T.MeshStandardMaterial({ color: new T.Color(0.5, 1, 0.3) });
  const mesh = new T.InstancedMesh(triangle(), m, 3);
  mesh.position.x = 4;
  mesh.scale.setScalar(2);
  mesh.setMatrixAt(1, new T.Matrix4().makeTranslation(3, 0, 0));
  mesh.setColorAt(1, new T.Color(0.5, 0, 0));
  const target = new Capture();
  const bridge = importThree(target, mesh);
  assert.deepEqual(target.scene.instances.map(a => a.material), [0, 1, 0]);
  assert.deepEqual(target.scene.materials[1].base_color, [0.25, 0, 0, 1]);
  assert.equal(target.matrices[28], 10);
  mesh.position.x = 1;
  mesh.setMatrixAt(1, new T.Matrix4().makeTranslation(5, 0, 0));
  bridge.sync();
  assert.equal(target.matrices[28], 11);
  mesh.count = 2;
  assert.throws(() => bridge.sync(), /Instance count/);
});

test('RGBA textures retain identity, orientation and channel semantics', () => {
  const data = new Uint8Array([5,6,7,8, 1,2,3,4]);
  const tex = new T.DataTexture(data, 1, 2);
  tex.flipY = true;
  tex.repeat.set(2, 3);
  tex.offset.set(-1, 0.5);
  const m = new T.MeshStandardMaterial({
    map: tex, emissiveMap: tex, roughnessMap: tex, side: T.DoubleSide,
    emissive: new T.Color(1, 0.5, 0.25), emissiveIntensity: 4,
  });
  const target = new Capture();
  importThree(target, new T.Mesh(new T.PlaneGeometry(), m));
  const material = target.scene.materials[0];
  assert.deepEqual(material.emissive, [4,2,1]);
  assert.equal(material.double_sided, true);
  assert.equal(material.base_map.texture, material.emissive_map.texture);
  assert.notEqual(material.base_map.texture, material.mr_map.texture);
  assert.deepEqual(material.base_map.scale, [2,3]);
  assert.deepEqual(material.base_map.offset, [-1,0.5]);
  assert.deepEqual(Array.from(target.rgba), [1,2,3,4, 5,6,7,8, 1,2,255,4, 5,6,255,8]);
  assert.deepEqual(Array.from(data), [5,6,7,8, 1,2,3,4]);
});

test('morph positions are local to each animated mesh even for shared geometry', () => {
  const g = triangle();
  g.morphTargetsRelative = true;
  g.morphAttributes.position = [new T.Float32BufferAttribute([2,0,0, 0,0,0, 0,0,0], 3)];
  const a = new T.Mesh(g), b = new T.Mesh(g);
  a.morphTargetInfluences[0] = 0.5;
  const target = new Capture();
  const bridge = importThree(target, new T.Group().add(a,b));
  assert.equal(target.scene.geometries.length, 2);
  assert.equal(target.vertices[0], 2);
  assert.equal(target.vertices[36], 1);
  assert.equal(target.vertices[5], 0);
  assert.ok(bridge.warnings.some(w => w.includes('normals')));
  b.morphTargetInfluences[0] = 1;
  bridge.sync();
  assert.equal(target.vertices[36], 3);
  assert.equal(target.poses, 1);
});

test('bakes skinned vertices from refreshed bone transforms', () => {
  const g = triangle();
  g.setAttribute('skinIndex', new T.Uint16BufferAttribute(new Uint16Array(12), 4));
  g.setAttribute('skinWeight', new T.Float32BufferAttribute([1,0,0,0, 1,0,0,0, 1,0,0,0], 4));
  const mesh = new T.SkinnedMesh(g, new T.MeshStandardMaterial());
  const bone = new T.Bone();
  mesh.add(bone);
  mesh.bind(new T.Skeleton([bone]));
  const target = new Capture();
  const bridge = importThree(target, mesh);
  assert.equal(target.vertices[1], 0);
  bone.position.y = 3;
  bridge.sync();
  assert.equal(target.vertices[1], 3);
  assert.equal(target.vertices[13], 4);
  assert.equal(target.poses, 1);
});

test('reports unsupported features and rejects invalid geometry before upload', () => {
  const target = new Capture();
  const m = new T.MeshPhysicalMaterial({
    map: new T.DataTexture(new Float32Array(4), 1, 1), transmission: 1,
  });
  m.onBeforeCompile = () => { throw Error('Should never run source shaders'); };
  const scene = new T.Scene().add(new T.Mesh(triangle(), m), new T.Points(), new T.AmbientLight());
  const bridge = importThree(target, scene);
  assert.equal(target.scene.materials[0].base_map, null);
  for (const word of ['shader', 'texture', 'physical', 'points', 'lights']) {
    assert.ok(bridge.warnings.some(w => w.includes(word)), word);
  }
  const empty = new Capture();
  assert.throws(() => importThree(empty, new T.Group()), /No visible triangles/);
  const broken = triangle().setIndex([0, 2, 7]);
  assert.throws(() => importThree(empty, new T.Mesh(broken)), /out of bounds/);
  assert.equal(empty.scene, undefined);
});

test('parented cameras preserve eye position and clip depth across rendering backends', () => {
  for (const C of [new T.PerspectiveCamera(60, 2, 1, 11), new T.OrthographicCamera(-1, 1, 1, -1, 1, 11)]) {
    const group = new T.Group();
    group.position.set(1, 2, 3);
    group.add(C);
    C.position.set(0, 0, 5);
    for (const space of [T.WebGLCoordinateSystem, T.WebGPUCoordinateSystem]) {
      C.coordinateSystem = space;
      C.updateProjectionMatrix();
      const target = new Float32Array(19);
      assert.equal(cameraView(C, target), target);
      assert.deepEqual([...target.slice(16)], [1, 2, 8]);
      const vp = new T.Matrix4().fromArray(target);
      for (const [z, depth] of [[7, 0], [-3, 1]]) {
        const projected = new T.Vector3(1, 2, z).applyMatrix4(vp);
        assert.ok(projected.distanceTo(new T.Vector3(0, 0, depth)) < 1e-5);
      }
    }
  }
});
