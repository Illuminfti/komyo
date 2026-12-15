import assert from 'node:assert/strict';
import test from 'node:test';
import * as T from 'three';
import { importThree, cameraView, translateThreeShaderToKomyo, KomyoWebGLRenderer, KOMYO_SCENE_COLOR_TEXTURE } from '../web/three-adapter.js';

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
    map: new T.DataTexture(new Int32Array(4), 1, 1), transmission: 1,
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

class RichCapture extends Capture {
  rawShaders = new Map();
  uniformUpdates = [];
  textures3d = [];
  customAttrs = [];
  layerMasks = [];
  instanceStates = new Map();
  environments = [];
  setEnvironment(json) { this.environments.push(JSON.parse(json)); }
  setMaterialPhysical() {}
  setActiveLayerMask(mask) { this.layerMasks.push(mask); }
  setInstanceState(index, json) { this.instanceStates.set(index, JSON.parse(json)); }
  setRawShader(slot, json) { this.rawShaders.set(slot, JSON.parse(json)); }
  setRawShaderUniforms(slot, json) { this.uniformUpdates.push({ slot, uniforms: JSON.parse(json) }); }
  uploadTexture3D(width, height, depth, format, data) {
    assert.ok(data instanceof Uint8Array);
    const id = this.textures3d.length;
    this.textures3d.push({ width, height, depth, format, data });
    return id;
  }
  setGeometryCustomAttr(geomIndex, slot, name, data) {
    assert.ok(data instanceof Float32Array);
    this.customAttrs.push({ geomIndex, slot, name, data });
  }
}

test('maps BackSide, FrontSide, and DoubleSide to native cull_mode without warnings', () => {
  const g = triangle();
  const front = new T.MeshStandardMaterial({ side: T.FrontSide });
  const back = new T.MeshStandardMaterial({ side: T.BackSide });
  const dbl = new T.MeshStandardMaterial({ side: T.DoubleSide });
  const scene = new T.Group().add(
    new T.Mesh(g, front),
    new T.Mesh(g, back),
    new T.Mesh(g, dbl),
  );
  const target = new Capture();
  const bridge = importThree(target, scene);
  assert.deepEqual(bridge.warnings, []);
  const [mFront, mBack, mDbl] = target.scene.materials;
  assert.equal(mFront.cull_mode, 'back');
  assert.equal(mFront.double_sided, false);
  assert.equal(mBack.cull_mode, 'front');
  assert.equal(mBack.double_sided, false);
  assert.equal(mDbl.cull_mode, 'none');
  assert.equal(mDbl.double_sided, true);
});

test('forwards full GPU pipeline state: blend modes, depth state, polygonOffset and renderOrder', () => {
  const g = triangle();
  const mOpaque = new T.MeshStandardMaterial({ depthWrite: false, depthTest: false, depthFunc: T.GreaterEqualDepth });
  const mNoBlend = new T.MeshStandardMaterial({ transparent: true, blending: T.NoBlending });
  const mAlpha = new T.MeshStandardMaterial({ transparent: true, depthWrite: false });
  const mPremul = new T.MeshStandardMaterial({ transparent: true, premultipliedAlpha: true });
  const mAdditive = new T.MeshStandardMaterial({ blending: T.AdditiveBlending, depthWrite: false });
  const mMultiply = new T.MeshStandardMaterial({ blending: T.MultiplyBlending });
  const mCustom = new T.MeshStandardMaterial({
    blending: T.CustomBlending,
    blendSrc: T.OneFactor,
    blendDst: T.OneMinusSrcColorFactor,
    blendEquation: T.ReverseSubtractEquation,
    blendSrcAlpha: T.ZeroFactor,
    blendDstAlpha: T.DstAlphaFactor,
    blendEquationAlpha: T.MaxEquation,
    polygonOffset: true,
    polygonOffsetFactor: -1.5,
    polygonOffsetUnits: -4,
    depthFunc: T.EqualDepth,
  });
  mCustom.renderOrder = 12;
  const mCustomDefaultAlpha = new T.MeshStandardMaterial({
    blending: T.CustomBlending,
    blendSrc: T.SrcAlphaFactor,
    blendDst: T.OneFactor,
    blendEquation: T.MinEquation,
    depthFunc: T.NotEqualDepth,
  });
  const scene = new T.Group().add(
    new T.Mesh(g, mOpaque),
    new T.Mesh(g, mNoBlend),
    new T.Mesh(g, mAlpha),
    new T.Mesh(g, mPremul),
    new T.Mesh(g, mAdditive),
    new T.Mesh(g, mMultiply),
    new T.Mesh(g, mCustom),
    new T.Mesh(g, mCustomDefaultAlpha),
  );
  const target = new Capture();
  const bridge = importThree(target, scene);
  assert.deepEqual(bridge.warnings, []);
  const mats = target.scene.materials;

  assert.equal(mats[0].blend_mode, 'opaque');
  assert.equal(mats[0].blend, false);
  assert.equal(mats[0].depth_write, false);
  assert.equal(mats[0].depth_test, false);
  assert.equal(mats[0].depth_func, 'greater_equal');
  assert.equal(mats[0].polygon_offset, undefined);

  assert.equal(mats[1].blend_mode, 'opaque');
  assert.equal(mats[1].blend, false);

  assert.equal(mats[2].blend_mode, 'alpha');
  assert.equal(mats[2].blend, true);
  assert.equal(mats[2].depth_write, false);

  assert.equal(mats[3].blend_mode, 'premultiplied_alpha');
  assert.equal(mats[3].blend, true);
  assert.equal(mats[3].depth_write, true);

  assert.equal(mats[4].blend_mode, 'additive');
  assert.equal(mats[4].blend, true);
  assert.equal(mats[4].depth_write, false);

  assert.equal(mats[5].blend_mode, 'multiply');
  assert.equal(mats[5].blend, true);

  assert.deepEqual(mats[6].blend_mode, {
    custom: {
      src_rgb: 'one',
      dst_rgb: 'one_minus_src_color',
      op_rgb: 'reverse_subtract',
      src_alpha: 'zero',
      dst_alpha: 'dst_alpha',
      op_alpha: 'max',
    },
  });
  assert.deepEqual(mats[6].polygon_offset, [-1.5, -4]);
  assert.equal(mats[6].depth_func, 'equal');
  assert.equal(mats[6].render_order, 12);

  assert.deepEqual(mats[7].blend_mode, {
    custom: {
      src_rgb: 'src_alpha',
      dst_rgb: 'one',
      op_rgb: 'min',
      src_alpha: 'src_alpha',
      dst_alpha: 'one',
      op_alpha: 'min',
    },
  });
  assert.equal(mats[7].depth_func, 'not_equal');
});

test('forwards per-instance layers.mask, renderOrder, and camera active layer mask', () => {
  const CHAR_LAYER = 11;
  const g = triangle();
  const mat = new T.MeshStandardMaterial();
  const envMesh = new T.Mesh(g, mat);
  const charMesh = new T.Mesh(g, mat);
  charMesh.layers.set(CHAR_LAYER);
  charMesh.renderOrder = 7;
  const allLayersMesh = new T.Mesh(g, mat);
  allLayersMesh.layers.enableAll();
  allLayersMesh.renderOrder = -3;

  const cam = new T.PerspectiveCamera(50, 16 / 9, 0.1, 100);
  cam.layers.set(CHAR_LAYER);
  cam.position.set(0, 1, 5);
  cam.updateMatrixWorld(true);

  const scene = new T.Scene().add(envMesh, charMesh, allLayersMesh);
  const target = new RichCapture();
  const bridge = importThree(target, scene, { camera: cam });
  assert.deepEqual(bridge.warnings, []);
  assert.equal(target.scene.instances[0].layer_mask, 1);
  assert.equal(target.scene.instances[0].render_order, undefined);
  assert.equal(target.scene.instances[1].layer_mask, 1 << CHAR_LAYER);
  assert.equal(target.scene.instances[1].render_order, 7);
  assert.equal(target.scene.instances[2].layer_mask, 0xffffffff);
  assert.equal(target.scene.instances[2].render_order, -3);
  assert.deepEqual(target.instanceStates.get(1), {
    visible: true,
    layer_mask: 1 << CHAR_LAYER,
    render_order: 7,
  });
  assert.deepEqual(target.layerMasks, [1 << CHAR_LAYER]);

  // Changing camera layers syncs via bridge.sync() without duplicate redundant calls.
  cam.layers.enable(0);
  bridge.sync();
  bridge.sync();
  assert.deepEqual(target.layerMasks, [1 << CHAR_LAYER, (1 << CHAR_LAYER) | 1]);

  // cameraView forwards camera.layers.mask even on cached camera transform hits.
  const buf = new Float32Array(19);
  cameraView(cam, buf, target);
  cam.layers.set(0);
  cameraView(cam, buf, target);
  cameraView(cam, target);
  assert.deepEqual(target.layerMasks.slice(-3), [(1 << CHAR_LAYER) | 1, 1, 1]);

  // Embedded scene camera and flat non-skinned ShaderMaterial sync cleanly.
  const flatShader = new T.ShaderMaterial({
    vertexShader: '#version 300 es\nvoid main(){ gl_Position = vec4(0.0); }',
    fragmentShader: '#version 300 es\nprecision highp float;\nuniform float uPhase;\nout vec4 o;\nvoid main(){ o = vec4(uPhase); }',
    uniforms: { uPhase: { value: 0.25 } },
  });
  const embeddedCam = new T.PerspectiveCamera();
  embeddedCam.layers.set(5);
  const flatTarget = new RichCapture();
  const flatBridge = importThree(flatTarget, new T.Scene().add(new T.Mesh(g, flatShader), embeddedCam));
  assert.deepEqual(flatBridge.warnings, []);
  assert.deepEqual(flatTarget.layerMasks, [1 << 5]);
  flatShader.uniforms.uPhase.value = 0.75;
  embeddedCam.layers.set(6);
  flatBridge.sync();
  assert.deepEqual(flatTarget.layerMasks, [1 << 5, 1 << 6]);
  assert.equal(flatTarget.uniformUpdates.length, 1);
  assert.deepEqual(flatTarget.uniformUpdates[0].uniforms.uPhase, { type: 'float', value: 0.75 });
});

test('compiles THREE.ShaderMaterial with typed uniforms, Data3DTexture, custom attrs and live uniform sync', () => {
  const g = triangle();
  g.setIndex([2, 0, 1]);
  g.setAttribute('aInkHeadWeight', new T.Float32BufferAttribute([0.25, 0.5, 0.75], 1));
  g.setAttribute('aOutlineWidth', new T.Float32BufferAttribute([1.0, 2.0, 3.0, 4.0, 5.0, 6.0], 2));
  g.setAttribute('skinIndex', new T.Uint16BufferAttribute(new Uint16Array(12), 4));
  g.setAttribute('skinWeight', new T.Float32BufferAttribute([1,0,0,0, 1,0,0,0, 1,0,0,0], 4));

  const tex2d = new T.DataTexture(new Uint8Array([255, 128, 64, 255]), 1, 1);
  const lutData = new Uint8Array(2 * 2 * 2 * 4).fill(192);
  const lut3d = new T.Data3DTexture(lutData, 2, 2, 2);
  const float3d = new T.Data3DTexture(new Float32Array(2 * 1 * 1 * 4).fill(0.5), 2, 1, 1);
  float3d.type = T.FloatType;

  const mat4 = new T.Matrix4().makeTranslation(1, 2, 3);
  const shaderMat = new T.ShaderMaterial({
    name: 'cel_outline',
    side: T.BackSide,
    vertexShader: `#version 300 es
#pragma komyo_frame
#pragma komyo_skin
#pragma komyo_custom_attrs
uniform float uTime;
void main() { gl_Position = u_vp * komyo_model_matrix() * komyo_skin_matrix() * vec4(a_pos, 1.0); }`,
    fragmentShader: `#version 300 es
precision highp float;
uniform int uSteps;
uniform float uTime;
uniform vec2 uScreen;
uniform vec3 uTint;
uniform vec4 uParams;
uniform mat4 uXform;
uniform float uWeights[3];
uniform vec4 uZones[2];
uniform sampler2D uAlbedo;
uniform sampler3D uLut3D;
uniform sampler3D uFog3D;
out vec4 o_col;
void main() { o_col = vec4(uTint, 1.0); }`,
    uniforms: {
      uSteps: { value: 3 },
      uTime: { value: 1.25 },
      uScreen: { value: new T.Vector2(1920, 1080) },
      uTint: { value: new T.Color(0.8, 0.4, 0.2) },
      uParams: { value: new T.Vector4(0.1, 0.2, 0.3, 0.4) },
      uXform: { value: mat4 },
      uWeights: { value: new Float32Array([0.2, 0.5, 0.8]) },
      uZones: { value: [new T.Vector4(1, 2, 3, 4), new T.Vector4(5, 6, 7, 8)] },
      uAlbedo: { value: tex2d },
      uLut3D: { value: lut3d },
      uFog3D: { value: float3d },
      uEmpty: { value: null },
    },
  });
  const depthMat = new T.ShaderMaterial({
    name: 'cel_depth',
    vertexShader: '#version 300 es\nvoid main() { gl_Position = vec4(0.0); }',
    fragmentShader: '#version 300 es\nprecision highp float;\nout vec4 o; void main() { o = vec4(1.0); }',
  });

  const mesh = new T.SkinnedMesh(g, shaderMat);
  mesh.customDepthMaterial = depthMat;
  const bone = new T.Bone();
  mesh.add(bone);
  mesh.bind(new T.Skeleton([bone]));

  const target = new RichCapture();
  const bridge = importThree(target, new T.Scene().add(mesh));
  assert.deepEqual(bridge.warnings.filter(w => !w.includes('normals')), []);

  const rec = target.scene.materials[0];
  assert.equal(rec.cull_mode, 'front');
  assert.equal(rec.double_sided, false);
  assert.equal(rec.raw_shader, 0);
  assert.equal(rec.custom_depth_shader, 1);

  assert.equal(target.textures3d.length, 2);
  assert.equal(target.textures3d[0].format, 'rgba8_unorm');
  assert.deepEqual([target.textures3d[0].width, target.textures3d[0].height, target.textures3d[0].depth], [2, 2, 2]);
  assert.equal(target.textures3d[0].data.length, 32);
  assert.equal(target.textures3d[1].format, 'rgba16_float');
  assert.equal(target.textures3d[1].data.length, 16);

  // Verify custom vertex attributes are compacted in index order [2, 0, 1] and padded to vec4.
  assert.equal(target.customAttrs.length, 2);
  assert.equal(target.customAttrs[0].name, 'aInkHeadWeight');
  assert.equal(target.customAttrs[0].slot, 0);
  assert.deepEqual(Array.from(target.customAttrs[0].data), [
    0.75, 0, 0, 0,
    0.25, 0, 0, 0,
    0.5, 0, 0, 0,
  ]);
  assert.equal(target.customAttrs[1].name, 'aOutlineWidth');
  assert.equal(target.customAttrs[1].slot, 1);
  assert.deepEqual(Array.from(target.customAttrs[1].data), [
    5, 6, 0, 0,
    1, 2, 0, 0,
    3, 4, 0, 0,
  ]);

  const desc = target.rawShaders.get(0);
  assert.equal(desc.name, 'cel_outline');
  assert.equal(desc.supports_skinning, true);
  assert.equal(desc.supports_morph, false);
  assert.deepEqual(desc.custom_attrs, ['aInkHeadWeight', 'aOutlineWidth']);
  assert.deepEqual(desc.uniforms.uSteps, { type: 'int', value: 3 });
  assert.deepEqual(desc.uniforms.uTime, { type: 'float', value: 1.25 });
  assert.deepEqual(desc.uniforms.uScreen, { type: 'vec2', value: [1920, 1080] });
  assert.deepEqual(desc.uniforms.uTint, { type: 'vec3', value: [0.8, 0.4, 0.2] });
  assert.deepEqual(desc.uniforms.uParams, { type: 'vec4', value: [0.1, 0.2, 0.3, 0.4] });
  assert.deepEqual(desc.uniforms.uXform, {
    type: 'mat4',
    value: [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [1, 2, 3, 1]],
  });
  assert.deepEqual(desc.uniforms.uWeights.type, 'float_array');
  assert.equal(desc.uniforms.uWeights.value.length, 3);
  assert.deepEqual(desc.uniforms.uZones, {
    type: 'vec4_array',
    value: [[1, 2, 3, 4], [5, 6, 7, 8]],
  });
  assert.deepEqual(desc.textures.uAlbedo, { kind: 'scene2_d', index: 0 });
  assert.deepEqual(desc.textures.uLut3D, { kind: 'scene3_d', index: 0 });
  assert.deepEqual(desc.textures.uFog3D, { kind: 'scene3_d', index: 1 });

  // Hot-sync mutable shader uniforms on sync() and skip when unchanged.
  shaderMat.uniforms.uTime.value = 4.5;
  shaderMat.uniforms.uTint.value.set(0.1, 0.5, 0.9);
  bridge.sync();
  bridge.sync();
  assert.equal(target.uniformUpdates.length, 1);
  assert.equal(target.uniformUpdates[0].slot, 0);
  assert.deepEqual(target.uniformUpdates[0].uniforms.uTime, { type: 'float', value: 4.5 });
  assert.deepEqual(target.uniformUpdates[0].uniforms.uTint, { type: 'vec3', value: [0.1, 0.5, 0.9] });

  // Legacy viewer without setRawShader preserves fallback warning behavior.
  const legacy = new Capture();
  const legacyBridge = importThree(legacy, new T.Mesh(triangle(), shaderMat));
  assert.ok(legacyBridge.warnings.some(w => w.includes('shader')));
  assert.equal(legacy.scene.materials[0].raw_shader, undefined);
});

test('maps VRM userData.vrmMaterialProperties and MToon material fields into record.mtoon', () => {
  const g = triangle();
  const vrmMat = new T.MeshStandardMaterial({ name: 'vrm_body' });
  vrmMat.userData.vrmMaterialProperties = {
    shadeColorFactor: [0.42, 0.34, 0.52],
    shadingShiftFactor: -0.15,
    shadingToonyFactor: 0.88,
    parametricRimColorFactor: new T.Color(0.9, 0.7, 1.0),
    parametricRimFresnelPowerFactor: 4.2,
    parametricRimLiftFactor: 0.12,
    matcapFactor: [0.8, 0.8, 0.9],
    outlineWidthFactor: 0.0035,
    outlineColorFactor: [0.12, 0.08, 0.16],
  };

  const directMToon = new T.Material();
  directMToon.name = 'direct_mtoon';
  directMToon.isMToonMaterial = true;
  directMToon.shadeColorFactor = new T.Color(0.3, 0.2, 0.4);
  directMToon.shadingShiftFactor = 0.2;
  directMToon.shadingToonyFactor = 0.75;
  directMToon.parametricRimColorFactor = new T.Color(1, 0.5, 0.25);
  directMToon.parametricRimFresnelPowerFactor = 3.0;
  directMToon.parametricRimLiftFactor = 0.05;
  directMToon.outlineWidthFactor = 0.005;

  const scene = new T.Group().add(new T.Mesh(g, vrmMat), new T.Mesh(g, directMToon));
  const target = new Capture();
  const bridge = importThree(target, scene);
  assert.deepEqual(bridge.warnings, []);
  assert.deepEqual(target.scene.materials[0].mtoon, {
    shade_color: [0.42, 0.34, 0.52],
    shading_shift: -0.15,
    shading_toony: 0.88,
    rim_color: [0.9, 0.7, 1.0],
    rim_fresnel_power: 4.2,
    rim_lift: 0.12,
    matcap_factor: [0.8, 0.8, 0.9],
    outline_width: 0.0035,
    outline_color: [0.12, 0.08, 0.16],
  });
  assert.deepEqual(target.scene.materials[1].mtoon, {
    shade_color: [0.3, 0.2, 0.4],
    shading_shift: 0.2,
    shading_toony: 0.75,
    rim_color: [1, 0.5, 0.25],
    rim_fresnel_power: 3.0,
    rim_lift: 0.05,
    matcap_factor: [1, 1, 1],
    outline_width: 0.005,
    outline_color: [0, 0, 0],
  });
});

test('routes 65-blendshape SkinnedMesh to GPU skinning + GPU morph targets with zero CPU baking', () => {
  const attached = [];
  const skinCalls = [];
  const morphTargets = [];
  const morphWeights = [];
  let cpuVertexCalls = 0;
  const target = {
    upload(json, vertices, indices, rgba, matrices) {
      this.scene = JSON.parse(json);
      this.matrices = matrices.slice();
    },
    setTransforms(matrices) { this.matrices = matrices.slice(); },
    setVertices() { cpuVertexCalls++; },
    setInstanceState() {},
    attachSkinnedMesh(specJson, verts, idx, joints, weights) {
      const id = attached.length;
      attached.push({ spec: JSON.parse(specJson), verts, idx, joints, weights });
      return JSON.stringify({ geometry_id: 10 + id, instance_id: 1 + id, skin_id: id });
    },
    setSkinMatrices(skinId, mats) { skinCalls.push({ skinId, len: mats.length, tx: mats[12] }); },
    setMorphTargets(geomId, count, posDeltas, normDeltas) {
      morphTargets.push({ geomId, count, posLen: posDeltas.length, normLen: normDeltas.length });
    },
    setMorphWeights(geomId, w) { morphWeights.push({ geomId, w64: w[64] }); },
  };
  const geom = new T.PlaneGeometry(1, 1);
  const vCount = geom.attributes.position.count;
  geom.setAttribute('skinIndex', new T.Uint16BufferAttribute(new Uint16Array(vCount * 4), 4));
  const wArr = new Float32Array(vCount * 4);
  for (let i = 0; i < vCount; i++) wArr[i * 4] = 1;
  geom.setAttribute('skinWeight', new T.Float32BufferAttribute(wArr, 4));
  geom.morphAttributes.position = [];
  for (let t = 0; t < 65; t++) {
    const arr = new Float32Array(vCount * 3);
    if (t === 64) for (let i = 0; i < vCount; i++) arr[i * 3] = 2.5;
    geom.morphAttributes.position.push(new T.BufferAttribute(arr, 3));
  }
  const mesh = new T.SkinnedMesh(geom, new T.MeshBasicMaterial({ color: 0x00ff88 }));
  const bone = new T.Bone();
  const skel = new T.Skeleton([bone]);
  mesh.add(bone);
  mesh.bind(skel);
  const scene = new T.Scene();
  scene.add(mesh);

  const bridge = importThree(target, scene);
  assert.equal(attached.length, 1);
  assert.equal(morphTargets.length, 1);
  assert.equal(morphTargets[0].count, 65);
  assert.equal(morphTargets[0].geomId, 10);
  assert.equal(cpuVertexCalls, 0);

  bone.position.x = 3.25;
  mesh.morphTargetInfluences[64] = 0.75;
  bridge.sync();
  assert.equal(cpuVertexCalls, 0);
  assert.ok(Math.abs(skinCalls.at(-1).tx - 3.25) < 1e-5);
  assert.equal(morphWeights.at(-1).w64, 0.75);
});

test('live sync mutates visibility, InstancedMesh.count, dynamic cloth vertices, and material swaps in O(1)', () => {
  const states = [];
  const mutations = [];
  const subUploads = [];
  const target = {
    upload(json, vertices, indices, rgba, matrices) {
      this.scene = JSON.parse(json);
      this.matrices = matrices.slice();
    },
    setTransforms(matrices) { this.matrices = matrices.slice(); },
    setVertices() {},
    setInstanceState(index, json) { states.push({ index, state: JSON.parse(json) }); },
    mutateScene(opsJson) { mutations.push(...JSON.parse(opsJson)); return '{}'; },
    updateGeometryVertices(geomId, verts, off) { subUploads.push({ geomId, x0: verts[0], off }); },
  };
  const scene = new T.Scene();
  const clothGeom = new T.PlaneGeometry(1, 1);
  const matA = new T.MeshBasicMaterial({ color: 0xff0000 });
  const matB = new T.MeshBasicMaterial({ color: 0x00ff00 });
  const cloth = new T.Mesh(clothGeom, matA);
  const inst = new T.InstancedMesh(new T.BoxGeometry(1, 1, 1), matA, 4);
  inst.count = 2;
  scene.add(cloth, inst);

  const bridge = importThree(target, scene);
  assert.equal(target.scene.instances.length, 5);

  cloth.visible = false;
  clothGeom.attributes.position.setX(0, 4.5);
  clothGeom.attributes.position.needsUpdate = true;
  cloth.material = matB;
  inst.count = 3;
  bridge.sync();

  assert.ok(states.some(s => s.index === 0 && s.state.visible === false));
  assert.ok(subUploads.length === 1 && Math.abs(subUploads[0].x0 - 4.5) < 1e-5);
  assert.ok(mutations.some(op => op.op === 'set_instance_range_visible' && op.active_count === 3));
  assert.ok(mutations.some(op => op.op === 'add_material'));
  assert.ok(mutations.some(op => op.op === 'set_instance_material' && op.index === 0));
});

test('supports CubeTexture env/bg, HDR Float/HalfFloat/Red DataTextures, bumpMap, displacementMap, KTX2, live CanvasTexture, drawRange, and pkg-core overlays', () => {
  const envCalls = [];
  const texSourceUpdates = [];
  const drawRangeUpdates = [];
  const lineCalls = [];
  const pointCalls = [];
  const spriteCalls = [];
  const target = {
    upload(json, vertices, indices, rgba, matrices) {
      this.scene = JSON.parse(json);
      this.vertices = vertices.slice();
      this.rgba = rgba.slice();
      this.matrices = matrices.slice();
    },
    setTransforms(matrices) { this.matrices = matrices.slice(); },
    setVertices() {},
    setEnvironment(json) { envCalls.push(JSON.parse(json)); },
    setMaterialPhysical() {},
    setLines(slot, buf) { lineCalls.push({ slot, len: buf.length }); },
    setPoints(slot, buf) { pointCalls.push({ slot, len: buf.length }); },
    setSprites(slot, buf, tex) { spriteCalls.push({ slot, len: buf.length, tex }); },
    updateTextureFromSource(id, src) { texSourceUpdates.push({ id, src }); },
    setGeometryDrawRange(id, start, count) { drawRangeUpdates.push({ id, start, count }); },
  };

  const scene = new T.Scene();
  // 1) CubeTexture environment -> 256x128 equirectangular + PMREM bake, zero CubeTexture warnings
  const makeFace = (r, g, b) => ({ width: 2, height: 2, data: new Uint8Array([r,g,b,255, r,g,b,255, r,g,b,255, r,g,b,255]) });
  const cubeTex = new T.CubeTexture([
    makeFace(255, 0, 0), makeFace(0, 255, 0),
    makeFace(0, 0, 255), makeFace(255, 255, 0),
    makeFace(255, 0, 255), makeFace(0, 255, 255),
  ]);
  scene.environment = cubeTex;

  // 2) HDR Float32Array DataTexture (peak > 1.0 -> RGBM), 1-ch RedFormat bumpMap, displacementMap
  const hdrData = new Float32Array([4.0, 2.0, 1.0, 1.0, 0.5, 0.5, 0.5, 1.0, 1.0, 3.0, 2.0, 1.0, 0.2, 0.2, 0.2, 1.0]);
  const hdrTex = new T.DataTexture(hdrData, 2, 2, T.RGBAFormat, T.FloatType);
  const bumpData = new Uint8Array([0, 255, 128, 64]);
  const bumpTex = new T.DataTexture(bumpData, 2, 2, T.RedFormat, T.UnsignedByteType);
  const dispData = new Uint8Array([255, 255, 255, 255]);
  const dispTex = new T.DataTexture(dispData, 2, 2, T.RedFormat, T.UnsignedByteType);
  const g1 = new T.PlaneGeometry(1, 1);
  const m1 = new T.MeshStandardMaterial({
    map: hdrTex,
    bumpMap: bumpTex,
    bumpScale: 1.5,
    displacementMap: dispTex,
    displacementScale: 0.5,
    displacementBias: 0.0,
  });
  const mesh1 = new T.Mesh(g1, m1);
  scene.add(mesh1);

  // 3) KTX2 CompressedTexture (must NOT be rejected by reference()!)
  const fakeKtx2 = new Uint8Array(96);
  fakeKtx2.set([0xAB, 0x4B, 0x54, 0x58, 0x20, 0x32, 0x30, 0xBB, 0x0D, 0x0A, 0x1A, 0x0A], 0);
  const ktxTex = new T.CompressedTexture([{ data: new Uint8Array(8), width: 4, height: 4 }], 4, 4, T.RGBA_S3TC_DXT1_Format);
  ktxTex.userData.ktx2Bytes = fakeKtx2;
  scene.add(new T.Mesh(new T.PlaneGeometry(1, 1), new T.MeshBasicMaterial({ map: ktxTex })));

  // 4) Live CanvasTexture mock (triggers zero-copy updateTextureFromSource on version bump)
  const canvasImg = { tagName: 'CANVAS', width: 2, height: 2, data: new Uint8Array(16).fill(200) };
  const liveTex = new T.Texture(canvasImg);
  liveTex.isCanvasTexture = true;
  scene.add(new T.Mesh(new T.PlaneGeometry(1, 1), new T.MeshBasicMaterial({ map: liveTex })));

  // 5) pkg-core Line, Points, Sprite overlays
  const line = new T.LineSegments(new T.BufferGeometry().setFromPoints([new T.Vector3(0,0,0), new T.Vector3(1,1,1)]), new T.LineBasicMaterial({ color: 0xff00ff }));
  const pts = new T.Points(new T.BufferGeometry().setFromPoints([new T.Vector3(0,1,0)]), new T.PointsMaterial({ size: 0.5, color: 0x00ffff }));
  const spr = new T.Sprite(new T.SpriteMaterial({ color: 0xffff00 }));
  scene.add(line, pts, spr);

  const bridge = importThree(target, scene);
  assert.ok(!bridge.warnings.some(w => /CubeTexture|bump|displacement|CompressedTexture|Equirectangular/i.test(w)),
    `unexpected warnings: ${bridge.warnings.join('; ')}`);
  assert.equal(envCalls.length, 1);
  assert.equal(envCalls[0].pmrem_bake, true);
  assert.equal(typeof envCalls[0].hdr_env_texture, 'number');
  // HDR Float32 texture encoded with is_hdr_rgbm = true
  assert.ok(target.scene.textures.some(t => t.is_hdr_rgbm === true));
  // bumpMap synthesized into normal_map
  assert.ok(target.scene.materials[0].normal_map !== null);
  // displacementMap displaced PlaneGeometry +Z normal by +0.5
  assert.ok(Math.abs(target.vertices[2] - 0.5) < 1e-4, `expected z=0.5, got ${target.vertices[2]}`);
  // KTX2 compressed bytes preserved
  assert.ok(target.scene.textures.some(t => t.ktx2_bytes === 96));
  // pkg-core Lines, Points, Sprites all wired
  assert.ok(lineCalls.length === 1 && lineCalls[0].len === 14);
  assert.ok(pointCalls.length === 1 && pointCalls[0].len === 8);
  assert.ok(spriteCalls.length === 1 && spriteCalls[0].len === 12);

  // Live sync: CanvasTexture version bump + geometry.drawRange mutation
  liveTex.needsUpdate = true;
  g1.setDrawRange(0, 3);
  bridge.sync();
  assert.equal(texSourceUpdates.length, 1);
  assert.equal(drawRangeUpdates.length, 1);
  assert.deepEqual(drawRangeUpdates[0], { id: 0, start: 0, count: 3 });
});

test('pkg-core adapter enables physical PBR, single-draw instanceColor, onBeforeCompile capture and zero-JSON bridges', () => {
  const rawShaders = [];
  const rawUniformUpdates = [];
  const customAttrsEx = [];
  const rangeVisCalls = [];
  const geomMorphCalls = [];
  const target = {
    upload(json, vertices, indices, rgba, matrices) {
      this.scene = JSON.parse(json);
      this.matrices = matrices;
    },
    setTransforms() {},
    setMaterialState() {},
    setRawShader(slot, json) { rawShaders.push({ slot, desc: JSON.parse(json) }); },
    setRawShaderUniforms(slot, json) { rawUniformUpdates.push({ slot, uniforms: JSON.parse(json) }); },
    setGeometryCustomAttr() {},
    setGeometryCustomAttrEx(geomId, slot, name, data, divisor) {
      customAttrsEx.push({ geomId, slot, name, len: data.length, divisor });
    },
    setInstanceRangeVisible(start, activeCount, cap) {
      rangeVisCalls.push({ start, activeCount, cap });
    },
    setMorphTargets() {},
    setGeometryMorphWeights(geomId, weights) {
      geomMorphCalls.push({ geomId, w0: weights[0] });
    },
  };

  const scene = new T.Scene();

  // 1) Physical PBR material on pkg-core (no setMaterialPhysical method, only setMaterialState)
  const physMat = new T.MeshPhysicalMaterial({ color: 0xffffff, clearcoat: 0.9, sheen: 0.5, transmission: 0.4 });
  const mPhys = new T.Mesh(new T.BoxGeometry(1, 1, 1), physMat);
  scene.add(mPhys);

  // 2) InstancedMesh with instanceColor stays 1 single material + divisor=1 aInstanceColor attribute
  const inst = new T.InstancedMesh(new T.BoxGeometry(1, 1, 1), new T.MeshStandardMaterial({ color: 0xffffff }), 4);
  for (let i = 0; i < 4; i++) {
    inst.setMatrixAt(i, new T.Matrix4().makeTranslation(i * 2, 0, 0));
    inst.setColorAt(i, new T.Color(i * 0.25, 0.5, 1.0 - i * 0.25));
  }
  scene.add(inst);

  // 3) Material with real onBeforeCompile hook + live uniform
  const uRim = { value: 0.75 };
  const obcMat = new T.MeshStandardMaterial({ color: 0xff88cc });
  obcMat.onBeforeCompile = (shader) => {
    shader.uniforms.uRim = uRim;
    shader.fragmentShader = shader.fragmentShader
      .replace('#include <common>', '#include <common>\nuniform float uRim;')
      .replace('#include <lights_fragment_end>', '#include <lights_fragment_end>\nlit += vec3(uRim * 0.1);');
  };
  const mObc = new T.Mesh(new T.BoxGeometry(1, 1, 1), obcMat);
  scene.add(mObc);

  // 4) Morphed mesh uses unambiguous setGeometryMorphWeights
  const gMorph = new T.BoxGeometry(1, 1, 1);
  gMorph.morphAttributes.position = [gMorph.attributes.position.clone()];
  const mMorph = new T.Mesh(gMorph, new T.MeshStandardMaterial({ color: 0xffffff }));
  mMorph.morphTargetInfluences = [0.6];
  scene.add(mMorph);

  const bridge = importThree(target, scene);
  assert.ok(!bridge.warnings.some(w => /Extra physical layers|Custom shader hooks/i.test(w)),
    `unexpected warnings: ${bridge.warnings.join('; ')}`);
  assert.ok(Math.abs(target.scene.materials[0].clearcoat - 0.9) < 1e-5);
  assert.ok(Math.abs(target.scene.materials[0].transmission - 0.4) < 1e-5);

  // InstancedMesh used 1 shared material for all 4 instances (4 total materials across 4 meshes, not 7!)
  assert.equal(target.scene.materials.length, 4);
  assert.equal(customAttrsEx.length, 1);
  assert.equal(customAttrsEx[0].name, 'aInstanceColor');
  assert.equal(customAttrsEx[0].divisor, 1);
  assert.equal(customAttrsEx[0].len, 16);

  // onBeforeCompile captured into raw shader with base_material='pbr' & live uniform
  const obcShader = rawShaders.find(r => r.desc.hooks?.fragment_pars?.includes('uRim'));
  assert.ok(obcShader, 'onBeforeCompile hook should register a synthesized raw shader');
  assert.equal(obcShader.desc.base_material, 'pbr');
  assert.ok(obcShader.desc.hooks.fragment_lighting.includes('uRim'));

  // Live zero-JSON updates: InstancedMesh.count + onBeforeCompile uniform + morph weight
  inst.count = 2;
  uRim.value = 1.5;
  mMorph.morphTargetInfluences[0] = 0.25;
  bridge.sync();
  assert.deepEqual(rangeVisCalls, [{ start: 1, activeCount: 2, cap: 4 }]);
  assert.ok(rawUniformUpdates.some(u => u.slot === obcShader.slot && Math.abs(u.uniforms.uRim.value - 1.5) < 1e-5));
  assert.ok(geomMorphCalls.some(c => Math.abs(c.w0 - 0.25) < 1e-5));
});

test('forwards alphaToCoverage, texture anisotropy, 3D RepeatWrapping sampler, translates GLSL1+#include+onBeforeCompile, and drives KomyoWebGLRenderer', async () => {
  const rawShaders = [];
  const tex3dCalls = [];
  const graphCalls = [];
  const draws = [];
  let prewarmed = 0;
  const target = {
    upload(json, vertices, indices, rgba, matrices) {
      this.scene = JSON.parse(json);
      this.matrices = matrices;
    },
    setTransforms() {},
    setMaterialState() {},
    setRawShader(slot, json) { rawShaders.push({ slot, desc: JSON.parse(json) }); },
    setRawShaderUniforms() {},
    setGeometryCustomAttr() {},
    setGeometryCustomAttrEx() {},
    setActiveLayerMask() {},
    uploadTexture3D(w, h, d, fmt, data, samplerJson) {
      tex3dCalls.push({ w, h, d, fmt, sampler: samplerJson ? JSON.parse(samplerJson) : null });
      return tex3dCalls.length - 1;
    },
    prewarmShaders() { prewarmed++; return rawShaders.length; },
    pendingShaderCompiles() { return 0; },
    renderGraph(cmdJson) {
      const cmd = JSON.parse(cmdJson);
      graphCalls.push(cmd);
      if (cmd.op === 'create_target') return JSON.stringify({ created_targets: [0] });
      if (cmd.op === 'read_pixels') return JSON.stringify({ read_pixels: [[11, 22, 33, 255]] });
      return JSON.stringify({ passes_executed: 1 });
    },
    drawCamera(view) { draws.push(Array.from(view)); },
    stats() { return JSON.stringify({ draws: 7, triangles: 1234 }); },
    resize(w, h) { this.resized = [w, h]; },
    free() { this.freed = true; },
  };

  const scene = new T.Scene();
  // 1) alphaToCoverage + anisotropy=16 texture
  const texAniso = new T.DataTexture(new Uint8Array(16).fill(255), 2, 2);
  texAniso.anisotropy = 16;
  const a2cMat = new T.MeshStandardMaterial({ map: texAniso, alphaTest: 0.5, alphaToCoverage: true });
  scene.add(new T.Mesh(new T.PlaneGeometry(1, 1), a2cMat));

  // 2) GLSL1 ShaderMaterial with 4 custom attrs, flat varying, texture2D, Data3DTexture RepeatWrapping, and #include chunks
  const tex3d = new T.Data3DTexture(new Uint8Array(2 * 2 * 2 * 4).fill(128), 2, 2, 2);
  tex3d.wrapS = T.RepeatWrapping;
  tex3d.wrapT = T.RepeatWrapping;
  tex3d.wrapR = T.RepeatWrapping;
  tex3d.minFilter = T.LinearFilter;
  tex3d.magFilter = T.LinearFilter;
  const gCity = new T.PlaneGeometry(1, 1);
  gCity.setAttribute('plate', new T.Float32BufferAttribute(new Float32Array(16), 4));
  gCity.setAttribute('atlasUv', new T.Float32BufferAttribute(new Float32Array(8), 2));
  gCity.setAttribute('paint', new T.Float32BufferAttribute(new Float32Array(12), 3));
  gCity.setAttribute('aLodRadius', new T.Float32BufferAttribute(new Float32Array(4), 1));
  const cityMat = new T.ShaderMaterial({
    uniforms: { featureMap: { value: texAniso }, uVol: { value: tex3d } },
    vertexShader: `
      attribute vec4 plate;
      attribute vec2 atlasUv;
      attribute vec3 paint;
      attribute float aLodRadius;
      varying vec2 vPlate;
      flat varying vec2 vTag;
      void main() {
        vPlate = plate.xy + atlasUv;
        vTag = vec2(paint.x, aLodRadius);
        gl_Position = projectionMatrix * viewMatrix * vec4(position, 1.0);
      }
    `,
    fragmentShader: `
      #include <common>
      #include <packing>
      uniform sampler2D featureMap;
      uniform sampler3D uVol;
      varying vec2 vPlate;
      flat varying vec2 vTag;
      void main() {
        vec4 a = texture2D(featureMap, vPlate);
        vec4 b = texture(uVol, vec3(vPlate, vTag.x));
        gl_FragColor = vec4(a.rgb * b.rgb, 1.0);
        #include <tonemapping_fragment>
        #include <colorspace_fragment>
      }
    `,
  });
  scene.add(new T.Mesh(gCity, cityMat));

  // 3) Full Three.js onBeforeCompile (UnifyShaderPatch-style using diffuseColor, outgoingLight, viewMatrix, cameraPosition)
  const unifyMat = new T.MeshStandardMaterial({ color: 0xffffff, map: texAniso });
  unifyMat.onBeforeCompile = (shader) => {
    shader.uniforms.uUnifyTint = { value: new T.Color(0.8, 0.9, 1.0) };
    shader.vertexShader = shader.vertexShader
      .replace('#include <common>', '#include <common>\nvarying vec3 vUnifyWorldPos;')
      .replace('#include <project_vertex>', '#include <project_vertex>\nvUnifyWorldPos = (modelMatrix * vec4(transformed, 1.0)).xyz;');
    shader.fragmentShader = shader.fragmentShader
      .replace('#include <common>', '#include <common>\nuniform vec3 uUnifyTint;\nvarying vec3 vUnifyWorldPos;')
      .replace('#include <color_fragment>', '#include <color_fragment>\ndiffuseColor.rgb *= uUnifyTint;')
      .replace('#include <opaque_fragment>', 'outgoingLight *= mix(0.8, 1.0, clamp(length(cameraPosition - vUnifyWorldPos) * 0.1, 0.0, 1.0));\n#include <opaque_fragment>');
  };
  scene.add(new T.Mesh(new T.BoxGeometry(1, 1, 1), unifyMat));

  // Drive through KomyoWebGLRenderer drop-in facade
  const renderer = new KomyoWebGLRenderer(target, { width: 640, height: 360 });
  renderer.setPixelRatio(2);
  renderer.setSize(640, 360);
  assert.deepEqual(target.resized, [1280, 720]);

  const cam = new T.PerspectiveCamera(60, 640 / 360, 0.1, 100);
  cam.position.set(0, 1, 4);
  await renderer.compileAsync(scene, cam);
  assert.equal(prewarmed, 1);
  assert.ok(renderer.info.programs.length >= 2);

  // Verify material alpha_to_coverage, texture anisotropy=16, and 3D RepeatWrapping sampler
  assert.equal(target.scene.materials[0].alpha_to_coverage, true);
  assert.equal(target.scene.textures[0].anisotropy, 16);
  assert.equal(tex3dCalls.length, 1);
  assert.deepEqual(tex3dCalls[0].sampler, {
    wrap_u: 'repeat',
    wrap_v: 'repeat',
    wrap_w: 'repeat',
    filter: 'linear',
  });

  // Verify GLSL1 -> 300es translation on cityMat + full onBeforeCompile translation on unifyMat
  const cityRaw = rawShaders[0].desc;
  assert.ok(cityRaw.glsl_vs.startsWith('#version 300 es'));
  assert.ok(cityRaw.glsl_vs.includes('plate = a_custom0;'));
  assert.ok(cityRaw.glsl_vs.includes('atlasUv = a_custom1.xy;'));
  assert.ok(cityRaw.glsl_vs.includes('paint = a_custom2.xyz;'));
  assert.ok(cityRaw.glsl_vs.includes('aLodRadius = a_custom3.x;'));
  assert.ok(cityRaw.glsl_vs.includes('flat out vec2 vTag;'));
  assert.ok(cityRaw.glsl_fs.includes('flat in vec2 vTag;'));
  assert.ok(cityRaw.glsl_fs.includes('texture(featureMap, vPlate)'));
  assert.ok(!cityRaw.glsl_fs.includes('#include'));
  assert.ok(!cityRaw.glsl_fs.includes('gl_FragColor'));
  assert.ok(!cityRaw.glsl_fs.includes('#pragma komyo_shadow'), '16-sampler unlit city shader should not pull shadow pragma');

  const unifyRaw = rawShaders[1].desc;
  assert.ok(unifyRaw.glsl_vs.startsWith('#version 300 es'));
  assert.ok(unifyRaw.glsl_fs.includes('uUnifyTint'));
  assert.ok(unifyRaw.glsl_fs.includes('#pragma komyo_shadow'));
  assert.ok(unifyRaw.glsl_fs.includes('#pragma komyo_ibl'));
  assert.ok(!unifyRaw.glsl_fs.includes('#include'));

  // Verify render -> offscreen RT + readRenderTargetPixels + canvas render
  const rt = new T.WebGLRenderTarget(320, 180, { type: T.HalfFloatType });
  renderer.setRenderTarget(rt);
  renderer.render(scene, cam);
  assert.ok(graphCalls.some(c => c.op === 'create_target' && c.format === 'rgba16_float'));
  assert.ok(graphCalls.some(c => c.op === 'render_pass' && c.target === 0));
  const px = new Uint8Array(4);
  renderer.readRenderTargetPixels(rt, 0, 0, 1, 1, px);
  assert.deepEqual(Array.from(px), [11, 22, 33, 255]);
  renderer.setRenderTarget(null);
  renderer.render(scene, cam);
  assert.ok(graphCalls.some(c => c.op === 'render_pass' && c.target === null));
  assert.equal(renderer.info.render.frame, 2);
  assert.equal(renderer.info.render.calls, 7);
  renderer.dispose();
  assert.equal(target.freed, true);

  // Direct translator API check (fullscreen quad, sampler3D precision, sRGBTransferEOTF, skinning getBoneMatrix)
  const direct = translateThreeShaderToKomyo(
    'varying vec2 vUv;\nvoid main() { vUv = uv; gl_Position = vec4(position.xy, 0.0, 1.0); }',
    'uniform sampler3D uLut;\nvarying vec2 vUv;\nvoid main() { gl_FragColor = sRGBTransferEOTF(texture(uLut, vec3(vUv, 0.5))); }',
  );
  assert.equal(direct.translated, true);
  assert.ok(direct.glsl_vs.includes('gl_VertexID'));
  assert.ok(direct.glsl_vs.includes('out vec2 vUv;'));
  assert.ok(direct.glsl_fs.includes('precision highp sampler3D;'));
  assert.ok(direct.glsl_fs.includes('vec4 sRGBTransferEOTF'));
  assert.ok(direct.glsl_fs.includes('o_col = sRGBTransferEOTF'));

  const skinnedDirect = translateThreeShaderToKomyo(
    '#include <common>\n#include <skinning_pars_vertex>\nvoid main() { #include <begin_vertex>\n #include <skinbase_vertex>\n mat4 h = getBoneMatrix(1.0); gl_Position = projectionMatrix * modelViewMatrix * h * vec4(transformed, 1.0); }',
    'void main() { gl_FragColor = vec4(1.0); }',
    { supportsSkinning: true },
  );
  assert.ok(skinnedDirect.glsl_vs.includes('mat4 getBoneMatrix(const in float i)'));
  assert.ok(skinnedDirect.glsl_vs.includes('komyo_bone_mat(uint(max(i, 0.0)))'));
  assert.ok(skinnedDirect.glsl_vs.includes('skinIndex = vec4(komyo_skin_index());'));
  assert.ok(skinnedDirect.glsl_vs.includes('viewMatrix = u_view; projectionMatrix = u_proj;'));
  assert.ok(skinnedDirect.glsl_fs.includes('viewMatrix = u_view;'));
});

test('supports mat3/vec2[]/vec3[]/mat4[] uniforms, InstancedMesh instanceMatrix, inline varying, multi-scene post-FX, dynamic scene.add, and overrideMaterial', () => {
  const rawShaders = new Map();
  const rawUniformUpdates = [];
  const graphCalls = [];
  const mutations = [];
  const viewProjCalls = [];
  let uploadCount = 0;
  let nextMatId = 10;
  let nextTargetId = 0;
  const target = {
    upload(desc) {
      uploadCount++;
      this.scene = JSON.parse(desc);
      nextMatId = this.scene.materials.length;
    },
    setTransforms() {},
    setVertices() {},
    setEnvironment() {},
    setActiveLayerMask() {},
    setCameraViewProj(v, p) { viewProjCalls.push({ v: Array.from(v), p: Array.from(p) }); },
    setGeometryCustomAttr() {},
    setGeometryCustomAttrEx() {},
    setRawShader(slot, json) { rawShaders.set(slot, JSON.parse(json)); },
    setRawShaderUniforms(slot, json) { rawUniformUpdates.push({ slot, uniforms: JSON.parse(json) }); },
    mutateScene(json) {
      const ops = JSON.parse(json);
      mutations.push(ops);
      const material_ids = ops.filter(o => o.op === 'add_material').map(() => nextMatId++);
      return JSON.stringify({ material_ids });
    },
    renderGraph(json) {
      const cmd = JSON.parse(json);
      graphCalls.push(cmd);
      if (cmd.op === 'create_target') return JSON.stringify({ created_targets: [nextTargetId++] });
      return JSON.stringify({});
    },
    drawCamera() {},
  };

  // Inline single-line varying + mat3 / vec2[] / vec3[] / mat4[] + InstancedMesh instanceMatrix
  const instMat = new T.ShaderMaterial({
    vertexShader: 'varying vec2 vUv; varying float vX; void main(){ vUv = uv; vX = instanceMatrix[3].x; gl_Position = projectionMatrix * modelViewMatrix * instanceMatrix * vec4(position, 1.0); }',
    fragmentShader: 'uniform mat3 uGrade; uniform vec2 uFront[2]; uniform vec3 uCast[2]; uniform mat4 uPose[2]; varying vec2 vUv; varying float vX; void main(){ gl_FragColor = vec4(uGrade * uCast[0], uFront[1].x + uPose[0][0][0] + vX); }',
    uniforms: {
      uGrade: { value: { isMatrix3: true, elements: [1, 0, 0, 0, 1, 0, 0, 0, 1] } },
      uFront: { value: [{ isVector2: true, x: 1, y: 2 }, { isVector2: true, x: 3, y: 4 }] },
      uCast: { value: [new T.Vector3(1, 2, 3), new T.Vector3(4, 5, 6)] },
      uPose: { value: [new T.Matrix4(), new T.Matrix4()] },
    },
  });
  const inst = new T.InstancedMesh(new T.BoxGeometry(1, 1, 1), instMat, 2);
  inst.setMatrixAt(0, new T.Matrix4().makeTranslation(5, 0, 0));
  const mainScene = new T.Scene();
  mainScene.add(inst);

  const cam = new T.PerspectiveCamera(60, 1, 0.1, 100);
  cam.position.set(0, 0, 5);
  const renderer = new KomyoWebGLRenderer(target, { width: 320, height: 180 });
  const rt = new T.WebGLRenderTarget(320, 180, { type: T.HalfFloatType });

  // Post-FX fullscreen quad scene with inline varying + mat3 + RT texture
  const postMat = new T.ShaderMaterial({
    vertexShader: 'varying vec2 vUv; void main(){ vUv = uv; gl_Position = vec4(position.xy, 0.0, 1.0); }',
    fragmentShader: 'uniform sampler2D tDiffuse; uniform mat3 uGradeMatrix; varying vec2 vUv; void main(){ gl_FragColor = vec4(uGradeMatrix * texture2D(tDiffuse, vUv).rgb, 1.0); }',
    uniforms: {
      tDiffuse: { value: rt.texture },
      uGradeMatrix: { value: { isMatrix3: true, elements: [1, 0, 0, 0, 1, 0, 0, 0, 1] } },
    },
  });
  const quadGeom = new T.BufferGeometry();
  quadGeom.setAttribute('position', new T.BufferAttribute(new Float32Array([-1, -1, 0, 1, -1, 0, 1, 1, 0, -1, 1, 0]), 3));
  quadGeom.setAttribute('uv', new T.BufferAttribute(new Float32Array([0, 0, 1, 0, 1, 1, 0, 1]), 2));
  quadGeom.setIndex([0, 1, 2, 0, 2, 3]);
  const postScene = new T.Scene();
  postScene.add(new T.Mesh(quadGeom, postMat));
  const orthoCam = new T.PerspectiveCamera(60, 1, 0.1, 10);
  orthoCam.isOrthographicCamera = true;

  // Frame 1: mainScene -> RT, then postScene -> screen (must NOT wipe mainScene!)
  renderer.setRenderTarget(rt);
  renderer.render(mainScene, cam);
  assert.equal(uploadCount, 1);
  assert.ok(viewProjCalls.length >= 1);
  const instDesc = rawShaders.get(0);
  assert.ok(instDesc.glsl_vs.includes('#define USE_INSTANCING'));
  assert.ok(instDesc.glsl_vs.includes('out vec2 vUv; out float vX;'));
  assert.equal(instDesc.uniforms.uGrade.type, 'mat3');
  assert.equal(instDesc.uniforms.uFront.type, 'vec2_array');
  assert.equal(instDesc.uniforms.uCast.type, 'vec3_array');
  assert.equal(instDesc.uniforms.uPose.type, 'mat4_array');

  renderer.setRenderTarget(null);
  renderer.render(postScene, orthoCam);
  assert.equal(uploadCount, 1, 'postQuadScene must use blit_post_pass without re-uploading mainScene');
  const blitPass = graphCalls.find(c => c.op === 'blit_post_pass');
  assert.ok(blitPass, 'postQuadScene must dispatch blit_post_pass');
  assert.deepEqual(blitPass.textures.tDiffuse, { kind: 'render_target_color', index: 0 });
  assert.equal(rawShaders.get(blitPass.shader_slot).uniforms.uGradeMatrix.type, 'mat3');

  // Frame 2: dynamic scene.overrideMaterial without re-upload + dynamic scene.add triggers re-import
  const ovMat = new T.MeshBasicMaterial({ color: 0xffff00 });
  mainScene.overrideMaterial = ovMat;
  renderer.setRenderTarget(rt);
  renderer.render(mainScene, cam);
  assert.equal(uploadCount, 1, 'overrideMaterial must not re-upload mainScene');
  const ovPass = graphCalls.filter(c => c.op === 'render_pass').pop();
  assert.equal(typeof ovPass.override_material, 'number');

  mainScene.overrideMaterial = null;
  mainScene.add(new T.Mesh(new T.BoxGeometry(1, 1, 1), new T.MeshBasicMaterial({ color: 0x00ff00 })));
  renderer.render(mainScene, cam);
  assert.equal(uploadCount, 2, 'dynamic scene.add() falls back cleanly when mutateScene lacks geometry_ids');
});

test('KomyoWebGLRenderer incremental mutateScene, RG32F/RGBA32F RTs, bare Mesh quad, RT dispose, viewport isolation and r170 APIs', () => {
  let uploadCount = 0;
  let nextTargetId = 0, nextGeomId = 1, nextMatId = 1, nextInstId = 1;
  const graphCalls = [];
  const rawShaders = new Map();
  const mutations = [];
  const dataTexUpdates = [];
  const target = {
    upload() { uploadCount++; },
    setTransforms() {},
    setVertices() {},
    setEnvironment() {},
    setActiveLayerMask() {},
    setCameraViewProj() {},
    setInstanceState() {},
    setInstanceRangeVisible() {},
    setGeometryDrawRange() {},
    updateTexture(id, w, h, rgba) { dataTexUpdates.push({ kind: 'rgba8', id, w, h, len: rgba.length }); },
    updateDataTexture(id, w, h, fmt, bytes) { dataTexUpdates.push({ kind: fmt, id, w, h, len: bytes.length }); },
    setRawShader(slot, json) { rawShaders.set(slot, JSON.parse(json)); },
    setRawShaderUniforms() {},
    mutateScene(json) {
      const ops = JSON.parse(json);
      mutations.push(ops);
      const geometry_ids = ops.filter(o => o.op === 'add_geometry').map(() => nextGeomId++);
      const material_ids = ops.filter(o => o.op === 'add_material').map(() => nextMatId++);
      const instance_ids = ops.filter(o => o.op === 'add_instance').map(() => nextInstId++);
      return JSON.stringify({ geometry_ids, material_ids, instance_ids });
    },
    renderGraph(json) {
      const cmd = JSON.parse(json);
      graphCalls.push(cmd);
      if (cmd.op === 'create_target') return JSON.stringify({ created_targets: [nextTargetId++] });
      return JSON.stringify({});
    },
  };

  const renderer = new KomyoWebGLRenderer(target, { width: 256, height: 256 });
  assert.equal(renderer.xr.isPresenting, false);
  assert.equal(typeof renderer.state.reset, 'function');
  assert.equal(typeof renderer.extensions.has, 'function');
  assert.equal(typeof renderer.properties.get, 'function');
  assert.equal(renderer.debug.checkShaderErrors, true);
  assert.equal(renderer.getActiveCubeFace(), 0);
  assert.equal(renderer.getActiveMipmapLevel(), 0);
  assert.equal(typeof renderer.renderLists.dispose, 'function');

  // Verify RG32F, RGBA32F, R16F RT formats and dispose() -> destroy_target
  const rtRg32 = new T.WebGLRenderTarget(64, 64, { format: T.RGFormat, type: T.FloatType });
  const rtRgba32 = new T.WebGLRenderTarget(64, 64, { format: T.RGBAFormat, type: T.FloatType });
  const rtR16 = new T.WebGLRenderTarget(64, 64, { format: T.RedFormat, type: T.HalfFloatType });
  renderer.setRenderTarget(rtRg32, 2, 1);
  assert.equal(renderer.getActiveCubeFace(), 2);
  assert.equal(renderer.getActiveMipmapLevel(), 1);
  renderer.setRenderTarget(rtRgba32);
  renderer.setRenderTarget(rtR16);
  const creates = graphCalls.filter(c => c.op === 'create_target').map(c => c.format);
  assert.deepEqual(creates, ['rg32_float', 'rgba32_float', 'r16_float']);
  rtRg32.dispose();
  rtRgba32.dispose();
  rtR16.dispose();
  assert.equal(graphCalls.filter(c => c.op === 'destroy_target').length, 3);

  // Bare THREE.Mesh fullscreen quad (AnimePostPipeline pattern) + output_srgb on screen
  const quadMat = new T.ShaderMaterial({
    toneMapped: false,
    vertexShader: 'varying vec2 vUv; void main(){ vUv = uv; gl_Position = vec4(position.xy, 0.0, 1.0); }',
    fragmentShader: 'varying vec2 vUv; void main(){ gl_FragColor = vec4(vUv, 0.0, 1.0); #include <colorspace_fragment> }',
  });
  const quadMesh = new T.Mesh(new T.PlaneGeometry(2, 2), quadMat);
  const orthoCam = new T.OrthographicCamera(-1, 1, 1, -1, 0, 1);
  renderer.setRenderTarget(null);
  renderer.render(quadMesh, orthoCam);
  const blitScreen = graphCalls.filter(c => c.op === 'blit_post_pass').pop();
  assert.equal(blitScreen.target, null);
  assert.equal(blitScreen.output_srgb, true);

  // Viewport isolation: screen setViewport must NOT leak into subsequent half-res RT
  renderer.setViewport(0, 0, 256, 256);
  const halfRt = new T.WebGLRenderTarget(64, 64);
  renderer.setRenderTarget(halfRt);
  renderer.render(quadMesh, orthoCam);
  const blitHalf = graphCalls.filter(c => c.op === 'blit_post_pass').pop();
  assert.equal(blitHalf.viewport, undefined);
  assert.equal(blitHalf.output_srgb, false);
  renderer.setRenderTarget(null);
  halfRt.dispose();

  // Incremental geo.index.needsUpdate, scene.add, scene.remove, DataTexture.needsUpdate with ZERO extra uploads
  const scene = new T.Scene();
  scene.background = new T.Color(0x204080);
  const dt = new T.DataTexture(new Uint8Array([255, 0, 0, 255]), 1, 1);
  const dynGeo = new T.BoxGeometry(1, 1, 1);
  const baseMesh = new T.Mesh(dynGeo, new T.MeshBasicMaterial({ map: dt }));
  scene.add(baseMesh);
  const cam = new T.PerspectiveCamera(50, 1, 0.1, 50);
  cam.position.set(0, 0, 5);
  renderer.autoClear = false;
  renderer.render(scene, cam);
  assert.equal(uploadCount, 1);
  const bgPass = graphCalls.filter(c => c.op === 'render_pass').pop();
  assert.ok(Array.isArray(bgPass.clear_color), 'scene.background must clear even when autoClear=false');
  assert.equal(bgPass.output_srgb, true);

  dt.image.data.set([0, 255, 0, 255]);
  dt.needsUpdate = true;
  dynGeo.index.needsUpdate = true;
  const extra = new T.Mesh(new T.BoxGeometry(0.5, 0.5, 0.5), new T.MeshBasicMaterial({ color: 0x00ff00 }));
  scene.add(extra);
  renderer.render(scene, cam);
  assert.equal(uploadCount, 1, 'index update + DataTexture + scene.add must NOT re-upload');
  assert.ok(mutations.flat().some(o => o.op === 'update_geometry_indices'));
  assert.ok(mutations.flat().some(o => o.op === 'add_geometry'));
  assert.ok(mutations.flat().some(o => o.op === 'add_instance'));
  assert.equal(dataTexUpdates.length, 1);

  scene.remove(extra);
  renderer.render(scene, cam);
  assert.equal(uploadCount, 1, 'scene.remove must NOT re-upload');
  assert.ok(mutations.flat().some(o => o.op === 'remove_instance'));
});

test('Gacha Mirror Vault: incremental SkinnedMesh+morph swap, InstancedBufferAttribute dirty sync, VRAM release, shader slot reuse, and binary readTargetPixels', () => {
  let uploadCount = 0;
  let nextGeomId = 1;
  let nextMatId = 1;
  let nextInstId = 1;
  let nextSkinId = 0;
  let nextTexId = 10;
  let nextRtId = 0;
  const released = [];
  const rawCalls = [];
  const customAttrCalls = [];
  const morphTargetCalls = [];
  const morphWeightCalls = [];
  const binaryReads = [];
  const viewer = {
    upload(descJson) {
      uploadCount++;
      const d = JSON.parse(descJson);
      nextGeomId = d.geometries.length;
      nextMatId = d.materials.length;
      nextInstId = d.instances.length;
      nextTexId = d.textures.length;
    },
    setTransforms() {},
    setEnvironment() {},
    setActiveLayerMask() {},
    setCameraViewProj() {},
    setInstanceState() {},
    setInstanceRangeVisible() {},
    setRawShader(slot, json) { rawCalls.push({ slot, desc: JSON.parse(json) }); },
    setRawShaderUniforms() {},
    setGeometryCustomAttr(g, s, n, d) { customAttrCalls.push({ g, s, n, len: d.length, div: 0 }); },
    setGeometryCustomAttrEx(g, s, n, d, div) { customAttrCalls.push({ g, s, n, len: d.length, div }); },
    setMorphTargets(g, tc) { morphTargetCalls.push({ g, tc }); },
    setGeometryMorphWeights(g, w) { morphWeightCalls.push({ g, w: Array.from(w) }); },
    setSkinMatrices() {},
    addTexture() { return nextTexId++; },
    addDataTexture() { return nextTexId++; },
    updateTexture() {},
    updateDataTexture() {},
    attachSkinnedMesh() {
      return JSON.stringify({ geometry_id: nextGeomId++, instance_id: nextInstId++, skin_id: nextSkinId++ });
    },
    mutateScene(opsJson) {
      const ops = JSON.parse(opsJson);
      const geometry_ids = [], material_ids = [], instance_ids = [];
      for (const o of ops) {
        if (o.op === 'add_geometry') geometry_ids.push(nextGeomId++);
        if (o.op === 'add_material') material_ids.push(nextMatId++);
        if (o.op === 'add_instance') instance_ids.push(nextInstId++);
      }
      return JSON.stringify({ geometry_ids, material_ids, instance_ids });
    },
    releaseResource(kind, id) { released.push({ kind, id }); },
    readTargetPixels(targetId, att, x, y, w, h, isFloat, dst) {
      binaryReads.push({ targetId, att, x, y, w, h, isF32: isFloat, len: dst.length });
      dst[0] = isFloat ? 0.75 : 222;
      return 0;
    },
    renderGraph(cmdJson) {
      const cmd = JSON.parse(cmdJson);
      if (cmd.op === 'create_target') return JSON.stringify({ created_targets: [nextRtId++] });
      return JSON.stringify({ passes_executed: 1 });
    },
  };

  const renderer = new KomyoWebGLRenderer(viewer, { width: 256, height: 256 });
  const scene = new T.Scene();
  const cam = new T.PerspectiveCamera(50, 1, 0.1, 50);
  cam.position.set(0, 0, 5);

  // 1. Custom refraction ShaderMaterial using KOMYO_SCENE_COLOR_TEXTURE
  const refrMat = new T.ShaderMaterial({
    uniforms: { tOpaque: { value: KOMYO_SCENE_COLOR_TEXTURE } },
    vertexShader: 'varying vec2 vUv; void main(){ vUv = uv; gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0); }',
    fragmentShader: 'uniform sampler2D tOpaque; varying vec2 vUv; void main(){ gl_FragColor = texture2D(tOpaque, vUv); }',
  });
  scene.add(new T.Mesh(new T.BoxGeometry(1, 1, 1), refrMat));
  renderer.render(scene, cam);
  assert.equal(uploadCount, 1);
  assert.equal(rawCalls[0].desc.textures.tOpaque.kind, 'scene_color');

  // 2. Dynamically add a SkinnedMesh with morph targets + glamour ShaderMaterial via reconcileScene (0 re-upload)
  const makeIdol = (tint) => {
    const geo = new T.BoxGeometry(0.5, 1, 0.5);
    const vCnt = geo.attributes.position.count;
    const sIdx = new Uint16Array(vCnt * 4);
    const sWgt = new Float32Array(vCnt * 4);
    for (let i = 0; i < vCnt; i++) sWgt[i * 4] = 1;
    geo.setAttribute('skinIndex', new T.Uint16BufferAttribute(sIdx, 4));
    geo.setAttribute('skinWeight', new T.Float32BufferAttribute(sWgt, 4));
    const delta = new Float32Array(vCnt * 3);
    delta[1] = 0.25;
    geo.morphAttributes.position = [new T.BufferAttribute(delta, 3)];
    const bone = new T.Bone();
    const skel = new T.Skeleton([bone]);
    const tex = new T.DataTexture(new Uint8Array([255, 128, 200, 255]), 1, 1);
    const mat = new T.ShaderMaterial({
      uniforms: { uIdolPrismFoil: { value: tint }, uMap: { value: tex } },
      vertexShader: 'void main(){ gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0); }',
      fragmentShader: 'uniform float uIdolPrismFoil; uniform sampler2D uMap; void main(){ gl_FragColor = vec4(uIdolPrismFoil, 0.5, 0.8, 1.0); }',
    });
    const sm = new T.SkinnedMesh(geo, mat);
    sm.add(bone);
    sm.bind(skel);
    sm.morphTargetInfluences = [0.6];
    return { sm, geo, mat, tex };
  };

  const idolA = makeIdol(0.2);
  scene.add(idolA.sm);
  renderer.render(scene, cam);
  assert.equal(uploadCount, 1, 'adding SkinnedMesh+morph must NOT re-upload full scene');
  assert.equal(morphTargetCalls.length, 1);
  assert.ok(morphWeightCalls.some(c => Math.abs(c.w[0] - 0.6) < 1e-5));
  const idolASlot = rawCalls[rawCalls.length - 1].slot;

  // Swap idolA -> idolB with disposal -> VRAM released AND identical shader slot reused!
  scene.remove(idolA.sm);
  idolA.geo.dispose();
  idolA.tex.dispose();
  idolA.mat.dispose();
  assert.ok(released.some(r => r.kind === 0), 'disposed SkinnedMesh geometry must call releaseResource(0)');
  assert.ok(released.some(r => r.kind === 1), 'disposed texture must call releaseResource(1)');

  const idolB = makeIdol(0.9);
  scene.add(idolB.sm);
  renderer.render(scene, cam);
  assert.equal(uploadCount, 1, 'swapping SkinnedMesh must NOT re-upload full scene');
  const idolBSlot = rawCalls[rawCalls.length - 1].slot;
  assert.equal(idolBSlot, idolASlot, 'identical glamour GLSL must recycle disposed raw shader slot for zero-compile reuse');

  // 3. Dynamically add dormant InstancedMesh (count=0, cap=180) + burst count=180 + live InstancedBufferAttribute dirty sync
  const shardGeo = new T.BoxGeometry(0.1, 0.1, 0.1);
  const metaArr = new Float32Array(180 * 4);
  const shardMeta = new T.InstancedBufferAttribute(metaArr, 4);
  shardGeo.setAttribute('aShardMeta', shardMeta);
  const shardMat = new T.ShaderMaterial({
    vertexShader: 'attribute vec4 aShardMeta; varying vec4 vM; void main(){ vM = aShardMeta; gl_Position = projectionMatrix * modelViewMatrix * instanceMatrix * vec4(position, 1.0); }',
    fragmentShader: 'varying vec4 vM; void main(){ gl_FragColor = vM; }',
  });
  const shards = new T.InstancedMesh(shardGeo, shardMat, 180);
  shards.count = 0;
  scene.add(shards);
  renderer.render(scene, cam);
  assert.equal(uploadCount, 1, 'adding dormant InstancedMesh must NOT re-upload');
  const beforeDirty = customAttrCalls.length;
  shards.count = 180;
  metaArr[0] = 1.0;
  shardMeta.needsUpdate = true;
  renderer.render(scene, cam);
  assert.equal(customAttrCalls.length, beforeDirty + 1, 'dirty InstancedBufferAttribute must re-upload in sync()');
  assert.equal(customAttrCalls[customAttrCalls.length - 1].div, 1);

  // 4. Zero-copy binary readRenderTargetPixels (Uint8Array + Float32Array)
  const rt = new T.WebGLRenderTarget(420, 236);
  const u8 = new Uint8Array(420 * 236 * 4);
  const f32 = new Float32Array(64 * 64 * 4);
  renderer.readRenderTargetPixels(rt, 0, 0, 420, 236, u8);
  renderer.readRenderTargetPixels(rt, 0, 0, 64, 64, f32);
  assert.equal(binaryReads.length, 2);
  assert.equal(binaryReads[0].isF32, false);
  assert.equal(u8[0], 222);
  assert.equal(binaryReads[1].isF32, true);
  assert.equal(f32[0], 0.75);
});

test('InstancedBufferGeometry: dynamic instanceCount grow, meshPerAttribute=24, and 5-attr InstancedInterleavedBuffer packing', () => {
  let uploadCount = 0;
  let nextGeomId = 1, nextMatId = 1, nextInstId = 1;
  const rawCalls = [];
  const customAttrCalls = [];
  const rangeVisCalls = [];
  const mutations = [];
  const viewer = {
    upload(descJson) {
      uploadCount++;
      const d = JSON.parse(descJson);
      nextGeomId = d.geometries.length;
      nextMatId = d.materials.length;
      nextInstId = d.instances.length;
    },
    setTransforms() {},
    setEnvironment() {},
    setActiveLayerMask() {},
    setCameraViewProj() {},
    setInstanceState() {},
    setInstanceRangeVisible(start, active, total) { rangeVisCalls.push({ start, active, total }); },
    setRawShader(slot, json) { rawCalls.push({ slot, desc: JSON.parse(json) }); },
    setRawShaderUniforms() {},
    setGeometryCustomAttr(g, s, n, d) { customAttrCalls.push({ g, s, n, data: new Float32Array(d), div: 0 }); },
    setGeometryCustomAttrEx(g, s, n, d, div) { customAttrCalls.push({ g, s, n, data: new Float32Array(d), div }); },
    mutateScene(opsJson) {
      const ops = JSON.parse(opsJson);
      mutations.push(ops);
      const geometry_ids = [], material_ids = [], instance_ids = [];
      for (const o of ops) {
        if (o.op === 'add_geometry') geometry_ids.push(nextGeomId++);
        if (o.op === 'add_material') material_ids.push(nextMatId++);
        if (o.op === 'add_instance') instance_ids.push(nextInstId++);
      }
      return JSON.stringify({ geometry_ids, material_ids, instance_ids });
    },
    renderGraph() { return JSON.stringify({ passes_executed: 1 }); },
  };

  const renderer = new KomyoWebGLRenderer(viewer, { width: 256, height: 256 });
  const scene = new T.Scene();
  const cam = new T.PerspectiveCamera(50, 1, 0.1, 50);
  cam.position.set(0, 0, 5);

  // 1. LandingScars pattern: 0 instanced attrs, starts instanceCount=0, grows past initial 16 -> 24
  const scarGeo = new T.InstancedBufferGeometry();
  const plane = new T.PlaneGeometry(1, 1);
  scarGeo.setIndex(plane.index);
  scarGeo.setAttribute('position', plane.attributes.position);
  scarGeo.instanceCount = 0;
  const scarMat = new T.ShaderMaterial({
    vertexShader: 'void main(){ gl_Position = projectionMatrix * modelViewMatrix * vec4(position + vec3(float(gl_InstanceID), 0.0, 0.0), 1.0); }',
    fragmentShader: 'void main(){ gl_FragColor = vec4(1.0, 0.2, 0.4, 1.0); }',
  });
  scene.add(new T.Mesh(scarGeo, scarMat));

  // 2. LandingDust pattern: meshPerAttribute = 24
  const dustGeo = new T.InstancedBufferGeometry();
  dustGeo.setIndex(plane.index);
  dustGeo.setAttribute('position', plane.attributes.position);
  dustGeo.setAttribute('origin', new T.InstancedBufferAttribute(new Float32Array(6 * 4), 4, false, 24));
  dustGeo.setAttribute('born', new T.InstancedBufferAttribute(new Float32Array(6), 1, false, 24));
  dustGeo.setAttribute('flight', new T.InstancedBufferAttribute(new Float32Array(144 * 4), 4, false, 1));
  dustGeo.instanceCount = 0;
  const dustMat = new T.ShaderMaterial({
    vertexShader: 'attribute vec4 origin; attribute float born; attribute vec4 flight; void main(){ gl_Position = projectionMatrix * modelViewMatrix * vec4(position + origin.xyz + flight.xyz * born, 1.0); }',
    fragmentShader: 'void main(){ gl_FragColor = vec4(0.9, 0.8, 0.7, 1.0); }',
  });
  scene.add(new T.Mesh(dustGeo, dustMat));

  // 3. AnimeSlashRibbonPool SparkBatch pattern: InstancedInterleavedBuffer with 5 attributes (14 floats -> packed into 4 vec4 slots!)
  const sparkGeo = new T.InstancedBufferGeometry();
  sparkGeo.setIndex(plane.index);
  sparkGeo.setAttribute('position', plane.attributes.position);
  const stride = 14;
  const sparkArr = new Float32Array(4 * stride);
  // Instance 0: aOrigin=(1,2,3), aVector=(4,5,6), aLife=(7,8), aBrush=(9,10,11), aTint=(12,13,14)
  for (let i = 0; i < 14; i++) sparkArr[i] = i + 1;
  const iBuf = new T.InstancedInterleavedBuffer(sparkArr, stride, 1);
  sparkGeo.setAttribute('aOrigin', new T.InterleavedBufferAttribute(iBuf, 3, 0));
  sparkGeo.setAttribute('aVector', new T.InterleavedBufferAttribute(iBuf, 3, 3));
  sparkGeo.setAttribute('aLife', new T.InterleavedBufferAttribute(iBuf, 2, 6));
  sparkGeo.setAttribute('aBrush', new T.InterleavedBufferAttribute(iBuf, 3, 8));
  sparkGeo.setAttribute('aTint', new T.InterleavedBufferAttribute(iBuf, 3, 11));
  sparkGeo.instanceCount = 2;
  const sparkMat = new T.ShaderMaterial({
    vertexShader: [
      'attribute vec3 aOrigin; attribute vec3 aVector; attribute vec2 aLife; attribute vec3 aBrush; attribute vec3 aTint;',
      'varying vec3 vC;',
      'void main(){ vC = aTint + aBrush + vec3(aLife, 0.0); gl_Position = projectionMatrix * modelViewMatrix * vec4(position + aOrigin + aVector, 1.0); }',
    ].join('\n'),
    fragmentShader: 'varying vec3 vC; void main(){ gl_FragColor = vec4(vC, 1.0); }',
  });
  scene.add(new T.Mesh(sparkGeo, sparkMat));

  renderer.render(scene, cam);
  assert.equal(uploadCount, 1);

  // Verify meshPerAttribute=24 divisor reached setGeometryCustomAttrEx
  assert.ok(customAttrCalls.some(c => c.n === 'origin@24' && c.div === 24));
  assert.ok(customAttrCalls.some(c => c.n === 'born@24' && c.div === 24));
  assert.ok(customAttrCalls.some(c => c.n === 'flight@1' && c.div === 1));

  // Verify 5-attr InstancedInterleavedBuffer packed across 4 vec4 slots with split aLife unpacked as vec2(a_custom0.w, a_custom1.w)
  const sparkShader = rawCalls[rawCalls.length - 1].desc;
  assert.ok(sparkShader.glsl_vs.includes('#pragma komyo_custom_attrs'));
  assert.ok(sparkShader.glsl_vs.includes('aLife = vec2(a_custom0.w, a_custom1.w);'), sparkShader.glsl_vs);
  assert.ok(!sparkShader.glsl_vs.includes('#define USE_INSTANCING'), 'InstancedBufferGeometry mesh must NOT define USE_INSTANCING');
  const sparkSlots = customAttrCalls.slice(-4);
  assert.equal(sparkSlots.length, 4);
  assert.deepEqual(Array.from(sparkSlots[0].data.slice(0, 4)), [1, 2, 3, 7]);
  assert.deepEqual(Array.from(sparkSlots[1].data.slice(0, 4)), [4, 5, 6, 8]);
  assert.deepEqual(Array.from(sparkSlots[2].data.slice(0, 3)), [9, 10, 11]);
  assert.deepEqual(Array.from(sparkSlots[3].data.slice(0, 3)), [12, 13, 14]);

  // Live mutate instanceCount (0 -> 6 -> 24 grow) and dirty InstancedInterleavedBuffer.needsUpdate
  scarGeo.instanceCount = 6;
  dustGeo.instanceCount = 72;
  sparkArr[6] = 99;
  iBuf.needsUpdate = true;
  const beforeDirty = customAttrCalls.length;
  renderer.render(scene, cam);
  assert.equal(uploadCount, 1, 'instanceCount + interleaved dirty sync must NOT re-upload scene');
  assert.ok(rangeVisCalls.some(r => r.active === 6 && r.total === 16));
  assert.ok(rangeVisCalls.some(r => r.active === 72 && r.total === 144));
  assert.ok(customAttrCalls.length > beforeDirty, 'dirty InstancedInterleavedBuffer must re-pack and re-upload');
  assert.equal(customAttrCalls.find((c, i) => i >= beforeDirty && c.s === 0).data[3], 99);

  // Grow scarGeo past initial pool capacity (16 -> 24) via mutateScene without re-uploading scene
  scarGeo.instanceCount = 24;
  renderer.render(scene, cam);
  assert.equal(uploadCount, 1, 'growing InstancedBufferGeometry pool must NOT re-upload scene');
  assert.ok(mutations.flat().some(o => o.op === 'add_instance'));
});

test('PMREMGenerator, CubeCamera, WebGLCubeRenderTarget, readRenderTargetPixelsAsync, MToon onBeforeCompile, and KTX2 fallback', async () => {
  let uploadCount = 0;
  let nextRtId = 10;
  let nextTexId = 100;
  const createdTargets = [];
  const destroyedTargets = [];
  const blitPasses = [];
  const envCalls = [];
  const dataTexCalls = [];
  const ktx2Calls = [];
  const rawCalls = [];
  const viewer = {
    upload() { uploadCount++; },
    setTransforms() {},
    setEnvironment(json) { envCalls.push(JSON.parse(json)); },
    setActiveLayerMask() {},
    setCameraViewProj() {},
    setInstanceState() {},
    setRawShader(slot, json) { rawCalls.push({ slot, desc: JSON.parse(json) }); },
    setRawShaderUniforms() {},
    addTexture() { return nextTexId++; },
    addDataTexture(w, h, fmt, bytes) { dataTexCalls.push({ w, h, fmt, len: bytes.length }); return nextTexId++; },
    updateDataTexture(id, w, h, fmt, bytes) { dataTexCalls.push({ id, w, h, fmt, len: bytes.length }); },
    uploadKtx2(bytes) { ktx2Calls.push(bytes.length); return nextTexId++; },
    readTargetPixels(targetId, att, x, y, w, h, isFloat, dst) {
      dst[0] = isFloat ? 0.5 : 180;
      return 0;
    },
    renderGraph(cmdJson) {
      const cmd = JSON.parse(cmdJson);
      if (cmd.op === 'create_target') {
        const id = nextRtId++;
        createdTargets.push({ id, ...cmd });
        return JSON.stringify({ created_targets: [id] });
      }
      if (cmd.op === 'destroy_target') {
        destroyedTargets.push(cmd.id);
        return JSON.stringify({ passes_executed: 0 });
      }
      if (cmd.op === 'blit_post_pass') blitPasses.push(cmd);
      return JSON.stringify({ passes_executed: 1 });
    },
  };

  const renderer = new KomyoWebGLRenderer(viewer, { width: 256, height: 256 });
  assert.equal(renderer.coordinateSystem, T.WebGLCoordinateSystem);

  // 1. Unmodified THREE.PMREMGenerator.fromEquirectangular(HalfFloatType HDR DataTexture)
  const pmrem = new T.PMREMGenerator(renderer);
  pmrem.compileEquirectangularShader();
  const hdrData = new Uint16Array(64 * 32 * 4);
  for (let i = 0; i < hdrData.length; i += 4) {
    hdrData[i] = T.DataUtils.toHalfFloat(2.5);
    hdrData[i + 1] = T.DataUtils.toHalfFloat(1.2);
    hdrData[i + 2] = T.DataUtils.toHalfFloat(0.6);
    hdrData[i + 3] = T.DataUtils.toHalfFloat(1.0);
  }
  const hdrTex = new T.DataTexture(hdrData, 64, 32, T.RGBAFormat, T.HalfFloatType);
  hdrTex.mapping = T.EquirectangularReflectionMapping;
  hdrTex.needsUpdate = true;
  const pmremRt = pmrem.fromEquirectangular(hdrTex);
  hdrTex.dispose();
  assert.equal(pmremRt.texture.mapping, T.CubeUVReflectionMapping);
  assert.ok(blitPasses.length >= 3, 'PMREMGenerator must execute EquirectangularToCubeUV + SphericalGaussianBlur blit passes');
  assert.ok(blitPasses.some(p => Array.isArray(p.viewport) && Array.isArray(p.scissor)), 'PMREMGenerator passes must forward rt.viewport + rt.scissor');
  assert.equal(uploadCount, 0, 'PMREMGenerator must NEVER trigger scene upload');

  // 2. Unmodified THREE.CubeCamera + WebGLCubeRenderTarget (6 faces created + disposed cleanly)
  const scene = new T.Scene();
  scene.environment = pmremRt.texture;
  scene.add(new T.Mesh(new T.BoxGeometry(1, 1, 1), new T.MeshStandardMaterial({ color: 0xff4488 })));
  const cubeRt = new T.WebGLCubeRenderTarget(32, { type: T.HalfFloatType });
  const cubeCam = new T.CubeCamera(0.1, 100, cubeRt);
  const beforeTargets = createdTargets.length;
  cubeCam.update(renderer, scene);
  assert.equal(createdTargets.length - beforeTargets, 6, 'CubeCamera.update must allocate 6 cube face targets');
  assert.equal(uploadCount, 1, 'CubeCamera 6 faces must upload scene once');
  assert.ok(envCalls.some(e => e.hdr_env_texture !== undefined && e.pmrem_bake === true), 'scene.environment PMREM texture must feed native hdr_env_texture + pmrem_bake');
  assert.ok(dataTexCalls.some(d => d.fmt === 'rgba16f'), 'HDR HalfFloat PMREM source must upload as linear rgba16f');

  const asyncBuf = new Uint8Array(4 * 4 * 4);
  const ret = await renderer.readRenderTargetPixelsAsync(cubeRt, 0, 0, 4, 4, asyncBuf, 2);
  assert.equal(ret, asyncBuf);
  assert.equal(asyncBuf[0], 180);

  cubeRt.dispose();
  assert.equal(destroyedTargets.length, 6, 'disposing WebGLCubeRenderTarget must destroy all 6 face targets');
  pmremRt.dispose();
  pmrem.dispose();

  // 3. ShaderMaterial with onBeforeCompile (MToonMaterial pattern) + RGBA CompressedTexture fallback
  const mtoonLike = new T.ShaderMaterial({
    lights: true,
    uniforms: { map: { value: new T.CompressedTexture([{ data: new Uint8Array(16), width: 2, height: 2 }], 2, 2, T.RGBAFormat) } },
    vertexShader: '#include <common>\n#include <beginnormal_vertex>\n#include <defaultnormal_vertex>\n#include <begin_vertex>\n#include <project_vertex>',
    fragmentShader: '#include <common>\n#include <lights_pars_begin>\nuniform sampler2D map; void main(){ gl_FragColor = vec4(directionalLights[0].color + texture2D(map, vec2(0.5)).rgb, 1.0); }',
  });
  mtoonLike.onBeforeCompile = (sh) => {
    sh.fragmentShader = '#define CUSTOM_MTOON_TAG 1\n' + sh.fragmentShader;
  };
  const s2 = new T.Scene();
  s2.add(new T.Mesh(new T.BoxGeometry(1, 1, 1), mtoonLike));
  const cam = new T.PerspectiveCamera(50, 1, 0.1, 50);
  cam.position.set(0, 0, 5);
  renderer.render(s2, cam);
  const lastRaw = rawCalls[rawCalls.length - 1].desc;
  assert.ok(lastRaw.glsl_fs.includes('#define CUSTOM_MTOON_TAG 1'), 'ShaderMaterial.onBeforeCompile must execute');
  assert.ok(lastRaw.glsl_fs.includes('komyo_init_three_lights();'), '#include <lights_pars_begin> must wire Komyo lights');
  assert.ok(lastRaw.textures.map?.kind === 'scene2_d', 'CompressedTexture RGBAFormat fallback must bind cleanly');
});

test('KomyoWebGLRenderer info.reset/autoReset, castShadow/receiveShadow/CSM sun, GGX+normalMap, multi-light, Toon gradientMap & Lambert', () => {
  const envCalls = [];
  const rawCalls = [];
  const instStates = [];
  let statsDraws = 4;
  let statsTris = 120;
  const viewer = {
    upload() {},
    setTransforms() {},
    setEnvironment(j) { envCalls.push(JSON.parse(j)); },
    setInstanceState(idx, j) { instStates.push({ idx, state: JSON.parse(j) }); },
    setRawShader(slot, j) { rawCalls.push({ slot, desc: JSON.parse(j) }); },
    setRawShaderUniforms() {},
    addTexture() { return 1; },
    addDataTexture() { return 2; },
    mutateScene(j) {
      const ops = JSON.parse(j);
      return JSON.stringify({
        material_ids: ops.filter(o => o.op === 'add_material').map((_, i) => 10 + i),
      });
    },
    renderGraph() { return JSON.stringify({ passes_executed: 1 }); },
    stats() { return JSON.stringify({ draws: statsDraws, triangles: statsTris }); },
  };
  const renderer = new KomyoWebGLRenderer(viewer, { width: 256, height: 256 });
  assert.equal(renderer.info.autoReset, true);
  assert.equal(typeof renderer.info.reset, 'function');
  assert.equal(typeof renderer.properties.has, 'function');
  assert.ok(renderer.capabilities.maxTextureSize >= 4096);
  assert.equal(renderer.shadowMap.enabled, false);

  const scene = new T.Scene();
  const sun = new T.DirectionalLight(0xfff4e0, 2.2);
  sun.position.set(3, 5, 4);
  sun.castShadow = true;
  sun.shadow.mapSize.set(512, 512);
  sun.shadow.bias = -0.0005;
  sun.shadow.normalBias = 0.02;
  const fill = new T.DirectionalLight(0x88bbff, 0.7);
  fill.position.set(-4, 2, -2);
  const amb = new T.AmbientLight(0x202030, 0.5);
  const hemi = new T.HemisphereLight(0x9ec4ec, 0x241e38, 0.65);
  const pt = new T.PointLight(0xff2d7b, 3.0, 12, 1.8);
  pt.position.set(1, 2, 3);
  const spot = new T.SpotLight(0x44ffcc, 2.5, 18, Math.PI / 5, 0.3, 2.0);
  spot.position.set(-2, 4, 2);
  scene.add(sun, fill, amb, hemi, pt, spot);

  const normTex = new T.DataTexture(new Uint8Array([128, 128, 255, 255]), 1, 1, T.RGBAFormat);
  normTex.needsUpdate = true;
  const obcMat = new T.MeshStandardMaterial({ color: 0xffffff, normalMap: normTex, roughness: 0.4, metalness: 0.2 });
  obcMat.onBeforeCompile = (sh) => {
    sh.fragmentShader = sh.fragmentShader.replace('#include <dithering_fragment>', '/* obc */ #include <dithering_fragment>');
  };
  const receiver = new T.Mesh(new T.PlaneGeometry(4, 4), obcMat);
  receiver.castShadow = false;
  receiver.receiveShadow = true;

  const caster = new T.Mesh(new T.BoxGeometry(1, 1, 1), new T.MeshLambertMaterial({ color: 0xff3b9a }));
  caster.castShadow = true;
  caster.receiveShadow = false;

  const grad = new T.DataTexture(new Uint8Array([60, 160, 255]), 3, 1, T.RedFormat);
  grad.minFilter = T.NearestFilter;
  grad.magFilter = T.NearestFilter;
  grad.needsUpdate = true;
  const toonMesh = new T.Mesh(new T.BoxGeometry(1, 1, 1), new T.MeshToonMaterial({ color: 0x88ccff, gradientMap: grad }));
  toonMesh.castShadow = false;
  toonMesh.receiveShadow = true;
  scene.add(receiver, caster, toonMesh);

  const cam = new T.PerspectiveCamera(50, 1, 0.1, 50);
  cam.position.set(0, 1, 5);
  renderer.shadowMap.enabled = true;
  renderer.info.autoReset = false;
  renderer.info.reset();
  renderer.render(scene, cam);
  renderer.render(scene, cam);
  assert.equal(renderer.info.render.calls, 8, 'autoReset=false must accumulate draw calls across passes');
  assert.equal(renderer.info.render.triangles, 240);
  renderer.info.reset();
  assert.equal(renderer.info.render.calls, 0);
  renderer.info.autoReset = true;

  const lastEnv = envCalls[envCalls.length - 1];
  assert.ok(Array.isArray(lastEnv.sun_direction), 'DirectionalLight must populate env.sun_direction');
  assert.equal(lastEnv.shadow_map_size, 512, 'sun.shadow.mapSize must populate env.shadow_map_size');
  assert.ok(Array.isArray(lastEnv.shadow_bounds) && lastEnv.shadow_bounds.length === 6, 'sun.shadow.camera must populate env.shadow_bounds');
  assert.ok(instStates.some(s => s.idx === 0 && s.state.cast_shadow === false), 'non-caster mesh must set cast_shadow=false');
  assert.ok(!instStates.some(s => s.idx === 1 && s.state.cast_shadow === false), 'caster mesh must keep cast_shadow=true');

  const obcRaw = rawCalls.find(r => r.desc.glsl_fs.includes('komyo_D_GGX'));
  assert.ok(obcRaw, 'onBeforeCompile MeshStandardMaterial must emit physical GGX + DFG shader');
  assert.ok(obcRaw.desc.glsl_fs.includes('USE_NORMALMAP_TANGENTSPACE') && obcRaw.desc.glsl_fs.includes('_k_mapN'), 'normal_fragment_maps must perturb normal');
  assert.ok(obcRaw.desc.uniforms.u_komyo_lights?.value?.length === 33, 'multi-light pack must be bound');
  assert.equal(obcRaw.desc.uniforms.u_komyo_lights.value[0][0], 2, '2 directional lights packed');
  assert.equal(obcRaw.desc.uniforms.u_komyo_lights.value[0][1], 1, '1 hemisphere light packed');
  assert.equal(obcRaw.desc.uniforms.u_komyo_lights.value[0][2], 1, '1 point light packed');
  assert.equal(obcRaw.desc.uniforms.u_komyo_lights.value[0][3], 1, '1 spot light packed');
  assert.equal(obcRaw.desc.uniforms.u_komyo_shadow_cfg.value[2], 1, 'receiver mesh receiveShadow=1');

  const toonRaw = rawCalls.find(r => r.desc.glsl_fs.includes('getGradientIrradiance'));
  assert.ok(toonRaw && toonRaw.desc.textures.gradientMap, 'MeshToonMaterial must bind gradientMap and cel shader');
  const lambertRaw = rawCalls.find(r => r.desc.glsl_fs.includes('Three.js MeshLambertMaterial'));
  assert.ok(lambertRaw && lambertRaw.desc.uniforms.u_komyo_shadow_cfg.value[2] === 0, 'MeshLambertMaterial must compile with receiveShadow=0');
});

test('highp sampler precision, overrideMaterial+reconcileScene ID alignment, Basic OBC, compile(targetScene), clear coalescing, and steady env', () => {
  let nextMatId = 0;
  let nextGeomId = 0;
  let nextInstId = 0;
  let nextRtId = 1;
  const rgPasses = [];
  const rawCalls = [];
  const envCalls = [];
  const instStates = [];
  const addedMaterials = [];
  const viewer = {
    upload(descJson) {
      const d = JSON.parse(descJson);
      nextMatId = d.materials.length;
      nextGeomId = d.geometries.length;
      nextInstId = d.instances.length;
    },
    setTransforms() {},
    setEnvironment(j) { envCalls.push(JSON.parse(j)); },
    setInstanceState(idx, j) { instStates.push({ idx, state: JSON.parse(j) }); },
    setRawShader(slot, j) { rawCalls.push({ slot, desc: JSON.parse(j) }); },
    setRawShaderUniforms() {},
    addTexture() { return 1; },
    mutateScene(j) {
      const ops = JSON.parse(j);
      const matIds = [];
      const geomIds = [];
      const instIds = [];
      for (const op of ops) {
        if (op.op === 'add_material') {
          addedMaterials.push({ id: nextMatId, rec: op.material });
          matIds.push(nextMatId++);
        } else if (op.op === 'add_geometry') {
          geomIds.push(nextGeomId++);
        } else if (op.op === 'add_instance') {
          instIds.push(nextInstId++);
        }
      }
      return JSON.stringify({ material_ids: matIds, geometry_ids: geomIds, instance_ids: instIds });
    },
    renderGraph(j) {
      const cmd = JSON.parse(j);
      rgPasses.push(cmd);
      if (cmd.op === 'create_target') return JSON.stringify({ created_targets: [nextRtId++] });
      return JSON.stringify({ passes_executed: 1 });
    },
    stats() { return JSON.stringify({ draws: 1, triangles: 12 }); },
  };
  const renderer = new KomyoWebGLRenderer(viewer, { width: 320, height: 240 });
  const scene = new T.Scene();
  scene.background = new T.Color(0x102030);
  const cam = new T.PerspectiveCamera(50, 320 / 240, 0.1, 100);
  cam.position.set(0, 0, 5);

  const m1 = new T.Mesh(new T.BoxGeometry(1, 1, 1), new T.MeshStandardMaterial({ color: 0x3366ff }));
  scene.add(m1);

  // 1. Mount scene and render with an overrideMaterial (registers a standalone material via addStandaloneMaterial).
  const rt = new T.WebGLRenderTarget(160, 120);
  renderer.autoClear = false;
  renderer.setRenderTarget(rt);
  renderer.clear(true, true, false);
  scene.overrideMaterial = new T.MeshBasicMaterial({ color: 0xffffff });
  renderer.render(scene, cam);
  // Coalesced clear: exactly 1 render_pass on rt (not 2!), carrying clear_color + clear_depth + override_material.
  const rtPasses = rgPasses.filter(p => p.op === 'render_pass' && p.target === 1);
  assert.equal(rtPasses.length, 1, 'clear() + render() on offscreen RT must coalesce into 1 render_pass');
  assert.ok(Array.isArray(rtPasses[0].clear_color) && rtPasses[0].clear_depth === 1.0, 'coalesced pass must preserve clear flags');
  assert.equal(rtPasses[0].override_material, 1, 'override material gets slot 1');

  // 2. Add a normal-less MeshBasicMaterial onBeforeCompile mesh dynamically after overrideMaterial.
  scene.overrideMaterial = null;
  const noNormGeo = new T.BufferGeometry();
  noNormGeo.setAttribute('position', new T.BufferAttribute(new Float32Array([0, 0, 0, 1, 0, 0, 0, 1, 0]), 3));
  const basicObc = new T.MeshBasicMaterial({ color: 0xffaa00 });
  basicObc.onBeforeCompile = (sh) => {
    sh.fragmentShader = sh.fragmentShader.replace('#include <dithering_fragment>', '/* basic_obc */ #include <dithering_fragment>');
  };
  const m2 = new T.Mesh(noNormGeo, basicObc);
  scene.add(m2);
  // Subtree compile(m2, cam, scene) must reconcile targetScene without clobbering _mountedScene.
  renderer.compile(m2, cam, scene);
  assert.equal(renderer._mountedScene, scene, 'compile(subtree, cam, targetScene) must preserve mounted scene');
  const addedBasic = addedMaterials.find(x => x.rec.raw_shader !== undefined);
  assert.equal(addedBasic.id, 2, 'reconcileScene after overrideMaterial must assign material ID 2 (zero off-by-1 shift)');
  const basicRaw = rawCalls.find(r => r.desc.glsl_fs.includes('basic_obc'));
  assert.ok(basicRaw, 'MeshBasicMaterial.onBeforeCompile must emit unlit raw shader');
  assert.ok(basicRaw.desc.glsl_fs.includes('precision highp sampler2D;'), 'translated shaders must emit precision highp sampler2D');
  assert.ok(basicRaw.desc.glsl_vs.includes('precision highp sampler2D;'), 'vertex shaders must emit precision highp sampler2D');
  assert.ok(basicRaw.desc.glsl_fs.includes('Three.js MeshBasicMaterial'), 'MeshBasicMaterial OBC must use unlit basic template');

  // 3. Toggling scene.background between Color and null with renderGraph must not spam viewer.setEnvironment.
  const envBefore = envCalls.length;
  scene.background = null;
  renderer.render(scene, cam);
  scene.background = new T.Color(0x050508);
  renderer.render(scene, cam);
  assert.equal(envCalls.length, envBefore, 'scene.background toggles under renderGraph must not trigger setEnvironment churn');

  // 4. Live layers.mask change must propagate via setInstanceState, and standalone clear + setRenderTarget must flush.
  m1.layers.enable(2);
  renderer.clear(true, false, false);
  renderer.setRenderTarget(null);
  const flushedClear = rgPasses.find(p => p.op === 'render_pass' && p.target === 1 && p.layer_mask === 0 && Array.isArray(p.clear_color));
  assert.ok(flushedClear, 'clear() followed by setRenderTarget(null) must flush pending clear on the RT');
  renderer.render(scene, cam);
  assert.ok(instStates.some(s => s.idx === 0 && s.state.layer_mask === (m1.layers.mask >>> 0)), 'live layers.mask mutation must sync');
});

test('native linear RGBA8 textures, >4 instanced attr packing + ShaderMaterial instanceColor, and same-tick follow-up fast path', async () => {
  const rawCalls = [];
  const dataTexCalls = [];
  const addTexCalls = [];
  const setTransformCalls = [];
  let nextTexId = 1;
  let nextRtId = 1;
  const viewer = {
    upload(json, _v, _i, _r, _m) { this._scene = JSON.parse(json); },
    setTransforms(arr) { setTransformCalls.push(arr.length); },
    setEnvironment() {},
    setInstanceState() {},
    setMaterialState() {},
    setRawShader(slot, j) { rawCalls.push({ slot, desc: JSON.parse(j) }); },
    setRawShaderUniforms() {},
    addDataTexture(w, h, fmt, bytes, sj) {
      const id = nextTexId++;
      dataTexCalls.push({ id, w, h, fmt, byteLen: bytes.byteLength, sampler: sj ? JSON.parse(sj) : null });
      return id;
    },
    updateDataTexture() {},
    addTexture(w, h, rgba, sj) {
      const id = nextTexId++;
      addTexCalls.push({ id, w, h, byteLen: rgba.byteLength, sampler: sj ? JSON.parse(sj) : null });
      return id;
    },
    updateTexture() {},
    renderGraph(j) {
      const cmd = JSON.parse(j);
      if (cmd.op === 'create_target') return JSON.stringify({ created_targets: [nextRtId++] });
      return JSON.stringify({ passes_executed: 1 });
    },
    stats() { return JSON.stringify({ draws: 1, triangles: 12 }); },
  };
  const renderer = new KomyoWebGLRenderer(viewer, { width: 320, height: 240 });
  const scene = new T.Scene();
  const cam = new T.PerspectiveCamera(50, 320 / 240, 0.1, 100);
  cam.position.set(0, 0, 5);

  // 1. >1024x1024 NoColorSpace texture emits linear:true RGBA8 (never RGBA16F downscale/repack).
  const bigLinTex = new T.DataTexture(new Uint8Array(4 * 4 * 4).fill(180), 4, 4);
  bigLinTex.colorSpace = T.NoColorSpace;
  bigLinTex.image = { width: 1536, height: 1536, data: new Uint8Array(1536 * 1536 * 4) };
  const shBig = new T.ShaderMaterial({
    uniforms: { uAtlas: { value: bigLinTex } },
    vertexShader: 'void main() { gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0); }',
    fragmentShader: 'uniform sampler2D uAtlas; void main() { gl_FragColor = texture2D(uAtlas, vec2(0.5)); }',
  });
  scene.add(new T.Mesh(new T.PlaneGeometry(1, 1), shBig));

  // 2. InstancedMesh with 6 custom InstancedBufferAttributes + ShaderMaterial instanceColor
  //    packs into u_komyo_inst_attr_tex (RGBA32F) in 1 shared material with USE_INSTANCING_COLOR.
  const crowdGeo = new T.BoxGeometry(1, 1, 1);
  const cap = 8;
  for (let i = 0; i < 6; i++) {
    crowdGeo.setAttribute(`aCrowd${i}`, new T.InstancedBufferAttribute(new Float32Array(cap * 4).fill(i + 1), 4));
  }
  const crowdMat = new T.ShaderMaterial({
    vertexShader: [
      'attribute vec4 aCrowd0; attribute vec4 aCrowd1; attribute vec4 aCrowd2;',
      'attribute vec4 aCrowd3; attribute vec4 aCrowd4; attribute vec4 aCrowd5;',
      'varying vec3 vOut;',
      'void main() {',
      '  vOut = aCrowd0.rgb + aCrowd5.rgb;',
      '  #ifdef USE_INSTANCING_COLOR',
      '    vOut *= instanceColor;',
      '  #endif',
      '  gl_Position = projectionMatrix * modelViewMatrix * instanceMatrix * vec4(position, 1.0);',
      '}',
    ].join('\n'),
    fragmentShader: 'varying vec3 vOut; void main() { gl_FragColor = vec4(vOut, 1.0); }',
  });
  const crowd = new T.InstancedMesh(crowdGeo, crowdMat, cap);
  for (let i = 0; i < cap; i++) {
    crowd.setMatrixAt(i, new T.Matrix4().makeTranslation(i, 0, 0));
    crowd.setColorAt(i, new T.Color(0.2 * (i + 1), 0.5, 0.8));
  }
  scene.add(crowd);

  // Main pass with matrixWorldAutoUpdate = true uploads transforms once.
  renderer.render(scene, cam);
  const uploadedBigLin = viewer._scene.textures.find(t => t.width === 1536 && t.height === 1536)
    || addTexCalls.find(t => t.w === 1536 && t.h === 1536);
  assert.ok(uploadedBigLin && (uploadedBigLin.linear === true || uploadedBigLin.sampler?.linear === true),
    '1536x1536 NoColorSpace texture must upload with linear=true RGBA8');
  assert.ok(!dataTexCalls.some(t => t.w === 1536 && t.fmt === 'rgba16f'),
    'NoColorSpace RGBA8 texture must not repack into rgba16f');
  const crowdRaw = rawCalls.find(r => r.desc.glsl_vs.includes('u_komyo_inst_attr_tex'));
  assert.ok(crowdRaw, '>4 instanced attrs must pack into u_komyo_inst_attr_tex');
  assert.ok(crowdRaw.desc.glsl_vs.includes('#define USE_INSTANCING_COLOR'),
    'ShaderMaterial on InstancedMesh with instanceColor must define USE_INSTANCING_COLOR');
  assert.ok(dataTexCalls.some(t => t.fmt === 'rgba32f' && t.w >= 7),
    'packed instance attr texture must upload as rgba32f (6 attrs + instanceColor)');
  const crowdInstMatIds = new Set(viewer._scene.instances.slice(1).map(i => i.material));
  assert.equal(crowdInstMatIds.size, 1, 'all packed crowd instances must share 1 single material slot');

  // 3. Same-tick follow-up pass (matrixWorldAutoUpdate = false) skips redundant setTransforms.
  const callsAfterMain = setTransformCalls.length;
  scene.matrixWorldAutoUpdate = false;
  renderer.render(scene, cam);
  assert.equal(setTransformCalls.length, callsAfterMain, 'same-tick follow-up pass must skip redundant setTransforms');

  // 4. Next-tick manual matrixWorld mutation with matrixWorldAutoUpdate = false still syncs!
  await Promise.resolve();
  const mover = scene.children[0];
  mover.matrixWorldAutoUpdate = false;
  mover.matrixWorld.makeTranslation(9, 0, 0);
  renderer.render(scene, cam);
  assert.equal(setTransformCalls.length, callsAfterMain + 1, 'next-tick manual matrixWorld edit must still sync');
});

test('reconcileScene geometry swap from empty BufferGeometry + AttachedBindMode bindMatrixInverse tracking', () => {
  let uploadCount = 0;
  let nextGeomId = 10;
  let nextInstId = 10;
  let nextSkinId = 1;
  let nextRtId = 1;
  const mutOps = [];
  const drawRanges = [];
  const customAttrs = [];
  const released = [];
  const skinMatrices = new Map();
  let lastTransforms = null;
  const attachedSkins = new Map();
  const viewer = {
    upload(json) {
      uploadCount++;
      const d = JSON.parse(json);
      nextGeomId = Math.max(nextGeomId, d.geometries.length + 1);
      nextInstId = Math.max(nextInstId, d.instances.length + 1);
    },
    setTransforms(m) { lastTransforms = new Float32Array(m); },
    setEnvironment() {},
    setActiveLayerMask() {},
    setCameraViewProj() {},
    setInstanceState() {},
    setRawShader() {},
    setRawShaderUniforms() {},
    setGeometryCustomAttr(gid, slot, name, data) { customAttrs.push({ gid, slot, name, len: data.length }); },
    setGeometryDrawRange(gid, start, count) { drawRanges.push({ gid, start, count }); },
    updateGeometryVertices() {},
    releaseResource(kind, id) { released.push({ kind, id }); },
    attachSkinnedMesh(specJson) {
      const spec = JSON.parse(specJson);
      const gid = nextGeomId++;
      const iid = nextInstId++;
      const sid = nextSkinId++;
      attachedSkins.set(sid, { gid, iid, spec });
      return JSON.stringify({ geometry_id: gid, instance_id: iid, skin_id: sid });
    },
    setSkinMatrices(sid, mats) { skinMatrices.set(sid, new Float32Array(mats)); },
    mutateScene(json) {
      const ops = JSON.parse(json);
      const geomIds = [];
      const instIds = [];
      for (const op of ops) {
        mutOps.push(op);
        if (op.op === 'add_geometry') geomIds.push(nextGeomId++);
        if (op.op === 'add_instance') instIds.push(nextInstId++);
      }
      return JSON.stringify({ geometry_ids: geomIds, instance_ids: instIds });
    },
    renderGraph(j) {
      const cmd = JSON.parse(j);
      if (cmd.op === 'create_target') return JSON.stringify({ created_targets: [nextRtId++] });
      return JSON.stringify({ passes_executed: 1 });
    },
    stats() { return JSON.stringify({ draws: 2, triangles: 24 }); },
  };

  const renderer = new KomyoWebGLRenderer(viewer, { width: 320, height: 240 });
  const scene = new T.Scene();
  const cam = new T.PerspectiveCamera(50, 320 / 240, 0.1, 100);
  cam.position.set(0, 2, 10);

  // 1. CityCutaway pattern: starts with an empty BufferGeometry() + visible = false.
  const cutMat = new T.ShaderMaterial({
    vertexShader: 'attribute float aFinish; varying float vF; void main() { vF = aFinish; gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0); }',
    fragmentShader: 'varying float vF; void main() { gl_FragColor = vec4(vF, 0.5, 0.5, 1.0); }',
  });
  const cutaway = new T.Mesh(new T.BufferGeometry(), cutMat);
  cutaway.visible = false;
  cutaway.frustumCulled = false;
  scene.add(cutaway);

  // 2. Hero rig with AttachedBindMode body + DetachedBindMode outfit sharing one skeleton.
  const rootGroup = new T.Group();
  const bone = new T.Bone();
  rootGroup.add(bone);
  scene.add(rootGroup);
  rootGroup.updateMatrixWorld(true);
  const skel = new T.Skeleton([bone], [new T.Matrix4()]);

  const makeSkinned = (bindMode) => {
    const g = new T.BoxGeometry(1, 1, 1);
    const n = g.attributes.position.count;
    const si = new Uint16Array(n * 4);
    const sw = new Float32Array(n * 4);
    for (let i = 0; i < n; i++) sw[i * 4] = 1;
    g.setAttribute('skinIndex', new T.Uint16BufferAttribute(si, 4));
    g.setAttribute('skinWeight', new T.Float32BufferAttribute(sw, 4));
    const sm = new T.SkinnedMesh(g, new T.MeshStandardMaterial({ color: 0xff88aa }));
    sm.bind(skel, new T.Matrix4());
    if (bindMode === T.DetachedBindMode) {
      sm.bindMode = T.DetachedBindMode;
      sm.bindMatrixInverse.copy(sm.bindMatrix).invert();
      sm.matrixWorldAutoUpdate = false;
      sm.matrixWorld.copy(sm.bindMatrix);
    }
    return sm;
  };
  const bodyMesh = makeSkinned(T.AttachedBindMode);
  const outfitMesh = makeSkinned(T.DetachedBindMode);
  rootGroup.add(bodyMesh, outfitMesh);

  // Initial render at z = 0.
  renderer.render(scene, cam);
  assert.equal(uploadCount, 1);

  // Trigger first reconcileScene (another mesh added) while cutaway still has empty geometry.
  const prop = new T.Mesh(new T.BoxGeometry(1, 1, 1), new T.MeshStandardMaterial({ color: 0x336699 }));
  scene.add(prop);
  renderer.render(scene, cam);
  assert.equal(uploadCount, 1, 'adding prop must reconcile incrementally without full re-upload');

  // Now simulate CityCutaway.reserve() replacing empty BufferGeometry with a real indexed quad buffer.
  const makeCutGeo = (quadCount, drawQuads) => {
    const g = new T.BufferGeometry();
    const pos = new Float32Array(quadCount * 12);
    const nrm = new Float32Array(quadCount * 12);
    const fin = new Float32Array(quadCount * 4).fill(1);
    const idx = new Uint32Array(quadCount * 6);
    for (let q = 0; q < quadCount; q++) {
      const v = q * 4;
      pos[v * 3] = q; pos[v * 3 + 3] = q + 1; pos[v * 3 + 6] = q + 1; pos[v * 3 + 9] = q;
      pos[v * 3 + 7] = 1; pos[v * 3 + 10] = 1;
      for (let k = 0; k < 4; k++) nrm[(v + k) * 3 + 2] = 1;
      idx[q * 6] = v; idx[q * 6 + 1] = v + 1; idx[q * 6 + 2] = v + 2;
      idx[q * 6 + 3] = v; idx[q * 6 + 4] = v + 2; idx[q * 6 + 5] = v + 3;
    }
    g.setAttribute('position', new T.BufferAttribute(pos, 3));
    g.setAttribute('normal', new T.BufferAttribute(nrm, 3));
    g.setAttribute('aFinish', new T.BufferAttribute(fin, 1));
    g.setIndex(new T.BufferAttribute(idx, 1));
    g.setDrawRange(0, drawQuads * 6);
    return g;
  };
  const oldEmpty = cutaway.geometry;
  const cutGeo1 = makeCutGeo(4, 2);
  cutaway.geometry = cutGeo1;
  cutaway.visible = true;
  oldEmpty.dispose();

  const mutBefore = mutOps.length;
  renderer.render(scene, cam);
  assert.equal(uploadCount, 1, 'swapping empty BufferGeometry to real geometry must reconcile incrementally');
  const added1 = mutOps.slice(mutBefore);
  assert.ok(added1.some(o => o.op === 'add_geometry'), 'swapped cutaway geometry must emit add_geometry');
  assert.ok(added1.some(o => o.op === 'add_instance' && o.state.visible === true), 'swapped cutaway must emit visible add_instance');
  assert.ok(customAttrs.some(c => c.name === 'aFinish' && c.len === 16 * 4), 'swapped cutaway must upload aFinish custom attribute');
  assert.ok(drawRanges.some(d => d.start === 0 && d.count === 12), 'swapped cutaway must forward drawRange (2 quads = 12 indices)');

  // Now grow cutaway geometry (4 -> 8 quads) AND dispose old geometry (CityCutaway.reserve growth).
  const cutGeo2 = makeCutGeo(8, 5);
  cutaway.geometry = cutGeo2;
  cutGeo1.dispose();
  const mutBeforeGrow = mutOps.length;
  renderer.render(scene, cam);
  assert.equal(uploadCount, 1, 'growing cutaway geometry must still reconcile incrementally');
  assert.ok(released.some(r => r.kind === 0), 'disposing old cutaway geometry must release old GPU geometry');
  assert.ok(mutOps.some(o => o.op === 'remove_instance'), 'growing cutaway geometry must hide old instance');
  assert.ok(mutOps.slice(mutBeforeGrow).some(o => o.op === 'add_geometry'), 'growing cutaway must upload new buffer');
  assert.ok(drawRanges.some(d => d.start === 0 && d.count === 30), 'grown cutaway must apply new drawRange (5 quads = 30 indices)');

  // Move hero rootGroup to (-45, 0, -13) WITHOUT calling rootGroup.updateMatrixWorld(true).
  rootGroup.position.set(-45, 0, -13);
  renderer.render(scene, cam);

  // Verify modelMatrix * bonePalette[0] lands at (-45, 0, -13) for BOTH attached body AND detached outfit!
  assert.equal(outfitMesh.matrixWorld.elements[12], 0, 'DetachedBindMode mesh with matrixWorldAutoUpdate=false must keep pinned matrixWorld');
  assert.equal(outfitMesh.matrixWorld.elements[14], 0, 'DetachedBindMode mesh with matrixWorldAutoUpdate=false must keep pinned Z');
  for (const [sid, info] of attachedSkins) {
    const bMat = new T.Matrix4().fromArray(skinMatrices.get(sid), 0);
    const mMat = new T.Matrix4().fromArray(lastTransforms, info.iid * 16);
    const world = new T.Matrix4().multiplyMatrices(mMat, bMat);
    const p = new T.Vector3(0, 0, 0).applyMatrix4(world);
    assert.ok(Math.abs(p.x - (-45)) < 1e-4 && Math.abs(p.z - (-13)) < 1e-4,
      `skin ${sid} must land at (-45, 0, -13) without double-translation, got (${p.x}, ${p.y}, ${p.z})`);
  }

  // Adding a new Light now reconciles in-place (zero full bridge rebuild!).
  const extraLight = new T.PointLight(0xffffff, 1);
  scene.add(extraLight);
  renderer.render(scene, cam);
  assert.equal(uploadCount, 1, 'adding a new Light must reconcile in-place without rebuilding bridge');

  // Trigger a full bridge rebuild (e.g. swapping to a second scene and back) while cutGeo2 is still alive,
  // then dispose cutGeo2 from Bridge #1 and verify Bridge #1's stale listener NEVER calls
  // viewer.releaseResource with stale Bridge #1 geometry IDs on Bridge #2!
  const staleGeo = cutGeo2;
  const otherScene = new T.Scene();
  otherScene.add(new T.Mesh(triangle(), new T.MeshBasicMaterial({ color: 0xffffff })));
  renderer.render(otherScene, cam);
  renderer.render(scene, cam);
  assert.equal(uploadCount, 3, 'switching scenes must mount fresh bridges without leaking stale dispose listeners');
  const relBeforeStaleDispose = released.length;
  // Swap away and dispose staleGeo AFTER Bridge #3 took over: only active bridge's single release may run!
  const cutGeo3 = makeCutGeo(8, 5);
  cutaway.geometry = cutGeo3;
  staleGeo.dispose();
  const relDelta = released.slice(relBeforeStaleDispose);
  assert.equal(relDelta.length, 1, 'disposing geometry after bridge rebuild must fire ONLY active bridge listener (no stale Bridge #1 release)');
});

test('dynamic index updates on 200,001+ vertex BufferGeometry preserve identity and patch only live updateRanges', () => {
  const VERT_COUNT = 205_001;
  const IDX_COUNT = 3000;
  let uploadedGeomVerts = 0;
  const binaryIdxCalls = [];
  const mutOps = [];
  const drawRanges = [];
  let nextRtId = 1;
  const makeViewer = (withBinary) => ({
    upload(json) {
      const d = JSON.parse(json);
      uploadedGeomVerts = d.geometries[0].vertex_count;
    },
    setTransforms() {},
    setEnvironment() {},
    setActiveLayerMask() {},
    setCameraViewProj() {},
    setInstanceState() {},
    setGeometryDrawRange(gid, start, count) { drawRanges.push({ gid, start, count }); },
    ...(withBinary ? {
      updateGeometryIndices(gid, arr, offset) {
        binaryIdxCalls.push({ gid, offset, len: arr.length, first: arr[0], last: arr[arr.length - 1] });
      },
    } : {}),
    mutateScene(json) {
      for (const op of JSON.parse(json)) mutOps.push(op);
      return JSON.stringify({});
    },
    renderGraph(j) {
      const cmd = JSON.parse(j);
      if (cmd.op === 'create_target') return JSON.stringify({ created_targets: [nextRtId++] });
      return JSON.stringify({ passes_executed: 1 });
    },
    stats() { return JSON.stringify({ draws: 1, triangles: 100 }); },
  });

  const makeBigScene = () => {
    const g = new T.BufferGeometry();
    const pos = new Float32Array(VERT_COUNT * 3);
    const nrm = new Float32Array(VERT_COUNT * 3);
    for (let i = 0; i < VERT_COUNT; i++) {
      pos[i * 3] = (i & 255) * 0.1;
      nrm[i * 3 + 2] = 1;
    }
    g.setAttribute('position', new T.BufferAttribute(pos, 3));
    g.setAttribute('normal', new T.BufferAttribute(nrm, 3));
    // Initial culled index references ONLY vertices 0..299 (leaves >204,700 verts unreferenced at mount!).
    const idx = new Uint32Array(IDX_COUNT);
    for (let i = 0; i < IDX_COUNT; i++) idx[i] = i % 300;
    const idxAttr = new T.BufferAttribute(idx, 1);
    idxAttr.setUsage(T.DynamicDrawUsage);
    g.setIndex(idxAttr);
    g.setDrawRange(0, 600);
    const scene = new T.Scene();
    scene.add(new T.Mesh(g, new T.MeshStandardMaterial({ color: 0xdddddd })));
    const cam = new T.PerspectiveCamera(50, 1, 0.1, 100);
    cam.position.set(0, 0, 10);
    return { scene, cam, g, idx, idxAttr };
  };

  // 1. Binary updateGeometryIndices path with updateRanges (CityIndex pattern)
  {
    const { scene, cam, g, idx, idxAttr } = makeBigScene();
    const renderer = new KomyoWebGLRenderer(makeViewer(true), { width: 128, height: 128 });
    renderer.render(scene, cam);
    assert.equal(uploadedGeomVerts, VERT_COUNT, 'must preserve all 205,001 vertices in identity order (no 200k cap)');

    // Rewrite indices 120..420 to reference vertices 204,700..204,999 (ALL missing from initial index!)
    for (let i = 0; i < 300; i++) idx[120 + i] = 204_700 + i;
    idxAttr.addUpdateRange(120, 300);
    idxAttr.needsUpdate = true;
    g.setDrawRange(0, 420);
    renderer.render(scene, cam);

    assert.equal(binaryIdxCalls.length, 1, 'must upload dirty index slice via binary updateGeometryIndices');
    assert.equal(binaryIdxCalls[0].offset, 120, 'must start upload at updateRange.start');
    assert.equal(binaryIdxCalls[0].len, 300, 'must upload ONLY the 300-index dirty updateRange');
    assert.equal(binaryIdxCalls[0].first, 204_700, 'must preserve unreferenced high vertex index 204,700');
    assert.equal(binaryIdxCalls[0].last, 204_999, 'must preserve unreferenced high vertex index 204,999');
    assert.equal(idxAttr.updateRanges.length, 0, 'must clear updateRanges after consuming');
    assert.equal(mutOps.length, 0, 'binary path must skip JSON mutateScene index serialization');
  }

  // 2. Fallback mutateScene path (mock viewer without updateGeometryIndices) also respects updateRanges + 205,001 verts
  {
    const { scene, cam, g, idx, idxAttr } = makeBigScene();
    const renderer = new KomyoWebGLRenderer(makeViewer(false), { width: 128, height: 128 });
    renderer.render(scene, cam);
    assert.equal(uploadedGeomVerts, VERT_COUNT);
    for (let i = 0; i < 180; i++) idx[60 + i] = 200_100 + i;
    idxAttr.addUpdateRange(60, 180);
    idxAttr.needsUpdate = true;
    g.setDrawRange(0, 240);
    renderer.render(scene, cam);
    const upd = mutOps.filter(o => o.op === 'update_geometry_indices');
    assert.equal(upd.length, 1);
    assert.equal(upd[0].offset, 60);
    assert.equal(upd[0].indices.length, 180);
    assert.equal(upd[0].indices[0], 200_100);
    assert.equal(upd[0].indices[179], 200_279);
  }
});

test('binary addGeometry, aux Light/Line/Sprite/Points reconcile, zero-JSON stats, small InstancedMesh, hidden SkinnedMesh, and tracked uniform fast paths', () => {
  let uploadCount = 0;
  let nextGeomId = 0;
  let nextMatId = 0;
  let nextInstId = 0;
  let nextSkinId = 0;
  let statsJsonCalls = 0;
  let setTransformsCalls = 0;
  const binaryAddGeomCalls = [];
  const mutOps = [];
  const envCalls = [];
  const lineCalls = [];
  const spriteCalls = [];
  const pointCalls = [];
  const skinMatCalls = [];
  const uniformCalls = [];

  const viewer = {
    upload(json) {
      uploadCount++;
      const d = JSON.parse(json);
      nextGeomId = d.geometries.length;
      nextMatId = d.materials.length;
      nextInstId = d.instances.length;
    },
    addGeometry(verts, idxs) {
      assert.ok(verts instanceof Float32Array);
      assert.ok(idxs instanceof Uint32Array);
      const id = nextGeomId++;
      binaryAddGeomCalls.push({ id, vLen: verts.length, iLen: idxs.length });
      return id;
    },
    mutateScene(json) {
      const ops = JSON.parse(json);
      const receipt = { geometry_ids: [], material_ids: [], instance_ids: [] };
      for (const op of ops) {
        mutOps.push(op);
        if (op.op === 'add_geometry') receipt.geometry_ids.push(nextGeomId++);
        else if (op.op === 'add_material') receipt.material_ids.push(nextMatId++);
        else if (op.op === 'add_instance') receipt.instance_ids.push(nextInstId++);
      }
      return JSON.stringify(receipt);
    },
    attachSkinnedMesh() {
      return JSON.stringify({ geometry_id: nextGeomId++, instance_id: nextInstId++, skin_id: nextSkinId++ });
    },
    setSkinMatrices(sid, buf) { skinMatCalls.push({ sid, len: buf.length }); },
    setTransforms(buf) {
      setTransformsCalls++;
      // Verify every 4x4 matrix slot is affine & finite (matches Rust fast_affine_raw check!).
      for (let o = 0; o < buf.length; o += 16) {
        assert.equal(buf[o + 3], 0);
        assert.equal(buf[o + 7], 0);
        assert.equal(buf[o + 11], 0);
        assert.equal(buf[o + 15], 1);
        const det = buf[o] * (buf[o + 5] * buf[o + 10] - buf[o + 6] * buf[o + 9])
          - buf[o + 4] * (buf[o + 1] * buf[o + 10] - buf[o + 2] * buf[o + 9])
          + buf[o + 8] * (buf[o + 1] * buf[o + 6] - buf[o + 2] * buf[o + 5]);
        assert.ok(Number.isFinite(det) && Math.abs(det) > 1e-12, `slot ${o / 16} must be non-singular affine, got det=${det}`);
      }
    },
    setEnvironment(j) { envCalls.push(JSON.parse(j)); },
    setActiveLayerMask() {},
    setCameraViewProj() {},
    setInstanceState() {},
    setInstanceRangeVisible() {},
    setRawShader() {},
    setRawShaderUniforms(slot, j) { uniformCalls.push({ slot, delta: JSON.parse(j) }); },
    setLines(slot, buf) { lineCalls.push({ slot, len: buf.length }); },
    setSprites(slot, buf) { spriteCalls.push({ slot, len: buf.length }); },
    setPoints(slot, buf) { pointCalls.push({ slot, len: buf.length }); },
    lastDrawCalls() { return 7; },
    lastTriangles() { return 42; },
    stats() { statsJsonCalls++; return JSON.stringify({ draws: 7, triangles: 42 }); },
    renderGraph() { return JSON.stringify({ passes_executed: 1 }); },
  };

  const scene = new T.Scene();
  const cam = new T.PerspectiveCamera(60, 1, 0.1, 100);
  cam.position.set(0, 0, 5);
  cam.updateMatrixWorld(true);

  // Small InstancedMesh (count = 3 <= 8) + hidden SkinnedMesh + ShaderMaterial with unused Three.js boilerplate
  const smallInst = new T.InstancedMesh(triangle(), new T.MeshBasicMaterial({ color: 0xffffff }), 3);
  const m = new T.Matrix4();
  for (let i = 0; i < 3; i++) {
    m.makeTranslation(i, 0, 0);
    smallInst.setMatrixAt(i, m);
  }
  smallInst.instanceMatrix.needsUpdate = true;
  scene.add(smallInst);

  const skinGeo = triangle();
  skinGeo.setAttribute('skinIndex', new T.Uint16BufferAttribute(new Uint16Array(12), 4));
  skinGeo.setAttribute('skinWeight', new T.Float32BufferAttribute(new Float32Array([1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0]), 4));
  const bone = new T.Bone();
  const skel = new T.Skeleton([bone]);
  const hiddenSkin = new T.SkinnedMesh(skinGeo, new T.MeshBasicMaterial({ color: 0xff00ff }));
  hiddenSkin.add(bone);
  hiddenSkin.bind(skel);
  hiddenSkin.visible = false;
  scene.add(hiddenSkin);

  const shaderMat = new T.ShaderMaterial({
    vertexShader: '#version 300 es\nvoid main(){ gl_Position = vec4(0.0); }',
    fragmentShader: '#version 300 es\nprecision highp float;\nuniform float uPhase;\nuniform vec3 uTint;\nout vec4 o;\nvoid main(){ o = vec4(uTint * uPhase, 1.0); }',
    uniforms: {
      uPhase: { value: 0.25 },
      uTint: { value: new T.Vector3(1, 0, 0) },
      uUnusedBoilerplate: { value: 1.0 },
    },
  });
  scene.add(new T.Mesh(triangle(), shaderMat));

  const renderer = new KomyoWebGLRenderer(viewer, { width: 128, height: 128 });
  renderer.render(scene, cam);
  assert.equal(uploadCount, 1);
  assert.equal(statsJsonCalls, 0, 'must use lastDrawCalls/lastTriangles without calling JSON stats()');
  assert.equal(renderer.info.render.calls, 7);
  assert.equal(renderer.info.render.triangles, 42);
  assert.equal(skinMatCalls.length, 0, 'hidden SkinnedMesh must skip bone palette uploads');

  // Steady-state frame: small InstancedMesh unchanged + only unused boilerplate uniform mutated -> ZERO setTransforms, ZERO setRawShaderUniforms!
  setTransformsCalls = 0;
  uniformCalls.length = 0;
  shaderMat.uniforms.uUnusedBoilerplate.value = 999.0;
  renderer.render(scene, cam);
  assert.equal(setTransformsCalls, 0, 'unchanged small InstancedMesh (count <= 8) must NOT trigger setTransforms');
  assert.equal(uniformCalls.length, 0, 'mutating undeclared boilerplate uniform must NOT trigger setRawShaderUniforms');

  // Mutating small InstancedMesh in-place WITHOUT needsUpdate must STILL be detected!
  smallInst.instanceMatrix.array[12] = 4.5;
  renderer.render(scene, cam);
  assert.equal(setTransformsCalls, 1, 'in-place edit on small InstancedMesh without needsUpdate must still be detected');

  // Mutating declared vec3 uniform in-place + unhiding SkinnedMesh must update cleanly!
  shaderMat.uniforms.uTint.value.set(0.2, 0.4, 0.6);
  hiddenSkin.visible = true;
  renderer.render(scene, cam);
  assert.equal(skinMatCalls.length, 1, 'unhiding SkinnedMesh must upload its bone palette immediately');
  assert.equal(uniformCalls.length, 1);
  assert.deepEqual(uniformCalls[0].delta.uTint, { type: 'vec3', value: [0.2, 0.4, 0.6] });

  // Dynamically add a new Mesh + PointLight + Line + Sprite + Points -> MUST reconcile in-place (uploadCount stays 1!) and use binary addGeometry!
  const lateMesh = new T.Mesh(triangle(), new T.MeshBasicMaterial({ color: 0x00ff00 }));
  const lateLight = new T.PointLight(0xffaa00, 2, 10);
  lateLight.position.set(1, 2, 3);
  const lateLine = new T.Line(new T.BufferGeometry().setFromPoints([new T.Vector3(0, 0, 0), new T.Vector3(1, 1, 1)]), new T.LineBasicMaterial({ color: 0xffffff }));
  const lateSprite = new T.Sprite(new T.SpriteMaterial({ color: 0xffffff }));
  const latePoints = new T.Points(new T.BufferGeometry().setFromPoints([new T.Vector3(0, 1, 0)]), new T.PointsMaterial({ color: 0xffffff, size: 4 }));
  scene.add(lateMesh, lateLight, lateLine, lateSprite, latePoints);
  renderer.render(scene, cam);

  assert.equal(uploadCount, 1, 'adding Mesh + Light + Line + Sprite + Points must reconcile in-place without full upload');
  assert.equal(binaryAddGeomCalls.length, 1, 'reconcileScene must use binary viewer.addGeometry');
  assert.equal(mutOps.filter(o => o.op === 'add_geometry').length, 0, 'binary addGeometry must skip JSON add_geometry mutation');
  assert.ok(envCalls.some(e => Array.isArray(e.lights) && e.lights.some(l => l.kind === 'point')), 'added PointLight must update environment');
  assert.ok(lineCalls.some(c => c.slot === 0 && c.len > 0), 'added Line must sync to overlay slot 0');
  assert.ok(spriteCalls.some(c => c.slot === 0 && c.len > 0), 'added Sprite must sync to overlay slot 0');
  assert.ok(pointCalls.some(c => c.slot === 0 && c.len > 0), 'added Points must sync to overlay slot 0');

  // Removing Line + Sprite + Points + Light must reconcile in-place and clear vacated overlay slots!
  scene.remove(lateLight, lateLine, lateSprite, latePoints);
  renderer.render(scene, cam);
  assert.equal(uploadCount, 1, 'removing Light + Line + Sprite + Points must reconcile in-place');
  assert.equal(lineCalls.at(-1).len, 0, 'removing Line must clear slot 0');
  assert.equal(spriteCalls.at(-1).len, 0, 'removing Sprite must clear slot 0');
  assert.equal(pointCalls.at(-1).len, 0, 'removing Points must clear slot 0');
});

test('shared skeleton skinId deduplication, static matrixWorldAutoUpdate=false, and zero-JSON setInstanceVisible', () => {
  let nextGeomId = 0;
  let nextMatId = 0;
  let nextInstId = 0;
  let nextSkinId = 0;
  let setTransformsCalls = 0;
  const attachSpecs = [];
  const skinMatCalls = [];
  const visCalls = [];
  const stateCalls = [];

  const viewer = {
    upload(json) {
      const d = JSON.parse(json);
      nextGeomId = d.geometries.length;
      nextMatId = d.materials.length;
      nextInstId = d.instances.length;
    },
    attachSkinnedMesh(specJson) {
      const spec = JSON.parse(specJson);
      attachSpecs.push(spec);
      const skinId = Number.isInteger(spec.skin_id) ? spec.skin_id : nextSkinId++;
      return JSON.stringify({ geometry_id: nextGeomId++, instance_id: nextInstId++, skin_id: skinId });
    },
    setSkinMatrices(sid, buf) { skinMatCalls.push({ sid, tx: buf[12] }); },
    setTransforms() { setTransformsCalls++; },
    setEnvironment() {},
    setActiveLayerMask() {},
    setCameraViewProj() {},
    setInstanceVisible(idx, vis) { visCalls.push({ idx, vis }); },
    setInstanceState(idx, json) { stateCalls.push({ idx, state: JSON.parse(json) }); },
    setInstanceRangeVisible() {},
    renderGraph() { return JSON.stringify({ passes_executed: 1 }); },
    lastDrawCalls() { return 1; },
    lastTriangles() { return 1; },
  };

  const scene = new T.Scene();
  const cam = new T.PerspectiveCamera(60, 1, 0.1, 100);
  cam.position.set(0, 0, 5);
  cam.updateMatrixWorld(true);

  const manualMesh = new T.Mesh(triangle(), new T.MeshBasicMaterial({ color: 0x00ffff }));
  manualMesh.position.set(2, 0, 0);
  manualMesh.updateMatrixWorld(true);
  manualMesh.matrixAutoUpdate = false;
  manualMesh.matrixWorldAutoUpdate = false;
  scene.add(manualMesh);

  const rig = new T.Group();
  const rootBone = new T.Bone();
  const childBone = new T.Bone();
  rootBone.add(childBone);
  rig.add(rootBone);
  const skel = new T.Skeleton([rootBone, childBone]);
  const makeSkinGeo = () => {
    const g = triangle();
    g.setAttribute('skinIndex', new T.Uint16BufferAttribute(new Uint16Array(12), 4));
    g.setAttribute('skinWeight', new T.Float32BufferAttribute(new Float32Array([1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0]), 4));
    return g;
  };
  const body = new T.SkinnedMesh(makeSkinGeo(), new T.MeshBasicMaterial({ color: 0xffffff }));
  const hair = new T.SkinnedMesh(makeSkinGeo(), new T.MeshBasicMaterial({ color: 0xff88cc }));
  body.bind(skel);
  hair.bind(skel);
  rig.add(body, hair);
  scene.add(rig);

  const renderer = new KomyoWebGLRenderer(viewer, { width: 128, height: 128 });
  renderer.render(scene, cam);

  assert.equal(attachSpecs.length, 2);
  assert.equal(attachSpecs[0].skin_id, undefined, 'first mesh allocates standalone skin');
  assert.equal(attachSpecs[1].skin_id, 0, 'sibling SkinnedMesh on same skeleton must share skin_id 0');
  assert.equal(nextSkinId, 1, 'must allocate only 1 standalone skin palette for 2 sibling meshes');
  assert.equal(skinMatCalls.length, 1, 'initial render must upload shared skeleton only once');

  // Steady frame: manual matrixWorldAutoUpdate=false mesh must NOT cause setTransforms or setSkinMatrices!
  setTransformsCalls = 0;
  skinMatCalls.length = 0;
  visCalls.length = 0;
  stateCalls.length = 0;
  renderer.render(scene, cam);
  assert.equal(setTransformsCalls, 0, 'unchanged matrixWorldAutoUpdate=false mesh must NOT trigger setTransforms');
  assert.equal(skinMatCalls.length, 0, 'unchanged shared skeleton must NOT re-upload bone palette');

  // Moving shared bone must trigger only 1 setSkinMatrices upload for both sibling meshes.
  rootBone.position.set(1.5, 0, 0);
  renderer.render(scene, cam);
  assert.equal(skinMatCalls.length, 1, 'moving shared bone must upload palette once, not once per mesh');
  assert.equal(skinMatCalls[0].sid, 0);
  assert.ok(Math.abs(skinMatCalls[0].tx - 1.5) < 1e-5, 'bone palette must reflect updated rootBone translation');

  // Mutating matrixWorld on manual mesh must be detected!
  setTransformsCalls = 0;
  manualMesh.matrixWorld.makeTranslation(5, 0, 0);
  renderer.render(scene, cam);
  assert.equal(setTransformsCalls, 1, 'changed matrixWorldAutoUpdate=false matrix must trigger setTransforms');

  // Toggling single-instance mesh visibility must use zero-JSON setInstanceVisible!
  visCalls.length = 0;
  stateCalls.length = 0;
  manualMesh.visible = false;
  renderer.render(scene, cam);
  assert.equal(visCalls.length, 1, 'single-instance visibility toggle must call zero-JSON setInstanceVisible');
  assert.equal(visCalls[0].vis, false);
  assert.equal(stateCalls.length, 0, 'single-instance visibility toggle must NOT serialize JSON setInstanceState');
});
