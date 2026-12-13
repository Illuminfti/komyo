// After building web/pkg, run node tests/skin.mjs [webgl2|webgpu].
import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import { chromium } from 'playwright';

// A fixed triangle on the left and a two-joint triangle on the right.
// Both joints start at the same nonzero translation. Uploading the baked
// vertices in place of the rest vertices would apply that translation twice.
function actor(smooth, scale = 1) {
  const chunks = [], bufferViews = [], accessors = [];
  let length = 0;
  function attribute(data, type = 'VEC3') {
    const bytes = Buffer.from(data.buffer);
    const bufferView = bufferViews.length;
    bufferViews.push({ buffer: 0, byteLength: bytes.length, byteOffset: length });
    length += bytes.length;
    chunks.push(bytes);
    return accessors.push({ bufferView, count: 3, type,
      componentType: data instanceof Float32Array ? 5126 : 5121 }) - 1;
  }
  const rigid = { POSITION: attribute(new Float32Array([-.82,-.36,0, -.2,-.25,0, -.58,.35,0])) };
  const skin = {
    POSITION: attribute(new Float32Array([-.14,-.38,0, .21,-.35,0, .12,.4,0])),
    JOINTS_0: attribute(new Uint8Array([0,1,0,0, 0,1,0,0, 0,1,0,0]), 'VEC4'),
    WEIGHTS_0: attribute(new Float32Array([.75,.25,0,0, 1,0,0,0, 1,0,0,0]), 'VEC4'),
  };
  if (smooth) skin.NORMAL = attribute(new Float32Array([0,0,1, 0,0,1, 0,0,1]));
  const input = attribute(new Float32Array([0, .5, 1]), 'SCALAR');
  const output = attribute(new Float32Array([0,0,0,1, 0,0,Math.SQRT1_2,Math.SQRT1_2, 0,0,0,1]), 'VEC4');
  const doc = {
    animations: [{ channels: [{ sampler: 0, target: { node: 2, path: 'rotation' } }],
      samplers: [{ input, output, interpolation: 'LINEAR' }] }],
    asset: { version: '2.0' }, buffers: [{ byteLength: length }], bufferViews, accessors,
    materials: [[.04,.7,1,1], [1,.14,.02,1]].map(baseColorFactor =>
      ({ pbrMetallicRoughness: { baseColorFactor, metallicFactor: 0 } })),
    meshes: [rigid, skin].map((attributes, material) => ({ primitives: [{ attributes, material }] })),
    nodes: [{ mesh: 0 }, { mesh: 1, skin: 0 },
      { name: 'hinge', translation: [.45,0,0] }, { translation: [.45,0,0] }],
    skins: [{ joints: [2,3] }], scenes: [{ nodes: [0,1,2,3] }],
  };
  if (scale !== 1) {
    for (const i of [0, 2, 3]) doc.nodes[i].scale = [scale, scale, scale];
    for (const i of [2, 3]) doc.nodes[i].translation[0] *= scale;
  }
  const json = Buffer.from(JSON.stringify(doc));
  const pad = Buffer.alloc((4 - json.length % 4) % 4, 32);
  const size = json.length + pad.length;
  const words = (...values) => Buffer.from(new Uint32Array(values).buffer);
  return Buffer.concat([words(0x46546c67, 2, 28 + size + length, size, 0x4e4f534a),
    json, pad, words(length, 0x004e4942), ...chunks]);
}

const files = new Map([
  ['/', ['text/html', '<!doctype html><link rel="icon" href="data:,"><canvas width="192" height="192"></canvas>']],
  ['/komyo.js', ['text/javascript', await readFile('web/pkg/komyo.js')]],
  ['/komyo_bg.wasm', ['application/wasm', await readFile('web/pkg/komyo_bg.wasm')]],
  ['/smooth', ['model/gltf-binary', actor(true)]],
  ['/tiny', ['model/gltf-binary', actor(true, 1e-6)]],
  ['/flat', ['model/gltf-binary', actor(false)]],
]);

async function exercise() {
  const { default: init, Viewer, World, RotationClip } = await import('/komyo.js');
  await init();
  const canvas = document.querySelector('canvas');
  const { width, height } = canvas;
  const ctx = new OffscreenCanvas(width, height).getContext('2d', { willReadFrequently: true });
  const viewer = await Viewer.create(canvas);
  viewer.resize(width, height);
  const root = new Float32Array([1,0,0,0, 0,1,0,0, 0,0,1,0, 0,0,0,1]);
  // Fixed camera so auto-framing cannot masquerade as animation.
  const view = new Float32Array([1,0,0,0, 0,1,0,0, 0,0,-.5,0, 0,0,.5,1, 0,0,3]);
  function frame(light, wire) {
    viewer.drawCamera(view, 0, light, wire);
    // Read before presentation clears the default framebuffer.
    ctx.drawImage(canvas, 0, 0);
    return ctx.getImageData(0, 0, width, height).data;
  }
  function delta(a, b) {
    let left = 0, right = 0, changed = 0;
    for (let i = 0; i < a.length; i += 4) {
      const d = Math.max(...[0, 1, 2].map(c => Math.abs(a[i+c] - b[i+c])));
      if (d) changed++;
      if (d > 12) {
        if ((i / 4) % width < width / 2) left++;
        else right++;
      }
    }
    return { left, right, changed };
  }
  const results = [], reference = new Map();
  for (const name of ['smooth', 'flat']) {
    const world = new World();
    const bytes = new Uint8Array(await (await fetch('/' + name)).arrayBuffer());
    const id = world.addGlb(bytes, root, true);
    const { names, rotations } = JSON.parse(world.rigInfo(id));
    const turn = Float32Array.from(rotations);
    const clip = RotationClip.fromGlb(bytes, 0, true);
    const idle = new RotationClip(rotations, 1, false);
    if (clip.duration !== 1 || clip.nodeCount !== names.length) throw Error('Clip metadata');
    const z = names.indexOf('hinge') * 4 + 2;
    idle.crossfade(0, clip, .5, .5, turn);
    if (Math.abs(turn[z] - Math.sin(Math.PI / 8)) > 1e-5) throw Error('Crossfade');
    clip.sample(1.5, turn);
    if (Math.abs(turn[z] - Math.SQRT1_2) > 1e-5) throw Error('Looped pose');
    clip.free(); idle.free();
    viewer.mount(world);
    for (const [style, light, wire] of [['studio', 0, false], ['ink', 3, false], ['wire', 0, true],
        ['unlit', 0, false], ['masked', 0, false], ['blend', 0, false], ['two-sided', 0, false]]) {
      if (['unlit', 'masked', 'blend', 'two-sided'].includes(style)) {
        viewer.setMaterial(1, JSON.stringify({ unlit: true, base_color: [1, .14, .02, 1],
          alpha_cutoff: style === 'masked' ? .5 : 0, blend: style === 'blend', double_sided: style === 'two-sided' }));
      }
      const rest = frame(light, wire);
      viewer.poseActor(id, turn);
      const moved = frame(light, wire);
      const stats = JSON.parse(viewer.stats());
      const bad = turn.slice();
      bad.fill(0, 8, 12);
      let rejected = false;
      try { viewer.poseActor(id, bad); } catch { rejected = true; }
      const invalid = frame(light, wire);
      viewer.poseActor(id, rotations);
      const restored = frame(light, wire);
      if (name === 'smooth') reference.set(style, moved);
      results.push({ name, style, stats, rejected, motion: delta(rest, moved),
        afterError: delta(moved, invalid).changed, restored: delta(rest, restored).changed,
        parity: delta(moved, reference.get(style)).right });
    }
  }
  // A tiny local skeleton with the scale restored at its root must light
  // the same as a normal-sized one, including when a joint turns its normal.
  let regular;
  for (const name of ['smooth', 'tiny']) {
    const world = new World();
    const matrix = root.slice();
    if (name === 'tiny') matrix[0] = matrix[5] = matrix[10] = 1e6;
    const bytes = new Uint8Array(await (await fetch('/' + name)).arrayBuffer());
    const id = world.addGlb(bytes, matrix, true);
    const pose = Float32Array.from(JSON.parse(world.rigInfo(id)).rotations);
    for (const at of [8, 12]) pose.set([0, Math.sin(.45), 0, Math.cos(.45)], at);
    viewer.mount(world);
    viewer.poseActor(id, pose);
    const pixels = frame(0, false);
    if (regular && delta(regular, pixels).right > 20) throw Error('Scaled skin lighting mismatch');
    regular = pixels;
  }
  // An indexed triangle referencing vertex 65535 must survive WebGL restart.
  let compact;
  for (const count of [65535, 65536]) {
    const vertices = new Float32Array(count * 12);
    for (const [i, x, y] of [[0, -.7, -.7], [1, .7, -.7], [count-1, 0, .7]]) {
      vertices.set([x,y,0, 0,0,1, 0,0, 1,1,1,1], i*12);
    }
    viewer.upload(JSON.stringify({ geometries: [{vertex_count:count, index_count:3}],
      instances: [{geometry:0,material:0}], materials: [{unlit:true}], textures: [] }),
      vertices, new Uint32Array([0,1,count-1]), new Uint8Array(), root);
    const pixels = frame(0, false);
    if (pixels[4 * (width * (height / 2) + width / 2)] < 160) throw Error('Missing indexed triangle');
    if (compact && delta(compact, pixels).changed !== 0) throw Error('Index width changed pixels');
    compact = pixels;
  }
  viewer.free();
  return results;
}

for (const mode of process.argv[2] ? [process.argv[2]] : ['webgpu', 'webgl2']) {
  assert.ok(['webgpu', 'webgl2'].includes(mode), 'Expected webgpu or webgl2');
  const args = ['--enable-unsafe-swiftshader', '--use-angle=swiftshader', '--ignore-gpu-blocklist',
    '--disable-dev-shm-usage'];
  if (mode === 'webgpu') args.push('--enable-unsafe-webgpu', '--enable-features=Vulkan', '--use-vulkan=swiftshader');
  else args.push('--disable-webgpu');
  const browser = await chromium.launch({
    executablePath: process.env.CHROMIUM_PATH || process.env.PLAYWRIGHT_CHROMIUM_EXECUTABLE_PATH, args,
  });
  try {
    const page = await browser.newPage({ viewport: { width: 220, height: 220 }, offline: true, serviceWorkers: 'block' });
    const errors = [];
    page.on('pageerror', e => errors.push(e.message));
    page.on('console', m => {
      if (m.type() === 'error' || /validation error|invalid shader|invalid pipeline/i.test(m.text())) {
        errors.push(m.text().slice(0, 400));
      }
    });
    await page.route('**/*', route => {
      const url = new URL(route.request().url());
      const file = files.get(url.pathname);
      if (url.origin !== 'https://komyo.test' || !file) {
        errors.push('Unexpected request outside the fixture file map');
        return route.abort();
      }
      return route.fulfill({ contentType: file[0], body: file[1] });
    });
    if (mode === 'webgl2') await page.addInitScript(() => { delete Navigator.prototype.gpu; });
    await page.goto('https://komyo.test/');
    const results = await page.evaluate(exercise);
    assert.deepEqual(errors, [], 'Browser errors');
    for (const { name, style, stats, rejected, motion, afterError, restored, parity } of results) {
      const label = [mode, name, style].join(' ');
      console.log(JSON.stringify({ label, paletteBytes: stats.paletteBytes, motion, parity }));
      assert.match(stats.backend, mode === 'webgpu' ? /webgpu/i : /gl/i);
      assert.equal(stats.paletteBytes, name === 'smooth' ? 128 : 0, label);
      assert.equal(stats.triangles, 2, label);
      assert.ok(motion.right > 100 && motion.left === 0, label + ' expected movement only on the right');
      assert.ok(rejected && afterError === 0, label + ' invalid pose changed pixels');
      assert.equal(restored, 0, label + ' rest pose did not restore pixels');
      assert.ok(parity < 20, label + ' GPU skin differs from CPU reference');
    }
  } finally { await browser.close(); }
}
