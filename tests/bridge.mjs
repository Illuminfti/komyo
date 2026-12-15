// End-to-end migration test. All requests are intercepted from local files.
// CHROMIUM_PATH=/path/to/chromium node tests/bridge.mjs [webgpu|webgl2]
import assert from 'node:assert/strict';
import { mkdir, readFile } from 'node:fs/promises';
import { chromium } from 'playwright';

const mode = process.argv[2] ?? 'webgpu';
assert.ok(['webgpu', 'webgl2'].includes(mode), 'Expected webgpu or webgl2');
const files = new Map([
  ['/three.js', 'node_modules/three/build/three.module.js'],
  ['/adapter.js', 'web/three-adapter.js'],
  ['/pkg/komyo.js', 'web/pkg/komyo.js'],
  ['/pkg/komyo_bg.wasm', 'web/pkg/komyo_bg.wasm'],
]);
const origin = 'https://komyo.test';
const resources = new Map();
for (const [url, file] of files) resources.set(origin + url, {
  contentType: file.endsWith('.wasm') ? 'application/wasm' : 'text/javascript',
  body: await readFile(file),
});
resources.set(origin + '/', {
  contentType: 'text/html',
  body: '<!doctype html><link rel="icon" href="data:,"><style>body{margin:0}canvas{display:block}</style><canvas width="720" height="480"></canvas>',
});
await mkdir('target/qa', { recursive: true });

async function setup() {
  const { importThree } = await import('/adapter.js');
  const { default: init, Viewer } = await import('/pkg/komyo.js');
  await init();
  const canvas = document.querySelector('canvas');
  const viewer = await Viewer.create(canvas);
  viewer.resize(canvas.width, canvas.height);

  const T = await import('/three.js');
  const root = new T.Scene();
  const top = new T.Group();
  top.position.y = 0.53;
  root.add(top);

  // The cutout comes from the texture alone. Dropping its alpha fills each hole,
  // while dropping the texture altogether turns the white material solid white.
  const data = new Uint8Array(8 * 8 * 4);
  for (let y = 0; y < 8; y++) {
    for (let x = 0; x < 8; x++) {
      const cutout = x >= 2 && x < 6 && y >= 2 && y < 6;
      data.set([255, 0, 0, cutout ? 0 : 255], (8 * y + x) * 4);
    }
  }
  const map = new T.DataTexture(data, 8, 8);
  map.colorSpace = T.SRGBColorSpace;
  map.needsUpdate = true;
  const red = new T.MeshBasicMaterial({ map, alphaTest: 0.5, side: T.DoubleSide });
  const tile = new T.PlaneGeometry(0.7, 0.7);
  const copies = new T.InstancedMesh(tile, red, 2);
  copies.setMatrixAt(0, new T.Matrix4().makeTranslation(-1.05, 0, 0));
  copies.setMatrixAt(1, new T.Matrix4().identity());
  const shared = new T.Mesh(tile, red);
  shared.position.x = 1.05;
  top.add(copies, shared);

  // A distinct material with equal values keeps a separate handle. All four
  // cutouts share geometry. One extra invisible mesh must contribute no draws.
  const clone = new T.Mesh(tile, red.clone());
  clone.position.y = -0.53;
  const hidden = new T.Mesh(tile, red.clone());
  hidden.visible = false;
  const blue = new T.Mesh(tile, new T.MeshBasicMaterial({
    color: 0x0000ff, transparent: true, opacity: 0.25, side: T.DoubleSide,
  }));
  blue.position.set(1.05, -0.53, 0);
  root.add(clone, hidden, blue);

  const skin = tile.clone();
  const weights = new Float32Array(16);
  for (let i = 0; i < 16; i += 4) weights[i] = 1;
  skin.setAttribute('skinIndex', new T.Uint16BufferAttribute(new Uint16Array(16), 4));
  skin.setAttribute('skinWeight', new T.Float32BufferAttribute(weights, 4));
  const actor = new T.SkinnedMesh(skin, new T.MeshBasicMaterial({ color: 0x00ff00, side: T.DoubleSide }));
  actor.position.set(-1.05, -0.53, 0);
  const bone = new T.Bone();
  actor.add(bone);
  actor.bind(new T.Skeleton([bone]));
  root.add(actor);

  const bridge = importThree(viewer, root);
  // Keep the initial fit and camera fixed to isolate changes made by sync().
  globalThis.step = stage => {
    if (stage === 'instance') copies.setMatrixAt(1, new T.Matrix4().makeTranslation(0.24, 0, 0));
    if (stage === 'parent') top.position.y -= 0.13;
    if (stage === 'bone') bone.position.x += 0.3;
    // Handle zero belongs to the first imported material. Recolor all three
    // subscribers, including the ordinary Mesh, but leave its clone untouched.
    if (stage === 'material') viewer.setMaterial(0, JSON.stringify({
      base_color: [0, 1, 1, 1], unlit: true, double_sided: true,
    }));
    if (stage !== 'initial') bridge.sync();
    viewer.draw(0, 0, 1, 0, 0, false);
    return JSON.parse(viewer.stats());
  };
  globalThis.releaseViewer = () => viewer.free();
  return bridge.warnings;
}

// Measure the browser's composited output rather than the upload payload.
async function measure(encoded) {
  const bytes = Uint8Array.from(atob(encoded), c => c.charCodeAt(0));
  const bitmap = await createImageBitmap(new Blob([bytes], { type: 'image/png' }));
  const { width, height } = bitmap;
  const ctx = new OffscreenCanvas(width, height).getContext('2d');
  ctx.drawImage(bitmap, 0, 0);
  bitmap.close();
  const data = ctx.getImageData(0, 0, width, height).data;
  const red = (x, y) => {
    const i = (y * width + x) * 4;
    return data[i] > 170 && data[i + 1] < 80 && data[i + 2] < 80;
  };
  let top = height, bottom = 0, green = 0, sumX = 0, blue = 0, maxBlue = 0;
  let lowerRed = 0, cyan = 0;
  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      const i = (y * width + x) * 4;
      if (y < height / 2 && red(x, y)) {
        top = Math.min(top, y);
        bottom = Math.max(bottom, y);
      }
      if (y >= height / 2 && red(x, y)) lowerRed++;
      if (y < height / 2 && data[i] < 80 && data[i + 1] > 170 && data[i + 2] > 170) cyan++;
      if (data[i + 1] > 170 && data[i] < 80 && data[i + 2] < 80) {
        green++;
        sumX += x;
      }
      if (data[i + 2] > 80 && data[i] < 80 && data[i + 1] < 80) {
        blue++;
        maxBlue = Math.max(maxBlue, data[i + 2]);
      }
    }
  }
  // The top row contains three red squares. A line through the three holes
  // must cross six red bands, even after moving the containing group.
  const row = Math.round((top + bottom) / 2);
  const bands = [];
  for (let x = 0; x < width; x++) {
    if (!red(x, row)) continue;
    const start = x;
    while (x < width && red(x, row)) x++;
    if (x - start >= 4) bands.push((start + x) / 2);
  }
  return { row, bands, green, greenX: sumX / green, blue, maxBlue, lowerRed, cyan };
}

const args = ['--enable-unsafe-swiftshader', '--use-angle=swiftshader', '--ignore-gpu-blocklist',
  '--disable-dev-shm-usage'];
if (mode === 'webgpu') args.push('--enable-unsafe-webgpu', '--enable-features=Vulkan', '--use-vulkan=swiftshader');
else args.push('--disable-webgpu');
const browser = await chromium.launch({
  executablePath: process.env.CHROMIUM_PATH || process.env.PLAYWRIGHT_CHROMIUM_EXECUTABLE_PATH,
  args,
});
const errors = [];
try {
  const page = await browser.newPage({ viewport: { width: 720, height: 480 }, serviceWorkers: 'block' });
  await page.route('**/*', route => {
    const url = route.request().url();
    if (resources.has(url)) return route.fulfill(resources.get(url));
    errors.push('Unexpected request outside the fixture file map');
    return route.abort();
  });
  page.on('pageerror', e => errors.push(e.message));
  page.on('console', m => {
    if (m.type() === 'error' || /validation error|invalid shader|invalid pipeline/i.test(m.text())) {
      errors.push(m.text().slice(0, 400));
    }
  });
  if (mode === 'webgl2') await page.addInitScript(() => { delete Navigator.prototype.gpu; });
  await page.goto(origin + '/');
  const warnings = await page.evaluate(setup);
  assert.deepEqual(warnings, [], 'Unexpected import warnings for GPU-skinned scene');
  assert.ok(!warnings.some(w => w.includes('texture')), 'Texture import failed');
  const samples = {};
  for (const stage of ['initial', 'instance', 'parent', 'bone', 'material']) {
    const stats = await page.evaluate(stage => globalThis.step(stage), stage);
    assert.match(stats.backend, mode === 'webgpu' ? /webgpu/i : /gl/i);
    assert.equal(stats.instances, 6);
    assert.equal(stats.geometries, 2);
    assert.equal(stats.materials, 4);
    assert.equal(stats.draws, 4);
    assert.equal(stats.triangles, 12);
    await page.evaluate(async backend => {
      const canvas = document.querySelector('canvas');
      if (backend === 'webgpu') {
        await canvas.getContext('webgpu').getConfiguration().device.queue.onSubmittedWorkDone();
      } else canvas.getContext('webgl2').finish();
      await new Promise(done => requestAnimationFrame(() => requestAnimationFrame(() => done())));
    }, mode);
    const path = 'target/qa/bridge-' + mode + '-' + stage + '.png';
    const png = await page.screenshot({ path, timeout: 60000 });
    const pixels = await page.evaluate(measure, png.toString('base64'));
    samples[stage] = pixels;
    console.log(JSON.stringify({ stage, stats, pixels }));
    assert.equal(pixels.bands.length, stage === 'material' ? 0 : 6, 'Unexpected textured cutout count');
    assert.ok(pixels.green > 1000, 'Skinned mesh is missing');
    assert.ok(pixels.blue > 1000 && pixels.maxBlue < 190, 'Transparent mesh missing or opaque');
  }
  const { initial, instance, parent, bone, material } = samples;
  assert.ok(instance.bands[2] - initial.bands[2] > 10, 'Instance did not move');
  assert.deepEqual(instance.bands.slice(0, 2), initial.bands.slice(0, 2));
  assert.deepEqual(instance.bands.slice(4), initial.bands.slice(4));
  assert.ok(parent.row - instance.row > 10, 'Parent motion missing');
  assert.ok(Math.abs(parent.greenX - initial.greenX) < 1, 'Unrelated actor moved');
  assert.ok(bone.greenX - parent.greenX > 10, 'Skinned position update missing');
  assert.deepEqual(bone.bands, parent.bands);
  assert.ok(material.cyan > 5000 && bone.cyan === 0, 'Shared material edit did not render');
  assert.ok(initial.lowerRed > 1000 && material.lowerRed === bone.lowerRed,
    'Shared edit leaked into an independently authored material');
  await page.evaluate(() => globalThis.releaseViewer());
  if (mode === 'webgl2') {
    const vaoPage = await browser.newPage({ viewport: { width: 128, height: 128 }, serviceWorkers: 'block' });
    try {
      await vaoPage.route('**/*', route => {
        const url = route.request().url();
        if (resources.has(url)) return route.fulfill(resources.get(url));
        errors.push('Unexpected request outside the fixture file map');
        return route.abort();
      });
      vaoPage.on('pageerror', e => errors.push(e.message));
      vaoPage.on('console', m => {
        if (m.type() === 'error' || /validation error|invalid shader|invalid pipeline/i.test(m.text())) {
          errors.push(m.text().slice(0, 400));
        }
      });
      await vaoPage.addInitScript(() => {
        delete Navigator.prototype.gpu;
        const P = WebGL2RenderingContext.prototype;
        const vaoState = new WeakMap();
        const glVao = new WeakMap();
        window.__VAO_STATS__ = { created: 0, iboClobbers: 0, poseUpdates: 0 };
        const wrap = (n, fn) => { const o = P[n]; P[n] = function(...a) { return fn(this, o, ...a); }; };
        wrap('createVertexArray', (gl, o) => {
          const v = o.call(gl);
          vaoState.set(v, { ibo: null, a4Off: undefined });
          window.__VAO_STATS__.created++;
          return v;
        });
        wrap('bindVertexArray', (gl, o, v) => { glVao.set(gl, v); return o.call(gl, v); });
        wrap('bindBuffer', (gl, o, t, b) => {
          if (t === 0x8893) {
            const v = glVao.get(gl);
            if (v && vaoState.has(v)) {
              const st = vaoState.get(v);
              if (st.ibo !== null && st.ibo !== b) window.__VAO_STATS__.iboClobbers++;
              st.ibo = b;
            }
          }
          return o.call(gl, t, b);
        });
        wrap('vertexAttribPointer', (gl, o, loc, s, t, n, str, off) => {
          if (loc === 4) {
            const v = glVao.get(gl);
            if (v && vaoState.has(v)) {
              const st = vaoState.get(v);
              if (st.a4Off !== undefined && st.a4Off !== off) window.__VAO_STATS__.poseUpdates++;
              st.a4Off = off;
            }
          }
          return o.call(gl, loc, s, t, n, str, off);
        });
      });
      await vaoPage.goto(origin + '/');
      const vaoRes = await vaoPage.evaluate(async () => {
        const { default: init, Viewer } = await import('/pkg/komyo.js');
        await init();
        const canvas = document.querySelector('canvas');
        canvas.width = 128;
        canvas.height = 128;
        const gl = canvas.getContext('webgl2', { antialias: false, depth: true, preserveDrawingBuffer: true });
        const viewer = await Viewer.create(canvas);
        viewer.resize(128, 128);
        const quadVerts = (x0, y0, x1, y1, z) => new Float32Array([
          x0, y0, z,  0, 0, 1,  0, 0,  1, 1, 1, 1,
          x1, y0, z,  0, 0, 1,  1, 0,  1, 1, 1, 1,
          x1, y1, z,  0, 0, 1,  1, 1,  1, 1, 1, 1,
          x0, y1, z,  0, 0, 1,  0, 1,  1, 1, 1, 1,
        ]);
        const v0 = new Float32Array(6 * 12);
        const q0 = quadVerts(-5, -5, -4, -4, -1);
        v0.set(q0, 0);
        v0.set(q0.subarray(0, 2 * 12), 4 * 12);
        const v1 = quadVerts(-1, -1, 1, 1, 0);
        const verts = new Float32Array(v0.length + v1.length);
        verts.set(v0, 0);
        verts.set(v1, v0.length);
        const inds = new Uint32Array([0, 1, 2, 0, 2, 3, 0, 1, 2, 0, 2, 3]);
        const mats = new Float32Array([
          1,0,0,0, 0,1,0,0, 0,0,1,0, 0,0,0,1,
          1,0,0,0, 0,1,0,0, 0,0,1,0, 0,0,0,1,
        ]);
        viewer.upload(JSON.stringify({
          materials: [
            { name: 'dyn_city', base_color: [0.9, 0.1, 0.1, 1], metallic: 0, roughness: 1, emissive: [0, 0, 0], unlit: true, double_sided: true, cull_mode: 'none' },
            { name: 'cutaway', base_color: [0.1, 0.9, 0.2, 1], metallic: 0, roughness: 1, emissive: [0, 0, 0], unlit: true, double_sided: true, cull_mode: 'none' },
          ],
          geometries: [
            { vertex_count: 6, index_count: 6 },
            { vertex_count: 4, index_count: 6 },
          ],
          instances: [
            { geometry: 0, material: 0 },
            { geometry: 1, material: 1 },
          ],
          textures: [],
        }), verts, inds, new Uint8Array(0), mats);
        const px = new Uint8Array(4);
        const view = [1,0,0,0, 0,1,0,0, 0,0,-0.01,0, 0,0,0.5,1,  0, 0, 3];
        let badCount = 0;
        let firstBad = null;
        for (let f = 0; f < 80; f++) {
          const dynIdx = (f & 1) ? new Uint32Array([2, 3, 4, 2, 4, 5]) : new Uint32Array([0, 1, 2, 0, 2, 3]);
          viewer.updateGeometryIndices(0, dynIdx, 0);
          for (let p = 0; p < 2; p++) {
            viewer.renderGraph(JSON.stringify({
              op: 'render_pass', target: null, clear_color: [0.95, 0.65, 0.45, 1], clear_depth: 1, clear_stencil: null,
              layer_mask: 1, view, seconds: f * 0.016, output_srgb: true,
            }));
          }
          gl.bindFramebuffer(gl.FRAMEBUFFER, null);
          gl.readPixels(64, 64, 1, 1, gl.RGBA, gl.UNSIGNED_BYTE, px);
          const err = gl.getError();
          if (px[1] <= px[0] + 40 || err !== 0) {
            badCount++;
            if (!firstBad) firstBad = { f, rgba: Array.from(px), err };
          }
        }
        viewer.free();
        return { badCount, firstBad, vaoStats: window.__VAO_STATS__ };
      });
      console.log(JSON.stringify({ stage: 'vao-ibo-ring', ...vaoRes }));
      assert.equal(vaoRes.badCount, 0, 'Dynamic index updates clobbered unrelated mesh VAO: ' + JSON.stringify(vaoRes.firstBad));
      assert.equal(vaoRes.vaoStats.iboClobbers, 0, 'updateGeometryIndices overwrote a bound VAO ELEMENT_ARRAY_BUFFER');
      assert.equal(vaoRes.vaoStats.poseUpdates, 0, 'Fixed 8-slot poses_vbo ring must not thrash cached VAO offsets');
      assert.ok(vaoRes.vaoStats.created <= 24, `Expected bounded <= 24 VAOs across 160 draws, got ${vaoRes.vaoStats.created}`);
    } finally {
      await vaoPage.close();
    }
  }
  assert.deepEqual(errors, [], 'Browser errors');
} catch (error) {
  if (errors.length) console.error(errors);
  throw error;
} finally {
  await browser.close();
}
