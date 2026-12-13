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
  assert.ok(warnings.some(w => w.includes('normals')), 'Missing animated normals warning');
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
  assert.deepEqual(errors, [], 'Browser errors');
} catch (error) {
  if (errors.length) console.error(errors);
  throw error;
} finally {
  await browser.close();
}
