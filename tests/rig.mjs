// Optional local smoke test. Needs built web/pkg and a GLB with a VRM head bone.
// CHROMIUM_PATH=/path/to/chromium node tests/rig.mjs [webgpu|webgl2] first.glb [second.glb]
// No server, uploads or saved images. Two inputs also exercise a shared World.
// The pair should be meter-scale avatars standing near their local origin.
import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import { chromium } from 'playwright';

const models = process.argv.slice(2);
const mode = ['webgpu', 'webgl2'].includes(models[0]) ? models.shift() : 'webgpu';
assert.ok(models.length >= 1 && models.length <= 2 && models.every(p => /\.glb$/i.test(p)),
  'Usage: node tests/rig.mjs [webgpu|webgl2] first.glb [second.glb]');

const origin = 'https://komyo.test';
const files = new Map([
  [origin + '/', {
    contentType: 'text/html',
    body: '<!doctype html><link rel="icon" href="data:,"><style>body{margin:0}canvas{display:block}</style><canvas width="640" height="640"></canvas>',
  }],
  [origin + '/komyo.js', { contentType: 'text/javascript', body: await readFile('web/pkg/komyo.js') }],
  [origin + '/komyo_bg.wasm', { contentType: 'application/wasm', body: await readFile('web/pkg/komyo_bg.wasm') }],
]);
for (const [index, path] of models.entries()) {
  const body = await readFile(path);
  assert.equal(body.toString('ascii', 0, 4), 'glTF', 'Expected a binary glTF file');
  files.set(origin + '/model-' + index, { contentType: 'model/gltf-binary', body });
}

async function setup(backend) {
  const { default: init, Viewer, World } = await import('/komyo.js');
  await init();
  const canvas = document.querySelector('canvas');
  const viewer = await Viewer.create(canvas);
  viewer.resize(canvas.width, canvas.height);
  const root = x => new Float32Array([1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, x, 0, 0, 1]);
  function prepare(json, id) {
    const { names, rotations, humanoid } = JSON.parse(json);
    if (!Array.isArray(names) || !names.every(name => typeof name === 'string') ||
        !Array.isArray(rotations) || rotations.length !== 4 * names.length || !rotations.every(Number.isFinite)) {
      throw new Error('Invalid rest pose metadata');
    }
    const head = humanoid.head;
    if (!Number.isInteger(head) || head < 0 || head >= names.length) throw new Error('Missing head bone');
    const rest = Float32Array.from(rotations);
    const turned = rest.slice();
    // Compose the authored local rotation with 60 degrees around local Y.
    const [x, y, z, w] = rest.subarray(head * 4, head * 4 + 4);
    const c = Math.cos(Math.PI / 6), s = Math.sin(Math.PI / 6);
    turned.set([c * x - s * z, c * y + s * w, c * z + s * x, c * w - s * y], head * 4);
    return { id, rest, turned, head, info: { nodes: names.length, bones: Object.keys(humanoid).length, head } };
  }

  let actors;
  globalThis.loadRigs = async indices => {
    const world = indices.length === 2 ? new World() : null;
    actors = [];
    for (const index of indices) {
      const bytes = new Uint8Array(await (await fetch('/model-' + index)).arrayBuffer());
      if (world) {
        const id = world.addGlb(bytes, root(index === 0 ? -1 : 1), true);
        actors.push(prepare(world.rigInfo(id), id));
      } else actors.push(prepare(viewer.loadRig(bytes)));
    }
    if (world) {
      if (actors[0].id === actors[1].id) throw new Error('Duplicate actor ID');
      viewer.mount(world);
    }
    return actors.map(actor => actor.info);
  };

  globalThis.drawPose = async stage => {
    const { id, head, rest, turned } = actors.at(-1);
    const pose = rotations => id === undefined ? viewer.setPose(rotations) : viewer.poseActor(id, rotations);
    if (stage === 'turn') pose(turned);
    if (stage === 'move') viewer.moveActor(actors[0].id, root(-0.74));
    if (stage === 'invalid') {
      // Neither a truncated array nor a zero quaternion may alter the current frame.
      const bad = rest.slice();
      bad.fill(0, head * 4, head * 4 + 4);
      for (const invalid of [rest.subarray(4), bad]) {
        try { pose(invalid); } catch { continue; }
        throw new Error('Invalid pose accepted');
      }
    }
    if (stage === 'restore') {
      if (actors.length === 2) viewer.moveActor(actors[0].id, root(-1));
      pose(rest);
    }
    viewer.draw(0, 0, 1, 0, 0, false);
    const stats = JSON.parse(viewer.stats());
    if (backend === 'webgpu') {
      await canvas.getContext('webgpu').getConfiguration().device.queue.onSubmittedWorkDone();
    } else canvas.getContext('webgl2').finish();
    await new Promise(done => requestAnimationFrame(() => requestAnimationFrame(() => done())));
    return { ...stats, warnings: stats.warnings.length };
  };
  globalThis.releaseViewer = () => viewer.free();
}

// Compare the composited pixels, independent of the PNG encoder's metadata.
async function compare({ encoded, stage }) {
  const data = Uint8Array.from(atob(encoded), c => c.charCodeAt(0));
  const image = await createImageBitmap(new Blob([data], { type: 'image/png' }));
  const { width, height } = image;
  const ctx = new OffscreenCanvas(width, height).getContext('2d');
  ctx.drawImage(image, 0, 0);
  image.close();
  const pixels = ctx.getImageData(0, 0, width, height).data;
  if (stage === 'rest') globalThis.restPixels = pixels;
  if (stage === 'turn') globalThis.turnedPixels = pixels;
  const source = stage === 'invalid' || stage === 'move' ? globalThis.turnedPixels : globalThis.restPixels;
  let changed = 0, left = 0, right = 0;
  for (let i = 0; i < pixels.length; i += 4) {
    const difference = Math.max(Math.abs(pixels[i] - source[i]),
      Math.abs(pixels[i + 1] - source[i + 1]), Math.abs(pixels[i + 2] - source[i + 2]));
    if (difference > 0) changed++;
    if (difference > 12) {
      if ((i / 4) % width < width / 2) left++;
      else right++;
    }
  }
  return { changed, visible: left + right, left, right };
}

const args = ['--enable-unsafe-swiftshader', '--use-angle=swiftshader', '--ignore-gpu-blocklist',
  '--disable-dev-shm-usage'];
if (mode === 'webgpu') args.push('--enable-unsafe-webgpu', '--enable-features=Vulkan', '--use-vulkan=swiftshader');
else args.push('--disable-webgpu');
const browser = await chromium.launch({
  executablePath: process.env.CHROMIUM_PATH || process.env.PLAYWRIGHT_CHROMIUM_EXECUTABLE_PATH,
  args,
});
try {
  const page = await browser.newPage({ viewport: { width: 640, height: 640 }, offline: true, serviceWorkers: 'block' });
  const errors = [];
  await page.route('**/*', route => {
    const file = files.get(route.request().url());
    if (file) return route.fulfill(file);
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
  await page.evaluate(setup, mode);
  const cases = models.map((_, i) => [i]);
  if (models.length === 2) cases.push([0, 1]);
  const singles = [];
  for (const indices of cases) {
    const rigs = await page.evaluate(ids => globalThis.loadRigs(ids), indices);
    const pair = indices.length === 2;
    if (pair) assert.deepEqual(rigs, singles.map(s => s.rig), 'World changed the rig metadata');
    let initial, yawPixels, translationPixels;
    for (const stage of ['rest', 'turn', 'invalid', ...(pair ? ['move'] : []), 'restore']) {
      const stats = await page.evaluate(s => globalThis.drawPose(s), stage);
      assert.match(stats.backend, mode === 'webgpu' ? /webgpu/i : /gl/i);
      assert.ok(stats.instances > 0 && stats.draws > 0 && stats.triangles > 0, 'Empty rig');
      if (stage === 'rest') {
        initial = stats;
        if (pair) {
          for (const key of ['instances', 'geometries', 'materials', 'triangles']) {
            assert.equal(stats[key], singles[0].stats[key] + singles[1].stats[key], 'World ' + key);
          }
        } else singles.push({ rig: rigs[0], stats });
      }
      const png = await page.screenshot({ timeout: 60000 });
      const { changed, visible, left, right } = await page.evaluate(compare, { encoded: png.toString('base64'), stage });
      if (stage === 'turn') {
        yawPixels = visible;
        assert.ok(visible > 100, 'Head yaw produced no visible movement');
        if (pair) assert.ok(right > left, 'Expected the right actor to turn its head');
      } else if (stage === 'move') {
        translationPixels = visible;
        assert.ok(left > 100 && left > right, 'Expected the left actor to move');
      } else if (stage === 'invalid') assert.equal(changed, 0, 'Rejected pose changed the rendered pose');
      else if (stage === 'restore') {
        assert.equal(changed, 0, 'Rest pose did not match the initial frame');
        assert.deepEqual(stats, initial);
      }
    }
    console.log(JSON.stringify({ indices, rigs, stats: initial, yawPixels, translationPixels, restored: true }));
  }
  await page.evaluate(() => globalThis.releaseViewer());
  assert.deepEqual(errors, [], 'Browser errors');
} finally { await browser.close(); }
