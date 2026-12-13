// After npm ci, a Playwright Chromium install and scripts/build-web.sh:
// node tools/compare.mjs   (or set CHROMIUM_PATH to an installed Chrome)
// This compares CPU submission for a static scene, not FPS or GPU time.
import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import { chromium } from 'playwright';

const origin = 'https://komyo.test';
const files = new Map();
for (const [url, path] of [
  ['/three.js', '../node_modules/three/build/three.module.js'],
  ['/adapter.js', '../web/three-adapter.js'],
  ['/pkg/komyo.js', '../web/pkg/komyo.js'],
  ['/pkg/komyo_bg.wasm', '../web/pkg/komyo_bg.wasm'],
]) {
  files.set(origin + url, {
    contentType: path.endsWith('.wasm') ? 'application/wasm' : 'text/javascript',
    body: await readFile(new URL(path, import.meta.url)),
  });
}
files.set(origin + '/', {
  contentType: 'text/html',
  headers: { 'Cross-Origin-Opener-Policy': 'same-origin', 'Cross-Origin-Embedder-Policy': 'require-corp' },
  body: '<!doctype html><link rel="icon" href="data:,"><canvas></canvas><canvas></canvas>',
});

async function compare() {
  const T = await import('/three.js');
  const { importThree, cameraView } = await import('/adapter.js');
  const { default: init, Viewer } = await import('/pkg/komyo.js');
  await init();
  const side = 20, count = side * side, cell = 16, size = side * cell;
  const [a, b] = document.querySelectorAll('canvas');
  for (const canvas of [a, b]) canvas.width = canvas.height = size;
  const renderer = new T.WebGLRenderer({ canvas: a, antialias: true });
  const viewer = await Viewer.create(b);
  const three = renderer.getContext(), komyo = b.getContext('webgl2');
  const camera = new T.OrthographicCamera(-side / 2, side / 2, side / 2, -side / 2, 1, 50);
  camera.position.z = 25;
  const scene = new T.Scene(), instanced = new T.Scene();
  const box = new T.BoxGeometry(0.7, 0.7, 0.7);
  const green = new T.MeshBasicMaterial({ color: 0x00ff00 });
  const batch = new T.InstancedMesh(box, green, count);
  instanced.add(batch);
  for (let i = 0; i < count; i++) {
    const mesh = new T.Mesh(box, green);
    const start = (1 - side) / 2;
    mesh.position.set(start + i % side, start + Math.floor(i / side), 0);
    mesh.updateMatrix();
    scene.add(mesh);
    batch.setMatrixAt(i, mesh.matrix);
  }
  batch.instanceMatrix.needsUpdate = true;
  const bridge = importThree(viewer, scene);
  if (bridge.warnings.length) throw Error(bridge.warnings.join('; '));
  const view = new Float32Array(19);
  const draw = () => viewer.drawCamera(cameraView(camera, view), 0, 0, false);
  const cases = [
    { name: 'Three Mesh', gl: three, submit: () => renderer.render(scene, camera) },
    { name: 'Three InstancedMesh', gl: three, submit: () => renderer.render(instanced, camera) },
    { name: 'Kōmyō resident', gl: komyo, submit: draw },
    { name: 'Kōmyō full sync', gl: komyo, submit: () => { bridge.sync(); draw(); } },
  ];

  // Synchronous readback after the timer drains the previous submission before
  // the next sample. Restore the renderer's read framebuffer before returning.
  const pixel = new Uint8Array(4);
  function read(gl, width = 1, out = pixel) {
    const saved = gl.getParameter(gl.READ_FRAMEBUFFER_BINDING);
    gl.bindFramebuffer(gl.READ_FRAMEBUFFER, null);
    gl.readPixels(0, 0, width, width, gl.RGBA, gl.UNSIGNED_BYTE, out);
    gl.bindFramebuffer(gl.READ_FRAMEBUFFER, saved);
    if (gl.getError() !== gl.NO_ERROR || gl.isContextLost()) throw Error('WebGL readback failed');
  }

  const warmup = 8, samples = 24;
  const times = cases.map(() => []);
  for (let round = 0; round < warmup + samples; round++) {
    for (let j = 0; j < cases.length; j++) {
      const i = (j + round) % cases.length; // rotate which renderer goes first
      const { submit, gl } = cases[i];
      const start = performance.now();
      submit();
      const elapsed = performance.now() - start;
      read(gl);
      if (round >= warmup) times[i].push(elapsed);
    }
  }

  // Count actual WebGL calls on a separate untimed frame. The engine's scene
  // count excludes shadow geometry and the fullscreen post-processing draw.
  function inspect({ name, gl, submit }) {
    const methods = ['drawElements', 'drawElementsInstanced', 'drawArrays', 'drawArraysInstanced'];
    const calls = {};
    for (const key of methods) {
      const original = gl[key];
      gl[key] = (...args) => {
        calls[key] = (calls[key] || 0) + 1;
        return original.apply(gl, args);
      };
    }
    try { submit(); } finally { for (const key of methods) delete gl[key]; }
    const stats = gl === three ? renderer.info.render : JSON.parse(viewer.stats());
    const pixels = new Uint8Array(size * size * 4);
    read(gl, size, pixels);
    // Verify every box and the gap beside it instead of relying on object counts.
    const filled = offset => pixels[offset + 1] > Math.max(pixels[offset], pixels[offset + 2]) + 80;
    let visible = 0;
    for (let y = cell / 2; y < size; y += cell) {
      for (let x = 0; x < size; x += cell) {
        const edge = (y * size + x) * 4;
        if (filled(edge + cell * 2) && !filled(edge)) visible++;
      }
    }
    return { name, visible, triangles: stats.triangles, sceneDraws: stats.calls ?? stats.draws,
      allWebGLDraws: Object.values(calls).reduce((sum, n) => sum + n, 0), calls };
  }

  const draws = cases.map(inspect);
  const cpuSubmitMs = times.map((values, i) => {
    values.sort((a, b) => a - b);
    const percentile = p => Number(values[Math.ceil(p * values.length) - 1].toFixed(3));
    return { name: cases[i].name, p50: percentile(0.5), p95: percentile(0.95) };
  });
  const devices = [three, komyo].map(gl => {
    const ext = gl.getExtension('WEBGL_debug_renderer_info');
    return ext ? gl.getParameter(ext.UNMASKED_RENDERER_WEBGL) : gl.getParameter(gl.RENDERER);
  });
  const threeSamples = three.getParameter(three.SAMPLES);
  const backend = JSON.parse(viewer.stats()).backend;
  batch.dispose();
  green.dispose();
  box.dispose();
  renderer.dispose();
  viewer.free();
  return { threeRevision: T.REVISION, backend, devices, size, count, warmup, samples,
    threeSamples, highResolutionTimer: crossOriginIsolated, draws, cpuSubmitMs };
}

const browser = await chromium.launch({
  executablePath: process.env.CHROMIUM_PATH || process.env.PLAYWRIGHT_CHROMIUM_EXECUTABLE_PATH,
  args: ['--disable-webgpu', '--enable-unsafe-swiftshader', '--use-angle=swiftshader',
    '--ignore-gpu-blocklist', '--disable-dev-shm-usage'],
});
try {
  const page = await browser.newPage({ serviceWorkers: 'block' });
  const errors = [];
  page.on('pageerror', e => errors.push(e.message));
  page.on('console', m => { if (m.type() === 'error') errors.push(m.text()); });
  await page.route('**/*', route => {
    const local = files.get(route.request().url());
    if (local) return route.fulfill(local);
    errors.push('Request outside the local fixture');
    return route.abort();
  });
  await page.addInitScript(() => { delete Navigator.prototype.gpu; });
  await page.goto(origin);
  const result = await page.evaluate(compare);
  assert.deepEqual(errors, []);
  assert.match(result.backend, /gl/i);
  for (const device of result.devices) assert.match(device, /swiftshader/i);
  for (const row of result.draws) {
    assert.equal(row.visible, result.count, row.name + ' visibility');
    assert.equal(row.triangles, result.count * 12, row.name + ' triangles');
    assert.ok(row.sceneDraws > 0 && row.allWebGLDraws >= row.sceneDraws, row.name + ' draw counters');
  }
  console.log(JSON.stringify({ chromium: browser.version(), ...result, notes: [
    'Static shared unlit cubes, one orthographic camera. Scene draws exclude extra passes.',
    'Three uses canvas AA without post. Kōmyō uses 4x scene MSAA, skips shadows on unlit scenes, reuses static draw lists and applies post.',
    'Kōmyō resident includes cameraView and viewer.drawCamera. Full sync also runs bridge.sync on every submission.',
    'CPU submission wall time only. Setup, initial import, warmup, draw instrumentation and readback are excluded. No GPU or FPS measurement.',
  ] }, null, 2));
} finally {
  await browser.close();
}
