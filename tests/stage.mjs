// End-to-end Playwright test for the agent-first Browser 3D SDK (web/stage.js).
// CHROMIUM_PATH=/path/to/chromium node tests/stage.mjs [webgl2|webgpu]
import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import { chromium } from 'playwright';

// Minimal valid rigged GLB with 1 embedded LINEAR rotation animation (smooth normals -> GPU skinning).
function buildRiggedActorGlb() {
  const chunks = [], bufferViews = [], accessors = [];
  let length = 0;
  function attr(data, type = 'VEC3', withBounds = false) {
    const bytes = Buffer.from(data.buffer, data.byteOffset, data.byteLength);
    const bufferView = bufferViews.length;
    bufferViews.push({ buffer: 0, byteLength: bytes.length, byteOffset: length });
    length += bytes.length;
    chunks.push(bytes);
    const acc = {
      bufferView,
      count: data.length / (type === 'VEC4' ? 4 : type === 'VEC3' ? 3 : 1),
      type,
      componentType: data instanceof Float32Array ? 5126 : 5121,
    };
    if (withBounds && type === 'VEC3') {
      const min = [Infinity, Infinity, Infinity];
      const max = [-Infinity, -Infinity, -Infinity];
      for (let i = 0; i < data.length; i += 3) {
        for (let k = 0; k < 3; k++) {
          if (data[i + k] < min[k]) min[k] = data[i + k];
          if (data[i + k] > max[k]) max[k] = data[i + k];
        }
      }
      acc.min = min;
      acc.max = max;
    }
    return accessors.push(acc) - 1;
  }
  const skin = {
    POSITION: attr(new Float32Array([-0.35, -0.4, 0, 0.35, -0.4, 0, 0.0, 0.55, 0]), 'VEC3', true),
    NORMAL: attr(new Float32Array([0, 0, 1, 0, 0, 1, 0, 0, 1]), 'VEC3'),
    JOINTS_0: attr(new Uint8Array([0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0]), 'VEC4'),
    WEIGHTS_0: attr(new Float32Array([0.75, 0.25, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0]), 'VEC4'),
  };
  const input = attr(new Float32Array([0, 0.5, 1.0]), 'SCALAR');
  const output = attr(new Float32Array([
    0, 0, 0, 1,
    0, 0, Math.SQRT1_2, Math.SQRT1_2,
    0, 0, 0, 1,
  ]), 'VEC4');
  const doc = {
    asset: { version: '2.0' },
    buffers: [{ byteLength: length }],
    bufferViews,
    accessors,
    materials: [{
      name: 'actor_mat',
      pbrMetallicRoughness: { baseColorFactor: [0.1, 0.85, 0.45, 1], metallicFactor: 0.1, roughnessFactor: 0.5 },
      doubleSided: true,
    }],
    meshes: [{ primitives: [{ attributes: skin, material: 0 }] }],
    nodes: [
      { mesh: 0, skin: 0 },
      { name: 'hinge', translation: [0, 0, 0] },
      { name: 'tip', translation: [0, 0.2, 0] },
    ],
    skins: [{ joints: [1, 2] }],
    animations: [{
      name: 'wave',
      channels: [{ sampler: 0, target: { node: 1, path: 'rotation' } }],
      samplers: [{ input, output, interpolation: 'LINEAR' }],
    }],
    scenes: [{ nodes: [0, 1, 2] }],
    scene: 0,
  };
  const json = Buffer.from(JSON.stringify(doc));
  const pad = Buffer.alloc((4 - (json.length % 4)) % 4, 0x20);
  const jsonSize = json.length + pad.length;
  const u32 = (...vals) => Buffer.from(new Uint32Array(vals).buffer);
  return Buffer.concat([
    u32(0x46546c67, 2, 28 + jsonSize + length, jsonSize, 0x4e4f534a),
    json,
    pad,
    u32(length, 0x004e4942),
    ...chunks,
  ]);
}

const origin = 'https://komyo.test';
const files = new Map([
  ['/', ['text/html', '<!doctype html><link rel="icon" href="data:,"><style>body{margin:0}canvas{display:block;width:320px;height:240px}</style><canvas id="stage" width="320" height="240"></canvas>']],
  ['/stage.js', ['text/javascript', await readFile('web/stage.js')]],
  ['/pkg/komyo.js', ['text/javascript', await readFile('web/pkg/komyo.js')]],
  ['/pkg/komyo_bg.wasm', ['application/wasm', await readFile('web/pkg/komyo_bg.wasm')]],
  ['/actor.glb', ['model/gltf-binary', buildRiggedActorGlb()]],
]);

async function runSuite() {
  const { Stage, parseColor } = await import('/stage.js');

  // Verify sRGB -> linear color parsing.
  const orange = parseColor('#ff6633');
  const orangeInt = parseColor(0xff6633);
  const orangeArr = parseColor([1.0, 0.4, 0.2, 0.5]);
  if (Math.abs(orange[0] - orangeInt[0]) > 1e-6 || orange[1] >= 0.4) {
    throw new Error('sRGB to linear conversion failed');
  }
  if (Math.abs(orangeArr[3] - 0.5) > 1e-6) {
    throw new Error('Linear alpha preservation failed');
  }

  // 1. Stage.boot with procedural primitives, hex colors, and presets.
  const stage = await Stage.boot('#stage', {
    light: 'studio',
    entities: [
      { id: 'ground', shape: { type: 'plane', width: 6, depth: 6 }, at: [0, 0, 0], material: 'clay' },
      { id: 'hero', shape: { type: 'box', size: [1, 1, 1] }, at: [0, 0.5, 0], material: { preset: 'gold', color: '#ff6633' } },
      { id: 'orb', shape: { type: 'sphere', radius: 0.35 }, at: [-1.4, 0.5, 0.3], material: 0x33ccff },
      { id: 'pillar', shape: { type: 'cylinder', radiusTop: 0.25, radiusBottom: 0.3, height: 1.0 }, at: [1.4, 0.5, -0.2], material: 'chrome' },
      { id: 'pill', shape: { type: 'capsule', radius: 0.2, height: 0.5 }, at: [0.2, 0.5, 1.3], material: 'emissive' },
      { id: 'ring', shape: { type: 'torus', majorRadius: 0.45, minorRadius: 0.1 }, at: [0, 1.4, 0], material: 'glass' },
    ],
  });

  const bootReport = stage.inspect();
  const bootVerify = stage.verify({
    expectVisible: ['hero', 'orb', 'pillar', 'pill', 'ring'],
    nonBlank: true,
  });

  // Helper to sample canvas pixels right after render.
  const readPixels = () => {
    stage.render();
    const { width, height } = stage.canvas;
    const c = new OffscreenCanvas(width, height);
    const ctx = c.getContext('2d', { willReadFrequently: true });
    ctx.drawImage(stage.canvas, 0, 0);
    return new Uint8ClampedArray(ctx.getImageData(0, 0, width, height).data);
  };
  const diffCount = (a, b) => {
    let changed = 0;
    for (let i = 0; i < a.length; i += 4) {
      if (Math.max(Math.abs(a[i] - b[i]), Math.abs(a[i + 1] - b[i + 1]), Math.abs(a[i + 2] - b[i + 2])) > 6) {
        changed++;
      }
    }
    return changed;
  };

  // 2. Focus on hero -> verify clean framing (inView, not clipped, good coverage).
  stage.focus('hero', { fill: 0.65, yawDeg: 25, pitchDeg: 18 });
  const focusReport = stage.inspect();
  const focusedHero = focusReport.entities.find(e => e.id === 'hero');
  const beforeMovePx = readPixels();

  // 3. Fast move (no buffer rebuild) changes bounds and pixels.
  stage.move('hero', { at: [0.45, 0.55, 0], rotDeg: [0, 35, 0], scale: [1.1, 1.1, 1.1] });
  const afterMoveReport = stage.inspect();
  const movedHero = afterMoveReport.entities.find(e => e.id === 'hero');
  const afterMovePx = readPixels();
  const movePixelDelta = diffCount(beforeMovePx, afterMovePx);

  // 4. Live GPU material update via stage.material changes pixels.
  stage.material('hero', { preset: 'unlit', color: '#00ff44' });
  const afterMatPx = readPixels();
  const matPixelDelta = diffCount(afterMovePx, afterMatPx);

  // 5. Transactional stage.apply: valid batch + offscreen entity detection.
  const applyOk = stage.apply([
    { op: 'spawn', id: 'far_away', shape: 'box', at: [120, 0, 0], material: 'matte' },
    { op: 'spawn', id: 'behind_cam', shape: 'sphere', at: [25, 20, 40], material: 'metal' },
    { op: 'move', id: 'hero', at: [0, 0.5, 0], rotDeg: [0, 0, 0], scale: 1 },
    { op: 'focus', id: 'hero', fill: 0.68, yawDeg: 20, pitchDeg: 16 },
    { op: 'light', preset: 'sunset' },
  ]);
  const offscreenReport = stage.inspect();
  const farEnt = offscreenReport.entities.find(e => e.id === 'far_away');
  const behindEnt = offscreenReport.entities.find(e => e.id === 'behind_cam');
  const inViewHero = offscreenReport.entities.find(e => e.id === 'hero');
  const offscreenDiag = offscreenReport.diagnostics.find(
    d => d.code === 'OFFSCREEN_ENTITY' && d.entity === 'far_away',
  );
  const expectOffscreenFail = stage.verify({ expectVisible: ['hero', 'far_away'], nonBlank: true });

  // 6. Transactional atomic rollback on bad op (op 0 valid move, op 1 invalid zero scale).
  const beforeRollbackCenter = [...inViewHero.center];
  const beforeRollbackPx = readPixels();
  const applyBad = stage.apply([
    { op: 'move', id: 'hero', at: [9, 9, 9] },
    { op: 'move', id: 'hero', scale: 0 },
  ]);
  const afterRollbackReport = stage.inspect();
  const afterRollbackHero = afterRollbackReport.entities.find(e => e.id === 'hero');
  const afterRollbackPx = readPixels();
  const rollbackPixelDelta = diffCount(beforeRollbackPx, afterRollbackPx);

  // Also verify Rust snake_case JSON ops work identically.
  const applyRustAliases = stage.apply(JSON.stringify([
    { op: 'remove', id: 'far_away' },
    { op: 'remove', id: 'behind_cam' },
    { op: 'set_light', light: 'studio' },
    { op: 'set_material', id: 'hero', material: { preset: 'metal', color: '#3366ff' } },
  ]));

  // 7. Mixed procedural + rigged GLB actor, embedded clip, setBone, checkMotion, and snapshot.
  const actor = await stage.addGlb('/actor.glb', { id: 'rig', at: [0, 0.8, 0.9], animated: true, clips: true });
  stage.focus('rig', { fill: 0.65, yawDeg: 0, pitchDeg: 6 });
  actor.play(0, { loop: true });
  const motionVerify = stage.verify({
    expectVisible: ['rig'],
    nonBlank: true,
    checkMotion: { dt: 0.45, minChangedPixels: 4 },
  });
  actor.setBone('hinge', { yawDeg: 40 });
  actor.resetPose();
  const glbReport = stage.inspect();

  const actorClips = actor.clips.length;
  const actorNodes = actor.nodeNames.length;

  // 8. Race-free PNG snapshot (both Blob and dataUrl).
  const pngBlob = await stage.snapshot();
  const pngDataUrl = await stage.snapshot({ format: 'dataUrl' });

  // 9. Clean, idempotent dispose.
  stage.dispose();
  stage.dispose();
  let disposedCode = null;
  try { stage.inspect(); } catch (err) { disposedCode = err.code; }

  return {
    backend: bootReport.backend,
    bootEntities: bootReport.entities.length,
    bootDraws: bootReport.draws,
    bootTriangles: bootReport.triangles,
    bootVerifyPass: bootVerify.pass,
    focusedHero: { inView: focusedHero.inView, clipped: focusedHero.clipped, coveragePct: focusedHero.coveragePct },
    movedCenterX: movedHero.center[0],
    movePixelDelta,
    matPixelDelta,
    applyOk: applyOk.ok,
    applyApplied: applyOk.applied,
    inViewHero: { inView: inViewHero.inView, screenBox: inViewHero.screenBox, coveragePct: inViewHero.coveragePct },
    farEnt: { inView: farEnt.inView, screenBox: farEnt.screenBox, coveragePct: farEnt.coveragePct },
    behindEnt: { inView: behindEnt.inView, behindCamera: behindEnt.behindCamera },
    hasOffscreenDiag: Boolean(offscreenDiag && offscreenDiag.fix),
    expectOffscreenFailPass: expectOffscreenFail.pass,
    applyBad,
    rollbackCenterMatch: beforeRollbackCenter.every((v, i) => Math.abs(v - afterRollbackHero.center[i]) < 1e-5),
    rollbackPixelDelta,
    applyRustAliasesOk: applyRustAliases.ok,
    actorClips,
    actorNodes,
    glbPaletteBytes: glbReport.paletteBytes,
    motionVerifyPass: motionVerify.pass,
    motionCheck: motionVerify.checks.find(c => c.name === 'checkMotion'),
    pngBlobType: pngBlob.type,
    pngBlobSize: pngBlob.size,
    pngDataUrlValid: pngDataUrl.startsWith('data:image/png;base64,') && pngDataUrl.length > 200,
    disposedCode,
  };
}

const modes = process.argv[2] ? [process.argv[2]] : ['webgpu', 'webgl2'];
for (const mode of modes) {
  assert.ok(['webgpu', 'webgl2'].includes(mode), 'Expected webgpu or webgl2');
  const args = [
    '--enable-unsafe-swiftshader',
    '--use-angle=swiftshader',
    '--ignore-gpu-blocklist',
    '--disable-dev-shm-usage',
  ];
  if (mode === 'webgpu') {
    args.push('--enable-unsafe-webgpu', '--enable-features=Vulkan', '--use-vulkan=swiftshader');
  } else {
    args.push('--disable-webgpu');
  }

  const browser = await chromium.launch({
    executablePath: process.env.CHROMIUM_PATH || process.env.PLAYWRIGHT_CHROMIUM_EXECUTABLE_PATH,
    args,
  });
  const errors = [];
  try {
    const page = await browser.newPage({
      viewport: { width: 400, height: 320 },
      offline: true,
      serviceWorkers: 'block',
    });
    page.on('pageerror', e => errors.push(e.message));
    page.on('console', m => {
      if (m.type() === 'error' || /validation error|invalid shader|invalid pipeline/i.test(m.text())) {
        errors.push(m.text().slice(0, 400));
      }
    });
    await page.route('**/*', route => {
      const url = new URL(route.request().url());
      const entry = files.get(url.pathname);
      if (url.origin !== origin || !entry) {
        errors.push(`Unexpected request: ${route.request().url()}`);
        return route.abort();
      }
      return route.fulfill({ contentType: entry[0], body: entry[1] });
    });
    if (mode === 'webgl2') await page.addInitScript(() => { delete Navigator.prototype.gpu; });
    await page.goto(origin + '/');

    const res = await page.evaluate(runSuite);
    console.log(JSON.stringify({ mode, ...res }));

    assert.deepEqual(errors, [], `${mode}: unexpected browser errors`);
    assert.match(res.backend, mode === 'webgpu' ? /webgpu/i : /gl/i);
    assert.equal(res.bootEntities, 6);
    assert.ok(res.bootDraws >= 5 && res.bootTriangles > 100);
    assert.equal(res.bootVerifyPass, true, 'boot verify must pass');
    assert.equal(res.focusedHero.inView, true, 'focused hero must be in view');
    assert.equal(res.focusedHero.clipped, false, 'focused hero must not be clipped');
    assert.ok(res.focusedHero.coveragePct > 10, 'focused hero should have healthy viewport coverage');
    assert.ok(Math.abs(res.movedCenterX - 0.45) < 1e-3, 'stage.move must update entity bounds');
    assert.ok(res.movePixelDelta > 50, 'stage.move must visually change pixels');
    assert.ok(res.matPixelDelta > 50, 'stage.material must visually change pixels');
    assert.equal(res.applyOk, true);
    assert.equal(res.applyApplied, 5);
    assert.equal(res.inViewHero.inView, true);
    assert.ok(Array.isArray(res.inViewHero.screenBox) && res.inViewHero.coveragePct > 10);
    assert.equal(res.farEnt.inView, false, 'offscreen entity must report inView=false');
    assert.equal(res.farEnt.screenBox, null, 'offscreen entity must have null screenBox');
    assert.equal(res.behindEnt.inView, false, 'behind-camera entity must report inView=false');
    assert.equal(res.behindEnt.behindCamera, true, 'behind-camera entity must flag behindCamera=true');
    assert.equal(res.hasOffscreenDiag, true, 'inspect must emit OFFSCREEN_ENTITY diagnostic');
    assert.equal(res.expectOffscreenFailPass, false, 'verify must fail when an expected entity is offscreen');
    assert.equal(res.applyBad.ok, false, 'bad apply batch must fail');
    assert.equal(res.applyBad.error.code, 'INVALID_SCALE');
    assert.equal(res.applyBad.error.index, 1);
    assert.ok(res.applyBad.error.hint.length > 0);
    assert.equal(res.rollbackCenterMatch, true, 'atomic rollback must restore entity position');
    assert.equal(res.rollbackPixelDelta, 0, 'atomic rollback must leave rendered pixels identical');
    assert.equal(res.applyRustAliasesOk, true, 'Rust op aliases must succeed');
    assert.equal(res.actorClips, 1, 'embedded LINEAR rotation clip must be decoded');
    assert.equal(res.actorNodes, 3);
    assert.ok(res.glbPaletteBytes > 0, 'smooth rigged GLB must use GPU skinning');
    assert.equal(res.motionVerifyPass, true, 'checkMotion must detect clip animation');
    assert.equal(res.pngBlobType, 'image/png');
    assert.ok(res.pngBlobSize > 200, 'PNG blob must be non-empty');
    assert.equal(res.pngDataUrlValid, true, 'PNG data URL must be valid');
    assert.equal(res.disposedCode, 'DISPOSED', 'post-dispose call must fail with DISPOSED');
  } catch (err) {
    if (errors.length) console.error('Browser errors:', errors);
    throw err;
  } finally {
    await browser.close();
  }
}
