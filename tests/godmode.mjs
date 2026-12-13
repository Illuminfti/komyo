// Anti-Slop Pixel-Verified E2E Verification for Komyo Wave 8 God-Mode (WebGL 2 & WebGPU).
// CHROMIUM_PATH=/usr/bin/google-chrome node tests/godmode.mjs [webgl2|webgpu]
import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import { existsSync } from 'node:fs';
import { chromium } from 'playwright';

const origin = 'https://komyo-godmode.test';
const files = new Map([
  ['/', ['text/html', '<!doctype html><link rel="icon" href="data:,"><style>body{margin:0}canvas{display:block;width:320px;height:240px}</style><canvas id="stage" width="320" height="240"></canvas>']],
  ['/stage.js', ['text/javascript', await readFile('web/stage.js')]],
  ['/pkg/komyo.js', ['text/javascript', await readFile('web/pkg/komyo.js')]],
  ['/pkg/komyo_bg.wasm', ['application/wasm', await readFile('web/pkg/komyo_bg.wasm')]],
]);
if (existsSync('web/controls.js')) {
  files.set('/controls.js', ['text/javascript', await readFile('web/controls.js')]);
}

// ---------------------------------------------------------------------------
// Browser-side pixel-verified Wave 8 suite (runs identically on WebGL 2 & WebGPU)
// ---------------------------------------------------------------------------

async function runSuite() {
  const { Stage } = await import('/stage.js');

  const W = 320, H = 240;
  const makeCanvas = () => {
    const c = document.createElement('canvas');
    c.width = W;
    c.height = H;
    return c;
  };

  const readPixels = stage => {
    stage.render();
    const { width, height } = stage.canvas;
    const oc = new OffscreenCanvas(width, height);
    const ctx = oc.getContext('2d', { willReadFrequently: true });
    ctx.drawImage(stage.canvas, 0, 0);
    return new Uint8ClampedArray(ctx.getImageData(0, 0, width, height).data);
  };

  const diffCount = (a, b, tol = 6) => {
    let changed = 0;
    for (let i = 0; i < a.length; i += 4) {
      if (Math.max(Math.abs(a[i] - b[i]), Math.abs(a[i + 1] - b[i + 1]), Math.abs(a[i + 2] - b[i + 2])) > tol) {
        changed++;
      }
    }
    return changed;
  };

  const meanRegionAbsDiff = (a, b, x0, y0, x1, y1) => {
    let sum = 0, n = 0;
    for (let y = y0; y < y1; y++) {
      for (let x = x0; x < x1; x++) {
        const o = (y * W + x) * 4;
        sum += Math.abs(a[o] - b[o]) + Math.abs(a[o + 1] - b[o + 1]) + Math.abs(a[o + 2] - b[o + 2]);
        n++;
      }
    }
    return n ? sum / (n * 3) : 0;
  };

  const regionLumStats = (px, x0, y0, x1, y1) => {
    let sum = 0, sum2 = 0, n = 0;
    for (let y = y0; y < y1; y++) {
      for (let x = x0; x < x1; x++) {
        const o = (y * W + x) * 4;
        const lum = 0.2126 * px[o] + 0.7152 * px[o + 1] + 0.0722 * px[o + 2];
        sum += lum;
        sum2 += lum * lum;
        n++;
      }
    }
    if (!n) return { mean: 0, std: 0 };
    const mean = sum / n;
    const std = Math.sqrt(Math.max(0, sum2 / n - mean * mean));
    return { mean, std };
  };

  const regionChromaAndWarmth = (px, x0, y0, x1, y1) => {
    let chromaSum = 0, warmSum = 0, n = 0;
    for (let y = y0; y < y1; y++) {
      for (let x = x0; x < x1; x++) {
        const o = (y * W + x) * 4;
        const r = px[o], g = px[o + 1], b = px[o + 2];
        chromaSum += Math.max(r, g, b) - Math.min(r, g, b);
        warmSum += r - b;
        n++;
      }
    }
    return n ? { chroma: chromaSum / n, warmth: warmSum / n } : { chroma: 0, warmth: 0 };
  };

  // =========================================================================
  // 1. raycastBatch exact parity (256 rays: stage.raycastBatch vs stage.raycast)
  // =========================================================================
  const sBatch = await Stage.boot('#stage', {
    light: 'studio',
    camera: { mode: 'look_at', eye: [0, 0.8, 4.2], target: [0, 0.7, 0], fovDeg: 42 },
    entities: [
      { id: 'orb', shape: { type: 'sphere', radius: 0.62, segments: 28, rings: 18 }, at: [0, 0.62, 0], material: 'ceramic' },
      { id: 'crate', shape: { type: 'box', size: [0.9, 0.9, 0.9] }, at: [1.45, 0.55, -0.4], material: 'gold' },
      { id: 'pillar', shape: { type: 'cylinder', radius: 0.35, height: 1.2, segments: 20 }, at: [-1.4, 0.6, -0.3], material: 'chrome' },
      { id: 'knot', shape: { type: 'torusKnot', p: 2, q: 3, radius: 0.42, tube: 0.11 }, at: [0.1, 1.55, -0.8], material: 'brushed_titanium' },
    ],
  });
  const backend = sBatch.inspect().backend;
  sBatch.render();

  let rng = 0x5eed1234 >>> 0;
  const rand = () => {
    rng = (rng + 0x6d2b79f5) >>> 0;
    let t = Math.imul(rng ^ (rng >>> 15), 1 | rng);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };

  const RAY_COUNT = 256;
  const raysF32 = new Float32Array(RAY_COUNT * 6);
  const targets = [
    [0, 0.62, 0, 0.55],
    [1.45, 0.55, -0.4, 0.42],
    [-1.4, 0.6, -0.3, 0.35],
    [0.1, 1.55, -0.8, 0.45],
  ];
  for (let i = 0; i < RAY_COUNT; i++) {
    const ox = (rand() - 0.5) * 4.0;
    const oy = 0.2 + rand() * 2.0;
    const oz = 3.4 + rand() * 1.4;
    let tx, ty, tz;
    if (i < 184) {
      const tgt = targets[i % targets.length];
      tx = tgt[0] + (rand() - 0.5) * tgt[3] * 1.8;
      ty = tgt[1] + (rand() - 0.5) * tgt[3] * 1.8;
      tz = tgt[2] + (rand() - 0.5) * tgt[3] * 1.4;
    } else {
      tx = (rand() - 0.5) * 8.0;
      ty = 3.8 + rand() * 2.5;
      tz = -2.0 + (rand() - 0.5) * 2.0;
    }
    let dx = tx - ox, dy = ty - oy, dz = tz - oz;
    const inv = 1 / Math.hypot(dx, dy, dz);
    dx *= inv; dy *= inv; dz *= inv;
    const o = i * 6;
    raysF32[o] = ox; raysF32[o + 1] = oy; raysF32[o + 2] = oz;
    raysF32[o + 3] = dx; raysF32[o + 4] = dy; raysF32[o + 5] = dz;
  }

  const batchOut = sBatch.raycastBatch(raysF32, 100);
  let batchHits = 0, batchMisses = 0, hitMismatch = 0;
  let maxDistError = 0, maxPointError = 0, maxNormalError = 0;

  for (let i = 0; i < RAY_COUNT; i++) {
    const ro = i * 6;
    const bo = i * 8;
    const bHit = batchOut[bo] > 0.5;
    if (bHit) batchHits++; else batchMisses++;
    const single = sBatch.raycast(
      [raysF32[ro], raysF32[ro + 1], raysF32[ro + 2]],
      [raysF32[ro + 3], raysF32[ro + 4], raysF32[ro + 5]],
      100
    );
    const sHit = single !== null;
    if (bHit !== sHit) {
      hitMismatch++;
    } else if (bHit && sHit) {
      const dErr = Math.abs(batchOut[bo + 1] - single.distance);
      if (dErr > maxDistError) maxDistError = dErr;
      const pErr = Math.hypot(
        batchOut[bo + 2] - single.point[0],
        batchOut[bo + 3] - single.point[1],
        batchOut[bo + 4] - single.point[2]
      );
      if (pErr > maxPointError) maxPointError = pErr;
      const nErr = Math.hypot(
        batchOut[bo + 5] - single.normal[0],
        batchOut[bo + 6] - single.normal[1],
        batchOut[bo + 7] - single.normal[2]
      );
      if (nErr > maxNormalError) maxNormalError = nErr;
    }
  }

  // Verify TLAS invalidation works for raycastBatch after moving an entity.
  sBatch.move('orb', { at: [-2.8, 0.62, 0] });
  const moveRays = new Float32Array([
    0.0, 0.62, 3.62, 0, 0, -1,
    -2.8, 0.62, 3.62, 0, 0, -1,
  ]);
  const moveOut = sBatch.raycastBatch(moveRays, 100);
  sBatch.dispose();

  const raycastBatchProof = {
    rayCount: RAY_COUNT,
    outputLength: batchOut.length,
    batchHits,
    batchMisses,
    hitMismatch,
    maxDistError: Number(maxDistError.toExponential(3)),
    maxPointError: Number(maxPointError.toExponential(3)),
    maxNormalError: Number(maxNormalError.toExponential(3)),
    postMoveOldHit: moveOut[0],
    postMoveNewHit: moveOut[8],
    postMoveNewDist: Number(moveOut[9].toFixed(4)),
  };

  // =========================================================================
  // 2. GPU Instanced 10,000 Particles + Floor Bounce + Attractor
  // =========================================================================
  const sPart = await Stage.boot(makeCanvas(), {
    camera: { mode: 'look_at', eye: [0, 0.8, 8.2], target: [0, 0.2, 0], fovDeg: 45 },
  }, { skipInit: true });
  sPart.setSky('solid', { color: '#05060a' });
  const emitterId = sPart.addParticles({
    origin: [0, 0.4, 0],
    spread: [1.4, 0.3, 1.4],
    velocity: [0, 2.8, 0],
    velocityJitter: [1.2, 0.8, 1.2],
    gravity: [0, -4.5, 0],
    drag: 0.2,
    turbulence: 1.5,
    rate: 5500,
    lifetime: [1.8, 2.8],
    size: [0.09, 0.035],
    colorStart: [1.0, 0.68, 0.18, 0.95],
    colorEnd: [0.18, 0.55, 1.0, 0.0],
    maxParticles: 10000,
    burst: 10000,
    seed: 77,
    additive: true,
    floorY: -1.4,
    restitution: 0.65,
    attractorPos: [0.9, 0.6, 0.0],
    attractorStrength: 2.2,
  });
  sPart.render();
  for (let i = 0; i < 30; i++) sPart.step(1 / 60);
  const pxPart0 = readPixels(sPart);
  let partActiveCount = 0;
  for (let i = 0; i < 10; i++) partActiveCount = sPart.step(1 / 60);
  const pxPart1 = readPixels(sPart);
  let partVisiblePixels = 0;
  for (let i = 0; i < pxPart0.length; i += 4) {
    if (pxPart0[i] > 24 || pxPart0[i + 1] > 24 || pxPart0[i + 2] > 24) partVisiblePixels++;
  }
  const partMotionDelta = diffCount(pxPart0, pxPart1, 8);
  sPart.dispose();

  const particlesProof = {
    emitterId,
    activeCount: partActiveCount,
    visiblePixels: partVisiblePixels,
    motionDelta: partMotionDelta,
  };

  // =========================================================================
  // 3. Real-Time Depth SSAO + Bokeh DoF + Color Grade + FXAA + 12-Tap Soft Shadows
  // =========================================================================

  // 3a. Isolated SSAO on a wall-floor corner (proves crevice darkens)
  const sSsao = await Stage.boot(makeCanvas(), {
    camera: { mode: 'look_at', eye: [2.4, 1.9, 2.8], target: [-0.3, 0.5, -0.3], fovDeg: 44 },
    entities: [
      { id: 'floor', shape: { type: 'box', size: [6.0, 0.2, 6.0] }, at: [0, -0.1, 0], material: { color: '#d8dce2', roughness: 0.9, metallic: 0.0 } },
      { id: 'back_wall', shape: { type: 'box', size: [6.0, 3.6, 0.2] }, at: [0, 1.8, -1.3], material: { color: '#d8dce2', roughness: 0.9, metallic: 0.0 } },
      { id: 'left_wall', shape: { type: 'box', size: [0.2, 3.6, 6.0] }, at: [-1.3, 1.8, 0], material: { color: '#d8dce2', roughness: 0.9, metallic: 0.0 } },
      { id: 'corner_box', shape: { type: 'box', size: [1.1, 1.1, 1.1] }, at: [-0.35, 0.55, -0.35], material: { color: '#dfe3ea', roughness: 0.88, metallic: 0.0 } },
    ],
  }, { skipInit: true });
  sSsao.setEnvironment({
    lights: [{ kind: 'directional', direction: [-0.4, -0.75, -0.52], color: [1.0, 0.98, 0.95], intensity: 1.3 }],
    ambient_sky: [0.55, 0.57, 0.60],
    ambient_ground: [0.42, 0.42, 0.45],
    ambient_intensity: 0.9,
  });
  sSsao.setSky('solid', { color: '#182028' });
  sSsao.setTonemap('agx', { exposure: 1.0 });
  sSsao.setSsao(0.0, 0.75);
  const pxSsaoOff = readPixels(sSsao);
  sSsao.setSsao(1.6, 0.75);
  const pxSsaoOn = readPixels(sSsao);
  const ssaoDelta = diffCount(pxSsaoOff, pxSsaoOn, 3);
  const cornerOffLum = regionLumStats(pxSsaoOff, 50, 40, 270, 220).mean;
  const cornerOnLum = regionLumStats(pxSsaoOn, 50, 40, 270, 220).mean;
  const ssaoCornerDarkening = Number((cornerOffLum - cornerOnLum).toFixed(2));
  sSsao.dispose();

  // 3b. Isolated Bokeh DoF (far out-of-focus bars shift more than in-focus foreground bars)
  const dofEntities = [];
  for (let i = 0; i < 5; i++) {
    dofEntities.push({
      id: `fg_${i}`,
      shape: { type: 'box', size: [0.18, 1.35, 0.12] },
      at: [-1.15 + i * 0.2, 0.7, 1.0],
      material: { preset: 'unlit', color: i % 2 === 0 ? '#f4f6fa' : '#101828' },
    });
  }
  for (let i = 0; i < 6; i++) {
    dofEntities.push({
      id: `bg_${i}`,
      shape: { type: 'box', size: [0.42, 3.8, 0.2] },
      at: [0.65 + i * 0.48, 0.7, -5.5],
      material: { preset: 'unlit', color: i % 2 === 0 ? '#f4f6fa' : '#101828' },
    });
  }
  const sDof = await Stage.boot(makeCanvas(), {
    camera: { mode: 'look_at', eye: [0, 0.7, 4.0], target: [0, 0.7, 0], fovDeg: 44 },
    entities: dofEntities,
  }, { skipInit: true });
  sDof.setSky('solid', { color: '#0c1018' });
  sDof.setTonemap('agx', { exposure: 1.0 });
  sDof.setDof(3.0, 0.0, 8.0);
  const pxDofOff = readPixels(sDof);
  sDof.setDof(3.0, 0.9, 8.0);
  const pxDofOn = readPixels(sDof);
  const dofDelta = diffCount(pxDofOff, pxDofOn, 4);
  const dofFgShift = Number(meanRegionAbsDiff(pxDofOff, pxDofOn, 20, 40, 145, 200).toFixed(2));
  const dofBgShift = Number(meanRegionAbsDiff(pxDofOff, pxDofOn, 170, 40, 305, 200).toFixed(2));
  sDof.dispose();

  // 3c. Isolated Color Grading (saturation, contrast, temperature)
  const sGrade = await Stage.boot(makeCanvas(), {
    light: 'studio',
    camera: { mode: 'look_at', eye: [0, 0.8, 4.2], target: [0, 0.5, 0], fovDeg: 42 },
    entities: [
      { id: 'red_ball', shape: { type: 'sphere', radius: 0.55 }, at: [-1.2, 0.55, 0], material: { color: '#e82828', roughness: 0.4 } },
      { id: 'green_box', shape: { type: 'box', size: [0.9, 0.9, 0.9] }, at: [0, 0.5, -0.2], material: { color: '#28d848', roughness: 0.4 } },
      { id: 'blue_cyl', shape: { type: 'cylinder', radius: 0.42, height: 1.0 }, at: [1.2, 0.55, 0], material: { color: '#2868f0', roughness: 0.4 } },
    ],
  }, { skipInit: true });
  sGrade.setSky('solid', { color: '#141820' });
  sGrade.setTonemap('agx', { exposure: 1.0 });
  sGrade.setColorGrade(1.0, 1.0, 0.0);
  const pxGradeBase = readPixels(sGrade);
  const baseCW = regionChromaAndWarmth(pxGradeBase, 20, 40, 300, 210);

  sGrade.setColorGrade(0.0, 1.0, 0.0);
  const pxGradeDesat = readPixels(sGrade);
  const desatCW = regionChromaAndWarmth(pxGradeDesat, 20, 40, 300, 210);

  sGrade.setColorGrade(1.0, 1.0, 0.75);
  const pxGradeWarm = readPixels(sGrade);
  const warmCW = regionChromaAndWarmth(pxGradeWarm, 20, 40, 300, 210);

  sGrade.setColorGrade(1.0, 1.65, 0.0);
  const pxGradeContrast = readPixels(sGrade);

  const gradeSatDelta = diffCount(pxGradeBase, pxGradeDesat, 4);
  const gradeTempDelta = diffCount(pxGradeBase, pxGradeWarm, 4);
  const gradeContrastDelta = diffCount(pxGradeBase, pxGradeContrast, 4);
  sGrade.dispose();

  // 3d. Isolated FXAA on high-contrast slanted edges
  const fxaaEntities = [];
  for (let i = 0; i < 8; i++) {
    fxaaEntities.push({
      id: `bar_${i}`,
      shape: { type: 'box', size: [0.16, 2.8, 0.12] },
      at: [-1.4 + i * 0.4, 0, 0],
      rotDeg: [0, 0, i % 2 === 0 ? 22 : -26],
      material: { preset: 'unlit', color: '#f5f7fa' },
    });
  }
  const sFxaa = await Stage.boot(makeCanvas(), {
    camera: { mode: 'look_at', eye: [0, 0, 3.6], target: [0, 0, 0], fovDeg: 42 },
    entities: fxaaEntities,
  }, { skipInit: true });
  sFxaa.setSky('solid', { color: '#040507' });
  sFxaa.setTonemap('agx', { exposure: 1.0 });
  sFxaa.setFxaa(false);
  const pxFxaaOff = readPixels(sFxaa);
  sFxaa.setFxaa(true);
  const pxFxaaOn = readPixels(sFxaa);
  const fxaaDelta = diffCount(pxFxaaOff, pxFxaaOn, 2);
  sFxaa.dispose();

  // 3e. Isolated 12-Tap Vogel Disk Soft Shadows (shadowSoftness 0 vs 3.0)
  const sShad = await Stage.boot(makeCanvas(), {
    camera: { mode: 'look_at', eye: [0.4, 3.6, 4.4], target: [0.3, 0.0, 0.2], fovDeg: 42 },
    entities: [
      { id: 'ground', shape: { type: 'box', size: [10.0, 0.2, 10.0] }, at: [0, -0.1, 0], material: { color: '#d8dce4', roughness: 0.85, metallic: 0.0 } },
      { id: 'pillar', shape: { type: 'box', size: [0.7, 2.2, 0.7] }, at: [-0.8, 1.1, -0.3], material: { color: '#505868', roughness: 0.6 } },
      { id: 'crossbar', shape: { type: 'box', size: [2.4, 0.35, 0.35] }, at: [0.3, 1.6, -0.2], material: { color: '#505868', roughness: 0.6 } },
    ],
  }, { skipInit: true });
  sShad.setEnvironment({
    lights: [{ kind: 'directional', direction: [0.42, -0.72, 0.55], color: [1.0, 0.96, 0.9], intensity: 2.6 }],
    ambient_sky: [0.16, 0.18, 0.22],
    ambient_ground: [0.08, 0.08, 0.10],
    ambient_intensity: 0.3,
  });
  sShad.setShadowSoftness(0.0);
  const pxShadowHard = readPixels(sShad);
  sShad.setShadowSoftness(3.0);
  const pxShadowSoft = readPixels(sShad);
  const shadowSoftDelta = diffCount(pxShadowHard, pxShadowSoft, 3);
  sShad.dispose();

  const postFxProof = {
    ssaoDelta,
    ssaoCornerDarkening,
    dofDelta,
    dofFgShift,
    dofBgShift,
    gradeSatDelta,
    gradeChromaDrop: Number((baseCW.chroma - desatCW.chroma).toFixed(2)),
    gradeTempDelta,
    gradeWarmthShift: Number((warmCW.warmth - baseCW.warmth).toFixed(2)),
    gradeContrastDelta,
    fxaaDelta,
    shadowSoftDelta,
  };

  // =========================================================================
  // 4. Built-In Rust Rigid-Body Physics (120 spheres y=3..6 -> floor_y=0)
  // =========================================================================
  const physEntities = [];
  const physPalette = ['#38bdf8', '#f59e0b', '#f43f5e', '#34d399', '#a78bfa'];
  let sumStartY = 0;
  for (let i = 0; i < 120; i++) {
    const ix = i % 6;
    const iz = Math.floor(i / 6) % 5;
    const iy = Math.floor(i / 30);
    const x = (ix - 2.5) * 0.62 + ((i * 17) % 7 - 3) * 0.03;
    const y = 3.1 + iy * 0.85 + ((i * 13) % 5) * 0.06;
    const z = (iz - 2.0) * 0.62 + ((i * 23) % 7 - 3) * 0.03;
    sumStartY += y;
    physEntities.push({
      id: `ball_${i}`,
      shape: { type: 'sphere', radius: 0.22, segments: 12, rings: 8 },
      at: [x, y, z],
      material: { color: physPalette[i % physPalette.length], roughness: 0.35, metallic: 0.2 },
    });
  }
  const sPhys = await Stage.boot(makeCanvas(), {
    light: 'studio',
    camera: { mode: 'look_at', eye: [0, 3.0, 10.5], target: [0, 2.4, 0], fovDeg: 45 },
    entities: physEntities,
  }, { skipInit: true });
  sPhys.setSky('solid', { color: '#080a10' });
  const physBodyCount = sPhys.createPhysics({
    gravity: [0, -9.81, 0],
    floorY: 0.0,
    floorRestitution: 0.5,
    floorFriction: 0.45,
    boundsMin: [-2.8, 0.0, -2.8],
    boundsMax: [2.8, 10.0, 2.8],
    cellSize: 0.8,
    substeps: 2,
  });
  const pxPhys0 = readPixels(sPhys);
  let totalContacts = 0;
  let lastPhysStats = null;
  for (let i = 0; i < 65; i++) {
    lastPhysStats = sPhys.stepPhysics(1 / 60);
    totalContacts += lastPhysStats.contacts_resolved;
  }
  const pxPhys1 = readPixels(sPhys);
  const physMotionDelta = diffCount(pxPhys0, pxPhys1, 8);
  const physReport = sPhys.inspect();
  let sumEndY = 0, minEndY = Infinity;
  for (const e of physReport.entities) {
    sumEndY += e.center[1];
    if (e.worldMin[1] < minEndY) minEndY = e.worldMin[1];
  }
  const meanStartY = sumStartY / 120;
  const meanEndY = sumEndY / physReport.entities.length;
  sPhys.dispose();

  const physicsProof = {
    bodyCount: physBodyCount,
    dynamicCount: lastPhysStats.dynamic_count,
    totalContacts,
    motionDelta: physMotionDelta,
    meanStartY: Number(meanStartY.toFixed(3)),
    meanEndY: Number(meanEndY.toFixed(3)),
    minEndY: Number(minEndY.toFixed(3)),
  };

  // =========================================================================
  // 5. Procedural PBR Textures (carbon_fiber, brick, wood, hex_grid)
  // =========================================================================
  const sTex = await Stage.boot(makeCanvas(), {
    light: 'studio',
    camera: { mode: 'look_at', eye: [0, 0.25, 2.55], target: [0, 0, 0], fovDeg: 40 },
    entities: [
      { id: 'cube', shape: { type: 'box', size: [1.6, 1.6, 1.6] }, at: [0, 0, 0], material: { color: '#808080', roughness: 0.55, metallic: 0.1 } },
    ],
  }, { skipInit: true });
  const pxTexFlat = readPixels(sTex);
  const texKinds = ['carbon_fiber', 'brick', 'wood', 'hex_grid'];
  const texFrames = {};
  const texMetrics = {};
  for (const kind of texKinds) {
    sTex.setMaterial('cube', { color: '#ffffff', metallic: 1.0, roughness: 1.0, tex: kind, texScale: 2.0, texSize: 128 });
    const px = readPixels(sTex);
    texFrames[kind] = px;
    const stats = regionLumStats(px, 80, 50, 240, 190);
    texMetrics[kind] = {
      texDelta: diffCount(pxTexFlat, px, 6),
      faceStdLum: Number(stats.std.toFixed(2)),
    };
  }
  const texPairwise = {
    carbonVsBrick: diffCount(texFrames.carbon_fiber, texFrames.brick, 6),
    brickVsWood: diffCount(texFrames.brick, texFrames.wood, 6),
    woodVsHex: diffCount(texFrames.wood, texFrames.hex_grid, 6),
  };
  sTex.dispose();

  const proceduralTexProof = { presets: texMetrics, pairwise: texPairwise };

  // =========================================================================
  // 6. CSG Boolean Subtract (box - sphere) + QEM Simplify + Loop Subdivide
  // =========================================================================
  const sCsg = await Stage.boot(makeCanvas(), {
    light: 'studio',
    camera: { mode: 'look_at', eye: [1.6, 1.2, 2.6], target: [0, 0, 0], fovDeg: 40 },
    entities: [
      { id: 'base_box', shape: { type: 'box', size: [1.3, 1.3, 1.3] }, at: [0, 0, 0], material: 'ceramic' },
    ],
  }, { skipInit: true });
  const pxPlainBox = readPixels(sCsg);

  sCsg.spawn({ id: 'cutter', shape: { type: 'sphere', radius: 0.78, segments: 24, rings: 16 }, at: [0.45, 0.35, 0.45], material: 'gold' });
  sCsg.csg('cavity', 'subtract', 'base_box', 'cutter', 36);
  sCsg.remove('base_box');
  sCsg.remove('cutter');

  const csgManifold = sCsg.checkManifold('cavity');
  const pxCsg = readPixels(sCsg);
  const csgVerify = sCsg.verify({ nonBlank: true });
  const csgVsBoxDelta = diffCount(pxPlainBox, pxCsg, 6);

  const origCsgTris = csgManifold.triangles;
  sCsg.simplify('cavity', 0.4);
  const simpManifold = sCsg.checkManifold('cavity');
  const simpVerify = sCsg.verify({ nonBlank: true });

  sCsg.remove('cavity');
  sCsg.spawn({ id: 'sub_box', shape: { type: 'box', size: [1.2, 1.2, 1.2] }, at: [0, 0, 0], material: 'gold' });
  const subBefore = sCsg.checkManifold('sub_box');
  sCsg.subdivide('sub_box', 1);
  const subAfter = sCsg.checkManifold('sub_box');
  const subVerify = sCsg.verify({ nonBlank: true });
  sCsg.dispose();

  const csgLodProof = {
    csgWatertight: csgManifold.watertight,
    csgBoundaryEdges: csgManifold.boundaryEdges,
    csgNonManifoldEdges: csgManifold.nonManifoldEdges,
    csgTriangles: origCsgTris,
    csgNonBlank: csgVerify.pass,
    csgVsBoxDelta,
    simplifiedTriangles: simpManifold.triangles,
    simplifyReductionPct: Number((((origCsgTris - simpManifold.triangles) / origCsgTris) * 100).toFixed(2)),
    simplifyNonBlank: simpVerify.pass,
    subdivideBeforeTris: subBefore.triangles,
    subdivideAfterTris: subAfter.triangles,
    subdivideWatertight: subAfter.watertight,
    subdivideBoundaryEdges: subAfter.boundaryEdges,
    subdivideNonManifoldEdges: subAfter.nonManifoldEdges,
    subdivideNonBlank: subVerify.pass,
  };

  // =========================================================================
  // 7. Pure-Rust Monte Carlo Path Tracer (96x72, spp=8, Cornell GI red bleed)
  // =========================================================================
  const sPt = await Stage.boot(makeCanvas(), {
    camera: { mode: 'look_at', eye: [0.15, 0.35, 3.05], target: [0.15, 0.1, 0.0], fovDeg: 45 },
    entities: [
      { id: 'white_box', shape: { type: 'box', size: [1.15, 1.15, 1.15] }, at: [0.15, 0.0, 0.0], rotDeg: [0, -32, 0], material: { color: '#e8e8e8', roughness: 0.92, metallic: 0.0, doubleSided: true } },
      { id: 'red_wall', shape: { type: 'box', size: [0.14, 3.6, 4.2] }, at: [-1.35, 0.2, 0.0], material: { color: '#f20808', emissive: '#ff0808', emissiveIntensity: 4.5, roughness: 0.9, metallic: 0.0, doubleSided: true } },
      { id: 'floor', shape: { type: 'box', size: [4.2, 0.14, 4.2] }, at: [0.2, -0.7, 0.0], material: { color: '#e8e8e8', roughness: 0.92, metallic: 0.0, doubleSided: true } },
      { id: 'ceiling', shape: { type: 'box', size: [4.2, 0.14, 4.2] }, at: [0.2, 2.1, 0.0], material: { color: '#e8e8e8', roughness: 0.92, metallic: 0.0, doubleSided: true } },
      { id: 'right_wall', shape: { type: 'box', size: [0.14, 3.6, 4.2] }, at: [1.85, 0.2, 0.0], material: { color: '#e8e8e8', roughness: 0.92, metallic: 0.0, doubleSided: true } },
      { id: 'back_wall', shape: { type: 'box', size: [4.2, 3.6, 0.14] }, at: [0.2, 0.2, -1.7], material: { color: '#e8e8e8', roughness: 0.92, metallic: 0.0, doubleSided: true } },
    ],
  }, { skipInit: true });
  sPt.setEnvironment({
    lights: [{ kind: 'point', position: [0.45, 1.8, 1.8], color: [1.0, 1.0, 1.0], intensity: 3.0, range: 14.0 }],
    ambient_sky: [0, 0, 0],
    ambient_ground: [0, 0, 0],
    ambient_intensity: 0.0,
  });

  // Verify ZERO GPU draw/render-pass calls occur during pure-Rust CPU path tracing.
  const ptGl = /gl/i.test(backend) ? sPt.canvas.getContext('webgl2') : null;
  const glDrawHooks = ['drawElements', 'drawElementsInstanced', 'drawArrays', 'drawArraysInstanced'];
  let gpuDrawCallsDuringPt = 0;
  if (ptGl) {
    for (const fn of glDrawHooks) {
      const orig = ptGl[fn];
      ptGl[fn] = function (...args) {
        gpuDrawCallsDuringPt++;
        return orig.apply(this, args);
      };
    }
  }
  const origBeginPass = !ptGl && typeof GPUCommandEncoder !== 'undefined'
    ? GPUCommandEncoder.prototype.beginRenderPass
    : null;
  if (origBeginPass) {
    GPUCommandEncoder.prototype.beginRenderPass = function (...args) {
      gpuDrawCallsDuringPt++;
      return origBeginPass.apply(this, args);
    };
  }
  const PT_W = 96, PT_H = 72, PT_SPP = 8;
  let ptRgba;
  try {
    ptRgba = sPt.renderPathTraced(PT_W, PT_H, PT_SPP, { maxBounces: 4, denoise: true, seed: 42 });
  } finally {
    if (ptGl) {
      for (const fn of glDrawHooks) delete ptGl[fn];
    }
    if (origBeginPass) {
      GPUCommandEncoder.prototype.beginRenderPass = origBeginPass;
    }
  }

  let ptNonBlank = 0;
  for (let i = 0; i < ptRgba.length; i += 4) {
    if (ptRgba[i] > 10 || ptRgba[i + 1] > 10 || ptRgba[i + 2] > 10) ptNonBlank++;
  }

  // Build exact primary-ray pixel mask for white_box via BVH pick so we never sample red_wall.
  sPt.render();
  let whiteBoxPixels = 0, sumR = 0, sumG = 0, sumB = 0;
  for (let py = 0; py < PT_H; py += 2) {
    const sy = ((py + 0.5) / PT_H) * H;
    for (let px = 0; px < PT_W; px += 2) {
      const sx = ((px + 0.5) / PT_W) * W;
      const hit = sPt.pick(sx, sy);
      if (hit && hit.entity === 'white_box') {
        const o = (py * PT_W + px) * 4;
        sumR += ptRgba[o];
        sumG += ptRgba[o + 1];
        sumB += ptRgba[o + 2];
        whiteBoxPixels++;
      }
    }
  }
  sPt.dispose();

  const meanR = whiteBoxPixels ? sumR / whiteBoxPixels : 0;
  const meanG = whiteBoxPixels ? sumG / whiteBoxPixels : 0;
  const meanB = whiteBoxPixels ? sumB / whiteBoxPixels : 0;
  const pathtraceProof = {
    width: PT_W,
    height: PT_H,
    spp: PT_SPP,
    byteLength: ptRgba.length,
    nonBlankPixels: ptNonBlank,
    gpuDrawCallsDuringPt,
    whiteBoxPixels,
    meanR: Number(meanR.toFixed(2)),
    meanG: Number(meanG.toFixed(2)),
    meanB: Number(meanB.toFixed(2)),
    redMinusBlue: Number((meanR - meanB).toFixed(2)),
  };

  return {
    backend,
    raycastBatch: raycastBatchProof,
    particles: particlesProof,
    postFx: postFxProof,
    physics: physicsProof,
    proceduralTextures: proceduralTexProof,
    csgLod: csgLodProof,
    pathtrace: pathtraceProof,
  };
}

// ---------------------------------------------------------------------------
// Playwright runner across WebGL 2 & WebGPU
// ---------------------------------------------------------------------------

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

    assert.deepEqual(errors, [], `${mode}: unexpected browser/GPU errors: ${errors.join(' | ')}`);
    assert.match(res.backend, mode === 'webgpu' ? /webgpu/i : /gl/i);

    // 1. raycastBatch exact parity
    const rb = res.raycastBatch;
    assert.equal(rb.outputLength, 256 * 8, `${mode}: raycastBatch output length=${rb.outputLength}`);
    assert.ok(rb.batchHits > 80 && rb.batchMisses > 30, `${mode}: raycastBatch hits=${rb.batchHits} misses=${rb.batchMisses}`);
    assert.equal(rb.hitMismatch, 0, `${mode}: raycastBatch must match single raycast 100% (mismatches=${rb.hitMismatch})`);
    assert.ok(rb.maxDistError < 1e-4, `${mode}: raycastBatch maxDistError=${rb.maxDistError}`);
    assert.ok(rb.maxPointError < 1e-3, `${mode}: raycastBatch maxPointError=${rb.maxPointError}`);
    assert.ok(rb.maxNormalError < 1e-3, `${mode}: raycastBatch maxNormalError=${rb.maxNormalError}`);
    assert.equal(rb.postMoveOldHit, 0, `${mode}: raycastBatch must miss old position after move`);
    assert.equal(rb.postMoveNewHit, 1, `${mode}: raycastBatch must hit new position after move`);
    assert.ok(Math.abs(rb.postMoveNewDist - 3.0) < 0.08, `${mode}: raycastBatch postMoveNewDist=${rb.postMoveNewDist}`);

    // 2. GPU Instanced 10,000 Particles + Floor Bounce + Attractor
    const ptc = res.particles;
    assert.ok(ptc.activeCount >= 7500, `${mode}: particles activeCount=${ptc.activeCount}`);
    assert.ok(ptc.visiblePixels > 2000, `${mode}: particles visiblePixels=${ptc.visiblePixels}`);
    assert.ok(ptc.motionDelta > 2000, `${mode}: particles motionDelta=${ptc.motionDelta}`);

    // 3. Real-Time Depth SSAO + Bokeh DoF + Color Grade + FXAA + 12-Tap Soft Shadows
    const pf = res.postFx;
    assert.ok(pf.ssaoDelta > 400, `${mode}: ssaoDelta=${pf.ssaoDelta}`);
    assert.ok(pf.ssaoCornerDarkening > 2.0, `${mode}: ssaoCornerDarkening=${pf.ssaoCornerDarkening}`);
    assert.ok(pf.dofDelta > 400, `${mode}: dofDelta=${pf.dofDelta}`);
    assert.ok(pf.dofBgShift > pf.dofFgShift + 1.0, `${mode}: DoF bgShift (${pf.dofBgShift}) must exceed fgShift (${pf.dofFgShift})`);
    assert.ok(pf.gradeSatDelta > 400, `${mode}: gradeSatDelta=${pf.gradeSatDelta}`);
    assert.ok(pf.gradeChromaDrop > 5.0, `${mode}: saturation=0 must reduce chroma (drop=${pf.gradeChromaDrop})`);
    assert.ok(pf.gradeTempDelta > 400, `${mode}: gradeTempDelta=${pf.gradeTempDelta}`);
    assert.ok(pf.gradeWarmthShift > 3.0, `${mode}: warm temperature must lift R-B (shift=${pf.gradeWarmthShift})`);
    assert.ok(pf.gradeContrastDelta > 400, `${mode}: gradeContrastDelta=${pf.gradeContrastDelta}`);
    assert.ok(pf.fxaaDelta > 100, `${mode}: fxaaDelta=${pf.fxaaDelta}`);
    assert.ok(pf.shadowSoftDelta > 150, `${mode}: shadowSoftDelta=${pf.shadowSoftDelta}`);

    // 4. Built-In Rust Rigid-Body Physics
    const ph = res.physics;
    assert.equal(ph.bodyCount, 120, `${mode}: physics bodyCount=${ph.bodyCount}`);
    assert.equal(ph.dynamicCount, 120, `${mode}: physics dynamicCount=${ph.dynamicCount}`);
    assert.ok(ph.motionDelta > 3000, `${mode}: physics falling motionDelta=${ph.motionDelta}`);
    assert.ok(ph.totalContacts > 20, `${mode}: physics must resolve real contacts (got ${ph.totalContacts})`);
    assert.ok(ph.meanEndY < ph.meanStartY - 1.5, `${mode}: spheres must fall (${ph.meanStartY} -> ${ph.meanEndY})`);
    assert.ok(ph.minEndY >= -0.08, `${mode}: spheres must not tunnel below floor_y=0 (minEndY=${ph.minEndY})`);

    // 5. Procedural PBR Textures
    const tx = res.proceduralTextures;
    for (const kind of ['carbon_fiber', 'brick', 'wood', 'hex_grid']) {
      assert.ok(tx.presets[kind].texDelta > 2000, `${mode}: ${kind} texDelta=${tx.presets[kind].texDelta}`);
      assert.ok(tx.presets[kind].faceStdLum > 4.0, `${mode}: ${kind} faceStdLum=${tx.presets[kind].faceStdLum}`);
    }
    assert.ok(tx.pairwise.carbonVsBrick > 2000, `${mode}: carbon_fiber vs brick delta=${tx.pairwise.carbonVsBrick}`);
    assert.ok(tx.pairwise.brickVsWood > 2000, `${mode}: brick vs wood delta=${tx.pairwise.brickVsWood}`);
    assert.ok(tx.pairwise.woodVsHex > 2000, `${mode}: wood vs hex_grid delta=${tx.pairwise.woodVsHex}`);

    // 6. CSG Boolean Subtract + QEM Simplify + Loop Subdivide
    const cg = res.csgLod;
    assert.equal(cg.csgWatertight, true, `${mode}: CSG box-sphere must be watertight (WT=OK)`);
    assert.equal(cg.csgBoundaryEdges, 0, `${mode}: CSG B=${cg.csgBoundaryEdges}`);
    assert.equal(cg.csgNonManifoldEdges, 0, `${mode}: CSG NM=${cg.csgNonManifoldEdges}`);
    assert.equal(cg.csgNonBlank, true, `${mode}: CSG cavity must render non-blank`);
    assert.ok(cg.csgVsBoxDelta > 300, `${mode}: CSG cavity must differ visually from plain box (${cg.csgVsBoxDelta})`);
    assert.ok(cg.simplifyReductionPct > 40.0, `${mode}: simplify(0.4) must cut tris > 40% (got ${cg.simplifyReductionPct}%)`);
    assert.ok(cg.simplifiedTriangles > 20, `${mode}: simplifiedTriangles=${cg.simplifiedTriangles}`);
    assert.equal(cg.simplifyNonBlank, true, `${mode}: simplified mesh must render non-blank`);
    assert.equal(cg.subdivideAfterTris, cg.subdivideBeforeTris * 4, `${mode}: subdivide(1) must quadruple triangles (${cg.subdivideBeforeTris} -> ${cg.subdivideAfterTris})`);
    assert.equal(cg.subdivideWatertight, true, `${mode}: subdivided mesh must stay watertight`);
    assert.equal(cg.subdivideBoundaryEdges, 0, `${mode}: subdivided B=${cg.subdivideBoundaryEdges}`);
    assert.equal(cg.subdivideNonManifoldEdges, 0, `${mode}: subdivided NM=${cg.subdivideNonManifoldEdges}`);
    assert.equal(cg.subdivideNonBlank, true, `${mode}: subdivided mesh must render non-blank`);

    // 7. Pure-Rust Monte Carlo Path Tracer
    const ptr = res.pathtrace;
    assert.equal(ptr.byteLength, 96 * 72 * 4, `${mode}: pathtrace byteLength=${ptr.byteLength}`);
    assert.ok(ptr.nonBlankPixels > 2500, `${mode}: pathtrace nonBlankPixels=${ptr.nonBlankPixels}`);
    assert.equal(ptr.gpuDrawCallsDuringPt, 0, `${mode}: pathtrace must make 0 GPU draw calls`);
    assert.ok(ptr.whiteBoxPixels > 80, `${mode}: pathtrace whiteBoxPixels=${ptr.whiteBoxPixels}`);
    assert.ok(ptr.meanR > ptr.meanB + 5.0, `${mode}: pathtrace indirect red GI bleed on white box failed (meanR=${ptr.meanR}, meanB=${ptr.meanB})`);
  } catch (err) {
    if (errors.length) console.error('Browser errors:', errors);
    throw err;
  } finally {
    await browser.close();
  }
}
