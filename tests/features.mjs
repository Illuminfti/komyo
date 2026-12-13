// Anti-Slop Pixel-Verified E2E Feature Verification for Komyo Wave 6 (WebGL 2 & WebGPU).
// CHROMIUM_PATH=/usr/bin/google-chrome node tests/features.mjs [webgl2|webgpu]
import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import { existsSync } from 'node:fs';
import { deflateSync } from 'node:zlib';
import { chromium } from 'playwright';

// ---------------------------------------------------------------------------
// Pure-Node PNG & glTF 2.0 Binary (GLB) fixture builders (zero external deps)
// ---------------------------------------------------------------------------

const CRC_TABLE = (() => {
  const t = new Uint32Array(256);
  for (let n = 0; n < 256; n++) {
    let c = n;
    for (let k = 0; k < 8; k++) c = (c & 1) ? (0xedb88320 ^ (c >>> 1)) : (c >>> 1);
    t[n] = c >>> 0;
  }
  return t;
})();

function crc32(buf) {
  let c = 0xffffffff;
  for (let i = 0; i < buf.length; i++) c = CRC_TABLE[(c ^ buf[i]) & 0xff] ^ (c >>> 8);
  return (c ^ 0xffffffff) >>> 0;
}

function pngChunk(type, data) {
  const typeBuf = Buffer.from(type, 'ascii');
  const lenBuf = Buffer.alloc(4);
  lenBuf.writeUInt32BE(data.length, 0);
  const crcBuf = Buffer.alloc(4);
  crcBuf.writeUInt32BE(crc32(Buffer.concat([typeBuf, data])), 0);
  return Buffer.concat([lenBuf, typeBuf, data, crcBuf]);
}

function encodeRgbaPng(width, height, rgbaFn) {
  const stride = width * 4 + 1;
  const raw = Buffer.alloc(stride * height);
  for (let y = 0; y < height; y++) {
    raw[y * stride] = 0; // filter None
    for (let x = 0; x < width; x++) {
      const [r, g, b, a] = rgbaFn(x, y, width, height);
      const o = y * stride + 1 + x * 4;
      raw[o] = r; raw[o + 1] = g; raw[o + 2] = b; raw[o + 3] = a;
    }
  }
  const ihdr = Buffer.alloc(13);
  ihdr.writeUInt32BE(width, 0);
  ihdr.writeUInt32BE(height, 4);
  ihdr[8] = 8; // bit depth
  ihdr[9] = 6; // color type RGBA
  ihdr[10] = 0; ihdr[11] = 0; ihdr[12] = 0;
  return Buffer.concat([
    Buffer.from([137, 80, 78, 71, 13, 10, 26, 10]),
    pngChunk('IHDR', ihdr),
    pngChunk('IDAT', deflateSync(raw, { level: 6 })),
    pngChunk('IEND', Buffer.alloc(0)),
  ]);
}

function packGlb(doc, binChunks) {
  const binRaw = Buffer.concat(binChunks);
  const binPad = Buffer.alloc((4 - (binRaw.length % 4)) % 4, 0);
  const binTotal = binRaw.length + binPad.length;
  doc.buffers = [{ byteLength: binTotal }];
  const jsonRaw = Buffer.from(JSON.stringify(doc));
  const jsonPad = Buffer.alloc((4 - (jsonRaw.length % 4)) % 4, 0x20);
  const jsonTotal = jsonRaw.length + jsonPad.length;
  const u32 = (...vals) => Buffer.from(new Uint32Array(vals).buffer);
  return Buffer.concat([
    u32(0x46546c67, 2, 28 + jsonTotal + binTotal, jsonTotal, 0x4e4f534a),
    jsonRaw,
    jsonPad,
    u32(binTotal, 0x004e4942),
    binRaw,
    binPad,
  ]);
}

function makeGlbWriter() {
  const chunks = [];
  const bufferViews = [];
  const accessors = [];
  let offset = 0;

  function pushBytes(buf) {
    const padLen = (4 - (offset % 4)) % 4;
    if (padLen) {
      chunks.push(Buffer.alloc(padLen, 0));
      offset += padLen;
    }
    const byteOffset = offset;
    chunks.push(buf);
    offset += buf.length;
    const viewIndex = bufferViews.length;
    bufferViews.push({ buffer: 0, byteOffset, byteLength: buf.length });
    return viewIndex;
  }

  function pushAccessor(typed, type, withBounds = false) {
    const bytes = Buffer.from(typed.buffer, typed.byteOffset, typed.byteLength);
    const bufferView = pushBytes(bytes);
    const comps = type === 'VEC4' ? 4 : type === 'VEC3' ? 3 : type === 'VEC2' ? 2 : 1;
    const componentType = typed instanceof Float32Array ? 5126
      : typed instanceof Uint32Array ? 5125
      : typed instanceof Uint16Array ? 5123 : 5121;
    const acc = { bufferView, componentType, count: typed.length / comps, type };
    if (withBounds) {
      const min = new Array(comps).fill(Infinity);
      const max = new Array(comps).fill(-Infinity);
      for (let i = 0; i < typed.length; i += comps) {
        for (let k = 0; k < comps; k++) {
          const v = typed[i + k];
          if (v < min[k]) min[k] = v;
          if (v > max[k]) max[k] = v;
        }
      }
      acc.min = min;
      acc.max = max;
    }
    return accessors.push(acc) - 1;
  }

  return { chunks, bufferViews, accessors, pushBytes, pushAccessor };
}

// Synthetic textured GLB: 32x32 4-quadrant high-contrast RGBA PNG (Red, Green, Blue, Gold).
function buildTexturedGlb() {
  const w = makeGlbWriter();
  const pos = w.pushAccessor(new Float32Array([
    -0.6, -0.6, 0,
     0.6, -0.6, 0,
     0.6,  0.6, 0,
    -0.6,  0.6, 0,
  ]), 'VEC3', true);
  const norm = w.pushAccessor(new Float32Array([
    0, 0, 1, 0, 0, 1, 0, 0, 1, 0, 0, 1,
  ]), 'VEC3');
  const uv = w.pushAccessor(new Float32Array([
    0, 1, 1, 1, 1, 0, 0, 0,
  ]), 'VEC2');
  const idx = w.pushAccessor(new Uint16Array([0, 1, 2, 0, 2, 3]), 'SCALAR');

  const png = encodeRgbaPng(32, 32, (x, y, width, height) => {
    const right = x >= width / 2;
    const bottom = y >= height / 2;
    if (!right && !bottom) return [235, 42, 42, 255];   // Top-left: red
    if (right && !bottom) return [36, 214, 82, 255];    // Top-right: green
    if (!right && bottom) return [42, 112, 245, 255];   // Bottom-left: blue
    return [245, 192, 32, 255];                         // Bottom-right: gold
  });
  const imgView = w.pushBytes(png);

  const doc = {
    asset: { version: '2.0' },
    bufferViews: w.bufferViews,
    accessors: w.accessors,
    images: [{ mimeType: 'image/png', bufferView: imgView }],
    textures: [{ source: 0 }],
    materials: [{
      name: 'quadrant_tex',
      pbrMetallicRoughness: {
        baseColorTexture: { index: 0 },
        metallicFactor: 0.0,
        roughnessFactor: 0.8,
      },
      doubleSided: true,
    }],
    meshes: [{
      primitives: [{
        attributes: { POSITION: pos, NORMAL: norm, TEXCOORD_0: uv },
        indices: idx,
        material: 0,
      }],
    }],
    nodes: [{ name: 'textured_quad', mesh: 0 }],
    scenes: [{ nodes: [0] }],
    scene: 0,
  };
  return packGlb(doc, w.chunks);
}

// Synthetic GLB with Morph Target (POSITION + NORMAL deltas) and full TRS + CUBICSPLINE + weights clip.
function buildTrsCubicMorphGlb() {
  const w = makeGlbWriter();
  const pos = w.pushAccessor(new Float32Array([
    -0.32, -0.32, 0,
     0.32, -0.32, 0,
     0.32,  0.32, 0,
    -0.32,  0.32, 0,
  ]), 'VEC3', true);
  const norm = w.pushAccessor(new Float32Array([
    0, 0, 1, 0, 0, 1, 0, 0, 1, 0, 0, 1,
  ]), 'VEC3');
  const idx = w.pushAccessor(new Uint16Array([0, 1, 2, 0, 2, 3]), 'SCALAR');

  const morphPos = w.pushAccessor(new Float32Array([
    -0.42, -0.28, 0.15,
     0.42, -0.28, 0.15,
     0.42,  0.42, 0.15,
    -0.42,  0.42, 0.15,
  ]), 'VEC3', true);
  const morphNorm = w.pushAccessor(new Float32Array([
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
  ]), 'VEC3');

  const times = w.pushAccessor(new Float32Array([0.0, 0.5, 1.0]), 'SCALAR', true);
  // CUBICSPLINE translation: 3 keyframes * (inTangent, value, outTangent) = 9 VEC3s.
  const transOut = w.pushAccessor(new Float32Array([
    0, 0, 0,      0.0, 0.0, 0.0,    0.55, 0.25, 0,
    0, 0, 0,      0.38, 0.22, 0.0,  0, 0, 0,
    -0.55, -0.25, 0, 0.0, 0.0, 0.0, 0, 0, 0,
  ]), 'VEC3');
  // CUBICSPLINE rotation: 9 VEC4s (rest -> ~40 deg Z -> rest).
  const s = Math.sin(0.35), c = Math.cos(0.35);
  const rotOut = w.pushAccessor(new Float32Array([
    0, 0, 0, 0,  0, 0, 0, 1,  0, 0, 0, 0,
    0, 0, 0, 0,  0, 0, s, c,  0, 0, 0, 0,
    0, 0, 0, 0,  0, 0, 0, 1,  0, 0, 0, 0,
  ]), 'VEC4');
  // LINEAR scale: 3 VEC3s.
  const scaleOut = w.pushAccessor(new Float32Array([
    1.0, 1.0, 1.0,
    1.32, 1.32, 1.32,
    1.0, 1.0, 1.0,
  ]), 'VEC3');
  // LINEAR morph weights: 3 SCALARs (1 target per keyframe).
  const weightsOut = w.pushAccessor(new Float32Array([0.0, 1.0, 0.0]), 'SCALAR');

  const doc = {
    asset: { version: '2.0' },
    bufferViews: w.bufferViews,
    accessors: w.accessors,
    materials: [{
      name: 'morph_teal',
      pbrMetallicRoughness: {
        baseColorFactor: [0.12, 0.85, 0.92, 1.0],
        metallicFactor: 0.08,
        roughnessFactor: 0.45,
      },
      doubleSided: true,
    }],
    meshes: [{
      weights: [0.0],
      primitives: [{
        attributes: { POSITION: pos, NORMAL: norm },
        indices: idx,
        material: 0,
        targets: [{ POSITION: morphPos, NORMAL: morphNorm }],
      }],
    }],
    nodes: [{
      name: 'morph_card',
      mesh: 0,
      translation: [0, 0, 0],
      rotation: [0, 0, 0, 1],
      scale: [1, 1, 1],
    }],
    animations: [{
      name: 'trs_cubic_morph',
      channels: [
        { sampler: 0, target: { node: 0, path: 'translation' } },
        { sampler: 1, target: { node: 0, path: 'rotation' } },
        { sampler: 2, target: { node: 0, path: 'scale' } },
        { sampler: 3, target: { node: 0, path: 'weights' } },
      ],
      samplers: [
        { input: times, output: transOut, interpolation: 'CUBICSPLINE' },
        { input: times, output: rotOut, interpolation: 'CUBICSPLINE' },
        { input: times, output: scaleOut, interpolation: 'LINEAR' },
        { input: times, output: weightsOut, interpolation: 'LINEAR' },
      ],
    }],
    scenes: [{ nodes: [0] }],
    scene: 0,
  };
  return packGlb(doc, w.chunks);
}

const origin = 'https://komyo-features.test';
const files = new Map([
  ['/', ['text/html', '<!doctype html><link rel="icon" href="data:,"><style>body{margin:0}canvas{display:block;width:320px;height:240px}</style><canvas id="stage" width="320" height="240"></canvas>']],
  ['/stage.js', ['text/javascript', await readFile('web/stage.js')]],
  ['/pkg/komyo.js', ['text/javascript', await readFile('web/pkg/komyo.js')]],
  ['/pkg/komyo_bg.wasm', ['application/wasm', await readFile('web/pkg/komyo_bg.wasm')]],
  ['/textured.glb', ['model/gltf-binary', buildTexturedGlb()]],
  ['/trs-morph.glb', ['model/gltf-binary', buildTrsCubicMorphGlb()]],
]);
if (existsSync('web/controls.js')) {
  files.set('/controls.js', ['text/javascript', await readFile('web/controls.js')]);
}

// ---------------------------------------------------------------------------
// Browser-side pixel-verified E2E suite (runs identically on WebGL 2 & WebGPU)
// ---------------------------------------------------------------------------

async function runSuite() {
  const stageMod = await import('/stage.js');
  const { Stage } = stageMod;
  const komyoPkg = await import('/pkg/komyo.js');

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

  const meanRegionLum = (px, x0, y0, x1, y1) => {
    let sum = 0, count = 0;
    for (let y = y0; y < y1; y++) {
      for (let x = x0; x < x1; x++) {
        const o = (y * W + x) * 4;
        sum += 0.2126 * px[o] + 0.7152 * px[o + 1] + 0.0722 * px[o + 2];
        count++;
      }
    }
    return count ? sum / count : 0;
  };

  const meanRegionRgb = (px, x0, y0, x1, y1) => {
    let r = 0, g = 0, b = 0, n = 0;
    for (let y = y0; y < y1; y++) {
      for (let x = x0; x < x1; x++) {
        const o = (y * W + x) * 4;
        r += px[o]; g += px[o + 1]; b += px[o + 2]; n++;
      }
    }
    return n ? [r / n, g / n, b / n] : [0, 0, 0];
  };

  // =========================================================================
  // 1. SAH-BVH raycast & pick (hit sphere/box, miss sky, distance/normal, TLAS move)
  // =========================================================================
  const sBvh = await Stage.boot('#stage', {
    light: 'studio',
    camera: { mode: 'look_at', eye: [0, 0.6, 3.6], target: [0, 0.6, 0], fovDeg: 40 },
    entities: [
      { id: 'orb', shape: { type: 'sphere', radius: 0.6, segments: 32, rings: 20 }, at: [0, 0.6, 0], material: 'ceramic' },
      { id: 'crate', shape: { type: 'box', size: [0.8, 0.8, 0.8] }, at: [1.5, 0.5, -0.6], material: 'gold' },
    ],
  });
  const backend = sBvh.inspect().backend;
  sBvh.render();

  const hitSphere = sBvh.raycast([0, 0.6, 3.6], [0, 0, -1]);
  const hitBox = sBvh.raycast([1.5, 0.5, 3.6], [0, 0, -1]);
  const missSky = sBvh.raycast([0, 0.6, 3.6], [0, 1, 0]);
  const pickCenter = sBvh.pick(W / 2, H / 2);
  const pickCorner = sBvh.pick(4, 4);

  // Move orb aside and verify TLAS updates immediately.
  sBvh.move('orb', { at: [-2.2, 0.6, 0] });
  const afterMoveMiss = sBvh.raycast([0, 0.6, 3.6], [0, 0, -1]);
  const afterMoveHit = sBvh.raycast([-2.2, 0.6, 3.6], [0, 0, -1]);
  sBvh.dispose();

  const bvh = {
    hitSphere: hitSphere ? {
      distance: hitSphere.distance,
      point: hitSphere.point,
      normal: hitSphere.normal,
      entity: hitSphere.entity ?? hitSphere.id ?? null,
    } : null,
    hitBox: hitBox ? {
      distance: hitBox.distance,
      normal: hitBox.normal,
      entity: hitBox.entity ?? hitBox.id ?? null,
    } : null,
    missSky,
    pickCenter: pickCenter ? {
      distance: pickCenter.distance,
      point: pickCenter.point,
      entity: pickCenter.entity ?? pickCenter.id ?? null,
    } : null,
    pickCorner,
    afterMoveMiss,
    afterMoveHitDist: afterMoveHit ? afterMoveHit.distance : null,
  };

  // =========================================================================
  // 2. Multi-light (dir + 4 colored point + spot lights)
  // =========================================================================
  const sLights = await Stage.boot(makeCanvas(), {
    camera: { mode: 'look_at', eye: [0, 2.2, 4.6], target: [0, 0.45, 0], fovDeg: 42 },
    entities: [
      { id: 'floor', shape: { type: 'plane', width: 9, depth: 9 }, at: [0, 0, 0], material: { color: '#cccccc', roughness: 0.78, metallic: 0.05 } },
      { id: 'left_ball', shape: { type: 'sphere', radius: 0.55 }, at: [-1.4, 0.55, 0], material: { color: '#e5e5e5', roughness: 0.45, metallic: 0.1 } },
      { id: 'mid_ball', shape: { type: 'sphere', radius: 0.55 }, at: [0, 0.55, 0], material: { color: '#e5e5e5', roughness: 0.45, metallic: 0.1 } },
      { id: 'right_ball', shape: { type: 'sphere', radius: 0.55 }, at: [1.4, 0.55, 0], material: { color: '#e5e5e5', roughness: 0.45, metallic: 0.1 } },
    ],
  }, { skipInit: true });

  sLights.setEnvironment({
    lights: [
      { kind: 'directional', direction: [0, -1, -0.2], color: [1, 1, 1], intensity: 0.3 },
    ],
    ambient_sky: [0.05, 0.05, 0.06],
    ambient_ground: [0.02, 0.02, 0.03],
    ambient_intensity: 0.1,
  });
  const pxDimLight = readPixels(sLights);

  sLights.setEnvironment({
    lights: [
      { kind: 'directional', direction: [-0.3, -0.9, -0.3], color: [1.0, 0.96, 0.9], intensity: 0.4 },
      { kind: 'point', position: [-2.1, 1.3, 1.2], color: [1.0, 0.12, 0.12], intensity: 12.0, range: 9.0 },
      { kind: 'point', position: [2.1, 1.3, 1.2], color: [0.12, 1.0, 0.22], intensity: 12.0, range: 9.0 },
      { kind: 'point', position: [-1.8, 1.4, -1.6], color: [0.15, 0.35, 1.0], intensity: 10.0, range: 9.0 },
      { kind: 'point', position: [1.8, 1.4, -1.6], color: [1.0, 0.80, 0.12], intensity: 10.0, range: 9.0 },
      { kind: 'spot', position: [0.0, 3.2, 0.8], direction: [0.0, -0.95, -0.3], color: [0.25, 0.95, 1.0], intensity: 16.0, range: 12.0, inner_cone: 0.22, outer_cone: 0.48 },
    ],
    ambient_sky: [0.05, 0.05, 0.06],
    ambient_ground: [0.02, 0.02, 0.03],
    ambient_intensity: 0.1,
  });
  const pxMultiLight = readPixels(sLights);
  const leftRgb = meanRegionRgb(pxMultiLight, 10, 70, 120, 190);
  const rightRgb = meanRegionRgb(pxMultiLight, 200, 70, 310, 190);
  sLights.dispose();

  const multilight = {
    pixelDelta: diffCount(pxDimLight, pxMultiLight, 8),
    leftRedMinusGreen: Number((leftRgb[0] - leftRgb[1]).toFixed(2)),
    rightGreenMinusRed: Number((rightRgb[1] - rightRgb[0]).toFixed(2)),
  };

  // =========================================================================
  // 3. Physical PBR, Procedural Sky, Exp2 Fog, HDR Bloom (halo outside!), AgX
  // =========================================================================

  // 3a. Physical PBR (strict isolated A/B per feature: clearcoat, sheen, iridescence, transmission + IBL)
  const sPbr = await Stage.boot(makeCanvas(), {
    camera: { mode: 'look_at', eye: [0, 0.3, 2.7], target: [0, 0.3, 0], fovDeg: 40 },
    entities: [
      { id: 'bg_bar', shape: { type: 'box', size: [2.8, 0.5, 0.2] }, at: [0, 0.3, -1.5], material: { preset: 'unlit', color: '#ff8822' } },
      { id: 'hero_orb', shape: { type: 'sphere', radius: 0.72, segments: 36, rings: 24 }, at: [0, 0.3, 0], material: { color: '#1b2030', metallic: 0.0, roughness: 0.72 } },
    ],
  }, { skipInit: true });
  sPbr.setIbl('studio', 1.2);
  const pxBaseClearcoat = readPixels(sPbr);
  sPbr.material('hero_orb', { color: '#1b2030', metallic: 0.0, roughness: 0.72, clearcoat: 1.0, clearcoatRoughness: 0.05 });
  const pxPbrClearcoat = readPixels(sPbr);

  sPbr.material('hero_orb', { color: '#1b2030', metallic: 0.0, roughness: 0.82, clearcoat: 0.0, sheen: [0, 0, 0] });
  const pxBaseSheen = readPixels(sPbr);
  sPbr.material('hero_orb', { color: '#1b2030', metallic: 0.0, roughness: 0.82, clearcoat: 0.0, sheen: [0.95, 0.35, 0.85], sheenRoughness: 0.35 });
  const pxPbrSheen = readPixels(sPbr);

  sPbr.material('hero_orb', { color: '#262b38', metallic: 0.25, roughness: 0.32, clearcoat: 0.0, sheen: [0, 0, 0], iridescence: 0.0 });
  const pxBaseIrid = readPixels(sPbr);
  sPbr.material('hero_orb', { color: '#262b38', metallic: 0.25, roughness: 0.32, clearcoat: 0.0, sheen: [0, 0, 0], iridescence: 1.0 });
  const pxPbrIrid = readPixels(sPbr);

  sPbr.material('hero_orb', { color: '#c8e4ff', metallic: 0.0, roughness: 0.08, iridescence: 0.0, transmission: 0.0, ior: 1.5, blend: true });
  const pxBaseTrans = readPixels(sPbr);
  sPbr.material('hero_orb', { color: '#c8e4ff', metallic: 0.0, roughness: 0.08, iridescence: 0.0, transmission: 0.92, ior: 1.5, blend: true });
  const pxPbrTrans = readPixels(sPbr);
  sPbr.dispose();

  // 3b. Procedural Sky (atmospheric, night)
  const sSky = await Stage.boot(makeCanvas(), {
    camera: { mode: 'look_at', eye: [0, 0.7, 3.0], target: [0, 1.5, -4.0], fovDeg: 50 },
    entities: [
      { id: 'ground', shape: { type: 'plane', width: 6, depth: 6 }, at: [0, 0, -2], material: 'matte_clay' },
    ],
  }, { skipInit: true });
  sSky.setSky('solid', { color: '#050608' });
  const pxSkySolid = readPixels(sSky);
  sSky.setSky('atmospheric', { sunDirection: [0.35, 0.38, -0.85] });
  const pxSkyAtmos = readPixels(sSky);
  sSky.setSky('night', { sunDirection: [0.2, -0.4, -0.9] });
  const pxSkyNight = readPixels(sSky);
  sSky.dispose();

  // 3c. Exp2 Fog (near vs far depth attenuation check)
  const sFog = await Stage.boot(makeCanvas(), {
    camera: { mode: 'look_at', eye: [0, 0.9, 4.2], target: [0.2, 0.5, -4.0], fovDeg: 42 },
    entities: [
      { id: 'near_box', shape: { type: 'box', size: [1.0, 1.0, 1.0] }, at: [-0.9, 0.5, 0.2], material: { color: '#dd2222', roughness: 0.6 } },
      { id: 'far_box', shape: { type: 'box', size: [2.2, 2.2, 2.2] }, at: [2.1, 0.9, -11.0], material: { color: '#dd2222', roughness: 0.6 } },
    ],
  }, { skipInit: true });
  sFog.setSky('solid', { color: '#10141c' });
  sFog.setFog({ mode: 'none' });
  const pxFogOff = readPixels(sFog);
  sFog.setFog({ mode: 'exp2', color: '#dce8f8', density: 0.14 });
  const pxFogExp2 = readPixels(sFog);
  const measureBoxFog = (x0, y0, x1, y1) => {
    let sum = 0, n = 0;
    for (let y = y0; y < y1; y++) {
      for (let x = x0; x < x1; x++) {
        const o = (y * W + x) * 4;
        if (pxFogOff[o] <= pxFogOff[o + 2] + 30) continue;
        sum += Math.abs(pxFogExp2[o] - pxFogOff[o]) + Math.abs(pxFogExp2[o + 1] - pxFogOff[o + 1]) + Math.abs(pxFogExp2[o + 2] - pxFogOff[o + 2]);
        n++;
      }
    }
    return { meanShift: n ? sum / (n * 3) : 0, pixels: n };
  };
  const nearFog = measureBoxFog(20, 40, 160, 220);
  const farFog = measureBoxFog(160, 40, 310, 220);
  const nearDelta = nearFog.meanShift;
  const farDelta = farFog.meanShift;
  sFog.dispose();

  // 3d. HDR Bloom (strict anti-slop proof: halo pixels strictly OUTSIDE emissive silhouette!)
  const sBloom = await Stage.boot(makeCanvas(), {
    camera: { mode: 'look_at', eye: [0, 0, 3.6], target: [0, 0, 0], fovDeg: 40 },
    entities: [
      { id: 'sun_core', shape: { type: 'sphere', radius: 0.36, segments: 24, rings: 16 }, at: [0, 0, 0], material: { color: '#331100', emissive: '#ffaa33', emissiveIntensity: 8.0, roughness: 0.3 } },
    ],
  }, { skipInit: true });
  sBloom.setSky('solid', { color: '#000000' });
  sBloom.setBloom({ intensity: 0.0, threshold: 0.8, radius: 1.5 });
  const pxBloomOff = readPixels(sBloom);
  sBloom.setBloom({ intensity: 1.4, threshold: 0.8, radius: 1.6 });
  const pxBloomOn = readPixels(sBloom);
  let bloomCorePixels = 0, bloomHaloPixels = 0;
  for (let i = 0; i < pxBloomOff.length; i += 4) {
    const lumOff = 0.2126 * pxBloomOff[i] + 0.7152 * pxBloomOff[i + 1] + 0.0722 * pxBloomOff[i + 2];
    const lumOn = 0.2126 * pxBloomOn[i] + 0.7152 * pxBloomOn[i + 1] + 0.0722 * pxBloomOn[i + 2];
    if (lumOff > 12) bloomCorePixels++;
    else if (lumOff <= 4 && lumOn > 8) bloomHaloPixels++;
  }
  sBloom.dispose();

  // 3e. AgX vs ACES vs Reinhard Tonemapper
  const sTone = await Stage.boot(makeCanvas(), {
    camera: { mode: 'look_at', eye: [0, 0.7, 3.2], target: [0, 0.4, 0], fovDeg: 42 },
    entities: [
      { id: 'glow_l', shape: { type: 'sphere', radius: 0.45 }, at: [-0.7, 0.4, 0], material: { color: '#ff2200', emissive: '#ff4411', emissiveIntensity: 4.5 } },
      { id: 'glow_r', shape: { type: 'box', size: [0.8, 0.8, 0.8] }, at: [0.7, 0.4, 0], material: { color: '#2266ff', emissive: '#2288ff', emissiveIntensity: 4.0 } },
    ],
  }, { skipInit: true });
  sTone.setTonemap('aces', { exposure: 1.0 });
  const pxAces = readPixels(sTone);
  sTone.setTonemap('agx', { exposure: 1.0 });
  const pxAgx = readPixels(sTone);
  sTone.setTonemap('reinhard', { exposure: 1.0 });
  const pxReinhard = readPixels(sTone);
  sTone.dispose();

  const visual = {
    clearcoatDelta: diffCount(pxBaseClearcoat, pxPbrClearcoat, 4),
    sheenDelta: diffCount(pxBaseSheen, pxPbrSheen, 4),
    iridescenceDelta: diffCount(pxBaseIrid, pxPbrIrid, 4),
    transmissionDelta: diffCount(pxBaseTrans, pxPbrTrans, 4),
    skyAtmosDelta: diffCount(pxSkySolid, pxSkyAtmos, 8),
    skyNightDelta: diffCount(pxSkyAtmos, pxSkyNight, 8),
    skyAtmosTopLum: Number(meanRegionLum(pxSkyAtmos, 0, 0, W, Math.floor(H / 2)).toFixed(2)),
    skyNightTopLum: Number(meanRegionLum(pxSkyNight, 0, 0, W, Math.floor(H / 2)).toFixed(2)),
    fogDelta: diffCount(pxFogOff, pxFogExp2, 8),
    fogNearPixels: nearFog.pixels,
    fogFarPixels: farFog.pixels,
    fogNearMeanShift: Number(nearDelta.toFixed(2)),
    fogFarMeanShift: Number(farDelta.toFixed(2)),
    bloomCorePixels,
    bloomHaloPixels,
    agxVsAcesDelta: diffCount(pxAces, pxAgx, 5),
    agxVsReinhardDelta: diffCount(pxAgx, pxReinhard, 5),
  };

  // =========================================================================
  // 4. New Procedural Geometries + Komyo-Pipe DSL + CameraControls + 2,000 Particles
  // =========================================================================

  // 4a. All 6 new procedural geometries via JS Stage API
  const sGeo = await Stage.boot(makeCanvas(), {
    light: 'studio',
    entities: [
      { id: 'terr', shape: { type: 'terrain', size: 8, divisions: 24, height: 0.7, seed: 7 }, at: [0, -0.6, 0], material: 'matte_clay' },
      { id: 'rbox', shape: { type: 'roundedBox', size: [0.8, 0.8, 0.8], radius: 0.14, segments: 4 }, at: [-1.8, 0.6, 0], material: 'brushed_titanium' },
      { id: 'knot', shape: { type: 'torusKnot', p: 2, q: 3, radius: 0.45, tube: 0.12 }, at: [-0.6, 0.7, 0], material: 'gold' },
      { id: 'tub', shape: { type: 'tube', points: [[-0.4, 0, 0], [0, 0.5, 0.2], [0.4, 0.2, -0.2], [0.7, 0.7, 0]], radius: 0.09, closed: false }, at: [0.6, 0.4, 0], material: 'chrome' },
      { id: 'vase', shape: { type: 'lathe', points: [[0.0, 0.0], [0.32, 0.05], [0.22, 0.35], [0.38, 0.7], [0.25, 0.9], [0.0, 0.9]], segments: 24 }, at: [1.8, 0.2, 0], material: 'ceramic' },
      { id: 'ext', shape: { type: 'extrude', points: [[0, 0], [0.6, 0], [0.6, 0.25], [0.25, 0.25], [0.25, 0.6], [0, 0.6]], depth: 0.25, bevel: 0.03 }, at: [0, 0.6, 1.3], material: 'obsidian' },
    ],
  }, { skipInit: true });
  sGeo.focus('knot', { fill: 0.45, yawDeg: 22, pitchDeg: 24 });
  const geoReport = sGeo.inspect();
  const geoVerify = sGeo.verify({ nonBlank: true });
  const geoManifold = {
    rbox: sGeo.checkManifold('rbox').watertight,
    knot: sGeo.checkManifold('knot').watertight,
    tub: sGeo.checkManifold('tub').watertight,
    vase: sGeo.checkManifold('vase').watertight,
    ext: sGeo.checkManifold('ext').watertight,
  };
  sGeo.dispose();

  // 4b. Komyo-Pipe DSL with Wave 6 shapes + env + physical PBR + raycast_hits assert
  const sPipe = await Stage.boot(makeCanvas(), {}, { skipInit: true });
  const pipeRes = sPipe.eval(`
    ground = terrain(8, 16, 0.4, seed=3) | mat("matte_clay") | place(0, -0.5, 0)
    core   = rounded_box(0.9, 0.9, 0.9, r=0.14) | mat(color=#2244cc, clearcoat=1.0, iridescence=0.6) | place(0, 0.6, 0)
    knot   = torus_knot(2, 3, 0.42, 0.10) | mat("gold") | place(1.3, 0.7, 0)
    dir_light(dir=(-0.4, -0.8, -0.4), color=#fff4e8, intensity=1.6)
    point_light(-1.6, 1.4, 1.2, color=#ff4466, intensity=8.0, range=10.0)
    spot_light(pos=(0, 3.0, 2.0), dir=(0, -0.8, -0.6), color=#eef6ff, intensity=6.0, range=12.0, inner=0.25, outer=0.55)
    sky("atmospheric")
    fog("exp2", color=#cbd8ee, density=0.025)
    bloom(intensity=0.45, threshold=1.0, radius=1.0)
    tonemap("agx", exposure=1.05)
    ibl("studio", intensity=0.8)
    camera(fov=42) | frame(core, fill=0.52, az=25, el=18)
    assert(in_view(core), raycast_hits((0, 0.6, 4.0), (0, 0, -1), core))
  `);
  const pipeVerify = sPipe.verify({ nonBlank: true });

  // 4c. CameraControls damped orbit + focus tween + Catmull-Rom spline path on sPipe
  const controls = sPipe.attachControls({ damping: 0.14 });
  const pxCtrlStart = readPixels(sPipe);
  controls.orbitBy(0.85, 0.2);
  for (let i = 0; i < 12; i++) {
    controls.update(1 / 30);
    controls.applyToStage(sPipe);
  }
  const pxCtrlOrbit = readPixels(sPipe);
  controls.focus([0, 0.6, 0], 2.8, -1.1, 0.55, { duration: 0.4 });
  for (let i = 0; i < 16; i++) {
    controls.update(1 / 30);
    controls.applyToStage(sPipe);
  }
  const pxCtrlFocus = readPixels(sPipe);
  controls.playPath([
    { eye: [3.2, 1.5, 2.8], target: [0, 0.6, 0] },
    { eye: [0.0, 2.4, 3.8], target: [0, 0.6, 0] },
    { eye: [-3.2, 1.2, 2.5], target: [0, 0.6, 0] },
  ], { duration: 1.0, loop: false });
  controls.update(0.25);
  controls.applyToStage(sPipe);
  const pxPathA = readPixels(sPipe);
  controls.update(0.5);
  controls.applyToStage(sPipe);
  const pxPathB = readPixels(sPipe);
  controls.dispose();
  sPipe.dispose();

  // 4d. 2,000-particle system motion pixel delta
  const sPart = await Stage.boot(makeCanvas(), {
    camera: { mode: 'look_at', eye: [0, 1.6, 6.4], target: [0, 1.2, 0], fovDeg: 45 },
  }, { skipInit: true });
  sPart.setSky('solid', { color: '#05060a' });
  const partEmitterId = sPart.addParticles({
    origin: [0, 0.2, 0],
    spread: [0.5, 0.2, 0.5],
    velocity: [0, 3.2, 0],
    velocityJitter: [1.1, 0.9, 1.1],
    gravity: [0, -2.0, 0],
    drag: 0.2,
    turbulence: 1.6,
    rate: 1600,
    lifetime: [1.4, 2.4],
    size: [0.12, 0.04],
    colorStart: [1.0, 0.72, 0.22, 1.0],
    colorEnd: [0.25, 0.55, 1.0, 0.0],
    maxParticles: 2000,
    seed: 19,
    additive: true,
    burst: 2000,
  });
  // Prime camera view so billboards orient toward [0, 1.6, 6.4].
  sPart.render();
  for (let i = 0; i < 20; i++) sPart.step(1 / 60);
  const pxPart0 = readPixels(sPart);
  let partActiveCount = 0;
  for (let i = 0; i < 12; i++) partActiveCount = sPart.step(1 / 60);
  const pxPart1 = readPixels(sPart);
  const partMotionDelta = diffCount(pxPart0, pxPart1, 8);
  sPart.dispose();

  const geoPipeControlsParticles = {
    geoEntityCount: geoReport.entities.length,
    geoTriangles: geoReport.triangles,
    geoNonBlank: geoVerify.pass,
    geoManifold,
    pipeOk: pipeRes.ok,
    pipeNonBlank: pipeVerify.pass,
    ctrlOrbitDelta: diffCount(pxCtrlStart, pxCtrlOrbit, 6),
    ctrlFocusDelta: diffCount(pxCtrlOrbit, pxCtrlFocus, 6),
    ctrlPathDeltaA: diffCount(pxCtrlFocus, pxPathA, 6),
    ctrlPathDeltaB: diffCount(pxPathA, pxPathB, 6),
    partEmitterId,
    partActiveCount,
    partMotionDelta,
  };

  // =========================================================================
  // 5. Async addGlbAsync vs Sync addGlb (synthetic textured GLB, 0 visual diff!)
  // =========================================================================
  const texGlbBytes = new Uint8Array(await (await fetch('/textured.glb')).arrayBuffer());
  const camTex = { mode: 'look_at', eye: [0, 0, 2.2], target: [0, 0, 0], fovDeg: 40 };

  if (typeof komyoPkg.World?.extractGlbImages !== 'function') {
    throw Error('WASM build missing World.extractGlbImages for addGlbAsync');
  }
  const sAsync = await Stage.boot(makeCanvas(), { light: 'studio', camera: camTex }, { skipInit: true });
  await sAsync.addGlbAsync(texGlbBytes, { id: 'tex_quad', animated: false, clips: false });
  const pxAsync = readPixels(sAsync);
  sAsync.dispose();

  const sSync = await Stage.boot(makeCanvas(), { light: 'studio', camera: camTex }, { skipInit: true });
  await sSync.addGlb(texGlbBytes, { id: 'tex_quad', animated: false, clips: false });
  const pxSync = readPixels(sSync);
  sSync.dispose();

  let redPx = 0, greenPx = 0, bluePx = 0, goldPx = 0;
  for (let i = 0; i < pxAsync.length; i += 4) {
    const r = pxAsync[i], g = pxAsync[i + 1], b = pxAsync[i + 2];
    if (r > 100 && r > g + 40 && r > b + 40) redPx++;
    else if (g > 100 && g > r + 40 && g > b + 20) greenPx++;
    else if (b > 100 && b > r + 40) bluePx++;
    else if (r > 110 && g > 85 && r > b + 60 && g > b + 40) goldPx++;
  }
  const asyncGlb = {
    diffVsSync: diffCount(pxAsync, pxSync, 0),
    quadrantColors: { redPx, greenPx, bluePx, goldPx },
  };

  // =========================================================================
  // 6. Full GLB TRS + CubicSpline + Morph Target playback & exact return to rest
  // =========================================================================
  const morphGlbBytes = new Uint8Array(await (await fetch('/trs-morph.glb')).arrayBuffer());
  const cMorph = makeCanvas();
  const viewerMorph = await komyoPkg.Viewer.create(cMorph);
  viewerMorph.resize(W, H);
  const wMorph = new komyoPkg.World();
  const rootMat = new Float32Array([1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]);
  const morphActorId = wMorph.addGlb(morphGlbBytes, rootMat, false);
  viewerMorph.mount(wMorph);

  // Fixed orthographic-style / perspective camera facing Z=0 card.
  const camViewMorph = new Float32Array([
    1.1, 0, 0, 0,
    0, 1.4667, 0, 0,
    0, 0, -0.5, 0,
    0, 0, 0.5, 1,
    0, 0, 2.5,
  ]);
  const readViewerPx = () => {
    viewerMorph.drawCamera(camViewMorph, 0, 0, false);
    const oc = new OffscreenCanvas(W, H);
    const ctx = oc.getContext('2d', { willReadFrequently: true });
    ctx.drawImage(cMorph, 0, 0);
    return new Uint8ClampedArray(ctx.getImageData(0, 0, W, H).data);
  };

  const pxMorphRest = readViewerPx();
  viewerMorph.setMorphWeights(morphActorId, new Float32Array([1.0]));
  const pxMorphOnly = readViewerPx();
  viewerMorph.setMorphWeights(morphActorId, new Float32Array([0.0]));
  const pxMorphReset = readViewerPx();

  // Exercise FullClip TRS + CubicSpline + Morph weight sampling at t=0.25, t=0.5, and t=1.0.
  const clip = komyoPkg.FullClip.fromGlb(morphGlbBytes, 0, false);
  const clipDuration = clip.duration;
  const clipNodeCount = clip.nodeCount;
  const clipWeightCount = clip.weightCount;
  const transBuf = new Float32Array(clipNodeCount * 3);
  const rotBuf = new Float32Array(clipNodeCount * 4);
  const scaleBuf = new Float32Array(clipNodeCount * 3);
  const weightBuf = new Float32Array(clipWeightCount);
  const matBuf = new Float32Array(16);

  // Sample at t=0.25 to verify CUBICSPLINE Hermite tangent evaluation (non-linear vs 0.19).
  clip.sample(0.25, transBuf, rotBuf, scaleBuf, weightBuf);
  const cubicTransXAtQuarter = transBuf[0];

  // Sample at t=0.5 (peak TRS + CubicSpline + morph weight=1.0).
  clip.sample(0.5, transBuf, rotBuf, scaleBuf, weightBuf);
  clip.nodeMatrix(0, matBuf);
  viewerMorph.moveActor(morphActorId, matBuf);
  viewerMorph.setMorphWeights(morphActorId, weightBuf);
  const pxClipMid = readViewerPx();

  // Sample at t=1.0 (exact return to rest).
  clip.sample(1.0, transBuf, rotBuf, scaleBuf, weightBuf);
  clip.nodeMatrix(0, matBuf);
  viewerMorph.moveActor(morphActorId, matBuf);
  viewerMorph.setMorphWeights(morphActorId, weightBuf);
  const pxClipEnd = readViewerPx();

  const clipPeakDelta = diffCount(pxMorphRest, pxClipMid, 6);
  const clipReturnDelta = diffCount(pxMorphRest, pxClipEnd, 0);
  clip.free();
  viewerMorph.free();

  const trsMorph = {
    morphOnlyDelta: diffCount(pxMorphRest, pxMorphOnly, 6),
    morphResetDelta: diffCount(pxMorphRest, pxMorphReset, 0),
    clipDuration,
    clipNodeCount,
    clipWeightCount,
    cubicTransXAtQuarter,
    clipPeakDelta,
    clipReturnDelta,
  };

  return { backend, bvh, multilight, visual, geoPipeControlsParticles, asyncGlb, trsMorph };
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

    // 1. SAH-BVH raycast & pick
    const { bvh } = res;
    assert.ok(bvh.hitSphere, `${mode}: raycast must hit foreground sphere`);
    assert.ok(Math.abs(bvh.hitSphere.distance - 3.0) < 0.06, `${mode}: sphere hit distance=${bvh.hitSphere.distance}`);
    assert.ok(bvh.hitSphere.normal[2] > 0.9, `${mode}: sphere normal=${bvh.hitSphere.normal}`);
    assert.equal(bvh.hitSphere.entity, 'orb', `${mode}: sphere hit entity=${bvh.hitSphere.entity}`);
    assert.ok(bvh.hitBox, `${mode}: raycast must hit box`);
    assert.equal(bvh.hitBox.entity, 'crate', `${mode}: box hit entity=${bvh.hitBox.entity}`);
    assert.ok(Math.abs(bvh.hitBox.distance - 3.8) < 0.06, `${mode}: box hit distance=${bvh.hitBox.distance}`);
    assert.ok(bvh.hitBox.normal[2] > 0.95, `${mode}: box normal=${bvh.hitBox.normal}`);
    assert.equal(bvh.missSky, null, `${mode}: upward ray into sky must miss`);
    assert.ok(
      bvh.pickCenter &&
      bvh.pickCenter.entity === 'orb' &&
      bvh.pickCenter.point &&
      Math.abs(bvh.pickCenter.point[2] - 0.6) < 0.08 &&
      bvh.pickCenter.distance > 2.5 &&
      bvh.pickCenter.distance <= 3.06,
      `${mode}: pick center must hit orb surface (got ${JSON.stringify(bvh.pickCenter)})`,
    );
    assert.equal(bvh.pickCorner, null, `${mode}: pick empty corner must miss`);
    assert.equal(bvh.afterMoveMiss, null, `${mode}: moved sphere must invalidate BVH TLAS`);
    assert.ok(bvh.afterMoveHitDist !== null && Math.abs(bvh.afterMoveHitDist - 3.0) < 0.06, `${mode}: moved sphere must hit at new location`);

    // 2. Multi-light
    assert.ok(res.multilight.pixelDelta > 2000, `${mode}: multi-light pixelDelta=${res.multilight.pixelDelta}`);
    assert.ok(res.multilight.leftRedMinusGreen > 5, `${mode}: left red point light shift=${res.multilight.leftRedMinusGreen}`);
    assert.ok(res.multilight.rightGreenMinusRed > 5, `${mode}: right green point light shift=${res.multilight.rightGreenMinusRed}`);

    // 3. Physical PBR, Sky, Fog, HDR Bloom, AgX
    const v = res.visual;
    assert.ok(v.clearcoatDelta > 100, `${mode}: clearcoatDelta=${v.clearcoatDelta}`);
    assert.ok(v.sheenDelta > 100, `${mode}: sheenDelta=${v.sheenDelta}`);
    assert.ok(v.iridescenceDelta > 100, `${mode}: iridescenceDelta=${v.iridescenceDelta}`);
    assert.ok(v.transmissionDelta > 150, `${mode}: transmissionDelta=${v.transmissionDelta}`);
    assert.ok(v.skyAtmosDelta > 3000, `${mode}: skyAtmosDelta=${v.skyAtmosDelta}`);
    assert.ok(v.skyNightDelta > 3000, `${mode}: skyNightDelta=${v.skyNightDelta}`);
    assert.ok(v.skyAtmosTopLum > v.skyNightTopLum + 20, `${mode}: atmospheric sky must be brighter than night sky`);
    assert.ok(v.fogDelta > 1000, `${mode}: fogDelta=${v.fogDelta}`);
    assert.ok(v.fogNearPixels > 100 && v.fogFarPixels > 100, `${mode}: fog boxes must both be visible (${v.fogNearPixels}, ${v.fogFarPixels})`);
    assert.ok(v.fogFarMeanShift > v.fogNearMeanShift, `${mode}: exp2 fog must shift far box (${v.fogFarMeanShift}) more than near box (${v.fogNearMeanShift})`);
    assert.ok(v.bloomCorePixels > 300, `${mode}: bloomCorePixels=${v.bloomCorePixels}`);
    assert.ok(v.bloomHaloPixels > 100, `${mode}: HDR bloom must emit halo pixels OUTSIDE emissive silhouette (got ${v.bloomHaloPixels})`);
    assert.ok(v.agxVsAcesDelta > 200, `${mode}: agxVsAcesDelta=${v.agxVsAcesDelta}`);
    assert.ok(v.agxVsReinhardDelta > 200, `${mode}: agxVsReinhardDelta=${v.agxVsReinhardDelta}`);

    // 4. Procedural geos + Pipe + CameraControls + 2,000 Particles
    const g = res.geoPipeControlsParticles;
    assert.equal(g.geoEntityCount, 6, `${mode}: all 6 new procedural geometries spawned`);
    assert.ok(g.geoTriangles > 2000, `${mode}: geoTriangles=${g.geoTriangles}`);
    assert.equal(g.geoNonBlank, true, `${mode}: procedural geometries must render non-blank`);
    assert.equal(g.geoManifold.rbox, true, `${mode}: roundedBox must be watertight`);
    assert.equal(g.geoManifold.knot, true, `${mode}: torusKnot must be watertight`);
    assert.equal(g.geoManifold.tub, true, `${mode}: tube must be watertight`);
    assert.equal(g.geoManifold.vase, true, `${mode}: lathe must be watertight`);
    assert.equal(g.geoManifold.ext, true, `${mode}: extrude must be watertight`);
    assert.equal(g.pipeOk, true, `${mode}: Wave 6 Komyo-Pipe eval must pass`);
    assert.equal(g.pipeNonBlank, true, `${mode}: Pipe scene must render non-blank`);
    assert.ok(g.ctrlOrbitDelta > 300, `${mode}: CameraControls damped orbit pixel delta=${g.ctrlOrbitDelta}`);
    assert.ok(g.ctrlFocusDelta > 300, `${mode}: CameraControls focus tween pixel delta=${g.ctrlFocusDelta}`);
    assert.ok(g.ctrlPathDeltaA > 300 && g.ctrlPathDeltaB > 300, `${mode}: CameraControls playPath pixel deltas=${g.ctrlPathDeltaA},${g.ctrlPathDeltaB}`);
    assert.ok(g.partActiveCount >= 1200, `${mode}: particle active count=${g.partActiveCount}`);
    assert.ok(g.partMotionDelta > 150, `${mode}: particle motion pixel delta=${g.partMotionDelta}`);

    // 5. Async addGlbAsync vs Sync addGlb
    assert.equal(res.asyncGlb.diffVsSync, 0, `${mode}: addGlbAsync must have 0 visual diff vs sync addGlb`);
    const q = res.asyncGlb.quadrantColors;
    assert.ok(q.redPx > 100 && q.greenPx > 100 && q.bluePx > 100 && q.goldPx > 100,
      `${mode}: synthetic textured GLB must render all 4 quadrant colors: ${JSON.stringify(q)}`);

    // 6. Full GLB TRS + CubicSpline + Morph Target playback
    assert.ok(res.trsMorph.morphOnlyDelta > 100, `${mode}: morph target weight=1 must deform pixels (${res.trsMorph.morphOnlyDelta})`);
    assert.equal(res.trsMorph.morphResetDelta, 0, `${mode}: morph weight=0 must return exactly to rest`);
    assert.ok(res.trsMorph.clipDuration > 0.99, `${mode}: FullClip duration=${res.trsMorph.clipDuration}`);
    assert.equal(res.trsMorph.clipNodeCount, 1, `${mode}: FullClip nodeCount`);
    assert.equal(res.trsMorph.clipWeightCount, 1, `${mode}: FullClip weightCount`);
    assert.ok(Math.abs(res.trsMorph.cubicTransXAtQuarter - 0.224375) < 1e-3, `${mode}: CUBICSPLINE Hermite value at t=0.25=${res.trsMorph.cubicTransXAtQuarter}`);
    assert.ok(res.trsMorph.clipPeakDelta > 200, `${mode}: FullClip TRS+CubicSpline+Morph peak delta=${res.trsMorph.clipPeakDelta}`);
    assert.equal(res.trsMorph.clipReturnDelta, 0, `${mode}: FullClip t=1.0 must return exactly to rest`);
  } catch (err) {
    if (errors.length) console.error('Browser errors:', errors);
    throw err;
  } finally {
    await browser.close();
  }
}
