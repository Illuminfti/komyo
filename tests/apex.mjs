// Anti-Slop Pixel-Verified E2E Verification for Komyo v1.0 Apex (WebGL 2 & WebGPU).
// CHROMIUM_PATH=/usr/bin/google-chrome node tests/apex.mjs [webgl2|webgpu]
import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import path from 'node:path';
import { chromium } from 'playwright';

const pkgDir = process.env.PKG_DIR ? path.resolve(process.env.PKG_DIR) : 'web/pkg';
const origin = 'https://komyo-apex.test';
const files = new Map([
  ['/', ['text/html', '<!doctype html><link rel="icon" href="data:,"><style>body{margin:0}canvas{display:block;width:320px;height:240px}</style><canvas id="stage" width="320" height="240"></canvas>']],
  ['/stage.js', ['text/javascript', await readFile('web/stage.js')]],
  ['/audio.js', ['text/javascript', await readFile('web/audio.js')]],
  ['/runtime.js', ['text/javascript', await readFile('web/runtime.js')]],
  ['/controls.js', ['text/javascript', await readFile('web/controls.js')]],
  ['/three-adapter.js', ['text/javascript', await readFile('web/three-adapter.js')]],
  ['/three.js', ['text/javascript', await readFile('node_modules/three/build/three.module.js')]],
  ['/pkg/komyo.js', ['text/javascript', await readFile(path.join(pkgDir, 'komyo.js'))]],
  ['/pkg/komyo_bg.wasm', ['application/wasm', await readFile(path.join(pkgDir, 'komyo_bg.wasm'))]],
]);

// ---------------------------------------------------------------------------
// Browser-side pixel-verified v1.0 Apex suite (runs identically on WebGL 2 & WebGPU)
// ---------------------------------------------------------------------------

async function runSuite() {
  const { Stage, KSL, RollbackNet } = await import('/stage.js');
  const { importThree, cameraView } = await import('/three-adapter.js');
  const T = await import('/three.js');
  const komyoPkg = await import('/pkg/komyo.js');

  const W = 320;
  const H = 240;

  const makeCanvas = () => {
    const c = document.createElement('canvas');
    c.width = W;
    c.height = H;
    return c;
  };

  const readCanvasPixels = canvas => {
    const { width, height } = canvas;
    const oc = new OffscreenCanvas(width, height);
    const ctx = oc.getContext('2d', { willReadFrequently: true });
    ctx.drawImage(canvas, 0, 0);
    return new Uint8ClampedArray(ctx.getImageData(0, 0, width, height).data);
  };

  const readPixels = stage => {
    stage.render();
    return readCanvasPixels(stage.canvas);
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

  const diffCountInDisk = (a, b, cx, cy, radius, tol = 6) => {
    const r2 = radius * radius;
    let changed = 0;
    let total = 0;
    const x0 = Math.max(0, Math.floor(cx - radius));
    const x1 = Math.min(W - 1, Math.ceil(cx + radius));
    const y0 = Math.max(0, Math.floor(cy - radius));
    const y1 = Math.min(H - 1, Math.ceil(cy + radius));
    for (let y = y0; y <= y1; y++) {
      const dy = y - cy;
      for (let x = x0; x <= x1; x++) {
        const dx = x - cx;
        if (dx * dx + dy * dy > r2) continue;
        total++;
        const o = (y * W + x) * 4;
        if (Math.max(Math.abs(a[o] - b[o]), Math.abs(a[o + 1] - b[o + 1]), Math.abs(a[o + 2] - b[o + 2])) > tol) {
          changed++;
        }
      }
    }
    return { changed, total };
  };

  const regionRgbStats = (px, x0, y0, x1, y1) => {
    const lx0 = Math.max(0, Math.floor(x0));
    const ly0 = Math.max(0, Math.floor(y0));
    const lx1 = Math.min(W, Math.ceil(x1));
    const ly1 = Math.min(H, Math.ceil(y1));
    let sumR = 0, sumG = 0, sumB = 0, sumLum = 0, maxLum = 0, n = 0;
    for (let y = ly0; y < ly1; y++) {
      for (let x = lx0; x < lx1; x++) {
        const o = (y * W + x) * 4;
        const r = px[o], g = px[o + 1], b = px[o + 2];
        const lum = 0.2126 * r + 0.7152 * g + 0.0722 * b;
        sumR += r;
        sumG += g;
        sumB += b;
        sumLum += lum;
        if (lum > maxLum) maxLum = lum;
        n++;
      }
    }
    if (!n) return { meanR: 0, meanG: 0, meanB: 0, meanLum: 0, maxLum: 0 };
    return {
      meanR: sumR / n,
      meanG: sumG / n,
      meanB: sumB / n,
      meanLum: sumLum / n,
      maxLum,
    };
  };

  const diskRgbStats = (px, cx, cy, radius) => {
    const r2 = radius * radius;
    const x0 = Math.max(0, Math.floor(cx - radius));
    const x1 = Math.min(W - 1, Math.ceil(cx + radius));
    const y0 = Math.max(0, Math.floor(cy - radius));
    const y1 = Math.min(H - 1, Math.ceil(cy + radius));
    let sumR = 0, sumG = 0, sumB = 0, sumLum = 0, maxLum = 0, n = 0;
    const lums = [];
    for (let y = y0; y <= y1; y++) {
      const dy = y - cy;
      for (let x = x0; x <= x1; x++) {
        const dx = x - cx;
        if (dx * dx + dy * dy > r2) continue;
        const o = (y * W + x) * 4;
        const r = px[o], g = px[o + 1], b = px[o + 2];
        const lum = 0.2126 * r + 0.7152 * g + 0.0722 * b;
        sumR += r;
        sumG += g;
        sumB += b;
        sumLum += lum;
        if (lum > maxLum) maxLum = lum;
        lums.push(lum);
        n++;
      }
    }
    if (!n) return { meanR: 0, meanG: 0, meanB: 0, meanLum: 0, maxLum: 0, p98Lum: 0 };
    lums.sort((a, b) => a - b);
    const p98Lum = lums[Math.min(lums.length - 1, Math.floor(lums.length * 0.98))];
    return {
      meanR: sumR / n,
      meanG: sumG / n,
      meanB: sumB / n,
      meanLum: sumLum / n,
      maxLum,
      p98Lum,
    };
  };

  const countFgVsCorner = (px, tol = 12) => {
    const bg = regionRgbStats(px, 2, 2, 20, 20);
    let fg = 0;
    for (let i = 0; i < px.length; i += 4) {
      if (
        Math.abs(px[i] - bg.meanR) > tol ||
        Math.abs(px[i + 1] - bg.meanG) > tol ||
        Math.abs(px[i + 2] - bg.meanB) > tol
      ) {
        fg++;
      }
    }
    return { fg, bg };
  };

  // Exact perspective projection helper (matches Komyo/Three right-handed Y-up camera).
  const projectToCanvas = (worldPt, eye, target, fovDeg, width = W, height = H) => {
    const cam = new T.PerspectiveCamera(fovDeg, width / height, 0.05, 500);
    cam.position.set(eye[0], eye[1], eye[2]);
    cam.lookAt(target[0], target[1], target[2]);
    cam.updateMatrixWorld(true);
    cam.updateProjectionMatrix();
    const v = new T.Vector3(worldPt[0], worldPt[1], worldPt[2]).project(cam);
    return {
      x: (v.x * 0.5 + 0.5) * width,
      y: (0.5 - v.y * 0.5) * height,
      z: v.z,
    };
  };

  // Genuine Antimatter15 32-byte-per-splat binary .splat encoder.
  const encodeSplatBinary = splats => {
    const buf = new ArrayBuffer(splats.length * 32);
    const dv = new DataView(buf);
    const u8 = new Uint8Array(buf);
    for (let i = 0; i < splats.length; i++) {
      const s = splats[i];
      const off = i * 32;
      dv.setFloat32(off + 0, s.pos[0], true);
      dv.setFloat32(off + 4, s.pos[1], true);
      dv.setFloat32(off + 8, s.pos[2], true);
      dv.setFloat32(off + 12, s.scale[0], true);
      dv.setFloat32(off + 16, s.scale[1], true);
      dv.setFloat32(off + 20, s.scale[2], true);
      u8[off + 24] = Math.max(0, Math.min(255, Math.round(s.rgba[0])));
      u8[off + 25] = Math.max(0, Math.min(255, Math.round(s.rgba[1])));
      u8[off + 26] = Math.max(0, Math.min(255, Math.round(s.rgba[2])));
      u8[off + 27] = Math.max(0, Math.min(255, Math.round(s.rgba[3])));
      const rot = s.rot || [1, 0, 0, 0];
      u8[off + 28] = Math.max(0, Math.min(255, Math.round(rot[0] * 128 + 128)));
      u8[off + 29] = Math.max(0, Math.min(255, Math.round(rot[1] * 128 + 128)));
      u8[off + 30] = Math.max(0, Math.min(255, Math.round(rot[2] * 128 + 128)));
      u8[off + 31] = Math.max(0, Math.min(255, Math.round(rot[3] * 128 + 128)));
    }
    return u8;
  };

  // Genuine Inria 3DGS format binary_little_endian 1.0 .ply encoder.
  const encodeInriaPlyBinary = splats => {
    const SH_C0 = 0.28209479177387814;
    const header = [
      'ply',
      'format binary_little_endian 1.0',
      `element vertex ${splats.length}`,
      'property float x',
      'property float y',
      'property float z',
      'property float f_dc_0',
      'property float f_dc_1',
      'property float f_dc_2',
      'property float opacity',
      'property float scale_0',
      'property float scale_1',
      'property float scale_2',
      'property float rot_0',
      'property float rot_1',
      'property float rot_2',
      'property float rot_3',
      'end_header\n',
    ].join('\n');
    const hdrBytes = new TextEncoder().encode(header);
    const stride = 14 * 4;
    const out = new Uint8Array(hdrBytes.length + splats.length * stride);
    out.set(hdrBytes, 0);
    const dv = new DataView(out.buffer, hdrBytes.length);
    for (let i = 0; i < splats.length; i++) {
      const s = splats[i];
      const off = i * stride;
      const a = Math.max(1e-4, Math.min(1 - 1e-4, s.opacity));
      const logit = Math.log(a / (1 - a));
      const rot = s.rot || [1, 0, 0, 0];
      dv.setFloat32(off + 0, s.pos[0], true);
      dv.setFloat32(off + 4, s.pos[1], true);
      dv.setFloat32(off + 8, s.pos[2], true);
      dv.setFloat32(off + 12, (s.color[0] - 0.5) / SH_C0, true);
      dv.setFloat32(off + 16, (s.color[1] - 0.5) / SH_C0, true);
      dv.setFloat32(off + 20, (s.color[2] - 0.5) / SH_C0, true);
      dv.setFloat32(off + 24, logit, true);
      dv.setFloat32(off + 28, Math.log(Math.max(1e-4, s.scale[0])), true);
      dv.setFloat32(off + 32, Math.log(Math.max(1e-4, s.scale[1])), true);
      dv.setFloat32(off + 36, Math.log(Math.max(1e-4, s.scale[2])), true);
      dv.setFloat32(off + 40, rot[0], true);
      dv.setFloat32(off + 44, rot[1], true);
      dv.setFloat32(off + 48, rot[2], true);
      dv.setFloat32(off + 52, rot[3], true);
    }
    return out;
  };

  // Genuine uncompressed OpenEXR v2 16-bit HALF RGB scanline encoder (matches src/hdr.rs).
  const encodeUncompressedExrHalf = (width, height, evalPixel) => {
    const toHalf = T.DataUtils.toHalfFloat;
    const chunks = [];
    const pushBytes = arr => chunks.push(arr instanceof Uint8Array ? arr : new Uint8Array(arr));
    const pushStr0 = s => {
      const b = new Uint8Array(s.length + 1);
      for (let i = 0; i < s.length; i++) b[i] = s.charCodeAt(i);
      chunks.push(b);
    };
    const pushU32 = v => {
      const b = new Uint8Array(4);
      new DataView(b.buffer).setUint32(0, v >>> 0, true);
      chunks.push(b);
    };
    const pushI32 = v => {
      const b = new Uint8Array(4);
      new DataView(b.buffer).setInt32(0, v | 0, true);
      chunks.push(b);
    };
    const pushAttr = (name, typeName, payload) => {
      pushStr0(name);
      pushStr0(typeName);
      pushI32(payload.length);
      pushBytes(payload);
    };

    // Magic + version 2 (single-part scanline)
    pushBytes([0x76, 0x2f, 0x31, 0x01]);
    pushU32(2);

    // chlist: B, G, R in alphabetical order (EXR_PIXEL_HALF = 1)
    const chParts = [];
    for (const chName of ['B', 'G', 'R']) {
      const rec = new Uint8Array(chName.length + 1 + 16);
      for (let i = 0; i < chName.length; i++) rec[i] = chName.charCodeAt(i);
      const dv = new DataView(rec.buffer, chName.length + 1);
      dv.setInt32(0, 1, true); // HALF
      dv.setInt32(4, 0, true); // pLinear + reserved
      dv.setInt32(8, 1, true); // xSampling
      dv.setInt32(12, 1, true); // ySampling
      chParts.push(rec);
    }
    chParts.push(new Uint8Array([0]));
    const chLen = chParts.reduce((s, a) => s + a.length, 0);
    const chlist = new Uint8Array(chLen);
    let chOff = 0;
    for (const a of chParts) { chlist.set(a, chOff); chOff += a.length; }

    const box2i = new Uint8Array(16);
    const bdv = new DataView(box2i.buffer);
    bdv.setInt32(0, 0, true);
    bdv.setInt32(4, 0, true);
    bdv.setInt32(8, width - 1, true);
    bdv.setInt32(12, height - 1, true);

    const f1 = new Uint8Array(4);
    new DataView(f1.buffer).setFloat32(0, 1.0, true);

    pushAttr('channels', 'chlist', chlist);
    pushAttr('compression', 'compression', new Uint8Array([0]));
    pushAttr('dataWindow', 'box2i', box2i);
    pushAttr('displayWindow', 'box2i', box2i);
    pushAttr('lineOrder', 'lineOrder', new Uint8Array([0]));
    pushAttr('pixelAspectRatio', 'float', f1);
    pushAttr('screenWindowCenter', 'v2f', new Uint8Array(8));
    pushAttr('screenWindowWidth', 'float', f1);
    pushBytes([0]); // end of header

    const headerLen = chunks.reduce((s, a) => s + a.length, 0);
    const rowBytes = width * 6;
    const chunkBytes = 8 + rowBytes;
    const firstChunkOffset = headerLen + height * 8;
    const totalBytes = firstChunkOffset + height * chunkBytes;
    const out = new Uint8Array(totalBytes);
    let off = 0;
    for (const c of chunks) { out.set(c, off); off += c.length; }

    const dv = new DataView(out.buffer);
    for (let y = 0; y < height; y++) {
      const chunkOff = firstChunkOffset + y * chunkBytes;
      dv.setUint32(off, chunkOff >>> 0, true);
      dv.setUint32(off + 4, Math.floor(chunkOff / 4294967296) >>> 0, true);
      off += 8;
    }

    for (let y = 0; y < height; y++) {
      dv.setInt32(off, y, true);
      dv.setInt32(off + 4, rowBytes, true);
      off += 8;
      const bOff = off;
      const gOff = off + width * 2;
      const rOff = off + width * 4;
      for (let x = 0; x < width; x++) {
        const [r, g, b] = evalPixel(x, y, width, height);
        dv.setUint16(bOff + x * 2, toHalf(Math.max(0, b)), true);
        dv.setUint16(gOff + x * 2, toHalf(Math.max(0, g)), true);
        dv.setUint16(rOff + x * 2, toHalf(Math.max(0, r)), true);
      }
      off += rowBytes;
    }
    return out;
  };

  // Genuine binary STL cube generator (84 + 12 * 50 = 684 bytes).
  const encodeBinaryStlCube = (half = 0.85) => {
    const h = half;
    const faces = [
      [[0, 0, 1],  [-h, -h, h], [h, -h, h], [h, h, h], [-h, h, h]],
      [[0, 0, -1], [h, -h, -h], [-h, -h, -h], [-h, h, -h], [h, h, -h]],
      [[1, 0, 0],  [h, -h, h], [h, -h, -h], [h, h, -h], [h, h, h]],
      [[-1, 0, 0], [-h, -h, -h], [-h, -h, h], [-h, h, h], [-h, h, -h]],
      [[0, 1, 0],  [-h, h, h], [h, h, h], [h, h, -h], [-h, h, -h]],
      [[0, -1, 0], [-h, -h, -h], [h, -h, -h], [h, -h, h], [-h, -h, h]],
    ];
    const tris = [];
    for (const [n, v0, v1, v2, v3] of faces) {
      tris.push([n, v0, v1, v2], [n, v0, v2, v3]);
    }
    const buf = new ArrayBuffer(84 + tris.length * 50);
    const dv = new DataView(buf);
    const u8 = new Uint8Array(buf);
    const tag = 'Komyo Apex Binary STL Cube';
    for (let i = 0; i < tag.length; i++) u8[i] = tag.charCodeAt(i);
    dv.setUint32(80, tris.length, true);
    let off = 84;
    for (const [n, a, b, c] of tris) {
      const vals = [...n, ...a, ...b, ...c];
      for (let k = 0; k < 12; k++) dv.setFloat32(off + k * 4, vals[k], true);
      dv.setUint16(off + 48, 0, true);
      off += 50;
    }
    return u8;
  };

  // =========================================================================
  // 1. KSL Custom Shader (Vertex Displacement + Procedural FBM/Voronoi/Fresnel + Post)
  // =========================================================================
  const sKsl = await Stage.boot('#stage', {
    light: 'studio',
    camera: { mode: 'look_at', eye: [0, 0.35, 4.2], target: [0, 0, 0], fovDeg: 45 },
    entities: [
      {
        id: 'ksl_box',
        shape: { type: 'box', size: [1.0, 1.0, 1.0] },
        at: [0, 0, 0],
        material: { color: '#64748b', roughness: 0.45, metallic: 0.1 },
      },
    ],
  });
  const backend = sKsl.inspect().backend;
  sKsl.setSky('solid', { color: '#080b12' });
  const pxKslBase = readPixels(sKsl);

  // Build strict original silhouette mask of the undisplaced box.
  const baseBg = regionRgbStats(pxKslBase, 2, 2, 18, 18);
  const origBoxMask = new Uint8Array(W * H);
  for (let i = 0; i < W * H; i++) {
    const o = i * 4;
    if (
      Math.abs(pxKslBase[o] - baseBg.meanR) > 10 ||
      Math.abs(pxKslBase[o + 1] - baseBg.meanG) > 10 ||
      Math.abs(pxKslBase[o + 2] - baseBg.meanB) > 10
    ) {
      origBoxMask[i] = 1;
    }
  }

  const uvScaled = KSL.mul(KSL.uv(), 5.0);
  const fbmVal = KSL.fbm2d(uvScaled, 4);
  const vorVal = KSL.voronoi2d(KSL.mul(KSL.uv(), 4.5));
  const fresVal = KSL.fresnel(2.2);
  const p0 = KSL.param(0);
  const p1 = KSL.param(1);
  const pattern = KSL.mix(fbmVal, vorVal, 0.45);
  const colA = KSL.vec3(0.08, 0.72, 0.95);
  const colB = KSL.vec3(1.0, 0.32, 0.08);
  const matGraph = KSL.material({
    name: 'apex_disp_fbm',
    vertexOffset: KSL.mul(KSL.normal(), KSL.mul(KSL.float(0.62), p0)),
    baseColor: KSL.mix(colA, colB, KSL.clamp(KSL.add(KSL.mul(pattern, 0.6), KSL.mul(p1, 0.6)), 0, 1)),
    emissive: KSL.mul(KSL.vec3(0.25, 0.85, 1.0), KSL.add(KSL.mul(fresVal, 0.8), KSL.mul(p0, 0.45))),
    roughness: KSL.clamp(KSL.mix(0.25, 0.65, fbmVal), 0.1, 0.9),
  });

  sKsl.setCustomShader(0, matGraph);
  sKsl.setMaterial('ksl_box', { customShader: 0, customParams: [0.0, 0.0, 0, 0, 0, 0, 0, 0] });
  const pxKslP0 = readPixels(sKsl);

  // Update param(0) & param(1) live with ZERO shader recompile!
  sKsl.setMaterial('ksl_box', { customShader: 0, customParams: [1.0, 1.0, 0, 0, 0, 0, 0, 0] });
  const pxKslP1 = readPixels(sKsl);

  let vertexDispDelta = 0;
  for (let i = 0; i < W * H; i++) {
    if (origBoxMask[i]) continue;
    const o = i * 4;
    if (
      Math.max(
        Math.abs(pxKslP1[o] - pxKslP0[o]),
        Math.abs(pxKslP1[o + 1] - pxKslP0[o + 1]),
        Math.abs(pxKslP1[o + 2] - pxKslP0[o + 2]),
      ) > 10
    ) {
      vertexDispDelta++;
    }
  }
  const paramDelta = diffCount(pxKslP0, pxKslP1, 8);

  const postGraph = KSL.post({
    name: 'apex_warm_tint',
    color: KSL.clamp(
      KSL.add(KSL.mul(KSL.sceneColor(), KSL.vec3(1.25, 0.42, 0.22)), KSL.vec3(0.26, 0.05, 0.02)),
      0,
      1,
    ),
  });
  sKsl.setPostShader(postGraph);
  const pxKslPost = readPixels(sKsl);
  const postShaderDelta = diffCount(pxKslP1, pxKslPost, 8);

  sKsl.setPostShader(null);
  const pxKslRestored = readPixels(sKsl);
  const postRestoreDelta = diffCount(pxKslP1, pxKslRestored, 6);
  sKsl.dispose();

  const kslProof = {
    vertexDispDelta,
    paramDelta,
    postShaderDelta,
    postRestoreDelta,
  };

  // =========================================================================
  // 2. Native 3D Gaussian Splatting (.splat + .ply + 180-deg Depth Sort Flip)
  // =========================================================================
  const sSplat = await Stage.boot(makeCanvas(), {
    camera: { mode: 'look_at', eye: [0, 0, 3.6], target: [0, 0, 0], fovDeg: 45 },
  }, { skipInit: true });
  sSplat.setSky('solid', { color: '#080b12' });

  const splatBytes = encodeSplatBinary([
    { pos: [0, 0, 0.8], scale: [0.8, 0.8, 0.14], rgba: [255, 18, 18, 248], rot: [1, 0, 0, 0] },
    { pos: [0, 0, -0.8], scale: [0.8, 0.8, 0.14], rgba: [18, 255, 18, 248], rot: [1, 0, 0, 0] },
  ]);
  const splatInfo = sSplat.loadSplats(splatBytes, 'splat');
  sSplat.camera({ mode: 'look_at', eye: [0, 0, 3.6], target: [0, 0, 0], fovDeg: 45 });
  const pxSplatPosZ = readPixels(sSplat);
  const splatPosZStats = regionRgbStats(pxSplatPosZ, 140, 100, 180, 140);

  sSplat.camera({ mode: 'look_at', eye: [0, 0, -3.6], target: [0, 0, 0], fovDeg: 45 });
  const pxSplatNegZ = readPixels(sSplat);
  const splatNegZStats = regionRgbStats(pxSplatNegZ, 140, 100, 180, 140);

  // Real Inria binary .ply 3DGS buffer (Blue at +Z, Yellow at -Z so it clearly replaces .splat).
  const plySplatBytes = encodeInriaPlyBinary([
    { pos: [0, 0, 0.8], scale: [0.8, 0.8, 0.14], color: [0.02, 0.12, 1.0], opacity: 0.97, rot: [1, 0, 0, 0] },
    { pos: [0, 0, -0.8], scale: [0.8, 0.8, 0.14], color: [1.0, 0.95, 0.02], opacity: 0.97, rot: [1, 0, 0, 0] },
  ]);
  const plyInfo = sSplat.loadSplats(plySplatBytes, 'ply');
  sSplat.camera({ mode: 'look_at', eye: [0, 0, 3.6], target: [0, 0, 0], fovDeg: 45 });
  const pxPlyPosZ = readPixels(sSplat);
  const plyPosZStats = regionRgbStats(pxPlyPosZ, 140, 100, 180, 140);

  sSplat.camera({ mode: 'look_at', eye: [0, 0, -3.6], target: [0, 0, 0], fovDeg: 45 });
  const pxPlyNegZ = readPixels(sSplat);
  const plyNegZStats = regionRgbStats(pxPlyNegZ, 140, 100, 180, 140);

  // Procedural 5,000-splat cloud + orbit motion verification.
  const genInfo = sSplat.generateSplats(5000, 42);
  sSplat.camera({ mode: 'look_at', eye: [0, 1.6, 5.0], target: [0, 0, 0], fovDeg: 48 });
  const pxGen0 = readPixels(sSplat);
  const genFg = countFgVsCorner(pxGen0, 10).fg;

  sSplat.camera({ mode: 'look_at', eye: [4.0, 1.8, 3.0], target: [0, 0, 0], fovDeg: 48 });
  const pxGen1 = readPixels(sSplat);
  const genMotionDelta = diffCount(pxGen0, pxGen1, 8);
  sSplat.clearSplats();
  sSplat.dispose();

  const splatProof = {
    splatCount: splatInfo.count,
    posZR: Number(splatPosZStats.meanR.toFixed(2)),
    posZG: Number(splatPosZStats.meanG.toFixed(2)),
    negZR: Number(splatNegZStats.meanR.toFixed(2)),
    negZG: Number(splatNegZStats.meanG.toFixed(2)),
    plyCount: plyInfo.count,
    plyPosZB: Number(plyPosZStats.meanB.toFixed(2)),
    plyPosZR: Number(plyPosZStats.meanR.toFixed(2)),
    plyNegZR: Number(plyNegZStats.meanR.toFixed(2)),
    plyNegZG: Number(plyNegZStats.meanG.toFixed(2)),
    plyNegZB: Number(plyNegZStats.meanB.toFixed(2)),
    genCount: genInfo.count,
    genNonBlankPx: genFg,
    genMotionDelta,
  };

  // =========================================================================
  // 3. True Split-Sum GGX PMREM + SH9 IBL + .exr HDR Loader
  // =========================================================================
  const exrW = 128;
  const exrH = 64;
  const sunDirLen = Math.hypot(0.0, 0.24, 0.97);
  const sunDx = 0.0 / sunDirLen;
  const sunDy = 0.24 / sunDirLen;
  const sunDz = 0.97 / sunDirLen;

  const exrBytes = encodeUncompressedExrHalf(exrW, exrH, (x, y, w, h) => {
    const u = (x + 0.5) / w;
    const v = (y + 0.5) / h;
    const phi = (u - 0.5) * Math.PI * 2;
    const theta = v * Math.PI;
    const sinT = Math.sin(theta);
    const dx = sinT * Math.cos(phi);
    const dy = Math.cos(theta);
    const dz = sinT * Math.sin(phi);

    // Cool studio floor + soft sky dome for SH9 diffuse irradiance.
    let r = dy >= 0 ? 0.09 : 0.025;
    let g = dy >= 0 ? 0.12 : 0.04;
    let b = dy >= 0 ? 0.19 : 0.07;

    // Compact high-contrast HDR sun hotspot pointing toward the front of the spheres (+Z)
    // so GGX PMREM roughness mips (0.05 -> 0.45 -> 0.90) resolve cleanly without clipping white.
    const dotSun = Math.max(0, dx * sunDx + dy * sunDy + dz * sunDz);
    if (dotSun > 0.985) {
      const t = (dotSun - 0.985) / 0.015;
      const lobe = t * t * (3 - 2 * t);
      r += 4.5 * lobe;
      g += 4.2 * lobe;
      b += 3.6 * lobe;
    }
    return [r, g, b];
  });

  const exrEye = [0, 0.35, 5.4];
  const exrTarget = [0, -0.15, 0];
  const exrFov = 42;
  const sExr = await Stage.boot(makeCanvas(), {
    camera: { mode: 'look_at', eye: exrEye, target: exrTarget, fovDeg: exrFov },
    entities: [
      {
        id: 'metal_05',
        shape: { type: 'sphere', radius: 0.58, segments: 36, rings: 24 },
        at: [-1.55, 0.2, 0],
        material: { color: '#ffffff', metallic: 1.0, roughness: 0.05 },
      },
      {
        id: 'metal_45',
        shape: { type: 'sphere', radius: 0.58, segments: 36, rings: 24 },
        at: [0.0, 0.2, 0],
        material: { color: '#ffffff', metallic: 1.0, roughness: 0.45 },
      },
      {
        id: 'metal_90',
        shape: { type: 'sphere', radius: 0.58, segments: 36, rings: 24 },
        at: [1.55, 0.2, 0],
        material: { color: '#ffffff', metallic: 1.0, roughness: 0.90 },
      },
      {
        id: 'matte_sh9',
        shape: { type: 'sphere', radius: 0.48, segments: 32, rings: 20 },
        at: [0.0, -1.05, 0],
        material: { color: '#dce4f0', metallic: 0.0, roughness: 0.96 },
      },
    ],
  }, { skipInit: true });
  sExr.setEnvironment({
    lights: [],
    ambientSky: '#000000',
    ambientGround: '#000000',
    ambientIntensity: 0.001,
    iblIntensity: 0.0,
    skyMode: 'solid',
    skyColor: '#04060a',
  });
  const pxExrBefore = readPixels(sExr);

  const exrInfo = sExr.loadAsset(exrBytes, 'exr', { intensity: 1.2 });
  sExr.setEnvironment({
    lights: [],
    ambientSky: '#000000',
    ambientGround: '#000000',
    ambientIntensity: 0.001,
    iblIntensity: 1.2,
  });
  const pxExrAfter = readPixels(sExr);

  const p05 = projectToCanvas([-1.55, 0.2, 0], exrEye, exrTarget, exrFov);
  const p45 = projectToCanvas([0.0, 0.2, 0], exrEye, exrTarget, exrFov);
  const p90 = projectToCanvas([1.55, 0.2, 0], exrEye, exrTarget, exrFov);
  const pMatte = projectToCanvas([0.0, -1.05, 0], exrEye, exrTarget, exrFov);

  const st05 = diskRgbStats(pxExrAfter, p05.x, p05.y, 26);
  const st45 = diskRgbStats(pxExrAfter, p45.x, p45.y, 26);
  const st90 = diskRgbStats(pxExrAfter, p90.x, p90.y, 26);
  const stMatteBefore = diskRgbStats(pxExrBefore, pMatte.x, pMatte.y, 20);
  const stMatteAfter = diskRgbStats(pxExrAfter, pMatte.x, pMatte.y, 20);
  sExr.dispose();

  const exrIblProof = {
    exrKind: exrInfo.kind,
    exrWidth: exrInfo.width,
    exrHeight: exrInfo.height,
    peak05: Number(st05.maxLum.toFixed(2)),
    peak45: Number(st45.maxLum.toFixed(2)),
    peak90: Number(st90.maxLum.toFixed(2)),
    matteBeforeLum: Number(stMatteBefore.meanLum.toFixed(2)),
    matteAfterLum: Number(stMatteAfter.meanLum.toFixed(2)),
  };

  // =========================================================================
  // 4. Heitz LTC RectAreaLight + 128 Clustered Dynamic Lights
  // =========================================================================
  const sArea = await Stage.boot(makeCanvas(), {
    camera: { mode: 'look_at', eye: [0, 2.0, 5.2], target: [0, 0, 0], fovDeg: 44 },
    entities: [
      {
        id: 'gloss_floor',
        shape: { type: 'plane', size: [20, 20] },
        at: [0, 0, 0],
        material: { color: '#2b303a', roughness: 0.14, metallic: 0.45 },
      },
    ],
  }, { skipInit: true });
  sArea.setEnvironment({
    lights: [],
    ambientIntensity: 0.02,
    iblIntensity: 0.0,
    skyMode: 'solid',
    skyColor: '#05070b',
  });
  const pxAreaOff = readPixels(sArea);

  sArea.addAreaLight({
    at: [0, 1.5, -1.6],
    dir: [0, -0.7, 0.714],
    right: [1, 0, 0],
    up: [0, 0.714, 0.7],
    width: 4.0,
    height: 0.5,
    color: '#ffffff',
    intensity: 16.0,
    range: 28.0,
  });
  const pxAreaOn = readPixels(sArea);
  const areaLightDelta = diffCount(pxAreaOff, pxAreaOn, 8);

  // Measure horizontal vs vertical extent of the specular core on the floor.
  const floorYStart = Math.floor(H * 0.35);
  let peakAreaDiff = 0;
  for (let y = floorYStart; y < H - 4; y++) {
    for (let x = 4; x < W - 4; x++) {
      const o = (y * W + x) * 4;
      const l0 = 0.2126 * pxAreaOff[o] + 0.7152 * pxAreaOff[o + 1] + 0.0722 * pxAreaOff[o + 2];
      const l1 = 0.2126 * pxAreaOn[o] + 0.7152 * pxAreaOn[o + 1] + 0.0722 * pxAreaOn[o + 2];
      const d = l1 - l0;
      if (d > peakAreaDiff) peakAreaDiff = d;
    }
  }
  const coreThresh = Math.max(18, peakAreaDiff * 0.42);
  let hlMinX = W, hlMaxX = -1, hlMinY = H, hlMaxY = -1;
  for (let y = floorYStart; y < H - 4; y++) {
    for (let x = 4; x < W - 4; x++) {
      const o = (y * W + x) * 4;
      const l0 = 0.2126 * pxAreaOff[o] + 0.7152 * pxAreaOff[o + 1] + 0.0722 * pxAreaOff[o + 2];
      const l1 = 0.2126 * pxAreaOn[o] + 0.7152 * pxAreaOn[o + 1] + 0.0722 * pxAreaOn[o + 2];
      if (l1 - l0 >= coreThresh) {
        if (x < hlMinX) hlMinX = x;
        if (x > hlMaxX) hlMaxX = x;
        if (y < hlMinY) hlMinY = y;
        if (y > hlMaxY) hlMaxY = y;
      }
    }
  }
  const highlightWidth = hlMaxX >= hlMinX ? (hlMaxX - hlMinX + 1) : 0;
  const highlightHeight = hlMaxY >= hlMinY ? (hlMaxY - hlMinY + 1) : 0;
  sArea.dispose();

  // 128 Clustered Dynamic Colored Lights across a 16x8 hall grid.
  const sCluster = await Stage.boot(makeCanvas(), {
    camera: { mode: 'look_at', eye: [0, 16.0, 9.5], target: [0, 0, 0], fovDeg: 48 },
    entities: [
      {
        id: 'hall_floor',
        shape: { type: 'plane', size: [26, 20] },
        at: [0, 0, 0],
        material: { color: '#c4cad4', roughness: 0.55, metallic: 0.05 },
      },
    ],
  }, { skipInit: true });
  sCluster.setEnvironment({
    lights: [],
    ambientSky: '#000000',
    ambientGround: '#000000',
    ambientIntensity: 0.001,
    iblIntensity: 0.0,
    skyMode: 'solid',
    skyColor: '#04060a',
  });
  const px128Off = readPixels(sCluster);

  const lights128 = [];
  for (let row = 0; row < 8; row++) {
    for (let col = 0; col < 16; col++) {
      const x = (col - 7.5) * 1.45;
      const z = (row - 3.5) * 2.0;
      const color = col < 5 ? [1.0, 0.04, 0.04] : col < 11 ? [0.04, 1.0, 0.04] : [0.04, 0.14, 1.0];
      lights128.push({
        kind: 'point',
        position: [x, 1.45, z],
        color,
        intensity: 6.5,
        range: 3.6,
      });
    }
  }
  sCluster.setEnvironment({ lights: lights128 });
  const px128On = readPixels(sCluster);
  const lights128Delta = diffCount(px128Off, px128On, 8);
  const zoneRed = regionRgbStats(px128On, 24, 72, 92, 178);
  const zoneGreen = regionRgbStats(px128On, 126, 72, 194, 178);
  const zoneBlue = regionRgbStats(px128On, 228, 72, 296, 178);
  sCluster.dispose();

  const lightsProof = {
    areaLightDelta,
    peakAreaDiff: Number(peakAreaDiff.toFixed(2)),
    highlightWidth,
    highlightHeight,
    aspectRatio: highlightHeight > 0 ? Number((highlightWidth / highlightHeight).toFixed(2)) : 0,
    lightCount: lights128.length,
    lights128Delta,
    zoneRed: { r: Number(zoneRed.meanR.toFixed(2)), g: Number(zoneRed.meanG.toFixed(2)), b: Number(zoneRed.meanB.toFixed(2)) },
    zoneGreen: { r: Number(zoneGreen.meanR.toFixed(2)), g: Number(zoneGreen.meanG.toFixed(2)), b: Number(zoneGreen.meanB.toFixed(2)) },
    zoneBlue: { r: Number(zoneBlue.meanR.toFixed(2)), g: Number(zoneBlue.meanG.toFixed(2)), b: Number(zoneBlue.meanB.toFixed(2)) },
  };

  // =========================================================================
  // 5. 3-Cascade CSM + Omnidirectional Point-Light Shadow
  // =========================================================================
  const csmEye = [0.5, 4.5, 4.5];
  const csmTarget = [0.5, 0.0, -16.0];
  const csmFov = 50;
  const sunDir = [0.55, -0.78, -0.28];
  const sCsm = await Stage.boot(makeCanvas(), {
    camera: { mode: 'look_at', eye: csmEye, target: csmTarget, fovDeg: csmFov },
    entities: [
      {
        id: 'csm_floor',
        shape: { type: 'box', size: [20, 0.2, 60] },
        at: [0, -0.1, -20],
        material: { color: '#d4d8e0', roughness: 0.85, metallic: 0.0 },
      },
      {
        id: 'near_occ',
        shape: { type: 'box', size: [2.2, 2.8, 1.8] },
        at: [-2.0, 1.4, -2.0],
        material: { color: '#475569', roughness: 0.7, metallic: 0.0 },
      },
      {
        id: 'far_occ',
        shape: { type: 'box', size: [5.0, 5.5, 3.2] },
        at: [-3.0, 2.75, -28.0],
        material: { color: '#475569', roughness: 0.7, metallic: 0.0 },
      },
    ],
  }, { skipInit: true });
  sCsm.setEnvironment({
    lights: [{ kind: 'directional', direction: sunDir, color: '#ffffff', intensity: 3.2 }],
    ambientIntensity: 0.10,
    iblIntensity: 0.04,
    skyMode: 'solid',
    skyColor: '#0b0e14',
    shadowCascades: 3,
    shadowMapSize: 2048,
  });
  const pxCsmOcc = readPixels(sCsm);

  sCsm.setVisible('near_occ', false);
  sCsm.setVisible('far_occ', false);
  const pxCsmNoOcc = readPixels(sCsm);

  // Project expected shadow hit centers onto floor y = 0.
  const tNear = 1.4 / -sunDir[1];
  const nearHitWorld = [-2.0 + sunDir[0] * tNear, 0.0, -2.0 + sunDir[2] * tNear];
  const tFar = 2.75 / -sunDir[1];
  const farHitWorld = [-3.0 + sunDir[0] * tFar, 0.0, -28.0 + sunDir[2] * tFar];
  const nearScr = projectToCanvas(nearHitWorld, csmEye, csmTarget, csmFov);
  const farScr = projectToCanvas(farHitWorld, csmEye, csmTarget, csmFov);

  const nearLit = regionRgbStats(pxCsmNoOcc, nearScr.x - 6, nearScr.y - 6, nearScr.x + 6, nearScr.y + 6);
  const nearShad = regionRgbStats(pxCsmOcc, nearScr.x - 6, nearScr.y - 6, nearScr.x + 6, nearScr.y + 6);
  const farLit = regionRgbStats(pxCsmNoOcc, farScr.x - 4, farScr.y - 4, farScr.x + 4, farScr.y + 4);
  const farShad = regionRgbStats(pxCsmOcc, farScr.x - 4, farScr.y - 4, farScr.x + 4, farScr.y + 4);
  const nearShadowDrop = nearLit.meanLum - nearShad.meanLum;
  const farShadowDrop = farLit.meanLum - farShad.meanLum;
  sCsm.dispose();

  // Omnidirectional Point-Light Shadow (+X and -X walls simultaneously).
  const ptEye = [0, 0.35, 7.4];
  const ptTarget = [0, 0, -1.0];
  const ptFov = 58;
  const sPt = await Stage.boot(makeCanvas(), {
    camera: { mode: 'look_at', eye: ptEye, target: ptTarget, fovDeg: ptFov },
    entities: [
      {
        id: 'wall_pos_x',
        shape: { type: 'box', size: [0.3, 6.0, 8.0] },
        at: [4.2, 0, 0],
        material: { color: '#d8dce4', roughness: 0.85, metallic: 0.0 },
      },
      {
        id: 'wall_neg_x',
        shape: { type: 'box', size: [0.3, 6.0, 8.0] },
        at: [-4.2, 0, 0],
        material: { color: '#d8dce4', roughness: 0.85, metallic: 0.0 },
      },
      {
        id: 'wall_back',
        shape: { type: 'box', size: [8.8, 6.0, 0.3] },
        at: [0, 0, -4.1],
        material: { color: '#9aa4b2', roughness: 0.85, metallic: 0.0 },
      },
      {
        id: 'room_floor',
        shape: { type: 'box', size: [8.8, 0.3, 8.4] },
        at: [0, -3.0, 0],
        material: { color: '#9aa4b2', roughness: 0.85, metallic: 0.0 },
      },
      {
        id: 'blk_pos_x',
        shape: { type: 'box', size: [0.45, 1.6, 1.6] },
        at: [1.6, 0, 0],
        material: { color: '#334155', roughness: 0.8, metallic: 0.0 },
      },
      {
        id: 'blk_neg_x',
        shape: { type: 'box', size: [0.45, 1.6, 1.6] },
        at: [-1.6, 0, 0],
        material: { color: '#334155', roughness: 0.8, metallic: 0.0 },
      },
    ],
  }, { skipInit: true });
  sPt.setEnvironment({
    lights: [{ kind: 'point', position: [0, 0, 0], color: '#ffffff', intensity: 28.0, range: 16.0 }],
    ambientIntensity: 0.06,
    iblIntensity: 0.0,
    skyMode: 'solid',
    skyColor: '#06080d',
    pointShadowIndex: 0,
  });
  const pxPtOcc = readPixels(sPt);

  sPt.setVisible('blk_pos_x', false);
  sPt.setVisible('blk_neg_x', false);
  const pxPtNoOcc = readPixels(sPt);

  const posXScr = projectToCanvas([4.05, 0, 0], ptEye, ptTarget, ptFov);
  const negXScr = projectToCanvas([-4.05, 0, 0], ptEye, ptTarget, ptFov);
  const posXLit = regionRgbStats(pxPtNoOcc, posXScr.x - 6, posXScr.y - 6, posXScr.x + 6, posXScr.y + 6);
  const posXShad = regionRgbStats(pxPtOcc, posXScr.x - 6, posXScr.y - 6, posXScr.x + 6, posXScr.y + 6);
  const negXLit = regionRgbStats(pxPtNoOcc, negXScr.x - 6, negXScr.y - 6, negXScr.x + 6, negXScr.y + 6);
  const negXShad = regionRgbStats(pxPtOcc, negXScr.x - 6, negXScr.y - 6, negXScr.x + 6, negXScr.y + 6);
  const posXShadowDrop = posXLit.meanLum - posXShad.meanLum;
  const negXShadowDrop = negXLit.meanLum - negXShad.meanLum;
  sPt.dispose();

  const shadowProof = {
    nearShadowDrop: Number(nearShadowDrop.toFixed(2)),
    farShadowDrop: Number(farShadowDrop.toFixed(2)),
    posXShadowDrop: Number(posXShadowDrop.toFixed(2)),
    negXShadowDrop: Number(negXShadowDrop.toFixed(2)),
  };

  // =========================================================================
  // 6. Off-Screen renderToTexture + captureReflectionProbe (CubeCamera)
  // =========================================================================
  const sRtt = await Stage.boot(makeCanvas(), {
    light: 'studio',
    camera: { mode: 'look_at', eye: [0, 0, 3.4], target: [0, 0, 0], fovDeg: 45 },
    entities: [
      {
        id: 'monitor',
        shape: { type: 'box', size: [2.6, 2.0, 0.1] },
        at: [0, 0, 0],
        material: { color: '#ffffff', unlit: true },
      },
      {
        id: 'src_red',
        shape: { type: 'box', size: [1.15, 1.8, 0.6] },
        at: [29.35, 0, 0],
        material: { color: '#ff1010', emissive: '#ff1010', emissiveIntensity: 1.6, unlit: true },
      },
      {
        id: 'src_blue',
        shape: { type: 'box', size: [1.15, 1.8, 0.6] },
        at: [30.65, 0, 0],
        material: { color: '#1028ff', emissive: '#1028ff', emissiveIntensity: 1.6, unlit: true },
      },
    ],
  }, { skipInit: true });
  sRtt.setSky('solid', { color: '#070a10' });

  const darkRttRgba = new Uint8Array(128 * 128 * 4);
  for (let i = 0; i < darkRttRgba.length; i += 4) {
    darkRttRgba[i] = 12;
    darkRttRgba[i + 1] = 14;
    darkRttRgba[i + 2] = 18;
    darkRttRgba[i + 3] = 255;
  }
  const rttTexId = sRtt.addTexture(128, 128, darkRttRgba);
  sRtt.setMaterial('monitor', { baseMap: rttTexId, unlit: true, color: '#ffffff' });
  const pxRttBefore = readPixels(sRtt);

  sRtt.renderToTexture(rttTexId, { eye: [30, 0, 3.4], target: [30, 0, 0], fovDeg: 45 }, 128, 128);
  const pxRttAfter = readPixels(sRtt);
  const rttDelta = diffCount(pxRttBefore, pxRttAfter, 10);

  let rttRedPx = 0;
  let rttBluePx = 0;
  for (let y = 24; y < H - 24; y++) {
    for (let x = 40; x < W - 40; x++) {
      const o = (y * W + x) * 4;
      const r = pxRttAfter[o], g = pxRttAfter[o + 1], b = pxRttAfter[o + 2];
      if (r > g + 45 && r > b + 45) rttRedPx++;
      else if (b > r + 45 && b > g + 45) rttBluePx++;
    }
  }
  sRtt.dispose();

  // captureReflectionProbe (CubeCamera): bright magenta wall reflected on mirror sphere.
  const sProbe = await Stage.boot(makeCanvas(), {
    camera: { mode: 'look_at', eye: [0, 0, 3.2], target: [0, 0, 0], fovDeg: 46 },
    entities: [
      {
        id: 'mirror_orb',
        shape: { type: 'sphere', radius: 0.82, segments: 36, rings: 24 },
        at: [0, 0, 0],
        material: { color: '#ffffff', metallic: 1.0, roughness: 0.05, doubleSided: false },
      },
      {
        id: 'magenta_wall_side',
        shape: { type: 'box', size: [0.3, 6.5, 6.5] },
        at: [2.5, 0, 0.5],
        material: { color: '#ff00ff', emissive: '#ff00ff', emissiveIntensity: 2.6, doubleSided: true, unlit: true },
      },
      {
        id: 'magenta_wall_rear',
        shape: { type: 'box', size: [10.0, 6.5, 0.3] },
        at: [0, 0, 5.8],
        material: { color: '#ff00ff', emissive: '#ff00ff', emissiveIntensity: 2.6, doubleSided: true, unlit: true },
      },
    ],
  }, { skipInit: true });
  sProbe.setEnvironment({
    lights: [],
    ambientSky: '#000000',
    ambientGround: '#000000',
    ambientIntensity: 0.001,
    iblIntensity: 0.0,
    skyMode: 'solid',
    skyColor: '#05070c',
  });
  const pxProbeBefore = readPixels(sProbe);

  sProbe.setEnvironment({ iblIntensity: 1.25 });
  const probeTexId = sProbe.captureReflectionProbe([0, 0, 0], 64);
  const pxProbeAfter = readPixels(sProbe);

  const probeDisk = diffCountInDisk(pxProbeBefore, pxProbeAfter, W * 0.5, H * 0.5, 56, 8);
  const probeStatsBefore = diskRgbStats(pxProbeBefore, W * 0.5, H * 0.5, 56);
  const probeStatsAfter = diskRgbStats(pxProbeAfter, W * 0.5, H * 0.5, 56);
  const magentaBefore = (probeStatsBefore.meanR + probeStatsBefore.meanB) * 0.5 - probeStatsBefore.meanG;
  const magentaAfter = (probeStatsAfter.meanR + probeStatsAfter.meanB) * 0.5 - probeStatsAfter.meanG;
  sProbe.dispose();

  const rttProbeProof = {
    rttDelta,
    rttRedPx,
    rttBluePx,
    probeTexId,
    probeDelta: probeDisk.changed,
    magentaBefore: Number(magentaBefore.toFixed(2)),
    magentaAfter: Number(magentaAfter.toFixed(2)),
    magentaRise: Number((magentaAfter - magentaBefore).toFixed(2)),
  };

  // =========================================================================
  // 7. Automatic Mega-Buffer Batching (64 Distinct Heterogeneous Meshes -> <= 4 Draws)
  // =========================================================================
  const cMega = makeCanvas();
  const vMega = await komyoPkg.Viewer.create(cMega);
  const megaScene = new T.Scene();
  megaScene.background = new T.Color('#090d16');
  const megaSun = new T.DirectionalLight(0xfff4e4, 2.4);
  megaSun.position.set(6, 10, 8);
  megaScene.add(megaSun, megaSun.target, new T.AmbientLight(0x4a5a78, 0.7));

  const sharedPbrMat = new T.MeshStandardMaterial({ color: 0x5c92e6, roughness: 0.36, metalness: 0.25 });
  const megaGeoms = [];
  for (let i = 0; i < 64; i++) {
    const col = i % 8;
    const row = Math.floor(i / 8);
    const kind = i % 4;
    let g;
    if (kind === 0) {
      g = new T.BoxGeometry(0.45 + (i % 7) * 0.06, 0.55 + ((i * 3) % 9) * 0.08, 0.45 + ((i * 5) % 6) * 0.06);
    } else if (kind === 1) {
      g = new T.CylinderGeometry(0.18 + (i % 5) * 0.04, 0.26 + ((i * 2) % 5) * 0.04, 0.7 + (i % 6) * 0.09, 10 + (i % 7));
    } else if (kind === 2) {
      g = new T.ConeGeometry(0.28 + (i % 6) * 0.04, 0.75 + ((i * 7) % 5) * 0.1, 8 + (i % 6));
    } else {
      g = new T.SphereGeometry(0.28 + (i % 5) * 0.035, 10 + (i % 6), 8 + (i % 4));
    }
    megaGeoms.push(g);
    const m = new T.Mesh(g, sharedPbrMat);
    m.position.set((col - 3.5) * 1.15, 0.35 + (i % 3) * 0.12, (row - 3.5) * 1.15);
    m.rotation.y = i * 0.37;
    megaScene.add(m);
  }
  const megaBridge = importThree(vMega, megaScene);
  const megaCam = new T.PerspectiveCamera(46, W / H, 0.1, 100);
  megaCam.position.set(0, 7.6, 10.2);
  megaCam.lookAt(0, 0.2, 0);
  megaCam.updateMatrixWorld(true);
  vMega.drawCamera(cameraView(megaCam), 0, 0, false);
  const pxMega = readCanvasPixels(cMega);
  const megaStats = JSON.parse(vMega.stats());
  const megaFg = countFgVsCorner(pxMega, 10).fg;
  for (const g of megaGeoms) g.dispose();
  sharedPbrMat.dispose();
  vMega.free();

  const megaBatchProof = {
    geometries: megaStats.geometries,
    instances: megaStats.instances,
    draws: megaStats.draws,
    fgPixels: megaFg,
    warnings: megaBridge.warnings,
  };

  // =========================================================================
  // 8. GPU Morph Targets + .obj/.stl/.ply Loaders + Projected Decals + text3d
  // =========================================================================
  const sMorph = await Stage.boot(makeCanvas(), {
    light: 'studio',
    camera: { mode: 'look_at', eye: [0, 0.35, 4.4], target: [0, 0, 0], fovDeg: 45 },
    entities: [
      {
        id: 'morph_box',
        shape: { type: 'box', size: [0.95, 0.95, 0.95] },
        at: [0, 0, 0],
        material: { color: '#4c94e8', roughness: 0.4, metallic: 0.15 },
      },
    ],
  }, { skipInit: true });
  sMorph.setSky('solid', { color: '#080b12' });

  // Box primitive always has 24 vertices (6 faces x 4 corners).
  const morphVertCount = 24;
  const posDeltas = new Float32Array(2 * morphVertCount * 3);
  for (let v = 0; v < morphVertCount; v++) {
    // Target 0: shift +1.15 on X and +0.45 on Y
    posDeltas[v * 3 + 0] = 1.15;
    posDeltas[v * 3 + 1] = 0.45;
    posDeltas[v * 3 + 2] = 0.0;
    // Target 1: shift -1.15 on X and -0.45 on Y
    const o1 = (morphVertCount + v) * 3;
    posDeltas[o1 + 0] = -1.15;
    posDeltas[o1 + 1] = -0.45;
    posDeltas[o1 + 2] = 0.0;
  }
  sMorph.setMorphTargets('morph_box', 2, posDeltas);
  sMorph.setMorphWeights('morph_box', [0, 0]);
  const pxMorph0 = readPixels(sMorph);
  sMorph.setMorphWeights('morph_box', [1, 0]);
  const pxMorph1 = readPixels(sMorph);
  sMorph.setMorphWeights('morph_box', [0, 1]);
  const pxMorph2 = readPixels(sMorph);
  const morphDelta1 = diffCount(pxMorph0, pxMorph1, 8);
  const morphDelta2 = diffCount(pxMorph0, pxMorph2, 8);
  const morphCrossDelta = diffCount(pxMorph1, pxMorph2, 8);
  sMorph.dispose();

  // .obj + .mtl loader
  const objText = [
    'mtllib cube.mtl',
    'o apex_cube',
    'usemtl warm_orange',
    'v -0.85 -0.85  0.85',
    'v  0.85 -0.85  0.85',
    'v  0.85  0.85  0.85',
    'v -0.85  0.85  0.85',
    'v -0.85 -0.85 -0.85',
    'v  0.85 -0.85 -0.85',
    'v  0.85  0.85 -0.85',
    'v -0.85  0.85 -0.85',
    'f 1 2 3 4',
    'f 6 5 8 7',
    'f 2 6 7 3',
    'f 5 1 4 8',
    'f 4 3 7 8',
    'f 5 6 2 1',
  ].join('\n');
  const mtlText = [
    'newmtl warm_orange',
    'Kd 0.96 0.42 0.08',
    'Pr 0.35',
    'Pm 0.1',
  ].join('\n');

  const sObj = await Stage.boot(makeCanvas(), {
    light: 'studio',
    camera: { mode: 'look_at', eye: [2.3, 1.8, 2.9], target: [0, 0, 0], fovDeg: 45 },
  }, { skipInit: true });
  sObj.setSky('solid', { color: '#070a10' });
  const objInfo = sObj.loadAsset(objText, 'obj', { mtl: mtlText, autoFrame: false });
  const pxObj = readPixels(sObj);
  const objFg = countFgVsCorner(pxObj, 12).fg;
  const objCenter = regionRgbStats(pxObj, 130, 90, 190, 150);
  sObj.dispose();

  // Binary .stl loader
  const stlBytes = encodeBinaryStlCube(0.85);
  const sStl = await Stage.boot(makeCanvas(), {
    light: 'studio',
    camera: { mode: 'look_at', eye: [2.3, 1.8, 2.9], target: [0, 0, 0], fovDeg: 45 },
  }, { skipInit: true });
  sStl.setSky('solid', { color: '#070a10' });
  const stlInfo = sStl.loadAsset(stlBytes, 'stl', { autoFrame: false });
  const pxStl = readPixels(sStl);
  const stlFg = countFgVsCorner(pxStl, 12).fg;
  sStl.dispose();

  // Vertex-colored .ply mesh loader
  const plyMeshText = [
    'ply',
    'format ascii 1.0',
    'element vertex 8',
    'property float x',
    'property float y',
    'property float z',
    'property uchar red',
    'property uchar green',
    'property uchar blue',
    'element face 6',
    'property list uchar int vertex_indices',
    'end_header',
    '-0.85 -0.85  0.85 40 240 160',
    ' 0.85 -0.85  0.85 40 240 220',
    ' 0.85  0.85  0.85 60 255 180',
    '-0.85  0.85  0.85 30 230 200',
    '-0.85 -0.85 -0.85 40 220 140',
    ' 0.85 -0.85 -0.85 40 240 200',
    ' 0.85  0.85 -0.85 60 255 160',
    '-0.85  0.85 -0.85 30 230 180',
    '4 0 1 2 3',
    '4 5 4 7 6',
    '4 1 5 6 2',
    '4 4 0 3 7',
    '4 3 2 6 7',
    '4 4 5 1 0',
  ].join('\n');
  const sPlyMesh = await Stage.boot(makeCanvas(), {
    light: 'studio',
    camera: { mode: 'look_at', eye: [2.3, 1.8, 2.9], target: [0, 0, 0], fovDeg: 45 },
  }, { skipInit: true });
  sPlyMesh.setSky('solid', { color: '#070a10' });
  const plyMeshInfo = sPlyMesh.loadAsset(plyMeshText, 'ply', { autoFrame: false });
  const pxPlyMesh = readPixels(sPlyMesh);
  const plyMeshFg = countFgVsCorner(pxPlyMesh, 12).fg;
  sPlyMesh.dispose();

  // Projected OBB Decal
  const sDecal = await Stage.boot(makeCanvas(), {
    light: 'studio',
    camera: { mode: 'look_at', eye: [0, 0, 4.0], target: [0, 0, 0], fovDeg: 45 },
    entities: [
      {
        id: 'decal_wall',
        shape: { type: 'box', size: [2.2, 2.2, 1.0] },
        at: [0, 0, 0],
        material: { color: '#848e9c', roughness: 0.7, metallic: 0.0 },
      },
    ],
  }, { skipInit: true });
  sDecal.setSky('solid', { color: '#070a10' });
  const pxBeforeDecal = readPixels(sDecal);
  sDecal.projectDecal('badge', 'decal_wall', {
    at: [0, 0, 0.5],
    normal: [0, 0, 1],
    up: [0, 1, 0],
    size: [1.15, 1.15, 0.45],
    offset: 0.012,
    material: { color: '#ff1848', emissive: '#e01038', emissiveIntensity: 0.9 },
  });
  const pxAfterDecal = readPixels(sDecal);
  const decalDelta = diffCount(pxBeforeDecal, pxAfterDecal, 10);
  sDecal.dispose();

  // 3D Extruded Vector Text (spawnText3d)
  const sText = await Stage.boot(makeCanvas(), {
    light: 'studio',
    camera: { mode: 'look_at', eye: [0, 0.55, 5.2], target: [0, 0.55, 0], fovDeg: 45 },
  }, { skipInit: true });
  sText.setSky('solid', { color: '#070a10' });
  sText.spawnText3d('logo', 'KOMYO', {
    height: 1.15,
    depth: 0.28,
    bevel: 0.025,
    at: [0, 0, 0],
    material: { color: '#f6ba3c', roughness: 0.28, metallic: 0.55, emissive: '#64420e', emissiveIntensity: 0.45 },
  });
  const pxText = readPixels(sText);
  const textPixels = countFgVsCorner(pxText, 12).fg;
  sText.dispose();

  const assetsMorphProof = {
    morphDelta1,
    morphDelta2,
    morphCrossDelta,
    objTriangles: objInfo.triangles,
    objFg,
    objCenterR: Number(objCenter.meanR.toFixed(2)),
    objCenterB: Number(objCenter.meanB.toFixed(2)),
    stlTriangles: stlInfo.triangles,
    stlFg,
    plyMeshTriangles: plyMeshInfo.triangles,
    plyMeshFg,
    decalDelta,
    textPixels,
  };

  // =========================================================================
  // 9. Screen-Space Reflections (SSR) + Weighted Blended OIT (WBOIT)
  // =========================================================================
  const sSsr = await Stage.boot(makeCanvas(), {
    camera: { mode: 'look_at', eye: [0, 1.15, 4.4], target: [0, 0.45, -0.4], fovDeg: 48 },
    entities: [
      {
        id: 'ssr_floor',
        shape: { type: 'box', size: [14, 0.2, 14] },
        at: [0, -0.1, 0],
        material: { color: '#10141c', roughness: 0.08, metallic: 0.2 },
      },
      {
        id: 'green_orb',
        shape: { type: 'sphere', radius: 0.78, segments: 32, rings: 24 },
        at: [0, 1.15, -0.6],
        material: { color: '#10ff30', emissive: '#10ff30', emissiveIntensity: 3.2, roughness: 0.2 },
      },
    ],
  }, { skipInit: true });
  sSsr.setEnvironment({
    lights: [],
    ambientIntensity: 0.05,
    iblIntensity: 0.0,
    skyMode: 'solid',
    skyColor: '#04060a',
    ssrIntensity: 0.0,
  });
  const pxSsrOff = readPixels(sSsr);
  const floorBeforeSsr = regionRgbStats(pxSsrOff, 105, 155, 215, 228);

  sSsr.setSsr(0.85, 32);
  const pxSsrOn = readPixels(sSsr);
  const floorAfterSsr = regionRgbStats(pxSsrOn, 105, 155, 215, 228);
  const ssrDelta = diffCount(pxSsrOff, pxSsrOn, 6);
  sSsr.dispose();

  // Weighted Blended OIT (overlapping red and blue translucent planes -> magenta overlap).
  const sOit = await Stage.boot(makeCanvas(), {
    camera: { mode: 'look_at', eye: [0, 0, 3.8], target: [0, 0, 0], fovDeg: 45 },
    entities: [
      {
        id: 'plane_red',
        shape: { type: 'box', size: [2.2, 2.2, 0.04] },
        at: [-0.35, 0, 0.3],
        material: { color: '#ff1828', emissive: '#ff1828', emissiveIntensity: 0.9, opacity: 0.55, blend: true, unlit: true },
      },
      {
        id: 'plane_blue',
        shape: { type: 'box', size: [2.2, 2.2, 0.04] },
        at: [0.35, 0, -0.3],
        material: { color: '#1838ff', emissive: '#1838ff', emissiveIntensity: 0.9, opacity: 0.55, blend: true, unlit: true },
      },
    ],
  }, { skipInit: true });
  sOit.setSky('solid', { color: '#06080d' });
  sOit.setOit(true);
  const pxOit = readPixels(sOit);
  let oitOverlapPixels = 0;
  for (let y = 55; y < 185; y++) {
    for (let x = 110; x < 210; x++) {
      const o = (y * W + x) * 4;
      const r = pxOit[o], g = pxOit[o + 1], b = pxOit[o + 2];
      if (r > 60 && b > 60 && (r + b) * 0.5 > g + 35) oitOverlapPixels++;
    }
  }
  sOit.dispose();

  const ssrOitProof = {
    ssrDelta,
    floorBeforeG: Number(floorBeforeSsr.meanG.toFixed(2)),
    floorAfterG: Number(floorAfterSsr.meanG.toFixed(2)),
    floorAfterR: Number(floorAfterSsr.meanR.toFixed(2)),
    oitOverlapPixels,
  };

  // =========================================================================
  // 10. 3D Spatial Audio (StageAudio) + Zero-Warning three-adapter.js
  // =========================================================================
  const sAudio = await Stage.boot(makeCanvas(), {
    light: 'studio',
    camera: { mode: 'look_at', eye: [0, 1, 5], target: [0, 1, 0], fovDeg: 45 },
    entities: [
      { id: 'carrier', shape: { type: 'box', size: [0.6, 0.6, 0.6] }, at: [1, 0, 0] },
      { id: 'emitter', shape: { type: 'sphere', radius: 0.3 }, parent: 'carrier', at: [0, 2, -1] },
    ],
  }, { skipInit: true });
  sAudio.audio.attachSource('thruster', 'emitter', { bus: 'sfx', panningModel: 'HRTF', refDistance: 2.0 });
  sAudio.audio.setBusGain('music', 0.45);
  sAudio.audio.setBusGain('ambience', 0.6);
  sAudio.render();
  const audioState1 = sAudio.audio.getState();

  sAudio.move('carrier', { at: [4, 0, -2] });
  sAudio.render();
  const audioState2 = sAudio.audio.getState();
  const impactRec = sAudio.audio.playImpact('thruster', 0.9, 220);
  const toneRec = sAudio.audio.playTone('chime', 523.25, 0.2, 'sine', { bus: 'music' });
  const audioState3 = sAudio.audio.getState();
  sAudio.dispose();

  // Zero-warning three-adapter.js with RectAreaLight + BatchedMesh + MeshPhysicalMaterial + LineSegments + Sprite.
  const cAdapter = makeCanvas();
  const vAdapter = await komyoPkg.Viewer.create(cAdapter);
  const threeScene = new T.Scene();
  threeScene.background = new T.Color('#0c1422');
  threeScene.add(new T.AmbientLight(0x3a4a64, 0.55));
  const rectLight = new T.RectAreaLight(0xfff0dd, 12.0, 3.6, 1.2);
  rectLight.position.set(0, 2.6, 2.8);
  rectLight.lookAt(0, 0, 0);
  threeScene.add(rectLight);

  const batchMat = new T.MeshStandardMaterial({ color: 0x4ca8ff, roughness: 0.35, metalness: 0.2 });
  const batched = new T.BatchedMesh(4, 512, 1024, batchMat);
  const bg0 = new T.BoxGeometry(0.75, 0.9, 0.75);
  const bg1 = new T.CylinderGeometry(0.35, 0.42, 0.95, 16);
  const bg2 = new T.ConeGeometry(0.42, 1.0, 14);
  const gid0 = batched.addGeometry(bg0);
  const gid1 = batched.addGeometry(bg1);
  const gid2 = batched.addGeometry(bg2);
  const iid0 = batched.addInstance(gid0);
  const iid1 = batched.addInstance(gid1);
  const iid2 = batched.addInstance(gid2);
  const tmpM = new T.Matrix4();
  batched.setMatrixAt(iid0, tmpM.makeTranslation(-1.55, -0.2, 0));
  batched.setMatrixAt(iid1, tmpM.makeTranslation(0.0, -0.2, -0.4));
  batched.setMatrixAt(iid2, tmpM.makeTranslation(1.55, -0.2, 0));
  threeScene.add(batched);

  const physMat = new T.MeshPhysicalMaterial({
    color: 0xff6644,
    roughness: 0.22,
    metalness: 0.12,
    clearcoat: 0.9,
    clearcoatRoughness: 0.1,
    sheen: 0.5,
    sheenColor: new T.Color(0xffccaa),
  });
  const physGeom = new T.SphereGeometry(0.62, 24, 16);
  const physOrb = new T.Mesh(physGeom, physMat);
  physOrb.position.set(0, 0.85, 0.4);
  threeScene.add(physOrb);

  const lineGeom = new T.BufferGeometry().setFromPoints([
    new T.Vector3(-2.1, -0.9, 0), new T.Vector3(2.1, -0.9, 0),
    new T.Vector3(-2.1, 1.6, 0), new T.Vector3(2.1, 1.6, 0),
  ]);
  const lineMat = new T.LineBasicMaterial({ color: 0x38f2ff });
  threeScene.add(new T.LineSegments(lineGeom, lineMat));

  const spriteMat = new T.SpriteMaterial({ color: 0x50ffb0 });
  const sprite = new T.Sprite(spriteMat);
  sprite.position.set(1.35, 1.15, 0.2);
  sprite.scale.set(0.55, 0.55, 1);
  threeScene.add(sprite);

  const threeCam = new T.PerspectiveCamera(46, W / H, 0.1, 100);
  threeCam.position.set(0, 0.8, 5.0);
  threeCam.lookAt(0, 0.2, 0);
  threeCam.updateMatrixWorld(true);

  const adapterBridge = importThree(vAdapter, threeScene);
  vAdapter.drawCamera(cameraView(threeCam), 0, 0, false);
  const pxAdapter = readCanvasPixels(cAdapter);
  const adapterFg = countFgVsCorner(pxAdapter, 12).fg;
  bg0.dispose(); bg1.dispose(); bg2.dispose(); physGeom.dispose(); lineGeom.dispose();
  batchMat.dispose(); physMat.dispose(); lineMat.dispose(); spriteMat.dispose();
  batched.dispose();
  vAdapter.free();

  const audioAdapterProof = {
    sourcePos1: audioState1.sources.thruster.position.map(v => Number(v.toFixed(4))),
    sourcePos2: audioState2.sources.thruster.position.map(v => Number(v.toFixed(4))),
    listenerPos: audioState1.listener.position.map(v => Number(v.toFixed(4))),
    listenerFwd: audioState1.listener.forward.map(v => Number(v.toFixed(4))),
    musicGain: audioState1.buses.music.gain,
    ambienceGain: audioState1.buses.ambience.gain,
    impactKind: impactRec.kind,
    toneKind: toneRec.kind,
    totalPlays: audioState3.totalPlays,
    adapterWarnings: adapterBridge.warnings,
    adapterFgPixels: adapterFg,
  };

  // =========================================================================
  // 11. Deterministic Physics Rollback + Live Parallax PortalSystem + StateMachine
  // =========================================================================
  // 11a. Bit-exact deterministic physicsSnapshot -> step -> physicsRestore -> re-step
  const physEntities = [];
  for (let i = 0; i < 12; i++) {
    physEntities.push({
      id: `ball_${i}`,
      shape: { type: 'sphere', radius: 0.32, segments: 12, rings: 10 },
      at: [(i % 4 - 1.5) * 0.58, 1.0 + Math.floor(i / 4) * 0.72, (i % 3 - 1) * 0.22],
      material: { color: '#60a5fa', roughness: 0.4 },
    });
  }
  const sPhys = await Stage.boot(makeCanvas(), {
    light: 'studio',
    camera: { mode: 'look_at', eye: [0, 2.5, 6.5], target: [0, 1.0, 0], fovDeg: 45 },
    entities: physEntities,
  }, { skipInit: true });
  sPhys.createPhysics({ gravity: [0, -9.81, 0], floorY: 0.0, restitution: 0.55 });
  const net = new RollbackNet({ windowFrames: 64 });
  const dt = 1 / 60;
  for (let f = 0; f < 10; f++) {
    sPhys.stepPhysics(dt);
  }
  const snap10 = new Uint8Array(sPhys.physicsSnapshot());
  const hash10 = sPhys.physicsHash();
  net.recordFrame(10, snap10, hash10, new Map([[0, [3.5, 2.0, -1.5]]]));

  // Timeline A: apply impulse at frame 10 and step 20 frames -> frame 30.
  sPhys.physicsApplyImpulse(0, [3.5, 2.0, -1.5]);
  for (let f = 10; f < 30; f++) {
    sPhys.stepPhysics(dt);
  }
  const hash30A = sPhys.physicsHash();
  const poses30A = new Float32Array(sPhys.viewer.physicsPoses());

  // Advance further so world diverges from frame 30.
  for (let f = 0; f < 10; f++) sPhys.stepPhysics(dt);
  const hash40 = sPhys.physicsHash();

  // Restore via RollbackNet and replay exact authoritative inputs 10..30.
  let restoredHash = null;
  const rbResult = net.rollbackTo(
    10,
    snap => {
      sPhys.physicsRestore(snap);
      restoredHash = sPhys.physicsHash();
    },
    () => {
      sPhys.stepPhysics(dt);
      return sPhys.physicsHash();
    },
    (inputs, frame) => {
      if (frame === 10 && inputs && inputs.has(0)) {
        sPhys.physicsApplyImpulse(0, inputs.get(0));
      }
    },
    30,
  );
  const hash30B = sPhys.physicsHash();
  const poses30B = new Float32Array(sPhys.viewer.physicsPoses());
  let maxPoseDrift = 0;
  for (let i = 0; i < poses30A.length; i++) {
    const d = Math.abs(poses30A[i] - poses30B[i]);
    if (d > maxPoseDrift) maxPoseDrift = d;
  }
  sPhys.dispose();

  // 11b. Live Parallax PortalSystem via renderToTexture
  const sPortal = await Stage.boot(makeCanvas(), {
    light: 'studio',
    camera: { mode: 'look_at', eye: [0, 0, 3.6], target: [0, 0, 0], fovDeg: 45 },
    entities: [
      {
        id: 'portal_quad',
        shape: { type: 'box', size: [2.4, 2.4, 0.08] },
        at: [0, 0, 0],
        material: { color: '#ffffff', unlit: true },
      },
      // Distant Room B centered around x = 40, looking along -Z (exitNormal = [0, 0, -1]).
      {
        id: 'room_b_left',
        shape: { type: 'box', size: [1.3, 2.2, 0.5] },
        at: [39.25, 0, -2.5],
        material: { color: '#ffe600', emissive: '#ffe600', emissiveIntensity: 1.5, unlit: true },
      },
      {
        id: 'room_b_right',
        shape: { type: 'box', size: [1.3, 2.2, 0.5] },
        at: [40.75, 0, -2.5],
        material: { color: '#00f0ff', emissive: '#00f0ff', emissiveIntensity: 1.5, unlit: true },
      },
    ],
  }, { skipInit: true });
  sPortal.setSky('solid', { color: '#070a10' });
  const portalTexId = sPortal.addTexture(128, 128, darkRttRgba);
  sPortal.setMaterial('portal_quad', { baseMap: portalTexId, unlit: true, color: '#ffffff' });
  sPortal.addPortal('warp', {
    entryAt: [0, 0, 0],
    entryNormal: [0, 0, 1],
    exitAt: [40, 0, 0],
    exitNormal: [0, 0, -1],
    width: 2.4,
    height: 2.4,
    texId: portalTexId,
    resolution: 128,
  });

  const pxPortalBefore = readPixels(sPortal);
  const pRes1 = sPortal.updatePortals();
  const pxPortalView1 = readPixels(sPortal);
  const portalDelta = diffCount(pxPortalBefore, pxPortalView1, 10);

  let portalYellowPx = 0;
  let portalCyanPx = 0;
  for (let y = 20; y < H - 20; y++) {
    for (let x = 50; x < W - 50; x++) {
      const o = (y * W + x) * 4;
      const r = pxPortalView1[o], g = pxPortalView1[o + 1], b = pxPortalView1[o + 2];
      if (r > 130 && g > 120 && b < 80) portalYellowPx++;
      else if (g > 120 && b > 130 && r < 80) portalCyanPx++;
    }
  }

  // Shift player camera laterally to prove real parallax shift in virtual exit camera & pixels.
  sPortal.camera({ mode: 'look_at', eye: [1.3, 0.15, 3.6], target: [0, 0, 0], fovDeg: 45 });
  const pRes2 = sPortal.updatePortals();
  const pxPortalView2 = readPixels(sPortal);
  const portalParallaxDelta = diffCount(pxPortalView1, pxPortalView2, 8);
  const vEye1 = pRes1[0].virtualCam.eye;
  const vEye2 = pRes2[0].virtualCam.eye;
  const virtualEyeShift = Math.hypot(vEye2[0] - vEye1[0], vEye2[1] - vEye1[1], vEye2[2] - vEye1[2]);
  sPortal.dispose();

  // 11c. StateMachine spring transition triggered via stage.when('click', ...)
  const smEye = [0, 0, 4.2];
  const smTarget = [0, 0, 0];
  const smFov = 45;
  const sState = await Stage.boot(makeCanvas(), {
    light: 'studio',
    camera: { mode: 'look_at', eye: smEye, target: smTarget, fovDeg: smFov },
    entities: [
      {
        id: 'btn_cube',
        shape: { type: 'box', size: [0.95, 0.95, 0.95] },
        at: [-0.85, 0, 0],
        material: { color: '#2b5ee0', roughness: 0.4, metallic: 0.1 },
      },
    ],
  }, { skipInit: true });
  sState.setSky('solid', { color: '#070a10' });
  sState.defineState('btn_cube', 'idle', { at: [-0.85, 0, 0], scale: 1.0, material: { color: '#2b5ee0' } });
  sState.defineState('btn_cube', 'active', { at: [0.95, 0.45, 0], scale: 1.32, material: { color: '#ffaa18' } });
  sState.when('btn_cube', 'click', { to: 'active', duration: 0.35, easing: 'spring' });

  const pxStateBefore = readPixels(sState);
  const clickPt = projectToCanvas([-0.85, 0, 0], smEye, smTarget, smFov);
  const clickEv = sState.dispatchPointer('click', clickPt.x, clickPt.y, { canvasCoords: true });
  const activeMid = sState.stepTransitions(0.12);
  for (let i = 0; i < 10; i++) sState.stepTransitions(0.04);
  const pxStateAfter = readPixels(sState);
  const statePixelDelta = diffCount(pxStateBefore, pxStateAfter, 10);
  const finalCube = sState.inspect().entities.find(e => e.id === 'btn_cube');
  const finalStateName = sState.states.getCurrentState('btn_cube');
  sState.dispose();

  const spawnRuntimeProof = {
    snapBytes: snap10.byteLength,
    hash10,
    restoredHash,
    hash30A,
    hash30B,
    hash40Differs: hash40 !== hash30A,
    resimulatedFrames: rbResult.resimulatedFrames,
    maxPoseDrift,
    portalDelta,
    portalYellowPx,
    portalCyanPx,
    portalParallaxDelta,
    virtualEyeShift: Number(virtualEyeShift.toFixed(4)),
    clickEntity: clickEv.entity,
    activeMidTransitions: activeMid,
    finalStateName,
    finalCubeX: Number(finalCube.center[0].toFixed(4)),
    statePixelDelta,
  };

  return {
    backend,
    ksl: kslProof,
    splat: splatProof,
    exrIbl: exrIblProof,
    lights: lightsProof,
    shadows: shadowProof,
    rttProbe: rttProbeProof,
    megaBatch: megaBatchProof,
    assetsMorph: assetsMorphProof,
    ssrOit: ssrOitProof,
    audioAdapter: audioAdapterProof,
    spawnRuntime: spawnRuntimeProof,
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

    // 1. KSL Custom Shader (Vertex Displacement + Procedural FBM/Fresnel + Custom Post-Process)
    const k = res.ksl;
    assert.ok(k.vertexDispDelta > 1500, `${mode}: KSL vertexDispDelta=${k.vertexDispDelta} (expected > 1500 outside box bounds)`);
    assert.ok(k.paramDelta > 1000, `${mode}: KSL live paramDelta=${k.paramDelta} (expected > 1000)`);
    assert.ok(k.postShaderDelta > 5000, `${mode}: KSL postShaderDelta=${k.postShaderDelta} (expected > 5000)`);
    assert.ok(k.postRestoreDelta < 100, `${mode}: setPostShader(null) must restore frame (delta=${k.postRestoreDelta})`);

    // 2. Native 3D Gaussian Splatting (.splat + .ply + Back-to-Front Depth Sort Occlusion Flip)
    const sp = res.splat;
    assert.equal(sp.splatCount, 2, `${mode}: .splat count=${sp.splatCount}`);
    assert.ok(sp.posZR > sp.posZG + 40, `${mode}: +Z camera must show Red occluding Green (R=${sp.posZR}, G=${sp.posZG})`);
    assert.ok(sp.negZG > sp.negZR + 40, `${mode}: -Z camera must flip depth sort to Green occluding Red (R=${sp.negZR}, G=${sp.negZG})`);
    assert.equal(sp.plyCount, 2, `${mode}: .ply 3DGS count=${sp.plyCount}`);
    assert.ok(sp.plyPosZB > sp.plyPosZR + 40, `${mode}: .ply +Z must show Blue occluding Yellow (R=${sp.plyPosZR}, B=${sp.plyPosZB})`);
    assert.ok(sp.plyNegZR > sp.plyNegZB + 40 && sp.plyNegZG > sp.plyNegZB + 40,
      `${mode}: .ply -Z must show Yellow occluding Blue (R=${sp.plyNegZR}, G=${sp.plyNegZG}, B=${sp.plyNegZB})`);
    assert.equal(sp.genCount, 5000, `${mode}: generateSplats count=${sp.genCount}`);
    assert.ok(sp.genNonBlankPx > 3000, `${mode}: generateSplats nonBlankPx=${sp.genNonBlankPx} (expected > 3000)`);
    assert.ok(sp.genMotionDelta > 2000, `${mode}: generateSplats orbit motionDelta=${sp.genMotionDelta} (expected > 2000)`);

    // 3. True Split-Sum GGX PMREM + SH9 IBL + .exr HDR Loader
    const ex = res.exrIbl;
    assert.equal(ex.exrKind, 'exr', `${mode}: loadAsset kind=${ex.exrKind}`);
    assert.equal(ex.exrWidth, 128, `${mode}: exrWidth=${ex.exrWidth}`);
    assert.equal(ex.exrHeight, 64, `${mode}: exrHeight=${ex.exrHeight}`);
    assert.ok(ex.peak05 > ex.peak45 + 15, `${mode}: PMREM specular peak05 (${ex.peak05}) must exceed peak45+15 (${ex.peak45})`);
    assert.ok(ex.peak45 > ex.peak90 + 10, `${mode}: PMREM specular peak45 (${ex.peak45}) must exceed peak90+10 (${ex.peak90})`);
    assert.ok(ex.matteAfterLum > ex.matteBeforeLum + 18,
      `${mode}: SH9 diffuse ambient must light matte sphere (${ex.matteBeforeLum} -> ${ex.matteAfterLum})`);

    // 4. Heitz LTC RectAreaLight + 128 Clustered Dynamic Lights
    const lt = res.lights;
    assert.ok(lt.areaLightDelta > 3000, `${mode}: areaLightDelta=${lt.areaLightDelta} (expected > 3000)`);
    assert.ok(lt.highlightWidth > lt.highlightHeight * 1.6,
      `${mode}: horizontal RectAreaLight highlight must be elongated (${lt.highlightWidth}x${lt.highlightHeight}, ratio=${lt.aspectRatio})`);
    assert.equal(lt.lightCount, 128, `${mode}: clustered light count=${lt.lightCount}`);
    assert.ok(lt.lights128Delta > 4000, `${mode}: lights128Delta=${lt.lights128Delta} (expected > 4000)`);
    assert.ok(lt.zoneRed.r > lt.zoneRed.g + 25 && lt.zoneRed.r > lt.zoneRed.b + 25,
      `${mode}: left zone must be lit red (${JSON.stringify(lt.zoneRed)})`);
    assert.ok(lt.zoneGreen.g > lt.zoneGreen.r + 25 && lt.zoneGreen.g > lt.zoneGreen.b + 25,
      `${mode}: center zone must be lit green (${JSON.stringify(lt.zoneGreen)})`);
    assert.ok(lt.zoneBlue.b > lt.zoneBlue.r + 25 && lt.zoneBlue.b > lt.zoneBlue.g + 25,
      `${mode}: right zone must be lit blue (${JSON.stringify(lt.zoneBlue)})`);

    // 5. 3-Cascade CSM + Omnidirectional Point-Light Shadow
    const sh = res.shadows;
    assert.ok(sh.nearShadowDrop > 20, `${mode}: CSM nearShadowDrop=${sh.nearShadowDrop} (expected > 20)`);
    assert.ok(sh.farShadowDrop > 15, `${mode}: CSM farShadowDrop=${sh.farShadowDrop} (expected > 15)`);
    assert.ok(sh.posXShadowDrop > 15, `${mode}: point shadow posXShadowDrop=${sh.posXShadowDrop} (expected > 15)`);
    assert.ok(sh.negXShadowDrop > 15, `${mode}: point shadow negXShadowDrop=${sh.negXShadowDrop} (expected > 15)`);

    // 6. Off-Screen renderToTexture + captureReflectionProbe (CubeCamera)
    const rp = res.rttProbe;
    assert.ok(rp.rttDelta > 2000, `${mode}: rttDelta=${rp.rttDelta} (expected > 2000)`);
    assert.ok(rp.rttRedPx > 400 && rp.rttBluePx > 400,
      `${mode}: RTT monitor quad must display red (${rp.rttRedPx}) and blue (${rp.rttBluePx}) pixels`);
    assert.ok(rp.probeDelta > 800, `${mode}: probeDelta=${rp.probeDelta} (expected > 800)`);
    assert.ok(rp.magentaRise > 25,
      `${mode}: mirror sphere must reflect magenta wall (${rp.magentaBefore} -> ${rp.magentaAfter}, rise=${rp.magentaRise})`);

    // 7. Automatic Mega-Buffer Batching (64 Heterogeneous Meshes)
    const mb = res.megaBatch;
    assert.deepEqual(mb.warnings, [], `${mode}: mega-batch import warnings: ${mb.warnings.join('; ')}`);
    assert.equal(mb.geometries, 64, `${mode}: expected 64 distinct geometries, got ${mb.geometries}`);
    assert.equal(mb.instances, 64, `${mode}: expected 64 instances, got ${mb.instances}`);
    assert.ok(mb.fgPixels > 3000, `${mode}: mega-batch fgPixels=${mb.fgPixels} (expected > 3000)`);
    assert.ok(mb.draws <= 4, `${mode}: mega-batch draws=${mb.draws} (expected <= 4 instead of 64)`);

    // 8. GPU Morph Targets + .obj/.stl/.ply Loaders + Projected Decals + 3D Extruded Text
    const am = res.assetsMorph;
    assert.ok(am.morphDelta1 > 1000, `${mode}: morphDelta1=${am.morphDelta1} (expected > 1000)`);
    assert.ok(am.morphDelta2 > 1000, `${mode}: morphDelta2=${am.morphDelta2} (expected > 1000)`);
    assert.ok(am.morphCrossDelta > 1500, `${mode}: morphCrossDelta=${am.morphCrossDelta} (expected > 1500)`);
    assert.ok(am.objFg > 1000 && am.objCenterR > am.objCenterB + 25,
      `${mode}: .obj+.mtl render fg=${am.objFg}, R=${am.objCenterR}, B=${am.objCenterB}`);
    assert.ok(am.stlFg > 1000, `${mode}: binary .stl render fg=${am.stlFg} (expected > 1000)`);
    assert.ok(am.plyMeshFg > 1000, `${mode}: vertex-colored .ply render fg=${am.plyMeshFg} (expected > 1000)`);
    assert.ok(am.decalDelta > 400, `${mode}: projectDecal delta=${am.decalDelta} (expected > 400)`);
    assert.ok(am.textPixels > 1200, `${mode}: spawnText3d pixels=${am.textPixels} (expected > 1200)`);

    // 9. Screen-Space Reflections (SSR) + Weighted Blended OIT (WBOIT)
    const so = res.ssrOit;
    assert.ok(so.ssrDelta > 800, `${mode}: ssrDelta=${so.ssrDelta} (expected > 800)`);
    assert.ok(so.floorAfterG > so.floorBeforeG + 12 && so.floorAfterG > so.floorAfterR + 10,
      `${mode}: SSR floor must reflect green orb (G: ${so.floorBeforeG} -> ${so.floorAfterG}, R: ${so.floorAfterR})`);
    assert.ok(so.oitOverlapPixels > 800, `${mode}: oitOverlapPixels=${so.oitOverlapPixels} (expected > 800)`);

    // 10. 3D Spatial Audio (StageAudio) + Zero-Warning three-adapter.js
    const aa = res.audioAdapter;
    assert.ok(
      Math.abs(aa.sourcePos1[0] - 1) < 1e-3 && Math.abs(aa.sourcePos1[1] - 2) < 1e-3 && Math.abs(aa.sourcePos1[2] + 1) < 1e-3,
      `${mode}: audio sourcePos1 expected [1, 2, -1], got ${JSON.stringify(aa.sourcePos1)}`,
    );
    assert.ok(
      Math.abs(aa.sourcePos2[0] - 4) < 1e-3 && Math.abs(aa.sourcePos2[1] - 2) < 1e-3 && Math.abs(aa.sourcePos2[2] + 3) < 1e-3,
      `${mode}: audio sourcePos2 expected [4, 2, -3], got ${JSON.stringify(aa.sourcePos2)}`,
    );
    assert.ok(
      Math.abs(aa.listenerPos[0]) < 1e-3 && Math.abs(aa.listenerPos[1] - 1) < 1e-3 && Math.abs(aa.listenerPos[2] - 5) < 1e-3,
      `${mode}: listenerPos expected [0, 1, 5], got ${JSON.stringify(aa.listenerPos)}`,
    );
    assert.ok(Math.abs(aa.listenerFwd[2] + 1) < 1e-3, `${mode}: listenerFwd expected [0,0,-1], got ${JSON.stringify(aa.listenerFwd)}`);
    assert.equal(aa.musicGain, 0.45, `${mode}: music bus gain=${aa.musicGain}`);
    assert.equal(aa.ambienceGain, 0.6, `${mode}: ambience bus gain=${aa.ambienceGain}`);
    assert.equal(aa.impactKind, 'impact', `${mode}: playImpact kind=${aa.impactKind}`);
    assert.equal(aa.toneKind, 'tone', `${mode}: playTone kind=${aa.toneKind}`);
    assert.ok(aa.totalPlays >= 2, `${mode}: totalPlays=${aa.totalPlays}`);
    assert.deepEqual(aa.adapterWarnings, [], `${mode}: importThree must emit zero warnings (got: ${aa.adapterWarnings.join('; ')})`);
    assert.ok(aa.adapterFgPixels > 2000, `${mode}: adapterFgPixels=${aa.adapterFgPixels} (expected > 2000)`);

    // 11. Deterministic Physics Rollback + Live Parallax PortalSystem + StateMachine
    const sr = res.spawnRuntime;
    assert.ok(sr.snapBytes > 100, `${mode}: physicsSnapshot bytes=${sr.snapBytes}`);
    assert.equal(sr.restoredHash, sr.hash10, `${mode}: restored hash must equal frame 10 hash (${sr.restoredHash} !== ${sr.hash10})`);
    assert.equal(sr.hash40Differs, true, `${mode}: physics state at frame 40 must advance past frame 30`);
    assert.equal(sr.resimulatedFrames, 20, `${mode}: RollbackNet resimulatedFrames=${sr.resimulatedFrames}`);
    assert.equal(sr.hash30B, sr.hash30A, `${mode}: deterministic replay hash mismatch (${sr.hash30A} vs ${sr.hash30B})`);
    assert.equal(sr.maxPoseDrift, 0, `${mode}: deterministic replay pose drift=${sr.maxPoseDrift} (expected 0.0)`);
    assert.ok(sr.portalDelta > 1500, `${mode}: portalDelta=${sr.portalDelta} (expected > 1500)`);
    assert.ok(sr.portalYellowPx > 300 && sr.portalCyanPx > 300,
      `${mode}: portal quad must show Room B yellow (${sr.portalYellowPx}) & cyan (${sr.portalCyanPx}) pixels`);
    assert.ok(sr.virtualEyeShift > 0.8 && sr.portalParallaxDelta > 500,
      `${mode}: portal parallax shift=${sr.virtualEyeShift}, pxDelta=${sr.portalParallaxDelta}`);
    assert.equal(sr.clickEntity, 'btn_cube', `${mode}: StateMachine click hit=${sr.clickEntity}`);
    assert.ok(sr.activeMidTransitions >= 1, `${mode}: spring transition must be active mid-flight`);
    assert.equal(sr.finalStateName, 'active', `${mode}: finalStateName=${sr.finalStateName}`);
    assert.ok(sr.finalCubeX > 0.7, `${mode}: spring transition must move btn_cube to +X (${sr.finalCubeX})`);
    assert.ok(sr.statePixelDelta > 1500, `${mode}: statePixelDelta=${sr.statePixelDelta} (expected > 1500)`);

    console.log(`[apex] ${mode.toUpperCase()} 11/11 PASS`);
  } finally {
    await browser.close();
  }
}
