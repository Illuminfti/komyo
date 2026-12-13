// Anti-Slop Pixel-Verified E2E Verification for Komyo v0.5 Zero-Gap (WebGL 2 & WebGPU).
// CHROMIUM_PATH=/usr/bin/google-chrome node tests/zerogap.mjs [webgl2|webgpu]
import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import { chromium } from 'playwright';

const origin = 'https://komyo-zerogap.test';
const files = new Map([
  ['/', ['text/html', '<!doctype html><link rel="icon" href="data:,"><style>body{margin:0}canvas{display:block;width:320px;height:240px}</style><canvas id="stage" width="320" height="240"></canvas>']],
  ['/stage.js', ['text/javascript', await readFile('web/stage.js')]],
  ['/controls.js', ['text/javascript', await readFile('web/controls.js')]],
  ['/three-adapter.js', ['text/javascript', await readFile('web/three-adapter.js')]],
  ['/three.js', ['text/javascript', await readFile('node_modules/three/build/three.module.js')]],
  ['/pkg/komyo.js', ['text/javascript', await readFile('web/pkg/komyo.js')]],
  ['/pkg/komyo_bg.wasm', ['application/wasm', await readFile('web/pkg/komyo_bg.wasm')]],
]);

// ---------------------------------------------------------------------------
// Browser-side pixel-verified Wave 9 suite (runs identically on WebGL 2 & WebGPU)
// ---------------------------------------------------------------------------

async function runSuite() {
  const { Stage } = await import('/stage.js');
  const { FlyControls } = await import('/controls.js');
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
    let sumR = 0, sumG = 0, sumB = 0, sumLum = 0, n = 0;
    for (let y = y0; y < y1; y++) {
      for (let x = x0; x < x1; x++) {
        const o = (y * W + x) * 4;
        const r = px[o], g = px[o + 1], b = px[o + 2];
        sumR += r;
        sumG += g;
        sumB += b;
        sumLum += 0.2126 * r + 0.7152 * g + 0.0722 * b;
        n++;
      }
    }
    if (!n) return { meanR: 0, meanG: 0, meanB: 0, meanLum: 0 };
    return {
      meanR: sumR / n,
      meanG: sumG / n,
      meanB: sumB / n,
      meanLum: sumLum / n,
    };
  };

  // Genuine binary Radiance #?RADIANCE RGBE (.hdr) encoder with adaptive RLE scanlines.
  const rgbToRgbe = (r, g, b) => {
    const cr = Number.isFinite(r) && r > 0 ? r : 0;
    const cg = Number.isFinite(g) && g > 0 ? g : 0;
    const cb = Number.isFinite(b) && b > 0 ? b : 0;
    const peak = Math.max(cr, cg, cb);
    if (peak < 1e-32) return [0, 0, 0, 0];
    const exp = Math.floor(Math.log2(peak)) + 1;
    const expU8 = Math.max(1, Math.min(255, exp + 128));
    const scale = Math.pow(2, 136 - expU8);
    return [
      Math.max(0, Math.min(255, Math.round(cr * scale))),
      Math.max(0, Math.min(255, Math.round(cg * scale))),
      Math.max(0, Math.min(255, Math.round(cb * scale))),
      expU8,
    ];
  };

  const encodeRlePlane = (plane, out) => {
    const len = plane.length;
    let i = 0;
    while (i < len) {
      let run = 1;
      while (i + run < len && run < 127 && plane[i + run] === plane[i]) run++;
      if (run >= 4) {
        out.push(128 + run, plane[i]);
        i += run;
        continue;
      }
      const start = i;
      i++;
      while (i < len && i - start < 128) {
        if (i + 3 < len && plane[i] === plane[i + 1] && plane[i] === plane[i + 2] && plane[i] === plane[i + 3]) {
          break;
        }
        i++;
      }
      const count = i - start;
      out.push(count);
      for (let k = start; k < i; k++) out.push(plane[k]);
    }
  };

  const encodeRadianceHdr = (width, height, evalPixel) => {
    const header = `#?RADIANCE\nFORMAT=32-bit_rle_rgbe\n\n-Y ${height} +X ${width}\n`;
    const bytes = [];
    for (let i = 0; i < header.length; i++) bytes.push(header.charCodeAt(i));
    const p0 = new Uint8Array(width);
    const p1 = new Uint8Array(width);
    const p2 = new Uint8Array(width);
    const p3 = new Uint8Array(width);
    for (let y = 0; y < height; y++) {
      bytes.push(2, 2, (width >> 8) & 0x7f, width & 0xff);
      for (let x = 0; x < width; x++) {
        const [r, g, b] = evalPixel(x, y, width, height);
        const rgbe = rgbToRgbe(r, g, b);
        p0[x] = rgbe[0];
        p1[x] = rgbe[1];
        p2[x] = rgbe[2];
        p3[x] = rgbe[3];
      }
      encodeRlePlane(p0, bytes);
      encodeRlePlane(p1, bytes);
      encodeRlePlane(p2, bytes);
      encodeRlePlane(p3, bytes);
    }
    return new Uint8Array(bytes);
  };

  const parseGlbJson = glbBytes => {
    const dv = new DataView(glbBytes.buffer, glbBytes.byteOffset, glbBytes.byteLength);
    const magic = dv.getUint32(0, true);
    const version = dv.getUint32(4, true);
    if (magic !== 0x46546c67 || version !== 2) {
      throw Error(`Invalid GLB header: magic=0x${magic.toString(16)} version=${version}`);
    }
    const jsonLen = dv.getUint32(12, true);
    const jsonType = dv.getUint32(16, true);
    if (jsonType !== 0x4e4f534a) throw Error('Missing GLB JSON chunk');
    const jsonStr = new TextDecoder().decode(glbBytes.subarray(20, 20 + jsonLen));
    return JSON.parse(jsonStr);
  };

  const makeSolidPngBytes = async (r, g, b, a = 255) => {
    const oc = new OffscreenCanvas(4, 4);
    const ctx = oc.getContext('2d');
    ctx.fillStyle = `rgba(${r}, ${g}, ${b}, ${a / 255})`;
    ctx.fillRect(0, 0, 4, 4);
    const blob = await oc.convertToBlob({ type: 'image/png' });
    return new Uint8Array(await blob.arrayBuffer());
  };

  const injectOcclusionIntoGlb = (glbBytes, pngBytes, strength = 1.0) => {
    const dv = new DataView(glbBytes.buffer, glbBytes.byteOffset, glbBytes.byteLength);
    const jsonLen = dv.getUint32(12, true);
    const gltf = JSON.parse(new TextDecoder().decode(glbBytes.subarray(20, 20 + jsonLen)));
    const binStart = 20 + jsonLen;
    const oldBinLen = dv.getUint32(binStart, true);
    const oldBin = glbBytes.subarray(binStart + 8, binStart + 8 + oldBinLen);

    const oldPad = (4 - (oldBin.byteLength % 4)) % 4;
    const pngOffset = oldBin.byteLength + oldPad;
    const pngPad = (4 - (pngBytes.byteLength % 4)) % 4;
    const newBinLen = pngOffset + pngBytes.byteLength + pngPad;

    const newBin = new Uint8Array(newBinLen);
    newBin.set(oldBin, 0);
    newBin.set(pngBytes, pngOffset);

    gltf.buffers[0].byteLength = newBinLen;
    const bvIdx = gltf.bufferViews.push({
      buffer: 0,
      byteOffset: pngOffset,
      byteLength: pngBytes.byteLength,
    }) - 1;
    if (!gltf.images) gltf.images = [];
    const imgIdx = gltf.images.push({ bufferView: bvIdx, mimeType: 'image/png' }) - 1;
    if (!gltf.textures) gltf.textures = [];
    const texIdx = gltf.textures.push({ source: imgIdx }) - 1;
    gltf.materials[0].occlusionTexture = { index: texIdx, strength };

    const rawJson = new TextEncoder().encode(JSON.stringify(gltf));
    const jsonPad = (4 - (rawJson.byteLength % 4)) % 4;
    const newJsonLen = rawJson.byteLength + jsonPad;
    const totalLen = 12 + 8 + newJsonLen + 8 + newBinLen;

    const out = new Uint8Array(totalLen);
    const odw = new DataView(out.buffer);
    odw.setUint32(0, 0x46546c67, true);
    odw.setUint32(4, 2, true);
    odw.setUint32(8, totalLen, true);
    odw.setUint32(12, newJsonLen, true);
    odw.setUint32(16, 0x4e4f534a, true);
    out.set(rawJson, 20);
    for (let i = 0; i < jsonPad; i++) out[20 + rawJson.byteLength + i] = 0x20;
    const newBinHeader = 20 + newJsonLen;
    odw.setUint32(newBinHeader, newBinLen, true);
    odw.setUint32(newBinHeader + 4, 0x004e4942, true);
    out.set(newBin, newBinHeader + 8);
    return out;
  };

  // =========================================================================
  // 1. Real-Time Screen-Space Transmission Refraction
  // =========================================================================
  const wallEntities = [];
  const wallTileIds = [];
  const cols = 6;
  const rows = 4;
  for (let r = 0; r < rows; r++) {
    for (let c = 0; c < cols; c++) {
      const id = `tile_${r}_${c}`;
      wallTileIds.push(id);
      const isRed = (r + c) % 2 === 0;
      wallEntities.push({
        id,
        shape: { type: 'box', size: [0.76, 0.76, 0.16] },
        at: [(c - (cols - 1) * 0.5) * 0.78, (r - (rows - 1) * 0.5) * 0.78, -1.6],
        material: {
          color: isRed ? '#ff1818' : '#18ff28',
          emissive: isRed ? '#e01414' : '#14e024',
          emissiveIntensity: 1.25,
          roughness: 0.5,
          metallic: 0.0,
        },
      });
    }
  }

  const sTrans = await Stage.boot('#stage', {
    light: 'studio',
    camera: { mode: 'look_at', eye: [0, 0, 3.6], target: [0, 0, 0], fovDeg: 42 },
    entities: [
      ...wallEntities,
      {
        id: 'glass_orb',
        shape: { type: 'sphere', radius: 0.9, segments: 32, rings: 24 },
        at: [0, 0, 0.2],
        material: { color: '#c4cbd6', roughness: 0.2, metallic: 0.0, transmission: 0.0 },
      },
    ],
  });
  const backend = sTrans.inspect().backend;
  sTrans.setSky('solid', { color: '#0b0e14' });

  const pxOpaqueOverChecker = readPixels(sTrans);

  // Switch sphere from opaque to real-time screen-space refractive glass.
  sTrans.setMaterial('glass_orb', {
    color: '#ffffff',
    roughness: 0.04,
    metallic: 0.0,
    transmission: 0.95,
    ior: 1.5,
    thickness: 0.8,
  });
  const pxGlassOverChecker = readPixels(sTrans);
  const refractDelta = diffCount(pxOpaqueOverChecker, pxGlassOverChecker, 8);

  // Verify the sampling disk is strictly inside the glass sphere silhouette via BVH pick.
  const orbRadiusPx = 64;
  const probePts = [
    [W * 0.5, H * 0.5],
    [W * 0.5 + orbRadiusPx, H * 0.5],
    [W * 0.5 - orbRadiusPx, H * 0.5],
    [W * 0.5, H * 0.5 + orbRadiusPx],
    [W * 0.5, H * 0.5 - orbRadiusPx],
  ];
  const silhouetteChecksPassed = probePts.every(([px, py]) => sTrans.pick(px, py)?.entity === 'glass_orb');

  // Count distinct refracted red and green pixels strictly inside the glass silhouette.
  let refractedRedPx = 0;
  let refractedGreenPx = 0;
  {
    const r2 = orbRadiusPx * orbRadiusPx;
    const cx = W * 0.5;
    const cy = H * 0.5;
    for (let y = Math.floor(cy - orbRadiusPx); y <= Math.ceil(cy + orbRadiusPx); y++) {
      for (let x = Math.floor(cx - orbRadiusPx); x <= Math.ceil(cx + orbRadiusPx); x++) {
        const dx = x - cx, dy = y - cy;
        if (dx * dx + dy * dy > r2) continue;
        const o = (y * W + x) * 4;
        const rv = pxGlassOverChecker[o], gv = pxGlassOverChecker[o + 1];
        if (rv > gv + 30) refractedRedPx++;
        else if (gv > rv + 30) refractedGreenPx++;
      }
    }
  }

  // Replace the bright red/green checkerboard behind the EXACT SAME glass sphere with neutral dark gray.
  for (const id of wallTileIds) {
    sTrans.setMaterial(id, {
      color: '#181c24',
      emissive: '#000000',
      emissiveIntensity: 0.0,
      roughness: 0.8,
      metallic: 0.0,
    });
  }
  const pxGlassOverNeutral = readPixels(sTrans);
  const glassDisk = diffCountInDisk(pxGlassOverNeutral, pxGlassOverChecker, W * 0.5, H * 0.5, orbRadiusPx, 10);
  sTrans.dispose();

  const transmissionProof = {
    refractDelta,
    bgThroughGlassDelta: glassDisk.changed,
    glassInteriorPixels: glassDisk.total,
    silhouetteChecksPassed,
    refractedRedPx,
    refractedGreenPx,
  };

  // =========================================================================
  // 2. Real .hdr RGBE Equirectangular Environment Map
  // =========================================================================
  const hdrW = 128;
  const hdrH = 64;
  let hdrPeakRadiance = 0;
  const hdrBytes = encodeRadianceHdr(hdrW, hdrH, (x, y, w, h) => {
    const u = (x + 0.5) / w;
    const v = (y + 0.5) / h;
    const phi = (u - 0.5) * Math.PI * 2;
    const theta = v * Math.PI;
    const sinT = Math.sin(theta);
    const dx = sinT * Math.cos(phi);
    const dy = Math.cos(theta);
    const dz = sinT * Math.sin(phi);

    // Bright magenta upper hemisphere (+Y), bright cyan lower hemisphere (-Y).
    let r = dy >= 0 ? 2.8 : 0.04;
    let g = dy >= 0 ? 0.04 : 2.4;
    let b = dy >= 0 ? 2.8 : 2.4;

    // Golden HDR sun peak (> 4.0 radiance) positioned on +Z hemisphere facing the mirror sphere.
    const sunLen = Math.hypot(0.28, 0.32, 0.90);
    const dotSun = Math.max(0, (dx * 0.28 + dy * 0.32 + dz * 0.90) / sunLen);
    if (dotSun > 0.90) {
      const t = (dotSun - 0.90) / 0.10;
      const lobe = t * t * (3 - 2 * t);
      r += 7.5 * lobe;
      g += 5.8 * lobe;
      b += 1.2 * lobe;
    }
    const peak = Math.max(r, g, b);
    if (peak > hdrPeakRadiance) hdrPeakRadiance = peak;
    return [r, g, b];
  });

  const sHdr = await Stage.boot(makeCanvas(), {
    camera: { mode: 'look_at', eye: [0, 0, 3.2], target: [0, 0, 0], fovDeg: 48 },
    entities: [
      {
        id: 'mirror',
        shape: { type: 'sphere', radius: 0.72, segments: 32, rings: 24 },
        at: [0, 0, 0],
        material: { color: '#ffffff', metallic: 1.0, roughness: 0.04 },
      },
    ],
  }, { skipInit: true });
  const pxHdrBefore = readPixels(sHdr);
  sHdr.loadHdr(hdrBytes, { intensity: 1.0, rotation: 0.0 });
  const pxHdrAfter = readPixels(sHdr);

  const hdrTotalDelta = diffCount(pxHdrBefore, pxHdrAfter, 8);
  const mirrorDisk = diffCountInDisk(pxHdrBefore, pxHdrAfter, W * 0.5, H * 0.5, 48, 8);
  const hdrSkyDelta = hdrTotalDelta - mirrorDisk.changed;
  const skyTop = regionRgbStats(pxHdrAfter, 10, 4, W - 10, 34);
  const skyBot = regionRgbStats(pxHdrAfter, 10, H - 34, W - 10, H - 4);
  sHdr.dispose();

  const hdrProof = {
    hdrByteLength: hdrBytes.byteLength,
    hdrPeakRadiance: Number(hdrPeakRadiance.toFixed(2)),
    hdrSkyDelta,
    hdrMirrorDelta: mirrorDisk.changed,
    topMeanR: Number(skyTop.meanR.toFixed(2)),
    topMeanG: Number(skyTop.meanG.toFixed(2)),
    topMeanB: Number(skyTop.meanB.toFixed(2)),
    botMeanR: Number(skyBot.meanR.toFixed(2)),
    botMeanG: Number(skyBot.meanG.toFixed(2)),
    botMeanB: Number(skyBot.meanB.toFixed(2)),
  };

  // =========================================================================
  // 3. Native GPU Lines + Billboard Sprites + 3D Text Labels + Live updateTexture
  // =========================================================================
  const sOverlay = await Stage.boot(makeCanvas(), {
    camera: { mode: 'look_at', eye: [2.8, 2.2, 3.6], target: [0, 0.35, 0], fovDeg: 45 },
    entities: [
      { id: 'bg_anchor', shape: { type: 'box', size: [0.1, 0.1, 0.1] }, at: [0, 0, 0], visible: false },
    ],
  }, { skipInit: true });
  sOverlay.setSky('solid', { color: '#080b12' });
  const pxOverlayEmpty = readPixels(sOverlay);

  sOverlay.addAxes(2.0);
  sOverlay.addGridLines(6.0, 16);
  const pxOverlayLines = readPixels(sOverlay);
  const lineDelta = diffCount(pxOverlayEmpty, pxOverlayLines, 8);

  const texW = 32;
  const texH = 32;
  const redRgba = new Uint8Array(texW * texH * 4);
  const greenRgba = new Uint8Array(texW * texH * 4);
  for (let i = 0; i < texW * texH; i++) {
    const o = i * 4;
    redRgba[o] = 250; redRgba[o + 1] = 16; redRgba[o + 2] = 16; redRgba[o + 3] = 255;
    greenRgba[o] = 16; greenRgba[o + 1] = 250; greenRgba[o + 2] = 24; greenRgba[o + 3] = 255;
  }
  const dynTexId = sOverlay.addTexture(texW, texH, redRgba);
  sOverlay.addSprites(0, [{ position: [-0.85, 0.55, 0.45], size: 1.45, color: '#ffffff' }], dynTexId);
  const labelHandle = sOverlay.addLabel('KOMYO v0.5', [0.85, 0.85, 0.25], {
    size: 1.4,
    color: '#ffffff',
    background: 'rgba(18, 44, 92, 0.95)',
    borderColor: '#38bdf8',
  });
  const pxOverlaySprites = readPixels(sOverlay);
  const spriteDelta = diffCount(pxOverlayLines, pxOverlaySprites, 8);

  // Live in-place texture swap: pure red -> pure green.
  sOverlay.updateTexture(dynTexId, texW, texH, greenRgba);
  const pxOverlayUpdated = readPixels(sOverlay);
  let texUpdateDelta = 0;
  let beforeChangedR = 0, beforeChangedG = 0;
  let afterChangedR = 0, afterChangedG = 0;
  for (let i = 0; i < pxOverlaySprites.length; i += 4) {
    const dr = Math.abs(pxOverlaySprites[i] - pxOverlayUpdated[i]);
    const dg = Math.abs(pxOverlaySprites[i + 1] - pxOverlayUpdated[i + 1]);
    const db = Math.abs(pxOverlaySprites[i + 2] - pxOverlayUpdated[i + 2]);
    if (Math.max(dr, dg, db) > 12) {
      texUpdateDelta++;
      beforeChangedR += pxOverlaySprites[i];
      beforeChangedG += pxOverlaySprites[i + 1];
      afterChangedR += pxOverlayUpdated[i];
      afterChangedG += pxOverlayUpdated[i + 1];
    }
  }
  const beforeMeanR = texUpdateDelta ? beforeChangedR / texUpdateDelta : 0;
  const beforeMeanG = texUpdateDelta ? beforeChangedG / texUpdateDelta : 0;
  const afterMeanR = texUpdateDelta ? afterChangedR / texUpdateDelta : 0;
  const afterMeanG = texUpdateDelta ? afterChangedG / texUpdateDelta : 0;
  sOverlay.dispose();

  const overlayProof = {
    lineDelta,
    spriteDelta,
    labelTexId: labelHandle.texId,
    dynTexId,
    texUpdateDelta,
    beforeMeanR: Number(beforeMeanR.toFixed(2)),
    beforeMeanG: Number(beforeMeanG.toFixed(2)),
    afterMeanR: Number(afterMeanR.toFixed(2)),
    afterMeanG: Number(afterMeanG.toFixed(2)),
  };

  // =========================================================================
  // 4. World Clipping Planes (Section Cut)
  // =========================================================================
  const sClip = await Stage.boot(makeCanvas(), {
    light: 'studio',
    camera: { mode: 'look_at', eye: [0, 0, 3.6], target: [0, 0, 0], fovDeg: 42 },
    entities: [
      {
        id: 'section_box',
        shape: { type: 'box', size: [1.6, 1.6, 1.6] },
        at: [0, 0, 0],
        material: { color: '#f0b840', roughness: 0.42, metallic: 0.1, doubleSided: true },
      },
    ],
  }, { skipInit: true });
  sClip.setSky('solid', { color: '#05080f' });
  const pxClipFull = readPixels(sClip);
  const clipTopBefore = regionRgbStats(pxClipFull, 82, 36, 238, 112);
  const clipBotBefore = regionRgbStats(pxClipFull, 82, 128, 238, 204);

  // Clip plane [0, -1, 0, 0]: dot(p, (0, -1, 0)) + 0 = -y < 0 discards y > 0 (top half).
  sClip.setClipPlanes([[0, -1, 0, 0]]);
  const pxClipCut = readPixels(sClip);
  const clipDelta = diffCount(pxClipFull, pxClipCut, 10);
  const clipTopAfter = regionRgbStats(pxClipCut, 82, 36, 238, 112);
  const clipBotAfter = regionRgbStats(pxClipCut, 82, 128, 238, 204);

  sClip.clearClipPlanes();
  const pxClipRestored = readPixels(sClip);
  const clipRestoreDelta = diffCount(pxClipFull, pxClipRestored, 6);
  sClip.dispose();

  const clipProof = {
    clipDelta,
    topBeforeLum: Number(clipTopBefore.meanLum.toFixed(2)),
    topAfterLum: Number(clipTopAfter.meanLum.toFixed(2)),
    botBeforeLum: Number(clipBotBefore.meanLum.toFixed(2)),
    botAfterLum: Number(clipBotAfter.meanLum.toFixed(2)),
    clipRestoreDelta,
  };

  // =========================================================================
  // 5. Scene Graph Hierarchy + Visibility + Auto-LOD
  // =========================================================================
  const sBlankRef = await Stage.boot(makeCanvas(), {
    camera: { mode: 'look_at', eye: [0.6, 0.8, 7.2], target: [0.6, 0.3, 0], fovDeg: 44 },
    entities: [
      { id: 'ref_hidden', shape: { type: 'box', size: [0.1, 0.1, 0.1] }, at: [0, 0, 0], visible: false },
    ],
  }, { skipInit: true });
  sBlankRef.setSky('solid', { color: '#060810' });
  const pxEmptySky = readPixels(sBlankRef);
  sBlankRef.dispose();

  const sHier = await Stage.boot(makeCanvas(), {
    light: 'studio',
    camera: { mode: 'look_at', eye: [0.6, 0.8, 7.2], target: [0.6, 0.3, 0], fovDeg: 44 },
    entities: [
      {
        id: 'parent',
        shape: { type: 'box', size: [0.95, 0.95, 0.95] },
        at: [-1.0, 0, 0],
        material: { color: '#ff5232', roughness: 0.4, metallic: 0.1 },
      },
      {
        id: 'child',
        parent: 'parent',
        shape: { type: 'sphere', radius: 0.48, segments: 32, rings: 24 },
        at: [0, 0.95, 0],
        material: { color: '#28e080', roughness: 0.35, metallic: 0.15 },
      },
    ],
  }, { skipInit: true });
  sHier.setSky('solid', { color: '#060810' });

  const childBefore = sHier.inspect().entities.find(e => e.id === 'child');
  const pxHierBefore = readPixels(sHier);

  // Move parent by [+2, 0, 0] and prove child inherits world offset +2.0 cleanly.
  sHier.move('parent', { at: [1.0, 0, 0] });
  const childAfter = sHier.inspect().entities.find(e => e.id === 'child');
  const pxHierAfter = readPixels(sHier);
  const hierDelta = diffCount(pxHierBefore, pxHierAfter, 8);
  const childShift = [
    childAfter.center[0] - childBefore.center[0],
    childAfter.center[1] - childBefore.center[1],
    childAfter.center[2] - childBefore.center[2],
  ];

  // Hiding parent must hide BOTH parent and child (zero rendered foreground pixels).
  sHier.setVisible('parent', false);
  const pxHidden = readPixels(sHier);
  const hiddenReport = sHier.inspect();
  const parentHiddenEnt = hiddenReport.entities.find(e => e.id === 'parent');
  const childHiddenEnt = hiddenReport.entities.find(e => e.id === 'child');
  const hiddenPixels = diffCount(pxHidden, pxEmptySky, 4);

  // Restore visibility and verify Auto-LOD cuts rendered triangles at far distance.
  sHier.setVisible('parent', true);
  sHier.camera({ mode: 'look_at', eye: [1.0, 0.8, 5.0], target: [1.0, 0.5, 0], fovDeg: 44 });
  sHier.setLod('child', [[0, 1.0], [12, 0.35]]);
  sHier.render();
  const lodNearTris = sHier.inspect().triangles;

  sHier.camera({ mode: 'look_at', eye: [1.0, 0.8, 22.0], target: [1.0, 0.5, 0], fovDeg: 44 });
  sHier.render();
  const lodFarTris = sHier.inspect().triangles;

  sHier.camera({ mode: 'look_at', eye: [1.0, 0.8, 5.0], target: [1.0, 0.5, 0], fovDeg: 44 });
  sHier.render();
  const lodRestoredTris = sHier.inspect().triangles;
  sHier.dispose();

  const hierarchyProof = {
    childShiftX: Number(childShift[0].toFixed(6)),
    childShiftY: Number(childShift[1].toFixed(6)),
    childShiftZ: Number(childShift[2].toFixed(6)),
    hierDelta,
    parentEffectiveVisible: parentHiddenEnt.effectiveVisible,
    childEffectiveVisible: childHiddenEnt.effectiveVisible,
    hiddenPixels,
    lodNearTris,
    lodFarTris,
    lodRestoredTris,
  };

  // =========================================================================
  // 6. PBR-Next (Anisotropy, Occlusion, Toon/Hologram/Dissolve) + Lossless GLB Round-Trip
  // =========================================================================
  const sPbr = await Stage.boot(makeCanvas(), {
    camera: { mode: 'look_at', eye: [0, 0.15, 2.7], target: [0, 0, 0], fovDeg: 42 },
    entities: [
      {
        id: 'orb',
        shape: { type: 'sphere', radius: 0.92, segments: 32, rings: 24 },
        at: [0, 0, 0],
        material: { color: '#dce2ec', metallic: 0.9, roughness: 0.35, anisotropy: 0.0 },
      },
    ],
  }, { skipInit: true });
  sPbr.setEnvironment({
    lights: [{ kind: 'directional', direction: [-0.45, -0.65, -0.6], color: [1.0, 0.98, 0.95], intensity: 4.0 }],
    ambient_sky: [0.32, 0.36, 0.44],
    ambient_ground: [0.16, 0.15, 0.14],
    ambient_intensity: 0.65,
    ibl_intensity: 1.4,
    ibl_preset: 0,
  });
  sPbr.setSky('solid', { color: '#0a0d14' });

  const pxAnisoOff = readPixels(sPbr);
  sPbr.setMaterial('orb', { anisotropy: 0.95, anisotropyRotation: 0.45 });
  const pxAnisoOn = readPixels(sPbr);
  const anisotropyDelta = diffCount(pxAnisoOff, pxAnisoOn, 4);

  // Stylized FX: PBR vs Toon, PBR vs Hologram, Dissolve (0.1 vs 0.8).
  sPbr.setMaterial('orb', {
    color: '#e06040',
    metallic: 0.0,
    roughness: 0.45,
    anisotropy: 0.0,
    stylizedMode: 'pbr',
    stylizedParam: 0.5,
  });
  const pxStylePbr = readPixels(sPbr);

  sPbr.setMaterial('orb', { stylizedMode: 'toon', stylizedParam: 0.4 });
  const pxStyleToon = readPixels(sPbr);
  const toonDelta = diffCount(pxStylePbr, pxStyleToon, 6);

  sPbr.setMaterial('orb', { stylizedMode: 'hologram', stylizedParam: 0.5, timePhase: 0.3 });
  const pxStyleHolo = readPixels(sPbr);
  const hologramDelta = diffCount(pxStylePbr, pxStyleHolo, 6);

  sPbr.setMaterial('orb', { stylizedMode: 'dissolve', stylizedParam: 0.1, timePhase: 0.0, doubleSided: true });
  const pxDissolveLow = readPixels(sPbr);
  sPbr.setMaterial('orb', { stylizedMode: 'dissolve', stylizedParam: 0.8, timePhase: 0.0, doubleSided: true });
  const pxDissolveHigh = readPixels(sPbr);
  const dissolveDelta = diffCount(pxDissolveLow, pxDissolveHigh, 8);
  sPbr.dispose();

  // Lossless glTF PBR-Next export + re-import + real occlusionTexture pixel proof.
  const sExp = await Stage.boot(makeCanvas(), {
    camera: { mode: 'look_at', eye: [0, 0.1, 2.7], target: [0, 0, 0], fovDeg: 42 },
    entities: [
      {
        id: 'pbr_next_orb',
        shape: { type: 'sphere', radius: 0.85, segments: 24, rings: 16 },
        at: [0, 0, 0],
        material: {
          color: '#d8e0ec',
          metallic: 0.1,
          roughness: 0.32,
          clearcoat: 0.9,
          clearcoatRoughness: 0.08,
          transmission: 0.6,
          ior: 1.42,
          sheen: '#66aaff',
          sheenRoughness: 0.35,
          iridescence: 0.85,
          anisotropy: 0.75,
          anisotropyRotation: 0.5,
          specularIntensity: 0.8,
          specularColor: '#ffe0c0',
          thickness: 0.65,
          attenuationColor: '#88ffd0',
          attenuationDistance: 1.8,
        },
      },
    ],
  }, { skipInit: true });
  const exportedGlb = sExp.exportGlb();
  sExp.dispose();

  const exportedJson = parseGlbJson(exportedGlb);
  const exportedExts = exportedJson.extensionsUsed || [];
  const exportedMatExts = exportedJson.materials?.[0]?.extensions || {};
  const requiredPbrNextExts = [
    'KHR_materials_clearcoat',
    'KHR_materials_transmission',
    'KHR_materials_sheen',
    'KHR_materials_iridescence',
    'KHR_materials_ior',
    'KHR_materials_anisotropy',
    'KHR_materials_specular',
    'KHR_materials_volume',
  ];
  const missingExportedExts = requiredPbrNextExts.filter(
    ext => !exportedExts.includes(ext) || !exportedMatExts[ext],
  );

  // Inject an embedded occlusionTexture into the exported PBR-Next GLB and re-import via addGlb.
  const occWhitePng = await makeSolidPngBytes(255, 255, 255, 255);
  const occDarkPng = await makeSolidPngBytes(20, 20, 20, 255);
  const glbPbrNextWithOcc = injectOcclusionIntoGlb(exportedGlb, occDarkPng, 1.0);
  const occGlbJson = parseGlbJson(glbPbrNextWithOcc);
  const hasExportedOcclusion = Boolean(occGlbJson.materials?.[0]?.occlusionTexture);

  const sReimport = await Stage.boot(makeCanvas(), {
    light: 'studio',
    camera: { mode: 'look_at', eye: [0, 0.1, 2.7], target: [0, 0, 0], fovDeg: 42 },
    entities: [],
  }, { skipInit: true });
  sReimport.setSky('solid', { color: '#080b12' });
  await sReimport.addGlb(glbPbrNextWithOcc, { id: 'pbr_next_reimported', animated: false });
  const pxReimported = readPixels(sReimport);
  const reimportReport = sReimport.inspect();
  let reimportNonBlank = 0;
  for (let i = 0; i < pxReimported.length; i += 4) {
    if (pxReimported[i] > 20 || pxReimported[i + 1] > 20 || pxReimported[i + 2] > 20) reimportNonBlank++;
  }
  sReimport.dispose();

  // Prove occlusionTexture genuinely darkens ambient/IBL pixels on GPU (white vs dark AO GLB).
  const sOccBase = await Stage.boot(makeCanvas(), {
    camera: { mode: 'look_at', eye: [0, 0, 2.7], target: [0, 0, 0], fovDeg: 42 },
    entities: [
      {
        id: 'occ_orb',
        shape: { type: 'sphere', radius: 0.88, segments: 24, rings: 16 },
        at: [0, 0, 0],
        material: { color: '#d8dce4', metallic: 0.0, roughness: 0.7 },
      },
    ],
  }, { skipInit: true });
  const occPlainGlb = sOccBase.exportGlb();
  sOccBase.dispose();

  const occEnvCfg = {
    lights: [{ kind: 'directional', direction: [-0.3, -0.6, -0.7], color: [1, 1, 1], intensity: 0.4 }],
    ambient_sky: [0.95, 0.95, 1.0],
    ambient_ground: [0.75, 0.75, 0.8],
    ambient_intensity: 1.45,
    ibl_intensity: 0.9,
    ibl_preset: 0,
  };

  const sOccWhite = await Stage.boot(makeCanvas(), {
    camera: { mode: 'look_at', eye: [0, 0, 2.7], target: [0, 0, 0], fovDeg: 42 },
    entities: [],
  }, { skipInit: true });
  sOccWhite.setEnvironment(occEnvCfg);
  sOccWhite.setSky('solid', { color: '#06080d' });
  await sOccWhite.addGlb(injectOcclusionIntoGlb(occPlainGlb, occWhitePng, 1.0), { id: 'occ_w', animated: false });
  const pxOccWhite = readPixels(sOccWhite);
  const occWhiteWarnings = sOccWhite.inspect().warnings.length;
  sOccWhite.dispose();

  const sOccDark = await Stage.boot(makeCanvas(), {
    camera: { mode: 'look_at', eye: [0, 0, 2.7], target: [0, 0, 0], fovDeg: 42 },
    entities: [],
  }, { skipInit: true });
  sOccDark.setEnvironment(occEnvCfg);
  sOccDark.setSky('solid', { color: '#06080d' });
  await sOccDark.addGlb(injectOcclusionIntoGlb(occPlainGlb, occDarkPng, 1.0), { id: 'occ_d', animated: false });
  const pxOccDark = readPixels(sOccDark);
  const occDarkWarnings = sOccDark.inspect().warnings.length;
  sOccDark.dispose();

  const occlusionDelta = diffCount(pxOccWhite, pxOccDark, 6);
  const occWhiteLum = regionRgbStats(pxOccWhite, 100, 60, 220, 180).meanLum;
  const occDarkLum = regionRgbStats(pxOccDark, 100, 60, 220, 180).meanLum;

  const pbrNextProof = {
    anisotropyDelta,
    toonDelta,
    hologramDelta,
    dissolveDelta,
    occlusionDelta,
    occWhiteLum: Number(occWhiteLum.toFixed(2)),
    occDarkLum: Number(occDarkLum.toFixed(2)),
    exportedExtensionsCount: exportedExts.length,
    missingExportedExts,
    hasExportedOcclusion,
    reimportWarnings: reimportReport.warnings,
    occWarnings: occWhiteWarnings + occDarkWarnings,
    reimportNonBlank,
  };

  // =========================================================================
  // 7. Zero-Warning three-adapter.js Drop-In Parity
  // =========================================================================
  const cAdapter = makeCanvas();
  const adapterViewer = await komyoPkg.Viewer.create(cAdapter);
  adapterViewer.resize(W, H);

  const threeScene = new T.Scene();
  threeScene.background = new T.Color('#102030');
  threeScene.fog = new T.Fog('#102030', 4.5, 18.0);

  const hemi = new T.HemisphereLight(0xffffff, 0x304050, 1.1);
  const dir = new T.DirectionalLight(0xfff4e0, 2.8);
  dir.position.set(3.2, 4.8, 4.2);
  threeScene.add(hemi, dir, dir.target);

  const makeMap = (r, g, b, a = 255) => {
    const buf = new Uint8Array(4 * 4 * 4);
    for (let i = 0; i < 16; i++) {
      buf[i * 4] = r; buf[i * 4 + 1] = g; buf[i * 4 + 2] = b; buf[i * 4 + 3] = a;
    }
    const tex = new T.DataTexture(buf, 4, 4);
    tex.needsUpdate = true;
    return tex;
  };
  const roughMap = makeMap(255, 96, 255, 255);
  const metalMap = makeMap(255, 255, 196, 255);
  const occMap = makeMap(220, 220, 220, 255);

  const physMat = new T.MeshPhysicalMaterial({
    color: new T.Color('#e86840'),
    roughness: 0.38,
    metalness: 0.25,
    clearcoat: 1.0,
    clearcoatRoughness: 0.08,
    sheen: 1.0,
    sheenColor: new T.Color('#88ccff'),
    sheenRoughness: 0.4,
    transmission: 0.4,
    ior: 1.5,
    anisotropy: 0.8,
    roughnessMap: roughMap,
    metalnessMap: metalMap,
    aoMap: occMap,
    aoMapIntensity: 0.9,
  });
  const physSphere = new T.Mesh(new T.SphereGeometry(0.75, 24, 18), physMat);
  physSphere.position.set(-0.55, 0.0, 0.0);
  threeScene.add(physSphere);

  const backBox = new T.Mesh(
    new T.BoxGeometry(1.1, 1.1, 0.4),
    new T.MeshStandardMaterial({ color: new T.Color('#38d890'), roughness: 0.45 }),
  );
  backBox.position.set(-0.55, 0.0, -1.5);
  threeScene.add(backBox);

  const lineGeo = new T.BufferGeometry();
  lineGeo.setAttribute('position', new T.Float32BufferAttribute([
    -2.0, -0.9, 0.4, 2.0, -0.9, 0.4,
    -2.0, -0.9, 0.4, -2.0, 1.1, 0.4,
    2.0, -0.9, 0.4, 2.0, 1.1, 0.4,
    -2.0, 1.1, 0.4, 2.0, 1.1, 0.4,
  ], 3));
  const lineSegs = new T.LineSegments(lineGeo, new T.LineBasicMaterial({ color: 0x38bdf8 }));
  threeScene.add(lineSegs);

  const spriteTex = makeMap(255, 220, 64, 255);
  const sprite = new T.Sprite(new T.SpriteMaterial({ map: spriteTex, color: 0xffffff }));
  sprite.position.set(1.05, 0.25, 0.2);
  sprite.scale.set(0.9, 0.9, 1.0);
  threeScene.add(sprite);

  const bridge = importThree(adapterViewer, threeScene);
  const threeCam = new T.PerspectiveCamera(44, W / H, 0.1, 60);
  threeCam.position.set(0, 0.25, 4.2);
  threeCam.lookAt(0, 0, 0);
  threeCam.updateMatrixWorld(true);
  const camViewBuf = cameraView(threeCam);

  adapterViewer.drawCamera(camViewBuf, 0, 0, false);
  const pxAdapter0 = readCanvasPixels(cAdapter);

  physSphere.position.x = 0.25;
  sprite.position.y = -0.35;
  bridge.sync();
  adapterViewer.drawCamera(camViewBuf, 0.1, 0, false);
  const pxAdapter1 = readCanvasPixels(cAdapter);

  const bgCorner = regionRgbStats(pxAdapter0, 2, 2, 22, 22);
  let adapterFgPixels = 0;
  for (let i = 0; i < pxAdapter0.length; i += 4) {
    if (
      Math.abs(pxAdapter0[i] - bgCorner.meanR) > 12 ||
      Math.abs(pxAdapter0[i + 1] - bgCorner.meanG) > 12 ||
      Math.abs(pxAdapter0[i + 2] - bgCorner.meanB) > 12
    ) {
      adapterFgPixels++;
    }
  }
  const adapterSyncDelta = diffCount(pxAdapter0, pxAdapter1, 8);
  adapterViewer.free();

  const adapterProof = {
    warnings: bridge.warnings,
    fgPixels: adapterFgPixels,
    syncDelta: adapterSyncDelta,
    bgMeanR: Number(bgCorner.meanR.toFixed(2)),
    bgMeanG: Number(bgCorner.meanG.toFixed(2)),
    bgMeanB: Number(bgCorner.meanB.toFixed(2)),
  };

  // =========================================================================
  // 8. Interactive Pointer Events + 3D TransformGizmo + FlyControls
  // =========================================================================
  const sInter = await Stage.boot(makeCanvas(), {
    light: 'studio',
    camera: { mode: 'look_at', eye: [0, 0.6, 4.2], target: [0, 0, 0], fovDeg: 44 },
    entities: [
      {
        id: 'hero_cube',
        shape: { type: 'box', size: [0.9, 0.9, 0.9] },
        at: [0, 0, 0],
        material: { color: '#607898', roughness: 0.45, metallic: 0.15 },
      },
    ],
  }, { skipInit: true });
  sInter.setSky('solid', { color: '#080b12' });
  const pxNoGizmo = readPixels(sInter);

  const clickedEntities = [];
  const enteredEntities = [];
  sInter.on('click', ev => clickedEntities.push(ev.entity));
  sInter.on('pointerenter', ev => enteredEntities.push(ev.entity));

  const moveEv = sInter.dispatchPointer('pointermove', W * 0.5, H * 0.5, { canvasCoords: true });
  const clickHitEv = sInter.dispatchPointer('click', W * 0.5, H * 0.5, { canvasCoords: true });
  const clickMissEv = sInter.dispatchPointer('click', 8, 8, { canvasCoords: true });

  const gizmo = sInter.attachGizmo('hero_cube', { mode: 'translate', size: 1.45 });
  const pxWithGizmo = readPixels(sInter);
  const gizmoDelta = diffCount(pxNoGizmo, pxWithGizmo, 10);

  const hitAxisResult = gizmo.hitAxis(0.30, 0.0);
  const beginAxisResult = gizmo.beginDrag(0.30, 0.0);
  const dragResult = gizmo.dragTo(0.62, 0.0);
  gizmo.endDrag();
  const pxAfterDrag = readPixels(sInter);
  const dragPixelDelta = diffCount(pxWithGizmo, pxAfterDrag, 8);
  const draggedEntity = sInter.inspect().entities.find(e => e.id === 'hero_cube');

  // FlyControls WASD camera step.
  const fly = new FlyControls(sInter, { flySpeed: 4.0, damping: 0 });
  const flyStartEye = [...fly.getState().eye];
  fly.setKey('KeyW', true);
  fly.update(0.1);
  fly.update(0.1);
  fly.setKey('KeyW', false);
  fly.setKey('KeyD', true);
  fly.update(0.1);
  fly.setKey('KeyD', false);
  fly.applyToStage(sInter);
  const pxAfterFly = readPixels(sInter);
  const flyEndEye = sInter.inspect().camera.eye;
  const flyDelta = [
    flyEndEye[0] - flyStartEye[0],
    flyEndEye[1] - flyStartEye[1],
    flyEndEye[2] - flyStartEye[2],
  ];
  const flyDist = Math.hypot(flyDelta[0], flyDelta[1], flyDelta[2]);
  const flyPixelDelta = diffCount(pxAfterDrag, pxAfterFly, 8);

  fly.dispose();
  gizmo.dispose();
  sInter.dispose();

  const interactionProof = {
    pointerEnterEntity: enteredEntities[0] ?? null,
    pointerMoveEntity: moveEv.entity,
    clickHitEntity: clickedEntities[0] ?? null,
    clickHitDistance: clickHitEv.hit ? Number(clickHitEv.hit.distance.toFixed(4)) : null,
    clickMissEntity: clickMissEv.entity,
    gizmoDelta,
    hitAxisResult,
    beginAxisResult,
    dragAxis: dragResult?.axis ?? null,
    dragDeltaX: dragResult ? Number(dragResult.delta.toFixed(4)) : 0,
    draggedCenter: draggedEntity.center.map(v => Number(v.toFixed(4))),
    dragPixelDelta,
    flyMode: fly.getMode(),
    flyDeltaX: Number(flyDelta[0].toFixed(4)),
    flyDeltaY: Number(flyDelta[1].toFixed(4)),
    flyDeltaZ: Number(flyDelta[2].toFixed(4)),
    flyDist: Number(flyDist.toFixed(4)),
    flyPixelDelta,
  };

  return {
    backend,
    transmission: transmissionProof,
    hdr: hdrProof,
    overlays: overlayProof,
    clipping: clipProof,
    hierarchy: hierarchyProof,
    pbrNext: pbrNextProof,
    adapter: adapterProof,
    interaction: interactionProof,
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

    // 1. Real-Time Screen-Space Transmission Refraction
    const tr = res.transmission;
    assert.equal(tr.silhouetteChecksPassed, true, `${mode}: glass interior pick mask must hit glass_orb`);
    assert.ok(tr.refractDelta > 1000, `${mode}: opaque vs glass refractDelta=${tr.refractDelta}`);
    assert.ok(tr.bgThroughGlassDelta > 1500, `${mode}: bgThroughGlassDelta=${tr.bgThroughGlassDelta}`);
    assert.ok(tr.refractedRedPx > 400 && tr.refractedGreenPx > 400,
      `${mode}: glass must refract both red (${tr.refractedRedPx}) and green (${tr.refractedGreenPx}) tiles`);

    // 2. Real .hdr RGBE Equirectangular Environment Map
    const hd = res.hdr;
    assert.ok(hd.hdrPeakRadiance > 4.0, `${mode}: HDR peak radiance must exceed 4.0 (got ${hd.hdrPeakRadiance})`);
    assert.ok(hd.hdrSkyDelta > 5000, `${mode}: hdrSkyDelta=${hd.hdrSkyDelta}`);
    assert.ok(hd.hdrMirrorDelta > 1200, `${mode}: hdrMirrorDelta=${hd.hdrMirrorDelta}`);
    assert.ok(hd.topMeanR + hd.topMeanB > hd.topMeanG + 40,
      `${mode}: sky top R+B (${hd.topMeanR}+${hd.topMeanB}) must exceed G+40 (${hd.topMeanG})`);
    assert.ok((hd.topMeanR + hd.topMeanB) * 0.5 > hd.topMeanG + 40,
      `${mode}: sky top must read magenta (R=${hd.topMeanR}, G=${hd.topMeanG}, B=${hd.topMeanB})`);
    assert.ok((hd.botMeanG + hd.botMeanB) * 0.5 > hd.botMeanR + 40,
      `${mode}: sky bottom must read cyan (R=${hd.botMeanR}, G=${hd.botMeanG}, B=${hd.botMeanB})`);

    // 3. Native GPU Lines + Billboard Sprites + 3D Text Labels + Live updateTexture
    const ov = res.overlays;
    assert.ok(ov.lineDelta > 800, `${mode}: lineDelta=${ov.lineDelta}`);
    assert.ok(ov.spriteDelta > 800, `${mode}: spriteDelta=${ov.spriteDelta}`);
    assert.ok(ov.texUpdateDelta > 1500, `${mode}: texUpdateDelta=${ov.texUpdateDelta}`);
    assert.ok(ov.afterMeanG > ov.beforeMeanG + 40,
      `${mode}: updateTexture green channel must rise (${ov.beforeMeanG} -> ${ov.afterMeanG})`);
    assert.ok(ov.afterMeanR < ov.beforeMeanR - 40,
      `${mode}: updateTexture red channel must drop (${ov.beforeMeanR} -> ${ov.afterMeanR})`);

    // 4. World Clipping Planes (Section Cut)
    const cl = res.clipping;
    assert.ok(cl.clipDelta > 3000, `${mode}: clipDelta=${cl.clipDelta}`);
    assert.ok(cl.topAfterLum < 22 && cl.topBeforeLum - cl.topAfterLum > 35,
      `${mode}: clipped top half must drop to background (${cl.topBeforeLum} -> ${cl.topAfterLum})`);
    assert.ok(cl.botAfterLum > 45 && Math.abs(cl.botAfterLum - cl.botBeforeLum) < 25,
      `${mode}: unclipped bottom half must stay lit (${cl.botBeforeLum} -> ${cl.botAfterLum})`);
    assert.ok(cl.clipRestoreDelta < 50, `${mode}: clearClipPlanes must restore box (delta=${cl.clipRestoreDelta})`);

    // 5. Scene Graph Hierarchy + Visibility + Auto-LOD
    const hi = res.hierarchy;
    assert.ok(Math.abs(hi.childShiftX - 2.0) < 1e-4, `${mode}: childShiftX=${hi.childShiftX}`);
    assert.ok(Math.abs(hi.childShiftY) < 1e-4, `${mode}: childShiftY=${hi.childShiftY}`);
    assert.ok(Math.abs(hi.childShiftZ) < 1e-4, `${mode}: childShiftZ=${hi.childShiftZ}`);
    assert.ok(hi.hierDelta > 1500, `${mode}: hierDelta=${hi.hierDelta}`);
    assert.equal(hi.parentEffectiveVisible, false, `${mode}: parent must be hidden`);
    assert.equal(hi.childEffectiveVisible, false, `${mode}: child must inherit parent hidden state`);
    assert.equal(hi.hiddenPixels, 0, `${mode}: hiddenPixels=${hi.hiddenPixels} (expected 0)`);
    assert.ok(hi.lodFarTris < hi.lodNearTris * 0.65,
      `${mode}: Auto-LOD must reduce far triangles (${hi.lodNearTris} -> ${hi.lodFarTris})`);
    assert.equal(hi.lodRestoredTris, hi.lodNearTris,
      `${mode}: Auto-LOD must restore near triangles (${hi.lodRestoredTris} !== ${hi.lodNearTris})`);

    // 6. PBR-Next (Anisotropy, Occlusion, Toon/Hologram/Dissolve) + Lossless GLB Round-Trip
    const pn = res.pbrNext;
    assert.ok(pn.anisotropyDelta > 800, `${mode}: anisotropyDelta=${pn.anisotropyDelta}`);
    assert.ok(pn.toonDelta > 800, `${mode}: toonDelta=${pn.toonDelta}`);
    assert.ok(pn.hologramDelta > 800, `${mode}: hologramDelta=${pn.hologramDelta}`);
    assert.ok(pn.dissolveDelta > 800, `${mode}: dissolveDelta=${pn.dissolveDelta}`);
    assert.ok(pn.occlusionDelta > 800, `${mode}: occlusionDelta=${pn.occlusionDelta}`);
    assert.ok(pn.occDarkLum < pn.occWhiteLum - 15,
      `${mode}: dark occlusion map must darken sphere (${pn.occWhiteLum} -> ${pn.occDarkLum})`);
    assert.deepEqual(pn.missingExportedExts, [], `${mode}: dropped GLB PBR-Next extensions: ${pn.missingExportedExts}`);
    assert.equal(pn.hasExportedOcclusion, true, `${mode}: GLB must carry occlusionTexture`);
    assert.deepEqual(pn.reimportWarnings, [], `${mode}: GLB PBR-Next re-import warnings: ${pn.reimportWarnings}`);
    assert.equal(pn.occWarnings, 0, `${mode}: occlusion GLB import warnings=${pn.occWarnings}`);
    assert.ok(pn.reimportNonBlank > 1000, `${mode}: re-imported PBR-Next GLB non-blank pixels=${pn.reimportNonBlank}`);

    // 7. Zero-Warning three-adapter.js Drop-In Parity
    const ad = res.adapter;
    assert.deepEqual(ad.warnings, [], `${mode}: importThree must emit zero warnings (got: ${ad.warnings.join('; ')})`);
    assert.ok(ad.fgPixels > 3000, `${mode}: adapter rendered fgPixels=${ad.fgPixels}`);
    assert.ok(ad.bgMeanB > ad.bgMeanR + 8, `${mode}: #102030 sky background expected B > R (${ad.bgMeanR}, ${ad.bgMeanG}, ${ad.bgMeanB})`);
    assert.ok(ad.syncDelta > 500, `${mode}: adapter bridge.sync() delta=${ad.syncDelta}`);

    // 8. Interactive Pointer Events + 3D TransformGizmo + FlyControls
    const ix = res.interaction;
    assert.equal(ix.pointerEnterEntity, 'hero_cube', `${mode}: pointerenter entity=${ix.pointerEnterEntity}`);
    assert.equal(ix.clickHitEntity, 'hero_cube', `${mode}: click hit entity=${ix.clickHitEntity}`);
    assert.equal(ix.clickMissEntity, null, `${mode}: empty corner click must miss (got ${ix.clickMissEntity})`);
    assert.ok(ix.gizmoDelta > 200, `${mode}: gizmoDelta=${ix.gizmoDelta}`);
    assert.equal(ix.hitAxisResult, 'x', `${mode}: gizmo.hitAxis expected 'x', got ${ix.hitAxisResult}`);
    assert.equal(ix.beginAxisResult, 'x', `${mode}: gizmo.beginDrag expected 'x', got ${ix.beginAxisResult}`);
    assert.equal(ix.dragAxis, 'x', `${mode}: gizmo.dragTo axis=${ix.dragAxis}`);
    assert.ok(ix.dragDeltaX > 0.3 && ix.draggedCenter[0] > 0.3,
      `${mode}: gizmo drag must translate entity along +X > 0.3 (delta=${ix.dragDeltaX}, center=${ix.draggedCenter})`);
    assert.ok(Math.abs(ix.draggedCenter[1]) < 1e-3 && Math.abs(ix.draggedCenter[2]) < 1e-3,
      `${mode}: X-axis gizmo drag must not drift Y/Z (${ix.draggedCenter})`);
    assert.ok(ix.dragPixelDelta > 400, `${mode}: gizmo drag pixel delta=${ix.dragPixelDelta}`);
    assert.equal(ix.flyMode, 'fly', `${mode}: FlyControls mode=${ix.flyMode}`);
    assert.ok(ix.flyDist > 0.5 && ix.flyDeltaZ < -0.4 && ix.flyDeltaX > 0.2,
      `${mode}: FlyControls WASD must move camera forward+right (dx=${ix.flyDeltaX}, dz=${ix.flyDeltaZ}, dist=${ix.flyDist})`);
    assert.ok(ix.flyPixelDelta > 300, `${mode}: FlyControls camera move pixel delta=${ix.flyPixelDelta}`);

    console.log(`[zerogap] ${mode.toUpperCase()} 8/8 PASS`);
  } finally {
    await browser.close();
  }
}
