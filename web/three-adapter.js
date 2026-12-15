/**
 * Optional migration helper. Snapshot an application's existing scene into
 * Kōmyō, then call sync() after updating its transforms or animation mixer.
 * Reimport to change materials, topology, instance counts or visibility.
 * No runtime imports. The standalone viewer does not need this module.
 */

const STRIDE = 12; // xyz, normal, uv, linear rgba

function threeCompressedKtxpFormat(format, srgbHint) {
  switch (format) {
    case 33776: return { id: 2, srgb: srgbHint, hasAlpha: false }; // BC1 RGB
    case 33777: return { id: 2, srgb: srgbHint, hasAlpha: true };  // BC1 RGBA
    case 35916: return { id: 2, srgb: true, hasAlpha: false };     // BC1 SRGB
    case 35917: return { id: 2, srgb: true, hasAlpha: true };      // BC1 SRGB_ALPHA
    case 33779: return { id: 3, srgb: srgbHint, hasAlpha: true };  // BC3 RGBA
    case 35919: return { id: 3, srgb: true, hasAlpha: true };      // BC3 SRGB_ALPHA
    case 36492: return { id: 4, srgb: srgbHint, hasAlpha: true };  // BC7 UNORM/SRGB
    case 36493: return { id: 4, srgb: true, hasAlpha: true };      // BC7 SRGB
    case 37492: return { id: 5, srgb: srgbHint, hasAlpha: false }; // ETC2 RGB8
    case 37493: return { id: 5, srgb: true, hasAlpha: false };     // ETC2 SRGB8
    case 37496: return { id: 6, srgb: srgbHint, hasAlpha: true };  // ETC2 RGBA8
    case 37497: return { id: 6, srgb: true, hasAlpha: true };      // ETC2 SRGB8_ALPHA8
    case 37808: return { id: 7, srgb: srgbHint, hasAlpha: true };  // ASTC 4x4
    case 37840: return { id: 7, srgb: true, hasAlpha: true };      // ASTC 4x4 SRGB
    default: return null;
  }
}

function isKtxpBytes(bytes) {
  return bytes && bytes.length >= 16 &&
    bytes[0] === 0x4B && bytes[1] === 0x54 && bytes[2] === 0x58 && bytes[3] === 0x50;
}

function packCompressedTextureToKtx2(texture) {
  if (texture.userData?.ktx2Bytes instanceof Uint8Array && texture.userData.ktx2Bytes.length >= 16) {
    const img = texture.image || texture.mipmaps?.[0];
    const width = img?.width || 4;
    const height = img?.height || 4;
    return { width, height, ktx2: texture.userData.ktx2Bytes };
  }
  const mips = Array.isArray(texture.mipmaps) && texture.mipmaps.length > 0
    ? texture.mipmaps
    : (texture.image?.data ? [texture.image] : null);
  if (!mips || mips.length === 0) return null;
  const srgbHint = texture.colorSpace === 'srgb' || texture.encoding === 3001;
  const info = threeCompressedKtxpFormat(texture.format, srgbHint);
  if (!info) return null;
  const width = mips[0].width;
  const height = mips[0].height;
  if (![width, height].every(n => Number.isInteger(n) && n > 0 && n <= 4096)) return null;
  const levelCount = Math.min(mips.length, 16);
  let totalSize = 16;
  for (let i = 0; i < levelCount; i++) {
    const d = mips[i].data;
    if (!(d instanceof Uint8Array || d instanceof Uint8ClampedArray)) return null;
    totalSize += 12 + d.byteLength;
  }
  // Pack into Komyo's zero-overhead KTXP pretranscoded binary container (supported by both pkg-core and full pkg).
  const out = new Uint8Array(totalSize);
  const dv = new DataView(out.buffer);
  out[0] = 0x4B; out[1] = 0x54; out[2] = 0x58; out[3] = 0x50; // "KTXP"
  dv.setUint32(4, width, true);
  dv.setUint32(8, height, true);
  out[12] = info.id;
  out[13] = (info.srgb ? 1 : 0) | (info.hasAlpha ? 2 : 0);
  dv.setUint16(14, levelCount, true);
  let pos = 16;
  for (let i = 0; i < levelCount; i++) {
    const m = mips[i];
    const d = m.data;
    const mw = Math.max(1, m.width | 0);
    const mh = Math.max(1, m.height | 0);
    dv.setUint32(pos, mw, true);
    dv.setUint32(pos + 4, mh, true);
    dv.setUint32(pos + 8, d.byteLength, true);
    pos += 12;
    out.set(d instanceof Uint8Array ? d : new Uint8Array(d.buffer, d.byteOffset, d.byteLength), pos);
    pos += d.byteLength;
  }
  return { width, height, ktx2: out };
}

function halfToFloat(h) {
  const s = (h & 0x8000) >> 15;
  const e = (h & 0x7c00) >> 10;
  const f = h & 0x03ff;
  if (e === 0) return (s ? -1 : 1) * (f / 1024) * 6.103515625e-5;
  if (e === 31) return f ? NaN : (s ? -Infinity : Infinity);
  return (s ? -1 : 1) * (1 + f / 1024) * Math.pow(2, e - 15);
}

function encodeRgbmPixel(r, g, b, out, off) {
  const cr = Math.max(0, Number.isFinite(r) ? r : 0) / 16.0;
  const cg = Math.max(0, Number.isFinite(g) ? g : 0) / 16.0;
  const cb = Math.max(0, Number.isFinite(b) ? b : 0) / 16.0;
  let m = Math.max(cr, cg, cb, 1e-6);
  m = Math.min(1.0, Math.ceil(m * 255.0) / 255.0);
  out[off] = Math.min(255, Math.round(Math.min(1.0, cr / m) * 255.0));
  out[off + 1] = Math.min(255, Math.round(Math.min(1.0, cg / m) * 255.0));
  out[off + 2] = Math.min(255, Math.round(Math.min(1.0, cb / m) * 255.0));
  out[off + 3] = Math.max(1, Math.min(255, Math.round(m * 255.0)));
}

function readImagePixels(image, flipY) {
  const width = image?.videoWidth || image?.naturalWidth || image?.width;
  const height = image?.videoHeight || image?.naturalHeight || image?.height;
  if (![width, height].every(n => Number.isInteger(n) && n > 0 && n <= 4096)) {
    throw Error('Texture unavailable or larger than 4096 pixels per side.');
  }
  const pixelCount = width * height;
  const data = image.data;
  if (data) {
    let rgba;
    let isHdrRgbm = false;
    if (data instanceof Float32Array || data instanceof Uint16Array) {
      const isHalf = data instanceof Uint16Array;
      const ch = Math.round(data.length / pixelCount);
      if (ch < 1 || ch > 4 || data.length !== pixelCount * ch) {
        throw Error('Unsupported float/half-float DataTexture channel layout.');
      }
      const read = i => (isHalf ? halfToFloat(data[i]) : data[i]);
      let maxVal = 0;
      for (let i = 0; i < data.length; i++) {
        const v = read(i);
        if (Number.isFinite(v) && v > maxVal) maxVal = v;
      }
      rgba = new Uint8Array(pixelCount * 4);
      if (maxVal > 1.01 && ch >= 3) {
        isHdrRgbm = true;
        for (let p = 0; p < pixelCount; p++) {
          const s = p * ch;
          encodeRgbmPixel(read(s), read(s + 1), read(s + 2), rgba, p * 4);
        }
      } else {
        for (let p = 0; p < pixelCount; p++) {
          const s = p * ch, d = p * 4;
          const r = read(s);
          const g = ch >= 2 ? read(s + 1) : r;
          const b = ch >= 3 ? read(s + 2) : r;
          const a = ch === 4 ? read(s + 3) : 1.0;
          rgba[d] = Math.max(0, Math.min(255, Math.round((Number.isFinite(r) ? r : 0) * 255)));
          rgba[d + 1] = Math.max(0, Math.min(255, Math.round((Number.isFinite(g) ? g : 0) * 255)));
          rgba[d + 2] = Math.max(0, Math.min(255, Math.round((Number.isFinite(b) ? b : 0) * 255)));
          rgba[d + 3] = Math.max(0, Math.min(255, Math.round((Number.isFinite(a) ? a : 1) * 255)));
        }
      }
    } else if (data instanceof Uint8Array || data instanceof Uint8ClampedArray) {
      const ch = Math.round(data.length / pixelCount);
      if (ch < 1 || ch > 4 || data.length !== pixelCount * ch) {
        throw Error('Unsupported uncompressed DataTexture channel layout.');
      }
      if (ch === 4) {
        rgba = new Uint8Array(data.length);
        rgba.set(data);
      } else {
        rgba = new Uint8Array(pixelCount * 4);
        for (let p = 0; p < pixelCount; p++) {
          const s = p * ch, d = p * 4;
          const r = data[s];
          rgba[d] = r;
          rgba[d + 1] = ch >= 2 ? data[s + 1] : r;
          rgba[d + 2] = ch >= 3 ? data[s + 2] : r;
          rgba[d + 3] = 255;
        }
      }
    } else {
      throw Error('Unsupported DataTexture typed array.');
    }
    if (flipY) {
      const stride = 4 * width;
      const flipped = new Uint8Array(rgba.length);
      for (let y = 0; y < height; y++) {
        flipped.set(rgba.subarray(y * stride, (y + 1) * stride), (height - y - 1) * stride);
      }
      return { width, height, rgba: flipped, isHdrRgbm };
    }
    return { width, height, rgba, isHdrRgbm };
  }
  const canvas = typeof OffscreenCanvas === 'function'
    ? new OffscreenCanvas(width, height)
    : document.createElement('canvas');
  canvas.width = width;
  canvas.height = height;
  const context = canvas.getContext('2d');
  context.drawImage(image, 0, 0, width, height);
  const src = context.getImageData(0, 0, width, height).data;
  const rgba = new Uint8Array(src.length);
  if (flipY && !(typeof ImageBitmap === 'function' && image instanceof ImageBitmap)) {
    const stride = 4 * width;
    for (let y = 0; y < height; y++) {
      rgba.set(src.subarray(y * stride, (y + 1) * stride), (height - y - 1) * stride);
    }
  } else rgba.set(src);
  return { width, height, rgba, isHdrRgbm: false };
}

function pixels(texture) {
  if (texture.isCompressedTexture) {
    const packed = packCompressedTextureToKtx2(texture);
    if (packed) return packed;
    const m0 = Array.isArray(texture.mipmaps) && texture.mipmaps.length > 0 ? texture.mipmaps[0] : texture.image;
    if (texture.format === 1023 && m0?.data && Number.isInteger(m0.width) && Number.isInteger(m0.height) &&
        m0.data.length === m0.width * m0.height * 4) {
      const rgba = new Uint8Array(m0.data.length);
      rgba.set(m0.data);
      return { width: m0.width, height: m0.height, rgba, isHdrRgbm: false };
    }
    throw Error('Unsupported compressed texture format; provide KTX2 or BC1/BC3/BC7/ETC2/ASTC mipmaps.');
  }
  return readImagePixels(texture.image, Boolean(texture.flipY));
}

function isSrgbTexture(tex) {
  return Boolean(tex && (tex.colorSpace === 'srgb' || tex.encoding === 3001));
}

function isLinearRawTexture(tex) {
  if (!tex || !tex.isTexture || tex.isCubeTexture || tex.isData3DTexture || tex.isCompressedTexture) return false;
  if (tex.isRenderTargetTexture || tex.userData?.komyoBinding) return false;
  if (isSrgbTexture(tex)) return false;
  return true;
}

function flipRows(bytes, width, height, bytesPerPixel) {
  const stride = width * bytesPerPixel;
  const out = new Uint8Array(bytes.byteLength);
  for (let y = 0; y < height; y++) {
    out.set(bytes.subarray(y * stride, (y + 1) * stride), (height - y - 1) * stride);
  }
  return out;
}

function snapshotPmremEquirect(tex) {
  if (!tex) return null;
  if (tex.isCubeTexture) {
    try {
      const eq = cubeTextureToEquirect(tex, 256, 128);
      return {
        kind: 'rgba8',
        width: eq.width,
        height: eq.height,
        rgba: eq.rgba,
        isHdrRgbm: Boolean(eq.isHdrRgbm),
      };
    } catch {
      return null;
    }
  }
  if (tex.isDataTexture && tex.image?.data) {
    const typed = packTypedDataTexture(tex);
    if (typed && (typed.format === 'rgba16f' || typed.format === 'rgba32f')) {
      const bpp = typed.format === 'rgba32f' ? 16 : 8;
      // DataTexture with flipY=false puts nadir at row 0; HdrImage expects zenith at row 0.
      const envBytes = flipRows(typed.bytes, typed.width, typed.height, bpp);
      const rgbmImg = readImagePixels(tex.image, !tex.flipY);
      return {
        kind: typed.format,
        width: typed.width,
        height: typed.height,
        bytes: envBytes,
        rgba: rgbmImg.rgba,
        isHdrRgbm: Boolean(rgbmImg.isHdrRgbm),
      };
    }
  }
  try {
    const img = pixels(tex);
    if (img.ktx2) return null;
    const rgba = flipRows(img.rgba, img.width, img.height, 4);
    return {
      kind: 'rgba8',
      width: img.width,
      height: img.height,
      rgba,
      isHdrRgbm: Boolean(img.isHdrRgbm),
    };
  } catch {
    return null;
  }
}

function cubeUvStripToEquirect(stripPixels, stripW, stripH, cubeSize, outW = 256, outH = 128) {
  const isFloat = stripPixels instanceof Float32Array;
  const bytes = new Uint8Array(outW * outH * 4 * 4);
  const floats = new Float32Array(bytes.buffer);
  const rgba = new Uint8Array(outW * outH * 4);
  let maxVal = 0;
  for (let py = 0; py < outH; py++) {
    const theta = ((py + 0.5) / outH) * Math.PI;
    const sinT = Math.sin(theta), cosT = Math.cos(theta);
    for (let px = 0; px < outW; px++) {
      const phi = ((px + 0.5) / outW - 0.5) * Math.PI * 2;
      const dx = sinT * Math.cos(phi);
      const dy = cosT;
      const dz = sinT * Math.sin(phi);
      const ax = Math.abs(dx), ay = Math.abs(dy), az = Math.abs(dz);
      let face, u, v;
      if (ax >= ay && ax >= az) {
        if (dx > 0) { face = 0; u = dz / ax; v = dy / ax; }
        else { face = 3; u = -dz / ax; v = dy / ax; }
      } else if (ay >= ax && ay >= az) {
        if (dy > 0) { face = 1; u = -dx / ay; v = -dz / ay; }
        else { face = 4; u = -dx / ay; v = dz / ay; }
      } else {
        if (dz > 0) { face = 2; u = -dx / az; v = dy / az; }
        else { face = 5; u = dx / az; v = dy / az; }
      }
      const fu = Math.max(0, Math.min(1, 0.5 * (u + 1))) * (cubeSize - 2) + 1;
      const fv = Math.max(0, Math.min(1, 0.5 * (v + 1))) * (cubeSize - 2) + 1;
      const col = face % 3;
      const row = face > 2 ? 1 : 0;
      const sx = Math.min(stripW - 1, Math.max(0, Math.floor(col * cubeSize + fu)));
      const sy = Math.min(stripH - 1, Math.max(0, Math.floor(row * cubeSize + fv)));
      const si = (sy * stripW + sx) * 4;
      const di = (py * outW + px) * 4;
      const r = isFloat ? stripPixels[si] : stripPixels[si] / 255;
      const g = isFloat ? stripPixels[si + 1] : stripPixels[si + 1] / 255;
      const b = isFloat ? stripPixels[si + 2] : stripPixels[si + 2] / 255;
      const sr = Number.isFinite(r) && r > 0 ? r : 0;
      const sg = Number.isFinite(g) && g > 0 ? g : 0;
      const sb = Number.isFinite(b) && b > 0 ? b : 0;
      floats[di] = sr;
      floats[di + 1] = sg;
      floats[di + 2] = sb;
      floats[di + 3] = 1;
      if (sr > maxVal) maxVal = sr;
      if (sg > maxVal) maxVal = sg;
      if (sb > maxVal) maxVal = sb;
    }
  }
  const isHdrRgbm = maxVal > 1.01;
  for (let p = 0; p < outW * outH; p++) {
    const o = p * 4;
    if (isHdrRgbm) {
      encodeRgbmPixel(floats[o], floats[o + 1], floats[o + 2], rgba, o);
    } else {
      rgba[o] = Math.min(255, Math.round(floats[o] * 255));
      rgba[o + 1] = Math.min(255, Math.round(floats[o + 1] * 255));
      rgba[o + 2] = Math.min(255, Math.round(floats[o + 2] * 255));
      rgba[o + 3] = 255;
    }
  }
  return { kind: 'rgba32f', width: outW, height: outH, bytes, rgba, isHdrRgbm };
}

function cubeTextureToEquirect(cubeTex, outW = 256, outH = 128) {
  const faces = Array.isArray(cubeTex?.images) && cubeTex.images.length === 6
    ? cubeTex.images
    : (Array.isArray(cubeTex?.image) && cubeTex.image.length === 6 ? cubeTex.image : null);
  if (!faces) throw Error('CubeTexture requires 6 valid face images.');
  const decoded = faces.map(f => readImagePixels(f, false));
  const isHdr = decoded.some(f => f.isHdrRgbm);
  const rgba = new Uint8Array(outW * outH * 4);
  for (let py = 0; py < outH; py++) {
    const theta = ((py + 0.5) / outH) * Math.PI;
    const sinT = Math.sin(theta), cosT = Math.cos(theta);
    for (let px = 0; px < outW; px++) {
      const phi = ((px + 0.5) / outW - 0.5) * Math.PI * 2;
      const dx = sinT * Math.cos(phi);
      const dy = cosT;
      const dz = sinT * Math.sin(phi);
      const ax = Math.abs(dx), ay = Math.abs(dy), az = Math.abs(dz);
      let faceIdx, sc, tc, ma;
      if (ax >= ay && ax >= az) {
        ma = ax;
        if (dx > 0) { faceIdx = 0; sc = -dz; tc = -dy; }
        else { faceIdx = 1; sc = dz; tc = -dy; }
      } else if (ay >= ax && ay >= az) {
        ma = ay;
        if (dy > 0) { faceIdx = 2; sc = dx; tc = dz; }
        else { faceIdx = 3; sc = dx; tc = -dz; }
      } else {
        ma = az;
        if (dz > 0) { faceIdx = 4; sc = dx; tc = -dy; }
        else { faceIdx = 5; sc = -dx; tc = -dy; }
      }
      const f = decoded[faceIdx];
      const u = Math.max(0, Math.min(1, 0.5 * (sc / ma + 1)));
      const v = Math.max(0, Math.min(1, 0.5 * (tc / ma + 1)));
      const sx = Math.min(f.width - 1, Math.floor(u * f.width));
      const sy = Math.min(f.height - 1, Math.floor(v * f.height));
      const si = (sy * f.width + sx) * 4;
      const di = (py * outW + px) * 4;
      rgba[di] = f.rgba[si];
      rgba[di + 1] = f.rgba[si + 1];
      rgba[di + 2] = f.rgba[si + 2];
      rgba[di + 3] = f.rgba[si + 3];
    }
  }
  return { width: outW, height: outH, rgba, isHdrRgbm: isHdr };
}

function isLiveDomTexture(tex) {
  if (!tex || tex.isCompressedTexture) return false;
  if (tex.isVideoTexture || tex.isCanvasTexture) return true;
  const img = tex.image;
  if (!img || img.data) return false;
  if (typeof HTMLCanvasElement === 'function' && img instanceof HTMLCanvasElement) return true;
  if (typeof OffscreenCanvas === 'function' && img instanceof OffscreenCanvas) return true;
  if (typeof HTMLVideoElement === 'function' && img instanceof HTMLVideoElement) return true;
  return img.tagName === 'CANVAS' || img.tagName === 'VIDEO';
}

function isLiveDataTexture(tex) {
  if (!tex || tex.isCompressedTexture || tex.isData3DTexture || tex.isCubeTexture) return false;
  if (tex.isDataTexture) return Boolean(tex.image?.data);
  return false;
}

function buildSamplerJson(tex, linear = false) {
  if (!tex && !linear) return null;
  const s = {};
  if (tex) {
    const wu = threeWrap(tex.wrapS);
    const wv = threeWrap(tex.wrapT);
    const f = threeFilter(tex.minFilter, tex.magFilter);
    if (wu !== 'repeat') s.wrap_u = wu;
    if (wv !== 'repeat') s.wrap_v = wv;
    if (f !== 'linear') s.filter = f;
    const hasExplicitMips = Boolean(tex.isCompressedTexture && Array.isArray(tex.mipmaps) && tex.mipmaps.length > 1);
    if ((tex.generateMipmaps !== false || hasExplicitMips) && tex.minFilter !== 1003 && tex.minFilter !== 1006) {
      s.mipmaps = true;
    }
    if (Number.isFinite(tex.anisotropy) && tex.anisotropy > 1) {
      s.anisotropy = Math.min(16, Math.max(1, Math.round(tex.anisotropy)));
    }
  }
  if (linear) s.linear = true;
  return Object.keys(s).length > 0 ? JSON.stringify(s) : null;
}

function packTypedDataTexture(tex) {
  if (!tex?.isDataTexture || !tex.image?.data) return null;
  const width = tex.image.width, height = tex.image.height, data = tex.image.data;
  if (!Number.isInteger(width) || !Number.isInteger(height) || width <= 0 || height <= 0 || width > 4096 || height > 4096) {
    return null;
  }
  const pixelCount = width * height;
  let format = null;
  let bytesPerPixel = 0;
  if (data instanceof Float32Array && data.length === pixelCount * 4) {
    format = 'rgba32f';
    bytesPerPixel = 16;
  } else if (data instanceof Uint16Array && data.length === pixelCount * 4 && tex.type === 1016) {
    format = 'rgba16f';
    bytesPerPixel = 8;
  } else if ((data instanceof Uint8Array || data instanceof Uint8ClampedArray) && data.length === pixelCount && tex.format === 1028) {
    format = 'r8';
    bytesPerPixel = 1;
  } else if ((data instanceof Uint8Array || data instanceof Uint8ClampedArray) && data.length === pixelCount * 2 && tex.format === 1030) {
    format = 'rg8';
    bytesPerPixel = 2;
  } else {
    return null;
  }
  const raw = new Uint8Array(data.buffer, data.byteOffset, data.byteLength);
  let bytes;
  if (tex.flipY) {
    const stride = width * bytesPerPixel;
    bytes = new Uint8Array(raw.byteLength);
    for (let y = 0; y < height; y++) {
      bytes.set(raw.subarray(y * stride, (y + 1) * stride), (height - y - 1) * stride);
    }
  } else {
    bytes = new Uint8Array(raw);
  }
  return { width, height, format, bytes, samplerJson: buildSamplerJson(tex) };
}

function threeWrap(mode) {
  if (mode === 1001 || mode === 33071) return 'clamp_to_edge';
  if (mode === 1002 || mode === 33648) return 'mirrored_repeat';
  return 'repeat';
}

function threeFilter(minFilter, magFilter) {
  if (magFilter === 1003 || magFilter === 9728 ||
      minFilter === 1003 || minFilter === 1004 || minFilter === 1005 ||
      minFilter === 9728 || minFilter === 9984 || minFilter === 9986) {
    return 'nearest';
  }
  return 'linear';
}

function textureEntry(width, height, tex, linear = false) {
  const entry = { width, height };
  if (tex) {
    const wu = threeWrap(tex.wrapS);
    const wv = threeWrap(tex.wrapT);
    const f = threeFilter(tex.minFilter, tex.magFilter);
    if (wu !== 'repeat') entry.wrap_u = wu;
    if (wv !== 'repeat') entry.wrap_v = wv;
    if (f !== 'linear') entry.filter = f;
    const hasExplicitMips = Boolean(tex.isCompressedTexture && Array.isArray(tex.mipmaps) && tex.mipmaps.length > 1);
    if ((tex.generateMipmaps !== false || hasExplicitMips) && tex.minFilter !== 1003 && tex.minFilter !== 1006) {
      entry.mipmaps = true;
    }
    if (Number.isFinite(tex.anisotropy) && tex.anisotropy > 1) {
      entry.anisotropy = Math.min(16, Math.max(1, Math.round(tex.anisotropy)));
    }
  }
  if (linear) entry.linear = true;
  return entry;
}

function uvTransform(tex, texture, warn) {
  const sx = tex?.repeat?.x ?? 1, sy = tex?.repeat?.y ?? 1;
  const cx = tex?.center?.x ?? 0, cy = tex?.center?.y ?? 0;
  const angle = tex?.rotation || 0, c = Math.cos(angle), s = Math.sin(angle);
  if (angle && sx !== sy) warn('Rotation with unequal texture scaling is approximate.');
  const offset = [(tex?.offset?.x || 0) + cx - sx * (c * cx + s * cy),
    (tex?.offset?.y || 0) + cy - sy * (c * cy - s * cx)];
  return { texture, offset, scale: [sx, sy], rotation: -angle };
}

function maps(description, warn, liveTextures) {
  const textures = new Map(), packedMr = new Map(), packedAlpha = new Map(), equirects = new Map(), bumpNormals = new Map();
  const chunks = [];
  let size = 0;
  let liveUploadFn = null;
  let onAllocTex = null;

  function pushImage(entry, rgba) {
    if (size + rgba.length > 256 * 1024 * 1024) throw Error('Texture budget exceeds 256 MiB.');
    const texture = description.textures.push(entry) - 1;
    chunks.push(rgba);
    size += rgba.length;
    return texture;
  }

  function reference(tex, channel = 'rgba') {
    if (!tex) return null;
    if (tex.channel || tex.matrixAutoUpdate === false) {
      warn('Skipped texture using a secondary UV set or a custom UV matrix.');
      return null;
    }
    if (!textures.has(tex)) textures.set(tex, new Map());
    const variants = textures.get(tex);
    if (!variants.has(channel)) {
      if (liveUploadFn) {
        const liveId = liveUploadFn(tex, channel);
        if (liveId === null || liveId === undefined) {
          variants.set(channel, null);
          return null;
        }
        const ref = uvTransform(tex, liveId, warn);
        variants.set(channel, ref);
        if (onAllocTex) onAllocTex(tex, liveId);
        return ref;
      }
      let image;
      try {
        image = pixels(tex);
      } catch (error) {
        warn('Skipped texture. ' + error.message);
        variants.set(channel, null);
        return null;
      }
      if (image.ktx2) {
        const entry = textureEntry(image.width, image.height, tex, channel === 'linear_raw');
        entry.ktx2_bytes = image.ktx2.length;
        const texture = pushImage(entry, image.ktx2);
        variants.set(channel, uvTransform(tex, texture, warn));
        if (onAllocTex) onAllocTex(tex, texture);
      } else {
        const { width, height, rgba } = image;
        // The metallic/roughness slot multiplies both factors. Leave the absent
        // channel at one when only one of the source maps was supplied.
        if (channel === 'roughness' || channel === 'metallic') {
          for (let i = channel === 'roughness' ? 2 : 1; i < rgba.length; i += 4) rgba[i] = 255;
        }
        const isLinRaw = channel === 'linear_raw' && !image.isHdrRgbm;
        const entry = textureEntry(width, height, tex, isLinRaw);
        if (image.isHdrRgbm) entry.is_hdr_rgbm = true;
        const texture = pushImage(entry, rgba);
        if (liveTextures && (channel === 'rgba' || channel === 'linear_raw') && (isLiveDomTexture(tex) || isLiveDataTexture(tex))) {
          liveTextures.push({
            tex,
            texId: texture,
            lastVersion: tex.version ?? 0,
            isData: isLiveDataTexture(tex),
            linearRaw: false,
          });
        }
        variants.set(channel, uvTransform(tex, texture, warn));
        if (onAllocTex) onAllocTex(tex, texture);
      }
    }
    return variants.get(channel);
  }

  function packRoughMetal(roughTex, metalTex) {
    if (!packedMr.has(roughTex)) packedMr.set(roughTex, new Map());
    const sub = packedMr.get(roughTex);
    if (sub.has(metalTex)) return sub.get(metalTex);
    let rImg, mImg;
    try {
      rImg = pixels(roughTex);
      mImg = pixels(metalTex);
      if (rImg.ktx2 || mImg.ktx2) throw Error('Separate compressed roughness/metalness packing requires a combined metallicRoughnessMap.');
    } catch (error) {
      warn('Skipped texture. ' + error.message);
      sub.set(metalTex, null);
      return null;
    }
    const width = Math.max(rImg.width, mImg.width);
    const height = Math.max(rImg.height, mImg.height);
    const rgba = new Uint8Array(width * height * 4);
    for (let y = 0; y < height; y++) {
      const ry = Math.min(rImg.height - 1, Math.floor((y * rImg.height) / height));
      const my = Math.min(mImg.height - 1, Math.floor((y * mImg.height) / height));
      for (let x = 0; x < width; x++) {
        const rx = Math.min(rImg.width - 1, Math.floor((x * rImg.width) / width));
        const mx = Math.min(mImg.width - 1, Math.floor((x * mImg.width) / width));
        const o = (y * width + x) * 4;
        rgba[o] = 255;
        rgba[o + 1] = rImg.rgba[(ry * rImg.width + rx) * 4 + 1];
        rgba[o + 2] = mImg.rgba[(my * mImg.width + mx) * 4 + 2];
        rgba[o + 3] = 255;
      }
    }
    const texture = pushImage(textureEntry(width, height, roughTex), rgba);
    const ref = uvTransform(roughTex, texture, warn);
    sub.set(metalTex, ref);
    return ref;
  }

  function packBaseAlpha(baseTex, alphaTex) {
    if (!alphaTex) return reference(baseTex);
    const key = baseTex || null;
    if (!packedAlpha.has(key)) packedAlpha.set(key, new Map());
    const sub = packedAlpha.get(key);
    if (sub.has(alphaTex)) return sub.get(alphaTex);
    let baseImg = null, alphaImg;
    try {
      if (baseTex) baseImg = pixels(baseTex);
      alphaImg = pixels(alphaTex);
      if (baseImg?.ktx2 || alphaImg.ktx2) throw Error('Separate compressed alphaMap packing requires alpha embedded in baseColor.');
    } catch (error) {
      warn('Skipped texture. ' + error.message);
      sub.set(alphaTex, null);
      return null;
    }
    const width = baseImg ? baseImg.width : alphaImg.width;
    const height = baseImg ? baseImg.height : alphaImg.height;
    const rgba = new Uint8Array(width * height * 4);
    for (let y = 0; y < height; y++) {
      const ay = Math.min(alphaImg.height - 1, Math.floor((y * alphaImg.height) / height));
      for (let x = 0; x < width; x++) {
        const ax = Math.min(alphaImg.width - 1, Math.floor((x * alphaImg.width) / width));
        const o = (y * width + x) * 4;
        const aVal = alphaImg.rgba[(ay * alphaImg.width + ax) * 4 + 1];
        if (baseImg) {
          rgba[o] = baseImg.rgba[o];
          rgba[o + 1] = baseImg.rgba[o + 1];
          rgba[o + 2] = baseImg.rgba[o + 2];
          rgba[o + 3] = Math.round((baseImg.rgba[o + 3] * aVal) / 255);
        } else {
          rgba[o] = 255;
          rgba[o + 1] = 255;
          rgba[o + 2] = 255;
          rgba[o + 3] = aVal;
        }
      }
    }
    const primary = baseTex || alphaTex;
    const texture = pushImage(textureEntry(width, height, primary), rgba);
    const ref = uvTransform(primary, texture, warn);
    sub.set(alphaTex, ref);
    return ref;
  }

  function packBumpToNormal(bumpTex, bumpScale = 1) {
    if (!bumpTex) return null;
    const scale = Number.isFinite(bumpScale) ? bumpScale : 1;
    if (!bumpNormals.has(bumpTex)) bumpNormals.set(bumpTex, new Map());
    const sub = bumpNormals.get(bumpTex);
    const key = Math.round(scale * 1000);
    if (sub.has(key)) return sub.get(key);
    let img;
    try {
      img = pixels(bumpTex);
      if (img.ktx2) throw Error('Compressed bumpMap synthesis requires uncompressed height data.');
    } catch (error) {
      warn('Skipped texture. ' + error.message);
      sub.set(key, null);
      return null;
    }
    const { width: w, height: h, rgba: src } = img;
    const out = new Uint8Array(w * h * 4);
    const sampleH = (x, y) => {
      const cx = ((x % w) + w) % w;
      const cy = ((y % h) + h) % h;
      const o = (cy * w + cx) * 4;
      return (0.299 * src[o] + 0.587 * src[o + 1] + 0.114 * src[o + 2]) / 255.0;
    };
    const k = scale * 2.0;
    for (let y = 0; y < h; y++) {
      for (let x = 0; x < w; x++) {
        const tl = sampleH(x - 1, y - 1), tc = sampleH(x, y - 1), tr = sampleH(x + 1, y - 1);
        const ml = sampleH(x - 1, y),                             mr = sampleH(x + 1, y);
        const bl = sampleH(x - 1, y + 1), bc = sampleH(x, y + 1), br = sampleH(x + 1, y + 1);
        const dx = ((tr + 2 * mr + br) - (tl + 2 * ml + bl)) * k;
        const dy = ((bl + 2 * bc + br) - (tl + 2 * tc + tr)) * k;
        const inv = 1.0 / Math.hypot(-dx, -dy, 1.0);
        const o = (y * w + x) * 4;
        out[o] = Math.round(((-dx * inv) * 0.5 + 0.5) * 255);
        out[o + 1] = Math.round(((-dy * inv) * 0.5 + 0.5) * 255);
        out[o + 2] = Math.round((inv * 0.5 + 0.5) * 255);
        out[o + 3] = 255;
      }
    }
    const texture = pushImage(textureEntry(w, h, bumpTex), out);
    const ref = uvTransform(bumpTex, texture, warn);
    sub.set(key, ref);
    return ref;
  }

  function equirectTexture(tex) {
    if (!tex) return null;
    if (equirects.has(tex)) return equirects.get(tex);
    const snap = tex.userData?._komyoPmremEquirectSnapshot || null;
    if (snap && snap.rgba) {
      const entry = { width: snap.width, height: snap.height, wrap_u: 'repeat', wrap_v: 'clamp_to_edge', filter: 'linear' };
      if (snap.isHdrRgbm) entry.is_hdr_rgbm = true;
      const texture = pushImage(entry, snap.rgba);
      equirects.set(tex, texture);
      return texture;
    }
    const pmremSrc = tex.userData?._komyoPmremSource?.kind === 'equirect'
      ? tex.userData._komyoPmremSource.texture
      : tex;
    let image;
    try {
      image = pmremSrc.isCubeTexture ? cubeTextureToEquirect(pmremSrc) : pixels(pmremSrc);
      if (image.ktx2) throw Error('Equirectangular HDR environments require uncompressed image data.');
    }
    catch (error) {
      warn('Skipped texture. ' + error.message);
      equirects.set(tex, null);
      return null;
    }
    const entry = { width: image.width, height: image.height, wrap_u: 'repeat', wrap_v: 'clamp_to_edge', filter: 'linear' };
    if (image.isHdrRgbm) entry.is_hdr_rgbm = true;
    const texture = pushImage(entry, image.rgba);
    equirects.set(tex, texture);
    return texture;
  }

  return {
    reference,
    lookup(tex, channel = 'rgba') {
      const ref = textures.get(tex)?.get(channel);
      return ref && Number.isInteger(ref.texture) ? ref.texture : null;
    },
    enableLiveUpload(fn) {
      liveUploadFn = fn;
    },
    onAllocate(fn) {
      onAllocTex = fn;
    },
    release(tex) {
      const ids = [];
      const variants = textures.get(tex);
      if (variants) {
        for (const ref of variants.values()) {
          if (ref && Number.isInteger(ref.texture)) ids.push(ref.texture);
        }
        textures.delete(tex);
      }
      if (equirects.has(tex)) {
        ids.push(equirects.get(tex));
        equirects.delete(tex);
      }
      packedMr.delete(tex);
      packedAlpha.delete(tex);
      bumpNormals.delete(tex);
      return ids;
    },
    packRoughMetal,
    packBaseAlpha,
    packBumpToNormal,
    equirectTexture,
    pack() {
      const result = new Uint8Array(size);
      let offset = 0;
      for (const chunk of chunks) {
        result.set(chunk, offset);
        offset += chunk.byteLength;
      }
      return result;
    },
  };
}

function clamp(v, lo, hi) {
  return Number.isFinite(v) ? Math.max(lo, Math.min(hi, v)) : lo;
}

function clampI32(v) {
  if (!Number.isFinite(v)) return 0;
  const t = Math.trunc(v);
  if (t > 2147483647) return 2147483647;
  if (t < -2147483648) return -2147483648;
  return t;
}

function finiteOr(v, fallback) {
  return typeof v === 'number' && Number.isFinite(v) ? v : fallback;
}

function readRgb(val, fallback) {
  if (!val) return fallback;
  if (Array.isArray(val) || ArrayBuffer.isView(val)) {
    if (val.length >= 3) {
      return [
        Math.max(0, finiteOr(val[0], fallback[0])),
        Math.max(0, finiteOr(val[1], fallback[1])),
        Math.max(0, finiteOr(val[2], fallback[2])),
      ];
    }
    return fallback;
  }
  if (typeof val === 'object' && ('r' in val || 'g' in val || 'b' in val)) {
    return [
      Math.max(0, finiteOr(val.r, fallback[0])),
      Math.max(0, finiteOr(val.g, fallback[1])),
      Math.max(0, finiteOr(val.b, fallback[2])),
    ];
  }
  return fallback;
}

function threeCullMode(side) {
  if (side === 1) return 'front';
  if (side === 2) return 'none';
  return 'back';
}

function threeBlendFactor(code, fallback) {
  switch (code) {
    case 200: case 0: return 'zero';
    case 201: case 1: return 'one';
    case 202: case 0x0300: return 'src_color';
    case 203: case 0x0301: return 'one_minus_src_color';
    case 204: case 0x0302: return 'src_alpha';
    case 205: case 0x0303: return 'one_minus_src_alpha';
    case 206: case 0x0304: return 'dst_alpha';
    case 207: case 0x0305: return 'one_minus_dst_alpha';
    case 208: case 0x0306: return 'dst_color';
    case 209: case 0x0307: return 'one_minus_dst_color';
    case 210: case 0x0308: return 'src_alpha';
    default: return fallback;
  }
}

function threeBlendOp(code, fallback) {
  switch (code) {
    case 100: case 0x8006: return 'add';
    case 101: case 0x800a: return 'subtract';
    case 102: case 0x800b: return 'reverse_subtract';
    case 103: case 0x8007: return 'min';
    case 104: case 0x8008: return 'max';
    default: return fallback;
  }
}

function threeBlendMode(source) {
  const blending = source.blending;
  if (blending === 0) return 'opaque';
  if (blending === 2) return 'additive';
  if (blending === 3) {
    return {
      custom: {
        src_rgb: 'zero',
        dst_rgb: 'one_minus_src_color',
        op_rgb: 'add',
        src_alpha: 'zero',
        dst_alpha: 'one',
        op_alpha: 'add',
      },
    };
  }
  if (blending === 4) return 'multiply';
  if (blending === 5) {
    const srcRgb = threeBlendFactor(source.blendSrc, 'src_alpha');
    const dstRgb = threeBlendFactor(source.blendDst, 'one_minus_src_alpha');
    const opRgb = threeBlendOp(source.blendEquation, 'add');
    const srcAlpha = source.blendSrcAlpha != null
      ? threeBlendFactor(source.blendSrcAlpha, srcRgb)
      : srcRgb;
    const dstAlpha = source.blendDstAlpha != null
      ? threeBlendFactor(source.blendDstAlpha, dstRgb)
      : dstRgb;
    const opAlpha = source.blendEquationAlpha != null
      ? threeBlendOp(source.blendEquationAlpha, opRgb)
      : opRgb;
    return {
      custom: {
        src_rgb: srcRgb,
        dst_rgb: dstRgb,
        op_rgb: opRgb,
        src_alpha: srcAlpha,
        dst_alpha: dstAlpha,
        op_alpha: opAlpha,
      },
    };
  }
  if (!source.transparent) return 'opaque';
  return source.premultipliedAlpha ? 'premultiplied_alpha' : 'alpha';
}

function threeDepthFunc(code) {
  switch (code) {
    case 0: case 0x0200: return 'never';
    case 1: case 0x0207: return 'always';
    case 2: case 0x0201: return 'less';
    case 3: case 0x0203: return 'less_equal';
    case 4: case 0x0202: return 'equal';
    case 5: case 0x0206: return 'greater_equal';
    case 6: case 0x0204: return 'greater';
    case 7: case 0x0205: return 'not_equal';
    default: return 'less_equal';
  }
}

function threeStencilFunc(v) {
  switch (v) {
    case 512: return 'never';
    case 513: return 'less';
    case 514: return 'equal';
    case 515: return 'less_equal';
    case 516: return 'greater';
    case 517: return 'not_equal';
    case 518: return 'greater_equal';
    default: return 'always';
  }
}

function threeStencilOp(v) {
  switch (v) {
    case 0: return 'zero';
    case 7681: return 'replace';
    case 7682: return 'increment';
    case 7683: return 'decrement';
    case 5386: return 'invert';
    case 34055: return 'increment_wrap';
    case 34056: return 'decrement_wrap';
    default: return 'keep';
  }
}

function extractMToon(source) {
  const ud = source?.userData;
  const vrm = ud?.vrmMaterialProperties || null;
  const ext = ud?.gltfExtensions?.VRMC_materials_mtoon || null;
  const direct = Boolean(
    source?.isMToonMaterial ||
    source?.shadeColorFactor !== undefined ||
    source?.shadingShiftFactor !== undefined ||
    source?.shadingToonyFactor !== undefined ||
    source?.parametricRimColorFactor !== undefined ||
    source?.parametricRimFresnelPowerFactor !== undefined ||
    source?.parametricRimLiftFactor !== undefined ||
    source?.outlineWidthFactor !== undefined,
  );
  if (!vrm && !ext && !direct) return null;
  const vp = vrm?.vectorProperties;
  const fp = vrm?.floatProperties;
  const pick = (...vals) => {
    for (const v of vals) {
      if (v !== undefined && v !== null) return v;
    }
    return undefined;
  };
  const shadeColor = readRgb(
    pick(source.shadeColorFactor, vrm?.shadeColorFactor, ext?.shadeColorFactor, vp?._ShadeColor),
    [0.55, 0.50, 0.62],
  );
  const shadingShift = clamp(
    finiteOr(pick(source.shadingShiftFactor, vrm?.shadingShiftFactor, ext?.shadingShiftFactor, fp?._ShadeShift), 0),
    -1, 1,
  );
  const shadingToony = clamp(
    finiteOr(pick(source.shadingToonyFactor, vrm?.shadingToonyFactor, ext?.shadingToonyFactor, fp?._ShadeToony), 0.9),
    0, 1,
  );
  const rimColor = readRgb(
    pick(source.parametricRimColorFactor, vrm?.parametricRimColorFactor, ext?.parametricRimColorFactor, vp?._RimColor),
    [0, 0, 0],
  );
  const rimFresnelPower = Math.max(
    0,
    finiteOr(
      pick(source.parametricRimFresnelPowerFactor, vrm?.parametricRimFresnelPowerFactor, ext?.parametricRimFresnelPowerFactor, fp?._RimFresnelPower),
      5,
    ),
  );
  const rimLift = finiteOr(
    pick(source.parametricRimLiftFactor, vrm?.parametricRimLiftFactor, ext?.parametricRimLiftFactor, fp?._RimLift),
    0,
  );
  const matcapFactor = readRgb(
    pick(source.matcapFactor, vrm?.matcapFactor, vrm?.matcapColorFactor, ext?.matcapFactor),
    [1, 1, 1],
  );
  const outlineWidth = Math.max(
    0,
    finiteOr(pick(source.outlineWidthFactor, vrm?.outlineWidthFactor, ext?.outlineWidthFactor, fp?._OutlineWidth), 0),
  );
  const outlineColor = readRgb(
    pick(source.outlineColorFactor, source.outlineColor, vrm?.outlineColorFactor, vrm?.outlineColor, ext?.outlineColorFactor, vp?._OutlineColor),
    [0, 0, 0],
  );
  return {
    shade_color: shadeColor,
    shading_shift: shadingShift,
    shading_toony: shadingToony,
    rim_color: rimColor,
    rim_fresnel_power: rimFresnelPower,
    rim_lift: rimLift,
    matcap_factor: matcapFactor,
    outline_width: outlineWidth,
    outline_color: outlineColor,
  };
}

const F32_TMP = new Float32Array(1);
const U32_TMP = new Uint32Array(F32_TMP.buffer);

function float32ToFloat16(val) {
  if (!Number.isFinite(val)) return 0;
  F32_TMP[0] = val;
  const x = U32_TMP[0];
  const sign = (x >>> 16) & 0x8000;
  const exp = ((x >>> 23) & 0xff) - 127 + 15;
  const frac = x & 0x007fffff;
  if (exp <= 0) {
    if (exp < -10) return sign;
    const sub = (frac | 0x00800000) >>> (1 - exp);
    return sign | ((sub + 0x00001000) >>> 13);
  }
  if (exp >= 31) return sign | 0x7bff;
  const body = Math.min(0x7bff, (exp << 10) + ((frac + 0x00001000) >>> 13));
  return sign | body;
}

function packTexture3D(tex) {
  const img = tex?.image;
  const width = img?.width, height = img?.height, depth = img?.depth;
  const raw = img?.data;
  if (![width, height, depth].every(n => Number.isInteger(n) && n >= 1 && n <= 256) || !raw) {
    throw Error('3D texture unavailable or dimensions outside 1..256.');
  }
  const wrapU = threeWrap(tex.wrapS ?? 1001);
  const wrapV = threeWrap(tex.wrapT ?? 1001);
  const wrapW = threeWrap(tex.wrapR ?? 1001);
  const filter = threeFilter(tex.minFilter, tex.magFilter);
  const sampler = (wrapU !== 'clamp_to_edge' || wrapV !== 'clamp_to_edge' ||
      wrapW !== 'clamp_to_edge' || filter !== 'linear')
    ? { wrap_u: wrapU, wrap_v: wrapV, wrap_w: wrapW, filter }
    : null;
  const texels = width * height * depth;
  if ((raw instanceof Uint8Array || raw instanceof Uint8ClampedArray) && raw.length === texels * 4) {
    const copy = new Uint8Array(raw.length);
    copy.set(raw);
    return { width, height, depth, format: 'rgba8_unorm', data: copy, sampler };
  }
  if (raw instanceof Uint16Array && raw.length === texels * 4) {
    const copy = new Uint8Array(raw.byteLength);
    copy.set(new Uint8Array(raw.buffer, raw.byteOffset, raw.byteLength));
    return { width, height, depth, format: 'rgba16_float', data: copy, sampler };
  }
  if (raw instanceof Float32Array && raw.length === texels * 2) {
    const copy = new Uint8Array(raw.byteLength);
    copy.set(new Uint8Array(raw.buffer, raw.byteOffset, raw.byteLength));
    return { width, height, depth, format: 'rg32_float', data: copy, sampler };
  }
  if (raw instanceof Float32Array && raw.length === texels * 4) {
    const half = new Uint16Array(raw.length);
    for (let i = 0; i < raw.length; i++) half[i] = float32ToFloat16(raw[i]);
    return {
      width,
      height,
      depth,
      format: 'rgba16_float',
      data: new Uint8Array(half.buffer),
      sampler,
    };
  }
  throw Error('Unsupported 3D texture format or byte length.');
}

const STANDARD_VERTEX_ATTRS = new Set([
  'position', 'normal', 'uv', 'color', 'skinIndex', 'skinWeight', 'tangent',
]);

function isInstancedAttr(a) {
  if (!a) return false;
  if (a.isInstancedBufferAttribute) return true;
  if (a.isInterleavedBufferAttribute && a.data?.isInstancedInterleavedBuffer) return true;
  return false;
}

function attrDivisor(a) {
  if (!isInstancedAttr(a)) return 0;
  const mpa = a.isInterleavedBufferAttribute ? a.data?.meshPerAttribute : a.meshPerAttribute;
  return Math.max(1, Math.min(65535, Math.floor(mpa || 1)));
}

function attrVersion(a) {
  if (!a) return 0;
  return a.isInterleavedBufferAttribute ? (a.data?.version ?? a.version ?? 0) : (a.version ?? 0);
}

function attrCount(a) {
  if (!a) return 0;
  const c = a.isInterleavedBufferAttribute ? (a.data?.count ?? a.count) : a.count;
  return Number.isInteger(c) && c > 0 ? c : 0;
}

function canReadAttr(a) {
  if (!a || !attrCount(a)) return false;
  if (typeof a.getX === 'function') return true;
  if (a.isInterleavedBufferAttribute && a.data?.array) return true;
  return Boolean(a.array);
}

function readAttrComp(a, idx, comp) {
  if (comp === 0 && typeof a.getX === 'function') return a.getX(idx);
  if (comp === 1 && typeof a.getY === 'function') return a.getY(idx);
  if (comp === 2 && typeof a.getZ === 'function') return a.getZ(idx);
  if (comp === 3 && typeof a.getW === 'function') return a.getW(idx);
  if (a.isInterleavedBufferAttribute && a.data?.array) {
    const stride = a.data.stride || (a.itemSize || 1);
    return a.data.array[idx * stride + (a.offset || 0) + comp] ?? 0;
  }
  if (a.array) {
    return a.array[idx * (a.itemSize || 1) + comp] ?? 0;
  }
  return 0;
}

function isInstancedGeometryMesh(mesh) {
  return Boolean(mesh?.isMesh && !mesh.isInstancedMesh && mesh.geometry?.isInstancedBufferGeometry);
}

function resolveInstancedGeometryPool(geom, canGrow) {
  let maxAttrCap = 0;
  let minAttrCap = Infinity;
  const attrs = geom?.attributes;
  if (attrs) {
    for (const name of Object.keys(attrs)) {
      const a = attrs[name];
      if (!isInstancedAttr(a)) continue;
      const c = attrCount(a);
      if (c <= 0) continue;
      const cov = c * attrDivisor(a);
      if (cov > maxAttrCap) maxAttrCap = cov;
      if (cov < minAttrCap) minAttrCap = cov;
    }
  }
  const raw = geom?.instanceCount;
  const count = Number.isFinite(raw)
    ? Math.max(0, Math.floor(raw))
    : (Number.isFinite(minAttrCap) ? minAttrCap : 1);
  const baseCap = maxAttrCap > 0 ? maxAttrCap : (canGrow ? 16 : Math.max(count, 1));
  const cap = Math.min(250_000, Math.max(1, count, baseCap));
  return { count: Math.min(count, cap), cap };
}

function resolveInstancedGeometryCount(geom, fallbackCap) {
  const raw = geom?.instanceCount;
  if (Number.isFinite(raw)) return Math.max(0, Math.floor(raw));
  const attrs = geom?.attributes;
  let minAttrCap = Infinity;
  if (attrs) {
    for (const name of Object.keys(attrs)) {
      const a = attrs[name];
      if (!isInstancedAttr(a)) continue;
      const c = attrCount(a);
      if (c > 0) minAttrCap = Math.min(minAttrCap, c * attrDivisor(a));
    }
  }
  return Number.isFinite(minAttrCap) ? minAttrCap : fallbackCap;
}

function fillPackedSlotData(entry) {
  const members = entry.members;
  const count = entry.count;
  const isInst = entry.isInstanced;
  const src = entry.source;
  if (!entry.data || entry.data.length !== count * 4) {
    entry.data = new Float32Array(count * 4);
  }
  const data = entry.data;
  data.fill(0);
  for (let m = 0; m < members.length; m++) {
    const mem = members[m];
    const a = mem.attr;
    const comp = mem.comp;
    const dstCh = mem.dstCh;
    const aCnt = attrCount(a);
    for (let i = 0; i < count; i++) {
      const j = isInst ? i : (src ? src[i] : i);
      if (j < aCnt) {
        const v = readAttrComp(a, j, comp);
        data[i * 4 + dstCh] = Number.isFinite(v) ? v : 0;
      }
    }
  }
}

let nextInstAttrTexId = 1;

function packInstAttrTexData(spec) {
  const cols = spec.cols;
  const gpr = spec.groupsPerRow;
  const texW = spec.texW;
  const height = spec.instanceCap;
  const data = spec.data;
  const members = spec.members;
  for (let mi = 0; mi < members.length; mi++) {
    const m = members[mi];
    const a = m.attr;
    const col = m.col;
    const itemSize = m.itemSize;
    const aCount = attrCount(a);
    const rows = Math.min(height, aCount);
    for (let row = 0; row < rows; row++) {
      const tx = gpr === 1 ? col : (row % gpr) * cols + col;
      const ty = gpr === 1 ? row : Math.floor(row / gpr);
      const o = (ty * texW + tx) * 4;
      const x = readAttrComp(a, row, 0);
      const y = itemSize >= 2 ? readAttrComp(a, row, 1) : 0;
      const z = itemSize >= 3 ? readAttrComp(a, row, 2) : 0;
      const w = m.isInstanceColor ? 1 : (itemSize >= 4 ? readAttrComp(a, row, 3) : 0);
      data[o] = Number.isFinite(x) ? x : 0;
      data[o + 1] = Number.isFinite(y) ? y : 0;
      data[o + 2] = Number.isFinite(z) ? z : 0;
      data[o + 3] = Number.isFinite(w) ? w : 0;
    }
    for (let row = rows; row < height; row++) {
      const tx = gpr === 1 ? col : (row % gpr) * cols + col;
      const ty = gpr === 1 ? row : Math.floor(row / gpr);
      const o = (ty * texW + tx) * 4;
      data[o] = 0;
      data[o + 1] = 0;
      data[o + 2] = 0;
      data[o + 3] = m.isInstanceColor ? 1 : 0;
    }
  }
}

function packCustomCandidatesIntoVbos(candidates, sourceIndices, geomId, outEntries, exprMap) {
  const CH = 'xyzw';
  const bins = [];
  let overflow = false;
  const order = candidates.slice().sort((a, b) => b.itemSize - a.itemSize);
  for (let ci = 0; ci < order.length; ci++) {
    const c = order[ci];
    const placements = [];
    let fit = true;
    let wholeBin = -1;
    for (let bi = 0; bi < bins.length; bi++) {
      const b = bins[bi];
      if (b.isInstanced === c.isInstanced && b.divisor === c.divisor && b.count === c.count && b.used + c.itemSize <= 4) {
        wholeBin = bi;
        break;
      }
    }
    if (wholeBin < 0 && bins.length < 4) {
      wholeBin = bins.length;
      bins.push({ isInstanced: c.isInstanced, divisor: c.divisor, count: c.count, used: 0, members: [], names: [] });
    }
    if (wholeBin >= 0) {
      const b = bins[wholeBin];
      const startCh = b.used;
      for (let comp = 0; comp < c.itemSize; comp++) {
        const dstCh = startCh + comp;
        b.members.push({ attr: c.attr, comp, dstCh, lastVer: attrVersion(c.attr) });
        placements.push({ slot: wholeBin, ch: dstCh });
      }
      b.used += c.itemSize;
      b.names.push(c.name);
    } else {
      const avail = [];
      for (let bi = 0; bi < bins.length; bi++) {
        const b = bins[bi];
        if (b.isInstanced === c.isInstanced && b.divisor === c.divisor && b.count === c.count) {
          for (let ch = b.used; ch < 4; ch++) avail.push({ bi, ch });
        }
      }
      if (avail.length < c.itemSize) {
        fit = false;
        overflow = true;
      } else {
        for (let comp = 0; comp < c.itemSize; comp++) {
          const pick = avail[comp];
          const b = bins[pick.bi];
          b.members.push({ attr: c.attr, comp, dstCh: pick.ch, lastVer: attrVersion(c.attr) });
          b.used = Math.max(b.used, pick.ch + 1);
          if (!b.names.includes(c.name)) b.names.push(c.name);
          placements.push({ slot: pick.bi, ch: pick.ch });
        }
      }
    }
    if (fit) {
      const sameSlot = placements.every(p => p.slot === placements[0].slot);
      let expr;
      if (sameSlot) {
        const swz = placements.map(p => CH[p.ch]).join('');
        expr = swz === 'xyzw' ? `a_custom${placements[0].slot}` : `a_custom${placements[0].slot}.${swz}`;
      } else {
        const ctor = c.itemSize === 2 ? 'vec2' : (c.itemSize === 3 ? 'vec3' : 'vec4');
        expr = `${ctor}(${placements.map(p => `a_custom${p.slot}.${CH[p.ch]}`).join(', ')})`;
      }
      exprMap.set(c.name, { expr, itemSize: c.itemSize });
    }
  }
  const names = [];
  for (let bi = 0; bi < bins.length; bi++) {
    const b = bins[bi];
    const slotName = b.names[0] || `packed_${bi}`;
    names.push(slotName);
    const entry = {
      geomId,
      slot: bi,
      name: b.divisor > 0 ? `${slotName}@${b.divisor}` : slotName,
      data: new Float32Array(b.count * 4),
      divisor: b.divisor,
      attr: null,
      members: b.members,
      count: b.count,
      isInstanced: b.isInstanced,
      source: b.isInstanced ? null : sourceIndices,
      removed: false,
    };
    fillPackedSlotData(entry);
    outEntries.push(entry);
  }
  return { names, overflow };
}

function extractCustomAttrs(geom, sourceIndices, geomId, outEntries, warn, extraInstColor = null, instCap = 0) {
  const attrs = geom?.attributes;
  if (!attrs) return [];
  const vCount = sourceIndices.length;
  const candidates = [];
  for (const name of Object.keys(attrs)) {
    if (STANDARD_VERTEX_ATTRS.has(name)) continue;
    if (!name || name.length > 64) continue;
    const a = attrs[name];
    if (!canReadAttr(a)) continue;
    const isInstanced = isInstancedAttr(a);
    const divisor = attrDivisor(a);
    const itemSize = Math.min(4, Math.max(1, Math.floor(a.itemSize || 1)));
    const count = isInstanced ? attrCount(a) : vCount;
    if (count <= 0) continue;
    candidates.push({ name, attr: a, isInstanced, divisor, itemSize, count });
  }
  if (candidates.length === 0) return [];

  const needExtraIc = Boolean(extraInstColor && canReadAttr(extraInstColor));
  if (candidates.length <= 4 && (!needExtraIc || candidates.length <= 3)) {
    const names = [];
    for (let idx = 0; idx < candidates.length; idx++) {
      const c = candidates[idx];
      const slot = idx;
      names.push(c.name);
      const data = new Float32Array(c.count * 4);
      for (let i = 0; i < c.count; i++) {
        const j = c.isInstanced ? i : sourceIndices[i];
        const o = i * 4;
        const x = readAttrComp(c.attr, j, 0);
        const y = c.itemSize >= 2 ? readAttrComp(c.attr, j, 1) : 0;
        const z = c.itemSize >= 3 ? readAttrComp(c.attr, j, 2) : 0;
        const w = c.itemSize >= 4 ? readAttrComp(c.attr, j, 3) : 0;
        data[o] = Number.isFinite(x) ? x : 0;
        data[o + 1] = Number.isFinite(y) ? y : 0;
        data[o + 2] = Number.isFinite(z) ? z : 0;
        data[o + 3] = Number.isFinite(w) ? w : 0;
      }
      outEntries.push({
        geomId,
        slot,
        name: c.divisor > 0 ? `${c.name}@${c.divisor}` : c.name,
        data,
        divisor: c.divisor,
        attr: c.attr,
        lastVer: attrVersion(c.attr),
        isInstanced: c.isInstanced,
        source: c.isInstanced ? null : sourceIndices,
        removed: false,
      });
    }
    return names;
  }

  // Try packing all candidates into 4 vec4 VBO slots first (e.g. SparkBatch 5 attrs = 14 floats).
  const probeEntries = [];
  const probeExprMap = new Map();
  const vboProbe = packCustomCandidatesIntoVbos(candidates, sourceIndices, geomId, probeEntries, probeExprMap);
  if (!vboProbe.overflow && (!needExtraIc || vboProbe.names.length < 4)) {
    for (let i = 0; i < probeEntries.length; i++) outEntries.push(probeEntries[i]);
    vboProbe.names.exprMap = probeExprMap;
    return vboProbe.names;
  }

  // Overflow beyond 4 vec4 VBO slots: offload divisor===1 per-instance attributes (and optional
  // mesh.instanceColor) into a shared RGBA32F DataTexture sampled by gl_InstanceID, leaving
  // all 4 VBO slots for per-vertex / non-unit-divisor attributes.
  const texCands = [];
  const vboCands = [];
  for (let i = 0; i < candidates.length; i++) {
    const c = candidates[i];
    if (c.isInstanced && c.divisor === 1) texCands.push(c);
    else vboCands.push(c);
  }
  if (texCands.length > 0 || needExtraIc) {
    if (needExtraIc) {
      texCands.push({
        name: '__instanceColor__',
        attr: extraInstColor,
        isInstanced: true,
        divisor: 1,
        itemSize: 3,
        count: Math.max(instCap || 0, attrCount(extraInstColor)),
        isInstanceColor: true,
      });
    }
    const exprMap = new Map();
    let vboNames = [];
    let vboOverflow = false;
    if (vboCands.length > 0 && vboCands.length <= 4) {
      for (let idx = 0; idx < vboCands.length; idx++) {
        const c = vboCands[idx];
        vboNames.push(c.name);
        const data = new Float32Array(c.count * 4);
        for (let i = 0; i < c.count; i++) {
          const j = c.isInstanced ? i : sourceIndices[i];
          const o = i * 4;
          const x = readAttrComp(c.attr, j, 0);
          const y = c.itemSize >= 2 ? readAttrComp(c.attr, j, 1) : 0;
          const z = c.itemSize >= 3 ? readAttrComp(c.attr, j, 2) : 0;
          const w = c.itemSize >= 4 ? readAttrComp(c.attr, j, 3) : 0;
          data[o] = Number.isFinite(x) ? x : 0;
          data[o + 1] = Number.isFinite(y) ? y : 0;
          data[o + 2] = Number.isFinite(z) ? z : 0;
          data[o + 3] = Number.isFinite(w) ? w : 0;
        }
        outEntries.push({
          geomId,
          slot: idx,
          name: c.divisor > 0 ? `${c.name}@${c.divisor}` : c.name,
          data,
          divisor: c.divisor,
          attr: c.attr,
          lastVer: attrVersion(c.attr),
          isInstanced: c.isInstanced,
          source: c.isInstanced ? null : sourceIndices,
          removed: false,
        });
      }
    } else if (vboCands.length > 4) {
      const packed = packCustomCandidatesIntoVbos(vboCands, sourceIndices, geomId, outEntries, exprMap);
      vboNames = packed.names;
      vboOverflow = packed.overflow;
    }
    const cols = texCands.length;
    let maxRows = Math.max(1, instCap || 0);
    for (let i = 0; i < texCands.length; i++) maxRows = Math.max(maxRows, texCands[i].count);
    const groupsPerRow = maxRows <= 4096 ? 1 : Math.max(1, Math.floor(4096 / Math.max(1, cols)));
    const texW = groupsPerRow * cols;
    const texH = Math.ceil(maxRows / groupsPerRow);
    if (texW <= 4096 && texH <= 4096) {
      const members = [];
      let instanceColorExpr = null;
      for (let col = 0; col < texCands.length; col++) {
        const c = texCands[col];
        members.push({
          name: c.name,
          col,
          itemSize: c.itemSize,
          attr: c.attr,
          isInstanceColor: Boolean(c.isInstanceColor),
          lastVer: attrVersion(c.attr),
        });
        const coord = groupsPerRow === 1
          ? `ivec2(${col}, gl_InstanceID)`
          : `ivec2((gl_InstanceID % ${groupsPerRow}) * ${cols} + ${col}, gl_InstanceID / ${groupsPerRow})`;
        if (c.isInstanceColor) {
          instanceColorExpr = `texelFetch(u_komyo_inst_attr_tex, ${coord}, 0).rgb`;
        } else {
          const swz = c.itemSize === 1 ? '.x' : (c.itemSize === 2 ? '.xy' : (c.itemSize === 3 ? '.xyz' : ''));
          exprMap.set(c.name, {
            expr: `texelFetch(u_komyo_inst_attr_tex, ${coord}, 0)${swz}`,
            itemSize: c.itemSize,
            usesInstAttrTex: true,
          });
        }
      }
      const spec = {
        id: nextInstAttrTexId++,
        geomId,
        cols,
        groupsPerRow,
        texW,
        texH,
        instanceCap: maxRows,
        data: new Float32Array(texW * texH * 4),
        members,
        instanceColorExpr,
        texId: -1,
        removed: false,
      };
      packInstAttrTexData(spec);
      if (vboOverflow) {
        warn('At most 16 scalar non-instanced custom attribute components across 4 vec4 slots are supported per geometry; extra attributes were ignored.');
      }
      vboNames.exprMap = exprMap;
      vboNames.instAttrTexSpec = spec;
      return vboNames;
    }
  }

  for (let i = 0; i < probeEntries.length; i++) outEntries.push(probeEntries[i]);
  if (vboProbe.overflow) {
    warn('At most 16 scalar custom attribute components across 4 vec4 slots are supported per geometry; extra attributes were ignored.');
  }
  vboProbe.names.exprMap = probeExprMap;
  return vboProbe.names;
}

const IDENT_RE = /^[A-Za-z_][A-Za-z0-9_]*$/;

function parseGlslUniformKinds(glslVs, glslFs) {
  const kinds = new Map();
  const src = `${glslVs}\n${glslFs}`;
  const re = /\buniform\s+(?:(?:highp|mediump|lowp)\s+)?(int|uint|bool|float|vec2|vec3|vec4|ivec2|ivec3|ivec4|uvec2|uvec3|uvec4|mat3|mat4)\s+([^;{}]+);/g;
  let m;
  while ((m = re.exec(src)) !== null) {
    const glslType = m[1];
    const parts = m[2].split(',');
    for (let i = 0; i < parts.length; i++) {
      const dm = /^\s*([A-Za-z_][A-Za-z0-9_]*)\s*(\[)?/.exec(parts[i]);
      if (dm) kinds.set(dm[1], dm[2] ? `${glslType}_array` : glslType);
    }
  }
  return kinds;
}

function packMat3Cols(e) {
  for (let i = 0; i < 9; i++) {
    if (!Number.isFinite(e[i])) return null;
  }
  return [
    [e[0], e[1], e[2]],
    [e[3], e[4], e[5]],
    [e[6], e[7], e[8]],
  ];
}

function packMat4Cols(e) {
  for (let i = 0; i < 16; i++) {
    if (!Number.isFinite(e[i])) return null;
  }
  return [
    [e[0], e[1], e[2], e[3]],
    [e[4], e[5], e[6], e[7]],
    [e[8], e[9], e[10], e[11]],
    [e[12], e[13], e[14], e[15]],
  ];
}

function convertUniformValue(name, entry, glslKinds, warn) {
  if (!entry || entry.value === null || entry.value === undefined) return null;
  const val = entry.value;
  if (val.isTexture || val.isData3DTexture || val.isCubeTexture) return null;
  const declared = glslKinds?.get(name);
  if (typeof val === 'boolean') {
    return { type: 'int', value: val ? 1 : 0 };
  }
  if (typeof val === 'number') {
    if (!Number.isFinite(val)) {
      warn(`Skipped non-finite shader uniform "${name}".`);
      return null;
    }
    if (entry.type === 'i' || declared === 'int' || declared === 'bool') {
      return { type: 'int', value: clampI32(val) };
    }
    return { type: 'float', value: val };
  }
  if (val.isVector2) {
    const arr = [val.x, val.y];
    if (!arr.every(Number.isFinite)) return null;
    return { type: 'vec2', value: arr };
  }
  if (val.isVector3) {
    const arr = [val.x, val.y, val.z];
    if (!arr.every(Number.isFinite)) return null;
    return { type: 'vec3', value: arr };
  }
  if (val.isColor) {
    const arr = [val.r, val.g, val.b];
    if (!arr.every(Number.isFinite)) return null;
    return { type: 'vec3', value: arr };
  }
  if (val.isVector4 || val.isQuaternion) {
    const arr = [val.x, val.y, val.z, val.w];
    if (!arr.every(Number.isFinite)) return null;
    return { type: 'vec4', value: arr };
  }
  if (val.isMatrix3 && val.elements && val.elements.length >= 9) {
    const cols = packMat3Cols(val.elements);
    return cols ? { type: 'mat3', value: cols } : null;
  }
  if (val.isMatrix4 && val.elements && val.elements.length >= 16) {
    const cols = packMat4Cols(val.elements);
    return cols ? { type: 'mat4', value: cols } : null;
  }
  if (Array.isArray(val) || ArrayBuffer.isView(val)) {
    const len = val.length;
    if (!len) return null;
    if (Array.isArray(val) && typeof val[0] === 'object' && val[0] !== null) {
      const first = val[0];
      const limit = Math.min(len, 64);
      if (len > 64) warn(`Shader uniform "${name}" exceeded 64 array entries and was truncated.`);
      if (first.isMatrix4 || declared === 'mat4_array') {
        const out = [];
        for (let i = 0; i < limit; i++) {
          const el = val[i];
          const e = el?.elements || el;
          if (!e || e.length < 16) return null;
          const cols = packMat4Cols(e);
          if (!cols) return null;
          out.push(cols);
        }
        return { type: 'mat4_array', value: out };
      }
      if (first.isVector2 || declared === 'vec2_array' || (Array.isArray(first) && first.length === 2 && !declared)) {
        const out = [];
        for (let i = 0; i < limit; i++) {
          const el = val[i];
          const v = el?.isVector2 ? [el.x, el.y] : (Array.isArray(el) && el.length >= 2 ? [el[0], el[1]] : null);
          if (!v || !v.every(Number.isFinite)) return null;
          out.push(v);
        }
        return { type: 'vec2_array', value: out };
      }
      if (
        declared === 'vec3_array' ||
        ((first.isVector3 || first.isColor || (Array.isArray(first) && first.length === 3)) && declared !== 'vec4_array')
      ) {
        const out = [];
        for (let i = 0; i < limit; i++) {
          const el = val[i];
          let v = null;
          if (el?.isVector3) v = [el.x, el.y, el.z];
          else if (el?.isColor) v = [el.r, el.g, el.b];
          else if (Array.isArray(el) && el.length >= 3) v = [el[0], el[1], el[2]];
          if (!v || !v.every(Number.isFinite)) return null;
          out.push(v);
        }
        return { type: 'vec3_array', value: out };
      }
      const out = [];
      for (let i = 0; i < limit; i++) {
        const el = val[i];
        let v;
        if (el?.isVector4 || el?.isQuaternion) v = [el.x, el.y, el.z, el.w];
        else if (el?.isVector3) v = [el.x, el.y, el.z, 0];
        else if (el?.isColor) v = [el.r, el.g, el.b, 1];
        else if (Array.isArray(el) && el.length >= 4) v = [el[0], el[1], el[2], el[3]];
        else return null;
        if (!v.every(Number.isFinite)) return null;
        out.push(v);
      }
      return { type: 'vec4_array', value: out };
    }
    if (declared === 'mat3' && len >= 9) {
      const cols = packMat3Cols(val);
      return cols ? { type: 'mat3', value: cols } : null;
    }
    if (declared === 'mat4' && len >= 16) {
      const cols = packMat4Cols(val);
      return cols ? { type: 'mat4', value: cols } : null;
    }
    if (declared === 'mat4_array' && len % 16 === 0) {
      const count = Math.min(len / 16, 64);
      const out = [];
      for (let i = 0; i < count; i++) {
        const o = i * 16;
        const cols = packMat4Cols([
          val[o], val[o + 1], val[o + 2], val[o + 3],
          val[o + 4], val[o + 5], val[o + 6], val[o + 7],
          val[o + 8], val[o + 9], val[o + 10], val[o + 11],
          val[o + 12], val[o + 13], val[o + 14], val[o + 15],
        ]);
        if (!cols) return null;
        out.push(cols);
      }
      return { type: 'mat4_array', value: out };
    }
    if (declared === 'vec2_array' && len % 2 === 0) {
      const count = Math.min(len / 2, 64);
      const out = [];
      for (let i = 0; i < count; i++) {
        const o = i * 2;
        const v = [val[o], val[o + 1]];
        if (!v.every(Number.isFinite)) return null;
        out.push(v);
      }
      return { type: 'vec2_array', value: out };
    }
    if (declared === 'vec3_array' && len % 3 === 0) {
      const count = Math.min(len / 3, 64);
      const out = [];
      for (let i = 0; i < count; i++) {
        const o = i * 3;
        const v = [val[o], val[o + 1], val[o + 2]];
        if (!v.every(Number.isFinite)) return null;
        out.push(v);
      }
      return { type: 'vec3_array', value: out };
    }
    if (declared === 'vec4_array' && len % 4 === 0) {
      const vecCount = Math.min(len / 4, 64);
      const out = [];
      for (let i = 0; i < vecCount; i++) {
        const o = i * 4;
        const v = [val[o], val[o + 1], val[o + 2], val[o + 3]];
        if (!v.every(Number.isFinite)) return null;
        out.push(v);
      }
      return { type: 'vec4_array', value: out };
    }
    if (len === 2 && declared === 'vec2' && Number.isFinite(val[0]) && Number.isFinite(val[1])) {
      return { type: 'vec2', value: [val[0], val[1]] };
    }
    if (len === 3 && declared === 'vec3' && Number.isFinite(val[0]) && Number.isFinite(val[1]) && Number.isFinite(val[2])) {
      return { type: 'vec3', value: [val[0], val[1], val[2]] };
    }
    if (len === 4 && declared === 'vec4' && Number.isFinite(val[0]) && Number.isFinite(val[1]) && Number.isFinite(val[2]) && Number.isFinite(val[3])) {
      return { type: 'vec4', value: [val[0], val[1], val[2], val[3]] };
    }
    const limit = Math.min(len, 256);
    if (len > 256) warn(`Shader uniform "${name}" exceeded 256 float entries and was truncated.`);
    const out = new Array(limit);
    for (let i = 0; i < limit; i++) {
      const x = val[i];
      if (!Number.isFinite(x)) return null;
      out[i] = x;
    }
    return { type: 'float_array', value: out };
  }
  return null;
}

function extractShaderUniforms(uniformsObj, glslKinds, warn) {
  const out = {};
  if (!uniformsObj || typeof uniformsObj !== 'object') return out;
  for (const name of Object.keys(uniformsObj)) {
    if (!name || name.length > 64 || !IDENT_RE.test(name)) continue;
    const converted = convertUniformValue(name, uniformsObj[name], glslKinds, warn);
    if (converted !== null) out[name] = converted;
  }
  return out;
}

function parseGlslSamplerNames(glslVs, glslFs) {
  const names = new Set();
  const src = `${glslVs || ''}\n${glslFs || ''}`;
  const re = /\buniform\s+(?:(?:highp|mediump|lowp)\s+)?(?:[ui]?sampler(?:2D|3D|Cube|2DArray|2DShadow))\s+([^;{}]+);/g;
  let m;
  while ((m = re.exec(src)) !== null) {
    const parts = m[1].split(',');
    for (let i = 0; i < parts.length; i++) {
      const dm = /^\s*([A-Za-z_][A-Za-z0-9_]*)/.exec(parts[i]);
      if (dm) names.add(dm[1]);
    }
  }
  return names.size > 0 ? names : null;
}

function extractShaderTextures(uniformsObj, images, registerTexture3D, warn, declaredSamplers = null) {
  const out = {};
  if (!uniformsObj || typeof uniformsObj !== 'object') return out;
  let count = 0;
  for (const name of Object.keys(uniformsObj)) {
    if (!name || name.length > 64 || !IDENT_RE.test(name)) continue;
    if (declaredSamplers && !declaredSamplers.has(name)) continue;
    const val = uniformsObj[name]?.value;
    if (!val || typeof val !== 'object') continue;
    const explicit = val.userData?.komyoBinding;
    if (explicit) {
      if (count >= 16) {
        warn('Raw shader exceeded 16 texture bindings; extra textures were ignored.');
        continue;
      }
      if (
        explicit === 'scene_color' ||
        explicit === 'scene_depth' ||
        explicit === 'engine_shadow_map' ||
        explicit === 'engine_env_ibl' ||
        explicit === 'engine_point_shadow'
      ) {
        out[name] = { kind: explicit };
        count++;
        continue;
      }
      if (typeof explicit === 'object' && typeof explicit.kind === 'string') {
        out[name] = explicit;
        count++;
        continue;
      }
    }
    if (val.isData3DTexture) {
      if (count >= 16) {
        warn('Raw shader exceeded 16 texture bindings; extra textures were ignored.');
        continue;
      }
      const idx = registerTexture3D(val);
      if (idx !== null) {
        out[name] = { kind: 'scene3_d', index: idx };
        count++;
      }
      continue;
    }
    if (val.isTexture && !val.isCubeTexture) {
      if (count >= 16) {
        warn('Raw shader exceeded 16 texture bindings; extra textures were ignored.');
        continue;
      }
      const ref = images.reference(val, isLinearRawTexture(val) ? 'linear_raw' : 'rgba');
      if (ref) {
        out[name] = { kind: 'scene2_d', index: ref.texture };
        count++;
      }
    }
  }
  return out;
}

function unitDir(from, to) {
  const dx = (to ? to[12] : 0) - from[12];
  const dy = (to ? to[13] : 0) - from[13];
  const dz = (to ? to[14] : 0) - from[14];
  const len = Math.hypot(dx, dy, dz);
  return len > 1e-6 ? [dx / len, dy / len, dz / len] : [0, -1, 0];
}

const THREE_BUILTIN_ATTRS = new Set([
  'position', 'normal', 'uv', 'uv1', 'uv2', 'color', 'tangent',
  'skinIndex', 'skinWeight', 'instanceMatrix', 'instanceColor',
]);

const THREE_BUILTIN_UNIFORMS = new Set([
  'projectionMatrix', 'viewMatrix', 'modelMatrix', 'modelViewMatrix',
  'normalMatrix', 'cameraPosition', 'isOrthographic',
]);

const THREE_SHADER_CHUNKS = {
  common: /* glsl */ `
#ifndef PI
#define PI 3.141592653589793
#define PI2 6.283185307179586
#define PI_HALF 1.5707963267948966
#define RECIPROCAL_PI 0.3183098861837907
#define RECIPROCAL_PI2 0.15915494309189535
#define EPSILON 1e-6
#endif
#ifndef saturate
#define saturate(a) clamp(a, 0.0, 1.0)
#endif
#ifndef whiteComplement
#define whiteComplement(a) (1.0 - saturate(a))
#endif
float pow2(const in float x) { return x * x; }
vec3 pow2(const in vec3 x) { return x * x; }
float pow3(const in float x) { return x * x * x; }
float pow4(const in float x) { float x2 = x * x; return x2 * x2; }
float average(const in vec3 c) { return dot(c, vec3(0.3333333333)); }
float max3(vec3 v) { return max(max(v.x, v.y), v.z); }
highp float rand(const in vec2 uv) {
  const highp float a = 12.9898, b = 78.233, c = 43758.5453;
  highp float dt = dot(uv.xy, vec2(a, b)), sn = mod(dt, PI);
  return fract(sin(sn) * c);
}
float linearToRelativeLuminance(const in vec3 c) {
  return dot(c, vec3(0.2126, 0.7152, 0.0722));
}
#ifndef KOMYO_SRGB_TRANSFER
#define KOMYO_SRGB_TRANSFER
vec4 sRGBTransferEOTF(in vec4 v) {
  return vec4(mix(pow(max(v.rgb, vec3(0.0)) * 0.9478672986 + vec3(0.0521327014), vec3(2.4)), max(v.rgb, vec3(0.0)) * 0.0773993808, vec3(lessThanEqual(v.rgb, vec3(0.04045)))), v.a);
}
vec4 sRGBTransferOETF(in vec4 v) {
  return vec4(mix(pow(max(v.rgb, vec3(0.0)), vec3(0.41666)) * 1.055 - vec3(0.055), max(v.rgb, vec3(0.0)) * 12.92, vec3(lessThanEqual(v.rgb, vec3(0.0031308)))), v.a);
}
#endif
struct IncidentLight { vec3 color; vec3 direction; bool visible; };
struct ReflectedLight { vec3 directDiffuse; vec3 directSpecular; vec3 indirectDiffuse; vec3 indirectSpecular; };
struct GeometricContext { vec3 position; vec3 normal; vec3 viewDir; };
vec3 transformDirection(in vec3 dir, in mat4 matrix) { return normalize((matrix * vec4(dir, 0.0)).xyz); }
vec3 inverseTransformDirection(in vec3 dir, in mat4 matrix) { return normalize((vec4(dir, 0.0) * matrix).xyz); }
mat3 transposeMat3(const in mat3 m) { return transpose(m); }
bool isPerspectiveMatrix(mat4 m) { return m[2][3] == -1.0; }
vec2 equirectUv(in vec3 dir) {
  float u = atan(dir.z, dir.x) * RECIPROCAL_PI2 + 0.5;
  float v = asin(clamp(dir.y, -1.0, 1.0)) * RECIPROCAL_PI + 0.5;
  return vec2(u, v);
}
vec3 BRDF_Lambert(const in vec3 diffuseColor) { return RECIPROCAL_PI * diffuseColor; }
vec3 F_Schlick(const in vec3 f0, const in float f90, const in float dotVH) {
  float fresnel = exp2((-5.55473 * dotVH - 6.98316) * dotVH);
  return f0 * (1.0 - fresnel) + (f90 * fresnel);
}
float F_Schlick(const in float f0, const in float f90, const in float dotVH) {
  float fresnel = exp2((-5.55473 * dotVH - 6.98316) * dotVH);
  return f0 * (1.0 - fresnel) + (f90 * fresnel);
}
`,
  packing: /* glsl */ `
vec3 packNormalToRGB(const in vec3 normal) { return normalize(normal) * 0.5 + 0.5; }
vec3 unpackRGBToNormal(const in vec3 rgb) { return 2.0 * rgb.xyz - 1.0; }
const float PackUpscale = 256.0 / 255.0;
const float UnpackDownscale = 255.0 / 256.0;
const vec3 PackFactors = vec3(256.0 * 256.0 * 256.0, 256.0 * 256.0, 256.0);
const vec4 UnpackFactors = UnpackDownscale / vec4(PackFactors, 1.0);
const float ShiftRight8 = 1.0 / 256.0;
vec4 packDepthToRGBA(const in float v) {
  vec4 r = vec4(fract(v * PackFactors), v);
  r.yzw -= r.xyz * ShiftRight8;
  return r * PackUpscale;
}
float unpackRGBAToDepth(const in vec4 v) { return dot(v, UnpackFactors); }
float viewZToOrthographicDepth(const in float viewZ, const in float near, const in float far) {
  return (viewZ + near) / (near - far);
}
float orthographicDepthToViewZ(const in float depth, const in float near, const in float far) {
  return depth * (near - far) - near;
}
float viewZToPerspectiveDepth(const in float viewZ, const in float near, const in float far) {
  return ((near + viewZ) * far) / ((far - near) * viewZ);
}
float perspectiveDepthToViewZ(const in float depth, const in float near, const in float far) {
  return (near * far) / ((far - near) * depth - far);
}
`,
  morphtarget_pars_vertex: '/* komyo: morph targets via #pragma komyo_morph */',
  skinning_pars_vertex: '#ifdef USE_SKINNING\n#ifndef KOMYO_SKIN_HELPERS\n#define KOMYO_SKIN_HELPERS\nconst mat4 bindMatrix = mat4(1.0);\nconst mat4 bindMatrixInverse = mat4(1.0);\nvec4 skinWeight;\nvec4 skinIndex;\nmat4 getBoneMatrix(const in float i) { return komyo_bone_mat(uint(max(i, 0.0))); }\nmat4 getBoneMatrix(const in int i) { return komyo_bone_mat(uint(max(i, 0))); }\nmat4 getBoneMatrix(const in uint i) { return komyo_bone_mat(i); }\n#endif\n#endif',
  color_pars_vertex: '#if defined(USE_COLOR) || defined(USE_INSTANCING_COLOR)\n  out vec3 vColor;\n#endif',
  color_vertex: '#if defined(USE_COLOR) || defined(USE_INSTANCING_COLOR)\n  vColor = vec3(1.0);\n  #ifdef USE_COLOR\n    vColor *= color.rgb;\n  #endif\n  #ifdef USE_INSTANCING_COLOR\n    vColor *= instanceColor;\n  #endif\n#endif',
  color_pars_fragment: '#if defined(USE_COLOR) || defined(USE_INSTANCING_COLOR)\n  in vec3 vColor;\n#endif',
  map_pars_fragment: '#ifdef USE_MAP\n  uniform sampler2D map;\n#endif',
  emissivemap_pars_fragment: '#ifdef USE_EMISSIVEMAP\n  uniform sampler2D emissiveMap;\n#endif',
  alphatest_pars_fragment: '/* komyo: alphatest */',
  aomap_pars_fragment: '/* komyo: aomap */',
  aomap_fragment: '/* komyo: aomap */',
  normal_pars_fragment: '#ifndef FLAT_SHADED\n  in vec3 vNormal;\n#endif',
  dithering_pars_fragment: '/* komyo: dithering */',
  logdepthbuf_pars_vertex: '/* komyo: logdepthbuf */',
  logdepthbuf_vertex: '/* komyo: logdepthbuf */',
  logdepthbuf_pars_fragment: '/* komyo: logdepthbuf */',
  logdepthbuf_fragment: '/* komyo: logdepthbuf */',
  clipping_planes_pars_vertex: '/* komyo: clipping */',
  clipping_planes_vertex: '/* komyo: clipping */',
  clipping_planes_pars_fragment: '/* komyo: clipping */',
  beginnormal_vertex: 'vec3 objectNormal = vec3(normal);\n#ifdef USE_INSTANCING\n  objectNormal = mat3(instanceMatrix) * objectNormal;\n#endif',
  morphnormal_vertex: '/* komyo: morph normals applied with position */',
  skinbase_vertex: '#ifdef USE_SKINNING\nskinIndex = vec4(komyo_skin_index());\nskinWeight = komyo_skin_weight();\nmat4 boneMatX = getBoneMatrix(skinIndex.x);\nmat4 boneMatY = getBoneMatrix(skinIndex.y);\nmat4 boneMatZ = getBoneMatrix(skinIndex.z);\nmat4 boneMatW = getBoneMatrix(skinIndex.w);\nmat4 komyoSkinMat = komyo_skin_matrix();\n#endif',
  skinnormal_vertex: '#ifdef USE_SKINNING\nobjectNormal = mat3(komyoSkinMat) * objectNormal;\n#endif',
  defaultnormal_vertex: 'vec3 transformedNormal = normalMatrix * objectNormal;',
  begin_vertex: 'vec3 transformed = vec3(position);',
  morphtarget_vertex: '#ifdef USE_MORPHTARGETS\n{ vec3 _kmN = normal; komyo_apply_morph(transformed, _kmN); }\n#endif',
  skinning_vertex: '#ifdef USE_SKINNING\ntransformed = (komyo_skin_matrix() * vec4(transformed, 1.0)).xyz;\n#endif',
  morphinstance_vertex: '/* komyo: morph instance */',
  uv_vertex: '#ifdef USE_UV\n  vUv = uv;\n  vMapUv = uv;\n#endif',
  project_vertex: 'vec4 mvPosition = vec4(transformed, 1.0);\n#ifdef USE_INSTANCING\n  mvPosition = instanceMatrix * mvPosition;\n#endif\nmvPosition = modelViewMatrix * mvPosition;\ngl_Position = projectionMatrix * mvPosition;',
  worldpos_vertex: 'vec4 worldPosition = vec4(transformed, 1.0);\n#ifdef USE_INSTANCING\n  worldPosition = instanceMatrix * worldPosition;\n#endif\nworldPosition = modelMatrix * worldPosition;',
  fog_pars_vertex: 'out float vFogDepth;',
  fog_vertex: 'vFogDepth = length(mvPosition.xyz);',
  fog_pars_fragment: 'in float vFogDepth;\nuniform vec3 fogColor;\nuniform float fogNear;\nuniform float fogFar;\nuniform float fogDensity;',
  fog_fragment: '#ifdef USE_FOG\n  #ifdef FOG_EXP2\n    float fogFactor = 1.0 - exp(-fogDensity * fogDensity * vFogDepth * vFogDepth);\n  #else\n    float fogFactor = smoothstep(fogNear, max(fogFar, fogNear + 1e-4), vFogDepth);\n  #endif\n  gl_FragColor.rgb = mix(gl_FragColor.rgb, fogColor, clamp(fogFactor, 0.0, 1.0));\n#endif',
  lights_pars_begin: /* glsl */ `
#ifndef NUM_DIR_LIGHTS
#define NUM_DIR_LIGHTS 1
#endif
#ifndef NUM_DIR_LIGHT_SHADOWS
#define NUM_DIR_LIGHT_SHADOWS 0
#endif
#ifndef NUM_POINT_LIGHTS
#define NUM_POINT_LIGHTS 0
#endif
#ifndef NUM_POINT_LIGHT_SHADOWS
#define NUM_POINT_LIGHT_SHADOWS 0
#endif
#ifndef NUM_SPOT_LIGHTS
#define NUM_SPOT_LIGHTS 0
#endif
#ifndef NUM_SPOT_LIGHT_COORDS
#define NUM_SPOT_LIGHT_COORDS 0
#endif
#ifndef NUM_SPOT_LIGHT_SHADOWS
#define NUM_SPOT_LIGHT_SHADOWS 0
#endif
#ifndef NUM_DIR_LIGHTS
#define NUM_DIR_LIGHTS 4
#endif
#ifndef NUM_HEMI_LIGHTS
#define NUM_HEMI_LIGHTS 2
#endif
#ifndef NUM_POINT_LIGHTS
#define NUM_POINT_LIGHTS 4
#endif
#ifndef NUM_SPOT_LIGHTS
#define NUM_SPOT_LIGHTS 2
#endif
#ifndef PHYSICALLY_CORRECT_LIGHTS
#define PHYSICALLY_CORRECT_LIGHTS
#endif
struct DirectionalLight { vec3 direction; vec3 color; };
struct HemisphereLight { vec3 direction; vec3 skyColor; vec3 groundColor; };
struct PointLight { vec3 position; vec3 color; float distance; float decay; };
struct SpotLight { vec3 position; vec3 direction; vec3 color; float distance; float decay; float coneCos; float penumbraCos; };
vec3 ambientLightColor;
DirectionalLight directionalLights[4];
HemisphereLight hemisphereLights[2];
PointLight pointLights[4];
SpotLight spotLights[2];
bool receiveShadow;
uniform vec4 u_komyo_key_dir;
uniform vec4 u_komyo_key_col;
uniform vec4 u_komyo_lights[33];
uniform vec4 u_komyo_shadow_cfg;
float getDistanceAttenuation(const in float lightDistance, const in float cutoffDistance, const in float decayExponent) {
  float distanceFalloff = 1.0 / max(pow(max(lightDistance, 1e-4), decayExponent), 0.01);
  if (cutoffDistance > 0.0) {
    float r = lightDistance / cutoffDistance;
    float r2 = r * r;
    float w = clamp(1.0 - r2 * r2, 0.0, 1.0);
    distanceFalloff *= w * w;
  }
  return distanceFalloff;
}
float getSpotAttenuation(const in float coneCosine, const in float penumbraCosine, const in float angleCosine) {
  return smoothstep(coneCosine, penumbraCosine, angleCosine);
}
void getDirectionalLightInfo(const in DirectionalLight dl, out IncidentLight directLight) {
  directLight.color = dl.color;
  directLight.direction = dl.direction;
  directLight.visible = (dot(dl.color, dl.color) > 0.0);
}
void getPointLightInfo(const in PointLight pl, const in vec3 geometryPosition, out IncidentLight directLight) {
  vec3 lVector = pl.position - geometryPosition;
  float lightDistance = length(lVector);
  directLight.direction = lVector / max(lightDistance, 1e-5);
  directLight.color = pl.color * getDistanceAttenuation(lightDistance, pl.distance, pl.decay);
  directLight.visible = (dot(directLight.color, directLight.color) > 0.0);
}
void getSpotLightInfo(const in SpotLight sl, const in vec3 geometryPosition, out IncidentLight directLight) {
  vec3 lVector = sl.position - geometryPosition;
  float lightDistance = length(lVector);
  directLight.direction = lVector / max(lightDistance, 1e-5);
  float angleCos = dot(directLight.direction, sl.direction);
  float spotAttenuation = getSpotAttenuation(sl.coneCos, sl.penumbraCos, angleCos);
  if (spotAttenuation > 0.0) {
    directLight.color = sl.color * spotAttenuation * getDistanceAttenuation(lightDistance, sl.distance, sl.decay);
    directLight.visible = (dot(directLight.color, directLight.color) > 0.0);
  } else {
    directLight.color = vec3(0.0);
    directLight.visible = false;
  }
}
vec3 getAmbientLightIrradiance(const in vec3 amb) { return amb; }
vec3 getHemisphereLightIrradiance(const in HemisphereLight hl, const in vec3 normal) {
  float dotNL = dot(normal, hl.direction);
  float w = 0.5 * dotNL + 0.5;
  return mix(hl.groundColor, hl.skyColor, w);
}
void komyo_init_three_lights() {
  int nDir = int(u_komyo_lights[0].x + 0.5);
  int nHemi = int(u_komyo_lights[0].y + 0.5);
  int nPt = int(u_komyo_lights[0].z + 0.5);
  int nSp = int(u_komyo_lights[0].w + 0.5);
  ambientLightColor = max(u_komyo_lights[1].rgb, vec3(0.0));
  for (int i = 0; i < 4; i++) {
    if (i < nDir) {
      vec3 dW = normalize(u_komyo_lights[3 + i].xyz + vec3(1e-6));
      vec3 dV = normalize((u_view * vec4(dW, 0.0)).xyz + vec3(1e-6));
      directionalLights[i] = DirectionalLight(dV, max(u_komyo_lights[7 + i].rgb, vec3(0.0)));
    } else if (i == 0 && nDir == 0 && (u_komyo_key_col.w > 0.5 || u_sun.w > 0.0)) {
      vec3 sunW = u_komyo_key_dir.w > 0.5
        ? normalize(u_komyo_key_dir.xyz)
        : normalize(dot(u_sun.xyz, u_sun.xyz) > 1e-6 ? u_sun.xyz : u_sun_dir.xyz);
      vec3 sunV = normalize((u_view * vec4(sunW, 0.0)).xyz + vec3(1e-6));
      vec3 sunCol = u_komyo_key_col.w > 0.5 ? u_komyo_key_col.rgb : vec3(max(u_sun.w, 0.0));
      directionalLights[0] = DirectionalLight(sunV, sunCol);
    } else {
      directionalLights[i] = DirectionalLight(vec3(0.0, 1.0, 0.0), vec3(0.0));
    }
  }
  vec3 upV = normalize((u_view * vec4(0.0, 1.0, 0.0, 0.0)).xyz + vec3(1e-6));
  for (int i = 0; i < 2; i++) {
    if (i < nHemi) {
      vec3 hW = normalize(u_komyo_lights[11 + i].xyz + vec3(1e-6));
      vec3 hV = normalize((u_view * vec4(hW, 0.0)).xyz + vec3(1e-6));
      hemisphereLights[i] = HemisphereLight(hV, max(u_komyo_lights[13 + i].rgb, vec3(0.0)), max(u_komyo_lights[15 + i].rgb, vec3(0.0)));
    } else if (i == 0 && nHemi == 0 && nDir == 0 && dot(ambientLightColor, ambientLightColor) < 1e-8) {
      hemisphereLights[0] = HemisphereLight(upV, max(u_ambient_sky.rgb, vec3(0.0)), max(u_ambient_gnd.rgb, vec3(0.0)));
    } else {
      hemisphereLights[i] = HemisphereLight(upV, vec3(0.0), vec3(0.0));
    }
  }
  for (int i = 0; i < 4; i++) {
    if (i < nPt) {
      vec4 pW = u_komyo_lights[17 + i];
      vec4 pC = u_komyo_lights[21 + i];
      vec3 pV = (u_view * vec4(pW.xyz, 1.0)).xyz;
      pointLights[i] = PointLight(pV, max(pC.rgb, vec3(0.0)), pW.w, pC.w);
    } else {
      pointLights[i] = PointLight(vec3(0.0), vec3(0.0), 0.0, 2.0);
    }
  }
  for (int i = 0; i < 2; i++) {
    if (i < nSp) {
      vec4 sP = u_komyo_lights[25 + i];
      vec4 sD = u_komyo_lights[27 + i];
      vec4 sC = u_komyo_lights[29 + i];
      vec4 sK = u_komyo_lights[31 + i];
      vec3 pV = (u_view * vec4(sP.xyz, 1.0)).xyz;
      vec3 dV = normalize((u_view * vec4(sD.xyz, 0.0)).xyz + vec3(1e-6));
      spotLights[i] = SpotLight(pV, dV, max(sC.rgb, vec3(0.0)), sP.w, sD.w, sC.w, sK.x);
    } else {
      spotLights[i] = SpotLight(vec3(0.0), vec3(0.0, 1.0, 0.0), vec3(0.0), 0.0, 2.0, 0.0, 1.0);
    }
  }
  receiveShadow = (u_komyo_shadow_cfg.z > 0.5 && u_komyo_shadow_cfg.w > 0.5);
}
`,
  lights_fragment_maps: `
#ifdef KOMYO_PHYSICAL_TEMPLATE
  vec3 komyoIblIrradiance = vec3(0.0);
  vec3 komyoIblRadiance = vec3(0.0);
  float komyoEnvScale = max(u_komyo_lights[1].w, 0.0) * envMapIntensity;
  if (komyoEnvScale > 1e-4) {
    komyoIblIrradiance = komyo_sample_sh9(normalWorld) * PI * komyoEnvScale;
    vec3 komyoR = reflect(-viewWorld, normalWorld);
    komyoIblRadiance = komyo_sample_ibl(komyoR, roughnessFactor) * komyoEnvScale;
  }
#endif`,
  shadowmap_pars_vertex: '/* komyo: shadowmap via CSM */',
  shadowmap_vertex: '/* komyo: shadowmap worldpos */',
  shadowmap_pars_fragment: '/* komyo: #pragma komyo_shadow */',
  shadowmask_pars_fragment: 'float getShadowMask() { return (u_komyo_shadow_cfg.z > 0.5 && u_komyo_shadow_cfg.w > 0.5) ? komyo_shadow_factor(vKomyoWorldPos) : 1.0; }',
  envmap_common_pars_fragment: '/* komyo: #pragma komyo_ibl */\n#ifndef KOMYO_ENVMAP_INTENSITY\n#define KOMYO_ENVMAP_INTENSITY\nuniform float envMapIntensity;\n#endif\n#ifdef USE_ENVMAP\nuniform sampler2D envMap;\n#endif',
  cube_uv_reflection_fragment: /* glsl */ `
#if defined(ENVMAP_TYPE_CUBE_UV) && defined(CUBEUV_TEXEL_WIDTH)
  #define cubeUV_minMipLevel 4.0
  #define cubeUV_minTileSize 16.0
  float getFace(vec3 direction) {
    vec3 absDirection = abs(direction);
    float face = -1.0;
    if (absDirection.x > absDirection.z) {
      if (absDirection.x > absDirection.y) face = direction.x > 0.0 ? 0.0 : 3.0;
      else face = direction.y > 0.0 ? 1.0 : 4.0;
    } else {
      if (absDirection.z > absDirection.y) face = direction.z > 0.0 ? 2.0 : 5.0;
      else face = direction.y > 0.0 ? 1.0 : 4.0;
    }
    return face;
  }
  vec2 getUV(vec3 direction, float face) {
    vec2 uv;
    if (face == 0.0) uv = vec2(direction.z, direction.y) / abs(direction.x);
    else if (face == 1.0) uv = vec2(-direction.x, -direction.z) / abs(direction.y);
    else if (face == 2.0) uv = vec2(-direction.x, direction.y) / abs(direction.z);
    else if (face == 3.0) uv = vec2(-direction.z, direction.y) / abs(direction.x);
    else if (face == 4.0) uv = vec2(-direction.x, direction.z) / abs(direction.y);
    else uv = vec2(direction.x, direction.y) / abs(direction.z);
    return 0.5 * (uv + 1.0);
  }
  vec3 bilinearCubeUV(sampler2D envMap, vec3 direction, float mipInt) {
    float face = getFace(direction);
    float filterInt = max(cubeUV_minMipLevel - mipInt, 0.0);
    mipInt = max(mipInt, cubeUV_minMipLevel);
    float faceSize = exp2(mipInt);
    highp vec2 uv = getUV(direction, face) * (faceSize - 2.0) + 1.0;
    if (face > 2.0) { uv.y += faceSize; face -= 3.0; }
    uv.x += face * faceSize;
    uv.x += filterInt * 3.0 * cubeUV_minTileSize;
    uv.y += 4.0 * (exp2(CUBEUV_MAX_MIP) - faceSize);
    uv.x *= CUBEUV_TEXEL_WIDTH;
    uv.y *= CUBEUV_TEXEL_HEIGHT;
    return textureGrad(envMap, uv, vec2(0.0), vec2(0.0)).rgb;
  }
  #define cubeUV_r0 1.0
  #define cubeUV_m0 -2.0
  #define cubeUV_r1 0.8
  #define cubeUV_m1 -1.0
  #define cubeUV_r4 0.4
  #define cubeUV_m4 2.0
  #define cubeUV_r5 0.305
  #define cubeUV_m5 3.0
  #define cubeUV_r6 0.21
  #define cubeUV_m6 4.0
  float roughnessToMip(float roughness) {
    float mip = 0.0;
    if (roughness >= cubeUV_r1) mip = (cubeUV_r0 - roughness) * (cubeUV_m1 - cubeUV_m0) / (cubeUV_r0 - cubeUV_r1) + cubeUV_m0;
    else if (roughness >= cubeUV_r4) mip = (cubeUV_r1 - roughness) * (cubeUV_m4 - cubeUV_m1) / (cubeUV_r1 - cubeUV_r4) + cubeUV_m1;
    else if (roughness >= cubeUV_r5) mip = (cubeUV_r4 - roughness) * (cubeUV_m5 - cubeUV_m4) / (cubeUV_r4 - cubeUV_r5) + cubeUV_m4;
    else if (roughness >= cubeUV_r6) mip = (cubeUV_r5 - roughness) * (cubeUV_m6 - cubeUV_m5) / (cubeUV_r5 - cubeUV_r6) + cubeUV_m5;
    else mip = -2.0 * log2(1.16 * roughness);
    return mip;
  }
  vec4 textureCubeUV(sampler2D envMap, vec3 sampleDir, float roughness) {
    float mip = clamp(roughnessToMip(roughness), cubeUV_m0, CUBEUV_MAX_MIP);
    float mipF = fract(mip);
    float mipInt = floor(mip);
    vec3 color0 = bilinearCubeUV(envMap, sampleDir, mipInt);
    if (mipF == 0.0) return vec4(color0, 1.0);
    vec3 color1 = bilinearCubeUV(envMap, sampleDir, mipInt + 1.0);
    return vec4(mix(color0, color1, mipF), 1.0);
  }
#else
  vec4 textureCubeUV(sampler2D envMap, vec3 sampleDir, float mipInt) { return vec4(komyo_sample_ibl(sampleDir, clamp(mipInt, 0.0, 1.0)), 1.0); }
#endif
`,
  map_fragment: '#ifdef USE_MAP\n  vec4 sampledDiffuseColor = texture(map, vMapUv);\n  diffuseColor *= sampledDiffuseColor;\n#endif',
  color_fragment: '#if defined(USE_COLOR_ALPHA)\n  diffuseColor *= vColor;\n#elif defined(USE_COLOR) || defined(USE_INSTANCING_COLOR)\n  diffuseColor.rgb *= vColor.rgb;\n#endif',
  alphatest_fragment: '#ifdef ALPHATEST\n  if (diffuseColor.a < float(ALPHATEST)) discard;\n#endif',
  roughnessmap_fragment: 'float roughnessFactor = roughness;\n#ifdef USE_ROUGHNESSMAP\n  roughnessFactor *= texture(roughnessMap, vRoughnessMapUv).g;\n#endif',
  metalnessmap_fragment: 'float metalnessFactor = metalness;\n#ifdef USE_METALNESSMAP\n  metalnessFactor *= texture(metalnessMap, vMetalnessMapUv).b;\n#endif',
  emissivemap_fragment: 'vec3 totalEmissiveRadiance = emissive;\n#ifdef USE_EMISSIVEMAP\n  totalEmissiveRadiance *= texture(emissiveMap, vEmissiveMapUv).rgb;\n#endif',
  aomap_fragment: '#ifdef USE_AOMAP\n  float ambientOcclusion = (texture(aoMap, vAoMapUv).r - 1.0) * aoMapIntensity + 1.0;\n  reflectedLight.indirectDiffuse *= ambientOcclusion;\n  reflectedLight.indirectSpecular *= ambientOcclusion;\n#endif',
  normal_fragment_maps: `#ifdef USE_NORMALMAP_OBJECTSPACE
  normal = texture(normalMap, vNormalMapUv).xyz * 2.0 - 1.0;
  #ifdef FLIP_SIDED
    normal = -normal;
  #endif
  #ifdef DOUBLE_SIDED
    normal = normal * faceDirection;
  #endif
  normal = normalize(normalMatrix * normal + vec3(1e-5));
#elif defined(USE_NORMALMAP_TANGENTSPACE)
  {
    vec3 _k_mapN = texture(normalMap, vNormalMapUv).xyz * 2.0 - 1.0;
    _k_mapN.xy *= normalScale;
    vec3 _k_dp1 = dFdx(-vViewPosition);
    vec3 _k_dp2 = dFdy(-vViewPosition);
    vec2 _k_duv1 = dFdx(vNormalMapUv);
    vec2 _k_duv2 = dFdy(vNormalMapUv);
    vec3 _k_dp2p = cross(_k_dp2, normal);
    vec3 _k_dp1p = cross(normal, _k_dp1);
    vec3 _k_T = _k_dp2p * _k_duv1.x + _k_dp1p * _k_duv2.x;
    vec3 _k_B = _k_dp2p * _k_duv1.y + _k_dp1p * _k_duv2.y;
    float _k_inv = inversesqrt(max(dot(_k_T, _k_T), dot(_k_B, _k_B)) + 1e-10);
    normal = normalize(mat3(_k_T * _k_inv, _k_B * _k_inv, normal) * _k_mapN + vec3(1e-5));
  }
#elif defined(USE_BUMPMAP)
  {
    vec2 _k_dSTdx = dFdx(vNormalMapUv);
    vec2 _k_dSTdy = dFdy(vNormalMapUv);
    float _k_Hll = bumpScale * texture(bumpMap, vNormalMapUv).x;
    float _k_dBx = bumpScale * texture(bumpMap, vNormalMapUv + _k_dSTdx).x - _k_Hll;
    float _k_dBy = bumpScale * texture(bumpMap, vNormalMapUv + _k_dSTdy).x - _k_Hll;
    vec3 _k_vSX = dFdx(-vViewPosition);
    vec3 _k_vSY = dFdy(-vViewPosition);
    vec3 _k_vR1 = cross(_k_vSY, normal);
    vec3 _k_vR2 = cross(normal, _k_vSX);
    float _k_fDet = dot(_k_vSX, _k_vR1) * faceDirection;
    vec3 _k_vGrad = sign(_k_fDet) * (_k_dBx * _k_vR1 + _k_dBy * _k_vR2);
    normal = normalize(abs(_k_fDet) * normal - _k_vGrad + vec3(1e-5));
  }
#endif`,
  gradientmap_pars_fragment: `#ifdef USE_GRADIENTMAP
  uniform sampler2D gradientMap;
#endif
vec3 getGradientIrradiance(vec3 normal, vec3 lightDirection) {
  float dotNL = dot(normal, lightDirection);
  vec2 coord = vec2(dotNL * 0.5 + 0.5, 0.0);
  #ifdef USE_GRADIENTMAP
    return vec3(texture(gradientMap, coord).r);
  #else
    vec2 fw = fwidth(coord) * 0.5;
    return mix(vec3(0.7), vec3(1.0), smoothstep(0.7 - fw.x, 0.7 + fw.x, coord.x));
  #endif
}`,
  lights_fragment_end: '#if defined( RE_IndirectDiffuse )\n  RE_IndirectDiffuse( irradiance, geometryPosition, geometryNormal, geometryViewDir, geometryClearcoatNormal, material, reflectedLight );\n#endif',
  clipping_planes_fragment: 'for (int _ci = 0; _ci < 4; _ci++) { if (_ci < int(u_clip_shadow.x + 0.5) && dot(vec4(vKomyoWorldPos, 1.0), u_clip_planes[_ci]) < 0.0) discard; }',
  opaque_fragment: 'gl_FragColor = vec4(outgoingLight, diffuseColor.a);',
  tonemapping_fragment: '#ifdef KOMYO_APPLY_TONEMAP\n  gl_FragColor.rgb = komyo_tonemap_rgb(gl_FragColor.rgb);\n#elif defined(KOMYO_DYNAMIC_TONEMAP)\n  if (u_options.z > 0.5) { gl_FragColor.rgb = komyo_tonemap_rgb(gl_FragColor.rgb); }\n#endif',
  colorspace_fragment: '#ifdef KOMYO_APPLY_SRGB_OUTPUT\n  gl_FragColor = sRGBTransferOETF(gl_FragColor);\n#else\n  if (u_options.z > 0.5) { gl_FragColor = sRGBTransferOETF(gl_FragColor); }\n#endif',
  premultiplied_alpha_fragment: '#ifdef PREMULTIPLIED_ALPHA\n  gl_FragColor.rgb *= gl_FragColor.a;\n#endif',
  dithering_fragment: '/* komyo: dithering */',
};

function expandThreeIncludes(src, isFragment, flags, depth = 0) {
  if (!src || depth > 4) return src || '';
  return src.replace(/^[ \t]*#include\s*<([A-Za-z0-9_]+)>[ \t]*$/gm, (_, name) => {
    if (name === 'shadowmap_pars_fragment' || name === 'shadowmask_pars_fragment') flags.needsShadow = true;
    if (name === 'envmap_common_pars_fragment' || (name === 'cube_uv_reflection_fragment' && !flags.isPmremBlur)) flags.needsIbl = true;
    if (name === 'lights_pars_begin') flags.needsThreeLights = true;
    if (name === 'shadowmask_pars_fragment' || name === 'clipping_planes_fragment') flags.needsWorldPosVarying = true;
    const chunk = THREE_SHADER_CHUNKS[name];
    if (chunk === undefined) return `/* komyo: omitted include <${name}> */`;
    return expandThreeIncludes(chunk, isFragment, flags, depth + 1);
  });
}

function stripUnrollPragmas(src) {
  return src
    .replace(/^[ \t]*#pragma\s+unroll_loop_(?:start|end)\b[^\n]*$/gm, '')
    .replace(/\bUNROLLED_LOOP_INDEX\b/g, 'i');
}

function isNativeKomyoGlsl(vs, fs) {
  const both = `${vs || ''}\n${fs || ''}`;
  if (both.includes('#pragma komyo_')) return true;
  if (/^\s*#version\s+300\s+es\b/m.test(vs || '') &&
      /\b(a_pos|u_vp|komyo_model_matrix|FrameBlock)\b/.test(vs || '')) {
    return true;
  }
  return false;
}

function swizzleForType(glslType) {
  if (glslType === 'float' || glslType === 'int' || glslType === 'uint') return '.x';
  if (glslType === 'vec2' || glslType === 'ivec2' || glslType === 'uvec2') return '.xy';
  if (glslType === 'vec3' || glslType === 'ivec3' || glslType === 'uvec3') return '.xyz';
  return '';
}

function injectIntoGlslMain(src, initCode) {
  if (!initCode) return src;
  return src.replace(/\bvoid\s+main\s*\(\s*(?:void)?\s*\)\s*\{/, m => `${m}\n${initCode}\n`);
}

function stripVersionAndLegacyExtensions(src) {
  return src
    .replace(/^[ \t]*#version\b[^\n]*$/gm, '')
    .replace(/^[ \t]*#extension\s+GL_(?:OES_standard_derivatives|EXT_shader_texture_lod|EXT_frag_depth|EXT_draw_buffers)\b[^\n]*$/gm, '');
}

/**
 * Translate a Three.js GLSL 1.00 / GLSL3 ShaderMaterial (with `#include <...>` chunks,
 * `attribute`/`varying`, `texture2D`, `gl_FragColor`, and Three.js built-ins) into a
 * self-contained Komyo GLSL ES 3.00 shader pair with `#pragma komyo_*` bindings.
 */
export function translateThreeShaderToKomyo(vsSrc, fsSrc, opts = {}) {
  const rawVs = typeof vsSrc === 'string' ? vsSrc : '';
  const rawFs = typeof fsSrc === 'string' ? fsSrc : '';
  if (isNativeKomyoGlsl(rawVs, rawFs)) {
    return {
      glsl_vs: rawVs,
      glsl_fs: rawFs,
      customAttrs: Array.isArray(opts.customAttrs) ? opts.customAttrs.slice(0, 4) : [],
      supportsSkinning: Boolean(opts.supportsSkinning),
      supportsMorph: Boolean(opts.supportsMorph),
      translated: false,
    };
  }
  const flags = {
    needsShadow: Boolean(opts.needsShadow),
    needsIbl: Boolean(opts.needsIbl),
    needsSkin: Boolean(opts.supportsSkinning),
    needsMorph: Boolean(opts.supportsMorph),
    needsWorldPosVarying: false,
    needsThreeLights: false,
    isPmremBlur: Boolean(opts.isPmremBlur),
  };

  let vs = stripUnrollPragmas(expandThreeIncludes(stripVersionAndLegacyExtensions(rawVs), false, flags));
  let fs = stripUnrollPragmas(expandThreeIncludes(stripVersionAndLegacyExtensions(rawFs), true, flags));

  const customAttrs = Array.isArray(opts.customAttrs) ? opts.customAttrs.slice(0, 4) : [];
  const customAttrExprs = opts.customAttrExprs instanceof Map ? opts.customAttrExprs : null;
  let usedPackedCustomAttr = false;
  let usedInstAttrTex = Boolean(opts.instAttrTex || opts.instanceColorExpr);
  const customAttrDecls = [];
  const customAttrInits = [];
  const instanceColorSlot = opts.instanceColorSlot ?? null;
  const instanceColorExpr = typeof opts.instanceColorExpr === 'string' ? opts.instanceColorExpr : null;
  const isInstanced = Boolean(opts.isInstanced);

  function glslCompCount(glslType) {
    if (glslType === 'float' || glslType === 'int' || glslType === 'uint') return 1;
    if (glslType === 'vec2' || glslType === 'ivec2' || glslType === 'uvec2') return 2;
    if (glslType === 'vec3' || glslType === 'ivec3' || glslType === 'uvec3') return 3;
    return 4;
  }

  function adaptPackedAttrExpr(packed, glslType) {
    const want = glslCompCount(glslType);
    const have = packed.itemSize || 4;
    if (want === have) return packed.expr;
    if (want < have) return `(${packed.expr})${swizzleForType(glslType)}`;
    const pad = want - have;
    const zeros = Array(pad).fill('0.0').join(', ');
    return `${glslType}(${packed.expr}, ${zeros})`;
  }

  // Rewrite `attribute [prec] <type> <name1>[, <name2>, ...];` in VS (both line-start and inline single-line)
  vs = vs.replace(
    /(^|[;\n{])([ \t]*)attribute\s+(?:(?:highp|mediump|lowp)\s+)?([A-Za-z0-9_]+)\s+([^;{}]+);/g,
    (_, lead, _ws, glslType, namesList) => {
      const names = namesList.split(',').map(s => s.trim()).filter(Boolean);
      for (let ni = 0; ni < names.length; ni++) {
        const name = names[ni];
        if (!IDENT_RE.test(name) || THREE_BUILTIN_ATTRS.has(name)) continue;
        const packed = customAttrExprs?.get(name);
        if (packed) {
          if (packed.usesInstAttrTex) usedInstAttrTex = true;
          else usedPackedCustomAttr = true;
          customAttrDecls.push(`${glslType} ${name};`);
          customAttrInits.push(`${name} = ${adaptPackedAttrExpr(packed, glslType)};`);
          continue;
        }
        let slot = customAttrs.indexOf(name);
        if (slot < 0 && customAttrs.length < 4) {
          slot = customAttrs.length;
          customAttrs.push(name);
        }
        if (slot >= 0 && slot < 4) {
          customAttrDecls.push(`${glslType} ${name};`);
          customAttrInits.push(`${name} = a_custom${slot}${swizzleForType(glslType)};`);
        } else {
          customAttrDecls.push(`${glslType} ${name};`);
        }
      }
      return lead === ';' ? ';' : lead;
    },
  );

  // Strip duplicate built-in Three.js uniform declarations from RawShaderMaterials (multiline or inline)
  const stripBuiltinUniforms = code => code.replace(
    /(^|[;\n{])([ \t]*)uniform\s+(?:(?:highp|mediump|lowp)\s+)?(?:mat4|mat3|vec3|bool)\s+([A-Za-z_][A-Za-z0-9_]*)\s*;/g,
    (m, lead, _ws, name) => (THREE_BUILTIN_UNIFORMS.has(name) ? (lead === ';' ? ';' : lead) : m),
  );
  vs = stripBuiltinUniforms(vs);
  fs = stripBuiltinUniforms(fs);

  // Rewrite GLSL1 `varying` -> `out` (VS) / `in` (FS), preserving qualifiers on both multiline and single-line shaders
  const rewriteVarying = (code, kw) => code
    .replace(/(^|[;\n{])([ \t]*)(?:(flat|smooth|noperspective)\s+)?varying\s+(?:(flat|smooth|noperspective)\s+)?/g,
      (_, lead, ind, q1, q2) => `${lead}${ind}${q1 || q2 ? `${q1 || q2} ` : ''}${kw} `);
  vs = rewriteVarying(vs, 'out');
  fs = rewriteVarying(fs, 'in');

  // Rewrite legacy GLSL1 texture builtins
  const rewriteTexBuiltins = code => code
    .replace(/\btexture2DLodEXT\s*\(/g, 'textureLod(')
    .replace(/\btextureCubeLodEXT\s*\(/g, 'textureLod(')
    .replace(/\btexture2DGradEXT\s*\(/g, 'textureGrad(')
    .replace(/\btexture2DProj\s*\(/g, 'textureProj(')
    .replace(/\btexture2D\s*\(/g, 'texture(')
    .replace(/\btextureCube\s*\(/g, 'texture(')
    .replace(/\bgl_FragDepthEXT\b/g, 'gl_FragDepth');
  vs = rewriteTexBuiltins(vs);
  fs = rewriteTexBuiltins(fs);

  // Rewrite gl_FragColor / gl_FragData in FS
  let fsOutDecls = '';
  const hasExplicitOut = /\bout\s+(?:(?:highp|mediump|lowp)\s+)?vec4\s+[A-Za-z_]/m.test(fs);
  if (/\bgl_FragData\s*\[/.test(fs)) {
    let maxIdx = 0;
    fs = fs.replace(/\bgl_FragData\s*\[\s*(\d+)\s*\]/g, (_, d) => {
      const idx = Number(d);
      if (idx > maxIdx) maxIdx = idx;
      return `o_frag_${idx}`;
    });
    for (let k = 0; k <= maxIdx; k++) {
      fsOutDecls += `layout(location = ${k}) out vec4 o_frag_${k};\n`;
    }
  } else if (/\bgl_FragColor\b/.test(fs)) {
    fs = fs.replace(/\bgl_FragColor\b/g, 'o_col');
    if (!hasExplicitOut) fsOutDecls = 'out vec4 o_col;\n';
  } else if (!hasExplicitOut) {
    fsOutDecls = 'out vec4 o_col;\n';
  }

  // Strip redundant user precision lines (we emit highp float/int once right after #version 300 es)
  vs = vs.replace(/(^|[;\n{])[ \t]*precision\s+(?:highp|mediump|lowp)\s+(?:float|int)\s*;/g, '$1');
  fs = fs.replace(/(^|[;\n{])[ \t]*precision\s+(?:highp|mediump|lowp)\s+(?:float|int)\s*;/g, '$1');

  // Auto-enable skinning helpers only when the vertex shader reads skin builtins outside #ifdef USE_SKINNING
  const usesSkinBuiltins = /\b(skinIndex|skinWeight|getBoneMatrix)\b/.test(rawVs) && !/#ifdef\s+USE_SKINNING/.test(rawVs);
  if (usesSkinBuiltins) flags.needsSkin = true;

  // Build #define block from material.defines + auto flags
  const defineLines = [];
  if (opts.defines && typeof opts.defines === 'object') {
    for (const [k, v] of Object.entries(opts.defines)) {
      if (!IDENT_RE.test(k) || v === false || v === null || v === undefined) continue;
      defineLines.push(v === true ? `#define ${k}` : `#define ${k} ${v}`);
    }
  }
  if (isInstanced && !defineLines.some(l => l.startsWith('#define USE_INSTANCING'))) {
    defineLines.push('#define USE_INSTANCING');
  }
  if ((instanceColorSlot !== null || instanceColorExpr !== null) && !defineLines.some(l => l.startsWith('#define USE_INSTANCING_COLOR'))) {
    defineLines.push('#define USE_INSTANCING_COLOR');
  }
  if (flags.needsSkin && !defineLines.some(l => l.startsWith('#define USE_SKINNING'))) {
    defineLines.push('#define USE_SKINNING');
  }
  if (flags.needsMorph && !defineLines.some(l => l.startsWith('#define USE_MORPHTARGETS'))) {
    defineLines.push('#define USE_MORPHTARGETS');
  }
  if (opts.applyTonemap && !defineLines.some(l => l.startsWith('#define KOMYO_APPLY_TONEMAP'))) {
    defineLines.push('#define KOMYO_APPLY_TONEMAP');
  }
  if (opts.applyTonemap === true && !defineLines.some(l => l.startsWith('#define KOMYO_APPLY_TONEMAP'))) {
    defineLines.push('#define KOMYO_APPLY_TONEMAP');
  } else if (opts.toneMapped !== false && opts.applyTonemap !== false && !defineLines.some(l => l.startsWith('#define KOMYO_DYNAMIC_TONEMAP'))) {
    defineLines.push('#define KOMYO_DYNAMIC_TONEMAP');
  }
  if (opts.applyColorspace && !defineLines.some(l => l.startsWith('#define KOMYO_APPLY_SRGB_OUTPUT'))) {
    defineLines.push('#define KOMYO_APPLY_SRGB_OUTPUT');
  }
  const definesBlock = defineLines.length ? `${defineLines.join('\n')}\n` : '';

  const needsWorldPos = flags.needsWorldPosVarying || /\bvKomyoWorldPos\b/.test(fs);
  const uv1Slot = customAttrs.indexOf('uv1');
  const uv2Slot = customAttrs.indexOf('uv2');
  const usesInstMatrix = isInstanced && /\b(instanceMatrix|USE_INSTANCING)\b/.test(vs);
  const isFullscreenPassVs = !opts.forceFullscreenQuad && !isInstanced && !flags.needsSkin && !flags.needsMorph &&
    customAttrs.length === 0 && !usedInstAttrTex &&
    !/\b(projectionMatrix|modelViewMatrix|modelMatrix|viewMatrix|normalMatrix)\b/.test(rawVs) &&
    /gl_Position\s*=\s*vec4\s*\(\s*position\.xy/.test(rawVs);

const HIGHP_PRECISION_BLOCK = [
  'precision highp float;',
  'precision highp int;',
  'precision highp sampler2D;',
  'precision highp samplerCube;',
  'precision highp sampler3D;',
  'precision highp sampler2DArray;',
  'precision highp sampler2DShadow;',
  'precision highp samplerCubeShadow;',
  'precision highp sampler2DArrayShadow;',
  'precision highp isampler2D;',
  'precision highp isampler3D;',
  'precision highp isamplerCube;',
  'precision highp isampler2DArray;',
  'precision highp usampler2D;',
  'precision highp usampler3D;',
  'precision highp usamplerCube;',
  'precision highp usampler2DArray;',
].join('\n');

  let finalVs;
  if (opts.forceFullscreenQuad) {
    const fsQuadHeader = [
      '#version 300 es',
      HIGHP_PRECISION_BLOCK,
      definesBlock.trimEnd(),
      '#pragma komyo_frame',
      '#pragma komyo_lights',
      'vec3 position; vec3 normal; vec2 uv; vec2 uv1; vec2 uv2; vec4 color;',
      'mat4 modelMatrix; mat4 viewMatrix; mat4 projectionMatrix; mat4 modelViewMatrix; mat3 normalMatrix;',
      'vec3 cameraPosition; mat4 instanceMatrix; vec3 instanceColor; bool isOrthographic;',
      needsWorldPos ? 'out vec3 vKomyoWorldPos;' : '',
    ].filter(Boolean).join('\n');
    const fsQuadInit = [
      '  vec2 _kp = vec2((gl_VertexID == 1) ? 3.0 : -1.0, (gl_VertexID == 2) ? 3.0 : -1.0);',
      '  position = vec3(_kp, 0.0); normal = vec3(0.0, 0.0, 1.0);',
      '  uv = _kp * 0.5 + 0.5; uv1 = uv; uv2 = uv; color = vec4(1.0);',
      '  modelMatrix = mat4(1.0); viewMatrix = mat4(1.0); projectionMatrix = mat4(1.0);',
      '  modelViewMatrix = mat4(1.0); normalMatrix = mat3(1.0);',
      '  cameraPosition = u_eye.xyz; instanceMatrix = mat4(1.0); instanceColor = vec3(1.0);',
      '  isOrthographic = true;',
      needsWorldPos ? '  vKomyoWorldPos = position;' : '',
    ].filter(Boolean).join('\n');
    finalVs = `${fsQuadHeader}\n${injectIntoGlslMain(vs, fsQuadInit)}\n`;
  } else if (isFullscreenPassVs) {
    const outUvMatch = vs.match(/\bout\s+(?:(?:highp|mediump|lowp)\s+)?vec2\s+([A-Za-z_][A-Za-z0-9_]*)\s*;/);
    const uvOutName = outUvMatch ? outUvMatch[1] : 'vUv';
    const extraOut = uvOutName !== 'v_uv' ? `out vec2 ${uvOutName};` : '';
    const extraAssign = uvOutName !== 'v_uv' ? `  ${uvOutName} = v_uv;\n` : '';
    finalVs = [
      '#version 300 es',
      HIGHP_PRECISION_BLOCK,
      definesBlock.trimEnd(),
      'out vec2 v_uv;',
      extraOut,
      'void main() {',
      '  vec2 p = vec2((gl_VertexID == 1) ? 3.0 : -1.0, (gl_VertexID == 2) ? 3.0 : -1.0);',
      '  v_uv = p * 0.5 + 0.5;',
      extraAssign.trimEnd(),
      '  gl_Position = vec4(p, 0.0, 1.0);',
      '}',
    ].filter(Boolean).join('\n') + '\n';
  } else {
    const needsSkinFallbackHeader = flags.needsSkin && !vs.includes('KOMYO_SKIN_HELPERS');
    const colorIsVec4 = Boolean(
      opts?.colorItemSize === 4 ||
      opts?.defines?.USE_COLOR_ALPHA ||
      /\bcolor\s*\.\s*(?:a|w|[rgba]{4}|[xyzw]{4})\b/.test(vs) ||
      (/\bvarying\s+(?:(?:highp|mediump|lowp)\s+)?vec4\s+vColor\b/.test(vs) && /\bvColor\s*=\s*color\b/.test(vs)),
    );
    const vsHeader = [
      '#version 300 es',
      HIGHP_PRECISION_BLOCK,
      definesBlock.trimEnd(),
      '#pragma komyo_frame',
      '#pragma komyo_lights',
      flags.needsSkin ? '#pragma komyo_skin' : '',
      flags.needsMorph ? '#pragma komyo_morph' : '',
      (customAttrs.length > 0 || usedPackedCustomAttr || instanceColorSlot !== null) ? '#pragma komyo_custom_attrs' : '',
      usedInstAttrTex ? 'uniform highp sampler2D u_komyo_inst_attr_tex;' : '',
      usesInstMatrix ? 'uniform mat4 u_komyo_mesh_world;\nuniform mat4 u_komyo_mesh_world_inv;' : '',
      needsSkinFallbackHeader ? THREE_SHADER_CHUNKS.skinning_pars_vertex : '',
      `vec3 position; vec3 normal; vec2 uv; vec2 uv1; vec2 uv2; ${colorIsVec4 ? 'vec4' : 'vec3'} color;`,
      'mat4 modelMatrix; mat4 viewMatrix; mat4 projectionMatrix; mat4 modelViewMatrix; mat3 normalMatrix;',
      'vec3 cameraPosition; mat4 instanceMatrix; vec3 instanceColor; bool isOrthographic;',
      needsWorldPos ? 'out vec3 vKomyoWorldPos;' : '',
      customAttrDecls.join('\n'),
    ].filter(Boolean).join('\n');

    const uv1Expr = uv1Slot >= 0 ? `a_custom${uv1Slot}.xy` : 'a_uv';
    const uv2Expr = uv2Slot >= 0 ? `a_custom${uv2Slot}.xy` : uv1Expr;
    const matSetup = usesInstMatrix
      ? [
        '  viewMatrix = u_view; projectionMatrix = u_proj;',
        '  if (u_komyo_mesh_world[3].w > 0.5) { modelMatrix = u_komyo_mesh_world; instanceMatrix = u_komyo_mesh_world_inv * komyo_model_matrix(); normalMatrix = mat3(viewMatrix) * transpose(mat3(u_komyo_mesh_world_inv)); } else { modelMatrix = mat4(1.0); instanceMatrix = komyo_model_matrix(); normalMatrix = mat3(viewMatrix); }',
        '  modelViewMatrix = viewMatrix * modelMatrix;',
      ].join('\n')
      : [
        '  modelMatrix = komyo_model_matrix(); instanceMatrix = mat4(1.0);',
        '  viewMatrix = u_view; projectionMatrix = u_proj; modelViewMatrix = viewMatrix * modelMatrix;',
        '  normalMatrix = mat3(viewMatrix) * komyo_normal_matrix();',
      ].join('\n');
    const vsInit = [
      `  position = a_pos; normal = a_normal; uv = a_uv; uv1 = ${uv1Expr}; uv2 = ${uv2Expr}; color = ${colorIsVec4 ? 'a_color' : 'a_color.rgb'};`,
      matSetup,
      '  cameraPosition = u_eye.xyz; isOrthographic = (u_proj[3][3] > 0.5);',
      flags.needsSkin ? '  skinIndex = vec4(komyo_skin_index()); skinWeight = komyo_skin_weight();' : '',
      instanceColorExpr !== null
        ? `  instanceColor = ${instanceColorExpr};`
        : (instanceColorSlot !== null ? `  instanceColor = a_custom${instanceColorSlot}.rgb;` : '  instanceColor = vec3(1.0);'),
      needsWorldPos ? '  vKomyoWorldPos = (komyo_model_matrix() * vec4(a_pos, 1.0)).xyz;' : '',
      ...customAttrInits.map(s => `  ${s}`),
    ].filter(Boolean).join('\n');
    finalVs = `${vsHeader}\n${injectIntoGlslMain(vs, vsInit)}\n`;
  }

  const needsTonemapHelper = /\bkomyo_tonemap_rgb\b/.test(fs);
  const tonemapHelperGlsl = needsTonemapHelper ? /* glsl */ `
#ifndef KOMYO_TONEMAP_HELPER
#define KOMYO_TONEMAP_HELPER
vec3 komyo_tonemap_rgb(vec3 lin) {
  vec3 c = max(lin, vec3(0.0)) * (u_sky_color.w > 0.0 ? u_sky_color.w : 1.0);
  int tm = int(u_sun_dir.w + 0.5);
  if (tm == 4) return clamp(c, vec3(0.0), vec3(1.0));
  if (tm == 3) return c / (vec3(1.0) + c);
  if (tm == 2) {
    float x = min(c.r, min(c.g, c.b));
    float off = x < 0.08 ? x - 6.25 * x * x : 0.04;
    c -= off;
    float pk = max(c.r, max(c.g, c.b));
    if (pk < 0.8) return clamp(c, vec3(0.0), vec3(1.0));
    float np = 1.0 - 0.04 / (pk - 0.6);
    c *= np / pk;
    return clamp(mix(c, vec3(np), 1.0 - 1.0 / (0.15 * (pk - np) + 1.0)), vec3(0.0), vec3(1.0));
  }
  const mat3 ai = mat3(0.59719, 0.07600, 0.02840, 0.35458, 0.90834, 0.13383, 0.04823, 0.01566, 0.83777);
  const mat3 ao = mat3(1.60475, -0.10208, -0.00327, -0.53108, 1.10813, -0.07276, -0.07367, -0.00605, 1.07602);
  vec3 v = ai * (c / 0.6);
  return clamp(ao * ((v * (v + 0.0245786) - 0.000090537) / (v * (0.983729 * v + 0.4329510) + 0.238081)), vec3(0.0), vec3(1.0));
}
#endif` : '';
  const needsSrgbTransfer = /\bsRGBTransfer(?:EOTF|OETF)\b/.test(fs) && !/\bKOMYO_SRGB_TRANSFER\b/.test(fs);
  const srgbTransferGlsl = needsSrgbTransfer ? /* glsl */ `
#ifndef KOMYO_SRGB_TRANSFER
#define KOMYO_SRGB_TRANSFER
vec4 sRGBTransferEOTF(in vec4 v) {
  return vec4(mix(pow(max(v.rgb, vec3(0.0)) * 0.9478672986 + vec3(0.0521327014), vec3(2.4)), max(v.rgb, vec3(0.0)) * 0.0773993808, vec3(lessThanEqual(v.rgb, vec3(0.04045)))), v.a);
}
vec4 sRGBTransferOETF(in vec4 v) {
  return vec4(mix(pow(max(v.rgb, vec3(0.0)), vec3(0.41666)) * 1.055 - vec3(0.055), max(v.rgb, vec3(0.0)) * 12.92, vec3(lessThanEqual(v.rgb, vec3(0.0031308)))), v.a);
}
#endif` : '';

  const fsHeader = [
    '#version 300 es',
    HIGHP_PRECISION_BLOCK,
    definesBlock.trimEnd(),
    '#pragma komyo_frame',
    '#pragma komyo_lights',
    flags.needsShadow ? '#pragma komyo_shadow' : '',
    flags.needsIbl ? '#pragma komyo_ibl' : '',
    tonemapHelperGlsl.trim(),
    srgbTransferGlsl.trim(),
    'mat4 viewMatrix; vec3 cameraPosition; bool isOrthographic;',
    needsWorldPos ? 'in vec3 vKomyoWorldPos;' : '',
    fsOutDecls.trimEnd(),
  ].filter(Boolean).join('\n');

  const fsInit = [
    '  viewMatrix = u_view; cameraPosition = u_eye.xyz; isOrthographic = (u_proj[3][3] > 0.5);',
    flags.needsThreeLights ? '  komyo_init_three_lights();' : '',
  ].filter(Boolean).join('\n');

  return {
    glsl_vs: finalVs,
    glsl_fs: `${fsHeader}\n${injectIntoGlslMain(fs, fsInit)}\n`,
    customAttrs,
    supportsSkinning: flags.needsSkin,
    supportsMorph: flags.needsMorph,
    usesInstMatrix,
    usedInstAttrTex,
    translated: true,
  };
}

const THREE_OBC_VS_TEMPLATE = [
  '#include <common>',
  'void main() {',
  '#include <begin_vertex>',
  '#include <project_vertex>',
  '}',
].join('\n');

const THREE_OBC_FS_TEMPLATE = [
  '#include <common>',
  'void main() {',
  '#include <color_fragment>',
  '#include <roughnessmap_fragment>',
  '#include <lights_fragment_end>',
  '#include <dithering_fragment>',
  '}',
].join('\n');

const THREE_STD_VS_TEMPLATE = /* glsl */ `
#include <common>
#include <morphtarget_pars_vertex>
#include <skinning_pars_vertex>
#include <fog_pars_vertex>
uniform mat3 mapTransform;
uniform mat3 normalMapTransform;
varying vec2 vUv;
varying vec2 vMapUv;
varying vec2 vNormalMapUv;
varying vec2 vRoughnessMapUv;
varying vec2 vMetalnessMapUv;
varying vec2 vEmissiveMapUv;
varying vec2 vAoMapUv;
varying vec3 vNormal;
varying vec3 vViewPosition;
varying vec4 vColor;
void main() {
  #include <uv_vertex>
  vUv = uv;
  vMapUv = (mapTransform * vec3(uv, 1.0)).xy;
  vNormalMapUv = (normalMapTransform * vec3(uv, 1.0)).xy;
  vRoughnessMapUv = vMapUv;
  vMetalnessMapUv = vMapUv;
  vEmissiveMapUv = vMapUv;
  vAoMapUv = uv;
  #ifdef USE_COLOR_ALPHA
  vColor = color;
  #elif defined(USE_COLOR)
  vColor = vec4(color, 1.0);
  #else
  vColor = vec4(1.0);
  #endif
  #ifdef USE_INSTANCING_COLOR
  vColor.rgb *= instanceColor;
  #endif
  #include <beginnormal_vertex>
  #include <morphnormal_vertex>
  #include <skinbase_vertex>
  #include <skinnormal_vertex>
  #include <begin_vertex>
  #include <morphtarget_vertex>
  #include <skinning_vertex>
  #include <project_vertex>
  #include <worldpos_vertex>
  #include <fog_vertex>
  #include <shadowmap_vertex>
  vec3 _k_tn = normalMatrix * objectNormal;
  vNormal = dot(_k_tn, _k_tn) > 1e-10 ? normalize(_k_tn) : vec3(0.0, 0.0, 1.0);
  vViewPosition = -mvPosition.xyz;
}
`;

function buildThreeStdFsTemplate(modeOrIsMtoon) {
  const mode = typeof modeOrIsMtoon === 'string'
    ? modeOrIsMtoon
    : (modeOrIsMtoon ? 'mtoon' : 'physical');
  const isMtoon = mode === 'mtoon';
  const isBasic = mode === 'basic';
  const isToon = mode === 'toon';
  const isLambert = mode === 'lambert';
  return /* glsl */ `
${mode === 'physical' ? '#define KOMYO_PHYSICAL_TEMPLATE 1\n' : ''}#include <common>
#include <lights_pars_begin>
#include <shadowmap_pars_fragment>
#include <shadowmask_pars_fragment>
#include <envmap_common_pars_fragment>
#include <cube_uv_reflection_fragment>
#include <fog_pars_fragment>
${isToon ? '#include <gradientmap_pars_fragment>' : ''}
uniform vec3 diffuse;
uniform float opacity;
uniform float roughness;
uniform float metalness;
uniform vec3 emissive;
uniform float aoMapIntensity;
uniform float bumpScale;
#ifdef USE_MAP
uniform sampler2D map;
#endif
#if defined(USE_NORMALMAP) || defined(USE_NORMALMAP_TANGENTSPACE) || defined(USE_NORMALMAP_OBJECTSPACE)
uniform sampler2D normalMap;
uniform vec2 normalScale;
#endif
#ifdef USE_BUMPMAP
uniform sampler2D bumpMap;
#endif
#ifdef USE_ROUGHNESSMAP
uniform sampler2D roughnessMap;
#endif
#ifdef USE_METALNESSMAP
uniform sampler2D metalnessMap;
#endif
#ifdef USE_EMISSIVEMAP
uniform sampler2D emissiveMap;
#endif
#ifdef USE_AOMAP
uniform sampler2D aoMap;
#endif
varying vec2 vUv;
varying vec2 vMapUv;
varying vec2 vNormalMapUv;
varying vec2 vRoughnessMapUv;
varying vec2 vMetalnessMapUv;
varying vec2 vEmissiveMapUv;
varying vec2 vAoMapUv;
varying vec3 vNormal;
varying vec3 vViewPosition;
varying vec4 vColor;
mat3 komyo_cotangent_frame(vec3 N, vec3 p, vec2 uv) {
  vec3 dp1 = dFdx(p);
  vec3 dp2 = dFdy(p);
  vec2 duv1 = dFdx(uv);
  vec2 duv2 = dFdy(uv);
  vec3 dp2perp = cross(dp2, N);
  vec3 dp1perp = cross(N, dp1);
  vec3 T = dp2perp * duv1.x + dp1perp * duv2.x;
  vec3 B = dp2perp * duv1.y + dp1perp * duv2.y;
  float invmax = inversesqrt(max(dot(T, T), dot(B, B)) + 1e-10);
  return mat3(T * invmax, B * invmax, N);
}
vec2 komyo_DFGApprox(const in vec3 n, const in vec3 v, const in float rough) {
  float dotNV = clamp(dot(n, v), 0.0, 1.0);
  const vec4 c0 = vec4(-1.0, -0.0275, -0.572, 0.022);
  const vec4 c1 = vec4(1.0, 0.0425, 1.04, -0.04);
  vec4 r = rough * c0 + c1;
  float a004 = min(r.x * r.x, exp2(-9.28 * dotNV)) * r.x + r.y;
  return vec2(-1.04, 1.04) * a004 + r.zw;
}
float komyo_V_GGX_SmithCorrelated(const in float alpha, const in float dotNL, const in float dotNV) {
  float a2 = alpha * alpha;
  float gv = dotNL * sqrt(a2 + (1.0 - a2) * dotNV * dotNV);
  float gl = dotNV * sqrt(a2 + (1.0 - a2) * dotNL * dotNL);
  return 0.5 / max(gv + gl, 1e-6);
}
float komyo_D_GGX(const in float alpha, const in float dotNH) {
  float a2 = alpha * alpha;
  float denom = dotNH * dotNH * (a2 - 1.0) + 1.0;
  return RECIPROCAL_PI * a2 / max(denom * denom, 1e-6);
}
void main() {
  #include <clipping_planes_fragment>
  vec2 uv = vMapUv;
  vec4 diffuseColor = vec4( diffuse, opacity );
  #include <map_fragment>
  #include <color_fragment>
  #include <alphatest_fragment>
  #include <roughnessmap_fragment>
  #include <metalnessmap_fragment>
  float faceDirection = gl_FrontFacing ? 1.0 : -1.0;
  vec3 normal = (dot(vNormal, vNormal) > 1e-8 ? normalize(vNormal) : normalize(cross(dFdx(-vViewPosition), dFdy(-vViewPosition)) + vec3(0.0, 0.0, 1e-6))) * faceDirection;
  mat3 tbn = komyo_cotangent_frame(normal, -vViewPosition, vNormalMapUv);
  #include <normal_fragment_maps>
  #include <emissivemap_fragment>
  vec3 V = normalize(vViewPosition + vec3(1e-5));
  vec3 geometryPosition = -vViewPosition;
  vec3 normalWorld = normalize(transpose(mat3(viewMatrix)) * normal + vec3(1e-6));
  vec3 viewWorld = normalize(transpose(mat3(viewMatrix)) * V + vec3(1e-6));
  float shadowVis = receiveShadow
    ? komyo_shadow_factor(vKomyoWorldPos + normalWorld * u_komyo_shadow_cfg.y)
    : 1.0;
  ReflectedLight reflectedLight = ReflectedLight(vec3(0.0), vec3(0.0), vec3(0.0), vec3(0.0));
  vec3 irradiance = getAmbientLightIrradiance(ambientLightColor);
  for (int hi = 0; hi < 2; hi++) {
    irradiance += getHemisphereLightIrradiance(hemisphereLights[hi], normal);
  }
  ${isBasic ? `// -- Three.js MeshBasicMaterial (unlit)
  #include <aomap_fragment>
  vec3 outgoingLight = diffuseColor.rgb;` : isMtoon ? `// -- MToon: lighting
  IncidentLight dl0;
  getDirectionalLightInfo(directionalLights[0], dl0);
  float nl = dot(normal, dl0.direction) * 0.5 + 0.5;
  reflectedLight.directDiffuse = diffuseColor.rgb * dl0.color * RECIPROCAL_PI * mix(0.45, 1.0, smoothstep(0.35, 0.65, nl) * shadowVis);
  reflectedLight.indirectDiffuse = diffuseColor.rgb * irradiance * RECIPROCAL_PI;
  vec3 col = reflectedLight.directDiffuse + reflectedLight.indirectDiffuse;
  // -- MToon: rim lighting
  float rimMix = 0.0;
  vec3 rim = vec3(0.0);
  col += rimMix * rim;
  vec3 outgoingLight = col + totalEmissiveRadiance;` : isToon ? `// -- Three.js MeshToonMaterial
  IncidentLight directLight;
  for (int di = 0; di < 4; di++) {
    getDirectionalLightInfo(directionalLights[di], directLight);
    if (directLight.visible) {
      float sh = (di == 0 && u_komyo_lights[3].w > 0.5) ? shadowVis : 1.0;
      reflectedLight.directDiffuse += getGradientIrradiance(normal, directLight.direction) * directLight.color * sh * BRDF_Lambert(diffuseColor.rgb);
    }
  }
  for (int pi = 0; pi < 4; pi++) {
    getPointLightInfo(pointLights[pi], geometryPosition, directLight);
    if (directLight.visible) {
      reflectedLight.directDiffuse += getGradientIrradiance(normal, directLight.direction) * directLight.color * BRDF_Lambert(diffuseColor.rgb);
    }
  }
  for (int si = 0; si < 2; si++) {
    getSpotLightInfo(spotLights[si], geometryPosition, directLight);
    if (directLight.visible) {
      reflectedLight.directDiffuse += getGradientIrradiance(normal, directLight.direction) * directLight.color * BRDF_Lambert(diffuseColor.rgb);
    }
  }
  reflectedLight.indirectDiffuse += irradiance * BRDF_Lambert(diffuseColor.rgb);
  #include <aomap_fragment>
  vec3 outgoingLight = reflectedLight.directDiffuse + reflectedLight.indirectDiffuse + totalEmissiveRadiance;` : isLambert ? `// -- Three.js MeshLambertMaterial
  IncidentLight directLight;
  for (int di = 0; di < 4; di++) {
    getDirectionalLightInfo(directionalLights[di], directLight);
    if (directLight.visible) {
      float sh = (di == 0 && u_komyo_lights[3].w > 0.5) ? shadowVis : 1.0;
      float dotNL = clamp(dot(normal, directLight.direction), 0.0, 1.0);
      reflectedLight.directDiffuse += dotNL * directLight.color * sh * BRDF_Lambert(diffuseColor.rgb);
    }
  }
  for (int pi = 0; pi < 4; pi++) {
    getPointLightInfo(pointLights[pi], geometryPosition, directLight);
    if (directLight.visible) {
      float dotNL = clamp(dot(normal, directLight.direction), 0.0, 1.0);
      reflectedLight.directDiffuse += dotNL * directLight.color * BRDF_Lambert(diffuseColor.rgb);
    }
  }
  for (int si = 0; si < 2; si++) {
    getSpotLightInfo(spotLights[si], geometryPosition, directLight);
    if (directLight.visible) {
      float dotNL = clamp(dot(normal, directLight.direction), 0.0, 1.0);
      reflectedLight.directDiffuse += dotNL * directLight.color * BRDF_Lambert(diffuseColor.rgb);
    }
  }
  reflectedLight.indirectDiffuse += irradiance * BRDF_Lambert(diffuseColor.rgb);
  #include <aomap_fragment>
  vec3 outgoingLight = reflectedLight.directDiffuse + reflectedLight.indirectDiffuse + totalEmissiveRadiance;` : `// -- Three.js MeshStandardMaterial / MeshPhysicalMaterial (GGX + DFG multiscattering)
  vec3 cDiff = diffuseColor.rgb * (1.0 - metalnessFactor);
  vec3 f0 = mix(vec3(0.04), diffuseColor.rgb, metalnessFactor);
  float alphaR = max(roughnessFactor * roughnessFactor, 0.002);
  float dotNV = clamp(dot(normal, V), 0.0, 1.0);
  IncidentLight directLight;
  for (int di = 0; di < 4; di++) {
    getDirectionalLightInfo(directionalLights[di], directLight);
    if (directLight.visible) {
      float sh = (di == 0 && u_komyo_lights[3].w > 0.5) ? shadowVis : 1.0;
      float dotNL = clamp(dot(normal, directLight.direction), 0.0, 1.0);
      vec3 irr = dotNL * directLight.color * sh;
      vec3 H = normalize(directLight.direction + V);
      float dotNH = clamp(dot(normal, H), 0.0, 1.0);
      float dotVH = clamp(dot(V, H), 0.0, 1.0);
      vec3 F = F_Schlick(f0, 1.0, dotVH);
      float Vis = komyo_V_GGX_SmithCorrelated(alphaR, dotNL, dotNV);
      float D = komyo_D_GGX(alphaR, dotNH);
      reflectedLight.directDiffuse += irr * BRDF_Lambert(cDiff);
      reflectedLight.directSpecular += irr * F * (Vis * D);
    }
  }
  for (int pi = 0; pi < 4; pi++) {
    getPointLightInfo(pointLights[pi], geometryPosition, directLight);
    if (directLight.visible) {
      float dotNL = clamp(dot(normal, directLight.direction), 0.0, 1.0);
      vec3 irr = dotNL * directLight.color;
      vec3 H = normalize(directLight.direction + V);
      float dotNH = clamp(dot(normal, H), 0.0, 1.0);
      float dotVH = clamp(dot(V, H), 0.0, 1.0);
      vec3 F = F_Schlick(f0, 1.0, dotVH);
      float Vis = komyo_V_GGX_SmithCorrelated(alphaR, dotNL, dotNV);
      float D = komyo_D_GGX(alphaR, dotNH);
      reflectedLight.directDiffuse += irr * BRDF_Lambert(cDiff);
      reflectedLight.directSpecular += irr * F * (Vis * D);
    }
  }
  for (int si = 0; si < 2; si++) {
    getSpotLightInfo(spotLights[si], geometryPosition, directLight);
    if (directLight.visible) {
      float dotNL = clamp(dot(normal, directLight.direction), 0.0, 1.0);
      vec3 irr = dotNL * directLight.color;
      vec3 H = normalize(directLight.direction + V);
      float dotNH = clamp(dot(normal, H), 0.0, 1.0);
      float dotVH = clamp(dot(V, H), 0.0, 1.0);
      vec3 F = F_Schlick(f0, 1.0, dotVH);
      float Vis = komyo_V_GGX_SmithCorrelated(alphaR, dotNL, dotNV);
      float D = komyo_D_GGX(alphaR, dotNH);
      reflectedLight.directDiffuse += irr * BRDF_Lambert(cDiff);
      reflectedLight.directSpecular += irr * F * (Vis * D);
    }
  }
  #include <lights_fragment_maps>
  vec2 fab = komyo_DFGApprox(normal, V, roughnessFactor);
  vec3 FssEss = f0 * fab.x + fab.y;
  float Ess = fab.x + fab.y;
  float Ems = 1.0 - Ess;
  vec3 Favg = f0 + (1.0 - f0) * 0.047619;
  vec3 FmsEms = (FssEss * Favg / max(vec3(1.0) - Ems * Favg, vec3(1e-4))) * Ems;
  vec3 kD = cDiff * max(vec3(1.0) - FssEss - FmsEms, vec3(0.0));
  reflectedLight.indirectDiffuse += irradiance * BRDF_Lambert(cDiff);
  reflectedLight.indirectDiffuse += komyoIblIrradiance * RECIPROCAL_PI * kD;
  reflectedLight.indirectSpecular += komyoIblRadiance * FssEss + komyoIblIrradiance * RECIPROCAL_PI * FmsEms;
  #include <aomap_fragment>
  vec3 outgoingLight = reflectedLight.directDiffuse + reflectedLight.directSpecular + reflectedLight.indirectDiffuse + reflectedLight.indirectSpecular + totalEmissiveRadiance;`}
  #include <lights_fragment_end>
  ${isMtoon ? 'gl_FragColor = vec4( col, diffuseColor.a );' : '#include <opaque_fragment>'}
  #include <tonemapping_fragment>
  #include <colorspace_fragment>
  #include <fog_fragment>
  #include <premultiplied_alpha_fragment>
  #include <dithering_fragment>
}
`;
}

function extractAnchorDelta(modified, anchor, beforeAnchor, afterAnchor) {
  if (typeof modified !== 'string') return '';
  const lo = beforeAnchor ? modified.indexOf(beforeAnchor) : 0;
  const hi = afterAnchor ? modified.indexOf(afterAnchor, Math.max(0, lo)) : modified.length;
  if (lo < 0 || hi < 0 || hi <= lo) return '';
  let chunk = modified.slice(lo + (beforeAnchor ? beforeAnchor.length : 0), hi);
  chunk = chunk.replace(anchor, '').trim();
  return chunk;
}

const THREE_OBC_IDENT_RE = /\b(diffuseColor|outgoingLight|reflectedLight|roughnessFactor|metalnessFactor|totalEmissiveRadiance|transformed|objectNormal|mvPosition|worldPosition|vMapUv|vNormalMapUv|vViewPosition|gl_FragColor|viewMatrix|modelMatrix|modelViewMatrix|projectionMatrix|normalMatrix|cameraPosition|texture2D|textureGrad|sRGBTransferEOTF|col|normalMap|normalScale|tbn|faceDirection)\b/;
const KOMYO_HOOK_IDENT_RE = /\b(albedo|lit|rough|metal|out_rgb|world_pos)\b/;

function textureUvMat3(tex) {
  if (!tex) return { isMatrix3: true, elements: [1, 0, 0, 0, 1, 0, 0, 0, 1] };
  if (typeof tex.updateMatrix === 'function') tex.updateMatrix();
  const el = tex.matrix?.elements;
  if (el && el.length >= 9) return { isMatrix3: true, elements: Array.from(el) };
  return { isMatrix3: true, elements: [1, 0, 0, 0, 1, 0, 0, 0, 1] };
}

function captureOnBeforeCompile(source, meshCtx, forceBuiltinKind = null) {
  const hasObc = Object.hasOwn(source, 'onBeforeCompile') && typeof source.onBeforeCompile === 'function';
  if (!hasObc && !forceBuiltinKind) {
    return null;
  }
  const isMtoon = Boolean(extractMToon(source) || source.isMToonMaterial || source.type === 'MToonMaterial');
  const matKind = forceBuiltinKind || (isMtoon ? 'mtoon' : (source.isMeshBasicMaterial ? 'basic' : (source.isMeshToonMaterial ? 'toon' : (source.isMeshLambertMaterial ? 'lambert' : 'physical'))));
  const fullVsTpl = THREE_STD_VS_TEMPLATE;
  const fullFsTpl = buildThreeStdFsTemplate(matKind);
  const fullUniforms = {
    diffuse: { value: source.color ? { isColor: true, r: source.color.r, g: source.color.g, b: source.color.b } : { isColor: true, r: 1, g: 1, b: 1 } },
    opacity: { value: Number.isFinite(source.opacity) ? source.opacity : 1 },
    roughness: { value: Number.isFinite(source.roughness) ? source.roughness : 1 },
    metalness: { value: Number.isFinite(source.metalness) ? source.metalness : 0 },
    emissive: {
      value: {
        isColor: true,
        r: (source.emissive?.r ?? 0) * (source.emissiveIntensity ?? 1),
        g: (source.emissive?.g ?? 0) * (source.emissiveIntensity ?? 1),
        b: (source.emissive?.b ?? 0) * (source.emissiveIntensity ?? 1),
      },
    },
    envMapIntensity: { value: Number.isFinite(source.envMapIntensity) ? source.envMapIntensity : 1 },
    aoMapIntensity: { value: Number.isFinite(source.aoMapIntensity) ? source.aoMapIntensity : 1 },
    bumpScale: { value: Number.isFinite(source.bumpScale) ? source.bumpScale : 1 },
    mapTransform: { value: textureUvMat3(source.map) },
    normalMapTransform: { value: textureUvMat3(source.normalMap || source.bumpMap || source.map) },
  };
  if (source.map) fullUniforms.map = { value: source.map };
  if (source.normalMap) {
    fullUniforms.normalMap = { value: source.normalMap };
    fullUniforms.normalScale = { value: source.normalScale || { x: 1, y: 1 } };
  }
  if (source.bumpMap) fullUniforms.bumpMap = { value: source.bumpMap };
  if (source.roughnessMap) fullUniforms.roughnessMap = { value: source.roughnessMap };
  if (source.metalnessMap) fullUniforms.metalnessMap = { value: source.metalnessMap };
  if (source.emissiveMap) fullUniforms.emissiveMap = { value: source.emissiveMap };
  if (source.aoMap) fullUniforms.aoMap = { value: source.aoMap };
  if (source.gradientMap) fullUniforms.gradientMap = { value: source.gradientMap };

  // Invoke source.onBeforeCompile ONCE (zero double side-effects!).
  if (source.isShaderMaterial && hasObc) {
    const shaderObj = {
      uniforms: { ...(source.uniforms || {}) },
      vertexShader: typeof source.vertexShader === 'string' ? source.vertexShader : '',
      fragmentShader: typeof source.fragmentShader === 'string' ? source.fragmentShader : '',
    };
    try {
      source.onBeforeCompile(shaderObj, { capabilities: { isWebGL2: true } });
    } catch {
      return null;
    }
    const srcCombined = `${shaderObj.vertexShader}\n${shaderObj.fragmentShader}`;
    const hasDef = name => new RegExp(`^\\s*#\\s*define\\s+${name}\\b`, 'm').test(srcCombined);
    const defines = {};
    if (source.defines && typeof source.defines === 'object') {
      for (const [k, v] of Object.entries(source.defines)) {
        if (!hasDef(k)) defines[k] = v;
      }
    }
    if (source.map && !defines.USE_MAP && !hasDef('USE_MAP')) defines.USE_MAP = true;
    if (source.normalMap && !defines.USE_NORMALMAP && !hasDef('USE_NORMALMAP')) {
      defines.USE_NORMALMAP = true;
      const nKey = source.normalMapType === 1 ? 'USE_NORMALMAP_OBJECTSPACE' : 'USE_NORMALMAP_TANGENTSPACE';
      if (!defines[nKey] && !hasDef(nKey)) defines[nKey] = true;
    }
    if (source.emissiveMap && !defines.USE_EMISSIVEMAP && !hasDef('USE_EMISSIVEMAP')) defines.USE_EMISSIVEMAP = true;
    if (source.vertexColors && !defines.USE_COLOR && !hasDef('USE_COLOR')) defines.USE_COLOR = true;
    if (source.alphaTest > 0 && !defines.ALPHATEST && !hasDef('ALPHATEST')) defines.ALPHATEST = source.alphaTest;
    if (source.side === 2 && !defines.DOUBLE_SIDED && !hasDef('DOUBLE_SIDED')) defines.DOUBLE_SIDED = true;
    const translated = translateThreeShaderToKomyo(shaderObj.vertexShader, shaderObj.fragmentShader, {
      defines,
      toneMapped: source.toneMapped !== false,
      colorItemSize: meshCtx?.colorItemSize ?? 3,
      customAttrs: meshCtx?.customAttrs || [],
      customAttrExprs: meshCtx?.customAttrExprs || null,
      instAttrTex: Boolean(meshCtx?.instAttrTexSpec),
      instanceColorSlot: meshCtx?.instanceColorSlot ?? null,
      instanceColorExpr: meshCtx?.instanceColorExpr || null,
      isInstanced: Boolean(meshCtx?.isInstanced),
      supportsSkinning: Boolean(meshCtx?.supportsSkinning),
      supportsMorph: Boolean(meshCtx?.supportsMorph),
      needsShadow: Boolean(source.lights),
      needsIbl: Boolean(source.lights),
    });
    return {
      fullGlsl: translated,
      uniforms: shaderObj.uniforms,
    };
  }
  const shaderFull = {
    uniforms: { ...fullUniforms },
    vertexShader: fullVsTpl,
    fragmentShader: fullFsTpl,
  };
  if (hasObc) {
    try {
      source.onBeforeCompile(shaderFull, { capabilities: { isWebGL2: true } });
    } catch {
      if (!forceBuiltinKind) return null;
    }
  }
  const vsFullChanged = shaderFull.vertexShader !== fullVsTpl;
  const fsFullChanged = shaderFull.fragmentShader !== fullFsTpl;
  const addedUniformKeys = Object.keys(shaderFull.uniforms || {}).filter(k => !(k in fullUniforms));
  if (!forceBuiltinKind && !vsFullChanged && !fsFullChanged && addedUniformKeys.length === 0) return null;

  // Detect lightweight Komyo-hook-native patches (e.g. `lit += ...` or `albedo *= ...`)
  // directly from the single shaderFull diff without calling onBeforeCompile a second time.
  const addedUniformsOnly = {};
  for (const k of addedUniformKeys) addedUniformsOnly[k] = shaderFull.uniforms[k];
  const diffLines = (tpl, mod) => {
    const base = new Set(tpl.split('\n').map(l => l.trim()));
    return mod.split('\n').map(l => l.trim()).filter(l => l && !base.has(l)).join('\n');
  };
  const vsDelta = vsFullChanged ? diffLines(fullVsTpl, shaderFull.vertexShader) : '';
  const fsDelta = fsFullChanged ? diffLines(fullFsTpl, shaderFull.fragmentShader) : '';
  const combinedDelta = `${vsDelta}\n${fsDelta}`;
  if (!forceBuiltinKind && KOMYO_HOOK_IDENT_RE.test(combinedDelta) && !THREE_OBC_IDENT_RE.test(combinedDelta)) {
    const vs = shaderFull.vertexShader;
    const fs = shaderFull.fragmentShader;
    const vertex_pars = diffLines(fullVsTpl.split('void main()')[0], vs.split('void main()')[0]);
    const vBegin = extractAnchorDelta(vs, '#include <begin_vertex>', '#include <skinnormal_vertex>', '#include <morphtarget_vertex>');
    const vProj = extractAnchorDelta(vs, '#include <project_vertex>', '#include <skinning_vertex>', '#include <worldpos_vertex>');
    const vertex_transform = [vBegin, vProj].filter(Boolean).join('\n');
    const fragment_pars = diffLines(fullFsTpl.split('void main()')[0], fs.split('void main()')[0]);
    const fColor = extractAnchorDelta(fs, '#include <color_fragment>', '#include <map_fragment>', '#include <alphatest_fragment>');
    const fRough = extractAnchorDelta(fs, '#include <roughnessmap_fragment>', '#include <alphatest_fragment>', '#include <metalnessmap_fragment>');
    const fragment_surface = [fColor, fRough].filter(Boolean).join('\n');
    const fragment_lighting = extractAnchorDelta(fs, '#include <lights_fragment_end>', 'outgoingLight =', isMtoon ? 'gl_FragColor =' : '#include <opaque_fragment>');
    const fragment_output = extractAnchorDelta(fs, '#include <dithering_fragment>', '#include <premultiplied_alpha_fragment>', '}');
    return {
      hooks: {
        vertex_pars,
        vertex_transform,
        fragment_pars,
        fragment_surface,
        fragment_lighting,
        fragment_output,
      },
      uniforms: addedUniformsOnly,
    };
  }

  // Full Three.js onBeforeCompile / Toon / Lambert shader -> translate directly to complete GLSL ES 3.00!
  const defines = { ...(source.defines || {}) };
  if (source.map) defines.USE_MAP = true;
  if (source.normalMap) {
    defines.USE_NORMALMAP = true;
    defines[source.normalMapType === 1 ? 'USE_NORMALMAP_OBJECTSPACE' : 'USE_NORMALMAP_TANGENTSPACE'] = true;
  } else if (source.bumpMap) {
    defines.USE_BUMPMAP = true;
  }
  if (source.roughnessMap) defines.USE_ROUGHNESSMAP = true;
  if (source.metalnessMap) defines.USE_METALNESSMAP = true;
  if (source.emissiveMap) defines.USE_EMISSIVEMAP = true;
  if (source.aoMap) defines.USE_AOMAP = true;
  if (source.gradientMap) defines.USE_GRADIENTMAP = true;
  if (source.vertexColors) defines.USE_COLOR = true;
  if (source.alphaTest > 0) defines.ALPHATEST = source.alphaTest;
  if (source.side === 2) defines.DOUBLE_SIDED = true;
  const translated = translateThreeShaderToKomyo(shaderFull.vertexShader, shaderFull.fragmentShader, {
    defines,
    toneMapped: source.toneMapped !== false,
    colorItemSize: meshCtx?.colorItemSize ?? 3,
    customAttrs: meshCtx?.customAttrs || [],
    customAttrExprs: meshCtx?.customAttrExprs || null,
    instAttrTex: Boolean(meshCtx?.instAttrTexSpec),
    instanceColorSlot: meshCtx?.instanceColorSlot ?? null,
    instanceColorExpr: meshCtx?.instanceColorExpr || null,
    isInstanced: Boolean(meshCtx?.isInstanced),
    supportsSkinning: Boolean(meshCtx?.supportsSkinning),
    supportsMorph: Boolean(meshCtx?.supportsMorph),
    needsShadow: matKind !== 'basic',
    needsIbl: matKind === 'physical' || matKind === 'mtoon',
  });
  return {
    fullGlsl: translated,
    uniforms: shaderFull.uniforms,
    liveMatProps: true,
  };
}

function materials(description, images, warn, canPhysical, rawShaders, recyclePool = null) {
  // Material identity is intentional. Equal factors do not imply shared edits.
  const handles = new Map();
  const obcCache = new WeakMap();
  const recycledMatIds = new Set();
  const watchedDispose = new WeakSet();
  function material(source, tint, i, meshCtx) {
    const r = tint?.getX(i) ?? 1, g = tint?.getY(i) ?? 1, b = tint?.getZ(i) ?? 1;
    const depthMat = meshCtx?.customDepthMaterial || source.customDepthMaterial || null;
    const hasKomyoHooks = Boolean(source.userData?.komyoHooks && typeof source.userData.komyoHooks === 'object');
    let obcCaptured = null;
    const builtinShaderKind = source.isMeshToonMaterial ? 'toon' : (source.isMeshLambertMaterial ? 'lambert' : null);
    if (!hasKomyoHooks && rawShaders && (Object.hasOwn(source, 'onBeforeCompile') || builtinShaderKind)) {
      const obcKey = `${meshCtx?.supportsSkinning ? 'S' : ''}${meshCtx?.supportsMorph ? 'M' : ''}${meshCtx?.isInstanced ? 'I' : ''}${meshCtx?.instAttrTexSpec ? `T${meshCtx.instAttrTexSpec.id}` : ''}${meshCtx?.instanceColorSlot !== null && meshCtx?.instanceColorSlot !== undefined ? `C${meshCtx.instanceColorSlot}` : ''}`;
      let byCtx = obcCache.get(source);
      if (byCtx && byCtx.has(obcKey)) {
        obcCaptured = byCtx.get(obcKey);
      } else {
        obcCaptured = captureOnBeforeCompile(source, meshCtx, builtinShaderKind);
        if (!byCtx) {
          byCtx = new Map();
          obcCache.set(source, byCtx);
        }
        byCtx.set(obcKey, obcCaptured);
      }
    }
    const instColorSlot = meshCtx?.instanceColorSlot ?? null;
    const instAttrTexSpec = meshCtx?.instAttrTexSpec || null;
    const rawSlot = (rawShaders && (source.isShaderMaterial || hasKomyoHooks || obcCaptured || instColorSlot !== null || instAttrTexSpec !== null))
      ? rawShaders.register(source, { ...meshCtx, obcCaptured })
      : null;
    const depthSlot = (rawShaders && depthMat?.isShaderMaterial)
      ? rawShaders.register(depthMat, meshCtx)
      : null;
    const tintKey = tint ? [r, g, b].join(',') : '';
    const instColKey = (instColorSlot !== null ? `#ic${instColorSlot}` : '') + (instAttrTexSpec ? `#it${instAttrTexSpec.id}` : '');
    const recvKey = (rawSlot !== null && meshCtx?.receiveShadow === false) ? '#nr' : '';
    const key = (depthSlot !== null ? `${tintKey}#d${depthSlot}` : tintKey) + instColKey + recvKey;
    if (!handles.has(source)) handles.set(source, new Map());
    const variants = handles.get(source);
    if (variants.has(key)) return variants.get(key);
    const mtoon = extractMToon(source);
    if (source.isShaderMaterial || hasKomyoHooks || obcCaptured) {
      if (!rawShaders) {
        warn('Custom shader hooks and node materials are skipped. Only standard material fields are read.');
      }
    } else if (Object.hasOwn(source, 'onBeforeCompile') || source.isNodeMaterial) {
      warn('Custom shader hooks and node materials are skipped. Only standard material fields are read.');
    } else if (!source.isMeshStandardMaterial && !source.isMeshBasicMaterial && !source.isMeshToonMaterial && !source.isMeshLambertMaterial && !mtoon) {
      warn('Non-standard materials are approximated with metallic/roughness shading.');
    }
    const occTex = source.aoMap || source.occlusionMap || null;
    if (!canPhysical) {
      if (source.clearcoat || source.transmission || source.sheen || source.iridescence || source.anisotropy ||
          occTex || source.envMap) {
        warn('Extra physical layers, environment and occlusion maps are ignored.');
      }
    }
    if (source.normalScale && source.normalScale.x !== source.normalScale.y) {
      warn('The X normal scale is applied to both axes.');
    }
    const baseMap = source.alphaMap
      ? images.packBaseAlpha(source.map, source.alphaMap)
      : images.reference(source.map);
    const normalMap = source.normalMap
      ? images.reference(source.normalMap)
      : (source.bumpMap ? images.packBumpToNormal(source.bumpMap, source.bumpScale ?? 1) : null);
    const rough = source.roughnessMap, metal = source.metalnessMap;
    let mrMap = null;
    if (rough && metal && rough !== metal) {
      mrMap = images.packRoughMetal(rough, metal);
    } else if (rough === metal) {
      mrMap = images.reference(rough);
    } else if (rough) {
      mrMap = images.reference(rough, 'roughness');
    } else if (metal) {
      mrMap = images.reference(metal, 'metallic');
    }
    const emissiveMap = images.reference(source.emissiveMap);
    const color = source.color, intensity = source.emissiveIntensity ?? 1;
    const cullMode = threeCullMode(source.side);
    const blendMode = threeBlendMode(source);
    const isBlended = blendMode !== 'opaque';
    const record = {
      name: source.name || '',
      base_color: [(color?.r ?? 1) * r, (color?.g ?? 1) * g, (color?.b ?? 1) * b, source.opacity ?? 1],
      metallic: source.metalness ?? 0,
      roughness: source.roughness ?? 1,
      emissive: ['r', 'g', 'b'].map(k => (source.emissive?.[k] ?? 0) * intensity),
      base_map: baseMap,
      normal_map: normalMap,
      mr_map: mrMap,
      emissive_map: emissiveMap,
      normal_scale: source.normalScale?.x ?? 1,
      alpha_cutoff: source.alphaTest || 0,
      blend: isBlended,
      double_sided: source.side === 2,
      unlit: Boolean(source.isMeshBasicMaterial),
      cull_mode: cullMode,
      blend_mode: blendMode,
      depth_test: typeof source.depthTest === 'boolean' ? source.depthTest : true,
      depth_func: threeDepthFunc(source.depthFunc),
      render_order: Number.isFinite(source.renderOrder) ? clampI32(source.renderOrder) : 0,
    };
    if (typeof source.depthWrite === 'boolean' && (isBlended || source.depthWrite === false)) {
      record.depth_write = source.depthWrite;
    }
    if (source.colorWrite === false) {
      record.color_write = false;
    }
    if (source.alphaToCoverage) {
      record.alpha_to_coverage = true;
    }
    if (source.stencilWrite) {
      record.stencil = {
        func: threeStencilFunc(source.stencilFunc),
        reference: Math.max(0, Math.min(255, Math.floor(source.stencilRef || 0))),
        read_mask: (source.stencilFuncMask ?? 0xff) & 0xff,
        write_mask: (source.stencilWriteMask ?? 0xff) & 0xff,
        fail_op: threeStencilOp(source.stencilFail),
        zfail_op: threeStencilOp(source.stencilZFail),
        zpass_op: threeStencilOp(source.stencilZPass),
      };
    }
    if (source.polygonOffset) {
      record.polygon_offset = [
        finiteOr(source.polygonOffsetFactor, 0),
        finiteOr(source.polygonOffsetUnits, 0),
      ];
    }
    if (rawSlot !== null) record.raw_shader = rawSlot;
    if (depthSlot !== null) record.custom_depth_shader = depthSlot;
    if (mtoon) record.mtoon = mtoon;
    if (canPhysical) {
      if (occTex) {
        const occRef = images.reference(occTex);
        if (occRef) record.occlusion = occRef;
      }
      record.occlusion_strength = clamp(source.aoMapIntensity ?? source.occlusionStrength ?? 1, 0, 1);
      const clearcoat = clamp(source.clearcoat ?? 0, 0, 1);
      const sc = source.sheenColor;
      const sheenAmt = source.sheen !== undefined ? clamp(source.sheen, 0, 1) : (sc ? 1 : 0);
      const sheenColor = sheenAmt > 0
        ? [
          Math.max(0, sc?.r ?? 1) * sheenAmt,
          Math.max(0, sc?.g ?? 1) * sheenAmt,
          Math.max(0, sc?.b ?? 1) * sheenAmt,
        ]
        : [0, 0, 0];
      const transmission = clamp(source.transmission ?? 0, 0, 1);
      const iridescence = clamp(source.iridescence ?? 0, 0, 1);
      const ior = clamp(source.ior ?? 1.5, 1, 2.5);
      const anisotropy = clamp(source.anisotropy ?? 0, 0, 1);
      const anisotropyRotation = Number.isFinite(source.anisotropyRotation) ? source.anisotropyRotation : 0;
      const specularIntensity = clamp(source.specularIntensity ?? 1, 0, 2);
      const spc = source.specularColor;
      const specularColor = spc
        ? [Math.max(0, spc.r ?? 1), Math.max(0, spc.g ?? 1), Math.max(0, spc.b ?? 1)]
        : [1, 1, 1];
      const thickness = Math.max(0, Number.isFinite(source.thickness) ? source.thickness : 0);
      const ac = source.attenuationColor;
      const attenuationColor = ac
        ? [clamp(ac.r ?? 1, 0, 1), clamp(ac.g ?? 1, 0, 1), clamp(ac.b ?? 1, 0, 1)]
        : [1, 1, 1];
      const attDist = Number.isFinite(source.attenuationDistance) && source.attenuationDistance > 0
        ? source.attenuationDistance
        : 0;
      record.clearcoat = clearcoat;
      record.clearcoat_roughness = clamp(source.clearcoatRoughness ?? 0.1, 0.04, 1);
      record.sheen_color = sheenColor;
      record.sheen_roughness = clamp(source.sheenRoughness ?? 0.5, 0.04, 1);
      record.transmission = transmission;
      record.ior = ior;
      record.iridescence = iridescence;
      record.anisotropy = anisotropy;
      record.anisotropy_rotation = anisotropyRotation;
      record.specular_intensity = specularIntensity;
      record.specular_color = specularColor;
      record.thickness = thickness;
      record.attenuation_color = attenuationColor;
      record.attenuation_distance = attDist;
    }
    let id;
    if (recyclePool && recyclePool.isUploaded() && recyclePool.freeIds.length > 0) {
      id = recyclePool.freeIds.pop();
      description.materials[id] = record;
      recycledMatIds.add(id);
      recyclePool.onReuse(id, record);
    } else {
      id = description.materials.push(record) - 1;
    }
    variants.set(key, id);
    if (recyclePool && typeof source.addEventListener === 'function' && !watchedDispose.has(source)) {
      watchedDispose.add(source);
      const onEvict = () => material.evict(source);
      if (typeof recyclePool.onDispose === 'function') recyclePool.onDispose(source, onEvict);
      else source.addEventListener('dispose', onEvict);
    }
    return id;
  }
  material.evict = source => {
    const variants = handles.get(source);
    if (variants && recyclePool) {
      for (const matId of variants.values()) {
        if (Number.isInteger(matId) && !recyclePool.freeIds.includes(matId)) {
          recyclePool.freeIds.push(matId);
        }
      }
    }
    handles.delete(source);
    obcCache.delete(source);
  };
  material.takeRecycled = id => recycledMatIds.delete(id);
  return material;
}

function applyDisplacementMap(vertices, sourceLen, dispMat, warn) {
  if (!dispMat?.displacementMap) return;
  const scale = Number.isFinite(dispMat.displacementScale) ? dispMat.displacementScale : 1;
  const bias = Number.isFinite(dispMat.displacementBias) ? dispMat.displacementBias : 0;
  if (scale === 0 && bias === 0) return;
  let img;
  try {
    img = pixels(dispMat.displacementMap);
    if (img.ktx2) return;
  } catch (error) {
    warn('Skipped displacementMap. ' + error.message);
    return;
  }
  const { width: w, height: h, rgba } = img;
  for (let i = 0; i < sourceLen; i++) {
    const o = i * STRIDE;
    const nx = vertices[o + 3], ny = vertices[o + 4], nz = vertices[o + 5];
    const u = ((vertices[o + 6] % 1) + 1) % 1;
    const v = ((vertices[o + 7] % 1) + 1) % 1;
    const x = Math.min(w - 1, Math.floor(u * w));
    const y = Math.min(h - 1, Math.floor(v * h));
    const sample = rgba[(y * w + x) * 4] / 255.0;
    const d = sample * scale + bias;
    vertices[o] += nx * d;
    vertices[o + 1] += ny * d;
    vertices[o + 2] += nz * d;
  }
}

function primitive(mesh, start, count, colors, animated, warn, dispMat = null, preserveAllVerts = false) {
  const { attributes, index } = mesh.geometry;
  const { position, uv, normal } = attributes;
  if (animated || !normal) warn('Missing or animated normals use flat surface normals.');
  const indices = new Uint32Array(count);
  const vCount = position.count;
  const useIdentity = Boolean(preserveAllVerts && index && start === 0 && count <= index.count);
  let source;
  if (useIdentity) {
    const srcIdxArr = (!index.isInterleavedBufferAttribute && index.itemSize === 1) ? index.array : null;
    if (srcIdxArr) {
      for (let i = 0; i < count; i++) {
        const id = srcIdxArr[i];
        if (id < 0 || id >= vCount || (id | 0) !== id) throw Error('Vertex index out of bounds.');
        indices[i] = id;
      }
    } else {
      for (let i = 0; i < count; i++) {
        const id = index.getX(i);
        if (!Number.isInteger(id) || id < 0 || id >= vCount) throw Error('Vertex index out of bounds.');
        indices[i] = id;
      }
    }
    source = new Uint32Array(vCount);
    for (let vi = 0; vi < vCount; vi++) source[vi] = vi;
  } else {
    const local = new Map();
    for (let i = 0; i < count; i++) {
      const id = index ? index.getX(start + i) : start + i;
      if (!Number.isInteger(id) || id < 0 || id >= vCount) throw Error('Vertex index out of bounds.');
      if (!local.has(id)) local.set(id, local.size);
      indices[i] = local.get(id);
    }
    source = Uint32Array.from(local.keys());
  }

  const vertices = new Float32Array(source.length * STRIDE);
  const posArr = (useIdentity && !position.isInterleavedBufferAttribute && position.array instanceof Float32Array && position.itemSize === 3) ? position.array : null;
  const nrmArr = (posArr && normal && !animated && !normal.isInterleavedBufferAttribute && normal.array instanceof Float32Array && normal.itemSize === 3) ? normal.array : null;
  const uvArr = (posArr && uv && !uv.isInterleavedBufferAttribute && uv.array instanceof Float32Array && uv.itemSize === 2) ? uv.array : null;
  if (posArr && (!normal || animated || nrmArr) && (!uv || uvArr) && !colors) {
    for (let i = 0; i < vCount; i++) {
      const o = STRIDE * i;
      const p3 = i * 3;
      vertices[o] = posArr[p3];
      vertices[o + 1] = posArr[p3 + 1];
      vertices[o + 2] = posArr[p3 + 2];
      if (nrmArr) {
        vertices[o + 3] = nrmArr[p3];
        vertices[o + 4] = nrmArr[p3 + 1];
        vertices[o + 5] = nrmArr[p3 + 2];
      }
      if (uvArr) {
        const u2 = i * 2;
        vertices[o + 6] = uvArr[u2];
        vertices[o + 7] = uvArr[u2 + 1];
      }
      vertices[o + 8] = 1;
      vertices[o + 9] = 1;
      vertices[o + 10] = 1;
      vertices[o + 11] = 1;
    }
  } else {
    for (let i = 0; i < source.length; i++) {
      const j = source[i], o = STRIDE * i;
      vertices[o] = position.getX(j);
      vertices[o + 1] = position.getY(j);
      vertices[o + 2] = position.getZ(j);
      if (normal && !animated) {
        vertices[o + 3] = normal.getX(j);
        vertices[o + 4] = normal.getY(j);
        vertices[o + 5] = normal.getZ(j);
      }
      vertices[o + 6] = uv?.getX(j) ?? 0;
      vertices[o + 7] = uv?.getY(j) ?? 0;
      vertices[o + 8] = colors?.getX(j) ?? 1;
      vertices[o + 9] = colors?.getY(j) ?? 1;
      vertices[o + 10] = colors?.getZ(j) ?? 1;
      vertices[o + 11] = colors?.itemSize === 4 ? colors.getW(j) : 1;
    }
  }
  if (!animated && dispMat?.displacementMap) {
    applyDisplacementMap(vertices, source.length, dispMat, warn);
  }
  return { vertices, indices, source, isIdentity: useIdentity };
}

function isIdentityMatrix(e) {
  return e[0] === 1 && e[5] === 1 && e[10] === 1 && e[15] === 1 &&
    e[1] === 0 && e[2] === 0 && e[3] === 0 && e[4] === 0 &&
    e[6] === 0 && e[7] === 0 && e[8] === 0 && e[9] === 0 &&
    e[11] === 0 && e[12] === 0 && e[13] === 0 && e[14] === 0;
}

function copyMatrix(src, dst, offset) {
  dst[offset] = src[0]; dst[offset + 1] = src[1]; dst[offset + 2] = src[2]; dst[offset + 3] = src[3];
  dst[offset + 4] = src[4]; dst[offset + 5] = src[5]; dst[offset + 6] = src[6]; dst[offset + 7] = src[7];
  dst[offset + 8] = src[8]; dst[offset + 9] = src[9]; dst[offset + 10] = src[10]; dst[offset + 11] = src[11];
  dst[offset + 12] = src[12]; dst[offset + 13] = src[13]; dst[offset + 14] = src[14]; dst[offset + 15] = src[15];
}

function findFirstDirtyFlat(scene, meshes, trs, count) {
  for (let i = 0, c = 10; i < count; i++, c += 10) {
    const m = meshes[i];
    if (m.parent !== scene || !m.matrixAutoUpdate || m.matrixWorldNeedsUpdate || !m.matrixWorldAutoUpdate) {
      return -1;
    }
    const p = m.position, q = m.quaternion, s = m.scale;
    if (p.x !== trs[c] || p.y !== trs[c + 1] || p.z !== trs[c + 2] ||
        q._x !== trs[c + 3] || q._y !== trs[c + 4] || q._z !== trs[c + 5] || q._w !== trs[c + 6] ||
        s.x !== trs[c + 7] || s.y !== trs[c + 8] || s.z !== trs[c + 9]) {
      return i;
    }
  }
  return count;
}

function findFirstDirtyUnitQS(scene, meshes, pos3, count) {
  for (let i = 0, c = 0; i < count; i++, c += 3) {
    const m = meshes[i];
    if (m.parent !== scene || !m.matrixAutoUpdate || m.matrixWorldNeedsUpdate || !m.matrixWorldAutoUpdate) {
      return -1;
    }
    const p = m.position, q = m.quaternion, s = m.scale;
    if (p.x !== pos3[c] || p.y !== pos3[c + 1] || p.z !== pos3[c + 2] ||
        q._x !== 0 || q._y !== 0 || q._z !== 0 || q._w !== 1 ||
        s.x !== 1 || s.y !== 1 || s.z !== 1) {
      return i;
    }
  }
  return count;
}

function updateUnitQSFrom(start, scene, meshes, pos3, trs, matrices, count) {
  for (let i = start, p3 = start * 3, c = (start + 1) * 10; i < count; i++, p3 += 3, c += 10) {
    const m = meshes[i];
    if (m.parent !== scene || !m.matrixAutoUpdate || m.matrixWorldNeedsUpdate || !m.matrixWorldAutoUpdate) {
      return -1;
    }
    const q = m.quaternion, s = m.scale;
    if (q._x !== 0 || q._y !== 0 || q._z !== 0 || q._w !== 1 ||
        s.x !== 1 || s.y !== 1 || s.z !== 1) {
      return i;
    }
    const p = m.position;
    const px = p.x, py = p.y, pz = p.z;
    if (px !== pos3[p3] || py !== pos3[p3 + 1] || pz !== pos3[p3 + 2]) {
      pos3[p3] = trs[c] = px;
      pos3[p3 + 1] = trs[c + 1] = py;
      pos3[p3 + 2] = trs[c + 2] = pz;
      const me = m.matrix.elements, we = m.matrixWorld.elements, o = i * 16;
      matrices[o + 12] = we[12] = me[12] = px;
      matrices[o + 13] = we[13] = me[13] = py;
      matrices[o + 14] = we[14] = me[14] = pz;
    }
  }
  return count;
}

function updateFlatFrom(start, scene, meshes, trs, matrices, count) {
  for (let i = start, c = (start + 1) * 10; i < count; i++, c += 10) {
    const m = meshes[i];
    if (m.parent !== scene || !m.matrixAutoUpdate || m.matrixWorldNeedsUpdate || !m.matrixWorldAutoUpdate) {
      return false;
    }
    const p = m.position, q = m.quaternion, s = m.scale;
    const px = p.x, py = p.y, pz = p.z;
    const qx = q._x, qy = q._y, qz = q._z, qw = q._w;
    const sx = s.x, sy = s.y, sz = s.z;
    if (px !== trs[c] || py !== trs[c + 1] || pz !== trs[c + 2] ||
        qx !== trs[c + 3] || qy !== trs[c + 4] || qz !== trs[c + 5] || qw !== trs[c + 6] ||
        sx !== trs[c + 7] || sy !== trs[c + 8] || sz !== trs[c + 9]) {
      if (!Number.isFinite(sx) || !Number.isFinite(sy) || !Number.isFinite(sz) || Math.abs(sx * sy * sz) <= 1e-18) {
        return false;
      }
      trs[c] = px; trs[c + 1] = py; trs[c + 2] = pz;
      trs[c + 3] = qx; trs[c + 4] = qy; trs[c + 5] = qz; trs[c + 6] = qw;
      trs[c + 7] = sx; trs[c + 8] = sy; trs[c + 9] = sz;
      const x2 = qx + qx, y2 = qy + qy, z2 = qz + qz;
      const xx = qx * x2, xy = qx * y2, xz = qx * z2;
      const yy = qy * y2, yz = qy * z2, zz = qz * z2;
      const wx = qw * x2, wy = qw * y2, wz = qw * z2;
      const me = m.matrix.elements, we = m.matrixWorld.elements, o = i * 16;
      matrices[o] = we[0] = me[0] = (1 - (yy + zz)) * sx;
      matrices[o + 1] = we[1] = me[1] = (xy + wz) * sx;
      matrices[o + 2] = we[2] = me[2] = (xz - wy) * sx;
      matrices[o + 3] = we[3] = me[3] = 0;
      matrices[o + 4] = we[4] = me[4] = (xy - wz) * sy;
      matrices[o + 5] = we[5] = me[5] = (1 - (xx + zz)) * sy;
      matrices[o + 6] = we[6] = me[6] = (yz + wx) * sy;
      matrices[o + 7] = we[7] = me[7] = 0;
      matrices[o + 8] = we[8] = me[8] = (xz + wy) * sz;
      matrices[o + 9] = we[9] = me[9] = (yz - wx) * sz;
      matrices[o + 10] = we[10] = me[10] = (1 - (xx + yy)) * sz;
      matrices[o + 11] = we[11] = me[11] = 0;
      matrices[o + 12] = we[12] = me[12] = px;
      matrices[o + 13] = we[13] = me[13] = py;
      matrices[o + 14] = we[14] = me[14] = pz;
      matrices[o + 15] = we[15] = me[15] = 1;
    }
  }
  return true;
}

function writeWorldPoint(e, x, y, z, dst, o) {
  dst[o] = e[0] * x + e[4] * y + e[8] * z + e[12];
  dst[o + 1] = e[1] * x + e[5] * y + e[9] * z + e[13];
  dst[o + 2] = e[2] * x + e[6] * y + e[10] * z + e[14];
}

function packLineObject(obj, scratch) {
  const g = obj.geometry;
  const pos = g?.attributes?.position;
  if (!pos || pos.count < 2) return null;
  const idx = g.index;
  const total = idx ? idx.count : pos.count;
  const range = g.drawRange || { start: 0, count: Infinity };
  const start = Math.max(0, range.start || 0);
  const end = Math.min(total, start + (range.count ?? total));
  const count = end - start;
  if (count < 2) return null;

  let vertCount;
  if (obj.isLineSegments) {
    vertCount = count - (count % 2);
  } else if (obj.isLineLoop) {
    vertCount = count * 2;
  } else {
    vertCount = (count - 1) * 2;
  }
  if (vertCount <= 0) return null;

  const needed = vertCount * 7;
  const out = scratch && scratch.length === needed ? scratch : new Float32Array(needed);
  const mat = obj.material;
  const br = mat?.color?.r ?? 1, bg = mat?.color?.g ?? 1, bb = mat?.color?.b ?? 1;
  const ba = mat?.opacity ?? 1;
  const col = mat?.vertexColors ? g.attributes.color : null;
  const e = obj.matrixWorld.elements;

  const emitVert = (rawIdx, dstOff) => {
    const vi = idx ? idx.getX(rawIdx) : rawIdx;
    writeWorldPoint(e, pos.getX(vi), pos.getY(vi), pos.getZ(vi), out, dstOff);
    if (col) {
      out[dstOff + 3] = col.getX(vi) * br;
      out[dstOff + 4] = col.getY(vi) * bg;
      out[dstOff + 5] = col.getZ(vi) * bb;
      out[dstOff + 6] = (col.itemSize === 4 ? col.getW(vi) : 1) * ba;
    } else {
      out[dstOff + 3] = br;
      out[dstOff + 4] = bg;
      out[dstOff + 5] = bb;
      out[dstOff + 6] = ba;
    }
  };

  if (obj.isLineSegments) {
    for (let i = 0; i < vertCount; i++) emitVert(start + i, i * 7);
  } else if (obj.isLineLoop) {
    let w = 0;
    for (let i = 0; i < count; i++) {
      emitVert(start + i, w);
      emitVert(start + ((i + 1) % count), w + 7);
      w += 14;
    }
  } else {
    let w = 0;
    for (let i = 0; i < count - 1; i++) {
      emitVert(start + i, w);
      emitVert(start + i + 1, w + 7);
      w += 14;
    }
  }
  return out;
}

function packPointsObject(obj, scratch) {
  const g = obj.geometry;
  const pos = g?.attributes?.position;
  if (!pos || pos.count === 0) return null;
  const count = pos.count;
  const needed = count * 12;
  const out = scratch && scratch.length === needed ? scratch : new Float32Array(needed);
  const mat = obj.material;
  const br = mat?.color?.r ?? 1, bg = mat?.color?.g ?? 1, bb = mat?.color?.b ?? 1;
  const ba = mat?.opacity ?? 1;
  const rawSize = Number.isFinite(mat?.size) ? mat.size : 1;
  const size = Math.max(0.001, mat?.sizeAttenuation === false ? rawSize * 0.02 : rawSize);
  const col = mat?.vertexColors ? g.attributes.color : null;
  const e = obj.matrixWorld.elements;
  for (let i = 0; i < count; i++) {
    const o = i * 12;
    writeWorldPoint(e, pos.getX(i), pos.getY(i), pos.getZ(i), out, o);
    out[o + 3] = size;
    if (col) {
      out[o + 4] = col.getX(i) * br;
      out[o + 5] = col.getY(i) * bg;
      out[o + 6] = col.getZ(i) * bb;
      out[o + 7] = (col.itemSize === 4 ? col.getW(i) : 1) * ba;
    } else {
      out[o + 4] = br;
      out[o + 5] = bg;
      out[o + 6] = bb;
      out[o + 7] = ba;
    }
    out[o + 8] = 0; out[o + 9] = 0; out[o + 10] = 1; out[o + 11] = 1;
  }
  return out;
}

/**
 * Sentinel Three.js-compatible texture binding that samples Komyo's automatic
 * live opaque-pass backdrop (`u_refraction_map` / `TextureBindingSource::SceneColor`)
 * inside any custom refraction `ShaderMaterial` with zero extra passes or feedback loops.
 */
export const KOMYO_SCENE_COLOR_TEXTURE = Object.freeze({
  isTexture: true,
  userData: Object.freeze({ komyoBinding: 'scene_color' }),
});

function snapshotDefines(defines, out) {
  out.length = 0;
  if (!defines || typeof defines !== 'object') return out;
  const keys = Object.keys(defines);
  for (let i = 0; i < keys.length; i++) {
    const k = keys[i];
    out.push(k, defines[k]);
  }
  return out;
}

function definesMatch(defines, snap) {
  if (!snap) return false;
  if (!defines || typeof defines !== 'object') return snap.length === 0;
  const keys = Object.keys(defines);
  if (snap.length !== keys.length * 2) return false;
  for (let i = 0; i < keys.length; i++) {
    const k = keys[i];
    if (snap[i * 2] !== k || snap[i * 2 + 1] !== defines[k]) return false;
  }
  return true;
}

function captureSingleValSnap(v) {
  if (v === null || v === undefined) return null;
  if (typeof v === 'number' || typeof v === 'boolean') return v;
  if (v.isTexture || v.isData3DTexture || v.isCubeTexture) return '__tex__';
  if (v.isVector2) return [3, v.x, v.y];
  if (v.isVector3) return [4, v.x, v.y, v.z];
  if (v.isColor) return [5, v.r, v.g, v.b];
  if (v.isVector4 || v.isQuaternion) return [6, v.x, v.y, v.z, v.w];
  if (v.isMatrix3 && v.elements) {
    const e = v.elements;
    return [7, e[0], e[1], e[2], e[3], e[4], e[5], e[6], e[7], e[8]];
  }
  if (v.isMatrix4 && v.elements) {
    const e = v.elements;
    return [8, e[0], e[1], e[2], e[3], e[4], e[5], e[6], e[7], e[8], e[9], e[10], e[11], e[12], e[13], e[14], e[15]];
  }
  if (Array.isArray(v) || ArrayBuffer.isView(v)) {
    const len = Math.min(v.length, 256);
    const arr = [9, len];
    for (let j = 0; j < len; j++) arr.push(captureSingleValSnap(v[j]));
    return arr;
  }
  return v;
}

function singleValMatchesSnap(v, snap) {
  if (v === null || v === undefined) return snap === null;
  if (typeof v === 'number' || typeof v === 'boolean') return v === snap;
  if (v.isTexture || v.isData3DTexture || v.isCubeTexture) return snap === '__tex__';
  if (!Array.isArray(snap)) return false;
  if (v.isVector2) return snap[0] === 3 && snap[1] === v.x && snap[2] === v.y;
  if (v.isVector3) return snap[0] === 4 && snap[1] === v.x && snap[2] === v.y && snap[3] === v.z;
  if (v.isColor) return snap[0] === 5 && snap[1] === v.r && snap[2] === v.g && snap[3] === v.b;
  if (v.isVector4 || v.isQuaternion) return snap[0] === 6 && snap[1] === v.x && snap[2] === v.y && snap[3] === v.z && snap[4] === v.w;
  if (v.isMatrix3 && v.elements) {
    if (snap[0] !== 7) return false;
    const e = v.elements;
    for (let m = 0; m < 9; m++) if (snap[1 + m] !== e[m]) return false;
    return true;
  }
  if (v.isMatrix4 && v.elements) {
    if (snap[0] !== 8) return false;
    const e = v.elements;
    for (let m = 0; m < 16; m++) if (snap[1 + m] !== e[m]) return false;
    return true;
  }
  if (Array.isArray(v) || ArrayBuffer.isView(v)) {
    const len = Math.min(v.length, 256);
    if (snap[0] !== 9 || snap[1] !== len) return false;
    for (let j = 0; j < len; j++) if (!singleValMatchesSnap(v[j], snap[2 + j])) return false;
    return true;
  }
  return false;
}

function updateSingleValSnapInPlace(v, prev) {
  if (v === null || v === undefined) return null;
  if (typeof v === 'number' || typeof v === 'boolean') return v;
  if (v.isTexture || v.isData3DTexture || v.isCubeTexture) return '__tex__';
  if (v.isVector2) {
    if (Array.isArray(prev) && prev[0] === 3 && prev.length === 3) {
      prev[1] = v.x; prev[2] = v.y;
      return prev;
    }
    return [3, v.x, v.y];
  }
  if (v.isVector3) {
    if (Array.isArray(prev) && prev[0] === 4 && prev.length === 4) {
      prev[1] = v.x; prev[2] = v.y; prev[3] = v.z;
      return prev;
    }
    return [4, v.x, v.y, v.z];
  }
  if (v.isColor) {
    if (Array.isArray(prev) && prev[0] === 5 && prev.length === 4) {
      prev[1] = v.r; prev[2] = v.g; prev[3] = v.b;
      return prev;
    }
    return [5, v.r, v.g, v.b];
  }
  if (v.isVector4 || v.isQuaternion) {
    if (Array.isArray(prev) && prev[0] === 6 && prev.length === 5) {
      prev[1] = v.x; prev[2] = v.y; prev[3] = v.z; prev[4] = v.w;
      return prev;
    }
    return [6, v.x, v.y, v.z, v.w];
  }
  if (v.isMatrix3 && v.elements) {
    const e = v.elements;
    if (Array.isArray(prev) && prev[0] === 7 && prev.length === 10) {
      for (let m = 0; m < 9; m++) prev[1 + m] = e[m];
      return prev;
    }
    return [7, e[0], e[1], e[2], e[3], e[4], e[5], e[6], e[7], e[8]];
  }
  if (v.isMatrix4 && v.elements) {
    const e = v.elements;
    if (Array.isArray(prev) && prev[0] === 8 && prev.length === 17) {
      for (let m = 0; m < 16; m++) prev[1 + m] = e[m];
      return prev;
    }
    return [8, e[0], e[1], e[2], e[3], e[4], e[5], e[6], e[7], e[8], e[9], e[10], e[11], e[12], e[13], e[14], e[15]];
  }
  return captureSingleValSnap(v);
}

function buildTrackedUniforms(uSrc, glslKinds) {
  const slots = [];
  if (!uSrc || typeof uSrc !== 'object') return { slots, keyCount: 0 };
  const keys = Object.keys(uSrc);
  const filterByGlsl = Boolean(glslKinds && glslKinds.size > 0);
  for (let i = 0; i < keys.length; i++) {
    const name = keys[i];
    if (!name || name.length > 64 || !IDENT_RE.test(name)) continue;
    if (filterByGlsl && !glslKinds.has(name)) continue;
    const uEntry = uSrc[name];
    const v = uEntry?.value;
    if (v && typeof v === 'object' && (v.isTexture || v.isData3DTexture || v.isCubeTexture)) continue;
    slots.push({ name, snap: captureSingleValSnap(v) });
  }
  return { slots, keyCount: keys.length };
}

function diffTrackedUniforms(tracker, uSrc, glslKinds, warn) {
  if (!uSrc || typeof uSrc !== 'object') return null;
  let nKeys = 0;
  for (const _ in uSrc) nKeys++;
  if (nKeys !== tracker.keyCount) {
    const oldByName = new Map();
    for (let i = 0; i < tracker.slots.length; i++) oldByName.set(tracker.slots[i].name, tracker.slots[i].snap);
    const rebuilt = buildTrackedUniforms(uSrc, glslKinds);
    let delta = null;
    for (let i = 0; i < rebuilt.slots.length; i++) {
      const s = rebuilt.slots[i];
      const uEntry = uSrc[s.name];
      const v = uEntry?.value;
      if (!oldByName.has(s.name) || !singleValMatchesSnap(v, oldByName.get(s.name))) {
        const conv = convertUniformValue(s.name, uEntry, glslKinds, warn);
        if (conv !== null) {
          if (!delta) delta = {};
          delta[s.name] = conv;
        }
      }
    }
    tracker.slots = rebuilt.slots;
    tracker.keyCount = rebuilt.keyCount;
    return delta;
  }
  const slots = tracker.slots;
  let delta = null;
  for (let i = 0; i < slots.length; i++) {
    const s = slots[i];
    const uEntry = uSrc[s.name];
    const v = uEntry?.value;
    if (!singleValMatchesSnap(v, s.snap)) {
      s.snap = updateSingleValSnapInPlace(v, s.snap);
      const conv = convertUniformValue(s.name, uEntry, glslKinds, warn);
      if (conv !== null) {
        if (!delta) delta = {};
        delta[s.name] = conv;
      }
    }
  }
  return delta;
}

const viewerBridgeEpoch = new WeakMap();

export function importThree(viewer, scene, options) {
  const bridgeEpoch = (viewerBridgeEpoch.get(viewer) || 0) + 1;
  viewerBridgeEpoch.set(viewer, bridgeEpoch);
  let bridgeDisposed = false;
  const isBridgeActive = () => !bridgeDisposed && viewerBridgeEpoch.get(viewer) === bridgeEpoch;
  const disposeCleanups = [];
  const onDisposeOnce = (target, fn) => {
    if (!target || typeof target.addEventListener !== 'function') return;
    const handler = () => {
      if (typeof target.removeEventListener === 'function') {
        target.removeEventListener('dispose', handler);
      }
      if (!isBridgeActive()) return;
      fn();
    };
    target.addEventListener('dispose', handler);
    disposeCleanups.push(() => {
      if (typeof target.removeEventListener === 'function') {
        target.removeEventListener('dispose', handler);
      }
    });
  };
  const warnings = new Set(), warn = message => warnings.add(message);
  const canEnv = typeof viewer.setEnvironment === 'function';
  const canPhysical = typeof viewer.setMaterialPhysical === 'function' || typeof viewer.setMaterialState === 'function';
  const setLineFn = typeof viewer.setLineBatch === 'function'
    ? (s, v) => viewer.setLineBatch(s, v)
    : (typeof viewer.setLines === 'function' ? (s, v) => viewer.setLines(s, v) : null);
  const setSpriteFn = typeof viewer.setSpriteBatch === 'function'
    ? (s, v, t) => viewer.setSpriteBatch(s, v, t)
    : (typeof viewer.setSprites === 'function' ? (s, v, t) => viewer.setSprites(s, v, t) : null);
  const setPointsFn = typeof viewer.setPoints === 'function'
    ? (s, v) => viewer.setPoints(s, v)
    : null;
  const canLines = Boolean(setLineFn);
  const canSprites = Boolean(setSpriteFn);
  const canPoints = Boolean(setPointsFn || setSpriteFn);
  const setGeomMorphFn = typeof viewer.setGeometryMorphWeights === 'function'
    ? (g, w) => viewer.setGeometryMorphWeights(g, w)
    : (typeof viewer.setMorphWeights === 'function' ? (g, w) => viewer.setMorphWeights(g, w) : null);
  const canGpuMorph = typeof viewer.setMorphTargets === 'function' && Boolean(setGeomMorphFn);
  const canRawShader = typeof viewer.setRawShader === 'function';
  const canRawShaderUniforms = typeof viewer.setRawShaderUniforms === 'function';
  const canTexture3D = typeof viewer.uploadTexture3D === 'function';
  const canCustomAttr = typeof viewer.setGeometryCustomAttr === 'function';
  const canCustomAttrEx = typeof viewer.setGeometryCustomAttrEx === 'function';
  const canLayerMask = typeof viewer.setActiveLayerMask === 'function';
  const canInstanceState = typeof viewer.setInstanceState === 'function';
  const canInstanceVisible = typeof viewer.setInstanceVisible === 'function';
  const canInstanceRangeVisible = typeof viewer.setInstanceRangeVisible === 'function';
  const canUpdateGeomVerts = typeof viewer.updateGeometryVertices === 'function';
  const canUpdateGeomIndices = typeof viewer.updateGeometryIndices === 'function';
  const canAddGeometry = typeof viewer.addGeometry === 'function';
  const canDrawRange = typeof viewer.setGeometryDrawRange === 'function';
  const canUpdateTexSource = typeof viewer.updateTextureFromSource === 'function';
  const canUpdateTex = typeof viewer.updateTexture === 'function';
  const canAddTex = typeof viewer.addTexture === 'function';
  const canAddDataTex = typeof viewer.addDataTexture === 'function';
  const canUpdateDataTex = typeof viewer.updateDataTexture === 'function';
  const canUploadKtx2 = typeof viewer.uploadKtx2 === 'function';
  const canUploadKtxp = typeof viewer.uploadPretranscodedKtx2 === 'function';
  const canMutateScene = typeof viewer.mutateScene === 'function';
  const canSetMaterial = typeof viewer.setMaterial === 'function';
  const canGpuSkin = typeof viewer.attachSkinnedMesh === 'function' && typeof viewer.setSkinMatrices === 'function';
  const canReleaseResource = typeof viewer.releaseResource === 'function';
  const freeMatIds = [];
  const includeHidden = Boolean(options && !options.isCamera && options.includeHidden);
  let activeCamera = options?.isCamera ? options : (options?.camera?.isCamera ? options.camera : null);
  const description = { geometries: [], materials: [], textures: [], instances: [] };
  const liveTextureEntries = [];
  const images = maps(description, warn, liveTextureEntries);
  const watchedTexDispose = new WeakSet();
  const releasedTexIds = new Set();
  function watchTextureDispose(tex, texId) {
    if (!canReleaseResource || !tex || typeof tex.addEventListener !== 'function') return;
    if (watchedTexDispose.has(tex)) return;
    watchedTexDispose.add(tex);
    onDisposeOnce(tex, () => {
      const ids = images.release(tex);
      if (Number.isInteger(texId) && !ids.includes(texId)) ids.push(texId);
      const dynId = dynamicTex2dIds.get(tex);
      if (Number.isInteger(dynId) && !ids.includes(dynId)) ids.push(dynId);
      dynamicTex2dIds.delete(tex);
      for (let i = liveTextureEntries.length - 1; i >= 0; i--) {
        if (liveTextureEntries[i].tex === tex) liveTextureEntries[i].removed = true;
      }
      for (let i = 0; i < ids.length; i++) {
        const id = ids[i];
        if (!releasedTexIds.has(id)) {
          releasedTexIds.add(id);
          try { viewer.releaseResource(1, id); } catch { /* viewer disposed */ }
        }
      }
    });
  }
  images.onAllocate((tex, texId) => watchTextureDispose(tex, texId));
  const textures3dMap = new Map();
  const textures3dEntries = [];
  const tex3dRemap = new Map();
  const dynamicTex2dIds = new WeakMap();
  const dynamicTex2dLinearIds = new WeakMap();
  const dynamicTex3dIds = new WeakMap();
  let uploaded = false;
  function uploadLiveTexture2D(tex, channel = 'rgba') {
    if (!tex || tex.isCubeTexture) return null;
    const cacheMap = channel === 'linear_raw' ? dynamicTex2dLinearIds : dynamicTex2dIds;
    if ((channel === 'rgba' || channel === 'linear_raw') && cacheMap.has(tex)) {
      return cacheMap.get(tex);
    }
    if ((channel === 'rgba' || channel === 'linear_raw') && canAddDataTex) {
      const typed = packTypedDataTexture(tex);
      if (typed) {
        try {
          const id = viewer.addDataTexture(typed.width, typed.height, typed.format, typed.bytes, typed.samplerJson);
          cacheMap.set(tex, id);
          liveTextureEntries.push({ tex, texId: id, lastVersion: tex.version ?? 0, isData: true, linearRaw: false });
          return id;
        } catch {
          // Fall through to RGBA8 upload.
        }
      }
    }
    if (!canAddTex && !canUploadKtx2 && !canUploadKtxp) return null;
    try {
      const img = pixels(tex);
      if (img.ktx2) {
        let id = null;
        if (isKtxpBytes(img.ktx2) && canUploadKtxp) {
          const sj = buildSamplerJson(tex, channel === 'linear_raw');
          id = sj ? viewer.uploadPretranscodedKtx2(img.ktx2, sj) : viewer.uploadPretranscodedKtx2(img.ktx2);
        } else if (canUploadKtx2) {
          id = viewer.uploadKtx2(img.ktx2);
        }
        if (id === null || id === undefined) return null;
        if (channel === 'rgba' || channel === 'linear_raw') cacheMap.set(tex, id);
        return id;
      }
      if (!canAddTex) return null;
      const rgba = img.rgba;
      if (channel === 'roughness' || channel === 'metallic') {
        for (let i = channel === 'roughness' ? 2 : 1; i < rgba.length; i += 4) rgba[i] = 255;
      }
      const isLinRaw = channel === 'linear_raw' && !img.isHdrRgbm;
      const samplerJson = buildSamplerJson(tex, isLinRaw);
      const id = samplerJson
        ? viewer.addTexture(img.width, img.height, rgba, samplerJson)
        : viewer.addTexture(img.width, img.height, rgba);
      if (channel === 'rgba' || channel === 'linear_raw') {
        cacheMap.set(tex, id);
        if (isLiveDomTexture(tex) || isLiveDataTexture(tex)) {
          liveTextureEntries.push({ tex, texId: id, lastVersion: tex.version ?? 0, isData: isLiveDataTexture(tex), linearRaw: false });
        }
      }
      return id;
    } catch {
      return null;
    }
  }
  function resolveLiveTextureBinding(val) {
    if (!val || typeof val !== 'object') return null;
    const explicit = val.userData?.komyoBinding;
    if (explicit) {
      if (typeof explicit === 'string') return { kind: explicit };
      if (typeof explicit === 'object' && typeof explicit.kind === 'string') return explicit;
    }
    if (val.isData3DTexture) {
      if (textures3dMap.has(val)) {
        const rawIdx = textures3dMap.get(val);
        if (rawIdx !== null && rawIdx !== undefined) {
          return { kind: 'scene3_d', index: tex3dRemap.has(rawIdx) ? tex3dRemap.get(rawIdx) : rawIdx };
        }
      }
      if (dynamicTex3dIds.has(val)) return { kind: 'scene3_d', index: dynamicTex3dIds.get(val) };
      if (uploaded && canTexture3D) {
        try {
          const packed = packTexture3D(val);
          const id = packed.sampler
            ? viewer.uploadTexture3D(packed.width, packed.height, packed.depth, packed.format, packed.data, JSON.stringify(packed.sampler))
            : viewer.uploadTexture3D(packed.width, packed.height, packed.depth, packed.format, packed.data);
          if (typeof id === 'number' && Number.isInteger(id) && id >= 0) {
            dynamicTex3dIds.set(val, id);
            return { kind: 'scene3_d', index: id };
          }
        } catch {
          return null;
        }
      }
      return null;
    }
    if (val.isTexture && !val.isCubeTexture) {
      const wantCh = isLinearRawTexture(val) ? 'linear_raw' : 'rgba';
      const existing = images.lookup(val, wantCh);
      if (existing !== null) return { kind: 'scene2_d', index: existing };
      const dynCache = wantCh === 'linear_raw' ? dynamicTex2dLinearIds : dynamicTex2dIds;
      if (dynCache.has(val)) return { kind: 'scene2_d', index: dynCache.get(val) };
      if (uploaded) {
        const id = uploadLiveTexture2D(val, wantCh);
        if (id !== null) return { kind: 'scene2_d', index: id };
      }
    }
    return null;
  }
  function extractLiveShaderTextures(uniformsObj, declaredSamplers = null) {
    const out = {};
    if (!uniformsObj || typeof uniformsObj !== 'object') return out;
    let count = 0;
    for (const name of Object.keys(uniformsObj)) {
      if (!name || name.length > 64 || !IDENT_RE.test(name) || count >= 16) continue;
      if (declaredSamplers && !declaredSamplers.has(name)) continue;
      const val = uniformsObj[name]?.value;
      const binding = resolveLiveTextureBinding(val);
      if (binding) {
        out[name] = binding;
        count++;
      }
    }
    return out;
  }
  function registerTexture3D(tex3d) {
    if (!tex3d) return null;
    if (textures3dMap.has(tex3d)) return textures3dMap.get(tex3d);
    let packed;
    try { packed = packTexture3D(tex3d); }
    catch (error) {
      warn('Skipped 3D texture. ' + error.message);
      textures3dMap.set(tex3d, null);
      return null;
    }
    const index = textures3dEntries.length;
    textures3dEntries.push({ index, ...packed });
    textures3dMap.set(tex3d, index);
    return index;
  }
  const rawShaderBySource = new Map();
  const rawShaderEntries = [];
  const freeRawSlots = [];
  const watchedMatDispose = new WeakSet();
  let nextRawSlot = 0;
  function invertMat4(m) {
    const a00 = m[0], a01 = m[1], a02 = m[2], a03 = m[3];
    const a10 = m[4], a11 = m[5], a12 = m[6], a13 = m[7];
    const a20 = m[8], a21 = m[9], a22 = m[10], a23 = m[11];
    const a30 = m[12], a31 = m[13], a32 = m[14], a33 = m[15];
    const b00 = a00 * a11 - a01 * a10, b01 = a00 * a12 - a02 * a10, b02 = a00 * a13 - a03 * a10;
    const b03 = a01 * a12 - a02 * a11, b04 = a01 * a13 - a03 * a11, b05 = a02 * a13 - a03 * a12;
    const b06 = a20 * a31 - a21 * a30, b07 = a20 * a32 - a22 * a30, b08 = a20 * a33 - a23 * a30;
    const b09 = a21 * a32 - a22 * a31, b10 = a21 * a33 - a23 * a31, b11 = a22 * a33 - a23 * a32;
    const det = b00 * b11 - b01 * b10 + b02 * b09 + b03 * b08 - b04 * b07 + b05 * b06;
    if (!Number.isFinite(det) || Math.abs(det) < 1e-12) {
      return [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1];
    }
    const id = 1 / det;
    return [
      (a11 * b11 - a12 * b10 + a13 * b09) * id, (a02 * b10 - a01 * b11 - a03 * b09) * id,
      (a31 * b05 - a32 * b04 + a33 * b03) * id, (a22 * b04 - a21 * b05 - a23 * b03) * id,
      (a12 * b08 - a10 * b11 - a13 * b07) * id, (a00 * b11 - a02 * b08 + a03 * b07) * id,
      (a32 * b02 - a30 * b05 - a33 * b01) * id, (a20 * b05 - a22 * b02 + a23 * b01) * id,
      (a10 * b10 - a11 * b08 + a13 * b06) * id, (a01 * b08 - a00 * b10 - a03 * b06) * id,
      (a30 * b04 - a31 * b02 + a33 * b00) * id, (a21 * b02 - a20 * b04 - a23 * b00) * id,
      (a11 * b07 - a10 * b09 - a12 * b06) * id, (a00 * b09 - a01 * b07 + a02 * b06) * id,
      (a31 * b01 - a30 * b03 - a32 * b00) * id, (a20 * b03 - a21 * b01 + a22 * b00) * id,
    ];
  }
  const rawShaders = canRawShader ? {
    register(source, meshCtx) {
      const instColorSlot = meshCtx?.instanceColorSlot ?? null;
      const instAttrTexSpec = meshCtx?.instAttrTexSpec || null;
      const isInst = Boolean(meshCtx?.isInstanced);
      const instMesh = isInst ? (meshCtx?.instancedMesh || null) : null;
      const exprMap = meshCtx?.customAttrExprs instanceof Map && meshCtx.customAttrExprs.size > 0
        ? meshCtx.customAttrExprs : null;
      const exprKey = exprMap ? Array.from(exprMap.entries()).map(([k, v]) => `${k}=${v.expr}`).join(',') : '';
      const recvShadow = meshCtx?.receiveShadow !== false;
      const cacheKey = `${instColorSlot !== null ? instColorSlot : ''}|${instAttrTexSpec ? `t${instAttrTexSpec.id}` : ''}|${isInst ? (instMesh?.id ?? 'inst') : ''}|${exprKey}|${recvShadow ? 'r' : 'nr'}`;
      let byVariant = rawShaderBySource.get(source);
      let entry = byVariant?.get(cacheKey) || null;
      if (entry) {
        if (meshCtx?.supportsSkinning) entry.desc.supports_skinning = true;
        if (meshCtx?.supportsMorph) entry.desc.supports_morph = true;
        if (meshCtx?.customAttrs?.length) {
          for (const attrName of meshCtx.customAttrs) {
            if (!entry.desc.custom_attrs.includes(attrName) && entry.desc.custom_attrs.length < 4) {
              entry.desc.custom_attrs.push(attrName);
            }
          }
        }
        return entry.slot;
      }
      const obcCaptured = meshCtx?.obcCaptured || null;
      const baseHooksObj = source.userData?.komyoHooks || obcCaptured?.hooks || null;
      const obcFullGlsl = obcCaptured?.fullGlsl || null;
      const isHookSynth = !source.isShaderMaterial && !obcFullGlsl && (Boolean(baseHooksObj && typeof baseHooksObj === 'object') || instColorSlot !== null || Boolean(instAttrTexSpec?.instanceColorExpr));
      let glslVs = obcFullGlsl ? obcFullGlsl.glsl_vs : (typeof source.vertexShader === 'string' ? source.vertexShader : '');
      let glslFs = obcFullGlsl ? obcFullGlsl.glsl_fs : (typeof source.fragmentShader === 'string' ? source.fragmentShader : '');
      if (!isHookSynth && (!glslVs.trim() || !glslFs.trim())) {
        warn('Skipped ShaderMaterial with empty vertex or fragment shader source.');
        return null;
      }
      let translatedMeta = obcFullGlsl;
      if (!isHookSynth && !obcFullGlsl) {
        translatedMeta = translateThreeShaderToKomyo(glslVs, glslFs, {
          defines: source.defines,
          toneMapped: source.toneMapped !== false,
          colorItemSize: meshCtx?.colorItemSize ?? 3,
          customAttrs: meshCtx?.customAttrs || [],
          customAttrExprs: meshCtx?.customAttrExprs || null,
          instAttrTex: Boolean(instAttrTexSpec),
          instanceColorSlot: instColorSlot,
          instanceColorExpr: meshCtx?.instanceColorExpr || null,
          isInstanced: isInst,
          supportsSkinning: Boolean(meshCtx?.supportsSkinning),
          supportsMorph: Boolean(meshCtx?.supportsMorph),
        });
        glslVs = translatedMeta.glsl_vs;
        glslFs = translatedMeta.glsl_fs;
      }
      const uniformsSrc = (isHookSynth || obcFullGlsl)
        ? (source.userData?.komyoUniforms || obcCaptured?.uniforms || source.uniforms)
        : source.uniforms;
      const hooksObj = isHookSynth ? {
        vertex_pars: baseHooksObj?.vertex_pars || '',
        vertex_transform: baseHooksObj?.vertex_transform || '',
        fragment_pars: baseHooksObj?.fragment_pars || '',
        fragment_surface: baseHooksObj?.fragment_surface || '',
        fragment_lighting: baseHooksObj?.fragment_lighting || '',
        fragment_output: baseHooksObj?.fragment_output || '',
      } : null;
      if (isHookSynth && instColorSlot !== null) {
        hooksObj.vertex_pars = `${hooksObj.vertex_pars}\nout vec4 v_komyo_inst_color;`.trim();
        hooksObj.vertex_transform = `${hooksObj.vertex_transform}\nv_komyo_inst_color = a_custom${instColorSlot};`.trim();
        hooksObj.fragment_pars = `${hooksObj.fragment_pars}\nin vec4 v_komyo_inst_color;`.trim();
        hooksObj.fragment_surface = `albedo *= v_komyo_inst_color.rgb;\n${hooksObj.fragment_surface}`.trim();
      } else if (isHookSynth && instAttrTexSpec?.instanceColorExpr) {
        hooksObj.vertex_pars = `${hooksObj.vertex_pars}\nuniform highp sampler2D u_komyo_inst_attr_tex;\nout vec4 v_komyo_inst_color;`.trim();
        hooksObj.vertex_transform = `${hooksObj.vertex_transform}\nv_komyo_inst_color = vec4(${instAttrTexSpec.instanceColorExpr}, 1.0);`.trim();
        hooksObj.fragment_pars = `${hooksObj.fragment_pars}\nin vec4 v_komyo_inst_color;`.trim();
        hooksObj.fragment_surface = `albedo *= v_komyo_inst_color.rgb;\n${hooksObj.fragment_surface}`.trim();
      }
      const sourceKey = isHookSynth
        ? `H|${JSON.stringify(hooksObj)}`
        : `R|${glslVs}\0${glslFs}`;
      let slot = -1;
      for (let fi = freeRawSlots.length - 1; fi >= 0; fi--) {
        if (freeRawSlots[fi].sourceKey === sourceKey) {
          slot = freeRawSlots.splice(fi, 1)[0].slot;
          break;
        }
      }
      if (slot < 0 && freeRawSlots.length > 0 && nextRawSlot >= 1024) {
        slot = freeRawSlots.shift().slot;
      }
      if (slot < 0) {
        if (nextRawSlot >= 1024) {
          warn('Scene exceeds 1024 raw shader slots; extra ShaderMaterials were skipped.');
          return null;
        }
        slot = nextRawSlot++;
      }
      const glslKinds = parseGlslUniformKinds(
        isHookSynth ? hooksObj.vertex_pars : glslVs,
        isHookSynth ? hooksObj.fragment_pars : glslFs,
      );
      const uniforms = extractShaderUniforms(uniformsSrc, glslKinds, warn);
      if (extractedLights.length > 0 && glslKinds && (glslKinds.has('u_komyo_key_dir') || glslKinds.has('u_komyo_key_col'))) {
        const dl = extractedLights.find(l => l.kind === 'directional');
        if (dl) {
          if (glslKinds.has('u_komyo_key_dir')) {
            uniforms.u_komyo_key_dir = { type: 'vec4', value: [-dl.direction[0], -dl.direction[1], -dl.direction[2], 1] };
          }
          if (glslKinds.has('u_komyo_key_col')) {
            uniforms.u_komyo_key_col = {
              type: 'vec4',
              value: [dl.color[0] * dl.intensity, dl.color[1] * dl.intensity, dl.color[2] * dl.intensity, 1],
            };
          }
        }
      }
      const usesInstMatrix = Boolean(translatedMeta?.usesInstMatrix && instMesh);
      if (usesInstMatrix) {
        instMesh.updateWorldMatrix(true, false);
        const w = instMesh.matrixWorld.elements;
        uniforms.u_komyo_mesh_world = { type: 'mat4', value: packMat4Cols(w) };
        uniforms.u_komyo_mesh_world_inv = { type: 'mat4', value: packMat4Cols(invertMat4(w)) };
      }
      const declaredSamplers = isHookSynth
        ? parseGlslSamplerNames(hooksObj.vertex_pars, hooksObj.fragment_pars)
        : parseGlslSamplerNames(glslVs, glslFs);
      if (declaredSamplers) declaredSamplers.delete('u_komyo_inst_attr_tex');
      const textures = extractShaderTextures(uniformsSrc, images, registerTexture3D, warn, declaredSamplers);
      if (instAttrTexSpec && instAttrTexSpec.texId >= 0) {
        textures.u_komyo_inst_attr_tex = { kind: 'scene2_d', index: instAttrTexSpec.texId };
      }
      const customAttrs = translatedMeta?.customAttrs?.length
        ? translatedMeta.customAttrs.slice(0, 4)
        : (meshCtx?.customAttrs ? meshCtx.customAttrs.slice(0, 4) : []);
      const desc = {
        name: source.name || `shader_${slot}`,
        glsl_vs: isHookSynth ? '' : glslVs,
        glsl_fs: isHookSynth ? '' : glslFs,
        uniforms,
        textures,
        custom_attrs: customAttrs,
        supports_skinning: Boolean(meshCtx?.supportsSkinning || translatedMeta?.supportsSkinning),
        supports_morph: Boolean(meshCtx?.supportsMorph || translatedMeta?.supportsMorph),
      };
      if (isHookSynth) {
        desc.base_material = source.userData?.komyoBaseMaterial || (extractMToon(source) ? 'mtoon' : 'pbr');
        desc.hooks = hooksObj;
      }
      if (typeof source.userData?.wgsl === 'string' && source.userData.wgsl.trim().length > 0) {
        desc.wgsl = source.userData.wgsl;
      }
      entry = {
        slot,
        source,
        sourceKey,
        uniformsSrc,
        glslKinds,
        declaredSamplers,
        desc,
        isHookSynth,
        obcFullGlsl: Boolean(obcFullGlsl),
        meshCtx,
        instColorSlot,
        instAttrTexSpec,
        isInst,
        instancedMesh: usesInstMatrix ? instMesh : null,
        receiveShadow: recvShadow,
        liveMatProps: Boolean(obcCaptured?.liveMatProps),
        lastUniformsJson: JSON.stringify(uniforms),
        lastTexturesJson: JSON.stringify(textures),
        lastDefinesJson: JSON.stringify(source.defines || null),
        lastMatVersion: source.version ?? 0,
        disposed: false,
      };
      if (!byVariant) {
        byVariant = new Map();
        rawShaderBySource.set(source, byVariant);
      }
      byVariant.set(cacheKey, entry);
      rawShaderEntries.push(entry);
      if (typeof source.addEventListener === 'function' && !watchedMatDispose.has(source)) {
        watchedMatDispose.add(source);
        onDisposeOnce(source, () => {
          const variants = rawShaderBySource.get(source);
          if (variants) {
            for (const re of variants.values()) {
              if (!re.disposed) {
                re.disposed = true;
                freeRawSlots.push({ slot: re.slot, sourceKey: re.sourceKey });
              }
            }
            rawShaderBySource.delete(source);
          }
          if (typeof material?.evict === 'function') material.evict(source);
        });
      }
      return slot;
    },
  } : null;
  const matRecyclePool = canSetMaterial ? {
    freeIds: freeMatIds,
    isUploaded: () => uploaded,
    onReuse(matId, rec) {
      viewer.setMaterial(matId, JSON.stringify(rec));
    },
    onDispose: onDisposeOnce,
  } : null;
  const material = materials(description, images, warn, canPhysical, rawShaders, matRecyclePool);
  const geometry = new Map(), parts = [];
  const geomCustomAttrNames = new Map();
  const geomCustomAttrExprs = new Map();
  const geomInstAttrTex = new Map();
  const customAttrEntries = [];
  const instAttrTexEntries = [];
  const INST_ATTR_SAMPLER_JSON = JSON.stringify({
    wrap_u: 'clamp_to_edge',
    wrap_v: 'clamp_to_edge',
    filter: 'nearest',
    linear: true,
    mipmaps: false,
  });
  function uploadInstAttrTexSpec(spec) {
    if (!spec || spec.texId >= 0 || !canAddDataTex) return false;
    const bytes = new Uint8Array(spec.data.buffer, spec.data.byteOffset, spec.data.byteLength);
    spec.texId = viewer.addDataTexture(spec.texW, spec.texH, 'rgba32f', bytes, INST_ATTR_SAMPLER_JSON);
    return true;
  }
  const instanceLayerMasks = [];
  let hasCustomLayers = Boolean(
    activeCamera?.layers && typeof activeCamera.layers.mask === 'number' &&
    (activeCamera.layers.mask >>> 0) !== 1,
  );
  const respectShadowFlags = Boolean(options?.respectShadowFlags);
  let shadowsEnabled = options?.shadowsEnabled !== false;
  const meshCastShadow = m => shadowsEnabled && (respectShadowFlags ? Boolean(m?.castShadow) : true);
  const meshReceiveShadow = m => (respectShadowFlags ? Boolean(m?.receiveShadow) : true);
  const sceneLightObjs = [];
  const sceneLightsState = {
    ambient: [0, 0, 0],
    dirs: [],
    hemis: [],
    points: [],
    spots: [],
    shadowBias: 0,
    shadowNormalBias: 0,
    shadowMapSize: null,
    shadowBounds: null,
    spotShadowIndex: null,
    sunDirection: null,
    pack: Array.from({ length: 33 }, () => [0, 0, 0, 0]),
    packClone: Array.from({ length: 33 }, () => [0, 0, 0, 0]),
    version: 1,
    shadowCfgVersion: 1,
    envVersion: 1,
    lastEnvSig: '',
    lightsOnlyJson: null,
  };
  function pushInstance(geomId, matId, mesh) {
    const inst = { geometry: geomId, material: matId };
    const rawMask = mesh?.layers && typeof mesh.layers.mask === 'number'
      ? (mesh.layers.mask >>> 0)
      : null;
    if (rawMask !== null && rawMask !== 1) hasCustomLayers = true;
    instanceLayerMasks.push(rawMask);
    if (Number.isFinite(mesh?.renderOrder) && Math.trunc(mesh.renderOrder) !== 0) {
      inst.render_order = clampI32(mesh.renderOrder);
    }
    if (mesh?.frustumCulled === false) {
      inst.frustum_culled = false;
    }
    if (!meshCastShadow(mesh)) {
      inst.cast_shadow = false;
    }
    description.instances.push(inst);
  }
  const simpleMeshes = [], simpleOffsets = [];
  const instancedMeshes = [], instancedOffsets = [], instancedCounts = [], instancedCaps = [], instancedStarts = [];
  const instancedIsGeom = [], instancedGeomIds = [], instancedMatIds = [], instancedVisRefs = [];
  const batchedMeshes = [];
  const gpuMorphEntries = [];
  const gpuSkinEntries = [];
  const dynamicGeomEntries = [];
  const liveVisEntries = [];
  const liveMatEntries = [];
  const trackedMeshes = new Map();
  const trackedAuxObjects = new Set();
  const poseMeshes = [], poseSources = [], poseStarts = [];
  const lineObjects = [], spriteEntries = [], pointsEntries = [];
  const extractedLights = [];
  const ambientSky = [0, 0, 0], ambientGround = [0, 0, 0];
  let hasAmbient = false;
  let fogConfig = null;
  let bgConfig = null;
  let hdrEnvConfig = null;
  let numFloats = 0, numIndices = 0;

  function isEffectiveVisible(obj) {
    let cur = obj;
    while (cur) {
      if (cur.visible === false) return false;
      if (cur === scene) break;
      cur = cur.parent;
    }
    return true;
  }
  function pushInstanceState(idx, visible, layerMask, renderOrder, frustumCulled = true, castShadow = true) {
    if (!canInstanceState) return;
    const mask = layerMask ?? 0xffffffff;
    const order = renderOrder ?? null;
    if (viewer.setInstanceState.length === 2) {
      const state = {
        visible: Boolean(visible),
        layer_mask: mask,
        render_order: order,
      };
      if (frustumCulled === false) state.frustum_culled = false;
      if (castShadow === false) state.cast_shadow = false;
      viewer.setInstanceState(idx, JSON.stringify(state));
    } else {
      viewer.setInstanceState(idx, Boolean(visible), mask, order);
    }
  }
  function packMorphData(mesh, partSource, attr, morphPosAttrs, geomId) {
    const targetCount = morphPosAttrs.length;
    const vCount = partSource.length;
    const rel = Boolean(mesh.geometry.morphTargetsRelative);
    const basePos = attr.position;
    const baseNorm = attr.normal;
    const posDeltas = new Float32Array(targetCount * vCount * 3);
    const morphNormAttrs = mesh.geometry.morphAttributes?.normal?.length === targetCount && baseNorm
      ? mesh.geometry.morphAttributes.normal
      : null;
    const normalDeltas = morphNormAttrs ? new Float32Array(targetCount * vCount * 3) : new Float32Array(0);
    for (let t = 0; t < targetCount; t++) {
      const mp = morphPosAttrs[t];
      const mn = morphNormAttrs ? morphNormAttrs[t] : null;
      const tOff = t * vCount * 3;
      for (let vi = 0; vi < vCount; vi++) {
        const srcIdx = partSource[vi];
        const o = tOff + vi * 3;
        posDeltas[o] = mp.getX(srcIdx) - (rel ? 0 : basePos.getX(srcIdx));
        posDeltas[o + 1] = mp.getY(srcIdx) - (rel ? 0 : basePos.getY(srcIdx));
        posDeltas[o + 2] = mp.getZ(srcIdx) - (rel ? 0 : basePos.getZ(srcIdx));
        if (mn) {
          normalDeltas[o] = mn.getX(srcIdx) - (rel ? 0 : baseNorm.getX(srcIdx));
          normalDeltas[o + 1] = mn.getY(srcIdx) - (rel ? 0 : baseNorm.getY(srcIdx));
          normalDeltas[o + 2] = mn.getZ(srcIdx) - (rel ? 0 : baseNorm.getZ(srcIdx));
        }
      }
    }
    return {
      mesh,
      geomId,
      targetCount,
      posDeltas,
      normalDeltas,
      weights: new Float32Array(targetCount),
    };
  }
  function extractSkinBuffers(attr, partSource, jointCount) {
    const vCount = partSource.length;
    const joints = new Uint16Array(vCount * 4);
    const weights = new Float32Array(vCount * 4);
    const si = attr.skinIndex, sw = attr.skinWeight;
    const maxJoint = Math.max(0, jointCount - 1);
    for (let i = 0; i < vCount; i++) {
      const s = partSource[i];
      const o = i * 4;
      joints[o] = Math.min(maxJoint, Math.max(0, Math.trunc(si.getX(s))));
      joints[o + 1] = Math.min(maxJoint, Math.max(0, Math.trunc(si.getY(s))));
      joints[o + 2] = Math.min(maxJoint, Math.max(0, Math.trunc(si.getZ(s))));
      joints[o + 3] = Math.min(maxJoint, Math.max(0, Math.trunc(si.getW(s))));
      weights[o] = Math.max(0, sw.getX(s));
      weights[o + 1] = Math.max(0, sw.getY(s));
      weights[o + 2] = Math.max(0, sw.getZ(s));
      weights[o + 3] = Math.max(0, sw.getW(s));
    }
    return { joints, weights };
  }
  function mulMat4(a, b, out, outOff) {
    const a0 = a[0], a1 = a[1], a2 = a[2], a3 = a[3];
    const a4 = a[4], a5 = a[5], a6 = a[6], a7 = a[7];
    const a8 = a[8], a9 = a[9], a10 = a[10], a11 = a[11];
    const a12 = a[12], a13 = a[13], a14 = a[14], a15 = a[15];
    const b0 = b[0], b1 = b[1], b2 = b[2], b3 = b[3];
    const b4 = b[4], b5 = b[5], b6 = b[6], b7 = b[7];
    const b8 = b[8], b9 = b[9], b10 = b[10], b11 = b[11];
    const b12 = b[12], b13 = b[13], b14 = b[14], b15 = b[15];
    out[outOff] = a0 * b0 + a4 * b1 + a8 * b2 + a12 * b3;
    out[outOff + 1] = a1 * b0 + a5 * b1 + a9 * b2 + a13 * b3;
    out[outOff + 2] = a2 * b0 + a6 * b1 + a10 * b2 + a14 * b3;
    out[outOff + 3] = a3 * b0 + a7 * b1 + a11 * b2 + a15 * b3;
    out[outOff + 4] = a0 * b4 + a4 * b5 + a8 * b6 + a12 * b7;
    out[outOff + 5] = a1 * b4 + a5 * b5 + a9 * b6 + a13 * b7;
    out[outOff + 6] = a2 * b4 + a6 * b5 + a10 * b6 + a14 * b7;
    out[outOff + 7] = a3 * b4 + a7 * b5 + a11 * b6 + a15 * b7;
    out[outOff + 8] = a0 * b8 + a4 * b9 + a8 * b10 + a12 * b11;
    out[outOff + 9] = a1 * b8 + a5 * b9 + a9 * b10 + a13 * b11;
    out[outOff + 10] = a2 * b8 + a6 * b9 + a10 * b10 + a14 * b11;
    out[outOff + 11] = a3 * b8 + a7 * b9 + a11 * b10 + a15 * b11;
    out[outOff + 12] = a0 * b12 + a4 * b13 + a8 * b14 + a12 * b15;
    out[outOff + 13] = a1 * b12 + a5 * b13 + a9 * b14 + a13 * b15;
    out[outOff + 14] = a2 * b12 + a6 * b13 + a10 * b14 + a14 * b15;
    out[outOff + 15] = a3 * b12 + a7 * b13 + a11 * b14 + a15 * b15;
  }
  const skinTmpA = new Float32Array(16);
  const skinTmpB = new Float32Array(16);
  const skelRootCache = new WeakMap();
  function sameMat16OrIdent(a, b) {
    if (!a && !b) return true;
    if (!a) return isIdentityMatrix(b);
    if (!b) return isIdentityMatrix(a);
    for (let i = 0; i < 16; i++) {
      if (Math.fround(a[i]) !== Math.fround(b[i])) return false;
    }
    return true;
  }
  function updateSkeletonOnce(skel, updatedSkels) {
    if (!skel || updatedSkels.has(skel)) return;
    updatedSkels.add(skel);
    const bones = skel.bones;
    const n = bones?.length || 0;
    if (n > 0) {
      let cached = skelRootCache.get(skel);
      if (!cached || cached.len !== n || cached.first !== bones[0]) {
        const boneSet = new Set(bones);
        const roots = [];
        for (let i = 0; i < n; i++) {
          const b = bones[i];
          if (b && (!b.parent || !boneSet.has(b.parent))) roots.push(b);
        }
        cached = { len: n, first: bones[0], roots };
        skelRootCache.set(skel, cached);
      }
      const roots = cached.roots;
      for (let i = 0; i < roots.length; i++) {
        roots[i].updateWorldMatrix(true, true);
      }
    }
    if (typeof skel.update === 'function') skel.update();
  }
  function computeBonePalette(mesh, outBuf, updatedSkels) {
    const skel = mesh.skeleton;
    if (updatedSkels) {
      updateSkeletonOnce(skel, updatedSkels);
    } else if (typeof skel.update === 'function') {
      skel.update();
    }
    const bones = skel.bones;
    const invs = skel.boneInverses;
    const attached = mesh.bindMode !== 'detached';
    const bm = mesh.bindMatrix?.elements;
    const bmi = mesh.bindMatrixInverse?.elements;
    const hasBind = Boolean(bm && !isIdentityMatrix(bm));
    const hasBindInv = Boolean(attached && bmi && !isIdentityMatrix(bmi));
    const n = bones.length;
    const skelMats = skel.boneMatrices;
    const hasSkelMats = Boolean(
      typeof skel.update === 'function' &&
      skelMats &&
      skelMats.length >= n * 16 &&
      invs &&
      invs.length >= n,
    );
    if (hasSkelMats && !hasBind && !hasBindInv) {
      outBuf.set(skelMats.subarray(0, n * 16), 0);
      return;
    }
    for (let i = 0; i < n; i++) {
      const dst = i * 16;
      if (hasSkelMats) {
        if (hasBind) {
          for (let mi = 0; mi < 16; mi++) skinTmpA[mi] = skelMats[dst + mi];
          mulMat4(skinTmpA, bm, skinTmpB, 0);
          if (hasBindInv) mulMat4(bmi, skinTmpB, outBuf, dst);
          else outBuf.set(skinTmpB, dst);
        } else {
          for (let mi = 0; mi < 16; mi++) skinTmpA[mi] = skelMats[dst + mi];
          mulMat4(bmi, skinTmpA, outBuf, dst);
        }
        continue;
      }
      const bone = bones[i];
      if (!updatedSkels && bone) bone.updateWorldMatrix(true, false);
      const bw = bone?.matrixWorld?.elements;
      const bi = invs?.[i]?.elements;
      if (bw && bi) {
        if (!hasBind && !hasBindInv) {
          mulMat4(bw, bi, outBuf, dst);
        } else {
          mulMat4(bw, bi, skinTmpA, 0);
          if (hasBind) {
            mulMat4(skinTmpA, bm, skinTmpB, 0);
            if (hasBindInv) mulMat4(bmi, skinTmpB, outBuf, dst);
            else outBuf.set(skinTmpB, dst);
          } else {
            mulMat4(bmi, skinTmpA, outBuf, dst);
          }
        }
      } else {
        outBuf.fill(0, dst, dst + 16);
        outBuf[dst] = 1; outBuf[dst + 5] = 1; outBuf[dst + 10] = 1; outBuf[dst + 15] = 1;
      }
    }
  }
  if (!canEnv) {
    if (scene.fog || scene.background || scene.environment || scene.overrideMaterial) {
      warn('Scene background, environment, fog and override material are ignored.');
    }
  } else {
    if (scene.fog) {
      const fc = scene.fog.color;
      const fogColor = [Math.max(0, fc?.r ?? 0.7), Math.max(0, fc?.g ?? 0.75), Math.max(0, fc?.b ?? 0.82)];
      if (scene.fog.isFog) {
        const near = Math.max(0, Number.isFinite(scene.fog.near) ? scene.fog.near : 1);
        const far = Math.max(near + 1e-3, Number.isFinite(scene.fog.far) ? scene.fog.far : 1000);
        fogConfig = { fog_mode: 'linear', fog_color: fogColor, fog_near: near, fog_far: far };
      } else if (scene.fog.isFogExp2) {
        const density = Math.max(0, Number.isFinite(scene.fog.density) ? scene.fog.density : 0.00025);
        fogConfig = { fog_mode: 'exp2', fog_color: fogColor, fog_density: density };
      } else {
        warn('Unsupported scene fog type was ignored.');
      }
    }
    if (scene.background) {
      const bg = scene.background;
      if (bg.isColor) {
        bgConfig = {
          sky_mode: 'solid',
          sky_color: [Math.max(0, bg.r ?? 0), Math.max(0, bg.g ?? 0), Math.max(0, bg.b ?? 0)],
        };
      } else if (bg.isCubeTexture || bg.isTexture) {
        const texId = images.equirectTexture(bg);
        if (texId !== null) {
          hdrEnvConfig = {
            hdr_env_texture: texId,
            hdr_env_intensity: clamp(scene.backgroundIntensity ?? 1, 0, 10),
            hdr_env_rotation: Number.isFinite(scene.backgroundRotation?.y) ? scene.backgroundRotation.y : 0,
            pmrem_bake: Boolean(bg.isCubeTexture),
          };
        }
      }
    }
    if (scene.environment && !hdrEnvConfig) {
      const envTex = scene.environment;
      if (envTex.isCubeTexture || envTex.isTexture) {
        const texId = images.equirectTexture(envTex);
        if (texId !== null) {
          hdrEnvConfig = {
            hdr_env_texture: texId,
            hdr_env_intensity: clamp(scene.environmentIntensity ?? 1, 0, 10),
            hdr_env_rotation: Number.isFinite(scene.environmentRotation?.y) ? scene.environmentRotation.y : 0,
            pmrem_bake: true,
          };
        }
      }
    }
  }

  const traverseFn = (includeHidden && typeof scene.traverse === 'function')
    ? cb => scene.traverse(cb)
    : cb => scene.traverseVisible(cb);
  traverseFn(mesh => {
    if (mesh.isCamera) {
      if (!activeCamera) {
        activeCamera = mesh;
        if (mesh.layers && typeof mesh.layers.mask === 'number' && (mesh.layers.mask >>> 0) !== 1) {
          hasCustomLayers = true;
        }
      }
      return;
    }
    if (mesh.isLight) {
      trackedAuxObjects.add(mesh);
      if (!canEnv) {
        warn('Scene lights are replaced by the viewer studio.');
      } else {
        sceneLightObjs.push(mesh);
        const intensity = Math.max(0, Number.isFinite(mesh.intensity) ? mesh.intensity : 1);
        const c = mesh.color;
        const rgb = [Math.max(0, c?.r ?? 1), Math.max(0, c?.g ?? 1), Math.max(0, c?.b ?? 1)];
        if (mesh.isAmbientLight) {
          ambientSky[0] += rgb[0] * intensity;
          ambientSky[1] += rgb[1] * intensity;
          ambientSky[2] += rgb[2] * intensity;
          ambientGround[0] += rgb[0] * intensity;
          ambientGround[1] += rgb[1] * intensity;
          ambientGround[2] += rgb[2] * intensity;
          hasAmbient = true;
        } else if (mesh.isHemisphereLight) {
          const g = mesh.groundColor;
          ambientSky[0] += rgb[0] * intensity;
          ambientSky[1] += rgb[1] * intensity;
          ambientSky[2] += rgb[2] * intensity;
          ambientGround[0] += Math.max(0, g?.r ?? 1) * intensity;
          ambientGround[1] += Math.max(0, g?.g ?? 1) * intensity;
          ambientGround[2] += Math.max(0, g?.b ?? 1) * intensity;
          hasAmbient = true;
        } else if (mesh.isDirectionalLight || mesh.isPointLight || mesh.isSpotLight || mesh.isRectAreaLight) {
          if (extractedLights.length >= 128) {
            warn('Scene has more than 128 lights; extra lights were ignored.');
          } else {
            mesh.updateWorldMatrix(true, false);
            const pe = mesh.matrixWorld.elements;
            if (mesh.isDirectionalLight) {
              mesh.target?.updateWorldMatrix(true, false);
              extractedLights.push({
                kind: 'directional',
                direction: unitDir(pe, mesh.target?.matrixWorld?.elements),
                color: rgb,
                intensity,
              });
            } else if (mesh.isPointLight) {
              const range = mesh.distance > 0 && Number.isFinite(mesh.distance) ? mesh.distance : 100;
              extractedLights.push({
                kind: 'point',
                position: [pe[12], pe[13], pe[14]],
                color: rgb,
                intensity,
                range,
              });
            } else if (mesh.isRectAreaLight) {
              const sx = Math.hypot(pe[0], pe[1], pe[2]) || 1;
              const sy = Math.hypot(pe[4], pe[5], pe[6]) || 1;
              const sz = Math.hypot(pe[8], pe[9], pe[10]) || 1;
              const areaRight = [pe[0] / sx, pe[1] / sx, pe[2] / sx];
              const areaUp = [pe[4] / sy, pe[5] / sy, pe[6] / sy];
              const direction = [-pe[8] / sz, -pe[9] / sz, -pe[10] / sz];
              const areaWidth = Math.max(1e-3, (Number.isFinite(mesh.width) ? mesh.width : 1) * sx);
              const areaHeight = Math.max(1e-3, (Number.isFinite(mesh.height) ? mesh.height : 1) * sy);
              extractedLights.push({
                kind: 'area',
                position: [pe[12], pe[13], pe[14]],
                direction,
                color: rgb,
                intensity,
                range: 50,
                area_width: areaWidth,
                area_height: areaHeight,
                area_right: areaRight,
                area_up: areaUp,
              });
            } else {
              mesh.target?.updateWorldMatrix(true, false);
              const range = mesh.distance > 0 && Number.isFinite(mesh.distance) ? mesh.distance : 100;
              const outer = clamp(mesh.angle ?? (Math.PI / 3), 0.001, Math.PI * 0.5);
              const penumbra = clamp(mesh.penumbra ?? 0, 0, 1);
              extractedLights.push({
                kind: 'spot',
                position: [pe[12], pe[13], pe[14]],
                direction: unitDir(pe, mesh.target?.matrixWorld?.elements),
                color: rgb,
                intensity,
                range,
                inner_cone: outer * (1 - penumbra),
                outer_cone: outer,
              });
            }
          }
        } else {
          warn('Unsupported light type was skipped.');
        }
      }
      return;
    }
    if (mesh.isBatchedMesh) {
      const g = mesh.geometry;
      const attr = g?.attributes;
      const overrideMat = canEnv && scene.overrideMaterial ? scene.overrideMaterial : null;
      const matSource = overrideMat || (Array.isArray(mesh.material) ? mesh.material[0] : mesh.material);
      const instInfo = mesh._instanceInfo;
      const geomInfo = mesh._geometryInfo;
      if (!attr?.position || !matSource || matSource.visible === false || !Array.isArray(instInfo) || !Array.isArray(geomInfo)) {
        return;
      }
      const colors = matSource.vertexColors ? attr.color : null;
      const colorData = mesh._colorsTexture?.image?.data || null;
      const colorTint = colorData ? {
        getX: idx => colorData[idx * 4],
        getY: idx => colorData[idx * 4 + 1],
        getZ: idx => colorData[idx * 4 + 2],
      } : null;
      const localGeomIds = new Map();
      const activeIds = [];
      const baseOffset = description.instances.length * 16;
      const sharedMatByGeom = new Map();
      for (let instId = 0; instId < instInfo.length; instId++) {
        const info = instInfo[instId];
        if (!info || !info.active || !info.visible) continue;
        const gIdx = info.geometryIndex;
        const gi = geomInfo[gIdx];
        if (!gi || gi.active === false) continue;
        let mappedGeomId = localGeomIds.get(gIdx);
        if (mappedGeomId === undefined) {
          const rawStart = g.index ? gi.start : gi.vertexStart;
          const rawCount = g.index ? gi.count : gi.vertexCount;
          const length = rawCount - (rawCount % 3);
          if (length <= 0) continue;
          const part = primitive(mesh, rawStart, length, colors, false, warn);
          parts.push(part);
          numFloats += part.vertices.length;
          numIndices += length;
          mappedGeomId = description.geometries.push({
            vertex_count: part.source.length,
            index_count: length,
          }) - 1;
          if (canCustomAttr || canRawShader) {
            const customNames = extractCustomAttrs(g, part.source, mappedGeomId, customAttrEntries, warn);
            geomCustomAttrNames.set(mappedGeomId, customNames);
          }
          localGeomIds.set(gIdx, mappedGeomId);
        }
        if (description.instances.length + 1 > 1_000_000) throw Error('Too many instances.');
        const meshCtx = {
          customAttrs: geomCustomAttrNames.get(mappedGeomId) || [],
          supportsSkinning: false,
          supportsMorph: false,
          customDepthMaterial: mesh.customDepthMaterial || null,
        };
        let matId;
        if (colorTint) {
          matId = material(matSource, colorTint, instId, meshCtx);
        } else {
          matId = sharedMatByGeom.get(mappedGeomId);
          if (matId === undefined) {
            matId = material(matSource, null, 0, meshCtx);
            sharedMatByGeom.set(mappedGeomId, matId);
          }
        }
        pushInstance(mappedGeomId, matId, mesh);
        activeIds.push(instId);
      }
      if (activeIds.length > 0) {
        batchedMeshes.push({ mesh, instanceIds: Uint32Array.from(activeIds), offset: baseOffset });
      }
      return;
    }
    if (mesh.isLine) {
      trackedAuxObjects.add(mesh);
      if (canLines) {
        lineObjects.push({ obj: mesh, scratch: null });
      } else {
        warn('Lines, sprites, points and BatchedMesh are skipped.');
      }
      return;
    }
    if (mesh.isSprite) {
      trackedAuxObjects.add(mesh);
      if (canSprites) {
        const texRef = mesh.material?.map ? images.reference(mesh.material.map) : null;
        spriteEntries.push({ obj: mesh, texRef });
      } else {
        warn('Lines, sprites, points and BatchedMesh are skipped.');
      }
      return;
    }
    if (mesh.isPoints) {
      trackedAuxObjects.add(mesh);
      if (canPoints) {
        const texRef = mesh.material?.map ? images.reference(mesh.material.map) : null;
        pointsEntries.push({ obj: mesh, texRef, scratch: null });
      } else {
        warn('Lines, sprites, points and BatchedMesh are skipped.');
      }
      return;
    }
    if (!mesh.isMesh) return;
    const g = mesh.geometry, attr = g.attributes;
    const isInstGeom = isInstancedGeometryMesh(mesh);
    const isPoolMesh = Boolean(mesh.isInstancedMesh || isInstGeom);
    let count, instCap;
    if (mesh.isInstancedMesh) {
      count = mesh.count;
      instCap = canMutateScene ? Math.max(count, mesh.instanceMatrix?.count ?? count) : count;
    } else if (isInstGeom) {
      const pool = resolveInstancedGeometryPool(g, canMutateScene);
      count = pool.count;
      instCap = pool.cap;
    } else {
      count = 1;
      instCap = 1;
    }
    if (!attr.position || instCap === 0) {
      if (canMutateScene && includeHidden) {
        trackedMeshes.set(mesh, {
          geometry: g || null,
          posCount: attr?.position?.count ?? 0,
          ranges: [],
          skinEntries: [],
          removed: false,
        });
      }
      return;
    }
    if (!Number.isInteger(count) || count < 0 || (mesh.isInstancedMesh && count > mesh.instanceMatrix.count)) {
      throw Error('Invalid instance count.');
    }
    if (mesh.morphTexture) warn('Per-instance morph weights are ignored.');
    const morphPosAttrs = (!isPoolMesh && g.morphAttributes?.position?.length > 0) ? g.morphAttributes.position : null;
    const useGpuSkin = Boolean(
      canGpuSkin && mesh.isSkinnedMesh && mesh.skeleton?.bones?.length > 0 &&
      mesh.skeleton.bones.length <= 256 && attr.skinIndex && attr.skinWeight,
    );
    const useGpuMorph = Boolean(
      canGpuMorph && morphPosAttrs && morphPosAttrs.length <= 256 &&
      (!mesh.isSkinnedMesh || useGpuSkin),
    );
    const animated = (mesh.isSkinnedMesh && !useGpuSkin) || Boolean(morphPosAttrs && !useGpuMorph);
    const owner = (animated || useGpuMorph || useGpuSkin) ? mesh : g;
    if (!geometry.has(owner)) geometry.set(owner, new Map());
    const variants = geometry.get(owner);
    const total = g.index?.count ?? attr.position.count;
    const range = g.drawRange || { start: 0, count: Infinity };
    const overrideMat = canEnv && scene.overrideMaterial ? scene.overrideMaterial : null;
    const grouped = !overrideMat && Array.isArray(mesh.material);
    const groups = grouped ? g.groups : [{ start: 0, count: total }];
    if (!groups.length) warn('Multi-material mesh has no draw groups and was skipped.');
    const initiallyVisible = isEffectiveVisible(mesh);
    const meshLayerMask = mesh.layers && typeof mesh.layers.mask === 'number' ? (mesh.layers.mask >>> 0) : 0xffffffff;
    const meshRenderOrder = Number.isFinite(mesh.renderOrder) && Math.trunc(mesh.renderOrder) !== 0
      ? clampI32(mesh.renderOrder)
      : null;
    for (const group of groups) {
      const m = overrideMat || (grouped ? mesh.material[group.materialIndex] : mesh.material);
      if (!m || m.visible === false) continue;
      const useFullDrawRange = Boolean(canDrawRange && includeHidden && !grouped && total >= 3);
      const start = useFullDrawRange ? 0 : Math.max(0, range.start, group.start);
      const end = useFullDrawRange ? total : Math.min(total, range.start + range.count, group.start + group.count);
      const length = end - start - (end - start) % 3;
      if (length <= 0) continue;
      if (!Number.isSafeInteger(start) || !Number.isSafeInteger(length)) throw Error('Invalid draw range.');
      const colors = m.vertexColors ? attr.color : null;
      const key = [start, length, !!colors, m.displacementMap ? m.displacementMap.id || 1 : 0, (mesh.isInstancedMesh && mesh.instanceColor) ? mesh.id : 0].join('/');
      if (useGpuSkin) {
        const part = primitive(mesh, start, length, colors, false, warn, m);
        const skinBufs = extractSkinBuffers(attr, part.source, mesh.skeleton.bones.length);
        const customAttrPayloads = [];
        let skinCustomNames = [];
        if (canCustomAttr || canRawShader) {
          skinCustomNames = extractCustomAttrs(g, part.source, -1, customAttrPayloads, warn);
        }
        const meshCtx = {
          customAttrs: skinCustomNames.slice(),
          customAttrExprs: skinCustomNames.exprMap || null,
          supportsSkinning: true,
          supportsMorph: Boolean(useGpuMorph),
          customDepthMaterial: mesh.customDepthMaterial || null,
          colorItemSize: attr.color?.itemSize ?? 3,
          receiveShadow: meshReceiveShadow(mesh),
        };
        const matId = material(m, null, 0, meshCtx);
        const pendingMorph = useGpuMorph ? packMorphData(mesh, part.source, attr, morphPosAttrs, -1) : null;
        const effSkinCastShadow = meshCastShadow(mesh);
        const skinEntry = {
          mesh,
          part,
          joints: skinBufs.joints,
          weights: skinBufs.weights,
          jointCount: mesh.skeleton.bones.length,
          matId,
          layerMask: meshLayerMask,
          renderOrder: meshRenderOrder,
          frustumCulled: mesh.frustumCulled !== false,
          initiallyVisible,
          lastCastShadow: effSkinCastShadow,
          customAttrPayloads,
          pendingMorph,
          boneBuf: new Float32Array(mesh.skeleton.bones.length * 16),
          skinId: -1,
          geomId: -1,
          instId: -1,
          lastVisible: initiallyVisible,
          removed: false,
        };
        gpuSkinEntries.push(skinEntry);
        let rec = trackedMeshes.get(mesh);
        if (!rec) {
          rec = { geometry: g || null, posCount: attr.position.count, ranges: [], skinEntries: [], removed: false };
          trackedMeshes.set(mesh, rec);
        }
        rec.skinEntries.push(skinEntry);
        continue;
      }
      if (!variants.has(key)) {
        const preserveAllVerts = Boolean((canMutateScene || canUpdateGeomIndices) && includeHidden && !animated && !grouped && g.index && start === 0 && length <= g.index.count);
        const part = primitive(mesh, start, length, colors, animated, warn, m, preserveAllVerts);
        if (animated) {
          poseMeshes.push(mesh);
          poseSources.push(part.source);
          poseStarts.push(numFloats);
        }
        parts.push(part);
        numFloats += part.vertices.length;
        numIndices += length;
        const gId = description.geometries.push({
          vertex_count: part.source.length, index_count: length,
        }) - 1;
        variants.set(key, gId);
        if (canCustomAttr || canRawShader) {
          const extraIc = (mesh.isInstancedMesh && mesh.instanceColor && canAddDataTex && canRawShader) ? mesh.instanceColor : null;
          const customNames = extractCustomAttrs(g, part.source, gId, customAttrEntries, warn, extraIc, instCap);
          geomCustomAttrNames.set(gId, customNames);
          if (customNames.exprMap) geomCustomAttrExprs.set(gId, customNames.exprMap);
          if (customNames.instAttrTexSpec) {
            geomInstAttrTex.set(gId, customNames.instAttrTexSpec);
            instAttrTexEntries.push(customNames.instAttrTexSpec);
          }
        }
        if (useGpuMorph) {
          gpuMorphEntries.push(packMorphData(mesh, part.source, attr, morphPosAttrs, gId));
        } else if ((canUpdateGeomVerts || canUpdateGeomIndices || canDrawRange || canMutateScene) && !animated) {
          if (g.index && Array.isArray(g.index.updateRanges) && g.index.updateRanges.length > 0 && typeof g.index.clearUpdateRanges === 'function') {
            g.index.clearUpdateRanges();
          }
          dynamicGeomEntries.push({
            geomId: gId,
            geom: g,
            totalIndices: length,
            indexStart: start,
            indexAttr: g.index || null,
            lastIndexVer: g.index?.version ?? 0,
            isIdentitySrc: Boolean(part.isIdentity),
            invSourceMap: null,
            idxScratch: null,
            lastDrawStart: useFullDrawRange ? -1 : (range.start || 0),
            lastDrawCount: useFullDrawRange ? -1 : (Number.isFinite(range.count) ? range.count : length),
            source: part.source,
            colors,
            posAttr: attr.position,
            normAttr: attr.normal || null,
            uvAttr: attr.uv || null,
            lastPosVer: attr.position.version ?? 0,
            lastNormVer: attr.normal?.version ?? 0,
            scratch: null,
          });
        }
      }
      if (description.instances.length + instCap > 1_000_000) throw Error('Too many instances.');
      const instStart = description.instances.length;
      const offset = instStart * 16;
      let instSlotIdx = null;
      if (isPoolMesh) {
        instSlotIdx = instancedMeshes.length;
        instancedMeshes.push(mesh);
        instancedOffsets.push(offset);
        instancedCounts.push(count);
        instancedCaps.push(instCap);
        instancedStarts.push(instStart);
        instancedIsGeom.push(isInstGeom);
      } else {
        simpleMeshes.push(mesh);
        simpleOffsets.push(offset);
      }
      const id = variants.get(key);
      const existingCustomAttrs = (geomCustomAttrNames.get(id) || []).slice();
      const existingCustomExprs = geomCustomAttrExprs.get(id) || null;
      const instAttrTexSpec = geomInstAttrTex.get(id) || null;
      let instanceColorSlot = null;
      if (mesh.isInstancedMesh && mesh.instanceColor && !instAttrTexSpec?.instanceColorExpr && canCustomAttrEx && canRawShader && existingCustomAttrs.length < 4) {
        instanceColorSlot = existingCustomAttrs.length;
        const icData = new Float32Array(instCap * 4);
        for (let i = 0; i < instCap; i++) {
          icData[i * 4] = mesh.instanceColor.getX(i);
          icData[i * 4 + 1] = mesh.instanceColor.getY(i);
          icData[i * 4 + 2] = mesh.instanceColor.getZ(i);
          icData[i * 4 + 3] = 1;
        }
        existingCustomAttrs.push('aInstanceColor');
        geomCustomAttrNames.set(id, existingCustomAttrs);
        customAttrEntries.push({
          geomId: id,
          slot: instanceColorSlot,
          name: 'aInstanceColor',
          data: icData,
          divisor: 1,
          attr: mesh.instanceColor,
          lastVer: mesh.instanceColor.version ?? 0,
          isInstanced: true,
          isInstanceColor: true,
          cap: instCap,
          removed: false,
        });
      }
      const meshCtx = {
        customAttrs: existingCustomAttrs,
        customAttrExprs: existingCustomExprs,
        instAttrTexSpec,
        instanceColorExpr: instAttrTexSpec?.instanceColorExpr || null,
        isInstanced: Boolean(mesh.isInstancedMesh),
        instancedMesh: mesh.isInstancedMesh ? mesh : null,
        supportsSkinning: Boolean(mesh.isSkinnedMesh || (attr.skinIndex && attr.skinWeight)),
        supportsMorph: Boolean(morphPosAttrs && morphPosAttrs.length > 0),
        customDepthMaterial: mesh.customDepthMaterial || null,
        instanceColorSlot,
        colorItemSize: attr.color?.itemSize ?? 3,
        receiveShadow: meshReceiveShadow(mesh),
      };
      const hasGpuInstColor = instanceColorSlot !== null || Boolean(instAttrTexSpec?.instanceColorExpr);
      const shared = (mesh.instanceColor && !hasGpuInstColor)
        ? null
        : material(m, null, 0, meshCtx);
      const effFrustumCulled = (isInstGeom || Boolean(instAttrTexSpec)) ? false : (mesh.frustumCulled !== false);
      const effCastShadow = meshCastShadow(mesh);
      const instPushProxy = (isInstGeom || Boolean(instAttrTexSpec))
        ? { layers: mesh.layers, renderOrder: mesh.renderOrder, frustumCulled: false, castShadow: mesh.castShadow }
        : mesh;
      for (let i = 0; i < instCap; i++) {
        const matId = shared ?? material(m, mesh.instanceColor, i, meshCtx);
        pushInstance(id, matId, instPushProxy);
      }
      let visEntry = null;
      if (canInstanceState) {
        visEntry = {
          mesh,
          instStart,
          count: instCap,
          activeCount: count,
          lastVisible: initiallyVisible,
          lastCastShadow: effCastShadow,
          layerMask: meshLayerMask,
          renderOrder: meshRenderOrder,
          frustumCulled: effFrustumCulled,
          removed: false,
        };
        liveVisEntries.push(visEntry);
      }
      if (isPoolMesh) {
        instancedGeomIds.push(id);
        instancedMatIds.push(shared ?? description.instances[instStart].material);
        instancedVisRefs.push(visEntry);
      }
      let matEntry = null;
      if (canMutateScene && !isPoolMesh && !grouped && !overrideMat) {
        matEntry = {
          mesh,
          instIndex: instStart,
          meshCtx,
          lastMaterial: m,
          removed: false,
        };
        liveMatEntries.push(matEntry);
      }
      let rec = trackedMeshes.get(mesh);
      if (!rec) {
        rec = { geometry: g || null, posCount: attr.position.count, ranges: [], skinEntries: [], removed: false };
        trackedMeshes.set(mesh, rec);
      }
      rec.ranges.push({ instStart, count: instCap, visEntry, matEntry, instSlotIdx });
    }
  });

  if (hasCustomLayers) {
    for (let i = 0; i < description.instances.length; i++) {
      const mask = instanceLayerMasks[i];
      if (mask !== null && mask !== undefined) {
        description.instances[i].layer_mask = mask;
      }
    }
  }
  let hasOverlays = lineObjects.length > 0 || spriteEntries.length > 0 || pointsEntries.length > 0;
  let lastLineSlots = 0, lastSpriteSlots = 0, lastPointsSlots = 0;
  const hasHolderOnly = !description.instances.length && (includeHidden || hasOverlays || gpuSkinEntries.length > 0);
  if (!description.instances.length) {
    if (!hasHolderOnly) throw Error('No visible triangles in the scene.');
    const holderVerts = new Float32Array([
      0, -1e6, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0,
      1e-4, -1e6, 0, 0, 1, 0, 1, 0, 0, 0, 0, 0,
      0, -1e6, 1e-4, 0, 1, 0, 0, 1, 0, 0, 0, 0,
    ]);
    const holderIdx = new Uint32Array([0, 1, 2]);
    parts.push({ vertices: holderVerts, indices: holderIdx, source: new Uint32Array([0, 1, 2]) });
    numFloats += holderVerts.length;
    numIndices += 3;
    const gId = description.geometries.push({ vertex_count: 3, index_count: 3 }) - 1;
    const mId = description.materials.push({
      name: '', base_color: [0, 0, 0, 0], metallic: 0, roughness: 1, emissive: [0, 0, 0],
      base_map: null, normal_map: null, mr_map: null, emissive_map: null,
      normal_scale: 1, alpha_cutoff: 0.5, blend: false, double_sided: false, unlit: true,
    }) - 1;
    description.instances.push({ geometry: gId, material: mId });
  }
  const vertices = new Float32Array(numFloats), indices = new Uint32Array(numIndices);
  let v = 0, j = 0;
  for (const part of parts) {
    vertices.set(part.vertices, v);
    indices.set(part.indices, j);
    v += part.vertices.length;
    j += part.indices.length;
  }
  let matrices = new Float32Array(description.instances.length * 16);
  fillIdentityRange(matrices, 0);
  let syncMatrices = matrices;
  let simpleCount = simpleMeshes.length;
  let instancedCount = instancedMeshes.length;
  const batchedCount = batchedMeshes.length;
  const gpuMorphCount = gpuMorphEntries.length;
  const poseCount = poseMeshes.length;
  let simpleOffsetArr = Uint32Array.from(simpleOffsets);
  let instancedOffsetArr = Uint32Array.from(instancedOffsets);
  let instancedCountArr = Uint32Array.from(instancedCounts);
  let instancedCapArr = Uint32Array.from(instancedCaps);
  let instancedStartArr = Uint32Array.from(instancedStarts);
  let instancedMatVer = new Int32Array(instancedCount).fill(-1);
  let instancedNodeIdx = new Int32Array(instancedCount).fill(-1);
  const instancedRemoved = new Array(instancedCount).fill(false);
  const posePoint = poseCount > 0 ? poseMeshes[0].position.clone() : null;

  // Track unique ancestor-to-mesh nodes in parent-before-child order so static
  // subtrees skip redundant matrix compositions and multiplications on sync().
  const nodes = [];
  const nodeExpectedParent = [];
  const nodeIndex = new Map();
  let nodeParents = null, trs = null, dirty = null, identity = null, hasChild = null, simpleNodeIdx = null;
  let pos3 = null;
  let hasPrivateQuat = false, isFlatDirect = false, isUnitQS = false;
  if (poseCount === 0) {
    const parentIdxList = [];
    const registerNode = obj => {
      const existing = nodeIndex.get(obj);
      if (existing !== undefined) return existing;
      const pIdx = obj !== scene && obj.parent ? registerNode(obj.parent) : -1;
      const idx = nodes.length;
      nodeIndex.set(obj, idx);
      nodes.push(obj);
      parentIdxList.push(pIdx);
      nodeExpectedParent.push(obj.parent);
      return idx;
    };
    registerNode(scene);
    simpleNodeIdx = new Int32Array(simpleCount);
    for (let i = 0; i < simpleCount; i++) simpleNodeIdx[i] = registerNode(simpleMeshes[i]);
    for (let i = 0; i < instancedCount; i++) instancedNodeIdx[i] = registerNode(instancedMeshes[i]);
    for (let i = 0; i < batchedCount; i++) registerNode(batchedMeshes[i].mesh);
    const nodeCount = nodes.length;
    nodeParents = Int32Array.from(parentIdxList);
    hasChild = new Uint8Array(nodeCount);
    hasPrivateQuat = true;
    for (let k = 0; k < nodeCount; k++) {
      if (typeof nodes[k].quaternion?._x !== 'number') hasPrivateQuat = false;
      if (k > 0 && nodeParents[k] >= 0) hasChild[nodeParents[k]] = 1;
    }
    if (instancedCount === 0 && batchedCount === 0 && gpuMorphCount === 0 &&
        gpuSkinEntries.length === 0 && rawShaderEntries.length === 0 &&
        !(canLayerMask && activeCamera) && !includeHidden &&
        !hasOverlays && simpleCount === nodeCount - 1 && hasPrivateQuat) {
      isFlatDirect = true;
      for (let i = 0; i < simpleCount; i++) {
        if (simpleMeshes[i] !== nodes[i + 1] || simpleMeshes[i].parent !== scene || simpleOffsetArr[i] !== i * 16) {
          isFlatDirect = false;
          break;
        }
      }
    }
    trs = new Float64Array(nodeCount * 10);
    trs.fill(NaN);
    dirty = new Uint8Array(nodeCount);
    identity = new Uint8Array(nodeCount);
  }

  const parentWorld = new Float64Array(16);
  parentWorld.fill(NaN);
  let hadParent = false;
  let initialized = false;

  function checkSceneParent() {
    const p = scene.parent;
    if (!p) {
      if (hadParent) {
        hadParent = false;
        parentWorld.fill(NaN);
        return true;
      }
      return false;
    }
    p.updateWorldMatrix(true, false);
    const e = p.matrixWorld.elements;
    let changed = !hadParent;
    for (let i = 0; i < 16; i++) {
      if (e[i] !== parentWorld[i]) {
        parentWorld[i] = e[i];
        changed = true;
      }
    }
    hadParent = true;
    return changed;
  }

  function sanitizeAffineMat4(arr, o) {
    const a00 = arr[o], a01 = arr[o + 1], a02 = arr[o + 2];
    const a10 = arr[o + 4], a11 = arr[o + 5], a12 = arr[o + 6];
    const a20 = arr[o + 8], a21 = arr[o + 9], a22 = arr[o + 10];
    const det = a00 * (a11 * a22 - a12 * a21) - a10 * (a01 * a22 - a02 * a21) + a20 * (a01 * a12 - a02 * a11);
    const tx = arr[o + 12], ty = arr[o + 13], tz = arr[o + 14];
    const ok = Number.isFinite(det) && Math.abs(det) > 1e-18 &&
      Number.isFinite(tx) && Number.isFinite(ty) && Number.isFinite(tz) &&
      arr[o + 3] === 0 && arr[o + 7] === 0 && arr[o + 11] === 0 && arr[o + 15] === 1;
    if (!ok) {
      const s = 1e-4;
      arr[o] = s; arr[o + 1] = 0; arr[o + 2] = 0; arr[o + 3] = 0;
      arr[o + 4] = 0; arr[o + 5] = s; arr[o + 6] = 0; arr[o + 7] = 0;
      arr[o + 8] = 0; arr[o + 9] = 0; arr[o + 10] = s; arr[o + 11] = 0;
      arr[o + 12] = Number.isFinite(tx) ? tx : 0;
      arr[o + 13] = Number.isFinite(ty) ? ty : 0;
      arr[o + 14] = Number.isFinite(tz) ? tz : 0;
      arr[o + 15] = 1;
    }
  }
  function fillIdentityRange(buf, from) {
    for (let o = from; o < buf.length; o += 16) {
      buf[o] = 1; buf[o + 5] = 1; buf[o + 10] = 1; buf[o + 15] = 1;
    }
  }
  function sanitizeAllMatrices(buf) {
    for (let o = 0; o < buf.length; o += 16) sanitizeAffineMat4(buf, o);
  }

  function growInstancedPool(k, neededCount) {
    if (!canMutateScene || !instancedIsGeom[k]) return false;
    const mesh = instancedMeshes[k];
    const oldStart = instancedStartArr[k];
    const oldCap = instancedCapArr[k];
    const nextCap = Math.min(250_000, Math.max(neededCount, oldCap * 2, 16));
    if (nextCap < neededCount) return false;
    const geomId = instancedGeomIds[k];
    const matId = instancedMatIds[k];
    const vis = isEffectiveVisible(mesh);
    const layerMask = mesh.layers && typeof mesh.layers.mask === 'number' ? (mesh.layers.mask >>> 0) : 0xffffffff;
    const renderOrder = Number.isFinite(mesh.renderOrder) && Math.trunc(mesh.renderOrder) !== 0
      ? clampI32(mesh.renderOrder)
      : null;
    mesh.updateWorldMatrix(true, false);
    const xform = Array.from(mesh.matrixWorld.elements);
    const ops = [];
    for (let i = 0; i < oldCap; i++) ops.push({ op: 'remove_instance', index: oldStart + i });
    for (let i = 0; i < nextCap; i++) {
      ops.push({
        op: 'add_instance',
        geometry: geomId,
        material: matId,
        transform: xform,
        state: {
          visible: vis && (i < neededCount),
          layer_mask: layerMask,
          render_order: renderOrder,
          frustum_culled: false,
        },
      });
    }
    const receipt = JSON.parse(viewer.mutateScene(JSON.stringify(ops)));
    const newStart = receipt?.instance_ids?.[0];
    if (!Number.isInteger(newStart)) return false;
    description.instances.length = Math.max(description.instances.length, newStart + nextCap);
    isFlatDirect = false;
    isUnitQS = false;
    growTransformBuffers(newStart + nextCap);
    instancedStartArr[k] = newStart;
    instancedOffsetArr[k] = newStart * 16;
    instancedCapArr[k] = nextCap;
    instancedCountArr[k] = neededCount;
    instancedMatVer[k] = -1;
    const ve = instancedVisRefs[k];
    if (ve) {
      ve.instStart = newStart;
      ve.count = nextCap;
      ve.activeCount = neededCount;
      ve.lastVisible = vis;
    }
    const rec = trackedMeshes.get(mesh);
    if (rec) {
      for (const r of rec.ranges) {
        if (r.instSlotIdx === k) {
          r.instStart = newStart;
          r.count = nextCap;
        }
      }
    }
    return true;
  }

  function writeInstanced(forceAll = false) {
    let anyChanged = false;
    for (let k = 0; k < instancedCount; k++) {
      if (instancedRemoved[k]) continue;
      const mesh = instancedMeshes[k];
      const isGeom = Boolean(instancedIsGeom[k]);
      let cap = instancedCapArr[k];
      let count = instancedCountArr[k];
      const desired = isGeom ? resolveInstancedGeometryCount(mesh.geometry, cap) : mesh.count;
      let countChanged = false;
      if (desired !== count) {
        countChanged = true;
        if (isGeom && desired > cap) {
          if (!growInstancedPool(k, desired)) {
            throw Error('Instance count changed. Import the scene again.');
          }
          cap = instancedCapArr[k];
          count = instancedCountArr[k];
        } else {
          if ((!canInstanceRangeVisible && !canMutateScene) || desired < 0 || desired > cap) {
            throw Error('Instance count changed. Import the scene again.');
          }
          count = desired;
          instancedCountArr[k] = count;
          const vis = isEffectiveVisible(mesh);
          const effCount = vis ? count : 0;
          if (canInstanceRangeVisible) {
            viewer.setInstanceRangeVisible(instancedStartArr[k], effCount, cap);
          } else {
            viewer.mutateScene(JSON.stringify([{
              op: 'set_instance_range_visible',
              start: instancedStartArr[k],
              count: cap,
              active_count: effCount,
            }]));
          }
          for (let vi = 0; vi < liveVisEntries.length; vi++) {
            if (liveVisEntries[vi].mesh === mesh && liveVisEntries[vi].instStart === instancedStartArr[k]) {
              liveVisEntries[vi].activeCount = count;
              liveVisEntries[vi].lastVisible = vis;
            }
          }
        }
      }
      const nIdx = instancedNodeIdx[k];
      const worldDirty = forceAll || !initialized || !dirty || nIdx < 0 || dirty[nIdx] === 1;
      const base = instancedOffsetArr[k];
      const w = mesh.matrixWorld.elements;
      if (isGeom) {
        if (!countChanged && !worldDirty && instancedMatVer[k] === 0) continue;
        instancedMatVer[k] = 0;
        anyChanged = true;
        for (let i = 0; i < count; i++) {
          copyMatrix(w, matrices, base + i * 16);
        }
        for (let i = count; i < cap; i++) {
          const o = base + i * 16;
          matrices[o] = 1; matrices[o + 1] = 0; matrices[o + 2] = 0; matrices[o + 3] = 0;
          matrices[o + 4] = 0; matrices[o + 5] = 1; matrices[o + 6] = 0; matrices[o + 7] = 0;
          matrices[o + 8] = 0; matrices[o + 9] = 0; matrices[o + 10] = 1; matrices[o + 11] = 0;
          matrices[o + 12] = 0; matrices[o + 13] = 0; matrices[o + 14] = 0; matrices[o + 15] = 1;
        }
        for (let i = 0; i < count; i++) sanitizeAffineMat4(matrices, base + i * 16);
        continue;
      }
      const curVer = typeof mesh.instanceMatrix?.version === 'number' ? (mesh.instanceMatrix.version | 0) : -1;
      if (!countChanged && !worldDirty && curVer >= 0 && curVer === instancedMatVer[k]) {
        if (count > 8) continue;
        // For tiny pools (count <= 8), guard against in-place array edits without needsUpdate
        // by checking whether any output matrix float actually differs before flagging dirty.
        const srcSmall = mesh.instanceMatrix.array;
        let sameSmall = true;
        if (isIdentityMatrix(w)) {
          for (let i = 0, n = count * 16; i < n; i++) {
            if (matrices[base + i] !== Math.fround(srcSmall[i])) { sameSmall = false; break; }
          }
        } else {
          const w0 = w[0], w1 = w[1], w2 = w[2], w3 = w[3];
          const w4 = w[4], w5 = w[5], w6 = w[6], w7 = w[7];
          const w8 = w[8], w9 = w[9], w10 = w[10], w11 = w[11];
          const w12 = w[12], w13 = w[13], w14 = w[14], w15 = w[15];
          for (let i = 0; i < count && sameSmall; i++) {
            const s = i * 16, o = base + s;
            const b0 = srcSmall[s], b1 = srcSmall[s + 1], b2 = srcSmall[s + 2], b3 = srcSmall[s + 3];
            const b4 = srcSmall[s + 4], b5 = srcSmall[s + 5], b6 = srcSmall[s + 6], b7 = srcSmall[s + 7];
            const b8 = srcSmall[s + 8], b9 = srcSmall[s + 9], b10 = srcSmall[s + 10], b11 = srcSmall[s + 11];
            const b12 = srcSmall[s + 12], b13 = srcSmall[s + 13], b14 = srcSmall[s + 14], b15 = srcSmall[s + 15];
            if (matrices[o] !== Math.fround(w0 * b0 + w4 * b1 + w8 * b2 + w12 * b3) ||
                matrices[o + 1] !== Math.fround(w1 * b0 + w5 * b1 + w9 * b2 + w13 * b3) ||
                matrices[o + 2] !== Math.fround(w2 * b0 + w6 * b1 + w10 * b2 + w14 * b3) ||
                matrices[o + 3] !== Math.fround(w3 * b0 + w7 * b1 + w11 * b2 + w15 * b3) ||
                matrices[o + 4] !== Math.fround(w0 * b4 + w4 * b5 + w8 * b6 + w12 * b7) ||
                matrices[o + 5] !== Math.fround(w1 * b4 + w5 * b5 + w9 * b6 + w13 * b7) ||
                matrices[o + 6] !== Math.fround(w2 * b4 + w6 * b5 + w10 * b6 + w14 * b7) ||
                matrices[o + 7] !== Math.fround(w3 * b4 + w7 * b5 + w11 * b6 + w15 * b7) ||
                matrices[o + 8] !== Math.fround(w0 * b8 + w4 * b9 + w8 * b10 + w12 * b11) ||
                matrices[o + 9] !== Math.fround(w1 * b8 + w5 * b9 + w9 * b10 + w13 * b11) ||
                matrices[o + 10] !== Math.fround(w2 * b8 + w6 * b9 + w10 * b10 + w14 * b11) ||
                matrices[o + 11] !== Math.fround(w3 * b8 + w7 * b9 + w11 * b10 + w15 * b11) ||
                matrices[o + 12] !== Math.fround(w0 * b12 + w4 * b13 + w8 * b14 + w12 * b15) ||
                matrices[o + 13] !== Math.fround(w1 * b12 + w5 * b13 + w9 * b14 + w13 * b15) ||
                matrices[o + 14] !== Math.fround(w2 * b12 + w6 * b13 + w10 * b14 + w14 * b15) ||
                matrices[o + 15] !== Math.fround(w3 * b12 + w7 * b13 + w11 * b14 + w15 * b15)) {
              sameSmall = false;
            }
          }
        }
        if (sameSmall) continue;
      }
      instancedMatVer[k] = curVer;
      anyChanged = true;
      const src = mesh.instanceMatrix.array;
      if (isIdentityMatrix(w)) {
        matrices.set(src.subarray(0, count * 16), base);
      } else {
        const w0 = w[0], w1 = w[1], w2 = w[2], w3 = w[3];
        const w4 = w[4], w5 = w[5], w6 = w[6], w7 = w[7];
        const w8 = w[8], w9 = w[9], w10 = w[10], w11 = w[11];
        const w12 = w[12], w13 = w[13], w14 = w[14], w15 = w[15];
        for (let i = 0; i < count; i++) {
          const s = i * 16, o = base + s;
          const b0 = src[s], b1 = src[s + 1], b2 = src[s + 2], b3 = src[s + 3];
          const b4 = src[s + 4], b5 = src[s + 5], b6 = src[s + 6], b7 = src[s + 7];
          const b8 = src[s + 8], b9 = src[s + 9], b10 = src[s + 10], b11 = src[s + 11];
          const b12 = src[s + 12], b13 = src[s + 13], b14 = src[s + 14], b15 = src[s + 15];
          matrices[o] = w0 * b0 + w4 * b1 + w8 * b2 + w12 * b3;
          matrices[o + 1] = w1 * b0 + w5 * b1 + w9 * b2 + w13 * b3;
          matrices[o + 2] = w2 * b0 + w6 * b1 + w10 * b2 + w14 * b3;
          matrices[o + 3] = w3 * b0 + w7 * b1 + w11 * b2 + w15 * b3;
          matrices[o + 4] = w0 * b4 + w4 * b5 + w8 * b6 + w12 * b7;
          matrices[o + 5] = w1 * b4 + w5 * b5 + w9 * b6 + w13 * b7;
          matrices[o + 6] = w2 * b4 + w6 * b5 + w10 * b6 + w14 * b7;
          matrices[o + 7] = w3 * b4 + w7 * b5 + w11 * b6 + w15 * b7;
          matrices[o + 8] = w0 * b8 + w4 * b9 + w8 * b10 + w12 * b11;
          matrices[o + 9] = w1 * b8 + w5 * b9 + w9 * b10 + w13 * b11;
          matrices[o + 10] = w2 * b8 + w6 * b9 + w10 * b10 + w14 * b11;
          matrices[o + 11] = w3 * b8 + w7 * b9 + w11 * b10 + w15 * b11;
          matrices[o + 12] = w0 * b12 + w4 * b13 + w8 * b14 + w12 * b15;
          matrices[o + 13] = w1 * b12 + w5 * b13 + w9 * b14 + w13 * b15;
          matrices[o + 14] = w2 * b12 + w6 * b13 + w10 * b14 + w14 * b15;
          matrices[o + 15] = w3 * b12 + w7 * b13 + w11 * b14 + w15 * b15;
        }
      }
      for (let i = count; i < cap; i++) {
        const o = base + i * 16;
        matrices[o] = 1; matrices[o + 1] = 0; matrices[o + 2] = 0; matrices[o + 3] = 0;
        matrices[o + 4] = 0; matrices[o + 5] = 1; matrices[o + 6] = 0; matrices[o + 7] = 0;
        matrices[o + 8] = 0; matrices[o + 9] = 0; matrices[o + 10] = 1; matrices[o + 11] = 0;
        matrices[o + 12] = 0; matrices[o + 13] = 0; matrices[o + 14] = 0; matrices[o + 15] = 1;
      }
      for (let i = 0; i < count; i++) sanitizeAffineMat4(matrices, base + i * 16);
    }
    return anyChanged;
  }

  function writeBatched() {
    const tmpMat = { elements: new Float32Array(16) };
    for (let k = 0; k < batchedCount; k++) {
      const { mesh, instanceIds, offset } = batchedMeshes[k];
      const texData = mesh._matricesTexture?.image?.data || null;
      const w = mesh.matrixWorld.elements;
      const wIdent = isIdentityMatrix(w);
      const w0 = w[0], w1 = w[1], w2 = w[2], w3 = w[3];
      const w4 = w[4], w5 = w[5], w6 = w[6], w7 = w[7];
      const w8 = w[8], w9 = w[9], w10 = w[10], w11 = w[11];
      const w12 = w[12], w13 = w[13], w14 = w[14], w15 = w[15];
      for (let i = 0; i < instanceIds.length; i++) {
        const instId = instanceIds[i];
        const o = offset + i * 16;
        let b, s;
        if (texData && (instId + 1) * 16 <= texData.length) {
          b = texData;
          s = instId * 16;
        } else {
          mesh.getMatrixAt(instId, tmpMat);
          b = tmpMat.elements;
          s = 0;
        }
        if (wIdent) {
          for (let j = 0; j < 16; j++) matrices[o + j] = b[s + j];
        } else {
          const b0 = b[s], b1 = b[s + 1], b2 = b[s + 2], b3 = b[s + 3];
          const b4 = b[s + 4], b5 = b[s + 5], b6 = b[s + 6], b7 = b[s + 7];
          const b8 = b[s + 8], b9 = b[s + 9], b10 = b[s + 10], b11 = b[s + 11];
          const b12 = b[s + 12], b13 = b[s + 13], b14 = b[s + 14], b15 = b[s + 15];
          matrices[o] = w0 * b0 + w4 * b1 + w8 * b2 + w12 * b3;
          matrices[o + 1] = w1 * b0 + w5 * b1 + w9 * b2 + w13 * b3;
          matrices[o + 2] = w2 * b0 + w6 * b1 + w10 * b2 + w14 * b3;
          matrices[o + 3] = w3 * b0 + w7 * b1 + w11 * b2 + w15 * b3;
          matrices[o + 4] = w0 * b4 + w4 * b5 + w8 * b6 + w12 * b7;
          matrices[o + 5] = w1 * b4 + w5 * b5 + w9 * b6 + w13 * b7;
          matrices[o + 6] = w2 * b4 + w6 * b5 + w10 * b6 + w14 * b7;
          matrices[o + 7] = w3 * b4 + w7 * b5 + w11 * b6 + w15 * b7;
          matrices[o + 8] = w0 * b8 + w4 * b9 + w8 * b10 + w12 * b11;
          matrices[o + 9] = w1 * b8 + w5 * b9 + w9 * b10 + w13 * b11;
          matrices[o + 10] = w2 * b8 + w6 * b9 + w10 * b10 + w14 * b11;
          matrices[o + 11] = w3 * b8 + w7 * b9 + w11 * b10 + w15 * b11;
          matrices[o + 12] = w0 * b12 + w4 * b13 + w8 * b14 + w12 * b15;
          matrices[o + 13] = w1 * b12 + w5 * b13 + w9 * b14 + w13 * b15;
          matrices[o + 14] = w2 * b12 + w6 * b13 + w10 * b14 + w14 * b15;
          matrices[o + 15] = w3 * b12 + w7 * b13 + w11 * b14 + w15 * b15;
        }
      }
    }
  }

  const manualNodeWorlds = new Map();
  const lastRootWorld = new Float64Array(16).fill(NaN);
  function update() {
    const rootForce = scene.parent === null && !hadParent ? false : checkSceneParent();
    if (poseCount === 0) {
      let reparented = false;
      let anyDirty = false;
      const nodeCount = nodes.length;
      // Peel root (k = 0) so the child loop stays monomorphic for flat Mesh scenes.
      {
        let localDirty = false;
        if (scene.matrixAutoUpdate) {
          const p = scene.position, q = scene.quaternion, s = scene.scale;
          const px = p.x, py = p.y, pz = p.z;
          const qx = hasPrivateQuat ? q._x : q.x;
          const qy = hasPrivateQuat ? q._y : q.y;
          const qz = hasPrivateQuat ? q._z : q.z;
          const qw = hasPrivateQuat ? q._w : q.w;
          const sx = s.x, sy = s.y, sz = s.z;
          if (px !== trs[0] || py !== trs[1] || pz !== trs[2] ||
              qx !== trs[3] || qy !== trs[4] || qz !== trs[5] || qw !== trs[6] ||
              sx !== trs[7] || sy !== trs[8] || sz !== trs[9]) {
            trs[0] = px; trs[1] = py; trs[2] = pz;
            trs[3] = qx; trs[4] = qy; trs[5] = qz; trs[6] = qw;
            trs[7] = sx; trs[8] = sy; trs[9] = sz;
            scene.updateMatrix();
            localDirty = true;
          }
        } else {
          trs[0] = NaN;
        }
        if (localDirty || scene.matrixWorldNeedsUpdate || rootForce || !initialized) {
          if (scene.matrixWorldAutoUpdate === true) {
            if (scene.parent === null) {
              scene.matrixWorld.copy(scene.matrix);
            } else {
              scene.matrixWorld.multiplyMatrices(scene.parent.matrixWorld, scene.matrix);
            }
          }
          scene.matrixWorldNeedsUpdate = false;
          const rw = scene.matrixWorld.elements;
          for (let i = 0; i < 16; i++) lastRootWorld[i] = rw[i];
          if (hasChild[0] === 1) identity[0] = isIdentityMatrix(rw) ? 1 : 0;
          dirty[0] = 1;
          anyDirty = true;
        } else if (scene.matrixWorldAutoUpdate !== true) {
          const rw = scene.matrixWorld.elements;
          let rootChanged = false;
          for (let i = 0; i < 16; i++) {
            if (rw[i] !== lastRootWorld[i]) { rootChanged = true; break; }
          }
          if (rootChanged) {
            for (let i = 0; i < 16; i++) lastRootWorld[i] = rw[i];
            if (hasChild[0] === 1) identity[0] = isIdentityMatrix(rw) ? 1 : 0;
            dirty[0] = 1;
            anyDirty = true;
          } else {
            dirty[0] = 0;
          }
        } else {
          dirty[0] = 0;
        }
      }
      if (isFlatDirect && initialized && dirty[0] === 0 && identity[0] === 1) {
        const first = findFirstDirtyFlat(scene, simpleMeshes, trs, simpleCount);
        if (first === simpleCount) return false;
        if (first >= 0 && updateFlatFrom(first, scene, simpleMeshes, trs, matrices, simpleCount)) return true;
      }
      for (let k = 1, c = 10; k < nodeCount; k++, c += 10) {
        const node = nodes[k];
        const pIdx = nodeParents[k];
        if (node.parent !== nodeExpectedParent[k]) {
          reparented = true;
          break;
        }
        const parentDirty = pIdx < 0 ? rootForce : dirty[pIdx] === 1;
        let localDirty = false;
        if (node.matrixAutoUpdate) {
          const p = node.position, q = node.quaternion, s = node.scale;
          const px = p.x, py = p.y, pz = p.z;
          const qx = hasPrivateQuat ? q._x : q.x;
          const qy = hasPrivateQuat ? q._y : q.y;
          const qz = hasPrivateQuat ? q._z : q.z;
          const qw = hasPrivateQuat ? q._w : q.w;
          const sx = s.x, sy = s.y, sz = s.z;
          if (px !== trs[c] || py !== trs[c + 1] || pz !== trs[c + 2] ||
              qx !== trs[c + 3] || qy !== trs[c + 4] || qz !== trs[c + 5] || qw !== trs[c + 6] ||
              sx !== trs[c + 7] || sy !== trs[c + 8] || sz !== trs[c + 9]) {
            trs[c] = px; trs[c + 1] = py; trs[c + 2] = pz;
            trs[c + 3] = qx; trs[c + 4] = qy; trs[c + 5] = qz; trs[c + 6] = qw;
            trs[c + 7] = sx; trs[c + 8] = sy; trs[c + 9] = sz;
            node.updateMatrix();
            localDirty = true;
          }
        } else {
          trs[c] = NaN;
        }
        if (localDirty || node.matrixWorldNeedsUpdate || parentDirty || !initialized) {
          if (node.matrixWorldAutoUpdate === true) {
            if (node.parent === null || (pIdx >= 0 && identity[pIdx] === 1)) {
              node.matrixWorld.copy(node.matrix);
            } else {
              node.matrixWorld.multiplyMatrices(node.parent.matrixWorld, node.matrix);
            }
          }
          node.matrixWorldNeedsUpdate = false;
          if (hasChild[k] === 1) identity[k] = isIdentityMatrix(node.matrixWorld.elements) ? 1 : 0;
          dirty[k] = 1;
          anyDirty = true;
        } else if (node.matrixWorldAutoUpdate !== true) {
          const nw = node.matrixWorld.elements;
          let prev = manualNodeWorlds.get(k);
          let manualChanged = false;
          if (!prev) {
            prev = new Float32Array(16);
            for (let mi = 0; mi < 16; mi++) prev[mi] = nw[mi];
            manualNodeWorlds.set(k, prev);
            manualChanged = true;
          } else {
            for (let mi = 0; mi < 16; mi++) {
              if (prev[mi] !== Math.fround(nw[mi])) { manualChanged = true; break; }
            }
            if (manualChanged) {
              for (let mi = 0; mi < 16; mi++) prev[mi] = nw[mi];
            }
          }
          if (manualChanged) {
            if (hasChild[k] === 1) identity[k] = isIdentityMatrix(nw) ? 1 : 0;
            dirty[k] = 1;
            anyDirty = true;
          } else {
            dirty[k] = 0;
          }
        } else {
          dirty[k] = 0;
        }
      }
      let simpleChanged = false;
      if (reparented) {
        scene.updateMatrixWorld(true);
        for (let i = 0; i < simpleCount; i++) {
          const off = simpleOffsetArr[i];
          copyMatrix(simpleMeshes[i].matrixWorld.elements, matrices, off);
          sanitizeAffineMat4(matrices, off);
        }
        simpleChanged = simpleCount > 0;
      } else if (anyDirty || !initialized) {
        const copyAll = !initialized;
        for (let i = 0; i < simpleCount; i++) {
          if (copyAll || dirty[simpleNodeIdx[i]] === 1) {
            const off = simpleOffsetArr[i];
            const e = simpleMeshes[i].matrixWorld.elements;
            let diff = copyAll;
            if (!diff) {
              for (let mi = 0; mi < 16; mi++) {
                if (matrices[off + mi] !== Math.fround(e[mi])) { diff = true; break; }
              }
            }
            if (diff) {
              copyMatrix(e, matrices, off);
              sanitizeAffineMat4(matrices, off);
              simpleChanged = true;
            }
          }
        }
      }
      const instChanged = instancedCount > 0 ? writeInstanced(reparented) : false;
      if (batchedCount > 0) {
        writeBatched();
        sanitizeAllMatrices(matrices);
      }
      const firstInit = !initialized;
      initialized = true;
      return firstInit || reparented || simpleChanged || instChanged || batchedCount > 0;
    }

    scene.updateMatrixWorld(rootForce);
    for (let i = 0; i < simpleCount; i++) {
      const off = simpleOffsetArr[i];
      copyMatrix(simpleMeshes[i].matrixWorld.elements, matrices, off);
      sanitizeAffineMat4(matrices, off);
    }
    if (instancedCount > 0) writeInstanced(true);
    if (batchedCount > 0) writeBatched();
    for (let k = 0; k < poseCount; k++) {
      const mesh = poseMeshes[k], source = poseSources[k], start = poseStarts[k];
      for (let i = 0; i < source.length; i++) {
        mesh.getVertexPosition(source[i], posePoint);
        const o = start + i * STRIDE;
        vertices[o] = posePoint.x;
        vertices[o + 1] = posePoint.y;
        vertices[o + 2] = posePoint.z;
      }
    }
    initialized = true;
    return true;
  }
  update();
  if (isFlatDirect && identity[0] === 1) {
    isUnitQS = true;
    for (let i = 0, c = 10; i < simpleCount; i++, c += 10) {
      const m = simpleMeshes[i];
      if (!m.matrixAutoUpdate || !m.matrixWorldAutoUpdate ||
          trs[c + 3] !== 0 || trs[c + 4] !== 0 || trs[c + 5] !== 0 || trs[c + 6] !== 1 ||
          trs[c + 7] !== 1 || trs[c + 8] !== 1 || trs[c + 9] !== 1) {
        isUnitQS = false;
        break;
      }
    }
    if (isUnitQS) {
      pos3 = new Float64Array(simpleCount * 3);
      for (let i = 0, p3 = 0, c = 10; i < simpleCount; i++, p3 += 3, c += 10) {
        pos3[p3] = trs[c];
        pos3[p3 + 1] = trs[c + 1];
        pos3[p3 + 2] = trs[c + 2];
      }
    }
  }
  function syncOverlays() {
    if (!hasOverlays && lastLineSlots === 0 && lastSpriteSlots === 0 && lastPointsSlots === 0) return;
    if (setLineFn) {
      for (let i = 0; i < lineObjects.length; i++) {
        const entry = lineObjects[i];
        entry.obj.updateWorldMatrix(true, false);
        const packed = packLineObject(entry.obj, entry.scratch);
        entry.scratch = packed;
        setLineFn(i, packed || new Float32Array(0));
      }
      for (let i = lineObjects.length; i < lastLineSlots; i++) {
        setLineFn(i, new Float32Array(0));
      }
      lastLineSlots = lineObjects.length;
    }
    let nextSpriteSlots = 0;
    if (setSpriteFn && spriteEntries.length > 0) {
      let spriteSlot = 0;
      const byTex = new Map();
      for (let i = 0; i < spriteEntries.length; i++) {
        const entry = spriteEntries[i];
        entry.obj.updateWorldMatrix(true, false);
        const key = entry.texRef ? entry.texRef.texture : -1;
        let list = byTex.get(key);
        if (!list) {
          list = [];
          byTex.set(key, list);
        }
        list.push(entry);
      }
      for (const [texKey, list] of byTex) {
        const buf = new Float32Array(list.length * 12);
        for (let i = 0; i < list.length; i++) {
          const { obj, texRef } = list[i];
          const e = obj.matrixWorld.elements;
          const sx = Math.hypot(e[0], e[1], e[2]);
          const sy = Math.hypot(e[4], e[5], e[6]);
          const size = Math.max(1e-4, sx, sy);
          const mat = obj.material;
          const o = i * 12;
          buf[o] = e[12];
          buf[o + 1] = e[13];
          buf[o + 2] = e[14];
          buf[o + 3] = size;
          buf[o + 4] = mat?.color?.r ?? 1;
          buf[o + 5] = mat?.color?.g ?? 1;
          buf[o + 6] = mat?.color?.b ?? 1;
          buf[o + 7] = mat?.opacity ?? 1;
          const u0 = texRef?.offset?.[0] ?? 0;
          const v0 = texRef?.offset?.[1] ?? 0;
          const su = texRef?.scale?.[0] ?? 1;
          const sv = texRef?.scale?.[1] ?? 1;
          buf[o + 8] = u0;
          buf[o + 9] = v0;
          buf[o + 10] = u0 + su;
          buf[o + 11] = v0 + sv;
        }
        setSpriteFn(spriteSlot++, buf, texKey >= 0 ? texKey : undefined);
      }
      if (pointsEntries.length > 0 && !setPointsFn) {
        for (let i = 0; i < pointsEntries.length; i++) {
          const entry = pointsEntries[i];
          entry.obj.updateWorldMatrix(true, false);
          const packed = packPointsObject(entry.obj, entry.scratch);
          entry.scratch = packed;
          const texId = entry.texRef ? entry.texRef.texture : undefined;
          setSpriteFn(spriteSlot++, packed || new Float32Array(0), texId);
        }
      }
      nextSpriteSlots = spriteSlot;
    } else if (setSpriteFn && pointsEntries.length > 0 && !setPointsFn) {
      for (let i = 0; i < pointsEntries.length; i++) {
        const entry = pointsEntries[i];
        entry.obj.updateWorldMatrix(true, false);
        const packed = packPointsObject(entry.obj, entry.scratch);
        entry.scratch = packed;
        const texId = entry.texRef ? entry.texRef.texture : undefined;
        setSpriteFn(i, packed || new Float32Array(0), texId);
      }
      nextSpriteSlots = pointsEntries.length;
    }
    if (setSpriteFn) {
      for (let i = nextSpriteSlots; i < lastSpriteSlots; i++) {
        setSpriteFn(i, new Float32Array(0));
      }
      lastSpriteSlots = nextSpriteSlots;
    }
    if (setPointsFn) {
      for (let i = 0; i < pointsEntries.length; i++) {
        const entry = pointsEntries[i];
        entry.obj.updateWorldMatrix(true, false);
        const packed = packPointsObject(entry.obj, entry.scratch);
        entry.scratch = packed;
        // Native setPoints takes 8 floats/point: [x, y, z, sizePx, r, g, b, a].
        if (!packed || packed.length === 0) {
          setPointsFn(i, new Float32Array(0));
        } else {
          const cnt = packed.length / 12;
          const p8 = new Float32Array(cnt * 8);
          for (let k = 0; k < cnt; k++) {
            const s = k * 12, d = k * 8;
            p8[d] = packed[s]; p8[d + 1] = packed[s + 1]; p8[d + 2] = packed[s + 2];
            p8[d + 3] = Math.max(1, packed[s + 3] * 16);
            p8[d + 4] = packed[s + 4]; p8[d + 5] = packed[s + 5]; p8[d + 6] = packed[s + 6]; p8[d + 7] = packed[s + 7];
          }
          setPointsFn(i, p8);
        }
      }
      for (let i = pointsEntries.length; i < lastPointsSlots; i++) {
        setPointsFn(i, new Float32Array(0));
      }
      lastPointsSlots = pointsEntries.length;
    }
  }
  function syncGpuMorphs(force = false) {
    for (let k = 0; k < gpuMorphEntries.length; k++) {
      const entry = gpuMorphEntries[k];
      if (entry.geomId < 0 || entry.removed) continue;
      const inf = entry.mesh.morphTargetInfluences;
      let changed = force;
      for (let t = 0; t < entry.targetCount; t++) {
        const w = (inf && Number.isFinite(inf[t])) ? inf[t] : 0;
        if (entry.weights[t] !== w) {
          entry.weights[t] = w;
          changed = true;
        }
      }
      if (changed && setGeomMorphFn) {
        setGeomMorphFn(entry.geomId, entry.weights);
      }
    }
  }
  function syncSkinnedBindInverse(mesh) {
    if (mesh.matrixWorldAutoUpdate !== false) {
      mesh.updateWorldMatrix(true, false);
    }
    if (mesh.bindMode !== 'detached' && mesh.bindMatrixInverse && mesh.matrixWorld &&
        typeof mesh.bindMatrixInverse.copy === 'function' &&
        typeof mesh.bindMatrixInverse.invert === 'function') {
      mesh.bindMatrixInverse.copy(mesh.matrixWorld).invert();
    }
  }
  const standaloneSkinGroups = [];
  const updatedSkelsScratch = new Set();
  function findSharedStandaloneSkinGroup(mesh, jointCount) {
    const skel = mesh.skeleton;
    if (!skel) return null;
    const detached = mesh.bindMode === 'detached';
    const bm = mesh.bindMatrix?.elements || null;
    const localIdent = detached || isIdentityMatrix(mesh.matrix?.elements);
    for (let i = 0; i < standaloneSkinGroups.length; i++) {
      const g = standaloneSkinGroups[i];
      if (g.skeleton !== skel || g.jointCount !== jointCount || g.bindMode !== mesh.bindMode) continue;
      if (!sameMat16OrIdent(g.bindMatrix, bm)) continue;
      if (!detached) {
        if (!localIdent || mesh.parent !== g.ownerMesh.parent || !isIdentityMatrix(g.ownerMesh.matrix?.elements)) continue;
      }
      if (!g.members.some(e => !e.removed)) continue;
      return g;
    }
    return null;
  }
  function registerStandaloneSkinGroup(entry, sharedGroup) {
    if (sharedGroup) {
      entry.skinGroup = sharedGroup;
      sharedGroup.members.push(entry);
      return sharedGroup;
    }
    const mesh = entry.mesh;
    const g = {
      skinId: entry.skinId,
      skeleton: mesh.skeleton,
      bindMode: mesh.bindMode,
      jointCount: entry.jointCount,
      bindMatrix: mesh.bindMatrix?.elements ? Float32Array.from(mesh.bindMatrix.elements) : null,
      ownerMesh: mesh,
      boneBuf: entry.boneBuf,
      lastBoneBuf: null,
      members: [entry],
      needsSync: false,
      activeMesh: null,
    };
    entry.skinGroup = g;
    standaloneSkinGroups.push(g);
    return g;
  }
  function syncGpuSkins(forceWriteInst = false) {
    if (gpuSkinEntries.length === 0) return false;
    let anyInstChanged = false;
    updatedSkelsScratch.clear();
    for (let k = 0; k < gpuSkinEntries.length; k++) {
      const entry = gpuSkinEntries[k];
      if (entry.skinId < 0 || entry.removed) continue;
      const vis = isEffectiveVisible(entry.mesh);
      const wantCast = meshCastShadow(entry.mesh);
      const curLayer = entry.mesh.layers && typeof entry.mesh.layers.mask === 'number'
        ? (entry.mesh.layers.mask >>> 0)
        : 0xffffffff;
      if (vis !== entry.lastVisible || wantCast !== entry.lastCastShadow || curLayer !== entry.layerMask) {
        entry.lastVisible = vis;
        entry.lastCastShadow = wantCast;
        entry.layerMask = curLayer;
        pushInstanceState(entry.instId, vis, entry.layerMask, entry.renderOrder, entry.frustumCulled, wantCast);
      }
      if (!vis) {
        // Hidden skinned mesh: keep its instance slot affine when syncMatrices was refilled,
        // and skip expensive per-bone matrix multiplies + GPU bone texture uploads.
        if (forceWriteInst && entry.instId >= 0 && (entry.instId + 1) * 16 <= syncMatrices.length) {
          const dst = entry.instId * 16;
          syncMatrices.fill(0, dst, dst + 16);
          syncMatrices[dst] = 1; syncMatrices[dst + 5] = 1; syncMatrices[dst + 10] = 1; syncMatrices[dst + 15] = 1;
        }
        continue;
      }
      syncSkinnedBindInverse(entry.mesh);
      const grp = entry.skinGroup;
      if (grp) {
        grp.needsSync = true;
        if (!grp.activeMesh) grp.activeMesh = entry.mesh;
      } else {
        computeBonePalette(entry.mesh, entry.boneBuf, updatedSkelsScratch);
        const bLen = entry.boneBuf.length;
        let bonesDirty = !entry.lastBoneBuf || entry.lastBoneBuf.length !== bLen;
        if (!bonesDirty) {
          const prev = entry.lastBoneBuf;
          const cur = entry.boneBuf;
          for (let bi = 0; bi < bLen; bi++) {
            if (prev[bi] !== cur[bi]) { bonesDirty = true; break; }
          }
        }
        if (bonesDirty) {
          if (!entry.lastBoneBuf || entry.lastBoneBuf.length !== bLen) {
            entry.lastBoneBuf = new Float32Array(bLen);
          }
          entry.lastBoneBuf.set(entry.boneBuf);
          viewer.setSkinMatrices(entry.skinId, entry.boneBuf);
        }
      }
      if (entry.instId >= 0 && (entry.instId + 1) * 16 <= syncMatrices.length) {
        const dst = entry.instId * 16;
        if (entry.mesh.bindMode === 'detached') {
          if (forceWriteInst ||
              syncMatrices[dst] !== 1 || syncMatrices[dst + 5] !== 1 ||
              syncMatrices[dst + 10] !== 1 || syncMatrices[dst + 15] !== 1 ||
              syncMatrices[dst + 12] !== 0 || syncMatrices[dst + 13] !== 0 || syncMatrices[dst + 14] !== 0) {
            syncMatrices.fill(0, dst, dst + 16);
            syncMatrices[dst] = 1; syncMatrices[dst + 5] = 1; syncMatrices[dst + 10] = 1; syncMatrices[dst + 15] = 1;
            anyInstChanged = true;
          }
        } else {
          const e = entry.mesh.matrixWorld.elements;
          let mDirty = forceWriteInst;
          if (!mDirty) {
            for (let mi = 0; mi < 16; mi++) {
              if (syncMatrices[dst + mi] !== Math.fround(e[mi])) { mDirty = true; break; }
            }
          }
          if (mDirty) {
            copyMatrix(e, syncMatrices, dst);
            sanitizeAffineMat4(syncMatrices, dst);
            anyInstChanged = true;
          }
        }
      }
    }
    for (let gi = 0; gi < standaloneSkinGroups.length; gi++) {
      const grp = standaloneSkinGroups[gi];
      if (!grp.needsSync) continue;
      grp.needsSync = false;
      const mesh = grp.activeMesh || grp.ownerMesh;
      grp.activeMesh = null;
      computeBonePalette(mesh, grp.boneBuf, updatedSkelsScratch);
      const bLen = grp.boneBuf.length;
      let bonesDirty = !grp.lastBoneBuf || grp.lastBoneBuf.length !== bLen;
      if (!bonesDirty) {
        const prev = grp.lastBoneBuf;
        const cur = grp.boneBuf;
        for (let bi = 0; bi < bLen; bi++) {
          if (prev[bi] !== cur[bi]) { bonesDirty = true; break; }
        }
      }
      if (bonesDirty) {
        if (!grp.lastBoneBuf || grp.lastBoneBuf.length !== bLen) {
          grp.lastBoneBuf = new Float32Array(bLen);
        }
        grp.lastBoneBuf.set(grp.boneBuf);
        viewer.setSkinMatrices(grp.skinId, grp.boneBuf);
      }
    }
    updatedSkelsScratch.clear();
    return anyInstChanged;
  }
  function syncDynamicGeometries() {
    const canAnyGeom = canUpdateGeomVerts || canUpdateGeomIndices || canDrawRange || canMutateScene;
    if (canAnyGeom && dynamicGeomEntries.length > 0) {
      const indexOps = [];
      for (let k = 0; k < dynamicGeomEntries.length; k++) {
        const e = dynamicGeomEntries[k];
        if (e.removed) continue;
        if (canDrawRange && e.geom?.drawRange) {
          const ds = Math.max(0, Math.trunc(e.geom.drawRange.start || 0));
          const rawC = e.geom.drawRange.count;
          const dc = Number.isFinite(rawC) ? Math.max(0, Math.min(e.totalIndices, Math.trunc(rawC))) : e.totalIndices;
          if (ds !== e.lastDrawStart || dc !== e.lastDrawCount) {
            e.lastDrawStart = ds;
            e.lastDrawCount = dc;
            viewer.setGeometryDrawRange(e.geomId, ds, dc);
          }
        }
        if ((canUpdateGeomIndices || canMutateScene) && e.indexAttr) {
          const iv = e.indexAttr.version ?? 0;
          if (iv !== e.lastIndexVer) {
            e.lastIndexVer = iv;
            const iStart = e.indexStart || 0;
            const avail = Math.min(e.totalIndices, Math.max(0, e.indexAttr.count - iStart));
            const maxEnd = iStart + avail;
            const rawRanges = e.indexAttr.updateRanges;
            let segs = null;
            if (Array.isArray(rawRanges) && rawRanges.length > 0) {
              segs = [];
              for (let ri = 0; ri < rawRanges.length; ri++) {
                const rr = rawRanges[ri];
                if (!rr) continue;
                const rs = Math.max(iStart, Math.trunc(rr.start || 0));
                const re = rr.count < 0 ? maxEnd : Math.min(maxEnd, rs + Math.max(0, Math.trunc(rr.count || 0)));
                if (re > rs) segs.push([rs, re]);
              }
              if (typeof e.indexAttr.clearUpdateRanges === 'function') e.indexAttr.clearUpdateRanges();
              if (segs.length > 1) {
                segs.sort((a, b) => a[0] - b[0]);
                let w = 0;
                for (let si = 1; si < segs.length; si++) {
                  if (segs[si][0] <= segs[w][1]) {
                    if (segs[si][1] > segs[w][1]) segs[w][1] = segs[si][1];
                  } else {
                    segs[++w] = segs[si];
                  }
                }
                segs.length = w + 1;
              }
            } else {
              const aligned = avail - (avail % 3);
              if (aligned > 0) segs = [[iStart, iStart + aligned]];
            }
            if (segs && segs.length > 0) {
              const srcLen = e.source.length;
              const isIdentitySrc = Boolean(
                e.isIdentitySrc ||
                (srcLen === e.posAttr.count && e.source[0] === 0 && e.source[srcLen - 1] === srcLen - 1),
              );
              if (!isIdentitySrc && !e.invSourceMap) {
                e.invSourceMap = new Map();
                for (let si = 0; si < srcLen; si++) e.invSourceMap.set(e.source[si], si);
              }
              const rawU32 = (isIdentitySrc && !e.indexAttr.isInterleavedBufferAttribute &&
                e.indexAttr.itemSize === 1 && e.indexAttr.array instanceof Uint32Array)
                ? e.indexAttr.array : null;
              for (let si = 0; si < segs.length; si++) {
                const rStart = segs[si][0];
                const rEnd = segs[si][1];
                const rLen = rEnd - rStart;
                const dstOff = rStart - iStart;
                if (rLen <= 0) continue;
                if (isIdentitySrc && canUpdateGeomIndices) {
                  if (rawU32) {
                    viewer.updateGeometryIndices(e.geomId, rawU32.subarray(rStart, rEnd), dstOff);
                  } else {
                    if (!e.idxScratch || e.idxScratch.length < rLen) e.idxScratch = new Uint32Array(rLen);
                    const sc = e.idxScratch;
                    for (let i = 0; i < rLen; i++) sc[i] = e.indexAttr.getX(rStart + i);
                    viewer.updateGeometryIndices(e.geomId, sc.subarray(0, rLen), dstOff);
                  }
                } else if (canUpdateGeomIndices) {
                  if (!e.idxScratch || e.idxScratch.length < rLen) e.idxScratch = new Uint32Array(rLen);
                  const sc = e.idxScratch;
                  let ok = true;
                  for (let i = 0; i < rLen; i++) {
                    const mapped = e.invSourceMap.get(e.indexAttr.getX(rStart + i));
                    if (!Number.isInteger(mapped) || mapped < 0 || mapped >= srcLen) { ok = false; break; }
                    sc[i] = mapped;
                  }
                  if (ok) viewer.updateGeometryIndices(e.geomId, sc.subarray(0, rLen), dstOff);
                } else {
                  const nextIdx = new Array(rLen);
                  let ok = true;
                  for (let i = 0; i < rLen; i++) {
                    const raw = rawU32 ? rawU32[rStart + i] : e.indexAttr.getX(rStart + i);
                    const mapped = isIdentitySrc ? raw : e.invSourceMap.get(raw);
                    if (!Number.isInteger(mapped) || mapped < 0 || mapped >= srcLen) {
                      ok = false;
                      break;
                    }
                    nextIdx[i] = mapped;
                  }
                  if (ok) {
                    indexOps.push({ op: 'update_geometry_indices', geometry: e.geomId, offset: dstOff, indices: nextIdx });
                  }
                }
              }
            }
          }
        }
        if (!canUpdateGeomVerts) continue;
        const pv = e.posAttr.version ?? 0;
        const nv = e.normAttr ? (e.normAttr.version ?? 0) : 0;
        const uvV = e.uvAttr ? (e.uvAttr.version ?? 0) : 0;
        const cv = e.colors ? (e.colors.version ?? 0) : 0;
        if (pv === e.lastPosVer && nv === e.lastNormVer && uvV === (e.lastUvVer ?? uvV) && cv === (e.lastColVer ?? cv)) continue;
        e.lastPosVer = pv;
        e.lastNormVer = nv;
        e.lastUvVer = uvV;
        e.lastColVer = cv;
        const src = e.source;
        const needed = src.length * STRIDE;
        if (!e.scratch || e.scratch.length !== needed) e.scratch = new Float32Array(needed);
        const buf = e.scratch;
        const pos = e.posAttr, norm = e.normAttr, uv = e.uvAttr, col = e.colors;
        for (let i = 0; i < src.length; i++) {
          const j = src[i], o = i * STRIDE;
          buf[o] = pos.getX(j);
          buf[o + 1] = pos.getY(j);
          buf[o + 2] = pos.getZ(j);
          if (norm) {
            buf[o + 3] = norm.getX(j);
            buf[o + 4] = norm.getY(j);
            buf[o + 5] = norm.getZ(j);
          } else {
            buf[o + 3] = 0; buf[o + 4] = 1; buf[o + 5] = 0;
          }
          buf[o + 6] = uv?.getX(j) ?? 0;
          buf[o + 7] = uv?.getY(j) ?? 0;
          buf[o + 8] = col?.getX(j) ?? 1;
          buf[o + 9] = col?.getY(j) ?? 1;
          buf[o + 10] = col?.getZ(j) ?? 1;
          buf[o + 11] = col?.itemSize === 4 ? col.getW(j) : 1;
        }
        viewer.updateGeometryVertices(e.geomId, buf, 0);
      }
      if (indexOps.length > 0) viewer.mutateScene(JSON.stringify(indexOps));
    }
    if ((canCustomAttr || canCustomAttrEx) && customAttrEntries.length > 0) {
      for (let k = 0; k < customAttrEntries.length; k++) {
        const e = customAttrEntries[k];
        if (e.removed || e.geomId < 0) continue;
        if (Array.isArray(e.members) && e.members.length > 0) {
          let dirtyMembers = false;
          for (let m = 0; m < e.members.length; m++) {
            const av = attrVersion(e.members[m].attr);
            if (av !== e.members[m].lastVer) {
              e.members[m].lastVer = av;
              dirtyMembers = true;
            }
          }
          if (!dirtyMembers) continue;
          fillPackedSlotData(e);
          if (e.divisor && canCustomAttrEx) {
            viewer.setGeometryCustomAttrEx(e.geomId, e.slot, e.name, e.data, e.divisor);
          } else if (canCustomAttr) {
            viewer.setGeometryCustomAttr(e.geomId, e.slot, e.name, e.data);
          }
          continue;
        }
        if (!e.attr) continue;
        const av = attrVersion(e.attr);
        if (av === e.lastVer) continue;
        e.lastVer = av;
        const a = e.attr;
        const itemSize = a.itemSize || 1;
        const count = e.isInstanceColor ? e.cap : (e.isInstanced ? attrCount(a) : (e.source ? e.source.length : attrCount(a)));
        if (!e.data || e.data.length !== count * 4) e.data = new Float32Array(count * 4);
        const data = e.data;
        if (e.isInstanceColor) {
          for (let i = 0; i < count; i++) {
            const o = i * 4;
            data[o] = readAttrComp(a, i, 0);
            data[o + 1] = readAttrComp(a, i, 1);
            data[o + 2] = readAttrComp(a, i, 2);
            data[o + 3] = 1;
          }
        } else {
          for (let i = 0; i < count; i++) {
            const j = e.isInstanced ? i : (e.source ? e.source[i] : i);
            const o = i * 4;
            const x = readAttrComp(a, j, 0);
            const y = itemSize >= 2 ? readAttrComp(a, j, 1) : 0;
            const z = itemSize >= 3 ? readAttrComp(a, j, 2) : 0;
            const w = itemSize >= 4 ? readAttrComp(a, j, 3) : 0;
            data[o] = Number.isFinite(x) ? x : 0;
            data[o + 1] = Number.isFinite(y) ? y : 0;
            data[o + 2] = Number.isFinite(z) ? z : 0;
            data[o + 3] = Number.isFinite(w) ? w : 0;
          }
        }
        if (e.divisor && canCustomAttrEx) {
          viewer.setGeometryCustomAttrEx(e.geomId, e.slot, e.name, data, e.divisor);
        } else if (canCustomAttr) {
          viewer.setGeometryCustomAttr(e.geomId, e.slot, e.name, data);
        }
      }
    }
    if (canUpdateDataTex && instAttrTexEntries.length > 0) {
      for (let k = 0; k < instAttrTexEntries.length; k++) {
        const spec = instAttrTexEntries[k];
        if (spec.removed || spec.texId < 0) continue;
        let dirty = false;
        for (let mi = 0; mi < spec.members.length; mi++) {
          const av = attrVersion(spec.members[mi].attr);
          if (av !== spec.members[mi].lastVer) {
            spec.members[mi].lastVer = av;
            dirty = true;
          }
        }
        if (!dirty) continue;
        packInstAttrTexData(spec);
        const bytes = new Uint8Array(spec.data.buffer, spec.data.byteOffset, spec.data.byteLength);
        viewer.updateDataTexture(spec.texId, spec.texW, spec.texH, 'rgba32f', bytes);
      }
    }
  }
  function syncLiveTextures() {
    if ((!canUpdateTexSource && !canUpdateTex && !canUpdateDataTex) || liveTextureEntries.length === 0) return;
    for (let k = 0; k < liveTextureEntries.length; k++) {
      const e = liveTextureEntries[k];
      if (e.removed) continue;
      const img = e.tex.image;
      if (!img) continue;
      const isVid = !e.isData && Boolean(e.tex.isVideoTexture || img.tagName === 'VIDEO');
      const ver = e.tex.version ?? 0;
      if (isVid) {
        if ((img.readyState ?? 0) < 2) continue;
      } else if (ver === e.lastVersion) {
        continue;
      }
      e.lastVersion = ver;
      if (e.isData) {
        const typed = canUpdateDataTex ? packTypedDataTexture(e.tex) : null;
        if (typed) {
          viewer.updateDataTexture(e.texId, typed.width, typed.height, typed.format, typed.bytes);
        } else if (canUpdateTex) {
          const px = readImagePixels(img, Boolean(e.tex.flipY));
          viewer.updateTexture(e.texId, px.width, px.height, px.rgba);
        }
      } else if (canUpdateTexSource) {
        viewer.updateTextureFromSource(e.texId, img);
      } else if (canUpdateTex) {
        const px = readImagePixels(img, Boolean(e.tex.flipY));
        viewer.updateTexture(e.texId, px.width, px.height, px.rgba);
      }
    }
  }
  function syncLiveVisibility() {
    if ((!canInstanceState && !canInstanceVisible && !canInstanceRangeVisible) || liveVisEntries.length === 0) return;
    for (let k = 0; k < liveVisEntries.length; k++) {
      const e = liveVisEntries[k];
      if (e.removed) continue;
      const vis = isEffectiveVisible(e.mesh);
      const wantCast = meshCastShadow(e.mesh);
      const curLayer = e.mesh.layers && typeof e.mesh.layers.mask === 'number'
        ? (e.mesh.layers.mask >>> 0)
        : 0xffffffff;
      const layerChanged = curLayer !== e.layerMask;
      if (vis === e.lastVisible && wantCast === e.lastCastShadow && !layerChanged) continue;
      const castChanged = wantCast !== e.lastCastShadow;
      e.lastVisible = vis;
      e.lastCastShadow = wantCast;
      e.layerMask = curLayer;
      if (!castChanged && !layerChanged && canInstanceRangeVisible && e.count > 1) {
        viewer.setInstanceRangeVisible(e.instStart, vis ? e.activeCount : 0, e.count);
      } else if (!castChanged && !layerChanged && canInstanceVisible && e.count === 1) {
        viewer.setInstanceVisible(e.instStart, vis);
      } else {
        const limit = (vis || castChanged || layerChanged) ? e.activeCount : e.count;
        for (let i = 0; i < limit; i++) {
          pushInstanceState(e.instStart + i, vis, e.layerMask, e.renderOrder, e.frustumCulled, wantCast);
        }
      }
    }
  }
  function syncLiveMaterials() {
    if (!canMutateScene || liveMatEntries.length === 0) return;
    const ops = [];
    for (let k = 0; k < liveMatEntries.length; k++) {
      const e = liveMatEntries[k];
      if (e.removed) continue;
      const cur = e.mesh.material;
      if (!cur || cur === e.lastMaterial) continue;
      e.lastMaterial = cur;
      const beforeRawLen = rawShaderEntries.length;
      const beforeLen = description.materials.length;
      const matId = material(cur, null, 0, e.meshCtx);
      if (canRawShader && rawShaderEntries.length > beforeRawLen) {
        for (let ri = beforeRawLen; ri < rawShaderEntries.length; ri++) {
          uploadNewRawShaderEntry(rawShaderEntries[ri]);
        }
      }
      if (description.materials.length > beforeLen) {
        ops.push({ op: 'add_material', material: description.materials[matId] });
      }
      ops.push({ op: 'set_instance_material', index: e.instIndex, material: matId });
    }
    if (ops.length > 0) viewer.mutateScene(JSON.stringify(ops));
  }
  function sameNumArray(a, b) {
    if (a === b) return true;
    if (!a || !b || a.length !== b.length) return false;
    for (let i = 0; i < a.length; i++) if (a[i] !== b[i]) return false;
    return true;
  }
  function snapshotTexRefs(uSrc, declaredSamplers, out) {
    out.length = 0;
    if (!uSrc || typeof uSrc !== 'object') return out;
    if (declaredSamplers) {
      for (const name of declaredSamplers) {
        const v = uSrc[name]?.value || null;
        const b = v?.userData?.komyoBinding;
        out.push(name, v, typeof b === 'string' ? b : (b?.kind ?? null), typeof b === 'object' ? (b?.index ?? -1) : -1);
      }
    } else {
      const keys = Object.keys(uSrc);
      for (let i = 0; i < keys.length; i++) {
        const name = keys[i];
        const v = uSrc[name]?.value;
        if (v && typeof v === 'object' && (v.isTexture || v.isData3DTexture || v.userData?.komyoBinding)) {
          const b = v.userData?.komyoBinding;
          out.push(name, v, typeof b === 'string' ? b : (b?.kind ?? null), typeof b === 'object' ? (b?.index ?? -1) : -1);
        }
      }
    }
    return out;
  }
  function texRefsMatch(uSrc, declaredSamplers, snap) {
    if (!snap) return false;
    if (!uSrc || typeof uSrc !== 'object') return snap.length === 0;
    let idx = 0;
    if (declaredSamplers) {
      if (snap.length !== declaredSamplers.size * 4) return false;
      for (const name of declaredSamplers) {
        const v = uSrc[name]?.value || null;
        const b = v?.userData?.komyoBinding;
        const bKind = typeof b === 'string' ? b : (b?.kind ?? null);
        const bIdx = typeof b === 'object' ? (b?.index ?? -1) : -1;
        if (snap[idx++] !== name || snap[idx++] !== v || snap[idx++] !== bKind || snap[idx++] !== bIdx) return false;
      }
      return true;
    }
    const keys = Object.keys(uSrc);
    for (let i = 0; i < keys.length; i++) {
      const name = keys[i];
      const v = uSrc[name]?.value;
      if (v && typeof v === 'object' && (v.isTexture || v.isData3DTexture || v.userData?.komyoBinding)) {
        const b = v.userData?.komyoBinding;
        const bKind = typeof b === 'string' ? b : (b?.kind ?? null);
        const bIdx = typeof b === 'object' ? (b?.index ?? -1) : -1;
        if (idx + 4 > snap.length) return false;
        if (snap[idx++] !== name || snap[idx++] !== v || snap[idx++] !== bKind || snap[idx++] !== bIdx) return false;
      }
    }
    return idx === snap.length;
  }
  function snapshotLiveMatProps(src, out) {
    out.length = 0;
    if (!src) return out;
    const ei = src.emissiveIntensity ?? 1;
    const m = src.map;
    const nm = src.normalMap || src.bumpMap || src.map;
    out.push(
      src.color?.r ?? 1, src.color?.g ?? 1, src.color?.b ?? 1,
      src.opacity ?? 1, src.roughness ?? 1, src.metalness ?? 0,
      (src.emissive?.r ?? 0) * ei, (src.emissive?.g ?? 0) * ei, (src.emissive?.b ?? 0) * ei,
      src.envMapIntensity ?? 1, src.aoMapIntensity ?? 1, src.bumpScale ?? 1,
      src.normalScale?.x ?? 1, src.normalScale?.y ?? 1,
      m?.offset?.x ?? 0, m?.offset?.y ?? 0, m?.repeat?.x ?? 1, m?.repeat?.y ?? 1, m?.rotation ?? 0, m?.center?.x ?? 0, m?.center?.y ?? 0,
      nm?.offset?.x ?? 0, nm?.offset?.y ?? 0, nm?.repeat?.x ?? 1, nm?.repeat?.y ?? 1, nm?.rotation ?? 0, nm?.center?.x ?? 0, nm?.center?.y ?? 0,
    );
    return out;
  }
  function liveMatPropsMatch(src, snap) {
    if (!snap || snap.length !== 28 || !src) return false;
    const ei = src.emissiveIntensity ?? 1;
    const m = src.map;
    const nm = src.normalMap || src.bumpMap || src.map;
    return snap[0] === (src.color?.r ?? 1) && snap[1] === (src.color?.g ?? 1) && snap[2] === (src.color?.b ?? 1) &&
      snap[3] === (src.opacity ?? 1) && snap[4] === (src.roughness ?? 1) && snap[5] === (src.metalness ?? 0) &&
      snap[6] === (src.emissive?.r ?? 0) * ei && snap[7] === (src.emissive?.g ?? 0) * ei && snap[8] === (src.emissive?.b ?? 0) * ei &&
      snap[9] === (src.envMapIntensity ?? 1) && snap[10] === (src.aoMapIntensity ?? 1) && snap[11] === (src.bumpScale ?? 1) &&
      snap[12] === (src.normalScale?.x ?? 1) && snap[13] === (src.normalScale?.y ?? 1) &&
      snap[14] === (m?.offset?.x ?? 0) && snap[15] === (m?.offset?.y ?? 0) &&
      snap[16] === (m?.repeat?.x ?? 1) && snap[17] === (m?.repeat?.y ?? 1) &&
      snap[18] === (m?.rotation ?? 0) && snap[19] === (m?.center?.x ?? 0) && snap[20] === (m?.center?.y ?? 0) &&
      snap[21] === (nm?.offset?.x ?? 0) && snap[22] === (nm?.offset?.y ?? 0) &&
      snap[23] === (nm?.repeat?.x ?? 1) && snap[24] === (nm?.repeat?.y ?? 1) &&
      snap[25] === (nm?.rotation ?? 0) && snap[26] === (nm?.center?.x ?? 0) && snap[27] === (nm?.center?.y ?? 0);
  }
  function uploadNewRawShaderEntry(entry) {
    if (entry.instAttrTexSpec && entry.instAttrTexSpec.texId >= 0) {
      entry.desc.textures.u_komyo_inst_attr_tex = { kind: 'scene2_d', index: entry.instAttrTexSpec.texId };
      entry.lastTexturesJson = JSON.stringify(entry.desc.textures);
    }
    const uSrc = entry.uniformsSrc || entry.source.uniforms;
    applyKeyLightUniforms(entry.desc.uniforms, entry.glslKinds, entry.receiveShadow);
    entry.lastUniformsJson = JSON.stringify(entry.desc.uniforms);
    entry.uTrack = buildTrackedUniforms(uSrc, entry.glslKinds);
    entry.lastTexSnap = snapshotTexRefs(uSrc, entry.declaredSamplers, []);
    entry.lastDefinesSnap = snapshotDefines(entry.source?.defines, []);
    if (entry.liveMatProps && entry.source) entry.lastMatPropsSnap = snapshotLiveMatProps(entry.source, []);
    if (entry.instancedMesh) entry.lastMeshWorld = new Float64Array(entry.instancedMesh.matrixWorld.elements);
    entry.lastLightsVer = sceneLightsState.version;
    entry.lastShadowCfgVer = sceneLightsState.shadowCfgVersion;
    viewer.setRawShader(entry.slot, JSON.stringify(entry.desc));
  }
  function syncRawShaderUniforms() {
    if ((!canRawShaderUniforms && !canRawShader) || rawShaderEntries.length === 0) return;
    const lightsVer = sceneLightsState.version;
    const shadowCfgVer = sceneLightsState.shadowCfgVersion;
    for (let k = 0; k < rawShaderEntries.length; k++) {
      const entry = rawShaderEntries[k];
      if (entry.disposed) continue;
      const uSrc = entry.uniformsSrc || entry.source.uniforms;
      const canRecompile = canRawShader && !entry.isHookSynth && !entry.obcFullGlsl && Boolean(entry.source?.isShaderMaterial);
      let needsRecompile = false;
      let mVer = entry.lastMatVersion;
      if (canRecompile) {
        mVer = entry.source.version ?? 0;
        if (mVer !== entry.lastMatVersion || !definesMatch(entry.source.defines, entry.lastDefinesSnap)) {
          const defJson = JSON.stringify(entry.source.defines || null);
          if (defJson !== entry.lastDefinesJson || mVer !== entry.lastMatVersion) {
            needsRecompile = true;
            entry._pendingDefJson = defJson;
          } else {
            entry.lastDefinesSnap = snapshotDefines(entry.source.defines, entry.lastDefinesSnap || []);
          }
        }
      }
      const texDirty = canRawShader && !texRefsMatch(uSrc, entry.declaredSamplers, entry.lastTexSnap);
      const gk = entry.glslKinds;
      const needsLights = Boolean(gk && (gk.has('u_komyo_lights') || gk.has('u_komyo_key_dir') || gk.has('u_komyo_key_col')));
      const needsShadowCfg = Boolean(gk && gk.has('u_komyo_shadow_cfg'));
      const lightsDirty = needsLights && entry.lastLightsVer !== lightsVer;
      const shadowDirty = needsShadowCfg && entry.lastShadowCfgVer !== shadowCfgVer;
      const matPropsDirty = Boolean(entry.liveMatProps && uSrc && entry.source && !liveMatPropsMatch(entry.source, entry.lastMatPropsSnap));
      let meshWorldDirty = false;
      if (entry.instancedMesh) {
        const w = entry.instancedMesh.matrixWorld.elements;
        const prevW = entry.lastMeshWorld;
        if (!prevW) {
          meshWorldDirty = true;
        } else {
          for (let m = 0; m < 16; m++) {
            if (w[m] !== prevW[m]) { meshWorldDirty = true; break; }
          }
        }
      }
      if (matPropsDirty && entry.liveMatProps && uSrc && entry.source) {
        const src = entry.source;
        if (uSrc.diffuse && src.color) {
          uSrc.diffuse.value = { isColor: true, r: src.color.r, g: src.color.g, b: src.color.b };
        }
        if (uSrc.opacity && Number.isFinite(src.opacity)) uSrc.opacity.value = src.opacity;
        if (uSrc.roughness && Number.isFinite(src.roughness)) uSrc.roughness.value = src.roughness;
        if (uSrc.metalness && Number.isFinite(src.metalness)) uSrc.metalness.value = src.metalness;
        if (uSrc.emissive && src.emissive) {
          const ei = src.emissiveIntensity ?? 1;
          uSrc.emissive.value = { isColor: true, r: src.emissive.r * ei, g: src.emissive.g * ei, b: src.emissive.b * ei };
        }
        if (uSrc.envMapIntensity && Number.isFinite(src.envMapIntensity)) uSrc.envMapIntensity.value = src.envMapIntensity;
        if (uSrc.aoMapIntensity && Number.isFinite(src.aoMapIntensity)) uSrc.aoMapIntensity.value = src.aoMapIntensity;
        if (uSrc.bumpScale && Number.isFinite(src.bumpScale)) uSrc.bumpScale.value = src.bumpScale;
        if (uSrc.normalScale && src.normalScale) uSrc.normalScale.value = src.normalScale;
        if (uSrc.mapTransform && src.map) uSrc.mapTransform.value = textureUvMat3(src.map);
        if (uSrc.normalMapTransform && (src.normalMap || src.bumpMap || src.map)) {
          uSrc.normalMapTransform.value = textureUvMat3(src.normalMap || src.bumpMap || src.map);
        }
        entry.lastMatPropsSnap = snapshotLiveMatProps(src, entry.lastMatPropsSnap || []);
      }

      // Fast single-pass zero-alloc uniform diff when no recompile or texture-slot swap is needed.
      if (!needsRecompile && !texDirty && canRawShaderUniforms && entry.uTrack) {
        const delta = diffTrackedUniforms(entry.uTrack, uSrc, gk, warn);
        if (!delta && !lightsDirty && !shadowDirty && !meshWorldDirty) continue;
        if (!delta && lightsDirty && !shadowDirty && !meshWorldDirty &&
            gk && gk.has('u_komyo_lights') && !gk.has('u_komyo_key_dir') && !gk.has('u_komyo_key_col')) {
          if (!sceneLightsState.lightsOnlyJson) {
            sceneLightsState.lightsOnlyJson = JSON.stringify({
              u_komyo_lights: { type: 'vec4_array', value: sceneLightsState.packClone },
            });
          }
          entry.lastLightsVer = lightsVer;
          viewer.setRawShaderUniforms(entry.slot, sceneLightsState.lightsOnlyJson);
          continue;
        }
        const outDelta = delta || {};
        let anyDelta = Boolean(delta);
        if (lightsDirty && gk) {
          if (gk.has('u_komyo_lights')) {
            outDelta.u_komyo_lights = { type: 'vec4_array', value: sceneLightsState.packClone };
            anyDelta = true;
          }
          if (gk.has('u_komyo_key_dir') || gk.has('u_komyo_key_col')) {
            const dl = extractedLights.find(l => l.kind === 'directional');
            if (dl) {
              if (gk.has('u_komyo_key_dir')) {
                outDelta.u_komyo_key_dir = { type: 'vec4', value: [-dl.direction[0], -dl.direction[1], -dl.direction[2], 1] };
                anyDelta = true;
              }
              if (gk.has('u_komyo_key_col')) {
                outDelta.u_komyo_key_col = {
                  type: 'vec4',
                  value: [dl.color[0] * dl.intensity, dl.color[1] * dl.intensity, dl.color[2] * dl.intensity, 1],
                };
                anyDelta = true;
              }
            }
          }
        }
        if (shadowDirty && gk && gk.has('u_komyo_shadow_cfg')) {
          outDelta.u_komyo_shadow_cfg = {
            type: 'vec4',
            value: [
              sceneLightsState.shadowBias,
              sceneLightsState.shadowNormalBias,
              entry.receiveShadow ? 1 : 0,
              shadowsEnabled ? 1 : 0,
            ],
          };
          anyDelta = true;
        }
        if (meshWorldDirty && entry.instancedMesh) {
          const w = entry.instancedMesh.matrixWorld.elements;
          outDelta.u_komyo_mesh_world = { type: 'mat4', value: packMat4Cols(w) };
          outDelta.u_komyo_mesh_world_inv = { type: 'mat4', value: packMat4Cols(invertMat4(w)) };
          if (!entry.lastMeshWorld) entry.lastMeshWorld = new Float64Array(16);
          entry.lastMeshWorld.set(w);
          anyDelta = true;
        }
        entry.lastLightsVer = lightsVer;
        entry.lastShadowCfgVer = shadowCfgVer;
        if (anyDelta) {
          viewer.setRawShaderUniforms(entry.slot, JSON.stringify(outDelta));
        }
        continue;
      }

      const nextTextures = texDirty ? extractLiveShaderTextures(uSrc, entry.declaredSamplers) : null;
      if (nextTextures && entry.instAttrTexSpec && entry.instAttrTexSpec.texId >= 0) {
        nextTextures.u_komyo_inst_attr_tex = { kind: 'scene2_d', index: entry.instAttrTexSpec.texId };
      }
      const texJson = nextTextures ? JSON.stringify(nextTextures) : entry.lastTexturesJson;
      const texChanged = Boolean(nextTextures && texJson !== entry.lastTexturesJson);
      if (needsRecompile) {
        const translated = translateThreeShaderToKomyo(entry.source.vertexShader, entry.source.fragmentShader, {
          defines: entry.source.defines,
          toneMapped: entry.source.toneMapped !== false,
          customAttrs: entry.meshCtx?.customAttrs || [],
          customAttrExprs: entry.meshCtx?.customAttrExprs || null,
          instAttrTex: Boolean(entry.instAttrTexSpec),
          instanceColorSlot: entry.instColorSlot,
          instanceColorExpr: entry.instAttrTexSpec?.instanceColorExpr || null,
          isInstanced: entry.isInst,
          supportsSkinning: Boolean(entry.meshCtx?.supportsSkinning),
          supportsMorph: Boolean(entry.meshCtx?.supportsMorph),
        });
        entry.desc.glsl_vs = translated.glsl_vs;
        entry.desc.glsl_fs = translated.glsl_fs;
        entry.glslKinds = parseGlslUniformKinds(translated.glsl_vs, translated.glsl_fs);
        entry.declaredSamplers = parseGlslSamplerNames(translated.glsl_vs, translated.glsl_fs);
        if (entry.declaredSamplers) entry.declaredSamplers.delete('u_komyo_inst_attr_tex');
        const nextU = extractShaderUniforms(uSrc, entry.glslKinds, warn);
        applyKeyLightUniforms(nextU, entry.glslKinds, entry.receiveShadow);
        if (entry.instancedMesh) {
          const w = entry.instancedMesh.matrixWorld.elements;
          nextU.u_komyo_mesh_world = { type: 'mat4', value: packMat4Cols(w) };
          nextU.u_komyo_mesh_world_inv = { type: 'mat4', value: packMat4Cols(invertMat4(w)) };
          if (!entry.lastMeshWorld) entry.lastMeshWorld = new Float64Array(16);
          entry.lastMeshWorld.set(w);
        }
        entry.desc.uniforms = nextU;
        const recompiledTex = extractLiveShaderTextures(uSrc, entry.declaredSamplers);
        if (entry.instAttrTexSpec && entry.instAttrTexSpec.texId >= 0) {
          recompiledTex.u_komyo_inst_attr_tex = { kind: 'scene2_d', index: entry.instAttrTexSpec.texId };
        }
        entry.desc.textures = recompiledTex;
        entry.lastDefinesJson = entry._pendingDefJson ?? JSON.stringify(entry.source.defines || null);
        entry.lastDefinesSnap = snapshotDefines(entry.source.defines, entry.lastDefinesSnap || []);
        entry.lastMatVersion = mVer;
        entry.lastTexturesJson = JSON.stringify(recompiledTex);
        entry.lastTexSnap = snapshotTexRefs(uSrc, entry.declaredSamplers, entry.lastTexSnap || []);
        entry.lastUniformsJson = JSON.stringify(nextU);
        entry.uTrack = buildTrackedUniforms(uSrc, entry.glslKinds);
        entry.lastLightsVer = lightsVer;
        entry.lastShadowCfgVer = shadowCfgVer;
        viewer.setRawShader(entry.slot, JSON.stringify(entry.desc));
        continue;
      }
      if (!texChanged && !lightsDirty && !shadowDirty && !meshWorldDirty && !matPropsDirty && entry.uTrack) {
        const delta = diffTrackedUniforms(entry.uTrack, uSrc, gk, warn);
        if (texDirty) entry.lastTexSnap = snapshotTexRefs(uSrc, entry.declaredSamplers, entry.lastTexSnap || []);
        if (!delta) continue;
        if (canRawShaderUniforms) {
          viewer.setRawShaderUniforms(entry.slot, JSON.stringify(delta));
          continue;
        }
      }
      const next = extractShaderUniforms(uSrc, entry.glslKinds, warn);
      applyKeyLightUniforms(next, entry.glslKinds, entry.receiveShadow);
      if (entry.instancedMesh) {
        const w = entry.instancedMesh.matrixWorld.elements;
        next.u_komyo_mesh_world = { type: 'mat4', value: packMat4Cols(w) };
        next.u_komyo_mesh_world_inv = { type: 'mat4', value: packMat4Cols(invertMat4(w)) };
        if (!entry.lastMeshWorld) entry.lastMeshWorld = new Float64Array(16);
        entry.lastMeshWorld.set(w);
      }
      entry.uTrack = buildTrackedUniforms(uSrc, entry.glslKinds);
      entry.lastLightsVer = lightsVer;
      entry.lastShadowCfgVer = shadowCfgVer;
      if (texDirty) entry.lastTexSnap = snapshotTexRefs(uSrc, entry.declaredSamplers, entry.lastTexSnap || []);
      const json = JSON.stringify(next);
      if (texChanged) {
        entry.desc.textures = nextTextures;
        entry.desc.uniforms = next;
        entry.lastTexturesJson = texJson;
        entry.lastUniformsJson = json;
        viewer.setRawShader(entry.slot, JSON.stringify(entry.desc));
      } else if (canRawShaderUniforms && json !== entry.lastUniformsJson) {
        entry.lastUniformsJson = json;
        viewer.setRawShaderUniforms(entry.slot, json);
      }
    }
  }
  let lastLayerMask = null;
  function syncCameraLayer(cameraOverride) {
    if (!canLayerMask) return;
    const cam = cameraOverride?.isCamera ? cameraOverride : activeCamera;
    if (!cam?.layers || typeof cam.layers.mask !== 'number') return;
    const mask = cam.layers.mask >>> 0;
    if (mask !== lastLayerMask) {
      lastLayerMask = mask;
      viewer.setActiveLayerMask(mask);
    }
  }
  sanitizeAllMatrices(matrices);
  viewer.upload(JSON.stringify(description), vertices, indices, images.pack(), matrices);
  uploaded = true;
  images.enableLiveUpload(uploadLiveTexture2D);
  if (canUpdateDataTex && liveTextureEntries.length > 0) {
    for (let k = 0; k < liveTextureEntries.length; k++) {
      const e = liveTextureEntries[k];
      if (e.isData) {
        const typed = packTypedDataTexture(e.tex);
        if (typed) {
          viewer.updateDataTexture(e.texId, typed.width, typed.height, typed.format, typed.bytes);
        }
      }
    }
  }
  if (hasHolderOnly && canInstanceState) {
    pushInstanceState(0, false, 0, null);
  }
  if (canInstanceState) {
    for (let i = 0; i < description.instances.length; i++) {
      const inst = description.instances[i];
      if (inst.layer_mask !== undefined || inst.render_order !== undefined || inst.frustum_culled === false || inst.cast_shadow === false) {
        pushInstanceState(i, true, inst.layer_mask, inst.render_order, inst.frustum_culled !== false, inst.cast_shadow !== false);
      }
    }
    for (let k = 0; k < liveVisEntries.length; k++) {
      const e = liveVisEntries[k];
      if (!e.lastVisible) {
        for (let i = 0; i < e.count; i++) {
          pushInstanceState(e.instStart + i, false, e.layerMask, e.renderOrder, e.frustumCulled, e.lastCastShadow);
        }
      } else if (e.activeCount < e.count) {
        for (let i = e.activeCount; i < e.count; i++) {
          pushInstanceState(e.instStart + i, false, e.layerMask, e.renderOrder, e.frustumCulled, e.lastCastShadow);
        }
      }
    }
  }
  if (gpuSkinEntries.length > 0 && canGpuSkin) {
    scene.updateMatrixWorld(true);
    for (let k = 0; k < gpuSkinEntries.length; k++) {
      const e = gpuSkinEntries[k];
      const sharedGroup = findSharedStandaloneSkinGroup(e.mesh, e.jointCount);
      const xform = e.mesh.bindMode === 'detached'
        ? [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]
        : Array.from(e.mesh.matrixWorld.elements);
      const spec = {
        material: e.matId,
        joint_count: e.jointCount,
        transform: xform,
        state: {
          visible: e.initiallyVisible,
          layer_mask: e.layerMask,
          render_order: e.renderOrder,
          frustum_culled: e.frustumCulled !== false,
          cast_shadow: e.lastCastShadow !== false,
        },
      };
      if (sharedGroup) spec.skin_id = sharedGroup.skinId;
      const receipt = JSON.parse(viewer.attachSkinnedMesh(
        JSON.stringify(spec),
        e.part.vertices,
        e.part.indices,
        e.joints,
        e.weights,
      ));
      e.geomId = receipt.geometry_id;
      e.instId = receipt.instance_id;
      e.skinId = receipt.skin_id;
      registerStandaloneSkinGroup(e, sharedGroup && receipt.skin_id === sharedGroup.skinId ? sharedGroup : null);
      if (canCustomAttr && e.customAttrPayloads.length > 0) {
        for (let a = 0; a < e.customAttrPayloads.length; a++) {
          const ca = e.customAttrPayloads[a];
          ca.geomId = e.geomId;
          viewer.setGeometryCustomAttr(e.geomId, ca.slot, ca.name, ca.data);
          customAttrEntries.push(ca);
        }
      }
      if (e.pendingMorph) {
        e.pendingMorph.geomId = e.geomId;
        gpuMorphEntries.push(e.pendingMorph);
      }
    }
    const maxInst = gpuSkinEntries.reduce((m, e) => Math.max(m, e.instId), description.instances.length - 1);
    syncMatrices = new Float32Array((maxInst + 1) * 16);
    syncMatrices.set(matrices, 0);
    fillIdentityRange(syncMatrices, matrices.length);
    syncGpuSkins();
  }
  if (textures3dEntries.length > 0 && canTexture3D) {
    for (let k = 0; k < textures3dEntries.length; k++) {
      const t = textures3dEntries[k];
      const assigned = t.sampler
        ? viewer.uploadTexture3D(t.width, t.height, t.depth, t.format, t.data, JSON.stringify(t.sampler))
        : viewer.uploadTexture3D(t.width, t.height, t.depth, t.format, t.data);
      if (typeof assigned === 'number' && Number.isInteger(assigned) && assigned >= 0 && assigned !== t.index) {
        tex3dRemap.set(t.index, assigned);
      }
    }
    if (tex3dRemap.size > 0) {
      for (let k = 0; k < rawShaderEntries.length; k++) {
        const textures = rawShaderEntries[k].desc.textures;
        for (const name of Object.keys(textures)) {
          const b = textures[name];
          if (b && b.kind === 'scene3_d' && tex3dRemap.has(b.index)) {
            b.index = tex3dRemap.get(b.index);
          }
        }
        rawShaderEntries[k].lastTexturesJson = JSON.stringify(textures);
      }
    }
  }
  if (customAttrEntries.length > 0 && (canCustomAttr || canCustomAttrEx)) {
    for (let k = 0; k < customAttrEntries.length; k++) {
      const entry = customAttrEntries[k];
      if (entry.divisor && canCustomAttrEx) {
        viewer.setGeometryCustomAttrEx(entry.geomId, entry.slot, entry.name, entry.data, entry.divisor);
      } else if (canCustomAttr) {
        viewer.setGeometryCustomAttr(entry.geomId, entry.slot, entry.name, entry.data);
      }
    }
  }
  const baseEnv = {};
  function refreshSceneLights(forceEnvUpdate = false) {
    const prevLights = extractedLights.slice();
    extractedLights.length = 0;
    const amb = [0, 0, 0];
    const sky = [0, 0, 0];
    const gnd = [0, 0, 0];
    let anyAmb = false;
    const dirs = [];
    const hemis = [];
    const points = [];
    const spots = [];
    let primaryShadowDir = null;
    let spotShadowIndex = null;
    for (let i = 0; i < sceneLightObjs.length; i++) {
      const l = sceneLightObjs[i];
      if (!l || !isEffectiveVisible(l)) continue;
      const intensity = Math.max(0, Number.isFinite(l.intensity) ? l.intensity : 1);
      if (intensity <= 0) continue;
      const c = l.color;
      const rgb = [Math.max(0, c?.r ?? 1), Math.max(0, c?.g ?? 1), Math.max(0, c?.b ?? 1)];
      if (l.isAmbientLight) {
        amb[0] += rgb[0] * intensity;
        amb[1] += rgb[1] * intensity;
        amb[2] += rgb[2] * intensity;
        sky[0] += rgb[0] * intensity;
        sky[1] += rgb[1] * intensity;
        sky[2] += rgb[2] * intensity;
        gnd[0] += rgb[0] * intensity;
        gnd[1] += rgb[1] * intensity;
        gnd[2] += rgb[2] * intensity;
        anyAmb = true;
      } else if (l.isHemisphereLight) {
        const g = l.groundColor;
        const gr = Math.max(0, g?.r ?? 1) * intensity;
        const gg = Math.max(0, g?.g ?? 1) * intensity;
        const gb = Math.max(0, g?.b ?? 1) * intensity;
        const sr = rgb[0] * intensity;
        const sg = rgb[1] * intensity;
        const sb = rgb[2] * intensity;
        sky[0] += sr; sky[1] += sg; sky[2] += sb;
        gnd[0] += gr; gnd[1] += gg; gnd[2] += gb;
        anyAmb = true;
        l.updateWorldMatrix(true, false);
        const pe = l.matrixWorld.elements;
        const hl = Math.hypot(pe[12], pe[13], pe[14]);
        const hDir = hl > 1e-6 ? [pe[12] / hl, pe[13] / hl, pe[14] / hl] : [0, 1, 0];
        if (hemis.length < 2) hemis.push({ dir: hDir, sky: [sr, sg, sb], gnd: [gr, gg, gb] });
      } else if (l.isDirectionalLight || l.isPointLight || l.isSpotLight || l.isRectAreaLight) {
        if (extractedLights.length >= 128) continue;
        l.updateWorldMatrix(true, false);
        const pe = l.matrixWorld.elements;
        if (l.isDirectionalLight) {
          l.target?.updateWorldMatrix(true, false);
          const dir = unitDir(pe, l.target?.matrixWorld?.elements);
          const rec = { kind: 'directional', direction: dir, color: rgb, intensity };
          const casts = Boolean(l.castShadow && shadowsEnabled);
          if (casts && !primaryShadowDir) {
            primaryShadowDir = { obj: l, dir, rgb, intensity };
            extractedLights.unshift(rec);
          } else {
            extractedLights.push(rec);
          }
          const dEntry = { toward: [-dir[0], -dir[1], -dir[2]], col: [rgb[0] * intensity, rgb[1] * intensity, rgb[2] * intensity], casts };
          if (casts && dirs.length > 0 && !dirs[0].casts) dirs.unshift(dEntry);
          else if (dirs.length < 4) dirs.push(dEntry);
          if (dirs.length > 4) dirs.length = 4;
        } else if (l.isPointLight) {
          const dist = l.distance > 0 && Number.isFinite(l.distance) ? l.distance : 0;
          const decay = Number.isFinite(l.decay) ? l.decay : 2;
          extractedLights.push({
            kind: 'point',
            position: [pe[12], pe[13], pe[14]],
            color: rgb,
            intensity,
            range: dist > 0 ? dist : 100,
          });
          if (points.length < 4) {
            points.push({
              pos: [pe[12], pe[13], pe[14]],
              dist,
              col: [rgb[0] * intensity, rgb[1] * intensity, rgb[2] * intensity],
              decay,
            });
          }
        } else if (l.isRectAreaLight) {
          const sx = Math.hypot(pe[0], pe[1], pe[2]) || 1;
          const sy = Math.hypot(pe[4], pe[5], pe[6]) || 1;
          const sz = Math.hypot(pe[8], pe[9], pe[10]) || 1;
          extractedLights.push({
            kind: 'area',
            position: [pe[12], pe[13], pe[14]],
            direction: [-pe[8] / sz, -pe[9] / sz, -pe[10] / sz],
            color: rgb,
            intensity,
            range: 50,
            area_width: Math.max(1e-3, (Number.isFinite(l.width) ? l.width : 1) * sx),
            area_height: Math.max(1e-3, (Number.isFinite(l.height) ? l.height : 1) * sy),
            area_right: [pe[0] / sx, pe[1] / sx, pe[2] / sx],
            area_up: [pe[4] / sy, pe[5] / sy, pe[6] / sy],
          });
        } else {
          l.target?.updateWorldMatrix(true, false);
          const dir = unitDir(pe, l.target?.matrixWorld?.elements);
          const dist = l.distance > 0 && Number.isFinite(l.distance) ? l.distance : 0;
          const decay = Number.isFinite(l.decay) ? l.decay : 2;
          const outer = clamp(l.angle ?? (Math.PI / 3), 0.001, Math.PI * 0.5);
          const penumbra = clamp(l.penumbra ?? 0, 0, 1);
          const idx = extractedLights.push({
            kind: 'spot',
            position: [pe[12], pe[13], pe[14]],
            direction: dir,
            color: rgb,
            intensity,
            range: dist > 0 ? dist : 100,
            inner_cone: outer * (1 - penumbra),
            outer_cone: outer,
          }) - 1;
          if (l.castShadow && shadowsEnabled && spotShadowIndex === null) spotShadowIndex = idx;
          if (spots.length < 2) {
            spots.push({
              pos: [pe[12], pe[13], pe[14]],
              toward: [-dir[0], -dir[1], -dir[2]],
              dist,
              decay,
              col: [rgb[0] * intensity, rgb[1] * intensity, rgb[2] * intensity],
              coneCos: Math.cos(outer),
              penumbraCos: Math.cos(outer * (1 - penumbra)),
            });
          }
        }
      }
    }
    const prevShadowBias = sceneLightsState.shadowBias;
    const prevShadowNormalBias = sceneLightsState.shadowNormalBias;
    const prevShadowMapSize = sceneLightsState.shadowMapSize;
    const prevShadowBounds = sceneLightsState.shadowBounds;
    const prevSpotShadowIndex = sceneLightsState.spotShadowIndex;
    const prevSunDir = sceneLightsState.sunDirection;
    sceneLightsState.ambient = amb;
    sceneLightsState.dirs = dirs;
    sceneLightsState.hemis = hemis;
    sceneLightsState.points = points;
    sceneLightsState.spots = spots;
    sceneLightsState.shadowBias = Number.isFinite(primaryShadowDir?.obj?.shadow?.bias) ? primaryShadowDir.obj.shadow.bias : 0;
    sceneLightsState.shadowNormalBias = Number.isFinite(primaryShadowDir?.obj?.shadow?.normalBias) ? primaryShadowDir.obj.shadow.normalBias : 0;
    sceneLightsState.spotShadowIndex = (!primaryShadowDir && spotShadowIndex !== null) ? spotShadowIndex : null;
    const primaryDir = primaryShadowDir?.dir || (dirs[0] ? [-dirs[0].toward[0], -dirs[0].toward[1], -dirs[0].toward[2]] : null);
    sceneLightsState.sunDirection = primaryDir ? [-primaryDir[0], -primaryDir[1], -primaryDir[2]] : null;
    let shadowMapSize = null;
    let shadowBounds = null;
    if (primaryShadowDir?.obj?.shadow) {
      const sh = primaryShadowDir.obj.shadow;
      const ms = Math.max(sh.mapSize?.x ?? 0, sh.mapSize?.y ?? 0);
      if (ms > 0 && Number.isFinite(ms)) {
        const clamped = Math.max(256, Math.min(2048, ms));
        let p2 = 256;
        while (p2 < clamped && p2 < 2048) p2 <<= 1;
        shadowMapSize = p2;
      }
      const sc = sh.camera;
      if (sc && Number.isFinite(sc.left) && Number.isFinite(sc.right) && Number.isFinite(sc.bottom) && Number.isFinite(sc.top) &&
          sc.right > sc.left && sc.top > sc.bottom) {
        const rawNear = Number.isFinite(sc.near) && sc.near > 0 ? sc.near : 0.5;
        const rawFar = Number.isFinite(sc.far) && sc.far > rawNear ? sc.far : 50;
        const spanXY = Math.max(sc.right - sc.left, sc.top - sc.bottom);
        const effSpan = Math.min(rawFar - rawNear, Math.max(24, spanXY * 2.5));
        shadowBounds = [sc.left, sc.right, sc.bottom, sc.top, rawNear, rawNear + effSpan];
      }
    }
    sceneLightsState.shadowMapSize = shadowMapSize;
    sceneLightsState.shadowBounds = shadowBounds;
    const pack = sceneLightsState.pack;
    const prevPack = sceneLightsState.packClone;
    for (let i = 0; i < 33; i++) {
      pack[i][0] = 0; pack[i][1] = 0; pack[i][2] = 0; pack[i][3] = 0;
    }
    const hasEnvVal = (scene?.environment || hdrEnvConfig) ? clamp(scene?.environmentIntensity ?? 1, 0, 10) : 0;
    pack[0][0] = dirs.length;
    pack[0][1] = hemis.length;
    pack[0][2] = points.length;
    pack[0][3] = spots.length;
    pack[1][0] = amb[0]; pack[1][1] = amb[1]; pack[1][2] = amb[2]; pack[1][3] = hasEnvVal;
    for (let i = 0; i < dirs.length; i++) {
      pack[3 + i][0] = dirs[i].toward[0]; pack[3 + i][1] = dirs[i].toward[1]; pack[3 + i][2] = dirs[i].toward[2]; pack[3 + i][3] = dirs[i].casts ? 1 : 0;
      pack[7 + i][0] = dirs[i].col[0]; pack[7 + i][1] = dirs[i].col[1]; pack[7 + i][2] = dirs[i].col[2]; pack[7 + i][3] = 1;
    }
    for (let i = 0; i < hemis.length; i++) {
      pack[11 + i][0] = hemis[i].dir[0]; pack[11 + i][1] = hemis[i].dir[1]; pack[11 + i][2] = hemis[i].dir[2]; pack[11 + i][3] = 1;
      pack[13 + i][0] = hemis[i].sky[0]; pack[13 + i][1] = hemis[i].sky[1]; pack[13 + i][2] = hemis[i].sky[2]; pack[13 + i][3] = 1;
      pack[15 + i][0] = hemis[i].gnd[0]; pack[15 + i][1] = hemis[i].gnd[1]; pack[15 + i][2] = hemis[i].gnd[2]; pack[15 + i][3] = 1;
    }
    for (let i = 0; i < points.length; i++) {
      pack[17 + i][0] = points[i].pos[0]; pack[17 + i][1] = points[i].pos[1]; pack[17 + i][2] = points[i].pos[2]; pack[17 + i][3] = points[i].dist;
      pack[21 + i][0] = points[i].col[0]; pack[21 + i][1] = points[i].col[1]; pack[21 + i][2] = points[i].col[2]; pack[21 + i][3] = points[i].decay;
    }
    for (let i = 0; i < spots.length; i++) {
      pack[25 + i][0] = spots[i].pos[0]; pack[25 + i][1] = spots[i].pos[1]; pack[25 + i][2] = spots[i].pos[2]; pack[25 + i][3] = spots[i].dist;
      pack[27 + i][0] = spots[i].toward[0]; pack[27 + i][1] = spots[i].toward[1]; pack[27 + i][2] = spots[i].toward[2]; pack[27 + i][3] = spots[i].decay;
      pack[29 + i][0] = spots[i].col[0]; pack[29 + i][1] = spots[i].col[1]; pack[29 + i][2] = spots[i].col[2]; pack[29 + i][3] = spots[i].coneCos;
      pack[31 + i][0] = spots[i].penumbraCos; pack[31 + i][1] = 0; pack[31 + i][2] = 0; pack[31 + i][3] = 0;
    }
    let packChanged = false;
    for (let i = 0; i < 33; i++) {
      const p = pack[i], q = prevPack[i];
      if (p[0] !== q[0] || p[1] !== q[1] || p[2] !== q[2] || p[3] !== q[3]) {
        packChanged = true;
        q[0] = p[0]; q[1] = p[1]; q[2] = p[2]; q[3] = p[3];
      }
    }
    if (packChanged) {
      sceneLightsState.version++;
      sceneLightsState.lightsOnlyJson = null;
    }
    if (sceneLightsState.shadowBias !== prevShadowBias || sceneLightsState.shadowNormalBias !== prevShadowNormalBias) {
      sceneLightsState.shadowCfgVersion++;
    }
    if (extractedLights.length > 0) baseEnv.lights = extractedLights;
    else delete baseEnv.lights;
    if (sceneLightsState.sunDirection) baseEnv.sun_direction = sceneLightsState.sunDirection;
    else delete baseEnv.sun_direction;
    if (anyAmb) {
      baseEnv.ambient_sky = sky;
      baseEnv.ambient_ground = gnd;
      baseEnv.ambient_intensity = 1;
    } else if (!hasAmbient) {
      delete baseEnv.ambient_sky;
      delete baseEnv.ambient_ground;
      delete baseEnv.ambient_intensity;
    }
    if (shadowMapSize !== null) baseEnv.shadow_map_size = shadowMapSize;
    else delete baseEnv.shadow_map_size;
    if (shadowBounds !== null) baseEnv.shadow_bounds = shadowBounds;
    else delete baseEnv.shadow_bounds;
    if (sceneLightsState.spotShadowIndex !== null) baseEnv.spot_shadow_index = sceneLightsState.spotShadowIndex;
    else delete baseEnv.spot_shadow_index;
    let lightsArrChanged = prevLights.length !== extractedLights.length;
    if (!lightsArrChanged) {
      for (let i = 0; i < extractedLights.length; i++) {
        const a = prevLights[i], b = extractedLights[i];
        if (a.kind !== b.kind || a.intensity !== b.intensity || a.range !== b.range ||
            a.inner_cone !== b.inner_cone || a.outer_cone !== b.outer_cone ||
            a.area_width !== b.area_width || a.area_height !== b.area_height ||
            !sameNumArray(a.color, b.color) || !sameNumArray(a.position, b.position) ||
            !sameNumArray(a.direction, b.direction)) {
          lightsArrChanged = true;
          break;
        }
      }
    }
    if (packChanged || lightsArrChanged ||
        shadowMapSize !== prevShadowMapSize ||
        !sameNumArray(shadowBounds, prevShadowBounds) ||
        sceneLightsState.spotShadowIndex !== prevSpotShadowIndex ||
        !sameNumArray(sceneLightsState.sunDirection, prevSunDir)) {
      sceneLightsState.envVersion++;
    }
    if (forceEnvUpdate && canEnv && (Object.keys(baseEnv).length > 0 || prevLights.length !== extractedLights.length)) {
      viewer.setEnvironment(JSON.stringify(baseEnv));
    }
  }
  function applyKeyLightUniforms(uniforms, glslKinds, receiveShadow = true) {
    if (!glslKinds) return;
    if (glslKinds.has('u_komyo_lights')) {
      uniforms.u_komyo_lights = { type: 'vec4_array', value: sceneLightsState.packClone };
    }
    if (glslKinds.has('u_komyo_shadow_cfg')) {
      uniforms.u_komyo_shadow_cfg = {
        type: 'vec4',
        value: [
          sceneLightsState.shadowBias,
          sceneLightsState.shadowNormalBias,
          receiveShadow ? 1 : 0,
          shadowsEnabled ? 1 : 0,
        ],
      };
    }
    if (glslKinds.has('u_komyo_key_dir') || glslKinds.has('u_komyo_key_col')) {
      const dl = extractedLights.find(l => l.kind === 'directional');
      if (dl) {
        if (glslKinds.has('u_komyo_key_dir')) {
          uniforms.u_komyo_key_dir = { type: 'vec4', value: [-dl.direction[0], -dl.direction[1], -dl.direction[2], 1] };
        }
        if (glslKinds.has('u_komyo_key_col')) {
          uniforms.u_komyo_key_col = {
            type: 'vec4',
            value: [dl.color[0] * dl.intensity, dl.color[1] * dl.intensity, dl.color[2] * dl.intensity, 1],
          };
        }
      }
    }
  }
  if (fogConfig !== null) Object.assign(baseEnv, fogConfig);
  if (bgConfig !== null) Object.assign(baseEnv, bgConfig);
  if (hdrEnvConfig !== null) Object.assign(baseEnv, hdrEnvConfig);
  refreshSceneLights(false);
  if (instAttrTexEntries.length > 0 && canAddDataTex) {
    for (let k = 0; k < instAttrTexEntries.length; k++) {
      uploadInstAttrTexSpec(instAttrTexEntries[k]);
    }
  }
  if (rawShaderEntries.length > 0 && canRawShader) {
    for (let k = 0; k < rawShaderEntries.length; k++) {
      uploadNewRawShaderEntry(rawShaderEntries[k]);
    }
  }
  if (gpuMorphEntries.length > 0) {
    for (let k = 0; k < gpuMorphEntries.length; k++) {
      const entry = gpuMorphEntries[k];
      if (entry.geomId >= 0) {
        viewer.setMorphTargets(entry.geomId, entry.targetCount, entry.posDeltas, entry.normalDeltas);
      }
    }
    syncGpuMorphs(true);
  }
  if (hasOverlays) syncOverlays();
  if (canEnv && Object.keys(baseEnv).length > 0) {
    viewer.setEnvironment(JSON.stringify(baseEnv));
  }
  syncCameraLayer(null);
  function setShadowsEnabled(enabled) {
    const next = Boolean(enabled);
    if (next === shadowsEnabled) return;
    shadowsEnabled = next;
    sceneLightsState.shadowCfgVersion++;
    syncLiveVisibility();
    if (gpuSkinEntries.length > 0) syncGpuSkins();
  }
  let transformsSent = false;
  let sameTickAuto = false;
  let sameTickAutoScheduled = false;
  function syncGeneral(cameraOverride, syncOpts = null) {
    const isOverridePass = Boolean(syncOpts?.isOverridePass);
    if (scene.matrixWorldAutoUpdate !== false) {
      sameTickAuto = true;
      if (!sameTickAutoScheduled) {
        sameTickAutoScheduled = true;
        queueMicrotask(() => {
          sameTickAuto = false;
          sameTickAutoScheduled = false;
        });
      }
    }
    const reuseMatrices = scene.matrixWorldAutoUpdate === false && sameTickAuto && initialized && transformsSent && poseCount === 0;
    if (!reuseMatrices) {
      const matDirty = update();
      if (!isOverridePass) refreshSceneLights(false);
      if (gpuSkinEntries.length > 0) {
        const copyBase = matDirty || !transformsSent;
        if (copyBase) {
          syncMatrices.set(matrices, 0);
        }
        const skinInstDirty = syncGpuSkins(copyBase);
        if (copyBase || skinInstDirty) {
          viewer.setTransforms(syncMatrices);
          transformsSent = true;
        }
      } else if (description.instances.length > 0 && (matDirty || !transformsSent)) {
        viewer.setTransforms(matrices);
        transformsSent = true;
      }
      if (poseCount > 0) viewer.setVertices(vertices);
      if (gpuMorphEntries.length > 0) syncGpuMorphs(false);
      if (!isOverridePass && liveTextureEntries.length > 0) syncLiveTextures();
    }
    if (dynamicGeomEntries.length > 0 || customAttrEntries.length > 0 || instAttrTexEntries.length > 0) syncDynamicGeometries();
    if (liveVisEntries.length > 0) syncLiveVisibility();
    if (!isOverridePass) {
      if (liveMatEntries.length > 0) syncLiveMaterials();
      if (rawShaderEntries.length > 0) syncRawShaderUniforms();
    }
    if (hasOverlays) syncOverlays();
    syncCameraLayer(cameraOverride);
  }
  function syncFlat(cameraOverride) {
    if (cameraOverride) syncCameraLayer(cameraOverride);
    if (dynamicGeomEntries.length > 0) syncDynamicGeometries();
    if (liveTextureEntries.length > 0) syncLiveTextures();
    if (liveVisEntries.length > 0) syncLiveVisibility();
    if (liveMatEntries.length > 0) syncLiveMaterials();
    if (scene.parent === null && !hadParent && scene.matrixAutoUpdate &&
        !scene.matrixWorldNeedsUpdate && scene.matrixWorldAutoUpdate && identity[0] === 1) {
      const p = scene.position, q = scene.quaternion, s = scene.scale;
      if (p.x === trs[0] && p.y === trs[1] && p.z === trs[2] &&
          q._x === trs[3] && q._y === trs[4] && q._z === trs[5] && q._w === trs[6] &&
          s.x === trs[7] && s.y === trs[8] && s.z === trs[9]) {
        if (isUnitQS) {
          const first = findFirstDirtyUnitQS(scene, simpleMeshes, pos3, simpleCount);
          if (first === simpleCount) {
            viewer.setTransforms(matrices);
            return;
          }
          if (first >= 0) {
            const next = updateUnitQSFrom(first, scene, simpleMeshes, pos3, trs, matrices, simpleCount);
            if (next === simpleCount) {
              viewer.setTransforms(matrices);
              return;
            }
            if (next >= 0) {
              isUnitQS = false;
              if (updateFlatFrom(next, scene, simpleMeshes, trs, matrices, simpleCount)) {
                viewer.setTransforms(matrices);
                return;
              }
            }
          }
          isUnitQS = false;
        } else {
          const first = findFirstDirtyFlat(scene, simpleMeshes, trs, simpleCount);
          if (first === simpleCount) {
            viewer.setTransforms(matrices);
            return;
          }
          if (first >= 0 && updateFlatFrom(first, scene, simpleMeshes, trs, matrices, simpleCount)) {
            viewer.setTransforms(matrices);
            return;
          }
        }
      }
    }
    isUnitQS = false;
    update();
    viewer.setTransforms(matrices);
  }
  function ensureNodeTracked(obj) {
    if (poseCount !== 0) return -1;
    const existing = nodeIndex.get(obj);
    if (existing !== undefined) return existing;
    const pIdx = obj !== scene && obj.parent ? ensureNodeTracked(obj.parent) : -1;
    const idx = nodes.length;
    nodeIndex.set(obj, idx);
    nodes.push(obj);
    nodeExpectedParent.push(obj.parent);
    const nextParents = new Int32Array(idx + 1);
    nextParents.set(nodeParents);
    nextParents[idx] = pIdx;
    nodeParents = nextParents;
    const nextHasChild = new Uint8Array(idx + 1);
    nextHasChild.set(hasChild);
    if (pIdx >= 0) nextHasChild[pIdx] = 1;
    hasChild = nextHasChild;
    const nextTrs = new Float64Array((idx + 1) * 10);
    nextTrs.set(trs);
    nextTrs.fill(NaN, idx * 10);
    trs = nextTrs;
    const nextDirty = new Uint8Array(idx + 1);
    nextDirty.set(dirty);
    nextDirty[idx] = 1;
    dirty = nextDirty;
    const nextIdentity = new Uint8Array(idx + 1);
    nextIdentity.set(identity);
    identity = nextIdentity;
    if (typeof obj.quaternion?._x !== 'number') hasPrivateQuat = false;
    return idx;
  }

  function retireMeshRecord(rec, ops) {
    rec.removed = true;
    for (const r of rec.ranges) {
      if (r.visEntry) r.visEntry.removed = true;
      if (r.matEntry) r.matEntry.removed = true;
      if (r.dynGeomEntry) r.dynGeomEntry.removed = true;
      if (r.morphEntry) r.morphEntry.removed = true;
      if (Number.isInteger(r.instSlotIdx)) instancedRemoved[r.instSlotIdx] = true;
      if (ops) {
        for (let i = 0; i < r.count; i++) ops.push({ op: 'remove_instance', index: r.instStart + i });
      }
    }
    for (const se of rec.skinEntries) {
      se.removed = true;
      if (se.pendingMorph) se.pendingMorph.removed = true;
      if (se.matEntry) se.matEntry.removed = true;
      if (ops && se.instId >= 0) ops.push({ op: 'remove_instance', index: se.instId });
    }
  }

  const geomDisposeRegistry = new Map();
  const releasedGeomIds = new Set();
  function watchGeometryDispose(geom, geomId, mesh) {
    if (!canReleaseResource || !geom || typeof geom.addEventListener !== 'function') return;
    let bucket = geomDisposeRegistry.get(geom);
    if (!bucket) {
      bucket = { geomIds: new Set(), meshes: new Set() };
      geomDisposeRegistry.set(geom, bucket);
      onDisposeOnce(geom, () => {
        geomDisposeRegistry.delete(geom);
        geometry.delete(geom);
        for (const gid of bucket.geomIds) {
          if (!releasedGeomIds.has(gid)) {
            releasedGeomIds.add(gid);
            try { viewer.releaseResource(0, gid); } catch { /* viewer disposed */ }
          }
          for (let i = 0; i < gpuMorphEntries.length; i++) {
            if (gpuMorphEntries[i].geomId === gid) gpuMorphEntries[i].removed = true;
          }
          for (let i = 0; i < dynamicGeomEntries.length; i++) {
            if (dynamicGeomEntries[i].geomId === gid) dynamicGeomEntries[i].removed = true;
          }
          for (let i = 0; i < customAttrEntries.length; i++) {
            if (customAttrEntries[i].geomId === gid) customAttrEntries[i].removed = true;
          }
          for (let i = 0; i < instAttrTexEntries.length; i++) {
            const sp = instAttrTexEntries[i];
            if (sp.geomId === gid && !sp.removed) {
              sp.removed = true;
              if (sp.texId >= 0 && canReleaseResource && !releasedTexIds.has(sp.texId)) {
                releasedTexIds.add(sp.texId);
                try { viewer.releaseResource(1, sp.texId); } catch { /* viewer disposed */ }
              }
            }
          }
          for (let i = 0; i < gpuSkinEntries.length; i++) {
            if (gpuSkinEntries[i].geomId === gid) gpuSkinEntries[i].removed = true;
          }
        }
        const disposeOps = [];
        for (const m of bucket.meshes) {
          const rec = trackedMeshes.get(m);
          if (rec && rec.geometry === geom) {
            if (!rec.removed) retireMeshRecord(rec, canMutateScene ? disposeOps : null);
            trackedMeshes.delete(m);
            geometry.delete(m);
          }
        }
        if (disposeOps.length > 0) {
          try { viewer.mutateScene(JSON.stringify(disposeOps)); } catch { /* viewer disposed */ }
        }
      });
    }
    bucket.geomIds.add(geomId);
    if (mesh) bucket.meshes.add(mesh);
  }
  for (const [m, rec] of trackedMeshes) {
    if (m.geometry) {
      for (const se of rec.skinEntries) {
        if (se.geomId >= 0) watchGeometryDispose(m.geometry, se.geomId, m);
      }
      for (const r of rec.ranges) {
        const gId = description.instances[r.instStart]?.geometry;
        if (Number.isInteger(gId)) watchGeometryDispose(m.geometry, gId, m);
      }
    }
  }

  function growTransformBuffers(minInstances) {
    const needed = minInstances * 16;
    if (needed > matrices.length) {
      const prevLen = matrices.length;
      const nextM = new Float32Array(needed);
      nextM.set(matrices);
      fillIdentityRange(nextM, prevLen);
      matrices = nextM;
      transformsSent = false;
    }
    if (gpuSkinEntries.length > 0) {
      if (syncMatrices === matrices || needed > syncMatrices.length) {
        const prevLen = syncMatrices.length;
        const nextSM = new Float32Array(Math.max(needed, matrices.length));
        nextSM.set(syncMatrices);
        fillIdentityRange(nextSM, prevLen);
        syncMatrices = nextSM;
        transformsSent = false;
      }
    } else {
      syncMatrices = matrices;
    }
  }

  function reconcileScene() {
    if (!canMutateScene || !includeHidden || poseCount > 0 || batchedCount > 0) return false;
    const currentMeshes = new Set();
    const currentAux = new Set();
    const traverse = typeof scene.traverse === 'function' ? cb => scene.traverse(cb) : cb => scene.traverseVisible(cb);
    traverse(obj => {
      if (obj.isMesh) currentMeshes.add(obj);
      else if (obj.isLine || obj.isSprite || obj.isPoints || obj.isLight) currentAux.add(obj);
    });
    let auxChanged = currentAux.size !== trackedAuxObjects.size;
    if (!auxChanged) {
      for (const aux of currentAux) {
        if (!trackedAuxObjects.has(aux)) { auxChanged = true; break; }
      }
    }
    if (auxChanged) {
      const prevLineScratch = new Map();
      for (let i = 0; i < lineObjects.length; i++) prevLineScratch.set(lineObjects[i].obj, lineObjects[i].scratch);
      const prevSpriteTex = new Map();
      for (let i = 0; i < spriteEntries.length; i++) prevSpriteTex.set(spriteEntries[i].obj, spriteEntries[i].texRef);
      const prevPointsMeta = new Map();
      for (let i = 0; i < pointsEntries.length; i++) prevPointsMeta.set(pointsEntries[i].obj, pointsEntries[i]);
      const prevLightCount = sceneLightObjs.length;
      const prevLightsSet = new Set(sceneLightObjs);

      trackedAuxObjects.clear();
      sceneLightObjs.length = 0;
      lineObjects.length = 0;
      spriteEntries.length = 0;
      pointsEntries.length = 0;
      let lightsChanged = false;
      let nextHasAmbient = false;
      for (const aux of currentAux) {
        trackedAuxObjects.add(aux);
        if (aux.isLight) {
          if (canEnv) {
            sceneLightObjs.push(aux);
            if (!prevLightsSet.has(aux)) lightsChanged = true;
            if (aux.isAmbientLight || aux.isHemisphereLight) nextHasAmbient = true;
          }
        } else if (aux.isLine) {
          if (canLines) lineObjects.push({ obj: aux, scratch: prevLineScratch.get(aux) || null });
        } else if (aux.isSprite) {
          if (canSprites) {
            const texRef = prevSpriteTex.has(aux)
              ? prevSpriteTex.get(aux)
              : (aux.material?.map ? images.reference(aux.material.map) : null);
            spriteEntries.push({ obj: aux, texRef });
          }
        } else if (aux.isPoints) {
          if (canPoints) {
            const prev = prevPointsMeta.get(aux);
            const texRef = prev
              ? prev.texRef
              : (aux.material?.map ? images.reference(aux.material.map) : null);
            pointsEntries.push({ obj: aux, texRef, scratch: prev?.scratch || null });
          }
        }
      }
      if (sceneLightObjs.length !== prevLightCount) lightsChanged = true;
      hasAmbient = nextHasAmbient;
      hasOverlays = lineObjects.length > 0 || spriteEntries.length > 0 || pointsEntries.length > 0;
      if (hasOverlays) {
        isFlatDirect = false;
        isUnitQS = false;
      }
      if (lightsChanged) refreshSceneLights(true);
      if (hasOverlays || lastLineSlots > 0 || lastSpriteSlots > 0 || lastPointsSlots > 0) syncOverlays();
    }

    const toAdd = [];
    const toSwap = [];
    for (const mesh of currentMeshes) {
      const rec = trackedMeshes.get(mesh);
      const curGeom = mesh.geometry || null;
      const curPosCount = curGeom?.attributes?.position?.count ?? 0;
      const geomChanged = Boolean(rec && (
        rec.geometry !== curGeom ||
        rec.posCount !== curPosCount ||
        rec.skinEntries.some(se => releasedGeomIds.has(se.geomId))
      ));
      if (!rec || geomChanged) {
        if (mesh.isBatchedMesh) return false;
        const attr = curGeom?.attributes;
        if (mesh.isSkinnedMesh) {
          if (!canGpuSkin || !mesh.skeleton?.bones?.length || mesh.skeleton.bones.length > 256 || !attr?.skinIndex || !attr?.skinWeight) {
            return false;
          }
        }
        const morphPos = (!mesh.isInstancedMesh && curGeom?.morphAttributes?.position?.length > 0)
          ? curGeom.morphAttributes.position : null;
        if (morphPos && (!canGpuMorph || morphPos.length > 256)) return false;
        toAdd.push(mesh);
        if (geomChanged) toSwap.push([mesh, rec]);
      }
    }

    const ops = [];
    for (let si = 0; si < toSwap.length; si++) {
      const [mesh, rec] = toSwap[si];
      if (!rec.removed) retireMeshRecord(rec, ops);
      trackedMeshes.delete(mesh);
    }
    for (const [mesh, rec] of trackedMeshes) {
      const present = currentMeshes.has(mesh);
      if (!present && !rec.removed) {
        retireMeshRecord(rec, ops);
      } else if (present && rec.removed) {
        rec.removed = false;
        for (const r of rec.ranges) {
          if (r.visEntry) {
            r.visEntry.removed = false;
            r.visEntry.lastVisible = null;
          }
          if (r.matEntry) r.matEntry.removed = false;
          if (r.dynGeomEntry) r.dynGeomEntry.removed = false;
          if (r.morphEntry) r.morphEntry.removed = false;
          if (Number.isInteger(r.instSlotIdx)) instancedRemoved[r.instSlotIdx] = false;
        }
        for (const se of rec.skinEntries) {
          se.removed = false;
          se.lastVisible = null;
          if (se.pendingMorph) se.pendingMorph.removed = false;
          if (se.matEntry) se.matEntry.removed = false;
        }
      }
    }
    if (ops.length > 0) viewer.mutateScene(JSON.stringify(ops));

    let addedSkins = false;
    let addedMorphs = false;
    let addedInst = false;
    for (let ai = 0; ai < toAdd.length; ai++) {
      const mesh = toAdd[ai];
      const g = mesh.geometry, attr = g?.attributes;
      const gPosCount = attr?.position?.count ?? 0;
      if (!attr?.position || !mesh.material) {
        trackedMeshes.set(mesh, { geometry: g || null, posCount: gPosCount, ranges: [], skinEntries: [], removed: false });
        continue;
      }
      const total = g.index?.count ?? attr.position.count;
      const grouped = Array.isArray(mesh.material);
      const groups = grouped ? (g.groups || []) : [{ start: 0, count: total }];
      const isInstGeom = isInstancedGeometryMesh(mesh);
      const isPoolMesh = Boolean(mesh.isInstancedMesh || isInstGeom);
      let count, instCap;
      if (mesh.isInstancedMesh) {
        count = mesh.count;
        instCap = Math.max(count, mesh.instanceMatrix?.count ?? count);
      } else if (isInstGeom) {
        const pool = resolveInstancedGeometryPool(g, true);
        count = pool.count;
        instCap = pool.cap;
      } else {
        count = 1;
        instCap = 1;
      }
      if (!groups.length || instCap <= 0) {
        trackedMeshes.set(mesh, { geometry: g || null, posCount: gPosCount, ranges: [], skinEntries: [], removed: false });
        continue;
      }
      const morphPosAttrs = (!isPoolMesh && g.morphAttributes?.position?.length > 0)
        ? g.morphAttributes.position : null;
      const useGpuSkin = Boolean(mesh.isSkinnedMesh);
      const useGpuMorph = Boolean(canGpuMorph && morphPosAttrs && morphPosAttrs.length <= 256);
      const vis = isEffectiveVisible(mesh);
      const meshLayerMask = mesh.layers && typeof mesh.layers.mask === 'number' ? (mesh.layers.mask >>> 0) : 0xffffffff;
      const meshRenderOrder = Number.isFinite(mesh.renderOrder) && Math.trunc(mesh.renderOrder) !== 0
        ? clampI32(mesh.renderOrder)
        : null;
      if (useGpuSkin) syncSkinnedBindInverse(mesh);
      else mesh.updateWorldMatrix(true, false);
      const rec = { geometry: g || null, posCount: gPosCount, ranges: [], skinEntries: [], removed: false };
      trackedMeshes.set(mesh, rec);

      for (let gi = 0; gi < groups.length; gi++) {
        const group = groups[gi];
        const m = grouped ? mesh.material[group.materialIndex] : mesh.material;
        if (!m || m.visible === false) continue;
        const start = Math.max(0, group.start || 0);
        const end = Math.min(total, start + (group.count ?? total));
        const length = end - start - ((end - start) % 3);
        if (length <= 0) continue;
        const colors = m.vertexColors ? attr.color : null;

        if (useGpuSkin) {
          const part = primitive(mesh, start, length, colors, false, warn, m);
          const skinBufs = extractSkinBuffers(attr, part.source, mesh.skeleton.bones.length);
          const customAttrPayloads = [];
          let skinCustomNames = [];
          if (canCustomAttr || canRawShader) {
            skinCustomNames = extractCustomAttrs(g, part.source, -1, customAttrPayloads, warn);
          }
          const meshCtx = {
            customAttrs: skinCustomNames.slice(),
            customAttrExprs: skinCustomNames.exprMap || null,
            isInstanced: false,
            instancedMesh: null,
            supportsSkinning: true,
            supportsMorph: useGpuMorph,
            customDepthMaterial: mesh.customDepthMaterial || null,
            instanceColorSlot: null,
            receiveShadow: meshReceiveShadow(mesh),
          };
          const beforeRawLen = rawShaderEntries.length;
          const beforeMatLen = description.materials.length;
          const matId = material(m, null, 0, meshCtx);
          if (canRawShader && rawShaderEntries.length > beforeRawLen) {
            for (let ri = beforeRawLen; ri < rawShaderEntries.length; ri++) {
              uploadNewRawShaderEntry(rawShaderEntries[ri]);
            }
          }
          if (description.materials.length > beforeMatLen) {
            viewer.mutateScene(JSON.stringify([{ op: 'add_material', material: description.materials[matId] }]));
          }
          const xform = mesh.bindMode === 'detached'
            ? [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]
            : Array.from(mesh.matrixWorld.elements);
          const effSkinCast = meshCastShadow(mesh);
          const sharedGroup = findSharedStandaloneSkinGroup(mesh, mesh.skeleton.bones.length);
          const spec = {
            material: matId,
            joint_count: mesh.skeleton.bones.length,
            transform: xform,
            state: {
              visible: vis,
              layer_mask: meshLayerMask,
              render_order: meshRenderOrder,
              frustum_culled: mesh.frustumCulled !== false,
              cast_shadow: effSkinCast,
            },
          };
          if (sharedGroup) spec.skin_id = sharedGroup.skinId;
          const receipt = JSON.parse(viewer.attachSkinnedMesh(
            JSON.stringify(spec),
            part.vertices,
            part.indices,
            skinBufs.joints,
            skinBufs.weights,
          ));
          const geomId = receipt.geometry_id;
          const instId = receipt.instance_id;
          const skinId = receipt.skin_id;
          description.instances.length = Math.max(description.instances.length, instId + 1);
          isFlatDirect = false;
          isUnitQS = false;
          for (let a = 0; a < customAttrPayloads.length; a++) {
            const ca = customAttrPayloads[a];
            ca.geomId = geomId;
            if (canCustomAttr) viewer.setGeometryCustomAttr(geomId, ca.slot, ca.name, ca.data);
            customAttrEntries.push(ca);
          }
          let pendingMorph = null;
          if (useGpuMorph) {
            pendingMorph = packMorphData(mesh, part.source, attr, morphPosAttrs, geomId);
            pendingMorph.removed = false;
            viewer.setMorphTargets(geomId, pendingMorph.targetCount, pendingMorph.posDeltas, pendingMorph.normalDeltas);
            gpuMorphEntries.push(pendingMorph);
            addedMorphs = true;
          }
          let matEntry = null;
          if (!grouped) {
            matEntry = { mesh, instIndex: instId, meshCtx, lastMaterial: m, removed: false };
            liveMatEntries.push(matEntry);
          }
          const skinEntry = {
            mesh,
            part,
            joints: skinBufs.joints,
            weights: skinBufs.weights,
            jointCount: mesh.skeleton.bones.length,
            matId,
            layerMask: meshLayerMask,
            renderOrder: meshRenderOrder,
            frustumCulled: mesh.frustumCulled !== false,
            initiallyVisible: vis,
            lastCastShadow: effSkinCast,
            customAttrPayloads,
            pendingMorph,
            matEntry,
            boneBuf: new Float32Array(mesh.skeleton.bones.length * 16),
            skinId,
            geomId,
            instId,
            lastVisible: vis,
            removed: false,
          };
          gpuSkinEntries.push(skinEntry);
          registerStandaloneSkinGroup(skinEntry, sharedGroup && skinId === sharedGroup.skinId ? sharedGroup : null);
          rec.skinEntries.push(skinEntry);
          growTransformBuffers(instId + 1);
          watchGeometryDispose(g, geomId, mesh);
          addedSkins = true;
          continue;
        }

        const preserveAllVerts = Boolean((canMutateScene || canUpdateGeomIndices) && !grouped && g.index && start === 0 && length <= g.index.count);
        const part = primitive(mesh, start, length, colors, false, warn, m, preserveAllVerts);
        let geomId;
        if (canAddGeometry) {
          geomId = viewer.addGeometry(part.vertices, part.indices);
        } else {
          const gReceipt = JSON.parse(viewer.mutateScene(JSON.stringify([{
            op: 'add_geometry',
            vertices: Array.from(part.vertices),
            indices: Array.from(part.indices),
          }])));
          geomId = gReceipt?.geometry_ids?.[0];
        }
        if (!Number.isInteger(geomId)) return false;
        const addedCustom = [];
        let customNames = [];
        let customExprs = null;
        let instAttrTexSpec = null;
        if (canCustomAttr || canRawShader) {
          const extraIc = (mesh.isInstancedMesh && mesh.instanceColor && canAddDataTex && canRawShader) ? mesh.instanceColor : null;
          customNames = extractCustomAttrs(g, part.source, geomId, addedCustom, warn, extraIc, instCap);
          geomCustomAttrNames.set(geomId, customNames);
          customExprs = customNames.exprMap || null;
          if (customExprs) geomCustomAttrExprs.set(geomId, customExprs);
          instAttrTexSpec = customNames.instAttrTexSpec || null;
          if (instAttrTexSpec) {
            geomInstAttrTex.set(geomId, instAttrTexSpec);
            uploadInstAttrTexSpec(instAttrTexSpec);
            instAttrTexEntries.push(instAttrTexSpec);
          }
        }
        let instanceColorSlot = null;
        if (mesh.isInstancedMesh && mesh.instanceColor && !instAttrTexSpec?.instanceColorExpr && canCustomAttrEx && canRawShader && customNames.length < 4) {
          instanceColorSlot = customNames.length;
          const icData = new Float32Array(instCap * 4);
          for (let i = 0; i < instCap; i++) {
            icData[i * 4] = mesh.instanceColor.getX(i);
            icData[i * 4 + 1] = mesh.instanceColor.getY(i);
            icData[i * 4 + 2] = mesh.instanceColor.getZ(i);
            icData[i * 4 + 3] = 1;
          }
          customNames.push('aInstanceColor');
          geomCustomAttrNames.set(geomId, customNames);
          addedCustom.push({
            geomId,
            slot: instanceColorSlot,
            name: 'aInstanceColor',
            data: icData,
            divisor: 1,
            attr: mesh.instanceColor,
            lastVer: mesh.instanceColor.version ?? 0,
            isInstanced: true,
            isInstanceColor: true,
            cap: instCap,
            removed: false,
          });
        }
        for (let ci = 0; ci < addedCustom.length; ci++) {
          const ca = addedCustom[ci];
          if (ca.divisor && canCustomAttrEx) {
            viewer.setGeometryCustomAttrEx(ca.geomId, ca.slot, ca.name, ca.data, ca.divisor);
          } else if (canCustomAttr) {
            viewer.setGeometryCustomAttr(ca.geomId, ca.slot, ca.name, ca.data);
          }
          customAttrEntries.push(ca);
        }
        let morphEntry = null;
        if (useGpuMorph) {
          morphEntry = packMorphData(mesh, part.source, attr, morphPosAttrs, geomId);
          morphEntry.removed = false;
          viewer.setMorphTargets(geomId, morphEntry.targetCount, morphEntry.posDeltas, morphEntry.normalDeltas);
          gpuMorphEntries.push(morphEntry);
          addedMorphs = true;
        }
        const meshCtx = {
          customAttrs: customNames,
          customAttrExprs: customExprs,
          instAttrTexSpec,
          instanceColorExpr: instAttrTexSpec?.instanceColorExpr || null,
          isInstanced: Boolean(mesh.isInstancedMesh),
          instancedMesh: mesh.isInstancedMesh ? mesh : null,
          supportsSkinning: false,
          supportsMorph: useGpuMorph,
          customDepthMaterial: mesh.customDepthMaterial || null,
          instanceColorSlot,
          receiveShadow: meshReceiveShadow(mesh),
        };
        const effFrustumCulled = (isInstGeom || Boolean(instAttrTexSpec)) ? false : (mesh.frustumCulled !== false);
        const effCastShadow = meshCastShadow(mesh);
        const beforeRawLen = rawShaderEntries.length;
        const beforeMatLen = description.materials.length;
        const hasGpuInstColor = instanceColorSlot !== null || Boolean(instAttrTexSpec?.instanceColorExpr);
        const sharedMat = (mesh.isInstancedMesh && mesh.instanceColor && !hasGpuInstColor)
          ? null : material(m, null, 0, meshCtx);
        const instOps = [];
        if (sharedMat !== null && description.materials.length > beforeMatLen) {
          instOps.push({ op: 'add_material', material: description.materials[sharedMat] });
        }
        const xform = Array.from(mesh.matrixWorld.elements);
        for (let i = 0; i < instCap; i++) {
          let matId = sharedMat;
          if (matId === null) {
            const bLen = description.materials.length;
            matId = material(m, mesh.instanceColor, i, meshCtx);
            if (description.materials.length > bLen) {
              instOps.push({ op: 'add_material', material: description.materials[matId] });
            }
          }
          instOps.push({
            op: 'add_instance',
            geometry: geomId,
            material: matId,
            transform: xform,
            state: {
              visible: vis && (i < count),
              layer_mask: meshLayerMask,
              render_order: meshRenderOrder,
              frustum_culled: effFrustumCulled,
              cast_shadow: effCastShadow,
            },
          });
        }
        if (canRawShader && rawShaderEntries.length > beforeRawLen) {
          for (let ri = beforeRawLen; ri < rawShaderEntries.length; ri++) {
            uploadNewRawShaderEntry(rawShaderEntries[ri]);
          }
        }
        const iReceipt = JSON.parse(viewer.mutateScene(JSON.stringify(instOps)));
        const instStart = iReceipt?.instance_ids?.[0];
        if (!Number.isInteger(instStart)) return false;
        description.instances.length = Math.max(description.instances.length, instStart + instCap);
        isFlatDirect = false;
        isUnitQS = false;
        growTransformBuffers(instStart + instCap);

        let visEntry = null;
        if (canInstanceState) {
          visEntry = {
            mesh,
            instStart,
            count: instCap,
            activeCount: count,
            lastVisible: vis,
            lastCastShadow: effCastShadow,
            layerMask: meshLayerMask,
            renderOrder: meshRenderOrder,
            frustumCulled: effFrustumCulled,
            removed: false,
          };
          liveVisEntries.push(visEntry);
        }
        let instSlotIdx = null;
        if (isPoolMesh) {
          instSlotIdx = instancedCount;
          instancedMeshes.push(mesh);
          instancedRemoved.push(false);
          instancedIsGeom.push(isInstGeom);
          instancedGeomIds.push(geomId);
          instancedMatIds.push(sharedMat ?? 0);
          instancedVisRefs.push(visEntry);
          instancedCount = instancedMeshes.length;
          const nextOff = new Uint32Array(instancedCount);
          nextOff.set(instancedOffsetArr);
          nextOff[instSlotIdx] = instStart * 16;
          instancedOffsetArr = nextOff;
          const nextCnt = new Uint32Array(instancedCount);
          nextCnt.set(instancedCountArr);
          nextCnt[instSlotIdx] = count;
          instancedCountArr = nextCnt;
          const nextCap = new Uint32Array(instancedCount);
          nextCap.set(instancedCapArr);
          nextCap[instSlotIdx] = instCap;
          instancedCapArr = nextCap;
          const nextSt = new Uint32Array(instancedCount);
          nextSt.set(instancedStartArr);
          nextSt[instSlotIdx] = instStart;
          instancedStartArr = nextSt;
          const nextVer = new Int32Array(instancedCount).fill(-1);
          nextVer.set(instancedMatVer);
          instancedMatVer = nextVer;
          const nIdx = ensureNodeTracked(mesh);
          const nextINode = new Int32Array(instancedCount).fill(-1);
          nextINode.set(instancedNodeIdx);
          nextINode[instSlotIdx] = nIdx;
          instancedNodeIdx = nextINode;
          transformsSent = false;
          addedInst = true;
        } else {
          copyMatrix(mesh.matrixWorld.elements, matrices, instStart * 16);
          sanitizeAffineMat4(matrices, instStart * 16);
          transformsSent = false;
          simpleMeshes.push(mesh);
          simpleCount = simpleMeshes.length;
          const nextOffsets = new Uint32Array(simpleCount);
          nextOffsets.set(simpleOffsetArr);
          nextOffsets[simpleCount - 1] = instStart * 16;
          simpleOffsetArr = nextOffsets;
          const nIdx = ensureNodeTracked(mesh);
          const nextNodeIdx = new Int32Array(simpleCount);
          nextNodeIdx.set(simpleNodeIdx);
          nextNodeIdx[simpleCount - 1] = nIdx;
          simpleNodeIdx = nextNodeIdx;
        }
        let dynGeomEntry = null;
        if (!useGpuMorph) {
          if (g.index && Array.isArray(g.index.updateRanges) && g.index.updateRanges.length > 0 && typeof g.index.clearUpdateRanges === 'function') {
            g.index.clearUpdateRanges();
          }
          dynGeomEntry = {
            geomId,
            geom: g,
            totalIndices: length,
            indexStart: start,
            indexAttr: g.index || null,
            lastIndexVer: g.index?.version ?? 0,
            isIdentitySrc: Boolean(part.isIdentity),
            invSourceMap: null,
            idxScratch: null,
            lastDrawStart: -1,
            lastDrawCount: -1,
            source: part.source,
            colors,
            posAttr: attr.position,
            normAttr: attr.normal || null,
            uvAttr: attr.uv || null,
            lastPosVer: attr.position.version ?? 0,
            lastNormVer: attr.normal?.version ?? 0,
            lastUvVer: attr.uv?.version ?? 0,
            lastColVer: colors?.version ?? 0,
            scratch: null,
            removed: false,
          };
          dynamicGeomEntries.push(dynGeomEntry);
        }
        let matEntry = null;
        if (!isPoolMesh && !grouped) {
          matEntry = { mesh, instIndex: instStart, meshCtx, lastMaterial: m, removed: false };
          liveMatEntries.push(matEntry);
        }
        watchGeometryDispose(g, geomId, mesh);
        rec.ranges.push({ instStart, count: instCap, visEntry, matEntry, dynGeomEntry, morphEntry, instSlotIdx });
      }
    }
    if (addedInst) writeInstanced();
    if (addedSkins) syncGpuSkins();
    if (addedMorphs) syncGpuMorphs(true);
    return true;
  }

  return {
    warnings: [...warnings],
    sync(cameraOverride, syncOpts = null) {
      return isFlatDirect ? syncFlat(cameraOverride) : syncGeneral(cameraOverride, syncOpts);
    },
    reconcileScene,
    baseEnv,
    get envVersion() { return sceneLightsState.envVersion; },
    getActiveLayerMask() { return lastLayerMask; },
    setShadowsEnabled,
    syncLights() { refreshSceneLights(false); },
    getLightsPack() { return sceneLightsState.pack; },
    getShadowConfig() {
      return [
        sceneLightsState.shadowBias,
        sceneLightsState.shadowNormalBias,
        1,
        shadowsEnabled ? 1 : 0,
      ];
    },
    get hasGpuSkins() { return gpuSkinEntries.length > 0; },
    dispose() {
      bridgeDisposed = true;
      for (let i = 0; i < disposeCleanups.length; i++) disposeCleanups[i]();
      disposeCleanups.length = 0;
    },
    addStandaloneMaterial(rec) {
      if (!canMutateScene || !rec) return null;
      const receipt = JSON.parse(viewer.mutateScene(JSON.stringify([{ op: 'add_material', material: rec }])));
      const matId = receipt?.material_ids?.[0] ?? null;
      if (matId !== null) {
        while (description.materials.length < matId) description.materials.push(null);
        description.materials[matId] = rec;
      }
      return matId;
    },
  };
}

let lastCamera = null;
let lastCameraCs = 0;
const lastCameraState = new Float64Array(26);
const lastCameraOut = new Float32Array(19);
const camViewF32 = new Float32Array(16);
const camProjF32 = new Float32Array(16);

function pushCameraViewProj(viewer, camera) {
  if (!viewer || typeof viewer.setCameraViewProj !== 'function') return;
  const v = camera.matrixWorldInverse?.elements;
  const p = camera.projectionMatrix?.elements;
  if (!v || !p || v.length < 16 || p.length < 16) return;
  camViewF32.set(v);
  camProjF32.set(p);
  if (camera.coordinateSystem === 2001) {
    // Convert WebGPU [0, 1] NDC projection back to OpenGL [-1, 1] NDC for GLSL projectionMatrix.
    camProjF32[2] = camProjF32[2] * 2 - camProjF32[3];
    camProjF32[6] = camProjF32[6] * 2 - camProjF32[7];
    camProjF32[10] = camProjF32[10] * 2 - camProjF32[11];
    camProjF32[14] = camProjF32[14] * 2 - camProjF32[15];
  }
  viewer.setCameraViewProj(camViewF32, camProjF32);
}

/** Fill an existing buffer with a Three camera, including its world-space eye.
 * Three's WebGL cameras use [-1, 1] depth. WebGPU cameras already use [0, 1].
 * When a viewer exposing setActiveLayerMask/setCameraViewProj is supplied, forwards them. */
export function cameraView(camera, target = new Float32Array(19), viewer = null) {
  let outTarget = target;
  let layerViewer = viewer;
  if (target && typeof target.setActiveLayerMask === 'function' && target.length !== 19) {
    layerViewer = target;
    outTarget = new Float32Array(19);
  }
  if (!camera?.isCamera || outTarget.length !== 19) throw Error('Expected a camera and 19 floats.');
  if (layerViewer && typeof layerViewer.setActiveLayerMask === 'function' &&
      camera.layers && typeof camera.layers.mask === 'number') {
    layerViewer.setActiveLayerMask(camera.layers.mask >>> 0);
  }
  target = outTarget;
  const a = camera.projectionMatrix.elements;
  const cs = camera.coordinateSystem;
  const canCache = camera.parent === null && camera.matrixAutoUpdate === true &&
    camera.matrixWorldAutoUpdate === true && typeof camera.quaternion?._x === 'number';
  if (canCache && camera === lastCamera && cs === lastCameraCs) {
    const p = camera.position, q = camera.quaternion, s = camera.scale, c = lastCameraState;
    if (p.x === c[0] && p.y === c[1] && p.z === c[2] &&
        q._x === c[3] && q._y === c[4] && q._z === c[5] && q._w === c[6] &&
        s.x === c[7] && s.y === c[8] && s.z === c[9] &&
        a[0] === c[10] && a[1] === c[11] && a[2] === c[12] && a[3] === c[13] &&
        a[4] === c[14] && a[5] === c[15] && a[6] === c[16] && a[7] === c[17] &&
        a[8] === c[18] && a[9] === c[19] && a[10] === c[20] && a[11] === c[21] &&
        a[12] === c[22] && a[13] === c[23] && a[14] === c[24] && a[15] === c[25]) {
      pushCameraViewProj(layerViewer, camera);
      const out = lastCameraOut;
      target[0] = out[0]; target[1] = out[1]; target[2] = out[2]; target[3] = out[3];
      target[4] = out[4]; target[5] = out[5]; target[6] = out[6]; target[7] = out[7];
      target[8] = out[8]; target[9] = out[9]; target[10] = out[10]; target[11] = out[11];
      target[12] = out[12]; target[13] = out[13]; target[14] = out[14]; target[15] = out[15];
      target[16] = out[16]; target[17] = out[17]; target[18] = out[18];
      return target;
    }
  } else if (!canCache && camera === lastCamera) {
    lastCamera = null;
  }
  camera.updateWorldMatrix(true, false);
  pushCameraViewProj(layerViewer, camera);
  const b = camera.matrixWorldInverse.elements;
  const w = camera.matrixWorld.elements;
  const a0 = a[0], a1 = a[1], a2 = a[2], a3 = a[3];
  const a4 = a[4], a5 = a[5], a6 = a[6], a7 = a[7];
  const a8 = a[8], a9 = a[9], a10 = a[10], a11 = a[11];
  const a12 = a[12], a13 = a[13], a14 = a[14], a15 = a[15];
  const b0 = b[0], b1 = b[1], b2 = b[2], b3 = b[3];
  const b4 = b[4], b5 = b[5], b6 = b[6], b7 = b[7];
  const b8 = b[8], b9 = b[9], b10 = b[10], b11 = b[11];
  const b12 = b[12], b13 = b[13], b14 = b[14], b15 = b[15];
  let c2 = a2 * b0 + a6 * b1 + a10 * b2 + a14 * b3;
  const c3 = a3 * b0 + a7 * b1 + a11 * b2 + a15 * b3;
  let c6 = a2 * b4 + a6 * b5 + a10 * b6 + a14 * b7;
  const c7 = a3 * b4 + a7 * b5 + a11 * b6 + a15 * b7;
  let c10 = a2 * b8 + a6 * b9 + a10 * b10 + a14 * b11;
  const c11 = a3 * b8 + a7 * b9 + a11 * b10 + a15 * b11;
  let c14 = a2 * b12 + a6 * b13 + a10 * b14 + a14 * b15;
  const c15 = a3 * b12 + a7 * b13 + a11 * b14 + a15 * b15;
  if (cs !== 2001) { // WebGPUCoordinateSystem
    c2 = (c2 + c3) * 0.5;
    c6 = (c6 + c7) * 0.5;
    c10 = (c10 + c11) * 0.5;
    c14 = (c14 + c15) * 0.5;
  }
  target[0] = a0 * b0 + a4 * b1 + a8 * b2 + a12 * b3;
  target[1] = a1 * b0 + a5 * b1 + a9 * b2 + a13 * b3;
  target[2] = c2;
  target[3] = c3;
  target[4] = a0 * b4 + a4 * b5 + a8 * b6 + a12 * b7;
  target[5] = a1 * b4 + a5 * b5 + a9 * b6 + a13 * b7;
  target[6] = c6;
  target[7] = c7;
  target[8] = a0 * b8 + a4 * b9 + a8 * b10 + a12 * b11;
  target[9] = a1 * b8 + a5 * b9 + a9 * b10 + a13 * b11;
  target[10] = c10;
  target[11] = c11;
  target[12] = a0 * b12 + a4 * b13 + a8 * b14 + a12 * b15;
  target[13] = a1 * b12 + a5 * b13 + a9 * b14 + a13 * b15;
  target[14] = c14;
  target[15] = c15;
  target[16] = w[12];
  target[17] = w[13];
  target[18] = w[14];
  if (canCache) {
    lastCamera = camera;
    lastCameraCs = cs;
    const p = camera.position, q = camera.quaternion, s = camera.scale, c = lastCameraState;
    c[0] = p.x; c[1] = p.y; c[2] = p.z;
    c[3] = q._x; c[4] = q._y; c[5] = q._z; c[6] = q._w;
    c[7] = s.x; c[8] = s.y; c[9] = s.z;
    c[10] = a0; c[11] = a1; c[12] = a2; c[13] = a3;
    c[14] = a4; c[15] = a5; c[16] = a6; c[17] = a7;
    c[18] = a8; c[19] = a9; c[20] = a10; c[21] = a11;
    c[22] = a12; c[23] = a13; c[24] = a14; c[25] = a15;
    const out = lastCameraOut;
    out[0] = target[0]; out[1] = target[1]; out[2] = target[2]; out[3] = target[3];
    out[4] = target[4]; out[5] = target[5]; out[6] = target[6]; out[7] = target[7];
    out[8] = target[8]; out[9] = target[9]; out[10] = target[10]; out[11] = target[11];
    out[12] = target[12]; out[13] = target[13]; out[14] = target[14]; out[15] = target[15];
    out[16] = target[16]; out[17] = target[17]; out[18] = target[18];
  }
  return target;
}

function rtFormatFromThree(rt) {
  const fmt = rt?.texture?.format; // RedFormat=1028, RGFormat=1030, RGBAFormat=1023
  const type = rt?.texture?.type;  // UnsignedByteType=1009, FloatType=1015, HalfFloatType=1016
  if (fmt === 1028) return (type === 1016 || type === 1015) ? 'r16_float' : 'r8_unorm';
  if (fmt === 1030) return type === 1015 ? 'rg32_float' : 'rg16_float';
  if (type === 1015) return 'rgba32_float';
  if (type === 1016) return 'rgba16_float';
  return 'rgba8_unorm';
}

function tonemapFromThree(tm) {
  if (tm === 0 || tm === 1) return 'none';
  if (tm === 2) return 'reinhard';
  if (tm === 4) return 'aces';
  if (tm === 6) return 'agx';
  if (tm === 7) return 'khronos_pbr_neutral';
  return 'aces';
}

function srgbToLinearCh(c) {
  const x = Math.max(0, Math.min(1, c));
  return x <= 0.04045 ? x / 12.92 : Math.pow((x + 0.055) / 1.055, 2.4);
}

function linearToSrgbCh(c) {
  const x = Math.max(0, Math.min(1, c));
  return x <= 0.0031308 ? x * 12.92 : 1.055 * Math.pow(x, 1 / 2.4) - 0.055;
}

function findFullscreenQuadMesh(scene, camera) {
  if (!scene || !camera?.isOrthographicCamera) return null;
  let found = null;
  let count = 0;
  if (scene.isMesh) {
    if (scene.visible === false || scene.isSkinnedMesh || scene.isInstancedMesh || scene.isBatchedMesh || scene.geometry?.isInstancedBufferGeometry) return null;
    found = scene;
    count = 1;
  } else {
    const traverse = typeof scene.traverseVisible === 'function'
      ? cb => scene.traverseVisible(cb)
      : cb => scene.traverse?.(cb);
    if (!traverse) return null;
    traverse(obj => {
      if (obj === scene || obj.isCamera) return;
      if (obj.isLight || obj.isSkinnedMesh || obj.isInstancedMesh || obj.isBatchedMesh ||
          obj.isLine || obj.isSprite || obj.isPoints || obj.geometry?.isInstancedBufferGeometry) {
        count = 999;
        return;
      }
      if (obj.isMesh) {
        count++;
        if (count === 1) found = obj;
      }
    });
  }
  if (count !== 1 || !found) return null;
  const mat = Array.isArray(found.material) ? null : found.material;
  if (!mat?.isShaderMaterial) return null;
  const attrs = found.geometry?.attributes;
  const pos = attrs?.position;
  if (!pos || pos.count < 3 || pos.count > 6) return null;
  for (const name of Object.keys(attrs)) {
    if (name !== 'position' && name !== 'normal' && name !== 'uv' && name !== 'color') return null;
  }
  const p = found.position;
  if (p && (Math.abs(p.x) > 1e-4 || Math.abs(p.y) > 1e-4 || Math.abs(p.z) > 1e-4)) return null;
  return found;
}

const PMREM_SHADER_NAMES = new Set(['EquirectangularToCubeUV', 'CubemapToCubeUV', 'SphericalGaussianBlur']);
function isPmremShaderMaterial(mat) {
  return Boolean(mat?.isShaderMaterial && PMREM_SHADER_NAMES.has(mat.name));
}

const PMREM_DIR_GLSL = /* glsl */ `
in vec2 v_uv;
uniform float u_komyo_pmrem_lod_size;
vec3 vOutputDirection;
vec3 komyo_pmrem_direction(vec2 vpUv, float sizeLod) {
  float col = clamp(floor(vpUv.x * 3.0), 0.0, 2.0);
  float row = clamp(floor(vpUv.y * 2.0), 0.0, 1.0);
  float face = row * 3.0 + col;
  vec2 localUv = vec2(vpUv.x * 3.0 - col, vpUv.y * 2.0 - row);
  float texelSize = 1.0 / max(sizeLod - 2.0, 1.0);
  vec2 uv = mix(vec2(-texelSize), vec2(1.0 + texelSize), localUv);
  uv = 2.0 * uv - 1.0;
  vec3 d = vec3(uv, 1.0);
  if (face == 0.0) { d = d.zyx; }
  else if (face == 1.0) { d = d.xzy; d.xz *= -1.0; }
  else if (face == 2.0) { d.x *= -1.0; }
  else if (face == 3.0) { d = d.zyx; d.xz *= -1.0; }
  else if (face == 4.0) { d = d.xzy; d.xy *= -1.0; }
  else { d.z *= -1.0; }
  return d;
}
`;

const PMREM_FULLSCREEN_VS = [
  '#version 300 es',
  'precision highp float;',
  'out vec2 v_uv;',
  'void main() {',
  '  vec2 p = vec2((gl_VertexID == 1) ? 3.0 : -1.0, (gl_VertexID == 2) ? 3.0 : -1.0);',
  '  v_uv = p * 0.5 + 0.5;',
  '  gl_Position = vec4(p, 0.0, 1.0);',
  '}',
].join('\n') + '\n';

const PMREM_CUBEMAP_6FACE_FS = (/* glsl */ `
#version 300 es
precision highp float;
precision highp int;
precision highp sampler2D;
#pragma komyo_frame
${PMREM_DIR_GLSL}
uniform float flipEnvMap;
uniform sampler2D u_cube_face0;
uniform sampler2D u_cube_face1;
uniform sampler2D u_cube_face2;
uniform sampler2D u_cube_face3;
uniform sampler2D u_cube_face4;
uniform sampler2D u_cube_face5;
out vec4 o_col;
void main() {
  vec3 vOutputDirection = komyo_pmrem_direction(v_uv, u_komyo_pmrem_lod_size);
  vec3 dir = vec3(flipEnvMap * vOutputDirection.x, vOutputDirection.yz);
  vec3 a = abs(dir);
  vec2 uv;
  if (a.x >= a.y && a.x >= a.z) {
    if (dir.x > 0.0) { uv = 0.5 * (vec2(-dir.z, -dir.y) / a.x + 1.0); o_col = texture(u_cube_face0, vec2(uv.x, 1.0 - uv.y)); }
    else { uv = 0.5 * (vec2(dir.z, -dir.y) / a.x + 1.0); o_col = texture(u_cube_face1, vec2(uv.x, 1.0 - uv.y)); }
  } else if (a.y >= a.x && a.y >= a.z) {
    if (dir.y > 0.0) { uv = 0.5 * (vec2(dir.x, dir.z) / a.y + 1.0); o_col = texture(u_cube_face2, vec2(uv.x, 1.0 - uv.y)); }
    else { uv = 0.5 * (vec2(dir.x, -dir.z) / a.y + 1.0); o_col = texture(u_cube_face3, vec2(uv.x, 1.0 - uv.y)); }
  } else {
    if (dir.z > 0.0) { uv = 0.5 * (vec2(dir.x, -dir.y) / a.z + 1.0); o_col = texture(u_cube_face4, vec2(uv.x, 1.0 - uv.y)); }
    else { uv = 0.5 * (vec2(-dir.x, -dir.y) / a.z + 1.0); o_col = texture(u_cube_face5, vec2(uv.x, 1.0 - uv.y)); }
  }
}
`).trimStart();

const PMREM_CUBEMAP_EQUIRECT_FS = (/* glsl */ `
#version 300 es
precision highp float;
precision highp int;
precision highp sampler2D;
#pragma komyo_frame
${PMREM_DIR_GLSL}
uniform float flipEnvMap;
uniform sampler2D u_cube_eq;
out vec4 o_col;
void main() {
  vec3 vOutputDirection = komyo_pmrem_direction(v_uv, u_komyo_pmrem_lod_size);
  vec3 dir = normalize(vec3(flipEnvMap * vOutputDirection.x, vOutputDirection.yz));
  float u = atan(dir.z, dir.x) * 0.15915494309189535 + 0.5;
  float v = 1.0 - (asin(clamp(dir.y, -1.0, 1.0)) * 0.3183098861837907 + 0.5);
  o_col = vec4(texture(u_cube_eq, vec2(u, v)).rgb, 1.0);
}
`).trimStart();

const SIG_STACK = [];
const SIG_FALLBACK_IDS = new WeakMap();
let sigNextFallbackId = 1;
function sigNumericId(obj) {
  if (!obj) return 0;
  if (typeof obj.id === 'number') return obj.id | 0;
  let id = SIG_FALLBACK_IDS.get(obj);
  if (id === undefined) {
    id = (sigNextFallbackId++) | 0;
    SIG_FALLBACK_IDS.set(obj, id);
  }
  return id;
}

function sceneStructureSignature(scene) {
  if (!scene) return '0:0:0';
  let h1 = 0x811c9dc5 | 0;
  let h2 = 0x9e3779b9 | 0;
  let count = 0;
  if (Array.isArray(scene.children)) {
    let sp = 0;
    SIG_STACK[sp++] = scene;
    while (sp > 0) {
      const obj = SIG_STACK[--sp];
      if (obj.isMesh || obj.isLine || obj.isSprite || obj.isPoints || obj.isLight) {
        const oid = sigNumericId(obj);
        const gid = sigNumericId(obj.geometry);
        const pcnt = obj.geometry?.attributes?.position?.count | 0;
        const cap = obj.isInstancedMesh ? ((obj.instanceMatrix?.count ?? obj.count ?? 0) | 0) : 0;
        h1 = Math.imul(h1 ^ oid, 0x01000193);
        h1 = Math.imul(h1 ^ gid, 0x01000193);
        h1 = Math.imul(h1 ^ pcnt, 0x01000193);
        h1 = Math.imul(h1 ^ cap, 0x01000193);
        h2 = Math.imul((h2 + oid + (gid << 7) + (pcnt << 3) + (cap << 13)) | 0, 0x85ebca6b);
        h2 ^= h2 >>> 13;
        count++;
      }
      const ch = obj.children;
      if (ch && ch.length > 0) {
        for (let i = ch.length - 1; i >= 0; i--) {
          SIG_STACK[sp++] = ch[i];
        }
      }
    }
    SIG_STACK.length = 0;
    return `${count}:${h1 >>> 0}:${h2 >>> 0}`;
  }
  const traverse = typeof scene.traverse === 'function'
    ? cb => scene.traverse(cb)
    : cb => scene.traverseVisible?.(cb);
  if (!traverse) return '0:0:0';
  traverse(obj => {
    if (obj.isMesh || obj.isLine || obj.isSprite || obj.isPoints || obj.isLight) {
      const oid = sigNumericId(obj);
      const gid = sigNumericId(obj.geometry);
      const pcnt = obj.geometry?.attributes?.position?.count | 0;
      const cap = obj.isInstancedMesh ? ((obj.instanceMatrix?.count ?? obj.count ?? 0) | 0) : 0;
      h1 = Math.imul(h1 ^ oid, 0x01000193);
      h1 = Math.imul(h1 ^ gid, 0x01000193);
      h1 = Math.imul(h1 ^ pcnt, 0x01000193);
      h1 = Math.imul(h1 ^ cap, 0x01000193);
      h2 = Math.imul((h2 + oid + (gid << 7) + (pcnt << 3) + (cap << 13)) | 0, 0x85ebca6b);
      h2 ^= h2 >>> 13;
      count++;
    }
  });
  return `${count}:${h1 >>> 0}:${h2 >>> 0}`;
}

function buildStandaloneMaterialRecord(source, rawSlot) {
  const color = source.color;
  const intensity = source.emissiveIntensity ?? 1;
  const cullMode = threeCullMode(source.side);
  const blendMode = threeBlendMode(source);
  const isBlended = blendMode !== 'opaque';
  const rec = {
    name: source.name || '',
    base_color: [color?.r ?? 1, color?.g ?? 1, color?.b ?? 1, source.opacity ?? 1],
    metallic: source.metalness ?? 0,
    roughness: source.roughness ?? 1,
    emissive: ['r', 'g', 'b'].map(k => (source.emissive?.[k] ?? 0) * intensity),
    base_map: null,
    normal_map: null,
    mr_map: null,
    emissive_map: null,
    normal_scale: source.normalScale?.x ?? 1,
    alpha_cutoff: source.alphaTest || 0,
    blend: isBlended,
    double_sided: source.side === 2,
    unlit: Boolean(source.isMeshBasicMaterial || source.isShaderMaterial),
    cull_mode: cullMode,
    blend_mode: blendMode,
    depth_test: typeof source.depthTest === 'boolean' ? source.depthTest : true,
    depth_func: threeDepthFunc(source.depthFunc),
    render_order: Number.isFinite(source.renderOrder) ? clampI32(source.renderOrder) : 0,
  };
  if (typeof source.depthWrite === 'boolean' && (isBlended || source.depthWrite === false)) {
    rec.depth_write = source.depthWrite;
  }
  if (source.colorWrite === false) rec.color_write = false;
  if (source.alphaToCoverage) rec.alpha_to_coverage = true;
  if (rawSlot !== null) rec.raw_shader = rawSlot;
  return rec;
}

/**
 * Drop-in Three.js `WebGLRenderer`-compatible facade backed by a live Komyo `Viewer`.
 * Supports multi-scene post-FX pipelines (`blit_post_pass` with `WebGLRenderTarget` ping-pong),
 * dynamic `scene.add`/`remove`, dynamic `scene.overrideMaterial`, `scene.background`,
 * `toneMapping` (`NoToneMapping`..`NeutralToneMapping`), `clear`/`clearColor`/`clearDepth`,
 * `setViewport`/`setScissor`/`setScissorTest`, `getContext`, `compile`/`compileAsync`,
 * `readRenderTargetPixels`, `dispose`, and `info.programs`.
 */
export class KomyoWebGLRenderer {
  constructor(viewerOrOpts, options = {}) {
    let viewer = viewerOrOpts;
    let opts = options;
    if (viewerOrOpts && typeof viewerOrOpts === 'object' && viewerOrOpts.viewer && typeof viewerOrOpts.upload !== 'function') {
      viewer = viewerOrOpts.viewer;
      opts = viewerOrOpts;
    }
    if (!viewer) throw Error('KomyoWebGLRenderer requires a live Komyo Viewer instance.');
    this.viewer = viewer;
    this.domElement = opts.canvas || (typeof viewer.canvas === 'function' ? viewer.canvas() : viewer.canvas) || null;
    this._pixelRatio = Number.isFinite(opts.pixelRatio) ? opts.pixelRatio : 1;
    this._width = opts.width || this.domElement?.width || 1280;
    this._height = opts.height || this.domElement?.height || 720;
    this._clearColor = [0, 0, 0, 1];
    this._clearColorExplicit = false;
    this._renderTarget = null;
    this._activeCubeFace = 0;
    this._activeMipmapLevel = 0;
    this._bridges = new WeakMap();
    this._mountedScene = null;
    this._mountedBridge = null;
    this._mountedSig = '';
    this._sameTickAutoScene = null;
    this._sameTickAutoScheduled = false;
    this._rtIds = new WeakMap();
    this._ownedTargets = new Map();
    this._postQuadCache = new WeakMap();
    this._pmremCache = new WeakMap();
    this._extraTexIds = new WeakMap();
    this._extraTexMeta = new WeakMap();
    this._extraTex3dIds = new WeakMap();
    this._propertiesMap = new WeakMap();
    this._nextAuxSlot = 1023;
    this._lastEnvJson = '';
    this._lastEnvTuple = null;
    this._pendingClear = null;
    this._dynEnvTex = null;
    this._dynEnvTexId = null;
    this._pmremBakedEnvTex = null;
    this._pmremBakedBase = false;
    this._screenViewport = null;
    this._rtViewport = null;
    this._screenScissor = null;
    this._rtScissor = null;
    this._screenScissorTest = false;
    this._rtScissorTest = false;
    this._viewBuf = new Float32Array(19);
    this._viewArr = new Array(19);
    this._seconds = 0;
    this.coordinateSystem = 2000;
    this.autoClear = true;
    this.autoClearColor = true;
    this.autoClearDepth = true;
    this.autoClearStencil = true;
    this.sortObjects = true;
    this.clippingPlanes = [];
    this.localClippingEnabled = false;
    this.outputColorSpace = 'srgb';
    this.toneMapping = 0;
    this.toneMappingExposure = 1;
    this.shadowMap = { enabled: false, autoUpdate: true, needsUpdate: false, type: 2 };
    this.debug = { checkShaderErrors: true, onShaderError: null };
    this.xr = {
      enabled: false,
      isPresenting: false,
      getCamera: () => null,
      setAnimationLoop: () => {},
      addEventListener: () => {},
      removeEventListener: () => {},
    };
    const noop = () => {};
    this.state = {
      reset: noop,
      buffers: {
        color: { setMask: noop, setLocked: noop, setClear: noop },
        depth: { setMask: noop, setTest: noop, setFunc: noop, setLocked: noop, setClear: noop },
        stencil: { setMask: noop, setTest: noop, setFunc: noop, setOp: noop, setLocked: noop, setClear: noop },
      },
    };
    this.extensions = {
      get: name => this.getContext()?.getExtension(name) ?? null,
      has: name => Boolean(this.getContext()?.getExtension(name)),
    };
    this.properties = {
      get: obj => {
        if (!obj || typeof obj !== 'object') return {};
        let props = this._propertiesMap.get(obj);
        if (!props) {
          props = {};
          this._propertiesMap.set(obj, props);
        }
        return props;
      },
      has: obj => Boolean(obj && typeof obj === 'object' && this._propertiesMap.has(obj)),
      remove: obj => {
        if (obj && typeof obj === 'object') this._propertiesMap.delete(obj);
      },
      update: (obj, key, val) => {
        const props = this.properties.get(obj);
        props[key] = val;
      },
      dispose: () => { this._propertiesMap = new WeakMap(); },
    };
    this.renderLists = {
      dispose: noop,
      get: () => ({
        opaque: [],
        transmissive: [],
        transparent: [],
        init: noop,
        finish: noop,
        sort: noop,
      }),
    };
    this.capabilities = {
      isWebGL2: true,
      precision: 'highp',
      logarithmicDepthBuffer: false,
      floatFragmentTextures: true,
      floatVertexTextures: true,
      maxTextures: 16,
      maxTextureSize: 8192,
      maxCubemapSize: 4096,
      maxVertexUniforms: 256,
      maxFragmentUniforms: 256,
      maxSamples: 4,
      maxAnisotropy: 16,
      getMaxAnisotropy: () => this.capabilities.maxAnisotropy,
    };
    this.info = {
      autoReset: true,
      render: { frame: 0, calls: 0, triangles: 0, points: 0, lines: 0 },
      memory: { geometries: 0, textures: 0 },
      programs: [],
      reset: () => {
        this.info.render.calls = 0;
        this.info.render.triangles = 0;
        this.info.render.points = 0;
        this.info.render.lines = 0;
      },
    };
  }

  getContext() {
    if (this._gl) return this._gl;
    if (this.domElement && typeof this.domElement.getContext === 'function') {
      this._gl = this.domElement.getContext('webgl2');
      if (this._gl && typeof this._gl.getParameter === 'function') {
        try {
          const maxTex = this._gl.getParameter(this._gl.MAX_TEXTURE_SIZE);
          if (Number.isFinite(maxTex) && maxTex > 0) this.capabilities.maxTextureSize = maxTex;
          const maxUnits = this._gl.getParameter(this._gl.MAX_TEXTURE_IMAGE_UNITS);
          if (Number.isFinite(maxUnits) && maxUnits > 0) this.capabilities.maxTextures = maxUnits;
          const maxCube = this._gl.getParameter(this._gl.MAX_CUBE_MAP_TEXTURE_SIZE);
          if (Number.isFinite(maxCube) && maxCube > 0) this.capabilities.maxCubemapSize = maxCube;
          const maxSamp = this._gl.getParameter(this._gl.MAX_SAMPLES);
          if (Number.isFinite(maxSamp) && maxSamp > 0) this.capabilities.maxSamples = maxSamp;
        } catch {
          // Keep defaults if context is mocked or lost.
        }
      }
    }
    return this._gl || null;
  }

  getPixelRatio() { return this._pixelRatio; }

  setPixelRatio(value) {
    if (Number.isFinite(value) && value > 0 && value !== this._pixelRatio) {
      this._pixelRatio = value;
      if (this._width > 0 && this._height > 0) {
        this.setSize(this._width, this._height, false);
      }
    }
  }

  getSize(target = { x: 0, y: 0 }) {
    target.x = this._width;
    target.y = this._height;
    return target;
  }

  getDrawingBufferSize(target = { x: 0, y: 0 }) {
    target.x = Math.max(1, Math.round(this._width * this._pixelRatio));
    target.y = Math.max(1, Math.round(this._height * this._pixelRatio));
    return target;
  }

  setDrawingBufferSize(width, height, pixelRatio) {
    if (Number.isFinite(pixelRatio) && pixelRatio > 0) this._pixelRatio = pixelRatio;
    this.setSize(width, height, false);
  }

  setSize(width, height, updateStyle = true) {
    this._flushPendingClear();
    this._width = Math.max(1, Math.round(width));
    this._height = Math.max(1, Math.round(height));
    this._screenViewport = null;
    this._screenScissor = null;
    const pw = Math.max(1, Math.round(this._width * this._pixelRatio));
    const ph = Math.max(1, Math.round(this._height * this._pixelRatio));
    if (this.domElement) {
      this.domElement.width = pw;
      this.domElement.height = ph;
      if (updateStyle && this.domElement.style) {
        this.domElement.style.width = `${this._width}px`;
        this.domElement.style.height = `${this._height}px`;
      }
    }
    if (typeof this.viewer.resize === 'function') this.viewer.resize(pw, ph);
  }

  setViewport(x, y, width, height) {
    const defW = this._renderTarget ? (this._renderTarget.width || this._width) : this._width;
    const defH = this._renderTarget ? (this._renderTarget.height || this._height) : this._height;
    const rect = (x && typeof x === 'object')
      ? [x.x ?? 0, x.y ?? 0, x.z ?? x.width ?? defW, x.w ?? x.height ?? defH]
      : [x || 0, y || 0, width || defW, height || defH];
    if (this._renderTarget) this._rtViewport = rect;
    else this._screenViewport = rect;
  }

  getViewport(target = { x: 0, y: 0, z: 0, w: 0 }) {
    const v = this._renderTarget
      ? (this._rtViewport || [0, 0, this._renderTarget.width || this._width, this._renderTarget.height || this._height])
      : (this._screenViewport || [0, 0, this._width, this._height]);
    target.x = v[0]; target.y = v[1]; target.z = v[2]; target.w = v[3];
    return target;
  }

  setScissor(x, y, width, height) {
    const defW = this._renderTarget ? (this._renderTarget.width || this._width) : this._width;
    const defH = this._renderTarget ? (this._renderTarget.height || this._height) : this._height;
    const rect = (x && typeof x === 'object')
      ? [x.x ?? 0, x.y ?? 0, x.z ?? x.width ?? defW, x.w ?? x.height ?? defH]
      : [x || 0, y || 0, width || defW, height || defH];
    if (this._renderTarget) this._rtScissor = rect;
    else this._screenScissor = rect;
  }

  getScissor(target = { x: 0, y: 0, z: 0, w: 0 }) {
    const s = this._renderTarget
      ? (this._rtScissor || [0, 0, this._renderTarget.width || this._width, this._renderTarget.height || this._height])
      : (this._screenScissor || [0, 0, this._width, this._height]);
    target.x = s[0]; target.y = s[1]; target.z = s[2]; target.w = s[3];
    return target;
  }

  setScissorTest(enabled) {
    if (this._renderTarget) this._rtScissorTest = Boolean(enabled);
    else this._screenScissorTest = Boolean(enabled);
  }

  getScissorTest() {
    return this._renderTarget ? this._rtScissorTest : this._screenScissorTest;
  }

  setClearColor(color, alpha = 1) {
    this._clearColorExplicit = true;
    const a = Number.isFinite(alpha) ? alpha : 1;
    if (typeof color === 'number') {
      this._clearColor = [
        srgbToLinearCh(((color >> 16) & 255) / 255),
        srgbToLinearCh(((color >> 8) & 255) / 255),
        srgbToLinearCh((color & 255) / 255),
        a,
      ];
    } else if (color && typeof color === 'object') {
      this._clearColor = [color.r ?? 0, color.g ?? 0, color.b ?? 0, a];
    }
  }

  getClearColor(target = { r: 0, g: 0, b: 0 }) {
    target.r = this._clearColor[0];
    target.g = this._clearColor[1];
    target.b = this._clearColor[2];
    return target;
  }

  getClearAlpha() {
    return this._clearColor[3];
  }

  setClearAlpha(alpha) {
    if (Number.isFinite(alpha)) this._clearColor[3] = alpha;
  }

  getRenderTarget() { return this._renderTarget; }

  getActiveCubeFace() { return this._activeCubeFace; }

  getActiveMipmapLevel() { return this._activeMipmapLevel; }

  _ensureTargetId(rt, activeCubeFace = this._activeCubeFace) {
    if (!rt) return null;
    if (rt.isWebGLCubeRenderTarget) {
      if (typeof this.viewer.renderGraph !== 'function') return null;
      const face = Math.max(0, Math.min(5, Number.isInteger(activeCubeFace) ? activeCubeFace : 0));
      let rec = this._ownedTargets.get(rt);
      if (rec && rec.isCube) {
        if (rt.width > 0 && rt.height > 0 && typeof this.viewer.resizeRenderTarget === 'function' &&
            (rt.__komyoW !== rt.width || rt.__komyoH !== rt.height)) {
          for (let f = 0; f < 6; f++) {
            if (rec.cubeIds[f] !== null) this.viewer.resizeRenderTarget(rec.cubeIds[f], rt.width, rt.height);
          }
          rt.__komyoW = rt.width;
          rt.__komyoH = rt.height;
        }
        if (rec.cubeIds[face] !== null) return rec.cubeIds[face];
      }
      const format = rtFormatFromThree(rt);
      const size = Math.max(1, Math.round(rt.width || rt.height || 128));
      const desc = {
        op: 'create_target',
        width: size,
        height: size,
        format,
        depth: rt.depthBuffer !== false,
        stencil: Boolean(rt.stencilBuffer),
        mipmaps: Boolean(rt.texture?.generateMipmaps && format !== 'rg32_float' && format !== 'rgba32_float'),
        samples: Math.max(1, Math.min(4, Math.round(rt.samples || 1))),
      };
      const receipt = JSON.parse(this.viewer.renderGraph(JSON.stringify(desc)));
      const id = receipt?.created_targets?.[0] ?? null;
      if (id === null) return null;
      if (!rec) {
        const cubeIds = [null, null, null, null, null, null];
        const onDispose = () => {
          const owned = this._ownedTargets.get(rt);
          if (!owned) return;
          this._ownedTargets.delete(rt);
          this._rtIds.delete(rt);
          if (this._renderTarget === rt) this._renderTarget = null;
          if (typeof this.viewer.renderGraph === 'function') {
            for (let f = 0; f < 6; f++) {
              if (owned.cubeIds[f] !== null) {
                try {
                  this.viewer.renderGraph(JSON.stringify({ op: 'destroy_target', id: owned.cubeIds[f] }));
                } catch {
                  // Viewer already freed or context lost.
                }
              }
            }
          }
        };
        if (typeof rt.addEventListener === 'function') rt.addEventListener('dispose', onDispose);
        rec = { isCube: true, cubeIds, onDispose };
        this._ownedTargets.set(rt, rec);
        rt.__komyoW = size;
        rt.__komyoH = size;
        if (rt.texture) {
          rt.texture.userData = rt.texture.userData || {};
          rt.texture.userData._komyoCubeFaceRtIds = cubeIds;
          rt.texture.userData._komyoCubeRt = rt;
        }
      }
      rec.cubeIds[face] = id;
      return id;
    }
    if (this._rtIds.has(rt)) {
      const id = this._rtIds.get(rt);
      if (rt.width > 0 && rt.height > 0 && typeof this.viewer.resizeRenderTarget === 'function') {
        if (rt.__komyoW !== rt.width || rt.__komyoH !== rt.height) {
          this.viewer.resizeRenderTarget(id, rt.width, rt.height);
          rt.__komyoW = rt.width;
          rt.__komyoH = rt.height;
        }
      }
      return id;
    }
    if (typeof this.viewer.renderGraph !== 'function') return null;
    const format = rtFormatFromThree(rt);
    const desc = {
      op: 'create_target',
      width: Math.max(1, Math.round(rt.width || this._width)),
      height: Math.max(1, Math.round(rt.height || this._height)),
      format,
      depth: rt.depthBuffer !== false,
      stencil: Boolean(rt.stencilBuffer),
      mipmaps: Boolean(rt.texture?.generateMipmaps && format !== 'rg32_float' && format !== 'rgba32_float'),
      samples: Math.max(1, Math.min(4, Math.round(rt.samples || 1))),
    };
    const receipt = JSON.parse(this.viewer.renderGraph(JSON.stringify(desc)));
    const id = receipt?.created_targets?.[0] ?? null;
    if (id !== null) {
      this._rtIds.set(rt, id);
      rt.__komyoW = desc.width;
      rt.__komyoH = desc.height;
      if (rt.texture) {
        rt.texture.userData = rt.texture.userData || {};
        rt.texture.userData.komyoBinding = { kind: 'render_target_color', index: id };
      }
      if (rt.depthTexture) {
        rt.depthTexture.userData = rt.depthTexture.userData || {};
        rt.depthTexture.userData.komyoBinding = { kind: 'render_target_depth', index: id };
      }
      const onDispose = () => {
        const rec = this._ownedTargets.get(rt);
        if (!rec) return;
        this._ownedTargets.delete(rt);
        this._rtIds.delete(rt);
        if (this._renderTarget === rt) this._renderTarget = null;
        if (typeof this.viewer.renderGraph === 'function') {
          try {
            this.viewer.renderGraph(JSON.stringify({ op: 'destroy_target', id: rec.id }));
          } catch {
            // Viewer already freed or context lost.
          }
        }
      };
      if (typeof rt.addEventListener === 'function') rt.addEventListener('dispose', onDispose);
      this._ownedTargets.set(rt, { id, onDispose });
    }
    return id;
  }

  setRenderTarget(renderTarget, activeCubeFace = 0, activeMipmapLevel = 0) {
    this._flushPendingClear();
    this._renderTarget = renderTarget || null;
    this._activeCubeFace = Number.isInteger(activeCubeFace) ? activeCubeFace : 0;
    this._activeMipmapLevel = Number.isInteger(activeMipmapLevel) ? activeMipmapLevel : 0;
    if (this._renderTarget) {
      const rt = this._renderTarget;
      const v = rt.viewport;
      const isFullVp = !v || (v.x === 0 && v.y === 0 && v.z === rt.width && v.w === rt.height);
      this._rtViewport = isFullVp ? null : [v.x, v.y, v.z, v.w];
      this._rtScissorTest = Boolean(rt.scissorTest);
      const s = rt.scissor;
      this._rtScissor = (this._rtScissorTest && s) ? [s.x, s.y, s.z, s.w] : null;
      this._ensureTargetId(rt, this._activeCubeFace);
    } else {
      this._rtViewport = null;
      this._rtScissor = null;
      this._rtScissorTest = false;
    }
  }

  _activeViewport() {
    return this._renderTarget ? this._rtViewport : this._screenViewport;
  }

  _activeScissor() {
    const enabled = this._renderTarget ? this._rtScissorTest : this._screenScissorTest;
    if (!enabled) return null;
    return this._renderTarget ? this._rtScissor : this._screenScissor;
  }

  _scaledRect(rect) {
    if (!rect) return null;
    const pr = this._renderTarget ? 1 : this._pixelRatio;
    return [
      Math.max(0, Math.round(rect[0] * pr)),
      Math.max(0, Math.round(rect[1] * pr)),
      Math.max(1, Math.round(rect[2] * pr)),
      Math.max(1, Math.round(rect[3] * pr)),
    ];
  }

  _encodeClearColor(rgbLinear, alpha, outputSrgb) {
    if (!outputSrgb) return [rgbLinear[0], rgbLinear[1], rgbLinear[2], alpha];
    return [
      linearToSrgbCh(rgbLinear[0]),
      linearToSrgbCh(rgbLinear[1]),
      linearToSrgbCh(rgbLinear[2]),
      alpha,
    ];
  }

  _rectEq(a, b) {
    if (a === b) return true;
    if (!a || !b) return false;
    return a[0] === b[0] && a[1] === b[1] && a[2] === b[2] && a[3] === b[3];
  }

  _flushPendingClear() {
    const pc = this._pendingClear;
    if (!pc) return;
    this._pendingClear = null;
    if (typeof this.viewer.renderGraph !== 'function') return;
    const pass = {
      op: 'render_pass',
      target: pc.rtId,
      clear_color: pc.color,
      clear_depth: pc.depth,
      clear_stencil: pc.stencil,
      layer_mask: 0,
      output_srgb: pc.outputSrgb,
    };
    if (pc.viewport) pass.viewport = pc.viewport;
    if (pc.scissor) pass.scissor = pc.scissor;
    this.viewer.renderGraph(JSON.stringify(pass));
  }

  clear(color = true, depth = true, stencil = true) {
    if (typeof this.viewer.renderGraph !== 'function') return;
    const rtId = this._renderTarget ? this._ensureTargetId(this._renderTarget) : null;
    const outputSrgb = rtId === null && this.outputColorSpace === 'srgb';
    const nextColor = color ? this._encodeClearColor(this._clearColor, this._clearColor[3], outputSrgb) : null;
    const nextDepth = depth ? 1.0 : null;
    const nextStencil = stencil ? 0 : null;
    const vp = this._scaledRect(this._activeViewport());
    const scRaw = this._activeScissor();
    const sc = scRaw ? this._scaledRect(scRaw) : null;
    if (rtId !== null) {
      const pc = this._pendingClear;
      if (pc && pc.rtId === rtId && this._rectEq(pc.viewport, vp) && this._rectEq(pc.scissor, sc)) {
        if (nextColor !== null) pc.color = nextColor;
        if (nextDepth !== null) pc.depth = nextDepth;
        if (nextStencil !== null) pc.stencil = nextStencil;
        return;
      }
      if (pc) this._flushPendingClear();
      this._pendingClear = { rtId, color: nextColor, depth: nextDepth, stencil: nextStencil, viewport: vp, scissor: sc, outputSrgb };
      return;
    }
    this._flushPendingClear();
    const pass = {
      op: 'render_pass',
      target: rtId,
      clear_color: nextColor,
      clear_depth: nextDepth,
      clear_stencil: nextStencil,
      layer_mask: 0,
      output_srgb: outputSrgb,
    };
    if (vp) pass.viewport = vp;
    if (sc) pass.scissor = sc;
    this.viewer.renderGraph(JSON.stringify(pass));
  }

  clearColor() { this.clear(true, false, false); }
  clearDepth() { this.clear(false, true, false); }
  clearStencil() { this.clear(false, false, true); }

  _allocAuxShaderSlot() {
    const slot = this._nextAuxSlot;
    if (this._nextAuxSlot > 512) this._nextAuxSlot--;
    return slot;
  }

  _uploadExtraTexture(tex) {
    if (!tex) return null;
    if (tex.userData?.komyoBinding) return tex.userData.komyoBinding;
    if (tex.isData3DTexture) {
      if (this._extraTex3dIds.has(tex)) return { kind: 'scene3_d', index: this._extraTex3dIds.get(tex) };
      if (typeof this.viewer.uploadTexture3D !== 'function') return null;
      const packed = packTexture3D(tex);
      const id = packed.sampler
        ? this.viewer.uploadTexture3D(packed.width, packed.height, packed.depth, packed.format, packed.data, JSON.stringify(packed.sampler))
        : this.viewer.uploadTexture3D(packed.width, packed.height, packed.depth, packed.format, packed.data);
      this._extraTex3dIds.set(tex, id);
      return { kind: 'scene3_d', index: id };
    }
    if (tex.isTexture && !tex.isCubeTexture) {
      if (this._extraTexIds.has(tex)) {
        const id = this._extraTexIds.get(tex);
        this._syncExtraTextureIfDirty(tex, id);
        return { kind: 'scene2_d', index: id };
      }
      if (tex.isDataTexture && typeof this.viewer.addDataTexture === 'function') {
        const typed = packTypedDataTexture(tex);
        if (typed) {
          try {
            const id = this.viewer.addDataTexture(typed.width, typed.height, typed.format, typed.bytes, typed.samplerJson);
            this._extraTexIds.set(tex, id);
            this._extraTexMeta.set(tex, { lastVersion: tex.version ?? 0, isData: true });
            return { kind: 'scene2_d', index: id };
          } catch {
            // Fall through to RGBA8 upload.
          }
        }
      }
      if (typeof this.viewer.addTexture !== 'function' && typeof this.viewer.uploadKtx2 !== 'function' &&
          typeof this.viewer.uploadPretranscodedKtx2 !== 'function') return null;
      try {
        const px = pixels(tex);
        if (px.ktx2) {
          let id = null;
          if (isKtxpBytes(px.ktx2) && typeof this.viewer.uploadPretranscodedKtx2 === 'function') {
            const sj = buildSamplerJson(tex, isLinearRawTexture(tex));
            id = sj ? this.viewer.uploadPretranscodedKtx2(px.ktx2, sj) : this.viewer.uploadPretranscodedKtx2(px.ktx2);
          } else if (typeof this.viewer.uploadKtx2 === 'function') {
            id = this.viewer.uploadKtx2(px.ktx2);
          }
          if (id === null || id === undefined) return null;
          this._extraTexIds.set(tex, id);
          return { kind: 'scene2_d', index: id };
        }
        const isLinRaw = isLinearRawTexture(tex) && !px.isHdrRgbm;
        const samplerJson = buildSamplerJson(tex, isLinRaw);
        if (typeof this.viewer.addTexture !== 'function') return null;
        const id = samplerJson
          ? this.viewer.addTexture(px.width, px.height, px.rgba, samplerJson)
          : this.viewer.addTexture(px.width, px.height, px.rgba);
        this._extraTexIds.set(tex, id);
        this._extraTexMeta.set(tex, { lastVersion: tex.version ?? 0, isData: isLiveDataTexture(tex), linearRaw: false });
        return { kind: 'scene2_d', index: id };
      } catch {
        return null;
      }
    }
    return null;
  }

  _syncExtraTextureIfDirty(tex, id) {
    const meta = this._extraTexMeta.get(tex);
    if (!meta || !tex.image) return;
    const ver = tex.version ?? 0;
    const isVid = !meta.isData && Boolean(tex.isVideoTexture || tex.image.tagName === 'VIDEO');
    if (isVid) {
      if ((tex.image.readyState ?? 0) < 2) return;
    } else if (ver === meta.lastVersion) {
      return;
    }
    meta.lastVersion = ver;
    if (meta.isData) {
      const typed = typeof this.viewer.updateDataTexture === 'function' ? packTypedDataTexture(tex) : null;
      if (typed) {
        this.viewer.updateDataTexture(id, typed.width, typed.height, typed.format, typed.bytes);
      } else if (typeof this.viewer.updateTexture === 'function') {
        const px = readImagePixels(tex.image, Boolean(tex.flipY));
        this.viewer.updateTexture(id, px.width, px.height, px.rgba);
      }
    } else if (typeof this.viewer.updateTextureFromSource === 'function') {
      this.viewer.updateTextureFromSource(id, tex.image);
    } else if (typeof this.viewer.updateTexture === 'function') {
      const px = readImagePixels(tex.image, Boolean(tex.flipY));
      this.viewer.updateTexture(id, px.width, px.height, px.rgba);
    }
  }

  _extractAuxTextures(uniformsObj) {
    const out = {};
    if (!uniformsObj || typeof uniformsObj !== 'object') return out;
    let count = 0;
    for (const name of Object.keys(uniformsObj)) {
      if (!name || name.length > 64 || !IDENT_RE.test(name) || count >= 16) continue;
      const val = uniformsObj[name]?.value;
      if (!val || typeof val !== 'object') continue;
      const binding = this._uploadExtraTexture(val);
      if (binding) {
        out[name] = typeof binding === 'string' ? { kind: binding } : binding;
        count++;
      }
    }
    return out;
  }

  _ensureBridge(scene, camera) {
    let bridge = this._bridges.get(scene);
    if (bridge && this._mountedScene === scene && scene.matrixWorldAutoUpdate === false && this._sameTickAutoScene === scene) {
      return bridge;
    }
    const sig = sceneStructureSignature(scene);
    if (bridge && this._mountedScene === scene) {
      if (this._mountedSig === sig) return bridge;
      const savedOvRec = scene.overrideMaterial;
      if (savedOvRec !== undefined && savedOvRec !== null) scene.overrideMaterial = null;
      let reconciled = false;
      try {
        reconciled = typeof bridge.reconcileScene === 'function' && bridge.reconcileScene();
      } finally {
        if (savedOvRec !== undefined && savedOvRec !== null) scene.overrideMaterial = savedOvRec;
      }
      if (reconciled) {
        this._mountedSig = sceneStructureSignature(scene);
        return bridge;
      }
    }
    // Import the scene's true materials without baking any active `scene.overrideMaterial`,
    // so dynamic override passes can toggle cleanly on any frame without re-importing.
    const savedOverride = scene.overrideMaterial;
    if (savedOverride !== undefined && savedOverride !== null) scene.overrideMaterial = null;
    const prevMountedBridge = this._mountedBridge;
    if (prevMountedBridge && typeof prevMountedBridge.dispose === 'function') {
      prevMountedBridge.dispose();
    }
    try {
      bridge = importThree(this.viewer, scene, {
        camera,
        includeHidden: true,
        respectShadowFlags: true,
        shadowsEnabled: Boolean(this.shadowMap?.enabled),
      });
    } finally {
      if (savedOverride !== undefined && savedOverride !== null) scene.overrideMaterial = savedOverride;
    }
    bridge._overrideMatCache = new WeakMap();
    this._bridges.set(scene, bridge);
    this._mountedScene = scene;
    this._mountedBridge = bridge;
    this._mountedSig = sig;
    this._lastEnvJson = '';
    this._lastEnvTuple = null;
    this._dynEnvTex = null;
    this._dynEnvTexId = null;
    this._pmremBakedEnvTex = null;
    this._pmremBakedBase = Boolean(bridge?.baseEnv?.pmrem_bake);
    // Clear cached extra texture IDs since viewer.upload() replaced scene textures.
    this._extraTexIds = new WeakMap();
    this._extraTexMeta = new WeakMap();
    this._extraTex3dIds = new WeakMap();
    this.info.programs = [{ name: 'komyo_scene_pipeline', bridgeWarnings: bridge.warnings }];
    return bridge;
  }

  _uploadEnvEquirectSnapshot(snap) {
    if (!snap) return null;
    const samplerJson = JSON.stringify({ wrap_u: 'repeat', wrap_v: 'clamp_to_edge', filter: 'linear' });
    if ((snap.kind === 'rgba16f' || snap.kind === 'rgba32f') && snap.bytes &&
        typeof this.viewer.addDataTexture === 'function') {
      try {
        return this.viewer.addDataTexture(snap.width, snap.height, snap.kind, snap.bytes, samplerJson);
      } catch {
        // Fall back to RGBA8 upload.
      }
    }
    if (snap.rgba && typeof this.viewer.addTexture === 'function') {
      try {
        return this.viewer.addTexture(snap.width, snap.height, snap.rgba, samplerJson);
      } catch {
        return null;
      }
    }
    return null;
  }

  _resolveDynamicEnvTexId(envTex) {
    if (!envTex) return null;
    if (this._dynEnvTex === envTex && Number.isInteger(this._dynEnvTexId)) {
      return this._dynEnvTexId;
    }
    let snap = envTex.userData?._komyoPmremEquirectSnapshot || null;
    if (!snap && envTex.userData?._komyoPmremSource?.kind === 'cubeuv_rt') {
      const src = envTex.userData._komyoPmremSource;
      const cubeSize = Math.max(16, Math.round(src.cubeSize || ((src.rt?.height || 256) / 4)));
      const stripW = 3 * cubeSize;
      const stripH = 2 * cubeSize;
      const buf = new Float32Array(stripW * stripH * 4);
      this.readRenderTargetPixels(src.rt, 0, 0, stripW, stripH, buf);
      snap = cubeUvStripToEquirect(buf, stripW, stripH, cubeSize, 256, 128);
      envTex.userData._komyoPmremEquirectSnapshot = snap;
    }
    if (!snap && envTex.userData?._komyoCubeRt) {
      const cubeRt = envTex.userData._komyoCubeRt;
      const sz = Math.max(16, Math.round(cubeRt.width || 64));
      const faces = [];
      for (let f = 0; f < 6; f++) {
        const data = new Uint8Array(sz * sz * 4);
        this.readRenderTargetPixels(cubeRt, 0, 0, sz, sz, data, f);
        faces.push({ width: sz, height: sz, data });
      }
      const eq = cubeTextureToEquirect({ isCubeTexture: true, images: faces }, 256, 128);
      snap = { kind: 'rgba8', width: eq.width, height: eq.height, rgba: eq.rgba, isHdrRgbm: eq.isHdrRgbm };
    }
    if (!snap) {
      const srcTex = envTex.userData?._komyoPmremSource?.kind === 'equirect'
        ? envTex.userData._komyoPmremSource.texture
        : envTex;
      snap = snapshotPmremEquirect(srcTex);
    }
    const id = this._uploadEnvEquirectSnapshot(snap);
    if (Number.isInteger(id)) {
      this._dynEnvTex = envTex;
      this._dynEnvTexId = id;
      return id;
    }
    return null;
  }

  _syncEnvironment(scene, bridge) {
    if (typeof this.viewer.setEnvironment !== 'function') return;
    const useRenderPass = typeof this.viewer.renderGraph === 'function';
    const envTex = (scene?.environment && (scene.environment.isTexture || scene.environment.isCubeTexture)) ? scene.environment : null;
    const envInt = envTex ? clamp(scene.environmentIntensity ?? 1, 0, 10) : -1;
    const envRot = envTex && Number.isFinite(scene.environmentRotation?.y) ? scene.environmentRotation.y : 0;
    const bgCol = (!useRenderPass && scene?.background?.isColor) ? scene.background : null;
    const bgR = bgCol ? Math.max(0, bgCol.r ?? 0) : -1;
    const bgG = bgCol ? Math.max(0, bgCol.g ?? 0) : -1;
    const bgB = bgCol ? Math.max(0, bgCol.b ?? 0) : -1;
    const envVer = bridge?.envVersion ?? 0;
    const tm = this.toneMapping;
    const exp = Number.isFinite(this.toneMappingExposure) && this.toneMappingExposure > 0 ? this.toneMappingExposure : -1;
    const shEn = this.shadowMap ? (this.shadowMap.enabled !== false) : true;
    const shAuto = this.shadowMap ? (this.shadowMap.autoUpdate !== false) : true;
    const shNeed = Boolean(this.shadowMap?.enabled && this.shadowMap?.needsUpdate);
    const t = this._lastEnvTuple;
    if (t && !shNeed &&
        t[0] === bridge && t[1] === envVer && t[2] === envTex && t[3] === envInt && t[4] === envRot &&
        t[5] === bgR && t[6] === bgG && t[7] === bgB && t[8] === tm && t[9] === exp &&
        t[10] === shEn && t[11] === shAuto &&
        (!envTex || this._pmremBakedEnvTex === envTex) &&
        (!bridge?.baseEnv?.pmrem_bake || this._pmremBakedBase)) {
      return;
    }
    const env = { ...(bridge?.baseEnv || {}) };
    const baseHadPmrem = Boolean(env.pmrem_bake);
    delete env.pmrem_bake;
    let needPmremBake = false;
    if (envTex) {
      const snap = envTex.userData?._komyoPmremEquirectSnapshot || null;
      const wantLinearUpgrade = Boolean(snap && (snap.kind === 'rgba16f' || snap.kind === 'rgba32f'));
      if (env.hdr_env_texture === undefined || wantLinearUpgrade || this._dynEnvTex !== envTex) {
        const dynId = this._resolveDynamicEnvTexId(envTex);
        if (dynId !== null) {
          env.hdr_env_texture = dynId;
          env.hdr_env_intensity = envInt;
          env.hdr_env_rotation = envRot;
          if (this._pmremBakedEnvTex !== envTex) {
            needPmremBake = true;
            this._pmremBakedEnvTex = envTex;
          }
        }
      } else {
        env.hdr_env_intensity = envInt;
        env.hdr_env_rotation = envRot;
        if (baseHadPmrem && !this._pmremBakedBase) {
          needPmremBake = true;
          this._pmremBakedBase = true;
        }
      }
    } else if (baseHadPmrem && !this._pmremBakedBase) {
      needPmremBake = true;
      this._pmremBakedBase = true;
    }
    if (!useRenderPass) {
      if (bgCol) {
        env.sky_mode = 'solid';
        env.sky_color = [bgR, bgG, bgB];
      } else if (this._clearColorExplicit && !env.sky_mode && !env.hdr_env_texture) {
        env.sky_mode = 'solid';
        env.sky_color = [this._clearColor[0], this._clearColor[1], this._clearColor[2]];
      }
    }
    env.tonemap = tonemapFromThree(tm);
    if (exp > 0) env.exposure = exp;
    if (this.shadowMap) {
      if (!shEn) {
        env.shadow_auto_update = false;
        env.shadow_needs_update = false;
      } else {
        env.shadow_auto_update = shAuto;
        if (shNeed) env.shadow_needs_update = true;
      }
    }
    const activeLayerMask = bridge?.getActiveLayerMask?.();
    if (Number.isInteger(activeLayerMask)) {
      env.active_layer_mask = activeLayerMask;
    }
    this._lastEnvTuple = [bridge, envVer, envTex, envInt, envRot, bgR, bgG, bgB, tm, exp, shEn, shAuto];
    const compareJson = JSON.stringify(env);
    if (needPmremBake || compareJson !== this._lastEnvJson || shNeed) {
      this._lastEnvJson = compareJson;
      if (needPmremBake) env.pmrem_bake = true;
      this.viewer.setEnvironment(needPmremBake ? JSON.stringify(env) : compareJson);
    }
  }

  _ensureOverrideMaterial(bridge, ovMat) {
    if (!ovMat || typeof this.viewer.mutateScene !== 'function') return null;
    const cache = bridge._overrideMatCache || (bridge._overrideMatCache = new WeakMap());
    let entry = cache.get(ovMat);
    if (!entry) {
      let rawSlot = null;
      let glslKinds = null;
      let uniformsSrc = ovMat.uniforms || null;
      const builtinKind = ovMat.isMeshToonMaterial ? 'toon' : (ovMat.isMeshLambertMaterial ? 'lambert' : null);
      if (typeof this.viewer.setRawShader === 'function' && (ovMat.isShaderMaterial || builtinKind || Object.hasOwn(ovMat, 'onBeforeCompile'))) {
        rawSlot = this._allocAuxShaderSlot();
        let translated;
        if (ovMat.isShaderMaterial && !Object.hasOwn(ovMat, 'onBeforeCompile')) {
          translated = translateThreeShaderToKomyo(ovMat.vertexShader, ovMat.fragmentShader, {
            defines: ovMat.defines,
            toneMapped: ovMat.toneMapped !== false,
            supportsSkinning: Boolean(bridge.hasGpuSkins),
          });
        } else {
          const cap = captureOnBeforeCompile(ovMat, { supportsSkinning: Boolean(bridge.hasGpuSkins) }, builtinKind);
          if (cap?.fullGlsl) {
            translated = cap.fullGlsl;
            uniformsSrc = cap.uniforms;
          }
        }
        if (translated) {
          glslKinds = parseGlslUniformKinds(translated.glsl_vs, translated.glsl_fs);
          const uniforms = extractShaderUniforms(uniformsSrc, glslKinds, () => {});
          if (glslKinds.has('u_komyo_lights') && typeof bridge.getLightsPack === 'function') {
            uniforms.u_komyo_lights = { type: 'vec4_array', value: bridge.getLightsPack().map(v => [v[0], v[1], v[2], v[3]]) };
          }
          if (glslKinds.has('u_komyo_shadow_cfg') && typeof bridge.getShadowConfig === 'function') {
            uniforms.u_komyo_shadow_cfg = { type: 'vec4', value: bridge.getShadowConfig() };
          }
          const textures = this._extractAuxTextures(uniformsSrc);
          this.viewer.setRawShader(rawSlot, JSON.stringify({
            name: ovMat.name || `override_${rawSlot}`,
            glsl_vs: translated.glsl_vs,
            glsl_fs: translated.glsl_fs,
            uniforms,
            textures,
            custom_attrs: translated.customAttrs,
            supports_skinning: Boolean(bridge.hasGpuSkins || translated.supportsSkinning),
            supports_morph: Boolean(translated.supportsMorph),
          }));
        } else {
          rawSlot = null;
        }
      }
      const rec = buildStandaloneMaterialRecord(ovMat, rawSlot);
      let matId = null;
      if (typeof bridge.addStandaloneMaterial === 'function') {
        matId = bridge.addStandaloneMaterial(rec);
      } else {
        const receipt = JSON.parse(this.viewer.mutateScene(JSON.stringify([{ op: 'add_material', material: rec }])));
        matId = receipt?.material_ids?.[0] ?? null;
      }
      if (matId === null) return null;
      entry = { matId, rawSlot, glslKinds, uniformsSrc, lastUniformsJson: '' };
      cache.set(ovMat, entry);
    }
    if (entry.rawSlot !== null && typeof this.viewer.setRawShaderUniforms === 'function') {
      const next = extractShaderUniforms(entry.uniformsSrc || ovMat.uniforms, entry.glslKinds, () => {});
      if (entry.glslKinds?.has('u_komyo_lights') && typeof bridge.getLightsPack === 'function') {
        next.u_komyo_lights = { type: 'vec4_array', value: bridge.getLightsPack().map(v => [v[0], v[1], v[2], v[3]]) };
      }
      if (entry.glslKinds?.has('u_komyo_shadow_cfg') && typeof bridge.getShadowConfig === 'function') {
        next.u_komyo_shadow_cfg = { type: 'vec4', value: bridge.getShadowConfig() };
      }
      const json = JSON.stringify(next);
      if (json !== entry.lastUniformsJson) {
        entry.lastUniformsJson = json;
        this.viewer.setRawShaderUniforms(entry.rawSlot, json);
      }
    }
    return entry.matId;
  }

  _ensurePostQuadEntry(mat) {
    const noopWarn = () => {};
    let entry = this._postQuadCache.get(mat);
    const mVer = mat.version ?? 0;
    const toneMapped = mat.toneMapped !== false;
    const defsMatch = entry && definesMatch(mat.defines, entry.lastDefinesSnap);
    if (!entry || !defsMatch || entry.lastMatVersion !== mVer || entry.toneMapped !== toneMapped) {
      const slot = entry ? entry.slot : this._allocAuxShaderSlot();
      const translated = translateThreeShaderToKomyo(mat.vertexShader, mat.fragmentShader, {
        defines: mat.defines,
        forceFullscreenQuad: true,
        toneMapped,
      });
      const glslKinds = parseGlslUniformKinds(translated.glsl_vs, translated.glsl_fs);
      const uniforms = extractShaderUniforms(mat.uniforms, glslKinds, noopWarn);
      const textures = this._extractAuxTextures(mat.uniforms);
      this.viewer.setRawShader(slot, JSON.stringify({
        name: mat.name || `post_quad_${slot}`,
        glsl_vs: translated.glsl_vs,
        glsl_fs: translated.glsl_fs,
        uniforms,
        textures,
        custom_attrs: [],
        supports_skinning: false,
        supports_morph: false,
      }));
      entry = {
        slot,
        glslKinds,
        toneMapped,
        lastDefinesSnap: snapshotDefines(mat.defines, []),
        lastMatVersion: mVer,
        uTrack: buildTrackedUniforms(mat.uniforms, glslKinds),
        defaultTexturesJson: JSON.stringify(textures),
      };
      this._postQuadCache.set(mat, entry);
    } else if (typeof this.viewer.setRawShaderUniforms === 'function') {
      const delta = diffTrackedUniforms(entry.uTrack, mat.uniforms, entry.glslKinds, noopWarn);
      if (delta) {
        this.viewer.setRawShaderUniforms(entry.slot, JSON.stringify(delta));
      }
    }
    return entry;
  }

  _renderFullscreenPostPass(quadMesh, rtId) {
    if (typeof this.viewer.setRawShader !== 'function' || typeof this.viewer.renderGraph !== 'function') {
      return false;
    }
    const mat = quadMesh.material;
    const outputSrgb = rtId === null && this.outputColorSpace === 'srgb';
    if (outputSrgb) {
      const curBridge = this._mountedScene ? this._bridges.get(this._mountedScene) : null;
      this._syncEnvironment(this._mountedScene, curBridge);
    }
    const entry = this._ensurePostQuadEntry(mat);
    const textures = this._extractAuxTextures(mat.uniforms);
    const vp = this._scaledRect(this._activeViewport());
    const scRaw = this._activeScissor();
    const sc = scRaw ? this._scaledRect(scRaw) : null;
    let clearCol = (this.autoClear && this.autoClearColor)
      ? this._encodeClearColor(this._clearColor, this._clearColor[3], outputSrgb)
      : null;
    if (this._pendingClear) {
      const pc = this._pendingClear;
      if (pc.rtId === rtId && pc.depth === null && pc.stencil === null &&
          this._rectEq(pc.viewport, vp) && this._rectEq(pc.scissor, sc)) {
        if (clearCol === null) clearCol = pc.color;
        this._pendingClear = null;
      } else {
        this._flushPendingClear();
      }
    }
    const pass = {
      op: 'blit_post_pass',
      target: rtId,
      shader_slot: entry.slot,
      textures,
      blend_mode: threeBlendMode(mat),
      clear_color: clearCol,
      output_srgb: outputSrgb,
    };
    if (mat.colorWrite === false) pass.color_write = false;
    if (vp) pass.viewport = vp;
    if (sc) pass.scissor = sc;
    this.viewer.renderGraph(JSON.stringify(pass));
    return true;
  }

  _ensurePmremEntry(mat, cubeMode = '') {
    const noopWarn = () => {};
    let byMode = this._pmremCache.get(mat);
    if (!byMode) {
      byMode = new Map();
      this._pmremCache.set(mat, byMode);
    }
    const defJson = JSON.stringify(mat.defines || null);
    const key = `${cubeMode}|${defJson}`;
    let entry = byMode.get(key);
    if (!entry) {
      const slot = this._allocAuxShaderSlot();
      let glslVs = PMREM_FULLSCREEN_VS;
      let glslFs;
      if (mat.name === 'CubemapToCubeUV') {
        glslFs = cubeMode === '6face' ? PMREM_CUBEMAP_6FACE_FS : PMREM_CUBEMAP_EQUIRECT_FS;
      } else {
        const fsBody = (mat.fragmentShader || '')
          .replace(/^[ \t]*varying\s+vec3\s+vOutputDirection\s*;/gm, PMREM_DIR_GLSL)
          .replace(/\bvoid\s+main\s*\(\s*(?:void)?\s*\)\s*\{/, m => `${m}\n  vOutputDirection = komyo_pmrem_direction(v_uv, u_komyo_pmrem_lod_size);\n`);
        const translated = translateThreeShaderToKomyo(
          'void main(){ gl_Position = vec4(position.xy, 0.0, 1.0); }',
          fsBody,
          {
            defines: mat.defines,
            forceFullscreenQuad: true,
            toneMapped: false,
            isPmremBlur: mat.name === 'SphericalGaussianBlur',
          },
        );
        glslVs = PMREM_FULLSCREEN_VS;
        glslFs = translated.glsl_fs;
      }
      const glslKinds = parseGlslUniformKinds(glslVs, glslFs);
      const uniforms = extractShaderUniforms(mat.uniforms, glslKinds, noopWarn);
      uniforms.u_komyo_pmrem_lod_size = { type: 'float', value: 256 };
      this.viewer.setRawShader(slot, JSON.stringify({
        name: `${mat.name}_${slot}`,
        glsl_vs: glslVs,
        glsl_fs: glslFs,
        uniforms,
        textures: {},
        custom_attrs: [],
        supports_skinning: false,
        supports_morph: false,
      }));
      entry = { slot, glslKinds, lastUniformsJson: JSON.stringify(uniforms) };
      byMode.set(key, entry);
    }
    return entry;
  }

  _renderPmremPass(mesh, rtId) {
    if (typeof this.viewer.setRawShader !== 'function' || typeof this.viewer.renderGraph !== 'function') {
      return false;
    }
    const mat = mesh.material;
    const vp = this._scaledRect(this._activeViewport());
    const rtW = this._renderTarget?.width || this._width;
    const sizeLod = Math.max(4, Math.round((vp ? vp[2] : rtW) / 3));
    const envVal = mat.uniforms?.envMap?.value || null;
    const cubeFaceIds = envVal?.userData?._komyoCubeFaceRtIds || null;
    const has6Faces = Boolean(Array.isArray(cubeFaceIds) && cubeFaceIds.length === 6 && cubeFaceIds.every(id => Number.isInteger(id)));
    const cubeMode = mat.name === 'CubemapToCubeUV' ? (has6Faces ? '6face' : 'equirect') : '';
    const entry = this._ensurePmremEntry(mat, cubeMode);

    if (this._renderTarget?.texture) {
      const ud = (this._renderTarget.texture.userData = this._renderTarget.texture.userData || {});
      if (mat.name === 'EquirectangularToCubeUV' && envVal) {
        ud._komyoPmremSource = { kind: 'equirect', texture: envVal };
        const snap = snapshotPmremEquirect(envVal);
        if (snap) ud._komyoPmremEquirectSnapshot = snap;
      } else if (mat.name === 'CubemapToCubeUV' && envVal) {
        if (has6Faces) {
          ud._komyoPmremSource = { kind: 'cubeuv_rt', rt: this._renderTarget, cubeSize: sizeLod };
        } else {
          const snap = snapshotPmremEquirect(envVal);
          if (snap) ud._komyoPmremEquirectSnapshot = snap;
        }
      } else if (mat.name === 'SphericalGaussianBlur' && !ud._komyoPmremSource && !ud._komyoPmremEquirectSnapshot) {
        // Carry forward source metadata from ping-pong input, or mark as fromScene CubeUV RT.
        const inUd = envVal?.userData;
        if (inUd?._komyoPmremEquirectSnapshot) {
          ud._komyoPmremEquirectSnapshot = inUd._komyoPmremEquirectSnapshot;
        }
        if (inUd?._komyoPmremSource) {
          ud._komyoPmremSource = inUd._komyoPmremSource;
        } else {
          ud._komyoPmremSource = {
            kind: 'cubeuv_rt',
            rt: this._renderTarget,
            cubeSize: Math.max(16, Math.round((this._renderTarget.height || 256) / 4)),
          };
        }
      }
    }

    const uniforms = extractShaderUniforms(mat.uniforms, entry.glslKinds, () => {});
    uniforms.u_komyo_pmrem_lod_size = { type: 'float', value: sizeLod };
    const uJson = JSON.stringify(uniforms);
    if (uJson !== entry.lastUniformsJson && typeof this.viewer.setRawShaderUniforms === 'function') {
      entry.lastUniformsJson = uJson;
      this.viewer.setRawShaderUniforms(entry.slot, uJson);
    }

    const textures = {};
    if (mat.name === 'CubemapToCubeUV') {
      if (has6Faces) {
        for (let f = 0; f < 6; f++) textures[`u_cube_face${f}`] = { kind: 'render_target_color', index: cubeFaceIds[f] };
      } else if (envVal) {
        let eqId = this._extraTexIds.get(envVal);
        if (eqId === undefined && typeof this.viewer.addTexture === 'function') {
          const eq = cubeTextureToEquirect(envVal, 256, 128);
          eqId = this.viewer.addTexture(eq.width, eq.height, eq.rgba, JSON.stringify({ wrap_u: 'repeat', wrap_v: 'clamp_to_edge', filter: 'linear' }));
          this._extraTexIds.set(envVal, eqId);
        }
        if (Number.isInteger(eqId)) textures.u_cube_eq = { kind: 'scene2_d', index: eqId };
      }
    } else if (envVal) {
      const binding = this._uploadExtraTexture(envVal);
      if (binding) textures.envMap = typeof binding === 'string' ? { kind: binding } : binding;
    }

    const pass = {
      op: 'blit_post_pass',
      target: rtId,
      shader_slot: entry.slot,
      textures,
      blend_mode: 'opaque',
      clear_color: null,
      output_srgb: false,
    };
    if (vp) pass.viewport = vp;
    const sc = this._activeScissor();
    if (sc) pass.scissor = this._scaledRect(sc);
    this.viewer.renderGraph(JSON.stringify(pass));
    return true;
  }

  compile(scene, camera, targetScene = null) {
    if (!scene) return;
    if (scene.isMesh) {
      if (!scene.material) return;
      if (isPmremShaderMaterial(scene.material)) {
        if (typeof this.viewer.setRawShader === 'function') {
          this._ensurePmremEntry(scene.material, scene.material.name === 'CubemapToCubeUV' ? '6face' : '');
        }
        return;
      }
      if (!scene.geometry) return;
    }
    const quad = findFullscreenQuadMesh(scene, camera);
    if (quad) {
      if (typeof this.viewer.setRawShader === 'function') {
        this._ensurePostQuadEntry(quad.material);
      }
    } else if (targetScene && targetScene !== scene) {
      if (this._mountedScene === targetScene || this._mountedScene === null) {
        this._ensureBridge(targetScene, camera);
      }
    } else {
      this._ensureBridge(scene, camera);
    }
    if (typeof this.viewer.prewarmShaders === 'function') {
      const count = this.viewer.prewarmShaders();
      if (Number.isInteger(count) && count > this.info.programs.length) {
        this.info.programs = Array.from({ length: count }, (_, i) => ({ id: i, name: `komyo_prog_${i}` }));
      }
    }
  }

  async compileAsync(scene, camera, targetScene = null) {
    this.compile(scene, camera, targetScene);
    if (typeof this.viewer.pendingShaderCompiles === 'function') {
      let guard = 0;
      while (this.viewer.pendingShaderCompiles() > 0 && guard++ < 240) {
        await new Promise(resolve => (typeof requestAnimationFrame === 'function' ? requestAnimationFrame(resolve) : setTimeout(resolve, 4)));
      }
    }
    return scene;
  }

  render(scene, camera) {
    if (!scene || !camera) return;
    if (this.info.autoReset) this.info.reset();
    const rtId = this._renderTarget ? this._ensureTargetId(this._renderTarget, this._activeCubeFace) : null;
    if (scene.isMesh && isPmremShaderMaterial(scene.material)) {
      this._flushPendingClear();
      if (this._renderPmremPass(scene, rtId)) {
        this.info.render.frame++;
        this.info.render.calls += 1;
        this.info.render.triangles += 1;
        return;
      }
    }
    if (scene.isMesh && scene.material?.name === 'PMREM.Background' && typeof this.viewer.renderGraph === 'function') {
      this._flushPendingClear();
      const c = scene.material.color;
      const pass = {
        op: 'render_pass',
        target: rtId,
        clear_color: [Math.max(0, c?.r ?? 0), Math.max(0, c?.g ?? 0), Math.max(0, c?.b ?? 0), 1],
        clear_depth: 1.0,
        clear_stencil: null,
        layer_mask: 0,
        output_srgb: false,
      };
      const vp = this._scaledRect(this._activeViewport());
      if (vp) pass.viewport = vp;
      const sc = this._activeScissor();
      if (sc) pass.scissor = this._scaledRect(sc);
      this.viewer.renderGraph(JSON.stringify(pass));
      this.info.render.frame++;
      return;
    }
    const postQuad = findFullscreenQuadMesh(scene, camera);
    if (postQuad && this._renderFullscreenPostPass(postQuad, rtId)) {
      this.info.render.frame++;
      this.info.render.calls += 1;
      this.info.render.triangles += 1;
      return;
    }

    if (scene.matrixWorldAutoUpdate !== false) {
      this._sameTickAutoScene = scene;
      if (!this._sameTickAutoScheduled) {
        this._sameTickAutoScheduled = true;
        queueMicrotask(() => {
          this._sameTickAutoScene = null;
          this._sameTickAutoScheduled = false;
        });
      }
    }
    const bridge = this._ensureBridge(scene, camera);
    if (typeof bridge.setShadowsEnabled === 'function') {
      bridge.setShadowsEnabled(Boolean(this.shadowMap?.enabled));
    }
    const isOverridePass = Boolean(scene.overrideMaterial);
    bridge.sync(camera, isOverridePass ? { isOverridePass: true } : null);
    this._syncEnvironment(scene, bridge);
    const view = cameraView(camera, this._viewBuf, this.viewer);
    const ovMatId = isOverridePass ? this._ensureOverrideMaterial(bridge, scene.overrideMaterial) : null;
    const outputSrgb = rtId === null && this.outputColorSpace === 'srgb';
    const hasBgColor = Boolean(scene.background?.isColor);
    const wantClearColor = hasBgColor || (this.autoClear && this.autoClearColor);
    const effClearColor = hasBgColor
      ? this._encodeClearColor(
        [Math.max(0, scene.background.r ?? 0), Math.max(0, scene.background.g ?? 0), Math.max(0, scene.background.b ?? 0)],
        1,
        outputSrgb,
      )
      : this._encodeClearColor(this._clearColor, this._clearColor[3], outputSrgb);
    // Always prefer upright WebGL2 `render_pass` (matching Three.js CCW + +Y-up gl_FragCoord/NDC)
    // when `renderGraph` is available, falling back to `drawCamera` only on minimal viewers.
    const useRenderPass = typeof this.viewer.renderGraph === 'function';

    if (useRenderPass) {
      const vp = this._scaledRect(this._activeViewport());
      const scRaw = this._activeScissor();
      const sc = scRaw ? this._scaledRect(scRaw) : null;
      let clearColor = wantClearColor ? effClearColor : null;
      let clearDepth = (this.autoClear && this.autoClearDepth) ? 1.0 : null;
      let clearStencil = (this.autoClear && this.autoClearStencil) ? 0 : null;
      if (this._pendingClear) {
        const pc = this._pendingClear;
        if (pc.rtId === rtId && this._rectEq(pc.viewport, vp) && this._rectEq(pc.scissor, sc)) {
          if (clearColor === null) clearColor = pc.color;
          if (clearDepth === null) clearDepth = pc.depth;
          if (clearStencil === null) clearStencil = pc.stencil;
          this._pendingClear = null;
        } else {
          this._flushPendingClear();
        }
      }
      const va = this._viewArr;
      for (let i = 0; i < 19; i++) va[i] = view[i];
      const pass = {
        op: 'render_pass',
        target: rtId,
        clear_color: clearColor,
        clear_depth: clearDepth,
        clear_stencil: clearStencil,
        layer_mask: camera?.layers?.mask >>> 0 || 0xffffffff,
        view: va,
        seconds: this._seconds,
        output_srgb: outputSrgb,
      };
      if (ovMatId !== null) pass.override_material = ovMatId;
      if (Array.isArray(this.clippingPlanes) && this.clippingPlanes.length > 0) {
        const planes = [];
        for (let i = 0; i < Math.min(4, this.clippingPlanes.length); i++) {
          const p = this.clippingPlanes[i];
          if (p?.normal) planes.push([p.normal.x ?? 0, p.normal.y ?? 1, p.normal.z ?? 0, p.constant ?? 0]);
        }
        if (planes.length > 0) pass.clip_planes = planes;
      }
      if (vp) pass.viewport = vp;
      if (sc) pass.scissor = sc;
      this.viewer.renderGraph(JSON.stringify(pass));
    } else if (typeof this.viewer.drawCamera === 'function') {
      this._flushPendingClear();
      const canSetOv = typeof this.viewer.setOverrideMaterial === 'function';
      if (canSetOv && ovMatId !== null) this.viewer.setOverrideMaterial(ovMatId);
      try {
        this.viewer.drawCamera(view, this._seconds, 0, false);
      } finally {
        if (canSetOv && ovMatId !== null) this.viewer.setOverrideMaterial(null);
      }
    }
    if (this.shadowMap?.enabled && this.shadowMap?.needsUpdate) {
      this.shadowMap.needsUpdate = false;
    }
    this.info.render.frame++;
    if (typeof this.viewer.lastDrawCalls === 'function' && typeof this.viewer.lastTriangles === 'function') {
      const dCalls = this.viewer.lastDrawCalls() | 0;
      const dTris = this.viewer.lastTriangles() | 0;
      if (this.info.autoReset) {
        this.info.render.calls = dCalls;
        this.info.render.triangles = dTris;
      } else {
        this.info.render.calls += dCalls;
        this.info.render.triangles += dTris;
      }
    } else if (typeof this.viewer.stats === 'function') {
      try {
        const s = JSON.parse(this.viewer.stats());
        const dCalls = s.draws ?? s.draw_calls ?? 0;
        const dTris = s.triangles ?? 0;
        if (this.info.autoReset) {
          this.info.render.calls = dCalls;
          this.info.render.triangles = dTris;
        } else {
          this.info.render.calls += dCalls;
          this.info.render.triangles += dTris;
        }
      } catch {
        // Ignore optional stats parse failure.
      }
    }
  }

  copyTextureToTexture(arg0, arg1, arg2 = null, arg3 = null) {
    // Supports both r170 `(srcTex, dstTex, srcRegion, dstPosition)` and legacy `(position, srcTex, dstTex)`.
    let srcTex, dstTex, dstPos;
    if (arg0 && arg0.isTexture) {
      srcTex = arg0;
      dstTex = arg1;
      dstPos = arg3;
    } else {
      dstPos = arg0;
      srcTex = arg1;
      dstTex = arg2;
    }
    if (!srcTex?.image?.data || !dstTex?.image?.data) return;
    const sw = srcTex.image.width || 0, sh = srcTex.image.height || 0;
    const dw = dstTex.image.width || 0, dh = dstTex.image.height || 0;
    if (!sw || !sh || !dw || !dh) return;
    const sData = srcTex.image.data, dData = dstTex.image.data;
    const ch = Math.max(1, Math.round(sData.length / (sw * sh)));
    const dx = Math.max(0, Math.floor(dstPos?.x ?? 0));
    const dy = Math.max(0, Math.floor(dstPos?.y ?? 0));
    const copyW = Math.min(sw, Math.max(0, dw - dx));
    const copyH = Math.min(sh, Math.max(0, dh - dy));
    for (let y = 0; y < copyH; y++) {
      const sOff = y * sw * ch;
      const dOff = ((dy + y) * dw + dx) * ch;
      dData.set(sData.subarray(sOff, sOff + copyW * ch), dOff);
    }
    dstTex.needsUpdate = true;
    if (this._extraTexIds.has(dstTex)) {
      this._syncExtraTextureIfDirty(dstTex, this._extraTexIds.get(dstTex));
    }
  }

  readRenderTargetPixels(renderTarget, x, y, width, height, buffer, activeCubeFaceIndex = 0) {
    this._flushPendingClear();
    const rtId = renderTarget ? this._ensureTargetId(renderTarget, activeCubeFaceIndex) : -1;
    if (renderTarget && rtId === null) return;
    const rx = Math.max(0, Math.floor(x));
    const ry = Math.max(0, Math.floor(y));
    const rw = Math.max(1, Math.floor(width));
    const rh = Math.max(1, Math.floor(height));
    if (typeof this.viewer.readTargetPixels === 'function' && buffer &&
        (buffer instanceof Uint8Array || buffer instanceof Float32Array)) {
      const isFloat = buffer instanceof Float32Array;
      const status = this.viewer.readTargetPixels(rtId, 0, rx, ry, rw, rh, isFloat, buffer);
      const len = rw * rh * 4;
      if (status === 1) {
        const scratch = new Float32Array(len);
        this.viewer.readTargetPixels(rtId, 0, rx, ry, rw, rh, true, scratch);
        const n = Math.min(len, buffer.length);
        for (let i = 0; i < n; i++) buffer[i] = Math.round(Math.max(0, Math.min(1, scratch[i])) * 255);
      } else if (status === 2) {
        const scratch = new Uint8Array(len);
        this.viewer.readTargetPixels(rtId, 0, rx, ry, rw, rh, false, scratch);
        const n = Math.min(len, buffer.length);
        for (let i = 0; i < n; i++) buffer[i] = scratch[i] / 255;
      }
      return;
    }
    if (rtId < 0 || typeof this.viewer.renderGraph !== 'function') return;
    const cmd = {
      op: 'read_pixels',
      target: rtId,
      x: rx,
      y: ry,
      width: rw,
      height: rh,
    };
    const res = JSON.parse(this.viewer.renderGraph(JSON.stringify(cmd)));
    const px = res?.read_pixels?.[0];
    if (px && buffer) {
      const n = Math.min(px.length, buffer.length);
      for (let i = 0; i < n; i++) buffer[i] = px[i];
    }
  }

  async readRenderTargetPixelsAsync(renderTarget, x, y, width, height, buffer, activeCubeFaceIndex = 0) {
    this.readRenderTargetPixels(renderTarget, x, y, width, height, buffer, activeCubeFaceIndex);
    return buffer;
  }

  dispose() {
    this._pendingClear = null;
    for (const [rt, rec] of this._ownedTargets) {
      if (typeof rt.removeEventListener === 'function') rt.removeEventListener('dispose', rec.onDispose);
      if (typeof this.viewer.renderGraph === 'function') {
        if (rec.isCube && Array.isArray(rec.cubeIds)) {
          for (let f = 0; f < 6; f++) {
            if (rec.cubeIds[f] !== null) {
              try {
                this.viewer.renderGraph(JSON.stringify({ op: 'destroy_target', id: rec.cubeIds[f] }));
              } catch {
                // Ignore if already torn down.
              }
            }
          }
        } else {
          try {
            this.viewer.renderGraph(JSON.stringify({ op: 'destroy_target', id: rec.id }));
          } catch {
            // Ignore if already torn down.
          }
        }
      }
    }
    this._ownedTargets.clear();
    this._rtIds = new WeakMap();
    this._renderTarget = null;
    if (this._mountedBridge && typeof this._mountedBridge.dispose === 'function') {
      this._mountedBridge.dispose();
    }
    this._mountedBridge = null;
    this._mountedScene = null;
    this._mountedSig = '';
    this._sameTickAutoScene = null;
    this._sameTickAutoScheduled = false;
    this._dynEnvTex = null;
    this._dynEnvTexId = null;
    this.info.programs = [];
    if (typeof this.viewer.free === 'function') this.viewer.free();
  }
}
