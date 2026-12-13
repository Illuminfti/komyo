/**
 * Optional migration helper. Snapshot an application's existing scene into
 * Kōmyō, then call sync() after updating its transforms or animation mixer.
 * Reimport to change materials, topology, instance counts or visibility.
 * No runtime imports. The standalone viewer does not need this module.
 */

const STRIDE = 12; // xyz, normal, uv, linear rgba

function pixels(texture) {
  const image = texture.image;
  const width = image?.naturalWidth || image?.width;
  const height = image?.naturalHeight || image?.height;
  if (![width, height].every(n => Number.isInteger(n) && n > 0 && n <= 4096)) {
    throw Error('Texture unavailable or larger than 4096 pixels per side.');
  }
  let data = image.data;
  if (data) {
    if (!(data instanceof Uint8Array || data instanceof Uint8ClampedArray) ||
        data.length !== width * height * 4 || texture.isCompressedTexture) {
      throw Error('Only uncompressed RGBA8 data textures are supported.');
    }
  } else {
    const canvas = typeof OffscreenCanvas === 'function'
      ? new OffscreenCanvas(width, height)
      : document.createElement('canvas');
    canvas.width = width;
    canvas.height = height;
    const context = canvas.getContext('2d');
    context.drawImage(image, 0, 0, width, height);
    data = context.getImageData(0, 0, width, height).data;
  }
  const rgba = new Uint8Array(data.length);
  if (texture.flipY && !(typeof ImageBitmap === 'function' && image instanceof ImageBitmap)) {
    const stride = 4 * width;
    for (let y = 0; y < height; y++) {
      rgba.set(data.subarray(y * stride, (y + 1) * stride), (height - y - 1) * stride);
    }
  } else rgba.set(data);
  return { width, height, rgba };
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

function textureEntry(width, height, tex) {
  const entry = { width, height };
  if (tex) {
    const wu = threeWrap(tex.wrapS);
    const wv = threeWrap(tex.wrapT);
    const f = threeFilter(tex.minFilter, tex.magFilter);
    if (wu !== 'repeat') entry.wrap_u = wu;
    if (wv !== 'repeat') entry.wrap_v = wv;
    if (f !== 'linear') entry.filter = f;
  }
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

function maps(description, warn) {
  const textures = new Map(), packedMr = new Map(), packedAlpha = new Map(), equirects = new Map();
  const chunks = [];
  let size = 0;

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
      let image;
      try { image = pixels(tex); }
      catch (error) {
        warn('Skipped texture. ' + error.message);
        variants.set(channel, null);
        return null;
      }
      const { width, height, rgba } = image;
      // The metallic/roughness slot multiplies both factors. Leave the absent
      // channel at one when only one of the source maps was supplied.
      if (channel !== 'rgba') {
        for (let i = channel === 'roughness' ? 2 : 1; i < rgba.length; i += 4) rgba[i] = 255;
      }
      const texture = pushImage(textureEntry(width, height, tex), rgba);
      variants.set(channel, uvTransform(tex, texture, warn));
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

  function equirectTexture(tex) {
    if (!tex) return null;
    if (equirects.has(tex)) return equirects.get(tex);
    let image;
    try { image = pixels(tex); }
    catch (error) {
      warn('Skipped texture. ' + error.message);
      equirects.set(tex, null);
      return null;
    }
    const texture = pushImage(
      { width: image.width, height: image.height, wrap_u: 'repeat', wrap_v: 'clamp_to_edge', filter: 'linear' },
      image.rgba,
    );
    equirects.set(tex, texture);
    return texture;
  }

  return {
    reference,
    packRoughMetal,
    packBaseAlpha,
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

function unitDir(from, to) {
  const dx = (to ? to[12] : 0) - from[12];
  const dy = (to ? to[13] : 0) - from[13];
  const dz = (to ? to[14] : 0) - from[14];
  const len = Math.hypot(dx, dy, dz);
  return len > 1e-6 ? [dx / len, dy / len, dz / len] : [0, -1, 0];
}

function materials(description, images, warn, canPhysical) {
  // Material identity is intentional. Equal factors do not imply shared edits.
  const handles = new Map();
  return function material(source, tint, i) {
    const r = tint?.getX(i) ?? 1, g = tint?.getY(i) ?? 1, b = tint?.getZ(i) ?? 1;
    const key = tint ? [r, g, b].join(',') : '';
    if (!handles.has(source)) handles.set(source, new Map());
    const variants = handles.get(source);
    if (variants.has(key)) return variants.get(key);
    if (Object.hasOwn(source, 'onBeforeCompile') || source.isShaderMaterial || source.isNodeMaterial) {
      warn('Custom shader hooks and node materials are skipped. Only standard material fields are read.');
    } else if (!source.isMeshStandardMaterial && !source.isMeshBasicMaterial) {
      warn('Non-standard materials are approximated with metallic/roughness shading.');
    }
    const occTex = source.aoMap || source.occlusionMap || null;
    if (!canPhysical) {
      if (source.clearcoat || source.transmission || source.sheen || source.iridescence || source.anisotropy ||
          occTex || source.envMap || source.displacementMap || source.alphaMap || source.bumpMap) {
        warn('Extra physical layers, environment, occlusion, displacement, alpha and bump maps are ignored.');
      }
    } else if (source.displacementMap || source.bumpMap) {
      warn('Displacement and bump maps are ignored.');
    }
    if (source.side === 1) warn('Back-side-only materials are rendered double sided.');
    if (source.normalScale && source.normalScale.x !== source.normalScale.y) {
      warn('The X normal scale is applied to both axes.');
    }
    const baseMap = source.alphaMap
      ? images.packBaseAlpha(source.map, source.alphaMap)
      : images.reference(source.map);
    const normalMap = images.reference(source.normalMap);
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
      blend: Boolean(source.transparent),
      double_sided: source.side === 2 || source.side === 1,
      unlit: Boolean(source.isMeshBasicMaterial),
    };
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
    const id = description.materials.push(record) - 1;
    variants.set(key, id);
    return id;
  };
}

function primitive(mesh, start, count, colors, animated, warn) {
  const { attributes, index } = mesh.geometry;
  const { position, uv, normal } = attributes;
  if (animated || !normal) warn('Missing or animated normals use flat surface normals.');
  const indices = new Uint32Array(count);
  const local = new Map();
  for (let i = 0; i < count; i++) {
    const id = index ? index.getX(start + i) : start + i;
    if (!Number.isInteger(id) || id < 0 || id >= position.count) throw Error('Vertex index out of bounds.');
    if (!local.has(id)) local.set(id, local.size);
    indices[i] = local.get(id);
  }

  const source = Uint32Array.from(local.keys());
  const vertices = new Float32Array(source.length * STRIDE);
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
  return { vertices, indices, source };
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

export function importThree(viewer, scene) {
  const warnings = new Set(), warn = message => warnings.add(message);
  const canEnv = typeof viewer.setEnvironment === 'function';
  const canPhysical = typeof viewer.setMaterialPhysical === 'function';
  const canLines = typeof viewer.setLineBatch === 'function';
  const canSprites = typeof viewer.setSpriteBatch === 'function';
  const canGpuMorph = typeof viewer.setMorphTargets === 'function' && typeof viewer.setMorphWeights === 'function';
  const description = { geometries: [], materials: [], textures: [], instances: [] };
  const images = maps(description, warn);
  const material = materials(description, images, warn, canPhysical);
  const geometry = new Map(), parts = [];
  const simpleMeshes = [], simpleOffsets = [];
  const instancedMeshes = [], instancedOffsets = [], instancedCounts = [];
  const batchedMeshes = [];
  const gpuMorphEntries = [];
  const poseMeshes = [], poseSources = [], poseStarts = [];
  const lineObjects = [], spriteEntries = [], pointsEntries = [];
  const extractedLights = [];
  const ambientSky = [0, 0, 0], ambientGround = [0, 0, 0];
  let hasAmbient = false;
  let fogConfig = null;
  let bgConfig = null;
  let hdrEnvConfig = null;
  let numFloats = 0, numIndices = 0;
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
      } else if (bg.isCubeTexture) {
        warn('CubeTexture background is not supported; use an equirectangular texture or Color.');
      } else if (bg.isTexture) {
        const texId = images.equirectTexture(bg);
        if (texId !== null) {
          hdrEnvConfig = {
            hdr_env_texture: texId,
            hdr_env_intensity: clamp(scene.backgroundIntensity ?? 1, 0, 10),
            hdr_env_rotation: Number.isFinite(scene.backgroundRotation?.y) ? scene.backgroundRotation.y : 0,
          };
        }
      }
    }
    if (scene.environment && !hdrEnvConfig) {
      const envTex = scene.environment;
      if (envTex.isCubeTexture) {
        warn('CubeTexture environment is not supported; use an equirectangular texture.');
      } else if (envTex.isTexture) {
        const texId = images.equirectTexture(envTex);
        if (texId !== null) {
          hdrEnvConfig = {
            hdr_env_texture: texId,
            hdr_env_intensity: clamp(scene.environmentIntensity ?? 1, 0, 10),
            hdr_env_rotation: Number.isFinite(scene.environmentRotation?.y) ? scene.environmentRotation.y : 0,
          };
        }
      }
    }
  }

  scene.traverseVisible(mesh => {
    if (mesh.isLight) {
      if (!canEnv) {
        warn('Scene lights are replaced by the viewer studio.');
      } else {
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
      const sharedMatId = colorTint ? null : material(matSource);
      const localGeomIds = new Map();
      const activeIds = [];
      const baseOffset = description.instances.length * 16;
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
          localGeomIds.set(gIdx, mappedGeomId);
        }
        if (description.instances.length + 1 > 1_000_000) throw Error('Too many instances.');
        const matId = sharedMatId !== null ? sharedMatId : material(matSource, colorTint, instId);
        description.instances.push({ geometry: mappedGeomId, material: matId });
        activeIds.push(instId);
      }
      if (activeIds.length > 0) {
        batchedMeshes.push({ mesh, instanceIds: Uint32Array.from(activeIds), offset: baseOffset });
      }
      return;
    }
    if (mesh.isLine) {
      if (canLines) {
        lineObjects.push({ obj: mesh, scratch: null });
      } else {
        warn('Lines, sprites, points and BatchedMesh are skipped.');
      }
      return;
    }
    if (mesh.isSprite) {
      if (canSprites) {
        const texRef = mesh.material?.map ? images.reference(mesh.material.map) : null;
        spriteEntries.push({ obj: mesh, texRef });
      } else {
        warn('Lines, sprites, points and BatchedMesh are skipped.');
      }
      return;
    }
    if (mesh.isPoints) {
      if (canSprites) {
        const texRef = mesh.material?.map ? images.reference(mesh.material.map) : null;
        pointsEntries.push({ obj: mesh, texRef, scratch: null });
      } else {
        warn('Lines, sprites, points and BatchedMesh are skipped.');
      }
      return;
    }
    if (!mesh.isMesh) return;
    const g = mesh.geometry, attr = g.attributes;
    const count = mesh.isInstancedMesh ? mesh.count : 1;
    if (!attr.position || count === 0) return;
    if (!Number.isInteger(count) || count < 0 || (mesh.isInstancedMesh && count > mesh.instanceMatrix.count)) {
      throw Error('Invalid instance count.');
    }
    if (mesh.morphTexture) warn('Per-instance morph weights are ignored.');
    const morphPosAttrs = (!mesh.isInstancedMesh && g.morphAttributes?.position?.length > 0) ? g.morphAttributes.position : null;
    const useGpuMorph = Boolean(canGpuMorph && !mesh.isSkinnedMesh && morphPosAttrs && morphPosAttrs.length <= 8);
    const animated = mesh.isSkinnedMesh || Boolean(morphPosAttrs && !useGpuMorph);
    const owner = (animated || useGpuMorph) ? mesh : g;
    if (!geometry.has(owner)) geometry.set(owner, new Map());
    const variants = geometry.get(owner);
    const total = g.index?.count ?? attr.position.count;
    const range = g.drawRange || { start: 0, count: Infinity };
    const overrideMat = canEnv && scene.overrideMaterial ? scene.overrideMaterial : null;
    const grouped = !overrideMat && Array.isArray(mesh.material);
    const groups = grouped ? g.groups : [{ start: 0, count: total }];
    if (!groups.length) warn('Multi-material mesh has no draw groups and was skipped.');
    for (const group of groups) {
      const m = overrideMat || (grouped ? mesh.material[group.materialIndex] : mesh.material);
      if (!m || m.visible === false) continue;
      const start = Math.max(0, range.start, group.start);
      const end = Math.min(total, range.start + range.count, group.start + group.count);
      const length = end - start - (end - start) % 3;
      if (length <= 0) continue;
      if (!Number.isSafeInteger(start) || !Number.isSafeInteger(length)) throw Error('Invalid draw range.');
      const colors = m.vertexColors ? attr.color : null;
      const key = [start, length, !!colors].join('/');
      if (!variants.has(key)) {
        const part = primitive(mesh, start, length, colors, animated, warn);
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
        if (useGpuMorph) {
          const targetCount = morphPosAttrs.length;
          const vCount = part.source.length;
          const rel = Boolean(g.morphTargetsRelative);
          const basePos = attr.position;
          const baseNorm = attr.normal;
          const posDeltas = new Float32Array(targetCount * vCount * 3);
          const morphNormAttrs = g.morphAttributes?.normal?.length === targetCount && baseNorm ? g.morphAttributes.normal : null;
          const normalDeltas = morphNormAttrs ? new Float32Array(targetCount * vCount * 3) : new Float32Array(0);
          for (let t = 0; t < targetCount; t++) {
            const mp = morphPosAttrs[t];
            const mn = morphNormAttrs ? morphNormAttrs[t] : null;
            const tOff = t * vCount * 3;
            for (let vi = 0; vi < vCount; vi++) {
              const srcIdx = part.source[vi];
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
          gpuMorphEntries.push({
            mesh,
            geomId: gId,
            targetCount,
            posDeltas,
            normalDeltas,
            weights: new Float32Array(targetCount),
          });
        }
      }
      if (description.instances.length + count > 1_000_000) throw Error('Too many instances.');
      const offset = description.instances.length * 16;
      if (mesh.isInstancedMesh) {
        instancedMeshes.push(mesh);
        instancedOffsets.push(offset);
        instancedCounts.push(count);
      } else {
        simpleMeshes.push(mesh);
        simpleOffsets.push(offset);
      }
      const id = variants.get(key);
      const shared = mesh.instanceColor ? null : material(m);
      for (let i = 0; i < count; i++) {
        description.instances.push({ geometry: id, material: shared ?? material(m, mesh.instanceColor, i) });
      }
    }
  });

  const hasOverlays = lineObjects.length > 0 || spriteEntries.length > 0 || pointsEntries.length > 0;
  if (!description.instances.length) {
    if (!hasOverlays) throw Error('No visible triangles in the scene.');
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
  const matrices = new Float32Array(description.instances.length * 16);
  if (simpleMeshes.length === 0 && instancedMeshes.length === 0 && batchedMeshes.length === 0 && description.instances.length === 1) {
    matrices[0] = 1; matrices[5] = 1; matrices[10] = 1; matrices[15] = 1;
  }
  const simpleCount = simpleMeshes.length;
  const instancedCount = instancedMeshes.length;
  const batchedCount = batchedMeshes.length;
  const gpuMorphCount = gpuMorphEntries.length;
  const poseCount = poseMeshes.length;
  const simpleOffsetArr = Uint32Array.from(simpleOffsets);
  const instancedOffsetArr = Uint32Array.from(instancedOffsets);
  const instancedCountArr = Uint32Array.from(instancedCounts);
  const posePoint = poseCount > 0 ? poseMeshes[0].position.clone() : null;

  // Track unique ancestor-to-mesh nodes in parent-before-child order so static
  // subtrees skip redundant matrix compositions and multiplications on sync().
  const nodes = [];
  const nodeExpectedParent = [];
  let nodeParents = null, trs = null, dirty = null, identity = null, hasChild = null, simpleNodeIdx = null;
  let pos3 = null;
  let hasPrivateQuat = false, isFlatDirect = false, isUnitQS = false;
  if (poseCount === 0) {
    const nodeIndex = new Map();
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
    for (let i = 0; i < instancedCount; i++) registerNode(instancedMeshes[i]);
    for (let i = 0; i < batchedCount; i++) registerNode(batchedMeshes[i].mesh);
    const nodeCount = nodes.length;
    nodeParents = Int32Array.from(parentIdxList);
    hasChild = new Uint8Array(nodeCount);
    hasPrivateQuat = true;
    for (let k = 0; k < nodeCount; k++) {
      if (typeof nodes[k].quaternion?._x !== 'number') hasPrivateQuat = false;
      if (k > 0 && nodeParents[k] >= 0) hasChild[nodeParents[k]] = 1;
    }
    if (instancedCount === 0 && batchedCount === 0 && gpuMorphCount === 0 && !hasOverlays && simpleCount === nodeCount - 1 && hasPrivateQuat) {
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

  function writeInstanced() {
    for (let k = 0; k < instancedCount; k++) {
      const mesh = instancedMeshes[k];
      const count = instancedCountArr[k];
      if (mesh.count !== count) throw Error('Instance count changed. Import the scene again.');
      const base = instancedOffsetArr[k];
      const src = mesh.instanceMatrix.array;
      const w = mesh.matrixWorld.elements;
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
    }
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
          if (hasChild[0] === 1) identity[0] = isIdentityMatrix(scene.matrixWorld.elements) ? 1 : 0;
          dirty[0] = 1;
          anyDirty = true;
        } else if (scene.matrixWorldAutoUpdate !== true) {
          identity[0] = 0;
          dirty[0] = 1;
          anyDirty = true;
        } else {
          dirty[0] = 0;
        }
      }
      if (isFlatDirect && initialized && dirty[0] === 0 && identity[0] === 1) {
        const first = findFirstDirtyFlat(scene, simpleMeshes, trs, simpleCount);
        if (first === simpleCount) return;
        if (first >= 0 && updateFlatFrom(first, scene, simpleMeshes, trs, matrices, simpleCount)) return;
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
          identity[k] = 0;
          dirty[k] = 1;
          anyDirty = true;
        } else {
          dirty[k] = 0;
        }
      }
      if (reparented) {
        scene.updateMatrixWorld(true);
        for (let i = 0; i < simpleCount; i++) {
          copyMatrix(simpleMeshes[i].matrixWorld.elements, matrices, simpleOffsetArr[i]);
        }
      } else if (anyDirty || !initialized) {
        const copyAll = !initialized;
        for (let i = 0; i < simpleCount; i++) {
          if (copyAll || dirty[simpleNodeIdx[i]] === 1) {
            copyMatrix(simpleMeshes[i].matrixWorld.elements, matrices, simpleOffsetArr[i]);
          }
        }
      }
      if (instancedCount > 0) writeInstanced();
      if (batchedCount > 0) writeBatched();
      initialized = true;
      return;
    }

    scene.updateMatrixWorld(rootForce);
    for (let i = 0; i < simpleCount; i++) {
      copyMatrix(simpleMeshes[i].matrixWorld.elements, matrices, simpleOffsetArr[i]);
    }
    if (instancedCount > 0) writeInstanced();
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
    if (!hasOverlays) return;
    if (canLines && lineObjects.length > 0) {
      for (let i = 0; i < lineObjects.length; i++) {
        const entry = lineObjects[i];
        entry.obj.updateWorldMatrix(true, false);
        const packed = packLineObject(entry.obj, entry.scratch);
        entry.scratch = packed;
        viewer.setLineBatch(i, packed || new Float32Array(0));
      }
    }
    if (canSprites && (spriteEntries.length > 0 || pointsEntries.length > 0)) {
      let spriteSlot = 0;
      if (spriteEntries.length > 0) {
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
          viewer.setSpriteBatch(spriteSlot++, buf, texKey >= 0 ? texKey : undefined);
        }
      }
      for (let i = 0; i < pointsEntries.length; i++) {
        const entry = pointsEntries[i];
        entry.obj.updateWorldMatrix(true, false);
        const packed = packPointsObject(entry.obj, entry.scratch);
        entry.scratch = packed;
        const texId = entry.texRef ? entry.texRef.texture : undefined;
        viewer.setSpriteBatch(spriteSlot++, packed || new Float32Array(0), texId);
      }
    }
  }
  function syncGpuMorphs(force = false) {
    if (gpuMorphCount === 0) return;
    for (let k = 0; k < gpuMorphCount; k++) {
      const entry = gpuMorphEntries[k];
      const inf = entry.mesh.morphTargetInfluences;
      let changed = force;
      for (let t = 0; t < entry.targetCount; t++) {
        const w = (inf && Number.isFinite(inf[t])) ? inf[t] : 0;
        if (entry.weights[t] !== w) {
          entry.weights[t] = w;
          changed = true;
        }
      }
      if (changed) {
        viewer.setMorphWeights(entry.geomId, entry.weights);
      }
    }
  }
  viewer.upload(JSON.stringify(description), vertices, indices, images.pack(), matrices);
  if (gpuMorphCount > 0) {
    for (let k = 0; k < gpuMorphCount; k++) {
      const entry = gpuMorphEntries[k];
      viewer.setMorphTargets(entry.geomId, entry.targetCount, entry.posDeltas, entry.normalDeltas);
    }
    syncGpuMorphs(true);
  }
  if (hasOverlays) syncOverlays();
  if (canEnv && (extractedLights.length > 0 || hasAmbient || fogConfig !== null || bgConfig !== null || hdrEnvConfig !== null)) {
    const env = {};
    if (extractedLights.length > 0) env.lights = extractedLights;
    if (hasAmbient) {
      env.ambient_sky = ambientSky;
      env.ambient_ground = ambientGround;
      env.ambient_intensity = 1;
    }
    if (fogConfig !== null) Object.assign(env, fogConfig);
    if (bgConfig !== null) Object.assign(env, bgConfig);
    if (hdrEnvConfig !== null) Object.assign(env, hdrEnvConfig);
    viewer.setEnvironment(JSON.stringify(env));
  }
  function syncGeneral() {
    update();
    viewer.setTransforms(matrices);
    if (poseCount > 0) viewer.setVertices(vertices);
    if (gpuMorphCount > 0) syncGpuMorphs(false);
    if (hasOverlays) syncOverlays();
  }
  function syncFlat() {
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
  return {
    warnings: [...warnings],
    sync: isFlatDirect ? syncFlat : syncGeneral,
  };
}

let lastCamera = null;
let lastCameraCs = 0;
const lastCameraState = new Float64Array(26);
const lastCameraOut = new Float32Array(19);

/** Fill an existing buffer with a Three camera, including its world-space eye.
 * Three's WebGL cameras use [-1, 1] depth. WebGPU cameras already use [0, 1]. */
export function cameraView(camera, target = new Float32Array(19)) {
  if (!camera?.isCamera || target.length !== 19) throw Error('Expected a camera and 19 floats.');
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
