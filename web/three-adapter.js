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

function maps(description, warn) {
  const textures = new Map(), chunks = [];
  let size = 0;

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
      if (size + rgba.length > 256 * 1024 * 1024) throw Error('Texture budget exceeds 256 MiB.');
      // The metallic/roughness slot multiplies both factors. Leave the absent
      // channel at one when only one of the source maps was supplied.
      if (channel !== 'rgba') {
        for (let i = channel === 'roughness' ? 2 : 1; i < rgba.length; i += 4) rgba[i] = 255;
      }
      const texture = description.textures.push({ width, height }) - 1;
      chunks.push(rgba);
      size += rgba.length;
      const sx = tex.repeat?.x ?? 1, sy = tex.repeat?.y ?? 1;
      const cx = tex.center?.x ?? 0, cy = tex.center?.y ?? 0;
      const angle = tex.rotation || 0, c = Math.cos(angle), s = Math.sin(angle);
      if (angle && sx !== sy) warn('Rotation with unequal texture scaling is approximate.');
      const offset = [(tex.offset?.x || 0) + cx - sx * (c * cx + s * cy),
        (tex.offset?.y || 0) + cy - sy * (c * cy - s * cx)];
      variants.set(channel, { texture, offset, scale: [sx, sy], rotation: -angle });
    }
    return variants.get(channel);
  }

  return {
    reference,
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

function materials(description, map, warn) {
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
    if (source.clearcoat || source.transmission || source.sheen || source.iridescence || source.anisotropy ||
        source.aoMap || source.envMap || source.displacementMap || source.alphaMap || source.bumpMap) {
      warn('Extra physical layers, environment, occlusion, displacement, alpha and bump maps are ignored.');
    }
    if (source.side === 1) warn('Back-side-only materials are rendered double sided.');
    if (source.normalScale && source.normalScale.x !== source.normalScale.y) {
      warn('The X normal scale is applied to both axes.');
    }
    const rough = source.roughnessMap, metal = source.metalnessMap;
    if (rough && metal && rough !== metal) warn('Separate metallic map ignored. Supply a packed roughness G / metallic B map.');
    const color = source.color, intensity = source.emissiveIntensity ?? 1;
    const id = description.materials.push({
      name: source.name || '',
      base_color: [(color?.r ?? 1) * r, (color?.g ?? 1) * g, (color?.b ?? 1) * b, source.opacity ?? 1],
      metallic: source.metalness ?? 0,
      roughness: source.roughness ?? 1,
      emissive: ['r', 'g', 'b'].map(k => (source.emissive?.[k] ?? 0) * intensity),
      base_map: map(source.map), normal_map: map(source.normalMap),
      mr_map: rough === metal ? map(rough) : rough ? map(rough, 'roughness') : map(metal, 'metallic'),
      emissive_map: map(source.emissiveMap),
      normal_scale: source.normalScale?.x ?? 1,
      alpha_cutoff: source.alphaTest || 0,
      blend: Boolean(source.transparent),
      double_sided: source.side === 2 || source.side === 1,
      unlit: Boolean(source.isMeshBasicMaterial),
    }) - 1;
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

function transformWriter(mesh, matricesStart, count) {
  const scratch = mesh.isInstancedMesh ? mesh.matrixWorld.clone() : null;
  return matrices => {
    if (!scratch) {
      matrices.set(mesh.matrixWorld.elements, matricesStart);
      return;
    }
    if (mesh.count !== count) throw Error('Instance count changed. Import the scene again.');
    for (let i = 0; i < count; i++) {
      mesh.getMatrixAt(i, scratch);
      scratch.premultiply(mesh.matrixWorld).toArray(matrices, matricesStart + i * 16);
    }
  };
}

function poseWriter(mesh, source, start) {
  const p = mesh.position.clone();
  return vertices => {
    for (let i = 0; i < source.length; i++) {
      mesh.getVertexPosition(source[i], p);
      p.toArray(vertices, start + i * STRIDE);
    }
  };
}

export function importThree(viewer, scene) {
  const warnings = new Set(), warn = message => warnings.add(message);
  const description = { geometries: [], materials: [], textures: [], instances: [] };
  const images = maps(description, warn);
  const material = materials(description, images.reference, warn);
  const geometry = new Map(), parts = [], transforms = [], poses = [];
  let numFloats = 0, numIndices = 0;
  if (scene.fog || scene.background || scene.environment || scene.overrideMaterial) {
    warn('Scene background, environment, fog and override material are ignored.');
  }

  scene.traverseVisible(mesh => {
    if (mesh.isLight) warn('Scene lights are replaced by the viewer studio.');
    if (mesh.isLine || mesh.isSprite || mesh.isPoints || mesh.isBatchedMesh) {
      warn('Lines, sprites, points and BatchedMesh are skipped.');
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
    const animated = mesh.isSkinnedMesh || (!mesh.isInstancedMesh && g.morphAttributes?.position?.length > 0);
    const owner = animated ? mesh : g;
    if (!geometry.has(owner)) geometry.set(owner, new Map());
    const variants = geometry.get(owner);
    const total = g.index?.count ?? attr.position.count;
    const range = g.drawRange || { start: 0, count: Infinity };
    const grouped = Array.isArray(mesh.material);
    const groups = grouped ? g.groups : [{ start: 0, count: total }];
    if (!groups.length) warn('Multi-material mesh has no draw groups and was skipped.');
    for (const group of groups) {
      const m = grouped ? mesh.material[group.materialIndex] : mesh.material;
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
        if (animated) poses.push(poseWriter(mesh, part.source, numFloats));
        parts.push(part);
        numFloats += part.vertices.length;
        numIndices += length;
        variants.set(key, description.geometries.push({
          vertex_count: part.source.length, index_count: length,
        }) - 1);
      }
      if (description.instances.length + count > 1_000_000) throw Error('Too many instances.');
      transforms.push(transformWriter(mesh, description.instances.length * 16, count));
      const id = variants.get(key);
      const shared = mesh.instanceColor ? null : material(m);
      for (let i = 0; i < count; i++) {
        description.instances.push({ geometry: id, material: shared ?? material(m, mesh.instanceColor, i) });
      }
    }
  });

  if (!description.instances.length) throw Error('No visible triangles in the scene.');
  const vertices = new Float32Array(numFloats), indices = new Uint32Array(numIndices);
  let v = 0, j = 0;
  for (const part of parts) {
    vertices.set(part.vertices, v);
    indices.set(part.indices, j);
    v += part.vertices.length;
    j += part.indices.length;
  }
  const matrices = new Float32Array(description.instances.length * 16);
  function update() {
    scene.parent?.updateWorldMatrix(true, false);
    scene.updateMatrixWorld(true);
    for (const write of transforms) write(matrices);
    for (const bake of poses) bake(vertices);
  }
  update();
  viewer.upload(JSON.stringify(description), vertices, indices, images.pack(), matrices);
  return {
    warnings: [...warnings],
    sync() {
      update();
      viewer.setTransforms(matrices);
      if (poses.length) viewer.setVertices(vertices);
    },
  };
}

/** Fill an existing buffer with a Three camera, including its world-space eye.
 * Three's WebGL cameras use [-1, 1] depth. WebGPU cameras already use [0, 1]. */
export function cameraView(camera, target = new Float32Array(19)) {
  if (!camera?.isCamera || target.length !== 19) throw Error('Expected a camera and 19 floats.');
  camera.updateWorldMatrix(true, false);
  const a = camera.projectionMatrix.elements;
  const b = camera.matrixWorldInverse.elements;
  for (let col = 0; col < 16; col += 4) {
    for (let row = 0; row < 4; row++) {
      target[col + row] = a[row] * b[col] + a[row + 4] * b[col + 1]
        + a[row + 8] * b[col + 2] + a[row + 12] * b[col + 3];
    }
    if (camera.coordinateSystem !== 2001) { // WebGPUCoordinateSystem
      target[col + 2] = (target[col + 2] + target[col + 3]) / 2;
    }
  }
  for (let i = 0; i < 3; i++) target[16 + i] = camera.matrixWorld.elements[12 + i];
  return target;
}
