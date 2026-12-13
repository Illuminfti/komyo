/**
 * Agent-first browser 3D SDK for Komyo.
 * Zero-boilerplate scene construction, transactional patch protocol,
 * spatial and render introspection oracle, and deterministic capture.
 * Zero external dependencies. No Three.js runtime imports.
 */

const STRIDE = 12; // xyz, normal, uv, linear rgba
const DEG2RAD = Math.PI / 180;
const EPS = 1e-6;

export const LIGHT_PRESETS = Object.freeze({
  studio: 0,
  sunset: 1,
  moon: 2,
  ink: 3,
});

const LIGHT_NAMES = Object.freeze(['studio', 'sunset', 'moon', 'ink']);

export const MATERIAL_PRESETS = Object.freeze({
  matte: Object.freeze({
    base_color: [0.8, 0.8, 0.8, 1],
    metallic: 0,
    roughness: 0.88,
    emissive: [0, 0, 0],
    normal_scale: 1,
    alpha_cutoff: 0,
    blend: false,
    double_sided: false,
    unlit: false,
  }),
  metal: Object.freeze({
    base_color: [0.76, 0.78, 0.82, 1],
    metallic: 0.92,
    roughness: 0.28,
    emissive: [0, 0, 0],
    normal_scale: 1,
    alpha_cutoff: 0,
    blend: false,
    double_sided: false,
    unlit: false,
  }),
  gold: Object.freeze({
    base_color: [0.95, 0.72, 0.24, 1],
    metallic: 0.96,
    roughness: 0.22,
    emissive: [0, 0, 0],
    normal_scale: 1,
    alpha_cutoff: 0,
    blend: false,
    double_sided: false,
    unlit: false,
  }),
  chrome: Object.freeze({
    base_color: [0.92, 0.94, 0.96, 1],
    metallic: 1,
    roughness: 0.08,
    emissive: [0, 0, 0],
    normal_scale: 1,
    alpha_cutoff: 0,
    blend: false,
    double_sided: false,
    unlit: false,
  }),
  clay: Object.freeze({
    base_color: [0.72, 0.52, 0.42, 1],
    metallic: 0,
    roughness: 0.76,
    emissive: [0, 0, 0],
    normal_scale: 1,
    alpha_cutoff: 0,
    blend: false,
    double_sided: false,
    unlit: false,
  }),
  unlit: Object.freeze({
    base_color: [1, 1, 1, 1],
    metallic: 0,
    roughness: 1,
    emissive: [0, 0, 0],
    normal_scale: 1,
    alpha_cutoff: 0,
    blend: false,
    double_sided: false,
    unlit: true,
  }),
  glass: Object.freeze({
    base_color: [0.72, 0.88, 0.96, 0.32],
    metallic: 0.05,
    roughness: 0.08,
    emissive: [0, 0, 0],
    normal_scale: 1,
    alpha_cutoff: 0,
    blend: true,
    double_sided: true,
    unlit: false,
  }),
  emissive: Object.freeze({
    base_color: [0.15, 0.15, 0.15, 1],
    metallic: 0,
    roughness: 0.5,
    emissive: [1.5, 1.1, 0.4],
    normal_scale: 1,
    alpha_cutoff: 0,
    blend: false,
    double_sided: false,
    unlit: false,
  }),
});

const CAMERA_PRESETS = Object.freeze({
  auto: Object.freeze({ yawDeg: 25, pitchDeg: 18, fill: 0.72 }),
  hero: Object.freeze({ yawDeg: 28, pitchDeg: 16, fill: 0.74 }),
  iso: Object.freeze({ yawDeg: 45, pitchDeg: 35.264, fill: 0.72 }),
  front: Object.freeze({ yawDeg: 0, pitchDeg: 4, fill: 0.72 }),
  side: Object.freeze({ yawDeg: 90, pitchDeg: 4, fill: 0.72 }),
  top: Object.freeze({ yawDeg: 0, pitchDeg: 88, fill: 0.72 }),
});

const SHAPE_TYPES = new Set(['box', 'plane', 'sphere', 'cylinder', 'capsule', 'torus']);

// ---------------------------------------------------------------------------
// Error helper
// ---------------------------------------------------------------------------

export class StageError extends Error {
  constructor(code, message, { index = -1, path = '$', hint = '' } = {}) {
    super(message);
    this.name = 'StageError';
    this.code = code;
    this.index = index;
    this.path = path;
    this.hint = hint;
  }

  toJSON() {
    return {
      code: this.code,
      index: this.index,
      path: this.path,
      message: this.message,
      hint: this.hint,
    };
  }
}

function fail(code, message, path = '$', hint = '', index = -1) {
  throw new StageError(code, message, { index, path, hint });
}

// ---------------------------------------------------------------------------
// Color & material normalization (sRGB -> linear)
// ---------------------------------------------------------------------------

export function srgbToLinear(c) {
  const x = Math.max(0, Math.min(1, c));
  return x <= 0.04045 ? x / 12.92 : Math.pow((x + 0.055) / 1.055, 2.4);
}

export function parseColor(input, path = 'color') {
  if (typeof input === 'string') {
    const raw = input.trim();
    const m = /^#([0-9a-fA-F]{3}|[0-9a-fA-F]{4}|[0-9a-fA-F]{6}|[0-9a-fA-F]{8})$/.exec(raw);
    if (!m) {
      fail(
        'INVALID_COLOR',
        `Invalid hex color "${input}".`,
        path,
        'Use "#rgb", "#rgba", "#rrggbb", "#rrggbbaa", 0xrrggbb, or [r, g, b, a?].',
      );
    }
    const hex = m[1];
    let r, g, b, a = 1;
    if (hex.length === 3 || hex.length === 4) {
      r = parseInt(hex[0] + hex[0], 16) / 255;
      g = parseInt(hex[1] + hex[1], 16) / 255;
      b = parseInt(hex[2] + hex[2], 16) / 255;
      if (hex.length === 4) a = parseInt(hex[3] + hex[3], 16) / 255;
    } else {
      r = parseInt(hex.slice(0, 2), 16) / 255;
      g = parseInt(hex.slice(2, 4), 16) / 255;
      b = parseInt(hex.slice(4, 6), 16) / 255;
      if (hex.length === 8) a = parseInt(hex.slice(6, 8), 16) / 255;
    }
    return [srgbToLinear(r), srgbToLinear(g), srgbToLinear(b), a];
  }
  if (typeof input === 'number' && Number.isInteger(input) && input >= 0 && input <= 0xffffff) {
    const r = ((input >> 16) & 0xff) / 255;
    const g = ((input >> 8) & 0xff) / 255;
    const b = (input & 0xff) / 255;
    return [srgbToLinear(r), srgbToLinear(g), srgbToLinear(b), 1];
  }
  if (Array.isArray(input) && (input.length === 3 || input.length === 4)) {
    if (!input.every(n => typeof n === 'number' && Number.isFinite(n) && n >= 0)) {
      fail('INVALID_COLOR', 'Color channels must be non-negative finite numbers.', path,
        'Pass [r, g, b] or [r, g, b, a] in 0..1 (or 0..255 sRGB).');
    }
    const scale = (input[0] > 1 || input[1] > 1 || input[2] > 1) ? 1 / 255 : 1;
    const r = srgbToLinear(input[0] * scale);
    const g = srgbToLinear(input[1] * scale);
    const b = srgbToLinear(input[2] * scale);
    let a = input.length === 4 ? input[3] : 1;
    if (a > 1 && scale !== 1) a *= scale;
    return [r, g, b, Math.max(0, Math.min(1, a))];
  }
  fail(
    'INVALID_COLOR',
    `Unsupported color value: ${JSON.stringify(input)}.`,
    path,
    'Use "#rrggbb", 0xrrggbb, or [r, g, b, a?].',
  );
}

function cloneMaterial(m) {
  return {
    name: m.name || '',
    base_color: [...m.base_color],
    metallic: m.metallic,
    roughness: m.roughness,
    emissive: [...m.emissive],
    normal_scale: m.normal_scale ?? 1,
    alpha_cutoff: m.alpha_cutoff ?? 0,
    blend: Boolean(m.blend),
    double_sided: Boolean(m.double_sided),
    unlit: Boolean(m.unlit),
  };
}

function normalizeMaterial(spec, base = null, path = 'material') {
  if (spec === undefined || spec === null) {
    return base ? cloneMaterial(base) : cloneMaterial(MATERIAL_PRESETS.matte);
  }
  if (typeof spec === 'string') {
    const trimmed = spec.trim();
    if (trimmed.startsWith('#')) {
      const m = base ? cloneMaterial(base) : cloneMaterial(MATERIAL_PRESETS.matte);
      m.base_color = parseColor(trimmed, path);
      return m;
    }
    const key = trimmed.toLowerCase();
    const preset = MATERIAL_PRESETS[key];
    if (!preset) {
      fail(
        'INVALID_MATERIAL',
        `Unknown material preset "${spec}".`,
        path,
        `Use one of: ${Object.keys(MATERIAL_PRESETS).join(', ')}, a hex color, or a material object.`,
      );
    }
    return cloneMaterial(preset);
  }
  if (typeof spec === 'number') {
    const m = base ? cloneMaterial(base) : cloneMaterial(MATERIAL_PRESETS.matte);
    m.base_color = parseColor(spec, path);
    return m;
  }
  if (typeof spec !== 'object' || Array.isArray(spec)) {
    fail('INVALID_MATERIAL', 'Material must be a preset name, color, or object.', path,
      'Pass e.g. "gold", "#ff6633", or { preset: "metal", color: "#88aaff", roughness: 0.3 }.');
  }

  let out;
  const presetName = spec.preset !== undefined ? String(spec.preset).toLowerCase() : null;
  if (presetName !== null) {
    const preset = MATERIAL_PRESETS[presetName];
    if (!preset) {
      fail(
        'INVALID_MATERIAL',
        `Unknown material preset "${spec.preset}".`,
        `${path}.preset`,
        `Use one of: ${Object.keys(MATERIAL_PRESETS).join(', ')}.`,
      );
    }
    out = cloneMaterial(preset);
  } else {
    out = base ? cloneMaterial(base) : cloneMaterial(MATERIAL_PRESETS.matte);
  }

  if (spec.name !== undefined) out.name = String(spec.name);
  if (spec.color !== undefined) {
    const c = parseColor(spec.color, `${path}.color`);
    out.base_color = c;
    if (presetName === 'emissive' && spec.emissive === undefined) {
      const k = spec.emissiveIntensity ?? 1.5;
      out.emissive = [c[0] * k, c[1] * k, c[2] * k];
    }
  }
  if (spec.base_color !== undefined) {
    if (!Array.isArray(spec.base_color) || spec.base_color.length !== 4 ||
        !spec.base_color.every(n => typeof n === 'number' && Number.isFinite(n))) {
      fail('INVALID_MATERIAL', 'base_color must be 4 finite linear floats.', `${path}.base_color`,
        'Use [r, g, b, a] linear floats or use "color" for sRGB input.');
    }
    out.base_color = [...spec.base_color];
  }
  if (spec.opacity !== undefined) {
    if (typeof spec.opacity !== 'number' || !Number.isFinite(spec.opacity) || spec.opacity < 0 || spec.opacity > 1) {
      fail('INVALID_MATERIAL', 'opacity must be a number in [0, 1].', `${path}.opacity`, 'Set opacity between 0 and 1.');
    }
    out.base_color[3] = spec.opacity;
    if (spec.opacity < 1 && spec.blend === undefined) out.blend = true;
  }
  if (spec.metallic !== undefined) {
    if (typeof spec.metallic !== 'number' || !Number.isFinite(spec.metallic) || spec.metallic < 0 || spec.metallic > 1) {
      fail('INVALID_MATERIAL', 'metallic must be in [0, 1].', `${path}.metallic`, 'Set metallic between 0 and 1.');
    }
    out.metallic = spec.metallic;
  }
  if (spec.roughness !== undefined) {
    if (typeof spec.roughness !== 'number' || !Number.isFinite(spec.roughness) || spec.roughness < 0 || spec.roughness > 1) {
      fail('INVALID_MATERIAL', 'roughness must be in [0, 1].', `${path}.roughness`, 'Set roughness between 0 and 1.');
    }
    out.roughness = spec.roughness;
  }
  if (spec.emissive !== undefined) {
    const mult = spec.emissiveIntensity ?? 1;
    if (typeof mult !== 'number' || !Number.isFinite(mult) || mult < 0) {
      fail('INVALID_MATERIAL', 'emissiveIntensity must be >= 0.', `${path}.emissiveIntensity`, 'Use a finite number >= 0.');
    }
    if (typeof spec.emissive === 'string' || typeof spec.emissive === 'number') {
      const c = parseColor(spec.emissive, `${path}.emissive`);
      out.emissive = [c[0] * mult, c[1] * mult, c[2] * mult];
    } else if (Array.isArray(spec.emissive) && spec.emissive.length === 3 &&
               spec.emissive.every(n => typeof n === 'number' && Number.isFinite(n) && n >= 0)) {
      out.emissive = [spec.emissive[0] * mult, spec.emissive[1] * mult, spec.emissive[2] * mult];
    } else {
      fail('INVALID_MATERIAL', 'Invalid emissive value.', `${path}.emissive`,
        'Use a hex color, 0xrrggbb, or [r, g, b] non-negative floats.');
    }
  } else if (spec.emissiveIntensity !== undefined && presetName !== 'emissive') {
    const mult = spec.emissiveIntensity;
    if (typeof mult !== 'number' || !Number.isFinite(mult) || mult < 0) {
      fail('INVALID_MATERIAL', 'emissiveIntensity must be >= 0.', `${path}.emissiveIntensity`, 'Use a finite number >= 0.');
    }
    out.emissive = [out.emissive[0] * mult, out.emissive[1] * mult, out.emissive[2] * mult];
  }
  const alphaCutoff = spec.alphaCutoff ?? spec.alpha_cutoff;
  if (alphaCutoff !== undefined) {
    if (typeof alphaCutoff !== 'number' || !Number.isFinite(alphaCutoff) || alphaCutoff < 0 || alphaCutoff > 1) {
      fail('INVALID_MATERIAL', 'alphaCutoff must be in [0, 1].', `${path}.alphaCutoff`, 'Set alphaCutoff between 0 and 1.');
    }
    out.alpha_cutoff = alphaCutoff;
  }
  if (spec.blend !== undefined) out.blend = Boolean(spec.blend);
  const doubleSided = spec.doubleSided ?? spec.double_sided;
  if (doubleSided !== undefined) out.double_sided = Boolean(doubleSided);
  if (spec.unlit !== undefined) out.unlit = Boolean(spec.unlit);
  const normalScale = spec.normalScale ?? spec.normal_scale;
  if (normalScale !== undefined) {
    if (typeof normalScale !== 'number' || !Number.isFinite(normalScale)) {
      fail('INVALID_MATERIAL', 'normalScale must be finite.', `${path}.normalScale`, 'Pass a finite number.');
    }
    out.normal_scale = normalScale;
  }
  return out;
}

// ---------------------------------------------------------------------------
// Vector, Quaternion & 4x4 Column-Major Matrix Math (zero dependencies)
// ---------------------------------------------------------------------------

function isFiniteNum(v) {
  return typeof v === 'number' && Number.isFinite(v);
}

function parseVec3(v, fallback, path) {
  if (v === undefined || v === null) return [...fallback];
  if (!Array.isArray(v) || v.length !== 3 || !v.every(isFiniteNum)) {
    fail('INVALID_VECTOR', `Expected [x, y, z] finite numbers at ${path}.`, path, 'Pass a 3-element numeric array [x, y, z].');
  }
  return [v[0], v[1], v[2]];
}

function parseScale(v, fallback, path) {
  if (v === undefined || v === null) return [...fallback];
  let out;
  if (isFiniteNum(v)) {
    out = [v, v, v];
  } else if (Array.isArray(v) && v.length === 3 && v.every(isFiniteNum)) {
    out = [v[0], v[1], v[2]];
  } else {
    fail('INVALID_SCALE', `Expected a non-zero number or [sx, sy, sz] at ${path}.`, path,
      'Pass a positive number like 1.5 or [1, 2, 1].');
  }
  if (Math.abs(out[0]) < EPS || Math.abs(out[1]) < EPS || Math.abs(out[2]) < EPS) {
    fail('INVALID_SCALE', `Scale cannot have zero components: [${out.join(', ')}].`, path,
      'Every scale axis must have magnitude >= 1e-6 to avoid a singular transform.');
  }
  return out;
}

function v3Sub(a, b) {
  return [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
}

function v3Add(a, b) {
  return [a[0] + b[0], a[1] + b[1], a[2] + b[2]];
}

function v3Scale(a, s) {
  return [a[0] * s, a[1] * s, a[2] * s];
}

function v3Dot(a, b) {
  return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}

function v3Cross(a, b) {
  return [
    a[1] * b[2] - a[2] * b[1],
    a[2] * b[0] - a[0] * b[2],
    a[0] * b[1] - a[1] * b[0],
  ];
}

function v3Len(a) {
  return Math.hypot(a[0], a[1], a[2]);
}

function v3Norm(a) {
  const len = Math.hypot(a[0], a[1], a[2]);
  return len > 1e-12 ? [a[0] / len, a[1] / len, a[2] / len] : [0, 0, 0];
}

// Quaternion XYZW from YXZ Euler angles in degrees: q = qy * qx * qz
function quatFromEulerYXZ(pitchDeg, yawDeg, rollDeg) {
  const hx = pitchDeg * DEG2RAD * 0.5;
  const hy = yawDeg * DEG2RAD * 0.5;
  const hz = rollDeg * DEG2RAD * 0.5;
  const sx = Math.sin(hx), cx = Math.cos(hx);
  const sy = Math.sin(hy), cy = Math.cos(hy);
  const sz = Math.sin(hz), cz = Math.cos(hz);
  return [
    cy * sx * cz + sy * cx * sz,
    sy * cx * cz - cy * sx * sz,
    cy * cx * sz - sy * sx * cz,
    cy * cx * cz + sy * sx * sz,
  ];
}

function quatMul(a, b) {
  const ax = a[0], ay = a[1], az = a[2], aw = a[3];
  const bx = b[0], by = b[1], bz = b[2], bw = b[3];
  const x = aw * bx + ax * bw + ay * bz - az * by;
  const y = aw * by - ax * bz + ay * bw + az * bx;
  const z = aw * bz + ax * by - ay * bx + az * bw;
  const w = aw * bw - ax * bx - ay * by - az * bz;
  const inv = 1 / Math.hypot(x, y, z, w);
  return [x * inv, y * inv, z * inv, w * inv];
}

function composeTRS(at, rotDeg, scale, lookAt = null, out = new Float32Array(16)) {
  const sx = scale[0], sy = scale[1], sz = scale[2];
  let r00, r01, r02, r10, r11, r12, r20, r21, r22;
  if (lookAt) {
    const fwd = v3Sub(lookAt, at);
    const len = v3Len(fwd);
    if (len < EPS) {
      fail('SINGULAR_TRANSFORM', 'lookAt target coincides with entity position.', 'lookAt',
        'Choose a lookAt target distinct from "at".');
    }
    const f = [fwd[0] / len, fwd[1] / len, fwd[2] / len];
    const refUp = Math.abs(f[1]) > 0.999 ? [0, 0, -1] : [0, 1, 0];
    const right = v3Norm(v3Cross(refUp, f));
    const up = v3Cross(f, right);
    // Entity +Z faces lookAt target; columns are right (+X), up (+Y), forward (+Z).
    r00 = right[0]; r10 = right[1]; r20 = right[2];
    r01 = up[0];    r11 = up[1];    r21 = up[2];
    r02 = f[0];     r12 = f[1];     r22 = f[2];
  } else {
    const [qx, qy, qz, qw] = quatFromEulerYXZ(rotDeg[0], rotDeg[1], rotDeg[2]);
    const xx = qx * qx, yy = qy * qy, zz = qz * qz;
    const xy = qx * qy, xz = qx * qz, yz = qy * qz;
    const wx = qw * qx, wy = qw * qy, wz = qw * qz;
    r00 = 1 - 2 * (yy + zz); r01 = 2 * (xy - wz);     r02 = 2 * (xz + wy);
    r10 = 2 * (xy + wz);     r11 = 1 - 2 * (xx + zz); r12 = 2 * (yz - wx);
    r20 = 2 * (xz - wy);     r21 = 2 * (yz + wx);     r22 = 1 - 2 * (xx + yy);
  }
  out[0] = r00 * sx; out[1] = r10 * sx; out[2] = r20 * sx; out[3] = 0;
  out[4] = r01 * sy; out[5] = r11 * sy; out[6] = r21 * sy; out[7] = 0;
  out[8] = r02 * sz; out[9] = r12 * sz; out[10] = r22 * sz; out[11] = 0;
  out[12] = at[0];   out[13] = at[1];   out[14] = at[2];   out[15] = 1;
  return out;
}

function mat4Mul(a, b, out = new Float32Array(16)) {
  for (let col = 0; col < 4; col++) {
    const b0 = b[col * 4], b1 = b[col * 4 + 1], b2 = b[col * 4 + 2], b3 = b[col * 4 + 3];
    out[col * 4]     = a[0] * b0 + a[4] * b1 + a[8] * b2 + a[12] * b3;
    out[col * 4 + 1] = a[1] * b0 + a[5] * b1 + a[9] * b2 + a[13] * b3;
    out[col * 4 + 2] = a[2] * b0 + a[6] * b1 + a[10] * b2 + a[14] * b3;
    out[col * 4 + 3] = a[3] * b0 + a[7] * b1 + a[11] * b2 + a[15] * b3;
  }
  return out;
}

function mat4Identity() {
  return new Float32Array([1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]);
}

function mat4RotY(rad) {
  const c = Math.cos(rad), s = Math.sin(rad);
  return new Float32Array([c, 0, -s, 0, 0, 1, 0, 0, s, 0, c, 0, 0, 0, 0, 1]);
}

// Right-handed look-at + perspective with WebGPU [0, 1] clip-space depth.
function buildCameraMatrices(eye, target, fovDeg, aspect, near, far) {
  const diff = v3Sub(target, eye);
  const dist = v3Len(diff);
  if (dist < EPS) {
    fail('CAMERA_DEGENERATE', 'Camera eye and target are identical.', 'camera',
      'Set eye and target to two distinct 3D positions.');
  }
  const f = [diff[0] / dist, diff[1] / dist, diff[2] / dist];
  const worldUp = Math.abs(f[1]) > 0.999 ? [0, 0, -1] : [0, 1, 0];
  const s = v3Norm(v3Cross(f, worldUp));
  const u = v3Cross(s, f);

  const view = new Float32Array([
    s[0], u[0], -f[0], 0,
    s[1], u[1], -f[1], 0,
    s[2], u[2], -f[2], 0,
    -v3Dot(s, eye), -v3Dot(u, eye), v3Dot(f, eye), 1,
  ]);
  const fovRad = Math.max(1, Math.min(175, fovDeg)) * DEG2RAD;
  const g = 1 / Math.tan(fovRad * 0.5);
  const k = far / (near - far);
  const proj = new Float32Array([
    g / Math.max(aspect, 1e-4), 0, 0, 0,
    0, g, 0, 0,
    0, 0, k, -1,
    0, 0, near * k, 0,
  ]);
  const vp = mat4Mul(proj, view);
  const view19 = new Float32Array(19);
  view19.set(vp, 0);
  view19[16] = eye[0];
  view19[17] = eye[1];
  view19[18] = eye[2];
  return { vp, view19, right: s, up: u, forward: f };
}

function transformAABB(localMin, localMax, m) {
  const cx = (localMin[0] + localMax[0]) * 0.5;
  const cy = (localMin[1] + localMax[1]) * 0.5;
  const cz = (localMin[2] + localMax[2]) * 0.5;
  const hx = (localMax[0] - localMin[0]) * 0.5;
  const hy = (localMax[1] - localMin[1]) * 0.5;
  const hz = (localMax[2] - localMin[2]) * 0.5;
  const wx = m[0] * cx + m[4] * cy + m[8] * cz + m[12];
  const wy = m[1] * cx + m[5] * cy + m[9] * cz + m[13];
  const wz = m[2] * cx + m[6] * cy + m[10] * cz + m[14];
  const ex = Math.abs(m[0]) * hx + Math.abs(m[4]) * hy + Math.abs(m[8]) * hz;
  const ey = Math.abs(m[1]) * hx + Math.abs(m[5]) * hy + Math.abs(m[9]) * hz;
  const ez = Math.abs(m[2]) * hx + Math.abs(m[6]) * hy + Math.abs(m[10]) * hz;
  return {
    min: [wx - ex, wy - ey, wz - ez],
    max: [wx + ex, wy + ey, wz + ez],
    center: [wx, wy, wz],
    half: [ex, ey, ez],
  };
}

// ---------------------------------------------------------------------------
// Procedural Primitive Builders (matching src/primitives.rs conventions)
// ---------------------------------------------------------------------------

function computeVertexBounds(vertices) {
  let minX = Infinity, minY = Infinity, minZ = Infinity;
  let maxX = -Infinity, maxY = -Infinity, maxZ = -Infinity;
  for (let i = 0; i < vertices.length; i += STRIDE) {
    const x = vertices[i], y = vertices[i + 1], z = vertices[i + 2];
    if (x < minX) minX = x; if (x > maxX) maxX = x;
    if (y < minY) minY = y; if (y > maxY) maxY = y;
    if (z < minZ) minZ = z; if (z > maxZ) maxZ = z;
  }
  return { localMin: [minX, minY, minZ], localMax: [maxX, maxY, maxZ] };
}

function finalizePrimitive(key, verts, idx) {
  const vertices = new Float32Array(verts);
  const indices = new Uint32Array(idx);
  const { localMin, localMax } = computeVertexBounds(vertices);
  return { key, vertices, indices, localMin, localMax, triangles: indices.length / 3 };
}

function pushVertex(out, px, py, pz, nx, ny, nz, u, v) {
  out.push(px, py, pz, nx, ny, nz, u, v, 1, 1, 1, 1);
}

function buildBox(w, h, d) {
  const hx = w * 0.5, hy = h * 0.5, hz = d * 0.5;
  const v = [], idx = [];
  const faces = [
    [[0, 0, 1],  [[-hx, -hy, hz], [hx, -hy, hz], [hx, hy, hz], [-hx, hy, hz]]],
    [[0, 0, -1], [[hx, -hy, -hz], [-hx, -hy, -hz], [-hx, hy, -hz], [hx, hy, -hz]]],
    [[1, 0, 0],  [[hx, -hy, hz], [hx, -hy, -hz], [hx, hy, -hz], [hx, hy, hz]]],
    [[-1, 0, 0], [[-hx, -hy, -hz], [-hx, -hy, hz], [-hx, hy, hz], [-hx, hy, -hz]]],
    [[0, 1, 0],  [[-hx, hy, hz], [hx, hy, hz], [hx, hy, -hz], [-hx, hy, -hz]]],
    [[0, -1, 0], [[-hx, -hy, -hz], [hx, -hy, -hz], [hx, -hy, hz], [-hx, -hy, hz]]],
  ];
  const uvs = [[0, 1], [1, 1], [1, 0], [0, 0]];
  for (const [n, pts] of faces) {
    const base = v.length / STRIDE;
    for (let i = 0; i < 4; i++) {
      pushVertex(v, pts[i][0], pts[i][1], pts[i][2], n[0], n[1], n[2], uvs[i][0], uvs[i][1]);
    }
    idx.push(base, base + 1, base + 2, base, base + 2, base + 3);
  }
  return finalizePrimitive(`box:${w},${h},${d}`, v, idx);
}

function buildPlane(width, depth) {
  const hw = width * 0.5, hd = depth * 0.5;
  const v = [];
  pushVertex(v, -hw, 0, hd,  0, 1, 0, 0, 1);
  pushVertex(v,  hw, 0, hd,  0, 1, 0, 1, 1);
  pushVertex(v,  hw, 0, -hd, 0, 1, 0, 1, 0);
  pushVertex(v, -hw, 0, -hd, 0, 1, 0, 0, 0);
  return finalizePrimitive(`plane:${width},${depth}`, v, [0, 1, 2, 0, 2, 3]);
}

function buildSphere(radius, segments, rings) {
  const v = [], idx = [];
  const stride = segments + 1;
  for (let iy = 0; iy <= rings; iy++) {
    const vCoord = iy / rings;
    const phi = vCoord * Math.PI;
    const sp = Math.sin(phi), cp = Math.cos(phi);
    for (let ix = 0; ix <= segments; ix++) {
      const uCoord = ix / segments;
      const theta = uCoord * Math.PI * 2;
      const nx = sp * Math.sin(theta);
      const ny = cp;
      const nz = sp * Math.cos(theta);
      pushVertex(v, radius * nx, radius * ny, radius * nz, nx, ny, nz, uCoord, vCoord);
    }
  }
  for (let iy = 0; iy < rings; iy++) {
    for (let ix = 0; ix < segments; ix++) {
      const a = iy * stride + ix;
      const b = (iy + 1) * stride + ix;
      const c = (iy + 1) * stride + ix + 1;
      const d = iy * stride + ix + 1;
      if (iy !== 0) idx.push(a, b, d);
      if (iy !== rings - 1) idx.push(b, c, d);
    }
  }
  return finalizePrimitive(`sphere:${radius},${segments},${rings}`, v, idx);
}

function buildCylinder(radiusTop, radiusBottom, height, segments) {
  const v = [], idx = [];
  const hy = height * 0.5;
  const slope = (radiusBottom - radiusTop) / height;
  const invLen = 1 / Math.hypot(1, slope);
  const ny = slope * invLen;
  const nr = invLen;
  const stride = segments + 1;

  const sideBase = 0;
  for (let row = 0; row < 2; row++) {
    const y = row === 0 ? hy : -hy;
    const r = row === 0 ? radiusTop : radiusBottom;
    for (let ix = 0; ix <= segments; ix++) {
      const u = ix / segments;
      const theta = u * Math.PI * 2;
      const st = Math.sin(theta), ct = Math.cos(theta);
      pushVertex(v, r * st, y, r * ct, nr * st, ny, nr * ct, u, row);
    }
  }
  for (let ix = 0; ix < segments; ix++) {
    const a = sideBase + ix;
    const b = sideBase + stride + ix;
    const c = sideBase + stride + ix + 1;
    const d = sideBase + ix + 1;
    if (radiusTop > 0) idx.push(a, b, d);
    if (radiusBottom > 0) idx.push(b, c, d);
  }
  if (radiusTop > 0) {
    const center = v.length / STRIDE;
    pushVertex(v, 0, hy, 0, 0, 1, 0, 0.5, 0.5);
    const ringStart = v.length / STRIDE;
    for (let ix = 0; ix <= segments; ix++) {
      const theta = (ix / segments) * Math.PI * 2;
      const st = Math.sin(theta), ct = Math.cos(theta);
      pushVertex(v, radiusTop * st, hy, radiusTop * ct, 0, 1, 0, 0.5 + 0.5 * st, 0.5 - 0.5 * ct);
    }
    for (let ix = 0; ix < segments; ix++) {
      idx.push(center, ringStart + ix, ringStart + ix + 1);
    }
  }
  if (radiusBottom > 0) {
    const center = v.length / STRIDE;
    pushVertex(v, 0, -hy, 0, 0, -1, 0, 0.5, 0.5);
    const ringStart = v.length / STRIDE;
    for (let ix = 0; ix <= segments; ix++) {
      const theta = (ix / segments) * Math.PI * 2;
      const st = Math.sin(theta), ct = Math.cos(theta);
      pushVertex(v, radiusBottom * st, -hy, radiusBottom * ct, 0, -1, 0, 0.5 + 0.5 * st, 0.5 + 0.5 * ct);
    }
    for (let ix = 0; ix < segments; ix++) {
      idx.push(center, ringStart + ix + 1, ringStart + ix);
    }
  }
  return finalizePrimitive(`cylinder:${radiusTop},${radiusBottom},${height},${segments}`, v, idx);
}

function buildCapsule(radius, height, segments) {
  const half = Math.max(0, height - 2 * radius) * 0.5;
  const halfRings = Math.max(4, Math.floor(segments / 4));
  const rings = [];
  for (let i = 0; i <= halfRings; i++) {
    const phi = (i / halfRings) * (Math.PI * 0.5);
    rings.push({ y: half + radius * Math.cos(phi), r: radius * Math.sin(phi), ny: Math.cos(phi), nr: Math.sin(phi) });
  }
  for (let i = 0; i <= halfRings; i++) {
    const phi = Math.PI * 0.5 + (i / halfRings) * (Math.PI * 0.5);
    rings.push({ y: -half + radius * Math.cos(phi), r: radius * Math.sin(phi), ny: Math.cos(phi), nr: Math.sin(phi) });
  }
  const v = [], idx = [];
  const stride = segments + 1;
  const rowCount = rings.length;
  for (let iy = 0; iy < rowCount; iy++) {
    const ring = rings[iy];
    const vCoord = iy / (rowCount - 1);
    for (let ix = 0; ix <= segments; ix++) {
      const uCoord = ix / segments;
      const theta = uCoord * Math.PI * 2;
      const st = Math.sin(theta), ct = Math.cos(theta);
      pushVertex(v, ring.r * st, ring.y, ring.r * ct, ring.nr * st, ring.ny, ring.nr * ct, uCoord, vCoord);
    }
  }
  for (let iy = 0; iy < rowCount - 1; iy++) {
    for (let ix = 0; ix < segments; ix++) {
      const a = iy * stride + ix;
      const b = (iy + 1) * stride + ix;
      const c = (iy + 1) * stride + ix + 1;
      const d = iy * stride + ix + 1;
      if (iy !== 0) idx.push(a, b, d);
      if (iy !== rowCount - 2) idx.push(b, c, d);
    }
  }
  return finalizePrimitive(`capsule:${radius},${height},${segments}`, v, idx);
}

function buildTorus(majorRadius, minorRadius, majorSegments, minorSegments) {
  const v = [], idx = [];
  const stride = minorSegments + 1;
  for (let iu = 0; iu <= majorSegments; iu++) {
    const uCoord = iu / majorSegments;
    const u = uCoord * Math.PI * 2;
    const su = Math.sin(u), cu = Math.cos(u);
    for (let iv = 0; iv <= minorSegments; iv++) {
      const vCoord = iv / minorSegments;
      const angle = vCoord * Math.PI * 2;
      const sv = Math.sin(angle), cv = Math.cos(angle);
      const nx = cv * su;
      const ny = sv;
      const nz = cv * cu;
      const rr = majorRadius + minorRadius * cv;
      pushVertex(v, rr * su, minorRadius * sv, rr * cu, nx, ny, nz, uCoord, vCoord);
    }
  }
  for (let iu = 0; iu < majorSegments; iu++) {
    for (let iv = 0; iv < minorSegments; iv++) {
      const a = iu * stride + iv;
      const b = (iu + 1) * stride + iv;
      const c = (iu + 1) * stride + iv + 1;
      const d = iu * stride + iv + 1;
      idx.push(a, b, c, a, c, d);
    }
  }
  return finalizePrimitive(`torus:${majorRadius},${minorRadius},${majorSegments},${minorSegments}`, v, idx);
}

function posFinite(val, fallback, path) {
  const n = val === undefined ? fallback : val;
  if (!isFiniteNum(n) || n <= 0) {
    fail('INVALID_SHAPE', `Expected positive finite number at ${path}.`, path, 'Use a number > 0.');
  }
  return n;
}

function nonNegFinite(val, fallback, path) {
  const n = val === undefined ? fallback : val;
  if (!isFiniteNum(n) || n < 0) {
    fail('INVALID_SHAPE', `Expected non-negative finite number at ${path}.`, path, 'Use a number >= 0.');
  }
  return n;
}

function segInt(val, fallback, minVal, path) {
  const n = val === undefined ? fallback : val;
  if (!Number.isInteger(n) || n < minVal || n > 256) {
    fail('INVALID_SHAPE', `Expected integer in [${minVal}, 256] at ${path}.`, path,
      `Use an integer between ${minVal} and 256.`);
  }
  return n;
}

function normalizeShape(input, path = 'shape') {
  if (typeof input === 'string') {
    const type = input.toLowerCase();
    if (!SHAPE_TYPES.has(type)) {
      fail('INVALID_SHAPE', `Unknown shape "${input}".`, path,
        `Use one of: ${[...SHAPE_TYPES].join(', ')}.`);
    }
    return normalizeShape({ type }, path);
  }
  if (!input || typeof input !== 'object' || Array.isArray(input)) {
    fail('INVALID_SHAPE', 'Shape must be a shape name or object.', path,
      `Use e.g. "box" or { type: "sphere", radius: 0.5 }.`);
  }
  // Support Rust serde externally tagged shapes like { Box: { size: [1,1,1] } }.
  let type = (input.type ?? input.kind)?.toLowerCase();
  let params = input;
  if (!type) {
    const keys = Object.keys(input);
    if (keys.length === 1 && SHAPE_TYPES.has(keys[0].toLowerCase())) {
      type = keys[0].toLowerCase();
      params = input[keys[0]] && typeof input[keys[0]] === 'object' ? input[keys[0]] : {};
    }
  }
  if (!type || !SHAPE_TYPES.has(type)) {
    fail('INVALID_SHAPE', `Invalid or missing shape type.`, path,
      `Set type to one of: ${[...SHAPE_TYPES].join(', ')}.`);
  }
  switch (type) {
    case 'box': {
      let size = [1, 1, 1];
      if (params.size !== undefined) {
        if (isFiniteNum(params.size)) size = [params.size, params.size, params.size];
        else if (Array.isArray(params.size) && params.size.length === 3) size = params.size;
        else fail('INVALID_SHAPE', 'box size must be a number or [w, h, d].', `${path}.size`, 'Pass e.g. [1, 2, 1].');
      } else {
        size = [
          params.width ?? 1,
          params.height ?? 1,
          params.depth ?? 1,
        ];
      }
      const w = posFinite(size[0], 1, `${path}.size[0]`);
      const h = posFinite(size[1], 1, `${path}.size[1]`);
      const d = posFinite(size[2], 1, `${path}.size[2]`);
      return { type: 'box', size: [w, h, d] };
    }
    case 'plane': {
      let width = params.width, depth = params.depth;
      if (params.size !== undefined) {
        if (isFiniteNum(params.size)) { width = params.size; depth = params.size; }
        else if (Array.isArray(params.size) && params.size.length === 2) { width = params.size[0]; depth = params.size[1]; }
        else fail('INVALID_SHAPE', 'plane size must be a number or [width, depth].', `${path}.size`, 'Pass e.g. [6, 6].');
      }
      return {
        type: 'plane',
        width: posFinite(width, 2, `${path}.width`),
        depth: posFinite(depth, 2, `${path}.depth`),
      };
    }
    case 'sphere':
      return {
        type: 'sphere',
        radius: posFinite(params.radius, 0.5, `${path}.radius`),
        segments: segInt(params.segments, 24, 3, `${path}.segments`),
        rings: segInt(params.rings, 16, 2, `${path}.rings`),
      };
    case 'cylinder': {
      const rt = nonNegFinite(params.radiusTop ?? params.radius_top ?? params.radius, 0.5, `${path}.radiusTop`);
      const rb = nonNegFinite(params.radiusBottom ?? params.radius_bottom ?? params.radius, 0.5, `${path}.radiusBottom`);
      if (rt === 0 && rb === 0) {
        fail('INVALID_SHAPE', 'Cylinder cannot have both radiusTop and radiusBottom equal to 0.', path,
          'Set at least one radius > 0.');
      }
      return {
        type: 'cylinder',
        radiusTop: rt,
        radiusBottom: rb,
        height: posFinite(params.height, 1, `${path}.height`),
        segments: segInt(params.segments, 24, 3, `${path}.segments`),
      };
    }
    case 'capsule':
      return {
        type: 'capsule',
        radius: posFinite(params.radius, 0.35, `${path}.radius`),
        height: nonNegFinite(params.height, 1.6, `${path}.height`),
        segments: segInt(params.segments, 24, 4, `${path}.segments`),
      };
    case 'torus':
      return {
        type: 'torus',
        majorRadius: posFinite(params.majorRadius ?? params.major_radius, 0.5, `${path}.majorRadius`),
        minorRadius: posFinite(params.minorRadius ?? params.minor_radius, 0.18, `${path}.minorRadius`),
        majorSegments: segInt(params.majorSegments ?? params.major_segments, 28, 3, `${path}.majorSegments`),
        minorSegments: segInt(params.minorSegments ?? params.minor_segments, 16, 3, `${path}.minorSegments`),
      };
    default:
      fail('INVALID_SHAPE', `Unknown shape "${type}".`, path);
  }
}

function buildPrimitiveMesh(shape) {
  switch (shape.type) {
    case 'box': return buildBox(shape.size[0], shape.size[1], shape.size[2]);
    case 'plane': return buildPlane(shape.width, shape.depth);
    case 'sphere': return buildSphere(shape.radius, shape.segments, shape.rings);
    case 'cylinder': return buildCylinder(shape.radiusTop, shape.radiusBottom, shape.height, shape.segments);
    case 'capsule': return buildCapsule(shape.radius, shape.height, shape.segments);
    case 'torus': return buildTorus(shape.majorRadius, shape.minorRadius, shape.majorSegments, shape.minorSegments);
    default: fail('INVALID_SHAPE', `Unsupported shape "${shape.type}".`);
  }
}

// ---------------------------------------------------------------------------
// Minimal GLB Parser (bounds & metadata) & Builder (primitives in World mode)
// ---------------------------------------------------------------------------

function inspectGlbBytes(bytes) {
  if (!(bytes instanceof Uint8Array) || bytes.byteLength < 20) {
    fail('INVALID_GLB', 'GLB data must be a valid binary glTF Uint8Array.', 'glb',
      'Pass a URL string, ArrayBuffer, or Uint8Array containing a .glb file.');
  }
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const magic = view.getUint32(0, true);
  const version = view.getUint32(4, true);
  if (magic !== 0x46546c67 || version !== 2) {
    fail('INVALID_GLB', 'Input is not a binary glTF 2.0 (.glb) file.', 'glb',
      'Ensure the file starts with the glTF 2.0 magic header.');
  }
  const jsonLen = view.getUint32(12, true);
  const jsonType = view.getUint32(16, true);
  if (jsonType !== 0x4e4f534a || 20 + jsonLen > bytes.byteLength) {
    fail('INVALID_GLB', 'Malformed GLB JSON chunk.', 'glb', 'Verify the .glb file is complete and uncorrupted.');
  }
  const jsonStr = new TextDecoder().decode(bytes.subarray(20, 20 + jsonLen));
  const doc = JSON.parse(jsonStr);
  const ext = doc.extensions || {};
  const frontYaw = (!ext.VRMC_vrm && ext.VRM) ? Math.PI : 0;

  const sceneIdx = doc.scene ?? 0;
  const sceneObj = (doc.scenes || [])[sceneIdx];
  const nodes = doc.nodes || [];
  const meshes = doc.meshes || [];
  const accessors = doc.accessors || [];

  const min = [Infinity, Infinity, Infinity];
  const max = [-Infinity, -Infinity, -Infinity];
  let triangles = 0;
  const usedMaterials = new Set();

  function nodeLocalMatrix(n) {
    if (Array.isArray(n.matrix) && n.matrix.length === 16) return Float32Array.from(n.matrix);
    const t = n.translation || [0, 0, 0];
    const r = n.rotation || [0, 0, 0, 1];
    const s = n.scale || [1, 1, 1];
    const qx = r[0], qy = r[1], qz = r[2], qw = r[3];
    const xx = qx * qx, yy = qy * qy, zz = qz * qz;
    const xy = qx * qy, xz = qx * qz, yz = qy * qz;
    const wx = qw * qx, wy = qw * qy, wz = qw * qz;
    return new Float32Array([
      (1 - 2 * (yy + zz)) * s[0], (2 * (xy + wz)) * s[0],     (2 * (xz - wy)) * s[0],     0,
      (2 * (xy - wz)) * s[1],     (1 - 2 * (xx + zz)) * s[1], (2 * (yz + wx)) * s[1],     0,
      (2 * (xz + wy)) * s[2],     (2 * (yz - wx)) * s[2],     (1 - 2 * (xx + yy)) * s[2], 0,
      t[0],                       t[1],                       t[2],                       1,
    ]);
  }

  const visited = new Set();
  function walk(nodeIdx, parentMat) {
    if (visited.has(nodeIdx) || !nodes[nodeIdx]) return;
    visited.add(nodeIdx);
    const node = nodes[nodeIdx];
    const world = mat4Mul(parentMat, nodeLocalMatrix(node));
    if (node.mesh !== undefined && meshes[node.mesh]) {
      for (const prim of meshes[node.mesh].primitives || []) {
        usedMaterials.add(prim.material ?? -1);
        const posAcc = prim.attributes ? accessors[prim.attributes.POSITION] : null;
        if (posAcc && Array.isArray(posAcc.min) && Array.isArray(posAcc.max)) {
          const b = transformAABB(posAcc.min, posAcc.max, world);
          for (let k = 0; k < 3; k++) {
            if (b.min[k] < min[k]) min[k] = b.min[k];
            if (b.max[k] > max[k]) max[k] = b.max[k];
          }
        }
        const idxAcc = prim.indices !== undefined ? accessors[prim.indices] : posAcc;
        if (idxAcc && Number.isInteger(idxAcc.count)) triangles += Math.floor(idxAcc.count / 3);
      }
    }
    for (const child of node.children || []) walk(child, world);
  }

  const rootMat = frontYaw !== 0 ? mat4RotY(frontYaw) : mat4Identity();
  for (const r of sceneObj?.nodes || []) walk(r, rootMat);
  if (!Number.isFinite(min[0])) {
    min[0] = min[1] = min[2] = -0.5;
    max[0] = max[1] = max[2] = 0.5;
  }

  const animNames = (doc.animations || []).map((a, i) => (a && a.name) ? String(a.name) : `clip_${i}`);
  return {
    localMin: min,
    localMax: max,
    frontYaw,
    triangles,
    materialCount: Math.max(1, usedMaterials.size),
    hasSkin: Array.isArray(doc.skins) && doc.skins.length > 0,
    animationCount: animNames.length,
    animationNames: animNames,
  };
}

function encodePrimitiveGlb(mesh, mat) {
  const vCount = mesh.vertices.length / STRIDE;
  const pos = new Float32Array(vCount * 3);
  const norm = new Float32Array(vCount * 3);
  const uv = new Float32Array(vCount * 2);
  for (let i = 0; i < vCount; i++) {
    const o = i * STRIDE;
    pos[i * 3] = mesh.vertices[o];
    pos[i * 3 + 1] = mesh.vertices[o + 1];
    pos[i * 3 + 2] = mesh.vertices[o + 2];
    norm[i * 3] = mesh.vertices[o + 3];
    norm[i * 3 + 1] = mesh.vertices[o + 4];
    norm[i * 3 + 2] = mesh.vertices[o + 5];
    uv[i * 2] = mesh.vertices[o + 6];
    uv[i * 2 + 1] = mesh.vertices[o + 7];
  }
  const idx = mesh.indices;
  const posBytes = new Uint8Array(pos.buffer);
  const normBytes = new Uint8Array(norm.buffer);
  const uvBytes = new Uint8Array(uv.buffer);
  const idxBytes = new Uint8Array(idx.buffer, idx.byteOffset, idx.byteLength);
  const binLen = posBytes.byteLength + normBytes.byteLength + uvBytes.byteLength + idxBytes.byteLength;
  const binPad = (4 - (binLen % 4)) % 4;
  const totalBin = binLen + binPad;

  const extensionsUsed = [];
  const matExt = {};
  if (mat.unlit) {
    extensionsUsed.push('KHR_materials_unlit');
    matExt.KHR_materials_unlit = {};
  }
  const maxEm = Math.max(mat.emissive[0], mat.emissive[1], mat.emissive[2]);
  let emissiveFactor = [...mat.emissive];
  if (maxEm > 1) {
    extensionsUsed.push('KHR_materials_emissive_strength');
    matExt.KHR_materials_emissive_strength = { emissiveStrength: maxEm };
    emissiveFactor = [mat.emissive[0] / maxEm, mat.emissive[1] / maxEm, mat.emissive[2] / maxEm];
  }

  const gltfMat = {
    name: mat.name || '',
    pbrMetallicRoughness: {
      baseColorFactor: [...mat.base_color],
      metallicFactor: mat.metallic,
      roughnessFactor: mat.roughness,
    },
    doubleSided: mat.double_sided,
    emissiveFactor,
  };
  if (mat.blend) gltfMat.alphaMode = 'BLEND';
  else if (mat.alpha_cutoff > 0) {
    gltfMat.alphaMode = 'MASK';
    gltfMat.alphaCutoff = mat.alpha_cutoff;
  }
  if (Object.keys(matExt).length) gltfMat.extensions = matExt;

  const off0 = 0;
  const off1 = posBytes.byteLength;
  const off2 = off1 + normBytes.byteLength;
  const off3 = off2 + uvBytes.byteLength;

  const doc = {
    asset: { version: '2.0' },
    ...(extensionsUsed.length ? { extensionsUsed } : {}),
    buffers: [{ byteLength: totalBin }],
    bufferViews: [
      { buffer: 0, byteOffset: off0, byteLength: posBytes.byteLength },
      { buffer: 0, byteOffset: off1, byteLength: normBytes.byteLength },
      { buffer: 0, byteOffset: off2, byteLength: uvBytes.byteLength },
      { buffer: 0, byteOffset: off3, byteLength: idxBytes.byteLength },
    ],
    accessors: [
      { bufferView: 0, componentType: 5126, count: vCount, type: 'VEC3', min: mesh.localMin, max: mesh.localMax },
      { bufferView: 1, componentType: 5126, count: vCount, type: 'VEC3' },
      { bufferView: 2, componentType: 5126, count: vCount, type: 'VEC2' },
      { bufferView: 3, componentType: 5125, count: idx.length, type: 'SCALAR' },
    ],
    materials: [gltfMat],
    meshes: [{ primitives: [{ attributes: { POSITION: 0, NORMAL: 1, TEXCOORD_0: 2 }, indices: 3, material: 0 }] }],
    nodes: [{ mesh: 0 }],
    scenes: [{ nodes: [0] }],
    scene: 0,
  };

  const jsonRaw = new TextEncoder().encode(JSON.stringify(doc));
  const jsonPad = (4 - (jsonRaw.byteLength % 4)) % 4;
  const totalJson = jsonRaw.byteLength + jsonPad;
  const totalLen = 12 + 8 + totalJson + 8 + totalBin;
  const out = new Uint8Array(totalLen);
  const dv = new DataView(out.buffer);
  dv.setUint32(0, 0x46546c67, true);
  dv.setUint32(4, 2, true);
  dv.setUint32(8, totalLen, true);
  dv.setUint32(12, totalJson, true);
  dv.setUint32(16, 0x4e4f534a, true);
  out.set(jsonRaw, 20);
  out.fill(0x20, 20 + jsonRaw.byteLength, 20 + totalJson);
  const binHeader = 20 + totalJson;
  dv.setUint32(binHeader, totalBin, true);
  dv.setUint32(binHeader + 4, 0x004e4942, true);
  const binStart = binHeader + 8;
  out.set(posBytes, binStart + off0);
  out.set(normBytes, binStart + off1);
  out.set(uvBytes, binStart + off2);
  out.set(idxBytes, binStart + off3);
  return out;
}

// ---------------------------------------------------------------------------
// Spatial Projection & Diagnostic Helpers
// ---------------------------------------------------------------------------

function round2(n) { return Math.round(n * 100) / 100; }
function round4(n) { return Math.round(n * 10000) / 10000; }

const BOX_EDGES = [
  [0, 1], [1, 3], [3, 2], [2, 0],
  [4, 5], [5, 7], [7, 6], [6, 4],
  [0, 4], [1, 5], [2, 6], [3, 7],
];

function projectWorldBox(wMin, wMax, vp, eye, forward, near) {
  const corners = [
    [wMin[0], wMin[1], wMin[2]],
    [wMax[0], wMin[1], wMin[2]],
    [wMin[0], wMax[1], wMin[2]],
    [wMax[0], wMax[1], wMin[2]],
    [wMin[0], wMin[1], wMax[2]],
    [wMax[0], wMin[1], wMax[2]],
    [wMin[0], wMax[1], wMax[2]],
    [wMax[0], wMax[1], wMax[2]],
  ];
  const depths = corners.map(p => v3Dot(v3Sub(p, eye), forward));
  const clipPlane = Math.max(near, 1e-4);
  let anyInFront = false;
  let anyBehind = false;
  const samplePoints = [];

  for (let i = 0; i < 8; i++) {
    if (depths[i] > clipPlane) {
      anyInFront = true;
      samplePoints.push(corners[i]);
    } else {
      anyBehind = true;
    }
  }
  if (!anyInFront) {
    return { screenBox: null, coveragePct: 0, inView: false, clipped: false, behindCamera: true };
  }
  if (anyBehind) {
    for (const [ia, ib] of BOX_EDGES) {
      const da = depths[ia], db = depths[ib];
      if ((da > clipPlane) !== (db > clipPlane)) {
        const t = (clipPlane - da) / (db - da);
        const a = corners[ia], b = corners[ib];
        samplePoints.push([
          a[0] + (b[0] - a[0]) * t,
          a[1] + (b[1] - a[1]) * t,
          a[2] + (b[2] - a[2]) * t,
        ]);
      }
    }
  }

  let u0 = Infinity, v0 = Infinity, u1 = -Infinity, v1 = -Infinity;
  for (const p of samplePoints) {
    const cx = vp[0] * p[0] + vp[4] * p[1] + vp[8] * p[2] + vp[12];
    const cy = vp[1] * p[0] + vp[5] * p[1] + vp[9] * p[2] + vp[13];
    const cw = vp[3] * p[0] + vp[7] * p[1] + vp[11] * p[2] + vp[15];
    if (cw <= 1e-6) continue;
    const u = (cx / cw + 1) * 0.5;
    const v = (1 - cy / cw) * 0.5;
    if (u < u0) u0 = u; if (u > u1) u1 = u;
    if (v < v0) v0 = v; if (v > v1) v1 = v;
  }

  if (!Number.isFinite(u0)) {
    return { screenBox: null, coveragePct: 0, inView: false, clipped: false, behindCamera: true };
  }
  const inView = u1 > 0 && u0 < 1 && v1 > 0 && v0 < 1;
  const clipped = inView && (u0 < 0 || u1 > 1 || v0 < 0 || v1 > 1 || anyBehind);
  if (!inView) {
    return { screenBox: null, coveragePct: 0, inView: false, clipped: false, behindCamera: false };
  }
  const cu0 = Math.max(0, Math.min(1, u0));
  const cv0 = Math.max(0, Math.min(1, v0));
  const cu1 = Math.max(0, Math.min(1, u1));
  const cv1 = Math.max(0, Math.min(1, v1));
  const coveragePct = round2(Math.max(0, cu1 - cu0) * Math.max(0, cv1 - cv0) * 100);
  return {
    screenBox: [round4(cu0), round4(cv0), round4(cu1), round4(cv1)],
    coveragePct,
    inView: true,
    clipped,
    behindCamera: false,
  };
}

function pointInsideBox(p, min, max) {
  const dx = max[0] - min[0], dy = max[1] - min[1], dz = max[2] - min[2];
  if (dx < 1e-4 || dy < 1e-4 || dz < 1e-4) return false;
  return p[0] > min[0] && p[0] < max[0] &&
         p[1] > min[1] && p[1] < max[1] &&
         p[2] > min[2] && p[2] < max[2];
}

function resolveLight(input, path = 'light') {
  if (typeof input === 'number' && Number.isInteger(input) && input >= 0 && input <= 3) return input;
  if (typeof input === 'string') {
    const idx = LIGHT_PRESETS[input.trim().toLowerCase()];
    if (idx !== undefined) return idx;
  }
  fail(
    'INVALID_LIGHT',
    `Unknown light preset "${input}".`,
    path,
    `Use one of: ${LIGHT_NAMES.join(', ')} (or 0..3).`,
  );
}

// ---------------------------------------------------------------------------
// Stage Class
// ---------------------------------------------------------------------------

export class Stage {
  constructor(canvas, viewer, pkg, options = {}) {
    this.canvas = canvas;
    this.viewer = viewer;
    this._pkg = pkg;
    this._maxDpr = options.maxDpr ?? 2;
    this._entities = [];
    this._byId = new Map();
    this._idSeq = 1;
    this._light = 0;
    this._wireframe = false;
    this._camera = {
      eye: [2.2, 1.5, 3.6],
      target: [0, 0, 0],
      fovDeg: 38,
      near: 0.05,
      far: 200,
      auto: true,
      preset: 'auto',
    };
    this._mode = 'empty'; // 'empty' | 'streams' | 'world'
    this._matrices = new Float32Array(0);
    this._hasContent = false;
    this._seconds = 0;
    this._rafId = 0;
    this._lastNow = 0;
    this._disposed = false;
    this._resizeObserver = null;
    this._cleanups = [];
    this._readbackCanvas = null;
    this._readbackCtx = null;

    if (options.autoResize !== false) this._attachResize();
    if (options.controls) this._attachControls(options.controls);
  }

  /**
   * One-call Stage initialization.
   * Resolves canvas, initializes Komyo WASM, creates Viewer, attaches HiDPI ResizeObserver,
   * loads initial SceneSpec, auto-frames camera if none specified, and renders first frame.
   */
  static async boot(canvasOrSelector, spec = {}, options = {}) {
    const canvas = typeof canvasOrSelector === 'string'
      ? document.querySelector(canvasOrSelector)
      : canvasOrSelector;
    if (!canvas || typeof canvas.getContext !== 'function') {
      fail('INVALID_CANVAS', 'Could not resolve target HTMLCanvasElement.', 'canvas',
        'Pass a valid <canvas> element or CSS selector matching one.');
    }

    let pkg = options.pkg;
    if (!pkg) {
      const pkgUrl = options.pkgUrl || new URL('./pkg/komyo.js', import.meta.url).href;
      pkg = await import(pkgUrl);
    }
    if (!options.skipInit && typeof pkg.default === 'function') {
      await pkg.default(options.wasmUrl);
    }

    const maxDpr = options.maxDpr ?? 2;
    Stage._syncCanvasSize(canvas, maxDpr);
    const viewer = await pkg.Viewer.create(canvas);
    viewer.resize(canvas.width, canvas.height);

    const stage = new Stage(canvas, viewer, pkg, options);
    try {
      await stage._loadSpec(spec);
      if (options.autoRender !== false && stage._hasContent) {
        stage.render(0);
      }
    } catch (err) {
      stage.dispose();
      throw err;
    }
    return stage;
  }

  static _syncCanvasSize(canvas, maxDpr = 2) {
    const cw = canvas.clientWidth;
    const ch = canvas.clientHeight;
    let w, h;
    if (cw > 0 && ch > 0) {
      const dpr = Math.min(globalThis.devicePixelRatio || 1, maxDpr, 4096 / Math.max(cw, ch));
      w = Math.max(1, Math.round(cw * dpr));
      h = Math.max(1, Math.round(ch * dpr));
    } else {
      w = Math.max(1, Math.min(4096, canvas.width || 640));
      h = Math.max(1, Math.min(4096, canvas.height || 480));
    }
    if (canvas.width !== w || canvas.height !== h) {
      canvas.width = w;
      canvas.height = h;
      return true;
    }
    return false;
  }

  _assertAlive() {
    if (this._disposed) {
      fail('DISPOSED', 'Stage has been disposed.', '$', 'Create a new Stage via Stage.boot(...).');
    }
  }

  _attachResize() {
    const onResize = () => {
      if (this._disposed) return;
      if (Stage._syncCanvasSize(this.canvas, this._maxDpr)) {
        this.viewer.resize(this.canvas.width, this.canvas.height);
        if (this._camera.auto && this._hasContent) {
          this._applyCameraPreset(this._camera.preset || 'auto');
        }
        if (this._hasContent && !this._rafId) this.render();
      }
    };
    if (typeof ResizeObserver === 'function') {
      this._resizeObserver = new ResizeObserver(onResize);
      this._resizeObserver.observe(this.canvas);
    }
    if (typeof globalThis.addEventListener === 'function') {
      globalThis.addEventListener('resize', onResize);
      this._cleanups.push(() => globalThis.removeEventListener('resize', onResize));
    }
  }

  _attachControls(cfg) {
    const opts = typeof cfg === 'object' ? cfg : {};
    const allowOrbit = opts.orbit !== false;
    const allowPan = opts.pan !== false;
    const allowZoom = opts.zoom !== false;
    const pointers = new Map();
    let mode = null;

    const getOrbit = () => {
      const off = v3Sub(this._camera.eye, this._camera.target);
      const dist = Math.max(0.01, v3Len(off));
      const pitch = Math.asin(Math.max(-0.999, Math.min(0.999, off[1] / dist)));
      const yaw = Math.atan2(off[0], off[2]);
      return { yaw, pitch, dist };
    };

    const setOrbit = (yaw, pitch, dist) => {
      const p = Math.max(-88 * DEG2RAD, Math.min(88 * DEG2RAD, pitch));
      const d = Math.max(0.05, Math.min(500, dist));
      const cp = Math.cos(p);
      this._camera.eye = [
        this._camera.target[0] + Math.sin(yaw) * cp * d,
        this._camera.target[1] + Math.sin(p) * d,
        this._camera.target[2] + Math.cos(yaw) * cp * d,
      ];
      this._camera.auto = false;
      this._updateNearFar();
      if (this._hasContent && !this._rafId) this.render();
    };

    const span = () => {
      const [a, b] = pointers.values();
      return Math.max(1, Math.hypot(a.clientX - b.clientX, a.clientY - b.clientY));
    };

    const onDown = e => {
      if (this._disposed || pointers.size >= 2) return;
      if (e.button === 2 || e.button === 1 || (e.button === 0 && e.shiftKey)) {
        if (!allowPan) return;
        mode = 'pan';
      } else if (e.button === 0) {
        if (!allowOrbit) return;
        mode = 'orbit';
      } else {
        return;
      }
      this.canvas.setPointerCapture?.(e.pointerId);
      pointers.set(e.pointerId, e);
    };

    const onMove = e => {
      const prev = pointers.get(e.pointerId);
      if (!prev || this._disposed) return;
      const prevSpan = pointers.size === 2 ? span() : 0;
      pointers.set(e.pointerId, e);
      if (prevSpan && allowZoom) {
        const { yaw, pitch, dist } = getOrbit();
        setOrbit(yaw, pitch, dist * (prevSpan / span()));
        return;
      }
      const dx = e.clientX - prev.clientX;
      const dy = e.clientY - prev.clientY;
      const minDim = Math.max(1, Math.min(this.canvas.clientWidth || this.canvas.width, this.canvas.clientHeight || this.canvas.height));
      if (mode === 'orbit') {
        const { yaw, pitch, dist } = getOrbit();
        const k = 3.5 / minDim;
        setOrbit(yaw - dx * k, pitch + dy * k, dist);
      } else if (mode === 'pan') {
        const { right, up } = buildCameraMatrices(
          this._camera.eye, this._camera.target, this._camera.fovDeg, this._aspect(), this._camera.near, this._camera.far,
        );
        const dist = Math.max(0.05, v3Len(v3Sub(this._camera.eye, this._camera.target)));
        const k = (2 * dist * Math.tan(this._camera.fovDeg * DEG2RAD * 0.5)) / minDim;
        const shift = v3Add(v3Scale(right, -dx * k), v3Scale(up, dy * k));
        this._camera.eye = v3Add(this._camera.eye, shift);
        this._camera.target = v3Add(this._camera.target, shift);
        this._camera.auto = false;
        this._updateNearFar();
        if (this._hasContent && !this._rafId) this.render();
      }
    };

    const onUp = e => {
      pointers.delete(e.pointerId);
      if (!pointers.size) mode = null;
    };

    const onWheel = e => {
      if (!allowZoom || this._disposed) return;
      e.preventDefault();
      const units = e.deltaMode === 1 ? 16 : e.deltaMode === 2 ? (this.canvas.clientHeight || 480) : 1;
      const factor = Math.exp(e.deltaY * units * (e.ctrlKey ? 0.008 : 0.0015));
      const { yaw, pitch, dist } = getOrbit();
      setOrbit(yaw, pitch, dist * factor);
    };

    const onContext = e => { if (allowPan) e.preventDefault(); };
    const onDblClick = () => {
      if (this._disposed || !this._hasContent) return;
      this.camera({ preset: 'auto' });
      if (!this._rafId) this.render();
    };

    this.canvas.addEventListener('pointerdown', onDown);
    this.canvas.addEventListener('pointermove', onMove);
    this.canvas.addEventListener('pointerup', onUp);
    this.canvas.addEventListener('pointercancel', onUp);
    this.canvas.addEventListener('lostpointercapture', onUp);
    this.canvas.addEventListener('wheel', onWheel, { passive: false });
    this.canvas.addEventListener('contextmenu', onContext);
    this.canvas.addEventListener('dblclick', onDblClick);

    this._cleanups.push(() => {
      this.canvas.removeEventListener('pointerdown', onDown);
      this.canvas.removeEventListener('pointermove', onMove);
      this.canvas.removeEventListener('pointerup', onUp);
      this.canvas.removeEventListener('pointercancel', onUp);
      this.canvas.removeEventListener('lostpointercapture', onUp);
      this.canvas.removeEventListener('wheel', onWheel);
      this.canvas.removeEventListener('contextmenu', onContext);
      this.canvas.removeEventListener('dblclick', onDblClick);
    });
  }

  async _loadSpec(spec) {
    if (!spec || typeof spec !== 'object') return;
    if (spec.light !== undefined) this._light = resolveLight(spec.light, 'spec.light');
    if (spec.wireframe !== undefined) this._wireframe = Boolean(spec.wireframe);

    const list = Array.isArray(spec.entities) ? spec.entities : [];
    for (let i = 0; i < list.length; i++) {
      const item = list[i];
      if (!item || typeof item !== 'object') {
        fail('INVALID_ENTITY', `Entity at index ${i} must be an object.`, `spec.entities[${i}]`,
          'Provide { id, shape, ... } or { id, glb, ... }.');
      }
      if (item.glb !== undefined) {
        await this._addGlbInternal(item.glb, item, false, `spec.entities[${i}]`);
      } else {
        this._addPrimitiveInternal(item, false, `spec.entities[${i}]`);
      }
    }
    if (this._entities.length > 0) this._rebuildGpu();

    if (spec.camera !== undefined) {
      this.camera(spec.camera);
    } else if (this._entities.length > 0) {
      this._applyCameraPreset('auto');
    }
  }

  _aspect() {
    return (this.canvas.width || 640) / Math.max(1, this.canvas.height || 480);
  }

  _nextId(prefix = 'entity') {
    let id = `${prefix}_${this._idSeq++}`;
    while (this._byId.has(id)) id = `${prefix}_${this._idSeq++}`;
    return id;
  }

  _entityWorldBounds(ent) {
    return transformAABB(ent.localMin, ent.localMax, ent.matrix);
  }

  _sceneWorldBounds() {
    if (!this._entities.length) {
      return { min: [-0.5, -0.5, -0.5], max: [0.5, 0.5, 0.5], center: [0, 0, 0], half: [0.5, 0.5, 0.5] };
    }
    const min = [Infinity, Infinity, Infinity];
    const max = [-Infinity, -Infinity, -Infinity];
    for (const ent of this._entities) {
      const b = this._entityWorldBounds(ent);
      for (let k = 0; k < 3; k++) {
        if (b.min[k] < min[k]) min[k] = b.min[k];
        if (b.max[k] > max[k]) max[k] = b.max[k];
      }
    }
    return {
      min,
      max,
      center: [(min[0] + max[0]) * 0.5, (min[1] + max[1]) * 0.5, (min[2] + max[2]) * 0.5],
      half: [(max[0] - min[0]) * 0.5, (max[1] - min[1]) * 0.5, (max[2] - min[2]) * 0.5],
    };
  }

  _updateNearFar() {
    const sb = this._sceneWorldBounds();
    const sceneRadius = Math.max(v3Len(sb.half), 0.1);
    const camDist = Math.max(v3Len(v3Sub(this._camera.eye, sb.center)), 0.1);
    const targetDist = Math.max(v3Len(v3Sub(this._camera.eye, this._camera.target)), 0.05);
    this._camera.near = Math.max(0.01, Math.min(targetDist * 0.05, Math.max(0.01, (camDist - sceneRadius * 1.4) * 0.15)));
    this._camera.far = Math.max(camDist + sceneRadius * 4, targetDist * 20, 100);
  }

  _frameBounds(bounds, { fill = 0.72, yawDeg = 25, pitchDeg = 18, fovDeg } = {}) {
    if (fovDeg !== undefined) {
      if (!isFiniteNum(fovDeg) || fovDeg < 1 || fovDeg > 175) {
        fail('INVALID_CAMERA', 'fovDeg must be in [1, 175].', 'camera.fovDeg', 'Use e.g. 38 or 45.');
      }
      this._camera.fovDeg = fovDeg;
    }
    const clampedFill = Math.max(0.1, Math.min(0.95, fill));
    const yaw = yawDeg * DEG2RAD;
    const pitch = Math.max(-88, Math.min(88, pitchDeg)) * DEG2RAD;
    const dir = [
      Math.sin(yaw) * Math.cos(pitch),
      Math.sin(pitch),
      Math.cos(yaw) * Math.cos(pitch),
    ];
    const forward = [-dir[0], -dir[1], -dir[2]];
    const worldUp = Math.abs(forward[1]) > 0.999 ? [0, 0, -1] : [0, 1, 0];
    const right = v3Norm(v3Cross(forward, worldUp));
    const up = v3Cross(right, forward);

    const h = bounds.half;
    const radius = Math.max(v3Len(h), 0.01);
    const halfRight = Math.abs(right[0]) * h[0] + Math.abs(right[1]) * h[1] + Math.abs(right[2]) * h[2];
    const halfUp = Math.abs(up[0]) * h[0] + Math.abs(up[1]) * h[1] + Math.abs(up[2]) * h[2];
    const halfDepth = Math.abs(forward[0]) * h[0] + Math.abs(forward[1]) * h[1] + Math.abs(forward[2]) * h[2];

    const tanY = Math.tan(this._camera.fovDeg * DEG2RAD * 0.5);
    const tanX = tanY * this._aspect();
    const distV = halfUp / (clampedFill * tanY) + halfDepth;
    const distH = halfRight / (clampedFill * tanX) + halfDepth;
    const dist = Math.max(distV, distH, radius * 1.15, 0.25);

    this._camera.target = [...bounds.center];
    this._camera.eye = v3Add(bounds.center, v3Scale(dir, dist));
    this._updateNearFar();
  }

  _applyCameraPreset(presetName, overrides = {}) {
    const key = String(presetName).toLowerCase();
    const preset = CAMERA_PRESETS[key];
    if (!preset) {
      fail('INVALID_CAMERA', `Unknown camera preset "${presetName}".`, 'camera.preset',
        `Use one of: ${Object.keys(CAMERA_PRESETS).join(', ')}.`);
    }
    this._frameBounds(this._sceneWorldBounds(), {
      yawDeg: overrides.yawDeg ?? preset.yawDeg,
      pitchDeg: overrides.pitchDeg ?? preset.pitchDeg,
      fill: overrides.fill ?? preset.fill,
      fovDeg: overrides.fovDeg,
    });
    this._camera.preset = key;
    this._camera.auto = key === 'auto';
  }

  // -------------------------------------------------------------------------
  // GPU Upload / Mount Management
  // -------------------------------------------------------------------------

  _rebuildGpu() {
    if (this._entities.length === 0) {
      this._mode = 'empty';
      this._hasContent = false;
      this._matrices = new Float32Array(0);
      return;
    }

    const hasGlb = this._entities.some(e => e.kind === 'glb');
    if (!hasGlb) {
      this._uploadStreams();
    } else {
      this._mountWorld();
    }
    this._hasContent = true;
  }

  _uploadStreams() {
    const geomMap = new Map();
    const geomParts = [];
    const layout = { geometries: [], materials: [], textures: [], instances: [] };
    let totalFloats = 0;
    let totalIndices = 0;

    for (let i = 0; i < this._entities.length; i++) {
      const ent = this._entities[i];
      let gIdx = geomMap.get(ent.mesh.key);
      if (gIdx === undefined) {
        gIdx = layout.geometries.length;
        geomMap.set(ent.mesh.key, gIdx);
        geomParts.push(ent.mesh);
        layout.geometries.push({
          vertex_count: ent.mesh.vertices.length / STRIDE,
          index_count: ent.mesh.indices.length,
        });
        totalFloats += ent.mesh.vertices.length;
        totalIndices += ent.mesh.indices.length;
      }
      const mIdx = layout.materials.length;
      layout.materials.push(ent.material);
      ent.materialIndex = mIdx;
      ent.instanceIndex = i;
      ent.actorId = -1;
      layout.instances.push({ geometry: gIdx, material: mIdx });
    }

    const vertices = new Float32Array(totalFloats);
    const indices = new Uint32Array(totalIndices);
    let vOff = 0, iOff = 0;
    for (const part of geomParts) {
      vertices.set(part.vertices, vOff);
      indices.set(part.indices, iOff);
      vOff += part.vertices.length;
      iOff += part.indices.length;
    }

    const matrices = new Float32Array(this._entities.length * 16);
    for (let i = 0; i < this._entities.length; i++) {
      matrices.set(this._entities[i].matrix, i * 16);
    }

    this.viewer.upload(JSON.stringify(layout), vertices, indices, new Uint8Array(0), matrices);
    this._matrices = matrices;
    this._mode = 'streams';
  }

  _mountWorld() {
    const world = new this._pkg.World();
    let materialCursor = 0;
    const primitives = this._entities.filter(e => e.kind === 'primitive');
    const glbs = this._entities.filter(e => e.kind === 'glb');

    // Mount primitives first so each primitive has a deterministic 1-to-1 material index.
    for (const ent of primitives) {
      const glbBytes = encodePrimitiveGlb(ent.mesh, ent.material);
      ent.actorId = world.addGlb(glbBytes, ent.matrix, false);
      ent.materialIndex = materialCursor;
      materialCursor += 1;
    }

    for (const ent of glbs) {
      ent.actorId = world.addGlb(ent.bytes, ent.matrix, ent.animated);
      ent.materialIndex = materialCursor;
      materialCursor += ent.materialCount;
      if (ent.animated) {
        const info = JSON.parse(world.rigInfo(ent.actorId));
        if (!ent.rig) {
          ent.rig = {
            names: info.names || [],
            rotations: Float32Array.from(info.rotations || []),
            humanoid: info.humanoid || {},
          };
          ent.pose = new Float32Array(ent.rig.rotations);
        }
      }
    }

    this.viewer.mount(world);
    for (const ent of glbs) {
      if (ent.animated && ent.pose) {
        this.viewer.poseActor(ent.actorId, ent.pose);
      }
    }
    this._mode = 'world';
  }

  // -------------------------------------------------------------------------
  // Public Scene Authoring API
  // -------------------------------------------------------------------------

  _addPrimitiveInternal(spec, syncGpu = true, path = 'entity') {
    this._assertAlive();
    if (!spec || typeof spec !== 'object') {
      fail('INVALID_ENTITY', 'Entity specification must be an object.', path,
        'Pass { id?, shape, at?, rotDeg?, scale?, lookAt?, material? }.');
    }
    const shape = normalizeShape(spec.shape ?? 'box', `${path}.shape`);
    const id = spec.id !== undefined ? String(spec.id) : this._nextId(shape.type);
    if (!id.length) fail('INVALID_ID', 'Entity id must be non-empty.', `${path}.id`, 'Provide a non-empty string id.');
    if (this._byId.has(id)) {
      fail('DUPLICATE_ID', `Entity "${id}" already exists.`, `${path}.id`,
        'Choose a unique id or update the existing entity with stage.move / stage.material.');
    }
    const at = parseVec3(spec.at, [0, 0, 0], `${path}.at`);
    const rotDeg = parseVec3(spec.rotDeg ?? spec.rot_deg, [0, 0, 0], `${path}.rotDeg`);
    const scale = parseScale(spec.scale, [1, 1, 1], `${path}.scale`);
    const lookAt = (spec.lookAt ?? spec.look_at) !== undefined && (spec.lookAt ?? spec.look_at) !== null
      ? parseVec3(spec.lookAt ?? spec.look_at, [0, 0, 0], `${path}.lookAt`)
      : null;
    const material = normalizeMaterial(spec.material, null, `${path}.material`);
    const mesh = buildPrimitiveMesh(shape);
    const matrix = composeTRS(at, rotDeg, scale, lookAt);

    const ent = {
      id,
      kind: 'primitive',
      shape,
      mesh,
      localMin: mesh.localMin,
      localMax: mesh.localMax,
      triangles: mesh.triangles,
      at,
      rotDeg,
      scale,
      lookAt,
      matrix,
      material,
      materialIndex: -1,
      instanceIndex: -1,
      actorId: -1,
    };
    this._entities.push(ent);
    this._byId.set(id, ent);
    if (syncGpu) {
      this._rebuildGpu();
      if (this._camera.auto) this._applyCameraPreset(this._camera.preset || 'auto');
    }
    return this._makeEntityHandle(ent);
  }

  add(spec) {
    return this._addPrimitiveInternal(spec, true, 'add');
  }

  box(opts = {}) {
    const { size, width, height, depth, ...rest } = opts;
    return this.add({ ...rest, shape: { type: 'box', size, width, height, depth } });
  }

  plane(opts = {}) {
    const { size, width, depth, ...rest } = opts;
    return this.add({ ...rest, shape: { type: 'plane', size, width, depth } });
  }

  sphere(opts = {}) {
    const { radius, segments, rings, ...rest } = opts;
    return this.add({ ...rest, shape: { type: 'sphere', radius, segments, rings } });
  }

  cylinder(opts = {}) {
    const { radius, radiusTop, radiusBottom, height, segments, ...rest } = opts;
    return this.add({ ...rest, shape: { type: 'cylinder', radius, radiusTop, radiusBottom, height, segments } });
  }

  capsule(opts = {}) {
    const { radius, height, segments, ...rest } = opts;
    return this.add({ ...rest, shape: { type: 'capsule', radius, height, segments } });
  }

  torus(opts = {}) {
    const { majorRadius, minorRadius, majorSegments, minorSegments, ...rest } = opts;
    return this.add({ ...rest, shape: { type: 'torus', majorRadius, minorRadius, majorSegments, minorSegments } });
  }

  async addGlb(urlOrBytes, opts = {}) {
    return this._addGlbInternal(urlOrBytes, opts, true, 'addGlb');
  }

  async _addGlbInternal(urlOrBytes, opts = {}, syncGpu = true, path = 'addGlb') {
    this._assertAlive();
    let bytes;
    if (typeof urlOrBytes === 'string' || urlOrBytes instanceof URL) {
      const res = await fetch(urlOrBytes);
      if (!res.ok) {
        fail('GLB_FETCH_FAILED', `Failed to fetch GLB (${res.status} ${res.statusText}).`, path,
          'Verify the URL is reachable and served with CORS/same-origin access.');
      }
      bytes = new Uint8Array(await res.arrayBuffer());
    } else if (urlOrBytes instanceof Uint8Array) {
      bytes = urlOrBytes;
    } else if (urlOrBytes instanceof ArrayBuffer) {
      bytes = new Uint8Array(urlOrBytes);
    } else if (ArrayBuffer.isView(urlOrBytes)) {
      bytes = new Uint8Array(urlOrBytes.buffer, urlOrBytes.byteOffset, urlOrBytes.byteLength);
    } else {
      fail('INVALID_GLB', 'Expected a URL string, ArrayBuffer, or Uint8Array.', path,
        'Pass a URL or binary glTF bytes to stage.addGlb(...).');
    }
    return this._registerGlbBytes(bytes, opts, syncGpu, path);
  }

  _registerGlbBytes(bytes, opts = {}, syncGpu = true, path = 'addGlb') {
    const meta = inspectGlbBytes(bytes);
    const id = opts.id !== undefined ? String(opts.id) : this._nextId('actor');
    if (!id.length) fail('INVALID_ID', 'Actor id must be non-empty.', `${path}.id`, 'Provide a non-empty string id.');
    if (this._byId.has(id)) {
      fail('DUPLICATE_ID', `Entity "${id}" already exists.`, `${path}.id`, 'Choose a unique id.');
    }
    const at = parseVec3(opts.at, [0, 0, 0], `${path}.at`);
    const rotDeg = parseVec3(opts.rotDeg ?? opts.rot_deg, [0, 0, 0], `${path}.rotDeg`);
    const scale = parseScale(opts.scale, [1, 1, 1], `${path}.scale`);
    const lookAt = (opts.lookAt ?? opts.look_at) !== undefined && (opts.lookAt ?? opts.look_at) !== null
      ? parseVec3(opts.lookAt ?? opts.look_at, [0, 0, 0], `${path}.lookAt`)
      : null;
    const matrix = composeTRS(at, rotDeg, scale, lookAt);
    const animated = opts.animated !== false;
    const probeClips = opts.clips !== false;

    const ent = {
      id,
      kind: 'glb',
      bytes,
      animated,
      localMin: meta.localMin,
      localMax: meta.localMax,
      frontYaw: meta.frontYaw,
      triangles: meta.triangles,
      materialCount: meta.materialCount,
      hasSkin: meta.hasSkin,
      at,
      rotDeg,
      scale,
      lookAt,
      matrix,
      material: null,
      materialIndex: -1,
      instanceIndex: -1,
      actorId: -1,
      rig: null,
      pose: null,
      clips: [],
      warnings: [],
      playback: null,
    };

    if (animated && probeClips && meta.animationCount > 0 && this._pkg.RotationClip) {
      for (let i = 0; i < meta.animationCount; i++) {
        try {
          const clip = this._pkg.RotationClip.fromGlb(bytes, i, true);
          ent.clips.push({
            index: i,
            name: meta.animationNames[i] || `clip_${i}`,
            duration: clip.duration,
            nodeCount: clip.nodeCount,
            clip,
          });
        } catch (err) {
          ent.warnings.push(`Skipped animation ${i} (${meta.animationNames[i]}): ${err?.message || err}`);
        }
      }
    }

    this._entities.push(ent);
    this._byId.set(id, ent);
    try {
      if (syncGpu) {
        this._rebuildGpu();
        if (this._camera.auto) this._applyCameraPreset(this._camera.preset || 'auto');
      }
    } catch (err) {
      // Roll back cleanly if WASM rejects the GLB.
      this._freeEntityClips(ent);
      this._entities.pop();
      this._byId.delete(id);
      if (syncGpu && this._entities.length > 0) this._rebuildGpu();
      throw err;
    }
    return this._makeActorHandle(ent);
  }

  _freeEntityClips(ent) {
    if (!ent.clips) return;
    for (const c of ent.clips) {
      try { c.clip.free(); } catch { /* already freed */ }
    }
    ent.clips = [];
  }

  _resolveClip(ent, clipRef, path = 'clip') {
    if (!ent.clips || !ent.clips.length) {
      fail('NO_CLIPS', `Actor "${ent.id}" has no embedded rotation clips.`, path,
        'Load a GLB with LINEAR rotation channels or pose bones directly via setBone.');
    }
    if (typeof clipRef === 'number') {
      const bySlot = ent.clips[clipRef] || ent.clips.find(c => c.index === clipRef);
      if (!bySlot) {
        fail('UNKNOWN_CLIP', `Clip index ${clipRef} not found on actor "${ent.id}".`, path,
          `Available clip indices: 0..${ent.clips.length - 1}.`);
      }
      return bySlot;
    }
    if (typeof clipRef === 'string') {
      const found = ent.clips.find(c => c.name === clipRef);
      if (!found) {
        fail('UNKNOWN_CLIP', `Clip "${clipRef}" not found on actor "${ent.id}".`, path,
          `Available clips: ${ent.clips.map(c => c.name).join(', ')}.`);
      }
      return found;
    }
    fail('INVALID_CLIP', 'Clip selector must be an index or name.', path, 'Pass e.g. 0 or clip name.');
  }

  _resolveBoneNode(ent, boneName, path = 'bone') {
    if (!ent.rig) {
      fail('NO_RIG', `Entity "${ent.id}" does not have a live skeleton rig.`, path,
        'Load the GLB with { animated: true }.');
    }
    if (typeof boneName === 'number' && Number.isInteger(boneName) && boneName >= 0 && boneName < ent.rig.names.length) {
      return boneName;
    }
    if (typeof boneName !== 'string' || !boneName.length) {
      fail('INVALID_BONE', 'Bone name must be a non-empty string or node index.', path,
        'Use a humanoid bone name (e.g. "head", "hips") or glTF node name.');
    }
    if (Object.hasOwn(ent.rig.humanoid, boneName)) return ent.rig.humanoid[boneName];
    const lower = boneName.toLowerCase();
    for (const [k, v] of Object.entries(ent.rig.humanoid)) {
      if (k.toLowerCase() === lower) return v;
    }
    const exactIdx = ent.rig.names.indexOf(boneName);
    if (exactIdx !== -1) return exactIdx;
    const ciIdx = ent.rig.names.findIndex(n => n.toLowerCase() === lower);
    if (ciIdx !== -1) return ciIdx;
    const sample = Object.keys(ent.rig.humanoid).slice(0, 8);
    const available = sample.length ? sample.join(', ') : ent.rig.names.filter(Boolean).slice(0, 8).join(', ');
    fail('UNKNOWN_BONE', `Unknown bone "${boneName}" on actor "${ent.id}".`, path,
      available ? `Try one of: ${available}.` : 'Inspect actor.nodeNames for valid bone names.');
  }

  _playActor(ent, clipRef = 0, { loop = true, speed = 1, time = 0 } = {}, path = 'play') {
    this._assertAlive();
    const entry = this._resolveClip(ent, clipRef, path);
    if (!isFiniteNum(speed) || !isFiniteNum(time)) {
      fail('INVALID_PLAYBACK', 'speed and time must be finite numbers.', path, 'Use finite numeric values.');
    }
    ent.playback = {
      entry,
      time,
      loop: Boolean(loop),
      speed,
      blend: null,
    };
    this._sampleActorPose(ent, 0);
  }

  _crossfadeActor(ent, toClipRef, duration = 0.25, { loop = true, speed = 1 } = {}, path = 'crossfade') {
    this._assertAlive();
    const toEntry = this._resolveClip(ent, toClipRef, path);
    if (!isFiniteNum(duration) || duration <= 0) {
      this._playActor(ent, toClipRef, { loop, speed, time: 0 }, path);
      return;
    }
    if (!ent.playback) {
      this._playActor(ent, toClipRef, { loop, speed, time: 0 }, path);
      return;
    }
    const fromEntry = ent.playback.entry;
    const fromTime = ent.playback.time;
    ent.playback = {
      entry: toEntry,
      time: 0,
      loop: Boolean(loop),
      speed,
      blend: { fromEntry, fromTime, elapsed: 0, duration },
    };
    this._sampleActorPose(ent, 0);
  }

  _setActorBone(ent, boneName, { pitchDeg = 0, yawDeg = 0, rollDeg = 0 } = {}, path = 'setBone') {
    this._assertAlive();
    const nodeIdx = this._resolveBoneNode(ent, boneName, path);
    if (!isFiniteNum(pitchDeg) || !isFiniteNum(yawDeg) || !isFiniteNum(rollDeg)) {
      fail('INVALID_ROTATION', 'Bone angles must be finite numbers in degrees.', path,
        'Pass numeric { pitchDeg, yawDeg, rollDeg }.');
    }
    const base = nodeIdx * 4;
    const rest = [
      ent.rig.rotations[base],
      ent.rig.rotations[base + 1],
      ent.rig.rotations[base + 2],
      ent.rig.rotations[base + 3],
    ];
    const delta = quatFromEulerYXZ(pitchDeg, yawDeg, rollDeg);
    const composed = quatMul(rest, delta);
    ent.pose[base] = composed[0];
    ent.pose[base + 1] = composed[1];
    ent.pose[base + 2] = composed[2];
    ent.pose[base + 3] = composed[3];
    ent.playback = null;
    if (this._mode === 'world' && ent.actorId >= 0) {
      this.viewer.poseActor(ent.actorId, ent.pose);
    }
  }

  _resetActorPose(ent) {
    this._assertAlive();
    if (!ent.rig || !ent.pose) return;
    ent.pose.set(ent.rig.rotations);
    ent.playback = null;
    if (this._mode === 'world' && ent.actorId >= 0) {
      this.viewer.poseActor(ent.actorId, ent.pose);
    }
  }

  _sampleActorPose(ent, dt) {
    if (!ent.playback || !ent.pose) return false;
    const pb = ent.playback;
    pb.time += dt * pb.speed;
    const sampleTime = (entry, t, loop) => {
      if (loop || entry.duration <= 0) return t;
      return Math.max(0, Math.min(entry.duration, t));
    };
    if (pb.blend) {
      pb.blend.elapsed += Math.abs(dt);
      pb.blend.fromTime += dt * pb.speed;
      const w = Math.min(1, pb.blend.elapsed / pb.blend.duration);
      const tFrom = sampleTime(pb.blend.fromEntry, pb.blend.fromTime, true);
      const tTo = sampleTime(pb.entry, pb.time, pb.loop);
      pb.blend.fromEntry.clip.crossfade(tFrom, pb.entry.clip, tTo, w, ent.pose);
      if (w >= 1) pb.blend = null;
    } else {
      const t = sampleTime(pb.entry, pb.time, pb.loop);
      pb.entry.clip.sample(t, ent.pose);
    }
    if (this._mode === 'world' && ent.actorId >= 0) {
      this.viewer.poseActor(ent.actorId, ent.pose);
    }
    return true;
  }

  _makeEntityHandle(ent) {
    return {
      get id() { return ent.id; },
      get kind() { return ent.kind; },
      move: patch => { this.move(ent.id, patch); return this; },
      material: patch => { this.material(ent.id, patch); return this; },
      focus: opts => { this.focus(ent.id, opts); return this; },
      remove: () => this.remove(ent.id),
    };
  }

  _makeActorHandle(ent) {
    const stage = this;
    return {
      get id() { return ent.id; },
      get kind() { return ent.kind; },
      get bones() { return ent.rig ? { ...ent.rig.humanoid } : {}; },
      get nodeNames() { return ent.rig ? [...ent.rig.names] : []; },
      get clips() { return ent.clips.map(c => ({ index: c.index, name: c.name, duration: c.duration })); },
      get warnings() { return [...ent.warnings]; },
      play(clipIndex = 0, opts = {}) { stage._playActor(ent, clipIndex, opts); return this; },
      crossfade(toClip, duration = 0.25, opts = {}) { stage._crossfadeActor(ent, toClip, duration, opts); return this; },
      stop() { ent.playback = null; return this; },
      setBone(boneName, angles = {}) { stage._setActorBone(ent, boneName, angles); return this; },
      resetPose() { stage._resetActorPose(ent); return this; },
      move(patch) { stage.move(ent.id, patch); return this; },
      material(patch) { stage.material(ent.id, patch); return this; },
      focus(opts) { stage.focus(ent.id, opts); return this; },
      remove() { stage.remove(ent.id); },
    };
  }

  actor(id) {
    const ent = this._byId.get(id);
    if (!ent) {
      fail('UNKNOWN_ENTITY', `Entity "${id}" not found.`, 'id',
        `Available ids: ${this._entities.map(e => e.id).join(', ') || '(none)'}.`);
    }
    return ent.kind === 'glb' ? this._makeActorHandle(ent) : this._makeEntityHandle(ent);
  }

  move(id, patch = {}) {
    this._assertAlive();
    const ent = this._byId.get(id);
    if (!ent) {
      fail('UNKNOWN_ENTITY', `Entity "${id}" not found.`, 'move.id',
        `Available ids: ${this._entities.map(e => e.id).join(', ') || '(none)'}.`);
    }
    const nextAt = patch.at !== undefined ? parseVec3(patch.at, ent.at, 'move.at') : ent.at;
    const nextRot = (patch.rotDeg ?? patch.rot_deg) !== undefined
      ? parseVec3(patch.rotDeg ?? patch.rot_deg, ent.rotDeg, 'move.rotDeg')
      : ent.rotDeg;
    const nextScale = patch.scale !== undefined ? parseScale(patch.scale, ent.scale, 'move.scale') : ent.scale;
    let nextLookAt = ent.lookAt;
    if (patch.lookAt !== undefined || patch.look_at !== undefined) {
      const raw = patch.lookAt !== undefined ? patch.lookAt : patch.look_at;
      nextLookAt = raw === null ? null : parseVec3(raw, [0, 0, 0], 'move.lookAt');
    } else if (patch.rotDeg !== undefined || patch.rot_deg !== undefined) {
      nextLookAt = null;
    }

    const nextMatrix = composeTRS(nextAt, nextRot, nextScale, nextLookAt);
    ent.at = nextAt;
    ent.rotDeg = nextRot;
    ent.scale = nextScale;
    ent.lookAt = nextLookAt;
    ent.matrix = nextMatrix;

    // Fast path: update transforms on GPU without rebuilding buffers.
    if (this._mode === 'streams') {
      this._matrices.set(ent.matrix, ent.instanceIndex * 16);
      this.viewer.setTransforms(this._matrices);
    } else if (this._mode === 'world') {
      this.viewer.moveActor(ent.actorId, ent.matrix);
    }
    return this;
  }

  material(id, patch) {
    this._assertAlive();
    const ent = this._byId.get(id);
    if (!ent) {
      fail('UNKNOWN_ENTITY', `Entity "${id}" not found.`, 'material.id',
        `Available ids: ${this._entities.map(e => e.id).join(', ') || '(none)'}.`);
    }
    const nextMat = normalizeMaterial(patch, ent.material, 'material');
    ent.material = nextMat;
    if (ent.materialIndex >= 0 && this._hasContent) {
      this.viewer.setMaterial(ent.materialIndex, JSON.stringify(nextMat));
    }
    return this;
  }

  remove(id) {
    this._assertAlive();
    const ent = this._byId.get(id);
    if (!ent) {
      fail('UNKNOWN_ENTITY', `Entity "${id}" not found.`, 'remove.id',
        `Available ids: ${this._entities.map(e => e.id).join(', ') || '(none)'}.`);
    }
    this._freeEntityClips(ent);
    this._byId.delete(id);
    this._entities = this._entities.filter(e => e.id !== id);
    this._rebuildGpu();
    return this;
  }

  camera(spec = {}) {
    this._assertAlive();
    if (typeof spec === 'string') {
      this._applyCameraPreset(spec);
      return this;
    }
    if (!spec || typeof spec !== 'object') {
      fail('INVALID_CAMERA', 'Camera spec must be a preset name or object.', 'camera',
        'Pass { preset: "auto" } or { eye: [x,y,z], target: [x,y,z], fovDeg: 40 }.');
    }
    if (spec.fovDeg !== undefined || spec.fov_deg !== undefined) {
      const f = spec.fovDeg ?? spec.fov_deg;
      if (!isFiniteNum(f) || f < 1 || f > 175) {
        fail('INVALID_CAMERA', 'fovDeg must be in [1, 175].', 'camera.fovDeg', 'Use e.g. 38 or 45.');
      }
      this._camera.fovDeg = f;
    }
    if (spec.preset !== undefined) {
      this._applyCameraPreset(spec.preset, {
        yawDeg: spec.yawDeg ?? spec.yaw_deg,
        pitchDeg: spec.pitchDeg ?? spec.pitch_deg,
        fill: spec.fill,
        fovDeg: spec.fovDeg ?? spec.fov_deg,
      });
      return this;
    }
    if (spec.mode !== undefined) {
      const mode = String(spec.mode).toLowerCase();
      if (mode === 'auto_frame') {
        this._frameBounds(this._sceneWorldBounds(), {
          yawDeg: spec.yawDeg ?? spec.yaw_deg ?? 22,
          pitchDeg: spec.pitchDeg ?? spec.pitch_deg ?? 14,
          fill: spec.fill ?? 0.72,
          fovDeg: spec.fovDeg ?? spec.fov_deg,
        });
        this._camera.auto = true;
        this._camera.preset = 'auto';
        return this;
      }
      if (mode === 'orbit') {
        const distScale = spec.distance ?? 1;
        if (!isFiniteNum(distScale) || distScale <= 0) {
          fail('INVALID_CAMERA', 'orbit distance must be > 0.', 'camera.distance', 'Use e.g. 1.0.');
        }
        this._frameBounds(this._sceneWorldBounds(), {
          yawDeg: spec.yawDeg ?? spec.yaw_deg ?? 18,
          pitchDeg: spec.pitchDeg ?? spec.pitch_deg ?? 11,
          fill: Math.max(0.1, Math.min(0.95, 0.72 / distScale)),
          fovDeg: spec.fovDeg ?? spec.fov_deg,
        });
        this._camera.auto = false;
        this._camera.preset = null;
        return this;
      }
      if (mode === 'look_at') {
        return this.camera({ eye: spec.eye, target: spec.target, fovDeg: spec.fovDeg ?? spec.fov_deg });
      }
      fail('INVALID_CAMERA', `Unknown camera mode "${spec.mode}".`, 'camera.mode',
        'Use "auto_frame", "orbit", or "look_at".');
    }
    if (spec.eye !== undefined || spec.target !== undefined) {
      const eye = spec.eye !== undefined ? parseVec3(spec.eye, this._camera.eye, 'camera.eye') : [...this._camera.eye];
      const target = spec.target !== undefined ? parseVec3(spec.target, this._camera.target, 'camera.target') : [...this._camera.target];
      if (v3Len(v3Sub(target, eye)) < EPS) {
        fail('CAMERA_DEGENERATE', 'Camera eye and target cannot be identical.', 'camera',
          'Set eye and target to distinct coordinates.');
      }
      this._camera.eye = eye;
      this._camera.target = target;
      this._camera.auto = false;
      this._camera.preset = null;
      this._updateNearFar();
      return this;
    }
    if (spec.yawDeg !== undefined || spec.pitchDeg !== undefined || spec.fill !== undefined) {
      this._frameBounds(this._sceneWorldBounds(), {
        yawDeg: spec.yawDeg ?? spec.yaw_deg ?? 25,
        pitchDeg: spec.pitchDeg ?? spec.pitch_deg ?? 18,
        fill: spec.fill ?? 0.72,
      });
      this._camera.auto = false;
      return this;
    }
    return this;
  }

  focus(id, { fill = 0.72, yawDeg = 25, pitchDeg = 18, fovDeg } = {}) {
    this._assertAlive();
    if (!isFiniteNum(fill) || fill <= 0 || fill >= 1) {
      fail('INVALID_CAMERA', 'focus fill must be in (0, 1).', 'focus.fill', 'Use e.g. 0.72.');
    }
    if (!isFiniteNum(yawDeg) || !isFiniteNum(pitchDeg)) {
      fail('INVALID_CAMERA', 'focus yawDeg and pitchDeg must be finite numbers.', 'focus', 'Pass numeric angles in degrees.');
    }
    let bounds;
    if (id === undefined || id === null || id === '*') {
      bounds = this._sceneWorldBounds();
    } else {
      const ent = this._byId.get(id);
      if (!ent) {
        fail('UNKNOWN_ENTITY', `Cannot focus unknown entity "${id}".`, 'focus.id',
          `Available ids: ${this._entities.map(e => e.id).join(', ') || '(none)'}.`);
      }
      bounds = this._entityWorldBounds(ent);
    }
    this._frameBounds(bounds, { fill, yawDeg, pitchDeg, fovDeg });
    this._camera.auto = false;
    this._camera.preset = null;
    return this;
  }

  light(preset) {
    this._assertAlive();
    this._light = resolveLight(preset, 'light');
    return this;
  }

  wireframe(enabled) {
    this._assertAlive();
    this._wireframe = Boolean(enabled);
    return this;
  }

  // -------------------------------------------------------------------------
  // Transactional Agent Patch Protocol (validate all, commit atomically)
  // -------------------------------------------------------------------------

  apply(opsInput, { render = true } = {}) {
    this._assertAlive();
    let ops = opsInput;
    if (typeof opsInput === 'string') {
      try {
        ops = JSON.parse(opsInput);
      } catch (err) {
        return {
          ok: false,
          error: {
            code: 'INVALID_JSON',
            index: -1,
            path: '$',
            message: `Could not parse ops JSON: ${err.message}`,
            hint: 'Pass a valid JSON array of StageOp objects.',
          },
        };
      }
    }
    if (!Array.isArray(ops)) {
      return {
        ok: false,
        error: {
          code: 'INVALID_OPS',
          index: -1,
          path: '$',
          message: 'apply(ops) expects an array of operation objects (or a JSON array string).',
          hint: 'Pass e.g. [{ op: "move", id: "hero", at: [0, 1, 0] }].',
        },
      };
    }

    // 1. Validate every op against a pure shadow copy BEFORE mutating live state.
    const shadowEntities = new Map();
    for (const ent of this._entities) {
      shadowEntities.set(ent.id, {
        id: ent.id,
        kind: ent.kind,
        at: [...ent.at],
        rotDeg: [...ent.rotDeg],
        scale: [...ent.scale],
        lookAt: ent.lookAt ? [...ent.lookAt] : null,
        material: ent.material ? cloneMaterial(ent.material) : null,
        rig: ent.rig,
        clips: ent.clips,
      });
    }

    const validated = [];
    for (let i = 0; i < ops.length; i++) {
      const op = ops[i];
      const basePath = `ops[${i}]`;
      try {
        if (!op || typeof op !== 'object' || Array.isArray(op)) {
          fail('INVALID_OP', 'Each op must be an object with an "op" field.', basePath,
            'Valid ops: spawn, move, material, camera, focus, light, wireframe, play, setBone, remove.', i);
        }
        const kind = op.op;
        switch (kind) {
          case 'spawn': {
            const id = op.id !== undefined ? String(op.id) : '';
            if (!id.length) {
              fail('INVALID_ID', 'spawn op requires a non-empty string "id".', `${basePath}.id`,
                'Set a unique id such as "crate_1".', i);
            }
            if (shadowEntities.has(id)) {
              fail('DUPLICATE_ID', `Entity "${id}" already exists.`, `${basePath}.id`,
                'Use a unique id or use "move" / "material" to update it.', i);
            }
            const at = parseVec3(op.at, [0, 0, 0], `${basePath}.at`);
            const rotDeg = parseVec3(op.rotDeg ?? op.rot_deg, [0, 0, 0], `${basePath}.rotDeg`);
            const scale = parseScale(op.scale, [1, 1, 1], `${basePath}.scale`);
            const lookAt = (op.lookAt ?? op.look_at) !== undefined && (op.lookAt ?? op.look_at) !== null
              ? parseVec3(op.lookAt ?? op.look_at, [0, 0, 0], `${basePath}.lookAt`)
              : null;
            composeTRS(at, rotDeg, scale, lookAt);
            if (op.glb !== undefined) {
              if (!(op.glb instanceof Uint8Array)) {
                fail('INVALID_GLB', 'Transactional spawn glb must be a Uint8Array.', `${basePath}.glb`,
                  'Use await stage.addGlb(url) for async network loads, or pass Uint8Array bytes.', i);
              }
              inspectGlbBytes(op.glb);
              shadowEntities.set(id, { id, kind: 'glb', at, rotDeg, scale, lookAt, material: null, rig: null, clips: [] });
              validated.push({ op: 'spawn_glb', id, bytes: op.glb, at, rotDeg, scale, lookAt, animated: op.animated !== false, clips: op.clips !== false });
            } else {
              const shape = normalizeShape(op.shape ?? 'box', `${basePath}.shape`);
              const material = normalizeMaterial(op.material, null, `${basePath}.material`);
              shadowEntities.set(id, { id, kind: 'primitive', at, rotDeg, scale, lookAt, material, rig: null, clips: [] });
              validated.push({ op: 'spawn_prim', id, shape, at, rotDeg, scale, lookAt, material });
            }
            break;
          }
          case 'move':
          case 'rotate_deg':
          case 'scale':
          case 'look_at': {
            const ent = shadowEntities.get(op.id);
            if (!ent) {
              fail('UNKNOWN_ENTITY', `Cannot transform unknown entity "${op.id}".`, `${basePath}.id`,
                `Existing entities: ${[...shadowEntities.keys()].join(', ') || '(none)'}.`, i);
            }
            const at = op.at !== undefined ? parseVec3(op.at, ent.at, `${basePath}.at`) : ent.at;
            const rotDeg = (op.rotDeg ?? op.rot_deg) !== undefined
              ? parseVec3(op.rotDeg ?? op.rot_deg, ent.rotDeg, `${basePath}.rotDeg`)
              : ent.rotDeg;
            const scale = op.scale !== undefined ? parseScale(op.scale, ent.scale, `${basePath}.scale`) : ent.scale;
            let lookAt = ent.lookAt;
            if (kind === 'look_at') {
              lookAt = parseVec3(op.target ?? op.lookAt ?? op.look_at, [0, 0, 0], `${basePath}.target`);
            } else if (op.lookAt !== undefined || op.look_at !== undefined) {
              const raw = op.lookAt !== undefined ? op.lookAt : op.look_at;
              lookAt = raw === null ? null : parseVec3(raw, [0, 0, 0], `${basePath}.lookAt`);
            } else if (op.rotDeg !== undefined || op.rot_deg !== undefined) {
              lookAt = null;
            }
            composeTRS(at, rotDeg, scale, lookAt);
            ent.at = at; ent.rotDeg = rotDeg; ent.scale = scale; ent.lookAt = lookAt;
            validated.push({ op: 'move', id: op.id, at, rotDeg, scale, lookAt });
            break;
          }
          case 'material':
          case 'set_material': {
            const ent = shadowEntities.get(op.id);
            if (!ent) {
              fail('UNKNOWN_ENTITY', `Cannot update material of unknown entity "${op.id}".`, `${basePath}.id`,
                `Existing entities: ${[...shadowEntities.keys()].join(', ') || '(none)'}.`, i);
            }
            const rawPatch = op.material !== undefined ? op.material
              : op.patch !== undefined ? op.patch
              : (({ op: _o, id: _i, ...rest }) => rest)(op);
            const nextMat = normalizeMaterial(rawPatch, ent.material, `${basePath}.material`);
            ent.material = nextMat;
            validated.push({ op: 'material', id: op.id, material: nextMat });
            break;
          }
          case 'camera':
          case 'set_camera': {
            const camSpec = op.camera !== undefined ? op.camera : (({ op: _o, ...rest }) => rest)(op);
            if (typeof camSpec === 'string') {
              if (!CAMERA_PRESETS[camSpec.toLowerCase()]) {
                fail('INVALID_CAMERA', `Unknown camera preset "${camSpec}".`, `${basePath}.camera`,
                  `Use one of: ${Object.keys(CAMERA_PRESETS).join(', ')}.`, i);
              }
            } else if (camSpec && typeof camSpec === 'object') {
              if (camSpec.preset !== undefined && !CAMERA_PRESETS[String(camSpec.preset).toLowerCase()]) {
                fail('INVALID_CAMERA', `Unknown camera preset "${camSpec.preset}".`, `${basePath}.preset`,
                  `Use one of: ${Object.keys(CAMERA_PRESETS).join(', ')}.`, i);
              }
              if (camSpec.mode !== undefined && !['auto_frame', 'orbit', 'look_at'].includes(String(camSpec.mode).toLowerCase())) {
                fail('INVALID_CAMERA', `Unknown camera mode "${camSpec.mode}".`, `${basePath}.mode`,
                  'Use "auto_frame", "orbit", or "look_at".', i);
              }
              const f = camSpec.fovDeg ?? camSpec.fov_deg;
              if (f !== undefined && (!isFiniteNum(f) || f < 1 || f > 175)) {
                fail('INVALID_CAMERA', 'fovDeg must be in [1, 175].', `${basePath}.fovDeg`, 'Use e.g. 38 or 45.', i);
              }
              if (camSpec.eye !== undefined) parseVec3(camSpec.eye, [0, 0, 0], `${basePath}.eye`);
              if (camSpec.target !== undefined) parseVec3(camSpec.target, [0, 0, 0], `${basePath}.target`);
              if (camSpec.eye && camSpec.target && v3Len(v3Sub(camSpec.target, camSpec.eye)) < EPS) {
                fail('CAMERA_DEGENERATE', 'Camera eye and target cannot be identical.', basePath,
                  'Choose distinct eye and target coordinates.', i);
              }
            } else {
              fail('INVALID_CAMERA', 'Invalid camera op payload.', basePath,
                'Provide preset, mode, or eye/target/fovDeg.', i);
            }
            validated.push({ op: 'camera', spec: camSpec });
            break;
          }
          case 'focus': {
            if (op.id !== undefined && op.id !== null && op.id !== '*' && !shadowEntities.has(op.id)) {
              fail('UNKNOWN_ENTITY', `Cannot focus unknown entity "${op.id}".`, `${basePath}.id`,
                `Existing entities: ${[...shadowEntities.keys()].join(', ') || '(none)'}.`, i);
            }
            const fill = op.fill ?? 0.72;
            const yawDeg = op.yawDeg ?? op.yaw_deg ?? 25;
            const pitchDeg = op.pitchDeg ?? op.pitch_deg ?? 18;
            if (!isFiniteNum(fill) || fill <= 0 || fill >= 1) {
              fail('INVALID_CAMERA', 'focus fill must be in (0, 1).', `${basePath}.fill`, 'Use e.g. 0.72.', i);
            }
            if (!isFiniteNum(yawDeg) || !isFiniteNum(pitchDeg)) {
              fail('INVALID_CAMERA', 'focus angles must be finite.', basePath, 'Pass numeric degrees.', i);
            }
            validated.push({ op: 'focus', id: op.id, opts: { fill, yawDeg, pitchDeg, fovDeg: op.fovDeg ?? op.fov_deg } });
            break;
          }
          case 'light':
          case 'set_light': {
            const raw = op.preset !== undefined ? op.preset : op.light;
            const idx = resolveLight(raw, `${basePath}.preset`);
            validated.push({ op: 'light', idx });
            break;
          }
          case 'wireframe': {
            const val = op.enabled !== undefined ? op.enabled : (op.value !== undefined ? op.value : op.wireframe);
            if (typeof val !== 'boolean') {
              fail('INVALID_WIREFRAME', 'wireframe op requires a boolean "enabled" field.', `${basePath}.enabled`,
                'Pass { op: "wireframe", enabled: true }.', i);
            }
            validated.push({ op: 'wireframe', enabled: val });
            break;
          }
          case 'play': {
            const ent = shadowEntities.get(op.id);
            if (!ent) {
              fail('UNKNOWN_ENTITY', `Cannot play clip on unknown entity "${op.id}".`, `${basePath}.id`,
                `Existing entities: ${[...shadowEntities.keys()].join(', ') || '(none)'}.`, i);
            }
            const real = this._byId.get(op.id);
            if (!real || real.kind !== 'glb') {
              fail('NO_CLIPS', `Entity "${op.id}" is not an animated GLB actor.`, `${basePath}.id`,
                'Add an animated GLB via stage.addGlb before calling play.', i);
            }
            this._resolveClip(real, op.clip ?? 0, `${basePath}.clip`);
            validated.push({
              op: 'play',
              id: op.id,
              clip: op.clip ?? 0,
              loop: op.loop ?? true,
              speed: op.speed ?? 1,
              time: op.time ?? 0,
              crossfade: op.crossfade,
            });
            break;
          }
          case 'setBone': {
            const ent = shadowEntities.get(op.id);
            if (!ent) {
              fail('UNKNOWN_ENTITY', `Cannot pose unknown entity "${op.id}".`, `${basePath}.id`,
                `Existing entities: ${[...shadowEntities.keys()].join(', ') || '(none)'}.`, i);
            }
            const real = this._byId.get(op.id);
            if (!real || !real.rig) {
              fail('NO_RIG', `Entity "${op.id}" has no live rig.`, `${basePath}.id`,
                'Load the GLB with { animated: true }.', i);
            }
            if (!op.reset) {
              this._resolveBoneNode(real, op.bone, `${basePath}.bone`);
              for (const k of ['pitchDeg', 'yawDeg', 'rollDeg']) {
                if (op[k] !== undefined && !isFiniteNum(op[k])) {
                  fail('INVALID_ROTATION', `${k} must be finite.`, `${basePath}.${k}`, 'Pass a finite number in degrees.', i);
                }
              }
            }
            validated.push({
              op: 'setBone',
              id: op.id,
              bone: op.bone,
              pitchDeg: op.pitchDeg ?? 0,
              yawDeg: op.yawDeg ?? 0,
              rollDeg: op.rollDeg ?? 0,
              reset: Boolean(op.reset),
            });
            break;
          }
          case 'remove': {
            if (!shadowEntities.has(op.id)) {
              fail('UNKNOWN_ENTITY', `Cannot remove unknown entity "${op.id}".`, `${basePath}.id`,
                `Existing entities: ${[...shadowEntities.keys()].join(', ') || '(none)'}.`, i);
            }
            shadowEntities.delete(op.id);
            validated.push({ op: 'remove', id: op.id });
            break;
          }
          default:
            fail(
              'UNKNOWN_OP',
              `Unknown operation "${String(kind)}".`,
              `${basePath}.op`,
              'Valid ops: spawn, move, material, camera, focus, light, wireframe, play, setBone, remove.',
              i,
            );
        }
      } catch (err) {
        if (err instanceof StageError) {
          if (err.index === -1) err.index = i;
          return { ok: false, error: err.toJSON() };
        }
        return {
          ok: false,
          error: {
            code: 'VALIDATION_ERROR',
            index: i,
            path: basePath,
            message: err?.message || String(err),
            hint: 'Inspect the failing op fields and retry.',
          },
        };
      }
    }

    // 2. Snapshot live state so even a GPU/WASM error rolls back cleanly.
    const snapshot = this._takeSnapshot();
    let needsTopologyRebuild = false;
    let needsTransformSync = false;
    const materialUpdates = new Set();
    const removedEnts = [];

    try {
      for (const act of validated) {
        switch (act.op) {
          case 'spawn_prim': {
            this._addPrimitiveInternal(act, false);
            needsTopologyRebuild = true;
            break;
          }
          case 'spawn_glb': {
            this._registerGlbBytes(act.bytes, act, false);
            needsTopologyRebuild = true;
            break;
          }
          case 'move': {
            const ent = this._byId.get(act.id);
            ent.at = act.at;
            ent.rotDeg = act.rotDeg;
            ent.scale = act.scale;
            ent.lookAt = act.lookAt;
            ent.matrix = composeTRS(act.at, act.rotDeg, act.scale, act.lookAt);
            needsTransformSync = true;
            break;
          }
          case 'material': {
            const ent = this._byId.get(act.id);
            ent.material = act.material;
            materialUpdates.add(ent);
            break;
          }
          case 'camera':
            this.camera(act.spec);
            break;
          case 'focus':
            this.focus(act.id, act.opts);
            break;
          case 'light':
            this._light = act.idx;
            break;
          case 'wireframe':
            this._wireframe = act.enabled;
            break;
          case 'play': {
            const ent = this._byId.get(act.id);
            if (isFiniteNum(act.crossfade) && act.crossfade > 0) {
              this._crossfadeActor(ent, act.clip, act.crossfade, { loop: act.loop, speed: act.speed });
            } else {
              this._playActor(ent, act.clip, { loop: act.loop, speed: act.speed, time: act.time });
            }
            break;
          }
          case 'setBone': {
            const ent = this._byId.get(act.id);
            if (act.reset) this._resetActorPose(ent);
            else this._setActorBone(ent, act.bone, act);
            break;
          }
          case 'remove': {
            const ent = this._byId.get(act.id);
            removedEnts.push(ent);
            this._byId.delete(act.id);
            this._entities = this._entities.filter(e => e.id !== act.id);
            needsTopologyRebuild = true;
            break;
          }
        }
      }

      if (needsTopologyRebuild) {
        this._rebuildGpu();
      } else {
        if (needsTransformSync && this._hasContent) {
          if (this._mode === 'streams') {
            for (const ent of this._entities) this._matrices.set(ent.matrix, ent.instanceIndex * 16);
            this.viewer.setTransforms(this._matrices);
          } else if (this._mode === 'world') {
            for (const ent of this._entities) this.viewer.moveActor(ent.actorId, ent.matrix);
          }
        }
        for (const ent of materialUpdates) {
          if (ent.materialIndex >= 0 && this._hasContent) {
            this.viewer.setMaterial(ent.materialIndex, JSON.stringify(ent.material));
          }
        }
      }

      for (const ent of removedEnts) this._freeEntityClips(ent);
      if (render && this._hasContent) this.render();
      return { ok: true, applied: validated.length, report: this.inspect() };
    } catch (err) {
      this._restoreSnapshot(snapshot);
      return {
        ok: false,
        error: {
          code: err instanceof StageError ? err.code : 'COMMIT_FAILED',
          index: err instanceof StageError ? err.index : -1,
          path: err instanceof StageError ? err.path : '$',
          message: err?.message || String(err),
          hint: err instanceof StageError ? err.hint : 'State was rolled back cleanly.',
        },
      };
    }
  }

  _takeSnapshot() {
    return {
      light: this._light,
      wireframe: this._wireframe,
      camera: {
        ...this._camera,
        eye: [...this._camera.eye],
        target: [...this._camera.target],
      },
      entities: this._entities.map(ent => ({
        ref: ent,
        at: [...ent.at],
        rotDeg: [...ent.rotDeg],
        scale: [...ent.scale],
        lookAt: ent.lookAt ? [...ent.lookAt] : null,
        matrix: new Float32Array(ent.matrix),
        material: ent.material ? cloneMaterial(ent.material) : null,
        pose: ent.pose ? new Float32Array(ent.pose) : null,
        playback: ent.playback ? { ...ent.playback, blend: ent.playback.blend ? { ...ent.playback.blend } : null } : null,
      })),
    };
  }

  _restoreSnapshot(snap) {
    this._light = snap.light;
    this._wireframe = snap.wireframe;
    this._camera = snap.camera;
    const kept = new Set(snap.entities.map(s => s.ref));
    for (const ent of this._entities) {
      if (!kept.has(ent)) this._freeEntityClips(ent);
    }
    this._entities = [];
    this._byId.clear();
    for (const s of snap.entities) {
      const ent = s.ref;
      ent.at = s.at;
      ent.rotDeg = s.rotDeg;
      ent.scale = s.scale;
      ent.lookAt = s.lookAt;
      ent.matrix = s.matrix;
      ent.material = s.material;
      if (ent.pose && s.pose) ent.pose.set(s.pose);
      ent.playback = s.playback;
      this._entities.push(ent);
      this._byId.set(ent.id, ent);
    }
    this._rebuildGpu();
  }

  // -------------------------------------------------------------------------
  // Oracle-First Spatial & Render Introspection
  // -------------------------------------------------------------------------

  inspect() {
    this._assertAlive();
    const rawStats = JSON.parse(this.viewer.stats());
    const viewport = [this.canvas.width || 0, this.canvas.height || 0];
    const cam = buildCameraMatrices(
      this._camera.eye,
      this._camera.target,
      this._camera.fovDeg,
      this._aspect(),
      this._camera.near,
      this._camera.far,
    );

    const entities = [];
    const diagnostics = [];

    if (this._entities.length === 0) {
      diagnostics.push({
        code: 'EMPTY_STAGE',
        severity: 'error',
        entity: null,
        message: 'Stage has no entities to render.',
        fix: 'Add geometry via stage.add(...) or stage.addGlb(...).',
      });
    }

    let anyAnimatedRig = false;
    for (const ent of this._entities) {
      const wb = this._entityWorldBounds(ent);
      const dist = round4(v3Len(v3Sub(wb.center, this._camera.eye)));
      const proj = projectWorldBox(wb.min, wb.max, cam.vp, this._camera.eye, cam.forward, this._camera.near);

      const entry = {
        id: ent.id,
        kind: ent.kind,
        worldMin: wb.min.map(round4),
        worldMax: wb.max.map(round4),
        center: wb.center.map(round4),
        distance: dist,
        screenBox: proj.screenBox,
        coveragePct: proj.coveragePct,
        inView: proj.inView,
        clipped: proj.clipped,
        behindCamera: proj.behindCamera,
      };
      if (ent.rig) {
        if (ent.hasSkin) anyAnimatedRig = true;
        entry.bones = Object.keys(ent.rig.humanoid).length
          ? Object.keys(ent.rig.humanoid)
          : ent.rig.names.filter(Boolean);
      }
      entities.push(entry);

      if (pointInsideBox(this._camera.eye, wb.min, wb.max)) {
        diagnostics.push({
          code: 'CAMERA_INSIDE_BOUNDS',
          severity: 'error',
          entity: ent.id,
          message: `Camera eye is inside entity "${ent.id}" bounds.`,
          fix: `Call stage.focus("${ent.id}") or move camera outside [${wb.min.map(round2).join(', ')}]..[${wb.max.map(round2).join(', ')}].`,
        });
      }
      if (!proj.inView) {
        diagnostics.push({
          code: 'OFFSCREEN_ENTITY',
          severity: 'warn',
          entity: ent.id,
          message: proj.behindCamera
            ? `Entity "${ent.id}" is behind the camera.`
            : `Entity "${ent.id}" is outside the viewport frustum.`,
          fix: `Call stage.focus("${ent.id}") or stage.camera({ preset: "auto" }).`,
        });
      } else {
        if (proj.clipped) {
          diagnostics.push({
            code: 'CLIPPED_SUBJECT',
            severity: 'warn',
            entity: ent.id,
            message: `Entity "${ent.id}" is partially clipped by the viewport edge or near plane.`,
            fix: `Call stage.focus("${ent.id}", { fill: 0.68 }) or move camera farther away.`,
          });
        }
        if (proj.coveragePct > 0 && proj.coveragePct < 0.5) {
          diagnostics.push({
            code: 'TINY_SUBJECT',
            severity: 'warn',
            entity: ent.id,
            message: `Entity "${ent.id}" covers only ${proj.coveragePct}% of the viewport.`,
            fix: `Call stage.focus("${ent.id}") or increase entity scale.`,
          });
        }
        if (proj.coveragePct > 92 && ent.shape?.type !== 'plane') {
          diagnostics.push({
            code: 'OVERSIZED_SUBJECT',
            severity: 'warn',
            entity: ent.id,
            message: `Entity "${ent.id}" fills ${proj.coveragePct}% of the viewport.`,
            fix: `Pull camera back with stage.focus("${ent.id}", { fill: 0.7 }).`,
          });
        }
      }
    }

    if (anyAnimatedRig && this._hasContent && rawStats.paletteBytes === 0) {
      diagnostics.push({
        code: 'CPU_SKINNING_FALLBACK',
        severity: 'warn',
        entity: null,
        message: 'Animated rig is running on the CPU skinning fallback (paletteBytes === 0).',
        fix: 'Ensure skinned meshes have smooth vertex normals, nonzero weights, and <= 256 joints per skin.',
      });
    }

    return {
      backend: rawStats.backend,
      viewport,
      draws: this._hasContent ? rawStats.draws : 0,
      triangles: this._hasContent ? rawStats.triangles : 0,
      instances: this._hasContent ? rawStats.instances : 0,
      materials: this._hasContent ? rawStats.materials : 0,
      paletteBytes: this._hasContent ? rawStats.paletteBytes : 0,
      warnings: this._hasContent ? rawStats.warnings : [],
      camera: {
        eye: this._camera.eye.map(round4),
        target: this._camera.target.map(round4),
        fovDeg: round4(this._camera.fovDeg),
      },
      entities,
      diagnostics,
    };
  }

  _readSamplePixels() {
    const sw = Math.max(1, Math.min(160, this.canvas.width || 1));
    const sh = Math.max(1, Math.min(120, this.canvas.height || 1));
    if (!this._readbackCanvas || this._readbackCanvas.width !== sw || this._readbackCanvas.height !== sh) {
      this._readbackCanvas = typeof OffscreenCanvas === 'function'
        ? new OffscreenCanvas(sw, sh)
        : Object.assign(document.createElement('canvas'), { width: sw, height: sh });
      this._readbackCtx = this._readbackCanvas.getContext('2d', { willReadFrequently: true });
    }
    this._readbackCtx.clearRect(0, 0, sw, sh);
    this._readbackCtx.drawImage(this.canvas, 0, 0, sw, sh);
    return {
      width: sw,
      height: sh,
      data: new Uint8ClampedArray(this._readbackCtx.getImageData(0, 0, sw, sh).data),
    };
  }

  verify(expectations = {}) {
    this._assertAlive();
    const checks = [];
    let firstPixels = null;

    if (this._hasContent) {
      this.render();
      if (expectations.nonBlank || expectations.checkMotion) {
        firstPixels = this._readSamplePixels();
      }
    }

    const report = this.inspect();
    const byId = new Map(report.entities.map(e => [e.id, e]));

    if (Array.isArray(expectations.expectVisible)) {
      for (const id of expectations.expectVisible) {
        const ent = byId.get(id);
        const pass = Boolean(ent && ent.inView);
        checks.push({
          name: `visible:${id}`,
          pass,
          message: !ent
            ? `Expected entity "${id}" does not exist.`
            : pass
              ? `Entity "${id}" is visible (${ent.coveragePct}% viewport).`
              : `Entity "${id}" is not visible (behindCamera=${ent.behindCamera}).`,
        });
      }
    }

    if (expectations.minCoverage !== undefined) {
      if (typeof expectations.minCoverage === 'number') {
        const ids = Array.isArray(expectations.expectVisible) && expectations.expectVisible.length
          ? expectations.expectVisible
          : report.entities.map(e => e.id);
        for (const id of ids) {
          const ent = byId.get(id);
          const cov = ent ? ent.coveragePct : 0;
          const pass = Boolean(ent && cov >= expectations.minCoverage);
          checks.push({
            name: `minCoverage:${id}`,
            pass,
            message: `Entity "${id}" coverage ${cov}% (min ${expectations.minCoverage}%).`,
          });
        }
      } else if (expectations.minCoverage && typeof expectations.minCoverage === 'object') {
        for (const [id, minPct] of Object.entries(expectations.minCoverage)) {
          const ent = byId.get(id);
          const cov = ent ? ent.coveragePct : 0;
          const pass = Boolean(ent && cov >= minPct);
          checks.push({
            name: `minCoverage:${id}`,
            pass,
            message: `Entity "${id}" coverage ${cov}% (min ${minPct}%).`,
          });
        }
      }
    }

    if (expectations.maxClipped !== undefined) {
      const clippedIds = report.entities.filter(e => e.clipped).map(e => e.id);
      const pass = clippedIds.length <= expectations.maxClipped;
      checks.push({
        name: 'maxClipped',
        pass,
        message: pass
          ? `${clippedIds.length} clipped entities (max ${expectations.maxClipped}).`
          : `${clippedIds.length} clipped entities (${clippedIds.join(', ')}) exceeded max ${expectations.maxClipped}.`,
      });
    }

    if (expectations.nonBlank) {
      if (!this._hasContent || !firstPixels) {
        checks.push({
          name: 'nonBlank',
          pass: false,
          message: 'Stage has no rendered content.',
        });
      } else {
        const d = firstPixels.data;
        const n = firstPixels.width * firstPixels.height;
        let opaque = 0, minL = 255, maxL = 0, sumL = 0;
        const r0 = d[0], g0 = d[1], b0 = d[2];
        let diffCorner = 0;
        for (let i = 0; i < d.length; i += 4) {
          if (d[i + 3] > 16) opaque++;
          const l = 0.2126 * d[i] + 0.7152 * d[i + 1] + 0.0722 * d[i + 2];
          if (l < minL) minL = l;
          if (l > maxL) maxL = l;
          sumL += l;
          if (Math.abs(d[i] - r0) + Math.abs(d[i + 1] - g0) + Math.abs(d[i + 2] - b0) > 18) diffCorner++;
        }
        const opaqueRatio = opaque / Math.max(1, n);
        const lumaRange = maxL - minL;
        const meanLuma = sumL / Math.max(1, n);
        const foregroundPct = round2((diffCorner / Math.max(1, n)) * 100);
        const pass = opaqueRatio > 0.5 && (lumaRange >= 3 || meanLuma >= 8);
        checks.push({
          name: 'nonBlank',
          pass,
          message: pass
            ? `Frame rendered (${foregroundPct}% contrast vs corner, luma range ${round2(lumaRange)}).`
            : `Frame appears blank (opaque=${round2(opaqueRatio * 100)}%, lumaRange=${round2(lumaRange)}, meanLuma=${round2(meanLuma)}).`,
          detail: { opaqueRatio: round4(opaqueRatio), lumaRange: round2(lumaRange), meanLuma: round2(meanLuma), foregroundPct },
        });
      }
    }

    if (expectations.checkMotion) {
      const mOpts = typeof expectations.checkMotion === 'object' ? expectations.checkMotion : {};
      const dt = mOpts.dt ?? 0.25;
      const minChanged = mOpts.minChangedPixels ?? 4;
      if (!this._hasContent || !firstPixels) {
        checks.push({ name: 'checkMotion', pass: false, message: 'Stage has no content for motion check.' });
      } else {
        const savedSeconds = this._seconds;
        const savedPlaybacks = this._entities.map(e => (
          e.playback ? { ent: e, time: e.playback.time, blend: e.playback.blend ? { ...e.playback.blend } : null } : null
        )).filter(Boolean);
        this.render(savedSeconds + dt);
        const secondPixels = this._readSamplePixels();
        let changed = 0;
        const a = firstPixels.data, b = secondPixels.data;
        for (let i = 0; i < a.length; i += 4) {
          if (Math.max(Math.abs(a[i] - b[i]), Math.abs(a[i + 1] - b[i + 1]), Math.abs(a[i + 2] - b[i + 2])) > 4) {
            changed++;
          }
        }
        // Restore deterministic state after probe.
        this._seconds = savedSeconds;
        for (const sp of savedPlaybacks) {
          sp.ent.playback.time = sp.time;
          sp.ent.playback.blend = sp.blend;
          this._sampleActorPose(sp.ent, 0);
        }
        this.render(savedSeconds);
        const pass = changed >= minChanged;
        checks.push({
          name: 'checkMotion',
          pass,
          message: pass
            ? `Motion detected (${changed} sampled pixels changed over dt=${dt}s).`
            : `No motion detected (${changed} sampled pixels changed, expected >= ${minChanged}).`,
          detail: { changedPixels: changed, dt },
        });
      }
    }

    const hasErrorDiag = report.diagnostics.some(d => d.severity === 'error');
    const pass = checks.every(c => c.pass) && !hasErrorDiag;
    return { pass, checks, diagnostics: report.diagnostics, report };
  }

  // -------------------------------------------------------------------------
  // Deterministic Render Loop, Snapshot & Teardown
  // -------------------------------------------------------------------------

  render(seconds) {
    this._assertAlive();
    let dt = 0;
    if (seconds !== undefined) {
      if (!isFiniteNum(seconds)) {
        fail('INVALID_TIME', 'render(seconds) requires a finite number.', 'seconds', 'Pass elapsed seconds e.g. 0.5.');
      }
      dt = seconds - this._seconds;
      this._seconds = seconds;
    }
    if (!this._hasContent) return;

    if (dt !== 0) {
      for (const ent of this._entities) {
        if (ent.playback) this._sampleActorPose(ent, dt);
      }
    }

    const { view19 } = buildCameraMatrices(
      this._camera.eye,
      this._camera.target,
      this._camera.fovDeg,
      this._aspect(),
      this._camera.near,
      this._camera.far,
    );
    this.viewer.drawCamera(view19, this._seconds, this._light, this._wireframe);
  }

  start() {
    this._assertAlive();
    if (this._rafId) return this;
    this._lastNow = 0;
    const tick = now => {
      this._rafId = 0;
      if (this._disposed) return;
      const dt = this._lastNow ? Math.min(Math.max(0, (now - this._lastNow) / 1000), 0.05) : 0;
      this._lastNow = now;
      this.render(this._seconds + dt);
      this._rafId = requestAnimationFrame(tick);
    };
    this._rafId = requestAnimationFrame(tick);
    return this;
  }

  stop() {
    if (this._rafId) {
      cancelAnimationFrame(this._rafId);
      this._rafId = 0;
    }
    this._lastNow = 0;
    return this;
  }

  async snapshot({ format = 'blob', mimeType = 'image/png', quality } = {}) {
    this._assertAlive();
    if (this._hasContent) this.render();
    const w = Math.max(1, this.canvas.width || 1);
    const h = Math.max(1, this.canvas.height || 1);
    // Synchronously copy right after drawCamera to avoid WebGL/WebGPU swapchain blank-buffer races.
    const surface = document.createElement('canvas');
    surface.width = w;
    surface.height = h;
    const ctx = surface.getContext('2d');
    ctx.drawImage(this.canvas, 0, 0, w, h);

    if (format === 'dataUrl' || format === 'dataURL') {
      return surface.toDataURL(mimeType, quality);
    }
    return new Promise((resolve, reject) => {
      surface.toBlob(blob => {
        if (blob) resolve(blob);
        else reject(new StageError('SNAPSHOT_FAILED', 'Canvas snapshot returned null.', {
          path: 'snapshot',
          hint: 'Ensure the canvas has non-zero dimensions.',
        }));
      }, mimeType, quality);
    });
  }

  dispose() {
    if (this._disposed) return;
    this.stop();
    if (this._resizeObserver) {
      this._resizeObserver.disconnect();
      this._resizeObserver = null;
    }
    for (const fn of this._cleanups) {
      try { fn(); } catch { /* ignore */ }
    }
    this._cleanups = [];
    for (const ent of this._entities) this._freeEntityClips(ent);
    this._entities = [];
    this._byId.clear();
    try { this.viewer.free(); } catch { /* already freed */ }
    this._disposed = true;
  }
}

export default Stage;
