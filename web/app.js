import init, { Viewer } from './pkg/komyo.js';

const $ = selector => document.querySelector(selector);
const canvas = $('#canvas');
const pointer = new Map();
const display = new Intl.NumberFormat('en');
const presets = [...document.querySelectorAll('[data-light]')];
const worldButtons = [...document.querySelectorAll('[data-world]')];
const motion = matchMedia('(prefers-reduced-motion: reduce)');

const TAU = Math.PI * 2;
const SECTION_NORMAL = normalize3([-0.52, -0.78, -0.35]);

const WORLDS = {
  armillary: {
    id: 'armillary',
    name: 'Armillary',
    kind: 'Kinetic sculpture',
    camera: { yaw: 0.31, pitch: 0.19, distance: 1.0 },
  },
  crystal: {
    id: 'crystal',
    name: 'Crystal Sanctuary',
    kind: 'Optical transmission',
    camera: { yaw: 0.24, pitch: 0.19, distance: 0.84 },
  },
  softbox: {
    id: 'softbox',
    name: 'Softbox Studio',
    kind: 'Heitz LTC area lights',
    camera: { yaw: 0.16, pitch: 0.17, distance: 0.60 },
  },
  ksl: {
    id: 'ksl',
    name: 'KSL Shader Forge',
    kind: 'Compiled KSL graph',
    camera: { yaw: 0.58, pitch: 0.28, distance: 0.84 },
  },
  nebula: {
    id: 'nebula',
    name: 'Gaussian Nebula',
    kind: 'Native 3DGS · 24,000 splats',
    camera: { yaw: 0.42, pitch: 0.54, distance: 0.96 },
  },
  section: {
    id: 'section',
    name: 'Section Cut',
    kind: 'Live clipping cutaway',
    camera: { yaw: 0.52, pitch: 0.32, distance: 0.98 },
  },
};

let viewer, yaw, pitch, distance, seconds;
let currentWorld = 'armillary';
let localName = null, localKind = null;
let light = 0, wireframe = false, playing = !motion.matches;
let frame = 0, last = 0, busy = false, noticeTimeout;
let lastStats = -Infinity;
let hdrTexId = null, hdrIntensity = 1.0, hdrRotation = 0.0;
let activeEnv = null;
let activeAnimator = null;
let activeSplatCount = 0;
let studioOverrides = { exposure: null, bloom: null, ssr: null };
let cutEnabled = false, cutHeight = 0.28, cutManual = false;

// ---------------------------------------------------------------------------
// Vector & Matrix Math (column-major 4x4 matching glam::Mat4)
// ---------------------------------------------------------------------------

function normalize3(v) {
  const len = Math.hypot(v[0], v[1], v[2]) || 1;
  return [v[0] / len, v[1] / len, v[2] / len];
}

function cross3(a, b) {
  return [
    a[1] * b[2] - a[2] * b[1],
    a[2] * b[0] - a[0] * b[2],
    a[0] * b[1] - a[1] * b[0],
  ];
}

function dot3(a, b) {
  return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}

function mat4TRS(tx, ty, tz, rx = 0, ry = 0, rz = 0, sx = 1, sy = 1, sz = 1) {
  const cx = Math.cos(rx), sxr = Math.sin(rx);
  const cy = Math.cos(ry), syr = Math.sin(ry);
  const cz = Math.cos(rz), szr = Math.sin(rz);
  // R = Rz * Ry * Rx
  const r00 = cz * cy;
  const r10 = szr * cy;
  const r20 = -syr;
  const r01 = cz * syr * sxr - szr * cx;
  const r11 = szr * syr * sxr + cz * cx;
  const r21 = cy * sxr;
  const r02 = cz * syr * cx + szr * sxr;
  const r12 = szr * syr * cx - cz * sxr;
  const r22 = cy * cx;
  return [
    r00 * sx, r10 * sx, r20 * sx, 0,
    r01 * sy, r11 * sy, r21 * sy, 0,
    r02 * sz, r12 * sz, r22 * sz, 0,
    tx, ty, tz, 1,
  ];
}

function mat4Basis(pos, right, up, forward, sx = 1, sy = 1, sz = 1) {
  return [
    right[0] * sx, right[1] * sx, right[2] * sx, 0,
    up[0] * sy, up[1] * sy, up[2] * sy, 0,
    forward[0] * sz, forward[1] * sz, forward[2] * sz, 0,
    pos[0], pos[1], pos[2], 1,
  ];
}

function mat4Mul(a, b) {
  const out = new Array(16);
  for (let c = 0; c < 4; c++) {
    const b0 = b[c * 4], b1 = b[c * 4 + 1], b2 = b[c * 4 + 2], b3 = b[c * 4 + 3];
    out[c * 4 + 0] = a[0] * b0 + a[4] * b1 + a[8] * b2 + a[12] * b3;
    out[c * 4 + 1] = a[1] * b0 + a[5] * b1 + a[9] * b2 + a[13] * b3;
    out[c * 4 + 2] = a[2] * b0 + a[6] * b1 + a[10] * b2 + a[14] * b3;
    out[c * 4 + 3] = a[3] * b0 + a[7] * b1 + a[11] * b2 + a[15] * b3;
  }
  return out;
}

function quatFromBasisWxyz(xAxis, yAxis, zAxis) {
  const m00 = xAxis[0], m01 = yAxis[0], m02 = zAxis[0];
  const m10 = xAxis[1], m11 = yAxis[1], m12 = zAxis[1];
  const m20 = xAxis[2], m21 = yAxis[2], m22 = zAxis[2];
  const tr = m00 + m11 + m22;
  let w, x, y, z;
  if (tr > 0) {
    const s = Math.sqrt(tr + 1.0) * 2;
    w = 0.25 * s;
    x = (m21 - m12) / s;
    y = (m02 - m20) / s;
    z = (m10 - m01) / s;
  } else if (m00 > m11 && m00 > m22) {
    const s = Math.sqrt(1.0 + m00 - m11 - m22) * 2;
    w = (m21 - m12) / s;
    x = 0.25 * s;
    y = (m01 + m10) / s;
    z = (m02 + m20) / s;
  } else if (m11 > m22) {
    const s = Math.sqrt(1.0 + m11 - m00 - m22) * 2;
    w = (m02 - m20) / s;
    x = (m01 + m10) / s;
    y = 0.25 * s;
    z = (m12 + m21) / s;
  } else {
    const s = Math.sqrt(1.0 + m22 - m00 - m11) * 2;
    w = (m10 - m01) / s;
    x = (m02 + m20) / s;
    y = (m12 + m21) / s;
    z = 0.25 * s;
  }
  const n = Math.hypot(w, x, y, z) || 1;
  return [w / n, x / n, y / n, z / n];
}

// ---------------------------------------------------------------------------
// Procedural Geometry & Scene Stream Builder (12 floats per vertex, CCW)
// ---------------------------------------------------------------------------

function pushVert(v, px, py, pz, nx, ny, nz, u, tv) {
  v.push(px, py, pz, nx, ny, nz, u, tv, 1, 1, 1, 1);
}

function makeBox(sx, sy, sz) {
  const hx = sx * 0.5, hy = sy * 0.5, hz = sz * 0.5;
  const v = [], idx = [];
  const faces = [
    [[0, 0, 1],  [-hx, -hy, hz], [hx, -hy, hz], [hx, hy, hz], [-hx, hy, hz]],
    [[0, 0, -1], [hx, -hy, -hz], [-hx, -hy, -hz], [-hx, hy, -hz], [hx, hy, -hz]],
    [[1, 0, 0],  [hx, -hy, hz], [hx, -hy, -hz], [hx, hy, -hz], [hx, hy, hz]],
    [[-1, 0, 0], [-hx, -hy, -hz], [-hx, -hy, hz], [-hx, hy, hz], [-hx, hy, -hz]],
    [[0, 1, 0],  [-hx, hy, hz], [hx, hy, hz], [hx, hy, -hz], [-hx, hy, -hz]],
    [[0, -1, 0], [-hx, -hy, -hz], [hx, -hy, -hz], [hx, -hy, hz], [-hx, -hy, hz]],
  ];
  const uvs = [[0, 0], [1, 0], [1, 1], [0, 1]];
  for (const [n, a, b, c, d] of faces) {
    const base = v.length / 12;
    const pts = [a, b, c, d];
    for (let k = 0; k < 4; k++) {
      pushVert(v, pts[k][0], pts[k][1], pts[k][2], n[0], n[1], n[2], uvs[k][0], uvs[k][1]);
    }
    idx.push(base, base + 1, base + 2, base, base + 2, base + 3);
  }
  return { vertices: v, indices: idx };
}

function makeSphere(radius, segU = 40, segV = 28) {
  const v = [], idx = [];
  const stride = segU + 1;
  for (let j = 0; j <= segV; j++) {
    const tv = j / segV;
    const theta = tv * Math.PI;
    const sinT = Math.sin(theta), cosT = Math.cos(theta);
    for (let i = 0; i <= segU; i++) {
      const u = i / segU;
      const phi = u * TAU;
      const nx = sinT * Math.cos(phi);
      const ny = cosT;
      const nz = sinT * Math.sin(phi);
      pushVert(v, nx * radius, ny * radius, nz * radius, nx, ny, nz, u, tv);
    }
  }
  for (let j = 0; j < segV; j++) {
    for (let i = 0; i < segU; i++) {
      const a = j * stride + i;
      const b = a + 1;
      const c = a + stride + 1;
      const d = a + stride;
      if (j > 0) idx.push(a, b, c);
      if (j < segV - 1) idx.push(a, c, d);
    }
  }
  return { vertices: v, indices: idx };
}

function makeHollowShell(rInner, rOuter, segU = 52, segV = 34) {
  const v = [], idx = [];
  const stride = segU + 1;
  // Outer wall
  const outerBase = 0;
  for (let j = 0; j <= segV; j++) {
    const tv = j / segV;
    const theta = tv * Math.PI;
    const sinT = Math.sin(theta), cosT = Math.cos(theta);
    for (let i = 0; i <= segU; i++) {
      const u = i / segU;
      const phi = u * TAU;
      const nx = sinT * Math.cos(phi), ny = cosT, nz = sinT * Math.sin(phi);
      pushVert(v, nx * rOuter, ny * rOuter, nz * rOuter, nx, ny, nz, u, tv);
    }
  }
  for (let j = 0; j < segV; j++) {
    for (let i = 0; i < segU; i++) {
      const a = outerBase + j * stride + i;
      const b = a + 1, c = a + stride + 1, d = a + stride;
      if (j > 0) idx.push(a, b, c);
      if (j < segV - 1) idx.push(a, c, d);
    }
  }
  // Inner wall (inward normals, reversed winding)
  const innerBase = v.length / 12;
  for (let j = 0; j <= segV; j++) {
    const tv = j / segV;
    const theta = tv * Math.PI;
    const sinT = Math.sin(theta), cosT = Math.cos(theta);
    for (let i = 0; i <= segU; i++) {
      const u = i / segU;
      const phi = u * TAU;
      const nx = sinT * Math.cos(phi), ny = cosT, nz = sinT * Math.sin(phi);
      pushVert(v, nx * rInner, ny * rInner, nz * rInner, -nx, -ny, -nz, u, tv);
    }
  }
  for (let j = 0; j < segV; j++) {
    for (let i = 0; i < segU; i++) {
      const a = innerBase + j * stride + i;
      const b = a + 1, c = a + stride + 1, d = a + stride;
      if (j > 0) idx.push(a, c, b);
      if (j < segV - 1) idx.push(a, d, c);
    }
  }
  return { vertices: v, indices: idx };
}

function makeTorus(R, r, segU = 72, segV = 24) {
  const v = [], idx = [];
  const stride = segV + 1;
  for (let i = 0; i <= segU; i++) {
    const u = i / segU;
    const cu = Math.cos(u * TAU), su = Math.sin(u * TAU);
    for (let j = 0; j <= segV; j++) {
      const tv = j / segV;
      const cv = Math.cos(tv * TAU), sv = Math.sin(tv * TAU);
      const rad = R + r * cv;
      pushVert(v, rad * cu, r * sv, rad * su, cv * cu, sv, cv * su, u, tv);
    }
  }
  for (let i = 0; i < segU; i++) {
    for (let j = 0; j < segV; j++) {
      const a = i * stride + j;
      const b = (i + 1) * stride + j;
      const c = (i + 1) * stride + j + 1;
      const d = i * stride + j + 1;
      idx.push(a, c, b, a, d, c);
    }
  }
  return { vertices: v, indices: idx };
}

function makeTorusKnot(p, q, R, tube, segU = 144, segV = 32) {
  const evalKnot = t => {
    const qt = q * t, pt = p * t;
    const r = R * (0.64 + 0.36 * Math.cos(qt));
    return [r * Math.cos(pt), R * 0.42 * Math.sin(qt), r * Math.sin(pt)];
  };
  const v = [], idx = [];
  const stride = segV + 1;
  const eps = 1e-4;
  for (let i = 0; i <= segU; i++) {
    const u = i / segU;
    const t = u * TAU;
    const c = evalKnot(t);
    const cNext = evalKnot(t + eps);
    const cPrev = evalKnot(t - eps);
    const T = normalize3([cNext[0] - cPrev[0], cNext[1] - cPrev[1], cNext[2] - cPrev[2]]);
    let ref = normalize3([c[0], c[1] + 0.25, c[2]]);
    if (Math.abs(dot3(T, ref)) > 0.96) ref = [0, 1, 0];
    const B = normalize3(cross3(T, ref));
    const N = normalize3(cross3(B, T));
    for (let j = 0; j <= segV; j++) {
      const tv = j / segV;
      const a = tv * TAU;
      const ca = Math.cos(a), sa = Math.sin(a);
      const nx = N[0] * ca + B[0] * sa;
      const ny = N[1] * ca + B[1] * sa;
      const nz = N[2] * ca + B[2] * sa;
      pushVert(
        v,
        c[0] + nx * tube,
        c[1] + ny * tube,
        c[2] + nz * tube,
        nx, ny, nz,
        u * 4.0, tv * 2.0,
      );
    }
  }
  for (let i = 0; i < segU; i++) {
    for (let j = 0; j < segV; j++) {
      const a = i * stride + j;
      const b = (i + 1) * stride + j;
      const c = (i + 1) * stride + j + 1;
      const d = i * stride + j + 1;
      idx.push(a, c, b, a, d, c);
    }
  }
  return { vertices: v, indices: idx };
}

function makeCylinder(rTop, rBot, height, segs = 36, fluteAmp = 0, fluteCount = 0) {
  const v = [], idx = [];
  const half = height * 0.5;
  const slope = (rBot - rTop) / Math.max(height, 1e-4);
  const radAt = (baseR, a) => baseR * (1 + fluteAmp * Math.cos(a * fluteCount));
  const dRadAt = (baseR, a) => -baseR * fluteAmp * fluteCount * Math.sin(a * fluteCount);
  const baseSide = 0;
  for (let j = 0; j <= 1; j++) {
    const y = j === 0 ? half : -half;
    const baseR = j === 0 ? rTop : rBot;
    for (let i = 0; i <= segs; i++) {
      const u = i / segs;
      const a = u * TAU;
      const ca = Math.cos(a), sa = Math.sin(a);
      const rad = fluteCount > 0 ? radAt(baseR, a) : baseR;
      const dr = fluteCount > 0 ? dRadAt(baseR, a) : 0;
      const tx = dr * ca - rad * sa;
      const tz = dr * sa + rad * ca;
      const n = normalize3([tz, slope * Math.hypot(tx, tz), -tx]);
      pushVert(v, rad * ca, y, rad * sa, n[0], n[1], n[2], u, j);
    }
  }
  const stride = segs + 1;
  for (let i = 0; i < segs; i++) {
    const a = baseSide + i;
    const b = a + 1;
    const c = a + stride + 1;
    const d = a + stride;
    idx.push(a, b, c, a, c, d);
  }
  // Top cap (+Y)
  if (rTop > 1e-4) {
    const cIdx = v.length / 12;
    pushVert(v, 0, half, 0, 0, 1, 0, 0.5, 0.5);
    const ring = v.length / 12;
    for (let i = 0; i <= segs; i++) {
      const a = (i / segs) * TAU;
      const rad = fluteCount > 0 ? radAt(rTop, a) : rTop;
      pushVert(v, rad * Math.cos(a), half, rad * Math.sin(a), 0, 1, 0, 0.5 + 0.5 * Math.cos(a), 0.5 + 0.5 * Math.sin(a));
    }
    for (let i = 0; i < segs; i++) idx.push(cIdx, ring + i + 1, ring + i);
  }
  // Bottom cap (-Y)
  if (rBot > 1e-4) {
    const cIdx = v.length / 12;
    pushVert(v, 0, -half, 0, 0, -1, 0, 0.5, 0.5);
    const ring = v.length / 12;
    for (let i = 0; i <= segs; i++) {
      const a = (i / segs) * TAU;
      const rad = fluteCount > 0 ? radAt(rBot, a) : rBot;
      pushVert(v, rad * Math.cos(a), -half, rad * Math.sin(a), 0, -1, 0, 0.5 + 0.5 * Math.cos(a), 0.5 + 0.5 * Math.sin(a));
    }
    for (let i = 0; i < segs; i++) idx.push(cIdx, ring + i, ring + i + 1);
  }
  return { vertices: v, indices: idx };
}

function makeLathe(profile, segs = 48) {
  // profile: array of [r, y, nr, ny] ordered bottom to top (supports crisp hard-bevel segments)
  const v = [], idx = [];
  const stride = segs + 1;
  for (let k = 0; k < profile.length; k++) {
    const [r, y, nr, ny] = profile[k];
    const tv = k / Math.max(1, profile.length - 1);
    for (let i = 0; i <= segs; i++) {
      const u = i / segs;
      const a = u * TAU;
      const ca = Math.cos(a), sa = Math.sin(a);
      pushVert(v, r * ca, y, r * sa, nr * ca, ny, nr * sa, u, tv);
    }
  }
  for (let k = 0; k < profile.length - 1; k++) {
    for (let i = 0; i < segs; i++) {
      const a = k * stride + i;
      const b = a + 1;
      const c = (k + 1) * stride + i + 1;
      const d = (k + 1) * stride + i;
      idx.push(a, d, c, a, c, b);
    }
  }
  return { vertices: v, indices: idx };
}

function makeBeveledDisk(radius, height, bevel = 0.04, segs = 64) {
  const h = height * 0.5;
  const b = Math.min(bevel, radius * 0.25, h * 0.45);
  const s = Math.SQRT1_2;
  return makeLathe([
    [0.001, -h, 0, -1],
    [radius - b, -h, 0, -1],
    [radius - b, -h, s, -s],
    [radius, -h + b, s, -s],
    [radius, -h + b, 1, 0],
    [radius, h - b, 1, 0],
    [radius, h - b, s, s],
    [radius - b, h, s, s],
    [radius - b, h, 0, 1],
    [0.001, h, 0, 1],
  ], segs);
}

function makeRingBand(rInner, rOuter, height, segs = 64) {
  const h = height * 0.5;
  return makeLathe([
    [rInner, -h, 0, -1],
    [rOuter, -h, 0, -1],
    [rOuter, -h, 1, 0],
    [rOuter, h, 1, 0],
    [rOuter, h, 0, 1],
    [rInner, h, 0, 1],
    [rInner, h, -1, 0],
    [rInner, -h, -1, 0],
  ], segs);
}

function makeArch(radius, width, depth, segs = 40) {
  const v = [], idx = [];
  const rIn = radius - width * 0.5;
  const rOut = radius + width * 0.5;
  const hz = depth * 0.5;
  const addQuad = (p0, p1, p2, p3, n) => {
    const base = v.length / 12;
    pushVert(v, p0[0], p0[1], p0[2], n[0], n[1], n[2], 0, 0);
    pushVert(v, p1[0], p1[1], p1[2], n[0], n[1], n[2], 1, 0);
    pushVert(v, p2[0], p2[1], p2[2], n[0], n[1], n[2], 1, 1);
    pushVert(v, p3[0], p3[1], p3[2], n[0], n[1], n[2], 0, 1);
    idx.push(base, base + 1, base + 2, base, base + 2, base + 3);
  };
  for (let i = 0; i < segs; i++) {
    const a0 = (i / segs) * Math.PI;
    const a1 = ((i + 1) / segs) * Math.PI;
    const c0 = Math.cos(a0), s0 = Math.sin(a0);
    const c1 = Math.cos(a1), s1 = Math.sin(a1);
    const o0f = [rOut * c0, rOut * s0, hz], o1f = [rOut * c1, rOut * s1, hz];
    const i0f = [rIn * c0, rIn * s0, hz], i1f = [rIn * c1, rIn * s1, hz];
    const o0b = [rOut * c0, rOut * s0, -hz], o1b = [rOut * c1, rOut * s1, -hz];
    const i0b = [rIn * c0, rIn * s0, -hz], i1b = [rIn * c1, rIn * s1, -hz];
    // Front (+Z) & Back (-Z)
    addQuad(i0f, o0f, o1f, i1f, [0, 0, 1]);
    addQuad(o0b, i0b, i1b, o1b, [0, 0, -1]);
    // Outer & Inner rims
    const cm = Math.cos((a0 + a1) * 0.5), sm = Math.sin((a0 + a1) * 0.5);
    addQuad(o0b, o0f, o1f, o1b, [cm, sm, 0]);
    addQuad(i0f, i0b, i1b, i1f, [-cm, -sm, 0]);
  }
  return { vertices: v, indices: idx };
}

class SceneBuilder {
  constructor() {
    this.geoms = [];
    this.mats = [];
    this.insts = [];
    this.matrices = [];
  }
  addGeometry(mesh) {
    const id = this.geoms.length;
    this.geoms.push(mesh);
    return id;
  }
  addMaterial(mat) {
    const id = this.mats.length;
    this.mats.push(mat);
    return id;
  }
  addInstance(geometry, material, matrix) {
    const id = this.insts.length;
    this.insts.push({ geometry, material });
    for (let k = 0; k < 16; k++) this.matrices.push(matrix[k]);
    return id;
  }
  uploadTo(targetViewer) {
    let totalV = 0, totalI = 0;
    const geomMeta = [];
    for (const g of this.geoms) {
      const vc = g.vertices.length / 12;
      const ic = g.indices.length;
      geomMeta.push({ vertex_count: vc, index_count: ic });
      totalV += g.vertices.length;
      totalI += ic;
    }
    const vertices = new Float32Array(totalV);
    const indices = new Uint32Array(totalI);
    let vOff = 0, iOff = 0;
    for (const g of this.geoms) {
      vertices.set(g.vertices, vOff);
      vOff += g.vertices.length;
      indices.set(g.indices, iOff);
      iOff += g.indices.length;
    }
    const matrices = new Float32Array(this.matrices);
    const layout = JSON.stringify({
      geometries: geomMeta,
      materials: this.mats,
      textures: [],
      instances: this.insts,
    });
    targetViewer.upload(layout, vertices, indices, new Uint8Array(0), matrices);
    return new Float32Array(matrices);
  }
}

// ---------------------------------------------------------------------------
// Curated KSL Material Shader Graph for World 3 (KSL Shader Forge)
// ---------------------------------------------------------------------------

function buildKslForgeGraph() {
  const n = (id, op) => ({ id, op });
  const flt = (id, value) => n(id, { type: 'float', value });
  const vec2 = (id, value) => n(id, { type: 'vec2', value });
  const vec3 = (id, value) => n(id, { type: 'vec3', value });
  return JSON.stringify({
    name: 'komyo_forge_plasma',
    kind: 'material',
    nodes: [
      // Vertex displacement branch (strictly vertex-valid inputs)
      n('wp', { type: 'world_pos' }),
      n('nrm', { type: 'normal' }),
      n('t', { type: 'time' }),
      flt('v_freq', 2.35),
      n('wp_s', { type: 'mul', a: 'wp', b: 'v_freq' }),
      vec3('v_drift_v', [0.18, 0.42, -0.22]),
      n('v_drift', { type: 'mul', a: 'v_drift_v', b: 't' }),
      n('v_p', { type: 'add', a: 'wp_s', b: 'v_drift' }),
      n('v_n3', { type: 'noise3d', p: 'v_p' }),
      flt('half', 0.5),
      n('v_nc', { type: 'sub', a: 'v_n3', b: 'half' }),
      n('wy', { type: 'swizzle', a: 'wp', mask: 'y' }),
      flt('wy_f', 3.4),
      n('wy_s', { type: 'mul', a: 'wy', b: 'wy_f' }),
      flt('tw_f', 1.45),
      n('tw_s', { type: 'mul', a: 't', b: 'tw_f' }),
      n('w_arg', { type: 'sub', a: 'wy_s', b: 'tw_s' }),
      n('w_sin', { type: 'sin', a: 'w_arg' }),
      flt('w_mix', 0.30),
      n('w_term', { type: 'mul', a: 'w_sin', b: 'w_mix' }),
      n('v_comb', { type: 'add', a: 'v_nc', b: 'w_term' }),
      flt('v_amp', 0.068),
      n('v_disp', { type: 'mul', a: 'v_comb', b: 'v_amp' }),
      n('nrm_u', { type: 'normalize', a: 'nrm' }),
      n('v_off', { type: 'mul', a: 'nrm_u', b: 'v_disp' }),

      // Fragment domain-warped FBM + Voronoi molten filaments + crisp electric-cyan Fresnel
      n('uv', { type: 'uv' }),
      flt('uv_s1_k', 5.4),
      n('uv_s1', { type: 'mul', a: 'uv', b: 'uv_s1_k' }),
      vec2('flow1_v', [0.16, -0.11]),
      n('flow1', { type: 'mul', a: 'flow1_v', b: 't' }),
      n('p_fbm', { type: 'add', a: 'uv_s1', b: 'flow1' }),
      n('fbm', { type: 'fbm2d', p: 'p_fbm', octaves: 5 }),

      flt('uv_s2_k', 7.2),
      n('uv_s2', { type: 'mul', a: 'uv', b: 'uv_s2_k' }),
      vec2('flow2_v', [-0.11, 0.14]),
      n('flow2', { type: 'mul', a: 'flow2_v', b: 't' }),
      n('uv_s2_t', { type: 'add', a: 'uv_s2', b: 'flow2' }),
      vec2('warp_dir', [1.15, -0.85]),
      n('warp_off', { type: 'mul', a: 'warp_dir', b: 'fbm' }),
      n('p_vor', { type: 'add', a: 'uv_s2_t', b: 'warp_off' }),
      n('vor', { type: 'voronoi2d', p: 'p_vor' }),
      n('vor_inv', { type: 'one_minus', a: 'vor' }),

      flt('w_vor', 0.52),
      n('field', { type: 'mix', a: 'fbm', b: 'vor_inv', c: 'w_vor' }),
      flt('e0', 0.54),
      flt('e1', 0.81),
      n('vein', { type: 'smoothstep', a: 'e0', b: 'e1', c: 'field' }),

      flt('fres_pow', 3.2),
      n('fres', { type: 'fresnel', power: 'fres_pow' }),

      vec3('c_dark', [0.015, 0.025, 0.075]),
      vec3('c_cyan', [0.04, 0.82, 1.0]),
      vec3('c_verm', [1.0, 0.22, 0.03]),
      vec3('c_gold', [1.0, 0.78, 0.24]),

      n('col_mid', { type: 'mix', a: 'c_dark', b: 'c_cyan', c: 'fres' }),
      n('base_col', { type: 'mix', a: 'col_mid', b: 'c_verm', c: 'vein' }),

      n('vein_sq', { type: 'mul', a: 'vein', b: 'vein' }),
      n('hot_tint', { type: 'mix', a: 'c_verm', b: 'c_gold', c: 'vein_sq' }),
      flt('v_gain', 2.45),
      n('v_w', { type: 'mul', a: 'vein', b: 'v_gain' }),
      n('emit_vein', { type: 'mul', a: 'hot_tint', b: 'v_w' }),

      flt('f_gain', 1.65),
      n('f_w', { type: 'mul', a: 'fres', b: 'f_gain' }),
      n('emit_rim', { type: 'mul', a: 'c_cyan', b: 'f_w' }),
      n('emissive_col', { type: 'add', a: 'emit_vein', b: 'emit_rim' }),

      flt('r_lo', 0.14),
      flt('r_hi', 0.42),
      n('rough', { type: 'mix', a: 'r_hi', b: 'r_lo', c: 'vein' }),
      flt('metal', 0.74),
    ],
    outputs: {
      vertex_offset: 'v_off',
      base_color: 'base_col',
      emissive: 'emissive_col',
      roughness: 'rough',
      metallic: 'metal',
    },
  });
}

// ---------------------------------------------------------------------------
// Deterministic 24,000-Splat Spiral Nebula Generator (World 4)
// ---------------------------------------------------------------------------

function generateNebulaSplats(count = 24000) {
  let seed = 0x51a7c0de >>> 0;
  const rand = () => {
    seed = (seed + 0x6d2b79f5) >>> 0;
    let t = Math.imul(seed ^ (seed >>> 15), 1 | seed);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
  const gauss = () => {
    const u1 = Math.max(1e-6, rand());
    const u2 = rand();
    return Math.sqrt(-2 * Math.log(u1)) * Math.cos(TAU * u2);
  };

  const positions = new Float32Array(count * 3);
  const scales = new Float32Array(count * 3);
  const rotations = new Float32Array(count * 4);
  const colors = new Float32Array(count * 3);
  const opacities = new Float32Array(count);

  const coreN = 4000;
  const armN = 14500;
  const darkN = 2000;

  for (let i = 0; i < count; i++) {
    let px, py, pz, sx, sy, sz, cr, cg, cb, op;
    let q = [1, 0, 0, 0];

    if (i < coreN) {
      // Compact fiery gold & Kyoto vermilion accretion core leaving center astrolabe clear
      const u = rand();
      const r = 0.34 + Math.pow(u, 1.45) * 0.72;
      const theta = rand() * TAU;
      const ySpread = 0.08 * (1 - (r - 0.34) / 0.9) + 0.02;
      px = r * Math.cos(theta);
      pz = r * Math.sin(theta);
      py = gauss() * ySpread;
      const tang = normalize3([-Math.sin(theta), 0, Math.cos(theta)]);
      const rad = normalize3([Math.cos(theta), 0, Math.sin(theta)]);
      q = quatFromBasisWxyz(tang, [0, 1, 0], rad);
      const szBase = 0.011 + rand() * 0.018;
      sx = szBase * 2.2;
      sy = szBase * 0.28;
      sz = szBase * 0.62;
      const t = Math.min(1, (r - 0.34) / 0.68);
      cr = 1.25 * (1 - t) + 0.92 * t;
      cg = 0.62 * (1 - t) + 0.16 * t;
      cb = 0.14 * (1 - t) + 0.05 * t;
      op = 0.09 + (1 - t) * 0.16;
    } else if (i < coreN + armN) {
      // Crisp 3-arm logarithmic spiral sapphire, electric teal, and coral filaments
      const arm = i % 3;
      const rNorm = Math.pow(rand(), 0.76);
      const r = 0.44 + rNorm * 2.02;
      const twist = 2.95 * Math.log(1 + r * 2.15);
      const spread = (0.065 + 0.135 * rNorm) * gauss();
      const theta = (arm * TAU) / 3 + twist + spread;
      const warp = 0.14 * Math.sin(2 * theta) * rNorm;
      const thick = 0.032 + 0.052 * (1 - rNorm * 0.5);
      px = r * Math.cos(theta);
      pz = r * Math.sin(theta);
      py = warp + gauss() * thick;

      const dThetaDr = 2.95 * (2.15 / (1 + r * 2.15));
      const tang = normalize3([
        Math.cos(theta) - r * dThetaDr * Math.sin(theta),
        0.06 * Math.cos(2 * theta),
        Math.sin(theta) + r * dThetaDr * Math.cos(theta),
      ]);
      const up = [0, 1, 0];
      const side = normalize3(cross3(tang, up));
      const orthoUp = normalize3(cross3(side, tang));
      q = quatFromBasisWxyz(tang, orthoUp, side);

      const base = 0.009 + rand() * 0.017 * (0.65 + 0.65 * rNorm);
      sx = base * 2.65;
      sy = base * 0.24;
      sz = base * 0.55;

      const ridge = Math.exp(-spread * spread * 24.0);
      if (rNorm < 0.30) {
        const k = rNorm / 0.30;
        cr = 0.96 * (1 - k) + 0.06 * k;
        cg = 0.24 * (1 - k) + 0.58 * k;
        cb = 0.08 * (1 - k) + 0.78 * k;
      } else if (rNorm < 0.72) {
        const k = (rNorm - 0.30) / 0.42;
        cr = 0.06 * (1 - k) + 0.08 * k;
        cg = 0.58 * (1 - k) + 0.22 * k;
        cb = 0.78 * (1 - k) + 0.92 * k;
      } else {
        const k = (rNorm - 0.72) / 0.28;
        cr = 0.08 * (1 - k) + 0.38 * k;
        cg = 0.22 * (1 - k) + 0.09 * k;
        cb = 0.92 * (1 - k) + 0.74 * k;
      }
      const boost = 0.62 + 0.68 * ridge;
      cr *= boost;
      cg *= boost;
      cb *= boost;
      op = (0.055 + 0.145 * ridge) * (1 - 0.28 * rNorm);
    } else if (i < coreN + armN + darkN) {
      // Contrasting dark cosmic dust lanes tucked along the concave inner ridge of each arm
      const arm = i % 3;
      const rNorm = Math.pow(rand(), 0.8);
      const r = 0.55 + rNorm * 1.75;
      const twist = 2.95 * Math.log(1 + r * 2.15) - 0.12;
      const theta = (arm * TAU) / 3 + twist + gauss() * 0.055;
      px = r * Math.cos(theta);
      pz = r * Math.sin(theta);
      py = 0.14 * Math.sin(2 * theta) * rNorm + gauss() * 0.025;
      const tang = normalize3([-Math.sin(theta), 0, Math.cos(theta)]);
      const rad = normalize3([Math.cos(theta), 0, Math.sin(theta)]);
      q = quatFromBasisWxyz(tang, [0, 1, 0], rad);
      const base = 0.018 + rand() * 0.022;
      sx = base * 2.1;
      sy = base * 0.35;
      sz = base * 0.7;
      cr = 0.03; cg = 0.015; cb = 0.065;
      op = 0.32 + rand() * 0.24;
    } else {
      // Razor-sharp astronomical star clusters & stellar nursery pinpoints
      const inArm = rand() < 0.72;
      if (inArm) {
        const arm = i % 3;
        const r = 0.38 + Math.pow(rand(), 0.80) * 2.15;
        const theta = (arm * TAU) / 3 + 2.95 * Math.log(1 + r * 2.15) + gauss() * 0.11;
        px = r * Math.cos(theta);
        pz = r * Math.sin(theta);
        py = 0.14 * Math.sin(2 * theta) * (r / 2.2) + gauss() * 0.08;
      } else {
        const u = rand() * 2 - 1;
        const phi = rand() * TAU;
        const rad = 1.0 + rand() * 1.85;
        const s = Math.sqrt(Math.max(0, 1 - u * u));
        px = rad * s * Math.cos(phi);
        py = rad * u * 0.65;
        pz = rad * s * Math.sin(phi);
      }
      const starSz = 0.0042 + rand() * 0.0068;
      sx = sy = sz = starSz;
      const pick = rand();
      if (pick < 0.42) {
        cr = 1.55; cg = 1.46; cb = 1.28;
      } else if (pick < 0.74) {
        cr = 1.65; cg = 0.96; cb = 0.34;
      } else {
        cr = 0.56; cg = 1.05; cb = 1.68;
      }
      op = 0.86 + rand() * 0.13;
    }

    positions[i * 3 + 0] = px;
    positions[i * 3 + 1] = py;
    positions[i * 3 + 2] = pz;
    scales[i * 3 + 0] = sx;
    scales[i * 3 + 1] = sy;
    scales[i * 3 + 2] = sz;
    rotations[i * 4 + 0] = q[0];
    rotations[i * 4 + 1] = q[1];
    rotations[i * 4 + 2] = q[2];
    rotations[i * 4 + 3] = q[3];
    colors[i * 3 + 0] = cr;
    colors[i * 3 + 1] = cg;
    colors[i * 3 + 2] = cb;
    opacities[i] = op;
  }

  return { positions, scales, rotations, colors, opacities };
}

// ---------------------------------------------------------------------------
// World Builders (Crystal, Softbox, KSL, Nebula, Section)
// ---------------------------------------------------------------------------

function buildCrystalSanctuary(v) {
  const sb = new SceneBuilder();

  const gStage = sb.addGeometry(makeBeveledDisk(2.65, 0.16, 0.04, 72));
  const gRingInner = sb.addGeometry(makeRingBand(1.16, 1.22, 0.020, 72));
  const gRingOuter = sb.addGeometry(makeRingBand(2.16, 2.22, 0.020, 80));
  const gPed1 = sb.addGeometry(makeBeveledDisk(1.02, 0.20, 0.032, 64));
  const gPed2 = sb.addGeometry(makeBeveledDisk(0.76, 0.14, 0.028, 64));
  const gCradle = sb.addGeometry(makeTorus(0.58, 0.034, 64, 20));
  const gKnot = sb.addGeometry(makeTorusKnot(2, 3, 0.66, 0.22, 144, 34));
  const gOrb = sb.addGeometry(makeSphere(0.26, 44, 30));
  const gGemFaceted = sb.addGeometry(makeSphere(0.21, 10, 7));
  const gArch = sb.addGeometry(makeArch(1.82, 0.12, 0.12, 48));
  const gPillar = sb.addGeometry(makeCylinder(0.10, 0.12, 2.15, 36, 0.06, 12));
  const gCollar = sb.addGeometry(makeBeveledDisk(0.16, 0.06, 0.014, 32));
  const gMonolith = sb.addGeometry(makeBox(0.24, 2.15, 0.11));
  const gHalo = sb.addGeometry(makeTorus(0.86, 0.044, 72, 22));
  const gLouver = sb.addGeometry(makeBox(0.09, 1.95, 0.07));

  const mFloor = sb.addMaterial({
    name: 'Polished Obsidian Stage',
    base_color: [0.025, 0.030, 0.042, 1],
    metallic: 0.25,
    roughness: 0.14,
    clearcoat: 0.80,
    clearcoat_roughness: 0.05,
  });
  const mPedestal = sb.addMaterial({
    name: 'Satin Obsidian',
    base_color: [0.018, 0.021, 0.030, 1],
    metallic: 0.36,
    roughness: 0.18,
    clearcoat: 0.60,
    clearcoat_roughness: 0.06,
  });
  const mGold = sb.addMaterial({
    name: 'Brushed Sanctuary Gold',
    base_color: [0.95, 0.70, 0.28, 1],
    metallic: 0.95,
    roughness: 0.18,
    anisotropy: 0.4,
  });
  const mIvory = sb.addMaterial({
    name: 'Gallery Ivory',
    base_color: [0.92, 0.88, 0.80, 1],
    metallic: 0.02,
    roughness: 0.32,
  });
  const mCrystalClear = sb.addMaterial({
    name: 'Optical Lead Crystal',
    base_color: [0.94, 0.98, 1.0, 1.0],
    metallic: 0.0,
    roughness: 0.015,
    transmission: 0.96,
    ior: 1.55,
    thickness: 1.9,
    attenuation_color: [0.62, 0.90, 1.0],
    attenuation_distance: 2.2,
    clearcoat: 1.0,
    clearcoat_roughness: 0.04,
    specular_intensity: 1.5,
    iridescence: 0.22,
    double_sided: true,
    blend: false,
  });
  const mCrystalAqua = sb.addMaterial({
    name: 'Aqua Optical Prism',
    base_color: [0.88, 1.0, 0.96, 1.0],
    metallic: 0.0,
    roughness: 0.015,
    transmission: 0.95,
    ior: 1.58,
    thickness: 1.8,
    attenuation_color: [0.36, 0.92, 0.86],
    attenuation_distance: 2.1,
    clearcoat: 1.0,
    clearcoat_roughness: 0.04,
    specular_intensity: 1.4,
    double_sided: true,
    blend: false,
  });
  const mCrystalAmber = sb.addMaterial({
    name: 'Amber Topaz Crystal',
    base_color: [1.0, 0.94, 0.86, 1.0],
    metallic: 0.0,
    roughness: 0.015,
    transmission: 0.95,
    ior: 1.60,
    thickness: 1.7,
    attenuation_color: [0.96, 0.72, 0.34],
    attenuation_distance: 2.0,
    clearcoat: 1.0,
    clearcoat_roughness: 0.04,
    specular_intensity: 1.4,
    double_sided: true,
    blend: false,
  });
  const mLightVermilion = sb.addMaterial({
    name: 'Vermilion Light Monolith',
    base_color: [0.95, 0.16, 0.05, 1],
    unlit: true,
    emissive: [2.2, 0.24, 0.06],
  });
  const mLightCobalt = sb.addMaterial({
    name: 'Cobalt Light Monolith',
    base_color: [0.10, 0.42, 0.98, 1],
    unlit: true,
    emissive: [0.12, 0.50, 2.45],
  });
  const mLightGold = sb.addMaterial({
    name: 'Solar Gold Halo',
    base_color: [0.98, 0.72, 0.22, 1],
    unlit: true,
    emissive: [2.0, 1.05, 0.18],
  });

  // Gallery stage & inlaid gold rings (framed cleanly inside viewport)
  sb.addInstance(gStage, mFloor, mat4TRS(0, -1.36, 0));
  sb.addInstance(gRingInner, mGold, mat4TRS(0, -1.275, 0));
  sb.addInstance(gRingOuter, mGold, mat4TRS(0, -1.275, 0));

  // Stepped obsidian & gold pedestal
  sb.addInstance(gPed1, mPedestal, mat4TRS(0, -1.18, 0));
  sb.addInstance(gPed2, mPedestal, mat4TRS(0, -1.01, 0));
  sb.addInstance(gCradle, mGold, mat4TRS(0, -0.92, 0));

  // Brushed-gold sanctuary framing arch + twin fluted obsidian pillars
  sb.addInstance(gArch, mGold, mat4TRS(0, -0.22, -1.28));
  for (const sx of [-1, 1]) {
    sb.addInstance(gPillar, mPedestal, mat4TRS(sx * 1.82, -0.20, -1.28));
    sb.addInstance(gCollar, mGold, mat4TRS(sx * 1.82, -1.24, -1.28));
    sb.addInstance(gCollar, mGold, mat4TRS(sx * 1.82, 0.85, -1.28));
  }

  // Vivid sculpted light monoliths & architectural louvers behind the crystal
  sb.addInstance(gMonolith, mLightVermilion, mat4TRS(-1.05, -0.18, -1.42, 0, 0.10, 0));
  sb.addInstance(gMonolith, mLightCobalt, mat4TRS(1.05, -0.18, -1.42, 0, -0.10, 0));
  sb.addInstance(gHalo, mLightGold, mat4TRS(0, 0.30, -1.46, Math.PI * 0.5, 0, 0));
  for (let i = -3; i <= 3; i++) {
    if (i === 0) continue;
    const mat = Math.abs(i) % 2 === 1 ? mIvory : mGold;
    sb.addInstance(gLouver, mat, mat4TRS(i * 0.30, -0.22, -1.72, 0, 0, 0));
  }

  // Hero optical crystal torus-knot + flanking crystal orbs (animated indices)
  const knotIdx = sb.addInstance(gKnot, mCrystalClear, mat4TRS(0, 0.24, 0.05, 0.38, 0.52, 0.10));
  const orbLeftIdx = sb.addInstance(gOrb, mCrystalAqua, mat4TRS(-0.98, -0.54, 0.46));
  const orbRightIdx = sb.addInstance(gOrb, mCrystalAmber, mat4TRS(0.98, -0.50, 0.40));
  const gemTopIdx = sb.addInstance(gGemFaceted, mCrystalClear, mat4TRS(0.0, 1.24, 0.10, 0.4, 0.2, 0.3));

  const matrices = sb.uploadTo(v);
  return {
    matrices,
    animate(t) {
      matrices.set(mat4TRS(0, 0.24 + 0.06 * Math.sin(t * 0.9), 0.05, 0.38 + 0.14 * Math.sin(t * 0.5), 0.52 + t * 0.32, 0.10), knotIdx * 16);
      matrices.set(mat4TRS(-0.98, -0.54 + 0.08 * Math.sin(t * 1.1 + 1.0), 0.46, 0, t * 0.4, 0), orbLeftIdx * 16);
      matrices.set(mat4TRS(0.98, -0.50 + 0.08 * Math.cos(t * 1.0), 0.40, 0, -t * 0.35, 0), orbRightIdx * 16);
      matrices.set(mat4TRS(0.0, 1.24 + 0.06 * Math.sin(t * 1.3), 0.10, 0.4 + t * 0.5, 0.2 + t * 0.6, 0.3), gemTopIdx * 16);
      v.setTransforms(matrices);
    },
  };
}

function buildSoftboxStudio(v) {
  const sb = new SceneBuilder();

  const gFloor = sb.addGeometry(makeBox(8.6, 0.16, 7.6));
  const gFloorTrim = sb.addGeometry(makeRingBand(1.25, 1.32, 0.018, 72));
  const gPedestal = sb.addGeometry(makeBeveledDisk(0.95, 0.28, 0.04, 64));
  const gKnot = sb.addGeometry(makeTorusKnot(3, 4, 0.74, 0.20, 152, 32));
  const gCol = sb.addGeometry(makeCylinder(0.18, 0.20, 2.55, 44, 0.075, 14));
  const gColBase = sb.addGeometry(makeBeveledDisk(0.26, 0.10, 0.02, 32));
  const gPanel = sb.addGeometry(makeBox(1.52, 2.78, 0.03));
  const gPanelFrame = sb.addGeometry(makeBox(1.66, 2.92, 0.06));
  const gCenterPanel = sb.addGeometry(makeBox(1.64, 2.96, 0.03));
  const gCenterFrame = sb.addGeometry(makeBox(1.78, 3.10, 0.06));

  const mFloor = sb.addMaterial({
    name: 'Anodized Studio Floor',
    base_color: [0.042, 0.047, 0.062, 1],
    metallic: 0.34,
    roughness: 0.16,
    clearcoat: 0.55,
    clearcoat_roughness: 0.10,
  });
  const mGold = sb.addMaterial({
    name: 'Brushed Sculpture Gold',
    base_color: [0.82, 0.50, 0.14, 1],
    metallic: 0.95,
    roughness: 0.18,
    anisotropy: 0.45,
  });
  const mTitanium = sb.addMaterial({
    name: 'Fluted Titanium',
    base_color: [0.42, 0.45, 0.52, 1],
    metallic: 0.88,
    roughness: 0.22,
  });
  const mObsidian = sb.addMaterial({
    name: 'Brushed Obsidian',
    base_color: [0.045, 0.050, 0.065, 1],
    metallic: 0.76,
    roughness: 0.24,
  });
  const mBezel = sb.addMaterial({
    name: 'Softbox Housing',
    base_color: [0.022, 0.024, 0.030, 1],
    metallic: 0.6,
    roughness: 0.45,
  });
  const mRedBox = sb.addMaterial({
    name: 'Vermilion Diffuser',
    base_color: [0.95, 0.14, 0.05, 1],
    emissive: [0.82, 0.08, 0.02],
    unlit: true,
  });
  const mGreenBox = sb.addMaterial({
    name: 'Jade Diffuser',
    base_color: [0.04, 0.76, 0.40, 1],
    emissive: [0.04, 0.60, 0.32],
    unlit: true,
  });
  const mBlueBox = sb.addMaterial({
    name: 'Sapphire Diffuser',
    base_color: [0.10, 0.32, 0.95, 1],
    emissive: [0.08, 0.30, 0.88],
    unlit: true,
  });

  // Wide semi-glossy architectural studio floor + brass ring inlay
  sb.addInstance(gFloor, mFloor, mat4TRS(0, -1.23, 0.3));
  sb.addInstance(gFloorTrim, mGold, mat4TRS(0, -1.142, 0));
  sb.addInstance(gPedestal, mObsidian, mat4TRS(0, -1.01, 0));

  // Hero braided brushed-gold torus-knot centerpiece
  const knotIdx = sb.addInstance(gKnot, mGold, mat4TRS(0, 0.24, 0, 0.24, 0.32, 0));

  // Fluted architectural colonnade catching vivid tri-color LTC streaks
  const colPositions = [
    [-2.45, 0.2], [-3.25, -0.95], [2.45, 0.2], [3.25, -0.95],
  ];
  for (let i = 0; i < colPositions.length; i++) {
    const [cx, cz] = colPositions[i];
    const mat = i % 2 === 0 ? mTitanium : mObsidian;
    sb.addInstance(gCol, mat, mat4TRS(cx, 0.12, cz));
    sb.addInstance(gColBase, mGold, mat4TRS(cx, -1.10, cz));
    sb.addInstance(gColBase, mGold, mat4TRS(cx, 1.40, cz));
  }

  // Helper to place a softbox housing + luminous diffuser panel behind each LTC RectAreaLight
  const placeSoftbox = (pos, dir, right, up, panelGeom, frameGeom, diffMat) => {
    const d = normalize3(dir), r = normalize3(right), u = normalize3(up);
    const panelPos = [pos[0] - d[0] * 0.05, pos[1] - d[1] * 0.05, pos[2] - d[2] * 0.05];
    const framePos = [pos[0] - d[0] * 0.095, pos[1] - d[1] * 0.095, pos[2] - d[2] * 0.095];
    sb.addInstance(panelGeom, diffMat, mat4Basis(panelPos, r, u, d));
    sb.addInstance(frameGeom, mBezel, mat4Basis(framePos, r, u, d));
  };

  for (const sbDef of SOFTBOX_LIGHTS) {
    if (sbDef.kind !== 'area') continue;
    if (sbDef.tag === 'left') {
      placeSoftbox(sbDef.position, sbDef.direction, sbDef.area_right, sbDef.area_up, gPanel, gPanelFrame, mRedBox);
    } else if (sbDef.tag === 'center') {
      placeSoftbox(sbDef.position, sbDef.direction, sbDef.area_right, sbDef.area_up, gCenterPanel, gCenterFrame, mGreenBox);
    } else if (sbDef.tag === 'right') {
      placeSoftbox(sbDef.position, sbDef.direction, sbDef.area_right, sbDef.area_up, gPanel, gPanelFrame, mBlueBox);
    }
  }

  const matrices = sb.uploadTo(v);
  return {
    matrices,
    animate(t) {
      matrices.set(mat4TRS(0, 0.24, 0, 0.24 + 0.12 * Math.sin(t * 0.5), 0.32 + t * 0.38, 0.08 * Math.cos(t * 0.4)), knotIdx * 16);
      v.setTransforms(matrices);
    },
  };
}

function buildKslForge(v) {
  const sb = new SceneBuilder();

  const gCore = sb.addGeometry(makeTorusKnot(2, 3, 0.86, 0.27, 160, 36));
  const gRing1 = sb.addGeometry(makeTorus(1.48, 0.066, 84, 22));
  const gRing2 = sb.addGeometry(makeTorus(1.80, 0.056, 88, 20));
  const gRing3 = sb.addGeometry(makeTorus(2.10, 0.048, 92, 18));
  const gNode = sb.addGeometry(makeSphere(0.064, 24, 16));
  const gStandoff = sb.addGeometry(makeCylinder(0.022, 0.028, 0.11, 12));
  const gFin = sb.addGeometry(makeBox(0.18, 0.052, 0.088));

  const mKsl = sb.addMaterial({
    name: 'KSL Plasma Forge',
    base_color: [0.1, 0.4, 0.8, 1],
    metallic: 0.74,
    roughness: 0.24,
    custom_shader: 0,
    custom_params: [1, 0, 0, 0, 0, 0, 0, 0],
  });
  const mObsidian = sb.addMaterial({
    name: 'Containment Slate',
    base_color: [0.16, 0.20, 0.28, 1],
    metallic: 0.85,
    roughness: 0.26,
    clearcoat: 0.65,
    clearcoat_roughness: 0.08,
  });
  const mGold = sb.addMaterial({
    name: 'Gilded Collar',
    base_color: [0.94, 0.68, 0.26, 1],
    metallic: 0.94,
    roughness: 0.22,
  });
  const mCyanNode = sb.addMaterial({
    name: 'Cyan Capacitor',
    base_color: [0.16, 0.86, 1.0, 1],
    unlit: true,
    emissive: [0.35, 1.85, 2.75],
  });
  const mVermNode = sb.addMaterial({
    name: 'Solar Capacitor',
    base_color: [1.0, 0.40, 0.12, 1],
    unlit: true,
    emissive: [2.45, 0.82, 0.16],
  });

  const coreIdx = sb.addInstance(gCore, mKsl, mat4TRS(0, 0, 0, 0.24, 0.36, 0.06));

  const ringDefs = [
    { geom: gRing1, radius: 1.48, tube: 0.066, count: 8, baseRot: [0.55, 0.20, 0.30], speed: [0.22, 0.35, -0.15], nodeMat: mCyanNode },
    { geom: gRing2, radius: 1.80, tube: 0.056, count: 12, baseRot: [-0.72, 0.45, -0.40], speed: [-0.18, 0.26, 0.24], nodeMat: mVermNode },
    { geom: gRing3, radius: 2.10, tube: 0.048, count: 12, baseRot: [1.18, -0.35, 0.62], speed: [0.14, -0.22, 0.19], nodeMat: mCyanNode },
  ];

  const groups = [];
  for (const rd of ringDefs) {
    const frameM = mat4TRS(0, 0, 0, rd.baseRot[0], rd.baseRot[1], rd.baseRot[2]);
    const items = [];
    const ringInst = sb.addInstance(rd.geom, mObsidian, frameM);
    items.push({ index: ringInst, local: mat4TRS(0, 0, 0) });
    for (let k = 0; k < rd.count; k++) {
      const a = (k / rd.count) * TAU;
      const ca = Math.cos(a), sa = Math.sin(a);
      if (k % 3 === 0) {
        // Mount glowing beacon cleanly OUTSIDE the ring tube on a golden radial standoff
        const rPin = rd.radius + rd.tube + 0.032;
        const rOrb = rd.radius + rd.tube + 0.115;
        const localPin = mat4TRS(rPin * ca, 0, rPin * sa, 0, -a, Math.PI * 0.5);
        const pinIdx = sb.addInstance(gStandoff, mGold, mat4Mul(frameM, localPin));
        items.push({ index: pinIdx, local: localPin });
        const localOrb = mat4TRS(rOrb * ca, 0, rOrb * sa, 0, -a, 0);
        const orbIdx = sb.addInstance(gNode, rd.nodeMat, mat4Mul(frameM, localOrb));
        items.push({ index: orbIdx, local: localOrb });
      } else {
        const localFin = mat4TRS(rd.radius * ca, 0, rd.radius * sa, 0, -a, 0);
        const finIdx = sb.addInstance(gFin, mGold, mat4Mul(frameM, localFin));
        items.push({ index: finIdx, local: localFin });
      }
    }
    groups.push({ rd, items });
  }

  v.setCustomShader(0, buildKslForgeGraph());
  const matrices = sb.uploadTo(v);
  return {
    matrices,
    animate(t) {
      matrices.set(mat4TRS(0, 0, 0, 0.24 + 0.10 * Math.sin(t * 0.4), 0.36 + t * 0.22, 0.06), coreIdx * 16);
      for (const g of groups) {
        const b = g.rd.baseRot, s = g.rd.speed;
        const frameM = mat4TRS(0, 0, 0, b[0] + s[0] * t, b[1] + s[1] * t, b[2] + s[2] * t);
        for (const item of g.items) {
          matrices.set(mat4Mul(frameM, item.local), item.index * 16);
        }
      }
      v.setTransforms(matrices);
    },
  };
}

function buildGaussianNebula(v) {
  const sb = new SceneBuilder();

  const gCore = sb.addGeometry(makeSphere(0.20, 32, 24));
  const gMeridian1 = sb.addGeometry(makeTorus(0.42, 0.016, 64, 16));
  const gMeridian2 = sb.addGeometry(makeTorus(0.58, 0.014, 64, 16));
  const gOuterCompass = sb.addGeometry(makeTorus(2.48, 0.014, 96, 14));
  const gMarker = sb.addGeometry(makeBox(0.08, 0.016, 0.024));

  const mSunCore = sb.addMaterial({
    name: 'Celestial Core',
    base_color: [1.0, 0.86, 0.45, 1],
    metallic: 0.4,
    roughness: 0.16,
    emissive: [2.8, 1.75, 0.55],
  });
  const mGold = sb.addMaterial({
    name: 'Astrolabe Gold',
    base_color: [0.95, 0.72, 0.30, 1],
    metallic: 0.96,
    roughness: 0.18,
  });

  sb.addInstance(gCore, mSunCore, mat4TRS(0, 0, 0));
  const m1Idx = sb.addInstance(gMeridian1, mGold, mat4TRS(0, 0, 0, 0.65, 0.2, 0.3));
  const m2Idx = sb.addInstance(gMeridian2, mGold, mat4TRS(0, 0, 0, -0.82, 0.5, -0.4));
  sb.addInstance(gOuterCompass, mGold, mat4TRS(0, 0, 0));
  for (let i = 0; i < 12; i++) {
    const a = (i / 12) * TAU;
    sb.addInstance(gMarker, mGold, mat4TRS(2.48 * Math.cos(a), 0, 2.48 * Math.sin(a), 0, -a, 0));
  }

  const matrices = sb.uploadTo(v);
  const cloud = generateNebulaSplats(24000);
  const info = JSON.parse(v.setRawSplats(
    cloud.positions,
    cloud.scales,
    cloud.rotations,
    cloud.colors,
    cloud.opacities,
  ));
  activeSplatCount = info.count;

  return {
    matrices,
    animate(t) {
      matrices.set(mat4TRS(0, 0, 0, 0.65 + t * 0.32, 0.2 + t * 0.45, 0.3), m1Idx * 16);
      matrices.set(mat4TRS(0, 0, 0, -0.82 - t * 0.24, 0.5 - t * 0.38, -0.4 + t * 0.18), m2Idx * 16);
      v.setTransforms(matrices);
    },
  };
}

function buildSectionCut(v) {
  const sb = new SceneBuilder();

  const gOuterShell = sb.addGeometry(makeHollowShell(1.50, 1.66, 60, 40));
  const gBrassShell = sb.addGeometry(makeHollowShell(1.14, 1.27, 56, 36));
  const gVermShell = sb.addGeometry(makeHollowShell(0.76, 0.89, 52, 34));
  const gCoreSphere = sb.addGeometry(makeSphere(0.32, 36, 26));
  const gCoreKnot = sb.addGeometry(makeTorusKnot(2, 3, 0.42, 0.085, 112, 24));
  const gFlange = sb.addGeometry(makeTorus(1.66, 0.048, 72, 18));
  const gRib = sb.addGeometry(makeTorus(1.38, 0.042, 64, 16));
  const gInnerRib = sb.addGeometry(makeTorus(1.01, 0.034, 56, 14));
  const gStrut = sb.addGeometry(makeCylinder(0.038, 0.038, 0.64, 16));
  const gBoss = sb.addGeometry(makeCylinder(0.065, 0.065, 0.08, 18));
  const gBase = sb.addGeometry(makeBeveledDisk(1.32, 0.20, 0.035, 64));
  const gFootRing = sb.addGeometry(makeTorus(0.95, 0.045, 64, 18));

  const mObsidian = sb.addMaterial({
    name: 'Armored Obsidian Casing',
    base_color: [0.018, 0.022, 0.032, 1],
    metallic: 0.54,
    roughness: 0.20,
    clearcoat: 0.72,
    clearcoat_roughness: 0.07,
    double_sided: true,
  });
  const mBrass = sb.addMaterial({
    name: 'Machined Brushed Brass',
    base_color: [0.82, 0.58, 0.22, 1],
    metallic: 0.92,
    roughness: 0.26,
    double_sided: true,
  });
  const mVermilion = sb.addMaterial({
    name: 'Vermilion Resonance Chamber',
    base_color: [0.85, 0.06, 0.025, 1],
    metallic: 0.16,
    roughness: 0.16,
    clearcoat: 1.0,
    clearcoat_roughness: 0.05,
    double_sided: true,
  });
  const mPorcelain = sb.addMaterial({
    name: 'Porcelain Insulator',
    base_color: [0.95, 0.90, 0.80, 1],
    metallic: 0.02,
    roughness: 0.24,
    double_sided: true,
  });
  const mGoldCore = sb.addMaterial({
    name: 'Radiant Gold Core',
    base_color: [1.0, 0.74, 0.22, 1],
    metallic: 0.88,
    roughness: 0.16,
    emissive: [1.55, 0.82, 0.16],
    double_sided: true,
  });

  // 3 concentric hollow precision shells
  sb.addInstance(gOuterShell, mObsidian, mat4TRS(0, 0, 0));
  sb.addInstance(gBrassShell, mBrass, mat4TRS(0, 0, 0));
  sb.addInstance(gVermShell, mVermilion, mat4TRS(0, 0, 0));

  // External flanges & precision rivets
  sb.addInstance(gFlange, mBrass, mat4TRS(0, 0, 0));
  sb.addInstance(gFlange, mBrass, mat4TRS(0, 0, 0, Math.PI * 0.5, 0, 0));
  sb.addInstance(gFlange, mBrass, mat4TRS(0, 0, 0, Math.PI * 0.5, Math.PI * 0.5, 0));

  // Internal structural bulkhead ribs & porcelain collars between shells
  sb.addInstance(gRib, mBrass, mat4TRS(0, 0, 0));
  sb.addInstance(gRib, mBrass, mat4TRS(0, 0, 0, Math.PI * 0.5, 0.5, 0));
  sb.addInstance(gInnerRib, mPorcelain, mat4TRS(0, 0, 0, 0.3, 0, 0));
  sb.addInstance(gInnerRib, mPorcelain, mat4TRS(0, 0, 0, Math.PI * 0.5, -0.4, 0));

  // Radial precision struts bridging shells
  for (let i = 0; i < 6; i++) {
    const a = (i / 6) * TAU;
    sb.addInstance(gStrut, mPorcelain, mat4TRS(1.18 * Math.cos(a), 0, 1.18 * Math.sin(a), 0, -a, Math.PI * 0.5));
    sb.addInstance(gBoss, mBrass, mat4TRS(1.66 * Math.cos(a), 0, 1.66 * Math.sin(a), 0, -a, Math.PI * 0.5));
  }

  // Sculpted cradle base below the sphere
  sb.addInstance(gBase, mObsidian, mat4TRS(0, -1.86, 0));
  sb.addInstance(gFootRing, mBrass, mat4TRS(0, -1.72, 0));

  // Central radiant gold core
  sb.addInstance(gCoreSphere, mGoldCore, mat4TRS(0, 0, 0));
  const coreKnotIdx = sb.addInstance(gCoreKnot, mGoldCore, mat4TRS(0, 0, 0, 0.35, 0.25, 0));

  const matrices = sb.uploadTo(v);
  return {
    matrices,
    animate(t) {
      matrices.set(mat4TRS(0, 0, 0, 0.35 + t * 0.42, 0.25 + t * 0.65, t * 0.22), coreKnotIdx * 16);
      v.setTransforms(matrices);
      if (cutEnabled && !cutManual) {
        const d = 0.28 + 0.58 * Math.sin(t * 0.55);
        cutHeight = d;
        applyClipPlane(true, d);
        syncStudioUi();
      }
    },
  };
}

// ---------------------------------------------------------------------------
// Lighting & Environment Presets (Studio, Sunset, Moon, Ink)
// ---------------------------------------------------------------------------

function makeAreaLight(tag, pos, target, width, height, color, intensity, range = 22.0) {
  const dir = normalize3([target[0] - pos[0], target[1] - pos[1], target[2] - pos[2]]);
  const refUp = Math.abs(dir[1]) > 0.92 ? [0, 0, -1] : [0, 1, 0];
  const right = normalize3(cross3(dir, refUp));
  const up = normalize3(cross3(right, dir));
  return {
    tag,
    kind: 'area',
    position: pos,
    direction: dir,
    area_right: right,
    area_up: up,
    area_width: width,
    area_height: height,
    color,
    intensity,
    range,
  };
}

const SOFTBOX_LIGHTS = [
  makeAreaLight('left', [-2.35, 0.62, -2.15], [0.0, 0.05, 0.45], 1.55, 2.82, [1.0, 0.20, 0.10], 24.0),
  makeAreaLight('center', [0.0, 0.72, -2.55], [0.0, 0.05, 0.65], 1.66, 2.98, [0.10, 0.96, 0.52], 19.0),
  makeAreaLight('right', [2.35, 0.62, -2.15], [0.0, 0.05, 0.45], 1.55, 2.82, [0.16, 0.44, 1.0], 25.0),
  makeAreaLight('top', [0.0, 3.25, 0.85], [0.0, 0.0, -0.15], 3.35, 1.18, [1.0, 0.93, 0.82], 9.5),
];

function stripLightTags(lights) {
  return lights.map(({ tag: _tag, ...rest }) => rest);
}

function buildWorldEnvironment(worldId, lightPreset) {
  // Preset 3 (Ink): clean reset to legacy sumi-e Ink mode
  if (lightPreset === 3) {
    return {
      useStudioHdr: false,
      env: {
        lights: [],
        ambient_intensity: 0,
        ibl_intensity: 0,
        sky_mode: 'backdrop',
        bloom_intensity: 0,
        ssr_intensity: 0,
        exposure: 1.0,
        vignette: 0,
        hdr_env_texture: null,
        clip_planes: cutEnabled ? [[...SECTION_NORMAL, cutHeight]] : [],
      },
    };
  }

  // Preset 1 (Sunset): golden-hour procedural Nishita sky + amber sun + crimson bounce
  if (lightPreset === 1) {
    const extraLights = worldId === 'softbox' ? stripLightTags(SOFTBOX_LIGHTS.slice(0, 3)) : [];
    return {
      useStudioHdr: false,
      env: {
        lights: [
          { kind: 'directional', direction: [0.72, -0.24, 0.65], color: [1.0, 0.62, 0.28], intensity: 3.4 },
          { kind: 'directional', direction: [-0.60, 0.42, -0.68], color: [0.95, 0.24, 0.14], intensity: 1.15 },
          { kind: 'directional', direction: [-0.25, -0.82, -0.52], color: [0.32, 0.36, 0.72], intensity: 0.75 },
          ...extraLights,
        ],
        ambient_sky: [0.36, 0.18, 0.22],
        ambient_ground: [0.16, 0.06, 0.04],
        ambient_intensity: 0.38,
        ibl_intensity: 1.05,
        ibl_preset: 2,
        sky_mode: 'sunset',
        sun_direction: [-0.72, 0.18, -0.66],
        bloom_intensity: 0.34,
        bloom_threshold: 0.90,
        bloom_radius: 1.05,
        bloom_mip_levels: 5,
        tonemap: 'aces',
        exposure: 1.05,
        vignette: 0.15,
        temperature: 0.12,
        saturation: 1.06,
        contrast: 1.04,
        ssr_intensity: worldId === 'crystal' || worldId === 'softbox' ? 0.55 : 0.0,
        ssr_max_steps: 32,
        fxaa: true,
        hdr_env_texture: null,
        clip_planes: cutEnabled ? [[...SECTION_NORMAL, cutHeight]] : [],
      },
    };
  }

  // Preset 2 (Moon): nocturnal starry sky + silver-blue rim + cold bloom
  if (lightPreset === 2) {
    const extraLights = worldId === 'softbox' ? stripLightTags(SOFTBOX_LIGHTS.slice(0, 3)) : [];
    return {
      useStudioHdr: false,
      env: {
        lights: [
          { kind: 'directional', direction: [-0.55, -0.62, 0.56], color: [0.68, 0.84, 1.0], intensity: 2.7 },
          { kind: 'directional', direction: [0.72, -0.25, -0.64], color: [0.32, 0.56, 1.0], intensity: 1.65 },
          { kind: 'directional', direction: [0.15, 0.82, 0.55], color: [0.18, 0.24, 0.42], intensity: 0.55 },
          ...extraLights,
        ],
        ambient_sky: [0.10, 0.16, 0.32],
        ambient_ground: [0.03, 0.04, 0.08],
        ambient_intensity: 0.32,
        ibl_intensity: 1.05,
        ibl_preset: 3,
        sky_mode: 'night_stars',
        sun_direction: [0.55, 0.48, -0.68],
        bloom_intensity: 0.30,
        bloom_threshold: 0.92,
        bloom_radius: 1.05,
        bloom_mip_levels: 5,
        tonemap: 'aces',
        exposure: 1.06,
        vignette: 0.16,
        temperature: -0.10,
        saturation: 1.04,
        contrast: 1.05,
        ssr_intensity: worldId === 'crystal' || worldId === 'softbox' ? 0.55 : 0.0,
        ssr_max_steps: 32,
        fxaa: true,
        hdr_env_texture: null,
        clip_planes: cutEnabled ? [[...SECTION_NORMAL, cutHeight]] : [],
      },
    };
  }

  // Preset 0 (Studio): bespoke museum direction per world
  if (worldId === 'crystal') {
    return {
      useStudioHdr: true,
      hdrIntensity: 0.55,
      hdrRotation: 0.40,
      env: {
        lights: [
          { kind: 'directional', direction: [-0.46, -0.78, -0.42], color: [1.0, 0.97, 0.92], intensity: 2.15 },
          { kind: 'directional', direction: [0.62, -0.28, 0.73], color: [0.58, 0.80, 1.0], intensity: 1.35 },
          { kind: 'point', position: [-1.0, 0.35, -1.0], color: [1.0, 0.26, 0.08], intensity: 6.2, range: 6.8 },
          { kind: 'point', position: [1.0, 0.35, -1.0], color: [0.16, 0.56, 1.0], intensity: 6.8, range: 6.8 },
        ],
        ambient_sky: [0.08, 0.11, 0.18],
        ambient_ground: [0.02, 0.02, 0.03],
        ambient_intensity: 0.03,
        ibl_intensity: 0.55,
        ibl_preset: 0,
        sky_mode: 'solid',
        sky_color: [0.005, 0.007, 0.013],
        bloom_intensity: 0.30,
        bloom_threshold: 0.98,
        bloom_radius: 0.82,
        bloom_mip_levels: 5,
        tonemap: 'agx',
        exposure: 1.06,
        vignette: 0.18,
        contrast: 1.08,
        saturation: 1.10,
        ssr_intensity: 0.82,
        ssr_max_steps: 32,
        fxaa: true,
        clip_planes: cutEnabled ? [[...SECTION_NORMAL, cutHeight]] : [],
      },
    };
  }

  if (worldId === 'softbox') {
    return {
      useStudioHdr: false,
      env: {
        lights: stripLightTags(SOFTBOX_LIGHTS),
        ambient_sky: [0.06, 0.07, 0.10],
        ambient_ground: [0.02, 0.02, 0.03],
        ambient_intensity: 0.14,
        ibl_intensity: 0.22,
        ibl_preset: 0,
        sky_mode: 'solid',
        sky_color: [0.004, 0.005, 0.009],
        bloom_intensity: 0.24,
        bloom_threshold: 1.18,
        bloom_radius: 0.70,
        bloom_mip_levels: 5,
        tonemap: 'aces',
        exposure: 1.05,
        vignette: 0.16,
        contrast: 1.06,
        saturation: 1.08,
        ssr_intensity: 0.0,
        ssr_max_steps: 32,
        fxaa: true,
        hdr_env_texture: null,
        clip_planes: cutEnabled ? [[...SECTION_NORMAL, cutHeight]] : [],
      },
    };
  }

  if (worldId === 'ksl') {
    return {
      useStudioHdr: false,
      env: {
        lights: [
          { kind: 'point', position: [0, 0, 0], color: [1.0, 0.46, 0.14], intensity: 8.5, range: 6.5 },
          { kind: 'directional', direction: [-0.45, -0.68, -0.58], color: [0.58, 0.82, 1.0], intensity: 2.3 },
          { kind: 'directional', direction: [0.68, 0.32, 0.66], color: [0.76, 0.86, 1.0], intensity: 1.6 },
        ],
        ambient_sky: [0.16, 0.22, 0.34],
        ambient_ground: [0.06, 0.08, 0.14],
        ambient_intensity: 0.28,
        ibl_intensity: 0.55,
        ibl_preset: 0,
        sky_mode: 'backdrop',
        bloom_intensity: 0.80,
        bloom_threshold: 0.76,
        bloom_radius: 1.35,
        bloom_mip_levels: 5,
        tonemap: 'aces',
        exposure: 1.04,
        vignette: 0.10,
        contrast: 1.06,
        saturation: 1.12,
        ssr_intensity: 0.0,
        fxaa: true,
        hdr_env_texture: null,
        clip_planes: cutEnabled ? [[...SECTION_NORMAL, cutHeight]] : [],
      },
    };
  }

  if (worldId === 'nebula') {
    return {
      useStudioHdr: false,
      env: {
        lights: [
          { kind: 'point', position: [0, 0, 0], color: [1.0, 0.78, 0.35], intensity: 8.5, range: 6.0 },
          { kind: 'directional', direction: [-0.4, -0.7, -0.58], color: [0.65, 0.82, 1.0], intensity: 2.2 },
          { kind: 'directional', direction: [0.65, 0.25, 0.72], color: [1.0, 0.52, 0.26], intensity: 1.4 },
        ],
        ambient_sky: [0.08, 0.12, 0.22],
        ambient_ground: [0.04, 0.03, 0.05],
        ambient_intensity: 0.28,
        ibl_intensity: 1.1,
        ibl_preset: 3,
        sky_mode: 'solid',
        sky_color: [0.003, 0.004, 0.009],
        bloom_intensity: 0.34,
        bloom_threshold: 0.78,
        bloom_radius: 1.05,
        bloom_mip_levels: 5,
        tonemap: 'aces',
        exposure: 1.04,
        vignette: 0.22,
        contrast: 1.08,
        saturation: 1.12,
        ssr_intensity: 0.0,
        fxaa: true,
        hdr_env_texture: null,
        clip_planes: cutEnabled ? [[...SECTION_NORMAL, cutHeight]] : [],
      },
    };
  }

  if (worldId === 'section') {
    return {
      useStudioHdr: true,
      hdrIntensity: 1.05,
      hdrRotation: 0.35,
      env: {
        lights: [
          { kind: 'directional', direction: [-0.52, -0.74, -0.42], color: [1.0, 0.95, 0.86], intensity: 2.55 },
          { kind: 'directional', direction: [0.58, -0.25, 0.77], color: [0.62, 0.80, 1.0], intensity: 1.35 },
          { kind: 'point', position: [0, 0, 0], color: [1.0, 0.68, 0.22], intensity: 6.2, range: 4.5 },
        ],
        ambient_sky: [0.14, 0.17, 0.24],
        ambient_ground: [0.07, 0.05, 0.04],
        ambient_intensity: 0.26,
        ibl_intensity: 1.05,
        ibl_preset: 0,
        sky_mode: 'solid',
        sky_color: [0.007, 0.008, 0.013],
        bloom_intensity: 0.26,
        bloom_threshold: 1.02,
        bloom_radius: 1.0,
        bloom_mip_levels: 5,
        tonemap: 'aces',
        exposure: 1.04,
        vignette: 0.16,
        contrast: 1.06,
        saturation: 1.06,
        ssr_intensity: 0.0,
        fxaa: true,
        clip_planes: cutEnabled ? [[...SECTION_NORMAL, cutHeight]] : [],
      },
    };
  }

  // Default: Armillary & Local models in Studio (preset 0)
  // Keep iconic high-contrast studio lighting + radial obsidian backdrop with zero bloom smear;
  // Armillary receives refined physical urushi clearcoat & brushed brass finishes via setMaterialPhysical.
  if (worldId === 'armillary') {
    return {
      useStudioHdr: false,
      env: {
        lights: [],
        ambient_intensity: 0.0,
        ibl_intensity: 0.0,
        sky_mode: 'backdrop',
        bloom_intensity: 0.0,
        bloom_threshold: 1.15,
        bloom_radius: 0.85,
        bloom_mip_levels: 3,
        tonemap: 'aces',
        exposure: 1.0,
        vignette: 0.0,
        ssr_intensity: 0.0,
        fxaa: false,
        hdr_env_texture: null,
        clip_planes: cutEnabled ? [[...SECTION_NORMAL, cutHeight]] : [],
      },
    };
  }

  // Local dropped models in Studio (preset 0)
  return {
    useStudioHdr: true,
    hdrIntensity: 0.85,
    hdrRotation: 0.25,
    env: {
      lights: [
        { kind: 'directional', direction: [-0.52, -0.72, -0.46], color: [1.0, 0.94, 0.85], intensity: 2.35 },
        { kind: 'directional', direction: [0.42, -0.35, 0.84], color: [0.62, 0.78, 1.0], intensity: 1.25 },
      ],
      ambient_sky: [0.14, 0.17, 0.24],
      ambient_ground: [0.06, 0.05, 0.04],
      ambient_intensity: 0.22,
      ibl_intensity: 0.85,
      ibl_preset: 0,
      sky_mode: 'solid',
      sky_color: [0.008, 0.009, 0.015],
      bloom_intensity: 0.12,
      bloom_threshold: 1.2,
      bloom_radius: 0.85,
      bloom_mip_levels: 5,
      tonemap: 'aces',
      exposure: 1.0,
      vignette: 0.10,
      ssr_intensity: 0.0,
      fxaa: true,
      clip_planes: cutEnabled ? [[...SECTION_NORMAL, cutHeight]] : [],
    },
  };
}

// ---------------------------------------------------------------------------
// Core Viewer Lifecycle & Environment Application
// ---------------------------------------------------------------------------

function notify(message, ms = 5000) {
  clearTimeout(noticeTimeout);
  $('#notice span').textContent = String(message).slice(0, 360);
  $('#notice').hidden = false;
  noticeTimeout = setTimeout(() => { $('#notice').hidden = true; }, ms);
}
$('#notice button').onclick = () => { $('#notice').hidden = true; };

function fail(error) {
  document.body.dataset.state = 'error';
  document.body.classList.remove('clean');
  $('footer').hidden = true;
  $('#files').inert = true;
  $('#startup').hidden = false;
  $('#startup').textContent = 'Could not render the scene. ' + (error.message || error);
}

function size() {
  const { clientWidth: w, clientHeight: h } = canvas;
  const scale = Math.min(devicePixelRatio, 2, 4096 / Math.max(w, h));
  const width = Math.max(1, Math.round(w * scale));
  const height = Math.max(1, Math.round(h * scale));
  if (width !== canvas.width || height !== canvas.height) {
    canvas.width = width;
    canvas.height = height;
    if (viewer) viewer.resize(width, height);
  }
  $('#resolution').textContent = width + ' × ' + height;
}

function applyClipPlane(enabled, d) {
  if (!viewer) return;
  if (enabled) {
    viewer.setClipPlanes(new Float32Array([SECTION_NORMAL[0], SECTION_NORMAL[1], SECTION_NORMAL[2], d]));
    if (activeEnv) activeEnv.clip_planes = [[SECTION_NORMAL[0], SECTION_NORMAL[1], SECTION_NORMAL[2], d]];
  } else {
    viewer.setClipPlanes(new Float32Array(0));
    if (activeEnv) activeEnv.clip_planes = [];
  }
}

function applyArmillaryPhysicalCraft() {
  // Subtle physical urushi clearcoat & brushed brass finishes on Armillary without blowing out studio contrast.
  // Materials: 0 Obsidian, 1 Polished gold, 2 Brushed brass, 3 Vermilion lacquer, 4 Porcelain pearl.
  viewer.setMaterialPhysical(0, JSON.stringify({ clearcoat: 0.65, clearcoatRoughness: 0.08 }));
  viewer.setMaterialPhysical(2, JSON.stringify({ anisotropy: 0.35 }));
  viewer.setMaterialPhysical(3, JSON.stringify({ clearcoat: 1.0, clearcoatRoughness: 0.05 }));
  viewer.setMaterialPhysical(4, JSON.stringify({ clearcoat: 0.72, clearcoatRoughness: 0.12 }));
}

function applyEnvironmentForCurrentState({ reloadIfClearingHdr = false } = {}) {
  const spec = buildWorldEnvironment(currentWorld, light);
  const env = structuredClone(spec.env);

  if (light !== 3) {
    if (studioOverrides.exposure !== null) env.exposure = studioOverrides.exposure;
    if (studioOverrides.bloom !== null) env.bloom_intensity = studioOverrides.bloom;
    if (studioOverrides.ssr !== null) {
      env.ssr_intensity = studioOverrides.ssr ? 0.62 : 0.0;
      env.ssr_max_steps = 32;
    }
  }

  // On WebGL 2, gpu.load(scene) drops any resident PMREM prefilter AND resets physical material flags,
  // guaranteeing crisp sumi-e Ink shading on light === 3 and clean procedural skies on Sunset/Moon.
  const needsCleanReload = reloadIfClearingHdr
    && ((!spec.useStudioHdr && hdrTexId !== null) || (currentWorld === 'armillary' && light === 3));
  if (needsCleanReload) {
    reloadCurrentGeometryOnly();
  }

  if (currentWorld === 'armillary') {
    if (light === 3) {
      // Ensure Ink uses pure legacy path on WebGL 2 (has_phys = false)
      if (!needsCleanReload) reloadCurrentGeometryOnly();
    } else {
      applyArmillaryPhysicalCraft();
    }
  }

  if (spec.useStudioHdr) {
    viewer.setEnvironment(JSON.stringify(env));
    hdrIntensity = spec.hdrIntensity ?? 1.15;
    hdrRotation = spec.hdrRotation ?? 0.25;
    hdrTexId = viewer.setStudioHdr(hdrIntensity, hdrRotation);
    env.hdr_env_texture = hdrTexId;
    env.hdr_env_intensity = hdrIntensity;
    env.hdr_env_rotation = hdrRotation;
  } else {
    hdrTexId = null;
    viewer.setEnvironment(JSON.stringify(env));
  }

  activeEnv = env;
  applyClipPlane(cutEnabled, cutHeight);
  syncStudioUi();
}

function pushActiveEnvironmentPatch() {
  if (!viewer || !activeEnv) return;
  const env = structuredClone(activeEnv);
  if (light !== 3) {
    if (studioOverrides.exposure !== null) env.exposure = studioOverrides.exposure;
    if (studioOverrides.bloom !== null) env.bloom_intensity = studioOverrides.bloom;
    if (studioOverrides.ssr !== null) {
      env.ssr_intensity = studioOverrides.ssr ? 0.62 : 0.0;
      env.ssr_max_steps = 32;
    }
  }
  if (hdrTexId !== null && light !== 3) {
    env.hdr_env_texture = hdrTexId;
    env.hdr_env_intensity = hdrIntensity;
    env.hdr_env_rotation = hdrRotation;
  }
  env.clip_planes = cutEnabled ? [[...SECTION_NORMAL, cutHeight]] : [];
  viewer.setEnvironment(JSON.stringify(env));
  activeEnv = env;
  invalidate();
}

function reloadCurrentGeometryOnly() {
  if (currentWorld === 'armillary') {
    viewer.showcase();
    activeAnimator = null;
  } else if (currentWorld === 'crystal') {
    activeAnimator = buildCrystalSanctuary(viewer);
  } else if (currentWorld === 'softbox') {
    activeAnimator = buildSoftboxStudio(viewer);
  } else if (currentWorld === 'ksl') {
    activeAnimator = buildKslForge(viewer);
  } else if (currentWorld === 'nebula') {
    activeAnimator = buildGaussianNebula(viewer);
  } else if (currentWorld === 'section') {
    activeAnimator = buildSectionCut(viewer);
  }
  if (activeAnimator && seconds > 0) activeAnimator.animate(seconds);
}

function syncStudioUi() {
  const expVal = activeEnv ? (activeEnv.exposure ?? 1.0) : 1.0;
  const bloomVal = activeEnv ? (activeEnv.bloom_intensity ?? 0.0) : 0.0;
  const ssrOn = activeEnv ? (activeEnv.ssr_intensity ?? 0.0) > 0.01 : false;

  $('#ctrl-exposure').value = String(expVal);
  $('#val-exposure').textContent = expVal.toFixed(2);
  $('#ctrl-bloom').value = String(bloomVal);
  $('#val-bloom').textContent = bloomVal.toFixed(2);

  $('#ctrl-ssr').setAttribute('aria-pressed', String(ssrOn));
  $('#ctrl-ssr').textContent = ssrOn ? 'On' : 'Off';

  $('#ctrl-cut-toggle').setAttribute('aria-pressed', String(cutEnabled));
  $('#ctrl-cut').value = String(cutHeight);
  $('#val-cut').textContent = cutHeight.toFixed(2);
}

function draw() {
  viewer.draw(yaw, pitch, distance, seconds, light, wireframe);
}

function invalidate() {
  if (!frame && !document.hidden && document.body.dataset.state === 'ready') {
    frame = requestAnimationFrame(tick);
  }
}

function tick(now) {
  frame = 0;
  if (playing && !pointer.size) {
    const dt = last ? Math.min((now - last) / 1000, 0.05) : 0;
    if (currentWorld === 'armillary') {
      seconds += dt;
    } else if (activeAnimator) {
      seconds += dt;
      activeAnimator.animate(seconds);
      if (currentWorld === 'nebula') {
        yaw = (yaw - dt * 0.16) % TAU;
      }
    } else {
      yaw = (yaw - dt * 0.22) % TAU;
    }
  }
  last = now;
  try {
    draw();
    if (!playing || pointer.size || now - lastStats > 500) {
      updateCounts(JSON.parse(viewer.stats()));
      lastStats = now;
    }
  } catch (error) { fail(error); return; }
  if (playing && !pointer.size) invalidate();
}

function reset() {
  const cam = WORLDS[currentWorld]?.camera || { yaw: 0.31, pitch: 0.19, distance: 1.0 };
  yaw = cam.yaw;
  pitch = cam.pitch;
  distance = cam.distance;
  seconds = last = 0;
  if (currentWorld === 'section') {
    cutEnabled = true;
    cutHeight = 0.28;
    cutManual = false;
    applyClipPlane(true, cutHeight);
    syncStudioUi();
  }
  if (activeAnimator) activeAnimator.animate(0);
  invalidate();
}

function setPlayback(on) {
  playing = on;
  last = 0;
  const label = playing ? 'Pause motion' : 'Play motion';
  $('#play').setAttribute('aria-label', label);
  $('#play').title = label + ' (Space)';
  $('#play use').setAttribute('href', playing ? '#i-pause' : '#i-play');
  invalidate();
}

function updateCounts(stats) {
  for (const key of ['instances', 'draws', 'triangles', 'geometries', 'materials']) {
    const element = $('#' + key);
    const count = display.format(stats[key]);
    if (element.textContent !== count) element.textContent = count;
  }
  const hasSplats = activeSplatCount > 0;
  $('#splats-label').hidden = !hasSplats;
  $('#splats-count').hidden = !hasSplats;
  if (hasSplats) {
    const s = display.format(activeSplatCount);
    if ($('#splats-count').textContent !== s) $('#splats-count').textContent = s;
  }
  const summary = hasSplats
    ? display.format(activeSplatCount) + ' splats · ' + display.format(stats.draws) + (stats.draws === 1 ? ' draw' : ' draws')
    : display.format(stats.triangles) + ' triangles · ' + display.format(stats.draws) + (stats.draws === 1 ? ' draw' : ' draws');
  if ($('.summary-metrics').textContent !== summary) $('.summary-metrics').textContent = summary;
}

function describe() {
  const isLocal = currentWorld === 'local';
  const meta = WORLDS[currentWorld];
  $('#name').textContent = isLocal ? (localName || 'Local 3D') : meta.name;
  $('#kind').textContent = isLocal ? (localKind || 'Local 3D') : meta.kind;
  $('#restore').hidden = currentWorld === 'armillary';
  for (const btn of worldButtons) {
    btn.setAttribute('aria-pressed', String(btn.dataset.world === currentWorld));
  }
  draw();
  const stats = JSON.parse(viewer.stats());
  updateCounts(stats);
  $('#backend').textContent = stats.backend;
  $('#warnings').hidden = !stats.warnings.length;
  $('#warnings').textContent = stats.warnings.join('\n');
  if (stats.warnings.length) notify('Some features were skipped. See scene details for more.');
  else $('#notice').hidden = true;
}

function setLightPreset(index, { focusButton = false } = {}) {
  light = index;
  for (const item of presets) item.setAttribute('aria-pressed', String(Number(item.dataset.light) === index));
  $('#light-name').textContent = presets[index].textContent;
  showPresets(false);
  if (focusButton) $('#lighting').focus({ preventScroll: true });
  applyEnvironmentForCurrentState({ reloadIfClearingHdr: true });
  invalidate();
}

function selectWorld(worldId, { keepLight = false } = {}) {
  const target = WORLDS[worldId] ? worldId : 'armillary';
  currentWorld = target;
  localName = null;
  localKind = null;
  activeSplatCount = 0;
  activeAnimator = null;
  studioOverrides = { exposure: null, bloom: null, ssr: null };
  cutEnabled = target === 'section';
  cutHeight = 0.28;
  cutManual = false;
  hdrTexId = null;

  if (!keepLight) {
    light = 0;
    for (const item of presets) item.setAttribute('aria-pressed', String(Number(item.dataset.light) === 0));
    $('#light-name').textContent = presets[0].textContent;
  }

  // Clear all transient cross-world GPU resources before loading the next world
  viewer.clearSplats();
  viewer.clearCustomShader(0);
  viewer.setPostShader(null);
  viewer.setClipPlanes(new Float32Array(0));

  if (target === 'armillary') {
    viewer.showcase();
  } else if (target === 'crystal') {
    activeAnimator = buildCrystalSanctuary(viewer);
  } else if (target === 'softbox') {
    activeAnimator = buildSoftboxStudio(viewer);
  } else if (target === 'ksl') {
    activeAnimator = buildKslForge(viewer);
  } else if (target === 'nebula') {
    activeAnimator = buildGaussianNebula(viewer);
  } else if (target === 'section') {
    activeAnimator = buildSectionCut(viewer);
  }

  applyEnvironmentForCurrentState({ reloadIfClearingHdr: false });
  reset();
  describe();
}

function uploadSplatHolder(boundsMin, boundsMax) {
  const lo = boundsMin || [-1, -1, -1];
  const hi = boundsMax || [1, 1, 1];
  const cx = (lo[0] + hi[0]) * 0.5, cy = (lo[1] + hi[1]) * 0.5, cz = (lo[2] + hi[2]) * 0.5;
  const hx = Math.max(0.5, (hi[0] - lo[0]) * 0.5);
  const hy = Math.max(0.5, (hi[1] - lo[1]) * 0.5);
  const hz = Math.max(0.5, (hi[2] - lo[2]) * 0.5);
  const verts = new Float32Array([
    cx - hx, cy - hy, cz - hz, 0, 1, 0, 0, 0, 0, 0, 0, 0,
    cx + hx, cy - hy, cz + hz, 0, 1, 0, 0, 0, 0, 0, 0, 0,
    cx, cy + hy, cz, 0, 1, 0, 0, 0, 0, 0, 0, 0,
  ]);
  const layout = JSON.stringify({
    geometries: [{ vertex_count: 3, index_count: 3 }],
    materials: [{ base_color: [0, 0, 0, 0], alpha_cutoff: 0.5, unlit: true }],
    textures: [],
    instances: [{ geometry: 0, material: 0 }],
  });
  viewer.upload(layout, verts, new Uint32Array([0, 1, 2]), new Uint8Array(0), new Float32Array(mat4TRS(0, 0, 0)));
}

function isPlyGaussianSplat(bytes) {
  const head = new TextDecoder('latin1').decode(bytes.subarray(0, Math.min(bytes.length, 2048)));
  return head.includes('f_dc_0') && head.includes('scale_0');
}

function replaceGlb(bytes, name) {
  viewer.load(bytes);
  viewer.clearSplats();
  viewer.clearCustomShader(0);
  viewer.setPostShader(null);
  viewer.setClipPlanes(new Float32Array(0));
  currentWorld = 'local';
  localName = name;
  localKind = 'Local GLB';
  activeSplatCount = 0;
  activeAnimator = null;
  studioOverrides = { exposure: null, bloom: null, ssr: null };
  cutEnabled = false;
  cutManual = false;
  hdrTexId = null;
  applyEnvironmentForCurrentState({ reloadIfClearingHdr: false });
  reset();
  describe();
  setPlayback(false);
}

async function openFile(file) {
  if (!file || busy || document.body.dataset.state !== 'ready') return;
  const match = /\.([a-z0-9]+)$/i.exec(file.name);
  const ext = match ? match[1].toLowerCase() : '';
  if (!['glb', 'obj', 'stl', 'ply', 'splat', 'hdr', 'exr'].includes(ext)) {
    return notify('Choose a .glb, .obj, .stl, .ply, .splat, .hdr, or .exr file.');
  }
  if (file.size > 256 * 1024 * 1024) return notify('Choose a file up to 256 MiB.');
  busy = true;
  $('#open').disabled = $('#restore').disabled = true;
  notify('Opening ' + file.name + '…', 30000);
  try {
    const bytes = new Uint8Array(await file.arrayBuffer());
    if (ext === 'glb') {
      replaceGlb(bytes, file.name);
    } else if (ext === 'hdr' || ext === 'exr') {
      let texId;
      if (ext === 'hdr') {
        texId = viewer.loadHdrEnvironment(bytes, 1.2, 0);
      } else {
        const info = JSON.parse(viewer.loadAsset(bytes, 'exr'));
        texId = info.texture_id;
      }
      hdrTexId = texId;
      hdrIntensity = 1.2;
      hdrRotation = 0.0;
      if (activeEnv) {
        activeEnv.hdr_env_texture = texId;
        activeEnv.hdr_env_intensity = 1.2;
        activeEnv.hdr_env_rotation = 0.0;
        activeEnv.ibl_intensity = Math.max(activeEnv.ibl_intensity || 0, 1.2);
        activeEnv.sky_mode = 'backdrop';
        viewer.setEnvironment(JSON.stringify(activeEnv));
      }
      invalidate();
      notify('Loaded ' + file.name + ' IBL environment.');
    } else if (ext === 'splat' || (ext === 'ply' && isPlyGaussianSplat(bytes))) {
      const info = JSON.parse(viewer.loadSplats(bytes, ext));
      viewer.clearCustomShader(0);
      viewer.setPostShader(null);
      viewer.setClipPlanes(new Float32Array(0));
      uploadSplatHolder(info.bounds_min, info.bounds_max);
      viewer.loadSplats(bytes, ext);
      currentWorld = 'local';
      localName = file.name;
      localKind = '3D Gaussian Splats';
      activeSplatCount = info.count;
      activeAnimator = null;
      studioOverrides = { exposure: null, bloom: null, ssr: null };
      cutEnabled = false;
      cutManual = false;
      hdrTexId = null;
      applyEnvironmentForCurrentState({ reloadIfClearingHdr: false });
      reset();
      describe();
      setPlayback(false);
    } else {
      try {
        viewer.loadAsset(bytes, ext);
        viewer.clearSplats();
        activeSplatCount = 0;
        localKind = 'Local ' + ext.toUpperCase();
      } catch (meshErr) {
        if (ext === 'ply') {
          const info = JSON.parse(viewer.loadSplats(bytes, 'ply'));
          uploadSplatHolder(info.bounds_min, info.bounds_max);
          viewer.loadSplats(bytes, 'ply');
          activeSplatCount = info.count;
          localKind = '3D Gaussian Splats';
        } else {
          throw meshErr;
        }
      }
      viewer.clearCustomShader(0);
      viewer.setPostShader(null);
      viewer.setClipPlanes(new Float32Array(0));
      currentWorld = 'local';
      localName = file.name;
      activeAnimator = null;
      studioOverrides = { exposure: null, bloom: null, ssr: null };
      cutEnabled = false;
      cutManual = false;
      hdrTexId = null;
      applyEnvironmentForCurrentState({ reloadIfClearingHdr: false });
      reset();
      describe();
      setPlayback(false);
    }
  } catch (error) {
    const prefix = ext === 'glb' ? 'Could not open GLB. ' : 'Could not open ' + ext.toUpperCase() + '. ';
    notify(prefix + (error.message || error), 9000);
  } finally {
    busy = false;
    $('#open').disabled = $('#restore').disabled = false;
  }
}

// ---------------------------------------------------------------------------
// UI Events, Popovers, Studio Inspector & Path Trace Preview
// ---------------------------------------------------------------------------

$('#open').onclick = () => $('#file').click();
$('#file').onchange = e => {
  openFile(e.target.files[0]);
  e.target.value = '';
};
$('#restore').onclick = () => {
  selectWorld('armillary');
  setPlayback(!motion.matches);
};
$('#save').onclick = () => {
  const name = $('#name').textContent.replace(/\.(glb|obj|stl|ply|splat)$/i, '') + '.png';
  draw();
  canvas.toBlob(blob => {
    if (!blob) return notify('Could not export a PNG.');
    const a = document.createElement('a');
    a.download = name;
    a.href = URL.createObjectURL(blob);
    a.click();
    setTimeout(() => URL.revokeObjectURL(a.href), 30000);
  });
};

window.addEventListener('dragover', e => {
  if (!e.dataTransfer.types.includes('Files')) return;
  e.preventDefault();
  e.dataTransfer.dropEffect = 'copy';
  $('#drop').hidden = false;
});
window.addEventListener('dragleave', e => { if (!e.relatedTarget) $('#drop').hidden = true; });
window.addEventListener('drop', e => {
  e.preventDefault();
  $('#drop').hidden = true;
  clean(false);
  openFile(e.dataTransfer.files[0]);
});

function clean(on) {
  document.body.classList.toggle('clean', on);
  if (on) {
    $('#info').open = false;
    showPresets(false);
    showWorlds(false);
    canvas.focus({ preventScroll: true });
    notify('Click the canvas or press H to show controls.', 2200);
  } else $('#notice').hidden = true;
}

function showPresets(open) {
  $('#presets').hidden = !open;
  $('#lighting').setAttribute('aria-expanded', String(open));
  if (open) showWorlds(false);
}

function showWorlds(open) {
  $('#worlds-panel').hidden = !open;
  $('#worlds').setAttribute('aria-expanded', String(open));
  if (open) showPresets(false);
}

$('#lighting').onclick = () => showPresets($('#presets').hidden);
$('#worlds').onclick = () => showWorlds($('#worlds-panel').hidden);

presets.forEach((button, index) => {
  button.onclick = () => setLightPreset(index, { focusButton: true });
});

worldButtons.forEach(button => {
  button.onclick = () => {
    showWorlds(false);
    selectWorld(button.dataset.world);
    $('#worlds').focus({ preventScroll: true });
  };
});

document.addEventListener('pointerdown', e => {
  if (!e.target.closest('.lights')) showPresets(false);
  if (!e.target.closest('.worlds')) showWorlds(false);
  if (!e.target.closest('details')) $('#info').open = false;
});

$('#play').onclick = () => setPlayback(!playing);
$('#wire').onclick = () => {
  wireframe = !wireframe;
  $('#wire').setAttribute('aria-pressed', String(wireframe));
  invalidate();
};
$('#reset').onclick = reset;
$('#clean').onclick = () => clean(true);
motion.addEventListener('change', () => { if (motion.matches) setPlayback(false); });

// Studio Inspector Controls
$('#ctrl-exposure').oninput = e => {
  const val = Number(e.target.value);
  studioOverrides.exposure = val;
  $('#val-exposure').textContent = val.toFixed(2);
  pushActiveEnvironmentPatch();
};
$('#ctrl-bloom').oninput = e => {
  const val = Number(e.target.value);
  studioOverrides.bloom = val;
  $('#val-bloom').textContent = val.toFixed(2);
  pushActiveEnvironmentPatch();
};
$('#ctrl-ssr').onclick = () => {
  const next = $('#ctrl-ssr').getAttribute('aria-pressed') !== 'true';
  studioOverrides.ssr = next;
  $('#ctrl-ssr').setAttribute('aria-pressed', String(next));
  $('#ctrl-ssr').textContent = next ? 'On' : 'Off';
  pushActiveEnvironmentPatch();
};
$('#ctrl-cut-toggle').onclick = () => {
  cutEnabled = !cutEnabled;
  cutManual = true;
  applyClipPlane(cutEnabled, cutHeight);
  syncStudioUi();
  invalidate();
};
$('#ctrl-cut').oninput = e => {
  cutHeight = Number(e.target.value);
  cutEnabled = true;
  cutManual = true;
  applyClipPlane(true, cutHeight);
  syncStudioUi();
  invalidate();
};
$('#btn-probe').onclick = () => {
  if (!viewer || busy) return;
  try {
    const texId = viewer.captureReflectionProbe(0, 0.35, 0, 64);
    hdrTexId = texId;
    hdrIntensity = 1.25;
    hdrRotation = 0.0;
    if (activeEnv) {
      activeEnv.hdr_env_texture = texId;
      activeEnv.hdr_env_intensity = 1.25;
      activeEnv.ibl_intensity = Math.max(activeEnv.ibl_intensity || 0, 1.25);
      viewer.setEnvironment(JSON.stringify(activeEnv));
    }
    invalidate();
    notify('Captured live 6-face reflection probe.');
  } catch (error) {
    notify('Could not capture probe. ' + (error.message || error), 6000);
  }
};
$('#btn-pathtrace').onclick = () => {
  if (!viewer || busy) return;
  busy = true;
  $('#btn-pathtrace').disabled = true;
  notify('Path tracing (320 × 200 · 12 spp)…', 15000);
  requestAnimationFrame(() => {
    try {
      const w = 320, h = 200, spp = 12;
      const rgba = viewer.renderPathTraced(w, h, spp, JSON.stringify({ max_bounces: 4, denoise: true }));
      const ptCanvas = $('#pt-canvas');
      ptCanvas.width = w;
      ptCanvas.height = h;
      const ctx = ptCanvas.getContext('2d');
      ctx.putImageData(new ImageData(new Uint8ClampedArray(rgba), w, h), 0, 0);
      $('#pt-title').textContent = 'Path Traced · ' + spp + ' spp';
      $('#pt-card').hidden = false;
      $('#notice').hidden = true;
    } catch (error) {
      notify('Path trace failed. ' + (error.message || error), 7000);
    } finally {
      busy = false;
      $('#btn-pathtrace').disabled = false;
    }
  });
};
$('#pt-close').onclick = () => { $('#pt-card').hidden = true; };
$('#pt-save').onclick = () => {
  $('#pt-canvas').toBlob(blob => {
    if (!blob) return;
    const a = document.createElement('a');
    a.download = ($('#name').textContent || 'komyo') + '-pathtrace.png';
    a.href = URL.createObjectURL(blob);
    a.click();
    setTimeout(() => URL.revokeObjectURL(a.href), 30000);
  });
};

// ---------------------------------------------------------------------------
// Orbit / Pinch / Keyboard Navigation
// ---------------------------------------------------------------------------

function zoom(factor) {
  distance = Math.min(8, Math.max(0.15, distance * factor));
  invalidate();
}
function orbit(dx, dy) {
  yaw = (yaw - dx) % TAU;
  pitch = Math.min(1.54, Math.max(-1.54, pitch + dy));
  invalidate();
}
function span() {
  const [a, b] = pointer.values();
  return Math.max(1, Math.hypot(a.clientX - b.clientX, a.clientY - b.clientY));
}

let tap;
canvas.onpointerdown = e => {
  if (e.button !== 0 || pointer.size >= 2) return;
  canvas.setPointerCapture(e.pointerId);
  tap = pointer.size ? null : e;
  pointer.set(e.pointerId, e);
};
canvas.onpointermove = e => {
  const prev = pointer.get(e.pointerId);
  if (!prev) return;
  const separation = pointer.size === 2 ? span() : 0;
  pointer.set(e.pointerId, e);
  if (tap && Math.hypot(e.clientX - tap.clientX, e.clientY - tap.clientY) > 5) tap = null;
  if (separation) zoom(separation / span());
  else {
    const scale = 3.5 / Math.max(1, Math.min(canvas.clientWidth, canvas.clientHeight));
    orbit((e.clientX - prev.clientX) * scale, (e.clientY - prev.clientY) * scale);
  }
};
canvas.onpointerup = canvas.onpointercancel = canvas.onlostpointercapture = e => {
  if (!pointer.delete(e.pointerId)) return;
  if (tap && e.type === 'pointerup' && document.body.classList.contains('clean')) clean(false);
  tap = null;
  last = 0;
  invalidate();
};
canvas.onwheel = e => {
  e.preventDefault();
  const units = e.deltaMode === 1 ? 16 : e.deltaMode === 2 ? canvas.clientHeight : 1;
  zoom(Math.exp(e.deltaY * units * (e.ctrlKey ? 0.008 : 0.0015)));
};

const worldKeys = ['armillary', 'crystal', 'softbox', 'ksl', 'nebula', 'section'];
const shortcuts = {
  h: () => clean(!document.body.classList.contains('clean')),
  l: () => presets[(light + 1) % presets.length].click(),
  o: () => $('#open').click(),
  s: () => $('#save').click(),
  w: () => $('#wire').click(),
  r: reset,
  ' ': () => setPlayback(!playing),
  arrowleft: () => orbit(-0.1, 0),
  arrowright: () => orbit(0.1, 0),
  arrowup: () => orbit(0, 0.1),
  arrowdown: () => orbit(0, -0.1),
  '+': () => zoom(0.9),
  '=': () => zoom(0.9),
  '-': () => zoom(1 / 0.9),
  escape: () => { showPresets(false); showWorlds(false); $('#info').open = false; $('#pt-card').hidden = true; clean(false); },
};
worldKeys.forEach((id, i) => {
  shortcuts[String(i + 1)] = () => selectWorld(id);
});

window.addEventListener('keydown', e => {
  if (e.metaKey || e.ctrlKey || e.altKey || document.body.dataset.state !== 'ready') return;
  if (e.target.tagName === 'INPUT') return;
  if (e.key === ' ' && e.target.closest('button, summary')) return;
  const key = e.key.toLowerCase();
  if (!Object.hasOwn(shortcuts, key)) return;
  e.preventDefault();
  if (!e.repeat || /^(arrow|[+=-])/.test(key)) shortcuts[key]();
});

function release() {
  pointer.clear();
  tap = null;
  last = 0;
  invalidate();
}
window.addEventListener('blur', release);
document.addEventListener('visibilitychange', release);
window.addEventListener('pagehide', e => {
  cancelAnimationFrame(frame);
  frame = 0;
  if (!e.persisted) viewer?.free();
});
window.addEventListener('pageshow', release);

// ---------------------------------------------------------------------------
// Boot & URL Deep-Link Handling (?world=<id>&light=<0..3>)
// ---------------------------------------------------------------------------

function parseInitialParams() {
  try {
    const params = new URLSearchParams(location.search);
    const rawWorld = (params.get('world') || '').trim().toLowerCase();
    const worldId = Object.hasOwn(WORLDS, rawWorld) ? rawWorld : 'armillary';
    const rawLight = (params.get('light') || '').trim().toLowerCase();
    const lightMap = { '0': 0, studio: 0, '1': 1, sunset: 1, '2': 2, moon: 2, '3': 3, ink: 3 };
    const lightIdx = Object.hasOwn(lightMap, rawLight) ? lightMap[rawLight] : 0;
    return { worldId, lightIdx };
  } catch {
    return { worldId: 'armillary', lightIdx: 0 };
  }
}

try {
  await init();
  size();
  viewer = await Viewer.create(canvas);
  viewer.resize(canvas.width, canvas.height);
  setPlayback(!motion.matches);
  if (globalThis.KOMYO_BUNDLE) {
    try {
      const bytes = Uint8Array.from(atob(globalThis.KOMYO_BUNDLE), ch => ch.charCodeAt(0));
      replaceGlb(bytes, globalThis.KOMYO_NAME || 'Embedded GLB');
    } catch (error) {
      selectWorld('armillary');
      notify('Could not open embedded GLB. ' + (error.message || error), 9000);
    }
  } else {
    const { worldId, lightIdx } = parseInitialParams();
    light = lightIdx;
    for (const item of presets) item.setAttribute('aria-pressed', String(Number(item.dataset.light) === lightIdx));
    $('#light-name').textContent = presets[lightIdx].textContent;
    selectWorld(worldId, { keepLight: true });
  }
  $('#startup').hidden = true;
  $('#files').inert = false;
  $('footer').hidden = false;
  document.body.dataset.state = 'ready';
  new ResizeObserver(() => { size(); invalidate(); }).observe(canvas);
  window.addEventListener('resize', () => { size(); invalidate(); });
  invalidate();
} catch (error) {
  fail(error);
}
