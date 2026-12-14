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
const WORLD_ORDER = ['armillary', 'crystal', 'softbox', 'ksl', 'nebula', 'section'];

const WORLDS = {
  armillary: {
    id: 'armillary',
    index: 1,
    name: 'Armillary',
    kind: 'Kinetic sculpture',
    camera: { yaw: 0.31, pitch: 0.19, distance: 1.0 },
  },
  crystal: {
    id: 'crystal',
    index: 2,
    name: 'Crystal Sanctuary',
    kind: 'Optical transmission',
    camera: { yaw: 0.20, pitch: 0.14, distance: 1.12 },
  },
  softbox: {
    id: 'softbox',
    index: 3,
    name: 'Softbox Studio',
    kind: 'Heitz LTC area lights',
    camera: { yaw: 0.22, pitch: 0.15, distance: 0.26 },
  },
  ksl: {
    id: 'ksl',
    index: 4,
    name: 'KSL Shader Forge',
    kind: 'Compiled KSL graph',
    camera: { yaw: 0.48, pitch: 0.22, distance: 0.90 },
  },
  nebula: {
    id: 'nebula',
    index: 5,
    name: 'Velvet Monolith',
    kind: 'Native 3DGS · 50,000 splats',
    camera: { yaw: 0.32, pitch: 0.14, distance: 1.22 },
  },
  section: {
    id: 'section',
    index: 6,
    name: 'Section Cut',
    kind: 'Live clipping cutaway',
    camera: { yaw: 0.50, pitch: 0.28, distance: 1.14 },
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
let cutEnabled = false, cutHeight = 0.24, cutManual = false;
let hintDismissed = false;

// ---------------------------------------------------------------------------
// Vector & Matrix Math (column-major 4x4 matching glam::Mat4)
// ---------------------------------------------------------------------------

function normalize3(v) {
  const len = Math.hypot(v[0], v[1], v[2]) || 1;
  return [v[0] / len, v[1] / len, v[2] / len];
}

function sub3(a, b) {
  return [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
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

function basisFromUp(upDir) {
  const up = normalize3(upDir);
  const ref = Math.abs(up[1]) > 0.9 ? [1, 0, 0] : [0, 1, 0];
  const right = normalize3(cross3(ref, up));
  const forward = normalize3(cross3(right, up));
  return { right, up, forward };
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
// Bespoke Museum-Grade Procedural Geometry Library (12 floats/vertex, CCW)
// ---------------------------------------------------------------------------

function pushVert(v, px, py, pz, nx, ny, nz, u, tv) {
  v.push(px, py, pz, nx, ny, nz, u, tv, 1, 1, 1, 1);
}

function addOrientedTri(v, idx, p0, p1, p2, desiredNormal = null) {
  let n = cross3(sub3(p1, p0), sub3(p2, p0));
  const len = Math.hypot(n[0], n[1], n[2]);
  if (len < 1e-8) return;
  n = [n[0] / len, n[1] / len, n[2] / len];
  let a = p0, b = p1, c = p2;
  if (desiredNormal && dot3(n, desiredNormal) < 0) {
    b = p2;
    c = p1;
    n = [-n[0], -n[1], -n[2]];
  }
  const base = v.length / 12;
  pushVert(v, a[0], a[1], a[2], n[0], n[1], n[2], 0, 0);
  pushVert(v, b[0], b[1], b[2], n[0], n[1], n[2], 1, 0);
  pushVert(v, c[0], c[1], c[2], n[0], n[1], n[2], 0.5, 1);
  idx.push(base, base + 1, base + 2);
}

function addOrientedQuad(v, idx, p0, p1, p2, p3, desiredNormal) {
  let n = cross3(sub3(p1, p0), sub3(p2, p0));
  const len = Math.hypot(n[0], n[1], n[2]);
  if (len < 1e-8) return;
  n = [n[0] / len, n[1] / len, n[2] / len];
  const base = v.length / 12;
  if (desiredNormal && dot3(n, desiredNormal) < 0) {
    n = [-n[0], -n[1], -n[2]];
    pushVert(v, p0[0], p0[1], p0[2], n[0], n[1], n[2], 0, 0);
    pushVert(v, p3[0], p3[1], p3[2], n[0], n[1], n[2], 0, 1);
    pushVert(v, p2[0], p2[1], p2[2], n[0], n[1], n[2], 1, 1);
    pushVert(v, p1[0], p1[1], p1[2], n[0], n[1], n[2], 1, 0);
  } else {
    pushVert(v, p0[0], p0[1], p0[2], n[0], n[1], n[2], 0, 0);
    pushVert(v, p1[0], p1[1], p1[2], n[0], n[1], n[2], 1, 0);
    pushVert(v, p2[0], p2[1], p2[2], n[0], n[1], n[2], 1, 1);
    pushVert(v, p3[0], p3[1], p3[2], n[0], n[1], n[2], 0, 1);
  }
  idx.push(base, base + 1, base + 2, base, base + 2, base + 3);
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
      const nx = sinT * Math.cos(phi), ny = cosT, nz = sinT * Math.sin(phi);
      pushVert(v, nx * radius, ny * radius, nz * radius, nx, ny, nz, u, tv);
    }
  }
  for (let j = 0; j < segV; j++) {
    for (let i = 0; i < segU; i++) {
      const a = j * stride + i, b = a + 1, c = a + stride + 1, d = a + stride;
      if (j > 0) idx.push(a, b, c);
      if (j < segV - 1) idx.push(a, c, d);
    }
  }
  return { vertices: v, indices: idx };
}

function makeFacetedGem(radius, height, sides = 8) {
  // True emerald/brilliant cut flat-faceted crystal prism with hard outward face normals
  const v = [], idx = [];
  const h = height * 0.5;
  const yCrown = h * 0.68;
  const yGirdle = h * 0.12;
  const yPav = -h * 0.42;
  const rTable = radius * 0.52;
  const rGirdle = radius;
  const rPav = radius * 0.62;
  const ring = (r, y, phase = 0) => Array.from({ length: sides }, (_, i) => {
    const a = (i / sides) * TAU + phase;
    return [r * Math.cos(a), y, r * Math.sin(a)];
  });
  const topPt = [0, h, 0];
  const botPt = [0, -h, 0];
  const r0 = ring(rTable, yCrown, 0);
  const r1 = ring(rGirdle, yGirdle, Math.PI / sides);
  const r2 = ring(rPav, yPav, 0);
  for (let i = 0; i < sides; i++) {
    const ni = (i + 1) % sides;
    // Crown table & upper star facets
    addOrientedTri(v, idx, topPt, r0[ni], r0[i], [0, 1, 0]);
    const cUp = normalize3([(r0[i][0] + r0[ni][0] + r1[i][0]) / 3, (yCrown * 2 + yGirdle) / 3, (r0[i][2] + r0[ni][2] + r1[i][2]) / 3]);
    addOrientedTri(v, idx, r0[i], r0[ni], r1[i], cUp);
    const cBezel = normalize3([(r0[ni][0] + r1[ni][0] + r1[i][0]) / 3, (yCrown + yGirdle * 2) / 3, (r0[ni][2] + r1[ni][2] + r1[i][2]) / 3]);
    addOrientedTri(v, idx, r0[ni], r1[ni], r1[i], cBezel);
    // Lower pavilion facets
    const cGird = normalize3([(r1[i][0] + r1[ni][0] + r2[ni][0]) / 3, (yGirdle * 2 + yPav) / 3, (r1[i][2] + r1[ni][2] + r2[ni][2]) / 3]);
    addOrientedTri(v, idx, r1[i], r1[ni], r2[ni], cGird);
    const cLow = normalize3([(r1[i][0] + r2[ni][0] + r2[i][0]) / 3, (yGirdle + yPav * 2) / 3, (r1[i][2] + r2[ni][2] + r2[i][2]) / 3]);
    addOrientedTri(v, idx, r1[i], r2[ni], r2[i], cLow);
    // Culet facets
    const cBot = normalize3([(r2[i][0] + r2[ni][0]) / 3, (yPav * 2 - h) / 3, (r2[i][2] + r2[ni][2]) / 3]);
    addOrientedTri(v, idx, r2[i], r2[ni], botPt, cBot);
  }
  return { vertices: v, indices: idx };
}

function makeHollowShell(rInner, rOuter, segU = 60, segV = 40) {
  const v = [], idx = [];
  const stride = segU + 1;
  for (let j = 0; j <= segV; j++) {
    const tv = j / segV, theta = tv * Math.PI;
    const sinT = Math.sin(theta), cosT = Math.cos(theta);
    for (let i = 0; i <= segU; i++) {
      const u = i / segU, phi = u * TAU;
      const nx = sinT * Math.cos(phi), ny = cosT, nz = sinT * Math.sin(phi);
      pushVert(v, nx * rOuter, ny * rOuter, nz * rOuter, nx, ny, nz, u, tv);
    }
  }
  for (let j = 0; j < segV; j++) {
    for (let i = 0; i < segU; i++) {
      const a = j * stride + i, b = a + 1, c = a + stride + 1, d = a + stride;
      if (j > 0) idx.push(a, b, c);
      if (j < segV - 1) idx.push(a, c, d);
    }
  }
  const innerBase = v.length / 12;
  for (let j = 0; j <= segV; j++) {
    const tv = j / segV, theta = tv * Math.PI;
    const sinT = Math.sin(theta), cosT = Math.cos(theta);
    for (let i = 0; i <= segU; i++) {
      const u = i / segU, phi = u * TAU;
      const nx = sinT * Math.cos(phi), ny = cosT, nz = sinT * Math.sin(phi);
      pushVert(v, nx * rInner, ny * rInner, nz * rInner, -nx, -ny, -nz, u, tv);
    }
  }
  for (let j = 0; j < segV; j++) {
    for (let i = 0; i < segU; i++) {
      const a = innerBase + j * stride + i, b = a + 1, c = a + stride + 1, d = a + stride;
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
    const u = i / segU, cu = Math.cos(u * TAU), su = Math.sin(u * TAU);
    for (let j = 0; j <= segV; j++) {
      const tv = j / segV, cv = Math.cos(tv * TAU), sv = Math.sin(tv * TAU);
      const rad = R + r * cv;
      pushVert(v, rad * cu, r * sv, rad * su, cv * cu, sv, cv * su, u, tv);
    }
  }
  for (let i = 0; i < segU; i++) {
    for (let j = 0; j < segV; j++) {
      const a = i * stride + j, b = (i + 1) * stride + j;
      const c = (i + 1) * stride + j + 1, d = i * stride + j + 1;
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
  for (let j = 0; j <= 1; j++) {
    const y = j === 0 ? half : -half;
    const baseR = j === 0 ? rTop : rBot;
    for (let i = 0; i <= segs; i++) {
      const u = i / segs, a = u * TAU, ca = Math.cos(a), sa = Math.sin(a);
      const rad = fluteCount > 0 ? radAt(baseR, a) : baseR;
      const dr = fluteCount > 0 ? dRadAt(baseR, a) : 0;
      const tx = dr * ca - rad * sa, tz = dr * sa + rad * ca;
      const n = normalize3([tz, slope * Math.hypot(tx, tz), -tx]);
      pushVert(v, rad * ca, y, rad * sa, n[0], n[1], n[2], u, j);
    }
  }
  const stride = segs + 1;
  for (let i = 0; i < segs; i++) {
    const a = i, b = a + 1, c = a + stride + 1, d = a + stride;
    idx.push(a, b, c, a, c, d);
  }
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

function makeLathe(profile, segs = 56) {
  const v = [], idx = [];
  const stride = segs + 1;
  for (let k = 0; k < profile.length; k++) {
    const [r, y, nr, ny] = profile[k];
    const tv = k / Math.max(1, profile.length - 1);
    for (let i = 0; i <= segs; i++) {
      const u = i / segs, a = u * TAU, ca = Math.cos(a), sa = Math.sin(a);
      pushVert(v, r * ca, y, r * sa, nr * ca, ny, nr * sa, u, tv);
    }
  }
  for (let k = 0; k < profile.length - 1; k++) {
    for (let i = 0; i < segs; i++) {
      const a = k * stride + i, b = a + 1;
      const c = (k + 1) * stride + i + 1, d = (k + 1) * stride + i;
      idx.push(a, d, c, a, c, b);
    }
  }
  return { vertices: v, indices: idx };
}

function makeFlutedLathe(profile, segs = 84, fluteAmp = 0.055, fluteCount = 12, uvScaleU = 3.0, uvScaleV = 2.0) {
  // Smooth parametric surface of revolution with sinusoidal sculptural fluting and exact analytical normals
  const v = [], idx = [];
  const stride = segs + 1;
  const rows = profile.length;
  const evalPt = (k, a) => {
    const [r0, y, ampMul = 1] = profile[k];
    const fade = Math.min(1, r0 / 0.14) * ampMul;
    const r = r0 * (1 + fluteAmp * fade * Math.cos(a * fluteCount));
    return [r * Math.cos(a), y, r * Math.sin(a)];
  };
  const epsA = 1e-3;
  for (let k = 0; k < rows; k++) {
    const tv = (k / Math.max(1, rows - 1)) * uvScaleV;
    const kPrev = Math.max(0, k - 1), kNext = Math.min(rows - 1, k + 1);
    for (let i = 0; i <= segs; i++) {
      const u = i / segs, a = u * TAU;
      const p = evalPt(k, a);
      let n;
      if (profile[k][0] < 0.005) {
        n = [0, k === 0 ? -1 : 1, 0];
      } else {
        const dpdk = sub3(evalPt(kNext, a), evalPt(kPrev, a));
        const dpda = sub3(evalPt(k, a + epsA), evalPt(k, a - epsA));
        n = normalize3(cross3(dpdk, dpda));
      }
      pushVert(v, p[0], p[1], p[2], n[0], n[1], n[2], u * uvScaleU, tv);
    }
  }
  for (let k = 0; k < rows - 1; k++) {
    for (let i = 0; i < segs; i++) {
      const a = k * stride + i, b = a + 1;
      const c = (k + 1) * stride + i + 1, d = (k + 1) * stride + i;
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

function makeRingBand(rInner, rOuter, height, segs = 72) {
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

function makePolygonFrame(sides, radius, width, depth, phase = 0) {
  // Architectural chamfered N-sided frame in the XY plane (zero thin wire aliasing)
  const v = [], idx = [];
  const rIn = radius - width * 0.5;
  const rOut = radius + width * 0.5;
  const hz = depth * 0.5;
  const pt = (r, i, z) => {
    const a = (i / sides) * TAU + phase;
    return [r * Math.cos(a), r * Math.sin(a), z];
  };
  for (let i = 0; i < sides; i++) {
    const ni = (i + 1) % sides;
    const i0f = pt(rIn, i, hz), i1f = pt(rIn, ni, hz);
    const o0f = pt(rOut, i, hz), o1f = pt(rOut, ni, hz);
    const i0b = pt(rIn, i, -hz), i1b = pt(rIn, ni, -hz);
    const o0b = pt(rOut, i, -hz), o1b = pt(rOut, ni, -hz);
    const midA = ((i + 0.5) / sides) * TAU + phase;
    const radOut = [Math.cos(midA), Math.sin(midA), 0];
    const radIn = [-radOut[0], -radOut[1], 0];
    addOrientedQuad(v, idx, i0f, o0f, o1f, i1f, [0, 0, 1]);
    addOrientedQuad(v, idx, o0b, i0b, i1b, o1b, [0, 0, -1]);
    addOrientedQuad(v, idx, o0b, o0f, o1f, o1b, radOut);
    addOrientedQuad(v, idx, i0f, i0b, i1b, i1f, radIn);
  }
  return { vertices: v, indices: idx };
}

function makeCurvedApseWall(radius, height, arcAngle, thick, segs = 40) {
  // Curved semi-circular architectural sanctuary apse centered behind -Z
  const v = [], idx = [];
  const rIn = radius;
  const rOut = radius + thick;
  const hy = height * 0.5;
  const pt = (r, a, y) => [r * Math.sin(a), y, -r * Math.cos(a)];
  for (let i = 0; i < segs; i++) {
    const a0 = -arcAngle * 0.5 + (i / segs) * arcAngle;
    const a1 = -arcAngle * 0.5 + ((i + 1) / segs) * arcAngle;
    const am = (a0 + a1) * 0.5;
    const nIn = [-Math.sin(am), 0, Math.cos(am)];
    const nOut = [Math.sin(am), 0, -Math.cos(am)];
    const ib0 = pt(rIn, a0, -hy), ib1 = pt(rIn, a1, -hy);
    const it0 = pt(rIn, a0, hy), it1 = pt(rIn, a1, hy);
    const ob0 = pt(rOut, a0, -hy), ob1 = pt(rOut, a1, -hy);
    const ot0 = pt(rOut, a0, hy), ot1 = pt(rOut, a1, hy);
    addOrientedQuad(v, idx, ib0, ib1, it1, it0, nIn);
    addOrientedQuad(v, idx, ob1, ob0, ot0, ot1, nOut);
    addOrientedQuad(v, idx, it0, it1, ot1, ot0, [0, 1, 0]);
    addOrientedQuad(v, idx, ob0, ob1, ib1, ib0, [0, -1, 0]);
    if (i === 0) addOrientedQuad(v, idx, ob0, ib0, it0, ot0, [-Math.cos(a0), 0, -Math.sin(a0)]);
    if (i === segs - 1) addOrientedQuad(v, idx, ib1, ob1, ot1, it1, [Math.cos(a1), 0, Math.sin(a1)]);
  }
  return { vertices: v, indices: idx };
}

function makeHelicalRibbon(rProfileFn, yStart, yEnd, turns, width, thick, segs = 96) {
  // Swept rectangular sculptural twist ribbon wrapping gracefully around Y
  const v = [], idx = [];
  const hw = width * 0.5, ht = thick * 0.5;
  const evalCenter = t => {
    const y = yStart + (yEnd - yStart) * t;
    const a = t * turns * TAU;
    const r = rProfileFn(t);
    return [r * Math.cos(a), y, r * Math.sin(a), a];
  };
  const rings = [];
  const eps = 1e-3;
  for (let i = 0; i <= segs; i++) {
    const t = i / segs;
    const c = evalCenter(t);
    const c0 = evalCenter(Math.max(0, t - eps));
    const c1 = evalCenter(Math.min(1, t + eps));
    const tang = normalize3([c1[0] - c0[0], c1[1] - c0[1], c1[2] - c0[2]]);
    const rad = normalize3([Math.cos(c[3]), 0, Math.sin(c[3])]);
    const binorm = normalize3(cross3(tang, rad));
    const orthoRad = normalize3(cross3(binorm, tang));
    const taper = Math.sin(Math.PI * Math.min(1, Math.max(0, t)));
    const wEff = hw * (0.28 + 0.72 * Math.pow(taper, 0.35));
    const tEff = ht * (0.35 + 0.65 * Math.pow(taper, 0.35));
    const pt = (dr, db) => [
      c[0] + orthoRad[0] * dr + binorm[0] * db,
      c[1] + orthoRad[1] * dr + binorm[1] * db,
      c[2] + orthoRad[2] * dr + binorm[2] * db,
    ];
    rings.push({
      pts: [pt(-tEff, -wEff), pt(tEff, -wEff), pt(tEff, wEff), pt(-tEff, wEff)],
      nRad: orthoRad,
      nBin: binorm,
    });
  }
  for (let i = 0; i < segs; i++) {
    const a = rings[i], b = rings[i + 1];
    addOrientedQuad(v, idx, a.pts[1], b.pts[1], b.pts[2], a.pts[2], a.nRad);
    addOrientedQuad(v, idx, a.pts[3], b.pts[3], b.pts[0], a.pts[0], [-a.nRad[0], -a.nRad[1], -a.nRad[2]]);
    addOrientedQuad(v, idx, a.pts[2], b.pts[2], b.pts[3], a.pts[3], a.nBin);
    addOrientedQuad(v, idx, a.pts[0], b.pts[0], b.pts[1], a.pts[1], [-a.nBin[0], -a.nBin[1], -a.nBin[2]]);
  }
  return { vertices: v, indices: idx };
}

function makeGear(teeth, rRoot, rTip, rHole, thick) {
  // Precision CNC-machined escapement gear wheel in XZ plane (+Y axis)
  const v = [], idx = [];
  const hy = thick * 0.5;
  const segsPerTooth = 4;
  const total = teeth * segsPerTooth;
  const outer = [];
  const inner = [];
  for (let i = 0; i < total; i++) {
    const sub = i % segsPerTooth;
    const tIdx = Math.floor(i / segsPerTooth);
    const frac = sub === 0 ? 0.0 : sub === 1 ? 0.16 : sub === 2 ? 0.44 : 0.60;
    const a = ((tIdx + frac) / teeth) * TAU;
    const r = (sub === 1 || sub === 2) ? rTip : rRoot;
    outer.push([r * Math.cos(a), r * Math.sin(a)]);
    inner.push([rHole * Math.cos(a), rHole * Math.sin(a)]);
  }
  for (let i = 0; i < total; i++) {
    const ni = (i + 1) % total;
    const o0t = [outer[i][0], hy, outer[i][1]], o1t = [outer[ni][0], hy, outer[ni][1]];
    const o0b = [outer[i][0], -hy, outer[i][1]], o1b = [outer[ni][0], -hy, outer[ni][1]];
    const i0t = [inner[i][0], hy, inner[i][1]], i1t = [inner[ni][0], hy, inner[ni][1]];
    const i0b = [inner[i][0], -hy, inner[i][1]], i1b = [inner[ni][0], -hy, inner[ni][1]];
    // Top & bottom annulus faces
    addOrientedQuad(v, idx, i0t, o0t, o1t, i1t, [0, 1, 0]);
    addOrientedQuad(v, idx, o0b, i0b, i1b, o1b, [0, -1, 0]);
    // Outer tooth edge & inner bore edge
    const edge = sub3(o1t, o0t);
    const nOut = normalize3([-edge[2], 0, edge[0]]);
    const midOut = normalize3([(outer[i][0] + outer[ni][0]) * 0.5, 0, (outer[i][1] + outer[ni][1]) * 0.5]);
    addOrientedQuad(v, idx, o0b, o1b, o1t, o0t, dot3(nOut, midOut) >= 0 ? nOut : [-nOut[0], 0, -nOut[2]]);
    const midIn = normalize3([-(inner[i][0] + inner[ni][0]) * 0.5, 0, -(inner[i][1] + inner[ni][1]) * 0.5]);
    addOrientedQuad(v, idx, i1b, i0b, i0t, i1t, midIn);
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
// Curated KSL Kintsugi Shader Graph for World 4 (KSL Shader Forge)
// ---------------------------------------------------------------------------

function buildKslForgeGraph() {
  const n = (id, op) => ({ id, op });
  const flt = (id, value) => n(id, { type: 'float', value });
  const vec2 = (id, value) => n(id, { type: 'vec2', value });
  const vec3 = (id, value) => n(id, { type: 'vec3', value });
  return JSON.stringify({
    name: 'komyo_kintsugi_forge',
    kind: 'material',
    nodes: [
      // Subtle living surface displacement along normal (strictly vertex-valid inputs)
      n('wp', { type: 'world_pos' }),
      n('nrm', { type: 'normal' }),
      n('t', { type: 'time' }),
      flt('v_freq', 2.4),
      n('wp_s', { type: 'mul', a: 'wp', b: 'v_freq' }),
      vec3('v_drift_v', [0.14, 0.34, -0.18]),
      n('v_drift', { type: 'mul', a: 'v_drift_v', b: 't' }),
      n('v_p', { type: 'add', a: 'wp_s', b: 'v_drift' }),
      n('v_n3', { type: 'noise3d', p: 'v_p' }),
      flt('half', 0.5),
      n('v_nc', { type: 'sub', a: 'v_n3', b: 'half' }),
      n('wy', { type: 'swizzle', a: 'wp', mask: 'y' }),
      flt('wy_f', 3.6),
      n('wy_s', { type: 'mul', a: 'wy', b: 'wy_f' }),
      flt('tw_f', 1.3),
      n('tw_s', { type: 'mul', a: 't', b: 'tw_f' }),
      n('w_arg', { type: 'sub', a: 'wy_s', b: 'tw_s' }),
      n('w_sin', { type: 'sin', a: 'w_arg' }),
      flt('w_mix', 0.25),
      n('w_term', { type: 'mul', a: 'w_sin', b: 'w_mix' }),
      n('v_comb', { type: 'add', a: 'v_nc', b: 'w_term' }),
      flt('v_amp', 0.048),
      n('v_disp', { type: 'mul', a: 'v_comb', b: 'v_amp' }),
      n('nrm_u', { type: 'normalize', a: 'nrm' }),
      n('v_off', { type: 'mul', a: 'nrm_u', b: 'v_disp' }),

      // Fragment domain-warped Voronoi fracture cracks + ridged FBM Kintsugi veins + sapphire Fresnel rim
      n('uv', { type: 'uv' }),
      flt('uv_s1_k', 4.2),
      n('uv_s1', { type: 'mul', a: 'uv', b: 'uv_s1_k' }),
      vec2('flow1_v', [0.09, -0.07]),
      n('flow1', { type: 'mul', a: 'flow1_v', b: 't' }),
      n('p_fbm', { type: 'add', a: 'uv_s1', b: 'flow1' }),
      n('fbm', { type: 'fbm2d', p: 'p_fbm', octaves: 5 }),

      // Voronoi cell boundaries (high `vor` = sharp polygonal ceramic fracture seams, zero polka dots!)
      flt('uv_s2_k', 5.2),
      n('uv_s2', { type: 'mul', a: 'uv', b: 'uv_s2_k' }),
      vec2('flow2_v', [-0.06, 0.08]),
      n('flow2', { type: 'mul', a: 'flow2_v', b: 't' }),
      n('uv_s2_t', { type: 'add', a: 'uv_s2', b: 'flow2' }),
      vec2('warp_dir', [0.88, -0.74]),
      n('warp_off', { type: 'mul', a: 'warp_dir', b: 'fbm' }),
      n('p_vor', { type: 'add', a: 'uv_s2_t', b: 'warp_off' }),
      n('vor', { type: 'voronoi2d', p: 'p_vor' }),
      flt('c_e0', 0.56),
      flt('c_e1', 0.78),
      n('crack', { type: 'smoothstep', a: 'c_e0', b: 'c_e1', c: 'vor' }),

      // Secondary fine ridged Kintsugi hairline veins from higher-frequency FBM
      flt('uv_s3_k', 8.4),
      n('uv_s3', { type: 'mul', a: 'uv', b: 'uv_s3_k' }),
      n('p_fbm2', { type: 'add', a: 'uv_s3', b: 'warp_off' }),
      n('fbm2', { type: 'fbm2d', p: 'p_fbm2', octaves: 4 }),
      flt('two', 2.0),
      flt('one', 1.0),
      flt('zero', 0.0),
      n('f2_2', { type: 'mul', a: 'fbm2', b: 'two' }),
      n('f2_c', { type: 'sub', a: 'f2_2', b: 'one' }),
      n('f2_a', { type: 'abs', a: 'f2_c' }),
      n('ridge', { type: 'one_minus', a: 'f2_a' }),
      flt('r_e0', 0.89),
      flt('r_e1', 0.99),
      n('fine_r', { type: 'smoothstep', a: 'r_e0', b: 'r_e1', c: 'ridge' }),
      flt('fine_k', 0.58),
      n('fine_w', { type: 'mul', a: 'fine_r', b: 'fine_k' }),

      n('vein_sum', { type: 'add', a: 'crack', b: 'fine_w' }),
      n('vein', { type: 'clamp', a: 'vein_sum', b: 'zero', c: 'one' }),

      flt('fres_pow', 3.6),
      n('fres', { type: 'fresnel', power: 'fres_pow' }),

      vec3('c_dark', [0.016, 0.020, 0.038]),
      vec3('c_sapphire', [0.14, 0.56, 1.0]),
      vec3('c_verm', [0.95, 0.24, 0.04]),
      vec3('c_gold', [1.0, 0.74, 0.18]),

      n('col_mid', { type: 'mix', a: 'c_dark', b: 'c_sapphire', c: 'fres' }),
      n('base_col', { type: 'mix', a: 'col_mid', b: 'c_gold', c: 'vein' }),

      n('vein_sq', { type: 'mul', a: 'vein', b: 'vein' }),
      n('hot_tint', { type: 'mix', a: 'c_verm', b: 'c_gold', c: 'vein_sq' }),
      flt('v_gain', 1.42),
      n('v_w', { type: 'mul', a: 'vein', b: 'v_gain' }),
      n('emit_vein', { type: 'mul', a: 'hot_tint', b: 'v_w' }),

      flt('f_gain', 1.15),
      n('f_w', { type: 'mul', a: 'fres', b: 'f_gain' }),
      n('emit_rim', { type: 'mul', a: 'c_sapphire', b: 'f_w' }),
      n('emissive_col', { type: 'add', a: 'emit_vein', b: 'emit_rim' }),

      flt('r_lo', 0.12),
      flt('r_hi', 0.36),
      n('rough', { type: 'mix', a: 'r_hi', b: 'r_lo', c: 'vein' }),
      flt('metal', 0.76),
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
// 50,000-Splat Velvet Plush Monolith Generator (World 5 - id: 'nebula')
// ---------------------------------------------------------------------------

function generateVelvetMonolithSplats(count = 50000) {
  let seed = 0x7e1fe701 >>> 0;
  const rand = () => {
    seed = (seed + 0x6d2b79f5) >>> 0;
    let t = Math.imul(seed ^ (seed >>> 15), 1 | seed);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };

  const positions = new Float32Array(count * 3);
  const scales = new Float32Array(count * 3);
  const rotations = new Float32Array(count * 4);
  const colors = new Float32Array(count * 3);
  const opacities = new Float32Array(count);

  const rx = 1.04, ry = 1.04, rz = 0.44;
  const pExp = 3.2;
  const invP = 1.0 / pExp;
  const yOff = 0.12;
  const keyDir = normalize3([-0.55, 0.68, 0.58]);
  const rimDir = normalize3([0.64, 0.30, -0.71]);
  const viewApprox = normalize3([0.30, 0.14, 0.94]);

  // Smooth radial superellipsoid projection (C^2 bounded Jacobian everywhere, ZERO axial seams!)
  const GOLDEN_ANGLE = Math.PI * (3 - Math.sqrt(5));
  const sampleSurface = (idx, total) => {
    const uz = 1 - ((idx + 0.5 + (rand() - 0.5) * 0.85) / total) * 2;
    const clampedZ = Math.max(-0.9999, Math.min(0.9999, uz));
    const phi = idx * GOLDEN_ANGLE + (rand() - 0.5) * 0.35;
    const rxy = Math.sqrt(Math.max(0, 1 - clampedZ * clampedZ));
    const ux = rxy * Math.cos(phi);
    const uy = rxy * Math.sin(phi);
    const ax = Math.abs(ux) / rx;
    const ay = Math.abs(uy) / ry;
    const az = Math.abs(clampedZ) / rz;
    const scaleR = Math.pow(Math.pow(ax, pExp) + Math.pow(ay, pExp) + Math.pow(az, pExp), -invP);
    const px = ux * scaleR;
    const py = uy * scaleR;
    const pz = clampedZ * scaleR;
    const nx = Math.sign(px) * Math.pow(Math.abs(px) / rx, pExp - 1) / rx;
    const ny = Math.sign(py) * Math.pow(Math.abs(py) / ry, pExp - 1) / ry;
    const nz = Math.sign(pz) * Math.pow(Math.abs(pz) / rz, pExp - 1) / rz;
    return { pos: [px, py + yOff, pz], localY: py, nrm: normalize3([nx, ny, nz]) };
  };

  const evalUrushiGold = (px, localY) => {
    // Deep linear-RGB Kyoto Urushi Crimson top -> Vermilion Lacquer -> Burnt Persimmon -> Burnished 24k Gold bottom
    const wave = 0.055 * Math.sin(px * 2.2 + localY * 1.5);
    const t = Math.min(1, Math.max(0, (localY + ry) / (2 * ry) + wave));
    const stops = [
      [0.00, 0.86, 0.48, 0.050],
      [0.36, 0.78, 0.25, 0.018],
      [0.68, 0.64, 0.075, 0.010],
      [1.00, 0.40, 0.016, 0.006],
    ];
    for (let s = 0; s < stops.length - 1; s++) {
      const a = stops[s], b = stops[s + 1];
      if (t <= b[0] || s === stops.length - 2) {
        const k = Math.min(1, Math.max(0, (t - a[0]) / (b[0] - a[0])));
        return [
          a[1] * (1 - k) + b[1] * k,
          a[2] * (1 - k) + b[2] * k,
          a[3] * (1 - k) + b[3] * k,
        ];
      }
    }
    return [0.40, 0.016, 0.006];
  };

  const writeSplat = (i, pos, scl, qWxyz, col, opa) => {
    positions[i * 3 + 0] = pos[0];
    positions[i * 3 + 1] = pos[1];
    positions[i * 3 + 2] = pos[2];
    scales[i * 3 + 0] = scl[0];
    scales[i * 3 + 1] = scl[1];
    scales[i * 3 + 2] = scl[2];
    rotations[i * 4 + 0] = qWxyz[0];
    rotations[i * 4 + 1] = qWxyz[1];
    rotations[i * 4 + 2] = qWxyz[2];
    rotations[i * 4 + 3] = qWxyz[3];
    colors[i * 3 + 0] = col[0];
    colors[i * 3 + 1] = col[1];
    colors[i * 3 + 2] = col[2];
    opacities[i] = opa;
  };

  const undercoatN = 12000;
  const tuftsN = Math.floor((count - undercoatN) / 2); // 19,000 tufts x 2 segments = 38,000 fibers

  // 1. Deep plush undercoat foundation (12,000 soft overlapping Gaussians, zero dark gaps)
  for (let i = 0; i < undercoatN; i++) {
    const { pos, localY, nrm } = sampleSurface(i, undercoatN);
    const basePos = [
      pos[0] - nrm[0] * 0.014,
      pos[1] - nrm[1] * 0.014,
      pos[2] - nrm[2] * 0.014,
    ];
    const ref = Math.abs(nrm[1]) > 0.9 ? [1, 0, 0] : [0, 1, 0];
    const t1 = normalize3(cross3(ref, nrm));
    const t2 = normalize3(cross3(nrm, t1));
    const q = quatFromBasisWxyz(t1, t2, nrm);
    const [br, bg, bb] = evalUrushiGold(pos[0], localY);
    const ndl = Math.max(0, dot3(nrm, keyDir));
    const shade = 0.08 + 0.28 * ndl;
    const fill = (1 - ndl) * 0.22;
    writeSplat(
      i,
      basePos,
      [0.044, 0.044, 0.036],
      q,
      [br * shade + 0.016 * fill, bg * shade + 0.022 * fill, bb * shade + 0.055 * fill],
      0.66,
    );
  }

  // 2. 38,000 oriented anisotropic velvet fiber strands (19,000 2-segment curled plush tufts)
  let cursor = undercoatN;
  for (let t = 0; t < tuftsN; t++) {
    const { pos, localY, nrm } = sampleSurface(t, tuftsN);
    const [px, py, pz] = pos;
    // Continuous silky diagonal brush flow + smooth 3D trig curl (zero top-crown parting notch)
    const curlRaw = [
      0.24 + 0.26 * Math.sin(localY * 2.4 + pz * 2.8) + 0.10 * Math.cos(px * 3.8),
      -0.16 + 0.22 * Math.cos(px * 2.3 - pz * 2.6),
      0.10 + 0.18 * Math.sin(px * 2.1 + localY * 2.5),
    ];
    const cn = dot3(curlRaw, nrm);
    const tangCurl = [
      curlRaw[0] - nrm[0] * cn,
      curlRaw[1] - nrm[1] * cn,
      curlRaw[2] - nrm[2] * cn,
    ];
    const jitter = (rand() - 0.5) * 0.14;
    const [br, bg, bb] = evalUrushiGold(px, localY);
    const ndl = Math.max(0, dot3(nrm, keyDir));
    const rim = Math.pow(Math.max(0, 1 - Math.abs(dot3(nrm, viewApprox))), 2.6) * 0.34
      + Math.max(0, dot3(nrm, rimDir)) * 0.16;
    const wrapDiff = 0.22 + 0.88 * Math.pow(ndl, 1.15);
    const shadowFill = Math.pow(1 - ndl, 1.5) * 0.30;

    for (let seg = 0; seg < 2; seg++) {
      if (cursor >= count) break;
      const tipT = seg === 0 ? 0.28 : 0.90;
      const bend = seg === 0 ? 0.38 : 0.86;
      const dir = normalize3([
        nrm[0] + tangCurl[0] * bend + jitter * 0.22,
        nrm[1] + tangCurl[1] * bend,
        nrm[2] + tangCurl[2] * bend + jitter * 0.22,
      ]);
      const dist = seg === 0 ? 0.020 : 0.058;
      const fPos = [
        px + dir[0] * dist,
        py + dir[1] * dist,
        pz + dir[2] * dist,
      ];
      const ref = Math.abs(dir[1]) > 0.9 ? [1, 0, 0] : [0, 1, 0];
      const fx = normalize3(cross3(ref, dir));
      const fy = normalize3(cross3(dir, fx));
      const q = quatFromBasisWxyz(fx, fy, dir);

      // Deep velvet root-to-tip AO + warm silky specular sheen on fiber tips
      const ao = 0.14 + 0.86 * tipT;
      const tipSpec = seg === 1 ? (0.12 * Math.pow(ndl, 2.8) + 0.20 * rim) : 0.0;
      const toneVar = 0.90 + 0.20 * rand();
      const cr = (br * wrapDiff * ao + 0.020 * shadowFill * ao + tipSpec * (0.45 + 0.75 * br)) * toneVar;
      const cg = (bg * wrapDiff * ao + 0.032 * shadowFill * ao + tipSpec * (0.20 + 0.75 * bg)) * toneVar;
      const cb = (bb * wrapDiff * ao + 0.085 * shadowFill * ao + tipSpec * 0.14) * toneVar;
      const scaleW = seg === 0 ? 0.012 : 0.011;
      const scaleL = seg === 0 ? 0.046 : 0.054;
      const opa = seg === 0 ? 0.58 : 0.44;

      writeSplat(cursor++, fPos, [scaleW, scaleW, scaleL], q, [cr, cg, cb], opa);
    }
  }

  return { positions, scales, rotations, colors, opacities };
}

// ---------------------------------------------------------------------------
// 5 Bespoke Showcase World Builders (ZERO Recycled TorusKnot)
// ---------------------------------------------------------------------------

function buildCrystalSanctuary(v) {
  const sb = new SceneBuilder();
  const yShift = 0.24;

  // Tall Slender Museum Baccarat Faceted Optical Chalice & Concentric Fresnel Crown
  const chaliceProfile = [
    [0.001, -0.82, 0],
    [0.40, -0.82, 0],
    [0.42, -0.76, 0],
    [0.28, -0.68, 0],
    [0.14, -0.52, 0.15],
    [0.12, -0.34, 0.25],
    [0.22, -0.14, 0.55],
    [0.44, 0.08, 0.90],
    [0.58, 0.34, 1.0],
    [0.62, 0.60, 1.0],
    [0.54, 0.84, 0.85],
    [0.44, 0.98, 0.55],
    [0.48, 1.04, 0.25],
    [0.44, 1.06, 0],
    [0.36, 0.96, 0],
    [0.001, 0.84, 0],
  ];
  const gChalice = sb.addGeometry(makeFlutedLathe(chaliceProfile, 112, 0.032, 16, 2.0, 1.0));
  const gCrownLens = sb.addGeometry(makeTorus(0.42, 0.058, 72, 28));
  const gGemPrism = sb.addGeometry(makeFacetedGem(0.23, 0.58, 8));
  const gSeedOrb = sb.addGeometry(makeSphere(0.14, 40, 28));
  const gSeedRing = sb.addGeometry(makeTorus(0.24, 0.016, 56, 16));

  // Compact dark obsidian sanctuary stage cleanly >= 56px above bottom dock
  const gStage = sb.addGeometry(makeBeveledDisk(2.02, 0.14, 0.036, 72));
  const gRingInner = sb.addGeometry(makeRingBand(0.86, 0.90, 0.016, 72));
  const gRingOuter = sb.addGeometry(makeRingBand(1.70, 1.75, 0.016, 80));
  const gPed1 = sb.addGeometry(makeBeveledDisk(0.76, 0.14, 0.026, 64));
  const gPed2 = sb.addGeometry(makeBeveledDisk(0.54, 0.11, 0.022, 64));
  const gCradle = sb.addGeometry(makeRingBand(0.40, 0.46, 0.042, 64));

  // Taller Curved Semi-Circular Architectural Refraction Apse (100% opaque coverage behind glass)
  const gApseWall = sb.addGeometry(makeCurvedApseWall(1.70, 2.66, Math.PI * 0.78, 0.16, 48));
  const gApseArch = sb.addGeometry(makeCurvedApseWall(1.64, 0.09, Math.PI * 0.80, 0.24, 48));
  const gApseRib = sb.addGeometry(makeBox(0.13, 2.54, 0.16));
  const gChannelFrame = sb.addGeometry(makeBox(0.15, 2.40, 0.09));
  const gLightStrip = sb.addGeometry(makeBox(0.064, 2.28, 0.04));

  const mFloor = sb.addMaterial({
    name: 'Polished Obsidian Stage',
    base_color: [0.018, 0.021, 0.032, 1],
    metallic: 0.24,
    roughness: 0.11,
    clearcoat: 0.82,
    clearcoat_roughness: 0.05,
  });
  const mApseObsidian = sb.addMaterial({
    name: 'Satin Apse Obsidian',
    base_color: [0.018, 0.022, 0.034, 1],
    metallic: 0.34,
    roughness: 0.28,
  });
  const mBrushedHousing = sb.addMaterial({
    name: 'Brushed Bronze Housing',
    base_color: [0.14, 0.13, 0.13, 1],
    metallic: 0.86,
    roughness: 0.30,
  });
  const mGold = sb.addMaterial({
    name: 'Brushed Sanctuary Gold',
    base_color: [0.92, 0.68, 0.26, 1],
    metallic: 0.95,
    roughness: 0.18,
    anisotropy: 0.4,
  });
  const mUrushiSeed = sb.addMaterial({
    name: 'Kyoto Vermilion Jewel',
    base_color: [0.74, 0.04, 0.02, 1],
    metallic: 0.12,
    roughness: 0.12,
    clearcoat: 1.0,
    clearcoat_roughness: 0.04,
    emissive: [0.22, 0.025, 0.01],
  });
  // Water-clear optical crystal (controlled thickness for razor-crisp refracted apse bands)
  const mCrystalHero = sb.addMaterial({
    name: 'Optical Crown Crystal',
    base_color: [0.98, 0.99, 1.0, 1.0],
    metallic: 0.0,
    roughness: 0.008,
    transmission: 0.98,
    ior: 1.54,
    thickness: 0.62,
    attenuation_color: [0.86, 0.95, 1.0],
    attenuation_distance: 4.2,
    clearcoat: 0.0,
    specular_intensity: 1.0,
    double_sided: false,
    blend: false,
  });
  const mCrystalSapphire = sb.addMaterial({
    name: 'Sapphire Optical Prism',
    base_color: [0.95, 0.98, 1.0, 1.0],
    metallic: 0.0,
    roughness: 0.008,
    transmission: 0.98,
    ior: 1.62,
    thickness: 0.72,
    attenuation_color: [0.72, 0.90, 1.0],
    attenuation_distance: 3.4,
    clearcoat: 0.0,
    specular_intensity: 1.0,
    double_sided: false,
    blend: false,
  });
  const mCrystalAmber = sb.addMaterial({
    name: 'Champagne Optical Prism',
    base_color: [1.0, 0.98, 0.94, 1.0],
    metallic: 0.0,
    roughness: 0.008,
    transmission: 0.98,
    ior: 1.58,
    thickness: 0.72,
    attenuation_color: [1.0, 0.88, 0.68],
    attenuation_distance: 3.4,
    clearcoat: 0.0,
    specular_intensity: 1.0,
    double_sided: false,
    blend: false,
  });
  // Slender high-contrast architectural apse light channels for sharp crystal refraction
  const mStripGold = sb.addMaterial({
    name: 'Champagne Gold Channel',
    base_color: [1.0, 0.82, 0.42, 1],
    emissive: [1.65, 1.08, 0.30],
    unlit: true,
  });
  const mStripIvory = sb.addMaterial({
    name: 'Gallery Ivory Channel',
    base_color: [0.96, 0.94, 0.88, 1],
    emissive: [1.25, 1.18, 1.02],
    unlit: true,
  });
  const mStripVermilion = sb.addMaterial({
    name: 'Restrained Vermilion Channel',
    base_color: [0.95, 0.16, 0.05, 1],
    emissive: [1.85, 0.22, 0.05],
    unlit: true,
  });
  const mStripCobalt = sb.addMaterial({
    name: 'Restrained Cobalt Channel',
    base_color: [0.18, 0.56, 1.0, 1],
    emissive: [0.22, 0.74, 2.05],
    unlit: true,
  });

  // Circular dark obsidian stage & gold inlay rings
  sb.addInstance(gStage, mFloor, mat4TRS(0, -1.14 + yShift, 0));
  sb.addInstance(gRingInner, mGold, mat4TRS(0, -1.064 + yShift, 0));
  sb.addInstance(gRingOuter, mGold, mat4TRS(0, -1.064 + yShift, 0));
  sb.addInstance(gPed1, mApseObsidian, mat4TRS(0, -0.99 + yShift, 0));
  sb.addInstance(gPed2, mApseObsidian, mat4TRS(0, -0.86 + yShift, 0));
  sb.addInstance(gCradle, mGold, mat4TRS(0, -0.78 + yShift, 0));

  // Curved semi-circular architectural apse directly behind the crystal
  sb.addInstance(gApseWall, mApseObsidian, mat4TRS(0, 0.24 + yShift, 0.14));
  sb.addInstance(gApseArch, mGold, mat4TRS(0, 1.58 + yShift, 0.14));
  sb.addInstance(gApseArch, mBrushedHousing, mat4TRS(0, -1.05 + yShift, 0.14));

  const ribCount = 11;
  const arcSpan = Math.PI * 0.72;
  for (let i = 0; i < ribCount; i++) {
    const a = -arcSpan * 0.5 + (i / (ribCount - 1)) * arcSpan;
    const rx = 1.66 * Math.sin(a), rz = -1.66 * Math.cos(a) + 0.14;
    sb.addInstance(gApseRib, mApseObsidian, mat4TRS(rx, 0.25 + yShift, rz, 0, -a, 0));
    if (i < ribCount - 1) {
      const am = a + (arcSpan / (ribCount - 1)) * 0.5;
      const cx = 1.68 * Math.sin(am), cz = -1.68 * Math.cos(am) + 0.14;
      sb.addInstance(gChannelFrame, mBrushedHousing, mat4TRS(cx, 0.25 + yShift, cz, 0, -am, 0));
      const sx = 1.65 * Math.sin(am), sz = -1.65 * Math.cos(am) + 0.14;
      const stripMat = i === 1 || i === 2 ? mStripVermilion
        : i === 7 || i === 8 ? mStripCobalt
        : i === 4 || i === 5 ? mStripGold
        : mStripIvory;
      sb.addInstance(gLightStrip, stripMat, mat4TRS(sx, 0.25 + yShift, sz, 0, -am, 0));
    }
  }

  // Delicate suspended Kyoto vermilion jewel & fine gold rings INSIDE the clear optical bowl
  sb.addInstance(gSeedOrb, mUrushiSeed, mat4TRS(0, 0.44 + yShift, 0.0));
  const seedRing1Idx = sb.addInstance(gSeedRing, mGold, mat4TRS(0, 0.44 + yShift, 0.0, 0.65, 0.25, 0.2));
  const seedRing2Idx = sb.addInstance(gSeedRing, mGold, mat4TRS(0, 0.44 + yShift, 0.0, -0.72, -0.45, 0.4));

  // Hero Sculpted Optical Chalice + Concentric Fresnel Lens Crown + 2 Flanking Faceted Crystal Prisms
  const chaliceIdx = sb.addInstance(gChalice, mCrystalHero, mat4TRS(0, 0.06 + yShift, 0.0, 0, 0.16, 0));
  const crownIdx = sb.addInstance(gCrownLens, mCrystalHero, mat4TRS(0, 1.24 + yShift, 0.0, 0.16, 0, 0));
  const prismLeftIdx = sb.addInstance(gGemPrism, mCrystalSapphire, mat4TRS(-0.98, 0.24 + yShift, 0.34, 0.22, 0.42, -0.18));
  const prismRightIdx = sb.addInstance(gGemPrism, mCrystalAmber, mat4TRS(0.98, 0.28 + yShift, 0.30, -0.18, -0.35, 0.20));

  const matrices = sb.uploadTo(v);
  return {
    matrices,
    animate(t) {
      matrices.set(mat4TRS(0, 0.06 + yShift, 0, 0, 0.16 + t * 0.24, 0), chaliceIdx * 16);
      matrices.set(mat4TRS(0, 1.24 + yShift + 0.04 * Math.sin(t * 1.1), 0, 0.16 + 0.08 * Math.sin(t * 0.7), t * 0.35, 0), crownIdx * 16);
      matrices.set(mat4TRS(0, 0.44 + yShift, 0, 0.65 + t * 0.45, 0.25 + t * 0.55, 0.2), seedRing1Idx * 16);
      matrices.set(mat4TRS(0, 0.44 + yShift, 0, -0.72 - t * 0.38, -0.45 + t * 0.42, 0.4), seedRing2Idx * 16);
      matrices.set(mat4TRS(-0.98, 0.24 + yShift + 0.07 * Math.sin(t * 0.9), 0.34, 0.22, 0.42 + t * 0.42, -0.18), prismLeftIdx * 16);
      matrices.set(mat4TRS(0.98, 0.28 + yShift + 0.07 * Math.cos(t * 0.85), 0.30, -0.18, -0.35 - t * 0.38, 0.20), prismRightIdx * 16);
      v.setTransforms(matrices);
    },
  };
}

function buildSoftboxStudio(v) {
  const sb = new SceneBuilder();

  // Wide circular beveled studio floor dissolving seamlessly via linear fog into gallery backdrop
  const gFloor = sb.addGeometry(makeBeveledDisk(10.0, 0.16, 0.04, 88));
  const gPlinth = sb.addGeometry(makeBeveledDisk(1.06, 0.20, 0.036, 72));
  const gPlinthRing = sb.addGeometry(makeRingBand(1.18, 1.25, 0.016, 76));
  const gContactShadow = sb.addGeometry(makeBeveledDisk(0.74, 0.008, 0.002, 56));

  // Bespoke Hero: Tall Sculpted Brushed-Titanium Amphora wrapped in 6 Bold Helical 24k Gold Ribbons
  const amphoraProfile = [
    [0.001, -0.96, 0, -1],
    [0.48, -0.96, 0, -1],
    [0.52, -0.86, 0.85, -0.52],
    [0.38, -0.68, 0.92, -0.38],
    [0.29, -0.42, 0.98, 0.18],
    [0.50, -0.06, 0.88, 0.46],
    [0.64, 0.32, 0.99, 0.10],
    [0.52, 0.68, 0.90, -0.42],
    [0.27, 0.96, 0.96, -0.26],
    [0.36, 1.12, 0.82, 0.56],
    [0.24, 1.22, 0.65, 0.76],
    [0.001, 1.26, 0, 1],
  ];
  const gAmphora = sb.addGeometry(makeLathe(amphoraProfile, 84));
  const gCollarBot = sb.addGeometry(makeTorus(0.42, 0.044, 68, 22));
  const gCollarNeck = sb.addGeometry(makeTorus(0.31, 0.038, 68, 22));
  const gFinial = sb.addGeometry(makeFacetedGem(0.18, 0.32, 8));
  const gHelixRibbon = sb.addGeometry(makeHelicalRibbon(
    t => 0.40 + 0.34 * Math.sin(t * Math.PI) + 0.06 * Math.sin(t * TAU),
    -0.86, 1.08, 0.85, 0.115, 0.050, 92,
  ));

  // Sleek angled matte-graphite studio reflector baffles framing wider stage
  const gBaffle = sb.addGeometry(makeBox(0.86, 2.52, 0.08));
  const gBaffleTrim = sb.addGeometry(makeBox(0.90, 0.038, 0.11));

  // 3-layer photographic studio softboxes (deep bezel + silk edge + mid luminance + luminous center hotspot)
  const gFrameSide = sb.addGeometry(makeBox(1.70, 2.96, 0.09));
  const gOuterSide = sb.addGeometry(makeBox(1.56, 2.82, 0.03));
  const gMidSide = sb.addGeometry(makeBox(1.26, 2.34, 0.025));
  const gCoreSide = sb.addGeometry(makeBox(0.84, 1.66, 0.02));
  const gFrameMid = sb.addGeometry(makeBox(1.80, 3.08, 0.09));
  const gOuterMid = sb.addGeometry(makeBox(1.66, 2.94, 0.03));
  const gMidMid = sb.addGeometry(makeBox(1.36, 2.46, 0.025));
  const gCoreMid = sb.addGeometry(makeBox(0.92, 1.76, 0.02));

  const mFloor = sb.addMaterial({
    name: 'Studio Obsidian Floor',
    base_color: [0.040, 0.044, 0.056, 1],
    metallic: 0.38,
    roughness: 0.14,
    clearcoat: 0.56,
    clearcoat_roughness: 0.08,
  });
  const mPlinth = sb.addMaterial({
    name: 'Anodized Plinth',
    base_color: [0.036, 0.040, 0.052, 1],
    metallic: 0.68,
    roughness: 0.22,
  });
  const mShadowDisc = sb.addMaterial({
    name: 'Contact Shadow',
    base_color: [0.004, 0.004, 0.006, 1],
    metallic: 0.0,
    roughness: 0.98,
  });
  const mAmphoraTitanium = sb.addMaterial({
    name: 'Brushed Warm Titanium',
    base_color: [0.34, 0.36, 0.42, 1],
    metallic: 0.92,
    roughness: 0.19,
    clearcoat: 0.72,
    clearcoat_roughness: 0.06,
  });
  const mGold = sb.addMaterial({
    name: 'Brushed 24k Gold',
    base_color: [0.92, 0.62, 0.20, 1],
    metallic: 0.96,
    roughness: 0.16,
    anisotropy: 0.52,
  });
  const mBaffle = sb.addMaterial({
    name: 'Acoustic Graphite Baffle',
    base_color: [0.065, 0.070, 0.088, 1],
    metallic: 0.52,
    roughness: 0.36,
  });
  const mBezel = sb.addMaterial({
    name: 'Matte Aluminum Softbox Housing',
    base_color: [0.020, 0.022, 0.028, 1],
    metallic: 0.65,
    roughness: 0.45,
  });
  // Luminous 3-step HDR photographic studio silk diffusers (unlit: true, zero fog attenuation)
  const mAmberOuter = sb.addMaterial({ name: 'Tungsten Outer', base_color: [0.85, 0.24, 0.05, 1], emissive: [0.80, 0.22, 0.04], unlit: true });
  const mAmberMid = sb.addMaterial({ name: 'Tungsten Mid', base_color: [1.0, 0.38, 0.10, 1], emissive: [1.35, 0.46, 0.10], unlit: true });
  const mAmberCore = sb.addMaterial({ name: 'Tungsten Core', base_color: [1.0, 0.68, 0.32, 1], emissive: [1.95, 0.92, 0.32], unlit: true });

  const mDayOuter = sb.addMaterial({ name: 'Daylight Outer', base_color: [0.76, 0.73, 0.68, 1], emissive: [0.58, 0.56, 0.51], unlit: true });
  const mDayMid = sb.addMaterial({ name: 'Daylight Mid', base_color: [0.92, 0.89, 0.84, 1], emissive: [0.98, 0.94, 0.86], unlit: true });
  const mDayCore = sb.addMaterial({ name: 'Daylight Core', base_color: [1.0, 0.98, 0.94, 1], emissive: [1.45, 1.40, 1.28], unlit: true });

  const mSapphOuter = sb.addMaterial({ name: 'Sapphire Outer', base_color: [0.12, 0.36, 0.86, 1], emissive: [0.12, 0.36, 0.92], unlit: true });
  const mSapphMid = sb.addMaterial({ name: 'Sapphire Mid', base_color: [0.22, 0.56, 1.0, 1], emissive: [0.26, 0.64, 1.55], unlit: true });
  const mSapphCore = sb.addMaterial({ name: 'Sapphire Core', base_color: [0.48, 0.80, 1.0, 1], emissive: [0.56, 1.05, 2.20], unlit: true });

  // Circular stage, plinth, gold inlay, and contact shadow disc
  sb.addInstance(gFloor, mFloor, mat4TRS(0, -1.24, 0));
  sb.addInstance(gPlinthRing, mGold, mat4TRS(0, -1.152, 0));
  sb.addInstance(gPlinth, mPlinth, mat4TRS(0, -1.06, 0));
  sb.addInstance(gContactShadow, mShadowDisc, mat4TRS(0, -0.954, 0));

  // Angled acoustic reflector baffles framing the studio cleanly without obscuring softbox streaks
  const baffles = [
    { pos: [-3.18, 0.08, -0.25], rotY: 0.52 },
    { pos: [3.18, 0.08, -0.25], rotY: -0.52 },
  ];
  for (const bf of baffles) {
    sb.addInstance(gBaffle, mBaffle, mat4TRS(bf.pos[0], bf.pos[1], bf.pos[2], 0, bf.rotY, 0));
    sb.addInstance(gBaffleTrim, mGold, mat4TRS(bf.pos[0], -1.16, bf.pos[2], 0, bf.rotY, 0));
    sb.addInstance(gBaffleTrim, mGold, mat4TRS(bf.pos[0], 1.34, bf.pos[2], 0, bf.rotY, 0));
  }

  // Hero Sculpture assembly (animated together)
  const heroItems = [];
  const addHero = (geom, mat, localM) => {
    const idx = sb.addInstance(geom, mat, mat4Mul(mat4TRS(0, 0.06, 0, 0, 0.24, 0), localM));
    heroItems.push({ idx, local: localM });
  };
  addHero(gAmphora, mAmphoraTitanium, mat4TRS(0, 0, 0));
  addHero(gCollarBot, mGold, mat4TRS(0, -0.82, 0));
  addHero(gCollarNeck, mGold, mat4TRS(0, 0.96, 0));
  addHero(gFinial, mGold, mat4TRS(0, 1.40, 0));
  for (let k = 0; k < 6; k++) {
    addHero(gHelixRibbon, mGold, mat4TRS(0, 0, 0, 0, (k / 6) * TAU, 0));
  }

  // Place 3 luminous photographic 3-layer softbox diffusers behind each Heitz LTC light (right-handed basis!)
  const placeSoftbox = (pos, dir, right, up, frameG, outerG, midG, coreG, outerM, midM, coreM) => {
    const d = normalize3(dir), u = normalize3(up);
    const r = normalize3(cross3(u, d)); // right-handed: cross(r, u) === +d
    const corePos = [pos[0] - d[0] * 0.032, pos[1] - d[1] * 0.032, pos[2] - d[2] * 0.032];
    const midPos = [pos[0] - d[0] * 0.056, pos[1] - d[1] * 0.056, pos[2] - d[2] * 0.056];
    const outerPos = [pos[0] - d[0] * 0.082, pos[1] - d[1] * 0.082, pos[2] - d[2] * 0.082];
    const framePos = [pos[0] - d[0] * 0.135, pos[1] - d[1] * 0.135, pos[2] - d[2] * 0.135];
    sb.addInstance(coreG, coreM, mat4Basis(corePos, r, u, d));
    sb.addInstance(midG, midM, mat4Basis(midPos, r, u, d));
    sb.addInstance(outerG, outerM, mat4Basis(outerPos, r, u, d));
    sb.addInstance(frameG, mBezel, mat4Basis(framePos, r, u, d));
  };
  for (const sbDef of SOFTBOX_LIGHTS) {
    if (sbDef.tag === 'left') {
      placeSoftbox(sbDef.position, sbDef.direction, sbDef.area_right, sbDef.area_up, gFrameSide, gOuterSide, gMidSide, gCoreSide, mAmberOuter, mAmberMid, mAmberCore);
    } else if (sbDef.tag === 'center') {
      placeSoftbox(sbDef.position, sbDef.direction, sbDef.area_right, sbDef.area_up, gFrameMid, gOuterMid, gMidMid, gCoreMid, mDayOuter, mDayMid, mDayCore);
    } else if (sbDef.tag === 'right') {
      placeSoftbox(sbDef.position, sbDef.direction, sbDef.area_right, sbDef.area_up, gFrameSide, gOuterSide, gMidSide, gCoreSide, mSapphOuter, mSapphMid, mSapphCore);
    }
  }

  const matrices = sb.uploadTo(v);
  return {
    matrices,
    animate(t) {
      const rootM = mat4TRS(0, 0.06, 0, 0, 0.24 + t * 0.34, 0);
      for (const item of heroItems) {
        matrices.set(mat4Mul(rootM, item.local), item.idx * 16);
      }
      v.setTransforms(matrices);
    },
  };
}

function buildKslForge(v) {
  const sb = new SceneBuilder();

  // Bespoke Hero: High-resolution 16-Flute Ceramic Kintsugi Lantern-Vessel (smooth silhouette, ~8k tris)
  const spindleProfile = [];
  const rows = 36;
  for (let i = 0; i <= rows; i++) {
    const u = i / rows;
    const theta = u * Math.PI;
    const y = -1.04 * Math.cos(theta);
    const s = Math.sin(theta);
    const r = Math.max(0.001, 0.88 * Math.pow(s, 0.78) * (1.0 + 0.06 * Math.cos(theta * 4)));
    const amp = Math.pow(s, 0.8);
    spindleProfile.push([r, y, amp]);
  }
  const gCore = sb.addGeometry(makeFlutedLathe(spindleProfile, 112, 0.055, 16, 2.5, 1.8));
  const gPoleCap = sb.addGeometry(makeBeveledDisk(0.22, 0.12, 0.03, 40));
  const gPoleFinial = sb.addGeometry(makeSphere(0.10, 28, 18));

  // 2 Clean Continuous Beveled Octagonal Architectural Gimbal Frames + Flush Inlaid Gold Rails (ZERO protruding lugs!)
  const gOctOuter1 = sb.addGeometry(makePolygonFrame(8, 1.50, 0.16, 0.13, Math.PI / 8));
  const gOctGold1 = sb.addGeometry(makePolygonFrame(8, 1.40, 0.036, 0.148, Math.PI / 8));
  const gOctGold1Out = sb.addGeometry(makePolygonFrame(8, 1.59, 0.024, 0.11, Math.PI / 8));
  const gOctOuter2 = sb.addGeometry(makePolygonFrame(8, 1.84, 0.14, 0.11, 0));
  const gOctGold2 = sb.addGeometry(makePolygonFrame(8, 1.75, 0.032, 0.128, 0));
  const gOctGold2Out = sb.addGeometry(makePolygonFrame(8, 1.92, 0.022, 0.095, 0));

  const mKsl = sb.addMaterial({
    name: 'KSL Kintsugi Forge',
    base_color: [0.02, 0.03, 0.06, 1],
    metallic: 0.76,
    roughness: 0.22,
    custom_shader: 0,
    custom_params: [1, 0, 0, 0, 0, 0, 0, 0],
  });
  const mFrameSlate = sb.addMaterial({
    name: 'Brushed Obsidian Frame',
    base_color: [0.12, 0.14, 0.20, 1],
    metallic: 0.86,
    roughness: 0.24,
    clearcoat: 0.68,
    clearcoat_roughness: 0.07,
  });
  const mGold = sb.addMaterial({
    name: 'Inlaid Kintsugi Gold',
    base_color: [0.94, 0.68, 0.24, 1],
    metallic: 0.95,
    roughness: 0.18,
  });

  const coreBase = mat4TRS(0, 0, 0, 0.22, 0.28, 0.12);
  const coreIdx = sb.addInstance(gCore, mKsl, coreBase);
  const capTopLocal = mat4TRS(0, 1.08, 0);
  const capBotLocal = mat4TRS(0, -1.08, 0);
  const finTopLocal = mat4TRS(0, 1.18, 0);
  const finBotLocal = mat4TRS(0, -1.18, 0);
  const capTopIdx = sb.addInstance(gPoleCap, mGold, mat4Mul(coreBase, capTopLocal));
  const capBotIdx = sb.addInstance(gPoleCap, mGold, mat4Mul(coreBase, capBotLocal));
  const finTopIdx = sb.addInstance(gPoleFinial, mGold, mat4Mul(coreBase, finTopLocal));
  const finBotIdx = sb.addInstance(gPoleFinial, mGold, mat4Mul(coreBase, finBotLocal));

  // Two precision beveled octagonal gimbal frames (clean continuous architectural joinery)
  const gimbals = [
    {
      outer: gOctOuter1, inner: gOctGold1, rim: gOctGold1Out,
      baseRot: [0.46, 0.26, 0.20], speed: [0.22, 0.32, -0.14],
    },
    {
      outer: gOctOuter2, inner: gOctGold2, rim: gOctGold2Out,
      baseRot: [-0.62, -0.40, 0.54], speed: [-0.16, 0.24, 0.18],
    },
  ];
  const groups = [];
  for (const gd of gimbals) {
    const frameM = mat4TRS(0, 0, 0, gd.baseRot[0], gd.baseRot[1], gd.baseRot[2]);
    const items = [
      { index: sb.addInstance(gd.outer, mFrameSlate, frameM), local: mat4TRS(0, 0, 0) },
      { index: sb.addInstance(gd.inner, mGold, frameM), local: mat4TRS(0, 0, 0) },
      { index: sb.addInstance(gd.rim, mGold, frameM), local: mat4TRS(0, 0, 0) },
    ];
    groups.push({ gd, items });
  }

  v.setCustomShader(0, buildKslForgeGraph());
  const matrices = sb.uploadTo(v);
  return {
    matrices,
    animate(t) {
      const cM = mat4TRS(0, 0, 0, 0.22 + 0.08 * Math.sin(t * 0.45), 0.28 + t * 0.26, 0.12);
      matrices.set(cM, coreIdx * 16);
      matrices.set(mat4Mul(cM, capTopLocal), capTopIdx * 16);
      matrices.set(mat4Mul(cM, capBotLocal), capBotIdx * 16);
      matrices.set(mat4Mul(cM, finTopLocal), finTopIdx * 16);
      matrices.set(mat4Mul(cM, finBotLocal), finBotIdx * 16);
      for (const g of groups) {
        const b = g.gd.baseRot, s = g.gd.speed;
        const frameM = mat4TRS(0, 0, 0, b[0] + s[0] * t, b[1] + s[1] * t, b[2] + s[2] * t);
        for (const item of g.items) {
          matrices.set(mat4Mul(frameM, item.local), item.index * 16);
        }
      }
      v.setTransforms(matrices);
    },
  };
}

function buildVelvetMonolith(v) {
  // Hardware depth-tested museum-grade Kōmyō Crest embedded cleanly inside 50,000 tactile 3DGS velvet fibers
  const sb = new SceneBuilder();
  const yOff = 0.12;

  // Invisible bounding anchor vertices match superellipsoid cushion extents for clean centered framing
  const gBounds = {
    vertices: [
      -1.22, -1.12 + yOff, -0.58, 0, 1, 0, 0, 0, 0, 0, 0, 0,
      1.22, -1.12 + yOff, 0.58, 0, 1, 0, 0, 0, 0, 0, 0, 0,
      0.0, 1.24 + yOff, 0.0, 0, 1, 0, 0, 0, 0, 0, 0, 0,
    ],
    indices: [0, 1, 2],
  };
  const gBoundsId = sb.addGeometry(gBounds);
  const gOuterDiamond = sb.addGeometry(makePolygonFrame(4, 0.44, 0.058, 0.075, 0));
  const gInnerOct = sb.addGeometry(makePolygonFrame(8, 0.30, 0.044, 0.088, Math.PI / 8));
  const gCenterBacking = sb.addGeometry(makeBeveledDisk(0.20, 0.06, 0.016, 48));
  const gCenterCollar = sb.addGeometry(makeRingBand(0.155, 0.185, 0.042, 48));
  const gCenterSun = sb.addGeometry(makeSphere(0.11, 36, 24));

  const mHidden = sb.addMaterial({
    name: 'Bounds Anchor',
    base_color: [0, 0, 0, 0],
    alpha_cutoff: 0.5,
    unlit: true,
  });
  const mIvory = sb.addMaterial({
    name: 'Gallery Ivory Crest',
    base_color: [0.96, 0.92, 0.84, 1],
    metallic: 0.06,
    roughness: 0.20,
    clearcoat: 0.82,
    clearcoat_roughness: 0.06,
  });
  const mGold = sb.addMaterial({
    name: 'Brushed 24k Crest Gold',
    base_color: [0.96, 0.70, 0.24, 1],
    metallic: 0.96,
    roughness: 0.16,
    anisotropy: 0.45,
  });
  const mObsidianInlay = sb.addMaterial({
    name: 'Urushi Crest Medallion',
    base_color: [0.025, 0.028, 0.038, 1],
    metallic: 0.48,
    roughness: 0.14,
    clearcoat: 1.0,
    clearcoat_roughness: 0.04,
  });

  sb.addInstance(gBoundsId, mHidden, mat4TRS(0, 0, 0));
  const crestZ = 0.474;
  const d1Idx = sb.addInstance(gOuterDiamond, mGold, mat4TRS(0, yOff, crestZ));
  const d2Idx = sb.addInstance(gInnerOct, mIvory, mat4TRS(0, yOff, crestZ + 0.016));
  sb.addInstance(gCenterBacking, mObsidianInlay, mat4TRS(0, yOff, crestZ + 0.012, Math.PI * 0.5, 0, 0));
  sb.addInstance(gCenterCollar, mGold, mat4TRS(0, yOff, crestZ + 0.036, Math.PI * 0.5, 0, 0));
  const pinIdx = sb.addInstance(gCenterSun, mGold, mat4TRS(0, yOff, crestZ + 0.038));

  const matrices = sb.uploadTo(v);
  const cloud = generateVelvetMonolithSplats(50000);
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
      matrices.set(mat4TRS(0, yOff, crestZ, 0, 0, 0.06 * Math.sin(t * 0.6)), d1Idx * 16);
      matrices.set(mat4TRS(0, yOff, crestZ + 0.016, 0, 0, -0.06 * Math.sin(t * 0.6)), d2Idx * 16);
      matrices.set(mat4TRS(0, yOff, crestZ + 0.038, 0, t * 0.45, 0), pinIdx * 16);
      v.setTransforms(matrices);
    },
  };
}

function buildSectionCut(v) {
  const sb = new SceneBuilder();
  const yCenter = 0.26;
  const center = [0, yCenter, 0];
  const cutD0 = 0.24;
  const dotCN = dot3(center, SECTION_NORMAL);
  const h0 = -cutD0 - dotCN;
  const cutFaceNormal = [-SECTION_NORMAL[0], -SECTION_NORMAL[1], -SECTION_NORMAL[2]];
  const cutBasis = basisFromUp(cutFaceNormal);

  const shells = [
    { rIn: 1.46, rOut: 1.64 },
    { rIn: 1.12, rOut: 1.28 },
    { rIn: 0.76, rOut: 0.90 },
  ];
  const capRadius = (R, h) => Math.sqrt(Math.max(0.0004, R * R - h * h));

  const gOuterShell = sb.addGeometry(makeHollowShell(shells[0].rIn, shells[0].rOut, 64, 42));
  const gBrassShell = sb.addGeometry(makeHollowShell(shells[1].rIn, shells[1].rOut, 60, 38));
  const gVermShell = sb.addGeometry(makeHollowShell(shells[2].rIn, shells[2].rOut, 56, 36));

  // Analytical solid machined cross-section cap annuli + crisp gold inner lip ring (zero hollow walls!)
  const capGeoms = shells.map(s => {
    const r0 = capRadius(s.rIn, h0);
    const r1 = capRadius(s.rOut, h0);
    return {
      geom: sb.addGeometry(makeRingBand(r0, r1, 0.014, 88)),
      rMid0: (r0 + r1) * 0.5,
      rMidSphere: (s.rIn + s.rOut) * 0.5,
      rOut: s.rOut,
    };
  });
  const r0Outer = capRadius(shells[0].rIn, h0);
  const gOuterGoldLip = sb.addGeometry(makeRingBand(r0Outer, r0Outer + 0.026, 0.018, 88));

  // Precision Horological Chronometer Movement Core (ZERO TorusKnot!)
  const gEscapementGear = sb.addGeometry(makeGear(16, 0.42, 0.54, 0.28, 0.085));
  const gGearSpoke = sb.addGeometry(makeBox(0.56, 0.055, 0.06));
  const gBalanceRim = sb.addGeometry(makeRingBand(0.30, 0.36, 0.048, 64));
  const gBalanceSpoke = sb.addGeometry(makeBox(0.60, 0.032, 0.036));
  const gJewelCollet = sb.addGeometry(makeBeveledDisk(0.21, 0.10, 0.02, 44));
  const gRubyCore = sb.addGeometry(makeFacetedGem(0.18, 0.18, 8));

  // Solid lower architectural cradle pedestal (clean silhouette, zero stray horizon nubs)
  const gBase = sb.addGeometry(makeBeveledDisk(1.22, 0.18, 0.035, 68));
  const gBaseRing = sb.addGeometry(makeRingBand(1.06, 1.12, 0.020, 68));
  const gCradleRing = sb.addGeometry(makeRingBand(0.86, 0.96, 0.12, 68));

  const mObsidian = sb.addMaterial({
    name: 'Armored Obsidian Casing',
    base_color: [0.024, 0.028, 0.040, 1],
    metallic: 0.56,
    roughness: 0.20,
    clearcoat: 0.72,
    clearcoat_roughness: 0.07,
    double_sided: true,
  });
  const mCutObsidian = sb.addMaterial({
    name: 'Machined Gunmetal Section',
    base_color: [0.085, 0.10, 0.145, 1],
    metallic: 0.80,
    roughness: 0.22,
    double_sided: true,
  });
  const mBrass = sb.addMaterial({
    name: 'Machined Brushed Brass',
    base_color: [0.80, 0.56, 0.20, 1],
    metallic: 0.92,
    roughness: 0.26,
    double_sided: true,
  });
  const mCutBrass = sb.addMaterial({
    name: 'CNC Cut Brass Face',
    base_color: [0.94, 0.72, 0.30, 1],
    metallic: 0.95,
    roughness: 0.18,
    double_sided: true,
  });
  const mVermilion = sb.addMaterial({
    name: 'Vermilion Resonance Chamber',
    base_color: [0.82, 0.06, 0.025, 1],
    metallic: 0.16,
    roughness: 0.16,
    clearcoat: 1.0,
    clearcoat_roughness: 0.05,
    double_sided: true,
  });
  const mCutVermilion = sb.addMaterial({
    name: 'Cut Urushi Lacquer Face',
    base_color: [0.92, 0.15, 0.06, 1],
    metallic: 0.10,
    roughness: 0.24,
    double_sided: true,
  });
  const mGoldMovement = sb.addMaterial({
    name: 'Chronometer 24k Gold',
    base_color: [0.96, 0.72, 0.24, 1],
    metallic: 0.96,
    roughness: 0.16,
    anisotropy: 0.45,
  });
  const mRubyJewel = sb.addMaterial({
    name: 'Ruby Jewel Bearing',
    base_color: [0.76, 0.03, 0.03, 1],
    metallic: 0.08,
    roughness: 0.06,
    clearcoat: 1.0,
    clearcoat_roughness: 0.04,
    emissive: [0.68, 0.07, 0.02],
  });

  // 3 concentric thick shells centered at [0, yCenter, 0]
  sb.addInstance(gOuterShell, mObsidian, mat4TRS(0, yCenter, 0));
  sb.addInstance(gBrassShell, mBrass, mat4TRS(0, yCenter, 0));
  sb.addInstance(gVermShell, mVermilion, mat4TRS(0, yCenter, 0));

  // Place analytical solid cross-section caps slightly on kept side (+0.006 * SECTION_NORMAL)
  const capMats = [mCutObsidian, mCutBrass, mCutVermilion];
  const capPos0 = [
    center[0] + (h0 + 0.006) * SECTION_NORMAL[0],
    center[1] + (h0 + 0.006) * SECTION_NORMAL[1],
    center[2] + (h0 + 0.006) * SECTION_NORMAL[2],
  ];
  const capEntries = capGeoms.map((cg, idx) => {
    const inst = sb.addInstance(cg.geom, capMats[idx], mat4Basis(capPos0, cutBasis.right, cutBasis.up, cutBasis.forward));
    return { ...cg, inst };
  });
  const outerLipInst = sb.addInstance(gOuterGoldLip, mGoldMovement, mat4Basis(capPos0, cutBasis.right, cutBasis.up, cutBasis.forward));
  capEntries.push({ ...capGeoms[0], inst: outerLipInst });

  // Precision watchmaking movement aligned to face out of the cutaway (-SECTION_NORMAL)
  const movFrame = mat4Basis(center, cutBasis.right, cutBasis.up, cutBasis.forward);
  const gearItems = [];
  const balItems = [];
  const addGearPart = (geom, mat, localM) => {
    gearItems.push({ idx: sb.addInstance(geom, mat, mat4Mul(movFrame, localM)), local: localM });
  };
  const addBalPart = (geom, mat, localM) => {
    balItems.push({ idx: sb.addInstance(geom, mat, mat4Mul(movFrame, localM)), local: localM });
  };

  addGearPart(gEscapementGear, mBrass, mat4TRS(0, -0.08, 0));
  addGearPart(gGearSpoke, mBrass, mat4TRS(0, -0.08, 0));
  addGearPart(gGearSpoke, mBrass, mat4TRS(0, -0.08, 0, 0, Math.PI * 0.5, 0));

  addBalPart(gBalanceRim, mGoldMovement, mat4TRS(0, 0.06, 0));
  addBalPart(gBalanceSpoke, mGoldMovement, mat4TRS(0, 0.06, 0));
  addBalPart(gBalanceSpoke, mGoldMovement, mat4TRS(0, 0.06, 0, 0, Math.PI * 0.5, 0));

  sb.addInstance(gJewelCollet, mGoldMovement, mat4Mul(movFrame, mat4TRS(0, 0.06, 0)));
  const rubyIdx = sb.addInstance(gRubyCore, mRubyJewel, mat4Mul(movFrame, mat4TRS(0, 0.16, 0)));

  // Sculpted obsidian cradle pedestal cleanly below the sphere
  sb.addInstance(gBase, mObsidian, mat4TRS(0, -1.58 + yCenter, 0));
  sb.addInstance(gBaseRing, mGoldMovement, mat4TRS(0, -1.486 + yCenter, 0));
  sb.addInstance(gCradleRing, mBrass, mat4TRS(0, -1.44 + yCenter, 0));

  const matrices = sb.uploadTo(v);

  const syncCapsForHeight = d => {
    const h = -d - dotCN;
    const p = [
      center[0] + (h + 0.006) * SECTION_NORMAL[0],
      center[1] + (h + 0.006) * SECTION_NORMAL[1],
      center[2] + (h + 0.006) * SECTION_NORMAL[2],
    ];
    for (const c of capEntries) {
      if (Math.abs(h) >= c.rOut * 0.96) {
        matrices.set(mat4TRS(0, -50, 0, 0, 0, 0, 0.0001, 0.0001, 0.0001), c.inst * 16);
      } else {
        const s = Math.sqrt(Math.max(0.04, c.rMidSphere * c.rMidSphere - h * h)) / c.rMid0;
        matrices.set(mat4Basis(p, cutBasis.right, cutBasis.up, cutBasis.forward, s, 1, s), c.inst * 16);
      }
    }
  };

  return {
    matrices,
    updateCut(d) {
      syncCapsForHeight(d);
      v.setTransforms(matrices);
    },
    animate(t) {
      const gSpin = mat4Mul(movFrame, mat4TRS(0, 0, 0, 0, t * 0.55, 0));
      for (const item of gearItems) matrices.set(mat4Mul(gSpin, item.local), item.idx * 16);
      const bSpin = mat4Mul(movFrame, mat4TRS(0, 0, 0, 0, -t * 0.95, 0));
      for (const item of balItems) matrices.set(mat4Mul(bSpin, item.local), item.idx * 16);
      matrices.set(mat4Mul(movFrame, mat4TRS(0, 0.16, 0, 0, t * 0.35, 0)), rubyIdx * 16);
      v.setTransforms(matrices);
    },
  };
}

// ---------------------------------------------------------------------------
// Lighting & Environment Presets (Studio, Sunset, Moon, Ink)
// ---------------------------------------------------------------------------

function makeAreaLight(tag, pos, target, width, height, color, intensity, range = 24.0) {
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

// Refined photography studio color temperatures: Warm Tungsten Amber, Daylight Champagne-Ivory, Sapphire Cobalt
const SOFTBOX_LIGHTS = [
  makeAreaLight('left', [-2.35, 0.64, -2.10], [0.0, 0.06, 0.45], 1.56, 2.82, [1.0, 0.34, 0.09], 30.0),
  makeAreaLight('center', [0.0, 0.74, -2.50], [0.0, 0.06, 0.65], 1.66, 2.94, [0.96, 0.93, 0.87], 19.0),
  makeAreaLight('right', [2.35, 0.64, -2.10], [0.0, 0.06, 0.45], 1.56, 2.82, [0.18, 0.50, 1.0], 32.0),
  makeAreaLight('top', [0.0, 3.25, 0.85], [0.0, 0.0, -0.15], 3.35, 1.18, [1.0, 0.94, 0.86], 10.0),
];

// Unified museum radial obsidian backdrop matching World 1 Armillary under FinishPro ACES/AgX
const GALLERY_SKY_RGB = [0.015, 0.016, 0.023];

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
        ssr_intensity: worldId === 'crystal' ? 0.55 : 0.0,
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
        ssr_intensity: worldId === 'crystal' ? 0.55 : 0.0,
        ssr_max_steps: 32,
        fxaa: true,
        hdr_env_texture: null,
        clip_planes: cutEnabled ? [[...SECTION_NORMAL, cutHeight]] : [],
      },
    };
  }

  // Preset 0 (Studio): unified museum radial obsidian backdrop matching World 1 Armillary across all 6 worlds
  if (worldId === 'crystal') {
    return {
      useStudioHdr: false,
      env: {
        lights: [
          { kind: 'directional', direction: [-0.46, -0.78, -0.42], color: [1.0, 0.97, 0.92], intensity: 2.35 },
          { kind: 'directional', direction: [0.62, -0.28, 0.73], color: [0.62, 0.82, 1.0], intensity: 1.45 },
          { kind: 'point', position: [-0.9, 0.35, -0.9], color: [1.0, 0.36, 0.16], intensity: 4.2, range: 6.0 },
          { kind: 'point', position: [0.9, 0.35, -0.9], color: [0.22, 0.62, 1.0], intensity: 4.5, range: 6.0 },
        ],
        ambient_sky: [0.08, 0.10, 0.16],
        ambient_ground: [0.02, 0.02, 0.03],
        ambient_intensity: 0.08,
        ibl_intensity: 0.42,
        ibl_preset: 0,
        sky_mode: 'solid',
        sky_color: GALLERY_SKY_RGB,
        bloom_intensity: 0.24,
        bloom_threshold: 1.06,
        bloom_radius: 0.78,
        bloom_mip_levels: 5,
        tonemap: 'agx',
        exposure: 1.04,
        vignette: 0.42,
        contrast: 1.06,
        saturation: 1.08,
        ssr_intensity: 0.58,
        ssr_max_steps: 32,
        fxaa: true,
        hdr_env_texture: null,
        clip_planes: cutEnabled ? [[...SECTION_NORMAL, cutHeight]] : [],
      },
    };
  }

  if (worldId === 'softbox') {
    return {
      useStudioHdr: false,
      env: {
        lights: stripLightTags(SOFTBOX_LIGHTS),
        ambient_sky: [0.07, 0.08, 0.12],
        ambient_ground: [0.02, 0.02, 0.03],
        ambient_intensity: 0.14,
        ibl_intensity: 0.28,
        ibl_preset: 0,
        fog_mode: 'linear',
        fog_color: GALLERY_SKY_RGB,
        fog_near: 12.8,
        fog_far: 17.5,
        sky_mode: 'solid',
        sky_color: GALLERY_SKY_RGB,
        bloom_intensity: 0.24,
        bloom_threshold: 1.55,
        bloom_radius: 0.72,
        bloom_mip_levels: 5,
        tonemap: 'aces',
        exposure: 1.04,
        vignette: 0.42,
        contrast: 1.05,
        saturation: 1.06,
        ssr_intensity: 0.0,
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
          { kind: 'point', position: [0, 0, 0], color: [1.0, 0.56, 0.18], intensity: 6.2, range: 6.0 },
          { kind: 'directional', direction: [-0.48, -0.68, -0.56], color: [0.76, 0.86, 1.0], intensity: 2.35 },
          { kind: 'directional', direction: [0.68, 0.30, 0.66], color: [1.0, 0.76, 0.44], intensity: 1.45 },
        ],
        ambient_sky: [0.16, 0.20, 0.30],
        ambient_ground: [0.06, 0.07, 0.11],
        ambient_intensity: 0.28,
        ibl_intensity: 0.55,
        ibl_preset: 0,
        sky_mode: 'solid',
        sky_color: GALLERY_SKY_RGB,
        bloom_intensity: 0.34,
        bloom_threshold: 1.02,
        bloom_radius: 0.88,
        bloom_mip_levels: 5,
        tonemap: 'aces',
        exposure: 1.02,
        vignette: 0.42,
        contrast: 1.05,
        saturation: 1.08,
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
          { kind: 'directional', direction: [0.55, -0.68, -0.58], color: [1.0, 0.94, 0.85], intensity: 2.8 },
          { kind: 'directional', direction: [-0.62, -0.25, 0.74], color: [0.58, 0.74, 1.0], intensity: 1.35 },
        ],
        ambient_sky: [0.14, 0.16, 0.24],
        ambient_ground: [0.08, 0.05, 0.04],
        ambient_intensity: 0.28,
        ibl_intensity: 0.65,
        ibl_preset: 0,
        sky_mode: 'solid',
        sky_color: GALLERY_SKY_RGB,
        bloom_intensity: 0.10,
        bloom_threshold: 1.18,
        bloom_radius: 0.78,
        bloom_mip_levels: 5,
        tonemap: 'agx',
        exposure: 1.04,
        vignette: 0.42,
        contrast: 1.06,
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
      useStudioHdr: false,
      env: {
        lights: [
          { kind: 'directional', direction: [-0.52, -0.74, -0.42], color: [1.0, 0.95, 0.86], intensity: 2.85 },
          { kind: 'directional', direction: [0.58, -0.25, 0.77], color: [0.64, 0.80, 1.0], intensity: 1.55 },
          { kind: 'point', position: [0.22, 0.56, 0.18], color: [1.0, 0.80, 0.45], intensity: 3.2, range: 4.5 },
        ],
        ambient_sky: [0.16, 0.19, 0.28],
        ambient_ground: [0.07, 0.05, 0.04],
        ambient_intensity: 0.30,
        ibl_intensity: 0.78,
        ibl_preset: 0,
        sky_mode: 'solid',
        sky_color: GALLERY_SKY_RGB,
        bloom_intensity: 0.16,
        bloom_threshold: 1.12,
        bloom_radius: 0.82,
        bloom_mip_levels: 5,
        tonemap: 'aces',
        exposure: 1.02,
        vignette: 0.42,
        contrast: 1.05,
        saturation: 1.05,
        ssr_intensity: 0.0,
        fxaa: true,
        hdr_env_texture: null,
        clip_planes: cutEnabled ? [[...SECTION_NORMAL, cutHeight]] : [],
      },
    };
  }

  // World 1 (Armillary): iconic high-contrast studio lighting + radial obsidian backdrop + urushi clearcoat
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

function dismissOrbitHint() {
  if (hintDismissed) return;
  hintDismissed = true;
  $('#orbit-hint')?.classList.add('faded');
}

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
  if (activeAnimator?.updateCut) activeAnimator.updateCut(enabled ? d : -10);
}

function applyArmillaryPhysicalCraft() {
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
      env.ssr_intensity = studioOverrides.ssr ? 0.58 : 0.0;
      env.ssr_max_steps = 32;
    }
  }

  const needsCleanReload = reloadIfClearingHdr
    && ((!spec.useStudioHdr && hdrTexId !== null) || (currentWorld === 'armillary' && light === 3));
  if (needsCleanReload) {
    reloadCurrentGeometryOnly();
  }

  if (currentWorld === 'armillary') {
    if (light === 3) {
      if (!needsCleanReload) reloadCurrentGeometryOnly();
    } else {
      applyArmillaryPhysicalCraft();
    }
  }

  if (spec.useStudioHdr) {
    viewer.setEnvironment(JSON.stringify(env));
    hdrIntensity = spec.hdrIntensity ?? 1.0;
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
      env.ssr_intensity = studioOverrides.ssr ? 0.58 : 0.0;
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
    activeAnimator = buildVelvetMonolith(viewer);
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
        yaw = (yaw - dt * 0.14) % TAU;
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
  const aspect = canvas.clientWidth / Math.max(1, canvas.clientHeight);
  const portraitScale = aspect < 0.72 ? (currentWorld === 'armillary' ? 0.78 : 0.86) : 1.0;
  yaw = cam.yaw;
  pitch = cam.pitch;
  distance = cam.distance * portraitScale;
  seconds = last = 0;
  if (currentWorld === 'section') {
    cutEnabled = true;
    cutHeight = 0.24;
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
  const idxBadge = $('#world-idx');
  if (idxBadge) {
    idxBadge.hidden = isLocal;
    if (!isLocal) idxBadge.textContent = meta.index + '/' + WORLD_ORDER.length;
  }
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

function selectWorld(worldId, { keepLight = false, userAction = false } = {}) {
  if (userAction) dismissOrbitHint();
  const target = WORLDS[worldId] ? worldId : 'armillary';
  currentWorld = target;
  localName = null;
  localKind = null;
  activeSplatCount = 0;
  activeAnimator = null;
  studioOverrides = { exposure: null, bloom: null, ssr: null };
  cutEnabled = target === 'section';
  cutHeight = 0.24;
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
    activeAnimator = buildVelvetMonolith(viewer);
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
  selectWorld('armillary', { userAction: true });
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
  if (open) {
    showWorlds(false);
    dismissOrbitHint();
  }
}

function showWorlds(open) {
  $('#worlds-panel').hidden = !open;
  $('#worlds').setAttribute('aria-expanded', String(open));
  if (open) {
    showPresets(false);
    dismissOrbitHint();
  }
}

$('#lighting').onclick = () => showPresets($('#presets').hidden);
$('#worlds').onclick = () => showWorlds($('#worlds-panel').hidden);

presets.forEach((button, index) => {
  button.onclick = () => setLightPreset(index, { focusButton: true });
});

worldButtons.forEach(button => {
  button.onclick = () => {
    showWorlds(false);
    selectWorld(button.dataset.world, { userAction: true });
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
  if (tap && Math.hypot(e.clientX - tap.clientX, e.clientY - tap.clientY) > 5) {
    tap = null;
    dismissOrbitHint();
  }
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
  dismissOrbitHint();
  const units = e.deltaMode === 1 ? 16 : e.deltaMode === 2 ? canvas.clientHeight : 1;
  zoom(Math.exp(e.deltaY * units * (e.ctrlKey ? 0.008 : 0.0015)));
};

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
WORLD_ORDER.forEach((id, i) => {
  shortcuts[String(i + 1)] = () => selectWorld(id, { userAction: true });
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
