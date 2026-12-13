/**
 * Komyo CameraControls: zero-dependency damped orbit, pan, zoom, WASD/QE fly,
 * double-click focus-on-pick, touch gestures, smooth focus tweens, and
 * centripetal Catmull-Rom cinematic camera rails.
 *
 * Right-handed +Y up, WebGPU [0, 1] clip-space depth, column-major matrices.
 * Zero external dependencies. No Three.js runtime imports.
 */

const DEG2RAD = Math.PI / 180;
const EPS = 1e-6;
const TWO_PI = Math.PI * 2;

function clamp(v, lo, hi) {
  return v < lo ? lo : v > hi ? hi : v;
}

function isFiniteNum(v) {
  return typeof v === 'number' && Number.isFinite(v);
}

function wrapAngleDelta(delta) {
  let d = (delta + Math.PI) % TWO_PI;
  if (d < 0) d += TWO_PI;
  return d - Math.PI;
}

function easeValue(t, mode) {
  const x = clamp(t, 0, 1);
  if (mode === 'smoothstep') return x * x * (3 - 2 * x);
  if (mode === 'smootherstep') return x * x * x * (x * (x * 6 - 15) + 10);
  if (mode === 'cubic') return x < 0.5 ? 4 * x * x * x : 1 - Math.pow(-2 * x + 2, 3) * 0.5;
  return x;
}

function v3Dist(a, b) {
  return Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]);
}

function v3LerpInto(out, a, b, t) {
  out[0] = a[0] + (b[0] - a[0]) * t;
  out[1] = a[1] + (b[1] - a[1]) * t;
  out[2] = a[2] + (b[2] - a[2]) * t;
  return out;
}

/**
 * Evaluate a centripetal Catmull-Rom spline segment (Barry-Goldman algorithm)
 * at normalized local parameter u in [0, 1] between p1 and p2.
 * alpha = 0.5 (centripetal) prevents cusps and self-intersections.
 */
export function evalCatmullRomSegment(p0, p1, p2, p3, u, alpha = 0.5, out = [0, 0, 0]) {
  const d01 = Math.max(1e-5, Math.pow(v3Dist(p0, p1), alpha));
  const d12 = Math.max(1e-5, Math.pow(v3Dist(p1, p2), alpha));
  const d23 = Math.max(1e-5, Math.pow(v3Dist(p2, p3), alpha));

  const t0 = 0;
  const t1 = t0 + d01;
  const t2 = t1 + d12;
  const t3 = t2 + d23;
  const t = t1 + clamp(u, 0, 1) * (t2 - t1);

  const f01 = (t - t0) / (t1 - t0);
  const f12 = (t - t1) / (t2 - t1);
  const f23 = (t - t2) / (t3 - t2);

  const a1x = p0[0] + (p1[0] - p0[0]) * f01;
  const a1y = p0[1] + (p1[1] - p0[1]) * f01;
  const a1z = p0[2] + (p1[2] - p0[2]) * f01;

  const a2x = p1[0] + (p2[0] - p1[0]) * f12;
  const a2y = p1[1] + (p2[1] - p1[1]) * f12;
  const a2z = p1[2] + (p2[2] - p1[2]) * f12;

  const a3x = p2[0] + (p3[0] - p2[0]) * f23;
  const a3y = p2[1] + (p3[1] - p2[1]) * f23;
  const a3z = p2[2] + (p3[2] - p2[2]) * f23;

  const g02 = (t - t0) / (t2 - t0);
  const g13 = (t - t1) / (t3 - t1);

  const b1x = a1x + (a2x - a1x) * g02;
  const b1y = a1y + (a2y - a1y) * g02;
  const b1z = a1z + (a2z - a1z) * g02;

  const b2x = a2x + (a3x - a2x) * g13;
  const b2y = a2y + (a3y - a2y) * g13;
  const b2z = a2z + (a3z - a2z) * g13;

  out[0] = b1x + (b2x - b1x) * f12;
  out[1] = b1y + (b2y - b1y) * f12;
  out[2] = b1z + (b2z - b1z) * f12;
  return out;
}

/**
 * Evaluate a multi-point centripetal Catmull-Rom curve at global parameter t in [0, 1].
 */
export function evalCatmullRom(points, t, { closed = false, alpha = 0.5, out = [0, 0, 0] } = {}) {
  const n = points.length;
  if (n === 0) {
    out[0] = 0; out[1] = 0; out[2] = 0;
    return out;
  }
  if (n === 1) {
    out[0] = points[0][0]; out[1] = points[0][1]; out[2] = points[0][2];
    return out;
  }
  if (n === 2) {
    const u = closed ? (t % 1 + 1) % 1 : clamp(t, 0, 1);
    return v3LerpInto(out, points[0], points[1], closed ? (u < 0.5 ? u * 2 : (1 - u) * 2) : u);
  }

  const segCount = closed ? n : n - 1;
  const wrappedT = closed ? ((t % 1) + 1) % 1 : clamp(t, 0, 1);
  const scaled = wrappedT * segCount;
  const seg = Math.min(segCount - 1, Math.floor(scaled));
  const localU = scaled - seg;

  let p0, p1, p2, p3;
  if (closed) {
    p0 = points[(seg - 1 + n) % n];
    p1 = points[seg % n];
    p2 = points[(seg + 1) % n];
    p3 = points[(seg + 2) % n];
  } else {
    p1 = points[seg];
    p2 = points[seg + 1];
    p0 = seg > 0
      ? points[seg - 1]
      : [2 * p1[0] - p2[0], 2 * p1[1] - p2[1], 2 * p1[2] - p2[2]];
    p3 = seg + 2 < n
      ? points[seg + 2]
      : [2 * p2[0] - p1[0], 2 * p2[1] - p1[1], 2 * p2[2] - p1[2]];
  }
  return evalCatmullRomSegment(p0, p1, p2, p3, localU, alpha, out);
}

/**
 * Write a right-handed look-at + WebGPU [0, 1] perspective view-projection matrix (16 floats)
 * followed by eye [x, y, z] (3 floats) into `out19` with zero allocations.
 */
export function writeCameraView19(eye, target, fovDeg, aspect, near, far, out19 = new Float32Array(19)) {
  const dx = target[0] - eye[0];
  const dy = target[1] - eye[1];
  const dz = target[2] - eye[2];
  const dist = Math.hypot(dx, dy, dz);
  const invD = dist > EPS ? 1 / dist : 1;
  const fx = dist > EPS ? dx * invD : 0;
  const fy = dist > EPS ? dy * invD : 0;
  const fz = dist > EPS ? dz * invD : -1;

  const upX = 0;
  const upY = Math.abs(fy) > 0.999 ? 0 : 1;
  const upZ = Math.abs(fy) > 0.999 ? -1 : 0;

  let sx = fy * upZ - fz * upY;
  let sy = fz * upX - fx * upZ;
  let sz = fx * upY - fy * upX;
  const sLen = Math.hypot(sx, sy, sz);
  if (sLen > 1e-12) {
    sx /= sLen; sy /= sLen; sz /= sLen;
  } else {
    sx = 1; sy = 0; sz = 0;
  }

  const ux = sy * fz - sz * fy;
  const uy = sz * fx - sx * fz;
  const uz = sx * fy - sy * fx;

  const v12 = -(sx * eye[0] + sy * eye[1] + sz * eye[2]);
  const v13 = -(ux * eye[0] + uy * eye[1] + uz * eye[2]);
  const v14 = fx * eye[0] + fy * eye[1] + fz * eye[2];

  const fovRad = clamp(fovDeg, 1, 175) * DEG2RAD;
  const g = 1 / Math.tan(fovRad * 0.5);
  const p00 = g / Math.max(aspect, 1e-4);
  const p11 = g;
  const safeNear = Math.max(1e-4, near);
  const safeFar = Math.max(safeNear + 1e-2, far);
  const k = safeFar / (safeNear - safeFar);
  const p23 = safeNear * k;

  // Column-major proj * view (specialized for standard perspective projection).
  out19[0] = p00 * sx;
  out19[1] = p11 * ux;
  out19[2] = -k * fx;
  out19[3] = fx;

  out19[4] = p00 * sy;
  out19[5] = p11 * uy;
  out19[6] = -k * fy;
  out19[7] = fy;

  out19[8] = p00 * sz;
  out19[9] = p11 * uz;
  out19[10] = -k * fz;
  out19[11] = fz;

  out19[12] = p00 * v12;
  out19[13] = p11 * v13;
  out19[14] = k * v14 + p23;
  out19[15] = -v14;

  out19[16] = eye[0];
  out19[17] = eye[1];
  out19[18] = eye[2];
  return out19;
}

function isEditableElement(el) {
  if (!el || typeof el !== 'object') return false;
  const tag = String(el.tagName || '').toUpperCase();
  return tag === 'INPUT' || tag === 'TEXTAREA' || tag === 'SELECT' || Boolean(el.isContentEditable);
}

/**
 * Production zero-dependency camera controller for Komyo.
 * Supports frame-rate-independent damped Orbit, Pan, Zoom, WASD/QE Fly,
 * multi-touch gestures, double-click focus-on-pick, smooth focus tweens,
 * and centripetal Catmull-Rom cinematic flythrough paths.
 */
export class CameraControls {
  constructor(canvasOrStage = null, options = {}) {
    const isStage = Boolean(
      canvasOrStage &&
      typeof canvasOrStage === 'object' &&
      canvasOrStage.canvas &&
      typeof canvasOrStage.camera === 'function'
    );
    this._stage = isStage ? canvasOrStage : (options.stage || null);
    this.canvas = isStage ? canvasOrStage.canvas : (canvasOrStage || null);

    // Feature toggles
    this.mode = options.mode === 'fly' ? 'fly' : 'orbit';
    this.enabled = options.enabled !== false;
    this.orbit = options.orbit !== false;
    this.pan = options.pan !== false;
    this.zoom = options.zoom !== false;
    this.fly = options.fly !== false;
    this.arrowKeys = options.arrowKeys !== false;
    this.doubleClickFocus = options.doubleClickFocus !== false;
    this.cancelPathOnInput = options.cancelPathOnInput !== false;
    this.autoNearFar = options.autoNearFar !== false;

    // Tuning parameters
    this.damping = isFiniteNum(options.damping) ? Math.max(0, options.damping) : 10.0;
    this.spring = Boolean(options.spring);
    this.orbitSpeed = isFiniteNum(options.orbitSpeed) ? options.orbitSpeed : 3.5;
    this.lookSpeed = isFiniteNum(options.lookSpeed) ? options.lookSpeed : 2.2;
    this.panSpeed = isFiniteNum(options.panSpeed) ? options.panSpeed : 1.0;
    this.zoomSpeed = isFiniteNum(options.zoomSpeed) ? options.zoomSpeed : 1.0;
    this.flySpeed = isFiniteNum(options.flySpeed) ? options.flySpeed : 3.5;
    this.flyBoost = isFiniteNum(options.flyBoost) ? options.flyBoost : 2.5;
    this.minDistance = isFiniteNum(options.minDistance) ? Math.max(0.01, options.minDistance) : 0.05;
    this.maxDistance = isFiniteNum(options.maxDistance) ? Math.max(this.minDistance + 0.1, options.maxDistance) : 500;
    this.minPitch = isFiniteNum(options.minPitch) ? options.minPitch : -88 * DEG2RAD;
    this.maxPitch = isFiniteNum(options.maxPitch) ? options.maxPitch : 88 * DEG2RAD;
    this.fovDeg = isFiniteNum(options.fovDeg) ? clamp(options.fovDeg, 1, 175) : 38;
    this.near = isFiniteNum(options.near) ? Math.max(1e-4, options.near) : 0.05;
    this.far = isFiniteNum(options.far) ? Math.max(1, options.far) : 200;

    // Optional hooks
    this.onPick = typeof options.onPick === 'function' ? options.onPick : null;
    this.onChange = typeof options.onChange === 'function' ? options.onChange : null;

    // Current smoothed state
    this.target = [0, 0, 0];
    this.eye = [0, 1.5, 4.0];
    this.distance = 4.27;
    this.yaw = 0;
    this.pitch = 0.36;

    // Goal state (damped toward)
    this._goalTarget = [0, 0, 0];
    this._goalEye = [0, 1.5, 4.0];
    this._goalDistance = this.distance;
    this._goalYaw = this.yaw;
    this._goalPitch = this.pitch;
    this._goalFovDeg = this.fovDeg;

    // Critically damped spring velocities (only used when spring=true)
    this._velTarget = [0, 0, 0];
    this._velEye = [0, 0, 0];
    this._velDistance = 0;
    this._velYaw = 0;
    this._velPitch = 0;
    this._velFov = 0;

    // Cached basis vectors (zero-alloc)
    this._right = [1, 0, 0];
    this._up = [0, 1, 0];
    this._forward = [0, 0, -1];
    this._tmpEye = [0, 0, 0];
    this._tmpTarget = [0, 0, 0];
    this._tmpNext = [0, 0, 0];

    // Active tween & spline path state
    this._tween = null;
    this._path = null;
    this._dirty = true;
    this._disposed = false;
    this._settleRafId = 0;
    this._settleLastNow = 0;

    // Input state
    this._pointers = new Map();
    this._dragMode = null;
    this._keys = new Set();
    this._cleanups = [];
    this._prevTouchAction = null;

    // Initialize pose from options or attached Stage
    if (options.eye || options.target || isFiniteNum(options.distance) || isFiniteNum(options.yaw) || isFiniteNum(options.yawDeg)) {
      this.setState(options, true);
    } else if (this._stage && this._stage._camera) {
      this.syncFromStage(this._stage, true);
    } else {
      this._recomputeEyeFromSpherical();
      this._goalEye[0] = this.eye[0];
      this._goalEye[1] = this.eye[1];
      this._goalEye[2] = this.eye[2];
    }
    this.saveHome();

    if (this.canvas && typeof this.canvas.addEventListener === 'function') {
      this._bindEvents();
    }
  }

  get isPlayingPath() {
    return Boolean(this._path && !this._path.paused);
  }

  get pathProgress() {
    if (!this._path || this._path.duration <= 0) return 0;
    return clamp(this._path.elapsed / this._path.duration, 0, 1);
  }

  get isTweening() {
    return this._tween !== null;
  }

  setMode(mode) {
    const next = String(mode || 'orbit').trim().toLowerCase();
    if (next !== 'orbit' && next !== 'fly') {
      throw new Error(`Unknown camera control mode "${mode}". Expected "orbit" or "fly".`);
    }
    if (this.mode === next) return this;
    this.mode = next;
    this._zeroVelocities();
    if (next === 'fly') {
      this._goalEye[0] = this.eye[0];
      this._goalEye[1] = this.eye[1];
      this._goalEye[2] = this.eye[2];
      this._goalYaw = this.yaw;
      this._goalPitch = this.pitch;
    } else {
      this._goalTarget[0] = this.target[0];
      this._goalTarget[1] = this.target[1];
      this._goalTarget[2] = this.target[2];
      this._goalDistance = this.distance;
      this._goalYaw = this.yaw;
      this._goalPitch = this.pitch;
    }
    this._dirty = true;
    return this;
  }

  getMode() {
    return this.mode;
  }

  setKey(code, pressed = true) {
    if (pressed) this._keys.add(code);
    else this._keys.delete(code);
    return this;
  }

  setEnabled(enabled) {
    this.enabled = Boolean(enabled);
    if (!this.enabled) {
      this._pointers.clear();
      this._dragMode = null;
      this._keys.clear();
    }
    return this;
  }

  saveHome() {
    this._home = {
      target: [this._goalTarget[0], this._goalTarget[1], this._goalTarget[2]],
      distance: this._goalDistance,
      yaw: this._goalYaw,
      pitch: this._goalPitch,
      fovDeg: this._goalFovDeg,
    };
    return this;
  }

  reset(duration = 0.35) {
    if (!this._home) return this;
    return this.focus(
      this._home.target,
      this._home.distance,
      this._home.yaw,
      this._home.pitch,
      { duration, fovDeg: this._home.fovDeg },
    );
  }

  /**
   * Copy current camera pose from a Stage instance into this controller.
   */
  syncFromStage(stage = this._stage, immediate = true) {
    if (!stage || !stage._camera) return this;
    const cam = stage._camera;
    this.setState({
      eye: cam.eye,
      target: cam.target,
      fovDeg: cam.fovDeg,
      near: cam.near,
      far: cam.far,
    }, immediate);
    return this;
  }

  /**
   * Set camera pose directly using either { eye, target } or { target, distance, yaw, pitch }.
   */
  setState(spec = {}, immediate = true) {
    if (Array.isArray(spec.target) && spec.target.length === 3) {
      this._goalTarget[0] = spec.target[0];
      this._goalTarget[1] = spec.target[1];
      this._goalTarget[2] = spec.target[2];
    }
    if (Array.isArray(spec.eye) && spec.eye.length === 3) {
      const ox = spec.eye[0] - this._goalTarget[0];
      const oy = spec.eye[1] - this._goalTarget[1];
      const oz = spec.eye[2] - this._goalTarget[2];
      const d = Math.hypot(ox, oy, oz);
      if (d > EPS) {
        this._goalDistance = clamp(d, this.minDistance, this.maxDistance);
        this._goalPitch = clamp(Math.asin(clamp(oy / d, -0.9999, 0.9999)), this.minPitch, this.maxPitch);
        this._goalYaw = Math.atan2(ox, oz);
      }
    }
    if (isFiniteNum(spec.distance)) {
      this._goalDistance = clamp(spec.distance, this.minDistance, this.maxDistance);
    }
    if (isFiniteNum(spec.yaw)) {
      this._goalYaw = spec.yaw;
    } else if (isFiniteNum(spec.yawDeg)) {
      this._goalYaw = spec.yawDeg * DEG2RAD;
    }
    if (isFiniteNum(spec.pitch)) {
      this._goalPitch = clamp(spec.pitch, this.minPitch, this.maxPitch);
    } else if (isFiniteNum(spec.pitchDeg)) {
      this._goalPitch = clamp(spec.pitchDeg * DEG2RAD, this.minPitch, this.maxPitch);
    }
    if (isFiniteNum(spec.fovDeg)) {
      this._goalFovDeg = clamp(spec.fovDeg, 1, 175);
    }
    if (isFiniteNum(spec.near)) this.near = Math.max(1e-4, spec.near);
    if (isFiniteNum(spec.far)) this.far = Math.max(this.near + 1e-2, spec.far);

    this._tween = null;
    if (immediate) {
      this.target[0] = this._goalTarget[0];
      this.target[1] = this._goalTarget[1];
      this.target[2] = this._goalTarget[2];
      this.distance = this._goalDistance;
      this.yaw = this._goalYaw;
      this.pitch = this._goalPitch;
      this.fovDeg = this._goalFovDeg;
      this._zeroVelocities();
      this._recomputeEyeFromSpherical();
      this._goalEye[0] = this.eye[0];
      this._goalEye[1] = this.eye[1];
      this._goalEye[2] = this.eye[2];
    } else {
      const cp = Math.cos(this._goalPitch);
      this._goalEye[0] = this._goalTarget[0] + Math.sin(this._goalYaw) * cp * this._goalDistance;
      this._goalEye[1] = this._goalTarget[1] + Math.sin(this._goalPitch) * this._goalDistance;
      this._goalEye[2] = this._goalTarget[2] + Math.cos(this._goalYaw) * cp * this._goalDistance;
    }
    this._dirty = true;
    return this;
  }

  getState() {
    return {
      mode: this.mode,
      eye: [this.eye[0], this.eye[1], this.eye[2]],
      target: [this.target[0], this.target[1], this.target[2]],
      distance: this.distance,
      yaw: this.yaw,
      pitch: this.pitch,
      yawDeg: this.yaw / DEG2RAD,
      pitchDeg: this.pitch / DEG2RAD,
      fovDeg: this.fovDeg,
      near: this.near,
      far: this.far,
    };
  }

  /**
   * Smoothly tween camera focus toward (target, distance, yaw, pitch).
   * Also accepts an options object as the first argument.
   */
  focus(target, distance, yaw, pitch, opts = {}) {
    let tgt = target;
    let dist = distance;
    let y = yaw;
    let p = pitch;
    let cfg = opts || {};

    if (target && !Array.isArray(target) && typeof target === 'object') {
      cfg = target;
      tgt = cfg.target;
      dist = cfg.distance;
      y = isFiniteNum(cfg.yaw) ? cfg.yaw : (isFiniteNum(cfg.yawDeg) ? cfg.yawDeg * DEG2RAD : undefined);
      p = isFiniteNum(cfg.pitch) ? cfg.pitch : (isFiniteNum(cfg.pitchDeg) ? cfg.pitchDeg * DEG2RAD : undefined);
    } else if (cfg) {
      if (!isFiniteNum(y) && isFiniteNum(cfg.yawDeg)) y = cfg.yawDeg * DEG2RAD;
      if (!isFiniteNum(p) && isFiniteNum(cfg.pitchDeg)) p = cfg.pitchDeg * DEG2RAD;
    }

    const toTarget = Array.isArray(tgt) && tgt.length === 3
      ? [tgt[0], tgt[1], tgt[2]]
      : [this._goalTarget[0], this._goalTarget[1], this._goalTarget[2]];
    const toDist = isFiniteNum(dist) ? clamp(dist, this.minDistance, this.maxDistance) : this._goalDistance;
    const toYaw = isFiniteNum(y) ? (this.yaw + wrapAngleDelta(y - this.yaw)) : this._goalYaw;
    const toPitch = isFiniteNum(p) ? clamp(p, this.minPitch, this.maxPitch) : this._goalPitch;
    const toFov = isFiniteNum(cfg.fovDeg) ? clamp(cfg.fovDeg, 1, 175) : this._goalFovDeg;
    const duration = isFiniteNum(cfg.duration) ? Math.max(0, cfg.duration) : 0.45;
    const easing = cfg.easing || 'cubic';

    this._path = null;
    if (duration <= 0) {
      this._goalTarget[0] = toTarget[0];
      this._goalTarget[1] = toTarget[1];
      this._goalTarget[2] = toTarget[2];
      this._goalDistance = toDist;
      this._goalYaw = toYaw;
      this._goalPitch = toPitch;
      this._goalFovDeg = toFov;
      this.target[0] = toTarget[0];
      this.target[1] = toTarget[1];
      this.target[2] = toTarget[2];
      this.distance = toDist;
      this.yaw = toYaw;
      this.pitch = toPitch;
      this.fovDeg = toFov;
      this._zeroVelocities();
      this._recomputeEyeFromSpherical();
      this._tween = null;
      this._dirty = true;
      return this;
    }

    this._tween = {
      elapsed: 0,
      duration,
      easing,
      fromTarget: [this.target[0], this.target[1], this.target[2]],
      toTarget,
      fromDistance: this.distance,
      toDistance: toDist,
      fromYaw: this.yaw,
      toYaw,
      fromPitch: this.pitch,
      toPitch,
      fromFov: this.fovDeg,
      toFov,
      onComplete: typeof cfg.onComplete === 'function' ? cfg.onComplete : null,
    };
    this._goalTarget[0] = toTarget[0];
    this._goalTarget[1] = toTarget[1];
    this._goalTarget[2] = toTarget[2];
    this._goalDistance = toDist;
    this._goalYaw = toYaw;
    this._goalPitch = toPitch;
    this._goalFovDeg = toFov;
    this._dirty = true;
    return this;
  }

  /**
   * Play a centripetal Catmull-Rom cinematic camera rail through waypoints.
   * Each waypoint may be:
   * - `[x, y, z]` eye position
   * - `{ eye: [x,y,z], target?: [x,y,z], fovDeg?: number }`
   * - `{ position: [x,y,z], target?: [x,y,z], fovDeg?: number }`
   * - `{ target: [x,y,z], distance, yaw|yawDeg, pitch|pitchDeg, fovDeg? }`
   */
  playPath(waypoints, {
    duration = 5.0,
    loop = false,
    alpha = 0.5,
    easing = 'linear',
    lookAhead = 0.02,
    onComplete = null,
  } = {}) {
    if (!Array.isArray(waypoints) || waypoints.length < 2) {
      throw new Error('CameraControls.playPath requires an array of at least 2 waypoints.');
    }
    const safeDur = isFiniteNum(duration) && duration > 0 ? duration : 5.0;
    const eyePoints = [];
    const targetPoints = [];
    const fovs = [];
    let hasExplicitTargets = false;

    for (let i = 0; i < waypoints.length; i++) {
      const wp = waypoints[i];
      let e, t, f = this.fovDeg;
      if (Array.isArray(wp) && wp.length === 3) {
        e = [wp[0], wp[1], wp[2]];
        t = null;
      } else if (wp && typeof wp === 'object') {
        const rawEye = wp.eye || wp.position;
        const rawTarget = wp.target;
        if (isFiniteNum(wp.fovDeg)) f = clamp(wp.fovDeg, 1, 175);
        if (Array.isArray(rawEye) && rawEye.length === 3) {
          e = [rawEye[0], rawEye[1], rawEye[2]];
          t = Array.isArray(rawTarget) && rawTarget.length === 3 ? [rawTarget[0], rawTarget[1], rawTarget[2]] : null;
        } else if (Array.isArray(rawTarget) && rawTarget.length === 3 && isFiniteNum(wp.distance)) {
          const y = isFiniteNum(wp.yaw) ? wp.yaw : (isFiniteNum(wp.yawDeg) ? wp.yawDeg * DEG2RAD : this.yaw);
          const p = clamp(
            isFiniteNum(wp.pitch) ? wp.pitch : (isFiniteNum(wp.pitchDeg) ? wp.pitchDeg * DEG2RAD : this.pitch),
            this.minPitch,
            this.maxPitch,
          );
          const cp = Math.cos(p);
          t = [rawTarget[0], rawTarget[1], rawTarget[2]];
          e = [
            t[0] + Math.sin(y) * cp * wp.distance,
            t[1] + Math.sin(p) * wp.distance,
            t[2] + Math.cos(y) * cp * wp.distance,
          ];
        } else {
          throw new Error(`Invalid waypoint at index ${i}: expected [x,y,z], { eye, target? }, or { target, distance, yaw, pitch }.`);
        }
      } else {
        throw new Error(`Invalid waypoint at index ${i}.`);
      }
      if (t !== null) hasExplicitTargets = true;
      eyePoints.push(e);
      targetPoints.push(t);
      fovs.push(f);
    }

    const resolvedTargets = hasExplicitTargets
      ? targetPoints.map((t, i) => t || [this.target[0], this.target[1], this.target[2]])
      : null;

    this._tween = null;
    this._path = {
      eyePoints,
      targetPoints: resolvedTargets,
      fovs,
      duration: safeDur,
      elapsed: 0,
      loop: Boolean(loop),
      alpha: isFiniteNum(alpha) ? clamp(alpha, 0, 1) : 0.5,
      easing,
      lookAhead: isFiniteNum(lookAhead) ? clamp(lookAhead, 0.001, 0.25) : 0.02,
      paused: false,
      onComplete: typeof onComplete === 'function' ? onComplete : null,
    };
    this._samplePathAt(0);
    this._dirty = true;
    return this;
  }

  pausePath() {
    if (this._path) this._path.paused = true;
    return this;
  }

  resumePath() {
    if (this._path) this._path.paused = false;
    return this;
  }

  stopPath() {
    this._path = null;
    return this;
  }

  /**
   * Advance camera physics, active tweens, WASD/QE fly, and Catmull-Rom paths by `dt` seconds.
   * Returns true if the camera state changed this step.
   */
  update(dt = 1 / 60) {
    if (this._disposed) return false;
    const step = isFiniteNum(dt) ? Math.max(0, dt) : 0;
    let moved = this._dirty;

    // 1. Cinematic Catmull-Rom rail
    if (this._path && !this._path.paused) {
      this._path.elapsed += step;
      let done = false;
      let rawT = this._path.elapsed / this._path.duration;
      if (this._path.loop) {
        rawT = ((rawT % 1) + 1) % 1;
      } else if (rawT >= 1) {
        rawT = 1;
        done = true;
      }
      const easedT = easeValue(rawT, this._path.easing);
      this._samplePathAt(easedT);
      moved = true;
      if (done) {
        const cb = this._path.onComplete;
        this._path = null;
        if (cb) cb();
      }
      this._dirty = false;
      if (moved && this.onChange) this.onChange(this);
      return moved;
    }

    // 2. Smooth focus tween
    if (this._tween) {
      const tw = this._tween;
      tw.elapsed += step;
      const rawT = clamp(tw.elapsed / tw.duration, 0, 1);
      const u = easeValue(rawT, tw.easing);
      v3LerpInto(this.target, tw.fromTarget, tw.toTarget, u);
      this.distance = tw.fromDistance + (tw.toDistance - tw.fromDistance) * u;
      this.yaw = tw.fromYaw + (tw.toYaw - tw.fromYaw) * u;
      this.pitch = tw.fromPitch + (tw.toPitch - tw.fromPitch) * u;
      this.fovDeg = tw.fromFov + (tw.toFov - tw.fromFov) * u;
      this._goalTarget[0] = this.target[0];
      this._goalTarget[1] = this.target[1];
      this._goalTarget[2] = this.target[2];
      this._goalDistance = this.distance;
      this._goalYaw = this.yaw;
      this._goalPitch = this.pitch;
      this._goalFovDeg = this.fovDeg;
      this._recomputeEyeFromSpherical();
      moved = true;
      if (rawT >= 1) {
        const cb = tw.onComplete;
        this._tween = null;
        this._zeroVelocities();
        if (cb) cb();
      }
      this._dirty = false;
      if (moved && this.onChange) this.onChange(this);
      return moved;
    }

    // 3. WASD/QE fly keyboard movement
    if (this.enabled && this.fly && this._keys.size > 0 && step > 0) {
      let fwd = 0;
      let side = 0;
      let vert = 0;
      if (this._keys.has('KeyW') || (this.arrowKeys && this._keys.has('ArrowUp'))) fwd += 1;
      if (this._keys.has('KeyS') || (this.arrowKeys && this._keys.has('ArrowDown'))) fwd -= 1;
      if (this._keys.has('KeyD') || (this.arrowKeys && this._keys.has('ArrowRight'))) side += 1;
      if (this._keys.has('KeyA') || (this.arrowKeys && this._keys.has('ArrowLeft'))) side -= 1;
      if (this._keys.has('KeyE') || this._keys.has('Space')) vert += 1;
      if (this._keys.has('KeyQ') || this._keys.has('ControlLeft') || this._keys.has('ControlRight')) vert -= 1;

      if (fwd !== 0 || side !== 0 || vert !== 0) {
        const boost = (this._keys.has('ShiftLeft') || this._keys.has('ShiftRight')) ? this.flyBoost : 1.0;
        const slow = (this._keys.has('AltLeft') || this._keys.has('AltRight')) ? 0.3 : 1.0;
        const flyStep = Math.min(step, 0.1);
        const scaleDist = this.mode === 'fly' ? 1.0 : Math.max(0.25, this.distance * 0.25);
        const speed = this.flySpeed * boost * slow * scaleDist * flyStep;
        const norm = 1 / Math.hypot(fwd, side, vert);
        const f = fwd * norm * speed;
        const r = side * norm * speed;
        const u = vert * norm * speed;

        this._updateBasis();
        const dx = this._forward[0] * f + this._right[0] * r;
        const dy = this._forward[1] * f + this._right[1] * r + u;
        const dz = this._forward[2] * f + this._right[2] * r;
        if (this.mode === 'fly') {
          this._goalEye[0] += dx;
          this._goalEye[1] += dy;
          this._goalEye[2] += dz;
          this._syncGoalTargetFromFly();
        } else {
          this._goalTarget[0] += dx;
          this._goalTarget[1] += dy;
          this._goalTarget[2] += dz;
        }
        moved = true;
      }
    }

    // 4. Frame-rate-independent exponential or critically damped spring smoothing
    if (this.mode === 'fly') {
      const flyErr = Math.abs(this._goalYaw - this.yaw) +
        Math.abs(this._goalPitch - this.pitch) +
        Math.abs(this._goalFovDeg - this.fovDeg) +
        Math.abs(this._goalEye[0] - this.eye[0]) +
        Math.abs(this._goalEye[1] - this.eye[1]) +
        Math.abs(this._goalEye[2] - this.eye[2]);

      if (flyErr > 1e-6) {
        if (this.damping <= 0 || step <= 0) {
          this.eye[0] = this._goalEye[0];
          this.eye[1] = this._goalEye[1];
          this.eye[2] = this._goalEye[2];
          this.yaw = this._goalYaw;
          this.pitch = this._goalPitch;
          this.fovDeg = this._goalFovDeg;
          this._zeroVelocities();
        } else {
          const k = 1 - Math.exp(-this.damping * step);
          this.eye[0] += (this._goalEye[0] - this.eye[0]) * k;
          this.eye[1] += (this._goalEye[1] - this.eye[1]) * k;
          this.eye[2] += (this._goalEye[2] - this.eye[2]) * k;
          this.yaw += (this._goalYaw - this.yaw) * k;
          this.pitch += (this._goalPitch - this.pitch) * k;
          this.fovDeg += (this._goalFovDeg - this.fovDeg) * k;
        }
        this.pitch = clamp(this.pitch, this.minPitch, this.maxPitch);
        this._recomputeTargetFromFly();
        moved = true;
      } else if (this._dirty) {
        this._recomputeTargetFromFly();
      }

      this._dirty = false;
      if (moved && this.onChange) this.onChange(this);
      return moved;
    }

    const dtErr = Math.abs(this._goalDistance - this.distance) +
      Math.abs(this._goalYaw - this.yaw) +
      Math.abs(this._goalPitch - this.pitch) +
      Math.abs(this._goalFovDeg - this.fovDeg) +
      Math.abs(this._goalTarget[0] - this.target[0]) +
      Math.abs(this._goalTarget[1] - this.target[1]) +
      Math.abs(this._goalTarget[2] - this.target[2]);

    if (dtErr > 1e-6) {
      if (this.damping <= 0 || step <= 0) {
        this.target[0] = this._goalTarget[0];
        this.target[1] = this._goalTarget[1];
        this.target[2] = this._goalTarget[2];
        this.distance = this._goalDistance;
        this.yaw = this._goalYaw;
        this.pitch = this._goalPitch;
        this.fovDeg = this._goalFovDeg;
        this._zeroVelocities();
      } else if (this.spring) {
        const w = this.damping;
        const exp = Math.exp(-w * step);
        const stepSpring = (cur, goal, vel) => {
          const x = cur - goal;
          const next = goal + (x + (vel + w * x) * step) * exp;
          const nextVel = (vel - (vel + w * x) * w * step) * exp;
          return [next, nextVel];
        };
        for (let k = 0; k < 3; k++) {
          const [nv, vel] = stepSpring(this.target[k], this._goalTarget[k], this._velTarget[k]);
          this.target[k] = nv;
          this._velTarget[k] = vel;
        }
        [this.distance, this._velDistance] = stepSpring(this.distance, this._goalDistance, this._velDistance);
        [this.yaw, this._velYaw] = stepSpring(this.yaw, this._goalYaw, this._velYaw);
        [this.pitch, this._velPitch] = stepSpring(this.pitch, this._goalPitch, this._velPitch);
        [this.fovDeg, this._velFov] = stepSpring(this.fovDeg, this._goalFovDeg, this._velFov);
      } else {
        const k = 1 - Math.exp(-this.damping * step);
        this.target[0] += (this._goalTarget[0] - this.target[0]) * k;
        this.target[1] += (this._goalTarget[1] - this.target[1]) * k;
        this.target[2] += (this._goalTarget[2] - this.target[2]) * k;
        this.distance += (this._goalDistance - this.distance) * k;
        this.yaw += (this._goalYaw - this.yaw) * k;
        this.pitch += (this._goalPitch - this.pitch) * k;
        this.fovDeg += (this._goalFovDeg - this.fovDeg) * k;
      }
      this.distance = clamp(this.distance, this.minDistance, this.maxDistance);
      this.pitch = clamp(this.pitch, this.minPitch, this.maxPitch);
      this._recomputeEyeFromSpherical();
      moved = true;
    } else if (this._dirty) {
      this._recomputeEyeFromSpherical();
    }

    this._dirty = false;
    if (moved && this.onChange) this.onChange(this);
    return moved;
  }

  /**
   * Push the current smoothed camera state to a Komyo Stage instance.
   */
  applyToStage(stage = this._stage) {
    if (!stage || stage._disposed) return this;
    if (stage._camera) {
      stage._camera.eye = [this.eye[0], this.eye[1], this.eye[2]];
      stage._camera.target = [this.target[0], this.target[1], this.target[2]];
      stage._camera.fovDeg = this.fovDeg;
      stage._camera.auto = false;
      stage._camera.preset = null;
      if (typeof stage._updateNearFar === 'function') {
        stage._updateNearFar();
      } else {
        stage._camera.near = this.near;
        stage._camera.far = this.far;
      }
    } else if (typeof stage.camera === 'function') {
      stage.camera({
        eye: [this.eye[0], this.eye[1], this.eye[2]],
        target: [this.target[0], this.target[1], this.target[2]],
        fovDeg: this.fovDeg,
      });
    }
    return this;
  }

  /**
   * Write 16-float column-major VP (WebGPU [0, 1] depth) + 3-float eye into `out19`.
   */
  writeCameraView(out19 = new Float32Array(19), aspect) {
    const a = isFiniteNum(aspect) && aspect > 0
      ? aspect
      : (this.canvas ? (this.canvas.width || 640) / Math.max(1, this.canvas.height || 480) : 16 / 9);
    return writeCameraView19(this.eye, this.target, this.fovDeg, a, this.near, this.far, out19);
  }

  /**
   * Programmatically rotate first-person look orientation in place around eye (radians).
   */
  lookBy(deltaYaw, deltaPitch) {
    this._interruptAutomation();
    this._goalYaw += deltaYaw;
    this._goalPitch = clamp(this._goalPitch + deltaPitch, this.minPitch, this.maxPitch);
    if (this.mode === 'fly') this._syncGoalTargetFromFly();
    this._dirty = true;
    return this;
  }

  /**
   * Programmatically fly along camera forward, right, and world +Y axes.
   */
  moveFly(forward = 0, right = 0, up = 0, dt = 1 / 60, boost = false) {
    this._interruptAutomation();
    this._updateBasis();
    const mult = this.flySpeed * (boost ? this.flyBoost : 1.0) * Math.max(0, dt);
    const dx = (this._forward[0] * forward + this._right[0] * right) * mult;
    const dy = (this._forward[1] * forward + this._right[1] * right + up) * mult;
    const dz = (this._forward[2] * forward + this._right[2] * right) * mult;
    if (this.mode === 'fly') {
      this._goalEye[0] += dx;
      this._goalEye[1] += dy;
      this._goalEye[2] += dz;
      this._syncGoalTargetFromFly();
    } else {
      this._goalTarget[0] += dx;
      this._goalTarget[1] += dy;
      this._goalTarget[2] += dz;
    }
    this._dirty = true;
    return this;
  }

  /**
   * Programmatically inject orbit delta (radians).
   */
  orbitBy(deltaYaw, deltaPitch) {
    this._interruptAutomation();
    this._goalYaw += deltaYaw;
    this._goalPitch = clamp(this._goalPitch + deltaPitch, this.minPitch, this.maxPitch);
    this._dirty = true;
    return this;
  }

  /**
   * Programmatically pan in camera-local screen axes (world units).
   */
  panBy(rightUnits, upUnits) {
    this._interruptAutomation();
    this._updateBasis();
    this._goalTarget[0] += this._right[0] * rightUnits + this._up[0] * upUnits;
    this._goalTarget[1] += this._right[1] * rightUnits + this._up[1] * upUnits;
    this._goalTarget[2] += this._right[2] * rightUnits + this._up[2] * upUnits;
    this._dirty = true;
    return this;
  }

  /**
   * Programmatically zoom by multiplicative factor (< 1 zooms in, > 1 zooms out).
   */
  zoomBy(factor) {
    if (!isFiniteNum(factor) || factor <= 0) return this;
    this._interruptAutomation();
    this._goalDistance = clamp(this._goalDistance * factor, this.minDistance, this.maxDistance);
    this._dirty = true;
    return this;
  }

  dispose() {
    if (this._disposed) return;
    this._disposed = true;
    if (this._settleRafId && typeof cancelAnimationFrame === 'function') {
      cancelAnimationFrame(this._settleRafId);
      this._settleRafId = 0;
    }
    this._settleLastNow = 0;
    for (const fn of this._cleanups) {
      try { fn(); } catch { /* ignore */ }
    }
    this._cleanups = [];
    this._pointers.clear();
    this._keys.clear();
    this._tween = null;
    this._path = null;
    if (this.canvas && this.canvas.style && this._prevTouchAction !== null) {
      this.canvas.style.touchAction = this._prevTouchAction;
      this._prevTouchAction = null;
    }
  }

  // -------------------------------------------------------------------------
  // Internal helpers
  // -------------------------------------------------------------------------

  _zeroVelocities() {
    this._velTarget[0] = 0;
    this._velTarget[1] = 0;
    this._velTarget[2] = 0;
    this._velEye[0] = 0;
    this._velEye[1] = 0;
    this._velEye[2] = 0;
    this._velDistance = 0;
    this._velYaw = 0;
    this._velPitch = 0;
    this._velFov = 0;
  }

  _syncGoalTargetFromFly() {
    const cp = Math.cos(this._goalPitch);
    const sp = Math.sin(this._goalPitch);
    const sy = Math.sin(this._goalYaw);
    const cy = Math.cos(this._goalYaw);
    this._goalTarget[0] = this._goalEye[0] - sy * cp * this._goalDistance;
    this._goalTarget[1] = this._goalEye[1] - sp * this._goalDistance;
    this._goalTarget[2] = this._goalEye[2] - cy * cp * this._goalDistance;
  }

  _recomputeTargetFromFly() {
    const cp = Math.cos(this.pitch);
    const sp = Math.sin(this.pitch);
    const sy = Math.sin(this.yaw);
    const cy = Math.cos(this.yaw);
    this.target[0] = this.eye[0] - sy * cp * this.distance;
    this.target[1] = this.eye[1] - sp * this.distance;
    this.target[2] = this.eye[2] - cy * cp * this.distance;
    this._goalTarget[0] = this.target[0];
    this._goalTarget[1] = this.target[1];
    this._goalTarget[2] = this.target[2];
    if (this.autoNearFar) {
      this.near = Math.max(0.01, Math.min(this.distance * 0.05, 1.0));
      this.far = Math.max(this.distance * 25, 200);
    }
    this._updateBasis();
  }

  _interruptAutomation() {
    this._tween = null;
    if (this.cancelPathOnInput) this._path = null;
  }

  _recomputeEyeFromSpherical() {
    const cp = Math.cos(this.pitch);
    const sp = Math.sin(this.pitch);
    const sy = Math.sin(this.yaw);
    const cy = Math.cos(this.yaw);
    this.eye[0] = this.target[0] + sy * cp * this.distance;
    this.eye[1] = this.target[1] + sp * this.distance;
    this.eye[2] = this.target[2] + cy * cp * this.distance;
    if (this.autoNearFar) {
      this.near = Math.max(0.01, Math.min(this.distance * 0.05, 1.0));
      this.far = Math.max(this.distance * 25, 200);
    }
    this._updateBasis();
  }

  _updateBasis() {
    const dx = this.target[0] - this.eye[0];
    const dy = this.target[1] - this.eye[1];
    const dz = this.target[2] - this.eye[2];
    const len = Math.hypot(dx, dy, dz);
    if (len > EPS) {
      this._forward[0] = dx / len;
      this._forward[1] = dy / len;
      this._forward[2] = dz / len;
    }
    const upY = Math.abs(this._forward[1]) > 0.999 ? 0 : 1;
    const upZ = Math.abs(this._forward[1]) > 0.999 ? -1 : 0;
    let rx = this._forward[1] * upZ - this._forward[2] * upY;
    let ry = this._forward[2] * 0 - this._forward[0] * upZ;
    let rz = this._forward[0] * upY - this._forward[1] * 0;
    const rLen = Math.hypot(rx, ry, rz);
    if (rLen > 1e-12) {
      rx /= rLen; ry /= rLen; rz /= rLen;
    } else {
      rx = 1; ry = 0; rz = 0;
    }
    this._right[0] = rx;
    this._right[1] = ry;
    this._right[2] = rz;
    this._up[0] = ry * this._forward[2] - rz * this._forward[1];
    this._up[1] = rz * this._forward[0] - rx * this._forward[2];
    this._up[2] = rx * this._forward[1] - ry * this._forward[0];
  }

  _samplePathAt(t) {
    const p = this._path;
    evalCatmullRom(p.eyePoints, t, { closed: p.loop, alpha: p.alpha, out: this._tmpEye });
    if (p.targetPoints) {
      evalCatmullRom(p.targetPoints, t, { closed: p.loop, alpha: p.alpha, out: this._tmpTarget });
    } else {
      const nextT = p.loop ? (t + p.lookAhead) % 1 : Math.min(1, t + p.lookAhead);
      if (!p.loop && nextT <= t + 1e-5) {
        const prevT = Math.max(0, t - p.lookAhead);
        evalCatmullRom(p.eyePoints, prevT, { closed: false, alpha: p.alpha, out: this._tmpNext });
        this._tmpTarget[0] = this._tmpEye[0] + (this._tmpEye[0] - this._tmpNext[0]);
        this._tmpTarget[1] = this._tmpEye[1] + (this._tmpEye[1] - this._tmpNext[1]);
        this._tmpTarget[2] = this._tmpEye[2] + (this._tmpEye[2] - this._tmpNext[2]);
      } else {
        evalCatmullRom(p.eyePoints, nextT, { closed: p.loop, alpha: p.alpha, out: this._tmpTarget });
      }
    }

    // Interpolate FOV smoothly across waypoints
    const segCount = p.loop ? p.fovs.length : p.fovs.length - 1;
    const scaled = t * segCount;
    const i0 = Math.min(p.fovs.length - 1, Math.floor(scaled));
    const i1 = p.loop ? (i0 + 1) % p.fovs.length : Math.min(p.fovs.length - 1, i0 + 1);
    const frac = scaled - i0;
    this.fovDeg = p.fovs[i0] + (p.fovs[i1] - p.fovs[i0]) * frac;
    this._goalFovDeg = this.fovDeg;

    this.eye[0] = this._tmpEye[0];
    this.eye[1] = this._tmpEye[1];
    this.eye[2] = this._tmpEye[2];
    this.target[0] = this._tmpTarget[0];
    this.target[1] = this._tmpTarget[1];
    this.target[2] = this._tmpTarget[2];

    const ox = this.eye[0] - this.target[0];
    const oy = this.eye[1] - this.target[1];
    const oz = this.eye[2] - this.target[2];
    const d = Math.hypot(ox, oy, oz);
    if (d > EPS) {
      this.distance = clamp(d, this.minDistance, this.maxDistance);
      this.pitch = clamp(Math.asin(clamp(oy / d, -0.9999, 0.9999)), this.minPitch, this.maxPitch);
      this.yaw = Math.atan2(ox, oz);
    }
    this._goalTarget[0] = this.target[0];
    this._goalTarget[1] = this.target[1];
    this._goalTarget[2] = this.target[2];
    this._goalDistance = this.distance;
    this._goalYaw = this.yaw;
    this._goalPitch = this.pitch;
    if (this.autoNearFar) {
      this.near = Math.max(0.01, Math.min(this.distance * 0.05, 1.0));
      this.far = Math.max(this.distance * 25, 200);
    }
    this._updateBasis();
  }

  _notifyInstantRender() {
    const st = this._stage;
    if (!st || st._disposed || !st._hasContent || st._rafId) return;
    this.update(1 / 60);
    this.applyToStage(st);
    st.render();
    if (this._settleRafId || typeof requestAnimationFrame !== 'function') return;
    this._settleLastNow = 0;
    const settle = now => {
      this._settleRafId = 0;
      if (this._disposed || !st || st._disposed || !st._hasContent || st._rafId) return;
      const dt = this._settleLastNow ? clamp((now - this._settleLastNow) / 1000, 1 / 240, 0.05) : 1 / 60;
      this._settleLastNow = now;
      const changed = this.update(dt);
      if (changed) {
        this.applyToStage(st);
        st.render();
      }
      if (changed || this._keys.size > 0 || this._tween !== null || this.isPlayingPath) {
        this._settleRafId = requestAnimationFrame(settle);
      } else {
        this._settleLastNow = 0;
      }
    };
    this._settleRafId = requestAnimationFrame(settle);
  }

  _bindEvents() {
    const el = this.canvas;
    if (el.style) {
      this._prevTouchAction = el.style.touchAction || '';
      el.style.touchAction = 'none';
    }

    const pointerSpanAndMid = () => {
      const [a, b] = this._pointers.values();
      return {
        span: Math.max(1, Math.hypot(a.clientX - b.clientX, a.clientY - b.clientY)),
        mx: (a.clientX + b.clientX) * 0.5,
        my: (a.clientY + b.clientY) * 0.5,
      };
    };

    const onDown = e => {
      if (!this.enabled || this._disposed || this._pointers.size >= 2) return;
      if (e.button === 2 || e.button === 1 || (e.button === 0 && e.shiftKey)) {
        if (!this.pan) return;
        this._dragMode = 'pan';
      } else if (e.button === 0) {
        if (!this.orbit && !(e.pointerType === 'touch' && (this.zoom || this.pan))) return;
        this._dragMode = this.orbit ? 'orbit' : null;
      } else {
        return;
      }
      el.setPointerCapture?.(e.pointerId);
      this._pointers.set(e.pointerId, { clientX: e.clientX, clientY: e.clientY });
      this._interruptAutomation();
    };

    const onMove = e => {
      const prev = this._pointers.get(e.pointerId);
      if (!prev || !this.enabled || this._disposed) return;

      const hadTwo = this._pointers.size === 2;
      const before = hadTwo ? pointerSpanAndMid() : null;
      this._pointers.set(e.pointerId, { clientX: e.clientX, clientY: e.clientY });

      const minDim = Math.max(1, Math.min(el.clientWidth || el.width || 640, el.clientHeight || el.height || 480));

      if (hadTwo) {
        const after = pointerSpanAndMid();
        if (this.zoom && after.span > 0) {
          const ratio = before.span / after.span;
          this.zoomBy(Math.pow(ratio, this.zoomSpeed));
        }
        if (this.pan) {
          const dx = after.mx - before.mx;
          const dy = after.my - before.my;
          const k = (2 * this._goalDistance * Math.tan(this._goalFovDeg * DEG2RAD * 0.5) * this.panSpeed) / minDim;
          this.panBy(-dx * k, dy * k);
        }
        this._notifyInstantRender();
        return;
      }

      const dx = e.clientX - prev.clientX;
      const dy = e.clientY - prev.clientY;
      if (this._dragMode === 'orbit' && this.mode === 'fly' && this.fly) {
        const k = this.lookSpeed / minDim;
        this.lookBy(-dx * k, -dy * k);
        this._notifyInstantRender();
      } else if (this._dragMode === 'orbit' && this.orbit) {
        const k = this.orbitSpeed / minDim;
        this.orbitBy(-dx * k, dy * k);
        this._notifyInstantRender();
      } else if (this._dragMode === 'pan' && this.pan) {
        const k = (2 * this._goalDistance * Math.tan(this._goalFovDeg * DEG2RAD * 0.5) * this.panSpeed) / minDim;
        if (this.mode === 'fly') {
          this._updateBasis();
          this._goalEye[0] += -this._right[0] * dx * k + this._up[0] * dy * k;
          this._goalEye[1] += -this._right[1] * dx * k + this._up[1] * dy * k;
          this._goalEye[2] += -this._right[2] * dx * k + this._up[2] * dy * k;
          this._syncGoalTargetFromFly();
          this._dirty = true;
        } else {
          this.panBy(-dx * k, dy * k);
        }
        this._notifyInstantRender();
      }
    };

    const onUp = e => {
      this._pointers.delete(e.pointerId);
      if (!this._pointers.size) this._dragMode = null;
    };

    const onWheel = e => {
      if (!this.enabled || !this.zoom || this._disposed) return;
      e.preventDefault();
      const units = e.deltaMode === 1 ? 16 : e.deltaMode === 2 ? (el.clientHeight || 480) : 1;
      const sens = (e.ctrlKey ? 0.008 : 0.0015) * this.zoomSpeed;
      const factor = Math.exp(e.deltaY * units * sens);
      this.zoomBy(factor);
      this._notifyInstantRender();
    };

    const onContext = e => {
      if (this.enabled && this.pan) e.preventDefault();
    };

    const onDblClick = e => {
      if (!this.enabled || !this.doubleClickFocus || this._disposed) return;
      const rect = el.getBoundingClientRect ? el.getBoundingClientRect() : { left: 0, top: 0, width: el.width || 1, height: el.height || 1 };
      const cw = Math.max(1, rect.width || el.width || 1);
      const ch = Math.max(1, rect.height || el.height || 1);
      const px = ((e.clientX - rect.left) / cw) * (el.width || cw);
      const py = ((e.clientY - rect.top) / ch) * (el.height || ch);

      let hit = null;
      if (this.onPick) {
        hit = this.onPick(px, py, e);
      } else if (this._stage && typeof this._stage.pick === 'function') {
        try {
          hit = this._stage.pick(px, py);
        } catch {
          hit = null;
        }
      }

      if (hit && Array.isArray(hit.point) && hit.point.length === 3) {
        const targetDist = clamp(Math.min(this.distance * 0.72, Math.max(hit.distance * 0.65, this.minDistance * 4)), this.minDistance, this.maxDistance);
        this.focus(hit.point, targetDist, this.yaw, this.pitch, { duration: 0.42 });
      } else if (this._home) {
        this.reset(0.42);
      }
      this._notifyInstantRender();
    };

    const onKeyDown = e => {
      if (!this.enabled || !this.fly || this._disposed) return;
      if (isEditableElement(e.target)) return;
      if (e.metaKey || e.ctrlKey) return;
      this._keys.add(e.code);
      if (this.cancelPathOnInput && ['KeyW', 'KeyA', 'KeyS', 'KeyD', 'KeyQ', 'KeyE'].includes(e.code)) {
        this._path = null;
        this._tween = null;
      }
      this._notifyInstantRender();
    };

    const onKeyUp = e => {
      this._keys.delete(e.code);
    };

    const onBlur = () => {
      this._keys.clear();
      this._pointers.clear();
      this._dragMode = null;
    };

    el.addEventListener('pointerdown', onDown);
    el.addEventListener('pointermove', onMove);
    el.addEventListener('pointerup', onUp);
    el.addEventListener('pointercancel', onUp);
    el.addEventListener('lostpointercapture', onUp);
    el.addEventListener('wheel', onWheel, { passive: false });
    el.addEventListener('contextmenu', onContext);
    el.addEventListener('dblclick', onDblClick);

    const win = typeof globalThis.addEventListener === 'function' ? globalThis : null;
    if (win) {
      win.addEventListener('keydown', onKeyDown);
      win.addEventListener('keyup', onKeyUp);
      win.addEventListener('blur', onBlur);
    }

    this._cleanups.push(() => {
      el.removeEventListener('pointerdown', onDown);
      el.removeEventListener('pointermove', onMove);
      el.removeEventListener('pointerup', onUp);
      el.removeEventListener('pointercancel', onUp);
      el.removeEventListener('lostpointercapture', onUp);
      el.removeEventListener('wheel', onWheel);
      el.removeEventListener('contextmenu', onContext);
      el.removeEventListener('dblclick', onDblClick);
      if (win) {
        win.removeEventListener('keydown', onKeyDown);
        win.removeEventListener('keyup', onKeyUp);
        win.removeEventListener('blur', onBlur);
      }
    });
  }
}

export class FlyControls extends CameraControls {
  constructor(canvasOrStage = null, options = {}) {
    super(canvasOrStage, { ...options, mode: 'fly', fly: true });
  }
}

const GIZMO_AXES = Object.freeze([
  Object.freeze({ name: 'x', idx: 0, dir: [1, 0, 0], t1: [0, 1, 0], t2: [0, 0, 1], color: [1.0, 0.16, 0.16, 1.0] }),
  Object.freeze({ name: 'y', idx: 1, dir: [0, 1, 0], t1: [0, 0, 1], t2: [1, 0, 0], color: [0.16, 1.0, 0.28, 1.0] }),
  Object.freeze({ name: 'z', idx: 2, dir: [0, 0, 1], t1: [1, 0, 0], t2: [0, 1, 0], color: [0.2, 0.52, 1.0, 1.0] }),
]);

const GIZMO_HIGHLIGHT = Object.freeze([1.0, 0.95, 0.25, 1.0]);

function gizmoRayToSegmentDist(ro, rd, a, b) {
  const ux = b[0] - a[0], uy = b[1] - a[1], uz = b[2] - a[2];
  const wx = a[0] - ro[0], wy = a[1] - ro[1], wz = a[2] - ro[2];
  const A = 1.0;
  const B = rd[0] * ux + rd[1] * uy + rd[2] * uz;
  const C = ux * ux + uy * uy + uz * uz;
  const D = rd[0] * wx + rd[1] * wy + rd[2] * wz;
  const E = ux * wx + uy * wy + uz * wz;
  const denom = A * C - B * B;
  let tSeg;
  if (denom < 1e-8) {
    tSeg = 0;
  } else {
    tSeg = clamp((B * D - A * E) / denom, 0, 1);
  }
  const px = a[0] + ux * tSeg, py = a[1] + uy * tSeg, pz = a[2] + uz * tSeg;
  const sRay = Math.max(0, (px - ro[0]) * rd[0] + (py - ro[1]) * rd[1] + (pz - ro[2]) * rd[2]);
  const rx = ro[0] + rd[0] * sRay, ry = ro[1] + rd[1] * sRay, rz = ro[2] + rd[2] * sRay;
  return Math.hypot(px - rx, py - ry, pz - rz);
}

function gizmoClosestAxisParam(ro, rd, origin, axisDir) {
  const wx = ro[0] - origin[0], wy = ro[1] - origin[1], wz = ro[2] - origin[2];
  const b = rd[0] * axisDir[0] + rd[1] * axisDir[1] + rd[2] * axisDir[2];
  const d = rd[0] * wx + rd[1] * wy + rd[2] * wz;
  const e = axisDir[0] * wx + axisDir[1] * wy + axisDir[2] * wz;
  const denom = 1 - b * b;
  if (denom < 1e-6) return e;
  return (e - b * d) / denom;
}

function gizmoRayPlaneHit(ro, rd, origin, normal) {
  const denom = rd[0] * normal[0] + rd[1] * normal[1] + rd[2] * normal[2];
  if (Math.abs(denom) < 1e-6) return null;
  const num = (origin[0] - ro[0]) * normal[0] + (origin[1] - ro[1]) * normal[1] + (origin[2] - ro[2]) * normal[2];
  const t = num / denom;
  if (t <= 0) return null;
  return [ro[0] + rd[0] * t, ro[1] + rd[1] * t, ro[2] + rd[2] * t];
}

function invert3x3Linear(m) {
  const a00 = m[0], a01 = m[4], a02 = m[8];
  const a10 = m[1], a11 = m[5], a12 = m[9];
  const a20 = m[2], a21 = m[6], a22 = m[10];
  const b01 = a22 * a11 - a12 * a21;
  const b11 = -a22 * a10 + a12 * a20;
  const b21 = a21 * a10 - a11 * a20;
  const det = a00 * b01 + a01 * b11 + a02 * b21;
  if (Math.abs(det) < 1e-10) return null;
  const inv = 1 / det;
  return [
    b01 * inv, (-a22 * a01 + a02 * a21) * inv, (a12 * a01 - a02 * a11) * inv,
    b11 * inv, (a22 * a00 - a02 * a20) * inv, (-a12 * a00 + a02 * a10) * inv,
    b21 * inv, (-a21 * a00 + a01 * a20) * inv, (a11 * a00 - a01 * a10) * inv,
  ];
}

/**
 * Interactive 3D TransformGizmo rendered natively via Komyo GPU line batches.
 * Supports translate (RGB arrows), rotate (RGB rings), and scale (RGB cube tips).
 */
export class TransformGizmo {
  constructor(stage, { mode = 'translate', size = 1.0, slot = 250 } = {}) {
    if (!stage || !stage.viewer) {
      throw new Error('TransformGizmo requires a live Stage instance.');
    }
    this.stage = stage;
    this.mode = ['translate', 'rotate', 'scale'].includes(mode) ? mode : 'translate';
    this.size = isFiniteNum(size) && size > 0 ? size : 1.0;
    this.slot = Number.isInteger(slot) && slot >= 0 && slot < 256 ? slot : 250;
    this.entityId = null;
    this._activeAxis = null;
    this._drag = null;
    this._disposed = false;
  }

  attach(entityId) {
    if (this._disposed) return this;
    if (!this.stage._byId || !this.stage._byId.has(entityId)) {
      throw new Error(`TransformGizmo.attach: unknown entity "${entityId}".`);
    }
    this.entityId = entityId;
    this._drag = null;
    this._activeAxis = null;
    this.update();
    return this;
  }

  detach() {
    this.entityId = null;
    this._drag = null;
    this._activeAxis = null;
    if (!this._disposed && typeof this.stage?.viewer?.setLineBatch === 'function') {
      try {
        this.stage.viewer.setLineBatch(this.slot, new Float32Array(0));
      } catch { /* ignore if viewer already disposed */ }
    }
    return this;
  }

  setMode(mode) {
    const next = String(mode || '').trim().toLowerCase();
    if (next !== 'translate' && next !== 'rotate' && next !== 'scale') {
      throw new Error(`Invalid TransformGizmo mode "${mode}". Use "translate", "rotate", or "scale".`);
    }
    this.mode = next;
    this._drag = null;
    this._activeAxis = null;
    this.update();
    return this;
  }

  setSize(size) {
    if (!isFiniteNum(size) || size <= 0) {
      throw new Error('TransformGizmo size must be > 0.');
    }
    this.size = size;
    this.update();
    return this;
  }

  _entityOrigin() {
    const ent = this.entityId ? this.stage._byId?.get(this.entityId) : null;
    if (!ent) return null;
    if (ent.matrix && ent.matrix.length >= 15) {
      return [ent.matrix[12], ent.matrix[13], ent.matrix[14]];
    }
    return ent.at ? [ent.at[0], ent.at[1], ent.at[2]] : [0, 0, 0];
  }

  _ndcToRay(ndcX, ndcY) {
    const cam = this.stage._camera;
    const eye = cam.eye;
    const tgt = cam.target;
    const dx = tgt[0] - eye[0], dy = tgt[1] - eye[1], dz = tgt[2] - eye[2];
    const len = Math.max(EPS, Math.hypot(dx, dy, dz));
    const fx = dx / len, fy = dy / len, fz = dz / len;
    const upY = Math.abs(fy) > 0.999 ? 0 : 1;
    const upZ = Math.abs(fy) > 0.999 ? -1 : 0;
    let rx = fy * upZ - fz * upY;
    let ry = -fx * upZ;
    let rz = fx * upY;
    const rLen = Math.hypot(rx, ry, rz) || 1;
    rx /= rLen; ry /= rLen; rz /= rLen;
    const ux = ry * fz - rz * fy;
    const uy = rz * fx - rx * fz;
    const uz = rx * fy - ry * fx;
    const aspect = typeof this.stage._aspect === 'function' ? this.stage._aspect() : 4 / 3;
    const tanY = Math.tan(clamp(cam.fovDeg, 1, 175) * DEG2RAD * 0.5);
    const tanX = tanY * aspect;
    const vx = fx + rx * (ndcX * tanX) + ux * (ndcY * tanY);
    const vy = fy + ry * (ndcX * tanX) + uy * (ndcY * tanY);
    const vz = fz + rz * (ndcX * tanX) + uz * (ndcY * tanY);
    const vLen = Math.max(EPS, Math.hypot(vx, vy, vz));
    return { origin: [eye[0], eye[1], eye[2]], dir: [vx / vLen, vy / vLen, vz / vLen] };
  }

  hitAxis(ndcX, ndcY) {
    if (this._disposed || !this.entityId) return null;
    const O = this._entityOrigin();
    if (!O) return null;
    const { origin: ro, dir: rd } = this._ndcToRay(ndcX, ndcY);
    const camDist = Math.hypot(ro[0] - O[0], ro[1] - O[1], ro[2] - O[2]);
    const L = this.size;
    const threshold = Math.max(0.14 * L, camDist * 0.05);
    let bestAxis = null;
    let bestDist = threshold;

    if (this.mode === 'rotate') {
      const ringR = 0.85 * L;
      for (const ax of GIZMO_AXES) {
        const hit = gizmoRayPlaneHit(ro, rd, O, ax.dir);
        if (!hit) continue;
        const radial = Math.hypot(hit[0] - O[0], hit[1] - O[1], hit[2] - O[2]);
        const d = Math.abs(radial - ringR);
        if (d < bestDist) {
          bestDist = d;
          bestAxis = ax.name;
        }
      }
      return bestAxis;
    }

    for (const ax of GIZMO_AXES) {
      const a = [O[0] + ax.dir[0] * 0.05 * L, O[1] + ax.dir[1] * 0.05 * L, O[2] + ax.dir[2] * 0.05 * L];
      const b = [O[0] + ax.dir[0] * 1.08 * L, O[1] + ax.dir[1] * 1.08 * L, O[2] + ax.dir[2] * 1.08 * L];
      const d = gizmoRayToSegmentDist(ro, rd, a, b);
      if (d < bestDist) {
        bestDist = d;
        bestAxis = ax.name;
      }
    }
    return bestAxis;
  }

  beginDrag(ndcX, ndcY, axisOverride = null) {
    if (this._disposed || !this.entityId) return null;
    const ent = this.stage._byId?.get(this.entityId);
    if (!ent) return null;
    const axisName = axisOverride || this.hitAxis(ndcX, ndcY);
    const ax = GIZMO_AXES.find(a => a.name === axisName);
    if (!ax) return null;

    const O = this._entityOrigin();
    const { origin: ro, dir: rd } = this._ndcToRay(ndcX, ndcY);
    let t0 = 0;
    if (this.mode === 'rotate') {
      const hit = gizmoRayPlaneHit(ro, rd, O, ax.dir);
      if (hit) {
        const px = hit[0] - O[0], py = hit[1] - O[1], pz = hit[2] - O[2];
        const c1 = px * ax.t1[0] + py * ax.t1[1] + pz * ax.t1[2];
        const c2 = px * ax.t2[0] + py * ax.t2[1] + pz * ax.t2[2];
        t0 = Math.atan2(c2, c1);
      } else {
        t0 = ndcX * Math.PI;
      }
    } else {
      t0 = gizmoClosestAxisParam(ro, rd, O, ax.dir);
    }

    let parentInv = null;
    if (ent.parent) {
      const pEnt = this.stage._byId?.get(ent.parent);
      if (pEnt && pEnt.matrix) parentInv = invert3x3Linear(pEnt.matrix);
    }

    this._drag = {
      ax,
      startOrigin: O,
      startAt: [...ent.at],
      startRotDeg: [...ent.rotDeg],
      startScale: [...ent.scale],
      t0,
      parentInv,
    };
    this._activeAxis = ax.name;
    this.update();
    return ax.name;
  }

  dragTo(ndcX, ndcY) {
    if (this._disposed || !this._drag || !this.entityId) return null;
    const ent = this.stage._byId?.get(this.entityId);
    if (!ent) return null;
    const d = this._drag;
    const ax = d.ax;
    const { origin: ro, dir: rd } = this._ndcToRay(ndcX, ndcY);

    let delta = 0;
    if (this.mode === 'rotate') {
      const hit = gizmoRayPlaneHit(ro, rd, d.startOrigin, ax.dir);
      let t1;
      if (hit) {
        const px = hit[0] - d.startOrigin[0], py = hit[1] - d.startOrigin[1], pz = hit[2] - d.startOrigin[2];
        const c1 = px * ax.t1[0] + py * ax.t1[1] + pz * ax.t1[2];
        const c2 = px * ax.t2[0] + py * ax.t2[1] + pz * ax.t2[2];
        t1 = Math.atan2(c2, c1);
      } else {
        t1 = ndcX * Math.PI;
      }
      delta = wrapAngleDelta(t1 - d.t0) / DEG2RAD;
      const nextRot = [...d.startRotDeg];
      nextRot[ax.idx] += delta;
      this.stage.move(this.entityId, { rotDeg: nextRot });
    } else if (this.mode === 'scale') {
      const t1 = gizmoClosestAxisParam(ro, rd, d.startOrigin, ax.dir);
      delta = t1 - d.t0;
      const factor = Math.max(0.05, 1 + delta / Math.max(0.1, this.size));
      const nextScale = [...d.startScale];
      nextScale[ax.idx] = d.startScale[ax.idx] * factor;
      this.stage.move(this.entityId, { scale: nextScale });
    } else {
      const t1 = gizmoClosestAxisParam(ro, rd, d.startOrigin, ax.dir);
      delta = t1 - d.t0;
      const wx = ax.dir[0] * delta, wy = ax.dir[1] * delta, wz = ax.dir[2] * delta;
      let lx = wx, ly = wy, lz = wz;
      if (d.parentInv) {
        const inv = d.parentInv;
        lx = inv[0] * wx + inv[1] * wy + inv[2] * wz;
        ly = inv[3] * wx + inv[4] * wy + inv[5] * wz;
        lz = inv[6] * wx + inv[7] * wy + inv[8] * wz;
      }
      const nextAt = [d.startAt[0] + lx, d.startAt[1] + ly, d.startAt[2] + lz];
      this.stage.move(this.entityId, { at: nextAt });
    }
    this.update();
    return {
      axis: ax.name,
      delta,
      at: [...ent.at],
      rotDeg: [...ent.rotDeg],
      scale: [...ent.scale],
    };
  }

  endDrag() {
    this._drag = null;
    this._activeAxis = null;
    this.update();
    return this;
  }

  update() {
    if (this._disposed || typeof this.stage?.viewer?.setLineBatch !== 'function') return this;
    const O = this._entityOrigin();
    if (!O) {
      try {
        this.stage.viewer.setLineBatch(this.slot, new Float32Array(0));
      } catch { /* ignore */ }
      return this;
    }

    const L = this.size;
    const verts = [];
    const pushSeg = (ax, ay, az, bx, by, bz, col) => {
      verts.push(ax, ay, az, col[0], col[1], col[2], col[3], bx, by, bz, col[0], col[1], col[2], col[3]);
    };

    if (this.mode === 'rotate') {
      const segs = 32;
      const r = 0.85 * L;
      for (const ax of GIZMO_AXES) {
        const col = this._activeAxis === ax.name ? GIZMO_HIGHLIGHT : ax.color;
        for (let i = 0; i < segs; i++) {
          const a0 = (i / segs) * TWO_PI;
          const a1 = ((i + 1) / segs) * TWO_PI;
          const c0 = Math.cos(a0) * r, s0 = Math.sin(a0) * r;
          const c1 = Math.cos(a1) * r, s1 = Math.sin(a1) * r;
          pushSeg(
            O[0] + ax.t1[0] * c0 + ax.t2[0] * s0, O[1] + ax.t1[1] * c0 + ax.t2[1] * s0, O[2] + ax.t1[2] * c0 + ax.t2[2] * s0,
            O[0] + ax.t1[0] * c1 + ax.t2[0] * s1, O[1] + ax.t1[1] * c1 + ax.t2[1] * s1, O[2] + ax.t1[2] * c1 + ax.t2[2] * s1,
            col,
          );
        }
      }
    } else {
      const thick = 0.012 * L;
      for (const ax of GIZMO_AXES) {
        const col = this._activeAxis === ax.name ? GIZMO_HIGHLIGHT : ax.color;
        const tipScale = this.mode === 'scale' ? 0.9 * L : L;
        const tx = O[0] + ax.dir[0] * tipScale;
        const ty = O[1] + ax.dir[1] * tipScale;
        const tz = O[2] + ax.dir[2] * tipScale;
        // 5-ray thickened shaft for crisp visibility at all resolutions
        const offsets = [[0, 0], [thick, 0], [-thick, 0], [0, thick], [0, -thick]];
        for (const [o1, o2] of offsets) {
          const ox = ax.t1[0] * o1 + ax.t2[0] * o2;
          const oy = ax.t1[1] * o1 + ax.t2[1] * o2;
          const oz = ax.t1[2] * o1 + ax.t2[2] * o2;
          pushSeg(O[0] + ox, O[1] + oy, O[2] + oz, tx + ox, ty + oy, tz + oz, col);
        }
        if (this.mode === 'translate') {
          const base = 0.8 * L;
          const rad = 0.095 * L;
          const bx0 = O[0] + ax.dir[0] * base;
          const by0 = O[1] + ax.dir[1] * base;
          const bz0 = O[2] + ax.dir[2] * base;
          const fins = [
            [bx0 + ax.t1[0] * rad, by0 + ax.t1[1] * rad, bz0 + ax.t1[2] * rad],
            [bx0 - ax.t1[0] * rad, by0 - ax.t1[1] * rad, bz0 - ax.t1[2] * rad],
            [bx0 + ax.t2[0] * rad, by0 + ax.t2[1] * rad, bz0 + ax.t2[2] * rad],
            [bx0 - ax.t2[0] * rad, by0 - ax.t2[1] * rad, bz0 - ax.t2[2] * rad],
          ];
          for (const f of fins) pushSeg(f[0], f[1], f[2], tx, ty, tz, col);
          pushSeg(fins[0][0], fins[0][1], fins[0][2], fins[2][0], fins[2][1], fins[2][2], col);
          pushSeg(fins[2][0], fins[2][1], fins[2][2], fins[1][0], fins[1][1], fins[1][2], col);
          pushSeg(fins[1][0], fins[1][1], fins[1][2], fins[3][0], fins[3][1], fins[3][2], col);
          pushSeg(fins[3][0], fins[3][1], fins[3][2], fins[0][0], fins[0][1], fins[0][2], col);
        } else {
          const h = 0.075 * L;
          const corners = [];
          for (const s0 of [-h, h]) {
            for (const s1 of [-h, h]) {
              for (const s2 of [-h, h]) {
                corners.push([
                  tx + ax.dir[0] * s0 + ax.t1[0] * s1 + ax.t2[0] * s2,
                  ty + ax.dir[1] * s0 + ax.t1[1] * s1 + ax.t2[1] * s2,
                  tz + ax.dir[2] * s0 + ax.t1[2] * s1 + ax.t2[2] * s2,
                ]);
              }
            }
          }
          const edges = [
            [0, 1], [2, 3], [4, 5], [6, 7],
            [0, 2], [1, 3], [4, 6], [5, 7],
            [0, 4], [1, 5], [2, 6], [3, 7],
          ];
          for (const [i, j] of edges) {
            pushSeg(corners[i][0], corners[i][1], corners[i][2], corners[j][0], corners[j][1], corners[j][2], col);
          }
        }
      }
    }

    this.stage.viewer.setLineBatch(this.slot, new Float32Array(verts));
    return this;
  }

  dispose() {
    if (this._disposed) return;
    this.detach();
    this._disposed = true;
  }
}

export default CameraControls;
