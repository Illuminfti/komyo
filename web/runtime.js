/**
 * Komyo v1.0 Apex Runtime: deterministic rollback networking, live non-Euclidean
 * 3D portals, and declarative entity state machines with spring transitions.
 *
 * Pure ES module with zero external dependencies.
 */

const EPS = 1e-6;
const DEG2RAD = Math.PI / 180;

// ---------------------------------------------------------------------------
// Internal Vector & Column-Major 4x4 Matrix Math (matching web/stage.js)
// ---------------------------------------------------------------------------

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

function v3Norm(a, fallback = [0, 0, 1]) {
  const len = v3Len(a);
  if (!Number.isFinite(len) || len < EPS) return [fallback[0], fallback[1], fallback[2]];
  return [a[0] / len, a[1] / len, a[2] / len];
}

function assertVec3(v, name) {
  if (!Array.isArray(v) || v.length !== 3 || !v.every(n => typeof n === 'number' && Number.isFinite(n))) {
    throw new Error(`${name} must be a finite [x, y, z] vector.`);
  }
  return [v[0], v[1], v[2]];
}

function mat4Mul(a, b) {
  const out = new Float32Array(16);
  for (let col = 0; col < 4; col += 1) {
    const b0 = b[col * 4];
    const b1 = b[col * 4 + 1];
    const b2 = b[col * 4 + 2];
    const b3 = b[col * 4 + 3];
    out[col * 4] = a[0] * b0 + a[4] * b1 + a[8] * b2 + a[12] * b3;
    out[col * 4 + 1] = a[1] * b0 + a[5] * b1 + a[9] * b2 + a[13] * b3;
    out[col * 4 + 2] = a[2] * b0 + a[6] * b1 + a[10] * b2 + a[14] * b3;
    out[col * 4 + 3] = a[3] * b0 + a[7] * b1 + a[11] * b2 + a[15] * b3;
  }
  return out;
}

/** Fast exact inverse for rigid orthonormal column-major 4x4 matrices. */
function mat4InvertRigid(m) {
  const r00 = m[0], r10 = m[1], r20 = m[2];
  const r01 = m[4], r11 = m[5], r21 = m[6];
  const r02 = m[8], r12 = m[9], r22 = m[10];
  const tx = m[12], ty = m[13], tz = m[14];
  return new Float32Array([
    r00, r01, r02, 0,
    r10, r11, r12, 0,
    r20, r21, r22, 0,
    -(r00 * tx + r10 * ty + r20 * tz),
    -(r01 * tx + r11 * ty + r21 * tz),
    -(r02 * tx + r12 * ty + r22 * tz),
    1,
  ]);
}

function mat4TransformPoint(m, p) {
  return [
    m[0] * p[0] + m[4] * p[1] + m[8] * p[2] + m[12],
    m[1] * p[0] + m[5] * p[1] + m[9] * p[2] + m[13],
    m[2] * p[0] + m[6] * p[1] + m[10] * p[2] + m[14],
  ];
}

function mat4TransformDir(m, d) {
  return [
    m[0] * d[0] + m[4] * d[1] + m[8] * d[2],
    m[1] * d[0] + m[5] * d[1] + m[9] * d[2],
    m[2] * d[0] + m[6] * d[1] + m[10] * d[2],
  ];
}

/** 180-degree proper rotation around local +Y (det = +1). */
const FLIP_Y_180 = new Float32Array([
  -1, 0, 0, 0,
  0, 1, 0, 0,
  0, 0, -1, 0,
  0, 0, 0, 1,
]);

/** Build a right-handed orthonormal portal basis matrix: +Z = normal, +Y = up, +X = cross(up, normal). */
function buildPortalMatrix(at, normal, upHint = [0, 1, 0]) {
  const n = v3Norm(normal, [0, 0, 1]);
  const proj = v3Dot(upHint, n);
  let u = v3Sub(upHint, v3Scale(n, proj));
  if (v3Len(u) < 1e-4) {
    const fallback = Math.abs(n[1]) > 0.9 ? [0, 0, 1] : [0, 1, 0];
    u = v3Sub(fallback, v3Scale(n, v3Dot(fallback, n)));
  }
  u = v3Norm(u, [0, 1, 0]);
  const r = v3Norm(v3Cross(u, n), [1, 0, 0]);
  const orthoU = v3Norm(v3Cross(n, r), [0, 1, 0]);
  return new Float32Array([
    r[0], r[1], r[2], 0,
    orthoU[0], orthoU[1], orthoU[2], 0,
    n[0], n[1], n[2], 0,
    at[0], at[1], at[2], 1,
  ]);
}

/** Build right-handed camera world matrix: +X right, +Y up, -Z forward, col 3 = eye. */
function buildCameraWorldMatrix(eye, target, upHint = null) {
  const diff = v3Sub(target, eye);
  const f = v3Norm(diff, [0, 0, -1]);
  const rawUp = upHint || (Math.abs(f[1]) > 0.999 ? [0, 0, -1] : [0, 1, 0]);
  let s = v3Cross(f, rawUp);
  if (v3Len(s) < 1e-4) {
    const altUp = Math.abs(f[1]) > 0.9 ? [0, 0, -1] : [0, 1, 0];
    s = v3Cross(f, altUp);
  }
  s = v3Norm(s, [1, 0, 0]);
  const u = v3Norm(v3Cross(s, f), [0, 1, 0]);
  return new Float32Array([
    s[0], s[1], s[2], 0,
    u[0], u[1], u[2], 0,
    -f[0], -f[1], -f[2], 0,
    eye[0], eye[1], eye[2], 1,
  ]);
}

/** Build Komyo 19-float WebGPU [0, 1] depth view-projection + eye buffer from a camera world matrix. */
function buildView19FromCameraMatrix(camMat, fovDeg, aspect, near, far) {
  const view = mat4InvertRigid(camMat);
  const fovRad = Math.max(1, Math.min(175, fovDeg)) * DEG2RAD;
  const g = 1 / Math.tan(fovRad * 0.5);
  const safeNear = Math.max(1e-4, near);
  const safeFar = Math.max(safeNear + 0.1, far);
  const k = safeFar / (safeNear - safeFar);
  const proj = new Float32Array([
    g / Math.max(aspect, 1e-4), 0, 0, 0,
    0, g, 0, 0,
    0, 0, k, -1,
    0, 0, safeNear * k, 0,
  ]);
  const vp = mat4Mul(proj, view);
  const view19 = new Float32Array(19);
  view19.set(vp, 0);
  view19[16] = camMat[12];
  view19[17] = camMat[13];
  view19[18] = camMat[14];
  return view19;
}

// ---------------------------------------------------------------------------
// RollbackNet: Ring-Buffer Deterministic Rollback & BroadcastChannel Sync
// ---------------------------------------------------------------------------

function cloneSnapshotBytes(bytes) {
  if (bytes instanceof Uint8Array) {
    return bytes.slice();
  }
  if (bytes instanceof ArrayBuffer) {
    return new Uint8Array(bytes.slice(0));
  }
  if (ArrayBuffer.isView(bytes)) {
    return new Uint8Array(bytes.buffer.slice(bytes.byteOffset, bytes.byteOffset + bytes.byteLength));
  }
  if (Array.isArray(bytes)) {
    return Uint8Array.from(bytes);
  }
  throw new Error('snapshotBytes must be a Uint8Array, ArrayBuffer, ArrayBufferView, or byte array.');
}

function normalizeHash(hash) {
  if (typeof hash === 'bigint' || typeof hash === 'string') return hash;
  if (typeof hash === 'number' && Number.isFinite(hash)) return String(hash);
  if (hash === null || hash === undefined) return null;
  return String(hash);
}

function hashesEqual(a, b) {
  if (a === b) return true;
  if (a === null || a === undefined || b === null || b === undefined) return false;
  if (typeof a === 'bigint' && typeof b === 'string') {
    try {
      return a === BigInt(b);
    } catch {
      return a.toString() === b;
    }
  }
  if (typeof a === 'string' && typeof b === 'bigint') {
    try {
      return BigInt(a) === b;
    } catch {
      return a === b.toString();
    }
  }
  return String(a) === String(b);
}

function normalizeInputMap(inputs) {
  if (inputs instanceof Map) {
    return new Map(inputs);
  }
  if (Array.isArray(inputs)) {
    const map = new Map();
    for (let i = 0; i < inputs.length; i += 1) {
      const item = inputs[i];
      if (Array.isArray(item) && item.length === 2) {
        map.set(item[0], item[1]);
      } else {
        map.set(i, item);
      }
    }
    return map;
  }
  if (inputs && typeof inputs === 'object') {
    return new Map(Object.entries(inputs));
  }
  return new Map();
}

export class RollbackNet {
  /**
   * @param {number | {
   *   windowFrames?: number,
   *   peerId?: string,
   *   hashFn?: (frame: number) => bigint | string,
   *   onRemoteInput?: (msg: object) => void,
   *   onRemoteHash?: (result: object, msg: object) => void,
   *   onRemoteSnapshot?: (msg: object) => void,
   *   onDesync?: (result: object, msg: object) => void,
   * }} [options]
   */
  constructor(options = {}) {
    const opts = typeof options === 'number' ? { windowFrames: options } : (options || {});
    const windowFrames = opts.windowFrames ?? 64;
    if (!Number.isInteger(windowFrames) || windowFrames < 1) {
      throw new Error('RollbackNet windowFrames must be a positive integer.');
    }
    this.windowFrames = windowFrames;
    this.peerId = opts.peerId || `peer-${Math.random().toString(36).slice(2, 10)}`;
    this._hashFn = typeof opts.hashFn === 'function' ? opts.hashFn : null;
    this._handlers = {
      onRemoteInput: typeof opts.onRemoteInput === 'function' ? opts.onRemoteInput : null,
      onRemoteHash: typeof opts.onRemoteHash === 'function' ? opts.onRemoteHash : null,
      onRemoteSnapshot: typeof opts.onRemoteSnapshot === 'function' ? opts.onRemoteSnapshot : null,
      onDesync: typeof opts.onDesync === 'function' ? opts.onDesync : null,
    };
    this._ring = new Array(this.windowFrames).fill(null);
    this._authoritativeInputs = new Map();
    this._latestFrame = -1;
    this._channel = null;
    this._roomName = null;
    this._stats = {
      recordedFrames: 0,
      rollbacks: 0,
      totalResimulatedFrames: 0,
      desyncs: 0,
    };
  }

  get latestFrame() {
    return this._latestFrame;
  }

  _slot(frame) {
    return ((frame % this.windowFrames) + this.windowFrames) % this.windowFrames;
  }

  /**
   * Store a deterministic snapshot, state hash, and per-player input map for `frame`.
   */
  recordFrame(frame, snapshotBytes, hash, inputs = null) {
    if (!Number.isInteger(frame) || frame < 0) {
      throw new Error(`Invalid rollback frame "${frame}": expected a non-negative integer.`);
    }
    const entry = {
      frame,
      snapshot: cloneSnapshotBytes(snapshotBytes),
      hash: normalizeHash(hash),
      inputs: normalizeInputMap(inputs),
    };
    this._ring[this._slot(frame)] = entry;
    if (frame > this._latestFrame) {
      this._latestFrame = frame;
    }
    this._stats.recordedFrames += 1;
    this._pruneAuthoritativeInputs();
    return entry;
  }

  /** Return buffered `{ frame, snapshot, hash, inputs }` for `frame`, or `null` if evicted. */
  getFrame(frame) {
    if (!Number.isInteger(frame) || frame < 0) return null;
    const entry = this._ring[this._slot(frame)];
    return entry && entry.frame === frame ? entry : null;
  }

  /**
   * Record an authoritative input for `(frame, playerId)`.
   * Returns `true` if `frame <= latestFrame` (a rollback is needed to incorporate it).
   */
  setInput(frame, playerId, input) {
    if (!Number.isInteger(frame) || frame < 0) {
      throw new Error(`Invalid input frame "${frame}": expected a non-negative integer.`);
    }
    let map = this._authoritativeInputs.get(frame);
    if (!map) {
      map = new Map();
      this._authoritativeInputs.set(frame, map);
    }
    map.set(playerId, input);
    const entry = this.getFrame(frame);
    if (entry) {
      entry.inputs.set(playerId, input);
    }
    this._pruneAuthoritativeInputs();
    return frame <= this._latestFrame;
  }

  /** Return merged authoritative + recorded inputs for `frame`. */
  getInputs(frame) {
    const merged = new Map();
    const entry = this.getFrame(frame);
    if (entry) {
      for (const [k, v] of entry.inputs.entries()) {
        merged.set(k, v);
      }
    }
    const auth = this._authoritativeInputs.get(frame);
    if (auth) {
      for (const [k, v] of auth.entries()) {
        merged.set(k, v);
      }
    }
    return merged;
  }

  /** Compare a remote peer's state hash at `frame` against the local ring buffer. */
  compareHash(frame, remoteHash) {
    const normRemote = normalizeHash(remoteHash);
    const entry = this.getFrame(frame);
    if (!entry) {
      return {
        frame,
        known: false,
        match: false,
        localHash: null,
        remoteHash: normRemote,
      };
    }
    const match = hashesEqual(entry.hash, normRemote);
    if (!match) {
      this._stats.desyncs += 1;
    }
    return {
      frame,
      known: true,
      match,
      localHash: entry.hash,
      remoteHash: normRemote,
    };
  }

  /**
   * Restore the buffered snapshot at `targetFrame`, replay authoritative inputs across
   * `targetFrame..latestFrame`, and report resimulation convergence metrics.
   */
  rollbackTo(targetFrame, restoreFn, stepFn, applyInputFn = null, latestFrame = this._latestFrame) {
    if (!Number.isInteger(targetFrame) || targetFrame < 0) {
      throw new Error(`Invalid targetFrame "${targetFrame}".`);
    }
    const endFrame = latestFrame === undefined || latestFrame === null ? this._latestFrame : latestFrame;
    if (!Number.isInteger(endFrame) || endFrame < targetFrame) {
      throw new Error(`latestFrame (${endFrame}) must be an integer >= targetFrame (${targetFrame}).`);
    }
    if (typeof restoreFn !== 'function') {
      throw new Error('rollbackTo requires a restoreFn(snapshotBytes, frame) callback.');
    }
    if (typeof stepFn !== 'function') {
      throw new Error('rollbackTo requires a stepFn(frame, inputs) callback.');
    }
    const anchor = this.getFrame(targetFrame);
    if (!anchor) {
      throw new Error(`No snapshot buffered for frame ${targetFrame} (windowFrames=${this.windowFrames}).`);
    }

    const previousHash = this.getFrame(endFrame)?.hash ?? null;
    restoreFn(anchor.snapshot.slice(), targetFrame);

    let finalHash = anchor.hash;
    const resimulatedFrames = endFrame - targetFrame;
    for (let f = targetFrame; f < endFrame; f += 1) {
      const frameInputs = this.getInputs(f);
      if (typeof applyInputFn === 'function') {
        applyInputFn(frameInputs, f);
      }
      const stepOut = stepFn(f, frameInputs);
      const nextFrame = f + 1;
      let nextHash = null;
      let nextSnapshot = null;

      if (stepOut && typeof stepOut === 'object' && ('hash' in stepOut || 'snapshot' in stepOut)) {
        if (stepOut.hash !== undefined) nextHash = normalizeHash(stepOut.hash);
        if (stepOut.snapshot !== undefined && stepOut.snapshot !== null) {
          nextSnapshot = cloneSnapshotBytes(stepOut.snapshot);
        }
      } else if (typeof stepOut === 'bigint' || typeof stepOut === 'string') {
        nextHash = stepOut;
      }

      if (nextHash === null && this._hashFn) {
        nextHash = normalizeHash(this._hashFn(nextFrame));
      }

      if (nextSnapshot !== null) {
        const nextInputs = this.getInputs(nextFrame);
        this.recordFrame(nextFrame, nextSnapshot, nextHash, nextInputs);
      } else if (nextHash !== null) {
        const existing = this.getFrame(nextFrame);
        if (existing) {
          existing.hash = nextHash;
        }
      }
      if (nextHash !== null) {
        finalHash = nextHash;
      }
    }

    if (resimulatedFrames === 0 && this._hashFn) {
      finalHash = normalizeHash(this._hashFn(targetFrame));
    }

    const converged = previousHash !== null && finalHash !== null
      ? hashesEqual(previousHash, finalHash)
      : true;

    this._stats.rollbacks += 1;
    this._stats.totalResimulatedFrames += resimulatedFrames;

    return {
      targetFrame,
      latestFrame: endFrame,
      resimulatedFrames,
      previousHash,
      finalHash,
      converged,
    };
  }

  /**
   * Connect an optional BroadcastChannel for instant multi-tab deterministic sync.
   */
  connectChannel(roomName, handlers = {}) {
    const cleanRoom = String(roomName || '').trim();
    if (!cleanRoom) {
      throw new Error('connectChannel requires a non-empty roomName.');
    }
    const ChannelCtor = handlers.BroadcastChannel || globalThis.BroadcastChannel;
    if (typeof ChannelCtor !== 'function') {
      throw new Error('BroadcastChannel is unavailable in this environment.');
    }
    this.disconnectChannel();

    const channel = new ChannelCtor(`komyo-rollback:${cleanRoom}`);
    const onRemoteInput = handlers.onRemoteInput || this._handlers.onRemoteInput;
    const onRemoteHash = handlers.onRemoteHash || this._handlers.onRemoteHash;
    const onRemoteSnapshot = handlers.onRemoteSnapshot || this._handlers.onRemoteSnapshot;
    const onDesync = handlers.onDesync || this._handlers.onDesync;

    channel.onmessage = event => {
      const msg = event?.data;
      if (!msg || typeof msg !== 'object' || msg.peerId === this.peerId) return;
      if (msg.kind === 'input' && Number.isInteger(msg.frame)) {
        const needsRollback = this.setInput(msg.frame, msg.playerId ?? msg.peerId, msg.input);
        if (typeof onRemoteInput === 'function') {
          onRemoteInput({ ...msg, needsRollback });
        }
      } else if (msg.kind === 'hash' && Number.isInteger(msg.frame)) {
        const comparison = this.compareHash(msg.frame, msg.hash);
        if (typeof onRemoteHash === 'function') {
          onRemoteHash(comparison, msg);
        }
        if (comparison.known && !comparison.match && typeof onDesync === 'function') {
          onDesync(comparison, msg);
        }
      } else if (msg.kind === 'snapshot' && Number.isInteger(msg.frame)) {
        if (typeof onRemoteSnapshot === 'function') {
          onRemoteSnapshot(msg);
        }
      }
    };

    this._channel = channel;
    this._roomName = cleanRoom;
    return channel;
  }

  broadcastInput(frame, playerId, input) {
    if (!this._channel) return false;
    this._channel.postMessage({
      kind: 'input',
      peerId: this.peerId,
      frame,
      playerId,
      input,
    });
    return true;
  }

  broadcastHash(frame, hash) {
    if (!this._channel) return false;
    const wireHash = typeof hash === 'bigint' ? hash.toString() : normalizeHash(hash);
    this._channel.postMessage({
      kind: 'hash',
      peerId: this.peerId,
      frame,
      hash: wireHash,
    });
    return true;
  }

  broadcastSnapshot(frame, snapshotBytes, hash = null) {
    if (!this._channel) return false;
    const wireHash = typeof hash === 'bigint' ? hash.toString() : normalizeHash(hash);
    this._channel.postMessage({
      kind: 'snapshot',
      peerId: this.peerId,
      frame,
      hash: wireHash,
      snapshot: cloneSnapshotBytes(snapshotBytes),
    });
    return true;
  }

  disconnectChannel() {
    if (this._channel) {
      this._channel.onmessage = null;
      if (typeof this._channel.close === 'function') {
        this._channel.close();
      }
      this._channel = null;
      this._roomName = null;
    }
  }

  getStats() {
    let bufferedCount = 0;
    for (let i = 0; i < this._ring.length; i += 1) {
      if (this._ring[i] !== null) bufferedCount += 1;
    }
    return {
      ...this._stats,
      windowFrames: this.windowFrames,
      latestFrame: this._latestFrame,
      bufferedCount,
      roomName: this._roomName,
    };
  }

  clear() {
    this._ring.fill(null);
    this._authoritativeInputs.clear();
    this._latestFrame = -1;
  }

  dispose() {
    this.disconnectChannel();
    this.clear();
  }

  _pruneAuthoritativeInputs() {
    if (this._latestFrame < 0) return;
    const cutoff = this._latestFrame - this.windowFrames * 2;
    if (cutoff <= 0) return;
    for (const frame of this._authoritativeInputs.keys()) {
      if (frame < cutoff) {
        this._authoritativeInputs.delete(frame);
      }
    }
  }
}

// ---------------------------------------------------------------------------
// PortalSystem: Non-Euclidean 3D Portals & Momentum-Preserving Teleports
// ---------------------------------------------------------------------------

export class PortalSystem {
  constructor() {
    this._portals = new Map();
  }

  /**
   * Register or update a live non-Euclidean 3D portal pair.
   */
  addPortal(id, config) {
    const key = String(id || '').trim();
    if (!key) {
      throw new Error('PortalSystem.addPortal requires a non-empty portal id.');
    }
    if (!config || typeof config !== 'object') {
      throw new Error(`Portal "${key}" requires a configuration object.`);
    }
    const entryAt = assertVec3(config.entryAt, `portal.${key}.entryAt`);
    const exitAt = assertVec3(config.exitAt, `portal.${key}.exitAt`);
    const entryNormal = v3Norm(
      config.entryNormal ? assertVec3(config.entryNormal, `portal.${key}.entryNormal`) : [0, 0, 1],
      [0, 0, 1],
    );
    const entryUp = v3Norm(
      config.entryUp ? assertVec3(config.entryUp, `portal.${key}.entryUp`) : [0, 1, 0],
      [0, 1, 0],
    );
    const exitNormal = v3Norm(
      config.exitNormal ? assertVec3(config.exitNormal, `portal.${key}.exitNormal`) : [0, 0, 1],
      [0, 0, 1],
    );
    const exitUp = v3Norm(
      config.exitUp ? assertVec3(config.exitUp, `portal.${key}.exitUp`) : [0, 1, 0],
      [0, 1, 0],
    );

    const width = config.width ?? 2;
    const height = config.height ?? 3;
    if (typeof width !== 'number' || !Number.isFinite(width) || width <= 0) {
      throw new Error(`portal.${key}.width must be a finite positive number.`);
    }
    if (typeof height !== 'number' || !Number.isFinite(height) || height <= 0) {
      throw new Error(`portal.${key}.height must be a finite positive number.`);
    }

    const resolution = Math.max(16, Math.round(config.resolution ?? 512));
    const texId = config.texId ?? 0;
    const entryMat = buildPortalMatrix(entryAt, entryNormal, entryUp);
    const entryInv = mat4InvertRigid(entryMat);
    const exitMat = buildPortalMatrix(exitAt, exitNormal, exitUp);
    const exitInv = mat4InvertRigid(exitMat);

    // Core non-Euclidean portal map: exitMat * flipY180 * inv(entryMat).
    const portalMatrix = mat4Mul(exitMat, mat4Mul(FLIP_Y_180, entryInv));
    const reversePortalMatrix = mat4Mul(entryMat, mat4Mul(FLIP_Y_180, exitInv));

    const portal = {
      id: key,
      entryAt,
      entryNormal,
      entryUp,
      width,
      height,
      exitAt,
      exitNormal,
      exitUp,
      texId,
      resolution,
      fovDeg: config.fovDeg ?? null,
      near: config.near ?? null,
      far: config.far ?? null,
      aspect: config.aspect ?? null,
      enabled: config.enabled !== false,
      bidirectional: config.bidirectional === true,
      entryMat,
      entryInv,
      exitMat,
      exitInv,
      portalMatrix,
      reversePortalMatrix,
    };
    this._portals.set(key, portal);
    return portal;
  }

  removePortal(id) {
    return this._portals.delete(String(id));
  }

  getPortal(id) {
    return this._portals.get(String(id)) || null;
  }

  listPortals() {
    return [...this._portals.values()];
  }

  setPortalEnabled(id, enabled) {
    const portal = this._portals.get(String(id));
    if (!portal) return false;
    portal.enabled = Boolean(enabled);
    return true;
  }

  clear() {
    this._portals.clear();
  }

  /**
   * Compute the exact virtual exit camera matching `playerCam` across `portal`:
   * `virtualCamMat = exitMat * flipY180 * inv(entryMat) * camMat`.
   */
  computeVirtualCamera(idOrPortal, playerCam) {
    const portal = typeof idOrPortal === 'string' ? this._portals.get(idOrPortal) : idOrPortal;
    if (!portal) {
      throw new Error(`Unknown portal "${idOrPortal}".`);
    }
    const eye = assertVec3(playerCam.eye, 'camera.eye');
    const target = assertVec3(playerCam.target, 'camera.target');
    const upHint = playerCam.up ? assertVec3(playerCam.up, 'camera.up') : null;
    const camMat = buildCameraWorldMatrix(eye, target, upHint);

    const virtualMat = mat4Mul(portal.portalMatrix, camMat);
    const vEye = [virtualMat[12], virtualMat[13], virtualMat[14]];
    const vRight = v3Norm([virtualMat[0], virtualMat[1], virtualMat[2]], [1, 0, 0]);
    const vUp = v3Norm([virtualMat[4], virtualMat[5], virtualMat[6]], [0, 1, 0]);
    const vForward = v3Norm([-virtualMat[8], -virtualMat[9], -virtualMat[10]], [0, 0, -1]);

    const lookDist = Math.max(v3Len(v3Sub(target, eye)), 1);
    const vTarget = v3Add(vEye, v3Scale(vForward, lookDist));

    const fovDeg = portal.fovDeg ?? playerCam.fovDeg ?? 45;
    const near = portal.near ?? playerCam.near ?? 0.05;
    const far = portal.far ?? playerCam.far ?? 200;
    const aspect = portal.aspect ?? 1;
    const view19 = buildView19FromCameraMatrix(virtualMat, fovDeg, aspect, near, far);

    return {
      eye: vEye,
      target: vTarget,
      up: vUp,
      right: vRight,
      forward: vForward,
      fovDeg,
      near,
      far,
      aspect,
      matrix: virtualMat,
      view19,
    };
  }

  /**
   * Render every enabled portal's live virtual exit view into its target texture via
   * `stage.renderToTexture(texId, virtualCam, resolution, resolution)`.
   */
  update(stage, cameraOverride = null) {
    const playerCam = this._resolveCamera(stage, cameraOverride);
    const results = [];
    for (const portal of this._portals.values()) {
      if (!portal.enabled) continue;
      const virtualCam = this.computeVirtualCamera(portal, playerCam);
      if (stage && typeof stage.renderToTexture === 'function') {
        stage.renderToTexture(portal.texId, virtualCam, portal.resolution, portal.resolution);
      }
      results.push({
        id: portal.id,
        texId: portal.texId,
        resolution: portal.resolution,
        virtualCam,
      });
    }
    return results;
  }

  /**
   * Test whether the segment `prevPoint -> point` crosses any enabled portal aperture.
   * Returns `{ portalId, newPos, newDir, t, transform }` (plus `newVelocity` if passed),
   * or `null` when no portal was crossed.
   */
  checkTeleport(point, prevPoint, dirOrVelocity = null) {
    const curr = assertVec3(point, 'point');
    const prev = assertVec3(prevPoint, 'prevPoint');
    const moveDelta = v3Sub(curr, prev);
    const moveVec = dirOrVelocity ? assertVec3(dirOrVelocity, 'dirOrVelocity') : moveDelta;

    let best = null;
    for (const portal of this._portals.values()) {
      if (!portal.enabled) continue;
      const hitForward = this._testPortalSurface(
        portal.id,
        portal.entryInv,
        portal.portalMatrix,
        portal.width,
        portal.height,
        curr,
        prev,
        moveVec,
        dirOrVelocity !== null,
      );
      if (hitForward && (!best || hitForward.t < best.t)) {
        best = hitForward;
      }
      if (portal.bidirectional) {
        const hitReverse = this._testPortalSurface(
          portal.id,
          portal.exitInv,
          portal.reversePortalMatrix,
          portal.width,
          portal.height,
          curr,
          prev,
          moveVec,
          dirOrVelocity !== null,
        );
        if (hitReverse && (!best || hitReverse.t < best.t)) {
          best = hitReverse;
        }
      }
    }
    return best;
  }

  _testPortalSurface(portalId, invMat, xformMat, width, height, curr, prev, moveVec, hasVel) {
    const prevLocal = mat4TransformPoint(invMat, prev);
    const currLocal = mat4TransformPoint(invMat, curr);
    const z0 = prevLocal[2];
    const z1 = currLocal[2];
    if (!(z0 >= -EPS && z1 < 0 && z0 > z1)) {
      return null;
    }
    const t = Math.max(0, Math.min(1, z0 / (z0 - z1)));
    const hitX = prevLocal[0] + (currLocal[0] - prevLocal[0]) * t;
    const hitY = prevLocal[1] + (currLocal[1] - prevLocal[1]) * t;
    if (Math.abs(hitX) > width * 0.5 || Math.abs(hitY) > height * 0.5) {
      return null;
    }
    const newPos = mat4TransformPoint(xformMat, curr);
    const transformedVec = mat4TransformDir(xformMat, moveVec);
    const newDir = v3Norm(transformedVec, [0, 0, 1]);
    const result = {
      portalId,
      newPos,
      newDir,
      t,
      transform: new Float32Array(xformMat),
    };
    if (hasVel) {
      result.newVelocity = transformedVec;
    }
    return result;
  }

  _resolveCamera(stage, cameraOverride) {
    if (cameraOverride && Array.isArray(cameraOverride.eye) && Array.isArray(cameraOverride.target)) {
      return cameraOverride;
    }
    if (stage && typeof stage.getCamera === 'function') {
      const cam = stage.getCamera();
      if (cam && Array.isArray(cam.eye) && Array.isArray(cam.target)) return cam;
    }
    if (stage?._camera && Array.isArray(stage._camera.eye) && Array.isArray(stage._camera.target)) {
      return stage._camera;
    }
    if (stage && typeof stage.inspect === 'function') {
      const cam = stage.inspect()?.camera;
      if (cam && Array.isArray(cam.eye) && Array.isArray(cam.target)) return cam;
    }
    return {
      eye: [0, 1.5, 4],
      target: [0, 0, 0],
      up: [0, 1, 0],
      fovDeg: 45,
      near: 0.05,
      far: 200,
    };
  }
}

// ---------------------------------------------------------------------------
// StateMachine: Declarative Entity States, Spring Tweens & Event Rules
// ---------------------------------------------------------------------------

function clamp01(v) {
  return Math.max(0, Math.min(1, v));
}

function linearToSrgbChannel(c) {
  const x = Math.max(0, c);
  return x <= 0.0031308 ? 12.92 * x : 1.055 * Math.pow(x, 1 / 2.4) - 0.055;
}

function parseSrgbColorRgba(input) {
  if (typeof input === 'string') {
    const raw = input.trim();
    const m = /^#([0-9a-fA-F]{3}|[0-9a-fA-F]{4}|[0-9a-fA-F]{6}|[0-9a-fA-F]{8})$/.exec(raw);
    if (!m) {
      throw new Error(`Invalid hex color "${input}".`);
    }
    const hex = m[1];
    if (hex.length === 3 || hex.length === 4) {
      return [
        parseInt(hex[0] + hex[0], 16) / 255,
        parseInt(hex[1] + hex[1], 16) / 255,
        parseInt(hex[2] + hex[2], 16) / 255,
        hex.length === 4 ? parseInt(hex[3] + hex[3], 16) / 255 : 1,
      ];
    }
    return [
      parseInt(hex.slice(0, 2), 16) / 255,
      parseInt(hex.slice(2, 4), 16) / 255,
      parseInt(hex.slice(4, 6), 16) / 255,
      hex.length === 8 ? parseInt(hex.slice(6, 8), 16) / 255 : 1,
    ];
  }
  if (typeof input === 'number' && Number.isInteger(input) && input >= 0 && input <= 0xffffff) {
    return [
      ((input >> 16) & 0xff) / 255,
      ((input >> 8) & 0xff) / 255,
      (input & 0xff) / 255,
      1,
    ];
  }
  if (Array.isArray(input) && (input.length === 3 || input.length === 4)) {
    const scale = (input[0] > 1 || input[1] > 1 || input[2] > 1) ? 1 / 255 : 1;
    let a = input.length === 4 ? input[3] : 1;
    if (a > 1 && scale !== 1) a *= scale;
    return [
      clamp01(input[0] * scale),
      clamp01(input[1] * scale),
      clamp01(input[2] * scale),
      clamp01(a),
    ];
  }
  throw new Error('Color must be "#hex", 0xrrggbb, or [r, g, b, a?].');
}

function parseColorRgb(input) {
  if (Array.isArray(input) && input.length >= 3) {
    return [input[0], input[1], input[2]];
  }
  const rgba = parseSrgbColorRgba(input);
  return [rgba[0], rgba[1], rgba[2]];
}

function normalizeScale3(scale) {
  if (typeof scale === 'number' && Number.isFinite(scale) && scale > 0) {
    return [scale, scale, scale];
  }
  if (Array.isArray(scale) && scale.length === 3 && scale.every(n => typeof n === 'number' && Number.isFinite(n) && n > 0)) {
    return [scale[0], scale[1], scale[2]];
  }
  throw new Error('State scale must be a positive finite number or [sx, sy, sz].');
}

const COLOR_RGBA_KEYS = new Set(['color', 'base_color']);
const COLOR_RGB_KEYS = new Set(['emissive', 'sheen_color', 'sheenColor', 'specular_color', 'specularColor', 'attenuation_color', 'attenuationColor']);
const UNIT_SCALAR_KEYS = new Set([
  'opacity', 'metallic', 'roughness', 'clearcoat', 'clearcoatRoughness', 'clearcoat_roughness',
  'transmission', 'iridescence', 'sheenRoughness', 'sheen_roughness', 'occlusionStrength',
  'occlusion_strength', 'anisotropy', 'specularIntensity', 'specular_intensity',
]);
const NONNEG_SCALAR_KEYS = new Set([
  'emissiveIntensity', 'ior', 'thickness', 'attenuationDistance', 'attenuation_distance',
  'stylizedParam', 'stylized_param', 'normalScale', 'normal_scale', 'anisotropyRotation',
  'anisotropy_rotation',
]);

function normalizeMaterialState(mat) {
  if (!mat || typeof mat !== 'object') return null;
  const out = {};
  for (const [key, val] of Object.entries(mat)) {
    if (val === undefined) continue;
    if (COLOR_RGBA_KEYS.has(key)) {
      out[key] = key === 'base_color' && Array.isArray(val)
        ? [val[0], val[1], val[2], val.length >= 4 ? val[3] : 1]
        : parseSrgbColorRgba(val);
    } else if (COLOR_RGB_KEYS.has(key)) {
      out[key] = parseColorRgb(val);
    } else if (typeof val === 'number' && Number.isFinite(val)) {
      out[key] = val;
    } else {
      out[key] = Array.isArray(val) ? [...val] : val;
    }
  }
  return out;
}

function cloneMaterialValues(mat) {
  if (!mat) return null;
  const out = {};
  for (const [k, v] of Object.entries(mat)) {
    out[k] = Array.isArray(v) ? [...v] : v;
  }
  return out;
}

function solveCubicBezier(x, x1, y1, x2, y2) {
  const clamped = clamp01(x);
  if (clamped === 0 || clamped === 1) return clamped;
  const sampleX = t => (((3 * x1 - 3 * x2 + 1) * t + (3 * x2 - 6 * x1)) * t + 3 * x1) * t;
  const sampleDX = t => ((9 * x1 - 9 * x2 + 3) * t + (6 * x2 - 12 * x1)) * t + 3 * x1;
  const sampleY = t => (((3 * y1 - 3 * y2 + 1) * t + (3 * y2 - 6 * y1)) * t + 3 * y1) * t;

  let t = clamped;
  for (let i = 0; i < 6; i += 1) {
    const err = sampleX(t) - clamped;
    if (Math.abs(err) < 1e-6) return sampleY(t);
    const d = sampleDX(t);
    if (Math.abs(d) < 1e-6) break;
    t -= err / d;
  }
  let lo = 0;
  let hi = 1;
  t = clamped;
  for (let i = 0; i < 16; i += 1) {
    const cur = sampleX(t);
    if (Math.abs(cur - clamped) < 1e-6) break;
    if (cur < clamped) lo = t;
    else hi = t;
    t = 0.5 * (lo + hi);
  }
  return sampleY(t);
}

/**
 * Normalized analytical damped-spring curve: `f(0) = 0`, `f'(0) = 0`, smooth underdamped
 * overshoot during transit, and exact `f(1) = 1` arrival.
 */
function evalSpringNormalized(u, stiffness = 220, damping = 18, mass = 1) {
  const t = clamp01(u);
  if (t === 0 || t === 1) return t;
  const k = Math.max(1, stiffness);
  const m = Math.max(0.05, mass);
  const c = Math.max(0.5, damping);
  const zeta = Math.min(0.95, Math.max(0.15, c / (2 * Math.sqrt(k * m))));
  const cycles = 1.15;
  const wd = cycles * 2 * Math.PI;
  const sqrtTerm = Math.sqrt(Math.max(1e-4, 1 - zeta * zeta));
  const wn = wd / sqrtTerm;

  const evalRaw = s => {
    const decay = Math.exp(-zeta * wn * s);
    return 1 - decay * (Math.cos(wd * s) + (zeta / sqrtTerm) * Math.sin(wd * s));
  };
  const endResidual = 1 - evalRaw(1);
  return evalRaw(t) + endResidual * (t * t * (3 - 2 * t));
}

function evalEasing(u, easing, springParams = null) {
  const t = clamp01(u);
  if (typeof easing === 'function') {
    return easing(t);
  }
  if (Array.isArray(easing) && easing.length === 4) {
    return solveCubicBezier(t, easing[0], easing[1], easing[2], easing[3]);
  }
  switch (easing) {
    case 'linear':
      return t;
    case 'easeInCubic':
      return t * t * t;
    case 'easeOutCubic': {
      const inv = 1 - t;
      return 1 - inv * inv * inv;
    }
    case 'easeInOutCubic':
      return t < 0.5 ? 4 * t * t * t : 1 - Math.pow(-2 * t + 2, 3) * 0.5;
    case 'easeOutQuart': {
      const inv = 1 - t;
      return 1 - inv * inv * inv * inv;
    }
    case 'cubicBezier':
      return solveCubicBezier(t, 0.22, 1, 0.36, 1);
    case 'spring':
    default:
      return evalSpringNormalized(
        t,
        springParams?.stiffness ?? 220,
        springParams?.damping ?? 18,
        springParams?.mass ?? 1,
      );
  }
}

function lerp3(a, b, e) {
  return [
    a[0] + (b[0] - a[0]) * e,
    a[1] + (b[1] - a[1]) * e,
    a[2] + (b[2] - a[2]) * e,
  ];
}

function defaultMaterialProp(key) {
  if (key === 'color' || key === 'base_color') return [1, 1, 1, 1];
  if (key === 'emissive') return [0, 0, 0];
  if (COLOR_RGB_KEYS.has(key)) return [1, 1, 1];
  if (key === 'opacity' || key === 'normalScale' || key === 'normal_scale' || key === 'occlusionStrength' || key === 'occlusion_strength') return 1;
  if (key === 'roughness') return 0.5;
  if (key === 'ior') return 1.5;
  return 0;
}

export class StateMachine {
  constructor(stage = null) {
    this._stage = null;
    this._states = new Map();
    this._currentState = new Map();
    this._live = new Map();
    this._transitions = new Map();
    this._rules = [];
    this._boundEvents = new Map();
    if (stage) {
      this.bind(stage);
    }
  }

  /** Bind a Stage instance so `when(...)` rules attach to `stage.on(...)` automatically. */
  bind(stage) {
    if (!stage || stage === this._stage) return this;
    this._unbindAllEvents();
    this._stage = stage;
    for (const rule of this._rules) {
      this._ensureEventBound(rule.eventName);
    }
    return this;
  }

  /**
   * Declare a named visual/transform state for `entityId`.
   * Accepts `{ at?, rot?, rotDeg?, scale?, material? }`.
   */
  defineState(entityId, stateName, spec = {}) {
    const id = String(entityId || '').trim();
    const name = String(stateName || '').trim();
    if (!id || !name) {
      throw new Error('defineState requires non-empty entityId and stateName.');
    }
    const state = {};
    if (spec.at !== undefined) {
      state.at = assertVec3(spec.at, `state.${id}.${name}.at`);
    }
    const rawRot = spec.rot ?? spec.rotDeg ?? spec.rot_deg;
    if (rawRot !== undefined) {
      state.rot = assertVec3(rawRot, `state.${id}.${name}.rot`);
    }
    if (spec.scale !== undefined) {
      state.scale = normalizeScale3(spec.scale);
    }
    if (spec.material !== undefined) {
      state.material = normalizeMaterialState(spec.material);
    }

    let entityStates = this._states.get(id);
    if (!entityStates) {
      entityStates = new Map();
      this._states.set(id, entityStates);
    }
    entityStates.set(name, state);
    return this;
  }

  getState(entityId, stateName) {
    return this._states.get(String(entityId))?.get(String(stateName)) || null;
  }

  getCurrentState(entityId) {
    return this._currentState.get(String(entityId)) || null;
  }

  listStates(entityId) {
    const map = this._states.get(String(entityId));
    return map ? [...map.keys()] : [];
  }

  hasActiveTransitions() {
    return this._transitions.size > 0;
  }

  cancelTransition(entityId) {
    return this._transitions.delete(String(entityId));
  }

  /** Immediately jump `entityId` to `stateName` with zero duration. */
  setState(entityId, stateName, stage = this._stage) {
    return this.transitionTo(entityId, stateName, { duration: 0, easing: 'linear', stage });
  }

  /**
   * Begin a smooth transition on `entityId` toward the declared `stateName`.
   */
  transitionTo(entityId, stateName, options = {}) {
    const id = String(entityId || '').trim();
    const name = String(stateName || '').trim();
    const target = this._states.get(id)?.get(name);
    if (!target) {
      throw new Error(`State "${name}" is not defined for entity "${id}".`);
    }
    const duration = options.duration ?? 0.35;
    if (typeof duration !== 'number' || !Number.isFinite(duration) || duration < 0) {
      throw new Error(`Transition duration must be a finite non-negative number (got ${duration}).`);
    }
    const delay = Math.max(0, options.delay ?? 0);
    const easing = options.easing ?? 'spring';
    const activeStage = options.stage || this._stage;
    const fromState = this._currentState.get(id) || null;
    const from = this._captureOrigin(id, target, activeStage);

    const transition = {
      entityId: id,
      fromState,
      toState: name,
      duration,
      delay,
      easing,
      springParams: {
        stiffness: options.stiffness ?? 220,
        damping: options.damping ?? 18,
        mass: options.mass ?? 1,
      },
      from,
      to: target,
      elapsed: 0,
      done: false,
      onComplete: typeof options.onComplete === 'function' ? options.onComplete : null,
    };

    if (duration === 0 && delay === 0) {
      this._applyInterpolated(transition, 1, activeStage);
      transition.done = true;
      this._transitions.delete(id);
      this._currentState.set(id, name);
      if (transition.onComplete) {
        transition.onComplete({ entityId: id, state: name });
      }
      return transition;
    }

    this._transitions.set(id, transition);
    return transition;
  }

  /**
   * Advance all active transitions by `dt` seconds and push updated transforms and
   * material patches to `stage`. Returns the number of still-active transitions.
   */
  step(dt, stage = this._stage) {
    const activeStage = stage || this._stage;
    if (activeStage && !this._stage) {
      this.bind(activeStage);
    }
    if (typeof dt !== 'number' || !Number.isFinite(dt) || dt <= 0) {
      return this._transitions.size;
    }

    const completed = [];
    for (const tr of this._transitions.values()) {
      tr.elapsed += dt;
      if (tr.elapsed < tr.delay) {
        continue;
      }
      const activeElapsed = tr.elapsed - tr.delay;
      const u = tr.duration > 0 ? clamp01(activeElapsed / tr.duration) : 1;
      const factor = u >= 1 ? 1 : evalEasing(u, tr.easing, tr.springParams);
      this._applyInterpolated(tr, factor, activeStage);
      if (u >= 1) {
        tr.done = true;
        completed.push(tr);
      }
    }

    for (const tr of completed) {
      this._transitions.delete(tr.entityId);
      this._currentState.set(tr.entityId, tr.toState);
      if (tr.onComplete) {
        tr.onComplete({ entityId: tr.entityId, state: tr.toState });
      }
    }
    return this._transitions.size;
  }

  /**
   * Wire a `stage.on(eventName, ...)` interactive trigger for `entityId` (or `'*'` for any).
   *
   * `handlerOrTransition` may be:
   * - a target state name string (`'hover'`),
   * - an array of state names to toggle (`['closed', 'open']`),
   * - a callback `(event, ctx) => void`, or
   * - a declarative rule object `{ to?, state?, toggle?, target?, duration?, easing?, audio?, sound?, callback? }`.
   */
  when(entityId, eventName, handlerOrTransition, stageOverride = null) {
    let matchEntity = entityId;
    let evName = eventName;
    let action = handlerOrTransition;
    let targetStage = stageOverride;

    // Support 2-arg global form `when(eventName, handlerOrTransition)` cleanly.
    if (
      handlerOrTransition === undefined &&
      (typeof eventName === 'function' || (typeof eventName === 'object' && eventName !== null))
    ) {
      matchEntity = '*';
      evName = entityId;
      action = eventName;
      targetStage = null;
    }

    const cleanEvent = String(evName || '').trim().toLowerCase();
    if (!cleanEvent) {
      throw new Error('StateMachine.when requires a non-empty eventName.');
    }
    if (action === undefined || action === null) {
      throw new Error('StateMachine.when requires a handler function, state name, or rule object.');
    }
    if (targetStage && !this._stage) {
      this.bind(targetStage);
    }

    const rule = {
      entityId: matchEntity === null || matchEntity === undefined ? '*' : String(matchEntity),
      eventName: cleanEvent,
      action,
      toggleIndex: -1,
      stageOverride: targetStage,
    };
    this._rules.push(rule);
    this._ensureEventBound(cleanEvent);

    return () => {
      const idx = this._rules.indexOf(rule);
      if (idx >= 0) this._rules.splice(idx, 1);
      const stillUsed = this._rules.some(r => r.eventName === cleanEvent);
      if (!stillUsed && this._stage && this._boundEvents.has(cleanEvent)) {
        const fn = this._boundEvents.get(cleanEvent);
        if (typeof this._stage.off === 'function') {
          this._stage.off(cleanEvent, fn);
        }
        this._boundEvents.delete(cleanEvent);
      }
    };
  }

  dispose() {
    this._unbindAllEvents();
    this._rules.length = 0;
    this._transitions.clear();
  }

  _ensureEventBound(eventName) {
    if (!this._stage || typeof this._stage.on !== 'function' || this._boundEvents.has(eventName)) {
      return;
    }
    const listener = event => {
      this._dispatchEvent(eventName, event);
    };
    this._boundEvents.set(eventName, listener);
    this._stage.on(eventName, listener);
  }

  _unbindAllEvents() {
    if (this._stage && typeof this._stage.off === 'function') {
      for (const [ev, fn] of this._boundEvents.entries()) {
        this._stage.off(ev, fn);
      }
    }
    this._boundEvents.clear();
  }

  _dispatchEvent(eventName, event) {
    const evEntity = event?.entity ?? null;
    const snapshot = [...this._rules];
    for (const rule of snapshot) {
      if (rule.eventName !== eventName) continue;
      if (rule.entityId !== '*' && rule.entityId !== evEntity) continue;
      const activeStage = rule.stageOverride || this._stage;
      const resolvedId = rule.entityId !== '*' ? rule.entityId : evEntity;
      this._executeRule(rule, resolvedId, event, activeStage);
    }
  }

  _executeRule(rule, resolvedId, event, activeStage) {
    const action = rule.action;
    if (typeof action === 'function') {
      action(event, { entityId: resolvedId, machine: this, stage: activeStage });
      return;
    }
    if (typeof action === 'string') {
      if (resolvedId) {
        this.transitionTo(resolvedId, action, { stage: activeStage });
      }
      return;
    }
    if (Array.isArray(action) && action.length > 0) {
      if (!resolvedId) return;
      const current = this._currentState.get(resolvedId);
      const curIdx = current ? action.indexOf(current) : rule.toggleIndex;
      const nextIdx = (curIdx + 1) % action.length;
      rule.toggleIndex = nextIdx;
      this.transitionTo(resolvedId, action[nextIdx], { stage: activeStage });
      return;
    }
    if (typeof action === 'object' && action !== null) {
      const targetId = action.target || resolvedId;
      const audioSpec = action.audio ?? action.sound ?? null;
      if (audioSpec && activeStage?.audio) {
        if (typeof audioSpec === 'string') {
          activeStage.audio.playImpact?.(audioSpec, 0.85);
        } else if (typeof audioSpec === 'object') {
          const soundId = audioSpec.id || targetId || 'trigger';
          if (audioSpec.freqHz !== undefined && typeof activeStage.audio.playTone === 'function') {
            activeStage.audio.playTone(soundId, audioSpec.freqHz, audioSpec.durationSec ?? 0.2, audioSpec.type);
          } else if (typeof activeStage.audio.playImpact === 'function') {
            activeStage.audio.playImpact(soundId, audioSpec.intensity ?? 0.85, audioSpec.pitchHz);
          }
        }
      }

      const opts = {
        duration: action.duration,
        easing: action.easing,
        stiffness: action.stiffness,
        damping: action.damping,
        mass: action.mass,
        delay: action.delay,
        onComplete: action.onComplete,
        stage: activeStage,
      };
      if (Array.isArray(action.toggle) && action.toggle.length > 0 && targetId) {
        const current = this._currentState.get(targetId);
        const curIdx = current ? action.toggle.indexOf(current) : rule.toggleIndex;
        const nextIdx = (curIdx + 1) % action.toggle.length;
        rule.toggleIndex = nextIdx;
        this.transitionTo(targetId, action.toggle[nextIdx], opts);
      } else {
        const nextState = action.to ?? action.state ?? action.transition;
        if (typeof nextState === 'string' && targetId) {
          this.transitionTo(targetId, nextState, opts);
        }
      }
      const cb = action.callback ?? action.onTrigger ?? action.handler;
      if (typeof cb === 'function') {
        cb(event, { entityId: targetId, machine: this, stage: activeStage });
      }
    }
  }

  _captureOrigin(entityId, target, stage) {
    const live = this._live.get(entityId);
    const stageEnt = stage?._byId?.get?.(entityId) || null;
    const from = {};

    if (target.at !== undefined) {
      if (live?.at) from.at = [...live.at];
      else if (Array.isArray(stageEnt?.at)) from.at = [...stageEnt.at];
      else from.at = [0, 0, 0];
    }
    if (target.rot !== undefined) {
      if (live?.rot) from.rot = [...live.rot];
      else if (Array.isArray(stageEnt?.rotDeg)) from.rot = [...stageEnt.rotDeg];
      else from.rot = [0, 0, 0];
    }
    if (target.scale !== undefined) {
      if (live?.scale) from.scale = [...live.scale];
      else if (Array.isArray(stageEnt?.scale)) from.scale = [...stageEnt.scale];
      else if (typeof stageEnt?.scale === 'number') from.scale = [stageEnt.scale, stageEnt.scale, stageEnt.scale];
      else from.scale = [1, 1, 1];
    }
    if (target.material !== undefined) {
      from.material = {};
      const liveMat = live?.material || null;
      const entMat = stageEnt?.material || null;
      for (const key of Object.keys(target.material)) {
        if (liveMat && liveMat[key] !== undefined) {
          from.material[key] = Array.isArray(liveMat[key]) ? [...liveMat[key]] : liveMat[key];
        } else if (key === 'color' && Array.isArray(entMat?.base_color)) {
          const bc = entMat.base_color;
          from.material.color = [
            clamp01(linearToSrgbChannel(bc[0])),
            clamp01(linearToSrgbChannel(bc[1])),
            clamp01(linearToSrgbChannel(bc[2])),
            clamp01(bc[3] ?? 1),
          ];
        } else if (entMat && entMat[key] !== undefined) {
          from.material[key] = Array.isArray(entMat[key]) ? [...entMat[key]] : entMat[key];
        } else {
          const def = defaultMaterialProp(key);
          from.material[key] = Array.isArray(def) ? [...def] : def;
        }
      }
    }
    return from;
  }

  _applyInterpolated(tr, factor, stage) {
    const current = this._live.get(tr.entityId) || {};
    const movePatch = {};
    let hasMove = false;

    if (tr.to.at !== undefined) {
      const nextAt = lerp3(tr.from.at, tr.to.at, factor);
      current.at = nextAt;
      movePatch.at = nextAt;
      hasMove = true;
    }
    if (tr.to.rot !== undefined) {
      const nextRot = lerp3(tr.from.rot, tr.to.rot, factor);
      current.rot = nextRot;
      movePatch.rotDeg = nextRot;
      hasMove = true;
    }
    if (tr.to.scale !== undefined) {
      const rawScale = lerp3(tr.from.scale, tr.to.scale, factor);
      const nextScale = [
        Math.max(1e-4, rawScale[0]),
        Math.max(1e-4, rawScale[1]),
        Math.max(1e-4, rawScale[2]),
      ];
      current.scale = nextScale;
      movePatch.scale = nextScale;
      hasMove = true;
    }

    let matPatch = null;
    if (tr.to.material !== undefined) {
      matPatch = {};
      if (!current.material) current.material = {};
      for (const [key, toVal] of Object.entries(tr.to.material)) {
        const fromVal = tr.from.material?.[key];
        if (COLOR_RGBA_KEYS.has(key) && Array.isArray(toVal) && Array.isArray(fromVal)) {
          const interp = [
            clamp01(fromVal[0] + (toVal[0] - fromVal[0]) * factor),
            clamp01(fromVal[1] + (toVal[1] - fromVal[1]) * factor),
            clamp01(fromVal[2] + (toVal[2] - fromVal[2]) * factor),
            clamp01(fromVal[3] + (toVal[3] - fromVal[3]) * factor),
          ];
          current.material[key] = interp;
          matPatch[key] = interp;
        } else if (COLOR_RGB_KEYS.has(key) && Array.isArray(toVal) && Array.isArray(fromVal)) {
          const clampHi = key === 'emissive' ? Infinity : 1;
          const interp = [
            Math.max(0, Math.min(clampHi, fromVal[0] + (toVal[0] - fromVal[0]) * factor)),
            Math.max(0, Math.min(clampHi, fromVal[1] + (toVal[1] - fromVal[1]) * factor)),
            Math.max(0, Math.min(clampHi, fromVal[2] + (toVal[2] - fromVal[2]) * factor)),
          ];
          current.material[key] = interp;
          matPatch[key] = interp;
        } else if (typeof toVal === 'number' && typeof fromVal === 'number') {
          let val = fromVal + (toVal - fromVal) * factor;
          if (UNIT_SCALAR_KEYS.has(key)) val = clamp01(val);
          else if (NONNEG_SCALAR_KEYS.has(key)) val = Math.max(0, val);
          current.material[key] = val;
          matPatch[key] = val;
        } else if (factor >= 0.5) {
          current.material[key] = Array.isArray(toVal) ? [...toVal] : toVal;
          matPatch[key] = current.material[key];
        }
      }
      current.material = cloneMaterialValues(current.material);
    }

    this._live.set(tr.entityId, current);

    if (hasMove && stage && typeof stage.move === 'function') {
      stage.move(tr.entityId, movePatch);
    }
    if (matPatch && Object.keys(matPatch).length > 0 && stage) {
      if (typeof stage.setMaterial === 'function') {
        stage.setMaterial(tr.entityId, matPatch);
      } else if (typeof stage.material === 'function') {
        stage.material(tr.entityId, matPatch);
      }
    }
  }
}
