/**
 * Zero-dependency WebAudio 3D HRTF Spatial Audio & Multi-Bus Mixer for Komyo.
 * Lazy AudioContext initialization with deterministic headless mock mode when
 * AudioContext is unavailable or autoplay-suspended.
 */

const BUS_NAMES = Object.freeze(['master', 'sfx', 'music', 'ambience']);

function clampFinite(v, lo, hi, fallback) {
  if (typeof v !== 'number' || !Number.isFinite(v)) return fallback;
  return Math.max(lo, Math.min(hi, v));
}

function normalizeVec3(v, fallback) {
  if (!Array.isArray(v) || v.length !== 3 || !v.every(n => typeof n === 'number' && Number.isFinite(n))) {
    return [fallback[0], fallback[1], fallback[2]];
  }
  return [v[0], v[1], v[2]];
}

function unitVec3(v, fallback) {
  const len = Math.hypot(v[0], v[1], v[2]);
  if (!Number.isFinite(len) || len < 1e-6) return [fallback[0], fallback[1], fallback[2]];
  return [v[0] / len, v[1] / len, v[2] / len];
}

function cross3(a, b) {
  return [
    a[1] * b[2] - a[2] * b[1],
    a[2] * b[0] - a[0] * b[2],
    a[0] * b[1] - a[1] * b[0],
  ];
}

function applyAudioParam(param, value, ctx) {
  if (!param) return;
  try {
    if (ctx && typeof param.setValueAtTime === 'function') {
      param.setValueAtTime(value, ctx.currentTime);
    } else {
      param.value = value;
    }
  } catch {
    try { param.value = value; } catch { /* ignore */ }
  }
}

export class StageAudio {
  constructor(options = {}) {
    this._forceMock = Boolean(options.mock);
    this._ctx = null;
    this._disposed = false;
    this._playCount = 0;
    this._noiseBuffer = null;

    this._buses = new Map();
    for (const name of BUS_NAMES) {
      this._buses.set(name, {
        name,
        gain: 1.0,
        muted: false,
        node: null,
      });
    }

    this._listener = {
      position: [0, 0, 0],
      forward: [0, 0, -1],
      up: [0, 1, 0],
    };

    this._sources = new Map();
  }

  _ensureContext() {
    if (this._disposed || this._forceMock) return null;
    if (this._ctx) return this._ctx;
    const Ctor = globalThis.AudioContext || globalThis.webkitAudioContext;
    if (typeof Ctor !== 'function') return null;
    try {
      const ctx = new Ctor();
      this._ctx = ctx;

      const master = this._buses.get('master');
      master.node = ctx.createGain();
      master.node.gain.value = master.muted ? 0 : master.gain;
      master.node.connect(ctx.destination);

      for (const name of BUS_NAMES) {
        if (name === 'master') continue;
        const bus = this._buses.get(name);
        bus.node = ctx.createGain();
        bus.node.gain.value = bus.muted ? 0 : bus.gain;
        bus.node.connect(master.node);
      }

      this._applyListenerToContext();
      for (const src of this._sources.values()) {
        this._materializeSourceNodes(src);
      }
      return ctx;
    } catch {
      this._ctx = null;
      return null;
    }
  }

  _applyListenerToContext() {
    const ctx = this._ctx;
    if (!ctx || !ctx.listener) return;
    const listener = ctx.listener;
    const p = this._listener.position;
    const f = this._listener.forward;
    const u = this._listener.up;
    if (listener.positionX && listener.forwardX && listener.upX) {
      applyAudioParam(listener.positionX, p[0], ctx);
      applyAudioParam(listener.positionY, p[1], ctx);
      applyAudioParam(listener.positionZ, p[2], ctx);
      applyAudioParam(listener.forwardX, f[0], ctx);
      applyAudioParam(listener.forwardY, f[1], ctx);
      applyAudioParam(listener.forwardZ, f[2], ctx);
      applyAudioParam(listener.upX, u[0], ctx);
      applyAudioParam(listener.upY, u[1], ctx);
      applyAudioParam(listener.upZ, u[2], ctx);
    } else {
      try {
        if (typeof listener.setPosition === 'function') {
          listener.setPosition(p[0], p[1], p[2]);
        }
        if (typeof listener.setOrientation === 'function') {
          listener.setOrientation(f[0], f[1], f[2], u[0], u[1], u[2]);
        }
      } catch { /* ignore */ }
    }
  }

  _materializeSourceNodes(src) {
    const ctx = this._ctx;
    if (!ctx || src.panner) return;
    try {
      const panner = ctx.createPanner();
      panner.panningModel = src.panningModel;
      panner.distanceModel = src.distanceModel;
      panner.refDistance = src.refDistance;
      panner.maxDistance = src.maxDistance;
      panner.rolloffFactor = src.rolloffFactor;
      panner.coneInnerAngle = src.coneInnerAngle;
      panner.coneOuterAngle = src.coneOuterAngle;
      panner.coneOuterGain = src.coneOuterGain;

      const gainNode = ctx.createGain();
      gainNode.gain.value = src.gain;
      gainNode.connect(panner);

      const busRec = this._buses.get(src.bus) || this._buses.get('sfx');
      panner.connect(busRec.node || ctx.destination);

      src.panner = panner;
      src.gainNode = gainNode;
      this._applySourcePositionToNode(src);
    } catch {
      src.panner = null;
      src.gainNode = null;
    }
  }

  _applySourcePositionToNode(src) {
    const ctx = this._ctx;
    const panner = src.panner;
    if (!ctx || !panner) return;
    const p = src.position;
    if (panner.positionX) {
      applyAudioParam(panner.positionX, p[0], ctx);
      applyAudioParam(panner.positionY, p[1], ctx);
      applyAudioParam(panner.positionZ, p[2], ctx);
    } else if (typeof panner.setPosition === 'function') {
      try { panner.setPosition(p[0], p[1], p[2]); } catch { /* ignore */ }
    }
  }

  _getNoiseBuffer(ctx) {
    if (this._noiseBuffer && this._noiseBuffer.sampleRate === ctx.sampleRate) {
      return this._noiseBuffer;
    }
    const len = Math.max(1, Math.floor(ctx.sampleRate * 0.25));
    const buf = ctx.createBuffer(1, len, ctx.sampleRate);
    const ch = buf.getChannelData(0);
    let s = 0x13579bdf;
    for (let i = 0; i < len; i++) {
      s = (Math.imul(s, 1664525) + 1013904223) >>> 0;
      ch[i] = ((s / 4294967296) * 2 - 1) * Math.exp((-i / len) * 6.0);
    }
    this._noiseBuffer = buf;
    return buf;
  }

  _resolveBus(bus) {
    const key = String(bus || 'sfx').trim().toLowerCase();
    if (!this._buses.has(key)) {
      throw new Error(`Unknown audio bus "${bus}". Valid buses: ${BUS_NAMES.join(', ')}.`);
    }
    return key;
  }

  setBusGain(bus, gain) {
    const key = this._resolveBus(bus);
    const val = clampFinite(gain, 0, 4, null);
    if (val === null) {
      throw new Error(`Invalid gain for bus "${key}": expected finite number in [0, 4].`);
    }
    const rec = this._buses.get(key);
    rec.gain = val;
    if (rec.node && this._ctx) {
      applyAudioParam(rec.node.gain, rec.muted ? 0 : rec.gain, this._ctx);
    }
    return this;
  }

  getBusGain(bus) {
    const key = this._resolveBus(bus);
    return this._buses.get(key).gain;
  }

  muteBus(bus, muted = true) {
    const key = this._resolveBus(bus);
    const rec = this._buses.get(key);
    rec.muted = Boolean(muted);
    if (rec.node && this._ctx) {
      applyAudioParam(rec.node.gain, rec.muted ? 0 : rec.gain, this._ctx);
    }
    return this;
  }

  syncListener(eye, target, up = [0, 1, 0]) {
    const pos = normalizeVec3(eye, [0, 0, 0]);
    const tgt = normalizeVec3(target, [0, 0, -1]);
    const rawFwd = [tgt[0] - pos[0], tgt[1] - pos[1], tgt[2] - pos[2]];
    const forward = unitVec3(rawFwd, [0, 0, -1]);
    const rawUp = normalizeVec3(up, [0, 1, 0]);
    let right = cross3(forward, rawUp);
    if (Math.hypot(right[0], right[1], right[2]) < 1e-5) {
      const alt = Math.abs(forward[1]) > 0.9 ? [0, 0, -1] : [0, 1, 0];
      right = cross3(forward, alt);
    }
    right = unitVec3(right, [1, 0, 0]);
    const orthoUp = unitVec3(cross3(right, forward), [0, 1, 0]);

    this._listener.position = pos;
    this._listener.forward = forward;
    this._listener.up = orthoUp;
    this._applyListenerToContext();
    return this;
  }

  attachSource(id, entityId = null, opts = {}) {
    const key = String(id || '').trim();
    if (!key) {
      throw new Error('StageAudio.attachSource requires a non-empty source id.');
    }
    const cfg = (opts && typeof opts === 'object') ? opts : {};
    const bus = this._resolveBus(cfg.bus ?? 'sfx');
    const prev = this._sources.get(key);
    if (prev) {
      this.stopSource(key);
      if (prev.panner) {
        try { prev.panner.disconnect(); } catch { /* ignore */ }
      }
      if (prev.gainNode) {
        try { prev.gainNode.disconnect(); } catch { /* ignore */ }
      }
    }

    const src = {
      id: key,
      entityId: entityId === null || entityId === undefined ? null : String(entityId),
      bus,
      position: normalizeVec3(cfg.position ?? cfg.at, [0, 0, 0]),
      panningModel: cfg.panningModel === 'equalpower' ? 'equalpower' : 'HRTF',
      distanceModel: (cfg.distanceModel === 'linear' || cfg.distanceModel === 'exponential') ? cfg.distanceModel : 'inverse',
      refDistance: clampFinite(cfg.refDistance, 0.01, 10000, 1.0),
      maxDistance: clampFinite(cfg.maxDistance, 0.1, 100000, 100.0),
      rolloffFactor: clampFinite(cfg.rolloffFactor, 0, 100, 1.0),
      coneInnerAngle: clampFinite(cfg.coneInnerAngle, 0, 360, 360),
      coneOuterAngle: clampFinite(cfg.coneOuterAngle, 0, 360, 360),
      coneOuterGain: clampFinite(cfg.coneOuterGain, 0, 1, 0),
      gain: clampFinite(cfg.gain, 0, 4, 1.0),
      playing: false,
      playCount: prev ? prev.playCount : 0,
      lastPlay: prev ? prev.lastPlay : null,
      panner: null,
      gainNode: null,
      activeNodes: new Set(),
    };
    this._sources.set(key, src);
    if (this._ctx) {
      this._materializeSourceNodes(src);
    }
    return this;
  }

  detachSource(id) {
    const key = String(id || '').trim();
    const src = this._sources.get(key);
    if (!src) return false;
    this.stopSource(key);
    if (src.panner) {
      try { src.panner.disconnect(); } catch { /* ignore */ }
    }
    if (src.gainNode) {
      try { src.gainNode.disconnect(); } catch { /* ignore */ }
    }
    this._sources.delete(key);
    return true;
  }

  setSourcePosition(id, position) {
    const src = this._sources.get(String(id));
    if (!src) return false;
    src.position = normalizeVec3(position, src.position);
    this._applySourcePositionToNode(src);
    return true;
  }

  syncEntities(stage) {
    if (!stage || this._sources.size === 0) return this;
    for (const src of this._sources.values()) {
      if (!src.entityId) continue;
      const ent = stage._byId?.get?.(src.entityId);
      if (ent && ent.matrix && ent.matrix.length >= 15) {
        src.position = [ent.matrix[12], ent.matrix[13], ent.matrix[14]];
        this._applySourcePositionToNode(src);
      }
    }
    return this;
  }

  playImpact(id, intensity = 0.8, pitchHz = 180, opts = {}) {
    const key = String(id || '').trim();
    if (!key) throw new Error('playImpact requires a non-empty source id.');
    if (!this._sources.has(key)) {
      this.attachSource(key, null, { bus: opts.bus ?? 'sfx', position: opts.position });
    }
    const src = this._sources.get(key);
    const amp = clampFinite(intensity, 0.01, 2.0, 0.8);
    const basePitch = clampFinite(pitchHz, 30, 4000, 180);
    const dur = clampFinite(opts.durationSec, 0.04, 2.0, 0.22);

    this._playCount += 1;
    src.playCount += 1;
    src.playing = true;
    src.lastPlay = {
      kind: 'impact',
      id: key,
      intensity: amp,
      pitchHz: basePitch,
      durationSec: dur,
      bus: src.bus,
    };

    const ctx = this._ensureContext();
    if (ctx && ctx.state === 'suspended' && typeof ctx.resume === 'function') {
      try { ctx.resume().catch(() => {}); } catch { /* ignore */ }
    }
    if (ctx && src.gainNode && ctx.state === 'running') {
      const now = ctx.currentTime;
      const osc = ctx.createOscillator();
      const env = ctx.createGain();
      osc.type = 'triangle';
      osc.frequency.setValueAtTime(basePitch * 1.35, now);
      osc.frequency.exponentialRampToValueAtTime(Math.max(25, basePitch * 0.42), now + dur);
      env.gain.setValueAtTime(0.0001, now);
      env.gain.linearRampToValueAtTime(Math.min(1.0, amp * 0.6), now + 0.006);
      env.gain.exponentialRampToValueAtTime(0.0001, now + dur);
      osc.connect(env);
      env.connect(src.gainNode);

      const noise = ctx.createBufferSource();
      noise.buffer = this._getNoiseBuffer(ctx);
      const nGain = ctx.createGain();
      nGain.gain.setValueAtTime(Math.min(0.6, amp * 0.35), now);
      nGain.gain.exponentialRampToValueAtTime(0.0001, now + Math.min(dur, 0.12));
      noise.connect(nGain);
      nGain.connect(src.gainNode);

      src.activeNodes.add(osc);
      src.activeNodes.add(noise);
      osc.onended = () => {
        src.activeNodes.delete(osc);
        try { osc.disconnect(); env.disconnect(); } catch { /* ignore */ }
        if (src.activeNodes.size === 0) src.playing = false;
      };
      noise.onended = () => {
        src.activeNodes.delete(noise);
        try { noise.disconnect(); nGain.disconnect(); } catch { /* ignore */ }
        if (src.activeNodes.size === 0) src.playing = false;
      };
      osc.start(now);
      osc.stop(now + dur + 0.01);
      noise.start(now);
      noise.stop(now + Math.min(dur, 0.14));
    }
    return src.lastPlay;
  }

  playTone(id, freqHz = 440, durationSec = 0.25, type = 'sine', opts = {}) {
    const key = String(id || '').trim();
    if (!key) throw new Error('playTone requires a non-empty source id.');
    if (!this._sources.has(key)) {
      this.attachSource(key, null, { bus: opts.bus ?? 'sfx', position: opts.position });
    }
    const src = this._sources.get(key);
    const freq = clampFinite(freqHz, 20, 16000, 440);
    const dur = clampFinite(durationSec, 0.01, 30.0, 0.25);
    const wave = (type === 'square' || type === 'sawtooth' || type === 'triangle') ? type : 'sine';
    const gain = clampFinite(opts.gain, 0.01, 1.5, 0.45);

    this._playCount += 1;
    src.playCount += 1;
    src.playing = true;
    src.lastPlay = {
      kind: 'tone',
      id: key,
      freqHz: freq,
      durationSec: dur,
      type: wave,
      bus: src.bus,
    };

    const ctx = this._ensureContext();
    if (ctx && ctx.state === 'suspended' && typeof ctx.resume === 'function') {
      try { ctx.resume().catch(() => {}); } catch { /* ignore */ }
    }
    if (ctx && src.gainNode && ctx.state === 'running') {
      const now = ctx.currentTime;
      const osc = ctx.createOscillator();
      const env = ctx.createGain();
      osc.type = wave;
      osc.frequency.setValueAtTime(freq, now);
      const attack = Math.min(0.015, dur * 0.2);
      const release = Math.min(0.04, dur * 0.3);
      env.gain.setValueAtTime(0.0001, now);
      env.gain.linearRampToValueAtTime(gain, now + attack);
      env.gain.setValueAtTime(gain, Math.max(now + attack, now + dur - release));
      env.gain.exponentialRampToValueAtTime(0.0001, now + dur);
      osc.connect(env);
      env.connect(src.gainNode);

      src.activeNodes.add(osc);
      osc.onended = () => {
        src.activeNodes.delete(osc);
        try { osc.disconnect(); env.disconnect(); } catch { /* ignore */ }
        if (src.activeNodes.size === 0) src.playing = false;
      };
      osc.start(now);
      osc.stop(now + dur + 0.01);
    }
    return src.lastPlay;
  }

  stopSource(id) {
    const src = this._sources.get(String(id));
    if (!src) return false;
    for (const node of [...src.activeNodes]) {
      try { node.stop(); } catch { /* ignore */ }
      try { node.disconnect(); } catch { /* ignore */ }
    }
    src.activeNodes.clear();
    src.playing = false;
    return true;
  }

  getState() {
    const buses = {};
    for (const [name, rec] of this._buses.entries()) {
      buses[name] = { gain: rec.gain, muted: rec.muted };
    }
    const sources = {};
    for (const [id, src] of this._sources.entries()) {
      sources[id] = {
        id: src.id,
        entityId: src.entityId,
        bus: src.bus,
        position: [...src.position],
        panningModel: src.panningModel,
        distanceModel: src.distanceModel,
        refDistance: src.refDistance,
        maxDistance: src.maxDistance,
        rolloffFactor: src.rolloffFactor,
        gain: src.gain,
        playing: src.playing,
        playCount: src.playCount,
        lastPlay: src.lastPlay ? { ...src.lastPlay } : null,
      };
    }
    const isLive = Boolean(this._ctx && this._ctx.state === 'running');
    return {
      mode: isLive ? 'live' : 'mock',
      contextState: this._ctx ? this._ctx.state : 'mock',
      buses,
      listener: {
        position: [...this._listener.position],
        forward: [...this._listener.forward],
        up: [...this._listener.up],
      },
      sources,
      totalPlays: this._playCount,
    };
  }

  dispose() {
    if (this._disposed) return;
    for (const id of [...this._sources.keys()]) {
      this.detachSource(id);
    }
    for (const rec of this._buses.values()) {
      if (rec.node) {
        try { rec.node.disconnect(); } catch { /* ignore */ }
        rec.node = null;
      }
    }
    if (this._ctx) {
      try { this._ctx.close(); } catch { /* ignore */ }
      this._ctx = null;
    }
    this._noiseBuffer = null;
    this._disposed = true;
  }
}

export default StageAudio;
