import init, { Hoshi, Viewer } from './pkg/komyo.js';

const $ = id => document.getElementById(id);
const canvas = $('canvas');
const reduced = matchMedia('(prefers-reduced-motion: reduce)');
const touchUi = matchMedia('(pointer: coarse), (max-width: 680px)');
const controls = ['left', 'action', 'right', 'sound'].map($);

const STARS = [1, 2, 1, -1, -2, -1, 0, 0, 2, 1, 0, -1];
const BEAT_TICKS = 25;
const PENTATONIC = [523.25, 587.33, 659.25, 783.99, 880.0];
const STEER_NOTES = [261.63, 293.66, 329.63, 392.0, 440.0];

let viewer, game, audio, last = 0, pending = 0, finish = 0;
let state = 'loading';
let skyTime = 0;
let streak = 0;
let birdX = 0;
let catchGlow = 0;
let glowTexId = null;
let flareTexId = null;
const waves = [];

const lightPos = new Float32Array(9);
const lineBuf = new Float32Array(260 * 14);
const glowSprites = new Float32Array(28 * 12);
const flareSprites = new Float32Array(84 * 12);

// Deterministic multi-depth cosmic starfield spanning full sky + outer upper margins
// (individually projected & strictly masked out of top-left brand, top-center beats,
// top-right score/sound, and bottom footer safe zones).
const SKY_Y_MIN = -1.2;
const SKY_Y_MAX = 5.4;
const SKY_Y_SPAN = SKY_Y_MAX - SKY_Y_MIN;

const bgStars = Array.from({ length: 64 }, (_, i) => {
  const h1 = Math.sin(i * 12.9898 + 1.23) * 43758.5453;
  const h2 = Math.sin(i * 78.233 + 4.56) * 43758.5453;
  const h3 = Math.sin(i * 39.425 + 7.89) * 43758.5453;
  const h4 = Math.sin(i * 93.719 + 3.17) * 43758.5453;
  const u = h1 - Math.floor(h1);
  const v = h2 - Math.floor(h2);
  const w = h3 - Math.floor(h3);
  const q = h4 - Math.floor(h4);
  const warm = q > 0.68;
  const cyan = !warm && q < 0.30;
  const bright = q > 0.86 || q < 0.12;
  return {
    x: (u - 0.5) * 14.6,
    y: SKY_Y_MIN + v * SKY_Y_SPAN,
    z: -1.8 - w * 3.8,
    speed: 0.22 + (1 - w) * 0.52,
    size: (bright ? 0.15 : 0.075) + (1 - w) * 0.075,
    phase: u * Math.PI * 2,
    rate: 1.5 + v * 2.5,
    r: warm ? 1.75 : cyan ? 0.65 : 1.12,
    g: warm ? 1.35 : cyan ? 1.28 : 1.26,
    b: warm ? 0.74 : cyan ? 1.88 : 1.80,
    a: bright ? 0.70 : 0.44,
  };
});

const bgStreaks = Array.from({ length: 30 }, (_, i) => {
  const h1 = Math.sin(i * 23.14 + 9.1) * 43758.5453;
  const h2 = Math.sin(i * 51.73 + 2.7) * 43758.5453;
  const h3 = Math.sin(i * 19.37 + 6.4) * 43758.5453;
  const u = h1 - Math.floor(h1);
  const v = h2 - Math.floor(h2);
  const w = h3 - Math.floor(h3);
  const warm = w > 0.66;
  return {
    x: (u - 0.5) * 12.6,
    y: SKY_Y_MIN + v * SKY_Y_SPAN,
    z: -1.6 - w * 3.0,
    speed: 0.52 + (1 - w) * 1.05,
    len: 0.14 + (1 - w) * 0.20,
    r: warm ? 1.38 : 0.54,
    g: warm ? 0.98 : 0.95,
    b: warm ? 0.46 : 1.68,
    a: 0.18 + (1 - w) * 0.22,
  };
});

// Synthesize a seamless 128x64 Radiance RGBE (.hdr) nocturnal cosmos panorama
// with a sweeping indigo/amethyst/gold Milky Way nebula and clean PMREM reflections.
function buildCelestialHdr(width = 128, height = 64) {
  const rgbToRgbe = (r, g, b) => {
    const peak = Math.max(r, g, b, 0);
    if (peak < 1e-32) return [0, 0, 0, 0];
    const exp = Math.floor(Math.log2(peak)) + 1;
    const expU8 = Math.max(1, Math.min(255, exp + 128));
    const scale = Math.pow(2, 136 - expU8);
    return [
      Math.max(0, Math.min(255, Math.round(r * scale))),
      Math.max(0, Math.min(255, Math.round(g * scale))),
      Math.max(0, Math.min(255, Math.round(b * scale))),
      expU8,
    ];
  };
  const encodeRlePlane = (plane, out) => {
    let i = 0;
    while (i < plane.length) {
      let run = 1;
      while (i + run < plane.length && run < 127 && plane[i + run] === plane[i]) run++;
      if (run >= 4) {
        out.push(128 + run, plane[i]);
        i += run;
        continue;
      }
      const start = i++;
      while (i < plane.length && i - start < 128) {
        if (i + 3 < plane.length && plane[i] === plane[i + 1] && plane[i] === plane[i + 2] && plane[i] === plane[i + 3]) break;
        i++;
      }
      out.push(i - start);
      for (let k = start; k < i; k++) out.push(plane[k]);
    }
  };
  const header = `#?RADIANCE\nFORMAT=32-bit_rle_rgbe\n\n-Y ${height} +X ${width}\n`;
  const bytes = [];
  for (let i = 0; i < header.length; i++) bytes.push(header.charCodeAt(i));
  const p0 = new Uint8Array(width);
  const p1 = new Uint8Array(width);
  const p2 = new Uint8Array(width);
  const p3 = new Uint8Array(width);

  for (let y = 0; y < height; y++) {
    bytes.push(2, 2, (width >> 8) & 0x7f, width & 0xff);
    const theta = ((y + 0.5) / height) * Math.PI;
    const sinT = Math.sin(theta);
    const dy = Math.cos(theta);
    for (let x = 0; x < width; x++) {
      const phi = (((x + 0.5) / width) - 0.5) * Math.PI * 2;
      const dx = sinT * Math.cos(phi);
      const dz = sinT * Math.sin(phi);

      // Smooth nocturnal velvet cosmos gradient centered softly behind the lanes (-Z)
      // aligned to the 13.5-degree elevated 3D perspective camera.
      const front = Math.max(0, -dz);
      const centerGlow = Math.exp(-((dx * dx) * 3.2 + (dy + 0.17) * (dy + 0.17) * 4.5)) * front;
      // Organic sweeping diagonal Milky Way nebula ribbon across the viewing frustum.
      const bandCoord = (dy + 0.11) * 0.82 - dx * 0.56 + 0.04;
      const wisp = 0.5 + 0.5 * Math.sin(dx * 5.8 + dy * 4.2 + 0.6) * Math.cos(dx * 3.1 - dy * 6.4);
      const mw = Math.exp(-bandCoord * bandCoord * 16.0) * (0.45 + 0.55 * wisp) * Math.pow(front, 0.7);
      const violetCloud = Math.exp(-((dx - 0.22) * (dx - 0.22) * 7.5 + (dy + 0.05) * (dy + 0.05) * 9.0)) * front;
      const warmDust = Math.exp(-((dx + 0.16) * (dx + 0.16) * 9.0 + (dy + 0.19) * (dy + 0.19) * 11.0)) * front;
      const upperGrad = Math.max(0, dy * 0.5 + 0.5);

      let r = 0.0011 + upperGrad * 0.0020 + centerGlow * 0.0050 + mw * 0.0085 + violetCloud * 0.0115 + warmDust * 0.0080;
      let g = 0.0020 + upperGrad * 0.0036 + centerGlow * 0.0110 + mw * 0.0165 + violetCloud * 0.0060 + warmDust * 0.0058;
      let b = 0.0060 + upperGrad * 0.0095 + centerGlow * 0.0300 + mw * 0.0400 + violetCloud * 0.0280 + warmDust * 0.0055;

      // Specular IBL reflection lights on the +Z / +Y hemisphere (behind camera, so invisible in sky
      // yet casting gorgeous golden + moonlight glints onto the metallic bird & stars).
      const moonDot = Math.max(0, dx * -0.35 + dy * 0.62 + dz * 0.70);
      const goldDot = Math.max(0, dx * 0.55 + dy * 0.35 + dz * 0.76);
      if (moonDot > 0.82) {
        const t = (moonDot - 0.82) / 0.18;
        const lobe = t * t * (3 - 2 * t);
        r += 1.4 * lobe;
        g += 1.85 * lobe;
        b += 2.6 * lobe;
      }
      if (goldDot > 0.84) {
        const t = (goldDot - 0.84) / 0.16;
        const lobe = t * t * (3 - 2 * t);
        r += 2.6 * lobe;
        g += 1.75 * lobe;
        b += 0.55 * lobe;
      }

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
}

function createRadialTexture(starburst) {
  const size = 64;
  const rgba = new Uint8Array(size * size * 4);
  const half = (size - 1) * 0.5;
  for (let y = 0; y < size; y++) {
    const dy = (y - half) / half;
    for (let x = 0; x < size; x++) {
      const dx = (x - half) / half;
      const r = Math.hypot(dx, dy);
      const edge = r >= 0.96 ? 0 : Math.pow(Math.min(1, (0.96 - r) / 0.36), 2.0);
      let alpha;
      if (starburst) {
        const core = Math.exp(-r * r * 26.0);
        const halo = Math.pow(Math.max(0, 1 - r), 3.6) * 0.32;
        const spikeH = Math.exp(-Math.abs(dy) * 22.0) * Math.pow(Math.max(0, 1 - Math.abs(dx)), 2.2) * 0.82;
        const spikeV = Math.exp(-Math.abs(dx) * 22.0) * Math.pow(Math.max(0, 1 - Math.abs(dy)), 2.2) * 0.82;
        const diag = (Math.exp(-Math.abs(dx - dy) * 24.0) + Math.exp(-Math.abs(dx + dy) * 24.0))
          * Math.pow(Math.max(0, 1 - r), 2.8) * 0.24;
        alpha = Math.min(1, (core + halo + spikeH + spikeV + diag) * edge);
      } else {
        const g = Math.exp(-r * r * 7.2);
        alpha = Math.min(1, g * edge);
      }
      const o = (y * size + x) * 4;
      rgba[o] = 255;
      rgba[o + 1] = 255;
      rgba[o + 2] = 255;
      rgba[o + 3] = Math.round(alpha * 255);
    }
  }
  return viewer.addTexture(
    size,
    size,
    rgba,
    '{"wrap_u":"clamp_to_edge","wrap_v":"clamp_to_edge","filter":"linear"}'
  );
}

function makeOutputNode(lane = 0) {
  if (typeof audio.createStereoPanner === 'function') {
    const panner = audio.createStereoPanner();
    panner.pan.value = Math.max(-0.75, Math.min(0.75, lane * 0.34));
    panner.connect(audio.destination);
    return panner;
  }
  return audio.destination;
}

function playVoice(freq, delay, length, peak, type, out, endFreq = 0) {
  const osc = audio.createOscillator();
  const gain = audio.createGain();
  const t = audio.currentTime + delay;
  osc.type = type;
  osc.frequency.setValueAtTime(freq, t);
  if (endFreq > 0) osc.frequency.exponentialRampToValueAtTime(endFreq, t + length);
  gain.gain.setValueAtTime(0.0001, t);
  gain.gain.linearRampToValueAtTime(peak, t + 0.012);
  gain.gain.exponentialRampToValueAtTime(0.0001, t + length);
  osc.connect(gain).connect(out);
  osc.start(t);
  osc.stop(t + length + 0.02);
}

function soundOn() {
  return Boolean(audio && $('sound').getAttribute('aria-pressed') === 'true');
}

function cue(freq, length = 0.14, lane = 0) {
  if (!soundOn()) return;
  const out = makeOutputNode(lane);
  playVoice(freq, 0, length, 0.055, 'triangle', out);
  playVoice(freq * 2, 0.016, length * 0.85, 0.022, 'sine', out);
}

function playCatch(lane, currentStreak) {
  if (!soundOn()) return;
  const out = makeOutputNode(lane);
  const idx = Math.max(0, Math.min(PENTATONIC.length - 1, lane + 2));
  const base = PENTATONIC[idx];
  const shimmer = Math.min(1, currentStreak / 6);
  playVoice(base, 0, 0.44, 0.068, 'triangle', out);
  playVoice(base * 1.498, 0.018, 0.38, 0.026 + shimmer * 0.018, 'sine', out);
  playVoice(base * 2.0, 0.036, 0.48, 0.024 + shimmer * 0.016, 'sine', out);
  if (currentStreak >= 3) {
    playVoice(base * 3.0, 0.052, 0.32, 0.012 + shimmer * 0.01, 'sine', out);
  }
}

function playSteer(direction, toLane) {
  if (!soundOn()) return;
  const out = makeOutputNode(toLane);
  const startHz = direction < 0 ? 310 : 230;
  const endHz = direction < 0 ? 195 : 335;
  playVoice(startHz, 0, 0.085, 0.028, 'sine', out, endHz);
  const idx = Math.max(0, Math.min(STEER_NOTES.length - 1, toLane + 2));
  playVoice(STEER_NOTES[idx], 0.008, 0.095, 0.024, 'triangle', out);
}

function playMiss(lane) {
  if (!soundOn()) return;
  const out = makeOutputNode(lane);
  playVoice(174.61, 0, 0.14, 0.024, 'sine', out, 146.83);
}

function playPerfect() {
  if (!soundOn()) return;
  const notes = [523.25, 587.33, 659.25, 783.99, 880.0, 1046.5, 1318.5];
  notes.forEach((hz, i) => {
    const pan = -0.6 + (i / (notes.length - 1)) * 1.2;
    const out = makeOutputNode(pan * 2);
    playVoice(hz, i * 0.062, 0.56, 0.048, 'triangle', out);
    playVoice(hz * 2, i * 0.062 + 0.014, 0.42, 0.018, 'sine', out);
  });
}

function unlockSound() {
  if ($('sound').getAttribute('aria-pressed') !== 'true') return;
  try {
    audio ??= new AudioContext();
    if (audio.state === 'suspended') audio.resume().catch(() => {});
  } catch {
    $('sound').setAttribute('aria-pressed', 'false');
    $('sound').disabled = true;
  }
}

function status(next, button, text) {
  document.body.dataset.state = state = next;
  $('action').textContent = button;
  $('hint').textContent = text;
}

function fail(err) {
  cancelAnimationFrame(pending);
  controls.forEach(button => { button.disabled = true; });
  status('error', 'Unavailable', 'Could not start Hoshi. ' + (err.message || err));
}

function configureAtmosphere() {
  viewer.setEnvironment(JSON.stringify({
    lights: [
      { kind: 'directional', direction: [-0.35, -0.82, -0.45], color: [0.68, 0.82, 1.0], intensity: 2.3 },
      { kind: 'point', position: [0.0, 0.15, 0.65], color: [0.20, 0.82, 1.0], intensity: 4.2, range: 4.6 },
      { kind: 'point', position: [1.0, 1.0, 0.55], color: [1.0, 0.72, 0.18], intensity: 5.0, range: 4.8 },
    ],
    ambient_sky: [0.10, 0.20, 0.42],
    ambient_ground: [0.025, 0.035, 0.08],
    ambient_intensity: 0.50,
    ibl_intensity: 0.70,
    ibl_preset: 2,
    sky_mode: 'backdrop',
    sun_direction: [0.26, 0.15, -0.95],
    bloom_intensity: 0.48,
    bloom_threshold: 0.85,
    bloom_radius: 0.92,
    bloom_mip_levels: 5,
    tonemap: 'aces',
    exposure: 1.06,
    vignette: 0.24,
    saturation: 1.08,
    contrast: 1.04,
  }));

  if (typeof viewer.loadHdrEnvironment === 'function') {
    viewer.loadHdrEnvironment(buildCelestialHdr(128, 64), 1.0, 0.0);
  }

  glowTexId = createRadialTexture(false);
  flareTexId = createRadialTexture(true);

  viewer.createParticles(JSON.stringify({
    origin: [0.0, 2.05, -1.65],
    spread: [5.0, 1.1, 1.4],
    velocity: [0.0, -0.46, 0.0],
    velocity_jitter: [0.10, 0.16, 0.06],
    gravity: [0.0, -0.02, 0.0],
    drag: 0.08,
    turbulence: 0.30,
    rate: 30.0,
    lifetime: [2.4, 4.4],
    size: [0.042, 0.011],
    color_start: [0.45, 0.74, 1.28, 0.52],
    color_end: [1.25, 0.78, 0.26, 0.0],
    max_particles: 150,
    burst: 110,
    seed: 42,
    additive: true,
  }));
  for (let i = 0; i < 8; i++) viewer.stepParticles(0.18);
}

function updateEffects(dtMs) {
  const dtSec = dtMs * 0.001;
  if (!reduced.matches) {
    skyTime += dtSec;
    if (dtSec > 0) viewer.stepParticles(dtSec);
  }
  catchGlow = Math.max(0, catchGlow - dtSec * 2.5);
  for (let i = waves.length - 1; i >= 0; i--) {
    waves[i].age += dtSec;
    if (waves[i].age >= 0.45) waves.splice(i, 1);
  }

  const beat = game.beat();
  const phase = game.tick() / BEAT_TICKS;
  const targetLane = game.lane();
  if (typeof game.birdX === 'function') {
    birdX = game.birdX();
  } else {
    const step = Math.min(1, dtSec * 12);
    birdX += (targetLane - birdX) * (dtSec > 0 ? step : 1);
  }

  // Update Light 1 (cyan bird light) & Light 2 (golden nearest star light) with zero allocation.
  const hasStar = beat < STARS.length;
  const nearX = hasStar ? STARS[beat] : birdX;
  const nearY = hasStar ? Math.max(0.05, 1.0 - phase) : 1.5;
  lightPos[0] = 0.0;
  lightPos[1] = 0.0;
  lightPos[2] = 0.0;
  lightPos[3] = birdX;
  lightPos[4] = 0.16;
  lightPos[5] = 0.68;
  lightPos[6] = nearX;
  lightPos[7] = nearY;
  lightPos[8] = 0.56;
  viewer.setLightPositions(lightPos);

  // Build native GPU line batch: horizon reticle, active-lane beam, comet tails, parallax streaks, catch shockwaves.
  let lc = 0;
  const seg = (x0, y0, z0, r0, g0, b0, a0, x1, y1, z1, r1, g1, b1, a1) => {
    if (lc + 14 > lineBuf.length) return;
    lineBuf[lc++] = x0; lineBuf[lc++] = y0; lineBuf[lc++] = z0;
    lineBuf[lc++] = r0; lineBuf[lc++] = g0; lineBuf[lc++] = b0; lineBuf[lc++] = a0;
    lineBuf[lc++] = x1; lineBuf[lc++] = y1; lineBuf[lc++] = z1;
    lineBuf[lc++] = r1; lineBuf[lc++] = g1; lineBuf[lc++] = b1; lineBuf[lc++] = a1;
  };

  // 1. Split catch-horizon reticle line cleanly around the bird's active wingspan
  // plus subtle Z-depth perspective anchor ticks at each catch node (selling 13.5-deg 3D depth).
  const bL = birdX - 0.62;
  const bR = birdX + 0.62;
  if (bL > -2.36) {
    seg(-2.36, 0.0, -0.22, 0.08, 0.26, 0.52, 0.14, bL, 0.0, -0.22, 0.22, 0.68, 1.15, 0.60);
  }
  if (bR < 2.36) {
    seg(bR, 0.0, -0.22, 0.22, 0.68, 1.15, 0.60, 2.36, 0.0, -0.22, 0.08, 0.26, 0.52, 0.14);
  }
  for (let lane = -2; lane <= 2; lane++) {
    if (Math.abs(lane - birdX) < 0.52) continue;
    seg(lane, 0.0, -0.32, 0.12, 0.38, 0.74, 0.36, lane, 0.0, 0.16, 0.22, 0.64, 1.12, 0.12);
  }

  const cr = 0.36 + catchGlow * 1.4;
  const cg = 1.05 + catchGlow * 0.85;
  const cb = 1.68 - catchGlow * 0.45;
  seg(bL, 0.0, -0.15, cr, cg, cb, 0.80, bL + 0.10, 0.10, -0.15, cr, cg, cb, 0.38);
  seg(bL, 0.0, -0.15, cr, cg, cb, 0.80, bL + 0.10, -0.10, -0.15, cr, cg, cb, 0.38);
  seg(bR, 0.0, -0.15, cr, cg, cb, 0.80, bR - 0.10, 0.10, -0.15, cr, cg, cb, 0.38);
  seg(bR, 0.0, -0.15, cr, cg, cb, 0.80, bR - 0.10, -0.10, -0.15, cr, cg, cb, 0.38);

  // Subtle rhythm beat tick notches on the 5 lane rails.
  for (let lane = -2; lane <= 2; lane++) {
    const active = lane === targetLane;
    const tr = active ? 0.32 : 0.14;
    const tg = active ? 0.72 : 0.34;
    const tb = active ? 1.24 : 0.68;
    const ta = active ? 0.50 : 0.24;
    for (let row = 1; row <= 4; row++) {
      seg(lane - 0.075, row, -0.29, tr, tg, tb, ta, lane + 0.075, row, -0.29, tr, tg, tb, ta);
    }
  }

  // 2. Active-lane cyan guide beam ahead of the bird (starting cleanly above the golden crown).
  for (const off of [-0.036, 0.036]) {
    seg(
      birdX + off, 0.46, -0.26, 0.22 + catchGlow * 0.9, 0.82 + catchGlow * 0.45, 1.38, 0.54,
      birdX + off, 4.42, -0.26, 0.10, 0.32, 0.74, 0.05
    );
  }

  // 3. Crisp short directional velocity slivers (height <= 0.35, strictly below y = 4.58 finials)
  // telegraphing downward speed while keeping stacked stars and 8-point facets razor-sharp.
  for (let i = 0; i < 4; i++) {
    const idx = beat + i;
    if (idx >= STARS.length) break;
    const sx = STARS[idx];
    const sy = i + 1 - phase;
    const prox = 1 - Math.max(0, Math.min(1, sy * 0.25));
    const sliverLen = 0.24 + prox * 0.11;
    const topY = Math.min(sy + 0.18 + sliverLen, 4.36);
    const flankTopY = Math.min(sy + 0.14 + sliverLen * 0.68, 4.30);
    if (topY > sy + 0.22) {
      seg(sx, sy + 0.20, -0.10, 2.15, 1.48, 0.38, 0.84, sx, topY, -0.12, 0.95, 0.34, 0.04, 0.0);
    }
    if (flankTopY > sy + 0.18) {
      seg(sx - 0.032, sy + 0.15, -0.11, 1.35, 0.75, 0.14, 0.44, sx - 0.012, flankTopY, -0.12, 0.65, 0.22, 0.03, 0.0);
      seg(sx + 0.032, sy + 0.15, -0.11, 1.35, 0.75, 0.14, 0.44, sx + 0.012, flankTopY, -0.12, 0.65, 0.22, 0.03, 0.0);
    }
  }

  // 4. Deep parallax 3D drifting starlight streaks with screen-space HUD safe-zone masking.
  const driftScale = state === 'playing' ? 1.45 : 0.45;
  const aspect = Math.max(0.3, canvas.width / Math.max(1, canvas.height));
  const margin = Math.min(1.48, Math.max(1.06, 1 + 180 / Math.max(1, canvas.clientHeight)));
  const fit = Math.max(1, margin * Math.min(1, aspect));
  const camPitch = reduced.matches ? 0.235 : game.pitch();
  const camYaw = reduced.matches ? 0.0 : game.yaw();
  const camDist = (reduced.matches ? 0.88 : game.distance()) * fit;
  const eyeDist = (2.82 / (0.79 * Math.tan(0.33) * Math.min(1, aspect))) * camDist;
  const cY = 1.82;
  const eyeX = Math.sin(camYaw) * Math.cos(camPitch) * eyeDist;
  const eyeY = cY + Math.sin(camPitch) * eyeDist;
  const eyeZ = -0.14 + Math.cos(camYaw) * Math.cos(camPitch) * eyeDist;
  const fwdX = -Math.sin(camYaw) * Math.cos(camPitch);
  const fwdY = -Math.sin(camPitch);
  const fwdZ = -Math.cos(camYaw) * Math.cos(camPitch);
  const rgtX = Math.cos(camYaw);
  const rgtZ = -Math.sin(camYaw);
  const upX = -Math.sin(camYaw) * Math.sin(camPitch);
  const upY = Math.cos(camPitch);
  const upZ = -Math.cos(camYaw) * Math.sin(camPitch);
  const invTanHalf = 1 / Math.tan(0.33);
  const narrow = canvas.clientWidth <= 680;

  const hudSafeFade = (wx, wy, wz) => {
    const rx = wx - eyeX;
    const ry = wy - eyeY;
    const rz = wz - eyeZ;
    const depth = rx * fwdX + ry * fwdY + rz * fwdZ;
    if (depth <= 0.5) return 0;
    const cx = rx * rgtX + rz * rgtZ;
    const cy = rx * upX + ry * upY + rz * upZ;
    const u = 0.5 + ((cx / depth) * invTanHalf / aspect) * 0.5;
    const v = 0.5 - ((cy / depth) * invTanHalf) * 0.5;
    if (u < -0.05 || u > 1.05 || v < -0.05 || v > 1.05) return 0;
    // Mask bottom footer/buttons band completely.
    if (v > 0.78) return 0;
    let fade = Math.min(1, (0.78 - v) / 0.06);
    if (narrow) {
      // Mobile: keep entire top header + #beats band spotless.
      if (v < 0.21) return 0;
      fade *= Math.min(1, (v - 0.21) / 0.05);
    } else {
      // Desktop: strictly mask top-left Hoshi/KOMYO, top-center #beats, and top-right 00/12 + sound
      // while allowing restrained distant stars in the clean upper-left / upper-right outer sky!
      if (u < 0.25 && v < 0.21) return 0;
      if (u > 0.75 && v < 0.21) return 0;
      if (u > 0.29 && u < 0.71 && v < 0.17) return 0;
      if (v < 0.05) return 0;
      fade *= Math.min(1, (v - 0.05) / 0.04);
      if (u < 0.29 && v < 0.25) fade *= Math.min(1, Math.max((u - 0.25) / 0.04, (v - 0.21) / 0.04));
      if (u > 0.71 && v < 0.25) fade *= Math.min(1, Math.max((0.75 - u) / 0.04, (v - 0.21) / 0.04));
      if (u > 0.25 && u < 0.75 && v < 0.21) {
        fade *= Math.min(1, Math.max((0.29 - u) / 0.04, (u - 0.71) / 0.04, (v - 0.17) / 0.04));
      }
    }
    return Math.max(0, Math.min(1, fade));
  };

  const corridorFade = x => {
    const ax = Math.abs(x);
    if (ax < 2.35) return 0.44;
    if (ax > 3.15) return 1.0;
    return 0.44 + ((ax - 2.35) / 0.8) * 0.56;
  };
  const bandFade = y => {
    const top = Math.min(1, Math.max(0, (SKY_Y_MAX - y) / 0.6));
    const bot = Math.min(1, Math.max(0, (y - SKY_Y_MIN) / 0.5));
    return top * bot;
  };
  for (const s of bgStreaks) {
    let y = s.y - skyTime * s.speed * driftScale;
    y = ((y - SKY_Y_MIN) % SKY_Y_SPAN + SKY_Y_SPAN) % SKY_Y_SPAN + SKY_Y_MIN;
    const tipY = Math.min(y + s.len, SKY_Y_MAX);
    const safe = Math.min(hudSafeFade(s.x, y, s.z), hudSafeFade(s.x, tipY, s.z));
    const alpha = s.a * corridorFade(s.x) * bandFade(y) * safe;
    if (alpha > 0.01 && tipY > y + 0.02) {
      seg(
        s.x, y, s.z, s.r, s.g, s.b, alpha,
        s.x, tipY, s.z, s.r * 0.40, s.g * 0.50, s.b * 0.70, 0.0
      );
    }
  }

  // 5. Tightened expanding golden-cyan shockwave diamond rings and radial flash rays on catch
  // (never reaching the bottom control bar even at peak expansion).
  for (const w of waves) {
    const u = Math.min(1, w.age / 0.45);
    const ease = 1 - Math.pow(1 - u, 3);
    const outerR = 0.20 + ease * 1.04;
    const innerR = 0.12 + ease * 0.70;
    const fade = Math.pow(1 - u, 1.35);
    const steps = 8;
    for (let k = 0; k < steps; k++) {
      const a0 = (k / steps) * Math.PI * 2 + u * 0.55;
      const a1 = ((k + 1) / steps) * Math.PI * 2 + u * 0.55;
      seg(
        w.x + Math.cos(a0) * outerR, 0.05 + Math.sin(a0) * outerR, 0.08, 2.9, 1.88, 0.44, fade,
        w.x + Math.cos(a1) * outerR, 0.05 + Math.sin(a1) * outerR, 0.08, 2.9, 1.88, 0.44, fade
      );
    }
    for (let k = 0; k < 4; k++) {
      const a0 = (k / 4) * Math.PI * 2 - u * 0.8;
      const a1 = ((k + 1) / 4) * Math.PI * 2 - u * 0.8;
      seg(
        w.x + Math.cos(a0) * innerR, 0.05 + Math.sin(a0) * innerR, 0.09, 0.38, 1.65, 2.25, fade * 0.88,
        w.x + Math.cos(a1) * innerR, 0.05 + Math.sin(a1) * innerR, 0.09, 0.38, 1.65, 2.25, fade * 0.88
      );
    }
    if (u < 0.55) {
      const rayFade = 1 - u / 0.55;
      for (let k = 0; k < 8; k++) {
        const ang = (k / 8) * Math.PI * 2;
        const r0 = 0.16 + ease * 0.22;
        const r1 = r0 + 0.26 + ease * 0.40;
        seg(
          w.x + Math.cos(ang) * r0, 0.05 + Math.sin(ang) * r0, 0.1, 3.0, 2.1, 0.78, rayFade * 0.80,
          w.x + Math.cos(ang) * r1, 0.05 + Math.sin(ang) * r1, 0.1, 1.6, 0.84, 0.15, 0.0
        );
      }
    }
  }
  viewer.setLineBatch(0, lineBuf.subarray(0, lc));

  // Build billboard sprite batches (Slot 0: tight soft radial accents, Slot 1: crisp 4-point starbursts).
  let gc = 0;
  const pushGlow = (x, y, z, size, r, g, b, a) => {
    if (gc + 12 > glowSprites.length) return;
    glowSprites[gc++] = x; glowSprites[gc++] = y; glowSprites[gc++] = z; glowSprites[gc++] = size;
    glowSprites[gc++] = r; glowSprites[gc++] = g; glowSprites[gc++] = b; glowSprites[gc++] = a;
    glowSprites[gc++] = 0; glowSprites[gc++] = 0; glowSprites[gc++] = 1; glowSprites[gc++] = 1;
  };

  let fc = 0;
  const pushFlare = (x, y, z, size, r, g, b, a) => {
    if (fc + 12 > flareSprites.length) return;
    flareSprites[fc++] = x; flareSprites[fc++] = y; flareSprites[fc++] = z; flareSprites[fc++] = size;
    flareSprites[fc++] = r; flareSprites[fc++] = g; flareSprites[fc++] = b; flareSprites[fc++] = a;
    flareSprites[fc++] = 0; flareSprites[fc++] = 0; flareSprites[fc++] = 1; flareSprites[fc++] = 1;
  };

  // Five catch-horizon node beacons (dimmed directly behind the bird so its silhouette pops).
  for (let lane = -2; lane <= 2; lane++) {
    const nearBird = Math.abs(lane - birdX) < 0.55;
    if (nearBird && catchGlow < 0.05) continue;
    pushGlow(
      lane, 0.0, -0.22,
      nearBird ? 0.46 + catchGlow * 0.25 : 0.24,
      nearBird ? 0.35 + catchGlow * 1.1 : 0.16,
      nearBird ? 0.95 + catchGlow * 0.45 : 0.54,
      nearBird ? 1.55 : 1.05,
      nearBird ? 0.18 + catchGlow * 0.28 : 0.20
    );
  }

  // Restrained deep-sapphire halo behind the origami bird (preserves razor-carved waist cutouts).
  pushGlow(
    birdX, 0.0, -0.22,
    0.58 + catchGlow * 0.36,
    0.06 + catchGlow * 1.15,
    0.36 + catchGlow * 0.65,
    0.76 + catchGlow * 0.45,
    0.10 + catchGlow * 0.24
  );

  // Twinkling cosmic background starfield with strict HUD safe-zone masking & corridor attenuation.
  for (const s of bgStars) {
    let y = s.y - skyTime * s.speed * driftScale;
    y = ((y - SKY_Y_MIN) % SKY_Y_SPAN + SKY_Y_SPAN) % SKY_Y_SPAN + SKY_Y_MIN;
    const tw = 0.55 + 0.45 * Math.sin(skyTime * s.rate + s.phase);
    const alpha = s.a * (0.65 + 0.35 * tw) * corridorFade(s.x) * bandFade(y) * hudSafeFade(s.x, y, s.z);
    if (alpha > 0.015) {
      pushFlare(s.x, y, s.z, s.size * (0.86 + 0.22 * tw), s.r, s.g, s.b, alpha);
    }
  }

  // Tight optical diffraction glints & controlled warm halos behind the 4 sculpted 8-point stars
  // (placed cleanly behind the 3D star plane so beveled gold origami facets stay razor-sharp).
  for (let i = 0; i < 4; i++) {
    const idx = beat + i;
    if (idx >= STARS.length) break;
    const sx = STARS[idx];
    const sy = i + 1 - phase;
    const prox = 1 - Math.max(0, Math.min(1, sy * 0.25));
    const pulse = 0.95 + 0.10 * Math.sin(phase * Math.PI * 2 + i);
    pushGlow(sx, sy, -0.14, (0.48 + prox * 0.14) * pulse, 1.65, 0.88, 0.14, 0.20 + prox * 0.08);
    pushFlare(sx, sy, -0.10, (0.48 + prox * 0.14) * pulse, 1.95, 1.32, 0.38, 0.32 + prox * 0.12);
  }

  // Expanding catch nova flares.
  for (const w of waves) {
    const u = Math.min(1, w.age / 0.45);
    const fade = Math.pow(1 - u, 1.65);
    pushGlow(w.x, 0.05, -0.06, 0.65 + u * 1.25, 2.6, 1.65, 0.42, fade * 0.48);
    pushFlare(w.x, 0.05, 0.12, 0.62 + u * 1.55, 3.0, 2.25, 0.95, fade * 0.62);
  }

  viewer.setSpriteBatch(0, glowSprites.subarray(0, gc), glowTexId);
  viewer.setSpriteBatch(1, flareSprites.subarray(0, fc), flareTexId);
}

function resize() {
  const scale = Math.min(devicePixelRatio, 2, 2048 / Math.max(canvas.clientWidth, canvas.clientHeight));
  const width = Math.max(1, Math.round(canvas.clientWidth * scale));
  const height = Math.max(1, Math.round(canvas.clientHeight * scale));
  if (canvas.width === width && canvas.height === height) return;
  canvas.width = width;
  canvas.height = height;
  if (viewer) viewer.resize(width, height);
}

function draw() {
  // Leave the playfield clear of the controls in shallow landscape windows.
  const margin = Math.min(1.48, Math.max(1.06, 1 + 180 / canvas.clientHeight));
  const fit = Math.max(1, margin * Math.min(1, canvas.width / canvas.height));
  if (reduced.matches) viewer.draw(0, 0.235, 0.88 * fit, 0, 2, false);
  else viewer.draw(game.yaw(), game.pitch(), game.distance() * fit, 0, 2, false);
}

function flashCount() {
  const el = $('count');
  el.classList.remove('flash');
  void el.offsetWidth;
  el.classList.add('flash');
}

function frame(now) {
  pending = 0;
  try {
    const dt = last ? Math.min(80, now - last) : 0;
    last = now;
    const beat = game.beat(), caught = game.caught();
    game.step(viewer, dt);
    if (game.beat() !== beat) {
      const hit = game.caught() !== caught;
      $('beats').children[beat].className = hit ? 'hit' : 'miss';
      $('count').textContent = String(game.caught()).padStart(2, '0');
      if (hit) {
        streak += 1;
        catchGlow = 1.0;
        waves.push({ x: STARS[beat], age: 0 });
        if (waves.length > 4) waves.shift();
        flashCount();
        playCatch(game.lane(), streak);
      } else {
        streak = 0;
        playMiss(game.lane());
      }
    }
    updateEffects(dt);
    draw();
    if (game.beat() === game.total()) {
      finish += dt;
      if (finish >= 450) {
        const perfect = game.caught() === game.total();
        if (perfect) playPerfect();
        const praise = perfect ? 'Perfect flight!' : 'Flight complete.';
        status('finished', 'Play again', praise + ' ' + game.caught() + ' of ' + game.total() + ' stars caught.');
        return;
      }
    }
    pending = requestAnimationFrame(frame);
  } catch (err) { fail(err); }
}

function pause() {
  cancelAnimationFrame(pending);
  status('paused', 'Resume', 'Flight paused.');
}

function play() {
  unlockSound();
  if (state === 'finished') {
    game.restart();
    $('count').textContent = '00';
    for (const mark of $('beats').children) mark.className = '';
    finish = 0;
    streak = 0;
    catchGlow = 0;
    waves.length = 0;
    birdX = 0;
    updateEffects(0);
  }
  last = 0;
  status('playing', 'Pause', touchUi.matches ? 'Tap either side to steer.' : 'Tap either side or use the arrow keys.');
  pending = requestAnimationFrame(frame);
}

function toggle() {
  if (state === 'loading' || state === 'error') return;
  try {
    if (state === 'playing') pause();
    else play();
  } catch (err) { fail(err); }
}

function move(direction) {
  if (state === 'ready') play();
  if (state !== 'playing' || finish) return;
  const from = game.lane();
  game.steer(direction);
  if (game.lane() !== from) playSteer(direction, game.lane());
}

$('action').onclick = toggle;
$('left').onclick = () => move(-1);
$('right').onclick = () => move(1);
$('sound').onclick = () => {
  const enabled = $('sound').getAttribute('aria-pressed') !== 'true';
  $('sound').setAttribute('aria-pressed', String(enabled));
  if (enabled) { unlockSound(); cue(523.25); }
};
canvas.onpointerdown = event => {
  if (event.isPrimary && event.button === 0) move(event.clientX < canvas.clientWidth / 2 ? -1 : 1);
};
window.addEventListener('keydown', event => {
  if (event.altKey || event.metaKey || event.ctrlKey) return;
  const key = event.key.toLowerCase();
  if (key === ' ' || key === 'enter') {
    if (event.target instanceof HTMLButtonElement) return;
    event.preventDefault();
    if (!event.repeat) toggle();
    return;
  }
  const direction = ['arrowleft', 'a'].includes(key) ? -1 : ['arrowright', 'd'].includes(key) ? 1 : 0;
  if (!direction) return;
  event.preventDefault();
  if (!event.repeat) move(direction);
});
document.addEventListener('visibilitychange', () => {
  if (document.hidden && state === 'playing') pause();
});
window.addEventListener('resize', () => {
  if (!game || state === 'error') return;
  try { resize(); updateEffects(0); draw(); } catch (err) { fail(err); }
});

try {
  await init();
  resize();
  viewer = await Viewer.create(canvas);
  game = new Hoshi(viewer);
  configureAtmosphere();
  updateEffects(0);
  resize();
  draw();
  $('total').textContent = '/ ' + game.total();
  for (let i = 0; i < game.total(); i++) $('beats').append(document.createElement('i'));
  controls.forEach(button => { button.disabled = false; });
  status(
    'ready',
    'Start flight',
    touchUi.matches
      ? 'Tap either side to catch falling stars.'
      : 'Catch falling stars with the arrow keys or a tap on either side.'
  );
} catch (err) { fail(err); }
