import init, { Viewer } from './pkg/komyo.js';

const $ = selector => document.querySelector(selector);
const canvas = $('#canvas');
const pointer = new Map();
const display = new Intl.NumberFormat('en');
const presets = [...document.querySelectorAll('[data-light]')];
const motion = matchMedia('(prefers-reduced-motion: reduce)');
let viewer, yaw, pitch, distance, seconds;
let light = 0, wireframe = false, demo = true, playing = !motion.matches;
let frame = 0, last = 0, busy = false, noticeTimeout;
let lastStats = -Infinity;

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
    if (demo) seconds += dt;
    else yaw = (yaw - dt * 0.22) % (2 * Math.PI);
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
  yaw = 0.31;
  pitch = 0.19;
  distance = 1;
  seconds = last = 0;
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
  const summary = display.format(stats.triangles) + ' triangles · ' +
    display.format(stats.draws) + (stats.draws === 1 ? ' draw' : ' draws');
  if ($('.summary-metrics').textContent !== summary) $('.summary-metrics').textContent = summary;
}

function describe(name) {
  demo = !name;
  $('#name').textContent = name || 'Armillary';
  $('#kind').textContent = demo ? 'Kinetic sculpture' : 'Local GLB';
  $('#restore').hidden = demo;
  draw();
  const stats = JSON.parse(viewer.stats());
  updateCounts(stats);
  $('#backend').textContent = stats.backend;
  $('#warnings').hidden = !stats.warnings.length;
  $('#warnings').textContent = stats.warnings.join('\n');
  if (stats.warnings.length) notify('Some features were skipped. See scene details for more.');
  else $('#notice').hidden = true;
}

function replaceModel(bytes, name) {
  if (bytes) viewer.load(bytes);
  else viewer.showcase();
  reset();
  describe(name);
  if (bytes) setPlayback(false);
}

async function openFile(file) {
  if (!file || busy || document.body.dataset.state !== 'ready') return;
  if (!/\.glb$/i.test(file.name)) return notify('Choose a binary glTF file (.glb).');
  if (file.size > 128 * 1024 * 1024) return notify('Choose a GLB up to 128 MiB.');
  busy = true;
  $('#open').disabled = $('#restore').disabled = true;
  notify('Opening model…', 30000);
  try {
    replaceModel(new Uint8Array(await file.arrayBuffer()), file.name);
  } catch (error) {
    notify('Could not open GLB. ' + (error.message || error), 9000);
  } finally {
    busy = false;
    $('#open').disabled = $('#restore').disabled = false;
  }
}

$('#open').onclick = () => $('#file').click();
$('#file').onchange = e => {
  openFile(e.target.files[0]);
  e.target.value = '';
};
$('#restore').onclick = () => {
  replaceModel();
  setPlayback(!motion.matches);
};
$('#save').onclick = () => {
  const name = $('#name').textContent.replace(/\.glb$/i, '') + '.png';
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
  $('#drop').hidden = false;
  clean(false);
  openFile(e.dataTransfer.files[0]);
});

function clean(on) {
  document.body.classList.toggle('clean', on);
  if (on) {
    $('#info').open = false;
    showPresets(false);
    canvas.focus({ preventScroll: true });
    notify('Click the canvas or press H to show controls.', 2200);
  } else $('#notice').hidden = true;
}

function showPresets(open) {
  $('#presets').hidden = !open;
  $('#lighting').setAttribute('aria-expanded', String(open));
}
$('#lighting').onclick = () => showPresets($('#presets').hidden);
presets.forEach((button, index) => {
  button.onclick = () => {
    light = index;
    for (const item of presets) item.setAttribute('aria-pressed', String(item === button));
    $('#light-name').textContent = button.textContent;
    showPresets(false);
    $('#lighting').focus({ preventScroll: true });
    invalidate();
  };
});
document.addEventListener('pointerdown', e => {
  if (!e.target.closest('.lights')) showPresets(false);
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

function zoom(factor) {
  distance = Math.min(8, Math.max(0.15, distance * factor));
  invalidate();
}
function orbit(dx, dy) {
  yaw = (yaw - dx) % (2 * Math.PI);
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

const shortcuts = {
  h: () => clean(!document.body.classList.contains('clean')),
  l: () => presets[(light + 1) % presets.length].click(),
  o: () => $('#open').click(), s: () => $('#save').click(),
  w: () => $('#wire').click(), r: reset, ' ': () => setPlayback(!playing),
  arrowleft: () => orbit(-0.1, 0), arrowright: () => orbit(0.1, 0),
  arrowup: () => orbit(0, 0.1), arrowdown: () => orbit(0, -0.1),
  '+': () => zoom(0.9), '=': () => zoom(0.9), '-': () => zoom(1 / 0.9),
  escape: () => { showPresets(false); $('#info').open = false; clean(false); },
};
window.addEventListener('keydown', e => {
  if (e.metaKey || e.ctrlKey || e.altKey || document.body.dataset.state !== 'ready') return;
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

try {
  await init();
  size();
  viewer = await Viewer.create(canvas);
  viewer.resize(canvas.width, canvas.height);
  reset();
  setPlayback(!motion.matches);
  if (globalThis.KOMYO_BUNDLE) {
    try {
      const bytes = Uint8Array.from(atob(globalThis.KOMYO_BUNDLE), ch => ch.charCodeAt(0));
      replaceModel(bytes, globalThis.KOMYO_NAME || 'Embedded GLB');
    } catch (error) {
      describe();
      notify('Could not open embedded GLB. ' + (error.message || error), 9000);
    }
  } else describe();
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
