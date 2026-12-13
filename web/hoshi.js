import init, { Hoshi, Viewer } from './pkg/komyo.js';

const $ = id => document.getElementById(id);
const canvas = $('canvas');
const reduced = matchMedia('(prefers-reduced-motion: reduce)');
let viewer, game, audio, last = 0, pending = 0, finish = 0;
let state = 'loading';
const controls = ['left', 'action', 'right', 'sound'].map($);

function cue(freq, length = 0.1) {
  if (!audio || $('sound').getAttribute('aria-pressed') !== 'true') return;
  const osc = audio.createOscillator(), gain = audio.createGain();
  const t = audio.currentTime;
  osc.frequency.value = freq;
  gain.gain.setValueAtTime(0, t);
  gain.gain.linearRampToValueAtTime(0.06, t + 0.012);
  gain.gain.exponentialRampToValueAtTime(0.0001, t + length);
  osc.connect(gain).connect(audio.destination);
  osc.start(t);
  osc.stop(t + length);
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
  if (reduced.matches) viewer.draw(0, 0.12, 0.94 * fit, 0, 2, false);
  else viewer.draw(game.yaw(), game.pitch(), game.distance() * fit, 0, 2, false);
}

function frame(now) {
  pending = 0;
  try {
    const dt = last ? Math.min(80, now - last) : 0;
    last = now;
    const beat = game.beat(), caught = game.caught();
    game.step(viewer, dt);
    draw();
    if (game.beat() !== beat) {
      const hit = game.caught() !== caught;
      $('beats').children[beat].className = hit ? 'hit' : 'miss';
      $('count').textContent = String(game.caught()).padStart(2, '0');
      if (hit) cue([523, 587, 659, 784, 880][game.lane() + 2], 0.38);
    }
    if (game.beat() === game.total()) {
      finish += dt;
      if (finish >= 450) {
        const praise = game.caught() === game.total() ? 'Perfect flight!' : 'Flight complete.';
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
  }
  last = 0;
  status('playing', 'Pause', 'Tap either side or use the arrow keys.');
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
  if (game.lane() !== from) cue(direction === -1 ? 220 : 294);
}

$('action').onclick = toggle;
$('left').onclick = () => move(-1);
$('right').onclick = () => move(1);
$('sound').onclick = () => {
  const enabled = $('sound').getAttribute('aria-pressed') !== 'true';
  $('sound').setAttribute('aria-pressed', String(enabled));
  if (enabled) { unlockSound(); cue(523); }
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
  try { resize(); draw(); } catch (err) { fail(err); }
});

try {
  await init();
  resize();
  viewer = await Viewer.create(canvas);
  game = new Hoshi(viewer);
  resize();
  draw();
  $('total').textContent = '/ ' + game.total();
  for (let i = 0; i < game.total(); i++) $('beats').append(document.createElement('i'));
  controls.forEach(button => { button.disabled = false; });
  status('ready', 'Start flight', 'Catch falling stars with the arrow keys or a tap on either side.');
} catch (err) { fail(err); }
