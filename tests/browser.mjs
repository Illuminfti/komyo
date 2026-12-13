// Run from the repo root after packaging dist/komyo.html. No dev server.
// CHROMIUM_PATH=/path/to/chromium node tests/browser.mjs [webgpu|webgl2]
import assert from 'node:assert/strict';
import { mkdir, readFile } from 'node:fs/promises';
import { resolve } from 'node:path';
import { pathToFileURL } from 'node:url';
import { chromium } from 'playwright';

const url = pathToFileURL(resolve('dist/komyo.html')).href;
const output = 'target/qa';
await mkdir(output, { recursive: true });

const frames = (page, n = 2) => page.evaluate(async count => {
  for (let i = 0; i < count; i++) await new Promise(requestAnimationFrame);
}, n);

// Compare the subject, excluding the chrome and the notification area.
async function sample(page, png) {
  return page.evaluate(async encoded => {
    const bytes = Uint8Array.from(atob(encoded), c => c.charCodeAt(0));
    const bitmap = await createImageBitmap(new Blob([bytes], { type: 'image/png' }));
    const ctx = new OffscreenCanvas(80, 80).getContext('2d');
    const side = Math.min(bitmap.width, bitmap.height) * 0.62;
    ctx.drawImage(bitmap, (bitmap.width - side) / 2, (bitmap.height - side) / 2,
      side, side, 0, 0, 80, 80);
    bitmap.close();
    const rgba = ctx.getImageData(0, 0, 80, 80).data;
    return Array.from(rgba.filter((_, i) => i % 4 !== 3));
  }, png.toString('base64'));
}

function delta(a, b) {
  return a.reduce((sum, channel, i) => sum + Math.abs(channel - b[i]), 0) / a.length;
}

async function check(page, mode, mobile) {
  const size = mobile ? 'mobile' : 'desktop';
  const base = output + '/' + mode + '-' + size;
  const errors = [], external = [];
  page.on('pageerror', e => errors.push(e.message));
  page.on('console', m => {
    if (m.type() === 'error' || /validation error|invalid shader|invalid pipeline/i.test(m.text())) {
      errors.push(m.text().slice(0, 400));
    }
  });
  page.on('request', r => {
    if (!/^(file|blob|data):/.test(r.url())) external.push(r.url().slice(0, 150));
  });
  if (mode === 'webgl2') {
    await page.addInitScript(() => { delete Navigator.prototype.gpu; });
  }
  const shot = async label => {
    // Let the viewer submit its next draw, then the compositor present it.
    await frames(page);
    if (mode === 'webgpu') {
      await page.evaluate(() => document.querySelector('#canvas')
        .getContext('webgpu').getConfiguration().device.queue.onSubmittedWorkDone());
      await frames(page);
    }
    const path = label ? base + '-' + label + '.png' : undefined;
    return sample(page, await page.screenshot({ path, timeout: 60000 }));
  };
  const button = selector => mobile ? page.tap(selector) : page.click(selector);
  try {
    await page.goto(url, { waitUntil: 'domcontentloaded', timeout: 60000 });
    await page.waitForFunction(() => document.body.dataset.state !== 'loading', null, { timeout: 90000 });
    assert.equal(await page.getAttribute('body', 'data-state'), 'ready', await page.textContent('#startup'));
    assert.equal(await page.textContent('#name'), 'Armillary');
    const backend = await page.textContent('#backend');
    assert.match(backend, mode === 'webgpu' ? /webgpu/i : /gl/i);
    assert.equal(await page.getAttribute('#play', 'aria-label'), 'Play motion');
    const counts = {};
    for (const id of ['instances', 'draws', 'triangles']) {
      counts[id] = Number((await page.textContent('#' + id)).replaceAll(',', ''));
      assert.ok(counts[id] > 0, 'Expected nonzero ' + id);
    }
    const overflow = await page.evaluate(() => Array.from(
      document.querySelectorAll('h1, h2, button, summary'),
    ).filter(e => {
      const r = e.getBoundingClientRect();
      return r.width && (r.left < 0 || r.right > innerWidth + 1 || r.bottom > innerHeight + 1);
    }).map(e => e.id || e.tagName));
    assert.deepEqual(overflow, [], 'Controls outside viewport');
    const initial = await shot('studio');
    assert.ok(Math.max(...initial) - Math.min(...initial) > 40, 'Blank viewer');
    assert.ok(delta(initial, await shot()) < 0.05, 'Paused model moved');
    await button('#play');
    await frames(page, 5);
    await button('#play');
    const paused = await shot();
    const motion = delta(initial, paused);
    assert.ok(motion > 0.02, 'Play did not animate the model');
    if (!mobile) {
      const { width, height } = page.viewportSize();
      await page.mouse.move(width / 2, height / 2);
      await page.mouse.down();
      await page.mouse.move(width / 2 + 120, height / 2 + 35, { steps: 3 });
      await page.mouse.up();
      const turned = await shot();
      assert.ok(delta(turned, paused) > 1, 'Orbit did not move the camera');
      await page.mouse.wheel(0, 170);
      assert.ok(delta(turned, await shot()) > 1, 'Wheel did not zoom');
    }
    await button('#reset');
    assert.ok(delta(initial, await shot()) < 0.1, 'Reset did not reproduce the initial view');
    await button('#wire');
    assert.equal(await page.getAttribute('#wire', 'aria-pressed'), 'true');
    assert.ok(delta(initial, await shot('wire')) > 1, 'Wireframe has no visible effect');
    await button('#wire');
    await button('#lighting');
    await button('[data-light="3"]');
    assert.equal(await page.textContent('#light-name'), 'Ink');
    const ink = await shot('ink');
    assert.ok(delta(initial, ink) > 1, 'Ink has no visible effect');
    await page.setInputFiles('#file', {
      name: 'invalid.glb', mimeType: 'model/gltf-binary', buffer: Buffer.from('not a GLB'),
    });
    await page.waitForFunction(() => document.querySelector('#notice').textContent.includes('Could not open GLB'));
    await button('#notice button');
    assert.ok(delta(ink, await shot()) < 0.1, 'Invalid GLB replaced the current model');
    await button('#clean');
    assert.ok(await page.isHidden('header'));
    await button('#canvas');
    assert.ok(await page.isVisible('header'));
    if (!mobile) {
      const pending = page.waitForEvent('download');
      await button('#save');
      const path = base + '-export.png';
      await (await pending).saveAs(path);
      const exported = await sample(page, await readFile(path));
      assert.ok(delta(ink, exported) < 2, 'Export differs from displayed model');
    }
    assert.deepEqual(external, [], 'Standalone viewer attempted external fetches');
    assert.deepEqual(errors, [], 'Browser errors');
    console.log(JSON.stringify({ mode, size, backend, counts, motion }));
  } catch (error) {
    console.error({ mode, size, errors, external });
    await page.screenshot({ path: base + '-failure.png', timeout: 10000 }).catch(() => {});
    throw error;
  }
}

for (const mode of process.argv[2] ? [process.argv[2]] : ['webgpu', 'webgl2']) {
  assert.ok(['webgpu', 'webgl2'].includes(mode), 'Expected webgpu or webgl2');
  const args = ['--enable-unsafe-swiftshader', '--use-angle=swiftshader', '--ignore-gpu-blocklist',
    '--disable-dev-shm-usage'];
  if (mode === 'webgpu') args.push('--enable-unsafe-webgpu', '--enable-features=Vulkan', '--use-vulkan=swiftshader');
  else args.push('--disable-webgpu');
  const browser = await chromium.launch({
    executablePath: process.env.CHROMIUM_PATH || process.env.PLAYWRIGHT_CHROMIUM_EXECUTABLE_PATH,
    args,
  });
  try {
    for (const mobile of [false, true]) {
      const page = await browser.newPage({
        viewport: mobile ? { width: 390, height: 844 } : { width: 1120, height: 700 },
        reducedMotion: 'reduce', offline: true, isMobile: mobile, hasTouch: mobile,
      });
      try { await check(page, mode, mobile); }
      finally { await page.close(); }
    }
  } finally { await browser.close(); }
}
