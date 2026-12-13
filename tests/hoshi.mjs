// Exercise a complete offline game using real input and a software graphics adapter.
import assert from 'node:assert/strict';
import { mkdir } from 'node:fs/promises';
import { resolve } from 'node:path';
import { pathToFileURL } from 'node:url';
import { chromium } from 'playwright';

const gpu = process.argv[2] === 'webgpu';
const args = ['--enable-unsafe-swiftshader', '--use-angle=swiftshader', '--ignore-gpu-blocklist',
  '--disable-dev-shm-usage', ...(gpu ? ['--enable-unsafe-webgpu', '--enable-features=Vulkan',
    '--use-vulkan=swiftshader'] : ['--disable-webgpu'])];
const browser = await chromium.launch({ executablePath: process.env.CHROMIUM_PATH, args });
try {
  const page = await browser.newPage({ viewport: { width: 420, height: 680 }, hasTouch: true, offline: true });
  const errors = [];
  page.on('pageerror', e => errors.push(e.message.slice(0, 300)));
  page.on('request', r => { if (!/^(file|blob|data):/.test(r.url())) errors.push('External request'); });
  page.on('console', m => { if (m.type() === 'error') errors.push(m.text().slice(0, 300)); });
  if (!gpu) await page.addInitScript(() => { delete Navigator.prototype.gpu; });
  await page.goto(pathToFileURL(resolve('dist/hoshi.html')).href);
  const state = async wanted => {
    await page.waitForFunction(s => [s, 'error'].includes(document.body.dataset.state), wanted, { timeout: 120000 });
    assert.equal(await page.getAttribute('body', 'data-state'), wanted, await page.textContent('#hint'));
  };
  await state('ready');
  await mkdir('target/qa', { recursive: true });
  const capture = async stage => {
    if (gpu) await page.evaluate(async () => {
      await document.querySelector('canvas').getContext('webgpu').getConfiguration().device.queue.onSubmittedWorkDone();
      await new Promise(resolve => requestAnimationFrame(() => requestAnimationFrame(resolve)));
    });
    await page.screenshot({path: 'target/qa/hoshi-' + (gpu ? 'webgpu' : 'webgl2') + '-' + stage + '.png'});
  };
  await capture('ready');
  const sound = await page.getAttribute('#sound', 'aria-pressed');
  await page.tap('#sound');
  assert.notEqual(await page.getAttribute('#sound', 'aria-pressed'), sound);
  await page.keyboard.press('ArrowRight');
  await state('playing');
  await page.waitForFunction(() => document.querySelector('#beats .hit'), null, {timeout: 60000});
  await page.tap('#action');
  await state('paused');
  const score = await page.textContent('#count');
  assert.ok(Number(score) >= 1);
  await capture('paused');
  await page.tap('#action');
  await page.tap('#left');
  await state('finished');
  assert.equal(await page.locator('#beats .hit, #beats .miss').count(), 12);
  await capture('finished');
  await page.tap('#action');
  await state('playing');
  assert.equal(await page.textContent('#count'), '00');
  await page.tap('#action');
  await state('paused');
  assert.deepEqual(errors, []);
  console.log('Hoshi passed input, catch, pause, finish and restart on ' + (gpu ? 'WebGPU' : 'WebGL 2'));
} finally {
  await browser.close();
}
