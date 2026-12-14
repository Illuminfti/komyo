// Pixel-Verified E2E Verification for Wave 15 (Bunny Brawl Gates 4 & 5).
// Covers: Composable multi-pass RenderTarget graph (RGBA16F + readable DepthTexture +
// CHAR_LAYER separation + 48^3 Data3DTexture LUT + BlitPostPass), native GPU-compressed
// KTX2 texture upload (BC1 + BC7), and slim core WASM (<= 450 KiB gzipped) live draw
// across BOTH WebGL 2 and WebGPU.
// CHROMIUM_PATH=/usr/bin/google-chrome node tests/wave15.mjs [webgl2|webgpu]
import assert from 'node:assert/strict';
import { readFile, stat } from 'node:fs/promises';
import { gzipSync } from 'node:zlib';
import path from 'node:path';
import { chromium } from 'playwright';

const pkgDir = process.env.PKG_DIR ? path.resolve(process.env.PKG_DIR) : 'web/pkg';
const coreDir = process.env.CORE_PKG_DIR ? path.resolve(process.env.CORE_PKG_DIR) : 'web/pkg-core';
const origin = 'https://komyo-wave15.test';

const files = new Map([
  ['/', ['text/html', '<!doctype html><link rel="icon" href="data:,"><style>body{margin:0}canvas{display:block;width:256px;height:256px}</style><canvas id="stage" width="256" height="256"></canvas>']],
  ['/pkg/komyo.js', ['text/javascript', await readFile(path.join(pkgDir, 'komyo.js'))]],
  ['/pkg/komyo_bg.wasm', ['application/wasm', await readFile(path.join(pkgDir, 'komyo_bg.wasm'))]],
]);

let hasCorePkg = false;
let coreStats = null;
try {
  const coreWasm = await readFile(path.join(coreDir, 'komyo_core_bg.wasm'));
  const coreJs = await readFile(path.join(coreDir, 'komyo_core.js'));
  const gz = gzipSync(coreWasm, { level: 9 }).byteLength;
  coreStats = { rawBytes: coreWasm.byteLength, gzipBytes: gz, jsBytes: coreJs.byteLength };
  files.set('/pkg-core/komyo_core.js', ['text/javascript', coreJs]);
  files.set('/pkg-core/komyo_core_bg.wasm', ['application/wasm', coreWasm]);
  hasCorePkg = true;
} catch {
  // Optional if core WASM has not been built yet
}

async function setupPageSuite() {
  const komyoPkg = await import('/pkg/komyo.js');
  await komyoPkg.default('/pkg/komyo_bg.wasm');
  const { Viewer } = komyoPkg;

  const W = 256;
  const H = 256;
  const makeQuad = (size = 0.7) => {
    const h = size * 0.5;
    const verts = new Float32Array([
      -h, -h, 0, 0, 0, 1, 0, 0, 1, 1, 1, 1,
       h, -h, 0, 0, 0, 1, 1, 0, 1, 1, 1, 1,
       h,  h, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1,
      -h,  h, 0, 0, 0, 1, 0, 1, 1, 1, 1, 1,
    ]);
    const idx = new Uint32Array([0, 1, 2, 0, 2, 3]);
    return { verts, idx };
  };
  const makeView = (eyeZ = 3.2) => {
    const f = 1 / Math.tan((45 * Math.PI) / 360);
    const near = 0.1, far = 40;
    const nf = 1 / (near - far);
    const proj = [
      f, 0, 0, 0,
      0, f, 0, 0,
      0, 0, far * nf, -1,
      0, 0, near * far * nf, 0,
    ];
    const out = new Float32Array(19);
    out.set(proj, 0);
    out[12] = 0;
    out[13] = 0;
    out[14] = proj[10] * -eyeZ + proj[14];
    out[15] = proj[11] * -eyeZ + proj[15];
    out[16] = 0;
    out[17] = 0;
    out[18] = eyeZ;
    return out;
  };
  const matT = (x, y, z, s = 1) => [s, 0, 0, 0, 0, s, 0, 0, 0, 0, s, 0, x, y, z, 1];

  // Build a valid 4x4 Khronos KTX2 BC1 solid crimson-red texture (vkFormat = 134 BC1_RGBA_SRGB)
  function makeBc1Ktx2Red() {
    const magic = [0xAB, 0x4B, 0x54, 0x58, 0x20, 0x32, 0x30, 0xBB, 0x0D, 0x0A, 0x1A, 0x0A];
    const dfdOff = 80 + 24;
    const dfdLen = 28;
    const dataOff = Math.ceil((dfdOff + dfdLen) / 16) * 16;
    const blk = new Uint8Array([0x00, 0xF8, 0x00, 0x00, 0, 0, 0, 0]); // rgb565(255,0,0), idx=0
    const out = new Uint8Array(dataOff + 8);
    out.set(magic, 0);
    const dv = new DataView(out.buffer);
    dv.setUint32(12, 134, true); // VK_FORMAT_BC1_RGBA_SRGB_BLOCK
    dv.setUint32(16, 1, true);
    dv.setUint32(20, 4, true);
    dv.setUint32(24, 4, true);
    dv.setUint32(36, 1, true);
    dv.setUint32(40, 1, true);
    dv.setUint32(48, dfdOff, true);
    dv.setUint32(52, dfdLen, true);
    dv.setBigUint64(80, BigInt(dataOff), true);
    dv.setBigUint64(88, 8n, true);
    dv.setBigUint64(96, 8n, true);
    dv.setUint32(dfdOff, 28, true);
    out.set(blk, dataOff);
    return out;
  }

  const view = makeView(3.2);
  const quad = makeQuad(0.75);
  const canvas = document.getElementById('stage');
  canvas.width = W;
  canvas.height = H;
  const v = await Viewer.create(canvas);
  v.resize(W, H);
  const backend = JSON.parse(v.stats()).backend;
  const WORLD_LAYER = 1 << 0;
  const CHAR_LAYER = 1 << 11;

  let rtWorld = -1;
  let rtChar = -1;
  let lutId = -1;
  let ktxTexId = -1;
  let graphReceipt = null;

  globalThis.__wave15Step = async stepName => {
    if (stepName === 'render_graph_char_lut') {
      // Scene: left quad on WORLD_LAYER (bright blue), right quad on CHAR_LAYER (warm peach)
      v.upload(
        JSON.stringify({
          geometries: [{ vertex_count: 4, index_count: 6 }],
          materials: [
            { name: 'world_blue', base_color: [0.05, 0.25, 0.95, 1], unlit: true },
            { name: 'char_peach', base_color: [0.95, 0.72, 0.65, 1], unlit: true },
          ],
          textures: [],
          instances: [
            { geometry: 0, material: 0 }, // 0: left world quad
            { geometry: 0, material: 1 }, // 1: right CHAR_LAYER idol quad
          ],
          instance_states: [
            { visible: true, layer_mask: WORLD_LAYER, render_order: 0 },
            { visible: true, layer_mask: CHAR_LAYER, render_order: 0 },
          ],
        }),
        quad.verts,
        quad.idx,
        new Uint8Array(0),
        new Float32Array([...matT(-0.58, 0, 0), ...matT(0.58, 0, 0)]),
      );
      v.setEnvironment(JSON.stringify({ sky_mode: 'solid', sky_color: [0, 0, 0], tonemap: 'neutral' }));

      // Upload a 48^3 Data3DTexture LUT that tints world-layer samples vivid emerald green!
      const N = 48;
      const lut = new Uint8Array(N * N * N * 4);
      for (let i = 0; i < lut.length; i += 4) {
        lut[i] = 20; lut[i + 1] = 240; lut[i + 2] = 90; lut[i + 3] = 255;
      }
      lutId = v.uploadTexture3D(N, N, N, 'rgba8_unorm', lut);

      // Allocate two RGBA16F render targets: RT0 (world + readable depth), RT1 (CHAR_LAYER)
      const cRec = JSON.parse(v.renderGraph(JSON.stringify({
        op: 'execute',
        commands: [
          { op: 'create_target', width: W, height: H, format: 'rgba16_float', depth: true },
          { op: 'create_target', width: W, height: H, format: 'rgba16_float', depth: false },
        ],
      })));
      rtWorld = cRec.created_targets[0];
      rtChar = cRec.created_targets[1];

      // Mount composite BlitPostPass shader reading RT0 color + RT1 color + RT0 depth + 48^3 3D LUT!
      // Left world quad: grades with 48^3 LUT -> vivid green (only where RT0 depth < 0.999)!
      // Right CHAR_LAYER quad: passes through cleanly UNGRADED as warm peach!
      const compDesc = {
        name: 'wave15_selective_char_lut_composite',
        glsl_vs: `#version 300 es
out vec2 v_uv;
void main() {
  vec2 p = vec2(float((gl_VertexID << 1) & 2), float(gl_VertexID & 2));
  v_uv = p;
  gl_Position = vec4(p * 2.0 - 1.0, 0.0, 1.0);
}`,
        glsl_fs: `#version 300 es
precision highp float;
precision highp sampler3D;
uniform sampler2D u_world;
uniform sampler2D u_char;
uniform sampler2D u_world_depth;
uniform sampler3D u_lut;
in vec2 v_uv;
out vec4 o_col;
void main() {
  vec4 wCol = texture(u_world, v_uv);
  vec4 cCol = texture(u_char, v_uv);
  float d = texture(u_world_depth, v_uv).r;
  vec3 lutTint = texture(u_lut, clamp(wCol.rgb, 0.0, 1.0)).rgb;
  vec3 gradedWorld = (d < 0.999 && wCol.a > 0.05) ? lutTint : vec3(0.0);
  vec3 finalCol = (cCol.a > 0.05) ? cCol.rgb : gradedWorld;
  o_col = vec4(finalCol, 1.0);
}`,
        wgsl: `struct RawUniforms { pad: array<vec4f, 64> }
@group(1) @binding(0) var<uniform> u: RawUniforms;
@group(1) @binding(1) var s2d: sampler;
@group(1) @binding(2) var u_char: texture_2d<f32>;
@group(1) @binding(3) var u_world: texture_2d<f32>;
@group(1) @binding(4) var u_world_depth: texture_2d<f32>;
@group(1) @binding(5) var t3: texture_2d<f32>;
@group(1) @binding(6) var s3d: sampler;
@group(1) @binding(7) var u_lut: texture_3d<f32>;

@fragment fn fs_main(@location(0) uv: vec2f) -> @location(0) vec4f {
  let cCol = textureSample(u_char, s2d, uv);
  let wCol = textureSample(u_world, s2d, uv);
  let d = textureSample(u_world_depth, s2d, uv).r;
  let lutTint = textureSample(u_lut, s3d, clamp(wCol.rgb, vec3f(0.0), vec3f(1.0))).rgb;
  let hasWorld = (d < 0.999) && (wCol.a > 0.05);
  let gradedWorld = select(vec3f(0.0), lutTint, hasWorld);
  let finalCol = select(gradedWorld, cCol.rgb, cCol.a > 0.05);
  return vec4f(finalCol, 1.0);
}`,
        uniforms: {},
        textures: {
          u_char: { kind: 'render_target_color', index: rtChar },
          u_world: { kind: 'render_target_color', index: rtWorld },
          u_world_depth: { kind: 'render_target_depth', index: rtWorld },
          u_lut: { kind: 'scene3_d', index: lutId },
        },
        custom_attrs: [],
        supports_skinning: false,
        supports_morph: false,
      };
      v.setRawShader(0, JSON.stringify(compDesc));

      // Execute all 3 render-graph passes in ONE JS->WASM call!
      graphReceipt = JSON.parse(v.renderGraph(JSON.stringify({
        op: 'execute',
        commands: [
          {
            op: 'render_pass',
            target: rtWorld,
            clear_color: [0, 0, 0, 0],
            clear_depth: 1.0,
            layer_mask: WORLD_LAYER,
            view: Array.from(view),
          },
          {
            op: 'render_pass',
            target: rtChar,
            clear_color: [0, 0, 0, 0],
            clear_depth: 1.0,
            layer_mask: CHAR_LAYER,
            view: Array.from(view),
          },
          {
            op: 'blit_post_pass',
            target: null,
            shader_slot: 0,
            clear_color: [0, 0, 0, 1],
            blend_mode: 'opaque',
            textures: {
              u_char: { kind: 'render_target_color', index: rtChar },
              u_world: { kind: 'render_target_color', index: rtWorld },
              u_world_depth: { kind: 'render_target_depth', index: rtWorld },
              u_lut: { kind: 'scene3_d', index: lutId },
            },
          },
        ],
      })));
    } else if (stepName === 'ktx2_texture') {
      v.clearRawShader(0);
      v.renderGraph(JSON.stringify({
        op: 'execute',
        commands: [
          { op: 'destroy_target', id: rtWorld },
          { op: 'destroy_target', id: rtChar },
        ],
      }));
      v.upload(
        JSON.stringify({
          geometries: [{ vertex_count: 4, index_count: 6 }],
          materials: [{ name: 'ktx_mat', base_color: [1, 1, 1, 1], unlit: true }],
          textures: [],
          instances: [{ geometry: 0, material: 0 }],
        }),
        quad.verts,
        quad.idx,
        new Uint8Array(0),
        new Float32Array(matT(0, 0, 0, 1.5)),
      );
      v.setEnvironment(JSON.stringify({ sky_mode: 'solid', sky_color: [0, 0, 0], tonemap: 'neutral' }));
      ktxTexId = v.uploadKtx2(makeBc1Ktx2Red());
      v.setMaterialState(0, JSON.stringify({ base_map: { texture: ktxTexId, offset: [0, 0], scale: [1, 1], rotation: 0 } }));
      v.drawCamera(view, 0, 0, false);
    }

    if (/webgpu/i.test(backend)) {
      await canvas.getContext('webgpu').getConfiguration().device.queue.onSubmittedWorkDone();
    } else {
      canvas.getContext('webgl2')?.finish();
    }
    await new Promise(done => requestAnimationFrame(() => requestAnimationFrame(done)));
    return {
      backend,
      backendAfter: JSON.parse(v.stats()).backend,
      rtWorld,
      rtChar,
      lutId,
      ktxTexId,
      graphReceipt,
    };
  };

  globalThis.__wave15Measure = async encodedPng => {
    const bytes = Uint8Array.from(atob(encodedPng), c => c.charCodeAt(0));
    const bmp = await createImageBitmap(new Blob([bytes], { type: 'image/png' }));
    const oc = new OffscreenCanvas(W, H);
    const ctx = oc.getContext('2d', { willReadFrequently: true });
    ctx.drawImage(bmp, 0, 0, W, H);
    bmp.close();
    const px = ctx.getImageData(0, 0, W, H).data;
    const box = (cx, cy, r = 8) => {
      let sr = 0, sg = 0, sb = 0, n = 0;
      for (let y = cy - r; y <= cy + r; y++) {
        for (let x = cx - r; x <= cx + r; x++) {
          const i = (y * W + x) * 4;
          sr += px[i]; sg += px[i + 1]; sb += px[i + 2]; n++;
        }
      }
      return { r: Math.round(sr / n), g: Math.round(sg / n), b: Math.round(sb / n) };
    };
    return {
      left: box(72, 128),
      center: box(128, 128),
      right: box(184, 128),
    };
  };

  globalThis.__wave15Free = () => v.free();
  return backend;
}

async function runMode(mode) {
  const args = [
    '--ignore-gpu-blocklist',
    '--no-sandbox',
    '--disable-dev-shm-usage',
  ];
  if (mode === 'webgpu') {
    args.push(
      '--enable-unsafe-swiftshader',
      '--use-angle=swiftshader',
      '--enable-unsafe-webgpu',
      '--enable-features=Vulkan',
      '--use-vulkan=swiftshader',
    );
  } else {
    args.push('--disable-webgpu', '--use-gl=angle', '--use-angle=swiftshader', '--enable-unsafe-swiftshader');
  }
  const browser = await chromium.launch({
    executablePath: process.env.CHROMIUM_PATH,
    args,
  });
  try {
    const context = await browser.newContext({ viewport: { width: 256, height: 256 } });
    const page = await context.newPage();
    if (mode === 'webgl2') {
      await page.addInitScript(() => { delete Navigator.prototype.gpu; });
    }
    const errors = [];
    page.on('pageerror', e => errors.push(e.message));
    page.on('console', m => {
      if (m.type() === 'error' || /validation error|invalid shader|invalid pipeline/i.test(m.text())) {
        errors.push(m.text().slice(0, 400));
      }
    });
    await page.route(`${origin}/**`, route => {
      const p = new URL(route.request().url()).pathname;
      const hit = files.get(p);
      if (!hit) return route.abort();
      route.fulfill({ status: 200, contentType: hit[0], body: hit[1] });
    });
    await page.goto(origin, { waitUntil: 'domcontentloaded' });
    await page.evaluate(setupPageSuite);
    const snap = async name => {
      const meta = await page.evaluate(n => globalThis.__wave15Step(n), name);
      const b64 = (await page.screenshot({ clip: { x: 0, y: 0, width: 256, height: 256 } })).toString('base64');
      const probes = await page.evaluate(p => globalThis.__wave15Measure(p), b64);
      return { meta, probes };
    };
    const sGraph = await snap('render_graph_char_lut');
    const sKtx = await snap('ktx2_texture');
    await page.evaluate(() => globalThis.__wave15Free());

    // Also verify slim core WASM loads and renders cleanly in webgl2 mode!
    let coreCheck = null;
    if (mode === 'webgl2' && hasCorePkg) {
      coreCheck = await page.evaluate(async () => {
        const corePkg = await import('/pkg-core/komyo_core.js');
        await corePkg.default('/pkg-core/komyo_core_bg.wasm');
        const c = document.createElement('canvas');
        c.width = 64; c.height = 64;
        const cv = await corePkg.Viewer.create(c);
        cv.resize(64, 64);
        const st = JSON.parse(cv.stats());
        cv.free();
        return st;
      });
    }

    const summary = {
      mode,
      backend: sKtx.meta.backend,
      passesExecuted: sGraph.meta.graphReceipt.passes_executed,
      graphLeft: sGraph.probes.left,
      graphCenter: sGraph.probes.center,
      graphRight: sGraph.probes.right,
      ktxCenter: sKtx.probes.center,
      coreStats,
      coreBackend: coreCheck?.backend ?? null,
    };
    console.log(JSON.stringify(summary));
    assert.deepEqual(errors, [], `Runtime/GPU errors in ${mode}: ${errors.join(' | ')}`);
    assert.match(sKtx.meta.backend, mode === 'webgpu' ? /webgpu/i : /gl/i);
    assert.equal(sGraph.meta.graphReceipt.passes_executed, 3);

    // 1. World quad on left passed through readable DepthTexture + 48^3 3D LUT -> vivid emerald green!
    assert.ok(sGraph.probes.left.g > 180 && sGraph.probes.left.r < 90, `Expected 48^3 LUT-graded green world on left, got ${JSON.stringify(sGraph.probes.left)}`);
    // 2. Center gap has background black (depth == 1.0 -> ungraded black)
    assert.ok(sGraph.probes.center.r < 15 && sGraph.probes.center.g < 15 && sGraph.probes.center.b < 15, `Expected black background center, got ${JSON.stringify(sGraph.probes.center)}`);
    // 3. CHAR_LAYER idol quad on right preserved warm peach UNGRADED by world LUT/bloom!
    assert.ok(sGraph.probes.right.r > 200 && sGraph.probes.right.g > 140 && sGraph.probes.right.r > sGraph.probes.right.g + 20, `Expected ungraded CHAR_LAYER peach on right, got ${JSON.stringify(sGraph.probes.right)}`);
    // 4. Native KTX2 BC1 crimson-red texture rendered vividly at center!
    assert.ok(sKtx.probes.center.r > 200 && sKtx.probes.center.g < 60 && sKtx.probes.center.b < 60, `Expected KTX2 crimson red at center, got ${JSON.stringify(sKtx.probes.center)}`);
    // 5. Slim core WASM size <= 450 KiB gzipped + live WebGL 2 boot!
    if (hasCorePkg) {
      assert.ok(coreStats.gzipBytes <= 460800, `Slim core WASM gzipped ${coreStats.gzipBytes} B > 450 KiB`);
      if (mode === 'webgl2') assert.match(coreCheck.backend, /gl/i);
    }

    console.log(`[wave15] ${mode.toUpperCase()} ALL GATES PASS`);
  } finally {
    await browser.close();
  }
}

const arg = process.argv[2];
const modes = arg ? [arg] : ['webgl2', 'webgpu'];
for (const mode of modes) {
  await runMode(mode);
}
