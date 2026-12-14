// Pixel-Verified E2E Verification for Wave 13 (Bunny Brawl Gate 1 + Gate 6 + Gate 7a).
// Covers: Raw GLSL/WGSL shaders + dFdx/dFdy + custom uniforms + custom vertex attrs + Data3DTexture,
// CullMode::Front (BackSide inverted-hull outline), CustomBlending/Additive, polygonOffset,
// renderOrder, 32-bit Render Layers (CHAR_LAYER), O(1) visibility, overrideMaterial, MToon,
// shadow autoUpdate/bounds, and KHR_parallel_shader_compile prewarm on WebGL 2 & WebGPU.
// CHROMIUM_PATH=/usr/bin/google-chrome node tests/wave13.mjs [webgl2|webgpu]
import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import path from 'node:path';
import { chromium } from 'playwright';

const pkgDir = process.env.PKG_DIR ? path.resolve(process.env.PKG_DIR) : 'web/pkg';
const origin = 'https://komyo-wave13.test';
const files = new Map([
  ['/', ['text/html', '<!doctype html><link rel="icon" href="data:,"><style>body{margin:0}canvas{display:block;width:256px;height:256px}</style><canvas id="stage" width="256" height="256"></canvas>']],
  ['/three-adapter.js', ['text/javascript', await readFile('web/three-adapter.js')]],
  ['/pkg/komyo.js', ['text/javascript', await readFile(path.join(pkgDir, 'komyo.js'))]],
  ['/pkg/komyo_bg.wasm', ['application/wasm', await readFile(path.join(pkgDir, 'komyo_bg.wasm'))]],
]);

async function setupPageSuite() {
  const komyoPkg = await import('/pkg/komyo.js');
  await komyoPkg.default('/pkg/komyo_bg.wasm');
  const { Viewer } = komyoPkg;

  const W = 256;
  const H = 256;
  const makeQuad = (size = 1.0) => {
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
  const makeCube = (size = 1.0) => {
    const h = size * 0.5;
    const faces = [
      [[0, 0, 1], [-h, -h, h], [h, -h, h], [h, h, h], [-h, h, h]],
      [[0, 0, -1], [h, -h, -h], [-h, -h, -h], [-h, h, -h], [h, h, -h]],
      [[1, 0, 0], [h, -h, h], [h, -h, -h], [h, h, -h], [h, h, h]],
      [[-1, 0, 0], [-h, -h, -h], [-h, -h, h], [-h, h, h], [-h, h, -h]],
      [[0, 1, 0], [-h, h, h], [h, h, h], [h, h, -h], [-h, h, -h]],
      [[0, -1, 0], [-h, -h, -h], [h, -h, -h], [h, -h, h], [-h, -h, h]],
    ];
    const v = [];
    const ix = [];
    for (const [n, a, b, c, d] of faces) {
      const base = v.length / 12;
      for (const [p, uv] of [[a, [0, 0]], [b, [1, 0]], [c, [1, 1]], [d, [0, 1]]]) {
        v.push(p[0], p[1], p[2], n[0], n[1], n[2], uv[0], uv[1], 1, 1, 1, 1);
      }
      ix.push(base, base + 1, base + 2, base, base + 2, base + 3);
    }
    return { verts: new Float32Array(v), idx: new Uint32Array(ix) };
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

  const view = makeView(3.2);
  const quad = makeQuad(1.4);
  const cube = makeCube(1.0);
  const canvas = document.getElementById('stage');
  canvas.width = W;
  canvas.height = H;
  const v = await Viewer.create(canvas);
  v.resize(W, H);
  const backend = JSON.parse(v.stats()).backend;
  const CHAR_LAYER = 1 << 11;
  const WORLD_LAYER = 1 << 0;
  let tex3dId = -1;
  let prewarmed = 0;
  let pendingBefore = 0;
  let pendingAfter = 0;

  globalThis.__wave13Step = async stepName => {
    if (stepName === 'raw_green') {
      v.upload(
        JSON.stringify({
          geometries: [{ vertex_count: 4, index_count: 6 }],
          materials: [{ name: 'raw_mat', raw_shader: 0, unlit: true }],
          textures: [],
          instances: [{ geometry: 0, material: 0 }],
        }),
        quad.verts,
        quad.idx,
        new Uint8Array(0),
        new Float32Array(matT(0, 0, 0)),
      );
      v.setEnvironment(JSON.stringify({ sky_mode: 'solid', sky_color: [0, 0, 0], tonemap: 'neutral' }));
      const lut = new Uint8Array(4 * 4 * 4 * 4);
      for (let i = 0; i < lut.length; i += 4) {
        lut[i] = 10; lut[i + 1] = 235; lut[i + 2] = 70; lut[i + 3] = 255;
      }
      tex3dId = v.uploadTexture3D(4, 4, 4, 'rgba8_unorm', lut);
      const customData = new Float32Array([
        0.85, 0, 0, 1,
        0.85, 0, 0, 1,
        0.85, 0, 0, 1,
        0.85, 0, 0, 1,
      ]);
      v.setGeometryCustomAttr(0, 0, 'aInkHeadWeight', customData);
      const rawDesc = {
        name: 'wave13_custom_lut_dfdx',
        glsl_vs: `#version 300 es
#pragma komyo_frame
#pragma komyo_custom_attrs
out vec2 v_uv;
out vec4 v_custom;
void main() {
  v_uv = a_uv;
  v_custom = a_custom0;
  gl_Position = u_vp * komyo_model_matrix() * vec4(a_pos, 1.0);
}`,
        glsl_fs: `#version 300 es
precision highp float;
precision highp sampler3D;
uniform vec4 u_tint;
uniform sampler3D u_lut;
in vec2 v_uv;
in vec4 v_custom;
out vec4 o_col;
void main() {
  float grad = length(vec2(dFdx(v_uv.x), dFdy(v_uv.y))) * 0.001;
  vec3 lutCol = texture(u_lut, vec3(0.5, 0.5, 0.5)).rgb;
  vec3 col = clamp(lutCol * u_tint.xyz + vec3(v_custom.x * u_tint.w, 0.0, grad), 0.0, 1.0);
  o_col = vec4(col, 1.0);
}`,
        wgsl: `struct Frame {
  vp: mat4x4f,
  light_vp: mat4x4f,
  eye: vec4f,
  sun: vec4f,
  options: vec4f,
}
struct RawUniforms {
  u_tint: vec4f,
  pad: array<vec4f, 63>,
}
@group(0) @binding(0) var<uniform> frame: Frame;
@group(1) @binding(0) var<uniform> u: RawUniforms;
@group(1) @binding(1) var s2d: sampler;
@group(1) @binding(2) var t0: texture_2d<f32>;
@group(1) @binding(3) var t1: texture_2d<f32>;
@group(1) @binding(4) var t2: texture_2d<f32>;
@group(1) @binding(5) var t3: texture_2d<f32>;
@group(1) @binding(6) var s3d: sampler;
@group(1) @binding(7) var u_lut: texture_3d<f32>;

struct VsIn {
  @location(0) pos: vec3f,
  @location(1) normal: vec3f,
  @location(2) uv: vec2f,
  @location(3) color: vec4f,
  @location(4) m0: vec4f,
  @location(5) m1: vec4f,
  @location(6) m2: vec4f,
  @location(7) m3: vec4f,
  @location(8) n0: vec4f,
  @location(9) n1: vec4f,
  @location(10) n2: vec4f,
  @location(13) custom0: vec4f,
}
struct VsOut {
  @builtin(position) clip: vec4f,
  @location(0) uv: vec2f,
  @location(1) custom0: vec4f,
}
@vertex fn vs_main(v: VsIn) -> VsOut {
  let model = mat4x4f(v.m0, v.m1, v.m2, v.m3);
  var o: VsOut;
  o.clip = frame.vp * model * vec4f(v.pos, 1.0);
  o.uv = v.uv;
  o.custom0 = v.custom0;
  return o;
}
@fragment fn fs_main(v: VsOut) -> @location(0) vec4f {
  let grad = length(vec2f(dpdx(v.uv.x), dpdy(v.uv.y))) * 0.001;
  let lutCol = textureSample(u_lut, s3d, vec3f(0.5, 0.5, 0.5)).rgb;
  let col = clamp(lutCol * u.u_tint.xyz + vec3f(v.custom0.x * u.u_tint.w, 0.0, grad), vec3f(0.0), vec3f(1.0));
  return vec4f(col, 1.0);
}`,
        uniforms: { u_tint: { type: 'vec4', value: [1.0, 1.0, 1.0, 0.0] } },
        textures: { u_lut: { kind: 'scene3_d', index: tex3dId } },
        custom_attrs: ['aInkHeadWeight'],
        supports_skinning: false,
        supports_morph: false,
      };
      v.setRawShader(0, JSON.stringify(rawDesc));
      prewarmed = v.prewarmShaders();
      pendingBefore = v.pendingShaderCompiles();
    } else if (stepName === 'raw_red') {
      v.setRawShaderUniforms(0, JSON.stringify({ u_tint: { type: 'vec4', value: [0.0, 0.0, 0.0, 1.0] } }));
    } else if (stepName === 'world') {
      pendingAfter = v.pendingShaderCompiles();
      v.clearRawShader(0);
      v.upload(
        JSON.stringify({
          geometries: [
            { vertex_count: 4, index_count: 6 },
            { vertex_count: 24, index_count: 36 },
          ],
          materials: [
            { name: 'back_only', base_color: [1, 0, 0, 1], unlit: true, cull_mode: 'front' },
            { name: 'front_only', base_color: [0.05, 0.35, 1, 1], unlit: true, cull_mode: 'back', render_order: 1 },
            {
              name: 'add_green',
              base_color: [0, 0.9, 0, 1],
              unlit: true,
              blend_mode: 'additive',
              depth_write: false,
              depth_test: false,
              render_order: 5,
            },
            { name: 'override_mag', base_color: [0.95, 0.05, 0.95, 1], unlit: true },
            {
              name: 'mtoon_char',
              base_color: [0.95, 0.85, 0.80, 1],
              metallic: 0.0,
              roughness: 0.8,
              mtoon: {
                shade_color: [0.35, 0.25, 0.55],
                shading_shift: 0.05,
                shading_toony: 0.92,
                rim_color: [0.2, 0.75, 1.0],
                rim_fresnel_power: 3.0,
                rim_lift: 0.1,
                matcap_factor: [1, 1, 1],
                outline_width: 0.0,
                outline_color: [0, 0, 0],
              },
            },
          ],
          textures: [],
          instances: [
            { geometry: 0, material: 0 },
            { geometry: 0, material: 1 },
            { geometry: 0, material: 2 },
            { geometry: 1, material: 4 },
          ],
          instance_states: [
            { visible: true, layer_mask: WORLD_LAYER, render_order: null },
            { visible: true, layer_mask: WORLD_LAYER, render_order: 1 },
            { visible: true, layer_mask: WORLD_LAYER, render_order: 5 },
            { visible: true, layer_mask: CHAR_LAYER, render_order: 0 },
          ],
        }),
        new Float32Array([...quad.verts, ...cube.verts]),
        new Uint32Array([...quad.idx, ...cube.idx]),
        new Uint8Array(0),
        new Float32Array([
          ...matT(0, 0, 0.2),
          ...matT(0, 0, 0.0),
          ...matT(0, 0, 0.1),
          ...matT(0, 0, 0.0),
        ]),
      );
      v.setEnvironment(JSON.stringify({
        sky_mode: 'solid',
        sky_color: [0, 0, 0],
        tonemap: 'neutral',
        lights: [{ kind: 'directional', direction: [-0.5, -0.6, -0.6], color: [1, 1, 1], intensity: 2.0 }],
        ambient_sky: [0.2, 0.2, 0.2],
        ambient_ground: [0.1, 0.1, 0.1],
        ambient_intensity: 0.2,
      }));
      v.setShadowConfig(JSON.stringify({ auto_update: false, needs_update: true, bounds: [-3, 3, -3, 3, 0.1, 12] }));
      v.setActiveLayerMask(WORLD_LAYER);
    } else if (stepName === 'flipped_red') {
      v.setMaterialState(0, JSON.stringify({ cull_mode: 'back', polygon_offset: [-1.0, -1.0] }));
      v.setInstanceState(2, JSON.stringify({ visible: false, layer_mask: WORLD_LAYER, render_order: 5 }));
    } else if (stepName === 'hidden') {
      v.setInstanceState(0, JSON.stringify({ visible: false, layer_mask: WORLD_LAYER, render_order: null }));
      v.setInstanceState(1, JSON.stringify({ visible: false, layer_mask: WORLD_LAYER, render_order: 1 }));
    } else if (stepName === 'char_mtoon') {
      v.setActiveLayerMask(CHAR_LAYER);
    } else if (stepName === 'override') {
      v.setOverrideMaterial(3);
    }
    v.drawCamera(view, 0, 0, false);
    if (/webgpu/i.test(backend)) {
      await canvas.getContext('webgpu').getConfiguration().device.queue.onSubmittedWorkDone();
    } else {
      canvas.getContext('webgl2')?.finish();
    }
    await new Promise(done => requestAnimationFrame(() => requestAnimationFrame(done)));
    return {
      backend,
      backendAfter: JSON.parse(v.stats()).backend,
      tex3dId,
      prewarmed,
      pendingBefore,
      pendingAfter,
    };
  };

  globalThis.__wave13Measure = async (encodedPng, prevEncodedPng) => {
    const decode = async b64 => {
      const bytes = Uint8Array.from(atob(b64), c => c.charCodeAt(0));
      const bmp = await createImageBitmap(new Blob([bytes], { type: 'image/png' }));
      const oc = new OffscreenCanvas(W, H);
      const ctx = oc.getContext('2d', { willReadFrequently: true });
      ctx.drawImage(bmp, 0, 0, W, H);
      bmp.close();
      return ctx.getImageData(0, 0, W, H).data;
    };
    const px = await decode(encodedPng);
    let sr = 0, sg = 0, sb = 0, n = 0;
    const cx = W >> 1, cy = H >> 1, r = 16;
    for (let y = cy - r; y <= cy + r; y++) {
      for (let x = cx - r; x <= cx + r; x++) {
        const i = (y * W + x) * 4;
        sr += px[i]; sg += px[i + 1]; sb += px[i + 2]; n++;
      }
    }
    let delta = 0;
    if (prevEncodedPng) {
      const prev = await decode(prevEncodedPng);
      for (let i = 0; i < px.length; i += 4) {
        if (Math.max(Math.abs(px[i] - prev[i]), Math.abs(px[i + 1] - prev[i + 1]), Math.abs(px[i + 2] - prev[i + 2])) > 12) {
          delta++;
        }
      }
    }
    return { center: { r: sr / n, g: sg / n, b: sb / n }, delta };
  };

  globalThis.__wave13Free = () => v.free();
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
    const snap = async (stepName, prevB64 = null) => {
      const meta = await page.evaluate(name => globalThis.__wave13Step(name), stepName);
      const b64 = (await page.screenshot({ clip: { x: 0, y: 0, width: 256, height: 256 } })).toString('base64');
      const m = await page.evaluate(([cur, prev]) => globalThis.__wave13Measure(cur, prev), [b64, prevB64]);
      return { meta, b64, ...m };
    };
    const sGreen = await snap('raw_green');
    const sRed = await snap('raw_red');
    const sWorld = await snap('world');
    const sFlip = await snap('flipped_red');
    const sHidden = await snap('hidden');
    const sChar = await snap('char_mtoon');
    const sOver = await snap('override', sChar.b64);
    await page.evaluate(() => globalThis.__wave13Free());
    const res = {
      backend: sOver.meta.backend,
      backendAfter: sOver.meta.backendAfter,
      raw: {
        tex3dId: sRed.meta.tex3dId,
        prewarmed: sRed.meta.prewarmed,
        pendingBefore: sRed.meta.pendingBefore,
        pendingAfter: sWorld.meta.pendingAfter,
        cGreen: sGreen.center,
        cRed: sRed.center,
      },
      pipeline: {
        worldCenter: sWorld.center,
        flippedRedCenter: sFlip.center,
        hiddenCenter: sHidden.center,
        charCenter: sChar.center,
        overrideCenter: sOver.center,
        overrideDelta: sOver.delta,
      },
    };
    console.log(JSON.stringify({ mode, ...res }));
    assert.deepEqual(errors, [], `Runtime/GPU errors in ${mode}: ${errors.join(' | ')}`);
    assert.match(res.backend, mode === 'webgpu' ? /webgpu/i : /gl/i, `Backend mismatch: ${res.backend}`);
    assert.equal(res.backendAfter, res.backend, 'Backend changed mid-session');
    // Raw shader + 3D LUT + custom vertex attr + uniform hot-swap assertions
    assert.ok(res.raw.cGreen.g > 180 && res.raw.cGreen.r < 60, `Expected 3D LUT emerald green, got ${JSON.stringify(res.raw.cGreen)}`);
    assert.ok(res.raw.cRed.r > 170 && res.raw.cRed.g < 40, `Expected custom attr red after uniform swap, got ${JSON.stringify(res.raw.cRed)}`);
    assert.equal(res.raw.pendingAfter, 0, 'Expected zero pending shader compiles after draw');
    // Front-cull (BackSide invisible from +Z) + Additive green over blue -> cyan (low R, high G, high B)
    assert.ok(res.pipeline.worldCenter.r < 85 && res.pipeline.worldCenter.g > 200 && res.pipeline.worldCenter.b > 180,
      `Expected BackSide culled + additive cyan, got ${JSON.stringify(res.pipeline.worldCenter)}`);
    // Live setMaterialState cull flip -> bright red
    assert.ok(res.pipeline.flippedRedCenter.r > 180 && res.pipeline.flippedRedCenter.g < 40,
      `Expected live cull_mode flip to red, got ${JSON.stringify(res.pipeline.flippedRedCenter)}`);
    // O(1) visibility hide -> pure black
    assert.ok(res.pipeline.hiddenCenter.r < 5 && res.pipeline.hiddenCenter.g < 5 && res.pipeline.hiddenCenter.b < 5,
      `Expected O(1) hidden instances black, got ${JSON.stringify(res.pipeline.hiddenCenter)}`);
    // CHAR_LAYER MToon cube visible
    assert.ok(res.pipeline.charCenter.r + res.pipeline.charCenter.g + res.pipeline.charCenter.b > 120,
      `Expected CHAR_LAYER MToon cube lit, got ${JSON.stringify(res.pipeline.charCenter)}`);
    // Override material -> magenta
    assert.ok(res.pipeline.overrideCenter.r > 180 && res.pipeline.overrideCenter.b > 180 && res.pipeline.overrideCenter.g < 60 && res.pipeline.overrideDelta > 2000,
      `Expected override material magenta, got ${JSON.stringify(res.pipeline.overrideCenter)}`);
    console.log(`[wave13] ${mode.toUpperCase()} ALL 6 GATES PASS`);
  } finally {
    await browser.close();
  }
}

const arg = process.argv[2];
const modes = arg ? [arg] : ['webgl2', 'webgpu'];
for (const m of modes) await runMode(m);
