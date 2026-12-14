// Pixel-Verified E2E Verification for Wave 14 (Bunny Brawl Gates 2 & 3).
// Covers: Simultaneous GPU skinning + 65 sparse GPU morph targets, O(1) streaming
// updateGeometryVertices (120 Hz cloth), O(1) live mutateScene (add/remove/material swap/
// dynamic InstancedMesh.count), runtime sidecar SkinnedMesh attached onto an existing actor
// skeleton, and VRM 1.0 native MToon + SpringBone physics + FirstPerson layer masks
// across BOTH WebGL 2 and WebGPU.
// CHROMIUM_PATH=/usr/bin/google-chrome node tests/wave14.mjs [webgl2|webgpu]
import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import path from 'node:path';
import { chromium } from 'playwright';

const pkgDir = process.env.PKG_DIR ? path.resolve(process.env.PKG_DIR) : 'web/pkg';
const origin = 'https://komyo-wave14.test';
const files = new Map([
  ['/', ['text/html', '<!doctype html><link rel="icon" href="data:,"><style>body{margin:0}canvas{display:block;width:256px;height:256px}</style><canvas id="stage" width="256" height="256"></canvas>']],
  ['/pkg/komyo.js', ['text/javascript', await readFile(path.join(pkgDir, 'komyo.js'))]],
  ['/pkg/komyo_bg.wasm', ['application/wasm', await readFile(path.join(pkgDir, 'komyo_bg.wasm'))]],
]);

async function setupPageSuite() {
  const komyoPkg = await import('/pkg/komyo.js');
  await komyoPkg.default('/pkg/komyo_bg.wasm');
  const { Viewer, World } = komyoPkg;

  const W = 256;
  const H = 256;
  const makeQuad = (size = 0.55) => {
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

  // Build a minimal valid VRM 1.0 GLB with 2 skinned meshes (head = thirdPersonOnly, body = both),
  // VRMC_materials_mtoon, and VRMC_springBone chain attached to node 1 -> node 2.
  function makeVrm1Glb() {
    const pos = new Float32Array([
      -0.25, -0.25, 0, 0.25, -0.25, 0, 0.25, 0.25, 0, -0.25, 0.25, 0,
    ]);
    const nrm = new Float32Array([
      0, 0, 1, 0, 0, 1, 0, 0, 1, 0, 0, 1,
    ]);
    const idx = new Uint16Array([0, 1, 2, 0, 2, 3]);
    const jnt = new Uint8Array([
      0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0,
    ]);
    const wgt = new Float32Array([
      1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0,
    ]);
    const chunks = [];
    const views = [];
    const accessors = [];
    let byteLen = 0;
    const pushBuf = (arr, type, componentType, count) => {
      const raw = new Uint8Array(arr.buffer, arr.byteOffset, arr.byteLength);
      const pad = (4 - (raw.byteLength % 4)) % 4;
      const bv = views.length;
      views.push({ buffer: 0, byteOffset: byteLen, byteLength: raw.byteLength });
      chunks.push(raw);
      if (pad) chunks.push(new Uint8Array(pad));
      byteLen += raw.byteLength + pad;
      const acc = accessors.length;
      accessors.push({ bufferView: bv, componentType, count, type });
      return acc;
    };
    const aPos = pushBuf(pos, 'VEC3', 5126, 4);
    const aNrm = pushBuf(nrm, 'VEC3', 5126, 4);
    const aIdx = pushBuf(idx, 'SCALAR', 5123, 6);
    const aJnt = pushBuf(jnt, 'VEC4', 5121, 4);
    const aWgt = pushBuf(wgt, 'VEC4', 5126, 4);
    const doc = {
      asset: { version: '2.0' },
      extensionsUsed: ['VRMC_vrm', 'VRMC_materials_mtoon', 'VRMC_springBone'],
      extensions: {
        VRMC_vrm: {
          specVersion: '1.0',
          humanoid: { humanBones: { hips: { node: 1 }, head: { node: 2 } } },
          firstPerson: {
            meshAnnotations: [
              { node: 0, type: 'thirdPersonOnly' },
            ],
          },
        },
        VRMC_springBone: {
          specVersion: '1.0',
          colliders: [],
          colliderGroups: [],
          springs: [{
            name: 'hair_strand',
            joints: [
              { node: 1, hitRadius: 0.05, stiffness: 0.4, gravityPower: 1.0, gravityDir: [0, -1, 0], dragForce: 0.3 },
              { node: 2, hitRadius: 0.05, stiffness: 0.4, gravityPower: 1.0, gravityDir: [0, -1, 0], dragForce: 0.3 },
            ],
            colliderGroups: [],
          }],
        },
      },
      buffers: [{ byteLength: byteLen }],
      bufferViews: views,
      accessors,
      materials: [{
        name: 'mtoon_head',
        pbrMetallicRoughness: { baseColorFactor: [0.95, 0.72, 0.68, 1.0], metallicFactor: 0, roughnessFactor: 0.8 },
        extensions: {
          VRMC_materials_mtoon: {
            specVersion: '1.0',
            shadeColorFactor: [0.45, 0.25, 0.55],
            shadingShiftFactor: 0.05,
            shadingToonyFactor: 0.9,
            parametricRimColorFactor: [0.2, 0.8, 1.0],
            parametricRimFresnelPowerFactor: 3.0,
            parametricRimLiftFactor: 0.1,
          },
        },
      }],
      meshes: [{
        primitives: [{
          attributes: { POSITION: aPos, NORMAL: aNrm, JOINTS_0: aJnt, WEIGHTS_0: aWgt },
          indices: aIdx,
          material: 0,
        }],
      }],
      skins: [{ joints: [1, 2] }],
      nodes: [
        { name: 'head_mesh', mesh: 0, skin: 0 },
        { name: 'hips', translation: [0, 0, 0], children: [2] },
        { name: 'head_bone', translation: [0, 0.5, 0] },
      ],
      scenes: [{ nodes: [0, 1] }],
      scene: 0,
    };
    const jsonBytes = new TextEncoder().encode(JSON.stringify(doc));
    const jPad = (4 - (jsonBytes.byteLength % 4)) % 4;
    const jLen = jsonBytes.byteLength + jPad;
    const total = 12 + 8 + jLen + 8 + byteLen;
    const out = new Uint8Array(total);
    const dv = new DataView(out.buffer);
    dv.setUint32(0, 0x46546c67, true);
    dv.setUint32(4, 2, true);
    dv.setUint32(8, total, true);
    dv.setUint32(12, jLen, true);
    dv.setUint32(16, 0x4e4f534a, true);
    out.set(jsonBytes, 20);
    for (let i = 0; i < jPad; i++) out[20 + jsonBytes.byteLength + i] = 0x20;
    const binHdr = 20 + jLen;
    dv.setUint32(binHdr, byteLen, true);
    dv.setUint32(binHdr + 4, 0x004e4942, true);
    let off = binHdr + 8;
    for (const c of chunks) {
      out.set(c, off);
      off += c.byteLength;
    }
    return out;
  }

  const view = makeView(3.2);
  const quad = makeQuad(0.5);
  const canvas = document.getElementById('stage');
  canvas.width = W;
  canvas.height = H;
  const v = await Viewer.create(canvas);
  v.resize(W, H);
  const backend = JSON.parse(v.stats()).backend;
  const CHAR_LAYER = 1 << 11;
  const FP_LAYER = 1 << 12;
  const TP_LAYER = 1 << 13;

  let skinId = -1;
  let skinGeomId = -1;
  let clothGeomId = 0;
  let dynInstId = -1;
  let sidecarInstId = -1;
  let springMoved = false;

  globalThis.__wave14Step = async stepName => {
    if (stepName === 'skin_morph_base') {
      // Base scene: 1 streaming cloth quad at bottom-left (-0.75, -0.55) + 3-slot instanced strip at top-left
      v.upload(
        JSON.stringify({
          geometries: [{ vertex_count: 4, index_count: 6 }],
          materials: [
            { name: 'cloth_blue', base_color: [0.1, 0.45, 0.98, 1], unlit: true },
            { name: 'skin_green', base_color: [0.1, 0.92, 0.35, 1], unlit: true },
            { name: 'inst_yellow', base_color: [0.95, 0.85, 0.1, 1], unlit: true },
          ],
          textures: [],
          instances: [
            { geometry: 0, material: 0 }, // 0: cloth quad (bottom-left)
            { geometry: 0, material: 2 }, // 1: instanced 0
            { geometry: 0, material: 2 }, // 2: instanced 1
            { geometry: 0, material: 2 }, // 3: instanced 2
          ],
        }),
        quad.verts,
        quad.idx,
        new Uint8Array(0),
        new Float32Array([
          ...matT(-0.75, -0.6, 0),
          ...matT(-0.8, 0.65, 0, 0.6),
          ...matT(0.0, 0.65, 0, 0.6),
          ...matT(0.8, 0.65, 0, 0.6),
        ]),
      );
      v.setEnvironment(JSON.stringify({ sky_mode: 'solid', sky_color: [0, 0, 0], tonemap: 'neutral' }));
      // Attach standalone GPU-skinned quad at center with 2 joints
      const jnt = new Uint16Array([0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0]);
      const wgt = new Float32Array([1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0]);
      const rec = JSON.parse(v.attachSkinnedMesh(
        JSON.stringify({ material: 1, joint_count: 2 }),
        quad.verts,
        quad.idx,
        jnt,
        wgt,
      ));
      skinGeomId = rec.geometry_id;
      skinId = rec.skin_id;
      // Attach 65 GPU morph targets to the GPU-skinned quad! Target #64 shifts +X by +0.75!
      const posDeltas = new Float32Array(65 * 4 * 3);
      const t64 = 64 * 4 * 3;
      for (let vi = 0; vi < 4; vi++) posDeltas[t64 + vi * 3] = 0.75;
      v.setMorphTargets(skinGeomId, 65, posDeltas, new Float32Array(0));
      v.setSkinMatrices(skinId, new Float32Array([...matT(0, 0, 0), ...matT(0, 0, 0)]));
      v.setMorphWeights(skinGeomId, new Float32Array(65));
    } else if (stepName === 'skin_morph_active') {
      // Simultaneously move bone 0+1 DOWN by -0.55 AND activate morph target #64 = 1.0 (+0.75 X)!
      // Combined: green quad moves from center (0, 0) to bottom-right (+0.75, -0.55)!
      v.setSkinMatrices(skinId, new Float32Array([...matT(0, -0.55, 0), ...matT(0, -0.55, 0)]));
      const w = new Float32Array(65);
      w[64] = 1.0;
      v.setMorphWeights(skinGeomId, w);
    } else if (stepName === 'stream_cloth_and_mutate') {
      // 1) Stream 120 Hz cloth vertex sub-upload shifting cloth quad from (-0.75,-0.6) to center (0,0) in local space (+0.75, +0.6)!
      const shifted = new Float32Array(quad.verts);
      for (let i = 0; i < 4; i++) {
        shifted[i * 12] += 0.75;
        shifted[i * 12 + 1] += 0.6;
      }
      v.updateGeometryVertices(clothGeomId, shifted, 0);
      // 2) Mutate scene O(1): hide instanced 1 & 2 (active_count = 1), add new magenta material + runtime instance at top-right (+0.8, 0.65)!
      const mRec = JSON.parse(v.mutateScene(JSON.stringify([
        { op: 'set_instance_range_visible', start: 1, count: 3, active_count: 1 },
        { op: 'add_material', material: { name: 'dyn_mag', base_color: [0.95, 0.1, 0.95, 1], unlit: true } },
        { op: 'add_geometry', vertices: Array.from(quad.verts), indices: Array.from(quad.idx) },
      ])));
      const mRec2 = JSON.parse(v.mutateScene(JSON.stringify([
        {
          op: 'add_instance',
          geometry: mRec.geometry_ids[0],
          material: mRec.material_ids[0],
          transform: matT(0.8, 0.65, 0, 0.6),
        },
      ])));
      dynInstId = mRec2.instance_ids[0];
    } else if (stepName === 'mutate_swap_and_remove') {
      // Swap cloth instance 0 material from blue (0) to green (1) AND remove dynInstId in O(1)!
      v.mutateScene(JSON.stringify([
        { op: 'set_instance_material', index: 0, material: 1 },
        { op: 'remove_instance', index: dynInstId },
      ]));
    } else if (stepName === 'vrm_third_person') {
      // Load real VRM 1.0 GLB via World (MToon + SpringBone + FirstPerson thirdPersonOnly layer!)
      const glbBytes = makeVrm1Glb();
      const world = new World();
      world.addGlb(glbBytes, new Float32Array(matT(0, 0, 0)), true);
      v.mount(world);
      v.setEnvironment(JSON.stringify({
        sky_mode: 'solid',
        sky_color: [0, 0, 0],
        tonemap: 'neutral',
        lights: [{ kind: 'directional', direction: [0, 0, -1], color: [1, 1, 1], intensity: 2.0 }],
        ambient_sky: [0.25, 0.25, 0.25],
        ambient_ground: [0.15, 0.15, 0.15],
        ambient_intensity: 0.3,
      }));
      // Step SpringBone physics!
      springMoved = v.stepSpringBones(0, 1 / 60);
      // Attach runtime sidecar outfit SkinnedMesh onto actor 0's live skeleton (node 1 & 2)!
      const mRec = JSON.parse(v.mutateScene(JSON.stringify([
        { op: 'add_material', material: { name: 'sidecar_cyan', base_color: [0.05, 0.92, 0.95, 1], unlit: true } },
      ])));
      const sideQuad = makeQuad(0.45);
      for (let i = 0; i < 4; i++) sideQuad.verts[i * 12] += 0.65;
      const sideRec = JSON.parse(v.attachSkinnedMesh(
        JSON.stringify({
          material: mRec.material_ids[0],
          actor_id: 0,
          skin_id: 0,
          state: { visible: true, layer_mask: CHAR_LAYER | FP_LAYER | TP_LAYER, render_order: 0 },
        }),
        sideQuad.verts,
        sideQuad.idx,
        new Uint16Array([0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0]),
        new Float32Array([1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0]),
      ));
      sidecarInstId = sideRec.instance_id;
      // Third-person camera mask sees BOTH thirdPersonOnly head mesh (center) AND sidecar (right)!
      v.setActiveLayerMask(TP_LAYER);
    } else if (stepName === 'vrm_first_person') {
      // First-person camera mask HIDES thirdPersonOnly head mesh at center while keeping sidecar visible!
      v.setActiveLayerMask(FP_LAYER);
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
      skinId,
      skinGeomId,
      dynInstId,
      sidecarInstId,
      springMoved,
    };
  };

  globalThis.__wave14Measure = async encodedPng => {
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
      center: box(128, 128),
      bottomRight: box(198, 178),
      topLeft: box(52, 66),
      topCenter: box(128, 66),
      topRight: box(204, 66),
      midRight: box(190, 128),
    };
  };

  globalThis.__wave14Free = () => v.free();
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
      const meta = await page.evaluate(n => globalThis.__wave14Step(n), name);
      const b64 = (await page.screenshot({ clip: { x: 0, y: 0, width: 256, height: 256 } })).toString('base64');
      const probes = await page.evaluate(p => globalThis.__wave14Measure(p), b64);
      return { meta, probes };
    };
    const sBase = await snap('skin_morph_base');
    const sActive = await snap('skin_morph_active');
    const sStream = await snap('stream_cloth_and_mutate');
    const sSwap = await snap('mutate_swap_and_remove');
    const sVrmTp = await snap('vrm_third_person');
    const sVrmFp = await snap('vrm_first_person');
    await page.evaluate(() => globalThis.__wave14Free());

    const summary = {
      mode,
      backend: sVrmFp.meta.backend,
      springMoved: sVrmTp.meta.springMoved,
      baseCenter: sBase.probes.center,
      activeCenter: sActive.probes.center,
      activeBottomRight: sActive.probes.bottomRight,
      streamCenter: sStream.probes.center,
      streamTopCenter: sStream.probes.topCenter,
      streamTopRight: sStream.probes.topRight,
      swapCenter: sSwap.probes.center,
      swapTopRight: sSwap.probes.topRight,
      vrmTpCenter: sVrmTp.probes.center,
      vrmTpRight: sVrmTp.probes.midRight,
      vrmFpCenter: sVrmFp.probes.center,
      vrmFpRight: sVrmFp.probes.midRight,
    };
    console.log(JSON.stringify(summary));
    assert.deepEqual(errors, [], `Runtime/GPU errors in ${mode}: ${errors.join(' | ')}`);
    assert.match(sVrmFp.meta.backend, mode === 'webgpu' ? /webgpu/i : /gl/i);
    assert.equal(sVrmFp.meta.backendAfter, sVrmFp.meta.backend);

    // 1. Simultaneous GPU skinning + 65 sparse GPU morph targets:
    // Base has green quad at center; active moves it via bone (-Y) + morph #64 (+X) to bottom-right!
    assert.ok(sBase.probes.center.g > 180 && sBase.probes.center.r < 90, `Expected green skinned quad at center, got ${JSON.stringify(sBase.probes.center)}`);
    assert.ok(sActive.probes.center.g < 15, `Expected center cleared after bone+morph#64 move, got ${JSON.stringify(sActive.probes.center)}`);
    assert.ok(sActive.probes.bottomRight.g > 180 && sActive.probes.bottomRight.r < 90, `Expected green skinned+morph#64 quad at bottom-right, got ${JSON.stringify(sActive.probes.bottomRight)}`);

    // 2. Streaming updateGeometryVertices (120 Hz cloth) + mutateScene (add + range visible):
    assert.ok(sStream.probes.center.b > 180 && sStream.probes.center.r < 110, `Expected streamed blue cloth quad at center, got ${JSON.stringify(sStream.probes.center)}`);
    assert.ok(sStream.probes.topCenter.r < 15 && sStream.probes.topCenter.g < 15, `Expected hidden instanced[1] at topCenter, got ${JSON.stringify(sStream.probes.topCenter)}`);
    assert.ok(sStream.probes.topRight.r > 180 && sStream.probes.topRight.b > 180 && sStream.probes.topRight.g < 95, `Expected runtime-added magenta quad at topRight, got ${JSON.stringify(sStream.probes.topRight)}`);

    // 3. Hot material swap + remove_instance:
    assert.ok(sSwap.probes.center.g > 180 && sSwap.probes.center.g > sSwap.probes.center.b + 50, `Expected hot-swapped green cloth at center, got ${JSON.stringify(sSwap.probes.center)}`);
    assert.ok(sSwap.probes.topRight.r < 15 && sSwap.probes.topRight.b < 15, `Expected removed instance at topRight, got ${JSON.stringify(sSwap.probes.topRight)}`);

    // 4. VRM 1.0 MToon + SpringBone + FirstPerson layer masks + actor sidecar SkinnedMesh:
    assert.equal(sVrmTp.meta.springMoved, true, 'Expected VRM SpringBoneSolver to step and move hair chain');
    assert.ok(sVrmTp.probes.center.r > 120, `Expected VRM MToon thirdPersonOnly head visible in TP, got ${JSON.stringify(sVrmTp.probes.center)}`);
    assert.ok(sVrmTp.probes.midRight.g > 180 && sVrmTp.probes.midRight.b > 180, `Expected actor sidecar cyan mesh visible in TP, got ${JSON.stringify(sVrmTp.probes.midRight)}`);
    assert.ok(sVrmFp.probes.center.r < 15 && sVrmFp.probes.center.g < 15, `Expected VRM thirdPersonOnly head hidden in FP, got ${JSON.stringify(sVrmFp.probes.center)}`);
    assert.ok(sVrmFp.probes.midRight.g > 180 && sVrmFp.probes.midRight.b > 180, `Expected actor sidecar cyan mesh still visible in FP, got ${JSON.stringify(sVrmFp.probes.midRight)}`);

    console.log(`[wave14] ${mode.toUpperCase()} ALL GATES PASS`);
  } finally {
    await browser.close();
  }
}

const arg = process.argv[2];
const modes = arg ? [arg] : ['webgl2', 'webgpu'];
for (const mode of modes) {
  await runMode(mode);
}
