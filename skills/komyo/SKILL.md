---
name: komyo
description: Build Rust and WebAssembly 3D scenes, playable games, agent-driven Pipe DSL stages, MCP verification loops, physical PBR/multi-light/SSAO/DoF/bloom environments, batched SAH-BVH picking, zero-copy Rust rigid-body physics, 100k GPU-instanced particles, procedural PBR textures, watertight CSG/LOD mesh ops, pure-Rust Monte Carlo GI path tracing, and interactive GLB/VRM models with Komyo. Use when authoring 3D scenes, porting Three.js projects, preparing rigged/morphed characters, or gating renders with the 9-check strict oracle.
---

# Komyo Agent-First 3D Production Workflow

Find the Komyo checkout by its `Cargo.toml` and `scripts/build-web.sh`. Check `llms.txt` (~600-token progressive spec), `docs/komyo-pipe.gbnf`, `docs/stage-schema.json`, `web/stage.d.ts`, and `web/controls.js` before authoring.

## 1. Progressive Authoring Loop (Komyo-Pipe DSL + CAS + Oracle)

Prefer the compact **Komyo-Pipe DSL** (`stage.eval(script)` in browser or `komyo eval` / MCP `eval` in Rust) over verbose imperative boilerplate:

```text
ped    = rounded_box(2.0, 0.25, 2.0, r=0.05) | mat(tex="carbon_fiber", tex_scale=2) | align_y0()
cutter = sphere(0.55) | place(0, 0.85, 0)
hero   = box(1.0, 1.0, 1.0) | place(0, 0.85, 0) | csg_subtract(cutter, res=36) | mat("holographic") | place_on(ped)
dir_light(dir=(0.4, -1, 0.3), color=#fff4e0, intensity=1.8)
point_light(2, 2.5, 2, color=#44ccff, intensity=5, range=12)
sky("atmospheric"); fog("exp2", color=#0d1628, density=0.02); ibl("studio", intensity=1.0)
bloom(intensity=0.6, threshold=1.0, radius=1.0); tonemap("agx", exposure=1.05)
ssao(intensity=0.7, radius=0.5); dof(focus=4.5, aperture=0.2, max_blur=4); grade(saturation=1.1, contrast=1.05, temperature=0.05); fxaa(true); shadow_softness(1.5)
camera(fov=38) | frame(hero, fill=0.62, az=32, el=20)
assert(in_view(hero), clipped(hero) == false, coverage(hero) >= 0.15, grounded(ped), watertight(hero), raycast_hits((0, 0.8, 5), (0, 0, -1), hero))
```

1. **Author watertight geometry, CSG & LOD**: use `box`, `rounded_box`, `sphere`, `cylinder`, `capsule`, `cone`, `torus`, `torus_knot`, `tube`, `lathe`, `extrude` (concave-safe with bevels), `terrain` (seeded fBM with biome vertex colors), `plane`, `grid`, `ring`, `octahedron`, `icosahedron`. Process meshes via pure-Rust `subdivide(levels)`, `simplify(ratio)` (QEM auto-LOD), `smooth(iters, lambda)` (Taubin), and guaranteed-watertight SDF Marching-Tetrahedra `csg_union` / `csg_subtract` / `csg_intersect`, plus `align_y0()`, `place_on(target)`, and `snap_to(target, side=...)`.
2. **PBR-Next, KSL Node Shaders, 3D Gaussian Splats, PMREM+SH9 EXR/HDR IBL, 128 Clustered Lights, CSM, SSR, WBOIT & RTT/Portals**: use `car_paint`, `velvet`, `crystal`, `holographic` presets, full PBR-Next fields, stylized modes, seamless Rust-synthesized procedural PBR maps, or compile custom `KSL.material(...)` / `KSL.post(...)` node graphs to both GLSL 300 es and WGSL (`stage.setCustomShader`/`setPostShader`). Mount `.splat`/`.ply` 3D Gaussian Splat clouds (`loadSplats`/`generateSplats`/`setRawSplats`), `.obj`/`.stl`/`.ply` meshes and `.exr`/`.hdr` PMREM+SH9 environments (`loadAsset`/`loadHdr`/`setStudioHdr`), projected decals (`projectDecal`), 3D extruded vector typography (`spawnText3d`), GPU morph targets (`setMorphTargets`/`setMorphWeights`), live off-screen `renderToTexture` + `PortalSystem` non-Euclidean portals + `captureReflectionProbe` (`CubeCamera`), up to 128 tiled clustered lights including Heitz LTC `RectAreaLight` (`addAreaLight`), 3-cascade directional CSM (`setShadowCascades(3)`), omnidirectional point shadows (`setPointShadow`), screen-space reflections (`setSsr`), Weighted Blended OIT (`setOit`), N-level Kawase HDR bloom (`setBloomMips`), and automatic Mega-Buffer batching for heterogeneous meshes.
3. **Audio, Rollback Physics & Interactive State Machines**: use `stage.audio` (`StageAudio` 3D HRTF + `master`/`sfx`/`music`/`ambience` mixer auto-synced on `render()`), deterministic bit-exact physics rollback (`physicsSnapshot`/`physicsRestore`/`physicsHash`/`physicsApplyImpulse` + `RollbackNet`), declarative `StateMachine` spring transitions & event triggers (`defineState`/`transitionTo`/`when`/`stepTransitions`), and CAS `< 1 ms` `stage.commit(label)` / `stage.revert(rev)`.
4. **Batched BVH, GPU Particles, Built-In Physics, Path Tracer & Controls**:
   - Sub-10-us Rust SAH-BVH picking and zero-alloc batched raycasts: `stage.raycast(origin, dir)`, `stage.raycastBatch(rays6N, maxT?)`, and `stage.pick(px, py)`.
   - 10k-100k GPU-instanced 32-byte billboard particles with SIMD128 floor bounce & radial attractors: `stage.addParticles(cfg)` + `stage.step(dt)`.
   - Built-in zero-copy Rust SoA spatial-hash rigid-body physics: `stage.createPhysics(cfg)`, `stage.stepPhysics(dt)`, and 1-line `stage.settlePhysics(steps, dt)`.
   - Zero-GPU hardware-independent Monte Carlo GI path tracer + A-Trous denoiser: `stage.renderPathTraced(w, h, spp)` / `komyo pathtrace` / MCP `export { format: "pathtrace_png" }`.
   - 1-line damped interactive Orbit + WASD/QE mouse-look `FlyControls` (`ctrl.setMode('fly')`), Catmull-Rom flythrough rail, 3D `TransformGizmo` (`stage.attachGizmo(id, { mode: 'translate'|'rotate'|'scale' })`), and BVH interactive pointer events (`stage.on('click'|'drag'|'pointerenter'|'pointerleave', fn)` + `stage.dispatchPointer(...)`).
   - Parallel multi-threaded cold GLB loading: `await stage.addGlbAsync(urlOrBytes, opts)` (or `addGlbAsync(world, bytes, root, rigged)`).
5. **Gate with the 9-check `--strict` oracle**: run `stage.oracle({ focusEntity, groundedEntities })` (or `komyo eval --strict`). It verifies `non_empty`, `finite_geometry`, `framing_in_view`, `framing_unclipped`, `coverage_band`, `exposure_ok`, `contrast_ok`, `ground_contact`, and `manifold_clean`, returning a concrete `hint` for any failed invariant.
6. **Inspect 4 views & export**: call `await stage.contactSheet({ target })` (or MCP `export { format: "4view" }`) for Front, Right, Top, and 3/4 Hero in one labeled 2x2 PNG, and `stage.exportGlb()` for portable glTF 2.0 export.

## 2. 4-Tool MCP Server (`komyo mcp`)

Wire Komyo into any MCP-compatible agent with ~500 tokens of total schema:

```json
{ "mcpServers": { "komyo": { "command": "komyo", "args": ["mcp"] } } }
```

- `eval`: execute Komyo-Pipe script or transactional `StageOp[]`, auto-commit CAS rev, optional `strict: true` oracle gate.
- `inspect`: query entity AABBs, screen projections, SAH-BVH `raycast: { origin, dir }`, `WT`/`B`/`NM` manifold counts, CAS history, environment summary, and oracle diagnostics.
- `tx`: `begin`, `commit`, `revert`, `rollback`, `log`, `diff` over content-addressed revisions.
- `export`: write `json`, `glb`, `png`, `4view` / `contact_sheet`, or zero-GPU `pathtrace_png` (strict-gated when requested).

## 3. Ecosystem Interop (`wrong.systems/stack/` Pipeline)

- **Sculta** (hard-surface CAD): author watertight mechanical/architectural parts in Sculta, export `.glb`, load via `stage.addGlbAsync(...)` or `World::add_glb`.
- **Hullyeah** (mesh conditioning & topology): check `stage.checkManifold(id)` / `komyo::mesh_ops::check_manifold` (`WT=OK`, `B=0`, `NM=0`); clean imported seams with `weld(eps=1e-5)`, `recompute_normals()`, `center()`, and `normalize_scale()`.
- **BoneDry** (character rigs & animation): load VRM 0.x/1.0 or rigged/morphed GLB with `animated: true, clips: true`; read `actor.bones` / `world.rigInfo(id)` before mount; pose via `actor.setBone(...)`, `actor.setMorphWeights(weights)`, `RotationClip`, or `FullClip` (TRS + CubicSpline + morph weights). Keep smooth normals, non-zero weights, and `<= 256` active joints so GPU skinning stays active (`paletteBytes > 0`).
- **Jolteon** (visual & geometry oracle): treat the 9-check `--strict` oracle + 4-view contact sheet as the acceptance gate before declaring any scene complete.
- **Rootcause** (CAS undo & bisection): commit each design step and bisect regressions with `stage.diff(a, b)` and `< 1 ms` `stage.revert(rev)`.
- **Clipen** (deterministic frame & video capture): step deterministically via `stage.step(dt)` / `stage.render(seconds)` and capture race-free PNGs with `stage.snapshot()`.

## 4. Three.js Migration & Game Loops

- **Three.js migration**: use `importThree(viewer, threeScene)` and `cameraView(threeCamera, scratch19)` from `web/three-adapter.js` (zero-warning support for `RectAreaLight`, `BatchedMesh`, GPU morph targets, all `MeshPhysicalMaterial` PBR-Next fields, `aoMap`/`occlusionMap`, auto-packed separate `roughnessMap`+`metalnessMap` and `alphaMap`, per-texture wrap/filter samplers, `scene.background`, `scene.fog`, `scene.overrideMaterial`, `InstancedMesh.instanceColor`, `Line`/`LineSegments`, `Sprite`, `Points`, and up to 128 directional/point/spot/area/hemisphere/ambient lights), call `bridge.sync()` after animation mixer updates, and inspect `bridge.warnings`. Reimport only on topology, material handle, instance count, or visibility changes.
- **Playable loops**: keep simulation authoritative (`komyo::motion::FixedClock`, `Feedback`, `ParticleSystem`, `SceneBvh`), keep audio/HUD/accessibility in the host (see `src/hoshi.rs` and `web/hoshi.js`), and never rebuild GPU buffers per frame (update via `stage.move`, `stage.material`, `stage.step`, `viewer.setTransforms`, `viewer.moveActor`, `viewer.poseActor`, `viewer.setMorphWeights`).

## 5. Verification Before Completion

Run checks against the real consumer before shipping:
- Source hygiene: `bash scripts/check-source.sh` (zero em-dashes, zero Three.js imports in `web/*.js`, clean GPU/browser boundaries).
- Browser SDK & E2E: `node --check web/audio.js web/runtime.js web/controls.js web/stage.js web/three-adapter.js`, `node tests/stage.mjs webgl2`, `node tests/stage.mjs webgpu`, `node tests/features.mjs webgl2`, `node tests/features.mjs webgpu`, `node tests/godmode.mjs webgl2`, `node tests/godmode.mjs webgpu`, `node tests/zerogap.mjs webgl2`, `node tests/zerogap.mjs webgpu`, `node tests/apex.mjs webgl2`, `node tests/apex.mjs webgpu`, `node tests/bridge.mjs webgl2`, `node tests/skin.mjs webgl2`, `npm test`.
- Rust core: `cargo test --locked`, `cargo test --locked --example agent_stage`, `cargo clippy --locked --all-targets -- -D warnings` (run heavy builds on the designated build farm when instructed).
- Inspect saved PNGs / 4-view contact sheets at full size and thumbnail size; confirm state changes move pixels, atomic rollback leaves pixels unchanged, and `dispose()` leaves zero console errors.
