# Kōmyō 光明

A Rust 3D framework for games and interactive models. Write the simulation in Rust, render through wgpu, and ship the same scene to a native texture or a browser canvas. The browser build uses WebAssembly, WebGPU and a WebGL 2 fallback. Three.js is optional.

**0.2.0 preview** · [Download the viewer](https://github.com/Illuminfti/komyo/releases/download/v0.2.0/komyo.html) · [Play Hoshi offline](https://github.com/Illuminfti/komyo/releases/download/v0.2.0/hoshi.html) · [Browser SDK](https://github.com/Illuminfti/komyo/releases/download/v0.2.0/komyo-web.zip)

![The armillary, a red and gold kinetic sculpture rendered in Kōmyō](docs/armillary.png)

Download either HTML file and open it locally in a graphics-enabled browser. Each contains the renderer, shaders and example. No server, network access or package manager is required. The viewer accepts local binary glTF models. Drag to orbit, pinch or scroll to zoom, press Space to pause, W for wireframe, L for lighting, R to reset and S to save a PNG.

## What runs today

- **Rendering.** Repeated opaque parts sharing geometry and material are instanced automatically. The renderer culls bounds against the camera frustum, sorts blended instances back to front and reuses GPU buffers. It supports textured metallic/roughness materials, cutouts, directional shadows, 4× MSAA, tone mapping and an Ink preset. WebGPU uses a floating-point intermediate for highlights. WebGL 2 uses an 8-bit intermediate.
- **Animation.** Load a skeleton once and stream local quaternions. A world can hold several independently posed characters and static scenery. Eligible mounted rigs stream joint matrices to the GPU. Flat geometry, zero-weight vertices or a skin larger than 256 joints select the CPU path for that actor. Both paths support four influences per vertex. Use rotation clips for looping and crossfades. A separate Rust deformation API combines explicit morph deltas with skinning.
- **Game loop.** Use fixed simulation steps, joint interpolation, short feedback envelopes and a bounded pool of seeded sparks. [Hoshi](src/hoshi.rs) uses one simulation for keyboard, touch and terminal play. Its [browser host](web/hoshi.js) owns audio, input and the HUD.
- **Agent-first staging, Pipe DSL, MCP and strict oracle.** Build and verify 3D scenes declaratively with [Komyo-Pipe](src/pipe.rs) ([formal GBNF](docs/komyo-pipe.gbnf)), [Stage](src/stage.rs) ([browser SDK](web/stage.js), [JSON Schema](docs/stage-schema.json), [llms.txt](llms.txt)), a 4-tool stdio MCP server (`komyo mcp`: `eval`, `inspect`, `tx`, `export`), SHA-256 content-addressed `<1 ms` revisions ([cas.rs](src/cas.rs)), pure-Rust mesh conditioning and topology checks (`WT=OK`, `B=0`, `NM=0` in [mesh_ops.rs](src/mesh_ops.rs)), binary glTF 2.0 export ([export_glb.rs](src/export_glb.rs)), 4-view contact sheets, and a 9-invariant `--strict` visual/geometric oracle ([oracle.rs](src/oracle.rs)). Interoperates directly over `.glb` with Sculta, Hullyeah, BoneDry, Jolteon, Rootcause and Clipen.
- **Migration.** Import supported Three.js meshes and camera transforms with an optional [adapter](web/three-adapter.js). The core, offline viewer and game have no Three.js runtime dependency.

The showcase uses 489 instances, 18 geometries and five materials. Its opening view submits 83,952 triangles in 25 color draws. Shadow and post-processing work is additional.

## Start in Rust

Use Rust 1.93.1 or later. Native image export needs a wgpu graphics adapter. Inspection and the terminal game work without one.

```sh
cargo run --locked -- inspect demo
cargo run --locked -- render demo armillary.png 1400 900 1.25 0
cargo run --locked --example gameplay -- --play
cargo doc --no-deps --open
```

Add the repository as a Git dependency at tag `v0.2.0`, or use a local path. To make a still with two models and a shared camera, write the following in a Rust application with `anyhow` and `komyo` dependencies.

```rust
use komyo::{World, glam::{Mat4, Vec3}, render::{Camera, save_png}};

fn main() -> anyhow::Result<()> {
    let mut world = World::default();
    world.add_glb(&std::fs::read("stage.glb")?, Mat4::IDENTITY, false)?;
    let root = Mat4::from_translation(Vec3::new(0.7, 0.0, 0.0));
    let actor = world.add_glb(&std::fs::read("actor.glb")?, root, true)?;
    let rotations = world.rig(actor).unwrap().rotations();
    world.pose(actor, &rotations)?;
    save_png(world.into_scene(), Camera::default(), [1280, 720], "frame.png".as_ref())
}
```

For continuous rendering, keep a `render::Renderer` and its device alive. Use `mount`, `move_actor` and `pose_actor`, then render into your texture view. `render_from` accepts a game-controlled view-projection and eye. The host owns the window and surface lifecycle. Native PNG and standalone HTML exports create new files and refuse to overwrite existing ones.

## Start in the browser

The SDK includes ES modules, TypeScript declarations and Wasm. Serve the extracted `web/` directory on localhost or HTTPS with the `.wasm` MIME type `application/wasm`. Update canvas dimensions and call `viewer.resize` when the backing size changes. The single-file downloads above work directly from disk.

```js
import init, { Viewer, World } from './pkg/komyo.js';
await init();
const viewer = await Viewer.create(document.querySelector('canvas'));
const model = async url => new Uint8Array(await (await fetch(url)).arrayBuffer());
const root = x => new Float32Array([1,0,0,0, 0,1,0,0, 0,0,1,0, x,0,0,1]);
const world = new World();
world.addGlb(await model('stage.glb'), root(0), false);
const actorBytes = await model('actor.glb');
const actor = world.addGlb(actorBytes, root(0.7), true);
const rig = JSON.parse(world.rigInfo(actor));
const local = Float32Array.from(rig.rotations);
viewer.mount(world); // consumes the builder
viewer.poseActor(actor, local);
viewer.draw(0.2, 0.12, 1, 0, 3, false);
console.log(JSON.parse(viewer.stats()));
```

The pose buffer holds absolute local XYZW quaternions in glTF node order. Use `rig.humanoid.head` when present. Compose edits with the authored rest rotation. Keep the root placement independent with `viewer.moveActor(actor, root(x))`. The built-in orbit camera fits the initial scene bounds. A moving game camera should call `drawCamera` with 16 column-major view-projection floats, depth in [0, 1], followed by world-space eye XYZ. Call `viewer.free()` on teardown.

## Agent-first staging (Komyo-Pipe, Stage & MCP)

For AI agents and declarative scripting, use the compact [Komyo-Pipe DSL](src/pipe.rs), [Stage](web/stage.js), and 4-tool stdio MCP server (`komyo mcp`):

```sh
# Declarative Pipe DSL with --strict 9-invariant oracle and GLB/PNG export
komyo eval - --strict --out showcase.glb <<'PIPE'
ped  = cylinder(1.2, 0.3) | mat("anodized_dark") | align_y0()
hero = torus(0.7, 0.2) | mat("brushed_titanium") | snap_to(ped, side="top")
camera(fov=38) | frame(hero, fill=0.62, az=32, el=20)
light("studio")
assert(in_view(hero), watertight(hero), grounded(ped))
PIPE

# Compact ~500-token progressive spec, GBNF grammar, topology check, and 4-tool MCP server
komyo schema pipe
komyo inspect showcase.glb --topology --json
komyo mcp
```

```js
import { Stage } from './stage.js';
const stage = await Stage.boot(document.querySelector('canvas'), { lighting: 'studio' });
stage.eval(`
  ped  = cylinder(1.2, 0.3) | mat("anodized_dark") | align_y0()
  hero = torus(0.7, 0.2) | mat("brushed_titanium") | snap_to(ped, side="top")
  camera(fov=38) | frame(hero, fill=0.62, az=32, el=20)
`);
const rev = stage.commit('initial');
const verdict = stage.oracle({ focusEntity: 'hero', groundedEntities: ['ped'] });
const sheetBlob = await stage.contactSheet({ width: 320, height: 240 });
const glbBytes = stage.exportGlb();
```

See [llms.txt](llms.txt), [docs/stage-schema.json](docs/stage-schema.json), and [docs/komyo-pipe.gbnf](docs/komyo-pipe.gbnf) for the complete machine-readable contracts.

## Play a rotation clip

Use a self-contained GLB with an embedded animation consisting entirely of LINEAR local rotation channels. The decoder rejects unsupported channels so a clip with root translation, scale or morph animation cannot silently lose part of its motion. Static scene loading keeps the default pose. Playback is explicit.

```js
import { RotationClip, RotationInterpolation } from './pkg/komyo.js';

// Reuse the actor's original GLB bytes from world.addGlb.
const loop = RotationClip.fromGlb(actorBytes, 0, true);
const pose = new Float32Array(loop.nodeCount * 4);
function animate(seconds) {
  loop.sample(seconds, pose);
  viewer.poseActor(actor, pose);
  viewer.draw(0.2, 0.12, 1, seconds, 0, false);
}
animate(0); // Call from your game loop with elapsed seconds.
// To transition to a second clip on this skeleton, replace sample with
// loop.crossfade(seconds, nextClip, nextSeconds, weight, pose).
// Call loop.free() when finished.
```

For custom animation, create `new RotationClip(rig.rotations, duration, looping)` and call `addTrack(nodeIndex, times, xyzw, RotationInterpolation.Slerp)` for each animated node. The Rust equivalents live in [komyo::clip](src/clip.rs). Crossfade inputs must use the same node order. Time is in seconds and weight ranges from zero to one.

### What changes on a GPU rig

`viewer.stats()` reports `paletteBytes`, the total bytes of joint matrices for one pose of every GPU-skinned actor. It excludes camera and instance data. Vertex and weight streams are uploaded on mount. The renderer uses per-joint bounds to cull moving limbs conservatively. Unlit textures with white vertex colors and zero emission use a shorter path when the instance transforms permit it. Ink, wireframe and lit materials still use the posed geometry.

A mounted renderer's CPU scene keeps mount-time vertices for GPU skins. Use `World::pose` or `Rig::pose` when you need deformed CPU geometry. Replacing the complete vertex stream with `setVertices` returns the mounted scene to CPU skinning until the next mount. The Three.js adapter's live pose baking is separate.

## Bring an existing Three.js project

```js
import { importThree, cameraView } from './three-adapter.js';
const bridge = importThree(viewer, scene);
const view = new Float32Array(19);
console.log(bridge.warnings);
function frame(seconds, dt) {
  mixer.update(dt);
  bridge.sync();
  viewer.drawCamera(cameraView(camera, view), seconds, 0, false);
}
```

The adapter reads live Three.js objects. Keep Three.js installed while those objects are in use. Reimport after changes to topology, materials, instance counts or visibility. Omit the sync step when geometry and transforms are static. For a renderer-independent path, export GLB or construct a Rust scene directly.

| Input | Current support |
| --- | --- |
| Meshes and cameras | Triangle BufferGeometry, indexed or non-indexed, groups, parent transforms, InstancedMesh, perspective and orthographic cameras |
| Materials | Shared handles, independent clones, basic and standard fields, UV0, base color, normal, packed roughness/metallic and emissive maps. Lighting uses Kōmyō presets |
| Animation | Live Three.js skin and morph positions through CPU baking with flat normals. Rust GLB rigs accept local rotations. Embedded LINEAR rotation clips, looping, shortest-arc interpolation and crossfades are available. GLB morph import is pending |
| Binary glTF | Embedded PNG, JPEG and WebP, mesh quantization, selected texture transforms, unlit and emissive strength. No external files, Draco or sparse accessors |
| VRM 0.x and 1.0 | Humanoid bone tables, orientation and compatible glTF skins. MToon, expression bindings, spring bones and VRMA playback need separate work |
| Custom rendering | Existing GLSL, TSL, node materials, post stacks, fog, scene lights, environments and arbitrary plugins require ports. No automatic React Three Fiber integration |

This preview covers a subset of Three.js. It has no general physics engine, editor, navigation system or networking layer. Check warnings and compare real animation, material and camera behavior before switching a production game. [The Kōmyō skill](skills/komyo/SKILL.md) describes the art, animation, audio and verification workflow.

## Prepare and pack assets

```sh
npm ci --ignore-scripts
node tools/prepare.mjs character.vrm
node tools/prepare.mjs character.vrm --out character.glb
cargo run --locked -- inspect character.glb
cargo run --locked -- pack character.glb character.html
```

The preparation tool is for trusted, embedded Meshopt and KTX2 inputs. KTX2 conversion requires the Khronos `ktx` command, tested with 4.4.2. Node indices and bind matrices survive conversion. The viewer picker limits files to 128 MiB. Default Rust imports cap texture edges at 1024 pixels. See [the importer](src/glb.rs) for other budgets. Build the browser package once before using `pack`. The exported HTML includes the entire model, so treat it like the original file.

## Build and verify

Use Node.js 22, Python 3, Rust and the pinned wasm-bindgen CLI. The supplied browser builds use WebAssembly SIMD. To build for older hosts, set `KOMYO_SIMD=0` when running the build script. Playwright can use its own Chromium or the binary named by `CHROMIUM_PATH`.

```sh
rustup target add wasm32-unknown-unknown
cargo install wasm-bindgen-cli --version 0.2.130 --locked
npm ci --ignore-scripts
npx playwright install chromium
cargo test --locked
cargo test --locked --example gameplay
npm test
bash scripts/build-web.sh
node scripts/check-glb.mjs
node tests/browser.mjs
for backend in webgpu webgl2; do
  node tests/bridge.mjs "$backend"
  node tests/hoshi.mjs "$backend"
  node tests/skin.mjs "$backend"
done
bash scripts/package.sh
```

The synthetic `tests/skin.mjs` fixture checks GLB playback, crossfades, CPU fallback, a scaled skeleton, the 16-bit index boundary and the visible results of seven material and rendering modes. For an optional local character test, run `node tests/rig.mjs webgpu first.glb second.glb` with two prepared humanoids. It checks actor independence, pose rejection and exact return to rest. The models and screenshots stay in memory.

## Performance

`node tools/compare.mjs` draws 400 visible unlit cubes with 4,800 triangles. [The 0.1.0 baseline](docs/benchmark.json) used Chromium 156, SwiftShader WebGL 2, 320 × 320 pixels, eight warmups and 24 samples per path. Timings cover CPU submission. Setup, GPU completion and readback are excluded.

| Path | Color draws | Total WebGL draws | Median | p95 |
| --- | ---: | ---: | ---: | ---: |
| Three.js r170 ordinary meshes | 400 | 400 | 0.965 ms | 1.285 ms |
| Three.js r170 InstancedMesh | 1 | 1 | 0.140 ms | 0.185 ms |
| Kōmyō resident scene | 1 | 3 | 0.470 ms | 0.625 ms |
| Kōmyō with full adapter sync | 1 | 3 | 0.615 ms | 1.290 ms |

Automatic batching reduced scene draws. Explicit Three.js instancing was fastest here. The shaders and extra passes differ, and both Kōmyō paths benefit from an unchanged view. No game FPS, mobile performance or GPU speedup can be inferred from this test.
