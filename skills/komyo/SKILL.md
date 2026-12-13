---
name: komyo
description: Build Rust and WebAssembly 3D scenes, playable games, agent-driven Pipe DSL stages, MCP verification loops, and interactive GLB/VRM models with Komyo. Use when authoring 3D scenes, porting Three.js projects, preparing rigged characters, or gating renders with the 9-check strict oracle.
---

# Komyo Agent-First 3D Production Workflow

Find the Komyo checkout by its `Cargo.toml` and `scripts/build-web.sh`. Check `llms.txt` (~500-token progressive spec), `docs/komyo-pipe.gbnf`, `docs/stage-schema.json`, and `web/stage.d.ts` before authoring.

## 1. Progressive Authoring Loop (Komyo-Pipe DSL + CAS + Oracle)

Prefer the compact **Komyo-Pipe DSL** (`stage.eval(script)` in browser or `komyo eval` / MCP `eval` in Rust) over verbose imperative boilerplate:

```text
ped  = cylinder(1.2, 0.25) | mat("matte_clay") | align_y0()
hero = box(0.8, 1.5, 0.8) | mat("brushed_titanium") | snap_to(ped, side="top")
halo = torus(0.9, 0.08) | mat("neon_cyan") | place(0, 1.2, 0) | rot(25, 0, -12)
light("studio")
camera(fov=38) | frame(hero, fill=0.62, az=32, el=20)
assert(in_view(hero), clipped(hero) == false, coverage(hero) >= 0.15, grounded(ped), watertight(hero))
```

1. **Author and ground**: use `align_y0()` and `snap_to(target, side="top"|"bottom"|"left"|"right"|"front"|"back")` so contacts are exact (`worldMin.y == 0`) instead of guessing heights.
2. **Checkpoint with CAS**: call `stage.commit(label)` (or MCP `tx { action: "commit" }`) before risky edits. Every revision is keyed by a 16-hex SHA-256 digest and reverts in `< 1 ms` via `stage.revert(rev)` with semantic `stage.diff(revA, revB)`.
3. **Gate with the 9-check `--strict` oracle**: run `stage.oracle({ focusEntity, groundedEntities })` (or `komyo eval --strict`). It verifies `non_empty`, `finite_geometry`, `framing_in_view`, `framing_unclipped`, `coverage_band`, `exposure_ok`, `contrast_ok`, `ground_contact`, and `manifold_clean`, returning a concrete `hint` for any failed invariant.
4. **Inspect 4 views in one image**: call `await stage.contactSheet({ target })` (or MCP `export { format: "4view" }`) to capture Front, Right, Top, and 3/4 Hero in one labeled 2x2 PNG without disturbing the live camera.
5. **Export portable assets**: call `stage.exportGlb()` or MCP `export { format: "glb" }` to write a self-contained binary glTF 2.0 scene that round-trips cleanly back into `stage.addGlb(...)` and `komyo inspect`.

## 2. 4-Tool MCP Server (`komyo mcp`)

Wire Komyo into any MCP-compatible agent with ~500 tokens of total schema:

```json
{ "mcpServers": { "komyo": { "command": "komyo", "args": ["mcp"] } } }
```

- `eval`: execute Komyo-Pipe script or transactional `StageOp[]`, auto-commit CAS rev, optional `strict: true` oracle gate.
- `inspect`: query entity AABBs, screen projections, `WT`/`B`/`NM` manifold counts, CAS history, and oracle diagnostics.
- `tx`: `begin`, `commit`, `revert`, `rollback`, `log`, `diff` over content-addressed revisions.
- `export`: write `json`, `glb`, `png`, or `4view` contact sheets (strict-gated when requested).

## 3. Ecosystem Interop (`wrong.systems/stack/` Pipeline)

- **Sculta** (hard-surface CAD): author watertight mechanical/architectural parts in Sculta, export `.glb`, load via `stage.addGlb(...)` or `World::add_glb`.
- **Hullyeah** (mesh conditioning & topology): check `stage.checkManifold(id)` / `komyo::mesh_ops::check_manifold` (`WT=OK`, `B=0`, `NM=0`); clean imported seams with `weld(eps=1e-5)`, `recompute_normals()`, `center()`, and `normalize_scale()`.
- **BoneDry** (character rigs & animation): load VRM 0.x/1.0 or rigged GLB with `animated: true, clips: true`; read `actor.bones` / `world.rigInfo(id)` before mount; pose via `actor.setBone(name, { pitchDeg, yawDeg, rollDeg })` (composing onto authored rest rotation) or `RotationClip` playback + shortest-arc `crossfade`. Keep smooth normals, non-zero weights, and `<= 256` active joints so GPU skinning stays active (`paletteBytes > 0`).
- **Jolteon** (visual & geometry oracle): treat the 9-check `--strict` oracle + 4-view contact sheet as the acceptance gate before declaring any scene complete.
- **Rootcause** (CAS undo & bisection): commit each design step and bisect regressions with `stage.diff(a, b)` and `< 1 ms` `stage.revert(rev)`.
- **Clipen** (deterministic frame & video capture): step deterministically via `stage.render(seconds)` and capture race-free PNGs with `stage.snapshot()` (synchronous post-draw copy).

## 4. Three.js Migration & Game Loops

- **Three.js migration**: use `importThree(viewer, threeScene)` and `cameraView(threeCamera, scratch19)` from `web/three-adapter.js`, call `bridge.sync()` after animation mixer updates, and inspect `bridge.warnings`. Reimport only on topology, material handle, instance count, or visibility changes.
- **Playable loops**: keep simulation authoritative (`komyo::motion::FixedClock`, `Feedback`), keep audio/HUD/accessibility in the host (see `src/hoshi.rs` and `web/hoshi.js`), and never rebuild GPU buffers per frame (update via `stage.move`, `stage.material`, `viewer.setTransforms`, `viewer.moveActor`, `viewer.poseActor`).

## 5. Verification Before Completion

Run checks against the real consumer before shipping:
- Source hygiene: `bash scripts/check-source.sh` (zero em-dashes, zero Three.js imports in `web/*.js`, clean GPU/browser boundaries).
- Browser SDK & E2E: `node --check web/stage.js`, `node tests/stage.mjs webgl2`, `node tests/stage.mjs webgpu`, `node tests/bridge.mjs webgl2`, `node tests/skin.mjs webgl2`, `npm test`.
- Rust core: `cargo test --locked`, `cargo test --locked --example agent_stage`, `cargo clippy --locked --all-targets -- -D warnings` (run heavy builds on the designated build farm when instructed).
- Inspect saved PNGs / 4-view contact sheets at full size and thumbnail size; confirm state changes move pixels, atomic rollback leaves pixels unchanged, and `dispose()` leaves zero console errors.
