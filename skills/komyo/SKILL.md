---
name: komyo
description: Build Rust and WebAssembly 3D scenes, playable games and interactive models with Kōmyō. Use when porting an existing Three.js project, preparing GLB or VRM characters for Kōmyō, or evaluating its visual and runtime performance.
---

# Kōmyō production workflow

Find the Kōmyō checkout by its Cargo package and `scripts/build-web.sh`. Run the following commands there. Check the installed revision's public Rust docs and generated `web/pkg/komyo.d.ts` before choosing an API.

## Establish one reproducible shot

Pick a camera, resolution, simulation tick and player input. Record the silhouette or movement that must read, the surface that needs a convincing highlight, and the timing that matters. Capture that shot in the existing application before a migration. Keep the original replay and assets private when they belong to the game.

## Choose a path

- For a new Rust scene, use `Scene` and share geometry and material indices across repeated parts. Use `Scene::local_material` for a deliberate local edit. Use `World` for distinct actors. Upload once and move the actors, or stream instance transforms. Keep fixed topology between uploads.
- For a current Three.js project, preserve the current update loop during comparison. Pass the group's visible meshes through `importThree`, run the existing animation mixer before `sync()`, then pass `cameraView(camera, scratch)` to `drawCamera`. Record every warning. Reimport after a material, visibility or topology change. Port one shader or interaction at a time. Exercise a replay in both implementations before removing the old path.
- For an asset, export a self-contained GLB with the complete hierarchy and visible geometry. In Sculta, include the scene when exporting multipart work. In Blender, check pivots, units, normals, UVs and the bind pose. Inspect actual mesh contacts and silhouette from more than one direction. For compressed assets see `tools/prepare.mjs`. Preserve the source and verify usage rights for models, images, fonts and sounds.
- Run `cargo run -- inspect model.glb` and investigate warnings before optimizing. Test the final texture resolution in motion. Keep base color and emission in sRGB, normal and packed roughness G / metallic B as data. Use roughness and modeled bevels to control highlights. Compare the studio and Ink presets at the same camera. Inspect skin, hair cutouts and the far side of the model separately.
- For characters, call `World.addGlb` with animation enabled. Read `rigInfo` before transferring the world to the viewer. Bind by humanoid index when available, preserve the original local XYZW rotations, and apply edits to a separate buffer. Verify a turn and exact return to rest. For embedded LINEAR rotation-only GLB clips use `RotationClip.fromGlb` and sample into a reusable pose. Crossfade only clips with the same skeleton and node order. Translation, scale, expressions, spring motion and VRMA retargeting require separate support. Check `paletteBytes` on mounted rigs. Use `World::pose` for deformed CPU geometry.
- For an animation migration, fix the frame indices and camera first. Compare silhouette and foreground color against the original at rest, in motion and after an invalid edit. Verify a return to the exact starting pose. Exercise opaque, cutout, transparent, wireframe and Ink branches. Preserve the CPU path for zero weights, flat normals and large palettes.

## Build the playable loop

Keep the simulation authoritative. Use `motion::FixedClock` for bounded steps and stable input ordering, and `Feedback` for short visual reactions. Advance effects from simulation events with a seed and an expiry time. For a catch, give the player a readable approach, an exact contact frame, a directional burst, a short decay and a return to neutral. Check the next input still works during that decay.

Keep sound scheduling, touch targets, accessibility and focus in the host. Resume audio on user input and expose mute. Trigger cues on event edges so repeated draws stay silent. Verify portrait layout, keyboard, touch, reduced motion and tab suspension. Inspect `src/hoshi.rs` and `web/hoshi.js` for the split between simulation and presentation.

## Verify the actual consumer

Run the locked Rust tests, `npm test` and `bash scripts/build-web.sh`. Open the resulting HTML offline. Run `node tests/browser.mjs` and both `node tests/bridge.mjs webgpu` and `node tests/bridge.mjs webgl2`. Run `node tests/skin.mjs` to exercise embedded playback and CPU/GPU parity. Inspect the saved frames at normal size and thumbnail size. Confirm a state change changes pixels, pause freezes the frame and reset restores it.

Use `tools/compare.mjs` to investigate batching. Compare with explicit instancing and equivalent assets. Report backend, device, timing boundary, resolution, warmup, sample count and tail latency. Separate simulation, pose, upload, draw submission and presentation. A reduction in color draws alone says nothing conclusive about frame rate. Keep a working fallback for unported game features until a replay, matched screenshots and target-device measurements agree.
