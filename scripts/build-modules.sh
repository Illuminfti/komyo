#!/usr/bin/env bash
# Build standalone lazy WASM modules:
#   - web/pkg-voxel (`DestructionWorld` exact-bounds sparse destruction + `VoxelWorld` chunked SDF/blocky engine)
#   - web/pkg-ozz   (`ozz-animation 0.17.0` v7 little-endian `sampleClip` + `OzzClip` SoA runtime)
# Zero bytes added to main-thread `web/pkg-core`.
set -euo pipefail
cd "$(dirname "$0")/.."

CARGO_BUILD_ARGS=(--locked --target wasm32-unknown-unknown --lib --profile web-core)
VOXEL_OPT_ARG=(--config 'profile.web-core.opt-level="z"')
OZZ_OPT_ARG=(--config 'profile.web-core.opt-level=3')
CARGO_CMD=(cargo)
EXTRA_RUSTFLAGS="--remap-path-prefix=${CARGO_HOME:-$HOME/.cargo}=/cargo --remap-path-prefix=$PWD=."
if [[ "${KOMYO_SIMD:-1}" == 1 ]]; then
    EXTRA_RUSTFLAGS="$EXTRA_RUSTFLAGS -C target-feature=+simd128"
fi
if [[ "${KOMYO_BUILD_STD:-auto}" != "0" ]] && rustup run nightly rustc --version >/dev/null 2>&1; then
    NIGHTLY_SYSROOT="$(rustup run nightly rustc --print sysroot)"
    if [[ -d "$NIGHTLY_SYSROOT/lib/rustlib/src/rust/library" ]]; then
        CARGO_CMD=(cargo +nightly)
        CARGO_BUILD_ARGS+=(-Z build-std=std,panic_abort -Z build-std-features=optimize_for_size)
        EXTRA_RUSTFLAGS="$EXTRA_RUSTFLAGS -Z unstable-options -C panic=immediate-abort"
    fi
fi
export CARGO_TARGET_WASM32_UNKNOWN_UNKNOWN_RUSTFLAGS="${CARGO_TARGET_WASM32_UNKNOWN_UNKNOWN_RUSTFLAGS:-} $EXTRA_RUSTFLAGS"

opt_wasm() {
    local target_wasm="$1"
    if command -v wasm-opt >/dev/null 2>&1; then
        local flags=(-O3 --converge --strip-debug --strip-producers --enable-bulk-memory --enable-nontrapping-float-to-int --enable-sign-ext --enable-mutable-globals --enable-reference-types --enable-multivalue)
        if [[ "${KOMYO_SIMD:-1}" == 1 ]]; then
            flags+=(--enable-simd)
        fi
        wasm-opt "${flags[@]}" "$target_wasm" -o "${target_wasm}.opt"
        mv "${target_wasm}.opt" "$target_wasm"
    fi
}

minify_js() {
    local target_js="$1"
    local esbuild_bin=""
    if command -v esbuild >/dev/null 2>&1; then
        esbuild_bin="$(command -v esbuild)"
    elif [[ -x /home/ubuntu/work/bunny-brawl/node_modules/.bin/esbuild ]]; then
        esbuild_bin="/home/ubuntu/work/bunny-brawl/node_modules/.bin/esbuild"
    fi
    if [[ -n "$esbuild_bin" ]]; then
        "$esbuild_bin" "$target_js" --bundle --minify --format=esm --target=es2022 --outfile="${target_js}.min"
        mv "${target_js}.min" "$target_js"
        rm -rf "$(dirname "$target_js")/snippets"
    fi
}

# 1) web/pkg-voxel
"${CARGO_CMD[@]}" build "${CARGO_BUILD_ARGS[@]}" "${VOXEL_OPT_ARG[@]}" --no-default-features --features voxel-wasm
mkdir -p web/pkg-voxel
wasm-bindgen --target web --out-dir web/pkg-voxel --out-name komyo_voxel target/wasm32-unknown-unknown/web-core/komyo.wasm
opt_wasm web/pkg-voxel/komyo_voxel_bg.wasm
minify_js web/pkg-voxel/komyo_voxel.js

# 2) web/pkg-ozz
"${CARGO_CMD[@]}" build "${CARGO_BUILD_ARGS[@]}" "${OZZ_OPT_ARG[@]}" --no-default-features --features ozz-wasm
mkdir -p web/pkg-ozz
wasm-bindgen --target web --out-dir web/pkg-ozz --out-name komyo_ozz target/wasm32-unknown-unknown/web-core/komyo.wasm
opt_wasm web/pkg-ozz/komyo_ozz_bg.wasm
minify_js web/pkg-ozz/komyo_ozz.js

# 3) Node smoke-tests + size report
node --input-type=module -e '
import fs from "node:fs";
import zlib from "node:zlib";
import * as voxel from "./web/pkg-voxel/komyo_voxel.js";
import * as ozz from "./web/pkg-ozz/komyo_ozz.js";

voxel.initSync({ module: fs.readFileSync("./web/pkg-voxel/komyo_voxel_bg.wasm") });
ozz.initSync({ module: fs.readFileSync("./web/pkg-ozz/komyo_ozz_bg.wasm") });

// Smoke-test DestructionWorld (thin 0.12m wall + 4-tile corner -6,-6 + roof cap collapse + camelCase JSON)
const dw = new voxel.DestructionWorld(0.75, -4.5);
const n = dw.registerBoxes(new Float32Array([
  -49.75, 0.0, -20.5, -42.75, 12.25, -11.0,
  -49.75, 12.25, -20.5, -42.75, 13.0, -11.0,
  -18.0, -5.25, -18.0, -6.0, 0.0, -6.0,
  -6.0, -5.25, -18.0, 6.0, 0.0, -6.0,
]));
if (n !== 4) throw new Error("expected 4 boxes");
const dirty = dw.carveBox(-49.95, 0.85, -20.7, -42.55, 3.8, -10.8);
if (!dirty.includes(0) || !dirty.includes(1)) throw new Error("expected tower + roof dirty");
const clusters = JSON.parse(dw.takeDetachedClusters());
if (clusters.length < 2) throw new Error("expected >=2 detached clusters, got " + clusters.length);
if (typeof clusters[0].sourceId !== "number" || !Array.isArray(clusters[0].halfExtents) || typeof clusters[0].voxelCount !== "number") {
  throw new Error("expected camelCase cluster JSON: " + JSON.stringify(clusters[0]));
}
const cv = dw.detachedClusterVertices(clusters[0].id);
const ci = dw.detachedClusterIndices(clusters[0].id);
if (cv.length === 0 || ci.length === 0) throw new Error("empty detached cluster mesh");
// Smoke-test opt-in sealed multi-piece fracture API on the detached tower cluster
const fracMeta = JSON.parse(dw.fractureCluster(clusters[0].id, 5, 7));
if (fracMeta.pieceCount !== 5 || fracMeta.pieces.length !== 5 || fracMeta.vertexCount <= 0) {
  throw new Error("bad fractureCluster metadata: " + JSON.stringify(fracMeta));
}
const fv = dw.fracturedClusterVertices();
const fi = dw.fracturedClusterIndices();
const fp = dw.fracturedClusterPieceIds();
const ff = dw.fracturedClusterIsFractureFace();
if (fv.length !== fracMeta.vertexCount * 8 || fi.length !== fracMeta.indexCount || fp.length !== fracMeta.vertexCount || ff.length !== fracMeta.vertexCount) {
  throw new Error("fractureCluster buffer length mismatch");
}
dw.clearFractureCache();
// Test flush seam into untouched neighbor tile 3
const seamDirty = dw.carveBox(-7.5, -1.5, -12.0, -6.01, 0.0, -10.5);
if (!seamDirty.includes(2) || !seamDirty.includes(3)) throw new Error("expected untouched neighbor tile 3 dirty: " + Array.from(seamDirty));
if (dw.cutMeshVertices(3).length === 0) throw new Error("untouched neighbor tile 3 missing seam wall");
if (dw.newlyCarvedCells().length === 0) throw new Error("empty newlyCarvedCells");
dw.free();

// Smoke-test opt-in 8^3 (9.375 cm) sparse microvoxel refinement API
const rdw = new voxel.DestructionWorld(0.75, -4.5);
if (rdw.enableRefinement(8) !== 8 || rdw.refinement() !== 8) throw new Error("enableRefinement(8) failed");
rdw.registerBoxes(new Float32Array([
  -12.0, -5.25, -12.0, 0.0, 0.0, 0.0,
   0.0,  -5.25, -12.0, 12.0, 0.0, 0.0,
]));
const rd1 = rdw.carveSphere(-0.4, -0.5, -6.0, 1.35);
if (!rd1.includes(0) || !rd1.includes(1)) throw new Error("refined seam carve missing dirty tiles");
const rmask = rdw.newlyRefinedCells();
if (rmask.length === 0 || rmask.length % 19 !== 0) throw new Error("bad newlyRefinedCells len: " + rmask.length);
if (rdw.newlyErasedMicroCount(0) <= 0 || rdw.refinedPageCount() <= 0) throw new Error("missing refined telemetry");
const grains = rdw.newlyFracturedGrains(64);
if (grains.length === 0 || grains.length % 7 !== 0 || grains.length > 64 * 7) {
  throw new Error("bad newlyFracturedGrains len: " + grains.length);
}
if (rdw.carveSphere(-0.4, -0.5, -6.0, 1.35).length !== 0 || rdw.newlyFracturedGrains(64).length !== 0) {
  throw new Error("repeated carve must emit zero grains");
}
rdw.free();

// Smoke-test OzzClip & sampleClip on real C++ compiled Bunny Brawl clip if present
const samplePath = "/tmp/bunny-ozz-h5c0/trialclips/encore_ace_serve_671c59e8f0.ozz";
if (fs.existsSync(samplePath)) {
  const bytes = new Uint8Array(fs.readFileSync(samplePath));
  const clip = new ozz.OzzClip(bytes);
  const out = ozz.sampleClip(bytes, clip.numTracks(), 61, clip.duration());
  if (out.length !== clip.numTracks() * 61 * 4 + 61 * 3) throw new Error("bad sampleClip len");
  clip.free();
}

function measure(p) {
  const b = fs.readFileSync(p);
  return {
    raw: b.length,
    gz: zlib.gzipSync(b, { level: 9 }).length,
    br: zlib.brotliCompressSync(b, { params: { [zlib.constants.BROTLI_PARAM_QUALITY]: 11 } }).length,
  };
}
const kib = x => (x / 1024).toFixed(1);
for (const [label, dir, name] of [
  ["pkg-voxel", "web/pkg-voxel", "komyo_voxel"],
  ["pkg-ozz  ", "web/pkg-ozz", "komyo_ozz"],
]) {
  const w = measure(`${dir}/${name}_bg.wasm`);
  const j = measure(`${dir}/${name}.js`);
  console.log(`${label}: wasm=${kib(w.raw)} KiB (gz=${kib(w.gz)}, br=${kib(w.br)}), js=${kib(j.raw)} KiB (gz=${kib(j.gz)}, br=${kib(j.br)}) -> TOTAL gz=${kib(w.gz+j.gz)} KiB, br=${kib(w.br+j.br)} KiB`);
}
'
