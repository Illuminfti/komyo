#!/usr/bin/env bash
# Build the slim game-runtime core WASM (WebGL 2 + Raw Shaders + GPU Skin/256 Morphs +
# Live Mutable Scene + VRM 0.x/1.0 Expressions/LookAt + MSAA/MRT Multi-Pass RenderGraph +
# Pure-Rust Basis Universal KTX2 [Zstd UASTC + ETC1S -> BC7/BC1/ETC2/ASTC] + WebP +
# Runtime PMREM + EXT_meshopt_compression) stripped of offline pathtrace/splat/physics/showcase.
# Target: <= 600 KiB gzipped (raw size competitive with Three.js + Khronos Basis + VRM + loaders).
set -euo pipefail
cd "$(dirname "$0")/.."
if [[ "${KOMYO_SIMD:-1}" == 1 ]]; then
    export CARGO_TARGET_WASM32_UNKNOWN_UNKNOWN_RUSTFLAGS="${CARGO_TARGET_WASM32_UNKNOWN_UNKNOWN_RUSTFLAGS:-} -C target-feature=+simd128"
fi
export CARGO_TARGET_WASM32_UNKNOWN_UNKNOWN_RUSTFLAGS="${CARGO_TARGET_WASM32_UNKNOWN_UNKNOWN_RUSTFLAGS:-} --remap-path-prefix=${CARGO_HOME:-$HOME/.cargo}=/cargo --remap-path-prefix=$PWD=."
cargo build --locked --target wasm32-unknown-unknown --lib --no-default-features --features core-webgl --profile web-core
mkdir -p web/pkg-core
wasm-bindgen --target web --out-dir web/pkg-core --out-name komyo_core target/wasm32-unknown-unknown/web-core/komyo.wasm
if command -v wasm-opt >/dev/null 2>&1; then
    wasm_opt_ver=$(wasm-opt --version 2>/dev/null | awk '{print $3}' || echo 0)
    if [[ "$wasm_opt_ver" =~ ^[0-9]+$ ]] && (( wasm_opt_ver >= 117 )); then
        wasm_opt_flags=(
            -Oz
            --converge
            --merge-similar-functions
            --low-memory-unused
            --zero-filled-memory
            --strip-debug
            --strip-producers
            --enable-bulk-memory
            --enable-nontrapping-float-to-int
            --enable-sign-ext
            --enable-mutable-globals
            --enable-reference-types
            --enable-multivalue
        )
        if [[ "${KOMYO_SIMD:-1}" == 1 ]]; then
            wasm_opt_flags+=(--enable-simd)
        fi
        wasm-opt "${wasm_opt_flags[@]}" web/pkg-core/komyo_core_bg.wasm -o web/pkg-core/komyo_core_bg.wasm.opt
        mv web/pkg-core/komyo_core_bg.wasm.opt web/pkg-core/komyo_core_bg.wasm
    fi
fi
raw_bytes=$(wc -c < web/pkg-core/komyo_core_bg.wasm)
gz_bytes=$(gzip -9 -c web/pkg-core/komyo_core_bg.wasm | wc -c)
js_bytes=$(wc -c < web/pkg-core/komyo_core.js)
echo "komyo_core_bg.wasm: raw=${raw_bytes} B, gzip=${gz_bytes} B ($(awk "BEGIN{printf \"%.1f\", ${gz_bytes}/1024}") KiB), js=${js_bytes} B"
if (( gz_bytes > 614400 )); then
    echo "ERROR: komyo_core_bg.wasm gzipped (${gz_bytes} B) exceeds 600 KiB (614400 B) gate!" >&2
    exit 1
fi
