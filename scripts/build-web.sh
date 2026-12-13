#!/usr/bin/env bash
# Build the reusable browser package plus the double-clickable local viewer.
set -euo pipefail
cd "$(dirname "$0")/.."
# SIMD accelerates joint and camera matrices. Set KOMYO_SIMD=0 for older hosts.
if [[ "${KOMYO_SIMD:-1}" == 1 ]]; then
    export CARGO_TARGET_WASM32_UNKNOWN_UNKNOWN_RUSTFLAGS="${CARGO_TARGET_WASM32_UNKNOWN_UNKNOWN_RUSTFLAGS:-} -C target-feature=+simd128"
fi
# Remove build-machine paths from dependency panic locations embedded in Wasm.
export CARGO_TARGET_WASM32_UNKNOWN_UNKNOWN_RUSTFLAGS="${CARGO_TARGET_WASM32_UNKNOWN_UNKNOWN_RUSTFLAGS:-} --remap-path-prefix=${CARGO_HOME:-$HOME/.cargo}=/cargo --remap-path-prefix=$PWD=."
cargo build --locked --target wasm32-unknown-unknown --lib --features webgl --profile web
wasm-bindgen --target web --out-dir web/pkg target/wasm32-unknown-unknown/web/komyo.wasm
if command -v wasm-opt >/dev/null 2>&1; then
    wasm_opt_ver=$(wasm-opt --version 2>/dev/null | awk '{print $3}' || echo 0)
    if [[ "$wasm_opt_ver" =~ ^[0-9]+$ ]] && (( wasm_opt_ver >= 117 )); then
        wasm_opt_flags=(
            -O3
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
        wasm-opt "${wasm_opt_flags[@]}" web/pkg/komyo_bg.wasm -o web/pkg/komyo_bg.wasm.opt
        mv web/pkg/komyo_bg.wasm.opt web/pkg/komyo_bg.wasm
    fi
fi
python3 scripts/notices.py
mkdir -p dist
tmp=$(mktemp -d dist/.pack.XXXXXX)
trap 'rm -rf -- "$tmp"' EXIT
cargo run --quiet --locked --bin komyo -- pack demo "$tmp/komyo.html"
mv "$tmp/komyo.html" dist/komyo.html
cargo run --quiet --locked --bin komyo -- pack-game "$tmp/hoshi.html"
mv "$tmp/hoshi.html" dist/hoshi.html
