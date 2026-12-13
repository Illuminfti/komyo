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
python3 scripts/notices.py
mkdir -p dist
tmp=$(mktemp -d dist/.pack.XXXXXX)
trap 'rm -rf -- "$tmp"' EXIT
cargo run --quiet --locked --bin komyo -- pack demo "$tmp/komyo.html"
mv "$tmp/komyo.html" dist/komyo.html
cargo run --quiet --locked --bin komyo -- pack-game "$tmp/hoshi.html"
mv "$tmp/hoshi.html" dist/hoshi.html
