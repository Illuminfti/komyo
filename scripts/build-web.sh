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
# Inline any wasm-bindgen inline_js snippets (e.g. gl_cmd) into web/pkg/komyo.js so
# standalone packed HTML bundles (`pack demo`, `pack-game`, `scripts/package.sh`) remain self-contained.
if [[ -d web/pkg/snippets ]]; then
    esbuild_bin=""
    if command -v esbuild >/dev/null 2>&1; then
        esbuild_bin="$(command -v esbuild)"
    elif [[ -x /home/ubuntu/work/bunny-brawl/node_modules/.bin/esbuild ]]; then
        esbuild_bin="/home/ubuntu/work/bunny-brawl/node_modules/.bin/esbuild"
    fi
    if [[ -n "$esbuild_bin" ]]; then
        "$esbuild_bin" web/pkg/komyo.js --bundle --format=esm --target=es2022 --outfile=web/pkg/komyo.js.bundled
        mv web/pkg/komyo.js.bundled web/pkg/komyo.js
        rm -rf web/pkg/snippets
    else
        node -e '
const fs = require("node:fs");
const path = require("node:path");
let js = fs.readFileSync("web/pkg/komyo.js", "utf8");
const seen = new Map();
js = js.replace(/^import\s+\{([^}]+)\}\s+from\s+["\x27](\.\/snippets\/[^"\x27]+)["\x27];?\r?\n/gm, (_, _names, rel) => {
  if (!seen.has(rel)) {
    const src = fs.readFileSync(path.join("web/pkg", rel), "utf8").replace(/\bexport\s+function\s+/g, "function ");
    seen.set(rel, src);
    return src + "\n";
  }
  return "";
});
js = js.replace(/^import\s+\*\s+as\s+(\w+)\s+from\s+["\x27](\.\/snippets\/[^"\x27]+)["\x27];?\r?\n/gm, (_, alias, rel) => {
  const src = seen.get(rel) || fs.readFileSync(path.join("web/pkg", rel), "utf8");
  const fns = [...src.matchAll(/\bfunction\s+(\w+)\s*\(/g)].map(m => m[1]);
  const prefix = seen.has(rel) ? "" : src.replace(/\bexport\s+function\s+/g, "function ") + "\n";
  seen.set(rel, src);
  return `${prefix}const ${alias} = { ${fns.join(", ")} };\n`;
});
fs.writeFileSync("web/pkg/komyo.js", js);
'
        rm -rf web/pkg/snippets
    fi
fi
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
