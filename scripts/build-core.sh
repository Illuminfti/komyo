#!/usr/bin/env bash
# Build the slim game-runtime core WASM (`web/pkg-core`) + lazy Worker-only asset decoder
# (`web/pkg-assets`: GLB/VRM 0.x+1.0 + EXT_meshopt + VRMA + Basis Universal Zstd UASTC / BasisLZ ETC1S -> KMDL/KVRM/KTXP).
set -euo pipefail
cd "$(dirname "$0")/.."

CARGO_BUILD_ARGS=(--locked --target wasm32-unknown-unknown --lib --profile web-core)
CARGO_CMD=(cargo)
EXTRA_RUSTFLAGS="--remap-path-prefix=${CARGO_HOME:-$HOME/.cargo}=/cargo --remap-path-prefix=$PWD=."
if [[ "${KOMYO_SIMD:-1}" == 1 ]]; then
    EXTRA_RUSTFLAGS="$EXTRA_RUSTFLAGS -C target-feature=+simd128"
fi

# Use nightly + build-std + panic=immediate-abort when installed (cuts ~30 KiB gz of libstd/panic overhead).
if [[ "${KOMYO_BUILD_STD:-auto}" != "0" ]] && rustup run nightly rustc --version >/dev/null 2>&1; then
    NIGHTLY_SYSROOT="$(rustup run nightly rustc --print sysroot)"
    if [[ -d "$NIGHTLY_SYSROOT/lib/rustlib/src/rust/library" ]]; then
        CARGO_CMD=(cargo +nightly)
        CARGO_BUILD_ARGS+=(-Z build-std=std,panic_abort -Z build-std-features=optimize_for_size)
        EXTRA_RUSTFLAGS="$EXTRA_RUSTFLAGS -Z unstable-options -C panic=immediate-abort"
    fi
fi

export CARGO_TARGET_WASM32_UNKNOWN_UNKNOWN_RUSTFLAGS="${CARGO_TARGET_WASM32_UNKNOWN_UNKNOWN_RUSTFLAGS:-} $EXTRA_RUSTFLAGS"

opt_and_link() {
    local target_wasm="$1"
    local target_js="$2"
    local opt_level="${3:--Oz}"
    if command -v wasm-opt >/dev/null 2>&1; then
        local wasm_opt_ver
        wasm_opt_ver=$(wasm-opt --version 2>/dev/null | awk '{print $3}' || echo 0)
        if [[ "$wasm_opt_ver" =~ ^[0-9]+$ ]] && (( wasm_opt_ver >= 117 )); then
            local wasm_opt_flags=(
                "$opt_level"
                --gufa-optimizing
                --converge
                --merge-similar-functions
                --reorder-functions-by-name
                --low-memory-unused
                --zero-filled-memory
                --strip-debug
                --strip-producers
                --minify-imports-and-exports-and-modules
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
            cp "$target_wasm" "${target_wasm}.orig"
            wasm-opt "${wasm_opt_flags[@]}" "$target_wasm" -o "${target_wasm}.opt" > "${target_wasm}.map"
            mv "${target_wasm}.opt" "$target_wasm"
            node -e '
const fs = require("node:fs");
const [origWasmPath, minWasmPath, mapPath, jsPath] = process.argv.slice(1);
const origMod = new WebAssembly.Module(fs.readFileSync(origWasmPath));
const minMod = new WebAssembly.Module(fs.readFileSync(minWasmPath));
const origImports = WebAssembly.Module.imports(origMod);
const minImports = WebAssembly.Module.imports(minMod);
const origExports = WebAssembly.Module.exports(origMod);
const minExports = WebAssembly.Module.exports(minMod);

const origImpByMod = new Map();
const origImpNames = new Set();
for (const imp of origImports) {
  origImpNames.add(imp.name);
  if (!origImpByMod.has(imp.module)) origImpByMod.set(imp.module, []);
  origImpByMod.get(imp.module).push(imp.name);
}
const origExpNames = new Set(origExports.map(e => e.name));
const minImpMods = new Set(minImports.map(i => i.module));
if (minImpMods.size > 1) {
  throw new Error("Expected single minified import module, got: " + [...minImpMods].join(","));
}
const minModName = [...minImpMods][0] || "a";
const minImpNames = new Set(minImports.map(i => i.name));
const minExpNames = new Set(minExports.map(e => e.name));

const impMap = new Map();
const expMap = new Map();
for (const line of fs.readFileSync(mapPath, "utf8").split("\n")) {
  const idx = line.indexOf(" => ");
  if (idx < 0) continue;
  const oldN = line.slice(0, idx);
  const newN = line.slice(idx + 4);
  const isImp = origImpNames.has(oldN);
  const isExp = origExpNames.has(oldN);
  if (isImp && isExp) throw new Error("Ambiguous import/export name: " + oldN);
  if (isImp) impMap.set(oldN, newN);
  else if (isExp) expMap.set(oldN, newN);
}

let js = fs.readFileSync(jsPath, "utf8");
const getImpStart = js.indexOf("function __wbg_get_imports(");
const retIdx = js.indexOf("return {\n        __proto__: null,", getImpStart);
const retEnd = js.indexOf("    };\n}", retIdx);
if (getImpStart < 0 || retIdx < 0 || retEnd < 0) {
  throw new Error("Unexpected wasm-bindgen __wbg_get_imports layout in " + jsPath);
}

let impBody = js.slice(getImpStart, retIdx);
let retBlock = js.slice(retIdx, retEnd + 8);
let before = js.slice(0, getImpStart);
let after = js.slice(retEnd + 8);

// Rename import0 property keys matching origImports
impBody = impBody.replace(/^(\s{8})([A-Za-z0-9_$]+)(:\s*function\()/gm, (m, sp, key, tail) => {
  const mapped = impMap.get(key);
  return mapped ? `${sp}${mapped}${tail}` : m;
});

// Parse returned module table (`"./...": importN`) and merge snippet modules into import0 under minModName
const modEntries = [...retBlock.matchAll(/"([^"]+)":\s*([A-Za-z0-9_$]+)/g)];
const extraAssigns = [];
let primaryObj = "import0";
for (const [, modPath, objVar] of modEntries) {
  if (modPath.endsWith("_bg.js")) {
    primaryObj = objVar;
    continue;
  }
  const names = origImpByMod.get(modPath) || [];
  for (const oldN of names) {
    const newN = impMap.get(oldN);
    if (!newN) throw new Error("Missing minified import mapping for snippet export: " + oldN);
    extraAssigns.push(`    ${primaryObj}[${JSON.stringify(newN)}] = ${objVar}.${oldN};`);
  }
}
const newRetBlock = (extraAssigns.length ? extraAssigns.join("\n") + "\n" : "")
  + `    return {\n        __proto__: null,\n        ${JSON.stringify(minModName)}: ${primaryObj},\n    };\n}`;

// Remap wasm.<exportName> references across the entire JS file
const remapWasm = s => s.replace(/\bwasm\.([A-Za-z0-9_$]+)\b/g, (m, key) => {
  const mapped = expMap.get(key);
  return mapped ? `wasm.${mapped}` : m;
});
before = remapWasm(before);
impBody = remapWasm(impBody);
after = remapWasm(after);

// Keep `.memory` alias on the returned exports object from __wbg_finalize_init
const memKey = expMap.get("memory");
if (memKey && memKey !== "memory") {
  after = after.replace(
    "    return wasm;\n}",
    `    return Object.assign(Object.create(null), wasm, { memory: wasm.${memKey} });\n}`
  );
}

const finalJs = before + impBody + newRetBlock + after;

// Verify every export referenced on `wasm.<id>` exists in minMod
for (const m of finalJs.matchAll(/\bwasm\.([A-Za-z0-9_$]+)\b/g)) {
  if (!minExpNames.has(m[1])) {
    throw new Error(`Remapped JS references missing wasm export: wasm.${m[1]}`);
  }
}
// Verify every import in minMod was provided
const provided = new Set();
for (const m of impBody.matchAll(/^\s{8}([A-Za-z0-9_$]+):\s*function\(/gm)) provided.add(m[1]);
for (const line of extraAssigns) {
  const mm = line.match(/\["([^"]+)"\]/);
  if (mm) provided.add(mm[1]);
}
for (const imp of minImports) {
  if (!provided.has(imp.name)) {
    throw new Error(`Remapped JS missing minified wasm import: ${imp.module}.${imp.name}`);
  }
}

fs.writeFileSync(jsPath, finalJs);
' "${target_wasm}.orig" "$target_wasm" "${target_wasm}.map" "$target_js"
            rm -f "${target_wasm}.orig" "${target_wasm}.map"
        fi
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
        return
    fi
    node -e '
const fs = require("node:fs");
const p = process.argv[1];
const src = fs.readFileSync(p, "utf8");
let out = "", i = 0;
const n = src.length;
while (i < n) {
  const c = src[i], next = src[i + 1];
  if (c === "\"" || c === "\x27" || c === "`") {
    const q = c; out += c; i++;
    while (i < n) {
      const ch = src[i]; out += ch; i++;
      if (ch === "\\" && i < n) { out += src[i++]; continue; }
      if (ch === q) break;
    }
  } else if (c === "/" && next === "/") {
    i += 2; while (i < n && src[i] !== "\n") i++;
  } else if (c === "/" && next === "*") {
    i += 2; while (i < n && !(src[i] === "*" && src[i + 1] === "/")) i++; i += 2;
  } else { out += c; i++; }
}
fs.writeFileSync(p, out.split("\n").map(l => l.trim()).filter(Boolean).join("\n") + "\n");
' "$target_js"
}

# 1) Main-thread slim core renderer (web/pkg-core)
"${CARGO_CMD[@]}" build "${CARGO_BUILD_ARGS[@]}" --no-default-features --features core-webgl
mkdir -p web/pkg-core
wasm-bindgen --target web --out-dir web/pkg-core --out-name komyo_core target/wasm32-unknown-unknown/web-core/komyo.wasm
opt_and_link web/pkg-core/komyo_core_bg.wasm web/pkg-core/komyo_core.js
minify_js web/pkg-core/komyo_core.js

# 2) Lazy Worker-only asset decoder (web/pkg-assets: GLB/VRM/Meshopt/VRMA + Basis KTX2)
#    Compiled at opt-level 3 (preserving fat LTO + immediate-abort panic + zero backtrace bloat)
#    for 2x-3x faster Zstd/UASTC/ETC1S/Meshopt decoding in Web Workers!
"${CARGO_CMD[@]}" build "${CARGO_BUILD_ARGS[@]}" --config 'profile.web-core.opt-level=3' --no-default-features --features assets-worker
mkdir -p web/pkg-assets
wasm-bindgen --target web --out-dir web/pkg-assets --out-name komyo_assets target/wasm32-unknown-unknown/web-core/komyo.wasm
opt_and_link web/pkg-assets/komyo_assets_bg.wasm web/pkg-assets/komyo_assets.js -O3
minify_js web/pkg-assets/komyo_assets.js

# 3) Smoke-instantiate both linked WASM modules in Node to guarantee zero import/export mismatch
node --input-type=module -e '
import fs from "node:fs";
import * as core from "./web/pkg-core/komyo_core.js";
import * as assets from "./web/pkg-assets/komyo_assets.js";
const cExp = core.initSync({ module: fs.readFileSync("./web/pkg-core/komyo_core_bg.wasm") });
const aExp = assets.initSync({ module: fs.readFileSync("./web/pkg-assets/komyo_assets_bg.wasm") });
if (!(cExp.memory instanceof WebAssembly.Memory)) throw new Error("pkg-core missing .memory");
if (!(aExp.memory instanceof WebAssembly.Memory)) throw new Error("pkg-assets missing .memory");
const w = new core.World();
w.free();
'

# Measure raw, gzip -9, and brotli -11 (via Node zlib for zero external deps)
node -e '
const fs = require("node:fs");
const zlib = require("node:zlib");
function measure(p) {
  const b = fs.readFileSync(p);
  const gz = zlib.gzipSync(b, { level: 9 }).length;
  const br = zlib.brotliCompressSync(b, { params: { [zlib.constants.BROTLI_PARAM_QUALITY]: 11 } }).length;
  return { raw: b.length, gz, br };
}
const cW = measure("web/pkg-core/komyo_core_bg.wasm");
const cJ = measure("web/pkg-core/komyo_core.js");
const aW = measure("web/pkg-assets/komyo_assets_bg.wasm");
const aJ = measure("web/pkg-assets/komyo_assets.js");
const core = { raw: cW.raw + cJ.raw, gz: cW.gz + cJ.gz, br: cW.br + cJ.br };
const assets = { raw: aW.raw + aJ.raw, gz: aW.gz + aJ.gz, br: aW.br + aJ.br };
const total = { raw: core.raw + assets.raw, gz: core.gz + assets.gz, br: core.br + assets.br };
const kib = n => (n / 1024).toFixed(1);
console.log(`pkg-core:   wasm=${kib(cW.raw)} KiB (gz=${kib(cW.gz)}, br=${kib(cW.br)}), js=${kib(cJ.raw)} KiB (gz=${kib(cJ.gz)}, br=${kib(cJ.br)}) -> TOTAL gz=${kib(core.gz)} KiB, br=${kib(core.br)} KiB`);
console.log(`pkg-assets: wasm=${kib(aW.raw)} KiB (gz=${kib(aW.gz)}, br=${kib(aW.br)}), js=${kib(aJ.raw)} KiB (gz=${kib(aJ.gz)}, br=${kib(aJ.br)}) -> TOTAL gz=${kib(assets.gz)} KiB, br=${kib(assets.br)} KiB`);
console.log(`COMBINED:   raw=${kib(total.raw)} KiB, gz=${kib(total.gz)} KiB, br=${kib(total.br)} KiB (Bunny Brawl three+vrm+basis: 509.6 KiB gz / 419.3 KiB br)`);
if (process.env.KOMYO_SKIP_SIZE_GATE !== "1") {
  if (core.gz > 259584) { console.error(`FAIL: pkg-core gz (${kib(core.gz)} KiB) > 253.5 KiB gate`); process.exit(1); }
  if (core.br > 212582) { console.error(`FAIL: pkg-core br (${kib(core.br)} KiB) > 207.6 KiB gate`); process.exit(1); }
  if (total.gz > 460800) { console.error(`FAIL: combined gz (${kib(total.gz)} KiB) > 450.0 KiB gate`); process.exit(1); }
}
'
