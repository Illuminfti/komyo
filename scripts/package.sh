#!/usr/bin/env bash
# Package the browser SDK, examples and offline demos after build-web.sh.
set -euo pipefail
cd "$(dirname "$0")/.."
tmp=$(mktemp -d dist/.sdk.XXXXXX)
trap 'rm -rf -- "$tmp"' EXIT
zip -q -X "$tmp/komyo-web.zip" README.md web/{index.html,style.css,app.js,hoshi.html,hoshi.js,three-adapter.js,three-adapter.d.ts} \
    web/pkg/{komyo.js,komyo.d.ts,komyo_bg.wasm,komyo_bg.wasm.d.ts,THIRD_PARTY.txt}
mv "$tmp/komyo-web.zip" dist/komyo-web.zip
(cd dist && sha256sum komyo.html hoshi.html komyo-web.zip > SHA256SUMS)
