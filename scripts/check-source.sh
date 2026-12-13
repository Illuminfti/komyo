#!/usr/bin/env bash
# These checks also run on hosts without the local pre-push hook.
set -euo pipefail

reject() {
  local reason=$1
  shift
  if git grep --name-only -IE "$@"; then
    echo "$reason" >&2
    exit 1
  else
    [[ $? == 1 ]] || exit 1
  fi
}

if git ls-files | grep -Ei '(^|/)(\.env[^/]*|\.credentials\.json|\.git-credentials|auth\.json|id_(rsa|ed25519)|\.gitleaks(ignore|\.toml))$|\.(pem|p12|key)$'; then
  echo "Remove tracked credential or scanner override files" >&2
  exit 1
fi
reject "Unresolved merge marker or em dash" $'^(<<<<<<< |=======$|>>>>>>> )|\u2014' -- .
reject "Scene data and simulation must remain GPU and browser independent" \
  '\b(wgpu|web_sys|js_sys|wasm_bindgen|pollster|render|browser)[[:space:]]*::' -- \
  src/scene.rs src/glb.rs src/glb src/streams.rs src/motion.rs src/effects.rs
reject "The viewer and adapter must run without importing Three.js" \
  "['\"]three(/|['\"])" -- 'web/*.js' 'web/*.mjs'
