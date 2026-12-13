// Feed a tiny self-contained triangle and deterministic corruptions through
// the public CLI. Rejection is allowed for mutations. Crashes and hangs fail.
import assert from 'node:assert/strict';
import { spawnSync } from 'node:child_process';
import { mkdtempSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';

const json = Buffer.from(JSON.stringify({
  asset: { version: '2.0' },
  buffers: [{ byteLength: 36 }],
  bufferViews: [{ buffer: 0, byteLength: 36 }],
  accessors: [{ bufferView: 0, componentType: 5126, count: 3, type: 'VEC3',
    min: [0, 0, 0], max: [1, 1, 0] }],
  meshes: [{ primitives: [{ attributes: { POSITION: 0 } }] }],
  nodes: [{ mesh: 0 }],
  scenes: [{ nodes: [0] }],
}));
const padded = Math.ceil(json.length / 4) * 4;
const triangle = Buffer.alloc(28 + padded + 36);
triangle.write('glTF');
triangle.writeUInt32LE(2, 4);
triangle.writeUInt32LE(triangle.length, 8);
triangle.writeUInt32LE(padded, 12);
triangle.write('JSON', 16);
triangle.fill(32, 20, 20 + padded);
json.copy(triangle, 20);
triangle.writeUInt32LE(36, 20 + padded);
triangle.write('BIN\0', 24 + padded);
triangle.writeFloatLE(1, 28 + padded + 12);
triangle.writeFloatLE(1, 28 + padded + 28);

const dir = mkdtempSync(join(tmpdir(), 'komyo-corpus-'));
const input = join(dir, 'triangle.glb');
const cli = join(process.env.CARGO_TARGET_DIR || 'target', 'debug', 'komyo');
function replay(data, label, expected) {
  writeFileSync(input, data);
  const run = spawnSync(cli, ['inspect', input], { encoding: 'utf8', timeout: 5000 });
  if (run.error) throw run.error;
  const allowed = expected === undefined ? [0, 1] : [expected];
  assert.ok(allowed.includes(run.status), label + ' exited ' + (run.signal ?? run.status) + '\n' + run.stderr);
}

try {
  replay(triangle, 'baseline', 0);
  for (const cut of [0, 4, 12, 19, 20 + padded, triangle.length - 1]) {
    replay(triangle.subarray(0, cut), 'truncated at ' + cut, 1);
  }
  for (const offset of [0, 4, 8, 12, 16, 20 + padded, 24 + padded, 28 + padded]) {
    const bad = Buffer.from(triangle);
    bad.writeUInt32LE(0xffffffff, offset);
    replay(bad, 'invalid word at ' + offset, 1);
  }
  const count = process.argv.includes('--soak') ? 4096 : 32;
  let seed = 0x4b4d59;
  const next = () => (seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0);
  for (let i = 0; i < count; i++) {
    const sample = Buffer.from(triangle);
    for (let n = 0; n <= i % 4; n++) sample[next() % sample.length] ^= 1 << (next() >>> 29);
    replay(sample, 'mutation ' + i);
  }
  console.log('GLB replay passed with ' + count + ' deterministic mutations.');
} finally {
  rmSync(dir, { recursive: true, force: true });
}
