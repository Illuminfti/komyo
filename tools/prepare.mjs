// Offline adapter for trusted binary assets. Requires meshoptimizer and the
// Khronos KTX CLI (tested with 4.4.2). No external URLs are resolved.
//   node tools/prepare.mjs input.vrm                   # inspect only
//   node tools/prepare.mjs input.vrm --out model.glb  # create, never overwrite
//
// Keep accessor and node indices stable, including skins, inverse bind matrices,
// morph targets and VRM metadata. Quantized attributes remain in their original
// normalized form. The Rust importer handles KHR_mesh_quantization directly.
import { strict as assert } from 'node:assert'
import { execFileSync } from 'node:child_process'
import { readFileSync, statSync, writeFileSync } from 'node:fs'
import { MeshoptDecoder } from 'meshoptimizer/decoder'

const MAX_BYTES = 256 << 20
const codecs = ['EXT_meshopt_compression', 'KHR_meshopt_compression']
const basis = 'KHR_texture_basisu'
const supported = [...codecs, basis]

function range(data, start, size) {
  assert(Number.isSafeInteger(start) && start >= 0 && Number.isSafeInteger(size) &&
    size > 0 && size <= data.length - start, 'Buffer range out of bounds')
  return data.subarray(start, start + size)
}

function unpack(file) {
  assert(file.length >= 28 && file.toString('ascii', 0, 4) === 'glTF' &&
    file.readUInt32LE(4) === 2 && file.readUInt32LE(8) === file.length, 'Expected GLB 2.0')
  const json = range(file, 20, file.readUInt32LE(12))
  const end = 20 + json.length
  assert(file.toString('ascii', 16, 20) === 'JSON' &&
    file.toString('ascii', end + 4, end + 8) === 'BIN\0', 'Expected JSON and BIN chunks')
  const doc = JSON.parse(json.toString())
  const bytes = range(file, end + 8, file.readUInt32LE(end))
  assert(!doc.buffers.some(b => b.uri) && !doc.images?.some(im => im.uri), 'External data unsupported')
  return { doc, bin: range(bytes, 0, doc.buffers[0].byteLength) }
}

function removeExtension(object, key) {
  delete object.extensions[key]
  if (!Object.keys(object.extensions).length) delete object.extensions
}

function decode(view, bin, available) {
  assert(Number.isSafeInteger(view.byteLength) && view.byteLength > 0 &&
    view.byteLength <= available, 'Excessive unpacked size')
  const key = codecs.find(k => view.extensions?.[k])
  const src = key ? view.extensions[key] : view
  assert.equal(src.buffer, 0, 'Expected embedded buffer')
  const bytes = range(bin, src.byteOffset ?? 0, src.byteLength)
  if (!key) return bytes
  const { count, byteStride, mode, filter } = src
  assert(Number.isSafeInteger(count) && count > 0 && Number.isSafeInteger(byteStride) &&
    byteStride > 0 && byteStride <= 256 && count * byteStride === view.byteLength,
    'Invalid compressed layout')
  const out = Buffer.alloc(view.byteLength)
  MeshoptDecoder.decodeGltfBuffer(out, count, byteStride, bytes, mode, filter)
  removeExtension(view, key)
  return out
}

function transcode(bytes) {
  assert(bytes.length >= 80 && [20, 24].every(i => {
    const n = bytes.readUInt32LE(i)
    return n > 0 && n <= 4096
  }), 'Invalid KTX2 size or texture edge over 4096')
  const png = execFileSync('ktx', ['extract', '--transcode', 'rgba8', '-', '-'], {
    input: bytes, maxBuffer: 80 << 20, timeout: 60000, stdio: ['pipe', 'pipe', 'pipe'],
  })
  assert(png.length >= 8 && png.readUInt32BE(0) === 0x89504e47, 'KTX tool did not return PNG')
  return png
}

function prepare(doc, bin) {
  for (const texture of doc.textures ?? []) {
    const info = texture.extensions?.[basis]
    if (!info) continue
    assert(doc.images[info.source]?.mimeType === 'image/ktx2', 'Expected embedded KTX2')
    texture.source = info.source
    removeExtension(texture, basis)
  }
  const ktx = new Set()
  for (const image of doc.images ?? []) {
    if (image.mimeType !== 'image/ktx2') continue
    assert(doc.bufferViews[image.bufferView], 'Invalid KTX2 buffer view')
    ktx.add(image.bufferView)
    image.mimeType = 'image/png'
  }
  const parts = []
  let offset = 0
  for (const [i, view] of doc.bufferViews.entries()) {
    const raw = decode(view, bin, MAX_BYTES - offset)
    const bytes = ktx.has(i) ? transcode(raw) : raw
    const pad = (-bytes.length) & 3
    Object.assign(view, { buffer: 0, byteLength: bytes.length, byteOffset: offset })
    offset += bytes.length + pad
    assert(offset <= MAX_BYTES, 'Output exceeds 256 MiB')
    parts.push(bytes, Buffer.alloc(pad))
  }
  doc.buffers = [{ byteLength: offset }]
  for (const field of ['extensionsRequired', 'extensionsUsed']) {
    if (doc[field]) doc[field] = doc[field].filter(x => !supported.includes(x))
    if (!doc[field]?.length) delete doc[field]
  }

  const json = Buffer.from(JSON.stringify(doc))
  const padding = Buffer.alloc((-json.length) & 3, 32)
  const total = 28 + json.length + padding.length + offset
  assert(total <= MAX_BYTES, 'Output exceeds 256 MiB')
  const header = Buffer.alloc(20)
  header.write('glTF')
  header.writeUInt32LE(2, 4)
  header.writeUInt32LE(total, 8)
  header.writeUInt32LE(json.length + padding.length, 12)
  header.write('JSON', 16)
  const binary = Buffer.alloc(8)
  binary.writeUInt32LE(offset)
  binary.write('BIN\0', 4)
  return Buffer.concat([header, json, padding, binary, ...parts], total)
}

const [input, flag, output, ...extra] = process.argv.slice(2)
assert(input && !extra.length && (!flag || (flag === '--out' && output)),
  'Usage: node tools/prepare.mjs input.glb [--out new.glb]')
assert(statSync(input).size <= MAX_BYTES, 'Input exceeds 256 MiB')
const { doc, bin } = unpack(readFileSync(input))
if (output) {
  await MeshoptDecoder.ready
  const glb = prepare(doc, bin)
  writeFileSync(output, glb, { flag: 'wx' })
  console.log('Prepared', glb.length, 'bytes')
} else {
  console.log('Dry run. Required extensions:', doc.extensionsRequired ?? [], 'Use --out to create a GLB.')
}
