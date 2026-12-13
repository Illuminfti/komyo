/**
 * Agent-first browser 3D SDK for Komyo.
 * Zero-boilerplate scene construction, transactional patch protocol,
 * spatial and render introspection oracle, and deterministic capture.
 * Zero external dependencies. No Three.js runtime imports.
 */

const STRIDE = 12; // xyz, normal, uv, linear rgba
const DEG2RAD = Math.PI / 180;
const EPS = 1e-6;

export const LIGHT_PRESETS = Object.freeze({
  studio: 0,
  sunset: 1,
  moon: 2,
  ink: 3,
});

const LIGHT_NAMES = Object.freeze(['studio', 'sunset', 'moon', 'ink']);

export const IBL_PRESETS = Object.freeze({
  studio: 0,
  sky: 1,
  sunset: 2,
  night: 3,
});

const SKY_MODE_ALIASES = Object.freeze({
  backdrop: 'backdrop',
  studio: 'backdrop',
  atmospheric: 'atmospheric',
  sunset: 'sunset',
  night: 'night_stars',
  night_stars: 'night_stars',
  nightstars: 'night_stars',
  solid: 'solid',
});

const FOG_MODE_ALIASES = Object.freeze({
  none: 'none',
  linear: 'linear',
  exp2: 'exp2',
});

const TONEMAP_MODE_ALIASES = Object.freeze({
  aces: 'aces',
  agx: 'agx',
  ag_x: 'agx',
  neutral: 'neutral',
  pbr_neutral: 'neutral',
  reinhard: 'reinhard',
});

export const PROCEDURAL_TEXTURES = Object.freeze([
  'checker',
  'brick',
  'wood',
  'marble',
  'brushed_metal',
  'carbon_fiber',
  'hex_grid',
  'concrete',
]);

const PROCEDURAL_TEXTURE_ALIASES = Object.freeze({
  checker: 'checker',
  brick: 'brick',
  wood: 'wood',
  marble: 'marble',
  brushed_metal: 'brushed_metal',
  brushedmetal: 'brushed_metal',
  carbon_fiber: 'carbon_fiber',
  carbonfiber: 'carbon_fiber',
  hex_grid: 'hex_grid',
  hexgrid: 'hex_grid',
  concrete: 'concrete',
});

const CSG_OP_ALIASES = Object.freeze({
  union: 'csg_union',
  csg_union: 'csg_union',
  subtract: 'csg_subtract',
  csg_subtract: 'csg_subtract',
  diff: 'csg_subtract',
  difference: 'csg_subtract',
  intersect: 'csg_intersect',
  csg_intersect: 'csg_intersect',
  intersection: 'csg_intersect',
});

const EMPTY_F32 = new Float32Array(0);
const EMPTY_U32 = new Uint32Array(0);

const STYLIZED_MODE_ALIASES = Object.freeze({
  pbr: 0,
  standard: 0,
  toon: 1,
  cel: 1,
  hologram: 2,
  holo: 2,
  water: 3,
  dissolve: 4,
});

const STYLIZED_MODE_NAMES = Object.freeze(['pbr', 'toon', 'hologram', 'water', 'dissolve']);

const PHYSICAL_MAT_DEFAULTS = Object.freeze({
  clearcoat: 0,
  clearcoat_roughness: 0.1,
  sheen_color: Object.freeze([0, 0, 0]),
  sheen_roughness: 0.5,
  transmission: 0,
  ior: 1.5,
  iridescence: 0,
  occlusion_strength: 1,
  anisotropy: 0,
  anisotropy_rotation: 0,
  specular_intensity: 1,
  specular_color: Object.freeze([1, 1, 1]),
  thickness: 0,
  attenuation_color: Object.freeze([1, 1, 1]),
  attenuation_distance: 0,
  stylized_mode: 0,
  stylized_param: 0.5,
  time_phase: 0,
  custom_shader: null,
  custom_params: Object.freeze([0, 0, 0, 0, 0, 0, 0, 0]),
});

export const MATERIAL_PRESETS = Object.freeze({
  matte: Object.freeze({
    base_color: [0.8, 0.8, 0.8, 1],
    metallic: 0,
    roughness: 0.88,
    emissive: [0, 0, 0],
    normal_scale: 1,
    alpha_cutoff: 0,
    blend: false,
    double_sided: false,
    unlit: false,
  }),
  metal: Object.freeze({
    base_color: [0.76, 0.78, 0.82, 1],
    metallic: 0.92,
    roughness: 0.28,
    emissive: [0, 0, 0],
    normal_scale: 1,
    alpha_cutoff: 0,
    blend: false,
    double_sided: false,
    unlit: false,
  }),
  gold: Object.freeze({
    base_color: [0.95, 0.72, 0.24, 1],
    metallic: 0.96,
    roughness: 0.22,
    emissive: [0, 0, 0],
    normal_scale: 1,
    alpha_cutoff: 0,
    blend: false,
    double_sided: false,
    unlit: false,
  }),
  chrome: Object.freeze({
    base_color: [0.92, 0.94, 0.96, 1],
    metallic: 1,
    roughness: 0.08,
    emissive: [0, 0, 0],
    normal_scale: 1,
    alpha_cutoff: 0,
    blend: false,
    double_sided: false,
    unlit: false,
  }),
  clay: Object.freeze({
    base_color: [0.72, 0.52, 0.42, 1],
    metallic: 0,
    roughness: 0.76,
    emissive: [0, 0, 0],
    normal_scale: 1,
    alpha_cutoff: 0,
    blend: false,
    double_sided: false,
    unlit: false,
  }),
  unlit: Object.freeze({
    base_color: [1, 1, 1, 1],
    metallic: 0,
    roughness: 1,
    emissive: [0, 0, 0],
    normal_scale: 1,
    alpha_cutoff: 0,
    blend: false,
    double_sided: false,
    unlit: true,
  }),
  glass: Object.freeze({
    base_color: [0.72, 0.88, 0.96, 0.32],
    metallic: 0.05,
    roughness: 0.08,
    emissive: [0, 0, 0],
    normal_scale: 1,
    alpha_cutoff: 0,
    blend: true,
    double_sided: true,
    unlit: false,
  }),
  emissive: Object.freeze({
    base_color: [0.15, 0.15, 0.15, 1],
    metallic: 0,
    roughness: 0.5,
    emissive: [1.5, 1.1, 0.4],
    normal_scale: 1,
    alpha_cutoff: 0,
    blend: false,
    double_sided: false,
    unlit: false,
  }),
  brushed_titanium: Object.freeze({
    base_color: [0.68, 0.71, 0.75, 1],
    metallic: 0.9,
    roughness: 0.34,
    emissive: [0, 0, 0],
    normal_scale: 1,
    alpha_cutoff: 0,
    blend: false,
    double_sided: false,
    unlit: false,
  }),
  matte_clay: Object.freeze({
    base_color: [0.72, 0.52, 0.42, 1],
    metallic: 0,
    roughness: 0.82,
    emissive: [0, 0, 0],
    normal_scale: 1,
    alpha_cutoff: 0,
    blend: false,
    double_sided: false,
    unlit: false,
  }),
  anodized_dark: Object.freeze({
    base_color: [0.09, 0.1, 0.12, 1],
    metallic: 0.82,
    roughness: 0.38,
    emissive: [0, 0, 0],
    normal_scale: 1,
    alpha_cutoff: 0,
    blend: false,
    double_sided: false,
    unlit: false,
  }),
  obsidian: Object.freeze({
    base_color: [0.03, 0.03, 0.04, 1],
    metallic: 0.12,
    roughness: 0.12,
    emissive: [0, 0, 0],
    normal_scale: 1,
    alpha_cutoff: 0,
    blend: false,
    double_sided: false,
    unlit: false,
  }),
  ceramic: Object.freeze({
    base_color: [0.88, 0.87, 0.84, 1],
    metallic: 0,
    roughness: 0.24,
    emissive: [0, 0, 0],
    normal_scale: 1,
    alpha_cutoff: 0,
    blend: false,
    double_sided: false,
    unlit: false,
  }),
  neon_cyan: Object.freeze({
    base_color: [0.05, 0.22, 0.26, 1],
    metallic: 0,
    roughness: 0.35,
    emissive: [0.18, 1.85, 2.2],
    normal_scale: 1,
    alpha_cutoff: 0,
    blend: false,
    double_sided: false,
    unlit: false,
  }),
  neon_amber: Object.freeze({
    base_color: [0.24, 0.12, 0.03, 1],
    metallic: 0,
    roughness: 0.35,
    emissive: [2.2, 1.15, 0.12],
    normal_scale: 1,
    alpha_cutoff: 0,
    blend: false,
    double_sided: false,
    unlit: false,
  }),
  car_paint: Object.freeze({
    base_color: [0.72, 0.04, 0.06, 1],
    metallic: 0.65,
    roughness: 0.28,
    emissive: [0, 0, 0],
    normal_scale: 1,
    alpha_cutoff: 0,
    blend: false,
    double_sided: false,
    unlit: false,
    clearcoat: 1.0,
    clearcoat_roughness: 0.06,
    sheen_color: [0, 0, 0],
    sheen_roughness: 0.5,
    transmission: 0,
    ior: 1.5,
    iridescence: 0,
    occlusion_strength: 1,
  }),
  velvet: Object.freeze({
    base_color: [0.28, 0.04, 0.14, 1],
    metallic: 0,
    roughness: 0.88,
    emissive: [0, 0, 0],
    normal_scale: 1,
    alpha_cutoff: 0,
    blend: false,
    double_sided: false,
    unlit: false,
    clearcoat: 0,
    clearcoat_roughness: 0.1,
    sheen_color: [0.73, 0.49, 0.59],
    sheen_roughness: 0.35,
    transmission: 0,
    ior: 1.5,
    iridescence: 0,
    occlusion_strength: 1,
  }),
  crystal: Object.freeze({
    base_color: [0.9, 0.96, 1, 1],
    metallic: 0,
    roughness: 0.05,
    emissive: [0, 0, 0],
    normal_scale: 1,
    alpha_cutoff: 0,
    blend: false,
    double_sided: true,
    unlit: false,
    clearcoat: 0.6,
    clearcoat_roughness: 0.05,
    sheen_color: [0, 0, 0],
    sheen_roughness: 0.5,
    transmission: 0.92,
    ior: 1.54,
    iridescence: 0,
    occlusion_strength: 1,
  }),
  holographic: Object.freeze({
    base_color: [0.82, 0.86, 0.94, 1],
    metallic: 0.85,
    roughness: 0.16,
    emissive: [0, 0, 0],
    normal_scale: 1,
    alpha_cutoff: 0,
    blend: false,
    double_sided: false,
    unlit: false,
    clearcoat: 0.75,
    clearcoat_roughness: 0.08,
    sheen_color: [0, 0, 0],
    sheen_roughness: 0.5,
    transmission: 0,
    ior: 1.5,
    iridescence: 1.0,
    occlusion_strength: 1,
  }),
});

const CAMERA_PRESETS = Object.freeze({
  auto: Object.freeze({ yawDeg: 25, pitchDeg: 18, fill: 0.72 }),
  hero: Object.freeze({ yawDeg: 28, pitchDeg: 16, fill: 0.74 }),
  iso: Object.freeze({ yawDeg: 45, pitchDeg: 35.264, fill: 0.72 }),
  front: Object.freeze({ yawDeg: 0, pitchDeg: 4, fill: 0.72 }),
  side: Object.freeze({ yawDeg: 90, pitchDeg: 4, fill: 0.72 }),
  top: Object.freeze({ yawDeg: 0, pitchDeg: 88, fill: 0.72 }),
});

const SHAPE_TYPES = new Set([
  'box', 'plane', 'sphere', 'cylinder', 'capsule', 'torus',
  'cone', 'grid', 'ring', 'octahedron', 'icosahedron',
  'roundedbox', 'rounded_box', 'torusknot', 'torus_knot',
  'tube', 'lathe', 'extrude', 'terrain',
]);

const OPEN_SHAPES = new Set(['plane', 'grid', 'ring', 'terrain', 'decal']);

// ---------------------------------------------------------------------------
// Error helper
// ---------------------------------------------------------------------------

export class StageError extends Error {
  constructor(code, message, { index = -1, path = '$', hint = '' } = {}) {
    super(message);
    this.name = 'StageError';
    this.code = code;
    this.index = index;
    this.path = path;
    this.hint = hint;
  }

  toJSON() {
    return {
      code: this.code,
      index: this.index,
      path: this.path,
      message: this.message,
      hint: this.hint,
    };
  }
}

function fail(code, message, path = '$', hint = '', index = -1) {
  throw new StageError(code, message, { index, path, hint });
}

// ---------------------------------------------------------------------------
// Color & material normalization (sRGB -> linear)
// ---------------------------------------------------------------------------

export function srgbToLinear(c) {
  const x = Math.max(0, Math.min(1, c));
  return x <= 0.04045 ? x / 12.92 : Math.pow((x + 0.055) / 1.055, 2.4);
}

export function parseColor(input, path = 'color') {
  if (typeof input === 'string') {
    const raw = input.trim();
    const m = /^#([0-9a-fA-F]{3}|[0-9a-fA-F]{4}|[0-9a-fA-F]{6}|[0-9a-fA-F]{8})$/.exec(raw);
    if (!m) {
      fail(
        'INVALID_COLOR',
        `Invalid hex color "${input}".`,
        path,
        'Use "#rgb", "#rgba", "#rrggbb", "#rrggbbaa", 0xrrggbb, or [r, g, b, a?].',
      );
    }
    const hex = m[1];
    let r, g, b, a = 1;
    if (hex.length === 3 || hex.length === 4) {
      r = parseInt(hex[0] + hex[0], 16) / 255;
      g = parseInt(hex[1] + hex[1], 16) / 255;
      b = parseInt(hex[2] + hex[2], 16) / 255;
      if (hex.length === 4) a = parseInt(hex[3] + hex[3], 16) / 255;
    } else {
      r = parseInt(hex.slice(0, 2), 16) / 255;
      g = parseInt(hex.slice(2, 4), 16) / 255;
      b = parseInt(hex.slice(4, 6), 16) / 255;
      if (hex.length === 8) a = parseInt(hex.slice(6, 8), 16) / 255;
    }
    return [srgbToLinear(r), srgbToLinear(g), srgbToLinear(b), a];
  }
  if (typeof input === 'number' && Number.isInteger(input) && input >= 0 && input <= 0xffffff) {
    const r = ((input >> 16) & 0xff) / 255;
    const g = ((input >> 8) & 0xff) / 255;
    const b = (input & 0xff) / 255;
    return [srgbToLinear(r), srgbToLinear(g), srgbToLinear(b), 1];
  }
  if (Array.isArray(input) && (input.length === 3 || input.length === 4)) {
    if (!input.every(n => typeof n === 'number' && Number.isFinite(n) && n >= 0)) {
      fail('INVALID_COLOR', 'Color channels must be non-negative finite numbers.', path,
        'Pass [r, g, b] or [r, g, b, a] in 0..1 (or 0..255 sRGB).');
    }
    const scale = (input[0] > 1 || input[1] > 1 || input[2] > 1) ? 1 / 255 : 1;
    const r = srgbToLinear(input[0] * scale);
    const g = srgbToLinear(input[1] * scale);
    const b = srgbToLinear(input[2] * scale);
    let a = input.length === 4 ? input[3] : 1;
    if (a > 1 && scale !== 1) a *= scale;
    return [r, g, b, Math.max(0, Math.min(1, a))];
  }
  fail(
    'INVALID_COLOR',
    `Unsupported color value: ${JSON.stringify(input)}.`,
    path,
    'Use "#rrggbb", 0xrrggbb, or [r, g, b, a?].',
  );
}

function cloneMaterial(m) {
  return {
    name: m.name || '',
    base_color: [...m.base_color],
    metallic: m.metallic,
    roughness: m.roughness,
    emissive: [...m.emissive],
    normal_scale: m.normal_scale ?? 1,
    alpha_cutoff: m.alpha_cutoff ?? 0,
    blend: Boolean(m.blend),
    double_sided: Boolean(m.double_sided),
    unlit: Boolean(m.unlit),
    clearcoat: m.clearcoat ?? PHYSICAL_MAT_DEFAULTS.clearcoat,
    clearcoat_roughness: m.clearcoat_roughness ?? PHYSICAL_MAT_DEFAULTS.clearcoat_roughness,
    sheen_color: m.sheen_color ? [...m.sheen_color] : [...PHYSICAL_MAT_DEFAULTS.sheen_color],
    sheen_roughness: m.sheen_roughness ?? PHYSICAL_MAT_DEFAULTS.sheen_roughness,
    transmission: m.transmission ?? PHYSICAL_MAT_DEFAULTS.transmission,
    ior: m.ior ?? PHYSICAL_MAT_DEFAULTS.ior,
    iridescence: m.iridescence ?? PHYSICAL_MAT_DEFAULTS.iridescence,
    occlusion_strength: m.occlusion_strength ?? PHYSICAL_MAT_DEFAULTS.occlusion_strength,
    anisotropy: m.anisotropy ?? PHYSICAL_MAT_DEFAULTS.anisotropy,
    anisotropy_rotation: m.anisotropy_rotation ?? PHYSICAL_MAT_DEFAULTS.anisotropy_rotation,
    specular_intensity: m.specular_intensity ?? PHYSICAL_MAT_DEFAULTS.specular_intensity,
    specular_color: m.specular_color ? [...m.specular_color] : [...PHYSICAL_MAT_DEFAULTS.specular_color],
    thickness: m.thickness ?? PHYSICAL_MAT_DEFAULTS.thickness,
    attenuation_color: m.attenuation_color ? [...m.attenuation_color] : [...PHYSICAL_MAT_DEFAULTS.attenuation_color],
    attenuation_distance: m.attenuation_distance ?? PHYSICAL_MAT_DEFAULTS.attenuation_distance,
    stylized_mode: m.stylized_mode ?? PHYSICAL_MAT_DEFAULTS.stylized_mode,
    stylized_param: m.stylized_param ?? PHYSICAL_MAT_DEFAULTS.stylized_param,
    time_phase: m.time_phase ?? PHYSICAL_MAT_DEFAULTS.time_phase,
    custom_shader: m.custom_shader ?? null,
    custom_params: Array.isArray(m.custom_params) ? [...m.custom_params] : [...PHYSICAL_MAT_DEFAULTS.custom_params],
    base_map: m.base_map ? { ...m.base_map, offset: [...(m.base_map.offset || [0, 0])], scale: [...(m.base_map.scale || [1, 1])] } : null,
    texture: m.texture || null,
    texture_scale: m.texture_scale ?? 1,
    texture_size: m.texture_size ?? 256,
    texture_seed: m.texture_seed ?? 1,
  };
}

function resolveStylizedMode(raw, path = 'material.stylizedMode') {
  if (typeof raw === 'number' && Number.isInteger(raw) && raw >= 0 && raw <= 4) return raw;
  if (typeof raw === 'string') {
    const key = raw.trim().toLowerCase();
    if (STYLIZED_MODE_ALIASES[key] !== undefined) return STYLIZED_MODE_ALIASES[key];
  }
  fail(
    'INVALID_MATERIAL',
    `Unknown stylized mode "${raw}".`,
    path,
    'Use "pbr", "toon", "hologram", "water", "dissolve", or 0..4.',
  );
}

function resolveProceduralTextureName(raw, path = 'material.texture') {
  if (raw === null) return null;
  const norm = String(raw).trim().toLowerCase().replace(/[\s-]+/g, '_');
  const mapped = PROCEDURAL_TEXTURE_ALIASES[norm] ?? PROCEDURAL_TEXTURE_ALIASES[norm.replace(/_/g, '')];
  if (!mapped) {
    fail(
      'INVALID_MATERIAL',
      `Unknown procedural texture "${raw}".`,
      path,
      `Use one of: ${PROCEDURAL_TEXTURES.join(', ')}.`,
    );
  }
  return mapped;
}

function hasPhysicalMaterial(m) {
  if (!m) return false;
  return (m.clearcoat ?? 0) > 0 ||
    (m.sheen_color && (m.sheen_color[0] > 0 || m.sheen_color[1] > 0 || m.sheen_color[2] > 0)) ||
    (m.transmission ?? 0) > 0 ||
    (m.iridescence ?? 0) > 0 ||
    Math.abs((m.ior ?? 1.5) - 1.5) > 1e-5 ||
    Math.abs((m.occlusion_strength ?? 1) - 1) > 1e-5 ||
    (m.anisotropy ?? 0) > 0 ||
    Math.abs((m.specular_intensity ?? 1) - 1) > 1e-4 ||
    (m.specular_color && (
      Math.abs(m.specular_color[0] - 1) > 1e-4 ||
      Math.abs(m.specular_color[1] - 1) > 1e-4 ||
      Math.abs(m.specular_color[2] - 1) > 1e-4
    )) ||
    (m.thickness ?? 0) > 0 ||
    (m.attenuation_distance ?? 0) > 0 ||
    (m.attenuation_color && (
      Math.abs(m.attenuation_color[0] - 1) > 1e-4 ||
      Math.abs(m.attenuation_color[1] - 1) > 1e-4 ||
      Math.abs(m.attenuation_color[2] - 1) > 1e-4
    )) ||
    (m.stylized_mode ?? 0) !== 0 ||
    (m.custom_shader !== null && m.custom_shader !== undefined);
}

function serializeMaterialForWasm(m, supportsPhysical = true, procTexRefs = null) {
  const base = {
    name: m.name || '',
    base_color: [...m.base_color],
    metallic: m.metallic,
    roughness: m.roughness,
    emissive: [...m.emissive],
    normal_scale: m.normal_scale ?? 1,
    alpha_cutoff: m.alpha_cutoff ?? 0,
    blend: Boolean(m.blend),
    double_sided: Boolean(m.double_sided),
    unlit: Boolean(m.unlit),
  };
  if (supportsPhysical) {
    base.clearcoat = m.clearcoat ?? 0;
    base.clearcoat_roughness = Math.max(0.04, Math.min(1, m.clearcoat_roughness ?? 0.1));
    base.sheen_color = m.sheen_color ? [...m.sheen_color] : [0, 0, 0];
    base.sheen_roughness = Math.max(0.04, Math.min(1, m.sheen_roughness ?? 0.5));
    base.transmission = m.transmission ?? 0;
    base.ior = Math.max(1, Math.min(2.5, m.ior ?? 1.5));
    base.iridescence = m.iridescence ?? 0;
    base.occlusion_strength = Math.max(0, Math.min(1, m.occlusion_strength ?? 1));
    base.anisotropy = Math.max(0, Math.min(1, m.anisotropy ?? 0));
    base.anisotropy_rotation = Number.isFinite(m.anisotropy_rotation) ? m.anisotropy_rotation : 0;
    base.specular_intensity = Math.max(0, Math.min(2, m.specular_intensity ?? 1));
    base.specular_color = m.specular_color ? [...m.specular_color] : [1, 1, 1];
    base.thickness = Math.max(0, Number.isFinite(m.thickness) ? m.thickness : 0);
    base.attenuation_color = m.attenuation_color ? [...m.attenuation_color] : [1, 1, 1];
    base.attenuation_distance = Math.max(0, Number.isFinite(m.attenuation_distance) ? m.attenuation_distance : 0);
    base.stylized_mode = Math.max(0, Math.min(4, Math.floor(m.stylized_mode ?? 0)));
    base.stylized_param = Number.isFinite(m.stylized_param) ? m.stylized_param : 0.5;
    base.time_phase = Number.isFinite(m.time_phase) ? m.time_phase : 0;
    if (m.custom_shader !== null && m.custom_shader !== undefined) {
      base.custom_shader = m.custom_shader;
    }
    if (Array.isArray(m.custom_params) && m.custom_params.length === 8) {
      base.custom_params = [...m.custom_params];
    }
  }
  if (procTexRefs) {
    const s = procTexRefs.scale ?? 1;
    const makeRef = texture => ({ texture, offset: [0, 0], scale: [s, s], rotation: 0 });
    base.base_map = makeRef(procTexRefs.albedoIdx);
    base.normal_map = makeRef(procTexRefs.normalIdx);
    base.mr_map = makeRef(procTexRefs.mrIdx);
  } else if (m.base_map && Number.isInteger(m.base_map.texture) && m.base_map.texture >= 0) {
    base.base_map = {
      texture: m.base_map.texture,
      offset: Array.isArray(m.base_map.offset) ? [m.base_map.offset[0], m.base_map.offset[1]] : [0, 0],
      scale: Array.isArray(m.base_map.scale) ? [m.base_map.scale[0], m.base_map.scale[1]] : [1, 1],
      rotation: Number.isFinite(m.base_map.rotation) ? m.base_map.rotation : 0,
    };
  }
  return base;
}

function resolveMaterialPresetName(raw) {
  const key = String(raw).trim().toLowerCase().replace(/-/g, '_');
  return MATERIAL_PRESETS[key] ? key : null;
}

function parseRgbLinear(input, fallback, path = 'color') {
  if (input === undefined || input === null) return [...fallback];
  if (typeof input === 'string' || typeof input === 'number') {
    const c = parseColor(input, path);
    return [c[0], c[1], c[2]];
  }
  if (Array.isArray(input) && (input.length === 3 || input.length === 4)) {
    if (!input.every(n => typeof n === 'number' && Number.isFinite(n) && n >= 0)) {
      fail('INVALID_COLOR', `RGB color channels must be finite non-negative numbers at ${path}.`, path,
        'Use "#rrggbb", 0xrrggbb, or [r, g, b].');
    }
    return [input[0], input[1], input[2]];
  }
  fail('INVALID_COLOR', `Unsupported RGB color at ${path}.`, path, 'Use "#rrggbb", 0xrrggbb, or [r, g, b].');
}

function normalizeMaterial(spec, base = null, path = 'material') {
  if (spec === undefined || spec === null) {
    return base ? cloneMaterial(base) : cloneMaterial(MATERIAL_PRESETS.matte);
  }
  if (typeof spec === 'string') {
    const trimmed = spec.trim();
    if (trimmed.startsWith('#')) {
      const m = base ? cloneMaterial(base) : cloneMaterial(MATERIAL_PRESETS.matte);
      m.base_color = parseColor(trimmed, path);
      return m;
    }
    const key = resolveMaterialPresetName(trimmed);
    const preset = key ? MATERIAL_PRESETS[key] : null;
    if (!preset) {
      fail(
        'INVALID_MATERIAL',
        `Unknown material preset "${spec}".`,
        path,
        `Use one of: ${Object.keys(MATERIAL_PRESETS).join(', ')}, a hex color, or a material object.`,
      );
    }
    return cloneMaterial(preset);
  }
  if (typeof spec === 'number') {
    const m = base ? cloneMaterial(base) : cloneMaterial(MATERIAL_PRESETS.matte);
    m.base_color = parseColor(spec, path);
    return m;
  }
  if (typeof spec !== 'object' || Array.isArray(spec)) {
    fail('INVALID_MATERIAL', 'Material must be a preset name, color, or object.', path,
      'Pass e.g. "gold", "#ff6633", or { preset: "metal", color: "#88aaff", roughness: 0.3 }.');
  }

  let out;
  const presetName = spec.preset !== undefined ? resolveMaterialPresetName(spec.preset) : null;
  if (spec.preset !== undefined) {
    const preset = presetName ? MATERIAL_PRESETS[presetName] : null;
    if (!preset) {
      fail(
        'INVALID_MATERIAL',
        `Unknown material preset "${spec.preset}".`,
        `${path}.preset`,
        `Use one of: ${Object.keys(MATERIAL_PRESETS).join(', ')}.`,
      );
    }
    out = cloneMaterial(preset);
  } else {
    out = base ? cloneMaterial(base) : cloneMaterial(MATERIAL_PRESETS.matte);
  }

  if (spec.name !== undefined) out.name = String(spec.name);
  if (spec.color !== undefined) {
    const c = parseColor(spec.color, `${path}.color`);
    out.base_color = c;
    if (presetName === 'emissive' && spec.emissive === undefined) {
      const k = spec.emissiveIntensity ?? 1.5;
      out.emissive = [c[0] * k, c[1] * k, c[2] * k];
    }
    if (presetName === 'velvet' && spec.sheen === undefined && spec.sheenColor === undefined && spec.sheen_color === undefined) {
      out.sheen_color = [Math.min(1, c[0] + 0.45), Math.min(1, c[1] + 0.45), Math.min(1, c[2] + 0.45)];
    }
  }
  if (spec.base_color !== undefined) {
    if (!Array.isArray(spec.base_color) || spec.base_color.length !== 4 ||
        !spec.base_color.every(n => typeof n === 'number' && Number.isFinite(n))) {
      fail('INVALID_MATERIAL', 'base_color must be 4 finite linear floats.', `${path}.base_color`,
        'Use [r, g, b, a] linear floats or use "color" for sRGB input.');
    }
    out.base_color = [...spec.base_color];
  }
  if (spec.opacity !== undefined) {
    if (typeof spec.opacity !== 'number' || !Number.isFinite(spec.opacity) || spec.opacity < 0 || spec.opacity > 1) {
      fail('INVALID_MATERIAL', 'opacity must be a number in [0, 1].', `${path}.opacity`, 'Set opacity between 0 and 1.');
    }
    out.base_color[3] = spec.opacity;
    if (spec.opacity < 1 && spec.blend === undefined) out.blend = true;
  }
  if (spec.metallic !== undefined) {
    if (typeof spec.metallic !== 'number' || !Number.isFinite(spec.metallic) || spec.metallic < 0 || spec.metallic > 1) {
      fail('INVALID_MATERIAL', 'metallic must be in [0, 1].', `${path}.metallic`, 'Set metallic between 0 and 1.');
    }
    out.metallic = spec.metallic;
  }
  if (spec.roughness !== undefined) {
    if (typeof spec.roughness !== 'number' || !Number.isFinite(spec.roughness) || spec.roughness < 0 || spec.roughness > 1) {
      fail('INVALID_MATERIAL', 'roughness must be in [0, 1].', `${path}.roughness`, 'Set roughness between 0 and 1.');
    }
    out.roughness = spec.roughness;
  }
  if (spec.emissive !== undefined) {
    const mult = spec.emissiveIntensity ?? 1;
    if (typeof mult !== 'number' || !Number.isFinite(mult) || mult < 0) {
      fail('INVALID_MATERIAL', 'emissiveIntensity must be >= 0.', `${path}.emissiveIntensity`, 'Use a finite number >= 0.');
    }
    if (typeof spec.emissive === 'string' || typeof spec.emissive === 'number') {
      const c = parseColor(spec.emissive, `${path}.emissive`);
      out.emissive = [c[0] * mult, c[1] * mult, c[2] * mult];
    } else if (Array.isArray(spec.emissive) && spec.emissive.length === 3 &&
               spec.emissive.every(n => typeof n === 'number' && Number.isFinite(n) && n >= 0)) {
      out.emissive = [spec.emissive[0] * mult, spec.emissive[1] * mult, spec.emissive[2] * mult];
    } else {
      fail('INVALID_MATERIAL', 'Invalid emissive value.', `${path}.emissive`,
        'Use a hex color, 0xrrggbb, or [r, g, b] non-negative floats.');
    }
  } else if (spec.emissiveIntensity !== undefined && presetName !== 'emissive') {
    const mult = spec.emissiveIntensity;
    if (typeof mult !== 'number' || !Number.isFinite(mult) || mult < 0) {
      fail('INVALID_MATERIAL', 'emissiveIntensity must be >= 0.', `${path}.emissiveIntensity`, 'Use a finite number >= 0.');
    }
    out.emissive = [out.emissive[0] * mult, out.emissive[1] * mult, out.emissive[2] * mult];
  }
  const alphaCutoff = spec.alphaCutoff ?? spec.alpha_cutoff;
  if (alphaCutoff !== undefined) {
    if (typeof alphaCutoff !== 'number' || !Number.isFinite(alphaCutoff) || alphaCutoff < 0 || alphaCutoff > 1) {
      fail('INVALID_MATERIAL', 'alphaCutoff must be in [0, 1].', `${path}.alphaCutoff`, 'Set alphaCutoff between 0 and 1.');
    }
    out.alpha_cutoff = alphaCutoff;
  }
  if (spec.blend !== undefined) out.blend = Boolean(spec.blend);
  const doubleSided = spec.doubleSided ?? spec.double_sided;
  if (doubleSided !== undefined) out.double_sided = Boolean(doubleSided);
  if (spec.unlit !== undefined) out.unlit = Boolean(spec.unlit);
  const normalScale = spec.normalScale ?? spec.normal_scale;
  if (normalScale !== undefined) {
    if (typeof normalScale !== 'number' || !Number.isFinite(normalScale)) {
      fail('INVALID_MATERIAL', 'normalScale must be finite.', `${path}.normalScale`, 'Pass a finite number.');
    }
    out.normal_scale = normalScale;
  }
  if (spec.clearcoat !== undefined) {
    if (typeof spec.clearcoat !== 'number' || !Number.isFinite(spec.clearcoat) || spec.clearcoat < 0 || spec.clearcoat > 1) {
      fail('INVALID_MATERIAL', 'clearcoat must be in [0, 1].', `${path}.clearcoat`, 'Set clearcoat between 0 and 1.');
    }
    out.clearcoat = spec.clearcoat;
  }
  const ccRough = spec.clearcoatRoughness ?? spec.clearcoat_roughness;
  if (ccRough !== undefined) {
    if (typeof ccRough !== 'number' || !Number.isFinite(ccRough) || ccRough < 0 || ccRough > 1) {
      fail('INVALID_MATERIAL', 'clearcoatRoughness must be in [0, 1].', `${path}.clearcoatRoughness`, 'Set clearcoatRoughness between 0.04 and 1.');
    }
    out.clearcoat_roughness = Math.max(0.04, ccRough);
  }
  const rawSheen = spec.sheenColor ?? spec.sheen_color ?? spec.sheen;
  if (rawSheen !== undefined) {
    if (typeof rawSheen === 'number') {
      if (!Number.isFinite(rawSheen) || rawSheen < 0) {
        fail('INVALID_MATERIAL', 'sheen must be >= 0.', `${path}.sheen`, 'Use a number >= 0, hex color, or [r, g, b].');
      }
      out.sheen_color = [rawSheen, rawSheen, rawSheen];
    } else {
      out.sheen_color = parseRgbLinear(rawSheen, [0, 0, 0], `${path}.sheen`);
    }
  }
  const shRough = spec.sheenRoughness ?? spec.sheen_roughness;
  if (shRough !== undefined) {
    if (typeof shRough !== 'number' || !Number.isFinite(shRough) || shRough < 0 || shRough > 1) {
      fail('INVALID_MATERIAL', 'sheenRoughness must be in [0, 1].', `${path}.sheenRoughness`, 'Set sheenRoughness between 0.04 and 1.');
    }
    out.sheen_roughness = Math.max(0.04, shRough);
  }
  if (spec.transmission !== undefined) {
    if (typeof spec.transmission !== 'number' || !Number.isFinite(spec.transmission) || spec.transmission < 0 || spec.transmission > 1) {
      fail('INVALID_MATERIAL', 'transmission must be in [0, 1].', `${path}.transmission`, 'Set transmission between 0 and 1.');
    }
    out.transmission = spec.transmission;
  }
  if (spec.ior !== undefined) {
    if (typeof spec.ior !== 'number' || !Number.isFinite(spec.ior) || spec.ior < 1 || spec.ior > 2.5) {
      fail('INVALID_MATERIAL', 'ior must be in [1.0, 2.5].', `${path}.ior`, 'Set ior between 1.0 and 2.5 (1.5 for glass).');
    }
    out.ior = spec.ior;
  }
  if (spec.iridescence !== undefined) {
    if (typeof spec.iridescence !== 'number' || !Number.isFinite(spec.iridescence) || spec.iridescence < 0 || spec.iridescence > 1) {
      fail('INVALID_MATERIAL', 'iridescence must be in [0, 1].', `${path}.iridescence`, 'Set iridescence between 0 and 1.');
    }
    out.iridescence = spec.iridescence;
  }
  const occStr = spec.occlusionStrength ?? spec.occlusion_strength;
  if (occStr !== undefined) {
    if (typeof occStr !== 'number' || !Number.isFinite(occStr) || occStr < 0 || occStr > 1) {
      fail('INVALID_MATERIAL', 'occlusionStrength must be in [0, 1].', `${path}.occlusionStrength`, 'Set occlusionStrength between 0 and 1.');
    }
    out.occlusion_strength = occStr;
  }
  const aniso = spec.anisotropy ?? spec.aniso;
  if (aniso !== undefined) {
    if (typeof aniso !== 'number' || !Number.isFinite(aniso) || aniso < 0 || aniso > 1) {
      fail('INVALID_MATERIAL', 'anisotropy must be in [0, 1].', `${path}.anisotropy`, 'Set anisotropy between 0 and 1.');
    }
    out.anisotropy = aniso;
  }
  const anisoRot = spec.anisotropyRotation ?? spec.anisotropy_rotation ?? spec.anisoRot ?? spec.aniso_rot;
  if (anisoRot !== undefined) {
    if (typeof anisoRot !== 'number' || !Number.isFinite(anisoRot)) {
      fail('INVALID_MATERIAL', 'anisotropyRotation must be finite radians.', `${path}.anisotropyRotation`);
    }
    out.anisotropy_rotation = anisoRot;
  }
  const specInt = spec.specularIntensity ?? spec.specular_intensity ?? spec.specular;
  if (specInt !== undefined) {
    if (typeof specInt !== 'number' || !Number.isFinite(specInt) || specInt < 0 || specInt > 2) {
      fail('INVALID_MATERIAL', 'specularIntensity must be in [0, 2].', `${path}.specularIntensity`);
    }
    out.specular_intensity = specInt;
  }
  const specCol = spec.specularColor ?? spec.specular_color;
  if (specCol !== undefined) {
    out.specular_color = parseRgbLinear(specCol, [1, 1, 1], `${path}.specularColor`);
  }
  if (spec.thickness !== undefined) {
    if (typeof spec.thickness !== 'number' || !Number.isFinite(spec.thickness) || spec.thickness < 0) {
      fail('INVALID_MATERIAL', 'thickness must be finite and >= 0.', `${path}.thickness`);
    }
    out.thickness = spec.thickness;
  }
  const attCol = spec.attenuationColor ?? spec.attenuation_color ?? spec.attenuation;
  if (attCol !== undefined) {
    const rgb = parseRgbLinear(attCol, [1, 1, 1], `${path}.attenuationColor`);
    out.attenuation_color = [
      Math.max(0, Math.min(1, rgb[0])),
      Math.max(0, Math.min(1, rgb[1])),
      Math.max(0, Math.min(1, rgb[2])),
    ];
  }
  const attDist = spec.attenuationDistance ?? spec.attenuation_distance ?? spec.attenuationDist ?? spec.attenuation_dist;
  if (attDist !== undefined) {
    if (attDist === Infinity) {
      out.attenuation_distance = 0;
    } else if (typeof attDist !== 'number' || !Number.isFinite(attDist) || attDist < 0) {
      fail('INVALID_MATERIAL', 'attenuationDistance must be finite and >= 0.', `${path}.attenuationDistance`);
    } else {
      out.attenuation_distance = attDist;
    }
  }
  const styleRaw = spec.stylizedMode ?? spec.stylized_mode ?? spec.style ?? spec.stylized;
  if (styleRaw !== undefined) {
    out.stylized_mode = resolveStylizedMode(styleRaw, `${path}.stylizedMode`);
  }
  const styleParam = spec.stylizedParam ?? spec.stylized_param ?? spec.styleParam ?? spec.style_param;
  if (styleParam !== undefined) {
    if (typeof styleParam !== 'number' || !Number.isFinite(styleParam)) {
      fail('INVALID_MATERIAL', 'stylizedParam must be finite.', `${path}.stylizedParam`);
    }
    out.stylized_param = styleParam;
  }
  const timePhase = spec.timePhase ?? spec.time_phase ?? spec.time;
  if (timePhase !== undefined) {
    if (typeof timePhase !== 'number' || !Number.isFinite(timePhase)) {
      fail('INVALID_MATERIAL', 'timePhase must be finite.', `${path}.timePhase`);
    }
    out.time_phase = timePhase;
  }
  const rawTex = spec.texture !== undefined ? spec.texture : spec.tex;
  if (rawTex !== undefined) {
    out.texture = resolveProceduralTextureName(rawTex, `${path}.texture`);
    if (out.texture && !base && spec.preset === undefined) {
      if (spec.color === undefined && spec.base_color === undefined) out.base_color = [1, 1, 1, 1];
      if (spec.metallic === undefined) out.metallic = 1;
      if (spec.roughness === undefined) out.roughness = 1;
    }
  }
  const texScale = spec.textureScale ?? spec.texture_scale ?? spec.texScale ?? spec.tex_scale ?? spec.uvScale ?? spec.uv_scale;
  if (texScale !== undefined) {
    if (typeof texScale !== 'number' || !Number.isFinite(texScale) || texScale <= 0) {
      fail('INVALID_MATERIAL', 'textureScale must be finite and > 0.', `${path}.textureScale`, 'Use e.g. 1.0 or 2.0.');
    }
    out.texture_scale = texScale;
  }
  const texSize = spec.textureSize ?? spec.texture_size ?? spec.texSize ?? spec.tex_size;
  if (texSize !== undefined) {
    if (!Number.isInteger(texSize) || texSize < 32 || texSize > 512) {
      fail('INVALID_MATERIAL', 'textureSize must be an integer in [32, 512].', `${path}.textureSize`, 'Use e.g. 128 or 256.');
    }
    out.texture_size = texSize;
  }
  const texSeed = spec.textureSeed ?? spec.texture_seed ?? spec.texSeed ?? spec.tex_seed;
  if (texSeed !== undefined) {
    if (!Number.isInteger(texSeed) || texSeed < 0) {
      fail('INVALID_MATERIAL', 'textureSeed must be a non-negative integer.', `${path}.textureSeed`, 'Use e.g. 1.');
    }
    out.texture_seed = texSeed;
  }
  const customShader = spec.customShader !== undefined ? spec.customShader
    : (spec.custom_shader !== undefined ? spec.custom_shader : spec.shader);
  if (customShader !== undefined) {
    if (customShader === null || customShader === 'none' || customShader === '') {
      out.custom_shader = null;
    } else if (Number.isInteger(customShader) && customShader >= 0 && customShader < 16) {
      out.custom_shader = customShader;
    } else {
      fail('INVALID_MATERIAL', 'customShader must be null or an integer slot in 0..15.', `${path}.customShader`);
    }
  }
  const customParams = spec.customParams ?? spec.custom_params ?? spec.params;
  if (customParams !== undefined) {
    if (!Array.isArray(customParams) || customParams.length > 8 || !customParams.every(isFiniteNum)) {
      fail('INVALID_MATERIAL', 'customParams must be an array of up to 8 finite numbers.', `${path}.customParams`);
    }
    const padded = [0, 0, 0, 0, 0, 0, 0, 0];
    for (let i = 0; i < customParams.length; i++) padded[i] = customParams[i];
    out.custom_params = padded;
  }
  const baseMap = spec.baseMap !== undefined ? spec.baseMap : spec.base_map;
  if (baseMap !== undefined) {
    if (baseMap === null) {
      out.base_map = null;
    } else if (Number.isInteger(baseMap) && baseMap >= 0) {
      out.base_map = { texture: baseMap, offset: [0, 0], scale: [1, 1], rotation: 0 };
    } else if (baseMap && typeof baseMap === 'object' && Number.isInteger(baseMap.texture) && baseMap.texture >= 0) {
      out.base_map = {
        texture: baseMap.texture,
        offset: Array.isArray(baseMap.offset) && baseMap.offset.length === 2 ? [baseMap.offset[0], baseMap.offset[1]] : [0, 0],
        scale: Array.isArray(baseMap.scale) && baseMap.scale.length === 2 ? [baseMap.scale[0], baseMap.scale[1]] : [1, 1],
        rotation: isFiniteNum(baseMap.rotation) ? baseMap.rotation : 0,
      };
    } else {
      fail('INVALID_MATERIAL', 'baseMap must be null, a texture ID, or { texture, offset?, scale?, rotation? }.', `${path}.baseMap`);
    }
  }
  return out;
}

// ---------------------------------------------------------------------------
// Environment, Multi-Light, Fog, Sky, Bloom, Tonemap & Particle Normalization
// ---------------------------------------------------------------------------

function defaultEnvironment() {
  return {
    lights: [],
    ambient_sky: [0, 0, 0],
    ambient_ground: [0, 0, 0],
    ambient_intensity: 0,
    ibl_intensity: 0,
    ibl_preset: 0,
    fog_mode: 'none',
    fog_color: [0.7, 0.75, 0.82],
    fog_near: 10,
    fog_far: 100,
    fog_density: 0.02,
    fog_height_falloff: 0,
    sky_mode: 'backdrop',
    sky_color: [0.08, 0.1, 0.14],
    sun_direction: [0.452267, 0.7537784, 0.4824182],
    bloom_intensity: 0,
    bloom_threshold: 1,
    bloom_radius: 1,
    tonemap: 'aces',
    exposure: 1,
    vignette: 0,
    chromatic_aberration: 0,
    ssao_intensity: 0,
    ssao_radius: 0.5,
    dof_focus: 8,
    dof_aperture: 0,
    dof_max_blur: 4,
    shadow_softness: 0,
    saturation: 1,
    contrast: 1,
    temperature: 0,
    fxaa: false,
    clip_planes: [],
    hdr_env_texture: null,
    hdr_env_intensity: 1,
    hdr_env_rotation: 0,
    shadow_map_size: 1024,
    spot_shadow_index: null,
    shadow_cascades: 1,
    point_shadow_index: null,
    ssr_intensity: 0,
    ssr_max_steps: 24,
    oit_enabled: false,
    bloom_mip_levels: 3,
  };
}

function cloneEnvironment(env) {
  return {
    ...env,
    lights: env.lights.map(l => ({
      ...l,
      position: [...l.position],
      direction: [...l.direction],
      color: [...l.color],
      ...(l.area_right ? { area_right: [...l.area_right] } : {}),
      ...(l.area_up ? { area_up: [...l.area_up] } : {}),
    })),
    ambient_sky: [...env.ambient_sky],
    ambient_ground: [...env.ambient_ground],
    fog_color: [...env.fog_color],
    sky_color: [...env.sky_color],
    sun_direction: [...env.sun_direction],
    clip_planes: (env.clip_planes || []).map(p => [...p]),
  };
}

function isLegacyDefaultEnvironment(env) {
  return env.lights.length === 0 &&
    env.ambient_intensity <= 0 &&
    env.ibl_intensity <= 0 &&
    env.fog_mode === 'none' &&
    env.sky_mode === 'backdrop' &&
    env.bloom_intensity <= 0 &&
    env.tonemap === 'aces' &&
    Math.abs(env.exposure - 1) <= 1e-6 &&
    env.vignette <= 0 &&
    env.chromatic_aberration <= 0 &&
    (env.ssao_intensity ?? 0) <= 0 &&
    (env.dof_aperture ?? 0) <= 0 &&
    (env.shadow_softness ?? 0) <= 0 &&
    Math.abs((env.saturation ?? 1) - 1) <= 1e-4 &&
    Math.abs((env.contrast ?? 1) - 1) <= 1e-4 &&
    Math.abs(env.temperature ?? 0) <= 1e-4 &&
    !env.fxaa &&
    (!env.clip_planes || env.clip_planes.length === 0) &&
    (env.hdr_env_texture === null || env.hdr_env_texture === undefined) &&
    (env.shadow_map_size ?? 1024) === 1024 &&
    (env.spot_shadow_index === null || env.spot_shadow_index === undefined) &&
    (env.shadow_cascades ?? 1) === 1 &&
    (env.point_shadow_index === null || env.point_shadow_index === undefined) &&
    (env.ssr_intensity ?? 0) <= 0 &&
    !env.oit_enabled &&
    (env.bloom_mip_levels ?? 3) === 3;
}

function resolveIblPreset(input, path = 'ibl.preset') {
  if (typeof input === 'number' && Number.isInteger(input) && input >= 0 && input <= 3) return input;
  if (typeof input === 'string') {
    const idx = IBL_PRESETS[input.trim().toLowerCase()];
    if (idx !== undefined) return idx;
  }
  fail('INVALID_ENVIRONMENT', `Unknown IBL preset "${input}".`, path,
    'Use "studio", "sky", "sunset", "night", or 0..3.');
}

function computeAreaLightBasis(direction, rightHint = null, upHint = null) {
  const dir = v3Norm(direction);
  let r;
  if (rightHint) {
    const proj = v3Dot(rightHint, dir);
    r = v3Sub(rightHint, v3Scale(dir, proj));
  }
  if (!r || v3Len(r) < 1e-4) {
    const refUp = upHint || (Math.abs(dir[1]) > 0.9 ? [0, 0, -1] : [0, 1, 0]);
    r = v3Cross(dir, refUp);
    if (v3Len(r) < 1e-4) r = v3Cross(dir, [1, 0, 0]);
  }
  r = v3Norm(r);
  let u;
  if (upHint) {
    const pDir = v3Dot(upHint, dir);
    const pRight = v3Dot(upHint, r);
    u = v3Sub(v3Sub(upHint, v3Scale(dir, pDir)), v3Scale(r, pRight));
  }
  if (!u || v3Len(u) < 1e-4) {
    u = v3Cross(r, dir);
  }
  u = v3Norm(u);
  return { right: r, up: u };
}

function normalizeLight(spec, path = 'light') {
  if (!spec || typeof spec !== 'object' || Array.isArray(spec)) {
    fail('INVALID_LIGHT', 'Light must be an object.', path,
      'Pass { kind: "directional"|"point"|"spot"|"area", position?, direction?, color?, intensity?, range?, innerCone?, outerCone?, width?, height? }.');
  }
  const rawKind = String(spec.kind ?? spec.type ?? 'directional').trim().toLowerCase();
  const kind = rawKind === 'dir' ? 'directional'
    : (rawKind === 'rect_area' || rawKind === 'rectarea' || rawKind === 'rect' ? 'area' : rawKind);
  if (kind !== 'directional' && kind !== 'point' && kind !== 'spot' && kind !== 'area') {
    fail('INVALID_LIGHT', `Unknown light kind "${spec.kind ?? spec.type}".`, `${path}.kind`,
      'Use "directional", "point", "spot", or "area".');
  }
  const position = parseVec3(spec.position ?? spec.pos ?? spec.at, [0, 3, 0], `${path}.position`);
  const rawDir = parseVec3(spec.direction ?? spec.dir, [0, -1, 0], `${path}.direction`);
  const dirLen = v3Len(rawDir);
  if ((kind === 'directional' || kind === 'spot' || kind === 'area') && dirLen < 1e-6) {
    fail('INVALID_LIGHT', 'Light direction must be non-zero.', `${path}.direction`, 'Use a non-zero [x, y, z] vector.');
  }
  const direction = dirLen > 1e-6 ? [rawDir[0] / dirLen, rawDir[1] / dirLen, rawDir[2] / dirLen] : [0, -1, 0];
  const color = parseRgbLinear(spec.color, [1, 1, 1], `${path}.color`);
  const intensity = spec.intensity ?? 1.0;
  if (!isFiniteNum(intensity) || intensity < 0) {
    fail('INVALID_LIGHT', 'Light intensity must be a finite number >= 0.', `${path}.intensity`, 'Set intensity >= 0.');
  }
  const range = spec.range ?? (kind === 'area' ? 25.0 : 10.0);
  if (!isFiniteNum(range) || range < 0 || ((kind === 'point' || kind === 'spot') && range <= 0)) {
    fail('INVALID_LIGHT', 'Point/spot light range must be > 0.', `${path}.range`, 'Set range > 0.');
  }
  let innerCone = spec.inner_cone ?? spec.innerCone ?? spec.inner;
  if (innerCone === undefined && (spec.innerDeg !== undefined || spec.inner_deg !== undefined)) {
    innerCone = (spec.innerDeg ?? spec.inner_deg) * DEG2RAD;
  }
  if (innerCone === undefined) innerCone = 0.35;
  let outerCone = spec.outer_cone ?? spec.outerCone ?? spec.outer;
  if (outerCone === undefined && (spec.outerDeg !== undefined || spec.outer_deg !== undefined)) {
    outerCone = (spec.outerDeg ?? spec.outer_deg) * DEG2RAD;
  }
  if (outerCone === undefined) outerCone = Math.max(0.55, innerCone);
  if (!isFiniteNum(innerCone) || !isFiniteNum(outerCone) || innerCone < 0 || outerCone < innerCone || outerCone > Math.PI * 0.5 + 1e-5) {
    fail('INVALID_LIGHT', 'Invalid spot light cone angles.', `${path}.outerCone`,
      'Ensure 0 <= innerCone <= outerCone <= PI/2 radians.');
  }
  if (kind === 'spot' && outerCone <= 0) {
    fail('INVALID_LIGHT', 'Spot light outerCone must be > 0.', `${path}.outerCone`, 'Set outerCone > 0.');
  }
  const out = {
    kind,
    position,
    direction,
    color,
    intensity,
    range,
    inner_cone: innerCone,
    outer_cone: Math.min(Math.PI * 0.5, outerCone),
  };
  if (kind === 'area') {
    const areaWidth = spec.area_width ?? spec.areaWidth ?? spec.width ?? 1.0;
    const areaHeight = spec.area_height ?? spec.areaHeight ?? spec.height ?? 1.0;
    if (!isFiniteNum(areaWidth) || areaWidth <= 0 || !isFiniteNum(areaHeight) || areaHeight <= 0) {
      fail('INVALID_LIGHT', 'Area light width and height must be finite and > 0.', `${path}.width`);
    }
    const rightHint = (spec.area_right ?? spec.areaRight ?? spec.right)
      ? parseVec3(spec.area_right ?? spec.areaRight ?? spec.right, [1, 0, 0], `${path}.right`)
      : null;
    const upHint = (spec.area_up ?? spec.areaUp ?? spec.up)
      ? parseVec3(spec.area_up ?? spec.areaUp ?? spec.up, [0, 1, 0], `${path}.up`)
      : null;
    const basis = computeAreaLightBasis(direction, rightHint, upHint);
    out.area_width = areaWidth;
    out.area_height = areaHeight;
    out.area_right = basis.right;
    out.area_up = basis.up;
  }
  return out;
}

function normalizeEnvironment(patch, base = null, path = 'environment') {
  if (patch === null) return defaultEnvironment();
  if (!patch || typeof patch !== 'object' || Array.isArray(patch)) {
    fail('INVALID_ENVIRONMENT', 'Environment config must be an object or null.', path,
      'Pass { lights?, sky_mode?, fog_mode?, bloom_intensity?, tonemap?, exposure?, ibl_preset?, ibl_intensity? }.');
  }
  const out = base ? cloneEnvironment(base) : defaultEnvironment();

  if (patch.lights !== undefined) {
    if (!Array.isArray(patch.lights) || patch.lights.length > 128) {
      fail('INVALID_ENVIRONMENT', 'lights must be an array of at most 128 SceneLight objects.', `${path}.lights`,
        'Pass 0..128 light definitions.');
    }
    out.lights = patch.lights.map((l, idx) => normalizeLight(l, `${path}.lights[${idx}]`));
  }
  const ambSky = patch.ambient_sky ?? patch.ambientSky;
  if (ambSky !== undefined) out.ambient_sky = parseRgbLinear(ambSky, out.ambient_sky, `${path}.ambientSky`);
  const ambGround = patch.ambient_ground ?? patch.ambientGround;
  if (ambGround !== undefined) out.ambient_ground = parseRgbLinear(ambGround, out.ambient_ground, `${path}.ambientGround`);
  const ambInt = patch.ambient_intensity ?? patch.ambientIntensity;
  if (ambInt !== undefined) {
    if (!isFiniteNum(ambInt) || ambInt < 0) fail('INVALID_ENVIRONMENT', 'ambientIntensity must be >= 0.', `${path}.ambientIntensity`);
    out.ambient_intensity = ambInt;
  }
  const iblInt = patch.ibl_intensity ?? patch.iblIntensity;
  if (iblInt !== undefined) {
    if (!isFiniteNum(iblInt) || iblInt < 0) fail('INVALID_ENVIRONMENT', 'iblIntensity must be >= 0.', `${path}.iblIntensity`);
    out.ibl_intensity = iblInt;
  }
  const iblPreset = patch.ibl_preset ?? patch.iblPreset;
  if (iblPreset !== undefined) out.ibl_preset = resolveIblPreset(iblPreset, `${path}.iblPreset`);

  const fogMode = patch.fog_mode ?? patch.fogMode;
  if (fogMode !== undefined) {
    const k = FOG_MODE_ALIASES[String(fogMode).trim().toLowerCase()];
    if (!k) fail('INVALID_ENVIRONMENT', `Unknown fog mode "${fogMode}".`, `${path}.fogMode`, 'Use "none", "linear", or "exp2".');
    out.fog_mode = k;
  }
  const fogColor = patch.fog_color ?? patch.fogColor;
  if (fogColor !== undefined) out.fog_color = parseRgbLinear(fogColor, out.fog_color, `${path}.fogColor`);
  const fogNear = patch.fog_near ?? patch.fogNear;
  if (fogNear !== undefined) {
    if (!isFiniteNum(fogNear) || fogNear < 0) fail('INVALID_ENVIRONMENT', 'fogNear must be >= 0.', `${path}.fogNear`);
    out.fog_near = fogNear;
  }
  const fogFar = patch.fog_far ?? patch.fogFar;
  if (fogFar !== undefined) {
    if (!isFiniteNum(fogFar) || fogFar < 0) fail('INVALID_ENVIRONMENT', 'fogFar must be >= 0.', `${path}.fogFar`);
    out.fog_far = fogFar;
  }
  const fogDensity = patch.fog_density ?? patch.fogDensity;
  if (fogDensity !== undefined) {
    if (!isFiniteNum(fogDensity) || fogDensity < 0) fail('INVALID_ENVIRONMENT', 'fogDensity must be >= 0.', `${path}.fogDensity`);
    out.fog_density = fogDensity;
  }
  const fogHeight = patch.fog_height_falloff ?? patch.fogHeightFalloff;
  if (fogHeight !== undefined) {
    if (!isFiniteNum(fogHeight) || fogHeight < 0) fail('INVALID_ENVIRONMENT', 'fogHeightFalloff must be >= 0.', `${path}.fogHeightFalloff`);
    out.fog_height_falloff = fogHeight;
  }
  if (out.fog_mode === 'linear' && out.fog_far <= out.fog_near) {
    fail('INVALID_ENVIRONMENT', 'Linear fog requires fog_far > fog_near.', `${path}.fogFar`, 'Set far > near.');
  }

  const skyMode = patch.sky_mode ?? patch.skyMode;
  if (skyMode !== undefined) {
    const k = SKY_MODE_ALIASES[String(skyMode).trim().toLowerCase()];
    if (!k) {
      fail('INVALID_ENVIRONMENT', `Unknown sky mode "${skyMode}".`, `${path}.skyMode`,
        'Use "backdrop", "studio", "atmospheric", "sunset", "night", "night_stars", or "solid".');
    }
    out.sky_mode = k;
  }
  const skyColor = patch.sky_color ?? patch.skyColor;
  if (skyColor !== undefined) out.sky_color = parseRgbLinear(skyColor, out.sky_color, `${path}.skyColor`);
  const sunDir = patch.sun_direction ?? patch.sunDirection;
  if (sunDir !== undefined) {
    const v = parseVec3(sunDir, out.sun_direction, `${path}.sunDirection`);
    const len = v3Len(v);
    if (len < 1e-6) fail('INVALID_ENVIRONMENT', 'sunDirection must be non-zero.', `${path}.sunDirection`);
    out.sun_direction = [v[0] / len, v[1] / len, v[2] / len];
  }

  const bloomInt = patch.bloom_intensity ?? patch.bloomIntensity;
  if (bloomInt !== undefined) {
    if (!isFiniteNum(bloomInt) || bloomInt < 0) fail('INVALID_ENVIRONMENT', 'bloomIntensity must be >= 0.', `${path}.bloomIntensity`);
    out.bloom_intensity = bloomInt;
  }
  const bloomThr = patch.bloom_threshold ?? patch.bloomThreshold;
  if (bloomThr !== undefined) {
    if (!isFiniteNum(bloomThr) || bloomThr < 0) fail('INVALID_ENVIRONMENT', 'bloomThreshold must be >= 0.', `${path}.bloomThreshold`);
    out.bloom_threshold = bloomThr;
  }
  const bloomRad = patch.bloom_radius ?? patch.bloomRadius;
  if (bloomRad !== undefined) {
    if (!isFiniteNum(bloomRad) || bloomRad < 0) fail('INVALID_ENVIRONMENT', 'bloomRadius must be >= 0.', `${path}.bloomRadius`);
    out.bloom_radius = bloomRad;
  }

  const tonemap = patch.tonemap ?? patch.tonemapMode ?? patch.tonemap_mode;
  if (tonemap !== undefined) {
    const k = TONEMAP_MODE_ALIASES[String(tonemap).trim().toLowerCase()];
    if (!k) fail('INVALID_ENVIRONMENT', `Unknown tonemap mode "${tonemap}".`, `${path}.tonemap`, 'Use "aces", "agx", "neutral", or "reinhard".');
    out.tonemap = k;
  }
  if (patch.exposure !== undefined) {
    if (!isFiniteNum(patch.exposure) || patch.exposure < 0) fail('INVALID_ENVIRONMENT', 'exposure must be >= 0.', `${path}.exposure`);
    out.exposure = patch.exposure;
  }
  if (patch.vignette !== undefined) {
    if (!isFiniteNum(patch.vignette) || patch.vignette < 0) fail('INVALID_ENVIRONMENT', 'vignette must be >= 0.', `${path}.vignette`);
    out.vignette = patch.vignette;
  }
  const chrom = patch.chromatic_aberration ?? patch.chromaticAberration ?? patch.chromatic;
  if (chrom !== undefined) {
    if (!isFiniteNum(chrom) || chrom < 0) fail('INVALID_ENVIRONMENT', 'chromaticAberration must be >= 0.', `${path}.chromaticAberration`);
    out.chromatic_aberration = chrom;
  }
  const ssaoInt = patch.ssao_intensity ?? patch.ssaoIntensity;
  if (ssaoInt !== undefined) {
    if (!isFiniteNum(ssaoInt) || ssaoInt < 0 || ssaoInt > 2) fail('INVALID_ENVIRONMENT', 'ssaoIntensity must be in [0, 2].', `${path}.ssaoIntensity`);
    out.ssao_intensity = ssaoInt;
  }
  const ssaoRad = patch.ssao_radius ?? patch.ssaoRadius;
  if (ssaoRad !== undefined) {
    if (!isFiniteNum(ssaoRad) || ssaoRad < 0.05 || ssaoRad > 5) fail('INVALID_ENVIRONMENT', 'ssaoRadius must be in [0.05, 5].', `${path}.ssaoRadius`);
    out.ssao_radius = ssaoRad;
  }
  const dofFocus = patch.dof_focus ?? patch.dofFocus;
  if (dofFocus !== undefined) {
    if (!isFiniteNum(dofFocus) || dofFocus < 0.1 || dofFocus > 500) fail('INVALID_ENVIRONMENT', 'dofFocus must be in [0.1, 500].', `${path}.dofFocus`);
    out.dof_focus = dofFocus;
  }
  const dofAp = patch.dof_aperture ?? patch.dofAperture;
  if (dofAp !== undefined) {
    if (!isFiniteNum(dofAp) || dofAp < 0 || dofAp > 1) fail('INVALID_ENVIRONMENT', 'dofAperture must be in [0, 1].', `${path}.dofAperture`);
    out.dof_aperture = dofAp;
  }
  const dofBlur = patch.dof_max_blur ?? patch.dofMaxBlur;
  if (dofBlur !== undefined) {
    if (!isFiniteNum(dofBlur) || dofBlur < 0 || dofBlur > 12) fail('INVALID_ENVIRONMENT', 'dofMaxBlur must be in [0, 12].', `${path}.dofMaxBlur`);
    out.dof_max_blur = dofBlur;
  }
  const shadowSoft = patch.shadow_softness ?? patch.shadowSoftness;
  if (shadowSoft !== undefined) {
    if (!isFiniteNum(shadowSoft) || shadowSoft < 0 || shadowSoft > 4) fail('INVALID_ENVIRONMENT', 'shadowSoftness must be in [0, 4].', `${path}.shadowSoftness`);
    out.shadow_softness = shadowSoft;
  }
  if (patch.saturation !== undefined) {
    if (!isFiniteNum(patch.saturation) || patch.saturation < 0 || patch.saturation > 2.5) fail('INVALID_ENVIRONMENT', 'saturation must be in [0, 2.5].', `${path}.saturation`);
    out.saturation = patch.saturation;
  }
  if (patch.contrast !== undefined) {
    if (!isFiniteNum(patch.contrast) || patch.contrast < 0.5 || patch.contrast > 2) fail('INVALID_ENVIRONMENT', 'contrast must be in [0.5, 2.0].', `${path}.contrast`);
    out.contrast = patch.contrast;
  }
  if (patch.temperature !== undefined) {
    if (!isFiniteNum(patch.temperature) || patch.temperature < -1 || patch.temperature > 1) fail('INVALID_ENVIRONMENT', 'temperature must be in [-1, 1].', `${path}.temperature`);
    out.temperature = patch.temperature;
  }
  if (patch.fxaa !== undefined) {
    out.fxaa = Boolean(patch.fxaa);
  }
  const clipPlanes = patch.clip_planes ?? patch.clipPlanes;
  if (clipPlanes !== undefined) {
    out.clip_planes = normalizeClipPlanes(clipPlanes, `${path}.clipPlanes`);
  }
  const hdrTex = patch.hdr_env_texture !== undefined ? patch.hdr_env_texture : patch.hdrEnvTexture;
  if (hdrTex !== undefined) {
    if (hdrTex === null) {
      out.hdr_env_texture = null;
    } else if (Number.isInteger(hdrTex) && hdrTex >= 0) {
      out.hdr_env_texture = hdrTex;
    } else {
      fail('INVALID_ENVIRONMENT', 'hdrEnvTexture must be null or a non-negative integer.', `${path}.hdrEnvTexture`);
    }
  }
  const hdrInt = patch.hdr_env_intensity ?? patch.hdrEnvIntensity;
  if (hdrInt !== undefined) {
    if (!isFiniteNum(hdrInt) || hdrInt < 0 || hdrInt > 10) {
      fail('INVALID_ENVIRONMENT', 'hdrEnvIntensity must be in [0, 10].', `${path}.hdrEnvIntensity`);
    }
    out.hdr_env_intensity = hdrInt;
  }
  const hdrRot = patch.hdr_env_rotation ?? patch.hdrEnvRotation;
  if (hdrRot !== undefined) {
    if (!isFiniteNum(hdrRot)) {
      fail('INVALID_ENVIRONMENT', 'hdrEnvRotation must be finite radians.', `${path}.hdrEnvRotation`);
    }
    out.hdr_env_rotation = hdrRot;
  }
  const shadowSize = patch.shadow_map_size ?? patch.shadowMapSize;
  if (shadowSize !== undefined) {
    if (shadowSize !== 512 && shadowSize !== 1024 && shadowSize !== 2048) {
      fail('INVALID_ENVIRONMENT', 'shadowMapSize must be 512, 1024, or 2048.', `${path}.shadowMapSize`);
    }
    out.shadow_map_size = shadowSize;
  }
  const spotShadow = patch.spot_shadow_index !== undefined ? patch.spot_shadow_index : patch.spotShadowIndex;
  if (spotShadow !== undefined) {
    if (spotShadow === null) {
      out.spot_shadow_index = null;
    } else if (Number.isInteger(spotShadow) && spotShadow >= 0 && spotShadow < 128) {
      out.spot_shadow_index = spotShadow;
    } else {
      fail('INVALID_ENVIRONMENT', 'spotShadowIndex must be null or an integer in 0..127.', `${path}.spotShadowIndex`);
    }
  }
  const cascades = patch.shadow_cascades ?? patch.shadowCascades;
  if (cascades !== undefined) {
    if (cascades !== 1 && cascades !== 3) {
      fail('INVALID_ENVIRONMENT', 'shadowCascades must be 1 or 3.', `${path}.shadowCascades`);
    }
    out.shadow_cascades = cascades;
  }
  const pointShadow = patch.point_shadow_index !== undefined ? patch.point_shadow_index : patch.pointShadowIndex;
  if (pointShadow !== undefined) {
    if (pointShadow === null) {
      out.point_shadow_index = null;
    } else if (Number.isInteger(pointShadow) && pointShadow >= 0 && pointShadow < 128) {
      out.point_shadow_index = pointShadow;
    } else {
      fail('INVALID_ENVIRONMENT', 'pointShadowIndex must be null or an integer in 0..127.', `${path}.pointShadowIndex`);
    }
  }
  const ssrInt = patch.ssr_intensity ?? patch.ssrIntensity;
  if (ssrInt !== undefined) {
    if (!isFiniteNum(ssrInt) || ssrInt < 0 || ssrInt > 1) {
      fail('INVALID_ENVIRONMENT', 'ssrIntensity must be in [0, 1].', `${path}.ssrIntensity`);
    }
    out.ssr_intensity = ssrInt;
  }
  const ssrSteps = patch.ssr_max_steps ?? patch.ssrMaxSteps;
  if (ssrSteps !== undefined) {
    if (!Number.isInteger(ssrSteps) || ssrSteps < 4 || ssrSteps > 64) {
      fail('INVALID_ENVIRONMENT', 'ssrMaxSteps must be an integer in [4, 64].', `${path}.ssrMaxSteps`);
    }
    out.ssr_max_steps = ssrSteps;
  }
  const oitEnabled = patch.oit_enabled !== undefined ? patch.oit_enabled : patch.oitEnabled;
  if (oitEnabled !== undefined) {
    out.oit_enabled = Boolean(oitEnabled);
  }
  const bloomMips = patch.bloom_mip_levels ?? patch.bloomMipLevels;
  if (bloomMips !== undefined) {
    if (!Number.isInteger(bloomMips) || bloomMips < 1 || bloomMips > 5) {
      fail('INVALID_ENVIRONMENT', 'bloomMipLevels must be an integer in [1, 5].', `${path}.bloomMipLevels`);
    }
    out.bloom_mip_levels = bloomMips;
  }
  return out;
}

function normalizeClipPlanes(planes, path = 'clipPlanes') {
  if (planes === null || planes === undefined) return [];
  if (planes instanceof Float32Array) {
    if (planes.length % 4 !== 0 || planes.length > 16) {
      fail('INVALID_ENVIRONMENT', 'clipPlanes Float32Array must have 0, 4, 8, 12, or 16 finite floats.', path);
    }
    const out = [];
    for (let i = 0; i < planes.length; i += 4) {
      const p = [planes[i], planes[i + 1], planes[i + 2], planes[i + 3]];
      if (!p.every(isFiniteNum)) fail('INVALID_ENVIRONMENT', 'Clip plane values must be finite.', path);
      out.push(p);
    }
    return out;
  }
  if (!Array.isArray(planes) || planes.length > 4) {
    fail('INVALID_ENVIRONMENT', 'clipPlanes must be an array of at most 4 [nx, ny, nz, d] planes.', path);
  }
  return planes.map((p, idx) => {
    if (!Array.isArray(p) || p.length !== 4 || !p.every(isFiniteNum)) {
      fail('INVALID_ENVIRONMENT', `Clip plane at index ${idx} must be 4 finite numbers [nx, ny, nz, d].`, `${path}[${idx}]`);
    }
    return [p[0], p[1], p[2], p[3]];
  });
}

function toUint8Bytes(data, path = 'bytes') {
  if (data instanceof Uint8Array && !(data instanceof Uint8ClampedArray)) return data;
  if (data instanceof Uint8ClampedArray) return new Uint8Array(data.buffer, data.byteOffset, data.byteLength);
  if (data instanceof ArrayBuffer) return new Uint8Array(data);
  if (ArrayBuffer.isView(data)) return new Uint8Array(data.buffer, data.byteOffset, data.byteLength);
  fail('INVALID_BYTES', 'Expected a Uint8Array, Uint8ClampedArray, ArrayBuffer, or TypedArray view.', path);
}

function normalizeParticleConfig(cfg = {}, path = 'particles') {
  if (!cfg || typeof cfg !== 'object' || Array.isArray(cfg)) {
    fail('INVALID_PARTICLES', 'Particle config must be an object.', path,
      'Pass { origin?, velocity?, gravity?, rate?, maxParticles?, burst?, colorStart?, colorEnd?, floorY?, restitution?, attractorPos?, attractorStrength? }.');
  }
  const parseRgba = (input, fallback, p) => {
    if (input === undefined || input === null) return [...fallback];
    if (typeof input === 'string' || typeof input === 'number') return parseColor(input, p);
    if (Array.isArray(input) && (input.length === 3 || input.length === 4) && input.every(n => isFiniteNum(n) && n >= 0)) {
      return [input[0], input[1], input[2], input.length === 4 ? input[3] : 1];
    }
    fail('INVALID_PARTICLES', `Invalid RGBA color at ${p}.`, p, 'Use "#rrggbb" or [r, g, b, a].');
  };
  const parseRange2 = (input, fallback, p) => {
    if (input === undefined || input === null) return [...fallback];
    if (isFiniteNum(input) && input > 0) return [input, input];
    if (Array.isArray(input) && input.length === 2 && input.every(n => isFiniteNum(n) && n >= 0)) return [input[0], input[1]];
    fail('INVALID_PARTICLES', `Expected positive number or [min, max] at ${p}.`, p);
  };
  const maxParticles = Math.floor(cfg.max_particles ?? cfg.maxParticles ?? cfg.count ?? 2000);
  if (!Number.isInteger(maxParticles) || maxParticles < 1 || maxParticles > 100000) {
    fail('INVALID_PARTICLES', 'maxParticles must be an integer in [1, 100000].', `${path}.maxParticles`);
  }
  const restitution = cfg.restitution ?? 0.55;
  if (!isFiniteNum(restitution) || restitution < 0 || restitution > 1) {
    fail('INVALID_PARTICLES', 'restitution must be in [0, 1].', `${path}.restitution`);
  }
  const attractorStrength = cfg.attractor_strength ?? cfg.attractorStrength ?? 0;
  if (!isFiniteNum(attractorStrength)) {
    fail('INVALID_PARTICLES', 'attractorStrength must be finite.', `${path}.attractorStrength`);
  }
  const out = {
    origin: parseVec3(cfg.origin ?? cfg.at, [0, 0, 0], `${path}.origin`),
    spread: parseVec3(cfg.spread, [0.2, 0.2, 0.2], `${path}.spread`),
    velocity: parseVec3(cfg.velocity, [0, 2, 0], `${path}.velocity`),
    velocity_jitter: parseVec3(cfg.velocity_jitter ?? cfg.velocityJitter, [0.6, 0.4, 0.6], `${path}.velocityJitter`),
    gravity: parseVec3(cfg.gravity, [0, -4.9, 0], `${path}.gravity`),
    drag: nonNegFinite(cfg.drag, 0.2, `${path}.drag`),
    turbulence: nonNegFinite(cfg.turbulence, 0.5, `${path}.turbulence`),
    rate: nonNegFinite(cfg.rate, 250, `${path}.rate`),
    lifetime: parseRange2(cfg.lifetime, [0.8, 1.8], `${path}.lifetime`),
    size: parseRange2(cfg.size, [0.08, 0.02], `${path}.size`),
    color_start: parseRgba(cfg.color_start ?? cfg.colorStart, [1, 0.85, 0.4, 1], `${path}.colorStart`),
    color_end: parseRgba(cfg.color_end ?? cfg.colorEnd, [1, 0.2, 0.05, 0], `${path}.colorEnd`),
    max_particles: maxParticles,
    seed: Number.isInteger(cfg.seed) && cfg.seed >= 0 ? cfg.seed : 1,
    additive: cfg.additive !== false,
    restitution,
    attractor_pos: parseVec3(cfg.attractor_pos ?? cfg.attractorPos, [0, 0, 0], `${path}.attractorPos`),
    attractor_strength: attractorStrength,
  };
  const floorY = cfg.floor_y !== undefined ? cfg.floor_y : cfg.floorY;
  if (floorY !== undefined && floorY !== null) {
    if (!isFiniteNum(floorY)) fail('INVALID_PARTICLES', 'floorY must be a finite number.', `${path}.floorY`);
    out.floor_y = floorY;
  }
  if (cfg.burst !== undefined) {
    const b = Math.floor(cfg.burst);
    if (!Number.isInteger(b) || b < 0 || b > 1000000) {
      fail('INVALID_PARTICLES', 'burst must be a non-negative integer.', `${path}.burst`);
    }
    out.burst = b;
  }
  return out;
}

function normalizePhysicsBody(desc = {}, path = 'body') {
  if (!desc || typeof desc !== 'object' || Array.isArray(desc)) {
    fail('INVALID_PHYSICS', 'Rigid body descriptor must be an object.', path);
  }
  let shape;
  const rawShape = desc.shape;
  if (!rawShape) {
    const r = desc.radius ?? 0.5;
    if (!isFiniteNum(r) || r <= 0) fail('INVALID_PHYSICS', 'Sphere radius must be > 0.', `${path}.radius`);
    shape = { type: 'sphere', radius: r };
  } else if (typeof rawShape === 'string') {
    const k = rawShape.trim().toLowerCase();
    if (k === 'sphere') shape = { type: 'sphere', radius: posFinite(desc.radius, 0.5, `${path}.radius`) };
    else if (k === 'box') shape = { type: 'box', half_extents: parseVec3(desc.halfExtents ?? desc.half_extents, [0.5, 0.5, 0.5], `${path}.halfExtents`) };
    else fail('INVALID_PHYSICS', `Unknown collider shape "${rawShape}".`, `${path}.shape`, 'Use "sphere" or "box".');
  } else if (typeof rawShape === 'object') {
    const k = String(rawShape.type ?? rawShape.kind ?? 'sphere').trim().toLowerCase();
    if (k === 'sphere') {
      shape = { type: 'sphere', radius: posFinite(rawShape.radius ?? desc.radius, 0.5, `${path}.shape.radius`) };
    } else if (k === 'box') {
      const he = parseVec3(rawShape.half_extents ?? rawShape.halfExtents ?? desc.half_extents ?? desc.halfExtents, [0.5, 0.5, 0.5], `${path}.shape.halfExtents`);
      if (he[0] <= 0 || he[1] <= 0 || he[2] <= 0) fail('INVALID_PHYSICS', 'Box half_extents must be > 0.', `${path}.shape.halfExtents`);
      shape = { type: 'box', half_extents: he };
    } else {
      fail('INVALID_PHYSICS', `Unknown collider shape "${k}".`, `${path}.shape.type`, 'Use "sphere" or "box".');
    }
  } else {
    fail('INVALID_PHYSICS', 'Invalid collider shape.', `${path}.shape`);
  }
  const mass = nonNegFinite(desc.mass, 1.0, `${path}.mass`);
  const restitution = desc.restitution ?? 0.45;
  if (!isFiniteNum(restitution) || restitution < 0 || restitution > 1) {
    fail('INVALID_PHYSICS', 'Body restitution must be in [0, 1].', `${path}.restitution`);
  }
  const friction = nonNegFinite(desc.friction, 0.5, `${path}.friction`);
  const linDamp = nonNegFinite(desc.linear_damping ?? desc.linearDamping, 0.02, `${path}.linearDamping`);
  const angDamp = nonNegFinite(desc.angular_damping ?? desc.angularDamping, 0.02, `${path}.angularDamping`);
  let rotation = [0, 0, 0, 1];
  if (desc.rotation !== undefined) {
    if (!Array.isArray(desc.rotation) || desc.rotation.length !== 4 || !desc.rotation.every(isFiniteNum)) {
      fail('INVALID_PHYSICS', 'Body rotation must be a [qx, qy, qz, qw] quaternion.', `${path}.rotation`);
    }
    rotation = [...desc.rotation];
  } else if (desc.rotDeg !== undefined || desc.rot_deg !== undefined) {
    const rd = parseVec3(desc.rotDeg ?? desc.rot_deg, [0, 0, 0], `${path}.rotDeg`);
    rotation = quatFromEulerYXZ(rd[0], rd[1], rd[2]);
  }
  return {
    position: parseVec3(desc.position ?? desc.pos ?? desc.at, [0, 0, 0], `${path}.position`),
    velocity: parseVec3(desc.velocity ?? desc.vel, [0, 0, 0], `${path}.velocity`),
    rotation,
    angular_velocity: parseVec3(desc.angular_velocity ?? desc.angularVelocity, [0, 0, 0], `${path}.angularVelocity`),
    shape,
    mass,
    restitution,
    friction,
    linear_damping: linDamp,
    angular_damping: angDamp,
  };
}

function normalizePhysicsConfig(cfg = {}, path = 'physics') {
  if (!cfg || typeof cfg !== 'object' || Array.isArray(cfg)) {
    fail('INVALID_PHYSICS', 'Physics config must be an object.', path);
  }
  const out = {
    gravity: parseVec3(cfg.gravity, [0, -9.81, 0], `${path}.gravity`),
    floor_restitution: cfg.floor_restitution ?? cfg.floorRestitution ?? 0.45,
    floor_friction: nonNegFinite(cfg.floor_friction ?? cfg.floorFriction, 0.5, `${path}.floorFriction`),
    cell_size: posFinite(cfg.cell_size ?? cfg.cellSize, 1.0, `${path}.cellSize`),
    substeps: Math.max(1, Math.min(16, Math.floor(cfg.substeps ?? 2))),
  };
  if (!isFiniteNum(out.floor_restitution) || out.floor_restitution < 0 || out.floor_restitution > 1) {
    fail('INVALID_PHYSICS', 'floorRestitution must be in [0, 1].', `${path}.floorRestitution`);
  }
  const fy = cfg.floor_y !== undefined ? cfg.floor_y : cfg.floorY;
  if (fy === null) {
    out.floor_y = null;
  } else if (fy !== undefined) {
    if (!isFiniteNum(fy)) fail('INVALID_PHYSICS', 'floorY must be finite or null.', `${path}.floorY`);
    out.floor_y = fy;
  } else {
    out.floor_y = 0.0;
  }
  const bMin = cfg.bounds_min ?? cfg.boundsMin;
  if (bMin !== undefined && bMin !== null) out.bounds_min = parseVec3(bMin, [0, 0, 0], `${path}.boundsMin`);
  const bMax = cfg.bounds_max ?? cfg.boundsMax;
  if (bMax !== undefined && bMax !== null) out.bounds_max = parseVec3(bMax, [0, 0, 0], `${path}.boundsMax`);
  const scaleByShape = cfg.scale_by_shape !== undefined ? cfg.scale_by_shape : cfg.scaleByShape;
  if (scaleByShape !== undefined) out.scale_by_shape = Boolean(scaleByShape);
  const instOff = cfg.instance_offset ?? cfg.instanceOffset;
  if (instOff !== undefined) {
    if (!Number.isInteger(instOff) || instOff < 0) fail('INVALID_PHYSICS', 'instanceOffset must be a non-negative integer.', `${path}.instanceOffset`);
    out.instance_offset = instOff;
  }
  const instIdx = cfg.instance_indices ?? cfg.instanceIndices;
  if (Array.isArray(instIdx)) out.instance_indices = instIdx.map(v => Math.max(0, Math.floor(v)));
  if (Array.isArray(cfg.planes)) out.planes = cfg.planes;
  if (Array.isArray(cfg.bodies)) {
    out.bodies = cfg.bodies.map((b, i) => normalizePhysicsBody(b, `${path}.bodies[${i}]`));
  }
  return out;
}

// ---------------------------------------------------------------------------
// Vector, Quaternion & 4x4 Column-Major Matrix Math (zero dependencies)
// ---------------------------------------------------------------------------

function isFiniteNum(v) {
  return typeof v === 'number' && Number.isFinite(v);
}

function parseVec3(v, fallback, path) {
  if (v === undefined || v === null) return [...fallback];
  if (!Array.isArray(v) || v.length !== 3 || !v.every(isFiniteNum)) {
    fail('INVALID_VECTOR', `Expected [x, y, z] finite numbers at ${path}.`, path, 'Pass a 3-element numeric array [x, y, z].');
  }
  return [v[0], v[1], v[2]];
}

function parseScale(v, fallback, path) {
  if (v === undefined || v === null) return [...fallback];
  let out;
  if (isFiniteNum(v)) {
    out = [v, v, v];
  } else if (Array.isArray(v) && v.length === 3 && v.every(isFiniteNum)) {
    out = [v[0], v[1], v[2]];
  } else {
    fail('INVALID_SCALE', `Expected a non-zero number or [sx, sy, sz] at ${path}.`, path,
      'Pass a positive number like 1.5 or [1, 2, 1].');
  }
  if (Math.abs(out[0]) < EPS || Math.abs(out[1]) < EPS || Math.abs(out[2]) < EPS) {
    fail('INVALID_SCALE', `Scale cannot have zero components: [${out.join(', ')}].`, path,
      'Every scale axis must have magnitude >= 1e-6 to avoid a singular transform.');
  }
  return out;
}

function v3Sub(a, b) {
  return [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
}

function v3Add(a, b) {
  return [a[0] + b[0], a[1] + b[1], a[2] + b[2]];
}

function v3Scale(a, s) {
  return [a[0] * s, a[1] * s, a[2] * s];
}

function v3Dot(a, b) {
  return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}

function v3Cross(a, b) {
  return [
    a[1] * b[2] - a[2] * b[1],
    a[2] * b[0] - a[0] * b[2],
    a[0] * b[1] - a[1] * b[0],
  ];
}

function v3Len(a) {
  return Math.hypot(a[0], a[1], a[2]);
}

function v3Norm(a) {
  const len = Math.hypot(a[0], a[1], a[2]);
  return len > 1e-12 ? [a[0] / len, a[1] / len, a[2] / len] : [0, 0, 0];
}

// Quaternion XYZW from YXZ Euler angles in degrees: q = qy * qx * qz
function quatFromEulerYXZ(pitchDeg, yawDeg, rollDeg) {
  const hx = pitchDeg * DEG2RAD * 0.5;
  const hy = yawDeg * DEG2RAD * 0.5;
  const hz = rollDeg * DEG2RAD * 0.5;
  const sx = Math.sin(hx), cx = Math.cos(hx);
  const sy = Math.sin(hy), cy = Math.cos(hy);
  const sz = Math.sin(hz), cz = Math.cos(hz);
  return [
    cy * sx * cz + sy * cx * sz,
    sy * cx * cz - cy * sx * sz,
    cy * cx * sz - sy * sx * cz,
    cy * cx * cz + sy * sx * sz,
  ];
}

function quatMul(a, b) {
  const ax = a[0], ay = a[1], az = a[2], aw = a[3];
  const bx = b[0], by = b[1], bz = b[2], bw = b[3];
  const x = aw * bx + ax * bw + ay * bz - az * by;
  const y = aw * by - ax * bz + ay * bw + az * bx;
  const z = aw * bz + ax * by - ay * bx + az * bw;
  const w = aw * bw - ax * bx - ay * by - az * bz;
  const inv = 1 / Math.hypot(x, y, z, w);
  return [x * inv, y * inv, z * inv, w * inv];
}

function composeTRS(at, rotDeg, scale, lookAt = null, out = new Float32Array(16)) {
  const sx = scale[0], sy = scale[1], sz = scale[2];
  let r00, r01, r02, r10, r11, r12, r20, r21, r22;
  if (lookAt) {
    const fwd = v3Sub(lookAt, at);
    const len = v3Len(fwd);
    if (len < EPS) {
      fail('SINGULAR_TRANSFORM', 'lookAt target coincides with entity position.', 'lookAt',
        'Choose a lookAt target distinct from "at".');
    }
    const f = [fwd[0] / len, fwd[1] / len, fwd[2] / len];
    const refUp = Math.abs(f[1]) > 0.999 ? [0, 0, -1] : [0, 1, 0];
    const right = v3Norm(v3Cross(refUp, f));
    const up = v3Cross(f, right);
    // Entity +Z faces lookAt target; columns are right (+X), up (+Y), forward (+Z).
    r00 = right[0]; r10 = right[1]; r20 = right[2];
    r01 = up[0];    r11 = up[1];    r21 = up[2];
    r02 = f[0];     r12 = f[1];     r22 = f[2];
  } else {
    const [qx, qy, qz, qw] = quatFromEulerYXZ(rotDeg[0], rotDeg[1], rotDeg[2]);
    const xx = qx * qx, yy = qy * qy, zz = qz * qz;
    const xy = qx * qy, xz = qx * qz, yz = qy * qz;
    const wx = qw * qx, wy = qw * qy, wz = qw * qz;
    r00 = 1 - 2 * (yy + zz); r01 = 2 * (xy - wz);     r02 = 2 * (xz + wy);
    r10 = 2 * (xy + wz);     r11 = 1 - 2 * (xx + zz); r12 = 2 * (yz - wx);
    r20 = 2 * (xz - wy);     r21 = 2 * (yz + wx);     r22 = 1 - 2 * (xx + yy);
  }
  out[0] = r00 * sx; out[1] = r10 * sx; out[2] = r20 * sx; out[3] = 0;
  out[4] = r01 * sy; out[5] = r11 * sy; out[6] = r21 * sy; out[7] = 0;
  out[8] = r02 * sz; out[9] = r12 * sz; out[10] = r22 * sz; out[11] = 0;
  out[12] = at[0];   out[13] = at[1];   out[14] = at[2];   out[15] = 1;
  return out;
}

function mat4Mul(a, b, out = new Float32Array(16)) {
  for (let col = 0; col < 4; col++) {
    const b0 = b[col * 4], b1 = b[col * 4 + 1], b2 = b[col * 4 + 2], b3 = b[col * 4 + 3];
    out[col * 4]     = a[0] * b0 + a[4] * b1 + a[8] * b2 + a[12] * b3;
    out[col * 4 + 1] = a[1] * b0 + a[5] * b1 + a[9] * b2 + a[13] * b3;
    out[col * 4 + 2] = a[2] * b0 + a[6] * b1 + a[10] * b2 + a[14] * b3;
    out[col * 4 + 3] = a[3] * b0 + a[7] * b1 + a[11] * b2 + a[15] * b3;
  }
  return out;
}

function mat4Identity() {
  return new Float32Array([1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]);
}

function mat4RotY(rad) {
  const c = Math.cos(rad), s = Math.sin(rad);
  return new Float32Array([c, 0, -s, 0, 0, 1, 0, 0, s, 0, c, 0, 0, 0, 0, 1]);
}

function mat4InvertAffine(m) {
  const a00 = m[0], a01 = m[4], a02 = m[8];
  const a10 = m[1], a11 = m[5], a12 = m[9];
  const a20 = m[2], a21 = m[6], a22 = m[10];
  const c00 = a11 * a22 - a12 * a21;
  const c01 = -(a10 * a22 - a12 * a20);
  const c02 = a10 * a21 - a11 * a20;
  const det = a00 * c00 + a01 * c01 + a02 * c02;
  if (!Number.isFinite(det) || Math.abs(det) < 1e-12) return mat4Identity();
  const invDet = 1 / det;
  const i00 = c00 * invDet, i10 = c01 * invDet, i20 = c02 * invDet;
  const i01 = -(a01 * a22 - a02 * a21) * invDet;
  const i11 = (a00 * a22 - a02 * a20) * invDet;
  const i21 = -(a00 * a21 - a01 * a20) * invDet;
  const i02 = (a01 * a12 - a02 * a11) * invDet;
  const i12 = -(a00 * a12 - a02 * a10) * invDet;
  const i22 = (a00 * a11 - a01 * a10) * invDet;
  const tx = m[12], ty = m[13], tz = m[14];
  return new Float32Array([
    i00, i10, i20, 0,
    i01, i11, i21, 0,
    i02, i12, i22, 0,
    -(i00 * tx + i01 * ty + i02 * tz),
    -(i10 * tx + i11 * ty + i12 * tz),
    -(i20 * tx + i21 * ty + i22 * tz),
    1,
  ]);
}

function transformMeshByMatrix(mesh, m, keySuffix = '') {
  const src = mesh.vertices;
  const outV = new Float32Array(src.length);
  const vCount = src.length / STRIDE;
  const a00 = m[0], a01 = m[4], a02 = m[8];
  const a10 = m[1], a11 = m[5], a12 = m[9];
  const a20 = m[2], a21 = m[6], a22 = m[10];
  const det = a00 * (a11 * a22 - a12 * a21) - a01 * (a10 * a22 - a12 * a20) + a02 * (a10 * a21 - a11 * a20);
  // Cofactor matrix for transforming normals correctly under non-uniform scale.
  const n00 = a11 * a22 - a12 * a21, n01 = a12 * a20 - a10 * a22, n02 = a10 * a21 - a11 * a20;
  const n10 = a02 * a21 - a01 * a22, n11 = a00 * a22 - a02 * a20, n12 = a01 * a20 - a00 * a21;
  const n20 = a01 * a12 - a02 * a11, n21 = a02 * a10 - a00 * a12, n22 = a00 * a11 - a01 * a10;
  const sign = det < 0 ? -1 : 1;
  for (let i = 0; i < vCount; i++) {
    const o = i * STRIDE;
    const x = src[o], y = src[o + 1], z = src[o + 2];
    outV[o]     = a00 * x + a01 * y + a02 * z + m[12];
    outV[o + 1] = a10 * x + a11 * y + a12 * z + m[13];
    outV[o + 2] = a20 * x + a21 * y + a22 * z + m[14];
    const nx = src[o + 3], ny = src[o + 4], nz = src[o + 5];
    let tnx = (n00 * nx + n01 * ny + n02 * nz) * sign;
    let tny = (n10 * nx + n11 * ny + n12 * nz) * sign;
    let tnz = (n20 * nx + n21 * ny + n22 * nz) * sign;
    const nl = Math.hypot(tnx, tny, tnz);
    if (nl > 1e-12) { tnx /= nl; tny /= nl; tnz /= nl; }
    else { tnx = 0; tny = 1; tnz = 0; }
    outV[o + 3] = tnx; outV[o + 4] = tny; outV[o + 5] = tnz;
    outV[o + 6] = src[o + 6]; outV[o + 7] = src[o + 7];
    outV[o + 8] = src[o + 8]; outV[o + 9] = src[o + 9];
    outV[o + 10] = src[o + 10]; outV[o + 11] = src[o + 11];
  }
  const outIdx = new Uint32Array(mesh.indices);
  if (det < 0) {
    for (let i = 0; i < outIdx.length; i += 3) {
      const tmp = outIdx[i + 1]; outIdx[i + 1] = outIdx[i + 2]; outIdx[i + 2] = tmp;
    }
  }
  const { localMin, localMax } = computeVertexBounds(outV);
  return {
    key: keySuffix ? `${mesh.key}|${keySuffix}` : `${mesh.key}|xform`,
    vertices: outV,
    indices: outIdx,
    localMin,
    localMax,
    triangles: outIdx.length / 3,
  };
}

function composePosQuatScale(pos, quat, scale, out = new Float32Array(16)) {
  const qx = quat[0], qy = quat[1], qz = quat[2], qw = quat[3];
  const xx = qx * qx, yy = qy * qy, zz = qz * qz;
  const xy = qx * qy, xz = qx * qz, yz = qy * qz;
  const wx = qw * qx, wy = qw * qy, wz = qw * qz;
  const sx = scale[0], sy = scale[1], sz = scale[2];
  out[0] = (1 - 2 * (yy + zz)) * sx; out[1] = (2 * (xy + wz)) * sx;     out[2] = (2 * (xz - wy)) * sx;     out[3] = 0;
  out[4] = (2 * (xy - wz)) * sy;     out[5] = (1 - 2 * (xx + zz)) * sy; out[6] = (2 * (yz + wx)) * sy;     out[7] = 0;
  out[8] = (2 * (xz + wy)) * sz;     out[9] = (2 * (yz - wx)) * sz;     out[10] = (1 - 2 * (xx + yy)) * sz; out[11] = 0;
  out[12] = pos[0];                  out[13] = pos[1];                  out[14] = pos[2];                  out[15] = 1;
  return out;
}

// Right-handed look-at + perspective with WebGPU [0, 1] clip-space depth.
function buildCameraMatrices(eye, target, fovDeg, aspect, near, far) {
  const diff = v3Sub(target, eye);
  const dist = v3Len(diff);
  if (dist < EPS) {
    fail('CAMERA_DEGENERATE', 'Camera eye and target are identical.', 'camera',
      'Set eye and target to two distinct 3D positions.');
  }
  const f = [diff[0] / dist, diff[1] / dist, diff[2] / dist];
  const worldUp = Math.abs(f[1]) > 0.999 ? [0, 0, -1] : [0, 1, 0];
  const s = v3Norm(v3Cross(f, worldUp));
  const u = v3Cross(s, f);

  const view = new Float32Array([
    s[0], u[0], -f[0], 0,
    s[1], u[1], -f[1], 0,
    s[2], u[2], -f[2], 0,
    -v3Dot(s, eye), -v3Dot(u, eye), v3Dot(f, eye), 1,
  ]);
  const fovRad = Math.max(1, Math.min(175, fovDeg)) * DEG2RAD;
  const g = 1 / Math.tan(fovRad * 0.5);
  const k = far / (near - far);
  const proj = new Float32Array([
    g / Math.max(aspect, 1e-4), 0, 0, 0,
    0, g, 0, 0,
    0, 0, k, -1,
    0, 0, near * k, 0,
  ]);
  const vp = mat4Mul(proj, view);
  const view19 = new Float32Array(19);
  view19.set(vp, 0);
  view19[16] = eye[0];
  view19[17] = eye[1];
  view19[18] = eye[2];
  return { vp, view19, right: s, up: u, forward: f };
}

function transformAABB(localMin, localMax, m) {
  const cx = (localMin[0] + localMax[0]) * 0.5;
  const cy = (localMin[1] + localMax[1]) * 0.5;
  const cz = (localMin[2] + localMax[2]) * 0.5;
  const hx = (localMax[0] - localMin[0]) * 0.5;
  const hy = (localMax[1] - localMin[1]) * 0.5;
  const hz = (localMax[2] - localMin[2]) * 0.5;
  const wx = m[0] * cx + m[4] * cy + m[8] * cz + m[12];
  const wy = m[1] * cx + m[5] * cy + m[9] * cz + m[13];
  const wz = m[2] * cx + m[6] * cy + m[10] * cz + m[14];
  const ex = Math.abs(m[0]) * hx + Math.abs(m[4]) * hy + Math.abs(m[8]) * hz;
  const ey = Math.abs(m[1]) * hx + Math.abs(m[5]) * hy + Math.abs(m[9]) * hz;
  const ez = Math.abs(m[2]) * hx + Math.abs(m[6]) * hy + Math.abs(m[10]) * hz;
  return {
    min: [wx - ex, wy - ey, wz - ez],
    max: [wx + ex, wy + ey, wz + ez],
    center: [wx, wy, wz],
    half: [ex, ey, ez],
  };
}

// ---------------------------------------------------------------------------
// Procedural Primitive Builders (matching src/primitives.rs conventions)
// ---------------------------------------------------------------------------

function computeVertexBounds(vertices) {
  let minX = Infinity, minY = Infinity, minZ = Infinity;
  let maxX = -Infinity, maxY = -Infinity, maxZ = -Infinity;
  for (let i = 0; i < vertices.length; i += STRIDE) {
    const x = vertices[i], y = vertices[i + 1], z = vertices[i + 2];
    if (x < minX) minX = x; if (x > maxX) maxX = x;
    if (y < minY) minY = y; if (y > maxY) maxY = y;
    if (z < minZ) minZ = z; if (z > maxZ) maxZ = z;
  }
  return { localMin: [minX, minY, minZ], localMax: [maxX, maxY, maxZ] };
}

function finalizePrimitive(key, verts, idx) {
  const vertices = new Float32Array(verts);
  const indices = new Uint32Array(idx);
  const { localMin, localMax } = computeVertexBounds(vertices);
  return { key, vertices, indices, localMin, localMax, triangles: indices.length / 3 };
}

function pushVertex(out, px, py, pz, nx, ny, nz, u, v) {
  out.push(px, py, pz, nx, ny, nz, u, v, 1, 1, 1, 1);
}

function pushVertexColor(out, px, py, pz, nx, ny, nz, u, v, r, g, b, a = 1) {
  out.push(px, py, pz, nx, ny, nz, u, v, r, g, b, a);
}

function buildBox(w, h, d) {
  const hx = w * 0.5, hy = h * 0.5, hz = d * 0.5;
  const v = [], idx = [];
  const faces = [
    [[0, 0, 1],  [[-hx, -hy, hz], [hx, -hy, hz], [hx, hy, hz], [-hx, hy, hz]]],
    [[0, 0, -1], [[hx, -hy, -hz], [-hx, -hy, -hz], [-hx, hy, -hz], [hx, hy, -hz]]],
    [[1, 0, 0],  [[hx, -hy, hz], [hx, -hy, -hz], [hx, hy, -hz], [hx, hy, hz]]],
    [[-1, 0, 0], [[-hx, -hy, -hz], [-hx, -hy, hz], [-hx, hy, hz], [-hx, hy, -hz]]],
    [[0, 1, 0],  [[-hx, hy, hz], [hx, hy, hz], [hx, hy, -hz], [-hx, hy, -hz]]],
    [[0, -1, 0], [[-hx, -hy, -hz], [hx, -hy, -hz], [hx, -hy, hz], [-hx, -hy, hz]]],
  ];
  const uvs = [[0, 1], [1, 1], [1, 0], [0, 0]];
  for (const [n, pts] of faces) {
    const base = v.length / STRIDE;
    for (let i = 0; i < 4; i++) {
      pushVertex(v, pts[i][0], pts[i][1], pts[i][2], n[0], n[1], n[2], uvs[i][0], uvs[i][1]);
    }
    idx.push(base, base + 1, base + 2, base, base + 2, base + 3);
  }
  return finalizePrimitive(`box:${w},${h},${d}`, v, idx);
}

function buildPlane(width, depth) {
  const hw = width * 0.5, hd = depth * 0.5;
  const v = [];
  pushVertex(v, -hw, 0, hd,  0, 1, 0, 0, 1);
  pushVertex(v,  hw, 0, hd,  0, 1, 0, 1, 1);
  pushVertex(v,  hw, 0, -hd, 0, 1, 0, 1, 0);
  pushVertex(v, -hw, 0, -hd, 0, 1, 0, 0, 0);
  return finalizePrimitive(`plane:${width},${depth}`, v, [0, 1, 2, 0, 2, 3]);
}

function buildSphere(radius, segments, rings) {
  const v = [], idx = [];
  const stride = segments + 1;
  for (let iy = 0; iy <= rings; iy++) {
    const vCoord = iy / rings;
    const phi = vCoord * Math.PI;
    const sp = Math.sin(phi), cp = Math.cos(phi);
    for (let ix = 0; ix <= segments; ix++) {
      const uCoord = ix / segments;
      const theta = uCoord * Math.PI * 2;
      const nx = sp * Math.sin(theta);
      const ny = cp;
      const nz = sp * Math.cos(theta);
      pushVertex(v, radius * nx, radius * ny, radius * nz, nx, ny, nz, uCoord, vCoord);
    }
  }
  for (let iy = 0; iy < rings; iy++) {
    for (let ix = 0; ix < segments; ix++) {
      const a = iy * stride + ix;
      const b = (iy + 1) * stride + ix;
      const c = (iy + 1) * stride + ix + 1;
      const d = iy * stride + ix + 1;
      if (iy !== 0) idx.push(a, b, d);
      if (iy !== rings - 1) idx.push(b, c, d);
    }
  }
  return finalizePrimitive(`sphere:${radius},${segments},${rings}`, v, idx);
}

function buildCylinder(radiusTop, radiusBottom, height, segments) {
  const v = [], idx = [];
  const hy = height * 0.5;
  const slope = (radiusBottom - radiusTop) / height;
  const invLen = 1 / Math.hypot(1, slope);
  const ny = slope * invLen;
  const nr = invLen;
  const stride = segments + 1;

  const sideBase = 0;
  for (let row = 0; row < 2; row++) {
    const y = row === 0 ? hy : -hy;
    const r = row === 0 ? radiusTop : radiusBottom;
    for (let ix = 0; ix <= segments; ix++) {
      const u = ix / segments;
      const theta = u * Math.PI * 2;
      const st = Math.sin(theta), ct = Math.cos(theta);
      pushVertex(v, r * st, y, r * ct, nr * st, ny, nr * ct, u, row);
    }
  }
  for (let ix = 0; ix < segments; ix++) {
    const a = sideBase + ix;
    const b = sideBase + stride + ix;
    const c = sideBase + stride + ix + 1;
    const d = sideBase + ix + 1;
    if (radiusTop > 0) idx.push(a, b, d);
    if (radiusBottom > 0) idx.push(b, c, d);
  }
  if (radiusTop > 0) {
    const center = v.length / STRIDE;
    pushVertex(v, 0, hy, 0, 0, 1, 0, 0.5, 0.5);
    const ringStart = v.length / STRIDE;
    for (let ix = 0; ix <= segments; ix++) {
      const theta = (ix / segments) * Math.PI * 2;
      const st = Math.sin(theta), ct = Math.cos(theta);
      pushVertex(v, radiusTop * st, hy, radiusTop * ct, 0, 1, 0, 0.5 + 0.5 * st, 0.5 - 0.5 * ct);
    }
    for (let ix = 0; ix < segments; ix++) {
      idx.push(center, ringStart + ix, ringStart + ix + 1);
    }
  }
  if (radiusBottom > 0) {
    const center = v.length / STRIDE;
    pushVertex(v, 0, -hy, 0, 0, -1, 0, 0.5, 0.5);
    const ringStart = v.length / STRIDE;
    for (let ix = 0; ix <= segments; ix++) {
      const theta = (ix / segments) * Math.PI * 2;
      const st = Math.sin(theta), ct = Math.cos(theta);
      pushVertex(v, radiusBottom * st, -hy, radiusBottom * ct, 0, -1, 0, 0.5 + 0.5 * st, 0.5 + 0.5 * ct);
    }
    for (let ix = 0; ix < segments; ix++) {
      idx.push(center, ringStart + ix + 1, ringStart + ix);
    }
  }
  return finalizePrimitive(`cylinder:${radiusTop},${radiusBottom},${height},${segments}`, v, idx);
}

function buildCapsule(radius, height, segments) {
  const half = Math.max(0, height - 2 * radius) * 0.5;
  const halfRings = Math.max(4, Math.floor(segments / 4));
  const rings = [];
  for (let i = 0; i <= halfRings; i++) {
    const phi = (i / halfRings) * (Math.PI * 0.5);
    rings.push({ y: half + radius * Math.cos(phi), r: radius * Math.sin(phi), ny: Math.cos(phi), nr: Math.sin(phi) });
  }
  const bottomStart = half > 1e-6 ? 0 : 1;
  for (let i = bottomStart; i <= halfRings; i++) {
    const phi = Math.PI * 0.5 + (i / halfRings) * (Math.PI * 0.5);
    rings.push({ y: -half + radius * Math.cos(phi), r: radius * Math.sin(phi), ny: Math.cos(phi), nr: Math.sin(phi) });
  }
  const v = [], idx = [];
  const stride = segments + 1;
  const rowCount = rings.length;
  for (let iy = 0; iy < rowCount; iy++) {
    const ring = rings[iy];
    const vCoord = iy / (rowCount - 1);
    for (let ix = 0; ix <= segments; ix++) {
      const uCoord = ix / segments;
      const theta = uCoord * Math.PI * 2;
      const st = Math.sin(theta), ct = Math.cos(theta);
      pushVertex(v, ring.r * st, ring.y, ring.r * ct, ring.nr * st, ring.ny, ring.nr * ct, uCoord, vCoord);
    }
  }
  for (let iy = 0; iy < rowCount - 1; iy++) {
    for (let ix = 0; ix < segments; ix++) {
      const a = iy * stride + ix;
      const b = (iy + 1) * stride + ix;
      const c = (iy + 1) * stride + ix + 1;
      const d = iy * stride + ix + 1;
      if (iy !== 0) idx.push(a, b, d);
      if (iy !== rowCount - 2) idx.push(b, c, d);
    }
  }
  return finalizePrimitive(`capsule:${radius},${height},${segments}`, v, idx);
}

function buildCone(radius, height, segments) {
  const m = buildCylinder(0, radius, height, segments);
  m.key = `cone:${radius},${height},${segments}`;
  return m;
}

function buildGrid(width, depth, divisions) {
  const v = [], idx = [];
  const stride = divisions + 1;
  for (let iz = 0; iz <= divisions; iz++) {
    const tz = iz / divisions;
    const z = (tz - 0.5) * depth;
    for (let ix = 0; ix <= divisions; ix++) {
      const tx = ix / divisions;
      const x = (tx - 0.5) * width;
      pushVertex(v, x, 0, z, 0, 1, 0, tx, tz);
    }
  }
  for (let iz = 0; iz < divisions; iz++) {
    for (let ix = 0; ix < divisions; ix++) {
      const a = iz * stride + ix;
      const b = (iz + 1) * stride + ix;
      const c = (iz + 1) * stride + ix + 1;
      const d = iz * stride + ix + 1;
      idx.push(a, b, c, a, c, d);
    }
  }
  return finalizePrimitive(`grid:${width},${depth},${divisions}`, v, idx);
}

function buildRing(innerRadius, outerRadius, segments) {
  const v = [], idx = [];
  for (let ix = 0; ix <= segments; ix++) {
    const u = ix / segments;
    const theta = u * Math.PI * 2;
    const st = Math.sin(theta), ct = Math.cos(theta);
    pushVertex(v, innerRadius * st, 0, innerRadius * ct, 0, 1, 0, u, 0);
    pushVertex(v, outerRadius * st, 0, outerRadius * ct, 0, 1, 0, u, 1);
  }
  for (let ix = 0; ix < segments; ix++) {
    const a = ix * 2;
    const b = a + 1;
    const c = a + 3;
    const d = a + 2;
    idx.push(a, b, c, a, c, d);
  }
  return finalizePrimitive(`ring:${innerRadius},${outerRadius},${segments}`, v, idx);
}

function buildPolyhedron(key, rawVerts, faces, radius) {
  const pts = rawVerts.map(p => {
    const inv = radius / Math.hypot(p[0], p[1], p[2]);
    return [p[0] * inv, p[1] * inv, p[2] * inv];
  });
  const v = [], idx = [];
  for (const face of faces) {
    const p0 = pts[face[0]];
    let p1 = pts[face[1]];
    let p2 = pts[face[2]];
    let n = v3Cross(v3Sub(p1, p0), v3Sub(p2, p0));
    const centroid = [p0[0] + p1[0] + p2[0], p0[1] + p1[1] + p2[1], p0[2] + p1[2] + p2[2]];
    if (v3Dot(n, centroid) < 0) {
      const tmp = p1; p1 = p2; p2 = tmp;
      n = [-n[0], -n[1], -n[2]];
    }
    const nn = v3Norm(n);
    const base = v.length / STRIDE;
    pushVertex(v, p0[0], p0[1], p0[2], nn[0], nn[1], nn[2], 0, 0);
    pushVertex(v, p1[0], p1[1], p1[2], nn[0], nn[1], nn[2], 1, 0);
    pushVertex(v, p2[0], p2[1], p2[2], nn[0], nn[1], nn[2], 0.5, 1);
    idx.push(base, base + 1, base + 2);
  }
  return finalizePrimitive(key, v, idx);
}

function buildOctahedron(radius) {
  const verts = [
    [0, 1, 0], [0, -1, 0], [1, 0, 0], [-1, 0, 0], [0, 0, 1], [0, 0, -1],
  ];
  const faces = [
    [0, 4, 2], [0, 2, 5], [0, 5, 3], [0, 3, 4],
    [1, 2, 4], [1, 5, 2], [1, 3, 5], [1, 4, 3],
  ];
  return buildPolyhedron(`octahedron:${radius}`, verts, faces, radius);
}

function buildIcosahedron(radius) {
  const t = (1 + Math.sqrt(5)) * 0.5;
  const verts = [
    [-1, t, 0], [1, t, 0], [-1, -t, 0], [1, -t, 0],
    [0, -1, t], [0, 1, t], [0, -1, -t], [0, 1, -t],
    [t, 0, -1], [t, 0, 1], [-t, 0, -1], [-t, 0, 1],
  ];
  const faces = [
    [0, 11, 5], [0, 5, 1], [0, 1, 7], [0, 7, 10], [0, 10, 11],
    [1, 5, 9], [5, 11, 4], [11, 10, 2], [10, 7, 6], [7, 1, 8],
    [3, 9, 4], [3, 4, 2], [3, 2, 6], [3, 6, 8], [3, 8, 9],
    [4, 9, 5], [2, 4, 11], [6, 2, 10], [8, 6, 7], [9, 8, 1],
  ];
  return buildPolyhedron(`icosahedron:${radius}`, verts, faces, radius);
}

function buildTorus(majorRadius, minorRadius, majorSegments, minorSegments) {
  const v = [], idx = [];
  const stride = minorSegments + 1;
  for (let iu = 0; iu <= majorSegments; iu++) {
    const uCoord = iu / majorSegments;
    const u = uCoord * Math.PI * 2;
    const su = Math.sin(u), cu = Math.cos(u);
    for (let iv = 0; iv <= minorSegments; iv++) {
      const vCoord = iv / minorSegments;
      const angle = vCoord * Math.PI * 2;
      const sv = Math.sin(angle), cv = Math.cos(angle);
      const nx = cv * su;
      const ny = sv;
      const nz = cv * cu;
      const rr = majorRadius + minorRadius * cv;
      pushVertex(v, rr * su, minorRadius * sv, rr * cu, nx, ny, nz, uCoord, vCoord);
    }
  }
  for (let iu = 0; iu < majorSegments; iu++) {
    for (let iv = 0; iv < minorSegments; iv++) {
      const a = iu * stride + iv;
      const b = (iu + 1) * stride + iv;
      const c = (iu + 1) * stride + iv + 1;
      const d = iu * stride + iv + 1;
      idx.push(a, b, c, a, c, d);
    }
  }
  return finalizePrimitive(`torus:${majorRadius},${minorRadius},${majorSegments},${minorSegments}`, v, idx);
}

// ---------------------------------------------------------------------------
// Wave 6 Procedural Curve & Geometry Builders (matching src/curves.rs)
// ---------------------------------------------------------------------------

function gcdInt(a, b) {
  let x = Math.abs(Math.floor(a)) || 1;
  let y = Math.abs(Math.floor(b)) || 1;
  while (y !== 0) {
    const r = x % y;
    x = y;
    y = r;
  }
  return x;
}

function circleSinCos(index, segments) {
  if (index === 0 || index === segments) return [0, 1];
  const a = (index / segments) * Math.PI * 2;
  return [Math.sin(a), Math.cos(a)];
}

function rotateAxisAngle(v, axis, angle) {
  const c = Math.cos(angle), s = Math.sin(angle);
  const kdotv = v3Dot(axis, v);
  const kcrossv = v3Cross(axis, v);
  return [
    v[0] * c + kcrossv[0] * s + axis[0] * kdotv * (1 - c),
    v[1] * c + kcrossv[1] * s + axis[1] * kdotv * (1 - c),
    v[2] * c + kcrossv[2] * s + axis[2] * kdotv * (1 - c),
  ];
}

function initialNormalForTangent(t) {
  const cand = Math.abs(t[1]) < 0.9 ? [0, 1, 0] : [1, 0, 0];
  const d = v3Dot(cand, t);
  const p = [cand[0] - t[0] * d, cand[1] - t[1] * d, cand[2] - t[2] * d];
  const l = v3Len(p);
  return l > 1e-8 ? [p[0] / l, p[1] / l, p[2] / l] : [0, 0, 1];
}

function buildBishopFrames(positions, tangents, closed) {
  const count = positions.length;
  if (!count) return [];
  const frames = [];
  const t0 = v3Norm(tangents[0]);
  const n0 = initialNormalForTangent(t0);
  const b0 = v3Norm(v3Cross(t0, n0));
  frames.push({ position: positions[0], tangent: t0, normal: n0, binormal: b0 });

  for (let i = 1; i < count; i++) {
    const prev = frames[i - 1];
    const tCurr = v3Len(tangents[i]) > 1e-8 ? v3Norm(tangents[i]) : prev.tangent;
    const axis = v3Cross(prev.tangent, tCurr);
    const sinLen = v3Len(axis);
    let nTrans;
    if (sinLen > 1e-6) {
      const dot = Math.max(-1, Math.min(1, v3Dot(prev.tangent, tCurr)));
      const angle = Math.atan2(sinLen, dot);
      nTrans = rotateAxisAngle(prev.normal, [axis[0] / sinLen, axis[1] / sinLen, axis[2] / sinLen], angle);
    } else if (v3Dot(prev.tangent, tCurr) < 0) {
      nTrans = [-prev.normal[0], -prev.normal[1], -prev.normal[2]];
    } else {
      nTrans = prev.normal;
    }
    const nd = v3Dot(nTrans, tCurr);
    const proj = [nTrans[0] - tCurr[0] * nd, nTrans[1] - tCurr[1] * nd, nTrans[2] - tCurr[2] * nd];
    const nCurr = v3Len(proj) > 1e-8 ? v3Norm(proj) : initialNormalForTangent(tCurr);
    const bCurr = v3Norm(v3Cross(tCurr, nCurr));
    frames.push({ position: positions[i], tangent: tCurr, normal: nCurr, binormal: bCurr });
  }

  if (closed && count > 2) {
    const first = frames[0];
    const last = frames[count - 1];
    const cosErr = Math.max(-1, Math.min(1, v3Dot(first.normal, last.normal)));
    const sinErr = Math.max(-1, Math.min(1, v3Dot(first.normal, last.binormal)));
    const delta = Math.atan2(sinErr, cosErr);
    const denom = count - 1;
    for (let i = 1; i < count - 1; i++) {
      const ang = (delta * i) / denom;
      const s = Math.sin(ang), c = Math.cos(ang);
      const fr = frames[i];
      const nf = v3Norm([
        fr.normal[0] * c + fr.binormal[0] * s,
        fr.normal[1] * c + fr.binormal[1] * s,
        fr.normal[2] * c + fr.binormal[2] * s,
      ]);
      fr.normal = nf;
      fr.binormal = v3Norm(v3Cross(fr.tangent, nf));
    }
    frames[count - 1] = {
      position: first.position,
      tangent: first.tangent,
      normal: first.normal,
      binormal: first.binormal,
    };
  }
  return frames;
}

function evalCatmullRomDeriv(pts, closed, t, alpha = 0.5) {
  const n = pts.length;
  const segCount = closed ? n : n - 1;
  const normT = closed ? ((t % 1) + 1) % 1 : Math.max(0, Math.min(1, t));
  let seg, localU;
  if (!closed && normT >= 1) {
    seg = segCount - 1;
    localU = 1;
  } else {
    const sc = normT * segCount;
    seg = Math.min(segCount - 1, Math.floor(sc));
    localU = sc - seg;
  }
  let p0, p1, p2, p3;
  if (closed) {
    p0 = pts[(seg + n - 1) % n];
    p1 = pts[seg % n];
    p2 = pts[(seg + 1) % n];
    p3 = pts[(seg + 2) % n];
  } else {
    p1 = pts[seg];
    p2 = pts[seg + 1];
    p0 = seg === 0 ? [2 * p1[0] - p2[0], 2 * p1[1] - p2[1], 2 * p1[2] - p2[2]] : pts[seg - 1];
    p3 = seg + 2 >= n ? [2 * p2[0] - p1[0], 2 * p2[1] - p1[1], 2 * p2[2] - p1[2]] : pts[seg + 2];
  }
  const dt01 = Math.max(1e-5, Math.pow(v3Len(v3Sub(p1, p0)), alpha));
  const dt12 = Math.max(1e-5, Math.pow(v3Len(v3Sub(p2, p1)), alpha));
  const dt23 = Math.max(1e-5, Math.pow(v3Len(v3Sub(p3, p2)), alpha));
  const t0 = 0, t1 = dt01, t2 = t1 + dt12, t3 = t2 + dt23;
  const param = t1 + localU * dt12;
  const mix = (a, b, wa, wb, inv) => [
    (wa * a[0] + wb * b[0]) * inv,
    (wa * a[1] + wb * b[1]) * inv,
    (wa * a[2] + wb * b[2]) * inv,
  ];
  const a1 = mix(p0, p1, t1 - param, param - t0, 1 / dt01);
  const a2 = mix(p1, p2, t2 - param, param - t1, 1 / dt12);
  const a3 = mix(p2, p3, t3 - param, param - t2, 1 / dt23);
  const da1 = v3Scale(v3Sub(p1, p0), 1 / dt01);
  const da2 = v3Scale(v3Sub(p2, p1), 1 / dt12);
  const da3 = v3Scale(v3Sub(p3, p2), 1 / dt23);
  const dt02 = t2 - t0, dt13 = t3 - t1;
  const b1 = mix(a1, a2, t2 - param, param - t0, 1 / dt02);
  const b2 = mix(a2, a3, t3 - param, param - t1, 1 / dt13);
  const db1 = [
    ((a2[0] - a1[0]) + (t2 - param) * da1[0] + (param - t0) * da2[0]) / dt02,
    ((a2[1] - a1[1]) + (t2 - param) * da1[1] + (param - t0) * da2[1]) / dt02,
    ((a2[2] - a1[2]) + (t2 - param) * da1[2] + (param - t0) * da2[2]) / dt02,
  ];
  const db2 = [
    ((a3[0] - a2[0]) + (t3 - param) * da2[0] + (param - t1) * da3[0]) / dt13,
    ((a3[1] - a2[1]) + (t3 - param) * da2[1] + (param - t1) * da3[1]) / dt13,
    ((a3[2] - a2[2]) + (t3 - param) * da2[2] + (param - t1) * da3[2]) / dt13,
  ];
  const pos = mix(b1, b2, t2 - param, param - t1, 1 / dt12);
  const deriv = [
    ((b2[0] - b1[0]) + (t2 - param) * db1[0] + (param - t1) * db2[0]) / dt12,
    ((b2[1] - b1[1]) + (t2 - param) * db1[1] + (param - t1) * db2[1]) / dt12,
    ((b2[2] - b1[2]) + (t2 - param) * db1[2] + (param - t1) * db2[2]) / dt12,
  ];
  const tangent = v3Len(deriv) > 1e-6 ? v3Norm(deriv) : v3Norm(v3Sub(p2, p1));
  return { pos, tangent };
}

function sweepTubeFrames(frames, radius, radialSegs, closed, key) {
  const ringCount = frames.length;
  const ringStride = radialSegs + 1;
  const v = [], idx = [];
  const invRings = 1 / Math.max(1, ringCount - 1);
  const invRad = 1 / radialSegs;

  for (let i = 0; i < ringCount; i++) {
    const fr = frames[i];
    const u = i * invRings;
    for (let j = 0; j <= radialSegs; j++) {
      const vv = j * invRad;
      const [sp, cp] = circleSinCos(j, radialSegs);
      const outDir = v3Norm([
        fr.normal[0] * cp + fr.binormal[0] * sp,
        fr.normal[1] * cp + fr.binormal[1] * sp,
        fr.normal[2] * cp + fr.binormal[2] * sp,
      ]);
      pushVertex(
        v,
        fr.position[0] + outDir[0] * radius,
        fr.position[1] + outDir[1] * radius,
        fr.position[2] + outDir[2] * radius,
        outDir[0], outDir[1], outDir[2],
        u, vv,
      );
    }
  }
  for (let i = 0; i < ringCount - 1; i++) {
    const r0 = i * ringStride;
    const r1 = (i + 1) * ringStride;
    for (let j = 0; j < radialSegs; j++) {
      const a = r0 + j, b = r1 + j, c = r1 + j + 1, d = r0 + j + 1;
      idx.push(a, d, c, a, c, b);
    }
  }
  if (!closed && ringCount >= 2) {
    const pushCap = (fr, isEnd) => {
      const n = isEnd ? fr.tangent : [-fr.tangent[0], -fr.tangent[1], -fr.tangent[2]];
      const center = v.length / STRIDE;
      pushVertex(v, fr.position[0], fr.position[1], fr.position[2], n[0], n[1], n[2], 0.5, 0.5);
      const rim = v.length / STRIDE;
      for (let j = 0; j <= radialSegs; j++) {
        const [sp, cp] = circleSinCos(j, radialSegs);
        const ox = (fr.normal[0] * cp + fr.binormal[0] * sp) * radius;
        const oy = (fr.normal[1] * cp + fr.binormal[1] * sp) * radius;
        const oz = (fr.normal[2] * cp + fr.binormal[2] * sp) * radius;
        pushVertex(v, fr.position[0] + ox, fr.position[1] + oy, fr.position[2] + oz, n[0], n[1], n[2], 0.5 + 0.5 * cp, 0.5 + 0.5 * sp);
      }
      for (let j = 0; j < radialSegs; j++) {
        if (isEnd) idx.push(center, rim + j, rim + j + 1);
        else idx.push(center, rim + j + 1, rim + j);
      }
    };
    pushCap(frames[0], false);
    pushCap(frames[ringCount - 1], true);
  }
  return finalizePrimitive(key, v, idx);
}

function buildRoundedBox(w, h, d, radius, segments) {
  const hx = w * 0.5, hy = h * 0.5, hz = d * 0.5;
  const minHalf = Math.min(hx, hy, hz);
  const maxHalf = Math.max(hx, hy, hz);
  if (!isFiniteNum(radius) || radius <= 1e-5) {
    const b = buildBox(w, h, d);
    b.key = `roundedBox:${w},${h},${d},0,${segments}`;
    return b;
  }
  const r = Math.min(radius, minHalf);
  const segs = Math.max(1, Math.min(64, segments));
  const mergeEps = Math.max(1e-4, maxHalf * 1e-4);
  const inner = [hx - r, hy - r, hz - r].map(val => (val <= mergeEps ? 0 : val));
  const outer = [inner[0] + r, inner[1] + r, inner[2] + r];

  const buildStops = (innerHalf) => {
    const collapsed = innerHalf <= mergeEps;
    const stops = [];
    for (let i = 0; i < segs; i++) {
      const frac = (segs - i) / segs;
      stops.push({ core: collapsed ? 0 : -innerHalf, cube: -Math.tan(frac * Math.PI * 0.25) });
    }
    if (collapsed) {
      stops.push({ core: 0, cube: 0 });
    } else {
      stops.push({ core: -innerHalf, cube: 0 });
      stops.push({ core: innerHalf, cube: 0 });
    }
    for (let i = 1; i <= segs; i++) {
      const frac = i / segs;
      stops.push({ core: collapsed ? 0 : innerHalf, cube: Math.tan(frac * Math.PI * 0.25) });
    }
    return stops;
  };
  const stops = [buildStops(inner[0]), buildStops(inner[1]), buildStops(inner[2])];
  const faces = [
    { ra: 0, rr: false, ua: 1, ur: false, oa: 2, os: 1 },
    { ra: 0, rr: true,  ua: 1, ur: false, oa: 2, os: -1 },
    { ra: 2, rr: true,  ua: 1, ur: false, oa: 0, os: 1 },
    { ra: 2, rr: false, ua: 1, ur: false, oa: 0, os: -1 },
    { ra: 0, rr: false, ua: 2, ur: true,  oa: 1, os: 1 },
    { ra: 0, rr: false, ua: 2, ur: false, oa: 1, os: -1 },
  ];
  const v = [], idx = [];
  for (const f of faces) {
    const uStops = stops[f.ra], vStops = stops[f.ua];
    const cols = uStops.length, rows = vStops.length;
    const outCore = f.os * inner[f.oa];
    const outCube = f.os;
    const invR = 0.5 / Math.max(outer[f.ra], 1e-4);
    const invU = 0.5 / Math.max(outer[f.ua], 1e-4);
    const uSign = f.rr ? -1 : 1;
    const vSign = f.ur ? -1 : 1;
    const base = v.length / STRIDE;
    for (let row = 0; row < rows; row++) {
      const sv = f.ur ? vStops[rows - 1 - row] : vStops[row];
      for (let col = 0; col < cols; col++) {
        const su = f.rr ? uStops[cols - 1 - col] : uStops[col];
        const core = [0, 0, 0];
        const cube = [0, 0, 0];
        core[f.ra] = su.core; core[f.ua] = sv.core; core[f.oa] = outCore;
        cube[f.ra] = su.cube; cube[f.ua] = sv.cube; cube[f.oa] = outCube;
        const n = v3Norm(cube);
        const pos = [core[0] + n[0] * r, core[1] + n[1] * r, core[2] + n[2] * r];
        const uvU = 0.5 + pos[f.ra] * uSign * invR;
        const uvV = 0.5 - pos[f.ua] * vSign * invU;
        pushVertex(v, pos[0], pos[1], pos[2], n[0], n[1], n[2], uvU, uvV);
      }
    }
    for (let row = 0; row < rows - 1; row++) {
      const r0 = base + row * cols;
      const r1 = r0 + cols;
      for (let col = 0; col < cols - 1; col++) {
        idx.push(r0 + col, r0 + col + 1, r1 + col + 1, r0 + col, r1 + col + 1, r1 + col);
      }
    }
  }
  return finalizePrimitive(`roundedBox:${w},${h},${d},${r},${segs}`, v, idx);
}

function buildTorusKnot(p, q, radius, tube, tubularSegments, radialSegments) {
  const div = gcdInt(p, q);
  const pf = Math.max(1, Math.floor(p / div));
  const qf = Math.max(1, Math.floor(q / div));
  const tubSegs = Math.max(8, Math.min(512, tubularSegments));
  const radSegs = Math.max(3, Math.min(128, radialSegments));
  const positions = [], tangents = [];
  for (let i = 0; i <= tubSegs; i++) {
    const u = i === tubSegs ? 0 : (i / tubSegs) * Math.PI * 2;
    const sp = Math.sin(pf * u), cp = Math.cos(pf * u);
    const sq = Math.sin(qf * u), cq = Math.cos(qf * u);
    const cs = 0.5 * (2 + cq);
    const dcs = -0.5 * qf * sq;
    positions.push([radius * cs * cp, radius * 0.5 * sq, radius * cs * sp]);
    tangents.push(v3Norm([
      radius * (dcs * cp - cs * pf * sp),
      radius * 0.5 * qf * cq,
      radius * (dcs * sp + cs * pf * cp),
    ]));
  }
  const frames = buildBishopFrames(positions, tangents, true);
  return sweepTubeFrames(frames, tube, radSegs, true, `torusKnot:${pf},${qf},${radius},${tube},${tubSegs},${radSegs}`);
}

function buildTube(points, radius, tubularSegments, radialSegments, closed) {
  const cleaned = [];
  for (const pt of points) {
    if (!cleaned.length || v3Len(v3Sub(pt, cleaned[cleaned.length - 1])) > 1e-6) {
      cleaned.push([pt[0], pt[1], pt[2]]);
    }
  }
  if (closed && cleaned.length > 1 && v3Len(v3Sub(cleaned[0], cleaned[cleaned.length - 1])) <= 1e-6) {
    cleaned.pop();
  }
  const minPts = closed ? 3 : 2;
  if (cleaned.length < minPts) {
    fail('INVALID_SHAPE', `tube requires at least ${minPts} distinct 3D points.`, 'shape.points');
  }
  const tubSegs = Math.max(closed ? 3 : 2, Math.min(512, tubularSegments));
  const radSegs = Math.max(3, Math.min(128, radialSegments));
  const positions = [], tangents = [];
  for (let i = 0; i <= tubSegs; i++) {
    const t = i === tubSegs ? 1 : i / tubSegs;
    const { pos, tangent } = evalCatmullRomDeriv(cleaned, closed, t, 0.5);
    positions.push(pos);
    tangents.push(tangent);
  }
  if (closed && positions.length > 1) {
    positions[tubSegs] = positions[0];
    tangents[tubSegs] = tangents[0];
  }
  const frames = buildBishopFrames(positions, tangents, closed);
  const key = `tube:${cleaned.map(p => p.join(',')).join('|')}:${radius}:${tubSegs}:${radSegs}:${closed ? 1 : 0}`;
  return sweepTubeFrames(frames, radius, radSegs, closed, key);
}

function buildLathe(profileRz, segments) {
  const cleaned = [];
  for (const pt of profileRz) {
    const rawR = pt[0], y = pt[1];
    if (rawR < -1e-6) fail('INVALID_SHAPE', 'lathe profile radii must be >= 0.', 'shape.points');
    const r = rawR <= 1e-6 ? 0 : rawR;
    if (!cleaned.length || Math.hypot(r - cleaned[cleaned.length - 1][0], y - cleaned[cleaned.length - 1][1]) > 1e-6) {
      cleaned.push([r, y]);
    }
  }
  if (cleaned.length < 2 || cleaned.every(p => p[0] <= 1e-6)) {
    fail('INVALID_SHAPE', 'lathe profile requires >= 2 distinct points with at least one positive radius.', 'shape.points');
  }
  let volScore = 0;
  for (let i = 0; i < cleaned.length - 1; i++) {
    const [ra, ya] = cleaned[i], [rb, yb] = cleaned[i + 1];
    volScore += (ya - yb) * (ra * ra + ra * rb + rb * rb);
  }
  if (Math.abs(volScore) > 1e-12 ? volScore < 0 : cleaned[cleaned.length - 1][0] < cleaned[0][0]) {
    cleaned.reverse();
  }
  const segCount = cleaned.length - 1;
  const arcV = [0];
  let totalLen = 0;
  for (let i = 0; i < segCount; i++) {
    totalLen += Math.hypot(cleaned[i + 1][0] - cleaned[i][0], cleaned[i + 1][1] - cleaned[i][1]);
    arcV.push(totalLen);
  }
  const invLen = totalLen > 1e-12 ? 1 / totalLen : 1;
  for (let i = 0; i < arcV.length; i++) arcV[i] *= invLen;

  const segNormals = [];
  for (let i = 0; i < segCount; i++) {
    const dr = cleaned[i + 1][0] - cleaned[i][0];
    const dy = cleaned[i + 1][1] - cleaned[i][1];
    const len = Math.hypot(dr, dy);
    segNormals.push(len > 1e-12 ? [-dy / len, dr / len] : [1, 0]);
  }
  const isLoop = cleaned.length >= 4 && cleaned[0][0] > 1e-6 &&
    Math.hypot(cleaned[0][0] - cleaned[segCount][0], cleaned[0][1] - cleaned[segCount][1]) <= 1e-5;
  const avgN = (a, b) => {
    const x = a[0] + b[0], y = a[1] + b[1];
    const l = Math.hypot(x, y);
    return l > 1e-12 ? [x / l, y / l] : a;
  };
  const bands = [];
  for (let k = 0; k < segCount; k++) {
    const sp = cleaned[k][0] <= 1e-6, ep = cleaned[k + 1][0] <= 1e-6;
    if (sp && ep) continue;
    const nc = segNormals[k];
    let ns = nc;
    if (sp) ns = [0, 1];
    else if (k > 0 && nc[0] * segNormals[k - 1][0] + nc[1] * segNormals[k - 1][1] >= 0.5) ns = avgN(nc, segNormals[k - 1]);
    else if (k === 0 && isLoop && nc[0] * segNormals[segCount - 1][0] + nc[1] * segNormals[segCount - 1][1] >= 0.5) ns = avgN(nc, segNormals[segCount - 1]);
    let ne = nc;
    if (ep) ne = [0, -1];
    else if (k + 1 < segCount && nc[0] * segNormals[k + 1][0] + nc[1] * segNormals[k + 1][1] >= 0.5) ne = avgN(nc, segNormals[k + 1]);
    else if (k + 1 === segCount && isLoop && nc[0] * segNormals[0][0] + nc[1] * segNormals[0][1] >= 0.5) ne = avgN(nc, segNormals[0]);
    bands.push([
      { radius: cleaned[k][0], y: cleaned[k][1], nr: ns[0], ny: ns[1], v: arcV[k], pole: sp },
      { radius: cleaned[k + 1][0], y: cleaned[k + 1][1], nr: ne[0], ny: ne[1], v: arcV[k + 1], pole: ep },
    ]);
  }
  const segs = Math.max(3, Math.min(256, segments));
  const v = [], idx = [];
  const pushRing = (ring) => {
    const start = v.length / STRIDE;
    if (ring.pole) {
      for (let s = 0; s < segs; s++) {
        pushVertex(v, 0, ring.y, 0, 0, ring.ny, 0, (s + 0.5) / segs, ring.v);
      }
    } else {
      for (let s = 0; s <= segs; s++) {
        const [st, ct] = circleSinCos(s, segs);
        const n = v3Norm([ring.nr * st, ring.ny, ring.nr * ct]);
        pushVertex(v, ring.radius * st, ring.y, ring.radius * ct, n[0], n[1], n[2], s / segs, ring.v);
      }
    }
    return start;
  };
  for (const [top, bot] of bands) {
    const ts = pushRing(top), bs = pushRing(bot);
    if (top.pole && !bot.pole) {
      for (let s = 0; s < segs; s++) idx.push(ts + s, bs + s, bs + s + 1);
    } else if (!top.pole && bot.pole) {
      for (let s = 0; s < segs; s++) idx.push(ts + s, bs + s, ts + s + 1);
    } else if (!top.pole && !bot.pole) {
      for (let s = 0; s < segs; s++) idx.push(ts + s, bs + s, bs + s + 1, ts + s, bs + s + 1, ts + s + 1);
    }
  }
  const key = `lathe:${cleaned.map(p => p.join(',')).join('|')}:${segs}`;
  return finalizePrimitive(key, v, idx);
}

function buildExtrude(points2d, depth, bevelSize, bevelSegments) {
  const cross2 = (ax, ay, bx, by) => ax * by - ay * bx;
  const raw = [];
  for (const p of points2d) {
    if (!raw.length || Math.hypot(p[0] - raw[raw.length - 1][0], p[1] - raw[raw.length - 1][1]) > 1e-6) {
      raw.push([p[0], p[1]]);
    }
  }
  if (raw.length > 1 && Math.hypot(raw[0][0] - raw[raw.length - 1][0], raw[0][1] - raw[raw.length - 1][1]) <= 1e-6) {
    raw.pop();
  }
  const poly = [];
  for (let i = 0; i < raw.length; i++) {
    const prev = raw[(i + raw.length - 1) % raw.length];
    const curr = raw[i];
    const next = raw[(i + 1) % raw.length];
    const dpx = prev[0] - curr[0], dpy = prev[1] - curr[1];
    const dnx = next[0] - curr[0], dny = next[1] - curr[1];
    const lp = Math.hypot(dpx, dpy), ln = Math.hypot(dnx, dny);
    if (lp > 1e-8 && ln > 1e-8) {
      const ux = dpx / lp, uy = dpy / lp, vx = dnx / ln, vy = dny / ln;
      if (Math.abs(cross2(ux, uy, vx, vy)) <= 1e-6 && ux * vx + uy * vy < -0.99) continue;
    }
    poly.push(curr);
  }
  if (poly.length < 3) fail('INVALID_SHAPE', 'extrude polygon requires at least 3 non-collinear 2D points.', 'shape.points');
  const signedArea2 = (pts) => {
    let s = 0;
    for (let i = 0; i < pts.length; i++) {
      const a = pts[i], b = pts[(i + 1) % pts.length];
      s += a[0] * b[1] - b[0] * a[1];
    }
    return s;
  };
  let area2 = signedArea2(poly);
  if (Math.abs(area2) <= 1e-10) fail('INVALID_SHAPE', 'extrude polygon has zero area.', 'shape.points');
  if (area2 < 0) poly.reverse();

  const segIntersect = (a0, a1, b0, b1) => {
    const dax = a1[0] - a0[0], day = a1[1] - a0[1];
    const dbx = b1[0] - b0[0], dby = b1[1] - b0[1];
    const den = cross2(dax, day, dbx, dby);
    if (Math.abs(den) <= 1e-12) return false;
    const dx = b0[0] - a0[0], dy = b0[1] - a0[1];
    const ta = cross2(dx, dy, dbx, dby) / den;
    const tb = cross2(dx, dy, dax, day) / den;
    return ta >= 0 && ta <= 1 && tb >= 0 && tb <= 1;
  };
  const isSimpleCcw = (pts) => {
    const n = pts.length;
    if (n < 3 || signedArea2(pts) <= 1e-8) return false;
    for (let i = 0; i < n; i++) {
      const a = pts[i], b = pts[(i + 1) % n];
      if (Math.hypot(b[0] - a[0], b[1] - a[1]) <= 1e-5) return false;
      for (let j = i + 2; j < n; j++) {
        if (i === 0 && j === n - 1) continue;
        if (segIntersect(a, b, pts[j], pts[(j + 1) % n])) return false;
      }
    }
    return true;
  };
  if (!isSimpleCcw(poly)) fail('INVALID_SHAPE', 'extrude polygon must be simple (non-self-intersecting).', 'shape.points');

  let minX = Infinity, minY = Infinity, maxX = -Infinity, maxY = -Infinity;
  for (const p of poly) {
    if (p[0] < minX) minX = p[0]; if (p[0] > maxX) maxX = p[0];
    if (p[1] < minY) minY = p[1]; if (p[1] > maxY) maxY = p[1];
  }
  const spanX = Math.max(1e-4, maxX - minX);
  const spanY = Math.max(1e-4, maxY - minY);
  const halfZ = depth * 0.5;
  const n = poly.length;
  const miters = [];
  for (let i = 0; i < n; i++) {
    const prev = poly[(i + n - 1) % n], curr = poly[i], next = poly[(i + 1) % n];
    const ep = [curr[0] - prev[0], curr[1] - prev[1]];
    const en = [next[0] - curr[0], next[1] - curr[1]];
    const lp = Math.hypot(ep[0], ep[1]) || 1, ln = Math.hypot(en[0], en[1]) || 1;
    const np = [-ep[1] / lp, ep[0] / lp];
    const nn = [-en[1] / ln, en[0] / ln];
    const den = 1 + np[0] * nn[0] + np[1] * nn[1];
    let mx, my;
    if (den > 1e-4) { mx = (np[0] + nn[0]) / den; my = (np[1] + nn[1]) / den; }
    else {
      const sl = Math.hypot(np[0] + nn[0], np[1] + nn[1]);
      mx = sl > 1e-6 ? (np[0] + nn[0]) / sl : np[0];
      my = sl > 1e-6 ? (np[1] + nn[1]) / sl : np[1];
    }
    const ml = Math.hypot(mx, my);
    if (ml > 4) { mx *= 4 / ml; my *= 4 / ml; }
    miters.push([mx, my]);
  }
  const minStep = Math.max(2e-5, Math.max(spanX, spanY, depth) * 2e-5);
  const reqSegs = bevelSize > minStep && bevelSegments > 0 ? Math.min(32, bevelSegments) : 0;
  let effInset = 0;
  if (reqSegs > 0) {
    let lim = bevelSize;
    for (let i = 0; i < n; i++) {
      const nxt = (i + 1) % n;
      const ex = poly[nxt][0] - poly[i][0], ey = poly[nxt][1] - poly[i][1];
      const el = Math.hypot(ex, ey);
      if (el <= 1e-6) { lim = 0; break; }
      const sr = -((miters[nxt][0] - miters[i][0]) * (ex / el) + (miters[nxt][1] - miters[i][1]) * (ey / el));
      if (sr > 1e-6) lim = Math.min(lim, (0.45 * el) / sr);
    }
    let ins = lim;
    for (let iter = 0; iter < 16; iter++) {
      if (ins <= minStep) { ins = 0; break; }
      const cand = poly.map((p, i) => [p[0] + miters[i][0] * ins, p[1] + miters[i][1] * ins]);
      if (isSimpleCcw(cand)) { effInset = ins; break; }
      ins *= 0.5;
    }
  }
  const bevelZ = Math.min(effInset, halfZ * 0.45);
  const activeSegs = (effInset > minStep && bevelZ > minStep) ? Math.min(reqSegs, Math.max(1, Math.floor(Math.min(effInset, bevelZ) / minStep))) : 0;
  const finalInset = activeSegs > 0 ? effInset : 0;
  const capPoly = poly.map((p, i) => [p[0] + miters[i][0] * finalInset, p[1] + miters[i][1] * finalInset]);

  // Quality-weighted ear-clipping triangulation
  const rem = capPoly.map((_, i) => i);
  const capTris = [];
  const ptInTri = (p, a, b, c) => {
    const e = -1e-9;
    return cross2(b[0] - a[0], b[1] - a[1], p[0] - a[0], p[1] - a[1]) >= e &&
           cross2(c[0] - b[0], c[1] - b[1], p[0] - b[0], p[1] - b[1]) >= e &&
           cross2(a[0] - c[0], a[1] - c[1], p[0] - c[0], p[1] - c[1]) >= e;
  };
  while (rem.length > 3) {
    const m = rem.length;
    let bestPos = -1, bestQ = -1;
    for (let i = 0; i < m; i++) {
      const iPrev = rem[(i + m - 1) % m], iCurr = rem[i], iNext = rem[(i + 1) % m];
      const pa = capPoly[iPrev], pb = capPoly[iCurr], pc = capPoly[iNext];
      const a2 = cross2(pb[0] - pa[0], pb[1] - pa[1], pc[0] - pa[0], pc[1] - pa[1]);
      if (a2 <= 1e-10) continue;
      let blocked = false;
      for (let k = 0; k < m; k++) {
        if (k === (i + m - 1) % m || k === i || k === (i + 1) % m) continue;
        if (ptInTri(capPoly[rem[k]], pa, pb, pc)) { blocked = true; break; }
      }
      if (!blocked) {
        const per2 = Math.pow(pb[0] - pa[0], 2) + Math.pow(pb[1] - pa[1], 2) +
                     Math.pow(pc[0] - pb[0], 2) + Math.pow(pc[1] - pb[1], 2) +
                     Math.pow(pa[0] - pc[0], 2) + Math.pow(pa[1] - pc[1], 2);
        const q = a2 / Math.max(1e-12, per2);
        if (q > bestQ) { bestQ = q; bestPos = i; }
      }
    }
    if (bestPos === -1) fail('INVALID_SHAPE', 'extrude polygon triangulation failed.', 'shape.points');
    capTris.push([rem[(bestPos + m - 1) % m], rem[bestPos], rem[(bestPos + 1) % m]]);
    rem.splice(bestPos, 1);
  }
  if (rem.length === 3) capTris.push([rem[0], rem[1], rem[2]]);

  const rings = [];
  if (activeSegs === 0) {
    rings.push({ inset: 0, z: -halfZ, nOut: 1, nZ: 0, v: 0 });
    rings.push({ inset: 0, z: halfZ, nOut: 1, nZ: 0, v: 1 });
  } else {
    const flatHalfZ = halfZ - bevelZ;
    for (let k = 0; k <= activeSegs; k++) {
      const phi = (k / activeSegs) * Math.PI * 0.5;
      const sp = Math.sin(phi), cp = Math.cos(phi);
      const nl = Math.hypot(bevelZ * sp, -finalInset * cp) || 1;
      const z = -flatHalfZ - bevelZ * cp;
      rings.push({ inset: finalInset * (1 - sp), z, nOut: (bevelZ * sp) / nl, nZ: (-finalInset * cp) / nl, v: (z + halfZ) / depth });
    }
    for (let k = 0; k <= activeSegs; k++) {
      const phi = (k / activeSegs) * Math.PI * 0.5;
      const sp = Math.sin(phi), cp = Math.cos(phi);
      const nl = Math.hypot(bevelZ * cp, finalInset * sp) || 1;
      const z = flatHalfZ + bevelZ * sp;
      rings.push({ inset: finalInset * (1 - cp), z, nOut: (bevelZ * cp) / nl, nZ: (finalInset * sp) / nl, v: (z + halfZ) / depth });
    }
  }
  const flatChamfer = activeSegs <= 1;
  const v = [], idx = [];
  let totalPerim = 0;
  for (let i = 0; i < n; i++) {
    const p0 = poly[i], p1 = poly[(i + 1) % n];
    totalPerim += Math.hypot(p1[0] - p0[0], p1[1] - p0[1]);
  }
  const invPerim = totalPerim > 1e-12 ? 1 / totalPerim : 1;
  let uAcc = 0;
  for (let i = 0; i < n; i++) {
    const nxt = (i + 1) % n;
    const p0 = poly[i], p1 = poly[nxt];
    const el = Math.hypot(p1[0] - p0[0], p1[1] - p0[1]);
    const u0 = uAcc * invPerim;
    uAcc += el;
    const u1 = uAcc * invPerim;
    const ex = (p1[0] - p0[0]) / Math.max(1e-12, el), ey = (p1[1] - p0[1]) / Math.max(1e-12, el);
    const out2 = [ey, -ex];
    if (flatChamfer) {
      for (let r = 0; r < rings.length - 1; r++) {
        const r0 = rings[r], r1 = rings[r + 1];
        const pa = [p0[0] + miters[i][0] * r0.inset, p0[1] + miters[i][1] * r0.inset, r0.z];
        const pb = [p1[0] + miters[nxt][0] * r0.inset, p1[1] + miters[nxt][1] * r0.inset, r0.z];
        const pc = [p1[0] + miters[nxt][0] * r1.inset, p1[1] + miters[nxt][1] * r1.inset, r1.z];
        const pd = [p0[0] + miters[i][0] * r1.inset, p0[1] + miters[i][1] * r1.inset, r1.z];
        const fn = v3Cross(v3Sub(pb, pa), v3Sub(pc, pa));
        const nn = v3Len(fn) > 1e-8 ? v3Norm(fn) : [out2[0], out2[1], 0];
        const base = v.length / STRIDE;
        pushVertex(v, pa[0], pa[1], pa[2], nn[0], nn[1], nn[2], u0, r0.v);
        pushVertex(v, pb[0], pb[1], pb[2], nn[0], nn[1], nn[2], u1, r0.v);
        pushVertex(v, pc[0], pc[1], pc[2], nn[0], nn[1], nn[2], u1, r1.v);
        pushVertex(v, pd[0], pd[1], pd[2], nn[0], nn[1], nn[2], u0, r1.v);
        idx.push(base, base + 1, base + 2, base, base + 2, base + 3);
      }
    } else {
      const base = v.length / STRIDE;
      for (const rg of rings) {
        const q0 = [p0[0] + miters[i][0] * rg.inset, p0[1] + miters[i][1] * rg.inset];
        const q1 = [p1[0] + miters[nxt][0] * rg.inset, p1[1] + miters[nxt][1] * rg.inset];
        const nn = v3Norm([out2[0] * rg.nOut, out2[1] * rg.nOut, rg.nZ]);
        pushVertex(v, q0[0], q0[1], rg.z, nn[0], nn[1], nn[2], u0, rg.v);
        pushVertex(v, q1[0], q1[1], rg.z, nn[0], nn[1], nn[2], u1, rg.v);
      }
      for (let r = 0; r < rings.length - 1; r++) {
        const va = base + r * 2;
        idx.push(va, va + 1, va + 3, va, va + 3, va + 2);
      }
    }
  }
  const frontBase = v.length / STRIDE;
  for (const p of capPoly) {
    pushVertex(v, p[0], p[1], halfZ, 0, 0, 1, (p[0] - minX) / spanX, 1 - (p[1] - minY) / spanY);
  }
  for (const [i0, i1, i2] of capTris) idx.push(frontBase + i0, frontBase + i1, frontBase + i2);
  const backBase = v.length / STRIDE;
  for (const p of capPoly) {
    pushVertex(v, p[0], p[1], -halfZ, 0, 0, -1, 1 - (p[0] - minX) / spanX, 1 - (p[1] - minY) / spanY);
  }
  for (const [i0, i1, i2] of capTris) idx.push(backBase + i0, backBase + i2, backBase + i1);
  const key = `extrude:${poly.map(p => p.join(',')).join('|')}:${depth}:${finalInset}:${activeSegs}`;
  return finalizePrimitive(key, v, idx);
}

const TERRAIN_GRAD_LUT = [
  [1, 0], [0.9238795, 0.38268343], [0.70710677, 0.70710677], [0.38268343, 0.9238795],
  [0, 1], [-0.38268343, 0.9238795], [-0.70710677, 0.70710677], [-0.9238795, 0.38268343],
  [-1, 0], [-0.9238795, -0.38268343], [-0.70710677, -0.70710677], [-0.38268343, -0.9238795],
  [0, -1], [0.38268343, -0.9238795], [0.70710677, -0.70710677], [0.9238795, -0.38268343],
];

function hash2dU32(ix, iz, seed) {
  let h = (Math.imul(ix | 0, 374761393) ^ Math.imul(iz | 0, 668265263) ^ Math.imul(seed | 0, 1442695041)) >>> 0;
  h = Math.imul(h ^ (h >>> 13), 1274126177) >>> 0;
  return (h ^ (h >>> 16)) >>> 0;
}

function buildTerrain(size, divisions, heightScale, seed, octaves) {
  const extent = Math.max(1e-4, size);
  const half = extent * 0.5;
  const divs = Math.max(1, Math.min(256, divisions));
  const hScale = Math.max(0, heightScale);
  const oct = Math.max(1, Math.min(10, octaves));
  const baseFreq = 3.0;
  const domainScale = baseFreq / extent;
  const stride = divs + 1;

  const gradNoise = (x, z, octSeed) => {
    const xf = Math.floor(x), zf = Math.floor(z);
    const fx = x - xf, fz = z - zf;
    const u = fx * fx * fx * (fx * (fx * 6 - 15) + 10);
    const du = 30 * fx * fx * (fx - 1) * (fx - 1);
    const v = fz * fz * fz * (fz * (fz * 6 - 15) + 10);
    const dv = 30 * fz * fz * (fz - 1) * (fz - 1);
    const g00 = TERRAIN_GRAD_LUT[hash2dU32(xf, zf, octSeed) & 15];
    const g10 = TERRAIN_GRAD_LUT[hash2dU32(xf + 1, zf, octSeed) & 15];
    const g01 = TERRAIN_GRAD_LUT[hash2dU32(xf, zf + 1, octSeed) & 15];
    const g11 = TERRAIN_GRAD_LUT[hash2dU32(xf + 1, zf + 1, octSeed) & 15];
    const n00 = g00[0] * fx + g00[1] * fz;
    const n10 = g10[0] * (fx - 1) + g10[1] * fz;
    const n01 = g01[0] * fx + g01[1] * (fz - 1);
    const n11 = g11[0] * (fx - 1) + g11[1] * (fz - 1);
    const k1 = n10 - n00, k2 = n01 - n00, k3 = n00 - n10 - n01 + n11;
    const val = n00 + k1 * u + k2 * v + k3 * u * v;
    const gx = g00[0] + (g10[0] - g00[0]) * u + (g01[0] - g00[0]) * v + (g00[0] - g10[0] - g01[0] + g11[0]) * u * v;
    const gz = g00[1] + (g10[1] - g00[1]) * u + (g01[1] - g00[1]) * v + (g00[1] - g10[1] - g01[1] + g11[1]) * u * v;
    return [val, gx + du * (k1 + k3 * v), gz + dv * (k2 + k3 * u)];
  };

  const lerpRgb = (a, b, t) => {
    const s = Math.max(0, Math.min(1, t));
    return [a[0] + (b[0] - a[0]) * s, a[1] + (b[1] - a[1]) * s, a[2] + (b[2] - a[2]) * s];
  };
  const valley = [0.06, 0.22, 0.05], meadow = [0.15, 0.34, 0.09], rock = [0.3, 0.29, 0.27], snow = [0.88, 0.91, 0.96];

  const v = [], idx = [];
  for (let row = 0; row <= divs; row++) {
    const uvV = row / divs;
    const wz = -half + uvV * extent;
    const nz = uvV * baseFreq;
    for (let col = 0; col <= divs; col++) {
      const uvU = col / divs;
      const wx = -half + uvU * extent;
      const nx = uvU * baseFreq;
      let sum = 0, se = 0, ss = 0, amp = 1, freq = 1, ampSum = 0;
      for (let o = 0; o < oct; o++) {
        const os = (seed ^ Math.imul(o + 1, 2654435761)) >>> 0;
        const [nv, de, ds] = gradNoise(nx * freq, nz * freq, os);
        sum += amp * nv;
        se += amp * freq * de;
        ss += amp * freq * ds;
        ampSum += amp;
        amp *= 0.5;
        freq *= 2;
      }
      const invA = 1 / Math.max(1e-6, ampSum);
      const raw = sum * invA;
      const gain = 2.6;
      const th = Math.tanh(raw * gain);
      const hNorm = Math.max(0, Math.min(1, 0.5 + 0.5 * th));
      const dndraw = 0.5 * gain * (1 - th * th);
      const dhdx = se * invA * dndraw * hScale * domainScale;
      const dhdz = ss * invA * dndraw * hScale * domainScale;
      const normal = v3Norm([-dhdx, 1, -dhdz]);
      let elevRgb;
      if (hNorm < 0.3) elevRgb = lerpRgb(valley, meadow, hNorm / 0.3);
      else if (hNorm < 0.6) elevRgb = lerpRgb(meadow, rock, (hNorm - 0.3) / 0.3);
      else if (hNorm < 0.78) elevRgb = lerpRgb(rock, snow, (hNorm - 0.6) / 0.18);
      else elevRgb = snow;
      const cliff = Math.max(0, Math.min(0.75, (0.78 - normal[1]) / 0.35));
      const rgb = lerpRgb(elevRgb, rock, cliff);
      pushVertexColor(v, wx, hNorm * hScale, wz, normal[0], normal[1], normal[2], uvU, uvV, rgb[0], rgb[1], rgb[2], 1);
    }
  }
  for (let row = 0; row < divs; row++) {
    const r0 = row * stride, r1 = (row + 1) * stride;
    for (let col = 0; col < divs; col++) {
      const tl = r0 + col, tr = r0 + col + 1, bl = r1 + col, br = r1 + col + 1;
      idx.push(bl, br, tr, bl, tr, tl);
    }
  }
  return finalizePrimitive(`terrain:${extent},${divs},${hScale},${seed},${oct}`, v, idx);
}

function posFinite(val, fallback, path) {
  const n = val === undefined ? fallback : val;
  if (!isFiniteNum(n) || n <= 0) {
    fail('INVALID_SHAPE', `Expected positive finite number at ${path}.`, path, 'Use a number > 0.');
  }
  return n;
}

function nonNegFinite(val, fallback, path) {
  const n = val === undefined ? fallback : val;
  if (!isFiniteNum(n) || n < 0) {
    fail('INVALID_SHAPE', `Expected non-negative finite number at ${path}.`, path, 'Use a number >= 0.');
  }
  return n;
}

function segInt(val, fallback, minVal, path) {
  const n = val === undefined ? fallback : val;
  if (!Number.isInteger(n) || n < minVal || n > 256) {
    fail('INVALID_SHAPE', `Expected integer in [${minVal}, 256] at ${path}.`, path,
      `Use an integer between ${minVal} and 256.`);
  }
  return n;
}

function normalizeShape(input, path = 'shape') {
  if (typeof input === 'string') {
    const type = input.toLowerCase();
    if (!SHAPE_TYPES.has(type)) {
      fail('INVALID_SHAPE', `Unknown shape "${input}".`, path,
        `Use one of: ${[...SHAPE_TYPES].join(', ')}.`);
    }
    return normalizeShape({ type }, path);
  }
  if (!input || typeof input !== 'object' || Array.isArray(input)) {
    fail('INVALID_SHAPE', 'Shape must be a shape name or object.', path,
      `Use e.g. "box" or { type: "sphere", radius: 0.5 }.`);
  }
  // Support Rust serde externally tagged shapes like { Box: { size: [1,1,1] } }.
  let type = (input.type ?? input.kind)?.toLowerCase();
  let params = input;
  if (!type) {
    const keys = Object.keys(input);
    if (keys.length === 1 && SHAPE_TYPES.has(keys[0].toLowerCase())) {
      type = keys[0].toLowerCase();
      params = input[keys[0]] && typeof input[keys[0]] === 'object' ? input[keys[0]] : {};
    }
  }
  if (!type || !SHAPE_TYPES.has(type)) {
    fail('INVALID_SHAPE', `Invalid or missing shape type.`, path,
      `Set type to one of: ${[...SHAPE_TYPES].join(', ')}.`);
  }
  switch (type) {
    case 'box': {
      let size = [1, 1, 1];
      if (params.size !== undefined) {
        if (isFiniteNum(params.size)) size = [params.size, params.size, params.size];
        else if (Array.isArray(params.size) && params.size.length === 3) size = params.size;
        else fail('INVALID_SHAPE', 'box size must be a number or [w, h, d].', `${path}.size`, 'Pass e.g. [1, 2, 1].');
      } else {
        size = [
          params.width ?? 1,
          params.height ?? 1,
          params.depth ?? 1,
        ];
      }
      const w = posFinite(size[0], 1, `${path}.size[0]`);
      const h = posFinite(size[1], 1, `${path}.size[1]`);
      const d = posFinite(size[2], 1, `${path}.size[2]`);
      return { type: 'box', size: [w, h, d] };
    }
    case 'plane': {
      let width = params.width, depth = params.depth;
      if (params.size !== undefined) {
        if (isFiniteNum(params.size)) { width = params.size; depth = params.size; }
        else if (Array.isArray(params.size) && params.size.length === 2) { width = params.size[0]; depth = params.size[1]; }
        else fail('INVALID_SHAPE', 'plane size must be a number or [width, depth].', `${path}.size`, 'Pass e.g. [6, 6].');
      }
      return {
        type: 'plane',
        width: posFinite(width, 2, `${path}.width`),
        depth: posFinite(depth, 2, `${path}.depth`),
      };
    }
    case 'sphere':
      return {
        type: 'sphere',
        radius: posFinite(params.radius, 0.5, `${path}.radius`),
        segments: segInt(params.segments, 24, 3, `${path}.segments`),
        rings: segInt(params.rings, 16, 2, `${path}.rings`),
      };
    case 'cylinder': {
      const rt = nonNegFinite(params.radiusTop ?? params.radius_top ?? params.radius, 0.5, `${path}.radiusTop`);
      const rb = nonNegFinite(params.radiusBottom ?? params.radius_bottom ?? params.radius, 0.5, `${path}.radiusBottom`);
      if (rt === 0 && rb === 0) {
        fail('INVALID_SHAPE', 'Cylinder cannot have both radiusTop and radiusBottom equal to 0.', path,
          'Set at least one radius > 0.');
      }
      return {
        type: 'cylinder',
        radiusTop: rt,
        radiusBottom: rb,
        height: posFinite(params.height, 1, `${path}.height`),
        segments: segInt(params.segments, 24, 3, `${path}.segments`),
      };
    }
    case 'capsule':
      return {
        type: 'capsule',
        radius: posFinite(params.radius, 0.35, `${path}.radius`),
        height: nonNegFinite(params.height, 1.6, `${path}.height`),
        segments: segInt(params.segments, 24, 4, `${path}.segments`),
      };
    case 'torus':
      return {
        type: 'torus',
        majorRadius: posFinite(params.majorRadius ?? params.major_radius, 0.5, `${path}.majorRadius`),
        minorRadius: posFinite(params.minorRadius ?? params.minor_radius, 0.18, `${path}.minorRadius`),
        majorSegments: segInt(params.majorSegments ?? params.major_segments, 28, 3, `${path}.majorSegments`),
        minorSegments: segInt(params.minorSegments ?? params.minor_segments, 16, 3, `${path}.minorSegments`),
      };
    case 'cone':
      return {
        type: 'cone',
        radius: posFinite(params.radius ?? params.radiusBottom ?? params.radius_bottom, 0.5, `${path}.radius`),
        height: posFinite(params.height, 1, `${path}.height`),
        segments: segInt(params.segments, 24, 3, `${path}.segments`),
      };
    case 'grid': {
      let width = params.width, depth = params.depth;
      if (params.size !== undefined) {
        if (isFiniteNum(params.size)) { width = params.size; depth = params.size; }
        else if (Array.isArray(params.size) && params.size.length === 2) { width = params.size[0]; depth = params.size[1]; }
        else fail('INVALID_SHAPE', 'grid size must be a number or [width, depth].', `${path}.size`, 'Pass e.g. 6 or [6, 6].');
      }
      return {
        type: 'grid',
        width: posFinite(width, 4, `${path}.width`),
        depth: posFinite(depth, 4, `${path}.depth`),
        divisions: segInt(params.divisions ?? params.divs, 4, 1, `${path}.divisions`),
      };
    }
    case 'ring': {
      const innerRadius = posFinite(params.innerRadius ?? params.inner_radius ?? params.inner, 0.3, `${path}.innerRadius`);
      const outerRadius = posFinite(params.outerRadius ?? params.outer_radius ?? params.outer, 0.6, `${path}.outerRadius`);
      if (outerRadius <= innerRadius) {
        fail('INVALID_SHAPE', 'ring outerRadius must be > innerRadius.', path, 'Set outerRadius > innerRadius.');
      }
      return {
        type: 'ring',
        innerRadius,
        outerRadius,
        segments: segInt(params.segments, 32, 3, `${path}.segments`),
      };
    }
    case 'octahedron':
      return {
        type: 'octahedron',
        radius: posFinite(params.radius, 0.5, `${path}.radius`),
      };
    case 'icosahedron':
      return {
        type: 'icosahedron',
        radius: posFinite(params.radius, 0.5, `${path}.radius`),
      };
    case 'roundedbox':
    case 'rounded_box': {
      let size = [1, 1, 1];
      if (params.size !== undefined) {
        if (isFiniteNum(params.size)) size = [params.size, params.size, params.size];
        else if (Array.isArray(params.size) && params.size.length === 3) size = params.size;
        else fail('INVALID_SHAPE', 'roundedBox size must be a number or [w, h, d].', `${path}.size`);
      } else {
        size = [params.width ?? params.w ?? 1, params.height ?? params.h ?? 1, params.depth ?? params.d ?? 1];
      }
      return {
        type: 'roundedBox',
        size: [
          posFinite(size[0], 1, `${path}.size[0]`),
          posFinite(size[1], 1, `${path}.size[1]`),
          posFinite(size[2], 1, `${path}.size[2]`),
        ],
        radius: nonNegFinite(params.radius ?? params.r, 0.1, `${path}.radius`),
        segments: segInt(params.segments, 4, 1, `${path}.segments`),
      };
    }
    case 'torusknot':
    case 'torus_knot':
      return {
        type: 'torusKnot',
        p: segInt(params.p, 2, 1, `${path}.p`),
        q: segInt(params.q, 3, 1, `${path}.q`),
        radius: posFinite(params.radius ?? params.r, 0.8, `${path}.radius`),
        tube: posFinite(params.tube ?? params.minorRadius ?? params.minor_radius, 0.2, `${path}.tube`),
        tubularSegments: segInt(params.tubularSegments ?? params.tubular_segments ?? params.segments, 96, 8, `${path}.tubularSegments`),
        radialSegments: segInt(params.radialSegments ?? params.radial_segments, 16, 3, `${path}.radialSegments`),
      };
    case 'tube': {
      const rawPts = params.points ?? params.pts ?? [[-0.8, 0, 0], [-0.3, 0.4, 0.2], [0.3, -0.3, -0.2], [0.8, 0.1, 0]];
      if (!Array.isArray(rawPts) || rawPts.length < 2) {
        fail('INVALID_SHAPE', 'tube points must be an array of at least 2 [x, y, z] vectors.', `${path}.points`);
      }
      const points = rawPts.map((pt, idx) => parseVec3(pt, [0, 0, 0], `${path}.points[${idx}]`));
      return {
        type: 'tube',
        points,
        radius: posFinite(params.radius ?? params.r, 0.1, `${path}.radius`),
        tubularSegments: segInt(params.tubularSegments ?? params.tubular_segments ?? params.segments, 48, 2, `${path}.tubularSegments`),
        radialSegments: segInt(params.radialSegments ?? params.radial_segments, 12, 3, `${path}.radialSegments`),
        closed: Boolean(params.closed),
      };
    }
    case 'lathe': {
      const rawPts = params.points ?? params.pts ?? params.profile ?? [[0, -0.5], [0.35, -0.5], [0.45, -0.15], [0.22, 0.2], [0.32, 0.5], [0, 0.5]];
      if (!Array.isArray(rawPts) || rawPts.length < 2) {
        fail('INVALID_SHAPE', 'lathe points must be an array of at least 2 [radius, y] pairs.', `${path}.points`);
      }
      const points = rawPts.map((pt, idx) => {
        if (!Array.isArray(pt) || pt.length !== 2 || !pt.every(isFiniteNum)) {
          fail('INVALID_SHAPE', `lathe points[${idx}] must be [radius, y].`, `${path}.points[${idx}]`);
        }
        return [pt[0], pt[1]];
      });
      return {
        type: 'lathe',
        points,
        segments: segInt(params.segments ?? params.segs, 32, 3, `${path}.segments`),
      };
    }
    case 'extrude': {
      const rawPts = params.points ?? params.pts ?? params.polygon ?? [[-0.5, -0.5], [0.5, -0.5], [0.5, 0.5], [-0.5, 0.5]];
      if (!Array.isArray(rawPts) || rawPts.length < 3) {
        fail('INVALID_SHAPE', 'extrude points must be an array of at least 3 [x, y] vertices.', `${path}.points`);
      }
      const points = rawPts.map((pt, idx) => {
        if (!Array.isArray(pt) || pt.length !== 2 || !pt.every(isFiniteNum)) {
          fail('INVALID_SHAPE', `extrude points[${idx}] must be [x, y].`, `${path}.points[${idx}]`);
        }
        return [pt[0], pt[1]];
      });
      return {
        type: 'extrude',
        points,
        depth: posFinite(params.depth, 0.4, `${path}.depth`),
        bevel: nonNegFinite(params.bevel ?? params.bevelSize ?? params.bevel_size, 0.05, `${path}.bevel`),
        bevelSegments: segInt(params.bevelSegments ?? params.bevel_segments, 2, 0, `${path}.bevelSegments`),
      };
    }
    case 'terrain':
      return {
        type: 'terrain',
        size: posFinite(params.size, 20, `${path}.size`),
        divisions: segInt(params.divisions ?? params.divs, 64, 1, `${path}.divisions`),
        height: nonNegFinite(params.height ?? params.heightScale ?? params.height_scale, 3.0, `${path}.height`),
        seed: Number.isInteger(params.seed) && params.seed >= 0 ? params.seed : 1,
        octaves: segInt(params.octaves, 5, 1, `${path}.octaves`),
      };
    default:
      fail('INVALID_SHAPE', `Unknown shape "${type}".`, path);
  }
}

function buildPrimitiveMesh(shape) {
  switch (shape.type) {
    case 'box': return buildBox(shape.size[0], shape.size[1], shape.size[2]);
    case 'plane': return buildPlane(shape.width, shape.depth);
    case 'sphere': return buildSphere(shape.radius, shape.segments, shape.rings);
    case 'cylinder': return buildCylinder(shape.radiusTop, shape.radiusBottom, shape.height, shape.segments);
    case 'capsule': return buildCapsule(shape.radius, shape.height, shape.segments);
    case 'torus': return buildTorus(shape.majorRadius, shape.minorRadius, shape.majorSegments, shape.minorSegments);
    case 'cone': return buildCone(shape.radius, shape.height, shape.segments);
    case 'grid': return buildGrid(shape.width, shape.depth, shape.divisions);
    case 'ring': return buildRing(shape.innerRadius, shape.outerRadius, shape.segments);
    case 'octahedron': return buildOctahedron(shape.radius);
    case 'icosahedron': return buildIcosahedron(shape.radius);
    case 'roundedBox': return buildRoundedBox(shape.size[0], shape.size[1], shape.size[2], shape.radius, shape.segments);
    case 'torusKnot': return buildTorusKnot(shape.p, shape.q, shape.radius, shape.tube, shape.tubularSegments, shape.radialSegments);
    case 'tube': return buildTube(shape.points, shape.radius, shape.tubularSegments, shape.radialSegments, shape.closed);
    case 'lathe': return buildLathe(shape.points, shape.segments);
    case 'extrude': return buildExtrude(shape.points, shape.depth, shape.bevel, shape.bevelSegments);
    case 'terrain': return buildTerrain(shape.size, shape.divisions, shape.height, shape.seed, shape.octaves);
    default: fail('INVALID_SHAPE', `Unsupported shape "${shape.type}".`);
  }
}

// ---------------------------------------------------------------------------
// Minimal GLB Parser (bounds & metadata) & Builder (primitives in World mode)
// ---------------------------------------------------------------------------

function inspectGlbBytes(bytes) {
  if (!(bytes instanceof Uint8Array) || bytes.byteLength < 20) {
    fail('INVALID_GLB', 'GLB data must be a valid binary glTF Uint8Array.', 'glb',
      'Pass a URL string, ArrayBuffer, or Uint8Array containing a .glb file.');
  }
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const magic = view.getUint32(0, true);
  const version = view.getUint32(4, true);
  if (magic !== 0x46546c67 || version !== 2) {
    fail('INVALID_GLB', 'Input is not a binary glTF 2.0 (.glb) file.', 'glb',
      'Ensure the file starts with the glTF 2.0 magic header.');
  }
  const jsonLen = view.getUint32(12, true);
  const jsonType = view.getUint32(16, true);
  if (jsonType !== 0x4e4f534a || 20 + jsonLen > bytes.byteLength) {
    fail('INVALID_GLB', 'Malformed GLB JSON chunk.', 'glb', 'Verify the .glb file is complete and uncorrupted.');
  }
  const jsonStr = new TextDecoder().decode(bytes.subarray(20, 20 + jsonLen));
  const doc = JSON.parse(jsonStr);
  const ext = doc.extensions || {};
  const frontYaw = (!ext.VRMC_vrm && ext.VRM) ? Math.PI : 0;

  const sceneIdx = doc.scene ?? 0;
  const sceneObj = (doc.scenes || [])[sceneIdx];
  const nodes = doc.nodes || [];
  const meshes = doc.meshes || [];
  const accessors = doc.accessors || [];

  const min = [Infinity, Infinity, Infinity];
  const max = [-Infinity, -Infinity, -Infinity];
  let triangles = 0;
  let instanceCount = 0;
  let morphTargetCount = 0;
  const usedMaterials = new Set();

  function nodeLocalMatrix(n) {
    if (Array.isArray(n.matrix) && n.matrix.length === 16) return Float32Array.from(n.matrix);
    const t = n.translation || [0, 0, 0];
    const r = n.rotation || [0, 0, 0, 1];
    const s = n.scale || [1, 1, 1];
    const qx = r[0], qy = r[1], qz = r[2], qw = r[3];
    const xx = qx * qx, yy = qy * qy, zz = qz * qz;
    const xy = qx * qy, xz = qx * qz, yz = qy * qz;
    const wx = qw * qx, wy = qw * qy, wz = qw * qz;
    return new Float32Array([
      (1 - 2 * (yy + zz)) * s[0], (2 * (xy + wz)) * s[0],     (2 * (xz - wy)) * s[0],     0,
      (2 * (xy - wz)) * s[1],     (1 - 2 * (xx + zz)) * s[1], (2 * (yz + wx)) * s[1],     0,
      (2 * (xz + wy)) * s[2],     (2 * (yz - wx)) * s[2],     (1 - 2 * (xx + yy)) * s[2], 0,
      t[0],                       t[1],                       t[2],                       1,
    ]);
  }

  const visited = new Set();
  function walk(nodeIdx, parentMat) {
    if (visited.has(nodeIdx) || !nodes[nodeIdx]) return;
    visited.add(nodeIdx);
    const node = nodes[nodeIdx];
    const world = mat4Mul(parentMat, nodeLocalMatrix(node));
    if (node.mesh !== undefined && meshes[node.mesh]) {
      for (const prim of meshes[node.mesh].primitives || []) {
        instanceCount += 1;
        if (Array.isArray(prim.targets) && prim.targets.length > morphTargetCount) {
          morphTargetCount = prim.targets.length;
        }
        usedMaterials.add(prim.material ?? -1);
        const posAcc = prim.attributes ? accessors[prim.attributes.POSITION] : null;
        if (posAcc && Array.isArray(posAcc.min) && Array.isArray(posAcc.max)) {
          const b = transformAABB(posAcc.min, posAcc.max, world);
          for (let k = 0; k < 3; k++) {
            if (b.min[k] < min[k]) min[k] = b.min[k];
            if (b.max[k] > max[k]) max[k] = b.max[k];
          }
        }
        const idxAcc = prim.indices !== undefined ? accessors[prim.indices] : posAcc;
        if (idxAcc && Number.isInteger(idxAcc.count)) triangles += Math.floor(idxAcc.count / 3);
      }
    }
    for (const child of node.children || []) walk(child, world);
  }

  const rootMat = frontYaw !== 0 ? mat4RotY(frontYaw) : mat4Identity();
  for (const r of sceneObj?.nodes || []) walk(r, rootMat);
  if (!Number.isFinite(min[0])) {
    min[0] = min[1] = min[2] = -0.5;
    max[0] = max[1] = max[2] = 0.5;
  }

  const animNames = (doc.animations || []).map((a, i) => (a && a.name) ? String(a.name) : `clip_${i}`);
  return {
    localMin: min,
    localMax: max,
    frontYaw,
    triangles,
    instanceCount: Math.max(1, instanceCount),
    morphTargetCount,
    materialCount: Math.max(1, usedMaterials.size),
    hasSkin: Array.isArray(doc.skins) && doc.skins.length > 0,
    animationCount: animNames.length,
    animationNames: animNames,
  };
}

// ---------------------------------------------------------------------------
// Async Parallel Multi-Threaded GLB Image Decoder & Loader
// ---------------------------------------------------------------------------

async function decodeGlbImagesAsync(WorldClass, bytes, { maxEdge = 1024 } = {}) {
  if (!WorldClass || typeof WorldClass.extractGlbImages !== 'function') return null;
  if (typeof createImageBitmap !== 'function') return null;
  if (typeof OffscreenCanvas !== 'function' && typeof document === 'undefined') return null;

  const slices = WorldClass.extractGlbImages(bytes);
  if (!Array.isArray(slices) || slices.length === 0) return null;
  let hasAny = false;
  for (let i = 0; i < slices.length; i++) {
    if (slices[i]) { hasAny = true; break; }
  }
  if (!hasAny) return null;

  const limit = Math.max(1, Math.min(4096, Math.floor(maxEdge || 1024)));
  return Promise.all(slices.map(async entry => {
    if (!entry) return null;
    const offset = entry[0];
    const length = entry[1];
    const mime = entry[2] || 'image/png';
    const slice = bytes.subarray(offset, offset + length);
    let bmp = null;
    try {
      const blob = new Blob([slice], { type: mime });
      try {
        bmp = await createImageBitmap(blob, { colorSpaceConversion: 'none', premultiplyAlpha: 'none' });
      } catch {
        bmp = await createImageBitmap(blob);
      }
      let w = bmp.width;
      let h = bmp.height;
      if (w <= 0 || h <= 0) return null;
      if (w > limit || h > limit) {
        const scale = limit / Math.max(w, h);
        w = Math.max(1, Math.round(w * scale));
        h = Math.max(1, Math.round(h * scale));
      }
      const surface = typeof OffscreenCanvas === 'function'
        ? new OffscreenCanvas(w, h)
        : Object.assign(document.createElement('canvas'), { width: w, height: h });
      const ctx = surface.getContext('2d', { willReadFrequently: true });
      if (!ctx) return null;
      ctx.drawImage(bmp, 0, 0, w, h);
      const rgba = ctx.getImageData(0, 0, w, h).data;
      return [w, h, rgba];
    } catch {
      return null;
    } finally {
      if (bmp && typeof bmp.close === 'function') bmp.close();
    }
  }));
}

/**
 * Load a GLB into a Komyo `World` using parallel multi-threaded browser image decoding
 * (`World.extractGlbImages` + `Promise.all(createImageBitmap + OffscreenCanvas)` + `world.addGlbPredecoded`).
 * Transparently falls back to `world.addGlb` when no textures or ImageBitmap API are present.
 */
export async function addGlbAsync(world, bytes, root = mat4Identity(), rigged = true, opts = {}) {
  const rawBytes = bytes instanceof Uint8Array
    ? bytes
    : bytes instanceof ArrayBuffer
      ? new Uint8Array(bytes)
      : ArrayBuffer.isView(bytes)
        ? new Uint8Array(bytes.buffer, bytes.byteOffset, bytes.byteLength)
        : null;
  if (!rawBytes) {
    fail('INVALID_GLB', 'addGlbAsync requires Uint8Array or ArrayBuffer GLB bytes.', 'addGlbAsync');
  }
  const rootF32 = root instanceof Float32Array ? root : Float32Array.from(root || mat4Identity());
  const WorldClass = opts.WorldClass || world?.constructor;
  const maxEdge = Math.max(1, Math.min(4096, Math.floor(opts.maxEdge || 1024)));
  if (typeof world?.addGlbBitmaps === 'function' && typeof WorldClass?.decodeGlbBitmaps === 'function') {
    const bitmaps = await WorldClass.decodeGlbBitmaps(rawBytes, maxEdge);
    if (bitmaps) {
      return world.addGlbBitmaps(rawBytes, rootF32, Boolean(rigged), bitmaps);
    }
  }
  if (typeof world?.addGlbPredecoded === 'function' && typeof WorldClass?.extractGlbImages === 'function') {
    const decoded = await decodeGlbImagesAsync(WorldClass, rawBytes, opts);
    if (decoded) {
      return world.addGlbPredecoded(rawBytes, rootF32, Boolean(rigged), decoded);
    }
  }
  return world.addGlb(rawBytes, rootF32, Boolean(rigged));
}

function appendGltfMaterialExtensions(mat, matExt, addExt) {
  if (mat.unlit) {
    addExt('KHR_materials_unlit');
    matExt.KHR_materials_unlit = {};
  }
  if ((mat.clearcoat ?? 0) > 0) {
    addExt('KHR_materials_clearcoat');
    matExt.KHR_materials_clearcoat = {
      clearcoatFactor: mat.clearcoat,
      clearcoatRoughnessFactor: mat.clearcoat_roughness ?? 0.1,
    };
  }
  const sc = mat.sheen_color;
  if (sc && (sc[0] > 0 || sc[1] > 0 || sc[2] > 0)) {
    addExt('KHR_materials_sheen');
    matExt.KHR_materials_sheen = {
      sheenColorFactor: [sc[0], sc[1], sc[2]],
      sheenRoughnessFactor: mat.sheen_roughness ?? 0.5,
    };
  }
  if ((mat.transmission ?? 0) > 0) {
    addExt('KHR_materials_transmission');
    matExt.KHR_materials_transmission = { transmissionFactor: mat.transmission };
  }
  if (mat.ior !== undefined && Math.abs(mat.ior - 1.5) > 1e-4) {
    addExt('KHR_materials_ior');
    matExt.KHR_materials_ior = { ior: mat.ior };
  }
  if ((mat.iridescence ?? 0) > 0) {
    addExt('KHR_materials_iridescence');
    matExt.KHR_materials_iridescence = { iridescenceFactor: mat.iridescence };
  }
  const spc = mat.specular_color || [1, 1, 1];
  const spInt = mat.specular_intensity ?? 1;
  if (Math.abs(spInt - 1) > 1e-4 || Math.abs(spc[0] - 1) > 1e-4 || Math.abs(spc[1] - 1) > 1e-4 || Math.abs(spc[2] - 1) > 1e-4) {
    addExt('KHR_materials_specular');
    matExt.KHR_materials_specular = {
      specularFactor: Math.min(1, Math.max(0, spInt)),
      specularColorFactor: [spc[0], spc[1], spc[2]],
    };
  }
  const attCol = mat.attenuation_color || [1, 1, 1];
  const attDist = mat.attenuation_distance ?? 0;
  const thick = mat.thickness ?? 0;
  if (thick > 0 || attDist > 0 || Math.abs(attCol[0] - 1) > 1e-4 || Math.abs(attCol[1] - 1) > 1e-4 || Math.abs(attCol[2] - 1) > 1e-4) {
    addExt('KHR_materials_volume');
    const vol = { thicknessFactor: thick, attenuationColor: [attCol[0], attCol[1], attCol[2]] };
    if (attDist > 0) vol.attenuationDistance = attDist;
    matExt.KHR_materials_volume = vol;
  }
  if ((mat.anisotropy ?? 0) > 0) {
    addExt('KHR_materials_anisotropy');
    matExt.KHR_materials_anisotropy = {
      anisotropyStrength: mat.anisotropy,
      anisotropyRotation: mat.anisotropy_rotation ?? 0,
    };
  }
}

function encodePrimitiveGlb(mesh, mat) {
  const vCount = mesh.vertices.length / STRIDE;
  const pos = new Float32Array(vCount * 3);
  const norm = new Float32Array(vCount * 3);
  const uv = new Float32Array(vCount * 2);
  let hasColor = false;
  for (let i = 0; i < vCount; i++) {
    const o = i * STRIDE;
    pos[i * 3] = mesh.vertices[o];
    pos[i * 3 + 1] = mesh.vertices[o + 1];
    pos[i * 3 + 2] = mesh.vertices[o + 2];
    norm[i * 3] = mesh.vertices[o + 3];
    norm[i * 3 + 1] = mesh.vertices[o + 4];
    norm[i * 3 + 2] = mesh.vertices[o + 5];
    uv[i * 2] = mesh.vertices[o + 6];
    uv[i * 2 + 1] = mesh.vertices[o + 7];
    if (!hasColor && (mesh.vertices[o + 8] !== 1 || mesh.vertices[o + 9] !== 1 || mesh.vertices[o + 10] !== 1 || mesh.vertices[o + 11] !== 1)) {
      hasColor = true;
    }
  }
  const col = hasColor ? new Float32Array(vCount * 4) : null;
  if (col) {
    for (let i = 0; i < vCount; i++) {
      const o = i * STRIDE;
      col[i * 4] = mesh.vertices[o + 8];
      col[i * 4 + 1] = mesh.vertices[o + 9];
      col[i * 4 + 2] = mesh.vertices[o + 10];
      col[i * 4 + 3] = mesh.vertices[o + 11];
    }
  }
  const idx = mesh.indices;
  const posBytes = new Uint8Array(pos.buffer);
  const normBytes = new Uint8Array(norm.buffer);
  const uvBytes = new Uint8Array(uv.buffer);
  const idxBytes = new Uint8Array(idx.buffer, idx.byteOffset, idx.byteLength);
  const colBytes = col ? new Uint8Array(col.buffer) : null;
  const binLen = posBytes.byteLength + normBytes.byteLength + uvBytes.byteLength + idxBytes.byteLength + (colBytes ? colBytes.byteLength : 0);
  const binPad = (4 - (binLen % 4)) % 4;
  const totalBin = binLen + binPad;

  const extensionsUsed = [];
  const addExt = name => { if (!extensionsUsed.includes(name)) extensionsUsed.push(name); };
  const matExt = {};
  appendGltfMaterialExtensions(mat, matExt, addExt);
  const maxEm = Math.max(mat.emissive[0], mat.emissive[1], mat.emissive[2]);
  let emissiveFactor = [...mat.emissive];
  if (maxEm > 1) {
    addExt('KHR_materials_emissive_strength');
    matExt.KHR_materials_emissive_strength = { emissiveStrength: maxEm };
    emissiveFactor = [mat.emissive[0] / maxEm, mat.emissive[1] / maxEm, mat.emissive[2] / maxEm];
  }

  const gltfMat = {
    name: mat.name || '',
    pbrMetallicRoughness: {
      baseColorFactor: [...mat.base_color],
      metallicFactor: mat.metallic,
      roughnessFactor: mat.roughness,
    },
    doubleSided: mat.double_sided,
    emissiveFactor,
  };
  if (mat.blend) gltfMat.alphaMode = 'BLEND';
  else if (mat.alpha_cutoff > 0) {
    gltfMat.alphaMode = 'MASK';
    gltfMat.alphaCutoff = mat.alpha_cutoff;
  }
  if (Object.keys(matExt).length) gltfMat.extensions = matExt;

  const off0 = 0;
  const off1 = posBytes.byteLength;
  const off2 = off1 + normBytes.byteLength;
  const off3 = off2 + uvBytes.byteLength;
  const off4 = off3 + idxBytes.byteLength;

  const bufferViews = [
    { buffer: 0, byteOffset: off0, byteLength: posBytes.byteLength },
    { buffer: 0, byteOffset: off1, byteLength: normBytes.byteLength },
    { buffer: 0, byteOffset: off2, byteLength: uvBytes.byteLength },
    { buffer: 0, byteOffset: off3, byteLength: idxBytes.byteLength },
  ];
  const accessors = [
    { bufferView: 0, componentType: 5126, count: vCount, type: 'VEC3', min: mesh.localMin, max: mesh.localMax },
    { bufferView: 1, componentType: 5126, count: vCount, type: 'VEC3' },
    { bufferView: 2, componentType: 5126, count: vCount, type: 'VEC2' },
    { bufferView: 3, componentType: 5125, count: idx.length, type: 'SCALAR' },
  ];
  const attributes = { POSITION: 0, NORMAL: 1, TEXCOORD_0: 2 };
  if (colBytes) {
    bufferViews.push({ buffer: 0, byteOffset: off4, byteLength: colBytes.byteLength });
    accessors.push({ bufferView: 4, componentType: 5126, count: vCount, type: 'VEC4' });
    attributes.COLOR_0 = 4;
  }

  const doc = {
    asset: { version: '2.0' },
    ...(extensionsUsed.length ? { extensionsUsed } : {}),
    buffers: [{ byteLength: totalBin }],
    bufferViews,
    accessors,
    materials: [gltfMat],
    meshes: [{ primitives: [{ attributes, indices: 3, material: 0 }] }],
    nodes: [{ mesh: 0 }],
    scenes: [{ nodes: [0] }],
    scene: 0,
  };

  const jsonRaw = new TextEncoder().encode(JSON.stringify(doc));
  const jsonPad = (4 - (jsonRaw.byteLength % 4)) % 4;
  const totalJson = jsonRaw.byteLength + jsonPad;
  const totalLen = 12 + 8 + totalJson + 8 + totalBin;
  const out = new Uint8Array(totalLen);
  const dv = new DataView(out.buffer);
  dv.setUint32(0, 0x46546c67, true);
  dv.setUint32(4, 2, true);
  dv.setUint32(8, totalLen, true);
  dv.setUint32(12, totalJson, true);
  dv.setUint32(16, 0x4e4f534a, true);
  out.set(jsonRaw, 20);
  out.fill(0x20, 20 + jsonRaw.byteLength, 20 + totalJson);
  const binHeader = 20 + totalJson;
  dv.setUint32(binHeader, totalBin, true);
  dv.setUint32(binHeader + 4, 0x004e4942, true);
  const binStart = binHeader + 8;
  out.set(posBytes, binStart + off0);
  out.set(normBytes, binStart + off1);
  out.set(uvBytes, binStart + off2);
  out.set(idxBytes, binStart + off3);
  if (colBytes) out.set(colBytes, binStart + off4);
  return out;
}

// ---------------------------------------------------------------------------
// Pure-JS FIPS 180-4 SHA-256 (synchronous CAS hashing, zero dependencies)
// ---------------------------------------------------------------------------

const SHA256_K = new Uint32Array([
  0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
  0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
  0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
  0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
  0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
  0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
  0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
  0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
]);

export function sha256Hex(input) {
  const bytes = typeof input === 'string'
    ? new TextEncoder().encode(input)
    : input instanceof Uint8Array
      ? input
      : new Uint8Array(input);
  const len = bytes.length;
  const bitLenHi = Math.floor(len / 0x20000000);
  const bitLenLo = (len << 3) >>> 0;
  const paddedLen = ((len + 9 + 63) & ~63);
  const buf = new Uint8Array(paddedLen);
  buf.set(bytes, 0);
  buf[len] = 0x80;
  const dv = new DataView(buf.buffer);
  dv.setUint32(paddedLen - 8, bitLenHi, false);
  dv.setUint32(paddedLen - 4, bitLenLo, false);

  let h0 = 0x6a09e667, h1 = 0xbb67ae85, h2 = 0x3c6ef372, h3 = 0xa54ff53a;
  let h4 = 0x510e527f, h5 = 0x9b05688c, h6 = 0x1f83d9ab, h7 = 0x5be0cd19;
  const w = new Uint32Array(64);

  for (let off = 0; off < paddedLen; off += 64) {
    for (let i = 0; i < 16; i++) w[i] = dv.getUint32(off + i * 4, false);
    for (let i = 16; i < 64; i++) {
      const s0 = ((w[i - 15] >>> 7) | (w[i - 15] << 25)) ^ ((w[i - 15] >>> 18) | (w[i - 15] << 14)) ^ (w[i - 15] >>> 3);
      const s1 = ((w[i - 2] >>> 17) | (w[i - 2] << 15)) ^ ((w[i - 2] >>> 19) | (w[i - 2] << 13)) ^ (w[i - 2] >>> 10);
      w[i] = (w[i - 16] + s0 + w[i - 7] + s1) >>> 0;
    }
    let a = h0, b = h1, c = h2, d = h3, e = h4, f = h5, g = h6, h = h7;
    for (let i = 0; i < 64; i++) {
      const S1 = ((e >>> 6) | (e << 26)) ^ ((e >>> 11) | (e << 21)) ^ ((e >>> 25) | (e << 7));
      const ch = (e & f) ^ ((~e) & g);
      const t1 = (h + S1 + ch + SHA256_K[i] + w[i]) >>> 0;
      const S0 = ((a >>> 2) | (a << 30)) ^ ((a >>> 13) | (a << 19)) ^ ((a >>> 22) | (a << 10));
      const maj = (a & b) ^ (a & c) ^ (b & c);
      const t2 = (S0 + maj) >>> 0;
      h = g; g = f; f = e; e = (d + t1) >>> 0;
      d = c; c = b; b = a; a = (t1 + t2) >>> 0;
    }
    h0 = (h0 + a) >>> 0; h1 = (h1 + b) >>> 0; h2 = (h2 + c) >>> 0; h3 = (h3 + d) >>> 0;
    h4 = (h4 + e) >>> 0; h5 = (h5 + f) >>> 0; h6 = (h6 + g) >>> 0; h7 = (h7 + h) >>> 0;
  }
  return [h0, h1, h2, h3, h4, h5, h6, h7].map(x => x.toString(16).padStart(8, '0')).join('');
}

// ---------------------------------------------------------------------------
// Topology Oracle, Mesh Conditioning & Multi-Entity GLB Export
// ---------------------------------------------------------------------------

function extractGlbGeometry(bytes) {
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const jsonLen = view.getUint32(12, true);
  const doc = JSON.parse(new TextDecoder().decode(bytes.subarray(20, 20 + jsonLen)));
  const binHeader = 20 + jsonLen;
  if (binHeader + 8 > bytes.byteLength) return null;
  const binLen = view.getUint32(binHeader, true);
  const binStart = binHeader + 8;
  const bin = bytes.subarray(binStart, binStart + binLen);
  const binDv = new DataView(bin.buffer, bin.byteOffset, bin.byteLength);
  const views = doc.bufferViews || [];
  const accessors = doc.accessors || [];
  const meshes = doc.meshes || [];

  const verts = [];
  const indices = [];
  for (const mesh of meshes) {
    for (const prim of mesh.primitives || []) {
      const posAcc = prim.attributes ? accessors[prim.attributes.POSITION] : null;
      if (!posAcc || posAcc.componentType !== 5126 || posAcc.type !== 'VEC3') continue;
      const pv = views[posAcc.bufferView];
      if (!pv) continue;
      const baseVertex = verts.length / STRIDE;
      const stride = pv.byteStride || 12;
      const start = (pv.byteOffset || 0) + (posAcc.byteOffset || 0);
      for (let i = 0; i < posAcc.count; i++) {
        const o = start + i * stride;
        pushVertex(verts, binDv.getFloat32(o, true), binDv.getFloat32(o + 4, true), binDv.getFloat32(o + 8, true), 0, 1, 0, 0, 0);
      }
      if (prim.indices !== undefined && accessors[prim.indices]) {
        const idxAcc = accessors[prim.indices];
        const iv = views[idxAcc.bufferView];
        if (!iv) continue;
        const iStart = (iv.byteOffset || 0) + (idxAcc.byteOffset || 0);
        for (let i = 0; i < idxAcc.count; i++) {
          let val;
          if (idxAcc.componentType === 5125) val = binDv.getUint32(iStart + i * 4, true);
          else if (idxAcc.componentType === 5123) val = binDv.getUint16(iStart + i * 2, true);
          else val = bin[iStart + i];
          indices.push(baseVertex + val);
        }
      } else {
        for (let i = 0; i < posAcc.count; i++) indices.push(baseVertex + i);
      }
    }
  }
  if (!verts.length || !indices.length) return null;
  return finalizePrimitive('glb_extracted', verts, indices);
}

export function checkManifoldMesh(mesh, eps = 1e-5) {
  const vertices = mesh.vertices;
  const indices = mesh.indices;
  const vCount = vertices.length / STRIDE;
  const triCount = Math.floor(indices.length / 3);
  const invEps = 1 / Math.max(eps, 1e-9);
  const weldMap = new Map();
  const weldedPos = [];
  const remap = new Uint32Array(vCount);

  let minX = Infinity, minY = Infinity, minZ = Infinity;
  let maxX = -Infinity, maxY = -Infinity, maxZ = -Infinity;
  let sumX = 0, sumY = 0, sumZ = 0;

  for (let i = 0; i < vCount; i++) {
    const o = i * STRIDE;
    const x = vertices[o], y = vertices[o + 1], z = vertices[o + 2];
    if (x < minX) minX = x; if (x > maxX) maxX = x;
    if (y < minY) minY = y; if (y > maxY) maxY = y;
    if (z < minZ) minZ = z; if (z > maxZ) maxZ = z;
    sumX += x; sumY += y; sumZ += z;
    const key = `${Math.round(x * invEps)},${Math.round(y * invEps)},${Math.round(z * invEps)}`;
    let wid = weldMap.get(key);
    if (wid === undefined) {
      wid = weldedPos.length / 3;
      weldMap.set(key, wid);
      weldedPos.push(x, y, z);
    }
    remap[i] = wid;
  }

  const edgeCounts = new Map();
  let degenerateTriangles = 0;
  let vol6 = 0;

  for (let t = 0; t < triCount; t++) {
    const i0 = indices[t * 3], i1 = indices[t * 3 + 1], i2 = indices[t * 3 + 2];
    const w0 = remap[i0], w1 = remap[i1], w2 = remap[i2];
    const p0 = [vertices[i0 * STRIDE], vertices[i0 * STRIDE + 1], vertices[i0 * STRIDE + 2]];
    const p1 = [vertices[i1 * STRIDE], vertices[i1 * STRIDE + 1], vertices[i1 * STRIDE + 2]];
    const p2 = [vertices[i2 * STRIDE], vertices[i2 * STRIDE + 1], vertices[i2 * STRIDE + 2]];
    const cross = v3Cross(v3Sub(p1, p0), v3Sub(p2, p0));
    if (w0 === w1 || w1 === w2 || w2 === w0 || v3Len(cross) < 1e-12) {
      degenerateTriangles++;
      continue;
    }
    vol6 += v3Dot(p0, v3Cross(p1, p2));
    const pairs = [[w0, w1], [w1, w2], [w2, w0]];
    for (const [a, b] of pairs) {
      const ek = a < b ? `${a}:${b}` : `${b}:${a}`;
      edgeCounts.set(ek, (edgeCounts.get(ek) || 0) + 1);
    }
  }

  let boundaryEdges = 0, nonManifoldEdges = 0;
  for (const count of edgeCounts.values()) {
    if (count === 1) boundaryEdges++;
    else if (count > 2) nonManifoldEdges++;
  }
  const validTris = triCount - degenerateTriangles;
  const invV = vCount > 0 ? 1 / vCount : 0;
  return {
    vertices: vCount,
    triangles: triCount,
    edges: edgeCounts.size,
    boundaryEdges,
    nonManifoldEdges,
    degenerateTriangles,
    watertight: validTris > 0 && boundaryEdges === 0 && nonManifoldEdges === 0,
    signedVolume: round4(vol6 / 6),
    boundsMin: vCount > 0 ? [round4(minX), round4(minY), round4(minZ)] : [0, 0, 0],
    boundsMax: vCount > 0 ? [round4(maxX), round4(maxY), round4(maxZ)] : [0, 0, 0],
    centroid: [round4(sumX * invV), round4(sumY * invV), round4(sumZ * invV)],
  };
}

function weldMesh(mesh, eps = 1e-5) {
  const src = mesh.vertices;
  const vCount = src.length / STRIDE;
  const invEps = 1 / Math.max(eps, 1e-9);
  const map = new Map();
  const remap = new Uint32Array(vCount);
  const outV = [];
  for (let i = 0; i < vCount; i++) {
    const o = i * STRIDE;
    const x = src[o], y = src[o + 1], z = src[o + 2];
    const key = `${Math.round(x * invEps)},${Math.round(y * invEps)},${Math.round(z * invEps)}`;
    let ni = map.get(key);
    if (ni === undefined) {
      ni = outV.length / STRIDE;
      map.set(key, ni);
      for (let k = 0; k < STRIDE; k++) outV.push(src[o + k]);
    }
    remap[i] = ni;
  }
  const outIdx = [];
  for (let i = 0; i < mesh.indices.length; i += 3) {
    const a = remap[mesh.indices[i]];
    const b = remap[mesh.indices[i + 1]];
    const c = remap[mesh.indices[i + 2]];
    if (a !== b && b !== c && c !== a) outIdx.push(a, b, c);
  }
  return finalizePrimitive(`${mesh.key}|weld:${eps}`, outV, outIdx);
}

function recomputeMeshNormals(mesh) {
  const out = new Float32Array(mesh.vertices);
  const vCount = out.length / STRIDE;
  for (let i = 0; i < vCount; i++) {
    out[i * STRIDE + 3] = 0;
    out[i * STRIDE + 4] = 0;
    out[i * STRIDE + 5] = 0;
  }
  const idx = mesh.indices;
  for (let t = 0; t < idx.length; t += 3) {
    const o0 = idx[t] * STRIDE, o1 = idx[t + 1] * STRIDE, o2 = idx[t + 2] * STRIDE;
    const p0 = [out[o0], out[o0 + 1], out[o0 + 2]];
    const p1 = [out[o1], out[o1 + 1], out[o1 + 2]];
    const p2 = [out[o2], out[o2 + 1], out[o2 + 2]];
    const n = v3Cross(v3Sub(p1, p0), v3Sub(p2, p0));
    for (const o of [o0, o1, o2]) {
      out[o + 3] += n[0];
      out[o + 4] += n[1];
      out[o + 5] += n[2];
    }
  }
  for (let i = 0; i < vCount; i++) {
    const o = i * STRIDE;
    const len = Math.hypot(out[o + 3], out[o + 4], out[o + 5]);
    if (len > 1e-12) {
      out[o + 3] /= len; out[o + 4] /= len; out[o + 5] /= len;
    } else {
      out[o + 3] = 0; out[o + 4] = 1; out[o + 5] = 0;
    }
  }
  return {
    key: `${mesh.key}|normals`,
    vertices: out,
    indices: new Uint32Array(mesh.indices),
    localMin: [...mesh.localMin],
    localMax: [...mesh.localMax],
    triangles: mesh.triangles,
  };
}

function centerMeshGeometry(mesh) {
  const cx = (mesh.localMin[0] + mesh.localMax[0]) * 0.5;
  const cy = (mesh.localMin[1] + mesh.localMax[1]) * 0.5;
  const cz = (mesh.localMin[2] + mesh.localMax[2]) * 0.5;
  const out = new Float32Array(mesh.vertices);
  for (let i = 0; i < out.length; i += STRIDE) {
    out[i] -= cx; out[i + 1] -= cy; out[i + 2] -= cz;
  }
  const { localMin, localMax } = computeVertexBounds(out);
  return {
    key: `${mesh.key}|center`,
    vertices: out,
    indices: new Uint32Array(mesh.indices),
    localMin,
    localMax,
    triangles: mesh.triangles,
  };
}

function normalizeScaleMeshGeometry(mesh, targetExtent = 1) {
  const dx = mesh.localMax[0] - mesh.localMin[0];
  const dy = mesh.localMax[1] - mesh.localMin[1];
  const dz = mesh.localMax[2] - mesh.localMin[2];
  const maxExt = Math.max(dx, dy, dz, EPS);
  const k = targetExtent / maxExt;
  const out = new Float32Array(mesh.vertices);
  for (let i = 0; i < out.length; i += STRIDE) {
    out[i] *= k; out[i + 1] *= k; out[i + 2] *= k;
  }
  const { localMin, localMax } = computeVertexBounds(out);
  return {
    key: `${mesh.key}|norm:${targetExtent}`,
    vertices: out,
    indices: new Uint32Array(mesh.indices),
    localMin,
    localMax,
    triangles: mesh.triangles,
  };
}

function encodeSceneGlb(entities) {
  if (!entities.length) {
    fail('EMPTY_STAGE', 'Cannot export an empty stage to GLB.', 'exportGlb', 'Add at least one entity first.');
  }
  const binChunks = [];
  let binOffset = 0;
  const bufferViews = [];
  const accessors = [];
  const materials = [];
  const meshes = [];
  const nodes = [];
  const extensionsUsed = new Set();
  const geomCache = new Map();

  const pushChunk = (typed) => {
    const raw = new Uint8Array(typed.buffer, typed.byteOffset, typed.byteLength);
    const pad = (4 - (raw.byteLength % 4)) % 4;
    const viewIdx = bufferViews.length;
    bufferViews.push({ buffer: 0, byteOffset: binOffset, byteLength: raw.byteLength });
    binChunks.push(raw);
    if (pad) binChunks.push(new Uint8Array(pad));
    binOffset += raw.byteLength + pad;
    return viewIdx;
  };

  for (const ent of entities) {
    if (ent._effectiveVisible === false) continue;
    const mesh = ent.mesh || (ent.bytes ? extractGlbGeometry(ent.bytes) : null);
    if (!mesh) continue;

    let attrs = geomCache.get(mesh.key);
    if (!attrs) {
      const vCount = mesh.vertices.length / STRIDE;
      const pos = new Float32Array(vCount * 3);
      const norm = new Float32Array(vCount * 3);
      const uv = new Float32Array(vCount * 2);
      for (let i = 0; i < vCount; i++) {
        const o = i * STRIDE;
        pos[i * 3] = mesh.vertices[o]; pos[i * 3 + 1] = mesh.vertices[o + 1]; pos[i * 3 + 2] = mesh.vertices[o + 2];
        norm[i * 3] = mesh.vertices[o + 3]; norm[i * 3 + 1] = mesh.vertices[o + 4]; norm[i * 3 + 2] = mesh.vertices[o + 5];
        uv[i * 2] = mesh.vertices[o + 6]; uv[i * 2 + 1] = mesh.vertices[o + 7];
      }
      const bvPos = pushChunk(pos);
      const bvNorm = pushChunk(norm);
      const bvUv = pushChunk(uv);
      const bvIdx = pushChunk(mesh.indices);
      const accPos = accessors.push({ bufferView: bvPos, componentType: 5126, count: vCount, type: 'VEC3', min: mesh.localMin, max: mesh.localMax }) - 1;
      const accNorm = accessors.push({ bufferView: bvNorm, componentType: 5126, count: vCount, type: 'VEC3' }) - 1;
      const accUv = accessors.push({ bufferView: bvUv, componentType: 5126, count: vCount, type: 'VEC2' }) - 1;
      const accIdx = accessors.push({ bufferView: bvIdx, componentType: 5125, count: mesh.indices.length, type: 'SCALAR' }) - 1;
      attrs = { POSITION: accPos, NORMAL: accNorm, TEXCOORD_0: accUv, indices: accIdx };
      geomCache.set(mesh.key, attrs);
    }

    const mat = ent.material || MATERIAL_PRESETS.matte;
    const matExt = {};
    appendGltfMaterialExtensions(mat, matExt, name => extensionsUsed.add(name));
    const maxEm = Math.max(mat.emissive[0], mat.emissive[1], mat.emissive[2]);
    let emissiveFactor = [...mat.emissive];
    if (maxEm > 1) {
      extensionsUsed.add('KHR_materials_emissive_strength');
      matExt.KHR_materials_emissive_strength = { emissiveStrength: maxEm };
      emissiveFactor = [mat.emissive[0] / maxEm, mat.emissive[1] / maxEm, mat.emissive[2] / maxEm];
    }
    const gltfMat = {
      name: mat.name || ent.id,
      pbrMetallicRoughness: {
        baseColorFactor: [...mat.base_color],
        metallicFactor: mat.metallic,
        roughnessFactor: mat.roughness,
      },
      doubleSided: Boolean(mat.double_sided),
      emissiveFactor,
    };
    if (mat.blend) gltfMat.alphaMode = 'BLEND';
    else if (mat.alpha_cutoff > 0) {
      gltfMat.alphaMode = 'MASK';
      gltfMat.alphaCutoff = mat.alpha_cutoff;
    }
    if (Object.keys(matExt).length) gltfMat.extensions = matExt;
    const matIdx = materials.push(gltfMat) - 1;

    const meshIdx = meshes.push({
      name: ent.id,
      primitives: [{
        attributes: { POSITION: attrs.POSITION, NORMAL: attrs.NORMAL, TEXCOORD_0: attrs.TEXCOORD_0 },
        indices: attrs.indices,
        material: matIdx,
      }],
    }) - 1;

    nodes.push({
      name: ent.id,
      mesh: meshIdx,
      matrix: Array.from(ent.matrix),
    });
  }

  if (!nodes.length) {
    fail('EXPORT_FAILED', 'No exportable geometry found in stage.', 'exportGlb', 'Add at least one mesh entity.');
  }

  const doc = {
    asset: { version: '2.0', generator: 'komyo-stage' },
    ...(extensionsUsed.size ? { extensionsUsed: [...extensionsUsed] } : {}),
    buffers: [{ byteLength: binOffset }],
    bufferViews,
    accessors,
    materials,
    meshes,
    nodes,
    scenes: [{ nodes: nodes.map((_, i) => i) }],
    scene: 0,
  };

  const jsonRaw = new TextEncoder().encode(JSON.stringify(doc));
  const jsonPad = (4 - (jsonRaw.byteLength % 4)) % 4;
  const totalJson = jsonRaw.byteLength + jsonPad;
  const totalLen = 12 + 8 + totalJson + 8 + binOffset;
  const out = new Uint8Array(totalLen);
  const dv = new DataView(out.buffer);
  dv.setUint32(0, 0x46546c67, true);
  dv.setUint32(4, 2, true);
  dv.setUint32(8, totalLen, true);
  dv.setUint32(12, totalJson, true);
  dv.setUint32(16, 0x4e4f534a, true);
  out.set(jsonRaw, 20);
  out.fill(0x20, 20 + jsonRaw.byteLength, 20 + totalJson);
  const binHeader = 20 + totalJson;
  dv.setUint32(binHeader, binOffset, true);
  dv.setUint32(binHeader + 4, 0x004e4942, true);
  let cursor = binHeader + 8;
  for (const chunk of binChunks) {
    out.set(chunk, cursor);
    cursor += chunk.byteLength;
  }
  return out;
}

// ---------------------------------------------------------------------------
// Komyo-Pipe DSL Lexer, Parser & Compact Spec
// ---------------------------------------------------------------------------

export function pipeSpecCompact() {
  return [
    'Komyo-Pipe DSL (RH, +Y up, +Z viewer; nl/; stmts; # or // comments; id = head | verb):',
    '  Prims:  box(w,h,d) rounded_box(w,h,d,r) sphere(r) cylinder(r,h) capsule(r,h) cone(r,h)',
    '          torus(maj,min) torus_knot(p,q,r,tube) tube(pts,r,closed) lathe(pts,segs)',
    '          extrude(pts,depth,bevel) terrain(size,divs,h,seed) plane(w,d) grid(s,d)',
    '          ring(in,out) octahedron(r) icosahedron(r) text3d("TXT",h,d,bevel)',
    '          decal(target,pos,normal,size) load("f.glb|obj|stl|ply") clone(name)',
    '  Place:  place(x,y,z) rot(rx,ry,rz) scale(s|sx,sy,sz) align_y0() place_on(t)',
    '          snap_to(t,side) look_at(x,y,z|id) parent(id) visible(bool) lod(dist,ratio)',
    '  Inst:   array(nx,ny,nz,step=(dx,dy,dz)) scatter(count,radius,seed)',
    '  Mats:   mat("brushed_titanium"|"matte_clay"|"anodized_dark"|"gold"|"chrome"|"glass"|',
    '              "obsidian"|"ceramic"|"neon_cyan"|"neon_amber"|"car_paint"|"velvet"|"crystal"|"holographic")',
    '          mat(color,metal,rough,emissive,alpha,clearcoat,sheen,transmission,ior,iridescence,',
    '              anisotropy,specular,thickness,attenuation,attenuation_dist,',
    '              style="pbr"|"toon"|"hologram"|"water"|"dissolve",style_param,time,',
    '              shader=slot|"plasma"|"energy_shield"|"lava",params=(...),',
    '              tex="checker"|"brick"|"wood"|"marble"|"brushed_metal"|"carbon_fiber"|"hex_grid"|"concrete",tex_scale)',
    '  Mesh:   subdivide(n) simplify(r) smooth(it,lam) csg_union|csg_subtract|csg_intersect(other,res)',
    '          weld(eps) recompute_normals() center() normalize_scale(s) check_manifold()',
    '  Env:    light("studio"|"sunset"|"moon"|"ink") dir_light(dir,color,i) point_light(x,y,z,c,i,r)',
    '          spot_light(pos,dir) area_light(pos,dir,width,height,color,intensity)',
    '          sky("atmospheric"|"sunset"|"night"|"solid"|"studio") ibl("studio"|"sky"|"sunset"|"night",i)',
    '          hdr_studio(i,rot) clip_plane(nx,ny,nz,d) shadow_size(2048) shadow_cascades(3) point_shadow(0)',
    '          fog("linear"|"exp2"|"none",c,near,far,density) bloom(i,thr,rad,mips) tonemap("agx"|"aces"|"neutral"|"reinhard",exp)',
    '          ssao(i,r) ssr(intensity=0.6) oit(true) post_shader("retro_crt") dof(focus,ap,blur)',
    '          fxaa(bool) grade(sat,con,temp) shadow_softness(s) axes(s) grid_lines(s,d) settle_physics(steps)',
    '  View:   play(clip,speed) camera(fov) | frame(target,fill,az,el)',
    '  Assert: assert(in_view(id), clipped(id)==false, coverage(id)>=0.15, grounded(id), watertight(id), raycast_hits(o,d,id))',
  ].join('\n');
}

function tokenizePipe(source) {
  const tokens = [];
  let i = 0, line = 1, col = 1;
  const n = source.length;
  const push = (type, value, l, c) => tokens.push({ type, value, line: l, col: c });

  while (i < n) {
    const ch = source[i];
    if (ch === '\r') { i++; continue; }
    if (ch === '\n') {
      push('SEP', '\n', line, col);
      i++; line++; col = 1;
      continue;
    }
    if (ch === ' ' || ch === '\t') { i++; col++; continue; }
    if (ch === ';') { push('SEP', ';', line, col); i++; col++; continue; }
    if (ch === '/' && source[i + 1] === '/') {
      while (i < n && source[i] !== '\n') { i++; col++; }
      continue;
    }
    if (ch === '#') {
      const hexMatch = /^#([0-9a-fA-F]{3,8})(?![0-9a-zA-Z_])/.exec(source.slice(i));
      const prev = tokens.length ? tokens[tokens.length - 1] : null;
      const inExpr = prev && ['(', ',', '=', '[', 'OP'].includes(prev.type);
      if (hexMatch && inExpr && [3, 4, 6, 8].includes(hexMatch[1].length)) {
        push('HEX', hexMatch[0], line, col);
        i += hexMatch[0].length; col += hexMatch[0].length;
        continue;
      }
      while (i < n && source[i] !== '\n') { i++; col++; }
      continue;
    }
    if (ch === '"' || ch === "'") {
      const quote = ch, startL = line, startC = col;
      i++; col++;
      let str = '';
      while (i < n && source[i] !== quote) {
        if (source[i] === '\\' && i + 1 < n) {
          i++; col++;
          const esc = source[i];
          str += esc === 'n' ? '\n' : esc === 't' ? '\t' : esc;
        } else {
          if (source[i] === '\n') { line++; col = 0; }
          str += source[i];
        }
        i++; col++;
      }
      if (i >= n) {
        fail('PIPE_SYNTAX', `Unterminated string literal at line ${startL}:${startC}.`, `line:${startL}`,
          `Close the string with ${quote}.`);
      }
      i++; col++;
      push('STR', str, startL, startC);
      continue;
    }
    const two = source.slice(i, i + 2);
    if (two === '==' || two === '!=' || two === '>=' || two === '<=') {
      push('OP', two, line, col);
      i += 2; col += 2;
      continue;
    }
    if ('|()=,[],<>'.includes(ch) || ch === '<' || ch === '>') {
      if (ch === '<' || ch === '>') push('OP', ch, line, col);
      else push(ch, ch, line, col);
      i++; col++;
      continue;
    }
    const numMatch = /^-?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?/.exec(source.slice(i));
    if (numMatch && (ch !== '-' || !tokens.length || ['(', ',', '=', '[', 'OP', '|', 'SEP'].includes(tokens[tokens.length - 1].type))) {
      push('NUM', Number(numMatch[0]), line, col);
      i += numMatch[0].length; col += numMatch[0].length;
      continue;
    }
    const idMatch = /^[A-Za-z_][A-Za-z0-9_-]*/.exec(source.slice(i));
    if (idMatch) {
      const word = idMatch[0];
      if (word === 'true' || word === 'false') push('BOOL', word === 'true', line, col);
      else push('IDENT', word, line, col);
      i += word.length; col += word.length;
      continue;
    }
    fail('PIPE_SYNTAX', `Unexpected character "${ch}" at line ${line}:${col}.`, `line:${line}:${col}`,
      'Check Komyo-Pipe syntax (verbs, arguments, quotes, or comments).');
  }
  return tokens;
}

function parsePipe(source) {
  const tokens = tokenizePipe(source);
  let pos = 0;
  const peek = (k = 0) => tokens[pos + k];
  const skipSep = () => { while (pos < tokens.length && tokens[pos].type === 'SEP') pos++; };
  const expect = (type, hint) => {
    const t = tokens[pos];
    if (!t || t.type !== type) {
      const loc = t ? `line ${t.line}:${t.col}` : 'end of script';
      fail('PIPE_SYNTAX', `Expected "${type}" at ${loc}.`, t ? `line:${t.line}:${t.col}` : 'eof', hint || `Insert "${type}".`);
    }
    pos++;
    return t;
  };

  function parseValue() {
    while (peek()?.type === 'SEP') pos++;
    const t = peek();
    if (!t) fail('PIPE_SYNTAX', 'Unexpected end of script while parsing value.', 'eof', 'Complete the expression.');
    if (t.type === 'NUM' || t.type === 'STR' || t.type === 'BOOL' || t.type === 'HEX') {
      pos++;
      return { kind: 'lit', value: t.value, line: t.line, col: t.col };
    }
    if (t.type === '(' || t.type === '[') {
      const close = t.type === '(' ? ')' : ']';
      pos++;
      const items = [];
      while (peek() && peek().type !== close) {
        if (peek().type === 'SEP') { pos++; continue; }
        items.push(parseValue());
        while (peek()?.type === 'SEP') pos++;
        if (peek()?.type === ',') pos++;
      }
      expect(close, `Close tuple/array with "${close}".`);
      return { kind: 'tuple', items, line: t.line, col: t.col };
    }
    if (t.type === 'IDENT') {
      if (peek(1)?.type === '(') return parseCall();
      pos++;
      return { kind: 'ref', name: t.value, line: t.line, col: t.col };
    }
    fail('PIPE_SYNTAX', `Unexpected token "${t.value}" at line ${t.line}:${t.col}.`, `line:${t.line}:${t.col}`,
      'Expected a number, string, hex color, boolean, tuple, or identifier.');
  }

  function parseArgExpr() {
    while (peek()?.type === 'SEP') pos++;
    if (peek()?.type === 'IDENT' && peek(1)?.type === '=') {
      const nameTok = tokens[pos++];
      pos++; // '='
      const val = parseValue();
      return { named: nameTok.value, value: val, line: nameTok.line, col: nameTok.col };
    }
    const left = parseValue();
    if (peek()?.type === 'OP') {
      const opTok = tokens[pos++];
      const right = parseValue();
      return { named: null, value: { kind: 'cmp', op: opTok.value, left, right, line: opTok.line, col: opTok.col }, line: left.line, col: left.col };
    }
    return { named: null, value: left, line: left.line, col: left.col };
  }

  function parseCall() {
    const idTok = expect('IDENT', 'Expected a verb name like box, mat, place, or frame.');
    expect('(', `Call "${idTok.value}(...)" requires parentheses.`);
    const args = [];
    const kwargs = {};
    while (peek() && peek().type !== ')') {
      if (peek().type === 'SEP') { pos++; continue; }
      const entry = parseArgExpr();
      if (entry.named !== null) kwargs[entry.named] = entry.value;
      else args.push(entry.value);
      while (peek()?.type === 'SEP') pos++;
      if (peek()?.type === ',') pos++;
    }
    expect(')', `Close "${idTok.value}(...)" with ")".`);
    return { kind: 'call', name: idTok.value, args, kwargs, line: idTok.line, col: idTok.col };
  }

  const statements = [];
  skipSep();
  while (pos < tokens.length) {
    let binding = null;
    if (peek()?.type === 'IDENT' && peek(1)?.type === '=') {
      binding = tokens[pos].value;
      pos += 2;
    }
    const pipeline = [parseCall()];
    while (peek()?.type === '|') {
      pos++;
      while (peek()?.type === 'SEP') pos++;
      pipeline.push(parseCall());
    }
    statements.push({ binding, pipeline, line: pipeline[0].line, col: pipeline[0].col });
    if (pos < tokens.length && peek().type !== 'SEP') {
      const t = peek();
      fail('PIPE_SYNTAX', `Unexpected token "${t.value}" at line ${t.line}:${t.col}.`, `line:${t.line}:${t.col}`,
        'Separate statements with a newline or ";", or chain verbs with "|".');
    }
    skipSep();
  }
  return statements;
}

function mulberry32(seed) {
  let a = (seed >>> 0) || 1;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

// ---------------------------------------------------------------------------
// Spatial Projection & Diagnostic Helpers
// ---------------------------------------------------------------------------

function round2(n) { return Math.round(n * 100) / 100; }
function round4(n) { return Math.round(n * 10000) / 10000; }

const BOX_EDGES = [
  [0, 1], [1, 3], [3, 2], [2, 0],
  [4, 5], [5, 7], [7, 6], [6, 4],
  [0, 4], [1, 5], [2, 6], [3, 7],
];

function projectWorldBox(wMin, wMax, vp, eye, forward, near) {
  const corners = [
    [wMin[0], wMin[1], wMin[2]],
    [wMax[0], wMin[1], wMin[2]],
    [wMin[0], wMax[1], wMin[2]],
    [wMax[0], wMax[1], wMin[2]],
    [wMin[0], wMin[1], wMax[2]],
    [wMax[0], wMin[1], wMax[2]],
    [wMin[0], wMax[1], wMax[2]],
    [wMax[0], wMax[1], wMax[2]],
  ];
  const depths = corners.map(p => v3Dot(v3Sub(p, eye), forward));
  const clipPlane = Math.max(near, 1e-4);
  let anyInFront = false;
  let anyBehind = false;
  const samplePoints = [];

  for (let i = 0; i < 8; i++) {
    if (depths[i] > clipPlane) {
      anyInFront = true;
      samplePoints.push(corners[i]);
    } else {
      anyBehind = true;
    }
  }
  if (!anyInFront) {
    return { screenBox: null, coveragePct: 0, inView: false, clipped: false, behindCamera: true };
  }
  if (anyBehind) {
    for (const [ia, ib] of BOX_EDGES) {
      const da = depths[ia], db = depths[ib];
      if ((da > clipPlane) !== (db > clipPlane)) {
        const t = (clipPlane - da) / (db - da);
        const a = corners[ia], b = corners[ib];
        samplePoints.push([
          a[0] + (b[0] - a[0]) * t,
          a[1] + (b[1] - a[1]) * t,
          a[2] + (b[2] - a[2]) * t,
        ]);
      }
    }
  }

  let u0 = Infinity, v0 = Infinity, u1 = -Infinity, v1 = -Infinity;
  for (const p of samplePoints) {
    const cx = vp[0] * p[0] + vp[4] * p[1] + vp[8] * p[2] + vp[12];
    const cy = vp[1] * p[0] + vp[5] * p[1] + vp[9] * p[2] + vp[13];
    const cw = vp[3] * p[0] + vp[7] * p[1] + vp[11] * p[2] + vp[15];
    if (cw <= 1e-6) continue;
    const u = (cx / cw + 1) * 0.5;
    const v = (1 - cy / cw) * 0.5;
    if (u < u0) u0 = u; if (u > u1) u1 = u;
    if (v < v0) v0 = v; if (v > v1) v1 = v;
  }

  if (!Number.isFinite(u0)) {
    return { screenBox: null, coveragePct: 0, inView: false, clipped: false, behindCamera: true };
  }
  const inView = u1 > 0 && u0 < 1 && v1 > 0 && v0 < 1;
  const clipped = inView && (u0 < 0 || u1 > 1 || v0 < 0 || v1 > 1 || anyBehind);
  if (!inView) {
    return { screenBox: null, coveragePct: 0, inView: false, clipped: false, behindCamera: false };
  }
  const cu0 = Math.max(0, Math.min(1, u0));
  const cv0 = Math.max(0, Math.min(1, v0));
  const cu1 = Math.max(0, Math.min(1, u1));
  const cv1 = Math.max(0, Math.min(1, v1));
  const coveragePct = round2(Math.max(0, cu1 - cu0) * Math.max(0, cv1 - cv0) * 100);
  return {
    screenBox: [round4(cu0), round4(cv0), round4(cu1), round4(cv1)],
    coveragePct,
    inView: true,
    clipped,
    behindCamera: false,
  };
}

function pointInsideBox(p, min, max) {
  const dx = max[0] - min[0], dy = max[1] - min[1], dz = max[2] - min[2];
  if (dx < 1e-4 || dy < 1e-4 || dz < 1e-4) return false;
  return p[0] > min[0] && p[0] < max[0] &&
         p[1] > min[1] && p[1] < max[1] &&
         p[2] > min[2] && p[2] < max[2];
}

function resolveLight(input, path = 'light') {
  if (typeof input === 'number' && Number.isInteger(input) && input >= 0 && input <= 3) return input;
  if (typeof input === 'string') {
    const idx = LIGHT_PRESETS[input.trim().toLowerCase()];
    if (idx !== undefined) return idx;
  }
  fail(
    'INVALID_LIGHT',
    `Unknown light preset "${input}".`,
    path,
    `Use one of: ${LIGHT_NAMES.join(', ')} (or 0..3).`,
  );
}

// ---------------------------------------------------------------------------
// Zero-Dependency CameraControls (1:1 with web/controls.js, zero static imports)
// ---------------------------------------------------------------------------

function ctrlClamp(v, lo, hi) {
  return v < lo ? lo : v > hi ? hi : v;
}

function ctrlWrapDelta(delta) {
  const twoPi = Math.PI * 2;
  let d = (delta + Math.PI) % twoPi;
  if (d < 0) d += twoPi;
  return d - Math.PI;
}

function ctrlEase(t, mode) {
  const x = ctrlClamp(t, 0, 1);
  if (mode === 'smoothstep') return x * x * (3 - 2 * x);
  if (mode === 'smootherstep') return x * x * x * (x * (x * 6 - 15) + 10);
  if (mode === 'cubic') return x < 0.5 ? 4 * x * x * x : 1 - Math.pow(-2 * x + 2, 3) * 0.5;
  return x;
}

function evalCatmullRomPts(points, t, closed, alpha, out) {
  const n = points.length;
  if (n === 0) { out[0] = 0; out[1] = 0; out[2] = 0; return out; }
  if (n === 1) { out[0] = points[0][0]; out[1] = points[0][1]; out[2] = points[0][2]; return out; }
  if (n === 2) {
    const u = closed ? (((t % 1) + 1) % 1) : ctrlClamp(t, 0, 1);
    const f = closed ? (u < 0.5 ? u * 2 : (1 - u) * 2) : u;
    out[0] = points[0][0] + (points[1][0] - points[0][0]) * f;
    out[1] = points[0][1] + (points[1][1] - points[0][1]) * f;
    out[2] = points[0][2] + (points[1][2] - points[0][2]) * f;
    return out;
  }
  const segCount = closed ? n : n - 1;
  const wt = closed ? (((t % 1) + 1) % 1) : ctrlClamp(t, 0, 1);
  const scaled = wt * segCount;
  const seg = Math.min(segCount - 1, Math.floor(scaled));
  const localU = scaled - seg;
  let p0, p1, p2, p3;
  if (closed) {
    p0 = points[(seg - 1 + n) % n]; p1 = points[seg % n];
    p2 = points[(seg + 1) % n]; p3 = points[(seg + 2) % n];
  } else {
    p1 = points[seg]; p2 = points[seg + 1];
    p0 = seg > 0 ? points[seg - 1] : [2 * p1[0] - p2[0], 2 * p1[1] - p2[1], 2 * p1[2] - p2[2]];
    p3 = seg + 2 < n ? points[seg + 2] : [2 * p2[0] - p1[0], 2 * p2[1] - p1[1], 2 * p2[2] - p1[2]];
  }
  const d01 = Math.max(1e-5, Math.pow(v3Len(v3Sub(p1, p0)), alpha));
  const d12 = Math.max(1e-5, Math.pow(v3Len(v3Sub(p2, p1)), alpha));
  const d23 = Math.max(1e-5, Math.pow(v3Len(v3Sub(p3, p2)), alpha));
  const t0 = 0, t1 = d01, t2 = t1 + d12, t3 = t2 + d23;
  const tp = t1 + ctrlClamp(localU, 0, 1) * (t2 - t1);
  const f01 = (tp - t0) / (t1 - t0), f12 = (tp - t1) / (t2 - t1), f23 = (tp - t2) / (t3 - t2);
  const a1x = p0[0] + (p1[0] - p0[0]) * f01, a1y = p0[1] + (p1[1] - p0[1]) * f01, a1z = p0[2] + (p1[2] - p0[2]) * f01;
  const a2x = p1[0] + (p2[0] - p1[0]) * f12, a2y = p1[1] + (p2[1] - p1[1]) * f12, a2z = p1[2] + (p2[2] - p1[2]) * f12;
  const a3x = p2[0] + (p3[0] - p2[0]) * f23, a3y = p2[1] + (p3[1] - p2[1]) * f23, a3z = p2[2] + (p3[2] - p2[2]) * f23;
  const g02 = (tp - t0) / (t2 - t0), g13 = (tp - t1) / (t3 - t1);
  const b1x = a1x + (a2x - a1x) * g02, b1y = a1y + (a2y - a1y) * g02, b1z = a1z + (a2z - a1z) * g02;
  const b2x = a2x + (a3x - a2x) * g13, b2y = a2y + (a3y - a2y) * g13, b2z = a2z + (a3z - a2z) * g13;
  out[0] = b1x + (b2x - b1x) * f12;
  out[1] = b1y + (b2y - b1y) * f12;
  out[2] = b1z + (b2z - b1z) * f12;
  return out;
}

export class CameraControls {
  constructor(canvasOrStage = null, options = {}) {
    const isStage = Boolean(canvasOrStage && typeof canvasOrStage === 'object' && canvasOrStage.canvas && typeof canvasOrStage.camera === 'function');
    this._stage = isStage ? canvasOrStage : (options.stage || null);
    this.canvas = isStage ? canvasOrStage.canvas : (canvasOrStage || null);
    this.mode = options.mode === 'fly' ? 'fly' : 'orbit';
    this.enabled = options.enabled !== false;
    this.orbit = options.orbit !== false;
    this.pan = options.pan !== false;
    this.zoom = options.zoom !== false;
    this.fly = options.fly !== false;
    this.arrowKeys = options.arrowKeys !== false;
    this.doubleClickFocus = options.doubleClickFocus !== false;
    this.cancelPathOnInput = options.cancelPathOnInput !== false;
    this.autoNearFar = options.autoNearFar !== false;
    this.damping = isFiniteNum(options.damping) ? Math.max(0, options.damping) : 10.0;
    this.spring = Boolean(options.spring);
    this.orbitSpeed = isFiniteNum(options.orbitSpeed) ? options.orbitSpeed : 3.5;
    this.lookSpeed = isFiniteNum(options.lookSpeed) ? options.lookSpeed : 2.2;
    this.panSpeed = isFiniteNum(options.panSpeed) ? options.panSpeed : 1.0;
    this.zoomSpeed = isFiniteNum(options.zoomSpeed) ? options.zoomSpeed : 1.0;
    this.flySpeed = isFiniteNum(options.flySpeed) ? options.flySpeed : 3.5;
    this.flyBoost = isFiniteNum(options.flyBoost) ? options.flyBoost : 2.5;
    this.minDistance = isFiniteNum(options.minDistance) ? Math.max(0.01, options.minDistance) : 0.05;
    this.maxDistance = isFiniteNum(options.maxDistance) ? Math.max(this.minDistance + 0.1, options.maxDistance) : 500;
    this.minPitch = isFiniteNum(options.minPitch) ? options.minPitch : -88 * DEG2RAD;
    this.maxPitch = isFiniteNum(options.maxPitch) ? options.maxPitch : 88 * DEG2RAD;
    this.fovDeg = isFiniteNum(options.fovDeg) ? ctrlClamp(options.fovDeg, 1, 175) : 38;
    this.near = isFiniteNum(options.near) ? Math.max(1e-4, options.near) : 0.05;
    this.far = isFiniteNum(options.far) ? Math.max(1, options.far) : 200;
    this.onPick = typeof options.onPick === 'function' ? options.onPick : null;
    this.onChange = typeof options.onChange === 'function' ? options.onChange : null;

    this.target = [0, 0, 0];
    this.eye = [0, 1.5, 4.0];
    this.distance = 4.27;
    this.yaw = 0;
    this.pitch = 0.36;
    this._goalTarget = [0, 0, 0];
    this._goalEye = [0, 1.5, 4.0];
    this._goalDistance = this.distance;
    this._goalYaw = this.yaw;
    this._goalPitch = this.pitch;
    this._goalFovDeg = this.fovDeg;
    this._velTarget = [0, 0, 0];
    this._velEye = [0, 0, 0];
    this._velDistance = 0;
    this._velYaw = 0;
    this._velPitch = 0;
    this._velFov = 0;
    this._right = [1, 0, 0];
    this._up = [0, 1, 0];
    this._forward = [0, 0, -1];
    this._tmpEye = [0, 0, 0];
    this._tmpTarget = [0, 0, 0];
    this._tmpNext = [0, 0, 0];
    this._tween = null;
    this._path = null;
    this._dirty = true;
    this._disposed = false;
    this._settleRafId = 0;
    this._settleLastNow = 0;
    this._pointers = new Map();
    this._dragMode = null;
    this._keys = new Set();
    this._cleanups = [];
    this._prevTouchAction = null;

    if (options.eye || options.target || isFiniteNum(options.distance) || isFiniteNum(options.yaw) || isFiniteNum(options.yawDeg)) {
      this.setState(options, true);
    } else if (this._stage && this._stage._camera) {
      this.syncFromStage(this._stage, true);
    } else {
      this._recomputeEye();
      this._goalEye = [...this.eye];
    }
    this.saveHome();
    if (this.canvas && typeof this.canvas.addEventListener === 'function') this._bindEvents();
  }

  get isPlayingPath() { return Boolean(this._path && !this._path.paused); }
  get pathProgress() { return (!this._path || this._path.duration <= 0) ? 0 : ctrlClamp(this._path.elapsed / this._path.duration, 0, 1); }
  get isTweening() { return this._tween !== null; }

  setMode(mode) {
    const next = String(mode || 'orbit').trim().toLowerCase();
    if (next !== 'orbit' && next !== 'fly') {
      fail('INVALID_CAMERA', `Unknown camera control mode "${mode}".`, 'controls.mode', 'Use "orbit" or "fly".');
    }
    if (this.mode === next) return this;
    this.mode = next;
    this._zeroVelocities();
    if (next === 'fly') {
      this._goalEye = [...this.eye];
      this._goalYaw = this.yaw;
      this._goalPitch = this.pitch;
    } else {
      this._goalTarget = [...this.target];
      this._goalDistance = this.distance;
      this._goalYaw = this.yaw;
      this._goalPitch = this.pitch;
    }
    this._dirty = true;
    return this;
  }

  getMode() { return this.mode; }

  setKey(code, pressed = true) {
    if (pressed) this._keys.add(code);
    else this._keys.delete(code);
    return this;
  }

  setEnabled(enabled) {
    this.enabled = Boolean(enabled);
    if (!this.enabled) { this._pointers.clear(); this._dragMode = null; this._keys.clear(); }
    return this;
  }

  saveHome() {
    this._home = { target: [...this._goalTarget], distance: this._goalDistance, yaw: this._goalYaw, pitch: this._goalPitch, fovDeg: this._goalFovDeg };
    return this;
  }

  reset(duration = 0.35) {
    if (!this._home) return this;
    return this.focus(this._home.target, this._home.distance, this._home.yaw, this._home.pitch, { duration, fovDeg: this._home.fovDeg });
  }

  syncFromStage(stage = this._stage, immediate = true) {
    if (!stage || !stage._camera) return this;
    const c = stage._camera;
    return this.setState({ eye: c.eye, target: c.target, fovDeg: c.fovDeg, near: c.near, far: c.far }, immediate);
  }

  setState(spec = {}, immediate = true) {
    if (Array.isArray(spec.target) && spec.target.length === 3) {
      this._goalTarget[0] = spec.target[0]; this._goalTarget[1] = spec.target[1]; this._goalTarget[2] = spec.target[2];
    }
    if (Array.isArray(spec.eye) && spec.eye.length === 3) {
      const ox = spec.eye[0] - this._goalTarget[0], oy = spec.eye[1] - this._goalTarget[1], oz = spec.eye[2] - this._goalTarget[2];
      const d = Math.hypot(ox, oy, oz);
      if (d > EPS) {
        this._goalDistance = ctrlClamp(d, this.minDistance, this.maxDistance);
        this._goalPitch = ctrlClamp(Math.asin(ctrlClamp(oy / d, -0.9999, 0.9999)), this.minPitch, this.maxPitch);
        this._goalYaw = Math.atan2(ox, oz);
      }
    }
    if (isFiniteNum(spec.distance)) this._goalDistance = ctrlClamp(spec.distance, this.minDistance, this.maxDistance);
    if (isFiniteNum(spec.yaw)) this._goalYaw = spec.yaw;
    else if (isFiniteNum(spec.yawDeg)) this._goalYaw = spec.yawDeg * DEG2RAD;
    if (isFiniteNum(spec.pitch)) this._goalPitch = ctrlClamp(spec.pitch, this.minPitch, this.maxPitch);
    else if (isFiniteNum(spec.pitchDeg)) this._goalPitch = ctrlClamp(spec.pitchDeg * DEG2RAD, this.minPitch, this.maxPitch);
    if (isFiniteNum(spec.fovDeg)) this._goalFovDeg = ctrlClamp(spec.fovDeg, 1, 175);
    if (isFiniteNum(spec.near)) this.near = Math.max(1e-4, spec.near);
    if (isFiniteNum(spec.far)) this.far = Math.max(this.near + 1e-2, spec.far);
    this._tween = null;
    if (immediate) {
      this.target[0] = this._goalTarget[0]; this.target[1] = this._goalTarget[1]; this.target[2] = this._goalTarget[2];
      this.distance = this._goalDistance; this.yaw = this._goalYaw; this.pitch = this._goalPitch; this.fovDeg = this._goalFovDeg;
      this._zeroVelocities();
      this._recomputeEye();
      this._goalEye = [...this.eye];
    } else {
      const cp = Math.cos(this._goalPitch);
      this._goalEye = [
        this._goalTarget[0] + Math.sin(this._goalYaw) * cp * this._goalDistance,
        this._goalTarget[1] + Math.sin(this._goalPitch) * this._goalDistance,
        this._goalTarget[2] + Math.cos(this._goalYaw) * cp * this._goalDistance,
      ];
    }
    this._dirty = true;
    return this;
  }

  getState() {
    return {
      mode: this.mode,
      eye: [...this.eye], target: [...this.target], distance: this.distance,
      yaw: this.yaw, pitch: this.pitch, yawDeg: this.yaw / DEG2RAD, pitchDeg: this.pitch / DEG2RAD,
      fovDeg: this.fovDeg, near: this.near, far: this.far,
    };
  }

  focus(target, distance, yaw, pitch, opts = {}) {
    let tgt = target, dist = distance, y = yaw, p = pitch, cfg = opts || {};
    if (target && !Array.isArray(target) && typeof target === 'object') {
      cfg = target; tgt = cfg.target; dist = cfg.distance;
      y = isFiniteNum(cfg.yaw) ? cfg.yaw : (isFiniteNum(cfg.yawDeg) ? cfg.yawDeg * DEG2RAD : undefined);
      p = isFiniteNum(cfg.pitch) ? cfg.pitch : (isFiniteNum(cfg.pitchDeg) ? cfg.pitchDeg * DEG2RAD : undefined);
    } else if (cfg) {
      if (!isFiniteNum(y) && isFiniteNum(cfg.yawDeg)) y = cfg.yawDeg * DEG2RAD;
      if (!isFiniteNum(p) && isFiniteNum(cfg.pitchDeg)) p = cfg.pitchDeg * DEG2RAD;
    }
    const toTarget = Array.isArray(tgt) && tgt.length === 3 ? [...tgt] : [...this._goalTarget];
    const toDist = isFiniteNum(dist) ? ctrlClamp(dist, this.minDistance, this.maxDistance) : this._goalDistance;
    const toYaw = isFiniteNum(y) ? (this.yaw + ctrlWrapDelta(y - this.yaw)) : this._goalYaw;
    const toPitch = isFiniteNum(p) ? ctrlClamp(p, this.minPitch, this.maxPitch) : this._goalPitch;
    const toFov = isFiniteNum(cfg.fovDeg) ? ctrlClamp(cfg.fovDeg, 1, 175) : this._goalFovDeg;
    const duration = isFiniteNum(cfg.duration) ? Math.max(0, cfg.duration) : 0.45;
    this._path = null;
    this._goalTarget = [...toTarget]; this._goalDistance = toDist; this._goalYaw = toYaw; this._goalPitch = toPitch; this._goalFovDeg = toFov;
    if (duration <= 0) {
      this.target = [...toTarget]; this.distance = toDist; this.yaw = toYaw; this.pitch = toPitch; this.fovDeg = toFov;
      this._zeroVelocities(); this._recomputeEye(); this._tween = null; this._dirty = true;
      return this;
    }
    this._tween = {
      elapsed: 0, duration, easing: cfg.easing || 'cubic',
      fromTarget: [...this.target], toTarget, fromDistance: this.distance, toDistance: toDist,
      fromYaw: this.yaw, toYaw, fromPitch: this.pitch, toPitch, fromFov: this.fovDeg, toFov,
      onComplete: typeof cfg.onComplete === 'function' ? cfg.onComplete : null,
    };
    this._dirty = true;
    return this;
  }

  playPath(waypoints, { duration = 5.0, loop = false, alpha = 0.5, easing = 'linear', lookAhead = 0.02, onComplete = null } = {}) {
    if (!Array.isArray(waypoints) || waypoints.length < 2) {
      fail('INVALID_CAMERA', 'playPath requires at least 2 waypoints.', 'controls.playPath');
    }
    const eyePoints = [], targetPoints = [], fovs = [];
    let hasTargets = false;
    for (let i = 0; i < waypoints.length; i++) {
      const wp = waypoints[i];
      let e, t = null, f = this.fovDeg;
      if (Array.isArray(wp) && wp.length === 3) {
        e = [...wp];
      } else if (wp && typeof wp === 'object') {
        const rawEye = wp.eye || wp.position;
        if (isFiniteNum(wp.fovDeg)) f = ctrlClamp(wp.fovDeg, 1, 175);
        if (Array.isArray(rawEye) && rawEye.length === 3) {
          e = [...rawEye];
          t = Array.isArray(wp.target) && wp.target.length === 3 ? [...wp.target] : null;
        } else if (Array.isArray(wp.target) && wp.target.length === 3 && isFiniteNum(wp.distance)) {
          const y = isFiniteNum(wp.yaw) ? wp.yaw : (isFiniteNum(wp.yawDeg) ? wp.yawDeg * DEG2RAD : this.yaw);
          const p = ctrlClamp(isFiniteNum(wp.pitch) ? wp.pitch : (isFiniteNum(wp.pitchDeg) ? wp.pitchDeg * DEG2RAD : this.pitch), this.minPitch, this.maxPitch);
          const cp = Math.cos(p);
          t = [...wp.target];
          e = [t[0] + Math.sin(y) * cp * wp.distance, t[1] + Math.sin(p) * wp.distance, t[2] + Math.cos(y) * cp * wp.distance];
        } else {
          fail('INVALID_CAMERA', `Invalid waypoint at index ${i}.`, `controls.playPath[${i}]`);
        }
      } else {
        fail('INVALID_CAMERA', `Invalid waypoint at index ${i}.`, `controls.playPath[${i}]`);
      }
      if (t !== null) hasTargets = true;
      eyePoints.push(e); targetPoints.push(t); fovs.push(f);
    }
    this._tween = null;
    this._path = {
      eyePoints, targetPoints: hasTargets ? targetPoints.map(t => t || [...this.target]) : null, fovs,
      duration: isFiniteNum(duration) && duration > 0 ? duration : 5.0,
      elapsed: 0, loop: Boolean(loop), alpha: ctrlClamp(isFiniteNum(alpha) ? alpha : 0.5, 0, 1),
      easing, lookAhead: ctrlClamp(isFiniteNum(lookAhead) ? lookAhead : 0.02, 0.001, 0.25),
      paused: false, onComplete: typeof onComplete === 'function' ? onComplete : null,
    };
    this._samplePathAt(0);
    this._dirty = true;
    return this;
  }

  pausePath() { if (this._path) this._path.paused = true; return this; }
  resumePath() { if (this._path) this._path.paused = false; return this; }
  stopPath() { this._path = null; return this; }

  lookBy(deltaYaw, deltaPitch) {
    this._interruptAutomation();
    this._goalYaw += deltaYaw;
    this._goalPitch = ctrlClamp(this._goalPitch + deltaPitch, this.minPitch, this.maxPitch);
    if (this.mode === 'fly') this._syncGoalTargetFromFly();
    this._dirty = true;
    return this;
  }

  moveFly(forward = 0, right = 0, up = 0, dt = 1 / 60, boost = false) {
    this._interruptAutomation();
    this._updateBasis();
    const mult = this.flySpeed * (boost ? this.flyBoost : 1.0) * Math.max(0, dt);
    const dx = (this._forward[0] * forward + this._right[0] * right) * mult;
    const dy = (this._forward[1] * forward + this._right[1] * right + up) * mult;
    const dz = (this._forward[2] * forward + this._right[2] * right) * mult;
    if (this.mode === 'fly') {
      this._goalEye[0] += dx; this._goalEye[1] += dy; this._goalEye[2] += dz;
      this._syncGoalTargetFromFly();
    } else {
      this._goalTarget[0] += dx; this._goalTarget[1] += dy; this._goalTarget[2] += dz;
    }
    this._dirty = true;
    return this;
  }

  orbitBy(deltaYaw, deltaPitch) {
    this._interruptAutomation();
    this._goalYaw += deltaYaw;
    this._goalPitch = ctrlClamp(this._goalPitch + deltaPitch, this.minPitch, this.maxPitch);
    this._dirty = true;
    return this;
  }

  panBy(rightUnits, upUnits) {
    this._interruptAutomation();
    this._updateBasis();
    this._goalTarget[0] += this._right[0] * rightUnits + this._up[0] * upUnits;
    this._goalTarget[1] += this._right[1] * rightUnits + this._up[1] * upUnits;
    this._goalTarget[2] += this._right[2] * rightUnits + this._up[2] * upUnits;
    this._dirty = true;
    return this;
  }

  zoomBy(factor) {
    if (!isFiniteNum(factor) || factor <= 0) return this;
    this._interruptAutomation();
    this._goalDistance = ctrlClamp(this._goalDistance * factor, this.minDistance, this.maxDistance);
    this._dirty = true;
    return this;
  }

  update(dt = 1 / 60) {
    if (this._disposed) return false;
    const step = isFiniteNum(dt) ? Math.max(0, dt) : 0;
    let moved = this._dirty;

    if (this._path && !this._path.paused) {
      this._path.elapsed += step;
      let done = false;
      let rawT = this._path.elapsed / this._path.duration;
      if (this._path.loop) rawT = ((rawT % 1) + 1) % 1;
      else if (rawT >= 1) { rawT = 1; done = true; }
      this._samplePathAt(ctrlEase(rawT, this._path.easing));
      moved = true;
      if (done) {
        const cb = this._path.onComplete;
        this._path = null;
        if (cb) cb();
      }
      this._dirty = false;
      if (moved && this.onChange) this.onChange(this);
      return moved;
    }

    if (this._tween) {
      const tw = this._tween;
      tw.elapsed += step;
      const rawT = ctrlClamp(tw.elapsed / tw.duration, 0, 1);
      const u = ctrlEase(rawT, tw.easing);
      for (let k = 0; k < 3; k++) this.target[k] = tw.fromTarget[k] + (tw.toTarget[k] - tw.fromTarget[k]) * u;
      this.distance = tw.fromDistance + (tw.toDistance - tw.fromDistance) * u;
      this.yaw = tw.fromYaw + (tw.toYaw - tw.fromYaw) * u;
      this.pitch = tw.fromPitch + (tw.toPitch - tw.fromPitch) * u;
      this.fovDeg = tw.fromFov + (tw.toFov - tw.fromFov) * u;
      this._goalTarget[0] = this.target[0]; this._goalTarget[1] = this.target[1]; this._goalTarget[2] = this.target[2];
      this._goalDistance = this.distance; this._goalYaw = this.yaw; this._goalPitch = this.pitch; this._goalFovDeg = this.fovDeg;
      this._recomputeEye();
      moved = true;
      if (rawT >= 1) {
        const cb = tw.onComplete;
        this._tween = null;
        this._zeroVelocities();
        if (cb) cb();
      }
      this._dirty = false;
      if (moved && this.onChange) this.onChange(this);
      return moved;
    }

    if (this.enabled && this.fly && this._keys.size > 0 && step > 0) {
      let fwd = 0, side = 0, vert = 0;
      if (this._keys.has('KeyW') || (this.arrowKeys && this._keys.has('ArrowUp'))) fwd += 1;
      if (this._keys.has('KeyS') || (this.arrowKeys && this._keys.has('ArrowDown'))) fwd -= 1;
      if (this._keys.has('KeyD') || (this.arrowKeys && this._keys.has('ArrowRight'))) side += 1;
      if (this._keys.has('KeyA') || (this.arrowKeys && this._keys.has('ArrowLeft'))) side -= 1;
      if (this._keys.has('KeyE') || this._keys.has('Space')) vert += 1;
      if (this._keys.has('KeyQ') || this._keys.has('ControlLeft') || this._keys.has('ControlRight')) vert -= 1;
      if (fwd !== 0 || side !== 0 || vert !== 0) {
        const boost = (this._keys.has('ShiftLeft') || this._keys.has('ShiftRight')) ? this.flyBoost : 1.0;
        const slow = (this._keys.has('AltLeft') || this._keys.has('AltRight')) ? 0.3 : 1.0;
        const scaleDist = this.mode === 'fly' ? 1.0 : Math.max(0.25, this.distance * 0.25);
        const speed = this.flySpeed * boost * slow * scaleDist * Math.min(step, 0.1);
        const norm = 1 / Math.hypot(fwd, side, vert);
        const f = fwd * norm * speed, r = side * norm * speed, u = vert * norm * speed;
        this._updateBasis();
        const dx = this._forward[0] * f + this._right[0] * r;
        const dy = this._forward[1] * f + this._right[1] * r + u;
        const dz = this._forward[2] * f + this._right[2] * r;
        if (this.mode === 'fly') {
          this._goalEye[0] += dx; this._goalEye[1] += dy; this._goalEye[2] += dz;
          this._syncGoalTargetFromFly();
        } else {
          this._goalTarget[0] += dx; this._goalTarget[1] += dy; this._goalTarget[2] += dz;
        }
        moved = true;
      }
    }

    if (this.mode === 'fly') {
      const flyErr = Math.abs(this._goalYaw - this.yaw) + Math.abs(this._goalPitch - this.pitch) +
        Math.abs(this._goalFovDeg - this.fovDeg) +
        Math.abs(this._goalEye[0] - this.eye[0]) + Math.abs(this._goalEye[1] - this.eye[1]) + Math.abs(this._goalEye[2] - this.eye[2]);
      if (flyErr > 1e-6) {
        if (this.damping <= 0 || step <= 0) {
          this.eye[0] = this._goalEye[0]; this.eye[1] = this._goalEye[1]; this.eye[2] = this._goalEye[2];
          this.yaw = this._goalYaw; this.pitch = this._goalPitch; this.fovDeg = this._goalFovDeg;
          this._zeroVelocities();
        } else {
          const k = 1 - Math.exp(-this.damping * step);
          this.eye[0] += (this._goalEye[0] - this.eye[0]) * k;
          this.eye[1] += (this._goalEye[1] - this.eye[1]) * k;
          this.eye[2] += (this._goalEye[2] - this.eye[2]) * k;
          this.yaw += (this._goalYaw - this.yaw) * k;
          this.pitch += (this._goalPitch - this.pitch) * k;
          this.fovDeg += (this._goalFovDeg - this.fovDeg) * k;
        }
        this.pitch = ctrlClamp(this.pitch, this.minPitch, this.maxPitch);
        this._recomputeTargetFromFly();
        moved = true;
      } else if (this._dirty) {
        this._recomputeTargetFromFly();
      }
      this._dirty = false;
      if (moved && this.onChange) this.onChange(this);
      return moved;
    }

    const err = Math.abs(this._goalDistance - this.distance) + Math.abs(this._goalYaw - this.yaw) +
      Math.abs(this._goalPitch - this.pitch) + Math.abs(this._goalFovDeg - this.fovDeg) +
      Math.abs(this._goalTarget[0] - this.target[0]) + Math.abs(this._goalTarget[1] - this.target[1]) + Math.abs(this._goalTarget[2] - this.target[2]);
    if (err > 1e-6) {
      if (this.damping <= 0 || step <= 0) {
        this.target[0] = this._goalTarget[0]; this.target[1] = this._goalTarget[1]; this.target[2] = this._goalTarget[2];
        this.distance = this._goalDistance; this.yaw = this._goalYaw; this.pitch = this._goalPitch; this.fovDeg = this._goalFovDeg;
        this._zeroVelocities();
      } else if (this.spring) {
        const w = this.damping, exp = Math.exp(-w * step);
        const springStep = (cur, goal, vel) => {
          const x = cur - goal;
          return [goal + (x + (vel + w * x) * step) * exp, (vel - (vel + w * x) * w * step) * exp];
        };
        for (let k = 0; k < 3; k++) [this.target[k], this._velTarget[k]] = springStep(this.target[k], this._goalTarget[k], this._velTarget[k]);
        [this.distance, this._velDistance] = springStep(this.distance, this._goalDistance, this._velDistance);
        [this.yaw, this._velYaw] = springStep(this.yaw, this._goalYaw, this._velYaw);
        [this.pitch, this._velPitch] = springStep(this.pitch, this._goalPitch, this._velPitch);
        [this.fovDeg, this._velFov] = springStep(this.fovDeg, this._goalFovDeg, this._velFov);
      } else {
        const k = 1 - Math.exp(-this.damping * step);
        this.target[0] += (this._goalTarget[0] - this.target[0]) * k;
        this.target[1] += (this._goalTarget[1] - this.target[1]) * k;
        this.target[2] += (this._goalTarget[2] - this.target[2]) * k;
        this.distance += (this._goalDistance - this.distance) * k;
        this.yaw += (this._goalYaw - this.yaw) * k;
        this.pitch += (this._goalPitch - this.pitch) * k;
        this.fovDeg += (this._goalFovDeg - this.fovDeg) * k;
      }
      this.distance = ctrlClamp(this.distance, this.minDistance, this.maxDistance);
      this.pitch = ctrlClamp(this.pitch, this.minPitch, this.maxPitch);
      this._recomputeEye();
      moved = true;
    } else if (this._dirty) {
      this._recomputeEye();
    }
    this._dirty = false;
    if (moved && this.onChange) this.onChange(this);
    return moved;
  }

  applyToStage(stage = this._stage) {
    if (!stage || stage._disposed) return this;
    if (stage._camera) {
      stage._camera.eye = [...this.eye];
      stage._camera.target = [...this.target];
      stage._camera.fovDeg = this.fovDeg;
      stage._camera.auto = false;
      stage._camera.preset = null;
      if (typeof stage._updateNearFar === 'function') stage._updateNearFar();
    }
    return this;
  }

  writeCameraView(out19 = new Float32Array(19), aspect) {
    const a = isFiniteNum(aspect) && aspect > 0
      ? aspect
      : (this.canvas ? (this.canvas.width || 640) / Math.max(1, this.canvas.height || 480) : 16 / 9);
    const { view19 } = buildCameraMatrices(this.eye, this.target, this.fovDeg, a, this.near, this.far);
    out19.set(view19);
    return out19;
  }

  dispose() {
    if (this._disposed) return;
    this._disposed = true;
    if (this._settleRafId && typeof cancelAnimationFrame === 'function') {
      cancelAnimationFrame(this._settleRafId);
      this._settleRafId = 0;
    }
    for (const fn of this._cleanups) { try { fn(); } catch { /* ignore */ } }
    this._cleanups = [];
    this._pointers.clear();
    this._keys.clear();
    this._tween = null;
    this._path = null;
    if (this.canvas && this.canvas.style && this._prevTouchAction !== null) {
      this.canvas.style.touchAction = this._prevTouchAction;
      this._prevTouchAction = null;
    }
  }

  _zeroVelocities() {
    this._velTarget[0] = 0; this._velTarget[1] = 0; this._velTarget[2] = 0;
    this._velEye[0] = 0; this._velEye[1] = 0; this._velEye[2] = 0;
    this._velDistance = 0; this._velYaw = 0; this._velPitch = 0; this._velFov = 0;
  }

  _syncGoalTargetFromFly() {
    const cp = Math.cos(this._goalPitch), sp = Math.sin(this._goalPitch);
    this._goalTarget[0] = this._goalEye[0] - Math.sin(this._goalYaw) * cp * this._goalDistance;
    this._goalTarget[1] = this._goalEye[1] - sp * this._goalDistance;
    this._goalTarget[2] = this._goalEye[2] - Math.cos(this._goalYaw) * cp * this._goalDistance;
  }

  _recomputeTargetFromFly() {
    const cp = Math.cos(this.pitch), sp = Math.sin(this.pitch);
    this.target[0] = this.eye[0] - Math.sin(this.yaw) * cp * this.distance;
    this.target[1] = this.eye[1] - sp * this.distance;
    this.target[2] = this.eye[2] - Math.cos(this.yaw) * cp * this.distance;
    this._goalTarget[0] = this.target[0]; this._goalTarget[1] = this.target[1]; this._goalTarget[2] = this.target[2];
    if (this.autoNearFar) {
      this.near = Math.max(0.01, Math.min(this.distance * 0.05, 1.0));
      this.far = Math.max(this.distance * 25, 200);
    }
    this._updateBasis();
  }

  _interruptAutomation() {
    this._tween = null;
    if (this.cancelPathOnInput) this._path = null;
  }

  _recomputeEye() {
    const cp = Math.cos(this.pitch), sp = Math.sin(this.pitch);
    this.eye[0] = this.target[0] + Math.sin(this.yaw) * cp * this.distance;
    this.eye[1] = this.target[1] + sp * this.distance;
    this.eye[2] = this.target[2] + Math.cos(this.yaw) * cp * this.distance;
    if (this.autoNearFar) {
      this.near = Math.max(0.01, Math.min(this.distance * 0.05, 1.0));
      this.far = Math.max(this.distance * 25, 200);
    }
    this._updateBasis();
  }

  _updateBasis() {
    const f = v3Norm(v3Sub(this.target, this.eye));
    if (v3Len(f) > EPS) { this._forward[0] = f[0]; this._forward[1] = f[1]; this._forward[2] = f[2]; }
    const worldUp = Math.abs(this._forward[1]) > 0.999 ? [0, 0, -1] : [0, 1, 0];
    const r = v3Norm(v3Cross(this._forward, worldUp));
    const u = v3Cross(r, this._forward);
    this._right[0] = r[0]; this._right[1] = r[1]; this._right[2] = r[2];
    this._up[0] = u[0]; this._up[1] = u[1]; this._up[2] = u[2];
  }

  _samplePathAt(t) {
    const p = this._path;
    evalCatmullRomPts(p.eyePoints, t, p.loop, p.alpha, this._tmpEye);
    if (p.targetPoints) {
      evalCatmullRomPts(p.targetPoints, t, p.loop, p.alpha, this._tmpTarget);
    } else {
      const nt = p.loop ? (t + p.lookAhead) % 1 : Math.min(1, t + p.lookAhead);
      if (!p.loop && nt <= t + 1e-5) {
        evalCatmullRomPts(p.eyePoints, Math.max(0, t - p.lookAhead), false, p.alpha, this._tmpNext);
        this._tmpTarget[0] = 2 * this._tmpEye[0] - this._tmpNext[0];
        this._tmpTarget[1] = 2 * this._tmpEye[1] - this._tmpNext[1];
        this._tmpTarget[2] = 2 * this._tmpEye[2] - this._tmpNext[2];
      } else {
        evalCatmullRomPts(p.eyePoints, nt, p.loop, p.alpha, this._tmpTarget);
      }
    }
    const sc = p.loop ? p.fovs.length : p.fovs.length - 1;
    const scaled = t * sc;
    const i0 = Math.min(p.fovs.length - 1, Math.floor(scaled));
    const i1 = p.loop ? (i0 + 1) % p.fovs.length : Math.min(p.fovs.length - 1, i0 + 1);
    this.fovDeg = p.fovs[i0] + (p.fovs[i1] - p.fovs[i0]) * (scaled - i0);
    this._goalFovDeg = this.fovDeg;
    this.eye = [...this._tmpEye];
    this.target = [...this._tmpTarget];
    const off = v3Sub(this.eye, this.target);
    const d = v3Len(off);
    if (d > EPS) {
      this.distance = ctrlClamp(d, this.minDistance, this.maxDistance);
      this.pitch = ctrlClamp(Math.asin(ctrlClamp(off[1] / d, -0.9999, 0.9999)), this.minPitch, this.maxPitch);
      this.yaw = Math.atan2(off[0], off[2]);
    }
    this._goalTarget = [...this.target]; this._goalDistance = this.distance; this._goalYaw = this.yaw; this._goalPitch = this.pitch;
    this._updateBasis();
  }

  _notifyInstantRender() {
    const st = this._stage;
    if (!st || st._disposed || !st._hasContent || st._rafId) return;
    this.update(1 / 60);
    this.applyToStage(st);
    st.render();
    if (this._settleRafId || typeof requestAnimationFrame !== 'function') return;
    this._settleLastNow = 0;
    const settle = now => {
      this._settleRafId = 0;
      if (this._disposed || !st || st._disposed || !st._hasContent || st._rafId) return;
      const dt = this._settleLastNow ? ctrlClamp((now - this._settleLastNow) / 1000, 1 / 240, 0.05) : 1 / 60;
      this._settleLastNow = now;
      const changed = this.update(dt);
      if (changed) { this.applyToStage(st); st.render(); }
      if (changed || this._keys.size > 0 || this._tween !== null || this.isPlayingPath) {
        this._settleRafId = requestAnimationFrame(settle);
      } else {
        this._settleLastNow = 0;
      }
    };
    this._settleRafId = requestAnimationFrame(settle);
  }

  _bindEvents() {
    const el = this.canvas;
    if (el.style) { this._prevTouchAction = el.style.touchAction || ''; el.style.touchAction = 'none'; }
    const spanMid = () => {
      const [a, b] = this._pointers.values();
      return { span: Math.max(1, Math.hypot(a.clientX - b.clientX, a.clientY - b.clientY)), mx: (a.clientX + b.clientX) * 0.5, my: (a.clientY + b.clientY) * 0.5 };
    };
    const onDown = e => {
      if (!this.enabled || this._disposed || this._pointers.size >= 2) return;
      if (e.button === 2 || e.button === 1 || (e.button === 0 && e.shiftKey)) {
        if (!this.pan) return;
        this._dragMode = 'pan';
      } else if (e.button === 0) {
        if (!this.orbit && !(e.pointerType === 'touch' && (this.zoom || this.pan))) return;
        this._dragMode = this.orbit ? 'orbit' : null;
      } else return;
      el.setPointerCapture?.(e.pointerId);
      this._pointers.set(e.pointerId, { clientX: e.clientX, clientY: e.clientY });
      this._interruptAutomation();
    };
    const onMove = e => {
      const prev = this._pointers.get(e.pointerId);
      if (!prev || !this.enabled || this._disposed) return;
      const hadTwo = this._pointers.size === 2;
      const before = hadTwo ? spanMid() : null;
      this._pointers.set(e.pointerId, { clientX: e.clientX, clientY: e.clientY });
      const minDim = Math.max(1, Math.min(el.clientWidth || el.width || 640, el.clientHeight || el.height || 480));
      if (hadTwo) {
        const after = spanMid();
        if (this.zoom && after.span > 0) this.zoomBy(Math.pow(before.span / after.span, this.zoomSpeed));
        if (this.pan) {
          const k = (2 * this._goalDistance * Math.tan(this._goalFovDeg * DEG2RAD * 0.5) * this.panSpeed) / minDim;
          this.panBy(-(after.mx - before.mx) * k, (after.my - before.my) * k);
        }
        this._notifyInstantRender();
        return;
      }
      const dx = e.clientX - prev.clientX, dy = e.clientY - prev.clientY;
      if (this._dragMode === 'orbit' && this.mode === 'fly' && this.fly) {
        this.lookBy(-dx * (this.lookSpeed / minDim), -dy * (this.lookSpeed / minDim));
        this._notifyInstantRender();
      } else if (this._dragMode === 'orbit' && this.orbit) {
        this.orbitBy(-dx * (this.orbitSpeed / minDim), dy * (this.orbitSpeed / minDim));
        this._notifyInstantRender();
      } else if (this._dragMode === 'pan' && this.pan) {
        const k = (2 * this._goalDistance * Math.tan(this._goalFovDeg * DEG2RAD * 0.5) * this.panSpeed) / minDim;
        if (this.mode === 'fly') {
          this._updateBasis();
          this._goalEye[0] += -this._right[0] * dx * k + this._up[0] * dy * k;
          this._goalEye[1] += -this._right[1] * dx * k + this._up[1] * dy * k;
          this._goalEye[2] += -this._right[2] * dx * k + this._up[2] * dy * k;
          this._syncGoalTargetFromFly();
          this._dirty = true;
        } else {
          this.panBy(-dx * k, dy * k);
        }
        this._notifyInstantRender();
      }
    };
    const onUp = e => { this._pointers.delete(e.pointerId); if (!this._pointers.size) this._dragMode = null; };
    const onWheel = e => {
      if (!this.enabled || !this.zoom || this._disposed) return;
      e.preventDefault();
      const units = e.deltaMode === 1 ? 16 : e.deltaMode === 2 ? (el.clientHeight || 480) : 1;
      this.zoomBy(Math.exp(e.deltaY * units * (e.ctrlKey ? 0.008 : 0.0015) * this.zoomSpeed));
      this._notifyInstantRender();
    };
    const onContext = e => { if (this.enabled && this.pan) e.preventDefault(); };
    const onDblClick = e => {
      if (!this.enabled || !this.doubleClickFocus || this._disposed) return;
      const rect = el.getBoundingClientRect ? el.getBoundingClientRect() : { left: 0, top: 0, width: el.width || 1, height: el.height || 1 };
      const px = ((e.clientX - rect.left) / Math.max(1, rect.width || el.width || 1)) * (el.width || rect.width || 1);
      const py = ((e.clientY - rect.top) / Math.max(1, rect.height || el.height || 1)) * (el.height || rect.height || 1);
      let hit = null;
      if (this.onPick) hit = this.onPick(px, py, e);
      else if (this._stage && typeof this._stage.pick === 'function') {
        try { hit = this._stage.pick(px, py); } catch { hit = null; }
      }
      if (hit && Array.isArray(hit.point) && hit.point.length === 3) {
        const td = ctrlClamp(Math.min(this.distance * 0.72, Math.max(hit.distance * 0.65, this.minDistance * 4)), this.minDistance, this.maxDistance);
        this.focus(hit.point, td, this.yaw, this.pitch, { duration: 0.42 });
      } else if (this._home) {
        this.reset(0.42);
      }
      this._notifyInstantRender();
    };
    const onKeyDown = e => {
      if (!this.enabled || !this.fly || this._disposed || e.metaKey || e.ctrlKey) return;
      const tag = String(e.target?.tagName || '').toUpperCase();
      if (tag === 'INPUT' || tag === 'TEXTAREA' || tag === 'SELECT' || e.target?.isContentEditable) return;
      this._keys.add(e.code);
      if (this.cancelPathOnInput && ['KeyW', 'KeyA', 'KeyS', 'KeyD', 'KeyQ', 'KeyE'].includes(e.code)) {
        this._path = null; this._tween = null;
      }
      this._notifyInstantRender();
    };
    const onKeyUp = e => { this._keys.delete(e.code); };
    const onBlur = () => { this._keys.clear(); this._pointers.clear(); this._dragMode = null; };
    el.addEventListener('pointerdown', onDown);
    el.addEventListener('pointermove', onMove);
    el.addEventListener('pointerup', onUp);
    el.addEventListener('pointercancel', onUp);
    el.addEventListener('lostpointercapture', onUp);
    el.addEventListener('wheel', onWheel, { passive: false });
    el.addEventListener('contextmenu', onContext);
    el.addEventListener('dblclick', onDblClick);
    const win = typeof globalThis.addEventListener === 'function' ? globalThis : null;
    if (win) { win.addEventListener('keydown', onKeyDown); win.addEventListener('keyup', onKeyUp); win.addEventListener('blur', onBlur); }
    this._cleanups.push(() => {
      el.removeEventListener('pointerdown', onDown); el.removeEventListener('pointermove', onMove);
      el.removeEventListener('pointerup', onUp); el.removeEventListener('pointercancel', onUp);
      el.removeEventListener('lostpointercapture', onUp); el.removeEventListener('wheel', onWheel);
      el.removeEventListener('contextmenu', onContext); el.removeEventListener('dblclick', onDblClick);
      if (win) { win.removeEventListener('keydown', onKeyDown); win.removeEventListener('keyup', onKeyUp); win.removeEventListener('blur', onBlur); }
    });
  }
}

export class FlyControls extends CameraControls {
  constructor(canvasOrStage = null, options = {}) {
    super(canvasOrStage, { ...options, mode: 'fly', fly: true });
  }
}

const STAGE_GIZMO_AXES = Object.freeze([
  Object.freeze({ name: 'x', idx: 0, dir: [1, 0, 0], t1: [0, 1, 0], t2: [0, 0, 1], color: [1.0, 0.16, 0.16, 1.0] }),
  Object.freeze({ name: 'y', idx: 1, dir: [0, 1, 0], t1: [0, 0, 1], t2: [1, 0, 0], color: [0.16, 1.0, 0.28, 1.0] }),
  Object.freeze({ name: 'z', idx: 2, dir: [0, 0, 1], t1: [1, 0, 0], t2: [0, 1, 0], color: [0.2, 0.52, 1.0, 1.0] }),
]);

const STAGE_GIZMO_HILITE = Object.freeze([1.0, 0.95, 0.25, 1.0]);

function stageInvert3x3(m) {
  const a00 = m[0], a01 = m[4], a02 = m[8];
  const a10 = m[1], a11 = m[5], a12 = m[9];
  const a20 = m[2], a21 = m[6], a22 = m[10];
  const b01 = a22 * a11 - a12 * a21;
  const b11 = -a22 * a10 + a12 * a20;
  const b21 = a21 * a10 - a11 * a20;
  const det = a00 * b01 + a01 * b11 + a02 * b21;
  if (Math.abs(det) < 1e-10) return null;
  const inv = 1 / det;
  return [
    b01 * inv, (-a22 * a01 + a02 * a21) * inv, (a12 * a01 - a02 * a11) * inv,
    b11 * inv, (a22 * a00 - a02 * a20) * inv, (-a12 * a00 + a02 * a10) * inv,
    b21 * inv, (-a21 * a00 + a01 * a20) * inv, (a11 * a00 - a01 * a10) * inv,
  ];
}

function stageRaySegDist(ro, rd, a, b) {
  const ux = b[0] - a[0], uy = b[1] - a[1], uz = b[2] - a[2];
  const wx = a[0] - ro[0], wy = a[1] - ro[1], wz = a[2] - ro[2];
  const B = rd[0] * ux + rd[1] * uy + rd[2] * uz;
  const C = ux * ux + uy * uy + uz * uz;
  const D = rd[0] * wx + rd[1] * wy + rd[2] * wz;
  const E = ux * wx + uy * wy + uz * wz;
  const denom = C - B * B;
  const tSeg = denom < 1e-8 ? 0 : ctrlClamp((B * D - E) / denom, 0, 1);
  const px = a[0] + ux * tSeg, py = a[1] + uy * tSeg, pz = a[2] + uz * tSeg;
  const sRay = Math.max(0, (px - ro[0]) * rd[0] + (py - ro[1]) * rd[1] + (pz - ro[2]) * rd[2]);
  return Math.hypot(px - (ro[0] + rd[0] * sRay), py - (ro[1] + rd[1] * sRay), pz - (ro[2] + rd[2] * sRay));
}

function stageClosestAxisParam(ro, rd, origin, axisDir) {
  const wx = ro[0] - origin[0], wy = ro[1] - origin[1], wz = ro[2] - origin[2];
  const b = rd[0] * axisDir[0] + rd[1] * axisDir[1] + rd[2] * axisDir[2];
  const d = rd[0] * wx + rd[1] * wy + rd[2] * wz;
  const e = axisDir[0] * wx + axisDir[1] * wy + axisDir[2] * wz;
  const denom = 1 - b * b;
  return denom < 1e-6 ? e : (e - b * d) / denom;
}

function stageRayPlaneHit(ro, rd, origin, normal) {
  const denom = rd[0] * normal[0] + rd[1] * normal[1] + rd[2] * normal[2];
  if (Math.abs(denom) < 1e-6) return null;
  const num = (origin[0] - ro[0]) * normal[0] + (origin[1] - ro[1]) * normal[1] + (origin[2] - ro[2]) * normal[2];
  const t = num / denom;
  return t > 0 ? [ro[0] + rd[0] * t, ro[1] + rd[1] * t, ro[2] + rd[2] * t] : null;
}

export class TransformGizmo {
  constructor(stage, { mode = 'translate', size = 1.0, slot = 250 } = {}) {
    if (!stage || !stage.viewer) {
      fail('INVALID_GIZMO', 'TransformGizmo requires a live Stage instance.', 'gizmo');
    }
    this.stage = stage;
    this.mode = ['translate', 'rotate', 'scale'].includes(mode) ? mode : 'translate';
    this.size = isFiniteNum(size) && size > 0 ? size : 1.0;
    this.slot = Number.isInteger(slot) && slot >= 0 && slot < 256 ? slot : 250;
    this.entityId = null;
    this._activeAxis = null;
    this._drag = null;
    this._disposed = false;
  }

  attach(entityId) {
    if (this._disposed) return this;
    if (!this.stage._byId?.has(entityId)) {
      fail('UNKNOWN_ENTITY', `TransformGizmo.attach: unknown entity "${entityId}".`, 'gizmo.attach');
    }
    this.entityId = entityId;
    this._drag = null;
    this._activeAxis = null;
    this.update();
    return this;
  }

  detach() {
    this.entityId = null;
    this._drag = null;
    this._activeAxis = null;
    if (!this._disposed && typeof this.stage?.viewer?.setLineBatch === 'function') {
      try { this.stage.viewer.setLineBatch(this.slot, new Float32Array(0)); } catch { /* ignore */ }
    }
    return this;
  }

  setMode(mode) {
    const next = String(mode || '').trim().toLowerCase();
    if (next !== 'translate' && next !== 'rotate' && next !== 'scale') {
      fail('INVALID_GIZMO', `Invalid TransformGizmo mode "${mode}".`, 'gizmo.mode', 'Use "translate", "rotate", or "scale".');
    }
    this.mode = next;
    this._drag = null;
    this._activeAxis = null;
    this.update();
    return this;
  }

  setSize(size) {
    if (!isFiniteNum(size) || size <= 0) {
      fail('INVALID_GIZMO', 'TransformGizmo size must be > 0.', 'gizmo.size');
    }
    this.size = size;
    this.update();
    return this;
  }

  _entityOrigin() {
    const ent = this.entityId ? this.stage._byId?.get(this.entityId) : null;
    if (!ent) return null;
    return ent.matrix && ent.matrix.length >= 15
      ? [ent.matrix[12], ent.matrix[13], ent.matrix[14]]
      : [ent.at[0], ent.at[1], ent.at[2]];
  }

  _ndcToRay(ndcX, ndcY) {
    const cam = this.stage._camera;
    const eye = cam.eye, tgt = cam.target;
    const f = v3Norm(v3Sub(tgt, eye));
    const worldUp = Math.abs(f[1]) > 0.999 ? [0, 0, -1] : [0, 1, 0];
    const r = v3Norm(v3Cross(f, worldUp));
    const u = v3Cross(r, f);
    const aspect = typeof this.stage._aspect === 'function' ? this.stage._aspect() : 4 / 3;
    const tanY = Math.tan(ctrlClamp(cam.fovDeg, 1, 175) * DEG2RAD * 0.5);
    const tanX = tanY * aspect;
    const dir = v3Norm([
      f[0] + r[0] * (ndcX * tanX) + u[0] * (ndcY * tanY),
      f[1] + r[1] * (ndcX * tanX) + u[1] * (ndcY * tanY),
      f[2] + r[2] * (ndcX * tanX) + u[2] * (ndcY * tanY),
    ]);
    return { origin: [...eye], dir };
  }

  hitAxis(ndcX, ndcY) {
    if (this._disposed || !this.entityId) return null;
    const O = this._entityOrigin();
    if (!O) return null;
    const { origin: ro, dir: rd } = this._ndcToRay(ndcX, ndcY);
    const camDist = v3Len(v3Sub(ro, O));
    const L = this.size;
    let bestAxis = null;
    let bestDist = Math.max(0.14 * L, camDist * 0.05);
    if (this.mode === 'rotate') {
      const ringR = 0.85 * L;
      for (const ax of STAGE_GIZMO_AXES) {
        const hit = stageRayPlaneHit(ro, rd, O, ax.dir);
        if (!hit) continue;
        const d = Math.abs(v3Len(v3Sub(hit, O)) - ringR);
        if (d < bestDist) { bestDist = d; bestAxis = ax.name; }
      }
      return bestAxis;
    }
    for (const ax of STAGE_GIZMO_AXES) {
      const a = [O[0] + ax.dir[0] * 0.05 * L, O[1] + ax.dir[1] * 0.05 * L, O[2] + ax.dir[2] * 0.05 * L];
      const b = [O[0] + ax.dir[0] * 1.08 * L, O[1] + ax.dir[1] * 1.08 * L, O[2] + ax.dir[2] * 1.08 * L];
      const d = stageRaySegDist(ro, rd, a, b);
      if (d < bestDist) { bestDist = d; bestAxis = ax.name; }
    }
    return bestAxis;
  }

  beginDrag(ndcX, ndcY, axisOverride = null) {
    if (this._disposed || !this.entityId) return null;
    const ent = this.stage._byId?.get(this.entityId);
    if (!ent) return null;
    const axisName = axisOverride || this.hitAxis(ndcX, ndcY);
    const ax = STAGE_GIZMO_AXES.find(a => a.name === axisName);
    if (!ax) return null;
    const O = this._entityOrigin();
    const { origin: ro, dir: rd } = this._ndcToRay(ndcX, ndcY);
    let t0 = 0;
    if (this.mode === 'rotate') {
      const hit = stageRayPlaneHit(ro, rd, O, ax.dir);
      if (hit) {
        const p = v3Sub(hit, O);
        t0 = Math.atan2(p[0] * ax.t2[0] + p[1] * ax.t2[1] + p[2] * ax.t2[2], p[0] * ax.t1[0] + p[1] * ax.t1[1] + p[2] * ax.t1[2]);
      } else {
        t0 = ndcX * Math.PI;
      }
    } else {
      t0 = stageClosestAxisParam(ro, rd, O, ax.dir);
    }
    let parentInv = null;
    if (ent.parent) {
      const pEnt = this.stage._byId?.get(ent.parent);
      if (pEnt?.matrix) parentInv = stageInvert3x3(pEnt.matrix);
    }
    this._drag = { ax, startOrigin: O, startAt: [...ent.at], startRotDeg: [...ent.rotDeg], startScale: [...ent.scale], t0, parentInv };
    this._activeAxis = ax.name;
    this.update();
    return ax.name;
  }

  dragTo(ndcX, ndcY) {
    if (this._disposed || !this._drag || !this.entityId) return null;
    const ent = this.stage._byId?.get(this.entityId);
    if (!ent) return null;
    const d = this._drag, ax = d.ax;
    const { origin: ro, dir: rd } = this._ndcToRay(ndcX, ndcY);
    let delta = 0;
    if (this.mode === 'rotate') {
      const hit = stageRayPlaneHit(ro, rd, d.startOrigin, ax.dir);
      let t1;
      if (hit) {
        const p = v3Sub(hit, d.startOrigin);
        t1 = Math.atan2(p[0] * ax.t2[0] + p[1] * ax.t2[1] + p[2] * ax.t2[2], p[0] * ax.t1[0] + p[1] * ax.t1[1] + p[2] * ax.t1[2]);
      } else {
        t1 = ndcX * Math.PI;
      }
      delta = ctrlWrapDelta(t1 - d.t0) / DEG2RAD;
      const nextRot = [...d.startRotDeg];
      nextRot[ax.idx] += delta;
      this.stage.move(this.entityId, { rotDeg: nextRot });
    } else if (this.mode === 'scale') {
      delta = stageClosestAxisParam(ro, rd, d.startOrigin, ax.dir) - d.t0;
      const nextScale = [...d.startScale];
      nextScale[ax.idx] = d.startScale[ax.idx] * Math.max(0.05, 1 + delta / Math.max(0.1, this.size));
      this.stage.move(this.entityId, { scale: nextScale });
    } else {
      delta = stageClosestAxisParam(ro, rd, d.startOrigin, ax.dir) - d.t0;
      const wx = ax.dir[0] * delta, wy = ax.dir[1] * delta, wz = ax.dir[2] * delta;
      let lx = wx, ly = wy, lz = wz;
      if (d.parentInv) {
        const inv = d.parentInv;
        lx = inv[0] * wx + inv[1] * wy + inv[2] * wz;
        ly = inv[3] * wx + inv[4] * wy + inv[5] * wz;
        lz = inv[6] * wx + inv[7] * wy + inv[8] * wz;
      }
      this.stage.move(this.entityId, { at: [d.startAt[0] + lx, d.startAt[1] + ly, d.startAt[2] + lz] });
    }
    this.update();
    return { axis: ax.name, delta, at: [...ent.at], rotDeg: [...ent.rotDeg], scale: [...ent.scale] };
  }

  endDrag() {
    this._drag = null;
    this._activeAxis = null;
    this.update();
    return this;
  }

  update() {
    if (this._disposed || typeof this.stage?.viewer?.setLineBatch !== 'function') return this;
    const O = this._entityOrigin();
    if (!O) {
      try { this.stage.viewer.setLineBatch(this.slot, new Float32Array(0)); } catch { /* ignore */ }
      return this;
    }
    const L = this.size;
    const verts = [];
    const pushSeg = (ax, ay, az, bx, by, bz, col) => {
      verts.push(ax, ay, az, col[0], col[1], col[2], col[3], bx, by, bz, col[0], col[1], col[2], col[3]);
    };
    if (this.mode === 'rotate') {
      const segs = 32, r = 0.85 * L, twoPi = Math.PI * 2;
      for (const ax of STAGE_GIZMO_AXES) {
        const col = this._activeAxis === ax.name ? STAGE_GIZMO_HILITE : ax.color;
        for (let i = 0; i < segs; i++) {
          const a0 = (i / segs) * twoPi, a1 = ((i + 1) / segs) * twoPi;
          const c0 = Math.cos(a0) * r, s0 = Math.sin(a0) * r, c1 = Math.cos(a1) * r, s1 = Math.sin(a1) * r;
          pushSeg(
            O[0] + ax.t1[0] * c0 + ax.t2[0] * s0, O[1] + ax.t1[1] * c0 + ax.t2[1] * s0, O[2] + ax.t1[2] * c0 + ax.t2[2] * s0,
            O[0] + ax.t1[0] * c1 + ax.t2[0] * s1, O[1] + ax.t1[1] * c1 + ax.t2[1] * s1, O[2] + ax.t1[2] * c1 + ax.t2[2] * s1,
            col,
          );
        }
      }
    } else {
      const thick = 0.012 * L;
      for (const ax of STAGE_GIZMO_AXES) {
        const col = this._activeAxis === ax.name ? STAGE_GIZMO_HILITE : ax.color;
        const tipScale = this.mode === 'scale' ? 0.9 * L : L;
        const tx = O[0] + ax.dir[0] * tipScale, ty = O[1] + ax.dir[1] * tipScale, tz = O[2] + ax.dir[2] * tipScale;
        for (const [o1, o2] of [[0, 0], [thick, 0], [-thick, 0], [0, thick], [0, -thick]]) {
          const ox = ax.t1[0] * o1 + ax.t2[0] * o2, oy = ax.t1[1] * o1 + ax.t2[1] * o2, oz = ax.t1[2] * o1 + ax.t2[2] * o2;
          pushSeg(O[0] + ox, O[1] + oy, O[2] + oz, tx + ox, ty + oy, tz + oz, col);
        }
        if (this.mode === 'translate') {
          const base = 0.8 * L, rad = 0.095 * L;
          const bx0 = O[0] + ax.dir[0] * base, by0 = O[1] + ax.dir[1] * base, bz0 = O[2] + ax.dir[2] * base;
          const fins = [
            [bx0 + ax.t1[0] * rad, by0 + ax.t1[1] * rad, bz0 + ax.t1[2] * rad],
            [bx0 - ax.t1[0] * rad, by0 - ax.t1[1] * rad, bz0 - ax.t1[2] * rad],
            [bx0 + ax.t2[0] * rad, by0 + ax.t2[1] * rad, bz0 + ax.t2[2] * rad],
            [bx0 - ax.t2[0] * rad, by0 - ax.t2[1] * rad, bz0 - ax.t2[2] * rad],
          ];
          for (const f of fins) pushSeg(f[0], f[1], f[2], tx, ty, tz, col);
          pushSeg(fins[0][0], fins[0][1], fins[0][2], fins[2][0], fins[2][1], fins[2][2], col);
          pushSeg(fins[2][0], fins[2][1], fins[2][2], fins[1][0], fins[1][1], fins[1][2], col);
          pushSeg(fins[1][0], fins[1][1], fins[1][2], fins[3][0], fins[3][1], fins[3][2], col);
          pushSeg(fins[3][0], fins[3][1], fins[3][2], fins[0][0], fins[0][1], fins[0][2], col);
        } else {
          const h = 0.075 * L, corners = [];
          for (const s0 of [-h, h]) for (const s1 of [-h, h]) for (const s2 of [-h, h]) {
            corners.push([
              tx + ax.dir[0] * s0 + ax.t1[0] * s1 + ax.t2[0] * s2,
              ty + ax.dir[1] * s0 + ax.t1[1] * s1 + ax.t2[1] * s2,
              tz + ax.dir[2] * s0 + ax.t1[2] * s1 + ax.t2[2] * s2,
            ]);
          }
          for (const [i, j] of [[0,1],[2,3],[4,5],[6,7],[0,2],[1,3],[4,6],[5,7],[0,4],[1,5],[2,6],[3,7]]) {
            pushSeg(corners[i][0], corners[i][1], corners[i][2], corners[j][0], corners[j][1], corners[j][2], col);
          }
        }
      }
    }
    this.stage.viewer.setLineBatch(this.slot, new Float32Array(verts));
    return this;
  }

  dispose() {
    if (this._disposed) return;
    this.detach();
    this._disposed = true;
  }
}

// ---------------------------------------------------------------------------
// KSL: Fluent Komyo Shader Language Node-Graph Builder (GLSL 300 es + WGSL)
// ---------------------------------------------------------------------------

function kslExpr(op, deps = []) {
  const node = {
    _ksl: true,
    op,
    deps,
    add(b) { return KSL.add(node, b); },
    sub(b) { return KSL.sub(node, b); },
    mul(b) { return KSL.mul(node, b); },
    div(b) { return KSL.div(node, b); },
    pow(b) { return KSL.pow(node, b); },
    mod(b) { return KSL.mod(node, b); },
    min(b) { return KSL.min(node, b); },
    max(b) { return KSL.max(node, b); },
    clamp(lo, hi) { return KSL.clamp(node, lo, hi); },
    mix(b, t) { return KSL.mix(node, b, t); },
    step(edge) { return KSL.step(edge, node); },
    dot(b) { return KSL.dot(node, b); },
    cross(b) { return KSL.cross(node, b); },
    reflect(n) { return KSL.reflect(node, n); },
    sin() { return KSL.sin(node); },
    cos() { return KSL.cos(node); },
    abs() { return KSL.abs(node); },
    fract() { return KSL.fract(node); },
    floor() { return KSL.floor(node); },
    sqrt() { return KSL.sqrt(node); },
    exp() { return KSL.exp(node); },
    neg() { return KSL.neg(node); },
    oneMinus() { return KSL.oneMinus(node); },
    normalize() { return KSL.normalize(node); },
    length() { return KSL.length(node); },
    swizzle(mask) { return KSL.swizzle(node, mask); },
  };
  for (const m of ['x', 'y', 'z', 'w', 'xy', 'xz', 'yz', 'xyz', 'rgb']) {
    Object.defineProperty(node, m, {
      get() { return KSL.swizzle(node, m); },
      enumerable: false,
    });
  }
  return node;
}

function asKslExpr(v) {
  if (v && typeof v === 'object' && v._ksl) return v;
  if (typeof v === 'number' && Number.isFinite(v)) return KSL.float(v);
  if (Array.isArray(v)) {
    if (v.length === 2) return KSL.vec2(v[0], v[1]);
    if (v.length === 3) return KSL.vec3(v[0], v[1], v[2]);
    if (v.length === 4) return KSL.vec4(v[0], v[1], v[2], v[3]);
  }
  fail('INVALID_KSL', 'Expected a KSL node, finite number, or 2/3/4-element numeric array.', 'ksl');
}

function kslUnary(type, a) {
  const ea = asKslExpr(a);
  return kslExpr(ids => ({ type, a: ids[0] }), [ea]);
}

function kslBinary(type, a, b) {
  const ea = asKslExpr(a);
  const eb = asKslExpr(b);
  return kslExpr(ids => ({ type, a: ids[0], b: ids[1] }), [ea, eb]);
}

function kslTernary(type, a, b, c) {
  const ea = asKslExpr(a);
  const eb = asKslExpr(b);
  const ec = asKslExpr(c);
  return kslExpr(ids => ({ type, a: ids[0], b: ids[1], c: ids[2] }), [ea, eb, ec]);
}

function kslBuildGraph(kind, name, outputMap) {
  const nodes = [];
  const seen = new Map();
  const emit = expr => {
    const e = asKslExpr(expr);
    if (seen.has(e)) return seen.get(e);
    const depIds = e.deps.map(d => emit(d));
    const id = `n${nodes.length}`;
    const op = typeof e.op === 'function' ? e.op(depIds) : { ...e.op };
    nodes.push({ id, op });
    seen.set(e, id);
    return id;
  };
  const outputs = {};
  for (const [k, expr] of Object.entries(outputMap)) {
    if (expr !== undefined && expr !== null) {
      outputs[k] = emit(expr);
    }
  }
  return { name: String(name || ''), kind, nodes, outputs };
}

export const KSL = Object.freeze({
  // Inputs
  worldPos: () => kslExpr({ type: 'world_pos' }),
  localPos: () => kslExpr({ type: 'local_pos' }),
  normal: () => kslExpr({ type: 'normal' }),
  viewDir: () => kslExpr({ type: 'view_dir' }),
  uv: () => kslExpr({ type: 'uv' }),
  vertexColor: () => kslExpr({ type: 'vertex_color' }),
  time: () => kslExpr({ type: 'time' }),
  param(index) {
    const idx = Math.floor(index);
    if (!Number.isInteger(idx) || idx < 0 || idx > 7) {
      fail('INVALID_KSL', `KSL.param index must be 0..7 (got ${index}).`, 'ksl.param');
    }
    return kslExpr({ type: 'param', index: idx });
  },
  sceneColor: () => kslExpr({ type: 'scene_color' }),
  screenUv: () => kslExpr({ type: 'screen_uv' }),
  depth: () => kslExpr({ type: 'depth' }),

  // Literals & Vector constructors
  float(v) {
    if (!isFiniteNum(v)) fail('INVALID_KSL', 'KSL.float requires a finite number.', 'ksl.float');
    return kslExpr({ type: 'float', value: v });
  },
  vec2(x, y) {
    if (Array.isArray(x) && x.length === 2) { y = x[1]; x = x[0]; }
    if (isFiniteNum(x) && isFiniteNum(y)) return kslExpr({ type: 'vec2', value: [x, y] });
    return kslExpr(ids => ({ type: 'make_vec2', x: ids[0], y: ids[1] }), [asKslExpr(x), asKslExpr(y)]);
  },
  vec3(x, y, z) {
    if (Array.isArray(x) && x.length === 3) { z = x[2]; y = x[1]; x = x[0]; }
    if (isFiniteNum(x) && isFiniteNum(y) && isFiniteNum(z)) return kslExpr({ type: 'vec3', value: [x, y, z] });
    return kslExpr(ids => ({ type: 'make_vec3', x: ids[0], y: ids[1], z: ids[2] }), [asKslExpr(x), asKslExpr(y), asKslExpr(z)]);
  },
  vec4(x, y, z, w) {
    if (Array.isArray(x) && x.length === 4) { w = x[3]; z = x[2]; y = x[1]; x = x[0]; }
    if (isFiniteNum(x) && isFiniteNum(y) && isFiniteNum(z) && isFiniteNum(w)) return kslExpr({ type: 'vec4', value: [x, y, z, w] });
    return kslExpr(ids => ({ type: 'make_vec4', x: ids[0], y: ids[1], z: ids[2], w: ids[3] }), [asKslExpr(x), asKslExpr(y), asKslExpr(z), asKslExpr(w)]);
  },
  makeVec2: (x, y) => kslExpr(ids => ({ type: 'make_vec2', x: ids[0], y: ids[1] }), [asKslExpr(x), asKslExpr(y)]),
  makeVec3: (x, y, z) => kslExpr(ids => ({ type: 'make_vec3', x: ids[0], y: ids[1], z: ids[2] }), [asKslExpr(x), asKslExpr(y), asKslExpr(z)]),
  makeVec4: (x, y, z, w) => kslExpr(ids => ({ type: 'make_vec4', x: ids[0], y: ids[1], z: ids[2], w: ids[3] }), [asKslExpr(x), asKslExpr(y), asKslExpr(z), asKslExpr(w)]),

  // Unary
  abs: a => kslUnary('abs', a),
  floor: a => kslUnary('floor', a),
  fract: a => kslUnary('fract', a),
  sin: a => kslUnary('sin', a),
  cos: a => kslUnary('cos', a),
  sqrt: a => kslUnary('sqrt', a),
  exp: a => kslUnary('exp', a),
  neg: a => kslUnary('neg', a),
  oneMinus: a => kslUnary('one_minus', a),
  normalize: a => kslUnary('normalize', a),
  length: a => kslUnary('length', a),

  // Binary
  add: (a, b) => kslBinary('add', a, b),
  sub: (a, b) => kslBinary('sub', a, b),
  mul: (a, b) => kslBinary('mul', a, b),
  div: (a, b) => kslBinary('div', a, b),
  pow: (a, b) => kslBinary('pow', a, b),
  mod: (a, b) => kslBinary('mod', a, b),
  min: (a, b) => kslBinary('min', a, b),
  max: (a, b) => kslBinary('max', a, b),
  step: (a, b) => kslBinary('step', a, b),
  dot: (a, b) => kslBinary('dot', a, b),
  cross: (a, b) => kslBinary('cross', a, b),
  reflect: (a, b) => kslBinary('reflect', a, b),

  // Ternary
  clamp: (a, b, c) => kslTernary('clamp', a, b, c),
  mix: (a, b, c) => kslTernary('mix', a, b, c),
  smoothstep: (a, b, c) => kslTernary('smoothstep', a, b, c),

  // Fresnel, Swizzle, Procedural Noise
  fresnel(power, viewDir, exp) {
    if (arguments.length >= 2) {
      const ndotv = KSL.clamp(KSL.dot(KSL.normalize(power), KSL.normalize(viewDir)), 0, 1);
      return KSL.pow(KSL.oneMinus(ndotv), exp === undefined || exp === null ? 3 : exp);
    }
    if (power === undefined || power === null) {
      return kslExpr({ type: 'fresnel', power: null });
    }
    return kslExpr(ids => ({ type: 'fresnel', power: ids[0] }), [asKslExpr(power)]);
  },
  swizzle(node, mask) {
    const clean = String(mask || '').trim();
    if (!/^[xyzwrgba]{1,4}$/.test(clean)) {
      fail('INVALID_KSL', `Invalid swizzle mask "${mask}".`, 'ksl.swizzle');
    }
    return kslExpr(ids => ({ type: 'swizzle', a: ids[0], mask: clean }), [asKslExpr(node)]);
  },
  noise2d: p => kslExpr(ids => ({ type: 'noise2d', p: ids[0] }), [asKslExpr(p)]),
  noise3d: p => kslExpr(ids => ({ type: 'noise3d', p: ids[0] }), [asKslExpr(p)]),
  fbm2d(p, octaves) {
    const oct = octaves === undefined || octaves === null ? null : Math.max(1, Math.min(8, Math.floor(octaves)));
    return kslExpr(ids => (oct === null ? { type: 'fbm2d', p: ids[0] } : { type: 'fbm2d', p: ids[0], octaves: oct }), [asKslExpr(p)]);
  },
  voronoi2d: p => kslExpr(ids => ({ type: 'voronoi2d', p: ids[0] }), [asKslExpr(p)]),
  checker(p, scale) {
    if (scale === undefined || scale === null) {
      return kslExpr(ids => ({ type: 'checker', p: ids[0] }), [asKslExpr(p)]);
    }
    return kslExpr(ids => ({ type: 'checker', p: ids[0], scale: ids[1] }), [asKslExpr(p), asKslExpr(scale)]);
  },

  // Graph builders
  material(spec = {}) {
    if (!spec || typeof spec !== 'object') {
      fail('INVALID_KSL', 'KSL.material expects a spec object.', 'ksl.material');
    }
    return kslBuildGraph('material', spec.name || 'custom_material', {
      vertex_offset: spec.vertexOffset ?? spec.vertex_offset ?? null,
      base_color: spec.baseColor ?? spec.base_color ?? null,
      emissive: spec.emissive ?? null,
      roughness: spec.roughness ?? null,
      metallic: spec.metallic ?? null,
      alpha: spec.alpha ?? null,
      discard_if: spec.discardIf ?? spec.discard_if ?? null,
    });
  },
  post(spec = {}) {
    if (!spec || typeof spec !== 'object' || !spec.color) {
      fail('INVALID_KSL', 'KSL.post expects { name?, color }.', 'ksl.post');
    }
    return kslBuildGraph('post', spec.name || 'custom_post', { color: spec.color });
  },
});

// ---------------------------------------------------------------------------
// Zero-Dependency StageAudio (1:1 mirror of web/audio.js, zero static imports)
// ---------------------------------------------------------------------------

const AUD_BUS_NAMES = Object.freeze(['master', 'sfx', 'music', 'ambience']);

function audClamp(v, lo, hi, fallback) {
  if (typeof v !== 'number' || !Number.isFinite(v)) return fallback;
  return Math.max(lo, Math.min(hi, v));
}

function audNormVec3(v, fallback) {
  if (!Array.isArray(v) || v.length !== 3 || !v.every(n => typeof n === 'number' && Number.isFinite(n))) {
    return [fallback[0], fallback[1], fallback[2]];
  }
  return [v[0], v[1], v[2]];
}

function audUnitVec3(v, fallback) {
  const len = Math.hypot(v[0], v[1], v[2]);
  if (!Number.isFinite(len) || len < 1e-6) return [fallback[0], fallback[1], fallback[2]];
  return [v[0] / len, v[1] / len, v[2] / len];
}

function audApplyParam(param, value, ctx) {
  if (!param) return;
  try {
    if (ctx && typeof param.setValueAtTime === 'function') param.setValueAtTime(value, ctx.currentTime);
    else param.value = value;
  } catch {
    try { param.value = value; } catch { /* ignore */ }
  }
}

export class StageAudio {
  constructor(options = {}) {
    this._forceMock = Boolean(options.mock);
    this._ctx = null;
    this._disposed = false;
    this._playCount = 0;
    this._noiseBuffer = null;
    this._buses = new Map();
    for (const name of AUD_BUS_NAMES) {
      this._buses.set(name, { name, gain: 1.0, muted: false, node: null });
    }
    this._listener = { position: [0, 0, 0], forward: [0, 0, -1], up: [0, 1, 0] };
    this._sources = new Map();
  }

  _ensureContext() {
    if (this._disposed || this._forceMock) return null;
    if (this._ctx) return this._ctx;
    const Ctor = globalThis.AudioContext || globalThis.webkitAudioContext;
    if (typeof Ctor !== 'function') return null;
    try {
      const ctx = new Ctor();
      this._ctx = ctx;
      const master = this._buses.get('master');
      master.node = ctx.createGain();
      master.node.gain.value = master.muted ? 0 : master.gain;
      master.node.connect(ctx.destination);
      for (const name of AUD_BUS_NAMES) {
        if (name === 'master') continue;
        const bus = this._buses.get(name);
        bus.node = ctx.createGain();
        bus.node.gain.value = bus.muted ? 0 : bus.gain;
        bus.node.connect(master.node);
      }
      this._applyListenerToContext();
      for (const src of this._sources.values()) this._materializeSourceNodes(src);
      return ctx;
    } catch {
      this._ctx = null;
      return null;
    }
  }

  _applyListenerToContext() {
    const ctx = this._ctx;
    if (!ctx || !ctx.listener) return;
    const listener = ctx.listener;
    const p = this._listener.position, f = this._listener.forward, u = this._listener.up;
    if (listener.positionX && listener.forwardX && listener.upX) {
      audApplyParam(listener.positionX, p[0], ctx);
      audApplyParam(listener.positionY, p[1], ctx);
      audApplyParam(listener.positionZ, p[2], ctx);
      audApplyParam(listener.forwardX, f[0], ctx);
      audApplyParam(listener.forwardY, f[1], ctx);
      audApplyParam(listener.forwardZ, f[2], ctx);
      audApplyParam(listener.upX, u[0], ctx);
      audApplyParam(listener.upY, u[1], ctx);
      audApplyParam(listener.upZ, u[2], ctx);
    } else {
      try {
        listener.setPosition?.(p[0], p[1], p[2]);
        listener.setOrientation?.(f[0], f[1], f[2], u[0], u[1], u[2]);
      } catch { /* ignore */ }
    }
  }

  _materializeSourceNodes(src) {
    const ctx = this._ctx;
    if (!ctx || src.panner) return;
    try {
      const panner = ctx.createPanner();
      panner.panningModel = src.panningModel;
      panner.distanceModel = src.distanceModel;
      panner.refDistance = src.refDistance;
      panner.maxDistance = src.maxDistance;
      panner.rolloffFactor = src.rolloffFactor;
      panner.coneInnerAngle = src.coneInnerAngle;
      panner.coneOuterAngle = src.coneOuterAngle;
      panner.coneOuterGain = src.coneOuterGain;
      const gainNode = ctx.createGain();
      gainNode.gain.value = src.gain;
      gainNode.connect(panner);
      const busRec = this._buses.get(src.bus) || this._buses.get('sfx');
      panner.connect(busRec.node || ctx.destination);
      src.panner = panner;
      src.gainNode = gainNode;
      this._applySourcePositionToNode(src);
    } catch {
      src.panner = null;
      src.gainNode = null;
    }
  }

  _applySourcePositionToNode(src) {
    const ctx = this._ctx, panner = src.panner;
    if (!ctx || !panner) return;
    const p = src.position;
    if (panner.positionX) {
      audApplyParam(panner.positionX, p[0], ctx);
      audApplyParam(panner.positionY, p[1], ctx);
      audApplyParam(panner.positionZ, p[2], ctx);
    } else {
      try { panner.setPosition?.(p[0], p[1], p[2]); } catch { /* ignore */ }
    }
  }

  _getNoiseBuffer(ctx) {
    if (this._noiseBuffer && this._noiseBuffer.sampleRate === ctx.sampleRate) return this._noiseBuffer;
    const len = Math.max(1, Math.floor(ctx.sampleRate * 0.25));
    const buf = ctx.createBuffer(1, len, ctx.sampleRate);
    const ch = buf.getChannelData(0);
    let s = 0x13579bdf;
    for (let i = 0; i < len; i++) {
      s = (Math.imul(s, 1664525) + 1013904223) >>> 0;
      ch[i] = ((s / 4294967296) * 2 - 1) * Math.exp((-i / len) * 6.0);
    }
    this._noiseBuffer = buf;
    return buf;
  }

  _resolveBus(bus) {
    const key = String(bus || 'sfx').trim().toLowerCase();
    if (!this._buses.has(key)) throw new Error(`Unknown audio bus "${bus}".`);
    return key;
  }

  setBusGain(bus, gain) {
    const key = this._resolveBus(bus);
    const val = audClamp(gain, 0, 4, null);
    if (val === null) throw new Error(`Invalid gain for bus "${key}".`);
    const rec = this._buses.get(key);
    rec.gain = val;
    if (rec.node && this._ctx) audApplyParam(rec.node.gain, rec.muted ? 0 : rec.gain, this._ctx);
    return this;
  }

  getBusGain(bus) { return this._buses.get(this._resolveBus(bus)).gain; }

  muteBus(bus, muted = true) {
    const rec = this._buses.get(this._resolveBus(bus));
    rec.muted = Boolean(muted);
    if (rec.node && this._ctx) audApplyParam(rec.node.gain, rec.muted ? 0 : rec.gain, this._ctx);
    return this;
  }

  syncListener(eye, target, up = [0, 1, 0]) {
    const pos = audNormVec3(eye, [0, 0, 0]);
    const tgt = audNormVec3(target, [0, 0, -1]);
    const forward = audUnitVec3([tgt[0] - pos[0], tgt[1] - pos[1], tgt[2] - pos[2]], [0, 0, -1]);
    const rawUp = audNormVec3(up, [0, 1, 0]);
    let right = v3Cross(forward, rawUp);
    if (Math.hypot(right[0], right[1], right[2]) < 1e-5) {
      right = v3Cross(forward, Math.abs(forward[1]) > 0.9 ? [0, 0, -1] : [0, 1, 0]);
    }
    right = audUnitVec3(right, [1, 0, 0]);
    const orthoUp = audUnitVec3(v3Cross(right, forward), [0, 1, 0]);
    this._listener.position = pos;
    this._listener.forward = forward;
    this._listener.up = orthoUp;
    this._applyListenerToContext();
    return this;
  }

  attachSource(id, entityId = null, opts = {}) {
    const key = String(id || '').trim();
    if (!key) throw new Error('StageAudio.attachSource requires a non-empty source id.');
    const cfg = (opts && typeof opts === 'object') ? opts : {};
    const bus = this._resolveBus(cfg.bus ?? 'sfx');
    const prev = this._sources.get(key);
    if (prev) {
      this.stopSource(key);
      try { prev.panner?.disconnect(); } catch { /* ignore */ }
      try { prev.gainNode?.disconnect(); } catch { /* ignore */ }
    }
    const src = {
      id: key,
      entityId: entityId === null || entityId === undefined ? null : String(entityId),
      bus,
      position: audNormVec3(cfg.position ?? cfg.at, [0, 0, 0]),
      panningModel: cfg.panningModel === 'equalpower' ? 'equalpower' : 'HRTF',
      distanceModel: (cfg.distanceModel === 'linear' || cfg.distanceModel === 'exponential') ? cfg.distanceModel : 'inverse',
      refDistance: audClamp(cfg.refDistance, 0.01, 10000, 1.0),
      maxDistance: audClamp(cfg.maxDistance, 0.1, 100000, 100.0),
      rolloffFactor: audClamp(cfg.rolloffFactor, 0, 100, 1.0),
      coneInnerAngle: audClamp(cfg.coneInnerAngle, 0, 360, 360),
      coneOuterAngle: audClamp(cfg.coneOuterAngle, 0, 360, 360),
      coneOuterGain: audClamp(cfg.coneOuterGain, 0, 1, 0),
      gain: audClamp(cfg.gain, 0, 4, 1.0),
      playing: false,
      playCount: prev ? prev.playCount : 0,
      lastPlay: prev ? prev.lastPlay : null,
      panner: null,
      gainNode: null,
      activeNodes: new Set(),
    };
    this._sources.set(key, src);
    if (this._ctx) this._materializeSourceNodes(src);
    return this;
  }

  detachSource(id) {
    const key = String(id || '').trim();
    const src = this._sources.get(key);
    if (!src) return false;
    this.stopSource(key);
    try { src.panner?.disconnect(); } catch { /* ignore */ }
    try { src.gainNode?.disconnect(); } catch { /* ignore */ }
    this._sources.delete(key);
    return true;
  }

  setSourcePosition(id, position) {
    const src = this._sources.get(String(id));
    if (!src) return false;
    src.position = audNormVec3(position, src.position);
    this._applySourcePositionToNode(src);
    return true;
  }

  syncEntities(stage) {
    if (!stage || this._sources.size === 0) return this;
    for (const src of this._sources.values()) {
      if (!src.entityId) continue;
      const ent = stage._byId?.get?.(src.entityId);
      if (ent && ent.matrix && ent.matrix.length >= 15) {
        src.position = [ent.matrix[12], ent.matrix[13], ent.matrix[14]];
        this._applySourcePositionToNode(src);
      }
    }
    return this;
  }

  playImpact(id, intensity = 0.8, pitchHz = 180, opts = {}) {
    const key = String(id || '').trim();
    if (!key) throw new Error('playImpact requires a non-empty source id.');
    if (!this._sources.has(key)) this.attachSource(key, null, { bus: opts.bus ?? 'sfx', position: opts.position });
    const src = this._sources.get(key);
    const amp = audClamp(intensity, 0.01, 2.0, 0.8);
    const basePitch = audClamp(pitchHz, 30, 4000, 180);
    const dur = audClamp(opts.durationSec, 0.04, 2.0, 0.22);
    this._playCount += 1;
    src.playCount += 1;
    src.playing = true;
    src.lastPlay = { kind: 'impact', id: key, intensity: amp, pitchHz: basePitch, durationSec: dur, bus: src.bus };
    const ctx = this._ensureContext();
    if (ctx && ctx.state === 'suspended' && typeof ctx.resume === 'function') {
      try { ctx.resume().catch(() => {}); } catch { /* ignore */ }
    }
    if (ctx && src.gainNode && ctx.state === 'running') {
      const now = ctx.currentTime;
      const osc = ctx.createOscillator(), env = ctx.createGain();
      osc.type = 'triangle';
      osc.frequency.setValueAtTime(basePitch * 1.35, now);
      osc.frequency.exponentialRampToValueAtTime(Math.max(25, basePitch * 0.42), now + dur);
      env.gain.setValueAtTime(0.0001, now);
      env.gain.linearRampToValueAtTime(Math.min(1.0, amp * 0.6), now + 0.006);
      env.gain.exponentialRampToValueAtTime(0.0001, now + dur);
      osc.connect(env); env.connect(src.gainNode);
      const noise = ctx.createBufferSource();
      noise.buffer = this._getNoiseBuffer(ctx);
      const nGain = ctx.createGain();
      nGain.gain.setValueAtTime(Math.min(0.6, amp * 0.35), now);
      nGain.gain.exponentialRampToValueAtTime(0.0001, now + Math.min(dur, 0.12));
      noise.connect(nGain); nGain.connect(src.gainNode);
      src.activeNodes.add(osc); src.activeNodes.add(noise);
      osc.onended = () => { src.activeNodes.delete(osc); try { osc.disconnect(); env.disconnect(); } catch {} if (src.activeNodes.size === 0) src.playing = false; };
      noise.onended = () => { src.activeNodes.delete(noise); try { noise.disconnect(); nGain.disconnect(); } catch {} if (src.activeNodes.size === 0) src.playing = false; };
      osc.start(now); osc.stop(now + dur + 0.01);
      noise.start(now); noise.stop(now + Math.min(dur, 0.14));
    }
    return src.lastPlay;
  }

  playTone(id, freqHz = 440, durationSec = 0.25, type = 'sine', opts = {}) {
    const key = String(id || '').trim();
    if (!key) throw new Error('playTone requires a non-empty source id.');
    if (!this._sources.has(key)) this.attachSource(key, null, { bus: opts.bus ?? 'sfx', position: opts.position });
    const src = this._sources.get(key);
    const freq = audClamp(freqHz, 20, 16000, 440);
    const dur = audClamp(durationSec, 0.01, 30.0, 0.25);
    const wave = (type === 'square' || type === 'sawtooth' || type === 'triangle') ? type : 'sine';
    const gain = audClamp(opts.gain, 0.01, 1.5, 0.45);
    this._playCount += 1;
    src.playCount += 1;
    src.playing = true;
    src.lastPlay = { kind: 'tone', id: key, freqHz: freq, durationSec: dur, type: wave, bus: src.bus };
    const ctx = this._ensureContext();
    if (ctx && ctx.state === 'suspended' && typeof ctx.resume === 'function') {
      try { ctx.resume().catch(() => {}); } catch { /* ignore */ }
    }
    if (ctx && src.gainNode && ctx.state === 'running') {
      const now = ctx.currentTime;
      const osc = ctx.createOscillator(), env = ctx.createGain();
      osc.type = wave;
      osc.frequency.setValueAtTime(freq, now);
      const attack = Math.min(0.015, dur * 0.2), release = Math.min(0.04, dur * 0.3);
      env.gain.setValueAtTime(0.0001, now);
      env.gain.linearRampToValueAtTime(gain, now + attack);
      env.gain.setValueAtTime(gain, Math.max(now + attack, now + dur - release));
      env.gain.exponentialRampToValueAtTime(0.0001, now + dur);
      osc.connect(env); env.connect(src.gainNode);
      src.activeNodes.add(osc);
      osc.onended = () => { src.activeNodes.delete(osc); try { osc.disconnect(); env.disconnect(); } catch {} if (src.activeNodes.size === 0) src.playing = false; };
      osc.start(now); osc.stop(now + dur + 0.01);
    }
    return src.lastPlay;
  }

  stopSource(id) {
    const src = this._sources.get(String(id));
    if (!src) return false;
    for (const node of [...src.activeNodes]) {
      try { node.stop(); } catch { /* ignore */ }
      try { node.disconnect(); } catch { /* ignore */ }
    }
    src.activeNodes.clear();
    src.playing = false;
    return true;
  }

  getState() {
    const buses = {};
    for (const [name, rec] of this._buses.entries()) buses[name] = { gain: rec.gain, muted: rec.muted };
    const sources = {};
    for (const [id, src] of this._sources.entries()) {
      sources[id] = {
        id: src.id, entityId: src.entityId, bus: src.bus, position: [...src.position],
        panningModel: src.panningModel, distanceModel: src.distanceModel,
        refDistance: src.refDistance, maxDistance: src.maxDistance, rolloffFactor: src.rolloffFactor,
        gain: src.gain, playing: src.playing, playCount: src.playCount,
        lastPlay: src.lastPlay ? { ...src.lastPlay } : null,
      };
    }
    const isLive = Boolean(this._ctx && this._ctx.state === 'running');
    return {
      mode: isLive ? 'live' : 'mock',
      contextState: this._ctx ? this._ctx.state : 'mock',
      buses,
      listener: { position: [...this._listener.position], forward: [...this._listener.forward], up: [...this._listener.up] },
      sources,
      totalPlays: this._playCount,
    };
  }

  dispose() {
    if (this._disposed) return;
    for (const id of [...this._sources.keys()]) this.detachSource(id);
    for (const rec of this._buses.values()) { try { rec.node?.disconnect(); } catch {} rec.node = null; }
    if (this._ctx) { try { this._ctx.close(); } catch {} this._ctx = null; }
    this._noiseBuffer = null;
    this._disposed = true;
  }
}

// ---------------------------------------------------------------------------
// Zero-Dependency Runtime (1:1 mirror of web/runtime.js: RollbackNet, PortalSystem, StateMachine)
// ---------------------------------------------------------------------------

function rtAssertVec3(v, name) {
  if (!Array.isArray(v) || v.length !== 3 || !v.every(n => typeof n === 'number' && Number.isFinite(n))) {
    throw new Error(`${name} must be a finite [x, y, z] vector.`);
  }
  return [v[0], v[1], v[2]];
}

function rtNorm(a, fallback = [0, 0, 1]) {
  const len = v3Len(a);
  if (!Number.isFinite(len) || len < EPS) return [fallback[0], fallback[1], fallback[2]];
  return [a[0] / len, a[1] / len, a[2] / len];
}

function rtInvertRigid(m) {
  const r00 = m[0], r10 = m[1], r20 = m[2];
  const r01 = m[4], r11 = m[5], r21 = m[6];
  const r02 = m[8], r12 = m[9], r22 = m[10];
  const tx = m[12], ty = m[13], tz = m[14];
  return new Float32Array([
    r00, r01, r02, 0, r10, r11, r12, 0, r20, r21, r22, 0,
    -(r00 * tx + r10 * ty + r20 * tz),
    -(r01 * tx + r11 * ty + r21 * tz),
    -(r02 * tx + r12 * ty + r22 * tz), 1,
  ]);
}

function rtTransformPoint(m, p) {
  return [
    m[0] * p[0] + m[4] * p[1] + m[8] * p[2] + m[12],
    m[1] * p[0] + m[5] * p[1] + m[9] * p[2] + m[13],
    m[2] * p[0] + m[6] * p[1] + m[10] * p[2] + m[14],
  ];
}

function rtTransformDir(m, d) {
  return [
    m[0] * d[0] + m[4] * d[1] + m[8] * d[2],
    m[1] * d[0] + m[5] * d[1] + m[9] * d[2],
    m[2] * d[0] + m[6] * d[1] + m[10] * d[2],
  ];
}

const RT_FLIP_Y_180 = new Float32Array([-1, 0, 0, 0, 0, 1, 0, 0, 0, 0, -1, 0, 0, 0, 0, 1]);

function rtBuildPortalMatrix(at, normal, upHint = [0, 1, 0]) {
  const n = rtNorm(normal, [0, 0, 1]);
  let u = v3Sub(upHint, v3Scale(n, v3Dot(upHint, n)));
  if (v3Len(u) < 1e-4) {
    const fb = Math.abs(n[1]) > 0.9 ? [0, 0, 1] : [0, 1, 0];
    u = v3Sub(fb, v3Scale(n, v3Dot(fb, n)));
  }
  u = rtNorm(u, [0, 1, 0]);
  const r = rtNorm(v3Cross(u, n), [1, 0, 0]);
  const orthoU = rtNorm(v3Cross(n, r), [0, 1, 0]);
  return new Float32Array([r[0], r[1], r[2], 0, orthoU[0], orthoU[1], orthoU[2], 0, n[0], n[1], n[2], 0, at[0], at[1], at[2], 1]);
}

function rtBuildCameraWorldMatrix(eye, target, upHint = null) {
  const f = rtNorm(v3Sub(target, eye), [0, 0, -1]);
  const rawUp = upHint || (Math.abs(f[1]) > 0.999 ? [0, 0, -1] : [0, 1, 0]);
  let s = v3Cross(f, rawUp);
  if (v3Len(s) < 1e-4) s = v3Cross(f, Math.abs(f[1]) > 0.9 ? [0, 0, -1] : [0, 1, 0]);
  s = rtNorm(s, [1, 0, 0]);
  const u = rtNorm(v3Cross(s, f), [0, 1, 0]);
  return new Float32Array([s[0], s[1], s[2], 0, u[0], u[1], u[2], 0, -f[0], -f[1], -f[2], 0, eye[0], eye[1], eye[2], 1]);
}

function rtBuildView19FromCameraMatrix(camMat, fovDeg, aspect, near, far) {
  const view = rtInvertRigid(camMat);
  const g = 1 / Math.tan(Math.max(1, Math.min(175, fovDeg)) * DEG2RAD * 0.5);
  const sn = Math.max(1e-4, near), sf = Math.max(sn + 0.1, far), k = sf / (sn - sf);
  const proj = new Float32Array([g / Math.max(aspect, 1e-4), 0, 0, 0, 0, g, 0, 0, 0, 0, k, -1, 0, 0, sn * k, 0]);
  const vp = mat4Mul(proj, view);
  const view19 = new Float32Array(19);
  view19.set(vp, 0);
  view19[16] = camMat[12]; view19[17] = camMat[13]; view19[18] = camMat[14];
  return view19;
}

function rtCloneSnapshot(bytes) {
  if (bytes instanceof Uint8Array) return bytes.slice();
  if (bytes instanceof ArrayBuffer) return new Uint8Array(bytes.slice(0));
  if (ArrayBuffer.isView(bytes)) return new Uint8Array(bytes.buffer.slice(bytes.byteOffset, bytes.byteOffset + bytes.byteLength));
  if (Array.isArray(bytes)) return Uint8Array.from(bytes);
  throw new Error('snapshotBytes must be a Uint8Array, ArrayBuffer, or byte array.');
}

function rtNormHash(h) {
  if (typeof h === 'bigint' || typeof h === 'string') return h;
  if (typeof h === 'number' && Number.isFinite(h)) return String(h);
  return h === null || h === undefined ? null : String(h);
}

function rtHashesEq(a, b) {
  if (a === b) return true;
  if (a === null || a === undefined || b === null || b === undefined) return false;
  if (typeof a === 'bigint' && typeof b === 'string') { try { return a === BigInt(b); } catch { return a.toString() === b; } }
  if (typeof a === 'string' && typeof b === 'bigint') { try { return BigInt(a) === b; } catch { return a === b.toString(); } }
  return String(a) === String(b);
}

function rtNormInputMap(inputs) {
  if (inputs instanceof Map) return new Map(inputs);
  if (Array.isArray(inputs)) {
    const map = new Map();
    for (let i = 0; i < inputs.length; i += 1) {
      const item = inputs[i];
      if (Array.isArray(item) && item.length === 2) map.set(item[0], item[1]);
      else map.set(i, item);
    }
    return map;
  }
  if (inputs && typeof inputs === 'object') return new Map(Object.entries(inputs));
  return new Map();
}

export class RollbackNet {
  constructor(options = {}) {
    const opts = typeof options === 'number' ? { windowFrames: options } : (options || {});
    const wf = opts.windowFrames ?? 64;
    if (!Number.isInteger(wf) || wf < 1) throw new Error('RollbackNet windowFrames must be a positive integer.');
    this.windowFrames = wf;
    this.peerId = opts.peerId || `peer-${Math.random().toString(36).slice(2, 10)}`;
    this._hashFn = typeof opts.hashFn === 'function' ? opts.hashFn : null;
    this._handlers = {
      onRemoteInput: typeof opts.onRemoteInput === 'function' ? opts.onRemoteInput : null,
      onRemoteHash: typeof opts.onRemoteHash === 'function' ? opts.onRemoteHash : null,
      onRemoteSnapshot: typeof opts.onRemoteSnapshot === 'function' ? opts.onRemoteSnapshot : null,
      onDesync: typeof opts.onDesync === 'function' ? opts.onDesync : null,
    };
    this._ring = new Array(wf).fill(null);
    this._authoritativeInputs = new Map();
    this._latestFrame = -1;
    this._channel = null;
    this._roomName = null;
    this._stats = { recordedFrames: 0, rollbacks: 0, totalResimulatedFrames: 0, desyncs: 0 };
  }

  get latestFrame() { return this._latestFrame; }
  _slot(frame) { return ((frame % this.windowFrames) + this.windowFrames) % this.windowFrames; }

  recordFrame(frame, snapshotBytes, hash, inputs = null) {
    if (!Number.isInteger(frame) || frame < 0) throw new Error(`Invalid rollback frame "${frame}".`);
    const entry = { frame, snapshot: rtCloneSnapshot(snapshotBytes), hash: rtNormHash(hash), inputs: rtNormInputMap(inputs) };
    this._ring[this._slot(frame)] = entry;
    if (frame > this._latestFrame) this._latestFrame = frame;
    this._stats.recordedFrames += 1;
    this._pruneAuthoritativeInputs();
    return entry;
  }

  getFrame(frame) {
    if (!Number.isInteger(frame) || frame < 0) return null;
    const entry = this._ring[this._slot(frame)];
    return entry && entry.frame === frame ? entry : null;
  }

  setInput(frame, playerId, input) {
    if (!Number.isInteger(frame) || frame < 0) throw new Error(`Invalid input frame "${frame}".`);
    let map = this._authoritativeInputs.get(frame);
    if (!map) { map = new Map(); this._authoritativeInputs.set(frame, map); }
    map.set(playerId, input);
    const entry = this.getFrame(frame);
    if (entry) entry.inputs.set(playerId, input);
    this._pruneAuthoritativeInputs();
    return frame <= this._latestFrame;
  }

  getInputs(frame) {
    const merged = new Map();
    const entry = this.getFrame(frame);
    if (entry) for (const [k, v] of entry.inputs.entries()) merged.set(k, v);
    const auth = this._authoritativeInputs.get(frame);
    if (auth) for (const [k, v] of auth.entries()) merged.set(k, v);
    return merged;
  }

  compareHash(frame, remoteHash) {
    const normRemote = rtNormHash(remoteHash);
    const entry = this.getFrame(frame);
    if (!entry) return { frame, known: false, match: false, localHash: null, remoteHash: normRemote };
    const match = rtHashesEq(entry.hash, normRemote);
    if (!match) this._stats.desyncs += 1;
    return { frame, known: true, match, localHash: entry.hash, remoteHash: normRemote };
  }

  rollbackTo(targetFrame, restoreFn, stepFn, applyInputFn = null, latestFrame = this._latestFrame) {
    if (!Number.isInteger(targetFrame) || targetFrame < 0) throw new Error(`Invalid targetFrame "${targetFrame}".`);
    const endFrame = latestFrame === undefined || latestFrame === null ? this._latestFrame : latestFrame;
    if (!Number.isInteger(endFrame) || endFrame < targetFrame) throw new Error(`latestFrame (${endFrame}) must be >= targetFrame (${targetFrame}).`);
    if (typeof restoreFn !== 'function' || typeof stepFn !== 'function') throw new Error('rollbackTo requires restoreFn and stepFn.');
    const anchor = this.getFrame(targetFrame);
    if (!anchor) throw new Error(`No snapshot buffered for frame ${targetFrame}.`);
    const previousHash = this.getFrame(endFrame)?.hash ?? null;
    restoreFn(anchor.snapshot.slice(), targetFrame);
    let finalHash = anchor.hash;
    const resimulatedFrames = endFrame - targetFrame;
    for (let f = targetFrame; f < endFrame; f += 1) {
      const frameInputs = this.getInputs(f);
      if (typeof applyInputFn === 'function') applyInputFn(frameInputs, f);
      const stepOut = stepFn(f, frameInputs);
      const nextFrame = f + 1;
      let nextHash = null, nextSnapshot = null;
      if (stepOut && typeof stepOut === 'object' && ('hash' in stepOut || 'snapshot' in stepOut)) {
        if (stepOut.hash !== undefined) nextHash = rtNormHash(stepOut.hash);
        if (stepOut.snapshot !== undefined && stepOut.snapshot !== null) nextSnapshot = rtCloneSnapshot(stepOut.snapshot);
      } else if (typeof stepOut === 'bigint' || typeof stepOut === 'string') {
        nextHash = stepOut;
      }
      if (nextHash === null && this._hashFn) nextHash = rtNormHash(this._hashFn(nextFrame));
      if (nextSnapshot !== null) this.recordFrame(nextFrame, nextSnapshot, nextHash, this.getInputs(nextFrame));
      else if (nextHash !== null) { const ex = this.getFrame(nextFrame); if (ex) ex.hash = nextHash; }
      if (nextHash !== null) finalHash = nextHash;
    }
    if (resimulatedFrames === 0 && this._hashFn) finalHash = rtNormHash(this._hashFn(targetFrame));
    const converged = previousHash !== null && finalHash !== null ? rtHashesEq(previousHash, finalHash) : true;
    this._stats.rollbacks += 1;
    this._stats.totalResimulatedFrames += resimulatedFrames;
    return { targetFrame, latestFrame: endFrame, resimulatedFrames, previousHash, finalHash, converged };
  }

  connectChannel(roomName, handlers = {}) {
    const cleanRoom = String(roomName || '').trim();
    if (!cleanRoom) throw new Error('connectChannel requires a non-empty roomName.');
    const ChannelCtor = handlers.BroadcastChannel || globalThis.BroadcastChannel;
    if (typeof ChannelCtor !== 'function') throw new Error('BroadcastChannel is unavailable.');
    this.disconnectChannel();
    const channel = new ChannelCtor(`komyo-rollback:${cleanRoom}`);
    const onRemoteInput = handlers.onRemoteInput || this._handlers.onRemoteInput;
    const onRemoteHash = handlers.onRemoteHash || this._handlers.onRemoteHash;
    const onRemoteSnapshot = handlers.onRemoteSnapshot || this._handlers.onRemoteSnapshot;
    const onDesync = handlers.onDesync || this._handlers.onDesync;
    channel.onmessage = event => {
      const msg = event?.data;
      if (!msg || typeof msg !== 'object' || msg.peerId === this.peerId) return;
      if (msg.kind === 'input' && Number.isInteger(msg.frame)) {
        const needsRollback = this.setInput(msg.frame, msg.playerId ?? msg.peerId, msg.input);
        onRemoteInput?.({ ...msg, needsRollback });
      } else if (msg.kind === 'hash' && Number.isInteger(msg.frame)) {
        const comparison = this.compareHash(msg.frame, msg.hash);
        onRemoteHash?.(comparison, msg);
        if (comparison.known && !comparison.match) onDesync?.(comparison, msg);
      } else if (msg.kind === 'snapshot' && Number.isInteger(msg.frame)) {
        onRemoteSnapshot?.(msg);
      }
    };
    this._channel = channel;
    this._roomName = cleanRoom;
    return channel;
  }

  broadcastInput(frame, playerId, input) {
    if (!this._channel) return false;
    this._channel.postMessage({ kind: 'input', peerId: this.peerId, frame, playerId, input });
    return true;
  }
  broadcastHash(frame, hash) {
    if (!this._channel) return false;
    this._channel.postMessage({ kind: 'hash', peerId: this.peerId, frame, hash: typeof hash === 'bigint' ? hash.toString() : rtNormHash(hash) });
    return true;
  }
  broadcastSnapshot(frame, snapshotBytes, hash = null) {
    if (!this._channel) return false;
    this._channel.postMessage({ kind: 'snapshot', peerId: this.peerId, frame, hash: typeof hash === 'bigint' ? hash.toString() : rtNormHash(hash), snapshot: rtCloneSnapshot(snapshotBytes) });
    return true;
  }
  disconnectChannel() {
    if (this._channel) {
      this._channel.onmessage = null;
      try { this._channel.close?.(); } catch { /* ignore */ }
      this._channel = null;
      this._roomName = null;
    }
  }
  getStats() {
    let bufferedCount = 0;
    for (let i = 0; i < this._ring.length; i += 1) if (this._ring[i] !== null) bufferedCount += 1;
    return { ...this._stats, windowFrames: this.windowFrames, latestFrame: this._latestFrame, bufferedCount, roomName: this._roomName };
  }
  clear() { this._ring.fill(null); this._authoritativeInputs.clear(); this._latestFrame = -1; }
  dispose() { this.disconnectChannel(); this.clear(); }
  _pruneAuthoritativeInputs() {
    if (this._latestFrame < 0) return;
    const cutoff = this._latestFrame - this.windowFrames * 2;
    if (cutoff <= 0) return;
    for (const frame of this._authoritativeInputs.keys()) if (frame < cutoff) this._authoritativeInputs.delete(frame);
  }
}

export class PortalSystem {
  constructor() { this._portals = new Map(); }

  addPortal(id, config) {
    const key = String(id || '').trim();
    if (!key || !config || typeof config !== 'object') throw new Error('PortalSystem.addPortal requires id and config.');
    const entryAt = rtAssertVec3(config.entryAt, `portal.${key}.entryAt`);
    const exitAt = rtAssertVec3(config.exitAt, `portal.${key}.exitAt`);
    const entryNormal = rtNorm(config.entryNormal ? rtAssertVec3(config.entryNormal, `portal.${key}.entryNormal`) : [0, 0, 1], [0, 0, 1]);
    const entryUp = rtNorm(config.entryUp ? rtAssertVec3(config.entryUp, `portal.${key}.entryUp`) : [0, 1, 0], [0, 1, 0]);
    const exitNormal = rtNorm(config.exitNormal ? rtAssertVec3(config.exitNormal, `portal.${key}.exitNormal`) : [0, 0, 1], [0, 0, 1]);
    const exitUp = rtNorm(config.exitUp ? rtAssertVec3(config.exitUp, `portal.${key}.exitUp`) : [0, 1, 0], [0, 1, 0]);
    const width = config.width ?? 2, height = config.height ?? 3;
    if (!isFiniteNum(width) || width <= 0 || !isFiniteNum(height) || height <= 0) throw new Error('Portal width/height must be positive.');
    const resolution = Math.max(16, Math.round(config.resolution ?? 256));
    const texId = config.texId ?? 0;
    const entryMat = rtBuildPortalMatrix(entryAt, entryNormal, entryUp);
    const entryInv = rtInvertRigid(entryMat);
    const exitMat = rtBuildPortalMatrix(exitAt, exitNormal, exitUp);
    const exitInv = rtInvertRigid(exitMat);
    const portalMatrix = mat4Mul(exitMat, mat4Mul(RT_FLIP_Y_180, entryInv));
    const reversePortalMatrix = mat4Mul(entryMat, mat4Mul(RT_FLIP_Y_180, exitInv));
    const portal = {
      id: key, entryAt, entryNormal, entryUp, width, height, exitAt, exitNormal, exitUp, texId, resolution,
      fovDeg: config.fovDeg ?? null, near: config.near ?? null, far: config.far ?? null, aspect: config.aspect ?? null,
      enabled: config.enabled !== false, bidirectional: config.bidirectional === true,
      entryMat, entryInv, exitMat, exitInv, portalMatrix, reversePortalMatrix,
    };
    this._portals.set(key, portal);
    return portal;
  }

  removePortal(id) { return this._portals.delete(String(id)); }
  getPortal(id) { return this._portals.get(String(id)) || null; }
  listPortals() { return [...this._portals.values()]; }
  setPortalEnabled(id, enabled) { const p = this._portals.get(String(id)); if (!p) return false; p.enabled = Boolean(enabled); return true; }
  clear() { this._portals.clear(); }

  computeVirtualCamera(idOrPortal, playerCam) {
    const portal = typeof idOrPortal === 'string' ? this._portals.get(idOrPortal) : idOrPortal;
    if (!portal) throw new Error(`Unknown portal "${idOrPortal}".`);
    const eye = rtAssertVec3(playerCam.eye, 'camera.eye');
    const target = rtAssertVec3(playerCam.target, 'camera.target');
    const camMat = rtBuildCameraWorldMatrix(eye, target, playerCam.up ? rtAssertVec3(playerCam.up, 'camera.up') : null);
    const virtualMat = mat4Mul(portal.portalMatrix, camMat);
    const vEye = [virtualMat[12], virtualMat[13], virtualMat[14]];
    const vRight = rtNorm([virtualMat[0], virtualMat[1], virtualMat[2]], [1, 0, 0]);
    const vUp = rtNorm([virtualMat[4], virtualMat[5], virtualMat[6]], [0, 1, 0]);
    const vForward = rtNorm([-virtualMat[8], -virtualMat[9], -virtualMat[10]], [0, 0, -1]);
    const vTarget = v3Add(vEye, v3Scale(vForward, Math.max(v3Len(v3Sub(target, eye)), 1)));
    const fovDeg = portal.fovDeg ?? playerCam.fovDeg ?? 45;
    const near = portal.near ?? playerCam.near ?? 0.05;
    const far = portal.far ?? playerCam.far ?? 200;
    const aspect = portal.aspect ?? 1;
    return {
      eye: vEye, target: vTarget, up: vUp, right: vRight, forward: vForward, fovDeg, near, far, aspect,
      matrix: virtualMat, view19: rtBuildView19FromCameraMatrix(virtualMat, fovDeg, aspect, near, far),
    };
  }

  update(stage, cameraOverride = null) {
    const playerCam = this._resolveCamera(stage, cameraOverride);
    const results = [];
    for (const portal of this._portals.values()) {
      if (!portal.enabled) continue;
      const virtualCam = this.computeVirtualCamera(portal, playerCam);
      if (stage && typeof stage.renderToTexture === 'function') {
        stage.renderToTexture(portal.texId, virtualCam, portal.resolution, portal.resolution);
      }
      results.push({ id: portal.id, texId: portal.texId, resolution: portal.resolution, virtualCam });
    }
    return results;
  }

  checkTeleport(point, prevPoint, dirOrVelocity = null) {
    const curr = rtAssertVec3(point, 'point'), prev = rtAssertVec3(prevPoint, 'prevPoint');
    const moveVec = dirOrVelocity ? rtAssertVec3(dirOrVelocity, 'dirOrVelocity') : v3Sub(curr, prev);
    let best = null;
    for (const portal of this._portals.values()) {
      if (!portal.enabled) continue;
      const hf = this._testPortalSurface(portal.id, portal.entryInv, portal.portalMatrix, portal.width, portal.height, curr, prev, moveVec, dirOrVelocity !== null);
      if (hf && (!best || hf.t < best.t)) best = hf;
      if (portal.bidirectional) {
        const hr = this._testPortalSurface(portal.id, portal.exitInv, portal.reversePortalMatrix, portal.width, portal.height, curr, prev, moveVec, dirOrVelocity !== null);
        if (hr && (!best || hr.t < best.t)) best = hr;
      }
    }
    return best;
  }

  _testPortalSurface(portalId, invMat, xformMat, width, height, curr, prev, moveVec, hasVel) {
    const prevL = rtTransformPoint(invMat, prev), currL = rtTransformPoint(invMat, curr);
    const z0 = prevL[2], z1 = currL[2];
    if (!(z0 >= -EPS && z1 < 0 && z0 > z1)) return null;
    const t = Math.max(0, Math.min(1, z0 / (z0 - z1)));
    const hx = prevL[0] + (currL[0] - prevL[0]) * t, hy = prevL[1] + (currL[1] - prevL[1]) * t;
    if (Math.abs(hx) > width * 0.5 || Math.abs(hy) > height * 0.5) return null;
    const newPos = rtTransformPoint(xformMat, curr);
    const tVec = rtTransformDir(xformMat, moveVec);
    const res = { portalId, newPos, newDir: rtNorm(tVec, [0, 0, 1]), t, transform: new Float32Array(xformMat) };
    if (hasVel) res.newVelocity = tVec;
    return res;
  }

  _resolveCamera(stage, cameraOverride) {
    if (cameraOverride && Array.isArray(cameraOverride.eye) && Array.isArray(cameraOverride.target)) return cameraOverride;
    if (stage?._camera && Array.isArray(stage._camera.eye) && Array.isArray(stage._camera.target)) return stage._camera;
    if (stage && typeof stage.inspect === 'function') {
      const c = stage.inspect()?.camera;
      if (c && Array.isArray(c.eye) && Array.isArray(c.target)) return c;
    }
    return { eye: [0, 1.5, 4], target: [0, 0, 0], up: [0, 1, 0], fovDeg: 45, near: 0.05, far: 200 };
  }
}

const RT_COLOR_RGBA_KEYS = new Set(['color', 'base_color']);
const RT_COLOR_RGB_KEYS = new Set(['emissive', 'sheen_color', 'sheenColor', 'specular_color', 'specularColor', 'attenuation_color', 'attenuationColor']);
const RT_UNIT_SCALAR_KEYS = new Set(['opacity', 'metallic', 'roughness', 'clearcoat', 'clearcoatRoughness', 'clearcoat_roughness', 'transmission', 'iridescence', 'sheenRoughness', 'sheen_roughness', 'occlusionStrength', 'occlusion_strength', 'anisotropy', 'specularIntensity', 'specular_intensity']);
const RT_NONNEG_SCALAR_KEYS = new Set(['emissiveIntensity', 'ior', 'thickness', 'attenuationDistance', 'attenuation_distance', 'stylizedParam', 'stylized_param', 'normalScale', 'normal_scale', 'anisotropyRotation', 'anisotropy_rotation']);

function rtClamp01(v) { return Math.max(0, Math.min(1, v)); }
function rtLinToSrgb(c) { const x = Math.max(0, c); return x <= 0.0031308 ? 12.92 * x : 1.055 * Math.pow(x, 1 / 2.4) - 0.055; }

function rtParseSrgbRgba(input) {
  if (typeof input === 'string') {
    const m = /^#([0-9a-fA-F]{3}|[0-9a-fA-F]{4}|[0-9a-fA-F]{6}|[0-9a-fA-F]{8})$/.exec(input.trim());
    if (!m) throw new Error(`Invalid hex color "${input}".`);
    const h = m[1];
    if (h.length <= 4) {
      return [parseInt(h[0] + h[0], 16) / 255, parseInt(h[1] + h[1], 16) / 255, parseInt(h[2] + h[2], 16) / 255, h.length === 4 ? parseInt(h[3] + h[3], 16) / 255 : 1];
    }
    return [parseInt(h.slice(0, 2), 16) / 255, parseInt(h.slice(2, 4), 16) / 255, parseInt(h.slice(4, 6), 16) / 255, h.length === 8 ? parseInt(h.slice(6, 8), 16) / 255 : 1];
  }
  if (typeof input === 'number' && Number.isInteger(input) && input >= 0 && input <= 0xffffff) {
    return [((input >> 16) & 0xff) / 255, ((input >> 8) & 0xff) / 255, (input & 0xff) / 255, 1];
  }
  if (Array.isArray(input) && (input.length === 3 || input.length === 4)) {
    const sc = (input[0] > 1 || input[1] > 1 || input[2] > 1) ? 1 / 255 : 1;
    let a = input.length === 4 ? input[3] : 1;
    if (a > 1 && sc !== 1) a *= sc;
    return [rtClamp01(input[0] * sc), rtClamp01(input[1] * sc), rtClamp01(input[2] * sc), rtClamp01(a)];
  }
  throw new Error('Color must be "#hex", 0xrrggbb, or [r, g, b, a?].');
}

function rtSolveCubicBezier(x, x1, y1, x2, y2) {
  const c = rtClamp01(x);
  if (c === 0 || c === 1) return c;
  const sx = t => (((3 * x1 - 3 * x2 + 1) * t + (3 * x2 - 6 * x1)) * t + 3 * x1) * t;
  const dx = t => ((9 * x1 - 9 * x2 + 3) * t + (6 * x2 - 12 * x1)) * t + 3 * x1;
  const sy = t => (((3 * y1 - 3 * y2 + 1) * t + (3 * y2 - 6 * y1)) * t + 3 * y1) * t;
  let t = c;
  for (let i = 0; i < 6; i += 1) {
    const err = sx(t) - c;
    if (Math.abs(err) < 1e-6) return sy(t);
    const d = dx(t);
    if (Math.abs(d) < 1e-6) break;
    t -= err / d;
  }
  let lo = 0, hi = 1; t = c;
  for (let i = 0; i < 16; i += 1) {
    const cur = sx(t);
    if (Math.abs(cur - c) < 1e-6) break;
    if (cur < c) lo = t; else hi = t;
    t = 0.5 * (lo + hi);
  }
  return sy(t);
}

function rtEvalSpring(u, stiffness = 220, damping = 18, mass = 1) {
  const t = rtClamp01(u);
  if (t === 0 || t === 1) return t;
  const k = Math.max(1, stiffness), m = Math.max(0.05, mass), c = Math.max(0.5, damping);
  const zeta = Math.min(0.95, Math.max(0.15, c / (2 * Math.sqrt(k * m))));
  const wd = 1.15 * 2 * Math.PI, st = Math.sqrt(Math.max(1e-4, 1 - zeta * zeta)), wn = wd / st;
  const raw = s => 1 - Math.exp(-zeta * wn * s) * (Math.cos(wd * s) + (zeta / st) * Math.sin(wd * s));
  return raw(t) + (1 - raw(1)) * (t * t * (3 - 2 * t));
}

function rtEvalEasing(u, easing, sp) {
  const t = rtClamp01(u);
  if (typeof easing === 'function') return easing(t);
  if (Array.isArray(easing) && easing.length === 4) return rtSolveCubicBezier(t, easing[0], easing[1], easing[2], easing[3]);
  switch (easing) {
    case 'linear': return t;
    case 'easeInCubic': return t * t * t;
    case 'easeOutCubic': { const inv = 1 - t; return 1 - inv * inv * inv; }
    case 'easeInOutCubic': return t < 0.5 ? 4 * t * t * t : 1 - Math.pow(-2 * t + 2, 3) * 0.5;
    case 'easeOutQuart': { const inv = 1 - t; return 1 - inv * inv * inv * inv; }
    case 'cubicBezier': return rtSolveCubicBezier(t, 0.22, 1, 0.36, 1);
    case 'spring': default: return rtEvalSpring(t, sp?.stiffness ?? 220, sp?.damping ?? 18, sp?.mass ?? 1);
  }
}

export class StateMachine {
  constructor(stage = null) {
    this._stage = null;
    this._states = new Map();
    this._currentState = new Map();
    this._live = new Map();
    this._transitions = new Map();
    this._rules = [];
    this._boundEvents = new Map();
    if (stage) this.bind(stage);
  }

  bind(stage) {
    if (!stage || stage === this._stage) return this;
    this._unbindAllEvents();
    this._stage = stage;
    for (const rule of this._rules) this._ensureEventBound(rule.eventName);
    return this;
  }

  defineState(entityId, stateName, spec = {}) {
    const id = String(entityId || '').trim(), name = String(stateName || '').trim();
    if (!id || !name) throw new Error('defineState requires non-empty entityId and stateName.');
    const state = {};
    if (spec.at !== undefined) state.at = rtAssertVec3(spec.at, `state.${id}.${name}.at`);
    const rawRot = spec.rot ?? spec.rotDeg ?? spec.rot_deg;
    if (rawRot !== undefined) state.rot = rtAssertVec3(rawRot, `state.${id}.${name}.rot`);
    if (spec.scale !== undefined) {
      if (isFiniteNum(spec.scale) && spec.scale > 0) state.scale = [spec.scale, spec.scale, spec.scale];
      else if (Array.isArray(spec.scale) && spec.scale.length === 3 && spec.scale.every(n => isFiniteNum(n) && n > 0)) state.scale = [...spec.scale];
      else throw new Error('State scale must be positive number or [sx, sy, sz].');
    }
    if (spec.material && typeof spec.material === 'object') {
      const out = {};
      for (const [k, v] of Object.entries(spec.material)) {
        if (v === undefined) continue;
        if (RT_COLOR_RGBA_KEYS.has(k)) out[k] = k === 'base_color' && Array.isArray(v) ? [v[0], v[1], v[2], v[3] ?? 1] : rtParseSrgbRgba(v);
        else if (RT_COLOR_RGB_KEYS.has(k)) out[k] = Array.isArray(v) && v.length >= 3 ? [v[0], v[1], v[2]] : rtParseSrgbRgba(v).slice(0, 3);
        else out[k] = Array.isArray(v) ? [...v] : v;
      }
      state.material = out;
    }
    let map = this._states.get(id);
    if (!map) { map = new Map(); this._states.set(id, map); }
    map.set(name, state);
    return this;
  }

  getState(entityId, stateName) { return this._states.get(String(entityId))?.get(String(stateName)) || null; }
  getCurrentState(entityId) { return this._currentState.get(String(entityId)) || null; }
  listStates(entityId) { const m = this._states.get(String(entityId)); return m ? [...m.keys()] : []; }
  hasActiveTransitions() { return this._transitions.size > 0; }
  cancelTransition(entityId) { return this._transitions.delete(String(entityId)); }
  setState(entityId, stateName, stage = this._stage) { return this.transitionTo(entityId, stateName, { duration: 0, easing: 'linear', stage }); }

  transitionTo(entityId, stateName, options = {}) {
    const id = String(entityId || '').trim(), name = String(stateName || '').trim();
    const target = this._states.get(id)?.get(name);
    if (!target) throw new Error(`State "${name}" is not defined for entity "${id}".`);
    const duration = options.duration ?? 0.35;
    if (!isFiniteNum(duration) || duration < 0) throw new Error('Transition duration must be >= 0.');
    const delay = Math.max(0, options.delay ?? 0);
    const activeStage = options.stage || this._stage;
    const from = this._captureOrigin(id, target, activeStage);
    const tr = {
      entityId: id, fromState: this._currentState.get(id) || null, toState: name,
      duration, delay, easing: options.easing ?? 'spring',
      springParams: { stiffness: options.stiffness ?? 220, damping: options.damping ?? 18, mass: options.mass ?? 1 },
      from, to: target, elapsed: 0, done: false,
      onComplete: typeof options.onComplete === 'function' ? options.onComplete : null,
    };
    if (duration === 0 && delay === 0) {
      this._applyInterpolated(tr, 1, activeStage);
      tr.done = true;
      this._transitions.delete(id);
      this._currentState.set(id, name);
      tr.onComplete?.({ entityId: id, state: name });
      return tr;
    }
    this._transitions.set(id, tr);
    return tr;
  }

  step(dt, stage = this._stage) {
    const activeStage = stage || this._stage;
    if (activeStage && !this._stage) this.bind(activeStage);
    if (!isFiniteNum(dt) || dt <= 0) return this._transitions.size;
    const completed = [];
    for (const tr of this._transitions.values()) {
      tr.elapsed += dt;
      if (tr.elapsed < tr.delay) continue;
      const u = tr.duration > 0 ? rtClamp01((tr.elapsed - tr.delay) / tr.duration) : 1;
      const factor = u >= 1 ? 1 : rtEvalEasing(u, tr.easing, tr.springParams);
      this._applyInterpolated(tr, factor, activeStage);
      if (u >= 1) { tr.done = true; completed.push(tr); }
    }
    for (const tr of completed) {
      this._transitions.delete(tr.entityId);
      this._currentState.set(tr.entityId, tr.toState);
      tr.onComplete?.({ entityId: tr.entityId, state: tr.toState });
    }
    return this._transitions.size;
  }

  when(entityId, eventName, handlerOrTransition, stageOverride = null) {
    let matchEntity = entityId, evName = eventName, action = handlerOrTransition, targetStage = stageOverride;
    if (handlerOrTransition === undefined && (typeof eventName === 'function' || (typeof eventName === 'object' && eventName !== null))) {
      matchEntity = '*'; evName = entityId; action = eventName; targetStage = null;
    }
    const cleanEvent = String(evName || '').trim().toLowerCase();
    if (!cleanEvent || action === undefined || action === null) throw new Error('StateMachine.when requires eventName and action.');
    if (targetStage && !this._stage) this.bind(targetStage);
    const rule = { entityId: matchEntity === null || matchEntity === undefined ? '*' : String(matchEntity), eventName: cleanEvent, action, toggleIndex: -1, stageOverride: targetStage };
    this._rules.push(rule);
    this._ensureEventBound(cleanEvent);
    return () => {
      const idx = this._rules.indexOf(rule);
      if (idx >= 0) this._rules.splice(idx, 1);
      if (!this._rules.some(r => r.eventName === cleanEvent) && this._stage && this._boundEvents.has(cleanEvent)) {
        this._stage.off?.(cleanEvent, this._boundEvents.get(cleanEvent));
        this._boundEvents.delete(cleanEvent);
      }
    };
  }

  dispose() { this._unbindAllEvents(); this._rules.length = 0; this._transitions.clear(); }

  _ensureEventBound(ev) {
    if (!this._stage || typeof this._stage.on !== 'function' || this._boundEvents.has(ev)) return;
    const fn = e => this._dispatchEvent(ev, e);
    this._boundEvents.set(ev, fn);
    this._stage.on(ev, fn);
  }
  _unbindAllEvents() {
    if (this._stage && typeof this._stage.off === 'function') {
      for (const [ev, fn] of this._boundEvents.entries()) this._stage.off(ev, fn);
    }
    this._boundEvents.clear();
  }
  _dispatchEvent(evName, event) {
    const evEntity = event?.entity ?? null;
    for (const rule of [...this._rules]) {
      if (rule.eventName !== evName) continue;
      if (rule.entityId !== '*' && rule.entityId !== evEntity) continue;
      const activeStage = rule.stageOverride || this._stage;
      const resolvedId = rule.entityId !== '*' ? rule.entityId : evEntity;
      this._executeRule(rule, resolvedId, event, activeStage);
    }
  }
  _executeRule(rule, resolvedId, event, activeStage) {
    const action = rule.action;
    if (typeof action === 'function') { action(event, { entityId: resolvedId, machine: this, stage: activeStage }); return; }
    if (typeof action === 'string') { if (resolvedId) this.transitionTo(resolvedId, action, { stage: activeStage }); return; }
    if (Array.isArray(action) && action.length > 0) {
      if (!resolvedId) return;
      const cur = this._currentState.get(resolvedId);
      const nextIdx = ((cur ? action.indexOf(cur) : rule.toggleIndex) + 1) % action.length;
      rule.toggleIndex = nextIdx;
      this.transitionTo(resolvedId, action[nextIdx], { stage: activeStage });
      return;
    }
    if (action && typeof action === 'object') {
      const targetId = action.target || resolvedId;
      const audioSpec = action.audio ?? action.sound ?? null;
      if (audioSpec && activeStage?.audio) {
        if (typeof audioSpec === 'string') activeStage.audio.playImpact?.(audioSpec, 0.85);
        else if (typeof audioSpec === 'object') {
          const sid = audioSpec.id || targetId || 'trigger';
          if (audioSpec.freqHz !== undefined) activeStage.audio.playTone?.(sid, audioSpec.freqHz, audioSpec.durationSec ?? 0.2, audioSpec.type);
          else activeStage.audio.playImpact?.(sid, audioSpec.intensity ?? 0.85, audioSpec.pitchHz);
        }
      }
      const opts = { duration: action.duration, easing: action.easing, stiffness: action.stiffness, damping: action.damping, mass: action.mass, delay: action.delay, onComplete: action.onComplete, stage: activeStage };
      if (Array.isArray(action.toggle) && action.toggle.length > 0 && targetId) {
        const cur = this._currentState.get(targetId);
        const nextIdx = ((cur ? action.toggle.indexOf(cur) : rule.toggleIndex) + 1) % action.toggle.length;
        rule.toggleIndex = nextIdx;
        this.transitionTo(targetId, action.toggle[nextIdx], opts);
      } else {
        const nextState = action.to ?? action.state ?? action.transition;
        if (typeof nextState === 'string' && targetId) this.transitionTo(targetId, nextState, opts);
      }
      (action.callback ?? action.onTrigger ?? action.handler)?.(event, { entityId: targetId, machine: this, stage: activeStage });
    }
  }
  _captureOrigin(entityId, target, stage) {
    const live = this._live.get(entityId), ent = stage?._byId?.get?.(entityId) || null, from = {};
    if (target.at !== undefined) from.at = live?.at ? [...live.at] : (Array.isArray(ent?.at) ? [...ent.at] : [0, 0, 0]);
    if (target.rot !== undefined) from.rot = live?.rot ? [...live.rot] : (Array.isArray(ent?.rotDeg) ? [...ent.rotDeg] : [0, 0, 0]);
    if (target.scale !== undefined) from.scale = live?.scale ? [...live.scale] : (Array.isArray(ent?.scale) ? [...ent.scale] : [1, 1, 1]);
    if (target.material !== undefined) {
      from.material = {};
      for (const k of Object.keys(target.material)) {
        if (live?.material?.[k] !== undefined) from.material[k] = Array.isArray(live.material[k]) ? [...live.material[k]] : live.material[k];
        else if (k === 'color' && Array.isArray(ent?.material?.base_color)) {
          const bc = ent.material.base_color;
          from.material.color = [rtClamp01(rtLinToSrgb(bc[0])), rtClamp01(rtLinToSrgb(bc[1])), rtClamp01(rtLinToSrgb(bc[2])), rtClamp01(bc[3] ?? 1)];
        } else if (ent?.material?.[k] !== undefined) from.material[k] = Array.isArray(ent.material[k]) ? [...ent.material[k]] : ent.material[k];
        else from.material[k] = RT_COLOR_RGBA_KEYS.has(k) ? [1, 1, 1, 1] : (k === 'emissive' ? [0, 0, 0] : (RT_COLOR_RGB_KEYS.has(k) ? [1, 1, 1] : (k === 'roughness' ? 0.5 : (k === 'ior' ? 1.5 : 0))));
      }
    }
    return from;
  }
  _applyInterpolated(tr, f, stage) {
    const cur = this._live.get(tr.entityId) || {};
    const movePatch = {}; let hasMove = false;
    const lerp3 = (a, b) => [a[0] + (b[0] - a[0]) * f, a[1] + (b[1] - a[1]) * f, a[2] + (b[2] - a[2]) * f];
    if (tr.to.at !== undefined) { cur.at = lerp3(tr.from.at, tr.to.at); movePatch.at = cur.at; hasMove = true; }
    if (tr.to.rot !== undefined) { cur.rot = lerp3(tr.from.rot, tr.to.rot); movePatch.rotDeg = cur.rot; hasMove = true; }
    if (tr.to.scale !== undefined) { const s = lerp3(tr.from.scale, tr.to.scale); cur.scale = [Math.max(1e-4, s[0]), Math.max(1e-4, s[1]), Math.max(1e-4, s[2])]; movePatch.scale = cur.scale; hasMove = true; }
    let matPatch = null;
    if (tr.to.material !== undefined) {
      matPatch = {}; if (!cur.material) cur.material = {};
      for (const [k, toV] of Object.entries(tr.to.material)) {
        const fromV = tr.from.material?.[k];
        if (RT_COLOR_RGBA_KEYS.has(k) && Array.isArray(toV) && Array.isArray(fromV)) {
          cur.material[k] = matPatch[k] = [rtClamp01(fromV[0] + (toV[0] - fromV[0]) * f), rtClamp01(fromV[1] + (toV[1] - fromV[1]) * f), rtClamp01(fromV[2] + (toV[2] - fromV[2]) * f), rtClamp01(fromV[3] + (toV[3] - fromV[3]) * f)];
        } else if (RT_COLOR_RGB_KEYS.has(k) && Array.isArray(toV) && Array.isArray(fromV)) {
          const hi = k === 'emissive' ? Infinity : 1;
          cur.material[k] = matPatch[k] = [Math.max(0, Math.min(hi, fromV[0] + (toV[0] - fromV[0]) * f)), Math.max(0, Math.min(hi, fromV[1] + (toV[1] - fromV[1]) * f)), Math.max(0, Math.min(hi, fromV[2] + (toV[2] - fromV[2]) * f))];
        } else if (typeof toV === 'number' && typeof fromV === 'number') {
          let val = fromV + (toV - fromV) * f;
          if (RT_UNIT_SCALAR_KEYS.has(k)) val = rtClamp01(val);
          else if (RT_NONNEG_SCALAR_KEYS.has(k)) val = Math.max(0, val);
          cur.material[k] = matPatch[k] = val;
        } else if (f >= 0.5) { cur.material[k] = matPatch[k] = Array.isArray(toV) ? [...toV] : toV; }
      }
    }
    this._live.set(tr.entityId, cur);
    if (hasMove && stage && typeof stage.move === 'function') stage.move(tr.entityId, movePatch);
    if (matPatch && Object.keys(matPatch).length > 0 && stage) {
      if (typeof stage.setMaterial === 'function') stage.setMaterial(tr.entityId, matPatch);
      else if (typeof stage.material === 'function') stage.material(tr.entityId, matPatch);
    }
  }
}

// ---------------------------------------------------------------------------
// Stage Class
// ---------------------------------------------------------------------------

export class Stage {
  static _ControlsClass = CameraControls;

  static useControls(ControlsClass) {
    Stage._ControlsClass = ControlsClass || CameraControls;
  }

  constructor(canvas, viewer, pkg, options = {}) {
    this.canvas = canvas;
    this.viewer = viewer;
    this._pkg = pkg;
    this._maxDpr = options.maxDpr ?? 2;
    this._entities = [];
    this._byId = new Map();
    this._idSeq = 1;
    this._light = 0;
    this._wireframe = false;
    this._environment = defaultEnvironment();
    this._envDirty = false;
    this._particles = [];
    this._procTexCache = new Map();
    this._physicsBinding = null;
    this._meshOpSeq = 1;
    this._worldInstanceOwners = [];
    this._rayBuf6 = new Float32Array(6);
    this._rayBuf7 = new Float32Array(7);
    this._controls = null;
    this._gizmo = null;
    this._hdrState = null;
    this._lineBatches = new Map();
    this._spriteBatches = new Map();
    this._labels = new Map();
    this._labelNextSlot = 200;
    this._dynamicTextures = new Map();
    this._dynamicTextureAliases = new Map();
    this._customShaders = new Map();
    this._postShader = null;
    this._hasSplats = false;
    this.audio = new StageAudio(options.audio || {});
    this._portals = new PortalSystem();
    this._stateMachine = new StateMachine(this);
    this._listeners = new Map();
    this._hoveredEntity = null;
    this._pointerDrag = null;
    this._pointerBound = false;
    this._camera = {
      eye: [2.2, 1.5, 3.6],
      target: [0, 0, 0],
      fovDeg: 38,
      near: 0.05,
      far: 200,
      auto: true,
      preset: 'auto',
    };
    this._mode = 'empty'; // 'empty' | 'streams' | 'world'
    this._matrices = new Float32Array(0);
    this._hasContent = false;
    this._seconds = 0;
    this._rafId = 0;
    this._lastNow = 0;
    this._disposed = false;
    this._resizeObserver = null;
    this._cleanups = [];
    this._readbackCanvas = null;
    this._readbackCtx = null;
    this._cas = new Map();
    this._revLog = [];
    this._headRev = null;

    if (options.autoResize !== false) this._attachResize();
    if (options.controls) this.attachControls(typeof options.controls === 'object' ? options.controls : {});
  }

  /**
   * One-call Stage initialization.
   * Resolves canvas, initializes Komyo WASM, creates Viewer, attaches HiDPI ResizeObserver,
   * loads initial SceneSpec, auto-frames camera if none specified, and renders first frame.
   */
  static async boot(canvasOrSelector, spec = {}, options = {}) {
    const canvas = typeof canvasOrSelector === 'string'
      ? document.querySelector(canvasOrSelector)
      : canvasOrSelector;
    if (!canvas || typeof canvas.getContext !== 'function') {
      fail('INVALID_CANVAS', 'Could not resolve target HTMLCanvasElement.', 'canvas',
        'Pass a valid <canvas> element or CSS selector matching one.');
    }

    let pkg = options.pkg;
    if (!pkg) {
      const pkgUrl = options.pkgUrl || new URL('./pkg/komyo.js', import.meta.url).href;
      pkg = await import(pkgUrl);
    }
    if (!options.skipInit && typeof pkg.default === 'function') {
      await pkg.default(options.wasmUrl);
    }

    const maxDpr = options.maxDpr ?? 2;
    Stage._syncCanvasSize(canvas, maxDpr);
    const viewer = await pkg.Viewer.create(canvas);
    viewer.resize(canvas.width, canvas.height);

    const stage = new Stage(canvas, viewer, pkg, options);
    try {
      await stage._loadSpec(spec);
      if (options.autoRender !== false && stage._hasContent) {
        stage.render(0);
      }
    } catch (err) {
      stage.dispose();
      throw err;
    }
    return stage;
  }

  static _syncCanvasSize(canvas, maxDpr = 2) {
    const cw = canvas.clientWidth;
    const ch = canvas.clientHeight;
    let w, h;
    if (cw > 0 && ch > 0) {
      const dpr = Math.min(globalThis.devicePixelRatio || 1, maxDpr, 4096 / Math.max(cw, ch));
      w = Math.max(1, Math.round(cw * dpr));
      h = Math.max(1, Math.round(ch * dpr));
    } else {
      w = Math.max(1, Math.min(4096, canvas.width || 640));
      h = Math.max(1, Math.min(4096, canvas.height || 480));
    }
    if (canvas.width !== w || canvas.height !== h) {
      canvas.width = w;
      canvas.height = h;
      return true;
    }
    return false;
  }

  _assertAlive() {
    if (this._disposed) {
      fail('DISPOSED', 'Stage has been disposed.', '$', 'Create a new Stage via Stage.boot(...).');
    }
  }

  _attachResize() {
    const onResize = () => {
      if (this._disposed) return;
      if (Stage._syncCanvasSize(this.canvas, this._maxDpr)) {
        this.viewer.resize(this.canvas.width, this.canvas.height);
        if (this._camera.auto && this._hasContent) {
          this._applyCameraPreset(this._camera.preset || 'auto');
        }
        if (this._hasContent && !this._rafId) this.render();
      }
    };
    if (typeof ResizeObserver === 'function') {
      this._resizeObserver = new ResizeObserver(onResize);
      this._resizeObserver.observe(this.canvas);
    }
    if (typeof globalThis.addEventListener === 'function') {
      globalThis.addEventListener('resize', onResize);
      this._cleanups.push(() => globalThis.removeEventListener('resize', onResize));
    }
  }

  attachControls(opts = {}) {
    this._assertAlive();
    if (this._controls) {
      this._controls.dispose();
      this._controls = null;
    }
    const cfg = typeof opts === 'object' && opts !== null ? opts : {};
    const Ctor = cfg.ControlsClass || Stage._ControlsClass || CameraControls;
    const ctrl = new Ctor(this, cfg);
    this._controls = ctrl;
    return ctrl;
  }

  _syncEnvironment() {
    if (typeof this.viewer?.setEnvironment !== 'function') return;
    if (!this._envDirty && isLegacyDefaultEnvironment(this._environment)) return;
    const envToSend = cloneEnvironment(this._environment);
    if (!this._hasContent && envToSend.hdr_env_texture !== null) {
      envToSend.hdr_env_texture = null;
    }
    this.viewer.setEnvironment(JSON.stringify(envToSend));
  }

  _reattachHdr() {
    if (!this._hdrState) return;
    if (this._hdrState.kind === 'bytes' && typeof this.viewer?.loadHdrEnvironment === 'function') {
      const texId = this.viewer.loadHdrEnvironment(this._hdrState.bytes, this._hdrState.intensity, this._hdrState.rotation);
      this._environment.hdr_env_texture = texId;
      this._environment.hdr_env_intensity = this._hdrState.intensity;
      this._environment.hdr_env_rotation = this._hdrState.rotation;
      this._envDirty = true;
    } else if (this._hdrState.kind === 'exr' && typeof this.viewer?.loadAsset === 'function') {
      const info = JSON.parse(this.viewer.loadAsset(this._hdrState.bytes, 'exr'));
      this._environment.hdr_env_texture = info.texture_id;
      this._environment.hdr_env_intensity = this._hdrState.intensity;
      this._environment.hdr_env_rotation = this._hdrState.rotation;
      this._envDirty = true;
    } else if (this._hdrState.kind === 'studio' && typeof this.viewer?.setStudioHdr === 'function') {
      const texId = this.viewer.setStudioHdr(this._hdrState.intensity, this._hdrState.rotation);
      this._environment.hdr_env_texture = texId;
      this._environment.hdr_env_intensity = this._hdrState.intensity;
      this._environment.hdr_env_rotation = this._hdrState.rotation;
      this._envDirty = true;
    }
  }

  _reattachOverlays() {
    if (this._dynamicTextures.size > 0 && typeof this.viewer?.addTexture === 'function') {
      const remapped = new Map();
      for (const [oldId, rec] of this._dynamicTextures) {
        const newId = this.viewer.addTexture(rec.width, rec.height, rec.rgba, rec.samplerJson || undefined);
        rec.texId = newId;
        remapped.set(oldId, newId);
        if (rec.handleId !== undefined) this._dynamicTextureAliases.set(rec.handleId, newId);
      }
      if (remapped.size > 0) {
        const nextMap = new Map();
        for (const [oldId, rec] of this._dynamicTextures) {
          nextMap.set(remapped.get(oldId) ?? oldId, rec);
        }
        this._dynamicTextures = nextMap;
        for (const [, batch] of this._spriteBatches) {
          if (batch.texId !== null && batch.texId !== undefined && remapped.has(batch.texId)) {
            batch.texId = remapped.get(batch.texId);
          }
        }
        const supportsPhysical = typeof this.viewer?.setMaterialPhysical === 'function';
        for (const ent of this._entities) {
          const bm = ent.material?.base_map;
          if (bm && ent.materialIndex >= 0 && !ent._procTexRefs) {
            const targetId = remapped.get(bm.texture) ?? this._dynamicTextureAliases.get(bm.texture) ?? bm.texture;
            bm.texture = targetId;
            this.viewer.setMaterial(ent.materialIndex, JSON.stringify(serializeMaterialForWasm(ent.material, supportsPhysical, null)));
          }
        }
      }
    }
    if (this._labels.size > 0 && typeof this.viewer?.addTexture === 'function' && typeof this.viewer?.setSpriteBatch === 'function') {
      for (const [, lbl] of this._labels) {
        const newTex = this.viewer.addTexture(
          lbl.width,
          lbl.height,
          lbl.rgba,
          '{"wrap_u":"clamp_to_edge","wrap_v":"clamp_to_edge","filter":"linear"}',
        );
        lbl.texId = newTex;
        this.viewer.setSpriteBatch(lbl.slot, lbl.spriteData, newTex);
      }
    }
    if (this._lineBatches.size > 0 && typeof this.viewer?.setLineBatch === 'function') {
      for (const [slot, data] of this._lineBatches) {
        this.viewer.setLineBatch(slot, data);
      }
    }
    if (this._spriteBatches.size > 0 && typeof this.viewer?.setSpriteBatch === 'function') {
      for (const [slot, batch] of this._spriteBatches) {
        this.viewer.setSpriteBatch(slot, batch.data, batch.texId ?? undefined);
      }
    }
    if (this._gizmo && this._gizmo.entityId) {
      this._gizmo.update();
    }
    if (typeof this.viewer?.setMorphTargets === 'function') {
      for (const ent of this._entities) {
        if (ent._gpuMorph && ent.geometryIndex >= 0) {
          const gm = ent._gpuMorph;
          this.viewer.setMorphTargets(ent.geometryIndex, gm.targetCount, gm.posDeltas, gm.normalDeltas);
          if (gm.weights && typeof this.viewer?.setMorphWeights === 'function') {
            this.viewer.setMorphWeights(ent.geometryIndex, gm.weights);
          }
        }
      }
    }
  }

  _ensureContentForOverlay() {
    if (this._hasContent) return;
    this._uploadEmptyHolder();
    this._hasContent = true;
    this._reattachHdr();
    this._syncEnvironment();
  }

  _uploadEmptyHolder() {
    const layout = {
      geometries: [{ vertex_count: 3, index_count: 3 }],
      materials: [{
        name: '',
        base_color: [0, 0, 0, 0],
        metallic: 0,
        roughness: 1,
        emissive: [0, 0, 0],
        normal_scale: 1,
        alpha_cutoff: 0.5,
        blend: false,
        double_sided: false,
        unlit: true,
      }],
      textures: [],
      instances: [{ geometry: 0, material: 0 }],
    };
    const vertices = new Float32Array([
      0, -1e6, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0,
      1e-4, -1e6, 0, 0, 1, 0, 1, 0, 0, 0, 0, 0,
      0, -1e6, 1e-4, 0, 1, 0, 0, 1, 0, 0, 0, 0,
    ]);
    const indices = new Uint32Array([0, 1, 2]);
    const matrices = new Float32Array([1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]);
    this.viewer.upload(JSON.stringify(layout), vertices, indices, new Uint8Array(0), matrices);
    this._matrices = matrices;
    this._worldInstanceOwners = [];
    this._mode = 'streams';
  }

  _reattachParticles() {
    if (!this._particles.length || typeof this.viewer?.createParticles !== 'function') return;
    for (let i = 0; i < this._particles.length; i++) {
      this._particles[i].emitterId = this.viewer.createParticles(JSON.stringify(this._particles[i].config));
    }
    this._hasContent = true;
  }

  async _loadSpec(spec) {
    if (!spec || typeof spec !== 'object') return;
    if (spec.light !== undefined) this._light = resolveLight(spec.light, 'spec.light');
    if (spec.wireframe !== undefined) this._wireframe = Boolean(spec.wireframe);
    if (spec.environment !== undefined) {
      this._environment = normalizeEnvironment(spec.environment, this._environment, 'spec.environment');
      this._envDirty = true;
    }
    if (Array.isArray(spec.lights)) {
      this._environment = normalizeEnvironment({ lights: spec.lights }, this._environment, 'spec.lights');
      this._envDirty = true;
    }
    if (spec.sky !== undefined) {
      this.setSky(spec.sky);
    }
    if (spec.fog !== undefined) {
      this.setFog(spec.fog);
    }
    if (spec.bloom !== undefined) {
      this.setBloom(spec.bloom);
    }
    if (spec.tonemap !== undefined) {
      this.setTonemap(spec.tonemap);
    }
    if (spec.ibl !== undefined) {
      this.setIbl(spec.ibl);
    }
    if (spec.ssao !== undefined) {
      this.setSsao(spec.ssao);
    }
    if (spec.dof !== undefined) {
      this.setDof(spec.dof);
    }
    if (spec.colorGrade !== undefined || spec.grade !== undefined) {
      this.setColorGrade(spec.colorGrade ?? spec.grade);
    }
    if (spec.fxaa !== undefined) {
      this.setFxaa(spec.fxaa);
    }
    if (spec.shadowSoftness !== undefined || spec.shadow_softness !== undefined) {
      this.setShadowSoftness(spec.shadowSoftness ?? spec.shadow_softness);
    }
    if (spec.clipPlanes !== undefined || spec.clip_planes !== undefined) {
      this.setClipPlanes(spec.clipPlanes ?? spec.clip_planes);
    }
    if (spec.shadowMapSize !== undefined || spec.shadow_map_size !== undefined) {
      this.setShadowMapSize(spec.shadowMapSize ?? spec.shadow_map_size);
    }
    if (spec.spotShadowIndex !== undefined || spec.spot_shadow_index !== undefined) {
      this.setSpotShadow(spec.spotShadowIndex ?? spec.spot_shadow_index);
    }
    if (spec.shadowCascades !== undefined || spec.shadow_cascades !== undefined) {
      this.setShadowCascades(spec.shadowCascades ?? spec.shadow_cascades);
    }
    if (spec.pointShadowIndex !== undefined || spec.point_shadow_index !== undefined) {
      this.setPointShadow(spec.pointShadowIndex ?? spec.point_shadow_index);
    }
    if (spec.ssr !== undefined) {
      this.setSsr(spec.ssr);
    }
    if (spec.oit !== undefined || spec.oitEnabled !== undefined || spec.oit_enabled !== undefined) {
      this.setOit(spec.oit ?? spec.oitEnabled ?? spec.oit_enabled);
    }
    if (spec.bloomMips !== undefined || spec.bloom_mip_levels !== undefined) {
      this.setBloomMips(spec.bloomMips ?? spec.bloom_mip_levels);
    }
    if (spec.hdrStudio || spec.hdr_studio) {
      this._hdrState = { kind: 'studio', intensity: 1.0, rotation: 0.0 };
    }

    const list = Array.isArray(spec.entities) ? spec.entities : [];
    for (let i = 0; i < list.length; i++) {
      const item = list[i];
      if (!item || typeof item !== 'object') {
        fail('INVALID_ENTITY', `Entity at index ${i} must be an object.`, `spec.entities[${i}]`,
          'Provide { id, shape, ... } or { id, glb, ... }.');
      }
      if (item.glb !== undefined) {
        if (item.async) {
          await this._addGlbInternal(item.glb, item, false, `spec.entities[${i}]`, true);
        } else {
          await this._addGlbInternal(item.glb, item, false, `spec.entities[${i}]`, false);
        }
      } else {
        this._addPrimitiveInternal(item, false, `spec.entities[${i}]`);
      }
    }
    if (this._entities.length > 0) this._rebuildGpu();
    else if (this._envDirty || this._hdrState) {
      if (this._hdrState) this._ensureContentForOverlay();
      else this._syncEnvironment();
    }

    if (spec.camera !== undefined) {
      this.camera(spec.camera);
    } else if (this._entities.length > 0) {
      this._applyCameraPreset('auto');
    }
    if (this._controls) this._controls.syncFromStage(this, true);
  }

  _aspect() {
    return (this.canvas.width || 640) / Math.max(1, this.canvas.height || 480);
  }

  _nextId(prefix = 'entity') {
    let id = `${prefix}_${this._idSeq++}`;
    while (this._byId.has(id)) id = `${prefix}_${this._idSeq++}`;
    return id;
  }

  _entityWorldBounds(ent) {
    if (ent.kind === 'primitive' && ent.shape?.type === 'sphere') {
      const lx = (ent.localMax[0] - ent.localMin[0]) * 0.5;
      const ly = (ent.localMax[1] - ent.localMin[1]) * 0.5;
      const lz = (ent.localMax[2] - ent.localMin[2]) * 0.5;
      if (Math.abs(lx - ly) < 1e-4 && Math.abs(ly - lz) < 1e-4) {
        const m = ent.matrix;
        const cx0 = (ent.localMin[0] + ent.localMax[0]) * 0.5;
        const cy0 = (ent.localMin[1] + ent.localMax[1]) * 0.5;
        const cz0 = (ent.localMin[2] + ent.localMax[2]) * 0.5;
        const cx = m[0] * cx0 + m[4] * cy0 + m[8] * cz0 + m[12];
        const cy = m[1] * cx0 + m[5] * cy0 + m[9] * cz0 + m[13];
        const cz = m[2] * cx0 + m[6] * cy0 + m[10] * cz0 + m[14];
        const hx = lx * Math.hypot(m[0], m[4], m[8]);
        const hy = ly * Math.hypot(m[1], m[5], m[9]);
        const hz = lz * Math.hypot(m[2], m[6], m[10]);
        return {
          min: [cx - hx, cy - hy, cz - hz],
          max: [cx + hx, cy + hy, cz + hz],
          center: [cx, cy, cz],
          half: [hx, hy, hz],
        };
      }
    }
    return transformAABB(ent.localMin, ent.localMax, ent.matrix);
  }

  _recomputeHierarchy() {
    const state = new Map();
    const visit = (ent) => {
      const st = state.get(ent.id) || 0;
      if (st === 2) return;
      if (st === 1) {
        fail('CYCLE_DETECTED', `Scene graph cycle detected involving entity "${ent.id}".`, 'hierarchy',
          'Remove the circular parent link via stage.unparent(...).');
      }
      state.set(ent.id, 1);
      if (!ent.localMatrix) {
        ent.localMatrix = composeTRS(ent.at, ent.rotDeg, ent.scale, ent.lookAt);
      }
      if (ent.parent !== null && ent.parent !== undefined) {
        const pEnt = this._byId.get(ent.parent);
        if (!pEnt) {
          fail('UNKNOWN_ENTITY', `Entity "${ent.id}" references missing parent "${ent.parent}".`, 'parent',
            `Available ids: ${this._entities.map(e => e.id).join(', ') || '(none)'}.`);
        }
        visit(pEnt);
        ent._effectiveVisible = Boolean(ent.visible !== false) && Boolean(pEnt._effectiveVisible !== false);
        ent.matrix = mat4Mul(pEnt.matrix, ent.localMatrix, new Float32Array(16));
      } else {
        ent._effectiveVisible = Boolean(ent.visible !== false);
        ent.matrix = new Float32Array(ent.localMatrix);
      }
      state.set(ent.id, 2);
    };
    for (const ent of this._entities) visit(ent);
  }

  _syncTransformsToGpu() {
    this._recomputeHierarchy();
    if (!this._hasContent) return;
    if (this._mode === 'streams') {
      let any = false;
      for (const ent of this._entities) {
        if (ent.instanceIndex >= 0) {
          this._matrices.set(ent.matrix, ent.instanceIndex * 16);
          any = true;
        }
      }
      if (any) this.viewer.setTransforms(this._matrices);
    } else if (this._mode === 'world') {
      for (const ent of this._entities) {
        if (ent.actorId >= 0) this.viewer.moveActor(ent.actorId, ent.matrix);
      }
    }
    if (this._gizmo && this._gizmo.entityId) this._gizmo.update();
  }

  _sceneWorldBounds() {
    if (!this._entities.length) {
      return { min: [-0.5, -0.5, -0.5], max: [0.5, 0.5, 0.5], center: [0, 0, 0], half: [0.5, 0.5, 0.5] };
    }
    const vis = this._entities.filter(e => e._effectiveVisible !== false);
    const list = vis.length > 0 ? vis : this._entities;
    const min = [Infinity, Infinity, Infinity];
    const max = [-Infinity, -Infinity, -Infinity];
    for (const ent of list) {
      const b = this._entityWorldBounds(ent);
      for (let k = 0; k < 3; k++) {
        if (b.min[k] < min[k]) min[k] = b.min[k];
        if (b.max[k] > max[k]) max[k] = b.max[k];
      }
    }
    return {
      min,
      max,
      center: [(min[0] + max[0]) * 0.5, (min[1] + max[1]) * 0.5, (min[2] + max[2]) * 0.5],
      half: [(max[0] - min[0]) * 0.5, (max[1] - min[1]) * 0.5, (max[2] - min[2]) * 0.5],
    };
  }

  _updateNearFar() {
    const sb = this._sceneWorldBounds();
    const sceneRadius = Math.max(v3Len(sb.half), 0.1);
    const camDist = Math.max(v3Len(v3Sub(this._camera.eye, sb.center)), 0.1);
    const targetDist = Math.max(v3Len(v3Sub(this._camera.eye, this._camera.target)), 0.05);
    this._camera.near = Math.max(0.01, Math.min(targetDist * 0.05, Math.max(0.01, (camDist - sceneRadius * 1.4) * 0.15)));
    this._camera.far = Math.max(camDist + sceneRadius * 4, targetDist * 20, 100);
  }

  _frameBounds(bounds, { fill = 0.72, yawDeg = 25, pitchDeg = 18, fovDeg } = {}) {
    if (fovDeg !== undefined) {
      if (!isFiniteNum(fovDeg) || fovDeg < 1 || fovDeg > 175) {
        fail('INVALID_CAMERA', 'fovDeg must be in [1, 175].', 'camera.fovDeg', 'Use e.g. 38 or 45.');
      }
      this._camera.fovDeg = fovDeg;
    }
    const clampedFill = Math.max(0.1, Math.min(0.95, fill));
    const yaw = yawDeg * DEG2RAD;
    const pitch = Math.max(-88, Math.min(88, pitchDeg)) * DEG2RAD;
    const dir = [
      Math.sin(yaw) * Math.cos(pitch),
      Math.sin(pitch),
      Math.cos(yaw) * Math.cos(pitch),
    ];
    const forward = [-dir[0], -dir[1], -dir[2]];
    const worldUp = Math.abs(forward[1]) > 0.999 ? [0, 0, -1] : [0, 1, 0];
    const right = v3Norm(v3Cross(forward, worldUp));
    const up = v3Cross(right, forward);

    const h = bounds.half;
    const radius = Math.max(v3Len(h), 0.01);
    const halfRight = Math.abs(right[0]) * h[0] + Math.abs(right[1]) * h[1] + Math.abs(right[2]) * h[2];
    const halfUp = Math.abs(up[0]) * h[0] + Math.abs(up[1]) * h[1] + Math.abs(up[2]) * h[2];
    const halfDepth = Math.abs(forward[0]) * h[0] + Math.abs(forward[1]) * h[1] + Math.abs(forward[2]) * h[2];

    const tanY = Math.tan(this._camera.fovDeg * DEG2RAD * 0.5);
    const tanX = tanY * this._aspect();
    const distV = halfUp / (clampedFill * tanY) + halfDepth;
    const distH = halfRight / (clampedFill * tanX) + halfDepth;
    const dist = Math.max(distV, distH, radius * 1.15, 0.25);

    this._camera.target = [...bounds.center];
    this._camera.eye = v3Add(bounds.center, v3Scale(dir, dist));
    this._updateNearFar();
  }

  _applyCameraPreset(presetName, overrides = {}) {
    const key = String(presetName).toLowerCase();
    const preset = CAMERA_PRESETS[key];
    if (!preset) {
      fail('INVALID_CAMERA', `Unknown camera preset "${presetName}".`, 'camera.preset',
        `Use one of: ${Object.keys(CAMERA_PRESETS).join(', ')}.`);
    }
    this._frameBounds(this._sceneWorldBounds(), {
      yawDeg: overrides.yawDeg ?? preset.yawDeg,
      pitchDeg: overrides.pitchDeg ?? preset.pitchDeg,
      fill: overrides.fill ?? preset.fill,
      fovDeg: overrides.fovDeg,
    });
    this._camera.preset = key;
    this._camera.auto = key === 'auto';
  }

  // -------------------------------------------------------------------------
  // GPU Upload / Mount Management
  // -------------------------------------------------------------------------

  _rebuildGpu() {
    this._recomputeHierarchy();
    const hasOverlays = this._lineBatches.size > 0 || this._spriteBatches.size > 0 ||
      this._labels.size > 0 || (this._gizmo && this._gizmo.entityId);
    if (this._entities.length === 0) {
      if (hasOverlays || this._hdrState) {
        this._uploadEmptyHolder();
        this._hasContent = true;
        this._reattachHdr();
        this._syncEnvironment();
        this._reattachOverlays();
        this._reattachParticles();
        return;
      }
      this._mode = 'empty';
      this._hasContent = this._particles.length > 0 || this._hasSplats;
      this._matrices = new Float32Array(0);
      this._worldInstanceOwners = [];
      if (this._envDirty) this._syncEnvironment();
      return;
    }

    const visibleEnts = this._entities.filter(e => e._effectiveVisible !== false);
    if (visibleEnts.length === 0) {
      for (const ent of this._entities) {
        ent.materialIndex = -1;
        ent.instanceIndex = -1;
        ent.actorId = -1;
      }
      this._uploadEmptyHolder();
      this._hasContent = true;
      this._reattachHdr();
      this._syncEnvironment();
      this._reattachOverlays();
      this._reattachParticles();
      return;
    }

    const hasGlb = visibleEnts.some(e => e.kind === 'glb');
    if (!hasGlb) {
      this._uploadStreams(visibleEnts);
    } else {
      this._mountWorld(visibleEnts);
    }
    this._hasContent = true;
    this._reattachHdr();
    this._syncEnvironment();
    this._reattachOverlays();
    this._reattachParticles();
  }

  _getProceduralTexture(kind, size = 256, seed = 1) {
    const edge = Math.max(32, Math.min(512, Math.floor(size || 256)));
    const s = Math.max(0, Math.floor(seed || 1));
    const key = `${kind}:${edge}:${s}`;
    let cached = this._procTexCache.get(key);
    if (cached) return cached;
    if (typeof this._pkg?.proceduralTexture !== 'function') {
      fail('UNSUPPORTED', 'Current WASM build does not expose proceduralTexture.', 'material.texture');
    }
    const triple = this._pkg.proceduralTexture(kind, edge, s);
    const albedo = triple[0];
    const normal = triple[1];
    const mr = triple[2];
    const actualEdge = Math.round(Math.sqrt(albedo.byteLength / 4)) || edge;
    cached = { width: actualEdge, height: actualEdge, albedo, normal, mr };
    this._procTexCache.set(key, cached);
    return cached;
  }

  _uploadStreams(visibleEnts = this._entities.filter(e => e._effectiveVisible !== false)) {
    const geomMap = new Map();
    const geomParts = [];
    const texMap = new Map();
    const rgbaChunks = [];
    let totalRgbaBytes = 0;
    const layout = { geometries: [], materials: [], textures: [], instances: [] };
    const supportsPhysical = typeof this.viewer?.setMaterialPhysical === 'function';
    let totalFloats = 0;
    let totalIndices = 0;

    for (const ent of this._entities) {
      ent.geometryIndex = -1;
      ent.materialIndex = -1;
      ent.instanceIndex = -1;
      ent.actorId = -1;
    }

    for (let i = 0; i < visibleEnts.length; i++) {
      const ent = visibleEnts[i];
      let gIdx = geomMap.get(ent.mesh.key);
      if (gIdx === undefined) {
        gIdx = layout.geometries.length;
        geomMap.set(ent.mesh.key, gIdx);
        geomParts.push(ent.mesh);
        layout.geometries.push({
          vertex_count: ent.mesh.vertices.length / STRIDE,
          index_count: ent.mesh.indices.length,
        });
        totalFloats += ent.mesh.vertices.length;
        totalIndices += ent.mesh.indices.length;
      }
      let procTexRefs = null;
      if (ent.material?.texture) {
        const texSize = ent.material.texture_size ?? 256;
        const texSeed = ent.material.texture_seed ?? 1;
        const tKey = `${ent.material.texture}:${texSize}:${texSeed}`;
        let indices3 = texMap.get(tKey);
        if (!indices3) {
          const set = this._getProceduralTexture(ent.material.texture, texSize, texSeed);
          const albedoIdx = layout.textures.length;
          layout.textures.push({ width: set.width, height: set.height });
          rgbaChunks.push(set.albedo);
          totalRgbaBytes += set.albedo.byteLength;
          const normalIdx = layout.textures.length;
          layout.textures.push({ width: set.width, height: set.height });
          rgbaChunks.push(set.normal);
          totalRgbaBytes += set.normal.byteLength;
          const mrIdx = layout.textures.length;
          layout.textures.push({ width: set.width, height: set.height });
          rgbaChunks.push(set.mr);
          totalRgbaBytes += set.mr.byteLength;
          indices3 = { albedoIdx, normalIdx, mrIdx };
          texMap.set(tKey, indices3);
        }
        procTexRefs = { ...indices3, scale: ent.material.texture_scale ?? 1 };
      }
      const mIdx = layout.materials.length;
      const matWire = serializeMaterialForWasm(ent.material, supportsPhysical, procTexRefs);
      if (!procTexRefs && matWire.base_map !== undefined) {
        // Dynamic textures are attached right after upload in _reattachOverlays().
        delete matWire.base_map;
      }
      layout.materials.push(matWire);
      ent._procTexRefs = procTexRefs;
      ent.geometryIndex = gIdx;
      ent.materialIndex = mIdx;
      ent.instanceIndex = i;
      ent.actorId = -1;
      layout.instances.push({ geometry: gIdx, material: mIdx });
    }

    const vertices = new Float32Array(totalFloats);
    const indices = new Uint32Array(totalIndices);
    let vOff = 0, iOff = 0;
    for (const part of geomParts) {
      vertices.set(part.vertices, vOff);
      indices.set(part.indices, iOff);
      vOff += part.vertices.length;
      iOff += part.indices.length;
    }

    let rgba;
    if (totalRgbaBytes > 0) {
      rgba = new Uint8Array(totalRgbaBytes);
      let rOff = 0;
      for (const chunk of rgbaChunks) {
        rgba.set(chunk, rOff);
        rOff += chunk.byteLength;
      }
    } else {
      rgba = new Uint8Array(0);
    }

    const matrices = new Float32Array(visibleEnts.length * 16);
    for (let i = 0; i < visibleEnts.length; i++) {
      matrices.set(visibleEnts[i].matrix, i * 16);
    }

    this.viewer.upload(JSON.stringify(layout), vertices, indices, rgba, matrices);
    this._matrices = matrices;
    this._worldInstanceOwners = visibleEnts.map(e => e.id);
    this._mode = 'streams';
  }

  _mountWorld(visibleEnts = this._entities.filter(e => e._effectiveVisible !== false)) {
    const world = new this._pkg.World();
    let materialCursor = 0;
    for (const ent of this._entities) {
      ent.materialIndex = -1;
      ent.instanceIndex = -1;
      ent.actorId = -1;
    }
    const primitives = visibleEnts.filter(e => e.kind === 'primitive');
    const glbs = visibleEnts.filter(e => e.kind === 'glb');
    const owners = [];

    // Mount primitives first so each primitive has a deterministic 1-to-1 material index.
    for (const ent of primitives) {
      const glbBytes = encodePrimitiveGlb(ent.mesh, ent.material);
      ent.actorId = world.addGlb(glbBytes, ent.matrix, false);
      ent.materialIndex = materialCursor;
      materialCursor += 1;
      owners.push(ent.id);
    }

    for (const ent of glbs) {
      if (ent.predecodedImages && typeof world.addGlbPredecoded === 'function') {
        ent.actorId = world.addGlbPredecoded(ent.bytes, ent.matrix, ent.animated, ent.predecodedImages);
      } else {
        ent.actorId = world.addGlb(ent.bytes, ent.matrix, ent.animated);
      }
      ent.materialIndex = materialCursor;
      materialCursor += ent.materialCount;
      for (let k = 0; k < (ent.instanceCount || 1); k++) owners.push(ent.id);
      if (ent.animated) {
        const info = JSON.parse(world.rigInfo(ent.actorId));
        if (!ent.rig) {
          ent.rig = {
            names: info.names || [],
            rotations: Float32Array.from(info.rotations || []),
            humanoid: info.humanoid || {},
          };
          ent.pose = new Float32Array(ent.rig.rotations);
        }
      }
    }

    this.viewer.mount(world);
    const supportsPhysical = typeof this.viewer?.setMaterialPhysical === 'function';
    if (supportsPhysical) {
      for (const ent of primitives) {
        if (hasPhysicalMaterial(ent.material)) {
          this.viewer.setMaterial(ent.materialIndex, JSON.stringify(serializeMaterialForWasm(ent.material, true)));
        }
      }
    }
    for (const ent of glbs) {
      if (ent.animated && ent.pose) {
        this.viewer.poseActor(ent.actorId, ent.pose);
      }
      if (ent.morphWeights && typeof this.viewer?.setMorphWeights === 'function') {
        this.viewer.setMorphWeights(ent.actorId, ent.morphWeights);
      }
    }
    this._worldInstanceOwners = owners;
    this._mode = 'world';
  }

  // -------------------------------------------------------------------------
  // Public Scene Authoring API
  // -------------------------------------------------------------------------

  _addPrimitiveInternal(spec, syncGpu = true, path = 'entity') {
    this._assertAlive();
    if (!spec || typeof spec !== 'object') {
      fail('INVALID_ENTITY', 'Entity specification must be an object.', path,
        'Pass { id?, shape, at?, rotDeg?, scale?, lookAt?, material? }.');
    }
    const shape = normalizeShape(spec.shape ?? 'box', `${path}.shape`);
    const id = spec.id !== undefined ? String(spec.id) : this._nextId(shape.type);
    if (!id.length) fail('INVALID_ID', 'Entity id must be non-empty.', `${path}.id`, 'Provide a non-empty string id.');
    if (this._byId.has(id)) {
      fail('DUPLICATE_ID', `Entity "${id}" already exists.`, `${path}.id`,
        'Choose a unique id or update the existing entity with stage.move / stage.material.');
    }
    const at = parseVec3(spec.at, [0, 0, 0], `${path}.at`);
    const rotDeg = parseVec3(spec.rotDeg ?? spec.rot_deg, [0, 0, 0], `${path}.rotDeg`);
    const scale = parseScale(spec.scale, [1, 1, 1], `${path}.scale`);
    const lookAt = (spec.lookAt ?? spec.look_at) !== undefined && (spec.lookAt ?? spec.look_at) !== null
      ? parseVec3(spec.lookAt ?? spec.look_at, [0, 0, 0], `${path}.lookAt`)
      : null;
    const material = normalizeMaterial(spec.material, null, `${path}.material`);
    const mesh = buildPrimitiveMesh(shape);
    const localMatrix = composeTRS(at, rotDeg, scale, lookAt);
    const parentId = spec.parent !== undefined && spec.parent !== null && String(spec.parent).length > 0
      ? String(spec.parent)
      : null;
    const visible = spec.visible !== undefined ? Boolean(spec.visible) : true;
    const rawLods = spec.lodDistances ?? spec.lod_distances ?? spec.lods;

    const ent = {
      id,
      kind: 'primitive',
      shape,
      mesh,
      localMin: mesh.localMin,
      localMax: mesh.localMax,
      triangles: mesh.triangles,
      at,
      rotDeg,
      scale,
      lookAt,
      localMatrix,
      matrix: new Float32Array(localMatrix),
      parent: parentId,
      visible,
      _effectiveVisible: visible,
      lodLevels: [],
      _lodBaseMesh: null,
      _lodMeshCache: null,
      _activeLodRatio: 1,
      material,
      materialIndex: -1,
      instanceIndex: -1,
      actorId: -1,
    };
    this._entities.push(ent);
    this._byId.set(id, ent);
    if (Array.isArray(rawLods) && rawLods.length > 0) {
      ent.lodLevels = this._normalizeLodLevels(rawLods, `${path}.lodDistances`);
      ent._lodBaseMesh = mesh;
      ent._lodMeshCache = new Map();
    }
    if (syncGpu) {
      try {
        this._rebuildGpu();
      } catch (err) {
        this._entities.pop();
        this._byId.delete(id);
        throw err;
      }
      if (this._camera.auto) this._applyCameraPreset(this._camera.preset || 'auto');
    } else if (!parentId || this._byId.has(parentId)) {
      this._recomputeHierarchy();
    }
    return this._makeEntityHandle(ent);
  }

  add(spec) {
    return this._addPrimitiveInternal(spec, true, 'add');
  }

  spawn(spec) {
    return this._addPrimitiveInternal(spec, true, 'spawn');
  }

  box(opts = {}) {
    const { size, width, height, depth, ...rest } = opts;
    return this.add({ ...rest, shape: { type: 'box', size, width, height, depth } });
  }

  plane(opts = {}) {
    const { size, width, depth, ...rest } = opts;
    return this.add({ ...rest, shape: { type: 'plane', size, width, depth } });
  }

  sphere(opts = {}) {
    const { radius, segments, rings, ...rest } = opts;
    return this.add({ ...rest, shape: { type: 'sphere', radius, segments, rings } });
  }

  cylinder(opts = {}) {
    const { radius, radiusTop, radiusBottom, height, segments, ...rest } = opts;
    return this.add({ ...rest, shape: { type: 'cylinder', radius, radiusTop, radiusBottom, height, segments } });
  }

  capsule(opts = {}) {
    const { radius, height, segments, ...rest } = opts;
    return this.add({ ...rest, shape: { type: 'capsule', radius, height, segments } });
  }

  torus(opts = {}) {
    const { majorRadius, minorRadius, majorSegments, minorSegments, ...rest } = opts;
    return this.add({ ...rest, shape: { type: 'torus', majorRadius, minorRadius, majorSegments, minorSegments } });
  }

  cone(opts = {}) {
    const { radius, height, segments, ...rest } = opts;
    return this.add({ ...rest, shape: { type: 'cone', radius, height, segments } });
  }

  grid(opts = {}) {
    const { size, width, depth, divisions, ...rest } = opts;
    return this.add({ ...rest, shape: { type: 'grid', size, width, depth, divisions } });
  }

  ring(opts = {}) {
    const { innerRadius, outerRadius, segments, ...rest } = opts;
    return this.add({ ...rest, shape: { type: 'ring', innerRadius, outerRadius, segments } });
  }

  octahedron(opts = {}) {
    const { radius, ...rest } = opts;
    return this.add({ ...rest, shape: { type: 'octahedron', radius } });
  }

  icosahedron(opts = {}) {
    const { radius, ...rest } = opts;
    return this.add({ ...rest, shape: { type: 'icosahedron', radius } });
  }

  roundedBox(opts = {}) {
    const { size, width, height, depth, radius, segments, ...rest } = opts;
    return this.add({ ...rest, shape: { type: 'roundedBox', size, width, height, depth, radius, segments } });
  }

  torusKnot(opts = {}) {
    const { p, q, radius, tube, tubularSegments, radialSegments, ...rest } = opts;
    return this.add({ ...rest, shape: { type: 'torusKnot', p, q, radius, tube, tubularSegments, radialSegments } });
  }

  tube(opts = {}) {
    const { points, pts, radius, tubularSegments, radialSegments, closed, ...rest } = opts;
    return this.add({ ...rest, shape: { type: 'tube', points: points ?? pts, radius, tubularSegments, radialSegments, closed } });
  }

  lathe(opts = {}) {
    const { points, pts, profile, segments, ...rest } = opts;
    return this.add({ ...rest, shape: { type: 'lathe', points: points ?? pts ?? profile, segments } });
  }

  extrude(opts = {}) {
    const { points, pts, polygon, depth, bevel, bevelSize, bevelSegments, ...rest } = opts;
    return this.add({ ...rest, shape: { type: 'extrude', points: points ?? pts ?? polygon, depth, bevel: bevel ?? bevelSize, bevelSegments } });
  }

  terrain(opts = {}) {
    const { size, divisions, divs, height, heightScale, seed, octaves, ...rest } = opts;
    return this.add({ ...rest, shape: { type: 'terrain', size, divisions: divisions ?? divs, height: height ?? heightScale, seed, octaves } });
  }

  alignY0(id, { syncGpu = true } = {}) {
    this._assertAlive();
    const ent = this._byId.get(id);
    if (!ent) {
      fail('UNKNOWN_ENTITY', `Cannot ground unknown entity "${id}".`, 'alignY0.id',
        `Available ids: ${this._entities.map(e => e.id).join(', ') || '(none)'}.`);
    }
    const wb = this._entityWorldBounds(ent);
    const nextAt = [ent.at[0], ent.at[1] - wb.min[1], ent.at[2]];
    ent.at = nextAt;
    ent.localMatrix = composeTRS(ent.at, ent.rotDeg, ent.scale, ent.lookAt);
    if (syncGpu) this._syncTransformsToGpu();
    else this._recomputeHierarchy();
    return this;
  }

  snapTo(id, targetId, side = 'top', { syncGpu = true } = {}) {
    this._assertAlive();
    const ent = this._byId.get(id);
    if (!ent) {
      fail('UNKNOWN_ENTITY', `Cannot snap unknown entity "${id}".`, 'snapTo.id',
        `Available ids: ${this._entities.map(e => e.id).join(', ') || '(none)'}.`);
    }
    const target = this._byId.get(targetId);
    if (!target) {
      fail('UNKNOWN_ENTITY', `Cannot snap to unknown target "${targetId}".`, 'snapTo.target',
        `Available ids: ${this._entities.map(e => e.id).join(', ') || '(none)'}.`);
    }
    const eb = this._entityWorldBounds(ent);
    const tb = this._entityWorldBounds(target);
    const nextAt = [...ent.at];
    const dir = String(side).toLowerCase();
    switch (dir) {
      case 'top':    nextAt[1] += tb.max[1] - eb.min[1]; break;
      case 'bottom': nextAt[1] += tb.min[1] - eb.max[1]; break;
      case 'right':  nextAt[0] += tb.max[0] - eb.min[0]; break;
      case 'left':   nextAt[0] += tb.min[0] - eb.max[0]; break;
      case 'front':  nextAt[2] += tb.max[2] - eb.min[2]; break;
      case 'back':   nextAt[2] += tb.min[2] - eb.max[2]; break;
      default:
        fail('INVALID_SIDE', `Unknown snap side "${side}".`, 'snapTo.side',
          'Use "top", "bottom", "left", "right", "front", or "back".');
    }
    ent.at = nextAt;
    ent.localMatrix = composeTRS(ent.at, ent.rotDeg, ent.scale, ent.lookAt);
    if (syncGpu) this._syncTransformsToGpu();
    else this._recomputeHierarchy();
    return this;
  }

  placeOn(id, targetId, { syncGpu = true } = {}) {
    this._assertAlive();
    if (id === targetId) {
      fail('INVALID_ARGUMENT', `Cannot place entity "${id}" onto itself.`, 'placeOn.target');
    }
    const ent = this._byId.get(id);
    if (!ent) {
      fail('UNKNOWN_ENTITY', `Cannot place unknown entity "${id}".`, 'placeOn.id',
        `Available ids: ${this._entities.map(e => e.id).join(', ') || '(none)'}.`);
    }
    const target = this._byId.get(targetId);
    if (!target) {
      fail('UNKNOWN_ENTITY', `Cannot place onto unknown target "${targetId}".`, 'placeOn.target',
        `Available ids: ${this._entities.map(e => e.id).join(', ') || '(none)'}.`);
    }
    const eb = this._entityWorldBounds(ent);
    const tb = this._entityWorldBounds(target);
    ent.at = [
      ent.at[0] + (tb.center[0] - eb.center[0]),
      ent.at[1] + (tb.max[1] - eb.min[1]),
      ent.at[2] + (tb.center[2] - eb.center[2]),
    ];
    ent.localMatrix = composeTRS(ent.at, ent.rotDeg, ent.scale, ent.lookAt);
    if (syncGpu) this._syncTransformsToGpu();
    else this._recomputeHierarchy();
    return this;
  }

  // -------------------------------------------------------------------------
  // Scene Graph Hierarchy, Visibility & Auto-LOD
  // -------------------------------------------------------------------------

  parent(childId, parentId) {
    this._assertAlive();
    if (parentId === null || parentId === undefined || parentId === '') {
      return this.unparent(childId);
    }
    const child = this._byId.get(childId);
    if (!child) {
      fail('UNKNOWN_ENTITY', `Entity "${childId}" not found.`, 'parent.childId',
        `Available ids: ${this._entities.map(e => e.id).join(', ') || '(none)'}.`);
    }
    const par = this._byId.get(parentId);
    if (!par) {
      fail('UNKNOWN_ENTITY', `Parent entity "${parentId}" not found.`, 'parent.parentId',
        `Available ids: ${this._entities.map(e => e.id).join(', ') || '(none)'}.`);
    }
    if (childId === parentId) {
      fail('CYCLE_DETECTED', `Cannot parent entity "${childId}" to itself.`, 'parent');
    }
    let cur = par;
    while (cur && cur.parent) {
      if (cur.parent === childId) {
        fail('CYCLE_DETECTED', `Parenting "${childId}" to "${parentId}" creates a cycle.`, 'parent');
      }
      cur = this._byId.get(cur.parent);
    }
    const prevVis = child._effectiveVisible;
    child.parent = parentId;
    this._recomputeHierarchy();
    if (child._effectiveVisible !== prevVis) {
      this._rebuildGpu();
    } else {
      this._syncTransformsToGpu();
    }
    return this;
  }

  unparent(childId) {
    this._assertAlive();
    const child = this._byId.get(childId);
    if (!child) {
      fail('UNKNOWN_ENTITY', `Entity "${childId}" not found.`, 'unparent.childId',
        `Available ids: ${this._entities.map(e => e.id).join(', ') || '(none)'}.`);
    }
    const prevVis = child._effectiveVisible;
    child.parent = null;
    this._recomputeHierarchy();
    if (child._effectiveVisible !== prevVis) {
      this._rebuildGpu();
    } else {
      this._syncTransformsToGpu();
    }
    return this;
  }

  setVisible(id, visible) {
    this._assertAlive();
    const ent = this._byId.get(id);
    if (!ent) {
      fail('UNKNOWN_ENTITY', `Entity "${id}" not found.`, 'setVisible.id',
        `Available ids: ${this._entities.map(e => e.id).join(', ') || '(none)'}.`);
    }
    const next = Boolean(visible);
    if (ent.visible === next) return this;
    ent.visible = next;
    this._rebuildGpu();
    return this;
  }

  _normalizeLodLevels(levels, path = 'lod') {
    if (!Array.isArray(levels)) {
      fail('INVALID_LOD', 'LOD levels must be an array of [distance, ratio] pairs.', path);
    }
    const parsed = levels.map((item, idx) => {
      let dist, ratio;
      if (Array.isArray(item) && item.length === 2) {
        [dist, ratio] = item;
      } else if (item && typeof item === 'object') {
        dist = item.distance ?? item.dist;
        ratio = item.ratio;
      } else {
        fail('INVALID_LOD', `Invalid LOD level at index ${idx}.`, `${path}[${idx}]`);
      }
      if (!isFiniteNum(dist) || dist < 0) {
        fail('INVALID_LOD', `LOD distance must be >= 0 at index ${idx}.`, `${path}[${idx}]`);
      }
      if (!isFiniteNum(ratio) || ratio < 0.05 || ratio > 1.0) {
        fail('INVALID_LOD', `LOD simplify ratio must be in [0.05, 1.0] at index ${idx}.`, `${path}[${idx}]`);
      }
      return [dist, ratio];
    });
    parsed.sort((a, b) => a[0] - b[0]);
    return parsed;
  }

  setLod(id, levels) {
    this._assertAlive();
    const ent = this._byId.get(id);
    if (!ent) {
      fail('UNKNOWN_ENTITY', `Entity "${id}" not found.`, 'setLod.id',
        `Available ids: ${this._entities.map(e => e.id).join(', ') || '(none)'}.`);
    }
    if (!ent.mesh) {
      fail('MESH_UNAVAILABLE', `Entity "${id}" has no editable mesh for Auto-LOD.`, 'setLod.id');
    }
    if (!ent._lodBaseMesh) ent._lodBaseMesh = ent.mesh;
    if (!ent._lodMeshCache) ent._lodMeshCache = new Map();
    ent.lodLevels = this._normalizeLodLevels(levels, 'setLod.levels');
    this.updateLods({ syncGpu: true });
    return this;
  }

  updateLods({ syncGpu = true } = {}) {
    this._assertAlive();
    let changed = false;
    for (const ent of this._entities) {
      if (!ent.lodLevels || ent.lodLevels.length === 0 || !ent._lodBaseMesh) continue;
      const wb = this._entityWorldBounds(ent);
      const dist = v3Len(v3Sub(wb.center, this._camera.eye));
      let ratio = 1.0;
      for (const [d, r] of ent.lodLevels) {
        if (dist >= d) ratio = r;
      }
      if (Math.abs(ratio - (ent._activeLodRatio ?? 1.0)) > 1e-4) {
        let nextMesh;
        if (ratio >= 0.999) {
          nextMesh = ent._lodBaseMesh;
        } else {
          const cacheKey = Math.round(ratio * 10000);
          nextMesh = ent._lodMeshCache.get(cacheKey);
          if (!nextMesh) {
            nextMesh = this._runMeshOp({ op: 'simplify', ratio }, ent._lodBaseMesh, null, `lod:${cacheKey}`);
            ent._lodMeshCache.set(cacheKey, nextMesh);
          }
        }
        ent.mesh = nextMesh;
        ent.localMin = [...nextMesh.localMin];
        ent.localMax = [...nextMesh.localMax];
        ent.triangles = nextMesh.triangles;
        ent._activeLodRatio = ratio;
        changed = true;
      }
    }
    if (changed && syncGpu && this._hasContent) {
      this._rebuildGpu();
    }
    return this;
  }

  _runMeshOp(opSpec, meshA, meshB = null, keyTag = 'op') {
    if (typeof this._pkg?.meshOp !== 'function') {
      fail('UNSUPPORTED', 'Current WASM build does not expose meshOp.', keyTag);
    }
    const out = this._pkg.meshOp(
      JSON.stringify(opSpec),
      meshA.vertices,
      meshA.indices,
      meshB ? meshB.vertices : EMPTY_F32,
      meshB ? meshB.indices : EMPTY_U32,
    );
    const vertices = out[0];
    const indices = out[1];
    const { localMin, localMax } = computeVertexBounds(vertices);
    return {
      key: `${meshA.key}|${keyTag}:${this._meshOpSeq++}`,
      vertices,
      indices,
      localMin,
      localMax,
      triangles: indices.length / 3,
    };
  }

  _getEntityEditableMesh(id, path) {
    const ent = this._byId.get(id);
    if (!ent) {
      fail('UNKNOWN_ENTITY', `Entity "${id}" not found.`, `${path}.id`,
        `Available ids: ${this._entities.map(e => e.id).join(', ') || '(none)'}.`);
    }
    const mesh = ent.mesh || (ent.bytes ? extractGlbGeometry(ent.bytes) : null);
    if (!mesh) {
      fail('MESH_UNAVAILABLE', `Entity "${id}" has no editable triangle mesh.`, `${path}.id`);
    }
    return { ent, mesh };
  }

  subdivide(id, levels = 1, { syncGpu = true } = {}) {
    this._assertAlive();
    const lv = Math.floor(levels);
    if (!Number.isInteger(lv) || lv < 1 || lv > 3) {
      fail('INVALID_ARGUMENT', 'subdivide levels must be an integer in [1, 3].', 'subdivide.levels');
    }
    const { ent, mesh } = this._getEntityEditableMesh(id, 'subdivide');
    const next = this._runMeshOp({ op: 'subdivide', levels: lv }, mesh, null, `subdiv:${lv}`);
    ent.mesh = next;
    ent.localMin = [...next.localMin];
    ent.localMax = [...next.localMax];
    ent.triangles = next.triangles;
    if (syncGpu) this._rebuildGpu();
    return this;
  }

  simplify(id, ratio = 0.5, { syncGpu = true } = {}) {
    this._assertAlive();
    if (!isFiniteNum(ratio) || ratio < 0.05 || ratio > 1.0) {
      fail('INVALID_ARGUMENT', 'simplify ratio must be in [0.05, 1.0].', 'simplify.ratio');
    }
    const { ent, mesh } = this._getEntityEditableMesh(id, 'simplify');
    const next = this._runMeshOp({ op: 'simplify', ratio }, mesh, null, `simp:${ratio}`);
    ent.mesh = next;
    ent.localMin = [...next.localMin];
    ent.localMax = [...next.localMax];
    ent.triangles = next.triangles;
    if (syncGpu) this._rebuildGpu();
    return this;
  }

  smooth(id, iterations = 3, lambda = 0.4, { syncGpu = true } = {}) {
    this._assertAlive();
    const iters = Math.floor(iterations);
    if (!Number.isInteger(iters) || iters < 1 || iters > 20) {
      fail('INVALID_ARGUMENT', 'smooth iterations must be an integer in [1, 20].', 'smooth.iterations');
    }
    if (!isFiniteNum(lambda) || lambda < 0.05 || lambda > 0.7) {
      fail('INVALID_ARGUMENT', 'smooth lambda must be in [0.05, 0.7].', 'smooth.lambda');
    }
    const { ent, mesh } = this._getEntityEditableMesh(id, 'smooth');
    const next = this._runMeshOp({ op: 'smooth', iterations: iters, lambda }, mesh, null, `smooth:${iters}`);
    ent.mesh = next;
    ent.localMin = [...next.localMin];
    ent.localMax = [...next.localMax];
    ent.triangles = next.triangles;
    if (syncGpu) this._rebuildGpu();
    return this;
  }

  csg(id, op, aId, bId, resolution = 36, { syncGpu = true } = {}) {
    this._assertAlive();
    const targetId = String(id || '').trim();
    if (!targetId.length) {
      fail('INVALID_ID', 'csg target id must be non-empty.', 'csg.id');
    }
    const normOp = CSG_OP_ALIASES[String(op || '').trim().toLowerCase()];
    if (!normOp) {
      fail('INVALID_ARGUMENT', `Unknown CSG op "${op}".`, 'csg.op', 'Use "union", "subtract", or "intersect".');
    }
    const res = Math.floor(resolution);
    if (!Number.isInteger(res) || res < 16 || res > 96) {
      fail('INVALID_ARGUMENT', 'csg resolution must be an integer in [16, 96].', 'csg.resolution');
    }
    const { ent: entA, mesh: meshA } = this._getEntityEditableMesh(aId, 'csg.a');
    const { ent: entB, mesh: meshB } = this._getEntityEditableMesh(bId, 'csg.b');
    const worldA = transformMeshByMatrix(meshA, entA.matrix, 'wA');
    const worldB = transformMeshByMatrix(meshB, entB.matrix, 'wB');
    const worldOut = this._runMeshOp({ op: normOp, resolution: res }, worldA, worldB, `${normOp}:${res}`);

    if (targetId === aId) {
      const localOut = transformMeshByMatrix(worldOut, mat4InvertAffine(entA.matrix), 'loc');
      entA.mesh = localOut;
      entA.localMin = [...localOut.localMin];
      entA.localMax = [...localOut.localMax];
      entA.triangles = localOut.triangles;
      if (syncGpu) this._rebuildGpu();
      return this;
    }

    if (this._byId.has(targetId)) {
      fail('DUPLICATE_ID', `Entity "${targetId}" already exists.`, 'csg.id',
        'Pass a fresh id or id === aId to replace the left operand in place.');
    }
    const ent = {
      id: targetId,
      kind: 'primitive',
      shape: { type: 'box', size: [1, 1, 1] },
      mesh: worldOut,
      localMin: [...worldOut.localMin],
      localMax: [...worldOut.localMax],
      triangles: worldOut.triangles,
      at: [0, 0, 0],
      rotDeg: [0, 0, 0],
      scale: [1, 1, 1],
      lookAt: null,
      matrix: mat4Identity(),
      material: entA.material ? cloneMaterial(entA.material) : cloneMaterial(MATERIAL_PRESETS.matte),
      materialIndex: -1,
      instanceIndex: -1,
      actorId: -1,
    };
    this._entities.push(ent);
    this._byId.set(targetId, ent);
    if (syncGpu) {
      this._rebuildGpu();
      if (this._camera.auto) this._applyCameraPreset(this._camera.preset || 'auto');
    }
    return this;
  }

  scatter(templateOrId, {
    count = 8,
    radius = 3,
    seed = 42,
    center = [0, 0, 0],
    idPrefix,
    alignY0 = true,
    randomYaw = true,
    scaleRange = [0.85, 1.15],
    syncGpu = true,
  } = {}) {
    this._assertAlive();
    if (!Number.isInteger(count) || count < 1 || count > 10000) {
      fail('INVALID_SCATTER', 'scatter count must be an integer in [1, 10000].', 'scatter.count', 'Pass e.g. count: 12.');
    }
    if (!isFiniteNum(radius) || radius < 0) {
      fail('INVALID_SCATTER', 'scatter radius must be >= 0.', 'scatter.radius', 'Pass e.g. radius: 3.');
    }
    const c = parseVec3(center, [0, 0, 0], 'scatter.center');
    const rng = mulberry32(seed);
    let sourceEnt = null;
    let baseSpec = null;
    if (typeof templateOrId === 'string') {
      sourceEnt = this._byId.get(templateOrId);
      if (!sourceEnt) {
        fail('UNKNOWN_ENTITY', `Cannot scatter unknown template entity "${templateOrId}".`, 'scatter.template',
          'Pass an existing entity id or a PrimitiveEntitySpec object.');
      }
    } else if (templateOrId && typeof templateOrId === 'object') {
      baseSpec = templateOrId;
    } else {
      fail('INVALID_SCATTER', 'scatter requires an entity id or primitive spec.', 'scatter.template',
        'Pass e.g. { shape: "sphere", radius: 0.2, material: "gold" } or an existing entity id.');
    }

    const prefix = idPrefix || (sourceEnt ? `${sourceEnt.id}_s` : `${baseSpec.id || 'scatter'}`);
    const sMin = Array.isArray(scaleRange) ? scaleRange[0] : 1;
    const sMax = Array.isArray(scaleRange) ? scaleRange[1] : 1;
    const created = [];

    for (let i = 0; i < count; i++) {
      const r = Math.sqrt(rng()) * radius;
      const theta = rng() * Math.PI * 2;
      const x = c[0] + Math.cos(theta) * r;
      const z = c[2] + Math.sin(theta) * r;
      const y = c[1];
      const yaw = randomYaw ? rng() * 360 : (sourceEnt ? sourceEnt.rotDeg[1] : (baseSpec.rotDeg?.[1] ?? 0));
      const mul = sMin + (sMax - sMin) * rng();
      let id = `${prefix}_${i}`;
      while (this._byId.has(id)) id = this._nextId(prefix);

      if (sourceEnt) {
        const baseScale = sourceEnt.scale;
        const nextScale = [baseScale[0] * mul, baseScale[1] * mul, baseScale[2] * mul];
        const nextRot = [sourceEnt.rotDeg[0], yaw, sourceEnt.rotDeg[2]];
        if (sourceEnt.kind === 'primitive') {
          this._addPrimitiveInternal({
            id,
            shape: sourceEnt.shape,
            at: [x, y, z],
            rotDeg: nextRot,
            scale: nextScale,
            material: sourceEnt.material,
          }, false, `scatter[${i}]`);
          if (sourceEnt.mesh) {
            const spawned = this._byId.get(id);
            spawned.mesh = sourceEnt.mesh;
            spawned.localMin = [...sourceEnt.localMin];
            spawned.localMax = [...sourceEnt.localMax];
            spawned.triangles = sourceEnt.triangles;
          }
        } else {
          this._registerGlbBytes(sourceEnt.bytes, {
            id,
            at: [x, y, z],
            rotDeg: nextRot,
            scale: nextScale,
            animated: false,
            clips: false,
          }, false, `scatter[${i}]`);
        }
      } else {
        const baseScale = parseScale(baseSpec.scale, [1, 1, 1], 'scatter.scale');
        const nextScale = [baseScale[0] * mul, baseScale[1] * mul, baseScale[2] * mul];
        const baseRot = parseVec3(baseSpec.rotDeg, [0, 0, 0], 'scatter.rotDeg');
        this._addPrimitiveInternal({
          ...baseSpec,
          id,
          at: [x, y, z],
          rotDeg: [baseRot[0], yaw, baseRot[2]],
          scale: nextScale,
        }, false, `scatter[${i}]`);
      }
      if (alignY0) this.alignY0(id, { syncGpu: false });
      created.push(id);
    }

    if (syncGpu) this._rebuildGpu();
    return created;
  }

  checkManifold(id, eps = 1e-5) {
    this._assertAlive();
    const ent = this._byId.get(id);
    if (!ent) {
      fail('UNKNOWN_ENTITY', `Cannot inspect topology of unknown entity "${id}".`, 'checkManifold.id',
        `Available ids: ${this._entities.map(e => e.id).join(', ') || '(none)'}.`);
    }
    const mesh = ent.mesh || (ent.bytes ? extractGlbGeometry(ent.bytes) : null);
    if (!mesh) {
      fail('TOPOLOGY_UNAVAILABLE', `Entity "${id}" has no readable triangle geometry.`, 'checkManifold.id',
        'Use a procedural mesh or standard uncompressed glTF 2.0 binary.');
    }
    return checkManifoldMesh(mesh, eps);
  }

  exportGlb() {
    this._assertAlive();
    return encodeSceneGlb(this._entities);
  }

  async addGlb(urlOrBytes, opts = {}) {
    return this._addGlbInternal(urlOrBytes, opts, true, 'addGlb', false);
  }

  async addGlbAsync(urlOrBytes, opts = {}) {
    return this._addGlbInternal(urlOrBytes, opts, true, 'addGlbAsync', true);
  }

  async _addGlbInternal(urlOrBytes, opts = {}, syncGpu = true, path = 'addGlb', parallelDecode = false) {
    this._assertAlive();
    let bytes;
    if (typeof urlOrBytes === 'string' || urlOrBytes instanceof URL) {
      const res = await fetch(urlOrBytes);
      if (!res.ok) {
        fail('GLB_FETCH_FAILED', `Failed to fetch GLB (${res.status} ${res.statusText}).`, path,
          'Verify the URL is reachable and served with CORS/same-origin access.');
      }
      bytes = new Uint8Array(await res.arrayBuffer());
    } else if (urlOrBytes instanceof Uint8Array) {
      bytes = urlOrBytes;
    } else if (urlOrBytes instanceof ArrayBuffer) {
      bytes = new Uint8Array(urlOrBytes);
    } else if (ArrayBuffer.isView(urlOrBytes)) {
      bytes = new Uint8Array(urlOrBytes.buffer, urlOrBytes.byteOffset, urlOrBytes.byteLength);
    } else {
      fail('INVALID_GLB', 'Expected a URL string, ArrayBuffer, or Uint8Array.', path,
        'Pass a URL or binary glTF bytes to stage.addGlb(...).');
    }
    let predecodedImages = null;
    if (parallelDecode) {
      predecodedImages = await decodeGlbImagesAsync(this._pkg.World, bytes, opts);
    }
    return this._registerGlbBytes(bytes, { ...opts, _predecodedImages: predecodedImages }, syncGpu, path);
  }

  _registerGlbBytes(bytes, opts = {}, syncGpu = true, path = 'addGlb') {
    const meta = inspectGlbBytes(bytes);
    const id = opts.id !== undefined ? String(opts.id) : this._nextId('actor');
    if (!id.length) fail('INVALID_ID', 'Actor id must be non-empty.', `${path}.id`, 'Provide a non-empty string id.');
    if (this._byId.has(id)) {
      fail('DUPLICATE_ID', `Entity "${id}" already exists.`, `${path}.id`, 'Choose a unique id.');
    }
    const at = parseVec3(opts.at, [0, 0, 0], `${path}.at`);
    const rotDeg = parseVec3(opts.rotDeg ?? opts.rot_deg, [0, 0, 0], `${path}.rotDeg`);
    const scale = parseScale(opts.scale, [1, 1, 1], `${path}.scale`);
    const lookAt = (opts.lookAt ?? opts.look_at) !== undefined && (opts.lookAt ?? opts.look_at) !== null
      ? parseVec3(opts.lookAt ?? opts.look_at, [0, 0, 0], `${path}.lookAt`)
      : null;
    const localMatrix = composeTRS(at, rotDeg, scale, lookAt);
    const parentId = opts.parent !== undefined && opts.parent !== null && String(opts.parent).length > 0
      ? String(opts.parent)
      : null;
    const visible = opts.visible !== undefined ? Boolean(opts.visible) : true;
    const animated = opts.animated !== false;
    const probeClips = opts.clips !== false;

    const ent = {
      id,
      kind: 'glb',
      bytes,
      predecodedImages: opts._predecodedImages || null,
      animated,
      localMin: meta.localMin,
      localMax: meta.localMax,
      frontYaw: meta.frontYaw,
      triangles: meta.triangles,
      instanceCount: meta.instanceCount,
      morphTargetCount: meta.morphTargetCount,
      morphWeights: null,
      materialCount: meta.materialCount,
      hasSkin: meta.hasSkin,
      at,
      rotDeg,
      scale,
      lookAt,
      localMatrix,
      matrix: new Float32Array(localMatrix),
      parent: parentId,
      visible,
      _effectiveVisible: visible,
      lodLevels: [],
      _lodBaseMesh: null,
      _lodMeshCache: null,
      _activeLodRatio: 1,
      material: null,
      materialIndex: -1,
      instanceIndex: -1,
      actorId: -1,
      rig: null,
      pose: null,
      clips: [],
      warnings: [],
      playback: null,
    };

    if (animated && probeClips && meta.animationCount > 0 && this._pkg.RotationClip) {
      for (let i = 0; i < meta.animationCount; i++) {
        try {
          const clip = this._pkg.RotationClip.fromGlb(bytes, i, true);
          ent.clips.push({
            index: i,
            name: meta.animationNames[i] || `clip_${i}`,
            duration: clip.duration,
            nodeCount: clip.nodeCount,
            clip,
          });
        } catch (err) {
          ent.warnings.push(`Skipped animation ${i} (${meta.animationNames[i]}): ${err?.message || err}`);
        }
      }
    }

    this._entities.push(ent);
    this._byId.set(id, ent);
    try {
      if (syncGpu) {
        this._rebuildGpu();
        if (this._camera.auto) this._applyCameraPreset(this._camera.preset || 'auto');
      }
    } catch (err) {
      // Roll back cleanly if WASM rejects the GLB.
      this._freeEntityClips(ent);
      this._entities.pop();
      this._byId.delete(id);
      if (syncGpu && this._entities.length > 0) this._rebuildGpu();
      throw err;
    }
    return this._makeActorHandle(ent);
  }

  _freeEntityClips(ent) {
    if (!ent.clips) return;
    for (const c of ent.clips) {
      try { c.clip.free(); } catch { /* already freed */ }
    }
    ent.clips = [];
  }

  _resolveClip(ent, clipRef, path = 'clip') {
    if (!ent.clips || !ent.clips.length) {
      fail('NO_CLIPS', `Actor "${ent.id}" has no embedded rotation clips.`, path,
        'Load a GLB with LINEAR rotation channels or pose bones directly via setBone.');
    }
    if (typeof clipRef === 'number') {
      const bySlot = ent.clips[clipRef] || ent.clips.find(c => c.index === clipRef);
      if (!bySlot) {
        fail('UNKNOWN_CLIP', `Clip index ${clipRef} not found on actor "${ent.id}".`, path,
          `Available clip indices: 0..${ent.clips.length - 1}.`);
      }
      return bySlot;
    }
    if (typeof clipRef === 'string') {
      const found = ent.clips.find(c => c.name === clipRef);
      if (!found) {
        fail('UNKNOWN_CLIP', `Clip "${clipRef}" not found on actor "${ent.id}".`, path,
          `Available clips: ${ent.clips.map(c => c.name).join(', ')}.`);
      }
      return found;
    }
    fail('INVALID_CLIP', 'Clip selector must be an index or name.', path, 'Pass e.g. 0 or clip name.');
  }

  _resolveBoneNode(ent, boneName, path = 'bone') {
    if (!ent.rig) {
      fail('NO_RIG', `Entity "${ent.id}" does not have a live skeleton rig.`, path,
        'Load the GLB with { animated: true }.');
    }
    if (typeof boneName === 'number' && Number.isInteger(boneName) && boneName >= 0 && boneName < ent.rig.names.length) {
      return boneName;
    }
    if (typeof boneName !== 'string' || !boneName.length) {
      fail('INVALID_BONE', 'Bone name must be a non-empty string or node index.', path,
        'Use a humanoid bone name (e.g. "head", "hips") or glTF node name.');
    }
    if (Object.hasOwn(ent.rig.humanoid, boneName)) return ent.rig.humanoid[boneName];
    const lower = boneName.toLowerCase();
    for (const [k, v] of Object.entries(ent.rig.humanoid)) {
      if (k.toLowerCase() === lower) return v;
    }
    const exactIdx = ent.rig.names.indexOf(boneName);
    if (exactIdx !== -1) return exactIdx;
    const ciIdx = ent.rig.names.findIndex(n => n.toLowerCase() === lower);
    if (ciIdx !== -1) return ciIdx;
    const sample = Object.keys(ent.rig.humanoid).slice(0, 8);
    const available = sample.length ? sample.join(', ') : ent.rig.names.filter(Boolean).slice(0, 8).join(', ');
    fail('UNKNOWN_BONE', `Unknown bone "${boneName}" on actor "${ent.id}".`, path,
      available ? `Try one of: ${available}.` : 'Inspect actor.nodeNames for valid bone names.');
  }

  _playActor(ent, clipRef = 0, { loop = true, speed = 1, time = 0 } = {}, path = 'play') {
    this._assertAlive();
    const entry = this._resolveClip(ent, clipRef, path);
    if (!isFiniteNum(speed) || !isFiniteNum(time)) {
      fail('INVALID_PLAYBACK', 'speed and time must be finite numbers.', path, 'Use finite numeric values.');
    }
    ent.playback = {
      entry,
      time,
      loop: Boolean(loop),
      speed,
      blend: null,
    };
    this._sampleActorPose(ent, 0);
  }

  _crossfadeActor(ent, toClipRef, duration = 0.25, { loop = true, speed = 1 } = {}, path = 'crossfade') {
    this._assertAlive();
    const toEntry = this._resolveClip(ent, toClipRef, path);
    if (!isFiniteNum(duration) || duration <= 0) {
      this._playActor(ent, toClipRef, { loop, speed, time: 0 }, path);
      return;
    }
    if (!ent.playback) {
      this._playActor(ent, toClipRef, { loop, speed, time: 0 }, path);
      return;
    }
    const fromEntry = ent.playback.entry;
    const fromTime = ent.playback.time;
    ent.playback = {
      entry: toEntry,
      time: 0,
      loop: Boolean(loop),
      speed,
      blend: { fromEntry, fromTime, elapsed: 0, duration },
    };
    this._sampleActorPose(ent, 0);
  }

  _setActorBone(ent, boneName, { pitchDeg = 0, yawDeg = 0, rollDeg = 0 } = {}, path = 'setBone') {
    this._assertAlive();
    const nodeIdx = this._resolveBoneNode(ent, boneName, path);
    if (!isFiniteNum(pitchDeg) || !isFiniteNum(yawDeg) || !isFiniteNum(rollDeg)) {
      fail('INVALID_ROTATION', 'Bone angles must be finite numbers in degrees.', path,
        'Pass numeric { pitchDeg, yawDeg, rollDeg }.');
    }
    const base = nodeIdx * 4;
    const rest = [
      ent.rig.rotations[base],
      ent.rig.rotations[base + 1],
      ent.rig.rotations[base + 2],
      ent.rig.rotations[base + 3],
    ];
    const delta = quatFromEulerYXZ(pitchDeg, yawDeg, rollDeg);
    const composed = quatMul(rest, delta);
    ent.pose[base] = composed[0];
    ent.pose[base + 1] = composed[1];
    ent.pose[base + 2] = composed[2];
    ent.pose[base + 3] = composed[3];
    ent.playback = null;
    if (this._mode === 'world' && ent.actorId >= 0) {
      this.viewer.poseActor(ent.actorId, ent.pose);
    }
  }

  _resetActorPose(ent) {
    this._assertAlive();
    if (!ent.rig || !ent.pose) return;
    ent.pose.set(ent.rig.rotations);
    ent.playback = null;
    if (this._mode === 'world' && ent.actorId >= 0) {
      this.viewer.poseActor(ent.actorId, ent.pose);
    }
  }

  _sampleActorPose(ent, dt) {
    if (!ent.playback || !ent.pose) return false;
    const pb = ent.playback;
    pb.time += dt * pb.speed;
    const sampleTime = (entry, t, loop) => {
      if (loop || entry.duration <= 0) return t;
      return Math.max(0, Math.min(entry.duration, t));
    };
    if (pb.blend) {
      pb.blend.elapsed += Math.abs(dt);
      pb.blend.fromTime += dt * pb.speed;
      const w = Math.min(1, pb.blend.elapsed / pb.blend.duration);
      const tFrom = sampleTime(pb.blend.fromEntry, pb.blend.fromTime, true);
      const tTo = sampleTime(pb.entry, pb.time, pb.loop);
      pb.blend.fromEntry.clip.crossfade(tFrom, pb.entry.clip, tTo, w, ent.pose);
      if (w >= 1) pb.blend = null;
    } else {
      const t = sampleTime(pb.entry, pb.time, pb.loop);
      pb.entry.clip.sample(t, ent.pose);
    }
    if (this._mode === 'world' && ent.actorId >= 0) {
      this.viewer.poseActor(ent.actorId, ent.pose);
    }
    return true;
  }

  _makeEntityHandle(ent) {
    return {
      get id() { return ent.id; },
      get kind() { return ent.kind; },
      move: patch => { this.move(ent.id, patch); return this; },
      material: patch => { this.material(ent.id, patch); return this; },
      parent: parentId => { this.parent(ent.id, parentId); return this; },
      unparent: () => { this.unparent(ent.id); return this; },
      setVisible: visible => { this.setVisible(ent.id, visible); return this; },
      setLod: levels => { this.setLod(ent.id, levels); return this; },
      focus: opts => { this.focus(ent.id, opts); return this; },
      remove: () => this.remove(ent.id),
    };
  }

  _makeActorHandle(ent) {
    const stage = this;
    return {
      get id() { return ent.id; },
      get kind() { return ent.kind; },
      get bones() { return ent.rig ? { ...ent.rig.humanoid } : {}; },
      get nodeNames() { return ent.rig ? [...ent.rig.names] : []; },
      get clips() { return ent.clips.map(c => ({ index: c.index, name: c.name, duration: c.duration })); },
      get warnings() { return [...ent.warnings]; },
      get morphTargetCount() { return ent.morphTargetCount || 0; },
      play(clipIndex = 0, opts = {}) { stage._playActor(ent, clipIndex, opts); return this; },
      crossfade(toClip, duration = 0.25, opts = {}) { stage._crossfadeActor(ent, toClip, duration, opts); return this; },
      stop() { ent.playback = null; return this; },
      setBone(boneName, angles = {}) { stage._setActorBone(ent, boneName, angles); return this; },
      resetPose() { stage._resetActorPose(ent); return this; },
      setMorphWeights(weights) {
        stage._assertAlive();
        const arr = weights instanceof Float32Array ? weights : Float32Array.from(weights || []);
        ent.morphWeights = new Float32Array(arr);
        if (stage._mode === 'world' && ent.actorId >= 0 && typeof stage.viewer?.setMorphWeights === 'function') {
          stage.viewer.setMorphWeights(ent.actorId, arr);
        }
        return this;
      },
      move(patch) { stage.move(ent.id, patch); return this; },
      material(patch) { stage.material(ent.id, patch); return this; },
      focus(opts) { stage.focus(ent.id, opts); return this; },
      remove() { stage.remove(ent.id); },
    };
  }

  actor(id) {
    const ent = this._byId.get(id);
    if (!ent) {
      fail('UNKNOWN_ENTITY', `Entity "${id}" not found.`, 'id',
        `Available ids: ${this._entities.map(e => e.id).join(', ') || '(none)'}.`);
    }
    return ent.kind === 'glb' ? this._makeActorHandle(ent) : this._makeEntityHandle(ent);
  }

  move(id, patch = {}) {
    this._assertAlive();
    const ent = this._byId.get(id);
    if (!ent) {
      fail('UNKNOWN_ENTITY', `Entity "${id}" not found.`, 'move.id',
        `Available ids: ${this._entities.map(e => e.id).join(', ') || '(none)'}.`);
    }
    const nextAt = patch.at !== undefined ? parseVec3(patch.at, ent.at, 'move.at') : ent.at;
    const nextRot = (patch.rotDeg ?? patch.rot_deg) !== undefined
      ? parseVec3(patch.rotDeg ?? patch.rot_deg, ent.rotDeg, 'move.rotDeg')
      : ent.rotDeg;
    const nextScale = patch.scale !== undefined ? parseScale(patch.scale, ent.scale, 'move.scale') : ent.scale;
    let nextLookAt = ent.lookAt;
    if (patch.lookAt !== undefined || patch.look_at !== undefined) {
      const raw = patch.lookAt !== undefined ? patch.lookAt : patch.look_at;
      nextLookAt = raw === null ? null : parseVec3(raw, [0, 0, 0], 'move.lookAt');
    } else if (patch.rotDeg !== undefined || patch.rot_deg !== undefined) {
      nextLookAt = null;
    }

    const nextLocal = composeTRS(nextAt, nextRot, nextScale, nextLookAt);
    ent.at = nextAt;
    ent.rotDeg = nextRot;
    ent.scale = nextScale;
    ent.lookAt = nextLookAt;
    ent.localMatrix = nextLocal;

    // Fast path: propagate hierarchy and update transforms on GPU without rebuilding buffers.
    this._syncTransformsToGpu();
    return this;
  }

  material(id, patch) {
    this._assertAlive();
    const ent = this._byId.get(id);
    if (!ent) {
      fail('UNKNOWN_ENTITY', `Entity "${id}" not found.`, 'material.id',
        `Available ids: ${this._entities.map(e => e.id).join(', ') || '(none)'}.`);
    }
    const prevMat = ent.material;
    const nextMat = normalizeMaterial(patch, ent.material, 'material');
    ent.material = nextMat;
    const texChanged = (prevMat?.texture || null) !== (nextMat.texture || null) ||
      (nextMat.texture && (
        prevMat?.texture_scale !== nextMat.texture_scale ||
        prevMat?.texture_size !== nextMat.texture_size ||
        prevMat?.texture_seed !== nextMat.texture_seed
      ));
    if (texChanged && this._hasContent) {
      this._rebuildGpu();
    } else if (ent.materialIndex >= 0 && this._hasContent) {
      const supportsPhysical = typeof this.viewer?.setMaterialPhysical === 'function';
      this.viewer.setMaterial(ent.materialIndex, JSON.stringify(serializeMaterialForWasm(nextMat, supportsPhysical, ent._procTexRefs || null)));
    }
    return this;
  }

  setMaterial(id, patch) {
    return this.material(id, patch);
  }

  remove(id) {
    this._assertAlive();
    const ent = this._byId.get(id);
    if (!ent) {
      fail('UNKNOWN_ENTITY', `Entity "${id}" not found.`, 'remove.id',
        `Available ids: ${this._entities.map(e => e.id).join(', ') || '(none)'}.`);
    }
    this._freeEntityClips(ent);
    this._byId.delete(id);
    this._entities = this._entities.filter(e => e.id !== id);
    for (const other of this._entities) {
      if (other.parent === id) other.parent = null;
    }
    if (this._gizmo && this._gizmo.entityId === id) this._gizmo.detach();
    this._rebuildGpu();
    return this;
  }

  camera(spec = {}) {
    this._assertAlive();
    if (typeof spec === 'string') {
      this._applyCameraPreset(spec);
      return this;
    }
    if (!spec || typeof spec !== 'object') {
      fail('INVALID_CAMERA', 'Camera spec must be a preset name or object.', 'camera',
        'Pass { preset: "auto" } or { eye: [x,y,z], target: [x,y,z], fovDeg: 40 }.');
    }
    if (spec.fovDeg !== undefined || spec.fov_deg !== undefined) {
      const f = spec.fovDeg ?? spec.fov_deg;
      if (!isFiniteNum(f) || f < 1 || f > 175) {
        fail('INVALID_CAMERA', 'fovDeg must be in [1, 175].', 'camera.fovDeg', 'Use e.g. 38 or 45.');
      }
      this._camera.fovDeg = f;
    }
    if (spec.preset !== undefined) {
      this._applyCameraPreset(spec.preset, {
        yawDeg: spec.yawDeg ?? spec.yaw_deg,
        pitchDeg: spec.pitchDeg ?? spec.pitch_deg,
        fill: spec.fill,
        fovDeg: spec.fovDeg ?? spec.fov_deg,
      });
      return this;
    }
    if (spec.mode !== undefined) {
      const mode = String(spec.mode).toLowerCase();
      if (mode === 'auto_frame') {
        this._frameBounds(this._sceneWorldBounds(), {
          yawDeg: spec.yawDeg ?? spec.yaw_deg ?? 22,
          pitchDeg: spec.pitchDeg ?? spec.pitch_deg ?? 14,
          fill: spec.fill ?? 0.72,
          fovDeg: spec.fovDeg ?? spec.fov_deg,
        });
        this._camera.auto = true;
        this._camera.preset = 'auto';
        return this;
      }
      if (mode === 'orbit') {
        const distScale = spec.distance ?? 1;
        if (!isFiniteNum(distScale) || distScale <= 0) {
          fail('INVALID_CAMERA', 'orbit distance must be > 0.', 'camera.distance', 'Use e.g. 1.0.');
        }
        this._frameBounds(this._sceneWorldBounds(), {
          yawDeg: spec.yawDeg ?? spec.yaw_deg ?? 18,
          pitchDeg: spec.pitchDeg ?? spec.pitch_deg ?? 11,
          fill: Math.max(0.1, Math.min(0.95, 0.72 / distScale)),
          fovDeg: spec.fovDeg ?? spec.fov_deg,
        });
        this._camera.auto = false;
        this._camera.preset = null;
        return this;
      }
      if (mode === 'look_at') {
        return this.camera({ eye: spec.eye, target: spec.target, fovDeg: spec.fovDeg ?? spec.fov_deg });
      }
      fail('INVALID_CAMERA', `Unknown camera mode "${spec.mode}".`, 'camera.mode',
        'Use "auto_frame", "orbit", or "look_at".');
    }
    if (spec.eye !== undefined || spec.target !== undefined) {
      const eye = spec.eye !== undefined ? parseVec3(spec.eye, this._camera.eye, 'camera.eye') : [...this._camera.eye];
      const target = spec.target !== undefined ? parseVec3(spec.target, this._camera.target, 'camera.target') : [...this._camera.target];
      if (v3Len(v3Sub(target, eye)) < EPS) {
        fail('CAMERA_DEGENERATE', 'Camera eye and target cannot be identical.', 'camera',
          'Set eye and target to distinct coordinates.');
      }
      this._camera.eye = eye;
      this._camera.target = target;
      this._camera.auto = false;
      this._camera.preset = null;
      this._updateNearFar();
      return this;
    }
    if (spec.yawDeg !== undefined || spec.pitchDeg !== undefined || spec.fill !== undefined) {
      this._frameBounds(this._sceneWorldBounds(), {
        yawDeg: spec.yawDeg ?? spec.yaw_deg ?? 25,
        pitchDeg: spec.pitchDeg ?? spec.pitch_deg ?? 18,
        fill: spec.fill ?? 0.72,
      });
      this._camera.auto = false;
      return this;
    }
    return this;
  }

  focus(id, { fill = 0.72, yawDeg = 25, pitchDeg = 18, fovDeg } = {}) {
    this._assertAlive();
    if (!isFiniteNum(fill) || fill <= 0 || fill >= 1) {
      fail('INVALID_CAMERA', 'focus fill must be in (0, 1).', 'focus.fill', 'Use e.g. 0.72.');
    }
    if (!isFiniteNum(yawDeg) || !isFiniteNum(pitchDeg)) {
      fail('INVALID_CAMERA', 'focus yawDeg and pitchDeg must be finite numbers.', 'focus', 'Pass numeric angles in degrees.');
    }
    let bounds;
    if (id === undefined || id === null || id === '*') {
      bounds = this._sceneWorldBounds();
    } else {
      const ent = this._byId.get(id);
      if (!ent) {
        fail('UNKNOWN_ENTITY', `Cannot focus unknown entity "${id}".`, 'focus.id',
          `Available ids: ${this._entities.map(e => e.id).join(', ') || '(none)'}.`);
      }
      bounds = this._entityWorldBounds(ent);
    }
    this._frameBounds(bounds, { fill, yawDeg, pitchDeg, fovDeg });
    this._camera.auto = false;
    this._camera.preset = null;
    return this;
  }

  light(preset) {
    this._assertAlive();
    this._light = resolveLight(preset, 'light');
    return this;
  }

  wireframe(enabled) {
    this._assertAlive();
    this._wireframe = Boolean(enabled);
    return this;
  }

  // -------------------------------------------------------------------------
  // Environment, Multi-Light, Sky, Fog, Bloom, Tonemap, IBL, Picking & Particles
  // -------------------------------------------------------------------------

  setEnvironment(cfg) {
    this._assertAlive();
    this._environment = normalizeEnvironment(cfg, cfg === null ? null : this._environment, 'setEnvironment');
    this._envDirty = true;
    this._syncEnvironment();
    return this;
  }

  getEnvironment() {
    this._assertAlive();
    return cloneEnvironment(this._environment);
  }

  addLight(light) {
    this._assertAlive();
    if (this._environment.lights.length >= 128) {
      fail('INVALID_ENVIRONMENT', 'Cannot add more than 128 dynamic lights.', 'addLight',
        'Call stage.clearLights() or replace lights via stage.setEnvironment({ lights: [...] }).');
    }
    const norm = normalizeLight(light, 'addLight');
    this._environment.lights.push(norm);
    this._envDirty = true;
    this._syncEnvironment();
    return this;
  }

  addAreaLight(opts = {}) {
    this._assertAlive();
    if (!opts || typeof opts !== 'object') {
      fail('INVALID_LIGHT', 'addAreaLight expects { at, dir, right?, up?, width, height, color?, intensity? }.', 'addAreaLight');
    }
    return this.addLight({
      kind: 'area',
      position: opts.at ?? opts.position ?? opts.pos ?? [0, 3, 0],
      direction: opts.dir ?? opts.direction ?? [0, -1, 0],
      area_right: opts.right ?? opts.area_right ?? opts.areaRight,
      area_up: opts.up ?? opts.area_up ?? opts.areaUp,
      area_width: opts.width ?? opts.area_width ?? opts.areaWidth ?? 2.0,
      area_height: opts.height ?? opts.area_height ?? opts.areaHeight ?? 1.0,
      color: opts.color ?? '#ffffff',
      intensity: opts.intensity ?? 5.0,
      range: opts.range ?? 25.0,
    });
  }

  clearLights() {
    this._assertAlive();
    this._environment.lights = [];
    this._envDirty = true;
    this._syncEnvironment();
    return this;
  }

  setSky(modeOrCfg, opts = {}) {
    this._assertAlive();
    const patch = {};
    if (typeof modeOrCfg === 'string') {
      patch.sky_mode = modeOrCfg;
      if (opts && typeof opts === 'object') {
        if (opts.color !== undefined || opts.skyColor !== undefined || opts.sky_color !== undefined) {
          patch.sky_color = opts.color ?? opts.skyColor ?? opts.sky_color;
        }
        if (opts.sunDirection !== undefined || opts.sun_direction !== undefined || opts.sun !== undefined) {
          patch.sun_direction = opts.sunDirection ?? opts.sun_direction ?? opts.sun;
        }
      }
    } else if (modeOrCfg && typeof modeOrCfg === 'object') {
      if (modeOrCfg.mode !== undefined || modeOrCfg.sky_mode !== undefined || modeOrCfg.skyMode !== undefined) {
        patch.sky_mode = modeOrCfg.mode ?? modeOrCfg.sky_mode ?? modeOrCfg.skyMode;
      }
      if (modeOrCfg.color !== undefined || modeOrCfg.skyColor !== undefined || modeOrCfg.sky_color !== undefined) {
        patch.sky_color = modeOrCfg.color ?? modeOrCfg.skyColor ?? modeOrCfg.sky_color;
      }
      if (modeOrCfg.sunDirection !== undefined || modeOrCfg.sun_direction !== undefined || modeOrCfg.sun !== undefined) {
        patch.sun_direction = modeOrCfg.sunDirection ?? modeOrCfg.sun_direction ?? modeOrCfg.sun;
      }
    } else {
      fail('INVALID_ENVIRONMENT', 'setSky expects a mode string or config object.', 'setSky',
        'Use e.g. stage.setSky("atmospheric") or stage.setSky("solid", { color: "#112233" }).');
    }
    this._environment = normalizeEnvironment(patch, this._environment, 'setSky');
    this._envDirty = true;
    this._syncEnvironment();
    return this;
  }

  setFog(modeOrCfg, opts = {}) {
    this._assertAlive();
    const patch = {};
    if (typeof modeOrCfg === 'string') {
      patch.fog_mode = modeOrCfg;
      Object.assign(patch, opts && typeof opts === 'object' ? {
        fog_color: opts.color ?? opts.fogColor ?? opts.fog_color,
        fog_near: opts.near ?? opts.fogNear ?? opts.fog_near,
        fog_far: opts.far ?? opts.fogFar ?? opts.fog_far,
        fog_density: opts.density ?? opts.fogDensity ?? opts.fog_density,
        fog_height_falloff: opts.heightFalloff ?? opts.height_falloff ?? opts.fogHeightFalloff ?? opts.fog_height_falloff,
      } : {});
    } else if (modeOrCfg && typeof modeOrCfg === 'object') {
      if (modeOrCfg.mode !== undefined || modeOrCfg.fog_mode !== undefined || modeOrCfg.fogMode !== undefined) {
        patch.fog_mode = modeOrCfg.mode ?? modeOrCfg.fog_mode ?? modeOrCfg.fogMode;
      }
      if (modeOrCfg.color !== undefined || modeOrCfg.fogColor !== undefined || modeOrCfg.fog_color !== undefined) {
        patch.fog_color = modeOrCfg.color ?? modeOrCfg.fogColor ?? modeOrCfg.fog_color;
      }
      if (modeOrCfg.near !== undefined || modeOrCfg.fogNear !== undefined || modeOrCfg.fog_near !== undefined) {
        patch.fog_near = modeOrCfg.near ?? modeOrCfg.fogNear ?? modeOrCfg.fog_near;
      }
      if (modeOrCfg.far !== undefined || modeOrCfg.fogFar !== undefined || modeOrCfg.fog_far !== undefined) {
        patch.fog_far = modeOrCfg.far ?? modeOrCfg.fogFar ?? modeOrCfg.fog_far;
      }
      if (modeOrCfg.density !== undefined || modeOrCfg.fogDensity !== undefined || modeOrCfg.fog_density !== undefined) {
        patch.fog_density = modeOrCfg.density ?? modeOrCfg.fogDensity ?? modeOrCfg.fog_density;
      }
      const hf = modeOrCfg.heightFalloff ?? modeOrCfg.height_falloff ?? modeOrCfg.fogHeightFalloff ?? modeOrCfg.fog_height_falloff;
      if (hf !== undefined) patch.fog_height_falloff = hf;
    } else {
      fail('INVALID_ENVIRONMENT', 'setFog expects a mode string or config object.', 'setFog',
        'Use e.g. stage.setFog({ mode: "exp2", color: "#aac0dd", density: 0.04 }).');
    }
    this._environment = normalizeEnvironment(patch, this._environment, 'setFog');
    this._envDirty = true;
    this._syncEnvironment();
    return this;
  }

  setBloom(cfg = {}) {
    this._assertAlive();
    const patch = {};
    if (typeof cfg === 'boolean') {
      patch.bloom_intensity = cfg ? 0.6 : 0;
    } else if (typeof cfg === 'number') {
      patch.bloom_intensity = cfg;
    } else if (cfg && typeof cfg === 'object') {
      if (cfg.intensity !== undefined || cfg.bloomIntensity !== undefined || cfg.bloom_intensity !== undefined) {
        patch.bloom_intensity = cfg.intensity ?? cfg.bloomIntensity ?? cfg.bloom_intensity;
      }
      if (cfg.threshold !== undefined || cfg.bloomThreshold !== undefined || cfg.bloom_threshold !== undefined) {
        patch.bloom_threshold = cfg.threshold ?? cfg.bloomThreshold ?? cfg.bloom_threshold;
      }
      if (cfg.radius !== undefined || cfg.bloomRadius !== undefined || cfg.bloom_radius !== undefined) {
        patch.bloom_radius = cfg.radius ?? cfg.bloomRadius ?? cfg.bloom_radius;
      }
      if (cfg.mips !== undefined || cfg.mipLevels !== undefined || cfg.bloom_mip_levels !== undefined || cfg.bloomMipLevels !== undefined) {
        patch.bloom_mip_levels = cfg.mips ?? cfg.mipLevels ?? cfg.bloom_mip_levels ?? cfg.bloomMipLevels;
      }
    } else {
      fail('INVALID_ENVIRONMENT', 'setBloom expects a number, boolean, or { intensity, threshold, radius }.', 'setBloom');
    }
    this._environment = normalizeEnvironment(patch, this._environment, 'setBloom');
    this._envDirty = true;
    this._syncEnvironment();
    return this;
  }

  setTonemap(modeOrCfg, opts = {}) {
    this._assertAlive();
    const patch = {};
    if (typeof modeOrCfg === 'string') {
      patch.tonemap = modeOrCfg;
      if (opts && typeof opts === 'object') {
        if (opts.exposure !== undefined) patch.exposure = opts.exposure;
        if (opts.vignette !== undefined) patch.vignette = opts.vignette;
        const ch = opts.chromatic ?? opts.chromaticAberration ?? opts.chromatic_aberration;
        if (ch !== undefined) patch.chromatic_aberration = ch;
      }
    } else if (modeOrCfg && typeof modeOrCfg === 'object') {
      if (modeOrCfg.mode !== undefined || modeOrCfg.tonemap !== undefined) {
        patch.tonemap = modeOrCfg.mode ?? modeOrCfg.tonemap;
      }
      if (modeOrCfg.exposure !== undefined) patch.exposure = modeOrCfg.exposure;
      if (modeOrCfg.vignette !== undefined) patch.vignette = modeOrCfg.vignette;
      const ch = modeOrCfg.chromatic ?? modeOrCfg.chromaticAberration ?? modeOrCfg.chromatic_aberration;
      if (ch !== undefined) patch.chromatic_aberration = ch;
    } else {
      fail('INVALID_ENVIRONMENT', 'setTonemap expects a mode string or config object.', 'setTonemap',
        'Use e.g. stage.setTonemap("agx", { exposure: 1.1 }).');
    }
    this._environment = normalizeEnvironment(patch, this._environment, 'setTonemap');
    this._envDirty = true;
    this._syncEnvironment();
    return this;
  }

  setIbl(presetOrCfg, intensity = 1.0) {
    this._assertAlive();
    const patch = {};
    if (typeof presetOrCfg === 'string' || typeof presetOrCfg === 'number') {
      patch.ibl_preset = presetOrCfg;
      patch.ibl_intensity = intensity;
    } else if (presetOrCfg && typeof presetOrCfg === 'object') {
      if (presetOrCfg.preset !== undefined || presetOrCfg.ibl_preset !== undefined || presetOrCfg.iblPreset !== undefined) {
        patch.ibl_preset = presetOrCfg.preset ?? presetOrCfg.ibl_preset ?? presetOrCfg.iblPreset;
      }
      if (presetOrCfg.intensity !== undefined || presetOrCfg.ibl_intensity !== undefined || presetOrCfg.iblIntensity !== undefined) {
        patch.ibl_intensity = presetOrCfg.intensity ?? presetOrCfg.ibl_intensity ?? presetOrCfg.iblIntensity;
      }
    } else {
      fail('INVALID_ENVIRONMENT', 'setIbl expects a preset ("studio"|"sky"|"sunset"|"night") or config object.', 'setIbl');
    }
    this._environment = normalizeEnvironment(patch, this._environment, 'setIbl');
    this._envDirty = true;
    this._syncEnvironment();
    return this;
  }

  setSsao(intensityOrCfg, radius) {
    this._assertAlive();
    const patch = {};
    if (typeof intensityOrCfg === 'boolean') {
      patch.ssao_intensity = intensityOrCfg ? 0.7 : 0;
    } else if (typeof intensityOrCfg === 'number') {
      patch.ssao_intensity = intensityOrCfg;
      if (radius !== undefined) patch.ssao_radius = radius;
    } else if (intensityOrCfg && typeof intensityOrCfg === 'object') {
      const iVal = intensityOrCfg.intensity ?? intensityOrCfg.ssaoIntensity ?? intensityOrCfg.ssao_intensity;
      if (iVal !== undefined) patch.ssao_intensity = iVal;
      const rVal = intensityOrCfg.radius ?? intensityOrCfg.ssaoRadius ?? intensityOrCfg.ssao_radius;
      if (rVal !== undefined) patch.ssao_radius = rVal;
    } else {
      fail('INVALID_ENVIRONMENT', 'setSsao expects a number, boolean, or { intensity, radius }.', 'setSsao');
    }
    this._environment = normalizeEnvironment(patch, this._environment, 'setSsao');
    this._envDirty = true;
    this._syncEnvironment();
    return this;
  }

  setDof(focusOrCfg, aperture, maxBlur) {
    this._assertAlive();
    const patch = {};
    if (typeof focusOrCfg === 'boolean') {
      patch.dof_aperture = focusOrCfg ? 0.25 : 0;
    } else if (typeof focusOrCfg === 'number') {
      patch.dof_focus = focusOrCfg;
      if (aperture !== undefined) patch.dof_aperture = aperture;
      if (maxBlur !== undefined) patch.dof_max_blur = maxBlur;
    } else if (focusOrCfg && typeof focusOrCfg === 'object') {
      const fVal = focusOrCfg.focus ?? focusOrCfg.dofFocus ?? focusOrCfg.dof_focus;
      if (fVal !== undefined) patch.dof_focus = fVal;
      const aVal = focusOrCfg.aperture ?? focusOrCfg.dofAperture ?? focusOrCfg.dof_aperture;
      if (aVal !== undefined) patch.dof_aperture = aVal;
      const bVal = focusOrCfg.maxBlur ?? focusOrCfg.max_blur ?? focusOrCfg.dofMaxBlur ?? focusOrCfg.dof_max_blur;
      if (bVal !== undefined) patch.dof_max_blur = bVal;
    } else {
      fail('INVALID_ENVIRONMENT', 'setDof expects (focus, aperture?, maxBlur?) or { focus, aperture, maxBlur }.', 'setDof');
    }
    this._environment = normalizeEnvironment(patch, this._environment, 'setDof');
    this._envDirty = true;
    this._syncEnvironment();
    return this;
  }

  setColorGrade(satOrCfg, contrast, temperature) {
    this._assertAlive();
    const patch = {};
    if (typeof satOrCfg === 'number') {
      patch.saturation = satOrCfg;
      if (contrast !== undefined) patch.contrast = contrast;
      if (temperature !== undefined) patch.temperature = temperature;
    } else if (satOrCfg && typeof satOrCfg === 'object') {
      if (satOrCfg.saturation !== undefined) patch.saturation = satOrCfg.saturation;
      if (satOrCfg.contrast !== undefined) patch.contrast = satOrCfg.contrast;
      if (satOrCfg.temperature !== undefined) patch.temperature = satOrCfg.temperature;
    } else {
      fail('INVALID_ENVIRONMENT', 'setColorGrade expects (saturation, contrast?, temperature?) or { saturation, contrast, temperature }.', 'setColorGrade');
    }
    this._environment = normalizeEnvironment(patch, this._environment, 'setColorGrade');
    this._envDirty = true;
    this._syncEnvironment();
    return this;
  }

  setFxaa(enabled) {
    this._assertAlive();
    const val = (enabled && typeof enabled === 'object') ? Boolean(enabled.enabled ?? enabled.fxaa) : Boolean(enabled);
    this._environment = normalizeEnvironment({ fxaa: val }, this._environment, 'setFxaa');
    this._envDirty = true;
    this._syncEnvironment();
    return this;
  }

  setShadowSoftness(softness) {
    this._assertAlive();
    const val = (softness && typeof softness === 'object')
      ? (softness.softness ?? softness.shadowSoftness ?? softness.shadow_softness)
      : softness;
    this._environment = normalizeEnvironment({ shadow_softness: val }, this._environment, 'setShadowSoftness');
    this._envDirty = true;
    this._syncEnvironment();
    return this;
  }

  setShadowMapSize(size) {
    this._assertAlive();
    const val = (size && typeof size === 'object') ? (size.size ?? size.shadowMapSize ?? size.shadow_map_size) : size;
    this._environment = normalizeEnvironment({ shadow_map_size: val }, this._environment, 'setShadowMapSize');
    this._envDirty = true;
    this._syncEnvironment();
    return this;
  }

  setSpotShadow(index) {
    this._assertAlive();
    const val = (index === undefined || index === null) ? null : index;
    this._environment = normalizeEnvironment({ spot_shadow_index: val }, this._environment, 'setSpotShadow');
    this._envDirty = true;
    this._syncEnvironment();
    return this;
  }

  setShadowCascades(count) {
    this._assertAlive();
    const val = (count && typeof count === 'object') ? (count.cascades ?? count.count ?? count.shadow_cascades) : count;
    this._environment = normalizeEnvironment({ shadow_cascades: val }, this._environment, 'setShadowCascades');
    this._envDirty = true;
    this._syncEnvironment();
    return this;
  }

  setPointShadow(index) {
    this._assertAlive();
    const val = (index === undefined || index === null || index === 'none') ? null : index;
    this._environment = normalizeEnvironment({ point_shadow_index: val }, this._environment, 'setPointShadow');
    this._envDirty = true;
    this._syncEnvironment();
    return this;
  }

  setSsr(intensityOrCfg, maxSteps) {
    this._assertAlive();
    const patch = {};
    if (typeof intensityOrCfg === 'boolean') {
      patch.ssr_intensity = intensityOrCfg ? 0.65 : 0;
    } else if (typeof intensityOrCfg === 'number') {
      patch.ssr_intensity = intensityOrCfg;
      if (maxSteps !== undefined) patch.ssr_max_steps = Math.floor(maxSteps);
    } else if (intensityOrCfg && typeof intensityOrCfg === 'object') {
      const iv = intensityOrCfg.intensity ?? intensityOrCfg.ssr_intensity ?? intensityOrCfg.ssrIntensity;
      if (iv !== undefined) patch.ssr_intensity = iv;
      const ms = intensityOrCfg.maxSteps ?? intensityOrCfg.max_steps ?? intensityOrCfg.ssr_max_steps ?? intensityOrCfg.ssrMaxSteps;
      if (ms !== undefined) patch.ssr_max_steps = Math.floor(ms);
    } else {
      fail('INVALID_ENVIRONMENT', 'setSsr expects a number, boolean, or { intensity, maxSteps }.', 'setSsr');
    }
    this._environment = normalizeEnvironment(patch, this._environment, 'setSsr');
    this._envDirty = true;
    this._syncEnvironment();
    return this;
  }

  setOit(enabled) {
    this._assertAlive();
    const val = (enabled && typeof enabled === 'object') ? Boolean(enabled.enabled ?? enabled.oit_enabled ?? enabled.oit) : Boolean(enabled);
    this._environment = normalizeEnvironment({ oit_enabled: val }, this._environment, 'setOit');
    this._envDirty = true;
    this._syncEnvironment();
    return this;
  }

  setBloomMips(levels) {
    this._assertAlive();
    const val = Math.floor((levels && typeof levels === 'object') ? (levels.levels ?? levels.mips ?? levels.bloom_mip_levels) : levels);
    this._environment = normalizeEnvironment({ bloom_mip_levels: val }, this._environment, 'setBloomMips');
    this._envDirty = true;
    this._syncEnvironment();
    return this;
  }

  setCustomShader(slot, graphOrJson) {
    this._assertAlive();
    if (typeof this.viewer?.setCustomShader !== 'function') {
      fail('UNSUPPORTED', 'Current WASM build does not expose viewer.setCustomShader.', 'setCustomShader');
    }
    const idx = Math.floor(slot);
    if (!Number.isInteger(idx) || idx < 0 || idx >= 16) {
      fail('INVALID_ARGUMENT', 'Custom shader slot must be an integer in 0..15.', 'setCustomShader.slot');
    }
    const payload = typeof graphOrJson === 'string' ? graphOrJson : JSON.stringify(graphOrJson);
    this.viewer.setCustomShader(idx, payload);
    this._customShaders.set(idx, payload);
    return this;
  }

  clearCustomShader(slot) {
    this._assertAlive();
    const idx = Math.floor(slot);
    if (!Number.isInteger(idx) || idx < 0 || idx >= 16) {
      fail('INVALID_ARGUMENT', 'Custom shader slot must be an integer in 0..15.', 'clearCustomShader.slot');
    }
    this._customShaders.delete(idx);
    if (typeof this.viewer?.clearCustomShader === 'function') {
      this.viewer.clearCustomShader(idx);
    }
    return this;
  }

  setPostShader(graphOrJson) {
    this._assertAlive();
    if (typeof this.viewer?.setPostShader !== 'function') {
      fail('UNSUPPORTED', 'Current WASM build does not expose viewer.setPostShader.', 'setPostShader');
    }
    if (graphOrJson === null || graphOrJson === undefined || graphOrJson === '' || graphOrJson === 'none') {
      this._postShader = null;
      this.viewer.setPostShader(null);
      return this;
    }
    const payload = typeof graphOrJson === 'string' ? graphOrJson : JSON.stringify(graphOrJson);
    this.viewer.setPostShader(payload);
    this._postShader = payload;
    return this;
  }

  loadSplats(bytes, format = 'auto') {
    this._assertAlive();
    if (typeof this.viewer?.loadSplats !== 'function') {
      fail('UNSUPPORTED', 'Current WASM build does not expose viewer.loadSplats.', 'loadSplats');
    }
    const raw = toUint8Bytes(bytes, 'loadSplats.bytes');
    const info = JSON.parse(this.viewer.loadSplats(raw, String(format || 'auto')));
    this._hasContent = true;
    this._hasSplats = true;
    return info;
  }

  generateSplats(count = 5000, seed = 42) {
    this._assertAlive();
    if (typeof this.viewer?.generateSplats !== 'function') {
      fail('UNSUPPORTED', 'Current WASM build does not expose viewer.generateSplats.', 'generateSplats');
    }
    const n = Math.max(0, Math.floor(count));
    const s = (seed >>> 0);
    const info = JSON.parse(this.viewer.generateSplats(n, s));
    this._hasContent = true;
    this._hasSplats = n > 0;
    return info;
  }

  setRawSplats(positions, scales, rotations, colors, opacities) {
    this._assertAlive();
    if (typeof this.viewer?.setRawSplats !== 'function') {
      fail('UNSUPPORTED', 'Current WASM build does not expose viewer.setRawSplats.', 'setRawSplats');
    }
    const toF32 = v => (v instanceof Float32Array ? v : Float32Array.from(Array.isArray(v) ? v.flat() : v));
    const info = JSON.parse(this.viewer.setRawSplats(
      toF32(positions),
      toF32(scales),
      toF32(rotations),
      toF32(colors),
      toF32(opacities),
    ));
    this._hasContent = true;
    this._hasSplats = info.count > 0;
    return info;
  }

  clearSplats() {
    this._assertAlive();
    this._hasSplats = false;
    if (typeof this.viewer?.clearSplats === 'function') {
      this.viewer.clearSplats();
    }
    return this;
  }

  renderToTexture(texId, cameraSpec, width = 256, height = 256) {
    this._assertAlive();
    if (typeof this.viewer?.renderToTexture !== 'function') {
      fail('UNSUPPORTED', 'Current WASM build does not expose viewer.renderToTexture.', 'renderToTexture');
    }
    const w = Math.max(1, Math.min(4096, Math.floor(width)));
    const h = Math.max(1, Math.min(4096, Math.floor(height)));
    const resolvedTexId = this._dynamicTextureAliases.get(texId) ?? texId;
    let view19;
    if (cameraSpec instanceof Float32Array && cameraSpec.length === 19) {
      view19 = cameraSpec;
    } else if (cameraSpec?.view19 instanceof Float32Array && cameraSpec.view19.length === 19) {
      view19 = cameraSpec.view19;
    } else {
      const cfg = (cameraSpec && typeof cameraSpec === 'object') ? cameraSpec : {};
      const eye = parseVec3(cfg.eye, this._camera.eye, 'renderToTexture.camera.eye');
      const target = parseVec3(cfg.target, this._camera.target, 'renderToTexture.camera.target');
      const fovDeg = cfg.fovDeg ?? cfg.fov_deg ?? this._camera.fovDeg;
      const near = cfg.near ?? this._camera.near;
      const far = cfg.far ?? this._camera.far;
      const aspect = cfg.aspect ?? (w / Math.max(1, h));
      view19 = buildCameraMatrices(eye, target, fovDeg, aspect, near, far).view19;
    }
    this.viewer.renderToTexture(resolvedTexId, view19, w, h);
    return this;
  }

  captureReflectionProbe(at, resolution = 64) {
    this._assertAlive();
    if (typeof this.viewer?.captureReflectionProbe !== 'function') {
      fail('UNSUPPORTED', 'Current WASM build does not expose viewer.captureReflectionProbe.', 'captureReflectionProbe');
    }
    const p = parseVec3(at, [0, 0, 0], 'captureReflectionProbe.at');
    const res = Math.max(32, Math.min(128, Math.floor(resolution || 64)));
    const texId = this.viewer.captureReflectionProbe(p[0], p[1], p[2], res);
    this._environment.hdr_env_texture = texId;
    this._envDirty = true;
    return texId;
  }

  setMorphTargets(entityId, targetCount, posDeltas, normalDeltas = null) {
    this._assertAlive();
    if (typeof this.viewer?.setMorphTargets !== 'function') {
      fail('UNSUPPORTED', 'Current WASM build does not expose viewer.setMorphTargets.', 'setMorphTargets');
    }
    const tc = Math.floor(targetCount);
    const posF32 = posDeltas instanceof Float32Array ? posDeltas : Float32Array.from(Array.isArray(posDeltas) ? posDeltas.flat() : posDeltas);
    const normF32 = (normalDeltas && normalDeltas.length)
      ? (normalDeltas instanceof Float32Array ? normalDeltas : Float32Array.from(Array.isArray(normalDeltas) ? normalDeltas.flat() : normalDeltas))
      : new Float32Array(0);
    if (typeof entityId === 'number') {
      this.viewer.setMorphTargets(Math.floor(entityId), tc, posF32, normF32);
      return this;
    }
    const ent = this._byId.get(entityId);
    if (!ent) {
      fail('UNKNOWN_ENTITY', `Cannot attach morph targets to unknown entity "${entityId}".`, 'setMorphTargets.entityId');
    }
    if (ent.mesh && this._entities.some(other => other !== ent && other.mesh?.key === ent.mesh.key)) {
      ent.mesh = { ...ent.mesh, key: `${ent.mesh.key}|morph:${ent.id}:${this._meshOpSeq++}` };
      this._rebuildGpu();
    }
    ent._gpuMorph = { targetCount: tc, posDeltas: posF32, normalDeltas: normF32, weights: new Float32Array(tc) };
    if (ent.geometryIndex < 0 && this._hasContent) this._rebuildGpu();
    if (ent.geometryIndex >= 0) {
      this.viewer.setMorphTargets(ent.geometryIndex, tc, posF32, normF32);
    }
    return this;
  }

  setMorphWeights(entityId, weights) {
    this._assertAlive();
    if (typeof this.viewer?.setMorphWeights !== 'function') {
      fail('UNSUPPORTED', 'Current WASM build does not expose viewer.setMorphWeights.', 'setMorphWeights');
    }
    const wF32 = weights instanceof Float32Array ? weights : Float32Array.from(weights);
    if (typeof entityId === 'number') {
      this.viewer.setMorphWeights(Math.floor(entityId), wF32);
      return this;
    }
    const ent = this._byId.get(entityId);
    if (!ent) {
      fail('UNKNOWN_ENTITY', `Cannot set morph weights on unknown entity "${entityId}".`, 'setMorphWeights.entityId');
    }
    if (ent._gpuMorph && ent.geometryIndex >= 0) {
      ent._gpuMorph.weights = new Float32Array(wF32);
      this.viewer.setMorphWeights(ent.geometryIndex, wF32);
    } else if (ent.actorId >= 0) {
      ent.morphWeights = new Float32Array(wF32);
      this.viewer.setMorphWeights(ent.actorId, wF32);
    } else {
      fail('INVALID_MORPH', `Entity "${entityId}" has no GPU morph targets or glTF morph actor.`, 'setMorphWeights.entityId');
    }
    return this;
  }

  loadAsset(bytes, format = 'auto', opts = {}) {
    this._assertAlive();
    if (typeof this.viewer?.loadAsset !== 'function') {
      fail('UNSUPPORTED', 'Current WASM build does not expose viewer.loadAsset.', 'loadAsset');
    }
    const raw = typeof bytes === 'string' ? new TextEncoder().encode(bytes) : toUint8Bytes(bytes, 'loadAsset.bytes');
    const fmt = String(format || 'auto').trim().replace(/^\./, '').toLowerCase();
    const isHdrLike = fmt === 'exr' || fmt === 'hdr' || fmt === 'rgbe' ||
      ((fmt === 'auto' || fmt === '') && raw.length >= 4 && raw[0] === 0x76 && raw[1] === 0x2f && raw[2] === 0x31 && raw[3] === 0x01);
    if (isHdrLike) {
      this._ensureContentForOverlay();
      const info = JSON.parse(this.viewer.loadAsset(raw, fmt));
      const intensity = opts?.intensity ?? 1.0;
      const rotation = opts?.rotation ?? opts?.rot ?? 0.0;
      this._hdrState = { kind: info.kind === 'exr' ? 'exr' : 'bytes', bytes: new Uint8Array(raw), intensity, rotation };
      this._environment.hdr_env_texture = info.texture_id;
      this._environment.hdr_env_intensity = intensity;
      this._environment.hdr_env_rotation = rotation;
      this._envDirty = true;
      if (opts?.intensity !== undefined || opts?.rotation !== undefined || opts?.rot !== undefined) {
        this._syncEnvironment();
      }
      return info;
    }
    let mtlBytes;
    if (opts?.mtl !== undefined && opts.mtl !== null) {
      mtlBytes = typeof opts.mtl === 'string' ? new TextEncoder().encode(opts.mtl) : toUint8Bytes(opts.mtl, 'loadAsset.mtl');
    }
    const info = JSON.parse(this.viewer.loadAsset(raw, fmt, mtlBytes));
    this._hasContent = true;
    this._reattachHdr();
    if (this._envDirty) this._syncEnvironment();
    if (opts?.autoFrame !== false && this._camera.auto && Array.isArray(info.bounds_min) && Array.isArray(info.bounds_max)) {
      const bMin = info.bounds_min, bMax = info.bounds_max;
      const center = [(bMin[0] + bMax[0]) * 0.5, (bMin[1] + bMax[1]) * 0.5, (bMin[2] + bMax[2]) * 0.5];
      const half = [Math.max((bMax[0] - bMin[0]) * 0.5, 0.01), Math.max((bMax[1] - bMin[1]) * 0.5, 0.01), Math.max((bMax[2] - bMin[2]) * 0.5, 0.01)];
      this._frameBounds({ min: bMin, max: bMax, center, half, radius: Math.max(v3Len(half), 0.1) });
    }
    return info;
  }

  projectDecal(id, targetId, opts = {}) {
    this._assertAlive();
    const decalId = String(id || '').trim();
    if (!decalId) fail('INVALID_ID', 'projectDecal requires a non-empty id.', 'projectDecal.id');
    const { ent: targetEnt, mesh: targetMesh } = this._getEntityEditableMesh(targetId, 'projectDecal.targetId');
    this._recomputeHierarchy();
    const worldTarget = transformMeshByMatrix(targetMesh, targetEnt.matrix, 'decTgt');
    const center = parseVec3(opts.at ?? opts.center ?? opts.pos, [0, 0, 0], 'projectDecal.at');
    const normal = parseVec3(opts.normal, [0, 0, 1], 'projectDecal.normal');
    const up = parseVec3(opts.up, [0, 1, 0], 'projectDecal.up');
    const rawSize = opts.size ?? [1, 1, 0.5];
    const size = typeof rawSize === 'number' ? [rawSize, rawSize, rawSize] : parseVec3(rawSize, [1, 1, 0.5], 'projectDecal.size');
    const offset = isFiniteNum(opts.offset) ? opts.offset : 0.004;
    const decalMesh = this._runMeshOp(
      { op: 'decal', center, normal, up, size, offset },
      worldTarget,
      null,
      `decal:${decalId}`,
    );
    const matSpec = opts.material !== undefined ? opts.material : { color: '#ff3355', doubleSided: true };
    const material = normalizeMaterial(matSpec, null, 'projectDecal.material');
    if (this._byId.has(decalId)) {
      const old = this._byId.get(decalId);
      this._byId.delete(decalId);
      this._entities = this._entities.filter(e => e !== old);
    }
    const ent = {
      id: decalId,
      kind: 'primitive',
      shape: { type: 'decal', target: targetId },
      mesh: decalMesh,
      localMin: [...decalMesh.localMin],
      localMax: [...decalMesh.localMax],
      triangles: decalMesh.triangles,
      at: [0, 0, 0],
      rotDeg: [0, 0, 0],
      scale: [1, 1, 1],
      lookAt: null,
      parent: opts.parent ?? null,
      visible: opts.visible !== false,
      _effectiveVisible: opts.visible !== false,
      localMatrix: mat4Identity(),
      matrix: mat4Identity(),
      material,
      geometryIndex: -1,
      materialIndex: -1,
      instanceIndex: -1,
      actorId: -1,
    };
    this._entities.push(ent);
    this._byId.set(decalId, ent);
    if (opts.syncGpu !== false) {
      this._rebuildGpu();
      if (this._camera.auto) this._applyCameraPreset(this._camera.preset || 'auto');
    } else {
      this._recomputeHierarchy();
    }
    return this._makeEntityHandle(ent);
  }

  spawnText3d(id, text, opts = {}) {
    this._assertAlive();
    const textId = String(id || '').trim();
    if (!textId) fail('INVALID_ID', 'spawnText3d requires a non-empty id.', 'spawnText3d.id');
    if (typeof this._pkg?.meshOp !== 'function') {
      fail('UNSUPPORTED', 'Current WASM build does not expose meshOp for text3d.', 'spawnText3d');
    }
    const height = isFiniteNum(opts.height) && opts.height > 0 ? opts.height : 1.0;
    const depth = isFiniteNum(opts.depth) && opts.depth > 0 ? opts.depth : 0.2;
    const bevel = isFiniteNum(opts.bevel) && opts.bevel >= 0 ? opts.bevel : 0.02;
    const out = this._pkg.meshOp(
      JSON.stringify({ op: 'text3d', text: String(text ?? ''), height, depth, bevel }),
      EMPTY_F32,
      EMPTY_U32,
      EMPTY_F32,
      EMPTY_U32,
    );
    const vertices = out[0];
    const indices = out[1];
    const { localMin, localMax } = computeVertexBounds(vertices);
    const mesh = {
      key: `text3d:${text}:${height}:${depth}:${bevel}:${this._meshOpSeq++}`,
      vertices,
      indices,
      localMin,
      localMax,
      triangles: indices.length / 3,
    };
    const at = parseVec3(opts.at, [0, 0, 0], 'spawnText3d.at');
    const rotDeg = parseVec3(opts.rotDeg ?? opts.rot_deg, [0, 0, 0], 'spawnText3d.rotDeg');
    const scale = parseScale(opts.scale, [1, 1, 1], 'spawnText3d.scale');
    const lookAt = opts.lookAt !== undefined && opts.lookAt !== null ? parseVec3(opts.lookAt, [0, 0, 0], 'spawnText3d.lookAt') : null;
    const localMatrix = composeTRS(at, rotDeg, scale, lookAt);
    const material = normalizeMaterial(opts.material, null, 'spawnText3d.material');
    if (this._byId.has(textId)) {
      const old = this._byId.get(textId);
      this._byId.delete(textId);
      this._entities = this._entities.filter(e => e !== old);
    }
    const ent = {
      id: textId,
      kind: 'primitive',
      shape: { type: 'text3d', text: String(text ?? ''), height, depth, bevel },
      mesh,
      localMin: [...localMin],
      localMax: [...localMax],
      triangles: mesh.triangles,
      at,
      rotDeg,
      scale,
      lookAt,
      parent: opts.parent ?? null,
      visible: opts.visible !== false,
      _effectiveVisible: opts.visible !== false,
      localMatrix,
      matrix: new Float32Array(localMatrix),
      material,
      geometryIndex: -1,
      materialIndex: -1,
      instanceIndex: -1,
      actorId: -1,
    };
    this._entities.push(ent);
    this._byId.set(textId, ent);
    if (opts.syncGpu !== false) {
      this._rebuildGpu();
      if (this._camera.auto) this._applyCameraPreset(this._camera.preset || 'auto');
    } else {
      this._recomputeHierarchy();
    }
    return this._makeEntityHandle(ent);
  }

  get portals() {
    return this._portals;
  }

  addPortal(id, config) {
    this._assertAlive();
    return this._portals.addPortal(id, config);
  }

  removePortal(id) {
    this._assertAlive();
    return this._portals.removePortal(id);
  }

  updatePortals(cameraOverride = null) {
    this._assertAlive();
    return this._portals.update(this, cameraOverride);
  }

  get states() {
    return this._stateMachine;
  }

  defineState(entityId, stateName, spec = {}) {
    this._assertAlive();
    this._stateMachine.defineState(entityId, stateName, spec);
    return this;
  }

  transitionTo(entityId, stateName, options = {}) {
    this._assertAlive();
    return this._stateMachine.transitionTo(entityId, stateName, { ...options, stage: this });
  }

  when(entityId, eventName, handlerOrTransition) {
    this._assertAlive();
    return this._stateMachine.when(entityId, eventName, handlerOrTransition, this);
  }

  stepTransitions(dt) {
    this._assertAlive();
    return this._stateMachine.step(dt, this);
  }

  physicsSnapshot() {
    this._assertAlive();
    if (typeof this.viewer?.physicsSnapshot !== 'function') {
      fail('UNSUPPORTED', 'Current WASM build does not expose viewer.physicsSnapshot.', 'physicsSnapshot');
    }
    return this.viewer.physicsSnapshot();
  }

  physicsRestore(bytes) {
    this._assertAlive();
    if (typeof this.viewer?.physicsRestore !== 'function') {
      fail('UNSUPPORTED', 'Current WASM build does not expose viewer.physicsRestore.', 'physicsRestore');
    }
    this.viewer.physicsRestore(toUint8Bytes(bytes, 'physicsRestore.bytes'));
    if (this._physicsBinding?.syncEntities && typeof this.viewer.physicsPoses === 'function') {
      const poses = this.viewer.physicsPoses();
      const bound = this._physicsBinding.boundEntities;
      const n = Math.min(bound.length, Math.floor(poses.length / 7));
      for (let i = 0; i < n; i++) {
        const rec = bound[i];
        if (!rec) continue;
        const off = i * 7;
        const pos = [poses[off], poses[off + 1], poses[off + 2]];
        const quat = [poses[off + 3], poses[off + 4], poses[off + 5], poses[off + 6]];
        rec.ent.at = [
          rec.initAt[0] + (pos[0] - rec.initCenter[0]),
          rec.initAt[1] + (pos[1] - rec.initCenter[1]),
          rec.initAt[2] + (pos[2] - rec.initCenter[2]),
        ];
        rec.ent.localMatrix = composePosQuatScale(pos, quat, rec.ent.scale);
        rec.ent.matrix = new Float32Array(rec.ent.localMatrix);
        if (this._mode === 'streams' && rec.ent.instanceIndex >= 0) {
          this._matrices.set(rec.ent.matrix, rec.ent.instanceIndex * 16);
        }
      }
    }
    return this;
  }

  physicsHash() {
    this._assertAlive();
    if (typeof this.viewer?.physicsHash !== 'function') {
      fail('UNSUPPORTED', 'Current WASM build does not expose viewer.physicsHash.', 'physicsHash');
    }
    return this.viewer.physicsHash();
  }

  physicsApplyImpulse(bodyId, impulseOrIx, iy, iz) {
    this._assertAlive();
    if (typeof this.viewer?.physicsApplyImpulse !== 'function') {
      fail('UNSUPPORTED', 'Current WASM build does not expose viewer.physicsApplyImpulse.', 'physicsApplyImpulse');
    }
    let ix = impulseOrIx;
    if (Array.isArray(impulseOrIx) && impulseOrIx.length === 3) {
      [ix, iy, iz] = impulseOrIx;
    }
    this.viewer.physicsApplyImpulse(Math.floor(bodyId), ix, iy ?? 0, iz ?? 0);
    return this;
  }

  loadHdr(bytes, opts = {}) {
    this._assertAlive();
    if (typeof this.viewer?.loadHdrEnvironment !== 'function') {
      fail('UNSUPPORTED', 'Current WASM build does not expose viewer.loadHdrEnvironment.', 'loadHdr');
    }
    const raw = toUint8Bytes(bytes, 'loadHdr.bytes');
    const cfg = (typeof opts === 'number') ? { intensity: opts } : (opts || {});
    const intensity = cfg.intensity ?? 1.0;
    const rotation = cfg.rotation ?? cfg.rot ?? 0.0;
    if (!isFiniteNum(intensity) || intensity < 0 || intensity > 10) {
      fail('INVALID_ENVIRONMENT', 'HDR intensity must be in [0, 10].', 'loadHdr.intensity');
    }
    if (!isFiniteNum(rotation)) {
      fail('INVALID_ENVIRONMENT', 'HDR rotation must be finite radians.', 'loadHdr.rotation');
    }
    this._ensureContentForOverlay();
    this._hdrState = { kind: 'bytes', bytes: new Uint8Array(raw), intensity, rotation };
    const texId = this.viewer.loadHdrEnvironment(this._hdrState.bytes, intensity, rotation);
    this._environment.hdr_env_texture = texId;
    this._environment.hdr_env_intensity = intensity;
    this._environment.hdr_env_rotation = rotation;
    this._envDirty = true;
    return this;
  }

  setStudioHdr(opts = {}, rotationArg) {
    this._assertAlive();
    if (typeof this.viewer?.setStudioHdr !== 'function') {
      fail('UNSUPPORTED', 'Current WASM build does not expose viewer.setStudioHdr.', 'setStudioHdr');
    }
    let intensity = 1.0;
    let rotation = 0.0;
    if (typeof opts === 'number') {
      intensity = opts;
      if (rotationArg !== undefined) rotation = rotationArg;
    } else if (opts && typeof opts === 'object') {
      intensity = opts.intensity ?? 1.0;
      rotation = opts.rotation ?? opts.rot ?? 0.0;
    }
    if (!isFiniteNum(intensity) || intensity < 0 || intensity > 10) {
      fail('INVALID_ENVIRONMENT', 'HDR intensity must be in [0, 10].', 'setStudioHdr.intensity');
    }
    if (!isFiniteNum(rotation)) {
      fail('INVALID_ENVIRONMENT', 'HDR rotation must be finite radians.', 'setStudioHdr.rotation');
    }
    this._ensureContentForOverlay();
    this._hdrState = { kind: 'studio', intensity, rotation };
    const texId = this.viewer.setStudioHdr(intensity, rotation);
    this._environment.hdr_env_texture = texId;
    this._environment.hdr_env_intensity = intensity;
    this._environment.hdr_env_rotation = rotation;
    this._envDirty = true;
    return this;
  }

  setClipPlanes(planes) {
    this._assertAlive();
    const norm = normalizeClipPlanes(planes, 'setClipPlanes');
    this._environment.clip_planes = norm;
    this._envDirty = true;
    if (typeof this.viewer?.setClipPlanes === 'function') {
      const f32 = new Float32Array(norm.length * 4);
      for (let i = 0; i < norm.length; i++) {
        f32[i * 4] = norm[i][0];
        f32[i * 4 + 1] = norm[i][1];
        f32[i * 4 + 2] = norm[i][2];
        f32[i * 4 + 3] = norm[i][3];
      }
      this.viewer.setClipPlanes(f32);
    } else {
      this._syncEnvironment();
    }
    return this;
  }

  clearClipPlanes() {
    return this.setClipPlanes([]);
  }

  addTexture(width, height, rgba, sampler = null) {
    this._assertAlive();
    if (typeof this.viewer?.addTexture !== 'function') {
      fail('UNSUPPORTED', 'Current WASM build does not expose viewer.addTexture.', 'addTexture');
    }
    const w = Math.floor(width), h = Math.floor(height);
    if (!Number.isInteger(w) || !Number.isInteger(h) || w < 1 || w > 4096 || h < 1 || h > 4096) {
      fail('INVALID_TEXTURE', 'Texture dimensions must be integers in 1..=4096.', 'addTexture');
    }
    const raw = toUint8Bytes(rgba, 'addTexture.rgba');
    if (raw.byteLength !== w * h * 4) {
      fail('INVALID_TEXTURE', `Expected ${w * h * 4} RGBA bytes, got ${raw.byteLength}.`, 'addTexture.rgba');
    }
    this._ensureContentForOverlay();
    const samplerJson = sampler ? (typeof sampler === 'string' ? sampler : JSON.stringify(sampler)) : undefined;
    const texId = this.viewer.addTexture(w, h, raw, samplerJson);
    this._dynamicTextures.set(texId, { handleId: texId, texId, width: w, height: h, rgba: new Uint8Array(raw), samplerJson: samplerJson || null });
    this._dynamicTextureAliases.set(texId, texId);
    return texId;
  }

  updateTexture(texId, width, height, rgba) {
    this._assertAlive();
    if (typeof this.viewer?.updateTexture !== 'function') {
      fail('UNSUPPORTED', 'Current WASM build does not expose viewer.updateTexture.', 'updateTexture');
    }
    const w = Math.floor(width), h = Math.floor(height);
    const raw = toUint8Bytes(rgba, 'updateTexture.rgba');
    this.viewer.updateTexture(texId, w, h, raw);
    const tracked = this._dynamicTextures.get(texId);
    if (tracked) {
      tracked.width = w;
      tracked.height = h;
      tracked.rgba = new Uint8Array(raw);
    }
    for (const [, lbl] of this._labels) {
      if (lbl.texId === texId) {
        lbl.width = w;
        lbl.height = h;
        lbl.rgba = new Uint8Array(raw);
      }
    }
    return this;
  }

  addLines(slotOrVertices, verticesArg) {
    this._assertAlive();
    if (typeof this.viewer?.setLineBatch !== 'function') {
      fail('UNSUPPORTED', 'Current WASM build does not expose viewer.setLineBatch.', 'addLines');
    }
    let slot = 0;
    let raw = verticesArg;
    if (typeof slotOrVertices === 'number') {
      slot = Math.floor(slotOrVertices);
    } else {
      raw = slotOrVertices;
    }
    if (!Number.isInteger(slot) || slot < 0 || slot >= 256) {
      fail('INVALID_ARGUMENT', 'Line slot must be an integer in 0..255.', 'addLines.slot');
    }
    let f32;
    if (raw instanceof Float32Array) {
      f32 = raw;
    } else if (Array.isArray(raw)) {
      if (raw.length === 0) {
        f32 = new Float32Array(0);
      } else if (typeof raw[0] === 'number') {
        f32 = Float32Array.from(raw);
      } else {
        f32 = new Float32Array(raw.length * 7);
        for (let i = 0; i < raw.length; i++) {
          const item = raw[i];
          const o = i * 7;
          if (Array.isArray(item) && item.length >= 7) {
            for (let k = 0; k < 7; k++) f32[o + k] = item[k];
          } else if (item && typeof item === 'object') {
            const p = parseVec3(item.position ?? item.pos ?? item.at, [0, 0, 0], `addLines[${i}].position`);
            const c = item.color !== undefined ? parseColor(item.color, `addLines[${i}].color`) : [1, 1, 1, 1];
            f32[o] = p[0]; f32[o + 1] = p[1]; f32[o + 2] = p[2];
            f32[o + 3] = c[0]; f32[o + 4] = c[1]; f32[o + 5] = c[2]; f32[o + 6] = c[3];
          } else {
            fail('INVALID_ARGUMENT', `Invalid line vertex at index ${i}.`, `addLines[${i}]`);
          }
        }
      }
    } else {
      fail('INVALID_ARGUMENT', 'addLines expects a Float32Array (7 floats/vertex) or vertex array.', 'addLines.vertices');
    }
    if (f32.length % 7 !== 0) {
      fail('INVALID_ARGUMENT', 'Line vertex data must be a multiple of 7 floats [x,y,z,r,g,b,a].', 'addLines.vertices');
    }
    this._ensureContentForOverlay();
    this._lineBatches.set(slot, f32);
    this.viewer.setLineBatch(slot, f32);
    return this;
  }

  addAxes(size = 1.0, slot = 248) {
    this._assertAlive();
    const s = isFiniteNum(size) && size > 0 ? size : 1.0;
    const verts = new Float32Array([
      0, 0, 0, 1, 0.12, 0.12, 1,   s, 0, 0, 1, 0.12, 0.12, 1,
      0, 0, 0, 0.12, 1, 0.22, 1,   0, s, 0, 0.12, 1, 0.22, 1,
      0, 0, 0, 0.18, 0.5, 1, 1,    0, 0, s, 0.18, 0.5, 1, 1,
    ]);
    return this.addLines(slot, verts);
  }

  addGridLines(size = 10.0, divs = 10, slot = 249) {
    this._assertAlive();
    const s = isFiniteNum(size) && size > 0 ? size : 10.0;
    const d = Math.max(1, Math.min(256, Math.floor(divs || 10)));
    const half = s * 0.5;
    const step = s / d;
    const verts = new Float32Array((d + 1) * 2 * 14);
    let o = 0;
    for (let i = 0; i <= d; i++) {
      const t = -half + i * step;
      const isCenter = Math.abs(t) < 1e-5;
      const cr = isCenter ? 0.6 : 0.35, cg = isCenter ? 0.65 : 0.38, cb = isCenter ? 0.74 : 0.44, ca = isCenter ? 1.0 : 0.85;
      verts[o++] = -half; verts[o++] = 0; verts[o++] = t; verts[o++] = cr; verts[o++] = cg; verts[o++] = cb; verts[o++] = ca;
      verts[o++] = half;  verts[o++] = 0; verts[o++] = t; verts[o++] = cr; verts[o++] = cg; verts[o++] = cb; verts[o++] = ca;
      verts[o++] = t; verts[o++] = 0; verts[o++] = -half; verts[o++] = cr; verts[o++] = cg; verts[o++] = cb; verts[o++] = ca;
      verts[o++] = t; verts[o++] = 0; verts[o++] = half;  verts[o++] = cr; verts[o++] = cg; verts[o++] = cb; verts[o++] = ca;
    }
    return this.addLines(slot, verts);
  }

  clearLines() {
    this._assertAlive();
    this._lineBatches.clear();
    if (typeof this.viewer?.clearLineBatches === 'function') {
      this.viewer.clearLineBatches();
    }
    if (this._gizmo && this._gizmo.entityId) this._gizmo.update();
    return this;
  }

  addSprites(slotOrSprites, spritesArg, texIdArg) {
    this._assertAlive();
    if (typeof this.viewer?.setSpriteBatch !== 'function') {
      fail('UNSUPPORTED', 'Current WASM build does not expose viewer.setSpriteBatch.', 'addSprites');
    }
    let slot = 0;
    let raw = spritesArg;
    let texId = texIdArg;
    if (typeof slotOrSprites === 'number') {
      slot = Math.floor(slotOrSprites);
    } else {
      raw = slotOrSprites;
      texId = spritesArg;
    }
    if (!Number.isInteger(slot) || slot < 0 || slot >= 256) {
      fail('INVALID_ARGUMENT', 'Sprite slot must be an integer in 0..255.', 'addSprites.slot');
    }
    let f32;
    if (raw instanceof Float32Array) {
      f32 = raw;
    } else if (Array.isArray(raw)) {
      if (raw.length === 0) {
        f32 = new Float32Array(0);
      } else if (typeof raw[0] === 'number') {
        f32 = Float32Array.from(raw);
      } else {
        f32 = new Float32Array(raw.length * 12);
        for (let i = 0; i < raw.length; i++) {
          const item = raw[i];
          const o = i * 12;
          if (Array.isArray(item) && item.length >= 12) {
            for (let k = 0; k < 12; k++) f32[o + k] = item[k];
          } else if (item && typeof item === 'object') {
            const p = parseVec3(item.position ?? item.pos ?? item.at, [0, 0, 0], `addSprites[${i}].position`);
            const sz = isFiniteNum(item.size) && item.size > 0 ? item.size : 1.0;
            const c = item.color !== undefined ? parseColor(item.color, `addSprites[${i}].color`) : [1, 1, 1, 1];
            const uv = Array.isArray(item.uvRect ?? item.uv_rect) ? (item.uvRect ?? item.uv_rect) : [0, 0, 1, 1];
            f32[o] = p[0]; f32[o + 1] = p[1]; f32[o + 2] = p[2]; f32[o + 3] = sz;
            f32[o + 4] = c[0]; f32[o + 5] = c[1]; f32[o + 6] = c[2]; f32[o + 7] = c[3];
            f32[o + 8] = uv[0]; f32[o + 9] = uv[1]; f32[o + 10] = uv[2]; f32[o + 11] = uv[3];
          } else {
            fail('INVALID_ARGUMENT', `Invalid sprite instance at index ${i}.`, `addSprites[${i}]`);
          }
        }
      }
    } else {
      fail('INVALID_ARGUMENT', 'addSprites expects a Float32Array (12 floats/sprite) or sprite array.', 'addSprites.sprites');
    }
    if (f32.length % 12 !== 0) {
      fail('INVALID_ARGUMENT', 'Sprite data must be a multiple of 12 floats [x,y,z,size,r,g,b,a,u0,v0,u1,v1].', 'addSprites.sprites');
    }
    const resolvedTex = (texId === undefined || texId === null) ? undefined : Math.floor(texId);
    this._ensureContentForOverlay();
    this._spriteBatches.set(slot, { data: f32, texId: resolvedTex ?? null });
    this.viewer.setSpriteBatch(slot, f32, resolvedTex);
    return this;
  }

  clearSprites() {
    this._assertAlive();
    this._spriteBatches.clear();
    this._labels.clear();
    if (typeof this.viewer?.clearSpriteBatches === 'function') {
      this.viewer.clearSpriteBatches();
    }
    return this;
  }

  _rasterizeLabel(text, opts = {}) {
    const fontSize = Math.max(12, Math.min(128, Math.floor(opts.fontSize ?? 44)));
    const font = opts.font || `700 ${fontSize}px system-ui, -apple-system, sans-serif`;
    const color = opts.color || '#ffffff';
    const bg = opts.background ?? opts.bg ?? 'rgba(14, 20, 34, 0.88)';
    const borderColor = opts.borderColor ?? 'rgba(255, 255, 255, 0.35)';
    const width = Math.max(64, Math.min(1024, Math.floor(opts.width ?? 256)));
    const height = Math.max(32, Math.min(512, Math.floor(opts.height ?? 128)));
    const surface = typeof OffscreenCanvas === 'function'
      ? new OffscreenCanvas(width, height)
      : Object.assign(document.createElement('canvas'), { width, height });
    const ctx = surface.getContext('2d');
    ctx.clearRect(0, 0, width, height);
    const pad = Math.min(10, Math.floor(height * 0.1));
    ctx.fillStyle = bg;
    ctx.fillRect(pad, pad, width - pad * 2, height - pad * 2);
    if (borderColor) {
      ctx.strokeStyle = borderColor;
      ctx.lineWidth = Math.max(2, Math.round(height * 0.03));
      ctx.strokeRect(pad, pad, width - pad * 2, height - pad * 2);
    }
    ctx.fillStyle = color;
    ctx.font = font;
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    ctx.fillText(String(text), width * 0.5, height * 0.52, width - pad * 4);
    const imgData = ctx.getImageData(0, 0, width, height).data;
    return { width, height, rgba: new Uint8Array(imgData.buffer, imgData.byteOffset, imgData.byteLength) };
  }

  addLabel(idOrText, textOrAt, atOrOpts, optsArg) {
    this._assertAlive();
    if (typeof this.viewer?.addTexture !== 'function' || typeof this.viewer?.setSpriteBatch !== 'function') {
      fail('UNSUPPORTED', 'Current WASM build does not expose addTexture/setSpriteBatch for labels.', 'addLabel');
    }
    let id, text, at, opts;
    if (Array.isArray(textOrAt)) {
      text = String(idOrText);
      id = `label_${text}`;
      at = parseVec3(textOrAt, [0, 0, 0], 'addLabel.at');
      opts = atOrOpts || {};
    } else {
      id = String(idOrText);
      text = String(textOrAt ?? '');
      at = parseVec3(atOrOpts, [0, 0, 0], 'addLabel.at');
      opts = optsArg || {};
    }
    const size = isFiniteNum(opts.size) && opts.size > 0 ? opts.size : 0.9;
    const { width, height, rgba } = this._rasterizeLabel(text, opts);
    const spriteData = new Float32Array([
      at[0], at[1], at[2], size,
      1, 1, 1, 1,
      0, 0, 1, 1,
    ]);
    this._ensureContentForOverlay();

    let rec = this._labels.get(id);
    if (rec) {
      this.viewer.updateTexture(rec.texId, width, height, rgba);
      rec.text = text;
      rec.at = [...at];
      rec.size = size;
      rec.width = width;
      rec.height = height;
      rec.rgba = new Uint8Array(rgba);
      rec.spriteData = spriteData;
      this.viewer.setSpriteBatch(rec.slot, spriteData, rec.texId);
    } else {
      const slot = this._labelNextSlot < 256 ? this._labelNextSlot++ : 255;
      const texId = this.viewer.addTexture(
        width,
        height,
        rgba,
        '{"wrap_u":"clamp_to_edge","wrap_v":"clamp_to_edge","filter":"linear"}',
      );
      rec = { id, text, at: [...at], size, slot, texId, width, height, rgba: new Uint8Array(rgba), spriteData };
      this._labels.set(id, rec);
      this.viewer.setSpriteBatch(slot, spriteData, texId);
    }
    const stage = this;
    return {
      id: rec.id,
      get texId() { return rec.texId; },
      slot: rec.slot,
      get width() { return rec.width; },
      get height() { return rec.height; },
      update(nextText, nextAt = rec.at, nextOpts = opts) {
        return stage.addLabel(rec.id, nextText, nextAt, nextOpts);
      },
    };
  }

  attachGizmo(entityId, opts = {}) {
    this._assertAlive();
    if (!this._gizmo) {
      this._gizmo = new TransformGizmo(this, opts);
    } else {
      if (opts.mode) this._gizmo.setMode(opts.mode);
      if (opts.size !== undefined) this._gizmo.setSize(opts.size);
    }
    this._gizmo.attach(entityId);
    return this._gizmo;
  }

  detachGizmo() {
    if (this._gizmo) {
      this._gizmo.dispose();
      this._gizmo = null;
    }
    return this;
  }

  // -------------------------------------------------------------------------
  // Interactive Pointer Events (pointerenter, pointerleave, click, drag)
  // -------------------------------------------------------------------------

  _bindPointerEvents() {
    if (this._pointerBound || !this.canvas || typeof this.canvas.addEventListener !== 'function') return;
    this._pointerBound = true;
    const el = this.canvas;
    const onDown = e => { if (!this._disposed) this.dispatchPointer('pointerdown', e.clientX, e.clientY, { button: e.button, originalEvent: e }); };
    const onMove = e => { if (!this._disposed) this.dispatchPointer('pointermove', e.clientX, e.clientY, { buttons: e.buttons, originalEvent: e }); };
    const onUp = e => { if (!this._disposed) this.dispatchPointer('pointerup', e.clientX, e.clientY, { button: e.button, originalEvent: e }); };
    const onClick = e => { if (!this._disposed) this.dispatchPointer('click', e.clientX, e.clientY, { button: e.button, originalEvent: e }); };
    el.addEventListener('pointerdown', onDown);
    el.addEventListener('pointermove', onMove);
    el.addEventListener('pointerup', onUp);
    el.addEventListener('click', onClick);
    this._cleanups.push(() => {
      el.removeEventListener('pointerdown', onDown);
      el.removeEventListener('pointermove', onMove);
      el.removeEventListener('pointerup', onUp);
      el.removeEventListener('click', onClick);
      this._pointerBound = false;
    });
  }

  _emitEvent(event, payload) {
    const set = this._listeners.get(event);
    if (!set || set.size === 0) return;
    for (const fn of [...set]) {
      fn(payload);
    }
  }

  on(event, handler) {
    this._assertAlive();
    const key = String(event || '').trim().toLowerCase();
    if (typeof handler !== 'function') {
      fail('INVALID_ARGUMENT', 'stage.on(event, handler) requires a callback function.', 'on.handler');
    }
    this._bindPointerEvents();
    let set = this._listeners.get(key);
    if (!set) {
      set = new Set();
      this._listeners.set(key, set);
    }
    set.add(handler);
    return this;
  }

  off(event, handler) {
    const key = String(event || '').trim().toLowerCase();
    const set = this._listeners.get(key);
    if (!set) return this;
    if (handler) set.delete(handler);
    else set.clear();
    return this;
  }

  dispatchPointer(type, clientX, clientY, extra = {}) {
    this._assertAlive();
    const kind = String(type || '').trim().toLowerCase();
    const w = Math.max(1, this.canvas?.width || 1);
    const h = Math.max(1, this.canvas?.height || 1);
    let px, py, ndcX, ndcY;
    if (extra.ndc) {
      ndcX = clientX;
      ndcY = clientY;
      px = (ndcX + 1) * 0.5 * w;
      py = (1 - ndcY) * 0.5 * h;
    } else {
      const rect = (extra.canvasCoords !== true && typeof this.canvas?.getBoundingClientRect === 'function')
        ? this.canvas.getBoundingClientRect()
        : null;
      if (rect && rect.width > 0 && rect.height > 0) {
        px = ((clientX - rect.left) / rect.width) * w;
        py = ((clientY - rect.top) / rect.height) * h;
      } else {
        px = clientX;
        py = clientY;
      }
      ndcX = (px / w) * 2 - 1;
      ndcY = 1 - (py / h) * 2;
    }
    const hit = this.pick(px, py);
    const entity = hit?.entity ?? null;
    const base = { type: kind, entity, hit, clientX, clientY, px, py, ndcX, ndcY, ...extra };

    if (kind === 'pointermove' || kind === 'move') {
      if (entity !== this._hoveredEntity) {
        if (this._hoveredEntity !== null) {
          this._emitEvent('pointerleave', { ...base, type: 'pointerleave', entity: this._hoveredEntity });
        }
        this._hoveredEntity = entity;
        if (entity !== null) {
          this._emitEvent('pointerenter', { ...base, type: 'pointerenter', entity });
        }
      }
      if (this._pointerDrag) {
        const dx = clientX - this._pointerDrag.lastClientX;
        const dy = clientY - this._pointerDrag.lastClientY;
        const totalDx = clientX - this._pointerDrag.startClientX;
        const totalDy = clientY - this._pointerDrag.startClientY;
        this._pointerDrag.lastClientX = clientX;
        this._pointerDrag.lastClientY = clientY;
        this._emitEvent('drag', { ...base, type: 'drag', entity: this._pointerDrag.entity, dx, dy, totalDx, totalDy });
      }
      this._emitEvent('pointermove', base);
    } else if (kind === 'pointerdown' || kind === 'down') {
      if (entity !== null) {
        this._pointerDrag = {
          entity,
          startClientX: clientX,
          startClientY: clientY,
          lastClientX: clientX,
          lastClientY: clientY,
          hit,
        };
      }
      this._emitEvent('pointerdown', base);
    } else if (kind === 'pointerup' || kind === 'up') {
      this._pointerDrag = null;
      this._emitEvent('pointerup', base);
    } else if (kind === 'click') {
      this._emitEvent('click', base);
    } else if (kind === 'drag') {
      this._emitEvent('drag', {
        ...base,
        entity: entity ?? this._pointerDrag?.entity ?? null,
        dx: extra.dx ?? 0,
        dy: extra.dy ?? 0,
      });
    } else {
      this._emitEvent(kind, base);
    }
    return base;
  }

  _enrichRayHit(hit) {
    if (!hit) return null;
    const entity = (hit.instance >= 0 && hit.instance < this._worldInstanceOwners.length)
      ? this._worldInstanceOwners[hit.instance]
      : null;
    return { ...hit, entity };
  }

  raycast(origin, dir, maxT) {
    this._assertAlive();
    const o = parseVec3(origin, [0, 0, 0], 'raycast.origin');
    const d = parseVec3(dir, [0, 0, -1], 'raycast.dir');
    if (v3Len(d) < EPS) {
      fail('INVALID_RAY', 'Raycast direction must be non-zero.', 'raycast.dir', 'Pass a non-zero [dx, dy, dz] vector.');
    }
    if (!this._hasContent || typeof this.viewer?.raycast !== 'function') return null;
    let buf;
    if (maxT !== undefined) {
      if (!isFiniteNum(maxT) || maxT <= 0) {
        fail('INVALID_RAY', 'raycast maxT must be > 0.', 'raycast.maxT');
      }
      this._rayBuf7[0] = o[0]; this._rayBuf7[1] = o[1]; this._rayBuf7[2] = o[2];
      this._rayBuf7[3] = d[0]; this._rayBuf7[4] = d[1]; this._rayBuf7[5] = d[2];
      this._rayBuf7[6] = maxT;
      buf = this._rayBuf7;
    } else {
      this._rayBuf6[0] = o[0]; this._rayBuf6[1] = o[1]; this._rayBuf6[2] = o[2];
      this._rayBuf6[3] = d[0]; this._rayBuf6[4] = d[1]; this._rayBuf6[5] = d[2];
      buf = this._rayBuf6;
    }
    const raw = this.viewer.raycast(buf);
    const parsed = raw ? JSON.parse(raw) : null;
    return this._enrichRayHit(parsed);
  }

  raycastBatch(rays, maxT = Infinity) {
    this._assertAlive();
    if (!this._hasContent || typeof this.viewer?.raycastBatch !== 'function') {
      return new Float32Array(0);
    }
    if (maxT !== Infinity && (!isFiniteNum(maxT) || maxT <= 0)) {
      fail('INVALID_RAY', 'raycastBatch maxT must be positive.', 'raycastBatch.maxT');
    }
    let raysF32;
    if (rays instanceof Float32Array) {
      if (rays.length % 6 !== 0) {
        fail('INVALID_RAY', 'raycastBatch Float32Array length must be a multiple of 6.', 'raycastBatch.rays');
      }
      raysF32 = rays;
    } else if (Array.isArray(rays)) {
      raysF32 = new Float32Array(rays.length * 6);
      for (let i = 0; i < rays.length; i++) {
        const r = rays[i];
        if (Array.isArray(r) && r.length === 6) {
          for (let k = 0; k < 6; k++) raysF32[i * 6 + k] = r[k];
        } else if (r && typeof r === 'object') {
          const o = parseVec3(r.origin, [0, 0, 0], `raycastBatch.rays[${i}].origin`);
          const d = parseVec3(r.dir ?? r.direction, [0, 0, -1], `raycastBatch.rays[${i}].dir`);
          raysF32[i * 6] = o[0]; raysF32[i * 6 + 1] = o[1]; raysF32[i * 6 + 2] = o[2];
          raysF32[i * 6 + 3] = d[0]; raysF32[i * 6 + 4] = d[1]; raysF32[i * 6 + 5] = d[2];
        } else {
          fail('INVALID_RAY', `Invalid ray entry at index ${i}.`, `raycastBatch.rays[${i}]`);
        }
      }
    } else {
      fail('INVALID_RAY', 'raycastBatch expects a Float32Array(6*N) or array of { origin, dir }.', 'raycastBatch.rays');
    }
    return this.viewer.raycastBatch(raysF32, maxT === Infinity ? undefined : maxT);
  }

  pick(px, py, { ndc = false, css = false } = {}) {
    this._assertAlive();
    if (!isFiniteNum(px) || !isFiniteNum(py)) {
      fail('INVALID_RAY', 'pick(px, py) requires finite coordinates.', 'pick');
    }
    if (!this._hasContent || typeof this.viewer?.pick !== 'function') return null;
    let ndcX, ndcY;
    if (ndc) {
      ndcX = px;
      ndcY = py;
    } else {
      const w = Math.max(1, css ? (this.canvas.clientWidth || this.canvas.width || 1) : (this.canvas.width || 1));
      const h = Math.max(1, css ? (this.canvas.clientHeight || this.canvas.height || 1) : (this.canvas.height || 1));
      ndcX = (px / w) * 2 - 1;
      ndcY = 1 - (py / h) * 2;
    }
    const { view19 } = buildCameraMatrices(
      this._camera.eye,
      this._camera.target,
      this._camera.fovDeg,
      this._aspect(),
      this._camera.near,
      this._camera.far,
    );
    const raw = this.viewer.pick(view19, ndcX, ndcY);
    const parsed = raw ? JSON.parse(raw) : null;
    return this._enrichRayHit(parsed);
  }

  addParticles(cfg = {}) {
    this._assertAlive();
    if (typeof this.viewer?.createParticles !== 'function') {
      fail('UNSUPPORTED', 'Current WASM build does not expose viewer.createParticles.', 'addParticles');
    }
    const norm = normalizeParticleConfig(cfg, 'addParticles');
    const emitterId = this.viewer.createParticles(JSON.stringify(norm));
    this._particles.push({ emitterId, config: norm });
    this._hasContent = true;
    return emitterId;
  }

  _buildAutoPhysicsBodies() {
    const bodies = [];
    const instanceIndices = [];
    const boundEntities = [];
    for (const ent of this._entities) {
      const wb = this._entityWorldBounds(ent);
      const isGround = ent.kind === 'primitive' && OPEN_SHAPES.has(ent.shape?.type);
      if (isGround) {
        const hx = Math.max(wb.half[0], 0.5);
        const hz = Math.max(wb.half[2], 0.5);
        const thickness = 0.05;
        bodies.push({
          position: [wb.center[0], wb.max[1] - thickness, wb.center[2]],
          velocity: [0, 0, 0],
          rotation: [0, 0, 0, 1],
          angular_velocity: [0, 0, 0],
          shape: { type: 'box', half_extents: [hx, thickness, hz] },
          mass: 0,
          restitution: 0.45,
          friction: 0.6,
          linear_damping: 0.02,
          angular_damping: 0.02,
        });
        instanceIndices.push(0xffffffff);
        boundEntities.push(null);
        continue;
      }
      let shape;
      if (ent.kind === 'primitive' && ent.shape?.type === 'sphere' &&
          Math.abs(ent.scale[0] - ent.scale[1]) < 1e-4 && Math.abs(ent.scale[1] - ent.scale[2]) < 1e-4) {
        shape = { type: 'sphere', radius: Math.max(wb.half[0], 1e-3) };
      } else {
        shape = {
          type: 'box',
          half_extents: [Math.max(wb.half[0], 1e-3), Math.max(wb.half[1], 1e-3), Math.max(wb.half[2], 1e-3)],
        };
      }
      bodies.push({
        position: [...wb.center],
        velocity: [0, 0, 0],
        rotation: quatFromEulerYXZ(ent.rotDeg[0], ent.rotDeg[1], ent.rotDeg[2]),
        angular_velocity: [0, 0, 0],
        shape,
        mass: 1.0,
        restitution: 0.45,
        friction: 0.5,
        linear_damping: 0.02,
        angular_damping: 0.02,
      });
      instanceIndices.push(ent.instanceIndex >= 0 ? ent.instanceIndex : 0xffffffff);
      boundEntities.push({ ent, initCenter: [...wb.center], initAt: [...ent.at] });
    }
    return { bodies, instanceIndices, boundEntities };
  }

  createPhysics(cfg = {}) {
    this._assertAlive();
    if (typeof this.viewer?.createPhysics !== 'function') {
      fail('UNSUPPORTED', 'Current WASM build does not expose viewer.createPhysics.', 'createPhysics');
    }
    const norm = normalizePhysicsConfig(cfg, 'createPhysics');
    let binding = { syncEntities: false, boundEntities: [] };
    if (norm.bodies === undefined && this._entities.length > 0) {
      const auto = this._buildAutoPhysicsBodies();
      norm.bodies = auto.bodies;
      if (norm.scale_by_shape === undefined) norm.scale_by_shape = false;
      if (norm.instance_indices === undefined) norm.instance_indices = auto.instanceIndices;
      binding = { syncEntities: true, boundEntities: auto.boundEntities };
    }
    const count = this.viewer.createPhysics(JSON.stringify(norm));
    this._physicsBinding = binding;
    return count;
  }

  addPhysicsBodies(bodies) {
    this._assertAlive();
    if (typeof this.viewer?.addPhysicsBodies !== 'function') {
      fail('UNSUPPORTED', 'Current WASM build does not expose viewer.addPhysicsBodies.', 'addPhysicsBodies');
    }
    const payload = Array.isArray(bodies)
      ? bodies.map((b, i) => normalizePhysicsBody(b, `addPhysicsBodies[${i}]`))
      : normalizePhysicsBody(bodies, 'addPhysicsBodies');
    return this.viewer.addPhysicsBodies(JSON.stringify(payload));
  }

  stepPhysics(dt = 1 / 60) {
    this._assertAlive();
    if (!isFiniteNum(dt) || dt < 0) {
      fail('INVALID_TIME', 'stepPhysics(dt) requires a finite non-negative dt.', 'stepPhysics.dt');
    }
    if (typeof this.viewer?.stepPhysics !== 'function') {
      fail('UNSUPPORTED', 'Current WASM build does not expose viewer.stepPhysics.', 'stepPhysics');
    }
    const stats = JSON.parse(this.viewer.stepPhysics(dt));
    if (this._physicsBinding?.syncEntities && typeof this.viewer.physicsPoses === 'function') {
      const poses = this.viewer.physicsPoses();
      const bound = this._physicsBinding.boundEntities;
      const n = Math.min(bound.length, Math.floor(poses.length / 7));
      for (let i = 0; i < n; i++) {
        const rec = bound[i];
        if (!rec) continue;
        const off = i * 7;
        const pos = [poses[off], poses[off + 1], poses[off + 2]];
        const quat = [poses[off + 3], poses[off + 4], poses[off + 5], poses[off + 6]];
        rec.ent.at = [
          rec.initAt[0] + (pos[0] - rec.initCenter[0]),
          rec.initAt[1] + (pos[1] - rec.initCenter[1]),
          rec.initAt[2] + (pos[2] - rec.initCenter[2]),
        ];
        rec.ent.localMatrix = composePosQuatScale(pos, quat, rec.ent.scale);
        rec.ent.matrix = new Float32Array(rec.ent.localMatrix);
        if (this._mode === 'streams' && rec.ent.instanceIndex >= 0) {
          this._matrices.set(rec.ent.matrix, rec.ent.instanceIndex * 16);
        }
      }
    }
    return stats;
  }

  settlePhysics(steps = 60, dt = 1 / 60, { syncGpu = true } = {}) {
    this._assertAlive();
    const count = Math.floor(steps);
    if (!Number.isInteger(count) || count < 0 || count > 10000) {
      fail('INVALID_ARGUMENT', 'settlePhysics steps must be an integer in [0, 10000].', 'settlePhysics.steps');
    }
    if (!isFiniteNum(dt) || dt <= 0) {
      fail('INVALID_TIME', 'settlePhysics dt must be finite and > 0.', 'settlePhysics.dt');
    }
    if (!this._entities.length || count === 0) {
      return { body_count: 0, dynamic_count: 0, contacts_resolved: 0, sleeping_count: 0, total_kinetic_energy: 0 };
    }
    if (typeof this.viewer?.createPhysics === 'function' && typeof this.viewer?.stepPhysics === 'function' && typeof this.viewer?.physicsPoses === 'function') {
      const auto = this._buildAutoPhysicsBodies();
      this.viewer.createPhysics(JSON.stringify({
        gravity: [0, -9.81, 0],
        floor_y: 0.0,
        floor_restitution: 0.15,
        floor_friction: 0.65,
        substeps: 2,
        scale_by_shape: false,
        instance_indices: auto.instanceIndices,
        bodies: auto.bodies,
      }));
      let stats = { body_count: auto.bodies.length, dynamic_count: 0, contacts_resolved: 0, sleeping_count: 0, total_kinetic_energy: 0 };
      for (let s = 0; s < count; s++) {
        stats = JSON.parse(this.viewer.stepPhysics(dt));
      }
      const poses = this.viewer.physicsPoses();
      const n = Math.min(auto.boundEntities.length, Math.floor(poses.length / 7));
      for (let i = 0; i < n; i++) {
        const rec = auto.boundEntities[i];
        if (!rec) continue;
        const off = i * 7;
        rec.ent.at = [
          rec.initAt[0] + (poses[off] - rec.initCenter[0]),
          rec.initAt[1] + (poses[off + 1] - rec.initCenter[1]),
          rec.initAt[2] + (poses[off + 2] - rec.initCenter[2]),
        ];
        rec.ent.localMatrix = composeTRS(rec.ent.at, rec.ent.rotDeg, rec.ent.scale, rec.ent.lookAt);
      }
      if (syncGpu) {
        this._syncTransformsToGpu();
      } else {
        this._recomputeHierarchy();
      }
      return stats;
    }
    // Lightweight grounding fallback when running without WASM physics.
    let dynamicCount = 0;
    for (const ent of this._entities) {
      if (ent.kind === 'primitive' && OPEN_SHAPES.has(ent.shape?.type)) continue;
      dynamicCount++;
      this.alignY0(ent.id, { syncGpu: false });
    }
    if (syncGpu && this._mode === 'streams' && this._entities.length) {
      for (const ent of this._entities) this._matrices.set(ent.matrix, ent.instanceIndex * 16);
      this.viewer.setTransforms(this._matrices);
    }
    return { body_count: this._entities.length, dynamic_count: dynamicCount, contacts_resolved: dynamicCount, sleeping_count: dynamicCount, total_kinetic_energy: 0 };
  }

  renderPathTraced(width = 256, height = 192, spp = 16, opts = {}) {
    this._assertAlive();
    if (!this._hasContent) {
      fail('EMPTY_STAGE', 'Cannot path trace an empty stage.', 'renderPathTraced', 'Add entities first.');
    }
    if (typeof this.viewer?.renderPathTraced !== 'function') {
      fail('UNSUPPORTED', 'Current WASM build does not expose viewer.renderPathTraced.', 'renderPathTraced');
    }
    const w = Math.floor(width);
    const h = Math.floor(height);
    const samples = Math.floor(spp);
    if (!Number.isInteger(w) || w <= 0 || !Number.isInteger(h) || h <= 0) {
      fail('INVALID_ARGUMENT', 'renderPathTraced width and height must be positive integers.', 'renderPathTraced');
    }
    if (!Number.isInteger(samples) || samples <= 0) {
      fail('INVALID_ARGUMENT', 'renderPathTraced spp must be a positive integer.', 'renderPathTraced.spp');
    }
    const dist = Math.max(0.1, v3Len(v3Sub(this._camera.eye, this._camera.target)));
    const defaultAperture = this._environment.dof_aperture > 0 ? this._environment.dof_aperture * 0.25 : 0;
    const defaultFocus = this._environment.dof_aperture > 0 ? this._environment.dof_focus : dist;
    const cfg = {
      eye: opts.eye ? parseVec3(opts.eye, this._camera.eye, 'renderPathTraced.eye') : [...this._camera.eye],
      target: opts.target ? parseVec3(opts.target, this._camera.target, 'renderPathTraced.target') : [...this._camera.target],
      fov_deg: opts.fovDeg ?? opts.fov_deg ?? this._camera.fovDeg,
      aperture: opts.aperture ?? defaultAperture,
      focus_dist: opts.focusDist ?? opts.focus_dist ?? defaultFocus,
    };
    const bounces = opts.maxBounces ?? opts.max_bounces;
    if (bounces !== undefined) cfg.max_bounces = Math.max(1, Math.min(8, Math.floor(bounces)));
    if (opts.denoise !== undefined) cfg.denoise = Boolean(opts.denoise);
    if (opts.seed !== undefined) cfg.seed = Math.max(0, Math.floor(opts.seed));
    return this.viewer.renderPathTraced(w, h, samples, JSON.stringify(cfg));
  }

  step(dt) {
    this._assertAlive();
    if (!isFiniteNum(dt) || dt < 0) {
      fail('INVALID_TIME', 'step(dt) requires a finite non-negative dt in seconds.', 'step.dt');
    }
    this._seconds += dt;
    if (this._controls) {
      if (this._controls.update(dt)) this._controls.applyToStage(this);
    }
    if (dt > 0) {
      for (const ent of this._entities) {
        if (ent.playback) this._sampleActorPose(ent, dt);
      }
    }
    if (this._particles.length > 0 && typeof this.viewer?.stepParticles === 'function') {
      return this.viewer.stepParticles(dt);
    }
    return 0;
  }

  // -------------------------------------------------------------------------
  // Transactional Agent Patch Protocol (validate all, commit atomically)
  // -------------------------------------------------------------------------

  apply(opsInput, { render = true } = {}) {
    this._assertAlive();
    let ops = opsInput;
    if (typeof opsInput === 'string') {
      try {
        ops = JSON.parse(opsInput);
      } catch (err) {
        return {
          ok: false,
          error: {
            code: 'INVALID_JSON',
            index: -1,
            path: '$',
            message: `Could not parse ops JSON: ${err.message}`,
            hint: 'Pass a valid JSON array of StageOp objects.',
          },
        };
      }
    }
    if (!Array.isArray(ops)) {
      return {
        ok: false,
        error: {
          code: 'INVALID_OPS',
          index: -1,
          path: '$',
          message: 'apply(ops) expects an array of operation objects (or a JSON array string).',
          hint: 'Pass e.g. [{ op: "move", id: "hero", at: [0, 1, 0] }].',
        },
      };
    }

    // 1. Validate every op against a pure shadow copy BEFORE mutating live state.
    const shadowEntities = new Map();
    for (const ent of this._entities) {
      shadowEntities.set(ent.id, {
        id: ent.id,
        kind: ent.kind,
        at: [...ent.at],
        rotDeg: [...ent.rotDeg],
        scale: [...ent.scale],
        lookAt: ent.lookAt ? [...ent.lookAt] : null,
        material: ent.material ? cloneMaterial(ent.material) : null,
        rig: ent.rig,
        clips: ent.clips,
      });
    }

    const validated = [];
    for (let i = 0; i < ops.length; i++) {
      const op = ops[i];
      const basePath = `ops[${i}]`;
      try {
        if (!op || typeof op !== 'object' || Array.isArray(op)) {
          fail('INVALID_OP', 'Each op must be an object with an "op" field.', basePath,
            'Valid ops: spawn, move, material, camera, focus, light, wireframe, play, setBone, remove.', i);
        }
        const kind = op.op;
        switch (kind) {
          case 'spawn': {
            const id = op.id !== undefined ? String(op.id) : '';
            if (!id.length) {
              fail('INVALID_ID', 'spawn op requires a non-empty string "id".', `${basePath}.id`,
                'Set a unique id such as "crate_1".', i);
            }
            if (shadowEntities.has(id)) {
              fail('DUPLICATE_ID', `Entity "${id}" already exists.`, `${basePath}.id`,
                'Use a unique id or use "move" / "material" to update it.', i);
            }
            const at = parseVec3(op.at, [0, 0, 0], `${basePath}.at`);
            const rotDeg = parseVec3(op.rotDeg ?? op.rot_deg, [0, 0, 0], `${basePath}.rotDeg`);
            const scale = parseScale(op.scale, [1, 1, 1], `${basePath}.scale`);
            const lookAt = (op.lookAt ?? op.look_at) !== undefined && (op.lookAt ?? op.look_at) !== null
              ? parseVec3(op.lookAt ?? op.look_at, [0, 0, 0], `${basePath}.lookAt`)
              : null;
            composeTRS(at, rotDeg, scale, lookAt);
            if (op.glb !== undefined) {
              if (!(op.glb instanceof Uint8Array)) {
                fail('INVALID_GLB', 'Transactional spawn glb must be a Uint8Array.', `${basePath}.glb`,
                  'Use await stage.addGlb(url) for async network loads, or pass Uint8Array bytes.', i);
              }
              inspectGlbBytes(op.glb);
              shadowEntities.set(id, { id, kind: 'glb', at, rotDeg, scale, lookAt, material: null, rig: null, clips: [] });
              validated.push({ op: 'spawn_glb', id, bytes: op.glb, at, rotDeg, scale, lookAt, animated: op.animated !== false, clips: op.clips !== false });
            } else {
              const shape = normalizeShape(op.shape ?? 'box', `${basePath}.shape`);
              const material = normalizeMaterial(op.material, null, `${basePath}.material`);
              shadowEntities.set(id, { id, kind: 'primitive', at, rotDeg, scale, lookAt, material, rig: null, clips: [] });
              validated.push({ op: 'spawn_prim', id, shape, at, rotDeg, scale, lookAt, material });
            }
            break;
          }
          case 'move':
          case 'rotate_deg':
          case 'scale':
          case 'look_at': {
            const ent = shadowEntities.get(op.id);
            if (!ent) {
              fail('UNKNOWN_ENTITY', `Cannot transform unknown entity "${op.id}".`, `${basePath}.id`,
                `Existing entities: ${[...shadowEntities.keys()].join(', ') || '(none)'}.`, i);
            }
            const at = op.at !== undefined ? parseVec3(op.at, ent.at, `${basePath}.at`) : ent.at;
            const rotDeg = (op.rotDeg ?? op.rot_deg) !== undefined
              ? parseVec3(op.rotDeg ?? op.rot_deg, ent.rotDeg, `${basePath}.rotDeg`)
              : ent.rotDeg;
            const scale = op.scale !== undefined ? parseScale(op.scale, ent.scale, `${basePath}.scale`) : ent.scale;
            let lookAt = ent.lookAt;
            if (kind === 'look_at') {
              lookAt = parseVec3(op.target ?? op.lookAt ?? op.look_at, [0, 0, 0], `${basePath}.target`);
            } else if (op.lookAt !== undefined || op.look_at !== undefined) {
              const raw = op.lookAt !== undefined ? op.lookAt : op.look_at;
              lookAt = raw === null ? null : parseVec3(raw, [0, 0, 0], `${basePath}.lookAt`);
            } else if (op.rotDeg !== undefined || op.rot_deg !== undefined) {
              lookAt = null;
            }
            composeTRS(at, rotDeg, scale, lookAt);
            ent.at = at; ent.rotDeg = rotDeg; ent.scale = scale; ent.lookAt = lookAt;
            validated.push({ op: 'move', id: op.id, at, rotDeg, scale, lookAt });
            break;
          }
          case 'material':
          case 'set_material': {
            const ent = shadowEntities.get(op.id);
            if (!ent) {
              fail('UNKNOWN_ENTITY', `Cannot update material of unknown entity "${op.id}".`, `${basePath}.id`,
                `Existing entities: ${[...shadowEntities.keys()].join(', ') || '(none)'}.`, i);
            }
            const rawPatch = op.material !== undefined ? op.material
              : op.patch !== undefined ? op.patch
              : (({ op: _o, id: _i, ...rest }) => rest)(op);
            const nextMat = normalizeMaterial(rawPatch, ent.material, `${basePath}.material`);
            ent.material = nextMat;
            validated.push({ op: 'material', id: op.id, material: nextMat });
            break;
          }
          case 'camera':
          case 'set_camera': {
            const camSpec = op.camera !== undefined ? op.camera : (({ op: _o, ...rest }) => rest)(op);
            if (typeof camSpec === 'string') {
              if (!CAMERA_PRESETS[camSpec.toLowerCase()]) {
                fail('INVALID_CAMERA', `Unknown camera preset "${camSpec}".`, `${basePath}.camera`,
                  `Use one of: ${Object.keys(CAMERA_PRESETS).join(', ')}.`, i);
              }
            } else if (camSpec && typeof camSpec === 'object') {
              if (camSpec.preset !== undefined && !CAMERA_PRESETS[String(camSpec.preset).toLowerCase()]) {
                fail('INVALID_CAMERA', `Unknown camera preset "${camSpec.preset}".`, `${basePath}.preset`,
                  `Use one of: ${Object.keys(CAMERA_PRESETS).join(', ')}.`, i);
              }
              if (camSpec.mode !== undefined && !['auto_frame', 'orbit', 'look_at'].includes(String(camSpec.mode).toLowerCase())) {
                fail('INVALID_CAMERA', `Unknown camera mode "${camSpec.mode}".`, `${basePath}.mode`,
                  'Use "auto_frame", "orbit", or "look_at".', i);
              }
              const f = camSpec.fovDeg ?? camSpec.fov_deg;
              if (f !== undefined && (!isFiniteNum(f) || f < 1 || f > 175)) {
                fail('INVALID_CAMERA', 'fovDeg must be in [1, 175].', `${basePath}.fovDeg`, 'Use e.g. 38 or 45.', i);
              }
              if (camSpec.eye !== undefined) parseVec3(camSpec.eye, [0, 0, 0], `${basePath}.eye`);
              if (camSpec.target !== undefined) parseVec3(camSpec.target, [0, 0, 0], `${basePath}.target`);
              if (camSpec.eye && camSpec.target && v3Len(v3Sub(camSpec.target, camSpec.eye)) < EPS) {
                fail('CAMERA_DEGENERATE', 'Camera eye and target cannot be identical.', basePath,
                  'Choose distinct eye and target coordinates.', i);
              }
            } else {
              fail('INVALID_CAMERA', 'Invalid camera op payload.', basePath,
                'Provide preset, mode, or eye/target/fovDeg.', i);
            }
            validated.push({ op: 'camera', spec: camSpec });
            break;
          }
          case 'focus': {
            if (op.id !== undefined && op.id !== null && op.id !== '*' && !shadowEntities.has(op.id)) {
              fail('UNKNOWN_ENTITY', `Cannot focus unknown entity "${op.id}".`, `${basePath}.id`,
                `Existing entities: ${[...shadowEntities.keys()].join(', ') || '(none)'}.`, i);
            }
            const fill = op.fill ?? 0.72;
            const yawDeg = op.yawDeg ?? op.yaw_deg ?? 25;
            const pitchDeg = op.pitchDeg ?? op.pitch_deg ?? 18;
            if (!isFiniteNum(fill) || fill <= 0 || fill >= 1) {
              fail('INVALID_CAMERA', 'focus fill must be in (0, 1).', `${basePath}.fill`, 'Use e.g. 0.72.', i);
            }
            if (!isFiniteNum(yawDeg) || !isFiniteNum(pitchDeg)) {
              fail('INVALID_CAMERA', 'focus angles must be finite.', basePath, 'Pass numeric degrees.', i);
            }
            validated.push({ op: 'focus', id: op.id, opts: { fill, yawDeg, pitchDeg, fovDeg: op.fovDeg ?? op.fov_deg } });
            break;
          }
          case 'light':
          case 'set_light': {
            const raw = op.preset !== undefined ? op.preset : op.light;
            const idx = resolveLight(raw, `${basePath}.preset`);
            validated.push({ op: 'light', idx });
            break;
          }
          case 'environment':
          case 'set_environment': {
            const cfg = op.environment !== undefined ? op.environment : (({ op: _o, ...rest }) => rest)(op);
            normalizeEnvironment(cfg, this._environment, basePath);
            validated.push({ op: 'environment', cfg });
            break;
          }
          case 'add_light':
          case 'addLight': {
            const l = normalizeLight(op.light !== undefined ? op.light : (({ op: _o, ...rest }) => rest)(op), basePath);
            validated.push({ op: 'add_light', light: l });
            break;
          }
          case 'clear_lights':
          case 'clearLights': {
            validated.push({ op: 'clear_lights' });
            break;
          }
          case 'sky':
          case 'set_sky': {
            validated.push({ op: 'sky', mode: op.mode ?? op.sky ?? 'atmospheric', opts: op });
            break;
          }
          case 'fog':
          case 'set_fog': {
            validated.push({ op: 'fog', cfg: op.fog !== undefined ? op.fog : (({ op: _o, ...rest }) => rest)(op) });
            break;
          }
          case 'bloom':
          case 'set_bloom': {
            validated.push({ op: 'bloom', cfg: op.bloom !== undefined ? op.bloom : (({ op: _o, ...rest }) => rest)(op) });
            break;
          }
          case 'tonemap':
          case 'set_tonemap': {
            validated.push({ op: 'tonemap', mode: op.mode ?? op.tonemap ?? 'aces', opts: op });
            break;
          }
          case 'ibl':
          case 'set_ibl': {
            validated.push({ op: 'ibl', preset: op.preset ?? op.ibl ?? 'studio', intensity: op.intensity ?? 1.0 });
            break;
          }
          case 'ssao':
          case 'set_ssao': {
            const cfg = op.ssao !== undefined ? op.ssao : (({ op: _o, ...rest }) => rest)(op);
            validated.push({ op: 'ssao', cfg });
            break;
          }
          case 'dof':
          case 'set_dof': {
            const cfg = op.dof !== undefined ? op.dof : (({ op: _o, ...rest }) => rest)(op);
            validated.push({ op: 'dof', cfg });
            break;
          }
          case 'grade':
          case 'color_grade':
          case 'set_color_grade': {
            const cfg = op.grade !== undefined ? op.grade : (op.colorGrade !== undefined ? op.colorGrade : (({ op: _o, ...rest }) => rest)(op));
            validated.push({ op: 'grade', cfg });
            break;
          }
          case 'fxaa':
          case 'set_fxaa': {
            const val = op.enabled !== undefined ? op.enabled : (op.fxaa !== undefined ? op.fxaa : op.value);
            validated.push({ op: 'fxaa', enabled: Boolean(val) });
            break;
          }
          case 'shadow_softness':
          case 'set_shadow_softness': {
            const val = op.softness ?? op.shadowSoftness ?? op.shadow_softness ?? op.value ?? 0;
            validated.push({ op: 'shadow_softness', softness: val });
            break;
          }
          case 'place_on':
          case 'placeOn': {
            if (!shadowEntities.has(op.id)) {
              fail('UNKNOWN_ENTITY', `Cannot place unknown entity "${op.id}".`, `${basePath}.id`,
                `Existing entities: ${[...shadowEntities.keys()].join(', ') || '(none)'}.`, i);
            }
            if (!shadowEntities.has(op.target)) {
              fail('UNKNOWN_ENTITY', `Cannot place onto unknown target "${op.target}".`, `${basePath}.target`,
                `Existing entities: ${[...shadowEntities.keys()].join(', ') || '(none)'}.`, i);
            }
            validated.push({ op: 'place_on', id: op.id, target: op.target });
            break;
          }
          case 'subdivide': {
            if (!shadowEntities.has(op.id)) fail('UNKNOWN_ENTITY', `Unknown entity "${op.id}".`, `${basePath}.id`, '', i);
            validated.push({ op: 'subdivide', id: op.id, levels: op.levels ?? 1 });
            break;
          }
          case 'simplify': {
            if (!shadowEntities.has(op.id)) fail('UNKNOWN_ENTITY', `Unknown entity "${op.id}".`, `${basePath}.id`, '', i);
            validated.push({ op: 'simplify', id: op.id, ratio: op.ratio ?? 0.5 });
            break;
          }
          case 'smooth': {
            if (!shadowEntities.has(op.id)) fail('UNKNOWN_ENTITY', `Unknown entity "${op.id}".`, `${basePath}.id`, '', i);
            validated.push({ op: 'smooth', id: op.id, iterations: op.iterations ?? op.iters ?? 3, lambda: op.lambda ?? 0.4 });
            break;
          }
          case 'csg': {
            const targetId = String(op.id || '').trim();
            if (!targetId.length) fail('INVALID_ID', 'csg op requires non-empty id.', `${basePath}.id`, '', i);
            if (!shadowEntities.has(op.a)) fail('UNKNOWN_ENTITY', `Unknown CSG operand "${op.a}".`, `${basePath}.a`, '', i);
            if (!shadowEntities.has(op.b)) fail('UNKNOWN_ENTITY', `Unknown CSG operand "${op.b}".`, `${basePath}.b`, '', i);
            if (targetId !== op.a && shadowEntities.has(targetId)) {
              fail('DUPLICATE_ID', `Entity "${targetId}" already exists.`, `${basePath}.id`, '', i);
            }
            if (!shadowEntities.has(targetId)) {
              const src = shadowEntities.get(op.a);
              shadowEntities.set(targetId, { id: targetId, kind: 'primitive', at: [0, 0, 0], rotDeg: [0, 0, 0], scale: [1, 1, 1], lookAt: null, material: src.material ? cloneMaterial(src.material) : null, rig: null, clips: [] });
            }
            validated.push({ op: 'csg', id: targetId, mode: op.mode ?? op.csgOp ?? op.csg_op ?? 'subtract', a: op.a, b: op.b, resolution: op.resolution ?? op.res ?? 36 });
            break;
          }
          case 'settle_physics':
          case 'settlePhysics': {
            validated.push({ op: 'settle_physics', steps: op.steps ?? 60, dt: op.dt ?? 1 / 60 });
            break;
          }
          case 'wireframe': {
            const val = op.enabled !== undefined ? op.enabled : (op.value !== undefined ? op.value : op.wireframe);
            if (typeof val !== 'boolean') {
              fail('INVALID_WIREFRAME', 'wireframe op requires a boolean "enabled" field.', `${basePath}.enabled`,
                'Pass { op: "wireframe", enabled: true }.', i);
            }
            validated.push({ op: 'wireframe', enabled: val });
            break;
          }
          case 'play': {
            const ent = shadowEntities.get(op.id);
            if (!ent) {
              fail('UNKNOWN_ENTITY', `Cannot play clip on unknown entity "${op.id}".`, `${basePath}.id`,
                `Existing entities: ${[...shadowEntities.keys()].join(', ') || '(none)'}.`, i);
            }
            const real = this._byId.get(op.id);
            if (!real || real.kind !== 'glb') {
              fail('NO_CLIPS', `Entity "${op.id}" is not an animated GLB actor.`, `${basePath}.id`,
                'Add an animated GLB via stage.addGlb before calling play.', i);
            }
            this._resolveClip(real, op.clip ?? 0, `${basePath}.clip`);
            validated.push({
              op: 'play',
              id: op.id,
              clip: op.clip ?? 0,
              loop: op.loop ?? true,
              speed: op.speed ?? 1,
              time: op.time ?? 0,
              crossfade: op.crossfade,
            });
            break;
          }
          case 'setBone': {
            const ent = shadowEntities.get(op.id);
            if (!ent) {
              fail('UNKNOWN_ENTITY', `Cannot pose unknown entity "${op.id}".`, `${basePath}.id`,
                `Existing entities: ${[...shadowEntities.keys()].join(', ') || '(none)'}.`, i);
            }
            const real = this._byId.get(op.id);
            if (!real || !real.rig) {
              fail('NO_RIG', `Entity "${op.id}" has no live rig.`, `${basePath}.id`,
                'Load the GLB with { animated: true }.', i);
            }
            if (!op.reset) {
              this._resolveBoneNode(real, op.bone, `${basePath}.bone`);
              for (const k of ['pitchDeg', 'yawDeg', 'rollDeg']) {
                if (op[k] !== undefined && !isFiniteNum(op[k])) {
                  fail('INVALID_ROTATION', `${k} must be finite.`, `${basePath}.${k}`, 'Pass a finite number in degrees.', i);
                }
              }
            }
            validated.push({
              op: 'setBone',
              id: op.id,
              bone: op.bone,
              pitchDeg: op.pitchDeg ?? 0,
              yawDeg: op.yawDeg ?? 0,
              rollDeg: op.rollDeg ?? 0,
              reset: Boolean(op.reset),
            });
            break;
          }
          case 'align_y0':
          case 'alignY0': {
            if (!shadowEntities.has(op.id)) {
              fail('UNKNOWN_ENTITY', `Cannot ground unknown entity "${op.id}".`, `${basePath}.id`,
                `Existing entities: ${[...shadowEntities.keys()].join(', ') || '(none)'}.`, i);
            }
            validated.push({ op: 'align_y0', id: op.id });
            break;
          }
          case 'parent': {
            if (!shadowEntities.has(op.id)) {
              fail('UNKNOWN_ENTITY', `Cannot parent unknown entity "${op.id}".`, `${basePath}.id`, '', i);
            }
            const pid = (op.parent === null || op.parent === undefined || op.parent === '') ? null : String(op.parent);
            if (pid !== null && !shadowEntities.has(pid)) {
              fail('UNKNOWN_ENTITY', `Unknown parent entity "${pid}".`, `${basePath}.parent`, '', i);
            }
            validated.push({ op: 'parent', id: op.id, parent: pid });
            break;
          }
          case 'unparent': {
            if (!shadowEntities.has(op.id)) {
              fail('UNKNOWN_ENTITY', `Cannot unparent unknown entity "${op.id}".`, `${basePath}.id`, '', i);
            }
            validated.push({ op: 'parent', id: op.id, parent: null });
            break;
          }
          case 'visible':
          case 'set_visible':
          case 'setVisible': {
            if (!shadowEntities.has(op.id)) {
              fail('UNKNOWN_ENTITY', `Cannot toggle visibility of unknown entity "${op.id}".`, `${basePath}.id`, '', i);
            }
            validated.push({ op: 'visible', id: op.id, visible: Boolean(op.visible ?? op.value ?? true) });
            break;
          }
          case 'clip_planes':
          case 'set_clip_planes':
          case 'clipPlanes': {
            const planes = normalizeClipPlanes(op.planes ?? [], `${basePath}.planes`);
            validated.push({ op: 'clip_planes', planes });
            break;
          }
          case 'hdr_studio':
          case 'hdrStudio': {
            validated.push({ op: 'hdr_studio', intensity: op.intensity ?? 1.0, rotation: op.rotation ?? op.rot ?? 0.0 });
            break;
          }
          case 'shadow_size':
          case 'set_shadow_size':
          case 'shadowSize': {
            const size = op.size ?? op.shadow_map_size ?? op.shadowMapSize ?? 1024;
            if (size !== 512 && size !== 1024 && size !== 2048) {
              fail('INVALID_ENVIRONMENT', 'shadow_size must be 512, 1024, or 2048.', `${basePath}.size`, '', i);
            }
            validated.push({ op: 'shadow_size', size });
            break;
          }
          case 'spot_shadow':
          case 'set_spot_shadow':
          case 'spotShadow': {
            validated.push({ op: 'spot_shadow', index: op.index ?? op.spot_shadow_index ?? null });
            break;
          }
          case 'area_light':
          case 'add_area_light':
          case 'areaLight':
          case 'addAreaLight': {
            validated.push({ op: 'area_light', opts: op });
            break;
          }
          case 'shadow_cascades':
          case 'set_shadow_cascades':
          case 'shadowCascades': {
            validated.push({ op: 'shadow_cascades', count: op.count ?? op.cascades ?? op.value ?? op.shadow_cascades ?? 3 });
            break;
          }
          case 'point_shadow':
          case 'set_point_shadow':
          case 'pointShadow': {
            validated.push({ op: 'point_shadow', index: op.index ?? op.point_shadow_index ?? null });
            break;
          }
          case 'ssr':
          case 'set_ssr':
          case 'setSsr': {
            validated.push({ op: 'ssr', intensity: op.intensity ?? 0.6, maxSteps: op.maxSteps ?? op.max_steps });
            break;
          }
          case 'oit':
          case 'set_oit':
          case 'setOit': {
            validated.push({ op: 'oit', enabled: Boolean(op.enabled ?? op.value ?? true) });
            break;
          }
          case 'bloom_mips':
          case 'bloom_mip_levels':
          case 'set_bloom_mips':
          case 'bloomMips':
          case 'setBloomMips': {
            validated.push({ op: 'bloom_mip_levels', levels: op.levels ?? op.mips ?? op.value ?? 3 });
            break;
          }
          case 'custom_shader':
          case 'set_custom_shader':
          case 'setCustomShader': {
            validated.push({ op: 'set_custom_shader', slot: op.slot ?? 0, graph: op.graph ?? op.shader ?? op.json });
            break;
          }
          case 'clear_custom_shader':
          case 'clearCustomShader': {
            validated.push({ op: 'clear_custom_shader', slot: op.slot ?? 0 });
            break;
          }
          case 'post_shader':
          case 'set_post_shader':
          case 'setPostShader': {
            validated.push({ op: 'set_post_shader', graph: op.graph ?? op.shader ?? op.json ?? null });
            break;
          }
          case 'decal':
          case 'project_decal':
          case 'projectDecal': {
            if (!op.id || typeof op.id !== 'string') {
              fail('INVALID_OP', 'decal op requires a non-empty id.', `${basePath}.id`, '', i);
            }
            if (!shadowEntities.has(op.target)) {
              fail('UNKNOWN_ENTITY', `Cannot project decal onto unknown entity "${op.target}".`, `${basePath}.target`, '', i);
            }
            shadowEntities.set(op.id, { kind: 'primitive', id: op.id });
            validated.push({ op: 'decal', id: op.id, target: op.target, opts: op });
            break;
          }
          case 'text3d':
          case 'spawn_text3d':
          case 'spawnText3d': {
            if (!op.id || typeof op.id !== 'string') {
              fail('INVALID_OP', 'text3d op requires a non-empty id.', `${basePath}.id`, '', i);
            }
            shadowEntities.set(op.id, { kind: 'primitive', id: op.id });
            validated.push({ op: 'text3d', id: op.id, text: op.text, opts: op });
            break;
          }
          case 'lod':
          case 'set_lod':
          case 'setLod': {
            if (!shadowEntities.has(op.id)) {
              fail('UNKNOWN_ENTITY', `Cannot set LOD on unknown entity "${op.id}".`, `${basePath}.id`, '', i);
            }
            const levels = this._normalizeLodLevels(op.levels ?? [], `${basePath}.levels`);
            validated.push({ op: 'lod', id: op.id, levels });
            break;
          }
          case 'snap_to':
          case 'snapTo': {
            if (!shadowEntities.has(op.id)) {
              fail('UNKNOWN_ENTITY', `Cannot snap unknown entity "${op.id}".`, `${basePath}.id`,
                `Existing entities: ${[...shadowEntities.keys()].join(', ') || '(none)'}.`, i);
            }
            if (!shadowEntities.has(op.target)) {
              fail('UNKNOWN_ENTITY', `Cannot snap to unknown target "${op.target}".`, `${basePath}.target`,
                `Existing entities: ${[...shadowEntities.keys()].join(', ') || '(none)'}.`, i);
            }
            const side = String(op.side ?? 'top').toLowerCase();
            if (!['top', 'bottom', 'left', 'right', 'front', 'back'].includes(side)) {
              fail('INVALID_SIDE', `Unknown snap side "${op.side}".`, `${basePath}.side`,
                'Use "top", "bottom", "left", "right", "front", or "back".', i);
            }
            validated.push({ op: 'snap_to', id: op.id, target: op.target, side });
            break;
          }
          case 'remove': {
            if (!shadowEntities.has(op.id)) {
              fail('UNKNOWN_ENTITY', `Cannot remove unknown entity "${op.id}".`, `${basePath}.id`,
                `Existing entities: ${[...shadowEntities.keys()].join(', ') || '(none)'}.`, i);
            }
            shadowEntities.delete(op.id);
            validated.push({ op: 'remove', id: op.id });
            break;
          }
          default:
            fail(
              'UNKNOWN_OP',
              `Unknown operation "${String(kind)}".`,
              `${basePath}.op`,
              'Valid ops: spawn, move, material, camera, focus, light, wireframe, play, setBone, align_y0, snap_to, remove.',
              i,
            );
        }
      } catch (err) {
        if (err instanceof StageError) {
          if (err.index === -1) err.index = i;
          return { ok: false, error: err.toJSON() };
        }
        return {
          ok: false,
          error: {
            code: 'VALIDATION_ERROR',
            index: i,
            path: basePath,
            message: err?.message || String(err),
            hint: 'Inspect the failing op fields and retry.',
          },
        };
      }
    }

    // 2. Snapshot live state so even a GPU/WASM error rolls back cleanly.
    const snapshot = this._takeSnapshot();
    let needsTopologyRebuild = false;
    let needsTransformSync = false;
    const materialUpdates = new Set();
    const removedEnts = [];

    try {
      for (const act of validated) {
        switch (act.op) {
          case 'spawn_prim': {
            this._addPrimitiveInternal(act, false);
            needsTopologyRebuild = true;
            break;
          }
          case 'spawn_glb': {
            this._registerGlbBytes(act.bytes, act, false);
            needsTopologyRebuild = true;
            break;
          }
          case 'move': {
            const ent = this._byId.get(act.id);
            ent.at = act.at;
            ent.rotDeg = act.rotDeg;
            ent.scale = act.scale;
            ent.lookAt = act.lookAt;
            ent.localMatrix = composeTRS(act.at, act.rotDeg, act.scale, act.lookAt);
            needsTransformSync = true;
            break;
          }
          case 'material': {
            const ent = this._byId.get(act.id);
            const prevTex = ent.material?.texture || null;
            const nextTex = act.material?.texture || null;
            if (prevTex !== nextTex || (nextTex && (
              ent.material?.texture_scale !== act.material.texture_scale ||
              ent.material?.texture_size !== act.material.texture_size ||
              ent.material?.texture_seed !== act.material.texture_seed
            ))) {
              needsTopologyRebuild = true;
            }
            ent.material = act.material;
            materialUpdates.add(ent);
            break;
          }
          case 'camera':
            this.camera(act.spec);
            break;
          case 'focus':
            this.focus(act.id, act.opts);
            break;
          case 'light':
            this._light = act.idx;
            break;
          case 'environment':
            this.setEnvironment(act.cfg);
            break;
          case 'add_light':
            this.addLight(act.light);
            break;
          case 'clear_lights':
            this.clearLights();
            break;
          case 'sky':
            this.setSky(act.mode, act.opts);
            break;
          case 'fog':
            this.setFog(act.cfg);
            break;
          case 'bloom':
            this.setBloom(act.cfg);
            break;
          case 'tonemap':
            this.setTonemap(act.mode, act.opts);
            break;
          case 'ibl':
            this.setIbl(act.preset, act.intensity);
            break;
          case 'ssao':
            this.setSsao(act.cfg);
            break;
          case 'dof':
            this.setDof(act.cfg);
            break;
          case 'grade':
            this.setColorGrade(act.cfg);
            break;
          case 'fxaa':
            this.setFxaa(act.enabled);
            break;
          case 'shadow_softness':
            this.setShadowSoftness(act.softness);
            break;
          case 'place_on':
            this.placeOn(act.id, act.target, { syncGpu: false });
            needsTransformSync = true;
            break;
          case 'subdivide':
            this.subdivide(act.id, act.levels, { syncGpu: false });
            needsTopologyRebuild = true;
            break;
          case 'simplify':
            this.simplify(act.id, act.ratio, { syncGpu: false });
            needsTopologyRebuild = true;
            break;
          case 'smooth':
            this.smooth(act.id, act.iterations, act.lambda, { syncGpu: false });
            needsTopologyRebuild = true;
            break;
          case 'csg':
            this.csg(act.id, act.mode, act.a, act.b, act.resolution, { syncGpu: false });
            needsTopologyRebuild = true;
            break;
          case 'settle_physics':
            this.settlePhysics(act.steps, act.dt, { syncGpu: false });
            needsTransformSync = true;
            break;
          case 'wireframe':
            this._wireframe = act.enabled;
            break;
          case 'play': {
            const ent = this._byId.get(act.id);
            if (isFiniteNum(act.crossfade) && act.crossfade > 0) {
              this._crossfadeActor(ent, act.clip, act.crossfade, { loop: act.loop, speed: act.speed });
            } else {
              this._playActor(ent, act.clip, { loop: act.loop, speed: act.speed, time: act.time });
            }
            break;
          }
          case 'setBone': {
            const ent = this._byId.get(act.id);
            if (act.reset) this._resetActorPose(ent);
            else this._setActorBone(ent, act.bone, act);
            break;
          }
          case 'align_y0':
            this.alignY0(act.id, { syncGpu: false });
            needsTransformSync = true;
            break;
          case 'parent':
            if (act.parent === null) this.unparent(act.id);
            else this.parent(act.id, act.parent);
            needsTransformSync = true;
            break;
          case 'visible':
            this._byId.get(act.id).visible = act.visible;
            needsTopologyRebuild = true;
            break;
          case 'clip_planes':
            this.setClipPlanes(act.planes);
            break;
          case 'hdr_studio':
            this.setStudioHdr(act.intensity, act.rotation);
            break;
          case 'shadow_size':
            this.setShadowMapSize(act.size);
            break;
          case 'spot_shadow':
            this.setSpotShadow(act.index);
            break;
          case 'area_light':
            this.addAreaLight(act.opts);
            break;
          case 'shadow_cascades':
            this.setShadowCascades(act.count);
            break;
          case 'point_shadow':
            this.setPointShadow(act.index);
            break;
          case 'ssr':
            this.setSsr(act.intensity, act.maxSteps);
            break;
          case 'oit':
            this.setOit(act.enabled);
            break;
          case 'bloom_mip_levels':
            this.setBloomMips(act.levels);
            break;
          case 'set_custom_shader':
            this.setCustomShader(act.slot, act.graph);
            break;
          case 'clear_custom_shader':
            this.clearCustomShader(act.slot);
            break;
          case 'set_post_shader':
            this.setPostShader(act.graph);
            break;
          case 'decal':
            this.projectDecal(act.id, act.target, act.opts);
            needsTopologyRebuild = true;
            break;
          case 'text3d':
            this.spawnText3d(act.id, act.text, act.opts);
            needsTopologyRebuild = true;
            break;
          case 'lod':
            this.setLod(act.id, act.levels);
            needsTopologyRebuild = true;
            break;
          case 'snap_to':
            this.snapTo(act.id, act.target, act.side, { syncGpu: false });
            needsTransformSync = true;
            break;
          case 'remove': {
            const ent = this._byId.get(act.id);
            removedEnts.push(ent);
            this._byId.delete(act.id);
            this._entities = this._entities.filter(e => e.id !== act.id);
            needsTopologyRebuild = true;
            break;
          }
        }
      }

      if (needsTopologyRebuild) {
        this._rebuildGpu();
      } else {
        if (needsTransformSync && this._hasContent) {
          this._syncTransformsToGpu();
        }
        const supportsPhysical = typeof this.viewer?.setMaterialPhysical === 'function';
        for (const ent of materialUpdates) {
          if (ent.materialIndex >= 0 && this._hasContent) {
            this.viewer.setMaterial(ent.materialIndex, JSON.stringify(serializeMaterialForWasm(ent.material, supportsPhysical, ent._procTexRefs || null)));
          }
        }
      }

      for (const ent of removedEnts) this._freeEntityClips(ent);
      if (render && this._hasContent) this.render();
      return { ok: true, applied: validated.length, report: this.inspect() };
    } catch (err) {
      this._restoreSnapshot(snapshot);
      return {
        ok: false,
        error: {
          code: err instanceof StageError ? err.code : 'COMMIT_FAILED',
          index: err instanceof StageError ? err.index : -1,
          path: err instanceof StageError ? err.path : '$',
          message: err?.message || String(err),
          hint: err instanceof StageError ? err.hint : 'State was rolled back cleanly.',
        },
      };
    }
  }

  _takeSnapshot() {
    return {
      light: this._light,
      wireframe: this._wireframe,
      environment: cloneEnvironment(this._environment),
      envDirty: this._envDirty,
      camera: {
        ...this._camera,
        eye: [...this._camera.eye],
        target: [...this._camera.target],
      },
      entities: this._entities.map(ent => ({
        ref: ent,
        at: [...ent.at],
        rotDeg: [...ent.rotDeg],
        scale: [...ent.scale],
        lookAt: ent.lookAt ? [...ent.lookAt] : null,
        localMatrix: new Float32Array(ent.localMatrix || ent.matrix),
        matrix: new Float32Array(ent.matrix),
        parent: ent.parent ?? null,
        visible: ent.visible !== false,
        lodLevels: (ent.lodLevels || []).map(l => [...l]),
        _activeLodRatio: ent._activeLodRatio ?? 1,
        material: ent.material ? cloneMaterial(ent.material) : null,
        mesh: ent.mesh || null,
        localMin: [...ent.localMin],
        localMax: [...ent.localMax],
        triangles: ent.triangles,
        pose: ent.pose ? new Float32Array(ent.pose) : null,
        morphWeights: ent.morphWeights ? new Float32Array(ent.morphWeights) : null,
        playback: ent.playback ? { ...ent.playback, blend: ent.playback.blend ? { ...ent.playback.blend } : null } : null,
      })),
    };
  }

  _isEntityInCas(ent) {
    for (const rec of this._cas.values()) {
      if (rec.snapshot.entities.some(s => s.ref === ent)) return true;
    }
    return false;
  }

  _restoreSnapshot(snap, { freeRemoved = true } = {}) {
    this._light = snap.light;
    this._wireframe = snap.wireframe;
    if (snap.environment) {
      this._environment = cloneEnvironment(snap.environment);
      this._envDirty = Boolean(snap.envDirty);
    }
    this._camera = {
      ...snap.camera,
      eye: [...snap.camera.eye],
      target: [...snap.camera.target],
    };
    const kept = new Set(snap.entities.map(s => s.ref));
    if (freeRemoved) {
      for (const ent of this._entities) {
        if (!kept.has(ent) && !this._isEntityInCas(ent)) this._freeEntityClips(ent);
      }
    }
    this._entities = [];
    this._byId.clear();
    for (const s of snap.entities) {
      const ent = s.ref;
      ent.at = [...s.at];
      ent.rotDeg = [...s.rotDeg];
      ent.scale = [...s.scale];
      ent.lookAt = s.lookAt ? [...s.lookAt] : null;
      ent.localMatrix = new Float32Array(s.localMatrix || s.matrix);
      ent.matrix = new Float32Array(s.matrix);
      ent.parent = s.parent ?? null;
      ent.visible = s.visible !== false;
      ent.lodLevels = (s.lodLevels || []).map(l => [...l]);
      ent._activeLodRatio = s._activeLodRatio ?? 1;
      ent.material = s.material ? cloneMaterial(s.material) : null;
      if (s.mesh) ent.mesh = s.mesh;
      ent.localMin = [...s.localMin];
      ent.localMax = [...s.localMax];
      ent.triangles = s.triangles;
      if (ent.pose && s.pose) ent.pose.set(s.pose);
      ent.morphWeights = s.morphWeights ? new Float32Array(s.morphWeights) : null;
      ent.playback = s.playback ? { ...s.playback, blend: s.playback.blend ? { ...s.playback.blend } : null } : null;
      this._entities.push(ent);
      this._byId.set(ent.id, ent);
    }
    this._rebuildGpu();
  }

  // -------------------------------------------------------------------------
  // Content-Addressed Revisions (CAS commit / revert / history / diff)
  // -------------------------------------------------------------------------

  _serializeCanonicalState() {
    const payload = {
      light: this._light,
      wireframe: this._wireframe,
      environment: isLegacyDefaultEnvironment(this._environment) ? null : this._environment,
      camera: {
        eye: this._camera.eye.map(round4),
        target: this._camera.target.map(round4),
        fovDeg: round4(this._camera.fovDeg),
      },
      entities: this._entities.map(e => ({
        id: e.id,
        kind: e.kind,
        shape: e.shape || null,
        meshKey: e.mesh?.key || null,
        at: e.at.map(round4),
        rotDeg: e.rotDeg.map(round4),
        scale: e.scale.map(round4),
        lookAt: e.lookAt ? e.lookAt.map(round4) : null,
        parent: e.parent ?? null,
        visible: e.visible !== false,
        material: e.material,
        pose: e.pose ? Array.from(e.pose, round4) : null,
      })),
    };
    const json = JSON.stringify(payload);
    return { payload, json, bytes: new TextEncoder().encode(json) };
  }

  commit(label = 'checkpoint') {
    this._assertAlive();
    const { payload, bytes } = this._serializeCanonicalState();
    const rev = sha256Hex(bytes).slice(0, 16);
    const revision = {
      rev,
      parent: this._headRev,
      label: String(label),
      bytes: bytes.byteLength,
      entityCount: this._entities.length,
    };
    if (!this._cas.has(rev)) {
      this._cas.set(rev, { snapshot: this._takeSnapshot(), payload, revision });
    }
    this._headRev = rev;
    this._revLog.push(revision);
    return { ...revision };
  }

  revert(rev, { render = true } = {}) {
    this._assertAlive();
    const rec = this._cas.get(String(rev));
    if (!rec) {
      fail('UNKNOWN_REVISION', `Revision "${rev}" not found in history.`, 'revert.rev',
        `Available revisions: ${this._revLog.map(r => r.rev).join(', ') || '(none)'}.`);
    }
    const t0 = typeof performance !== 'undefined' ? performance.now() : Date.now();
    this._restoreSnapshot(rec.snapshot, { freeRemoved: false });
    this._headRev = rec.revision.rev;
    if (render && this._hasContent) this.render();
    const elapsedMs = round4((typeof performance !== 'undefined' ? performance.now() : Date.now()) - t0);
    return { ok: true, rev: rec.revision.rev, restored: true, elapsedMs };
  }

  history() {
    this._assertAlive();
    return this._revLog.map(r => ({ ...r, current: r.rev === this._headRev }));
  }

  diff(revA, revB) {
    this._assertAlive();
    const a = this._cas.get(String(revA));
    const b = this._cas.get(String(revB));
    if (!a) fail('UNKNOWN_REVISION', `Revision "${revA}" not found.`, 'diff.revA', 'Use stage.history() to list revisions.');
    if (!b) fail('UNKNOWN_REVISION', `Revision "${revB}" not found.`, 'diff.revB', 'Use stage.history() to list revisions.');
    const mapA = new Map(a.payload.entities.map(e => [e.id, e]));
    const mapB = new Map(b.payload.entities.map(e => [e.id, e]));
    const added = [], removed = [], moved = [], materialChanged = [];
    for (const [id, eb] of mapB) {
      const ea = mapA.get(id);
      if (!ea) { added.push(id); continue; }
      if (JSON.stringify([ea.at, ea.rotDeg, ea.scale, ea.lookAt]) !== JSON.stringify([eb.at, eb.rotDeg, eb.scale, eb.lookAt])) {
        moved.push(id);
      }
      if (JSON.stringify(ea.material) !== JSON.stringify(eb.material)) materialChanged.push(id);
    }
    for (const id of mapA.keys()) {
      if (!mapB.has(id)) removed.push(id);
    }
    return {
      from: revA,
      to: revB,
      added,
      removed,
      moved,
      materialChanged,
      cameraChanged: JSON.stringify(a.payload.camera) !== JSON.stringify(b.payload.camera),
      lightChanged: a.payload.light !== b.payload.light,
    };
  }

  // -------------------------------------------------------------------------
  // Komyo-Pipe DSL Evaluator (transactional, atomic rollback on error)
  // -------------------------------------------------------------------------

  eval(pipeScript, { render = true, commit = false, strict = false, focusEntity = null } = {}) {
    this._assertAlive();
    if (typeof pipeScript !== 'string') {
      return {
        ok: false,
        error: {
          code: 'INVALID_SCRIPT',
          line: 1,
          col: 1,
          path: '$',
          message: 'eval(pipeScript) requires a Komyo-Pipe DSL string.',
          hint: 'Pass e.g. \'hero = box(1, 2, 1) | mat("brushed_titanium") | align_y0()\'.',
        },
      };
    }

    let statements;
    try {
      statements = parsePipe(pipeScript);
    } catch (err) {
      const m = /^line:(\d+)(?::(\d+))?/.exec(err instanceof StageError ? err.path : '');
      return {
        ok: false,
        error: {
          code: err instanceof StageError ? err.code : 'PIPE_SYNTAX',
          line: m ? Number(m[1]) : 1,
          col: m && m[2] ? Number(m[2]) : 1,
          path: err instanceof StageError ? err.path : '$',
          message: err?.message || String(err),
          hint: err instanceof StageError ? err.hint : 'Check Komyo-Pipe syntax.',
        },
      };
    }

    const snapshot = this._takeSnapshot();
    const entitiesCreated = [];
    const warnings = [];
    const topology = [];
    let assertionsPassed = 0;
    let lighting = null;
    let cameraFramed = false;
    let framedTarget = null;
    let gpuSynced = false;

    const evalArgVal = (node, loc) => {
      if (!node) return undefined;
      if (node.kind === 'lit') return node.value;
      if (node.kind === 'ref') return node.name;
      if (node.kind === 'tuple') return node.items.map(it => evalArgVal(it, loc));
      fail('PIPE_EXPR', `Unsupported expression in argument at line ${loc.line}:${loc.col}.`, `line:${loc.line}:${loc.col}`,
        'Use literals, tuples, or entity identifiers.');
    };

    const getPos = (call, idx, fallback) => (idx < call.args.length ? evalArgVal(call.args[idx], call) : fallback);
    const getKw = (call, keys, fallback) => {
      for (const k of (Array.isArray(keys) ? keys : [keys])) {
        if (Object.hasOwn(call.kwargs, k)) return evalArgVal(call.kwargs[k], call);
      }
      return fallback;
    };

    const ensureSynced = () => {
      if (!gpuSynced) {
        this._rebuildGpu();
        gpuSynced = true;
      }
    };

    const evalPredicate = (node, reportMap) => {
      if (node.kind === 'lit') return node.value;
      if (node.kind === 'ref') return node.name;
      if (node.kind === 'cmp') {
        const l = evalPredicate(node.left, reportMap);
        const r = evalPredicate(node.right, reportMap);
        switch (node.op) {
          case '==': return l === r;
          case '!=': return l !== r;
          case '>=': return l >= r;
          case '<=': return l <= r;
          case '>': return l > r;
          case '<': return l < r;
          default: fail('PIPE_ASSERT', `Unsupported operator "${node.op}".`, `line:${node.line}:${node.col}`);
        }
      }
      if (node.kind === 'call') {
        const targetId = getPos(node, 0, getKw(node, ['id', 'target'], null));
        const rep = targetId ? reportMap.get(targetId) : null;
        if (!rep && ['in_view', 'clipped', 'coverage', 'grounded', 'watertight'].includes(node.name)) {
          fail('UNKNOWN_ENTITY', `Assertion "${node.name}(${targetId})" references unknown entity.`, `line:${node.line}:${node.col}`,
            `Existing entities: ${this._entities.map(e => e.id).join(', ') || '(none)'}.`);
        }
        switch (node.name) {
          case 'in_view': return rep.inView;
          case 'clipped': return rep.clipped;
          case 'coverage': return round4(rep.coveragePct / 100);
          case 'grounded': return Math.abs(rep.worldMin[1]) <= 0.02;
          case 'watertight': return this.checkManifold(targetId).watertight;
          case 'raycast_hits': {
            const origin = getKw(node, 'origin', getPos(node, 0, null));
            const dir = getKw(node, 'dir', getPos(node, 1, null));
            const expectedEntity = getKw(node, ['entity', 'id', 'target'], getPos(node, 2, null));
            const hit = this.raycast(origin, dir);
            if (!hit) return false;
            return expectedEntity ? hit.entity === expectedEntity : true;
          }
          default:
            fail('PIPE_ASSERT', `Unknown assertion predicate "${node.name}".`, `line:${node.line}:${node.col}`,
              'Use in_view(id), clipped(id), coverage(id), grounded(id), watertight(id), or raycast_hits(origin, dir, id).');
        }
      }
      fail('PIPE_ASSERT', 'Invalid assertion expression.', `line:${node.line}:${node.col}`);
    };

    try {
      for (const stmt of statements) {
        let currentId = null;
        let currentIds = [];

        for (let stepIdx = 0; stepIdx < stmt.pipeline.length; stepIdx++) {
          const call = stmt.pipeline[stepIdx];
          const v = call.name;
          const vLower = v.toLowerCase();
          const locPath = `line:${call.line}:${call.col}`;

          if (SHAPE_TYPES.has(vLower)) {
            const id = stmt.binding || this._nextId(vLower);
            let shape;
            switch (vLower) {
              case 'box': {
                const w = getKw(call, ['w', 'width'], getPos(call, 0, 1));
                const h = getKw(call, ['h', 'height'], getPos(call, 1, w));
                const d = getKw(call, ['d', 'depth'], getPos(call, 2, w));
                shape = { type: 'box', size: [w, h, d] };
                break;
              }
              case 'sphere':
                shape = {
                  type: 'sphere',
                  radius: getKw(call, ['r', 'radius'], getPos(call, 0, 0.5)),
                  segments: getKw(call, 'segments', getPos(call, 1, 24)),
                  rings: getKw(call, 'rings', getPos(call, 2, 16)),
                };
                break;
              case 'cylinder': {
                const r = getKw(call, ['r', 'radius'], getPos(call, 0, 0.5));
                shape = {
                  type: 'cylinder',
                  radiusTop: getKw(call, ['radius_top', 'radiusTop'], r),
                  radiusBottom: getKw(call, ['radius_bottom', 'radiusBottom'], r),
                  height: getKw(call, ['h', 'height'], getPos(call, 1, 1)),
                  segments: getKw(call, 'segments', getPos(call, 2, 24)),
                };
                break;
              }
              case 'capsule':
                shape = {
                  type: 'capsule',
                  radius: getKw(call, ['r', 'radius'], getPos(call, 0, 0.35)),
                  height: getKw(call, ['h', 'height'], getPos(call, 1, 1.6)),
                  segments: getKw(call, 'segments', getPos(call, 2, 24)),
                };
                break;
              case 'cone':
                shape = {
                  type: 'cone',
                  radius: getKw(call, ['r', 'radius'], getPos(call, 0, 0.5)),
                  height: getKw(call, ['h', 'height'], getPos(call, 1, 1)),
                  segments: getKw(call, 'segments', getPos(call, 2, 24)),
                };
                break;
              case 'torus':
                shape = {
                  type: 'torus',
                  majorRadius: getKw(call, ['major', 'major_radius', 'majorRadius'], getPos(call, 0, 0.5)),
                  minorRadius: getKw(call, ['minor', 'minor_radius', 'minorRadius'], getPos(call, 1, 0.18)),
                  majorSegments: getKw(call, ['major_segments', 'majorSegments'], getPos(call, 2, 28)),
                  minorSegments: getKw(call, ['minor_segments', 'minorSegments'], getPos(call, 3, 16)),
                };
                break;
              case 'plane': {
                const w = getKw(call, ['w', 'width'], getPos(call, 0, 4));
                const d = getKw(call, ['d', 'depth'], getPos(call, 1, w));
                shape = { type: 'plane', width: w, depth: d };
                break;
              }
              case 'grid':
                shape = {
                  type: 'grid',
                  size: getKw(call, 'size', getPos(call, 0, 4)),
                  divisions: getKw(call, ['divs', 'divisions'], getPos(call, 1, 4)),
                };
                break;
              case 'ring':
                shape = {
                  type: 'ring',
                  innerRadius: getKw(call, ['inner', 'inner_radius', 'innerRadius'], getPos(call, 0, 0.3)),
                  outerRadius: getKw(call, ['outer', 'outer_radius', 'outerRadius'], getPos(call, 1, 0.6)),
                  segments: getKw(call, 'segments', getPos(call, 2, 32)),
                };
                break;
              case 'octahedron':
                shape = { type: 'octahedron', radius: getKw(call, ['r', 'radius'], getPos(call, 0, 0.5)) };
                break;
              case 'icosahedron':
                shape = { type: 'icosahedron', radius: getKw(call, ['r', 'radius'], getPos(call, 0, 0.5)) };
                break;
              case 'rounded_box':
              case 'roundedbox': {
                const w = getKw(call, ['w', 'width'], getPos(call, 0, 1));
                const h = getKw(call, ['h', 'height'], getPos(call, 1, w));
                const d = getKw(call, ['d', 'depth'], getPos(call, 2, w));
                const r = getKw(call, ['r', 'radius'], getPos(call, 3, 0.1));
                const segments = getKw(call, ['segments', 'segs'], getPos(call, 4, 4));
                shape = { type: 'roundedBox', size: [w, h, d], radius: r, segments };
                break;
              }
              case 'torus_knot':
              case 'torusknot':
                shape = {
                  type: 'torusKnot',
                  p: getKw(call, 'p', getPos(call, 0, 2)),
                  q: getKw(call, 'q', getPos(call, 1, 3)),
                  radius: getKw(call, ['r', 'radius'], getPos(call, 2, 0.8)),
                  tube: getKw(call, ['tube', 'minor'], getPos(call, 3, 0.2)),
                  tubularSegments: getKw(call, ['tubular_segments', 'tubularSegments', 'segments'], getPos(call, 4, 96)),
                  radialSegments: getKw(call, ['radial_segments', 'radialSegments'], getPos(call, 5, 16)),
                };
                break;
              case 'tube':
                shape = {
                  type: 'tube',
                  points: getKw(call, ['pts', 'points'], getPos(call, 0, undefined)),
                  radius: getKw(call, ['r', 'radius'], getPos(call, 1, 0.1)),
                  closed: getKw(call, 'closed', getPos(call, 2, false)),
                  tubularSegments: getKw(call, ['tubular_segments', 'tubularSegments', 'segments'], 48),
                  radialSegments: getKw(call, ['radial_segments', 'radialSegments'], 12),
                };
                break;
              case 'lathe':
                shape = {
                  type: 'lathe',
                  points: getKw(call, ['pts', 'points', 'profile'], getPos(call, 0, undefined)),
                  segments: getKw(call, ['segs', 'segments'], getPos(call, 1, 32)),
                };
                break;
              case 'extrude':
                shape = {
                  type: 'extrude',
                  points: getKw(call, ['pts', 'points', 'polygon'], getPos(call, 0, undefined)),
                  depth: getKw(call, 'depth', getPos(call, 1, 0.4)),
                  bevel: getKw(call, ['bevel', 'bevel_size', 'bevelSize'], getPos(call, 2, 0.05)),
                  bevelSegments: getKw(call, ['bevel_segments', 'bevelSegments'], getPos(call, 3, 2)),
                };
                break;
              case 'terrain':
                shape = {
                  type: 'terrain',
                  size: getKw(call, 'size', getPos(call, 0, 20)),
                  divisions: getKw(call, ['divs', 'divisions'], getPos(call, 1, 64)),
                  height: getKw(call, ['height', 'height_scale', 'heightScale'], getPos(call, 2, 3.0)),
                  seed: getKw(call, 'seed', getPos(call, 3, 1)),
                  octaves: getKw(call, 'octaves', getPos(call, 4, 5)),
                };
                break;
            }
            if (this._byId.has(id)) {
              const old = this._byId.get(id);
              this._byId.delete(id);
              this._entities = this._entities.filter(e => e !== old);
            }
            this._addPrimitiveInternal({ id, shape }, false, locPath);
            currentId = id;
            currentIds = [id];
            entitiesCreated.push(id);
            gpuSynced = false;
            continue;
          }

          if (vLower === 'text3d' || vLower === 'text_3d') {
            const id = stmt.binding || this._nextId('text3d');
            const text = getKw(call, 'text', getPos(call, 0, 'KOMYO'));
            const height = getKw(call, ['height', 'h'], getPos(call, 1, 1.0));
            const depth = getKw(call, ['depth', 'd'], getPos(call, 2, 0.2));
            const bevel = getKw(call, 'bevel', getPos(call, 3, 0.02));
            this.spawnText3d(id, text, { height, depth, bevel, syncGpu: false });
            currentId = id;
            currentIds = [id];
            entitiesCreated.push(id);
            gpuSynced = false;
            continue;
          }

          if (vLower === 'decal') {
            const id = stmt.binding || this._nextId('decal');
            const targetId = getKw(call, ['target', 'on'], getPos(call, 0, null));
            const at = getKw(call, ['pos', 'at', 'center'], getPos(call, 1, [0, 0, 0]));
            const normal = getKw(call, ['normal', 'n'], getPos(call, 2, [0, 0, 1]));
            const size = getKw(call, 'size', getPos(call, 3, [1, 1, 0.5]));
            const up = getKw(call, 'up', [0, 1, 0]);
            const offset = getKw(call, 'offset', 0.004);
            this.projectDecal(id, targetId, { at, normal, up, size, offset, syncGpu: false });
            currentId = id;
            currentIds = [id];
            entitiesCreated.push(id);
            gpuSynced = false;
            continue;
          }

          if (v === 'clone') {
            const srcId = getPos(call, 0, getKw(call, ['src', 'target', 'id'], null));
            const src = this._byId.get(srcId);
            if (!src) {
              fail('UNKNOWN_ENTITY', `clone("${srcId}") references unknown entity.`, locPath,
                `Existing entities: ${this._entities.map(e => e.id).join(', ') || '(none)'}.`);
            }
            const id = stmt.binding || this._nextId(`${srcId}_copy`);
            if (src.kind === 'primitive') {
              this._addPrimitiveInternal({
                id,
                shape: src.shape,
                at: [...src.at],
                rotDeg: [...src.rotDeg],
                scale: [...src.scale],
                lookAt: src.lookAt ? [...src.lookAt] : null,
                material: src.material,
              }, false, locPath);
              const cloned = this._byId.get(id);
              cloned.mesh = src.mesh;
              cloned.localMin = [...src.localMin];
              cloned.localMax = [...src.localMax];
              cloned.triangles = src.triangles;
            } else {
              this._registerGlbBytes(src.bytes, {
                id,
                at: [...src.at],
                rotDeg: [...src.rotDeg],
                scale: [...src.scale],
                animated: src.animated,
                clips: false,
              }, false, locPath);
            }
            currentId = id;
            currentIds = [id];
            entitiesCreated.push(id);
            gpuSynced = false;
            continue;
          }

          if (v === 'array') {
            if (!currentId) fail('PIPE_CHAIN', 'array() must follow an entity expression.', locPath, 'Use e.g. row = box(1,1,1) | array(3,1,1, step=(1.5,0,0)).');
            const nx = Math.max(1, Math.floor(getKw(call, 'nx', getPos(call, 0, 1))));
            const ny = Math.max(1, Math.floor(getKw(call, 'ny', getPos(call, 1, 1))));
            const nz = Math.max(1, Math.floor(getKw(call, 'nz', getPos(call, 2, 1))));
            const stepRaw = getKw(call, 'step', getPos(call, 3, [1, 1, 1]));
            const step = parseVec3(Array.isArray(stepRaw) ? stepRaw : [stepRaw, stepRaw, stepRaw], [1, 1, 1], locPath);
            const src = this._byId.get(currentId);
            const spawned = [currentId];
            let k = 1;
            for (let ix = 0; ix < nx; ix++) {
              for (let iy = 0; iy < ny; iy++) {
                for (let iz = 0; iz < nz; iz++) {
                  if (ix === 0 && iy === 0 && iz === 0) continue;
                  const cid = `${currentId}_${k++}`;
                  const at = [src.at[0] + ix * step[0], src.at[1] + iy * step[1], src.at[2] + iz * step[2]];
                  this._addPrimitiveInternal({
                    id: cid,
                    shape: src.shape,
                    at,
                    rotDeg: [...src.rotDeg],
                    scale: [...src.scale],
                    material: src.material,
                  }, false, locPath);
                  const cEnt = this._byId.get(cid);
                  cEnt.mesh = src.mesh;
                  cEnt.localMin = [...src.localMin];
                  cEnt.localMax = [...src.localMax];
                  cEnt.triangles = src.triangles;
                  spawned.push(cid);
                  entitiesCreated.push(cid);
                }
              }
            }
            currentIds = spawned;
            gpuSynced = false;
            continue;
          }

          if (v === 'scatter') {
            if (!currentId) fail('PIPE_CHAIN', 'scatter() must follow an entity expression.', locPath, 'Use e.g. rocks = sphere(0.2) | scatter(count=6, radius=3, seed=7).');
            const count = getKw(call, 'count', getPos(call, 0, 6));
            const radius = getKw(call, 'radius', getPos(call, 1, 3));
            const seed = getKw(call, 'seed', getPos(call, 2, 42));
            const created = this.scatter(currentId, { count, radius, seed, idPrefix: `${currentId}_s`, syncGpu: false });
            for (const cid of created) entitiesCreated.push(cid);
            currentIds = [currentId, ...created];
            gpuSynced = false;
            continue;
          }

          if (v === 'mat') {
            if (!currentIds.length) fail('PIPE_CHAIN', 'mat() must follow an entity.', locPath, 'Pipe an entity into mat(...).');
            const pos0 = getPos(call, 0, undefined);
            const patch = {};
            if (typeof pos0 === 'string') {
              if (pos0.startsWith('#')) patch.color = pos0;
              else patch.preset = pos0;
            }
            const color = getKw(call, 'color', undefined);
            if (color !== undefined) patch.color = color;
            const metal = getKw(call, ['metal', 'metallic'], undefined);
            if (metal !== undefined) patch.metallic = metal;
            const rough = getKw(call, ['rough', 'roughness'], undefined);
            if (rough !== undefined) patch.roughness = rough;
            const emissive = getKw(call, 'emissive', undefined);
            if (emissive !== undefined) patch.emissive = emissive;
            const alpha = getKw(call, ['alpha', 'opacity'], undefined);
            if (alpha !== undefined) patch.opacity = alpha;
            const ds = getKw(call, ['double_sided', 'doubleSided'], undefined);
            if (ds !== undefined) patch.double_sided = ds;
            const unlit = getKw(call, 'unlit', undefined);
            if (unlit !== undefined) patch.unlit = unlit;
            const clearcoat = getKw(call, 'clearcoat', undefined);
            if (clearcoat !== undefined) patch.clearcoat = clearcoat;
            const ccRough = getKw(call, ['clearcoat_roughness', 'clearcoatRoughness'], undefined);
            if (ccRough !== undefined) patch.clearcoatRoughness = ccRough;
            const sheen = getKw(call, ['sheen', 'sheen_color', 'sheenColor'], undefined);
            if (sheen !== undefined) patch.sheen = sheen;
            const shRough = getKw(call, ['sheen_roughness', 'sheenRoughness'], undefined);
            if (shRough !== undefined) patch.sheenRoughness = shRough;
            const transmission = getKw(call, 'transmission', undefined);
            if (transmission !== undefined) patch.transmission = transmission;
            const ior = getKw(call, 'ior', undefined);
            if (ior !== undefined) patch.ior = ior;
            const iridescence = getKw(call, 'iridescence', undefined);
            if (iridescence !== undefined) patch.iridescence = iridescence;
            const occStr = getKw(call, ['occlusion_strength', 'occlusionStrength'], undefined);
            if (occStr !== undefined) patch.occlusionStrength = occStr;
            const aniso = getKw(call, ['anisotropy', 'aniso'], undefined);
            if (aniso !== undefined) patch.anisotropy = aniso;
            const anisoRot = getKw(call, ['anisotropy_rotation', 'anisotropyRotation', 'aniso_rot', 'anisoRot'], undefined);
            if (anisoRot !== undefined) patch.anisotropyRotation = anisoRot;
            const specInt = getKw(call, ['specular', 'specular_intensity', 'specularIntensity'], undefined);
            if (specInt !== undefined) patch.specularIntensity = specInt;
            const specCol = getKw(call, ['specular_color', 'specularColor'], undefined);
            if (specCol !== undefined) patch.specularColor = specCol;
            const thick = getKw(call, 'thickness', undefined);
            if (thick !== undefined) patch.thickness = thick;
            const attCol = getKw(call, ['attenuation', 'attenuation_color', 'attenuationColor'], undefined);
            if (attCol !== undefined) patch.attenuationColor = attCol;
            const attDist = getKw(call, ['attenuation_dist', 'attenuation_distance', 'attenuationDist', 'attenuationDistance'], undefined);
            if (attDist !== undefined) patch.attenuationDistance = attDist;
            const style = getKw(call, ['style', 'stylized_mode', 'stylizedMode', 'stylized'], undefined);
            if (style !== undefined) patch.stylizedMode = style;
            const styleParam = getKw(call, ['style_param', 'stylized_param', 'styleParam', 'stylizedParam'], undefined);
            if (styleParam !== undefined) patch.stylizedParam = styleParam;
            const timePhase = getKw(call, ['time', 'time_phase', 'timePhase'], undefined);
            if (timePhase !== undefined) patch.timePhase = timePhase;
            const tex = getKw(call, ['tex', 'texture'], undefined);
            if (tex !== undefined) patch.texture = tex;
            const texScale = getKw(call, ['tex_scale', 'texScale', 'texture_scale', 'textureScale', 'uv_scale', 'uvScale'], undefined);
            if (texScale !== undefined) patch.textureScale = texScale;
            const texSize = getKw(call, ['tex_size', 'texSize', 'texture_size', 'textureSize'], undefined);
            if (texSize !== undefined) patch.textureSize = texSize;
            const texSeed = getKw(call, ['tex_seed', 'texSeed', 'texture_seed', 'textureSeed'], undefined);
            if (texSeed !== undefined) patch.textureSeed = texSeed;
            const shaderKw = getKw(call, ['shader', 'custom_shader', 'customShader'], undefined);
            if (shaderKw !== undefined) {
              if (shaderKw === 'none' || shaderKw === null || shaderKw === '') {
                patch.customShader = null;
              } else if (typeof shaderKw === 'string') {
                let slot = -1;
                for (const [k, s] of this._customShaders.entries()) {
                  if (s === shaderKw) { slot = k; break; }
                }
                if (slot < 0) {
                  for (let k = 0; k < 16; k++) {
                    if (!this._customShaders.has(k)) { slot = k; break; }
                  }
                  if (slot < 0) slot = 0;
                  this.setCustomShader(slot, shaderKw);
                }
                patch.customShader = slot;
              } else {
                patch.customShader = shaderKw;
              }
            }
            const paramsKw = getKw(call, ['params', 'custom_params', 'customParams'], undefined);
            if (paramsKw !== undefined) {
              patch.customParams = Array.isArray(paramsKw) ? paramsKw : [paramsKw];
            }
            for (const id of currentIds) {
              const ent = this._byId.get(id);
              ent.material = normalizeMaterial(patch, ent.material, locPath);
            }
            gpuSynced = false;
            continue;
          }

          if (v === 'place') {
            if (!currentIds.length) fail('PIPE_CHAIN', 'place() must follow an entity.', locPath);
            const x = getKw(call, 'x', getPos(call, 0, 0));
            const y = getKw(call, 'y', getPos(call, 1, 0));
            const z = getKw(call, 'z', getPos(call, 2, 0));
            const at = parseVec3([x, y, z], [0, 0, 0], locPath);
            const delta = v3Sub(at, this._byId.get(currentIds[0]).at);
            for (const id of currentIds) {
              const ent = this._byId.get(id);
              ent.at = currentIds.length === 1 ? [...at] : v3Add(ent.at, delta);
              ent.localMatrix = composeTRS(ent.at, ent.rotDeg, ent.scale, ent.lookAt);
            }
            this._recomputeHierarchy();
            gpuSynced = false;
            continue;
          }

          if (v === 'rot') {
            if (!currentIds.length) fail('PIPE_CHAIN', 'rot() must follow an entity.', locPath);
            const rx = getKw(call, ['rx', 'x', 'pitch'], getPos(call, 0, 0));
            const ry = getKw(call, ['ry', 'y', 'yaw'], getPos(call, 1, 0));
            const rz = getKw(call, ['rz', 'z', 'roll'], getPos(call, 2, 0));
            const rotDeg = parseVec3([rx, ry, rz], [0, 0, 0], locPath);
            for (const id of currentIds) {
              const ent = this._byId.get(id);
              ent.rotDeg = [...rotDeg];
              ent.lookAt = null;
              ent.localMatrix = composeTRS(ent.at, ent.rotDeg, ent.scale, ent.lookAt);
            }
            this._recomputeHierarchy();
            gpuSynced = false;
            continue;
          }

          if (v === 'scale') {
            if (!currentIds.length) fail('PIPE_CHAIN', 'scale() must follow an entity.', locPath);
            const sx = getKw(call, ['sx', 'x', 's'], getPos(call, 0, 1));
            const sy = getKw(call, ['sy', 'y'], getPos(call, 1, sx));
            const sz = getKw(call, ['sz', 'z'], getPos(call, 2, sx));
            const sc = parseScale([sx, sy, sz], [1, 1, 1], locPath);
            for (const id of currentIds) {
              const ent = this._byId.get(id);
              ent.scale = [...sc];
              ent.localMatrix = composeTRS(ent.at, ent.rotDeg, ent.scale, ent.lookAt);
            }
            this._recomputeHierarchy();
            gpuSynced = false;
            continue;
          }

          if (v === 'parent') {
            if (!currentIds.length) fail('PIPE_CHAIN', 'parent() must follow an entity.', locPath);
            const targetId = getPos(call, 0, getKw(call, ['target', 'id', 'parent'], null));
            const cleared = targetId === null || targetId === undefined || targetId === '' || targetId === 'none' || targetId === 'null';
            for (const id of currentIds) {
              const ent = this._byId.get(id);
              ent.parent = cleared ? null : String(targetId);
            }
            this._recomputeHierarchy();
            gpuSynced = false;
            continue;
          }

          if (v === 'visible') {
            if (!currentIds.length) fail('PIPE_CHAIN', 'visible() must follow an entity.', locPath);
            const vis = Boolean(getPos(call, 0, getKw(call, ['visible', 'value'], true)));
            for (const id of currentIds) {
              this._byId.get(id).visible = vis;
            }
            this._recomputeHierarchy();
            gpuSynced = false;
            continue;
          }

          if (v === 'lod') {
            if (!currentIds.length) fail('PIPE_CHAIN', 'lod() must follow an entity.', locPath);
            const dist = getKw(call, ['dist', 'distance'], getPos(call, 0, 10));
            const ratio = getKw(call, 'ratio', getPos(call, 1, 0.4));
            for (const id of currentIds) {
              const ent = this._byId.get(id);
              if (ent.mesh) {
                if (!ent._lodBaseMesh) ent._lodBaseMesh = ent.mesh;
                if (!ent._lodMeshCache) ent._lodMeshCache = new Map();
                const merged = [...(ent.lodLevels || []), [dist, ratio]];
                ent.lodLevels = this._normalizeLodLevels(merged, locPath);
              }
            }
            gpuSynced = false;
            continue;
          }

          if (v === 'align_y0') {
            if (!currentIds.length) fail('PIPE_CHAIN', 'align_y0() must follow an entity.', locPath);
            for (const id of currentIds) this.alignY0(id, { syncGpu: false });
            gpuSynced = false;
            continue;
          }

          if (v === 'snap_to') {
            if (!currentIds.length) fail('PIPE_CHAIN', 'snap_to() must follow an entity.', locPath);
            const targetId = getPos(call, 0, getKw(call, 'target', null));
            const side = getKw(call, 'side', getPos(call, 1, 'top'));
            for (const id of currentIds) this.snapTo(id, targetId, side, { syncGpu: false });
            gpuSynced = false;
            continue;
          }

          if (v === 'place_on') {
            if (!currentIds.length) fail('PIPE_CHAIN', 'place_on() must follow an entity.', locPath);
            const targetId = getPos(call, 0, getKw(call, 'target', null));
            for (const id of currentIds) this.placeOn(id, targetId, { syncGpu: false });
            gpuSynced = false;
            continue;
          }

          if (v === 'subdivide') {
            if (!currentIds.length) fail('PIPE_CHAIN', 'subdivide() must follow an entity.', locPath);
            const levels = getKw(call, 'levels', getPos(call, 0, 1));
            for (const id of currentIds) this.subdivide(id, levels, { syncGpu: false });
            gpuSynced = false;
            continue;
          }

          if (v === 'simplify') {
            if (!currentIds.length) fail('PIPE_CHAIN', 'simplify() must follow an entity.', locPath);
            const ratio = getKw(call, 'ratio', getPos(call, 0, 0.5));
            for (const id of currentIds) this.simplify(id, ratio, { syncGpu: false });
            gpuSynced = false;
            continue;
          }

          if (v === 'smooth') {
            if (!currentIds.length) fail('PIPE_CHAIN', 'smooth() must follow an entity.', locPath);
            const iters = getKw(call, ['iters', 'iterations'], getPos(call, 0, 3));
            const lambda = getKw(call, 'lambda', getPos(call, 1, 0.4));
            for (const id of currentIds) this.smooth(id, iters, lambda, { syncGpu: false });
            gpuSynced = false;
            continue;
          }

          if (v === 'csg_union' || v === 'csg_subtract' || v === 'csg_intersect') {
            if (!currentIds.length) fail('PIPE_CHAIN', `${v}() must follow an entity.`, locPath);
            const otherId = getPos(call, 0, getKw(call, ['other', 'b', 'target'], null));
            const res = getKw(call, ['res', 'resolution'], getPos(call, 1, 36));
            for (const id of currentIds) this.csg(id, v, id, otherId, res, { syncGpu: false });
            gpuSynced = false;
            continue;
          }

          if (v === 'look_at') {
            if (!currentIds.length) fail('PIPE_CHAIN', 'look_at() must follow an entity.', locPath);
            let targetPt;
            const p0 = getPos(call, 0, undefined);
            if (typeof p0 === 'string') {
              const tEnt = this._byId.get(p0);
              if (!tEnt) fail('UNKNOWN_ENTITY', `look_at("${p0}") references unknown entity.`, locPath);
              targetPt = this._entityWorldBounds(tEnt).center;
            } else {
              targetPt = parseVec3([p0 ?? 0, getPos(call, 1, 0), getPos(call, 2, 0)], [0, 0, 0], locPath);
            }
            for (const id of currentIds) {
              const ent = this._byId.get(id);
              ent.lookAt = [...targetPt];
              ent.localMatrix = composeTRS(ent.at, ent.rotDeg, ent.scale, ent.lookAt);
            }
            this._recomputeHierarchy();
            gpuSynced = false;
            continue;
          }

          if (v === 'weld' || v === 'recompute_normals' || v === 'center' || v === 'normalize_scale') {
            if (!currentIds.length) fail('PIPE_CHAIN', `${v}() must follow an entity.`, locPath);
            for (const id of currentIds) {
              const ent = this._byId.get(id);
              if (!ent.mesh) continue;
              if (v === 'weld') ent.mesh = weldMesh(ent.mesh, getKw(call, 'eps', getPos(call, 0, 1e-5)));
              else if (v === 'recompute_normals') ent.mesh = recomputeMeshNormals(ent.mesh);
              else if (v === 'center') ent.mesh = centerMeshGeometry(ent.mesh);
              else if (v === 'normalize_scale') ent.mesh = normalizeScaleMeshGeometry(ent.mesh, getKw(call, 'size', getPos(call, 0, 1)));
              ent.localMin = [...ent.mesh.localMin];
              ent.localMax = [...ent.mesh.localMax];
              ent.triangles = ent.mesh.triangles;
            }
            gpuSynced = false;
            continue;
          }

          if (v === 'check_manifold') {
            if (!currentIds.length) fail('PIPE_CHAIN', 'check_manifold() must follow an entity.', locPath);
            for (const id of currentIds) {
              const rep = this.checkManifold(id);
              topology.push([id, rep]);
              if (!rep.watertight) warnings.push(`Entity "${id}" is not watertight (B=${rep.boundaryEdges}, NM=${rep.nonManifoldEdges}).`);
            }
            continue;
          }

          if (v === 'play') {
            if (!currentId) fail('PIPE_CHAIN', 'play() must follow a GLB actor.', locPath);
            const ent = this._byId.get(currentId);
            const clip = getKw(call, 'clip', getPos(call, 0, 0));
            const speed = getKw(call, 'speed', getPos(call, 1, 1));
            const loop = getKw(call, 'loop', true);
            ensureSynced();
            this._playActor(ent, clip, { loop, speed });
            continue;
          }

          if (v === 'camera') {
            const fov = getKw(call, ['fov', 'fovDeg', 'fov_deg'], undefined);
            const preset = getKw(call, 'preset', getPos(call, 0, undefined));
            const eye = getKw(call, 'eye', undefined);
            const target = getKw(call, 'target', undefined);
            const near = getKw(call, 'near', undefined);
            const far = getKw(call, 'far', undefined);
            if (preset !== undefined) this.camera({ preset, fovDeg: fov });
            else if (eye !== undefined || target !== undefined) this.camera({ eye, target, fovDeg: fov });
            else if (fov !== undefined) this.camera({ fovDeg: fov });
            if (isFiniteNum(near) && near > 0) this._camera.near = near;
            if (isFiniteNum(far) && far > this._camera.near) this._camera.far = far;
            continue;
          }

          if (v === 'frame') {
            const targetId = getPos(call, 0, getKw(call, ['target', 'id'], null));
            const fill = getKw(call, 'fill', 0.62);
            const az = getKw(call, ['az', 'yaw', 'yawDeg', 'yaw_deg'], 32);
            const el = getKw(call, ['el', 'pitch', 'pitchDeg', 'pitch_deg'], 20);
            this.focus(targetId === 'scene' ? null : targetId, { fill, yawDeg: az, pitchDeg: el });
            cameraFramed = true;
            framedTarget = targetId === 'scene' ? null : targetId;
            continue;
          }

          if (v === 'light') {
            const preset = getPos(call, 0, getKw(call, ['preset', 'light'], 'studio'));
            this.light(preset);
            lighting = LIGHT_NAMES[this._light];
            continue;
          }

          if (v === 'dir_light') {
            const dir = getKw(call, ['dir', 'direction'], getPos(call, 0, [0.4, -1, 0.3]));
            const color = getKw(call, 'color', getPos(call, 1, '#ffffff'));
            const intensity = getKw(call, 'intensity', getPos(call, 2, 1.5));
            this.addLight({ kind: 'directional', direction: dir, color, intensity });
            continue;
          }

          if (v === 'point_light') {
            const posKw = getKw(call, ['pos', 'position', 'at'], undefined);
            const pos = posKw !== undefined
              ? posKw
              : [getKw(call, 'x', getPos(call, 0, 0)), getKw(call, 'y', getPos(call, 1, 2)), getKw(call, 'z', getPos(call, 2, 0))];
            const color = getKw(call, 'color', '#ffffff');
            const intensity = getKw(call, 'intensity', 2.0);
            const range = getKw(call, 'range', 10.0);
            this.addLight({ kind: 'point', position: pos, color, intensity, range });
            continue;
          }

          if (v === 'spot_light') {
            const pos = getKw(call, ['pos', 'position', 'at'], getPos(call, 0, [0, 3, 2]));
            const dir = getKw(call, ['dir', 'direction'], getPos(call, 1, [0, -1, -0.5]));
            const color = getKw(call, 'color', '#ffffff');
            const intensity = getKw(call, 'intensity', 3.0);
            const range = getKw(call, 'range', 15.0);
            const inner = getKw(call, ['inner', 'inner_cone', 'innerCone'], 0.35);
            const outer = getKw(call, ['outer', 'outer_cone', 'outerCone'], 0.55);
            this.addLight({ kind: 'spot', position: pos, direction: dir, color, intensity, range, inner_cone: inner, outer_cone: outer });
            continue;
          }

          if (v === 'area_light') {
            const at = getKw(call, ['pos', 'position', 'at'], getPos(call, 0, [0, 3, 0]));
            const dir = getKw(call, ['dir', 'direction'], getPos(call, 1, [0, -1, 0]));
            const width = getKw(call, ['width', 'w'], getPos(call, 2, 2.0));
            const height = getKw(call, ['height', 'h'], getPos(call, 3, 1.0));
            const right = getKw(call, 'right', undefined);
            const up = getKw(call, 'up', undefined);
            const color = getKw(call, 'color', '#ffffff');
            const intensity = getKw(call, 'intensity', 5.0);
            this.addAreaLight({ at, dir, right, up, width, height, color, intensity });
            continue;
          }

          if (v === 'shadow_cascades') {
            const count = getKw(call, ['count', 'cascades'], getPos(call, 0, 3));
            this.setShadowCascades(count);
            continue;
          }

          if (v === 'point_shadow') {
            const idx = getKw(call, ['index', 'light'], getPos(call, 0, null));
            this.setPointShadow(idx);
            continue;
          }

          if (v === 'ssr') {
            const intensity = getKw(call, 'intensity', getPos(call, 0, 0.6));
            const maxSteps = getKw(call, ['max_steps', 'maxSteps', 'steps'], getPos(call, 1, undefined));
            this.setSsr(intensity, maxSteps);
            continue;
          }

          if (v === 'oit') {
            const enabled = getKw(call, 'enabled', getPos(call, 0, true));
            this.setOit(enabled);
            continue;
          }

          if (v === 'post_shader') {
            const graph = getKw(call, ['shader', 'preset', 'graph'], getPos(call, 0, null));
            this.setPostShader(graph);
            continue;
          }

          if (v === 'sky') {
            const mode = getPos(call, 0, getKw(call, ['mode', 'sky'], 'atmospheric'));
            const color = getKw(call, ['color', 'sky_color'], undefined);
            const sun = getKw(call, ['sun', 'sun_direction'], undefined);
            this.setSky(mode, { ...(color !== undefined ? { color } : {}), ...(sun !== undefined ? { sun } : {}) });
            continue;
          }

          if (v === 'fog') {
            const mode = getPos(call, 0, getKw(call, ['mode', 'fog'], 'exp2'));
            this.setFog(mode, {
              color: getKw(call, ['color', 'fog_color'], undefined),
              near: getKw(call, ['near', 'fog_near'], undefined),
              far: getKw(call, ['far', 'fog_far'], undefined),
              density: getKw(call, ['density', 'fog_density'], undefined),
              heightFalloff: getKw(call, ['height_falloff', 'heightFalloff', 'fog_height_falloff'], undefined),
            });
            continue;
          }

          if (v === 'bloom') {
            this.setBloom({
              intensity: getKw(call, 'intensity', getPos(call, 0, 0.6)),
              threshold: getKw(call, 'threshold', getPos(call, 1, 1.0)),
              radius: getKw(call, 'radius', getPos(call, 2, 1.0)),
              mips: getKw(call, ['mips', 'mip_levels', 'bloom_mip_levels'], getPos(call, 3, undefined)),
            });
            continue;
          }

          if (v === 'tonemap') {
            const mode = getPos(call, 0, getKw(call, ['mode', 'tonemap'], 'agx'));
            this.setTonemap(mode, {
              exposure: getKw(call, 'exposure', undefined),
              vignette: getKw(call, 'vignette', undefined),
              chromatic: getKw(call, ['chromatic', 'chromatic_aberration', 'chromaticAberration'], undefined),
            });
            continue;
          }

          if (v === 'ibl') {
            const preset = getPos(call, 0, getKw(call, ['preset', 'ibl'], 'studio'));
            const intensity = getKw(call, 'intensity', getPos(call, 1, 1.0));
            this.setIbl(preset, intensity);
            continue;
          }

          if (v === 'ssao') {
            const intensity = getKw(call, 'intensity', getPos(call, 0, 0.7));
            const radius = getKw(call, 'radius', getPos(call, 1, 0.5));
            this.setSsao(intensity, radius);
            continue;
          }

          if (v === 'dof') {
            const focus = getKw(call, 'focus', getPos(call, 0, 5.0));
            const aperture = getKw(call, 'aperture', getPos(call, 1, 0.25));
            const maxBlur = getKw(call, ['max_blur', 'maxBlur'], getPos(call, 2, 4.0));
            this.setDof(focus, aperture, maxBlur);
            continue;
          }

          if (v === 'grade') {
            const saturation = getKw(call, 'saturation', getPos(call, 0, 1.0));
            const contrast = getKw(call, 'contrast', getPos(call, 1, 1.0));
            const temperature = getKw(call, 'temperature', getPos(call, 2, 0.0));
            this.setColorGrade(saturation, contrast, temperature);
            continue;
          }

          if (v === 'fxaa') {
            const enabled = getKw(call, 'enabled', getPos(call, 0, true));
            this.setFxaa(enabled);
            continue;
          }

          if (v === 'shadow_softness') {
            const softness = getKw(call, 'softness', getPos(call, 0, 1.5));
            this.setShadowSoftness(softness);
            continue;
          }

          if (v === 'clip_plane') {
            const nx = getKw(call, 'nx', getPos(call, 0, 0));
            const ny = getKw(call, 'ny', getPos(call, 1, -1));
            const nz = getKw(call, 'nz', getPos(call, 2, 0));
            const d = getKw(call, 'd', getPos(call, 3, 0));
            const next = [...(this._environment.clip_planes || []), [nx, ny, nz, d]];
            this.setClipPlanes(next);
            continue;
          }

          if (v === 'hdr_studio') {
            const intensity = getKw(call, 'intensity', getPos(call, 0, 1.0));
            const rot = getKw(call, ['rot', 'rotation'], getPos(call, 1, 0.0));
            this.setStudioHdr(intensity, rot);
            continue;
          }

          if (v === 'shadow_size') {
            const size = getKw(call, 'size', getPos(call, 0, 1024));
            this.setShadowMapSize(size);
            continue;
          }

          if (v === 'axes') {
            const size = getKw(call, 'size', getPos(call, 0, 1.0));
            this.addAxes(size);
            continue;
          }

          if (v === 'grid_lines') {
            const size = getKw(call, 'size', getPos(call, 0, 10.0));
            const divs = getKw(call, ['divs', 'divisions'], getPos(call, 1, 10));
            this.addGridLines(size, divs);
            continue;
          }

          if (v === 'settle_physics') {
            const steps = getKw(call, 'steps', getPos(call, 0, 60));
            const dt = getKw(call, 'dt', getPos(call, 1, 1 / 60));
            this.settlePhysics(steps, dt, { syncGpu: false });
            gpuSynced = false;
            continue;
          }

          if (v === 'assert') {
            ensureSynced();
            const rep = this.inspect();
            const reportMap = new Map(rep.entities.map(e => [e.id, e]));
            for (const expr of call.args) {
              const ok = Boolean(evalPredicate(expr, reportMap));
              if (!ok) {
                fail(
                  'PIPE_ASSERT_FAILED',
                  `Assertion failed at line ${expr.line}:${expr.col}.`,
                  `line:${expr.line}:${expr.col}`,
                  'Adjust placement, grounding (align_y0), or camera framing (frame) to satisfy the invariant.',
                );
              }
              assertionsPassed++;
            }
            continue;
          }

          if (v === 'load') {
            fail('PIPE_ASYNC_REQUIRED', 'load("url.glb") requires async fetch in browser.', locPath,
              'Preload with await stage.addGlb(url, { id }) before calling stage.eval(...).');
          }

          fail('UNKNOWN_VERB', `Unknown Komyo-Pipe verb "${v}" at line ${call.line}:${call.col}.`, locPath,
            'Call pipeSpecCompact() to inspect valid verbs.');
        }
      }

      ensureSynced();
      if (render && this._hasContent) this.render();

      let oracleReport = null;
      if (strict) {
        oracleReport = this.oracle({ strict: true, focusEntity: focusEntity ?? framedTarget });
        if (!oracleReport.pass) {
          const firstFail = oracleReport.checks.find(c => !c.pass);
          fail(
            'STRICT_ORACLE_FAILED',
            `Strict oracle failed on "${firstFail?.name}": ${firstFail?.message}`,
            'oracle',
            firstFail?.hint || 'Inspect oracle checks and adjust scene or framing.',
          );
        }
      }

      let revInfo = null;
      if (commit) {
        revInfo = this.commit(typeof commit === 'string' ? commit : 'eval');
      }

      return {
        ok: true,
        entitiesCreated,
        assertionsPassed,
        lighting,
        cameraFramed,
        warnings,
        topology,
        ...(revInfo ? { rev: revInfo.rev } : {}),
        ...(oracleReport ? { oracle: oracleReport } : {}),
        report: this.inspect(),
      };
    } catch (err) {
      this._restoreSnapshot(snapshot, { freeRemoved: true });
      const m = /^line:(\d+)(?::(\d+))?/.exec(err instanceof StageError ? err.path : '');
      return {
        ok: false,
        error: {
          code: err instanceof StageError ? err.code : 'PIPE_ERROR',
          line: m ? Number(m[1]) : 1,
          col: m && m[2] ? Number(m[2]) : 1,
          path: err instanceof StageError ? err.path : '$',
          message: err?.message || String(err),
          hint: err instanceof StageError ? err.hint : 'Stage state was rolled back atomically.',
        },
      };
    }
  }

  // -------------------------------------------------------------------------
  // 9-Invariant Strict Render & Geometry Oracle + 4-View Contact Sheet
  // -------------------------------------------------------------------------

  oracle({
    strict = true,
    focusEntity = null,
    minCoverage = 8,
    maxCoverage = 92,
    groundedEntities = [],
    checkManifold = true,
    minLuma = 8,
    maxBlownWhitePct = 35,
    minContrast = 12,
  } = {}) {
    this._assertAlive();
    const minCovPct = minCoverage > 0 && minCoverage <= 1 ? minCoverage * 100 : minCoverage;
    const maxCovPct = maxCoverage > 0 && maxCoverage <= 1 ? maxCoverage * 100 : maxCoverage;

    let pixels = null;
    if (this._hasContent) {
      this.render();
      pixels = this._readSamplePixels();
    }
    const report = this.inspect();
    const byId = new Map(report.entities.map(e => [e.id, e]));
    const checks = [];
    const addCheck = (name, pass, message, hint = null) => {
      checks.push({ name, pass: Boolean(pass), message, hint: pass ? null : hint });
    };

    // 1. non_empty
    addCheck(
      'non_empty',
      this._entities.length > 0 && report.draws > 0,
      this._entities.length > 0 ? `${this._entities.length} entities, ${report.draws} draws.` : 'Stage is empty.',
      'Add at least one entity via stage.add, stage.addGlb, or stage.eval.',
    );

    // 2. finite_geometry
    let allFinite = true;
    for (const ent of this._entities) {
      if (!ent.matrix.every(Number.isFinite) || !ent.localMin.every(Number.isFinite) || !ent.localMax.every(Number.isFinite)) {
        allFinite = false;
        break;
      }
    }
    addCheck(
      'finite_geometry',
      allFinite,
      allFinite ? 'All entity transforms and local bounds are finite.' : 'Non-finite transform or bounds detected.',
      'Check entity coordinates, scale, and geometry parameters for NaN/Infinity.',
    );

    // Subjects for framing checks (focusEntity if set, else non-open-plane subjects, else all entities).
    let subjects;
    if (focusEntity) {
      const f = byId.get(focusEntity);
      subjects = f ? [f] : [];
    } else {
      const nonGround = report.entities.filter(e => {
        const raw = this._byId.get(e.id);
        return !(raw?.kind === 'primitive' && OPEN_SHAPES.has(raw.shape?.type));
      });
      subjects = nonGround.length ? nonGround : report.entities;
    }

    // 3. framing_in_view
    const missingFocus = focusEntity && !byId.has(focusEntity);
    const offscreen = subjects.filter(e => !e.inView).map(e => e.id);
    addCheck(
      'framing_in_view',
      !missingFocus && subjects.length > 0 && offscreen.length === 0,
      missingFocus
        ? `Focus entity "${focusEntity}" does not exist.`
        : offscreen.length === 0 && subjects.length > 0
          ? `All ${subjects.length} subject(s) in view.`
          : `Offscreen subject(s): ${offscreen.join(', ') || '(none)'}.`,
      focusEntity ? `Call stage.focus("${focusEntity}").` : 'Call stage.camera({ preset: "auto" }) or stage.focus(id).',
    );

    // 4. framing_unclipped
    const clipped = subjects.filter(e => e.clipped).map(e => e.id);
    addCheck(
      'framing_unclipped',
      subjects.length > 0 && clipped.length === 0,
      clipped.length === 0 ? 'No subject clipped by viewport or near plane.' : `Clipped subject(s): ${clipped.join(', ')}.`,
      'Pull camera back with stage.focus(id, { fill: 0.65 }).',
    );

    // 5. coverage_band
    let covPct = 0;
    if (subjects.length === 1) {
      covPct = subjects[0].coveragePct;
    } else if (subjects.length > 1) {
      let x0 = 1, y0 = 1, x1 = 0, y1 = 0, any = false;
      for (const s of subjects) {
        if (!s.screenBox) continue;
        any = true;
        x0 = Math.min(x0, s.screenBox[0]); y0 = Math.min(y0, s.screenBox[1]);
        x1 = Math.max(x1, s.screenBox[2]); y1 = Math.max(y1, s.screenBox[3]);
      }
      covPct = any ? round2(Math.max(0, x1 - x0) * Math.max(0, y1 - y0) * 100) : 0;
    }
    const covOk = subjects.length > 0 && covPct >= minCovPct && covPct <= maxCovPct;
    addCheck(
      'coverage_band',
      covOk,
      `Subject coverage ${covPct}% (target ${round2(minCovPct)}%..${round2(maxCovPct)}%).`,
      covPct < minCovPct ? 'Zoom closer with stage.focus(id, { fill: 0.72 }).' : 'Pull camera back with stage.focus(id, { fill: 0.62 }).',
    );

    // 6. exposure_ok & 7. contrast_ok (on real rendered pixels)
    let meanLuma = 0, blownPct = 0, lumaRange = 0, opaqueRatio = 0;
    if (pixels) {
      const d = pixels.data;
      const n = Math.max(1, pixels.width * pixels.height);
      let sumL = 0, blown = 0, opaque = 0, minL = 255, maxL = 0;
      for (let i = 0; i < d.length; i += 4) {
        const r = d[i], g = d[i + 1], b = d[i + 2], a = d[i + 3];
        if (a > 16) opaque++;
        if (r >= 252 && g >= 252 && b >= 252) blown++;
        const l = 0.2126 * r + 0.7152 * g + 0.0722 * b;
        if (l < minL) minL = l;
        if (l > maxL) maxL = l;
        sumL += l;
      }
      meanLuma = round2(sumL / n);
      blownPct = round2((blown / n) * 100);
      lumaRange = round2(maxL - minL);
      opaqueRatio = round4(opaque / n);
    }
    addCheck(
      'exposure_ok',
      Boolean(pixels) && meanLuma >= minLuma && blownPct <= maxBlownWhitePct,
      `Mean luma ${meanLuma}, blown-white ${blownPct}% (max ${maxBlownWhitePct}%).`,
      meanLuma < minLuma ? 'Switch lighting preset or raise base color brightness.' : 'Reduce emissive intensity or harsh specular highlights.',
    );
    addCheck(
      'contrast_ok',
      Boolean(pixels) && opaqueRatio > 0.5 && lumaRange >= minContrast,
      `Luma range ${lumaRange} (min ${minContrast}), opaque ${round2(opaqueRatio * 100)}%.`,
      'Ensure visible subject contrasts with backdrop and lighting is active.',
    );

    // 8. ground_contact
    const ungrounded = [];
    for (const id of groundedEntities) {
      const rep = byId.get(id);
      if (!rep || Math.abs(rep.worldMin[1]) > 0.02) ungrounded.push(id);
    }
    addCheck(
      'ground_contact',
      ungrounded.length === 0,
      groundedEntities.length === 0
        ? 'No explicit grounded entity constraints.'
        : ungrounded.length === 0
          ? `All ${groundedEntities.length} grounded entity(s) rest on Y=0.`
          : `Floating or sunk entity(s): ${ungrounded.join(', ')}.`,
      ungrounded.length ? `Call stage.alignY0("${ungrounded[0]}").` : null,
    );

    // 9. manifold_clean
    const badManifolds = [];
    if (checkManifold) {
      for (const ent of this._entities) {
        if (ent.kind === 'primitive' && OPEN_SHAPES.has(ent.shape?.type)) continue;
        const mesh = ent.mesh || (ent.bytes ? extractGlbGeometry(ent.bytes) : null);
        if (!mesh) continue;
        const topo = checkManifoldMesh(mesh);
        if (!topo.watertight || topo.nonManifoldEdges > 0) {
          badManifolds.push(`${ent.id}(B=${topo.boundaryEdges},NM=${topo.nonManifoldEdges})`);
        }
      }
    }
    addCheck(
      'manifold_clean',
      badManifolds.length === 0,
      badManifolds.length === 0 ? 'All closed solid meshes are watertight and manifold.' : `Non-manifold/open solids: ${badManifolds.join(', ')}.`,
      'Run weld() / recompute_normals() or inspect mesh seams.',
    );

    const passed = checks.filter(c => c.pass).length;
    return {
      pass: strict ? passed === checks.length : checks.slice(0, 5).every(c => c.pass),
      strict: Boolean(strict),
      passed,
      total: checks.length,
      checks,
      metrics: { meanLuma, blownPct, lumaRange, opaqueRatio, coveragePct: covPct },
    };
  }

  async contactSheet({
    format = 'blob',
    mimeType = 'image/png',
    quality,
    target = null,
    fill = 0.68,
    cellWidth,
    cellHeight,
    labels = ['FRONT', 'RIGHT', 'TOP', '3/4 HERO'],
  } = {}) {
    this._assertAlive();
    const cw = Math.max(64, cellWidth || this.canvas.width || 320);
    const ch = Math.max(64, cellHeight || this.canvas.height || 240);
    const divider = 2;
    const sheet = document.createElement('canvas');
    sheet.width = cw * 2 + divider;
    sheet.height = ch * 2 + divider;
    const ctx = sheet.getContext('2d');
    ctx.fillStyle = '#0e1117';
    ctx.fillRect(0, 0, sheet.width, sheet.height);

    const savedCam = {
      ...this._camera,
      eye: [...this._camera.eye],
      target: [...this._camera.target],
    };
    const views = [
      { yawDeg: 0, pitchDeg: 4, x: 0, y: 0, label: labels[0] ?? 'FRONT' },
      { yawDeg: 90, pitchDeg: 4, x: cw + divider, y: 0, label: labels[1] ?? 'RIGHT' },
      { yawDeg: 0, pitchDeg: 88, x: 0, y: ch + divider, label: labels[2] ?? 'TOP' },
      { yawDeg: 32, pitchDeg: 22, x: cw + divider, y: ch + divider, label: labels[3] ?? '3/4 HERO' },
    ];

    try {
      for (const v of views) {
        this.focus(target, { fill, yawDeg: v.yawDeg, pitchDeg: v.pitchDeg });
        if (this._hasContent) this.render();
        ctx.drawImage(this.canvas, 0, 0, this.canvas.width, this.canvas.height, v.x, v.y, cw, ch);
        ctx.fillStyle = 'rgba(10, 14, 20, 0.72)';
        ctx.fillRect(v.x + 8, v.y + 8, 86, 20);
        ctx.fillStyle = '#e6edf3';
        ctx.font = 'bold 11px monospace';
        ctx.textBaseline = 'middle';
        ctx.fillText(String(v.label), v.x + 14, v.y + 18);
      }
    } finally {
      this._camera = savedCam;
      if (this._hasContent) this.render();
    }

    if (format === 'dataUrl' || format === 'dataURL') {
      return sheet.toDataURL(mimeType, quality);
    }
    return new Promise((resolve, reject) => {
      sheet.toBlob(blob => {
        if (blob) resolve(blob);
        else reject(new StageError('CONTACT_SHEET_FAILED', 'Contact sheet PNG encoding failed.', {
          path: 'contactSheet',
          hint: 'Ensure canvas has non-zero dimensions.',
        }));
      }, mimeType, quality);
    });
  }

  // -------------------------------------------------------------------------
  // Oracle-First Spatial & Render Introspection
  // -------------------------------------------------------------------------

  inspect() {
    this._assertAlive();
    const rawStats = JSON.parse(this.viewer.stats());
    const viewport = [this.canvas.width || 0, this.canvas.height || 0];
    const cam = buildCameraMatrices(
      this._camera.eye,
      this._camera.target,
      this._camera.fovDeg,
      this._aspect(),
      this._camera.near,
      this._camera.far,
    );

    const entities = [];
    const diagnostics = [];

    if (this._entities.length === 0) {
      diagnostics.push({
        code: 'EMPTY_STAGE',
        severity: 'error',
        entity: null,
        message: 'Stage has no entities to render.',
        fix: 'Add geometry via stage.add(...) or stage.addGlb(...).',
      });
    }

    let anyAnimatedRig = false;
    for (const ent of this._entities) {
      const wb = this._entityWorldBounds(ent);
      const dist = round4(v3Len(v3Sub(wb.center, this._camera.eye)));
      const proj = projectWorldBox(wb.min, wb.max, cam.vp, this._camera.eye, cam.forward, this._camera.near);

      const entry = {
        id: ent.id,
        kind: ent.kind,
        parent: ent.parent ?? null,
        visible: ent.visible !== false,
        effectiveVisible: ent._effectiveVisible !== false,
        worldMin: wb.min.map(round4),
        worldMax: wb.max.map(round4),
        center: wb.center.map(round4),
        distance: dist,
        screenBox: proj.screenBox,
        coveragePct: proj.coveragePct,
        inView: proj.inView,
        clipped: proj.clipped,
        behindCamera: proj.behindCamera,
      };
      if (ent.rig) {
        if (ent.hasSkin) anyAnimatedRig = true;
        entry.bones = Object.keys(ent.rig.humanoid).length
          ? Object.keys(ent.rig.humanoid)
          : ent.rig.names.filter(Boolean);
      }
      entities.push(entry);

      if (pointInsideBox(this._camera.eye, wb.min, wb.max)) {
        diagnostics.push({
          code: 'CAMERA_INSIDE_BOUNDS',
          severity: 'error',
          entity: ent.id,
          message: `Camera eye is inside entity "${ent.id}" bounds.`,
          fix: `Call stage.focus("${ent.id}") or move camera outside [${wb.min.map(round2).join(', ')}]..[${wb.max.map(round2).join(', ')}].`,
        });
      }
      if (!proj.inView) {
        diagnostics.push({
          code: 'OFFSCREEN_ENTITY',
          severity: 'warn',
          entity: ent.id,
          message: proj.behindCamera
            ? `Entity "${ent.id}" is behind the camera.`
            : `Entity "${ent.id}" is outside the viewport frustum.`,
          fix: `Call stage.focus("${ent.id}") or stage.camera({ preset: "auto" }).`,
        });
      } else {
        if (proj.clipped) {
          diagnostics.push({
            code: 'CLIPPED_SUBJECT',
            severity: 'warn',
            entity: ent.id,
            message: `Entity "${ent.id}" is partially clipped by the viewport edge or near plane.`,
            fix: `Call stage.focus("${ent.id}", { fill: 0.68 }) or move camera farther away.`,
          });
        }
        if (proj.coveragePct > 0 && proj.coveragePct < 0.5) {
          diagnostics.push({
            code: 'TINY_SUBJECT',
            severity: 'warn',
            entity: ent.id,
            message: `Entity "${ent.id}" covers only ${proj.coveragePct}% of the viewport.`,
            fix: `Call stage.focus("${ent.id}") or increase entity scale.`,
          });
        }
        if (proj.coveragePct > 92 && ent.shape?.type !== 'plane') {
          diagnostics.push({
            code: 'OVERSIZED_SUBJECT',
            severity: 'warn',
            entity: ent.id,
            message: `Entity "${ent.id}" fills ${proj.coveragePct}% of the viewport.`,
            fix: `Pull camera back with stage.focus("${ent.id}", { fill: 0.7 }).`,
          });
        }
      }
    }

    if (anyAnimatedRig && this._hasContent && rawStats.paletteBytes === 0) {
      diagnostics.push({
        code: 'CPU_SKINNING_FALLBACK',
        severity: 'warn',
        entity: null,
        message: 'Animated rig is running on the CPU skinning fallback (paletteBytes === 0).',
        fix: 'Ensure skinned meshes have smooth vertex normals, nonzero weights, and <= 256 joints per skin.',
      });
    }

    return {
      backend: rawStats.backend,
      viewport,
      draws: this._hasContent ? rawStats.draws : 0,
      triangles: this._hasContent ? rawStats.triangles : 0,
      instances: this._hasContent ? rawStats.instances : 0,
      materials: this._hasContent ? rawStats.materials : 0,
      paletteBytes: this._hasContent ? rawStats.paletteBytes : 0,
      warnings: this._hasContent ? rawStats.warnings : [],
      camera: {
        eye: this._camera.eye.map(round4),
        target: this._camera.target.map(round4),
        fovDeg: round4(this._camera.fovDeg),
      },
      entities,
      diagnostics,
    };
  }

  _readSamplePixels() {
    const sw = Math.max(1, Math.min(160, this.canvas.width || 1));
    const sh = Math.max(1, Math.min(120, this.canvas.height || 1));
    if (!this._readbackCanvas || this._readbackCanvas.width !== sw || this._readbackCanvas.height !== sh) {
      this._readbackCanvas = typeof OffscreenCanvas === 'function'
        ? new OffscreenCanvas(sw, sh)
        : Object.assign(document.createElement('canvas'), { width: sw, height: sh });
      this._readbackCtx = this._readbackCanvas.getContext('2d', { willReadFrequently: true });
    }
    this._readbackCtx.clearRect(0, 0, sw, sh);
    this._readbackCtx.drawImage(this.canvas, 0, 0, sw, sh);
    return {
      width: sw,
      height: sh,
      data: new Uint8ClampedArray(this._readbackCtx.getImageData(0, 0, sw, sh).data),
    };
  }

  verify(expectations = {}) {
    this._assertAlive();
    const checks = [];
    let firstPixels = null;

    if (this._hasContent) {
      this.render();
      if (expectations.nonBlank || expectations.checkMotion) {
        firstPixels = this._readSamplePixels();
      }
    }

    const report = this.inspect();
    const byId = new Map(report.entities.map(e => [e.id, e]));

    if (Array.isArray(expectations.expectVisible)) {
      for (const id of expectations.expectVisible) {
        const ent = byId.get(id);
        const pass = Boolean(ent && ent.inView);
        checks.push({
          name: `visible:${id}`,
          pass,
          message: !ent
            ? `Expected entity "${id}" does not exist.`
            : pass
              ? `Entity "${id}" is visible (${ent.coveragePct}% viewport).`
              : `Entity "${id}" is not visible (behindCamera=${ent.behindCamera}).`,
        });
      }
    }

    if (expectations.minCoverage !== undefined) {
      if (typeof expectations.minCoverage === 'number') {
        const ids = Array.isArray(expectations.expectVisible) && expectations.expectVisible.length
          ? expectations.expectVisible
          : report.entities.map(e => e.id);
        for (const id of ids) {
          const ent = byId.get(id);
          const cov = ent ? ent.coveragePct : 0;
          const pass = Boolean(ent && cov >= expectations.minCoverage);
          checks.push({
            name: `minCoverage:${id}`,
            pass,
            message: `Entity "${id}" coverage ${cov}% (min ${expectations.minCoverage}%).`,
          });
        }
      } else if (expectations.minCoverage && typeof expectations.minCoverage === 'object') {
        for (const [id, minPct] of Object.entries(expectations.minCoverage)) {
          const ent = byId.get(id);
          const cov = ent ? ent.coveragePct : 0;
          const pass = Boolean(ent && cov >= minPct);
          checks.push({
            name: `minCoverage:${id}`,
            pass,
            message: `Entity "${id}" coverage ${cov}% (min ${minPct}%).`,
          });
        }
      }
    }

    if (expectations.maxClipped !== undefined) {
      const clippedIds = report.entities.filter(e => e.clipped).map(e => e.id);
      const pass = clippedIds.length <= expectations.maxClipped;
      checks.push({
        name: 'maxClipped',
        pass,
        message: pass
          ? `${clippedIds.length} clipped entities (max ${expectations.maxClipped}).`
          : `${clippedIds.length} clipped entities (${clippedIds.join(', ')}) exceeded max ${expectations.maxClipped}.`,
      });
    }

    if (expectations.nonBlank) {
      if (!this._hasContent || !firstPixels) {
        checks.push({
          name: 'nonBlank',
          pass: false,
          message: 'Stage has no rendered content.',
        });
      } else {
        const d = firstPixels.data;
        const n = firstPixels.width * firstPixels.height;
        let opaque = 0, minL = 255, maxL = 0, sumL = 0;
        const r0 = d[0], g0 = d[1], b0 = d[2];
        let diffCorner = 0;
        for (let i = 0; i < d.length; i += 4) {
          if (d[i + 3] > 16) opaque++;
          const l = 0.2126 * d[i] + 0.7152 * d[i + 1] + 0.0722 * d[i + 2];
          if (l < minL) minL = l;
          if (l > maxL) maxL = l;
          sumL += l;
          if (Math.abs(d[i] - r0) + Math.abs(d[i + 1] - g0) + Math.abs(d[i + 2] - b0) > 18) diffCorner++;
        }
        const opaqueRatio = opaque / Math.max(1, n);
        const lumaRange = maxL - minL;
        const meanLuma = sumL / Math.max(1, n);
        const foregroundPct = round2((diffCorner / Math.max(1, n)) * 100);
        const pass = opaqueRatio > 0.5 && (lumaRange >= 3 || meanLuma >= 8);
        checks.push({
          name: 'nonBlank',
          pass,
          message: pass
            ? `Frame rendered (${foregroundPct}% contrast vs corner, luma range ${round2(lumaRange)}).`
            : `Frame appears blank (opaque=${round2(opaqueRatio * 100)}%, lumaRange=${round2(lumaRange)}, meanLuma=${round2(meanLuma)}).`,
          detail: { opaqueRatio: round4(opaqueRatio), lumaRange: round2(lumaRange), meanLuma: round2(meanLuma), foregroundPct },
        });
      }
    }

    if (expectations.checkMotion) {
      const mOpts = typeof expectations.checkMotion === 'object' ? expectations.checkMotion : {};
      const dt = mOpts.dt ?? 0.25;
      const minChanged = mOpts.minChangedPixels ?? 4;
      if (!this._hasContent || !firstPixels) {
        checks.push({ name: 'checkMotion', pass: false, message: 'Stage has no content for motion check.' });
      } else {
        const savedSeconds = this._seconds;
        const savedPlaybacks = this._entities.map(e => (
          e.playback ? { ent: e, time: e.playback.time, blend: e.playback.blend ? { ...e.playback.blend } : null } : null
        )).filter(Boolean);
        this.render(savedSeconds + dt);
        const secondPixels = this._readSamplePixels();
        let changed = 0;
        const a = firstPixels.data, b = secondPixels.data;
        for (let i = 0; i < a.length; i += 4) {
          if (Math.max(Math.abs(a[i] - b[i]), Math.abs(a[i + 1] - b[i + 1]), Math.abs(a[i + 2] - b[i + 2])) > 4) {
            changed++;
          }
        }
        // Restore deterministic state after probe.
        this._seconds = savedSeconds;
        for (const sp of savedPlaybacks) {
          sp.ent.playback.time = sp.time;
          sp.ent.playback.blend = sp.blend;
          this._sampleActorPose(sp.ent, 0);
        }
        this.render(savedSeconds);
        const pass = changed >= minChanged;
        checks.push({
          name: 'checkMotion',
          pass,
          message: pass
            ? `Motion detected (${changed} sampled pixels changed over dt=${dt}s).`
            : `No motion detected (${changed} sampled pixels changed, expected >= ${minChanged}).`,
          detail: { changedPixels: changed, dt },
        });
      }
    }

    const hasErrorDiag = report.diagnostics.some(d => d.severity === 'error');
    const pass = checks.every(c => c.pass) && !hasErrorDiag;
    return { pass, checks, diagnostics: report.diagnostics, report };
  }

  // -------------------------------------------------------------------------
  // Deterministic Render Loop, Snapshot & Teardown
  // -------------------------------------------------------------------------

  render(seconds) {
    this._assertAlive();
    let dt = 0;
    if (seconds !== undefined) {
      if (!isFiniteNum(seconds)) {
        fail('INVALID_TIME', 'render(seconds) requires a finite number.', 'seconds', 'Pass elapsed seconds e.g. 0.5.');
      }
      dt = seconds - this._seconds;
      this._seconds = seconds;
    }
    if (!this._hasContent) return;

    if (this._entities.some(e => e.lodLevels && e.lodLevels.length > 0)) {
      this.updateLods({ syncGpu: true });
    }

    if (dt !== 0) {
      if (this._controls && this._rafId) {
        if (this._controls.update(Math.max(0, dt))) this._controls.applyToStage(this);
      }
      if (dt > 0 && this._stateMachine?.hasActiveTransitions()) {
        this._stateMachine.step(dt, this);
      }
      for (const ent of this._entities) {
        if (ent.playback) this._sampleActorPose(ent, dt);
      }
      if (dt > 0 && this._particles.length > 0 && typeof this.viewer?.stepParticles === 'function') {
        this.viewer.stepParticles(dt);
      }
    }

    if (this.audio) {
      this.audio.syncListener(this._camera.eye, this._camera.target, [0, 1, 0]);
      this.audio.syncEntities(this);
    }

    const { view19 } = buildCameraMatrices(
      this._camera.eye,
      this._camera.target,
      this._camera.fovDeg,
      this._aspect(),
      this._camera.near,
      this._camera.far,
    );
    this.viewer.drawCamera(view19, this._seconds, this._light, this._wireframe);
  }

  start() {
    this._assertAlive();
    if (this._rafId) return this;
    this._lastNow = 0;
    const tick = now => {
      this._rafId = 0;
      if (this._disposed) return;
      const dt = this._lastNow ? Math.min(Math.max(0, (now - this._lastNow) / 1000), 0.05) : 0;
      this._lastNow = now;
      this.render(this._seconds + dt);
      this._rafId = requestAnimationFrame(tick);
    };
    this._rafId = requestAnimationFrame(tick);
    return this;
  }

  stop() {
    if (this._rafId) {
      cancelAnimationFrame(this._rafId);
      this._rafId = 0;
    }
    this._lastNow = 0;
    return this;
  }

  async snapshot({ format = 'blob', mimeType = 'image/png', quality } = {}) {
    this._assertAlive();
    if (this._hasContent) this.render();
    const w = Math.max(1, this.canvas.width || 1);
    const h = Math.max(1, this.canvas.height || 1);
    // Synchronously copy right after drawCamera to avoid WebGL/WebGPU swapchain blank-buffer races.
    const surface = document.createElement('canvas');
    surface.width = w;
    surface.height = h;
    const ctx = surface.getContext('2d');
    ctx.drawImage(this.canvas, 0, 0, w, h);

    if (format === 'dataUrl' || format === 'dataURL') {
      return surface.toDataURL(mimeType, quality);
    }
    return new Promise((resolve, reject) => {
      surface.toBlob(blob => {
        if (blob) resolve(blob);
        else reject(new StageError('SNAPSHOT_FAILED', 'Canvas snapshot returned null.', {
          path: 'snapshot',
          hint: 'Ensure the canvas has non-zero dimensions.',
        }));
      }, mimeType, quality);
    });
  }

  dispose() {
    if (this._disposed) return;
    this.stop();
    if (this._gizmo) {
      this._gizmo.dispose();
      this._gizmo = null;
    }
    this._listeners.clear();
    this._hoveredEntity = null;
    this._pointerDrag = null;
    this._lineBatches.clear();
    this._spriteBatches.clear();
    this._labels.clear();
    this._dynamicTextures.clear();
    this._dynamicTextureAliases.clear();
    this._customShaders.clear();
    this._postShader = null;
    this._hasSplats = false;
    this._hdrState = null;
    if (this.audio) {
      this.audio.dispose();
    }
    if (this._stateMachine) {
      this._stateMachine.dispose();
    }
    if (this._portals) {
      this._portals.clear();
    }
    if (this._controls) {
      this._controls.dispose();
      this._controls = null;
    }
    if (this._resizeObserver) {
      this._resizeObserver.disconnect();
      this._resizeObserver = null;
    }
    for (const fn of this._cleanups) {
      try { fn(); } catch { /* ignore */ }
    }
    this._cleanups = [];
    const allEnts = new Set(this._entities);
    for (const rec of this._cas.values()) {
      for (const s of rec.snapshot.entities) allEnts.add(s.ref);
    }
    for (const ent of allEnts) {
      this._freeEntityClips(ent);
      ent.predecodedImages = null;
    }
    this._particles = [];
    this._procTexCache = new Map();
    this._physicsBinding = null;
    this._meshOpSeq = 1;
    this._worldInstanceOwners = [];
    this._cas.clear();
    this._revLog = [];
    this._headRev = null;
    this._entities = [];
    this._byId.clear();
    try { this.viewer.free(); } catch { /* already freed */ }
    this._disposed = true;
  }
}

export default Stage;
