/**
 * TypeScript declarations for the Komyo agent-first Browser 3D SDK (`web/stage.js`).
 * Zero external runtime dependencies.
 */

import type { Viewer, World, RotationClip, RotationInterpolation } from './pkg/komyo.js';

/** 3D numeric tuple `[x, y, z]`. */
export type Vec3 = [number, number, number];

/** RGBA numeric tuple `[r, g, b, a]`. */
export type Vec4 = [number, number, number, number];

/** Uniform scalar or per-axis `[sx, sy, sz]` scale. */
export type ScaleInput = number | Vec3;

/**
 * sRGB color input converted automatically to linear RGB.
 * Supports `"#rgb"`, `"#rgba"`, `"#rrggbb"`, `"#rrggbbaa"`, `0xrrggbb`,
 * or `[r, g, b]` / `[r, g, b, a]` (0..1 or 0..255 sRGB; alpha stays linear).
 */
export type ColorInput = string | number | Vec3 | Vec4;

/** Built-in Komyo lighting presets (`0..3`). */
export type LightPreset = 'studio' | 'sunset' | 'moon' | 'ink' | 0 | 1 | 2 | 3;

/** Built-in analytic IBL presets (`0..3`). */
export type IblPreset = 'studio' | 'sky' | 'sunset' | 'night' | 0 | 1 | 2 | 3;

/** Dynamic scene light kind. */
export type LightKind = 'directional' | 'dir' | 'point' | 'spot' | 'area' | 'rect_area' | 'rect';

/** Procedural sky dome mode. */
export type SkyMode = 'backdrop' | 'studio' | 'atmospheric' | 'sunset' | 'night' | 'night_stars' | 'solid';

/** Atmospheric distance/height fog mode. */
export type FogMode = 'none' | 'linear' | 'exp2';

/** Final display tonemapping curve. */
export type TonemapMode = 'aces' | 'agx' | 'neutral' | 'pbr_neutral' | 'reinhard';

/** Built-in seamless procedural PBR texture preset names. */
export type ProceduralTextureName =
  | 'checker'
  | 'brick'
  | 'wood'
  | 'marble'
  | 'brushed_metal'
  | 'carbon_fiber'
  | 'hex_grid'
  | 'concrete';

/** Built-in CSG boolean operation names. */
export type CsgOpName = 'union' | 'subtract' | 'intersect' | 'csg_union' | 'csg_subtract' | 'csg_intersect';

/** All 8 built-in procedural PBR texture preset names. */
export declare const PROCEDURAL_TEXTURES: readonly ProceduralTextureName[];

/** Built-in PBR material preset names (19 presets including physical PBR presets). */
export type MaterialPreset =
  | 'matte'
  | 'metal'
  | 'gold'
  | 'chrome'
  | 'clay'
  | 'unlit'
  | 'glass'
  | 'emissive'
  | 'brushed_titanium'
  | 'matte_clay'
  | 'anodized_dark'
  | 'obsidian'
  | 'ceramic'
  | 'neon_cyan'
  | 'neon_amber'
  | 'car_paint'
  | 'car-paint'
  | 'velvet'
  | 'crystal'
  | 'holographic';

/** Built-in camera framing presets. */
export type CameraPreset = 'auto' | 'hero' | 'iso' | 'front' | 'side' | 'top';

/** Named light preset indices. */
export declare const LIGHT_PRESETS: Readonly<Record<'studio' | 'sunset' | 'moon' | 'ink', 0 | 1 | 2 | 3>>;

/** Named analytic IBL preset indices. */
export declare const IBL_PRESETS: Readonly<Record<'studio' | 'sky' | 'sunset' | 'night', 0 | 1 | 2 | 3>>;

/** Built-in stylized shading modes (`0..4`). */
export type StylizedMode = 'pbr' | 'standard' | 'toon' | 'cel' | 'hologram' | 'holo' | 'water' | 'dissolve' | 0 | 1 | 2 | 3 | 4;

/** Camera control mode (`orbit` or first-person `fly`). */
export type CameraControlMode = 'orbit' | 'fly';

/** 3D transform gizmo manipulation mode. */
export type GizmoMode = 'translate' | 'rotate' | 'scale';

/** Interactive pointer event name for `stage.on` / `stage.off`. */
export type StagePointerEventType =
  | 'pointerenter'
  | 'pointerleave'
  | 'pointerdown'
  | 'pointermove'
  | 'pointerup'
  | 'click'
  | 'drag';

/** Resolved Komyo GPU material record (linear color channels). */
export interface KomyoMaterial {
  name: string;
  base_color: Vec4;
  metallic: number;
  roughness: number;
  emissive: Vec3;
  normal_scale: number;
  alpha_cutoff: number;
  blend: boolean;
  double_sided: boolean;
  unlit: boolean;
  clearcoat: number;
  clearcoat_roughness: number;
  sheen_color: Vec3;
  sheen_roughness: number;
  transmission: number;
  ior: number;
  iridescence: number;
  occlusion_strength: number;
  anisotropy: number;
  anisotropy_rotation: number;
  specular_intensity: number;
  specular_color: Vec3;
  thickness: number;
  attenuation_color: Vec3;
  attenuation_distance: number;
  stylized_mode: number;
  stylized_param: number;
  time_phase: number;
  custom_shader: number | null;
  custom_params: number[];
  base_map: { texture: number; offset: [number, number]; scale: [number, number]; rotation: number } | null;
  texture: ProceduralTextureName | null;
  texture_scale: number;
  texture_size: number;
  texture_seed: number;
}

/** Built-in material preset definitions. */
export declare const MATERIAL_PRESETS: Readonly<Record<Exclude<MaterialPreset, 'car-paint'>, Readonly<Partial<Omit<KomyoMaterial, 'name'>>>>>;

/** Ergonomic material definition or patch (supports physical PBR extensions). */
export interface MaterialPatch {
  preset?: MaterialPreset;
  name?: string;
  /** sRGB color auto-converted to linear RGBA. */
  color?: ColorInput;
  /** Raw linear RGBA factor `[r, g, b, a]`. */
  base_color?: Vec4;
  /** Linear alpha in `[0, 1]`. Automatically enables `blend` when `< 1`. */
  opacity?: number;
  metallic?: number;
  roughness?: number;
  /** Emissive color (hex/int sRGB or linear `[r, g, b]` floats). */
  emissive?: string | number | Vec3;
  emissiveIntensity?: number;
  alphaCutoff?: number;
  alpha_cutoff?: number;
  blend?: boolean;
  doubleSided?: boolean;
  double_sided?: boolean;
  unlit?: boolean;
  normalScale?: number;
  normal_scale?: number;
  clearcoat?: number;
  clearcoatRoughness?: number;
  clearcoat_roughness?: number;
  sheen?: number | string | Vec3;
  sheenColor?: string | number | Vec3;
  sheen_color?: string | number | Vec3;
  sheenRoughness?: number;
  sheen_roughness?: number;
  transmission?: number;
  ior?: number;
  iridescence?: number;
  occlusionStrength?: number;
  occlusion_strength?: number;
  anisotropy?: number;
  aniso?: number;
  anisotropyRotation?: number;
  anisotropy_rotation?: number;
  anisoRot?: number;
  aniso_rot?: number;
  specularIntensity?: number;
  specular_intensity?: number;
  specular?: number;
  specularColor?: string | number | Vec3;
  specular_color?: string | number | Vec3;
  thickness?: number;
  attenuationColor?: string | number | Vec3;
  attenuation_color?: string | number | Vec3;
  attenuation?: string | number | Vec3;
  attenuationDistance?: number;
  attenuation_distance?: number;
  attenuationDist?: number;
  attenuation_dist?: number;
  stylizedMode?: StylizedMode;
  stylized_mode?: StylizedMode;
  style?: StylizedMode;
  stylized?: StylizedMode;
  stylizedParam?: number;
  stylized_param?: number;
  styleParam?: number;
  style_param?: number;
  timePhase?: number;
  time_phase?: number;
  time?: number;
  tex?: ProceduralTextureName | string | null;
  texture?: ProceduralTextureName | string | null;
  texScale?: number;
  tex_scale?: number;
  textureScale?: number;
  texture_scale?: number;
  uvScale?: number;
  uv_scale?: number;
  texSize?: number;
  tex_size?: number;
  textureSize?: number;
  texture_size?: number;
  texSeed?: number;
  tex_seed?: number;
  textureSeed?: number;
  texture_seed?: number;
  customShader?: number | null;
  custom_shader?: number | null;
  shader?: number | null;
  customParams?: number[];
  custom_params?: number[];
  params?: number[];
  baseMap?: number | { texture: number; offset?: [number, number]; scale?: [number, number]; rotation?: number } | null;
  base_map?: number | { texture: number; offset?: [number, number]; scale?: [number, number]; rotation?: number } | null;
}

/** Material input: preset name, hex/int color, or structured material patch. */
export type MaterialInput = MaterialPreset | string | number | MaterialPatch;

/** Procedural primitive shape specifications. */
export type ShapeType =
  | 'box'
  | 'plane'
  | 'sphere'
  | 'cylinder'
  | 'capsule'
  | 'torus'
  | 'cone'
  | 'grid'
  | 'ring'
  | 'octahedron'
  | 'icosahedron'
  | 'roundedBox'
  | 'rounded_box'
  | 'torusKnot'
  | 'torus_knot'
  | 'tube'
  | 'lathe'
  | 'extrude'
  | 'terrain';

export interface BoxShape {
  type: 'box';
  size?: number | Vec3;
  width?: number;
  height?: number;
  depth?: number;
}

export interface PlaneShape {
  type: 'plane';
  size?: number | [number, number];
  width?: number;
  depth?: number;
}

export interface SphereShape {
  type: 'sphere';
  radius?: number;
  segments?: number;
  rings?: number;
}

export interface CylinderShape {
  type: 'cylinder';
  radius?: number;
  radiusTop?: number;
  radiusBottom?: number;
  height?: number;
  segments?: number;
}

export interface CapsuleShape {
  type: 'capsule';
  radius?: number;
  height?: number;
  segments?: number;
}

export interface TorusShape {
  type: 'torus';
  majorRadius?: number;
  minorRadius?: number;
  majorSegments?: number;
  minorSegments?: number;
}

export interface ConeShape {
  type: 'cone';
  radius?: number;
  height?: number;
  segments?: number;
}

export interface GridShape {
  type: 'grid';
  size?: number | [number, number];
  width?: number;
  depth?: number;
  divisions?: number;
}

export interface RingShape {
  type: 'ring';
  innerRadius?: number;
  outerRadius?: number;
  segments?: number;
}

export interface OctahedronShape {
  type: 'octahedron';
  radius?: number;
}

export interface IcosahedronShape {
  type: 'icosahedron';
  radius?: number;
}

export interface RoundedBoxShape {
  type: 'roundedBox' | 'rounded_box';
  size?: number | Vec3;
  width?: number;
  height?: number;
  depth?: number;
  radius?: number;
  segments?: number;
}

export interface TorusKnotShape {
  type: 'torusKnot' | 'torus_knot';
  p?: number;
  q?: number;
  radius?: number;
  tube?: number;
  tubularSegments?: number;
  radialSegments?: number;
}

export interface TubeShape {
  type: 'tube';
  points?: Vec3[];
  pts?: Vec3[];
  radius?: number;
  tubularSegments?: number;
  radialSegments?: number;
  closed?: boolean;
}

export interface LatheShape {
  type: 'lathe';
  points?: Array<[number, number]>;
  pts?: Array<[number, number]>;
  profile?: Array<[number, number]>;
  segments?: number;
}

export interface ExtrudeShape {
  type: 'extrude';
  points?: Array<[number, number]>;
  pts?: Array<[number, number]>;
  polygon?: Array<[number, number]>;
  depth?: number;
  bevel?: number;
  bevelSize?: number;
  bevelSegments?: number;
}

export interface TerrainShape {
  type: 'terrain';
  size?: number;
  divisions?: number;
  divs?: number;
  height?: number;
  heightScale?: number;
  seed?: number;
  octaves?: number;
}

/** Shape shorthand string or parameterized primitive spec. */
export type ShapeSpec =
  | ShapeType
  | BoxShape
  | PlaneShape
  | SphereShape
  | CylinderShape
  | CapsuleShape
  | TorusShape
  | ConeShape
  | GridShape
  | RingShape
  | OctahedronShape
  | IcosahedronShape
  | RoundedBoxShape
  | TorusKnotShape
  | TubeShape
  | LatheShape
  | ExtrudeShape
  | TerrainShape;

/** Transform fields shared by spawn and move calls (no manual 4x4 matrices). */
export interface TransformSpec {
  /** World translation `[x, y, z]`. */
  at?: Vec3;
  /** YXZ Euler rotation in degrees `[pitch, yaw, roll]`. */
  rotDeg?: Vec3;
  /** Non-zero uniform scalar or `[sx, sy, sz]`. */
  scale?: ScaleInput;
  /** Optional world point for the entity `+Z` axis to aim at (or `null` to clear). */
  lookAt?: Vec3 | null;
}

/** Auto-LOD distance/simplify-ratio entry. */
export type LodLevelSpec = [number, number] | { distance?: number; dist?: number; ratio: number };

/** Procedural entity creation spec. */
export interface PrimitiveEntitySpec extends TransformSpec {
  id?: string;
  shape?: ShapeSpec;
  material?: MaterialInput;
  parent?: string | null;
  visible?: boolean;
  lodDistances?: LodLevelSpec[];
  lod_distances?: LodLevelSpec[];
}

/** GLB / VRM actor creation spec. */
export interface GlbEntitySpec extends TransformSpec {
  id?: string;
  /** URL string, `URL`, `ArrayBuffer`, or `Uint8Array` containing a `.glb` asset. */
  glb?: string | URL | ArrayBuffer | Uint8Array;
  /** Enable live skeleton posing and GPU skinning (default `true`). */
  animated?: boolean;
  /** Probe embedded LINEAR rotation clips on load (default `true`). */
  clips?: boolean;
  parent?: string | null;
  visible?: boolean;
}

/** Declarative entity entry inside a `SceneSpec`. */
export type EntitySpec = PrimitiveEntitySpec | (GlbEntitySpec & { glb: string | URL | ArrayBuffer | Uint8Array });

/** Camera configuration input. */
export interface CameraSpec {
  preset?: CameraPreset;
  mode?: 'auto_frame' | 'orbit' | 'look_at';
  eye?: Vec3;
  target?: Vec3;
  fovDeg?: number;
  fov_deg?: number;
  yawDeg?: number;
  yaw_deg?: number;
  pitchDeg?: number;
  pitch_deg?: number;
  distance?: number;
  fill?: number;
}

/** Options for `stage.focus(id, options)`. */
export interface FocusOptions {
  /** Target viewport fill ratio in `(0, 1)` (default `0.72`). */
  fill?: number;
  yawDeg?: number;
  pitchDeg?: number;
  fovDeg?: number;
}

/** Dynamic scene light definition (up to 128 lights, zero shader recompile). */
export interface SceneLightSpec {
  kind?: LightKind;
  type?: LightKind;
  position?: Vec3;
  pos?: Vec3;
  at?: Vec3;
  direction?: Vec3;
  dir?: Vec3;
  color?: string | number | Vec3;
  intensity?: number;
  range?: number;
  innerCone?: number;
  inner_cone?: number;
  innerDeg?: number;
  outerCone?: number;
  outer_cone?: number;
  outerDeg?: number;
  width?: number;
  area_width?: number;
  areaWidth?: number;
  height?: number;
  area_height?: number;
  areaHeight?: number;
  right?: Vec3;
  area_right?: Vec3;
  areaRight?: Vec3;
  up?: Vec3;
  area_up?: Vec3;
  areaUp?: Vec3;
}

/** Resolved scene light record matching Rust `SceneLight`. */
export interface SceneLight {
  kind: 'directional' | 'point' | 'spot' | 'area';
  position: Vec3;
  direction: Vec3;
  color: Vec3;
  intensity: number;
  range: number;
  inner_cone: number;
  outer_cone: number;
  area_width?: number;
  area_height?: number;
  area_right?: Vec3;
  area_up?: Vec3;
}

/** Full environment, multi-light, IBL, fog, sky, bloom, and post-FX configuration. */
export interface EnvironmentConfig {
  lights: SceneLight[];
  ambient_sky: Vec3;
  ambient_ground: Vec3;
  ambient_intensity: number;
  ibl_intensity: number;
  ibl_preset: number;
  fog_mode: 'none' | 'linear' | 'exp2';
  fog_color: Vec3;
  fog_near: number;
  fog_far: number;
  fog_density: number;
  fog_height_falloff: number;
  sky_mode: 'backdrop' | 'atmospheric' | 'sunset' | 'night_stars' | 'solid';
  sky_color: Vec3;
  sun_direction: Vec3;
  bloom_intensity: number;
  bloom_threshold: number;
  bloom_radius: number;
  tonemap: 'aces' | 'agx' | 'neutral' | 'reinhard';
  exposure: number;
  vignette: number;
  chromatic_aberration: number;
  ssao_intensity: number;
  ssao_radius: number;
  dof_focus: number;
  dof_aperture: number;
  dof_max_blur: number;
  shadow_softness: number;
  saturation: number;
  contrast: number;
  temperature: number;
  fxaa: boolean;
  clip_planes: Vec4[];
  hdr_env_texture: number | null;
  hdr_env_intensity: number;
  hdr_env_rotation: number;
  shadow_map_size: 512 | 1024 | 2048;
  spot_shadow_index: number | null;
  shadow_cascades: 1 | 3;
  point_shadow_index: number | null;
  ssr_intensity: number;
  ssr_max_steps: number;
  oit_enabled: boolean;
  bloom_mip_levels: number;
}

/** Partial camelCase or snake_case patch accepted by `stage.setEnvironment`. */
export interface EnvironmentPatch {
  lights?: SceneLightSpec[];
  ambientSky?: string | number | Vec3;
  ambient_sky?: string | number | Vec3;
  ambientGround?: string | number | Vec3;
  ambient_ground?: string | number | Vec3;
  ambientIntensity?: number;
  ambient_intensity?: number;
  iblIntensity?: number;
  ibl_intensity?: number;
  iblPreset?: IblPreset;
  ibl_preset?: IblPreset;
  fogMode?: FogMode;
  fog_mode?: FogMode;
  fogColor?: string | number | Vec3;
  fog_color?: string | number | Vec3;
  fogNear?: number;
  fog_near?: number;
  fogFar?: number;
  fog_far?: number;
  fogDensity?: number;
  fog_density?: number;
  fogHeightFalloff?: number;
  fog_height_falloff?: number;
  skyMode?: SkyMode;
  sky_mode?: SkyMode;
  skyColor?: string | number | Vec3;
  sky_color?: string | number | Vec3;
  sunDirection?: Vec3;
  sun_direction?: Vec3;
  bloomIntensity?: number;
  bloom_intensity?: number;
  bloomThreshold?: number;
  bloom_threshold?: number;
  bloomRadius?: number;
  bloom_radius?: number;
  tonemap?: TonemapMode;
  exposure?: number;
  vignette?: number;
  chromaticAberration?: number;
  chromatic_aberration?: number;
  chromatic?: number;
  ssaoIntensity?: number;
  ssao_intensity?: number;
  ssaoRadius?: number;
  ssao_radius?: number;
  dofFocus?: number;
  dof_focus?: number;
  dofAperture?: number;
  dof_aperture?: number;
  dofMaxBlur?: number;
  dof_max_blur?: number;
  shadowSoftness?: number;
  shadow_softness?: number;
  saturation?: number;
  contrast?: number;
  temperature?: number;
  fxaa?: boolean;
  clipPlanes?: Vec4[] | Float32Array;
  clip_planes?: Vec4[] | Float32Array;
  hdrEnvTexture?: number | null;
  hdr_env_texture?: number | null;
  hdrEnvIntensity?: number;
  hdr_env_intensity?: number;
  hdrEnvRotation?: number;
  hdr_env_rotation?: number;
  shadowMapSize?: 512 | 1024 | 2048;
  shadow_map_size?: 512 | 1024 | 2048;
  spotShadowIndex?: number | null;
  spot_shadow_index?: number | null;
  shadowCascades?: 1 | 3;
  shadow_cascades?: 1 | 3;
  pointShadowIndex?: number | null;
  point_shadow_index?: number | null;
  ssrIntensity?: number;
  ssr_intensity?: number;
  ssrMaxSteps?: number;
  ssr_max_steps?: number;
  oitEnabled?: boolean;
  oit_enabled?: boolean;
  bloomMipLevels?: number;
  bloom_mip_levels?: number;
}

export interface SsaoOptions {
  intensity?: number;
  radius?: number;
}

export interface DofOptions {
  focus?: number;
  aperture?: number;
  maxBlur?: number;
  max_blur?: number;
}

export interface ColorGradeOptions {
  saturation?: number;
  contrast?: number;
  temperature?: number;
}

export interface SkyOptions {
  mode?: SkyMode;
  color?: string | number | Vec3;
  sunDirection?: Vec3;
  sun?: Vec3;
}

export interface FogOptions {
  mode?: FogMode;
  color?: string | number | Vec3;
  near?: number;
  far?: number;
  density?: number;
  heightFalloff?: number;
  height_falloff?: number;
}

export interface BloomOptions {
  intensity?: number;
  threshold?: number;
  radius?: number;
  mips?: number;
  mipLevels?: number;
  bloom_mip_levels?: number;
}

export interface TonemapOptions {
  mode?: TonemapMode;
  exposure?: number;
  vignette?: number;
  chromatic?: number;
  chromaticAberration?: number;
}

/** SAH-BVH raycast / screen-pick intersection record. */
export interface RayHit {
  instance: number;
  geometry: number;
  triangle: number;
  distance: number;
  point: Vec3;
  normal: Vec3;
  barycentric: [number, number];
  front_face: boolean;
  /** Owning Stage entity ID when mapped to a Stage entity, else `null`. */
  entity: string | null;
}

export interface PickOptions {
  /** Treat `(px, py)` directly as NDC in `[-1, 1]`. */
  ndc?: boolean;
  /** Treat `(px, py)` as CSS pixels rather than canvas backing pixels. */
  css?: boolean;
}

/** Rust SoA particle emitter configuration. */
export interface ParticleEmitterConfig {
  origin?: Vec3;
  at?: Vec3;
  spread?: Vec3;
  velocity?: Vec3;
  velocityJitter?: Vec3;
  velocity_jitter?: Vec3;
  gravity?: Vec3;
  drag?: number;
  turbulence?: number;
  rate?: number;
  lifetime?: number | [number, number];
  size?: number | [number, number];
  colorStart?: ColorInput;
  color_start?: ColorInput;
  colorEnd?: ColorInput;
  color_end?: ColorInput;
  maxParticles?: number;
  max_particles?: number;
  seed?: number;
  additive?: boolean;
  burst?: number;
  floorY?: number | null;
  floor_y?: number | null;
  restitution?: number;
  attractorPos?: Vec3;
  attractor_pos?: Vec3;
  attractorStrength?: number;
  attractor_strength?: number;
}

/** Rigid-body collider shape for built-in Rust physics. */
export type ColliderShapeSpec =
  | 'sphere'
  | 'box'
  | { type: 'sphere'; radius?: number }
  | { type: 'box'; half_extents?: Vec3; halfExtents?: Vec3 };

/** Rigid-body descriptor accepted by `stage.createPhysics` and `stage.addPhysicsBodies`. */
export interface RigidBodyDescSpec {
  position?: Vec3;
  pos?: Vec3;
  at?: Vec3;
  velocity?: Vec3;
  vel?: Vec3;
  rotation?: Vec4;
  rotDeg?: Vec3;
  angularVelocity?: Vec3;
  angular_velocity?: Vec3;
  shape?: ColliderShapeSpec;
  radius?: number;
  halfExtents?: Vec3;
  half_extents?: Vec3;
  mass?: number;
  restitution?: number;
  friction?: number;
  linearDamping?: number;
  linear_damping?: number;
  angularDamping?: number;
  angular_damping?: number;
}

/** Built-in deterministic Rust rigid-body physics configuration. */
export interface PhysicsConfigSpec {
  gravity?: Vec3;
  floorY?: number | null;
  floor_y?: number | null;
  floorRestitution?: number;
  floor_restitution?: number;
  floorFriction?: number;
  floor_friction?: number;
  boundsMin?: Vec3 | null;
  bounds_min?: Vec3 | null;
  boundsMax?: Vec3 | null;
  bounds_max?: Vec3 | null;
  cellSize?: number;
  cell_size?: number;
  substeps?: number;
  scaleByShape?: boolean;
  scale_by_shape?: boolean;
  instanceOffset?: number;
  instance_offset?: number;
  instanceIndices?: number[];
  instance_indices?: number[];
  bodies?: RigidBodyDescSpec[];
  planes?: Array<{ normal?: Vec3; offset?: number; restitution?: number; friction?: number }>;
}

/** Step statistics returned by `stage.stepPhysics` and `stage.settlePhysics`. */
export interface PhysicsStats {
  body_count: number;
  dynamic_count: number;
  contacts_resolved: number;
  sleeping_count: number;
  total_kinetic_energy: number;
}

/** Optional overrides for pure-Rust Monte Carlo path tracing (`stage.renderPathTraced`). */
export interface PathTraceOptions {
  eye?: Vec3;
  target?: Vec3;
  fovDeg?: number;
  fov_deg?: number;
  maxBounces?: number;
  max_bounces?: number;
  denoise?: boolean;
  seed?: number;
  aperture?: number;
  focusDist?: number;
  focus_dist?: number;
}

/** Complete declarative initial scene specification passed to `Stage.boot`. */
export interface SceneSpec {
  light?: LightPreset;
  wireframe?: boolean;
  camera?: CameraPreset | CameraSpec;
  environment?: EnvironmentPatch;
  lights?: SceneLightSpec[];
  sky?: SkyMode | SkyOptions;
  fog?: FogMode | FogOptions;
  bloom?: boolean | number | BloomOptions;
  tonemap?: TonemapMode | TonemapOptions;
  ibl?: IblPreset | { preset?: IblPreset; intensity?: number };
  ssao?: boolean | number | SsaoOptions;
  dof?: boolean | number | DofOptions;
  colorGrade?: ColorGradeOptions;
  grade?: ColorGradeOptions;
  fxaa?: boolean;
  shadowSoftness?: number;
  shadow_softness?: number;
  clipPlanes?: Vec4[];
  clip_planes?: Vec4[];
  shadowMapSize?: 512 | 1024 | 2048;
  shadow_map_size?: 512 | 1024 | 2048;
  spotShadowIndex?: number | null;
  spot_shadow_index?: number | null;
  hdrStudio?: boolean;
  hdr_studio?: boolean;
  entities?: EntitySpec[];
}

/** Waypoint accepted by `CameraControls.playPath`. */
export type CameraWaypoint =
  | Vec3
  | { eye: Vec3; target?: Vec3; fovDeg?: number }
  | { position: Vec3; target?: Vec3; fovDeg?: number }
  | { target: Vec3; distance: number; yaw?: number; pitch?: number; yawDeg?: number; pitchDeg?: number; fovDeg?: number };

export interface CameraFocusOptions {
  duration?: number;
  easing?: 'linear' | 'smoothstep' | 'smootherstep' | 'cubic';
  fovDeg?: number;
  yawDeg?: number;
  pitchDeg?: number;
  onComplete?: () => void;
}

export interface CameraPathOptions {
  duration?: number;
  loop?: boolean;
  alpha?: number;
  easing?: 'linear' | 'smoothstep' | 'smootherstep' | 'cubic';
  lookAhead?: number;
  onComplete?: () => void;
}

export interface CameraControlsState {
  mode: CameraControlMode;
  eye: Vec3;
  target: Vec3;
  distance: number;
  yaw: number;
  pitch: number;
  yawDeg: number;
  pitchDeg: number;
  fovDeg: number;
  near: number;
  far: number;
}

/** Interactive camera control options (`CameraControls` / `stage.attachControls`). */
export interface ControlsOptions {
  mode?: CameraControlMode;
  enabled?: boolean;
  orbit?: boolean;
  pan?: boolean;
  zoom?: boolean;
  fly?: boolean;
  arrowKeys?: boolean;
  doubleClickFocus?: boolean;
  cancelPathOnInput?: boolean;
  autoNearFar?: boolean;
  damping?: number;
  spring?: boolean;
  orbitSpeed?: number;
  lookSpeed?: number;
  panSpeed?: number;
  zoomSpeed?: number;
  flySpeed?: number;
  flyBoost?: number;
  minDistance?: number;
  maxDistance?: number;
  minPitch?: number;
  maxPitch?: number;
  eye?: Vec3;
  target?: Vec3;
  distance?: number;
  yaw?: number;
  yawDeg?: number;
  pitch?: number;
  pitchDeg?: number;
  fovDeg?: number;
  near?: number;
  far?: number;
  stage?: Stage;
  ControlsClass?: typeof CameraControls;
  onPick?: (px: number, py: number, event: MouseEvent) => RayHit | null;
  onChange?: (controls: CameraControls) => void;
}

/** Zero-dependency damped camera controller + centripetal Catmull-Rom cinematic rail. */
export declare class CameraControls {
  canvas: HTMLCanvasElement | null;
  mode: CameraControlMode;
  enabled: boolean;
  orbit: boolean;
  pan: boolean;
  zoom: boolean;
  fly: boolean;
  damping: number;
  spring: boolean;
  target: Vec3;
  eye: Vec3;
  distance: number;
  yaw: number;
  pitch: number;
  fovDeg: number;
  near: number;
  far: number;
  readonly isPlayingPath: boolean;
  readonly pathProgress: number;
  readonly isTweening: boolean;
  constructor(canvasOrStage?: HTMLCanvasElement | Stage | null, options?: ControlsOptions);
  setMode(mode: CameraControlMode): this;
  getMode(): CameraControlMode;
  setKey(code: string, pressed?: boolean): this;
  setEnabled(enabled: boolean): this;
  saveHome(): this;
  reset(duration?: number): this;
  syncFromStage(stage?: Stage, immediate?: boolean): this;
  setState(spec: Partial<CameraControlsState>, immediate?: boolean): this;
  getState(): CameraControlsState;
  focus(target?: Vec3, distance?: number, yaw?: number, pitch?: number, opts?: CameraFocusOptions): this;
  focus(options: { target?: Vec3; distance?: number; yaw?: number; pitch?: number } & CameraFocusOptions): this;
  playPath(waypoints: CameraWaypoint[], options?: CameraPathOptions): this;
  pausePath(): this;
  resumePath(): this;
  stopPath(): this;
  lookBy(deltaYaw: number, deltaPitch: number): this;
  moveFly(forward?: number, right?: number, up?: number, dt?: number, boost?: boolean): this;
  orbitBy(deltaYaw: number, deltaPitch: number): this;
  panBy(rightUnits: number, upUnits: number): this;
  zoomBy(factor: number): this;
  update(dt?: number): boolean;
  applyToStage(stage?: Stage): this;
  writeCameraView(out19?: Float32Array, aspect?: number): Float32Array;
  dispose(): void;
}

/** First-person WASD/QE + mouse-look camera controls (`CameraControls` with `mode: 'fly'`). */
export declare class FlyControls extends CameraControls {
  constructor(canvasOrStage?: HTMLCanvasElement | Stage | null, options?: ControlsOptions);
}

/** Options for `TransformGizmo` / `stage.attachGizmo`. */
export interface TransformGizmoOptions {
  mode?: GizmoMode;
  size?: number;
  slot?: number;
}

/** Result returned by `TransformGizmo.dragTo`. */
export interface GizmoDragResult {
  axis: 'x' | 'y' | 'z';
  delta: number;
  at: Vec3;
  rotDeg: Vec3;
  scale: Vec3;
}

/** Interactive 3D RGB axis transform gizmo rendered via native GPU lines. */
export declare class TransformGizmo {
  readonly stage: Stage;
  mode: GizmoMode;
  size: number;
  slot: number;
  entityId: string | null;
  constructor(stage: Stage, options?: TransformGizmoOptions);
  attach(entityId: string): this;
  detach(): this;
  setMode(mode: GizmoMode): this;
  setSize(size: number): this;
  hitAxis(ndcX: number, ndcY: number): 'x' | 'y' | 'z' | null;
  beginDrag(ndcX: number, ndcY: number, axisOverride?: 'x' | 'y' | 'z' | null): 'x' | 'y' | 'z' | null;
  dragTo(ndcX: number, ndcY: number): GizmoDragResult | null;
  endDrag(): this;
  update(): this;
  dispose(): void;
}

/** Options for `stage.loadHdr` and `stage.setStudioHdr`. */
export interface HdrOptions {
  intensity?: number;
  rotation?: number;
  rot?: number;
}

/** Options for `stage.addLabel`. */
export interface LabelOptions {
  fontSize?: number;
  font?: string;
  color?: string;
  background?: string;
  bg?: string;
  borderColor?: string;
  size?: number;
  width?: number;
  height?: number;
}

/** Handle returned by `stage.addLabel`. */
export interface LabelHandle {
  readonly id: string;
  readonly texId: number;
  readonly slot: number;
  readonly width: number;
  readonly height: number;
  update(nextText: string, nextAt?: Vec3, nextOpts?: LabelOptions): LabelHandle;
}

/** Event payload delivered to `stage.on(...)` pointer listeners and returned by `stage.dispatchPointer`. */
export interface StagePointerEvent {
  type: StagePointerEventType | string;
  entity: string | null;
  hit: RayHit | null;
  clientX: number;
  clientY: number;
  px: number;
  py: number;
  ndcX: number;
  ndcY: number;
  dx?: number;
  dy?: number;
  totalDx?: number;
  totalDy?: number;
  [key: string]: unknown;
}

/** Minimal Komyo WASM module interface accepted via `BootOptions.pkg`. */
export interface KomyoPkgModule {
  default?: (moduleOrPath?: unknown) => Promise<unknown>;
  Viewer: typeof Viewer;
  World: typeof World;
  RotationClip?: typeof RotationClip;
  RotationInterpolation?: typeof RotationInterpolation;
  meshOp?: (opJson: string, verticesA: Float32Array, indicesA: Uint32Array, verticesB: Float32Array, indicesB: Uint32Array) => [Float32Array, Uint32Array];
  proceduralTexture?: (kind: string, size: number, seed: number) => [Uint8Array, Uint8Array, Uint8Array];
}

/** Options for `Stage.boot`. */
export interface BootOptions {
  /** Pre-imported `./pkg/komyo.js` module (skips dynamic import). */
  pkg?: KomyoPkgModule;
  /** Custom URL for `./pkg/komyo.js` when `pkg` is omitted. */
  pkgUrl?: string;
  /** Custom URL or bytes passed to `init(wasmUrl)`. */
  wasmUrl?: RequestInfo | URL | BufferSource | WebAssembly.Module;
  /** Skip calling `pkg.default()` if WASM was already initialized by the caller. */
  skipInit?: boolean;
  /** Maximum device pixel ratio cap (default `2`). */
  maxDpr?: number;
  /** Enable interactive orbit/pan/zoom controls (default `false` for deterministic agent use). */
  controls?: boolean | ControlsOptions;
  /** Attach `ResizeObserver` and window resize sync (default `true`). */
  autoResize?: boolean;
  /** Render the initial frame immediately during boot (default `true`). */
  autoRender?: boolean;
}

/** Machine-readable structured error returned by `StageError` and failed `stage.apply()`. */
export interface StageErrorInfo {
  code: string;
  index: number;
  path: string;
  message: string;
  hint: string;
}

/** Structured error thrown by imperative Stage methods. */
export declare class StageError extends Error implements StageErrorInfo {
  readonly code: string;
  index: number;
  readonly path: string;
  readonly hint: string;
  constructor(
    code: string,
    message: string,
    options?: { index?: number; path?: string; hint?: string },
  );
  toJSON(): StageErrorInfo;
}

/** Snap direction for `stage.snapTo` and `snap_to` ops. */
export type SnapSide = 'top' | 'bottom' | 'left' | 'right' | 'front' | 'back';

/** Transactional operations accepted by `stage.apply(ops)`. */
export type StageOp =
  | ({ op: 'spawn'; id: string; shape?: ShapeSpec; material?: MaterialInput; glb?: Uint8Array; animated?: boolean; clips?: boolean } & TransformSpec)
  | ({ op: 'move' | 'rotate_deg' | 'scale' | 'look_at'; id: string; target?: Vec3 } & TransformSpec)
  | { op: 'material' | 'set_material'; id: string; material?: MaterialInput; patch?: MaterialInput; [key: string]: unknown }
  | ({ op: 'camera' | 'set_camera'; camera?: CameraPreset | CameraSpec } & CameraSpec)
  | ({ op: 'focus'; id?: string | null } & FocusOptions)
  | { op: 'light' | 'set_light'; preset?: LightPreset; light?: LightPreset }
  | ({ op: 'environment' | 'set_environment'; environment?: EnvironmentPatch } & EnvironmentPatch)
  | ({ op: 'add_light' | 'addLight'; light?: SceneLightSpec } & SceneLightSpec)
  | { op: 'clear_lights' | 'clearLights' }
  | ({ op: 'sky' | 'set_sky'; mode?: SkyMode; sky?: SkyMode } & SkyOptions)
  | ({ op: 'fog' | 'set_fog'; fog?: FogMode | FogOptions } & FogOptions)
  | ({ op: 'bloom' | 'set_bloom'; bloom?: boolean | number | BloomOptions } & BloomOptions)
  | ({ op: 'tonemap' | 'set_tonemap'; mode?: TonemapMode; tonemap?: TonemapMode } & TonemapOptions)
  | { op: 'ibl' | 'set_ibl'; preset?: IblPreset; ibl?: IblPreset; intensity?: number }
  | ({ op: 'ssao' | 'set_ssao'; ssao?: boolean | number | SsaoOptions } & SsaoOptions)
  | ({ op: 'dof' | 'set_dof'; dof?: boolean | number | DofOptions } & DofOptions)
  | ({ op: 'grade' | 'color_grade' | 'set_color_grade'; grade?: ColorGradeOptions; colorGrade?: ColorGradeOptions } & ColorGradeOptions)
  | { op: 'fxaa' | 'set_fxaa'; enabled?: boolean; fxaa?: boolean; value?: boolean }
  | { op: 'shadow_softness' | 'set_shadow_softness'; softness?: number; shadowSoftness?: number; shadow_softness?: number; value?: number }
  | { op: 'wireframe'; enabled?: boolean; value?: boolean; wireframe?: boolean }
  | { op: 'play'; id: string; clip?: number | string; loop?: boolean; speed?: number; time?: number; crossfade?: number }
  | { op: 'setBone'; id: string; bone?: string | number; pitchDeg?: number; yawDeg?: number; rollDeg?: number; reset?: boolean }
  | { op: 'align_y0' | 'alignY0'; id: string }
  | { op: 'snap_to' | 'snapTo'; id: string; target: string; side?: SnapSide }
  | { op: 'place_on' | 'placeOn'; id: string; target: string }
  | { op: 'subdivide'; id: string; levels?: number }
  | { op: 'simplify'; id: string; ratio?: number }
  | { op: 'smooth'; id: string; iterations?: number; iters?: number; lambda?: number }
  | { op: 'csg'; id: string; mode?: CsgOpName; csgOp?: CsgOpName; csg_op?: CsgOpName; a: string; b: string; resolution?: number; res?: number }
  | { op: 'settle_physics' | 'settlePhysics'; steps?: number; dt?: number }
  | { op: 'parent'; id: string; parent: string | null }
  | { op: 'unparent'; id: string }
  | { op: 'visible' | 'set_visible' | 'setVisible'; id: string; visible: boolean }
  | { op: 'clip_planes' | 'set_clip_planes' | 'clipPlanes'; planes: Vec4[] }
  | { op: 'hdr_studio' | 'hdrStudio'; intensity?: number; rotation?: number; rot?: number }
  | { op: 'shadow_size' | 'set_shadow_size' | 'shadowSize'; size: 512 | 1024 | 2048 }
  | { op: 'spot_shadow' | 'set_spot_shadow' | 'spotShadow'; index: number | null }
  | { op: 'area_light' | 'areaLight'; at?: Vec3; pos?: Vec3; dir?: Vec3; right?: Vec3; up?: Vec3; width?: number; height?: number; color?: ColorInput; intensity?: number }
  | { op: 'shadow_cascades' | 'shadowCascades'; count?: 1 | 3; cascades?: 1 | 3 }
  | { op: 'point_shadow' | 'pointShadow'; index: number | null }
  | { op: 'ssr'; intensity?: number; maxSteps?: number; max_steps?: number }
  | { op: 'oit'; enabled?: boolean; value?: boolean }
  | { op: 'bloom_mip_levels' | 'bloomMips'; levels?: number; mips?: number }
  | { op: 'set_custom_shader' | 'setCustomShader'; slot: number; graph?: KslGraph | string; shader?: KslGraph | string }
  | { op: 'clear_custom_shader' | 'clearCustomShader'; slot: number }
  | { op: 'set_post_shader' | 'setPostShader'; graph?: KslGraph | string | null; shader?: KslGraph | string | null }
  | { op: 'lod' | 'set_lod' | 'setLod'; id: string; levels: LodLevelSpec[] }
  | { op: 'remove'; id: string };

/** Result of transactional `stage.apply(ops)`. */
export type ApplyResult =
  | { ok: true; applied: number; report: StageReport }
  | { ok: false; error: StageErrorInfo };

/** Playback options for `actor.play` and `actor.crossfade`. */
export interface PlayOptions {
  loop?: boolean;
  speed?: number;
  time?: number;
}

/** Local Euler angle offset in degrees composed onto a bone's authored rest rotation. */
export interface BoneAngles {
  pitchDeg?: number;
  yawDeg?: number;
  rollDeg?: number;
}

/** Embedded rotation clip metadata on a loaded GLB actor. */
export interface ClipMetadata {
  index: number;
  name: string;
  duration: number;
}

/** Fluent handle returned by `stage.add(...)` and primitive shorthands. */
export interface EntityHandle {
  readonly id: string;
  readonly kind: 'primitive';
  move(patch: TransformSpec): Stage;
  material(patch: MaterialInput): Stage;
  parent(parentId: string | null): Stage;
  unparent(): Stage;
  setVisible(visible: boolean): Stage;
  setLod(levels: LodLevelSpec[]): Stage;
  focus(options?: FocusOptions): Stage;
  remove(): Stage;
}

/** Rich actor handle returned by `stage.addGlb(...)`. */
export interface ActorHandle {
  readonly id: string;
  readonly kind: 'glb';
  /** Humanoid bone name to glTF node index map (empty if non-VRM). */
  readonly bones: Readonly<Record<string, number>>;
  /** All glTF node names in node order. */
  readonly nodeNames: readonly string[];
  /** Successfully decoded embedded LINEAR rotation clips. */
  readonly clips: readonly ClipMetadata[];
  /** Non-fatal animation probe warnings. */
  readonly warnings: readonly string[];
  /** Number of glTF 2.0 morph targets on this actor (0 if none). */
  readonly morphTargetCount: number;
  play(clipIndexOrName?: number | string, options?: PlayOptions): ActorHandle;
  crossfade(toClipIndexOrName: number | string, duration?: number, options?: Omit<PlayOptions, 'time'>): ActorHandle;
  stop(): ActorHandle;
  setBone(boneNameOrIndex: string | number, angles: BoneAngles): ActorHandle;
  resetPose(): ActorHandle;
  setMorphWeights(weights: Float32Array | number[]): ActorHandle;
  move(patch: TransformSpec): ActorHandle;
  material(patch: MaterialInput): ActorHandle;
  focus(options?: FocusOptions): ActorHandle;
  remove(): void;
}

/** Per-entity spatial projection report from `stage.inspect()`. */
export interface EntityReport {
  id: string;
  kind: 'primitive' | 'glb';
  parent: string | null;
  visible: boolean;
  effectiveVisible: boolean;
  worldMin: Vec3;
  worldMax: Vec3;
  center: Vec3;
  distance: number;
  /** Clamped normalized viewport box `[x0, y0, x1, y1]` in `[0, 1]`, or `null` if offscreen. */
  screenBox: [number, number, number, number] | null;
  /** Percentage of viewport area covered by `screenBox` (`0..100`). */
  coveragePct: number;
  inView: boolean;
  clipped: boolean;
  behindCamera: boolean;
  /** Available bone names (humanoid names if present, otherwise node names) for rigged actors. */
  bones?: string[];
}

export type DiagnosticCode =
  | 'OFFSCREEN_ENTITY'
  | 'CLIPPED_SUBJECT'
  | 'TINY_SUBJECT'
  | 'OVERSIZED_SUBJECT'
  | 'CAMERA_INSIDE_BOUNDS'
  | 'CPU_SKINNING_FALLBACK'
  | 'EMPTY_STAGE';

/** Automated spatial or render health diagnostic. */
export interface StageDiagnostic {
  code: DiagnosticCode;
  severity: 'error' | 'warn' | 'info';
  entity: string | null;
  message: string;
  fix: string;
}

/** Compact JSON-serializable report returned by `stage.inspect()`. */
export interface StageReport {
  backend: string;
  viewport: [number, number];
  draws: number;
  triangles: number;
  instances: number;
  materials: number;
  paletteBytes: number;
  warnings: string[];
  camera: {
    eye: Vec3;
    target: Vec3;
    fovDeg: number;
  };
  entities: EntityReport[];
  diagnostics: StageDiagnostic[];
}

/** Verification expectations for `stage.verify(expectations)`. */
export interface VerifyExpectations {
  /** Entity IDs required to be in view. */
  expectVisible?: string[];
  /** Minimum viewport coverage percentage (global number or per-entity map). */
  minCoverage?: number | Record<string, number>;
  /** Maximum number of viewport-clipped entities allowed. */
  maxClipped?: number;
  /** Perform pixel readback and verify the rendered frame is non-blank. */
  nonBlank?: boolean;
  /** Advance time and verify rendered pixels change. */
  checkMotion?: boolean | { dt?: number; minChangedPixels?: number };
}

/** Single verification assertion record. */
export interface VerifyCheck {
  name: string;
  pass: boolean;
  message: string;
  detail?: Record<string, number>;
}

/** Result returned by `stage.verify()`. */
export interface VerifyResult {
  pass: boolean;
  checks: VerifyCheck[];
  diagnostics: StageDiagnostic[];
  report: StageReport;
}

/** Options for `stage.snapshot()`. */
export interface SnapshotOptions {
  format?: 'blob' | 'dataUrl' | 'dataURL';
  mimeType?: string;
  quality?: number;
}

/** Options for `stage.scatter()`. */
export interface ScatterOptions {
  count?: number;
  radius?: number;
  seed?: number;
  center?: Vec3;
  idPrefix?: string;
  alignY0?: boolean;
  randomYaw?: boolean;
  scaleRange?: [number, number];
  syncGpu?: boolean;
}

/** Topology inspection report returned by `stage.checkManifold` and `checkManifoldMesh`. */
export interface TopologyReport {
  vertices: number;
  triangles: number;
  edges: number;
  boundaryEdges: number;
  nonManifoldEdges: number;
  degenerateTriangles: number;
  watertight: boolean;
  signedVolume: number;
  boundsMin: Vec3;
  boundsMax: Vec3;
  centroid: Vec3;
}

/** Content-addressed revision record returned by `stage.commit` and `stage.history`. */
export interface RevisionRecord {
  rev: string;
  parent: string | null;
  label: string;
  bytes: number;
  entityCount: number;
  current?: boolean;
}

/** Result of `stage.revert(rev)`. */
export interface RevertResult {
  ok: true;
  rev: string;
  restored: true;
  elapsedMs: number;
}

/** Semantic diff returned by `stage.diff(revA, revB)`. */
export interface RevisionDiff {
  from: string;
  to: string;
  added: string[];
  removed: string[];
  moved: string[];
  materialChanged: string[];
  cameraChanged: boolean;
  lightChanged: boolean;
}

/** Single invariant result inside `OracleReport`. */
export interface OracleCheck {
  name:
    | 'non_empty'
    | 'finite_geometry'
    | 'framing_in_view'
    | 'framing_unclipped'
    | 'coverage_band'
    | 'exposure_ok'
    | 'contrast_ok'
    | 'ground_contact'
    | 'manifold_clean';
  pass: boolean;
  message: string;
  hint: string | null;
}

/** Options for the 9-check render and geometry oracle (`stage.oracle`). */
export interface OracleOptions {
  strict?: boolean;
  focusEntity?: string | null;
  /** Minimum subject coverage (fraction 0..1 or percentage 0..100, default 8%). */
  minCoverage?: number;
  /** Maximum subject coverage (fraction 0..1 or percentage 0..100, default 92%). */
  maxCoverage?: number;
  groundedEntities?: string[];
  checkManifold?: boolean;
  minLuma?: number;
  maxBlownWhitePct?: number;
  minContrast?: number;
}

/** 9-invariant strict oracle report returned by `stage.oracle()`. */
export interface OracleReport {
  pass: boolean;
  strict: boolean;
  passed: number;
  total: number;
  checks: OracleCheck[];
  metrics: {
    meanLuma: number;
    blownPct: number;
    lumaRange: number;
    opaqueRatio: number;
    coveragePct: number;
  };
}

/** Options for `stage.eval(pipeScript, options)`. */
export interface EvalPipeOptions {
  render?: boolean;
  commit?: boolean | string;
  strict?: boolean;
  focusEntity?: string | null;
}

/** Structured error returned when `stage.eval()` fails and rolls back. */
export interface PipeErrorInfo {
  code: string;
  line: number;
  col: number;
  path: string;
  message: string;
  hint: string;
}

/** Result returned by transactional `stage.eval(pipeScript)`. */
export type EvalPipeResult =
  | {
      ok: true;
      entitiesCreated: string[];
      assertionsPassed: number;
      lighting: string | null;
      cameraFramed: boolean;
      warnings: string[];
      topology: Array<[string, TopologyReport]>;
      rev?: string;
      oracle?: OracleReport;
      report: StageReport;
    }
  | { ok: false; error: PipeErrorInfo };

/** Options for `stage.contactSheet()`. */
export interface ContactSheetOptions extends SnapshotOptions {
  target?: string | null;
  fill?: number;
  cellWidth?: number;
  cellHeight?: number;
  labels?: [string, string, string, string];
}

/** Convert a single sRGB channel `[0, 1]` to linear light. */
export declare function srgbToLinear(c: number): number;

/** Parse `#hex`, `0xrrggbb`, or `[r, g, b, a?]` sRGB color to linear RGBA `[r, g, b, a]`. */
export declare function parseColor(input: ColorInput, path?: string): Vec4;

/** Synchronous pure-JS FIPS 180-4 SHA-256 hex digest. */
export declare function sha256Hex(input: string | Uint8Array | ArrayBuffer): string;

/** Return compact ~450-token Komyo-Pipe DSL reference for LLM system prompts. */
export declare function pipeSpecCompact(): string;

/** Inspect mesh watertightness, boundary/non-manifold edges, and signed volume. */
export declare function checkManifoldMesh(
  mesh: { vertices: Float32Array; indices: Uint32Array },
  eps?: number,
): TopologyReport;

/**
 * Parallel multi-threaded GLB loader using `World.extractGlbImages` +
 * `Promise.all(createImageBitmap + OffscreenCanvas)` + `world.addGlbPredecoded`.
 */
export declare function addGlbAsync(
  world: World,
  bytes: Uint8Array | ArrayBuffer | ArrayBufferView,
  root?: Float32Array | number[],
  rigged?: boolean,
  options?: { maxEdge?: number; WorldClass?: typeof World },
): Promise<number>;

/** KSL shader expression node produced by `KSL.*` builders. */
export interface KslExpr {
  readonly _ksl: true;
  readonly x: KslExpr;
  readonly y: KslExpr;
  readonly z: KslExpr;
  readonly w: KslExpr;
  readonly xy: KslExpr;
  readonly xz: KslExpr;
  readonly yz: KslExpr;
  readonly xyz: KslExpr;
  readonly rgb: KslExpr;
  add(b: KslInput): KslExpr;
  sub(b: KslInput): KslExpr;
  mul(b: KslInput): KslExpr;
  div(b: KslInput): KslExpr;
  pow(b: KslInput): KslExpr;
  mod(b: KslInput): KslExpr;
  min(b: KslInput): KslExpr;
  max(b: KslInput): KslExpr;
  clamp(lo: KslInput, hi: KslInput): KslExpr;
  mix(b: KslInput, t: KslInput): KslExpr;
  step(edge: KslInput): KslExpr;
  dot(b: KslInput): KslExpr;
  cross(b: KslInput): KslExpr;
  reflect(n: KslInput): KslExpr;
  sin(): KslExpr;
  cos(): KslExpr;
  abs(): KslExpr;
  fract(): KslExpr;
  floor(): KslExpr;
  sqrt(): KslExpr;
  exp(): KslExpr;
  neg(): KslExpr;
  oneMinus(): KslExpr;
  normalize(): KslExpr;
  length(): KslExpr;
  swizzle(mask: string): KslExpr;
}

export type KslInput = KslExpr | number | [number, number] | Vec3 | Vec4;

export interface KslGraph {
  name: string;
  kind: 'material' | 'post';
  nodes: Array<{ id: string; op: Record<string, unknown> }>;
  outputs: Record<string, string>;
}

/** Fluent Komyo Shader Language (KSL) node-graph builder compiling to GLSL 300 es + WGSL. */
export declare const KSL: Readonly<{
  worldPos(): KslExpr;
  localPos(): KslExpr;
  normal(): KslExpr;
  viewDir(): KslExpr;
  uv(): KslExpr;
  vertexColor(): KslExpr;
  time(): KslExpr;
  param(index: number): KslExpr;
  sceneColor(): KslExpr;
  screenUv(): KslExpr;
  depth(): KslExpr;
  float(v: number): KslExpr;
  vec2(x: KslInput | [number, number], y?: KslInput): KslExpr;
  vec3(x: KslInput | Vec3, y?: KslInput, z?: KslInput): KslExpr;
  vec4(x: KslInput | Vec4, y?: KslInput, z?: KslInput, w?: KslInput): KslExpr;
  makeVec2(x: KslInput, y: KslInput): KslExpr;
  makeVec3(x: KslInput, y: KslInput, z: KslInput): KslExpr;
  makeVec4(x: KslInput, y: KslInput, z: KslInput, w: KslInput): KslExpr;
  abs(a: KslInput): KslExpr;
  floor(a: KslInput): KslExpr;
  fract(a: KslInput): KslExpr;
  sin(a: KslInput): KslExpr;
  cos(a: KslInput): KslExpr;
  sqrt(a: KslInput): KslExpr;
  exp(a: KslInput): KslExpr;
  neg(a: KslInput): KslExpr;
  oneMinus(a: KslInput): KslExpr;
  normalize(a: KslInput): KslExpr;
  length(a: KslInput): KslExpr;
  add(a: KslInput, b: KslInput): KslExpr;
  sub(a: KslInput, b: KslInput): KslExpr;
  mul(a: KslInput, b: KslInput): KslExpr;
  div(a: KslInput, b: KslInput): KslExpr;
  pow(a: KslInput, b: KslInput): KslExpr;
  mod(a: KslInput, b: KslInput): KslExpr;
  min(a: KslInput, b: KslInput): KslExpr;
  max(a: KslInput, b: KslInput): KslExpr;
  step(edge: KslInput, x: KslInput): KslExpr;
  dot(a: KslInput, b: KslInput): KslExpr;
  cross(a: KslInput, b: KslInput): KslExpr;
  reflect(i: KslInput, n: KslInput): KslExpr;
  clamp(x: KslInput, lo: KslInput, hi: KslInput): KslExpr;
  mix(a: KslInput, b: KslInput, t: KslInput): KslExpr;
  smoothstep(edge0: KslInput, edge1: KslInput, x: KslInput): KslExpr;
  fresnel(power?: KslInput): KslExpr;
  fresnel(normal: KslInput, viewDir: KslInput, power?: KslInput): KslExpr;
  swizzle(node: KslInput, mask: string): KslExpr;
  noise2d(p: KslInput): KslExpr;
  noise3d(p: KslInput): KslExpr;
  fbm2d(p: KslInput, octaves?: number): KslExpr;
  voronoi2d(p: KslInput): KslExpr;
  checker(p: KslInput, scale?: KslInput): KslExpr;
  material(spec: {
    name?: string;
    vertexOffset?: KslInput;
    vertex_offset?: KslInput;
    baseColor?: KslInput;
    base_color?: KslInput;
    emissive?: KslInput;
    roughness?: KslInput;
    metallic?: KslInput;
    alpha?: KslInput;
    discardIf?: KslInput;
    discard_if?: KslInput;
  }): KslGraph;
  post(spec: { name?: string; color: KslInput }): KslGraph;
}>;

/** Summary metadata returned when loading or generating 3D Gaussian Splats. */
export interface SplatInfo {
  count: number;
  bounds_min: Vec3;
  bounds_max: Vec3;
  has_sh1: boolean;
  memory_bytes: number;
}

/** Multi-bus HRTF 3D spatial audio engine (with deterministic headless mock mode). */
export type AudioBusName = 'master' | 'sfx' | 'music' | 'ambience';

export declare class StageAudio {
  constructor(options?: { mock?: boolean });
  setBusGain(bus: AudioBusName, gain: number): StageAudio;
  getBusGain(bus: AudioBusName): number;
  muteBus(bus: AudioBusName, muted?: boolean): StageAudio;
  syncListener(eye: Vec3, target: Vec3, up?: Vec3): StageAudio;
  attachSource(id: string, entityId?: string | null, opts?: {
    bus?: AudioBusName;
    position?: Vec3;
    at?: Vec3;
    panningModel?: 'HRTF' | 'equalpower';
    distanceModel?: 'inverse' | 'linear' | 'exponential';
    refDistance?: number;
    maxDistance?: number;
    rolloffFactor?: number;
    gain?: number;
  }): StageAudio;
  detachSource(id: string): boolean;
  setSourcePosition(id: string, position: Vec3): boolean;
  syncEntities(stage: Stage): StageAudio;
  playImpact(id: string, intensity?: number, pitchHz?: number, opts?: { bus?: AudioBusName; durationSec?: number; position?: Vec3 }): Record<string, unknown>;
  playTone(id: string, freqHz?: number, durationSec?: number, type?: OscillatorType, opts?: { bus?: AudioBusName; gain?: number; position?: Vec3 }): Record<string, unknown>;
  stopSource(id: string): boolean;
  getState(): {
    mode: 'live' | 'mock';
    contextState: string;
    buses: Record<AudioBusName, { gain: number; muted: boolean }>;
    listener: { position: Vec3; forward: Vec3; up: Vec3 };
    sources: Record<string, Record<string, unknown>>;
    totalPlays: number;
  };
  dispose(): void;
}

export declare class RollbackNet {
  readonly windowFrames: number;
  readonly peerId: string;
  readonly latestFrame: number;
  constructor(options?: number | { windowFrames?: number; peerId?: string; hashFn?: (frame: number) => bigint | string });
  recordFrame(frame: number, snapshotBytes: Uint8Array, hash: bigint | string, inputs?: Map<unknown, unknown> | Record<string, unknown> | null): Record<string, unknown>;
  getFrame(frame: number): { frame: number; snapshot: Uint8Array; hash: bigint | string | null; inputs: Map<unknown, unknown> } | null;
  setInput(frame: number, playerId: string | number, input: unknown): boolean;
  getInputs(frame: number): Map<unknown, unknown>;
  compareHash(frame: number, remoteHash: bigint | string): { frame: number; known: boolean; match: boolean; localHash: bigint | string | null; remoteHash: bigint | string | null };
  rollbackTo(
    targetFrame: number,
    restoreFn: (snapshot: Uint8Array, frame: number) => void,
    stepFn: (frame: number, inputs: Map<unknown, unknown>) => unknown,
    applyInputFn?: ((inputs: Map<unknown, unknown>, frame: number) => void) | null,
    latestFrame?: number,
  ): { targetFrame: number; latestFrame: number; resimulatedFrames: number; previousHash: bigint | string | null; finalHash: bigint | string | null; converged: boolean };
  connectChannel(roomName: string, handlers?: Record<string, unknown>): unknown;
  broadcastInput(frame: number, playerId: string | number, input: unknown): boolean;
  broadcastHash(frame: number, hash: bigint | string): boolean;
  broadcastSnapshot(frame: number, snapshotBytes: Uint8Array, hash?: bigint | string | null): boolean;
  disconnectChannel(): void;
  getStats(): Record<string, unknown>;
  clear(): void;
  dispose(): void;
}

export declare class PortalSystem {
  addPortal(id: string, config: {
    entryAt: Vec3;
    entryNormal?: Vec3;
    entryUp?: Vec3;
    width?: number;
    height?: number;
    exitAt: Vec3;
    exitNormal?: Vec3;
    exitUp?: Vec3;
    texId?: number;
    resolution?: number;
    bidirectional?: boolean;
  }): Record<string, unknown>;
  removePortal(id: string): boolean;
  getPortal(id: string): Record<string, unknown> | null;
  listPortals(): Array<Record<string, unknown>>;
  setPortalEnabled(id: string, enabled: boolean): boolean;
  computeVirtualCamera(idOrPortal: string | Record<string, unknown>, playerCam: { eye: Vec3; target: Vec3; up?: Vec3; fovDeg?: number; near?: number; far?: number }): Record<string, unknown>;
  update(stage: Stage, cameraOverride?: { eye: Vec3; target: Vec3; up?: Vec3; fovDeg?: number } | null): Array<Record<string, unknown>>;
  checkTeleport(point: Vec3, prevPoint: Vec3, dirOrVelocity?: Vec3 | null): { portalId: string; newPos: Vec3; newDir: Vec3; t: number; transform: Float32Array; newVelocity?: Vec3 } | null;
  clear(): void;
}

export declare class StateMachine {
  constructor(stage?: Stage | null);
  bind(stage: Stage): StateMachine;
  defineState(entityId: string, stateName: string, spec?: { at?: Vec3; rot?: Vec3; rotDeg?: Vec3; scale?: ScaleInput; material?: MaterialPatch }): StateMachine;
  getState(entityId: string, stateName: string): Record<string, unknown> | null;
  getCurrentState(entityId: string): string | null;
  listStates(entityId: string): string[];
  hasActiveTransitions(): boolean;
  cancelTransition(entityId: string): boolean;
  setState(entityId: string, stateName: string, stage?: Stage): Record<string, unknown>;
  transitionTo(entityId: string, stateName: string, options?: {
    duration?: number;
    easing?: 'spring' | 'easeOutCubic' | 'easeInCubic' | 'easeInOutCubic' | 'easeOutQuart' | 'cubicBezier' | 'linear' | [number, number, number, number] | ((t: number) => number);
    stiffness?: number;
    damping?: number;
    mass?: number;
    delay?: number;
    onComplete?: (info: { entityId: string; state: string }) => void;
    stage?: Stage;
  }): Record<string, unknown>;
  step(dt: number, stage?: Stage): number;
  when(entityId: string, eventName: string, handlerOrTransition: unknown, stageOverride?: Stage | null): () => void;
  dispose(): void;
}

/** High-level agent-first 3D stage wrapping Komyo `Viewer` and `World`. */
export declare class Stage {
  readonly canvas: HTMLCanvasElement;
  readonly viewer: Viewer;
  readonly audio: StageAudio;
  readonly portals: PortalSystem;
  readonly states: StateMachine;

  /** Register a custom `CameraControls` class (e.g. imported from `web/controls.js`). */
  static useControls(ControlsClass: typeof CameraControls): void;

  /**
   * One-call initialization: resolves canvas, initializes WASM, creates `Viewer`,
   * attaches HiDPI resize sync, loads initial `spec`, auto-frames camera, and renders.
   */
  static boot(
    canvasOrSelector: HTMLCanvasElement | string,
    spec?: SceneSpec,
    options?: BootOptions,
  ): Promise<Stage>;

  /** Spawn a procedural primitive entity. */
  add(spec: PrimitiveEntitySpec): EntityHandle;
  /** Alias for `stage.add(spec)`. */
  spawn(spec: PrimitiveEntitySpec): EntityHandle;
  /** Spawn a box primitive. */
  box(options?: Omit<PrimitiveEntitySpec, 'shape'> & Omit<BoxShape, 'type'>): EntityHandle;
  /** Spawn an XZ ground plane facing `+Y`. */
  plane(options?: Omit<PrimitiveEntitySpec, 'shape'> & Omit<PlaneShape, 'type'>): EntityHandle;
  /** Spawn a UV sphere primitive. */
  sphere(options?: Omit<PrimitiveEntitySpec, 'shape'> & Omit<SphereShape, 'type'>): EntityHandle;
  /** Spawn a cylinder or cone primitive. */
  cylinder(options?: Omit<PrimitiveEntitySpec, 'shape'> & Omit<CylinderShape, 'type'>): EntityHandle;
  /** Spawn a capsule primitive. */
  capsule(options?: Omit<PrimitiveEntitySpec, 'shape'> & Omit<CapsuleShape, 'type'>): EntityHandle;
  /** Spawn a torus primitive in the XZ plane. */
  torus(options?: Omit<PrimitiveEntitySpec, 'shape'> & Omit<TorusShape, 'type'>): EntityHandle;
  /** Spawn a watertight cone primitive. */
  cone(options?: Omit<PrimitiveEntitySpec, 'shape'> & Omit<ConeShape, 'type'>): EntityHandle;
  /** Spawn a subdivided XZ grid plane facing `+Y`. */
  grid(options?: Omit<PrimitiveEntitySpec, 'shape'> & Omit<GridShape, 'type'>): EntityHandle;
  /** Spawn a flat XZ annulus ring facing `+Y`. */
  ring(options?: Omit<PrimitiveEntitySpec, 'shape'> & Omit<RingShape, 'type'>): EntityHandle;
  /** Spawn a watertight regular octahedron primitive. */
  octahedron(options?: Omit<PrimitiveEntitySpec, 'shape'> & Omit<OctahedronShape, 'type'>): EntityHandle;
  /** Spawn a watertight regular icosahedron primitive. */
  icosahedron(options?: Omit<PrimitiveEntitySpec, 'shape'> & Omit<IcosahedronShape, 'type'>): EntityHandle;
  /** Spawn a watertight rounded box with smooth beveled edges and corners. */
  roundedBox(options?: Omit<PrimitiveEntitySpec, 'shape'> & Omit<RoundedBoxShape, 'type'>): EntityHandle;
  /** Spawn a watertight `(p, q)` torus knot using closed Bishop parallel-transport frames. */
  torusKnot(options?: Omit<PrimitiveEntitySpec, 'shape'> & Omit<TorusKnotShape, 'type'>): EntityHandle;
  /** Spawn a watertight Catmull-Rom spline tube with Bishop frames (capped if open). */
  tube(options?: Omit<PrimitiveEntitySpec, 'shape'> & Omit<TubeShape, 'type'>): EntityHandle;
  /** Spawn a 2D `(radius, y)` revolved lathe mesh. */
  lathe(options?: Omit<PrimitiveEntitySpec, 'shape'> & Omit<LatheShape, 'type'>): EntityHandle;
  /** Spawn a watertight extruded 2D polygon (supports concave shapes + beveled caps). */
  extrude(options?: Omit<PrimitiveEntitySpec, 'shape'> & Omit<ExtrudeShape, 'type'>): EntityHandle;
  /** Spawn a seeded multi-octave fBM heightfield terrain with biome vertex colors. */
  terrain(options?: Omit<PrimitiveEntitySpec, 'shape'> & Omit<TerrainShape, 'type'>): EntityHandle;

  /** Shift entity along Y so its world bounding-box bottom rests exactly at `Y = 0`. */
  alignY0(id: string, options?: { syncGpu?: boolean }): Stage;

  /** Snap entity flush against a target entity's world AABB side. */
  snapTo(id: string, targetId: string, side?: SnapSide, options?: { syncGpu?: boolean }): Stage;

  /** Place entity bottom (`min.y`) flush on target top (`max.y`), centered on target XZ. */
  placeOn(id: string, targetId: string, options?: { syncGpu?: boolean }): Stage;

  /** Attach `childId` under `parentId` in the scene graph (with cycle rejection). */
  parent(childId: string, parentId: string | null): Stage;

  /** Detach `childId` back to the scene root. */
  unparent(childId: string): Stage;

  /** Show or hide an entity and its entire descendant subtree. */
  setVisible(id: string, visible: boolean): Stage;

  /** Configure distance-driven QEM Auto-LOD levels (`[[distance, simplifyRatio], ...]`) for an entity. */
  setLod(id: string, levels: LodLevelSpec[]): Stage;

  /** Evaluate camera distances and swap cached QEM LOD meshes when thresholds cross. */
  updateLods(options?: { syncGpu?: boolean }): Stage;

  /** Loop triangle subdivision (`levels` in `1..=3`, strict watertightness preserved) via Rust WASM. */
  subdivide(id: string, levels?: number, options?: { syncGpu?: boolean }): Stage;

  /** Garland-Heckbert QEM auto-LOD decimation (`ratio` in `0.05..=1.0`) via Rust WASM. */
  simplify(id: string, ratio?: number, options?: { syncGpu?: boolean }): Stage;

  /** Volume-preserving Taubin mesh smoothing (`iterations` in `1..=20`, `lambda` in `0.05..=0.7`) via Rust WASM. */
  smooth(id: string, iterations?: number, lambda?: number, options?: { syncGpu?: boolean }): Stage;

  /** Guaranteed-watertight SDF Marching-Tetrahedra CSG boolean (`union`, `subtract`, `intersect`) via Rust WASM. */
  csg(id: string, op: CsgOpName, aId: string, bId: string, resolution?: number, options?: { syncGpu?: boolean }): Stage;

  /** Deterministically scatter clones of an existing entity or primitive spec across a disk. */
  scatter(templateOrId: string | PrimitiveEntitySpec, options?: ScatterOptions): string[];

  /** Inspect mesh manifoldness, boundary edges, watertightness, and signed volume. */
  checkManifold(id: string, eps?: number): TopologyReport;

  /** Export the current stage to a self-contained binary glTF 2.0 (`.glb`) `Uint8Array`. */
  exportGlb(): Uint8Array;

  /** Parse and apply a Komyo-Pipe DSL script transactionally (atomic rollback on failure). */
  eval(pipeScript: string, options?: EvalPipeOptions): EvalPipeResult;

  /** Commit a content-addressed SHA-256 snapshot of the current stage state. */
  commit(label?: string): RevisionRecord;

  /** Instantly restore the stage to a prior content-addressed revision (`< 1 ms` typical). */
  revert(rev: string, options?: { render?: boolean }): RevertResult;

  /** List committed content-addressed revisions with current head marker. */
  history(): RevisionRecord[];

  /** Compute a compact semantic diff between two committed revisions. */
  diff(revA: string, revB: string): RevisionDiff;

  /** Run the 9-invariant strict render and geometry oracle on live stage + canvas pixels. */
  oracle(options?: OracleOptions): OracleReport;

  /** Render Front, Right, Top, and 3/4 Hero views into a labeled 2x2 PNG contact sheet. */
  contactSheet(options?: ContactSheetOptions & { format?: 'blob' }): Promise<Blob>;
  contactSheet(options: ContactSheetOptions & { format: 'dataUrl' | 'dataURL' }): Promise<string>;

  /** Load a GLB or VRM asset, auto-detect humanoid rig and rotation clips, and return an actor handle. */
  addGlb(
    urlOrBytes: string | URL | ArrayBuffer | Uint8Array,
    options?: Omit<GlbEntitySpec, 'glb'>,
  ): Promise<ActorHandle>;

  /**
   * Load a GLB or VRM asset using parallel multi-threaded browser image decoding
   * (`World.extractGlbImages` + `Promise.all(createImageBitmap + OffscreenCanvas)` + `world.addGlbPredecoded`).
   */
  addGlbAsync(
    urlOrBytes: string | URL | ArrayBuffer | Uint8Array,
    options?: Omit<GlbEntitySpec, 'glb'> & { maxEdge?: number },
  ): Promise<ActorHandle>;

  /** Retrieve an existing entity or actor handle by ID. */
  actor(id: string): EntityHandle | ActorHandle;

  /** Update entity transform on GPU without rebuilding geometry or material buffers. */
  move(id: string, patch: TransformSpec): Stage;

  /** Live GPU material update via `viewer.setMaterial` (supports physical PBR extensions). */
  material(id: string, patch: MaterialInput): Stage;

  /** Alias for `stage.material(id, patch)`. */
  setMaterial(id: string, patch: MaterialInput): Stage;

  /** Remove an entity and free its resources. */
  remove(id: string): Stage;

  /** Configure camera by preset or explicit `eye`/`target`/`fovDeg`. */
  camera(spec: CameraPreset | CameraSpec): Stage;

  /** Compute exact world AABB for `id` (or entire scene if omitted) and frame it cleanly. */
  focus(id?: string | null, options?: FocusOptions): Stage;

  /** Select lighting preset (`studio`, `sunset`, `moon`, `ink` or `0..3`). */
  light(preset: LightPreset): Stage;

  /** Toggle wireframe rendering. */
  wireframe(enabled: boolean): Stage;

  /** Merge or reset full environment, lighting, IBL, fog, sky, bloom, and tonemap settings (<10us, zero shader recompile). */
  setEnvironment(cfg: EnvironmentPatch | null): Stage;

  /** Return a deep copy of the active `EnvironmentConfig`. */
  getEnvironment(): EnvironmentConfig;

  /** Append one dynamic directional, point, or spot light (up to 16 total, zero shader recompile). */
  addLight(light: SceneLightSpec): Stage;

  /** Remove all custom dynamic lights and revert to the active lighting preset. */
  clearLights(): Stage;

  /** Set procedural sky dome mode (`backdrop`, `studio`, `atmospheric`, `sunset`, `night`, `solid`). */
  setSky(modeOrCfg: SkyMode | SkyOptions, options?: Omit<SkyOptions, 'mode'>): Stage;

  /** Configure atmospheric Linear or Exp2 distance + height fog. */
  setFog(modeOrCfg: FogMode | FogOptions, options?: Omit<FogOptions, 'mode'>): Stage;

  /** Configure lazy Dual-Kawase HDR bloom (`intensity`, `threshold`, `radius`). */
  setBloom(cfg?: boolean | number | BloomOptions): Stage;

  /** Configure final tonemapper (`aces`, `agx`, `neutral`, `reinhard`), exposure, vignette, and chromatic aberration. */
  setTonemap(modeOrCfg: TonemapMode | TonemapOptions, options?: Omit<TonemapOptions, 'mode'>): Stage;

  /** Configure analytic split-sum GGX + SH IBL preset (`studio`, `sky`, `sunset`, `night`) and intensity. */
  setIbl(presetOrCfg: IblPreset | { preset?: IblPreset; intensity?: number }, intensity?: number): Stage;

  /** Configure real-time depth-resolved screen-space ambient occlusion (`intensity` in `0..=2`, `radius` in `0.05..=5`). */
  setSsao(intensityOrCfg: boolean | number | SsaoOptions, radius?: number): Stage;

  /** Configure real-time Golden-Angle bokeh depth-of-field (`focus`, `aperture`, `maxBlur`). */
  setDof(focusOrCfg: boolean | number | DofOptions, aperture?: number, maxBlur?: number): Stage;

  /** Configure display color grading (`saturation` in `0..=2.5`, `contrast` in `0.5..=2`, `temperature` in `-1..=1`). */
  setColorGrade(satOrCfg: number | ColorGradeOptions, contrast?: number, temperature?: number): Stage;

  /** Toggle post-tonemap FXAA luminance-edge antialiasing. */
  setFxaa(enabled: boolean | { enabled?: boolean; fxaa?: boolean }): Stage;

  /** Configure 12-tap IGN-rotated Vogel Disk soft shadow radius (`0` = legacy 4-tap PCF, up to `4.0`). */
  setShadowSoftness(softness: number | { softness?: number }): Stage;

  /** Configure directional/spot shadow map resolution (`512`, `1024`, or `2048`). */
  setShadowMapSize(size: 512 | 1024 | 2048): Stage;

  /** Select a `spot` light index (`0..127`) to cast perspective shadows, or `null` for directional sun shadow. */
  setSpotShadow(index: number | null): Stage;

  /** Append a physical rectangular area light (`LightKind::Area` evaluated with Heitz LTC). */
  addAreaLight(opts: { at?: Vec3; position?: Vec3; dir?: Vec3; direction?: Vec3; right?: Vec3; up?: Vec3; width?: number; height?: number; color?: ColorInput; intensity?: number; range?: number }): Stage;

  /** Configure directional shadow cascades (`1` single shadow map or `3` texel-snapped CSM cascades). */
  setShadowCascades(count: 1 | 3): Stage;

  /** Enable omnidirectional dual-paraboloid point-light shadow on light `index`, or `null` to disable. */
  setPointShadow(index: number | null): Stage;

  /** Configure screen-space reflections (`intensity` in `0..=1`, `maxSteps` in `4..=64`). */
  setSsr(intensity: boolean | number | { intensity?: number; maxSteps?: number }, maxSteps?: number): Stage;

  /** Toggle Weighted Blended Order-Independent Transparency (`WBOIT`). */
  setOit(enabled: boolean): Stage;

  /** Configure Dual-Kawase HDR bloom mip chain depth (`1..=5`). */
  setBloomMips(levels: number): Stage;

  /** Compile and mount a KSL custom material shader graph (object, JSON string, or preset) into `slot` (`0..15`). */
  setCustomShader(slot: number, graphOrJson: KslGraph | string): Stage;

  /** Clear any compiled KSL custom material shader in `slot`. */
  clearCustomShader(slot: number): Stage;

  /** Compile and mount a KSL custom post-process shader (or `null` to clear). */
  setPostShader(graphOrJson: KslGraph | string | null): Stage;

  /** Load a `.splat` or Inria 3DGS `.ply` Gaussian splat cloud onto the GPU. */
  loadSplats(bytes: Uint8Array | ArrayBuffer | ArrayBufferView, format?: 'splat' | 'ply' | 'auto'): SplatInfo;

  /** Generate and mount a deterministic procedural 3D Gaussian Splat cloud. */
  generateSplats(count?: number, seed?: number): SplatInfo;

  /** Mount explicit raw 3D Gaussian Splat arrays (`positions`, `scales`, `rotations`, `colors`, `opacities`). */
  setRawSplats(
    positions: Float32Array | number[] | Vec3[],
    scales: Float32Array | number[] | Vec3[],
    rotations: Float32Array | number[] | Vec4[],
    colors: Float32Array | number[] | Vec3[],
    opacities: Float32Array | number[],
  ): SplatInfo;

  /** Remove any mounted 3D Gaussian Splat cloud. */
  clearSplats(): Stage;

  /** Render the scene off-screen into live texture `texId` from a camera view or `{ eye, target, fovDeg? }`. */
  renderToTexture(texId: number, cameraSpec: Float32Array | { view19?: Float32Array; eye?: Vec3; target?: Vec3; fovDeg?: number; near?: number; far?: number; aspect?: number }, width?: number, height?: number): Stage;

  /** Capture a live 6-face reflection probe at `at`, mount live PMREM+SH9 IBL, and return its texture ID. */
  captureReflectionProbe(at: Vec3, resolution?: number): number;

  /** Upload resident GPU morph target position (and optional normal) deltas for `entityId` (or geometry index). */
  setMorphTargets(entityId: string | number, targetCount: number, posDeltas: Float32Array | number[] | Vec3[], normalDeltas?: Float32Array | number[] | Vec3[] | null): Stage;

  /** Update GPU or glTF morph target weights in O(1) without vertex re-upload. */
  setMorphWeights(entityId: string | number, weights: Float32Array | number[]): Stage;

  /** Load `.obj` (optional `{ mtl }`), `.stl`, `.ply`, `.glb` mesh or `.exr`/`.hdr` PMREM+SH9 HDR environment. */
  loadAsset(bytes: Uint8Array | ArrayBuffer | ArrayBufferView | string, format?: 'obj' | 'stl' | 'ply' | 'exr' | 'hdr' | 'glb' | 'auto', opts?: { mtl?: Uint8Array | string; intensity?: number; rotation?: number; autoFrame?: boolean }): Record<string, unknown>;

  /** Project a 6-plane OBB-clipped surface decal onto `targetId` via Rust `meshOp`. */
  projectDecal(id: string, targetId: string, opts: { at?: Vec3; center?: Vec3; normal: Vec3; up?: Vec3; size?: number | Vec3; offset?: number; material?: MaterialInput; parent?: string | null; visible?: boolean; syncGpu?: boolean }): EntityHandle;

  /** Spawn watertight 3D extruded vector typography (`A-Z`, `0-9`, punctuation) via Rust `meshOp`. */
  spawnText3d(id: string, text: string, opts?: TransformSpec & { height?: number; depth?: number; bevel?: number; material?: MaterialInput; parent?: string | null; visible?: boolean; syncGpu?: boolean }): EntityHandle;

  /** Register a live non-Euclidean 3D portal backed by `renderToTexture`. */
  addPortal(id: string, config: Parameters<PortalSystem['addPortal']>[1]): Record<string, unknown>;

  /** Remove a registered 3D portal. */
  removePortal(id: string): boolean;

  /** Render all enabled portals' virtual exit views into their target textures. */
  updatePortals(cameraOverride?: { eye: Vec3; target: Vec3; up?: Vec3; fovDeg?: number } | null): Array<Record<string, unknown>>;

  /** Declare a named transform/material state on `entityId` for spring transitions. */
  defineState(entityId: string, stateName: string, spec?: { at?: Vec3; rot?: Vec3; rotDeg?: Vec3; scale?: ScaleInput; material?: MaterialPatch }): Stage;

  /** Start a smooth spring or easing transition on `entityId` toward `stateName`. */
  transitionTo(entityId: string, stateName: string, options?: Parameters<StateMachine['transitionTo']>[2]): Record<string, unknown>;

  /** Bind a declarative interactive event rule (`click`, `pointerenter`, etc.) via `StateMachine`. */
  when(entityId: string, eventName: string, handlerOrTransition: unknown): () => void;

  /** Advance active `StateMachine` transitions by `dt` seconds. Returns active transition count. */
  stepTransitions(dt: number): number;

  /** Serialize active Rust rigid-body physics world into a deterministic binary rollback blob. */
  physicsSnapshot(): Uint8Array;

  /** Restore active Rust rigid-body physics world bit-for-bit from a snapshot blob. */
  physicsRestore(bytes: Uint8Array | ArrayBuffer | ArrayBufferView): Stage;

  /** Return canonical 16-hex 64-bit state hash of the active physics world. */
  physicsHash(): string;

  /** Apply a deterministic linear impulse to physics body `bodyId`. */
  physicsApplyImpulse(bodyId: number, impulseOrIx: Vec3 | number, iy?: number, iz?: number): Stage;

  /** Decode and mount a Radiance `.hdr` (`RGBE`) equirectangular environment map for skybox and IBL. */
  loadHdr(bytes: Uint8Array | ArrayBuffer | ArrayBufferView, options?: HdrOptions | number): Stage;

  /** Generate and mount the built-in `128x64` studio `HDR` `RGBM` environment map. */
  setStudioHdr(options?: HdrOptions | number, rotation?: number): Stage;

  /** Set up to 4 world-space clipping planes (`[nx, ny, nz, d]` where `dot(p, n) + d < 0` is discarded). */
  setClipPlanes(planes: Vec4[] | Float32Array): Stage;

  /** Clear all active world clipping planes. */
  clearClipPlanes(): Stage;

  /** Append a live `RGBA8` GPU texture and return its texture ID. */
  addTexture(width: number, height: number, rgba: Uint8Array | Uint8ClampedArray, sampler?: Record<string, unknown> | string | null): number;

  /** Live in-place GPU texture update (`texSubImage2D` / `write_texture` when size matches). */
  updateTexture(texId: number, width: number, height: number, rgba: Uint8Array | Uint8ClampedArray): Stage;

  /** Upload a native GPU line-list batch (`7` floats/vertex `[x,y,z,r,g,b,a]`). */
  addLines(slot: number, vertices: Float32Array | number[] | Array<{ position?: Vec3; pos?: Vec3; at?: Vec3; color?: ColorInput }>): Stage;
  addLines(vertices: Float32Array | number[] | Array<{ position?: Vec3; pos?: Vec3; at?: Vec3; color?: ColorInput }>): Stage;

  /** Draw native GPU RGB coordinate axes at the origin. */
  addAxes(size?: number, slot?: number): Stage;

  /** Draw native GPU XZ ground grid lines at `y = 0`. */
  addGridLines(size?: number, divs?: number, slot?: number): Stage;

  /** Remove all native GPU line batches. */
  clearLines(): Stage;

  /** Upload a native GPU billboard sprite batch (`12` floats/sprite `[x,y,z,size,r,g,b,a,u0,v0,u1,v1]`). */
  addSprites(slot: number, sprites: Float32Array | number[] | Array<{ position?: Vec3; at?: Vec3; size?: number; color?: ColorInput; uvRect?: Vec4 }>, texId?: number | null): Stage;
  addSprites(sprites: Float32Array | number[] | Array<{ position?: Vec3; at?: Vec3; size?: number; color?: ColorInput; uvRect?: Vec4 }>, texId?: number | null): Stage;

  /** Remove all native GPU billboard sprite batches and 3D labels. */
  clearSprites(): Stage;

  /** Rasterize crisp 2D text onto a GPU texture and draw it as a 3D billboard sprite (re-calling with same `id` updates live). */
  addLabel(id: string, text: string, at: Vec3, options?: LabelOptions): LabelHandle;
  addLabel(text: string, at: Vec3, options?: LabelOptions): LabelHandle;

  /** Attach an interactive 3D RGB `TransformGizmo` to an entity. */
  attachGizmo(entityId: string, options?: TransformGizmoOptions): TransformGizmo;

  /** Detach and dispose the active `TransformGizmo`. */
  detachGizmo(): Stage;

  /** Register an interactive pointer event listener (`pointerenter`, `pointerleave`, `click`, `drag`, `pointerdown`, `pointermove`, `pointerup`). */
  on(event: StagePointerEventType, handler: (event: StagePointerEvent) => void): Stage;

  /** Remove one or all pointer event listeners for `event`. */
  off(event: StagePointerEventType, handler?: (event: StagePointerEvent) => void): Stage;

  /** Dispatch a deterministic pointer event picked via Rust SAH-BVH (usable from headless tests or real canvases). */
  dispatchPointer(type: StagePointerEventType | string, clientX: number, clientY: number, extra?: Record<string, unknown>): StagePointerEvent;

  /** Sub-10-us WASM SAH-BVH raycast in world space. Returns `RayHit` (with `entity` ID) or `null`. */
  raycast(origin: Vec3, dir: Vec3, maxT?: number): RayHit | null;

  /** Zero-alloc batched SAH-BVH raycast over `Float32Array(6*N)` or ray descriptors. Returns `Float32Array(8*N)` (`[hit, dist, px, py, pz, nx, ny, nz]`). */
  raycastBatch(rays: Float32Array | Array<[number, number, number, number, number, number] | { origin: Vec3; dir?: Vec3; direction?: Vec3 }>, maxT?: number): Float32Array;

  /** Screen-space SAH-BVH click picking at canvas coordinates `(px, py)`. */
  pick(px: number, py: number, options?: PickOptions): RayHit | null;

  /** Create a pure-Rust SoA GPU-instanced billboard particle emitter (up to 100k particles) and return its slot ID. */
  addParticles(cfg?: ParticleEmitterConfig): number;

  /** Initialize built-in zero-copy Rust rigid-body physics (auto-derives bodies from Stage entities when `bodies` is omitted). */
  createPhysics(cfg?: PhysicsConfigSpec): number;

  /** Append one or more rigid bodies to the active Rust physics world. */
  addPhysicsBodies(bodies: RigidBodyDescSpec | RigidBodyDescSpec[]): number;

  /** Step built-in Rust rigid-body physics by `dt` seconds and write transforms directly into GPU staging in WASM memory. */
  stepPhysics(dt?: number): PhysicsStats;

  /** Settle all Stage entities under gravity + floor + collisions (`steps` iterations) and update transforms in place. */
  settlePhysics(steps?: number, dt?: number, options?: { syncGpu?: boolean }): PhysicsStats;

  /** Render the current scene via pure-Rust hardware-independent Monte Carlo GI path tracer + A-Trous denoiser (returns RGBA8 `Uint8Array`). */
  renderPathTraced(width?: number, height?: number, spp?: number, options?: PathTraceOptions): Uint8Array;

  /** Advance controls, actor clips, and Rust particle emitters by `dt` seconds. Returns active particle count. */
  step(dt: number): number;

  /** Attach damped Orbit/Pan/Zoom/Fly/Catmull-Rom `CameraControls` to this stage in 1 line. */
  attachControls(options?: ControlsOptions): CameraControls;

  /**
   * Apply a batch of declarative operations transactionally.
   * Validates all ops before mutating; rolls back cleanly on any failure.
   */
  apply(ops: StageOp[] | string, options?: { render?: boolean }): ApplyResult;

  /** Compute compact JSON-serializable spatial and render introspection report. */
  inspect(): StageReport;

  /** Run deterministic frame render, spatial oracle checks, and optional pixel readback checks. */
  verify(expectations?: VerifyExpectations): VerifyResult;

  /** Render one deterministic frame (optionally stepping animation playback to `seconds`). */
  render(seconds?: number): void;

  /** Start `requestAnimationFrame` loop with clamped fixed-dt clip stepping. */
  start(): Stage;

  /** Stop the animation loop and freeze time. */
  stop(): Stage;

  /** Render immediately and capture a PNG `Blob` (default) or data URL without blank-buffer race. */
  snapshot(options?: SnapshotOptions & { format?: 'blob' }): Promise<Blob>;
  snapshot(options: SnapshotOptions & { format: 'dataUrl' | 'dataURL' }): Promise<string>;

  /** Free `Viewer`, `RotationClip`s, `ResizeObserver`, and event listeners. Idempotent. */
  dispose(): void;
}

export default Stage;
