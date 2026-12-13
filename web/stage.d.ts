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

/** Built-in PBR material preset names (15 presets including all Komyo-Pipe studio presets). */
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
  | 'neon_amber';

/** Built-in camera framing presets. */
export type CameraPreset = 'auto' | 'hero' | 'iso' | 'front' | 'side' | 'top';

/** Named light preset indices. */
export declare const LIGHT_PRESETS: Readonly<Record<'studio' | 'sunset' | 'moon' | 'ink', 0 | 1 | 2 | 3>>;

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
}

/** Built-in material preset definitions. */
export declare const MATERIAL_PRESETS: Readonly<Record<MaterialPreset, Readonly<Omit<KomyoMaterial, 'name'>>>>;

/** Ergonomic material definition or patch. */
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
  | 'icosahedron';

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
  | IcosahedronShape;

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

/** Procedural entity creation spec. */
export interface PrimitiveEntitySpec extends TransformSpec {
  id?: string;
  shape?: ShapeSpec;
  material?: MaterialInput;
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

/** Complete declarative initial scene specification passed to `Stage.boot`. */
export interface SceneSpec {
  light?: LightPreset;
  wireframe?: boolean;
  camera?: CameraPreset | CameraSpec;
  entities?: EntitySpec[];
}

/** Interactive camera control options. */
export interface ControlsOptions {
  orbit?: boolean;
  pan?: boolean;
  zoom?: boolean;
}

/** Minimal Komyo WASM module interface accepted via `BootOptions.pkg`. */
export interface KomyoPkgModule {
  default?: (moduleOrPath?: unknown) => Promise<unknown>;
  Viewer: typeof Viewer;
  World: typeof World;
  RotationClip?: typeof RotationClip;
  RotationInterpolation?: typeof RotationInterpolation;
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
  | { op: 'wireframe'; enabled?: boolean; value?: boolean; wireframe?: boolean }
  | { op: 'play'; id: string; clip?: number | string; loop?: boolean; speed?: number; time?: number; crossfade?: number }
  | { op: 'setBone'; id: string; bone?: string | number; pitchDeg?: number; yawDeg?: number; rollDeg?: number; reset?: boolean }
  | { op: 'align_y0' | 'alignY0'; id: string }
  | { op: 'snap_to' | 'snapTo'; id: string; target: string; side?: SnapSide }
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
  play(clipIndexOrName?: number | string, options?: PlayOptions): ActorHandle;
  crossfade(toClipIndexOrName: number | string, duration?: number, options?: Omit<PlayOptions, 'time'>): ActorHandle;
  stop(): ActorHandle;
  setBone(boneNameOrIndex: string | number, angles: BoneAngles): ActorHandle;
  resetPose(): ActorHandle;
  move(patch: TransformSpec): ActorHandle;
  material(patch: MaterialInput): ActorHandle;
  focus(options?: FocusOptions): ActorHandle;
  remove(): void;
}

/** Per-entity spatial projection report from `stage.inspect()`. */
export interface EntityReport {
  id: string;
  kind: 'primitive' | 'glb';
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

/** High-level agent-first 3D stage wrapping Komyo `Viewer` and `World`. */
export declare class Stage {
  readonly canvas: HTMLCanvasElement;
  readonly viewer: Viewer;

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

  /** Shift entity along Y so its world bounding-box bottom rests exactly at `Y = 0`. */
  alignY0(id: string, options?: { syncGpu?: boolean }): Stage;

  /** Snap entity flush against a target entity's world AABB side. */
  snapTo(id: string, targetId: string, side?: SnapSide, options?: { syncGpu?: boolean }): Stage;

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

  /** Retrieve an existing entity or actor handle by ID. */
  actor(id: string): EntityHandle | ActorHandle;

  /** Update entity transform on GPU without rebuilding geometry or material buffers. */
  move(id: string, patch: TransformSpec): Stage;

  /** Live GPU material update via `viewer.setMaterial`. */
  material(id: string, patch: MaterialInput): Stage;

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
