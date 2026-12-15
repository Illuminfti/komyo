export type CullMode = 'back' | 'front' | 'none';

export type BlendFactor =
  | 'zero'
  | 'one'
  | 'src_color'
  | 'one_minus_src_color'
  | 'src_alpha'
  | 'one_minus_src_alpha'
  | 'dst_alpha'
  | 'one_minus_dst_alpha'
  | 'dst_color'
  | 'one_minus_dst_color';

export type BlendOp = 'add' | 'subtract' | 'reverse_subtract' | 'min' | 'max';

export interface CustomBlend {
  src_rgb: BlendFactor;
  dst_rgb: BlendFactor;
  op_rgb: BlendOp;
  src_alpha: BlendFactor;
  dst_alpha: BlendFactor;
  op_alpha: BlendOp;
}

export type BlendMode =
  | 'opaque'
  | 'alpha'
  | 'additive'
  | 'multiply'
  | 'premultiplied_alpha'
  | { custom: CustomBlend };

export type DepthFunc =
  | 'less'
  | 'less_equal'
  | 'greater'
  | 'greater_equal'
  | 'equal'
  | 'not_equal'
  | 'always'
  | 'never';

export interface MToonParams {
  shade_color: [number, number, number];
  shading_shift: number;
  shading_toony: number;
  rim_color: [number, number, number];
  rim_fresnel_power: number;
  rim_lift: number;
  matcap_factor: [number, number, number];
  outline_width: number;
  outline_color: [number, number, number];
}

export interface InstanceState {
  visible: boolean;
  layer_mask: number;
  render_order: number | null;
  cast_shadow?: boolean;
}

export type Texture3DFormat = 'rgba8_unorm' | 'rgba16_float' | 'rg32_float';

export type UniformValue =
  | { type: 'float'; value: number }
  | { type: 'int'; value: number }
  | { type: 'vec2'; value: [number, number] }
  | { type: 'vec3'; value: [number, number, number] }
  | { type: 'vec4'; value: [number, number, number, number] }
  | {
      type: 'mat3';
      value: [
        [number, number, number],
        [number, number, number],
        [number, number, number],
      ];
    }
  | {
      type: 'mat4';
      value: [
        [number, number, number, number],
        [number, number, number, number],
        [number, number, number, number],
        [number, number, number, number],
      ];
    }
  | { type: 'float_array'; value: number[] }
  | { type: 'vec2_array'; value: [number, number][] }
  | { type: 'vec3_array'; value: [number, number, number][] }
  | { type: 'vec4_array'; value: [number, number, number, number][] }
  | {
      type: 'mat4_array';
      value: [
        [number, number, number, number],
        [number, number, number, number],
        [number, number, number, number],
        [number, number, number, number],
      ][];
    };

export type TextureBindingSource =
  | { kind: 'scene2_d'; index: number }
  | { kind: 'scene3_d'; index: number }
  | { kind: 'render_target_color'; index: number }
  | { kind: 'render_target_depth'; index: number }
  | { kind: 'scene_color' }
  | { kind: 'scene_depth' };

export interface RawShaderDesc {
  name: string;
  glsl_vs: string;
  glsl_fs: string;
  wgsl?: string;
  uniforms: Record<string, UniformValue>;
  textures: Record<string, TextureBindingSource>;
  custom_attrs: string[];
  supports_skinning: boolean;
  supports_morph: boolean;
}

/** Compatible with a live Komyo Viewer. No dependency on Three.js typings. */
export interface UploadTarget {
  upload(description: string, vertices: Float32Array, indices: Uint32Array,
         rgba: Uint8Array, matrices: Float32Array): void;
  setTransforms(matrices: Float32Array): void;
  setVertices(vertices: Float32Array): void;
  setEnvironment?(json: string): void;
  setMaterialPhysical?(index: number, json: string): void;
  setLineBatch?(slot: number, vertices: Float32Array): void;
  setLines?(slot: number, vertices: Float32Array): void;
  clearLineBatches?(): void;
  setSpriteBatch?(slot: number, sprites: Float32Array, textureId?: number): void;
  setSprites?(slot: number, sprites: Float32Array, textureId?: number): void;
  setPoints?(slot: number, points: Float32Array): void;
  clearSpriteBatches?(): void;
  loadHdrEnvironment?(bytes: Uint8Array, intensity?: number, rotation?: number): number;
  setStudioHdr?(intensity?: number, rotation?: number): number;
  addTexture?(width: number, height: number, rgba: Uint8Array, samplerJson?: string): number;
  addDataTexture?(width: number, height: number, format: string, data: Uint8Array, samplerJson?: string): number;
  updateTexture?(texId: number, width: number, height: number, rgba: Uint8Array): void;
  updateDataTexture?(texId: number, width: number, height: number, format: string, data: Uint8Array): void;
  updateTextureFromSource?(texId: number, source: HTMLCanvasElement | OffscreenCanvas | ImageBitmap | HTMLImageElement | HTMLVideoElement): void;
  setGeometryDrawRange?(geomIndex: number, start: number, count: number): void;
  setClipPlanes?(planes: Float32Array): void;
  setMorphTargets?(geomIndex: number, targetCount: number, posDeltas: Float32Array, normalDeltas?: Float32Array): void;
  setMorphWeights?(id: number, weights: Float32Array): void;
  setActiveLayerMask?(mask: number): void;
  setInstanceState?(index: number, jsonOrVisible: string | boolean, layerMask?: number, renderOrder?: number | null): void;
  setRawShader?(slot: number, json: string): void;
  setRawShaderUniforms?(slot: number, json: string): void;
  uploadTexture3D?(width: number, height: number, depth: number, format: Texture3DFormat, data: Uint8Array, samplerJson?: string): number;
  setGeometryCustomAttr?(geomIndex: number, slot: number, name: string, data: Float32Array): void;
  setGeometryCustomAttrEx?(geomIndex: number, slot: number, name: string, data: Float32Array, divisor: number): void;
  updateGeometryVertices?(geomId: number, vertices: Float32Array, vertexOffset: number): void;
  mutateScene?(opsJson: string): string;
  attachSkinnedMesh?(specJson: string, vertices: Float32Array, indices: Uint32Array, joints: Uint16Array, weights: Float32Array): string;
  setSkinMatrices?(skinId: number, matrices: Float32Array): void;
  stepSpringBones?(actorId: number, dt: number): boolean;
  renderGraph?(cmdJson: string): string;
  setCameraViewProj?(view: Float32Array | null, proj: Float32Array | null): void;
  setOverrideMaterial?(matIdx: number | null): void;
  detachOutfit?(actorId: number, instanceIds?: Uint32Array | null): number;
  releaseResource?(kind: number, id: number): void;
  readTargetPixels?(targetId: number, attachment: number, x: number, y: number, width: number, height: number, isFloat: boolean, dst: Uint8Array | Float32Array): number;
  uploadKtx2?(bytes: Uint8Array): number;
  prewarmShaders?(): number;
  pendingShaderCompiles?(): number;
}

export interface ImportOptions {
  camera?: SourceCamera;
  /** Retain initially hidden meshes in the scene graph (with `visible: false`) so `sync()` can toggle them live in O(1). */
  includeHidden?: boolean;
}

export interface SceneBridge {
  readonly warnings: readonly string[];
  /** Update transforms, live visibility, InstancedMesh.count, streaming dynamic vertex buffers,
   * GPU skin bone palettes, 256-target sparse GPU morph weights, live raw shader uniforms,
   * material hot-swaps, and camera layer masks in O(1) without full scene re-import. */
  sync(camera?: SourceCamera): void;
  /** Incrementally add/remove static, SkinnedMesh, morphed, multi-material, and InstancedMesh
   * objects without triggering a full scene upload. */
  reconcileScene(): boolean;
}

/** Sentinel Three.js texture binding that samples Komyo's live opaque-pass backdrop (`scene_color`)
 * inside any custom refraction `ShaderMaterial` with zero extra pass or feedback loop. */
export const KOMYO_SCENE_COLOR_TEXTURE: Readonly<{
  isTexture: true;
  userData: Readonly<{ komyoBinding: 'scene_color' }>;
}>;

export interface SceneRoot {
  traverseVisible(callback: (object: unknown) => void): void;
  traverse?(callback: (object: unknown) => void): void;
  updateMatrixWorld(force?: boolean): void;
}

/** Upload a retained scene graph of triangle meshes, retaining live handles for O(1) sync updates
 * (transforms, visibility, InstancedMesh.count, dynamic vertex sub-uploads, GPU skinning + 256 morphs,
 * raw shader uniforms, and material swaps). Drop the bridge to release source references. */
export function importThree(viewer: UploadTarget, scene: SceneRoot, options?: ImportOptions | SourceCamera): SceneBridge;

export interface SourceCamera {
  isCamera: boolean;
  coordinateSystem: number;
  layers?: { mask: number };
  projectionMatrix: { elements: ArrayLike<number> };
  matrixWorldInverse: { elements: ArrayLike<number> };
  matrixWorld: { elements: ArrayLike<number> };
  updateWorldMatrix(parents: boolean, children: boolean): void;
}
/** Column-major view-projection and eye suitable for Viewer.drawCamera.
 * When a viewer exposing setActiveLayerMask is provided, forwards camera.layers.mask. */
export function cameraView(camera: SourceCamera, target?: Float32Array, viewer?: UploadTarget): Float32Array;
export function cameraView(camera: SourceCamera, viewer: UploadTarget): Float32Array;

export interface TranslatedShader {
  glsl_vs: string;
  glsl_fs: string;
  customAttrs: string[];
  supportsSkinning: boolean;
  supportsMorph: boolean;
  usesInstMatrix?: boolean;
  translated: boolean;
}

export interface TranslateShaderOptions {
  defines?: Record<string, string | number | boolean | null | undefined>;
  customAttrs?: string[];
  customAttrExprs?: Map<string, { expr: string; itemSize: number }> | null;
  instanceColorSlot?: number | null;
  isInstanced?: boolean;
  forceFullscreenQuad?: boolean;
  toneMapped?: boolean;
  applyTonemap?: boolean;
  applyColorspace?: boolean;
  supportsSkinning?: boolean;
  supportsMorph?: boolean;
  needsShadow?: boolean;
  needsIbl?: boolean;
  isPmremBlur?: boolean;
}

/** Translate Three.js GLSL 1.00 / `#include <...>` shader sources into Komyo GLSL ES 3.00. */
export function translateThreeShaderToKomyo(
  vsSrc: string,
  fsSrc: string,
  opts?: TranslateShaderOptions,
): TranslatedShader;

/** Drop-in Three.js WebGLRenderer facade backed by a live Komyo Viewer. */
export class KomyoWebGLRenderer {
  readonly viewer: UploadTarget;
  domElement: HTMLCanvasElement | null;
  coordinateSystem: number;
  autoClear: boolean;
  autoClearColor: boolean;
  autoClearDepth: boolean;
  autoClearStencil: boolean;
  sortObjects: boolean;
  clippingPlanes: unknown[];
  localClippingEnabled: boolean;
  outputColorSpace: string;
  toneMapping: number;
  toneMappingExposure: number;
  shadowMap: { enabled: boolean; autoUpdate: boolean; needsUpdate: boolean; type: number };
  debug: { checkShaderErrors: boolean; onShaderError: ((...args: unknown[]) => void) | null };
  xr: {
    enabled: boolean;
    isPresenting: boolean;
    getCamera(): unknown;
    setAnimationLoop(cb: ((...args: unknown[]) => void) | null): void;
    addEventListener(type: string, fn: (...args: unknown[]) => void): void;
    removeEventListener(type: string, fn: (...args: unknown[]) => void): void;
  };
  state: { reset(): void; buffers: Record<string, Record<string, (...args: unknown[]) => void>> };
  extensions: { get(name: string): unknown; has(name: string): boolean };
  properties: {
    get(obj: object): Record<string, unknown>;
    has(obj: object): boolean;
    remove(obj: object): void;
    update(obj: object, key: string, value: unknown): void;
    dispose(): void;
  };
  renderLists: { dispose(): void; get(scene: unknown, renderCallDepth?: number): Record<string, unknown> };
  capabilities: {
    isWebGL2: boolean;
    precision: string;
    logarithmicDepthBuffer: boolean;
    floatFragmentTextures: boolean;
    floatVertexTextures: boolean;
    maxTextures: number;
    maxTextureSize: number;
    maxCubemapSize: number;
    maxVertexUniforms: number;
    maxFragmentUniforms: number;
    maxSamples: number;
    maxAnisotropy: number;
    getMaxAnisotropy(): number;
  };
  info: {
    autoReset: boolean;
    render: { frame: number; calls: number; triangles: number; points: number; lines: number };
    memory: { geometries: number; textures: number };
    programs: Array<Record<string, unknown>>;
    reset(): void;
  };
  constructor(viewer: UploadTarget, options?: { canvas?: HTMLCanvasElement; pixelRatio?: number; width?: number; height?: number });
  getContext(): WebGL2RenderingContext | null;
  getPixelRatio(): number;
  setPixelRatio(value: number): void;
  getSize(target?: { x: number; y: number }): { x: number; y: number };
  getDrawingBufferSize(target?: { x: number; y: number }): { x: number; y: number };
  setDrawingBufferSize(width: number, height: number, pixelRatio?: number): void;
  setSize(width: number, height: number, updateStyle?: boolean): void;
  setViewport(x: number | { x?: number; y?: number; z?: number; w?: number; width?: number; height?: number }, y?: number, width?: number, height?: number): void;
  getViewport(target?: { x: number; y: number; z: number; w: number }): { x: number; y: number; z: number; w: number };
  setScissor(x: number | { x?: number; y?: number; z?: number; w?: number; width?: number; height?: number }, y?: number, width?: number, height?: number): void;
  getScissor(target?: { x: number; y: number; z: number; w: number }): { x: number; y: number; z: number; w: number };
  setScissorTest(enabled: boolean): void;
  getScissorTest(): boolean;
  setClearColor(color: number | { r?: number; g?: number; b?: number }, alpha?: number): void;
  getClearColor(target?: { r: number; g: number; b: number }): { r: number; g: number; b: number };
  getClearAlpha(): number;
  setClearAlpha(alpha: number): void;
  getRenderTarget(): unknown;
  getActiveCubeFace(): number;
  getActiveMipmapLevel(): number;
  setRenderTarget(renderTarget: unknown, activeCubeFace?: number, activeMipmapLevel?: number): void;
  clear(color?: boolean, depth?: boolean, stencil?: boolean): void;
  clearColor(): void;
  clearDepth(): void;
  clearStencil(): void;
  compile(scene: SceneRoot, camera: SourceCamera, targetScene?: SceneRoot | null): void;
  compileAsync(scene: SceneRoot, camera: SourceCamera, targetScene?: SceneRoot | null): Promise<SceneRoot>;
  render(scene: SceneRoot, camera: SourceCamera): void;
  copyTextureToTexture(srcTexture: unknown, dstTexture: unknown, srcRegion?: unknown, dstPosition?: unknown): void;
  readRenderTargetPixels(renderTarget: unknown, x: number, y: number, width: number, height: number, buffer: ArrayLike<number> & { [index: number]: number }, activeCubeFaceIndex?: number): void;
  readRenderTargetPixelsAsync<T extends ArrayLike<number> & { [index: number]: number }>(renderTarget: unknown, x: number, y: number, width: number, height: number, buffer: T, activeCubeFaceIndex?: number): Promise<T>;
  dispose(): void;
}
