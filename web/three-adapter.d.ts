/** Compatible with a live Komyo Viewer. No dependency on Three.js typings. */
export interface UploadTarget {
  upload(description: string, vertices: Float32Array, indices: Uint32Array,
         rgba: Uint8Array, matrices: Float32Array): void;
  setTransforms(matrices: Float32Array): void;
  setVertices(vertices: Float32Array): void;
  setEnvironment?(json: string): void;
  setMaterialPhysical?(index: number, json: string): void;
  setLineBatch?(slot: number, vertices: Float32Array): void;
  clearLineBatches?(): void;
  setSpriteBatch?(slot: number, sprites: Float32Array, textureId?: number): void;
  clearSpriteBatches?(): void;
  loadHdrEnvironment?(bytes: Uint8Array, intensity?: number, rotation?: number): number;
  setStudioHdr?(intensity?: number, rotation?: number): number;
  addTexture?(width: number, height: number, rgba: Uint8Array, samplerJson?: string): number;
  updateTexture?(texId: number, width: number, height: number, rgba: Uint8Array): void;
  setClipPlanes?(planes: Float32Array): void;
  setMorphTargets?(geomIndex: number, targetCount: number, posDeltas: Float32Array, normalDeltas?: Float32Array): void;
  setMorphWeights?(id: number, weights: Float32Array): void;
}

export interface SceneRoot {
  traverseVisible(callback: (object: unknown) => void): void;
  updateMatrixWorld(force?: boolean): void;
}

export interface SceneBridge {
  readonly warnings: readonly string[];
  /** Update transforms and CPU-baked vertex poses after advancing the source animation.
   * Reimport after structural, visibility, material or instance count changes. */
  sync(): void;
}

/** Upload a static snapshot of visible triangle meshes, retaining source object
 * references for subsequent sync calls. Drop the bridge to release those references. */
export function importThree(viewer: UploadTarget, scene: SceneRoot): SceneBridge;

export interface SourceCamera {
  isCamera: boolean;
  coordinateSystem: number;
  projectionMatrix: { elements: ArrayLike<number> };
  matrixWorldInverse: { elements: ArrayLike<number> };
  matrixWorld: { elements: ArrayLike<number> };
  updateWorldMatrix(parents: boolean, children: boolean): void;
}
/** Column-major view-projection and eye suitable for Viewer.drawCamera. */
export function cameraView(camera: SourceCamera, target?: Float32Array): Float32Array;
