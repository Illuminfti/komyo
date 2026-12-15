/* tslint:disable */
/* eslint-disable */

/**
 * Exact-bounds sparse destruction facade preserving bespoke non-grid boxes
 * (thin walls, stacked roofs, and multi-tile terrain with bedrock cap).
 */
export class DestructionWorld {
    free(): void;
    [Symbol.dispose](): void;
    bedrockY(): number;
    boxCount(): number;
    /**
     * Binary erased mask (`1 = erased`, `0 = solid`, length `dimX * dimY * dimZ`).
     */
    boxErasedMask(source_id: number): Uint8Array;
    /**
     * Mask metadata `[originGx, originGy, originGz, dimX, dimY, dimZ]` for an active box (empty if intact).
     */
    boxMaskMeta(source_id: number): Int32Array;
    /**
     * Carve an axis-aligned box `(minX, minY, minZ) .. (maxX, maxY, maxZ)`. Returns sorted dirty `sourceId`s.
     */
    carveBox(min_x: number, min_y: number, min_z: number, max_x: number, max_y: number, max_z: number): Uint32Array;
    /**
     * Carve a capsule tunnel `(ax, ay, az) -> (bx, by, bz)` with `radius`. Returns sorted dirty `sourceId`s.
     */
    carveCapsule(ax: number, ay: number, az: number, bx: number, by: number, bz: number, radius: number): Uint32Array;
    /**
     * Carve a spherical blast `(x, y, z, radius)`. Returns sorted dirty `sourceId`s.
     */
    carveSphere(x: number, y: number, z: number, radius: number): Uint32Array;
    cellSize(): number;
    clearFractureCache(): void;
    /**
     * Triangle indices for `cutMeshVertices(sourceId)`.
     */
    cutMeshIndices(source_id: number): Uint32Array;
    /**
     * Newly exposed interior cut-face vertices (`8` floats/vert: `px,py,pz, nx,ny,nz, u,v`).
     */
    cutMeshVertices(source_id: number): Float32Array;
    detachedClusterIndices(cluster_id: number): Uint32Array;
    detachedClusterVertices(cluster_id: number): Float32Array;
    /**
     * Opt-in sparse microvoxel boundary refinement (call before `registerBoxes`).
     * `0`/`1` disables refinement; `2..=4` selects `4^3` (`18.75 cm`); `5+` selects `8^3` (`9.375 cm`).
     * Returns the effective subdivision factor. Preserved across `registerBoxes` resets.
     */
    enableRefinement(subdivisions: number): number;
    /**
     * All erased global grid cell coordinates `[gx, gy, gz, ...]` for `sourceId`.
     */
    erasedCells(source_id: number): Int32Array;
    /**
     * Opt-in fracture splitter for large detached clusters: partitions the retained cluster into
     * `1..=6` watertight sealed 6-connected sub-pieces in ONE combined render mesh (same 8-float
     * vertex format as `detachedClusterVertices` plus per-vertex `Uint8Array` piece IDs).
     * Returns camelCase JSON `{ clusterId, pieceCount, vertexCount, indexCount, pieces: [...] }`.
     * Read the generated buffers via `fracturedClusterVertices()`, `fracturedClusterIndices()`,
     * `fracturedClusterPieceIds()`, and `fracturedClusterIsFractureFace()`.
     */
    fractureCluster(cluster_id: number, target_pieces?: number | null, seed?: number | null): string;
    fracturedClusterIndices(): Uint32Array;
    fracturedClusterIsFractureFace(): Uint8Array;
    fracturedClusterPieceIds(): Uint8Array;
    fracturedClusterVertices(): Float32Array;
    isCompletelyRemoved(source_id: number): boolean;
    /**
     * Create a sparse exact-bounds destruction world (`cell_size = 0.75`, `bedrock_y = -4.5`).
     */
    constructor(cell_size?: number | null, bedrock_y?: number | null);
    /**
     * ALL global grid cells `[gx, gy, gz, ...]` fully cleared by the most recent brush
     * (including empty air cells next to facades/decorations PLUS all removed cells of detached clusters).
     */
    newlyCarvedCells(): Int32Array;
    /**
     * Grid cell coordinates `[gx, gy, gz, ...]` erased from `sourceId` by the most recent carve.
     */
    newlyErasedCells(source_id: number): Int32Array;
    /**
     * Exact count of microvoxels (or coarse cells when `refinement == 1`) removed from `sourceId`
     * during the most recent carve, including repeated cuts inside previously partial cells.
     */
    newlyErasedMicroCount(source_id: number): number;
    /**
     * Opt-in bounded last-carve point samples of real newly erased material quantized onto the
     * exact global `cell_size / 100` lattice (`7.5 mm` when `cell_size = 0.75 m`): flat
     * `[px, py, pz, nx, ny, nz, sourceId, ...]` (`7` floats/grain, zero `/100` world allocation).
     */
    newlyFracturedGrains(limit: number): Float32Array;
    /**
     * Sparse `8x8x8` bitmask deltas for partially carved global coarse cells from the most recent
     * carve: repeated 19-`i32` records `[gx, gy, gz, word0, ..., word15]` (`erased = 1` at bit
     * `sx + 8 * (sz + 8 * sy)`, 32 bits/word). All-ones (`-1` x 16) denotes a dropped/cleared page.
     */
    newlyRefinedCells(): Int32Array;
    /**
     * Raycast against surviving intact and residual solid AABBs.
     * Returns `[distance, px, py, pz, nx, ny, nz, sourceId]` or empty array on miss.
     */
    raycast(ox: number, oy: number, oz: number, dx: number, dy: number, dz: number, max_dist: number): Float32Array;
    /**
     * Current count of live sparse partial coarse-cell pages in the global refinement mask.
     */
    refinedPageCount(): number;
    /**
     * Current boundary refinement subdivision factor (`1`, `4`, or `8`).
     */
    refinement(): number;
    /**
     * Register ordered axis-aligned boxes (`6` floats per box: `minX, minY, minZ, maxX, maxY, maxZ`).
     * Optional `flags` (`u8` per box: `1 = anchored`, `2 = indestructible`).
     */
    registerBoxes(bounds: Float32Array | number[], flags?: Uint8Array | number[] | null): number;
    releaseClusterMesh(cluster_id: number): void;
    removedIds(): Uint32Array;
    /**
     * Greedy-merged solid residual AABBs (`6` floats/box) clipped to original bounds.
     */
    residualBoxes(source_id: number): Float32Array;
    /**
     * Sample highest solid ground surface at `(x, z)` at or below `maxY` down to `minY` (`NaN` if open void).
     */
    sampleGroundY(x: number, z: number, max_y: number, min_y?: number | null): number;
    /**
     * Drain detached unsupported structural clusters generated since last call.
     * Returns a JSON array of `{ id, source_id, center, half_extents, mass, voxel_count, velocity }`.
     * Fetch each cluster's mesh via `detachedClusterVertices(id)` / `detachedClusterIndices(id)`.
     */
    takeDetachedClusters(): string;
}

/**
 * General sparse `16x16x16` chunked SDF + blocky voxel terrain & destruction world
 * (`godot_voxel` architecture with greedy AO meshing, multi-LOD Dual Surface Nets,
 * DDA raycast, capsule collision, structural collapse, and binary `KVX1` edit logs).
 */
export class VoxelWorld {
    free(): void;
    [Symbol.dispose](): void;
    applyEditLog(bytes: Uint8Array | number[]): number;
    carveCapsule(ax: number, ay: number, az: number, bx: number, by: number, bz: number, radius: number, power: number, softness: number): Int32Array;
    carveSphere(x: number, y: number, z: number, radius: number, power: number, softness: number): Int32Array;
    encodeEditLog(): Uint8Array;
    lastMeshIndices(): Uint32Array;
    lastMeshVertices(): Float32Array;
    constructor(voxel_size?: number | null);
    /**
     * Remesh chunk `(cx, cy, cz)`. `mode`: `0 = BlockyGreedy`, `1 = SmoothSurfaceNets`.
     * Populates `lastMeshVertices()` (12 floats/vert: pos3, norm3, uv2, col4) and `lastMeshIndices()`.
     */
    remeshChunk(cx: number, cy: number, cz: number, mode: number, lod: number): number;
    sampleGroundY(x: number, z: number, max_y: number, min_y: number): number;
    stampBox(min_x: number, min_y: number, min_z: number, max_x: number, max_y: number, max_z: number, material: number, flags: number): number;
    voxelSize(): number;
}

export type InitInput = RequestInfo | URL | Response | BufferSource | WebAssembly.Module;

export interface InitOutput {
    readonly memory: WebAssembly.Memory;
    readonly __wbg_destructionworld_free: (a: number, b: number) => void;
    readonly __wbg_voxelworld_free: (a: number, b: number) => void;
    readonly destructionworld_bedrockY: (a: number) => number;
    readonly destructionworld_boxCount: (a: number) => number;
    readonly destructionworld_boxErasedMask: (a: number, b: number) => [number, number];
    readonly destructionworld_boxMaskMeta: (a: number, b: number) => [number, number];
    readonly destructionworld_carveBox: (a: number, b: number, c: number, d: number, e: number, f: number, g: number) => [number, number];
    readonly destructionworld_carveCapsule: (a: number, b: number, c: number, d: number, e: number, f: number, g: number, h: number) => [number, number];
    readonly destructionworld_carveSphere: (a: number, b: number, c: number, d: number, e: number) => [number, number];
    readonly destructionworld_cellSize: (a: number) => number;
    readonly destructionworld_clearFractureCache: (a: number) => void;
    readonly destructionworld_cutMeshIndices: (a: number, b: number) => [number, number];
    readonly destructionworld_cutMeshVertices: (a: number, b: number) => [number, number];
    readonly destructionworld_detachedClusterIndices: (a: number, b: number) => [number, number];
    readonly destructionworld_detachedClusterVertices: (a: number, b: number) => [number, number];
    readonly destructionworld_enableRefinement: (a: number, b: number) => [number, number, number];
    readonly destructionworld_erasedCells: (a: number, b: number) => [number, number];
    readonly destructionworld_fractureCluster: (a: number, b: number, c: number, d: number) => [number, number];
    readonly destructionworld_fracturedClusterIndices: (a: number) => [number, number];
    readonly destructionworld_fracturedClusterIsFractureFace: (a: number) => [number, number];
    readonly destructionworld_fracturedClusterPieceIds: (a: number) => [number, number];
    readonly destructionworld_fracturedClusterVertices: (a: number) => [number, number];
    readonly destructionworld_isCompletelyRemoved: (a: number, b: number) => number;
    readonly destructionworld_new: (a: number, b: number) => [number, number, number];
    readonly destructionworld_newlyCarvedCells: (a: number) => [number, number];
    readonly destructionworld_newlyErasedCells: (a: number, b: number) => [number, number];
    readonly destructionworld_newlyErasedMicroCount: (a: number, b: number) => number;
    readonly destructionworld_newlyFracturedGrains: (a: number, b: number) => [number, number];
    readonly destructionworld_newlyRefinedCells: (a: number) => [number, number];
    readonly destructionworld_raycast: (a: number, b: number, c: number, d: number, e: number, f: number, g: number, h: number) => [number, number];
    readonly destructionworld_refinedPageCount: (a: number) => number;
    readonly destructionworld_refinement: (a: number) => number;
    readonly destructionworld_registerBoxes: (a: number, b: number, c: number, d: number, e: number) => [number, number, number];
    readonly destructionworld_releaseClusterMesh: (a: number, b: number) => void;
    readonly destructionworld_removedIds: (a: number) => [number, number];
    readonly destructionworld_residualBoxes: (a: number, b: number) => [number, number];
    readonly destructionworld_sampleGroundY: (a: number, b: number, c: number, d: number, e: number) => number;
    readonly destructionworld_takeDetachedClusters: (a: number) => [number, number];
    readonly voxelworld_applyEditLog: (a: number, b: number, c: number) => [number, number, number];
    readonly voxelworld_carveCapsule: (a: number, b: number, c: number, d: number, e: number, f: number, g: number, h: number, i: number, j: number) => [number, number];
    readonly voxelworld_carveSphere: (a: number, b: number, c: number, d: number, e: number, f: number, g: number) => [number, number];
    readonly voxelworld_encodeEditLog: (a: number) => [number, number];
    readonly voxelworld_lastMeshIndices: (a: number) => [number, number];
    readonly voxelworld_lastMeshVertices: (a: number) => [number, number];
    readonly voxelworld_new: (a: number) => [number, number, number];
    readonly voxelworld_remeshChunk: (a: number, b: number, c: number, d: number, e: number, f: number) => number;
    readonly voxelworld_sampleGroundY: (a: number, b: number, c: number, d: number, e: number) => number;
    readonly voxelworld_stampBox: (a: number, b: number, c: number, d: number, e: number, f: number, g: number, h: number, i: number) => number;
    readonly voxelworld_voxelSize: (a: number) => number;
    readonly __wbindgen_externrefs: WebAssembly.Table;
    readonly __wbindgen_free: (a: number, b: number, c: number) => void;
    readonly __externref_table_dealloc: (a: number) => void;
    readonly __wbindgen_malloc: (a: number, b: number) => number;
    readonly __wbindgen_start: () => void;
}

export type SyncInitInput = BufferSource | WebAssembly.Module;

/**
 * Instantiates the given `module`, which can either be bytes or
 * a precompiled `WebAssembly.Module`.
 *
 * @param {{ module: SyncInitInput }} module - Passing `SyncInitInput` directly is deprecated.
 *
 * @returns {InitOutput}
 */
export function initSync(module: { module: SyncInitInput } | SyncInitInput): InitOutput;

/**
 * If `module_or_path` is {RequestInfo} or {URL}, makes a request and
 * for everything else, calls `WebAssembly.instantiate` directly.
 *
 * @param {{ module_or_path: InitInput | Promise<InitInput> }} module_or_path - Passing `InitInput` directly is deprecated.
 *
 * @returns {Promise<InitOutput>}
 */
export default function __wbg_init (module_or_path?: { module_or_path: InitInput | Promise<InitInput> } | InitInput | Promise<InitInput>): Promise<InitOutput>;
