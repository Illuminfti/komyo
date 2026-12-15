/* tslint:disable */
/* eslint-disable */

/**
 * Persistent reusable Ozz animation clip handle with an internal `SamplingContext`
 * for zero-allocation per-frame playback at arbitrary normalized ratios `[0.0, 1.0]`.
 */
export class OzzClip {
    free(): void;
    [Symbol.dispose](): void;
    duration(): number;
    name(): string;
    /**
     * Load an `ozz-animation` v7 little-endian binary clip.
     */
    constructor(ozz_bytes: Uint8Array | number[]);
    numTracks(): number;
    /**
     * Evaluate all joint rotations at normalized `ratio` (`[0.0, 1.0]`).
     * Returns `numTracks * 4` XYZW floats followed by `3` root XYZ translation floats.
     */
    sampleAt(ratio: number): Float32Array;
    /**
     * Evaluate full TRS (`numTracks * 10`: `[tx, ty, tz, rx, ry, rz, rw, sx, sy, sz]` per joint).
     */
    sampleTrsAt(ratio: number): Float32Array;
}

/**
 * Sample an official `ozz-animation` v7 little-endian clip into a track-major `Float32Array`:
 * `joints * frames * 4` XYZW rotations in Ozz skeleton DFS order followed by `frames * 3` root XYZ
 * translations, with both endpoints (`0.0` and `1.0`) included.
 */
export function sampleClip(ozz_bytes: Uint8Array | number[], joints: number, frames: number, duration_seconds: number): Float32Array;

export type InitInput = RequestInfo | URL | Response | BufferSource | WebAssembly.Module;

export interface InitOutput {
    readonly memory: WebAssembly.Memory;
    readonly __wbg_ozzclip_free: (a: number, b: number) => void;
    readonly ozzclip_duration: (a: number) => number;
    readonly ozzclip_name: (a: number) => [number, number];
    readonly ozzclip_new: (a: number, b: number) => [number, number, number];
    readonly ozzclip_numTracks: (a: number) => number;
    readonly ozzclip_sampleAt: (a: number, b: number) => [number, number, number, number];
    readonly ozzclip_sampleTrsAt: (a: number, b: number) => [number, number, number, number];
    readonly sampleClip: (a: number, b: number, c: number, d: number, e: number) => [number, number, number, number];
    readonly __wbindgen_externrefs: WebAssembly.Table;
    readonly __wbindgen_free: (a: number, b: number, c: number) => void;
    readonly __wbindgen_malloc: (a: number, b: number) => number;
    readonly __externref_table_dealloc: (a: number) => void;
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
