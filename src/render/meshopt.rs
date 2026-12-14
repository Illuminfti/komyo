#![cfg_attr(not(feature = "full"), allow(dead_code))]
//! Post-transform vertex cache optimization (packed Tipsify cache-aware
//! triangle reordering), skinned bone-count bucketed vertex cache optimization,
//! vertex fetch reordering, compact 32-byte skin vertex packing, and active
//! joint palette compaction.
use bytemuck::{Pod, Zeroable};

use crate::{Rig, Vertex, motion::Influence};

// Tuned for both 16-entry (SwiftShader/mobile) and 32-entry desktop post-transform caches.
const CACHE_SIZE: u32 = 20;
const MAX_CANDIDATES: usize = 64;

/// Interleaved 32-byte skinned vertex for GPU skinning.
/// Weights are sorted descending and quantized to `u16` summing to `65535`,
/// preserving zero weights strictly as `0`.
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
#[repr(C)]
pub(crate) struct CompactSkinVertex {
    pub position: [f32; 3],
    pub uv: [f32; 2],
    pub joints: [u8; 4],
    pub weights: [u16; 4],
}

const _: () = assert!(size_of::<CompactSkinVertex>() == 32);

/// All active joints across every skin of a GPU-compatible actor packed into
/// a single compact table (at most 256 entries, enabling one UBO per actor).
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct CompactActorPalette {
    /// Compact joint entries as `(skin_id, orig_joint_idx)`, ordered by
    /// skeleton node index so consecutive entries share `vp_root * world[node]`.
    pub entries: Vec<(usize, usize)>,
    /// Indexed by `skin_id`: `remaps[skin][orig_joint]` gives the compact `u8`
    /// index into `entries` (empty for skins unused by the actor).
    pub remaps: Vec<Vec<u8>>,
}

impl CompactActorPalette {
    #[must_use]
    pub(crate) fn remap(&self, skin: usize) -> &[u8] {
        &self.remaps[skin]
    }
}

#[derive(Clone, Copy, Default)]
struct LiveVertex {
    valence: u32,
    cache_time: u32,
}

#[derive(Clone, Copy, Default)]
struct AdjSpan {
    offset: u32,
    end: u32,
}

struct VcacheScratch {
    live: Vec<LiveVertex>,
    spans: Vec<AdjSpan>,
    active_verts: Vec<u32>,
    adj: Vec<u32>,
    emitted: Vec<u64>,
    dead_end: Vec<u32>,
}

impl VcacheScratch {
    fn new(vertex_count: usize, max_indices: usize) -> Self {
        Self {
            live: vec![LiveVertex::default(); vertex_count],
            spans: vec![AdjSpan::default(); vertex_count],
            active_verts: Vec::with_capacity(vertex_count.min(max_indices)),
            adj: Vec::with_capacity(max_indices),
            emitted: Vec::with_capacity((max_indices / 3).div_ceil(64)),
            dead_end: Vec::with_capacity(vertex_count.min(max_indices)),
        }
    }
}

#[inline]
fn count_active_bones(inf: &Influence) -> u8 {
    let mut active = 0u8;
    for weight in inf.weights {
        if weight > 0.0 && weight.is_finite() {
            active += 1;
        }
    }
    active.clamp(1, 4)
}

#[inline]
fn add_valence(vert: u32, live: &mut [LiveVertex], active_verts: &mut Vec<u32>) {
    let entry = &mut live[vert as usize];
    if entry.valence == 0 {
        active_verts.push(vert);
    }
    entry.valence += 1;
}

fn build_bucket_adjacency(indices: &[u32], scratch: &mut VcacheScratch) -> usize {
    scratch.active_verts.clear();
    for tri in indices.chunks_exact(3) {
        let (v0, v1, v2) = (tri[0], tri[1], tri[2]);
        add_valence(v0, &mut scratch.live, &mut scratch.active_verts);
        if v1 != v0 {
            add_valence(v1, &mut scratch.live, &mut scratch.active_verts);
        }
        if v2 != v0 && v2 != v1 {
            add_valence(v2, &mut scratch.live, &mut scratch.active_verts);
        }
    }
    if scratch.active_verts.is_empty() {
        return usize::MAX;
    }

    let mut total_refs = 0u32;
    for &vert in &scratch.active_verts {
        let vi = vert as usize;
        let val = scratch.live[vi].valence;
        scratch.live[vi].cache_time = 0;
        scratch.spans[vi] = AdjSpan {
            offset: total_refs,
            end: total_refs,
        };
        total_refs += val;
    }

    scratch.adj.resize(total_refs as usize, 0);
    for (tri_idx, tri) in indices.chunks_exact(3).enumerate() {
        #[allow(clippy::cast_possible_truncation)]
        let tri_u32 = tri_idx as u32;
        let (v0, v1, v2) = (tri[0], tri[1], tri[2]);
        let s0 = &mut scratch.spans[v0 as usize];
        scratch.adj[s0.end as usize] = tri_u32;
        s0.end += 1;
        if v1 != v0 {
            let s1 = &mut scratch.spans[v1 as usize];
            scratch.adj[s1.end as usize] = tri_u32;
            s1.end += 1;
        }
        if v2 != v0 && v2 != v1 {
            let s2 = &mut scratch.spans[v2 as usize];
            scratch.adj[s2.end as usize] = tri_u32;
            s2.end += 1;
        }
    }
    scratch.active_verts[0] as usize
}

#[inline]
fn touch_corner(
    vert: u32,
    cur_u32: u32,
    time: &mut u32,
    live: &mut [LiveVertex],
    dead_end: &mut Vec<u32>,
    candidates: &mut [u32; MAX_CANDIDATES],
    cand_len: &mut usize,
) {
    if vert == cur_u32 {
        return;
    }
    let state = &mut live[vert as usize];
    let missed = time.wrapping_sub(state.cache_time) > CACHE_SIZE;
    if missed {
        state.cache_time = *time;
        *time += 1;
    }
    state.valence -= 1;
    if state.valence > 0 {
        if missed {
            dead_end.push(vert);
        }
        if *cand_len < MAX_CANDIDATES {
            candidates[*cand_len] = vert;
            *cand_len += 1;
        }
    }
}

fn pick_next_vertex(
    candidates: &[u32],
    time: u32,
    scratch: &mut VcacheScratch,
    scan_pos: &mut usize,
) -> usize {
    let mut best_vert = usize::MAX;
    let mut best_prio = 0u32;
    for &vert in candidates {
        let vi = vert as usize;
        let state = scratch.live[vi];
        if state.valence == 0 {
            continue;
        }
        let age = time.wrapping_sub(state.cache_time);
        let prio = if age + 2 * state.valence <= CACHE_SIZE {
            age + 1
        } else {
            1
        };
        if prio > best_prio {
            best_prio = prio;
            best_vert = vi;
        }
    }
    if best_vert != usize::MAX {
        return best_vert;
    }
    while let Some(vert) = scratch.dead_end.pop() {
        let vi = vert as usize;
        if scratch.live[vi].valence > 0 {
            return vi;
        }
    }
    let active_len = scratch.active_verts.len();
    while *scan_pos < active_len {
        let vi = scratch.active_verts[*scan_pos] as usize;
        *scan_pos += 1;
        if scratch.live[vi].valence > 0 {
            return vi;
        }
    }
    usize::MAX
}

fn optimize_bucket(indices: &[u32], scratch: &mut VcacheScratch, out: &mut Vec<u32>) {
    if indices.len() <= 48 {
        out.extend_from_slice(indices);
        return;
    }
    let tri_count = indices.len() / 3;
    let first_active = build_bucket_adjacency(indices, scratch);
    if first_active == usize::MAX {
        return;
    }

    scratch.emitted.clear();
    scratch.emitted.resize(tri_count.div_ceil(64), 0);
    scratch.dead_end.clear();

    let mut time = CACHE_SIZE + 1;
    let mut scan_pos = 1usize;
    let mut cur_vert = first_active;
    let mut candidates = [0u32; MAX_CANDIDATES];

    while cur_vert != usize::MAX {
        let mut cand_len = 0usize;

        {
            let cur = &mut scratch.live[cur_vert];
            if time.wrapping_sub(cur.cache_time) > CACHE_SIZE {
                cur.cache_time = time;
                time += 1;
            }
            cur.valence = 0;
        }
        let span = scratch.spans[cur_vert];
        let (start, end) = (span.offset as usize, span.end as usize);
        #[allow(clippy::cast_possible_truncation)]
        let cur_u32 = cur_vert as u32;

        for &tri_u32 in &scratch.adj[start..end] {
            let tri_idx = tri_u32 as usize;
            let word = &mut scratch.emitted[tri_idx >> 6];
            let mask = 1u64 << (tri_idx & 63);
            if (*word & mask) != 0 {
                continue;
            }
            *word |= mask;

            let base = tri_idx * 3;
            let (i0, i1, i2) = (indices[base], indices[base + 1], indices[base + 2]);
            out.extend_from_slice(&[i0, i1, i2]);

            touch_corner(
                i0,
                cur_u32,
                &mut time,
                &mut scratch.live,
                &mut scratch.dead_end,
                &mut candidates,
                &mut cand_len,
            );
            if i1 != i0 {
                touch_corner(
                    i1,
                    cur_u32,
                    &mut time,
                    &mut scratch.live,
                    &mut scratch.dead_end,
                    &mut candidates,
                    &mut cand_len,
                );
            }
            if i2 != i0 && i2 != i1 {
                touch_corner(
                    i2,
                    cur_u32,
                    &mut time,
                    &mut scratch.live,
                    &mut scratch.dead_end,
                    &mut candidates,
                    &mut cand_len,
                );
            }
        }

        cur_vert = pick_next_vertex(&candidates[..cand_len], time, scratch, &mut scan_pos);
    }
}

/// Reorder triangle indices for post-transform vertex cache locality in strict
/// linear time. Preserves exact triangle count, exact triangle multiset, and
/// exact winding of every triangle.
#[must_use]
pub(crate) fn optimize_vertex_cache(indices: &[u32], vertex_count: usize) -> Vec<u32> {
    if indices.len() < 3 || vertex_count == 0 || !indices.len().is_multiple_of(3) {
        return indices.to_vec();
    }
    if indices.iter().any(|&idx| (idx as usize) >= vertex_count) {
        return indices.to_vec();
    }

    let mut scratch = VcacheScratch::new(vertex_count, indices.len());
    let mut out = Vec::with_capacity(indices.len());
    optimize_bucket(indices, &mut scratch, &mut out);
    out
}

/// Optimize a skinned index buffer while preserving an optional `[0..split)` / `[split..)`
/// triangle partition (used by `VrmFirstPersonMode::Auto` body/head draw-range clamping).
#[must_use]
pub(crate) fn optimize_skinned_vertex_cache_partitioned(
    indices: &[u32],
    influences: &[Influence],
    vertex_count: usize,
    split: Option<usize>,
) -> Vec<u32> {
    if let Some(body_cnt) = split
        && body_cnt > 0
        && body_cnt < indices.len()
    {
        let mut out = optimize_skinned_vertex_cache(&indices[..body_cnt], influences, vertex_count);
        out.extend(optimize_skinned_vertex_cache(
            &indices[body_cnt..],
            influences,
            vertex_count,
        ));
        out
    } else {
        optimize_skinned_vertex_cache(indices, influences, vertex_count)
    }
}

/// Partition skinned triangles into 4 contiguous buckets by max active bone
/// count (`1..=4`) so SIMD vertex shaders stay branch-coherent, then run fast
/// vertex-cache optimization within each bucket. Preserves exact triangle count,
/// exact triangle multiset, and exact winding of every triangle.
#[must_use]
pub(crate) fn optimize_skinned_vertex_cache(
    indices: &[u32],
    influences: &[Influence],
    vertex_count: usize,
) -> Vec<u32> {
    if indices.len() < 3
        || vertex_count == 0
        || !indices.len().is_multiple_of(3)
        || influences.len() < vertex_count
    {
        return optimize_vertex_cache(indices, vertex_count);
    }
    let vert_bones: Vec<u8> = influences[..vertex_count]
        .iter()
        .map(count_active_bones)
        .collect();

    let mut counts = [0usize; 4];
    for tri in indices.chunks_exact(3) {
        let (i0, i1, i2) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
        if i0 >= vertex_count || i1 >= vertex_count || i2 >= vertex_count {
            return indices.to_vec();
        }
        let max_b = vert_bones[i0].max(vert_bones[i1]).max(vert_bones[i2]);
        counts[usize::from(max_b - 1)] += 3;
    }

    let non_empty = counts.iter().filter(|&&cnt| cnt > 0).count();
    if non_empty <= 1 {
        return optimize_vertex_cache(indices, vertex_count);
    }

    let mut starts = [0usize; 4];
    let mut cursor = 0usize;
    for slot in 0..4 {
        starts[slot] = cursor;
        cursor += counts[slot];
    }
    let mut write_pos = starts;
    let mut packed_buckets = vec![0u32; indices.len()];
    for tri in indices.chunks_exact(3) {
        let max_b = vert_bones[tri[0] as usize]
            .max(vert_bones[tri[1] as usize])
            .max(vert_bones[tri[2] as usize]);
        let slot = usize::from(max_b - 1);
        let dst = write_pos[slot];
        packed_buckets[dst] = tri[0];
        packed_buckets[dst + 1] = tri[1];
        packed_buckets[dst + 2] = tri[2];
        write_pos[slot] = dst + 3;
    }

    let max_bucket = counts.into_iter().max().unwrap_or(0);
    let mut scratch = VcacheScratch::new(vertex_count, max_bucket);
    let mut out = Vec::with_capacity(indices.len());
    for slot in 0..4 {
        let len = counts[slot];
        if len > 0 {
            let begin = starts[slot];
            optimize_bucket(&packed_buckets[begin..begin + len], &mut scratch, &mut out);
        }
    }
    out
}

/// Reorder vertices in first-reference order of `indices` (preserving any
/// unreferenced vertices at the end so `vertex_count` is unchanged), remapping
/// `indices` in-place. Returns `new_to_old` where `new_verts[i] = old_verts[new_to_old[i]]`.
#[must_use]
pub(crate) fn optimize_vertex_fetch(indices: &mut [u32], vertex_count: usize) -> Vec<usize> {
    let mut old_to_new = vec![u32::MAX; vertex_count];
    let mut new_to_old = Vec::with_capacity(vertex_count);
    let mut next_id = 0u32;

    for idx in indices.iter_mut() {
        let old = *idx as usize;
        if old < vertex_count {
            let slot = &mut old_to_new[old];
            if *slot == u32::MAX {
                *slot = next_id;
                next_id += 1;
                new_to_old.push(old);
            }
            *idx = *slot;
        }
    }

    if new_to_old.len() < vertex_count {
        for (old, &mapped) in old_to_new.iter().enumerate() {
            if mapped == u32::MAX {
                new_to_old.push(old);
            }
        }
    }

    new_to_old
}

#[inline]
fn sort_pairs_desc(pairs: &mut [(u16, f32); 4]) {
    // Optimal 5-comparator sorting network for 4 elements (zero slice::sort overhead).
    if pairs[0].1 < pairs[1].1 {
        pairs.swap(0, 1);
    }
    if pairs[2].1 < pairs[3].1 {
        pairs.swap(2, 3);
    }
    if pairs[0].1 < pairs[2].1 {
        pairs.swap(0, 2);
    }
    if pairs[1].1 < pairs[3].1 {
        pairs.swap(1, 3);
    }
    if pairs[1].1 < pairs[2].1 {
        pairs.swap(1, 2);
    }
}

#[inline]
fn quantize_multi_weights(pairs: &[(u16, f32); 4], active: usize) -> [u16; 4] {
    let mut sum = 0.0f32;
    for &(_, weight) in &pairs[..active] {
        sum += weight;
    }
    let scale = 65_535.0 / sum;

    let mut fracs = [-1.0f32; 4];
    let mut quant = [0u32; 4];
    let mut q_sum = 0u32;
    for idx in 0..active {
        let scaled_val = (pairs[idx].1 * scale).clamp(0.0, 65_535.0);
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let quantized = (scaled_val as u32).max(1);
        #[allow(clippy::cast_precision_loss)]
        {
            fracs[idx] = scaled_val - quantized as f32;
        }
        quant[idx] = quantized;
        q_sum += quantized;
    }

    if q_sum < 65_535 {
        let mut rem = (65_535 - q_sum) as usize;
        let take = rem.min(active);
        for _ in 0..take {
            let mut best = 0usize;
            let mut best_frac = fracs[0];
            for (idx, &frac) in fracs[..active].iter().enumerate().skip(1) {
                if frac > best_frac {
                    best_frac = frac;
                    best = idx;
                }
            }
            quant[best] += 1;
            fracs[best] = -2.0;
            rem -= 1;
        }
        if rem > 0 {
            #[allow(clippy::cast_possible_truncation)]
            {
                quant[0] += rem as u32;
            }
        }
    } else if q_sum > 65_535 {
        let excess = q_sum - 65_535;
        for _ in 0..excess {
            // Decrementing the rightmost active slot > 1 preserves descending order
            // and keeps every active slot strictly >= 1.
            if let Some(slot) = quant[..active].iter_mut().rev().find(|val| **val > 1) {
                *slot -= 1;
            }
        }
    }

    #[allow(clippy::cast_possible_truncation)]
    [
        quant[0] as u16,
        quant[1] as u16,
        quant[2] as u16,
        quant[3] as u16,
    ]
}

/// Normalize weights, sort `(joint, weight)` descending, map active joints via
/// `remap`, and quantize weights to `u16` summing to exactly `65535` with
/// `weights[k] == 0` iff the original weight was `0`.
/// Returns `(packed_vertex, active_count)` where `active_count` is in `1..=4`.
#[inline(never)]
#[must_use]
pub(crate) fn pack_skin_vertex(
    vertex: &Vertex,
    inf: &Influence,
    remap: &[u8],
) -> (CompactSkinVertex, u8) {
    let [w0, w1, w2, w3] = inf
        .weights
        .map(|w| if w > 0.0 && w.is_finite() { w } else { 0.0 });

    // Fast path for 1-bone vertices (~40% of rigged characters): zero sort, zero div.
    if w1 == 0.0 && w2 == 0.0 && w3 == 0.0 {
        let j0 = if w0 > 0.0 {
            remap[usize::from(inf.joints[0])]
        } else {
            remap.get(usize::from(inf.joints[0])).copied().unwrap_or(0)
        };
        return (
            CompactSkinVertex {
                position: vertex.position,
                uv: vertex.uv,
                joints: [j0; 4],
                weights: [65_535, 0, 0, 0],
            },
            1,
        );
    }

    // Fast path for 2-bone vertices in slots 0..2 (~35% of rigged characters).
    if w0 > 0.0 && w1 > 0.0 && w2 == 0.0 && w3 == 0.0 {
        let (hi_j, hi_w, lo_j, lo_w) = if w0 >= w1 {
            (inf.joints[0], w0, inf.joints[1], w1)
        } else {
            (inf.joints[1], w1, inf.joints[0], w0)
        };
        let mj0 = remap[usize::from(hi_j)];
        let mj1 = remap[usize::from(lo_j)];
        let norm0 = (hi_w / (hi_w + lo_w) * 65_535.0).clamp(0.0, 65_535.0);
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let q0 = ((norm0 + 0.5) as u32).clamp(32_768, 65_534);
        let q1 = 65_535 - q0;
        #[allow(clippy::cast_possible_truncation)]
        return (
            CompactSkinVertex {
                position: vertex.position,
                uv: vertex.uv,
                joints: [mj0, mj1, mj0, mj0],
                weights: [q0 as u16, q1 as u16, 0, 0],
            },
            2,
        );
    }

    let mut pairs = [
        (inf.joints[0], w0),
        (inf.joints[1], w1),
        (inf.joints[2], w2),
        (inf.joints[3], w3),
    ];
    sort_pairs_desc(&mut pairs);

    let active = pairs
        .iter()
        .take_while(|&&(_, weight)| weight > 0.0)
        .count();
    if active <= 1 {
        let j0 = if active == 1 {
            remap[usize::from(pairs[0].0)]
        } else {
            remap.get(usize::from(pairs[0].0)).copied().unwrap_or(0)
        };
        return (
            CompactSkinVertex {
                position: vertex.position,
                uv: vertex.uv,
                joints: [j0; 4],
                weights: [65_535, 0, 0, 0],
            },
            1,
        );
    }

    let weights = quantize_multi_weights(&pairs, active);
    let first_joint = remap[usize::from(pairs[0].0)];
    let mut joints = [first_joint; 4];
    for idx in 0..active {
        joints[idx] = remap[usize::from(pairs[idx].0)];
    }
    let active_u8 = u8::try_from(active).expect("active count in 1..=4");
    (
        CompactSkinVertex {
            position: vertex.position,
            uv: vertex.uv,
            joints,
            weights,
        },
        active_u8,
    )
}

/// Compute which original joint indices in `skin` have positive weight across
/// all bindings using `skin`. Returns `(active_orig_joints, orig_to_compact)`.
#[must_use]
pub(crate) fn compact_active_joints(rig: &Rig, skin: usize) -> (Vec<usize>, Vec<u8>) {
    let count = rig.palette(skin).len();
    let mut used = vec![false; count];
    for (_, binding_skin, _, influences) in rig.gpu_bindings() {
        if binding_skin != skin {
            continue;
        }
        for inf in influences {
            for (joint, weight) in inf.joints.into_iter().zip(inf.weights) {
                if weight > 0.0 {
                    used[usize::from(joint)] = true;
                }
            }
        }
    }

    let mut active = Vec::new();
    let mut remap = vec![0u8; count];
    for (orig, &is_used) in used.iter().enumerate() {
        if is_used {
            remap[orig] = u8::try_from(active.len()).expect("active skin joints fit in u8");
            active.push(orig);
        }
    }
    if active.is_empty() && count > 0 {
        active.push(0);
    }
    (active, remap)
}

/// Pack all active joints across every skin of a GPU-compatible rig into a
/// single compact table if total active `(skin, orig_joint)` entries <= 256.
/// Returns `None` if the rig is not GPU-compatible or exceeds 256 active entries.
#[must_use]
pub(crate) fn compact_actor_joints(rig: &Rig) -> Option<CompactActorPalette> {
    if !rig.gpu_compatible() {
        return None;
    }

    let mut max_skin = None;
    for (_, skin, _, _) in rig.gpu_bindings() {
        max_skin = Some(max_skin.map_or(skin, |cur_max: usize| cur_max.max(skin)));
    }
    let skin_slots = max_skin? + 1;
    let mut used_per_skin: Vec<Vec<bool>> = vec![Vec::new(); skin_slots];

    for (_, skin, _, influences) in rig.gpu_bindings() {
        let used = &mut used_per_skin[skin];
        if used.is_empty() {
            used.resize(rig.palette(skin).len(), false);
        }
        for inf in influences {
            for (joint, weight) in inf.joints.into_iter().zip(inf.weights) {
                if weight > 0.0 {
                    used[usize::from(joint)] = true;
                }
            }
        }
    }

    let mut entries = Vec::new();
    for (skin, used) in used_per_skin.iter().enumerate() {
        for (orig, &is_used) in used.iter().enumerate() {
            if is_used {
                entries.push((skin, orig));
            }
        }
    }
    if entries.is_empty() || entries.len() > Rig::GPU_MAX_JOINTS {
        return None;
    }

    // Group entries sharing the same skeleton node so write_projected_palette
    // computes vp_root * world[node] only once per unique node.
    crate::compact_sort_by(&mut entries, |&(sa, oa), &(sb, ob)| {
        (rig.joint_node(sa, oa), sa, oa).cmp(&(rig.joint_node(sb, ob), sb, ob))
    });

    let mut remaps = vec![Vec::new(); skin_slots];
    for (skin, used) in used_per_skin.iter().enumerate() {
        if !used.is_empty() {
            remaps[skin].resize(used.len(), 0);
        }
    }
    for (compact, &(skin, orig)) in entries.iter().enumerate() {
        remaps[skin][orig] = u8::try_from(compact).expect("actor palette fits in u8");
    }

    Some(CompactActorPalette { entries, remaps })
}

#[cfg(test)]
mod tests {
    use super::*;
    use glam::Mat4;
    use serde_json::{Value, json};
    use std::time::Instant;

    fn fifo_acmr(indices: &[u32], cache_size: usize) -> f64 {
        let mut fifo = std::collections::VecDeque::with_capacity(cache_size);
        let mut misses = 0usize;
        for &idx in indices {
            if !fifo.contains(&idx) {
                misses += 1;
                if fifo.len() == cache_size {
                    fifo.pop_front();
                }
                fifo.push_back(idx);
            }
        }
        let tris = indices.len() / 3;
        #[allow(clippy::cast_precision_loss)]
        {
            misses as f64 / tris as f64
        }
    }

    fn canonical_winding_triangles(indices: &[u32]) -> Vec<[u32; 3]> {
        let mut tris: Vec<[u32; 3]> = indices
            .chunks_exact(3)
            .map(|tri| {
                let (a, b, c) = (tri[0], tri[1], tri[2]);
                // Cyclic rotations preserve exact triangle winding.
                let r0 = [a, b, c];
                let r1 = [b, c, a];
                let r2 = [c, a, b];
                r0.min(r1).min(r2)
            })
            .collect();
        tris.sort_unstable();
        tris
    }

    fn scrambled_grid(side: u32) -> (usize, Vec<u32>) {
        let vertex_count = ((side + 1) * (side + 1)) as usize;
        let mut tris = Vec::with_capacity((side * side * 2) as usize);
        for row in 0..side {
            for col in 0..side {
                let v0 = row * (side + 1) + col;
                let v1 = v0 + 1;
                let v2 = v0 + (side + 1);
                let v3 = v2 + 1;
                tris.push([v0, v1, v2]);
                tris.push([v1, v3, v2]);
            }
        }
        let mut seed = 0x9e37_79b9_7f4a_7c15u64;
        for idx in (1..tris.len()).rev() {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            let swap_idx = usize::try_from(seed % (idx as u64 + 1)).unwrap();
            tris.swap(idx, swap_idx);
        }
        (vertex_count, tris.into_iter().flatten().collect())
    }

    fn pack_glb(mut doc: Value, mut bin: Vec<u8>) -> Vec<u8> {
        doc["buffers"] = json!([{"byteLength": bin.len()}]);
        let mut json_bytes = serde_json::to_vec(&doc).unwrap();
        json_bytes.resize(json_bytes.len().next_multiple_of(4), b' ');
        bin.resize(bin.len().next_multiple_of(4), 0);
        let mut out = b"glTF".to_vec();
        let word = |n: usize| u32::try_from(n).unwrap().to_le_bytes();
        out.extend(word(2));
        out.extend(word(28 + json_bytes.len() + bin.len()));
        out.extend(word(json_bytes.len()));
        out.extend(b"JSON");
        out.extend(json_bytes);
        out.extend(word(bin.len()));
        out.extend(b"BIN\0");
        out.extend(bin);
        out
    }

    #[test]
    fn compact_skin_vertex_is_exact_32_bytes() {
        assert_eq!(size_of::<CompactSkinVertex>(), 32);
        assert_eq!(align_of::<CompactSkinVertex>(), 4);
    }

    #[test]
    fn vertex_cache_handles_empty_and_degenerate_inputs() {
        assert!(optimize_vertex_cache(&[], 0).is_empty());
        assert!(optimize_vertex_cache(&[], 10).is_empty());
        let bad_len = [0u32, 1];
        assert_eq!(optimize_vertex_cache(&bad_len, 4), bad_len);
        let degen = [0u32, 0, 1, 2, 2, 2, 0, 1, 2, 1, 2, 0];
        let opt = optimize_vertex_cache(&degen, 4);
        assert_eq!(opt.len(), degen.len());
        assert_eq!(
            canonical_winding_triangles(&opt),
            canonical_winding_triangles(&degen)
        );
    }

    #[test]
    fn vertex_cache_reduces_acmr_and_preserves_winding_on_scrambled_grid() {
        let (vertex_count, scrambled) = scrambled_grid(32);
        let before_acmr = fifo_acmr(&scrambled, 32);
        let optimized = optimize_vertex_cache(&scrambled, vertex_count);
        let after_acmr = fifo_acmr(&optimized, 32);

        assert_eq!(optimized.len(), scrambled.len());
        assert_eq!(
            canonical_winding_triangles(&optimized),
            canonical_winding_triangles(&scrambled)
        );
        assert!(
            after_acmr < 0.70 && after_acmr < before_acmr * 0.4,
            "expected strong ACMR reduction: before={before_acmr:.3}, after={after_acmr:.3}"
        );

        let mut fetch_indices = optimized.clone();
        let new_to_old = optimize_vertex_fetch(&mut fetch_indices, vertex_count);
        assert_eq!(new_to_old.len(), vertex_count);
        for (&orig, &remapped) in optimized.iter().zip(&fetch_indices) {
            assert_eq!(new_to_old[remapped as usize], orig as usize);
        }
    }

    #[test]
    fn skinned_vertex_cache_buckets_by_active_bones_and_preserves_winding() {
        let (vertex_count, scrambled) = scrambled_grid(24);
        let influences: Vec<Influence> = (0..vertex_count)
            .map(|idx| match idx % 4 {
                0 => Influence {
                    joints: [0, 0, 0, 0],
                    weights: [1.0, 0.0, 0.0, 0.0],
                },
                1 => Influence {
                    joints: [0, 1, 0, 0],
                    weights: [0.6, 0.4, 0.0, 0.0],
                },
                2 => Influence {
                    joints: [0, 1, 2, 0],
                    weights: [0.5, 0.3, 0.2, 0.0],
                },
                _ => Influence {
                    joints: [0, 1, 2, 3],
                    weights: [0.4, 0.3, 0.2, 0.1],
                },
            })
            .collect();

        let optimized = optimize_skinned_vertex_cache(&scrambled, &influences, vertex_count);
        assert_eq!(optimized.len(), scrambled.len());
        assert_eq!(
            canonical_winding_triangles(&optimized),
            canonical_winding_triangles(&scrambled)
        );

        // Triangles must be non-decreasing in max active bone count across the whole slice.
        let mut prev_bucket = 1u8;
        for tri in optimized.chunks_exact(3) {
            let bucket = count_active_bones(&influences[tri[0] as usize])
                .max(count_active_bones(&influences[tri[1] as usize]))
                .max(count_active_bones(&influences[tri[2] as usize]));
            assert!(
                bucket >= prev_bucket,
                "skinned buckets out of order: {bucket} after {prev_bucket}"
            );
            prev_bucket = bucket;
        }
    }

    #[test]
    fn vertex_cache_60k_triangles_speed_and_preservation() {
        // 174x174 grid = 60,552 triangles.
        let (vertex_count, scrambled) = scrambled_grid(174);
        // Warm once to fault pages, then measure median of 3 runs.
        let optimized = optimize_vertex_cache(&scrambled, vertex_count);
        assert_eq!(optimized.len(), scrambled.len());
        assert_eq!(
            canonical_winding_triangles(&optimized),
            canonical_winding_triangles(&scrambled)
        );

        #[cfg(not(debug_assertions))]
        {
            let mut times = [0.0f64; 3];
            for slot in &mut times {
                let start = Instant::now();
                let out = optimize_vertex_cache(&scrambled, vertex_count);
                *slot = start.elapsed().as_secs_f64() * 1000.0;
                assert_eq!(out.len(), scrambled.len());
            }
            times.sort_by(f64::total_cmp);
            assert!(
                times[1] < 5.0,
                "60k triangle optimization median exceeded 5ms target: {:.2} ms (runs={times:.2?})",
                times[1]
            );
        }
        let _ = Instant::now();
    }

    #[test]
    fn vertex_fetch_preserves_unreferenced_vertices_at_end() {
        let mut indices = vec![4u32, 2, 4, 1, 2, 1];
        let map = optimize_vertex_fetch(&mut indices, 6);
        assert_eq!(indices, vec![0, 1, 0, 2, 1, 2]);
        assert_eq!(map, vec![4, 2, 1, 0, 3, 5]);
    }

    #[test]
    fn pack_skin_vertex_normalizes_sorts_and_preserves_zeros_and_sum() {
        let v = Vertex {
            position: [1.0, 2.0, 3.0],
            uv: [0.25, 0.75],
            ..Vertex::default()
        };
        let remap = [10u8, 20, 30, 40, 50];

        let cases = [
            ([2, 0, 4, 1], [0.0, 1.0, 3.0, 0.0], 2u8),
            ([0, 1, 2, 3], [0.25, 0.25, 0.25, 0.25], 4u8),
            ([3, 2, 1, 0], [0.0, 0.0, 5.0, 0.0], 1u8),
            ([0, 1, 2, 3], [0.5, 0.499_999, 1e-7, 1e-7], 4u8),
            ([4, 3, 2, 1], [1e-7, 0.0, 0.999_999_9, 0.0], 2u8),
            ([0, 1, 2, 3], [0.1, 0.2, 0.3, 0.4], 4u8),
        ];

        for (joints, weights, expected_active) in cases {
            let inf = Influence { joints, weights };
            let (packed, active) = pack_skin_vertex(&v, &inf, &remap);
            assert_eq!(active, expected_active);
            assert_eq!(
                packed.position.map(f32::to_bits),
                v.position.map(f32::to_bits)
            );
            assert_eq!(packed.uv.map(f32::to_bits), v.uv.map(f32::to_bits));
            let sum: u32 = packed.weights.iter().map(|&w| u32::from(w)).sum();
            assert_eq!(sum, 65_535);
            for k in 0..3 {
                assert!(
                    packed.weights[k] >= packed.weights[k + 1],
                    "weights not sorted descending: {:?}",
                    packed.weights
                );
            }
            for k in 0..usize::from(active) {
                assert!(
                    packed.weights[k] > 0,
                    "active weight rounded to 0: {:?}",
                    packed.weights
                );
            }
            for k in usize::from(active)..4 {
                assert_eq!(packed.weights[k], 0);
                assert_eq!(packed.joints[k], packed.joints[0]);
            }
        }

        // Verify exact normalized values and mapped joint order on [0, 1, 3, 0].
        let (packed, active) = pack_skin_vertex(
            &v,
            &Influence {
                joints: [2, 0, 4, 1],
                weights: [0.0, 1.0, 3.0, 0.0],
            },
            &remap,
        );
        assert_eq!(active, 2);
        assert_eq!(packed.joints, [50, 10, 50, 50]);
        assert!((f32::from(packed.weights[0]) / 65_535.0 - 0.75).abs() < 2e-5);
        assert!((f32::from(packed.weights[1]) / 65_535.0 - 0.25).abs() < 2e-5);
    }

    fn two_skin_glb() -> Vec<u8> {
        let mut bin = Vec::new();
        for pos in [[0.0f32, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]] {
            for val in pos {
                bin.extend(val.to_le_bytes());
            }
        }
        for _ in 0..3 {
            for val in [0.0f32, 0.0, 1.0] {
                bin.extend(val.to_le_bytes());
            }
        }
        for _ in 0..3 {
            bin.extend([1u8, 0, 0, 0]);
        }
        for _ in 0..3 {
            bin.extend([0u8, 2, 1, 0]);
        }
        for _ in 0..3 {
            bin.extend([255u8, 0, 0, 0]);
        }
        for _ in 0..3 {
            bin.extend([128u8, 127, 0, 0]);
        }
        for _ in 0..3 {
            for val in Mat4::IDENTITY.to_cols_array() {
                bin.extend(val.to_le_bytes());
            }
        }

        let doc = json!({
            "asset": {"version": "2.0"},
            "bufferViews": [
                {"buffer": 0, "byteOffset": 0, "byteLength": 36},
                {"buffer": 0, "byteOffset": 36, "byteLength": 36},
                {"buffer": 0, "byteOffset": 72, "byteLength": 12},
                {"buffer": 0, "byteOffset": 84, "byteLength": 12},
                {"buffer": 0, "byteOffset": 96, "byteLength": 12},
                {"buffer": 0, "byteOffset": 108, "byteLength": 12},
                {"buffer": 0, "byteOffset": 120, "byteLength": 192}
            ],
            "accessors": [
                {"bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3"},
                {"bufferView": 1, "componentType": 5126, "count": 3, "type": "VEC3"},
                {"bufferView": 2, "componentType": 5121, "count": 3, "type": "VEC4"},
                {"bufferView": 3, "componentType": 5121, "count": 3, "type": "VEC4"},
                {"bufferView": 4, "componentType": 5121, "count": 3, "type": "VEC4", "normalized": true},
                {"bufferView": 5, "componentType": 5121, "count": 3, "type": "VEC4", "normalized": true},
                {"bufferView": 6, "componentType": 5126, "count": 3, "type": "MAT4"}
            ],
            "meshes": [
                {"primitives": [{"attributes": {"POSITION": 0, "NORMAL": 1, "JOINTS_0": 2, "WEIGHTS_0": 4}}]},
                {"primitives": [{"attributes": {"POSITION": 0, "NORMAL": 1, "JOINTS_0": 3, "WEIGHTS_0": 5}}]}
            ],
            "skins": [
                {"joints": [1, 2, 3], "inverseBindMatrices": 6},
                {"joints": [2, 3, 1], "inverseBindMatrices": 6}
            ],
            "nodes": [
                {"mesh": 0, "skin": 0},
                {"translation": [1, 0, 0]},
                {"translation": [0, 2, 0]},
                {"translation": [0, 0, 3]},
                {"mesh": 1, "skin": 1}
            ],
            "scenes": [{"nodes": [0, 1, 2, 3, 4]}]
        });
        pack_glb(doc, bin)
    }

    #[test]
    fn actor_joint_compaction_packs_multiple_skins_and_groups_by_node() {
        let (_, rig) = crate::rigged_glb(&two_skin_glb()).unwrap();
        let (s0_active, s0_remap) = compact_active_joints(&rig, 0);
        assert_eq!(s0_active, vec![1]);
        assert_eq!(s0_remap, vec![0, 0, 0]);

        let (s1_active, s1_remap) = compact_active_joints(&rig, 1);
        assert_eq!(s1_active, vec![0, 2]);
        assert_eq!(s1_remap, vec![0, 0, 1]);

        let actor_palette = compact_actor_joints(&rig).expect("fits in 256 joints");
        assert_eq!(actor_palette.entries.len(), 3);
        let nodes: Vec<usize> = actor_palette
            .entries
            .iter()
            .map(|&(skin, joint)| rig.joint_node(skin, joint))
            .collect();
        assert_eq!(nodes, vec![1, 2, 2]);
        assert_eq!(
            actor_palette.entries[usize::from(actor_palette.remap(0)[1])],
            (0, 1)
        );
        assert_eq!(
            actor_palette.entries[usize::from(actor_palette.remap(1)[0])],
            (1, 0)
        );
        assert_eq!(
            actor_palette.entries[usize::from(actor_palette.remap(1)[2])],
            (1, 2)
        );
    }
}
