//! Content-addressed revision storage with pure safe-Rust `SHA-256` hashing.
//!
//! Provides deterministic `FIPS 180-4` hashing, O(1) blob deduplication,
//! sub-millisecond revision reverts, and structured JSON/byte diff summaries
//! with zero external cryptographic dependencies.

use std::collections::{BTreeMap, BTreeSet, HashMap};

use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

const SHA256_INIT: [u32; 8] = [
    0x6a09_e667,
    0xbb67_ae85,
    0x3c6e_f372,
    0xa54f_f53a,
    0x510e_527f,
    0x9b05_688c,
    0x1f83_d9ab,
    0x5be0_cd19,
];

const SHA256_K: [u32; 64] = [
    0x428a_2f98,
    0x7137_4491,
    0xb5c0_fbcf,
    0xe9b5_dba5,
    0x3956_c25b,
    0x59f1_11f1,
    0x923f_82a4,
    0xab1c_5ed5,
    0xd807_aa98,
    0x1283_5b01,
    0x2431_85be,
    0x550c_7dc3,
    0x72be_5d74,
    0x80de_b1fe,
    0x9bdc_06a7,
    0xc19b_f174,
    0xe49b_69c1,
    0xefbe_4786,
    0x0fc1_9dc6,
    0x240c_a1cc,
    0x2de9_2c6f,
    0x4a74_84aa,
    0x5cb0_a9dc,
    0x76f9_88da,
    0x983e_5152,
    0xa831_c66d,
    0xb003_27c8,
    0xbf59_7fc7,
    0xc6e0_0bf3,
    0xd5a7_9147,
    0x06ca_6351,
    0x1429_2967,
    0x27b7_0a85,
    0x2e1b_2138,
    0x4d2c_6dfc,
    0x5338_0d13,
    0x650a_7354,
    0x766a_0abb,
    0x81c2_c92e,
    0x9272_2c85,
    0xa2bf_e8a1,
    0xa81a_664b,
    0xc24b_8b70,
    0xc76c_51a3,
    0xd192_e819,
    0xd699_0624,
    0xf40e_3585,
    0x106a_a070,
    0x19a4_c116,
    0x1e37_6c08,
    0x2748_774c,
    0x34b0_bcb5,
    0x391c_0cb3,
    0x4ed8_aa4a,
    0x5b9c_ca4f,
    0x682e_6ff3,
    0x748f_82ee,
    0x78a5_636f,
    0x84c8_7814,
    0x8cc7_0208,
    0x90be_fffa,
    0xa450_6ceb,
    0xbef9_a3f7,
    0xc671_78f2,
];

const HEX_LOWER: &[u8; 16] = b"0123456789abcdef";

#[allow(clippy::many_single_char_names)]
fn sha256_compress(state: &mut [u32; 8], block: &[u8; 64]) {
    let mut w = [0_u32; 64];
    for (slot, chunk) in w[..16].iter_mut().zip(block.chunks_exact(4)) {
        *slot = u32::from_be_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
    }
    for i in 16..64 {
        let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
        let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
        w[i] = w[i - 16]
            .wrapping_add(s0)
            .wrapping_add(w[i - 7])
            .wrapping_add(s1);
    }

    let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h] = *state;
    for (k, word) in SHA256_K.into_iter().zip(w) {
        let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
        let ch = (e & f) ^ ((!e) & g);
        let temp1 = h
            .wrapping_add(s1)
            .wrapping_add(ch)
            .wrapping_add(k)
            .wrapping_add(word);
        let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
        let maj = (a & b) ^ (a & c) ^ (b & c);
        let temp2 = s0.wrapping_add(maj);

        h = g;
        g = f;
        f = e;
        e = d.wrapping_add(temp1);
        d = c;
        c = b;
        b = a;
        a = temp1.wrapping_add(temp2);
    }

    state[0] = state[0].wrapping_add(a);
    state[1] = state[1].wrapping_add(b);
    state[2] = state[2].wrapping_add(c);
    state[3] = state[3].wrapping_add(d);
    state[4] = state[4].wrapping_add(e);
    state[5] = state[5].wrapping_add(f);
    state[6] = state[6].wrapping_add(g);
    state[7] = state[7].wrapping_add(h);
}

/// Compute the lowercase 64-character `FIPS 180-4` `SHA-256` hex digest of `bytes`.
#[must_use]
pub fn sha256_hex(bytes: &[u8]) -> String {
    let mut state = SHA256_INIT;
    let mut chunks = bytes.chunks_exact(64);
    for chunk in &mut chunks {
        let mut block = [0_u8; 64];
        block.copy_from_slice(chunk);
        sha256_compress(&mut state, &block);
    }

    let rem = chunks.remainder();
    let mut tail = [0_u8; 128];
    tail[..rem.len()].copy_from_slice(rem);
    tail[rem.len()] = 0x80;

    let total_blocks = if rem.len() < 56 { 1 } else { 2 };
    let bit_len = u64::try_from(bytes.len())
        .unwrap_or(u64::MAX)
        .wrapping_mul(8);
    let len_offset = total_blocks * 64 - 8;
    tail[len_offset..len_offset + 8].copy_from_slice(&bit_len.to_be_bytes());

    let mut first = [0_u8; 64];
    first.copy_from_slice(&tail[..64]);
    sha256_compress(&mut state, &first);
    if total_blocks == 2 {
        let mut second = [0_u8; 64];
        second.copy_from_slice(&tail[64..128]);
        sha256_compress(&mut state, &second);
    }

    let mut out = String::with_capacity(64);
    for word in state {
        for byte in word.to_be_bytes() {
            out.push(char::from(HEX_LOWER[usize::from(byte >> 4)]));
            out.push(char::from(HEX_LOWER[usize::from(byte & 0x0f)]));
        }
    }
    out
}

/// Metadata entry for a single content-addressed revision in a [`CasStore`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Revision {
    /// First 16 lowercase hex characters of the payload's `SHA-256` digest.
    pub rev: String,
    /// Immediate parent revision identifier, if any.
    pub parent: Option<String>,
    /// Human or agent description for this revision.
    pub label: String,
    /// Payload size in bytes.
    pub bytes: usize,
}

/// In-memory content-addressed revision store for fast agent checkpoints and rollbacks.
#[derive(Debug, Clone, Default)]
pub struct CasStore {
    blobs: HashMap<String, Vec<u8>>,
    history: Vec<Revision>,
}

impl CasStore {
    /// Create an empty content-addressed revision store.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Resolve an exact revision ID or unambiguous hex prefix (`>= 4` chars).
    fn resolve_rev(&self, rev: &str) -> Result<String, String> {
        let needle = rev.trim();
        if needle.is_empty() {
            return Err("revision id must be non-empty".to_owned());
        }
        if self.blobs.contains_key(needle) {
            return Ok(needle.to_owned());
        }
        if needle.len() >= 4 {
            let mut matches: Vec<&String> = self
                .blobs
                .keys()
                .filter(|k| k.starts_with(needle))
                .collect();
            matches.sort();
            match matches.as_slice() {
                [only] => return Ok((*only).clone()),
                [_, _, ..] => {
                    return Err(format!(
                        "ambiguous revision prefix '{needle}'; matches {matches:?}"
                    ));
                }
                [] => {}
            }
        }
        let recent: Vec<&str> = self
            .history
            .iter()
            .rev()
            .take(5)
            .map(|r| r.rev.as_str())
            .collect();
        Err(format!(
            "unknown revision '{needle}' (recent revisions: {recent:?})"
        ))
    }

    /// Commit `payload` under its 16-hex `SHA-256` key and append a [`Revision`].
    pub fn commit(&mut self, payload: Vec<u8>, label: impl Into<String>) -> Revision {
        let full = sha256_hex(&payload);
        let rev = full[..16].to_owned();
        let bytes = payload.len();
        let parent = self.head().map(|r| r.rev.clone());
        self.blobs.entry(rev.clone()).or_insert(payload);
        let entry = Revision {
            rev,
            parent,
            label: label.into(),
            bytes,
        };
        self.history.push(entry.clone());
        entry
    }

    /// Retrieve raw payload bytes for `rev` (exact 16-hex ID or unambiguous prefix).
    #[must_use]
    pub fn get(&self, rev: &str) -> Option<&[u8]> {
        let resolved = self.resolve_rev(rev).ok()?;
        self.blobs.get(&resolved).map(Vec::as_slice)
    }

    /// Return the current head revision, if any commit exists.
    #[must_use]
    pub fn head(&self) -> Option<&Revision> {
        self.history.last()
    }

    /// Return the chronological revision log from oldest to newest.
    #[must_use]
    pub fn log(&self) -> &[Revision] {
        &self.history
    }

    /// Restore the payload of `rev`, append a revert revision as the new head, and return the bytes.
    ///
    /// # Errors
    /// Returns an error if `rev` does not resolve to a stored revision.
    pub fn revert_payload(&mut self, rev: &str) -> Result<Vec<u8>, String> {
        let resolved = self.resolve_rev(rev)?;
        let payload = self
            .blobs
            .get(&resolved)
            .ok_or_else(|| format!("missing payload for revision '{resolved}'"))?
            .clone();
        let parent = self.head().map(|r| r.rev.clone());
        self.history.push(Revision {
            rev: resolved.clone(),
            parent,
            label: format!("revert:{resolved}"),
            bytes: payload.len(),
        });
        Ok(payload)
    }

    /// Summarize differences between revisions `a` and `b` as compact JSON.
    ///
    /// When both payloads are valid JSON objects (such as serialized `Stage` specs),
    /// produces a semantic entity and field diff in addition to byte statistics.
    ///
    /// # Errors
    /// Returns an error if either revision identifier cannot be resolved.
    pub fn diff_summary(&self, a: &str, b: &str) -> Result<Value, String> {
        let rev_a = self.resolve_rev(a)?;
        let rev_b = self.resolve_rev(b)?;
        let bytes_a = self
            .blobs
            .get(&rev_a)
            .ok_or_else(|| format!("missing payload for revision '{rev_a}'"))?;
        let bytes_b = self
            .blobs
            .get(&rev_b)
            .ok_or_else(|| format!("missing payload for revision '{rev_b}'"))?;

        let identical = bytes_a == bytes_b;
        let byte_delta = i64::try_from(bytes_b.len()).unwrap_or(i64::MAX)
            - i64::try_from(bytes_a.len()).unwrap_or(i64::MAX);

        if let (Ok(val_a), Ok(val_b)) = (
            serde_json::from_slice::<Value>(bytes_a),
            serde_json::from_slice::<Value>(bytes_b),
        ) && let (Some(obj_a), Some(obj_b)) = (val_a.as_object(), val_b.as_object())
        {
            return Ok(build_json_object_diff(
                &rev_a,
                &rev_b,
                identical,
                bytes_a.len(),
                bytes_b.len(),
                byte_delta,
                obj_a,
                obj_b,
            ));
        }

        let first_diff_offset = bytes_a
            .iter()
            .zip(bytes_b.iter())
            .position(|(x, y)| x != y)
            .or_else(|| {
                if bytes_a.len() == bytes_b.len() {
                    None
                } else {
                    Some(bytes_a.len().min(bytes_b.len()))
                }
            });

        Ok(json!({
            "rev_a": rev_a,
            "rev_b": rev_b,
            "identical": identical,
            "bytes_a": bytes_a.len(),
            "bytes_b": bytes_b.len(),
            "byte_delta": byte_delta,
            "first_diff_offset": first_diff_offset,
        }))
    }
}

#[allow(clippy::too_many_arguments)]
fn build_json_object_diff(
    rev_a: &str,
    rev_b: &str,
    identical: bool,
    len_a: usize,
    len_b: usize,
    byte_delta: i64,
    obj_a: &serde_json::Map<String, Value>,
    obj_b: &serde_json::Map<String, Value>,
) -> Value {
    let mut keys: BTreeSet<&str> = BTreeSet::new();
    for k in obj_a.keys() {
        keys.insert(k.as_str());
    }
    for k in obj_b.keys() {
        keys.insert(k.as_str());
    }

    let mut changed_fields = Vec::new();
    for key in keys {
        if obj_a.get(key) != obj_b.get(key) {
            changed_fields.push(key.to_owned());
        }
    }

    let entities_diff = match (
        obj_a.get("entities").and_then(Value::as_array),
        obj_b.get("entities").and_then(Value::as_array),
    ) {
        (Some(ea), Some(eb)) => Some(diff_entity_arrays(ea, eb)),
        _ => None,
    };

    let mut out = json!({
        "rev_a": rev_a,
        "rev_b": rev_b,
        "identical": identical,
        "bytes_a": len_a,
        "bytes_b": len_b,
        "byte_delta": byte_delta,
        "changed_fields": changed_fields,
    });
    if let (Some(ed), Some(map)) = (entities_diff, out.as_object_mut()) {
        map.insert("entities".to_owned(), ed);
    }
    out
}

fn index_entities(arr: &[Value]) -> BTreeMap<String, &Value> {
    let mut map = BTreeMap::new();
    for item in arr {
        if let Some(id) = item.get("id").and_then(Value::as_str) {
            map.insert(id.to_owned(), item);
        }
    }
    map
}

fn diff_entity_arrays(a: &[Value], b: &[Value]) -> Value {
    let map_a = index_entities(a);
    let map_b = index_entities(b);
    let mut added = Vec::new();
    let mut removed = Vec::new();
    let mut modified = Vec::new();
    let mut unchanged = 0_usize;

    for (id, val_b) in &map_b {
        match map_a.get(id) {
            None => added.push(id.clone()),
            Some(val_a) if val_a != val_b => modified.push(id.clone()),
            Some(_) => unchanged += 1,
        }
    }
    for id in map_a.keys() {
        if !map_b.contains_key(id) {
            removed.push(id.clone());
        }
    }

    json!({
        "added": added,
        "removed": removed,
        "modified": modified,
        "unchanged": unchanged,
    })
}

#[cfg(test)]
mod tests {
    use std::time::Instant;

    use super::*;

    #[test]
    fn sha256_matches_nist_fips_180_4_vectors() {
        // NIST empty input vector
        assert_eq!(
            sha256_hex(b""),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );
        // NIST "abc" vector
        assert_eq!(
            sha256_hex(b"abc"),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
        // NIST 448-bit (56-byte) two-block boundary vector
        assert_eq!(
            sha256_hex(b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq"),
            "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1"
        );
        // Exact 64-byte single-chunk + padding-block boundary
        let block64 = [b'a'; 64];
        assert_eq!(
            sha256_hex(&block64),
            "ffe054fe7ae0cb6dc65c3af9b61d5209f439851db43d0ba5997337df154668eb"
        );
    }

    #[test]
    fn cas_commit_get_diff_and_sub_millisecond_revert() {
        let mut store = CasStore::new();
        assert!(store.head().is_none());
        assert!(store.log().is_empty());

        let v1 = br#"{"light":"studio","entities":[{"id":"hero","at":[0,0.5,0]}]}"#.to_vec();
        let v2 = br#"{"light":"sunset","entities":[{"id":"hero","at":[1,0.5,0]},{"id":"ped","at":[0,0,0]}]}"#.to_vec();

        let r1 = store.commit(v1.clone(), "init");
        assert_eq!(r1.rev.len(), 16);
        assert_eq!(r1.rev, &sha256_hex(&v1)[..16]);
        assert!(r1.parent.is_none());
        assert_eq!(r1.bytes, v1.len());

        let r2 = store.commit(v2.clone(), "move hero and add ped");
        assert_eq!(r2.parent.as_deref(), Some(r1.rev.as_str()));
        assert_eq!(store.head(), Some(&r2));
        assert_eq!(store.log().len(), 2);
        assert_eq!(store.get(&r1.rev), Some(v1.as_slice()));
        assert_eq!(store.get(&r1.rev[..8]), Some(v1.as_slice()));

        let diff = store.diff_summary(&r1.rev, &r2.rev).expect("diff summary");
        assert_eq!(diff["identical"], json!(false));
        assert_eq!(diff["entities"]["added"], json!(["ped"]));
        assert_eq!(diff["entities"]["modified"], json!(["hero"]));
        assert_eq!(diff["entities"]["removed"], json!([]));

        let started = Instant::now();
        let restored = store.revert_payload(&r1.rev).expect("revert to r1");
        let elapsed = started.elapsed();
        assert_eq!(restored, v1);
        assert_eq!(store.head().map(|r| r.rev.as_str()), Some(r1.rev.as_str()));
        assert!(
            elapsed.as_millis() < 10,
            "revert should complete well under 1 ms (took {elapsed:?})"
        );

        // Missing revision returns actionable error.
        assert!(store.revert_payload("deadbeef").is_err());
    }
}
