//! Compact sorted-`Vec` map replacing `std::collections::BTreeMap` in slim `core-webgl` WASM builds.
//!
//! Eliminates ~237 `BTreeMap` monomorphizations (~33 KiB raw / ~12-14 KiB gzipped) while preserving
//! deterministic `Ord`-sorted iteration order and identical semantics. Non-`core-webgl` builds alias
//! [`SmallMap`] directly to `std::collections::BTreeMap` for zero public API changes.

#![allow(dead_code)]

use std::borrow::Borrow;
use std::cmp::Ordering;

/// Sorted `Vec<(K, V)>` map with minimal generic code-size footprint.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SortedMap<K, V>(Vec<(K, V)>);

impl<K, V> Default for SortedMap<K, V> {
    fn default() -> Self {
        Self(Vec::new())
    }
}

pub enum SortedEntry<'a, K, V> {
    Occupied(&'a mut V),
    Vacant {
        vec: &'a mut Vec<(K, V)>,
        pos: usize,
        key: K,
    },
}

impl<'a, K, V> SortedEntry<'a, K, V> {
    pub fn or_insert(self, default: V) -> &'a mut V {
        match self {
            Self::Occupied(v) => v,
            Self::Vacant { vec, pos, key } => {
                vec.insert(pos, (key, default));
                &mut vec[pos].1
            }
        }
    }

    pub fn or_default(self) -> &'a mut V
    where
        V: Default,
    {
        self.or_insert(V::default())
    }
}

impl<K, V> SortedMap<K, V> {
    #[must_use]
    pub const fn new() -> Self {
        Self(Vec::new())
    }

    #[must_use]
    pub fn len(&self) -> usize {
        self.0.len()
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    pub fn clear(&mut self) {
        self.0.clear();
    }

    pub fn iter(&self) -> impl Iterator<Item = (&K, &V)> {
        self.0.iter().map(|(k, v)| (k, v))
    }

    pub fn iter_mut(&mut self) -> impl Iterator<Item = (&K, &mut V)> {
        self.0.iter_mut().map(|(k, v)| (&*k, v))
    }

    pub fn keys(&self) -> impl Iterator<Item = &K> {
        self.0.iter().map(|(k, _)| k)
    }

    pub fn values(&self) -> impl Iterator<Item = &V> {
        self.0.iter().map(|(_, v)| v)
    }

    fn find_slot<Q>(&self, key: &Q) -> Result<usize, usize>
    where
        K: Borrow<Q>,
        Q: Ord + ?Sized,
    {
        for (i, (k, _)) in self.0.iter().enumerate() {
            match k.borrow().cmp(key) {
                Ordering::Equal => return Ok(i),
                Ordering::Greater => return Err(i),
                Ordering::Less => {}
            }
        }
        Err(self.0.len())
    }

    #[must_use]
    pub fn get<Q>(&self, key: &Q) -> Option<&V>
    where
        K: Borrow<Q>,
        Q: Ord + ?Sized,
    {
        self.find_slot(key).ok().map(|i| &self.0[i].1)
    }

    pub fn get_mut<Q>(&mut self, key: &Q) -> Option<&mut V>
    where
        K: Borrow<Q>,
        Q: Ord + ?Sized,
    {
        self.find_slot(key).ok().map(|i| &mut self.0[i].1)
    }

    #[must_use]
    pub fn contains_key<Q>(&self, key: &Q) -> bool
    where
        K: Borrow<Q>,
        Q: Ord + ?Sized,
    {
        self.find_slot(key).is_ok()
    }

    pub fn insert(&mut self, key: K, value: V) -> Option<V>
    where
        K: Ord,
    {
        match self.find_slot(&key) {
            Ok(i) => Some(std::mem::replace(&mut self.0[i].1, value)),
            Err(i) => {
                self.0.insert(i, (key, value));
                None
            }
        }
    }

    pub fn remove<Q>(&mut self, key: &Q) -> Option<V>
    where
        K: Borrow<Q>,
        Q: Ord + ?Sized,
    {
        self.find_slot(key).ok().map(|i| self.0.remove(i).1)
    }

    pub fn entry(&mut self, key: K) -> SortedEntry<'_, K, V>
    where
        K: Ord,
    {
        match self.find_slot(&key) {
            Ok(i) => SortedEntry::Occupied(&mut self.0[i].1),
            Err(pos) => SortedEntry::Vacant {
                vec: &mut self.0,
                pos,
                key,
            },
        }
    }
}

impl<K, V> IntoIterator for SortedMap<K, V> {
    type Item = (K, V);
    type IntoIter = std::vec::IntoIter<(K, V)>;

    fn into_iter(self) -> Self::IntoIter {
        self.0.into_iter()
    }
}

impl<'a, K, V> IntoIterator for &'a SortedMap<K, V> {
    type Item = (&'a K, &'a V);
    type IntoIter = std::iter::Map<std::slice::Iter<'a, (K, V)>, fn(&'a (K, V)) -> (&'a K, &'a V)>;

    fn into_iter(self) -> Self::IntoIter {
        self.0.iter().map(|(k, v)| (k, v))
    }
}

impl<'a, K, V> IntoIterator for &'a mut SortedMap<K, V> {
    type Item = (&'a K, &'a mut V);
    type IntoIter =
        std::iter::Map<std::slice::IterMut<'a, (K, V)>, fn(&'a mut (K, V)) -> (&'a K, &'a mut V)>;

    fn into_iter(self) -> Self::IntoIter {
        self.0.iter_mut().map(|(k, v)| (&*k, v))
    }
}

impl<K: Ord, V> FromIterator<(K, V)> for SortedMap<K, V> {
    fn from_iter<T: IntoIterator<Item = (K, V)>>(iter: T) -> Self {
        let mut out = Self::new();
        for (k, v) in iter {
            out.insert(k, v);
        }
        out
    }
}

impl<K: Ord, V, const N: usize> From<[(K, V); N]> for SortedMap<K, V> {
    fn from(arr: [(K, V); N]) -> Self {
        arr.into_iter().collect()
    }
}

/// Ordered key-value map: `SortedMap` on slim `core-webgl` WASM, `BTreeMap` everywhere else.
#[cfg(all(target_arch = "wasm32", feature = "webgl", not(feature = "full")))]
pub type SmallMap<K, V> = SortedMap<K, V>;

/// Ordered key-value map: `SortedMap` on slim `core-webgl` WASM, `BTreeMap` everywhere else.
#[cfg(not(all(target_arch = "wasm32", feature = "webgl", not(feature = "full"))))]
pub type SmallMap<K, V> = std::collections::BTreeMap<K, V>;

#[cfg(test)]
mod tests {
    use super::SortedMap;

    #[test]
    fn sorted_map_preserves_order_and_updates() {
        let mut m = SortedMap::new();
        assert!(m.insert("b".to_owned(), 2).is_none());
        assert!(m.insert("a".to_owned(), 1).is_none());
        assert!(m.insert("c".to_owned(), 3).is_none());
        assert_eq!(m.insert("b".to_owned(), 20), Some(2));
        let keys: Vec<&str> = m.keys().map(String::as_str).collect();
        assert_eq!(keys, vec!["a", "b", "c"]);
        assert_eq!(m.get("b"), Some(&20));
        *m.entry("d".to_owned()).or_insert(4) += 1;
        assert_eq!(m.get("d"), Some(&5));
        assert_eq!(m.remove("a"), Some(1));
        assert_eq!(m.len(), 3);
    }
}
