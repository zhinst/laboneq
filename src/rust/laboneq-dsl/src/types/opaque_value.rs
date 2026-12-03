// Copyright 2026 Zurich Instruments AG
// SPDX-License-Identifier: Apache-2.0

use std::collections::HashMap;
use std::collections::hash_map::Entry;
use std::fmt;
use std::hash::{Hash, Hasher};
use std::sync::Arc;

use twox_hash::XxHash3_64;

/// A value the Compiler carries without interpreting it.
///
/// Clones share one allocation. The content hash is computed once, on construction, so hashing
/// and comparing clones costs no more than for a `u64`.
#[derive(Clone)]
pub struct OpaqueValue(Arc<HashedPayload>);

/// Serialized form of an [`OpaqueValue`].
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum OpaquePayload {
    Str(String),
    /// A Python value, encoded as JSON.
    PythonValue(Vec<u8>),
    /// Bytes supplied by the user.
    RawBytes(Vec<u8>),
}

/// Pool of [`OpaqueValue`]s that shares one allocation among equal payloads.
#[derive(Default)]
pub struct OpaqueValueInterner {
    values: HashMap<u64, OpaqueValue>,
}

struct HashedPayload {
    hash: u64,
    payload: OpaquePayload,
}

impl OpaqueValue {
    pub fn new(payload: OpaquePayload) -> Self {
        Self::with_hash(content_hash(&payload), payload)
    }

    pub fn payload(&self) -> &OpaquePayload {
        &self.0.payload
    }

    fn with_hash(hash: u64, payload: OpaquePayload) -> Self {
        Self(Arc::new(HashedPayload { hash, payload }))
    }
}

impl OpaqueValueInterner {
    /// Returns the value for `payload`. Equal payloads share one allocation, except for payloads
    /// whose content hashes collide.
    pub fn intern(&mut self, payload: OpaquePayload) -> OpaqueValue {
        let hash = content_hash(&payload);
        match self.values.entry(hash) {
            Entry::Occupied(entry) if *entry.get().payload() == payload => entry.get().clone(),
            Entry::Occupied(_) => OpaqueValue::with_hash(hash, payload),
            Entry::Vacant(entry) => entry.insert(OpaqueValue::with_hash(hash, payload)).clone(),
        }
    }
}

fn content_hash(payload: &OpaquePayload) -> u64 {
    let mut hasher = XxHash3_64::new();
    payload.hash(&mut hasher);
    hasher.finish()
}

impl Hash for OpaqueValue {
    fn hash<H: Hasher>(&self, state: &mut H) {
        state.write_u64(self.0.hash);
    }
}

impl PartialEq for OpaqueValue {
    fn eq(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.0, &other.0)
            || (self.0.hash == other.0.hash && self.payload() == other.payload())
    }
}

impl Eq for OpaqueValue {}

impl fmt::Debug for OpaqueValue {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_tuple("OpaqueValue").field(self.payload()).finish()
    }
}

#[cfg(test)]
mod tests {
    use std::hash::DefaultHasher;

    use super::*;

    const JSON: &[u8] = b"[1, 2]";

    #[test]
    fn equal_payloads_are_equal() {
        let first = OpaqueValue::new(OpaquePayload::PythonValue(JSON.to_vec()));
        let again = OpaqueValue::new(OpaquePayload::PythonValue(JSON.to_vec()));
        let other = OpaqueValue::new(OpaquePayload::PythonValue(b"[1, 3]".to_vec()));

        assert_eq!(first, again);
        assert_eq!(hash_of(&first), hash_of(&again));
        assert_ne!(first, other);
    }

    #[test]
    fn separates_payload_kinds_sharing_bytes() {
        // Reachable whenever a user's raw bytes happen to spell valid JSON.
        let json = OpaqueValue::new(OpaquePayload::PythonValue(JSON.to_vec()));
        let bytes = OpaqueValue::new(OpaquePayload::RawBytes(JSON.to_vec()));
        assert_ne!(json, bytes);
        assert_ne!(hash_of(&json), hash_of(&bytes));

        let str = OpaqueValue::new(OpaquePayload::Str("x".into()));
        let raw = OpaqueValue::new(OpaquePayload::RawBytes(b"x".to_vec()));
        assert_ne!(str, raw);
        assert_ne!(hash_of(&str), hash_of(&raw));
    }

    #[test]
    fn colliding_hashes_compare_payloads() {
        let colliding = |payload| OpaqueValue::with_hash(1, payload);
        let first = colliding(OpaquePayload::Str("a".into()));
        let second = colliding(OpaquePayload::Str("b".into()));

        assert_eq!(hash_of(&first), hash_of(&second));
        assert_ne!(first, second);
    }

    #[test]
    fn interner_shares_equal_payloads() {
        let mut interner = OpaqueValueInterner::default();
        let first = interner.intern(OpaquePayload::RawBytes(JSON.to_vec()));
        let again = interner.intern(OpaquePayload::RawBytes(JSON.to_vec()));
        let other = interner.intern(OpaquePayload::PythonValue(JSON.to_vec()));

        assert!(Arc::ptr_eq(&first.0, &again.0));
        assert_ne!(first, other);
        let built = OpaqueValue::new(OpaquePayload::RawBytes(JSON.to_vec()));
        assert_eq!(first, built);
        assert_eq!(hash_of(&first), hash_of(&built));
    }

    fn hash_of(value: &OpaqueValue) -> u64 {
        let mut hasher = DefaultHasher::new();
        value.hash(&mut hasher);
        hasher.finish()
    }
}
