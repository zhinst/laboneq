// Copyright 2026 Zurich Instruments AG
// SPDX-License-Identifier: Apache-2.0

use std::collections::HashMap;

use laboneq_dsl::types::{OpaquePayload, OpaqueValue};
use pyo3::IntoPyObjectExt;
use pyo3::prelude::*;
use pyo3::types::PyBytes;

use crate::constant_serializer::deserialize_json;

/// Converts [`OpaqueValue`]s to Python objects, once per distinct value.
///
/// Equal values convert to one shared Python object.
#[derive(Default)]
pub struct OpaqueValueCache {
    objects: HashMap<OpaqueValue, Py<PyAny>>,
}

impl OpaqueValueCache {
    /// Returns the Python object for `value`, converting it on first use.
    ///
    /// `Str` becomes a `str`, `PythonValue` the value [`deserialize_json`] restores, and
    /// `RawBytes` a `bytes`.
    pub fn to_py<'py>(
        &mut self,
        py: Python<'py>,
        value: &OpaqueValue,
    ) -> PyResult<Bound<'py, PyAny>> {
        if let Some(object) = self.objects.get(value) {
            return Ok(object.bind(py).clone());
        }
        let object = payload_to_py(py, value.payload())?;
        self.objects.insert(value.clone(), object.clone().unbind());
        Ok(object)
    }
}

fn payload_to_py<'py>(py: Python<'py>, payload: &OpaquePayload) -> PyResult<Bound<'py, PyAny>> {
    match payload {
        OpaquePayload::Str(value) => value.into_bound_py_any(py),
        OpaquePayload::PythonValue(json) => deserialize_json(py, json),
        OpaquePayload::RawBytes(bytes) => Ok(PyBytes::new(py, bytes).into_any()),
    }
}

#[cfg(test)]
mod tests {
    use laboneq_dsl::types::{OpaquePayload, OpaqueValue};
    use pyo3::prelude::*;

    use super::OpaqueValueCache;

    const JSON: &[u8] = b"[1, 2]";

    #[test]
    fn converts_each_payload_kind() {
        Python::attach(|py| {
            let mut cache = OpaqueValueCache::default();

            let str = cache.to_py(py, &str_value("x")).unwrap();
            assert!(str.eq("x").unwrap());
            let json = cache.to_py(py, &json_value(JSON)).unwrap();
            assert!(json.eq(vec![1, 2]).unwrap());
            let bytes = cache.to_py(py, &bytes_value(b"x")).unwrap();
            assert!(bytes.eq(b"x".as_slice()).unwrap());
        });
    }

    #[test]
    fn equal_values_convert_to_one_object() {
        Python::attach(|py| {
            let mut cache = OpaqueValueCache::default();

            let first = cache.to_py(py, &json_value(JSON)).unwrap();
            let again = cache.to_py(py, &json_value(JSON)).unwrap();
            let other = cache.to_py(py, &json_value(b"[1, 3]")).unwrap();

            assert!(first.is(&again));
            assert!(!first.is(&other));
        });
    }

    fn str_value(value: &str) -> OpaqueValue {
        OpaqueValue::new(OpaquePayload::Str(value.to_owned()))
    }

    fn json_value(json: &[u8]) -> OpaqueValue {
        OpaqueValue::new(OpaquePayload::PythonValue(json.to_vec()))
    }

    fn bytes_value(bytes: &[u8]) -> OpaqueValue {
        OpaqueValue::new(OpaquePayload::RawBytes(bytes.to_vec()))
    }
}
