// Copyright 2026 Zurich Instruments AG
// SPDX-License-Identifier: Apache-2.0

//! Entry points the backend binding crates wrap as `#[pyfunction]`s.
//!
//! These shims own the Python-side concerns — propagating the caller's OpenTelemetry
//! context and extracting Python arguments — and delegate the work to the pipeline.

use pyo3::prelude::*;
use pyo3::types::PyDict;

use laboneq_compiler::CompilationError;
use laboneq_compiler::compiler_backend::CompilerBackend;
use laboneq_opentelemetry_python::attach_otel_context;
use laboneq_tracing::{tracing_is_enabled, with_tracing};

use crate::py_helpers;

/// Compile an experiment from Cap'n Proto bytes plus device/signal configuration.
///
/// `packed` describes `capnp_data` only; the returned `CompiledExperiment` bytes are
/// always unpacked.
pub fn compile_experiment<B: CompilerBackend>(
    py: Python<'_>,
    capnp_data: &[u8],
    packed: bool,
    compiler_settings: Option<Bound<'_, PyDict>>,
    backend: B,
) -> PyResult<Vec<u8>> {
    let _context_guard = tracing_is_enabled()
        .then(|| attach_otel_context(py))
        .transpose()?;

    let compiler_settings =
        py_helpers::compiler_settings_from_py_dict(backend.settings(), compiler_settings.as_ref())?;

    with_tracing(|| {
        laboneq_compiler::compile_experiment(capnp_data, packed, compiler_settings, backend)
    })
    .map_err(compilation_error_to_py)
}

fn compilation_error_to_py(error: CompilationError) -> PyErr {
    let (error, resolve_ids) = error.into_error();
    error.to_pyerr(resolve_ids)
}
