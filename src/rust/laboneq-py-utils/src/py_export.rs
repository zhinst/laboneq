// Copyright 2025 Zurich Instruments AG
// SPDX-License-Identifier: Apache-2.0

//! This crate provides common utilities for exporting LabOne Q data structures to Python.

use std::collections::HashMap;

use pyo3::{IntoPyObjectExt, prelude::*, types::PyDict};

use laboneq_common::named_id::NamedIdStore;
use laboneq_common::types::Literal;
use laboneq_dsl::operation::OpaqueOrValue;
use laboneq_dsl::types::{
    AcquisitionType, AveragingMode, ComplexOrFloat, NumericLiteral, PulseDef, PulseKind,
    PulseParameterUid, ValueOrParameter,
};

use crate::opaque_value_cache::OpaqueValueCache;

/// Convert a [`NumericLiteral`] to a Python object.
pub fn numeric_literal_to_py<'py>(
    py: Python<'py>,
    value: &NumericLiteral,
) -> PyResult<Bound<'py, PyAny>> {
    match value {
        NumericLiteral::Int(v) => v.into_bound_py_any(py),
        NumericLiteral::Float(v) => v.into_bound_py_any(py),
        NumericLiteral::Complex(v) => v.into_bound_py_any(py),
    }
}

/// Convert a [`ComplexOrFloat`] to a Python object.
pub fn complex_or_float_to_py<'py>(
    py: Python<'py>,
    value: &ComplexOrFloat,
) -> PyResult<Bound<'py, PyAny>> {
    match value {
        ComplexOrFloat::Float(v) => v.into_bound_py_any(py),
        ComplexOrFloat::Complex(v) => v.into_bound_py_any(py),
    }
}

/// Convert a [`PulseDef`] to a Python object.
pub fn pulse_def_to_py<'py>(
    py: Python<'py>,
    id_store: &NamedIdStore,
    pulse_def: &PulseDef,
) -> PyResult<Bound<'py, PyAny>> {
    let pulse_def_py_cls = py
        .import("laboneq.core.utilities.pulse_sampler")?
        .getattr("PulseDef")?;

    let kwargs = PyDict::new(py);
    kwargs.set_item("uid", id_store.resolve(pulse_def.uid).unwrap())?;
    kwargs.set_item(
        "amplitude",
        numeric_literal_to_py(py, &pulse_def.amplitude)?,
    )?;
    kwargs.set_item("can_compress", pulse_def.can_compress)?;

    match &pulse_def.kind {
        PulseKind::Functional(func) => {
            kwargs.set_item("function", func.function.name())?;
            kwargs.set_item("length", func.length.value())?;
            kwargs.set_item("samples", py.None())?;
        }
        PulseKind::Sampled(sampled) => {
            kwargs.set_item("samples", sampled.samples.to_py(py)?)?;
            kwargs.set_item("function", py.None())?;
            kwargs.set_item("length", py.None())?;
        }
        PulseKind::LengthOnly { length } => {
            kwargs.set_item("samples", py.None())?;
            kwargs.set_item("function", py.None())?;
            kwargs.set_item("length", length.value())?;
        }
        PulseKind::MarkerPulse { length } => {
            kwargs.set_item("samples", py.None())?;
            kwargs.set_item("function", "const")?;
            kwargs.set_item("length", length.value())?;
        }
    }
    pulse_def_py_cls.call((), Some(&kwargs))
}

pub fn pulse_parameters_to_py_dict(
    py: Python,
    parameters: &HashMap<PulseParameterUid, OpaqueOrValue>,
    id_store: &NamedIdStore,
    opaque_values: &mut OpaqueValueCache,
) -> PyResult<Py<PyDict>> {
    let dict = PyDict::new(py);
    for (key, value) in parameters.iter() {
        let key_str = id_store.resolve(*key).unwrap();
        let value = opaque_or_value_to_py(py, value, id_store, opaque_values)?;
        dict.set_item(key_str, value)?;
    }
    Ok(dict.into())
}

/// Converts an [`OpaqueOrValue`] to a Python object.
fn opaque_or_value_to_py<'py>(
    py: Python<'py>,
    value: &OpaqueOrValue,
    id_store: &NamedIdStore,
    opaque_values: &mut OpaqueValueCache,
) -> PyResult<Bound<'py, PyAny>> {
    match value {
        OpaqueOrValue::Opaque(value) => opaque_values.to_py(py, value),
        OpaqueOrValue::ValueOrParameter(value_or_param) => {
            value_or_parameter_to_py(py, value_or_param, id_store)
        }
        OpaqueOrValue::Bool(value) => value.into_bound_py_any(py),
        OpaqueOrValue::None => Ok(py.None().into_bound(py)),
    }
}

/// Convert a [`ValueOrParameter`] to a Python object.
fn value_or_parameter_to_py<'py>(
    py: Python<'py>,
    value: &ValueOrParameter<NumericLiteral>,
    id_store: &NamedIdStore,
) -> PyResult<Bound<'py, PyAny>> {
    match value {
        ValueOrParameter::Value(value) => numeric_literal_to_py(py, value),
        ValueOrParameter::Parameter(value) => {
            let id = id_store.resolve(*value).unwrap();
            Ok(id.into_bound_py_any(py)?)
        }
        ValueOrParameter::ResolvedParameter { value, .. } => numeric_literal_to_py(py, value),
    }
}

pub fn value_to_py<'py>(py: Python<'py>, value: &Literal) -> PyResult<Bound<'py, PyAny>> {
    match value {
        Literal::Integer(v) => Ok(v.into_bound_py_any(py)?),
        Literal::Real(v) => Ok(v.into_bound_py_any(py)?),
        Literal::Complex(v) => Ok(v.into_bound_py_any(py)?),
        Literal::Text(v) => Ok(v.into_bound_py_any(py)?),
    }
}

pub fn averaging_mode_to_py(value: &AveragingMode) -> &'static str {
    match value {
        AveragingMode::Cyclic => "CYCLIC",
        AveragingMode::Sequential => "SEQUENTIAL",
        AveragingMode::SingleShot => "SINGLE_SHOT",
    }
}

pub fn acquisition_type_to_py(value: &AcquisitionType) -> &'static str {
    match value {
        AcquisitionType::Raw => "RAW",
        AcquisitionType::Integration => "INTEGRATION",
        AcquisitionType::Discrimination => "DISCRIMINATION",
        AcquisitionType::Spectroscopy => "SPECTROSCOPY",
        AcquisitionType::SpectroscopyIq => "SPECTROSCOPY_IQ",
        AcquisitionType::SpectroscopyPsd => "SPECTROSCOPY_PSD",
    }
}
