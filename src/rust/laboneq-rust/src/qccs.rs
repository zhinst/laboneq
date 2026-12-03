// Copyright 2026 Zurich Instruments AG
// SPDX-License-Identifier: Apache-2.0

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use laboneq_qccs_backend::PrngError;
use laboneq_qccs_backend::PrngGeneratorQccs;

pub(crate) fn create_py_module<'a>(py: Python<'a>, name: &str) -> PyResult<Bound<'a, PyModule>> {
    let m = PyModule::new(py, name)?;
    m.add_class::<Prng>()?;
    Ok(m)
}

/// Software model of the PRNG on HDAWG and SHFSG.
#[pyclass(name = "Prng")]
struct Prng(PrngGeneratorQccs);

#[pymethods]
impl Prng {
    #[new]
    #[pyo3(signature = (seed = 0xACE1, lower = 0, upper = 0xFFFE))]
    fn new(seed: i64, lower: i64, upper: i64) -> PyResult<Self> {
        PrngGeneratorQccs::new(seed, lower, upper)
            .map(Self)
            .map_err(to_py_err)
    }

    fn set_seed(&mut self, seed: i64) -> PyResult<()> {
        self.0.set_seed(seed).map_err(to_py_err)
    }

    #[pyo3(signature = (lower = None, upper = None))]
    fn set_range(&mut self, lower: Option<i64>, upper: Option<i64>) -> PyResult<()> {
        let lower = lower.unwrap_or(self.0.lower().into());
        let upper = upper.unwrap_or(self.0.upper().into());
        self.0.set_range(lower, upper).map_err(to_py_err)
    }

    fn __iter__(slf: PyRef<'_, Self>) -> PyRef<'_, Self> {
        slf
    }

    fn __next__(&mut self) -> u32 {
        self.0.generate()
    }
}

fn to_py_err(err: PrngError) -> PyErr {
    PyValueError::new_err(err.to_string())
}
