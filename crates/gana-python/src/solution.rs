//! Validate direct solver values before publishing any solution history.

use pyo3::buffer::PyBuffer;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyFloat, PyInt, PyList};

fn numerical(value: &Bound<'_, PyAny>) -> bool {
    value.is_exact_instance_of::<PyFloat>() || value.is_exact_instance_of::<PyInt>()
}

/// Match the scalar adapter's exact numeric types and preserve Python integers.
/// HiGHS supplies signed, native-endian, contiguous 32-bit decision IDs.
#[pyfunction]
pub fn scatter_solution<'py>(
    prefixes: &[u8],
    columns: PyBuffer<i32>,
    values: &Bound<'py, PyList>,
) -> PyResult<Bound<'py, PyList>> {
    let py = values.py();
    let ids = columns
        .as_slice(py)
        .filter(|_| columns.dimensions() == 1)
        .ok_or_else(|| PyValueError::new_err("Expected a contiguous vector of column IDs"))?;
    let expected = prefixes.iter().filter(|&&label| label != 0).count();
    if ids.len() != values.len() || ids.len() != expected {
        return Err(PyValueError::new_err(
            "Solution length does not match exported columns",
        ));
    }
    if ids.len() == prefixes.len() && ids.iter().enumerate().all(|(i, id)| id.get() as usize == i) {
        for (i, value) in values.iter().enumerate() {
            if !numerical(&value) {
                return Err(invalid(i));
            }
        }
        return Ok(values.get_slice(0, ids.len()));
    }
    reorder(prefixes, ids.iter().map(|id| id.get()), values)
}

fn invalid(column: impl std::fmt::Display) -> PyErr {
    PyValueError::new_err(format!("Invalid solution entry for column {column}"))
}

/// Only the reordered path needs a scatter buffer. Length plus uniqueness
/// ensures every referenced column is present, including zero-valued ones.
fn reorder<'py>(
    prefixes: &[u8],
    ids: impl Iterator<Item = i32>,
    values: &Bound<'py, PyList>,
) -> PyResult<Bound<'py, PyList>> {
    let mut ordered = vec![None; prefixes.len()];
    for (id, value) in ids.zip(values.iter()) {
        let n = id as usize;
        if n >= prefixes.len() || prefixes[n] == 0 || ordered[n].is_some() || !numerical(&value) {
            return Err(invalid(id));
        }
        ordered[n] = Some(value);
    }
    PyList::new(values.py(), ordered)
}
