//! Coordinate tuples retain Python key equality. Rust owns the edit order.

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;

/// Intern whole keys once across both declarations. No model state is modified.
fn tokens(keys: &Bound<'_, PyAny>, table: &Bound<'_, PyDict>) -> PyResult<Vec<usize>> {
    let mut result = Vec::new();
    for key in keys.try_iter()? {
        let key = key?;
        let token = match table.get_item(&key)? {
            Some(value) => value.extract()?,
            None => {
                let next = table.len();
                table.set_item(key, next)?;
                next
            }
        };
        result.push(token);
    }
    Ok(result)
}

/// Return a stable row permutation and the number of overlapping keys.
#[pyfunction]
pub fn merge_rows(
    current: &Bound<'_, PyAny>,
    incoming: &Bound<'_, PyAny>,
) -> PyResult<(Vec<usize>, usize)> {
    let table = PyDict::new(current.py());
    let old = tokens(current, &table)?;
    let new = tokens(incoming, &table)?;
    let plan = gana_core::merge_rows(&old, &new).map_err(PyValueError::new_err)?;
    Ok((plan.positions, plan.replaced))
}

/// Resolve the batch before Python commits a variable or its named rows.
#[pyfunction]
pub fn disabled_positions(
    size: usize,
    flags: (bool, bool, bool),
    lower: Vec<f64>,
    upper: Vec<f64>,
    enabled: Vec<bool>,
) -> PyResult<Vec<usize>> {
    let (nonnegative, integer, binary) = flags;
    gana_core::DecisionDomain {
        nonnegative,
        integer,
        binary,
    }
    .disabled(size, &lower, &upper, &enabled)
    .map_err(PyValueError::new_err)
}
