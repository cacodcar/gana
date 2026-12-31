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

#[pyfunction]
pub fn decision_flags(
    flags: (Option<bool>, bool, bool),
    has_lower: bool,
) -> PyResult<(bool, bool, bool)> {
    let domain = gana_core::DecisionDomain::declared(flags.0, flags.1, flags.2, has_lower)
        .map_err(PyValueError::new_err)?;
    Ok((domain.nonnegative, domain.integer, domain.binary))
}

pub(crate) fn domain(
    (nonnegative, integer, binary): (bool, bool, bool),
) -> gana_core::DecisionDomain {
    gana_core::DecisionDomain {
        nonnegative,
        integer,
        binary,
    }
}

#[pyfunction]
pub fn domain_run(end: usize, flags: (bool, bool, bool)) -> gana_core::DomainRun {
    (end, domain(flags).kind(), flags.0)
}

/// Validate switches and both sides in one pass, including deferred bounds.
/// Callers attaching named restrictions also need the effective sides and mask.
#[pyfunction]
#[pyo3(signature=(size,flags,lower,upper,enabled,*,restrictions=false))]
pub fn disabled_positions(
    py: Python<'_>,
    size: usize,
    flags: (bool, bool, bool),
    lower: Option<Vec<f64>>,
    upper: Option<Vec<f64>>,
    enabled: Vec<bool>,
    restrictions: bool,
) -> PyResult<Py<PyAny>> {
    use pyo3::IntoPyObjectExt;
    let limits = domain(flags)
        .restrictions(size, lower.as_deref(), upper.as_deref(), &enabled)
        .map_err(PyValueError::new_err)?;
    if !restrictions {
        return limits.disabled.into_py_any(py);
    }
    let mask = pyo3::types::PyBytes::new(py, &limits.mask);
    (limits.lower, limits.upper, limits.disabled, mask).into_py_any(py)
}

pub(crate) fn register_domains(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(decision_flags, module)?)?;
    module.add_function(wrap_pyfunction!(domain_run, module)?)?;
    module.add_function(wrap_pyfunction!(disabled_positions, module)?)?;
    Ok(())
}
