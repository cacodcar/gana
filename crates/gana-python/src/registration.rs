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

fn domain((nonnegative, integer, binary): (bool, bool, bool)) -> gana_core::DecisionDomain {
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

type Restrictions<'py> = (bool, bool, Vec<usize>, Bound<'py, pyo3::types::PyBytes>);

#[pyfunction]
pub fn decision_limits(
    py: Python<'_>,
    size: usize,
    flags: (bool, bool, bool),
    sides: (Option<Vec<f64>>, Option<Vec<f64>>),
    enabled: Vec<bool>,
) -> PyResult<Restrictions<'_>> {
    let limits = domain(flags)
        .restrictions(size, sides.0.as_deref(), sides.1.as_deref(), &enabled)
        .map_err(PyValueError::new_err)?;
    let mask = pyo3::types::PyBytes::new(py, &limits.mask);
    Ok((limits.lower, limits.upper, limits.disabled, mask))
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
    domain(flags)
        .disabled(size, &lower, &upper, &enabled)
        .map_err(PyValueError::new_err)
}

pub(crate) fn register_domains(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(decision_flags, module)?)?;
    module.add_function(wrap_pyfunction!(domain_run, module)?)?;
    module.add_function(wrap_pyfunction!(decision_limits, module)?)?;
    module.add_function(wrap_pyfunction!(disabled_positions, module)?)?;
    Ok(())
}
