//! Borrow solver buffers for a single validation call.
use crate::affine::algebra_error;
use gana_core::derived::{self, Endpoints};
use gana_core::{SolverColumns, TransferError, TransferLimits};
use pyo3::types::PyBytes;
use pyo3::{buffer::PyBuffer, exceptions::PyValueError, prelude::*};
/// Validate aligned contiguous inputs without changing their order or retaining the model.
#[pyfunction]
fn transfer_check(
    py: Python<'_>,
    limits: (f64, f64, f64, f64),
    bounds: Vec<PyBuffer<f64>>,
    costs: PyBuffer<f64>,
    matrix: PyBuffer<f64>,
) -> PyResult<(Option<&'static str>, usize)> {
    let (small, large, cost, bound) = limits;
    let policy = TransferLimits {
        small,
        large,
        cost,
        bound,
    };
    let sides = bounds
        .iter()
        .map(|b| floats(py, b))
        .collect::<PyResult<Vec<_>>>()?;
    let result = policy.validate(
        sides.into_iter().flatten(),
        floats(py, &costs)?,
        floats(py, &matrix)?,
    );
    Ok(match result {
        Ok(n) => (None, n),
        Err(TransferError::Small) => (Some("small"), 0),
        Err(TransferError::Large) => (Some("large"), 0),
        Err(TransferError::Cost) => (Some("cost"), 0),
        Err(TransferError::Bound) => (Some("bound"), 0),
    })
}

fn floats<'a>(
    py: Python<'a>,
    buffer: &'a PyBuffer<f64>,
) -> PyResult<impl Iterator<Item = f64> + 'a> {
    let values = buffer
        .as_slice(py)
        .ok_or_else(|| PyValueError::new_err("Expected contiguous solver arrays"))?;
    Ok(values.iter().map(|cell| cell.get()))
}

#[pyfunction]
fn direct_bounds(kinds: &[u8], lo: Vec<f64>, hi: Vec<f64>) -> bool {
    SolverColumns::direct_bounds(kinds, &lo, &hi)
}

#[pyfunction]
fn column_order(
    columns: usize,
    height: usize,
    entries: usize,
    indices: Vec<usize>,
    indptr: Vec<usize>,
    rows: Vec<usize>,
) -> PyResult<Vec<Vec<(usize, usize)>>> {
    let order = derived::ColumnOrder::detached(columns, height, entries, indices, indptr, rows)
        .map_err(algebra_error)?;
    (0..columns)
        .map(|j| {
            order
                .entries(j)
                .map(Iterator::collect)
                .map_err(algebra_error)
        })
        .collect()
}

#[pyfunction]
#[pyo3(signature=(kinds,nonnegative,ids,bounds))]
fn solver_bounds(
    kinds: &[u8],
    nonnegative: &[u8],
    ids: Vec<usize>,
    bounds: Option<Endpoints>,
) -> PyResult<Endpoints> {
    let mut active = vec![0; kinds.len()];
    for &i in &ids {
        *active
            .get_mut(i)
            .ok_or_else(|| algebra_error(gana_core::AlgebraError::Index))? = 1;
    }
    let columns = SolverColumns::new(kinds, &active).map_err(algebra_error)?;
    let (mut lower, mut upper) = columns
        .bounds(
            kinds,
            nonnegative,
            bounds.as_ref().map(|(a, b)| (a.as_slice(), b.as_slice())),
        )
        .map_err(algebra_error)?;
    columns
        .intersect_binary(kinds, &mut lower, &mut upper)
        .map_err(algebra_error)?;
    ids.into_iter()
        .map(|id| {
            let i = columns.position(id).map_err(algebra_error)? as usize;
            Ok((lower[i], upper[i]))
        })
        .collect()
}

#[pyfunction]
fn solver_selection(kinds: &[u8], prefixes: &[u8]) -> PyResult<Option<Vec<i32>>> {
    Ok(SolverColumns::new(kinds, prefixes)
        .map_err(algebra_error)?
        .selection())
}

#[pyfunction]
fn solver_prefixes<'py>(
    py: Python<'py>,
    kinds: &[u8],
    indices: Vec<usize>,
    objective: Vec<usize>,
    bounded: bool,
) -> PyResult<Bound<'py, PyBytes>> {
    let labels = SolverColumns::prefixes(kinds, indices.into_iter().chain(objective), bounded)
        .map_err(algebra_error)?;
    Ok(PyBytes::new(py, &labels))
}

#[pyfunction]
fn binary_interval(lo: f64, hi: f64) -> (f64, f64) {
    SolverColumns::binary_bounds(lo, hi)
}

type Record = (usize, gana_core::BoundRecord);

#[pyfunction]
#[pyo3(signature=(kinds,nonnegative,ids,bounds))]
fn mps_bounds(
    kinds: &[u8],
    nonnegative: &[u8],
    ids: Vec<usize>,
    bounds: Option<Endpoints>,
) -> PyResult<Vec<Record>> {
    let (lower, upper) = solver_bounds(kinds, nonnegative, ids.clone(), bounds)?;
    let mut result = Vec::with_capacity(ids.len());
    for ((i, lo), hi) in ids.into_iter().zip(lower).zip(upper) {
        for record in SolverColumns::mps_bounds(kinds[i], lo, hi) {
            result.push((i, record));
        }
    }
    Ok(result)
}

fn register_bounds(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(mps_bounds, module)?)?;
    module.add_function(wrap_pyfunction!(direct_bounds, module)?)?;
    module.add_function(wrap_pyfunction!(solver_bounds, module)?)?;
    module.add_function(wrap_pyfunction!(binary_interval, module)?)
}

pub(crate) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    register_bounds(module)?;
    module.add_function(wrap_pyfunction!(column_order, module)?)?;
    module.add_function(wrap_pyfunction!(solver_selection, module)?)?;
    module.add_function(wrap_pyfunction!(solver_prefixes, module)?)?;
    module.add_function(wrap_pyfunction!(transfer_check, module)?)
}
