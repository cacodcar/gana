//! Transfer detached solver buffers. No array aliases a compiled row.
use crate::affine::algebra_error;
use crate::sparse_views::buffer_len;
use gana_core::{Formulation, SolverColumns};
use pyo3::prelude::*;
use pyo3::types::{PyByteArray, PyDict};

pub(crate) type Domains<'a> = (&'a [u8], &'a [u8], &'a [u8]);
pub(crate) type Endpoints = (Vec<f64>, Vec<f64>);

pub(crate) fn put<const N: usize>(
    result: &Bound<'_, PyDict>,
    name: &str,
    values: impl ExactSizeIterator<Item = [u8; N]>,
) -> PyResult<()> {
    let buffer = PyByteArray::new_with(result.py(), buffer_len(values.len(), N)?, |out| {
        for (destination, bytes) in out.chunks_exact_mut(N).zip(values) {
            destination.copy_from_slice(&bytes);
        }
        Ok(())
    })?;
    result.set_item(name, buffer)
}

pub(crate) fn write_costs(
    result: &Bound<'_, PyDict>,
    selected: &SolverColumns,
    objective: &Bound<'_, PyDict>,
) -> PyResult<()> {
    let mut terms = Vec::with_capacity(objective.len());
    for (column, cost) in objective.iter() {
        terms.push((column.extract::<usize>()?, cost.extract::<f64>()?));
    }
    let costs = selected.costs(terms).map_err(algebra_error)?;
    put(result, "cost", costs.into_iter().map(f64::to_ne_bytes))
}

/// A live solve can change its objective independently of the matrix.
pub(crate) fn costs<'py>(
    kinds: &[u8],
    prefixes: &[u8],
    objective: &Bound<'py, PyDict>,
) -> PyResult<Bound<'py, PyDict>> {
    let selected = SolverColumns::new(kinds, prefixes).map_err(algebra_error)?;
    let result = PyDict::new(objective.py());
    write_costs(&result, &selected, objective)?;
    Ok(result)
}

/// All solver-dependent arrays come from a single core projection.
pub(crate) fn buffers<'py>(
    py: Python<'py>,
    formulation: &Formulation,
) -> PyResult<Bound<'py, PyDict>> {
    let result = PyDict::new(py);
    let inputs = formulation.inputs().map_err(algebra_error)?;
    let session = formulation.session();
    let csr = inputs.rows;
    put_columns(&result, session.columns(), inputs.integer)?;
    put(
        &result,
        "cost",
        inputs.cost.into_iter().map(f64::to_ne_bytes),
    )?;
    put(
        &result,
        "lower",
        inputs.lower.into_iter().map(f64::to_ne_bytes),
    )?;
    put(
        &result,
        "upper",
        inputs.upper.into_iter().map(f64::to_ne_bytes),
    )?;
    put_rows(&result, csr)?;
    result.set_item("offset", inputs.offset)?;
    Ok(result)
}

fn put_columns(
    result: &Bound<'_, PyDict>,
    selected: &SolverColumns,
    integer: Vec<bool>,
) -> PyResult<()> {
    put(
        result,
        "columns",
        selected.ids.iter().copied().map(i32::to_ne_bytes),
    )?;
    put(
        result,
        "integer",
        integer
            .into_iter()
            .map(|flag| i32::from(flag).to_ne_bytes()),
    )
}

fn put_rows(result: &Bound<'_, PyDict>, csr: gana_core::SolverRows) -> PyResult<()> {
    put(result, "start", csr.start.into_iter().map(i32::to_ne_bytes))?;
    put(result, "index", csr.index.into_iter().map(i32::to_ne_bytes))?;
    put(result, "value", csr.value.into_iter().map(f64::to_ne_bytes))?;
    put(
        result,
        "row_lower",
        csr.lower.into_iter().map(f64::to_ne_bytes),
    )?;
    put(
        result,
        "row_upper",
        csr.upper.into_iter().map(f64::to_ne_bytes),
    )?;
    Ok(())
}

/// Do not send unchanged vectors across the adapter boundary.
pub(crate) fn changes(
    py: Python<'_>,
    edits: gana_core::SolverChanges,
) -> PyResult<Bound<'_, PyDict>> {
    let result = PyDict::new(py);
    result.set_item("matrix", edits.matrix)?;
    result.set_item("offset", edits.offset)?;
    if !edits.cost_columns.is_empty() {
        put(
            &result,
            "cost_columns",
            edits.cost_columns.into_iter().map(i32::to_ne_bytes),
        )?;
        put(
            &result,
            "cost",
            edits.costs.into_iter().map(f64::to_ne_bytes),
        )?;
    }
    if !edits.bound_columns.is_empty() {
        put(
            &result,
            "bound_columns",
            edits.bound_columns.into_iter().map(i32::to_ne_bytes),
        )?;
        put(
            &result,
            "lower",
            edits.lower.into_iter().map(f64::to_ne_bytes),
        )?;
        put(
            &result,
            "upper",
            edits.upper.into_iter().map(f64::to_ne_bytes),
        )?;
    }
    Ok(result)
}
