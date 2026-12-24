//! Bounded proof verification and inverse transformations.

use crate::affine::{algebra_error, compensate_integers, export_number, number};
use gana_core::{Inequality, Inverse, Number, Pivot, Ratio};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyInt};

#[pyfunction]
fn verify_certificate(target: Inequality, facts: Vec<(Ratio, Inequality)>) -> bool {
    gana_core::verify_certificate(&target, &facts)
}

pub(crate) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    crate::elimination::register(module)?;
    module.add_function(wrap_pyfunction!(rebuild_batch, module)?)?;
    module.add_function(wrap_pyfunction!(restore_decisions, module)?)?;
    module.add_function(wrap_pyfunction!(verify_certificate, module)?)
}

type Entry<'py> = (usize, Bound<'py, PyAny>, Bound<'py, PyDict>);
type Block<'py> = (usize, usize, Bound<'py, PyAny>);

fn values(input: &Bound<'_, PyAny>) -> PyResult<Vec<gana_core::Scalar>> {
    input
        .try_iter()?
        .map(|item| crate::evaluation::scalar(&item?))
        .collect()
}

fn pivot((column, offset, weights): Entry<'_>) -> PyResult<Inverse<gana_core::Scalar>> {
    let weights = weights
        .iter()
        .map(|(key, value)| Ok((key.extract()?, crate::evaluation::scalar(&value)?)))
        .collect::<PyResult<_>>()?;
    Ok(Inverse::Pivot(Pivot {
        column,
        offset: crate::evaluation::scalar(&offset)?,
        weights,
    }))
}

fn block((start, end, source): Block<'_>) -> PyResult<Inverse<gana_core::Scalar>> {
    let len = end
        .checked_sub(start)
        .ok_or_else(|| algebra_error(gana_core::AlgebraError::Index))?;
    if source.is_exact_instance_of::<PyInt>() {
        return Ok(Inverse::Copy {
            start,
            len,
            source: source.extract()?,
        });
    }
    let data = values(&source)?;
    if data.len() != len {
        return Err(algebra_error(gana_core::AlgebraError::Shape));
    }
    Ok(Inverse::Fixed(start, data))
}

#[pyfunction]
fn restore_decisions<'py>(
    py: Python<'py>,
    width: usize,
    input: &Bound<'py, PyAny>,
    pivots: Vec<Entry<'py>>,
    blocks: Vec<Block<'py>>,
) -> PyResult<Vec<Py<PyAny>>> {
    let mut rules = pivots
        .into_iter()
        .map(pivot)
        .collect::<PyResult<Vec<_>>>()?;
    for interval in blocks {
        rules.push(block(interval)?);
    }
    let restored =
        gana_core::restore_exact(width, &values(input)?, &rules, compensate_integers(py))
            .map_err(algebra_error)?;
    restored
        .into_iter()
        .map(|value| crate::evaluation::export(py, value))
        .collect()
}

use crate::affine::AffineRows;
use gana_core::{Affine, Equation, Row, Term};
use std::collections::HashMap;
pub(crate) type InputRow<'py> = (Bound<'py, PyDict>, Bound<'py, PyAny>);
type OutputRow<'py> = (Bound<'py, PyDict>, Py<PyAny>);

fn export(py: Python<'_>, (terms, rhs): Equation) -> PyResult<OutputRow<'_>> {
    let result = PyDict::new(py);
    for (j, a) in terms {
        result.set_item(j, export_number(py, a)?)?;
    }
    Ok((result, export_number(py, rhs)?))
}

/// The callback receives detached floating inputs only. Preserve a Python
/// exception and stop asking for proposals after a failed callback.
pub(crate) fn certified_plan<'py>(
    source: &gana_core::Formulation,
    scan: gana_core::Reduction,
    propose: &Bound<'py, PyAny>,
) -> PyResult<Option<Bound<'py, PyDict>>> {
    let mut failure = None;
    let report = source
        .crumple_plan_with(&scan, |i, lp| {
            if failure.is_some() {
                return None;
            }
            let args = (i, &lp.objective, &lp.matrix, &lp.target);
            match propose.call1(args).and_then(|result| result.extract()) {
                Ok(weights) => weights,
                Err(error) => {
                    failure = Some(error);
                    None
                }
            }
        })
        .map_err(algebra_error)?;
    if let Some(error) = failure {
        return Err(error);
    }
    report
        .map(|result| export_certified(propose.py(), result))
        .transpose()
}

fn export_certified(
    py: Python<'_>,
    mut result: gana_core::Elimination,
) -> PyResult<Bound<'_, PyDict>> {
    let certificates = PyDict::new(py);
    for (i, proof) in std::mem::take(&mut result.certificates) {
        let entries: Vec<_> = proof
            .into_iter()
            .map(|(key, q)| {
                let (kind, id) = crate::elimination::fact(key);
                (kind, id, q)
            })
            .collect();
        certificates.set_item(i, entries)?;
    }
    for (i, proof) in std::mem::take(&mut result.wide_certificates) {
        certificates.set_item(i, crate::elimination::proposed(py, proof)?)?;
    }
    let skipped = result.skipped_auxiliary;
    let inconclusive = std::mem::take(&mut result.inconclusive);
    let out = export_plan(py, result)?;
    out.set_item("certificates", certificates)?;
    out.set_item("skipped_auxiliary", skipped)?;
    out.set_item("inconclusive", inconclusive)?;
    Ok(out)
}

pub(crate) fn export_plan(
    py: Python<'_>,
    result: gana_core::Elimination,
) -> PyResult<Bound<'_, PyDict>> {
    let out = PyDict::new(py);
    let changed = PyDict::new(py);
    for (i, row) in result.changed {
        changed.set_item(i, export(py, row)?)?;
    }
    let rules = PyDict::new(py);
    for (j, row) in result.substitutions {
        let (weights, offset) = export(py, row)?;
        rules.set_item(j, (offset, weights))?;
    }
    out.set_item("changed", changed)?;
    out.set_item("substitutions", rules)?;
    out.set_item("removed", result.removed)?;
    out.set_item("sources", result.sources)?;
    out.set_item("lower", result.lower)?;
    out.set_item("upper", result.upper)?;
    out.set_item(
        "goal",
        result.objective.map(|row| export(py, row)).transpose()?,
    )?;
    out.set_item("skipped_span", result.skipped_span)?;
    out.set_item("skipped_pivots", result.skipped_pivots)?;
    Ok(out)
}

/// Assign compact owner slots once per surviving family and emit the reduced
/// affine declaration in its original occurrence order.
#[pyfunction]
fn rebuild_batch(
    rows: Vec<InputRow<'_>>,
    locations: &Bound<'_, PyDict>,
) -> PyResult<(AffineRows, Vec<Py<PyAny>>)> {
    let mut ids = HashMap::new();
    let mut owners = Vec::new();
    let mut output = Vec::with_capacity(rows.len());
    for (entries, rhs) in rows {
        let mut terms = Vec::with_capacity(entries.len());
        for (key, a) in entries.iter() {
            let location = locations
                .get_item(&key)?
                .ok_or_else(|| algebra_error(gana_core::AlgebraError::Index))?;
            let (root, member, column): (Bound<'_, PyAny>, usize, usize) = location.extract()?;
            let owner = *ids.entry(root.as_ptr() as usize).or_insert_with(|| {
                owners.push(root.unbind());
                owners.len() - 1
            });
            terms.push(Term {
                owner,
                member,
                column,
                coefficient: number(&a)?,
            });
        }
        let offset = number(&rhs)?
            .multiply(Number::Integer(-1))
            .map_err(algebra_error)?;
        output.push(Row { terms, offset });
    }
    Ok((AffineRows::wrap(Affine::new(output)), owners))
}
