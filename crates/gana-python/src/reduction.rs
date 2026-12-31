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
    module.add_class::<RecoveryPlan>()?;
    module.add_class::<RetainedRows>()?;
    module.add_function(wrap_pyfunction!(auxiliary_budget, module)?)?;
    module.add_function(wrap_pyfunction!(certify_rows, module)?)?;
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

fn read_rules(
    pivots: Vec<Entry<'_>>,
    blocks: Vec<Block<'_>>,
) -> PyResult<Vec<Inverse<gana_core::Scalar>>> {
    let mut rules = pivots
        .into_iter()
        .map(pivot)
        .collect::<PyResult<Vec<_>>>()?;
    for interval in blocks {
        rules.push(block(interval)?);
    }
    Ok(rules)
}

#[pyclass(frozen, module = "gana._native")]
struct RecoveryPlan(gana_core::RecoveryPlan);

type InverseArgs<'py> = (String, usize, Vec<Entry<'py>>, Vec<Block<'py>>);

#[pymethods]
impl RecoveryPlan {
    #[new]
    fn new(
        revision: String,
        width: usize,
        pivots: Vec<Entry<'_>>,
        blocks: Vec<Block<'_>>,
    ) -> PyResult<Self> {
        Ok(Self(gana_core::RecoveryPlan::new(
            revision,
            width,
            read_rules(pivots, blocks)?,
        )))
    }

    fn matches(
        &self,
        revision: &str,
        width: usize,
        pivots: Vec<Entry<'_>>,
        blocks: Vec<Block<'_>>,
    ) -> PyResult<bool> {
        Ok(self
            .0
            .matches(revision, width, &read_rules(pivots, blocks)?))
    }

    /// Reconstruct the frozen copy during pickle and deepcopy without aliasing the report.
    fn __getnewargs__<'py>(&self, py: Python<'py>) -> PyResult<InverseArgs<'py>> {
        let (revision, width, rules) = self.0.parts();
        let mut pivots = Vec::new();
        let mut blocks = Vec::new();
        let number = |n| crate::evaluation::export(py, n);
        for rule in rules {
            match rule {
                Inverse::Pivot(p) => {
                    let weights = PyDict::new(py);
                    for (j, a) in &p.weights {
                        weights.set_item(j, number(a.clone())?)?;
                    }
                    pivots.push((p.column, number(p.offset.clone())?.into_bound(py), weights));
                }
                Inverse::Copy { start, len, source } => {
                    blocks.push((*start, start + len, source.into_pyobject(py)?.into_any()))
                }
                Inverse::Fixed(start, data) => {
                    let fixed = data
                        .iter()
                        .cloned()
                        .map(number)
                        .collect::<PyResult<Vec<_>>>()?;
                    blocks.push((
                        *start,
                        start + data.len(),
                        fixed.into_pyobject(py)?.into_any(),
                    ));
                }
            }
        }
        Ok((revision.to_owned(), width, pivots, blocks))
    }
}

#[pyfunction]
#[pyo3(signature=(width,input,pivots,blocks,seal=None))]
fn restore_decisions<'py>(
    py: Python<'py>,
    width: usize,
    input: &Bound<'py, PyAny>,
    pivots: Vec<Entry<'py>>,
    blocks: Vec<Block<'py>>,
    seal: Option<(PyRef<'py, RecoveryPlan>, String)>,
) -> PyResult<Vec<Py<PyAny>>> {
    let rules = read_rules(pivots, blocks)?;
    let retained = values(input)?;
    let compensate = compensate_integers(py);
    let restored = match seal {
        Some((plan, revision)) => {
            if !plan.0.matches(&revision, width, &rules) {
                return Err(pyo3::exceptions::PyValueError::new_err(
                    "Reduced formulation or reconstruction rules have changed",
                ));
            }
            plan.0.recover(&revision, &retained, compensate)
        }
        None => gana_core::restore_exact(width, &retained, &rules, compensate),
    }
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

#[pyfunction]
fn auxiliary_budget(height: usize, width: usize) -> bool {
    gana_core::Auxiliary::within_budget(height, width)
}

fn proposal<'a>(
    propose: &'a Bound<'_, PyAny>,
    failure: &'a mut Option<PyErr>,
) -> impl FnMut(usize, &gana_core::Auxiliary) -> Option<Vec<f64>> + 'a {
    move |i, lp| {
        if failure.is_some() {
            return None;
        }
        match propose
            .call1((i, &lp.objective, &lp.matrix, &lp.target))
            .and_then(|v| v.extract())
        {
            Ok(weights) => weights,
            Err(error) => {
                *failure = Some(error);
                None
            }
        }
    }
}

#[pyfunction]
fn certify_rows<'py>(
    rows: &Bound<'py, PyDict>,
    equalities: Vec<usize>,
    width: usize,
    lower: Vec<f64>,
    upper: Vec<f64>,
    propose: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyDict>> {
    let mut plan = gana_core::Elimination {
        lower,
        upper,
        ..Default::default()
    };
    let mut failure = None;
    plan.certify_exact(
        crate::elimination::equations(rows)?,
        &equalities.into_iter().collect(),
        width,
        proposal(propose, &mut failure),
    );
    if let Some(err) = failure {
        return Err(err);
    }
    export_certified(propose.py(), plan)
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
        .crumple_plan_with(&scan, proposal(propose, &mut failure))
        .map_err(algebra_error)?;
    if let Some(error) = failure {
        return Err(error);
    }
    let Some(mut result) = report else {
        return Ok(None);
    };
    let rows = source
        .surviving_rows(&scan, &mut result)
        .map_err(algebra_error)?;
    let out = export_certified(propose.py(), result)?;
    out.set_item("survivors", RetainedRows(rows))?;
    Ok(Some(out))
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
/// One compact map for all surviving rows. No Python coefficient dictionary
/// is needed to attach a retained family to the new declaration objects.
#[pyclass(frozen, module = "gana._native")]
struct RetainedRows(gana_core::Equations);

#[pymethods]
impl RetainedRows {
    fn nonzeros(&self) -> usize {
        self.0.values().map(|row| row.0.len()).sum()
    }
    fn batch(
        &self,
        first: usize,
        end: usize,
        locations: &Bound<'_, PyDict>,
    ) -> PyResult<(AffineRows, Vec<Py<PyAny>>)> {
        if end < first {
            return Err(algebra_error(gana_core::AlgebraError::Index));
        }
        let mut builder = Batch::default();
        for (_, (entries, rhs)) in self.0.range(first..end) {
            let terms = entries
                .iter()
                .map(|&(key, a)| {
                    let location = locations
                        .get_item(key)?
                        .ok_or_else(|| algebra_error(gana_core::AlgebraError::Index))?;
                    builder.term(location, a)
                })
                .collect::<PyResult<_>>()?;
            builder.append(terms, *rhs)?;
        }
        Ok(builder.finish())
    }
}

#[derive(Default)]
struct Batch {
    ids: HashMap<usize, usize>,
    owners: Vec<Py<PyAny>>,
    output: Vec<Row>,
}

impl Batch {
    fn term(&mut self, location: Bound<'_, PyAny>, coefficient: Number) -> PyResult<Term> {
        let (root, member, column): (Bound<'_, PyAny>, usize, usize) = location.extract()?;
        let owner = *self.ids.entry(root.as_ptr() as usize).or_insert_with(|| {
            self.owners.push(root.unbind());
            self.owners.len() - 1
        });
        Ok(Term {
            owner,
            member,
            column,
            coefficient,
        })
    }
    fn append(&mut self, terms: Vec<Term>, rhs: Number) -> PyResult<()> {
        let offset = rhs.multiply(Number::Integer(-1)).map_err(algebra_error)?;
        self.output.push(Row { terms, offset });
        Ok(())
    }
    fn finish(self) -> (AffineRows, Vec<Py<PyAny>>) {
        (AffineRows::wrap(Affine::new(self.output)), self.owners)
    }
}

#[pyfunction]
fn rebuild_batch(
    rows: Vec<InputRow<'_>>,
    locations: &Bound<'_, PyDict>,
) -> PyResult<(AffineRows, Vec<Py<PyAny>>)> {
    let mut builder = Batch::default();
    for (entries, rhs) in rows {
        let mut terms = Vec::with_capacity(entries.len());
        for (key, a) in entries.iter() {
            let location = locations
                .get_item(&key)?
                .ok_or_else(|| algebra_error(gana_core::AlgebraError::Index))?;
            terms.push(builder.term(location, number(&a)?)?);
        }
        builder.append(terms, number(&rhs)?)?;
    }
    Ok(builder.finish())
}
