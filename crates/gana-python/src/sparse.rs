//! Exact sparse export and explicitly requested dense Python compatibility.

use crate::affine::{algebra_error, export_number, number, AffineRows};
use crate::members::MemberTable;
use crate::sparse_views::{Part, SparseColumns, SparseValues};
use crate::{projection, solver};
use gana_core::{Number, PackedSparse, Reduction};
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict, PyList, PySequenceMethods};
use std::sync::Arc;

type Domains = (Vec<gana_core::DomainRun>, Vec<gana_core::DomainRun>);
type Goal<'py> = (
    Option<PyRef<'py, AffineRows>>,
    Bound<'py, PyDict>,
    Bound<'py, PyAny>,
);
type Axes<'py> = (usize, Vec<Vec<bool>>, Option<Tables<'py>>);
type Sources<'py> = (
    Domains,
    Vec<(PyRef<'py, AffineRows>, u8)>,
    Option<Bound<'py, PyAny>>,
    Option<Axes<'py>>,
);
type Parts = (Vec<Py<PyAny>>, Vec<usize>, Vec<usize>);
type Tables<'py> = Vec<Vec<Option<PyRef<'py, MemberTable>>>>;
type ColumnMaps = Vec<Vec<Option<Vec<usize>>>>;

/// Read late-bound columns inside Rust; no Python scalar members are needed.
fn column_maps(tables: Tables<'_>) -> PyResult<ColumnMaps> {
    tables
        .into_iter()
        .map(|owners| owners.into_iter().map(owner_columns).collect())
        .collect()
}

/// Table order corresponds to the anonymous owner's captured member IDs.
fn owner_columns(table: Option<PyRef<'_, MemberTable>>) -> PyResult<Option<Vec<usize>>> {
    table
        .map(|table| {
            Ok(table
                .columns()?
                .into_iter()
                .map(|(_, column)| column)
                .collect())
        })
        .transpose()
}

/// Wider Python integers still have the historical double solver export.
fn solver_number(value: &Bound<'_, PyAny>) -> PyResult<Number> {
    number(value).or_else(|_| value.extract().map(Number::Real))
}

/// Register the sparse compiler and its short-lived update plan together.
pub(crate) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<Model>()?;
    module.add_class::<Formulation>()?;
    module.add_class::<SolverSession>()?;
    module.add_class::<SparsePlan>()?;
    module.add_class::<SparseRows>()
}

/// An immutable adapter revision. The public Python declarations never
/// retain the copies used to pass this formulation to a solver.
#[pyclass(frozen, module = "gana._native")]
struct Formulation(gana_core::Formulation);

#[pymethods]
impl Formulation {
    #[pyo3(signature=(theta, domain, lift=None))]
    fn project<'py>(
        &self,
        py: Python<'py>,
        theta: &SparseRows,
        domain: Vec<(f64, f64)>,
        lift: Option<projection::Lift>,
    ) -> PyResult<Bound<'py, PyDict>> {
        let prices = lift.map(projection::prices);
        let result = self
            .0
            .project(&theta.inner, &domain, prices.as_ref())
            .map_err(projection::error)?;
        projection::buffers(py, result)
    }

    fn buffers<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        solver::buffers(py, &self.0)
    }

    fn reduction<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        reduction_buffers(py, self.0.reduction().map_err(algebra_error)?)
    }

    fn elimination_plan<'py>(
        &self,
        py: Python<'py>,
        reasons: Vec<u8>,
        lower: Vec<f64>,
        upper: Vec<f64>,
    ) -> PyResult<Option<Bound<'py, PyDict>>> {
        self.0
            .elimination_plan(&Reduction {
                reasons,
                lower,
                upper,
            })
            .map_err(algebra_error)?
            .map(|plan| crate::reduction::export_plan(py, plan))
            .transpose()
    }

    fn columns(&self) -> PyResult<SparseColumns> {
        let (matrix, rows) = self.0.selected_rows();
        SparseColumns::new(matrix, rows)
    }

    fn changes<'py>(
        &self,
        py: Python<'py>,
        target: &Formulation,
    ) -> PyResult<Option<Bound<'py, PyDict>>> {
        self.0
            .changes(&target.0)
            .map_err(algebra_error)?
            .map(|changes| solver::changes(py, changes))
            .transpose()
    }

    fn session(&self) -> SolverSession {
        SolverSession(self.0.session())
    }
}

type Updates = Vec<(usize, i32, f64)>;

/// Only the adapter owns the external solver. This token owns its accepted
/// numerical revision, including the inverse maps from the original load.
#[pyclass(frozen, module = "gana._native")]
struct SolverSession(gana_core::SolverSession);

#[pymethods]
impl SolverSession {
    fn stage(&self, matrix: &SparseRows) -> Option<(Self, Updates)> {
        self.0
            .stage(matrix.inner.clone())
            .map(|(next, changes)| (Self(next), changes))
    }

    fn costs<'py>(&self, objective: &Bound<'py, PyDict>) -> PyResult<Bound<'py, PyDict>> {
        let result = PyDict::new(objective.py());
        solver::write_costs(&result, self.0.columns(), objective)?;
        Ok(result)
    }
}

/// A program owns numerical revisions independently of live solver sessions.
#[pyclass(module = "gana._native")]
#[derive(Default)]
struct Model(gana_core::RegisteredModel, Option<Py<PyAny>>);

fn endpoints(owner: &Bound<'_, PyAny>) -> PyResult<solver::Endpoints> {
    Ok((
        owner.getattr("lower")?.extract()?,
        owner.getattr("upper")?.extract()?,
    ))
}

impl Model {
    fn refresh(&mut self, py: Python<'_>) -> PyResult<()> {
        if let Some(bounds) = &self.1 {
            self.0
                .refresh_bounds(endpoints(bounds.bind(py))?)
                .map_err(algebra_error)?;
        }
        Ok(())
    }
}

#[pymethods]
impl Model {
    #[new]
    fn new() -> Self {
        Self::default()
    }

    fn prepare(
        &self,
        batches: Vec<PyRef<'_, AffineRows>>,
        columns: usize,
        omit_zeros: bool,
    ) -> PyResult<SparsePlan> {
        let inputs = batches.iter().map(|batch| &batch.inner).collect::<Vec<_>>();
        self.0
            .prepare(&inputs, columns, omit_zeros)
            .map(SparsePlan)
            .map_err(algebra_error)
    }

    fn resolve(
        &mut self,
        py: Python<'_>,
        rows: &SparseRows,
        requested: &Formulation,
    ) -> PyResult<Option<Formulation>> {
        self.refresh(py)?;
        let Some(plan) = &rows.plan else {
            return Ok(None);
        };
        Ok(self
            .0
            .resolve(plan, &requested.0)
            .map_err(algebra_error)?
            .map(Formulation))
    }

    fn publish(
        &mut self,
        registry: &crate::registry::MemberRegistry,
        rows: &SparseRows,
        revision: &Formulation,
    ) -> PyResult<Formulation> {
        let plan = rows
            .plan
            .as_ref()
            .ok_or_else(|| algebra_error(gana_core::AlgebraError::Shape))?;
        self.0
            .publish(&registry.registry, plan, revision.0.clone())
            .map(Formulation)
            .map_err(algebra_error)
    }

    #[getter]
    fn generation(&self) -> u64 {
        self.0.generation()
    }

    #[pyo3(signature=(expected,registry,sources,objective))]
    fn commit(
        &mut self,
        expected: u64,
        registry: &crate::registry::MemberRegistry,
        sources: Option<Sources<'_>>,
        objective: Goal<'_>,
    ) -> PyResult<u64> {
        let mut owner = None;
        let declarations = sources
            .map(|((spans, overrides), rows, bounds, axes)| {
                let (goal, costs, offset) = objective;
                let values = bounds.as_ref().map(endpoints).transpose()?;
                owner = bounds.map(Bound::unbind);
                Ok::<_, PyErr>(gana_core::Declarations {
                    spans,
                    overrides,
                    bounds: values,
                    relations: rows
                        .into_iter()
                        .map(|(batch, sense)| (batch.inner.clone(), sense))
                        .collect(),
                    goal: goal.map(|g| g.inner.clone()),
                    costs: costs
                        .iter()
                        .map(|(j, v)| Ok((j.extract()?, solver_number(&v)?)))
                        .collect::<PyResult<_>>()?,
                    offset: solver_number(&offset)?,
                    parameters: axes
                        .map(|(n, m, t)| Ok::<_, PyErr>((n, m, t.map(column_maps).transpose()?)))
                        .transpose()?,
                })
            })
            .transpose()?;
        let generation = self
            .0
            .commit(expected, &registry.registry, declarations)
            .map_err(algebra_error)?;
        self.1 = owner;
        Ok(generation)
    }

    fn latest(&mut self, py: Python<'_>) -> PyResult<Option<Formulation>> {
        self.refresh(py)?;
        Ok(self
            .0
            .current()
            .map_err(algebra_error)?
            .map(|(f, _)| Formulation(f)))
    }
}

/// Immutable affine inputs identify refreshable row edits.
#[pyclass(frozen, module = "gana._native")]
pub(crate) struct SparsePlan(gana_core::SparsePlan);

#[pymethods]
impl SparsePlan {
    #[new]
    fn new(
        batches: Vec<PyRef<'_, AffineRows>>,
        columns: usize,
        omit_zeros: bool,
    ) -> PyResult<Self> {
        let inputs = batches.iter().map(|batch| &batch.inner).collect::<Vec<_>>();
        gana_core::SparsePlan::compile(&inputs, columns, omit_zeros)
            .map(Self)
            .map_err(algebra_error)
    }

    /// Fall back to a full build for incompatible replacements or sparsity.
    fn refresh(&self, batches: Vec<PyRef<'_, AffineRows>>) -> PyResult<Option<Self>> {
        let inputs = batches.iter().map(|batch| &batch.inner).collect::<Vec<_>>();
        self.0
            .refresh(&inputs)
            .map(|plan| plan.map(Self))
            .map_err(algebra_error)
    }

    /// Expose only the compiled buffers to solver and matrix consumers.
    fn matrix(&self) -> SparseRows {
        SparseRows {
            inner: self.0.matrix(),
            plan: Some(self.0.clone()),
        }
    }
}

/// A detached immutable compilation; Python exports cannot mutate its buffers.
#[pyclass(frozen, module = "gana._native")]
pub(crate) struct SparseRows {
    inner: Arc<PackedSparse>,
    plan: Option<gana_core::SparsePlan>,
}

#[pymethods]
impl SparseRows {
    /// Compile already ordered batches without exporting term occurrences.
    #[new]
    #[pyo3(signature = (batches, columns, *, owners=None, negate=false, column_tables=None, omit_zeros=false))]
    fn new(
        batches: Vec<PyRef<'_, AffineRows>>,
        columns: usize,
        owners: Option<Vec<Vec<bool>>>,
        negate: bool,
        column_tables: Option<Tables<'_>>,
        omit_zeros: bool,
    ) -> PyResult<Self> {
        let inputs = batches.iter().map(|batch| &batch.inner).collect::<Vec<_>>();
        let factor = Number::Integer(if negate { -1 } else { 1 });
        let mappings = column_tables.map(column_maps).transpose()?;
        Ok(Self {
            plan: None,
            inner: Arc::new(
                PackedSparse::compile_filtered(
                    &inputs,
                    columns,
                    owners.as_deref(),
                    factor,
                    mappings.as_ref(),
                    omit_zeros,
                )
                .map_err(algebra_error)?,
            ),
        })
    }

    /// Capture decision and parameter columns in one pass over each row.
    #[staticmethod]
    #[pyo3(signature = (batches, widths, theta, *, column_tables=None, omit_zeros=false))]
    fn parametric<'py>(
        batches: Vec<PyRef<'py, AffineRows>>,
        widths: (usize, usize),
        theta: Vec<Vec<bool>>,
        column_tables: Option<Tables<'py>>,
        omit_zeros: bool,
    ) -> PyResult<(Self, Self)> {
        let inputs = batches.iter().map(|batch| &batch.inner).collect::<Vec<_>>();
        let mappings = column_tables.map(column_maps).transpose()?;
        let (a, f) =
            PackedSparse::parametric(&inputs, widths, &theta, mappings.as_ref(), omit_zeros)
                .map_err(algebra_error)?;
        Ok((
            Self {
                plan: None,
                inner: Arc::new(a),
            },
            Self {
                plan: None,
                inner: Arc::new(f),
            },
        ))
    }

    /// Reuse the original column order when only the cost vector changes.
    fn solver_costs<'py>(
        &self,
        kinds: &[u8],
        prefixes: &[u8],
        objective: &Bound<'py, PyDict>,
    ) -> PyResult<Bound<'py, PyDict>> {
        if kinds.len() != self.inner.columns {
            return Err(algebra_error(gana_core::AlgebraError::Shape));
        }
        solver::costs(kinds, prefixes, objective)
    }

    /// Attach the current objective, effective bounds and selected rows.
    #[pyo3(signature = (domains,rows,senses,objective,bounds,offset))]
    fn formulation(
        &self,
        domains: solver::Domains<'_>,
        rows: Option<Vec<usize>>,
        senses: &[u8],
        objective: &Bound<'_, PyDict>,
        bounds: Option<solver::Endpoints>,
        offset: &Bound<'_, PyAny>,
    ) -> PyResult<Formulation> {
        let costs = objective
            .iter()
            .map(|(column, value)| Ok((column.extract::<usize>()?, solver_number(&value)?)))
            .collect::<PyResult<_>>()?;
        gana_core::Formulation::from_export(
            self.inner.clone(),
            domains,
            rows,
            senses,
            costs,
            solver_number(offset)?,
            bounds,
        )
        .map(Formulation)
        .map_err(algebra_error)
    }

    /// Return changed (row, global column, solver value) entries or request a reload.
    fn solver_changes(&self, previous: &Self, limit: usize) -> Option<Vec<(usize, usize, f64)>> {
        self.inner.solver_changes(&previous.inner, limit)
    }

    /// Internal solver snapshots share immutable buffers; public parts stay detached.
    fn views(&self) -> (SparseValues, SparseValues, SparseValues, SparseValues) {
        (
            SparseValues::new(self.inner.clone(), Part::Data),
            SparseValues::new(self.inner.clone(), Part::Indices),
            SparseValues::new(self.inner.clone(), Part::Indptr),
            SparseValues::new(self.inner.clone(), Part::Rhs),
        )
    }

    /// Use the original compilation only while every part still belongs to it.
    fn owns_views(&self, views: Vec<Bound<'_, PyAny>>) -> bool {
        let parts = [Part::Data, Part::Indices, Part::Indptr, Part::Rhs];
        views.len() == parts.len()
            && views.iter().zip(parts).all(|(view, part)| {
                view.extract::<PyRef<'_, SparseValues>>()
                    .is_ok_and(|values| values.matches(&self.inner, part))
            })
    }

    /// Include columns in the original matrix even if a redundant row was
    /// filtered out. An explicit objective entry can also be the sole use.
    fn export_prefixes<'py>(
        &self,
        py: Python<'py>,
        kinds: &[u8],
        objective: Vec<usize>,
    ) -> PyResult<Bound<'py, PyBytes>> {
        if kinds.len() != self.shape().1 {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "Sparse export dimensions differ",
            ));
        }
        PyBytes::new_with(py, kinds.len(), |prefixes| {
            for column in self.inner.indices.iter().chain(objective) {
                let kind = kinds.get(column).ok_or_else(|| {
                    pyo3::exceptions::PyIndexError::new_err("Invalid export column")
                })?;
                prefixes[column] = if *kind == b'B' { b'X' } else { b'V' };
            }
            Ok(())
        })
    }

    /// Return packed original IDs and senses only if a solver row is omitted.
    fn export_rows(&self, senses: &str, nonnegative: &[u8]) -> PyResult<Option<(Vec<u8>, String)>> {
        if (senses.len(), nonnegative.len()) != self.shape() {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "Sparse export dimensions differ",
            ));
        }
        let redundant =
            |(row, sense): &(usize, u8)| self.inner.implied_bound(*row, *sense, nonnegative);
        let mut omitted = senses.bytes().enumerate().filter(redundant).peekable();
        if omitted.peek().is_none() {
            return Ok(None);
        }
        let mut indices = Vec::new();
        let mut kept = String::new();
        let mut start = 0;
        for end in omitted.map(|(row, _)| row).chain([senses.len()]) {
            indices.extend((start..end).flat_map(|row| (row as u64).to_ne_bytes()));
            kept.push_str(&senses[start..end]);
            start = end + 1;
        }
        Ok(Some((indices, kept)))
    }

    /// Encode one batch of kept rows in the order used by the solver.
    fn fingerprint_rows<'py>(
        &self,
        py: Python<'py>,
        rows: Vec<usize>,
        senses: &str,
    ) -> PyResult<Bound<'py, PyBytes>> {
        crate::fingerprint::rows(py, &self.inner, rows, senses)
    }

    /// Return contiguous reason codes and native-endian f64 bounds.
    fn reduce<'py>(
        &self,
        py: Python<'py>,
        spans: Vec<(usize, bool)>,
        flags: &[u8],
    ) -> PyResult<Bound<'py, PyList>> {
        let result = self.inner.reduce(&spans, flags).map_err(algebra_error)?;
        reduction_buffers(py, result)
    }

    /// Apply the same rules to ordered affine batches before sparse export.
    #[staticmethod]
    fn scan<'py>(
        py: Python<'py>,
        batches: Vec<PyRef<'_, AffineRows>>,
        senses: Vec<bool>,
        flags: &[u8],
    ) -> PyResult<(Bound<'py, PyList>, usize)> {
        let inputs = batches.iter().map(|batch| &batch.inner).collect::<Vec<_>>();
        let (result, nnz) = Reduction::scan(&inputs, &senses, flags).map_err(algebra_error)?;
        Ok((reduction_buffers(py, result)?, nnz))
    }

    /// Transpose selected row positions without materializing coefficient tuples.
    fn columns(&self, rows: Vec<usize>) -> PyResult<SparseColumns> {
        SparseColumns::new(self.inner.clone(), rows)
    }

    /// Return exact coefficient values and detached CSR index buffers.
    fn parts(&self, py: Python<'_>) -> PyResult<Parts> {
        Ok((
            self.inner
                .data
                .iter()
                .map(|value| export_number(py, value))
                .collect::<PyResult<_>>()?,
            self.inner.indices.iter().collect(),
            self.inner.indptr.iter().collect(),
        ))
    }

    /// Allocate detached Python rows directly, preserving exact number kinds.
    ///
    /// List repetition fills zero slots inside Python without a Rust object
    /// vector and a second per-cell conversion. Repeat once per row so mutable
    /// rows never alias; only immutable integer zeros are shared.
    fn dense<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        let zero = PyList::new(py, [0_i64])?;
        let result = PyList::empty(py);
        for n in 0..self.inner.rhs.len() {
            let row = zero
                .as_sequence()
                .repeat(self.inner.columns)?
                .cast_into::<PyList>()?;
            for position in self.inner.indptr.at(n)..self.inner.indptr.at(n + 1) {
                row.set_item(
                    self.inner.indices.at(position),
                    export_number(py, self.inner.data.at(position))?,
                )?;
            }
            result.append(row)?;
        }
        Ok(result)
    }

    /// Return bounds in the same row order and number kinds as the dense API.
    fn rhs(&self, py: Python<'_>) -> PyResult<Vec<Py<PyAny>>> {
        self.inner
            .rhs
            .iter()
            .map(|value| export_number(py, value))
            .collect()
    }

    /// Include unused variable columns and empty constraint sets in the shape.
    #[getter]
    fn shape(&self) -> (usize, usize) {
        (self.inner.rhs.len(), self.inner.columns)
    }

    /// Native vector capacities only; not total model or process memory.
    #[getter]
    fn reserved_bytes(&self) -> usize {
        self.inner.reserved_bytes()
    }
}

fn reduction_buffers(py: Python<'_>, result: Reduction) -> PyResult<Bound<'_, PyList>> {
    let buffers = PyList::empty(py);
    buffers.append(PyBytes::new(py, &result.reasons))?;
    for values in [result.lower, result.upper] {
        buffers.append(PyBytes::new_with(py, values.len() * 8, |bytes| {
            for (chunk, value) in bytes.chunks_exact_mut(8).zip(values) {
                chunk.copy_from_slice(&value.to_ne_bytes());
            }
            Ok(())
        })?)?;
    }
    Ok(buffers)
}
