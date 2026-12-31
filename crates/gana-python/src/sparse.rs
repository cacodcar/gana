//! Exact sparse export and explicitly requested dense Python compatibility.

use crate::affine::{algebra_error, export_number, number, AffineRows};
use crate::members::MemberTable;
use crate::solver;
use crate::sparse_views::{Part, SparseColumns, SparseValues};
use gana_core::{Number, PackedSparse, Reduction};
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict, PyList, PySequenceMethods};
use std::sync::Arc;

mod formulation;
use formulation::{Formulation, SolverSession};
mod model;
use model::Model;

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
pub(crate) fn owner_columns(table: Option<PyRef<'_, MemberTable>>) -> PyResult<Option<Vec<usize>>> {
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
    pub(crate) inner: Arc<PackedSparse>,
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

    #[staticmethod]
    fn from_parts(
        py: Python<'_>,
        columns: usize,
        data: Vec<Py<PyAny>>,
        indices: Vec<usize>,
        indptr: Vec<usize>,
        rhs: Vec<Py<PyAny>>,
    ) -> PyResult<Self> {
        let convert = |items: Vec<Py<PyAny>>| {
            items
                .into_iter()
                .map(|v| solver_number(v.bind(py)))
                .collect::<PyResult<Vec<_>>>()
        };
        let matrix =
            PackedSparse::from_parts(columns, convert(data)?, indices, indptr, convert(rhs)?)
                .map_err(algebra_error)?;
        Ok(Self {
            inner: Arc::new(matrix),
            plan: None,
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

    /// Identity of the retained exact matrix, independent of Python wrappers.
    fn same_matrix(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.inner, &other.inner)
    }

    /// Coefficient-only edits keep the sparsity pattern and the original RHS.
    fn same_structure(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.inner.indptr, &other.inner.indptr)
            && Arc::ptr_eq(&self.inner.indices, &other.inner.indices)
            && Arc::ptr_eq(&self.inner.rhs, &other.inner.rhs)
    }

    #[pyo3(signature = (previous=None))]
    fn without_zeros(&self, previous: Option<&Self>) -> Self {
        let filtered = self.inner.without_zeros(previous.map(|p| p.inner.as_ref()));
        Self {
            inner: Arc::new(filtered),
            plan: None,
        }
    }

    fn nonzeros(&self) -> usize {
        self.inner.data.iter().filter(|v| v.real() != 0.).count()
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
        let labels = gana_core::SolverColumns::prefixes(
            kinds,
            self.inner.indices.iter().chain(objective),
            false,
        )
        .map_err(algebra_error)?;
        Ok(PyBytes::new(py, &labels))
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
    #[pyo3(signature=(reasons,theta=None))]
    fn equations<'py>(
        &self,
        py: Python<'py>,
        reasons: Vec<u8>,
        theta: Option<&Self>,
    ) -> PyResult<Bound<'py, pyo3::types::PyDict>> {
        use gana_core::derived::Axis;
        let rows = Axis::Packed(&self.inner)
            .equations(theta.map(|t| Axis::Packed(&t.inner)), &reasons)
            .map_err(algebra_error)?;
        crate::derived::export_equations(py, rows)
    }

    /// List repetition fills zero slots inside Python without a Rust object
    /// vector and a second per-cell conversion. Repeat once per row so mutable
    /// rows never alias; only immutable integer zeros are shared.
    #[pyo3(signature=(window=None))]
    fn dense<'py>(
        &self,
        py: Python<'py>,
        window: Option<(usize, usize)>,
    ) -> PyResult<Bound<'py, PyList>> {
        let (start, end) = window.unwrap_or((0, self.inner.rhs.len()));
        if start > end || end > self.inner.rhs.len() {
            return Err(algebra_error(gana_core::AlgebraError::Index));
        }
        let zero = PyList::new(py, [0_i64])?;
        let result = PyList::empty(py);
        for n in start..end {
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

pub(crate) fn reduction_buffers(py: Python<'_>, result: Reduction) -> PyResult<Bound<'_, PyList>> {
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
