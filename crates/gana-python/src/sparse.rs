//! Exact sparse export and explicitly requested dense Python compatibility.

use crate::affine::{algebra_error, export_number, AffineRows};
use crate::members::MemberTable;
use crate::sparse_views::{Part, SparseColumns, SparseValues};
use gana_core::{Number, PackedSparse, Reduction};
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyList, PySequenceMethods};
use std::sync::Arc;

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

/// A detached immutable compilation; Python exports cannot mutate its buffers.
#[pyclass(frozen, module = "gana._native")]
pub(crate) struct SparseRows {
    inner: Arc<PackedSparse>,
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
