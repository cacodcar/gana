//! Read-only sparse views and detached buffers for SciPy and solver exports.

use crate::affine::{algebra_error, export_number};
use gana_core::{AlgebraError, Indices, Number, PackedSparse};
use pyo3::basic::CompareOp;
use pyo3::exceptions::{PyIndexError, PyOverflowError};
use pyo3::prelude::*;
use pyo3::types::{PyByteArray, PyList, PySlice};
use std::sync::Arc;

#[derive(Clone, Copy, PartialEq)]
pub(crate) enum Part {
    Data,
    Indices,
    Indptr,
    Rhs,
}

/// Solver snapshots share native buffers without one Python object per entry.
#[pyclass(frozen, sequence, module = "gana._native")]
pub(crate) struct SparseValues {
    inner: Arc<PackedSparse>,
    part: Part,
}

impl SparseValues {
    pub(crate) fn new(inner: Arc<PackedSparse>, part: Part) -> Self {
        Self { inner, part }
    }

    pub(crate) fn matches(&self, source: &Arc<PackedSparse>, part: Part) -> bool {
        self.part == part && Arc::ptr_eq(&self.inner, source)
    }

    fn value(&self, py: Python<'_>, n: usize) -> PyResult<Py<PyAny>> {
        match self.part {
            Part::Data => export_number(py, self.inner.data.at(n)),
            Part::Rhs => export_number(py, self.inner.rhs.at(n)),
            Part::Indices => Ok(self
                .inner
                .indices
                .at(n)
                .into_pyobject(py)?
                .into_any()
                .unbind()),
            Part::Indptr => Ok(self
                .inner
                .indptr
                .at(n)
                .into_pyobject(py)?
                .into_any()
                .unbind()),
        }
    }
}

/// PyByteArray lengths must fit Python's signed size even after scaling.
pub(crate) fn buffer_len(count: usize, width: usize) -> PyResult<usize> {
    count
        .checked_mul(width)
        .filter(|&bytes| bytes <= isize::MAX as usize)
        .ok_or_else(|| PyOverflowError::new_err("Sparse buffer exceeds Python size limit"))
}

fn doubles<'py>(
    py: Python<'py>,
    values: impl ExactSizeIterator<Item = Number>,
) -> PyResult<Bound<'py, PyByteArray>> {
    PyByteArray::new_with(py, buffer_len(values.len(), 8)?, |buffer| {
        for (target, value) in buffer.chunks_exact_mut(8).zip(values) {
            target.copy_from_slice(&value.real().to_ne_bytes());
        }
        Ok(())
    })
}

fn indices<'py>(
    py: Python<'py>,
    values: &Indices,
    wide: bool,
) -> PyResult<Bound<'py, PyByteArray>> {
    let width = if wide { 8 } else { 4 };
    PyByteArray::new_with(py, buffer_len(values.len(), width)?, |buffer| {
        for (target, value) in buffer.chunks_exact_mut(width).zip(values.iter()) {
            if wide {
                let index = i64::try_from(value)
                    .map_err(|_| PyOverflowError::new_err("Sparse index exceeds int64"))?;
                target.copy_from_slice(&index.to_ne_bytes());
            } else {
                let index = i32::try_from(value)
                    .map_err(|_| PyOverflowError::new_err("Solver index exceeds int32"))?;
                target.copy_from_slice(&index.to_ne_bytes());
            }
        }
        Ok(())
    })
}

#[pymethods]
impl SparseValues {
    /// Detached native-endian f64 values or checked signed indices for NumPy.
    #[pyo3(signature = (*, wide_indices=false))]
    fn solver_buffer<'py>(
        &self,
        py: Python<'py>,
        wide_indices: bool,
    ) -> PyResult<Bound<'py, PyByteArray>> {
        match self.part {
            Part::Data => doubles(py, self.inner.data.iter()),
            Part::Rhs => doubles(py, self.inner.rhs.iter()),
            Part::Indices => indices(py, &self.inner.indices, wide_indices),
            Part::Indptr => indices(py, &self.inner.indptr, wide_indices),
        }
    }

    fn __len__(&self) -> usize {
        match self.part {
            Part::Data => self.inner.data.len(),
            Part::Rhs => self.inner.rhs.len(),
            Part::Indices => self.inner.indices.len(),
            Part::Indptr => self.inner.indptr.len(),
        }
    }

    /// Explicit comparisons retain list semantics, including exact numeric equality.
    fn __richcmp__(
        &self,
        py: Python<'_>,
        other: &Bound<'_, PyAny>,
        op: CompareOp,
    ) -> PyResult<Py<PyAny>> {
        let values = (0..self.__len__())
            .map(|n| self.value(py, n))
            .collect::<PyResult<Vec<_>>>()?;
        let left = PyList::new(py, values)?;
        let right = if let Ok(view) = other.extract::<PyRef<'_, Self>>() {
            if std::ptr::eq(self, &*view) {
                left.clone().into_any()
            } else {
                let values = (0..view.__len__())
                    .map(|n| view.value(py, n))
                    .collect::<PyResult<Vec<_>>>()?;
                PyList::new(py, values)?.into_any()
            }
        } else {
            other.clone()
        };
        Ok(left.rich_compare(&right, op)?.unbind())
    }

    /// Scalar reads decode one value; explicit slices return detached lists.
    fn __getitem__(&self, py: Python<'_>, key: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        let len = self.__len__() as isize;
        if let Ok(slice) = key.cast::<PySlice>() {
            let indices = slice.indices(len)?;
            let values = (0..indices.slicelength)
                .map(|n| self.value(py, (indices.start + n as isize * indices.step) as usize))
                .collect::<PyResult<Vec<_>>>()?;
            return Ok(PyList::new(py, values)?.into_any().unbind());
        }
        let mut n: isize = key.extract()?;
        if n < 0 {
            n += len;
        }
        if n < 0 || n >= len {
            return Err(PyIndexError::new_err("sparse position out of range"));
        }
        self.value(py, n as usize)
    }
}

/// Column order stores native row/position pairs, rather than Python tuples.
#[pyclass(frozen, module = "gana._native")]
pub(crate) struct SparseColumns {
    inner: Arc<PackedSparse>,
    starts: Vec<usize>,
    rows: Indices,
    positions: Indices,
}

impl SparseColumns {
    pub(crate) fn new(inner: Arc<PackedSparse>, rows: Vec<usize>) -> PyResult<Self> {
        let width = inner
            .columns
            .checked_add(1)
            .ok_or_else(|| algebra_error(AlgebraError::Overflow))?;
        let mut starts = vec![0usize; width];
        for row in &rows {
            let span = Self::span(&inner, *row)?;
            for position in span {
                starts[inner.indices.at(position) + 1] += 1;
            }
        }
        for n in 1..starts.len() {
            starts[n] += starts[n - 1];
        }
        let mut next = starts[..inner.columns].to_vec();
        let mut row_ids = Indices::zeros(starts[inner.columns]);
        let mut positions = Indices::zeros(starts[inner.columns]);
        for row in rows {
            for position in Self::span(&inner, row)? {
                let column = inner.indices.at(position);
                row_ids.set(next[column], row);
                positions.set(next[column], position);
                next[column] += 1;
            }
        }
        Ok(Self {
            inner,
            starts,
            rows: row_ids,
            positions,
        })
    }

    fn span(inner: &PackedSparse, row: usize) -> PyResult<std::ops::Range<usize>> {
        if row >= inner.rhs.len() {
            return Err(algebra_error(AlgebraError::Index));
        }
        Ok(inner.indptr.at(row)..inner.indptr.at(row + 1))
    }
}

#[pymethods]
impl SparseColumns {
    fn __getitem__(&self, py: Python<'_>, column: usize) -> PyResult<Vec<(usize, Py<PyAny>)>> {
        if column >= self.inner.columns {
            return Err(algebra_error(AlgebraError::Index));
        }
        (self.starts[column]..self.starts[column + 1])
            .map(|n| {
                Ok((
                    self.rows.at(n),
                    export_number(py, self.inner.data.at(self.positions.at(n)))?,
                ))
            })
            .collect()
    }
}
