//! Read-only solver buffers, separate from detached public matrix exports.

use crate::affine::{algebra_error, export_number};
use gana_core::{AlgebraError, NumberBuffer, Sparse};
use pyo3::basic::CompareOp;
use pyo3::exceptions::PyIndexError;
use pyo3::prelude::*;
use pyo3::types::{PyList, PySlice};
use std::sync::Arc;

/// Compact numeric kinds after the checked core compiler completes.
pub(crate) struct SolverRows {
    pub columns: usize,
    pub data: NumberBuffer,
    pub rhs: NumberBuffer,
    pub indices: Vec<usize>,
    pub indptr: Vec<usize>,
}

impl From<Sparse> for SolverRows {
    fn from(source: Sparse) -> Self {
        Self {
            columns: source.columns,
            data: NumberBuffer::new(source.data),
            rhs: NumberBuffer::new(source.rhs),
            indices: source.indices,
            indptr: source.indptr,
        }
    }
}

impl SolverRows {
    pub fn reserved_bytes(&self) -> usize {
        (self.indices.capacity() + self.indptr.capacity()) * size_of::<usize>()
            + self.data.reserved_bytes()
            + self.rhs.reserved_bytes()
    }
}

#[derive(Clone, Copy)]
pub(crate) enum Part {
    Data,
    Indices,
    Indptr,
    Rhs,
}

/// Solver snapshots share native buffers without one Python object per entry.
#[pyclass(frozen, sequence, module = "gana._native")]
pub(crate) struct SparseValues {
    inner: Arc<SolverRows>,
    part: Part,
}

impl SparseValues {
    pub(crate) fn new(inner: Arc<SolverRows>, part: Part) -> Self {
        Self { inner, part }
    }

    fn value(&self, py: Python<'_>, n: usize) -> PyResult<Py<PyAny>> {
        match self.part {
            Part::Data => export_number(py, self.inner.data.at(n)),
            Part::Rhs => export_number(py, self.inner.rhs.at(n)),
            Part::Indices => Ok(self.inner.indices[n].into_pyobject(py)?.into_any().unbind()),
            Part::Indptr => Ok(self.inner.indptr[n].into_pyobject(py)?.into_any().unbind()),
        }
    }
}

#[pymethods]
impl SparseValues {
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
    inner: Arc<SolverRows>,
    starts: Vec<usize>,
    entries: Vec<(usize, usize)>,
}

impl SparseColumns {
    pub(crate) fn new(inner: Arc<SolverRows>, rows: Vec<usize>) -> PyResult<Self> {
        let mut starts = vec![0usize; inner.columns + 1];
        for row in &rows {
            let span = Self::span(&inner, *row)?;
            for position in span {
                starts[inner.indices[position] + 1] += 1;
            }
        }
        for n in 1..starts.len() {
            starts[n] += starts[n - 1];
        }
        let mut next = starts[..inner.columns].to_vec();
        let mut entries = vec![(0, 0); starts[inner.columns]];
        for row in rows {
            for position in Self::span(&inner, row)? {
                let column = inner.indices[position];
                entries[next[column]] = (row, position);
                next[column] += 1;
            }
        }
        Ok(Self {
            inner,
            starts,
            entries,
        })
    }

    fn span(inner: &SolverRows, row: usize) -> PyResult<std::ops::Range<usize>> {
        let start = inner
            .indptr
            .get(row)
            .ok_or_else(|| algebra_error(AlgebraError::Index))?;
        let end = inner
            .indptr
            .get(row + 1)
            .ok_or_else(|| algebra_error(AlgebraError::Index))?;
        Ok(*start..*end)
    }
}

#[pymethods]
impl SparseColumns {
    fn __getitem__(&self, py: Python<'_>, column: usize) -> PyResult<Vec<(usize, Py<PyAny>)>> {
        if column >= self.inner.columns {
            return Err(algebra_error(AlgebraError::Index));
        }
        self.entries[self.starts[column]..self.starts[column + 1]]
            .iter()
            .map(|(row, position)| Ok((*row, export_number(py, self.inner.data.at(*position))?)))
            .collect()
    }
}
