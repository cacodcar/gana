//! Convert Python numbers at the edges of the exact CSR compiler.

use crate::{
    affine::algebra_error,
    evaluation::{export, scalar},
};
use gana_core::Scalar;
use pyo3::prelude::*;

type Row = (Vec<(usize, Py<PyAny>)>, Py<PyAny>);
type Vector = Vec<Py<PyAny>>;
type Parts = (Vector, Vec<usize>, Vec<usize>);

fn vector(py: Python<'_>, values: &[Scalar]) -> PyResult<Vector> {
    values.iter().cloned().map(|v| export(py, v)).collect()
}

#[pyclass(frozen, module = "gana._native")]
pub(crate) struct ExactRows(gana_core::ExactRows);

#[pymethods]
impl ExactRows {
    #[new]
    fn new(py: Python<'_>, rows: Vec<Row>, columns: usize) -> PyResult<Self> {
        let rows = rows
            .into_iter()
            .map(|(terms, rhs)| {
                let values = terms
                    .into_iter()
                    .map(|(i, value)| Ok((i, scalar(value.bind(py))?)))
                    .collect::<PyResult<Vec<_>>>()?;
                Ok((values, scalar(rhs.bind(py))?))
            })
            .collect::<PyResult<Vec<_>>>()?;
        gana_core::ExactRows::new(rows, columns)
            .map(Self)
            .map_err(algebra_error)
    }

    #[getter]
    fn shape(&self) -> (usize, usize) {
        self.0.shape()
    }

    fn parts(&self, py: Python<'_>) -> PyResult<Parts> {
        let (values, indices, indptr) = self.0.parts();
        Ok((vector(py, values)?, indices.to_vec(), indptr.to_vec()))
    }

    fn rhs(&self, py: Python<'_>) -> PyResult<Vector> {
        vector(py, self.0.rhs())
    }

    fn dense(&self, py: Python<'_>) -> PyResult<Vec<Vector>> {
        self.0
            .dense()
            .map_err(algebra_error)?
            .into_iter()
            .map(|row| row.into_iter().map(|v| export(py, v)).collect())
            .collect()
    }
}
