//! Fold fixed coordinates without constructing Python scalar lists.

use gana_core::{substitute, Number::Real};
use pyo3::{buffer::PyBuffer, exceptions::PyValueError, prelude::*, types::PyByteArray};

#[pyfunction]
pub fn fixed_values<'py>(
    py: Python<'py>,
    base: PyBuffer<f64>,
    matrix: PyBuffer<f64>,
    point: PyBuffer<f64>,
    subtract: bool,
) -> PyResult<Bound<'py, PyByteArray>> {
    let invalid = || PyValueError::new_err("Expected aligned contiguous fixed-axis inputs");
    if matrix.shape() != [base.item_count(), point.item_count()] {
        return Err(invalid());
    }
    let base = base.as_slice(py).ok_or_else(invalid)?;
    let matrix = matrix.as_slice(py).ok_or_else(invalid)?;
    let point = point.as_slice(py).ok_or_else(invalid)?;
    let sign = if subtract { -1.0 } else { 1.0 };
    PyByteArray::new_with(py, std::mem::size_of_val(base), |output| {
        for (i, bytes) in output.chunks_exact_mut(8).enumerate() {
            let terms = point.iter().enumerate().map(|(j, v)| {
                (
                    Real(sign * matrix[i * point.len() + j].get()),
                    Real(v.get()),
                )
            });
            let result = substitute(Real(base[i].get()), terms).map_err(|_| {
                PyValueError::new_err(format!("Nonfinite fixed-axis result at position {i}"))
            })?;
            bytes.copy_from_slice(&result.real().to_ne_bytes());
        }
        Ok(())
    })
}

type Pair = (Py<PyAny>, Py<PyAny>);
#[pyclass(frozen, module = "gana._native")]
pub struct FixedAxes(gana_core::FixedAxes);

#[pymethods]
impl FixedAxes {
    #[new]
    fn new(py: Python<'_>, bounds: Vec<Pair>) -> PyResult<Self> {
        use crate::evaluation::scalar;
        let pairs = bounds
            .into_iter()
            .map(|(lo, hi)| Ok((scalar(lo.bind(py))?, scalar(hi.bind(py))?)))
            .collect::<PyResult<_>>()?;
        gana_core::FixedAxes::from_bounds(pairs)
            .map(Self)
            .map_err(crate::affine::algebra_error)
    }
    fn point(&self) -> Vec<f64> {
        self.0.point().to_vec()
    }
    fn columns(&self) -> Vec<usize> {
        self.0.columns().to_vec()
    }
    fn retained(
        &self,
        py: Python<'_>,
        domain: PyBuffer<f64>,
        rhs: PyBuffer<f64>,
        tol: f64,
    ) -> PyResult<Option<Vec<usize>>> {
        if domain.shape() != [rhs.item_count(), self.0.columns().len()] {
            return Err(PyValueError::new_err("Expected one row per domain bound"));
        }
        self.0
            .retained(&domain.to_vec(py)?, &rhs.to_vec(py)?, tol)
            .map_err(crate::affine::algebra_error)
    }
    fn project(&self, py: Python<'_>, matrix: PyBuffer<f64>) -> PyResult<Vec<f64>> {
        let [n, width] = matrix.shape() else {
            return Err(PyValueError::new_err("Expected an affine matrix"));
        };
        if *width != self.0.point().len() {
            return Err(PyValueError::new_err("Expected one column per theta"));
        }
        self.0
            .project(&matrix.to_vec(py)?, *n)
            .map_err(crate::affine::algebra_error)
    }
    fn restrict(
        &self,
        py: Python<'_>,
        matrix: PyBuffer<f64>,
        rhs: PyBuffer<f64>,
        tol: f64,
    ) -> PyResult<Option<MapValues>> {
        let map = read_map(py, (matrix, rhs), self.0.point().len())?;
        self.0
            .restrict(&map.matrix, &map.offset, tol)
            .map(|m| m.map(|a| (a.matrix, a.offset)))
            .map_err(crate::affine::algebra_error)
    }
    fn restore_domain(&self, py: Python<'_>, reduced: Map, original: Map) -> PyResult<MapValues> {
        let reduced = read_map(py, reduced, self.0.columns().len())?;
        let original = read_map(py, original, self.0.point().len())?;
        self.0
            .restore_domain(reduced, original)
            .map(|a| (a.matrix, a.offset))
            .map_err(crate::affine::algebra_error)
    }
    fn expand(&self, py: Python<'_>, matrix: PyBuffer<f64>) -> PyResult<Vec<f64>> {
        let [rows, width] = matrix.shape() else {
            return Err(PyValueError::new_err("Expected a policy matrix"));
        };
        if *width != self.0.columns().len() {
            return Err(PyValueError::new_err("Expected one column per free axis"));
        }
        self.0
            .expand(&matrix.to_vec(py)?, *rows)
            .map_err(crate::affine::algebra_error)
    }
    fn dual(
        &self,
        py: Python<'_>,
        values: PyBuffer<f64>,
        active: Vec<usize>,
    ) -> PyResult<Vec<f64>> {
        gana_core::FixedAxes::dual(&values.to_vec(py)?, &active)
            .map_err(crate::affine::algebra_error)
    }
}

type Map = (PyBuffer<f64>, PyBuffer<f64>);
type MapValues = (Vec<f64>, Vec<f64>);
fn read_map(py: Python<'_>, (matrix, rhs): Map, width: usize) -> PyResult<gana_core::AffineMap> {
    if matrix.shape() != [rhs.item_count(), width] {
        return Err(PyValueError::new_err("Expected one row per domain bound"));
    }
    Ok(gana_core::AffineMap {
        matrix: matrix.to_vec(py)?,
        offset: rhs.to_vec(py)?,
    })
}
