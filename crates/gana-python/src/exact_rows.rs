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
pub(crate) struct ExactRows(pub(crate) gana_core::ExactRows);

type Tables<'py> = Vec<Option<PyRef<'py, crate::members::MemberTable>>>;
type Family<'py> = (Bound<'py, PyAny>, Vec<bool>, Tables<'py>, bool);

fn coefficients(goal: crate::reduction::InputRow<'_>) -> PyResult<(Vec<(usize, Scalar)>, Scalar)> {
    let terms = goal
        .0
        .iter()
        .map(|(j, a)| Ok((j.extract()?, scalar(&a)?)))
        .collect::<PyResult<_>>()?;
    Ok((terms, scalar(&goal.1)?))
}

fn packed_rows(
    batch: &crate::affine::AffineRows,
    theta: Vec<bool>,
    tables: Tables<'_>,
    equal: bool,
) -> PyResult<Vec<gana_core::DeclaredRow>> {
    let columns = tables
        .into_iter()
        .map(crate::sparse::owner_columns)
        .collect::<PyResult<_>>()?;
    let axes = gana_core::RelationAxes { theta, columns };
    batch
        .inner
        .values()
        .map(|row| {
            gana_core::DeclaredRow::from_expression(row, &axes, equal).map_err(algebra_error)
        })
        .collect()
}

#[pymethods]
impl ExactRows {
    /// The family order comes from the same layout as the packed matrix.
    #[staticmethod]
    fn compile(families: Vec<Family<'_>>, widths: (usize, usize)) -> PyResult<(Self, Self)> {
        let mut rows = Vec::new();
        for (source, mask, tables, equal) in families {
            if let Ok(batch) = source.cast::<crate::affine::AffineRows>() {
                rows.extend(packed_rows(&batch.borrow(), mask, tables, equal)?);
            } else {
                rows.extend(crate::regions::read_family(&source)?);
            }
        }
        let (a, f) = gana_core::ExactRows::axes(rows, widths).map_err(algebra_error)?;
        Ok((Self(a), Self(f)))
    }

    fn scaling(
        &self,
        goal: crate::reduction::InputRow<'_>,
    ) -> PyResult<gana_core::solution::Scaling> {
        Ok(self.0.scaling(&coefficients(goal)?.0))
    }

    fn solver_rows(
        &self,
        layout: &crate::derived::Layout,
        flags: &[u8],
        lower: Option<Vec<f64>>,
    ) -> PyResult<Vec<(usize, char)>> {
        self.0
            .solver_rows(&layout.0, flags, lower.as_deref())
            .map_err(algebra_error)
    }

    #[pyo3(signature=(layout,flags,bounds,goal,values,objective))]
    fn validate_point(
        &self,
        layout: &crate::derived::Layout,
        flags: &[u8],
        bounds: Option<gana_core::derived::Endpoints>,
        goal: crate::reduction::InputRow<'_>,
        values: &Bound<'_, pyo3::types::PyList>,
        objective: &Bound<'_, PyAny>,
    ) -> PyResult<()> {
        let limits = bounds
            .as_ref()
            .map(|(lo, hi)| (lo.as_slice(), hi.as_slice()));
        crate::solution::point(values, objective)?
            .validate_exact(&self.0, &layout.0, flags, limits, coefficients(goal)?)
            .map_err(crate::solution::violation)
    }

    #[pyo3(signature=(layout,flags,bounds,goal,sample,*,warning_limit=None))]
    fn diagnostics(
        &self,
        layout: &crate::derived::Layout,
        flags: &[u8],
        bounds: Option<gana_core::derived::Endpoints>,
        goal: crate::reduction::InputRow<'_>,
        sample: (Bound<'_, pyo3::types::PyList>, Bound<'_, PyAny>),
        warning_limit: Option<f64>,
    ) -> PyResult<crate::solution::Measurements> {
        let limits = bounds
            .as_ref()
            .map(|(lo, hi)| (lo.as_slice(), hi.as_slice()));
        let point = crate::solution::point(&sample.0, &sample.1)?;
        crate::solution::measurements(
            sample.0.py(),
            point.diagnostics_exact(&self.0, &layout.0, flags, limits, coefficients(goal)?),
            warning_limit,
        )
    }

    fn normalize_solution<'py>(
        &self,
        flags: &[u8],
        costs: Vec<usize>,
        include_all: bool,
        values: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, pyo3::types::PyList>> {
        let (_, ids, _) = self.0.parts();
        let (prefixes, kinds) = gana_core::solution::exact_columns(flags, ids, &costs, include_all)
            .map_err(crate::solution::error)?;
        crate::solution::normalize_solution(&prefixes, values, Some(&kinds))
    }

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

    #[pyo3(signature=(reasons,theta=None))]
    fn equations<'py>(
        &self,
        py: Python<'py>,
        reasons: Vec<u8>,
        theta: Option<&Self>,
    ) -> PyResult<Bound<'py, pyo3::types::PyDict>> {
        use gana_core::derived::Axis;
        let rows = Axis::Exact(&self.0)
            .equations(theta.map(|t| Axis::Exact(&t.0)), &reasons)
            .map_err(algebra_error)?;
        crate::derived::export_equations(py, rows)
    }

    #[pyo3(signature=(window=None))]
    fn dense(&self, py: Python<'_>, window: Option<(usize, usize)>) -> PyResult<Vec<Vector>> {
        let (start, end) = window.unwrap_or((0, self.0.shape().0));
        self.0
            .window(start, end)
            .map_err(algebra_error)?
            .into_iter()
            .map(|row| row.into_iter().map(|v| export(py, v)).collect())
            .collect()
    }
}
