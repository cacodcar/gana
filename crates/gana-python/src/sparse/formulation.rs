//! Bind a committed revision and its solver session independently of CSR construction.
use super::{reduction_buffers, SparseRows};
use crate::affine::{algebra_error, export_number};
use crate::sparse_views::SparseColumns;
use crate::{projection, solver};
use gana_core::{Number, Reduction};
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict, PyList};
use std::sync::Arc;

/// An immutable adapter revision. The public Python declarations never
/// retain the copies used to pass this formulation to a solver.
#[pyclass(frozen, module = "gana._native")]
pub(super) struct Formulation(pub(super) gana_core::Formulation);

type Metadata<'py> = (
    &'py str,
    Bound<'py, PyBytes>,
    Bound<'py, PyBytes>,
    Option<Bound<'py, PyBytes>>,
    String,
    Bound<'py, PyDict>,
    Py<PyAny>,
);

#[pymethods]
impl Formulation {
    fn scaling(&self) -> gana_core::solution::Scaling {
        self.0.scaling()
    }

    #[pyo3(signature=(values,objective,*,warning_limit=None))]
    fn diagnostics(
        &self,
        values: &Bound<'_, PyList>,
        objective: &Bound<'_, PyAny>,
        warning_limit: Option<f64>,
    ) -> PyResult<crate::solution::Measurements> {
        let point = crate::solution::point(values, objective)?;
        crate::solution::measurements(values.py(), point.diagnostics(&self.0), warning_limit)
    }

    fn validate_point(
        &self,
        values: &Bound<'_, PyList>,
        objective: &Bound<'_, PyAny>,
    ) -> PyResult<()> {
        crate::solution::point(values, objective)?
            .validate(&self.0)
            .map_err(crate::solution::violation)
    }

    /// Detach only labels and exact costs. The CSR remains owned by the revision.
    fn metadata<'py>(&'py self, py: Python<'py>) -> PyResult<Metadata<'py>> {
        let (kinds, nn) = self.0.domains();
        let (costs, offset) = self.0.objective();
        let objective = PyDict::new(py);
        for &(j, value) in costs {
            objective.set_item(j, export_number(py, value)?)?;
        }
        let session = self.0.session();
        let rows = session
            .rows()
            .map(|ids| {
                let size = crate::sparse_views::buffer_len(ids.len(), 8)?;
                PyBytes::new_with(py, size, |out| {
                    for (chunk, &id) in out.chunks_exact_mut(8).zip(ids) {
                        chunk.copy_from_slice(&(id as u64).to_ne_bytes());
                    }
                    Ok(())
                })
            })
            .transpose()?;
        Ok((
            std::str::from_utf8(kinds)?,
            PyBytes::new(py, nn),
            PyBytes::new(py, &self.0.prefixes()),
            rows,
            std::str::from_utf8(&self.0.selected_senses())?.to_owned(),
            objective,
            export_number(py, offset)?,
        ))
    }

    fn cost_vector(&self, py: Python<'_>) -> PyResult<Vec<Py<PyAny>>> {
        self.0
            .cost_vector()
            .into_iter()
            .map(|value| export_number(py, value))
            .collect()
    }

    /// Elimination stores the offset on the right-hand side of its equation.
    fn equation_goal<'py>(&self, py: Python<'py>) -> PyResult<(Bound<'py, PyDict>, Py<PyAny>)> {
        let (costs, offset) = self.0.objective();
        let terms = PyDict::new(py);
        for &(j, value) in costs {
            terms.set_item(j, export_number(py, value)?)?;
        }
        let rhs = offset
            .multiply(Number::Integer(-1))
            .map_err(algebra_error)?;
        Ok((terms, export_number(py, rhs)?))
    }

    fn shares_layout(&self, other: &Formulation) -> bool {
        self.0.shares_layout(&other.0)
    }

    fn empty_parameters(&self) -> SparseRows {
        SparseRows {
            inner: Arc::new(self.0.empty_parameters()),
            plan: None,
        }
    }

    fn senses(&self) -> PyResult<&str> {
        Ok(std::str::from_utf8(self.0.declared_senses())?)
    }

    fn selected(&self) -> Option<Vec<i32>> {
        self.0.session().columns().selection()
    }

    #[pyo3(signature=(theta, domain, lift=None))]
    fn project<'py>(
        &self,
        py: Python<'py>,
        theta: &SparseRows,
        domain: &Bound<'_, PyAny>,
        lift: Option<projection::Lift>,
    ) -> PyResult<Bound<'py, PyDict>> {
        let prices = lift.map(projection::prices);
        let result = self
            .0
            .project(
                &theta.inner,
                &crate::theta::limits(domain)?,
                prices.as_ref(),
            )
            .map_err(projection::error)?;
        projection::buffers(py, result)
    }

    fn buffers<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        solver::buffers(py, &self.0)
    }

    fn reduction<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        reduction_buffers(py, self.0.reduction().map_err(algebra_error)?)
    }

    fn crumple_with<'py>(
        &self,
        reasons: Vec<u8>,
        lower: Vec<f64>,
        upper: Vec<f64>,
        propose: &Bound<'py, PyAny>,
    ) -> PyResult<Option<Bound<'py, PyDict>>> {
        crate::reduction::certified_plan(
            &self.0,
            Reduction {
                reasons,
                lower,
                upper,
            },
            propose,
        )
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
pub(super) struct SolverSession(gana_core::SolverSession);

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
