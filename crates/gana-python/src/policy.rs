//! Copy solver-owned buffers once for repeated queries of a saved policy.
use crate::projection::{prices, Lift};
use gana_core::{AffineMap, Policy, PolicyError};
use pyo3::{
    buffer::PyBuffer,
    exceptions::{PyLookupError, PyValueError},
    prelude::*,
};

type Map = (PyBuffer<f64>, PyBuffer<f64>);
type Point = (Vec<f64>, f64, Vec<usize>, Vec<usize>);
type Objective = (Vec<f64>, f64, bool, Option<PyBuffer<f64>>);
fn error(e: PolicyError) -> PyErr {
    match e {
        PolicyError::Outside => PyValueError::new_err("Point is outside the parameter domain"),
        PolicyError::Uncovered => PyLookupError::new_err("No returned region covers this point"),
        PolicyError::Shape => PyValueError::new_err("Incompatible policy dimensions or values"),
    }
}
fn decode(py: Python<'_>, (matrix, offset): Map) -> PyResult<AffineMap> {
    Ok(AffineMap {
        matrix: matrix.to_vec(py)?,
        offset: offset.to_vec(py)?,
    })
}

#[pyclass(frozen, module = "gana._native")]
struct SavedPolicy(Policy);
#[pymethods]
impl SavedPolicy {
    #[new]
    fn new(
        py: Python<'_>,
        domain: Map,
        regions: Vec<(Map, Map)>,
        objective: Objective,
        accounts: Option<Lift>,
    ) -> PyResult<Self> {
        let (costs, constant, maximize, effects) = objective;
        let policy = Policy {
            domain: decode(py, domain)?,
            regions: regions
                .into_iter()
                .map(|(e, a)| Ok((decode(py, e)?, decode(py, a)?)))
                .collect::<PyResult<_>>()?,
            costs,
            constant,
            maximize,
            cost_effects: effects.map(|m| m.to_vec(py)).transpose()?,
            accounts: accounts.map(prices),
        };
        Ok(Self(policy))
    }

    fn branch(&self, region: usize, theta: Vec<f64>) -> PyResult<(f64, Vec<f64>)> {
        self.0.branch(region, &theta).map_err(error)
    }

    fn at(&self, theta: Vec<f64>, tol: f64, rtol: f64) -> PyResult<Point> {
        let p = self.0.at(&theta, tol, rtol).map_err(error)?;
        Ok((p.values, p.objective, p.ties, p.matches))
    }
}

#[pyfunction]
fn policy_values(py: Python<'_>, data: Map, theta: Vec<f64>) -> PyResult<Vec<f64>> {
    decode(py, data)?.evaluate(&theta).map_err(error)
}
#[pyfunction]
fn policy_contains(py: Python<'_>, data: Map, theta: Vec<f64>, tol: f64) -> PyResult<bool> {
    decode(py, data)?.contains(&theta, tol).map_err(error)
}
pub fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<SavedPolicy>()?;
    module.add_function(wrap_pyfunction!(policy_values, module)?)?;
    module.add_function(wrap_pyfunction!(policy_contains, module)?)
}
