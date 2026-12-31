//! Read registered intervals once per span without constructing Python members.
use crate::{
    affine::algebra_error,
    bounds::Endpoint,
    evaluation::{export, scalar},
    members::MemberTable,
};
use gana_core::{ObjectiveSense, Scalar};
use pyo3::{exceptions::PyValueError, prelude::*};

type Intervals = Vec<(Scalar, Scalar)>;
type Pair = (Py<PyAny>, Py<PyAny>);

fn decode((digits, real): &Endpoint) -> PyResult<Scalar> {
    if digits.is_empty() {
        Ok(Scalar::Real(*real))
    } else if let Ok(i) = digits.parse() {
        Ok(Scalar::Small(i))
    } else {
        digits
            .parse()
            .map(Scalar::Integer)
            .map_err(|_| PyValueError::new_err("Invalid integer endpoint"))
    }
}

#[pyclass(frozen, module = "gana._native")]
pub(crate) struct ThetaDomain(Intervals);

#[pymethods]
impl ThetaDomain {
    #[new]
    fn new(spans: Vec<(PyRef<'_, MemberTable>, usize, usize)>) -> PyResult<Self> {
        let mut pairs = Vec::new();
        for (table, start, count) in spans {
            for pair in table.intervals(start, count)? {
                pairs.push((decode(&pair.0)?, decode(&pair.1)?));
            }
        }
        Ok(Self(pairs))
    }
    fn __len__(&self) -> usize {
        self.0.len()
    }
    fn rhs(&self, py: Python<'_>) -> PyResult<Vec<Py<PyAny>>> {
        let mut values = Vec::with_capacity(2 * self.0.len());
        for (lo, hi) in &self.0 {
            values.push(export(py, hi.clone())?);
            values.push(export(py, lo.clone().orient(ObjectiveSense::Maximize))?);
        }
        Ok(values)
    }
    fn pairs(&self, py: Python<'_>) -> PyResult<Vec<Pair>> {
        self.0
            .iter()
            .map(|(lo, hi)| Ok((export(py, lo.clone())?, export(py, hi.clone())?)))
            .collect()
    }
}

/// Keep equality exact for fixed-axis substitution, even beyond 2^53.
pub(crate) fn exact(value: &Bound<'_, PyAny>) -> PyResult<Intervals> {
    if let Ok(domain) = value.cast::<ThetaDomain>() {
        return Ok(domain.get().0.clone());
    }
    let pairs: Vec<Pair> = value.extract()?;
    pairs
        .into_iter()
        .map(|(lo, hi)| Ok((scalar(lo.bind(value.py()))?, scalar(hi.bind(value.py()))?)))
        .collect()
}

pub(crate) fn limits(value: &Bound<'_, PyAny>) -> PyResult<Vec<(f64, f64)>> {
    if let Ok(domain) = value.cast::<ThetaDomain>() {
        return domain
            .get()
            .0
            .iter()
            .map(|(lo, hi)| {
                Ok((
                    lo.float().map_err(algebra_error)?,
                    hi.float().map_err(algebra_error)?,
                ))
            })
            .collect();
    }
    value.extract()
}
