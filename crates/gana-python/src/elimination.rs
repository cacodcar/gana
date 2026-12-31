//! Transfer original scalars to the shared elimination and certificate engine.
use crate::{
    affine::algebra_error,
    reduction::{export_plan, InputRow},
};
use gana_core::{ExactEquation, ExactEquations, ExactProof, Fact, Scalar};
use pyo3::{
    prelude::*,
    types::{PyDict, PyTuple},
};

pub(crate) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<Auxiliary>()?;
    module.add_function(wrap_pyfunction!(verify_multipliers, module)?)?;
    module.add_function(wrap_pyfunction!(eliminate_rows, module)?)
}

fn scalar(value: &Bound<'_, PyAny>) -> PyResult<Scalar> {
    if let Ok(n) = crate::evaluation::scalar(value) {
        return Ok(n);
    }
    // Numeric subclasses and external integral buffers can expose their
    // exact integer index or the stored rational, without float conversion.
    if let Ok(n) = value.extract::<i128>() {
        return Ok(Scalar::Small(n));
    }
    if let Ok(n) = value.extract() {
        return Ok(Scalar::Integer(n));
    }
    if value.hasattr("as_integer_ratio")? {
        let (n, d) = value.call_method0("as_integer_ratio")?.extract()?;
        if d == 0.into() {
            return Err(algebra_error(gana_core::AlgebraError::InvalidScale));
        }
        return Ok(Scalar::Rational(num_rational::BigRational::new(n, d)));
    }
    Err(pyo3::exceptions::PyTypeError::new_err(
        "Expected an exact affine coefficient",
    ))
}

fn read((terms, rhs): InputRow<'_>) -> PyResult<ExactEquation> {
    let terms = terms
        .iter()
        .map(|(j, c)| Ok((j.extract()?, scalar(&c)?)))
        .collect::<PyResult<_>>()?;
    Ok((terms, scalar(&rhs)?))
}

type Proposed = Vec<(u8, usize, Py<PyTuple>)>;
type Problem = (Vec<f64>, Vec<Vec<f64>>, Vec<f64>);

#[pyclass(frozen, module = "gana._native")]
struct Auxiliary(gana_core::Auxiliary);

#[pymethods]
impl Auxiliary {
    #[new]
    fn new(
        rows: &Bound<'_, PyDict>,
        equalities: Vec<usize>,
        lower: Vec<f64>,
        upper: Vec<f64>,
        target: usize,
    ) -> PyResult<Self> {
        let rows = equations(rows)?;
        gana_core::Auxiliary::from_exact(
            rows,
            &equalities.into_iter().collect(),
            &lower,
            &upper,
            target,
        )
        .map(Self)
        .ok_or_else(|| algebra_error(gana_core::AlgebraError::Overflow))
    }

    fn inputs(&self) -> Problem {
        (
            self.0.objective.clone(),
            self.0.matrix.clone(),
            self.0.target.clone(),
        )
    }

    fn verify(&self, py: Python<'_>, weights: Vec<f64>) -> PyResult<Option<Proposed>> {
        self.0
            .verify_exact(&weights)
            .map(|proof| proposed(py, proof))
            .transpose()
    }
}

pub(crate) fn fact(key: Fact) -> (u8, usize) {
    match key {
        Fact::Source(i) => (0, i),
        Fact::Lower(i) => (1, i),
        Fact::Upper(i) => (2, i),
    }
}

pub(crate) fn proposed(py: Python<'_>, proof: ExactProof) -> PyResult<Proposed> {
    proof
        .into_iter()
        .map(|(key, value)| {
            let (kind, id) = fact(key);
            Ok((kind, id, value.into_raw().into_pyobject(py)?.unbind()))
        })
        .collect()
}

#[pyfunction]
fn verify_multipliers(
    py: Python<'_>,
    goal: InputRow<'_>,
    facts: Vec<InputRow<'_>>,
    weights: Vec<f64>,
) -> PyResult<Option<Proposed>> {
    let rows = facts.into_iter().map(read).collect::<PyResult<_>>()?;
    gana_core::verify_multipliers(read(goal)?, rows, &weights)
        .map(|proof| proposed(py, proof))
        .transpose()
}

pub(crate) fn equations(rows: &Bound<'_, PyDict>) -> PyResult<ExactEquations> {
    rows.iter()
        .map(|(i, row)| Ok((i.extract()?, read(row.extract()?)?)))
        .collect()
}

#[pyfunction]
fn eliminate_rows<'py>(
    rows: &Bound<'py, PyDict>,
    goal: InputRow<'py>,
    equalities: Vec<usize>,
    flags: &[u8],
    bounds: Option<(Vec<f64>, Vec<f64>)>,
) -> PyResult<Option<Bound<'py, PyDict>>> {
    let py = rows.py();
    let rows = equations(rows)?;
    let ids = equalities.into_iter().collect();
    let Some(result) = gana_core::eliminate_exact(rows, read(goal)?, &ids, flags, bounds) else {
        return Ok(None);
    };
    export_plan(py, result).map(Some)
}
