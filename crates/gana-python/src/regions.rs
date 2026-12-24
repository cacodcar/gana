//! Adapt solver arrays and ordered declaration rows. The solver only proposes
//! an LP witness. Rank, substitution and acceptance live in gana-core.
use crate::{
    evaluation::{export, scalar},
    projection::{buffers, error, prices, Lift},
};
use gana_core::{
    AffineMap, DeclaredRow, EqualityRegion, EqualitySystem, PlainRows, Projection, Scalar,
};
use pyo3::{buffer::PyBuffer, prelude::*, types::PyDict};
use std::collections::BTreeMap;

type Buffer = PyBuffer<f64>;
type Map = (Buffer, Buffer);
type Values = (Vec<f64>, Vec<f64>);
type System = (Buffer, Buffer, Buffer, Vec<usize>);
type Terms = Vec<(usize, Py<PyAny>)>;
type SourceRow = (Terms, Py<PyAny>, Terms, bool);
type Limits = Vec<(f64, f64)>;

fn system(py: Python<'_>, (a, b, f, equalities): System) -> PyResult<EqualitySystem> {
    Ok(EqualitySystem {
        a: a.to_vec(py)?,
        b: b.to_vec(py)?,
        f: f.to_vec(py)?,
        equalities,
    })
}

fn map(py: Python<'_>, (matrix, offset): Map) -> PyResult<AffineMap> {
    Ok(AffineMap {
        matrix: matrix.to_vec(py)?,
        offset: offset.to_vec(py)?,
    })
}

fn values(data: &AffineMap) -> Values {
    (data.matrix.clone(), data.offset.clone())
}

#[pyclass(frozen, module = "gana._native")]
struct EqualityCandidate(EqualityRegion);

#[pymethods]
impl EqualityCandidate {
    fn inputs(&self) -> Values {
        values(&self.0.feasibility)
    }

    fn accepts(&self, point: Vec<f64>) -> bool {
        self.0.accepts(&point)
    }

    fn maps(&self) -> (Values, Values, Values) {
        (
            values(&self.0.primal),
            values(&self.0.dual),
            values(&self.0.domain),
        )
    }
}

#[pyfunction]
fn equality_candidate(
    py: Python<'_>,
    axes: usize,
    original: System,
    scaled: System,
    cost: Map,
    domain: Map,
) -> PyResult<Option<EqualityCandidate>> {
    Ok(EqualityRegion::recover(
        axes,
        &system(py, original)?,
        &system(py, scaled)?,
        &map(py, cost)?,
        map(py, domain)?,
    )
    .map(EqualityCandidate))
}

fn number(item: &Bound<'_, PyAny>) -> PyResult<Scalar> {
    match scalar(item) {
        Ok(v) => Ok(v),
        Err(_) => Ok(Scalar::Real(item.extract()?)),
    }
}

fn terms(py: Python<'_>, items: Terms) -> PyResult<Vec<(usize, Scalar)>> {
    items
        .into_iter()
        .map(|(column, value)| Ok((column, number(value.bind(py))?)))
        .collect()
}

fn decode(py: Python<'_>, rows: Vec<SourceRow>) -> PyResult<Vec<DeclaredRow>> {
    rows.into_iter()
        .map(|(a, rhs, f, equal)| {
            Ok(DeclaredRow {
                decisions: terms(py, a)?,
                rhs: number(rhs.bind(py))?,
                parameters: terms(py, f)?,
                equal,
            })
        })
        .collect()
}

#[pyfunction]
fn declared_batch(py: Python<'_>, rows: Vec<SourceRow>) -> PyResult<crate::affine::AffineRows> {
    DeclaredRow::batch(decode(py, rows)?)
        .map(crate::affine::AffineRows::wrap)
        .map_err(crate::affine::algebra_error)
}

type Vector = Vec<Py<PyAny>>;
type Matrix = Vec<Vector>;

fn vector(py: Python<'_>, values: Vec<Scalar>) -> PyResult<Vector> {
    values.into_iter().map(|v| export(py, v)).collect()
}

fn matrix(py: Python<'_>, rows: Vec<Vec<Scalar>>) -> PyResult<Matrix> {
    rows.into_iter().map(|row| vector(py, row)).collect()
}

type PlainMatrices = (Matrix, Vector, Matrix, Vec<usize>);

#[pyfunction]
fn plain_rows(
    py: Python<'_>,
    rows: Vec<SourceRow>,
    axes: usize,
    nonnegative: &[u8],
    effective: Option<Values>,
) -> PyResult<PlainMatrices> {
    let data =
        PlainRows::compile(decode(py, rows)?, axes, nonnegative, effective).map_err(error)?;
    Ok((
        matrix(py, data.a)?,
        vector(py, data.b)?,
        matrix(py, data.f)?,
        data.equalities,
    ))
}

#[pyfunction]
fn theta_box(axes: usize) -> Vec<Vec<f64>> {
    Projection::box_matrix(axes).collect()
}

#[pyfunction]
fn policy_domain(py: Python<'_>, domain: Limits, rows: Vec<SourceRow>) -> PyResult<Values> {
    let map = Projection::policy_domain(&domain, decode(py, rows)?).map_err(error)?;
    Ok((map.matrix, map.offset))
}

#[pyfunction]
fn project_declared<'py>(
    py: Python<'py>,
    domain: Limits,
    rows: Vec<SourceRow>,
    nonnegative: &[u8],
    objective: (Vec<f64>, f64),
    effective: Option<Values>,
    lift: Option<Lift>,
) -> PyResult<Bound<'py, PyDict>> {
    let projection = Projection::declared(
        decode(py, rows)?,
        nonnegative,
        effective,
        objective.0,
        objective.1,
        &domain,
        lift.map(prices).as_ref(),
    )
    .map_err(error)?;
    buffers(py, projection)
}

#[pyfunction]
fn price_parts(py: Python<'_>, lift: Lift, rows: Buffer, width: usize) -> PyResult<Values> {
    prices(lift).parts(&rows.to_vec(py)?, width).map_err(error)
}

#[pyfunction]
fn price_products(lift: Lift, coefficients: Vec<f64>) -> PyResult<BTreeMap<(usize, usize), f64>> {
    prices(lift).grouped(&coefficients).map_err(error)
}

#[pyfunction]
fn price_objective(lift: Lift, coefficients: Vec<f64>, axes: usize) -> PyResult<Vec<f64>> {
    prices(lift)
        .objective_matrix(&coefficients, axes)
        .map_err(error)
}

#[pyfunction]
fn finite_point(point: Vec<f64>, dimension: usize) -> bool {
    gana_core::finite_point(&point, dimension)
}

fn register_policy(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<EqualityCandidate>()?;
    module.add_function(wrap_pyfunction!(equality_candidate, module)?)?;
    module.add_function(wrap_pyfunction!(policy_domain, module)?)?;
    module.add_function(wrap_pyfunction!(finite_point, module)?)
}

fn register_prices(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(project_declared, module)?)?;
    module.add_function(wrap_pyfunction!(price_parts, module)?)?;
    module.add_function(wrap_pyfunction!(price_products, module)?)?;
    module.add_function(wrap_pyfunction!(price_objective, module)?)
}

pub fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    register_policy(module)?;
    register_prices(module)?;
    module.add_function(wrap_pyfunction!(declared_batch, module)?)?;
    module.add_function(wrap_pyfunction!(plain_rows, module)?)?;
    module.add_function(wrap_pyfunction!(theta_box, module)?)
}
