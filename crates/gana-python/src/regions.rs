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

/// Both column spaces belong to the same captured registration.
#[derive(FromPyObject)]
pub(crate) enum Axes<'py> {
    Packed(
        PyRef<'py, crate::sparse::SparseRows>,
        PyRef<'py, crate::sparse::SparseRows>,
        PyRef<'py, crate::derived::Layout>,
    ),
    Exact(
        PyRef<'py, crate::exact_rows::ExactRows>,
        PyRef<'py, crate::exact_rows::ExactRows>,
        PyRef<'py, crate::derived::Layout>,
    ),
}
impl Axes<'_> {
    pub(crate) fn rows(self, selection: gana_core::RowSelection) -> PyResult<Vec<DeclaredRow>> {
        use gana_core::derived::Axis;
        match self {
            Self::Packed(x, t, layout) => DeclaredRow::capture(
                Axis::Packed(&x.inner),
                Axis::Packed(&t.inner),
                &layout.0,
                selection,
            ),
            Self::Exact(x, t, layout) => {
                DeclaredRow::capture(Axis::Exact(&x.0), Axis::Exact(&t.0), &layout.0, selection)
            }
        }
        .map_err(error)
    }
}

fn original(
    rows: &Bound<'_, PyAny>,
    selection: gana_core::RowSelection,
) -> PyResult<Vec<DeclaredRow>> {
    if rows.is_instance_of::<pyo3::types::PyTuple>() {
        rows.extract::<Axes<'_>>()?.rows(selection)
    } else {
        decode(rows.py(), rows.extract()?)
    }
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

fn occurrences(row: &Bound<'_, PyAny>, ids: &str, data: &str) -> PyResult<Vec<(usize, Scalar)>> {
    let columns: Vec<usize> = row.getattr(ids)?.extract()?;
    let values: Vec<Bound<'_, PyAny>> = row.getattr(data)?.extract()?;
    if columns.len() != values.len() {
        return Err(crate::affine::algebra_error(gana_core::AlgebraError::Shape));
    }
    columns
        .into_iter()
        .zip(values)
        .map(|(j, v)| Ok((j, number(&v)?)))
        .collect()
}

/// Exposed rows retain their Python identities. Read both sets of
/// coefficients in one traversal, before publishing either axis.
pub(crate) fn read_family(family: &Bound<'_, PyAny>) -> PyResult<Vec<DeclaredRow>> {
    family
        .try_iter()?
        .map(|row| {
            let row = row?;
            Ok(DeclaredRow {
                decisions: occurrences(&row, "P", "A")?,
                rhs: number(&row.getattr("B")?)?,
                parameters: occurrences(&row, "Z", "F")?,
                equal: row.getattr("eq")?.extract()?,
            })
        })
        .collect()
}

#[pyfunction]
fn exposed_batch(family: &Bound<'_, PyAny>) -> PyResult<crate::affine::AffineRows> {
    DeclaredRow::batch(read_family(family)?)
        .map(crate::affine::AffineRows::wrap)
        .map_err(crate::affine::algebra_error)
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
    rows: &Bound<'_, PyAny>,
    axes: usize,
    nonnegative: &[u8],
    effective: Option<Values>,
) -> PyResult<PlainMatrices> {
    let data = PlainRows::compile(
        original(rows, gana_core::RowSelection::All)?,
        axes,
        nonnegative,
        effective,
    )
    .map_err(error)?;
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
fn policy_domain(domain: &Bound<'_, PyAny>, rows: &Bound<'_, PyAny>) -> PyResult<Values> {
    let map = Projection::policy_domain(
        &crate::theta::limits(domain)?,
        original(rows, gana_core::RowSelection::Parametric)?,
    )
    .map_err(error)?;
    Ok((map.matrix, map.offset))
}

#[pyfunction]
fn project_declared<'py>(
    py: Python<'py>,
    domain: &Bound<'_, PyAny>,
    rows: &Bound<'_, PyAny>,
    nonnegative: &[u8],
    objective: (Vec<f64>, f64),
    effective: Option<Values>,
    lift: Option<Lift>,
) -> PyResult<Bound<'py, PyDict>> {
    let projection = Projection::declared(
        original(rows, gana_core::RowSelection::All)?,
        nonnegative,
        effective,
        objective.0,
        objective.1,
        &crate::theta::limits(domain)?,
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
    module.add_class::<crate::projection::PriceLift>()?;
    module.add_function(wrap_pyfunction!(project_declared, module)?)?;
    module.add_function(wrap_pyfunction!(price_parts, module)?)?;
    module.add_function(wrap_pyfunction!(price_products, module)?)?;
    module.add_function(wrap_pyfunction!(price_objective, module)?)
}

pub fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    register_policy(module)?;
    register_prices(module)?;
    module.add_function(wrap_pyfunction!(exposed_batch, module)?)?;
    module.add_function(wrap_pyfunction!(declared_batch, module)?)?;
    module.add_function(wrap_pyfunction!(plain_rows, module)?)?;
    module.add_function(wrap_pyfunction!(theta_box, module)?)
}
