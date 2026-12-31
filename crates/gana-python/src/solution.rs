//! Decode Python input once. No solution history is touched during validation.
use crate::evaluation::scalar;
use gana_core::solution::{ColumnError, Columns, Point, Violation};
use pyo3::{
    buffer::PyBuffer,
    exceptions::PyValueError,
    prelude::*,
    types::{PyDict, PyFloat, PyInt, PyList},
};

#[pyfunction]
fn decision_kinds(flags: &[u8]) -> String {
    gana_core::solution::decision_kinds(flags)
        .into_iter()
        .map(char::from)
        .collect()
}

pub(crate) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(decision_kinds, module)?)?;
    module.add_function(wrap_pyfunction!(scatter_solution, module)?)?;
    module.add_function(wrap_pyfunction!(scatter_pairs, module)?)?;
    module.add_function(wrap_pyfunction!(normalize_solution, module)?)
}

fn invalid(column: impl std::fmt::Display) -> PyErr {
    PyValueError::new_err(format!("Invalid solution entry for column {column}"))
}
fn length() -> PyErr {
    PyValueError::new_err("Solution length does not match exported columns")
}
pub(crate) fn error(err: ColumnError) -> PyErr {
    match err {
        ColumnError::Invalid(id) => invalid(id),
        ColumnError::Name(name) => PyValueError::new_err(format!(
            "Invalid solution columns: Missing exported column or unknown={name}"
        )),
        ColumnError::Missing(i) => PyValueError::new_err(format!(
            "Invalid solution columns: Missing exported column {i}"
        )),
        ColumnError::Length => length(),
    }
}
fn numerical(value: &Bound<'_, PyAny>) -> bool {
    (value.is_exact_instance_of::<PyFloat>() || value.is_exact_instance_of::<PyInt>())
        && value.extract::<f64>().is_ok_and(f64::is_finite)
}

type Entry<'py> = (i64, Bound<'py, PyAny>);

fn checked<'py>(
    py: Python<'py>,
    layout: Columns<'_>,
    pairs: impl ExactSizeIterator<Item = Entry<'py>>,
) -> PyResult<Bound<'py, PyList>> {
    if pairs.len() != layout.count() {
        return Err(length());
    }
    let ordered = layout.scatter(pairs).map_err(error)?;
    for (id, value) in ordered.iter().enumerate() {
        if value.as_ref().is_some_and(|v| !numerical(v)) {
            return Err(invalid(id));
        }
    }
    PyList::new(py, ordered)
}

#[pyfunction]
fn scatter_pairs<'py>(
    py: Python<'py>,
    prefixes: &[u8],
    pairs: Vec<Entry<'py>>,
) -> PyResult<Bound<'py, PyList>> {
    checked(
        py,
        Columns::new(prefixes, None).map_err(error)?,
        pairs.into_iter(),
    )
}

#[pyfunction]
fn scatter_solution<'py>(
    prefixes: &[u8],
    columns: PyBuffer<i32>,
    values: &Bound<'py, PyList>,
) -> PyResult<Bound<'py, PyList>> {
    let py = values.py();
    let ids = columns
        .as_slice(py)
        .filter(|_| columns.dimensions() == 1)
        .ok_or_else(|| PyValueError::new_err("Expected a contiguous vector of column IDs"))?;
    if ids.len() != values.len() {
        return Err(length());
    }
    let layout = Columns::new(prefixes, None).map_err(error)?;
    if ids.len() == prefixes.len()
        && layout.count() == ids.len()
        && ids.iter().enumerate().all(|(i, n)| n.get() as usize == i)
    {
        for (i, v) in values.iter().enumerate() {
            if !numerical(&v) {
                return Err(invalid(i));
            }
        }
        return Ok(values.get_slice(0, ids.len()));
    }
    checked(
        py,
        layout,
        ids.iter().map(|v| i64::from(v.get())).zip(values.iter()),
    )
}

/// Keep exact Python values for legacy callers including Fraction inputs.
#[pyfunction]
#[pyo3(signature=(prefixes, values, kinds=None))]
pub(crate) fn normalize_solution<'py>(
    prefixes: &[u8],
    values: &Bound<'py, PyAny>,
    kinds: Option<&[u8]>,
) -> PyResult<Bound<'py, PyList>> {
    let layout = Columns::new(prefixes, kinds).map_err(error)?;
    let ordered = if let Ok(named) = values.cast::<PyDict>() {
        let mut pairs = Vec::with_capacity(named.len());
        for (key, value) in named.iter() {
            let name = key
                .extract::<String>()
                .map_err(|_| PyValueError::new_err("Invalid solution columns"))?;
            let id = layout.named(&name).map_err(error)?;
            pairs.push((id as i64, value));
        }
        layout.scatter(pairs)
    } else {
        let items = values.try_iter()?.collect::<PyResult<Vec<_>>>()?;
        let ids = layout.positional(items.len()).map_err(error)?;
        layout.scatter(ids.into_iter().map(i64::from).zip(items))
    }
    .map_err(error)?;
    for value in ordered.iter().flatten() {
        if value.is_none() || (kinds.is_none() && !numerical(value)) {
            return Err(violation(Violation::Nonfinite));
        }
    }
    PyList::new(values.py(), ordered)
}

pub(crate) fn violation(fault: Violation) -> PyErr {
    PyValueError::new_err(match fault {
        Violation::Shape => "Imported solution does not match the formulation".into(),
        Violation::Missing(i) => format!("Invalid solution columns: Missing exported column {i}"),
        Violation::Nonfinite => "Expected finite imported column values".into(),
        Violation::Integer(i) => format!("Expected integer value for column {i}"),
        Violation::Bound(i) => format!("Imported column {i} violates its bounds"),
        Violation::Row(i) => format!("Imported solution violates row {i}"),
        Violation::Objective => "Imported objective does not match the decisions".into(),
    })
}

pub(crate) fn point(values: &Bound<'_, PyList>, objective: &Bound<'_, PyAny>) -> PyResult<Point> {
    if !numerical(objective) {
        return Err(PyValueError::new_err("Expected finite imported objective"));
    }
    let columns = values
        .iter()
        .map(|v| {
            if v.is_none() {
                return Ok(None);
            }
            if !numerical(&v) {
                return Err(violation(Violation::Nonfinite));
            }
            scalar(&v).map(Some)
        })
        .collect::<PyResult<_>>()?;
    Point::new(columns, scalar(objective)?).map_err(violation)
}

type Peak = (f64, Option<usize>);
pub(crate) type Measurements = (Peak, Peak, Peak, Peak, Py<PyAny>, f64);

pub(crate) fn measurements(
    py: Python<'_>,
    result: Result<gana_core::solution::Residuals, Violation>,
    warning_limit: Option<f64>,
) -> PyResult<Measurements> {
    let mut r = result.map_err(violation)?;
    if let Some(limit) = warning_limit {
        r = r.for_warning(limit);
    }
    let objective = if r.objective.is_integer() {
        gana_core::Scalar::Integer(r.objective.to_integer())
    } else {
        let cost = gana_core::Scalar::Rational(r.objective);
        gana_core::Scalar::Real(cost.float().map_err(crate::affine::algebra_error)?)
    };
    let peak = |p: gana_core::solution::Peak| (p.value, p.index);
    Ok((
        peak(r.row),
        peak(r.scaled_row),
        peak(r.bound),
        peak(r.integer),
        crate::evaluation::export(py, objective)?,
        r.objective_error,
    ))
}
