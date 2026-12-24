//! Translate coordinates and numeric values at the binding boundary.
use crate::affine::{algebra_error, compensate_integers};
use gana_core::{collect_columns, evaluate, Scalar};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyFloat, PyInt};

pyo3::create_exception!(_native, UnsupportedScalar, pyo3::exceptions::PyTypeError);

type Terms = Vec<(Py<PyAny>, Py<PyAny>)>;
type Inputs = (Terms, Py<PyAny>, Terms);

pub(crate) fn scalar(value: &Bound<'_, PyAny>) -> PyResult<Scalar> {
    if value.is_exact_instance_of::<PyInt>() {
        return match value.extract::<i128>() {
            Ok(i) => Ok(Scalar::Small(i)),
            Err(_) => Ok(Scalar::Integer(value.extract()?)),
        };
    }
    if value.is_exact_instance_of::<PyFloat>() {
        return Ok(Scalar::Real(value.extract()?));
    }
    if value
        .get_type()
        .is(value.py().import("fractions")?.getattr("Fraction")?)
    {
        return fraction(value);
    }
    numpy_scalar(value)
}

fn fraction(value: &Bound<'_, PyAny>) -> PyResult<Scalar> {
    let n = value.getattr("numerator")?.extract()?;
    let d = value.getattr("denominator")?.extract()?;
    if d == 0.into() {
        return Err(pyo3::exceptions::PyZeroDivisionError::new_err(
            "Zero denominator",
        ));
    }
    Ok(Scalar::Rational(num_rational::BigRational::new(n, d)))
}

fn numpy_scalar(value: &Bound<'_, PyAny>) -> PyResult<Scalar> {
    // NumPy float64 is also a Python float subclass. Only accept actual
    // NumPy scalar types, never an arbitrary subclass with custom operators.
    let numpy = value.py().import("numpy")?;
    if value.get_type().is(numpy.getattr("float64")?) {
        return Ok(Scalar::Numpy(value.extract()?));
    }
    if !value.is_instance(&numpy.getattr("generic")?)? {
        return Err(unsupported());
    }
    numpy_real(value)
}

fn numpy_real(value: &Bound<'_, PyAny>) -> PyResult<Scalar> {
    let dtype = value.getattr("dtype")?;
    if !value.get_type().is(dtype.getattr("type")?) {
        return Err(unsupported());
    }
    match dtype.getattr("kind")?.extract::<char>()? {
        'i' | 'u' => Ok(Scalar::Small(value.extract()?)),
        'f' => Ok(Scalar::Real(value.extract()?)),
        _ => Err(unsupported()),
    }
}

fn unsupported() -> PyErr {
    UnsupportedScalar::new_err("Expected int, float, Fraction or a real NumPy scalar")
}

pub(crate) fn export(py: Python<'_>, value: Scalar) -> PyResult<Py<PyAny>> {
    Ok(match value {
        Scalar::Rational(r) => py
            .import("fractions")?
            .getattr("Fraction")?
            .call1(r.into_raw())?
            .unbind(),
        Scalar::Small(i) => i.into_pyobject(py)?.into_any().unbind(),
        Scalar::Integer(i) => i.into_pyobject(py)?.into_any().unbind(),
        Scalar::Real(v) => v.into_pyobject(py)?.into_any().unbind(),
        Scalar::Numpy(v) => py
            .import("numpy")?
            .getattr("float64")?
            .call1((v,))?
            .unbind(),
    })
}

fn extract(py: Python<'_>, terms: Terms) -> PyResult<Vec<(Scalar, Scalar)>> {
    terms
        .into_iter()
        .map(|(a, x)| Ok((scalar(a.bind(py))?, scalar(x.bind(py))?)))
        .collect()
}

#[pyfunction]
fn scale_intervals(
    py: Python<'_>,
    pairs: Terms,
    factors: Vec<f64>,
    divide: bool,
) -> PyResult<Terms> {
    if pairs.len() != factors.len() {
        return Err(algebra_error(gana_core::AlgebraError::Shape));
    }
    pairs
        .into_iter()
        .zip(factors)
        .map(|((lo, hi), factor)| {
            let (a, b) =
                Scalar::interval(scalar(lo.bind(py))?, scalar(hi.bind(py))?, factor, divide)
                    .map_err(algebra_error)?;
            Ok((export(py, a)?, export(py, b)?))
        })
        .collect()
}

#[pyfunction]
fn evaluate_rows(py: Python<'_>, rows: Vec<Inputs>) -> PyResult<Vec<Py<PyAny>>> {
    let compensate = compensate_integers(py);
    rows.into_iter()
        .map(|(linear, rhs, parameters)| {
            let result = evaluate(
                extract(py, linear)?,
                scalar(rhs.bind(py))?,
                extract(py, parameters)?,
                compensate,
            )
            .map_err(algebra_error)?;
            export(py, result)
        })
        .collect()
}

#[pyfunction]
fn column_sums<'py>(
    py: Python<'py>,
    terms: Vec<(Option<usize>, Py<PyAny>)>,
) -> PyResult<Bound<'py, PyDict>> {
    let values = terms
        .into_iter()
        .map(|(k, v)| Ok((k, scalar(v.bind(py))?)))
        .collect::<PyResult<Vec<_>>>()?;
    let result = PyDict::new(py);
    for (k, v) in collect_columns(values).map_err(algebra_error)? {
        result.set_item(k, export(py, v)?)?;
    }
    Ok(result)
}

/// Preserve exact integers and the sign of floating zero in both directions.
#[pyfunction]
fn orient_value(value: &Bound<'_, PyAny>, maximize: bool) -> PyResult<Py<PyAny>> {
    use gana_core::ObjectiveSense::{Maximize, Minimize};
    let sense = if maximize { Maximize } else { Minimize };
    export(value.py(), scalar(value)?.orient(sense))
}

pub fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add(
        "UnsupportedScalar",
        module.py().get_type::<UnsupportedScalar>(),
    )?;
    module.add_function(wrap_pyfunction!(combine_terms, module)?)?;
    module.add_function(wrap_pyfunction!(orient_value, module)?)?;
    module.add_function(wrap_pyfunction!(scale_intervals, module)?)?;
    module.add_function(wrap_pyfunction!(evaluate_rows, module)?)?;
    module.add_function(wrap_pyfunction!(column_sums, module)?)
}

type Occurrences<'py> = Vec<Bound<'py, PyAny>>;
type Detached = (Vec<Py<PyAny>>, Py<PyAny>);

#[pyfunction]
#[pyo3(signature=(left,base,right,rhs,factor))]
fn combine_terms<'py>(
    py: Python<'py>,
    left: Occurrences<'py>,
    base: Option<&Bound<'py, PyAny>>,
    right: Occurrences<'py>,
    rhs: &Bound<'py, PyAny>,
    factor: &Bound<'py, PyAny>,
) -> PyResult<Detached> {
    let values =
        |entries: Occurrences<'py>| entries.iter().map(scalar).collect::<PyResult<Vec<_>>>();
    let (terms, value) = gana_core::combine_terms(
        values(left)?,
        base.map(scalar).transpose()?,
        values(right)?,
        scalar(rhs)?,
        scalar(factor)?,
    )
    .map_err(algebra_error)?;
    Ok((
        terms
            .into_iter()
            .map(|v| export(py, v))
            .collect::<PyResult<_>>()?,
        export(py, value)?,
    ))
}
