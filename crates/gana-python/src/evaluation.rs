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
#[pyo3(signature=(lo,hi,point=None))]
fn theta_value<'py>(
    lo: Bound<'py, PyAny>,
    hi: Bound<'py, PyAny>,
    point: Option<Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyAny>> {
    let value = point.as_ref().map(scalar).transpose()?;
    scalar(&lo)?
        .point(&scalar(&hi)?, value.as_ref())
        .map_err(pyo3::exceptions::PyValueError::new_err)?;
    Ok(point.unwrap_or(lo))
}

#[pyfunction]
fn theta_shape(rows: usize, count: usize, single: bool) -> PyResult<()> {
    Scalar::theta_shape(rows, count, single).map_err(pyo3::exceptions::PyValueError::new_err)
}

/// Missing values remain unresolved. Known invalid denominators fail first.
#[pyfunction]
#[pyo3(signature=(values,divide,theta=None))]
fn check_scale(
    values: Vec<Option<f64>>,
    divide: bool,
    theta: Option<(usize, bool)>,
) -> PyResult<()> {
    use gana_core::AlgebraError;
    Scalar::check_scale(&values, divide, theta).map_err(|error| match error {
        AlgebraError::ZeroDivisor => {
            pyo3::exceptions::PyZeroDivisionError::new_err("Division by zero")
        }
        AlgebraError::Shape => pyo3::exceptions::PyValueError::new_err(
            "Theta scaling requires one coefficient per interval",
        ),
        _ => pyo3::exceptions::PyValueError::new_err("Theta scaling requires finite coefficients"),
    })
}

#[pyfunction]
fn theta_factors(rows: usize, values: Vec<f64>, single: bool) -> PyResult<Vec<f64>> {
    Scalar::theta_factors(rows, &values, single)
        .map_err(pyo3::exceptions::PyValueError::new_err)?;
    Ok(if single {
        vec![values[0]; rows]
    } else {
        values
    })
}

#[pyfunction]
#[pyo3(signature = (pairs, factors, divide, digits=None))]
fn scale_intervals(
    py: Python<'_>,
    pairs: Terms,
    factors: Vec<f64>,
    divide: bool,
    digits: Option<Vec<gana_core::axes::Digit>>,
) -> PyResult<Terms> {
    Scalar::scale_intervals(
        extract(py, pairs)?,
        &factors,
        digits.as_deref().unwrap_or_default(),
        divide,
    )
    .map_err(algebra_error)?
    .into_iter()
    .map(|(a, b)| Ok((export(py, a)?, export(py, b)?)))
    .collect()
}

/// A short-lived plan never holds Python owners or solution objects.
#[pyclass(frozen, module = "gana._native")]
struct EvaluationPlan(gana_core::EvaluationPlan);

#[pymethods]
impl EvaluationPlan {
    #[new]
    fn new(batch: &crate::affine::AffineRows) -> Self {
        Self(gana_core::EvaluationPlan::new(&batch.inner))
    }
    fn members(&self) -> Vec<(usize, Vec<usize>)> {
        self.0.members().to_vec()
    }
}

type Arguments = Vec<(bool, Vec<Py<PyAny>>)>;
fn arguments(py: Python<'_>, rows: Arguments) -> PyResult<Vec<(bool, Vec<Scalar>)>> {
    rows.into_iter()
        .map(|(theta, values)| {
            let values = values
                .iter()
                .map(|x| scalar(x.bind(py)))
                .collect::<PyResult<Vec<_>>>()?;
            Ok((theta, values))
        })
        .collect()
}

#[pyfunction]
fn evaluate_rows(py: Python<'_>, rows: &Bound<'_, PyAny>) -> PyResult<Vec<Py<PyAny>>> {
    if let Ok((plan, rows)) = rows.extract::<(PyRef<'_, EvaluationPlan>, Bound<'_, PyAny>)>() {
        let values = arguments(py, rows.extract()?)?;
        return plan
            .0
            .evaluate(&values, compensate_integers(py))
            .map_err(algebra_error)?
            .into_iter()
            .map(|v| export(py, v))
            .collect();
    }
    let rows = rows.extract::<Vec<Inputs>>()?;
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

type Offsets = Vec<Option<Py<PyAny>>>;
type Subtotal = (usize, Vec<usize>, Py<PyAny>);

fn groups(
    table: Option<&crate::members::MemberTable>,
    axis: Option<usize>,
) -> PyResult<Option<Vec<Vec<usize>>>> {
    match (table, axis) {
        (Some(table), Some(axis)) => Ok(Some(table.group_axis(axis)?.rows)),
        (None, None) => Ok(None),
        _ => Err(algebra_error(gana_core::AlgebraError::Shape)),
    }
}

#[pyfunction]
#[pyo3(signature=(offsets,table,axis,keep_empty))]
fn subtotals(
    py: Python<'_>,
    offsets: Offsets,
    table: Option<&crate::members::MemberTable>,
    axis: Option<usize>,
    keep_empty: bool,
) -> PyResult<Vec<Subtotal>> {
    let groups = groups(table, axis)?;
    let offsets = offsets
        .iter()
        .map(|v| v.as_ref().map(|n| scalar(n.bind(py))).transpose())
        .collect::<PyResult<Vec<_>>>()?;
    gana_core::subtotals(&offsets, groups, keep_empty, compensate_integers(py))
        .map_err(algebra_error)?
        .into_iter()
        .map(|group| {
            Ok((
                group.representative,
                group.positions,
                export(py, group.rhs)?,
            ))
        })
        .collect()
}

pub fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add(
        "UnsupportedScalar",
        module.py().get_type::<UnsupportedScalar>(),
    )?;
    module.add_function(wrap_pyfunction!(theta_value, module)?)?;
    module.add_function(wrap_pyfunction!(theta_shape, module)?)?;
    module.add_function(wrap_pyfunction!(check_scale, module)?)?;
    module.add_function(wrap_pyfunction!(theta_factors, module)?)?;
    module.add_function(wrap_pyfunction!(subtotals, module)?)?;
    module.add_function(wrap_pyfunction!(combine_values, module)?)?;
    module.add_function(wrap_pyfunction!(combine_terms, module)?)?;
    module.add_function(wrap_pyfunction!(gather_terms, module)?)?;
    module.add_function(wrap_pyfunction!(orient_value, module)?)?;
    module.add_function(wrap_pyfunction!(scale_intervals, module)?)?;
    module.add_class::<EvaluationPlan>()?;
    module.add_function(wrap_pyfunction!(evaluate_rows, module)?)?;
    module.add_function(wrap_pyfunction!(column_sums, module)?)
}

type Occurrences<'py> = Vec<Bound<'py, PyAny>>;
type Detached = (Vec<Py<PyAny>>, Py<PyAny>);

#[pyfunction]
#[pyo3(signature=(left,base,right,rhs,factor))]
fn combine_values<'py>(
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

type Side<'py> = (char, Bound<'py, PyAny>);
type Values = Vec<Py<PyAny>>;
type Label = (Py<PyAny>, Py<PyAny>);
type Theta = (Py<PyAny>, Py<PyAny>, Py<PyAny>);
type Joined = (Values, Py<PyAny>, Vec<Theta>);

/// Detach the two numerical axes without losing the identity of a repeated
/// theta occurrence. No Python object enters the arithmetic in gana-core.
fn unpack_row(value: &Bound<'_, PyAny>, labels: &mut Vec<Label>) -> PyResult<gana_core::Operand> {
    let a: Occurrences<'_> = value.getattr("A")?.extract()?;
    let b = value.getattr("B")?;
    let rhs = if b.is_truthy()? {
        scalar(&b)?
    } else {
        Scalar::Small(0)
    };
    let t: Vec<Theta> = value.getattr("_theta_terms")?.extract()?;
    let mut coefficients = Vec::with_capacity(t.len());
    for (owner, key, c) in t {
        labels.push((owner, key));
        coefficients.push(scalar(c.bind(value.py()))?);
    }
    Ok(gana_core::Operand::Row(
        a.iter().map(scalar).collect::<PyResult<_>>()?,
        rhs,
        coefficients,
    ))
}

fn operand((kind, value): Side<'_>, labels: &mut Vec<Label>) -> PyResult<gana_core::Operand> {
    use gana_core::Operand;
    Ok(match kind {
        'V' => Operand::Decision,
        'P' => Operand::Parameter(scalar(&value)?),
        'T' => {
            labels.push(value.extract()?);
            Operand::Theta
        }
        'F' => return unpack_row(&value, labels),
        '_' => Operand::Missing,
        _ => return Err(algebra_error(gana_core::AlgebraError::Shape)),
    })
}

type Pairs<'py> = Vec<(Side<'py>, Side<'py>)>;

#[pyfunction]
fn combine_terms(
    py: Python<'_>,
    pairs: Pairs<'_>,
    operation: &str,
) -> PyResult<(Vec<Joined>, bool)> {
    use gana_core::Operand::Parameter;
    use Scalar::{Integer, Rational, Small};

    // Preserve exact multipliers when negating a detached product. Sending
    // them through parameter arithmetic would convert them to doubles.
    let mut exact = false;
    let rows = pairs
        .into_iter()
        .map(|(left, right)| {
            let mut labels = Vec::new();
            let left = operand(left, &mut labels)?;
            exact |= matches!(left, Parameter(Small(_) | Integer(_) | Rational(_)));
            let (a, b, t) = left
                .combine(operand(right, &mut labels)?, operation)
                .map_err(algebra_error)?;
            if t.len() != labels.len() {
                return Err(algebra_error(gana_core::AlgebraError::Shape));
            }
            let terms = labels
                .into_iter()
                .zip(t)
                .map(|((owner, key), v)| Ok((owner, key, export(py, v)?)))
                .collect::<PyResult<_>>()?;
            Ok((
                a.into_iter()
                    .map(|v| export(py, v))
                    .collect::<PyResult<_>>()?,
                export(py, b)?,
                terms,
            ))
        })
        .collect::<PyResult<_>>()?;
    Ok((rows, operation == "mul" && exact))
}

type Gathered = (Values, Values, Values, Values, Values);

/// Gather a detached subtotal in native group order. Keep object aliases,
/// zero coefficients and repeated terms intact until column accumulation.
#[pyfunction]
fn gather_terms(rows: Vec<Bound<'_, PyAny>>) -> PyResult<Gathered> {
    let (mut variables, mut columns, mut coefficients, mut terms, mut owners) = Gathered::default();
    let mut seen = std::collections::HashSet::new();
    for row in rows {
        for member in row.getattr("variables")?.try_iter()? {
            let member = member?;
            columns.push(member.getattr("n")?.unbind());
            variables.push(member.unbind());
        }
        coefficients.extend(row.getattr("A")?.extract::<Values>()?);
        for item in row.getattr("_theta_terms")?.try_iter()? {
            let item = item?;
            let owner = item.get_item(0)?;
            if seen.insert(owner.as_ptr()) {
                owners.push(owner.unbind());
            }
            terms.push(item.unbind());
        }
    }
    Ok((variables, columns, coefficients, terms, owners))
}
