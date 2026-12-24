//! Share numerical parameter operations between ordinary and symbolic models.

use crate::affine::algebra_error;
use crate::evaluation::scalar;
use crate::{error, NumericOwner, NumericPayload, NumericSnapshot};
use gana_core::{AlgebraError, Arithmetic, Owner, Payload, Scalar, Snapshot};
use pyo3::exceptions::{PyOverflowError, PyTypeError, PyValueError, PyZeroDivisionError};
use pyo3::prelude::*;
use pyo3::types::{PyFloat, PyInt, PyList};

fn arithmetic(name: &str) -> PyResult<Arithmetic> {
    Ok(match name {
        "+" => Arithmetic::Add,
        "-" => Arithmetic::Subtract,
        "*" => Arithmetic::Multiply,
        "/" => Arithmetic::Divide,
        "//" => Arithmetic::Floor,
        "%" => Arithmetic::Modulo,
        "^" => Arithmetic::Power,
        "neg" => Arithmetic::Negate,
        "abs" => Arithmetic::Absolute,
        _ => return Err(PyValueError::new_err("unknown symbolic operation")),
    })
}

/// Copy a plain vector without invoking a user conversion twice. Preserve
/// declaration-time conversion for custom numbers and generators.
#[pyfunction]
pub(crate) fn parameter_data<'py>(
    values: &Bound<'py, PyAny>,
) -> PyResult<Option<Bound<'py, PyList>>> {
    let Ok(items) = values.cast_exact::<PyList>() else {
        return Ok(None);
    };
    let mut integers = false;
    for (i, item) in items.iter().enumerate() {
        if item.is_exact_instance_of::<PyInt>() {
            integers = true;
        } else if !item.is_exact_instance_of::<PyFloat>() {
            return Ok(None);
        }
        if !item.extract::<f64>()?.is_finite() {
            return Err(PyValueError::new_err(format!(
                "Expected finite coefficients at position {i}"
            )));
        }
    }
    if integers {
        let numbers = items.extract::<Vec<f64>>()?;
        return Ok(Some(PyList::new(items.py(), numbers)?));
    }
    Ok(Some(items.get_slice(0, items.len())))
}

/// Capture staged numbers once. Registered and selected parameters can
/// retain their native payloads throughout the entire operation.
fn operand(value: &Bound<'_, PyAny>) -> PyResult<Snapshot<f64>> {
    if let Ok(payload) = value.extract::<PyRef<'_, NumericPayload>>() {
        return payload.inner.all().map_err(error);
    }
    if let Ok(snapshot) = value.extract::<PyRef<'_, NumericSnapshot>>() {
        return Ok(snapshot.inner.clone());
    }
    let numbers = if let Ok(list) = value.cast_exact::<PyList>() {
        list.iter()
            .map(|entry| coefficient(&entry))
            .collect::<PyResult<Vec<_>>>()?
    } else {
        vec![coefficient(value)?]
    };
    Payload::new(crate::checked(numbers)?).all().map_err(error)
}

fn coefficient(value: &Bound<'_, PyAny>) -> PyResult<f64> {
    if let Ok(number) = value.cast_exact::<PyFloat>() {
        return Ok(number.value());
    }
    scalar(value)?.float().map_err(algebra_error)
}

fn arithmetic_error(error: AlgebraError, name: &str, i: usize) -> PyErr {
    match error {
        AlgebraError::ZeroDivisor => PyZeroDivisionError::new_err(format!(
            "Parameter division by zero for {name} at position {i}"
        )),
        AlgebraError::Nonlinear if name == "^" => {
            PyTypeError::new_err(format!("Expected a real parameter value at position {i}"))
        }
        AlgebraError::Overflow if name == "^" => {
            PyOverflowError::new_err(format!("Parameter power overflow at position {i}"))
        }
        AlgebraError::Overflow => PyValueError::new_err(format!(
            "Expected finite coefficients at position {i} for {name}"
        )),
        other => algebra_error(other),
    }
}

#[pyfunction]
pub(crate) fn parameter_values(
    left: &Bound<'_, PyAny>,
    right: &Bound<'_, PyAny>,
    name: &str,
) -> PyResult<NumericOwner> {
    let op = arithmetic(name)?;
    let values = if staged_exact(left) || staged_exact(right) {
        Scalar::calculate_staged(&staged_values(left)?, op, &staged_values(right)?)
    } else {
        let a = operand(left)?;
        let b = if left.is(right) {
            a.clone()
        } else {
            operand(right)?
        };
        a.calculate_indexed(op, &b)
    }
    .map_err(|(e, i)| arithmetic_error(e, name, i))?;
    Ok(NumericOwner {
        inner: Owner::new(values),
    })
}

/// Ordinary parameter declarations are already normalized to floats.
fn staged_exact(value: &Bound<'_, PyAny>) -> bool {
    value
        .cast_exact::<PyList>()
        .is_ok_and(|list| list.iter().any(|v| !v.is_exact_instance_of::<PyFloat>()))
}

fn staged_values(value: &Bound<'_, PyAny>) -> PyResult<Vec<Scalar>> {
    if let Ok(list) = value.cast_exact::<PyList>() {
        return list.iter().map(|v| scalar(&v)).collect();
    }
    if value.is_exact_instance_of::<PyInt>() {
        return Ok(vec![scalar(value)?]);
    }
    Ok(operand(value)?
        .values()
        .map_err(error)?
        .into_iter()
        .map(Scalar::Real)
        .collect())
}

#[pyfunction]
pub(crate) fn parameter_test(
    left: &Bound<'_, PyAny>,
    right: &Bound<'_, PyAny>,
    relation: &str,
    some: bool,
) -> PyResult<bool> {
    if staged_exact(left) || staged_exact(right) {
        return Scalar::predicate(
            &staged_values(left)?,
            &staged_values(right)?,
            relation,
            some,
        )
        .map_err(error);
    }
    operand(left)?
        .predicate(&operand(right)?, relation, some)
        .map_err(error)
}

/// Project partially assigned coordinates without arithmetic callbacks.
#[pyfunction]
pub(crate) fn symbolic_values(
    left: Vec<Option<Bound<'_, PyAny>>>,
    right: Vec<Option<Bound<'_, PyAny>>>,
    name: &str,
) -> PyResult<Vec<Option<f64>>> {
    if left.len() != right.len() {
        return Err(algebra_error(AlgebraError::Shape));
    }
    let op = arithmetic(name)?;
    left.iter()
        .zip(&right)
        .enumerate()
        .map(|(i, (a, b))| {
            let x = a.as_ref().map(coefficient).transpose()?;
            let y = b.as_ref().map(coefficient).transpose()?;
            op.partial(x, y).map_err(|e| arithmetic_error(e, name, i))
        })
        .collect()
}

#[pyfunction]
pub(crate) fn bind_coefficients(
    inputs: Vec<Vec<f64>>,
    operations: Vec<(String, usize, usize)>,
) -> PyResult<Vec<f64>> {
    gana_core::bind_coefficients(&inputs, &steps(&operations)?).map_err(algebra_error)
}

fn steps(operations: &[(String, usize, usize)]) -> PyResult<Vec<(Arithmetic, usize, usize)>> {
    operations
        .iter()
        .map(|(name, a, b)| Ok((arithmetic(name)?, *a, *b)))
        .collect()
}

/// Keep versioned inputs and the final result on the native side of the binding.
#[pyfunction]
pub(crate) fn bind_parameters(
    inputs: Vec<Bound<'_, PyAny>>,
    operations: Vec<(String, usize, usize)>,
) -> PyResult<NumericOwner> {
    let inputs = inputs.iter().map(operand).collect::<PyResult<Vec<_>>>()?;
    let values =
        gana_core::bind_snapshots(&inputs, &steps(&operations)?).map_err(|(e, step, i)| {
            match operations.get(step) {
                Some((name, _, _)) => arithmetic_error(e, name, i),
                None => algebra_error(e),
            }
        })?;
    Ok(NumericOwner {
        inner: Owner::new(values),
    })
}

#[pyfunction]
pub(crate) fn binding_order(
    root: usize,
    dependencies: Vec<(usize, Vec<usize>)>,
) -> PyResult<Vec<usize>> {
    gana_core::binding_order(root, dependencies).map_err(algebra_error)
}
