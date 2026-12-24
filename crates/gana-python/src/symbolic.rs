//! Share numerical parameter operations between ordinary and symbolic models.

use crate::affine::algebra_error;
use crate::{error, NumericOwner, NumericPayload, NumericSnapshot};
use gana_core::{AlgebraError, Arithmetic, Owner, Payload, Snapshot};
use pyo3::exceptions::{PyValueError, PyZeroDivisionError};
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
/// Python dispatch for custom numbers, generators and non-real operands.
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

/// Only normalized floats can skip the ordinary staged-value dispatch.
/// A user-edited list may contain exact integers or custom numeric objects.
fn operand(value: &Bound<'_, PyAny>) -> PyResult<Option<Snapshot<f64>>> {
    if let Ok(payload) = value.extract::<PyRef<'_, NumericPayload>>() {
        return payload.inner.all().map(Some).map_err(error);
    }
    if let Ok(snapshot) = value.extract::<PyRef<'_, NumericSnapshot>>() {
        return Ok(Some(snapshot.inner.clone()));
    }
    if let Ok(number) = value.cast_exact::<PyFloat>() {
        return Payload::new(vec![number.value()])
            .all()
            .map(Some)
            .map_err(error);
    }
    let Ok(list) = value.cast_exact::<PyList>() else {
        return Ok(None);
    };
    let mut numbers = Vec::with_capacity(list.len());
    for entry in list {
        let Ok(number) = entry.cast_exact::<PyFloat>() else {
            return Ok(None);
        };
        numbers.push(number.value());
    }
    Payload::new(numbers).all().map(Some).map_err(error)
}

#[pyfunction]
pub(crate) fn parameter_values(
    left: &Bound<'_, PyAny>,
    right: &Bound<'_, PyAny>,
    name: &str,
) -> PyResult<Option<NumericOwner>> {
    let op = arithmetic(name)?;
    let Some(a) = operand(left)? else {
        return Ok(None);
    };
    let b = if left.is(right) {
        a.clone()
    } else if let Some(b) = operand(right)? {
        b
    } else {
        return Ok(None);
    };
    result_payload(&a, &b, op, name)
}

/// Transfer ownership of a complete vector. Invalid powers still use Python's
/// distinction between complex results, zero raised to a negative power and overflow.
fn result_payload(
    a: &Snapshot<f64>,
    b: &Snapshot<f64>,
    op: Arithmetic,
    name: &str,
) -> PyResult<Option<NumericOwner>> {
    match a.calculate_indexed(op, b) {
        Ok(values) => Ok(Some(NumericOwner {
            inner: Owner::new(values),
        })),
        Err((AlgebraError::ZeroDivisor, i)) => Err(PyZeroDivisionError::new_err(format!(
            "Parameter division by zero for {name} at position {i}"
        ))),
        Err((AlgebraError::Overflow, i)) if !matches!(op, Arithmetic::Power) => {
            Err(PyValueError::new_err(format!(
                "Expected finite coefficients at position {i} for {name}"
            )))
        }
        Err(_) => Ok(None),
    }
}

#[pyfunction]
pub(crate) fn parameter_test(
    left: &Bound<'_, PyAny>,
    right: &Bound<'_, PyAny>,
    relation: &str,
    some: bool,
) -> PyResult<Option<bool>> {
    let (Some(a), Some(b)) = (operand(left)?, operand(right)?) else {
        return Ok(None);
    };
    a.predicate(&b, relation, some).map(Some).map_err(error)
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
) -> PyResult<Option<NumericOwner>> {
    let inputs = inputs
        .iter()
        .map(operand)
        .collect::<PyResult<Option<Vec<_>>>>()?;
    let Some(inputs) = inputs else {
        return Ok(None);
    };
    match gana_core::bind_snapshots(&inputs, &steps(&operations)?) {
        Ok(values) => Ok(Some(NumericOwner {
            inner: Owner::new(values),
        })),
        Err((AlgebraError::ZeroDivisor, step, i)) => Err(PyZeroDivisionError::new_err(format!(
            "Parameter division by zero for {} at position {i}",
            operations[step].0
        ))),
        Err((AlgebraError::Overflow, step, i)) if operations[step].0 != "^" => {
            Err(PyValueError::new_err(format!(
                "Expected finite coefficients at position {i} for {}",
                operations[step].0
            )))
        }
        Err((e, _, _)) => Err(algebra_error(e)),
    }
}

#[pyfunction]
pub(crate) fn binding_order(
    root: usize,
    dependencies: Vec<(usize, Vec<usize>)>,
) -> PyResult<Vec<usize>> {
    gana_core::binding_order(root, dependencies).map_err(algebra_error)
}
