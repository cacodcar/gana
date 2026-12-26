//! Extract opaque declaration and label identities before alignment.
use gana_core::{
    axes::{self, Axis, Digit, Label, Role},
    AlgebraError,
};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

pub(crate) type Input = (Option<usize>, usize, Vec<Label>);

pub(crate) fn axis((family, width, labels): Input) -> Axis {
    match family {
        Some(id) => Axis::Ordered(id, width),
        None => Axis::Explicit(labels),
    }
}

pub(crate) fn error(err: AlgebraError) -> PyErr {
    match err {
        AlgebraError::Shape => PyValueError::new_err("Ambiguous parameter index alignment"),
        AlgebraError::Index => {
            PyValueError::new_err("Parameter is missing a required expression index")
        }
        other => crate::affine::algebra_error(other),
    }
}

#[pyfunction]
fn match_axes(source: Vec<Role>, output: Vec<Role>) -> PyResult<Option<Vec<Option<usize>>>> {
    axes::match_axes(&source, &output).map_err(error)
}

#[pyfunction]
fn reduction_axis(roles: Vec<Role>, over: usize, position: Option<usize>) -> PyResult<usize> {
    axes::reduction_axis(&roles, over, position).map_err(|_| {
        PyValueError::new_err(if position.is_some() {
            "Reduction position must match the supplied index"
        } else {
            "Reduction index must identify exactly one expression axis"
        })
    })
}

#[pyfunction]
fn axis_offsets(source: Input, output: Input, weight: usize) -> PyResult<Vec<usize>> {
    axis(source).offsets(&axis(output), weight).map_err(error)
}

#[pyfunction]
fn product_digits(
    source: Vec<Input>,
    output: Vec<Input>,
    slots: Vec<Option<usize>>,
    identical: bool,
) -> PyResult<Option<Vec<Digit>>> {
    let left: Vec<_> = source.into_iter().map(axis).collect();
    let right: Vec<_> = output.into_iter().map(axis).collect();
    if identical && left == right {
        return Ok(None);
    }
    axes::product_digits(&left, &right, &slots).map_err(error)
}

#[pyfunction]
fn retained_ranks(labels: Vec<Input>, retained: Input) -> std::collections::HashMap<usize, usize> {
    let spans: Vec<_> = labels.into_iter().map(axis).collect();
    gana_core::Dictionary(&spans).ranks(&axis(retained))
}

#[pyfunction]
fn occurrences(keys: Vec<Vec<usize>>) -> PyResult<(Vec<usize>, Vec<usize>)> {
    gana_core::Groups::occurrences(keys).map_err(crate::error)
}

#[pyfunction]
fn retained_order(labels: Input, retained: Input) -> Vec<usize> {
    gana_core::Groups::retained_order(&axis(labels), &axis(retained))
}

#[derive(FromPyObject)]
pub(crate) enum Shift {
    Single(isize),
    Chain(Vec<isize>),
}

impl Shift {
    pub(crate) fn steps(self) -> Vec<isize> {
        match self {
            Self::Single(n) => vec![n],
            Self::Chain(steps) => steps,
        }
    }
}

#[pyfunction]
fn shift_indices(width: usize, offset: Shift) -> Vec<Option<usize>> {
    let steps = offset.steps();
    (0..width)
        .map(|n| axes::shifted(n, width, &steps))
        .collect()
}

#[pyfunction]
fn projection_rows(digits: Vec<Digit>, count: usize) -> PyResult<Vec<usize>> {
    axes::projection_rows(&digits, count).map_err(error)
}

/// Keep the rich public incompatibility diagnostic in the calling adapter.
#[pyfunction]
fn positional_repeats(left: usize, right: usize) -> PyResult<Option<isize>> {
    match axes::pairing(left, right) {
        Ok((_, repeats)) => Ok(Some(repeats)),
        Err(AlgebraError::Shape) => Ok(None),
        Err(other) => Err(error(other)),
    }
}

pub(crate) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    for function in [
        wrap_pyfunction!(occurrences, module),
        wrap_pyfunction!(retained_order, module),
        wrap_pyfunction!(retained_ranks, module),
        wrap_pyfunction!(shift_indices, module),
        wrap_pyfunction!(match_axes, module),
        wrap_pyfunction!(reduction_axis, module),
        wrap_pyfunction!(axis_offsets, module),
        wrap_pyfunction!(product_digits, module),
        wrap_pyfunction!(projection_rows, module),
        wrap_pyfunction!(positional_repeats, module),
    ] {
        module.add_function(function?)?;
    }
    Ok(())
}
