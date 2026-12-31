//! Extract opaque declaration and label identities before alignment.
use gana_core::{
    axes::{self, Axis, Digit, Label, Role, Step},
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
    axes::product_projection(&left, &right, &slots, identical).map_err(error)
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

/// Read the new per-step representation and legacy padded selections.
#[derive(FromPyObject)]
pub(crate) enum Shift {
    Single(isize),
    Steps(Vec<(isize, bool)>),
    Chain(Vec<isize>),
}

impl Shift {
    pub(crate) fn steps(self) -> Vec<Step> {
        match self {
            Self::Single(n) => vec![Step::Padded(n)],
            Self::Steps(steps) => steps
                .into_iter()
                .map(|(n, cyclic)| {
                    if cyclic {
                        Step::Cyclic(n)
                    } else {
                        Step::Padded(n)
                    }
                })
                .collect(),
            Self::Chain(steps) => steps.into_iter().map(Step::Padded).collect(),
        }
    }
}

/// Convert arbitrary-size Python integers only after applying the boundary rule.
#[pyfunction]
fn step_offset(width: usize, n: &Bound<'_, PyAny>, cyclic: bool) -> PyResult<isize> {
    axes::step_offset(width, n.extract()?, cyclic).map_err(error)
}

#[pyfunction]
#[pyo3(signature = (width, offset, positions=None))]
fn shift_indices(width: usize, offset: Shift, positions: Option<Vec<usize>>) -> Vec<Option<usize>> {
    let steps = offset.steps();
    let resolve = |n| axes::source_position(n, width, &steps);
    match positions {
        Some(rows) => rows.into_iter().map(resolve).collect(),
        None => (0..width).map(resolve).collect(),
    }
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

#[pyfunction]
fn shared_order(left: Vec<usize>, right: Vec<usize>, parameter_first: bool) -> Option<bool> {
    axes::shared_target(&left, &right, parameter_first).map(|target| target == axes::Side::Left)
}

#[pyfunction]
fn target_right(left: usize, right: usize, parameter_first: bool) -> bool {
    axes::positional_target(left, right, parameter_first) == axes::Side::Right
}

/// Keep the captured digits across scalar reads instead of copying an entire
/// axis table on every inspected occurrence.
#[pyclass(frozen)]
struct AxisProjection(Vec<Digit>);

#[pymethods]
impl AxisProjection {
    #[new]
    fn new(digits: Vec<Digit>) -> Self {
        Self(digits)
    }

    fn at(&self, position: usize) -> PyResult<usize> {
        axes::projection_at(&self.0, position).map_err(error)
    }
}

#[pyfunction]
fn shift_position(width: usize, offset: Shift, position: usize) -> Option<usize> {
    axes::source_position(position, width, &offset.steps())
}

#[pyfunction]
fn shifted_key_count(width: usize, offset: Shift) -> usize {
    axes::shift_key_count(width, &offset.steps())
}

#[pyfunction]
fn set_members(left: Vec<usize>, right: Vec<usize>, operation: &str) -> PyResult<Vec<usize>> {
    use axes::SetOperation::*;
    let op = match operation {
        "&" => Intersection,
        "|" => Union,
        "-" => Difference,
        "^" => SymmetricDifference,
        _ => return Err(PyValueError::new_err("Unknown set operation")),
    };
    Ok(axes::set_members(&left, &right, op))
}

#[pyfunction]
fn affine_order(operation: &str, left_theta: bool, right_theta: bool) -> (bool, &str) {
    gana_core::axes::affine_order(operation, left_theta, right_theta)
}

pub(crate) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(affine_order, module)?)?;
    module.add_class::<AxisProjection>()?;
    for function in [
        wrap_pyfunction!(shared_order, module),
        wrap_pyfunction!(target_right, module),
        wrap_pyfunction!(step_offset, module),
        wrap_pyfunction!(shift_position, module),
        wrap_pyfunction!(shifted_key_count, module),
        wrap_pyfunction!(set_members, module),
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
