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
pub(crate) fn parameter_plan(
    left: (usize, bool, bool),
    right: (usize, bool, bool),
) -> PyResult<(bool, bool)> {
    let plan = gana_core::ParameterPlan::new(left, right).map_err(|_| {
        PyValueError::new_err("Numeric operand lengths must match unless one is a scalar")
    })?;
    Ok((plan.right_domain, plan.fold))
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
#[pyo3(signature=(left,right,relation,some,shape=None))]
pub(crate) fn parameter_test(
    left: &Bound<'_, PyAny>,
    right: &Bound<'_, PyAny>,
    relation: &str,
    some: bool,
    shape: Option<(usize, bool, usize, bool, bool)>,
) -> PyResult<bool> {
    if let Some((m, a, n, b, named)) = shape {
        let plan = gana_core::ParameterPlan::new((m, a, false), (n, b, false))
            .map_err(|_| PyValueError::new_err("Parameter comparison lengths must match"))?;
        if let Some(result) = plan.empty_test(relation, named, m == 0 && n == 0) {
            return Ok(result);
        }
    }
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
    let values = |v: Vec<Option<Bound<'_, PyAny>>>| {
        v.iter()
            .map(|x| x.as_ref().map(coefficient).transpose())
            .collect::<PyResult<Vec<_>>>()
    };
    gana_core::partial_values(&values(left)?, &values(right)?, arithmetic(name)?)
        .map_err(|(e, i)| arithmetic_error(e, name, i))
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

use crate::affine::{compensate_integers, AffineRows};
use crate::members::MemberTable;
use gana_core::{BindingError, ExpressionNode, InputId, Resolved};

fn sign(op: Arithmetic) -> &'static str {
    match op {
        Arithmetic::Add => "+",
        Arithmetic::Subtract => "-",
        Arithmetic::Multiply => "*",
        Arithmetic::Divide => "/",
        Arithmetic::Floor => "//",
        Arithmetic::Modulo => "%",
        Arithmetic::Power => "^",
        Arithmetic::Negate => "neg",
        Arithmetic::Absolute => "abs",
    }
}

/// Immutable Rust expression. The two Python references preserve shared
/// identity during pickling only. Binding never visits Python child objects.
#[pyclass(frozen, module = "gana._native")]
pub(crate) struct Expression {
    inner: gana_core::Expression,
    first: Option<Py<Self>>,
    second: Option<Py<Self>>,
}

type Recipe = (
    String,
    Py<PyAny>,
    Option<Py<Expression>>,
    Option<Py<Expression>>,
);

type CoreExpression = gana_core::Expression;

fn child(value: &Option<Py<Expression>>) -> PyResult<CoreExpression> {
    value
        .as_ref()
        .map(|v| v.get().inner.clone())
        .ok_or_else(|| algebra_error(AlgebraError::Shape))
}

/// A leaf supplies a declaration ID, coefficient snapshot or affine batch.
fn leaf(operation: &str, data: &Bound<'_, PyAny>) -> PyResult<CoreExpression> {
    match operation {
        "input" => {
            let (id, width) = data.extract()?;
            Ok(CoreExpression::input(id, width))
        }
        "values" => Ok(CoreExpression::values(operand(data)?)),
        _ => {
            let rows = if let Ok(rows) = data.extract::<PyRef<'_, AffineRows>>() {
                rows.inner.clone()
            } else {
                AffineRows::new(data.py(), data.extract()?)?.inner
            };
            Ok(CoreExpression::rows(rows))
        }
    }
}

/// Both eager and symbolic selections use the same compact selector.
fn selection(source: CoreExpression, data: &Bound<'_, PyAny>) -> PyResult<CoreExpression> {
    if let Ok(selector) = data.extract::<PyRef<'_, crate::NativeSelector>>() {
        Ok(source.view(selector.inner.clone()))
    } else {
        Ok(source.select(data.extract()?))
    }
}

fn transform(
    source: CoreExpression,
    operation: &str,
    data: &Bound<'_, PyAny>,
) -> PyResult<CoreExpression> {
    match operation {
        "select" => selection(source, data),
        "project" => {
            let (width, digits): (usize, Vec<(usize, Vec<usize>)>) = data.extract()?;
            source.project(width, &digits).map_err(algebra_error)
        }
        "total" => Ok(source.sum(data.extract()?)),
        _ => {
            let (shape, axis) = data.extract()?;
            Ok(source.sum_axis(shape, axis))
        }
    }
}

fn binary(
    a: CoreExpression,
    b: CoreExpression,
    operation: &str,
    data: &Bound<'_, PyAny>,
) -> PyResult<CoreExpression> {
    Ok(match operation {
        "indexed" => a.scale_indexed(&b, data.extract()?),
        "relation" => {
            let (digits, inequality, divide) = data.extract()?;
            a.scale_relation(&b, digits, inequality, divide)
        }
        "add" | "sub" | "rsub" | "mul" => a.combine(&b, operation, data.extract()?),
        _ => a.arithmetic(arithmetic(operation)?, &b),
    })
}

fn serialize_fixed(py: Python<'_>, value: &Resolved) -> PyResult<(&'static str, Py<PyAny>)> {
    use pyo3::IntoPyObjectExt;
    Ok(match value {
        Resolved::Rows(rows) => (
            "rows",
            AffineRows::wrap(rows.clone()).export(py)?.into_py_any(py)?,
        ),
        Resolved::Values(numbers) => ("values", numbers.values().map_err(error)?.into_py_any(py)?),
        Resolved::Unresolved(_) => return Err(algebra_error(AlgebraError::Shape)),
    })
}

fn serialize_view(py: Python<'_>, selector: &gana_core::Selector) -> PyResult<Py<PyAny>> {
    use pyo3::IntoPyObjectExt;
    let ids = (0..selector.len())
        .map(|i| selector.at(i))
        .collect::<Result<Vec<_>, _>>()
        .map_err(error)?;
    ids.into_py_any(py)
}

fn recipe<'a>(py: Python<'_>, node: &'a ExpressionNode) -> PyResult<(&'a str, Py<PyAny>)> {
    use pyo3::IntoPyObjectExt;
    use ExpressionNode::*;
    Ok(match node {
        Input(id, width) => ("input", (id, width).into_py_any(py)?),
        Fixed(value) => serialize_fixed(py, value)?,
        Arithmetic(op, ..) => (sign(*op), py.None()),
        Combine(_, _, op, left, right) => (op.as_str(), (left, right).into_py_any(py)?),
        Scale(_, _, digits, None) => ("indexed", digits.into_py_any(py)?),
        Scale(_, _, digits, Some((ineq, divide))) => {
            ("relation", (digits, ineq, divide).into_py_any(py)?)
        }
        View(_, selector) => ("select", serialize_view(py, selector)?),
        Select(_, positions) => ("select", positions.into_py_any(py)?),
        Sum(_, groups) => ("total", groups.as_ref().into_py_any(py)?),
        Axis(_, shape, axis) => ("axis", (shape, axis).into_py_any(py)?),
    })
}

#[pymethods]
impl Expression {
    #[new]
    #[pyo3(signature=(operation, data, first=None, second=None))]
    fn new(
        operation: &str,
        data: &Bound<'_, PyAny>,
        first: Option<Py<Self>>,
        second: Option<Py<Self>>,
    ) -> PyResult<Self> {
        let inner = match operation {
            "input" | "values" | "rows" => leaf(operation, data)?,
            "select" | "project" | "total" | "axis" => transform(child(&first)?, operation, data)?,
            "neg" | "abs" => {
                let a = child(&first)?;
                a.arithmetic(arithmetic(operation)?, &a)
            }
            _ => binary(child(&first)?, child(&second)?, operation, data)?,
        };
        Ok(Self {
            inner,
            first,
            second,
        })
    }

    /// Recover only the occurrence requested for scalar display.
    fn position(&self, index: usize) -> PyResult<usize> {
        match self.inner.node() {
            ExpressionNode::View(_, selector) => selector.at(index).map_err(error),
            ExpressionNode::Select(_, positions) => positions
                .get(index)
                .copied()
                .flatten()
                .ok_or_else(|| algebra_error(AlgebraError::Index)),
            _ => Err(algebra_error(AlgebraError::Shape)),
        }
    }

    /// Keep grouping and retained coordinates native for sparse declarations.
    #[pyo3(signature=(table, axis, ranks=None))]
    fn grouped(
        slf: Py<Self>,
        table: &MemberTable,
        axis: usize,
        ranks: Option<std::collections::HashMap<usize, usize>>,
    ) -> PyResult<(Self, MemberTable)> {
        let mut groups = table.group_axis(axis)?;
        if let Some(ranks) = ranks {
            groups = groups.ordered(&ranks);
        }
        let inner = slf.get().inner.sum(Some(groups.rows));
        Ok((
            Self {
                inner,
                first: Some(slf),
                second: None,
            },
            MemberTable::projected(groups.keys)?,
        ))
    }

    fn __deepcopy__(slf: Py<Self>, _memo: &Bound<'_, PyAny>) -> Py<Self> {
        slf
    }

    /// Serialize only snapshots and declarative operations, never addresses.
    fn __getnewargs__(&self, py: Python<'_>) -> PyResult<Recipe> {
        let (op, data) = recipe(py, self.inner.node())?;
        Ok((
            op.to_owned(),
            data,
            self.first.as_ref().map(|v| v.clone_ref(py)),
            self.second.as_ref().map(|v| v.clone_ref(py)),
        ))
    }
}

fn binding_error(err: BindingError) -> PyErr {
    match err {
        BindingError::Algebra(e) => algebra_error(e),
        BindingError::Arithmetic(op, e, pos) => arithmetic_error(e, sign(op), pos),
    }
}

type Assignments = Vec<(InputId, Vec<f64>)>;

/// One transaction per instantiate call. Cached operations hold no labels.
#[pyclass(module = "gana._native")]
pub(crate) struct Bindings {
    inner: gana_core::Bindings,
}

#[pymethods]
impl Bindings {
    #[new]
    #[pyo3(signature=(assignments, prior=None))]
    fn new(
        py: Python<'_>,
        assignments: Vec<(InputId, Bound<'_, PyAny>)>,
        prior: Option<&Self>,
    ) -> PyResult<Self> {
        let mut inner = prior.map_or_else(
            || gana_core::Bindings::new(compensate_integers(py)),
            |before| before.inner.clone(),
        );
        for (id, values) in assignments {
            inner.assign(id, operand(&values)?).map_err(algebra_error)?;
        }
        Ok(Self { inner })
    }

    fn validate_bounds(
        &mut self,
        size: usize,
        flags: (bool, bool, bool),
        lower: (Py<Expression>, bool),
        upper: (Py<Expression>, bool),
        enabled: Vec<bool>,
    ) -> PyResult<bool> {
        let mut endpoint = |(expr, broadcast): (Py<Expression>, bool)| match self
            .inner
            .resolve(&expr.get().inner)
            .map_err(binding_error)?
        {
            Resolved::Unresolved(_) => Ok(None),
            Resolved::Values(data) if broadcast || data.len() == size => {
                Ok(Some(data.values().map_err(error)?))
            }
            _ => Err(PyValueError::new_err(
                "Expected one bound per decision coordinate",
            )),
        };
        if let (Some(lo), Some(hi)) = (endpoint(lower)?, endpoint(upper)?) {
            crate::registration::domain(flags)
                .disabled(size, &lo, &hi, &enabled)
                .map_err(PyValueError::new_err)?;
            Ok(true)
        } else {
            Ok(false)
        }
    }

    fn resolve(&mut self, py: Python<'_>, root: &Expression) -> PyResult<Py<PyAny>> {
        use pyo3::IntoPyObjectExt;
        let result = py
            .detach(|| self.inner.resolve(&root.inner))
            .map_err(binding_error)?;
        match result {
            Resolved::Values(values) => NumericOwner {
                inner: Owner::new(values.values().map_err(error)?),
            }
            .into_py_any(py),
            Resolved::Rows(rows) => AffineRows::wrap(rows).into_py_any(py),
            Resolved::Unresolved(ids) => ids.into_py_any(py),
        }
    }

    fn __deepcopy__(&self, _memo: &Bound<'_, PyAny>) -> Self {
        Self {
            inner: self.inner.clone(),
        }
    }

    fn __getnewargs__(&self) -> PyResult<(Assignments,)> {
        let values = self
            .inner
            .inputs()
            .map(|(id, x)| Ok((id, x.values().map_err(error)?)))
            .collect::<PyResult<_>>()?;
        Ok((values,))
    }
}
