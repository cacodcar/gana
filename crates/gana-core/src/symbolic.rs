//! Bind a shared arithmetic expression to indexed coefficient values.
mod graph;
pub use graph::{BindingError, Bindings, Expression, InputId, Node as ExpressionNode, Resolved};

use crate::{AlgebraError, Snapshot};

/// One operation references two inputs or previously computed results.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Arithmetic {
    Add,
    Subtract,
    Multiply,
    Divide,
    Floor,
    Modulo,
    Power,
    Negate,
    Absolute,
}

impl Arithmetic {
    /// An unresolved input propagates through the expression, but a known
    /// zero denominator is invalid even before the numerator is assigned.
    pub fn partial(self, a: Option<f64>, b: Option<f64>) -> Result<Option<f64>, AlgebraError> {
        match (a, b) {
            (_, Some(0.)) if matches!(self, Self::Divide | Self::Floor | Self::Modulo) => {
                Err(AlgebraError::ZeroDivisor)
            }
            (Some(a), Some(b)) => self.apply(a, b).map(Some),
            _ => Ok(None),
        }
    }

    pub(crate) fn apply(self, a: f64, b: f64) -> Result<f64, AlgebraError> {
        let result = match self {
            Self::Add => a + b,
            Self::Subtract => a - b,
            Self::Multiply => a * b,
            Self::Divide | Self::Floor | Self::Modulo if b == 0.0 => {
                return Err(AlgebraError::ZeroDivisor)
            }
            Self::Divide => a / b,
            Self::Floor => crate::parameter::floor_pair(a, b).0,
            Self::Modulo => crate::parameter::floor_pair(a, b).1,
            Self::Power if a == 0. && b < 0. => return Err(AlgebraError::ZeroDivisor),
            Self::Power if a < 0. && b.fract() != 0. => return Err(AlgebraError::Nonlinear),
            Self::Power => a.powf(b),
            Self::Negate => -a,
            Self::Absolute => a.abs(),
        };
        if result.is_finite() {
            Ok(result)
        } else {
            Err(AlgebraError::Overflow)
        }
    }
}

/// The same workspace reads either borrowed slices or versioned selectors.
/// A selector can represent a permutation or repeated coordinates.
trait Input {
    fn width(&self) -> usize;
    fn read(&self, i: usize) -> Result<f64, AlgebraError>;
}

impl Input for Vec<f64> {
    fn width(&self) -> usize {
        self.len()
    }
    fn read(&self, i: usize) -> Result<f64, AlgebraError> {
        self.get(i).copied().ok_or(AlgebraError::Index)
    }
}

impl Input for Snapshot<f64> {
    fn width(&self) -> usize {
        self.len()
    }
    fn read(&self, i: usize) -> Result<f64, AlgebraError> {
        self.get(i).map_err(|_| AlgebraError::Index)
    }
}

type Step = (Arithmetic, usize, usize);

fn output_width(inputs: &[impl Input], steps: &[Step]) -> Result<usize, AlgebraError> {
    let width = inputs.first().ok_or(AlgebraError::Shape)?.width();
    if steps.is_empty() || inputs.iter().any(|v| v.width() != width && v.width() != 1) {
        return Err(AlgebraError::Shape);
    }
    for (i, &(_, left, right)) in steps.iter().enumerate() {
        if left.max(right) >= inputs.len() + i {
            return Err(AlgebraError::Index);
        }
    }
    Ok(width)
}

/// Execute shared nodes once per coordinate, retaining the failing step
/// and local position for callers that can report an arithmetic error.
fn evaluate(
    inputs: &[impl Input],
    steps: &[Step],
) -> Result<Vec<f64>, (AlgebraError, usize, usize)> {
    let width = output_width(inputs, steps).map_err(|e| (e, 0, 0))?;
    let mut slots = Vec::with_capacity(inputs.len() + steps.len());
    let mut result = Vec::with_capacity(width);
    for position in 0..width {
        slots.clear();
        for v in inputs {
            let i = if v.width() == 1 { 0 } else { position };
            slots.push(v.read(i).map_err(|e| (e, 0, position))?);
        }
        for (step, &(operation, left, right)) in steps.iter().enumerate() {
            slots.push(
                operation
                    .apply(slots[left], slots[right])
                    .map_err(|e| (e, step, position))?,
            );
        }
        result.push(*slots.last().expect("validated nonempty expression"));
    }
    Ok(result)
}

/// Bind a graph from ordinary vectors.
pub fn bind_coefficients(inputs: &[Vec<f64>], steps: &[Step]) -> Result<Vec<f64>, AlgebraError> {
    evaluate(inputs, steps).map_err(|(e, _, _)| e)
}

/// Bind directly from immutable registered inputs without exporting values.
pub fn bind_snapshots(
    inputs: &[Snapshot<f64>],
    steps: &[Step],
) -> Result<Vec<f64>, (AlgebraError, usize, usize)> {
    evaluate(inputs, steps)
}

#[cfg(test)]
mod tests {
    use super::Arithmetic::*;
    use super::*;

    #[test]
    fn partially_assigned_inputs_fail_only_for_known_invalid_operations() {
        for op in [Divide, Floor, Modulo] {
            assert_eq!(op.partial(None, Some(-0.)), Err(AlgebraError::ZeroDivisor));
            assert_eq!(op.partial(Some(1.), None), Ok(None));
        }
        assert_eq!(Multiply.partial(None, Some(0.)), Ok(None));
        assert_eq!(Negate.partial(Some(-1.), Some(-1.)), Ok(Some(1.)));
        assert_eq!(
            Power.partial(Some(0.), Some(-2.)),
            Err(AlgebraError::ZeroDivisor)
        );
        assert_eq!(
            Power.partial(Some(-2.), Some(0.5)),
            Err(AlgebraError::Nonlinear)
        );
        assert_eq!(
            Power.partial(Some(f64::MAX), Some(2.)),
            Err(AlgebraError::Overflow)
        );
    }

    #[test]
    fn shared_intermediate_and_declaration_order() {
        let inputs = [vec![1.0, 4.0, 7.0], vec![2.0], vec![1.0, 2.0, 3.0]];
        let steps = [
            (Multiply, 0, 1),
            (Subtract, 3, 2),
            (Add, 4, 4),
            (Divide, 5, 1),
        ];
        assert_eq!(
            bind_coefficients(&inputs, &steps).unwrap(),
            [1.0, 6.0, 11.0]
        );
        let x = [vec![1e20, 0.0], vec![1.0]];
        assert_eq!(
            bind_coefficients(&x, &[(Add, 0, 1), (Subtract, 2, 0)]).unwrap(),
            [0.0, 1.0]
        );
    }

    #[test]
    fn reject_invalid_graph_or_arithmetic_without_partial_output() {
        let input = vec![1.0, f64::MAX];
        let add = [(Add, 0, 1)];
        assert_eq!(bind_coefficients(&[], &add), Err(AlgebraError::Shape));
        assert_eq!(
            bind_coefficients(&[input.clone(), vec![0.0; 3]], &add),
            Err(AlgebraError::Shape)
        );
        assert_eq!(
            bind_coefficients(std::slice::from_ref(&input), &add),
            Err(AlgebraError::Index)
        );
        assert_eq!(
            bind_coefficients(&[input.clone(), vec![2.0]], &[(Multiply, 0, 1)]),
            Err(AlgebraError::Overflow)
        );
        assert_eq!(
            bind_coefficients(&[input, vec![2.0, -0.0]], &[(Divide, 0, 1)]),
            Err(AlgebraError::ZeroDivisor)
        );
    }
}

/// A deferred expression refers to stable declaration slots. Only unresolved
/// operations are submitted. Already-bound inputs are leaves of the next bind.
pub fn binding_order(
    root: usize,
    dependencies: Vec<(usize, Vec<usize>)>,
) -> Result<Vec<usize>, AlgebraError> {
    use std::collections::{HashMap, HashSet};
    let size = dependencies.len();
    let graph: HashMap<_, _> = dependencies.into_iter().collect();
    if graph.len() != size {
        return Err(AlgebraError::Shape);
    }
    let mut entered = HashSet::new();
    let mut bound = HashSet::new();
    let mut result = Vec::new();
    let mut pending = vec![(root, false)];
    while let Some((id, ready)) = pending.pop() {
        if bound.contains(&id) {
            continue;
        }
        if ready {
            bound.insert(id);
            result.push(id);
        } else {
            if !entered.insert(id) {
                return Err(AlgebraError::Shape);
            }
            let inputs = graph.get(&id).ok_or(AlgebraError::Index)?;
            pending.push((id, true));
            pending.extend(inputs.iter().rev().map(|&i| (i, false)));
        }
    }
    Ok(result)
}

#[test]
fn deferred_shared_and_repeated_inputs() {
    let graph = vec![(0, vec![1, 2]), (1, vec![3]), (2, vec![3, 3]), (3, vec![])];
    assert_eq!(binding_order(0, graph).unwrap(), [3, 1, 2, 0]);
    assert!(binding_order(1, vec![(1, vec![2]), (2, vec![1])]).is_err());
    assert!(binding_order(1, vec![(1, vec![3])]).is_err());
}
