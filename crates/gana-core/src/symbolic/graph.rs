//! Immutable expression handles and per-instantiation values. Graphs may
//! outlive an individual model, and separate bindings can share a template.

use super::Arithmetic;
use crate::{Affine, AlgebraError, Number, Payload, Selector, Snapshot};
use std::collections::{BTreeSet, HashMap, HashSet};
use std::sync::Arc;

/// A caller-assigned declaration identity, independent of its printed name.
pub type InputId = u128;

/// Each clone refers to the same operation, including any captured selections.
#[derive(Clone, Debug)]
pub struct Expression(Arc<Node>);

#[derive(Debug)]
pub enum Node {
    Input(InputId, usize),
    Fixed(Resolved),
    Arithmetic(Arithmetic, Expression, Expression),
    Combine(Expression, Expression, String, Vec<usize>, Vec<usize>),
    Scale(
        Expression,
        Expression,
        Vec<(usize, Vec<usize>)>,
        Option<(bool, bool)>,
    ),
    Select(Expression, Vec<Option<usize>>),
    View(Expression, Selector),
    Sum(Expression, Option<Vec<Vec<usize>>>),
    Axis(Expression, Vec<usize>, usize),
}

// The retained expression pins its allocation for the lifetime of the cache.
// An allocation's identity is independent of lazy row materialization.
#[derive(Clone)]
struct Cached {
    _expression: Expression,
    result: Resolved,
}

/// A resolved parameter, compiled affine family, or missing declarations.
#[derive(Debug, Clone)]
pub enum Resolved {
    Values(Snapshot<f64>),
    Rows(Affine),
    Unresolved(Vec<InputId>),
}

/// Arithmetic errors retain the operation and local selected position.
#[derive(Debug, PartialEq)]
pub enum BindingError {
    Algebra(AlgebraError),
    Arithmetic(Arithmetic, AlgebraError, usize),
}
impl From<AlgebraError> for BindingError {
    fn from(error: AlgebraError) -> Self {
        Self::Algebra(error)
    }
}

impl Resolved {
    fn numbers(values: Vec<f64>) -> Result<Self, AlgebraError> {
        if !values.iter().all(|v| v.is_finite()) {
            return Err(AlgebraError::Overflow);
        }
        Payload::new(values)
            .all()
            .map(Self::Values)
            .map_err(|_| AlgebraError::Shape)
    }

    fn rows(&self) -> Result<Affine, AlgebraError> {
        match self {
            Self::Rows(rows) => Ok(rows.clone()),
            Self::Values(values) => {
                let data = values.values().map_err(|_| AlgebraError::Index)?;
                Ok(Affine::constants(
                    data.into_iter().map(Number::Real).collect(),
                ))
            }
            Self::Unresolved(_) => Err(AlgebraError::Index),
        }
    }

    fn arithmetic(&self, operation: Arithmetic, other: &Self) -> Result<Self, BindingError> {
        let (Self::Values(a), Self::Values(b)) = (self, other) else {
            return Err(AlgebraError::Nonlinear.into());
        };
        let numbers = a
            .calculate_indexed(operation, b)
            .map_err(|(error, pos)| BindingError::Arithmetic(operation, error, pos))?;
        Self::numbers(numbers).map_err(Into::into)
    }

    fn combine(
        &self,
        other: &Self,
        owners: (&[usize], &[usize]),
        op: &str,
    ) -> Result<Self, AlgebraError> {
        self.rows()?
            .combine(&other.rows()?, owners, op)
            .map(Self::Rows)
    }

    fn scale(
        &self,
        factor: &Self,
        digits: &[(usize, Vec<usize>)],
        relation: Option<(bool, bool)>,
    ) -> Result<Self, AlgebraError> {
        let source = self.rows()?;
        let factor = factor.rows()?;
        let scaled = if let Some((inequality, divide)) = relation {
            let factors = factor.relation_factors(source.len(), digits, inequality, divide)?;
            if source.is_empty() {
                return Err(AlgebraError::Shape);
            }
            let repeat = source.len() / factors.len();
            source.scale_indexed(&factors, &[(repeat, (0..factors.len()).collect())])?
        } else {
            source.scale_indexed(&factor, digits)?
        };
        Ok(Self::Rows(scaled))
    }

    fn view(&self, positions: &Selector) -> Result<Self, AlgebraError> {
        match self {
            Self::Values(values) => values
                .select(positions)
                .map(Self::Values)
                .map_err(|_| AlgebraError::Index),
            Self::Rows(rows) => rows.select(positions).map(Self::Rows),
            Self::Unresolved(_) => Err(AlgebraError::Index),
        }
    }

    fn select(&self, positions: &[Option<usize>]) -> Result<Self, AlgebraError> {
        if let Self::Values(values) = self {
            if let Some(ids) = positions.iter().copied().collect::<Option<Vec<_>>>() {
                return values
                    .take(ids)
                    .map(Self::Values)
                    .map_err(|_| AlgebraError::Index);
            }
            // A missing occurrence of a shifted parameter contributes zero
            // when reducing over the original output coordinates.
            let data = positions
                .iter()
                .map(|i| i.map_or(Ok(0.), |i| values.get(i).map_err(|_| AlgebraError::Index)))
                .collect::<Result<_, _>>()?;
            return Self::numbers(data);
        }
        let ids = positions
            .iter()
            .copied()
            .collect::<Option<Vec<_>>>()
            .ok_or(AlgebraError::Index)?;
        self.rows()?.take(ids).map(Self::Rows)
    }

    fn sum(&self, plan: &Node, compensate: bool) -> Result<Self, AlgebraError> {
        let rows = self.rows()?;
        let reduced = match plan {
            Node::Sum(_, groups) => rows.sum_promoted(groups.as_deref(), compensate)?,
            Node::Axis(_, shape, axis) => rows.sum_axis_promoted(shape, *axis, compensate)?,
            _ => return Err(AlgebraError::Shape),
        };
        if matches!(self, Self::Values(_)) {
            return Self::numbers(reduced.values().map(|row| row.offset.real()).collect());
        }
        Ok(Self::Rows(reduced))
    }
}

impl Expression {
    fn key(&self) -> usize {
        Arc::as_ptr(&self.0) as usize
    }

    /// Borrow the immutable operation for serialization or inspection.
    pub fn node(&self) -> &Node {
        &self.0
    }

    /// Declare the expected number of coordinates before assigning values.
    pub fn input(id: InputId, width: usize) -> Self {
        Self(Arc::new(Node::Input(id, width)))
    }

    /// Capture an immutable numerical version, including any local selector.
    pub fn values(data: Snapshot<f64>) -> Self {
        Self(Arc::new(Node::Fixed(Resolved::Values(data))))
    }

    /// Capture a decision, uncertainty, constant or already compiled family.
    pub fn rows(rows: Affine) -> Self {
        Self(Arc::new(Node::Fixed(Resolved::Rows(rows))))
    }

    /// Apply the ordinary indexed parameter operation with scalar broadcast.
    pub fn arithmetic(&self, op: Arithmetic, rhs: &Self) -> Self {
        Self(Arc::new(Node::Arithmetic(op, self.clone(), rhs.clone())))
    }

    /// Combine affine rows using their local-to-result owner translations.
    pub fn combine(&self, rhs: &Self, operation: &str, owners: (Vec<usize>, Vec<usize>)) -> Self {
        Self(Arc::new(Node::Combine(
            self.clone(),
            rhs.clone(),
            operation.into(),
            owners.0,
            owners.1,
        )))
    }

    /// Apply a coordinate projection to a factor before scaling a family.
    pub fn scale_indexed(&self, factor: &Self, digits: Vec<(usize, Vec<usize>)>) -> Self {
        Self(Arc::new(Node::Scale(
            self.clone(),
            factor.clone(),
            digits,
            None,
        )))
    }

    /// Validate selected signs at binding time, normalizing inequalities
    /// only and preserving signed equalities and affine division.
    pub fn scale_relation(
        &self,
        factor: &Self,
        digits: Vec<(usize, Vec<usize>)>,
        inequality: bool,
        divide: bool,
    ) -> Self {
        Self(Arc::new(Node::Scale(
            self.clone(),
            factor.clone(),
            digits,
            Some((inequality, divide)),
        )))
    }

    /// Select ordered occurrences. A gap is allowed for padded parameters.
    pub fn select(&self, positions: Vec<Option<usize>>) -> Self {
        Self(Arc::new(Node::Select(self.clone(), positions)))
    }

    /// Retain a compact native coordinate selector for a deferred selection.
    pub fn view(&self, selector: Selector) -> Self {
        Self(Arc::new(Node::View(self.clone(), selector)))
    }

    /// Project a smaller operand onto the target coordinate order.
    pub fn project(
        &self,
        width: usize,
        digits: &[(usize, Vec<usize>)],
    ) -> Result<Self, AlgebraError> {
        let mut ids = Vec::new();
        ids.try_reserve_exact(width)
            .map_err(|_| AlgebraError::Shape)?;
        for i in 0..width {
            ids.push(Some(crate::affine::factor_index(i, digits)?));
        }
        Ok(self.select(ids))
    }

    /// Sum in encounter order. None denotes one total, even for an empty set.
    pub fn sum(&self, groups: Option<Vec<Vec<usize>>>) -> Self {
        Self(Arc::new(Node::Sum(self.clone(), groups)))
    }

    /// Reduce a Cartesian axis without expanding its member tuples.
    pub fn sum_axis(&self, shape: Vec<usize>, axis: usize) -> Self {
        Self(Arc::new(Node::Axis(self.clone(), shape, axis)))
    }

    fn sources(&self) -> [Option<&Self>; 2] {
        match self.0.as_ref() {
            Node::Input(..) | Node::Fixed(_) => [None, None],
            Node::View(x, _) | Node::Select(x, _) | Node::Sum(x, _) | Node::Axis(x, ..) => {
                [Some(x), None]
            }
            Node::Arithmetic(_, a, b) | Node::Combine(a, b, ..) | Node::Scale(a, b, ..) => {
                [Some(a), Some(b)]
            }
        }
    }
}

/// A binding is independent of the template. Cloning it before assigning
/// another batch gives an inexpensive transaction with shared immutable data.
#[derive(Clone, Default)]
pub struct Bindings {
    inputs: HashMap<InputId, Snapshot<f64>>,
    results: HashMap<usize, Cached>,
    compensate_integers: bool,
}

impl Bindings {
    /// Choose the same compensated mixed integer policy as ordinary sums.
    pub fn new(compensate_integers: bool) -> Self {
        Self {
            compensate_integers,
            ..Self::default()
        }
    }

    /// Inputs are write-once within this instance. Use a fresh binding to
    /// evaluate the same graph again with a different assignment.
    pub fn assign(&mut self, id: InputId, values: Snapshot<f64>) -> Result<(), AlgebraError> {
        if self.inputs.contains_key(&id) {
            return Err(AlgebraError::Shape);
        }
        for position in 0..values.len() {
            if !values
                .get(position)
                .map_err(|_| AlgebraError::Index)?
                .is_finite()
            {
                return Err(AlgebraError::Overflow);
            }
        }
        self.inputs.insert(id, values);
        Ok(())
    }

    /// Expose immutable assignments for detached persistence.
    pub fn inputs(&self) -> impl Iterator<Item = (InputId, &Snapshot<f64>)> {
        self.inputs.iter().map(|(&id, value)| (id, value))
    }

    fn store(&mut self, expr: &Expression, result: Resolved) {
        self.results.insert(
            expr.key(),
            Cached {
                _expression: expr.clone(),
                result,
            },
        );
    }

    fn load(&mut self, expr: &Expression, id: InputId, width: usize) -> Result<bool, AlgebraError> {
        let Some(values) = self.inputs.get(&id) else {
            return Ok(false);
        };
        if values.len() != width {
            return Err(AlgebraError::Shape);
        }
        self.store(expr, Resolved::Values(values.clone()));
        Ok(true)
    }

    fn assigned(&self, expr: &Expression, blocked: &HashSet<usize>) -> bool {
        self.results.contains_key(&expr.key()) || blocked.contains(&expr.key())
    }

    /// Bind only uncomputed dependencies in operand order. Resolved portions
    /// of a partial expression survive until the remaining inputs arrive.
    pub fn resolve(&mut self, root: &Expression) -> Result<Resolved, BindingError> {
        let mut pending = vec![(root, false)];
        let mut missing = BTreeSet::new();
        let mut blocked = HashSet::new();
        while let Some((expr, ready)) = pending.pop() {
            if self.assigned(expr, &blocked) {
                continue;
            }
            if let Node::Input(id, width) = expr.0.as_ref() {
                if !self.load(expr, *id, *width)? {
                    missing.insert(*id);
                    blocked.insert(expr.key());
                }
                continue;
            }
            let mut sources = expr.sources().into_iter().flatten();
            if !ready {
                pending.push((expr, true));
                pending.extend(sources.rev().map(|child| (child, false)));
            } else if sources.any(|child| blocked.contains(&child.key())) {
                blocked.insert(expr.key());
            } else {
                self.finish(expr)?;
            }
        }
        Ok(self
            .results
            .get(&root.key())
            .map(|cached| cached.result.clone())
            .unwrap_or_else(|| Resolved::Unresolved(missing.into_iter().collect())))
    }

    fn finish(&mut self, expr: &Expression) -> Result<(), BindingError> {
        let value = self.evaluate(expr)?;
        self.store(expr, value);
        Ok(())
    }

    fn evaluate(&self, expr: &Expression) -> Result<Resolved, BindingError> {
        let values = |x: &Expression| &self.results[&x.key()].result;
        let node = expr.node();
        match node {
            Node::Input(..) => Err(AlgebraError::Index),
            Node::Fixed(value) => Ok(value.clone()),
            Node::Arithmetic(op, a, b) => return values(a).arithmetic(*op, values(b)),
            Node::Combine(a, b, op, left, right) => values(a).combine(values(b), (left, right), op),
            Node::Scale(source, factor, digits, relation) => {
                values(source).scale(values(factor), digits, *relation)
            }
            Node::View(x, positions) => values(x).view(positions),
            Node::Select(x, positions) => values(x).select(positions),
            Node::Sum(x, _) | Node::Axis(x, ..) => values(x).sum(node, self.compensate_integers),
        }
        .map_err(Into::into)
    }
}

#[cfg(test)]
mod tests;
