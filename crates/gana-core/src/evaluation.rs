//! Ordered affine evaluation with exact integer promotion. Keep arbitrary
//! precision out of packed rows so ordinary numerical models stay compact.
use crate::{AlgebraError, Number};
use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::ToPrimitive;
use std::cmp::Ordering;
use std::collections::HashMap;

#[derive(Debug, Clone, PartialEq)]
pub enum Scalar {
    Small(i128),
    Integer(BigInt),
    Real(f64),
    /// In mixed sums, a NumPy binary64 product ends the compensated
    /// built-in prefix. Uniform NumPy inputs retain their result type.
    Numpy(f64),
    Rational(BigRational),
}

impl From<Number> for Scalar {
    fn from(value: Number) -> Self {
        match value {
            Number::Integer(n) => Self::Small(n),
            Number::Real(x) => Self::Real(x),
        }
    }
}

impl Scalar {
    /// Keep exact integer order even when both endpoints round to the same double.
    pub fn ordered(&self, upper: &Self) -> bool {
        self.numeric_cmp(upper).is_some_and(|o| !o.is_gt())
    }

    /// A varying theta may extrapolate. A fixed coordinate is immutable.
    pub fn point(&self, upper: &Self, supplied: Option<&Self>) -> Result<(), &'static str> {
        match (self.equivalent(upper), supplied) {
            (false, None) => Err("Expected mp_values for varying thetas"),
            (true, Some(p)) if !self.equivalent(p) => Err("Cannot change a fixed theta"),
            _ => Ok(()),
        }
    }

    /// Symbolic scaling checks all known values without assigning missing data.
    pub fn check_scale(
        values: &[Option<f64>],
        divide: bool,
        theta: Option<(usize, bool)>,
    ) -> Result<(), AlgebraError> {
        if divide && values.contains(&Some(0.)) {
            return Err(AlgebraError::ZeroDivisor);
        }
        if let Some((rows, single)) = theta {
            Self::theta_shape(rows, values.len(), single).map_err(|_| AlgebraError::Shape)?;
            if values.iter().flatten().any(|v| !v.is_finite()) {
                return Err(AlgebraError::InvalidScale);
            }
        }
        Ok(())
    }

    pub fn theta_factors(rows: usize, factors: &[f64], scalar: bool) -> Result<(), &'static str> {
        if factors.iter().any(|x| !x.is_finite()) {
            return Err("Theta scaling requires finite coefficients");
        }
        Self::theta_shape(rows, factors.len(), scalar)
    }

    pub fn theta_shape(rows: usize, count: usize, scalar: bool) -> Result<(), &'static str> {
        if count != if scalar { 1 } else { rows } {
            return Err("Theta scaling requires one coefficient per interval");
        }
        Ok(())
    }

    /// Select each factor by the interval's output coordinate. Scaling an
    /// independent interval never changes the owner of an affine term.
    pub fn scale_intervals(
        pairs: Vec<(Self, Self)>,
        factors: &[f64],
        digits: &[crate::axes::Digit],
        divide: bool,
    ) -> Result<Vec<(Self, Self)>, AlgebraError> {
        if digits.is_empty() && pairs.len() != factors.len() {
            return Err(AlgebraError::Shape);
        }
        pairs
            .into_iter()
            .enumerate()
            .map(|(i, (lo, hi))| {
                let j = if digits.is_empty() {
                    i
                } else {
                    crate::axes::projection_at(digits, i)?
                };
                let factor = *factors.get(j).ok_or(AlgebraError::Index)?;
                Self::interval(lo, hi, factor, divide)
            })
            .collect()
    }

    /// Transform an independent closed interval without touching the affine
    /// coefficients of its source. Infinite endpoints are valid bounds.
    pub fn interval(
        lo: Self,
        hi: Self,
        factor: f64,
        divide: bool,
    ) -> Result<(Self, Self), AlgebraError> {
        if !factor.is_finite() {
            return Err(AlgebraError::InvalidScale);
        }
        if factor == 0. {
            return if divide {
                Err(AlgebraError::ZeroDivisor)
            } else {
                Ok((Self::Small(0), Self::Small(0)))
            };
        }
        let transform = |x: f64| if divide { x / factor } else { x * factor };
        let a = transform(lo.float()?);
        let b = transform(hi.float()?);
        Ok(if a > b {
            (Self::Real(b), Self::Real(a))
        } else {
            (Self::Real(a), Self::Real(b))
        })
    }

    /// Both normalization and recovery reverse the sign for maximization.
    pub fn orient(self, sense: crate::ObjectiveSense) -> Self {
        if sense == crate::ObjectiveSense::Minimize {
            return self;
        }
        match self {
            Self::Real(v) => Self::Real(-v),
            Self::Numpy(v) => Self::Numpy(-v),
            Self::Rational(v) => Self::Rational(-v),
            Self::Integer(v) => Self::Integer(-v),
            Self::Small(v) => v
                .checked_neg()
                .map_or_else(|| Self::Integer(-BigInt::from(v)), Self::Small),
        }
    }

    /// Compare staged integers and rationals against the exact binary value
    /// of a floating operand, including beyond the binary64 integer range.
    pub(crate) fn numeric_cmp(&self, other: &Self) -> Option<Ordering> {
        match (self, other) {
            (Self::Small(a), Self::Small(b)) => Some(a.cmp(b)),
            (Self::Real(a) | Self::Numpy(a), Self::Real(b) | Self::Numpy(b)) => a.partial_cmp(b),
            (Self::Real(a) | Self::Numpy(a), b) => {
                if !a.is_finite() {
                    return a.partial_cmp(&0.);
                }
                Some(BigRational::from_float(*a)?.cmp(&b.clone().rational()))
            }
            (a, b @ (Self::Real(_) | Self::Numpy(_))) => b.numeric_cmp(a).map(Ordering::reverse),
            (a, b) => Some(a.clone().rational().cmp(&b.clone().rational())),
        }
    }

    pub fn equivalent(&self, other: &Self) -> bool {
        self.numeric_cmp(other) == Some(Ordering::Equal)
    }

    pub fn float(&self) -> Result<f64, AlgebraError> {
        match self {
            Self::Real(x) | Self::Numpy(x) => Ok(*x),
            Self::Rational(x) => x
                .to_f64()
                .filter(|v| v.is_finite())
                .ok_or(AlgebraError::Overflow),
            Self::Small(x) => Ok(*x as f64),
            Self::Integer(x) => x
                .to_f64()
                .filter(|x| x.is_finite())
                .ok_or(AlgebraError::Overflow),
        }
    }

    fn integer(self) -> BigInt {
        match self {
            Self::Small(n) => n.into(),
            Self::Integer(n) => n,
            Self::Real(_) | Self::Numpy(_) | Self::Rational(_) => unreachable!(),
        }
    }

    pub(crate) fn rational(self) -> BigRational {
        match self {
            Self::Rational(v) => v,
            n => BigRational::from_integer(n.integer()),
        }
    }

    fn product(self, b: Self) -> Result<Self, AlgebraError> {
        Ok(match (self, b) {
            (Self::Small(a), Self::Small(b)) => a
                .checked_mul(b)
                .map(Self::Small)
                .unwrap_or_else(|| Self::Integer(BigInt::from(a) * b)),
            (Self::Numpy(a), b @ Self::Rational(_)) => Self::Real(a * b.float()?),
            (Self::Numpy(a), b) | (b, Self::Numpy(a)) => Self::Numpy(a * b.float()?),
            (Self::Real(a), b) | (b, Self::Real(a)) => Self::Real(a * b.float()?),
            (Self::Rational(a), b) | (b, Self::Rational(a)) => Self::Rational(a * b.rational()),
            (a, b) => Self::Integer(a.integer() * b.integer()),
        })
    }

    pub(crate) fn plus(self, b: Self) -> Result<Self, AlgebraError> {
        Ok(match (self, b) {
            (Self::Small(a), Self::Small(b)) => a
                .checked_add(b)
                .map(Self::Small)
                .unwrap_or_else(|| Self::Integer(BigInt::from(a) + b)),
            (Self::Numpy(a), b @ Self::Rational(_)) => Self::Real(a + b.float()?),
            (Self::Numpy(a), b) | (b, Self::Numpy(a)) => Self::Numpy(a + b.float()?),
            (Self::Real(a), b) | (b, Self::Real(a)) => Self::Real(a + b.float()?),
            (Self::Rational(a), b) | (b, Self::Rational(a)) => Self::Rational(a + b.rational()),
            (a, b) => Self::Integer(a.integer() + b.integer()),
        })
    }

    fn minus(self, b: Self) -> Result<Self, AlgebraError> {
        self.plus(b.product(Self::Small(-1))?)
    }
}

/// Group repeated columns in first-occurrence order, preserving explicit zeros.
pub fn collect_columns<K: Copy + Eq + std::hash::Hash>(
    terms: Vec<(K, Scalar)>,
) -> Result<Vec<(K, Scalar)>, AlgebraError> {
    let mut positions = HashMap::new();
    let mut result = Vec::new();
    for (k, a) in terms {
        let i = *positions.entry(k).or_insert_with(|| {
            result.push((k, Scalar::Small(0)));
            result.len() - 1
        });
        let value = std::mem::replace(&mut result[i].1, Scalar::Small(0));
        result[i].1 = value.plus(a)?;
    }
    Ok(result)
}

fn corrected(value: f64) -> bool {
    value != 0. && value.is_finite()
}

fn residual(total: f64, value: f64, next: f64) -> f64 {
    if total.abs() >= value.abs() {
        (total - next) + value
    } else {
        (value - next) + total
    }
}

fn finish(sum: Scalar, correction: f64) -> Result<Scalar, AlgebraError> {
    if corrected(correction) {
        return sum.plus(Scalar::Real(correction));
    }
    Ok(sum)
}

fn accumulate(
    sum: Scalar,
    product: Scalar,
    correction: &mut f64,
    compensate: bool,
) -> Result<Scalar, AlgebraError> {
    let Scalar::Real(total) = sum else {
        return sum.plus(product);
    };
    let value = product.float()?;
    let next = total + value;
    if compensate || matches!(product, Scalar::Real(_)) {
        *correction += residual(total, value, next);
    }
    Ok(Scalar::Real(next))
}

/// Integer prefixes remain exact. The runtime selects whether integer
/// addends following a real contribute to the floating correction.
pub(crate) fn dot(terms: Vec<(Scalar, Scalar)>, compensate: bool) -> Result<Scalar, AlgebraError> {
    let mut sum = Scalar::Small(0);
    let mut correction = 0.;
    let mut terms = terms.into_iter();
    while let Some((a, x)) = terms.next() {
        let product = a.product(x)?;
        // A non-built-in product ends the compensated prefix. Subsequent
        // operations follow each term's promotion rules in occurrence order.
        if matches!(product, Scalar::Rational(_) | Scalar::Numpy(_)) {
            let initial = finish(sum, correction)?.plus(product)?;
            return terms.try_fold(initial, |acc, (a, x)| acc.plus(a.product(x)?));
        }
        sum = accumulate(sum, product, &mut correction, compensate)?;
    }
    finish(sum, correction)
}

/// Only promote integers that fit exactly in binary64. When a product or
/// its residual cannot be represented, retry the entire row as rationals.
fn component(value: &Scalar) -> Option<f64> {
    match value {
        Scalar::Real(x) if x.is_finite() => Some(*x),
        Scalar::Small(n) if n.unsigned_abs() <= 1 << 53 => Some(*n as f64),
        _ => None,
    }
}

fn binary_row<'a>(
    terms: impl Iterator<Item = (f64, &'a Scalar, &'a Scalar)>,
    offset: &Scalar,
    sign: f64,
) -> Option<f64> {
    let mut sum = crate::precision::Sum::default();
    sum.add(sign * component(offset)?);
    for (direction, a, x) in terms {
        if !sum.product(direction * component(a)?, component(x)?) {
            return None;
        }
    }
    Some(sum.total())
}

fn exact_component(value: &Scalar) -> Option<BigRational> {
    match value {
        Scalar::Real(x) => BigRational::from_float(*x),
        Scalar::Small(_) | Scalar::Integer(_) => Some(value.clone().rational()),
        Scalar::Rational(_) | Scalar::Numpy(_) => None,
    }
}

fn signed(value: BigRational, sign: f64) -> BigRational {
    if sign < 0. {
        -value
    } else {
        value
    }
}

/// A uniform NumPy vector has one result type. Fraction coordinates may
/// enter the real kernel only when every coordinate is exactly representable
/// and the row already has a real result.
fn real_coordinates(terms: &[(Scalar, Scalar)], numpy: bool) -> Option<Vec<(Scalar, Scalar)>> {
    terms
        .iter()
        .map(|(weight, value)| {
            let x = match (numpy, value) {
                (true, Scalar::Numpy(x)) => *x,
                (false, Scalar::Rational(q)) => {
                    let x = q.to_f64()?;
                    if BigRational::from_float(x)?.ne(q) {
                        return None;
                    }
                    x
                }
                _ => return None,
            };
            Some((weight.clone(), Scalar::Real(x)))
        })
        .collect()
}

/// Retain ordered promotion for mixed inputs and exact arithmetic for
/// integer or rational results. Round a real row once across both sums.
pub(crate) fn real_affine(
    decisions: &[(Scalar, Scalar)],
    offset: &Scalar,
    sign: f64,
    parameters: &[(Scalar, Scalar)],
) -> Option<Scalar> {
    let first = decisions.first().or_else(|| parameters.first());
    let numpy = match first {
        Some((_, Scalar::Numpy(_))) => true,
        Some((_, Scalar::Rational(_))) => false,
        _ => return builtin_affine(decisions, offset, sign, parameters),
    };
    // A bare variable contributes an integer unit weight. A different
    // term can still promote the entire row to a floating result.
    if !numpy
        && !matches!(offset, Scalar::Real(_))
        && !decisions
            .iter()
            .chain(parameters)
            .any(|(weight, _)| matches!(weight, Scalar::Real(_)))
    {
        return None;
    }
    let decisions = real_coordinates(decisions, numpy)?;
    let parameters = real_coordinates(parameters, numpy)?;
    let value = builtin_affine(&decisions, offset, sign, &parameters)?;
    match (numpy, value) {
        (true, Scalar::Real(x)) => Some(Scalar::Numpy(x)),
        (_, value) => Some(value),
    }
}

fn builtin_affine(
    decisions: &[(Scalar, Scalar)],
    offset: &Scalar,
    sign: f64,
    parameters: &[(Scalar, Scalar)],
) -> Option<Scalar> {
    let mut terms = decisions
        .iter()
        .map(|(a, x)| (1., a, x))
        .chain(parameters.iter().map(|(a, x)| (-1., a, x)));
    if !matches!(offset, Scalar::Real(_))
        && !terms
            .clone()
            .any(|(_, a, x)| matches!(a, Scalar::Real(_)) || matches!(x, Scalar::Real(_)))
    {
        return None;
    }
    if let Some(result) = binary_row(terms.clone(), offset, sign) {
        return Some(Scalar::Real(result));
    }
    let start = signed(exact_component(offset)?, sign);
    let total = terms.try_fold(start, |acc, (direction, a, x)| {
        Some(acc + signed(exact_component(a)? * exact_component(x)?, direction))
    })?;
    total.to_f64().filter(|x| x.is_finite()).map(Scalar::Real)
}

/// Round the complete real expression after subtracting the RHS and theta terms.
pub fn evaluate(
    decisions: Vec<(Scalar, Scalar)>,
    rhs: Scalar,
    parameters: Vec<(Scalar, Scalar)>,
    compensate: bool,
) -> Result<Scalar, AlgebraError> {
    if let Some(value) = real_affine(&decisions, &rhs, -1., &parameters) {
        return Ok(value);
    }
    dot(decisions, compensate)?
        .minus(rhs)?
        .minus(dot(parameters, compensate)?)
}

/// Operands outside the packed integer range still use the same ordered
/// occurrence kernel. The host only attaches variable and interval labels.
pub enum Operand {
    Missing,
    Decision,
    Parameter(Scalar),
    Theta,
    Row(Vec<Scalar>, Scalar, Vec<Scalar>),
}

type Components = (Vec<Scalar>, Scalar, Vec<Scalar>);

impl Operand {
    fn components(self) -> Components {
        use Scalar::Small;
        match self {
            Self::Missing => (vec![], Small(0), vec![]),
            Self::Decision => (vec![Small(1)], Small(0), vec![]),
            Self::Parameter(value) => (
                vec![],
                value.orient(crate::ObjectiveSense::Maximize),
                vec![],
            ),
            Self::Theta => (vec![], Small(0), vec![Small(-1)]),
            Self::Row(a, b, t) => (a, b, t),
        }
    }

    pub fn combine(self, other: Self, op: &str) -> Result<Components, AlgebraError> {
        let (terms, base, theta, factor) = match (op, self) {
            ("mul", Self::Parameter(scale)) => (vec![], None, vec![], scale),
            ("add" | "sub", left) => {
                let (a, b, t) = left.components();
                (
                    a,
                    Some(b),
                    t,
                    Scalar::Small(if op == "sub" { -1 } else { 1 }),
                )
            }
            _ => return Err(AlgebraError::Nonlinear),
        };
        let (a, b, t) = other.components();
        let (values, rhs) = combine_terms(terms, base, a, b, factor.clone())?;
        let mut parameters = theta;
        for v in t {
            parameters.push(factor.clone().product(v)?);
        }
        Ok((values, rhs, parameters))
    }
}

/// A first-use table over an immutable expression. One value is supplied
/// per distinct member. Repetition and cancellation remain in the batch.
pub struct EvaluationPlan {
    batch: crate::Affine,
    members: Vec<(usize, Vec<usize>)>,
    slots: HashMap<(usize, usize), (usize, usize)>,
}

impl EvaluationPlan {
    pub fn new(batch: &crate::Affine) -> Self {
        let mut members: Vec<(usize, Vec<usize>)> = Vec::new();
        let mut owners = HashMap::new();
        let mut slots = HashMap::new();
        for row in batch.values() {
            for t in row.terms {
                slots.entry((t.owner, t.member)).or_insert_with(|| {
                    let group = *owners.entry(t.owner).or_insert_with(|| {
                        members.push((t.owner, Vec::new()));
                        members.len() - 1
                    });
                    let ids = &mut members[group].1;
                    ids.push(t.member);
                    (group, ids.len() - 1)
                });
            }
        }
        Self {
            batch: batch.clone(),
            members,
            slots,
        }
    }

    pub fn members(&self) -> &[(usize, Vec<usize>)] {
        &self.members
    }

    /// Inputs are grouped by first owner use, not by global solver column.
    pub fn evaluate(
        &self,
        inputs: &[(bool, Vec<Scalar>)],
        compensate: bool,
    ) -> Result<Vec<Scalar>, AlgebraError> {
        if inputs.len() != self.members.len()
            || inputs
                .iter()
                .zip(&self.members)
                .any(|((_, v), (_, m))| v.len() != m.len())
        {
            return Err(AlgebraError::Shape);
        }
        self.batch
            .values()
            .map(|row| {
                let mut decisions = Vec::new();
                let mut parameters = Vec::new();
                for t in row.terms {
                    let (group, slot) = self.slots[&(t.owner, t.member)];
                    let (theta, values) = &inputs[group];
                    let value = values[slot].clone();
                    let a = Scalar::from(t.coefficient);
                    if *theta {
                        parameters.push((a.orient(crate::ObjectiveSense::Maximize), value));
                    } else {
                        decisions.push((a, value));
                    }
                }
                let rhs = Scalar::from(row.offset).orient(crate::ObjectiveSense::Maximize);
                evaluate(decisions, rhs, parameters, compensate)
            })
            .collect()
    }
}

/// Project exceptional groups onto live positions. Padding has no term,
/// but a theta window retains its output slot even if every input is absent.
pub struct Subtotal {
    pub representative: usize,
    pub positions: Vec<usize>,
    pub rhs: Scalar,
}

pub fn subtotals(
    offsets: &[Option<Scalar>],
    groups: Option<Vec<Vec<usize>>>,
    keep_empty: bool,
    compensate: bool,
) -> Result<Vec<Subtotal>, AlgebraError> {
    let total = groups.is_none();
    let groups = groups.unwrap_or_else(|| vec![(0..offsets.len()).collect()]);
    let mut result = Vec::with_capacity(groups.len());
    for positions in groups {
        let representative = positions.first().copied().unwrap_or(0);
        let mut selected = Vec::new();
        let mut terms = Vec::new();
        for i in positions {
            if let Some(v) = offsets.get(i).ok_or(AlgebraError::Index)? {
                selected.push(i);
                terms.push((v.clone(), Scalar::Small(1)));
            }
        }
        if total || keep_empty || !selected.is_empty() {
            result.push(Subtotal {
                representative,
                positions: selected,
                rhs: dot(terms, compensate)?,
            });
        }
    }
    Ok(result)
}

/// Retry from untouched offsets when a narrow prefix or addend overflowed.
/// The packed result must still have a lossless Number representation.
pub(crate) fn offset_sum(offsets: Vec<Number>, compensate: bool) -> Result<Number, AlgebraError> {
    let terms = offsets.into_iter().map(|n| match n {
        Number::Real(0.) => (Scalar::Small(0), Scalar::Small(1)),
        n => (Scalar::from(n), Scalar::Small(-1)),
    });
    packed(dot(terms.collect(), compensate)?.product(Scalar::Small(-1))?)
}

pub(crate) fn packed(value: Scalar) -> Result<Number, AlgebraError> {
    match value {
        Scalar::Rational(_) | Scalar::Numpy(_) => Err(AlgebraError::Shape),
        Scalar::Small(n) => Ok(Number::Integer(n)),
        Scalar::Real(x) => Ok(Number::Real(x)),
        Scalar::Integer(n) => n
            .to_i128()
            .map(Number::Integer)
            .ok_or(AlgebraError::Overflow),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use Scalar::{Real as R, Small as I};
    #[test]
    fn interval_scaling_keeps_infinite_endpoints_and_divides_directly() {
        assert_eq!(
            Scalar::interval(R(f64::NEG_INFINITY), R(f64::INFINITY), -0., false),
            Ok((I(0), I(0)))
        );
        assert_eq!(
            Scalar::interval(I(2), R(f64::INFINITY), -2., false),
            Ok((R(f64::NEG_INFINITY), R(-4.)))
        );
        assert_eq!(
            Scalar::interval(I(7), I(10), 10., true),
            Ok((R(0.7), R(1.)))
        );
        assert_eq!(
            Scalar::interval(I(0), I(1), 0., true),
            Err(AlgebraError::ZeroDivisor)
        );
        assert_eq!(
            Scalar::interval(I(0), I(1), f64::INFINITY, false),
            Err(AlgebraError::InvalidScale)
        );
    }

    #[test]
    fn evaluate_before_column_cancellation() {
        for (first, value) in [(3, 4), (4, 6), (1, 0), (3, 4)] {
            assert_eq!(
                evaluate(vec![(I(first), I(2)), (I(-1), I(2))], I(0), vec![], true),
                Ok(I(value))
            );
        }
        let v = 1i128 << 100;
        assert_eq!(
            evaluate(
                vec![(I(v), I(v)), (I(3), I(4))],
                I(1),
                vec![(I(v), I(v))],
                true
            )
            .unwrap(),
            Scalar::Integer(11.into())
        );
        assert_eq!(
            evaluate(
                vec![(R(1e18), I(1)), (R(1.), I(1)), (R(-1e18), I(1))],
                I(0),
                vec![],
                true
            ),
            Ok(R(1.))
        );
    }
    #[test]
    fn fraction_ends_the_compensated_prefix() {
        let one = Scalar::Rational(BigRational::from_integer(1.into()));
        let v = vec![
            (R(1e16), I(1)),
            (R(1.), I(1)),
            (one, I(1)),
            (R(-1e16), I(1)),
        ];
        assert_eq!(dot(v, true), Ok(R(0.)));
    }
    #[test]
    fn numpy_products_keep_their_rounding_and_the_completed_prefix() {
        use Scalar::Numpy as N;
        let mut terms = vec![(R(1e16), I(1)), (I(1), R(1.)), (R(-1e16), I(1))];
        terms.push((I(2), N(1.)));
        assert_eq!(dot(terms.clone(), true), Ok(N(3.)));
        terms[0].1 = N(1.);
        assert_eq!(evaluate(terms, I(1), vec![], true), Ok(N(1.)));
        assert!(N(3.).equivalent(&I(3)));
        assert!(R(3.).equivalent(&N(3.)));
        assert_eq!(N(3.).orient(crate::ObjectiveSense::Maximize), N(-3.));
        let third = Scalar::Rational(BigRational::new(1.into(), 3.into()));
        assert_eq!(N(3.).product(third.clone()), Ok(R(1.)));
        assert_eq!(N(1.).plus(third.clone()), Ok(R(4. / 3.)));
        assert_eq!(third.product(N(3.)), Ok(N(1.)));
    }

    #[test]
    fn preserve_order_after_overflow() {
        let rows =
            collect_columns(vec![(3, I(i128::MAX)), (1, I(2)), (3, I(1)), (1, I(-2))]).unwrap();
        assert_eq!(
            rows,
            vec![(3, Scalar::Integer(BigInt::from(1) << 127)), (1, I(0))]
        );
    }
}

/// Combine ordered entries from two detached scalar rows. The layout and
/// display labels are independent of the arithmetic. No column is merged.
pub fn combine_terms(
    mut left: Vec<Scalar>,
    base: Option<Scalar>,
    right: Vec<Scalar>,
    rhs: Scalar,
    factor: Scalar,
) -> Result<(Vec<Scalar>, Scalar), AlgebraError> {
    left.reserve(right.len());
    for a in right {
        left.push(factor.clone().product(a)?);
    }
    let value = factor.product(rhs)?;
    Ok((
        left,
        match base {
            Some(b) => b.plus(value)?,
            None => value,
        },
    ))
}

#[test]
fn combine_detached_occurrences() {
    use Scalar::Small as N;
    let (a, b) = combine_terms(vec![N(3)], Some(N(2)), vec![N(1), N(7)], N(1), N(-1)).unwrap();
    assert_eq!((a, b), (vec![N(3), N(-1), N(-7)], N(1)));
    let (a, b) = combine_terms(vec![], None, vec![N(i128::MAX)], N(0), N(2)).unwrap();
    assert_eq!(a, [Scalar::Integer(BigInt::from(i128::MAX) * 2)]);
    assert_eq!(b, N(0));
}
