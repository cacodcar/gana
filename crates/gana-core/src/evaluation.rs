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
    /// NumPy binary64 uses ordinary, occurrence-ordered addition. Python's
    /// compensated float prefix ends on the first such product.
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

/// Decision and parameter sums have separate rounding and sign conventions.
pub fn evaluate(
    decisions: Vec<(Scalar, Scalar)>,
    rhs: Scalar,
    parameters: Vec<(Scalar, Scalar)>,
    compensate: bool,
) -> Result<Scalar, AlgebraError> {
    dot(decisions, compensate)?
        .minus(rhs)?
        .minus(dot(parameters, compensate)?)
}

/// Retry from untouched offsets when a narrow prefix or addend overflowed.
/// The packed result must still have a lossless Number representation.
pub(crate) fn offset_sum(offsets: Vec<Number>, compensate: bool) -> Result<Number, AlgebraError> {
    let terms = offsets.into_iter().map(|n| match n {
        Number::Real(0.) => (Scalar::Small(0), Scalar::Small(1)),
        n => (Scalar::from(n), Scalar::Small(-1)),
    });
    match dot(terms.collect(), compensate)?.product(Scalar::Small(-1))? {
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
