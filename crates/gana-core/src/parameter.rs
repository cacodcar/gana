//! Elementwise parameter arithmetic shares the operations used for binding.

use crate::{AlgebraError, Arithmetic, Scalar, Snapshot, StorageError};
use num_traits::Zero;
use std::cmp::Ordering;

/// Domain policy is independent of storage. A one-member axis is a vector.
#[derive(Debug, PartialEq, Eq)]
pub struct ParameterPlan {
    pub size: usize,
    pub right_domain: bool,
    pub fold: bool,
}

impl ParameterPlan {
    pub fn new(
        left: (usize, bool, bool),
        right: (usize, bool, bool),
    ) -> Result<Self, AlgebraError> {
        let (m, a, constant_a) = left;
        let (n, b, constant_b) = right;
        let size = match (a, b) {
            (true, _) if m != 1 => return Err(AlgebraError::Shape),
            (_, true) if n != 1 => return Err(AlgebraError::Shape),
            (false, false) if m != n => return Err(AlgebraError::Shape),
            (true, _) => n,
            _ => m,
        };
        Ok(Self {
            size,
            right_domain: a && !b,
            fold: size != 0 && constant_a && constant_b,
        })
    }

    /// Empty data are never a positive predicate, except structural equality.
    pub fn empty_test(&self, relation: &str, named: bool, both_empty: bool) -> Option<bool> {
        (self.size == 0).then_some(!named && relation == "eq" && both_empty)
    }
}

/// The frontend distinguishes a scalar from a one-member indexed family
/// before requesting a broadcast. A scalar also broadcasts over an empty set.
fn width(a: usize, b: usize) -> Result<usize, StorageError> {
    match (a, b) {
        (1, n) | (n, 1) => Ok(n),
        (m, n) if m == n => Ok(n),
        _ => Err(StorageError::Length),
    }
}

/// Broadcast only after declaration-level shape checks have succeeded.
pub fn partial_values(
    left: &[Option<f64>],
    right: &[Option<f64>],
    op: Arithmetic,
) -> Result<Vec<Option<f64>>, (AlgebraError, usize)> {
    let n = width(left.len(), right.len()).map_err(|_| (AlgebraError::Shape, 0))?;
    (0..n)
        .map(|i| {
            let a = left[if left.len() == 1 { 0 } else { i }];
            let b = right[if right.len() == 1 { 0 } else { i }];
            op.partial(a, b).map_err(|e| (e, i))
        })
        .collect()
}

impl Snapshot<f64> {
    fn at_or_scalar(&self, i: usize) -> Result<f64, StorageError> {
        self.get(if self.len() == 1 { 0 } else { i })
    }

    /// Work from captured versions, preserving each selector's local order.
    pub fn calculate(&self, op: Arithmetic, rhs: &Self) -> Result<Vec<f64>, AlgebraError> {
        // The unindexed API reports any unrepresentable power as overflow.
        // Indexed callers also distinguish non-real results for diagnostics.
        self.calculate_indexed(op, rhs)
            .map_err(|(error, _)| match error {
                AlgebraError::Nonlinear => AlgebraError::Overflow,
                other => other,
            })
    }

    /// Report the local occurrence of an arithmetic failure, even when a
    /// selector repeats a source coordinate. Shape errors precede all rows.
    pub fn calculate_indexed(
        &self,
        op: Arithmetic,
        rhs: &Self,
    ) -> Result<Vec<f64>, (AlgebraError, usize)> {
        let n = width(self.len(), rhs.len()).map_err(|_| (AlgebraError::Shape, 0))?;
        (0..n)
            .map(|i| {
                let a = self.at_or_scalar(i).map_err(|_| (AlgebraError::Index, i))?;
                let b = rhs.at_or_scalar(i).map_err(|_| (AlgebraError::Index, i))?;
                op.apply(a, b).map_err(|error| (error, i))
            })
            .collect()
    }

    /// Stop at the first decisive coordinate, including for a scalar bound.
    pub fn predicate(&self, other: &Self, relation: &str, any: bool) -> Result<bool, StorageError> {
        compare(self.len(), other.len(), relation, any, |i, j| {
            Ok(self.get(i)?.partial_cmp(&other.get(j)?))
        })
    }
}

impl Scalar {
    /// Raw staging buffers can hold two exact operands. Apply the operation
    /// before rounding its result into the ordinary f64 parameter payload.
    fn staged(&self, op: Arithmetic, rhs: &Self) -> Result<f64, AlgebraError> {
        use Arithmetic::*;
        if matches!(self, Self::Real(_) | Self::Numpy(_))
            || matches!(rhs, Self::Real(_) | Self::Numpy(_))
            || matches!(op, Negate | Absolute | Power)
        {
            return op.apply(self.float()?, rhs.float()?);
        }
        let a = self.clone().rational();
        let b = rhs.clone().rational();
        let value = match op {
            Add => a + b,
            Subtract => a - b,
            Multiply => a * b,
            Divide | Floor | Modulo if b.is_zero() => return Err(AlgebraError::ZeroDivisor),
            Divide => a / b,
            Floor => (a / b).floor(),
            Modulo => &a - (&a / &b).floor() * b,
            _ => unreachable!(),
        };
        Self::Rational(value).float()
    }

    pub fn calculate_staged(
        left: &[Self],
        op: Arithmetic,
        right: &[Self],
    ) -> Result<Vec<f64>, (AlgebraError, usize)> {
        let n = width(left.len(), right.len()).map_err(|_| (AlgebraError::Shape, 0))?;
        (0..n)
            .map(|k| {
                let a = &left[if left.len() == 1 { 0 } else { k }];
                let b = &right[if right.len() == 1 { 0 } else { k }];
                a.staged(op, b).map_err(|e| (e, k))
            })
            .collect()
    }

    /// Staged values can be exact even though registered payloads are f64.
    pub fn predicate(
        left: &[Self],
        right: &[Self],
        relation: &str,
        any: bool,
    ) -> Result<bool, StorageError> {
        compare(left.len(), right.len(), relation, any, |i, j| {
            Ok(left[i].numeric_cmp(&right[j]))
        })
    }
}

fn compare(
    left: usize,
    right: usize,
    relation: &str,
    any: bool,
    order: impl Fn(usize, usize) -> Result<Option<Ordering>, StorageError>,
) -> Result<bool, StorageError> {
    use Ordering::{Equal, Greater, Less};
    let n = width(left, right)?;
    let test: fn(Option<Ordering>) -> bool = match relation {
        "eq" => |o| o == Some(Equal),
        "ne" => |o| o != Some(Equal),
        "lt" => |o| o == Some(Less),
        "le" => |o| matches!(o, Some(Less | Equal)),
        "gt" => |o| o == Some(Greater),
        "ge" => |o| matches!(o, Some(Greater | Equal)),
        _ => return Err(StorageError::Index),
    };
    for k in 0..n {
        let i = if left == 1 { 0 } else { k };
        let j = if right == 1 { 0 } else { k };
        if test(order(i, j)?) == any {
            return Ok(any);
        }
    }
    Ok(!any)
}

/// Floor division follows the sign of the divisor. Recover the quotient
/// from the remainder before rounding, e.g. 1.0 // 0.1 is 9.0.
pub(crate) fn floor_pair(a: f64, b: f64) -> (f64, f64) {
    let mut r = a % b;
    let mut q = (a - r) / b;
    if r == 0.0 {
        r = 0.0_f64.copysign(b);
    } else if r.is_sign_negative() != b.is_sign_negative() {
        r += b;
        q -= 1.0;
    }
    let quotient = if q == 0.0 {
        0.0_f64.copysign(a / b)
    } else {
        let floor = q.floor();
        if q - floor > 0.5 {
            floor + 1.0
        } else {
            floor
        }
    };
    (quotient, r)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Payload;
    use Arithmetic::*;

    fn data(values: &[f64]) -> Snapshot<f64> {
        Payload::new(values.to_vec()).all().unwrap()
    }

    #[test]
    fn arithmetic_follows_membership_in_both_directions() {
        let input = data(&[4., -3., 6.]).take(vec![1, 2, 1]).unwrap();
        let two = data(&[2.]);
        assert_eq!(input.calculate(Power, &two).unwrap(), [9., 36., 9.]);
        assert_eq!(two.calculate(Subtract, &input).unwrap(), [5., -4., 5.]);
        assert_eq!(input.calculate(Negate, &input).unwrap(), [3., -6., 3.]);
        assert_eq!(input.calculate(Absolute, &input).unwrap(), [3., 6., 3.]);
        assert!(input.predicate(&two, "lt", true).unwrap());
        assert!(!two.predicate(&input, "lt", false).unwrap());
        assert!(two.calculate(Multiply, &data(&[])).unwrap().is_empty());
        assert_eq!(
            input.calculate(Add, &data(&[1., 2.])),
            Err(AlgebraError::Shape)
        );
        assert_eq!(
            input.calculate(Power, &data(&[0.5])),
            Err(AlgebraError::Overflow)
        );
    }

    #[test]
    fn round_only_after_exact_staged_arithmetic() {
        use Scalar::{Integer, Real as R, Small as I};
        let n = 1i128 << 100;
        let wide = Integer(num_bigint::BigInt::from(1) << 1200usize);
        let third = |a: i128| Scalar::Rational(num_rational::BigRational::new(a.into(), 3.into()));
        let a = [I(n + 1), third(n + 1)];
        let b = [I(n), third(n)];
        assert_eq!(
            Scalar::calculate_staged(&a, Subtract, &b),
            Ok(vec![1., 1. / 3.])
        );
        assert_eq!(I(-n).staged(Add, &a[0]), Ok(1.));
        assert_eq!(wide.staged(Multiply, &I(0)), Ok(0.));
        assert_eq!(wide.staged(Divide, &wide), Ok(1.));
        assert_eq!(b[0].staged(Floor, &a[0]), Ok(0.));
        assert_eq!(a[1].staged(Modulo, &b[1]), Ok(1. / 3.));
        assert_eq!(I(7).staged(Modulo, &I(-2)), Ok(-1.));
        assert_eq!(I(1).staged(Divide, &I(0)), Err(AlgebraError::ZeroDivisor));
        assert_eq!(
            Scalar::calculate_staged(&[R(2.)], Multiply, &[I(2), I(3)]),
            Ok(vec![4., 6.])
        );
        assert_eq!(
            Scalar::calculate_staged(&a, Multiply, &[I(3)]),
            Ok(vec![(3 * n) as f64, n as f64])
        );
    }

    #[test]
    fn compare_staged_numbers_before_any_float_conversion() {
        use Scalar::{Real as R, Small as I};
        let n = 1i128 << 60;
        let third = Scalar::Rational(num_rational::BigRational::new(1.into(), 3.into()));
        let a = [I(n + 1), third, R(f64::INFINITY)];
        let b = [R(n as f64), R(1. / 3.), I(i128::MAX)];
        assert_eq!(Scalar::predicate(&a, &b, "gt", false), Ok(true));
        assert_eq!(Scalar::predicate(&b, &a, "le", false), Ok(true));
        assert_eq!(Scalar::predicate(&a, &b, "eq", true), Ok(false));
        assert_eq!(Scalar::predicate(&[I(n)], &a, "ne", false), Ok(true));
        assert_eq!(Scalar::predicate(&a, &[I(n)], "ge", false), Ok(false));
        assert_eq!(
            Scalar::predicate(&[I(n)], &[I(n + 1)], "lt", false),
            Ok(true)
        );
        assert_eq!(
            Scalar::predicate(&a, &b, "?", false),
            Err(StorageError::Index)
        );
    }

    #[test]
    fn floor_and_remainder_preserve_rounding_and_signed_zeros() {
        assert_eq!(Floor.apply(1., 0.1), Ok(9.));
        assert_eq!(Floor.apply(-7., 2.), Ok(-4.));
        assert_eq!(Modulo.apply(7., -2.), Ok(-1.));
        assert_eq!(Modulo.apply(5., -0.), Err(AlgebraError::ZeroDivisor));
        assert!(Modulo.apply(4., -2.).unwrap().is_sign_negative());
        assert!(Floor.apply(-0., 3.).unwrap().is_sign_negative());
    }
}

#[cfg(test)]
mod selection_tests {
    use crate::{AlgebraError, Arithmetic, Coordinates, Payload};

    #[test]
    fn selected_values_can_outnumber_map_keys() {
        let data = Coordinates::cartesian(vec![vec![0, 1, 2], vec![0, 1]], vec![(); 6]).unwrap();
        let (subset, _) = data.product(vec![vec![2, 0, 2], vec![1, 1]]).unwrap();
        assert_eq!(data.distinct_len(), Ok(6));
        assert_eq!(subset.len(), Ok(6));
        assert_eq!(subset.distinct_len(), Ok(2));
        assert_eq!(data.freeze().unwrap().distinct_len(), Ok(6));
    }

    #[test]
    fn failures_follow_local_selection_order() {
        let data = Payload::new(vec![0.0, 1.0, f64::MAX]).all().unwrap();
        let selected = data.take(vec![1, 1, 2, 0]).unwrap();
        let two = Payload::new(vec![2.0]).all().unwrap();
        assert_eq!(
            two.calculate_indexed(Arithmetic::Divide, &selected),
            Err((AlgebraError::ZeroDivisor, 3))
        );
        assert_eq!(
            selected.calculate_indexed(Arithmetic::Multiply, &two),
            Err((AlgebraError::Overflow, 2))
        );
        assert_eq!(selected.values().unwrap(), [1.0, 1.0, f64::MAX, 0.0]);
    }
}
