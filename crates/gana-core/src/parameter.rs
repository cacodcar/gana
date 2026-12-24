//! Elementwise parameter arithmetic shares the operations used for binding.

use crate::{AlgebraError, Arithmetic, Snapshot, StorageError};

/// The frontend distinguishes a scalar from a one-member indexed family
/// before requesting a broadcast. A scalar also broadcasts over an empty set.
fn width(a: usize, b: usize) -> Result<usize, StorageError> {
    match (a, b) {
        (1, n) | (n, 1) => Ok(n),
        (m, n) if m == n => Ok(n),
        _ => Err(StorageError::Length),
    }
}

impl Snapshot<f64> {
    fn at_or_scalar(&self, i: usize) -> Result<f64, StorageError> {
        self.get(if self.len() == 1 { 0 } else { i })
    }

    /// Work from captured versions, preserving each selector's local order.
    pub fn calculate(&self, op: Arithmetic, rhs: &Self) -> Result<Vec<f64>, AlgebraError> {
        self.calculate_indexed(op, rhs).map_err(|(error, _)| error)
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
        let n = width(self.len(), other.len())?;
        let test = comparison(relation)?;
        for i in 0..n {
            if test(self.at_or_scalar(i)?, other.at_or_scalar(i)?) == any {
                return Ok(any);
            }
        }
        Ok(!any)
    }
}

type Comparison = fn(f64, f64) -> bool;

fn comparison(relation: &str) -> Result<Comparison, StorageError> {
    Ok(match relation {
        "eq" => |a, b| a == b,
        "ne" => |a, b| a != b,
        "lt" => |a, b| a < b,
        "le" => |a, b| a <= b,
        "gt" => |a, b| a > b,
        "ge" => |a, b| a >= b,
        _ => return Err(StorageError::Index),
    })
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
