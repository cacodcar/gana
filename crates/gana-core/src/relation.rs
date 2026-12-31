//! Equivalent scaling for canonical inequalities and equalities.

use crate::{affine::factor_index, Affine, AlgebraError, Number};

impl Number {
    /// A negative scale reverses the written inequality. In upper-bound
    /// form that reversal cancels its sign. Equalities retain the sign.
    fn relation_factor(self, inequality: bool, divide: bool) -> Result<Self, AlgebraError> {
        let value = self.real();
        if value == 0.0 && divide {
            return Err(AlgebraError::ZeroDivisor);
        }
        if !value.is_finite() || value == 0.0 {
            return Err(AlgebraError::InvalidScale);
        }
        let signed = if divide {
            let inverse = value.recip();
            if !inverse.is_finite() {
                return Err(AlgebraError::InvalidScale);
            }
            Self::Real(inverse)
        } else {
            self
        };
        if inequality && value < 0.0 {
            signed.multiply(Self::Integer(-1))
        } else {
            Ok(signed)
        }
    }
}

impl Affine {
    /// Eager and deferred relations share projection, sign and repetition.
    pub fn scale_relation(
        &self,
        factors: &Self,
        digits: &[crate::axes::Digit],
        inequality: bool,
        divide: bool,
    ) -> Result<Self, AlgebraError> {
        let factors = factors.relation_factors(self.len(), digits, inequality, divide)?;
        if self.is_empty() {
            return Err(AlgebraError::Shape);
        }
        let repeat = self.len() / factors.len();
        self.scale_indexed(&factors, &[(repeat, (0..factors.len()).collect())])
    }

    /// Only selected coordinates participate. Keep scalar factors compact
    /// so multiplying an affine run can still transform just its prototype.
    pub fn relation_factors(
        &self,
        rows: usize,
        digits: &[(usize, Vec<usize>)],
        inequality: bool,
        divide: bool,
    ) -> Result<Self, AlgebraError> {
        let count = if digits.is_empty() {
            if self.is_empty() || rows % self.len() != 0 {
                return Err(AlgebraError::Shape);
            }
            self.len()
        } else {
            rows
        };
        let mut factors = Vec::with_capacity(count);
        for position in 0..count {
            let index = if digits.is_empty() {
                position
            } else {
                factor_index(position, digits)?
            };
            let factor = self.value(index)?;
            if !factor.terms.is_empty() {
                return Err(AlgebraError::Nonlinear);
            }
            factors.push(factor.offset.relation_factor(inequality, divide)?);
        }
        Ok(Self::constants(factors))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use Number::{Integer, Real};

    #[test]
    fn signs_and_positions_follow_the_relation() {
        let values = Affine::constants(vec![Integer(-2), Integer(0), Integer(4)]);
        let digits = [(1, vec![2, 0, 0])];
        let scales = values.relation_factors(3, &digits, true, true).unwrap();
        assert_eq!(scales.value(0).unwrap().offset, Real(0.25));
        assert_eq!(scales.value(2).unwrap().offset, Real(0.5));
        let equal = values.relation_factors(3, &digits, false, false).unwrap();
        assert_eq!(equal.value(1).unwrap().offset, Integer(-2));
        assert_eq!(
            values.relation_factors(3, &[], true, true).unwrap_err(),
            AlgebraError::ZeroDivisor
        );
        assert_eq!(
            values.relation_factors(3, &[], false, false).unwrap_err(),
            AlgebraError::InvalidScale
        );
    }

    #[test]
    fn reject_nonfinite_and_misaligned_scales() {
        for bad in [f64::INFINITY, f64::NAN, f64::from_bits(1)] {
            assert_eq!(
                Real(bad).relation_factor(true, true),
                Err(AlgebraError::InvalidScale)
            );
        }
        let values = Affine::constants(vec![Integer(1), Integer(2)]);
        assert_eq!(
            values.relation_factors(3, &[], false, true).unwrap_err(),
            AlgebraError::Shape
        );
        assert_eq!(
            values
                .relation_factors(1, &[(1, vec![2])], true, true)
                .unwrap_err(),
            AlgebraError::Index
        );
    }
}
