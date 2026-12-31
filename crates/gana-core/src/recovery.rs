//! Inverses operate in declaration order, independent of solver permutations.
//! Affine pivots are recorded in elimination order. Fixed blocks and aliases
//! retain their compact intervals, including a source after the deleted block.

use crate::{affine::offset::sum_products, AlgebraError, Number};

#[derive(Clone, Debug, PartialEq)]
pub struct Pivot<N = Number> {
    pub column: usize,
    pub offset: N,
    pub weights: Vec<(usize, N)>,
}

#[derive(Clone, Debug, PartialEq)]
pub enum Inverse<N = Number> {
    Pivot(Pivot<N>),
    Fixed(usize, Vec<N>),
    Copy {
        start: usize,
        len: usize,
        source: usize,
    },
}

use crate::Scalar;

/// Bind a published inverse to its exact declaration layout. The public
/// provenance map is independently editable and cannot authorize a new rule.
pub struct RecoveryPlan {
    revision: String,
    width: usize,
    rules: Vec<Inverse<Scalar>>,
}

impl RecoveryPlan {
    pub fn new(revision: String, width: usize, rules: Vec<Inverse<Scalar>>) -> Self {
        Self {
            revision,
            width,
            rules,
        }
    }

    pub fn parts(&self) -> (&str, usize, &[Inverse<Scalar>]) {
        (&self.revision, self.width, &self.rules)
    }

    pub fn matches(&self, revision: &str, width: usize, rules: &[Inverse<Scalar>]) -> bool {
        self.revision == revision && self.width == width && self.rules == rules
    }

    pub fn recover(
        &self,
        revision: &str,
        retained: &[Scalar],
        compensate: bool,
    ) -> Result<Vec<Scalar>, AlgebraError> {
        if self.revision != revision {
            return Err(AlgebraError::Index);
        }
        restore_exact(self.width, retained, &self.rules, compensate)
    }
}

trait Recovery: Clone {
    fn pivot(
        p: &Pivot<Self>,
        data: &[Option<Self>],
        compensate: bool,
    ) -> Result<Self, AlgebraError>;
}

impl Recovery for Number {
    fn pivot(
        p: &Pivot<Self>,
        data: &[Option<Self>],
        compensate: bool,
    ) -> Result<Self, AlgebraError> {
        p.offset
            .checked_add(sum_products(&p.weights, data, compensate)?)
    }
}

impl Recovery for Scalar {
    fn pivot(
        p: &Pivot<Self>,
        data: &[Option<Self>],
        compensate: bool,
    ) -> Result<Self, AlgebraError> {
        let terms = p
            .weights
            .iter()
            .map(|(i, a)| {
                let x = data
                    .get(*i)
                    .and_then(Option::as_ref)
                    .ok_or(AlgebraError::Index)?;
                Ok((a.clone(), x.clone()))
            })
            .collect::<Result<_, AlgebraError>>()?;
        p.offset
            .clone()
            .plus(crate::evaluation::dot(terms, compensate)?)
    }
}

impl<N> Inverse<N> {
    fn span(&self) -> (usize, usize) {
        match self {
            Self::Pivot(p) => (p.column, 1),
            Self::Fixed(start, values) => (*start, values.len()),
            Self::Copy { start, len, .. } => (*start, *len),
        }
    }

    fn apply(&self, data: &mut [Option<N>], compensate: bool) -> Result<(), AlgebraError>
    where
        N: Recovery,
    {
        match self {
            Self::Fixed(start, values) => {
                for (dest, v) in data[*start..].iter_mut().zip(values) {
                    *dest = Some(v.clone());
                }
            }
            Self::Copy { start, len, source } => {
                let end = source.checked_add(*len).ok_or(AlgebraError::Index)?;
                let inputs = data.get(*source..end).ok_or(AlgebraError::Index)?;
                if inputs.iter().any(Option::is_none) {
                    return Err(AlgebraError::Index);
                }
                for k in 0..*len {
                    data[start + k] = data[source + k].clone();
                }
            }
            Self::Pivot(p) => {
                data[p.column] = Some(N::pivot(p, data, compensate)?);
            }
        }
        Ok(())
    }
}

/// Restore into a private buffer. No result escapes on a cycle, overflow,
/// overlapping targets, missing coordinates or a malformed input length.
pub fn restore(
    width: usize,
    retained: &[Number],
    rules: &[Inverse],
    compensate: bool,
) -> Result<Vec<Number>, AlgebraError> {
    recover(width, retained, rules, compensate)
}

/// Arbitrary-precision recovery shares the exact same inverse layout and checks.
pub fn restore_exact(
    width: usize,
    retained: &[Scalar],
    rules: &[Inverse<Scalar>],
    compensate: bool,
) -> Result<Vec<Scalar>, AlgebraError> {
    recover(width, retained, rules, compensate)
}

fn recover<N: Recovery>(
    width: usize,
    retained: &[N],
    rules: &[Inverse<N>],
    compensate: bool,
) -> Result<Vec<N>, AlgebraError> {
    let mut data = layout(width, retained, rules)?;
    for rule in rules.iter().rev() {
        rule.apply(&mut data, compensate)?;
    }
    data.into_iter()
        .map(|value| value.ok_or(AlgebraError::Index))
        .collect()
}

fn layout<N: Clone>(
    width: usize,
    retained: &[N],
    rules: &[Inverse<N>],
) -> Result<Vec<Option<N>>, AlgebraError> {
    let mut total = retained.len();
    for rule in rules {
        total = total
            .checked_add(rule.span().1)
            .ok_or(AlgebraError::Overflow)?;
    }
    if total != width {
        return Err(AlgebraError::Shape);
    }
    let mut removed = vec![false; width];
    for rule in rules {
        let (start, len) = rule.span();
        let end = start.checked_add(len).ok_or(AlgebraError::Index)?;
        let range = removed.get_mut(start..end).ok_or(AlgebraError::Index)?;
        if range.contains(&true) {
            return Err(AlgebraError::Index);
        }
        range.fill(true);
    }
    let mut input = retained.iter().cloned();
    Ok(removed
        .into_iter()
        .map(|skip| if skip { None } else { input.next() })
        .collect())
}

#[cfg(test)]
mod tests {
    use super::*;
    use Number::{Integer as I, Real as R};

    #[test]
    fn restore_large_products_and_fractions() {
        use num_bigint::BigInt;
        use num_rational::BigRational;
        let large = BigInt::from(1) << 170usize;
        let rules = [Inverse::Pivot(Pivot {
            column: 1,
            offset: Scalar::Rational(BigRational::new(1.into(), 3.into())),
            weights: vec![(0, Scalar::Integer(large.clone()))],
        })];
        let x = restore_exact(2, &[Scalar::Integer(large.clone())], &rules, true).unwrap();
        let expected = BigRational::new((&large * &large) * 3 + 1, 3.into());
        assert_eq!(x[1], Scalar::Rational(expected));
    }
    #[test]
    fn reverse_a_chain_and_reject_dangling_or_duplicate_targets() {
        let pivot = |column, k| {
            Inverse::Pivot(Pivot {
                column,
                offset: I(1),
                weights: vec![(k, I(2))],
            })
        };
        assert_eq!(
            restore(3, &[I(3)], &[pivot(2, 1), pivot(1, 0)], true).unwrap(),
            [I(3), I(7), I(15)]
        );
        assert!(restore(2, &[I(2)], &[pivot(0, 0)], false).is_err());
        assert!(restore(3, &[I(2)], &[pivot(0, 1), pivot(0, 2)], false).is_err());
        assert!(restore(2, &[I(2)], &[pivot(2, 0)], false).is_err());
        assert!(restore(2, &[I(2)], &[pivot(0, 2)], false).is_err());
        assert!(restore(2, &[I(i128::MAX)], &[pivot(1, 0)], false).is_err());
    }

    #[test]
    fn cancellation_restores_the_sign_of_an_ordinary_sum() {
        let rule = Inverse::Pivot(Pivot {
            column: 2,
            offset: R(-0.0),
            weights: vec![(0, I(1)), (1, I(1))],
        });
        let restored = restore(3, &[R(1.0), R(-1.0)], &[rule], true).unwrap();
        assert_eq!(restored[2].real().to_bits(), 0.0_f64.to_bits());
    }

    #[test]
    fn independent_intervals_and_compensated_values() {
        let copy = Inverse::Copy {
            start: 0,
            len: 2,
            source: 3,
        };
        let fixed = Inverse::Fixed(2, vec![I(4)]);
        assert_eq!(
            restore(5, &[R(1.), I(2)], &[copy, fixed], false).unwrap(),
            [R(1.), I(2), I(4), R(1.), I(2)]
        );
        assert!(restore(3, &[], &[], false).is_err());
        let pivot = Inverse::Pivot(Pivot {
            column: 3,
            offset: I(7),
            weights: vec![(0, I(1)), (1, I(1)), (2, I(1))],
        });
        assert_eq!(
            restore(4, &[R(1e20), R(1.), R(-1e20)], &[pivot], true).unwrap()[3],
            R(8.)
        );
    }
}
