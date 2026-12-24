//! Wide declaration inputs also cover the signed theta column convention.
//! Protected models permit proportionality and equality-span proofs only.

use super::{Draft, Elimination, Row, Q};
use crate::Scalar;
use std::collections::{BTreeMap, BTreeSet};

pub type ExactEquation = (Vec<(isize, Scalar)>, Scalar);
pub type ExactEquations = BTreeMap<usize, ExactEquation>;

pub(super) fn read_exact((terms, rhs): ExactEquation, width: Option<usize>) -> Option<Row> {
    let mut seen = BTreeSet::new();
    let mut values = Vec::with_capacity(terms.len());
    for (key, value) in terms {
        // Bias signed keys into unsigned sort order, so a theta and physical
        // coordinate with the same local ID can never share a pivot.
        let column = match width {
            Some(n) => usize::try_from(key).ok().filter(|&j| j < n)?,
            None => key.wrapping_sub(isize::MIN) as usize,
        };
        if !seen.insert(column) {
            return None;
        }
        values.push((column, Q::scalar(value)?));
    }
    Some((values, Q::scalar(rhs)?))
}

/// Omit bounds to protect a parametric model. Its negative column IDs and
/// decision IDs participate in exact dependence proofs, never substitutions.
pub fn eliminate_exact(
    rows: ExactEquations,
    objective: ExactEquation,
    equalities: &BTreeSet<usize>,
    flags: &[u8],
    bounds: Option<(Vec<f64>, Vec<f64>)>,
) -> Option<Elimination> {
    let width = bounds.as_ref().map(|_| flags.len());
    let (lower, upper) = bounds.unwrap_or_default();
    if lower.len() != width.unwrap_or(0) || lower.len() != upper.len() {
        return None;
    }
    let rows = rows
        .into_iter()
        .map(|(i, row)| Some((i, read_exact(row, width)?)))
        .collect::<Option<_>>()?;
    Draft {
        rows,
        goal: read_exact(objective, width)?,
        equalities,
        flags,
        result: Elimination {
            lower,
            upper,
            ..Default::default()
        },
    }
    .finish(width.is_none())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{verify_multipliers, Auxiliary, Fact, Number};
    use num_bigint::BigInt;
    use num_rational::BigRational;
    use Scalar::{Integer as Big, Real as R, Small as I};

    fn free(n: usize) -> (Vec<f64>, Vec<f64>) {
        (vec![f64::NEG_INFINITY; n], vec![f64::INFINITY; n])
    }

    #[test]
    fn wide_offsets_and_negative_parameters_keep_distinct_identities() {
        let n: BigInt = BigInt::from(1) << 160;
        let row = |rhs: BigInt| (vec![(-1, I(-1)), (0, I(1))], Big(rhs));
        let rows = ExactEquations::from([
            (0, row(n.clone())),
            (1, (vec![(-1, I(-2)), (0, I(2))], Big(&n * 2))),
            (2, row(&n + 1)),
            (3, (vec![(0, I(1))], I(5))),
        ]);
        let goal = (vec![(0, I(1))], I(0));
        let eq = BTreeSet::from([0, 1, 2]);
        let result = eliminate_exact(rows.clone(), goal.clone(), &eq, &[1], None).unwrap();
        assert_eq!(result.removed, BTreeMap::from([(1, (5, vec![0]))]));
        assert!(result.changed.is_empty() && result.substitutions.is_empty());
        assert!(eliminate_exact(rows, goal, &eq, &[1], Some(free(1))).is_none());
    }

    #[test]
    fn exact_pivot_cancels_a_large_coefficient_before_publication() {
        let n: BigInt = BigInt::from(1) << 160;
        let rows = ExactEquations::from([
            (
                0,
                (vec![(0, Big(-&n)), (1, Big(n.clone()))], Big(n.clone())),
            ),
            (1, (vec![(0, Big(&n + 3)), (1, Big(-&n))], Big(1 - &n))),
        ]);
        let goal = (vec![(0, Big(&n + 5)), (1, Big(-&n))], Big(3 - &n));
        let result =
            eliminate_exact(rows, goal, &BTreeSet::from([0]), &[0, 0], Some(free(2))).unwrap();
        let output = |a, b| (vec![(0, Number::Integer(a))], Number::Integer(b));
        assert_eq!(result.substitutions, [(1, output(1, 1))]);
        assert_eq!(result.changed[&1], output(3, 1));
        assert_eq!(result.objective, Some(output(5, 3)));
    }

    #[test]
    fn fraction_intersection_is_checked_after_arbitrary_precision() {
        let tiny = f64::from_bits(1);
        let rows = ExactEquations::from([
            (0, (vec![(0, R(tiny))], R(tiny))),
            (1, (vec![(1, I(3))], I(1))),
            (
                2,
                (
                    vec![(2, I(-1))],
                    Scalar::Rational(BigRational::new((-1).into(), 3.into())),
                ),
            ),
        ]);
        let result = eliminate_exact(
            rows,
            (vec![], I(0)),
            &BTreeSet::new(),
            &[0, 0, 2],
            Some(free(3)),
        )
        .unwrap();
        assert_eq!(result.upper[0], 1.);
        assert!(result.upper[1].is_infinite());
        assert_eq!(result.lower[2], 1.);
        assert!(!result.removed.contains_key(&1));
    }

    #[test]
    fn equal_solver_doubles_can_describe_opposite_proof_outcomes() {
        let n: BigInt = BigInt::from(1) << 160;
        let rows = ExactEquations::from([
            (0, (vec![(0, I(1))], Big(n.clone()))),
            (1, (vec![(0, I(1))], Big(&n + 1))),
        ]);
        let (lower, upper) = free(1);
        let problem =
            |i| Auxiliary::from_exact(rows.clone(), &BTreeSet::new(), &lower, &upper, i).unwrap();
        assert_eq!(problem(0).objective, problem(1).objective);
        assert!(problem(0).verify(&[1.]).is_none());
        assert_eq!(
            problem(1).verify(&[1.]),
            Some(vec![(Fact::Source(0), (1, 1))])
        );
        let target = (vec![(0, Big(n.clone()))], Big(n.clone()));
        let proof = verify_multipliers(target, vec![(vec![(0, I(1))], I(1))], &[2.0_f64.powi(160)])
            .unwrap();
        assert_eq!(proof, [(Fact::Source(0), BigRational::from_integer(n))]);
    }

    #[test]
    fn narrow_overflow_promotes_then_returns_to_canonical_small_values() {
        let high = Q::scalar(I(i128::MAX)).unwrap();
        let one = Q::scalar(I(1)).unwrap();
        let promoted = high.plus(&one);
        assert!(promoted.small().is_none());
        assert_eq!(promoted.plus(&high.neg()), one);
        assert_eq!(high.times(&high).over(&high), Some(high.clone()));
        assert_eq!(promoted.neg().small(), Some((i128::MIN, 1)));
        assert_eq!(promoted.neg().neg(), promoted);
        assert!(promoted.output().is_none());
        assert!(high.over(&Q::ZERO).is_none());
        let fraction =
            |n: i32, d: i32| Q::scalar(Scalar::Rational(BigRational::new_raw(n.into(), d.into())));
        assert!(fraction(1, 0).is_none());
        assert_eq!(fraction(2, -2), Some(one.neg()));
    }

    #[test]
    fn minimum_packed_offset_is_negated_only_after_promotion() {
        use Number::Integer as N;
        // y = x - 1 cancels the entire offset in (MAX*x + MIN*y + MIN).
        let row = (vec![(1, N(1)), (0, N(-1))], N(-1));
        let goal = (vec![(0, N(i128::MAX)), (1, N(i128::MIN))], N(i128::MIN));
        let (lower, upper) = free(2);
        let plan = super::super::from_formulation(
            BTreeMap::from([(0, row)]),
            goal,
            &BTreeSet::from([0]),
            &[0, 0],
            lower,
            upper,
        )
        .unwrap();
        assert_eq!(plan.objective, Some((vec![(0, N(-1))], N(0))));
    }

    #[test]
    fn standalone_report_records_verified_weights_beyond_i128() {
        let n = 2.0_f64.powi(160);
        let rows =
            ExactEquations::from([(0, (vec![(0, R(n))], R(n))), (1, (vec![(0, I(1))], I(1)))]);
        let (lo, hi) = free(1);
        let lp = Auxiliary::from_exact(rows, &BTreeSet::new(), &lo, &hi, 0).unwrap();
        let mut plan = Elimination::default();
        assert!(!plan.accept_certificate(0, &lp, &[1.]));
        assert!(plan.wide_certificates.is_empty());
        assert!(plan.accept_certificate(0, &lp, &[n]));
        assert_eq!(
            plan.wide_certificates[&0][0].1,
            BigRational::from_integer(BigInt::from(1) << 160)
        );
        assert!(plan.certificates.is_empty());
    }
}
