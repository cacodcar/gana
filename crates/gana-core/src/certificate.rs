//! Exact verification of a candidate nonnegative linear combination.
//! Inputs are rational pairs. Overflow, unsupported widths or bad multipliers
//! leave the target in the model, even when the auxiliary LP succeeded.

use std::collections::BTreeMap;

pub type Ratio = (i128, i128);
pub type Inequality = (Vec<(usize, Ratio)>, Ratio);
type Weighted = (Ratio, Inequality);

fn gcd(a: i128, b: i128) -> i128 {
    // The second operand is always a strictly positive denominator.
    let (mut a, mut b) = (a.unsigned_abs(), b as u128);
    while b != 0 {
        (a, b) = (b, a % b);
    }
    a as i128
}

pub(crate) fn normalize((a, b): Ratio) -> Option<Ratio> {
    if b <= 0 {
        return None;
    }
    let d = gcd(a, b);
    Some((a / d, b / d))
}

pub(crate) fn multiply((a, b): Ratio, (c, d): Ratio) -> Option<Ratio> {
    let l = gcd(a, d);
    let r = gcd(c, b);
    Some(((a / l).checked_mul(c / r)?, (b / r).checked_mul(d / l)?))
}

pub(crate) fn add((a, b): Ratio, (c, d): Ratio) -> Option<Ratio> {
    let g = gcd(b, d);
    let numerator = (d / g)
        .checked_mul(a)?
        .checked_add((b / g).checked_mul(c)?)?;
    normalize((numerator, b.checked_mul(d / g)?))
}

#[derive(Default)]
struct Residual(BTreeMap<usize, Ratio>);

impl Residual {
    fn include(&mut self, terms: &[(usize, Ratio)], weight: Ratio) -> Option<()> {
        for &(column, value) in terms {
            let total = self.0.entry(column).or_insert((0, 1));
            *total = add(*total, multiply(weight, normalize(value)?)?)?;
        }
        Some(())
    }
}

fn weighted_row(residual: &mut Residual, weight: Ratio, row: &Inequality) -> Option<Ratio> {
    let scale = normalize(weight)?;
    if scale.0 < 0 {
        return None;
    }
    residual.include(&row.0, scale)?;
    multiply(scale, normalize(row.1)?)
}

fn exact(target: &Inequality, facts: &[Weighted]) -> Option<bool> {
    let mut residual = Residual::default();
    residual.include(&target.0, (-1, 1))?;
    let mut bound = (0, 1);
    for &(weight, ref row) in facts {
        bound = add(bound, weighted_row(&mut residual, weight, row)?)?;
    }
    let limit = normalize(target.1)?;
    let slack = add(limit, (bound.0.checked_neg()?, bound.1))?;
    Some(slack.0 >= 0 && residual.0.values().all(|&(num, _)| num == 0))
}

pub fn verify_certificate(target: &Inequality, facts: &[Weighted]) -> bool {
    !facts.is_empty() && exact(target, facts) == Some(true)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn nonnegative_fractions_must_reproduce_every_coefficient() {
        let goal = (vec![(0, (1, 1))], (7, 2));
        let a = (vec![(0, (3, 1)), (1, (1, 2))], (9, 1));
        let b = (vec![(1, (-1, 1))], (3, 1));
        let proof = [((1, 3), a), ((1, 6), b)];
        assert!(verify_certificate(&goal, &proof));
        assert!(!verify_certificate(&goal, &proof[..1]));
        assert!(!verify_certificate(&(goal.0.clone(), (349, 100)), &proof));
        assert!(!verify_certificate(
            &(vec![(0, (1, 1)), (1, (1, 1 << 70))], (4, 1)),
            &proof
        ));
    }
    #[test]
    fn malformed_or_unrepresentable_proofs_cannot_delete_a_row() {
        let row = (vec![(0, (1, 1))], (0, 1));
        assert!(!verify_certificate(&row, &[]));
        for weight in [(-1, 1), (1, 0), (1, -1)] {
            assert!(!verify_certificate(&row, &[(weight, row.clone())]));
        }
        let wide = (vec![(0, (i128::MAX, 1))], (0, 1));
        assert!(!verify_certificate(&row, &[((2, 1), wide.clone())]));
        assert!(verify_certificate(&row, &[((1, i128::MAX), wide)]));
    }
}
