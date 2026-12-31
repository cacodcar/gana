//! A solver may propose multipliers. Only exact reconstruction can drop a row.
use super::{
    exact::read_exact, read, Elimination, Equations, ExactEquation, ExactEquations, Row, Rows, Q,
};
use crate::{Number, Ratio};
use num_rational::BigRational;
use std::collections::{BTreeMap, BTreeSet};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Fact {
    Source(usize),
    Lower(usize),
    Upper(usize),
}

pub type Proof = Vec<(Fact, Ratio)>;
pub type ExactProof = Vec<(Fact, BigRational)>;

pub struct Auxiliary {
    pub objective: Vec<f64>,
    pub matrix: Vec<Vec<f64>>,
    pub target: Vec<f64>,
    facts: Vec<(Fact, Row)>,
    goal: Row,
}

fn opposite((terms, b): &Row) -> Row {
    (terms.iter().map(|(j, a)| (*j, a.neg())).collect(), b.neg())
}

fn add_bounds(facts: &mut Vec<(Fact, Row)>, lo: &[f64], hi: &[f64]) -> Option<()> {
    for (j, (&a, &b)) in lo.iter().zip(hi).enumerate() {
        if a.is_finite() {
            facts.push((
                Fact::Lower(j),
                (vec![(j, Q::Small((-1, 1)))], Q::binary(-a)?),
            ));
        }
        if b.is_finite() {
            facts.push((Fact::Upper(j), (vec![(j, Q::Small((1, 1)))], Q::binary(b)?)));
        }
    }
    Some(())
}

fn allowed(height: usize, width: usize, upper: &[f64]) -> bool {
    Auxiliary::within_budget(height, width) && width == upper.len()
}

impl Auxiliary {
    pub fn within_budget(height: usize, width: usize) -> bool {
        height <= 32 && width <= 64
    }

    /// Each supporting equality contributes both signs. Bounds come last.
    pub fn new(
        rows: &Equations,
        equalities: &BTreeSet<usize>,
        lo: &[f64],
        hi: &[f64],
        id: usize,
    ) -> Option<Self> {
        if !allowed(rows.len(), lo.len(), hi) {
            return None;
        }
        let mut exact = Rows::new();
        for (&i, row) in rows {
            exact.insert(
                i,
                read(row.clone(), lo.len(), |n: Number| Q::scalar(n.into()))?,
            );
        }
        Self::from_rows(exact, equalities, lo, hi, id)
    }

    /// Never use the LP's rounded inputs to verify an implication.
    pub fn from_exact(
        rows: ExactEquations,
        equalities: &BTreeSet<usize>,
        lo: &[f64],
        hi: &[f64],
        id: usize,
    ) -> Option<Self> {
        if !allowed(rows.len(), lo.len(), hi) {
            return None;
        }
        let mut exact = Rows::new();
        for (i, row) in rows {
            exact.insert(i, read_exact(row, Some(lo.len()))?);
        }
        Self::from_rows(exact, equalities, lo, hi, id)
    }

    fn from_rows(
        mut rows: Rows,
        equalities: &BTreeSet<usize>,
        lo: &[f64],
        hi: &[f64],
        id: usize,
    ) -> Option<Self> {
        if equalities.contains(&id) {
            return None;
        }
        let goal = rows.remove(&id)?;
        let mut facts = Vec::new();
        for (i, row) in rows {
            let reverse = equalities.contains(&i).then(|| opposite(&row));
            facts.push((Fact::Source(i), row));
            if let Some(negative) = reverse {
                facts.push((Fact::Source(i), negative));
            }
        }
        add_bounds(&mut facts, lo, hi)?;
        Self::assemble(lo.len(), goal, facts)
    }

    fn assemble(width: usize, goal: Row, facts: Vec<(Fact, Row)>) -> Option<Self> {
        let mut target = vec![0.; width];
        for (j, a) in &goal.0 {
            *target.get_mut(*j)? = a.approximate()?;
        }
        let mut matrix = vec![vec![0.; facts.len()]; width];
        let mut objective = Vec::with_capacity(facts.len());
        for (k, (_, (terms, b))) in facts.iter().enumerate() {
            for (j, a) in terms {
                matrix.get_mut(*j)?[k] = a.approximate()?;
            }
            objective.push(b.approximate()?);
        }
        Some(Self {
            objective,
            matrix,
            target,
            facts,
            goal,
        })
    }

    pub fn verify(&self, weights: &[f64]) -> Option<Proof> {
        verified(&self.goal, &self.facts, weights)?
            .into_iter()
            .map(|(fact, q)| Some((fact, q.small()?)))
            .collect()
    }

    pub fn verify_exact(&self, weights: &[f64]) -> Option<ExactProof> {
        Some(
            verified(&self.goal, &self.facts, weights)?
                .into_iter()
                .map(|(fact, q)| (fact, q.wide()))
                .collect(),
        )
    }
}

type Candidates<K, N> = BTreeMap<usize, (Vec<(K, N)>, N)>;

impl Elimination {
    /// Embed theta coordinates after decisions, never in their ordinal space.
    /// Only verified removals change the available facts for later proposals.
    pub fn certify_exact(
        &mut self,
        mut rows: ExactEquations,
        equalities: &BTreeSet<usize>,
        width: usize,
        solve: impl FnMut(usize, &Auxiliary) -> Option<Vec<f64>>,
    ) {
        if !Auxiliary::within_budget(rows.len(), self.lower.len()) {
            self.skipped_auxiliary = true;
            return;
        }
        for (terms, _) in rows.values_mut() {
            for (key, _) in terms {
                if *key < 0 {
                    let Some(id) = isize::try_from(width)
                        .ok()
                        .and_then(|n| n.checked_add(!*key))
                    else {
                        return;
                    };
                    *key = id;
                }
            }
        }
        self.certify_rows(
            rows,
            equalities,
            |rows, lo, hi, i| Auxiliary::from_exact(rows.clone(), equalities, lo, hi, i),
            solve,
        );
    }

    pub(crate) fn certify_rows<K, N>(
        &mut self,
        mut rows: Candidates<K, N>,
        equalities: &BTreeSet<usize>,
        problem: impl Fn(&Candidates<K, N>, &[f64], &[f64], usize) -> Option<Auxiliary>,
        mut solve: impl FnMut(usize, &Auxiliary) -> Option<Vec<f64>>,
    ) {
        let ids = rows
            .iter()
            .filter(|(i, (terms, _))| !equalities.contains(i) && !terms.is_empty())
            .map(|(&i, _)| i)
            .collect::<Vec<_>>();
        for i in ids {
            let Some(lp) = problem(&rows, &self.lower, &self.upper, i) else {
                self.inconclusive.push(i);
                continue;
            };
            if solve(i, &lp).is_some_and(|w| self.accept_certificate(i, &lp, &w)) {
                rows.remove(&i);
                self.changed.remove(&i);
                self.removed.insert(i, (8, vec![]));
            }
        }
    }

    /// Record the exact supporting weights before releasing a retained row.
    pub(crate) fn accept_certificate(
        &mut self,
        id: usize,
        lp: &Auxiliary,
        weights: &[f64],
    ) -> bool {
        let Some(proof) = verified(&lp.goal, &lp.facts, weights) else {
            return false;
        };
        let compact = proof
            .iter()
            .map(|(fact, q)| Some((*fact, q.small()?)))
            .collect::<Option<Proof>>();
        match compact {
            Some(values) => {
                self.certificates.insert(id, values);
            }
            None => {
                let values = proof
                    .into_iter()
                    .map(|(fact, q)| (fact, q.wide()))
                    .collect();
                self.wide_certificates.insert(id, values);
            }
        }
        true
    }
}

fn weight(value: f64) -> Option<Q> {
    // Every binary64 outside the positive i128 range is already integral.
    if value >= i128::MAX as f64 {
        return Q::binary(value);
    }
    proposal(value).map(Q::Small)
}

fn verified(goal: &Row, facts: &[(Fact, Row)], weights: &[f64]) -> Option<Vec<(Fact, Q)>> {
    if weights.len() != facts.len() {
        return None;
    }
    let mut proof = Vec::new();
    let mut residual: BTreeMap<usize, Q> = goal.0.iter().map(|(j, a)| (*j, a.neg())).collect();
    let mut rhs = Q::ZERO;
    for (&value, (fact, (terms, b))) in weights.iter().zip(facts) {
        let q = weight(value)?;
        if q == Q::ZERO {
            continue;
        }
        for (j, a) in terms {
            let item = residual.entry(*j).or_insert(Q::ZERO);
            *item = item.plus(&q.times(a));
        }
        rhs = rhs.plus(&q.times(b));
        proof.push((*fact, q));
    }
    (!proof.is_empty() && rhs.at_most(&goal.1) && residual.values().all(|x| *x == Q::ZERO))
        .then_some(proof)
}

/// Verify externally supplied, already oriented facts in their original order.
pub fn verify_multipliers(
    target: ExactEquation,
    facts: Vec<ExactEquation>,
    weights: &[f64],
) -> Option<ExactProof> {
    let goal = read_exact(target, None)?;
    let rows = facts
        .into_iter()
        .enumerate()
        .map(|(i, row)| Some((Fact::Source(i), read_exact(row, None)?)))
        .collect::<Option<Vec<_>>>()?;
    Some(
        verified(&goal, &rows, weights)?
            .into_iter()
            .map(|(key, q)| (key, q.wide()))
            .collect(),
    )
}

/// Nearest rational with denominator at most one million. Prefer the smaller
/// denominator on equal errors, then the smaller numerator.
fn proposal(value: f64) -> Option<Ratio> {
    const LIMIT: i128 = 1_000_000;
    if !value.is_finite() || value < 0. {
        return None;
    }
    if value <= 0.0000005 {
        return Some((0, 1));
    }
    let input = Q::binary(value)?.small()?;
    let (mut n, mut d) = input;
    if d <= LIMIT {
        return Some(input);
    }
    let (mut p0, mut q0, mut p1, mut q1) = (0, 1, 1, 0);
    loop {
        let a = n / d;
        let q2 = q0 + a * q1;
        if q2 > LIMIT {
            break;
        }
        (p0, p1, q0, q1) = (p1, p0 + a * p1, q1, q2);
        (n, d) = (d, n % d);
    }
    let k = (LIMIT - q0) / q1;
    let first = (p0 + k * p1, q0 + k * q1);
    let second = (p1, q1);
    // The convergent has the smaller denominator. Compare using the exact
    // remainders of the continued fraction, avoiding cancellation in f64.
    Some(if 2 * d * first.1 <= input.1 {
        second
    } else {
        first
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use Number::Integer as I;

    #[test]
    fn check_only_verified_nonnegative_multipliers() {
        let rows = Equations::from([(0, (vec![(0, I(1))], I(1))), (2, (vec![(0, I(-3))], I(-3)))]);
        let lp = Auxiliary::new(&rows, &BTreeSet::from([2]), &[0.], &[1.], 0).unwrap();
        assert_eq!(lp.matrix[0], [-3., 3., -1., 1.]);
        assert_eq!(
            lp.verify(&[0., 1. / 3., 0., 0.]),
            Some(vec![(Fact::Source(2), (1, 3))])
        );
        assert_eq!(
            lp.verify(&[0., 0., 0., 1.]),
            Some(vec![(Fact::Upper(0), (1, 1))])
        );
        for value in [0., -1., f64::NAN, 0.3334] {
            assert!(lp.verify(&[0., value, 0., 0.]).is_none());
        }
        assert!(lp.verify(&[]).is_none());
        assert_eq!(proposal(std::f64::consts::PI), Some((3126535, 995207)));
    }
}
