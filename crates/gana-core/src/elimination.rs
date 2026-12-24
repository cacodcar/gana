//! Bounded affine elimination. A draft contains no Python references.
//! Preserve source row IDs and term order until all proofs have succeeded.

mod auxiliary;
pub use auxiliary::{verify_multipliers, Auxiliary, ExactProof, Fact, Proof};
mod exact;
pub use exact::{eliminate_exact, ExactEquation, ExactEquations};
mod intervals;
mod rational;
use crate::Number;
use rational::Q;
use std::collections::{BTreeMap, BTreeSet};

pub type Equation = (Vec<(usize, Number)>, Number);
pub type Equations = BTreeMap<usize, Equation>;
type Terms = Vec<(usize, Q)>;
type Row = (Terms, Q);
type Rows = BTreeMap<usize, Row>;
type Key = (Terms, Option<Q>);

#[derive(Default, Debug)]
pub struct Elimination {
    pub changed: Equations,
    pub certificates: BTreeMap<usize, Proof>,
    /// Certificates whose proposed multipliers cannot fit the compact report.
    pub wide_certificates: BTreeMap<usize, ExactProof>,
    pub removed: BTreeMap<usize, (u8, Vec<usize>)>,
    pub substitutions: Vec<(usize, Equation)>,
    pub sources: BTreeMap<(usize, bool), usize>,
    pub lower: Vec<f64>,
    pub upper: Vec<f64>,
    pub objective: Option<Equation>,
    pub skipped_span: bool,
    pub skipped_pivots: bool,
    pub skipped_auxiliary: bool,
    /// Rows whose exact auxiliary problem could not be projected for a solver.
    pub inconclusive: Vec<usize>,
}

struct Draft<'a> {
    equalities: &'a BTreeSet<usize>,
    flags: &'a [u8],
    rows: Rows,
    goal: Row,
    result: Elimination,
}

fn read((terms, rhs): Equation, width: usize, decode: fn(Number) -> Option<Q>) -> Option<Row> {
    let mut seen = BTreeSet::new();
    let values = terms
        .into_iter()
        .map(|(j, c)| {
            if j >= width || !seen.insert(j) {
                return None;
            }
            Some((j, decode(c)?))
        })
        .collect::<Option<_>>()?;
    Some((values, decode(rhs)?))
}

fn output((terms, rhs): &Row) -> Option<Equation> {
    let values = terms
        .iter()
        .map(|(j, a)| Some((*j, a.output()?)))
        .collect::<Option<_>>()?;
    Some((values, rhs.output()?))
}

fn canonical((terms, rhs): &Row, equality: bool) -> Option<(Key, Q)> {
    let mut sorted = terms.clone();
    sorted.sort_by_key(|&(j, _)| j);
    let mut divisor = sorted.first()?.1.clone();
    if !equality && !divisor.positive() {
        divisor = divisor.neg();
    }
    for (_, a) in &mut sorted {
        *a = a.over(&divisor)?;
    }
    let limit = rhs.over(&divisor)?;
    Some(((sorted, equality.then(|| limit.clone())), limit))
}

fn combine((terms, rhs): &mut Row, (weights, offset): &Row, factor: &Q) {
    for (column, a) in weights {
        let next = factor.times(a);
        if let Some(i) = terms.iter().position(|&(j, _)| j == *column) {
            let value = terms[i].1.plus(&next);
            if value == Q::ZERO {
                terms.remove(i);
            } else {
                terms[i].1 = value;
            }
        } else if next != Q::ZERO {
            terms.push((*column, next));
        }
    }
    *rhs = rhs.plus(&factor.times(offset).neg());
}

fn replace(row: &Row, j: usize, definition: &Row) -> Option<Row> {
    let index = row.0.iter().position(|&(k, _)| k == j)?;
    let mut next = row.clone();
    let (_, factor) = next.0.remove(index);
    combine(&mut next, definition, &factor);
    Some(next)
}

impl Draft<'_> {
    fn remove(&mut self, i: usize, reason: u8, proof: Vec<usize>) {
        self.rows.remove(&i);
        self.result.changed.remove(&i);
        self.result.removed.insert(i, (reason, proof));
    }

    fn parallel(&mut self) -> Option<()> {
        let mut known: BTreeMap<Key, (usize, Q)> = BTreeMap::new();
        for i in self.rows.keys().copied().collect::<Vec<_>>() {
            let row = &self.rows[&i];
            let eq = self.equalities.contains(&i);
            if row.0.is_empty() {
                if row.1 == Q::ZERO || (!eq && row.1.positive()) {
                    self.remove(i, 1, vec![]);
                }
                continue;
            }
            let (key, limit) = canonical(row, eq)?;
            if let Some((other, previous)) = known.get(&key) {
                if previous.at_most(&limit) {
                    self.remove(i, 5, vec![*other]);
                    continue;
                }
                self.remove(*other, 5, vec![i]);
            }
            known.insert(key, (i, limit));
        }
        Some(())
    }

    fn dependent(&mut self) -> Option<()> {
        let mut basis: BTreeMap<usize, (usize, Row)> = BTreeMap::new();
        for &i in self.equalities {
            let Some(mut row) = self.rows.get(&i).cloned() else {
                continue;
            };
            let mut proof = Vec::new();
            while let Some((j, a)) = row.0.iter().min_by_key(|t| t.0) {
                let Some((source, pivot)) = basis.get(j) else {
                    let j = *j;
                    row.0.sort_by_key(|t| t.0);
                    row.1 = row.1.neg();
                    basis.insert(j, (i, row.clone()));
                    break;
                };
                let factor = a.over(&pivot.0[0].1)?.neg();
                combine(&mut row, pivot, &factor);
                proof.push(*source);
            }
            if row.0.is_empty() && row.1 == Q::ZERO {
                self.remove(i, 6, proof);
            }
        }
        Some(())
    }

    fn definition(&self, i: usize, j: usize, a: &Q) -> Option<Row> {
        let (terms, rhs) = &self.rows[&i];
        let weights = terms
            .iter()
            .filter(|t| t.0 != j)
            .map(|(k, c)| Some((*k, c.neg().over(a)?)))
            .collect::<Option<Terms>>()?;
        let offset = rhs.over(a)?;
        if self.flags[j] & 6 != 0
            && (!offset.integral()
                || weights
                    .iter()
                    .any(|(k, c)| self.flags[*k] & 6 == 0 || !c.integral()))
        {
            return None;
        }
        let row = (weights, offset);
        self.within(j, &row)?.then_some(row)
    }

    fn changes(
        &self,
        source: Option<usize>,
        j: usize,
        rule: &Row,
    ) -> Option<Vec<(usize, Equation, Row)>> {
        let mut before = 0;
        let mut after = 0;
        let mut changes = Vec::new();
        for (&i, row) in &self.rows {
            if Some(i) == source {
                continue;
            }
            if let Some(next) = replace(row, j, rule) {
                before += row.0.len();
                after += next.0.len();
                changes.push((i, output(&next)?, next));
            }
        }
        if after > before + rule.0.len() + 1 {
            return None;
        }
        Some(changes)
    }

    /// Reject an inexact objective, excessive fill or unsafe integer image
    /// before committing even one replacement.
    fn pivot(&mut self, source: Option<usize>, j: usize, rule: Row) -> Option<()> {
        let inverse = output(&rule)?;
        let changes = self.changes(source, j, &rule)?;
        if let Some(next) = replace(&self.goal, j, &rule) {
            self.result.objective = Some(output(&next)?);
            self.goal = next;
        }
        if let Some(i) = source {
            self.remove(i, 7, vec![j]);
        }
        for (i, values, next) in changes {
            self.result.changed.insert(i, values);
            self.rows.insert(i, next);
        }
        self.result.substitutions.push((j, inverse));
        Some(())
    }

    fn substitute(&mut self) -> Option<()> {
        for j in 0..self.flags.len() {
            let lo = self.result.lower[j];
            if lo == self.result.upper[j] && lo.is_finite() {
                let _ = self.pivot(None, j, (vec![], Q::binary(lo)?));
            }
        }
        for &i in self.equalities {
            let Some(row) = self.rows.get(&i) else {
                continue;
            };
            if row.0.len() > 12 {
                continue;
            }
            let mut candidates = row.0.clone();
            candidates.sort_by_key(|t| std::cmp::Reverse(t.0));
            for (j, a) in candidates {
                if let Some(rule) = self.definition(i, j, &a) {
                    if self.pivot(Some(i), j, rule).is_some() {
                        break;
                    }
                }
            }
        }
        Some(())
    }

    fn simplify_equalities(&mut self) -> Option<()> {
        self.parallel()?;
        if self.rows.len() <= 128 {
            self.dependent()?;
        } else {
            self.result.skipped_span = true;
        }
        Some(())
    }

    fn finish(mut self, protected: bool) -> Option<Elimination> {
        self.simplify_equalities()?;
        if protected {
            return Some(self.result);
        }
        self.propagate()?;
        if self.rows.len() <= 128 && self.flags.len() <= 128 {
            self.substitute()?;
            self.parallel()?;
            self.propagate()?;
        } else {
            self.result.skipped_pivots = true;
        }
        Some(self.result)
    }
}

/// Work limits match the public reduction report. A None result requests
/// arbitrary-precision evaluation of the unchanged input.
pub fn eliminate(
    rows: Equations,
    objective: Equation,
    equalities: &BTreeSet<usize>,
    flags: &[u8],
    lower: Vec<f64>,
    upper: Vec<f64>,
) -> Option<Elimination> {
    let goal = read(objective, flags.len(), Q::read)?;
    packed(rows, goal, equalities, flags, lower, upper, Q::read)
}

/// The formulation supplies its original objective offset. Convert it to a
/// right-hand side only after promotion, since -i128::MIN is not an i128.
pub(crate) fn from_formulation(
    rows: Equations,
    objective: Equation,
    equalities: &BTreeSet<usize>,
    flags: &[u8],
    lower: Vec<f64>,
    upper: Vec<f64>,
) -> Option<Elimination> {
    let decode = |value: Number| Q::scalar(value.into());
    let mut goal = read(objective, flags.len(), decode)?;
    goal.1 = goal.1.neg();
    packed(rows, goal, equalities, flags, lower, upper, decode)
}

fn packed(
    rows: Equations,
    goal: Row,
    equalities: &BTreeSet<usize>,
    flags: &[u8],
    lower: Vec<f64>,
    upper: Vec<f64>,
    decode: fn(Number) -> Option<Q>,
) -> Option<Elimination> {
    let width = flags.len();
    if lower.len() != width || upper.len() != width {
        return None;
    }
    let rows = rows
        .into_iter()
        .map(|(i, row)| Some((i, read(row, width, decode)?)))
        .collect::<Option<_>>()?;
    let work = Draft {
        rows,
        goal,
        flags,
        equalities,
        result: Elimination {
            lower,
            upper,
            ..Default::default()
        },
    };
    work.finish(false)
}

#[cfg(test)]
mod tests {
    use super::*;
    use Number::{Integer as I, Real as R};
    fn eq(terms: &[(usize, i128)], b: i128) -> Equation {
        (terms.iter().map(|&(j, a)| (j, I(a))).collect(), I(b))
    }
    #[test]
    fn affine_image_changes_rhs_and_cost_and_retains_infeasibility() {
        let rows = Equations::from([
            (2, eq(&[(1, 1), (0, -2)], 5)),
            (4, eq(&[(1, 2), (0, -4)], 10)),
            (6, eq(&[(1, 1)], 11)),
            (7, eq(&[], -1)),
        ]);
        let r = eliminate(
            rows,
            eq(&[(1, 2), (0, -1)], -4),
            &BTreeSet::from([2, 4]),
            &[3, 0],
            vec![0., f64::NEG_INFINITY],
            vec![f64::INFINITY; 2],
        )
        .unwrap();
        assert_eq!(r.upper[0], 3.);
        assert_eq!(r.removed[&4], (5, vec![2]));
        assert_eq!(r.substitutions, [(1, eq(&[(0, 2)], 5))]);
        assert_eq!(r.objective, Some(eq(&[(0, 3)], -14)));
        assert!(!r.removed.contains_key(&7));
    }
    #[test]
    fn nonintegral_images_and_missing_bounds_retain_the_original_equality() {
        let original = eq(&[(0, 3), (1, 2)], 1);
        let mut rows = Equations::from([(1, original)]);
        let goal = eq(&[], 0);
        let eqs = BTreeSet::from([1]);
        let r = eliminate(
            rows.clone(),
            goal.clone(),
            &eqs,
            &[2, 2],
            vec![f64::NEG_INFINITY; 2],
            vec![f64::INFINITY; 2],
        )
        .unwrap();
        assert!(r.substitutions.is_empty());
        rows.insert(3, (vec![(1, R(f64::MIN_POSITIVE))], I(1)));
        assert!(eliminate(rows, goal, &eqs, &[0, 0], vec![0.; 2], vec![5.; 2]).is_none());
    }
    #[test]
    fn dependent_rows_need_the_rhs_and_contradictory_bounds_stay_visible() {
        let rows = Equations::from([
            (0, eq(&[(0, 1), (1, -1)], 2)),
            (1, eq(&[(1, 1), (2, -1)], 3)),
            (2, eq(&[(0, 1), (2, -1)], 5)),
            (3, eq(&[(0, 1), (2, -1)], 6)),
            (4, eq(&[(0, 1)], -2)),
        ]);
        let r = eliminate(
            rows,
            eq(&[], 0),
            &BTreeSet::from([0, 1, 2, 3]),
            &[1; 3],
            vec![0.; 3],
            vec![10.; 3],
        )
        .unwrap();
        assert_eq!(r.removed[&2], (6, vec![0, 1]));
        assert!(!r.removed.contains_key(&4));
        assert_ne!(r.removed.get(&3).map(|reason| reason.0), Some(6));
    }
}
