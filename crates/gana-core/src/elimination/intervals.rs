//! Transfer only bounds whose exact endpoints survive solver interchange.

use super::{Draft, Row, Q};

fn endpoint(current: f64, value: &Q, upper: bool, integer: bool) -> Option<f64> {
    let limit = if integer {
        value.rounded(upper)
    } else {
        value.clone()
    };
    if current.is_finite() {
        let old = Q::binary(current)?;
        let keep = if upper {
            old.at_most(&limit)
        } else {
            limit.at_most(&old)
        };
        if keep {
            return Some(current);
        }
    }
    limit.double()
}

impl Draft<'_> {
    fn intersect(&mut self, j: usize, a: &Q, value: Q, equal: bool) -> u8 {
        let lower = self.result.lower[j];
        let upper = self.result.upper[j];
        let integer = self.flags[j] & 6 != 0;
        let lo = if equal || !a.positive() {
            endpoint(lower, &value, false, integer)
        } else {
            Some(lower)
        };
        let hi = if equal || a.positive() {
            endpoint(upper, &value, true, integer)
        } else {
            Some(upper)
        };
        let (Some(lo), Some(hi)) = (lo, hi) else {
            return 0;
        };
        if hi < lo {
            return 0;
        }
        if (lower, upper) == (lo, hi) {
            return 4;
        }
        self.result.lower[j] = lo;
        self.result.upper[j] = hi;
        if equal {
            9
        } else if a.positive() {
            2
        } else {
            3
        }
    }

    /// Maximum for a box implication, minimum for a one-column deduction.
    /// No finite bound means the proposed proof must be skipped.
    fn extreme(
        &self,
        terms: &[(usize, Q)],
        maximum: bool,
        omit: Option<usize>,
    ) -> Option<Option<Q>> {
        let mut sum = Q::ZERO;
        for (j, a) in terms {
            let j = *j;
            if Some(j) == omit {
                continue;
            }
            let x = if a.positive() == maximum {
                self.result.upper[j]
            } else {
                self.result.lower[j]
            };
            if !x.is_finite() {
                return Some(None);
            }
            sum = sum.plus(&a.times(&Q::binary(x)?));
        }
        Some(Some(sum))
    }

    fn inside(&self, (terms, offset): &Row, bound: f64, upper: bool) -> Option<bool> {
        if !bound.is_finite() {
            return Some(true);
        }
        let value = self.extreme(terms, upper, None)??.plus(offset);
        let limit = Q::binary(bound)?;
        if upper {
            Some(value.at_most(&limit))
        } else {
            Some(limit.at_most(&value))
        }
    }

    pub(super) fn within(&self, j: usize, row: &Row) -> Option<bool> {
        Some(
            self.inside(row, self.result.upper[j], true)?
                && self.inside(row, self.result.lower[j], false)?,
        )
    }

    fn tighten(&mut self, i: usize, (terms, rhs): &Row) -> Option<()> {
        for (j, a) in terms {
            let j = *j;
            let Some(other) = self.extreme(terms, false, Some(j))? else {
                continue;
            };
            let limit = rhs.plus(&other.neg()).over(a)?;
            if matches!(self.intersect(j, a, limit, false), 2 | 3) {
                self.result.sources.insert((j, a.positive()), i);
            }
        }
        Some(())
    }

    fn singletons(&mut self) -> Option<()> {
        for i in self.rows.keys().copied().collect::<Vec<_>>() {
            let (terms, rhs) = &self.rows[&i];
            if let [(j, a)] = terms.as_slice() {
                let (j, a) = (*j, a.clone());
                let reason = self.intersect(j, &a, rhs.over(&a)?, self.equalities.contains(&i));
                if reason != 0 {
                    self.remove(i, reason, vec![]);
                }
            }
        }
        Some(())
    }

    fn deduce(&mut self, i: usize) -> Option<()> {
        let mut row = self.rows[&i].clone();
        self.tighten(i, &row)?;
        if self.equalities.contains(&i) {
            for (_, value) in &mut row.0 {
                *value = value.neg();
            }
            row.1 = row.1.neg();
            self.tighten(i, &row)?;
        }
        Some(())
    }

    fn redundant(&self, i: usize) -> Option<bool> {
        let (terms, rhs) = &self.rows[&i];
        if terms.is_empty() || self.equalities.contains(&i) {
            return Some(false);
        }
        match self.extreme(terms, true, None)? {
            Some(maximum) => Some(maximum.at_most(rhs)),
            None => Some(false),
        }
    }

    pub(super) fn propagate(&mut self) -> Option<()> {
        self.singletons()?;
        let ids: Vec<_> = self.rows.keys().copied().collect();
        for &i in &ids {
            if self.rows[&i].0.len() <= 12 {
                self.deduce(i)?;
            }
        }
        for i in ids {
            if self.redundant(i)? {
                self.remove(i, 4, vec![]);
            }
        }
        Some(())
    }
}
