//! Lossless reductions over packed rows. A skipped row remains authoritative.
use crate::{Affine, AlgebraError, Number, PackedSparse};

const KEEP: u8 = 0;
const CONSTANT: u8 = 1;
const UPPER: u8 = 2;
const LOWER: u8 = 3;
const IMPLIED: u8 = 4;
const FIXED: u8 = 9;

/// Exact unit bounds are stored as doubles only when lossless.
fn scalar(value: Number) -> Option<f64> {
    match value {
        Number::Integer(n) if n.unsigned_abs() <= 1 << 53 => Some(n as f64),
        Number::Real(x) if x.is_finite() => Some(x),
        _ => None,
    }
}

/// Column flags encode nonnegativity, integrality and binary membership.
pub struct Reduction {
    pub reasons: Vec<u8>,
    pub lower: Vec<f64>,
    pub upper: Vec<f64>,
}

impl Reduction {
    pub(crate) fn new(flags: &[u8], rows: usize) -> Self {
        Self {
            reasons: Vec::with_capacity(rows),
            lower: flags
                .iter()
                .map(|f| if f & 5 != 0 { 0.0 } else { f64::NEG_INFINITY })
                .collect(),
            upper: flags
                .iter()
                .map(|f| if f & 4 != 0 { 1.0 } else { f64::INFINITY })
                .collect(),
        }
    }

    /// Scan immutable affine families without retaining a second CSR matrix.
    pub fn scan(
        batches: &[&Affine],
        senses: &[bool],
        flags: &[u8],
    ) -> Result<(Self, usize), AlgebraError> {
        if batches.len() != senses.len() {
            return Err(AlgebraError::Shape);
        }
        let count = batches.iter().map(|b| b.len()).sum();
        let mut output = Self::new(flags, count);
        let mut nonzeros = 0;
        for (&batch, &leq) in batches.iter().zip(senses) {
            for n in 0..batch.len() {
                let reason = if let Some((j, coefficient, offset)) = batch.run_entry(n) {
                    output.inspect(&[(j, coefficient)], offset, leq, flags, &mut nonzeros)?
                } else {
                    let row = batch.value(n)?;
                    let mut entries = row.matrix_mapped(None, Number::Integer(1), None)?;
                    entries.retain(|(_, c)| c.real() != 0.0);
                    output.inspect(&entries, row.offset, leq, flags, &mut nonzeros)?
                };
                output.reasons.push(reason);
            }
        }
        Ok((output, nonzeros))
    }

    fn inspect(
        &mut self,
        entries: &[(usize, Number)],
        offset: Number,
        leq: bool,
        flags: &[u8],
        nonzeros: &mut usize,
    ) -> Result<u8, AlgebraError> {
        let rhs = offset.multiply(Number::Integer(-1))?;
        let terms = match entries {
            [(_, c)] if c.real() == 0.0 => &[],
            _ => entries,
        };
        if terms.iter().any(|(j, _)| *j >= flags.len()) {
            return Err(AlgebraError::Index);
        }
        *nonzeros += terms.len();
        if self.force(terms, leq, rhs, flags) {
            return Ok(FIXED);
        }
        Ok(self.reason(terms.first().copied(), terms.len(), leq, rhs, flags))
    }

    /// Singletons with unit pivots need no rounded division. For a zero sum
    /// each term must independently have the same weak sign on its domain.
    fn force(&mut self, terms: &[(usize, Number)], leq: bool, rhs: Number, flags: &[u8]) -> bool {
        if let [(j, coefficient)] = terms {
            return self.fix(*j, *coefficient, leq, rhs, flags);
        }
        if terms.is_empty() || rhs.real() != 0.0 {
            return false;
        }
        let direction = if leq { 1.0 } else { terms[0].1.real().signum() };
        if !terms.iter().all(|&(j, c)| {
            c.real().is_finite()
                && c.real() * direction > 0.0
                && self.lower[j] == 0.0
                && self.upper[j] >= 0.0
        }) {
            return false;
        }
        for &(j, _) in terms {
            self.upper[j] = 0.0;
        }
        true
    }

    fn fix(&mut self, j: usize, coefficient: Number, leq: bool, rhs: Number, flags: &[u8]) -> bool {
        if leq || coefficient.real().abs() != 1.0 {
            return false;
        }
        let Some(value) = scalar(rhs) else {
            return false;
        };
        let x = value * coefficient.real();
        if x < self.lower[j] || x > self.upper[j] || (flags[j] & 6 != 0 && x.fract() != 0.0) {
            return false;
        }
        self.lower[j] = x;
        self.upper[j] = x;
        true
    }

    fn reason(
        &mut self,
        first: Option<(usize, Number)>,
        count: usize,
        leq: bool,
        value: Number,
        flags: &[u8],
    ) -> u8 {
        let Some(rhs) = scalar(value) else {
            return KEEP;
        };
        match first {
            None if rhs == 0.0 || (leq && rhs > 0.0) => CONSTANT,
            Some((j, c)) if leq && count == 1 => self.restrict(j, c.real(), rhs, flags[j]),
            _ => KEEP,
        }
    }

    fn restrict(&mut self, j: usize, coefficient: f64, rhs: f64, flags: u8) -> u8 {
        let integer = flags & 6 != 0;
        if coefficient == 1.0 {
            let upper = if integer { rhs.floor() } else { rhs };
            if upper < self.lower[j] {
                return KEEP;
            }
            if upper >= self.upper[j] {
                return IMPLIED;
            }
            self.upper[j] = upper;
            return UPPER;
        }
        if coefficient == -1.0 {
            let lower = if integer { (-rhs).ceil() } else { -rhs };
            if lower > self.upper[j] {
                return KEEP;
            }
            if lower <= self.lower[j] {
                return IMPLIED;
            }
            self.lower[j] = lower;
            return LOWER;
        }
        KEEP
    }

    pub(crate) fn classify_all(&mut self, matrix: &PackedSparse, senses: &[u8], flags: &[u8]) {
        for (row, &sense) in senses.iter().enumerate() {
            let reason = self.classify(matrix, row, sense == b'<', flags);
            self.reasons.push(reason);
        }
    }

    fn classify(&mut self, matrix: &PackedSparse, row: usize, leq: bool, flags: &[u8]) -> u8 {
        let mut entries = (matrix.indptr.at(row)..matrix.indptr.at(row + 1))
            .filter(|&i| matrix.data.at(i).real() != 0.0)
            .map(|i| (matrix.indices.at(i), matrix.data.at(i)));
        let first = entries.next();
        let count = usize::from(first.is_some()) + usize::from(entries.next().is_some());
        self.reason(first, count, leq, matrix.rhs.at(row), flags)
    }
}

impl PackedSparse {
    /// Scan ordered relation spans once without expanding scalar rows.
    pub fn reduce(&self, spans: &[(usize, bool)], flags: &[u8]) -> Result<Reduction, AlgebraError> {
        if flags.len() != self.columns || spans.last().map_or(0, |s| s.0) != self.rhs.len() {
            return Err(AlgebraError::Shape);
        }
        let mut output = Reduction::new(flags, self.rhs.len());
        for &(end, leq) in spans {
            if end > self.rhs.len() || end < output.reasons.len() {
                return Err(AlgebraError::Shape);
            }
            for row in output.reasons.len()..end {
                let reason = output.classify(self, row, leq, flags);
                output.reasons.push(reason);
            }
        }
        Ok(output)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Affine, Number::Integer};

    #[test]
    fn bounds_preserve_contradictions_and_large_integers() {
        let x = Affine::variables(vec![(0, 0)]);
        let zero = x.combine(&x, (&[0], &[0]), "sub").unwrap();
        let neg = zero.combine(&x, (&[0], &[0]), "sub").unwrap();
        let wide = Affine::constants(vec![Integer((1 << 53) + 1)]);
        let matrix =
            PackedSparse::compile_mapped(&[&zero, &neg, &x, &x, &wide], 1, None, Integer(1), None)
                .unwrap();
        let r = matrix.reduce(&[(5, true)], &[1]).unwrap();
        assert_eq!(r.reasons, [CONSTANT, IMPLIED, UPPER, IMPLIED, KEEP]);
        assert_eq!(r.upper, [0.0]);
        assert_eq!(
            matrix
                .reduce(&[(2, true), (5, false)], &[0])
                .unwrap()
                .reasons,
            [CONSTANT, LOWER, KEEP, KEEP, KEEP]
        );
        assert!(matrix.reduce(&[], &[0]).is_err());
        assert!(matrix.reduce(&[(6, true), (5, true)], &[0]).is_err());
        let mut b = matrix.reduce(&[(5, false)], &[4]).unwrap();
        assert_eq!(b.restrict(0, 1., -0.1, 4), KEEP);
        assert_eq!(b.restrict(0, -1., -1.1, 4), KEEP);
        assert_eq!(b.restrict(0, 2., 2., 4), KEEP);
        assert_eq!(b.restrict(0, -1., -0.1, 4), LOWER);
        assert_eq!(b.lower[0], 1.);
    }

    #[test]
    fn scan_only_fixes_provably_determined_columns() {
        let x = Affine::consecutive(0, 0, 2).unwrap();
        let y = Affine::consecutive(0, 2, 2).unwrap();
        let sum = x.combine(&y, (&[0], &[1]), "add").unwrap();
        let link = x.combine(&y, (&[0], &[1]), "sub").unwrap();
        assert!(link.identity(0, 2));
        assert!(!sum.identity(0, 2));
        assert!(!link.identity(1, 2));
        let (r, n) = Reduction::scan(&[&sum, &link], &[false, false], &[1, 1, 1, 0]).unwrap();
        assert_eq!(n, 8);
        assert_eq!(r.reasons, [FIXED, KEEP, KEEP, KEEP]);
        assert_eq!(r.upper, [0., f64::INFINITY, 0., f64::INFINITY]);
        let projected = link.project(&[None, Some(2)]).unwrap();
        let row = projected.value(1).unwrap();
        assert_eq!(
            (row.terms[0].owner, row.terms[0].member, row.terms[0].column),
            (0, 1, 1)
        );
        assert!(link.project(&[None]).is_err());
        assert!(y.project(&[Some(2)]).unwrap().is_run());
        assert!(Reduction::scan(&[&sum], &[], &[]).is_err());
        assert!(Reduction::scan(&[&x], &[true], &[1]).is_err());
    }

    #[test]
    fn scan_retains_fractional_integer_and_conflicting_fixed_rows() {
        let x = Affine::consecutive(0, 0, 2).unwrap();
        let rhs = Affine::constants(vec![Integer(1), Number::Real(1.5)]);
        let row = x.combine(&rhs, (&[0], &[]), "sub").unwrap();
        let (r, _) = Reduction::scan(&[&row, &x], &[false, false], &[7, 3]).unwrap();
        assert_eq!(r.reasons, [FIXED, KEEP, KEEP, FIXED]);
        assert_eq!(r.lower, [1., 0.]);
        assert_eq!(r.upper, r.lower);
    }
}
