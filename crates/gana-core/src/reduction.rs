//! Lossless reductions over packed rows. A skipped row remains authoritative.
use crate::{Affine, AlgebraError, Number, PackedSparse};

const KEEP: u8 = 0;
const CONSTANT: u8 = 1;
const UPPER: u8 = 2;
const LOWER: u8 = 3;
const IMPLIED: u8 = 4;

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
    fn new(flags: &[u8], rows: usize) -> Self {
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
                    output.inspect([(j, coefficient)], offset, leq, flags, &mut nonzeros)?
                } else {
                    let row = batch.value(n)?;
                    let entries = row.matrix_mapped(None, Number::Integer(1), None)?;
                    output.inspect(entries, row.offset, leq, flags, &mut nonzeros)?
                };
                output.reasons.push(reason);
            }
        }
        Ok((output, nonzeros))
    }

    fn inspect(
        &mut self,
        entries: impl IntoIterator<Item = (usize, Number)>,
        offset: Number,
        leq: bool,
        flags: &[u8],
        nonzeros: &mut usize,
    ) -> Result<u8, AlgebraError> {
        let mut terms = entries.into_iter().filter(|(_, c)| c.real() != 0.0);
        let first = terms.next();
        let mut count = 0;
        for (j, _) in first.into_iter().chain(terms) {
            if j >= flags.len() {
                return Err(AlgebraError::Index);
            }
            count += 1;
        }
        *nonzeros += count;
        let rhs = offset.multiply(Number::Integer(-1))?;
        Ok(self.reason(first, count, leq, rhs, flags))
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
}
