//! Sparse rows for declarations outside the packed numeric range. Aggregate
//! occurrences in declaration order before any floating-point interchange.

use crate::{collect_columns, AlgebraError, Scalar};

/// Immutable CSR coefficients and right-hand sides in declared row order.
#[derive(Debug)]
pub struct ExactRows {
    columns: usize,
    indices: Vec<usize>,
    indptr: Vec<usize>,
    values: Vec<Scalar>,
    rhs: Vec<Scalar>,
}

impl ExactRows {
    /// Keep the first position of each repeated column, including exact zeros.
    pub fn new(
        rows: impl IntoIterator<Item = (Vec<(usize, Scalar)>, Scalar)>,
        columns: usize,
    ) -> Result<Self, AlgebraError> {
        let mut result = Self {
            columns,
            indices: Vec::new(),
            indptr: vec![0],
            values: Vec::new(),
            rhs: Vec::new(),
        };
        for (terms, bound) in rows {
            if terms.iter().any(|(column, _)| *column >= columns) {
                return Err(AlgebraError::Index);
            }
            for (column, value) in collect_columns(terms)? {
                result.indices.push(column);
                result.values.push(value);
            }
            result.indptr.push(result.values.len());
            result.rhs.push(bound);
        }
        Ok(result)
    }

    /// Split ordered declarations once before aggregating repeated columns.
    pub fn axes(
        rows: Vec<crate::DeclaredRow>,
        widths: (usize, usize),
    ) -> Result<(Self, Self), AlgebraError> {
        let mut decisions = Vec::with_capacity(rows.len());
        let mut parameters = Vec::with_capacity(rows.len());
        for row in rows {
            decisions.push((row.decisions, row.rhs.clone()));
            parameters.push((row.parameters, row.rhs));
        }
        Ok((
            Self::new(decisions, widths.0)?,
            Self::new(parameters, widths.1)?,
        ))
    }

    fn nonnegativity_column(&self, row: usize) -> Option<usize> {
        let zero = Scalar::Small(0);
        if !self.rhs.get(row)?.equivalent(&zero) {
            return None;
        }
        let mut terms =
            (self.indptr[row]..self.indptr[row + 1]).filter(|&i| !self.values[i].equivalent(&zero));
        let first = terms.next()?;
        (self.values[first].equivalent(&Scalar::Small(-1)) && terms.next().is_none())
            .then_some(self.indices[first])
    }

    /// Filter inequalities while retaining the original row numbers for MPS.
    pub fn solver_rows(
        &self,
        layout: &crate::derived::RowLayout,
        flags: &[u8],
        lower: Option<&[f64]>,
    ) -> Result<Vec<(usize, char)>, AlgebraError> {
        if self.columns != flags.len()
            || lower.is_some_and(|v| v.len() != flags.len())
            || self.rhs.len() != layout.groups.last().map_or(0, |g| g.1)
        {
            return Err(AlgebraError::Shape);
        }
        let equalities = layout.inequalities..layout.ordinary;
        let mut rows = Vec::new();
        for i in 0..self.rhs.len() {
            if equalities.contains(&i) {
                rows.push((i, '='));
            } else if !self.nonnegativity_column(i).is_some_and(|j| {
                crate::formulation::implied_domain(
                    flags[j] & 1 != 0,
                    flags[j] & 4 != 0,
                    lower.map(|limits| limits[j]),
                )
            }) {
                rows.push((i, '<'));
            }
        }
        Ok(rows)
    }

    pub fn shape(&self) -> (usize, usize) {
        (self.rhs.len(), self.columns)
    }

    pub fn rhs(&self) -> &[Scalar] {
        &self.rhs
    }

    /// Return the data, column IDs and row offsets without dense allocation.
    pub fn parts(&self) -> (&[Scalar], &[usize], &[usize]) {
        (&self.values, &self.indices, &self.indptr)
    }

    /// Allocate a detached matrix only on an explicit dense request.
    pub fn dense(&self) -> Result<Vec<Vec<Scalar>>, AlgebraError> {
        self.window(0, self.rhs.len())
    }

    pub fn window(&self, start: usize, end: usize) -> Result<Vec<Vec<Scalar>>, AlgebraError> {
        self.indptr
            .get(start..=end)
            .filter(|_| start <= end)
            .ok_or(AlgebraError::Index)?
            .windows(2)
            .map(|span| {
                let mut row = Vec::new();
                row.try_reserve_exact(self.columns)
                    .map_err(|_| AlgebraError::Overflow)?;
                row.resize(self.columns, Scalar::Small(0));
                for i in span[0]..span[1] {
                    row[self.indices[i]] = self.values[i].clone();
                }
                Ok(row)
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use num_bigint::BigInt;
    use Scalar::{Integer, Small};

    #[test]
    fn partial_cancellation_precedes_rounding() {
        let high = BigInt::from(1) << 140usize;
        let wide = Integer(&high + 3);
        let row = vec![(2, wide.clone()), (0, wide.clone()), (2, Integer(-&high))];
        let data = ExactRows::new([(row, wide.clone()), (vec![], Small(0))], 3).unwrap();
        assert_eq!(data.shape(), (2, 3));
        let (values, cols, pointers) = data.parts();
        assert_eq!(values, [Integer(3.into()), wide.clone()]);
        assert_eq!(cols, [2, 0]);
        assert_eq!(pointers, [0, 2, 2]);
        assert_eq!(data.rhs(), [wide.clone(), Small(0)]);
        assert_eq!(
            data.dense().unwrap(),
            [vec![wide, Small(0), Integer(3.into())], vec![Small(0); 3],]
        );
    }

    #[test]
    fn promote_an_overflowing_prefix_even_if_the_sum_is_zero() {
        let terms = vec![(0, Small(i128::MAX)), (0, Small(1)), (0, Small(i128::MIN))];
        let rows = ExactRows::new([(terms, Small(1))], 1).unwrap();
        assert_eq!(rows.parts().0, [Integer(0.into())]);
        assert_eq!(rows.parts().2, [0, 1]);
    }

    #[test]
    fn invalid_columns_are_rejected_before_export() {
        let bad = vec![(0, Small(1)), (1, Small(2))];
        assert_eq!(
            ExactRows::new([(bad, Small(0))], 1).unwrap_err(),
            AlgebraError::Index
        );
        let sparse = ExactRows::new([(vec![], Small(0))], usize::MAX).unwrap();
        assert_eq!(sparse.shape(), (1, usize::MAX));
        assert_eq!(sparse.dense(), Err(AlgebraError::Overflow));
        assert_eq!(ExactRows::new([], 3).unwrap().parts().2, [0]);
    }
}
