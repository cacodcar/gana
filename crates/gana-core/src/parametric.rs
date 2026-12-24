//! Split each affine row once into A x <= b + F theta, retaining exact numbers.

use crate::affine_storage::ColumnSums;
use crate::sparse::{ColumnMaps, CsrBuilder};
use crate::{Affine, AlgebraError, Number, PackedNumbers, PackedSparse, Row};
use std::sync::Arc;

impl PackedSparse {
    /// Owner slots decide the column space before duplicate accumulation.
    /// Anonymous interval members receive their final columns at registration.
    pub fn parametric(
        batches: &[&Affine],
        widths: (usize, usize),
        theta: &[Vec<bool>],
        mappings: Option<&ColumnMaps>,
        omit_zeros: bool,
    ) -> Result<(Self, Self), AlgebraError> {
        if theta.len() != batches.len() || mappings.is_some_and(|m| m.len() != batches.len()) {
            return Err(AlgebraError::Shape);
        }
        let mut decisions = CsrBuilder::new(omit_zeros);
        let mut parameters = CsrBuilder::new(omit_zeros);
        let mut offsets = PackedNumbers::default();
        for (i, batch) in batches.iter().enumerate() {
            let map = mappings.map(|m| m[i].as_slice());
            for row in batch.values() {
                let (a, f) = row.split(widths, &theta[i], map)?;
                decisions.append(a.entries);
                parameters.append(f.entries);
                offsets.push(row.offset.multiply(Number::Integer(-1))?);
            }
        }
        let rhs = Arc::new(offsets);
        Ok((
            decisions.finish(widths.0, rhs.clone()),
            parameters.finish(widths.1, rhs),
        ))
    }
}

impl Row {
    /// Negate every theta occurrence before adding it to the right-hand side.
    pub(crate) fn split(
        &self,
        widths: (usize, usize),
        mask: &[bool],
        mapping: Option<&[Option<Vec<usize>>]>,
    ) -> Result<(ColumnSums, ColumnSums), AlgebraError> {
        let mut a = ColumnSums::default();
        let mut f = ColumnSums::default();
        for term in &self.terms {
            let (target, column, width, value) =
                if *mask.get(term.owner).ok_or(AlgebraError::Index)? {
                    (
                        &mut f,
                        term.resolve_column(mapping)?,
                        widths.1,
                        term.coefficient.multiply(Number::Integer(-1))?,
                    )
                } else {
                    (&mut a, term.column, widths.0, term.coefficient)
                };
            if column >= width {
                return Err(AlgebraError::Index);
            }
            target.add(column, value)?;
        }
        Ok((a, f))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Number::{Integer, Real};
    use crate::Term;

    fn mixed(offset: Number) -> Affine {
        let terms = [
            (1, 0, Integer(3)),
            (0, 0, Integer(2)),
            (1, 1, Integer(-5)),
            (0, 0, Integer(-2)),
            (1, 0, Real(0.25)),
        ]
        .into_iter()
        .map(|(owner, column, coefficient)| Term {
            owner,
            member: column,
            column,
            coefficient,
        })
        .collect();
        Affine::new(vec![Row { terms, offset }])
    }

    #[test]
    fn independent_columns_share_rhs_across_repeated_rows() {
        let batch = mixed(Integer(-11)).take(vec![0, 0]).unwrap();
        let maps = vec![vec![None, Some(vec![2, 0])]];
        let compile = |omit| {
            PackedSparse::parametric(&[&batch], (1, 3), &[vec![false, true]], Some(&maps), omit)
                .unwrap()
        };
        let (a, f) = compile(false);
        assert!(Arc::ptr_eq(&a.rhs, &f.rhs));
        assert_eq!(a.rhs.at(1), Integer(11));
        assert_eq!(a.indices.iter().collect::<Vec<_>>(), [0, 0]);
        assert_eq!(a.data.at(0), Integer(0));
        assert_eq!(f.indices.iter().collect::<Vec<_>>(), [2, 0, 2, 0]);
        assert_eq!(f.data.at(0), Real(-3.25));
        assert_eq!(f.data.at(3), Integer(5));
        let (a, f) = compile(true);
        assert!(a.indices.is_empty());
        assert_eq!(a.indptr.iter().collect::<Vec<_>>(), [0, 0, 0]);
        assert_eq!(f.indptr.iter().collect::<Vec<_>>(), [0, 2, 4]);
    }

    #[test]
    fn validate_both_column_spaces_and_negation() {
        let rows = mixed(Integer(0));
        let mask = [vec![false, true]];
        let compile = |widths, owners: &[Vec<bool>], maps: Option<&ColumnMaps>| {
            PackedSparse::parametric(&[&rows], widths, owners, maps, false).unwrap_err()
        };
        assert_eq!(compile((1, 2), &[], None), AlgebraError::Shape);
        assert_eq!(compile((1, 2), &mask, Some(&vec![])), AlgebraError::Shape);
        assert_eq!(compile((1, 2), &[vec![false]], None), AlgebraError::Index);
        assert_eq!(compile((0, 2), &mask, None), AlgebraError::Index);
        assert_eq!(compile((1, 1), &mask, None), AlgebraError::Index);
        assert_eq!(
            compile((1, 2), &mask, Some(&vec![vec![None, Some(vec![0])]])),
            AlgebraError::Index
        );
        let huge = mixed(Integer(i128::MIN));
        assert_eq!(
            PackedSparse::parametric(&[&huge], (1, 2), &mask, None, false).unwrap_err(),
            AlgebraError::Overflow
        );
    }
}
