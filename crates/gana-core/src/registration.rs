//! Pure edit plans. Registration and warning handlers run only after validation.

use crate::{Affine, AlgebraError};
use std::collections::{HashMap, HashSet};

/// Positions in the concatenation of the old and incoming rows, in declaration order.
#[derive(Debug, PartialEq)]
pub struct RowEdit {
    pub positions: Vec<usize>,
    pub replaced: usize,
}

/// Each token identifies one complete coordinate, including all its axes.
/// Overlapping keys retain their slot. New keys follow in encounter order.
pub fn merge_rows(current: &[usize], incoming: &[usize]) -> Result<RowEdit, &'static str> {
    let slots: HashMap<_, _> = current.iter().enumerate().map(|(n, &k)| (k, n)).collect();
    if slots.len() != current.len() {
        return Err("Cannot merge into a family with repeated coordinates");
    }
    let mut seen = HashSet::new();
    let mut positions: Vec<_> = (0..current.len()).collect();
    let mut replaced = 0;
    for (i, key) in incoming.iter().enumerate() {
        if !seen.insert(key) {
            return Err("A merge cannot assign the same coordinate twice");
        }
        let source = current.len() + i;
        if let Some(&slot) = slots.get(key) {
            positions[slot] = source;
            replaced += 1;
        } else {
            positions.push(source);
        }
    }
    Ok(RowEdit {
        positions,
        replaced,
    })
}

impl Affine {
    /// Copy the chosen rows directly into a new batch. Keep the left owners
    /// in their existing slots and translate incoming identities exactly once.
    pub fn splice(
        &self,
        incoming: &Self,
        positions: &[usize],
        owners: &[usize],
    ) -> Result<Self, AlgebraError> {
        let mut rows = Vec::with_capacity(positions.len());
        for &pos in positions {
            if pos < self.len() {
                rows.push(self.value(pos)?);
            } else {
                let mut row = incoming.value(pos - self.len())?;
                for term in &mut row.terms {
                    term.owner = *owners.get(term.owner).ok_or(AlgebraError::Index)?;
                }
                rows.push(row);
            }
        }
        Ok(Self::new(rows))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn overlap_preserves_slots() {
        let plan = merge_rows(&[7, 2, 5], &[5, 3, 7, 9]).unwrap();
        assert_eq!(plan.positions, [5, 1, 3, 4, 6]);
        assert_eq!(plan.replaced, 2);
        assert_eq!(merge_rows(&[], &[7]).unwrap().positions, [0]);
        assert_eq!(merge_rows(&[7], &[]).unwrap().positions, [0]);
    }

    #[test]
    fn splice_preserves_offsets_members_and_order() {
        let old = Affine::consecutive(4, 10, 2).unwrap();
        let incoming = Affine::variables(vec![(1, 7), (3, 9)])
            .with_offsets(vec![crate::Number::Integer(5), crate::Number::Real(1.5)])
            .unwrap();
        let merged = old.splice(&incoming, &[3, 1, 2], &[2]).unwrap();
        let first = merged.value(0).unwrap();
        assert_eq!(first.terms[0].owner, 2);
        assert_eq!(first.terms[0].member, 3);
        assert_eq!(first.terms[0].column, 9);
        assert_eq!(first.offset, crate::Number::Real(1.5));
        assert_eq!(merged.value(1), old.value(1));
        assert_eq!(merged.value(2).unwrap().offset, crate::Number::Integer(5));
        assert!(old.splice(&incoming, &[2], &[]).is_err());
        assert!(old.splice(&incoming, &[4], &[2]).is_err());
        assert_eq!(incoming.value(1).unwrap().terms[0].owner, 0);
    }

    #[test]
    fn ambiguous_coordinates_are_rejected() {
        assert!(merge_rows(&[2, 2], &[3]).is_err());
        assert!(merge_rows(&[2], &[3, 3]).is_err());
    }
}
