//! Pure edit plans. Registration and warning handlers run only after validation.

use crate::{Affine, AlgebraError};
use std::collections::{HashMap, HashSet};

/// Each opaque root token is retained by a declaration until it is unlinked.
/// None names the active objective. Relation slots stay in declaration order.
#[derive(Default)]
pub struct Dependencies {
    owners: HashMap<Option<usize>, Vec<usize>>,
    users: HashMap<usize, HashSet<Option<usize>>>,
}

impl Dependencies {
    pub fn bind(&mut self, slot: Option<usize>, roots: Vec<usize>) {
        if let Some(previous) = self.owners.remove(&slot) {
            for root in previous {
                if let Some(users) = self.users.get_mut(&root) {
                    users.remove(&slot);
                    if users.is_empty() {
                        self.users.remove(&root);
                    }
                }
            }
        }
        for &root in &roots {
            self.users.entry(root).or_default().insert(slot);
        }
        if !roots.is_empty() {
            self.owners.insert(slot, roots);
        }
    }

    /// Even a cancelled term can refer to an owner whose IDs are being reused.
    pub fn affected(&self, root: usize) -> Vec<Option<usize>> {
        self.users
            .get(&root)
            .into_iter()
            .flatten()
            .copied()
            .collect()
    }
}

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
    fn incoming_row(&self, index: usize, owners: &[usize]) -> Result<crate::Row, AlgebraError> {
        let mut row = self.value(index)?;
        for term in &mut row.terms {
            term.owner = *owners.get(term.owner).ok_or(AlgebraError::Index)?;
        }
        Ok(row)
    }

    /// Replace complete rows in incoming order without scanning untouched
    /// destinations. A repeated source selection still has independent slots.
    pub fn replace_at(
        &self,
        incoming: &Self,
        destinations: &[usize],
        owners: &[usize],
    ) -> Result<Self, AlgebraError> {
        if incoming.len() != destinations.len() {
            return Err(AlgebraError::Shape);
        }
        if destinations.is_empty() {
            return Ok(self.clone());
        }
        let mut seen = HashSet::with_capacity(destinations.len());
        let mut edits = Vec::with_capacity(destinations.len());
        for (i, &destination) in destinations.iter().enumerate() {
            if destination >= self.len() || !seen.insert(destination) {
                return Err(AlgebraError::Index);
            }
            edits.push((destination, incoming.incoming_row(i, owners)?));
        }
        let mut result = self.clone().into_declaration()?;
        result.origins = self.origins.splice(&incoming.origins, owners)?;
        result.replace_rows(edits);
        Ok(result)
    }

    /// Copy the chosen rows directly into a new batch. Keep the left owners
    /// in their existing slots and translate incoming identities exactly once.
    pub fn splice(
        &self,
        incoming: &Self,
        positions: &[usize],
        owners: &[usize],
    ) -> Result<Self, AlgebraError> {
        let read = |pos: usize| {
            if pos < self.len() {
                return self.value(pos);
            }
            incoming.incoming_row(pos - self.len(), owners)
        };
        let mut result = if positions.len() == self.len() {
            // Preserve the shared root for incremental grouping. A changed
            // offset or column layout still forces a fresh sparse projection.
            let mut batch = self.clone().into_declaration()?;
            let mut edits = Vec::new();
            for (i, &pos) in positions.iter().enumerate() {
                if pos != i {
                    edits.push((i, read(pos)?));
                }
            }
            batch.replace_rows(edits);
            batch
        } else {
            Self::from_rows(positions.iter().copied().map(read))?
        };
        result.origins = self.origins.splice(&incoming.origins, owners)?;
        Ok(result)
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

    #[test]
    fn targeted_rows_keep_selection_lineage_and_reject_ambiguous_destinations() {
        use crate::{Number::Integer, SparsePlan};
        let source = Affine::consecutive(0, 0, 10)
            .unwrap()
            .take(vec![9, 0, 9])
            .unwrap();
        let initial = SparsePlan::compile(&[&source], 10, false).unwrap();
        let incoming = Affine::consecutive(9, 9, 1)
            .unwrap()
            .with_coefficient(0, 0, Integer(4))
            .unwrap();
        let merged = source.replace_at(&incoming, &[2], &[1]).unwrap();
        assert!(std::ptr::eq(source.row(0).unwrap(), merged.row(0).unwrap()));
        assert_eq!(merged.value(2).unwrap().terms[0].owner, 1);
        let changed = initial.refresh(&[&merged]).unwrap().unwrap().matrix();
        assert_eq!(changed.data.at(0), Integer(1));
        assert_eq!(changed.data.at(2), Integer(4));
        assert_eq!(initial.matrix().data.at(2), Integer(1));
        assert!(source.replace_at(&incoming, &[], &[0]).is_err());
        assert!(source.replace_at(&incoming, &[3], &[0]).is_err());
        assert!(source.replace_at(&incoming, &[0], &[]).is_err());
        assert!(source.replace_at(&source, &[0, 1, 1], &[0]).is_err());
    }
}
