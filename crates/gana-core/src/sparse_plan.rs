//! Incremental compilation for ordered, unprojected constraint batches.

use crate::session::MAX_CHANGES;
use crate::{Affine, AlgebraError, Number, PackedSparse};
use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::sync::Arc;

/// Only position lists survive intermediate reads. Tokens distinguish branches
/// from the same matrix without retaining any old coefficient buffers.
#[derive(Clone, Debug, Default)]
pub(crate) struct History {
    revision: Arc<()>,
    previous: VecDeque<(Arc<()>, Arc<[usize]>)>,
    count: usize,
}

impl History {
    fn record(&mut self, positions: Vec<usize>) {
        if positions.is_empty() {
            return;
        }
        let prior = std::mem::take(&mut self.revision);
        self.count += positions.len();
        self.previous.push_back((prior, positions.into()));
        while self.count > MAX_CHANGES {
            self.count -= self.previous.pop_front().unwrap().1.len();
        }
    }

    pub(crate) fn since(&self, old: &Self) -> Option<BTreeSet<usize>> {
        let mut touched = BTreeSet::new();
        if Arc::ptr_eq(&self.revision, &old.revision) {
            return Some(touched);
        }
        for (revision, positions) in self.previous.iter().rev() {
            touched.extend(positions.iter().copied());
            if Arc::ptr_eq(revision, &old.revision) {
                return Some(touched);
            }
        }
        None
    }
}

/// Retain affine lineage with the current revision, independently of solver handles.
#[derive(Clone)]
pub struct SparsePlan {
    batches: Arc<[Affine]>,
    starts: Arc<[usize]>,
    replacements: BTreeMap<usize, Affine>,
    matrix: Arc<PackedSparse>,
    omit_zeros: bool,
}

impl SparsePlan {
    pub(crate) fn matches(&self, relations: &[(Affine, u8)]) -> bool {
        self.batches.len() == relations.len()
            && relations
                .iter()
                .enumerate()
                .all(|(slot, (b, _))| self.batch(slot).identifies(b))
    }

    pub(crate) fn compatible(&self, columns: usize, omit_zeros: bool) -> bool {
        self.matrix.columns == columns && self.omit_zeros == omit_zeros
    }

    /// Start with the same checked compiler used outside a reuse block.
    pub fn compile(
        batches: &[&Affine],
        columns: usize,
        omit_zeros: bool,
    ) -> Result<Self, AlgebraError> {
        let matrix = PackedSparse::compile_filtered(
            batches,
            columns,
            None,
            Number::Integer(1),
            None,
            omit_zeros,
        )?;
        Ok(Self::capture(batches, matrix, omit_zeros))
    }

    fn capture(batches: &[&Affine], matrix: PackedSparse, omit_zeros: bool) -> Self {
        Self {
            starts: batches
                .iter()
                .scan(0, |start, batch| {
                    let offset = *start;
                    *start += batch.len();
                    Some(offset)
                })
                .collect(),
            batches: batches.iter().copied().cloned().collect(),
            replacements: BTreeMap::new(),
            matrix: Arc::new(matrix),
            omit_zeros,
        }
    }

    /// Retain the exact rows independently of the compilation that produced them.
    pub fn matrix(&self) -> Arc<PackedSparse> {
        self.matrix.clone()
    }

    /// Return None if any batch or stored column layout requires a full build.
    /// Publish only after every changed row has passed checked accumulation.
    pub fn refresh(&self, batches: &[&Affine]) -> Result<Option<Self>, AlgebraError> {
        if self.batches.len() != batches.len() {
            return Ok(None);
        }
        Ok(self
            .refresh_batches(batches.iter().copied().enumerate(), false)?
            .map(|(plan, _)| plan))
    }

    fn batch(&self, slot: usize) -> &Affine {
        self.replacements.get(&slot).unwrap_or(&self.batches[slot])
    }

    /// The caller supplies exactly the families affected since this plan.
    /// A failed attempt leaves every previous projection available.
    pub(crate) fn refresh_slots<'a>(
        &self,
        changes: impl Iterator<Item = (usize, &'a Affine)>,
    ) -> Result<Option<(Self, BTreeSet<usize>)>, AlgebraError> {
        self.refresh_batches(changes, true)
    }

    fn refresh_batches<'a>(
        &self,
        changes: impl Iterator<Item = (usize, &'a Affine)>,
        registered: bool,
    ) -> Result<Option<(Self, BTreeSet<usize>)>, AlgebraError> {
        let mut next = self.clone();
        let mut touched = Vec::new();
        let mut rows = BTreeSet::new();
        for (slot, batch) in changes {
            let previous = self.batch(slot);
            if batch.identifies(previous) {
                continue;
            }
            let edits = match batch.coefficient_edits(previous) {
                Some(ids) => ids,
                None if registered && previous.len() == batch.len() => (0..batch.len()).collect(),
                None => return Ok(None),
            };
            for id in edits.into_iter().filter(|&id| id < batch.len()) {
                let row = self.starts[slot] + id;
                if !next.patch(row, id, batch, registered, &mut touched)? {
                    return Ok(None);
                }
                rows.insert(row);
            }
            next.replacements.insert(slot, batch.clone());
        }
        if !touched.is_empty() {
            Arc::make_mut(&mut next.matrix).history.record(touched);
        }
        Ok(Some((next, rows)))
    }

    fn patch(
        &mut self,
        row: usize,
        id: usize,
        batch: &Affine,
        registered: bool,
        touched: &mut Vec<usize>,
    ) -> Result<bool, AlgebraError> {
        let rhs = batch.value(id)?.offset.multiply(Number::Integer(-1))?;
        if rhs != self.matrix.rhs.at(row) {
            if !registered {
                return Ok(false);
            }
            Arc::make_mut(&mut Arc::make_mut(&mut self.matrix).rhs).set(row, rhs);
        }
        let values = batch.matrix(id)?;
        Ok(Arc::make_mut(&mut self.matrix).replace_values(row, values, self.omit_zeros, touched))
    }
}

impl PackedSparse {
    /// Compare column IDs as well as row lengths. Cancellation may remove one
    /// column and introduce another at the same position on a filtered export.
    fn replace_values(
        &mut self,
        row: usize,
        values: Vec<(usize, Number)>,
        omit_zeros: bool,
        touched: &mut Vec<usize>,
    ) -> bool {
        let mut position = self.indptr.at(row);
        let end = self.indptr.at(row + 1);
        for (column, value) in values {
            if omit_zeros && value.real() == 0.0 {
                continue;
            }
            if position == end || self.indices.at(position) != column {
                return false;
            }
            // One entry beyond the transfer limit invalidates this history.
            if touched.len() <= MAX_CHANGES && self.data.at(position).real() != value.real() {
                touched.push(position);
            }
            self.data.set(position, value);
            position += 1;
        }
        position == end
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Number::{Integer, Real};

    #[test]
    fn shares_layout_and_keeps_old_versions_across_batches() {
        let x = Affine::consecutive(0, 0, 8193).unwrap();
        let y = x.with_offsets(vec![Integer(-9); x.len()]).unwrap();
        let original = SparsePlan::compile(&[&x, &y], x.len(), false).unwrap();
        let before = original.matrix();
        let a = x.with_coefficient(4095, 0, Real(0.125)).unwrap();
        let b = y.with_coefficient(0, 0, Integer(1 << 100)).unwrap();
        let edited = original.refresh(&[&a, &b]).unwrap().unwrap();
        let after = edited.matrix();
        assert!(Arc::ptr_eq(&before.rhs, &after.rhs));
        assert!(Arc::ptr_eq(&before.indptr, &after.indptr));
        assert!(Arc::ptr_eq(&before.indices, &after.indices));
        assert_eq!(after.data.at(4095), Real(0.125));
        assert_eq!(after.data.at(x.len()), Integer(1 << 100));
        let c = a.with_coefficient(4096, 0, Integer(0)).unwrap();
        let d = c.with_coefficient(4095, 0, Integer(2)).unwrap();
        assert_eq!(d.coefficient_edits(&c).unwrap(), [4095]);
        let final_rows = edited.refresh(&[&d, &b]).unwrap().unwrap().matrix();
        let full = SparsePlan::compile(&[&d, &b], x.len(), false)
            .unwrap()
            .matrix();
        assert!(full.data.iter().eq(final_rows.data.iter()));
        assert!(full.rhs.iter().eq(final_rows.rhs.iter()));
        assert!(before.data.iter().all(|v| v == Integer(1)));
        assert_eq!(after.data.at(4096), Integer(1));
        assert_eq!(after.data.at(4095), Real(0.125));
    }

    #[test]
    fn independent_inputs_and_lost_edits_require_a_fresh_compilation() {
        let x = Affine::consecutive(0, 0, 5).unwrap();
        let y = Affine::consecutive(0, 0, 5).unwrap();
        let a = x.with_coefficient(2, 0, Integer(9)).unwrap();
        let b = x.with_coefficient(4, 0, Integer(8)).unwrap();
        let plan = SparsePlan::compile(&[&a], 5, false).unwrap();
        assert!(plan.refresh(&[]).unwrap().is_none());
        for other in [&x, &y, &b, &x.take(vec![1, 0, 2, 3, 4]).unwrap()] {
            assert!(plan.refresh(&[other]).unwrap().is_none());
        }
        let prefix = x.take(vec![0, 1, 2]).unwrap();
        let hidden = b.take(vec![0, 1, 2]).unwrap();
        let short = SparsePlan::compile(&[&prefix], 5, false).unwrap();
        let rows = short.refresh(&[&hidden]).unwrap().unwrap().matrix();
        assert_eq!(rows.data.len(), 3);
        assert!(rows.data.iter().all(|v| v == Integer(1)));
    }

    #[test]
    fn filtered_zero_changes_and_overflow_never_publish_partial_edits() {
        let x = Affine::consecutive(0, 0, 3).unwrap();
        let repeated = x.combine(&x, (&[0], &[0]), "add").unwrap();
        let plan = SparsePlan::compile(&[&x, &repeated], 3, true).unwrap();
        let first = x.with_coefficient(1, 0, Integer(4)).unwrap();
        let cancel = repeated.with_coefficient(2, 0, Integer(-1)).unwrap();
        assert!(plan.refresh(&[&first, &cancel]).unwrap().is_none());
        let overflow = repeated.with_coefficient(2, 0, Integer(i128::MAX)).unwrap();
        assert!(matches!(
            plan.refresh(&[&first, &overflow]),
            Err(AlgebraError::Overflow)
        ));
        let filtered = SparsePlan::compile(&[&cancel], 3, true).unwrap();
        let restore = cancel.with_coefficient(2, 0, Integer(0)).unwrap();
        assert!(filtered.refresh(&[&restore]).unwrap().is_none());
        assert_eq!(plan.matrix().data.at(1), Integer(1));
        assert_eq!(plan.matrix().data.at(5), Integer(2));
    }
}
