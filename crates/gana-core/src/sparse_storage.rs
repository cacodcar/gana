//! Compact solver buffers, independent of the public detached CSR vectors.

use crate::{Number, NumberBuffer, PackedSparse};
use std::borrow::Borrow;
use std::sync::Arc;

/// Store each index stream at its own width. Only the first large value widens it.
#[derive(Debug)]
pub enum Indices {
    Narrow(Vec<u32>),
    Wide(Vec<usize>),
}

impl Indices {
    pub fn zeros(len: usize) -> Self {
        Self::Narrow(vec![0; len])
    }

    pub fn len(&self) -> usize {
        match self {
            Self::Narrow(v) => v.len(),
            Self::Wide(v) => v.len(),
        }
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub fn at(&self, n: usize) -> usize {
        match self {
            Self::Narrow(v) => v[n] as usize,
            Self::Wide(v) => v[n],
        }
    }

    pub fn iter(&self) -> impl ExactSizeIterator<Item = usize> + '_ {
        (0..self.len()).map(|n| self.at(n))
    }

    /// A CSR position belongs to the last start at or before it, even
    /// when consecutive empty rows share an offset.
    fn row_of(&self, position: usize) -> usize {
        let end = match self {
            Self::Narrow(v) => v.partition_point(|&x| x as usize <= position),
            Self::Wide(v) => v.partition_point(|&x| x <= position),
        };
        end - 1
    }

    /// Transpose positions and CSR indices must never wrap at the u32 boundary.
    pub fn set(&mut self, n: usize, value: usize) {
        match self {
            Self::Narrow(v) => match u32::try_from(value) {
                Ok(small) => v[n] = small,
                Err(_) => {
                    let mut wide = v.iter().map(|&x| x as usize).collect::<Vec<_>>();
                    wide[n] = value;
                    *self = Self::Wide(wide);
                }
            },
            Self::Wide(v) => v[n] = value,
        }
    }

    pub(crate) fn push(&mut self, value: usize) {
        match self {
            Self::Narrow(v) => v.push(0),
            Self::Wide(v) => v.push(0),
        }
        self.set(self.len() - 1, value);
    }

    pub(crate) fn compact(&mut self) {
        match self {
            Self::Narrow(v) => v.shrink_to_fit(),
            Self::Wide(v) => v.shrink_to_fit(),
        }
    }

    pub(crate) fn reserved_bytes(&self) -> usize {
        match self {
            Self::Narrow(v) => v.capacity() * size_of::<u32>(),
            Self::Wide(v) => v.capacity() * size_of::<usize>(),
        }
    }
}

// Localize type changes to one block. A late real must not force a second
// allocation as large as the entire integer matrix (and vice versa).
const BLOCK: usize = 4096;

/// Exact numeric stream. Uniform blocks need no per-entry allocation.
#[derive(Clone, Debug)]
pub struct PackedNumbers<B = NumberBuffer> {
    blocks: Vec<B>,
    len: usize,
}

impl Default for PackedNumbers {
    fn default() -> Self {
        Self {
            blocks: Vec::new(),
            len: 0,
        }
    }
}

impl PackedNumbers {
    /// The caller has detached the changed right-hand side from prior revisions.
    pub(crate) fn set(&mut self, n: usize, value: Number) {
        self.blocks[n / BLOCK].set(n % BLOCK, value);
    }

    pub(crate) fn push(&mut self, value: Number) {
        if self.len.is_multiple_of(BLOCK) {
            self.blocks.push(NumberBuffer::Uniform(value, 1));
        } else {
            self.blocks
                .last_mut()
                .expect("nonempty block")
                .append(value);
        }
        self.len += 1;
    }

    /// Finish the stream before sharing. Appends need no reference counting.
    pub(crate) fn share(self) -> PackedNumbers<Arc<NumberBuffer>> {
        PackedNumbers {
            blocks: self.blocks.into_iter().map(Arc::new).collect(),
            len: self.len,
        }
    }

    pub(crate) fn reserved_bytes(&self) -> usize {
        self.blocks.capacity() * size_of::<NumberBuffer>() + self.payload_bytes()
    }
}

impl PackedNumbers<Arc<NumberBuffer>> {
    /// Copy a block only if one of its exact values actually changes.
    pub(crate) fn set(&mut self, n: usize, value: Number) {
        if !NumberBuffer::identical(self.at(n), value) {
            Arc::make_mut(&mut self.blocks[n / BLOCK]).set(n % BLOCK, value);
        }
    }

    pub(crate) fn reserved_bytes(&self) -> usize {
        self.blocks.capacity() * size_of::<Arc<NumberBuffer>>()
            + self.blocks.len() * size_of::<NumberBuffer>()
            + self.payload_bytes()
    }
}

impl PackedSparse {
    /// Compare the matrix attached to the solver with the latest snapshot.
    /// Independent compiles never qualify, even if the dimensions match.
    pub fn solver_changes(
        &self,
        previous: &Self,
        limit: usize,
    ) -> Option<Vec<(usize, usize, f64)>> {
        if !self.shares_layout(previous) {
            return None;
        }
        let mut edits = Vec::new();
        for position in self.history.since(&previous.history)? {
            let value = self.data.at(position).real();
            if value == previous.data.at(position).real() {
                continue;
            }
            if edits.len() == limit || !value.is_finite() {
                return None;
            }
            edits.push((
                self.indptr.row_of(position),
                self.indices.at(position),
                value,
            ));
        }
        Some(edits)
    }

    fn shares_layout(&self, other: &Self) -> bool {
        self.columns == other.columns
            && self.data.len() == other.data.len()
            && Arc::ptr_eq(&self.indices, &other.indices)
            && Arc::ptr_eq(&self.indptr, &other.indptr)
            && Arc::ptr_eq(&self.rhs, &other.rhs)
    }
}

impl<B: Borrow<NumberBuffer>> PackedNumbers<B> {
    pub fn at(&self, n: usize) -> Number {
        self.blocks[n / BLOCK].borrow().at(n % BLOCK)
    }

    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    pub fn iter(&self) -> impl ExactSizeIterator<Item = Number> + '_ {
        (0..self.len).map(|n| self.at(n))
    }

    fn payload_bytes(&self) -> usize {
        self.blocks
            .iter()
            .map(|block| block.borrow().reserved_bytes())
            .sum()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Affine, AlgebraError, PackedSparse, Row, Sparse, Term};

    #[test]
    #[cfg(target_pointer_width = "64")]
    fn widening_keeps_prior_indices_and_handles_random_writes() {
        let boundary = u32::MAX as usize;
        let mut indices = Indices::zeros(0);
        indices.push(3);
        indices.push(boundary);
        assert!(matches!(indices, Indices::Narrow(_)));
        indices.push(boundary + 1);
        indices.push(4);
        indices.set(1, usize::MAX);
        assert_eq!(
            indices.iter().collect::<Vec<_>>(),
            [3, usize::MAX, boundary + 1, 4]
        );

        let mut positions = Indices::zeros(3);
        positions.set(2, boundary);
        positions.set(0, boundary + 1);
        assert_eq!(
            positions.iter().collect::<Vec<_>>(),
            [boundary + 1, 0, boundary]
        );
    }

    #[test]
    fn late_mixed_kinds_preserve_float_payloads_and_exact_integers() {
        let mut values = PackedNumbers::default();
        let nan = f64::from_bits(0x7ff8_0000_0000_0031);
        let mut expected = vec![Number::Real(nan); BLOCK - 2];
        expected.extend([Number::Real(-0.0), Number::Integer(i128::MIN)]);
        expected.extend([
            Number::Integer(5),
            Number::Integer(i128::MAX),
            Number::Real(0.0),
            Number::Real(-0.0),
        ]);
        for &number in &expected {
            values.push(number);
        }
        assert_eq!(values.len(), expected.len());
        for (actual, wanted) in values.iter().zip(expected) {
            match (actual, wanted) {
                (Number::Real(x), Number::Real(y)) => assert_eq!(x.to_bits(), y.to_bits()),
                (Number::Integer(x), Number::Integer(y)) => assert_eq!(x, y),
                _ => panic!("number kind changed"),
            }
        }
    }

    #[test]
    fn mapped_projection_matches_detached_csr_through_cancellation() {
        let column = |owner, coefficient| Term {
            owner,
            member: 0,
            column: 7,
            coefficient: Number::Integer(coefficient),
        };
        let source = Affine::new(vec![
            Row {
                terms: vec![column(0, 11), column(1, -11), column(2, i128::MIN)],
                offset: Number::Integer(8),
            },
            Row {
                terms: vec![],
                offset: Number::Real(0.5),
            },
        ])
        .take(vec![1, 0, 0])
        .unwrap();
        let maps = vec![vec![Some(vec![3]), Some(vec![3]), None]];
        let owners = vec![vec![true, true, false]];
        let factor = Number::Integer(-1);
        let packed =
            PackedSparse::compile_mapped(&[&source], 4, Some(&owners), factor, Some(&maps))
                .unwrap();
        let detached =
            Sparse::compile_mapped(&[&source], 4, Some(&owners), factor, Some(&maps)).unwrap();
        assert_eq!(packed.indices.iter().collect::<Vec<_>>(), detached.indices);
        assert_eq!(packed.indptr.iter().collect::<Vec<_>>(), detached.indptr);
        assert_eq!(packed.data.iter().collect::<Vec<_>>(), detached.data);
        assert_eq!(packed.rhs.iter().collect::<Vec<_>>(), detached.rhs);
        assert_eq!(packed.data.at(0), Number::Integer(0));
        assert_eq!(packed.indptr.iter().collect::<Vec<_>>(), [0, 0, 1, 2]);
        assert_eq!(
            PackedSparse::compile_mapped(&[&source], 3, Some(&owners), factor, Some(&maps))
                .unwrap_err(),
            AlgebraError::Index
        );
    }

    #[test]
    fn uniform_matrix_needs_only_indices_and_per_block_headers() {
        let size = BLOCK * 3;
        let variables = Affine::variables((0..size).map(|n| (n, n)).collect());
        let matrix =
            PackedSparse::compile_mapped(&[&variables], size, None, Number::Integer(1), None)
                .unwrap();
        assert_eq!(matrix.rhs.len(), size);
        assert_eq!(matrix.data.len(), size);
        assert!(matrix.reserved_bytes() < 9 * size);
    }
}

#[cfg(test)]
mod shared_blocks {
    use super::*;
    use crate::Number::{Integer, Real};

    #[test]
    fn detach_only_changed_blocks_and_preserve_exact_kinds() {
        let mut stream = PackedNumbers::default();
        for _ in 0..3 * BLOCK {
            stream.push(Integer(1));
        }
        let before = stream.share();
        let mut changed = before.clone();
        changed.set(2, Integer(1));
        changed.set(BLOCK, Integer(7));
        changed.set(BLOCK + 1, Integer(9));
        changed.set(BLOCK + 2, Real(-0.0));
        changed.set(BLOCK + 3, Real(2.5));
        changed.set(BLOCK + 3, Integer(i128::MAX));
        assert!(Arc::ptr_eq(&before.blocks[0], &changed.blocks[0]));
        assert!(!Arc::ptr_eq(&before.blocks[1], &changed.blocks[1]));
        assert!(Arc::ptr_eq(&before.blocks[2], &changed.blocks[2]));
        assert_eq!(changed.at(BLOCK + 1), Integer(9));
        assert!(changed.at(BLOCK + 2).real().is_sign_negative());
        assert_eq!(changed.at(BLOCK + 3), Integer(i128::MAX));
        assert!(before.iter().all(|n| n == Integer(1)));

        let mut reals = PackedNumbers::default();
        reals.push(Real(1.0));
        reals.push(Real(2.0));
        let mut shared = reals.share();
        shared.set(0, Real(0.5));
        assert_eq!(shared.at(0), Real(0.5));
    }
}

#[cfg(test)]
mod solver_changes {
    use super::*;
    use crate::{Affine, Number::Integer, Number::Real, Row, SparsePlan};

    #[test]
    fn bounded_diff_skips_empty_rows_and_unchanged_blocks() {
        let empty = Affine::new(vec![
            Row {
                terms: vec![],
                offset: Integer(0)
            };
            3
        ]);
        let x = Affine::consecutive(0, 0, 2 * BLOCK + 1).unwrap();
        let a = SparsePlan::compile(&[&empty, &x], x.len(), false).unwrap();
        let changed = x.with_coefficient(0, 0, Integer(2)).unwrap();
        let b = a.refresh(&[&empty, &changed]).unwrap().unwrap();
        let more = changed.with_coefficient(2 * BLOCK, 0, Real(0.25)).unwrap();
        let c = b.refresh(&[&empty, &more]).unwrap().unwrap();
        let old = a.matrix();
        let new = c.matrix();
        assert_eq!(
            new.solver_changes(&old, 2),
            Some(vec![(3, 0, 2.0), (2 * BLOCK + 3, 2 * BLOCK, 0.25)])
        );
        assert!(new.solver_changes(&old, 1).is_none());
        assert_eq!(
            new.solver_changes(&b.matrix(), 1),
            Some(vec![(2 * BLOCK + 3, 2 * BLOCK, 0.25)])
        );
        let independent = SparsePlan::compile(&[&empty, &more], x.len(), false).unwrap();
        assert!(new.solver_changes(&independent.matrix(), 2).is_none());
        assert_eq!(Indices::Wide(vec![0, 0, 3, 3, 9]).row_of(3), 3);
    }

    #[test]
    fn compare_solver_precision_and_reject_nonfinite_values() {
        let x = Affine::consecutive(0, 0, 2).unwrap();
        let a = x.with_coefficient(0, 0, Integer(1 << 90)).unwrap();
        let b = a.with_coefficient(0, 0, Integer((1 << 90) + 1)).unwrap();
        let plan = SparsePlan::compile(&[&a], 2, false).unwrap();
        let before = plan.matrix();
        let rounded = plan.refresh(&[&b]).unwrap().unwrap().matrix();
        assert_eq!(rounded.solver_changes(&before, 0), Some(vec![]));
        assert_ne!(before.data.at(0), rounded.data.at(0));
        let bad = a.with_coefficient(1, 0, Real(f64::INFINITY)).unwrap();
        let new = plan.refresh(&[&bad]).unwrap().unwrap().matrix();
        assert!(new.solver_changes(&before, 10).is_none());
    }
}
