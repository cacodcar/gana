//! Compact solver buffers, independent of the public detached CSR vectors.

use crate::{Number, NumberBuffer};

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
#[derive(Debug, Default)]
pub struct PackedNumbers {
    blocks: Vec<NumberBuffer>,
    len: usize,
}

impl PackedNumbers {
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

    pub fn at(&self, n: usize) -> Number {
        self.blocks[n / BLOCK].at(n % BLOCK)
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

    pub(crate) fn reserved_bytes(&self) -> usize {
        self.blocks.capacity() * size_of::<NumberBuffer>()
            + self
                .blocks
                .iter()
                .map(NumberBuffer::reserved_bytes)
                .sum::<usize>()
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
