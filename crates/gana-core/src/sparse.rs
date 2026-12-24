//! Checked compressed rows compiled directly from immutable affine batches.

use crate::{Affine, AlgebraError, Indices, Number, NumberBuffer, PackedNumbers};
use std::sync::Arc;

/// Per-batch, per-owner optional columns indexed by captured member identity.
pub type ColumnMaps = Vec<Vec<Option<Vec<usize>>>>;

/// Own sparse numeric buffers; no Python members or model references are retained.
#[derive(Debug)]
pub struct Sparse {
    pub columns: usize,
    pub indptr: Vec<usize>,
    pub indices: Vec<usize>,
    pub data: Vec<Number>,
    pub rhs: Vec<Number>,
}

impl Sparse {
    /// Accumulate duplicate columns in occurrence order, retaining explicit zeros.
    pub fn compile(batches: &[&Affine], columns: usize) -> Result<Self, AlgebraError> {
        Self::compile_for(batches, columns, None, Number::Integer(1))
    }

    /// Compile one symbol space without materializing or copying affine rows.
    pub fn compile_for(
        batches: &[&Affine],
        columns: usize,
        owners: Option<&[Vec<bool>]>,
        factor: Number,
    ) -> Result<Self, AlgebraError> {
        Self::compile_mapped(batches, columns, owners, factor, None)
    }

    /// Resolve anonymous columns at export without rewriting shared batches.
    pub fn compile_mapped(
        batches: &[&Affine],
        columns: usize,
        owners: Option<&[Vec<bool>]>,
        factor: Number,
        mappings: Option<&ColumnMaps>,
    ) -> Result<Self, AlgebraError> {
        let mut result = Self {
            columns,
            indptr: vec![0],
            indices: vec![],
            data: vec![],
            rhs: vec![],
        };
        compile_rows(
            batches,
            columns,
            owners,
            factor,
            mappings,
            |entries, rhs| {
                for (column, value) in entries {
                    result.indices.push(column);
                    result.data.push(value);
                }
                result.indptr.push(result.data.len());
                result.rhs.push(rhs);
            },
        )?;
        Ok(result)
    }

    /// Count allocated vector capacity, excluding the struct and allocator overhead.
    pub fn reserved_bytes(&self) -> usize {
        (self.indptr.capacity() + self.indices.capacity()) * size_of::<usize>()
            + (self.data.capacity() + self.rhs.capacity()) * size_of::<Number>()
    }
}

/// Native solver CSR. Both numeric streams are packed as rows arrive.
#[derive(Clone, Debug)]
pub struct PackedSparse {
    pub columns: usize,
    pub indptr: Arc<Indices>,
    pub indices: Arc<Indices>,
    pub data: PackedNumbers<Arc<NumberBuffer>>,
    pub rhs: Arc<PackedNumbers>,
    pub(crate) history: crate::sparse_plan::History,
}

/// Append one accumulated row at a time and share the RHS across projections.
pub(crate) struct CsrBuilder {
    indptr: Indices,
    indices: Indices,
    data: PackedNumbers,
    omit_zeros: bool,
}

impl CsrBuilder {
    pub(crate) fn new(omit_zeros: bool) -> Self {
        Self {
            indptr: Indices::zeros(1),
            indices: Indices::zeros(0),
            data: PackedNumbers::default(),
            omit_zeros,
        }
    }

    pub(crate) fn append(&mut self, entries: Vec<(usize, Number)>) {
        for (column, value) in entries {
            if self.omit_zeros && value.real() == 0.0 {
                continue;
            }
            self.indices.push(column);
            self.data.push(value);
        }
        self.indptr.push(self.data.len());
    }

    pub(crate) fn finish(mut self, columns: usize, rhs: Arc<PackedNumbers>) -> PackedSparse {
        self.indices.compact();
        self.indptr.compact();
        PackedSparse {
            columns,
            indptr: Arc::new(self.indptr),
            indices: Arc::new(self.indices),
            history: Default::default(),
            data: self.data.share(),
            rhs,
        }
    }
}

impl PackedSparse {
    /// Use the same projection and checked arithmetic as the detached Rust CSR.
    pub fn compile_mapped(
        batches: &[&Affine],
        columns: usize,
        owners: Option<&[Vec<bool>]>,
        factor: Number,
        mappings: Option<&ColumnMaps>,
    ) -> Result<Self, AlgebraError> {
        Self::compile_filtered(batches, columns, owners, factor, mappings, false)
    }

    /// Drop only exact zeros after all contributions to a column are accumulated.
    pub fn compile_filtered(
        batches: &[&Affine],
        columns: usize,
        owners: Option<&[Vec<bool>]>,
        factor: Number,
        mappings: Option<&ColumnMaps>,
        omit_zeros: bool,
    ) -> Result<Self, AlgebraError> {
        let mut builder = CsrBuilder::new(omit_zeros);
        let mut offsets = PackedNumbers::default();
        compile_rows(
            batches,
            columns,
            owners,
            factor,
            mappings,
            |entries, rhs| {
                builder.append(entries);
                offsets.push(rhs);
            },
        )?;
        Ok(builder.finish(columns, Arc::new(offsets)))
    }

    /// Find the sole column with coefficient -1 when the RHS is zero.
    /// Compilation has already combined repeated columns in occurrence order.
    pub fn nonnegativity_column(&self, row: usize) -> Option<usize> {
        if row >= self.rhs.len() || self.rhs.at(row).real() != 0.0 {
            return None;
        }
        let mut terms = (self.indptr.at(row)..self.indptr.at(row + 1))
            .filter(|&i| self.data.at(i).real() != 0.0);
        let first = terms.next()?;
        if self.data.at(first).real() != -1.0 || terms.next().is_some() {
            return None;
        }
        Some(self.indices.at(first))
    }

    /// Vector capacities, including the numeric block headers.
    pub fn reserved_bytes(&self) -> usize {
        self.indices.reserved_bytes()
            + self.indptr.reserved_bytes()
            + self.data.reserved_bytes()
            + self.rhs.reserved_bytes()
    }
}

/// Keep validation and encounter order identical for packed and detached output.
fn compile_rows(
    batches: &[&Affine],
    columns: usize,
    owners: Option<&[Vec<bool>]>,
    factor: Number,
    mappings: Option<&ColumnMaps>,
    mut emit: impl FnMut(Vec<(usize, Number)>, Number),
) -> Result<(), AlgebraError> {
    if owners.is_some_and(|masks| masks.len() != batches.len()) {
        return Err(AlgebraError::Shape);
    }
    if mappings.is_some_and(|maps| maps.len() != batches.len()) {
        return Err(AlgebraError::Shape);
    }
    for (index, batch) in batches.iter().enumerate() {
        let mask = owners.map(|masks| masks[index].as_slice());
        let mapping = mappings.map(|maps| maps[index].as_slice());
        for row in batch.values() {
            let entries = row.matrix_mapped(mask, factor, mapping)?;
            if entries.iter().any(|(column, _)| *column >= columns) {
                return Err(AlgebraError::Index);
            }
            emit(entries, row.offset.multiply(Number::Integer(-1))?);
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Row, Term};

    #[test]
    /// Deferred columns follow owner/member identity, not provisional numbers.
    fn late_columns_preserve_repeated_terms_and_selection() {
        let source = Affine::variables(vec![(0, 0), (1, 1)]);
        let mixed = source.combine(&source, (&[0], &[1]), "sub").unwrap();
        let selected = mixed.take(vec![1, 0, 1]).unwrap();
        let maps = vec![vec![None, Some(vec![3, 2])]];
        let mask = vec![vec![false, true]];
        let result = Sparse::compile_mapped(
            &[&selected],
            4,
            Some(&mask),
            Number::Integer(-1),
            Some(&maps),
        )
        .unwrap();
        assert_eq!(result.indices, vec![2, 3, 2]);
        assert_eq!(result.data, vec![Number::Integer(1); 3]);
        assert_eq!(result.indptr, vec![0, 1, 2, 3]);
        // The shared source still contains its construction-time columns.
        assert_eq!(source.matrix(1).unwrap(), vec![(1, Number::Integer(1))]);
        let collision = vec![vec![Some(vec![2, 3]), Some(vec![2, 3])]];
        let cancelled =
            Sparse::compile_mapped(&[&mixed], 4, None, Number::Integer(1), Some(&collision))
                .unwrap();
        assert_eq!(cancelled.indices, vec![2, 3]);
        assert_eq!(cancelled.data, vec![Number::Integer(0); 2]);
    }

    #[test]
    /// Malformed late maps fail at batch, owner, member and column boundaries.
    fn late_columns_validate_every_mapping_dimension() {
        let source = Affine::variables(vec![(1, 0)]);
        let factor = Number::Integer(1);
        assert_eq!(
            Sparse::compile_mapped(&[&source], 2, None, factor, Some(&vec![])).unwrap_err(),
            AlgebraError::Shape,
        );
        for maps in [
            vec![vec![]],
            vec![vec![Some(vec![0])]],
            vec![vec![Some(vec![0, 2])]],
        ] {
            assert_eq!(
                Sparse::compile_mapped(&[&source], 2, None, factor, Some(&maps)).unwrap_err(),
                AlgebraError::Index,
            );
        }
        // A projected-out owner cannot use or overflow a late column.
        let ignored = Sparse::compile_mapped(
            &[&source],
            0,
            Some(&[vec![false]]),
            factor,
            Some(&vec![vec![]]),
        )
        .unwrap();
        assert!(ignored.data.is_empty());
    }

    #[test]
    /// Independent column spaces are projected before accumulation and negation.
    fn owner_projection_preserves_theta_signs_and_checks_masks() {
        let variables = Affine::variables(vec![(0, 0), (1, 1)]);
        let thetas = Affine::variables(vec![(0, 0), (1, 1)]);
        let mixed = variables.combine(&thetas, (&[0], &[1]), "sub").unwrap();
        let masks = vec![vec![false, true]];
        let rhs = Sparse::compile_for(&[&mixed], 2, Some(&masks), Number::Integer(-1)).unwrap();
        assert_eq!(rhs.indices, vec![0, 1]);
        assert_eq!(rhs.data, vec![Number::Integer(1); 2]);
        assert_eq!(rhs.indptr, vec![0, 1, 2]);
        assert_eq!(
            Sparse::compile_for(&[&mixed], 2, Some(&[]), Number::Integer(1)).unwrap_err(),
            AlgebraError::Shape
        );
        assert_eq!(
            mixed.matrix_for(0, Some(&[true]), Number::Integer(1)),
            Err(AlgebraError::Index)
        );
    }

    #[test]
    /// Theta-left normalization preserves right-before-left occurrence order.
    fn reversed_subtraction_and_projection_overflow() {
        let a = row(0, &[3], 0);
        let b = row(0, &[5], 2);
        let mixed = a.combine(&b, (&[0], &[1]), "rsub").unwrap();
        assert_eq!(mixed.row(0).unwrap().terms[0].owner, 1);
        assert_eq!(
            mixed.row(0).unwrap().terms[0].coefficient,
            Number::Integer(-5)
        );
        assert_eq!(mixed.matrix(0).unwrap(), vec![(0, Number::Integer(-2))]);
        assert_eq!(mixed.row(0).unwrap().offset, Number::Integer(-2));
        let minimum = row(0, &[i128::MIN], 0);
        assert_eq!(
            minimum.matrix_for(0, Some(&[true]), Number::Integer(-1)),
            Err(AlgebraError::Overflow)
        );
        assert!(minimum
            .matrix_for(0, Some(&[false]), Number::Integer(-1))
            .unwrap()
            .is_empty());
    }

    /// Construct a row with repeated column occurrences and an exact offset.
    fn row(column: usize, values: &[i128], offset: i128) -> Affine {
        Affine::new(vec![Row {
            terms: values
                .iter()
                .map(|value| Term {
                    owner: 0,
                    member: 0,
                    column,
                    coefficient: Number::Integer(*value),
                })
                .collect(),
            offset: Number::Integer(offset),
        }])
    }

    #[test]
    fn nonnegativity_uses_the_accumulated_row_without_removing_stored_zeros() {
        let x = row(2, &[-1], 0);
        let zero = row(1, &[3, -3], 0);
        let mixed = zero.combine(&x, (&[0], &[1]), "add").unwrap();
        let shifted = row(2, &[-1], 1);
        let other = row(1, &[1], 0);
        let pair = x.combine(&other, (&[0], &[1]), "add").unwrap();
        let csr = PackedSparse::compile_mapped(
            &[&mixed, &zero, &shifted, &other, &pair],
            3,
            None,
            Number::Integer(1),
            None,
        )
        .unwrap();
        assert_eq!(csr.nonnegativity_column(0), Some(2));
        for i in 1..=5 {
            assert_eq!(csr.nonnegativity_column(i), None);
        }
        assert_eq!(csr.indptr.at(1), 2);
        assert_eq!(csr.data.at(0).real(), 0.0);
    }

    #[test]
    fn compile_preserves_batch_order_cancellation_and_exact_integers() {
        let first = row(2, &[3, -3], -5);
        let second = row(0, &[1 << 60, 1], 7);
        let result = Sparse::compile(&[&first, &second], 4).unwrap();
        assert_eq!(result.indptr, vec![0, 1, 2]);
        assert_eq!(result.indices, vec![2, 0]);
        assert_eq!(
            result.data,
            vec![Number::Integer(0), Number::Integer((1 << 60) + 1)]
        );
        assert_eq!(result.rhs, vec![Number::Integer(5), Number::Integer(-7)]);
        assert!(result.reserved_bytes() > 0);
    }

    #[test]
    fn empty_and_constant_rows_preserve_shape() {
        let empty = Sparse::compile(&[], 9).unwrap();
        assert_eq!(empty.indptr, vec![0]);
        assert_eq!(empty.columns, 9);
        let constants = Affine::constants(vec![Number::Integer(4)]);
        let result = Sparse::compile(&[&constants], 0).unwrap();
        assert_eq!(result.indptr, vec![0, 0]);
        assert_eq!(result.rhs, vec![Number::Integer(-4)]);
    }

    #[test]
    fn invalid_columns_and_overflow_fail_without_partial_export() {
        assert_eq!(
            Sparse::compile(&[&row(3, &[1], 0)], 3).unwrap_err(),
            AlgebraError::Index
        );
        assert_eq!(
            Sparse::compile(&[&row(0, &[i128::MAX, 1], 0)], 1).unwrap_err(),
            AlgebraError::Overflow
        );
        assert_eq!(
            Sparse::compile(&[&row(0, &[1], i128::MIN)], 1).unwrap_err(),
            AlgebraError::Overflow
        );
    }
}
