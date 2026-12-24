//! A session identifies the revision and permutation accepted by one solver.

use crate::{AlgebraError, Formulation, PackedSparse, SolverColumns};
use std::sync::Arc;

pub(crate) const MAX_CHANGES: usize = 256;
type Changes = Vec<(usize, i32, f64)>;

struct Order {
    columns: SolverColumns,
    rows: Option<Vec<usize>>,
    positions: Vec<usize>,
}

#[derive(Clone)]
pub struct SolverSession {
    accepted: Arc<PackedSparse>,
    order: Arc<Order>,
}

impl SolverSession {
    /// Capture the actual transfer. An unfiltered matrix uses identity row IDs.
    pub fn capture(
        accepted: Arc<PackedSparse>,
        columns: SolverColumns,
        rows: Option<Vec<usize>>,
    ) -> Result<Self, AlgebraError> {
        if columns.width() != accepted.columns {
            return Err(AlgebraError::Shape);
        }
        let mut positions = Vec::new();
        if let Some(retained) = &rows {
            positions.resize(accepted.rhs.len(), usize::MAX);
            for (i, &row) in retained.iter().enumerate() {
                let slot = positions.get_mut(row).ok_or(AlgebraError::Index)?;
                if *slot != usize::MAX {
                    return Err(AlgebraError::Index);
                }
                *slot = i;
            }
        }
        Ok(Self {
            accepted,
            order: Arc::new(Order {
                columns,
                rows,
                positions,
            }),
        })
    }

    pub fn columns(&self) -> &SolverColumns {
        &self.order.columns
    }

    pub fn rows(&self) -> Option<&[usize]> {
        self.order.rows.as_deref()
    }

    /// Stage the new revision. Keep it only if the entire transfer succeeds.
    pub fn update(&self, next: &Formulation) -> Option<(Self, Changes)> {
        let target = next.session();
        if !Arc::ptr_eq(&self.order, &target.order) {
            return None;
        }
        self.stage(target.accepted)
    }

    /// External adapters check domains, retained rows and costs separately.
    pub fn stage(&self, matrix: Arc<PackedSparse>) -> Option<(Self, Changes)> {
        let changes = matrix.solver_changes(&self.accepted, MAX_CHANGES)?;
        let mut mapped = Vec::with_capacity(changes.len());
        for (row, column, value) in changes {
            let position = if self.order.rows.is_some() {
                *self.order.positions.get(row)?
            } else {
                row
            };
            if position == usize::MAX {
                return None;
            }
            mapped.push((position, self.columns().position(column).ok()?, value));
        }
        Some((self.with_matrix(matrix), mapped))
    }

    pub(crate) fn with_matrix(&self, accepted: Arc<PackedSparse>) -> Self {
        Self {
            accepted,
            order: self.order.clone(),
        }
    }

    /// Preserve omitted declarations as missing values, including interior gaps.
    pub fn recover(&self, primal: &[f64]) -> Result<Vec<Option<f64>>, AlgebraError> {
        if primal.len() != self.columns().ids.len() {
            return Err(AlgebraError::Shape);
        }
        let mut values = vec![None; self.accepted.columns];
        for (&id, &value) in self.columns().ids.iter().zip(primal) {
            values[id as usize] = Some(value);
        }
        Ok(values)
    }
}
