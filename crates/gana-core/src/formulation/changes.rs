//! Net edits relative to the exact immutable revision accepted by a solver.
use super::*;

/// The adapter acknowledges the new revision only after every call succeeded.
#[derive(Debug, Default)]
pub struct SolverChanges {
    pub matrix: Vec<(usize, i32, f64)>,
    pub bound_columns: Vec<i32>,
    pub lower: Vec<f64>,
    pub upper: Vec<f64>,
    pub cost_columns: Vec<i32>,
    pub costs: Vec<f64>,
    pub offset: Option<f64>,
}

impl Formulation {
    fn compatible(&self, other: &Self) -> bool {
        let a = &self.data;
        let b = &other.data;
        a.sense == b.sense
            && a.senses == b.senses
            && a.kinds == b.kinds
            && a.nonnegative == b.nonnegative
            && (std::ptr::eq(self.projection.columns(), other.projection.columns())
                || (self.projection.rows() == other.projection.rows()
                    && self.projection.columns().ids == other.projection.columns().ids))
    }

    /// Changed RHS storage, row IDs, column order or expired edit history
    /// request a full load. A changed cost or effective bound needs no CSR copy.
    pub fn changes(&self, next: &Self) -> Result<Option<SolverChanges>, AlgebraError> {
        // A coefficient edit can preserve both metadata and solver order.
        // Their immutable identities prove compatibility without a row scan.
        let shared = self.shares_layout(next);
        if !shared && !self.compatible(next) {
            return Ok(None);
        }
        let Some((_, matrix)) = self.projection.stage(next.matrix.clone()) else {
            return Ok(None);
        };
        let mut edits = SolverChanges {
            matrix,
            ..SolverChanges::default()
        };
        if shared {
            return Ok(Some(edits));
        }
        if self.data.objective != next.data.objective {
            edits.set_costs(self, next)?;
        }
        if self.data.offset.real() != next.data.offset.real() {
            edits.offset = Some(next.data.offset.real());
        }
        if self.data.bounds != next.data.bounds || self.data.effective != next.data.effective {
            edits.set_bounds(self, next)?;
        }
        Ok(Some(edits))
    }
}

impl SolverChanges {
    fn set_costs(&mut self, before: &Formulation, next: &Formulation) -> Result<(), AlgebraError> {
        let cost = |f: &Formulation| {
            f.projection
                .columns()
                .costs(f.data.objective.iter().map(|&(i, v)| (i, v.real())))
        };
        let previous = cost(before)?;
        let proposed = cost(next)?;
        for (i, (&a, &b)) in previous.iter().zip(&proposed).enumerate() {
            if a != b {
                self.cost_columns.push(i as i32);
            }
        }
        self.costs = proposed;
        Ok(())
    }

    fn set_bounds(
        &mut self,
        previous: &Formulation,
        next: &Formulation,
    ) -> Result<(), AlgebraError> {
        let (lo, hi) = previous.solver_bounds()?;
        let (lower, upper) = next.solver_bounds()?;
        for i in 0..lower.len() {
            if lo[i] != lower[i] || hi[i] != upper[i] {
                self.bound_columns.push(i as i32);
                self.lower.push(lower[i]);
                self.upper.push(upper[i]);
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Number::Integer as I;

    #[test]
    fn stage_costs_and_effective_bounds_in_accepted_order() {
        let batch = Affine::constants(vec![I(3)]);
        let matrix =
            Arc::new(PackedSparse::compile_filtered(&[&batch], 3, None, I(1), None, true).unwrap());
        let revision = |cost, upper, domains: &[u8]| {
            Formulation::from_export(
                matrix.clone(),
                (b"ICC", &[0; 3], domains),
                None,
                b"<",
                vec![(0, I(cost)), (2, I(2))],
                I(cost + 3),
                Some((vec![0.; 3], vec![upper, 8., 9.])),
            )
            .unwrap()
        };
        let first = revision(4, 7., b"I\0V");
        let next = revision(6, 2., b"I\0V");
        let batch = first.changes(&next).unwrap().unwrap();
        assert_eq!(batch.cost_columns, [1]);
        assert_eq!(batch.costs, [2., 6.]);
        assert_eq!(batch.bound_columns, [1]);
        assert_eq!(batch.upper, [2.]);
        assert_eq!(batch.offset, Some(9.));
        assert_eq!(first.inputs().unwrap().upper, [9., 7.]);
        assert!(first
            .changes(&first)
            .unwrap()
            .unwrap()
            .cost_columns
            .is_empty());
        assert!(first.changes(&revision(6, 2., b"IVV")).unwrap().is_none());
        assert_eq!(next.changes(&first).unwrap().unwrap().lower, [0.]);
    }
}
