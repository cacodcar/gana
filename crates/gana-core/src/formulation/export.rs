//! Exact adapter fields for an accepted revision. The declaration matrix
//! includes every row, even those removed from the actual solver transfer.

use super::*;

impl Formulation {
    /// Replace an objective with the same declared support. A column entering
    /// or leaving the objective may change the solver order and needs a new
    /// projection. Coefficient and offset edits share the row and domain data.
    pub fn with_goal(&self, costs: Vec<(usize, Number)>, offset: Number) -> Option<Self> {
        let prior = &self.data;
        if prior.objective.len() != costs.len() || finite(offset).is_err() {
            return None;
        }
        let old = prior.objective.iter().map(|t| t.0);
        let new = costs.iter().map(|t| t.0);
        if !old.clone().eq(new.clone()) && old.collect::<BTreeSet<_>>() != new.collect() {
            return None;
        }
        if costs.iter().any(|&(_, value)| finite(value).is_err()) {
            return None;
        }
        let data = Data {
            bounds: prior.bounds.clone(),
            effective: prior.effective.clone(),
            kinds: prior.kinds.clone(),
            nonnegative: prior.nonnegative.clone(),
            senses: prior.senses.clone(),
            objective: costs,
            offset,
            sense: prior.sense,
        };
        Some(Self {
            matrix: self.matrix.clone(),
            projection: self.projection.clone(),
            data: Arc::new(data),
        })
    }

    /// A retained permutation alone does not imply an unchanged objective.
    pub fn shares_layout(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.data, &other.data)
            && std::ptr::eq(self.projection.columns(), other.projection.columns())
    }

    /// Give a reader ownership of the immutable CSR without copying its blocks.
    pub fn shared_matrix(&self) -> Arc<PackedSparse> {
        self.matrix.clone()
    }

    /// A deterministic program still exposes one empty F row per declaration.
    pub fn empty_parameters(&self) -> PackedSparse {
        let mut builder = crate::sparse::CsrBuilder::new(false);
        for _ in 0..self.matrix.rhs.len() {
            builder.append(Vec::new());
        }
        builder.finish(0, self.matrix.rhs.clone())
    }

    pub(crate) fn effective_limits(&self) -> Option<(&[f64], &[f64])> {
        self.data
            .effective
            .as_ref()
            .map(|v| (v.0.as_slice(), v.1.as_slice()))
    }

    pub(crate) fn edited_limits(&self) -> impl Iterator<Item = (usize, f64, f64)> + '_ {
        self.data.bounds.iter().map(|(&i, &(lo, hi))| {
            (
                i,
                lo.unwrap_or(f64::NEG_INFINITY),
                hi.unwrap_or(f64::INFINITY),
            )
        })
    }

    pub fn domains(&self) -> (&[u8], &[u8]) {
        (&self.data.kinds, &self.data.nonnegative)
    }

    pub fn objective(&self) -> (&[(usize, Number)], Number) {
        (&self.data.objective, self.data.offset)
    }

    /// Exact costs in declaration order, including zeros for omitted columns.
    pub fn cost_vector(&self) -> Vec<Number> {
        let mut values = vec![Number::Integer(0); self.matrix.columns];
        for &(j, value) in &self.data.objective {
            values[j] = value;
        }
        values
    }

    pub fn declared_senses(&self) -> &[u8] {
        &self.data.senses
    }

    /// Solver labels retain the declaration IDs, with zero for omitted columns.
    pub fn prefixes(&self) -> Vec<u8> {
        let mut labels = vec![0; self.matrix.columns];
        for &column in &self.projection.columns().ids {
            let i = column as usize;
            labels[i] = if self.data.kinds[i] == b'B' {
                b'X'
            } else {
                b'V'
            };
        }
        labels
    }

    pub fn selected_senses(&self) -> std::borrow::Cow<'_, [u8]> {
        match self.projection.rows() {
            None => self.data.senses.as_ref().into(),
            Some(ids) => ids
                .iter()
                .map(|&id| self.data.senses[id])
                .collect::<Vec<_>>()
                .into(),
        }
    }
}

impl PackedSparse {
    /// Drop explicit zeros for a requested sparse view. A previous filtered
    /// view can lend its indices when every nonzero remains in the same slot.
    pub fn without_zeros(&self, previous: Option<&Self>) -> Self {
        if let Some(filtered) = previous.and_then(|old| self.refilter(old)) {
            return filtered;
        }
        let mut builder = crate::sparse::CsrBuilder::new(true);
        for row in 0..self.rhs.len() {
            builder.append(self.active_entries(row).collect());
        }
        builder.finish(self.columns, self.rhs.clone())
    }

    fn active_entries(&self, row: usize) -> impl Iterator<Item = (usize, Number)> + '_ {
        (self.indptr.at(row)..self.indptr.at(row + 1))
            .map(|i| (self.indices.at(i), self.data.at(i)))
            .filter(|(_, a)| a.real() != 0.)
    }

    fn refilter(&self, old: &Self) -> Option<Self> {
        if self.columns != old.columns || !Arc::ptr_eq(&self.rhs, &old.rhs) {
            return None;
        }
        let mut next = old.clone();
        for row in 0..self.rhs.len() {
            let mut slots = old.indptr.at(row)..old.indptr.at(row + 1);
            for (j, value) in self.active_entries(row) {
                let slot = slots.next()?;
                if old.indices.at(slot) != j {
                    return None;
                }
                next.data.set(slot, value);
            }
            if !slots.is_empty() {
                return None;
            }
        }
        // The filtered view does not carry a solver's accepted edit history.
        next.history = Default::default();
        Some(next)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use Number::Integer as I;

    #[test]
    fn goal_edit_preserves_order_and_skips_every_retained_row() {
        let x = Affine::consecutive(0, 0, 2).unwrap();
        let plan = crate::SparsePlan::compile(&[&x], 3, false).unwrap();
        let base = Formulation::from_export(
            plan.matrix(),
            (b"ICC", &[1; 3], b"VV\0"),
            None,
            b"<=",
            vec![(0, I(4)), (1, I(2))],
            I(1),
            None,
        )
        .unwrap();
        let next = base.with_goal(vec![(1, I(3)), (0, I(4))], I(-2)).unwrap();
        assert!(Arc::ptr_eq(&base.data.senses, &next.data.senses));
        assert!(Arc::ptr_eq(&base.matrix, &next.matrix));
        assert!(std::ptr::eq(
            base.projection.columns(),
            next.projection.columns()
        ));
        assert!(!base.shares_layout(&next));
        assert_eq!(base.inputs().unwrap().cost, [2., 4.]);
        let edits = base.changes(&next).unwrap().unwrap();
        assert_eq!(edits.cost_columns, [0]);
        assert_eq!(edits.costs, [3., 4.]);
        assert_eq!(edits.offset, Some(-2.));
        assert!(base.with_goal(vec![(1, I(2))], I(3)).is_none());
        assert!(base.with_goal(vec![(1, I(3)), (2, I(4))], I(3)).is_none());
        assert!(base
            .with_goal(vec![(1, I(1)), (0, Number::Real(f64::NAN))], I(3))
            .is_none());
    }

    #[test]
    fn zero_filter_keeps_exact_edits_and_refuses_reordered_columns() {
        let x = Affine::consecutive(0, 0, 2).unwrap();
        let plan = crate::SparsePlan::compile(&[&x], 2, false).unwrap();
        let initial = plan.matrix().without_zeros(None);
        let altered = x.with_coefficient(1, 0, I(0)).unwrap();
        let update = plan.refresh(&[&altered]).unwrap().unwrap();
        let filtered = update.matrix().without_zeros(Some(&initial));
        assert_eq!(filtered.indptr.iter().collect::<Vec<_>>(), [0, 1, 1]);
        let changed = altered.with_coefficient(0, 0, I((1 << 114) + 3)).unwrap();
        let next = update
            .refresh(&[&changed])
            .unwrap()
            .unwrap()
            .matrix()
            .without_zeros(Some(&filtered));
        assert!(Arc::ptr_eq(&filtered.indices, &next.indices));
        assert_eq!(filtered.data.at(0), I(1));
        assert_eq!(next.data.at(0), I((1 << 114) + 3));
        let restored = plan.matrix().without_zeros(Some(&next));
        assert_eq!(restored.indices.iter().collect::<Vec<_>>(), [0, 1]);
    }

    #[test]
    fn sparse_read_retains_all_rows_and_refresh_rechecks_effective_lower_limits() {
        let x = Affine::consecutive(0, 0, 3).unwrap();
        let bounds = x
            .combine(&Affine::constants(vec![I(-1)]), (&[0], &[]), "mul")
            .unwrap();
        let plan = crate::SparsePlan::compile(&[&bounds], 4, false).unwrap();
        let f = Formulation::from_export(
            plan.matrix(),
            (b"IBCI", &[0; 4], b"VVV\0"),
            Some(vec![2]),
            b"=",
            vec![(0, I(2))],
            I(-7),
            Some((vec![0., -1., 0., 0.], vec![4.; 4])),
        )
        .unwrap();
        let empty = f.empty_parameters();
        assert_eq!(empty.columns, 0);
        assert_eq!(empty.indptr.iter().collect::<Vec<_>>(), [0; 4]);
        assert!(Arc::ptr_eq(&empty.rhs, &f.matrix().rhs));
        assert_eq!(f.declared_senses(), b"<<=");
        assert_eq!(f.selected_senses().as_ref(), b"=");
        assert_eq!(f.prefixes(), b"VXV\0");
        assert_eq!(f.domains(), (b"IBCI".as_slice(), [0; 4].as_slice()));
        assert_eq!(f.cost_vector(), [I(2), I(0), I(0), I(0)]);
        assert_eq!(f.objective(), ([(0, I(2))].as_slice(), I(-7)));
        assert!(Arc::ptr_eq(&f.shared_matrix(), &plan.matrix()));
        let edit = bounds.with_coefficient(2, 0, I(-3)).unwrap();
        let update = plan.refresh(&[&edit]).unwrap().unwrap();
        let next = f.refresh(update.matrix(), &[2].into()).unwrap();
        assert!(f.shares_layout(&next));
        assert_eq!(f.changes(&next).unwrap().unwrap().matrix, [(0, 1, -3.)]);
        let changed = edit.with_coefficient(0, 0, I(-2)).unwrap();
        let rebuilt = next
            .refresh(
                update.refresh(&[&changed]).unwrap().unwrap().matrix(),
                &[0].into(),
            )
            .unwrap();
        assert!(!f.shares_layout(&rebuilt));
        assert_eq!(rebuilt.selected_senses().as_ref(), b"<=");
        assert_eq!(rebuilt.session().rows(), Some([0, 2].as_slice()));
    }
}
