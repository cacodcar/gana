//! Retain source IDs through bound transfers, elimination and recovery.
//! Rebuild the sparse matrix only when a substitution changes its columns.

use super::*;
use crate::sparse::CsrBuilder;
use crate::{restore, Elimination, Equation, Equations, Inverse, PackedNumbers, Pivot, Reduction};

type Propose<'a> = dyn FnMut(usize, &crate::Auxiliary) -> Option<Vec<f64>> + 'a;

pub struct ReducedFormulation {
    pub formulation: Formulation,
    pub reasons: Vec<u8>,
    pub retained: Vec<usize>,
    pub source_rows: Vec<usize>,
    pub report: Option<Elimination>,
    revision: Arc<Data>,
    width: usize,
    inverses: Vec<Inverse>,
}

impl ReducedFormulation {
    /// A solver vector belongs to the specific projection that produced it.
    pub fn recover(
        &self,
        solved: &Formulation,
        primal: &[f64],
    ) -> Result<Vec<Option<f64>>, AlgebraError> {
        if !Arc::ptr_eq(&self.revision, &solved.data)
            || !Arc::ptr_eq(&self.formulation.matrix, &solved.matrix)
        {
            return Err(AlgebraError::Index);
        }
        let ordered = solved.session().recover(primal)?;
        if self.inverses.is_empty() {
            return Ok(ordered);
        }
        let retained = ordered
            .into_iter()
            .map(|v| v.map(Number::Real).ok_or(AlgebraError::Index))
            .collect::<Result<Vec<_>, _>>()?;
        Ok(restore(self.width, &retained, &self.inverses, true)?
            .into_iter()
            .map(|v| Some(v.real()))
            .collect())
    }
}

impl Formulation {
    fn domain_flags(&self) -> Vec<u8> {
        crate::derived::domain_flags(&self.data.kinds, &self.data.nonnegative)
    }

    /// A contradictory row remains visible to the optimizer.
    pub fn reduction(&self) -> Result<Reduction, AlgebraError> {
        let data = &self.data;
        let flags = self.domain_flags();
        let mut output = Reduction::new(&flags, self.matrix.rhs.len());
        if let Some(bounds) = &data.effective {
            if bounds.0.len() != flags.len() || bounds.1.len() != flags.len() {
                return Err(AlgebraError::Shape);
            }
            for j in 0..flags.len() {
                output.lower[j] = output.lower[j].max(bounds.0[j]);
                output.upper[j] = output.upper[j].min(bounds.1[j]);
            }
        }
        for (&j, &(lo, hi)) in data.bounds.iter() {
            output.lower[j] = lo.unwrap_or(output.lower[j]);
            output.upper[j] = hi.unwrap_or(output.upper[j]).min(output.upper[j]);
        }
        output.classify_all(&self.matrix, &data.senses, &flags);
        Ok(output)
    }

    /// Extract in declared column order before applying a solver permutation.
    fn equation(&self, i: usize) -> Equation {
        let m = &self.matrix;
        let terms = (m.indptr.at(i)..m.indptr.at(i + 1))
            .filter_map(|k| {
                let a = m.data.at(k);
                (a.real() != 0.).then(|| (m.indices.at(k), a))
            })
            .collect();
        (terms, m.rhs.at(i))
    }

    /// Publish only certified survivors to adapters which need labeled rows.
    /// Keep the original column IDs until the new registry has been built.
    pub fn surviving_rows(
        &self,
        scan: &Reduction,
        plan: &mut Elimination,
    ) -> Result<Equations, AlgebraError> {
        if scan.reasons.len() != self.matrix.rhs.len() {
            return Err(AlgebraError::Shape);
        }
        let mut rows = Equations::new();
        for (i, &reason) in scan.reasons.iter().enumerate() {
            if reason == 0 && !plan.removed.contains_key(&i) {
                let row = plan.changed.remove(&i).unwrap_or_else(|| self.equation(i));
                rows.insert(i, row);
            }
        }
        Ok(rows)
    }

    /// Use the same elimination kernel for a packed model and its Python wrapper.
    /// The budget bounds auxiliary storage. A declined proof leaves the input intact.
    pub fn elimination_plan(&self, scan: &Reduction) -> Result<Option<Elimination>, AlgebraError> {
        let m = &self.matrix;
        if scan.reasons.len() != m.rhs.len()
            || scan.lower.len() != m.columns
            || scan.upper.len() != m.columns
        {
            return Err(AlgebraError::Shape);
        }
        if over_budget(m) {
            return Ok(None);
        }
        let mut rows = Equations::new();
        let mut eq = BTreeSet::new();
        for (i, &code) in scan.reasons.iter().enumerate() {
            if code == 0 {
                rows.insert(i, self.equation(i));
                if self.data.senses[i] == b'=' {
                    eq.insert(i);
                }
            }
        }
        Ok(crate::elimination::from_formulation(
            rows,
            (self.data.objective.clone(), self.data.offset),
            &eq,
            &self.domain_flags(),
            scan.lower.clone(),
            scan.upper.clone(),
        ))
    }

    pub fn crumple(&self) -> Result<ReducedFormulation, AlgebraError> {
        let scan = self.reduction()?;
        let report = self.elimination_plan(&scan)?;
        self.reduced(scan, report)
    }

    /// The adapter provides a candidate vector. It never decides which rows to remove.
    pub fn crumple_with(
        &self,
        mut solve: impl FnMut(&crate::Auxiliary) -> Option<Vec<f64>>,
    ) -> Result<ReducedFormulation, AlgebraError> {
        let scan = self.reduction()?;
        let report = self.crumple_plan_with(&scan, |_, problem| solve(problem))?;
        self.reduced(scan, report)
    }

    /// Share the standalone proof pipeline with frontends that already hold
    /// a bound scan and rebuild named declarations from the resulting edits.
    /// Only proposals travel through the callback. The proof uses exact rows.
    pub fn crumple_plan_with(
        &self,
        scan: &Reduction,
        mut solve: impl FnMut(usize, &crate::Auxiliary) -> Option<Vec<f64>>,
    ) -> Result<Option<Elimination>, AlgebraError> {
        let Some(mut plan) = self.elimination_plan(scan)? else {
            return Ok(None);
        };
        self.certify(scan, &mut plan, &mut solve);
        Ok(Some(plan))
    }

    fn certify(&self, scan: &Reduction, plan: &mut Elimination, solve: &mut Propose<'_>) {
        let ids = scan
            .reasons
            .iter()
            .enumerate()
            .filter(|(i, code)| **code == 0 && !plan.removed.contains_key(i))
            .map(|(i, _)| i)
            .collect::<Vec<_>>();
        if !crate::Auxiliary::within_budget(ids.len(), scan.lower.len()) {
            plan.skipped_auxiliary = true;
            return;
        }
        let rows: Equations = ids
            .iter()
            .map(|&i| {
                (
                    i,
                    plan.changed
                        .get(&i)
                        .cloned()
                        .unwrap_or_else(|| self.equation(i)),
                )
            })
            .collect();
        let eq: BTreeSet<_> = ids
            .iter()
            .copied()
            .filter(|&i| self.data.senses[i] == b'=')
            .collect();
        plan.certify_rows(
            rows,
            &eq,
            |rows, lo, hi, i| crate::Auxiliary::new(rows, &eq, lo, hi, i),
            solve,
        );
    }

    fn reduced(
        &self,
        mut scan: Reduction,
        report: Option<Elimination>,
    ) -> Result<ReducedFormulation, AlgebraError> {
        let mut data = (*self.data).clone();
        let mut inverses = vec![];
        let width = self.matrix.columns;
        let mut retained: Vec<_> = (0..width).collect();
        let mut matrix = self.matrix.clone();
        if let Some(plan) = &report {
            for (&row, &(code, _)) in &plan.removed {
                scan.reasons[row] = code;
            }
            scan.lower.clone_from(&plan.lower);
            scan.upper.clone_from(&plan.upper);
            if !plan.substitutions.is_empty() {
                inverses = inverse_rules(plan, &mut retained);
                matrix = self.compact(&mut data, &retained, &mut scan, plan)?;
            }
        }
        let source_rows: Vec<_> = scan
            .reasons
            .iter()
            .enumerate()
            .filter_map(|(i, &r)| (r == 0).then_some(i))
            .collect();
        let rows = if inverses.is_empty() {
            Some(source_rows.clone())
        } else {
            None
        };
        data.bounds = Arc::default();
        data.effective = Some(Arc::new((scan.lower, scan.upper)));
        let columns = SolverColumns::new(&data.kinds, &vec![1; matrix.columns])?;
        let projection = SolverSession::capture(matrix.clone(), columns, rows)?;
        let revision = Arc::new(data);
        let formulation = Formulation {
            matrix,
            projection,
            data: revision.clone(),
        };
        Ok(ReducedFormulation {
            formulation,
            reasons: scan.reasons,
            revision,
            width,
            inverses,
            retained,
            source_rows,
            report,
        })
    }

    fn compact(
        &self,
        data: &mut Data,
        retained: &[usize],
        scan: &mut Reduction,
        plan: &Elimination,
    ) -> Result<Arc<PackedSparse>, AlgebraError> {
        let mut positions = vec![None; self.matrix.columns];
        for (i, &j) in retained.iter().enumerate() {
            positions[j] = Some(i);
        }
        data.kinds = select(&data.kinds, retained).into();
        data.nonnegative = select(&data.nonnegative, retained).into();
        scan.lower = select(&scan.lower, retained);
        scan.upper = select(&scan.upper, retained);
        if let Some((terms, rhs)) = &plan.objective {
            data.objective.clone_from(terms);
            data.offset = rhs.multiply(Number::Integer(-1))?;
        }
        remap(&mut data.objective, &positions)?;
        let mut builder = CsrBuilder::new(true);
        let mut rhs = PackedNumbers::default();
        let mut senses = Vec::new();
        for (i, &reason) in scan.reasons.iter().enumerate() {
            if reason != 0 {
                continue;
            }
            let (mut terms, b) = plan
                .changed
                .get(&i)
                .cloned()
                .unwrap_or_else(|| self.equation(i));
            remap(&mut terms, &positions)?;
            builder.append(terms);
            rhs.push(b);
            senses.push(self.data.senses[i]);
        }
        data.senses = senses.into();
        Ok(Arc::new(builder.finish(retained.len(), Arc::new(rhs))))
    }
}

fn inverse_rules(plan: &Elimination, retained: &mut Vec<usize>) -> Vec<Inverse> {
    let mut gone = BTreeSet::new();
    let mut rules = Vec::with_capacity(plan.substitutions.len());
    for (j, (weights, offset)) in &plan.substitutions {
        gone.insert(*j);
        rules.push(Inverse::Pivot(Pivot {
            column: *j,
            weights: weights.clone(),
            offset: *offset,
        }));
    }
    retained.retain(|j| !gone.contains(j));
    rules
}

fn over_budget(m: &PackedSparse) -> bool {
    !Reduction::detailed(m.rhs.len(), m.columns, m.data.len())
}

fn select<T: Copy>(values: &[T], positions: &[usize]) -> Vec<T> {
    positions.iter().map(|&i| values[i]).collect()
}

fn remap(terms: &mut [(usize, Number)], positions: &[Option<usize>]) -> Result<(), AlgebraError> {
    for (j, _) in terms {
        *j = positions[*j].ok_or(AlgebraError::Index)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{DecisionDomain, Model, Sense};
    use Number::{Integer as I, Real as R};

    #[test]
    fn bound_transfer_keeps_integrality_offset_and_source_order() {
        let mut m = Model::default();
        let y = m
            .decision(
                1,
                DecisionDomain {
                    integer: true,
                    binary: false,
                    nonnegative: false,
                },
            )
            .unwrap();
        let x = m
            .decision(
                1,
                DecisionDomain {
                    integer: false,
                    binary: false,
                    nonnegative: true,
                },
            )
            .unwrap();
        let yv = y.values().unwrap();
        m.constraint(
            yv.with_offsets(vec![R(-3.7)]).unwrap(),
            &[&y],
            Sense::LessEqual,
        )
        .unwrap();
        m.set_bounds(&y, 0, Some(-4.), None).unwrap();
        m.objective(
            x.values().unwrap().with_offsets(vec![I(9)]).unwrap(),
            &[&x],
            ObjectiveSense::Maximize,
        )
        .unwrap();
        let first = m.compile().unwrap();
        let r = first.crumple().unwrap();
        let solver = r.formulation.inputs().unwrap();
        assert_eq!(r.reasons, [2]);
        assert!(solver.rows.value.is_empty());
        assert_eq!(solver.integer, [false, true]);
        assert_eq!(solver.lower, [0., -4.]);
        assert_eq!(solver.upper, [f64::INFINITY, 3.]);
        assert_eq!(solver.sense, ObjectiveSense::Maximize);
        assert_eq!(solver.value(&[1., 3.]).unwrap(), 10.);
        assert_eq!(
            r.recover(&r.formulation, &[1., 3.]).unwrap(),
            [Some(3.), Some(1.)]
        );
        assert!(r.recover(&first, &[1., 3.]).is_err());
        let again = r.formulation.crumple().unwrap();
        assert_eq!(again.formulation.inputs().unwrap().upper, solver.upper);
        assert!(r.recover(&again.formulation, &[1., 3.]).is_err());
    }
}
