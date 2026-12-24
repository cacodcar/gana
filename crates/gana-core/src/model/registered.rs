//! Bulk frontend for an already registered graph. No per-member handles
//! escape to the host. All edits are staged against immutable input batches.
use super::*;

/// The registry supplies physical runs, including interleaved growth. The
/// sparse plan owns the relation sources, and the revision owns per-member
/// domains, effective bounds and the normalized objective. Only the bulk
/// interface can modify this model, so handles cannot cross frontends.
#[derive(Default)]
pub struct RegisteredModel(pub(super) Model, Option<Declarations>, u64);

impl RegisteredModel {
    /// A changed RHS, new family or different zero policy can require a full
    /// build. Never replace the last usable revision while preparing inputs.
    pub fn prepare(
        &self,
        batches: &[&Affine],
        columns: usize,
        omit_zeros: bool,
    ) -> Result<SparsePlan, AlgebraError> {
        if let Some((plan, _)) = &self.0.compiled {
            if plan.compatible(columns, omit_zeros) {
                if let Some(next) = plan.refresh(batches)? {
                    return Ok(next);
                }
            }
        }
        SparsePlan::compile(batches, columns, omit_zeros)
    }

    /// Resolve only a plan built from this exact generation's immutable rows.
    pub fn resolve(
        &mut self,
        plan: &SparsePlan,
        requested: &Formulation,
    ) -> Result<Option<Formulation>, AlgebraError> {
        let Some(inputs) = &self.1 else {
            return Ok(None);
        };
        if inputs.parameters.is_some()
            || !plan.compatible(self.0.columns.len(), inputs.bounds.is_some())
            || !plan.matches(&inputs.relations)
        {
            return Ok(None);
        }
        let revision = inputs.project(plan.matrix())?;
        if !revision.same_inputs(requested) {
            return Ok(None);
        }
        revision.validate_registered()?;
        self.0.compiled = Some((plan.clone(), revision.clone()));
        Ok(Some(revision))
    }

    /// Commit the registry and matching solver projection as one change.
    pub fn publish(
        &mut self,
        columns: &Registry,
        plan: &SparsePlan,
        revision: Formulation,
    ) -> Result<Formulation, AlgebraError> {
        let matrix = plan.matrix();
        if columns.len() != matrix.columns || !std::ptr::eq(matrix.as_ref(), revision.matrix()) {
            return Err(AlgebraError::Shape);
        }
        revision.validate_registered()?;
        self.0.transaction(|model| {
            model.columns = columns.clone();
            model.compiled = Some((plan.clone(), revision));
            model.compile()
        })
    }

    fn published(&self) -> Option<Formulation> {
        self.0
            .compiled
            .as_ref()
            .map(|(_, revision)| revision.clone())
    }
}

impl RegisteredModel {
    pub fn generation(&self) -> u64 {
        self.2
    }
    pub fn commit(
        &mut self,
        expected: u64,
        registry: &Registry,
        declarations: Option<Declarations>,
    ) -> Result<u64, AlgebraError> {
        if expected != self.2 {
            return Err(AlgebraError::Index);
        }
        if let Some(d) = &declarations {
            d.validate(registry.len())?;
        }
        let next = self.2.checked_add(1).ok_or(AlgebraError::Index)?;
        self.0.columns = registry.clone();
        self.1 = declarations;
        self.2 = next;
        Ok(next)
    }
    /// Buffer protocol writes bypass Python mutation methods. Compare the
    /// actual endpoints at the numerical read boundary before projecting.
    pub fn refresh_bounds(&mut self, bounds: (Vec<f64>, Vec<f64>)) -> Result<(), AlgebraError> {
        let Some(state) = &mut self.1 else {
            return Ok(());
        };
        if state.bounds.as_ref() == Some(&bounds) {
            return Ok(());
        }
        let width = self.0.columns.len();
        if bounds.0.len() != width || bounds.1.len() != width {
            return Err(AlgebraError::Shape);
        }
        let next = self.2.checked_add(1).ok_or(AlgebraError::Index)?;
        state.bounds = Some(bounds);
        self.2 = next;
        Ok(())
    }

    pub fn current(&self) -> Result<Option<ProjectionPair>, AlgebraError> {
        if let Some(d) = &self.1 {
            return d.compile(self).map(Some);
        }
        Ok(if self.2 == 0 {
            self.published().map(|f| (f, None))
        } else {
            None
        })
    }
    pub fn latest(&self) -> Option<Formulation> {
        self.current().ok().flatten().map(|p| p.0)
    }
}
