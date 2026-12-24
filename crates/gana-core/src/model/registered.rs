//! Bulk frontend for an already registered graph. No per-member handles
//! escape to the host. All edits are staged against immutable input batches.
use super::*;
use std::sync::OnceLock;

/// The registry supplies physical runs, including interleaved growth. The
/// sparse plan owns the relation sources, and the revision owns per-member
/// domains, effective bounds and the normalized objective. Only the bulk
/// interface can modify this model, so handles cannot cross frontends.
#[derive(Default)]
pub struct RegisteredModel {
    pub(super) model: Model,
    declarations: Option<Declarations>,
    resolved: OnceLock<Resolved>,
}

pub(super) struct Resolved {
    pub(super) pair: ProjectionPair,
    pub(super) plan: Option<SparsePlan>,
}

impl RegisteredModel {
    /// A changed RHS, new family or different zero policy can require a full
    /// build. Never replace the last usable revision while preparing inputs.
    pub fn prepare(
        &self,
        batches: &[&Affine],
        columns: usize,
        omit_zeros: bool,
    ) -> Result<SparsePlan, AlgebraError> {
        let current = self.resolved.get().and_then(|state| state.plan.as_ref());
        let previous = self.model.compiled.as_ref().map(|(plan, _)| plan);
        if let Some(plan) = current.or(previous) {
            if plan.compatible(columns, omit_zeros) {
                if let Some(next) = plan.refresh(batches)? {
                    return Ok(next);
                }
            }
        }
        SparsePlan::compile(batches, columns, omit_zeros)
    }

    pub(super) fn project(
        &self,
        inputs: &Declarations,
        plan: &SparsePlan,
    ) -> Result<Formulation, AlgebraError> {
        let mut revision = inputs.project(plan.matrix())?;
        if let Some((_, prior)) = &self.model.compiled {
            revision.reuse_registered_order(prior);
        }
        Ok(revision)
    }

    /// Resolve only a plan built from this exact generation's immutable rows.
    pub fn resolve(
        &mut self,
        plan: &SparsePlan,
        requested: &Formulation,
    ) -> Result<Option<Formulation>, AlgebraError> {
        let Some(inputs) = &self.declarations else {
            return Ok(None);
        };
        if inputs.parameters.is_some()
            || !plan.compatible(self.model.columns.len(), inputs.bounds.is_some())
            || !plan.matches(&inputs.relations)
        {
            return Ok(None);
        }
        let revision = self.project(inputs, plan)?;
        if !revision.same_inputs(requested) {
            return Ok(None);
        }
        revision.validate_registered()?;
        self.resolved = OnceLock::from(Resolved {
            pair: (revision.clone(), None),
            plan: Some(plan.clone()),
        });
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
        if self.generation() != 0 {
            if columns.spans() != self.model.columns.spans() {
                return Err(AlgebraError::Shape);
            }
            return self.resolve(plan, &revision)?.ok_or(AlgebraError::Index);
        }
        revision.validate_registered()?;
        self.model.columns = columns.clone();
        self.model.compiled = Some((plan.clone(), revision.clone()));
        Ok(revision)
    }

    fn published(&self) -> Option<Formulation> {
        self.model
            .compiled
            .as_ref()
            .map(|(_, revision)| revision.clone())
    }
}

impl RegisteredModel {
    pub fn generation(&self) -> u64 {
        self.model.generation
    }
    /// A missing declaration graph explicitly represents unresolved input.
    /// A validation error leaves the previous generation and cache intact.
    pub fn commit(
        &mut self,
        expected: u64,
        registry: &Registry,
        declarations: Option<Declarations>,
    ) -> Result<u64, AlgebraError> {
        if expected != self.model.generation {
            return Err(AlgebraError::Index);
        }
        if let Some(d) = &declarations {
            let previous = self
                .declarations
                .as_ref()
                .filter(|_| self.model.columns.len() <= registry.len());
            for batch in d.relations.iter().map(|(batch, _)| batch).chain(&d.goal) {
                batch.origins.validate(&self.model)?;
            }
            d.validate_changes(registry.len(), previous)?;
        }
        let next = self
            .model
            .generation
            .checked_add(1)
            .ok_or(AlgebraError::Index)?;
        self.model.columns = registry.clone();
        // Keep the preceding sparse lineage available for a coefficient-only
        // refresh, including when the prior revision was read via latest().
        if let Some(state) = self.resolved.take() {
            self.model.compiled = state.plan.map(|plan| (plan, state.pair.0));
        }
        self.declarations = declarations;
        self.model.generation = next;
        Ok(next)
    }

    pub fn current(&self) -> Result<Option<ProjectionPair>, AlgebraError> {
        if let Some(d) = &self.declarations {
            if let Some(revision) = self.resolved.get() {
                return Ok(Some(revision.pair.clone()));
            }
            let revision = d.compile(self)?;
            return Ok(Some(self.resolved.get_or_init(|| revision).pair.clone()));
        }
        Ok(if self.model.generation == 0 {
            self.published().map(|f| (f, None))
        } else {
            None
        })
    }
    pub fn latest(&self) -> Option<Formulation> {
        self.current().ok().flatten().map(|p| p.0)
    }
}
