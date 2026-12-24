//! A program binds each affine owner to one registered decision family.
//! Distinct declaration tokens prevent handles from aliasing reused slots.

use crate::{Affine, AlgebraError, DecisionDomain, Formulation, Number, Registry, SparsePlan};
use std::{
    collections::{BTreeMap, BTreeSet},
    ops::Range,
    sync::Arc,
};

mod declarations;
mod mutation;
pub use declarations::{Axes, Declarations, DomainRun, ProjectionPair};
mod registered;
pub use registered::RegisteredModel;
mod variation;
pub use variation::{substitute, Effect, ParametricFormulation};

pub(crate) type Bounds = BTreeMap<usize, (Option<f64>, Option<f64>)>;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Sense {
    LessEqual,
    Equal,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ObjectiveSense {
    Minimize,
    Maximize,
}

#[derive(Clone)]
pub struct DecisionId {
    token: Arc<()>,
    slot: usize,
    ranges: Arc<[Range<usize>]>,
    generation: usize,
    size: usize,
}

impl DecisionId {
    /// Local member zero corresponds to the family's first declaration column.
    pub fn values(&self) -> Result<Affine, AlgebraError> {
        if let [run] = self.ranges.as_ref() {
            return Affine::consecutive(0, run.start, self.size);
        }
        let mut columns = self.ranges.iter().cloned().flatten();
        Affine::indexed((0..self.size).map(|i| Ok((i, columns.next().unwrap()))))
            .map_err(|_| AlgebraError::Index)
    }

    fn column(&self, mut member: usize) -> Result<usize, AlgebraError> {
        for run in self.ranges.iter() {
            if member < run.len() {
                return Ok(run.start + member);
            }
            member -= run.len();
        }
        Err(AlgebraError::Index)
    }
}

#[derive(Clone)]
pub struct RelationId {
    token: Arc<()>,
    slot: usize,
}

/// The term is an occurrence in this row, before grouping by column.
pub struct Occurrence {
    relation: RelationId,
    row: usize,
    term: usize,
}

impl RelationId {
    pub fn occurrence(&self, row: usize, term: usize) -> Occurrence {
        Occurrence {
            relation: self.clone(),
            row,
            term,
        }
    }
}

#[derive(Clone)]
struct Relation {
    token: Arc<()>,
    start: usize,
    sense: Sense,
    batch: Affine,
}

/// Each committed growth has its own token. A larger handle leaked from
/// a rejected transaction cannot address future columns of the same size.
#[derive(Clone)]
struct Family {
    id: DecisionId,
    domain: DecisionDomain,
    earlier: Vec<Arc<()>>,
}

impl Family {
    fn recognizes(&self, id: &DecisionId) -> bool {
        if id.generation == self.id.generation {
            return Arc::ptr_eq(&self.id.token, &id.token);
        }
        self.earlier
            .get(id.generation)
            .is_some_and(|token| Arc::ptr_eq(token, &id.token))
    }
}

#[derive(Default)]
pub struct Model {
    columns: Registry,
    decisions: Vec<Family>,
    bounds: Arc<Bounds>,
    relations: Vec<Relation>,
    objective: Option<(Affine, ObjectiveSense)>,
    compiled: Option<(SparsePlan, Formulation)>,
}

impl Model {
    pub fn decision(
        &mut self,
        size: usize,
        domain: DecisionDomain,
    ) -> Result<DecisionId, AlgebraError> {
        if domain.binary && !domain.nonnegative {
            return Err(AlgebraError::Shape);
        }
        let start = self.columns.len();
        let slot = self.decisions.len();
        self.columns
            .append(slot, 0, size)
            .map_err(|_| AlgebraError::Overflow)?;
        let id = DecisionId {
            token: Arc::new(()),
            slot,
            generation: 0,
            ranges: std::iter::once(start..self.columns.len()).collect(),
            size,
        };
        self.decisions.push(Family {
            id: id.clone(),
            domain,
            earlier: Vec::new(),
        });
        self.compiled = None;
        Ok(id)
    }

    fn validate(&self, batch: &Affine, owners: &[&DecisionId]) -> Result<(), AlgebraError> {
        for owner in owners {
            self.decision_entry(owner)?;
        }
        Self::validate_terms(batch, owners)
    }

    fn validate_terms(batch: &Affine, owners: &[&DecisionId]) -> Result<(), AlgebraError> {
        for row in batch.values() {
            finite(row.offset)?;
            for term in row.terms {
                let owner = owners.get(term.owner).ok_or(AlgebraError::Index)?;
                if term.column != owner.column(term.member)? {
                    return Err(AlgebraError::Index);
                }
                finite(term.coefficient)?;
            }
        }
        Ok(())
    }

    /// Register a normalized relation with its constant on the left.
    pub fn constraint(
        &mut self,
        batch: Affine,
        owners: &[&DecisionId],
        sense: Sense,
    ) -> Result<RelationId, AlgebraError> {
        self.validate(&batch, owners)?;
        let id = RelationId {
            token: Arc::new(()),
            slot: self.relations.len(),
        };
        let start = self.relations.last().map_or(0, |r| r.start + r.batch.len());
        start
            .checked_add(batch.len())
            .ok_or(AlgebraError::Overflow)?;
        self.relations.push(Relation {
            token: id.token.clone(),
            start,
            sense,
            batch: batch.into_declaration()?,
        });
        self.compiled = None;
        Ok(id)
    }

    pub fn objective(
        &mut self,
        batch: Affine,
        owners: &[&DecisionId],
        sense: ObjectiveSense,
    ) -> Result<(), AlgebraError> {
        if batch.len() != 1 {
            return Err(AlgebraError::Shape);
        }
        self.validate(&batch, owners)?;
        self.objective = Some((batch.into_declaration()?, sense));
        self.compiled = None;
        Ok(())
    }

    /// All solver-independent data belong to the same immutable revision.
    pub fn compile(&mut self) -> Result<Formulation, AlgebraError> {
        if let Some((_, snapshot)) = &self.compiled {
            return Ok(snapshot.clone());
        }
        let batches: Vec<_> = self.relations.iter().map(|r| &r.batch).collect();
        let plan = SparsePlan::compile(&batches, self.columns.len(), false)?;
        let mut kinds = Vec::new();
        let mut nonnegative = Vec::new();
        for span in self.columns.spans() {
            let domain = &self.decisions[span.owner].domain;
            let kind = if domain.binary {
                b'B'
            } else if domain.integer {
                b'I'
            } else {
                b'C'
            };
            kinds.resize(span.end, kind);
            nonnegative.resize(span.end, u8::from(domain.nonnegative));
        }
        let senses = self
            .relations
            .iter()
            .flat_map(|r| {
                let label = match r.sense {
                    Sense::LessEqual => b'<',
                    Sense::Equal => b'=',
                };
                std::iter::repeat_n(label, r.batch.len())
            })
            .collect();
        let snapshot = Formulation::new(
            plan.matrix(),
            kinds,
            nonnegative,
            senses,
            self.objective.as_ref(),
            self.bounds.clone(),
        )?;
        self.compiled = Some((plan, snapshot.clone()));
        Ok(snapshot)
    }

    fn relation(&self, id: &RelationId) -> Result<&Relation, AlgebraError> {
        self.relations
            .get(id.slot)
            .filter(|r| Arc::ptr_eq(&r.token, &id.token))
            .ok_or(AlgebraError::Index)
    }

    /// Stage every occurrence and re-accumulate each affected row in source
    /// order. A failed write leaves both the source and the last matrix intact.
    pub fn edit(&mut self, edits: &[(Occurrence, Number)]) -> Result<(), AlgebraError> {
        if edits.is_empty() {
            return Ok(());
        }
        let mut staged: Vec<_> = self.relations.iter().map(|r| r.batch.clone()).collect();
        let mut rows = BTreeSet::new();
        for (id, value) in edits {
            let slot = id.relation.slot;
            let relation = self.relation(&id.relation)?;
            finite(*value)?;
            staged[slot] = staged[slot].with_coefficient(id.row, id.term, *value)?;
            rows.insert(relation.start + id.row);
        }
        self.commit(staged, &rows)
    }

    fn commit(&mut self, staged: Vec<Affine>, rows: &BTreeSet<usize>) -> Result<(), AlgebraError> {
        self.compile()?;
        let (plan, snapshot) = self.compiled.as_ref().unwrap();
        let batches: Vec<_> = staged.iter().collect();
        let plan = plan.refresh(&batches)?.ok_or(AlgebraError::Shape)?;
        let snapshot = snapshot.refresh(plan.matrix(), rows)?;
        for (relation, batch) in self.relations.iter_mut().zip(staged) {
            relation.batch = batch;
        }
        self.compiled = Some((plan, snapshot));
        Ok(())
    }
}

pub(crate) fn finite(value: Number) -> Result<(), AlgebraError> {
    if value.real().is_finite() {
        Ok(())
    } else {
        Err(AlgebraError::InvalidScale)
    }
}

#[cfg(test)]
mod tests;
