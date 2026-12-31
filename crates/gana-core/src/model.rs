//! A program binds each affine owner to one registered decision family.
//! Distinct declaration identities prevent handles from aliasing reused slots.

use crate::{Affine, AlgebraError, DecisionDomain, Formulation, Number, Registry, SparsePlan};
use std::{
    collections::{BTreeMap, BTreeSet},
    ops::Range,
    sync::Arc,
};

mod declarations;
mod identity;
mod mutation;
pub use declarations::{Axes, Declarations, DomainRun, ProjectionPair};
pub(crate) use identity::Origins;
mod registered;
pub use registered::{Objective, PriceError, RegisteredModel, RelationAxes};
mod validation;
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

#[derive(Clone, Debug)]
pub struct DecisionId {
    identity: Arc<()>,
    slot: usize,
    ranges: Arc<[Range<usize>]>,
    generation: usize,
    size: usize,
}

impl DecisionId {
    /// Local member zero corresponds to the family's first declaration column.
    pub fn values(&self) -> Result<Affine, AlgebraError> {
        let mut values = if let [run] = self.ranges.as_ref() {
            Affine::consecutive(0, run.start, self.size)?
        } else {
            let mut columns = self.ranges.iter().cloned().flatten();
            Affine::indexed((0..self.size).map(|i| Ok((i, columns.next().unwrap()))))
                .map_err(|_| AlgebraError::Index)?
        };
        values.origins = Origins::of(self);
        Ok(values)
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
    identity: Arc<()>,
    slot: usize,
}

#[derive(Clone)]
struct Relation {
    bound: bool,
    identity: Arc<()>,
    start: usize,
    sense: Sense,
    batch: Affine,
}

/// Each committed growth has its own identity. A larger handle leaked from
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
            return Arc::ptr_eq(&self.id.identity, &id.identity);
        }
        self.earlier
            .get(id.generation)
            .is_some_and(|identity| Arc::ptr_eq(identity, &id.identity))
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
    pending: BTreeSet<usize>,
    generation: u64,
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
            identity: Arc::new(()),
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
        self.changed();
        Ok(id)
    }

    /// A transaction publishes one generation, independently of solver reads.
    pub fn generation(&self) -> u64 {
        self.generation
    }

    fn changed(&mut self) {
        self.generation += 1;
        self.pending.clear();
        self.compiled = None;
    }

    fn validate(
        &self,
        batch: &Affine,
        owners: &[&DecisionId],
        relation: bool,
    ) -> Result<(), AlgebraError> {
        for owner in owners {
            self.decision_entry(owner)?;
        }
        batch.origins.validate(self)?;
        let check = |row: crate::Row| {
            validate_row(&row, relation)?;
            batch.origins.check_terms(&row.terms, owners)
        };
        if batch.len() > 1 && batch.prototype().is_some() {
            // Uniform members and columns advance together. Physical runs
            // increase monotonically, so matching endpoints exclude gaps.
            check(batch.value(0)?)?;
            return check(batch.value(batch.len() - 1)?);
        }
        batch.values().try_for_each(check)
    }

    /// Register a normalized relation with its constant on the left.
    pub fn constraint(
        &mut self,
        batch: Affine,
        owners: &[&DecisionId],
        sense: Sense,
    ) -> Result<RelationId, AlgebraError> {
        self.validate(&batch, owners, true)?;
        self.append_relation(batch.into_declaration()?, sense, false)
    }

    /// Both callers install a checked batch under the same stable slot.
    fn append_relation(
        &mut self,
        batch: Affine,
        sense: Sense,
        bound: bool,
    ) -> Result<RelationId, AlgebraError> {
        let id = RelationId {
            identity: Arc::new(()),
            slot: self.relations.len(),
        };
        let start = self.relations.last().map_or(0, |r| r.start + r.batch.len());
        start
            .checked_add(batch.len())
            .ok_or(AlgebraError::Overflow)?;
        self.relations.push(Relation {
            bound,
            identity: id.identity.clone(),
            start,
            sense,
            batch,
        });
        self.changed();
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
        self.validate(&batch, owners, false)?;
        self.install_goal(Some((batch.into_declaration()?, sense)));
        Ok(())
    }

    fn install_goal(&mut self, goal: Option<(Affine, ObjectiveSense)>) {
        self.objective = goal;
        self.changed();
    }

    /// All solver-independent data belong to the same immutable revision.
    pub fn compile(&mut self) -> Result<Formulation, AlgebraError> {
        if let Some((plan, snapshot)) = &self.compiled {
            if self.pending.is_empty() {
                return Ok(snapshot.clone());
            }
            let changes = self
                .pending
                .iter()
                .map(|&slot| (slot, &self.relations[slot].batch));
            if let Some((next, rows)) = plan.refresh_slots(changes)? {
                let revision = snapshot.refresh(next.matrix(), &rows)?;
                self.compiled = Some((next, revision.clone()));
                self.pending.clear();
                return Ok(revision);
            }
        }
        self.rebuild()
    }

    fn rebuild(&mut self) -> Result<Formulation, AlgebraError> {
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
        self.pending.clear();
        Ok(snapshot)
    }

    fn relation(&self, id: &RelationId) -> Result<&Relation, AlgebraError> {
        self.relations
            .get(id.slot)
            .filter(|r| Arc::ptr_eq(&r.identity, &id.identity))
            .ok_or(AlgebraError::Index)
    }
}

/// Validate each changed declaration, including repeated-column accumulation,
/// before committing it. Sparse storage and projection remain lazy.
fn validate_row(row: &crate::Row, relation: bool) -> Result<(), AlgebraError> {
    finite(row.offset)?;
    if relation {
        row.offset.multiply(Number::Integer(-1))?;
    }
    for term in &row.terms {
        finite(term.coefficient)?;
    }
    if row
        .terms
        .windows(2)
        .any(|pair| pair[0].column >= pair[1].column)
    {
        let mut sums = crate::affine_storage::ColumnSums::default();
        for term in &row.terms {
            sums.add(term.column, term.coefficient)?;
        }
        return sums
            .entries
            .into_iter()
            .try_for_each(|(_, value)| finite(value));
    }
    Ok(())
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
