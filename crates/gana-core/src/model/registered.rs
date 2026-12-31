//! Bulk frontend for an already registered graph. No per-member handles
//! escape to the host. All edits are staged against immutable input batches.
use super::*;
use std::sync::OnceLock;

/// The adapter accepts already indexed input. The Model owns its equations
/// and objective in declaration order. Only the solver projection groups rows.
#[derive(Default)]
pub struct RegisteredModel {
    pub(super) model: Model,
    layout: Option<Declarations>,
    theta: Option<Registry>,
    resolved: OnceLock<Resolved>,
    order: OnceLock<Order>,
    previous: Option<Resolved>,
    edited: BTreeSet<usize>,
}

/// The scalar expression is kept in its declared direction. The public C
/// vector and solver projection share a separate, normalized row.
#[derive(Clone)]
pub struct Objective {
    original: Affine,
    sense: ObjectiveSense,
    cost: Affine,
    offset: Number,
}

impl Objective {
    pub fn new(expression: &Affine, sense: ObjectiveSense) -> Result<Self, AlgebraError> {
        let cost = expression.objective_cost(sense)?;
        let offset = cost.value(0)?.offset;
        Ok(Self {
            original: expression.clone(),
            sense,
            cost,
            offset,
        })
    }

    pub fn cost(&self) -> &Affine {
        &self.cost
    }

    fn declared(&self) -> (Affine, ObjectiveSense) {
        (self.original.clone(), self.sense)
    }
}

/// Owner spaces for a single declaration, in term-owner order.
pub struct RelationAxes {
    pub theta: Vec<bool>,
    pub columns: Vec<Option<Vec<usize>>>,
}

impl RelationAxes {
    fn check(&self, batch: &Affine, widths: (usize, usize)) -> Result<(), AlgebraError> {
        if self.theta.len() != self.columns.len() {
            return Err(AlgebraError::Shape);
        }
        for (theta, map) in self.theta.iter().zip(&self.columns) {
            if map
                .as_ref()
                .is_some_and(|ids| !theta || ids.iter().any(|&id| id >= widths.1))
            {
                return Err(AlgebraError::Index);
            }
        }
        for row in batch.values() {
            validation::check_mapped_row(&row, widths, &self.theta, Some(&self.columns))?;
        }
        Ok(())
    }

    fn install(self, (_, masks, tables): &mut Axes, slot: usize) {
        let tables =
            tables.get_or_insert_with(|| masks.iter().map(|m| vec![None; m.len()]).collect());
        if slot == masks.len() {
            masks.push(self.theta);
            tables.push(self.columns);
        } else {
            masks[slot] = self.theta;
            tables[slot] = self.columns;
        }
    }
}

struct Order {
    slots: Vec<usize>,
    positions: Vec<usize>,
}

impl Order {
    fn new(rows: &[Relation]) -> Self {
        let mut slots = Vec::with_capacity(rows.len());
        let mut positions = vec![0; rows.len()];
        for group in 0..3 {
            for (i, row) in rows.iter().enumerate() {
                if row.group() == group {
                    positions[i] = slots.len();
                    slots.push(i);
                }
            }
        }
        Self { slots, positions }
    }
}

impl Relation {
    fn group(&self) -> u8 {
        if self.bound {
            2
        } else {
            u8::from(self.sense == Sense::Equal)
        }
    }

    fn declared(&self) -> (Affine, u8) {
        (
            self.batch.clone(),
            if self.sense == Sense::Equal {
                b'='
            } else {
                b'<'
            },
        )
    }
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
        let previous = self
            .previous
            .as_ref()
            .and_then(|s| s.plan.as_ref())
            .or_else(|| self.model.compiled.as_ref().map(|(plan, _)| plan));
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
        if let Some(prior) = &self.previous {
            revision.reuse_registered_order(&prior.pair.0);
        }
        Ok(revision)
    }

    /// Resolve only a plan built from this exact generation's immutable rows.
    pub fn resolve(
        &mut self,
        plan: &SparsePlan,
        requested: &Formulation,
    ) -> Result<Option<Formulation>, AlgebraError> {
        let Some(inputs) = self.inputs() else {
            return Ok(None);
        };
        if inputs.parameters.is_some()
            || !plan.compatible(self.model.columns.len(), inputs.bounds.is_some())
            || !plan.matches(&inputs.relations)
        {
            return Ok(None);
        }
        let revision = self.project(&inputs, plan)?;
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
    fn check_generation(&self, expected: u64) -> Result<u64, AlgebraError> {
        if expected != self.generation() {
            return Err(AlgebraError::Index);
        }
        expected.checked_add(1).ok_or(AlgebraError::Overflow)
    }

    /// Bulk ingestion is used on restoration or a change in column domains.
    pub fn commit(
        &mut self,
        expected: u64,
        registry: &Registry,
        declarations: Option<Declarations>,
    ) -> Result<u64, AlgebraError> {
        self.register(expected, registry, declarations, &[])
    }

    pub fn register(
        &mut self,
        expected: u64,
        registry: &Registry,
        declarations: Option<Declarations>,
        bounds: &[usize],
    ) -> Result<u64, AlgebraError> {
        self.register_axes(expected, registry, None, declarations, bounds)
    }

    /// Pin the interval registry together with the matching decision revision.
    pub fn register_axes(
        &mut self,
        expected: u64,
        registry: &Registry,
        theta: Option<&Registry>,
        declarations: Option<Declarations>,
        bounds: &[usize],
    ) -> Result<u64, AlgebraError> {
        self.register_objective(expected, registry, theta, declarations, bounds, None)
    }

    pub fn register_objective(
        &mut self,
        expected: u64,
        registry: &Registry,
        theta: Option<&Registry>,
        mut declarations: Option<Declarations>,
        bounds: &[usize],
        objective: Option<&Objective>,
    ) -> Result<u64, AlgebraError> {
        let next = self.check_generation(expected)?;
        if let Some(registry) = theta {
            let axes = declarations.as_ref().and_then(|d| d.parameters.as_ref());
            if axes.map(|a| a.0) != Some(registry.len()) {
                return Err(AlgebraError::Shape);
            }
        }
        let mut draft = Model {
            columns: registry.clone(),
            ..Model::default()
        };
        if let Some(d) = &mut declarations {
            if let Some(goal) = objective {
                d.goal = Some(goal.cost.clone());
                d.offset = goal.offset;
                d.costs.clear();
            }
            d.validate_changes(registry.len())?;
            self.populate(&mut draft, d, bounds, objective)?;
        }
        draft.generation = next;
        self.invalidate();
        self.order.take();
        self.model = draft;
        self.layout = declarations;
        self.theta = theta.cloned();
        Ok(next)
    }

    fn populate(
        &self,
        draft: &mut Model,
        d: &mut Declarations,
        bounds: &[usize],
        objective: Option<&Objective>,
    ) -> Result<(), AlgebraError> {
        for (batch, sense) in std::mem::take(&mut d.relations) {
            batch.origins.validate(&self.model)?;
            let sense = if sense == b'=' {
                Sense::Equal
            } else {
                Sense::LessEqual
            };
            draft.append_relation(batch, sense, false)?;
        }
        for &slot in bounds {
            draft
                .relations
                .get_mut(slot)
                .ok_or(AlgebraError::Index)?
                .bound = true;
        }
        if let Some(goal) = d.goal.as_ref() {
            goal.origins.validate(&self.model)?;
            let declared = objective.map_or_else(
                || (goal.clone(), ObjectiveSense::Minimize),
                Objective::declared,
            );
            draft.install_goal(Some(declared));
        }
        Ok(())
    }

    /// Commit one uniform suffix without revalidating earlier columns or rows.
    /// A different prefix or a fixed layout requires a full registration.
    /// All checks precede the first change to the accepted revision.
    pub fn append_domain(
        &mut self,
        expected: u64,
        registry: &Registry,
        domain: DomainRun,
    ) -> Result<bool, AlgebraError> {
        let next = self.check_generation(expected)?;
        let Some(layout) = self.layout.as_mut() else {
            return Ok(false);
        };
        if domain.0 != registry.len() || !declarations::valid(domain.1) {
            return Err(AlgebraError::Shape);
        }
        if layout.bounds.is_some() || !self.model.columns.follow(registry) {
            return Ok(false);
        }
        layout.spans.push(domain);
        self.model.generation = next;
        self.invalidate();
        Ok(true)
    }

    /// A theta suffix changes the width of F without changing previous term IDs.
    pub fn append_theta(
        &mut self,
        expected: u64,
        registry: &Registry,
    ) -> Result<bool, AlgebraError> {
        let next = self.check_generation(expected)?;
        let Some(axes) = self.layout.as_mut().and_then(|d| d.parameters.as_mut()) else {
            return Ok(false);
        };
        let Some(current) = &mut self.theta else {
            return Ok(false);
        };
        if !current.follow(registry) {
            return Ok(false);
        }
        axes.0 = registry.len();
        self.model.generation = next;
        self.invalidate();
        Ok(true)
    }

    /// Validate the two column spaces, including late-bound anonymous owners,
    /// before changing the relation, its owner mask or the accepted registry.
    pub fn set_mapped_relation(
        &mut self,
        expected: u64,
        slot: usize,
        batch: Affine,
        kind: (Sense, bool),
        registry: &Registry,
        mapping: RelationAxes,
    ) -> Result<bool, AlgebraError> {
        self.check_generation(expected)?;
        let Some(current) = &mut self.theta else {
            return Ok(false);
        };
        let extend = current.precedes(registry);
        if !extend && !current.same(registry) {
            return Ok(false);
        }
        let axes = self
            .layout
            .as_mut()
            .and_then(|d| d.parameters.as_mut())
            .ok_or(AlgebraError::Index)?;
        batch.origins.validate(&self.model)?;
        mapping.check(&batch, (self.model.columns.len(), registry.len()))?;
        self.model.install_relation(slot, batch, kind.0, kind.1)?;
        // No fallible operations remain. Only this declaration's maps change.
        if extend {
            current.follow(registry);
            axes.0 = registry.len();
        }
        mapping.install(axes, slot);
        self.order.take();
        self.previous = None;
        self.resolved.take();
        self.edited.clear();
        Ok(true)
    }

    /// An append or a replacement needs only the affected declaration.
    /// Source indices are stable even when a solver groups relations differently.
    pub fn set_relation(
        &mut self,
        expected: u64,
        slot: usize,
        batch: Affine,
        sense: Sense,
        bound: bool,
    ) -> Result<u64, AlgebraError> {
        let next = self.check_generation(expected)?;
        let layout = self.layout.as_ref().ok_or(AlgebraError::Index)?;
        if layout.parameters.is_some() {
            return Err(AlgebraError::Shape);
        }
        batch.origins.validate(&self.model)?;
        let old = self.model.relations.get(slot);
        layout.check_batch(
            slot,
            &batch,
            self.model.columns.len(),
            old.map(|r| &r.batch),
        )?;
        let same = old
            .is_some_and(|r| r.bound == bound && r.sense == sense && r.batch.len() == batch.len());
        self.model.install_relation(slot, batch, sense, bound)?;
        if same {
            self.mark(slot);
        } else {
            self.order.take();
            self.previous = None;
            self.resolved.take();
            self.edited.clear();
        }
        Ok(next)
    }

    /// Costs are expressed in the normalized minimization convention at this boundary.
    pub fn set_goal(
        &mut self,
        expected: u64,
        goal: Option<Affine>,
        costs: Vec<(usize, Number)>,
        offset: Number,
    ) -> Result<u64, AlgebraError> {
        self.replace_goal(expected, goal, costs, offset, None)
    }

    pub fn set_objective(&mut self, expected: u64, goal: &Objective) -> Result<u64, AlgebraError> {
        self.replace_goal(
            expected,
            Some(goal.cost.clone()),
            vec![],
            goal.offset,
            Some(goal),
        )
    }

    fn replace_goal(
        &mut self,
        expected: u64,
        goal: Option<Affine>,
        costs: Vec<(usize, Number)>,
        offset: Number,
        objective: Option<&Objective>,
    ) -> Result<u64, AlgebraError> {
        let next = self.check_generation(expected)?;
        if let Some(batch) = &goal {
            batch.origins.validate(&self.model)?;
        }
        let width = self.model.columns.len();
        let checked = Declarations::checked_costs(width, goal.as_ref(), &costs, offset)?;
        let layout = self.layout.as_mut().ok_or(AlgebraError::Index)?;
        layout.costs = costs;
        layout.offset = offset;
        layout.goal = goal.clone();
        let declared = objective
            .map(Objective::declared)
            .or_else(|| goal.map(|g| (g, ObjectiveSense::Minimize)));
        self.model.install_goal(declared);
        if let Some(state) = self.resolved.get_mut() {
            if let Some(revision) = state.pair.0.with_goal(checked, offset) {
                state.pair.0 = revision;
                return Ok(next);
            }
        }
        self.invalidate();
        Ok(next)
    }

    fn invalidate(&mut self) {
        if let Some(state) = self.resolved.take() {
            self.previous = Some(state);
        }
        self.edited.clear();
    }

    fn mark(&mut self, slot: usize) {
        if let Some(state) = self.resolved.take() {
            self.previous = Some(state);
            self.edited.clear();
        } else if self.edited.is_empty() {
            return;
        }
        if self.previous.is_some() {
            self.edited.insert(slot);
        }
    }

    fn order(&self) -> &Order {
        self.order.get_or_init(|| Order::new(&self.model.relations))
    }

    /// The public row order is inequalities, equalities, named lower bounds.
    /// Only a full build or an external snapshot check needs the whole list.
    fn inputs(&self) -> Option<Declarations> {
        let mut view = self.layout.clone()?;
        let slots = &self.order().slots;
        view.relations = slots
            .iter()
            .map(|&i| self.model.relations[i].declared())
            .collect();
        if let Some((_, masks, lookup)) = &mut view.parameters {
            *masks = slots
                .iter()
                .map(|&i| std::mem::take(&mut masks[i]))
                .collect();
            if let Some(tables) = lookup {
                *tables = slots
                    .iter()
                    .map(|&i| std::mem::take(&mut tables[i]))
                    .collect();
            }
        }
        Some(view)
    }

    fn refresh(&self) -> Result<Option<Resolved>, AlgebraError> {
        let Some(prior) = &self.previous else {
            return Ok(None);
        };
        let Some(plan) = &prior.plan else {
            return Ok(None);
        };
        if self.edited.is_empty() {
            return Ok(None);
        }
        let positions = &self.order().positions;
        let changes = self
            .edited
            .iter()
            .map(|&i| (positions[i], &self.model.relations[i].batch));
        let Some((next, rows)) = plan.refresh_slots(changes)? else {
            return Ok(None);
        };
        let revision = prior.pair.0.refresh(next.matrix(), &rows)?;
        Ok(Some(Resolved {
            pair: (revision, None),
            plan: Some(next),
        }))
    }

    pub fn current(&self) -> Result<Option<ProjectionPair>, AlgebraError> {
        if let Some(revision) = self.resolved.get() {
            return Ok(Some(revision.pair.clone()));
        }
        let revision = if let Some(updated) = self.refresh()? {
            updated
        } else if let Some(view) = self.inputs() {
            view.compile(self)?
        } else {
            return Ok(if self.generation() == 0 {
                self.published().map(|f| (f, None))
            } else {
                None
            });
        };
        Ok(Some(self.resolved.get_or_init(|| revision).pair.clone()))
    }

    pub fn latest(&self) -> Option<Formulation> {
        self.current().ok().flatten().map(|p| p.0)
    }
}

impl RegisteredModel {
    /// Preserve both bits of a binary decision in reduction reports.
    pub fn flags(&self) -> Option<Vec<u8>> {
        let (kinds, signs) = self.layout.as_ref()?.domains();
        Some(
            kinds
                .into_iter()
                .zip(signs)
                .map(|(kind, flag)| {
                    flag | match kind {
                        b'B' => 6,
                        b'I' => 2,
                        _ => 0,
                    }
                })
                .collect(),
        )
    }

    /// Scan the committed batches directly for large bound-only reductions.
    pub fn scan(&self) -> Result<Option<(crate::Reduction, usize)>, AlgebraError> {
        let Some(layout) = &self.layout else {
            return Ok(None);
        };
        if layout.parameters.is_some() || layout.bounds.is_some() {
            return Ok(None);
        }
        let (batches, senses): (Vec<_>, Vec<_>) = self
            .order()
            .slots
            .iter()
            .map(|&i| {
                let r = &self.model.relations[i];
                (&r.batch, r.sense == Sense::LessEqual)
            })
            .unzip();
        let flags = self.flags().ok_or(AlgebraError::Index)?;
        crate::Reduction::scan(&batches, &senses, &flags).map(Some)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use Number::{Integer, Real};
    use Sense::{Equal, LessEqual};

    fn registered() -> RegisteredModel {
        let mut registry = Registry::default();
        registry.append(0, 0, 1).unwrap();
        let declarations = Declarations {
            spans: vec![(1, b'C', true)],
            overrides: vec![],
            relations: vec![],
            goal: None,
            costs: vec![(0, Integer(1))],
            offset: Integer(0),
            bounds: None,
            parameters: None,
        };
        let mut owner = RegisteredModel::default();
        owner.commit(0, &registry, Some(declarations)).unwrap();
        owner
    }

    fn cap(rhs: i128) -> Affine {
        Affine::consecutive(0, 0, 1)
            .unwrap()
            .with_rhs(0, Integer(rhs))
            .unwrap()
    }

    #[test]
    fn one_changed_family_preserves_sparse_order_and_prior_revisions() -> Result<(), AlgebraError> {
        let mut owner = registered();
        owner.set_relation(1, 0, cap(10), Equal, false)?;
        owner.set_relation(2, 1, cap(100), LessEqual, true)?;
        for slot in 2..514 {
            owner.set_relation(
                owner.generation(),
                slot,
                cap(slot as i128),
                LessEqual,
                false,
            )?;
        }
        let first = owner.latest().unwrap();
        let prior = first.matrix();
        assert_eq!(prior.rhs.at(512), Integer(10));
        assert_eq!(prior.rhs.at(513), Integer(100));
        let modified = cap(252).with_coefficient(0, 0, Integer(3))?;
        owner.set_relation(owner.generation(), 252, modified, LessEqual, false)?;
        assert_eq!(owner.edited.len(), 1);
        let second = owner.latest().unwrap();
        assert_eq!(first.changes(&second)?.unwrap().matrix, [(250, 0, 3.)]);
        assert_eq!(prior.data.at(250), Integer(1));
        assert!(Arc::ptr_eq(&prior.indptr, &second.matrix().indptr));
        Ok(())
    }

    #[test]
    fn consecutive_goal_and_rhs_edits_preserve_previous_inputs() -> Result<(), AlgebraError> {
        let mut owner = registered();
        owner.set_relation(1, 0, cap(10), Equal, false)?;
        let first = owner.latest().unwrap();
        let prior = first.matrix();
        owner.set_goal(owner.generation(), None, vec![(0, Integer(-2))], Integer(7))?;
        let third = owner.latest().unwrap();
        assert!(std::ptr::eq(first.matrix(), third.matrix()));
        assert_eq!(third.inputs()?.value(&[2.])?, 3.);
        assert_eq!(first.inputs()?.value(&[2.])?, 2.);
        owner.set_relation(owner.generation(), 0, cap(7), Equal, false)?;
        let last = owner.latest().unwrap();
        assert_eq!(last.matrix().rhs.at(0), Integer(7));
        assert_eq!(prior.rhs.at(0), Integer(10));
        assert_eq!(last.inputs()?.value(&[2.])?, 3.);
        Ok(())
    }

    #[test]
    fn failed_edits_keep_current_generation_and_inputs() -> Result<(), AlgebraError> {
        let mut owner = registered();
        owner.set_relation(1, 0, cap(3), LessEqual, false)?;
        let saved = owner.latest().unwrap();
        let bad = Affine::consecutive(0, 1, 1)?;
        assert!(owner.set_relation(2, 0, bad, Equal, false).is_err());
        assert!(owner.set_relation(2, 2, cap(9), Equal, false).is_err());
        assert!(owner
            .set_goal(2, None, vec![(1, Integer(1))], Integer(0))
            .is_err());
        assert!(owner.set_goal(2, None, vec![], Real(f64::NAN)).is_err());
        assert!(owner.set_relation(1, 0, cap(8), Equal, false).is_err());
        assert_eq!(owner.generation(), 2);
        assert!(std::ptr::eq(
            saved.matrix(),
            owner.latest().unwrap().matrix()
        ));
        owner.set_goal(2, None, vec![], Integer(9))?;
        owner.set_relation(3, 0, cap(17), LessEqual, false)?;
        let fresh = owner.latest().unwrap();
        assert_eq!(fresh.inputs()?.value(&[1.])?, 9.);
        assert_eq!(fresh.matrix().rhs.at(0), Integer(17));
        Ok(())
    }
}
