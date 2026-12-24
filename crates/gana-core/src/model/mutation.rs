//! Mixed writes validate changed declarations against one private draft.
//! A later numerical read projects the published state for the solver.

use super::*;

impl Model {
    /// The closure may return handles to newly registered families. Publish
    /// them together only on success, without forcing a sparse compilation.
    pub fn transaction<T>(
        &mut self,
        apply: impl FnOnce(&mut Self) -> Result<T, AlgebraError>,
    ) -> Result<T, AlgebraError> {
        let mut staged = Self {
            columns: self.columns.clone(),
            decisions: self.decisions.clone(),
            bounds: self.bounds.clone(),
            relations: self.relations.clone(),
            objective: self.objective.clone(),
            compiled: self.compiled.clone(),
            pending: self.pending.clone(),
            generation: self.generation,
        };
        let result = apply(&mut staged)?;
        if staged.generation != self.generation {
            staged.generation = self
                .generation
                .checked_add(1)
                .ok_or(AlgebraError::Overflow)?;
        }
        *self = staged;
        Ok(result)
    }

    pub(super) fn decision_entry(&self, id: &DecisionId) -> Result<&Family, AlgebraError> {
        self.decisions
            .get(id.slot)
            .filter(|family| family.recognizes(id))
            .ok_or(AlgebraError::Index)
    }

    /// Append physical columns while retaining prior member and family IDs.
    pub fn grow(&mut self, id: &DecisionId, count: usize) -> Result<DecisionId, AlgebraError> {
        let current = &self.decision_entry(id)?.id;
        if count == 0 {
            return Ok(current.clone());
        }
        let size = current
            .size
            .checked_add(count)
            .ok_or(AlgebraError::Overflow)?;
        let next = self
            .columns
            .replace(id.slot, current.size, size)
            .map_err(|_| AlgebraError::Overflow)?;
        let grown = DecisionId {
            ranges: next.columns.into(),
            size,
            identity: Arc::new(()),
            generation: current.generation + 1,
            slot: id.slot,
        };
        self.columns = next.registry;
        let family = &mut self.decisions[id.slot];
        family.earlier.push(family.id.identity.clone());
        family.id = grown.clone();
        self.changed();
        Ok(grown)
    }

    /// Change the domain of this same family, preserving installed relations
    /// and the objective. Bounds reset and all earlier handles and expressions
    /// are revoked. A distinct family must be declared with [Model::decision].
    pub fn replace_decision(
        &mut self,
        id: &DecisionId,
        domain: DecisionDomain,
    ) -> Result<DecisionId, AlgebraError> {
        let current = &self.decision_entry(id)?.id;
        if id.size != current.size || (domain.binary && !domain.nonnegative) {
            return Err(AlgebraError::Shape);
        }
        let next = DecisionId {
            identity: Arc::new(()),
            generation: 0,
            ..current.clone()
        };
        Arc::make_mut(&mut self.bounds).retain(|&col, _| {
            self.columns
                .locate(col)
                .is_some_and(|(slot, _)| slot != id.slot)
        });
        for relation in &mut self.relations {
            relation.batch.origins.redeclare(&next);
        }
        if let Some((goal, _)) = &mut self.objective {
            goal.origins.redeclare(&next);
        }
        self.decisions[id.slot] = Family {
            id: next.clone(),
            domain,
            earlier: Vec::new(),
        };
        self.changed();
        Ok(next)
    }

    /// Omitted endpoints restore the family's intrinsic limits.
    pub fn set_bounds(
        &mut self,
        id: &DecisionId,
        member: usize,
        lo: Option<f64>,
        hi: Option<f64>,
    ) -> Result<(), AlgebraError> {
        let domain = self.decision_entry(id)?.domain;
        let col = id.column(member)?;
        domain
            .disabled(1, lo.as_slice(), hi.as_slice(), &[true])
            .map_err(|_| AlgebraError::Shape)?;
        let limits = Arc::make_mut(&mut self.bounds);
        if lo.is_none() && hi.is_none() {
            limits.remove(&col);
        } else {
            limits.insert(col, (lo, hi));
        }
        self.changed();
        Ok(())
    }

    /// Re-select through the handle to follow the source. Arithmetic or
    /// a retained selection uses the immutable values read at this point.
    pub fn rows(&self, id: &RelationId, positions: Vec<usize>) -> Result<Affine, AlgebraError> {
        self.relation(id)?.batch.take(positions)
    }

    /// Replace complete normalized rows at distinct local positions.
    /// Omitted rows and their positions stay intact. The replacement may
    /// refer to other registered families and may change sparsity.
    pub fn merge(
        &mut self,
        id: &RelationId,
        positions: &[usize],
        incoming: Affine,
    ) -> Result<(), AlgebraError> {
        let relation = self.relation(id)?;
        if positions.len() != incoming.len() {
            return Err(AlgebraError::Shape);
        }
        incoming.origins.validate(self)?;
        let mut batch = relation.batch.clone();
        let map = batch.origins.extend(&incoming.origins)?;
        let mut seen = BTreeSet::new();
        let mut edits = Vec::with_capacity(positions.len());
        for (&i, mut row) in positions.iter().zip(incoming.values()) {
            if i >= batch.len() || !seen.insert(relation.start + i) {
                return Err(AlgebraError::Index);
            }
            self.translate(&mut row, &incoming.origins, &map)?;
            edits.push((i, row));
        }
        if !edits.is_empty() {
            batch.replace_rows(edits);
            self.publish_rows(id, batch);
        }
        Ok(())
    }

    fn publish_rows(&mut self, id: &RelationId, batch: Affine) {
        self.relations[id.slot].batch = batch;
        if self.compiled.is_some() {
            self.pending.insert(id.slot);
        }
        self.generation += 1;
    }

    fn translate(
        &self,
        row: &mut crate::Row,
        origins: &Origins,
        map: &BTreeMap<usize, usize>,
    ) -> Result<(), AlgebraError> {
        validate_row(row, true)?;
        for term in &mut row.terms {
            let (slot, member) = self
                .columns
                .locate(term.column)
                .ok_or(AlgebraError::Index)?;
            if !origins.contains(term.owner, slot) || member != term.member {
                return Err(AlgebraError::Index);
            }
            term.owner = *map.get(&term.owner).ok_or(AlgebraError::Index)?;
        }
        Ok(())
    }

    /// Replace the complete family, dropping omitted coordinates. Keep its
    /// handle and encounter order, adjusting all following row numbers.
    pub fn overwrite(
        &mut self,
        id: &RelationId,
        batch: Affine,
        owners: &[&DecisionId],
        sense: Sense,
    ) -> Result<(), AlgebraError> {
        self.relation(id)?;
        self.validate(&batch, owners, true)?;
        self.install_relation(id.slot, batch.into_declaration()?, sense, false)
    }

    pub(super) fn install_relation(
        &mut self,
        slot: usize,
        batch: Affine,
        sense: Sense,
        bound: bool,
    ) -> Result<(), AlgebraError> {
        if slot == self.relations.len() {
            self.append_relation(batch, sense, bound)?;
            return Ok(());
        }
        let old = self.relations.get(slot).ok_or(AlgebraError::Index)?;
        if old.batch.len() != batch.len() {
            self.resize_after(slot, batch.len())?;
        }
        let target = &mut self.relations[slot];
        target.bound = bound;
        target.sense = sense;
        target.batch = batch;
        self.changed();
        Ok(())
    }

    fn resize_after(&mut self, slot: usize, length: usize) -> Result<(), AlgebraError> {
        let old = &self.relations[slot];
        let mut start = old
            .start
            .checked_add(length)
            .ok_or(AlgebraError::Overflow)?;
        let tail = &self.relations[slot + 1..];
        tail.iter()
            .try_fold(start, |n, r| n.checked_add(r.batch.len()))
            .ok_or(AlgebraError::Overflow)?;
        for relation in &mut self.relations[slot + 1..] {
            relation.start = start;
            start += relation.batch.len();
        }
        Ok(())
    }
}
