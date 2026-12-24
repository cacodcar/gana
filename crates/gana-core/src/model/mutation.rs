//! Mixed writes are staged against one revision. The sparse compiler
//! validates the final grouped coefficients before publishing the revision.

use super::*;

impl Model {
    /// The closure may return handles to newly registered families. Publish
    /// them and the assembled solver data together, only on success.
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
        };
        let result = apply(&mut staged)?;
        staged.compile()?;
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
            token: Arc::new(()),
            generation: current.generation + 1,
            slot: id.slot,
        };
        self.columns = next.registry;
        let family = &mut self.decisions[id.slot];
        family.earlier.push(family.id.token.clone());
        family.id = grown.clone();
        self.compiled = None;
        Ok(grown)
    }

    /// A same-width redeclaration retains physical references in existing
    /// rows, discards overrides and revokes all former membership handles.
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
            token: Arc::new(()),
            generation: 0,
            ..current.clone()
        };
        Arc::make_mut(&mut self.bounds).retain(|&col, _| {
            self.columns
                .locate(col)
                .is_some_and(|(slot, _)| slot != id.slot)
        });
        self.decisions[id.slot] = Family {
            id: next.clone(),
            domain,
            earlier: Vec::new(),
        };
        self.compiled = None;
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
        self.compiled = None;
        Ok(())
    }

    /// Re-select through the handle to follow the source. Arithmetic or
    /// a retained selection uses the immutable values read at this point.
    pub fn rows(&self, id: &RelationId, positions: Vec<usize>) -> Result<Affine, AlgebraError> {
        self.relation(id)?.batch.take(positions)
    }

    pub fn set_rhs(
        &mut self,
        id: &RelationId,
        row: usize,
        rhs: Number,
    ) -> Result<(), AlgebraError> {
        finite(rhs)?;
        let batch = &self.relation(id)?.batch;
        let value = rhs.multiply(Number::Integer(-1))?;
        if row >= batch.len() {
            return Err(AlgebraError::Index);
        }
        // A different offset breaks coefficient-only refresh lineage.
        let rows = batch.values().enumerate().map(|(i, mut item)| {
            if i == row {
                item.offset = value;
            }
            Ok(item)
        });
        self.relations[id.slot].batch = Affine::from_rows(rows)?;
        self.compiled = None;
        Ok(())
    }

    /// Costs refer to source occurrences, before grouping repeated columns.
    pub fn set_cost(&mut self, term: usize, value: Number) -> Result<(), AlgebraError> {
        finite(value)?;
        let (batch, _) = self.objective.as_mut().ok_or(AlgebraError::Index)?;
        let next = batch.with_coefficient(0, term, value)?;
        for (_, c) in next.costs(0)?.grouped()? {
            finite(c)?;
        }
        *batch = next;
        self.compiled = None;
        Ok(())
    }

    pub fn set_offset(&mut self, value: Number) -> Result<(), AlgebraError> {
        finite(value)?;
        let (batch, _) = self.objective.as_mut().ok_or(AlgebraError::Index)?;
        *batch = batch.with_offsets(vec![value])?;
        self.compiled = None;
        Ok(())
    }
}
