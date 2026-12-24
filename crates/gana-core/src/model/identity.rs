//! Compact declaration provenance for standalone model expressions.
//! An expression carries an identity per contributing family, never per member.
//! Untyped sparse payloads stay available to external registration adapters.

use super::*;

#[derive(Clone, Debug, Default)]
pub(crate) struct Origins(Arc<[(usize, DecisionId)]>);

impl Origins {
    pub(super) fn of(id: &DecisionId) -> Self {
        Self(Arc::new([(0, id.clone())]))
    }

    pub(crate) fn combine(
        &self,
        other: &Self,
        maps: (&[usize], &[usize]),
    ) -> Result<Self, AlgebraError> {
        if self.0.is_empty() && other.0.is_empty() {
            return Ok(self.clone());
        }
        let mut next = Vec::new();
        for (source, map) in [(self, maps.0), (other, maps.1)] {
            for (owner, id) in &*source.0 {
                let new = *map.get(*owner).ok_or(AlgebraError::Index)?;
                Self::add(&mut next, new, id);
            }
        }
        Ok(Self(next.into()))
    }

    pub(crate) fn project(&self, shifts: &[Option<usize>], slots: &[usize]) -> Self {
        Self(
            self.0
                .iter()
                .filter_map(|(owner, id)| shifts.get(*owner)?.map(|_| (slots[*owner], id.clone())))
                .collect(),
        )
    }

    pub(crate) fn splice(&self, incoming: &Self, owners: &[usize]) -> Result<Self, AlgebraError> {
        let mut next = self.0.to_vec();
        for (owner, id) in &*incoming.0 {
            Self::add(
                &mut next,
                *owners.get(*owner).ok_or(AlgebraError::Index)?,
                id,
            );
        }
        Ok(Self(next.into()))
    }

    fn add(next: &mut Vec<(usize, DecisionId)>, owner: usize, id: &DecisionId) {
        if !next
            .iter()
            .any(|(i, prior)| *i == owner && Arc::ptr_eq(&prior.identity, &id.identity))
        {
            next.push((owner, id.clone()));
        }
    }

    /// Only the declarations already installed in this model follow an
    /// explicit same-family domain transition. Copies retain the old identity.
    pub(super) fn redeclare(&mut self, next: &DecisionId) {
        if self.0.iter().any(|(_, id)| id.slot == next.slot) {
            for (_, id) in Arc::make_mut(&mut self.0) {
                if id.slot == next.slot {
                    *id = next.clone();
                }
            }
        }
    }

    pub(super) fn validate(&self, model: &Model) -> Result<(), AlgebraError> {
        for (_, id) in &*self.0 {
            model.decision_entry(id)?;
        }
        Ok(())
    }

    pub(super) fn check_terms(
        &self,
        terms: &[crate::Term],
        owners: &[&DecisionId],
    ) -> Result<(), AlgebraError> {
        for term in terms {
            let owner = owners.get(term.owner).ok_or(AlgebraError::Index)?;
            if !self.contains(term.owner, owner.slot) || term.column != owner.column(term.member)? {
                return Err(AlgebraError::Index);
            }
        }
        Ok(())
    }

    pub(super) fn contains(&self, owner: usize, slot: usize) -> bool {
        self.0.iter().any(|(i, id)| *i == owner && id.slot == slot)
    }
}

impl Origins {
    /// Translate new row-local owner numbers into this relation's namespace.
    pub(super) fn extend(
        &mut self,
        incoming: &Self,
    ) -> Result<BTreeMap<usize, usize>, AlgebraError> {
        let mut map = BTreeMap::new();
        let mut next = self.0.to_vec();
        for (i, id) in &*incoming.0 {
            let slot = match next.iter().find(|(_, value)| value.slot == id.slot) {
                Some((slot, _)) => *slot,
                None => match next.iter().map(|(slot, _)| slot).max() {
                    Some(last) => last.checked_add(1).ok_or(AlgebraError::Overflow)?,
                    None => 0,
                },
            };
            if map
                .insert(*i, slot)
                .is_some_and(|previous| previous != slot)
            {
                return Err(AlgebraError::Index);
            }
            Self::add(&mut next, slot, id);
        }
        self.0 = next.into();
        Ok(map)
    }
}
