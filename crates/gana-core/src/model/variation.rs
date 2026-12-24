//! Independent theta columns affect normalized RHS values, decision prices
//! or the additive offset. Only a fully substituted point has solver inputs.

use super::*;
use crate::{affine_storage::ColumnSums, PackedNumbers};

#[derive(Clone, Copy)]
pub enum Effect<'a> {
    Rhs(&'a RelationId, usize),
    Price(&'a DecisionId, usize),
    Offset,
}

#[derive(Default)]
struct Effects {
    rhs: BTreeMap<usize, ColumnSums>,
    prices: BTreeMap<usize, ColumnSums>,
    offset: ColumnSums,
}

pub struct ParametricFormulation {
    base: Formulation,
    domain: Vec<(f64, f64)>,
    effects: Effects,
}

impl Model {
    /// Theta IDs are positions in this domain, independent of the physical
    /// decision order. Repeated entries group before point substitution.
    pub fn parametric(
        &mut self,
        domain: Vec<(f64, f64)>,
        terms: &[(Effect<'_>, usize, Number)],
    ) -> Result<ParametricFormulation, AlgebraError> {
        if domain
            .iter()
            .any(|&(lo, hi)| !lo.is_finite() || !hi.is_finite() || lo > hi)
        {
            return Err(AlgebraError::Shape);
        }
        let mut effects = Effects::default();
        for &(target, column, value) in terms {
            if column >= domain.len() {
                return Err(AlgebraError::Index);
            }
            finite(value)?;
            effects.target(self, target)?.add(column, value)?;
        }
        effects.validate()?;
        Ok(ParametricFormulation {
            base: self.compile()?,
            domain,
            effects,
        })
    }
}

impl Effects {
    fn target(
        &mut self,
        model: &Model,
        target: Effect<'_>,
    ) -> Result<&mut ColumnSums, AlgebraError> {
        match target {
            Effect::Rhs(id, row) => {
                let relation = model.relation(id)?;
                if row >= relation.batch.len() {
                    return Err(AlgebraError::Index);
                }
                Ok(self.rhs.entry(relation.start + row).or_default())
            }
            Effect::Price(id, member) => {
                model.decision_entry(id)?;
                Ok(self.prices.entry(id.column(member)?).or_default())
            }
            Effect::Offset => Ok(&mut self.offset),
        }
    }

    fn validate(&self) -> Result<(), AlgebraError> {
        for row in self
            .rhs
            .values()
            .chain(self.prices.values())
            .chain([&self.offset])
        {
            for &(_, value) in &row.entries {
                finite(value)?;
            }
        }
        Ok(())
    }
}

/// Shared by sparse formulations and the dense fixed-axis solver boundary.
/// Keep exact integer products through accumulation and add the intercept last.
pub fn substitute(
    base: Number,
    terms: impl Iterator<Item = (Number, Number)>,
) -> Result<Number, AlgebraError> {
    let mut change = None;
    for (slope, coordinate) in terms {
        let product = slope.multiply(coordinate)?;
        change = Some(match change {
            None => product,
            Some(previous) => Number::checked_add(previous, product)?,
        });
    }
    let value = match change {
        None => base,
        Some(delta) => base.checked_add(delta)?,
    };
    finite(value)?;
    Ok(value)
}

impl ParametricFormulation {
    /// Preserve the captured declarations, even after their model changes.
    pub fn at(&self, point: &[Number]) -> Result<Formulation, AlgebraError> {
        self.check_point(point)?;
        let apply = |terms: &ColumnSums| {
            substitute(
                Number::Integer(0),
                terms.entries.iter().map(|&(j, c)| (c, point[j])),
            )
        };
        let costs = self
            .effects
            .prices
            .iter()
            .map(|(&column, row)| Ok((column, apply(row)?)))
            .collect::<Result<Vec<_>, AlgebraError>>()?;
        let offset = apply(&self.effects.offset)?;
        self.base.fixed(self.rhs(point)?, costs, offset)
    }

    fn check_point(&self, point: &[Number]) -> Result<(), AlgebraError> {
        if self.domain.len() != point.len() {
            return Err(AlgebraError::Shape);
        }
        for (&(lo, hi), &v) in self.domain.iter().zip(point) {
            finite(v)?;
            if !(lo..=hi).contains(&v.real()) {
                return Err(AlgebraError::InvalidScale);
            }
        }
        Ok(())
    }

    fn rhs(&self, point: &[Number]) -> Result<Arc<PackedNumbers>, AlgebraError> {
        let original = &self.base.matrix().rhs;
        if self.effects.rhs.is_empty() {
            return Ok(original.clone());
        }
        let mut result = PackedNumbers::default();
        for (i, b) in original.iter().enumerate() {
            let value = match self.effects.rhs.get(&i) {
                None => b,
                Some(row) => substitute(b, row.entries.iter().map(|&(j, c)| (c, point[j])))?,
            };
            result.push(value);
        }
        Ok(Arc::new(result))
    }
}
