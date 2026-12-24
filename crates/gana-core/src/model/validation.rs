//! Validate only new or changed rows during registration. Numeric validation
//! must not construct a solver matrix, materialize projected columns, or
//! reinterpret a theta column as a decision with the same physical number.

use super::*;

impl Declarations {
    pub(super) fn validate_changes(
        &self,
        width: usize,
        previous: Option<&Self>,
    ) -> Result<(), AlgebraError> {
        self.validate(width)?;
        self.check_bounds()?;
        finite(self.offset)?;
        self.costs
            .iter()
            .try_for_each(|&(_, value)| finite(value))?;
        self.check_objective(width, previous)?;
        let compatible = previous.filter(|old| old.parameters == self.parameters);
        for (index, (batch, _)) in self.relations.iter().enumerate() {
            let prior = compatible.and_then(|d| d.relations.get(index));
            self.check_batch(index, batch, width, prior.map(|(a, _)| a))?;
        }
        Ok(())
    }

    fn check_bounds(&self) -> Result<(), AlgebraError> {
        if let Some((lower, upper)) = &self.bounds {
            for (&lo, &hi) in lower.iter().zip(upper) {
                if lo.is_nan()
                    || hi.is_nan()
                    || lo > hi
                    || lo == f64::INFINITY
                    || hi == f64::NEG_INFINITY
                {
                    return Err(AlgebraError::InvalidScale);
                }
            }
        }
        if let Some((_, _, Some(tables))) = &self.parameters {
            if tables.len() != self.relations.len() {
                return Err(AlgebraError::Shape);
            }
        }
        Ok(())
    }

    fn check_objective(&self, width: usize, previous: Option<&Self>) -> Result<(), AlgebraError> {
        if let Some(goal) = &self.goal {
            if previous
                .and_then(|d| d.goal.as_ref())
                .is_some_and(|prior| goal.identifies(prior))
            {
                return Ok(());
            }
            for (column, value) in goal.costs(0)?.grouped()? {
                if column >= width {
                    return Err(AlgebraError::Index);
                }
                finite(value)?;
            }
        }
        Ok(())
    }

    fn check_batch(
        &self,
        index: usize,
        batch: &Affine,
        width: usize,
        previous: Option<&Affine>,
    ) -> Result<(), AlgebraError> {
        if let Some(old) = previous {
            if batch.identifies(old) {
                return Ok(());
            }
            if let Some(edits) = batch.coefficient_edits(old) {
                for i in edits.into_iter().filter(|&i| i < batch.len()) {
                    self.check_row(index, &batch.value(i)?, width)?;
                }
                return Ok(());
            }
        }
        self.check_all(index, batch, width)
    }

    fn check_all(&self, index: usize, batch: &Affine, width: usize) -> Result<(), AlgebraError> {
        // For uniform declarations every member advances by one. The last
        // row bounds the columns and all rows have identical arithmetic.
        if self.parameters.is_none() && !batch.is_empty() && batch.prototype().is_some() {
            return self.check_row(index, &batch.value(batch.len() - 1)?, width);
        }
        for row in batch.values() {
            self.check_row(index, &row, width)?;
        }
        Ok(())
    }

    fn check_row(&self, index: usize, row: &crate::Row, width: usize) -> Result<(), AlgebraError> {
        if let Some((cols, masks, lookup)) = &self.parameters {
            finite(row.offset)?;
            row.offset.multiply(Number::Integer(-1))?;
            let map = lookup.as_ref().map(|m| m[index].as_slice());
            let (a, f) = row.split((width, *cols), &masks[index], map)?;
            for (_, value) in a.entries.into_iter().chain(f.entries) {
                finite(value)?;
            }
        } else {
            if row.terms.iter().any(|t| t.column >= width) {
                return Err(AlgebraError::Index);
            }
            validate_row(row, true)?;
        }
        Ok(())
    }
}

impl Affine {
    /// Check finite data and repeated-column sums before binding anonymous
    /// parameters. Theta owners have their own member spaces at this point.
    pub fn validate(&self, theta: Option<&[bool]>, relation: bool) -> Result<(), AlgebraError> {
        let check = |row: &crate::Row| match theta {
            Some(mask) => validate_unbound(row, mask, relation),
            None => validate_row(row, relation),
        };
        if let Some(first) = self.prototype() {
            return check(first);
        }
        self.values().try_for_each(|row| check(&row))
    }
}

fn validate_unbound(row: &crate::Row, theta: &[bool], relation: bool) -> Result<(), AlgebraError> {
    finite(row.offset)?;
    if relation {
        row.offset.multiply(Number::Integer(-1))?;
    }
    let mut sums = BTreeMap::new();
    for term in &row.terms {
        finite(term.coefficient)?;
        let key = if *theta.get(term.owner).ok_or(AlgebraError::Index)? {
            (Some(term.owner), term.member)
        } else {
            (None, term.column)
        };
        let sum = sums.entry(key).or_insert(Number::Integer(0));
        *sum = sum.checked_add(term.coefficient)?;
        finite(*sum)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn preflight_separates_anonymous_theta_and_decision_columns() {
        let x = Affine::consecutive(0, 0, 1)
            .unwrap()
            .with_coefficient(0, 0, Number::Real(f64::MAX))
            .unwrap();
        let pair = x.combine(&x, (&[0], &[1]), "add").unwrap();
        assert_eq!(pair.validate(None, true), Err(AlgebraError::InvalidScale));
        assert_eq!(pair.validate(Some(&[false, true]), true), Ok(()));
        assert_eq!(pair.validate(Some(&[true, true]), true), Ok(()));
        assert_eq!(
            pair.validate(Some(&[false]), false),
            Err(AlgebraError::Index)
        );
        let invalid = Affine::constants(vec![Number::Real(f64::NAN)]);
        assert_eq!(
            invalid.validate(None, false),
            Err(AlgebraError::InvalidScale)
        );
    }
}
