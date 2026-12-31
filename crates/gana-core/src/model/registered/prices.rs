//! Pair price columns before making any change to the accepted generation.
use super::RegisteredModel;
use crate::UnitPrice;
use std::collections::HashMap;

#[derive(Debug, PartialEq)]
pub enum PriceError {
    Nonfinite,
    Dimensions,
    Conflict,
    Stale,
}

type Binding = (usize, usize, f64);

/// A single theta broadcasts. All other operands retain their selected order.
fn pair<'a>(
    accounts: &'a [usize],
    quantities: &'a [usize],
    thetas: &'a [usize],
    scale: f64,
) -> Result<impl Iterator<Item = UnitPrice> + 'a, PriceError> {
    if !scale.is_finite() {
        return Err(PriceError::Nonfinite);
    }
    if quantities.len() != accounts.len() || (thetas.len() != 1 && thetas.len() != accounts.len()) {
        return Err(PriceError::Dimensions);
    }
    Ok(accounts
        .iter()
        .zip(quantities)
        .zip(thetas.iter().cycle())
        .map(move |((&a, &q), &t)| (a, q, t, scale)))
}

impl RegisteredModel {
    /// Return only new bindings, in declaration order. The host keeps the
    /// public record table for serialization. Price edits change the policy
    /// projection without changing the underlying decision or theta CSR.
    pub fn register_prices(
        &mut self,
        expected: u64,
        columns: (&[usize], &[usize], &[usize]),
        scale: f64,
        existing: &[UnitPrice],
    ) -> Result<Vec<UnitPrice>, PriceError> {
        let next = self
            .check_generation(expected)
            .map_err(|_| PriceError::Stale)?;
        let entries = pair(columns.0, columns.1, columns.2, scale)?;
        let mut seen: HashMap<usize, Binding> = existing
            .iter()
            .map(|&(a, q, t, k)| (a, (q, t, k)))
            .collect();
        let mut fresh = Vec::new();
        for (a, q, t, k) in entries {
            match seen.insert(a, (q, t, k)) {
                Some(old) if old != (q, t, k) => return Err(PriceError::Conflict),
                Some(_) => (),
                None => fresh.push((a, q, t, k)),
            }
        }
        if !fresh.is_empty() {
            self.model.generation = next;
        }
        Ok(fresh)
    }
}
