//! Read a scalar objective without materializing its variables or expression row.

use super::Rows;
use crate::{AlgebraError, Number, Row};
use std::collections::HashMap;
use std::sync::{Arc, OnceLock};

/// An affine row has one offset and one cost per occurrence, before grouping.
/// The iterator borrows the captured storage for the duration of a single read.
pub struct Costs<'a> {
    pub offset: Number,
    pub terms: Box<dyn ExactSizeIterator<Item = (usize, Number)> + 'a>,
}

impl<'a> Costs<'a> {
    fn from_row(row: &'a Row, shift: usize) -> Self {
        Self {
            offset: row.offset,
            terms: Box::new(
                row.terms
                    .iter()
                    .map(move |t| (t.column + shift, t.coefficient)),
            ),
        }
    }

    /// Keep first occurrence order, including explicit zeros after cancellation.
    /// Consecutive runs and adjacent duplicates require no position table.
    pub fn grouped(self) -> Result<Vec<(usize, Number)>, AlgebraError> {
        let mut sums = ColumnSums::default();
        for (column, value) in self.terms {
            sums.add(column, value)?;
        }
        Ok(sums.entries)
    }
}

/// One column space within an objective or a parameter-dependent row.
#[derive(Default)]
pub(crate) struct ColumnSums {
    pub(crate) entries: Vec<(usize, Number)>,
    positions: Option<HashMap<usize, usize>>,
}

impl ColumnSums {
    pub(crate) fn add(&mut self, column: usize, value: Number) -> Result<(), AlgebraError> {
        let Self { entries, positions } = self;
        if let Some((last, cost)) = entries.last_mut() {
            if column == *last {
                *cost = cost.checked_add(value)?;
                return Ok(());
            }
            if positions.is_none() && column < *last {
                *positions = Some(entries.iter().enumerate().map(|(i, e)| (e.0, i)).collect());
            }
        }
        let next = entries.len();
        let slot = positions
            .as_mut()
            .map_or(next, |index| *index.entry(column).or_insert(next));
        if slot == next {
            entries.push((column, Number::Integer(0)));
        }
        entries[slot].1 = entries[slot].1.checked_add(value)?;
        Ok(())
    }
}

impl Rows {
    /// A selected row uses its storage position, independent of the output rank.
    pub(crate) fn costs(&self, n: usize) -> Option<Costs<'_>> {
        match self {
            Self::Selected(source) => source.costs(n).ok(),
            Self::Packed(rows) => {
                if n >= rows.offsets.len() {
                    return None;
                }
                let range = rows.starts.at(n)..rows.starts.at(n + 1);
                Some(Costs {
                    offset: rows.offsets.at(n),
                    terms: Box::new(range.map(|i| (rows.columns.at(i), rows.coefficients.at(i)))),
                })
            }
            Self::Shifted { base, offset, .. } => {
                let mut costs = base.costs(n)?;
                costs.offset = *offset;
                Some(costs)
            }
            Self::Edited { base, changes } => changes
                .get(&n)
                .map_or_else(|| base.costs(n), |row| Some(Costs::from_row(row, 0))),
            Self::Indexed { template, ids, .. } => (n < ids.columns.len()).then(|| Costs {
                offset: template.offset,
                terms: Box::new(std::iter::once((
                    ids.columns.at(n),
                    template.terms[0].coefficient,
                ))),
            }),
            Self::Pattern {
                templates,
                stride,
                len,
                ..
            } => (n < *len).then(|| Costs::from_row(&templates[n / stride % templates.len()], n)),
        }
    }

    /// Repeated shifts refer directly to the original scalar. Remapped owners
    /// or a scalar selected from a larger batch use ordinary row arithmetic.
    pub(crate) fn shifted(
        self: &Arc<Self>,
        owners: &[usize],
        amount: Number,
        subtract: bool,
    ) -> Result<Option<Self>, AlgebraError> {
        let (base, start) = match self.as_ref() {
            Self::Shifted { base, offset, .. } => (base, *offset),
            Self::Packed(rows) if rows.offsets.len() == 1 => (self, rows.offsets.at(0)),
            _ => return Ok(None),
        };
        let Self::Packed(rows) = base.as_ref() else {
            return Ok(None);
        };
        if rows.columns.is_empty()
            || owners.len() <= rows.max_owner
            || owners
                .iter()
                .enumerate()
                .any(|(slot, &owner)| slot != owner)
        {
            return Ok(None);
        }
        let delta = if subtract {
            amount.multiply(Number::Integer(-1))?
        } else {
            amount
        };
        Ok(Some(Self::Shifted {
            base: base.clone(),
            offset: start.checked_add(delta)?,
            exposed: OnceLock::new(),
        }))
    }
}
