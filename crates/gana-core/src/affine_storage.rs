//! Packed immutable coefficients; ordinary rows are reconstructed only on demand.

mod objective;
pub(crate) use objective::ColumnSums;
pub use objective::Costs;

use crate::{AlgebraError, Indices, Number, PackedNumbers, Row, Term};
use std::collections::HashMap;
use std::sync::{Arc, OnceLock};

/// Homogeneous batches retain number kinds without paying enum padding per value.
#[derive(Clone, Debug)]
pub enum NumberBuffer {
    Uniform(Number, usize),
    Integers(Vec<i128>),
    Reals(Vec<f64>),
    Mixed {
        values: Vec<u128>,
        integers: Vec<bool>,
    },
}

impl NumberBuffer {
    pub fn new(values: Vec<Number>) -> Self {
        if let Some(first) = values.first().copied() {
            if values.iter().all(|value| Self::identical(first, *value)) {
                return Self::Uniform(first, values.len());
            }
        }
        if values.iter().all(|n| matches!(n, Number::Integer(_))) {
            Self::Integers(
                values
                    .into_iter()
                    .map(|n| match n {
                        Number::Integer(value) => value,
                        _ => unreachable!(),
                    })
                    .collect(),
            )
        } else if values.iter().all(|n| matches!(n, Number::Real(_))) {
            Self::Reals(values.into_iter().map(Number::real).collect())
        } else {
            let (values, integers) = values
                .into_iter()
                .map(|value| (value.bits(), matches!(value, Number::Integer(_))))
                .unzip();
            Self::Mixed { values, integers }
        }
    }

    /// Bit identity preserves signed zeros and NaN payloads as well as number kinds.
    pub(crate) fn identical(a: Number, b: Number) -> bool {
        match (a, b) {
            (Number::Integer(a), Number::Integer(b)) => a == b,
            (Number::Real(a), Number::Real(b)) => a.to_bits() == b.to_bits(),
            _ => false,
        }
    }

    pub fn at(&self, n: usize) -> Number {
        match self {
            Self::Uniform(value, len) => {
                assert!(n < *len);
                *value
            }
            Self::Integers(values) => Number::Integer(values[n]),
            Self::Reals(values) => Number::Real(values[n]),
            Self::Mixed { values, integers } => {
                if integers[n] {
                    Number::Integer(values[n] as i128)
                } else {
                    Number::Real(f64::from_bits(values[n] as u64))
                }
            }
        }
    }
    /// Count values without decoding their numeric representation.
    pub fn len(&self) -> usize {
        match self {
            Self::Uniform(_, len) => *len,
            Self::Integers(values) => values.len(),
            Self::Reals(values) => values.len(),
            Self::Mixed { values, .. } => values.len(),
        }
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Traverse exact values in insertion order.
    pub fn iter(&self) -> impl ExactSizeIterator<Item = Number> + '_ {
        (0..self.len()).map(|n| self.at(n))
    }

    /// Count reserved numeric buffers, excluding headers and allocator overhead.
    pub fn reserved_bytes(&self) -> usize {
        match self {
            Self::Uniform(_, _) => 0,
            Self::Integers(values) => values.capacity() * size_of::<i128>(),
            Self::Reals(values) => values.capacity() * size_of::<f64>(),
            Self::Mixed { values, integers } => {
                values.capacity() * size_of::<u128>() + integers.capacity()
            }
        }
    }

    /// Change one entry, promoting only this block when its kind changes.
    pub(crate) fn set(&mut self, n: usize, value: Number) {
        match (self, value) {
            (Self::Integers(v), Number::Integer(x)) => v[n] = x,
            (Self::Reals(v), Number::Real(x)) => v[n] = x,
            (Self::Mixed { values, integers }, x) => {
                values[n] = x.bits();
                integers[n] = matches!(x, Number::Integer(_));
            }
            (block, x) => {
                let mut entries: Vec<_> = block.iter().collect();
                entries[n] = x;
                *block = Self::new(entries);
            }
        }
    }

    /// Expand a constant run only when its exact numeric representation changes.
    pub(crate) fn append(&mut self, value: Number) {
        if let Self::Uniform(first, count) = self {
            if Self::identical(*first, value) {
                *count += 1;
                return;
            }
            *self = match *first {
                Number::Integer(x) => Self::Integers(expand_run(x, *count)),
                Number::Real(x) => Self::Reals(expand_run(x, *count)),
            };
        }
        match (self, value) {
            (Self::Integers(v), Number::Integer(x)) => v.push(x),
            (Self::Reals(v), Number::Real(x)) => v.push(x),
            (buffer, x) => buffer.append_mixed(x),
        }
    }

    fn append_mixed(&mut self, value: Number) {
        if !matches!(self, Self::Mixed { .. }) {
            // Keep geometric growth aligned with the power-of-two block size.
            let capacity = (self.len() + 1).next_power_of_two();
            let mut values = Vec::with_capacity(capacity);
            let mut integers = Vec::with_capacity(capacity);
            for number in self.iter() {
                values.push(number.bits());
                integers.push(matches!(number, Number::Integer(_)));
            }
            *self = Self::Mixed { values, integers };
        }
        if let Self::Mixed { values, integers } = self {
            values.push(value.bits());
            integers.push(matches!(value, Number::Integer(_)));
        }
    }
}

/// Reserve the next slot without doubling a nearly full constant block.
fn expand_run<T: Copy>(value: T, count: usize) -> Vec<T> {
    let mut values = Vec::with_capacity((count + 1).next_power_of_two());
    values.resize(count, value);
    values
}

impl Number {
    fn bits(self) -> u128 {
        match self {
            Self::Integer(n) => n as u128,
            Self::Real(x) => x.to_bits() as u128,
        }
    }
}

/// Nonconsecutive members may have independent global column numbers after growth.
#[derive(Debug)]
pub(crate) struct Identities {
    pub(crate) members: Indices,
    pub(crate) columns: Indices,
}

/// Rows whose terms all advance by one member and column per position
/// share a prototype. A projected weight can repeat several prototypes,
/// e.g. once per hour across sites, or once per block for transposed axes.
#[derive(Debug)]
pub(crate) enum Rows {
    Packed(PackedRows),
    /// A selection installed as a new declaration, preserving local positions.
    Selected(crate::Affine),
    /// A fixed charge changes one offset. The base is always a packed scalar.
    Shifted {
        base: Arc<Rows>,
        offset: Number,
        exposed: OnceLock<Box<[OnceLock<Row>]>>,
    },
    Edited {
        base: Arc<Rows>,
        changes: HashMap<usize, Arc<Row>>,
    },
    Indexed {
        template: Row,
        ids: Arc<Identities>,
        exposed: OnceLock<Box<[OnceLock<Row>]>>,
    },
    Pattern {
        templates: Box<[Row]>,
        stride: usize,
        len: usize,
        exposed: OnceLock<Box<[OnceLock<Row>]>>,
    },
}

impl Rows {
    /// Keep one flat index of changed rows. Prior versions retain their own
    /// index, while both the base and unchanged replacements stay shared.
    pub(crate) fn with_row(self: &Arc<Self>, n: usize, row: Row) -> Self {
        self.with_rows(std::iter::once((n, row)))
    }

    pub(crate) fn with_rows(self: &Arc<Self>, edits: impl Iterator<Item = (usize, Row)>) -> Self {
        let (base, mut changes) = match self.as_ref() {
            Self::Edited { base, changes } => (base.clone(), changes.clone()),
            _ => (self.clone(), HashMap::new()),
        };
        changes.extend(edits.map(|(n, row)| (n, Arc::new(row))));
        Self::Edited { base, changes }
    }

    pub(crate) fn run(first: Row, len: usize) -> Self {
        Self::pattern(vec![first], 1, len)
    }

    pub(crate) fn pattern(templates: Vec<Row>, stride: usize, len: usize) -> Self {
        debug_assert!(stride > 0 && !templates.is_empty());
        Self::Pattern {
            templates: templates.into_boxed_slice(),
            stride,
            len,
            exposed: OnceLock::new(),
        }
    }

    /// Only an unweighted or uniformly scaled family has a single prototype.
    pub(crate) fn uniform(&self) -> Option<(&Row, usize)> {
        match self {
            Self::Pattern { templates, len, .. } if templates.len() == 1 => {
                Some((&templates[0], *len))
            }
            _ => None,
        }
    }

    pub(crate) fn single(&self) -> Option<(&Row, usize)> {
        self.uniform().filter(|(row, _)| row.terms.len() == 1)
    }

    pub(crate) fn indexed(template: Row, ids: Arc<Identities>) -> Self {
        debug_assert_eq!(template.terms.len(), 1);
        debug_assert_eq!(ids.members.len(), ids.columns.len());
        Self::Indexed {
            template,
            ids,
            exposed: OnceLock::new(),
        }
    }

    /// A scalar changes the coefficient and offset but preserves both ID streams.
    pub(crate) fn scalar_template(&self) -> Option<&Row> {
        match self {
            Self::Indexed { template, .. } => Some(template),
            _ => self.single().map(|(row, _)| row),
        }
    }

    pub(crate) fn replace_template(&self, row: Row) -> Self {
        match self {
            Self::Indexed { ids, .. } => Self::indexed(row, ids.clone()),
            Self::Pattern { len, .. } => Self::run(row, *len),
            _ => unreachable!("only single-term templates support scalar replacement"),
        }
    }

    pub(crate) fn value(&self, n: usize) -> Option<Row> {
        let mut terms = match self {
            Self::Selected(source) => return source.value(n).ok(),
            Self::Packed(rows) => return rows.value(n),
            Self::Shifted { base, offset, .. } => {
                let mut row = base.value(n)?;
                row.offset = *offset;
                return Some(row);
            }
            Self::Edited { base, changes } => {
                return changes
                    .get(&n)
                    .map_or_else(|| base.value(n), |row| Some(row.as_ref().clone()))
            }
            Self::Indexed { .. } => Vec::with_capacity(1),
            Self::Pattern { templates, .. } => Vec::with_capacity(templates[0].terms.len()),
        };
        let offset = self.append(n, &mut terms)?;
        Some(Row { terms, offset })
    }

    /// Append directly to the final group without allocating a row per input.
    /// Indexed terms read both identities at the selected local position.
    pub(crate) fn append(&self, n: usize, terms: &mut Vec<Term>) -> Option<Number> {
        match self {
            Self::Selected(source) => source.append_terms(n, terms).ok(),
            Self::Edited { base, changes } => {
                let Some(row) = changes.get(&n) else {
                    return base.append(n, terms);
                };
                terms.extend_from_slice(&row.terms);
                Some(row.offset)
            }
            Self::Shifted { base, offset, .. } => {
                base.append(n, terms)?;
                Some(*offset)
            }
            Self::Packed(rows) => {
                terms.extend(rows.terms(n)?);
                Some(rows.offsets.at(n))
            }
            Self::Indexed { template, ids, .. } => {
                if n >= ids.members.len() {
                    return None;
                }
                terms.push(Term {
                    member: ids.members.at(n),
                    column: ids.columns.at(n),
                    ..template.terms[0]
                });
                Some(template.offset)
            }
            Self::Pattern {
                templates,
                stride,
                len,
                ..
            } => {
                if n >= *len {
                    return None;
                }
                let row = &templates[n / stride % templates.len()];
                terms.extend(row.terms.iter().map(|term| Term {
                    member: term.member + n,
                    column: term.column + n,
                    ..*term
                }));
                Some(row.offset)
            }
        }
    }

    pub(crate) fn get(&self, n: usize) -> Option<&Row> {
        match self {
            Self::Selected(source) => source.row(n).ok(),
            Self::Packed(rows) => rows.get(n),
            Self::Shifted { exposed, .. } => self.cached(n, 1, exposed),
            Self::Edited { base, changes } => {
                changes.get(&n).map(Arc::as_ref).or_else(|| base.get(n))
            }
            Self::Indexed { ids, exposed, .. } => self.cached(n, ids.members.len(), exposed),
            Self::Pattern { len, exposed, .. } => self.cached(n, *len, exposed),
        }
    }

    fn cached<'a>(
        &'a self,
        n: usize,
        len: usize,
        exposed: &'a OnceLock<Box<[OnceLock<Row>]>>,
    ) -> Option<&'a Row> {
        if n >= len {
            return None;
        }
        let cache = exposed.get_or_init(|| (0..len).map(|_| OnceLock::new()).collect());
        Some(cache[n].get_or_init(|| self.value(n).expect("validated row")))
    }
}

/// Store row boundaries and ordered occurrences, without per-row term allocations.
#[derive(Debug)]
pub(crate) struct PackedRows {
    starts: Indices,
    max_owner: usize,
    owners: Indices,
    members: Indices,
    columns: Indices,
    coefficients: PackedNumbers,
    offsets: PackedNumbers,
    exposed: OnceLock<Box<[OnceLock<Row>]>>,
}

impl PackedRows {
    pub(crate) fn new(
        rows: impl ExactSizeIterator<Item = Result<Row, AlgebraError>>,
    ) -> Result<Self, AlgebraError> {
        let len = rows.len();
        let mut starts = Indices::zeros(len + 1);
        let mut max_owner = 0;
        let mut owners = Indices::zeros(0);
        let mut members = Indices::zeros(0);
        let mut columns = Indices::zeros(0);
        let mut offsets = PackedNumbers::default();
        let mut coefficients = PackedNumbers::default();
        for (i, row) in rows.enumerate() {
            let row = row?;
            offsets.push(row.offset);
            for term in row.terms {
                max_owner = max_owner.max(term.owner);
                owners.push(term.owner);
                members.push(term.member);
                columns.push(term.column);
                coefficients.push(term.coefficient);
            }
            starts.set(i + 1, columns.len());
        }
        owners.compact();
        members.compact();
        columns.compact();
        Ok(Self {
            starts,
            max_owner,
            owners,
            members,
            columns,
            coefficients,
            offsets,
            exposed: OnceLock::new(),
        })
    }

    fn terms(&self, n: usize) -> Option<impl ExactSizeIterator<Item = Term> + '_> {
        if n >= self.offsets.len() {
            return None;
        }
        Some(
            (self.starts.at(n)..self.starts.at(n + 1)).map(|position| Term {
                owner: self.owners.at(position),
                member: self.members.at(position),
                column: self.columns.at(position),
                coefficient: self.coefficients.at(position),
            }),
        )
    }

    /// Decode one detached row for internal arithmetic, without retaining it.
    pub(crate) fn value(&self, n: usize) -> Option<Row> {
        Some(Row {
            terms: self.terms(n)?.collect(),
            offset: self.offsets.at(n),
        })
    }

    /// Explicit Rust row reads retain stable reference identity across selections.
    pub(crate) fn get(&self, n: usize) -> Option<&Row> {
        let len = self.starts.len() - 1;
        if n >= len {
            return None;
        }
        let exposed = self
            .exposed
            .get_or_init(|| (0..len).map(|_| OnceLock::new()).collect());
        Some(exposed[n].get_or_init(|| self.value(n).expect("validated packed row")))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[cfg(target_pointer_width = "64")]
    fn independent_identity_widths_and_numeric_blocks() {
        let high = u32::MAX as usize + 9;
        let rows = PackedRows::new((0..4098).map(|i| {
            Ok(Row {
                terms: vec![Term {
                    owner: 3,
                    member: if i == 4095 { high } else { i },
                    column: i,
                    coefficient: if i == 4096 {
                        Number::Real(-0.0)
                    } else {
                        Number::Integer(1 << 100)
                    },
                }],
                offset: Number::Integer(0),
            })
        }))
        .unwrap();
        assert!(matches!(rows.owners, Indices::Narrow(_)));
        assert!(matches!(rows.members, Indices::Wide(_)));
        assert!(matches!(rows.columns, Indices::Narrow(_)));
        assert_eq!(rows.value(4095).unwrap().terms[0].member, high);
        assert_eq!(rows.value(4094).unwrap().terms[0].member, 4094);
        assert_eq!(
            rows.value(4097).unwrap().terms[0].coefficient,
            Number::Integer(1 << 100)
        );
        assert!(rows.value(4096).unwrap().terms[0]
            .coefficient
            .real()
            .is_sign_negative());
        assert!(rows.value(4098).is_none());
    }
}
