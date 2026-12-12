//! Packed immutable coefficients; ordinary rows are reconstructed only on demand.

use crate::{AlgebraError, Indices, Number, PackedNumbers, Row, Term};
use std::sync::OnceLock;

/// Homogeneous batches retain number kinds without paying enum padding per value.
#[derive(Debug)]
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
    fn identical(a: Number, b: Number) -> bool {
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

/// Consecutive one-term rows share one exact coefficient and offset.
/// Inspection by reference lazily creates stable rows, as for packed storage.
#[derive(Debug)]
pub(crate) enum Rows {
    Packed(PackedRows),
    Run {
        first: Row,
        len: usize,
        exposed: OnceLock<Box<[OnceLock<Row>]>>,
    },
}

impl Rows {
    pub(crate) fn run(first: Row, len: usize) -> Self {
        Self::Run {
            first,
            len,
            exposed: OnceLock::new(),
        }
    }

    pub(crate) fn value(&self, n: usize) -> Option<Row> {
        match self {
            Self::Packed(rows) => rows.value(n),
            Self::Run { first, len, .. } => {
                if n >= *len {
                    return None;
                }
                let mut row = first.clone();
                row.terms[0].member += n;
                row.terms[0].column += n;
                Some(row)
            }
        }
    }

    pub(crate) fn get(&self, n: usize) -> Option<&Row> {
        match self {
            Self::Packed(rows) => rows.get(n),
            Self::Run { len, exposed, .. } => {
                if n >= *len {
                    return None;
                }
                let cache = exposed.get_or_init(|| (0..*len).map(|_| OnceLock::new()).collect());
                Some(cache[n].get_or_init(|| self.value(n).expect("validated run")))
            }
        }
    }
}

/// Store row boundaries and ordered occurrences, without per-row term allocations.
#[derive(Debug)]
pub(crate) struct PackedRows {
    starts: Indices,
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
        let mut owners = Indices::zeros(0);
        let mut members = Indices::zeros(0);
        let mut columns = Indices::zeros(0);
        let mut offsets = PackedNumbers::default();
        let mut coefficients = PackedNumbers::default();
        for (i, row) in rows.enumerate() {
            let row = row?;
            offsets.push(row.offset);
            for term in row.terms {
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
            owners,
            members,
            columns,
            coefficients,
            offsets,
            exposed: OnceLock::new(),
        })
    }

    /// Decode one detached row for internal arithmetic, without retaining it.
    pub(crate) fn value(&self, n: usize) -> Option<Row> {
        if n >= self.offsets.len() {
            return None;
        }
        let terms = (self.starts.at(n)..self.starts.at(n + 1))
            .map(|position| Term {
                owner: self.owners.at(position),
                member: self.members.at(position),
                column: self.columns.at(position),
                coefficient: self.coefficients.at(position),
            })
            .collect();
        Some(Row {
            terms,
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
