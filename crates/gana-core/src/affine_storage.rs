//! Packed immutable coefficients; ordinary rows are reconstructed only on demand.

use crate::{AlgebraError, Number, Row, Term};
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
                .map(|value| match value {
                    Number::Integer(value) => (value as u128, true),
                    Number::Real(value) => (value.to_bits() as u128, false),
                })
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
}

/// Store row boundaries and ordered occurrences, without per-row term allocations.
#[derive(Debug)]
pub(crate) struct PackedRows {
    starts: Vec<usize>,
    identities: Vec<[usize; 3]>,
    coefficients: NumberBuffer,
    offsets: NumberBuffer,
    exposed: OnceLock<Box<[OnceLock<Row>]>>,
}

impl PackedRows {
    pub(crate) fn new(
        rows: impl ExactSizeIterator<Item = Result<Row, AlgebraError>>,
    ) -> Result<Self, AlgebraError> {
        let len = rows.len();
        let mut starts = Vec::with_capacity(len + 1);
        let mut offsets = Vec::with_capacity(len);
        let mut identities = Vec::with_capacity(len);
        let mut coefficients = Vec::with_capacity(len);
        starts.push(0);
        for row in rows {
            let row = row?;
            offsets.push(row.offset);
            for term in row.terms {
                identities.push([term.owner, term.member, term.column]);
                coefficients.push(term.coefficient);
            }
            starts.push(identities.len());
        }
        identities.shrink_to_fit();
        Ok(Self {
            starts,
            identities,
            coefficients: NumberBuffer::new(coefficients),
            offsets: NumberBuffer::new(offsets),
            exposed: OnceLock::new(),
        })
    }

    /// Decode one detached row for internal arithmetic, without retaining it.
    pub(crate) fn value(&self, n: usize) -> Option<Row> {
        let span = *self.starts.get(n)?..*self.starts.get(n + 1)?;
        let terms = span
            .map(|position| {
                let [owner, member, column] = self.identities[position];
                Term {
                    owner,
                    member,
                    column,
                    coefficient: self.coefficients.at(position),
                }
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
