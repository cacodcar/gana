//! Declaration order, bound rows and solver projections share column identities.
use crate::{AlgebraError, Indices, Number, PackedNumbers, PackedSparse, Reduction, SolverColumns};
use std::sync::Arc;

pub struct RowLayout {
    /// Original family ID and exclusive end, in the same order as the CSR.
    pub groups: Vec<(usize, usize, bool)>,
    pub inequalities: usize,
    pub ordinary: usize,
}

impl RowLayout {
    /// Explicit nonnegativity rows follow ordinary inequalities and equalities.
    pub fn new(groups: &[(usize, bool, bool)], height: usize) -> Result<Self, AlgebraError> {
        let mut ordered = Vec::with_capacity(groups.len());
        let mut ends = [0; 3];
        let mut count = 0usize;
        for (kind, end) in ends.iter_mut().enumerate() {
            for (i, &(len, leq, nn)) in groups.iter().enumerate() {
                let category = if nn { 2 } else { usize::from(!leq) };
                if category == kind {
                    count = count.checked_add(len).ok_or(AlgebraError::Overflow)?;
                    ordered.push((i, count, leq));
                }
            }
            *end = count;
        }
        if count != height {
            return Err(AlgebraError::Shape);
        }
        Ok(Self {
            groups: ordered,
            inequalities: ends[0],
            ordinary: ends[1],
        })
    }

    pub fn window(&self, equality: bool) -> (usize, usize) {
        if equality {
            (self.inequalities, self.ordinary)
        } else {
            (0, self.inequalities)
        }
    }
}

pub type BoundRow = (usize, f64, f64);
pub type Endpoints = (Vec<f64>, Vec<f64>);

/// Compact one-entry rows in declaration order, lower before upper.
pub fn bound_rows(lo: &[f64], hi: &[f64]) -> Result<Vec<BoundRow>, AlgebraError> {
    if lo.len() != hi.len() {
        return Err(AlgebraError::Shape);
    }
    let mut rows = Vec::new();
    for (j, (&lower, &upper)) in lo.iter().zip(hi).enumerate() {
        if lower.is_finite() {
            rows.push((j, -1., -lower));
        }
        if upper.is_finite() {
            rows.push((j, 1., upper));
        }
    }
    Ok(rows)
}

pub fn nonnegative_columns(flags: &[u8]) -> impl Iterator<Item = usize> + '_ {
    flags
        .iter()
        .enumerate()
        .filter(|(_, flag)| **flag & 1 != 0)
        .map(|(j, _)| j)
}

pub fn nonnegative_rows(flags: &[u8]) -> Vec<BoundRow> {
    nonnegative_columns(flags).map(|j| (j, -1., 0.)).collect()
}

impl Reduction {
    pub fn declared(flags: &[u8]) -> Endpoints {
        let value = Self::new(flags, 0);
        (value.lower, value.upper)
    }

    /// Budget limits are independent of frontend object sizes.
    pub fn detailed(height: usize, width: usize, terms: usize) -> bool {
        height <= 8192 && width <= 65536 && terms <= 65536
    }

    pub fn retained(width: usize, removed: &[usize]) -> Result<Vec<usize>, AlgebraError> {
        let mut skip = vec![false; width];
        for &i in removed {
            let slot = skip.get_mut(i).ok_or(AlgebraError::Index)?;
            if *slot {
                return Err(AlgebraError::Index);
            }
            *slot = true;
        }
        Ok((0..width).filter(|&j| !skip[j]).collect())
    }

    pub fn select(lo: &[f64], hi: &[f64], ids: &[usize]) -> Result<Endpoints, AlgebraError> {
        if lo.len() != hi.len() || ids.iter().any(|&j| j >= lo.len()) {
            return Err(AlgebraError::Shape);
        }
        Ok(ids.iter().map(|&j| (lo[j], hi[j])).unzip())
    }
}

/// Check a detached CSR before any indexing or solver calls.
impl PackedSparse {
    pub fn from_parts(
        columns: usize,
        data: Vec<Number>,
        indices: Vec<usize>,
        indptr: Vec<usize>,
        rhs: Vec<Number>,
    ) -> Result<Self, AlgebraError> {
        check_parts(columns, rhs.len(), data.len(), &indices, &indptr)?;
        let mut a = PackedNumbers::default();
        let mut b = PackedNumbers::default();
        for v in data {
            a.push(v);
        }
        for v in rhs {
            b.push(v);
        }
        Ok(Self {
            columns,
            data: a.share(),
            rhs: Arc::new(b),
            indices: compact(indices),
            indptr: compact(indptr),
            history: Default::default(),
        })
    }
}

fn check_parts(
    columns: usize,
    height: usize,
    entries: usize,
    indices: &[usize],
    indptr: &[usize],
) -> Result<(), AlgebraError> {
    if indices.len() != entries
        || indptr.len() != height.checked_add(1).ok_or(AlgebraError::Overflow)?
        || indptr.first() != Some(&0)
        || indptr.last() != Some(&entries)
        || indptr.windows(2).any(|p| p[0] > p[1])
    {
        return Err(AlgebraError::Shape);
    }
    if indices.iter().any(|&j| j >= columns) {
        return Err(AlgebraError::Index);
    }
    Ok(())
}

fn compact(ids: Vec<usize>) -> Arc<Indices> {
    let mut result = Indices::zeros(ids.len());
    for (i, j) in ids.into_iter().enumerate() {
        result.set(i, j);
    }
    Arc::new(result)
}

impl SolverColumns {
    pub fn prefixes(
        kinds: &[u8],
        used: impl IntoIterator<Item = usize>,
        bounded: bool,
    ) -> Result<Vec<u8>, AlgebraError> {
        let mut active = vec![u8::from(bounded); kinds.len()];
        for j in used {
            *active.get_mut(j).ok_or(AlgebraError::Index)? = 1;
        }
        for (&kind, label) in kinds.iter().zip(&mut active) {
            if *label != 0 {
                *label = if kind == b'B' { b'X' } else { b'V' };
            }
        }
        Ok(active)
    }

    pub fn selection(&self) -> Option<Vec<i32>> {
        let identity = self.ids.len() == self.width()
            && self.ids.iter().enumerate().all(|(i, &id)| i == id as usize);
        (!identity).then(|| self.ids.clone())
    }

    /// Older binary declarations can require explicit BV records in MPS.
    pub fn direct_bounds(kinds: &[u8], lower: &[f64], upper: &[f64]) -> bool {
        kinds.len() == lower.len()
            && kinds.len() == upper.len()
            && kinds
                .iter()
                .zip(lower)
                .zip(upper)
                .all(|((&kind, &lo), &hi)| {
                    kind != b'B' || (lo <= hi && Self::binary_bounds(lo, hi) == (lo, hi))
                })
    }

    /// Encode the subset of {0,1} still allowed after a domain edit.
    pub fn binary_bounds(lo: f64, hi: f64) -> (f64, f64) {
        match (lo <= 0. && 0. <= hi, lo <= 1. && 1. <= hi) {
            (true, true) => (0., 1.),
            (true, false) => (0., 0.),
            (false, true) => (1., 1.),
            (false, false) => (1., 0.),
        }
    }
}

/// Column-major traversal retaining shared numeric storage.
pub struct ColumnView {
    inner: Arc<PackedSparse>,
    order: ColumnOrder,
}

impl ColumnView {
    pub fn new(inner: Arc<PackedSparse>, rows: Vec<usize>) -> Result<Self, AlgebraError> {
        let order = ColumnOrder::new(inner.columns, &inner.indices, &inner.indptr, rows)?;
        Ok(Self { inner, order })
    }

    pub fn entries(
        &self,
        column: usize,
    ) -> Result<impl Iterator<Item = (usize, Number)> + '_, AlgebraError> {
        Ok(self
            .order
            .entries(column)?
            .map(|(row, pos)| (row, self.inner.data.at(pos))))
    }
}

/// Traverse a detached CSR without converting arbitrary precision entries to doubles.
pub struct ColumnOrder {
    starts: Vec<usize>,
    rows: Indices,
    positions: Indices,
}
impl ColumnOrder {
    pub fn detached(
        columns: usize,
        height: usize,
        entries: usize,
        indices: Vec<usize>,
        indptr: Vec<usize>,
        rows: Vec<usize>,
    ) -> Result<Self, AlgebraError> {
        check_parts(columns, height, entries, &indices, &indptr)?;
        Self::new(columns, &compact(indices), &compact(indptr), rows)
    }

    fn new(
        columns: usize,
        indices: &Indices,
        indptr: &Indices,
        rows: Vec<usize>,
    ) -> Result<Self, AlgebraError> {
        let width = columns.checked_add(1).ok_or(AlgebraError::Overflow)?;
        let mut starts = vec![0usize; width];
        for row in &rows {
            let span = Self::span(indptr, *row)?;
            for position in span {
                starts[indices.at(position) + 1] += 1;
            }
        }
        for n in 1..starts.len() {
            starts[n] += starts[n - 1];
        }
        let mut next = starts[..columns].to_vec();
        let mut row_ids = Indices::zeros(starts[columns]);
        let mut positions = Indices::zeros(starts[columns]);
        for row in rows {
            for position in Self::span(indptr, row)? {
                let column = indices.at(position);
                row_ids.set(next[column], row);
                positions.set(next[column], position);
                next[column] += 1;
            }
        }
        Ok(Self {
            starts,
            rows: row_ids,
            positions,
        })
    }

    fn span(indptr: &Indices, row: usize) -> Result<std::ops::Range<usize>, AlgebraError> {
        if row >= indptr.len() - 1 {
            return Err(AlgebraError::Index);
        }
        Ok(indptr.at(row)..indptr.at(row + 1))
    }

    pub fn entries(
        &self,
        column: usize,
    ) -> Result<impl Iterator<Item = (usize, usize)> + '_, AlgebraError> {
        if column >= self.starts.len() - 1 {
            return Err(AlgebraError::Index);
        }
        Ok((self.starts[column]..self.starts[column + 1])
            .map(|n| (self.rows.at(n), self.positions.at(n))))
    }
}

/// Domain checks for contiguous leaves. Owners and labels stay in the frontend.
pub struct Families {
    flags: Vec<u8>,
    lower: Vec<f64>,
    upper: Vec<f64>,
}
impl Families {
    pub fn new(flags: Vec<u8>, lower: Vec<f64>, upper: Vec<f64>) -> Result<Self, AlgebraError> {
        if flags.len() != lower.len() || upper.len() != lower.len() {
            return Err(AlgebraError::Shape);
        }
        Ok(Self {
            flags,
            lower,
            upper,
        })
    }
    pub fn fixed(&self, start: usize, end: usize, used: bool) -> bool {
        start < end
            && end <= self.flags.len()
            && (start..end)
                .all(|i| self.lower[i] == self.upper[i] && (!used || self.lower[i] == 0.))
    }
    /// Dropping an alias cannot relax the retained domain.
    pub fn alias(
        &self,
        target: (usize, usize),
        source: (usize, usize),
        batch: &crate::Affine,
    ) -> bool {
        let (i, end) = target;
        let (j, stop) = source;
        if end > self.flags.len()
            || stop > self.flags.len()
            || end.checked_sub(i) != Some(batch.len())
            || stop.checked_sub(j) != Some(batch.len())
        {
            return false;
        }
        self.contains(i, j, batch.len()) && batch.identity(i, j)
    }
    fn contains(&self, i: usize, j: usize, len: usize) -> bool {
        (0..len).all(|k| {
            self.flags[i + k] == self.flags[j + k]
                && self.lower[i + k] <= self.lower[j + k]
                && self.upper[i + k] >= self.upper[j + k]
        })
    }
    pub fn project(&self, removed: &[(usize, usize)]) -> Result<Endpoints, AlgebraError> {
        let mut next = 0;
        let mut lo = Vec::new();
        let mut hi = Vec::new();
        for &(i, end) in removed {
            if i < next || end < i || end > self.flags.len() {
                return Err(AlgebraError::Index);
            }
            lo.extend_from_slice(&self.lower[next..i]);
            hi.extend_from_slice(&self.upper[next..i]);
            next = end;
        }
        lo.extend_from_slice(&self.lower[next..]);
        hi.extend_from_slice(&self.upper[next..]);
        Ok((lo, hi))
    }
}

use crate::{ExactEquations, ExactRows, ObjectiveSense, Scalar};
/// Read either CSR representation without first converting its buffers to lists.
pub enum Axis<'a> {
    Packed(&'a PackedSparse),
    Exact(&'a ExactRows),
}
impl Axis<'_> {
    pub(crate) fn len(&self) -> usize {
        match self {
            Self::Packed(m) => m.rhs.len(),
            Self::Exact(m) => m.shape().0,
        }
    }
    pub(crate) fn row(&self, i: usize) -> (Vec<(usize, Scalar)>, Scalar) {
        match self {
            Self::Packed(m) => {
                let terms = (m.indptr.at(i)..m.indptr.at(i + 1))
                    .map(|k| (m.indices.at(k), m.data.at(k).into()))
                    .collect();
                (terms, m.rhs.at(i).into())
            }
            Self::Exact(m) => {
                let (data, indices, indptr) = m.parts();
                let terms = (indptr[i]..indptr[i + 1])
                    .map(|k| (indices[k], data[k].clone()))
                    .collect();
                (terms, m.rhs()[i].clone())
            }
        }
    }
    pub fn equations(
        &self,
        theta: Option<Self>,
        reasons: &[u8],
    ) -> Result<ExactEquations, AlgebraError> {
        if reasons.len() != self.len() || theta.as_ref().is_some_and(|m| m.len() != self.len()) {
            return Err(AlgebraError::Shape);
        }
        let mut rows = ExactEquations::new();
        for (i, &code) in reasons.iter().enumerate() {
            if code != 0 {
                continue;
            }
            let (x, b) = self.row(i);
            let mut terms = Vec::new();
            signed_terms(&mut terms, x, false)?;
            if let Some(t) = &theta {
                signed_terms(&mut terms, t.row(i).0, true)?;
            }
            rows.insert(i, (terms, b));
        }
        Ok(rows)
    }
}
fn signed_terms(
    output: &mut Vec<(isize, Scalar)>,
    input: Vec<(usize, Scalar)>,
    theta: bool,
) -> Result<(), AlgebraError> {
    for (j, a) in input {
        if a.equivalent(&Scalar::Small(0)) {
            continue;
        }
        let id = isize::try_from(j).map_err(|_| AlgebraError::Index)?;
        output.push(if theta {
            (!id, a.orient(ObjectiveSense::Maximize))
        } else {
            (id, a)
        });
    }
    Ok(())
}

pub fn domain_flags(kinds: &[u8], nn: &[u8]) -> Vec<u8> {
    kinds
        .iter()
        .zip(nn)
        .map(|(&kind, &flag)| {
            flag | match kind {
                b'B' => 6,
                b'I' => 2,
                _ => 0,
            }
        })
        .collect()
}

/// MPLP models require physical continuous columns, including priced accounts.
pub fn continuous(flags: &[u8]) -> bool {
    flags.iter().all(|v| v & 6 == 0)
}
