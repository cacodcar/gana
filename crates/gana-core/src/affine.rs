//! Immutable affine batches. Arithmetic never calls Python or creates members.

mod alignment;
#[cfg(test)]
mod edit_tests;
#[cfg(test)]
mod irregular_tests;
#[cfg(test)]
mod objective_tests;
pub(crate) mod offset;
#[cfg(test)]
mod pattern_tests;

use crate::{
    affine_storage::{Identities, PackedRows, Rows},
    Indices, Selector, StorageError,
};
use std::collections::HashMap;
use std::sync::Arc;

/// Preserve integer arithmetic until overflow asks the frontend to fall back.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Number {
    Integer(i128),
    Real(f64),
}

/// Unsupported sizes and integer overflow are recoverable frontend fallbacks.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum AlgebraError {
    Overflow,
    Shape,
    Nonlinear,
    InvalidScale,
    ZeroDivisor,
    Index,
}

/// Resolve one selected parameter position for a projected scaling operation.
pub(crate) fn factor_index(
    position: usize,
    digits: &[(usize, Vec<usize>)],
) -> Result<usize, AlgebraError> {
    digits.iter().try_fold(0usize, |index, (stride, offsets)| {
        if *stride == 0 || offsets.is_empty() {
            return Err(AlgebraError::Shape);
        }
        index
            .checked_add(offsets[position / stride % offsets.len()])
            .ok_or(AlgebraError::Index)
    })
}

impl Number {
    /// Convert only when Python would mix an integer with a floating value.
    pub fn real(self) -> f64 {
        match self {
            Self::Integer(value) => value as f64,
            Self::Real(value) => value,
        }
    }

    /// Keep exact integer addition; never silently narrow an overflowing result.
    pub fn checked_add(self, other: Self) -> Result<Self, AlgebraError> {
        match (self, other) {
            (Self::Integer(a), Self::Integer(b)) => a
                .checked_add(b)
                .map(Self::Integer)
                .ok_or(AlgebraError::Overflow),
            _ => Ok(Self::Real(self.real() + other.real())),
        }
    }

    /// Preserve Python's integer-versus-real product semantics.
    pub fn multiply(self, other: Self) -> Result<Self, AlgebraError> {
        match (self, other) {
            (Self::Integer(a), Self::Integer(b)) => a
                .checked_mul(b)
                .map(Self::Integer)
                .ok_or(AlgebraError::Overflow),
            _ => Ok(Self::Real(self.real() * other.real())),
        }
    }
}

/// An occurrence retains owner-local identity and the global solver column.
#[derive(Clone, Debug, PartialEq)]
pub struct Term {
    pub owner: usize,
    pub member: usize,
    pub column: usize,
    pub coefficient: Number,
}

/// A row stores its ordinary additive offset (the negative of legacy F.B).
#[derive(Clone, Debug, PartialEq)]
pub struct Row {
    pub terms: Vec<Term>,
    pub offset: Number,
}

impl Row {
    /// Scale a detached row while translating source-owner slots once per term.
    fn scaled(&self, factor: Number, owners: &[usize]) -> Result<Self, AlgebraError> {
        let mut terms = Vec::with_capacity(self.terms.len());
        for term in &self.terms {
            terms.push(Term {
                owner: *owners.get(term.owner).ok_or(AlgebraError::Index)?,
                coefficient: factor.multiply(term.coefficient)?,
                ..term.clone()
            });
        }
        Ok(Self {
            terms,
            offset: factor.multiply(self.offset)?,
        })
    }

    /// Append terms without dropping repeated or cancelled variable occurrences.
    fn plus(mut self, other: Self) -> Result<Self, AlgebraError> {
        self.offset = self.offset.checked_add(other.offset)?;
        if self.terms.is_empty() {
            self.terms = other.terms;
        } else {
            self.terms.reserve_exact(other.terms.len());
            self.terms.extend(other.terms);
        }
        Ok(self)
    }
}

pub type PublicRow = (Vec<(usize, usize, crate::Scalar)>, crate::Scalar);

/// Clones share immutable rows; each new operation owns only its resulting batch.
#[derive(Clone, Debug)]
pub struct Affine {
    rows: Arc<Rows>,
    selection: Selector,
    pub(crate) origins: crate::model::Origins,
}

impl Affine {
    pub(crate) fn identifies(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.rows, &other.rows) && self.selection == other.selection
    }
    /// Retain a validated batch without an expression interning cache.
    pub fn new(rows: Vec<Row>) -> Self {
        Self::from_rows(rows.into_iter().map(Ok)).expect("explicit rows are valid")
    }

    /// Pack completed rows incrementally so temporary row buffers do not accumulate.
    pub(crate) fn from_rows(
        rows: impl ExactSizeIterator<Item = Result<Row, AlgebraError>>,
    ) -> Result<Self, AlgebraError> {
        let selection = Selector::span(0, 1, rows.len(), rows.len())
            .expect("a complete affine batch is a valid span");
        Ok(Self {
            origins: Default::default(),
            rows: Arc::new(Rows::Packed(PackedRows::new(rows)?)),
            selection,
        })
    }

    /// Encode a contiguous owner span without one identity per occurrence.
    pub fn consecutive(member: usize, column: usize, len: usize) -> Result<Self, AlgebraError> {
        let last = len.saturating_sub(1);
        member.checked_add(last).ok_or(AlgebraError::Index)?;
        column.checked_add(last).ok_or(AlgebraError::Index)?;
        let first = Row {
            terms: vec![Term {
                owner: 0,
                member,
                column,
                coefficient: Number::Integer(1),
            }],
            offset: Number::Integer(0),
        };
        Ok(Self {
            origins: Default::default(),
            rows: Arc::new(Rows::run(first, len)),
            selection: Selector::span(0, 1, len, len).map_err(|_| AlgebraError::Shape)?,
        })
    }

    /// Selections retain the original span and resolve positions through their selector.
    pub fn is_run(&self) -> bool {
        self.rows.single().is_some()
    }

    /// A repeated table of indexed weights over aligned affine terms.
    pub fn is_weighted_pattern(&self) -> bool {
        matches!(self.rows.as_ref(), Rows::Pattern { templates, .. }
            if templates.len() > 1 && templates[0].terms.len() > 1)
    }

    /// Expose the column and exact numeric data without allocating a detached row.
    pub(crate) fn run_entry(&self, n: usize) -> Option<(usize, Number, Number)> {
        let (first, _) = self.rows.single()?;
        let term = &first.terms[0];
        Some((
            term.column + self.selection.at(n).ok()?,
            term.coefficient,
            first.offset,
        ))
    }

    /// Verify a componentwise identity before dropping a leaf family.
    pub fn identity(&self, first: usize, second: usize) -> bool {
        self.values().enumerate().all(|(i, row)| {
            let [a, b] = row.terms.as_slice() else {
                return false;
            };
            let columns = [Some(a.column), Some(b.column)];
            let pair = [first.checked_add(i), second.checked_add(i)];
            row.offset.real() == 0.0
                && a.coefficient.real().abs() == 1.0
                && b.coefficient.real() == -a.coefficient.real()
                && (columns == pair || columns == [pair[1], pair[0]])
        })
    }

    /// Drop zero-valued owners and move each retained owner's global columns.
    pub fn project(&self, shifts: &[Option<usize>]) -> Result<Self, AlgebraError> {
        let mut slots = Vec::with_capacity(shifts.len());
        let mut next = 0;
        for shift in shifts {
            slots.push(next);
            next += usize::from(shift.is_some());
        }
        let transform = |mut row: Row| {
            if row.terms.iter().any(|t| t.owner >= shifts.len()) {
                return Err(AlgebraError::Index);
            }
            row.terms.retain(|t| shifts[t.owner].is_some());
            for term in &mut row.terms {
                let shift = shifts[term.owner].ok_or(AlgebraError::Index)?;
                term.column = term.column.checked_sub(shift).ok_or(AlgebraError::Index)?;
                term.owner = slots[term.owner];
            }
            Ok(row)
        };
        if let Some((first, len)) = self.rows.single() {
            let row = transform(first.clone())?;
            if !row.terms.is_empty() {
                return Ok(Self {
                    origins: self.origins.project(shifts, &slots),
                    rows: Arc::new(Rows::run(row, len)),
                    selection: self.selection.clone(),
                });
            }
        }
        let mut result = Self::from_rows(self.values().map(transform))?;
        result.origins = self.origins.project(shifts, &slots);
        Ok(result)
    }

    /// Build numeric rows, retaining the exact input number kind.
    pub fn constants(values: Vec<Number>) -> Self {
        Self::from_rows(values.into_iter().map(|offset| {
            Ok(Row {
                terms: vec![],
                offset,
            })
        }))
        .expect("numeric rows are valid")
    }

    /// Store one scalar template and two independently sized ID streams.
    pub fn variables(records: Vec<(usize, usize)>) -> Self {
        Self::indexed(records.into_iter().map(Ok)).expect("explicit records are valid")
    }

    pub(crate) fn indexed(
        records: impl ExactSizeIterator<Item = Result<(usize, usize), StorageError>>,
    ) -> Result<Self, StorageError> {
        let len = records.len();
        let mut members = Indices::zeros(len);
        let mut columns = Indices::zeros(len);
        for (n, pair) in records.enumerate() {
            let (member, column) = pair?;
            members.set(n, member);
            columns.set(n, column);
        }
        let template = Row {
            terms: vec![Term {
                owner: 0,
                member: 0,
                column: 0,
                coefficient: Number::Integer(1),
            }],
            offset: Number::Integer(0),
        };
        Ok(Self {
            origins: Default::default(),
            rows: Arc::new(Rows::indexed(
                template,
                Arc::new(Identities { members, columns }),
            )),
            selection: Selector::span(0, 1, len, len)?,
        })
    }

    /// Expose ordered occurrences with the public sign convention. Repeated
    /// members stay distinct, even when their grouped coefficient is zero.
    pub fn public_row(&self, position: usize, theta: &[bool]) -> Result<PublicRow, AlgebraError> {
        use crate::{ObjectiveSense::Maximize, Scalar};
        let row = self.value(position)?;
        let mut terms = Vec::with_capacity(row.terms.len());
        for t in row.terms {
            let mut value = Scalar::from(t.coefficient);
            if *theta.get(t.owner).ok_or(AlgebraError::Index)? {
                value = value.orient(Maximize);
            }
            terms.push((t.owner, t.member, value));
        }
        Ok((terms, Scalar::from(row.offset).orient(Maximize)))
    }

    /// Read selected immutable rows in order without cloning coefficient buffers.
    pub fn rows(&self) -> impl ExactSizeIterator<Item = &Row> {
        (0..self.len()).map(|position| {
            self.row(position)
                .expect("affine selectors are validated at construction")
        })
    }

    /// Traverse detached rows for arithmetic without retaining compatibility buffers.
    pub fn values(&self) -> impl ExactSizeIterator<Item = Row> + '_ {
        (0..self.len()).map(|position| self.value(position).expect("validated affine row"))
    }

    /// Decode local membership against shared packed storage.
    pub fn value(&self, position: usize) -> Result<Row, AlgebraError> {
        let id = self
            .selection
            .at(position)
            .map_err(|_| AlgebraError::Index)?;
        self.rows.value(id).ok_or(AlgebraError::Index)
    }

    /// Project once in occurrence order. Negating a sum after duplicate
    /// columns have been grouped would lose the original ordered row.
    pub fn objective_cost(&self, sense: crate::ObjectiveSense) -> Result<Self, AlgebraError> {
        if self.len() != 1 {
            return Err(AlgebraError::Shape);
        }
        if sense == crate::ObjectiveSense::Minimize {
            return Ok(self.clone());
        }
        self.derived(self.values().map(|mut row| {
            for term in &mut row.terms {
                term.coefficient = term.coefficient.multiply(Number::Integer(-1))?;
            }
            row.offset = row.offset.multiply(Number::Integer(-1))?;
            Ok(row)
        }))
    }

    /// Project one row onto its objective columns and additive offset.
    pub fn costs(&self, position: usize) -> Result<crate::Costs<'_>, AlgebraError> {
        let id = self
            .selection
            .at(position)
            .map_err(|_| AlgebraError::Index)?;
        self.rows.costs(id).ok_or(AlgebraError::Index)
    }

    /// Count selected rows, including repeated occurrences.
    pub fn len(&self) -> usize {
        self.selection.len()
    }

    /// Empty selections remain valid immutable batches.
    pub fn is_empty(&self) -> bool {
        self.selection.is_empty()
    }

    /// Resolve a local row through the validated selector into shared storage.
    pub fn row(&self, position: usize) -> Result<&Row, AlgebraError> {
        let id = self
            .selection
            .at(position)
            .map_err(|_| AlgebraError::Index)?;
        self.rows.get(id).ok_or(AlgebraError::Index)
    }

    /// The model has validated each position and translated its owner slots.
    pub(crate) fn replace_rows(&mut self, edits: Vec<(usize, Row)>) {
        self.rows = Arc::new(self.rows.with_rows(edits.into_iter()));
    }

    /// Replace one occurrence on a root batch, sharing every untouched row.
    /// A selection can repeat a source position, so edits belong on its root.
    pub fn with_coefficient(
        &self,
        position: usize,
        occurrence: usize,
        coefficient: Number,
    ) -> Result<Self, AlgebraError> {
        self.with_coefficients(position, &[(occurrence, coefficient)])
    }

    /// Replace a set of ordered occurrences in one copy of a source row.
    /// The old batch, including any captured expression, remains unchanged.
    pub fn with_coefficients(
        &self,
        position: usize,
        changes: &[(usize, Number)],
    ) -> Result<Self, AlgebraError> {
        if !self.selection.is_full(self.len()) {
            return Err(AlgebraError::Shape);
        }
        let mut row = self.value(position)?;
        for &(occurrence, coefficient) in changes {
            row.terms
                .get_mut(occurrence)
                .ok_or(AlgebraError::Index)?
                .coefficient = coefficient;
        }
        Ok(Self {
            origins: self.origins.clone(),
            rows: Arc::new(self.rows.with_row(position, row)),
            selection: self.selection.clone(),
        })
    }

    /// Replace one public right-hand side without expanding the entire batch.
    pub fn with_rhs(&self, position: usize, rhs: Number) -> Result<Self, AlgebraError> {
        if !self.selection.is_full(self.len()) {
            return Err(AlgebraError::Shape);
        }
        let mut row = self.value(position)?;
        row.offset = rhs.multiply(Number::Integer(-1))?;
        Ok(Self {
            origins: self.origins.clone(),
            rows: Arc::new(self.rows.with_row(position, row)),
            selection: self.selection.clone(),
        })
    }

    /// Give a new declaration independent occurrences for reordered and
    /// repeated selections. Full ordered batches already have that layout.
    pub(crate) fn into_declaration(self) -> Result<Self, AlgebraError> {
        if self.selection.is_full(self.len()) {
            return Ok(self);
        }
        Ok(Self {
            selection: Selector::span(0, 1, self.len(), self.len())
                .map_err(|_| AlgebraError::Shape)?,
            origins: self.origins.clone(),
            rows: Arc::new(Rows::Selected(self)),
        })
    }

    /// Only coefficient writes preserve the root, occurrence order and offsets.
    /// Reject independent replacements, reordered selections and lost edits.
    pub(crate) fn coefficient_edits(&self, previous: &Self) -> Option<Vec<usize>> {
        if !self.selection.is_full(previous.len()) {
            return None;
        }
        if !previous.selection.is_full(self.len()) {
            let Rows::Edited { base, changes } = self.rows.as_ref() else {
                return None;
            };
            let Rows::Selected(source) = base.as_ref() else {
                return None;
            };
            return source
                .identifies(previous)
                .then(|| changes.keys().copied().collect());
        }
        if Arc::ptr_eq(&self.rows, &previous.rows) {
            return Some(Vec::new());
        }
        let Rows::Edited { base, changes } = self.rows.as_ref() else {
            return None;
        };
        if Arc::ptr_eq(base, &previous.rows) {
            return Some(changes.keys().copied().collect());
        }
        let Rows::Edited {
            base: original,
            changes: old,
        } = previous.rows.as_ref()
        else {
            return None;
        };
        if !Arc::ptr_eq(base, original) || !old.keys().all(|key| changes.contains_key(key)) {
            return None;
        }
        Some(
            changes
                .iter()
                .filter_map(|(&id, row)| {
                    (!old.get(&id).is_some_and(|prior| Arc::ptr_eq(prior, row))).then_some(id)
                })
                .collect(),
        )
    }

    /// Share row and term ownership; flatten nested selections into one selector.
    pub fn take(&self, positions: Vec<usize>) -> Result<Self, AlgebraError> {
        let local = Selector::compact(positions, self.len()).map_err(|_| AlgebraError::Index)?;
        self.select(&local)
    }

    /// Compose a compact coordinate selector without expanding its positions.
    pub fn select(&self, local: &Selector) -> Result<Self, AlgebraError> {
        let selection = self
            .selection
            .compose(local)
            .map_err(|_| AlgebraError::Index)?;
        Ok(Self {
            origins: self.origins.clone(),
            rows: self.rows.clone(),
            selection,
        })
    }

    /// Align divisible row counts by consecutive repeats, matching Gana.
    fn aligned(&self, position: usize, total: usize) -> Row {
        self.value(position / (total / self.len()))
            .expect("aligned position is bounded by the validated row count")
    }

    /// Validate both lengths before constructing any output rows.
    fn length(&self, other: &Self) -> Result<usize, AlgebraError> {
        crate::axes::pairing(self.len(), other.len()).map(|(width, _)| width)
    }

    /// Compute one aligned affine operation using mapped owner identities.
    fn combine_row(
        a: &Row,
        b: &Row,
        owners: (&[usize], &[usize]),
        operation: &str,
    ) -> Result<Row, AlgebraError> {
        match operation {
            "add" => a
                .scaled(Number::Integer(1), owners.0)?
                .plus(b.scaled(Number::Integer(1), owners.1)?),
            "sub" => a
                .scaled(Number::Integer(1), owners.0)?
                .plus(b.scaled(Number::Integer(-1), owners.1)?),
            // Theta-left subtraction normalizes to -right + left in Python.
            "rsub" => b
                .scaled(Number::Integer(-1), owners.1)?
                .plus(a.scaled(Number::Integer(1), owners.0)?),
            "mul" => Self::multiply_row(a, b, owners),
            _ => Err(AlgebraError::Nonlinear),
        }
    }

    /// Numeric scaling retains term occurrences and their original order.
    fn multiply_row(a: &Row, b: &Row, owners: (&[usize], &[usize])) -> Result<Row, AlgebraError> {
        if a.terms.is_empty() {
            b.scaled(a.offset, owners.1)
        } else if b.terms.is_empty() {
            a.scaled(b.offset, owners.0)
        } else {
            Err(AlgebraError::Nonlinear)
        }
    }

    /// A scalar operation transforms only the prototype, preserving selection order.
    fn combine_run(
        &self,
        other: &Self,
        owners: (&[usize], &[usize]),
        operation: &str,
    ) -> Result<Option<Self>, AlgebraError> {
        let (run, constant, first, reverse) =
            match (self.rows.scalar_template(), other.rows.scalar_template()) {
                (Some(first), _) if other.len() == 1 => (self, other, first, false),
                (_, Some(first)) if self.len() == 1 => (other, self, first, true),
                _ => return Ok(None),
            };
        let scalar = constant.value(0)?;
        if !scalar.terms.is_empty() {
            return Ok(None);
        }
        let (a, b) = if reverse {
            (&scalar, first)
        } else {
            (first, &scalar)
        };
        let row = Self::combine_row(a, b, owners, operation)?;
        Ok(Some(Self {
            origins: run.origins.clone(),
            rows: Arc::new(run.rows.replace_template(row)),
            selection: run.selection.clone(),
        }))
    }

    /// The same local position must advance every captured term by one.
    /// Selected, reordered and repeated memberships use the packed path.
    pub(crate) fn prototype(&self) -> Option<&Row> {
        let (row, len) = self.rows.uniform()?;
        self.selection.is_full(len).then_some(row)
    }

    fn patterned(&self, templates: Vec<Row>, stride: usize) -> Self {
        Self {
            origins: self.origins.clone(),
            rows: Arc::new(Rows::pattern(templates, stride, self.len())),
            selection: self.selection.clone(),
        }
    }

    /// Compile each used weight once. Keep the general path for irregular
    /// projections or unused digits so errors still occur in encounter order.
    fn weighted_pattern(
        &self,
        factors: &Self,
        digits: &[(usize, Vec<usize>)],
    ) -> Result<Option<Self>, AlgebraError> {
        let (Some(base), [(stride, indices)]) = (self.prototype(), digits) else {
            return Ok(None);
        };
        if indices.len() > self.len() / 2 || indices.len() > self.len() / stride {
            return Ok(None);
        }
        let templates = indices
            .iter()
            .map(|&index| Self::apply_factor(base.clone(), factors.value(index)?))
            .collect::<Result<_, _>>()?;
        Ok(Some(self.patterned(templates, *stride)))
    }

    fn apply_factor(mut row: Row, factor: Row) -> Result<Row, AlgebraError> {
        if !factor.terms.is_empty() {
            return Err(AlgebraError::Nonlinear);
        }
        for term in &mut row.terms {
            term.coefficient = factor.offset.multiply(term.coefficient)?;
        }
        row.offset = factor.offset.multiply(row.offset)?;
        Ok(row)
    }

    /// Scale rows by projected parameter digits without an expanded row selector.
    /// Owner slots are unchanged because numeric factors have no symbolic terms.
    pub fn scale_indexed(
        &self,
        factors: &Self,
        digits: &[(usize, Vec<usize>)],
    ) -> Result<Self, AlgebraError> {
        if digits.is_empty()
            || digits
                .iter()
                .any(|(stride, offsets)| *stride == 0 || offsets.is_empty())
        {
            return Err(AlgebraError::Shape);
        }
        if let Some(batch) = self.weighted_pattern(factors, digits)? {
            return Ok(batch);
        }
        self.derived((0..self.len()).map(|position| {
            let index = factor_index(position, digits)?;
            Self::apply_factor(self.value(position)?, factors.value(index)?)
        }))
    }

    /// Share a reduced expression's packed terms when adding a scalar charge.
    fn shift_scalar(
        &self,
        constant: &Self,
        owners: &[usize],
        subtract: bool,
    ) -> Result<Option<Self>, AlgebraError> {
        let mut amount = constant.costs(0)?;
        if amount.terms.next().is_some() {
            return Ok(None);
        }
        Ok(self
            .rows
            .shifted(owners, amount.offset, subtract)?
            .map(|shifted| Self {
                origins: self.origins.clone(),
                rows: Arc::new(shifted),
                selection: self.selection.clone(),
            }))
    }

    /// A constant on the left can reuse right-hand terms only for addition.
    fn combine_shift(
        &self,
        other: &Self,
        owners: (&[usize], &[usize]),
        operation: &str,
    ) -> Result<Option<Self>, AlgebraError> {
        if self.len() != 1 || other.len() != 1 {
            return Ok(None);
        }
        match operation {
            "sub" => self.shift_scalar(other, owners.0, true),
            "add" => match self.shift_scalar(other, owners.0, false)? {
                None => other.shift_scalar(self, owners.1, false),
                batch => Ok(batch),
            },
            _ => Ok(None),
        }
    }

    /// Perform the complete arithmetic batch within Rust.
    pub fn combine(
        &self,
        other: &Self,
        owners: (&[usize], &[usize]),
        operation: &str,
    ) -> Result<Self, AlgebraError> {
        let mut result = self.combine_values(other, owners, operation)?;
        result.origins = self.origins.combine(&other.origins, owners)?;
        Ok(result)
    }

    fn combine_values(
        &self,
        other: &Self,
        owners: (&[usize], &[usize]),
        operation: &str,
    ) -> Result<Self, AlgebraError> {
        let total = self.length(other)?;
        if let Some(batch) = self.combine_shift(other, owners, operation)? {
            return Ok(batch);
        }
        if let Some(batch) = self.combine_run(other, owners, operation)? {
            return Ok(batch);
        }
        if self.len() == other.len() {
            if let (Some(a), Some(b)) = (self.prototype(), other.prototype()) {
                let first = Self::combine_row(a, b, owners, operation)?;
                return Ok(self.patterned(vec![first], 1));
            }
        }
        let rows = (0..total).map(|position| {
            Self::combine_row(
                &self.aligned(position, total),
                &other.aligned(position, total),
                owners,
                operation,
            )
        });
        Self::from_rows(rows)
    }

    fn derived(
        &self,
        rows: impl ExactSizeIterator<Item = Result<Row, AlgebraError>>,
    ) -> Result<Self, AlgebraError> {
        let mut result = Self::from_rows(rows)?;
        result.origins = self.origins.clone();
        Ok(result)
    }

    /// Reduce exact groups. A nonzero real requests compensated summation.
    pub fn sum(&self, groups: &[Vec<usize>]) -> Result<Self, AlgebraError> {
        let rows = groups
            .iter()
            .map(|group| self.sum_group(group.iter().copied()));
        self.derived(rows)
    }

    /// Sum a Cartesian axis in encounter order without storing position groups.
    pub fn sum_axis(&self, shape: &[usize], axis: usize) -> Result<Self, AlgebraError> {
        let (width, stride) = self.axis_shape(shape, axis)?;
        if width == 1
            && self
                .values()
                .all(|row| matches!(row.offset, Number::Integer(_)))
        {
            return Ok(self.clone());
        }
        let count = if width == 0 { 0 } else { self.len() / width };
        let rows =
            (0..count).map(|group| self.sum_group(Self::axis_positions(group, width, stride)));
        self.derived(rows)
    }

    /// Validate shape before either native or interpreter-assisted reduction.
    pub fn axis_shape(&self, shape: &[usize], axis: usize) -> Result<(usize, usize), AlgebraError> {
        let total = shape
            .iter()
            .try_fold(1usize, |n, size| n.checked_mul(*size))
            .ok_or(AlgebraError::Shape)?;
        if axis >= shape.len() || total != self.len() {
            return Err(AlgebraError::Shape);
        }
        let stride = shape[axis + 1..].iter().product();
        Ok((shape[axis], stride))
    }

    /// Decode one output row's positions, retaining repeated selected occurrences.
    pub fn axis_positions(
        group: usize,
        width: usize,
        stride: usize,
    ) -> impl Iterator<Item = usize> {
        let start = group / stride * width * stride + group % stride;
        (0..width).map(move |n| start + n * stride)
    }

    /// Reduce term occurrences alone when Python must supply numeric offsets.
    pub fn sum_terms(&self, groups: &[Vec<usize>]) -> Result<Self, AlgebraError> {
        self.sum_with_offsets(groups, vec![Number::Integer(0); groups.len()])
    }

    /// Attach interpreter-computed offsets while copying each term only once.
    pub fn sum_with_offsets(
        &self,
        groups: &[Vec<usize>],
        offsets: Vec<Number>,
    ) -> Result<Self, AlgebraError> {
        if groups.len() != offsets.len() {
            return Err(AlgebraError::Shape);
        }
        let rows = groups.iter().zip(offsets).map(|(positions, offset)| {
            let mut terms = self.group_buffer(positions.len())?;
            for position in positions {
                self.append_terms(*position, &mut terms)?;
            }
            Ok(Row { terms, offset })
        });
        self.derived(rows)
    }

    /// Replace offsets after a frontend-compatible numeric reduction.
    pub fn with_offsets(&self, values: Vec<Number>) -> Result<Self, AlgebraError> {
        if values.len() != self.len() {
            return Err(AlgebraError::Shape);
        }
        self.derived(self.values().zip(values).map(|(mut row, offset)| {
            row.offset = offset;
            Ok(row)
        }))
    }

    /// Size the single destination buffer from the uniform term count.
    fn group_buffer(&self, width: usize) -> Result<Vec<Term>, AlgebraError> {
        let mut terms = Vec::new();
        let terms_per_row = match self.rows.as_ref() {
            Rows::Pattern { templates, .. } => templates[0].terms.len(),
            Rows::Indexed { .. } => 1,
            _ => return Ok(terms),
        };
        let count = width
            .checked_mul(terms_per_row)
            .ok_or(AlgebraError::Shape)?;
        terms
            .try_reserve_exact(count)
            .map_err(|_| AlgebraError::Shape)?;
        Ok(terms)
    }

    pub(crate) fn append_terms(
        &self,
        position: usize,
        terms: &mut Vec<Term>,
    ) -> Result<Number, AlgebraError> {
        let id = self
            .selection
            .at(position)
            .map_err(|_| AlgebraError::Index)?;
        self.rows.append(id, terms).ok_or(AlgebraError::Index)
    }

    /// Concatenate a group's sparse occurrences and add exact integer offsets.
    fn sum_group(&self, positions: impl Iterator<Item = usize>) -> Result<Row, AlgebraError> {
        let mut terms = self.group_buffer(positions.size_hint().0)?;
        let mut offset = Number::Integer(0);
        let mut saw_real = false;
        for position in positions {
            let value = self.append_terms(position, &mut terms)?;
            saw_real |= matches!(value, Number::Real(_));
            if saw_real && (value.real() != 0.0 || offset.real() != 0.0) {
                return Err(AlgebraError::Overflow);
            }
            offset = offset.checked_add(value)?;
        }
        Ok(Row { terms, offset })
    }

    /// Accumulate repeated columns in encounter order, including explicit zeros.
    pub fn matrix(&self, position: usize) -> Result<Vec<(usize, Number)>, AlgebraError> {
        self.matrix_for(position, None, Number::Integer(1))
    }

    /// Project owner slots into one column space before accumulating terms.
    ///
    /// Variable and theta columns have independent numbering. The frontend
    /// supplies their owner mask; RHS theta signs are applied per occurrence,
    /// before addition, matching compatibility rows even for repeated columns.
    pub fn matrix_for(
        &self,
        position: usize,
        owners: Option<&[bool]>,
        factor: Number,
    ) -> Result<Vec<(usize, Number)>, AlgebraError> {
        self.matrix_mapped(position, owners, factor, None)
    }

    /// Resolve deferred owner-local IDs only when exporting solver columns.
    /// A missing owner map keeps the captured column of a registered symbol.
    pub fn matrix_mapped(
        &self,
        position: usize,
        owners: Option<&[bool]>,
        factor: Number,
        columns: Option<&[Option<Vec<usize>>]>,
    ) -> Result<Vec<(usize, Number)>, AlgebraError> {
        self.value(position)?.matrix_mapped(owners, factor, columns)
    }
}

impl Row {
    /// Project an already decoded row so compilation can also read its offset.
    pub(crate) fn matrix_mapped(
        &self,
        owners: Option<&[bool]>,
        factor: Number,
        columns: Option<&[Option<Vec<usize>>]>,
    ) -> Result<Vec<(usize, Number)>, AlgebraError> {
        let mut positions = HashMap::new();
        let mut values: Vec<(usize, Number)> = Vec::new();
        for term in &self.terms {
            if let Some(mask) = owners {
                if !*mask.get(term.owner).ok_or(AlgebraError::Index)? {
                    continue;
                }
            }
            let column = term.resolve_column(columns)?;
            let index = *positions.entry(column).or_insert_with(|| {
                values.push((column, Number::Integer(0)));
                values.len() - 1
            });
            values[index].1 = values[index]
                .1
                .checked_add(factor.multiply(term.coefficient)?)?;
        }
        Ok(values)
    }
}

impl Term {
    /// Validate both owner and member before using a late column assignment.
    pub(crate) fn resolve_column(
        &self,
        columns: Option<&[Option<Vec<usize>>]>,
    ) -> Result<usize, AlgebraError> {
        let Some(columns) = columns else {
            return Ok(self.column);
        };
        match columns.get(self.owner).ok_or(AlgebraError::Index)? {
            None => Ok(self.column),
            Some(mapping) => mapping.get(self.member).copied().ok_or(AlgebraError::Index),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    /// Coordinate selectors share rows; compensated offsets need one value per group.
    fn coordinate_selection_and_supplied_offsets_are_checked() {
        let source = Affine::variables((0..6).map(|n| (n, n)).collect());
        let selector = Selector::product(
            vec![
                Selector::indices(vec![1, 0], 2).unwrap(),
                Selector::span(0, 2, 2, 3).unwrap(),
            ],
            vec![2, 3],
        )
        .unwrap();
        let selected = source.select(&selector).unwrap();
        assert!(Arc::ptr_eq(&source.rows, &selected.rows));
        assert_eq!(
            selected
                .rows()
                .map(|r| r.terms[0].column)
                .collect::<Vec<_>>(),
            [3, 5, 0, 2]
        );
        assert!(source.select(&Selector::span(6, 1, 1, 7).unwrap()).is_err());
        let reduced = selected
            .sum_with_offsets(&[vec![3, 1]], vec![Number::Real(1.25)])
            .unwrap();
        assert_eq!(reduced.row(0).unwrap().offset, Number::Real(1.25));
        assert_eq!(
            reduced
                .row(0)
                .unwrap()
                .terms
                .iter()
                .map(|t| t.column)
                .collect::<Vec<_>>(),
            [2, 5]
        );
        assert!(selected.sum_with_offsets(&[vec![0]], vec![]).is_err());
        assert!(selected
            .sum_with_offsets(&[vec![4]], vec![Number::Integer(0)])
            .is_err());
    }

    /// Two columns include a repeated global ID to test accumulation separately.
    fn variables() -> Affine {
        Affine::variables(vec![(4, 7), (9, 7)])
    }

    #[test]
    fn weighted_reduction_preserves_repeated_columns() {
        let weights = Affine::constants(vec![Number::Integer(2), Number::Integer(-5)]);
        let result = weights.combine(&variables(), (&[], &[3]), "mul").unwrap();
        let reduced = result.sum(&[vec![0, 1]]).unwrap();
        assert_eq!(reduced.matrix(0).unwrap(), vec![(7, Number::Integer(-3))]);
        assert_eq!(reduced.row(0).unwrap().terms[1].member, 9);
        assert_eq!(reduced.row(0).unwrap().terms[1].owner, 3);
    }

    #[test]
    fn consecutive_broadcast_and_constants() {
        let weights = Affine::constants(vec![Number::Integer(2), Number::Integer(3)]);
        let values = Affine::variables((0..4).map(|n| (n, n)).collect());
        let scaled = weights.combine(&values, (&[], &[0]), "mul").unwrap();
        let constant = Affine::constants(vec![Number::Integer(7)]);
        let result = scaled.combine(&constant, (&[0], &[]), "sub").unwrap();
        let expected = [2, 2, 3, 3];
        for (row, coefficient) in result.rows().zip(expected) {
            assert_eq!(row.terms[0].coefficient, Number::Integer(coefficient));
            assert_eq!(row.offset, Number::Integer(-7));
        }
    }

    #[test]
    fn cancellation_retains_explicit_zero_columns() {
        let result = variables()
            .combine(&variables(), (&[0], &[0]), "sub")
            .unwrap();
        assert_eq!(result.matrix(1).unwrap(), vec![(7, Number::Integer(0))]);
        assert_eq!(result.row(1).unwrap().terms.len(), 2);
    }

    #[test]
    fn integer_overflow_never_narrows_silently() {
        assert_eq!(
            Number::Integer(i128::MAX).checked_add(Number::Integer(1)),
            Err(AlgebraError::Overflow)
        );
        assert_eq!(
            Number::Integer(i128::MAX).multiply(Number::Integer(2)),
            Err(AlgebraError::Overflow)
        );
        assert_eq!(
            Number::Integer(1 << 60)
                .checked_add(Number::Integer(1))
                .unwrap(),
            Number::Integer((1 << 60) + 1)
        );
    }

    #[test]
    fn mixed_real_arithmetic_matches_python_promotion() {
        assert_eq!(
            Number::Integer(3).multiply(Number::Real(0.5)).unwrap(),
            Number::Real(1.5)
        );
        assert_eq!(
            Number::Real(0.5).checked_add(Number::Integer(2)).unwrap(),
            Number::Real(2.5)
        );
    }

    #[test]
    fn invalid_shapes_and_nonlinearity_are_rejected() {
        let empty = Affine::constants(vec![]);
        assert_eq!(empty.length(&variables()), Err(AlgebraError::Shape));
        let triple = Affine::constants(vec![Number::Integer(1); 3]);
        assert_eq!(triple.length(&variables()), Err(AlgebraError::Shape));
        assert_eq!(
            variables()
                .combine(&variables(), (&[0], &[0]), "mul")
                .unwrap_err(),
            AlgebraError::Nonlinear
        );
        assert_eq!(
            variables()
                .combine(&variables(), (&[], &[0]), "add")
                .unwrap_err(),
            AlgebraError::Index
        );
    }

    #[test]
    fn reduction_bounds_and_compensated_float_fallback() {
        assert_eq!(
            variables().sum(&[vec![5]]).unwrap_err(),
            AlgebraError::Index
        );
        assert_eq!(variables().matrix(5), Err(AlgebraError::Index));
        let real = Affine::constants(vec![Number::Real(0.1)]);
        assert_eq!(real.sum(&[vec![0]]).unwrap_err(), AlgebraError::Overflow);
        let zero = Affine::constants(vec![Number::Real(0.0)]);
        assert_eq!(
            zero.sum(&[vec![0]]).unwrap().row(0).unwrap().offset,
            Number::Real(0.0)
        );
    }

    #[test]
    fn term_reduction_accepts_frontend_offsets_without_touching_inputs() {
        let input = variables();
        let reduced = input.sum_terms(&[vec![1, 0]]).unwrap();
        let updated = reduced.with_offsets(vec![Number::Real(0.25)]).unwrap();
        assert_eq!(updated.row(0).unwrap().offset, Number::Real(0.25));
        assert_eq!(updated.row(0).unwrap().terms[0].member, 9);
        assert_eq!(input.len(), 2);
        assert_eq!(input.with_offsets(vec![]).unwrap_err(), AlgebraError::Shape);
        assert_eq!(
            input.sum_terms(&[vec![2]]).unwrap_err(),
            AlgebraError::Index
        );
    }

    #[test]
    fn mixed_zero_and_nonzero_offsets_request_python_summation() {
        let input = Affine::constants(vec![
            Number::Integer(1 << 60),
            Number::Real(0.0),
            Number::Integer(1),
        ]);
        assert_eq!(
            input.sum(&[vec![0, 1, 2]]).unwrap_err(),
            AlgebraError::Overflow
        );
    }

    /// Nested views retain row identity after the original handle is dropped.
    #[test]
    fn selections_share_rows_and_preserve_order_repetition_and_lifetime() {
        let original = Affine::variables((0..6).map(|n| (n, n)).collect());
        let reverse = original.take(vec![5, 3, 1]).unwrap();
        let nested = reverse.take(vec![2, 0, 2]).unwrap();
        assert!(Arc::ptr_eq(&original.rows, &nested.rows));
        assert!(std::ptr::eq(
            original.row(1).unwrap(),
            nested.row(0).unwrap()
        ));
        drop(original);
        drop(reverse);
        let columns: Vec<_> = nested.rows().map(|row| row.terms[0].column).collect();
        assert_eq!(columns, vec![1, 5, 1]);
        assert_eq!(
            nested.sum(&[vec![0, 1, 2]]).unwrap().matrix(0).unwrap(),
            vec![(1, Number::Integer(2)), (5, Number::Integer(1))]
        );
    }

    /// All readers and arithmetic use local selection order, never owner order.
    #[test]
    fn selected_arithmetic_offsets_and_sparse_export_use_local_rows() {
        let input = variables().take(vec![1, 0, 1]).unwrap();
        let weights = Affine::constants(vec![
            Number::Integer(2),
            Number::Integer(3),
            Number::Integer(4),
        ]);
        let scaled = input.combine(&weights, (&[0], &[]), "mul").unwrap();
        let updated = scaled.with_offsets(vec![Number::Integer(5); 3]).unwrap();
        let sparse = crate::Sparse::compile(&[&updated], 8).unwrap();
        assert_eq!(
            sparse.data,
            vec![Number::Integer(2), Number::Integer(3), Number::Integer(4)]
        );
        assert_eq!(sparse.rhs, vec![Number::Integer(-5); 3]);
        assert_eq!(
            input
                .sum_terms(&[vec![0, 2]])
                .unwrap()
                .row(0)
                .unwrap()
                .terms[1]
                .member,
            9
        );
    }

    /// Invalid nested IDs fail before publication; empty views stay empty.
    #[test]
    fn invalid_selection_is_atomic_and_empty_selection_is_valid() {
        let input = variables();
        assert_eq!(input.take(vec![0, 2]).unwrap_err(), AlgebraError::Index);
        assert_eq!(input.row(2).unwrap_err(), AlgebraError::Index);
        assert_eq!(input.len(), 2);
        let empty = input.take(vec![]).unwrap();
        assert!(empty.is_empty());
        assert!(empty.take(vec![]).unwrap().is_empty());
        assert_eq!(empty.take(vec![0]).unwrap_err(), AlgebraError::Index);
        assert_eq!(empty.rows().count(), 0);
    }
    #[test]
    fn compact_axis_reduction_shares_integer_singletons() {
        let source = Affine::variables((0..12).map(|n| (n, n)).collect());
        let reduced = source.sum_axis(&[3, 1, 4], 1).unwrap();
        assert!(Arc::ptr_eq(&source.rows, &reduced.rows));
        let grouped = source.sum_axis(&[3, 4], 0).unwrap();
        assert_eq!(
            grouped
                .row(2)
                .unwrap()
                .terms
                .iter()
                .map(|term| term.column)
                .collect::<Vec<_>>(),
            [2, 6, 10]
        );
        assert_eq!(
            source.sum_axis(&[3, 3], 0).unwrap_err(),
            AlgebraError::Shape
        );
        assert_eq!(
            source.sum_axis(&[3, 4], 2).unwrap_err(),
            AlgebraError::Shape
        );
        assert!(Affine::new(vec![]).sum_axis(&[2, 0], 1).unwrap().is_empty());
    }

    #[test]
    fn short_affine_rows_reserve_only_required_terms() {
        let source = variables();
        let scaled = source
            .combine(
                &Affine::constants(vec![Number::Integer(0)]),
                (&[0], &[]),
                "mul",
            )
            .unwrap();
        let paired = scaled.combine(&source, (&[0], &[0]), "add").unwrap();
        let reduced = paired.sum(&[vec![0, 1]]).unwrap();
        for batch in [&scaled, &paired, &reduced] {
            for row in batch.rows() {
                assert_eq!(row.terms.capacity(), row.terms.len());
            }
        }
        assert_eq!(
            paired.row(0).unwrap().terms[0].coefficient,
            Number::Integer(0)
        );
    }

    #[test]
    fn indexed_scale_checks_positions_and_preserves_sparse_terms() {
        let term = Term {
            owner: 1,
            member: 7,
            column: 2,
            coefficient: Number::Integer(3),
        };
        let values = Affine::new(vec![
            Row {
                terms: vec![term.clone(), term],
                offset: Number::Integer(-5),
            };
            8
        ]);
        let factors = Affine::constants(vec![Number::Integer(2), Number::Integer(-3)]);
        let result = values.scale_indexed(&factors, &[(2, vec![1, 0])]).unwrap();
        for (row, factor) in result.rows().zip([-3, -3, 2, 2, -3, -3, 2, 2]) {
            assert_eq!(row.terms.len(), 2);
            assert_eq!(row.offset, Number::Integer(-5 * factor));
            for entry in &row.terms {
                assert_eq!((entry.owner, entry.member, entry.column), (1, 7, 2));
                assert_eq!(entry.coefficient, Number::Integer(3 * factor));
            }
        }
        for digits in [vec![], vec![(0, vec![0])], vec![(1, vec![])]] {
            assert_eq!(
                values.scale_indexed(&factors, &digits).unwrap_err(),
                AlgebraError::Shape,
            );
        }
        for digits in [
            vec![(1, vec![2])],
            vec![(1, vec![usize::MAX]), (1, vec![1])],
        ] {
            assert_eq!(
                values.scale_indexed(&factors, &digits).unwrap_err(),
                AlgebraError::Index,
            );
        }
        assert_eq!(
            values.scale_indexed(&values, &[(1, vec![0])]).unwrap_err(),
            AlgebraError::Nonlinear,
        );
        let huge = Affine::constants(vec![Number::Integer(i128::MAX)]);
        assert_eq!(
            values.scale_indexed(&huge, &[(1, vec![0])]).unwrap_err(),
            AlgebraError::Overflow,
        );
    }
}
