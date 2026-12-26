//! Alignment uses opaque role and member identities. Display names never enter.
use crate::AlgebraError;
use std::collections::{HashMap, HashSet};

/// A declared role and the identity of its root, including through slices.
pub type Role = (usize, usize);
/// A family and member position, or an individually interned label.
pub type Label = (usize, usize);
/// The output stride and the weighted source offsets for one matched axis.
pub type Digit = (usize, Vec<usize>);

/// Only identical declarations identify repeated roles by position.
pub fn match_axes(
    source: &[Role],
    output: &[Role],
) -> Result<Option<Vec<Option<usize>>>, AlgebraError> {
    if source == output {
        return Ok(Some((0..source.len()).map(Some).collect()));
    }
    let mut used = HashSet::new();
    let mut slots = Vec::with_capacity(source.len());
    for &(_, root) in source {
        let mut matches = output
            .iter()
            .enumerate()
            .filter_map(|(n, a)| (a.1 == root).then_some(n));
        let slot = matches.next();
        if matches.next().is_some() || slot.is_some_and(|n| !used.insert(n)) {
            return Err(AlgebraError::Shape);
        }
        slots.push(slot);
    }
    Ok((!used.is_empty()).then_some(slots))
}

/// Resolve an explicit occurrence or require exactly one matching role.
pub fn reduction_axis(
    axes: &[Role],
    over: usize,
    position: Option<usize>,
) -> Result<usize, AlgebraError> {
    let mut matches = axes
        .iter()
        .enumerate()
        .filter_map(|(n, &(role, alias))| (role == over || alias == over).then_some(n));
    if let Some(slot) = position {
        return matches.find(|&n| n == slot).ok_or(AlgebraError::Shape);
    }
    let first = matches.next().ok_or(AlgebraError::Shape)?;
    matches
        .next()
        .is_none()
        .then_some(first)
        .ok_or(AlgebraError::Shape)
}

/// A captured axis need not contain concrete members for a complete family.
#[derive(Debug, PartialEq)]
pub enum Axis {
    Ordered(usize, usize),
    Explicit(Vec<Label>),
}

impl Axis {
    pub fn width(&self) -> usize {
        match self {
            Self::Ordered(_, width) => *width,
            Self::Explicit(labels) => labels.len(),
        }
    }

    pub fn labels(&self) -> impl Iterator<Item = Label> + '_ {
        (0..self.width()).map(move |n| match self {
            Self::Ordered(family, _) => (*family, n),
            Self::Explicit(labels) => labels[n],
        })
    }

    fn same(&self, other: &Self) -> bool {
        self == other || self.labels().eq(other.labels())
    }

    /// Repeated source occurrences are interchangeable only on identical axes.
    pub fn offsets(&self, output: &Self, weight: usize) -> Result<Vec<usize>, AlgebraError> {
        let weighted = |n: usize| n.checked_mul(weight).ok_or(AlgebraError::Overflow);
        if self.same(output) {
            return (0..self.width()).map(weighted).collect();
        }
        let lookup: HashMap<_, _> = self.labels().zip(0..).collect();
        if lookup.len() != self.width() {
            return Err(AlgebraError::Shape);
        }
        output
            .labels()
            .map(|key| weighted(*lookup.get(&key).ok_or(AlgebraError::Index)?))
            .collect()
    }
}

fn size(axes: &[Axis]) -> Result<usize, AlgebraError> {
    axes.iter().try_fold(1usize, |a, axis| {
        a.checked_mul(axis.width()).ok_or(AlgebraError::Overflow)
    })
}

/// Unmatched singletons contribute zero. A wider unmatched dimension permits
/// positional pairing only if every shared digit keeps its original sequence.
fn positional(
    source: &[Axis],
    output: &[Axis],
    slots: &[Option<usize>],
) -> Result<bool, AlgebraError> {
    if !source
        .iter()
        .zip(slots)
        .any(|(a, p)| p.is_none() && a.width() > 1)
    {
        return Ok(false);
    }
    for (n, slot) in slots.iter().enumerate() {
        if let Some(p) = slot {
            if n != *p
                || !source[n].same(&output[*p])
                || size(&source[..n])? != size(&output[..*p])?
            {
                return Err(AlgebraError::Shape);
            }
        }
    }
    Ok(true)
}

/// Build one digit per matched axis, without constructing the product.
pub fn product_digits(
    source: &[Axis],
    output: &[Axis],
    slots: &[Option<usize>],
) -> Result<Option<Vec<Digit>>, AlgebraError> {
    if slots.len() != source.len() || slots.iter().flatten().any(|&p| p >= output.len()) {
        return Err(AlgebraError::Shape);
    }
    if positional(source, output, slots)? {
        return Ok(None);
    }
    let mut digits = Vec::new();
    for (n, slot) in slots.iter().enumerate() {
        if let Some(p) = slot {
            let stride = size(&output[p + 1..])?;
            let weight = size(&source[n + 1..])?;
            digits.push((stride, source[n].offsets(&output[*p], weight)?));
        }
    }
    Ok(Some(digits))
}

/// Apply a chain from the final occurrence back to its source. An intermediate
/// gap remains absent even if subsequent offsets would return it to the axis.
pub fn shifted(position: usize, width: usize, steps: &[isize]) -> Option<usize> {
    let mut source = (position < width).then_some(position)?;
    for &step in steps {
        source = source.checked_add_signed(step).filter(|&j| j < width)?;
    }
    Some(source)
}

/// Project a batch of bounds or detached values with exactly the same strides
/// used by affine scaling. A missing digit cannot address an output row.
pub fn projection_rows(digits: &[Digit], count: usize) -> Result<Vec<usize>, AlgebraError> {
    if digits.is_empty() {
        return Err(AlgebraError::Shape);
    }
    (0..count)
        .map(|row| crate::affine::factor_index(row, digits))
        .collect()
}

/// A positive repeat count expands the left operand, a negative count the
/// right. Equal-length inputs keep both original collections intact.
pub fn pairing(left: usize, right: usize) -> Result<(usize, isize), AlgebraError> {
    let width = left.max(right);
    let smaller = left.min(right);
    if width.checked_rem(smaller) != Some(0) {
        return Err(AlgebraError::Shape);
    }
    let repeats = isize::try_from(width / smaller).map_err(|_| AlgebraError::Overflow)?;
    let signed = match left.cmp(&right) {
        std::cmp::Ordering::Less => repeats,
        std::cmp::Ordering::Equal => 0,
        std::cmp::Ordering::Greater => -repeats,
    };
    Ok((width, signed))
}
