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

/// Normalize theta-first addition and subtraction before assigning slots.
/// The returned operation preserves encounter order for theta differences.
pub fn affine_order(operation: &str, left_theta: bool, right_theta: bool) -> (bool, &str) {
    match (operation, left_theta, right_theta) {
        ("add", true, _) => (true, "add"),
        ("sub", true, false) => (false, "rsub"),
        _ => (false, operation),
    }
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

/// Only identical declarations with the same captured membership can
/// skip projection entirely. Slices may have changed order or membership.
pub fn product_projection(
    source: &[Axis],
    output: &[Axis],
    slots: &[Option<usize>],
    identical: bool,
) -> Result<Option<Vec<Digit>>, AlgebraError> {
    if identical && source == output {
        return Ok(None);
    }
    product_digits(source, output, slots)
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

/// A displacement acts within one captured axis, never across product rows.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Step {
    Padded(isize),
    Cyclic(isize),
}

/// Reduce wide cyclic displacements before narrowing. A padded displacement
/// beyond the axis can be saturated because every position then misses.
pub fn step_offset(
    width: usize,
    offset: num_bigint::BigInt,
    cyclic: bool,
) -> Result<isize, AlgebraError> {
    use num_traits::ToPrimitive;
    if width == 0 {
        return Ok(0);
    }
    let bound = num_bigint::BigInt::from(width);
    let value = if cyclic {
        offset % bound
    } else {
        offset.clamp(-&bound, bound)
    };
    value.to_isize().ok_or(AlgebraError::Overflow)
}

impl Step {
    fn apply(self, position: usize, width: usize) -> Option<usize> {
        match self {
            Self::Padded(n) => position.checked_add_signed(n).filter(|&j| j < width),
            Self::Cyclic(n) => {
                Some((position as i128 + n as i128).rem_euclid(width as i128) as usize)
            }
        }
    }
}

/// Apply steps from the final occurrence back to the source. Never revive
/// a gap, even when a later lookup wraps to a valid position.
pub fn source_position(position: usize, width: usize, steps: &[Step]) -> Option<usize> {
    let start = (position < width).then_some(position)?;
    steps.iter().try_fold(start, |i, step| step.apply(i, width))
}

/// Compatibility entry point for chains with padded boundaries only.
pub fn shifted(position: usize, width: usize, steps: &[isize]) -> Option<usize> {
    let start = (position < width).then_some(position)?;
    steps
        .iter()
        .try_fold(start, |i, &n| Step::Padded(n).apply(i, width))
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

/// Which operand supplies the output rows when a shared projection is possible.
/// Equal-rank slices are positional unless their declared axes are permuted.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Side {
    Left,
    Right,
}

pub fn shared_target(left: &[usize], right: &[usize], parameter_first: bool) -> Option<Side> {
    match left.len().cmp(&right.len()) {
        std::cmp::Ordering::Greater => return Some(Side::Left),
        std::cmp::Ordering::Less => return Some(Side::Right),
        _ if left.len() <= 1 || left == right => return None,
        _ => {}
    }
    let mut a = left.to_vec();
    let mut b = right.to_vec();
    a.sort_unstable();
    b.sort_unstable();
    (a == b).then_some(if parameter_first {
        Side::Right
    } else {
        Side::Left
    })
}

/// Choose the output domain of a positional pair. Preserve symbolic axes on ties.
pub fn positional_target(left: usize, right: usize, parameter_first: bool) -> Side {
    if left < right || (left == right && parameter_first) {
        Side::Right
    } else {
        Side::Left
    }
}

/// Position lookup for a single inspected row uses the batch scaling rule.
pub fn projection_at(digits: &[Digit], position: usize) -> Result<usize, AlgebraError> {
    if digits.is_empty() {
        return Err(AlgebraError::Shape);
    }
    crate::affine::factor_index(position, digits)
}

/// A padded step excludes a contiguous arc of the original output positions.
/// Translate the arc back through earlier rotations and split it at zero.
fn gaps(width: i128, steps: &[Step]) -> Vec<(i128, i128)> {
    let mut missing = Vec::new();
    let mut rotation = 0;
    for &step in steps {
        let n = match step {
            Step::Cyclic(n) => n as i128,
            Step::Padded(n) => {
                let n = n as i128;
                let start = (-rotation - n.max(0)).rem_euclid(width);
                let end = start + n.abs().min(width);
                missing.push((start, end.min(width)));
                if end > width {
                    missing.push((0, end - width));
                }
                n
            }
        };
        rotation = (rotation + n).rem_euclid(width);
    }
    missing
}

/// Surviving positions are one-to-one. Count the union of all missing arcs
/// once, then add one shared placeholder without enumerating the axis.
pub fn shift_key_count(width: usize, steps: &[Step]) -> usize {
    if width == 0 {
        return 0;
    }
    let mut missing = gaps(width as i128, steps);
    missing.sort_unstable();
    let (mut last, mut count) = (0, 0);
    for (start, end) in missing {
        if end > last {
            count += end - last.max(start);
            last = end;
        }
    }
    width - count as usize + usize::from(count != 0)
}

/// Count distinct keys for the original padded shift API.
pub fn shifted_key_count(width: usize, steps: &[isize]) -> usize {
    let shifts: Vec<_> = steps.iter().copied().map(Step::Padded).collect();
    shift_key_count(width, &shifts)
}

/// Ordered set algebra works on opaque label tokens. Positions address the
/// concatenated inputs, so the caller keeps the original objects and names.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SetOperation {
    Intersection,
    Union,
    Difference,
    SymmetricDifference,
}

fn unique_members(keys: &[usize], start: usize) -> (Vec<usize>, HashMap<usize, usize>) {
    let mut order = Vec::new();
    let mut positions = HashMap::with_capacity(keys.len());
    for (i, &key) in keys.iter().enumerate() {
        if positions.insert(key, start + i).is_none() {
            order.push(key);
        }
    }
    (order, positions)
}

pub fn set_members(left: &[usize], right: &[usize], op: SetOperation) -> Vec<usize> {
    use SetOperation::*;
    let (a, lhs) = unique_members(left, 0);
    let (b, rhs) = unique_members(right, left.len());
    let mut result = Vec::new();
    for key in a {
        let keep = match op {
            Union => true,
            Intersection => rhs.contains_key(&key),
            Difference | SymmetricDifference => !rhs.contains_key(&key),
        };
        if keep {
            result.push(lhs[&key]);
        }
    }
    if matches!(op, Union | SymmetricDifference) {
        result.extend(
            b.into_iter()
                .filter(|k| !lhs.contains_key(k))
                .map(|k| rhs[&k]),
        );
    }
    result
}
