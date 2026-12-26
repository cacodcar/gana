//! Project actual occurrences between two independent owner dictionaries.
use super::{Coordinates, Groups};
use crate::axes::{Axis, Label};
use crate::{AlgebraError, StorageError};
use std::collections::{HashMap, HashSet};

/// Each owner assigns local tokens in the order of its label spans.
pub struct Dictionary<'a>(pub &'a [Axis]);

impl Dictionary<'_> {
    fn label(&self, mut token: usize) -> Result<Label, AlgebraError> {
        for span in self.0 {
            if token < span.width() {
                return Ok(match span {
                    Axis::Ordered(id, _) => (*id, token),
                    Axis::Explicit(labels) => labels[token],
                });
            }
            token -= span.width();
        }
        Err(AlgebraError::Index)
    }

    /// Retain first occurrence ranks, including on axes with repeated labels.
    pub fn ranks(&self, retained: &Axis) -> HashMap<usize, usize> {
        let mut order = HashMap::new();
        if let Axis::Explicit(_) = retained {
            for key in retained.labels() {
                let next = order.len();
                order.entry(key).or_insert(next);
            }
        }
        self.0
            .iter()
            .flat_map(Axis::labels)
            .enumerate()
            .filter_map(|(token, label)| {
                let rank = match retained {
                    Axis::Ordered(id, width) => {
                        (label.0 == *id && label.1 < *width).then_some(label.1)
                    }
                    Axis::Explicit(_) => order.get(&label).copied(),
                };
                rank.map(|rank| (token, rank))
            })
            .collect()
    }
}

impl Groups {
    /// Intern supplied keys and keep every occurrence in encounter order.
    pub fn from_keys(
        input: impl IntoIterator<Item = Result<Vec<usize>, StorageError>>,
    ) -> Result<Self, StorageError> {
        let mut slots = HashMap::new();
        let mut keys = Vec::new();
        let mut rows: Vec<Vec<usize>> = Vec::new();
        for (n, key) in input.into_iter().enumerate() {
            let slot = *slots.entry(key?).or_insert_with_key(|k| {
                keys.push(k.clone());
                rows.push(Vec::new());
                keys.len() - 1
            });
            rows[slot].push(n);
        }
        Ok(Self { keys, rows })
    }
}

impl<T: Clone> Coordinates<T> {
    /// Repeated retained coordinates require grouping even on a product.
    pub fn reduction_shape(&self, axis: usize) -> Result<Option<Vec<usize>>, StorageError> {
        let Some(axes) = self.cartesian_axes()? else {
            return Ok(None);
        };
        if axis >= axes.len() {
            return Err(StorageError::Index);
        }
        for (n, labels) in axes.iter().enumerate() {
            if n != axis && labels.iter().collect::<HashSet<_>>().len() != labels.len() {
                return Ok(None);
            }
        }
        Ok(Some(axes.iter().map(Vec::len).collect()))
    }

    fn labels(
        &self,
        row: usize,
        dictionary: &Dictionary<'_>,
        columns: &[usize],
    ) -> Result<Vec<Label>, AlgebraError> {
        let key = self.key(row).map_err(|_| AlgebraError::Index)?;
        columns
            .iter()
            .map(|&n| dictionary.label(*key.get(n).ok_or(AlgebraError::Shape)?))
            .collect()
    }

    fn varies(&self, columns: &[usize], count: usize) -> Result<bool, AlgebraError> {
        if columns.is_empty() || count < 2 {
            return Ok(false);
        }
        let first = self.key(0).map_err(|_| AlgebraError::Index)?;
        for n in 1..count {
            let next = self.key(n).map_err(|_| AlgebraError::Index)?;
            if columns.iter().any(|&j| first.get(j) != next.get(j)) {
                return Ok(true);
            }
        }
        Ok(false)
    }

    /// A partial positional replacement must preserve the entire shared sequence.
    fn check_sequence(
        &self,
        source: &Self,
        left: &Dictionary<'_>,
        right: &Dictionary<'_>,
        columns: &[usize],
    ) -> Result<(), AlgebraError> {
        let a = source.len().map_err(|_| AlgebraError::Index)?;
        let b = self.len().map_err(|_| AlgebraError::Index)?;
        let count = a.max(b);
        if [a, b].iter().any(|&n| count.checked_rem(n) != Some(0)) {
            return Err(AlgebraError::Shape);
        }
        for n in 0..count {
            if source.labels(n / (count / a), left, columns)?
                != self.labels(n / (count / b), right, columns)?
            {
                return Err(AlgebraError::Shape);
            }
        }
        Ok(())
    }

    fn projected_lookup(
        &self,
        dictionary: &Dictionary<'_>,
        columns: &[usize],
        count: usize,
    ) -> Result<HashMap<Vec<Label>, usize>, AlgebraError> {
        let mut lookup = HashMap::with_capacity(count);
        for n in 0..count {
            let key = self.labels(n, dictionary, columns)?;
            if lookup.insert(key, n).is_some() {
                return Err(AlgebraError::Shape);
            }
        }
        Ok(lookup)
    }

    /// Index the source once. A missing label fails only if an output requests it.
    pub fn align(
        &self,
        source: &Self,
        left: Dictionary<'_>,
        right: Dictionary<'_>,
        slots: &[Option<usize>],
    ) -> Result<Option<Vec<usize>>, AlgebraError> {
        let (keep, drop): (Vec<_>, Vec<_>) = (0..slots.len()).partition(|&i| slots[i].is_some());
        let selected: Vec<_> = slots.iter().flatten().copied().collect();
        let count = source.len().map_err(|_| AlgebraError::Index)?;
        if source.varies(&drop, count)? {
            if keep != selected {
                return Err(AlgebraError::Shape);
            }
            self.check_sequence(source, &left, &right, &keep)?;
            return Ok(None);
        }
        let lookup = source.projected_lookup(&left, &keep, count)?;
        let size = self.len().map_err(|_| AlgebraError::Index)?;
        let offsets: Vec<_> = (0..size)
            .map(|n| {
                let key = self.labels(n, &right, &selected)?;
                lookup.get(&key).copied().ok_or(AlgebraError::Index)
            })
            .collect::<Result<_, _>>()?;
        Ok((!offsets.iter().copied().eq(0..count)).then_some(offsets))
    }
}

impl Groups {
    /// Return the first representative for each key and its inverse selection.
    pub fn occurrences(input: Vec<Vec<usize>>) -> Result<(Vec<usize>, Vec<usize>), StorageError> {
        let groups = Self::from_keys(input.into_iter().map(Ok))?;
        let mut first = Vec::with_capacity(groups.rows.len());
        let mut inverse = vec![0; groups.rows.iter().map(Vec::len).sum()];
        for (slot, rows) in groups.rows.iter().enumerate() {
            first.push(rows[0]);
            for &n in rows {
                inverse[n] = slot;
            }
        }
        Ok((first, inverse))
    }

    /// Sort one retained label per row, keeping ties in encounter order.
    pub fn retained_order(labels: &Axis, retained: &Axis) -> Vec<usize> {
        let ranks = Dictionary(std::slice::from_ref(labels)).ranks(retained);
        let mut take: Vec<_> = (0..labels.width()).collect();
        take.sort_by_key(|i| *ranks.get(i).unwrap_or(i));
        take
    }
}
