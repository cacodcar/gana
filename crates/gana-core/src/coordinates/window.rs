//! A shifted lookup keeps its output position even when no neighbor exists.

use super::Coordinates;
use crate::{Affine, AlgebraError, Number, Row, StorageError, Term};

/// A positional read can refer to an owner, a padded boundary, or an absent
/// coordinate inside a sparse view. Only padding contributes an empty row.
#[derive(Debug, PartialEq, Eq)]
pub enum WindowSlot {
    Member(usize),
    Padding,
    Missing,
}

/// A captured irregular product without a materialized Cartesian table.
pub struct SelectionWindow<T> {
    source: Coordinates<T>,
    axes: Vec<Vec<Option<usize>>>,
    len: usize,
}

impl<T: Clone> SelectionWindow<T> {
    /// Resolve one occurrence against the original selector, even after growth.
    pub fn at(&self, position: usize) -> Result<WindowSlot, StorageError> {
        if position >= self.len {
            return Err(StorageError::Index);
        }
        let mut key = vec![0; self.axes.len()];
        let mut row = position;
        for (n, axis) in self.axes.iter().enumerate().rev() {
            let Some(token) = axis[row % axis.len()] else {
                return Ok(WindowSlot::Padding);
            };
            key[n] = token;
            row /= axis.len();
        }
        match self.source.lookup(&key) {
            Ok(local) => Ok(WindowSlot::Member(local)),
            Err(StorageError::Index) => Ok(WindowSlot::Missing),
            Err(err) => Err(err),
        }
    }
}

/// Record padding on the affected axes only. Unshifted axes do not need a mask.
struct Window {
    len: usize,
    masks: Vec<(usize, Vec<bool>)>,
}

impl Window {
    fn new(axes: &[Vec<Option<usize>>]) -> Result<Self, StorageError> {
        let mut len = 1usize;
        let mut masks = Vec::new();
        for axis in axes.iter().rev() {
            if axis.iter().any(Option::is_none) {
                masks.push((len, axis.iter().map(Option::is_none).collect()));
            }
            len = len.checked_mul(axis.len()).ok_or(StorageError::Length)?;
        }
        Ok(Self { len, masks })
    }

    fn padded(&self, position: usize) -> bool {
        self.masks
            .iter()
            .any(|(stride, mask)| mask[position / stride % mask.len()])
    }
}

impl<T: Clone> Coordinates<T> {
    /// Preserve padding and interior holes for lazy individual reads.
    pub fn selection_window(
        &self,
        axes: Vec<Vec<Option<usize>>>,
    ) -> Result<SelectionWindow<T>, StorageError> {
        let len = axes.iter().try_fold(1usize, |count, axis| {
            count.checked_mul(axis.len()).ok_or(StorageError::Length)
        })?;
        Ok(SelectionWindow {
            source: self.freeze()?,
            axes,
            len,
        })
    }

    /// Resolve the nonempty source product against the captured view first.
    /// A missing interior member requires the caller's missing-row semantics.
    pub fn window(
        &self,
        axes: Vec<Vec<Option<usize>>>,
        column: impl Fn(&T) -> usize,
    ) -> Result<Option<Affine>, StorageError> {
        let window = Window::new(&axes)?;
        let valid = axes
            .into_iter()
            .map(|axis| axis.into_iter().flatten().collect())
            .collect();
        let source = match self.product(valid) {
            Ok((source, _)) => source,
            Err(StorageError::Index) => return Ok(None),
            Err(error) => return Err(error),
        };
        source.window_rows(window, column).map(Some)
    }

    /// Each non-padding slot consumes the next source member in product order.
    /// Consult the column record separately so interleaved growth stays correct.
    fn window_rows(
        &self,
        window: Window,
        column: impl Fn(&T) -> usize,
    ) -> Result<Affine, StorageError> {
        let table = self.table.read().map_err(|_| StorageError::Poisoned)?;
        let source = self.selector.as_ref().ok_or(StorageError::Index)?;
        let mut next = 0;
        let rows = (0..window.len).map(|position| {
            let terms = if window.padded(position) {
                Vec::new()
            } else {
                let member = source.at(next).map_err(|_| AlgebraError::Index)?;
                next += 1;
                vec![Term {
                    owner: 0,
                    member,
                    column: column(&table.records[member]),
                    coefficient: Number::Integer(1),
                }]
            };
            Ok(Row {
                terms,
                offset: Number::Integer(0),
            })
        });
        Affine::from_rows(rows).map_err(|_| StorageError::Index)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn padding_does_not_consume_a_source_member() {
        let table = Coordinates::new(vec![vec![0], vec![1]], vec![4, 9]).unwrap();
        let axes = vec![vec![None, None, Some(1), Some(0), Some(1)]];
        let result = table.window(axes, |n| *n).unwrap().unwrap();
        let columns: Vec<_> = result
            .rows()
            .map(|row| row.terms.first().map(|term| (term.member, term.column)))
            .collect();
        assert_eq!(
            columns,
            [None, None, Some((1, 9)), Some((0, 4)), Some((1, 9))]
        );
    }

    #[test]
    fn interior_misses_respect_frozen_membership() {
        let table = Coordinates::new(vec![vec![0], vec![1]], vec![4, 9]).unwrap();
        let view = table.take(vec![1]).unwrap();
        assert!(view
            .window(vec![vec![None, Some(0)]], |n| *n)
            .unwrap()
            .is_none());
        assert!(table
            .window(vec![vec![None, Some(2)]], |n| *n)
            .unwrap()
            .is_none());
    }

    #[test]
    fn padding_on_two_axes_and_empty_windows() {
        let table = Coordinates::new(vec![vec![0, 1]], vec![5]).unwrap();
        let axes = vec![vec![None, Some(0)], vec![Some(1), None]];
        let batch = table.window(axes, |n| *n).unwrap().unwrap();
        assert_eq!(
            batch.rows().map(|r| r.terms.len()).collect::<Vec<_>>(),
            [0, 0, 1, 0]
        );
        for axis in [vec![], vec![None, None]] {
            let n = axis.len();
            let result = table
                .window(vec![axis, vec![Some(1)]], |n| *n)
                .unwrap()
                .unwrap();
            assert_eq!(result.len(), n);
            assert!(result.rows().all(|r| r.terms.is_empty()));
        }
    }
}
