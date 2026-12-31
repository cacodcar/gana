//! One append-only order for decision columns, interval columns or expression rows.
//! Owner slots are local to a registry. Replacements produce a detached layout.

use std::{ops::Range, sync::Arc};

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Span {
    pub owner: usize,
    pub start: usize,
    pub end: usize,
}

#[derive(Clone, Debug, Default)]
pub struct Registry {
    spans: Vec<Span>,
    // A clone shares this exact prefix. Keep only the most recent edge,
    // so checking a one-span extension never walks the preceding spans.
    revision: Arc<()>,
    preceding: Option<Arc<()>>,
}

/// Runs of physical columns in local member order. A contiguous layout needs
/// only one range even when it was registered over many calls.
#[derive(Debug, Default)]
pub struct Replacement {
    pub registry: Registry,
    pub columns: Vec<Range<usize>>,
}

impl Registry {
    pub fn spans(&self) -> &[Span] {
        &self.spans
    }

    pub fn len(&self) -> usize {
        self.spans.last().map_or(0, |s| s.end)
    }

    pub fn is_empty(&self) -> bool {
        self.spans.is_empty()
    }

    /// Check both local and global offsets before committing a span.
    pub fn append(&mut self, owner: usize, start: usize, count: usize) -> Result<(), &'static str> {
        if count == 0 {
            return Ok(());
        }
        let end = self
            .len()
            .checked_add(count)
            .ok_or("Registry size overflow")?;
        if end > isize::MAX as usize || start.checked_add(count).is_none() {
            return Err("Registry offset overflow");
        }
        self.spans.push(Span { owner, start, end });
        self.preceding = Some(std::mem::take(&mut self.revision));
        Ok(())
    }

    /// Identity, not just equal widths, proves that no owner was remapped.
    pub(crate) fn same(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.revision, &other.revision)
    }

    pub(crate) fn precedes(&self, next: &Self) -> bool {
        next.preceding
            .as_ref()
            .is_some_and(|p| Arc::ptr_eq(p, &self.revision))
    }

    /// Accept exactly one checked append to this prefix, including growth.
    pub(crate) fn follow(&mut self, next: &Self) -> bool {
        if !self.precedes(next) {
            return false;
        }
        self.spans
            .push(*next.spans.last().expect("a successor has a span"));
        self.preceding.clone_from(&next.preceding);
        self.revision.clone_from(&next.revision);
        true
    }

    /// Find the owner and local position without consulting a scalar wrapper.
    pub fn locate(&self, position: usize) -> Option<(usize, usize)> {
        let slot = self.spans.partition_point(|span| span.end <= position);
        let span = self.spans.get(slot)?;
        let origin = if slot == 0 {
            0
        } else {
            self.spans[slot - 1].end
        };
        Some((span.owner, span.start + (position - origin)))
    }

    /// Preserve all unrelated physical columns. A suffix may disappear only
    /// if every removed member occupies the tail of the entire registry.
    pub fn replace(
        &self,
        owner: usize,
        old_len: usize,
        new_len: usize,
    ) -> Result<Replacement, &'static str> {
        let mut result = Replacement::default();
        let mut previous = 0;
        let mut seen = 0;
        for span in &self.spans {
            let count = span.end - previous;
            if span.owner == owner {
                if span.start != seen {
                    return Err("Owner spans are not in member order");
                }
                result.append(owner, seen, count.min(new_len.saturating_sub(seen)))?;
                seen += count;
            } else {
                if previous != result.registry.len() {
                    return Err("Cannot shrink this family without moving unrelated columns");
                }
                result.registry.append(span.owner, span.start, count)?;
            }
            previous = span.end;
        }
        if seen != old_len {
            return Err("Owner length differs from registered membership");
        }
        result.append(owner, seen, new_len.saturating_sub(seen))?;
        Ok(result)
    }
}

impl Replacement {
    fn append(&mut self, owner: usize, start: usize, count: usize) -> Result<(), &'static str> {
        if count == 0 {
            return Ok(());
        }
        let first = self.registry.len();
        self.registry.append(owner, start, count)?;
        let end = self.registry.len();
        match self.columns.last_mut() {
            Some(previous) if previous.end == first => previous.end = end,
            _ => self.columns.push(first..end),
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn layout() -> Registry {
        let mut table = Registry::default();
        table.append(0, 0, 2).unwrap();
        table.append(1, 0, 3).unwrap();
        table.append(0, 2, 1).unwrap();
        table.append(0, 3, 4).unwrap();
        table
    }

    #[test]
    fn interleaved_boundaries_keep_local_identity() {
        let table = layout();
        let positions = [
            (0, 0),
            (0, 1),
            (1, 0),
            (1, 1),
            (1, 2),
            (0, 2),
            (0, 3),
            (0, 4),
            (0, 5),
            (0, 6),
        ];
        for (i, slot) in positions.into_iter().enumerate() {
            assert_eq!(table.locate(i), Some(slot));
        }
        assert_eq!(table.locate(10), None);
        assert_eq!(table.locate(usize::MAX), None);
    }

    #[test]
    fn replace_tail_without_moving_other_columns_or_old_spans() {
        let table = layout();
        assert!(table.replace(0, 7, 1).is_err());
        assert!(table.replace(1, 3, 0).is_err());
        assert!(table.replace(0, 5, 8).is_err());
        let shorter = table.replace(0, 7, 4).unwrap();
        assert_eq!(shorter.columns, [0..2, 5..7]);
        assert_eq!(shorter.registry.len(), 7);
        let longer = table.replace(1, 3, 6).unwrap();
        assert_eq!(longer.columns, [2..5, 10..13]);
        assert_eq!(longer.registry.locate(12), Some((1, 5)));
        assert_eq!(table.len(), 10);
        assert_eq!(table.locate(9), Some((0, 6)));
    }

    #[test]
    fn empty_alias_and_overflow_boundaries_are_atomic() {
        let mut table = Registry::default();
        table.append(1, 8, 0).unwrap();
        assert!(table.is_empty());
        assert!(table.append(1, usize::MAX, 1).is_err());
        assert!(table.append(1, 0, usize::MAX).is_err());
        let first = table.replace(1, 0, 4).unwrap();
        assert!(first.registry.replace(1, 4, 0).unwrap().registry.is_empty());
        table.append(1, 0, 2).unwrap();
        table.append(1, 0, 2).unwrap();
        assert!(table.replace(1, 4, 5).is_err());
        assert!(table.append(2, 0, usize::MAX).is_err());
        assert_eq!(table.locate(2), Some((1, 0)));
        assert_eq!(table.len(), 4);
    }
}
