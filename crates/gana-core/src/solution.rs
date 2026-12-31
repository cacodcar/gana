//! Numerical solution transfer in original declaration order.
mod validation;
use crate::SolverColumns;
pub use validation::{Point, Violation};

#[derive(Debug, PartialEq)]
pub enum ColumnError {
    Length,
    Invalid(i64),
    Name(String),
    Missing(usize),
}

/// One mapping serves imported names, legacy vectors and solver pairs.
pub struct Columns<'a> {
    pub prefixes: &'a [u8],
    kinds: Option<&'a [u8]>,
}

impl<'a> Columns<'a> {
    pub fn new(prefixes: &'a [u8], kinds: Option<&'a [u8]>) -> Result<Self, ColumnError> {
        if kinds.is_some_and(|v| v.len() != prefixes.len()) {
            return Err(ColumnError::Length);
        }
        Ok(Self { prefixes, kinds })
    }
    pub fn count(&self) -> usize {
        self.prefixes.iter().filter(|&&p| p != 0).count()
    }

    /// Only declarations present in the full model can fill an unused slot.
    fn label(&self, i: usize) -> Option<u8> {
        let prefix = *self.prefixes.get(i)?;
        if prefix != 0 {
            return Some(prefix);
        }
        self.kinds.map(|k| if k[i] == b'B' { b'X' } else { b'V' })
    }

    pub fn named(&self, name: &str) -> Result<usize, ColumnError> {
        let parse = || {
            let (prefix, tail) = name.as_bytes().split_first()?;
            if tail.len() > 1 && tail[0] == b'0' || !tail.iter().all(u8::is_ascii_digit) {
                return None;
            }
            let i = std::str::from_utf8(tail).ok()?.parse().ok()?;
            (self.label(i) == Some(*prefix)).then_some(i)
        };
        parse().ok_or_else(|| ColumnError::Name(name.to_owned()))
    }

    pub fn positional(&self, size: usize) -> Result<Vec<i32>, ColumnError> {
        let kinds = self.kinds.ok_or(ColumnError::Length)?;
        let all;
        let active = if size == kinds.len() {
            all = vec![1; kinds.len()];
            &all[..]
        } else {
            self.prefixes
        };
        let columns = SolverColumns::new(kinds, active).map_err(|_| ColumnError::Length)?;
        if columns.ids.len() != size {
            return Err(ColumnError::Length);
        }
        Ok(columns.ids)
    }

    pub fn scatter<T>(
        &self,
        pairs: impl IntoIterator<Item = (i64, T)>,
    ) -> Result<Vec<Option<T>>, ColumnError> {
        let mut result: Vec<_> = (0..self.prefixes.len()).map(|_| None).collect();
        for (id, value) in pairs {
            let i = usize::try_from(id).map_err(|_| ColumnError::Invalid(id))?;
            if self.label(i).is_none() || result[i].is_some() {
                return Err(ColumnError::Invalid(id));
            }
            result[i] = Some(value);
        }
        if let Some(i) = result
            .iter()
            .zip(self.prefixes)
            .position(|(v, &p)| p != 0 && v.is_none())
        {
            return Err(ColumnError::Missing(i));
        }
        Ok(result)
    }
}

/// Reconstruct exported names from the exact CSR when a packed projection
/// is unavailable. Explicit zero terms still declare a referenced column.
pub fn exact_columns(
    flags: &[u8],
    indices: &[usize],
    costs: &[usize],
    all: bool,
) -> Result<(Vec<u8>, Vec<u8>), ColumnError> {
    let kinds: Vec<_> = flags
        .iter()
        .map(|f| match f & 6 {
            0 => b'C',
            2 => b'I',
            _ => b'B',
        })
        .collect();
    let mut selected = vec![all; flags.len()];
    for &id in indices.iter().chain(costs) {
        *selected.get_mut(id).ok_or(ColumnError::Length)? = true;
    }
    let prefixes = selected
        .into_iter()
        .zip(&kinds)
        .map(|(used, kind)| match (used, kind) {
            (false, _) => 0,
            (true, b'B') => b'X',
            _ => b'V',
        })
        .collect();
    Ok((prefixes, kinds))
}
