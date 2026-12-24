//! Direct solver order. Column identities always refer to the original model.

use crate::{AlgebraError, PackedSparse};

/// Physical columns retained for one transfer and their inverse mapping.
pub struct SolverColumns {
    pub ids: Vec<i32>,
    positions: Vec<i32>,
}

fn index(i: usize) -> Result<i32, AlgebraError> {
    i.try_into().map_err(|_| AlgebraError::Overflow)
}

impl SolverColumns {
    pub(crate) fn width(&self) -> usize {
        self.positions.len()
    }
    /// Keep continuous and binary variables in declaration order, then integers.
    pub fn new(kinds: &[u8], prefixes: &[u8]) -> Result<Self, AlgebraError> {
        if kinds.len() != prefixes.len() {
            return Err(AlgebraError::Shape);
        }
        index(kinds.len())?;
        let mut positions = vec![-1; kinds.len()];
        let mut ids = Vec::with_capacity(kinds.len());
        for integer in [false, true] {
            for (i, &kind) in kinds.iter().enumerate() {
                if prefixes[i] != 0 && (kind == b'I') == integer {
                    positions[i] = index(ids.len())?;
                    ids.push(index(i)?);
                }
            }
        }
        Ok(Self { ids, positions })
    }

    /// Omitted variables cannot contribute either a term or a cost.
    pub fn position(&self, id: usize) -> Result<i32, AlgebraError> {
        self.positions
            .get(id)
            .copied()
            .filter(|&i| i >= 0)
            .ok_or(AlgebraError::Index)
    }

    /// Costs and matrix terms use the same inverse permutation.
    pub fn costs(
        &self,
        terms: impl IntoIterator<Item = (usize, f64)>,
    ) -> Result<Vec<f64>, AlgebraError> {
        let mut costs = vec![0.; self.ids.len()];
        for (id, value) in terms {
            costs[self.position(id)? as usize] = value;
        }
        Ok(costs)
    }

    /// Preserve effective bounds after reduction, including fixed decisions.
    pub fn bounds(
        &self,
        kinds: &[u8],
        nonnegative: &[u8],
        effective: Option<(&[f64], &[f64])>,
    ) -> Result<(Vec<f64>, Vec<f64>), AlgebraError> {
        let n = self.positions.len();
        if kinds.len() != n
            || nonnegative.len() != n
            || effective.is_some_and(|(lo, hi)| lo.len() != n || hi.len() != n)
        {
            return Err(AlgebraError::Shape);
        }
        Ok(self
            .ids
            .iter()
            .map(|&id| {
                let i = id as usize;
                let binary = kinds[i] == b'B';
                let (lo, hi) = match effective {
                    Some((lower, upper)) => (lower[i], upper[i]),
                    None if binary => (0., 1.),
                    None => (f64::NEG_INFINITY, f64::INFINITY),
                };
                let floor = if nonnegative[i] != 0 && lo < 0. {
                    0.
                } else {
                    lo
                };
                (floor, hi)
            })
            .unzip())
    }
}

/// Native-endian signed indices for the direct HiGHS interface.
pub struct SolverRows {
    pub start: Vec<i32>,
    pub index: Vec<i32>,
    pub value: Vec<f64>,
    pub lower: Vec<f64>,
    pub upper: Vec<f64>,
}

impl SolverRows {
    fn append(
        &mut self,
        matrix: &PackedSparse,
        columns: &SolverColumns,
        row: usize,
        sense: u8,
    ) -> Result<(), AlgebraError> {
        let rhs = matrix.rhs.at(row).real();
        self.upper.push(rhs);
        self.lower.push(if sense == b'=' {
            rhs
        } else {
            f64::NEG_INFINITY
        });
        for pos in matrix.indptr.at(row)..matrix.indptr.at(row + 1) {
            self.index.push(columns.position(matrix.indices.at(pos))?);
            self.value.push(matrix.data.at(pos).real());
        }
        self.start.push(index(self.index.len())?);
        Ok(())
    }
}

impl PackedSparse {
    /// Gather the retained rows once, without constructing a SciPy matrix.
    pub fn solver_rows(
        &self,
        columns: &SolverColumns,
        rows: Option<&[usize]>,
        senses: &[u8],
    ) -> Result<SolverRows, AlgebraError> {
        let n = rows.map_or(self.rhs.len(), |r| r.len());
        if senses.len() != n || columns.positions.len() != self.columns {
            return Err(AlgebraError::Shape);
        }
        index(n)?;
        let count = self.entry_count(rows)?;
        index(count)?;
        let mut result = SolverRows {
            start: Vec::with_capacity(n + 1),
            index: Vec::with_capacity(count),
            value: Vec::with_capacity(count),
            lower: Vec::with_capacity(n),
            upper: Vec::with_capacity(n),
        };
        result.start.push(0);
        for (i, &sense) in senses.iter().enumerate() {
            let row = rows.map_or(i, |r| r[i]);
            result.append(self, columns, row, sense)?;
        }
        Ok(result)
    }

    fn entry_count(&self, rows: Option<&[usize]>) -> Result<usize, AlgebraError> {
        let Some(rows) = rows else {
            return Ok(self.data.len());
        };
        rows.iter().try_fold(0usize, |count, &row| {
            if row >= self.rhs.len() {
                return Err(AlgebraError::Index);
            }
            count
                .checked_add(self.indptr.at(row + 1) - self.indptr.at(row))
                .ok_or(AlgebraError::Overflow)
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Affine, Number};

    #[test]
    fn retain_order_in_both_spaces() {
        let cols = SolverColumns::new(b"IBCC", b"VX\0V").unwrap();
        assert_eq!(cols.ids, [1, 3, 0]);
        assert_eq!(cols.costs([(0, -1.), (3, 2.)]).unwrap(), [0., 2., -1.]);
        let nn = [0, 1, 1, 1];
        let (lo, hi) = cols.bounds(b"IBCC", &nn, None).unwrap();
        assert_eq!(lo, [0., 0., f64::NEG_INFINITY]);
        assert_eq!(hi, [1., f64::INFINITY, f64::INFINITY]);
        let effective = cols
            .bounds(b"IBCC", &nn, Some((&[-2.; 4], &[3.; 4])))
            .unwrap();
        assert_eq!(effective, (vec![0., 0., -2.], vec![3.; 3]));
        let all = Affine::consecutive(0, 0, 4).unwrap();
        let matrix =
            PackedSparse::compile_mapped(&[&all], 4, None, Number::Integer(1), None).unwrap();
        let rows = matrix.solver_rows(&cols, Some(&[3, 0, 1]), b"=<<").unwrap();
        assert_eq!(rows.index, [1, 2, 0]);
        assert_eq!(rows.start, [0, 1, 2, 3]);
        assert_eq!(rows.lower, [0., f64::NEG_INFINITY, f64::NEG_INFINITY]);
        assert_eq!(rows.upper, [0.; 3]);
        assert_eq!(rows.value, [1.; 3]);
        assert!(matrix.solver_rows(&cols, None, b"<<<<").is_err());
        assert!(matrix.solver_rows(&cols, Some(&[4]), b"<").is_err());
        assert!(matrix.solver_rows(&cols, Some(&[0]), b"").is_err());
        assert!(cols.bounds(b"IBCC", &nn, Some((&[], &[]))).is_err());
        assert!(cols.costs([(2, 1.)]).is_err());
        assert!(SolverColumns::new(b"C", b"").is_err());
    }
}
