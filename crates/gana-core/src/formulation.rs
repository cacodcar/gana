//! The declaration matrix retains explicit zero entries and implied bounds.
//! Only the solver projection omits rows or reorders columns.

mod changes;
mod export;
pub use changes::SolverChanges;
mod accounts;
pub use accounts::{AccountRow, UnitPrice};
mod projection;
pub use projection::{PriceMap, Projection, ProjectionError};
mod reduction;
pub use reduction::ReducedFormulation;

use crate::{
    model::{finite, Bounds},
    Affine, AlgebraError, Number, ObjectiveSense, PackedSparse, SolverColumns, SolverRows,
    SolverSession,
};
use std::{collections::BTreeSet, sync::Arc};

#[derive(Clone)]
struct Data {
    bounds: Arc<Bounds>,
    effective: Option<Arc<(Vec<f64>, Vec<f64>)>>,
    kinds: Arc<[u8]>,
    nonnegative: Arc<[u8]>,
    senses: Arc<[u8]>,
    objective: Vec<(usize, Number)>,
    offset: Number,
    sense: ObjectiveSense,
}

#[derive(Clone)]
pub struct Formulation {
    matrix: Arc<PackedSparse>,
    data: Arc<Data>,
    projection: SolverSession,
}

/// Detached numerical inputs in solver order, using the declared sense.
pub struct SolverInputs {
    pub rows: SolverRows,
    pub lower: Vec<f64>,
    pub upper: Vec<f64>,
    pub integer: Vec<bool>,
    pub cost: Vec<f64>,
    pub offset: f64,
    pub sense: ObjectiveSense,
}

impl SolverInputs {
    pub fn value(&self, primal: &[f64]) -> Result<f64, AlgebraError> {
        if self.cost.len() != primal.len() {
            return Err(AlgebraError::Shape);
        }
        Ok(crate::precision::affine(
            self.cost.iter().copied().zip(primal.iter().copied()),
            self.offset,
        ))
    }
}

impl PackedSparse {
    pub fn implied_bound(&self, row: usize, sense: u8, nonnegative: &[u8]) -> bool {
        sense == b'<'
            && self
                .nonnegativity_column(row)
                .is_some_and(|column| nonnegative.get(column).is_some_and(|&b| b != 0))
    }
}

/// A column domain can imply the row -x <= 0. Both CSR formats use
/// this test after exact zero elimination and before solver permutation.
pub(crate) fn implied_domain(nonnegative: bool, binary: bool, lower: Option<f64>) -> bool {
    nonnegative || binary || lower.is_some_and(|v| v >= 0.)
}

impl Data {
    fn omitted(&self, matrix: &PackedSparse, row: usize) -> bool {
        self.senses[row] == b'<'
            && matrix.nonnegativity_column(row).is_some_and(|column| {
                implied_domain(
                    self.nonnegative[column] != 0,
                    self.kinds[column] == b'B',
                    self.effective.as_ref().map(|limits| limits.0[column]),
                )
            })
    }

    fn project(&self, matrix: Arc<PackedSparse>) -> Result<SolverSession, AlgebraError> {
        let mut active = vec![u8::from(self.effective.is_some()); matrix.columns];
        for column in matrix
            .indices
            .iter()
            .chain(self.objective.iter().map(|t| t.0))
        {
            active[column] = 1;
        }
        let columns = SolverColumns::new(&self.kinds, &active)?;
        let rows: Vec<_> = (0..self.senses.len())
            .filter(|&i| !self.omitted(&matrix, i))
            .collect();
        let filtered = (rows.len() != self.senses.len()).then_some(rows);
        SolverSession::capture(matrix, columns, filtered)
    }
}

impl Formulation {
    /// Verify metadata as well as row identity before reusing a solver revision.
    pub(crate) fn same_inputs(&self, other: &Self) -> bool {
        let (a, b) = (&self.data, &other.data);
        a.kinds == b.kinds
            && a.nonnegative == b.nonnegative
            && a.senses == b.senses
            && a.objective == b.objective
            && a.offset == b.offset
            && a.effective == b.effective
            && self.projection.columns().ids == other.projection.columns().ids
            && self.projection.rows() == other.projection.rows()
    }

    /// A bulk projection may rebuild its metadata from declarations. Retain
    /// the solver order only when both the sparse structure and all projected
    /// inputs remain identical apart from coefficient values.
    pub(crate) fn reuse_registered_order(&mut self, previous: &Self) {
        if Arc::ptr_eq(&self.matrix.indices, &previous.matrix.indices)
            && Arc::ptr_eq(&self.matrix.indptr, &previous.matrix.indptr)
            && Arc::ptr_eq(&self.matrix.rhs, &previous.matrix.rhs)
            && self.same_inputs(previous)
        {
            self.projection = previous.projection.with_matrix(self.matrix.clone());
        }
    }

    pub(crate) fn validate_registered(&self) -> Result<(), AlgebraError> {
        if let Some(bounds) = self.data.effective.as_deref() {
            if bounds.0.len() != self.matrix.columns || bounds.1.len() != self.matrix.columns {
                return Err(AlgebraError::Shape);
            }
            if bounds.0.iter().chain(&bounds.1).any(|v| v.is_nan()) {
                return Err(AlgebraError::InvalidScale);
            }
        }
        for &(column, value) in &self.data.objective {
            self.projection.columns().position(column)?;
            finite(value)?;
        }
        finite(self.data.offset)
    }

    /// Attach the frontend's exact row and column selection to a compiled
    /// matrix. The frontend has already normalized maximization to minimization.
    pub fn from_export(
        matrix: Arc<PackedSparse>,
        domains: (&[u8], &[u8], &[u8]),
        rows: Option<Vec<usize>>,
        senses: &[u8],
        objective: Vec<(usize, Number)>,
        offset: Number,
        effective: Option<(Vec<f64>, Vec<f64>)>,
    ) -> Result<Self, AlgebraError> {
        let (kinds, nonnegative, prefixes) = domains;
        if nonnegative.len() != matrix.columns
            || senses.iter().any(|s| !matches!(s, b'<' | b'='))
            || objective
                .iter()
                .any(|&(column, _)| column >= matrix.columns)
            || rows.as_ref().map_or(matrix.rhs.len(), Vec::len) != senses.len()
        {
            return Err(AlgebraError::Shape);
        }
        let columns = SolverColumns::new(kinds, prefixes)?;
        let projection = SolverSession::capture(matrix.clone(), columns, rows)?;
        // Filtered entries are implied lower bounds, hence inequalities.
        let labels = if let Some(ids) = projection.rows() {
            let mut all = vec![b'<'; matrix.rhs.len()];
            for (&id, &sense) in ids.iter().zip(senses) {
                all[id] = sense;
            }
            all
        } else {
            senses.to_vec()
        };
        let data = Data {
            kinds: kinds.into(),
            nonnegative: nonnegative.into(),
            senses: labels.into(),
            objective,
            offset,
            sense: ObjectiveSense::Minimize,
            bounds: Arc::default(),
            effective: effective.map(Arc::new),
        };
        Ok(Self {
            matrix,
            data: Arc::new(data),
            projection,
        })
    }

    pub(crate) fn new(
        matrix: Arc<PackedSparse>,
        kinds: Vec<u8>,
        nonnegative: Vec<u8>,
        senses: Vec<u8>,
        goal: Option<&(Affine, ObjectiveSense)>,
        bounds: Arc<Bounds>,
    ) -> Result<Self, AlgebraError> {
        let (objective, offset, sense) = if let Some((batch, sense)) = goal {
            let costs = batch.costs(0)?;
            let offset = costs.offset;
            (costs.grouped()?, offset, *sense)
        } else {
            (Vec::new(), Number::Integer(0), ObjectiveSense::Minimize)
        };
        for (_, value) in &objective {
            finite(*value)?;
        }
        matrix.data.iter().try_for_each(finite)?;
        let data = Arc::new(Data {
            bounds,
            effective: None,
            kinds: kinds.into(),
            nonnegative: nonnegative.into(),
            senses: senses.into(),
            objective,
            offset,
            sense,
        });
        let projection = data.project(matrix.clone())?;
        Ok(Self {
            matrix,
            data,
            projection,
        })
    }

    pub(crate) fn refresh(
        &self,
        matrix: Arc<PackedSparse>,
        rows: &BTreeSet<usize>,
    ) -> Result<Self, AlgebraError> {
        let mut rebuild = false;
        for &row in rows {
            rebuild |= self.data.omitted(&matrix, row) != self.data.omitted(&self.matrix, row);
            for i in matrix.indptr.at(row)..matrix.indptr.at(row + 1) {
                finite(matrix.data.at(i))?;
            }
        }
        let projection = if rebuild {
            self.data.project(matrix.clone())?
        } else {
            self.projection.with_matrix(matrix.clone())
        };
        Ok(Self {
            matrix,
            data: self.data.clone(),
            projection,
        })
    }

    pub fn session(&self) -> SolverSession {
        self.projection.clone()
    }

    /// Original row IDs and exact entries for column-oriented adapters.
    pub fn selected_rows(&self) -> (Arc<PackedSparse>, Vec<usize>) {
        let rows = self
            .projection
            .rows()
            .map_or_else(|| (0..self.matrix.rhs.len()).collect(), <[usize]>::to_vec);
        (self.matrix.clone(), rows)
    }

    pub fn matrix(&self) -> &PackedSparse {
        &self.matrix
    }

    fn solver_bounds(&self) -> Result<(Vec<f64>, Vec<f64>), AlgebraError> {
        let data = &self.data;
        let columns = self.projection.columns();
        let effective = data
            .effective
            .as_ref()
            .map(|b| (b.0.as_slice(), b.1.as_slice()));
        let (mut lower, mut upper) = columns.bounds(&data.kinds, &data.nonnegative, effective)?;
        for (&column, &(lo, hi)) in data.bounds.iter() {
            if let Ok(i) = columns.position(column) {
                let i = i as usize;
                lower[i] = lo.unwrap_or(lower[i]);
                upper[i] = hi.unwrap_or(upper[i]).min(upper[i]);
            }
        }
        if effective.is_some() || !data.bounds.is_empty() {
            columns.intersect_binary(&data.kinds, &mut lower, &mut upper)?;
        }
        Ok((lower, upper))
    }

    pub fn inputs(&self) -> Result<SolverInputs, AlgebraError> {
        let data = &self.data;
        let columns = self.projection.columns();
        let rows =
            self.matrix
                .solver_rows(columns, self.projection.rows(), &self.selected_senses())?;
        let (lower, upper) = self.solver_bounds()?;
        let cost = columns.costs(data.objective.iter().map(|&(i, c)| (i, c.real())))?;
        let integer = columns
            .ids
            .iter()
            .map(|&i| data.kinds[i as usize] != b'C')
            .collect();
        Ok(SolverInputs {
            rows,
            lower,
            upper,
            cost,
            integer,
            offset: data.offset.real(),
            sense: data.sense,
        })
    }
}

impl Formulation {
    /// Retain the sparse coefficient buffers. Recompute row retention and
    /// active columns after fixing a price-only column or an implied bound.
    pub(crate) fn fixed(
        &self,
        rhs: Arc<crate::PackedNumbers>,
        prices: Vec<(usize, Number)>,
        offset: Number,
    ) -> Result<Self, AlgebraError> {
        let matrix = Arc::new(PackedSparse {
            rhs,
            ..(*self.matrix).clone()
        });
        let mut data = (*self.data).clone();
        if !prices.is_empty() {
            let mut costs = crate::affine_storage::ColumnSums::default();
            for (column, value) in data.objective.into_iter().chain(prices) {
                costs.add(column, value)?;
            }
            for &(_, value) in &costs.entries {
                finite(value)?;
            }
            data.objective = costs.entries;
        }
        data.offset = data.offset.checked_add(offset)?;
        finite(data.offset)?;
        let projection = data.project(matrix.clone())?;
        Ok(Self {
            matrix,
            data: Arc::new(data),
            projection,
        })
    }
}
