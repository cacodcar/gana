//! Batch affine bindings; coefficient conversion happens outside storage locks.

use gana_core::{Affine, AlgebraError, Membership, Number, Row, Term};
use pyo3::exceptions::{PyIndexError, PyOverflowError, PyValueError, PyZeroDivisionError};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyInt, PyList};
use std::collections::{HashMap, HashSet};
use std::sync::OnceLock;

use crate::{error, members::MemberTable, NativeSelector, NumericPayload, NumericSnapshot};

type Ids = (usize, usize, usize);
type PublicRow = (Vec<(usize, usize, Py<PyAny>)>, Py<PyAny>);
type EncodedRow = (Vec<Ids>, Vec<Py<PyAny>>, Py<PyAny>);

/// Optional constraint metadata, separate from immutable coefficient storage.
#[pyclass(frozen, module = "gana._native")]
pub(crate) struct RowMembership {
    inner: Membership,
}

#[pymethods]
impl RowMembership {
    /// Export only row positions involving one stable symbolic member.
    fn rows(&self, owner: usize, member: usize) -> Vec<usize> {
        self.inner.rows(owner, member).to_vec()
    }

    /// Reserved buffer estimate; excludes allocator/hash overhead and wrappers.
    fn buffer_bytes(&self) -> usize {
        self.inner.buffer_bytes()
    }
}

/// Preserve Python integers; overflow requests the established Python compiler.
pub(crate) fn number(value: &Bound<'_, PyAny>) -> PyResult<Number> {
    if value.is_instance_of::<PyInt>() {
        Ok(Number::Integer(value.extract()?))
    } else {
        Ok(Number::Real(value.extract()?))
    }
}

/// Reconstruct the original number kind only when an explicit export is needed.
pub(crate) fn export_number(py: Python<'_>, value: Number) -> PyResult<Py<PyAny>> {
    match value {
        Number::Integer(value) => Ok(value.into_pyobject(py)?.into_any().unbind()),
        Number::Real(value) => Ok(value.into_pyobject(py)?.into_any().unbind()),
    }
}

/// CPython 3.14 extended compensated summation to integer addends.
pub(crate) fn compensate_integers(py: Python<'_>) -> bool {
    py.version_info() >= (3, 14)
}

/// Keep shape/nonlinear errors distinct from the lossless-fallback signal.
pub(crate) fn algebra_error(value: AlgebraError) -> PyErr {
    match value {
        AlgebraError::Overflow => {
            PyOverflowError::new_err("affine operation requires Python numeric semantics")
        }
        AlgebraError::Shape => PyValueError::new_err("incompatible affine row counts"),
        AlgebraError::InvalidScale => {
            PyValueError::new_err("Constraint scaling requires finite nonzero factors")
        }
        AlgebraError::ZeroDivisor => {
            PyZeroDivisionError::new_err("Cannot divide a constraint by zero")
        }
        AlgebraError::Nonlinear => PyValueError::new_err("nonlinear operation is unsupported"),
        AlgebraError::Index => PyIndexError::new_err("affine row or owner position out of range"),
    }
}

/// Decode serialized rows before publishing an immutable native batch.
fn decode_row(py: Python<'_>, data: EncodedRow) -> PyResult<Row> {
    let (ids, coefficients, offset) = data;
    if ids.len() != coefficients.len() {
        return Err(algebra_error(AlgebraError::Shape));
    }
    let terms = ids
        .into_iter()
        .zip(coefficients)
        .map(|((owner, member, column), value)| {
            Ok(Term {
                owner,
                member,
                column,
                coefficient: number(value.bind(py))?,
            })
        })
        .collect::<PyResult<_>>()?;
    Ok(Row {
        terms,
        offset: number(offset.bind(py))?,
    })
}

/// Shared immutable rows with an optional membership index for lazy metadata.
#[pyclass(frozen, module = "gana._native")]
pub(crate) struct AffineRows {
    pub(crate) inner: Affine,
    pub(crate) goal: Option<Box<gana_core::Objective>>,
    membership: OnceLock<HashSet<(usize, usize)>>,
}

impl AffineRows {
    /// Derived membership is allocated only if scalar metadata asks for it.
    pub(crate) fn wrap(inner: Affine) -> Self {
        Self {
            inner,
            membership: OnceLock::new(),
            goal: None,
        }
    }

    /// Only a scalar reduction has a unique objective row.
    fn objective(&self) -> PyResult<Vec<(usize, Number)>> {
        if self.inner.len() != 1 {
            return Err(algebra_error(AlgebraError::Shape));
        }
        self.inner
            .costs(0)
            .and_then(|row| row.grouped())
            .map_err(algebra_error)
    }
}

#[pymethods]
impl AffineRows {
    /// Retain the signed projection together with its source until registration.
    fn objective_cost(&self, maximize: bool) -> PyResult<Self> {
        use gana_core::ObjectiveSense::{Maximize, Minimize};
        let sense = if maximize { Maximize } else { Minimize };
        let goal = gana_core::Objective::new(&self.inner, sense).map_err(algebra_error)?;
        let mut rows = Self::wrap(goal.cost().clone());
        rows.goal = Some(Box::new(goal));
        Ok(rows)
    }

    /// Restore detached coefficients; no Python object enters the core.
    #[new]
    pub(crate) fn new(py: Python<'_>, rows: Vec<EncodedRow>) -> PyResult<Self> {
        Ok(Self::wrap(Affine::new(
            rows.into_iter()
                .map(|row| decode_row(py, row))
                .collect::<PyResult<_>>()?,
        )))
    }

    /// Read a coherent native parameter batch without exporting Python scalars.
    #[staticmethod]
    fn numeric(handle: &Bound<'_, PyAny>) -> PyResult<Self> {
        let values = if let Ok(payload) = handle.extract::<PyRef<'_, NumericPayload>>() {
            payload
                .inner
                .all()
                .and_then(|snapshot| snapshot.values())
                .map_err(error)?
        } else {
            handle
                .extract::<PyRef<'_, NumericSnapshot>>()?
                .inner
                .values()
                .map_err(error)?
        };
        Ok(Self::wrap(Affine::constants(
            values.into_iter().map(Number::Real).collect(),
        )))
    }

    /// Convert staging coefficients in one call, preserving integer exactness.
    #[staticmethod]
    fn constants(py: Python<'_>, values: Vec<Py<PyAny>>) -> PyResult<Self> {
        let values = values
            .iter()
            .map(|value| number(value.bind(py)))
            .collect::<PyResult<_>>()?;
        Ok(Self::wrap(Affine::constants(values)))
    }

    /// Read selected variable IDs and solver columns without Python wrappers.
    #[staticmethod]
    fn variables(table: &MemberTable) -> PyResult<Self> {
        if let Some((member, column, len)) = table.consecutive()? {
            return Affine::consecutive(member, column, len)
                .map(Self::wrap)
                .map_err(algebra_error);
        }
        table.indexed_variables().map(Self::wrap)
    }

    /// Expand complete ordered products using their captured extents.
    fn expand_axes(
        &self,
        source: Vec<(usize, usize)>,
        axes: Vec<(usize, usize)>,
    ) -> PyResult<Option<Self>> {
        self.inner
            .expand_axes(&source, &axes)
            .map(|rows| rows.map(Self::wrap))
            .map_err(crate::axes::error)
    }

    /// Build a shifted product without constructing scalar variable wrappers.
    #[staticmethod]
    #[pyo3(signature=(table, axes=None, *, offsets=None))]
    fn window(
        table: &MemberTable,
        axes: Option<Vec<Vec<Option<usize>>>>,
        offsets: Option<Vec<crate::axes::Shift>>,
    ) -> PyResult<Option<Self>> {
        let result = match (axes, offsets) {
            (Some(keys), None) => table.window(keys)?,
            (None, Some(steps)) => table.offset_window(steps)?,
            _ => {
                return Err(PyValueError::new_err(
                    "Expected either explicit axes or ordered offsets",
                ))
            }
        };
        Ok(result.map(Self::wrap))
    }

    /// One affine term per row, advancing by consecutive member and column IDs.
    fn is_run(&self) -> bool {
        self.inner.is_run()
    }

    /// Grouped rows can be restored directly from this projected batch.
    fn is_weighted_pattern(&self) -> bool {
        self.inner.is_weighted_pattern()
    }

    /// Return a fresh handle so compiled snapshots keep their original data.
    fn with_coefficient(
        &self,
        row: usize,
        term: usize,
        value: &Bound<'_, PyAny>,
    ) -> PyResult<Self> {
        let next = self
            .inner
            .with_coefficient(row, term, number(value)?)
            .map_err(algebra_error)?;
        Ok(Self::wrap(next))
    }

    /// Resolve all positions and values before changing the shared batch.
    fn with_coefficients(
        &self,
        py: Python<'_>,
        row: usize,
        changes: Vec<(usize, Py<PyAny>)>,
    ) -> PyResult<Self> {
        let edits = changes
            .into_iter()
            .map(|(term, value)| Ok((term, number(value.bind(py))?)))
            .collect::<PyResult<Vec<_>>>()?;
        self.inner
            .with_coefficients(row, &edits)
            .map(Self::wrap)
            .map_err(algebra_error)
    }

    /// Test an ordered pair of complete variable families.
    fn identity(&self, first: usize, second: usize) -> bool {
        self.inner.identity(first, second)
    }

    /// Project surviving rows without reconstructing Python term dictionaries.
    fn project(&self, shifts: Vec<Option<usize>>) -> PyResult<Self> {
        Ok(Self::wrap(
            self.inner.project(&shifts).map_err(algebra_error)?,
        ))
    }

    /// Count active coefficients after repeated columns have been combined.
    fn nonzeros(&self) -> PyResult<usize> {
        let mut count = 0;
        for i in 0..self.inner.len() {
            let entries = self.inner.matrix(i).map_err(algebra_error)?;
            count += entries.iter().filter(|(_, c)| c.real() != 0.0).count();
        }
        Ok(count)
    }

    /// Validate the selected factors and normalize signs before multiplying rows.
    #[pyo3(signature=(rows,digits,inequality,divide,source=None))]
    fn relation_factors(
        &self,
        rows: usize,
        digits: Vec<(usize, Vec<usize>)>,
        inequality: bool,
        divide: bool,
        source: Option<&Self>,
    ) -> PyResult<Self> {
        if let Some(source) = source {
            if source.inner.len() != rows {
                return Err(algebra_error(AlgebraError::Shape));
            }
            return source
                .inner
                .scale_relation(&self.inner, &digits, inequality, divide)
                .map(Self::wrap)
                .map_err(algebra_error);
        }
        self.inner
            .relation_factors(rows, &digits, inequality, divide)
            .map(Self::wrap)
            .map_err(algebra_error)
    }

    /// Scale all symbolic rows using a compact parameter projection.
    fn scale_indexed(&self, factors: &Self, digits: Vec<(usize, Vec<usize>)>) -> PyResult<Self> {
        Ok(Self::wrap(
            self.inner
                .scale_indexed(&factors.inner, &digits)
                .map_err(algebra_error)?,
        ))
    }

    /// Compute aligned addition, subtraction or numerical scaling in one call.
    fn combine(
        &self,
        other: &Self,
        left: Vec<usize>,
        right: Vec<usize>,
        operation: &str,
    ) -> PyResult<Self> {
        Ok(Self::wrap(
            self.inner
                .combine(&other.inner, (&left, &right), operation)
                .map_err(algebra_error)?,
        ))
    }

    /// Apply a no-growth edit without transferring unchanged coordinates.
    fn replace_at(
        &self,
        other: &Self,
        destinations: Vec<usize>,
        owners: Vec<usize>,
    ) -> PyResult<Self> {
        self.inner
            .replace_at(&other.inner, &destinations, &owners)
            .map(Self::wrap)
            .map_err(algebra_error)
    }

    /// Preflight numeric inputs before publishing a named declaration.
    #[pyo3(signature = (theta=None, *, relation=true))]
    fn validate(&self, theta: Option<Vec<bool>>, relation: bool) -> PyResult<()> {
        self.inner
            .validate(theta.as_deref(), relation)
            .map_err(|error| {
                if error == AlgebraError::InvalidScale {
                    PyValueError::new_err("Affine coefficients and offsets must be finite")
                } else {
                    algebra_error(error)
                }
            })
    }

    /// Apply a validated coordinate plan without projecting Python scalar rows.
    fn splice(&self, other: &Self, positions: Vec<usize>, owners: Vec<usize>) -> PyResult<Self> {
        Ok(Self::wrap(
            self.inner
                .splice(&other.inner, &positions, &owners)
                .map_err(algebra_error)?,
        ))
    }

    /// Select rows without copying terms; nested views retain one native owner.
    fn take(&self, positions: Vec<usize>) -> PyResult<Self> {
        Ok(Self::wrap(
            self.inner.take(positions).map_err(algebra_error)?,
        ))
    }

    /// Accept a coordinate selector directly, including nested Cartesian axes.
    fn select(&self, positions: &NativeSelector) -> PyResult<Self> {
        Ok(Self::wrap(
            self.inner.select(&positions.inner).map_err(algebra_error)?,
        ))
    }

    /// Reduce all rows without transferring their positions through Python.
    #[pyo3(signature=(*,promote=false))]
    fn sum_all(&self, py: Python<'_>, promote: bool) -> PyResult<Self> {
        if promote {
            return self
                .inner
                .reduce_rows(None, compensate_integers(py))
                .map(Self::wrap)
                .map_err(algebra_error);
        }
        let positions = (0..self.inner.len()).collect();
        Ok(Self::wrap(
            self.inner.sum(&[positions]).map_err(algebra_error)?,
        ))
    }

    /// Reduce coordinate groups prepared by the frontend without scalar rows.
    fn sum_groups(&self, groups: Vec<Vec<usize>>) -> PyResult<Self> {
        Ok(Self::wrap(self.inner.sum(&groups).map_err(algebra_error)?))
    }

    /// Sum the actual coordinate groups, retaining compensated real offsets.
    #[pyo3(signature = (table, axis, ranks=None))]
    fn sum_sparse(
        &self,
        py: Python<'_>,
        table: &MemberTable,
        axis: usize,
        ranks: Option<HashMap<usize, usize>>,
    ) -> PyResult<(Self, MemberTable)> {
        let mut groups = table.group_axis(axis)?;
        if let Some(ranks) = ranks {
            groups = groups.ordered(&ranks);
        }
        if groups.rows.iter().map(Vec::len).sum::<usize>() != self.inner.len() {
            return Err(algebra_error(AlgebraError::Shape));
        }
        let result = Self::wrap(
            self.inner
                .reduce_rows(Some(&groups.rows), compensate_integers(py))
                .map_err(algebra_error)?,
        );
        Ok((result, MemberTable::projected(groups.keys)?))
    }

    /// Reduce a compact Cartesian domain without Python position lists.
    #[pyo3(signature=(shape,axis,*,promote=false))]
    fn sum_axis(
        &self,
        py: Python<'_>,
        shape: Vec<usize>,
        axis: usize,
        promote: bool,
    ) -> PyResult<Self> {
        if promote {
            return self
                .inner
                .reduce_axis(&shape, axis, compensate_integers(py))
                .map(Self::wrap)
                .map_err(algebra_error);
        }
        Ok(Self::wrap(
            self.inner.sum_axis(&shape, axis).map_err(algebra_error)?,
        ))
    }

    /// Keep the interpreter's summation policy even after promotion.
    fn sum_axis_python(&self, py: Python<'_>, shape: Vec<usize>, axis: usize) -> PyResult<Self> {
        self.inner
            .sum_axis_promoted(&shape, axis, compensate_integers(py))
            .map(Self::wrap)
            .map_err(algebra_error)
    }

    /// Retain native term reduction when Python supplies compensated offsets.
    fn sum_terms(&self, groups: Option<Vec<Vec<usize>>>) -> PyResult<Self> {
        let groups = groups.unwrap_or_else(|| vec![(0..self.inner.len()).collect()]);
        Ok(Self::wrap(
            self.inner.sum_terms(&groups).map_err(algebra_error)?,
        ))
    }

    /// Preserve Python reduction semantics and concatenate terms just once.
    fn sum_python(&self, py: Python<'_>, groups: Option<Vec<Vec<usize>>>) -> PyResult<Self> {
        self.inner
            .sum_promoted(groups.as_deref(), compensate_integers(py))
            .map(Self::wrap)
            .map_err(algebra_error)
    }

    /// Export only offsets, avoiding variable or scalar-expression wrappers.
    fn offsets(&self, py: Python<'_>) -> PyResult<Vec<Py<PyAny>>> {
        self.inner
            .values()
            .map(|row| export_number(py, row.offset))
            .collect()
    }

    /// Retain all reduced parameter values in a new, independently editable owner.
    fn parameter_offsets(&self) -> PyResult<crate::NumericOwner> {
        let values = self.inner.values().map(|row| row.offset.real()).collect();
        crate::NumericOwner::new(values)
    }

    fn with_rhs(&self, position: usize, rhs: &Bound<'_, PyAny>) -> PyResult<Self> {
        self.inner
            .with_rhs(position, number(rhs)?)
            .map(Self::wrap)
            .map_err(algebra_error)
    }

    /// Attach offsets computed with Python's established numeric sum policy.
    fn with_offsets(&self, py: Python<'_>, values: Vec<Py<PyAny>>) -> PyResult<Self> {
        let values = values
            .iter()
            .map(|value| number(value.bind(py)))
            .collect::<PyResult<_>>()?;
        Ok(Self::wrap(
            self.inner.with_offsets(values).map_err(algebra_error)?,
        ))
    }

    /// Expose the number of rows independently of compatibility materialization.
    fn __len__(&self) -> usize {
        self.inner.len()
    }

    fn public_row(&self, py: Python<'_>, position: usize, theta: Vec<bool>) -> PyResult<PublicRow> {
        let (terms, rhs) = self
            .inner
            .public_row(position, &theta)
            .map_err(algebra_error)?;
        let terms = terms
            .into_iter()
            .map(|(slot, member, a)| Ok((slot, member, crate::evaluation::export(py, a)?)))
            .collect::<PyResult<_>>()?;
        Ok((terms, crate::evaluation::export(py, rhs)?))
    }

    /// Export one row's coefficients when the public API requests them.
    fn coefficients(&self, py: Python<'_>, position: usize) -> PyResult<Vec<Py<PyAny>>> {
        self.inner
            .costs(position)
            .map_err(algebra_error)?
            .terms
            .map(|(_, value)| export_number(py, value))
            .collect()
    }

    /// Export column occurrences, preserving repetitions and order.
    fn columns(&self, position: usize) -> PyResult<Vec<usize>> {
        Ok(self
            .inner
            .costs(position)
            .map_err(algebra_error)?
            .terms
            .map(|(column, _)| column)
            .collect())
    }

    /// Export the ordinary affine offset, including exact integer constants.
    fn offset(&self, py: Python<'_>, position: usize) -> PyResult<Py<PyAny>> {
        export_number(
            py,
            self.inner.costs(position).map_err(algebra_error)?.offset,
        )
    }

    /// Export only referenced columns. An explicit zero keeps its column live.
    fn objective_matrix<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let result = PyDict::new(py);
        for (column, cost) in self.objective()? {
            result.set_item(column, export_number(py, cost)?)?;
        }
        Ok(result)
    }

    /// Fill the public vector in registration order, including unused columns.
    fn objective_vector<'py>(&self, py: Python<'py>, width: usize) -> PyResult<Bound<'py, PyList>> {
        let costs = self.objective()?;
        let result = PyList::new(py, [0])?
            .as_sequence()
            .repeat(width)?
            .cast_into::<PyList>()?;
        for (column, cost) in costs {
            if column >= width {
                return Err(algebra_error(AlgebraError::Index));
            }
            result.set_item(column, export_number(py, cost)?)?;
        }
        Ok(result)
    }

    /// Aggregate repeated solver columns in native code with checked arithmetic.
    fn matrix(&self, py: Python<'_>, position: usize) -> PyResult<Vec<(usize, Py<PyAny>)>> {
        self.inner
            .matrix(position)
            .map_err(algebra_error)?
            .into_iter()
            .map(|(column, value)| Ok((column, export_number(py, value)?)))
            .collect()
    }

    /// Test objective membership in amortized constant time after its first read.
    fn contains(&self, owner: usize, member: usize) -> bool {
        self.membership
            .get_or_init(|| {
                self.inner
                    .values()
                    .flat_map(|row| row.terms.into_iter().map(|term| (term.owner, term.member)))
                    .collect()
            })
            .contains(&(owner, member))
    }

    /// Build optional ordered membership metadata without exporting all terms.
    fn membership(&self) -> RowMembership {
        RowMembership {
            inner: Membership::new(&self.inner),
        }
    }

    /// Explicit serialization exports data, never native addresses or locks.
    pub(crate) fn export(&self, py: Python<'_>) -> PyResult<Vec<EncodedRow>> {
        self.inner
            .values()
            .map(|row| {
                let ids = row
                    .terms
                    .iter()
                    .map(|term| (term.owner, term.member, term.column))
                    .collect();
                let coefficients = row
                    .terms
                    .iter()
                    .map(|term| export_number(py, term.coefficient))
                    .collect::<PyResult<_>>()?;
                Ok((ids, coefficients, export_number(py, row.offset)?))
            })
            .collect()
    }
}
