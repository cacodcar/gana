//! Coordinate tokens and symbolic records cross the boundary in batches.

use gana_core::Coordinates;
use pyo3::exceptions::PyIndexError;
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict, PyList, PyTuple};
use std::sync::Arc;

use crate::axes::{axis, Input};
use crate::bounds::{BoundBatch, Bounds};
use crate::{error, NativeSelector};

type ExportedRecord = (Vec<usize>, usize, Option<Bounds>);

#[derive(Clone, Debug)]
struct Record {
    number: usize,
    bounds: Option<Arc<Bounds>>,
}

#[derive(FromPyObject)]
enum AppendKeys {
    Plan(Py<Growth>),
    Tokens(Vec<Vec<usize>>),
}

/// Incoming positions remain paired with their native keys until commit.
#[pyclass(frozen, module = "gana._native")]
pub(crate) struct Growth(gana_core::Additions);

#[pymethods]
impl Growth {
    #[getter]
    fn positions(&self) -> Vec<usize> {
        self.0.positions.clone()
    }

    fn __len__(&self) -> usize {
        self.0.keys.len()
    }
}

/// A frozen axis product for lazy reads on a sparse or repeated selection.
#[pyclass(frozen, module = "gana._native")]
pub(crate) struct MemberWindow(gana_core::SelectionWindow<Record>);

#[pymethods]
impl MemberWindow {
    /// Both gaps read as None, but only interior omissions suppress a row.
    fn is_missing(&self, position: usize) -> PyResult<bool> {
        Ok(self.0.at(position).map_err(error)? == gana_core::WindowSlot::Missing)
    }

    fn at(&self, position: usize) -> PyResult<Option<usize>> {
        use gana_core::WindowSlot::*;
        match self.0.at(position).map_err(error)? {
            Member(local) => Ok(Some(local)),
            Padding | Missing => Ok(None),
        }
    }
}

/// One native coordinate table, optionally carrying exact theta intervals.
#[pyclass(frozen, weakref, module = "gana._native")]
pub(crate) struct MemberTable {
    inner: Coordinates<Record>,
}

impl MemberTable {
    /// Group selected local positions without exporting input coordinates.
    pub(crate) fn intervals(&self, start: usize, count: usize) -> PyResult<Vec<Arc<Bounds>>> {
        self.inner
            .span(start, count)
            .map_err(error)?
            .into_iter()
            .map(|r| {
                r.bounds.ok_or_else(|| {
                    pyo3::exceptions::PyValueError::new_err("Missing theta interval")
                })
            })
            .collect()
    }

    pub(crate) fn group_axis(&self, axis: usize) -> PyResult<gana_core::Groups> {
        self.inner.group_axis(axis).map_err(error)
    }

    /// Detect regular columns without allocating a vector of record pairs.
    pub(crate) fn consecutive(&self) -> PyResult<Option<(usize, usize, usize)>> {
        self.inner.consecutive(|r| r.number).map_err(error)
    }

    /// Preserve explicitly padded positions, distinguishing an interior miss.
    pub(crate) fn window(
        &self,
        axes: Vec<Vec<Option<usize>>>,
    ) -> PyResult<Option<gana_core::Affine>> {
        self.inner.window(axes, |r| r.number).map_err(error)
    }

    pub(crate) fn offset_window(
        &self,
        offsets: Vec<crate::axes::Shift>,
    ) -> PyResult<Option<gana_core::Affine>> {
        let Some(axes) = self.inner.cartesian_axes().map_err(error)? else {
            return Ok(None);
        };
        let shape: Vec<_> = axes.iter().map(Vec::len).collect();
        let steps: Vec<_> = offsets.into_iter().map(crate::axes::Shift::steps).collect();
        self.indexed_variables()?
            .offset_chains(&shape, &steps)
            .map(Some)
            .map_err(crate::affine::algebra_error)
    }

    pub(crate) fn indexed_variables(&self) -> PyResult<gana_core::Affine> {
        self.inner.indexed_variables(|r| r.number).map_err(error)
    }

    /// Retain projected tokens in the source dictionary with independent row IDs.
    pub(crate) fn projected(keys: Vec<Vec<usize>>) -> PyResult<Self> {
        let records = (0..keys.len())
            .map(|number| Record {
                number,
                bounds: None,
            })
            .collect();
        Ok(Self {
            inner: Coordinates::irregular(keys, records).map_err(error)?,
        })
    }

    /// Resolve columns in native code without decoding coordinates in Python.
    pub(crate) fn columns(&self) -> PyResult<Vec<(usize, usize)>> {
        Ok(self
            .inner
            .entries()
            .map_err(error)?
            .into_iter()
            .map(|(member, record)| (member, record.number))
            .collect())
    }
}

/// Keep variable/parameter records small; only theta rows allocate endpoints.
fn records(numbers: Vec<usize>, bounds: &Bound<'_, PyAny>) -> PyResult<Vec<Record>> {
    if bounds.is_instance_of::<BoundBatch>() {
        let batch = bounds.extract::<PyRef<'_, BoundBatch>>()?;
        return shared_records(numbers, batch.rows.len(), batch.rows.iter().cloned());
    }
    let decoded: Vec<Option<Bounds>> = bounds.extract()?;
    shared_records(
        numbers,
        decoded.len(),
        decoded.into_iter().map(|pair| pair.map(Arc::new)),
    )
}

/// Share immutable endpoints while assembling records before core locks.
fn shared_records(
    numbers: Vec<usize>,
    length: usize,
    bounds: impl IntoIterator<Item = Option<Arc<Bounds>>>,
) -> PyResult<Vec<Record>> {
    if numbers.len() != length {
        return Err(error(gana_core::StorageError::Length));
    }
    Ok(numbers
        .into_iter()
        .zip(bounds)
        .map(|(number, bounds)| Record { number, bounds })
        .collect())
}

#[pymethods]
impl MemberTable {
    /// Give a derived program an independently growable coordinate owner.
    fn detached(&self) -> PyResult<Self> {
        Ok(Self {
            inner: self.inner.detached().map_err(error)?,
        })
    }

    /// Convert all keys, IDs and endpoint strings before entering core locks.
    #[new]
    fn new(
        keys: Vec<Vec<usize>>,
        numbers: Vec<usize>,
        bounds: &Bound<'_, PyAny>,
    ) -> PyResult<Self> {
        Ok(Self {
            inner: Coordinates::new(keys, records(numbers, bounds)?).map_err(error)?,
        })
    }

    /// One consecutive block needs neither Python column IDs nor empty endpoints.
    #[staticmethod]
    fn numbered(axes: Vec<Vec<usize>>, start: usize) -> PyResult<Self> {
        let inner = Coordinates::numbered(axes, start, |number| Record {
            number,
            bounds: None,
        })
        .map_err(error)?;
        Ok(Self { inner })
    }

    /// Create compact coordinates from unique axis tokens in row-major order.
    #[staticmethod]
    fn cartesian(
        axes: Vec<Vec<usize>>,
        numbers: Vec<usize>,
        bounds: &Bound<'_, PyAny>,
    ) -> PyResult<Self> {
        Ok(Self {
            inner: Coordinates::cartesian(axes, records(numbers, bounds)?).map_err(error)?,
        })
    }

    /// Append coordinates and records atomically, preserving all earlier IDs.
    fn append(
        &self,
        keys: AppendKeys,
        numbers: Vec<usize>,
        bounds: &Bound<'_, PyAny>,
    ) -> PyResult<()> {
        let keys = match keys {
            AppendKeys::Plan(plan) => plan.get().0.keys.clone(),
            AppendKeys::Tokens(tokens) => tokens,
        };
        self.inner
            .append(keys, records(numbers, bounds)?)
            .map_err(error)
    }

    /// Map a lower-rank family to the actual rows of a sparse view.
    fn project(
        &self,
        source: &MemberTable,
        left: Vec<Input>,
        right: Vec<Input>,
        slots: Vec<Option<usize>>,
    ) -> PyResult<Option<Vec<usize>>> {
        let source_labels: Vec<_> = left.into_iter().map(axis).collect();
        let output_labels: Vec<_> = right.into_iter().map(axis).collect();
        self.inner
            .align(
                &source.inner,
                gana_core::Dictionary(&source_labels),
                gana_core::Dictionary(&output_labels),
                &slots,
            )
            .map_err(crate::axes::error)
    }

    fn group_rows(&self, slot: usize) -> PyResult<Vec<Vec<usize>>> {
        Ok(self.group_axis(slot)?.rows)
    }

    fn reduction_shape(&self, slot: usize) -> PyResult<Option<Vec<usize>>> {
        self.inner.reduction_shape(slot).map_err(error)
    }

    /// Export product axes, or None for irregular or appended coordinate tables.
    fn cartesian_axes(&self) -> PyResult<Option<Vec<Vec<usize>>>> {
        self.inner.cartesian_axes().map_err(error)
    }

    /// Number of members; root handles grow while selections remain fixed.
    fn __len__(&self) -> PyResult<usize> {
        self.inner.len().map_err(error)
    }

    /// Count mapping keys independently of repeated positional occurrences.
    fn distinct_len(&self) -> PyResult<usize> {
        self.inner.distinct_len().map_err(error)
    }

    /// Read the stable local owner ID without materializing a scalar wrapper.
    fn id(&self, position: usize) -> PyResult<usize> {
        self.inner.id(position).map_err(error)
    }

    /// Return one detached coordinate-token tuple.
    fn key(&self, position: usize) -> PyResult<Vec<usize>> {
        self.inner.key(position).map_err(error)
    }

    /// Serialize the numeric portion of a v2 sparse domain in Python JSON order.
    fn key_bytes<'py>(
        &self,
        py: Python<'py>,
        start: usize,
        stop: usize,
    ) -> PyResult<Bound<'py, PyBytes>> {
        if start > stop || stop > self.__len__()? {
            return Err(PyIndexError::new_err("Invalid coordinate range"));
        }
        let mut out = String::new();
        for position in start..stop {
            out.push_str("\n[");
            let mut separator = "";
            for token in self.key(position)? {
                out.push_str(separator);
                crate::fingerprint::decimal(&mut out, token);
                separator = ", ";
            }
            out.push(']');
        }
        Ok(PyBytes::new(py, out.as_bytes()))
    }

    fn selection_window(&self, axes: Vec<Vec<Option<usize>>>) -> PyResult<MemberWindow> {
        self.inner
            .selection_window(axes)
            .map(MemberWindow)
            .map_err(error)
    }

    /// Resolve a coordinate to its position in this view.
    fn lookup(&self, key: Vec<usize>) -> PyResult<usize> {
        self.inner.lookup(&key).map_err(error)
    }

    fn merge_positions(
        &self,
        keys: Vec<Vec<usize>>,
    ) -> PyResult<(Vec<usize>, Vec<usize>, Vec<usize>)> {
        let plan = self.inner.merge_positions(&keys).map_err(error)?;
        Ok((plan.slots, plan.additions, plan.sample))
    }

    fn additions(&self, tokens: Vec<Vec<usize>>, product: bool) -> PyResult<Growth> {
        self.inner
            .additions(tokens, product)
            .map(Growth)
            .map_err(error)
    }

    fn growth_table(&self) -> PyResult<Self> {
        Ok(Self {
            inner: self.inner.growth_table().map_err(error)?,
        })
    }

    /// Resolve a complete Python-converted key batch with one core read lock.
    fn lookup_many(&self, keys: Vec<Vec<usize>>) -> PyResult<Vec<usize>> {
        self.inner.lookup_many(&keys).map_err(error)
    }

    /// Select local positions, compacting regular progressions in native code.
    fn take(&self, positions: Vec<usize>) -> PyResult<Self> {
        Ok(Self {
            inner: self.inner.take(positions).map_err(error)?,
        })
    }

    /// Resolve axes directly; return matching source-local numeric membership.
    #[pyo3(signature = (axes, *, last=false))]
    fn product(&self, axes: Vec<Vec<usize>>, last: bool) -> PyResult<(Self, NativeSelector)> {
        let (inner, selector) = self.inner.product_for(axes, last).map_err(error)?;
        Ok((Self { inner }, NativeSelector { inner: selector }))
    }

    /// Capture fixed full membership in O(1), sharing all coordinate records.
    fn freeze(&self) -> PyResult<Self> {
        Ok(Self {
            inner: self.inner.freeze().map_err(error)?,
        })
    }

    /// Gather historical values in selection order without creating variables.
    /// Existing scalar histories take precedence, including explicit deletions.
    fn solution_list<'py>(
        &self,
        values: &Bound<'py, PyTuple>,
        states: &Bound<'py, PyDict>,
        number: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyList>> {
        let result = PyList::empty(values.py());
        if states.is_empty() {
            if let Some((_, first, len)) = self.consecutive()? {
                let end = first.saturating_add(len).min(values.len());
                for column in first..end {
                    result.append(values.get_item(column)?)?;
                }
                return Ok(result);
            }
        }
        for (member, column) in self.columns()? {
            if let Some(state) = states.get_item(member)? {
                let history = state.get_item("X")?;
                if history.contains(number)? {
                    result.append(history.get_item(number)?)?;
                }
            } else if column < values.len() {
                result.append(values.get_item(column)?)?;
            }
        }
        Ok(result)
    }

    /// Return a member's global model column number.
    fn number(&self, position: usize) -> PyResult<usize> {
        Ok(self.inner.get(position).map_err(error)?.number)
    }

    /// Export exact endpoint encodings; Python reconstructs integers after unlock.
    fn bounds(&self, position: usize) -> PyResult<Option<Bounds>> {
        Ok(self
            .inner
            .get(position)
            .map_err(error)?
            .bounds
            .map(|value| (*value).clone()))
    }

    /// Replace an already validated interval while keeping its column number.
    fn set_bounds(&self, position: usize, bounds: Bounds) -> PyResult<()> {
        let mut record = self.inner.get(position).map_err(error)?;
        record.bounds = Some(Arc::new(bounds));
        self.inner.set(position, record).map_err(error)
    }

    /// Export intervals in one coherent batch, before Python number reconstruction.
    fn all_bounds(&self) -> PyResult<Vec<Option<Bounds>>> {
        Ok(self
            .inner
            .values()
            .map_err(error)?
            .into_iter()
            .map(|record| record.bounds.map(|pair| (*pair).clone()))
            .collect())
    }

    /// Serialize detached table contents; never serialize locks or addresses.
    fn export(&self) -> PyResult<Vec<ExportedRecord>> {
        (0..self.__len__()?)
            .map(|position| {
                Ok((
                    self.key(position)?,
                    self.number(position)?,
                    self.bounds(position)?,
                ))
            })
            .collect()
    }
}
