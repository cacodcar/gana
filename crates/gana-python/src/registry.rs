//! Retain each Python root once. Registry slots and offsets live in gana-core.

use gana_core::Registry;
use pyo3::class::{PyTraverseError, PyVisit};
use pyo3::exceptions::{PyIndexError, PyOverflowError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyTuple;
use std::collections::HashMap;

type Layout = Vec<(Py<PyAny>, usize, usize)>;
type Runs = Vec<(usize, usize)>;

/// Identity keys are valid only while their strong references are held.
/// Keys are never exported or persisted, and equality never builds a constraint.
#[pyclass(module = "gana._native")]
#[derive(Default)]
pub(crate) struct MemberRegistry {
    pub(crate) registry: Registry,
    owners: Vec<Py<PyAny>>,
    slots: HashMap<usize, usize>,
}

impl MemberRegistry {
    fn slot(&self, root: &Py<PyAny>) -> Option<usize> {
        self.slots.get(&(root.as_ptr() as usize)).copied()
    }

    fn retain(&mut self, root: Py<PyAny>) {
        self.slots.insert(root.as_ptr() as usize, self.owners.len());
        self.owners.push(root);
    }
}

#[pymethods]
impl MemberRegistry {
    #[new]
    fn new() -> Self {
        Self::default()
    }

    fn __traverse__(&self, visit: PyVisit<'_>) -> Result<(), PyTraverseError> {
        for root in &self.owners {
            visit.call(root)?;
        }
        Ok(())
    }

    fn __clear__(&mut self) {
        *self = Self::default();
    }

    fn __len__(&self) -> usize {
        self.registry.len()
    }

    /// Growth appends a span but does not retain another copy of its root.
    fn append(&mut self, root: Py<PyAny>, start: usize, count: usize) -> PyResult<()> {
        let owner = self.slot(&root).unwrap_or(self.owners.len());
        self.registry
            .append(owner, start, count)
            .map_err(PyOverflowError::new_err)?;
        if count > 0 && owner == self.owners.len() {
            self.retain(root);
        }
        Ok(())
    }

    fn locate(&self, py: Python<'_>, position: usize) -> PyResult<(Py<PyAny>, usize)> {
        let (owner, member) = self
            .registry
            .locate(position)
            .ok_or_else(|| PyIndexError::new_err("registry position out of range"))?;
        Ok((self.owners[owner].clone_ref(py), member))
    }

    /// An inspection is detached, including historical pickle state.
    fn records(&self, py: Python<'_>) -> Layout {
        self.registry
            .spans()
            .iter()
            .map(|s| (self.owners[s.owner].clone_ref(py), s.start, s.end))
            .collect()
    }

    /// Check the captured storage roots against the live decision and interval
    /// tables. A miss needs Python validation for anonymous or retired owners.
    fn covers(&self, other: &Self, owners: &Bound<'_, PyTuple>) -> PyResult<bool> {
        for owner in owners {
            let root = owner.getattr("root")?;
            let key = root.as_ptr() as usize;
            if !self.slots.contains_key(&key) && !other.slots.contains_key(&key) {
                return Ok(false);
            }
        }
        Ok(true)
    }

    /// Price accounts depend on physical columns, even after family growth.
    fn references(&self, root: Py<PyAny>, columns: Vec<usize>) -> bool {
        let Some(slot) = self.slot(&root) else {
            return false;
        };
        columns.into_iter().any(|column| {
            self.registry
                .locate(column)
                .is_some_and(|(owner, _)| owner == slot)
        })
    }

    /// Prepare the next registry before warnings or user-visible changes.
    fn replacement(
        &self,
        py: Python<'_>,
        old: Py<PyAny>,
        new: Py<PyAny>,
        old_len: usize,
        new_len: usize,
    ) -> PyResult<(Self, Runs)> {
        if self.slot(&new).is_some() {
            return Err(PyValueError::new_err("Replacement requires a fresh owner"));
        }
        let slot = self.slot(&old).unwrap_or(self.owners.len());
        let plan = self
            .registry
            .replace(slot, old_len, new_len)
            .map_err(PyValueError::new_err)?;
        let mut result = Self {
            registry: plan.registry,
            ..Self::default()
        };
        for (i, root) in self.owners.iter().enumerate() {
            let source = if i == slot { &new } else { root };
            result.retain(source.clone_ref(py));
        }
        if slot == self.owners.len() && new_len > 0 {
            result.retain(new);
        }
        let columns = plan.columns.into_iter().map(|r| (r.start, r.end)).collect();
        Ok((result, columns))
    }
}

type OwnerMap<'py> = (Bound<'py, PyTuple>, Vec<usize>, Vec<usize>);

/// Keep the left dependencies in place. Assign each right dependency one
/// slot by storage identity, preserving repeated references and argument order.
#[pyfunction]
pub(crate) fn merge_owners<'py>(
    left: &Bound<'py, PyTuple>,
    right: &Bound<'py, PyTuple>,
) -> PyResult<OwnerMap<'py>> {
    let left_slots = (0..left.len()).collect();
    if right.is_empty() {
        return Ok((left.clone(), left_slots, Vec::new()));
    }
    let mut owners: Vec<_> = left.iter().collect();
    let mut slots: HashMap<_, _> = owners
        .iter()
        .enumerate()
        .map(|(i, root)| (root.as_ptr() as usize, i))
        .collect();
    let mut right_slots = Vec::with_capacity(right.len());
    for root in right {
        let slot = slots.entry(root.as_ptr() as usize).or_insert_with(|| {
            let next = owners.len();
            owners.push(root);
            next
        });
        right_slots.push(*slot);
    }
    let merged = if owners.len() == left.len() {
        left.clone()
    } else {
        PyTuple::new(left.py(), owners)?
    };
    Ok((merged, left_slots, right_slots))
}
