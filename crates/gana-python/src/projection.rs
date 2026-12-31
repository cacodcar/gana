//! Original decision IDs, sparse account map and PPOPT transfer buffers.
use crate::members::MemberTable;
use crate::solver::put;
use gana_core::{PriceMap, Projection, ProjectionError};
use pyo3::exceptions::{PyOverflowError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyDict;

#[derive(FromPyObject)]
pub(crate) enum PriceColumns<'py> {
    Selected(PyRef<'py, MemberTable>),
    Explicit(Vec<usize>),
}

impl PriceColumns<'_> {
    fn numbers(self) -> PyResult<Vec<usize>> {
        match self {
            Self::Selected(table) => Ok(table.columns()?.into_iter().map(|(_, n)| n).collect()),
            Self::Explicit(ids) => Ok(ids),
        }
    }
}

fn price_error(reason: gana_core::PriceError) -> PyErr {
    use gana_core::PriceError::*;
    pyo3::exceptions::PyValueError::new_err(match reason {
        Nonfinite => "A price multiplier must be finite",
        Dimensions => "Account, quantity and price dimensions do not match",
        Conflict => "Account already has a different unit price",
        Stale => "Source formulation changed during price registration",
    })
}

pub(crate) type PriceInputs<'py> = (PriceColumns<'py>, PriceColumns<'py>, PriceColumns<'py>);

/// Read only overlapping records, including mappings restored from older files.
fn overlapping(
    existing: &Bound<'_, PyDict>,
    accounts: &[usize],
) -> PyResult<Vec<gana_core::UnitPrice>> {
    let mut previous = Vec::new();
    if existing.is_empty() {
        return Ok(previous);
    }
    for &a in accounts {
        if let Some(term) = existing.get_item(a)? {
            previous.push((
                a,
                term.getattr("quantity")?.extract()?,
                term.getattr("theta")?.extract()?,
                term.getattr("scale")?.extract()?,
            ));
        }
    }
    Ok(previous)
}

pub(crate) fn register_prices(
    model: &mut gana_core::RegisteredModel,
    expected: u64,
    columns: PriceInputs<'_>,
    scale: f64,
    existing: &Bound<'_, PyDict>,
) -> PyResult<Vec<gana_core::UnitPrice>> {
    let accounts = columns.0.numbers()?;
    let quantities = columns.1.numbers()?;
    let thetas = columns.2.numbers()?;
    let previous = overlapping(existing, &accounts)?;
    model
        .register_prices(
            expected,
            (&accounts, &quantities, &thetas),
            scale,
            &previous,
        )
        .map_err(price_error)
}

type Products = Vec<(usize, usize, f64)>;
type Parts = (Vec<usize>, Vec<usize>, Vec<usize>, Vec<f64>, Products);

/// Reuse the immutable map for every policy query and solver projection.
#[pyclass(frozen, module = "gana._native")]
pub(crate) struct PriceLift(PriceMap);

#[pymethods]
impl PriceLift {
    #[new]
    fn new(parts: Parts) -> Self {
        Self(from_parts(parts))
    }
    fn parts(&self) -> Parts {
        let m = &self.0;
        (
            m.decisions.clone(),
            m.starts.clone(),
            m.indices.clone(),
            m.values.clone(),
            m.products.clone(),
        )
    }
    fn __getnewargs__(&self) -> (Parts,) {
        (self.parts(),)
    }
}

#[derive(FromPyObject)]
pub(crate) enum Lift<'py> {
    Native(PyRef<'py, PriceLift>),
    Legacy(Parts),
}
pub(crate) fn prices(lift: Lift<'_>) -> PriceMap {
    match lift {
        Lift::Native(v) => v.0.clone(),
        Lift::Legacy(data) => from_parts(data),
    }
}
fn from_parts((decisions, starts, indices, values, products): Parts) -> PriceMap {
    PriceMap {
        decisions,
        starts,
        indices,
        values,
        products,
    }
}

pub(crate) fn error(value: ProjectionError) -> PyErr {
    PyValueError::new_err(match value {
        ProjectionError::Quantity => "A priced quantity cannot depend on another price",
        ProjectionError::Cycle => "Cyclic price account definitions",
        ProjectionError::Wide => {
            return PyOverflowError::new_err("Projection requires wide integers")
        }
        ProjectionError::Shape => "Incompatible parametric revision or dimensions",
        ProjectionError::Product => {
            "A priced account creates a parameter-dependent constraint matrix"
        }
        ProjectionError::Infeasible => "Infeasible constant constraint after substituting prices",
        ProjectionError::Sign => {
            "Nonnegativity of a priced account depends on the price or the sign of its quantity"
        }
    })
}

pub(crate) fn buffers(py: Python<'_>, values: Projection) -> PyResult<Bound<'_, PyDict>> {
    let result = PyDict::new(py);
    for (key, data) in [
        ("A", values.a),
        ("b", values.b),
        ("F", values.f),
        ("c", values.c),
        ("H", values.h),
        ("A_t", values.domain),
        ("b_t", values.limits),
        ("c_c", vec![values.offset]),
    ] {
        put(&result, key, data.into_iter().map(f64::to_ne_bytes))?;
    }
    result.set_item("equality_indices", values.equalities)?;
    Ok(result)
}

#[pyfunction]
pub fn price_map(
    width: usize,
    records: Vec<gana_core::UnitPrice>,
    rows: &Bound<'_, PyAny>,
) -> PyResult<PriceLift> {
    let rows = if rows.is_instance_of::<pyo3::types::PyTuple>() {
        rows.extract::<crate::regions::Axes<'_>>()?
            .rows(gana_core::RowSelection::Equalities)?
            .into_iter()
            .map(gana_core::DeclaredRow::account)
            .collect::<Result<_, _>>()
            .map_err(error)?
    } else {
        rows.extract()?
    };
    PriceMap::accounts(width, records, rows)
        .map(PriceLift)
        .map_err(error)
}

#[pyfunction]
pub fn recover_prices(data: Lift, decisions: Vec<f64>, point: Vec<f64>) -> PyResult<Vec<f64>> {
    prices(data).recover(&decisions, &point).map_err(error)
}
