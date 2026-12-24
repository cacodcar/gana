//! Original decision IDs, sparse account map and PPOPT transfer buffers.
use crate::solver::put;
use gana_core::{PriceMap, Projection, ProjectionError};
use pyo3::exceptions::{PyOverflowError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyDict;

type Products = Vec<(usize, usize, f64)>;
pub(crate) type Lift = (Vec<usize>, Vec<usize>, Vec<usize>, Vec<f64>, Products);

pub(crate) fn prices((decisions, starts, indices, values, products): Lift) -> PriceMap {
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
    rows: Vec<gana_core::AccountRow>,
) -> PyResult<Lift> {
    let map = PriceMap::accounts(width, records, rows).map_err(error)?;
    Ok((
        map.decisions,
        map.starts,
        map.indices,
        map.values,
        map.products,
    ))
}

#[pyfunction]
pub fn recover_prices(data: Lift, decisions: Vec<f64>, point: Vec<f64>) -> PyResult<Vec<f64>> {
    prices(data).recover(&decisions, &point).map_err(error)
}
