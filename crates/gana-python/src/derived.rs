//! Translate declaration metadata and contiguous solver buffers at the boundary.
use crate::affine::algebra_error;
use gana_core::{
    derived::{self, Endpoints, RowLayout},
    Reduction,
};
use pyo3::{
    exceptions::PyValueError,
    prelude::*,
    types::{PyBytes, PyList, PySequenceMethods},
};

pub(crate) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<Layout>()?;
    module.add_function(wrap_pyfunction!(continuous, module)?)?;
    module.add_class::<FamilyDomains>()?;
    module.add_function(wrap_pyfunction!(domain_flags, module)?)?;
    module.add_function(wrap_pyfunction!(nn_count, module)?)?;
    module.add_function(wrap_pyfunction!(bound_rows, module)?)?;
    module.add_function(wrap_pyfunction!(bound_matrix, module)?)?;
    module.add_function(wrap_pyfunction!(declared_limits, module)?)?;
    module.add_function(wrap_pyfunction!(select_limits, module)?)?;
    module.add_function(wrap_pyfunction!(retained_columns, module)?)?;
    module.add_function(wrap_pyfunction!(detailed_reduction, module)?)?;
    crate::transfer::register(module)
}

#[pyclass(name = "RowLayout", frozen, module = "gana._native")]
pub(crate) struct Layout(pub(crate) RowLayout);

#[pymethods]
impl Layout {
    #[new]
    fn new(groups: Vec<(usize, bool, bool)>, height: usize) -> PyResult<Self> {
        RowLayout::new(&groups, height)
            .map(Self)
            .map_err(|_| PyValueError::new_err("Unsupported constraint ordering"))
    }
    fn groups(&self) -> Vec<(usize, usize, bool)> {
        self.0.groups.clone()
    }
    fn window(&self, equality: bool) -> (usize, usize) {
        self.0.window(equality)
    }
}

type Rows = Vec<derived::BoundRow>;
#[pyfunction]
fn bound_rows(lower: Vec<f64>, upper: Vec<f64>) -> PyResult<Rows> {
    derived::bound_rows(&lower, &upper).map_err(algebra_error)
}

#[pyfunction]
#[pyo3(signature=(flags,bounds=None))]
fn bound_matrix<'py>(
    py: Python<'py>,
    flags: &[u8],
    bounds: Option<Endpoints>,
) -> PyResult<Bound<'py, PyList>> {
    let (width, rows) = if let Some((lo, hi)) = bounds {
        (lo.len(), bound_rows(lo, hi)?)
    } else {
        (flags.len(), derived::nonnegative_rows(flags))
    };
    let zero = PyList::new(py, [0.0_f64])?;
    let result = PyList::empty(py);
    for (j, a, _) in rows {
        let row = zero.as_sequence().repeat(width)?.cast_into::<PyList>()?;
        row.set_item(j, a)?;
        result.append(row)?;
    }
    Ok(result)
}

#[pyfunction]
fn declared_limits(flags: &[u8]) -> Endpoints {
    Reduction::declared(flags)
}
#[pyfunction]
fn select_limits(lower: Vec<f64>, upper: Vec<f64>, ids: Vec<usize>) -> PyResult<Endpoints> {
    Reduction::select(&lower, &upper, &ids).map_err(algebra_error)
}
#[pyfunction]
fn retained_columns(width: usize, removed: Vec<usize>) -> PyResult<Vec<usize>> {
    Reduction::retained(width, &removed).map_err(algebra_error)
}
#[pyfunction]
fn detailed_reduction(height: usize, width: usize, terms: usize) -> bool {
    Reduction::detailed(height, width, terms)
}

#[pyfunction]
fn nn_count(flags: &[u8]) -> usize {
    derived::nonnegative_columns(flags).count()
}

#[pyclass(frozen, module = "gana._native")]
struct FamilyDomains(derived::Families);
#[pymethods]
impl FamilyDomains {
    #[new]
    fn new(flags: Vec<u8>, lo: Vec<f64>, hi: Vec<f64>) -> PyResult<Self> {
        derived::Families::new(flags, lo, hi)
            .map(Self)
            .map_err(algebra_error)
    }
    fn fixed(&self, start: usize, end: usize, used: bool) -> bool {
        self.0.fixed(start, end, used)
    }
    fn alias(
        &self,
        target: (usize, usize),
        source: (usize, usize),
        batch: &crate::affine::AffineRows,
    ) -> bool {
        self.0.alias(target, source, &batch.inner)
    }
    fn project<'py>(
        &self,
        py: Python<'py>,
        removed: Vec<(usize, usize)>,
    ) -> PyResult<Bound<'py, PyList>> {
        let (lower, upper) = self.0.project(&removed).map_err(algebra_error)?;
        crate::sparse::reduction_buffers(
            py,
            Reduction {
                reasons: vec![],
                lower,
                upper,
            },
        )
    }
}

#[pyfunction]
fn domain_flags<'py>(
    py: Python<'py>,
    width: usize,
    spans: Vec<gana_core::DomainRun>,
    overrides: Vec<gana_core::DomainRun>,
) -> PyResult<Bound<'py, PyBytes>> {
    let flags =
        gana_core::Declarations::flags_for(width, spans, overrides).map_err(algebra_error)?;
    Ok(PyBytes::new(py, &flags))
}

pub(crate) fn export_equations(
    py: Python<'_>,
    rows: gana_core::ExactEquations,
) -> PyResult<Bound<'_, pyo3::types::PyDict>> {
    use crate::evaluation::export;
    use pyo3::types::PyDict;
    let result = PyDict::new(py);
    for (id, (terms, b)) in rows {
        let entries = PyDict::new(py);
        for (j, v) in terms {
            entries.set_item(j, export(py, v)?)?;
        }
        result.set_item(id, (entries, export(py, b)?))?;
    }
    Ok(result)
}

#[pyfunction]
fn continuous(flags: &[u8]) -> bool {
    derived::continuous(flags)
}
