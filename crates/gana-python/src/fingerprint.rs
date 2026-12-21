//! Version 1 solution identity. Feed bounded batches to Python's existing digest.

use gana_core::PackedSparse;
use pyo3::exceptions::{PyIndexError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyBytes;
use std::fmt::Write;

/// Reproduce Python's float.hex() spelling after canonicalizing signed zero.
fn number(out: &mut String, value: f64) {
    if value == 0.0 {
        out.push_str("0x0.0p+0");
    } else if value.is_nan() {
        out.push_str("nan");
    } else if value.is_infinite() {
        out.push_str(if value.is_sign_negative() {
            "-inf"
        } else {
            "inf"
        });
    } else {
        if value.is_sign_negative() {
            out.push('-');
        }
        let bits = value.to_bits();
        let exponent = ((bits >> 52) & 0x7ff) as i32;
        let mantissa = bits & ((1 << 52) - 1);
        let leading = u8::from(exponent != 0);
        let power = exponent.max(1) - 1023;
        write!(out, "0x{leading}.{mantissa:013x}p{power:+}").unwrap();
    }
}

/// Compilation has already combined duplicate columns. Retain the column
/// numbers of the original program even if the solver reorders decisions.
fn terms(out: &mut String, items: &[(usize, f64)]) {
    let mut separator = "";
    for &(column, value) in items {
        if value != 0.0 {
            write!(out, "{separator}[{column}, \"").unwrap();
            number(out, value);
            out.push_str("\"]");
            separator = ", ";
        }
    }
}

pub(crate) fn rows<'py>(
    py: Python<'py>,
    matrix: &PackedSparse,
    selected: Vec<usize>,
    senses: &str,
) -> PyResult<Bound<'py, PyBytes>> {
    if selected.len() != senses.len() || !senses.bytes().all(|s| matches!(s, b'<' | b'=')) {
        return Err(PyValueError::new_err(
            "Expected one valid sense for each selected row",
        ));
    }
    let mut out = String::new();
    let mut entries = Vec::new();
    for (row, sense) in selected.into_iter().zip(senses.bytes()) {
        if row >= matrix.rhs.len() {
            return Err(PyIndexError::new_err("Row exceeds sparse matrix"));
        }
        if !out.is_empty() {
            out.push('\n');
        }
        out.push_str("[\"");
        out.push(sense as char);
        out.push_str("\", \"");
        number(&mut out, matrix.rhs.at(row).real());
        out.push_str("\", [");
        entries.clear();
        for offset in matrix.indptr.at(row)..matrix.indptr.at(row + 1) {
            entries.push((matrix.indices.at(offset), matrix.data.at(offset).real()));
        }
        entries.sort_unstable_by_key(|entry| entry.0);
        terms(&mut out, &entries);
        out.push_str("]]");
    }
    Ok(PyBytes::new(py, out.as_bytes()))
}

/// Match the solver labels and domain flags of the selected columns.
#[pyfunction]
fn fingerprint_columns<'py>(
    py: Python<'py>,
    columns: Vec<usize>,
    kinds: &[u8],
    nonnegative: &[u8],
) -> PyResult<Bound<'py, PyBytes>> {
    let mut out = String::new();
    for column in columns {
        if column >= kinds.len() || column >= nonnegative.len() {
            return Err(PyIndexError::new_err("Missing column domain"));
        }
        let kind = kinds[column] as char;
        let prefix = match kind {
            'B' => 'X',
            'C' | 'I' => 'V',
            _ => return Err(PyValueError::new_err("Unknown column domain")),
        };
        let bounded = kind == 'B' || nonnegative[column] != 0;
        if !out.is_empty() {
            out.push_str(", ");
        }
        write!(out, r#"["{prefix}{column}", "{kind}", {bounded}]"#).unwrap();
    }
    Ok(PyBytes::new(py, out.as_bytes()))
}

/// Encode one ordered batch of the sparse objective without outer brackets.
#[pyfunction]
fn fingerprint_terms<'py>(py: Python<'py>, items: Vec<(usize, f64)>) -> Bound<'py, PyBytes> {
    let mut out = String::new();
    terms(&mut out, &items);
    PyBytes::new(py, out.as_bytes())
}

/// The two header components are independent of the row compilation.
pub(crate) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(fingerprint_columns, module)?)?;
    module.add_function(wrap_pyfunction!(fingerprint_terms, module)?)?;
    Ok(())
}
