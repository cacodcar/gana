//! Solution identity. Feed bounded batches to Python's existing digest.

use gana_core::PackedSparse;
use pyo3::exceptions::{PyIndexError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyBytes;

/// Append a decimal identifier or exponent without allocating per value.
pub(crate) fn decimal(out: &mut String, mut value: usize) {
    let mut digits = [0; usize::MAX.ilog10() as usize + 1];
    let mut start = digits.len();
    loop {
        start -= 1;
        digits[start] = b'0' + (value % 10) as u8;
        value /= 10;
        if value == 0 {
            break;
        }
    }
    out.push_str(std::str::from_utf8(&digits[start..]).expect("ASCII digits"));
}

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
        out.push_str(if exponent == 0 { "0x0." } else { "0x1." });
        // A binary64 fraction always spans thirteen hexadecimal digits.
        let mut fraction = [0; 13];
        for (n, digit) in fraction.iter_mut().rev().enumerate() {
            *digit = b"0123456789abcdef"[((bits >> (4 * n)) & 15) as usize];
        }
        out.push_str(std::str::from_utf8(&fraction).expect("hexadecimal digits"));
        let power = exponent.max(1) - 1023;
        out.push_str(if power < 0 { "p-" } else { "p+" });
        decimal(out, power.unsigned_abs() as usize);
    }
}

/// Compilation has already combined duplicate columns. Retain the column
/// numbers of the original program even if the solver reorders decisions.
fn terms(out: &mut String, items: &[(usize, f64)]) {
    let mut separator = "";
    for &(column, value) in items {
        if value != 0.0 {
            out.push_str(separator);
            out.push('[');
            decimal(out, column);
            out.push_str(", \"");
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
        out.push_str("[\"");
        out.push(prefix);
        decimal(&mut out, column);
        out.push_str("\", \"");
        out.push(kind);
        out.push_str(if bounded { "\", true]" } else { "\", false]" });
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

/// Reproduce the explicit version-two label stream for a verified ordered
/// run. Python supplies JSON-escaped names, including any surrogate pairs.
#[pyfunction]
fn fingerprint_labels<'py>(
    py: Python<'py>,
    name: &str,
    parent: &str,
    first: usize,
    position: usize,
    count: usize,
) -> PyResult<Bound<'py, PyBytes>> {
    if count > 4096 || first.checked_add(count).is_none() || position.checked_add(count).is_none() {
        return Err(PyValueError::new_err("Invalid coordinate batch"));
    }
    let mut out = String::new();
    for n in 0..count {
        out.push_str("\n[\"");
        out.push_str(name);
        out.push('[');
        decimal(&mut out, first + n);
        out.push_str("]\", [[");
        out.push_str(parent);
        out.push_str(", ");
        decimal(&mut out, position + n);
        out.push_str("]]]");
    }
    Ok(PyBytes::new(py, out.as_bytes()))
}

/// These identity encoders are independent of the row compilation.
pub(crate) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(fingerprint_labels, module)?)?;
    module.add_function(wrap_pyfunction!(fingerprint_columns, module)?)?;
    module.add_function(wrap_pyfunction!(fingerprint_terms, module)?)?;
    Ok(())
}
