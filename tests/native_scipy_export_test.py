"""Detached CSR exports with exact snapshots and checked index widths."""

from importlib import import_module
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.sparse import csr_matrix

from gana import I, Prg, V, _native
from gana.backends.native import export
from tests.exact_inputs import integer


def compiled_rows(rows, columns):
    """Build a sparse fixture without declaring all the unused columns."""
    native = import_module("gana._native")
    return native.SparseRows([native.AffineRows(rows)], columns)


def public_csr(monkeypatch, compiled):
    """Expose only views so a per-entry list export would fail."""
    p = Prg()
    source = SimpleNamespace(shape=compiled.shape, views=compiled.views)
    monkeypatch.setattr(p, "_compile_constraints", lambda: source)
    return p.A_sparse


@pytest.mark.parametrize(
    ("columns", "column", "dtype"),
    [
        (2**31 - 1, 2**31 - 2, np.int32),
        (2**31, 3, np.int64),
        (2**31 + 2, 2**31 + 1, np.int64),
        (2**32 + 5, 2**32 + 4, np.int64),
        (2**63 - 1, 2**63 - 2, np.int64),
    ],
)
def test_full_shape_and_high_columns_select_safe_width(
    monkeypatch, columns, column, dtype
):
    """A wide final column cannot wrap onto an earlier low column."""
    row = ([(0, 0, column), (0, 1, 2)], [7, -3], 0)
    source = compiled_rows([row, ([], [], -1)], columns)
    matrix = public_csr(monkeypatch, source)
    assert matrix.shape == (2, columns)
    assert matrix.indices.dtype == matrix.indptr.dtype == dtype
    assert matrix.indices.tolist() == [column, 2]
    assert matrix.indptr.tolist() == [0, 2, 2]
    assert matrix.data.tolist() == [7, -3]
    assert not matrix.has_sorted_indices
    if column >= 2**31:
        with pytest.raises(OverflowError):
            source.views()[1].solver_buffer()


def test_checked_width_includes_row_count_and_final_pointer():
    """Exercise large dimensions without allocating billions of entries."""
    limit = 2**31 - 1
    assert export.index_dtype((limit, 1), limit) is np.int32
    assert export.index_dtype((limit + 1, 1), 0) is np.int64
    assert export.index_dtype((1, 1), limit + 1) is np.int64
    with pytest.raises(OverflowError):
        export.index_dtype((1, 2**63), 1)


def test_signed_index_overflow_fails_before_any_truncation(monkeypatch):
    high = 2**63
    source = compiled_rows([([(0, 0, high)], [2], 0)], high + 1)
    with pytest.raises(OverflowError):
        public_csr(monkeypatch, source)
    with pytest.raises(OverflowError):
        source.views()[1].solver_buffer(wide_indices=True)
    assert source.parts()[1] == [high]


@pytest.mark.parametrize(("n", "m"), [(0, 0), (0, 5), (3, 0), (3, 7)])
def test_empty_sparse_shapes(monkeypatch, n, m):
    source = compiled_rows([([], [], 0)] * n, m)
    matrix = public_csr(monkeypatch, source)
    assert isinstance(matrix, csr_matrix)
    assert matrix.shape == (n, m) and matrix.nnz == 0
    assert matrix.data.dtype == np.float64
    assert matrix.indptr.tolist() == [0] * (n + 1)


def test_exact_numeric_rows_and_float_export_agree_across_blocks(monkeypatch):
    big = 2**120 + 1
    row = ([(0, 0, 3)], [big], big)
    mixed = (
        [(0, 0, 2), (0, 1, 1), (0, 2, 0), (0, 3, 1)],
        [-0.0, big, 5e-324, -big],
        0.25,
    )
    source = compiled_rows([row] * 4095 + [mixed, row], 4)
    matrix = public_csr(monkeypatch, source)
    expected = csr_matrix(source.parts(), shape=source.shape, dtype=float)
    for field in ("data", "indices", "indptr"):
        actual, reference = getattr(matrix, field), getattr(expected, field)
        assert actual.dtype == reference.dtype
        assert actual.tobytes() == reference.tobytes()
    assert matrix.nnz == 4099
    # The compiler accumulates from zero, so the stored sum is +0.0.
    assert matrix.data[-4] == 0 and not np.signbit(matrix.data[-4])
    assert matrix.data[-3] == 0
    assert source.parts()[0][-1] == big
    assert source.rhs()[-1] == -big


def test_writes_are_detached_from_reused_compilation_and_other_exports():
    p = Prg()
    p.i = I(size=3)
    p.x, p.y = V(p.i), V(p.i)
    p.cap = 3 * p.y + p.x <= 5
    with p.reuse():
        snapshot = p._compile_constraints()
        first, second = p.A_sparse, p.A_sparse
        for name in ("data", "indices", "indptr"):
            left, right = getattr(first, name), getattr(second, name)
            assert left.flags.writeable and not np.shares_memory(left, right)
            left[:] = 0
        assert p._compile_constraints() is snapshot
        assert (
            second.toarray().tolist() == p.A_sparse.toarray().tolist() == p.A
        )
        assert snapshot.parts()[1] == [3, 0, 4, 1, 5, 2]
    del p, snapshot
    assert second[1, 4] == 3


def test_oversized_exact_coefficients_keep_python_fallback():
    """An integer wider than i128 can still be exported as a float."""
    p = Prg()
    p.x = V()
    p.limit = 2 * p.x <= 5
    value = 2**140 + 3
    p.overwrite = True
    p.limit = integer(value) * p.x <= 5
    assert isinstance(p._compile_constraints(), _native.ExactRows)
    matrix = p.A_sparse
    assert matrix[0, 0] == float(value)
    matrix.data[0] = 0
    assert p.A == [[value]] and p.B == [5]
