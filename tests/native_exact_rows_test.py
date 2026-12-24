"""Exact declared rows, including cancellation before float64 conversion."""

from fractions import Fraction

import pytest
from scipy.sparse import csr_matrix

from gana import Prg, V, _native, inf
from tests.exact_inputs import integer


def test_exact_rows_aggregate_before_rounding_and_detach_exports():
    high = 2**140
    wide = high + 3
    terms = [(2, wide), (0, wide), (1, -high), (2, -high), (1, high)]
    rows = _native.ExactRows([(terms, -wide), ([], Fraction(1, 3))], 3)
    assert rows.shape == (2, 3)
    assert rows.parts() == ([3, wide, 0], [2, 0, 1], [0, 3, 3])
    assert rows.rhs() == [-wide, Fraction(1, 3)]
    matrix = csr_matrix(rows.parts(), shape=rows.shape, dtype=float)
    assert matrix.toarray().tolist() == [[float(high), 0, 3], [0, 0, 0]]
    assert matrix.nnz == 3
    matrix.data[:] = 0
    rows.parts()[0][1] = 0
    rows.rhs()[0] = 0
    rows.dense()[0][0] = 0
    assert rows.dense() == [[wide, 0, 3], [0, 0, 0]]
    assert rows.rhs()[0] == -wide


def test_exact_rows_apply_the_declared_shape_without_dense_storage():
    last = 2**32 + 5
    rows = _native.ExactRows([([(last, Fraction(1, 3))], 0)], last + 1)
    assert rows.parts() == ([Fraction(1, 3)], [last], [0, 1])
    assert _native.ExactRows([], 7).shape == (0, 7)
    assert _native.ExactRows([([], 2)], 0).dense() == [[]]
    with pytest.raises(IndexError):
        _native.ExactRows([([(last, 1)], 0)], last)


def test_wide_objective_stays_exact_before_solver_conversion():
    value = 2**140 + 3
    p = Prg()
    p.x, p.y = V(), V()
    p.limit = p.x + p.y <= 1
    p.cost = inf(
        integer(value) * p.x + integer(value) * p.y - integer(value - 3) * p.x
    )
    with p.reuse():
        assert p.C == [3, value]
        assert p.cost.matrix == {0: 3, 1: value}
        p.C[1] = 0
        assert p.C == [3, value]
        p.cost = inf(2 * p.y)
        assert p.C == [0, 2]
