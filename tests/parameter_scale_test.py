"""Independent checks of coordinate-aware parameter multiplication."""

from copy import deepcopy

import numpy as np
import pytest

from gana import I, P, Prg, V, sigma
from gana.backends.native.algebra import _LEGACY, NativeRows


@pytest.fixture(params=[False, True], ids=["native", "legacy"])
def legacy(request):
    """Exercise ordinary construction and compatibility compilation."""
    token = _LEGACY.set(request.param)
    try:
        yield request.param
    finally:
        _LEGACY.reset(token)


def model():
    """Register 18 columns in arc, day, hour order."""
    p = Prg()
    p.arc, p.day, p.hour = I(size=2), I(size=3), I(size=3)
    p.flow = V(p.arc, p.day, p.hour)
    p.price = P(p.day, _=[2, 0, -5])
    return p


@pytest.mark.parametrize("right", [False, True])
def test_scale_reduction_and_snapshot(legacy, right):
    """Every affine term follows its output day, including the offset."""
    p = model()
    reduced = sigma(3 * p.flow + 4, p.hour)
    f = reduced * p.price if right else p.price * reduced
    p.price._[:] = [7, 11, 13]
    expected = np.array([2, 0, -5, 2, 0, -5])
    p.limit = f <= 100
    rows = np.kron(np.diag(3 * expected), np.ones((1, 3)))
    np.testing.assert_array_equal(p.A, rows)
    np.testing.assert_array_equal(p.B, 100 - 12 * expected)
    if not legacy:
        assert isinstance(f, NativeRows)
        assert p.flow._symbol_storage.states == {}
        assert f[4].A == [0, 0, 0]
        assert "_legacy_cache" not in f.__dict__
        assert deepcopy(f)[2].B == 60
    assert [row.A for row in f] == [[3 * k] * 3 for k in expected]
    assert f.B == list(-12 * expected)
    for variable in p.flow:
        variable.X[0] = 2
    assert f.solution() == list(30 * expected)


def test_single_row_slice_and_nondivisible_subset(legacy):
    """Index selection may use only part of a longer coefficient table."""
    p = model()
    selected = p.flow(p.arc[:1], p.day[2:], p.hour[:1])
    result = selected * p.price
    assert len(result) == 1
    assert result[0].matrix == {6: -5}
    assert result.A == [[-5]]
    f = sigma(p.flow, p.hour)(p.arc, p.day[::-2]) * p.price
    assert f.A == [[-5] * 3, [2] * 3] * 2


def test_indexed_constant_preserves_nondivisible_slice(legacy):
    """A named coefficient table can have the same value at every key."""
    p = model()
    reduced = sigma(p.flow, p.hour)(p.arc, p.day[1:])
    result = P(p.day, _=5) * reduced
    assert result[0].matrix == {3: 5, 4: 5, 5: 5}
    assert result.A == [[5] * 3] * 4
