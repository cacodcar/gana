"""Actual coordinates determine sparse subtotals and their column order."""

from copy import deepcopy

import numpy as np
import pytest

from gana import I, P, Prg, V, inf, sigma
from gana.indexing.coordinates import Positions


def sparse_grid():
    """The first site lacks hour zero. Both sites lack hour two."""
    p = Prg()
    p.site, p.hour, p.unit = I(size=2), I(size=4), I(size=2)
    x = V(p.site, p.hour, p.unit)
    for i, key in enumerate(list(x.map)):
        if i not in (2, 3, 7, 8, 10, 15):
            del x.map[key]
    p.x = x
    return p


def test_nested_subtotals_keep_coordinates_native_until_inspection():
    p = sparse_grid()
    first = sigma(2 * p.x + 1, p.site)
    last = sigma(first, p.unit)
    assert isinstance(first._native_domain[1], Positions)
    assert isinstance(last._native_domain[1], Positions)
    assert not p.x._symbol_storage.states
    p.limit = last <= 10
    p.cost = inf(sigma(last))
    assert list(last._native_domain[1]) == [(p.hour[i],) for i in (0, 1, 3)]
    assert last[1].P == [0, 4, 1]
    assert p.B == [9, 7, 8]
    assert p.C == [2] * 6 and p.cost.constant == 6
    expected = [[0, 0, 0, 2, 0, 0], [2, 2, 0, 0, 2, 0], [0, 0, 2, 0, 0, 2]]
    np.testing.assert_array_equal(p.A_sparse.toarray(), expected)
    snapshot = deepcopy(p)
    weights = P(_=[7, 2, 2, 2, 2, 2])
    p.limit |= sigma(sigma(weights * p.x + 1, p.site), p.unit) <= 10
    assert p.A_sparse[1, 0] == 7
    np.testing.assert_array_equal(snapshot.A_sparse.toarray(), expected)


def test_sparse_projection_keeps_grouped_keys_and_reordered_limits():
    p = sparse_grid()
    first = sigma(p.x, p.site)
    selected = first(p.hour[1:2], p.unit[::-1])
    assert selected[0].P == [1] and selected[1].P == [0, 4]
    last = sigma(first, p.unit)
    p.cap = P(p.hour, _=[5, 7, 11, 13])
    with pytest.raises(ValueError, match="coverage"):
        p.bad = last <= p.cap
    hours = p.hour[:]
    hours._ = [p.hour[i] for i in (3, 0, 1)]
    p.limit = last <= p.cap(hours)
    assert p.B == [5, 7, 13]


def test_interleaved_columns_preserve_captured_selections():
    p = Prg()
    p.i, p.j = I(size=2), I(size=3)
    p.x = V(p.i, p.j, mutable=True)
    saved = 3 * p.x(p.i[::-1], p.j[::-2]) - 2
    p.y = V(p.j)
    p.extra = I("new")
    p.x |= V(p.extra, p.j)
    p.cost = inf(sigma(saved))
    p.cap = 2 * p.x + 1 <= 4
    assert p.cost.constant == -8
    assert p.C == [3, 0, 3, 3, 0, 3] + [0] * 6
    assert p.B == [3] * 9
    columns = [0, 1, 2, 3, 4, 5, 9, 10, 11]
    np.testing.assert_array_equal(
        p.A_sparse.toarray(), 2 * np.eye(12)[columns]
    )


def test_copy_of_sparse_groups_preserves_order_when_they_fill_a_product():
    """The first site covers only hour one and the second only hour zero."""
    p = Prg()
    p.site, p.hour, p.unit = (I(size=2) for _ in range(3))
    x = V(p.site, p.hour, p.unit)
    for i, key in enumerate(list(x.map)):
        if i in (0, 1, 6, 7):
            del x.map[key]
    p.x = x
    first = sigma(p.x, p.site)
    copied, unit = deepcopy((first, p.unit))
    for source, axis in ((first, p.unit), (copied, unit)):
        result = sigma(source, axis)
        assert result[0].P == [2, 3]
        assert result[1].P == [0, 1]
