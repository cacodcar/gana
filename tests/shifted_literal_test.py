"""Scalar multiplication keeps shifted hours lazy and preserves factor keys."""

from copy import deepcopy
from itertools import product

import numpy as np
import pytest
from scipy.sparse import diags

from gana import I, Prg, V


def test_long_inventory_balance_keeps_ordered_hours_lazy():
    p = Prg()
    size = 100_000
    p.hour = I(size=size)
    p.stock = V(p.hour)
    previous = p.stock(p.hour - 1)
    hours = p.hour._.family.cache
    assert len(hours) == 0
    carry = 0.9 * previous
    assert len(hours) == 0
    p.balance = p.stock - carry == 0
    expected = diags([1, -0.9], [0, -1], shape=(size, size))
    assert (p.A_sparse != expected).nnz == 0
    np.testing.assert_array_equal(p.B, np.zeros(size))
    assert len(hours) == 0
    assert not p.stock._symbol_storage.states


@pytest.mark.parametrize(
    ("steps", "sources"),
    [
        ((-2,), [None, None, 0, 1, 2]),
        ((2,), [2, 3, 4, None, None]),
        ((-2, 1), [None, 0, 1, 2, None]),
        ((1, -1), [None, 1, 2, 3, 4]),
        ((5,), [None] * 5),
    ],
)
def test_shifted_factor_keys_and_padded_rows(steps, sources):
    p = Prg()
    p.site, p.hour = I(size=2), I(size=5)
    p.stock = V(p.site, p.hour)
    axis = p.hour
    for step in steps:
        axis = axis + step
    carry = p.stock(p.site, axis) * 3
    assert len(p.hour._.family.cache) == 0
    assert len(p.site._.family.cache) == 0
    factor = carry.one
    keys = list(dict.fromkeys(sources))
    assert list(factor) == [3] * (2 * len(keys))
    expected = [None if i is None else p.hour[i] for i in keys]
    assert list(factor.map) == list(product(p.site, expected))
    assert [row.matrix for row in carry] == [
        {} if i is None else {5 * site + i: 3}
        for site in range(2)
        for i in sources
    ]


def test_shifted_product_freezes_keys_before_local_edits():
    p = Prg()
    p.hour = I(size=4)
    p.stock = V(p.hour)
    axis = p.hour - 2
    carry = 2 * p.stock(axis)
    copy = deepcopy(carry)
    assert len(p.hour._.family.cache) == 0
    axis._.reverse()
    assert list(carry.one.map) == [(None,), (p.hour[0],), (p.hour[1],)]
    carry.one._[1] = 9
    assert list(copy.one) == [2, 2, 2]
    assert carry[2].matrix == copy[2].matrix == {0: 2}


@pytest.mark.parametrize("step", [np.int32(-1), np.int64(2), np.uint64(3)])
def test_scalar_step_accepts_numpy_integers(step):
    """An integer supplied to step() describes one displacement."""
    p = Prg()
    p.hour = I(size=4)
    p.stock = V(p.hour)
    carry = 2 * p.stock(p.hour.step(step))
    assert len(p.hour._.family.cache) == 0
    expected = np.eye(4, k=int(step)) * 2
    p.balance = p.stock - carry == 0
    np.testing.assert_array_equal(p.A, np.eye(4) - expected)
