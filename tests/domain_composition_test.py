"""Check the same stock equation after editing, binding and restoration."""

from copy import deepcopy

import pytest

from gana import I, P, Prg, V, sigma

from .exact_inputs import integer
from .objective_copy_test import roundtrip


def model():
    p = Prg()
    p.site, p.hour = I(size=2), I(size=3)
    p.stock = V(p.site, p.hour)
    p.made = V(p.hour)
    return p


def available(p):
    return p.stock(p.site, p.hour - 1) + p.made


def test_symbolic_prices_after_copy_and_serialization():
    p = model()
    p.price = P(p.hour, sym=True)
    p.limit = p.price * sigma(available(p), p.site) <= 100
    for saved in (deepcopy(p), roundtrip(p, "pickle"), p):
        bound = saved.instantiate(price=[2, 3, 5])
        assert bound.A == [
            [0, 0, 0, 0, 0, 0, 4, 0, 0],
            [3, 0, 0, 3, 0, 0, 0, 6, 0],
            [0, 5, 0, 0, 5, 0, 0, 0, 10],
        ]
        assert bound.B == [100] * 3


@pytest.mark.parametrize("power", [80, 145])
def test_exact_cancellation_survives_shift_and_simplification(power):
    p = model()
    x = available(p)
    high = 2**power
    result = integer(high + 3) * x - integer(high) * x
    for expression in (result, result.simplify()):
        total = sigma(expression, p.site)
        assert [row.matrix for row in total] == [
            {6: 6},
            {0: 3, 3: 3, 7: 6},
            {1: 3, 4: 3, 8: 6},
        ]


def test_shift_keeps_members_after_parent_edit():
    p = model()
    lag = p.hour - 1
    x = p.stock(p.site, lag) + p.made
    hours = list(p.hour)
    p.hour._.reverse()
    assert list(lag) == [None, hours[0], hours[1]]
    assert [r.matrix for r in x] == [
        {6: 1},
        {0: 1, 7: 1},
        {1: 1, 8: 1},
        {6: 1},
        {3: 1, 7: 1},
        {4: 1, 8: 1},
    ]
