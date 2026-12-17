"""A singleton price axis leaves exactly one coefficient per retained day."""

import numpy as np
import pytest

from gana import I, P, Prg, V, inf, sigma
from gana.backends.native.algebra import _LEGACY


@pytest.mark.parametrize("legacy", [False, True], ids=["native", "legacy"])
@pytest.mark.parametrize("extra_first", [False, True])
@pytest.mark.parametrize("sparse", [False, True])
def test_extra_singleton_does_not_displace_day(legacy, extra_first, sparse):
    """Price can put its one-member category before or after the day axis."""
    p = Prg()
    p.arc, p.day, p.hour = I(size=2), I(size=3), I(size=2)
    p.category = I("weekday")
    axes = (p.category, p.day) if extra_first else (p.day, p.category)
    p.price = P(*axes, _=[2, 3, 7])
    variable = V(p.arc, p.day, p.hour)
    rates = [2, 3, 7, 2, 3, 7]
    if sparse:
        for hour in p.hour:
            del variable.map[p.arc[0], p.day[1], hour]
        rates = [2, 7, 2, 3, 7]
    p.x = variable
    token = _LEGACY.set(legacy)
    try:
        weighted = p.price * sigma(p.x + P(_=1), p.hour)
        p.cost = inf(sigma(weighted))
        np.testing.assert_array_equal(p.C, np.repeat(rates, 2))
        assert p.cost.constant == 2 * sum(rates)
        assert [row.A for row in weighted] == [[rate, rate] for rate in rates]
        np.testing.assert_array_equal(weighted.B, -2 * np.array(rates))
    finally:
        _LEGACY.reset(token)
