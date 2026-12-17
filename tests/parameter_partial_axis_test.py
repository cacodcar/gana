"""Positional replacement must preserve shared coefficient coordinates."""

import pytest

from gana import I, P, Prg, V, sigma
from gana.backends.native.algebra import _LEGACY


@pytest.mark.parametrize("legacy", [False, True], ids=["native", "legacy"])
@pytest.mark.parametrize("reverse_price", [False, True])
def test_partial_match_requires_shared_days_in_order(legacy, reverse_price):
    """An unrelated row axis cannot disambiguate a change in day order."""
    p = Prg()
    p.arc, p.row, p.day, p.hour = I(size=2), I(size=2), I(size=3), I(size=2)
    p.flow = V(p.arc, p.day, p.hour)
    p.price = P(p.row, p.day, _=[2, 3, 5, 7, 11, 13])
    token = _LEGACY.set(legacy)
    try:
        daily = sigma(p.flow, p.hour)
        price = p.price
        if reverse_price:
            price = p.price(p.row, p.day[::-1])
        else:
            daily = daily(p.arc, p.day[::-1])
        with pytest.raises(ValueError, match="Ambiguous parameter"):
            _ = price * daily
    finally:
        _LEGACY.reset(token)
