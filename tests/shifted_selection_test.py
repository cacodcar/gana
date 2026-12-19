"""Shifted coordinates with repeated outputs, sparse owners or paired gaps."""

import pytest

from gana import I, P, Prg, V, sigma


def test_repeated_days_retain_each_selected_column():
    """Two output slots for the same day refer to distinct following days."""
    p = Prg()
    p.site, p.day = I("east", "west"), I(size=4)
    p.stock = V(p.site, p.day)
    days = p.day[:]
    days._ = [p.day[i] for i in (0, 0, 2, 3)]
    window = (days + 1)[:3]
    carry = 2 * p.stock(p.site, window)
    assert sigma(carry, p.site).P == [[0, 2, 4, 6], [3, 7]]
    assert sigma(carry, window).P == [[0, 2, 3], [4, 6, 7]]


def test_shift_into_rectangular_window_of_sparse_owner():
    """The west site starts a day later but shares all three source days."""
    p = Prg()
    p.site, p.day = I("east", "west"), I(size=4)
    p.stock = V((p.site[:1], p.day), (p.site[1:], p.day[1:]))
    carry = 2 * p.stock(p.site, (p.day + 1)[:3])
    assert sigma(carry, p.site).P == [[1, 4], [2, 5], [3, 6]]
    assert sigma(carry, p.day).P == [[1, 2, 3], [4, 5, 6]]


@pytest.mark.parametrize("step", [-1, 1])
def test_shifted_variable_and_parameter_share_a_boundary(step):
    """Keep a jointly absent day missing and align the remaining values."""
    p = Prg()
    p.day = I(size=4)
    p.stock = V(p.day)
    p.inflow = P(p.day, _=[5, 6, 7, 8])
    window = p.day + step
    stock, inflow = p.stock(window), p.inflow(window)
    for supply in (stock + inflow, inflow + stock):
        assert len(supply) == 4
        for day, row in enumerate(supply):
            source = day + step
            if 0 <= source < 4:
                assert row.matrix == {source: 1}
                assert row.eval(2) == 2 + 5 + source
            else:
                assert row is None
