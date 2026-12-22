"""Scalar divisors apply to every output period of a shifted variable."""

import numpy as np
import pytest

from gana import I, P, Prg, V


@pytest.mark.parametrize("step", [-4, -2, -1, 1, 2, 4])
@pytest.mark.parametrize("divisor", [2, -2.5])
def test_shifted_division_rows(step, divisor):
    p = Prg()
    p.day = I(size=4)
    p.stock = V(p.day)
    p.receipts = P(p.day, _=[4, 5, 6, 7])
    neighbor = p.stock(p.day + step)
    carry = neighbor / divisor
    p.balance = p.stock == carry + p.receipts

    expected = np.eye(4) - np.eye(4, k=step) / divisor
    np.testing.assert_array_equal(p.A, expected)
    np.testing.assert_array_equal(p.B, [4, 5, 6, 7])
    assert carry.P == ((1 / divisor) * neighbor).P


def test_shifted_zero_divisor():
    p = Prg()
    p.day = I(size=4)
    p.stock = V(p.day)
    with pytest.raises(ZeroDivisionError):
        _ = p.stock(p.day - 2) / 0
