"""Inventory balances with a scaled or negated adjacent period."""

import numpy as np
import pytest

from gana import I, P, Prg, V, inf, sigma


@pytest.mark.parametrize("receipts_first", [False, True])
@pytest.mark.parametrize("step", [-1, 1, -2, 2])
@pytest.mark.parametrize("factor", [0.9, -1])
def test_scaled_balance(step, factor, receipts_first):
    """Each missing neighbor contributes zero while its receipt survives."""
    p = Prg("inventory")
    p.day = I(size=4)
    p.stock = V(p.day)
    receipts = [4, 5, 6, 7] if step < 0 else [7, 6, 5, 4]
    p.receipts = P(p.day, _=receipts)
    neighbor = p.stock(p.day + step)
    carry = -neighbor if factor == -1 else factor * neighbor
    supply = p.receipts + carry if receipts_first else carry + p.receipts
    p.balance = p.stock == supply
    p.minimum = inf(sigma(p.stock))

    shift = np.eye(4, k=step)
    matrix = np.eye(4) - factor * shift
    expected = np.linalg.solve(matrix, receipts)
    np.testing.assert_array_equal(p.A, matrix)
    np.testing.assert_array_equal(p.B, receipts)
    assert carry.P == [np.flatnonzero(row).tolist() for row in shift]
    with pytest.raises(KeyError):
        carry.solution()

    for n in range(2):
        p.opt()
        assert p.n_solutions == n + 1
        assert [v.X[n] for v in p.stock] == pytest.approx(expected)
        assert carry.solution(n) == pytest.approx(factor * shift @ expected)
        assert supply.solution(n) == pytest.approx(expected)
        assert p.balance.function.solution(n) == pytest.approx([0] * 4)


def test_boundary_member():
    """Only the arithmetic result has a zero row at the shifted boundary."""
    p = Prg()
    p.day = I(size=3)
    p.stock = V(p.day)
    lag = p.stock(p.day - 1)
    carry = 0.9 * lag
    assert lag[0] is None
    assert carry[0].variables == []
    assert carry[0].eval() == 0
    assert carry[0].solution() == 0
    assert carry[0].longname == "0"
    assert carry[0].latex() == "0"
    assert carry[1].variables[0] is p.stock[0]


def test_shift_by_site():
    """A missing day contributes zero independently at each site."""
    p = Prg()
    p.site = I("east", "west")
    p.day = I(size=3)
    p.stock = V(p.site, p.day)
    carry = 0.5 * p.stock(p.site, p.day - 2)
    assert carry.P == [[], [], [0], [], [], [3]]
    assert carry.eval([[], [], [8], [], [], [10]]) == [0, 0, 4, 0, 0, 5]


def test_lag_of_partial_selection():
    """A day omitted from a selection stays missing inside the horizon."""
    p = Prg()
    p.day = I(size=4)
    p.stock = V(p.day)
    alternate_days = p.stock(p.day[::2])
    carry = 0.5 * alternate_days(p.day - 1)

    assert carry[0].eval() == 0
    assert carry[1].variables[0] is p.stock[0]
    assert carry[2] is None
    assert carry[3].variables[0] is p.stock[2]
