"""Check solved balances and matrix labels for indexed programs."""

import numpy as np
import pytest

from gana import I, P, Prg, V, inf, sigma


@pytest.mark.parametrize(
    ("step", "receipts", "stock"),
    [(-1, [4, 2, 2], [4, 6, 8]), (1, [2, 2, 4], [8, 6, 4])],
)
def test_boundary_balance(step, receipts, stock):
    """An absent neighbor contributes zero at either end of the horizon."""
    p = Prg("inventory")
    p.day = I(size=3)
    p.stock = V(p.day)
    p.receipts = P(p.day, _=receipts)
    neighbor = p.stock(p.day + step)
    p.balance = p.stock == neighbor + p.receipts
    p.minimum = inf(sigma(p.stock))
    change = p.stock - neighbor

    p.opt()
    assert p.n_solutions == 1
    assert p.obj() == sum(stock)
    assert [member.X[0] for member in p.stock] == stock
    assert p.balance.function.solution() == [0, 0, 0]
    assert change.solution() == receipts

    p.opt()
    assert p.n_solutions == 2
    assert change.solution(1) == receipts


def test_unsolved_member():
    """Only padding is absent. An unsolved variable has no value."""
    p = Prg()
    p.day = I(size=3)
    p.stock = V(p.day)
    with pytest.raises(KeyError):
        (p.stock + 1).solution()


def test_sum_matrix():
    """Use a compact variable name for the total and preserve the matrix."""
    p = Prg()
    p.day = I(size=3)
    p.x = V(p.day)
    total = sigma(p.x)
    p.required = total == 9
    p.minimum = inf(total)

    short = p.make_df()
    long = p.make_df(longname=True)
    np.testing.assert_array_equal(long.to_numpy(), short.to_numpy())
    assert total.longname == "sigma(x(day))"
    assert total.longname in long.index[-1]
    assert long.equals(p.make_df(longname=True))


def test_grouped_sum_matrix():
    """Each sum over days must identify its own site in the matrix."""
    p = Prg()
    p.day = I(size=3)
    p.site = I("east", "north", "west")
    p.x = V(p.day, p.site)
    p.required = sigma(p.x, over=p.day) == 9
    p.minimum = inf(sigma(p.x))
    assert sigma(p.x, over=p.day).longname == "sigma(x(day,site),day)"

    long = p.make_df(longname=True)
    np.testing.assert_array_equal(long.to_numpy(), p.make_df().to_numpy())
    for label, site in zip(long.index[1:], p.site, strict=True):
        assert f"sigma(x(day,{site}),day)" in label
