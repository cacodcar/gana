"""V01-V06. Inspect the original columns before and after solving."""

import operator
from copy import deepcopy
from itertools import product

import pytest
from hypothesis import example
from hypothesis import strategies as st

from gana import I, P, Prg, V, inf, sigma, sup

from .cases import basis, cases, columns, positive, rows, size, step


@cases(n=size, mask=st.integers(1, 63))
def test_v01_sparse_registration_keeps_only_requested_keys(n, mask):
    m = Prg()
    m.base = V()
    m.i = I(size=n)
    staged = V(m.i)
    retained = [j for j in range(n) if (mask >> j) & 1]
    for j in range(n):
        if j not in retained:
            del staged.map[m.i[j],]
    m.x = staged
    assert list(m.x.map) == [(m.i[j],) for j in retained]
    assert columns(m.x) == list(range(1, len(retained) + 1))
    assert m.n_variables == 1 + len(retained)


@pytest.mark.parametrize("nn,itg,bnr", list(product((True, False), repeat=3)))
@cases(n=size)
def test_v02_domain_flags_survive_selection(nn, itg, bnr, n):
    m = Prg()
    m.h = I(size=n)
    if bnr and not nn:
        with pytest.raises(ValueError):
            m.x = V(m.h, nn=nn, itg=itg, bnr=bnr)
        assert m.n_variables == 0 and not hasattr(m, "x")
        return
    m.x = V(m.h, nn=nn, itg=itg, bnr=bnr)
    indices = list(range(n))
    assert m.nnvars(n=True) == (indices if nn else [])
    assert m.itgvars(n=True) == (indices if itg or bnr else [])
    assert m.bnrvars(n=True) == (indices if bnr else [])
    for v in m.x(m.h[::-1]):
        assert (v.nn, v.itg, v.bnr) == (nn, itg or bnr, bnr)


@cases(n=size, stride=step)
def test_v03_v06_selection_copy_and_column_maps(n, stride):
    m = Prg()
    m.i = I(size=n)
    m.offset, m.x = V(), V(m.i)
    assert m.x() is m.x
    view = m.x(m.i[::stride])
    expected = list(range(n))[::stride]
    assert columns(view) == [j + 1 for j in expected]
    for i, j in enumerate(expected):
        assert view[i] is m.x[j]
        assert view[i].matrix == {j + 1: 1}
    detached = m.x.matrix
    detached[m.x[0]][1] = 9
    assert m.x[0].matrix == {1: 1}
    copy = deepcopy(m)
    assert copy.x[0] is not m.x[0]
    assert columns(copy.x) == list(range(1, n + 1))


@pytest.mark.parametrize(
    "op",
    [
        operator.mul,
        operator.truediv,
        operator.mod,
        operator.floordiv,
        operator.pow,
    ],
)
@cases(n=size)
def test_v04_nonlinear_combinations_cannot_register(op, n):
    m = Prg()
    m.i = I(size=n)
    m.x, m.y = V(m.i), V(m.i)
    with pytest.raises((ValueError, TypeError, NotImplementedError)):
        op(m.x, m.y)
    assert m.n_variables == 2 * n and m.n_constraints == 0


@example(receipts=[4, 5, 6], shift=-1)
@cases(
    receipts=st.lists(positive, min_size=1, max_size=6),
    shift=st.integers(-7, 7),
)
def test_v05_shifted_stock_balance(receipts, shift):
    m = Prg()
    n = len(receipts)
    m.h = I(size=n)
    m.stock = V(m.h)
    m.inflow = P(m.h, _=receipts)
    m.balance = m.stock == m.stock(m.h + shift) / 2 + m.inflow
    expected = [basis(n, j) for j in range(n)]
    for j, row in enumerate(expected):
        if 0 <= j + shift < n:
            row[j + shift] -= 0.5
    rows(m, expected, receipts)
    m.cost = inf(sigma(m.stock))
    m.opt()
    assert m.n_solutions == 1
    values = m.stock.output(aslist=True)
    for j, receipt in enumerate(receipts):
        carry = values[j + shift] / 2 if 0 <= j + shift < n else 0
        assert values[j] == pytest.approx(receipt + carry)


@cases(limit=positive, n=size)
def test_v06_historical_primal_values_are_addressed_by_solution(limit, n):
    m = Prg()
    m.i = I(size=n)
    m.x = V(m.i)
    m.cap = m.x <= limit
    m.profit = sup(sigma(m.x))
    m.opt()
    m.cost = inf(sigma(m.x))
    m.opt()
    assert m.n_solutions == 2
    for j, value in enumerate([limit, 0]):
        assert m.x.output(n_sol=j, aslist=True) == [value] * n
        assert [v.X[j] for v in m.x] == [value] * n
        assert m.solutions[j].asdict()["x"] == [value] * n
