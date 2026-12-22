"""Shared, disjoint, repeated and partially occupied domains."""

import operator

import pytest
from hypothesis import example
from hypothesis import strategies as st

from gana import I, P, Prg, T, V, inf, sigma
from gana.symbolic.errors import SymbolicProgramError

from .cases import basis, cases, columns, number, rows, size, vector


@cases(n=size, k=size)
def test_i06_p02_v01_union_keeps_first_occurrence(n, k):
    m = Prg()
    m.site, m.h = I(size=n), I(size=k)
    groups = [(m.site[:1], m.h), (m.site, m.h[-1:])]
    keys = [(m.site[0], h) for h in m.h]
    keys.extend((s, m.h[-1]) for s in m.site[1:])
    m.x = V(*groups)
    m.p = P(*groups, _=list(range(len(keys))))
    assert list(m.x.map) == list(m.p.map) == keys
    assert columns(m.x) == list(range(n + k - 1))
    for j, key in enumerate(keys):
        assert m.p.map[key] == j and m.x.map[key] is m.x[j]


@example(values=[2, 3], block=2, bound=10)
@example(values=[2, 5], block=5, bound=7)
@cases(values=vector, block=st.integers(2, 5), bound=number)
def test_f02_disjoint_multiscale_axes_use_consecutive_blocks(
    values, block, bound
):
    m = Prg()
    n = len(values) * block
    m.fine, m.coarse = I(size=n), I(size=len(values))
    m.x, m.p = V(m.fine), P(m.coarse, _=values)
    m.first = m.x - m.p <= bound
    m.second = m.p - m.x <= bound
    expected = [basis(n, j, s) for s in (1, -1) for j in range(n)]
    b = [bound + s * values[j // block] for s in (1, -1) for j in range(n)]
    rows(m, expected, b)


@cases(n=st.integers(2, 5))
def test_f02_incompatible_lengths_fail_before_registration(n):
    m = Prg()
    m.i, m.j = I(size=n), I(size=n + 1)
    m.x, m.y = V(m.i), V(m.j)
    with pytest.raises(ValueError):
        m.bad = m.x + m.y <= 7
    assert m.n_constraints == 0 and not hasattr(m, "bad")


@cases(n=size)
def test_v03_forced_copies_share_decisions(n):
    m = Prg()
    m.i = I(size=n)
    m.x = V(m.i)
    for view in (m.x.copy(), m.x(m.i, make_new=True)):
        assert view is not m.x
        assert len(view) == len(m.x)
        assert all(a is b for a, b in zip(view, m.x))
    assert m.n_variables == n


@cases(n=size, value=number)
def test_t01_exact_and_unbounded_endpoints(n, value):
    m = Prg()
    m.i = I(size=n)
    large = 2**55 + value
    m.t = T(m.i, _=(large, large + 1))
    assert [(t.lb, t.ub) for t in m.t] == [(large, large + 1)] * n
    m.unbounded = T(_=[(-float("inf"), 2), (1, float("inf"))])
    assert m.CrB[-4:] == [2, float("inf"), float("inf"), -1]


@pytest.mark.parametrize("kind", ["p", "x", "t", "f", "c", "goal"])
@cases(n=size)
def test_m01_foreign_owners_do_not_consume_positions(kind, n):
    def build():
        m = Prg()
        m.i = I(size=n)
        m.x, m.p, m.t = V(m.i), P(m.i, _=2), T(m.i, _=(1, 3))
        m.f = m.x + m.t
        m.c = m.f <= 5
        m.goal = inf(sigma(m.x))
        return m

    a, b = build(), build()
    before = [list(m.names) for m in [a, b]]
    with pytest.raises((ValueError, TypeError)):
        a.other = getattr(b, kind)
    for m, names in zip((a, b), before):
        assert list(m.names) == names
        assert m.n_variables == m.n_thetas == m.n_constraints == n
        assert m.C == [1] * n
        m.next = V()
        assert m.next[0].n == n


@pytest.mark.parametrize("op", [operator.add, operator.sub, operator.mul])
@cases(n=size)
def test_p06_s01_abstract_terms_survive_reduction(op, n):
    m = Prg()
    m.i = I(size=n)
    m.p, m.x = P(m.i, sym=True), V(m.i)
    expr = op(m.p(m.i[::-1]), m.x(m.i[::-1]))
    m.goal = inf(sigma(expr))
    assert m.is_symbolic and m.goal.latex()
    with pytest.raises(SymbolicProgramError):
        m.opt()
    assert m.n_solutions == m.n_formulations == 0
