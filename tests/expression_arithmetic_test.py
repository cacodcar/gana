"""Cross the declaration boundary with independent, ordered examples."""

from copy import deepcopy
from fractions import Fraction
from math import inf as infinity

import pytest

from gana import I, P, Prg, T, V, inf, sigma, sup
from gana.backends.native.algebra import NativeRows


def _no_rows(*args):
    pytest.fail("Native evaluation constructed scalar Python rows")


def test_repeated_decisions_and_theta_use_each_input_once(monkeypatch):
    """First use follows the reversed view, including cancelled terms."""
    m = Prg()
    m.h = I(size=3)
    m.x, m.y = V(m.h), V(m.h)
    m.t = T(m.h, _=[(1, 3), (4, 4), (2, 7)])
    h = m.h[::-1]
    f = 3 * m.x(h) - m.x(h) + 2 * m.y + m.t(h) - 7
    assert "_native_rows" not in vars(f)
    monkeypatch.setattr(NativeRows, "__iter__", _no_rows)
    monkeypatch.setattr(NativeRows, "__getitem__", _no_rows)
    assert f.inputs == ("x", "y")
    assert f.mp_inputs == ("t",)
    assert f.eval(
        at={"x": [5, 2, 3], "y": [0, 2, 4]}, mp_values={"t": [6, 4, 2]}
    ) == [9, 5, 9]
    with pytest.raises(ValueError, match="fixed theta"):
        f.eval([5, 2, 3], [0, 2, 4], mp_values=[6, 5, 2])
    assert "_native_rows" not in vars(f)


def test_packed_history_tracks_earlier_values_and_live_overrides(monkeypatch):
    """Reading a solution must not allocate a member for every occurrence."""
    m = Prg()
    m.h = I(size=3)
    m.x = V(m.h)
    m.fix = m.x == [1, 2, 3]
    m.goal = inf(sigma(m.x))
    f = 3 * m.x - m.x + 5
    m.opt()
    with monkeypatch.context() as guard:
        guard.setattr(NativeRows, "__iter__", _no_rows)
        guard.setattr(NativeRows, "__getitem__", _no_rows)
        assert f.solution() == [7, 9, 11]
    assert "_native_rows" not in vars(f)
    assert f[1].X[0] == 9
    m.x[1].X[0] = 7
    assert f.solution() == [7, 19, 11]
    assert f[1].X[0] == 19
    del m.x[1].X[0]
    with pytest.raises(KeyError):
        f.solution()
    assert f[1].X[0] == 19


def test_fixed_theta_checks_before_binary64_rounding():
    n = 2**80
    m = Prg()
    m.a = T(_=(n + 1, n + 1))
    f = m.a + 1
    with pytest.raises(ValueError, match="fixed theta"):
        f.eval(mp_values=n)
    with pytest.raises(ValueError, match="ordered"):
        T(_=(n + 1, n))
    assert T(_=(-infinity, infinity)).scaled_bounds(0)._validated_bounds() == [
        (0, 0)
    ]


def test_indexed_singleton_is_not_a_scalar_during_binding():
    m = Prg()
    m.h, m.site = I(size=3), I("north")
    m.fixed = P(m.site, _=[4])
    m.rate = P(m.h, sym=True)
    m.price = P(m.h, _=[2, 3, 4])
    for vector in (m.price, m.rate):
        with pytest.raises(ValueError, match="lengths must match"):
            _ = m.fixed + vector
        with pytest.raises(ValueError, match="lengths must match"):
            _ = vector - m.fixed
    m.delta = 7 - m.rate
    q = m.instantiate(rate=[2, 3, 4])
    assert list(q.delta) == [5, 4, 3]
    assert list(7 - m.price) == list(q.delta)


@pytest.mark.parametrize("partial", [False, True])
def test_bound_maximum_uses_captured_costs_once(partial):
    m = Prg()
    m.h = I(size=3)
    m.x = V(m.h)
    m.k = P(m.h, sym=True)
    m.b = P(sym=True)
    m.cap = m.x <= [1, 2, 3]
    m.goal = sup(sigma(m.k * (3 * m.x - m.x)) + m.b)
    if partial:
        first = m.instantiate(k=[2, -5, 4])
        first.k._[0] = 11
        q = first.instantiate(b=7)
    else:
        q = m.instantiate(k=[2, -5, 4], b=7)
    assert q.C == [-4, 10, -8]
    assert q.goal.constant == -7
    assert q._native_export().constant == -7
    old = deepcopy(q)
    q.opt()
    assert q.obj() == 35
    q.goal = inf(sigma(q.x) + 13)
    q.opt()
    assert q.obj() == 13 and q.obj(n_sol=0) == 35
    assert old.C == [-4, 10, -8]
    assert old.goal.constant == -7


def test_total_and_elementwise_values_do_not_replay_columns(monkeypatch):
    m = Prg()
    m.h = I(size=4)
    m.x = V(m.h)
    f = 3 * m.x - m.x
    total = sigma(f)
    monkeypatch.setattr(NativeRows, "__getitem__", _no_rows)
    monkeypatch.setattr(NativeRows, "__iter__", _no_rows)
    assert total.eval([1, 2, 3, 4]) == 20
    assert f.eval([1, 2, 3, 4]) == [2, 4, 6, 8]
    assert (m.x + m.x).eval([Fraction(1, 3)] * 4) == [Fraction(2, 3)] * 4
