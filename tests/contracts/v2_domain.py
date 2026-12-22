"""V02-V06 and C01-C04. Direct bounds, enabled keys and comparisons."""

import operator

import pytest
from hypothesis import example
from hypothesis import strategies as st

from gana import I, P, Prg, V, inf, sigma, sup

from .cases import cases, columns, factor, positive, rows, vector
from .constraint_test import check_scaling, scale_grid


@pytest.mark.parametrize("maximize", [True, False])
@example(values=[-5, 0, 2], width=0)
@cases(values=vector, width=st.integers(0, 6))
def test_v02_direct_bounds_match_separate_constraints(maximize, values, width):
    upper = [v + width for v in values]
    expected = upper if maximize else values
    for direct in (False, True):
        m = Prg()
        m.h = I(size=len(values))
        m.cap = P(m.h, _=upper.copy())
        if direct:
            m.x = V(m.h, lb=values.copy(), ub=m.cap)
        else:
            m.x = V(m.h, nn=False)
            m.floor = m.x >= values
            m.ceiling = m.x <= m.cap
        m.cap._[0] += 1
        m.goal = (sup if maximize else inf)(sigma(m.x))
        m.opt()
        assert m.x.output(aslist=True) == expected
        assert m.formulation.getObjectiveValue() == (
            -sum(expected) if maximize else sum(expected)
        )
        reduced = m.crumple(aggressive=True)
        reduced.opt()
        recovered = reduced.recover()["x"]
        assert list(recovered.values()) == expected


@pytest.mark.parametrize(
    "kwargs",
    [
        {"nn": True, "lb": [0, -1]},
        {"ub": [1, -1]},
        {"lb": [1, 3], "ub": [2, 2]},
        {"lb": 1.2, "ub": 1.8, "itg": True},
        {"bnr": True, "lb": 2},
        {"lb": 1, "enabled": False},
        {"ub": [1]},
        {"ub": [1, None]},
        {"ub": [1, "3"]},
        {"lb": [1, float("nan")]},
        {"enabled": [True]},
        {"nn": [True, False]},
        {"bnr": 1},
        {"itg": "False"},
    ],
)
def test_v02_invalid_domain_is_atomic(kwargs):
    m = Prg()
    m.i = I(size=2)
    m.x = V()
    # The successful control distinguishes validation from an unknown keyword.
    if set(kwargs) & {"enabled", "lb", "ub"}:
        m.control = V(m.i, enabled=True, lb=0, ub=1)
    start = m.n_variables
    with pytest.raises((ValueError, TypeError)):
        m.bad = V(m.i, **kwargs)
    assert not hasattr(m, "bad")
    m.next = V()
    assert m.next[0].n == start


@example(enabled=[True, False, True], cap=7)
@example(enabled=[False, False], cap=4)
@cases(enabled=st.lists(st.booleans(), min_size=1, max_size=6), cap=positive)
def test_v02_v06_disabled_members_keep_their_keys(enabled, cap):
    m = Prg()
    m.h = I(size=len(enabled))
    m.x = V(m.h, enabled=enabled)
    m.cap = m.x <= cap
    m.goal = sup(sigma(m.x))
    m.opt()
    assert columns(m.x) == list(range(len(enabled)))
    assert list(m.x.map) == [(h,) for h in m.h]
    expected = [cap if flag else 0 for flag in enabled]
    assert m.x.output(aslist=True) == expected
    r = m.crumple(aggressive=True)
    r.opt()
    assert list(r.recover()["x"].values()) == expected


@cases(rhs=positive)
def test_v02_disabled_decision_preserves_demand(rhs):
    m = Prg()
    m.x, m.y = V(enabled=False), V()
    m.demand = m.x + m.y >= rhs
    m.cost = inf(m.y)
    m.opt()
    assert list(m.X[0]) == [0, rhs]
    m.impossible = m.x >= rhs
    m.opt()
    assert m.n_solutions == 1


@cases(n=st.integers(2, 5))
def test_p05_v02_shared_bound_resolves_by_axis(n):
    m = Prg()
    m.day, m.h = I(size=n), I(size=n)
    data = list(range(1, n + 1))
    m.limit = P(m.h, _=data)
    m.x = V(m.day, m.h, ub=m.limit)
    m.total = sup(sigma(m.x))
    m.opt()
    assert list(m.X[0]) == data * n


@pytest.mark.parametrize("sense", [operator.lt, operator.gt, operator.ne])
@cases(bound=positive, integer=st.booleans())
def test_c02_strict_relations_are_invalid(sense, bound, integer):
    m = Prg()
    m.x = V(itg=integer)
    with pytest.raises((TypeError, ValueError)):
        sense(m.x, bound)
    assert not m.n_constraints


@pytest.mark.parametrize("action", ["truth", "chain", "missing"])
@cases(bound=positive)
def test_c02_no_truth_coercion_or_missing_endpoint(action, bound):
    m = Prg()
    m.x = V()
    with pytest.raises((TypeError, ValueError)):
        if action == "truth":
            bool(m.x <= bound)
        elif action == "missing":
            _ = m.x <= None
        else:
            _ = 0 <= m.x <= bound
    assert not m.n_constraints


@pytest.mark.parametrize("parameter", [True, False])
@cases(rhs=positive)
def test_v04_c02_zero_coefficient_keeps_infeasible_row(parameter, rhs):
    m = Prg()
    m.x = V()
    zero = P(_=0) if parameter else 0
    m.need = zero * m.x >= rhs
    m.cost = inf(m.x)
    rows(m, [[0]], [-rhs])
    m.opt()
    assert m.n_solutions == 0


@pytest.mark.parametrize(
    "sense,k,parameter,mode", [p for p in scale_grid if p[1] <= 0]
)
def test_c04_nonpositive_scaling(sense, k, parameter, mode):
    check_scaling(sense, k, parameter, mode, 3)


@cases(bound=positive, k=factor)
def test_c04_selected_factors_ignore_unselected_zero(bound, k):
    m = Prg()
    m.h = I(size=3)
    m.x = V(m.h)
    m.scale = P(m.h, _=[k, -k, 0])
    m.cap = (m.x(m.h[:2]) <= bound) * m.scale(m.h[:2])
    a = abs(k)
    rows(m, [[a, 0, 0], [0, a, 0]], [a * bound] * 2)
    with pytest.raises((ValueError, TypeError)):
        m.bad = (m.x <= bound) * m.scale
    assert m.n_constraints == 2


@example(values=[0, 0, 0], offset=2)
@example(values=[2, 3, 5], offset=-2)
@cases(values=vector, offset=st.integers(-7, 7))
def test_v05_p05_jointly_missing_terms_stay_absent(values, offset):
    m = Prg()
    m.h = I(size=len(values))
    m.x, m.p = V(m.h), P(m.h, _=values)
    shifted = m.h + offset
    f = m.x(shifted) + m.p(shifted)
    assert len(f) == len(values)
    for j, row in enumerate(f):
        k = j + offset
        if 0 <= k < len(values):
            assert row.matrix == {k: 1}
            assert row.eval(2) == 2 + values[k]
        else:
            assert row is None
