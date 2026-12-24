"""Decision switches retain keys and intersect the original domain."""

from copy import deepcopy
from itertools import product

import numpy as np
import pytest

from gana import I, P, Prg, V, inf, sigma, sup


@pytest.mark.parametrize("flag", ["nn", "bnr", "itg"])
@pytest.mark.parametrize("value", [None, 0, "False", [False]])
def test_flags_require_one_boolean(flag, value):
    with pytest.raises(TypeError):
        V(**{flag: value})


@pytest.mark.parametrize(
    "kwargs",
    [
        {"enabled": [True, 1]},
        {"enabled": [False, "False"]},
        {"enabled": [True, None]},
        {"enabled": np.array([0, 1])},
        {"enabled": None},
        {"lb": [False, 1]},
        {"ub": np.bool_(True)},
        {"lb": np.array([0, -np.inf])},
        {"ub": [0, 2**53 + 1]},
        {"ub": [0, -0.5], "nn": False, "enabled": [True, False]},
        {"bnr": True, "lb": 0.1, "ub": 0.9},
    ],
)
def test_rejection_preserves_solved_program(kwargs):
    m = Prg()
    m.i = I(size=2)
    m.x = V(lb=3)
    m.cost = inf(m.x)
    m.opt()
    with pytest.raises((ValueError, TypeError)):
        m.y = V(m.i, **kwargs)
    assert m.optimized and m.x.output(aslist=True) == [3]
    assert m.n_variables == m.n_constraints == 1
    assert m.names_constraint_sets == ["x_lb"]
    assert not hasattr(m, "y")
    m.next = V()
    assert m.next[0].n == 1


def test_zero_row_name_checked_before_registration():
    m = Prg(overwrite=True)
    m.x_disabled = V()
    with pytest.raises(ValueError, match="x_disabled"):
        m.x = V(lb=0, ub=2, enabled=False)
    assert m.n_variables == 1 and m.n_constraints == 0
    assert not hasattr(m, "x") and not hasattr(m, "x_lb")


@pytest.mark.parametrize(
    "flags,lower,upper",
    [
        ({"nn": False}, -2.5, 3.5),
        ({"itg": True}, -2, 3),
        ({"bnr": True}, 0, 1),
    ],
)
def test_enabled_member_can_attain_both_extremes(flags, lower, upper):
    """Minimize and maximize to check both sides of each interval."""
    m = Prg()
    m.h = I(size=3)
    mask = [False, True, False]
    m.x = V(m.h, lb=-2.5 if lower else 0, ub=3.5, enabled=mask, **flags)
    mask[:] = [True] * 3
    assert m.x.enabled == (False, True, False)
    assert m.names_constraint_sets == ["x_lb", "x_ub", "x_disabled"]
    m.renumber()
    equalities = m.A_sparse.toarray()[m.eqcons(n=True)]
    assert equalities.tolist() == [[1, 0, 0], [0, 0, 1]]
    for goal, expected in ((inf, lower), (sup, upper)):
        m.goal = goal(sigma(m.x))
        m.opt()
        assert list(m.X[m.n_solutions - 1]) == [0, expected, 0]
    assert list(m.X[0]) == [0, lower, 0]


def test_sparse_disabled_keys_survive_selection_and_recovery():
    m = Prg()
    m.d, m.h = I(size=2), I(size=3)
    m.offset = V(enabled=False)
    x = V(m.d, m.h, enabled=np.array([True, False, False, True]))
    del x.map[m.d[0], m.h[2]]
    del x.map[m.d[1], m.h[1]]
    m.x = x
    assert m.x(m.d, m.h + 1).enabled == (False, None, None, None, True, None)
    assert m.x.copy().enabled == (True, False, False, True)
    assert list(m.x.map) == [
        key for i, key in enumerate(product(m.d, m.h)) if i not in (2, 4)
    ]
    assert [v.n for v in m.x] == [1, 2, 3, 4]
    assert [v.enabled for v in m.x] == [True, False, False, True]
    assert m.A_sparse.indices.tolist() == [0, 2, 3]
    m.limit = m.x <= 7
    m.goal = sup(sigma(m.x))
    r = m.crumple(aggressive=True)
    r.opt()
    assert list(r.recover()["x"].values()) == [7, 0, 0, 7]


def test_growth_preserves_switches_and_column_identity():
    m = Prg()
    m.h = I(size=3)
    m.x = V(m.h[:2], enabled=False)
    m.other = V()
    old = m.x.copy()
    m.x |= V(m.h)
    assert old.enabled == (False, False)
    assert m.x(m.h[::-1]).enabled == (True, False, False)
    assert m.A == [[1, 0, 0, 0], [0, 1, 0, 0]]
    assert [x.n for x in m.x] == [0, 1, 3]


def test_empty_and_fixed_families_are_distinct():
    m = Prg()
    m.h = I(size=2)
    m.empty = V(m.h[:0], enabled=[])
    m.x = V(m.h, lb=0, ub=0)
    assert m.empty.enabled == ()
    assert m.x.enabled == (True, True)
    assert m.n_variables == 2 and not m.eqcons(n=True)


def test_explicit_bound_axes_require_complete_coverage():
    m = Prg()
    m.h, m.s = I(size=3), I(size=3)
    m.p = P(m.h, _=[1, 2, 3])
    for bound in (m.p, m.p(m.h[:1]), P(_=[2])):
        with pytest.raises(ValueError):
            m.x = V(m.s, ub=bound)
    with pytest.raises(ValueError):
        m.x = V(m.h, ub=m.p(m.h[:1]))
    assert m.n_variables == 0
    m.x = V(m.h[::-1], lb=P(_=-2), ub=m.p)
    assert m.B == [2, 2, 2, 3, 2, 1]


def test_bound_symbols_validate_selected_intersection_on_each_binding():
    m = Prg()
    m.h = I(size=3)
    m.floor, m.cap = P(m.h, sym=True), P(m.h, sym=True)
    m.x = V(m.h[::-2], lb=m.floor, ub=m.cap, enabled=[True, False], itg=True)
    assert len(m.x_lb) == 2 and m.x_ub[0].latex()
    for floor in ([1, 0, -3], [0, 0, 1.2]):
        with pytest.raises(ValueError):
            m.instantiate(floor=floor, cap=[4, 1, 1.8])
    bound = m.instantiate(floor=[0, 9, -3], cap=[4, 1, 1.8])
    assert bound.B == [3, 0, 1.8, 4, 0]
    bound.cost = sup(sigma(bound.x))
    bound.opt()
    assert bound.x.output(aslist=True) == [1, 0]
    assert m.is_symbolic and m.n_solutions == 0


def test_symbolic_upper_bound_uses_original_lower_snapshot():
    m = Prg()
    m.d, m.h = I(size=2), I(size=2)
    m.cap = P(m.h, sym=True)
    lower = [0, 1, 0, -1]
    m.x = V(m.d, m.h, lb=lower, ub=m.cap, enabled=[False, True] * 2)
    lower[1] = 9
    with pytest.raises(ValueError, match="position 1"):
        m.instantiate(cap=[3, 0])
    n = deepcopy(m).instantiate(cap=[3, 4])
    assert n.x.enabled == (False, True, False, True)
    assert n.B == [0, -1, 0, 1, 3, 4, 3, 4, 0, 0]
