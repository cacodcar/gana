"""Equivalence, rejection and replay for constraint transformations."""

import operator

import numpy as np
import pytest

from gana import I, P, Prg, T, V, sigma, sup


@pytest.mark.parametrize("divide", [False, True])
@pytest.mark.parametrize("edit", [False, True])
def test_projected_scaling_captures_rows_and_theta_columns(divide, edit):
    """Project the full parameter onto a reversed subset before validation."""
    m = Prg()
    m.h = I(size=3)
    m.x, m.t = V(m.h), T(m.h, _=(0, 4))
    m.k = P(m.h, _=[-2, 0, 4])
    h = m.h[::-2]
    c = 2 * m.x(h) + m.t(h) + 1 <= 9
    if edit:
        with pytest.raises(TypeError):
            c[0].function.A[0] = 3
        c = P(h, _=[3, 2]) * m.x(h) + m.t(h) + 1 <= 9
    m.cap = c / m.k if divide else m.k * c
    m.k._[0] = 8
    a, b = (0.25, 0.5) if divide else (4, 2)
    expected = [[0, 0, (3 if edit else 2) * a], [2 * b, 0, 0]]
    assert m.A_sparse.toarray().tolist() == m.A == expected
    assert m.B == [8 * a, 8 * b]
    assert m.F == [[0, 0, -a], [-b, 0, 0]]
    assert m.n_thetas == 3
    assert m.cap[0].matrix == {2: expected[0][2]}
    assert c[1].matrix == {0: 2}


@pytest.mark.parametrize("divide", [False, True])
def test_symbolic_sign_resolved_when_binding(divide):
    """One symbolic relation can be instantiated repeatedly with new signs."""
    m = Prg()
    m.h = I(size=2)
    m.x, m.k = V(m.h), P(m.h, sym=True)
    c = m.x + 1 <= 4
    m.cap = c / m.k if divide else m.k * c
    with pytest.raises(ZeroDivisionError if divide else ValueError):
        m.instantiate(k=[1, 0])
    assert m.is_symbolic
    for values in ([-2, 4], [2, -4]):
        model = m.instantiate(k=values)
        k = [0.5, 0.25] if divide else [2, 4]
        assert model.A == [[k[0], 0], [0, k[1]]]
        assert model.B == [3 * v for v in k]
        model.goal = sup(model.x[0])
        model.opt()
        assert model.x[0].X[0] == pytest.approx(3)


@pytest.mark.parametrize(
    "value", [float("nan"), float("inf"), -float("inf"), 0]
)
@pytest.mark.parametrize("op", [operator.mul, operator.truediv])
def test_bad_factor_is_atomic(value, op):
    m = Prg()
    m.h = I(size=2)
    m.x = V(m.h)
    m.limit = m.x <= [2, 3]
    err = (
        ZeroDivisionError
        if op is operator.truediv and value == 0
        else ValueError
    )
    with pytest.raises(err):
        m.invalid = op(m.limit, [1, value])
    assert m.n_constraints == 2
    assert m.A == [[1, 0], [0, 1]] and m.B == [2, 3]


@pytest.mark.parametrize("kind", ["variable", "theta", "function"])
def test_relations_reject_missing_endpoints_and_truth(kind):
    m = Prg()
    m.x, m.t = V(), T(_=(0, 4))
    term = {"variable": m.x, "theta": m.t, "function": m.x + 1}[kind]
    for op in (operator.le, operator.ge, operator.eq):
        with pytest.raises(TypeError):
            op(term, None)
        with pytest.raises(TypeError):
            op(None, term)
        with pytest.raises(TypeError):
            bool(op(term, 1))
    for op in (operator.lt, operator.gt):
        with pytest.raises(TypeError):
            op(term, 1)
        with pytest.raises(TypeError):
            op(P(_=2), term)
    assert m.n_constraints == 0


def test_zero_affine_expression_keeps_infeasible_rows():
    m = Prg()
    m.i = I(size=2)
    m.x = V(m.i)
    m.need = 0 * (2 * m.x + 1) >= [0, 1]
    m.goal = sup(m.x[0])
    np.testing.assert_array_equal(m.A, np.zeros((2, 2)))
    assert m.B == [0, -1]
    m.opt()
    assert not m.n_solutions


@pytest.mark.parametrize("divide", [False, True])
def test_display_and_solve_preserve_negative_scaling(divide):
    """Reverse the displayed sign and keep canonical upper bounds."""
    m = Prg()
    m.x = V()
    c = m.x <= 3
    m.cap = c / -2 if divide else -2 * c
    assert ">=" in str(m.cap) and ">=" in m.cap.longname
    assert r"\geq" in m.cap.latex()
    assert r"\geq" in m.cap[0].latex()
    m.goal = sup(m.x)
    m.opt()
    assert m.x[0].X[0] == pytest.approx(3)


def test_display_uses_captured_signs_for_each_selected_row():
    m = Prg()
    m.i = I(size=3)
    m.x, m.k = V(m.i), P(m.i, _=[-2, 0, 3])
    m.cap = (m.x(m.i[::-2]) <= 4) * m.k
    m.k._[0] = 2
    assert r"\leq" in m.cap[0].latex()
    assert r"\geq" in m.cap[1].latex()
    assert m.A == [[0, 0, 3], [2, 0, 0]]
    assert m.B == [12, 8]


@pytest.mark.parametrize("theta", [True, False])
@pytest.mark.parametrize("reverse", [True, False])
@pytest.mark.parametrize("partial", [True, False])
def test_sparse_subtotals_require_the_same_sites(theta, reverse, partial):
    """Equal lengths cannot substitute Central for North or South."""
    m = Prg()
    m.site, m.hour = I("north", "central", "south"), I(size=2)
    x = V(m.site, m.hour)
    for h in m.hour:
        del x.map[m.central, h]
    if partial:
        del x.map[m.north, m.hour[1]]
    m.x = x
    m.demand = T(m.site, _=(1, 6)) if theta else P(m.site, _=[2, 4, 6])
    total = sigma(m.x, m.hour)
    for sites in (m.site[:2], m.site[1:], m.site):
        demand = m.demand(sites)
        with pytest.raises(ValueError, match="coverage"):
            m.bad = demand <= total if reverse else total >= demand
        assert m.n_constraints == 0
    demand = m.demand(m.site[::-2])
    m.valid = demand <= total if reverse else total >= demand
    expected = (
        [[-1, 0, 0], [0, -1, -1]]
        if partial
        else [[-1, -1, 0, 0], [0, 0, -1, -1]]
    )
    assert m.A_sparse.toarray().tolist() == m.A == expected
    if theta:
        assert m.F == [[-1, 0, 0], [0, 0, -1]]
    else:
        assert m.B == [-2, -6]


@pytest.mark.parametrize("divide", [False, True])
def test_symbolic_projection_precedes_validation(divide):
    """The full symbolic factor may have an unselected zero at binding."""
    m = Prg()
    m.h = I(size=3)
    m.x, m.k = V(m.h), P(m.h, sym=True)
    c = m.x(m.h[::-2]) <= 6
    m.cap = c / m.k if divide else m.k * c
    assert len(m.cap) == 2 and m.cap[0].latex()
    with pytest.raises(ZeroDivisionError if divide else ValueError):
        m.instantiate(k=[0, 1, -4])
    result = m.instantiate(k=[2, 0, -4])
    a, b = (0.25, 0.5) if divide else (4, 2)
    assert result.A == [[0, 0, a], [b, 0, 0]]
    assert result.B == [6 * a, 6 * b]
    assert result.A_sparse.toarray().tolist() == result.A
