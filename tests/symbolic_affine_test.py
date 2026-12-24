"""Affine symbolic expressions share syntax and preserve row coordinates."""

import operator
from copy import deepcopy

import numpy as np
import pytest

from gana import I, P, Prg, T, V, inf, sigma, sup
from gana.backends.native import algebra
from gana.sets.function import F
from gana.symbolic.errors import SymbolicProgramError
from gana.syms import alpha, eta, theta


def _grid():
    """Use different axis lengths so a mistaken transpose is observable."""
    m = Prg()
    m.day, m.site = I(size=3), I("east", "west")
    m.x = V(m.day, m.site)
    return m


def test_existing_numeric_expressions_remain_unexposed(monkeypatch):
    """Capture native recipes, including mixed constructor argument styles."""
    m = Prg()
    m.x = V()
    ordinary = m.x + 2
    negative = -ordinary
    relation = m.x <= 3
    coefficient = P(sym=True, ltx="a")

    def forbidden(*_args, **_kwargs):
        pytest.fail("Symbolic display entered numerical row construction")

    monkeypatch.setattr(algebra, "try_build", forbidden)
    monkeypatch.setattr(algebra.NativeRows, "_materialize", forbidden)
    monkeypatch.setattr(F, "generate_matrices", forbidden)
    x = m.x.ltx
    m.scaled = F(ordinary, two=coefficient, mul=True)
    assert m.scaled.latex() == f"a({x}+2)"
    assert (theta - ordinary).latex() == rf"\theta-({x}+2)"
    assert (ordinary / theta).latex() == rf"\frac{{{x}+2}}{{\theta}}"
    assert (ordinary >= theta).latex() == rf"\theta \leq {x}+2"
    assert (theta - relation).latex() == rf"\theta \leq {x}-3"
    assert (relation * theta).latex() == rf"\theta({x}-3) \leq 0"
    assert (relation / theta).latex() == rf"\frac{{{x}-3}}{{\theta}} \leq 0"
    assert (theta * negative).latex() == rf"\theta(-({x}+2))"
    assert "_legacy_cache" not in vars(ordinary)
    assert m.is_symbolic


def test_numeric_scalar_member_preserves_symbolic_ownership():
    """Scalar compatibility rows have no collection coefficient metadata."""
    m = _grid()
    ordinary = m.x + 2
    m.charge = theta * ordinary[1]
    m.total = inf(m.charge)
    assert m.west.ltx in m.charge.latex()
    assert m.charge.variables[0] is m.x
    assert m.is_symbolic and m.total.function is m.charge


def test_consecutive_repeat_and_reversed_selection():
    """Costs repeat within each day even under a reversed output selection."""
    m = _grid()
    fee = P(m.day, sym=True, ltx="c")
    m.cost = fee * m.x
    m.limit = m.cost <= alpha
    m.limit.categorize("Resource")
    reversed_west = m.limit(m.day[::-1], m.west)
    assert len(reversed_west) == 3
    assert reversed_west.category == "Resource"
    for pos, row in enumerate(reversed_west):
        day = m.day[2 - pos]
        assert row.latex().count(day.ltx) == 2
        assert m.west.ltx in row.latex()
        assert row.latex() == m.limit[5 - 2 * pos].latex()
        assert row.latex() == m.limit(day, m.west).latex()
    assert m.cost.map[m.day[1], m.east] is m.cost[2]
    assert m.cost[3].latex().count(m.day[1].ltx) == 2
    assert m.limit[-1] is m.limit[5]
    selected = m.cost((m.day[1:], m.site))
    assert len(selected) == 4
    detached = deepcopy(selected)
    assert detached[-1].latex() == m.cost[-1].latex()


def test_independent_operand_order_and_broadcast():
    """Match positions, not label names, when two operands use other axes."""
    m = _grid()
    m.source = I("a", "b", "c")
    cost = P(m.source, sym=True, ltx="p")
    result = cost(m.source[::-1]) * m.x
    assert m.c.ltx in result(m.day[0], m.east).latex()
    assert m.c.ltx in result[1].latex()
    assert m.b.ltx in result[2].latex()
    assert m.a.ltx in result[-1].latex()
    with pytest.raises(ValueError, match="compatible"):
        _ = P(I(size=4), sym=True) * m.x


def test_scalar_and_indexed_row_views_stay_lazy():
    """A scalar child and its collection have independent metadata."""
    m = Prg()
    m.day = I(size=10_000)
    m.x = V(m.day)
    m.cost = theta * (m.x + 2)
    m.cap = m.cost <= eta
    m.cap.categorize("Limit")
    m.total = inf(sigma(m.cost))
    assert not m.cost._symbolic_rows and not m.cap._symbolic_rows
    assert len(m.cap) == 10_000
    last = m.cap[-1]
    assert last.category == "Limit" and last.pos == 9999
    assert last.n == 9999 and m.constraints[-1] is last
    assert m.day[-1].ltx in last.latex()
    assert len(m.cap._symbolic_rows) == 1
    assert last._symbolic_expr is m.cap._symbolic_expr
    assert m.total.function[0] is not m.total.function


def test_free_axis_survives_multiple_reductions():
    """Inner bound indices must never be captured by a later outer sum."""
    m = _grid()
    price = P(m.day, m.site, sym=True, ltx="p")
    cost = price * m.x
    subtotal = sigma(cost, m.day)
    assert subtotal.index == (m.site,)
    assert subtotal(m.west).latex() == subtotal[-1].latex()
    assert subtotal[-1].latex().count(m.west.ltx) == 2
    total = sigma(subtotal, m.site)
    assert len(total) == 1
    assert total.latex().count("_{i,i'}") == 2
    assert total.latex().count(r"\sum") == 2
    ordinary = theta * sigma(m.x, m.day)
    assert ordinary.index == (m.site,)
    assert m.east.ltx in ordinary[0].latex()
    assert m.west.ltx in ordinary[1].latex()
    with pytest.raises(ValueError, match="scalar"):
        sup(subtotal)


def test_repeated_axes_require_matching_positions():
    """Either axis can be reduced explicitly, even when both are identical."""
    m = Prg()
    m.day = I(size=3)
    m.x = V(m.day, m.day)
    rows = theta * m.x
    with pytest.raises(ValueError, match="exactly one"):
        sigma(rows, m.day)
    first, last = (sigma(rows, m.day, position=n) for n in (0, 1))
    assert first[1].latex().endswith(f"_{{i,{m.day[1].ltx}}}")
    assert last[1].latex().endswith(f"_{{{m.day[1].ltx},i}}")
    with pytest.raises(ValueError, match="position"):
        sigma(rows, position=0)
    with pytest.raises(ValueError, match="position"):
        sigma(rows, m.day, position=2)
    with pytest.raises(ValueError, match="dimensions"):
        rows(m.day[1])
    with pytest.raises(TypeError, match="index"):
        rows(1, 2)
    with pytest.raises(KeyError):
        rows(I(size=1, dummy=True), m.day)


def test_reflected_arithmetic_and_zero_do_not_discard_syntax():
    """Retain symbol dependencies at zero and in list/array broadcasts."""
    m = Prg()
    m.x = V()
    expr = theta * m.x + eta
    assert (3 - expr).latex() == rf"3-(\theta{m.x.ltx}+\eta)"
    assert (-(expr - 3)).latex() == rf"-(\theta{m.x.ltx}+\eta-3)"
    for factor in (0, [1, 3], np.array([0, 2])):
        product = factor * expr
        assert isinstance(product, F)
        assert r"\theta" in product.latex() and r"\eta" in product.latex()
    assert len(expr / np.array([2, 3])) == 2
    assert len(expr / [3, 4]) == 2
    with pytest.raises(ValueError):
        operator.mul(m.x <= theta, 0)
    with pytest.raises(ZeroDivisionError):
        operator.truediv(expr, [2, 0])


def test_theta_domain_and_non_linearity():
    """Symbolic scaling preserves the original T owner and affine limits."""
    m = _grid()
    m.t = T(m.day, _=(2, 6))
    factor = P(m.day, sym=True, ltx="k")
    divisor = P(m.day, _=[1, 0, 3])
    scaled = m.t * factor
    assert scaled.rhs_thetas[0] is m.t
    assert m.t._validated_bounds() == [(2, 6)] * 3
    assert (m.t / alpha).latex().startswith(r"\frac")
    with pytest.raises(ValueError, match="Theta-dependent"):
        inf(sigma(scaled + m.x))
    with pytest.raises(ValueError, match="coefficient"):
        operator.mul(P(m.site, sym=True), m.t)
    for base in (m.x, m.t, scaled, m.x + 1):
        with pytest.raises(ZeroDivisionError):
            operator.truediv(base, divisor)
    for nonlinear in (m.x, m.t, scaled):
        with pytest.raises((TypeError, ValueError, NotImplementedError)):
            operator.mul(nonlinear, scaled)
        with pytest.raises((TypeError, ValueError, NotImplementedError)):
            operator.truediv(scaled, nonlinear)
    total = sigma(theta)
    assert isinstance(total, P) and total.sym
    assert total.latex() == r"\sum \theta"
    m.total = inf(total)
    with pytest.raises(SymbolicProgramError, match="theta"):
        m.opt()


def test_direct_numeric_access_is_rejected_before_projection():
    """Numerical helpers must not infer zero from a missing row or offset."""
    m = _grid()
    expr = theta * m.x
    relation = expr <= 5
    objective = sup(sigma(expr))
    for value in (expr, relation):
        for name in ("A", "B", "P", "F", "Z", "matrix"):
            with pytest.raises(SymbolicProgramError, match="theta"):
                getattr(value, name)
    for name in ("C", "P", "constant", "matrix", "X"):
        with pytest.raises(SymbolicProgramError, match="theta"):
            getattr(objective, name)
    for method in (
        expr.eval,
        expr.solution,
        expr.generate_matrices,
        relation.output,
        relation.mps,
        objective.output,
        objective.mps,
    ):
        with pytest.raises(SymbolicProgramError, match="theta"):
            method()
    assert not expr._symbolic_rows and not relation._symbolic_rows


def test_grouped_members_keep_actual_coordinates():
    """A union of indexed declarations exposes its real ordered members."""
    m = Prg()
    m.first, m.second = I("a", "b"), I("c", "d")
    m.x = V(m.first, mutable=True)
    m.rate = P(m.first, sym=True, mutable=True)
    m.x |= V(m.second)
    m.rate |= P(m.second, sym=True)
    charge = m.rate * m.x
    assert charge[0].latex().count(m.a.ltx) == 2
    assert charge[-1].latex().count(m.d.ltx) == 2
    assert charge(m.b).latex() == charge[1].latex()


def test_independently_named_axes_are_both_bound():
    """Both terms vary in a positional sum over two aligned domains."""
    p = Prg()
    p.day, p.shift = I(size=3), I(size=3)
    p.x, p.y = V(p.day), V(p.shift)
    daily = P(p.day, sym=True, ltx="d") * p.x
    shift = P(p.shift, sym=True, ltx="s") * p.y
    total = sigma(daily + shift, p.day)
    assert len(total) == 1
    assert total.latex().count("_{i}") == 2
    assert total.latex().count("_{i'}") == 2
    assert r"\operatorname{zip}({day},{shift})" in total.latex()


def test_reduction_binds_aligned_leaves_of_a_parameter_expression():
    """Grouping two costs first must bind the same axes as distributing."""
    p = Prg()
    p.day, p.shift = I(size=3), I(size=3)
    p.x = V(p.day)
    daily = P(p.day, sym=True, ltx="d")
    shift = P(p.shift, sym=True, ltx="s")
    combined = (daily + shift) * p.x
    total = sigma(combined, p.day)
    assert r"\operatorname{zip}({day},{shift})" in total.latex()
    assert "(d_{i}+s_{i'})" in total.latex()
    assert p.shift[1].ltx in combined[1].latex()
    assert (
        total.latex().split(" ", 1)[0]
        == (sigma(daily * p.x + shift * p.x, p.day).latex().split(" ", 1)[0])
    )
