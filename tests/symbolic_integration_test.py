"""Integration checks for symbolic rows and numerical projection."""

import operator

import pytest

from gana import I, P, Prg, V, inf
from gana.backends.native import registry, render
from gana.backends.native.algebra import _LEGACY
from gana.indexing import broadcast
from gana.sets.cases import FCase
from gana.sets.function import F
from gana.sets.objective import O
from gana.sets.rows import sum_expression
from gana.symbolic import modeling, parameters
from gana.symbolic.expression import SymbolicExpression
from gana.symbolic.modeling import _ProductKeys
from gana.syms import theta


def test_cached_and_deferred_rows_share_categories():
    m = Prg()
    m.day = I(size=3)
    m.x = V(m.day)
    cost = theta * m.x
    cap = cost <= 10
    for group in (cost, cap):
        first = group[0]
        group.categorize("Daily")
        assert group() is group
        assert first.category == group[-1].category == "Daily"
        assert group._[:1][0] is first
    assert cap.map is cap.function.map
    assert cost[1]._at(0).latex() == cost[1].latex()
    assert cost.longname == cost.latex()
    assert cost * None is None
    assert m.day[1].ltx in (-cost)[1].latex()
    assert (cost[1] + theta).latex().startswith(cost[1].latex())


def test_symbolic_replacement_respects_registry_membership():
    m = Prg()
    m.x = V()
    m.cap = theta * m.x <= 5
    other = theta * m.x <= 7
    assert registry._exposed_ids(m.cap) == set()
    row = m.cap[0]
    assert registry._exposed_ids(m.cap) == {id(row)}
    assert registry.replace_symbolic([], m.cap, other) is None
    assert registry.replace_symbolic(m.constraints, other, m.cap) is None


def test_symbolic_construction_requires_an_unambiguous_operation():
    m = Prg()
    m.day = I(size=2)
    m.x = V(m.day)
    with pytest.raises(ValueError, match="Exactly one"):
        F(one=theta, two=m.x, add=True, mul=True)
    with pytest.raises(ValueError, match="require their source"):
        F(one=theta, two=m.x, mul=True, pos=0)
    term = F(one=theta, two=m.x, mul=True, index=m.x.index)
    assert term.index == tuple(m.x.index)


def test_invalid_expression_nodes_fail_before_display():
    node = SymbolicExpression.number(1)
    with pytest.raises(ValueError, match="binary operation"):
        SymbolicExpression.binary("neg", node, node)
    with pytest.raises(ValueError, match="unary operation"):
        SymbolicExpression.unary("mul", node)
    with pytest.raises(ValueError, match="Unknown symbolic operation"):
        SymbolicExpression("invalid", (node, node)).latex()
    with pytest.raises(TypeError, match="numeric operand"):
        parameters.expression_for(object())


def test_inconsistent_parameter_storage_cannot_be_bound():
    rate = P(sym=True)
    rate._[0] = 4
    with pytest.raises(ValueError, match="map and values disagree"):
        parameters.validated_values(rate)
    rate._.append(5)
    with pytest.raises(ValueError, match="length must match"):
        parameters.validated_values(rate)


def test_symbolic_scalar_selections_and_vector_arithmetic():
    rate = P(sym=True)
    assert rate[0] is rate
    assert rate[:] is rate
    assert list(operator.add(rate, [1, 4])) == [None, None]
    m = Prg()
    m.rate = rate
    rate.instantiate(_=3)
    assert list(operator.add(rate, [1, 4])) == [4, 7]
    m.day = I(size=2)
    assert list(rate + P(m.day, _=5)) == [8, 8]
    m.vector = P(m.day, sym=True)
    vector = m.vector
    keys = _ProductKeys(vector.map)
    assert keys[::-1] == tuple(reversed(tuple(keys)))
    vector.instantiate(_=[1, 2])
    with pytest.raises(ValueError, match="length"):
        _ = vector == [1]


def test_projection_rejects_nonunique_coordinates():
    m = Prg()
    m.day = I("mon", "tue")
    assert broadcast._root(m.day[0]) is m.day
    assert broadcast._match((m.day,), {(m.day,)}) is None
    with pytest.raises(ValueError, match="Ambiguous"):
        broadcast._match((m.day, m.day), (m.day,))
    with pytest.raises(ValueError, match="Ambiguous"):
        broadcast._offsets((0, 0), (0, 1), 1)
    with pytest.raises(ValueError, match="Ambiguous"):
        broadcast._lookup(((0, 1), (0, 2)), (0, None))


def test_scalar_division_metadata_and_reflected_addition():
    m = Prg()
    m.x = V()
    rate = P(sym=True, ltx="r")
    rate.note = "temporary"
    del rate.note
    assert not hasattr(rate, "note")
    assert list(rate._divide_numeric(12)) == [None]
    assert (rate + m.x).latex() == f"r+{m.x.ltx}"
    assert rate.__add__(m.x <= 2) is NotImplemented
    with pytest.raises(TypeError, match="objective requires"):
        O(rate)
    m.rate = rate
    rate.instantiate(_=4)
    assert list(rate._divide_numeric(12)) == [3]


def test_objective_output_selects_a_numerical_solution(monkeypatch):
    m = Prg()
    assert m.obj() is None
    m.x = V()
    m.cost = inf(m.x)
    called = []

    def record_output(self, *, n_sol):
        called.append((self, n_sol))

    monkeypatch.setattr(O, "output", record_output)
    monkeypatch.setattr(V, "output", lambda *_args, **_kwargs: None)
    m.opt()
    first = m.cost
    m.next_cost = inf(3 * m.x)
    m.output(n_sol=0)
    assert called == [(first, 0)]


def test_compiled_offset_and_symbolic_reduction():
    m = Prg()
    m.day = I(size=2)
    m.x = V(m.day)
    token = _LEGACY.set(True)
    try:
        total = sum_expression(2 * m.x + 1)
        assert total[0].eval(3, 5) == 18
        assert modeling._owners(total) == [m.x, m.x]
        assert modeling._expression(total).latex() == f"({total.latex()})"
    finally:
        _LEGACY.reset(token)


def test_repeated_coordinates_reuse_original_weights():
    m = Prg()
    m.day = I(size=3)
    m.x = V(m.day)
    m.rate = P(m.day, _=[2, 3, 7])
    days = m.day[:]
    days._ = [m.day[2], m.day[2], m.day[0]]
    token = _LEGACY.set(True)
    try:
        weighted = m.rate * m.x(days)
        assert [row.A for row in weighted] == [[7], [7], [2]]
    finally:
        _LEGACY.reset(token)
    plan = broadcast.Projection(((1, (2, 2, 0)),))
    assert render._member(m.rate, 0, 3, plan) == 7


def test_display_recipes_retain_variable_sign_and_factor_order():
    m = Prg()
    m.x = V()
    x = m.x.ltx
    expr = modeling._binary_expr
    assert expr(None, m.x, "mul", FCase.NEGVAR).latex() == f"-{x}"
    assert expr(None, m.x, "mul", FCase.FVAR).latex() == x
    assert expr(m.x, theta, "mul").latex() == theta.latex() + x
    scaled = modeling._native_expr(m.x, ("scale", m.x, theta))
    assert scaled.latex() == theta.latex() + x
    packed = modeling._native_expr(scaled, ("packed", m.x))
    assert packed.latex() == f"({scaled.latex()})"
    shared = SymbolicExpression.binary("add", scaled, scaled)
    assert len(list(shared.nodes())) == 4


def test_selection_and_grouped_domains_preserve_axis_names():
    m = Prg()
    m.day = I("mon", "tue")
    m.x = V(m.day)
    axes = (m.day,)
    assert parameters.declared_axes((axes,)) == (axes,)
    group = {axes}
    layouts = [(group, ())]
    names = modeling._aligned_names(axes, [m.x], layouts)
    assert names == ((m.day.ltx,),)
    selected = modeling._native_expr(m.x, ("select", m.x, (m.mon,)))
    assert m.mon.ltx in selected.latex()
    assert broadcast._ordered_axis(None, []) == ()


def test_interval_coefficients_must_remain_finite():
    rate = P(sym=True)
    rate._[0] = float("inf")
    with pytest.raises(ValueError, match="finite coefficients"):
        modeling._validate_theta_scaling(rate, None)
    m = Prg()
    m.x = V()
    cost = theta * m.x
    interval = cost._coerce_addend((1, 2))
    assert len(interval) == 1


def test_numerical_parameter_division_and_matrix():
    m = Prg()
    m.x = V()
    divisor = P(_=4)
    assert divisor.A == [[4]]
    quotient = divisor.__rtruediv__(m.x)
    assert quotient[0].A == [0.25]


def test_selection_across_symbolic_declarations():
    m = Prg()
    m.first, m.second = I("a", "b"), I("c", "d")
    m.rate = P(m.first, sym=True, mutable=True)
    m.rate |= P(m.second, sym=True)
    assert list(m.rate(m.c)) == [None]
    m.rate.instantiate(_=[1, 2, 3, 4])
    assert list(m.rate(m.c)) == [3]


def test_diagonal_selection_has_no_cartesian_layout():
    m = Prg()
    m.day, m.site = I(size=2), I(size=2)
    m.x = V(m.day, m.site)
    diagonal = m.x._symbol_storage.positions.take([0, 3])
    assert broadcast._cartesian(diagonal) is None
