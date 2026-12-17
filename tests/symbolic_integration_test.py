"""Integration checks for symbolic rows and numerical projection."""

import pytest

from gana import I, P, Prg, V
from gana.backends.native import registry
from gana.indexing import broadcast
from gana.sets.function import F
from gana.symbolic import parameters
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
    rate = P(sym=True, _=3)
    rate._[0] = 4
    with pytest.raises(ValueError, match="map and values disagree"):
        parameters.validated_values(rate)
    rate._.append(5)
    with pytest.raises(ValueError, match="length must match"):
        parameters.validated_values(rate)


def test_symbolic_scalar_selections_and_vector_arithmetic():
    rate = P(sym=True, _=3)
    assert rate[0] is rate
    assert rate[:] is rate
    assert list(rate + [1, 4]) == [4, 7]
    m = Prg()
    m.day = I(size=2)
    assert list(rate + P(m.day, _=5)) == [8, 8]
    vector = P(m.day, sym=True, _=[1, 2])
    keys = _ProductKeys(vector.map)
    assert keys[::-1] == tuple(reversed(tuple(keys)))
    with pytest.warns(UserWarning, match="Index mismatch"):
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
