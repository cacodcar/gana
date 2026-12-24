"""Read an editable product parameter without building scalar rows."""

from copy import deepcopy

import pytest

from gana import I, P, Prg, V, inf, sigma
from gana.backends.native.algebra import NativeRows


def _model():
    p = Prg()
    p.i = I(size=4)
    p.x = V(p.i)
    p.k = P(p.i, _=[2, 4, 6, 8])
    return p


@pytest.mark.parametrize(
    "build",
    [
        lambda p: p.x * 3,
        lambda p: p.x * [5, 3, 0, -1],
        lambda p: p.k * p.x,
        lambda p: p.x * p.k,
        lambda p: -p.x,
    ],
)
def test_factor_read_keeps_product_and_dependents_native(build):
    """The same editable P is available before and after scalar replay."""
    p = _model()
    expr = build(p)
    p.limit = expr <= 10
    expected = deepcopy(expr)._materialize().one
    factor = expr.one
    assert isinstance(factor, P)
    assert expr.one is factor
    assert list(factor) == list(expected)
    assert factor.name == expected.name
    assert p.x._symbol_storage.states == {}
    assert expr._is_lazy() and p.limit.function._is_lazy()
    assert p._native_export() is not None
    row = expr[1]
    assert row.one == factor[1]
    assert expr._is_lazy()
    with pytest.raises(TypeError):
        row.A[0] = 23
    p.expression = expr
    p.expression |= 23 * p.x(p.i[1])
    assert expr[1] is row and p.expression[1].A == [23]
    assert expr.one is expr.mul_parameters[0] is factor


@pytest.mark.parametrize(
    "build",
    [lambda p: 3 * p.x, lambda p: p.x * [1, 2, 3, 4], lambda p: p.k * p.x],
)
def test_mutating_factor_preserves_compiled_rows_and_aliases(build):
    """Editing parameter metadata cannot rewrite existing scalar arithmetic."""
    p = _model()
    expr = build(p)
    original = deepcopy(expr)._materialize()
    selected = expr(p.i[1:3])
    factor = expr.one
    for item in (original.one, factor):
        item._[1] = 99
        item._ltx = "edited"
        item.name = "user"
    assert expr.latex() == original.latex()
    assert expr[1].A == original[1].A
    assert expr[1].one == original[1].one
    assert selected[0] is expr[1]
    assert expr.A == original.A
    assert expr.one is factor
    assert list(expr._one) == list(original._one)
    assert list(expr.one) == list(original.one)
    assert expr._one_map is factor.map
    assert expr.mul_parameters[0] is factor
    assert list(p.k) == [2, 4, 6, 8]


def test_projected_factor_keeps_original_coordinates_and_values():
    """The parameter stays on its own axis for a projected product."""
    p = _model()
    p.j = I(size=3)
    p.flow = V(p.j, p.i)
    expr = p.flow * p.k
    p.k._[1] = 14
    factor = expr.one
    assert list(factor) == [2, 4, 6, 8]
    assert expr._is_lazy()
    assert p.flow._symbol_storage.states == {}
    factor.map[next(iter(factor.map))] = 19
    assert [row.A for row in expr] == [[2], [4], [6], [8]] * 3
    assert expr._materialize().one is factor
    assert expr._one == [2, 4, 6, 8] * 3
    assert factor[0] == 19


def test_metadata_read_during_declaration_does_not_force_legacy_solve():
    """Read the cost factor as Energia does and check the numerical result."""
    p = _model()
    p.out = V(p.i)
    p.bound = p.out >= [2, 4, 6, 8]
    conversion = p.k * p.x
    p.balance = p.out == conversion
    assert list(conversion.one) == [2, 4, 6, 8]
    p.cost = inf(sigma(p.x))
    assert p._native_export() is not None
    p.opt()
    assert p.obj() == 4
    assert p.X[0][:4] == [1] * 4
    assert conversion._is_lazy()
    assert p.x._symbol_storage.states == {}


def test_other_operands_still_expose_the_original_objects():
    """A V or a composed F must never be replaced by a display shell."""
    p = _model()
    expr = p.x + p.k
    assert isinstance(expr, NativeRows)
    assert isinstance(expr.one, V)
    assert expr.one is expr._materialize().one
    nested = (p.k * p.x) + p.x
    assert nested.one is nested._materialize().one


def test_exposed_factor_respects_scaling_order_and_replacement():
    """An earlier scale keeps its own coefficient even during later replay."""
    p = _model()
    expr = p.x * 3
    earlier = expr * 2
    factor = expr.one
    factor._ = [9] * 4
    later = expr * 2
    negated = -expr
    assert str(negated) == "-1\N{MULTIPLICATION SIGN}3\N{MULTIPLICATION SIGN}x"
    assert str(later) == "2\N{MULTIPLICATION SIGN}3\N{MULTIPLICATION SIGN}x"
    assert earlier[0].A == later[0].A == [6]
    assert earlier.A == later.A == [[6]] * 4
    assert earlier[0].one == 6
    assert negated[0].A == [-3]
    assert expr.one is factor


def test_public_factor_and_aligned_values_can_diverge():
    """Replacing a container leaves earlier references intact."""
    p = _model()
    expr = p.x * [2, 3, 4, 5]
    factor = expr.one
    values = factor._
    values[1] = 8
    factor._ = [7] * 4
    assert expr._one is values
    assert expr[1].one == 3
    assert expr.one[1] == 7


def test_grouped_variable_factor_preserves_member_names():
    """The compatibility name includes every member of a grouped index."""
    p = _model()
    expr = 2 * p.x([p.i[2], p.i[0]])
    expected = deepcopy(expr)._materialize()
    assert list(expr.one) == [2] * 2
    assert expr.latex() == expected.latex()
    assert expr.longname == expected.longname


def test_copy_keeps_an_independent_editable_factor():
    """A copied product must use its own labels and captured coefficients."""
    p = _model()
    expr = p.k * p.x
    expr.one._[0] = 17
    clone = deepcopy(expr)
    assert clone.one is not expr.one
    assert clone.one[0] == 17
    clone.one._[0] = 23
    assert expr.one[0] == 17
    assert clone[0].A == expr[0].A == [2]
    assert clone._materialize().one[0] == 23
    assert expr._is_lazy()


def test_expression_multiplier_keeps_compatibility_operand():
    """A parameter on a compound expression keeps the original F contract."""
    p = _model()
    expr = p.k * (p.x + 1)
    assert expr.one is expr._materialize().one
    assert expr[1].A == [4]
