"""Symbolic parameter arithmetic, selection, data and dependency contracts."""

import operator
from copy import copy, deepcopy

import numpy as np
import pytest

from gana import I, P, Prg, V
from gana.sets.constraint import C
from gana.sets.function import F
from gana.symbolic import SymbolicExpression as E
from gana.symbolic.errors import SymbolicProgramError
from gana.symbolic.parameters import expression_for
from gana.syms import alpha, eta, lambda_, omicron, theta


def test_constructor_distinguishes_scalars_from_implicit_arrays():
    """A vector without a declared I still has one value per coordinate."""
    with pytest.raises(ValueError, match="instantiate"):
        P(_=np.array([2, 3]), sym=True, ltx="a")
    vector = P(_=np.array([2, 3]), ltx="a")
    assert list(vector + 1) == [3, 4]
    assert list(10 - vector) == [8, 7]
    assert list(np.array([5, 7]) / vector) == [5 / 2, 7 / 3]
    assert list(np.abs(-vector)) == [2, 3]
    assert list(2**vector) == [4, 8]
    assert list(vector ** np.int64(2)) == [4, 9]
    assert list(P(_=4) + vector) == [6, 7]
    with pytest.raises(ValueError, match="length"):
        operator.add(vector, [1, 2, 3])
    with pytest.raises(TypeError, match="scalar"):
        float(vector)


def test_broadcast_declaration_remains_indexed():
    p = Prg()
    p.day = I(size=3)
    p.fee = P(p.day, sym=True)
    assert p.fee.latex() == "fee_{{day}}"
    p.fee.instantiate(_=2)
    assert p.fee == 2
    assert (p.fee + 1) == 3
    assert -p.fee == -2
    assert list(1 + p.fee) == [3, 3, 3]
    assert list(p.fee - P(p.day, _=[2, 3, 4])) == [0, -1, -2]
    with pytest.raises(ValueError):
        operator.add(p.fee, [2, 3])


def test_zero_results_keep_expression_and_provenance():
    """A known numerical result cannot erase symbolic dependence."""
    model = Prg()
    model.price = P(sym=True)
    price = model.price
    results = (price - 2, -2 + price, price * 0, price % 2, price // 3)
    for i, result in enumerate(results):
        assert isinstance(result, P) and result.sym
        assert list(result) == [None]
        setattr(model, f"term{i}", result)
        assert expression_for(result).symbols == {"price"}
    bound = model.instantiate(price=2)
    for i in range(len(results)):
        term = getattr(bound, f"term{i}")
        assert term.A == [[0]]
        assert float(term) == 0
    assert (price**0).sym
    assert list(theta * 0) == [None]
    assert list(theta**0) == [None]


@pytest.mark.parametrize(
    "operation", [operator.mod, operator.floordiv, operator.truediv]
)
def test_divisors_must_be_valid_when_numerator_is_unknown(operation):
    with pytest.raises(ZeroDivisionError):
        operation(theta, 0)
    with pytest.raises(ZeroDivisionError):
        operation([1, 2], P(_=[0, 2]))
    with pytest.raises(ZeroDivisionError):
        operation(theta, P(_=0))
    assert list(operation(0, theta)) == [None]


@pytest.mark.parametrize("data", [[], [None], [1, "unknown"], 1j, (2, 3)])
def test_invalid_symbolic_data_rejected(data):
    with pytest.raises(ValueError):
        P(_=data, sym=True)
    with pytest.raises(TypeError):
        operator.mod(theta, data)


@pytest.mark.parametrize("value", [float("inf"), float("nan")])
def test_nonfinite_operands_rejected_even_for_missing_values(value):
    with pytest.raises(ValueError):
        P(_=value, sym=True)
    with pytest.raises(ValueError):
        operator.pow(theta, [value])


def test_numeric_constructor_requires_deliberate_data_extraction():
    model = Prg()
    model.rate = P(sym=True)
    known = model.rate
    with pytest.raises(TypeError):
        P(_=known)
    with pytest.raises(TypeError):
        P(_=[known])
    known.instantiate(_=2)
    assert float(P(_=float(known))) == 2


def test_declaration_mode_is_protected():
    domain = Prg()
    domain.known = P(_=0)
    domain.price = P(sym=True)
    with pytest.raises(AttributeError):
        domain.known.sym = True
    with pytest.raises(AttributeError):
        domain.price.sym = False
    with pytest.raises(AttributeError):
        del domain.price.sym
    assert domain.is_symbolic


@pytest.mark.parametrize(
    "operation",
    [
        operator.eq,
        operator.ne,
        operator.lt,
        operator.le,
        operator.gt,
        operator.ge,
    ],
)
def test_unassigned_boolean_comparisons_and_assigned_values(operation):
    for a, b in ((theta, eta), (P(_=2), theta), (theta, 4)):
        with pytest.raises(TypeError, match="Unassigned"):
            operation(a, b)
    a = P(_=-2)
    b = P(_=0)
    assert operation(a, b) is operation(-2, 0)
    assert operation(a, 0) is operation(-2, 0)
    assert operation(P(_=0), a) is operation(0, -2)


def test_numerical_inspection_requires_values():
    with pytest.raises(TypeError, match="Unassigned"):
        float(theta)
    with pytest.raises(TypeError, match="Unassigned"):
        _ = theta.A
    assigned = P(_=[1, 2])
    assert assigned == [1, 2]
    assert assigned != P(_=[3, 4])
    assert (assigned == 2) is False
    assert (assigned != 2) is True


def test_reflected_modeling_operations_build_relations():
    m = Prg()
    m.x = V()
    for relation in (theta <= m.x, theta >= m.x, theta == (m.x + 2)):
        assert isinstance(relation, C)
        assert r"\theta" in relation.latex()
    for func in ((1, 3) - theta, (1, 3) / theta, theta * (1, 3)):
        assert isinstance(func, F)
        assert r"\theta" in func.latex()


def test_selected_coordinates_propagate_through_expression_and_copy():
    m = Prg()
    m.day = I(size=3)
    m.zone = I("north", "south")
    price = P(m.day, m.zone, sym=True, ltx=r"\pi")
    fee = P(m.day, m.zone, _=[2] * 6, name="fee")
    product = price * fee + theta
    selected = product(m.day[1:], m.south)
    assert list(selected) == [None, None]
    assert selected.latex().count("south") == 2
    assert selected.latex().count("day[1:None]") == 2
    assert selected.latex().endswith(r"\theta")
    for restored in (copy(selected), deepcopy(selected)):
        assert restored.latex() == selected.latex()
        assert expression_for(restored).symbols == {r"\pi", "theta"}
    reverse = price[::-2]
    assert list(reverse) == [None] * 3
    assert reverse[0].latex() == price[5].latex()
    assert (reverse + 1)[1].latex() == (price[3] + 1).latex()
    m.price = price
    price.instantiate(_=[1, 2, 3, 4, 5, 6])
    assert price[::-2] == [6, 4, 2]
    assert price[::-2][1:][0] == 4


def test_repeated_axes_are_selected_by_occurrence():
    m = Prg()
    m.place = I("north", "south")
    route = P(m.place, m.place, sym=True, ltx="d")
    assert route[1].latex() == "d_{{north},{south}}"
    assert route(m.south, m.north).latex() == "d_{{south},{north}}"
    reduced = E.indexed("a", ("i", "day")).select(("day",), ("today",))
    assert reduced.latex() == "a_{i,today}"


def test_positional_selection_on_a_shift_keeps_partial_values():
    m = Prg()
    m.day = I(size=3)
    m.price = P(m.day, sym=True)
    price = m.price
    shifted = price(m.day + 1)
    assert list(shifted + 1) == [None] * 3
    assert list(-shifted) == [None] * 3
    price.instantiate(_=[1, 2, 3])
    assert list((price + 1)(m.day + 1)) == [3, 4, None]
    assert list((-price)(m.day + 1)) == [-2, -3, None]
    with pytest.raises(TypeError):
        float(shifted[-1])


def test_contiguous_unbound_axis_does_not_change_later_registration():
    axis = I("north", "south")
    price = P(axis, sym=True, name="cost")
    assert price(axis) is price
    assert price[-1].latex() == "cost_{{south}}"
    m = Prg()
    m.plants = axis
    assert len(m.plants) == 2
    assert list(m.plants) == [m.north, m.south]


def test_names_hashing_and_frozen_prototypes():
    assert lambda_.latex() == r"\lambda"
    assert omicron.latex() == "o"
    assert copy(theta) is deepcopy(theta) is theta
    assert hash(theta) == hash("theta")
    with pytest.raises(TypeError):
        del theta.name
    with pytest.raises(TypeError):
        theta._[0] = 2
    with pytest.raises(TypeError):
        theta.map[()] = 3
    with pytest.raises(TypeError):
        vars(theta)["name"] = "modified"
    with pytest.raises(AttributeError):
        theta.elements.clear()


@pytest.mark.parametrize(
    ("expression", "rendered"),
    [
        ((2 * theta) * 3, r"3\cdot 2\theta"),
        (theta * P(sym=True, name="unit_cost"), r"\theta unit\_cost"),
        (theta - (-3), r"\theta-(-3)"),
        ((-2) ** theta, r"(-2)^{\theta}"),
        (theta * False, r"0\theta"),
        (-(theta % 3), r"-(\theta\bmod 3)"),
        (operator.neg(-theta), r"-(-\theta)"),
        (abs(theta - eta), r"\left|\theta-\eta\right|"),
        ((theta**eta) ** alpha, r"(\theta^{\eta})^{\alpha}"),
        (theta ** (eta + alpha), r"\theta^{\eta+\alpha}"),
        (
            (theta + eta) // alpha,
            r"\left\lfloor\frac{\theta+\eta}{\alpha}\right\rfloor",
        ),
        (theta % (eta * alpha), r"\theta\bmod (\eta\alpha)"),
        ((theta % eta) * alpha, r"(\theta\bmod \eta)\alpha"),
    ],
)
def test_numeric_token_boundaries_and_precedence(expression, rendered):
    assert expression.latex() == rendered


def test_different_coordinate_orders_are_projected_independently():
    m = Prg()
    m.i, m.j = I("a", "b", "c"), I("x", "y", "z")
    m.q = P(m.i, sym=True, ltx="q")
    m.r = P(m.i, sym=True, ltx="r")
    m.d = P(m.j, sym=True, ltx="d")
    total = m.q + m.r(m.i[::-1]) + m.d
    assert total[0].latex() == "q_{{a}}+r_{{c}}+d_{{x}}"
    assert total[::-1][0].latex() == "q_{{c}}+r_{{a}}+d_{{z}}"
    assert total(m.b).latex() == "q_{{b}}+r_{{b}}+d_{{y}}"
    m.total = total
    bound = m.instantiate(q=[1, 2, 3], r=[4, 5, 6], d=[7, 8, 9])
    assert list(bound.total) == [14, 15, 16]
    assert P(m.i, sym=True, ltx="a_0").latex() == "{a_0}_{{i}}"


def test_deep_expression_remains_printable_and_guarded():
    """Long additions must leave the numerical guard reachable."""

    expr = theta
    for _ in range(1200):
        expr += 1
    assert expr.latex() == r"\theta" + "+1" * 1200
    model = Prg()
    model.rate = expr
    with pytest.raises(SymbolicProgramError, match="theta"):
        _ = model.A
