"""Sum parameter data and affine terms over their actual coordinates."""

from __future__ import annotations

from importlib import import_module
from itertools import product
from math import prod
from typing import TYPE_CHECKING, cast, overload

from gana.types import Number

from ..indexing.selection import (
    SelectionValues,
    output_axes,
    output_axis,
    padded_selection,
)
from ..sets.cases import Elem, FCase
from ..sets.function import F, freeze_family
from ..sets.parameter import P
from ..sets.rows import _axis_position, sum_expression, sum_theta
from ..sets.theta import T
from ..sets.variable import V

if TYPE_CHECKING:
    from ..sets.index import I
    from ..symbolic.modeling import SymbolicF


def _reduction_source(variable, over, position):
    """Use affine rows for gaps and the actual window for trimmed shifts."""
    if over is not None:
        axis = _axis_position(variable.index, over, position)
        if output_axis(variable.index[axis]) is over:
            over = variable.index[axis]
    if (
        isinstance(variable._, SelectionValues)
        and padded_selection(variable) is None
    ):
        return variable.make_function(), over
    return variable, over


def _determine_index(variable, over, position):
    """Select V columns for a whole-set or one-axis reduction."""
    variable_index = tuple(variable.index)
    if over is not None:
        length = len(over)
        position = _axis_position(variable_index, over, position)

        # Precompute slices
        before = variable_index[:position]
        next_axis = position + 1
        after = variable_index[next_axis:]

        # Build variables
        _variables = [
            variable(*before, _index, *after, make_new=True) for _index in over
        ]

    else:
        # sum over the entire set
        _variables = variable._
        length = len(variable)
        position = None
        over = variable.index

    return _variables, over, length, position


def _output_layout(variable, position):
    """Describe the coordinates left after reducing a variable set."""
    axes = tuple(variable.index)
    if position is None:
        axes = ()
    else:
        after = position + 1
        axes = axes[:position] + axes[after:]
    return axes, tuple(product(*output_axes(axes)))


def _birth_parent(variable, _variables, over, position, length):
    """Build the compact V-sum container with its remaining output axes."""
    _f = F()
    _f.case = FCase.SUM
    _f.issumhow = (variable.copy(), over, position)
    _f.variables = _variables
    _f.index = tuple(v.index for v in _f.variables)
    _f.one = _f
    _f.one_type = Elem.F
    _f.give_name()

    _f._row_layout = _output_layout(variable, position)
    _f.rhs_thetas = []
    length_var = len(_variables[0])
    keys = list(zip(*(v.map for v in _f.variables)))
    coefficients: list[list[Number]] = [
        [1] * length for _ in range(length_var)
    ]
    _f.A = coefficients
    return _f, length_var, keys


def _birth_children(f, length_var, keys, *, variable, over, position, length):
    """Build unit-weight scalar rows with stable term order and positions."""
    for n in range(length_var):
        # make the child functions
        f_child = F()
        f_child.variables = [v[n] for v in f.variables]
        f_child.P = [v.n for v in f_child.variables]
        coefficients: list[Number] = [1] * length
        f_child.A = coefficients
        key = keys[n]
        f_child.issumhow = (variable[length * n], over, position)
        f_child.parent = f
        f_child.pos = n
        f_child.case = FCase.SUM
        f_child.rhs_thetas = []
        f.P.append(f_child.P)
        f_child.give_name()
        f_child._ = [f_child]
        f._.append(f_child)
        f.map[key] = f_child
        f_child.map[key] = f_child
        f_child.index = key
        f_child.one = f_child
        f_child.one_type = Elem.F
    freeze_family(f)
    return f


@overload
def sigma(
    variable: P, over: I | None = None, position: int | None = None
) -> P: ...


@overload
def sigma(
    variable: V | T | F, over: I | None = None, position: int | None = None
) -> F: ...


def sigma(
    variable: V | T | P | F,
    over: I | None = None,
    position: int | None = None,
) -> P | F:
    """
    Sum all entries or remove one axis while keeping the others in order.

    Parameters return independent data or a symbolic sum that can be bound
    later. Decisions, theta values and affine expressions return an affine
    result that refers to the original columns. For a flow on two identical
    site axes, use ``position=0`` for incoming flow or ``position=1`` for
    outgoing flow.

    :param variable: Parameter, decision, theta or affine expression.
    :type variable: P | V | T | F
    :param over: Axis to remove. Omit it for a total.
    :type over: I | None
    :param position: zero-based position of the reduction axis, if needed.
    :type position: int | None

    :returns: Summed data or affine expression.
    :rtype: P | F

    .. admonition:: Example

        .. code-block:: python

            from gana import I, Prg, V, sigma

            p = Prg()
            p.plants = I("north", "south")
            p.day = I(size=3)
            p.production = V(p.plants, p.day)
            daily_total = sigma(p.production, over=p.plants)
            p.limit = daily_total <= 10

            assert p.A == [
                [1, 0, 0, 1, 0, 0],
                [0, 1, 0, 0, 1, 0],
                [0, 0, 1, 0, 0, 1],
            ]
    """
    if position is not None and over is None:
        message = "A reduction position requires an index"
        raise ValueError(message)
    if not isinstance(variable, (P, V, T, F)):
        message = "sigma requires a parameter, decision, theta or expression"
        raise TypeError(message)
    native = import_module("gana.backends.native.algebra")
    if isinstance(variable, P):
        if variable.sym:
            modeling = import_module("gana.symbolic.modeling")
            return modeling.sum_parameter(variable, over, position)
        return native.sum_parameter(variable, over, position)
    if "_symbolic_expr" in vars(variable):
        return cast("SymbolicF", variable).sum(over, position)
    return _sum_affine(variable, over, position, native)


def _sum_affine(variable, over, position, native):
    """Use the same axis rules for compiled rows and compatibility rows."""
    if isinstance(variable, V):
        variable, over = _reduction_source(variable, over, position)
    result = native.try_sum(variable, over, position)
    if result is not None:
        return result

    if isinstance(variable, T):
        return sum_theta(variable, over, position)
    if isinstance(variable, V) and isinstance(variable._, SelectionValues):
        variable = variable.make_function()
    if isinstance(variable, F) or not len(variable):
        return sum_expression(variable, over, position)
    if over is not None and len(variable) != prod(map(len, variable.index)):
        return sum_expression(variable.make_function(), over, position)
    return _sum_rectangular(variable, over, position)


def _sum_rectangular(variable, over, position):
    """Use the compact decision-only representation for complete slices."""
    _variables, over, length, position = _determine_index(
        variable,
        over,
        position,
    )

    pair_terms = 2
    if length == pair_terms:
        # short-circuit for length 2
        # just v_0 + v_1
        result = _variables[0] + _variables[1]
        result._row_layout = _output_layout(variable, position)
        return result

    f, length_var, keys = _birth_parent(
        variable,
        _variables,
        over,
        position,
        length,
    )

    return _birth_children(
        f,
        length_var,
        keys,
        variable=variable,
        over=over,
        position=position,
        length=length,
    )
