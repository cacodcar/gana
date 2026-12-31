"""Function Compositions"""

from __future__ import annotations

from typing import TYPE_CHECKING, Literal

from gana.types import Number

from ..backends.native.algebra import constant, maximum_cost
from ..sets.function import F
from ..sets.objective import O
from ..sets.parameter import P
from ..symbolic.modeling import SymbolicF

if TYPE_CHECKING:
    from ..sets.variable import V


def _maximum(function):
    """Keep the declaration in its original direction until binding."""
    declared = O(function)
    if isinstance(function, SymbolicF):
        # Keep the canonical display, but bind the unsigned graph exactly once.
        display = O(-function)
        vars(display)["_declared_expression"] = declared.function
        return display
    signed = maximum_cost(function)
    objective = O(signed)
    vars(objective)["_declared_expression"] = declared.function
    return objective


def _objective(function, sense: Literal["min", "max"]):
    """Keep the declared value separate from the scalar solver cost."""
    if isinstance(function, (int, float)):
        function = P(_=function)
    if isinstance(function, P) and function.sym:
        expression = SymbolicF(one=function, two=0, add=True)
        objective = O(expression, parameter=function)
        vars(objective)["_abstract_parameter"] = function
    elif isinstance(function, P) and not function._scalar():
        objective = O(constant(P(_=0)))
        vars(objective)["vector"] = tuple(function._)
    elif isinstance(function, P):
        expression = constant(function)
        objective = _maximum(expression) if sense == "max" else O(expression)
    else:
        objective = _maximum(function) if sense == "max" else O(function)
    vars(objective)["sense"] = sense
    return objective


def inf(function: F | V | P | Number) -> O:
    """
    Minimize a scalar function.

    Reduce decision expressions to one row. A constant parameter, including
    a vector, asks for feasibility and keeps its declared shape on success.

    :param function: function to minimize
    :type function: F | V | P | Number

    .. admonition:: Example

        .. code-block:: python

            from gana import I, P, Prg, V, inf, sigma

            p = Prg()
            p.plants = I("north", "south")
            p.production = V(p.plants)
            p.cost = P(p.plants, _=[3, 7])
            p.objective = inf(sigma(p.cost * p.production))
            assert p.C == [3, 7]
    """
    return _objective(function, "min")


def sup(function: F | V | P | Number) -> O:
    """
    Maximize a scalar function by minimizing its negative.

    Indexed expressions require explicit reduction, as with :func:`inf`.
    The solver minimizes the negative expression. Results report the
    declared maximum, including its offset. Parameter vectors retain
    their original order in feasibility solves.

    :param function: function to maximize
    :type function: F | V | P | Number

    .. admonition:: Example

        .. code-block:: python

            from gana import Prg, V, sup

            p = Prg()
            p.sales = V()
            p.profit = sup(4 * p.sales - 5)
            # The equivalent minimization objective is -4*sales + 5.
            assert p.C == [-4]
            assert p.profit.constant == 5
    """
    return _objective(function, "max")
