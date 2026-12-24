"""Bind indexed price and demand expressions after explicit assignment."""

import operator
from importlib import import_module

from ..sets.cases import PCase
from ..sets.parameter import P
from ..storage import parameters as storage
from .parameters import _is_scalar

_SIGNS = {
    operator.add: "+",
    operator.sub: "-",
    operator.mul: "*",
    operator.truediv: "/",
    operator.floordiv: "//",
    operator.mod: "%",
    operator.pow: "^",
    operator.neg: "neg",
    abs: "abs",
}


def _leaf(value, width):
    """Only bound numeric inputs may enter the coefficient workspace."""
    if isinstance(value, (float, int)):
        return float(value)
    if not isinstance(value, P) or value.sym:
        return None
    if not _is_scalar(value) and (
        len(value) != width or value.case != PCase.SET
    ):
        return None
    numeric = storage.numeric_storage(value)
    return numeric.handle if numeric is not None else value._numeric_values


def _operation(value, width):
    """Preserve the left indexed domain and its ordinary P naming rules."""
    if not isinstance(value, P) or not value.sym:
        return None
    calculation = vars(value).get("_calculation")
    if calculation is None or calculation[0] not in _SIGNS:
        return None
    operation, operands = calculation
    left, right = operands[0], operands[-1]
    if not isinstance(left, P) or len(left) != width:
        return None
    return _SIGNS[operation], left, right


def _collect(source, cache):
    """Number dependencies by object identity, including shared subtrees."""
    width = len(source)
    inputs, values, steps = {}, [], {}
    pending = [(source, False)]
    while pending:
        value, ready = pending.pop()
        key = id(value)
        if key in inputs or key in steps:
            continue
        resolved = cache.get(key, value)
        node = _operation(resolved, width)
        if node is None:
            data = _leaf(resolved, width)
            if data is None:
                return None
            inputs[key] = resolved
            values.append(data)
        elif ready:
            sign, left, right = node
            steps[key] = sign, id(left), id(right)
        else:
            pending.extend(((value, True), (node[2], False), (node[1], False)))
    return inputs, values, steps


def _label(result, owner, right, sign):
    """Retain ordinary unary names and the sign of a negated set."""
    if sign == "abs":
        result.name = f"|{owner.name}|"
    elif sign != "neg":
        result.name = owner._operation_name(right, sign, False)
    elif owner.case == PCase.NEGSET:
        result.name = owner.name[1:]
    else:
        result.case = PCase.NEGSET
        result.name = f"-{owner}"


def _result(inputs, steps, values, target):
    """Build the final indexed parameter and keep intermediate labels only."""
    domain = next(iter(inputs.values()))
    labels = inputs.copy()
    for key, (sign, left, right) in steps.items():
        owner = labels[left]
        if key == target:
            result = domain._with_values(values, **owner.args)
        else:
            result = P(**owner.args)
        _label(result, owner, labels[right], sign)
        labels[key] = result
    return labels[target]


def bind_coefficients(source, cache):
    """Resolve one arithmetic graph without changing the abstract source.

    Selections, reductions, unassigned leaves and exceptional arithmetic
    keep the ordinary replay order, including its error messages.
    """
    if len(source) <= 1 or _operation(source, len(source)) is None:
        return None
    graph = _collect(source, cache)
    if graph is None:
        return None
    inputs, values, steps = graph
    slots = {key: i for i, key in enumerate((*inputs, *steps))}
    operations = [(op, slots[a], slots[b]) for op, a, b in steps.values()]
    try:
        result = import_module("gana._native").bind_parameters(
            values, operations
        )
    except (OverflowError, ZeroDivisionError):
        return None
    if result is None:
        return None
    return _result(inputs, steps, result, id(source))
