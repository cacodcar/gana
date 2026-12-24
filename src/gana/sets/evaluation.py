"""Bind each decision or theta coordinate once for direct affine evaluation."""

from collections.abc import Mapping
from math import isfinite
from numbers import Rational, Real

from .. import _native
from .operands import normalize_operand


def _inputs(rows, theta):
    """Group coordinates by owner, retaining first use within each group."""
    groups: dict[str, dict] = {}
    for row in rows:
        if theta:
            for owner, key, _ in row._theta_terms:
                member = owner.map[key]
                bounds = (
                    (member.lb, member.ub) if hasattr(member, "lb") else member
                )
                groups.setdefault(owner.name, {}).setdefault(key, bounds)
        else:
            for v in row.variables:
                groups.setdefault(v._owner_root.name, {}).setdefault(v.n, v)
    return groups


def inputs(expression, theta=False):
    """Expose an immutable sequence of the required family names."""
    return tuple(_inputs(expression, theta))


def scale(value):
    """Reject invalid scales before zero and unit simplifications."""
    if value is None or isinstance(value, bool):
        message = "An affine scale requires a finite numeric operand"
        raise TypeError(message)
    if isinstance(value, (int, float)) and not isfinite(value):
        message = "An affine scale must be finite"
        raise ValueError(message)
    return value


def _numbers(value, size):
    """Validate the complete supplied vector before evaluation."""
    if isinstance(value, list):
        value = [normalize_operand(item) for item in value]
    else:
        value = normalize_operand(value)
    items = value if isinstance(value, (list, tuple)) else [value]
    if len(items) != size:
        message = "Expected one value per variable term after grouping"
        raise ValueError(message)
    for v in items:
        if (
            isinstance(v, bool)
            or not isinstance(v, Real)
            or (not isinstance(v, Rational) and not isfinite(v))
        ):
            message = "Inputs must be finite real numbers"
            raise ValueError(message)
    return items


def _arguments(groups, values, scalar):
    if isinstance(values, Mapping):
        if groups.keys() != values.keys():
            message = "Expected one value for every input name"
            raise ValueError(message)
        return values
    if scalar:
        if sum(map(len, groups.values())) != len(values):
            message = "Expected one value per variable term after grouping"
            raise ValueError(message)
        numbers = iter(values)
        return {
            k: [next(numbers) for _ in group] for k, group in groups.items()
        }
    if len(groups) != len(values):
        message = "Expected one argument per decision family"
        raise ValueError(message)
    return dict(zip(groups, values, strict=True))


def _decisions(groups, values, scalar):
    supplied = _arguments(groups, values, scalar)
    result: dict[int, Real] = {}
    for name, members in groups.items():
        numbers = _numbers(supplied[name], len(members))
        result.update(zip(members, numbers, strict=True))
    return result


def _parameters(groups, values):
    if values is None:
        values = {}
    elif not isinstance(values, Mapping):
        if len(groups) != 1:
            message = "Supply theta values by name"
            raise ValueError(message)
        values = {next(iter(groups)): values}
    if values.keys() - groups.keys():
        message = "Unknown theta input"
        raise ValueError(message)
    result = {}
    for name, members in groups.items():
        supplied = (
            _numbers(values[name], len(members)) if name in values else None
        )
        for i, (key, bounds) in enumerate(members.items()):
            point = None if supplied is None else supplied[i]
            result[name, key] = _theta_value(bounds, point)
    return result


def _theta_value(bounds, point):
    """Fixed coordinates are constants. Varying coordinates may extrapolate."""
    lo, hi = bounds
    if point is None and lo != hi:
        message = "Expected mp_values for varying thetas"
        raise ValueError(message)
    if lo == hi and point is not None and point != lo:
        message = "Cannot change a fixed theta"
        raise ValueError(message)
    return lo if point is None else point


def _terms(row, decisions, parameters):
    """Order each occurrence after binding the distinct coordinates."""
    linear = [(a, decisions[n]) for n, a in zip(row.P, row.A, strict=True)]
    rhs = [(a, parameters[t.name, k]) for t, k, a in row._theta_terms]
    return linear, row.B or 0, rhs


def solved(expression, number):
    """Bind each declared member once and keep the exposed history live."""
    scalar = vars(expression).get("parent") is not None
    rows = [expression] if scalar else list(expression)
    decisions = {}
    for row in rows:
        if row._theta_terms:
            message = (
                "Evaluate parametric expressions with explicit theta values"
            )
            raise ValueError(message)
        for variable in row.variables:
            if variable.n not in decisions:
                decisions[variable.n] = variable.X[number]
    values = _evaluate(rows, decisions, {})
    for row, value in zip(rows, values, strict=True):
        dict.__setitem__(row.X, number, value)
    return values[0] if scalar else values


def _evaluate(rows, decisions, parameters):
    """Evaluate one complete batch from ordered term occurrences."""
    return _native.evaluate_rows(
        [_terms(row, decisions, parameters) for row in rows]
    )


def columns(terms):
    """Combine repeated columns in their original occurrence order."""
    return _native.column_sums(terms)


def reciprocal(value):
    """Divide once, before broadcasting a scalar over the selected rows."""
    return _native.parameter_values(1.0, value, "/").payload().get(0)


def _supplied(values, at):
    if at is not None and (values or not isinstance(at, Mapping)):
        message = "Use positional arguments or a named input mapping"
        raise TypeError(message)
    return values if at is None else at


def _row_arguments(values, at, mp_values):
    """Recognize the original nested list of per-row argument vectors."""
    if at is not None or len(values) != 1 or mp_values is not None:
        return False
    vector = values[0]
    return isinstance(vector, (tuple, list)) and (
        not vector or isinstance(vector[0], (tuple, list))
    )


def _single(rows, values, mp_values):
    """Distinguish a scalar reduction from an indexed one-row vector."""
    if len(rows) != 1:
        return False
    if rows[0].issumhow is not None:
        return True
    if isinstance(mp_values, Mapping):
        values = (*values, *mp_values.values())
    else:
        values = (*values, mp_values)
    return not any(isinstance(v, (list, tuple)) for v in values)


def evaluate(expression, values, at, mp_values):
    """Retain row-wise evaluation and also accept grouped or named inputs."""
    supplied = _supplied(values, at)
    scalar = vars(expression).get("parent") is not None
    rows = [expression] if scalar else list(expression)
    if any(row is None for row in rows):
        message = "Cannot evaluate absent rows"
        raise ValueError(message)
    if not scalar and _row_arguments(values, at, mp_values):
        return _native.evaluate_rows(
            [
                _terms(
                    row,
                    _decisions(_inputs([row], False), args, True),
                    _parameters(_inputs([row], True), None),
                )
                for row, args in zip(rows, values[0], strict=True)
            ]
        )
    variables = _decisions(_inputs(rows, False), supplied, scalar)
    parameters = _parameters(_inputs(rows, True), mp_values)
    result = _evaluate(rows, variables, parameters)
    return _shape_result(rows, result, supplied, mp_values, scalar)


def _shape_result(rows, result, supplied, mp_values, scalar):
    args = supplied.values() if isinstance(supplied, Mapping) else supplied
    return result[0] if scalar or _single(rows, args, mp_values) else result


def negate(value):
    """Change the sign without narrowing an arbitrary-precision integer."""
    return _native.orient_value(value, True)


def combine(left, base, right, rhs, factor):
    """Detached or temporary rows use the same ordered arithmetic as Rust."""
    return _native.combine_terms(left, base, right, rhs, factor)
