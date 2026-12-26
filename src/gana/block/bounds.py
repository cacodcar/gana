"""Validate a decision domain before allocating any variable columns."""

import operator
from dataclasses import dataclass
from importlib import import_module
from sys import float_info

from numpy import bool_ as numpy_bool
from numpy import generic, ndarray

from ..indexing.broadcast import project
from ..sets.cases import ICase
from ..sets.constraint import C
from ..sets.parameter import P
from ..symbolic.modeling import SymbolicF
from ..symbolic.parameters import _is_scalar, coefficient
from .declarations import available


def _flags(size, enabled):
    """A singleton list describes one key. Only a scalar broadcasts."""
    if isinstance(enabled, (ndarray, numpy_bool)):
        enabled = enabled.tolist()
    if type(enabled) is bool:
        return [enabled]
    if not isinstance(enabled, list) or any(
        type(v) is not bool for v in enabled
    ):
        message = "enabled requires a boolean or a list of booleans"
        raise TypeError(message)
    if len(enabled) != size:
        message = "Expected one enabled flag per decision coordinate"
        raise ValueError(message)
    return enabled.copy()


def _projection(variable, value):
    """Only implicit vectors use positional alignment for direct bounds."""
    if not value.index or vars(value).get("_implicit_coordinates"):
        return None
    if not isinstance(value.index, tuple):
        message = "Bound parameters require explicit, unambiguous axes"
        raise TypeError(message)
    if all(axis.case == ICase.DUMMY for axis in value.index):
        return None
    domain = variable.index, variable.map
    return project(value, domain, require_axes=True)


def _parameter(variable, value):
    """Read required coordinates only, including reversed and sparse axes."""
    plan = _projection(variable, value)
    if value.sym:
        return value
    if plan is not None:
        slots = plan.positions(len(variable.map))
        storage = value.__dict__.get("_native_storage")
        if storage is not None:
            return storage.handle.take(slots).values()
        return [value[n] for n in slots]
    if len(value) == 1 and _is_scalar(value):
        return value[0]
    return list(value)


def _numeric(value):
    """Preserve a scalar until the native domain check and row construction."""
    if value is None or isinstance(value, P):
        return []
    return value if isinstance(value, list) else [value]


def _literal(value):
    """Unwrap NumPy scalars without coercing a Boolean to a coefficient."""
    if isinstance(value, generic):
        value = value.item()
    if type(value) not in (int, float):
        message = "Bounds must be real numbers"
        raise TypeError(message)
    if type(value) is int and (
        value.bit_length() > float_info.max_exp or value != float(value)
    ):
        message = "Integer bound cannot be represented exactly"
        raise ValueError(message)
    return value


def _checked(variable, value):
    """Copy each supplied side before checking the joint domain."""
    if value is None:
        return None
    if isinstance(value, P):
        value = _parameter(variable, value)
        if isinstance(value, P):
            return value
    if isinstance(value, ndarray):
        value = value.tolist()
    if not isinstance(value, list):
        return _literal(value)
    if len(value) != len(variable.map):
        message = "Expected one bound per decision coordinate"
        raise ValueError(message)
    return [_literal(item) for item in value]


def _disabled(variable, lower, upper, enabled):
    """Check every known endpoint, even if the other side is symbolic."""
    return import_module("gana._native").disabled_positions(
        len(variable.map),
        (variable.nn, variable.itg, variable.bnr),
        _numeric(lower),
        _numeric(upper),
        enabled,
    )


@dataclass
class Limits:
    """A validated batch of named rows for one decision declaration."""

    lower: object
    upper: object
    enabled: list[bool]
    disabled: list[int]

    def sides(self, name):
        """Yield only the supplied sides, in registration order."""
        if self.lower is not None:
            yield f"{name}_lb", operator.ge, self.lower
        if self.upper is not None:
            yield f"{name}_ub", operator.le, self.upper

    def register(self, program, name, variable):
        """Emit one equality per disabled member, retaining its original ID."""
        for attr, relation, value in self.sides(name):
            if isinstance(value, P):
                row = self._symbolic(variable, relation, value)
            else:
                row = relation(variable, value)
            setattr(program, attr, row)
        if self.disabled:
            view = variable.copy()
            storage = view._symbol_storage
            if len(self.disabled) != len(variable):
                storage.positions = storage.positions.take(self.disabled)
            variable._disabled = bytes(not flag for flag in self.enabled)
            if len(self.enabled) == 1:
                variable._disabled *= len(variable)
            setattr(program, f"{name}_disabled", view == 0)

    @staticmethod
    def _endpoint(variable, value):
        """Capture a declaration's projection for the joint domain check."""
        if not isinstance(value, P):
            return coefficient(_numeric(value)), True
        plan = _projection(variable, value)
        source = coefficient(value)
        if plan is not None:
            source = import_module("gana._native").Expression(
                "project", (len(variable.map), plan.digits), source
            )
        return source, _is_scalar(value)

    def _symbolic(self, variable, relation, value):
        """Freeze membership now and validate both sides at instantiation."""
        source = variable.copy()
        left, right = (
            (value, source) if relation is operator.ge else (source, value)
        )
        expr = SymbolicF(
            one=left,
            two=right,
            sub=True,
            relation_projection=_projection(variable, value),
        )
        vars(expr)["_bound_domain"] = (
            len(variable.map),
            (variable.nn, variable.itg, variable.bnr),
            self._endpoint(variable, self.lower),
            self._endpoint(variable, self.upper),
            self.enabled,
        )
        return C(expr, leq=True)


def prepare(program, name, variable):
    """Validate all names and values before the first registry write."""
    if "_declared_bounds" not in vars(variable):
        return None
    lb, ub, enabled = variable._declared_bounds
    size = len(variable.map)
    flags = _flags(size, enabled)
    lo, hi = _checked(variable, lb), _checked(variable, ub)
    disabled = _disabled(variable, lo, hi, flags)
    plan = Limits(lo, hi, flags, disabled)
    if not size:
        return Limits(None, None, flags, [])
    for attr, _, value in plan.sides(name):
        available(program, attr)
        if isinstance(value, P) and not program._bound_here(value):
            message = "Register a symbolic bound before using it"
            raise ValueError(message)
    if disabled:
        available(program, f"{name}_disabled")
    return plan
