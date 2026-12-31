"""Explicit, read-only conversion of bound variables and affine expressions."""

from collections.abc import Iterator

from .block.program import _owner_token
from .indexing.selection import SelectionValues
from .sets.function import F
from .sets.parameter import P
from .sets.theta import T
from .sets.variable import V


def _operands(expression: V | F) -> Iterator[P | V | T]:
    """Visit native roots or the symbolic operands retained by a formula."""
    if isinstance(expression, V):
        if isinstance(vars(expression).get("_"), SelectionValues) and any(
            member is None for member in expression
        ):
            message = "Choose a selection with all members bound."
            raise ValueError(message)
        yield expression
        return
    owners = vars(expression).get("_native_owners")
    if owners is not None:
        for owner in owners:
            yield owner.root
        return
    yield from expression.variables
    yield from expression.rhs_thetas
    if "_symbolic_expr" in vars(expression):
        yield from expression.mul_parameters
        yield from expression.rhs_parameters


def validate_same_program(*expressions: V | F) -> None:
    """Reject unbound, replaced or foreign owners without registering rows."""
    owner = None
    for expression in expressions:
        if not isinstance(expression, (V, F)):
            message = "Expected a Gana variable or expression."
            raise TypeError(message)
        for operand in _operands(expression):
            token = _owner_token(operand)
            if token is None:
                message = "Supply operands bound to a program."
                raise ValueError(message)
            if owner is not None and owner is not token:
                message = "Expressions must belong to the same program."
                raise ValueError(message)
            owner = token


def as_gana(value: object) -> V | F:
    """Return a native handle or call the type's hook once."""
    if not isinstance(value, (V, F)):
        hook = getattr(type(value), "__gana__", None)
        if hook is None:
            message = "Expected a native handle or an object with __gana__."
            raise TypeError(message)
        value = hook(value)
        if not isinstance(value, (V, F)):
            message = "__gana__ must return a native variable or expression."
            raise TypeError(message)
    validate_same_program(value)
    return value
