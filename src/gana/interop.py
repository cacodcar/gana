"""Explicit, read-only conversion of bound variables and affine expressions."""

from .sets.function import F
from .sets.variable import V


def validate_same_program(*expressions: V | F) -> None:
    """Reject unbound, replaced or foreign owners without registering rows."""
    owner = None
    for expression in expressions:
        if not isinstance(expression, (V, F)):
            message = "Expected a Gana variable or expression."
            raise TypeError(message)
        for variable in expression.variables:
            root = variable._owner_root
            if vars(root).get("_replaced"):
                message = "Rebuild expressions after replacing an owner."
                raise ValueError(message)
            token = getattr(root, "_program_token", None)
            if token is None:
                message = "Supply a variable bound to a program."
                raise ValueError(message)
            if owner is not None and owner is not token:
                message = "Expressions must belong to the same program."
                raise ValueError(message)
            owner = token


def as_gana(value: object) -> V | F:
    """Return a native handle or invoke the type's conversion hook exactly once."""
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
