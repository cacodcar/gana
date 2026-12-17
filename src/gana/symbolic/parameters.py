"""Opt-in parameter arithmetic that retains LaTeX without fake numbers."""

from __future__ import annotations

from .expression import SymbolicExpression as E


_OPERATIONS = {
    "+": "add",
    "-": "sub",
    "*": "mul",
    "/": "div",
    "//": "floordiv",
    "%": "mod",
    "^": "pow",
}


def expression_for(value) -> E:
    """Produce a printing leaf without touching Gana's numerical compiler."""
    from ..sets.cases import PCase
    from ..sets.parameter import P

    if isinstance(value, P):
        if value.sym:
            saved = value.__dict__.get("_symbolic_expr")
            if saved is not None:
                return saved
            name = value.name or value._ltx or "p"
            latex = value._ltx or name.replace("_", r"\_")
            if value.index and not value.__dict__.get("_implicit_coordinates"):
                latex += "_{" + value.index_ltx + "}"
            return E.symbol(latex, name=name)
        if value.case in {PCase.NUM, PCase.NEGNUM, PCase.ZERO}:
            number = value._[-1]
            return E.number(int(number) if float(number).is_integer() else number)
        return E.display(value.latex())
    if isinstance(value, (int, float)):
        return E.number(value)
    if isinstance(value, list):
        # Legacy list coefficients have no declared index symbol.
        return E.display(r"\varphi")
    raise TypeError("Symbolic parameter arithmetic requires a P or numeric operand")


def _is_scalar(value) -> bool:
    from ..sets.parameter import P
    from ..sets.cases import PCase

    if isinstance(value, (int, float)):
        return True
    return isinstance(value, P) and (
        value.case in {PCase.NUM, PCase.NEGNUM, PCase.ZERO}
        or (value.sym and value.__dict__.get("_implicit_coordinates", False))
    )


def _shape(left, right):
    """Use existing scalar broadcasting and validate equal nonscalar lengths."""
    from ..sets.parameter import P

    left_count = len(left)
    right_count = len(right) if isinstance(right, (P, list)) else 1
    left_scalar, right_scalar = _is_scalar(left), _is_scalar(right)
    if not left_scalar and not right_scalar and left_count != right_count:
        raise ValueError("Numeric operand lengths must match unless one is a scalar")
    count = max(left_count, right_count)
    if not left_scalar and left_count != count:
        raise ValueError("Incompatible indexed parameter lengths")
    if not right_scalar and right_count != count:
        raise ValueError("Incompatible indexed parameter lengths")
    axes = left.index
    if left_scalar and isinstance(right, P) and count > 1:
        axes = right.index
    if left_scalar and isinstance(right, list) and count > 1:
        from ..sets.index import I

        axes = (I(size=count, dummy=True),)
    if (
        len(axes) and isinstance(right, P)
        and right_count == count and left_count != count
    ):
        axes = right.index
    scalar = left_scalar and right_scalar
    return axes, count, scalar


def _values(value, count: int) -> list[float | int | None]:
    from ..sets.parameter import P

    if isinstance(value, P):
        data = list(value._)
        if _is_scalar(value):
            return [data[-1]] * count
        return data
    if isinstance(value, list):
        return value
    return [value] * count


def symbolic_numeric_operation(left, right, operation, symbol: str, *, reverse=False):
    """Return symbolic P; optionally retain ordinary numeric results if known."""
    from ..sets.parameter import P

    if symbol not in _OPERATIONS:
        raise ValueError("Unsupported symbolic parameter operation")
    if not isinstance(right, (P, int, float, list)):
        return NotImplemented
    axes, count, scalar = _shape(left, right)
    a, b = expression_for(left), expression_for(right)
    lval, rval = _values(left, count), _values(right, count)
    if reverse:
        a, b = b, a
        lval, rval = rval, lval
    values = None
    if all(v is not None for v in lval) and all(v is not None for v in rval):
        values = [operation(x, y) for x, y in zip(lval, rval)]
    # Result construction is deliberately independent of native parameter storage.
    payload = (values[0] if scalar else values) if values is not None else None
    result = P(*axes, _=payload, sym=True)
    if scalar and not result.__dict__.get("_implicit_coordinates"):
        result._implicit_coordinates = True
    result._symbolic_expr = E.binary(_OPERATIONS[symbol], a, b)
    return result


def symbolic_unary(value, operation: str, *, numeric=None):
    """Apply a unary operation without inferring an unassigned numerical value."""
    from ..sets.parameter import P

    expression = expression_for(value)
    data = None
    if all(v is not None for v in value._):
        if numeric is None:
            raise TypeError("Numerical unary evaluator is required")
        data = [numeric(v) for v in value._]
    scalar = _is_scalar(value)
    payload = (data[0] if scalar else data) if data is not None else None
    result = P(*value.index, _=payload, sym=True)
    if scalar:
        result._implicit_coordinates = True
    result._symbolic_expr = E.unary(operation, expression)
    return result
