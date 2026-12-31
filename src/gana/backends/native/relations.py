"""Scale a constraint as a relation, independently of affine multiplication."""

from ...indexing.broadcast import indexed, project
from ...sets.birth import make_P
from ...sets.function import F
from ...sets.operands import normalize_operand
from ...sets.parameter import P
from ...symbolic.modeling import SymbolicF
from .algebra import NativeRows, _layout, _make, _operand


def _parameter(factor):
    """Normalize literal coefficients without accepting truth values."""
    factor = normalize_operand(factor)
    if isinstance(factor, P):
        return factor
    values = factor if isinstance(factor, list) else [factor]
    if any(type(x) not in (int, float) for x in values):
        message = "Constraint scaling requires a numeric operand"
        raise TypeError(message)
    return make_P(factor)


def scale(function, factor, inequality, divide):
    """Resolve selected values before constructing an independent relation."""
    parameter = _parameter(factor)
    layout = _layout(function)
    plan = project(parameter, layout) if indexed(parameter) else None
    if parameter.sym:
        # Preserve the operation and its selection until all signs are known.
        left, right = (
            (function, parameter) if divide else (parameter, function)
        )
        return SymbolicF(
            one=left,
            two=right,
            div=divide,
            mul=not divide,
            relation_inequality=inequality,
            relation_projection=plan,
        )
    batch, _, snapshot, _ = _operand(parameter)
    args = (len(function), plan.digits if plan else (), inequality, divide)
    result = _product(function, batch, args, layout, parameter)
    if inequality:
        vars(result)["_relation_signs"] = snapshot, plan
    return result


def _product(function, batch, args, layout, parameter):
    """Apply the signed projection to captured rows, even after inspection."""
    if isinstance(function, NativeRows) and len(function):
        try:
            scaled = batch.relation_factors(*args, function._native_batch)
        except OverflowError:
            pass  # Detached rows use arbitrary precision.
        else:
            inequality, divide = args[2:]
            label = f"|{parameter}|" if inequality else str(parameter)
            label = f"({function}) {'/' if divide else '*'} {label}"
            return _make(
                scaled, function._native_owners, ("packed", label), layout
            )
    factors = batch.relation_factors(*args)
    values = factors.offsets()
    weight = make_P(values[0] if len(values) == 1 else values)
    return F(one=weight, two=function, mul=True)
