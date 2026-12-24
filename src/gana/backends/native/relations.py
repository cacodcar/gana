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
    factors = batch.relation_factors(
        len(function), plan.digits if plan else (), inequality, divide
    )
    label = f"|{parameter}|" if inequality else str(parameter)
    label = f"({function}) {'/' if divide else '*'} {label}"
    result = _product(function, factors, layout, label)
    if inequality:
        vars(result)["_relation_signs"] = snapshot, plan
    return result


def _product(function, factors, layout, label):
    """Reuse the native batch unless its editable representation took over."""
    if isinstance(function, NativeRows) and function._is_lazy():
        owners = function._native_owners
        slots = list(range(len(owners)))
        try:
            scaled = function._native_batch.combine(factors, slots, [], "mul")
        except OverflowError:
            pass  # Preserve oversized integer products in Python.
        else:
            return _make(scaled, owners, ("packed", label), layout)
    # Already edited rows must read their current coefficients. A symbolic
    # source with a known scale also uses this branch after sign validation.
    values = factors.offsets()
    weight = make_P(values[0] if len(values) == 1 else values)
    return F(one=weight, two=function, mul=True)
