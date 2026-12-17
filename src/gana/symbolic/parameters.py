"""Value-independent parameter expressions and optional numerical data."""

from __future__ import annotations

from itertools import product
from math import isfinite
from warnings import warn

from ..indexing.staging import CartesianMap, fill_map
from ..sets import parameter as parameter_sets
from ..sets.cases import PCase
from ..sets.index import I
from ..sets.operands import normalize_operand
from .expression import Operation
from .expression import SymbolicExpression as E

_OPERATIONS: dict[str, Operation] = {
    "+": "add",
    "-": "sub",
    "*": "mul",
    "/": "div",
    "//": "floordiv",
    "%": "mod",
    "^": "pow",
}
_CONSTANT_CASES = (PCase.NUM, PCase.NEGNUM, PCase.ZERO)


def _real(value) -> float:
    """Reject invalid data even when the other operand is unknown."""
    if not isinstance(value, (int, float)):
        message = "Symbolic parameter values must be real numbers"
        raise TypeError(message)
    if not isfinite(value):
        message = "Symbolic parameter values must be finite"
        raise ValueError(message)
    return float(value)


def _declared_axis(axis):
    """Materialize unbound I declarations locally, leaving originals intact."""
    if isinstance(axis, tuple):
        return tuple(_declared_axis(member) for member in axis)
    if not isinstance(axis, I) or axis or not getattr(axis, "size", 0):
        return axis
    if axis.ordered:
        bound = I(size=axis.size, start=axis.start, ltx=axis._ltx, dummy=True)
        vars(bound)["_declaration"] = axis
        return bound
    local = I(*axis.members, ltx=axis._ltx)
    vars(local)["_declaration"] = axis
    for label in axis.members:
        member = I()
        member.name = str(label)
        member.parent = [local]
        member.pos = [len(local)]
        member.ordered = None
        member._ = [member]
        local._.append(member)
    return local


def declared_axes(axes: tuple) -> tuple:
    """Resolve ordinary, grouped, and standalone symbolic index axes."""
    return tuple(_declared_axis(axis) for axis in axes)


def initialize(parameter, values) -> None:
    """Set up a scalar or indexed domain without numerical case shortcuts."""
    values = normalize_operand(values)
    if not parameter.index:
        if isinstance(values, list):
            parameter._implicit_index(len(values))
        else:
            parameter._implicit_coordinates = True
            parameter.map = {(): None}
    if isinstance(values, list):
        if len(values) != len(parameter.map):
            message = "Parameter values length must match its coordinates"
            raise ValueError(message)
        parameter._ = [_real(value) for value in values]
    else:
        single = None if values is None else _real(values)
        parameter._ = [single] * len(parameter.map)
        parameter._symbolic_constant = single is not None
    fill_map(parameter.map, parameter._)


def validated_values(parameter) -> dict:
    """Validate staged symbolic values without invoking native storage."""
    if len(parameter._) != len(parameter.map):
        message = "Parameter values length must match its coordinates"
        raise ValueError(message)
    result = {}
    for (key, mapped), value in zip(parameter.map.items(), parameter._):
        checked = None if value is None else _real(value)
        if mapped != checked:
            message = "Parameter map and values disagree"
            raise ValueError(message)
        result[key] = checked
    return result


def replace_values(parameter, staged: dict) -> None:
    """Install a validated symbolic payload after a program update."""
    parameter.map = staged
    parameter._ = list(staged.values())
    parameter.case = PCase.SET
    parameter._symbolic_constant = False


def _coordinates(value) -> tuple[str, ...]:
    if isinstance(value.index, set):
        return (value.index_ltx,)
    return tuple(axis.ltx for axis in value._unpack_index(value.index))


def expression_for(value) -> E:
    """Capture declarations and dependencies independently of their values."""
    if isinstance(value, (int, float)):
        return E.number(value)
    if isinstance(value, list):
        return E.display(r"\varphi")
    if not isinstance(value, parameter_sets.P):
        message = "Symbolic parameter arithmetic needs a P or numeric operand"
        raise TypeError(message)
    if value.sym:
        saved = value.__dict__.get("_symbolic_expr")
        if saved is not None:
            return saved
        name = value.name or value._ltx or "p"
        return E.indexed(value.ltx, _coordinates(value), name=name)
    if value.case in _CONSTANT_CASES:
        number = value._[-1]
        return E.number(int(number) if float(number).is_integer() else number)
    return E.indexed(value.ltx, _coordinates(value))


def _is_scalar(value) -> bool:
    """Implicit vectors retain their dimension, even at length one."""
    if isinstance(value, (int, float)):
        return True
    if not isinstance(value, parameter_sets.P):
        return False
    if value.sym:
        return not value.index and len(value) == 1
    return value.case in _CONSTANT_CASES


def _domain(left, right):
    """Broadcast constants and preserve the indexed operand's coordinates."""
    if not _is_scalar(left):
        return left
    if not _is_scalar(right):
        return right
    for operand in (left, right):
        if isinstance(operand, parameter_sets.P) and len(operand) > 1:
            return operand
    return None


def _values(value, count: int):
    """Read values positionally and propagate missing data per coordinate."""
    if isinstance(value, parameter_sets.P):
        data = value._
    elif isinstance(value, list):
        data = [_real(item) for item in value]
    else:
        return [_real(value)] * count
    if _is_scalar(value):
        return [data[-1]] * count
    if len(data) != count:
        message = "Numeric operand lengths must match unless one is a scalar"
        raise ValueError(message)
    return data


def _result(source, domain, values, expr):
    """Snapshot a result in domain order, including union and sliced axes."""
    result = parameter_sets.P(sym=True, tag=source.tag, mutable=source.mutable)
    if isinstance(domain, list):
        result._implicit_index(len(domain))
    elif domain is not None:
        result.index = domain.index
        result._implicit_coordinates = getattr(
            domain, "_implicit_coordinates", False
        )
        if hasattr(domain, "_flat_keys"):
            result._flat_keys = domain._flat_keys
        if isinstance(domain.map, CartesianMap):
            result.map = domain.map.snapshot()
        else:
            result.map = dict.fromkeys(domain.map)
    result._ = values
    fill_map(result.map, values)
    result._symbolic_expr = expr
    return result


def _aligned_expression(operand, domain):
    """Preserve each differently ordered operand's own scalar labels."""
    node = expression_for(operand)
    if not isinstance(operand, parameter_sets.P) or _is_scalar(operand):
        return node
    if domain is operand or operand.index == domain.index:
        return node
    axes = _coordinates(operand)
    rows = tuple(
        tuple(member.ltx for member in key) if key else axes
        for key in getattr(operand, "_flat_keys", operand.map)
    )
    return node.align(axes, rows)


def symbolic_numeric_operation(
    left, right, operation, symbol, *, reverse=False
):
    """Evaluate assigned coordinates only, retaining all source symbols."""
    right = normalize_operand(right)
    if not isinstance(right, (parameter_sets.P, int, float, list)):
        return NotImplemented
    domain = _domain(left, right)
    count = 1 if domain is None else len(domain)
    a, b = (right, left) if reverse else (left, right)
    x, y = _values(a, count), _values(b, count)
    if symbol in {"/", "//", "%"} and 0 in y:
        message = "Symbolic parameter division by zero"
        raise ZeroDivisionError(message)
    values = [
        None if u is None or v is None else _real(operation(u, v))
        for u, v in zip(x, y)
    ]
    expr = E.binary(
        _OPERATIONS[symbol],
        _aligned_expression(a, domain),
        _aligned_expression(b, domain),
    )
    result = _result(left, domain, values, expr)
    result._symbolic_constant = _constant(a) and _constant(b)
    return result


def symbolic_unary(value, operation: Operation, *, numeric):
    """Apply one unary operation, retaining unknowns and all coordinates."""
    data = [None if x is None else numeric(x) for x in value._]
    result = _result(
        value, value, data, E.unary(operation, expression_for(value))
    )
    result._symbolic_constant = _constant(value)
    return result


def require_values(parameter) -> None:
    """Disallow conversions or truth claims about unassigned parameters."""
    if any(value is None for value in parameter._):
        message = (
            "Unassigned symbolic parameters cannot be compared or converted "
            "numerically. Build a relation with V or F instead."
        )
        raise TypeError(message)


def _constant(value) -> bool:
    """Respect the numeric comparison semantics of broadcast declarations."""
    return _is_scalar(value) or (
        isinstance(value, parameter_sets.P)
        and value.sym
        and value._symbolic_constant
        and len(value) > 0
    )


def compare(left, right, operation):
    """Compare numerical values or defer to the reflected modeling operator."""
    if not isinstance(right, (parameter_sets.P, int, float, list)):
        return NotImplemented
    require_values(left)
    if isinstance(right, parameter_sets.P):
        require_values(right)
    if _constant(left) and _constant(right):
        other = right._[-1] if isinstance(right, parameter_sets.P) else right
        return operation(left._[-1], other)
    if _constant(left) or isinstance(right, (int, float)):
        message = "Cannot compare a number with a parameter set"
        raise NotImplementedError(message)
    if len(left) != len(right):
        warn(
            f"Index mismatch: len(self) {len(left)} != len(other) {len(right)}"
        )
    return all(list(map(operation, left, right)))


def select(source, key):
    """Select by coordinate, preserving the leaf labels of expressions."""
    if isinstance(source.index, tuple) and len(source.index) == len(key):
        key = tuple(
            axis if getattr(axis, "_declaration", None) is request else request
            for axis, request in zip(source.index, key)
        )
        if key == source.index:
            return source
    result = source._new_selection(
        parameter_sets.P(sym=True, **source.args), key
    )
    result._implicit_coordinates = False
    result._ = []
    result.map = {}
    source._populate_selection(result, product(*key))
    if hasattr(source, "_flat_keys"):
        original = dict(zip(source.map, source._flat_keys))
        result._flat_keys = tuple(original.get(k) for k in result.map)
    offsets = {key: n for n, key in enumerate(source.map)}
    positions = tuple(offsets.get(k) for k in result.map)
    result._symbolic_expr = expression_for(source).select(
        _coordinates(source), _coordinates(result), positions=positions
    )
    return result


def _key_at(source, position):
    """Recover a selected element's original Cartesian coordinates."""
    if hasattr(source, "_flat_keys"):
        return source._flat_keys[position]
    offset = position % len(source)
    if isinstance(source.map, CartesianMap) and source.map.compact:
        key = []
        for axis in reversed(source.map.axes):
            offset, pos = divmod(offset, len(axis))
            key.append(axis[pos])
        return tuple(reversed(key))
    return next(key for n, key in enumerate(source.map) if n == offset)


def positional_selection(source, position):
    """Return a symbolic selection instead of exposing a detached number."""
    data = source._[position]
    if isinstance(position, slice):
        if isinstance(source.index, tuple) and len(source.index) == 1:
            return source(source.index[0][position])
        if len(data) == len(source) == 1:
            return source
        return _flat_slice(source, position, data)
    if _is_scalar(source):
        return source
    key = _key_at(source, position)
    labels = tuple(member.ltx for member in key) if key else ()
    expr = expression_for(source).select(
        _coordinates(source), labels, position=position
    )
    result = _result(source, None, [data], expr)
    result._selection_owner = source._owner_root
    return result


def _flat_slice(source, position, data):
    """Give a flattened multidimensional slice a single positional axis."""
    axis = I(size=len(data), dummy=True) if data else I()
    start, stop, step = position.indices(len(source))
    axis.name = f"({source.index_ltx})[{start}:{stop}:{step}]"
    result = parameter_sets.P(axis, sym=True)
    result._selection_owner = source._owner_root
    result._flat_keys = tuple(source.map)[position]
    result._ = data
    fill_map(result.map, data)
    result._symbolic_expr = expression_for(source).select(
        _coordinates(source),
        (axis.ltx,),
        positions=tuple(range(len(source))[position]),
    )
    return result
