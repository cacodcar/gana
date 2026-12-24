"""Abstract parameters retain their display and numerical dependencies."""

from __future__ import annotations

from itertools import product
from math import isfinite
from uuid import uuid4

from .. import _native
from ..backends.native import algebra
from ..indexing.coordinates import Positions
from ..indexing.selection import has_placeholders
from ..indexing.staging import CartesianMap, fill_map
from ..sets import parameter as parameter_sets
from ..sets.cases import PCase
from ..sets.index import I
from ..sets.operands import normalize_operand
from ..storage import parameters as storage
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


def input_id(value):
    """Pin a declaration identity across copies, edits, and serialization."""
    if "_input_id" not in vars(value):
        value._input_id = uuid4().int
    return value._input_id


def coefficient(value):
    """Capture a coefficient, retaining a snapshot for registered values."""
    if isinstance(value, parameter_sets.P):
        if value.sym:
            if "_calculation" in vars(value):
                return value._calculation
            return _native.Expression("input", (input_id(value), len(value)))
        native = storage.numeric_storage(value)
        value = native.handle if native else list(value._numeric_values)
    elif isinstance(value, list):
        value = list(map(float, value))
    else:
        value = float(value)
    return _native.Expression("values", value)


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
    """An abstract input supplies a domain and no assigned values."""
    if values is not None:
        message = "Use instantiate to supply values for a symbolic parameter"
        raise ValueError(message)
    parameter._input_id = uuid4().int
    if not parameter.index:
        parameter._implicit_coordinates = True
        parameter.map = {(): None}
    parameter._ = [None] * len(parameter.map)
    fill_map(parameter.map, parameter._)


def _unassigned(parameter):
    """Validate both compact buffers without forcing any axis members."""
    mapping = parameter.map
    return (
        isinstance(mapping, CartesianMap)
        and mapping.compact
        and all(v is None for v in parameter._)
        and all(v is None for v in mapping.staged_values())
    )


def validated_values(parameter, *, collect=True) -> dict:
    """Validate staged symbolic values without invoking native storage."""
    if len(parameter._) != len(parameter.map):
        message = "Parameter values length must match its coordinates"
        raise ValueError(message)
    if not collect and _unassigned(parameter):
        return {}
    result: dict = {}
    for (key, mapped), value in zip(parameter.map.items(), parameter._):
        checked = None if value is None else _real(value)
        if mapped != checked:
            message = "Parameter map and values disagree"
            raise ValueError(message)
        if checked is not None:
            message = "Symbolic values must be supplied through instantiate"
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
    return (
        value.case in _CONSTANT_CASES
        and vars(value).get("_implicit_coordinates", False)
        and len(value) == 1
    )


def _domain(left, right):
    """Broadcast constants and preserve the indexed operand's coordinates."""
    if not _is_scalar(left):
        return left
    if not _is_scalar(right):
        return right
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
    values = _native.symbolic_values(x, y, symbol)
    expr = E.binary(
        _OPERATIONS[symbol],
        _aligned_expression(a, domain),
        _aligned_expression(b, domain),
    )
    result = _result(left, domain, values, expr)
    result._calculation = _native.Expression(
        symbol, None, coefficient(a), coefficient(b)
    )
    _numeric_label(result, left)
    return result


def symbolic_unary(value, operation: Operation, *, numeric):
    """Apply one unary operation, retaining unknowns and all coordinates."""
    data = _native.symbolic_values(value._, value._, operation)
    result = _result(
        value, value, data, E.unary(operation, expression_for(value))
    )
    result._calculation = _native.Expression(
        operation, None, coefficient(value)
    )
    _numeric_label(result, value)
    return result


def _numeric_label(result, owner):
    """Retain numeric formatting metadata independently of arithmetic."""
    if "_bound_ltx" in vars(owner):
        text = owner._bound_ltx
    elif owner.sym:
        text = owner._ltx or ""
    else:
        result._bound_ltx = owner.ltx
        return
    result._bound_ltx = r"{\mathrm{" + text + "}}"


def require_values(parameter) -> None:
    """Disallow conversions or truth claims about unassigned parameters."""
    if any(value is None for value in parameter._):
        message = (
            "Unassigned symbolic parameters cannot be compared or converted "
            "numerically. Build a relation with V or F instead."
        )
        raise TypeError(message)


def _capture(value):
    """Keep numerical operands fixed while symbolic inputs await binding."""
    if isinstance(value, list):
        return value.copy()
    if isinstance(value, parameter_sets.P) and not value.sym:
        return algebra._parameter_snapshot(value)
    return value


def _selection_positions(source, result, key):
    """Resolve intact product axes without expanding the source coordinates."""
    if (
        isinstance(source.map, CartesianMap)
        and source.map.compact
        and not has_placeholders(key)
    ):
        selected, selector = Positions.create(source.map).product(key)
        result.map = CartesianMap(key)
        result._ = [None] * len(selected)
        _selection(result, source, selector)
        if any(leaf.rows for leaf in expression_for(source).nodes()):
            return tuple(selector.at(i) for i in range(len(selected)))
        return None
    result._ = []
    result.map = {}
    source._populate_selection(result, product(*key))
    offsets = {key: n for n, key in enumerate(source.map)}
    positions = tuple(offsets.get(k) for k in product(*key))
    _selection(result, source, positions)
    return positions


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
    positions = _selection_positions(source, result, key)
    if hasattr(source, "_flat_keys"):
        original = dict(zip(source.map, source._flat_keys))
        result._flat_keys = tuple(original.get(k) for k in result.map)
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
    _selection(result, source, [position % len(source)])
    result._selection_owner = source._owner_root
    return result


def _selection(result, source, positions):
    """Pin positions at selection time, including padded occurrences."""
    result._calculation = _native.Expression(
        "select", positions, coefficient(source)
    )


def _flat_slice(source, position, data):
    """Give a flattened multidimensional slice a single positional axis."""
    axis = I(size=len(data), dummy=True) if data else I()
    start, stop, step = position.indices(len(source))
    axis.name = f"({source.index_ltx})[{start}:{stop}:{step}]"
    result = parameter_sets.P(axis, sym=True)
    _selection(result, source, range(len(source))[position])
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
