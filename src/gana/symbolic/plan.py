"""Translate declarations to immutable Rust handles without binding values."""

from .. import _native
from ..backends.native import algebra
from ..indexing.broadcast import (
    indexed,
    project,
    shared_order,
    shared_projection,
)
from ..indexing.coordinates import GroupedPositions, Positions
from ..indexing.staging import CartesianMap
from ..sets.parameter import P
from ..sets.rows import _axis_position
from ..sets.theta import T
from .parameters import coefficient


def _operand(value, other):
    """Capture a batch and its Python owner identities at declaration time."""
    if isinstance(value, P) and value.sym:
        return coefficient(value), ()
    if "_formula" in vars(value):
        return value._formula, value._formula_owners
    if "_row_owner" in vars(value):
        source = value._row_owner
        batch = source._native_batch.take([value.pos])
        owners = source._native_owners
    elif "_member_owner" in vars(value):
        owner = value._member_owner
        table = owner.positions.take([value.pos]).handle
        batch, owners = _native.AffineRows.variables(table), (owner,)
    else:
        result = algebra._operand(value, other)
        if result is None:
            message = "Expected an affine operand with registered coordinates"
            raise ValueError(message)
        batch, owners, _, _ = result
    return _native.Expression("rows", batch), owners


def projection(left, right, layouts, operation):
    """Match the coordinate decision of the ordinary numerical operation."""
    if operation in ("mul", "div"):
        factor = left if operation == "mul" else right
        if not indexed(factor):
            return None, False
        target = operation == "mul"
        return project(factor, layouts[int(target)]), target
    if min(len(left), len(right)) <= 1:
        return None, False
    a, b = layouts
    reverse = shared_order(a[0], b[0], parameter_first=isinstance(left, P))
    if reverse is None:
        return None, False
    if reverse:
        return shared_projection(b, a), False
    return shared_projection(a, b), True


def _align(source, a, b):
    """Apply the captured sparse or Cartesian projection to an addend."""
    plan = source._relation_projection
    if plan is None:
        return a, b
    args = len(source), plan.digits
    if source._project_left:
        return _native.Expression("project", args, a), b
    return a, _native.Expression("project", args, b)


def _scale(source, a, b, owners_a, owners_b):
    """Use a signed equality when dividing an ordinary affine expression."""
    plan = source._relation_projection
    digits = plan.digits if plan else ()
    args = digits, vars(source).get("_relation_inequality", False), source.div
    if source.div:
        return _native.Expression("relation", args, a, b), owners_a
    return _native.Expression("relation", args, b, a), owners_b


def affine(source, operation):
    """Associate a declared operation with its captured coordinate mapping."""
    left, right = source.one, source.two
    a, owners_a = _operand(left, right)
    b, owners_b = _operand(right, left)
    plan = source._relation_projection
    if "_relation_inequality" in vars(source) or source.div:
        return _scale(source, a, b, owners_a, owners_b)
    if source.mul and plan is not None:
        return _native.Expression("indexed", plan.digits, b, a), owners_b
    a, b = _align(source, a, b)
    if isinstance(left, T):
        if source.add:
            a, b, owners_a, owners_b = b, a, owners_b, owners_a
        elif source.sub and not isinstance(right, T):
            operation = "rsub"
    owners, ls, rs = algebra._merge_owners(owners_a, owners_b)
    return _native.Expression(operation, (ls, rs), a, b), owners


def negative(source):
    """A unary minus preserves the owner slots of every term."""
    slots = list(range(len(source._formula_owners)))
    factor = _native.Expression("rows", _native.AffineRows.constants([-1]))
    return _native.Expression("mul", (slots, []), source._formula, factor)


def product_axes(keys):
    """Keep intact Cartesian groups compact until their labels are needed."""
    if isinstance(keys, Positions) and len(keys):
        return algebra._cartesian(keys)
    return None


def reduction(formula, layout, over, position, *, ordered):
    """Resolve actual groups once and keep the selector with the graph."""
    if over is None:
        if position is not None:
            message = "A reduction position requires an index"
            raise ValueError(message)
        return _native.Expression("total", None, formula), ((), ((),))
    axes, keys = layout
    axis = _axis_position(axes, over, position)
    after = axis + 1
    remaining = axes[:axis] + axes[after:]
    if isinstance(keys, CartesianMap) and keys.compact:
        keys = Positions.create(keys)
    if not isinstance(keys, Positions):
        keys = algebra.coordinate_positions(keys)
    product = algebra.reduction_product(keys, axis)
    if product is not None:
        shape, output = product
        node = _native.Expression("axis", (shape, axis), formula)
    else:
        ranks = algebra._retained_ranks(remaining, keys) if ordered else None
        node, handle = formula.grouped(keys.handle, axis, ranks)
        output = GroupedPositions.projected(keys, handle)
    return node, (remaining, output)
