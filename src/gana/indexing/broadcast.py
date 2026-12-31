"""Project output coordinates onto indexed multiplicative parameters."""

from bisect import bisect_right
from dataclasses import dataclass, field
from importlib import import_module

from ..sets.cases import ICase
from ..sets.index import I
from .coordinates import GroupedPositions, Positions, coordinate_positions
from .ordered import OrderedAtoms, OrderedAxis, axis_snapshot
from .selection import shifted_product
from .staging import Broadcast, CartesianMap

_AMBIGUOUS = "Ambiguous parameter index alignment"


@dataclass(frozen=True, slots=True)
class Projection:
    """Each digit of the output row contributes one parameter offset.

    A full Cartesian product needs only one table per matched axis. An
    irregular domain uses one table of actual row positions instead.
    """

    digits: tuple[tuple[int, tuple[int, ...]], ...]

    _handle: object = field(
        default=None, init=False, compare=False, repr=False
    )

    def __reduce__(self):
        """Serialize only numeric digits, as in pre-handle saved models."""
        return type(self), (self.digits,)

    def positions(self, count):
        """Project a collection using the affine kernel's source indices."""
        return import_module("gana._native").projection_rows(
            self.digits, count
        )

    def at(self, position):
        """Recover the local parameter position without expanding rows."""
        handle = getattr(self, "_handle", None)
        if handle is None:
            handle = import_module("gana._native").AxisProjection(self.digits)
            object.__setattr__(self, "_handle", handle)
        return handle.at(position)


def _root(axis):
    """A slice, including a reversed or nested slice, retains its origin."""
    while isinstance(axis.parent, I):
        axis = axis.parent
    if len(axis.parent) == 1:
        return axis.parent[0]
    return axis


def _match(index, axes):
    """Resolve each parameter dimension exactly once in parameter order."""
    if not isinstance(axes, tuple) or not all(isinstance(a, I) for a in axes):
        return None
    return import_module("gana._native").match_axes(
        _roles(index), _roles(axes)
    )


def _roles(axes):
    """Describe declared roles and their slice ancestry by identity."""
    return [(id(axis), id(_root(axis))) for axis in axes]


def indexed(parameter):
    """Literals, lists, singletons and union domains keep positional rules."""
    return (
        len(parameter) > 1
        and isinstance(parameter.index, tuple)
        and not isinstance(vars(parameter).get("_"), Broadcast)
        and all(
            isinstance(axis, I) and axis.case != ICase.DUMMY
            for axis in parameter.index
        )
    )


def _ordered_axis(atoms, tokens):
    """Recognize an intact ordered family without instantiating its members."""
    if tokens:
        family = atoms.families[bisect_right(atoms.ends, tokens[0])]
        start = atoms.offsets[family]
        if len(tokens) == family.size and tokens == list(
            range(start, start + family.size)
        ):
            return OrderedAxis(family)
    return tuple(atoms[token] for token in tokens)


def _cartesian(keys):
    """Read frozen membership rather than the mutable public axis lists."""
    # After copying, a full set of sparse groups can look rectangular.
    # Keep the declared order of the retained axis on the next reduction.
    if isinstance(keys, GroupedPositions):
        return None
    if isinstance(keys, Positions):
        if keys.ordered and len(keys) == keys._product_size:
            return keys.ordered
        atoms = keys.owner.atoms
        if not isinstance(atoms, OrderedAtoms):
            return keys.cartesian_axes()
        axes = keys.handle.cartesian_axes()
        if axes is not None:
            return tuple(_ordered_axis(atoms, axis) for axis in axes)
    if isinstance(keys, CartesianMap) and keys.compact:
        return keys.axes
    return None


def _label(atom):
    """Give an observed member the identity of its lazy counterpart."""
    origin = getattr(atom, "_ordered_origin", None)
    if origin is not None:
        family, n = origin[0](), origin[1]
        if family is not None and family.cache.get(n) is atom:
            return id(family), n
    return id(atom), 0


def _axis(axis):
    """Encode complete families as spans and supplied labels individually."""
    if isinstance(axis, OrderedAxis):
        return id(axis.family), len(axis), []
    return None, len(axis), list(map(_label, axis))


def _offsets(axis, output, stride):
    """Translate selected atoms to weighted positions in one numeric axis."""
    native = import_module("gana._native")
    return tuple(native.axis_offsets(_axis(axis), _axis(output), stride))


def _product(left, right, positions, identical):
    """Keep one offset table per matched dimension."""
    digits = import_module("gana._native").product_digits(
        list(map(_axis, left)), list(map(_axis, right)), positions, identical
    )
    if digits is None:
        return None
    return Projection(
        tuple((stride, tuple(table)) for stride, table in digits)
    )


def _dictionary(keys):
    """Share local token vocabularies without decoding coordinate rows."""
    atoms = keys.owner.atoms
    if isinstance(atoms, OrderedAtoms):
        return [(id(family), family.size, []) for family in atoms.families]
    return [_axis(atoms)]


def retained_ranks(keys, axis):
    """Map owner tokens to first occurrences on the retained axis."""
    return import_module("gana._native").retained_ranks(
        _dictionary(keys), _axis(axis_snapshot(axis))
    )


def _lookup(numeric, positions):
    """Intern a unique projected list of explicit source keys."""
    keep = [i for i, p in enumerate(positions) if p is not None]
    keys = tuple(tuple(key[i] for i in keep) for key in numeric)
    try:
        return Positions.create(keys)
    except IndexError as error:
        raise ValueError(_AMBIGUOUS) from error


def _irregular(numeric, output, positions):
    """Project actual occurrences using the two owner dictionaries."""
    if not isinstance(numeric, Positions):
        if None in positions:
            numeric = coordinate_positions(numeric)
        else:
            numeric = _lookup(numeric, positions)
    if not isinstance(output, Positions):
        output = coordinate_positions(output)
    offsets = output.handle.project(
        numeric.handle, _dictionary(numeric), _dictionary(output), positions
    )
    if offsets is None:
        return None
    return Projection(((1, tuple(offsets)),))


def shared_order(left, right, *, parameter_first):
    """Choose the operand to project, retaining positional slice semantics.

    Expand lower ranks as before. At equal rank, only reorder a permutation
    of the same declared axes. Keep the symbolic operand's row order, or
    the left operand's order when both are symbolic.
    """
    return import_module("gana._native").shared_order(
        list(map(id, left)), list(map(id, right)), parameter_first
    )


def shared_projection(small, large):
    """Align a source family only when each of its axes is shared."""
    index, numeric = small
    axes, output = large
    if len(index) > len(axes) or not all(isinstance(a, I) for a in index):
        return None
    positions = _match(index, axes)
    if not positions or None in positions:
        return None
    return _irregular(numeric, output, positions)


def project(parameter, layout, *, require_axes=False):
    """Match surviving symbolic axes and validate all coordinates eagerly."""
    axes, output = layout
    positions = _match(parameter.index, axes)
    if require_axes and (not positions or None in positions):
        message = "A bound parameter must share every axis with the decision"
        raise ValueError(message)
    if not positions or not len(output):
        return None
    return _project(parameter, axes, output, positions)


def _project(parameter, axes, output, positions):
    """Use Cartesian strides or the actual retained row coordinates."""
    storage = parameter.__dict__.get("_native_storage")
    numeric = storage.positions if storage else parameter.map
    shifted = shifted_product(parameter)
    if shifted is not None:
        numeric = CartesianMap(shifted)
    left = _cartesian(numeric)
    right = _cartesian(output)
    if left is not None and right is not None:
        return _product(left, right, positions, parameter.index == axes)
    return _irregular(numeric, output, positions)


def _single_axis(index):
    """Return the sole declared axis of an ordinary product, if any."""
    if (
        isinstance(index, tuple)
        and len(index) == 1
        and isinstance(index[0], I)
    ):
        return index[0]
    return None


def subtotal_bound(layout, bound):
    """Match named limits to the retained keys of a one-axis subtotal."""
    axes, keys = layout
    axis, other = _single_axis(axes), _single_axis(bound.index)
    if axis is None or other is None or not _match((other,), (axis,)):
        return bound
    storage = bound.__dict__.get("_native_storage")
    coordinates = storage.positions if storage else bound.map
    message = "Bound coverage must match the retained subtotal coordinates"
    if len(coordinates) != len(keys):
        raise ValueError(message)
    try:
        plan = _irregular(coordinates, keys, [0])
    except ValueError as error:
        raise ValueError(message) from error
    if plan is None:
        return bound
    members = [key[0] for key in keys]
    ordered = I(*members, mutable=axis.mutable, tag=axis.tag)
    ordered._, ordered.parent, ordered.ordered = members, axis, axis.ordered
    return bound(ordered)
