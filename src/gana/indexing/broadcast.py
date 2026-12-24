"""Project output coordinates onto indexed multiplicative parameters."""

from bisect import bisect_right
from dataclasses import dataclass
from itertools import product, repeat
from math import prod

from ..sets.cases import ICase
from ..sets.index import I
from .coordinates import GroupedPositions, Positions
from .ordered import OrderedAtoms, OrderedAxis
from .staging import Broadcast, CartesianMap

_AMBIGUOUS = "Ambiguous parameter index alignment"
_MISSING = "Parameter is missing a required expression index"


@dataclass(frozen=True, slots=True)
class Projection:
    """Each digit of the output row contributes one parameter offset.

    A full Cartesian product needs only one table per matched axis. An
    irregular domain uses one table of actual row positions instead.
    """

    digits: tuple[tuple[int, tuple[int, ...]], ...]

    def at(self, position):
        """Recover the local parameter position without expanding rows."""
        return sum(
            offsets[position // stride % len(offsets)]
            for stride, offsets in self.digits
        )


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
    if index == axes:
        # Identical products already identify repeated axes by position.
        return list(range(len(index)))
    roots = tuple(map(_root, axes))
    matches = [
        [n for n, root in enumerate(roots) if root is _root(axis)]
        for axis in index
    ]
    return _positions(matches)


def _positions(matches):
    """A matched axis must identify one distinct output slot."""
    if not any(matches):
        return None
    if any(len(m) > 1 for m in matches):
        raise ValueError(_AMBIGUOUS)
    positions = [m[0] for m in matches if m]
    if len(set(positions)) != len(positions):
        raise ValueError(_AMBIGUOUS)
    return [m[0] if m else None for m in matches]


def _resolved(positions, numeric, axes):
    """Unmatched singleton dimensions contribute a constant digit."""
    for n, position in enumerate(positions):
        if position is not None:
            continue
        width = (
            len(axes[n])
            if axes is not None
            else len({key[n] for key in numeric})
        )
        if width > 1:
            # Preserve positionally interchangeable dimensions such as rows
            # and arcs, while rejecting any permutation of a partial match.
            if any(p not in (i, None) for i, p in enumerate(positions)):
                raise ValueError(_AMBIGUOUS)
            return False
    return True


def _expanded(keys, axes, count):
    """Stream coordinate rows in the order of positional expansion."""
    rows = keys if axes is None else product(*axes)
    return (key for row in rows for key in repeat(row, count // len(keys)))


def _check_partial(positions, numeric, output, left, right):
    """Positional replacement must leave every shared coordinate intact."""
    shared = [n for n, pos in enumerate(positions) if pos is not None]
    if left is not None and right is not None:
        for n in shared:
            if not _same(left[n], right[n]) or prod(
                map(len, left[:n])
            ) != prod(map(len, right[:n])):
                raise ValueError(_AMBIGUOUS)
        return
    _check_rows(shared, numeric, output, left, right)


def _check_rows(shared, numeric, output, left, right):
    """Compare actual row sequences when either layout is sparse."""
    size = max(len(numeric), len(output))
    pairs = zip(_expanded(numeric, left, size), _expanded(output, right, size))
    if any(a[n] is not b[n] for a, b in pairs for n in shared):
        raise ValueError(_AMBIGUOUS)


def indexed(parameter):
    """Literals, lists, singletons and union domains keep positional rules."""
    return (
        len(parameter) > 1
        and isinstance(parameter.index, tuple)
        and not isinstance(parameter._, Broadcast)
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
        atoms = keys.owner.atoms
        if not isinstance(atoms, OrderedAtoms):
            return keys.cartesian_axes()
        axes = keys.handle.cartesian_axes()
        if axes is not None:
            return tuple(_ordered_axis(atoms, axis) for axis in axes)
    if isinstance(keys, CartesianMap) and keys.compact:
        return keys.axes
    return None


def _same(left, right):
    """Ordered axis snapshots from the same family share every coordinate."""
    if isinstance(left, OrderedAxis) and isinstance(right, OrderedAxis):
        return left.family is right.family
    return len(left) == len(right) and all(a is b for a, b in zip(left, right))


def _same_product(left, right):
    """Compare captured coordinates in their original axis order."""
    return all(_same(a, b) for a, b in zip(left, right, strict=True))


def _offsets(axis, output, stride):
    """Translate selected atoms to weighted positions in one numeric axis."""
    if _same(axis, output):
        return tuple(range(0, len(axis) * stride, stride))
    lookup = {atom: n * stride for n, atom in enumerate(axis)}
    if len(lookup) != len(axis):
        raise ValueError(_AMBIGUOUS)
    return tuple(lookup[atom] for atom in output)


def _digits(numeric, output, positions):
    """The last axis of each Cartesian domain varies fastest."""
    digits = []
    for n, position in enumerate(positions):
        if position is None:
            continue
        start, after = position + 1, n + 1
        stride = prod(map(len, output[start:]))
        weight = prod(map(len, numeric[after:]))
        offsets = _offsets(numeric[n], output[position], weight)
        digits.append((stride, offsets))
    return tuple(digits)


def _identity(offsets, size):
    """An unchanged row order can reuse ordinary scalar distribution."""
    return len(offsets) == size and all(
        n == value for n, value in enumerate(offsets)
    )


def _lookup(numeric, positions):
    """Require unique keys after dropping unmatched singleton axes."""
    keep = [i for i, p in enumerate(positions) if p is not None]
    lookup = {tuple(key[i] for i in keep): n for n, key in enumerate(numeric)}
    if len(lookup) != len(numeric):
        raise ValueError(_AMBIGUOUS)
    return lookup


def sparse_offsets(numeric, output, positions):
    """Resolve sparse broadcasts with a single pass over the native table."""
    keep = [i for i, p in enumerate(positions) if p is not None]
    selected = [i for i in positions if i is not None]
    tokens = output.owner.tokens
    missing = len(tokens)
    encoded = [
        [tokens.get(key[i], missing + j) for i in keep]
        for j, key in enumerate(numeric)
    ]
    try:
        return output.handle.project(selected, encoded)
    except IndexError as error:
        raise ValueError(_MISSING) from error


def _irregular(numeric, output, positions):
    """Preserve encounter order, repeated occurrences and sparse membership."""
    if isinstance(output, Positions):
        offsets = tuple(sparse_offsets(numeric, output, positions))
    else:
        lookup = _lookup(numeric, positions)
        selected = [i for i in positions if i is not None]
        offsets = tuple(
            lookup[tuple(key[i] for i in selected)] for key in output
        )
    if _identity(offsets, len(numeric)):
        return None
    return Projection(((1, offsets),))


def shared_projection(small, large):
    """Align a lower-rank family only when each of its axes is shared."""
    index, numeric = small
    axes, output = large
    if len(index) >= len(axes) or not all(isinstance(a, I) for a in index):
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
    left = _cartesian(numeric)
    right = _cartesian(output)
    if not _resolved(positions, numeric, left):
        _check_partial(positions, numeric, output, left, right)
        return None
    same_axes = parameter.index == axes
    try:
        if left is not None and right is not None:
            if same_axes and _same_product(left, right):
                return None
            return Projection(_digits(left, right, positions))
        return _irregular(numeric, output, positions)
    except KeyError as error:
        raise ValueError(_MISSING) from error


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
    if axis is None or other is None or _root(axis) is not _root(other):
        return bound
    coordinates = tuple(bound.map)
    keys = tuple(keys)
    if coordinates == keys:
        return bound
    if len(coordinates) != len(keys) or set(coordinates) != set(keys):
        message = "Bound coverage must match the retained subtotal coordinates"
        raise ValueError(message)
    members = [key[0] for key in keys]
    ordered = I(*members, mutable=axis.mutable, tag=axis.tag)
    ordered._, ordered.parent, ordered.ordered = members, axis, axis.ordered
    return bound(ordered)
