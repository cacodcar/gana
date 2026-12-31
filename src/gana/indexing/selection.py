"""Lazy compatibility containers for skipped, missing or repeated coordinates.

Regular native selections use the native storage facades. These exceptional
selections preserve Python's distinct list/map semantics, including independent
container edits, without allocating a scalar member per requested coordinate.
"""

from collections.abc import MutableMapping, MutableSequence, Sequence
from functools import cached_property
from itertools import islice, product
from math import prod

from ..sets.index import I, _shifted_member, _shifted_members
from ..utils._display import MappingPreview, SequencePreview


def axes_snapshot(axes):
    """
    Freeze membership once per axis; subsequent index edits cannot change
    it.
    """
    return tuple(tuple(axis) for axis in axes)


def has_placeholders(axes):
    """
    Detect skipped or repeated axis entries without expanding their
    product. A missing entry is identified by identity: symbolic equality
    may construct constraints instead of returning a Boolean.
    """
    return any(
        any(atom is None for atom in axis) or len(set(axis)) != len(axis)
        for axis in axes
    )


def valid_axes(axes, kind):
    """P/T skip None coordinates, whereas V attempts every requested tuple."""
    if kind == "v":
        return axes
    return tuple(
        tuple(atom for atom in axis if atom is not None) for axis in axes
    )


def output_axis(axis):
    """A shifted lookup still produces one row per original position."""
    while isinstance(axis, I) and hasattr(axis, "_output_members"):
        axis = axis.parent
    return axis


def output_axes(index, members=None):
    """Replace shifted lookup axes with their captured output positions."""
    if members is None:
        members = index
    return tuple(
        getattr(axis, "_output_members", values)
        for axis, values in zip(index, members, strict=True)
    )


def has_shift(axes):
    """Identify a selection whose source and output coordinates can differ."""
    return any(hasattr(axis, "_output_members") for axis in axes)


def shifted_product(source):
    """Recover a shifted output even when slicing trimmed all placeholders."""
    storage = source.__dict__.get("_symbol_storage") or source.__dict__.get(
        "_native_storage"
    )
    if storage is None or not has_shift(source.index):
        return None
    members = storage.positions.cartesian_axes()
    if members is None:
        # A selection from a sparse owner can still request a full product.
        members = axes_snapshot(source.index)
    return output_axes(source.index, members)


class ProductKeys:
    """Positional coordinate sequence, including duplicate occurrences."""

    def __init__(self, axes):
        """Capture one immutable sequence per axis, never the full product."""
        self.axes = axes
        self.size = prod(map(len, axes))

    def __len__(self):
        """Count positions without decoding any coordinates."""
        return self.size

    def __iter__(self):
        """Stream coordinates in row-major order."""
        return product(*self.axes)

    def __getitem__(self, position):
        """
        Decode a list position in row-major order using only axis lengths.
        """
        position = range(self.size)[position]
        result = []
        for axis in reversed(self.axes):
            position, offset = divmod(position, len(axis))
            result.append(axis[offset])
        return tuple(reversed(result))


def padded_selection(source):
    """Share a captured window only while both editable facades are intact."""
    values, mapping = source._, source.map
    if not isinstance(values, SelectionValues) or values.data is not None:
        return None
    if not isinstance(mapping, SelectionMap) or mapping.data is not None:
        return None
    window = values.selection
    if window is mapping.selection and window.skipped and window.kind == "v":
        return window
    return None


def selected_keys(operand):
    """Find frozen selection axes through a variable's compatibility copies."""
    while operand.__dict__.get("copyof") is not None:
        operand = operand.copyof
    if isinstance(operand._, SelectionValues):
        selection = operand._.selection
        if not hasattr(selection, "output"):
            selection.restore_layout(operand.index)
        return selection
    return None


class ShiftedAxis(Sequence):
    """Resolve individual display keys without expanding a numerical window."""

    def __init__(self, axis, offset):
        self.axis, self.offset = axis, offset

    def __len__(self):
        return len(self.axis)

    def __eq__(self, other):
        """Compare frozen keys with eager parameter selections."""
        if isinstance(other, ShiftedAxis):
            if (
                self.axis.family is other.axis.family
                and self.offset == other.offset
            ):
                return True
            other = tuple(other)
        return tuple(self) == other

    def __getitem__(self, position):
        if isinstance(position, slice):
            return tuple(_shifted_members(self.axis, self.offset, position))
        return _shifted_member(self.axis, self.offset, position)


class Selection:
    """
    A fixed product domain over a retained source mapping, including gaps.
    """

    offsets: tuple | None = None

    @cached_property
    def unique(self):
        """Collapse duplicates only for explicit mapping inspection."""
        return tuple(tuple(dict.fromkeys(axis)) for axis in self.axes)

    @cached_property
    def membership(self):
        """Build membership sets on first mapping access."""
        return tuple(frozenset(axis) for axis in self.unique)

    @cached_property
    def valid(self):
        """Retain variable gaps and exclude absent data keys."""
        return valid_axes(self.unique, self.kind)

    def __init__(self, source, axes, kind, offsets=None):
        """Retain axes and source ownership; scalar reads remain deferred."""
        self.source, self.axes, self.kind = source, axes, kind
        self.offsets = offsets
        self.positions = ProductKeys(axes)
        self.output = self.positions
        self.size = len(self.positions)
        if offsets is not None:
            self.skipped = True
            return
        # Skip only the actual placeholder, without invoking symbolic equality.
        self.skipped = self.size > 0 and any(
            atom is None for axis in axes for atom in axis
        )

    def __getstate__(self):
        """Rebuild the native selector from captured axes after restoration."""
        state = vars(self).copy()
        state.pop("member_window", None)
        return state

    @cached_property
    def member_window(self):
        """Use the original owner view for sparse and repeated occurrences."""
        if self.offsets is not None or self.kind == "p":
            return None
        storage = getattr(self.source, "storage", None)
        if storage is None:
            return None
        positions = storage.positions
        return positions.handle.selection_window(self.tokens(positions))

    def tokens(self, positions):
        """Encode actual members separately from boundary placeholders."""
        tokens = positions.owner.tokens
        return [
            [
                None if atom is None else tokens.get(atom, len(tokens))
                for atom in axis
            ]
            for axis in self.axes
        ]

    def at(self, position):
        """Read one member without rebuilding its coordinate in Python."""
        if self.member_window is None:
            return self.value(self.key(position))
        local = self.member_window.at(range(self.size)[position])
        return None if local is None else self.source.storage.member(local)

    def __setstate__(self, state):
        """Rebuild source positions when loading a pre-layout selection."""
        self.__dict__.update(state)
        if not hasattr(self, "positions"):
            self.positions = ProductKeys(self.axes)

    def restore_layout(self, index):
        """Recover old shifted axes after the entire model has loaded."""
        axes = []
        for axis, members in zip(index, self.axes, strict=True):
            if (
                self.kind == "v"
                and isinstance(axis, I)
                and isinstance(axis.parent, I)
                and axis.slice is None
                and any(member is None for member in members)
            ):
                axes.append(tuple(axis.parent))
            else:
                axes.append(members)
        self.output = ProductKeys(tuple(axes))

    def key(self, position):
        """Return the source key, including any boundary placeholders."""
        return self.positions[position]

    def value(self, key):
        """
        Read captured values or shared symbols with the historical gap
        policy.
        """
        if self.kind != "v" and any(atom is None for atom in key):
            return None
        if self.kind == "v":
            return self.source.get(key)
        return self.source[key]

    def keys(self):
        """
        Yield unique map keys in insertion order, collapsing P's skipped
        key.
        """
        seen_skip = False
        for key in product(*self.unique):
            skipped = any(atom is None for atom in key)
            if self.kind == "v" or not skipped:
                yield key
            elif self.kind == "p" and not seen_skip:
                seen_skip = True
                yield None

    def map_size(self):
        """Count unique keys without traversing the Cartesian product."""
        size = prod(map(len, self.valid))
        return size + int(self.kind == "p" and self.skipped)

    def mapped_value(self, key):
        """
        Preserve tuple-key validation and each element's missing-key
        policy.
        """
        self.validate_key(key)
        if key is None and self.kind == "p" and self.skipped:
            return None
        return self.value(key)

    def validate_key(self, key):
        """
        Check mapping membership without creating a symbolic scalar
        wrapper.
        """
        if key is None and self.kind == "p" and self.skipped:
            return
        if not self._contains_tuple(key):
            raise KeyError(key)
        if self.kind != "v" and any(atom is None for atom in key):
            raise KeyError(key)

    def _contains_tuple(self, key):
        """Check tuple arity and each axis without touching scalar records."""
        if not isinstance(key, tuple):
            hash(key)
            return False
        return len(key) == len(self.membership) and all(
            atom in axis for atom, axis in zip(key, self.membership)
        )


class SelectionValues(SequencePreview, MutableSequence):
    """
    Defer the legacy list, materializing it only for explicit container
    edits.
    """

    def __init__(self, selection):
        """
        Share immutable membership while retaining independent list edits.
        """
        self.selection, self.data = selection, None

    def __len__(self):
        """Count list slots, including repeated coordinates and gaps."""
        return self.selection.size if self.data is None else len(self.data)

    def __getitem__(self, position):
        """
        Scalar reads are lazy; explicit slices return ordinary detached
        lists.
        """
        if self.data is not None:
            return self.data[position]
        if isinstance(position, slice):
            return [self[n] for n in range(len(self))[position]]
        return self.selection.at(position)

    def __iter__(self):
        """Stream Cartesian order without decoding each ordinal position.

        If a local edit materializes the list during traversal, resume at the
        same ordinal in that list. This preserves list-iterator behavior for
        insertions, deletion, replacement and extension between reads.
        """
        position = 0
        selection = self.selection
        if selection.member_window is None:
            values = map(selection.value, product(*selection.axes))
        else:
            values = map(selection.at, range(selection.size))
        while self.data is None and position < selection.size:
            yield next(values)
            position += 1
        if self.data is not None:
            yield from islice(self.data, position, None)

    def _materialize(self):
        """
        Copy on first structural edit, matching the legacy permissive list.
        """
        if self.data is None:
            self.data = list(self)
        return self.data

    def __setitem__(self, position, value):
        """Keep raw list edits independent of the selection's map."""
        self._materialize()[position] = value

    def __delitem__(self, position):
        """Preserve legacy list deletion without changing the native owner."""
        del self._materialize()[position]

    def insert(self, position, value):
        """
        Preserve legacy local insertion without changing native membership.
        """
        self._materialize().insert(position, value)

    def copy(self):
        """Materialize a detached ordinary list on explicit request."""
        return list(self)

    def __eq__(self, other):
        """
        Retain list equality, including shared symbolic identity shortcuts.
        """
        return list(self) == (
            list(other) if isinstance(other, SelectionValues) else other
        )


class SelectionMap(MappingPreview, MutableMapping):
    """
    Defer the legacy dict and preserve its separate mutable-container
    policy.
    """

    def __init__(self, selection):
        """
        Share fixed membership while retaining independent dictionary
        edits.
        """
        self.selection, self.data = selection, None

    def __len__(self):
        """Count unique mapped keys, excluding T gaps and collapsing P gaps."""
        return (
            self.selection.map_size() if self.data is None else len(self.data)
        )

    def __iter__(self):
        """Traverse captured key order without creating symbolic members."""
        return self.selection.keys() if self.data is None else iter(self.data)

    def __getitem__(self, key):
        """
        Read one entry from the lazy mapping or its explicitly edited copy.
        """
        if self.data is not None:
            return self.data[key]
        return self.selection.mapped_value(key)

    def __contains__(self, key):
        """Membership checks never instantiate previously unseen symbols."""
        if self.data is not None:
            return key in self.data
        try:
            self.selection.validate_key(key)
        except KeyError:
            return False
        return True

    def freeze(self):
        """
        Capture map contents while sharing immutable unedited selection
        state.
        """
        return (
            SelectionMap(self.selection)
            if self.data is None
            else self.data.copy()
        )

    def _materialize(self):
        """Retain ordinary dict behavior after the first explicit map edit."""
        if self.data is None:
            self.data = dict(self.items())
        return self.data

    def __setitem__(self, key, value):
        """Keep legacy local dictionary writes independent of the list."""
        self._materialize()[key] = value

    def __delitem__(self, key):
        """Keep legacy local dictionary deletions independent of the list."""
        del self._materialize()[key]

    def copy(self):
        """Materialize an explicitly requested detached dictionary."""
        return dict(self.items())


def install(target, source, axes, kind, offsets=None):
    """Attach gap-aware facades without constructing per-coordinate objects."""
    selection = Selection(source, axes, kind, offsets)
    if kind == "v":
        # Source keys contain None at the boundary. Keep the output day
        # separately so two missing neighbors cannot coalesce in a sum.
        selection.output = ProductKeys(output_axes(target.index, axes))
    target._ = SelectionValues(selection)
    target.map = SelectionMap(selection)


def reselect(source, target, axes, kind):
    """
    Keep nested exceptional selections lazy and capture prior local edits.
    """
    mapping = source.map
    if not isinstance(mapping, SelectionMap):
        return False
    axes = axes_snapshot(axes)
    if kind != "v":
        _validate_axes(mapping, valid_axes(axes, kind))
    install(target, mapping.freeze(), axes, kind)
    return True


def _validate_axes(mapping, axes):
    """
    Validate rectangular membership by axis; replay only failures or edits.
    """
    if any(not axis for axis in axes):
        return
    membership = mapping.selection.membership
    if mapping.data is None and len(axes) == len(membership):
        if all(
            set(axis).issubset(allowed)
            for axis, allowed in zip(axes, membership)
        ):
            return
    for key in product(*axes):
        if key not in mapping:
            raise KeyError(key)
