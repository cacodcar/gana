"""
Lazy symbolic facades and registries over native coordinate/member owners.
"""

from __future__ import annotations

import operator
from bisect import bisect_right
from collections.abc import (
    ItemsView,
    MutableMapping,
    MutableSequence,
    Sequence,
)
from importlib import import_module
from typing import TYPE_CHECKING, Any
from weakref import WeakValueDictionary

from ..indexing import selection
from ..indexing.coordinates import (
    Positions,
    decode_bounds,
    encode_bounds_batch,
)
from ..indexing.ordered import OrderedAxis, OrderedMembers
from ..sets.index import I
from ..sets.readonly import READ_ONLY, Values
from ..utils._display import MappingPreview, SequencePreview

if TYPE_CHECKING:
    from ..sets.theta import T
    from ..sets.variable import V

STRUCTURAL = (
    "Native symbolic members cannot be replaced or reordered; "
    "use mutable program reassignment to grow the owner"
)


def guard_domain(element: Any, name: str) -> None:
    """Keep registered membership, domain flags and bounds authoritative."""
    state = vars(element)
    if "_symbol_storage" in state or "_member_owner" in state:
        if name in {"_", "map"}:
            raise TypeError(STRUCTURAL)
        if name == "n" and state.get("n") is not None:
            raise TypeError(READ_ONLY)
        if name in {"nn", "itg", "bnr", "enabled", "P", "A"} or (
            name in {"lb", "ub"} and "_symbol_storage" in state
        ):
            raise TypeError(READ_ONLY)


def guard_attribute(element: Any, name: str, value: Any) -> None:
    """Protect registered native facades while allowing declaration edits."""
    guard_domain(element, name)
    object.__setattr__(element, name, value)


def guard_delete(element: Any, name: str) -> None:
    """Prevent deletion of fields required by registration and export."""
    if name in {"lb", "ub", "n"} and "_member_owner" in vars(element):
        raise TypeError(READ_ONLY)
    guard_domain(element, name)
    object.__delattr__(element, name)


class SymbolStorage:
    """
    Keep native membership authoritative and cache only live scalar wrappers.
    """

    def __init__(self, root, positions, owner=None):
        """
        Selections share their root's wrapper lookup and mutable member state.
        """
        self.root, self.positions = root, positions
        self.owner = self if owner is None else owner
        if owner is None:
            self.cache: WeakValueDictionary[int, V | T] = WeakValueDictionary()
            self.states = {}
            self.template_starts = [0]
            self.templates = [root._member_template()]

    def install(self, element):
        """
        Attach synchronized read facades without enumerating scalar members.
        """
        if "P" in vars(element):
            vars(element)["P"] = Values(element.P)
        object.__setattr__(element, "_symbol_storage", self)
        object.__setattr__(element, "_", SymbolValues(self))
        object.__setattr__(element, "map", SymbolMap(self))

    def member(self, position):
        """
        Reuse a live wrapper by stable owner ID, creating it only on demand.
        """
        owner = self.owner
        member_id = self.positions.handle.id(position)
        member = owner.cache.get(member_id)
        if member is None:
            # Defer concrete V/T subclasses until module imports finish.
            factory = import_module(
                ".members",
                __package__,
            ).make_member
            member = factory(owner, member_id)
            owner.cache[member_id] = member
        return member

    def select(self, element, axes=None, *, allow_missing=False):
        """
        Pin membership while retaining shared symbolic records and scalar
        identity. Return False for permitted gaps so the caller can attach
        lazy placeholder containers without replaying Python lookups.
        """
        if axes is None:
            positions = self.positions.freeze()
        else:
            selected = self.positions.product(
                axes,
                allow_missing=allow_missing,
            )
            if selected is None:
                return False
            positions = selected[0]
        SymbolStorage(self.root, positions, self.owner).install(element)
        return True

    def grow(self, incoming, start, bounds, validate):
        """Stage coordinates and convert only newly accepted endpoints."""
        owner = self.positions.owner
        keys = incoming.map
        if isinstance(keys, dict) and None in keys:
            # A padded map has one None key. Drop the matching bound too.
            keys = list(keys)
            gap = next(i for i, key in enumerate(keys) if key is None)
            keys.pop(gap)
            if bounds is not None:
                bounds = list(bounds)
                bounds.pop(gap)
        plan, atoms, tokens = owner.additions(keys)
        if not plan:
            return 0
        pairs = [None] * len(plan)
        if bounds is not None:
            pairs = encode_bounds_batch([bounds[i] for i in plan.positions])
        index = self.root._merged_index(incoming)
        starts = [*self.template_starts, len(self.positions)]
        templates = [*self.templates, self.root._member_template()]
        validate()
        owner.handle.append(plan, list(range(start, start + len(plan))), pairs)
        owner.atoms, owner.tokens = atoms, tokens
        self.template_starts, self.templates = starts, templates
        self.root.index = index
        return len(plan)

    def template(self, member_id):
        """
        Resolve metadata captured when this member's registration span was
        accepted.
        """
        return self.templates[
            bisect_right(self.template_starts, member_id) - 1
        ]

    def bounds(self):
        """
        Read validated theta intervals without instantiating scalar wrappers.
        """
        return [
            decode_bounds(pair) for pair in self.positions.handle.all_bounds()
        ]

    def __getstate__(self):
        """
        Retain live identities in the serialized graph without serializing
        weakrefs.
        """
        if self.owner is self and self.states:
            self._finish_expression_rows()
        self._finish_constraint_rows()
        state = {
            key: value
            for key, value in self.__dict__.items()
            if key != "cache"
        }
        state["live_members"] = dict(self.cache) if self.owner is self else {}
        return state

    def _finish_expression_rows(self):
        """Replay inspected operands before copying the member dictionary.

        A partially read subtotal can occur inside a constraint or objective.
        Restoring its other rows during serialization adds member states.
        """
        native = import_module("gana.backends.native.algebra").NativeRows
        pending = [
            c.function for c in self.__dict__.get("constraint_links", ())
        ]
        pending.extend(
            obj.function for obj, _ in self.__dict__.get("objective_links", ())
        )
        seen = set()
        while pending:
            source = pending.pop()
            if not isinstance(source, native) or id(source) in seen:
                continue
            seen.add(id(source))
            if vars(source).get("_native_rows"):
                source._materialize()
            pending.extend(source._native_recipe[1:])

    def _finish_constraint_rows(self):
        """Complete exposed memberships before copying their mutable states.

        A later constraint serialization must not append links after this
        owner's dictionaries have already been copied into the new graph.
        """
        for constraint in tuple(self.__dict__.get("constraint_links", ())):
            if constraint.__dict__.get(
                "_native_rows",
            ) or constraint.__dict__.get(
                "_native_linked_members",
            ):
                constraint._materialize()

    def __setstate__(self, state):
        """Restore lookup machinery without retaining dead wrapper objects."""
        members = state.pop("live_members")
        self.__dict__.update(state)
        self.cache = WeakValueDictionary(members)


class SymbolValues(SequencePreview, MutableSequence):
    """
    Lazy list-compatible reads; structural writes cannot corrupt native IDs.
    """

    def __init__(self, storage):
        """
        Keep membership and its owner alive for the facade's entire lifetime.
        """
        self.storage = storage

    def __len__(self):
        """Count native members without constructing wrappers."""
        return len(self.storage.positions)

    def __getitem__(self, position):
        """
        Slices explicitly materialize detached lists; scalar access is lazy.
        """
        if isinstance(position, slice):
            return [self.storage.member(n) for n in range(len(self))[position]]
        return self.storage.member(range(len(self))[operator.index(position)])

    def __iter__(self):
        """Traverse members in native insertion order."""
        return (self.storage.member(n) for n in range(len(self)))

    def solution_list(self, number):
        """Read the same X entries as scalar iteration, including overrides."""
        owner = self.storage.owner
        table = self.storage.positions.handle
        algebra = import_module("..backends.native.algebra", __package__)
        replay = algebra.SOLUTION_REPLAY.get()
        if replay is not None:
            index, values = replay
            return (
                table.solution_list(values, {}, number)
                if index == number
                else []
            )
        values = vars(owner).get("solution_values", {}).get(number, ())
        return table.solution_list(values, owner.states, number)

    def copy(self):
        """Return an ordinary detached list of shared symbolic members."""
        return list(self)

    def __eq__(self, other):
        """
        Preserve list comparison, including its shared-object identity
        shortcut.
        """
        return list(self) == (
            list(other) if isinstance(other, SymbolValues) else other
        )

    def __setitem__(self, _position, _value):
        """Reject raw member replacement before any owner state changes."""
        raise TypeError(STRUCTURAL)

    def __delitem__(self, _position):
        """Reject raw deletion before any owner state changes."""
        raise TypeError(STRUCTURAL)

    def insert(self, _position, _value):
        """Raw growth must use the program's validated mutation operation."""
        raise TypeError(STRUCTURAL)

    def reverse(self):
        """Reordering would change coordinate-aligned membership."""
        raise TypeError(STRUCTURAL)


class SymbolItems(ItemsView):
    """A retained items view sees future root growth when iteration begins."""

    _mapping: SymbolMap

    def __iter__(self):
        """
        Traverse keys and members together without repeated coordinate lookups.
        """
        return zip(self._mapping, self._mapping.values())


class SymbolMap(MappingPreview, MutableMapping):
    """Ordered coordinate lookup over the same owner as the sequence facade."""

    def __init__(self, storage):
        """Retain the common symbolic owner and membership selector."""
        self.storage = storage

    def __len__(self):
        """Count membership without creating keys or scalar wrappers."""
        return len(self.storage.positions)

    def __iter__(self):
        """Decode coordinates in stable owner order."""
        return iter(self.storage.positions)

    def __getitem__(self, key):
        """Resolve a coordinate and reuse its live scalar wrapper."""
        return self.storage.member(self.storage.positions[key])

    def __contains__(self, key):
        """Membership must never instantiate an otherwise unused scalar."""
        return key in self.storage.positions

    def values(self):
        """
        Traverse directly instead of repeatedly hashing decoded coordinates.
        """
        return SymbolValues(self.storage)

    def items(self):
        """
        Pair ordered coordinates and members without redundant native lookup.
        """
        return SymbolItems(self)

    def copy(self):
        """Materialize an explicitly requested detached dictionary."""
        return dict(self.items())

    def __setitem__(self, _key, _value):
        """Reject raw member replacement before any owner state changes."""
        raise TypeError(STRUCTURAL)

    def __delitem__(self, _key):
        """Reject raw deletion before any owner state changes."""
        raise TypeError(STRUCTURAL)


def theta_domain(symbols):
    """Capture exact registered intervals in global column order."""
    if not isinstance(symbols, SymbolRegistry):
        return [(t.lb, t.ub) for t in symbols]
    spans = []
    previous = 0
    for root, start, end in symbols.records():
        storage = vars(root).get("_symbol_storage")
        if storage is None:
            return [(t.lb, t.ub) for t in symbols]
        spans.append((storage.positions.handle, start, end - previous))
        previous = end
    return import_module("gana._native").ThetaDomain(spans)


class SymbolRegistry(Sequence):
    """A sequence of live members over a native registration order."""

    __slots__ = ("_native",)

    def __init__(self):
        """Keep the roots and their spans together in one native handle."""
        self._native = import_module("gana._native").MemberRegistry()

    def add(self, root, start=0, *, count=None):
        """Append an accepted owner suffix without visiting its members."""
        size = len(root) - start if count is None else count
        self._native.append(root, start, size)

    def records(self):
        """Return detached (root, local start, global stop) records."""
        return self._native.records()

    @property
    def spans(self):
        """Return the historical owner/start pairs for inspection."""
        return [(root, start) for root, start, _ in self.records()]

    @property
    def ends(self):
        """Return the exclusive global span ends for inspection."""
        return [end for _, _, end in self.records()]

    def __getstate__(self):
        """Retain the historical portable format without process-local IDs."""
        layout = self.records()
        return {
            "spans": [(root, start) for root, start, _ in layout],
            "ends": [end for _, _, end in layout],
        }

    def __setstate__(self, state):
        """Rebuild slots by identity, even before cyclic roots are restored."""
        table = import_module("gana._native").MemberRegistry()
        previous = 0
        for (owner, start), end in zip(
            state["spans"], state["ends"], strict=True
        ):
            table.append(owner, start, end - previous)
            previous = end
        self._native = table

    def replacement(self, old, new):
        """Plan the next layout and physical columns before publishing it."""
        result = object.__new__(type(self))
        result._native, runs = self._native.replacement(
            old, new, len(old), len(new.map)
        )
        if len(runs) == 1:
            return result, range(*runs[0])
        return result, [n for first, stop in runs for n in range(first, stop)]

    def covers(self, thetas, owners):
        """Test whether every captured dependency still has a live root."""
        return self._native.covers(thetas._native, owners)

    def references(self, owner, columns):
        """Check a set of price columns without creating member wrappers."""
        return self._native.references(owner, list(columns))

    def __len__(self):
        """Count members in program order."""
        return len(self._native)

    def __getitem__(self, position):
        """Resolve global positions while retaining Python slice semantics."""
        if isinstance(position, slice):
            return [self[n] for n in range(len(self))[position]]
        position = range(len(self))[operator.index(position)]
        root, local = self._native.locate(position)
        return root[local]

    def __iter__(self):
        """Traverse each span once in registration order."""
        previous = 0
        for root, start, end in self.records():
            for position in range(start, start + end - previous):
                yield root[position]
            previous = end

    def __eq__(self, other):
        """
        Retain historical list comparisons without using symbolic equality
        internally.
        """
        return list(self) == (
            list(other) if isinstance(other, SymbolRegistry) else other
        )


def register(root, start, bounds=None, *, columns=None):
    """Create native V/T storage after declaration validation succeeds."""
    keys = root.map
    positions = Positions.create(
        keys,
        range(start, start + len(keys)) if columns is None else columns,
        None if bounds is None else encode_bounds_batch(bounds),
    )
    SymbolStorage(root, positions).install(root)


def select(source, target, axes=None, *, kind="v"):
    """Normalize requested axes only when native membership is available."""
    if axes is None and kind == "v":
        window = selection.padded_selection(source)
        if window is not None:
            target._ = selection.SelectionValues(window)
            target.map = selection.SelectionMap(window)
            return True
    if axes is not None and selection.reselect(source, target, axes, kind):
        return True
    storage = getattr(source, "_symbol_storage", None)
    if storage is None:
        return False
    if axes is None:
        storage.select(target)
    else:
        _select_axes(storage, target, axes, kind)
    return True


def _select_axes(storage, target, axes, kind):
    """Keep regular shifts compact and preserve explicit gap handling."""
    if kind == "v" and _ordered_window(storage, target, axes):
        return
    axes = selection.axes_snapshot(axes)
    if selection.has_placeholders(axes) or not storage.select(
        target, axes, allow_missing=kind == "v"
    ):
        _select_placeholders(storage, target, axes, kind)


def _same_axis(axis, declared, step):
    """Check intact membership before using the compact native window."""
    if not isinstance(declared, OrderedAxis):
        return not step and isinstance(axis, I) and tuple(axis) == declared
    if step:
        return axis._shift[0].family is declared.family
    return (
        isinstance(getattr(axis, "_", None), OrderedMembers)
        and axis._.family is declared.family
    )


def _ordered_window(storage, target, axes):
    """Pass ordered axes and offsets without listing members."""
    if not any(hasattr(axis, "_shift") for axis in axes):
        return False
    positions = storage.positions.freeze()
    output = positions.ordered
    if not output or len(output) != len(axes):
        return False
    offsets = []
    for axis, declared in zip(axes, output, strict=True):
        step = getattr(axis, "_shift", (None, 0))[1]
        if not _same_axis(axis, declared, step):
            return False
        offsets.append(step)
    source = SymbolMap(SymbolStorage(storage.root, positions, storage.owner))
    keys = tuple(
        selection.ShiftedAxis(axis, step)
        if isinstance(axis, OrderedAxis)
        else axis
        for axis, step in zip(output, offsets, strict=True)
    )
    selection.install(target, source, keys, "v", tuple(offsets))
    target._.selection.output = selection.ProductKeys(output)
    return True


def _select_placeholders(storage, target, axes, kind):
    """Preserve gap policies and freeze membership without creating members."""
    if kind == "t":
        storage.positions.product(selection.valid_axes(axes, kind))
    frozen = SymbolStorage(
        storage.root,
        storage.positions.freeze(),
        storage.owner,
    )
    selection.install(target, SymbolMap(frozen), axes, kind)
