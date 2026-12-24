"""Immutable numerical views shared by scalar rows and their collections."""

from collections.abc import Mapping

READ_ONLY = (
    "Model data is read-only. Use |=, overwrite=True or a named bound update."
)


def reject(*args, **kwargs):
    """Direct edits cannot change part of an already compiled declaration."""
    raise TypeError(READ_ONLY)


class Values(tuple):
    """Read a numerical vector like a list without exposing storage."""

    __slots__ = ()

    def __getitem__(self, key):
        """Slices are immutable too and keep list-compatible comparisons."""
        value = tuple.__getitem__(self, key)
        return Values(value) if isinstance(key, slice) else value

    def __eq__(self, other):
        """Preserve list comparisons for nested coefficient rows."""
        if isinstance(other, list):
            other = tuple(other)
        return tuple.__eq__(self, other)

    def __ne__(self, other):
        """Make both equality operators agree for list comparisons."""
        return not self == other

    def __repr__(self):
        """Keep list formatting in user-facing diagnostics."""
        return repr(list(self))

    def copy(self):
        """Return an editable, detached list, including nested row vectors."""
        return [v.copy() if isinstance(v, Values) else v for v in self]

    __setitem__ = __delitem__ = reject
    __iadd__ = __imul__ = reject
    append = clear = extend = insert = pop = remove = reverse = sort = reject


class Labels(Mapping):
    """Keep lookup and keyword expansion while protecting relation metadata."""

    def __init__(self, items):
        self._items = items

    def __getitem__(self, key):
        return self._items[key]

    def __len__(self):
        return len(self._items)

    def __iter__(self):
        return iter(self._items)

    def copy(self):
        """Give the caller an editable snapshot of the lookup."""
        return self._items.copy()

    __setitem__ = __delitem__ = reject
    __ior__ = clear = pop = popitem = setdefault = update = reject


class Declaration:
    """Protect a completed declaration without blocking its construction."""

    _fields: frozenset[str]
    _sealed = False

    def __setattr__(self, name, value):
        """Keep public numerical data and the captured batch in agreement."""
        if name in self._fields and self._sealed:
            raise TypeError(READ_ONLY)
        object.__setattr__(self, name, value)

    def __delattr__(self, name):
        """A deleted field would also break the declared formulation."""
        if name in self._fields and self._sealed:
            raise TypeError(READ_ONLY)
        object.__delattr__(self, name)


def _values(vector, shared):
    """Convert each row once, including aliases in a family matrix."""
    if not isinstance(vector, list):
        return vector
    if id(vector) not in shared:
        shared[id(vector)] = Values(_values(v, shared) for v in vector)
    return shared[id(vector)]


def freeze(row, shared=None):
    """Seal the vectors on a complete scalar or family, sharing row aliases."""
    if row._sealed:
        return
    state = vars(row)
    if shared is None:
        shared = {}
    for name in row._fields:
        value = state.get(name)
        if isinstance(value, list):
            state[name] = _values(value, shared)
        elif isinstance(value, dict):
            state[name] = Labels(value)
    state["_sealed"] = True
