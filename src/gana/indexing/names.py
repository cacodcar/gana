"""Ordered names of index sets and their shared members."""

from functools import wraps


def _edit(method):
    """A bulk edit can change membership even if the list length is stable."""

    @wraps(method)
    def edit(self, *args, **kwargs):
        # An iterator passed to extend may query the list between yields.
        previous = self._editing
        self._editing = True
        try:
            return method(self, *args, **kwargs)
        finally:
            self._editing = previous
            self._lookup = None

    return edit


class _IndexNames(list[str]):
    """Keep declaration order and index string membership during registration.

    Registration only appends. Explicit list edits can replace or remove
    duplicate names, so the next lookup reconstructs membership from the list.
    """

    def __init__(self, names=()):
        super().__init__(names)
        self._editing = False
        self._lookup: set[str] | None = None

    def __contains__(self, name):
        if self._editing or not isinstance(name, str):
            return super().__contains__(name)
        try:
            if self._lookup is None:
                self._lookup = set(self)
            found = name in self._lookup
        except TypeError:
            # A string subclass may support equality without hashing.
            return super().__contains__(name)
        return found

    def append(self, name):
        """Index new names without rescanning earlier declarations."""
        super().append(name)
        if self._lookup is not None:
            try:
                self._lookup.add(name)
            except TypeError:
                self._lookup = None

    def __reduce__(self):
        """Derive membership from each copy's own list."""
        return type(self), (list(self),)

    __setitem__ = _edit(list.__setitem__)
    __delitem__ = _edit(list.__delitem__)
    __iadd__ = _edit(list.__iadd__)
    __imul__ = _edit(list.__imul__)
    insert = _edit(list.insert)
    extend = _edit(list.extend)
    remove = _edit(list.remove)
    pop = _edit(list.pop)
    clear = _edit(list.clear)
    sort = _edit(list.sort)
