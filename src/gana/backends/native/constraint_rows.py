"""Read scalar constraints while preserving membership and row identity."""

from importlib import import_module
from itertools import islice
from operator import index

from ...sets.constraint import C
from ...sets.readonly import Values
from .algebra import _DISPLAY
from .rows import _read as _expression_row
from .rows import projection_renderer, retain_projection


class _Row(C):
    """An immutable scalar C with deferred registration metadata."""

    def __getattribute__(self, name):
        """Keep numbering live and resolve membership only when requested."""
        state = object.__getattribute__(self, "__dict__")
        owner = state["_constraint_owner"]
        if name == "n":
            start = owner.__dict__.get("_native_number_start")
            return None if start is None else start + state["pos"]
        if name == "cons_by_pos" and owner._native_registered:
            return import_module("gana.backends.native.membership").positions(
                self,
            )
        return object.__getattribute__(self, name)

    def __reduce_ex__(self, protocol):
        """Serialize the ordinary graph, retaining aliases already exposed."""
        self.__dict__["_constraint_owner"]._materialize()
        return object.__reduce_ex__(self, protocol)


def _function(source, position, renderer):
    """Share normalization without leaking context between requested rows."""
    token = _DISPLAY.set(renderer)
    try:
        return _expression_row(source.function, position, renderer)
    finally:
        _DISPLAY.reset(token)
        retain_projection(source.function, renderer)


def _read(source, position, renderer):
    """Build one scalar using C's existing initialization and F projection."""
    cache = source.__dict__.setdefault("_native_rows", {})
    if position not in cache:
        function = _function(source, position, renderer)
        if "_legacy_cache" in vars(source):
            return source._legacy_cache[position]
        row = C(
            function,
            leq=source.leq,
            nn=source.nn,
            parent=source,
            pos=position,
        )
        if "_legacy_cache" in vars(source):
            return source._legacy_cache[position]
        row.category = source.__dict__.get("_native_row_category", "General")
        row.__dict__["_constraint_owner"] = source
        row.__class__ = _Row
        cache[position] = row
    return cache[position]


def read(source, position):
    """Honor integer and slice indexing while retaining only requested rows."""
    positions = range(len(source))
    if not isinstance(position, slice):
        position = positions[index(position)]
        cache = source.__dict__.get("_native_rows")
        if cache is not None and position in cache:
            return cache[position]
    renderer = projection_renderer(source.function)
    if isinstance(position, slice):
        return [_read(source, p, renderer) for p in positions[position]]
    return _read(source, position, renderer)


def iterate(source):
    """Project incrementally and preserve identity across materialization."""
    position = 0
    renderer = projection_renderer(source.function)
    while True:
        if "_legacy_cache" in source.__dict__:
            yield from islice(iter(source._legacy_cache), position, None)
            return
        if position >= len(source):
            return
        yield _read(source, position, renderer)
        position += 1


def adopt(source):
    """Install projected rows before rebuilding variable memberships."""
    legacy = source._legacy_cache
    members = list(legacy._)
    for position, row in vars(source).pop("_native_rows", {}).items():
        state = vars(row)
        state["n"] = members[position].n
        state.pop("_constraint_owner")
        object.__setattr__(row, "__class__", C)
        members[position] = row
    vars(legacy)["_"] = Values(members)
