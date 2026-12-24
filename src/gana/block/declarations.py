"""Validate a declaration before writing any of the program's registries."""

import warnings
from importlib import import_module

from ..backends.native.algebra import _layout, splice_rows
from ..sets.cases import ICase
from ..sets.constraint import C
from ..sets.function import F
from ..sets.index import I
from ..sets.objective import O
from ..sets.parameter import P
from ..sets.rows import collect_rows
from ..sets.theta import T
from ..sets.variable import V

KINDS = (I, P, V, T, F, C, O)


def check_policy(overwrite):
    """Only a boolean setting can enable whole-family overwrites."""
    if type(overwrite) is not bool:
        message = "overwrite must be a boolean"
        raise TypeError(message)


def _kind(value):
    """Native, symbolic and ordinary rows represent the same element kind."""
    return next((kind for kind in KINDS if isinstance(value, kind)), None)


def available(program, name):
    """Inspect the namespace without invoking properties or __getattr__."""
    if name in vars(program) or hasattr(type(program), name):
        message = f"The name {name} is reserved or already registered"
        raise ValueError(message)


def shared_member(program, name):
    """Reuse named members and explicit singleton declarations."""
    if name in program.names_indices:
        return True
    member = vars(program).get(name)
    return isinstance(member, I) and member.case == ICase.SELF


def check_index(program, name, index):
    """Validate every generated attribute before attaching the first one."""
    if (
        vars(index).get("_program_token", program._owner_token)
        is not program._owner_token
    ):
        message = "Index belongs to another program"
        raise ValueError(message)
    if index.ordered or (
        len(index.members) == 1 and str(index.members[0]) == name
    ):
        return
    for item in index.members:
        key = str(item)
        if key == name:
            message = f"Index member shadows its declaration {name}"
            raise ValueError(message)
        if not shared_member(program, key):
            available(program, key)


def validate(program, name, value, *, merge=False):
    """Return the previous declaration only for a permitted same-kind edit."""
    old = vars(program).get(name)
    if _kind(old) is None:
        available(program, name)
        if not isinstance(value, I) and name in program.names:
            message = f"The name {name} is already registered"
            raise ValueError(message)
    elif name in program.names_indices:
        message = f"{name} is a registered index member"
        raise ValueError(message)
    elif _kind(old) is not _kind(value):
        message = f"Cannot change the kind of {name}"
        raise TypeError(message)
    elif not (merge or program.overwrite or isinstance(old, O)):
        message = (
            f"{name} is already declared. Use |= to merge or "
            "Prg(overwrite=True) to replace a family."
        )
        raise ValueError(message)
    if isinstance(value, I):
        check_index(program, name, value)
    return old


def warn_replace(name):
    """Issue the warning before any links or cached rows are changed."""
    warnings.warn(
        f"{name} is being overwritten. Omitted coordinates will be removed.",
        stacklevel=4,
    )


def _layout_keys(function):
    axes, coordinates = _layout(function)
    keys = tuple(coordinates)
    if len(keys) != len(function):
        message = "A merge requires one coordinate per row"
        raise ValueError(message)
    return axes, keys


def merge_rows(name, previous, incoming):
    """Select whole rows by output key, preserving the declaration order."""
    constraint = isinstance(previous, C)
    left = previous.function if constraint else previous
    right = incoming.function if constraint else incoming
    if constraint and (previous.leq, previous.nn) != (
        incoming.leq,
        incoming.nn,
    ):
        message = "A constraint merge must preserve the relation"
        raise ValueError(message)
    result = _combine_rows(name, left, right)
    if constraint:
        return C(result, leq=previous.leq, nn=previous.nn)
    return result


def _combine_rows(name, left, right):
    """Resolve a stable coordinate plan before evaluating either payload."""
    axes, old = _layout_keys(left)
    other, new = _layout_keys(right)
    if len(axes) != len(other):
        message = "Incompatible output dimensions"
        raise ValueError(message)
    positions, overlap = import_module("gana._native").merge_rows(old, new)
    if overlap:
        warnings.warn(
            f"{overlap} row(s) of {name} are being overwritten by coordinate",
            stacklevel=4,
        )
    keys = old + new
    selected = tuple(keys[i] for i in positions)
    result = splice_rows(left, right, positions, (axes, selected), name)
    if result is None:
        source = [*left, *right]
        result = collect_rows(
            [source[i] for i in positions], axes, selected, name
        )
    return result
