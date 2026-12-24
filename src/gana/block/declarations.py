"""Validate a declaration before writing any of the program's registries."""

import warnings
from importlib import import_module

from ..backends.native.algebra import _layout, splice_rows
from ..backends.native.registration import validate_expression
from ..indexing.coordinates import Positions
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
    _check_payload(program, name, value)
    return old


def _check_payload(program, name, value):
    """Check new keys and numerical data before emitting any warnings."""
    if isinstance(value, I):
        check_index(program, name, value)
    elif isinstance(value, (C, O)):
        validate_expression(value.function, relation=isinstance(value, C))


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
        # Splicing whole validated coordinates cannot change their arithmetic.
        if all(
            vars(item).get("_validated_relation") == "native"
            for item in (left, right)
        ):
            vars(result)["_validated_relation"] = "native"
        return C(result, leq=previous.leq, nn=previous.nn)
    return result


def _warn_overlap(name, overlap, level):
    """Report replacements before changing any links or batch handles."""
    if overlap:
        warnings.warn(
            f"{overlap} row(s) of {name} are being overwritten by coordinate",
            stacklevel=level,
        )


def _replace_known(name, left, right, axes, old, new):
    """Look up the incoming keys without enumerating the registered domain."""
    if not isinstance(old, Positions) or len(old) != len(left):
        return None
    if old.handle.distinct_len() != len(old) or len(set(new)) != len(new):
        return None
    try:
        targets = old.resolve(new)
    except KeyError:
        return None
    result = splice_rows(
        left, right, targets, (axes, old.freeze()), name, replace=True
    )
    if result is not None:
        _warn_overlap(name, len(targets), 6)
    return result


def _combine_rows(name, left, right):
    """Resolve a stable coordinate plan before evaluating either payload."""
    axes, old = _layout(left)
    other, new = _layout_keys(right)
    if len(axes) != len(other):
        message = "Incompatible output dimensions"
        raise ValueError(message)
    changed = _replace_known(name, left, right, axes, old, new)
    if changed is not None:
        return changed
    _, old = _layout_keys(left)
    positions, overlap = import_module("gana._native").merge_rows(old, new)
    _warn_overlap(name, overlap, 5)
    keys = old + new
    selected = tuple(keys[i] for i in positions)
    result = splice_rows(left, right, positions, (axes, selected), name)
    if result is None:
        source = [*left, *right]
        result = collect_rows(
            [source[i] for i in positions], axes, selected, name
        )
    return result


def refresh_views(previous, replacement):
    """Rebind live coordinate selections after a successful named merge.

    A merge preserves existing coordinate positions. Nested views can use
    the same selectors against the new batch without touching scalar rows.
    Arithmetic operands and separate declarations retain their snapshots.
    """
    if isinstance(previous, C):
        previous, replacement = previous.function, replacement.function
    if "_native_batch" not in vars(replacement):
        return
    pending = [(previous, replacement)]
    while pending:
        parent, updated = pending.pop()
        children = tuple(vars(parent).get("_native_dependents", {}).values())
        if parent is previous:
            vars(parent).pop("_native_dependents", None)
        for child in children:
            operation, _, key = child._native_recipe
            selector = import_module("gana.backends.native.rows")._selector(
                child
            )
            child._native_batch = updated._native_batch.select(selector)
            child._native_owners = updated._native_owners
            child._native_recipe = operation, updated, key
            child._native_selection_root = replacement
            vars(child).pop("_legacy_cache", None)
            vars(child).pop("_reduction_token", None)
            vars(child).pop("_validated_relation", None)
            vars(child).pop("_validated_objective", None)
            if parent is previous:
                child._register_selection()
            pending.append((child, child))
