"""Rebuild retained row families from immutable batches or transformed rows."""

from copy import deepcopy

from .._native import AffineRows
from ..backends.native.algebra import _layout, _make
from ..indexing.coordinates import Positions
from ..sets.constraint import C
from ..sets.objective import O
from .families import rebind
from .schema import coordinates


def _record(row, locations, slots):
    """Encode one normalized row using owner-local and global column IDs."""
    entries, rhs = row
    ids = []
    for j in entries:
        owner, member, column = locations[j]
        ids.append((slots.setdefault(owner, len(slots)), member, column))
    return ids, list(entries.values()), -rhs


def _locations(child, report):
    """Resolve old columns only when substitution or replay needs them."""
    retained = (
        j
        for j in range(report.columns_before)
        if j not in report.substitutions
    )
    result = {}
    for registry in (child.variables, child.thetas):
        previous = 0
        for (root, start), end in zip(registry.spans, registry.ends):
            for n in range(previous, end):
                key = next(retained) if registry is child.variables else -1 - n
                result[key] = root._symbol_storage, start + n - previous, n
            previous = end
    return result


def _encoded(records, locations):
    """Capture edited coefficients without binding unrelated owners."""
    slots: dict = {}
    batch = AffineRows(
        [_record(record, locations, slots) for record in records]
    )
    return batch, tuple(slots)


def _layout_copy(collection, memo):
    """Pin source coordinates before selecting noncontiguous retained rows."""
    function = collection.function
    axes, keys = _layout(function)
    return deepcopy(axes, memo), coordinates(keys, memo)


def _selection(keys, positions):
    """Keep the full source index domain in the provenance record."""
    if isinstance(keys, Positions):
        return keys.take(positions)
    return tuple(keys[i] for i in positions)


def _select(collection, start, report, memo, encoded):
    """Select a batch with aligned owner identities and row positions."""
    end = start + len(collection)
    axes, keys = _layout_copy(collection, memo)
    name = collection.pname
    report.spans.append((start, end, name, keys))
    count = report.reasons.count(0, start, end)
    if not count:
        return None
    positions = None
    if count != end - start:
        positions = [
            i for i in range(end - start) if not report.reasons[start + i]
        ]
        keys = _selection(keys, positions)
    if encoded is None:
        function = collection.function
        batch = function._native_batch
        if positions is not None:
            batch = batch.take(positions)
        batch, owners = rebind(function, batch, memo, report)
    else:
        rows, locations = encoded
        batch, owners = _encoded(
            (rows[i] for i in range(start, end) if i in rows), locations
        )
    expression = _make(batch, owners, ("packed", name), (axes, keys))
    result = C(expression, leq=collection.leq, nn=collection.nn)
    result.categorize(collection.category)
    return result


def _objective(source, child, report, memo, objective, locations):
    """Store the active minimization expression, including any offset."""
    original = source.active_objective
    if original is None:
        return
    name = next((k for k, v in vars(source).items() if v is original), None)
    batch, owners = _cost(child, original, objective, locations, memo, report)
    expr = _make(batch, owners, ("packed", name or "cost"), ((), ((),)))
    result = O(expr)
    result.pname = original.pname
    if name:
        setattr(child, name, result)
    else:
        child.add_objective(result)


def _cost(child, original, objective, locations, memo, report):
    """Preserve untouched objective batches on the large model path."""
    if locations is None and "_native_batch" in vars(original):
        return rebind(original, original._native_batch, memo, report)
    else:
        if locations is None:
            locations = {}
            for j in objective[0]:
                var = child.variables[j]
                locations[j] = var._member_owner, var.pos, j
        batch, owners = _encoded([objective], locations)
    return batch, owners


def rebuild(source, child, report, memo, groups, rows, objective):
    """Register in declaration order and number in solver order."""
    source._require_numerical_formulation("rebuild")
    locations = None if rows is None else _locations(child, report)
    encoded = None if rows is None else (rows, locations)
    sets = {}
    for start, group in groups:
        item = _select(group, start, report, memo, encoded)
        if item is not None:
            sets[id(group)] = item
    for group in source.constraint_sets:
        if id(group) in sets:
            setattr(child, group.pname, sets[id(group)])
    _count_retained(child, report, rows)
    _objective(source, child, report, memo, objective, locations)
    child.renumber()


def _count_retained(child, report, rows):
    """Count surviving coefficients after fixing or projecting families."""
    fixed = 9
    if rows is None and (report.substitutions or fixed in report.reasons):
        report.nonzeros_after = sum(
            c.function._native_batch.nonzeros() for c in child.constraint_sets
        )
