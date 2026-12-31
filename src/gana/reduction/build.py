"""Rebuild retained row families from immutable batches or transformed rows."""

from copy import deepcopy

from .._native import RetainedRows, orient_value, rebuild_batch
from ..backends.native.algebra import _layout, _make
from ..indexing.coordinates import Positions
from ..sets.cases import Elem
from ..sets.constraint import C
from ..sets.objective import O
from ..sets.rows import CompiledRows, collect_rows
from .families import rebind
from .schema import coordinates


def _locations(child, report):
    """Resolve old columns only when substitution or replay needs them."""
    retained = iter(report.retained())
    result = {}
    for registry in (child.variables, child.thetas):
        previous = 0
        for root, start, end in registry.records():
            for n in range(previous, end):
                key = next(retained) if registry is child.variables else -1 - n
                result[key] = root._symbol_storage, start + n - previous, n
            previous = end
    return result


def _public_row(record, locations):
    """Attach member identities to an arbitrary-precision native equation."""
    terms, rhs = record
    row = CompiledRows()
    row.A, row.P, row.variables, row.B = [], [], [], rhs
    parameters, thetas = [], {}
    for key, value in terms.items():
        owner, member, number = locations[key]
        if key < 0:
            thetas[id(owner.root)] = owner.root
            parameters.append(
                (
                    owner.root,
                    owner.positions.key(member),
                    orient_value(value, True),
                )
            )
        else:
            row.variables.append(owner.member(member))
            row.A.append(value)
            row.P.append(number)
    row._theta_terms, row.rhs_thetas = parameters, list(thetas.values())
    row.one_type, row._ = Elem.F, [row]
    return row


def _exact_expression(records, locations, name, layout):
    """Expose retained values outside the compact affine integer range."""
    axes, keys = layout
    rows = []
    for pos, (record, key) in enumerate(zip(records, keys, strict=True)):
        row = _public_row(record, locations)
        row.index, row.pos, row.name = (key,), pos, name
        row.map[row.index] = row
        rows.append(row)
    result = collect_rows(rows, axes, keys, name)
    for row in rows:
        row.parent = result
    return result


def _encoded(records, locations, name, layout):
    """Retain exact equations if the compact batch would overflow."""
    try:
        batch, owners = rebuild_batch(records, locations)
    except OverflowError:
        return _exact_expression(records, locations, name, layout)
    return _make(batch, tuple(owners), ("packed", name), layout)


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
    expression = _expression(
        collection, start, end, report, memo, encoded, positions, (axes, keys)
    )
    result = C(expression, leq=collection.leq, nn=collection.nn)
    result.categorize(collection.category)
    return result


def _expression(
    collection, start, end, report, memo, encoded, positions, layout
):
    """Bind retained rows without expanding untouched coefficient blocks."""
    name = collection.pname
    if encoded is None:
        function = collection.function
        batch = function._native_batch
        if positions is not None:
            batch = batch.take(positions)
        batch, owners = rebind(function, batch, memo, report)
    else:
        rows, locations = encoded
        if not isinstance(rows, RetainedRows):
            records = [rows[i] for i in range(start, end) if i in rows]
            return _encoded(records, locations, name, layout)
        batch, owners = rows.batch(start, end, locations)
    return _make(batch, tuple(owners), ("packed", name), layout)


def _objective(source, child, report, memo, objective, locations):
    """Store the active minimization expression, including any offset."""
    original = source.active_objective
    if original is None:
        return
    name = next((k for k, v in vars(source).items() if v is original), None)
    expr = _cost(
        child, original, objective, locations, memo, report, name or "cost"
    )
    result = O(expr)
    vars(result).update(sense=original.sense, vector=original.vector)
    result.pname = original.pname
    if name:
        setattr(child, name, result)
    else:
        child.add_objective(result)


def _cost(child, original, objective, locations, memo, report, name):
    """Preserve untouched objective batches on the large model path."""
    layout = ((), ((),))
    if (
        locations is None
        and "_native_batch" in vars(original)
        and "C" not in vars(original)
    ):
        batch, owners = rebind(original, original._native_batch, memo, report)
        return _make(batch, owners, ("packed", name), layout)
    if locations is None:
        locations = {}
        for j in objective[0]:
            var = child.variables[j]
            locations[j] = var._member_owner, var.pos, j
    return _encoded([objective], locations, name, layout)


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
