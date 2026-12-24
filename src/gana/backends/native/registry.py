"""Replace and number constraint spans without expanding other batches.

Replacement keeps earlier registries as snapshots. Declaration slots
distinguish aliases even when two names refer to the same row object.
"""

from ...storage.symbols import SymbolRegistry
from .constraints import NativeConstraint


def covers(program, owners):
    """Recognize live dependencies and defer anonymous owners to binding."""
    return (
        owners is not None
        and isinstance(program.variables, SymbolRegistry)
        and isinstance(program.thetas, SymbolRegistry)
        and program.variables.covers(program.thetas, owners)
    )


def _roots(registry):
    """Accept complete constraint spans with unchanged captured lengths."""
    if not isinstance(registry, SymbolRegistry):
        return None
    previous, roots = 0, []
    for root, start, end in registry.records():
        if start or len(root) != end - previous:
            return None
        roots.append(root)
        previous = end
    return roots


def _deferred(root):
    """Identify batches whose row relations remain protected from edits."""
    return (
        isinstance(root, NativeConstraint)
        and "_legacy_cache" not in root.__dict__
    )


def _exposed_ids(root):
    """Inspect existing rows; uncreated scalars cannot have escaped aliases."""
    if "_symbolic_expr" in vars(root):
        return {id(row) for row in root._symbolic_rows.values()}
    rows = (
        root.__dict__.get("_native_rows", {}).values()
        if _deferred(root)
        else root
    )
    return {id(row) for row in rows}


def replace_symbolic(registry, old, new):
    """Change a display span without visiting any of its scalar rows."""
    if "_symbolic_expr" not in vars(old) and "_symbolic_expr" not in vars(new):
        return None
    roots = _roots(registry)
    if roots is None:
        return None
    slot = next((i for i, root in enumerate(roots) if root is old), None)
    if slot is None:
        return None
    roots[slot] = new
    result = SymbolRegistry()
    for root in roots:
        result.add(root)
    return result


def group(row):
    """Order inequalities, equalities and explicit lower bounds for display."""
    return 2 if row.nn else int(not row.leq)


def _matches(row, group):
    """Match Prg.cons order, including equality/nonnegativity overlap."""
    if group == 0:
        return row.leq and not row.nn
    return not row.leq if group == 1 else row.nn


def number_symbolic(root, start):
    """Keep the display offset and refresh only already requested rows."""
    root._symbolic_number_start = start
    for position, row in root._symbolic_rows.items():
        row.n = start + position


def _number_group(roots, group, start):
    """Number lazy batches by offsets and edited rows by their relations."""
    for root in roots:
        if "_symbolic_expr" in vars(root):
            if _matches(root, group):
                number_symbolic(root, start)
                start += len(root)
        elif _deferred(root):
            if _matches(root, group):
                root._native_number_start = start
                start += len(root)
        else:
            for row in root:
                if _matches(row, group):
                    row.n = start
                    start += 1
    return start


def renumber(registry):
    """Preserve solver row order without allocating unrequested rows."""
    roots = _roots(registry)
    if roots is None:
        return False
    start = 0
    for group in range(3):
        start = _number_group(roots, group, start)
    return True
