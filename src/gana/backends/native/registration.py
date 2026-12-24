"""Commit immutable declaration handles independently of solver exports."""

from importlib import import_module
from weakref import ref


class Token:
    """Link editable views without extending the program lifetime."""

    def __init__(self, program=None):
        self.program = ref(program) if program is not None else None

    def __reduce__(self):
        return Token, ()


def notify(token):
    """Copies reconnect only after restoring the entire owning graph."""
    if isinstance(token, Token) and token.program is not None:
        program = token.program()
        if program is not None:
            commit(program)


def _domain(index, state):
    _domain_kind = import_module("gana.backends.native.export")._domain_kind
    return index, ord(_domain_kind(state)), state["nn"]


def _domains(registry):
    spans = []
    changes: list[tuple] = []
    for root, start, end in registry.records():
        owner = root._symbol_storage.owner
        spans.append(_domain(end, owner.template(start)["args"]))
        if start == 0:
            changes.extend(
                _domain(owner.positions.handle.number(i), state)
                for i, state in owner.states.items()
            )
    return spans, changes


def _record(row, native):
    """Pass individual occurrences from a previously exposed list to Rust."""
    coords = [(0, j, j) for j in row.P]
    values = list(row.A)
    for t, key, a in row._theta_terms:
        column = t.map[key].n
        coords.append((1, column, column))
        values.append(native.orient_value(a, True))
    return coords, values, native.orient_value(row.B or 0, True)


def _relation(item, rows_api, axes):
    """Bulk-load a materialized relation only if the graph already owns it."""
    expr = item.function
    if rows_api._compilable(item):
        if axes is not None:
            axes[1].extend(rows_api.owner_masks([item], theta=True))
            tables = rows_api.column_tables([item])
            axes[2].append(
                tables[0] if tables else [None] * len(expr._native_owners)
            )
        return expr._native_batch
    if "_legacy_cache" not in vars(expr):
        return None
    native = import_module("gana._native")
    if axes is not None:
        axes[1].append([False, True])
        axes[2].append([None, None])
    return native.AffineRows(
        [_record(row, native) for row in expr._legacy_cache]
    )


def _sources(program):
    rows_api = import_module("gana.backends.native.constraints")
    ordered = rows_api._ordered_sets(program.constraint_sets)
    axes: tuple | None = (
        (program.n_thetas, [], []) if program.n_thetas else None
    )
    rows = []
    for c in ordered:
        batch = _relation(c, rows_api, axes)
        if batch is None:
            return None
        rows.append((batch, ord("<" if c.leq else "=")))
    limits = vars(program).get("effective_bounds")
    return _domains(program.variables), rows, limits, axes


def track(source):
    """Retain the same list object when a projected row is promoted."""
    rows = import_module("gana.backends.native.rows")
    for position, row in enumerate(source._legacy_cache):
        if row is None or not isinstance(row.A, list):
            continue
        if not isinstance(row.A, rows._List):
            vars(row)["A"] = rows._List(row.A, source)
            source._legacy_cache.A[position] = row.A
        elif row.A.owner is None:
            row.A.owner = source
        vars(row)["_registered_source"] = source
        vars(row)["_registered_position"] = position


def reconnect(program):
    """Reconnect exposed row lists after all Python state is restored."""
    for c in program.constraint_sets:
        expr = vars(c).get("function")
        if expr is not None and "_legacy_cache" in vars(expr):
            track(expr)


def replace(row, name, value):
    """Replace and reattach one list, preserving every subsequent write."""
    source = vars(row)["_registered_source"]
    pos = vars(row)["_registered_position"]
    if name in {"A", "P"} and isinstance(value, list):
        rows = import_module("gana.backends.native.rows")
        if not isinstance(value, rows._List):
            value = rows._List(value, source)
    vars(row)[name] = value
    getattr(source._legacy_cache, name)[pos] = value
    changed(source)


def changed(source):
    """A detached list or an old declaration cannot replace a live batch."""
    if source is not None:
        for storage in vars(source).get("_native_owners", ()):
            token = vars(storage.root).get("_program_token")
            if token is not None:
                notify(token)
                return


def _goal(goal):
    if goal is None:
        return None, {}, 0
    if "_native_owners" in vars(goal) and "C" not in vars(goal):
        return goal._native_batch, {}, goal.constant
    return None, goal.matrix, goal.constant


def commit(program):
    """Register inputs without forcing a matrix or scalar rows."""
    registry = getattr(program.variables, "_native", None)
    if registry is None:
        return
    if "_numerical_model" not in vars(program):
        vars(program)["_numerical_model"] = import_module(
            "gana._native"
        ).Model()
    model = program._numerical_model
    generation = model.generation
    goal = program.active_objective
    if goal is not None:
        vars(goal)["_program_token"] = program._owner_token
        costs = vars(goal).get("C")
        if hasattr(costs, "token"):
            costs.token = program._owner_token
    try:
        sources = _sources(program)
        if sources is not None and (
            goal is None or "_symbolic_expr" not in vars(goal)
        ):
            model.commit(generation, registry, sources, _goal(goal))
            return
    except (OverflowError, ValueError, TypeError):
        # Non-solver values can still be displayed or corrected by the user.
        if generation != model.generation:
            raise
    model.commit(generation, registry, None, (None, {}, 0))


def warn(program, callback, name):
    """Reject a stale outer replacement after a reentrant warning callback."""
    api = import_module("gana.backends.native.constraints")
    owner = api.numerical_model(program)
    before = owner.generation
    callback(name)
    if before != owner.generation:
        message = "Program changed during replacement warning"
        raise RuntimeError(message)
