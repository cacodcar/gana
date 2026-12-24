"""Commit immutable declaration handles independently of solver exports."""

from importlib import import_module
from itertools import chain


def validate_expression(function, *, relation=True):
    """Check a new batch before a registry or a membership list changes.

    Owner slots identify theta terms even before anonymous columns bind.
    Native representability is separate from validity. Exact integers outside
    the native range remain valid inputs to the Python arithmetic path.
    """
    state = vars(function)
    checked = "_validated_relation" if relation else "_validated_objective"
    if checked in state or "_native_batch" not in state:
        return
    theta = import_module("gana.sets.theta").T
    mask = [isinstance(owner.root, theta) for owner in function._native_owners]
    try:
        function._native_batch.validate(
            mask if any(mask) else None, relation=relation
        )
    except OverflowError:
        state[checked] = "wide"
    else:
        state[checked] = "native"


def _retired(function):
    """Check declaration generations even when new columns reuse old IDs."""
    owners = vars(function).get("_native_owners")
    if owners is not None:
        return any(vars(owner.root).get("_replaced") for owner in owners)
    return any(
        vars(variable._owner_root).get("_replaced")
        for variable in chain(
            function.variables, getattr(function, "rhs_thetas", ())
        )
        if variable is not None
    )


def _fallback(program, goal):
    """Classify incomplete inputs without expanding native row collections."""
    if vars(program).get("_stale_inputs"):
        return "replaced"
    limits = vars(program).get("effective_bounds")
    if limits is not None and len(limits.lower) != program.n_variables:
        # Keep the same rebuild diagnostic for all solver adapters at export.
        return "changed domain"
    for item in (*program.constraint_sets, goal):
        if item is None:
            continue
        if "_symbolic_expr" in vars(item):
            return "symbolic"
        checked = (
            "_validated_objective" if item is goal else "_validated_relation"
        )
        if vars(item.function).get(checked) == "wide":
            return "wide"
    return None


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


def _sources(program):
    """Collect declaration handles without ever replaying exposed rows."""
    rows_api = import_module("gana.backends.native.constraints")
    ordered = rows_api._ordered_sets(program.constraint_sets)
    if not all(rows_api._compilable(item) for item in ordered):
        return None
    axes = None
    if program.n_thetas:
        tables = rows_api.column_tables(ordered) or [
            [None] * len(item.function._native_owners) for item in ordered
        ]
        axes = (
            program.n_thetas,
            rows_api.owner_masks(ordered, theta=True),
            tables,
        )
    rows = [
        (item.function._native_batch, ord("<" if item.leq else "="))
        for item in ordered
    ]
    limits = vars(program).get("effective_bounds")
    return _domains(program.variables), rows, limits, axes


def _goal(goal):
    if goal is None:
        return None, {}, 0
    if "_native_owners" in vars(goal):
        return goal._native_batch, {}, goal.constant
    return None, goal.matrix, goal.constant


def _refresh_stale(program):
    """Only a replacement can retire an owner. Check again on repairs."""
    state = vars(program)
    if state.pop("_check_replaced_symbols", False) or state.get(
        "_stale_inputs"
    ):
        state["_stale_inputs"] = tuple(
            item.pname
            for item in (*program.constraint_sets, program.active_objective)
            if item is not None
            and "_symbolic_expr" not in vars(item)
            and _retired(item.function)
        )


def commit(program):
    """Register inputs without forcing a matrix or scalar rows."""
    _refresh_stale(program)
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
    reason = _fallback(program, goal)
    if reason is None:
        sources = _sources(program)
        if sources is None:
            reason = "compatibility"
        else:
            try:
                model.commit(generation, registry, sources, _goal(goal))
            except OverflowError:
                # The final grouped objective may exceed i128 as well.
                reason = "wide"
            else:
                vars(program).pop("_numerical_fallback", None)
                return
    model.commit(generation, registry, None, (None, {}, 0))
    vars(program)["_numerical_fallback"] = reason


def warn(program, callback, name):
    """Reject a stale outer replacement after a reentrant warning callback."""
    api = import_module("gana.backends.native.constraints")
    owner = api.numerical_model(program)
    before = owner.generation
    callback(name)
    if before != owner.generation:
        message = "Program changed during replacement warning"
        raise RuntimeError(message)
