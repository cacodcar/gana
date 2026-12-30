"""Commit immutable declaration handles independently of solver exports."""

from importlib import import_module
from itertools import chain


def validate_expression(function, *, relation=True):
    """Check a new batch before a registry or a membership list changes.

    Owner slots identify theta terms even before anonymous columns bind.
    Exact integers outside the packed range use arbitrary precision.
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


def _source(item):
    """Translate a materialized family once, keeping both column spaces."""
    function = item.function
    if "_native_batch" in vars(function):
        return function._native_batch
    return import_module("gana._native").declared_batch(
        [
            (list(zip(row.P, row.A)), row.B, list(zip(row.Z, row.F)), row.eq)
            for row in item
        ]
    )


def _axes(program):
    """Keep anonymous theta maps local to their originating family."""
    if not program.n_thetas:
        return None
    api = import_module("gana.backends.native.theta")
    masks, lookup = [], []
    for item in program.constraint_sets:
        if "_native_owners" in vars(item.function):
            mask = api.owner_masks([item], theta=True)[0]
            tables = api.column_tables([item])
            masks.append(mask)
            lookup.append(tables[0] if tables else [None] * len(mask))
        else:
            masks.append([False, True])
            lookup.append([None, None])
    return program.n_thetas, masks, lookup


def _sources(program):
    """Restore declaration order. Rust determines the solver permutation."""
    rows = [
        (_source(item), ord("<" if item.leq else "="))
        for item in program.constraint_sets
    ]
    limits = vars(program).get("effective_bounds")
    return _domains(program.variables), rows, limits, _axes(program)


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


def _append(program, model, registry, variable):
    """Submit only the newly registered run of a decision family."""
    state = vars(program)
    previous = state.get("_registered_width")
    if (
        previous is None
        or previous >= program.n_variables
        or "_numerical_fallback" in state
        or "effective_bounds" in state
        or program.n_thetas
        or state.get("_stale_inputs")
    ):
        return False
    owner = variable._symbol_storage.owner
    start = len(variable) - (program.n_variables - previous)
    if start < 0 or (start == 0 and owner.states):
        return False
    run = _domain(program.n_variables, owner.template(start)["args"])
    return model.append_domain(model.generation, registry, run)


def _single(program, model, relation, objective):
    """Submit one validated operation without enumerating other families."""
    state = vars(program)
    if (
        "_numerical_fallback" in state
        or state.get("_registered_width") != program.n_variables
        or program.n_thetas
        or state.get("_stale_inputs")
    ):
        return False
    generation = model.generation
    if objective and "_symbolic_expr" not in vars(program.active_objective):
        model.set_goal(generation, _goal(program.active_objective))
        return True
    if relation is None or "_symbolic_expr" in vars(relation):
        return False
    model.set_relation(
        generation, relation.n, _source(relation), relation.leq, relation.nn
    )
    return True


def _install(program, model, registry):
    """Import structural changes, restored programs and completed bindings."""
    goal = program.active_objective
    reason = _fallback(program, goal)
    if reason is None:
        bounds = [i for i, c in enumerate(program.constraint_sets) if c.nn]
        model.commit(
            model.generation, registry, _sources(program), _goal(goal), bounds
        )
    return reason


def commit(program, *, relation=None, objective=False, appended=None):
    """Register changes without forcing compilation or solver allocation."""
    _refresh_stale(program)
    registry = getattr(program.variables, "_native", None)
    if registry is None:
        return
    state = vars(program)
    if "_numerical_model" not in state:
        state["_numerical_model"] = import_module("gana._native").Model()
        state.pop("_registered_width", None)
    model = state["_numerical_model"]
    try:
        if appended is not None and _append(
            program, model, registry, appended
        ):
            state["_registered_width"] = program.n_variables
            return
        if _single(program, model, relation, objective):
            return
        reason = _install(program, model, registry)
    except OverflowError:
        reason = "wide"
    if reason:
        model.commit(model.generation, registry, None, (None, {}, 0))
        state["_numerical_fallback"] = reason
    else:
        state.pop("_numerical_fallback", None)
        state["_registered_width"] = program.n_variables


def warn(program, callback, name):
    """Reject a stale outer replacement after a reentrant warning callback."""
    api = import_module("gana.backends.native.constraints")
    owner = api.numerical_model(program)
    before = owner.generation
    callback(name)
    if before != owner.generation:
        message = "Program changed during replacement warning"
        raise RuntimeError(message)
