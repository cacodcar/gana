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


def _roots(item):
    """Use process-local identity only while declarations retain the roots."""
    if item is None or "_symbolic_expr" in vars(item):
        return ()
    function = item.function
    owners = vars(function).get("_native_owners")
    if owners is not None:
        return tuple(owner.root for owner in owners)
    return tuple(
        variable._owner_root
        for variable in chain(
            function.variables, getattr(function, "rhs_thetas", ())
        )
        if variable is not None
    )


def _ids(item):
    """Keep owner identities separate from their reused column numbers."""
    return [id(root) for root in _roots(item)]


def _links(program):
    """Rebuild process-local links on import, binding or a genuine remap."""
    links: list[tuple[int | None, list[int]]] = [
        (slot, _ids(item)) for slot, item in enumerate(program.constraint_sets)
    ]
    links.append((None, _ids(program.active_objective)))
    return links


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
    flags = state["nn"], state["itg"], state["bnr"]
    return import_module("gana._native").domain_run(index, flags)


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
    return import_module("gana._native").exposed_batch(item)


def _exact_source(item):
    """Pass packed declarations directly, including anonymous owner maps."""
    batch = vars(item.function).get("_native_batch")
    if batch is None:
        return item, [], [], bool(item.eq)
    return batch, *_relation_axes(item), bool(item.eq)


def exact_axes(program):
    """Compile both spaces atomically from the original declarations."""
    api = import_module("gana.backends.native.constraints")
    families = [
        _exact_source(item)
        for item in api._ordered_sets(program.constraint_sets)
    ]
    return import_module("gana._native").ExactRows.compile(
        families, (len(program.variables), len(program.thetas))
    )


def _relation_axes(item):
    """Map only this declaration's anonymous columns and owner spaces."""
    if "_native_owners" not in vars(item.function):
        return [False, True], [None, None]
    api = import_module("gana.backends.native.theta")
    mask = api.owner_masks([item], theta=True)[0]
    tables = api.column_tables([item])
    return mask, tables[0] if tables else [None] * len(mask)


def _axes(program):
    """Keep anonymous theta maps local to their originating family."""
    if not program.n_thetas:
        return None
    masks, lookup = [], []
    for item in program.constraint_sets:
        mask, columns = _relation_axes(item)
        masks.append(mask)
        lookup.append(columns)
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


def _restore_stale(program):
    """Older saved programs used names, which can alias declarations."""
    stale: set[int | None] = {
        i
        for i, item in enumerate(program.constraint_sets)
        if any(vars(root).get("_replaced") for root in _roots(item))
    }
    if any(
        vars(root).get("_replaced")
        for root in _roots(program.active_objective)
    ):
        stale.add(None)
    return stale


def _refresh_stale(program, model, relation, objective):
    """Retire affected slots and clear each on a validated repair."""
    state = vars(program)
    retired = state.pop("_retired_symbol", None)
    if retired is None and not state.get("_stale_inputs"):
        return
    stale = state.get("_stale_inputs", set())
    if not isinstance(stale, set) or not model.generation:
        stale = _restore_stale(program)
    if retired is not None:
        stale.update(model.affected(retired))
    if relation is not None:
        stale.discard(relation.n)
    if objective:
        stale.discard(None)
    state["_stale_inputs"] = stale


def _append(program, model, registry, variable):
    """Submit only the newly registered run of a decision family."""
    state = vars(program)
    previous = state.get("_registered_width")
    if (
        previous is None
        or previous >= program.n_variables
        or "_numerical_fallback" in state
        or "effective_bounds" in state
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
        or state.get("_stale_inputs")
    ):
        return False
    generation = model.generation
    if objective and "_symbolic_expr" not in vars(program.active_objective):
        goal = program.active_objective
        model.set_goal(generation, _goal(goal), _ids(goal))
        return True
    if relation is None or "_symbolic_expr" in vars(relation):
        return False
    if program.n_thetas:
        registry = getattr(program.thetas, "_native", None)
        return registry is not None and model.set_mapped_relation(
            generation,
            relation.n,
            _source(relation),
            (relation.leq, relation.nn),
            registry,
            (*_relation_axes(relation), _ids(relation)),
        )
    model.set_relation(
        generation,
        relation.n,
        _source(relation),
        relation.leq,
        relation.nn,
        _ids(relation),
    )
    return True


def _install(program, model, registry):
    """Import structural changes, restored programs and completed bindings."""
    goal = program.active_objective
    reason = _fallback(program, goal)
    if reason is None:
        bounds = [i for i, c in enumerate(program.constraint_sets) if c.nn]
        model.commit(
            model.generation,
            registry,
            _sources(program),
            _goal(goal),
            bounds,
            (
                getattr(program.thetas, "_native", None)
                if program.n_thetas
                else None,
                _links(program),
            ),
        )
    return reason


def _extend(program, model, registry, appended, theta):
    """Change one column registry only when the prefix is still valid."""
    state = vars(program)
    if theta and "_numerical_fallback" not in state:
        intervals = getattr(program.thetas, "_native", None)
        return intervals is not None and model.append_theta(
            model.generation, intervals
        )
    if appended is not None and _append(program, model, registry, appended):
        state["_registered_width"] = program.n_variables
        return True
    return False


def commit(
    program, *, relation=None, objective=False, appended=None, theta=False
):
    """Register changes without forcing compilation or solver allocation."""
    vars(program).pop("_exact_axes", None)
    registry = getattr(program.variables, "_native", None)
    if registry is None:
        return
    state = vars(program)
    if "_numerical_model" not in state:
        state["_numerical_model"] = import_module("gana._native").Model()
        state.pop("_registered_width", None)
    model = state["_numerical_model"]
    _refresh_stale(program, model, relation, objective)
    try:
        if _extend(program, model, registry, appended, theta):
            return
        if _single(program, model, relation, objective):
            return
        reason = _install(program, model, registry)
    except OverflowError:
        reason = "wide"
    if reason:
        model.commit(
            model.generation,
            registry,
            None,
            (None, {}, 0),
            owners=(None, _links(program)),
        )
        state["_numerical_fallback"] = reason
    else:
        state.pop("_numerical_fallback", None)
        state["_registered_width"] = program.n_variables


def _edit_version(program, model, name):
    """A numerical P write advances its payload without changing old rows."""
    target = vars(program).get(name)
    if target is None:
        return None
    storage = vars(target).get("_native_storage")
    payload = (storage, storage.handle.version) if storage else None
    return model.generation, id(target), payload


def warn(program, callback, name):
    """Reject a stale outer replacement after a reentrant warning callback."""
    api = import_module("gana.backends.native.constraints")
    owner = api.numerical_model(program)
    before = _edit_version(program, owner, name)
    callback(name)
    if before != _edit_version(program, owner, name):
        message = "Program changed during replacement warning"
        raise RuntimeError(message)
