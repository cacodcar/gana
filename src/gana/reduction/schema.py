"""Detach declaration metadata without traversing solution or solver graphs."""

from copy import deepcopy

from .._native import MemberTable
from ..backends.native.constraints import numerical_model
from ..indexing.coordinates import CoordinateOwner, Positions
from ..sets.theta import T
from ..sets.variable import V
from ..storage.parameters import ParameterStorage
from ..storage.symbols import SymbolRegistry, SymbolStorage
from .families import Families


def coordinates(source, memo):
    """Detach compact axes while keeping Python coordinate identities local."""
    if not isinstance(source, Positions):
        return deepcopy(tuple(source), memo)
    if id(source) in memo:
        return memo[id(source)]
    if id(source.owner) not in memo:
        owner = object.__new__(CoordinateOwner)
        owner.atoms, owner.tokens = deepcopy(
            (source.owner.atoms, source.owner.tokens),
            memo,
        )
        owner.handle = source.owner.handle.detached()
        memo[id(source.owner)] = owner
    owner = memo[id(source.owner)]
    if source.handle is source.owner.handle:
        positions = Positions(owner)
    else:
        positions = Positions(owner, source.handle.freeze())
    memo[id(source)] = positions
    return positions


def flags(program):
    """Read per-coordinate edits without requesting variable wrappers."""
    program._require_numerical_formulation("flags")
    native = numerical_model(program).flags()
    if native is not None:
        return native
    if not isinstance(program.variables, SymbolRegistry):
        return bytes(
            v.nn | (v.itg << 1) | (v.bnr << 2) for v in program.variables
        )
    result = bytearray(len(program.variables))
    for root in program.variable_sets:
        data = root._symbol_storage
        ends = [*data.template_starts[1:], len(root)]
        for pos, start in enumerate(data.template_starts):
            args = data.templates[pos]["args"]
            end = ends[pos]
            first = data.positions.handle.number(start) if end > start else 0
            stop = first + end - start
            result[first:stop] = bytes([_flag(args)]) * (end - start)
        for pos, state in data.states.items():
            result[data.positions.handle.number(pos)] = _flag(state)
    return bytes(result)


def _flag(state):
    """Keep domain bit order consistent with native bound intersection."""
    return (
        int(state["nn"]) | (int(state["itg"]) << 1) | (int(state["bnr"]) << 2)
    )


def _owner(child, source, positions, memo):
    """Install a fresh declaration without invoking source registrations."""
    name = source._registration_name
    root = T() if isinstance(source, T) else V(**source.args)
    root.index = deepcopy(source.index, memo)
    root.name = source.name
    root.tag, root._ltx = source.tag, source._ltx
    root.mutable = source.mutable
    root.n_splices = source.n_splices
    if isinstance(root, T):
        root.birthed = True
        root.n = child.n_theta_sets
        child.names_theta_sets.append(name)
        child.theta_sets.append(root)
        child.n_theta_sets += 1
    else:
        root.n = child.n_variable_sets
        child.names_variable_sets.append(name)
        child.variable_sets.append(root)
        child.n_variable_sets += 1
    child._bind_element(name, root)
    object.__setattr__(child, name, root)
    storage = SymbolStorage(root, positions)
    storage.install(root)
    memo[id(source)] = root
    memo[id(source._symbol_storage)] = storage
    return root


def _copy_owner(child, root, memo, positions=None):
    """Copy each owner once, even across interleaved growth spans."""
    src = root._symbol_storage
    if positions is None:
        positions = coordinates(src.positions, memo)
    new = _owner(child, root, positions, memo)
    dst = new._symbol_storage
    dst.template_starts = src.template_starts.copy()
    dst.templates = deepcopy(src.templates, memo)
    if isinstance(root, V):
        for pos, state in src.states.items():
            _restore_domain(dst, pos, state)


def _replicate(child, roots, registry, destination, memo):
    """Restore declaration order independently of column growth order."""
    for root in roots:
        _copy_owner(child, root, memo)
    previous = 0
    for root, start, end in registry.records():
        destination.add(memo[id(root)], start, count=end - previous)
        previous = end
    return previous


def _restore_domain(storage, position, state):
    """Keep member-specific declarations without copying old memberships."""
    item = storage.member(position)
    vars(item).update(nn=state["nn"], itg=state["itg"], bnr=state["bnr"])


def _families(child, source, memo, removed):
    """Keep original labels separate from the renumbered decision owners."""
    for root in source.variable_sets:
        original = coordinates(root._symbol_storage.positions, memo)
        start = original.handle.number(0)
        if start in removed.blocks:
            continue
        positions = original
        if start != len(child.variables):
            owner = object.__new__(CoordinateOwner)
            owner.atoms, owner.tokens = (
                original.owner.atoms,
                original.owner.tokens,
            )
            owner.handle = MemberTable.numbered(
                original.handle.cartesian_axes(), len(child.variables)
            )
            positions = Positions(owner)
        _copy_owner(child, root, memo, positions)
        child.variables.add(memo[id(root)])
    return len(child.variables)


def _survivors(child, source, memo, removed):
    """Rebuild just the surviving coordinates with dense column numbers."""
    numbering = {
        j: i
        for i, j in enumerate(
            j for j in range(source.n_variables) if j not in removed
        )
    }
    for root in source.variable_sets:
        _subset(root, numbering, child, memo)
    _surviving_spans(source.variables, child.variables, numbering, memo)
    return len(numbering)


def _surviving_spans(source, target, numbering, memo):
    """Growth can interleave coordinates from multiple decision families."""
    starts: dict[int, int] = {}
    first = 0
    for root, _, end in source.records():
        count = sum(j in numbering for j in range(first, end))
        first = end
        if count:
            pos = starts.get(id(root), 0)
            target.add(memo[id(root)], pos, count=count)
            starts[id(root)] = pos + count


def _subset(root, numbering, child, memo):
    """Trim only the coordinates that have a reconstruction rule."""
    data = root._symbol_storage
    pairs = [(i, data.positions.handle.number(i)) for i in range(len(root))]
    kept = [(i, numbering[j]) for i, j in pairs if j in numbering]
    if not kept:
        return
    keys = deepcopy([data.positions.key(i) for i, _ in kept], memo)
    positions = Positions.create(keys, [j for _, j in kept])
    new = _owner(child, root, positions, memo)
    for pos, (i, _) in enumerate(kept):
        state = data.states.get(i, data.template(i)["args"])
        _restore_domain(new._symbol_storage, pos, state)


def _inputs(source, child, memo):
    """Copy indices and mutable data without copying model histories."""
    for parameter in source.parameter_sets:
        storage = parameter.__dict__.get("_native_storage")
        if storage is not None:
            keys = coordinates(storage.positions, memo)
            memo[id(storage)] = ParameterStorage(keys, storage.handle.values())
    for key in (
        "index_sets",
        "indices",
        "names_index_sets",
        "names_indices",
        "n_index_sets",
        "n_index_elements",
        "names_parameter_sets",
        "parameter_sets",
        "n_parameter_sets",
    ):
        object.__setattr__(child, key, deepcopy(getattr(source, key), memo))
    for name in (
        *source.names_index_sets,
        *source.names_indices,
        *source.names_parameter_sets,
    ):
        if (
            name in source.names_constraint_sets
            or name in source.names_variable_sets
        ):
            continue
        object.__setattr__(child, name, deepcopy(getattr(source, name), memo))
    child.names.extend(source.names_index_sets)
    child.names.extend(source.names_parameter_sets)


def declarations(source, child, report):
    """Copy only registered inputs needed to inspect or solve the result."""
    source._require_numerical_formulation("declarations")
    memo = {id(source._owner_token): child._owner_token}
    _inputs(source, child, memo)
    child.n_thetas = _replicate(
        child, source.theta_sets, source.thetas, child.thetas, memo
    )
    if isinstance(report.substitutions, Families):
        child.n_variables = _families(
            child, source, memo, report.substitutions
        )
    elif report.substitutions:
        child.n_variables = _survivors(
            child, source, memo, report.substitutions
        )
    else:
        child.n_variables = _replicate(
            child,
            source.variable_sets,
            source.variables,
            child.variables,
            memo,
        )
    for root in source.variable_sets:
        data = root._symbol_storage
        report.labels.append((root.name, coordinates(data.positions, memo)))
    for name, item in vars(source).items():
        if isinstance(item, (V, T)) and id(item) in memo:
            object.__setattr__(child, name, memo[id(item)])
    child.unit_prices.update(source.__dict__.get("unit_prices", {}))
    return memo
