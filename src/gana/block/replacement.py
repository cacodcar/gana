"""Whole-family edits retain declaration order and previous snapshots."""

import weakref

from ..backends.native.reuse import current
from ..sets.index import I
from ..sets.parameter import P
from ..sets.variable import V
from ..storage import parameters, symbols
from ..symbolic import parameters as symbolic


def _replace_index(program, name, old, new, warn):
    """Detach only the memberships contributed by this particular axis."""
    if "_program_token" in vars(new):
        message = "Replacing an index requires a fresh declaration"
        raise ValueError(message)
    warn(name)
    if not old.ordered:
        for item in old:
            if item is old:
                continue
            for pos in reversed(range(len(item.parent))):
                if item.parent[pos] is old:
                    del item.parent[pos], item.pos[pos]
    new.name, new._hash, new.n = name, hash(name), old.n
    vars(new)["_program_token"] = program._owner_token
    program.index_sets[old.n] = new
    program._populate_index(name, new)


def _replace_parameter(program, name, old, new, warn):
    """Validate the complete payload before retiring the former owner."""
    if new.sym:
        symbolic.validated_values(new)
    else:
        new._validated_values(collect=False)
    warn(name)
    if new.sym:
        new._program_ref = weakref.ref(program)
    else:
        parameters.register(new)
    new.name = new.name or old._registration_name
    program.parameter_sets[old.n] = new


def _check_prices(program, registry, old):
    """Price accounts retain column numbers after registration."""
    if not vars(program).get("unit_prices"):
        return
    bound: set[int] = set()
    for account, term in program.unit_prices.items():
        if isinstance(old, V):
            bound.update((account, term.quantity))
        else:
            bound.add(term.theta)
    if registry.references(old, bound):
        message = "Cannot replace a family used in a registered price"
        raise ValueError(message)


def _replace_symbols(program, name, old, new, warn):
    """Install a fresh generation so old expressions cannot follow new IDs."""
    variable = isinstance(new, V)
    if variable:
        new._implicit_index(1)
    bounds = None if variable else new._validated_bounds()
    registry = program.variables if variable else program.thetas
    _check_prices(program, registry, old)
    result, columns = registry.replacement(old, new)
    warn(name)
    new.name = (
        old._registration_name
        if variable
        else new._derived_name or old._registration_name
    )
    symbols.register(new, 0, bounds, columns=columns)
    if variable:
        new._generation = vars(old).get("_generation", 0) + 1
        program.variable_sets[old.n] = new
        program.variables, program.n_variables = result, len(result)
    else:
        new.birthed = True
        program.theta_sets[old.n] = new
        program.thetas, program.n_thetas = result, len(result)
    program._check_replaced_symbols = True
    # Equal widths can still refer to a different generation of decisions.
    cache = current(program)
    if cache is not None:
        cache.clear()


def replace_owner(program, name, old, new, warn):
    """Redirect root aliases together, leaving existing selections detached."""
    if isinstance(new, I):
        _replace_index(program, name, old, new, warn)
    else:
        program._check_update(old, new)
        if isinstance(new, P):
            _replace_parameter(program, name, old, new, warn)
        else:
            _replace_symbols(program, name, old, new, warn)
        new._program_token = program._owner_token
        new._registration_name, new.n = old._registration_name, old.n
        new._selection_owner = None
    vars(old)["_replaced"] = True
    old._program_token = object()
    for alias, value in vars(program).items():
        if value is old:
            object.__setattr__(program, alias, new)
    program.optimized = False
    return new
