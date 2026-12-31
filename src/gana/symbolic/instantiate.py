"""Build a numerical copy from the retained operands of a symbolic program."""

from copy import deepcopy
from importlib import import_module

from .. import _native
from ..backends.native import algebra
from ..operators.composition import _objective, inf
from ..sets.constraint import C
from ..sets.parameter import P
from ..storage import parameters as storage
from .modeling import SymbolicF
from .parameters import coefficient, input_id


class _Pending(Exception):
    """This expression still needs another registered input."""


def _parameter_result(source, owner):
    """Attach the declared index and display metadata to a Rust result."""
    return source._with_values(
        owner,
        constant=source._scalar(),
        tag=source.tag,
        mutable=source.mutable,
        ltx=vars(source).get("_bound_ltx", source._ltx),
    )


class _Binding:
    """Share one native binding and preserve Python result identities."""

    def __init__(self, program, inputs):
        assignments = [
            (input_id(source), inputs[id(source)]._native_storage.handle)
            for source in program.parameter_sets
            if id(source) in inputs
        ]
        self.graph = _native.Bindings(
            assignments, vars(program).get("_pending_bindings")
        )
        self.cache = inputs
        self.pending = False

    def __call__(self, value):
        if id(value) in self.cache:
            return self.cache[id(value)]
        if isinstance(value, P) and value.sym:
            data = self.graph.resolve(coefficient(value))
            if isinstance(data, list):
                raise _Pending
            result = _parameter_result(value, data)
        elif isinstance(value, SymbolicF):
            result = self._rows(value)
        else:
            return value
        self.cache[id(value)] = result
        return result

    def _rows(self, value):
        """Request a complete batch without visiting its operands."""
        if "_bound_domain" in vars(value):
            if not self.graph.validate_bounds(*value._bound_domain):
                raise _Pending
        batch = self.graph.resolve(value._formula)
        if isinstance(batch, list):
            raise _Pending
        return algebra._make(
            batch,
            value._formula_owners,
            ("packed", value._display_expr()),
            value._row_layout,
        )

    def resolved(self, value):
        """Leave an incomplete expression available for the next batch."""
        try:
            return self(value)
        except _Pending:
            self.pending = True
            return value


def _input(parameter, values):
    """A full assignment preserves the coordinates of an abstract leaf."""
    data = parameter._with_values(values, ltx=parameter._ltx)
    if len(data) != len(parameter) or values is None:
        message = f"Expected one value per coordinate of {parameter.name}"
        raise ValueError(message)
    data._validated_values(collect=False)
    storage.register(data)
    return data


def _inputs(program, values):
    """Check names and all numerical batches before changing any owner."""
    result = {}
    for name, payload in values.items():
        parameter = vars(program).get(name)
        if not isinstance(parameter, P) or not parameter.sym:
            message = f"Expected an unassigned parameter for {name}"
            raise ValueError(message)
        if "_calculation" in vars(parameter) or id(parameter) in result:
            message = f"Expected a distinct abstract declaration for {name}"
            raise ValueError(message)
        result[id(parameter)] = _input(parameter, payload)
    return result


def _parameters(program, binding):
    """Resolve derived parameters from the same captured input values."""
    for parameter in program.parameter_sets:
        if not parameter.sym:
            continue
        data = binding.resolved(parameter)
        if data is parameter:
            continue
        data._validated_values(collect=False)
        if "_native_storage" not in vars(data) or "_" not in vars(data):
            storage.register(data)
        # Keep the writable owner for publication. Subsequent binding and
        # partial binds retain a separate view pinned to this data revision.
        payload = data._native_storage
        payload.freeze().install(data)
        yield parameter, data, payload


def _rows(program, binding):
    """Prepare all affected rows and check their owners before committing."""
    for name in program.names_function_sets + program.names_constraint_sets:
        old = getattr(program, name)
        source = old.function if isinstance(old, C) else old
        if not isinstance(source, SymbolicF):
            continue
        new = binding.resolved(source)
        if new is source:
            continue
        program._check_expression_owners(new)
        if isinstance(old, C):
            new = C(new, leq=old.leq, nn=old.nn)
        yield name, old, new


def _objectives(program, binding):
    """Plan display slots without appending solve history."""
    named = set(program._function_slots)
    displays = (i for i in range(len(program.function_sets)) if i not in named)
    for slot, old in zip(displays, program.objectives, strict=True):
        if not isinstance(old.function, SymbolicF):
            continue
        declared = vars(old).get("_declared_expression", old.function)
        source = vars(old).get("_abstract_parameter", declared)
        resolved = binding.resolved(source)
        if resolved is source:
            continue
        if source is old.function:
            new = inf(resolved)
            vars(new)["sense"] = old.sense
        else:
            new = _objective(resolved, old.sense)
        new.n, new.pname = old.n, old.pname
        vars(new)["_display_function"] = new.function
        yield slot, old, new


def bind(program, values):
    """Check all dependent operations before changing any registration."""
    inputs = _inputs(program, values)
    binding = _Binding(program, inputs)
    parameters = list(_parameters(program, binding))
    rows = list(_rows(program, binding))
    objectives = list(_objectives(program, binding))
    # Subsequent edits must not change an earlier, partially bound row.
    if binding.pending:
        vars(program)["_pending_bindings"] = binding.graph
        resolved = vars(program).setdefault("_bound_symbols", set())
        for parameter, _, _ in parameters:
            if id(parameter) in inputs:
                resolved.add(parameter._registration_name)
    else:
        vars(program).pop("_pending_bindings", None)
        vars(program).pop("_bound_symbols", None)
    for owner, data, payload in parameters:
        program._replace_parameter_mode(owner, data, payload)
        vars(owner).pop("_program_ref", None)
        vars(owner).pop("_input_id", None)
    for name, old, new in rows:
        replace = (
            program.replace_constraint
            if isinstance(old, C)
            else program.replace_function
        )
        replace(old, new, name=name)
        object.__setattr__(program, name, new)
    _install_objectives(program, objectives)
    program._abstract_declarations = (
        next(program._symbolic_references(), None) is not None
    )
    import_module("gana.backends.native.registration").commit(program)


def _install_objectives(program, objectives):
    """Retain names and ensure only the active objective owns variables."""
    for slot, old, new in objectives:
        program.function_sets[slot] = new.function
        program.objectives[old.n] = new
        for name, value in vars(program).items():
            if value is old:
                object.__setattr__(program, name, new)
        if new is program.active_objective:
            old.unregister_variables()
            new.update_variables()


def instantiate(source, values):
    """Return an independent program with the supplied inputs resolved."""
    program = deepcopy(source)
    bind(program, values)
    return program
