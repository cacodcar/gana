"""Build a numerical copy from the retained operands of a symbolic program."""

import operator
from copy import deepcopy
from importlib import import_module

from ..backends.native.relations import scale
from ..operators.composition import _objective, inf
from ..operators.sigma import sigma
from ..sets.cases import FCase
from ..sets.constraint import C
from ..sets.parameter import P
from ..storage import parameters as storage
from .modeling import SymbolicF
from .plan import bind_coefficients

_BINARY = {
    "add": operator.add,
    "sub": operator.sub,
    "mul": operator.mul,
    "div": operator.truediv,
}


class _Pending(Exception):
    """This expression still needs another registered input."""


def _sources(value):
    """Describe the operands without performing any numerical operations."""
    if value.parent is not None:
        return (value.parent,)
    if value._source is not None:
        return (value._source[0],)
    if value.case == FCase.SUM:
        return (value.issumhow[0],)
    if "_bound_domain" in vars(value):
        plan = value._bound_domain[0]
        return plan.lower, plan.upper
    return value.one, value.two


def _order(root, cache):
    """Send unbound expression dependencies once, including shared nodes."""
    nodes, graph = {}, []
    todo = [root]
    while todo:
        value = todo.pop()
        key = id(value)
        if key in nodes or key in cache:
            continue
        nodes[key] = value
        operands = [
            x
            for x in _sources(value)
            if isinstance(x, SymbolicF) and id(x) not in cache
        ]
        graph.append((key, list(map(id, operands))))
        todo.extend(operands)
    order = import_module("gana._native").binding_order(id(root), graph)
    return (nodes[key] for key in order)


def _affine(value, left, right):
    """Bind a relation or create a new batch from two captured layouts."""
    if "_relation_inequality" in vars(value):
        source, parameter = (left, right) if value.div else (right, left)
        return scale(source, parameter, value._relation_inequality, value.div)
    op = value._symbolic_expr.op
    if op == "div":
        return scale(left, right, False, True)
    algebra = import_module("gana.backends.native.algebra")
    result = algebra.try_build(left, right, **{op: True})
    if result is not None:
        return result
    return _BINARY[op](left, right)


class _Binding:
    """Bind each shared node exactly once, preserving public aliases."""

    def __init__(self, inputs):
        self.cache = inputs
        self.pending = False

    def __call__(self, value):
        if id(value) in self.cache:
            return self.cache[id(value)]
        if isinstance(value, P) and value.sym:
            if "_calculation" not in vars(value):
                raise _Pending
            result = bind_coefficients(value, self.cache)
            if result is None:
                op, operands = vars(value)["_calculation"]
                result = op(*(self(x) for x in operands))
            self.cache[id(value)] = result
            return result
        if isinstance(value, SymbolicF):
            for node in _order(value, self.cache):
                self.cache[id(node)] = self._bind(node)
            return self.cache[id(value)]
        return value

    def resolved(self, value):
        """Leave an incomplete expression available for the next batch."""
        try:
            return self(value)
        except _Pending:
            self.pending = True
            return value

    def _bind(self, value):
        """Project public handles in the dependency order computed by Rust."""
        if value.parent is not None:
            return self(value.parent)[value.pos]
        if value._source is not None:
            source, positions = value._source
            numeric = self(source)
            return -numeric if positions is None else numeric(*value.index)
        if value.case == FCase.SUM:
            source, over, position = value.issumhow
            return sigma(self(source), over, position)
        if "_bound_domain" in vars(value):
            plan, variable, relation = value._bound_domain
            return plan.bind(variable, relation, self)
        return _affine(value, self(value.one), self(value.two))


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
        if not isinstance(data, P):
            data = P(_=data)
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
        source = vars(old).get("_abstract_parameter", old.function)
        resolved = binding.resolved(source)
        if resolved is source:
            continue
        if source is old.function:
            new = inf(resolved)
            new.sense = old.sense
        else:
            new = _objective(resolved, old.sense)
        new.n, new.pname = old.n, old.pname
        vars(new)["_display_function"] = new.function
        yield slot, old, new


def bind(program, values):
    """Check all dependent operations before changing any registration."""
    prior = vars(program).get("_pending_inputs", ())
    inputs = _inputs(program, values)
    inputs.update((id(owner), data) for owner, data in prior)
    binding = _Binding(inputs)
    parameters = list(_parameters(program, binding))
    rows = list(_rows(program, binding))
    objectives = list(_objectives(program, binding))
    # Subsequent edits must not change an earlier, partially bound row.
    if binding.pending:
        vars(program)["_pending_inputs"] = (
            *prior,
            *((p, d) for p, d, _ in parameters),
        )
    else:
        vars(program).pop("_pending_inputs", None)
    for owner, data, payload in parameters:
        program._replace_parameter_mode(owner, data, payload)
        vars(owner).pop("_program_ref", None)
    for name, old, new in rows:
        replace = (
            program.replace_constraint
            if isinstance(old, C)
            else program.replace_function
        )
        replace(old, new, name=name)
        object.__setattr__(program, name, new)
    _install_objectives(program, objectives)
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
