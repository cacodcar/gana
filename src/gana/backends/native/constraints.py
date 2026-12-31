"""Immutable native constraint batches with deferred scalar bookkeeping."""

from contextvars import ContextVar
from importlib import import_module
from inspect import signature

from ...sets.cases import FCase
from ...sets.constraint import C
from ...sets.readonly import freeze
from .algebra import NativeRows, capture
from .reuse import Projection, current
from .theta import (
    bind_rows,
    has_thetas,
    register_columns,
    variable_owners,
)

_CONSTRAINT_ARGUMENTS = signature(C.__init__)
_REGISTERING = ContextVar("gana_constraint_registration", default=False)


def supported(function, parent=None):
    """Keep the immutable batch authoritative after any public read."""
    return parent is None and isinstance(function, NativeRows)


def _negative_variable(function):
    """Recognize the legacy nonnegativity case without asking for F.case."""
    recipe = function._native_recipe
    return recipe[0] == "binary" and recipe[3].get("case") == FCase.NEGVAR


class _Links:
    """Identity-ordered pending memberships, including unhashable relations."""

    def __init__(self, items=()):
        self._items = {id(item): item for item in items}

    def __iter__(self):
        return iter(self._items.values())

    def __bool__(self):
        return bool(self._items)

    def add(self, item):
        self._items[id(item)] = item

    def discard(self, item):
        self._items.pop(id(item), None)

    def last(self):
        return next(reversed(self._items.values()))

    def __getstate__(self):
        return tuple(self)

    def __setstate__(self, items):
        self._items = {id(item): item for item in items}


def _links(owner):
    """Upgrade ordered lists when reading a previously saved program."""
    pending = vars(owner).get("constraint_links", ())
    if not isinstance(pending, _Links):
        pending = vars(owner)["constraint_links"] = _Links(pending)
    return pending


class NativeConstraint(C):
    """One owner for a batch; legacy C members are constructed on demand."""

    function: NativeRows

    def __init__(self, *args, **kwargs):
        """
        Validate the unchanged C signature before capturing batch metadata.
        """
        bound = _CONSTRAINT_ARGUMENTS.bind(self, *args, **kwargs)
        bound.apply_defaults()
        self._initialize(bound.arguments)
        freeze(self)

    def _initialize(self, options):
        """Capture relation metadata without accessing expression members."""
        function, leq, nn = (options[key] for key in ("function", "leq", "nn"))
        self.function = capture(function)
        self.leq, self.nn = leq, nn or (leq and _negative_variable(function))
        self.parent, self.pos = options["parent"], options["pos"]
        self.n, self.pname, self.category = None, None, options["category"]
        self.args = {"leq": leq, "nn": nn}
        self.binding, self.cons_by_pos = False, {}
        self._native_registered = False
        self._native_variable_owners = variable_owners(function)

    def __getattr__(self, name):
        """Replay compatibility fields while guarding incomplete unpickles."""
        if "function" not in self.__dict__ or name.startswith(
            ("_native", "_legacy", "__", "_repr_", "_ipython_"),
        ):
            raise AttributeError(name)
        return getattr(self._materialize(), name)

    def __len__(self):
        """Count rows without creating expression or variable wrappers."""
        return len(self.function)

    def __getitem__(self, position):
        """Project one row or a slice without filling untouched siblings."""
        if "_legacy_cache" in self.__dict__:
            return self._legacy_cache[position]
        return import_module("gana.backends.native.constraint_rows").read(
            self,
            position,
        )

    def __iter__(self):
        """Create rows incrementally while preserving their identities."""
        if "_legacy_cache" in self.__dict__:
            return iter(self._legacy_cache)
        return import_module("gana.backends.native.constraint_rows").iterate(
            self,
        )

    def __getstate__(self):
        """Finish an exposed graph before serializing aliases or row guards."""
        if self.__dict__.get("_native_rows") or self.__dict__.get(
            "_native_linked_members",
        ):
            # Even an empty query exposes owner lists. Finish before copying
            # this state so owner serialization cannot add unseen row aliases.
            self._materialize()
        state = self.__dict__.copy()
        state.pop("_native_membership", None)
        return state

    def _materialize(self):
        """
        Restore stable row identities, metadata and existing registrations.
        """
        if "_legacy_cache" not in self.__dict__:
            self._legacy_pending = True
            try:
                self._replay_rows()
            finally:
                self.__dict__.pop("_legacy_pending", None)
        return self._legacy_cache

    def _replay_rows(self):
        """Restore rows and bindings in one guarded transaction."""
        projected = import_module("gana.backends.native.constraint_rows")
        legacy = C(self.function._materialize(), leq=self.leq, nn=self.nn)
        self._legacy_cache = legacy
        start = self.__dict__.get("_native_number_start")
        for position, row in enumerate(legacy):
            row.parent = self
            row.category = self.__dict__.get("_native_row_category", "General")
            if start is not None:
                row.n = start + position
        projected.adopt(self)
        if self._native_registered:
            if has_thetas(self.function):
                bind_rows(legacy)
            self._register_legacy()

    def _register_legacy(self):
        """
        Replay earlier links first, avoiding recursive later registrations.
        """
        token = _REGISTERING.set(True)
        try:
            self._materialize_predecessors()
            self._detach_links()
            import_module("gana.backends.native.membership").replay(self)
        finally:
            _REGISTERING.reset(token)

    def _materialize_predecessors(self):
        """
        Preserve cons_by insertion order across overlapping variable owners.
        """
        for owner in self._native_variable_owners:
            for item in tuple(owner.__dict__.get("constraint_links", ())):
                if item is self:
                    break
                item._materialize()

    def _detach_links(self):
        """Remove pending links before legacy registration can recurse."""
        for owner in self._native_variable_owners:
            _links(owner).discard(self)

    def _repeat(self):
        """Combine only adjacent registrations with untouched member links."""
        if self.__dict__.get("_native_rows"):
            return False
        for owner in self._native_variable_owners:
            links = _links(owner)
            if not links or links.last() is not self:
                return False
        self._native_repeats = vars(self).get("_native_repeats", 1) + 1
        return True

    def update_variables(self):
        """
        Keep owner links until scalar metadata requires compatibility rows.
        """
        if self._native_registered and "_legacy_cache" not in self.__dict__:
            # The same occurrence can occupy multiple declaration slots.
            # Already exposed links must grow in their original order.
            if self._repeat():
                return
            for owner in self._native_variable_owners:
                materialize_member_constraints(owner)
            self._materialize()
        self._native_registered = True
        if has_thetas(self.function):
            register_columns(self.function)
        if "_legacy_cache" in self.__dict__:
            if has_thetas(self.function):
                bind_rows(self._legacy_cache)
            C.update_variables(self)
            return
        self._link_owners()

    def _link_owners(self):
        """Append each pending link before refreshing exposed memberships."""
        for owner in self._native_variable_owners:
            _links(owner).add(self)
        # A previously returned cons_by list must observe new registrations.
        if self.__dict__.get("_native_rows"):
            self._materialize()
        elif any(owner.states for owner in self._native_variable_owners):
            import_module("gana.backends.native.membership").refresh(self)

    def unregister_variables(self):
        """
        Remove pending links or existing scalar registrations by identity.
        """
        self._detach_links()
        if "_legacy_cache" in self.__dict__:
            C.unregister_variables(self)
        elif self.__dict__.get("_native_linked_members"):
            import_module("gana.backends.native.membership").unregister(self)
        self._native_registered = False
        self.__dict__.pop("_native_repeats", None)

    def categorize(self, category):
        """
        Defer propagation to rows unless they have already been requested.
        """
        self.category = category
        self._native_row_category = category
        if "_legacy_cache" in self.__dict__:
            C.categorize(self, category)
        for row in self.__dict__.get("_native_rows", {}).values():
            row.__dict__["category"] = category


def materialize_member_constraints(owner, member=None):
    """Resolve requested memberships, or finish owner bookkeeping for edits."""
    if _REGISTERING.get():
        return
    if member is not None:
        import_module("gana.backends.native.membership").read(member)
        return
    for constraint in tuple(owner.__dict__.get("constraint_links", ())):
        constraint._materialize()


def projection(program, *, use_cache=True):
    """Read one accepted numerical revision without enumerating its inputs."""
    owner = numerical_model(program)
    # Read-only diagnostics must not replace an active solver session.
    cache = current(program) if use_cache else None
    try:
        if cache is not None:
            return cache.read(owner)
        result = owner.projection()
        return None if result is None else Projection(*result)
    except OverflowError:
        if cache is not None:
            cache.clear()
        return None


def compile_program(program, *, theta=False, omit_zeros=False):
    """Return a declaration axis, preserving explicit zeros by default."""
    program._require_numerical_formulation("native constraint compilation")
    projected = projection(program)
    if projected is None:
        return None
    return projected.axis(theta, omit_zeros)


def numerical_model(program):
    """Own one committed numerical graph, independent of solver lifetime."""
    state = vars(program)
    if "_numerical_model" not in state:
        state["_numerical_model"] = import_module("gana._native").Model()
        import_module("gana.backends.native.registration").commit(program)
    return state["_numerical_model"]


def parametric_rows(program):
    """Read A, b, F and equality flags together in solver row order.

    Each owner belongs to one space. Anonymous theta slots are resolved
    only after registration. Integer sums outside the native range retain
    the public matrix behavior.
    """
    program._require_numerical_formulation("parametric rows")
    pair = parametric_pair(program)
    if pair is not None:
        a, f, labels = pair
        flags = [label == "=" for label in labels]
        return a.dense(), a.rhs(), f.dense(), flags
    return program.A, program.B, program.F, [row.eq for row in program.cons()]


def parametric_pair(program):
    """Preserve the shared RHS allocation until a solver requests buffers."""
    projected = projection(program)
    if projected is None:
        return None
    return projected.matrix, projected.axis(True), projected.revision.senses()


def row_layout(program):
    """Describe entire families without inspecting individual constraints."""
    return _layout(program.constraint_sets, program.n_constraints)


def _layout(sets, height):
    """Keep row ranges and family order on the same declaration layout."""
    return import_module("gana._native").RowLayout(
        [(len(c), bool(c.leq), bool(c.nn)) for c in sets], height
    )


def _ordered_sets(sets):
    """Match inequalities, equalities and explicit nonnegativity row groups."""
    layout = _layout(sets, sum(map(len, sets)))
    return [sets[i] for i, _, _ in layout.groups()]


def _compilable(constraint):
    """Reading a compatibility view cannot invalidate a native batch."""
    return isinstance(constraint, NativeConstraint)
