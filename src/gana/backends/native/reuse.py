"""One optional, short-lived compilation per active program."""

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from array import array

    from ..._native import Formulation, SparseRows
    from .._highs_reuse import DirectModel
    from .export import ColumnLayout


@dataclass(eq=False)
class SolverSession:
    """Retain one solver slot for this block, independent of solutions."""

    slot: int | None = None
    direct: "DirectModel | None" = None

    def register(self, program, model):
        """Keep earlier history and any intervening reduced programs intact."""
        if self.direct is not None and self.direct.model is not model:
            self.direct = None
        if self.slot is None:
            self.slot = program.n_formulations
            program._register_formulation(model)
        else:
            # The most recently inserted formulation is the public latest.
            program.formulations.pop(self.slot)
            program.formulations[self.slot] = model


@dataclass(frozen=True, slots=True)
class Fingerprint:
    """Separate the column and objective digest from the completed result."""

    matrix: "SparseRows"
    header: bytes
    senses: str
    rows: "range | array"
    result: str

    def matches(self, snapshot, header):
        """The row buffer and its selected ordering must both be current."""
        return (
            self.matrix is snapshot.compiled
            and self.header == header
            and self.senses == snapshot.senses
            and self.rows == snapshot.rows
        )


@dataclass(eq=False)
class Projection:
    """One generation of paired sparse axes and detached export metadata."""

    revision: "Formulation"
    matrix: "SparseRows"
    theta: "SparseRows | None"
    layout: tuple | None = None
    filtered: "SparseRows | None" = None
    previous: "SparseRows | None" = None

    def axis(self, theta, omit_zeros=False):
        """Expose the exact declared matrix, or a requested zero-free view."""
        if theta:
            if self.theta is None:
                return self.revision.empty_parameters()
            return self.theta.without_zeros() if omit_zeros else self.theta
        if not omit_zeros:
            return self.matrix
        if self.filtered is None:
            self.filtered = self.matrix.without_zeros(self.previous)
            self.previous = None
        return self.filtered

    def metadata(self):
        """Read the labels and exact costs only for a requested export."""
        if self.layout is None:
            self.layout = self.revision.metadata()
        return self.layout


@dataclass(eq=False)
class Compilation:
    """Own the packed matrix, one digest and optional solver state."""

    program: object
    solver: SolverSession | None = None
    matrix: "SparseRows | None" = None
    fingerprint: Fingerprint | None = None
    columns: "ColumnLayout | None" = None

    generation: tuple | None = None
    projection: Projection | None = None

    def read(self, model):
        """Reuse wrappers only for this owner and its committed generation."""
        key = model, model.generation
        if self.generation == key:
            return self.projection
        result = model.projection()
        if result is None:
            self.clear()
            return None
        projected = Projection(*result)
        previous = self.projection
        if previous is not None:
            if projected.matrix.same_matrix(previous.matrix):
                projected.matrix = previous.matrix
                projected.filtered = previous.filtered
            elif projected.matrix.same_structure(previous.matrix):
                projected.previous = previous.filtered
            if projected.revision.shares_layout(previous.revision):
                projected.layout = previous.layout
        if self.matrix is not projected.matrix:
            self.clear(
                keep_layout=self.matrix is not None
                and projected.matrix.same_structure(self.matrix)
            )
        self.generation = key
        self.projection = projected
        self.matrix = projected.matrix
        return projected

    def clear(self, *, keep_layout=False):
        """Keep column and solver state only for a proven layout refresh."""
        self.generation = self.projection = None
        self.matrix = self.fingerprint = None
        if keep_layout:
            return
        self.columns = None
        if self.solver is not None:
            self.solver.direct = None


_ACTIVE: ContextVar[tuple[Compilation, ...]] = ContextVar(
    "gana_compilations", default=()
)


def current(program) -> Compilation | None:
    """Use object identity, independent of program names and equality."""
    for entry in _ACTIVE.get():
        if entry.program is program:
            return entry
    return None


def session(program) -> SolverSession | None:
    """Only an explicitly enabled block may replace a solver model."""
    entry = current(program)
    return None if entry is None else entry.solver


@contextmanager
def reuse(program, *, solver, keep_formulations):
    """Keep transient state out of the model, including copies and pickles."""
    if not isinstance(solver, bool) or not isinstance(keep_formulations, bool):
        message = "solver and keep_formulations must be bools"
        raise TypeError(message)
    live = solver and not keep_formulations
    outer = current(program)
    if outer is not None:
        if (solver or keep_formulations) and live != (
            outer.solver is not None
        ):
            message = "Nested reuse blocks cannot change solver retention"
            raise ValueError(message)
        yield program
        return
    entry = Compilation(program, SolverSession() if live else None)
    token = _ACTIVE.set((*_ACTIVE.get(), entry))
    try:
        yield program
    finally:
        _ACTIVE.reset(token)
        # A copied execution context can outlive the block.
        entry.program = None
        entry.clear()
