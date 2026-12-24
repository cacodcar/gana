"""One optional, short-lived compilation per active program."""

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from array import array

    from ..._native import SparsePlan, SparseRows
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
class Compilation:
    """Own the packed matrix, one digest and optional solver state."""

    program: object
    solver: SolverSession | None = None
    inputs: tuple | None = None
    plan: "SparsePlan | None" = None
    matrix: "SparseRows | None" = None
    fingerprint: Fingerprint | None = None
    columns: "ColumnLayout | None" = None

    def clear(self, *, keep_layout=False):
        """Keep column and solver state only for a proven layout refresh."""
        self.inputs = self.plan = self.matrix = self.fingerprint = None
        if keep_layout:
            return
        self.columns = None
        if self.solver is not None:
            self.solver.direct = None

    def compile(self, factory, batches, columns, omit_zeros):
        """Reuse an exact hit or refresh only proven coefficient edits."""
        key = (tuple(batches), columns, omit_zeros)
        if self.inputs == key:
            return self.matrix
        plan = None
        try:
            if self.plan and self.inputs and self.inputs[1:] == key[1:]:
                plan = self.plan.refresh(batches)
        finally:
            # The solver may be several successful refreshes behind.
            self.clear(keep_layout=plan is not None)
        self.plan = plan or factory(batches, columns, omit_zeros)
        self.matrix = self.plan.matrix()
        self.inputs = key
        return self.matrix


_ACTIVE: ContextVar[tuple[Compilation, ...]] = ContextVar(
    "gana_compilations", default=()
)


def current(program) -> Compilation | None:
    """Use object identity, independent of program names and equality."""
    for entry in _ACTIVE.get():
        if entry.program is program:
            return entry
    return None


def columns_for(matrix) -> "ColumnLayout | None":
    """Resolve labels lazily without keeping a session on an export."""
    for entry in _ACTIVE.get():
        if entry.matrix is matrix:
            return entry.columns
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
