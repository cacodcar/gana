"""One optional, short-lived compilation per active program."""

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ..._native import SparseRows
    from .._highs_reuse import DirectModel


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


@dataclass(eq=False)
class Compilation:
    """Own the packed matrix, one digest and optional solver state."""

    program: object
    solver: SolverSession | None = None
    inputs: tuple | None = None
    matrix: "SparseRows | None" = None
    fingerprint: tuple | None = None

    def clear(self):
        """Release the previous buffers before allocating a replacement."""
        self.inputs = self.matrix = self.fingerprint = None
        if self.solver is not None:
            self.solver.direct = None

    def compile(self, factory, batches, columns, omit_zeros):
        """Frozen AffineRows compare by identity, even for identical shapes."""
        key = (tuple(batches), columns, omit_zeros)
        if self.inputs != key:
            self.clear()
            self.matrix = factory(batches, columns, omit_zeros=omit_zeros)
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
