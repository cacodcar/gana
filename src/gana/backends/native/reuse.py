"""One optional, short-lived compilation per active program."""

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ..._native import SparseRows


@dataclass(eq=False)
class Compilation:
    """Keep only immutable compiler inputs, packed rows and one digest."""

    program: object
    inputs: tuple | None = None
    matrix: "SparseRows | None" = None
    fingerprint: tuple | None = None

    def clear(self):
        """Release the previous buffers before allocating a replacement."""
        self.inputs = self.matrix = self.fingerprint = None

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


@contextmanager
def reuse(program):
    """Keep transient state out of the model, including copies and pickles."""
    if current(program) is not None:
        yield program
        return
    entry = Compilation(program)
    token = _ACTIVE.set((*_ACTIVE.get(), entry))
    try:
        yield program
    finally:
        _ACTIVE.reset(token)
        # A copied execution context can outlive the block.
        entry.program = None
        entry.clear()
