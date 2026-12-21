"""Update costs on a compatible, previously solved HiGHS model."""

from dataclasses import dataclass

import numpy as np
from highspy import Highs, HighsModelStatus, HighsStatus

from ._highs_sparse import costs


def _structure(snapshot):
    """Capture everything that determines solver rows, IDs and domains."""
    bounds = snapshot.bounds
    return (
        snapshot.compiled,
        snapshot.rows[:],
        snapshot.senses,
        snapshot.prefixes,
        "".join(snapshot.kinds),
        bytes(snapshot.nonnegative),
        bounds.fingerprint("") if bounds is not None else None,
    )


@dataclass(eq=False)
class DirectModel:
    """Retain the column map and cost vector for one loaded model."""

    model: Highs
    structure: tuple
    columns: np.ndarray
    cost: np.ndarray
    fingerprint: str

    @classmethod
    def capture(cls, model, snapshot, data, fingerprint):
        """Retain only the inputs needed for subsequent cost updates."""
        return cls(
            model,
            _structure(snapshot),
            data["columns"],
            data["cost"],
            fingerprint,
        )

    def update(self, snapshot, fingerprint):
        """Return False when a clean transfer is needed for this solve."""
        if self.model.getModelStatus() != HighsModelStatus.kOptimal:
            return False
        if self.structure != _structure(snapshot):
            return False
        if fingerprint != self.fingerprint:
            if not self._costs(snapshot):
                return False
            self.fingerprint = fingerprint
        return self._offset(float(snapshot.constant))

    def _costs(self, snapshot):
        """Use solver positions for edits, even with omitted or integer IDs."""
        values = costs(snapshot, snapshot.selected)
        changed = np.flatnonzero(values != self.cost).astype(np.int32)
        if changed.size:
            status = self.model.changeColsCost(
                len(changed), changed, values[changed]
            )
            if status != HighsStatus.kOk:
                return False
        self.cost = values
        return True

    def _offset(self, value):
        """Changing just the constant needs no edits to the cost vector."""
        _, previous = self.model.getObjectiveOffset()
        return previous == value or (
            self.model.changeObjectiveOffset(value) == HighsStatus.kOk
        )


def update(session, snapshot, fingerprint):
    """Discard failed updates before the adapter transfers a new model."""
    previous = session.direct
    session.direct = None
    if previous is not None and previous.update(snapshot, fingerprint):
        session.direct = previous
    return session.direct
