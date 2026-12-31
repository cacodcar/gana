"""Apply a complete native change set to a previously solved HiGHS model."""

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
from highspy import Highs, HighsModelStatus, HighsStatus

from ._highs_sparse import check_transfer, limits
from .native.export import _revision

if TYPE_CHECKING:
    from .._native import Formulation


def costs(_snapshot, changes):
    """Read the projected cost buffer in the order used at the last load."""
    return np.frombuffer(changes["cost"], dtype=float)


def _check_changes(model, changes):
    """Reject unsafe batches before changing even the first coefficient."""
    sides = [
        np.frombuffer(changes[key], dtype=float)
        for key in ("lower", "upper")
        if key in changes
    ]
    coefficients = np.fromiter(
        (value for _, _, value in changes["matrix"]), dtype=float
    )
    cost = np.frombuffer(changes.get("cost", b""), dtype=float)
    check_transfer(limits(model), sides, cost, coefficients)


@dataclass(eq=False)
class DirectModel:
    """Retain the accepted numerical revision until a whole batch succeeds."""

    model: Highs
    transfer: "Formulation | None"
    columns: np.ndarray
    tolerance: float | None = None

    def update(self, snapshot):
        """Return False when a clean transfer is needed for this solve."""
        if (
            self.transfer is None
            or self.model.getModelStatus() != HighsModelStatus.kOptimal
            or not snapshot.packed()
        ):
            return False
        proposed = _revision(snapshot)
        changes = self.transfer.changes(proposed)
        if changes is None:
            return False
        _check_changes(self.model, changes)
        # A partially applied update must never be reused.
        self.transfer = None
        try:
            if not self._apply(snapshot, changes):
                return False
        except (RuntimeError, ValueError, OverflowError):
            return False
        self.transfer = proposed
        return True

    def _apply(self, snapshot, changes):
        """Send edits in solver order. Stop at the first failed call."""
        ok = HighsStatus.kOk
        for edit in changes["matrix"]:
            if self.model.changeCoeff(*edit) != ok:
                return False
        if "lower" in changes:
            ids = np.frombuffer(changes["bound_columns"], dtype=np.int32)
            lo = np.frombuffer(changes["lower"], dtype=float)
            hi = np.frombuffer(changes["upper"], dtype=float)
            if self.model.changeColsBounds(len(ids), ids, lo, hi) != ok:
                return False
        if "cost" in changes:
            ids = np.frombuffer(changes["cost_columns"], dtype=np.int32)
            values = costs(snapshot, changes)
            if self.model.changeColsCost(len(ids), ids, values[ids]) != ok:
                return False
        offset = changes["offset"]
        return offset is None or self.model.changeObjectiveOffset(offset) == ok


def update(session, snapshot, tolerance=None):
    """Discard failed updates before the adapter transfers a new model."""
    previous = session.direct
    # A previously optimal basis may be infeasible at a tighter tolerance.
    if previous is not None and previous.tolerance != tolerance:
        return None
    if previous is not None and previous.update(snapshot):
        return previous
    if previous is not None and previous.transfer is None:
        session.direct = None
    return None
