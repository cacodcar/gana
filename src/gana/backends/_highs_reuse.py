"""Apply a complete native change set to a previously solved HiGHS model."""

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
from highspy import Highs, HighsModelStatus, HighsStatus

from ._highs_sparse import check_bounds, check_costs
from .native.export import _revision

if TYPE_CHECKING:
    from .._native import Formulation


def costs(_snapshot, changes):
    """Read the projected cost buffer in the order used at the last load."""
    return np.frombuffer(changes["cost"], dtype=float)


def _check_changes(model, changes):
    """Reject unsafe batches before changing even the first coefficient."""
    if "lower" in changes:
        check_bounds(
            model,
            np.frombuffer(changes["lower"], dtype=float),
            np.frombuffer(changes["upper"], dtype=float),
        )
    if "cost" in changes:
        check_costs(model, np.frombuffer(changes["cost"], dtype=float))
    if changes["matrix"]:
        small = model.getOptionValue("small_matrix_value")[1]
        large = model.getOptionValue("large_matrix_value")[1]
        for _, _, value in changes["matrix"]:
            if value and not small < abs(value) < large:
                message = (
                    "HiGHS requires nonzero matrix coefficients with "
                    f"magnitude between {small:g} and {large:g} (exclusive). "
                    "Rescale the formulation."
                )
                raise ValueError(message)


@dataclass(eq=False)
class DirectModel:
    """Retain the accepted numerical revision until a whole batch succeeds."""

    model: Highs
    transfer: "Formulation | None"
    columns: np.ndarray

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


def update(session, snapshot):
    """Discard failed updates before the adapter transfers a new model."""
    previous = session.direct
    if previous is not None and previous.update(snapshot):
        return previous
    if previous is not None and previous.transfer is None:
        session.direct = None
    return None
