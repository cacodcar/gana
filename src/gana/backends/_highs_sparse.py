"""Shared numerical inputs for isolated and in-memory HiGHS models."""

import numpy as np
from highspy import HighsStatus, MatrixFormat, ObjSense

from .native.export import _array, arrays, costs, solver_arrays

__all__ = [
    "arrays",
    "column_names",
    "costs",
    "load",
    "names",
    "pass_arrays",
    "supported",
    "transfer",
    "write",
]


def supported(snapshot):
    """Limit the bulk API to nonempty exports with 32-bit sparse indices."""
    size = max(len(snapshot.kinds), len(snapshot.rhs), len(snapshot.data))
    return size <= np.iinfo(np.int32).max and any(snapshot.prefixes)


def transfer(snapshot):
    """Keep a solver mapping only when the native matrix owns every view."""
    if snapshot.packed():
        return solver_arrays(snapshot, retain=True)
    return arrays(snapshot), None


def write(snapshot, path):
    """Persist the same solver input for the isolated worker."""
    np.savez(path, row_ids=_array(snapshot.rows, np.int32), **arrays(snapshot))


def load(model, path):
    """Release the archive and its arrays before presolve."""
    with np.load(path, allow_pickle=False) as data:
        return pass_arrays(model, data)


def check_costs(model, values):
    """Check objective coefficients before HiGHS maps them to infinity."""
    threshold = model.getOptionValue("infinite_cost")[1]
    if not np.all(np.abs(values) < threshold):
        reject_cost(threshold)


def reject_cost(threshold):
    """Report the active cutoff for either sparse or MPS transfers."""
    message = (
        f"Objective coefficient reaches HiGHS infinite_cost ({threshold:g}). "
        "Rescale the objective."
    )
    raise ValueError(message)


def check_bounds(model, *bounds):
    """Reject finite limits HiGHS would silently replace with infinity."""
    threshold = model.getOptionValue("infinite_bound")[1]
    for values in bounds:
        if np.any(np.isfinite(values) & (np.abs(values) >= threshold)):
            reject_bound(threshold)


def reject_bound(threshold):
    """Report the active solver threshold for array and MPS callers."""
    message = (
        f"Finite limit reaches HiGHS infinite_bound ({threshold:g}). "
        "Rescale the formulation."
    )
    raise ValueError(message)


def pass_arrays(model, data):
    """Load a row-wise model from memory or a numeric archive."""
    cost, rhs, values = data["cost"], data["row_upper"], data["value"]
    lower, upper, row_lower = data["lower"], data["upper"], data["row_lower"]
    check_bounds(model, lower, upper, row_lower, rhs)
    check_costs(model, cost)
    status = model.passModel(
        len(cost),
        len(rhs),
        len(values),
        int(MatrixFormat.kRowwise),
        int(ObjSense.kMinimize),
        data["offset"].item(),
        cost,
        lower,
        upper,
        row_lower,
        rhs,
        data["start"],
        data["index"],
        values,
        data["integer"],
    )
    if status == HighsStatus.kWarning and model.getNumNz() != len(values):
        # A cancelled term can leave an explicit zero in the sparse input.
        check_matrix(model, np.count_nonzero(values))
    return status


def check_matrix(model, expected):
    """Reject a warning that changed the submitted matrix size."""
    if model.getNumNz() != expected:
        message = (
            "HiGHS discarded matrix coefficients. Rescale the formulation."
        )
        raise ValueError(message)


def names(path):
    """Read the column map only when a feasible solution needs labels."""
    with np.load(path, allow_pickle=False) as data:
        prefixes = data["prefixes"].tobytes()
        columns = data["columns"]
    yield from column_names(prefixes, columns)


def column_names(prefixes, columns):
    """Recover decision IDs in solver order, including integer columns."""
    for n in columns:
        yield chr(prefixes[n]) + str(n)
