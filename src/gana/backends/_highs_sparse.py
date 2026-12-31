"""Shared numerical inputs for isolated and in-memory HiGHS models."""

import numpy as np
from highspy import HighsStatus, MatrixFormat, ObjSense

from .. import _native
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


def limits(model):
    """Query the active solver after applying all caller options."""
    return tuple(
        model.getOptionValue(key)[1]
        for key in (
            "small_matrix_value",
            "large_matrix_value",
            "infinite_cost",
            "infinite_bound",
        )
    )


def _buffer(values):
    """Use an aligned zero-length buffer even for an empty Python array."""
    if not len(values):
        return np.empty(0, dtype=float)
    return np.require(values, dtype=float, requirements=["C", "A"])


def check_transfer(options, bounds, cost, matrix, *, bulk=False):
    """Validate every submitted side, cost and coefficient before mutation."""
    error, count = _native.transfer_check(
        options,
        [_buffer(v) for v in bounds],
        _buffer(cost),
        _buffer(matrix),
    )
    small, large, cost_limit, bound_limit = options
    if error == "bound":
        reject_bound(bound_limit)
    if error == "cost":
        reject_cost(cost_limit)
    if bulk and error == "large":
        # Preserve the bulk API's rejection status and release its buffers.
        return None
    if error:
        message = (
            "HiGHS requires nonzero matrix coefficients with "
            f"magnitude between {small:g} and {large:g} (exclusive). "
            "Rescale the formulation."
        )
        raise ValueError(message)
    return count


def reject_cost(threshold):
    """Report the active cutoff for either sparse or MPS transfers."""
    message = (
        f"Objective coefficient reaches HiGHS infinite_cost ({threshold:g}). "
        "Rescale the objective."
    )
    raise ValueError(message)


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
    count = check_transfer(
        limits(model), [lower, upper, row_lower, rhs], cost, values, bulk=True
    )
    if count is None:
        return HighsStatus.kError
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
    if status == HighsStatus.kWarning:
        # A cancelled term can leave an explicit zero in the sparse input.
        check_matrix(model, count)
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
