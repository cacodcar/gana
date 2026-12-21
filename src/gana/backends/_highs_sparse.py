"""Shared numerical inputs for isolated and in-memory HiGHS models."""

import numpy as np
from highspy import MatrixFormat, ObjSense
from scipy.sparse import csr_matrix


def supported(snapshot):
    """Limit the bulk API to nonempty exports with 32-bit sparse indices."""
    size = max(len(snapshot.kinds), len(snapshot.rhs), len(snapshot.data))
    return size <= np.iinfo(np.int32).max and any(snapshot.prefixes)


def _array(values, dtype):
    """Pack a native sequence without first materializing a Python list."""
    return np.fromiter(values, dtype=dtype, count=len(values))


def costs(snapshot, selected):
    """Include zeros for removed terms in the current solver order."""
    return np.fromiter(
        (snapshot.objective.get(i, 0) for i in selected), dtype=float
    )


def arrays(snapshot):
    """Pack the LP and original decision IDs in the same column order."""
    selected = snapshot.selected
    matrix = snapshot.sparse_matrix(selected, csr_matrix)
    lower, upper = snapshot._endpoints(selected)
    rhs = snapshot.solver_rhs()
    equal = np.fromiter((s == "=" for s in snapshot.senses), dtype=bool)
    cost = costs(snapshot, selected)
    integer = np.fromiter(
        (snapshot.kinds[i] != "C" for i in selected), dtype=np.int32
    )
    return {
        "cost": cost,
        "offset": np.asarray(snapshot.constant, dtype=float),
        "lower": np.asarray(lower, dtype=float),
        "upper": np.asarray(upper, dtype=float),
        "row_lower": np.where(equal, rhs, -np.inf),
        "row_upper": rhs,
        "start": matrix.indptr,
        "index": matrix.indices,
        "value": matrix.data,
        "integer": integer,
        "columns": _array(selected, np.int32),
        "prefixes": np.frombuffer(snapshot.prefixes, dtype=np.uint8),
    }


def write(snapshot, path):
    """Persist the same solver input for the isolated worker."""
    np.savez(path, **arrays(snapshot))


def load(model, path):
    """Release the archive and its arrays before presolve."""
    with np.load(path, allow_pickle=False) as data:
        return pass_arrays(model, data)


def pass_arrays(model, data):
    """Load a row-wise model from memory or a numeric archive."""
    cost, rhs, values = data["cost"], data["row_upper"], data["value"]
    return model.passModel(
        len(cost),
        len(rhs),
        len(values),
        int(MatrixFormat.kRowwise),
        int(ObjSense.kMinimize),
        data["offset"].item(),
        cost,
        data["lower"],
        data["upper"],
        data["row_lower"],
        rhs,
        data["start"],
        data["index"],
        values,
        data["integer"],
    )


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
