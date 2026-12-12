"""A private numeric handoff between the isolated builder and HiGHS."""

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


def _matrix(snapshot, selected):
    """Preserve the native row layout and the MPS selection order."""
    matrix = csr_matrix(
        (
            _array(snapshot.data, np.float64),
            _array(snapshot.indices, np.int32),
            _array(snapshot.indptr, np.int32),
        ),
        shape=(len(snapshot.rhs), len(snapshot.kinds)),
    )
    if len(snapshot.rows) != matrix.shape[0]:
        matrix = matrix[snapshot.rows]
    if not isinstance(selected, range):
        matrix = matrix[:, selected]
    return matrix


def _bounds(snapshot, selected):
    """Use the existing bound buffers for a full, ordered reduced model."""
    bounds = snapshot.bounds
    if bounds is None:
        return snapshot._endpoints(selected)
    lower = np.asarray(bounds.lower)
    upper = np.asarray(bounds.upper)
    if len(lower) != len(snapshot.kinds) or len(upper) != len(lower):
        message = "Rebuild from the source after changing the symbol space"
        raise ValueError(message)
    # As in the MPS writer, an explicit nonnegative domain still applies.
    if np.any(lower < 0):
        lower = np.where(snapshot.nonnegative, np.maximum(0, lower), lower)
    if isinstance(selected, range):
        return lower, upper
    return lower[selected], upper[selected]


def write(snapshot, path):
    """Write the numerical LP and a separate map to original decision IDs."""
    selected = snapshot.selected
    matrix = _matrix(snapshot, selected)
    lower, upper = _bounds(snapshot, selected)
    rhs = np.fromiter((snapshot.rhs[i] for i in snapshot.rows), dtype=float)
    equal = np.fromiter((s == "=" for s in snapshot.senses), dtype=bool)
    cost = np.fromiter(
        (snapshot.objective.get(i, 0) for i in selected), dtype=float
    )
    integer = np.fromiter(
        (snapshot.kinds[i] != "C" for i in selected), dtype=np.int32
    )
    np.savez(
        path,
        cost=cost,
        offset=float(snapshot.constant),
        lower=np.asarray(lower, dtype=float),
        upper=np.asarray(upper, dtype=float),
        row_lower=np.where(equal, rhs, -np.inf),
        row_upper=rhs,
        start=matrix.indptr,
        index=matrix.indices,
        value=matrix.data,
        integer=integer,
        columns=_array(selected, np.int32),
        prefixes=np.frombuffer(snapshot.prefixes, dtype=np.uint8),
    )


def load(model, path):
    """Let HiGHS copy the arrays, then release them before presolve."""
    with np.load(path, allow_pickle=False) as data:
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
    for n in columns:
        yield chr(prefixes[n]) + str(n)
