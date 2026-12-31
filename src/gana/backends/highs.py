"""HiGHS adapter for deterministic Gana formulations."""

from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory

from highspy import Highs, HighsStatus

from .. import _native
from ..block.solution_file import live_fingerprint
from . import _highs_reuse, _highs_sparse
from ._highs_solver import _configured, read_model, solve
from .native.results import SolutionColumns
from .native.reuse import session


def _options(program):
    """Do not write any solver option unless a tolerance was requested."""
    if program.tol is None:
        return {}
    return {"primal_feasibility_tolerance": program.tol}


def _write(program, snapshot, stem):
    """Write either a caller's native snapshot or the ordinary program."""
    if snapshot is None:
        program.mps(stem)
    else:
        program._write_native_mps(snapshot, stem)


def _snapshot(program):
    """Keep parametric rows out of both deterministic adapters."""
    snapshot = program._native_export()
    if program.n_thetas:
        message = "Use solve() for a multiparametric program"
        raise ValueError(message)
    return snapshot


def _direct_bounds(snapshot):
    """Route stale binary bounds after a domain edit through MPS BV records."""
    bounds = snapshot.bounds
    if bounds is None:
        return True
    return _native.direct_bounds(
        "".join(snapshot.kinds).encode(), bounds.lower, bounds.upper
    )


def _prepare_direct(program, *, live=None):
    """Return a numerical model, result identity and column IDs if supported.

    A caller requiring solver labels or an MPS file must use prepare().
    None signals that the program needs the ordinary adapter.
    """
    program._require_numerical_formulation("HiGHS prepare")
    snapshot = _snapshot(program)
    if (
        snapshot is None
        or not _highs_sparse.supported(snapshot)
        or not _direct_bounds(snapshot)
    ):
        return None
    fingerprint = (
        program._solution_fingerprint(snapshot)
        if live is None
        else live_fingerprint(program, snapshot)
    )
    columns = SolutionColumns(snapshot.prefixes, fingerprint)
    if live is not None:
        active = _highs_reuse.update(live, snapshot, program.tol)
        if active is not None:
            return active.model, columns, active.columns
    transfer = None
    if live is None:
        data = _highs_sparse.arrays(snapshot)
    else:
        data, transfer = _highs_sparse.transfer(snapshot)
    model = _configured(_options(program))
    if _highs_sparse.pass_arrays(model, data) == HighsStatus.kError:
        # A retained traceback must not keep the rejected matrix alive.
        del snapshot, data, columns, model, transfer
        message = "HiGHS rejected the sparse Gana formulation"
        raise RuntimeError(message)
    if live is not None:
        live.direct = _highs_reuse.DirectModel(
            model, transfer, data["columns"], program.tol
        )
    return model, columns, data["columns"]


def _export(program, stem, *, compact=False):
    """Release the snapshot before HiGHS reads either private format."""
    snapshot = _snapshot(program)
    if (
        compact
        and snapshot is not None
        and _highs_sparse.supported(snapshot)
        and _direct_bounds(snapshot)
    ):
        _highs_sparse.write(snapshot, f"{stem}.npz")
    else:
        _write(program, snapshot, stem)
    if snapshot is None:
        return None
    return SolutionColumns(
        snapshot.prefixes, program._solution_fingerprint(snapshot)
    )


def _read(program, stem, *, retain=True):
    """Retain the named export only after HiGHS accepts the private file."""
    program._require_numerical_formulation("HiGHS read")
    model = read_model(f"{stem}.mps", _options(program))
    if retain:
        copyfile(f"{stem}.mps", f"{program.name}.mps")
    return model


def build(program, snapshot) -> Highs:
    """Build just the solver model for callers managing their own solve."""
    program._require_numerical_formulation("HiGHS build")
    with TemporaryDirectory() as directory:
        stem = str(Path(directory) / "program")
        _write(program, snapshot, stem)
        return _read(program, stem)


def prepare(program, *, retain=True):
    """Load a named MPS, optionally keeping a copy after a successful read."""
    program._require_numerical_formulation("HiGHS prepare")
    with TemporaryDirectory() as directory:
        stem = str(Path(directory) / "program")
        columns = _export(program, stem)
        return _read(program, stem, retain=retain), columns


def prepare_solve(program, *, mps):
    """Use sparse arrays unless labels or a temporary MPS are needed."""
    if not mps:
        direct = _prepare_direct(program, live=session(program))
        if direct is not None:
            return direct
    model, saved = prepare(program, retain=mps)
    return model, saved, None


def failure_status(model):
    """Normalize terminal HiGHS outcomes which returned no primal point."""
    status = model.getModelStatus().name
    return {
        "kInfeasible": "infeasible",
        "kModelEmpty": "infeasible",
        "kUnbounded": "unbounded",
        "kUnboundedOrInfeasible": "unbounded_or_infeasible",
    }.get(status, "no_solution")


def optimize(model: Highs, names=None, *, columns=None):
    """Stream direct column IDs or collect a named model's primal values."""
    if columns is not None:
        return solve(model, columns=memoryview(columns))
    result = solve(model, names)
    if result is None:
        return None
    values, objective, optimal = result
    return dict(values), objective, optimal
