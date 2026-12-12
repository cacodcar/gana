"""HiGHS adapter for Gana's deterministic MPS formulation."""

from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory

from highspy import Highs, HighsModelStatus, HighsStatus, SolutionStatus

from .native.results import SolutionColumns


def _write(program, snapshot, stem):
    """Write either a caller's native snapshot or the ordinary program."""
    if snapshot is None:
        program.mps(stem)
    else:
        program._write_native_mps(snapshot, stem)


def _export(program, stem):
    """Release the sparse export before reading its MPS into the solver."""
    snapshot = program._native_export()
    if program.n_thetas:
        message = "Use solve() for a multiparametric program"
        raise ValueError(message)
    _write(program, snapshot, stem)
    if snapshot is None:
        return None
    return SolutionColumns(
        snapshot.prefixes, program._solution_fingerprint(snapshot)
    )


def _read(program, stem):
    """Retain the named export only after HiGHS accepts the private file."""
    model = Highs()
    if model.readModel(f"{stem}.mps") == HighsStatus.kError:
        message = "HiGHS could not read the exported Gana formulation"
        raise ValueError(message)
    copyfile(f"{stem}.mps", f"{program.name}.mps")
    return model


def build(program, snapshot) -> Highs:
    """Build just the solver model for callers managing their own solve."""
    with TemporaryDirectory() as directory:
        stem = str(Path(directory) / "program")
        _write(program, snapshot, stem)
        return _read(program, stem)


def prepare(program):
    """Build the solver and retain only what opt needs for solution import."""
    with TemporaryDirectory() as directory:
        stem = str(Path(directory) / "program")
        columns = _export(program, stem)
        return _read(program, stem), columns


def _column_name(model, position):
    """Read a single solver label without copying the full LP."""
    status, name = model.getColName(position)
    if status != HighsStatus.kOk:
        message = f"HiGHS could not read column {position}"
        raise ValueError(message)
    return name


def optimize(model: Highs):
    """Collect named primal values only when HiGHS has a feasible solution."""
    if model.run() == HighsStatus.kError:
        message = "HiGHS failed to solve the formulation"
        raise RuntimeError(message)
    status = model.getModelStatus()
    if status == HighsModelStatus.kModelEmpty:
        lp = model.getLp()
        # HiGHS reports an empty model even for a contradictory constant row.
        if all(lo <= 0 <= hi for lo, hi in zip(lp.row_lower_, lp.row_upper_)):
            return {}, lp.offset_, True
        return None
    if status in (
        HighsModelStatus.kInfeasible,
        HighsModelStatus.kUnbounded,
        HighsModelStatus.kUnboundedOrInfeasible,
    ):
        return None
    solution = model.getSolution()
    feasible = SolutionStatus.kSolutionStatusFeasible
    if (
        not solution.value_valid
        or model.getInfo().primal_solution_status != feasible
    ):
        return None
    numbers = range(model.getNumCol())
    values = {
        _column_name(model, n): value
        for n, value in zip(numbers, solution.col_value, strict=True)
    }
    return (
        values,
        model.getObjectiveValue(),
        status == HighsModelStatus.kOptimal,
    )
