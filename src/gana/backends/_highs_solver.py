"""HiGHS status checks and named primal values for both solve paths."""

import csv
from array import array
from pathlib import Path

from highspy import Highs, HighsModelStatus, HighsStatus, SolutionStatus

from . import _highs_sparse
from .native.results import DirectValues


def _configured(options) -> Highs:
    """Use HiGHS defaults unless the caller explicitly supplies an option."""
    model = Highs()
    for key, value in (options or {}).items():
        if model.setOptionValue(key, value) != HighsStatus.kOk:
            message = f"HiGHS rejected option {key!r}"
            raise ValueError(message)
    return model


def _mps_columns(stream):
    """Read Gana's one-entry columns and leave the stream after RHS."""
    for line in stream:
        if line.strip() == "COLUMNS":
            break
    for line in stream:
        if line.strip() == "RHS":
            break
        _, row, value = line.split()
        yield row, value


def _mps_sides(stream):
    """Read row and column bounds, excluding the objective offset."""
    for line in stream:
        if line.strip() == "BOUNDS":
            break
        match line.split():
            case [_, row, value] if row.startswith("C"):
                yield float(value)
    for line in stream:
        match line.split():
            case [_, _, _, value]:
                yield float(value)


def _check_file(path, options):
    """Validate streamed MPS batches without retaining a second matrix."""
    batch_size = 8192
    sides, costs, values = (array("d") for _ in range(3))
    count = 0
    with Path(path).open(encoding="utf-8") as stream:
        for row, value in _mps_columns(stream):
            if row.startswith("O"):
                costs.append(float(value))
            elif row.startswith("C"):
                values.append(float(value))
            if len(values) + len(costs) >= batch_size:
                count += _highs_sparse.check_transfer(
                    options, [], costs, values
                )
                costs, values = array("d"), array("d")
        for side in _mps_sides(stream):
            sides.append(side)
            if len(sides) >= batch_size:
                count += _highs_sparse.check_transfer(
                    options, [sides], costs, values
                )
                sides, costs, values = (array("d") for _ in range(3))
    return count + _highs_sparse.check_transfer(
        options, [sides], costs, values
    )


def read_model(path: str, options=None) -> Highs:
    """Read a named MPS with the caller's requested options."""
    model = _configured(options)
    count = _check_file(path, _highs_sparse.limits(model))
    status = model.readModel(path)
    if status == HighsStatus.kWarning:
        _highs_sparse.check_matrix(model, count)
    if status == HighsStatus.kError:
        message = "HiGHS could not read the exported Gana formulation"
        raise ValueError(message)
    return model


def _column_name(model, position):
    """Read a single solver label without copying the full LP."""
    status, name = model.getColName(position)
    if status != HighsStatus.kOk:
        message = f"HiGHS could not read column {position}"
        raise ValueError(message)
    return name


def _primal(model, solution, names, columns):
    """Leave numeric solver IDs packed and resolve named columns lazily."""
    if columns is not None:
        return DirectValues(columns, solution.col_value)
    if names is None:
        names = (_column_name(model, n) for n in range(model.getNumCol()))
    return zip(names, solution.col_value, strict=True)


def solve(model: Highs, names=None, *, columns=None):
    """Pair feasible primal values with caller IDs or solver labels."""
    if model.run() == HighsStatus.kError:
        message = "HiGHS failed to solve the formulation"
        raise RuntimeError(message)
    status = model.getModelStatus()
    if status == HighsModelStatus.kModelEmpty:
        lp = model.getLp()
        # HiGHS reports an empty model even for a contradictory constant row.
        if all(lo <= 0 <= hi for lo, hi in zip(lp.row_lower_, lp.row_upper_)):
            return (), lp.offset_, True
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
    return (
        _primal(model, solution, names, columns),
        model.getObjectiveValue(),
        status == HighsModelStatus.kOptimal,
    )


def run_worker(directory: Path, options: dict) -> None:
    """Stream full-precision values to private storage before exiting."""
    archive = directory / "program.npz"
    if archive.exists():
        model = _configured(options)
        if _highs_sparse.load(model, archive) == HighsStatus.kError:
            message = "HiGHS rejected the sparse Gana formulation"
            raise ValueError(message)
        result = solve(model, _highs_sparse.names(archive))
    else:
        model = read_model(str(directory / "program.mps"), options)
        result = solve(model)
    if result is None:
        return
    values, objective, optimal = result
    with (directory / "primal.csv").open(
        "w", newline="", encoding="utf-8"
    ) as stream:
        writer = csv.writer(stream)
        writer.writerow(
            (
                "optimal" if optimal else "incumbent",
                objective,
                model.getNumCol(),
            )
        )
        writer.writerows(values)
