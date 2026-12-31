"""Run construction and optimization in separate processes."""

import csv
from collections.abc import Callable, Mapping
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Literal

from .backends import _gurobi_solver, _highs_solver, highs
from .backends.native.export import exact_export
from .backends.native.results import SolutionColumns
from .block.diagnostics import scaling_message, warn_scaling
from .block.program import Prg
from .block.result_identity import ResultIdentity
from .block.solution_file import (
    _validate_values,
    validate_record,
    write_record,
)


def _build(
    factory: Callable[[], Prg], directory: Path, compact: bool = False
) -> SolutionColumns:
    """Export in a disposable process and return only the column identity."""
    program = factory()
    if not isinstance(program, Prg):
        message = "The model factory must return a Gana Prg"
        raise TypeError(message)
    columns = highs._export(
        program, str(directory / "program"), compact=compact
    )
    identity = ResultIdentity.capture(program)
    scaling = scaling_message(program)
    if columns is not None:
        return SolutionColumns(
            columns.prefixes,
            columns.fingerprint,
            identity,
            program.tol,
            scaling,
        )
    exact = exact_export(program)
    return SolutionColumns(
        exact.prefixes,
        program._solution_fingerprint(exact),
        identity,
        program.tol,
        scaling,
    )


def _worker() -> ProcessPoolExecutor:
    """Use a fresh interpreter, even on platforms that default to fork."""
    return ProcessPoolExecutor(max_workers=1, mp_context=get_context("spawn"))


def _run(directory: Path, options: dict) -> None:
    """Start the solver only after the builder executor has shut down."""
    try:
        with _worker() as solver:
            solver.submit(
                _highs_solver.run_worker, directory, options
            ).result()
    except (ValueError, TypeError) as error:
        message = f"Isolated HiGHS solve failed ({error})"
        raise RuntimeError(message) from error


def _save(directory: Path, columns: SolutionColumns, path: Path):
    """Validate names and values before atomically replacing the result."""
    primal = directory / "primal.csv"
    if not primal.exists():
        return None
    with primal.open(newline="", encoding="utf-8") as stream:
        reader = csv.reader(stream)
        status, objective, count = next(reader)
        values = {name: float(value) for name, value in reader}
    if len(values) != int(count):
        message = "Incomplete or duplicate solver columns"
        raise ValueError(message)
    columns.normalize(values)
    _validate_values(values, float(objective))
    identity = columns.identity
    if identity is None:
        message = "Missing isolated result identity"
        raise ValueError(message)
    record = validate_record(
        {
            "format_version": 2,
            "coordinate_fingerprint": identity.coordinates,
            "formulation_fingerprint": columns.fingerprint,
            "objective_sense": identity.sense,
            "objective_value": identity.declared(float(objective)),
            "status": status,
            "values": values,
        }
    )
    write_record(path, record)
    return record["status"]


def solve_highs(
    factory: Callable[[], Prg],
    path: str | Path,
    *,
    options: Mapping[str, bool | int | float | str] | None = None,
) -> Literal["optimal", "incumbent"] | None:
    """Build and solve a deterministic program in separate fresh processes.

    Supply an importable, module-level factory with no required arguments.
    It may return a crumpled program. Call this function from a guarded
    script entry point so spawning a builder cannot restart the script.

    Native models pass sparse arrays to HiGHS and restore column names
    after solving. File and MPS options retain the named MPS path.

    On success, write a version 2 result for use with ``import_solution``
    on a matching program. Return ``"optimal"`` or ``"incumbent"``. If HiGHS
    finds no feasible solution, return ``None`` and leave the destination
    untouched. Scaling warnings reach the caller before the worker starts.
    Import the solution to check residuals against the original rows.
    Worker errors propagate. An explicit HiGHS
    ``primal_feasibility_tolerance`` overrides the factory's ``Prg.tol``.
    """
    settings = dict(options or {})
    compact = not any("file" in key or "mps" in key for key in settings)
    return _solve(factory, path, settings, _run, compact)


def solve_gurobi(
    factory: Callable[[], Prg],
    path: str | Path,
    *,
    options: Mapping[str, bool | int | float | str] | None = None,
) -> Literal["optimal", "incumbent"] | None:
    """Build and solve a deterministic program in separate Gurobi processes.

    Native models share the sparse handoff with HiGHS. Other models
    retain a private named MPS file.
    As with ``solve_highs``, use a module-level factory and a guarded entry
    point. The solver worker must have a Gurobi license. Options use Gurobi
    parameter names. Explicit ``FeasibilityTol`` overrides ``Prg.tol``.
    Only a feasible solution replaces the destination. Scaling warnings
    precede the solver call. Import checks the original row residuals.
    Import it on the same formulation before calling ``recover()``.
    """
    return _solve(factory, path, dict(options or {}), _run_gurobi, True)


def _run_gurobi(directory, settings):
    """Release the entire Gurobi worker before reading back the incumbent."""
    with _worker() as solver:
        solver.submit(_gurobi_solver.run_worker, directory, settings).result()


def _apply_tolerance(settings, run, tolerance):
    """Defer to explicit worker options, including Gurobi spelling aliases."""
    if tolerance is None:
        return
    if run is _run_gurobi:
        if not any(
            name.replace("_", "").lower() == "feasibilitytol"
            for name in settings
        ):
            settings["FeasibilityTol"] = tolerance
    else:
        settings.setdefault("primal_feasibility_tolerance", tolerance)


def _solve(factory, path, settings, run, compact):
    """Wait for the builder to exit before launching either solver."""
    destination = Path(path)
    if destination.suffix != ".json":
        message = "Solution export requires a .json destination"
        raise ValueError(message)
    with TemporaryDirectory() as temporary:
        directory = Path(temporary)
        with _worker() as builder:
            columns = builder.submit(
                _build, factory, directory, compact
            ).result()
        warn_scaling(columns.scaling_warning)
        _apply_tolerance(settings, run, columns.tolerance)
        run(directory, settings)
        return _save(directory, columns, destination)
