"""Run model construction and a HiGHS solve in nonoverlapping processes."""

import csv
import json
import subprocess
import sys
from collections.abc import Callable, Mapping
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Literal

from .backends import _highs_solver, highs
from .backends.native.results import SolutionColumns
from .block.program import Prg
from .block.solution_file import validate_record, write_record


def _build(factory: Callable[[], Prg], directory: Path) -> SolutionColumns:
    """Export in a disposable process and return only the column identity."""
    program = factory()
    if not isinstance(program, Prg):
        message = "The model factory must return a Gana Prg"
        raise TypeError(message)
    columns = highs._export(program, str(directory / "program"))
    if columns is not None:
        return columns
    _, selected = program._solution_columns()
    prefixes = bytearray(program.n_variables)
    for variable in selected:
        prefixes[variable.n] = ord(variable.mps()[0])
    return SolutionColumns(
        bytes(prefixes), program._solution_fingerprint(None)
    )


def _run(directory: Path, options: str) -> None:
    """Start a clean solver interpreter after the builder has exited."""
    # Only the running interpreter and bundled worker form the command.
    # Solver options travel as JSON on stdin and never enter a shell.
    command = [
        sys.executable,
        "-P",
        str(Path(_highs_solver.__file__).resolve()),
    ]
    try:
        subprocess.run(  # noqa: S603
            command,
            input=options,
            text=True,
            cwd=directory,
            check=True,
            stderr=subprocess.PIPE,
        )
    except subprocess.CalledProcessError as error:
        detail = error.stderr.strip() or f"exit code {error.returncode}"
        message = f"Isolated HiGHS solve failed ({detail})"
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
        message = "Incomplete or duplicate HiGHS columns"
        raise ValueError(message)
    columns.normalize(values)
    record = validate_record(
        {
            "format_version": 1,
            "formulation_fingerprint": columns.fingerprint,
            "objective_sense": "min",
            "objective_value": float(objective),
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

    On success, write a version 1 result for use with ``import_solution``
    on a matching program. Return ``"optimal"`` or ``"incumbent"``. If HiGHS
    finds no feasible solution, return ``None`` and leave the destination
    untouched. Worker errors propagate. Options use HiGHS names and defaults.
    """
    destination = Path(path)
    if destination.suffix != ".json":
        message = "Solution export requires a .json destination"
        raise ValueError(message)
    settings = json.dumps(dict(options or {}), allow_nan=False)
    with TemporaryDirectory() as temporary:
        directory = Path(temporary)
        with ProcessPoolExecutor(
            max_workers=1, mp_context=get_context("spawn")
        ) as builder:
            columns = builder.submit(_build, factory, directory).result()
        _run(directory, settings)
        return _save(directory, columns, destination)
