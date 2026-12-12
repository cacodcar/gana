"""HiGHS adapter for Gana's deterministic MPS formulation."""

from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory

from highspy import Highs

from ._highs_solver import read_model, solve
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
    model = read_model(f"{stem}.mps")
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


def optimize(model: Highs):
    """Collect the same named values as the isolated solver."""
    result = solve(model)
    if result is None:
        return None
    values, objective, optimal = result
    return dict(values), objective, optimal
