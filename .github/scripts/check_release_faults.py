"""Require a specific test failure for each single fault in a wheel copy."""

import os
import shutil
import subprocess
import sys
from contextlib import chdir
from importlib import import_module
from importlib.metadata import distribution
from multiprocessing import get_context
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest

# Source, one unique substitution, exact pytest node and failure evidence.
FAULTS = (
    (
        "crates/gana-core/src/axes.rs",
        "(a == b).then_some(if parameter_first {",
        "false.then_some(if parameter_first {",
        "contracts/equivalence_coordinates_test.py::"
        "test_o01_first_site_maximum",
        "assert 6.0 == 9",
    ),
    (
        "sets/index.py",
        "return self.step(other)",
        "return self.step(other + 1)",
        "contracts/lag_alignment_test.py::"
        "test_inventory_transfer[None-False-True]",
        "assert list(transferred(p)) == expected",
    ),
    (
        "crates/gana-core/src/solver.rs",
        "return Err(TransferError::Bound);",
        "continue;",
        "highs_finite_limits_test.py::test_preserve_finite_row[False]",
        "DID NOT RAISE",
    ),
    (
        "backends/_highs_sparse.py",
        'data["offset"].item(),',
        "0.0,",
        "solution_lifecycle_test.py::"
        "test_time_limit_and_recovery[False-False]",
        "assert m.obj() == expected[-1][1]",
    ),
    (
        "block/program.py",
        "attach_history(self, constraint)\n        self.optimized = False",
        "attach_history(self, constraint)",
        "current_solution_test.py::test_current_solution_and_history[True]",
        "assert not m.optimized",
    ),
    (
        "crates/gana-core/src/solution/validation.rs",
        "if flag & 6 != 0 && (x - x.round()).abs() > INTEGER_TOL {",
        "if false && (x - x.round()).abs() > INTEGER_TOL {",
        "import_feasibility_test.py::"
        "test_invalid_import_is_atomic[False-0.5-1-5-integer]",
        "DID NOT RAISE",
    ),
    (
        "backends/_highs_reuse.py",
        'for edit in changes["matrix"]:',
        "for edit in ():",
        "highs_coefficient_test.py::"
        "test_repeated_writes_across_reads_use_last_solved_values",
        "assert changed == [(0, 0, 4), (2, 2, 3)]",
    ),
    (
        "crates/gana-core/src/solver.rs",
        "return Err(TransferError::Cost);",
        "continue;",
        "solver_precision_test.py::test_cost_threshold[1-1e+20-False]",
        "DID NOT RAISE",
    ),
    (
        "crates/gana-core/src/solution/validation.rs",
        "Scalar::Real(v) | Scalar::Numpy(v) => Some(total - v),",
        "Scalar::Real(_) | Scalar::Numpy(_) => "
        "(expected - exact(&self.reported)?).to_f64(),",
        "solver_precision_test.py::"
        "test_round_trip_rounded_offset[False-1000000000000.0]",
        "ValueError: Imported objective does not match the decisions",
    ),
)


class Results:
    """Record test calls and distinguish them from fixture failures."""

    def __init__(self):
        self.calls = {}
        self.errors = []

    def pytest_runtest_logreport(self, report):
        """Keep the failure evidence from pytest itself."""
        if report.when == "call":
            self.calls[report.nodeid] = report
        elif not report.passed:
            self.errors.append(report.longreprtext)


def require_isolated_package(work):
    """Check both imports before pytest can exercise a different binary."""
    for module in (import_module("gana"), import_module("gana._native")):
        if Path(module.__file__).parent != work / "gana":
            sys.exit(f"Expected the isolated copy of {module.__name__}.")


def verify(work, nodes, expected):
    """Run only the disposable package, without writing cached bytecode."""
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(work))
    with chdir(work):
        require_isolated_package(work)
        results = Results()
        status = pytest.main(["-p", "no:terminal", *nodes], plugins=[results])
    if results.errors or set(results.calls) != set(nodes):
        sys.exit(f"Incomplete test run for {nodes} {results.errors}")
    if expected is None:
        if status != pytest.ExitCode.OK or not all(
            call.passed for call in results.calls.values()
        ):
            sys.exit("The clean baseline must pass every designated test.")
        return
    [call] = results.calls.values()
    if (
        status != pytest.ExitCode.TESTS_FAILED
        or not call.failed
        or expected not in call.longreprtext
    ):
        sys.exit(f"Fault check failed for {call.nodeid}\n{call.longreprtext}")


def run(work, nodes, expected=None):
    """Start a fresh interpreter so imports cannot outlive a single fault."""
    worker = get_context("spawn").Process(
        target=verify, args=(work, nodes, expected)
    )
    worker.start()
    worker.join(timeout=180)
    if worker.is_alive():
        worker.kill()
        worker.join()
        sys.exit(f"Timed out running {nodes}")
    if worker.exitcode:
        sys.exit(f"Inconclusive result for {nodes}")


def build_extension(work):
    """Rebuild the extension in the disposable Linux wheel copy."""
    cargo = shutil.which("cargo")
    if not cargo or not Path(cargo).is_absolute():
        sys.exit("Expected an absolute Cargo path for native faults.")
    subprocess.run(
        [
            "/usr/bin/env",
            "cargo",
            "build",
            "--locked",
            "--package",
            "gana-python",
            "--features",
            "extension-module",
            "--target-dir",
            "target",
        ],
        cwd=work,
        env={
            **os.environ,
            "PATH": os.pathsep.join((str(Path(cargo).parent), os.defpath)),
            "PYO3_PYTHON": sys.executable,
            "CARGO_PROFILE_DEV_DEBUG": "0",
        },
        check=True,
        timeout=600,
    )
    [extension] = (work / "gana").glob("_native*.so")
    shutil.copyfile(work / "target" / "debug" / "lib_native.so", extension)


def check_fault(work, case):
    """Restore the single edited source before building the next fault."""
    source, original, replacement, node, expected = case
    native = source.endswith(".rs")
    path = (work if native else work / "gana") / source
    text = path.read_text(encoding="utf-8")
    if text.count(original) != 1:
        sys.exit(f"Update the fault for {node}. Its target changed.")
    try:
        path.write_text(text.replace(original, replacement), encoding="utf-8")
        if native:
            build_extension(work)
        run(work, [f"tests/{node}"], expected)
    finally:
        path.write_text(text, encoding="utf-8")
    print(f"Detected fault in {source} with {node}", flush=True)


def check(work):
    """Test the installed wheel and the native rebuild before each series."""
    package = distribution("gana").locate_file("gana")
    ignore = shutil.ignore_patterns("__pycache__")
    shutil.copytree(package, work / "gana", ignore=ignore)
    shutil.copytree("tests", work / "tests", ignore=ignore)
    nodes = [f"tests/{case[3]}" for case in FAULTS]
    run(work, nodes)
    print("Installed wheel passed the clean baseline.", flush=True)
    native = []
    for case in FAULTS:
        if case[0].endswith(".rs"):
            native.append(case)
        else:
            check_fault(work, case)

    for name in ("Cargo.toml", "Cargo.lock"):
        shutil.copyfile(name, work / name)
    shutil.copytree("crates", work / "crates")
    build_extension(work)
    run(work, nodes)
    print("Rebuilt extension passed the clean baseline.", flush=True)
    for case in native:
        check_fault(work, case)


if __name__ == "__main__":
    with TemporaryDirectory() as folder:
        check(Path(folder))
