"""Require a specific test failure for each single fault in a wheel copy."""

import shutil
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
        "indexing/broadcast.py",
        "return not parameter_first",
        "return None",
        "contracts/equivalence_coordinates_test.py::test_o01_first_site_maximum",
        "assert 6.0 == 9",
    ),
    (
        "sets/index.py",
        "return self.step(other)",
        "return self.step(other + 1)",
        "contracts/lag_alignment_test.py::test_inventory_transfer[None-False-True]",
        "assert list(transferred(p)) == expected",
    ),
    (
        "backends/_highs_sparse.py",
        "check_bounds(model, lower, upper, row_lower, rhs)",
        "pass",
        "highs_finite_limits_test.py::test_preserve_finite_row[False]",
        "DID NOT RAISE",
    ),
    (
        "backends/_highs_sparse.py",
        'data["offset"].item(),',
        "0.0,",
        "solution_lifecycle_test.py::test_time_limit_and_recovery[False-False]",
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
        "block/import_validation.py",
        'if kind != "C" and',
        "if False and",
        "import_feasibility_test.py::test_invalid_import_is_atomic[False-0.5-1-5-integer]",
        "DID NOT RAISE",
    ),
    (
        "backends/_highs_reuse.py",
        'for edit in changes["matrix"]:',
        "for edit in ():",
        "highs_coefficient_test.py::test_repeated_writes_across_reads_use_last_solved_values",
        "assert changed == [(0, 0, 4), (2, 2, 3)]",
    ),
    (
        "backends/_highs_sparse.py",
        "check_costs(model, cost)",
        "pass",
        "solver_precision_test.py::test_cost_threshold[1-1e+20-False]",
        "DID NOT RAISE",
    ),
    (
        "block/import_validation.py",
        "fsum((offset, variable_cost)) - objective",
        "fsum((offset, variable_cost, -objective))",
        "solver_precision_test.py::test_round_trip_rounded_offset[False-1000000000000.0]",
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


def verify(work, nodes, expected):
    """Run only the disposable package, without writing cached bytecode."""
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(work))
    with chdir(work):
        if Path(import_module("gana").__file__).parent != work / "gana":
            sys.exit("Expected the isolated copy of the installed package.")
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


def check(work):
    """First run clean, then require one failure in the selected test."""
    package = distribution("gana").locate_file("gana")
    ignore = shutil.ignore_patterns("__pycache__")
    shutil.copytree(package, work / "gana", ignore=ignore)
    shutil.copytree("tests", work / "tests", ignore=ignore)
    run(work, [f"tests/{case[3]}" for case in FAULTS])
    for source, original, replacement, node, expected in FAULTS:
        path = work / "gana" / source
        text = path.read_text(encoding="utf-8")
        if text.count(original) != 1:
            sys.exit(f"Update the fault for {node}. Its target changed.")
        path.write_text(text.replace(original, replacement), encoding="utf-8")
        run(work, [f"tests/{node}"], expected)
        path.write_text(text, encoding="utf-8")
        print(f"Detected fault in {source} with {node}", flush=True)


if __name__ == "__main__":
    with TemporaryDirectory() as folder:
        check(Path(folder))
