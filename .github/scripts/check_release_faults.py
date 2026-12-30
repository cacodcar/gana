"""Require a specific test failure for each single fault in a wheel copy."""

import shutil
import subprocess
import sys
from importlib.metadata import distribution
from pathlib import Path
from tempfile import TemporaryDirectory
from xml.etree import ElementTree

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


def run(work, nodes):
    """Import the copy first, excluding checkout paths and cached bytecode."""
    script = """
import sys
from pathlib import Path
sys.path.insert(0, str(Path.cwd()))
import gana, pytest
assert Path(gana.__file__).parent == Path.cwd() / 'gana'
sys.exit(pytest.main(['-q', '--junitxml=result.xml', *sys.argv[1:]]))
"""
    # The interpreter, script and test IDs are fixed here. No shell is used.
    return subprocess.run(
        [sys.executable, "-I", "-B", "-c", script, *nodes],
        cwd=work,
        timeout=180,
        capture_output=True,
        text=True,
        check=False,
    )


def check(work):
    """First run clean, then require one failure in the selected test."""
    package = distribution("gana").locate_file("gana")
    ignore = shutil.ignore_patterns("__pycache__")
    shutil.copytree(package, work / "gana", ignore=ignore)
    shutil.copytree("tests", work / "tests", ignore=ignore)
    clean = run(work, [f"tests/{case[3]}" for case in FAULTS])
    if clean.returncode:
        sys.exit(clean.stdout + clean.stderr)
    # Only read reports from our own pytest process in this private directory.
    baseline = ElementTree.parse(work / "result.xml")
    passed = {c.get("name") for c in baseline.iter("testcase") if not len(c)}
    if passed != {case[3].split("::")[1] for case in FAULTS}:
        sys.exit("The clean baseline must pass every designated test.")
    for source, original, replacement, node, expected in FAULTS:
        path = work / "gana" / source
        text = path.read_text(encoding="utf-8")
        if text.count(original) != 1:
            sys.exit(f"Update the fault for {node}. Its target changed.")
        path.write_text(text.replace(original, replacement), encoding="utf-8")
        result = run(work, [f"tests/{node}"])
        path.write_text(text, encoding="utf-8")
        if result.returncode != 1:
            sys.exit(f"Inconclusive {node}\n{result.stdout}{result.stderr}")
        [case] = ElementTree.parse(work / "result.xml").iter("testcase")
        failure = case.findtext("failure", "")
        if case.get("name") != node.split("::")[1] or expected not in failure:
            sys.exit(f"Unexpected failure for {node}\n{failure}")
        print(f"Detected fault in {source} with {node}", flush=True)


if __name__ == "__main__":
    with TemporaryDirectory() as folder:
        check(Path(folder))
