"""Small independent checks on the synthetic model worker."""

from unittest import TestCase
from unittest.mock import patch

import build_cases
import build_worker
import pytest
from scipy.sparse import csr_matrix

from gana import inf, sigma
from gana.backends.native.constraints import compile_program

CHECK = TestCase()


def test_module_change_is_visible_in_package_hash(tmp_path):
    """Identical initializers do not imply identical installed libraries."""
    (tmp_path / "__init__.py").touch()
    subpackage = tmp_path / "sets"
    subpackage.mkdir()
    source = subpackage / "function.py"
    source.write_text("offset = 0", encoding="utf-8")
    before = build_worker._package_hash(tmp_path)
    source.write_text("offset = 1", encoding="utf-8")
    CHECK.assertNotEqual(before, build_worker._package_hash(tmp_path))


@pytest.mark.parametrize(
    ("case", "shape"),
    [
        ("weighted", (8, 8, 8)),
        ("inventory", (4, 4, 7)),
        ("unshifted", (4, 8, 8)),
        ("lag", (4, 8, 4)),
        ("lead", (4, 8, 4)),
    ],
)
def test_small_cases(case, shape):
    """All five formulations must match and compile exactly once."""
    with (
        patch.object(build_worker, "_peak_kib", side_effect=[100, 120]),
        patch.object(
            build_worker, "compile_program", wraps=compile_program
        ) as compile_once,
    ):
        sample = build_worker.run_case(case, "small")
    compile_once.assert_called_once()
    CHECK.assertTrue(sample["correct"], sample["reason"])
    if case in {"weighted", "unshifted"}:
        CHECK.assertEqual(sample["route"], "native")
    CHECK.assertEqual(
        (sample["rows"], sample["columns"], sample["terms"]), shape
    )
    program = compile_once.call_args.args[0]
    if sample["route"] == "native":
        CHECK.assertEqual(program.x._symbol_storage.states, {})
        CHECK.assertNotIn("_legacy_cache", vars(program.block))


def test_case_evidence():
    """An omitted coefficient and a bad RHS must fail at unchanged shape."""
    weighted = build_cases.prepare("weighted", "small")
    program = weighted.build()
    matrix, rhs = program.A_sparse, program.B
    matrix.data[-1] = 0
    matrix.eliminate_zeros()
    CHECK.assertTrue(weighted.check(program, matrix, rhs))

    inventory = build_cases.prepare("inventory", "small")
    program = inventory.build()
    rhs = program.B
    rhs[0] += 1e-8
    CHECK.assertIn("RHS", inventory.check(program, program.A_sparse, rhs))


@pytest.mark.parametrize(
    ("case", "offsets", "indices"),
    [("lag", [0, 1, 1, 2], [1, 0]), ("lead", [0, 1, 3, 4], [2, 3, 6, 7])],
)
def test_only_known_shifted_rows_are_identified(case, offsets, indices):
    """Even matching old dimensions cannot excuse a second base error."""
    workload = build_cases.prepare(case, "small")
    program = workload.build()
    matrix = csr_matrix(([0.9] * len(indices), indices, offsets), shape=(3, 8))
    rhs = [9.0] * 3
    known = build_cases.SHIFTED_ROWS
    CHECK.assertEqual(workload.check(program, matrix, rhs), known)

    def reject():
        reason = workload.check(program, matrix, rhs)
        CHECK.assertTrue(reason)
        CHECK.assertNotEqual(reason, known)

    matrix.indices[0] += 1
    reject()
    matrix.indices[0] -= 1
    matrix.data[0] = 1.0
    reject()
    matrix.data[0] = 0.9
    rhs[0] = 8.0
    reject()
    rhs[0] = 9.0
    with pytest.raises(TypeError):
        program.cost.constant = 1
    CHECK.assertEqual(workload.check(program, matrix, rhs), known)
    program.cost = inf(sigma(program.x) + 1)
    reject()


def test_measured_fallback():
    """The compatibility export belongs inside the compilation interval."""
    events = []

    def mark(name):
        events.append(name)
        return len(events)

    def export(program):
        mark("export")
        return original(program)

    original = build_cases.Prg._legacy_sparse_constraints
    with (
        patch.object(build_worker, "compile_program", return_value=None),
        patch.object(build_cases.Prg, "_legacy_sparse_constraints", export),
        patch.object(
            build_worker, "perf_counter_ns", side_effect=lambda: mark("time")
        ),
        patch.object(
            build_worker, "_peak_kib", side_effect=lambda: mark("rss")
        ),
    ):
        result = build_worker.run_case("weighted", "small")

    CHECK.assertEqual(
        events, ["time", "time", "rss", "time", "export", "time", "rss"]
    )
    CHECK.assertEqual(result["route"], "compatibility")
    CHECK.assertTrue(result["correct"])
    CHECK.assertEqual(result["construction_ns"], 1)
    CHECK.assertEqual(result["compilation_ns"], 2)
    CHECK.assertEqual(result["total_ns"], 5)
    CHECK.assertEqual(result["sparse_ns"], 5)
    CHECK.assertEqual(result["construction_rss_kib"], 3)
    CHECK.assertEqual(result["compilation_rss_kib"], 7)


def test_ci_reference_sizes():
    """The shorter compatibility cases keep the same row mathematics."""
    inventory = build_cases.prepare("inventory", "ci")
    CHECK.assertEqual(inventory.periods, 10_000)
    for case in ("lead", "lag"):
        shift = build_cases.prepare(case, "ci")
        offsets, columns, *_ = shift.reference()
        CHECK.assertEqual(len(offsets), 1001)
        CHECK.assertEqual(len(columns), 7984)


def test_native_export_interval():
    """The common CSR endpoint comes after the native RSS checkpoint."""
    with (
        patch.object(
            build_worker,
            "perf_counter_ns",
            side_effect=[10, 12, 13, 16, 20],
        ),
        patch.object(build_worker, "_peak_kib", side_effect=[11, 22]),
    ):
        result = build_worker.run_case("weighted", "small")
    CHECK.assertEqual(result["compilation_ns"], 3)
    CHECK.assertEqual(result["total_ns"], 6)
    CHECK.assertEqual(result["sparse_ns"], 10)
