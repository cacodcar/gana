"""Independent decisions for paired construction measurements."""

import json
import shutil
import sys
from pathlib import Path
from unittest import TestCase

import compare_builds
import pytest
from compare_builds import classify, evidence

CHECK = TestCase()


def batch(change=0):
    return [(100, 100 + change)] * 6


@pytest.mark.parametrize(
    ("pairs", "expected"),
    [
        (batch(), "pass"),
        (batch(5), "warn"),
        (batch(10), "repeat"),
        (batch(12), "repeat"),
        ([*batch()[:5], (100, 200)], "pass"),
        (batch(12)[:4] + batch()[:2], "warn"),
        (batch(12)[:5] + batch()[:1], "repeat"),
    ],
)
def test_paired_change(pairs, expected):
    CHECK.assertEqual(classify(pairs)["decision"], expected)


@pytest.mark.parametrize(
    ("repeat", "mode", "expected"),
    [
        (batch(12), "report", "warn"),
        (batch(12), "enforce", "fail"),
        (batch(10), "enforce", "fail"),
        (batch(), "enforce", "warn"),
    ],
)
def test_only_repeated_regressions_block(repeat, mode, expected):
    result = evidence(batch(12), repeat, mode)
    CHECK.assertEqual(result["decision"], expected)
    CHECK.assertAlmostEqual(result["change_pct"], 12)


@pytest.mark.parametrize(
    "pairs", [[(0, 100)], [(100, float("nan"))], [(100, -1)], []]
)
def test_invalid_measurements(pairs):
    with pytest.raises(ValueError):
        classify(pairs)


def test_missing_repeat():
    with pytest.raises(ValueError, match="Incomplete"):
        evidence(batch(12), batch()[:-1], "enforce")


@pytest.fixture
def runners(tmp_path, monkeypatch):
    """Stub worker processes with a controllable but persistent identity."""
    calls = []
    for side in ("base", "trial"):
        prefix = tmp_path / side
        (prefix / "bin").mkdir(parents=True)
        (prefix / "pyvenv.cfg").touch()
        shutil.copy(sys.executable, prefix / "bin/python")

    def run(command, adjust):
        root = Path(command[0]).parent.parent
        package = root / "site-packages" / "gana"
        case = command[command.index("--case") + 1]
        calls.append(root.name)
        sample = {
            "prefix": str(root),
            "python": command[0],
            "package_path": str(package / "__init__.py"),
            "native_path": str(package / "_native.so"),
            "package_sha256": "a" * 64,
            "native_sha256": "b" * 64,
            "workload_sha256": "c" * 64,
            "case": case,
            "size": "full",
            "rows": 8,
            "columns": 8,
            "terms": 8,
            "correct": True,
            "fault": "",
            "reason": "",
            "route": "native",
            **dict.fromkeys(compare_builds.METRICS, 100),
            "total_ns": 200,
            "sparse_ns": 220,
        }
        code = adjust(sample, root.name, len(calls))
        if code:
            return "", "worker failed", code
        return json.dumps(sample), "", 0

    def exercise(adjust, case="weighted", revision="base", mode="report"):
        def simulate(command, work, env, *, timeout):
            CHECK.assertEqual(timeout, 180)
            return run(command, adjust)

        monkeypatch.setattr(compare_builds, "capture_process", simulate)
        output = tmp_path / "results"
        code = compare_builds.main(
            [
                "--base-python",
                str(tmp_path / "base/bin/python"),
                "--candidate-python",
                str(tmp_path / "trial/bin/python"),
                "--base-revision",
                revision,
                "--mode",
                mode,
                "--case",
                case,
                "--output",
                str(output),
            ]
        )
        result = json.loads((output / "comparison.json").read_text())
        CHECK.assertTrue((output / "summary.md").is_file())
        CHECK.assertTrue((output / "samples.jsonl").exists())
        return code, result, calls

    return exercise


def test_repeat_order_and_verdict(runners):
    def slower(sample, side, count):
        if side == "trial":
            sample["construction_ns"] = 112
            sample["total_ns"] = 212

    code, result, calls = runners(slower, mode="enforce")
    CHECK.assertEqual(code, 1)
    CHECK.assertEqual(result["status"], "fail")
    CHECK.assertEqual(
        calls,
        ["base", "trial"]
        + ["base", "trial", "trial", "base"] * 3
        + ["trial", "base", "base", "trial"] * 3,
    )


@pytest.mark.parametrize(
    ("change", "code"),
    [
        ({"native_path": "/other/wheel/_native.so"}, 2),
        ({"construction_ns": None}, 2),
        ({"compilation_ns": 0}, 2),
        ({"native_sha256": ""}, 2),
        ({"sparse_ns": 0}, 2),
        ({"workload_sha256": "d" * 64}, 2),
        ({"correct": False, "fault": "shifted_rows"}, 1),
        ({"route": "compatibility"}, 1),
    ],
)
def test_invalid_sample(runners, change, code):
    def broken(sample, side, count):
        if side == "trial":
            sample.update(change)

    actual, _, calls = runners(broken)
    CHECK.assertEqual(actual, code)
    CHECK.assertEqual(len(calls), 2)


@pytest.mark.parametrize(
    "failure",
    [
        pytest.param(1, id="worker-error"),
        pytest.param(124, id="worker-timeout"),
        KeyError("terms"),
    ],
)
def test_incomplete_evidence(runners, failure):
    def broken(sample, side, count):
        if isinstance(failure, KeyError):
            raise failure
        return failure

    code, result, _ = runners(broken)
    CHECK.assertEqual(code, 2)
    CHECK.assertEqual(result["status"], "invalid")
    if isinstance(failure, int):
        CHECK.assertIn(f"exited with {failure}", result["error"])


@pytest.mark.parametrize(
    ("case", "revision", "expected"),
    [
        ("lag", "unrelated", 1),
        ("weighted", compare_builds.KNOWN_BASE, 1),
        ("lead", compare_builds.KNOWN_BASE, 0),
    ],
)
def test_known_baseline_is_scoped(runners, case, revision, expected):
    def known(sample, side, count):
        if side == "base":
            sample.update(correct=False, fault="shifted_rows")

    code, result, calls = runners(known, case, revision)
    CHECK.assertEqual(code, expected)
    if not code:
        CHECK.assertEqual(result["cases"][case]["decision"], "unpaired")
        CHECK.assertGreater(len(calls), 2)


def test_route_change_compares_matching_endpoints(runners):
    def changed(sample, side, count):
        if side == "base":
            sample.update(route="compatibility", compilation_ns=170)
        else:
            sample.update(sparse_ns=260)

    code, result, _ = runners(changed, mode="enforce")
    CHECK.assertEqual(code, 1)
    scores = result["cases"]["weighted"]["metrics"]
    CHECK.assertNotIn("compilation_ns", scores)
    CHECK.assertEqual(scores["sparse_ns"]["decision"], "fail")


def test_altered_result_after_warmup(runners):
    def altered(sample, side, count):
        warmup_calls = 2
        if count > warmup_calls:
            sample["terms"] = 7

    code, _, _ = runners(altered)
    CHECK.assertEqual(code, 2)
