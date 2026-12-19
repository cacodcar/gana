"""Regression checks for the construction benchmark's trust boundaries."""

import json
import sys
from unittest import TestCase

import compare_builds
import pytest

import quality

CHECK = TestCase()
MERGED_BASE = "64d8eb5976d24af3d2a54ff2163eb76d00875f13"


@pytest.mark.parametrize("case", ["lag", "lead"])
def test_post_region_merge_baseline(case):
    """Only a recognized defect on the base side can be timed unpaired."""
    sample = {"route": "compatibility", "workload_sha256": "same"}
    valid = dict(sample, correct=True)
    old = dict(sample, correct=False, fault="shifted_rows", reason="padding")
    wrong = dict(old, fault="formulation", reason="wrong coefficient")
    check = compare_builds._check_pair
    CHECK.assertEqual(check(case, MERGED_BASE, old, valid), "unpaired")
    CHECK.assertEqual(check(case, MERGED_BASE, valid, valid), "paired")
    for base, candidate in ((old, old), (valid, old), (wrong, valid)):
        with pytest.raises(compare_builds.Regression):
            check(case, MERGED_BASE, base, candidate)
    with pytest.raises(compare_builds.Regression):
        check(case, "unrelated", old, valid)


def test_reject_foreign_interpreter_before_first_launch(tmp_path, monkeypatch):
    """A valid first worker must not start if the second command is invalid."""
    base = tmp_path / "base"
    trial = tmp_path / "trial"
    for prefix in (base, trial):
        (prefix / "bin").mkdir(parents=True)
        (prefix / "pyvenv.cfg").touch()
    (base / "bin/python").symlink_to(sys.executable)
    (trial / "bin/python").write_text("not a Python interpreter")
    output = tmp_path / "results"

    def unexpected(*args, **kwargs):
        pytest.fail("started a worker before validating both interpreters")

    monkeypatch.setattr(compare_builds, "_measure", unexpected)
    result = compare_builds.main(
        [
            "--base-python",
            str(base / "bin/python"),
            "--candidate-python",
            str(trial / "bin/python"),
            "--output",
            str(output),
        ]
    )
    CHECK.assertEqual(result, 2)
    report = json.loads((output / "comparison.json").read_text())
    CHECK.assertEqual(report["status"], "invalid")
    CHECK.assertIn("interpreter", report["error"])
    CHECK.assertEqual((output / "samples.jsonl").read_text(), "")


def test_shared_runner_reports_timeout(tmp_path):
    """A timeout remains distinguishable from a malformed worker record."""
    stdout, stderr, code = quality.capture_process(
        [sys.executable, "-c", "import time; time.sleep(1)"],
        tmp_path,
        {},
        timeout=0,
    )
    CHECK.assertEqual(code, 124)
    CHECK.assertEqual(stdout, "")
    CHECK.assertIn("exceeded 0 seconds", stderr)
