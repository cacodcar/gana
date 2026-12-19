"""Compare model construction in two isolated Gana environments."""

import argparse
import filecmp
import json
import os
import re
import sys
from math import isfinite
from pathlib import Path
from statistics import median
from typing import Any

from quality import capture_process

WORKER = Path(__file__).resolve().with_name("build_worker.py")
CASES = ("weighted", "inventory", "unshifted", "lag", "lead")
METRICS = (
    "construction_ns",
    "compilation_ns",
    "construction_rss_kib",
    "compilation_rss_kib",
)
KNOWN_BASE = "2091fc32ca0b75bb55fdb6ccdfab3fae7f2c186a"
SHIFTED_BASES = {KNOWN_BASE, "64d8eb5976d24af3d2a54ff2163eb76d00875f13"}
PAIRS = 6
WARNING = 5
REPEAT = 10


def _changes(pairs):
    """Use the original paired denominator and retain outliers."""
    if not pairs or any(
        not isfinite(v) or v <= 0 for pair in pairs for v in pair
    ):
        message = "Measurements must be finite and positive"
        raise ValueError(message)
    return [100 * (b - a) / a for a, b in pairs]


def classify(pairs):
    """Assess each metric on its own paired observations."""
    changes = _changes(pairs)
    change = median(changes)
    worse = sum(x > 0 for x in changes)
    decision = "pass"
    if change >= REPEAT and worse >= len(pairs) - 1:
        decision = "repeat"
    elif change >= WARNING:
        decision = "warn"
    return {
        "base": median(a for a, _ in pairs),
        "candidate": median(b for _, b in pairs),
        "change_pct": change,
        "worse": worse,
        "decision": decision,
    }


def evidence(first, repeat, mode):
    """Only a confirmed regression in the same metric can block a build."""
    result = classify(first)
    if result["decision"] == "repeat":
        if len(first) != len(repeat):
            message = "Incomplete repeat batch"
            raise ValueError(message)
        result["repeat"] = second = classify(repeat)
        confirmed = second["decision"] == "repeat"
        result["confirmed"] = confirmed
        result["decision"] = (
            "fail" if confirmed and mode == "enforce" else "warn"
        )
    return result


class Regression(Exception):
    """A numerical or structural check failed, independent of timing."""


def _require(condition, reason):
    if not condition:
        raise ValueError(reason)


def _check_interpreter(python: Path) -> None:
    """Require a venv made from this Python, allowing links and copies."""
    _require(python.is_absolute(), "Use absolute paths")
    _require(
        python.parent.name == "bin"
        and (python.parent.parent / "pyvenv.cfg").is_file()
        and python.is_file()
        and (
            python.samefile(sys.executable)
            or filecmp.cmp(python, sys.executable, shallow=False)
        ),
        f"Expected a virtual environment using this interpreter: {python}",
    )


def _measure(python, case, size):
    """Use the selected venv, including when the caller is running pytest."""
    env = {
        key: val
        for key, val in os.environ.items()
        if not key.startswith(("PYTHON", "COV_", "COVERAGE_", "PYTEST"))
    }
    env.update(
        PYTHONHASHSEED="0",
        PYTHONDONTWRITEBYTECODE="1",
        OMP_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        MPLBACKEND="Agg",
    )
    args = [str(python), "-P", "-s", str(WORKER), "--case", case]
    if size != "full":
        args.append(f"--{size}")
    stdout, stderr, code = capture_process(args, Path.cwd(), env, timeout=180)
    if code:
        message = f"{case} worker exited with {code}: {stderr.strip()}"
        raise ValueError(message)
    sample = json.loads(stdout)
    _require(isinstance(sample, dict), "Worker did not return a record")
    return sample


def _validate(sample, python, case, size):
    """Reject the wrong interpreter, checkout, or incomplete observation."""
    prefix = python.parent.parent.resolve()
    _require(Path(sample["prefix"]).resolve() == prefix, "Wrong environment")
    _require(sample["python"] == str(python), "Wrong interpreter")
    for key in ("package_path", "native_path"):
        path = Path(sample[key]).resolve()
        _require(path.is_relative_to(prefix), f"Unexpected import {path}")
    _require(sample["case"] == case and sample["size"] == size, "Wrong case")
    _require(sample["route"] in ("native", "compatibility"), "Unknown route")
    for key in (*METRICS, "total_ns", "sparse_ns", "rows", "columns", "terms"):
        value = sample[key]
        _require(type(value) is int and value > 0, f"Invalid {key}")
    _require(type(sample["correct"]) is bool, "Missing correctness verdict")
    for key in ("package_sha256", "native_sha256", "workload_sha256"):
        _require(re.fullmatch("[a-f0-9]{64}", sample[key]), f"Bad {key}")


def _known_shift(case, revision, sample):
    """Never time a speedup against the known truncated shifted rows."""
    return (
        revision in SHIFTED_BASES
        and case in ("lag", "lead")
        and not sample["correct"]
        and sample["fault"] == "shifted_rows"
    )


def _identity(sample):
    return tuple(
        sample[name]
        for name in (
            "package_sha256",
            "native_sha256",
            "workload_sha256",
            "route",
            "rows",
            "columns",
            "terms",
            "correct",
        )
    )


def _check_pair(case, revision, base, candidate):
    _require(
        base["workload_sha256"] == candidate["workload_sha256"],
        "Workload mismatch",
    )
    if not candidate["correct"]:
        message = f"{case} candidate failed — {candidate['reason']}"
        raise Regression(message)
    if base["route"] == "native" and candidate["route"] != "native":
        message = f"{case} lost native compilation"
        raise Regression(message)
    if _known_shift(case, revision, base):
        return "unpaired"
    if not base["correct"]:
        message = f"{case} base failed — {base['reason']}"
        raise Regression(message)
    return "paired" if base["route"] == candidate["route"] else "changed"


def _observe(args, case, phase, index, stream, side):
    python = getattr(args, f"{side}_python")
    revision = getattr(args, f"{side}_revision")
    sample = _measure(python, case, args.size)
    sample.update(side=side, revision=revision, phase=phase, pair=index)
    print(json.dumps(sample, allow_nan=False), file=stream, flush=True)
    _validate(sample, python, case, args.size)
    return sample


def _pair(args, case, phase, index, stream):
    """Run sequentially, alternating order and reversing on the retry."""
    sides = ["base", "candidate"]
    if bool(index % 2) != (phase == "repeat"):
        sides.reverse()
    results = {
        side: _observe(args, case, phase, index, stream, side)
        for side in sides
    }
    return results["base"], results["candidate"]


def _batch(args, case, phase, stream, expected, metrics):
    pairs: dict[str, list] = {name: [] for name in (*metrics, "total_ns")}
    for index in range(args.pairs):
        pair = _pair(args, case, phase, index, stream)
        _check_pair(case, args.base_revision, *pair)
        _require(
            tuple(map(_identity, pair)) == expected,
            "Worker or matrix changed between pairs",
        )
        for name, values in pairs.items():
            values.append((pair[0][name], pair[1][name]))
    return pairs


def _compare(args, case, stream):
    warm = _pair(args, case, "warmup", 0, stream)
    route = _check_pair(case, args.base_revision, *warm)
    expected = tuple(map(_identity, warm))
    if route == "unpaired":
        # The base is invalid. Time only the corrected model.
        observations = []
        for index in range(args.pairs):
            sample = _observe(
                args, case, "unpaired", index, stream, "candidate"
            )
            _check_pair(case, args.base_revision, warm[0], sample)
            _require(_identity(sample) == expected[1], "Changed candidate")
            observations.append(sample)
        return {
            "decision": route,
            "candidate": {
                k: median(row[k] for row in observations)
                for k in (*METRICS, "total_ns")
            },
        }
    metrics = (
        METRICS
        if route == "paired"
        else ("construction_ns", "construction_rss_kib", "sparse_ns")
    )
    first = _batch(args, case, "first", stream, expected, metrics)
    repeat = {}
    if any(classify(first[key])["decision"] == "repeat" for key in metrics):
        repeat = _batch(args, case, "repeat", stream, expected, metrics)
    scores = {
        k: evidence(first[k], repeat.get(k, []), args.mode) for k in metrics
    }
    return {
        "decision": _worst(scores),
        "metrics": scores,
        "total": (
            {**classify(first["total_ns"]), "decision": "context"}
            if route == "paired"
            else None
        ),
        "route": route,
    }


def _worst(results):
    decisions = [r["decision"] for r in results.values()]
    if "fail" in decisions:
        return "fail"
    return "warn" if any(d != "pass" for d in decisions) else "pass"


def _rows(case, result):
    if result["decision"] == "unpaired":
        for key, value in result["candidate"].items():
            yield f"| {case} | {key} | — | {value:g} | — | — | unpaired |"
        return
    for metric, row in result["metrics"].items():
        repeat = row.get("repeat")
        change = f"{repeat['change_pct']:+.2f}%" if repeat else "—"
        yield (
            f"| {case} | {metric} | {row['base']:g} | {row['candidate']:g} "
            f"| {row['change_pct']:+.2f}% | {change} | {row['decision']} |"
        )

    if row := result["total"]:
        yield (
            f"| {case} | total_ns | {row['base']:g} | {row['candidate']:g} "
            f"| {row['change_pct']:+.2f}% | — | context |"
        )


def _report(path, report):
    path.joinpath("comparison.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    lines = [
        f"## Model construction · {report['status']} ({report['mode']})",
        "",
        f"Base `{report['base']}` · Candidate `{report['candidate']}`",
        "",
        "| Case | Metric | Base | Candidate | Change | Repeat | Result |",
        "|---|---|---:|---:|---:|---:|---|",
    ]
    for case, result in report["cases"].items():
        lines.extend(_rows(case, result))
    if "error" in report:
        lines.extend(["", report["error"]])
    lines.extend(
        [
            "",
            "Changes use paired medians. Unpaired means the original base "
            "discarded shifted terms. A change of compilation path omits "
            "incomparable compilation figures.",
        ]
    )
    path.joinpath("summary.md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )


def _arguments(argv):
    parser = argparse.ArgumentParser(description=__doc__)
    for side in ("base", "candidate"):
        parser.add_argument(f"--{side}-python", type=Path, required=True)
        parser.add_argument(f"--{side}-revision", default="local")
    parser.add_argument("--case", action="append", choices=CASES)
    sizes = parser.add_mutually_exclusive_group()
    for size in ("small", "ci"):
        sizes.add_argument(
            f"--{size}", action="store_const", dest="size", const=size
        )
    parser.set_defaults(size="full")
    parser.add_argument("--pairs", type=int, default=PAIRS)
    parser.add_argument(
        "--mode", choices=("report", "enforce"), default="report"
    )
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args(argv)


def main(argv=None) -> int:
    """Save partial evidence even when workers fail or are incomparable."""
    args = _arguments(argv)
    output = args.output
    output.mkdir(exist_ok=False, parents=True)
    results: dict[str, dict] = {}
    report: dict[str, Any] = {
        "mode": args.mode,
        "cases": results,
        "base": args.base_revision,
        "candidate": args.candidate_revision,
        "pairs": args.pairs,
        "size": args.size,
    }
    with (output / "samples.jsonl").open("w", encoding="utf-8") as stream:
        try:
            _require(args.pairs >= PAIRS, "Use at least six pairs")
            paths = (args.base_python, args.candidate_python)
            prefixes = {p.parent.parent.resolve() for p in paths}
            _require(len(prefixes) == len(paths), "Use separate environments")
            for python in paths:
                _check_interpreter(python)
            for case in args.case or CASES:
                results[case] = _compare(args, case, stream)
            report["status"] = _worst(results)
        except Regression as exc:
            report.update(status="fail", error=str(exc))
        except (OSError, ValueError, TypeError, KeyError) as exc:
            report.update(status="invalid", error=str(exc))
    _report(output, report)
    return {"fail": 1, "invalid": 2}.get(report["status"], 0)


if __name__ == "__main__":
    raise SystemExit(main())
