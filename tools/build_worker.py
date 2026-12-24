"""Measure one model in a fresh Linux process against its installed wheel."""

import argparse
import hashlib
import json
import sys
from importlib import import_module
from pathlib import Path
from time import perf_counter_ns

from scipy.sparse import csr_matrix

import gana
from gana import _native
from gana.backends.native.constraints import compile_program

if sys.platform == "linux":
    import resource

# Isolated Python (-I or -P) excludes the script's own directory. Load only
# the sibling workloads here, after importing Gana from the selected wheel.
if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent))

import build_cases


def _peak_kib() -> int:
    """Return the cumulative high water mark, in KiB on Linux."""
    if sys.platform != "linux":
        message = "Model construction RSS measurements require Linux"
        raise OSError(message)
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss


def _package_hash(root: Path) -> str:
    """Fingerprint every installed Python module, independent of its venv."""
    digest = hashlib.sha256()
    for module in sorted(root.rglob("*.py")):
        digest.update(module.relative_to(root).as_posix().encode())
        digest.update(b"\0")
        digest.update(hashlib.sha256(module.read_bytes()).digest())
    return digest.hexdigest()


def run_case(case: str, size: str = "full") -> dict:
    """Measure construction and first sparse compilation without a solver."""
    # Resolve lazily imported compatibility modules before either timer.
    import_module("gana.backends.native.membership")
    import_module("gana.storage.members")
    workload = build_cases.prepare(case, size)
    start = perf_counter_ns()
    program = workload.build()
    built = perf_counter_ns()
    construction_rss = _peak_kib()

    compiling = perf_counter_ns()
    compiled = compile_program(program)
    if compiled is None:
        if hasattr(type(program), "_exact_rows"):
            exact = program._exact_rows()
            matrix = csr_matrix(exact.parts(), shape=exact.shape, dtype=float)
            rhs = exact.rhs()
        else:
            matrix = program._legacy_sparse_constraints()
            rhs = [row.B for row in program.cons()]
    end = perf_counter_ns()
    compilation_rss = _peak_kib()

    # Inspect a detached sparse result only after both RSS checkpoints.
    sparse_end = end
    if compiled is not None:
        matrix = csr_matrix(
            compiled.parts(), shape=compiled.shape, dtype=float
        )
        rhs = compiled.rhs()
        sparse_end = perf_counter_ns()
    reason = workload.check(program, matrix, rhs)
    fault = "formulation" if reason else ""
    if reason == build_cases.SHIFTED_ROWS:
        fault = "shifted_rows"
    package = Path(gana.__file__).resolve()
    native = Path(_native.__file__).resolve()
    definition = (
        Path(build_cases.__file__).read_bytes() + Path(__file__).read_bytes()
    )
    return {
        "case": case,
        "size": size,
        "correct": not reason,
        "reason": reason,
        "fault": fault,
        "route": "compatibility" if compiled is None else "native",
        "construction_ns": built - start,
        "compilation_ns": end - compiling,
        "total_ns": end - start,
        "sparse_ns": sparse_end - start,
        "construction_rss_kib": construction_rss,
        "compilation_rss_kib": compilation_rss,
        "rows": matrix.shape[0],
        "columns": matrix.shape[1],
        "terms": int(matrix.nnz),
        "prefix": sys.prefix,
        "python": sys.executable,
        "package_path": str(package),
        "package_sha256": _package_hash(package.parent),
        "native_path": str(native),
        "native_sha256": hashlib.sha256(native.read_bytes()).hexdigest(),
        "workload_sha256": hashlib.sha256(
            definition + f"{case}/{size}".encode()
        ).hexdigest(),
    }


def main() -> None:
    """Emit mathematical mismatches as evidence. Let worker errors escape."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", required=True, choices=build_cases.SIZES)
    sizes = parser.add_mutually_exclusive_group()
    sizes.add_argument(
        "--small", dest="size", action="store_const", const="small"
    )
    sizes.add_argument("--ci", dest="size", action="store_const", const="ci")
    parser.set_defaults(size="full")
    args = parser.parse_args()
    result = run_case(args.case, args.size)
    print(json.dumps(result, allow_nan=False))


if __name__ == "__main__":
    main()
