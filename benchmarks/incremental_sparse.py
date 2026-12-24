"""Time 24 coefficient edits with and without incremental compilation.

Run once per installed Linux release wheel in alternating fresh processes.
Each cycle measures the write, native compile and detached public export.
"""

import gc
import json
from time import perf_counter_ns, process_time_ns

import numpy as np
from weighted_sum import HOURS, TERMS, construct, peak_mib


def clock():
    """Record elapsed and process time in nanoseconds."""
    return perf_counter_ns(), process_time_ns()


def elapsed(start, end):
    """Return both durations in milliseconds."""
    return [(b - a) / 1e6 for a, b in zip(start, end, strict=True)]


def measure():
    """Compare each new matrix and its predecessor with an independent edit."""
    sites = 4000
    construct(10)
    gc.collect()
    p, original, _ = construct(sites)
    cycles = []
    with p.reuse():
        start = clock()
        first = p._compile_constraints()
        cold = elapsed(start, clock())
        pristine = previous = p.A_sparse
        expected = pristine.data.copy()
        for n in range(24):
            row = (sites // 2 + 137 * n) % sites
            term = 13 * n % (TERMS - 1)
            values = p.limit[row].A
            update = 0 if n % 3 == 1 else values[term] + 1
            start = clock()
            values[term] = update
            written = clock()
            compiled = p._compile_constraints()
            ready = clock()
            current = p.A_sparse
            end = clock()
            cycles.append(
                {
                    "write": elapsed(start, written),
                    "compile": elapsed(written, ready),
                    "export": elapsed(ready, end),
                    "total": elapsed(start, end),
                }
            )
            if compiled is None or compiled is not p._compile_constraints():
                message = "Expected a stable native snapshot"
                raise AssertionError(message)
            np.testing.assert_array_equal(previous.data, expected)
            expected[row * TERMS + term] = update
            np.testing.assert_array_equal(current.data, expected)
            np.testing.assert_array_equal(current.indices, pristine.indices)
            np.testing.assert_array_equal(current.indptr, pristine.indptr)
            previous = current
        peak = peak_mib()
    for snapshot in first, original:
        np.testing.assert_array_equal(snapshot.parts()[0], pristine.data)
    return {
        "sites": sites,
        "hours": HOURS,
        "entries": pristine.nnz,
        "peak_mib": peak,
        "cold": cold,
        "cycles": cycles,
    }


if __name__ == "__main__":
    print(json.dumps(measure()))
