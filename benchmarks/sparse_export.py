"""Measure the first and reused A_sparse exports after one coefficient edit.

Run this file from the command line on Linux with a release wheel installed.
Compare fresh processes in alternating order on the same CPU.
"""

import argparse
import gc
import json
from time import perf_counter_ns, process_time_ns

import numpy as np
from weighted_sum import change_site, check, construct, peak_mib


def export(p):
    """Include the public property access and exclude validation."""
    start, cpu = perf_counter_ns(), process_time_ns()
    matrix = p.A_sparse
    return (
        matrix,
        (perf_counter_ns() - start) / 1e6,
        (process_time_ns() - cpu) / 1e6,
    )


def measure(sites):
    """The first read compiles the edit and the second reuses those rows."""
    warm, _, _ = construct(10)
    export(warm)
    del warm
    gc.collect()
    p, original, _ = construct(sites)
    change_site(p, sites // 2)
    with p.reuse():
        first, cold_ms, cold_cpu = export(p)
        peak = peak_mib()
        snapshot = p._compile_constraints()
        second, cached_ms, cached_cpu = export(p)
        if snapshot is None or snapshot is not p._compile_constraints():
            message = "Expected the same native compilation"
            raise AssertionError(message)
    check(first, sites, True)
    first.data[:] = first.indices[:] = first.indptr[:] = 0
    check(second, sites, True)
    check(original, sites, False)
    for values, expected in zip(
        (second.data, second.indices, second.indptr),
        snapshot.parts(),
        strict=True,
    ):
        np.testing.assert_array_equal(values, expected)
    return {
        "sites": sites,
        "entries": second.nnz,
        "first_ms": cold_ms,
        "first_cpu_ms": cold_cpu,
        "first_peak_mib": peak,
        "reused_ms": cached_ms,
        "reused_cpu_ms": cached_cpu,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sites", type=int, default=4000)
    print(json.dumps(measure(parser.parse_args().sites)))
