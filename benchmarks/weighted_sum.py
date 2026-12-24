"""Measure one weighted sum in a fresh process with an installed Gana wheel.

Run on Linux. Pin the same CPU for both wheels and alternate their order.
Use --edit separately to measure the first named merge and subsequent compilation.
"""

import argparse
import gc
import json
import resource
from time import perf_counter_ns

import numpy as np

from gana import I, P, Prg, V, sigma

HOURS = 24
TERMS = 3 * HOURS + 1


def peak_mib():
    """Linux process high water mark, including imports."""
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024


def construct(sites):
    """Measure through construction of the first native sparse matrix."""
    start = perf_counter_ns()
    p = Prg()
    p.site, p.hour = I(size=sites), I(size=HOURS)
    p.cap = V(p.site)
    p.w = P(p.hour, _=list(range(1, HOURS + 1)))
    p.x, p.y, p.z = (V(p.site, p.hour) for _ in range(3))
    declared = perf_counter_ns()
    total = sigma(p.w * (2 * p.x + 3 * p.y - p.z), p.hour)
    formed = perf_counter_ns()
    p.limit = total <= p.cap
    registered = perf_counter_ns()
    compiled = p._compile_constraints()
    end = perf_counter_ns()
    stats = {
        "sites": sites,
        "declare_ms": (declared - start) / 1e6,
        "expression_ms": (formed - declared) / 1e6,
        "register_ms": (registered - formed) / 1e6,
        "compile_ms": (end - registered) / 1e6,
        "total_ms": (end - start) / 1e6,
        "peak_mib": peak_mib(),
    }
    return p, compiled, stats


def check(matrix, sites, edited):
    """Derive each occurrence independently from family, site and hour."""
    np.testing.assert_equal(matrix.shape, (sites, TERMS * sites))
    if edited:
        data, indices, starts = matrix.data, matrix.indices, matrix.indptr
    else:
        data, indices, starts = matrix.parts()
        np.testing.assert_array_equal(matrix.rhs(), np.zeros(sites))
    np.testing.assert_array_equal(starts, np.arange(sites + 1) * TERMS)
    columns = np.arange(sites * HOURS).reshape(sites, HOURS) + sites
    entries = np.asarray(data).reshape(sites, TERMS)
    ids = np.asarray(indices).reshape(sites, TERMS)
    for i, factor in enumerate((2, 3, -1)):
        expected = np.tile(factor * np.arange(1, HOURS + 1), (sites, 1))
        if edited and i == 0:
            expected[sites // 2, 0] += 1
        np.testing.assert_array_equal(entries[:, i:-1:3], expected)
        np.testing.assert_array_equal(
            ids[:, i:-1:3], columns + i * sites * HOURS
        )
    np.testing.assert_array_equal(entries[:, -1], -1)
    np.testing.assert_array_equal(ids[:, -1], np.arange(sites))


def change_site(p, position):
    """Increase the first hourly weight on x at one site."""
    site = p.site[position]
    x, y, z = (family(site, p.hour) for family in (p.x, p.y, p.z))
    weights = P(p.hour, _=[3, *range(4, 2 * HOURS + 1, 2)])
    row = weights * x + p.w * (3 * y - z)
    p.limit |= sigma(row, p.hour) <= p.cap(site)


def measure(sites, edit):
    """Check the old snapshot outside the timed sections."""
    construct(10)
    gc.collect()
    p, matrix, stats = construct(sites)
    start = perf_counter_ns()
    row = p.limit[sites // 2].function
    terms, ids = list(row.A), list(row.P)
    stats["read_ms"] = (perf_counter_ns() - start) / 1e6
    if edit:
        start = perf_counter_ns()
        change_site(p, sites // 2)
        changed = perf_counter_ns()
        current = p.A_sparse
        stats["recompile_ms"] = (perf_counter_ns() - changed) / 1e6
        stats["edit_ms"] = (changed - start) / 1e6
        stats["edit_peak_mib"] = peak_mib()
        check(current, sites, True)
    check(matrix, sites, False)
    values, columns, _ = matrix.parts()
    start_id = (sites // 2) * TERMS
    np.testing.assert_array_equal(terms, values[start_id : start_id + TERMS])
    np.testing.assert_array_equal(ids, columns[start_id : start_id + TERMS])
    return stats


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sites", type=int, default=4000)
    parser.add_argument("--edit", action="store_true")
    args = parser.parse_args()
    print(json.dumps(measure(args.sites, args.edit)))
