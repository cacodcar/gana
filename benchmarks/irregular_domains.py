"""Time two reductions and one column selection on a previously declared grid.

Run with each installed wheel in fresh processes on the same Linux CPU.
The benchmark checks the retained columns outside the timed operations.
"""

import gc
import json
from statistics import median
from time import perf_counter_ns, process_time_ns

import numpy as np

from gana import I, Prg, V, sigma


def models(sites, hours=24, units=4):
    """Each site has some inactive units and some entirely inactive hours."""
    p = Prg()
    p.s, p.h, p.u = I(size=sites), I(size=hours), I(size=units)
    x = V(p.s, p.h, p.u)
    keys = list(x.map)
    site, hour, unit = np.indices((sites, hours, units))
    mask = ((site + hour) % 5 != 0) & ((hour + unit) % 3 != 0)
    for n in np.flatnonzero(~mask.ravel()):
        del x.map[keys[n]]
    p.x = x
    p.y = V(p.s, p.h)
    reverse = p.y(p.s[::-1], p.h[::-2])
    columns = np.arange(sites * hours).reshape(sites, hours)
    expected = len(p.x) + columns[::-1, ::-2]
    return p, reverse, mask, expected


def measure(build):
    """Measure one construction without charging for cleanup or validation."""
    gc.collect()
    start, cpu = perf_counter_ns(), process_time_ns()
    result = build()
    return (
        (perf_counter_ns() - start) / 1e6,
        (process_time_ns() - cpu) / 1e6,
        result,
    )


def trial(p, reverse, mask, expected):
    """Check every occurrence in the original order, including skipped cells."""
    elapsed, cpu, total = measure(lambda: sigma(sigma(p.x, p.u), p.h))
    group = elapsed, cpu
    elapsed, cpu, value = measure(lambda: 3 * reverse - 2)
    np.testing.assert_equal(len(total), len(p.s))
    start = 0
    for i, width in enumerate(mask.sum(axis=(1, 2))):
        end = start + int(width)
        np.testing.assert_array_equal(
            total._native_batch.columns(i), np.arange(start, end)
        )
        start = end
    np.testing.assert_equal(start, len(p.x))
    rows = value._native_batch
    np.testing.assert_array_equal(
        [rows.columns(n)[0] for n in range(len(rows))], expected.ravel()
    )
    np.testing.assert_array_equal(rows.offsets(), np.full(expected.size, -2))
    np.testing.assert_array_equal(
        [rows.coefficients(n) for n in range(len(rows))],
        np.full((expected.size, 1), 3),
    )
    return *group, elapsed, cpu


if __name__ == "__main__":
    data = models(1000)
    trial(*data)
    runs = [trial(*data) for _ in range(5)]
    names = ("nested_ms", "nested_cpu_ms", "reverse_ms", "reverse_cpu_ms")
    summary = dict(
        zip(names, map(median, zip(*runs, strict=True)), strict=True)
    )
    print(
        json.dumps(dict(summary, active=len(data[0].x), selected=len(data[1])))
    )
