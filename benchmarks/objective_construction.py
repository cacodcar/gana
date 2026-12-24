"""Time a fixed charge and two prices per column on a registered grid.

Use a fresh process and the same CPU for each wheel. The model has one
idle column. Each active column earns a credit of one against a cost of
three. Timings exclude registration, validation and solving.
"""

import gc
import json
from statistics import median
from time import perf_counter_ns

import numpy as np

from gana import I, Prg, V, inf, sigma


def trial(p, prices, total, size):
    """Time independent reads as well as the reduction through capture."""
    gc.collect()
    start = perf_counter_ns()
    shifted = total + 7
    charge = perf_counter_ns()
    obj = inf(shifted)
    capture = perf_counter_ns()
    vector = p.C
    dense = perf_counter_ns()
    mapping = p.bill.matrix
    sparse = perf_counter_ns()
    fresh = inf(sigma(prices) + 7)
    reduced = perf_counter_ns()
    np.testing.assert_equal(
        [obj.constant, fresh.constant, p.bill.constant], [7, 7, 7]
    )
    np.testing.assert_array_equal(vector, [2] * size + [0])
    expected = dict.fromkeys(range(size), 2)
    for costs in (fresh.matrix, obj.matrix, mapping):
        np.testing.assert_equal(costs == expected, True)
    return {
        "charge_and_capture_ms": (capture - start) / 1e6,
        "capture_ms": (capture - charge) / 1e6,
        "vector_ms": (dense - capture) / 1e6,
        "mapping_ms": (sparse - dense) / 1e6,
        "reduce_charge_capture_ms": (reduced - sparse) / 1e6,
    }


def main(size=100_000):
    """Use one warm-up and five measured trials for each process median."""
    p = Prg()
    p.hour = I(size=size)
    p.dispatch = V(p.hour)
    p.idle = V()
    prices = 3 * p.dispatch - p.dispatch
    total = sigma(prices)
    p.bill = inf(total + 7)
    trial(p, prices, total, size)
    measurements = [trial(p, prices, total, size) for _ in range(5)]
    return {
        key: median(row[key] for row in measurements)
        for key in measurements[0]
    }


if __name__ == "__main__":
    print(json.dumps(main()))
