"""Measure preparation, optimization, attachment and the first list read.

Run this file in a fresh process for each installed release wheel. Alternate
builds on the same CPU. Compare solve plus read alongside the separate stages
because a garbage collection can fall on either side of the API boundary.
"""

import gc
import json
from functools import wraps
from time import perf_counter_ns
from unittest.mock import patch

import numpy as np

from gana import I, Prg, V, inf, sigma
from gana.backends import highs


def dispatch(hours):
    """Use a named site and ordered hours with a unique feasible dispatch."""
    p = Prg()
    p.site = I("plant", "market")
    p.hour = I(size=hours)
    p.fuel = V(p.plant, p.hour)
    p.power = V(p.plant, p.hour)
    p.flow = V(p.plant, p.hour)
    p.demand = p.power == [1] * hours
    p.balance = p.power == p.flow
    p.conversion = p.fuel == 2 * p.flow
    p.cost = inf(3 * sigma(p.fuel))
    return p


def timed(function, times):
    """Record one call in milliseconds, preserving its original arguments."""

    @wraps(function)
    def measure(*args, **kwargs):
        start = perf_counter_ns()
        result = function(*args, **kwargs)
        times[function.__name__] = (perf_counter_ns() - start) / 1e6
        return result

    return measure


def trial(hours):
    """Measure the public solve with its normal history and solver settings."""
    gc.collect()
    p = dispatch(hours)
    times = {}
    with (
        patch.object(
            highs, "prepare_solve", timed(highs.prepare_solve, times)
        ),
        patch.object(highs, "optimize", timed(highs.optimize, times)),
        patch.object(Prg, "_attach_direct", timed(Prg._attach_direct, times)),
    ):
        start = perf_counter_ns()
        p.opt()
        solved = perf_counter_ns()
        output = p.fuel.output(aslist=True)
        end = perf_counter_ns()
    np.testing.assert_equal(p.obj(), hours * 6)
    np.testing.assert_equal(output, [2] * hours)
    if "_attach_direct" not in times:
        message = "Benchmark requires direct solver transfer"
        raise RuntimeError(message)
    times.update(
        solve=(solved - start) / 1e6,
        read=(end - solved) / 1e6,
        solve_and_read=(end - start) / 1e6,
    )
    return times


if __name__ == "__main__":
    trial(24)
    print(json.dumps(trial(8760)))
