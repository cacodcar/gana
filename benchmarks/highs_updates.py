"""Measure a coefficient write through a complete HiGHS reoptimization.

Run with an installed release wheel in a fresh process. Use identical CPU
affinity for both builds and alternate their order. The time includes
Gana's solution capture. Checks and the initial solve are outside each edit.
"""

import gc
import json
import resource
from time import perf_counter_ns

import numpy as np

from gana import I, P, Prg, V, sigma, sup

CAPACITY = 12


def dispatch(sites):
    """Give each site a binding capacity and a unique cheapest hour."""
    p = Prg()
    p.site, p.hour = I(size=sites), I(size=24)
    p.w = P(p.hour, _=list(range(1, 25)))
    p.x = V(p.site, p.hour)
    p.limit = sigma(p.w * (2 * p.x), p.hour) <= CAPACITY
    p.goal = sup(sigma(p.x))
    return p


def measure(sites, count):
    """Each site edit reduces its optimal allocation from six to four."""
    p = dispatch(sites)
    expected = np.zeros((sites, 24))
    expected[:, 0] = 6
    elapsed = []
    reused = 0
    with p.reuse(solver=True):
        start = perf_counter_ns()
        p.opt()
        initial = (perf_counter_ns() - start) / 1e6
        objectives = [6 * sites]
        np.testing.assert_equal(p.obj(), objectives[0])
        for n in range(count):
            site = (37 * n + 3) % sites
            x = p.x(p.site[site], p.hour)
            previous = p.formulation
            start = perf_counter_ns()
            weights = P(p.hour, _=[3, *range(4, 49, 2)])
            p.limit |= sigma(weights * x, p.hour) <= CAPACITY
            p.opt()
            elapsed.append((perf_counter_ns() - start) / 1e6)
            reused += int(previous is p.formulation)
            expected[site, 0] = 4
            objectives.append(objectives[-1] - 2)
            np.testing.assert_equal(p.status, "optimal")
            np.testing.assert_equal(p.obj(), objectives[-1])
            np.testing.assert_allclose(
                p.formulation.getSolution().col_value,
                expected.ravel(),
                rtol=0,
                atol=1e-8,
            )
        np.testing.assert_equal(
            [p.obj(n_sol=i) for i in range(count + 1)], objectives
        )
    return {
        "first_ms": initial,
        "edits_ms": elapsed,
        "reused": reused,
        "objective": objectives[-1],
        "peak_mib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
    }


if __name__ == "__main__":
    measure(10, 2)
    gc.collect()
    print(json.dumps(measure(1000, 6)))
