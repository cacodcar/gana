"""Measure solver matrix preparation and explicit symbolic assignment.

Run the prior and current wheels in separate processes on the same CPU.
The first measurement stops before PPOPT normalizes the input. The second
includes the independent copy made by Prg.instantiate.
"""

import gc
import json
from statistics import median
from time import perf_counter_ns

import numpy as np

from gana import I, P, Prg, T, V, sigma
from gana.backends.native import constraints


def matrices(size=384):
    """Read both column spaces, the RHS and all equality flags together."""
    p = Prg()
    p.hour = I(size=size)
    p.x = V(p.hour)
    p.demand = T(p.hour, _=(1, 4))
    amount, limit = 5, 7
    p.balance = sigma(p.x - p.demand) == amount
    p.cap = 2 * (p.x - p.demand) + p.x <= limit
    project = getattr(constraints, "parametric_rows", None)
    gc.collect()
    start = perf_counter_ns()
    if project is None:
        a, b, f = p.A, p.B, p.F
        flags = [row.eq for row in p.cons()]
    else:
        a, b, f, flags = project(p)
    elapsed = perf_counter_ns() - start
    eye, total = np.eye(size), np.ones(size)
    np.testing.assert_array_equal(a, np.vstack((3 * eye, total)))
    np.testing.assert_array_equal(b, [limit] * size + [amount])
    np.testing.assert_array_equal(f, np.vstack((2 * eye, total)))
    np.testing.assert_array_equal(flags, [False] * size + [True])
    return elapsed / 1e6


def binding(size=4096):
    """Resolve a shared price expression across the entire time axis."""
    p = Prg()
    p.hour = I(size=size)
    p.price = P(p.hour, sym=True)
    p.fee = P(p.hour, sym=True)
    p.rate = P(sym=True)
    gross = p.price * p.rate - p.fee
    p.net = (gross + gross) / 2 + 1
    price = list(range(size))
    fee = [i % 5 for i in price]
    gc.collect()
    start = perf_counter_ns()
    q = p.instantiate(price=price, fee=fee, rate=2)
    elapsed = perf_counter_ns() - start
    expected = 2 * np.array(price) - np.array(fee) + 1
    np.testing.assert_array_equal(list(q.net), expected)
    return elapsed / 1e6


def main():
    """Collect five timed trials per task after one warm-up."""
    matrices()
    binding()
    return {
        "matrix_ms": median(matrices() for _ in range(5)),
        "binding_ms": median(binding() for _ in range(5)),
    }


if __name__ == "__main__":
    print(json.dumps(main()))
