"""Measure inventory construction on an existing site and hour grid.

Run each installed wheel in a fresh Linux process pinned to the same CPU.
The two-hour carry never joins the last hour of one site to the next site.
"""

import gc
import json
import resource
from statistics import median
from time import perf_counter_ns

import numpy as np
from scipy import sparse

from gana import I, Prg, V, sigma


def check(p, change, total):
    """Compare every balance, aggregate limit and constant outside timing."""
    p.balance = change == 0
    bound = 12
    p.limit = total <= bound
    sites, hours = len(p.site), len(p.hour)
    local = sparse.csr_matrix(np.eye(hours) - 0.9 * np.eye(hours, k=-2))
    limits = sparse.hstack([local] * sites)
    balances = sparse.kron(sparse.eye(sites), local)
    expected = sparse.vstack((limits, balances), format="csr")
    np.testing.assert_equal((p.A_sparse != expected).nnz, 0)
    np.testing.assert_array_equal(p.B, [bound] * hours + [0] * (sites * hours))


def trial():
    """Exclude variable declaration, registration, export and solving."""
    p = Prg()
    p.site, p.hour = I(size=128), I(size=24)
    p.stock = V(p.site, p.hour)
    gc.collect()
    start = perf_counter_ns()
    carry = 0.9 * p.stock(p.site, p.hour - 2)
    scaled = perf_counter_ns()
    change = p.stock - carry
    total = sigma(change, p.site)
    done = perf_counter_ns()
    check(p, change, total)
    return (scaled - start) / 1e6, (done - start) / 1e6


def main():
    """Report process medians after warming imports and native operations."""
    trial()
    scaled, combined = zip(*(trial() for _ in range(5)), strict=True)
    return {
        "selection_scale_ms": median(scaled),
        "through_sum_ms": median(combined),
        "peak_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    }


if __name__ == "__main__":
    print(json.dumps(main()))
