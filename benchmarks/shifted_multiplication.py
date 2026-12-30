"""Measure one lagged stock product per fresh Linux process.

Run the same script against each installed version in alternating order.
The timed interval excludes imports, declaration, selection and export.
Peak memory includes process startup through multiplication.
"""

import gc
import json
import resource
from time import perf_counter_ns

import numpy as np
from scipy.sparse import diags

from gana import I, Prg, V


def measure(size):
    """Check the full balance matrix after recording time and member counts."""
    p = Prg()
    p.hour = I(size=size)
    p.stock = V(p.hour)
    previous = p.stock(p.hour - 1)
    hours = p.hour._.family.cache
    before = len(hours)
    gc.collect()
    start = perf_counter_ns()
    carry = 0.9 * previous
    elapsed = perf_counter_ns() - start
    stats = {
        "periods": size,
        "milliseconds": elapsed / 1e6,
        "hours_before": before,
        "hours_after": len(hours),
        "stock_members": len(p.stock._symbol_storage.states),
        "peak_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    }
    p.balance = p.stock - carry == 0
    expected = diags([1, -0.9], [0, -1], shape=(size, size))
    np.testing.assert_equal((p.A_sparse != expected).nnz, 0)
    np.testing.assert_array_equal(p.B, np.zeros(size))
    return stats


if __name__ == "__main__":
    measure(24)
    print(json.dumps(measure(100_000)))
