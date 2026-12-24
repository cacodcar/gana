"""Time numerical P operations, reductions and the direct HiGHS transfer.

Run in fresh processes with each installed wheel. Compare the value hashes
before using the timings. All measurements exclude model construction.
"""

import gc
import json
from hashlib import sha256
from statistics import median
from time import perf_counter_ns

import numpy as np

from gana import I, P, Prg, V, inf, sigma
from gana.backends import _highs_sparse


def model(size):
    """Exercise omissions, redundant bounds and integer reordering."""
    p = Prg()
    p.site = I(size=size)
    p.qty = V(p.site, itg=True)
    p.unused = V(p.site)
    p.flow = V(p.site)
    p.price = P(p.site, _=[1.125 + i % 17 for i in range(size)])
    p.floor = p.flow >= 0
    capacity = 5
    p.cap = p.flow + p.qty <= capacity
    p.cost = inf(sigma(p.price * p.flow - p.qty))
    return p


def values(result):
    """Compare array bytes independently of their Python containers."""
    if isinstance(result, dict):
        return b"".join(result[k].tobytes() for k in sorted(result))
    return np.asarray(list(result), dtype=float).tobytes()


def measure(operation, repeats=7):
    """Validate outside the timed region, after the first warm-up."""
    expected = values(operation())
    elapsed = []
    for _ in range(repeats):
        gc.collect()
        start = perf_counter_ns()
        result = operation()
        elapsed.append((perf_counter_ns() - start) / 1e6)
        if values(result) != expected:
            message = "Repeated evaluations differ"
            raise ValueError(message)
        del result
    return median(elapsed), sha256(expected).hexdigest()


def trial():
    """Keep models and the solution-independent data fixed between calls."""
    p = model(24000)
    selected = p.price(p.site[::-1])
    snapshot = p._native_export()
    return {
        "parameter": measure(lambda: (selected * 1.1 + p.price) / 2),
        "sum": measure(lambda: sigma(p.price)),
        "mixed": measure(lambda: _highs_sparse.arrays(snapshot)),
    }


if __name__ == "__main__":
    print(json.dumps(trial()))
