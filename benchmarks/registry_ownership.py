"""Measure replacement and global lookup on installed Gana wheels.

Run in fresh processes on the same CPU. Timings exclude declaration,
validation of the results, garbage collection and solving.
"""

import gc
import json
import resource
import warnings
from statistics import median
from time import perf_counter_ns

import numpy as np

from gana import I, Prg, V


def replacement(size):
    """Rebind a Cartesian family without moving the following column."""
    p = Prg(overwrite=True)
    p.hour = I(size=size)
    p.x = V(p.hour)
    p.alias = p.x
    p.z = V()
    old, original = p.variables, p.x
    incoming = V(p.hour, itg=True)
    gc.collect()
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore", "x is being overwritten", UserWarning
        )
        start = perf_counter_ns()
        p.x = incoming
        elapsed = perf_counter_ns() - start
    np.testing.assert_equal(p.x is p.alias is incoming, True)
    np.testing.assert_equal(old[0] is original[0], True)
    np.testing.assert_equal(p.variables[-1] is p.z[0], True)
    np.testing.assert_equal(p.variables[size - 1].n, size - 1)
    return elapsed / 1e6


def lookup():
    """Read existing scalars across 256 owners in a fixed permutation."""
    p = Prg()
    for number in range(256):
        setattr(p, f"v{number}", V())
    registry = p.variables
    members = list(registry)
    order = [(i * 71) % len(members) for i in range(10000)]
    gc.collect()
    start = perf_counter_ns()
    result = [registry[i] for i in order]
    elapsed = perf_counter_ns() - start
    np.testing.assert_equal(
        all(
            value is members[i] for i, value in zip(order, result, strict=True)
        ),
        True,
    )
    return elapsed / 1e6


def main():
    """Return process medians after one initial warm-up."""
    size = 100_000
    replacement(size)
    lookup()
    return {
        "replace_ms": median(replacement(size) for _ in range(5)),
        "lookup_ms": median(lookup() for _ in range(5)),
        "peak_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    }


if __name__ == "__main__":
    print(json.dumps(main()))
