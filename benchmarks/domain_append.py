"""Measure decision registration on installed Linux wheels in fresh processes.

Run once with --visits before collecting timings. Alternate the order of
baseline and candidate runs. Import, inspection and solving are not timed.
The peak resident set covers the whole process, including imports.
"""

import argparse
import gc
import json
import resource
import sys
from time import perf_counter_ns

import numpy as np

from gana import I, Prg, V
from gana.backends.native import registration


def build(families, width):
    """Alternate free integers, nonnegative reals and binary decisions."""
    p = Prg()
    p.hour = I(size=width)
    options = ({"nn": False, "itg": True}, {}, {"bnr": True})
    for i in range(families):
        family = V(p.hour, **options[i % len(options)])
        setattr(p, f"family_{i}", family)
    return p


def measure(families, width, visits):
    """Count Python domain translations in a separate, untimed run."""
    calls = 0

    def count(frame, event, arg):
        nonlocal calls
        if event == "call" and frame.f_code is registration._domain.__code__:
            calls += 1

    gc.collect()
    previous = sys.getprofile()
    if visits:
        sys.setprofile(count)
    try:
        start = perf_counter_ns()
        program = build(families, width)
        elapsed = perf_counter_ns() - start
    finally:
        if visits:
            sys.setprofile(previous)

    expected = bytes(
        (2, 1, 7)[i % 3] for i in range(families) for _ in range(width)
    )
    np.testing.assert_equal(program.n_variables, len(expected))
    np.testing.assert_equal(program._numerical_model.flags(), expected)
    row = {"families": families, "columns": len(expected)}
    if visits:
        row["prior_domains"] = calls - families
    else:
        row["milliseconds"] = elapsed / 1e6
    return row


def main():
    """Separate increasing family count from increasing column count."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--visits", action="store_true")
    args = parser.parse_args()
    if not args.visits:
        build(10, 1)
    rows = [
        measure(n, 6400 // n if fixed else 1, args.visits)
        for fixed in (False, True)
        for n in (400, 800, 1600)
    ]
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    print(json.dumps({"cases": rows, "peak_kib": peak}))


if __name__ == "__main__":
    main()
