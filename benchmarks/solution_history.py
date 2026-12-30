"""Measure solution retention in a fresh Linux process per configuration.

Run the same script without --limit on the baseline and new build, then
with --limit on the new build. Alternate the order of fresh processes.
One live HiGHS model keeps solver history fixed. Timings cover opt() alone.
Peak RSS includes model construction and value checks. No decision lists
or scalar members are requested from the public history.
"""

import gc
import json
import resource
from argparse import ArgumentParser
from statistics import median
from time import perf_counter_ns

import numpy as np

from gana import I, Prg, V, inf, sigma

DEMAND = 3


def measure(size, solves, limit):
    """The unique minimum is three per coordinate, plus a fixed offset."""
    options = {} if limit is None else {"history_limit": limit}
    p = Prg(**options)
    p.hour = I(size=size)
    p.x = V(p.hour)
    p.demand = p.x >= DEMAND
    p.cost = inf(sigma(p.x) + 7)
    expected = np.full(size, DEMAND)
    durations = []
    with p.reuse(solver=True):
        for n in range(solves):
            start = perf_counter_ns()
            p.opt()
            durations.append((perf_counter_ns() - start) / 1e6)
            np.testing.assert_equal(p.current_solution_id, n)
            np.testing.assert_equal(p.obj(), DEMAND * size + 7)
            np.testing.assert_array_equal(p._decision_values(n), expected)
    gc.collect()
    retained = min(limit or solves, solves)
    ids = list(range(solves - retained, solves))
    owner = p.x._symbol_storage.owner
    for records in (
        p.solutions,
        p._solution_records,
        p._row_vectors,
        p._saved_vectors,
        owner.solution_values,
        p.cost.X,
    ):
        np.testing.assert_equal(list(records), ids)
    np.testing.assert_equal(p.n_formulations, 1)
    np.testing.assert_equal(p.n_solutions, solves)
    np.testing.assert_equal(len(owner.states), 0)
    return {
        "columns": size,
        "solves": solves,
        "limit": limit,
        "first_id": ids[0],
        "last_id": ids[-1],
        "retained": len(p.solutions),
        "stored_values": sum(map(len, p._saved_vectors.values())),
        "scalar_members": len(owner.states),
        "solver_models": len(p.formulations),
        "first_ms": durations[0],
        "repeat_median_ms": median(durations[1:]),
        "peak_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    }


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--size", type=int, default=20_000)
    parser.add_argument("--solves", type=int, default=60)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    if args.size < 1 or args.solves <= 1:
        parser.error("Supply at least one column and two solves.")
    print(json.dumps(measure(args.size, args.solves, args.limit)))
