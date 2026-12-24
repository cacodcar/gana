"""Time one mixed-integer edit batch in a fresh process.

Run python benchmarks/affine_updates.py 24000 1 [--summed]. The first
compilation precedes the timed solver preparation. Fingerprinting is part of
preparation. The memory figure is the process high-water mark on Linux.
"""

import argparse
import json
import resource
from collections import Counter
from contextlib import ExitStack
from time import perf_counter_ns
from unittest.mock import patch

from highspy import Highs

from gana import I, P, Prg, V, inf, sigma
from gana.backends import _highs_sparse, highs
from gana.block import solution_file

CAPACITY = 5


def program(size, summed):
    """Retain the flow bounds in the source and omit them during transfer."""
    p = Prg()
    p.site, p.h = I(size=size), I(size=1)
    p.qty = V(p.site, p.h, itg=True)
    p.idle = V(p.site, p.h)
    p.flow = V(p.site, p.h)
    p.price = P(p.site, _=[1.125 + i % 2 for i in range(size)])
    p.floor = p.flow >= 0
    row = p.flow + p.qty
    p.cap = (sigma(row, p.h) if summed else row) <= CAPACITY
    p.cost = inf(sigma(p.price * p.flow - p.qty))
    return p


def timed(function, stats, key):
    """Record calls in milliseconds, including time spent in nested calls."""

    def measure(*args, **kwargs):
        start = perf_counter_ns()
        result = function(*args, **kwargs)
        stats[key] += (perf_counter_ns() - start) / 1e6
        return result

    return measure


def instruments(stack, stats, changes):
    """Record public solver calls, transferred buffers and fingerprint rows."""
    for owner, name, key in (
        (Prg, "_solution_fingerprint", "fingerprint_ms"),
        (Prg, "_attach_direct", "recovery_ms"),
        (Prg, "_attach_solution", "recovery_ms"),
        (Prg, "_capture_solution", "recovery_ms"),
        (highs, "prepare_solve", "prepare_ms"),
        (Highs, "run", "optimize_ms"),
    ):
        target = timed(getattr(owner, name), stats, key)
        stack.enter_context(patch.object(owner, name, target))

    transfer = _highs_sparse.pass_arrays
    rows = solution_file._native_rows
    read, change = Highs.readModel, Highs.changeCoeff

    def bulk(model, arrays):
        stats["loads"] += 1
        stats["array_bytes"] += sum(a.nbytes for a in arrays.values())
        return transfer(model, arrays)

    def fingerprint(snapshot, compiled):
        stats["fingerprinted_rows"] += len(snapshot.rows)
        return rows(snapshot, compiled)

    def mps(model, path):
        stats["mps_reads"] += 1
        return read(model, path)

    def edit(model, *args):
        changes.append(args)
        return change(model, *args)

    stack.enter_context(patch.object(_highs_sparse, "pass_arrays", bulk))
    stack.enter_context(
        patch.object(solution_file, "_native_rows", fingerprint)
    )
    stack.enter_context(patch.object(Highs, "readModel", mps))
    stack.enter_context(patch.object(Highs, "changeCoeff", edit))


def measure(size, count, summed):
    """Compare all decisions against the independent integer optimum."""
    stats, changes = Counter(), []
    p = timed(program, stats, "construct_ms")(size, summed)
    with p.reuse(solver=True), ExitStack() as stack:
        instruments(stack, stats, changes)
        timed(p._compile_constraints, stats, "compile_ms")()
        p.opt()
        initial = dict(stats)
        stats.clear()
        start = perf_counter_ns()
        for i in range(count):
            site = p.site[size - 1 - i % size]
            row = p.flow(site, p.h) + 2 * p.qty(site, p.h)
            p.cap |= (sigma(row, p.h) if summed else row) <= CAPACITY
        stats["edit_ms"] = (perf_counter_ns() - start) / 1e6
        p.opt()
        stats["edit_solve_ms"] = (perf_counter_ns() - start) / 1e6
        stats["changes"] = len(changes)
        stats["objective"] = p.obj()
        stats["peak_mib"] = (
            resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
        )
        changed = min(size, count)
        qty = [CAPACITY] * (size - changed) + [2] * changed
        tail = [None] * size + [0] * size
        if p.X[0] != [CAPACITY] * size + tail or p.X[1] != qty + tail:
            message = "Unexpected decision order or quantity"
            raise ValueError(message)
        if p.obj() != -sum(qty) or p.obj(n_sol=0) != -CAPACITY * size:
            message = "Unexpected objective"
            raise ValueError(message)
        if changes and changes != [
            (i, size + i, 2.0) for i in range(size - changed, size)
        ]:
            message = "Unexpected solver coordinates"
            raise ValueError(message)
    return {
        "size": size,
        "count": count,
        "summed": summed,
        "initial": initial,
        "update": dict(stats),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("size", type=int)
    parser.add_argument("count", type=int)
    parser.add_argument("--summed", action="store_true")
    print(json.dumps(measure(**vars(parser.parse_args()))))
