"""Time mixed domains and version two coordinate capture on installed wheels.

Compare the fingerprint and column count between builds before comparing times.
"""

import gc
import json
from statistics import median
from time import perf_counter_ns

from gana import I, Prg, V
from gana.block.result_identity import _coordinate_hash


def trial(hours):
    """Build an hourly model with shared labels and a grown domain."""
    gc.collect()
    start = perf_counter_ns()
    p = Prg()
    p.site = I("north", "south")
    p.hour = I(size=hours)
    p.rate = V(p.site, p.hour)
    p.use = V(p.north, p.hour, p.rate)
    p.fuel = V(p.south, p.hour, p.rate)
    p.spend = V(p.north, p.hour, p.use)
    p.spend |= V(p.south, p.hour[:1], p.use)
    constructed = perf_counter_ns()
    signature = _coordinate_hash(p)
    end = perf_counter_ns()
    return (
        (constructed - start) / 1e6,
        (end - constructed) / 1e6,
        len(p.variables),
        signature,
    )


def main():
    """Report medians after a single warm-up."""
    hours = 8760
    _, _, count, signature = trial(hours)
    times = [trial(hours) for _ in range(5)]
    if any(row[2:] != (count, signature) for row in times):
        message = "Column count or coordinate identity changed between trials"
        raise ValueError(message)
    return {
        "columns": count,
        "coordinate_fingerprint": signature,
        "construction_ms": median(row[0] for row in times),
        "identity_ms": median(row[1] for row in times),
    }


if __name__ == "__main__":
    print(json.dumps(main()))
