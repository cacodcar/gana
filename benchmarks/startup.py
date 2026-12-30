"""Measure Gana import and first use in one fresh Linux process.

Run with MPLBACKEND=Agg and the same thread settings and font cache for
each installation. Alternate installations between runs. The last stdout
line is JSON. Timings exclude interpreter startup and verification. Peak
RSS includes the interpreter, and module counts exclude the harness.
"""

import json
import resource
import sys
from importlib import import_module
from time import perf_counter_ns


def measure():
    """Include the first solve, table and figure in cumulative startup cost."""
    if "gana" in sys.modules:
        message = "Run the benchmark in a fresh Python process."
        raise RuntimeError(message)
    stages = {}
    initial = set(sys.modules)

    def record(name):
        nonlocal previous
        now = perf_counter_ns()
        stages[name] = {
            "stage_ms": (now - previous) / 1e6,
            "total_ms": (now - start) / 1e6,
            "peak_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            "modules_added": len(sys.modules.keys() - initial),
        }
        previous = now

    start = previous = perf_counter_ns()
    gana = import_module("gana")
    record("import")
    p = gana.Prg()
    p.t = gana.I(size=2)
    p.x = gana.V(p.t)
    p.demand = p.x >= [2, 3]
    p.cost = gana.inf(gana.sigma(p.x) + 7)
    record("build")
    p.opt()
    values = p.solution.asdict()["x"]
    objective = p.obj()
    record("solve")
    table = p.make_B_df()
    record("table")
    figure = import_module("gana.plotting").line(values).render().figure
    figure.canvas.draw()
    record("plot")

    check = import_module("numpy").testing.assert_array_equal
    check(p.A, [[-1, 0], [0, -1]])
    check(p.B, [-2, -3])
    check(p.C, [1, 1])
    check(values, [2, 3])
    check(objective, 12)
    check(table["RHS"], [-2, -3])
    check(figure.axes[0].lines[0].get_ydata(), [2, 3])
    import_module("matplotlib.pyplot").close(figure)
    return stages


if __name__ == "__main__":
    print(json.dumps(measure()))
