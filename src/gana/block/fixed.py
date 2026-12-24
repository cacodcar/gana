"""Solve on the free theta axes and restore the declared point coordinates."""

import numpy as np
from ppopt.critical_region import CriticalRegion
from ppopt.mplp_program import MPLP_Program
from ppopt.solution import Solution

from .. import _native

_TOLERANCE = 1e-9


def _constant_policy(program, point, axes):
    """Solve a singleton domain as one LP, keeping its original facets."""
    result = Solution(program, [])
    optimum = program.solve_theta(point)
    if optimum is None:
        return result
    active = list(optimum.active_set)
    values = axes.dual(np.asarray(optimum.dual, dtype=float), active)
    dual = np.asarray(values).reshape(-1, 1)
    result.add_region(
        CriticalRegion(
            np.zeros_like(program.H),
            optimum.sol.reshape(-1, 1),
            np.zeros((len(active), len(point))),
            dual,
            program.A_t.copy(),
            program.b_t.copy(),
            active,
        )
    )
    return result


def _expand(matrix, axes, width):
    """Return the declared column order for a solved policy."""
    values = axes.expand(np.asarray(matrix, dtype=float))
    return np.asarray(values).reshape(len(matrix), width)


def _fold(base, matrix, point, *, subtract=False):
    """Fold a fixed point in column order using native buffers."""
    data = _native.fixed_values(
        np.ascontiguousarray(base, dtype=np.float64),
        np.ascontiguousarray(matrix, dtype=np.float64),
        point,
        subtract,
    )
    return np.frombuffer(data, dtype=np.float64).reshape(base.shape)


def solve_policy(model, program, solve, algorithm):
    """Substitute fixed coordinates in primal rows, prices and domain."""
    bounds = [(t.lb, t.ub) for t in model.thetas]
    axes = _native.FixedAxes(bounds)
    free = axes.columns()
    if len(free) == len(bounds):
        return solve(program, algorithm)
    point = np.asarray(axes.point(), dtype=float).reshape(-1, 1)
    if not free:
        return _constant_policy(program, point, axes)
    domain = np.asarray(program.A_t[:, free], dtype=float)
    rhs = _fold(program.b_t, program.A_t, point, subtract=True)
    keep = axes.retained(domain, rhs, _TOLERANCE)
    if keep is None:
        return Solution(program, [])
    reduced = MPLP_Program(
        A=program.A.copy(),
        b=_fold(program.b, program.F, point),
        c=_fold(program.c, program.H, point),
        H=program.H[:, free],
        F=program.F[:, free],
        A_t=domain[keep],
        b_t=rhs[keep],
        c_c=program.c_c.copy(),
        equality_indices=list(program.equality_indices),
        solver=program.solver,
    )
    solution = solve(reduced, algorithm)
    for region in solution.critical_regions:
        region.A = _expand(region.A, axes, len(bounds))
        region.C = _expand(region.C, axes, len(bounds))
        region.E = np.vstack(
            (_expand(region.E, axes, len(bounds)), program.A_t)
        )
        region.f = np.vstack((region.f, program.b_t))
    solution.program = program
    return solution
