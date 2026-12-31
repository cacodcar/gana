"""Solve on the free theta axes and restore the declared point coordinates."""

import numpy as np
from ppopt.critical_region import CriticalRegion
from ppopt.mplp_program import MPLP_Program
from ppopt.solution import Solution

from .. import _native
from ..storage.symbols import theta_domain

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


def _matrix(values, width):
    """Return rows in the solver's expected two-dimensional shape."""
    return np.asarray(values, dtype=float).reshape(-1, width)


def _domain(pair, width):
    """Expose the selected facets and corresponding right hand sides."""
    matrix, rhs = pair
    return _matrix(matrix, width), _matrix(rhs, 1)


def _restore(solution, axes, program, width):
    """Restore each region in the full space before it becomes visible."""
    original = (
        np.asarray(program.A_t, dtype=float),
        np.asarray(program.b_t, dtype=float),
    )
    for region in solution.critical_regions:
        region.A = _expand(region.A, axes, width)
        region.C = _expand(region.C, axes, width)
        reduced = (
            np.asarray(region.E, dtype=float),
            np.asarray(region.f, dtype=float),
        )
        region.E, region.f = _domain(
            axes.restore_domain(reduced, original), width
        )
    solution.program = program
    return solution


def solve_policy(model, program, solve, algorithm):
    """Substitute fixed coordinates in primal rows, prices and domain."""
    bounds = theta_domain(model.thetas)
    axes = _native.FixedAxes(bounds)
    free = axes.columns()
    if len(free) == len(bounds):
        return solve(program, algorithm)
    point = np.asarray(axes.point(), dtype=float).reshape(-1, 1)
    if not free:
        return _constant_policy(program, point, axes)
    domain = np.asarray(program.A_t, dtype=float)
    rhs = _fold(program.b_t, program.A_t, point, subtract=True)
    projected = axes.restrict(domain, rhs, _TOLERANCE)
    if projected is None:
        return Solution(program, [])
    facets, limits = _domain(projected, len(free))
    reduced = MPLP_Program(
        A=program.A.copy(),
        b=_fold(program.b, program.F, point),
        c=_fold(program.c, program.H, point),
        H=_matrix(axes.project(np.asarray(program.H, dtype=float)), len(free)),
        F=_matrix(axes.project(np.asarray(program.F, dtype=float)), len(free)),
        A_t=facets,
        b_t=limits,
        c_c=program.c_c.copy(),
        equality_indices=list(program.equality_indices),
        solver=program.solver,
    )
    return _restore(solve(reduced, algorithm), axes, program, len(bounds))
