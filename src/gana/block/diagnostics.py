"""Read-only measurements for the current deterministic solution."""

from dataclasses import dataclass
from math import isfinite
from numbers import Real

from ..backends.native.export import _revision
from .import_validation import exact_inputs


def primal_tolerance(value):
    """Reject invalid settings before replacing a valid program option."""
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, Real):
        message = "tol must be a positive finite real number or None"
        raise TypeError(message)
    value = float(value)
    if not isfinite(value) or value <= 0:
        message = "tol must be positive and finite"
        raise ValueError(message)
    return value


@dataclass(frozen=True, slots=True)
class NumericalDiagnostics:
    """Maximum violations measured against the current Gana formulation.

    Indices are zero-based positions in the original matrix or variable
    vector. A missing position means zero violation. Each scaled row error
    is divided by the largest absolute coefficient in that row, with a
    divisor of one for constant rows. This makes small, heavily scaled
    constraints easier to inspect. The objective error is absolute.

    Solver settings reflect the solve, even after a tolerance edit. An
    imported result has no verified solver metadata. Feasibility alone
    cannot establish optimality or a bound on the objective error caused
    by perturbing a row.
    """

    solver: str | None
    primal_tolerance: float | None
    integer_tolerance: float | None
    max_row_violation: float
    row: int | None
    max_scaled_row_violation: float
    scaled_row: int | None
    max_bound_violation: float
    bound_column: int | None
    max_integrality_violation: float
    integer_column: int | None
    recomputed_objective: int | float | list | None
    objective_error: float


def measure(program) -> NumericalDiagnostics:
    """Read the immutable saved point and traverse the native rows once."""
    number = program.current_solution_id
    if number is None or program.sol_types["MIP"][-1:] != [number]:
        message = "Diagnostics require a current deterministic solution"
        raise ValueError(message)
    point = program._row_vectors.get(number)
    if point is None:
        point = program._materialized_point
    values = list(point)
    cost = program._reported_cost
    snapshot = program._native_export()
    if snapshot is None:
        rows = program._exact_rows()
        result = rows.diagnostics(*exact_inputs(program), values, cost)
    else:
        result = _revision(snapshot).diagnostics(values, cost)
    row, scaled, bound, integer, expected, error = result
    goal = program.active_objective
    solver, primal_tol, int_tol = program._solver_settings
    return NumericalDiagnostics(
        solver,
        primal_tol,
        int_tol,
        row[0],
        row[1],
        scaled[0],
        scaled[1],
        bound[0],
        bound[1],
        integer[0],
        integer[1],
        None if goal is None else goal.declared(expected),
        error,
    )
