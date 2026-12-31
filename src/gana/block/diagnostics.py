"""Read-only measurements for the current deterministic solution."""

import os
import warnings
from dataclasses import dataclass
from math import isfinite, ulp
from numbers import Real

from ..backends.native.constraints import projection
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
    return _measure(
        program, list(point), program._reported_cost, program._solver_settings
    )


def _measure(program, values, cost, settings) -> NumericalDiagnostics:
    """Use the committed CSR without building a second solver export."""
    model = projection(program)
    if model is None:
        rows = program._exact_rows()
        result = rows.diagnostics(*exact_inputs(program), values, cost)
    else:
        result = model.revision.diagnostics(values, cost)
    row, scaled, bound, integer, expected, error = result
    goal = program.active_objective
    solver, primal_tol, int_tol = settings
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


class NumericalWarning(RuntimeWarning):
    """A coefficient spread or residual warrants inspection.

    Gana compares nonzero magnitudes within the matrix and, separately,
    within the objective. A ratio of at least 1e9 triggers a warning.
    This test cannot detect every poorly conditioned formulation.

    The absolute reporting threshold is 1e-9, or a stricter active
    tolerance for unscaled rows, bounds and integer variables. Scaled
    rows use 1e-9 in their own units. The objective comparison allows
    eight floating-point spacings for rounding below one unit.
    A warning does not determine feasibility or optimality.

    Use Python's warning filters to control this category independently.
    """


_USER_CODE = (os.path.dirname(os.path.dirname(__file__)) + os.sep,)
_NOTICE = 1e-9


def scaling_message(program):
    """Return only a short message across the isolated builder boundary."""
    model = projection(program)
    if model is None:
        goal = program.active_objective
        costs = ({}, 0) if goal is None else (goal.matrix, goal.constant)
        matrix, objective = program._exact_rows().scaling(costs)
    else:
        matrix, objective = model.revision.scaling()
    parts = []
    for name, axis, spread in (
        ("matrix", "row", matrix),
        ("objective", "column", objective),
    ):
        if spread is not None:
            lo, first, hi, last = spread
            parts.append(
                f"{name} magnitudes range from {lo:.4g} ({axis} {first}) "
                f"to {hi:.4g} ({axis} {last})"
            )
    if not parts:
        return None
    return (
        f"Check scaling in {program.name}. "
        + ", ".join(parts)
        + ". Review units and rescale coefficients if appropriate."
    )


def warn_scaling(message):
    """Report the scaling check at the public call site."""
    if message:
        warnings.warn(message, NumericalWarning, skip_file_prefixes=_USER_CODE)


def _residuals(report, cost):
    """Collect only significant peaks, without mixing scaled and raw units."""
    primal = min(_NOTICE, report.primal_tolerance or _NOTICE)
    integer = min(_NOTICE, report.integer_tolerance or _NOTICE)
    if report.max_row_violation > primal:
        yield f"row {report.row} violation {report.max_row_violation:.4g}"
    if report.max_scaled_row_violation > _NOTICE and (
        report.scaled_row != report.row
        or report.max_scaled_row_violation != report.max_row_violation
    ):
        yield (
            f"scaled row {report.scaled_row} "
            f"violation {report.max_scaled_row_violation:.4g}"
        )
    if report.max_bound_violation > primal:
        yield (
            f"bound violation {report.max_bound_violation:.4g} "
            f"at column {report.bound_column}"
        )
    if report.max_integrality_violation > integer:
        yield (
            f"integrality violation {report.max_integrality_violation:.4g} "
            f"at column {report.integer_column}"
        )
    if report.objective_error >= 1 or report.objective_error > max(
        _NOTICE, 8 * ulp(cost)
    ):
        yield f"objective discrepancy {report.objective_error:.4g}"


def warn_point(program, values, cost, settings=(None, None, None)):
    """Check a normalized candidate before any solution history is changed."""
    try:
        report = _measure(program, values, cost, settings)
    except (ValueError, OverflowError) as error:
        message = f"Could not measure residuals for {program.name} ({error})."
    else:
        issues = list(_residuals(report, cost))
        if not issues:
            return
        source = (
            "Imported solution"
            if report.solver is None
            else (
                f"{report.solver} solution ("
                f"primal tolerance {report.primal_tolerance:.4g}, "
                f"integer tolerance {report.integer_tolerance:.4g})"
            )
        )
        message = (
            f"{source} for {program.name} has "
            + ", ".join(issues)
            + ". Inspect diagnostics() and check scaling and tolerances."
        )
    warnings.warn(message, NumericalWarning, skip_file_prefixes=_USER_CODE)
