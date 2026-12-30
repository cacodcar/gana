"""Validate external primal values before creating any solution history."""

from collections.abc import Mapping
from itertools import chain
from math import fsum, inf, isfinite

from .solution_file import _finite_number

_INTEGER_TOL = 1e-6
_PRIMAL_TOL = 1e-7
_OBJECTIVE_TOL = 1e-7


def _domain(n, value, kind, positive, bounds):
    """Intersect declared and reduced domains in original column order."""
    if kind != "C" and abs(value - round(value)) > _INTEGER_TOL:
        message = f"Expected integer value for column {n}"
        raise ValueError(message)
    lo = 0 if positive or kind == "B" else -inf
    hi = 1 if kind == "B" else inf
    if bounds is not None:
        lo = max(lo, bounds.lower[n])
        hi = min(hi, bounds.upper[n])
    if not lo - _PRIMAL_TOL <= value <= hi + _PRIMAL_TOL:
        message = f"Imported column {n} violates its bounds"
        raise ValueError(message)


def _row(n, terms, rhs, equal):
    """Compute an unscaled residual including the RHS in the summation."""
    residual = fsum(chain((-rhs,), terms))
    error = abs(residual) if equal else residual
    if not isfinite(residual) or error > _PRIMAL_TOL + 1e-12 * abs(rhs):
        message = f"Imported solution violates row {n}"
        raise ValueError(message)


def _native(snapshot, point):
    """Use sparse declaration columns, including any supplied unused ones."""
    for n, value in enumerate(point):
        if value is not None:
            _domain(
                n,
                value,
                snapshot.kinds[n],
                snapshot.nonnegative[n],
                snapshot.bounds,
            )
    for n, sense in zip(snapshot.rows, snapshot.senses, strict=True):
        start, stop = snapshot.indptr[n], snapshot.indptr[n + 1]
        terms = (
            snapshot.data[j] * point[snapshot.indices[j]]
            for j in range(start, stop)
            if snapshot.data[j]
        )
        _row(n, terms, snapshot.rhs[n], sense == "=")
    return snapshot.objective, snapshot.constant


def _fallback(program, point):
    """Check deterministic models that require the Python export path."""
    for n, variable in enumerate(program.variables):
        if point[n] is not None:
            kind = "B" if variable.bnr else ("I" if variable.itg else "C")
            _domain(
                n,
                point[n],
                kind,
                variable.nn,
                vars(program).get("effective_bounds"),
            )
    matrix = program.A_sparse
    for n, (row, rhs) in enumerate(
        zip(program.cons(), program.B, strict=True)
    ):
        start, stop = matrix.indptr[n], matrix.indptr[n + 1]
        terms = (
            matrix.data[j] * point[matrix.indices[j]]
            for j in range(start, stop)
            if matrix.data[j]
        )
        _row(n, terms, rhs, not row.leq)
    objective = program.active_objective
    if objective is None:
        return {}, 0
    return objective.matrix, objective.constant


def validate_import(program, snapshot, values, objective):
    """Check solver-oriented values. Producer optimality remains unverified."""
    supplied = values.values() if isinstance(values, Mapping) else values
    if not all(_finite_number(value) for value in supplied):
        message = "Expected finite imported column values"
        raise ValueError(message)
    if snapshot is None:
        point = program._normalize_solution_values(values)
        costs, offset = _fallback(program, point)
    else:
        point = snapshot.normalize(values)
        costs, offset = _native(snapshot, point)
    if not _finite_number(objective):
        message = "Expected finite imported objective"
        raise ValueError(message)
    terms = (cost * point[n] for n, cost in costs.items() if cost)
    variable_cost = fsum(terms)
    # Compare in the saved number's precision. Subtracting the saved
    # objective inside fsum would count final rounding as a residual.
    residual = fsum((offset, variable_cost)) - objective
    tolerance = _OBJECTIVE_TOL + 1e-10 * abs(variable_cost)
    if not isfinite(residual) or abs(residual) > tolerance:
        message = "Imported objective does not match the decisions"
        raise ValueError(message)
