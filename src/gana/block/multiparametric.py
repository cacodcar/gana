"""Inspect the affine policies of a solved continuous multiparametric LP."""

from __future__ import annotations

from dataclasses import dataclass, fields
from functools import cached_property
from typing import TYPE_CHECKING, cast

import numpy as np
from ppopt.critical_region import CriticalRegion as SolverRegion
from ppopt.solution import Solution as SolverSolution

from ..backends.native.theta import bind_rows
from ..plotting.regions import plot_solution
from ..sets.constraint import C
from ..sets.function import F
from .priced import PricedMPLP

if TYPE_CHECKING:
    from ..sets.variable import V
    from .program import Prg


_COEFFICIENT_TOLERANCE = 1e-12
_VALUE_TOLERANCE = 1e-9


def _clean(value, scale=1.0):
    """Suppress numerical noise only within a bounded display error."""
    nearest = round(value)
    error = abs(nearest - value)
    if error < _COEFFICIENT_TOLERANCE and error * scale < _VALUE_TOLERANCE:
        return nearest
    return float(value)


def _expression(thetas, coefficients, offset):
    """Multiply inside F so the original T owners keep their columns."""
    offset = _clean(offset)
    terms = []
    for value, t in zip(coefficients, thetas, strict=True):
        a = _clean(value, max(abs(t.lb), abs(t.ub)))
        if a:
            terms.append(F(one=a, two=t, mul=True))
    if not terms:
        return F(one=0, two=float(offset), add=True)
    result = terms[0]
    for term in terms[1:]:
        result = result + term
    if offset:
        return (
            result - float(-offset) if offset < 0 else result + float(offset)
        )
    return result


def _row(expression, number, *, leq=False):
    """Bind coordinates without registering a model constraint."""
    constraint = C(expression, leq=leq)
    bind_rows(constraint)
    row = constraint[0]
    row.n = number
    return row


class CriticalRegion(SolverRegion):
    """A PPOPT region with Gana inequalities and physical decision policies."""

    def __init__(self, region, thetas, decisions, number):
        """Retain solver rows, active sets and the solve-time column order."""
        super().__init__(
            **{f.name: getattr(region, f.name) for f in fields(SolverRegion)}
        )
        self.number = number
        self.thetas = thetas
        self.decisions = decisions

    @cached_property
    def constraints(self) -> tuple[C, ...]:
        """Return each row of E theta <= f in the original coordinates."""
        rows = []
        for i, (a, b) in enumerate(zip(self.E, self.f.ravel(), strict=True)):
            scale = np.max(np.abs(a)) or 1
            function = _expression(self.thetas, a / scale, -b / scale)
            rows.append(_row(function, i, leq=True))
        return tuple(rows)

    @cached_property
    def functions(self) -> dict[V, F]:
        """Return the affine policy of each decision, including constants."""
        result = {}
        for v, a, b in zip(
            self.decisions, self.A, self.b.ravel(), strict=True
        ):
            function = _expression(self.thetas, a, b)
            bind_rows(C(function))
            result[v] = function
        return result

    @cached_property
    def equations(self) -> dict[V, C]:
        """Equate each physical decision with its policy on this region."""
        result = {}
        for i, (variable, function) in enumerate(self.functions.items()):
            rhs = function if function.rhs_thetas else _clean(self.b[i, 0])
            result[variable] = _row(variable - rhs, i)
        return result


@dataclass(frozen=True)
class Point:
    """One optimum, all tied regions and every region covering the point."""

    theta: tuple[float, ...]
    values: dict[V, float]
    objective: float
    regions: tuple[CriticalRegion, ...]
    matches: tuple[CriticalRegion, ...]

    @property
    def region(self) -> CriticalRegion:
        """Use solver order to resolve ties consistently."""
        return self.regions[0]

    def __getitem__(self, variable: V) -> float:
        """Read a scalar decision or recovered account."""
        return self.values[variable]


class MPSolution(SolverSolution):
    """An explicit solution stored in the program's solution history.

    The inherited PPOPT methods work in solver coordinates. Use at() for
    all declared variables, including price accounts and dependent sums.
    """

    def __init__(self, model: Prg, solution: SolverSolution):
        """Capture the program before subsequent edits or objective changes."""
        self.thetas = tuple(model.thetas)
        self.variables = tuple(model.variables)
        self.bounds = tuple((t.lb, t.ub) for t in self.thetas)
        self.coefficients = np.asarray(model.C, dtype=float)
        objective = model.active_objective
        self.constant = (
            float(objective.constant) if objective is not None else 0.0
        )
        program = solution.program
        self.domain = _domain(model, program)
        self.projection = (
            program.projection if isinstance(program, PricedMPLP) else None
        )
        decisions = self.variables
        if self.projection is not None:
            decisions = tuple(
                self.variables[i] for i in self.projection.decisions
            )
        self.decisions = decisions
        super().__init__(
            program,
            [],
            solution.is_overlapping,
            solution.point_location_tolerance,
        )
        for region in solution.critical_regions:
            self.add_region(region)

    def add_region(self, region: SolverRegion) -> None:
        """Give each PPOPT record an identity, including coincident ones."""
        super().add_region(
            CriticalRegion(region, self.thetas, self.decisions, len(self))
        )

    def _values(self, region, column):
        values = region.evaluate(column)
        if self.projection is not None:
            values = self.projection.recover(values, column)
        return values.ravel()

    def _objective(self, values):
        return float(self.coefficients @ values + self.constant)

    def _column(self, theta):
        column = np.asarray(theta, dtype=float)
        if (
            column.shape != (len(self.thetas),)
            or not np.isfinite(column).all()
        ):
            message = f"Supply {len(self.thetas)} finite parameter values"
            raise ValueError(message)
        a, b = self.domain
        if np.any(a @ column > b + _VALUE_TOLERANCE):
            message = "Point is outside the parameter domain"
            raise ValueError(message)
        return column[:, None]

    def get_region(self, theta_point):
        """Select the same optimum for PPOPT and Gana point queries."""
        try:
            return self.at(*np.asarray(theta_point).ravel()).region
        except (LookupError, ValueError):
            return None

    def at(self, *theta: float) -> Point:
        """Read a point without rounding or adding to evaluation history.

        Raises ValueError outside the declared domain and LookupError for a
        point in the domain that none of the returned regions covers.
        """
        column = self._column(theta)
        matches = tuple(
            cast(CriticalRegion, r)
            for r in self.critical_regions
            if r.is_inside(column, tol=_VALUE_TOLERANCE)
        )
        if not matches:
            message = "No returned region covers this point"
            raise LookupError(message)
        values = [self._values(r, column) for r in matches]
        costs = [self._objective(v) for v in values]
        best = min(costs)
        tied = [
            i
            for i, cost in enumerate(costs)
            if np.isclose(
                cost, best, rtol=_COEFFICIENT_TOLERANCE, atol=_VALUE_TOLERANCE
            )
        ]
        index = tied[0]
        return Point(
            theta,
            dict(zip(self.variables, values[index].tolist(), strict=True)),
            costs[index],
            tuple(matches[i] for i in tied),
            matches,
        )

    def plot(self, variable: V | None = None, *, points=(), **options):
        """Plot a one-parameter policy or a two-parameter region map."""
        return plot_solution(self, variable, points, options)


def _domain(model, program):
    """Retain domain rows, including redundant bounds removed by PPOPT."""
    if isinstance(program, PricedMPLP):
        return program.domain
    a = list(model.CrA)
    b = list(model.CrB)
    for row in model.cons():
        if not row.F or any(row.matrix.values()):
            continue
        coefficients = np.zeros(len(model.thetas))
        np.add.at(coefficients, row.Z, row.F)
        a.append(-coefficients)
        b.append(row.B)
        if row.eq:
            a.append(coefficients)
            b.append(-row.B)
    return np.asarray(a, dtype=float), np.asarray(b, dtype=float)
