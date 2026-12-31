"""Evaluate and inspect the affine policies of a multiparametric LP."""

from __future__ import annotations

from collections.abc import Mapping, MutableMapping
from copy import deepcopy
from dataclasses import dataclass, fields
from functools import cached_property
from importlib import import_module
from typing import TYPE_CHECKING, cast

import numpy as np
from ppopt.critical_region import CriticalRegion as SolverRegion
from ppopt.solution import Solution as SolverSolution

from .. import _native
from ..backends.native.theta import bind_rows
from ..sets.constraint import C
from ..sets.function import F
from ..storage.symbols import theta_domain
from .priced import PricedMPLP, declared_rows

if TYPE_CHECKING:
    from ..sets.variable import V
    from .program import Prg


_COEFFICIENT_TOLERANCE = 1e-12
_VALUE_TOLERANCE = 1e-9


def _column(theta, dimension):
    """Normalize one finite point before any matrix operation."""
    values = np.asarray(theta, dtype=float)
    vectors = ((dimension,), (dimension, 1), (1, dimension))
    scalar = dimension == 1 and values.ndim == 0
    if (
        not scalar and values.shape not in vectors
    ) or not _native.finite_point(values.ravel(), dimension):
        message = f"Supply {dimension} finite parameter values"
        raise ValueError(message)
    return values.reshape(dimension, 1)


def _buffers(matrix, offset):
    """Retain row order when converting external solver arrays."""
    return np.asarray(matrix, dtype=float), np.asarray(offset, dtype=float)


def _apply(matrix, offset, column):
    """Return the primal or dual vector with one column per point."""
    values = _native.policy_values(_buffers(matrix, offset), column[:, 0])
    return np.asarray(values)[:, None]


def _clean(value, scale=1.0):
    """Suppress numerical noise only within a bounded display error."""
    nearest = round(value)
    error = abs(nearest - value)
    if error < _COEFFICIENT_TOLERANCE and error * scale < _VALUE_TOLERANCE:
        return nearest
    return float(value)


def _expression(thetas, coefficients, offset):
    """Multiply inside F so the original T owners keep their columns."""
    terms = []
    for value, t in zip(coefficients, thetas, strict=True):
        if value:
            terms.append(F(one=float(value), two=t, mul=True))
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


class VariableMap[Value](MutableMapping["V", Value]):
    """Ordered results keyed by scalar identity, never symbolic equality.

    A variable's hash depends on its name and its equality operator builds
    a constraint. Keep the keys alive alongside their values so IDs cannot
    be reused while a result is reachable.
    """

    def __init__(self, pairs=()):
        """Index variables in solve order."""
        self._entries: dict[int, tuple[V, Value]] = {
            id(key): (key, value) for key, value in pairs
        }

    def __getitem__(self, key):
        """Reject foreign variables even when names and columns agree."""
        try:
            return self._entries[id(key)][1]
        except KeyError:
            raise KeyError(key) from None

    def __setitem__(self, key, value):
        """Update the entry for this exact variable."""
        self._entries[id(key)] = (key, value)

    def __delitem__(self, key):
        """Delete only the given variable's entry."""
        try:
            del self._entries[id(key)]
        except KeyError:
            raise KeyError(key) from None

    def __iter__(self):
        """Yield the original keys in insertion order."""
        return (key for key, _ in self._entries.values())

    def __len__(self):
        """Count distinct variable identities."""
        return len(self._entries)

    def __eq__(self, other):
        """Compare mapping keys by identity even for ordinary dictionaries."""
        if not isinstance(other, Mapping):
            return NotImplemented
        return len(self) == len(other) and all(
            key in self and self[key] == value for key, value in other.items()
        )

    def __repr__(self):
        """Keep the familiar dictionary display in notebooks."""
        items = (
            f"{key!r}: {value!r}" for key, value in self._entries.values()
        )
        return "{" + ", ".join(items) + "}"

    def copy(self):
        """Copy the mapping while sharing its variables and values."""
        return type(self)(self._entries.values())

    def __reduce__(self):
        """Rebuild the identity index after graph copy or deserialization."""
        return type(self), (tuple(self._entries.values()),)


class CriticalRegion(SolverRegion):
    """Gana inequalities and policies in solve-time column order.

    The matrices store the unrounded rows. Construct scalar C and F
    objects only when the user asks to inspect the corresponding rows.
    """

    def __init__(self, region, thetas, decisions, number):
        """Retain solver rows, active sets and the solve-time column order."""
        super().__init__(
            **{
                f.name: deepcopy(getattr(region, f.name))
                for f in fields(SolverRegion)
            }
        )
        self.number = number
        self.thetas = thetas
        self.decisions = decisions

    def __setstate__(self, state):
        """Rebuild legacy cached rows from the saved numerical policy.

        Older dictionaries can alias homonymous variables and contain
        ungrouped equation text. Current identity mappings load unchanged.
        """
        for name in ("functions", "equations"):
            if isinstance(state.get(name), dict):
                del state[name]
        self.__dict__.update(state)

    def is_inside(self, theta, tol=_VALUE_TOLERANCE) -> bool:
        """Check the closed inequalities E theta <= f, including facets."""
        return self._contains(_column(theta, len(self.thetas)), tol)

    def _contains(self, column, tol):
        """Test the full constraint matrix with a validated column."""
        return _native.policy_contains(
            _buffers(self.E, self.f), column[:, 0], tol
        )

    def evaluate(self, theta) -> np.ndarray:
        """Apply the physical decision policy to one parameter vector."""
        return self._policy(_column(theta, len(self.thetas)))

    def _policy(self, column):
        """Evaluate the full batch of affine rows without scalar expansion."""
        return _apply(self.A, self.b, column)

    def lagrange_multipliers(self, theta) -> np.ndarray:
        """Apply the dual policy in the same parameter coordinates."""
        return _apply(self.C, self.d, _column(theta, len(self.thetas)))

    @cached_property
    def constraints(self) -> tuple[C, ...]:
        """Return each row of E theta <= f in the original coordinates."""
        rows = []
        for i, (a, b) in enumerate(zip(self.E, self.f.ravel(), strict=True)):
            function = _expression(self.thetas, a, -b)
            rows.append(_row(function, i, leq=True))
        return tuple(rows)

    @cached_property
    def functions(self) -> VariableMap[F]:
        """Return the affine policy of each decision, including constants."""
        result: VariableMap[F] = VariableMap()
        for v, a, b in zip(
            self.decisions, self.A, self.b.ravel(), strict=True
        ):
            function = _expression(self.thetas, a, b)
            bind_rows(C(function))
            result[v] = function
        return result

    @cached_property
    def equations(self) -> VariableMap[C]:
        """Display each decision equation with numerical noise suppressed."""
        result: VariableMap[C] = VariableMap()
        for i, variable in enumerate(self.decisions):
            coefficients = [
                _clean(a, max(abs(t.lb), abs(t.ub)))
                for t, a in zip(self.thetas, self.A[i], strict=True)
            ]
            offset = _clean(self.b[i, 0])
            rhs = (
                _expression(self.thetas, coefficients, offset)
                if any(coefficients)
                else offset
            )
            result[variable] = _row(variable - rhs, i)
        return result


@dataclass(frozen=True)
class Point:
    """One optimum, all tied regions and every region covering the point."""

    theta: tuple[float, ...]
    values: MutableMapping[V, float]
    objective: float
    regions: tuple[CriticalRegion, ...]
    matches: tuple[CriticalRegion, ...]

    def __post_init__(self):
        """Accept ordinary dictionaries without allowing symbolic key tests."""
        if not isinstance(self.values, VariableMap):
            object.__setattr__(
                self, "values", VariableMap(self.values.items())
            )

    def __setstate__(self, state):
        """Restore older points with identity-safe lookups."""
        self.__dict__.update(state)
        self.__post_init__()

    @property
    def region(self) -> CriticalRegion:
        """Use solver order to resolve ties consistently."""
        return self.regions[0]

    def __getitem__(self, variable: V) -> float:
        """Read a scalar decision or recovered account."""
        return self.values[variable]


class MPSolution(SolverSolution):
    """An explicit solution stored in the program's solution history.

    evaluate() returns the physical decision column. Use at() for all
    declared variables, including price accounts and dependent sums.
    """

    _saved_prices: np.ndarray | None = None
    _sign = 1

    def __init__(self, model: Prg, solution: SolverSolution, *, saved=False):
        """Capture Gana's declarations and the numerical rows of this solve."""
        program = solution.program
        self.projection = (
            deepcopy(program.projection)
            if isinstance(program, PricedMPLP)
            else None
        )
        self.thetas = tuple(model.thetas)
        self.variables = tuple(model.variables)
        if saved:
            self._restore_formulation(program)
        else:
            self.domain = _domain(model, program)
            self.coefficients = np.array(model.C, dtype=float)
            objective = model.active_objective
            if objective is not None:
                self._sign = -1 if objective.sense == "max" else 1
            self.constant = (
                float(objective.constant) if objective is not None else 0.0
            )
        intervals = theta_domain(model.thetas)
        self.bounds = tuple(
            intervals if isinstance(intervals, list) else intervals.pairs()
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

    def _restore_formulation(self, program):
        """Older results store the projected objective and parameter domain."""
        width = program.c.size
        if self.projection is not None:
            width = self.projection.lift.shape[0]
            self.domain = deepcopy(program.domain)
        else:
            self.domain = program.A_t.copy(), program.b_t.flatten()
        self.thetas = self.thetas[: program.H.shape[1]]
        self.variables = self.variables[:width]
        self.coefficients = program.c.flatten()
        self.constant = float(program.c_c.item())
        if self.projection is not None:
            self._saved_prices = program.H.copy()

    def add_region(self, region: SolverRegion) -> None:
        """Give each PPOPT record an identity, including coincident ones."""
        vars(self).pop("_policy_snapshot", None)
        super().add_region(
            CriticalRegion(region, self.thetas, self.decisions, len(self))
        )

    def __getstate__(self):
        """Rebuild native handles from solver data after loading."""
        state = vars(self).copy()
        state.pop("_policy_snapshot", None)
        return state

    @cached_property
    def _policy_snapshot(self):
        """Capture original domain, decision order and price coefficients."""
        lift = (
            self.projection.native_lift()
            if self.projection is not None
            else None
        )
        regions = [
            (_buffers(r.E, r.f), _buffers(r.A, r.b))
            for r in self.critical_regions
        ]
        effects = self._saved_prices
        if effects is not None:
            effects = np.asarray(effects, dtype=float)
        objective = self.coefficients, self.constant, self._sign == -1, effects
        return _native.SavedPolicy(
            _buffers(*self.domain), regions, objective, lift
        )

    def _query(self, theta_point) -> Point | None:
        """Preserve the optional result of the array-based interface."""
        try:
            return self._point(_column(theta_point, len(self.thetas)))
        except (LookupError, ValueError):
            return None

    def get_region(self, theta_point):
        """Apply the same domain and tie rules to every region lookup."""
        point = self._query(theta_point)
        return None if point is None else point.region

    get_region_overlap = get_region
    get_region_no_overlap = get_region

    def evaluate(self, theta_point) -> np.ndarray | None:
        """Return the selected physical decisions as one column."""
        point = self._query(theta_point)
        if point is None:
            return None
        return np.array([point[v] for v in self.decisions])[:, None]

    def evaluate_objective(self, theta_point):
        """Include recovered costs and the solve-time objective constant."""
        point = self._query(theta_point)
        return None if point is None else point.objective

    def at(self, *theta: float) -> Point:
        """Read a point without rounding or adding to evaluation history.

        Raises ValueError outside the declared domain and LookupError for a
        point in the domain that none of the returned regions covers.
        """
        values = theta[0] if len(theta) == 1 else theta
        return self._point(_column(values, len(self.thetas)))

    def _point(self, column) -> Point:
        """Query the original domain before comparing overlapping policies."""
        values, cost, ties, matches = self._policy_snapshot.at(
            column[:, 0], _VALUE_TOLERANCE, _COEFFICIENT_TOLERANCE
        )
        regions = cast("list[CriticalRegion]", self.critical_regions)
        return Point(
            tuple(column[:, 0].tolist()),
            VariableMap(zip(self.variables, values, strict=True)),
            cost,
            tuple(regions[i] for i in ties),
            tuple(regions[i] for i in matches),
        )

    def plot(self, variable: V | None = None, *, points=(), **options):
        """Plot a one-parameter policy or a two-parameter region map."""
        regions = import_module("..plotting.regions", __package__)
        return regions.plot_solution(self, variable, points, options)


def _domain(model, program):
    """Retain domain rows, including redundant bounds removed by PPOPT."""
    if isinstance(program, PricedMPLP):
        return deepcopy(program.domain)
    domain = theta_domain(model.thetas)
    a, b = _native.policy_domain(domain, declared_rows(model))
    return np.asarray(a).reshape(len(b), len(domain)), np.asarray(b)
