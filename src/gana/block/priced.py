"""Compile unit-price accounts into an MPLP's parametric objective."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, cast

import numpy as np
from ppopt.critical_region import CriticalRegion
from ppopt.mplp_program import MPLP_Program
from scipy.sparse import csr_matrix

from .. import _native
from ..backends.native.constraints import projection, row_layout
from ..backends.native.export import _parametric_arrays, parametric_inputs

if TYPE_CHECKING:
    from ..sets.theta import T
    from ..sets.variable import V
    from .program import Prg


@dataclass(frozen=True)
class UnitPrice:
    """One registered account equals scale times price times quantity."""

    quantity: int
    theta: int
    scale: float


def price_terms(
    account: V,
    quantity: V,
    price: T,
    multiplier: float,
    existing: dict[int, UnitPrice],
) -> dict[int, UnitPrice]:
    """Validate and stage the whole indexed declaration before registration."""
    if not _native.finite_point([multiplier], 1):
        message = "A price multiplier must be finite"
        raise ValueError(message)
    if len(account) != len(quantity) or len(price) not in (
        1,
        len(account),
    ):
        message = "Account, quantity and price dimensions do not match"
        raise ValueError(message)
    terms: dict[int, UnitPrice] = {}
    for i, (total, usage) in enumerate(zip(account, quantity)):
        theta = price[0 if len(price) == 1 else i]
        col = cast(int, total.n)
        term = UnitPrice(
            cast(int, usage.n), cast(int, cast("T", theta).n), multiplier
        )
        previous = terms.get(col, existing.get(col))
        if previous is not None and previous != term:
            message = "Account already has a different unit price"
            raise ValueError(message)
        terms[col] = term
    return terms


class PriceProjection:
    """Recover the declared accounts using the same map as the solver."""

    def __init__(self, program: Prg):
        """Derive physical and priced coordinates from source equations."""
        program._require_numerical_formulation("PriceProjection")
        prices = [
            (j, price.quantity, price.theta, price.scale)
            for j, price in program.unit_prices.items()
        ]
        self._map = _native.price_map(
            program.n_variables, prices, declared_rows(program)
        )
        decisions, starts, indices, values, products = self._map.parts()
        self.decisions = decisions
        self.quantities = [t[0] for t in products]
        self.thetas = [t[1] for t in products]
        self.scales = np.array([t[2] for t in products])
        self.lift = csr_matrix(
            (values, indices, starts),
            shape=(program.n_variables, len(decisions) + len(products)),
        )

    def native_lift(self):
        """Map original columns to physical decisions and scaled products."""
        if "_map" in vars(self):
            return self._map
        # Programs serialized before native maps retain the public arrays.
        return (
            self.decisions,
            self.lift.indptr,
            self.lift.indices,
            self.lift.data,
            list(zip(self.quantities, self.thetas, self.scales, strict=True)),
        )

    def split(self, matrix):
        """Split the projected coefficients into decisions and priced terms."""
        rows = np.asarray(matrix, dtype=float)
        physical, products = _native.price_parts(
            self.native_lift(), rows, rows.shape[1]
        )
        return (
            np.asarray(physical).reshape(len(rows), len(self.decisions)),
            np.asarray(products).reshape(len(rows), len(self.quantities)),
        )

    def products(self, coefficients):
        """Combine products with the same decision and theta."""
        return _native.price_products(self.native_lift(), coefficients)

    def objective_matrix(self, products, n_thetas):
        """Accumulate repeated quantity/price pairs into the PPOPT H matrix."""
        matrix = _native.price_objective(
            self.native_lift(), products, n_thetas
        )
        return np.asarray(matrix).reshape(len(self.decisions), n_thetas)

    def recover(self, decisions, theta):
        """Evaluate each account before rounding the primal solution."""
        values = _native.recover_prices(
            self.native_lift(), decisions[:, 0], theta[:, 0]
        )
        return np.asarray(values)[:, None]


@dataclass(frozen=True)
class _EqualityRows:
    """Original physical rows, including constraints PPOPT may remove."""

    A: np.ndarray
    b: np.ndarray
    F: np.ndarray
    equalities: list[int]
    domain: tuple[np.ndarray, np.ndarray]

    def region(self, program: MPLP_Program) -> CriticalRegion | None:
        """Recover a unique primal and the dual in PPOPT's scaled basis."""
        active = program.equality_indices
        axes = program.H.shape[1]
        candidate = _native.equality_candidate(
            axes,
            (*_buffers(self.A, self.b, self.F), self.equalities),
            (*_buffers(program.A, program.b, program.F), active),
            _buffers(program.H, program.c),
            _buffers(*self.domain),
        )
        if candidate is None:
            return None
        E, f = _arrays(candidate.inputs(), axes)
        if len(E):
            witness = program.solver.solve_lp(None, E, f)
            if witness is None or not candidate.accepts(witness.sol.ravel()):
                return None
        primal, dual, domain = candidate.maps()
        return CriticalRegion(
            *_arrays(primal, axes),
            *_arrays(dual, axes),
            *_arrays(domain, axes),
            active,
        )


def _buffers(*arrays):
    """Pass the solver's row-major numeric values to the native core."""
    return tuple(np.asarray(array, dtype=float) for array in arrays)


def _arrays(pair, axes) -> tuple[np.ndarray, np.ndarray]:
    """Restore PPOPT matrix and column shapes for one affine map."""
    matrix, vector = pair
    return np.asarray(matrix).reshape(-1, axes), np.asarray(vector)[:, None]


def declared_rows(program):
    """Share accepted decision and theta axes without a scalar round trip."""
    compiled = projection(program)
    if compiled is not None:
        return compiled.matrix, compiled.axis(True), row_layout(program)
    return (
        program._exact_rows(),
        program._exact_rows(theta=True),
        row_layout(program),
    )


def declared_inputs(program, projection=None):
    """Project reloaded and edited declarations, including repeated terms."""
    limits = vars(program).get("effective_bounds")
    bounds = None if limits is None else (limits.lower, limits.upper)
    objective = program.active_objective
    domain = [(t.lb, t.ub) for t in program.thetas]
    buffers = _native.project_declared(
        domain,
        declared_rows(program),
        bytes(v.nn for v in program.variables),
        (program.C, objective.constant),
        bounds,
        None if projection is None else projection.native_lift(),
    )
    return _parametric_arrays(buffers, len(domain))


def equality_region(
    model: Prg, program: MPLP_Program
) -> CriticalRegion | None:
    """Recover a policy only from a full set of decision equalities.

    PPOPT's strict-complementarity check can be unbounded with no active
    inequalities. Reconstruct the original rows only for a missing policy.
    """
    if isinstance(program, PricedMPLP):
        return program.equality_region()
    if len(program.equality_indices) != program.num_x():
        return None
    inputs = parametric_inputs(model)
    if inputs is None:
        inputs = declared_inputs(model)
    return _EqualityRows(
        inputs["A"],
        inputs["b"],
        inputs["F"],
        inputs["equality_indices"],
        (inputs["A_t"], inputs["b_t"]),
    ).region(program)


class PricedMPLP(MPLP_Program):
    """MPLP in physical coordinates with recovery of named variables."""

    def __init__(self, program: Prg):
        """Compile a continuous LP with unit prices and a scalar objective."""
        program._require_numerical_formulation("PricedMPLP")
        if program.active_objective is None:
            message = "Set an objective before compiling a price-parametric LP"
            raise ValueError(message)
        if not _native.continuous(program._domain_flags()):
            message = "Price-parametric MPLP requires continuous decisions"
            raise ValueError(message)
        self.projection = PriceProjection(program)
        inputs = parametric_inputs(program, self.projection)
        if inputs is None:
            inputs = declared_inputs(program, self.projection)
        self.domain = inputs["A_t"].copy(), inputs["b_t"].ravel().copy()
        equalities = inputs["equality_indices"]
        if len(equalities) >= len(self.projection.decisions):
            self._original_rows = _EqualityRows(
                inputs["A"], inputs["b"], inputs["F"], equalities, self.domain
            )
        super().__init__(**inputs)

    def equality_region(self):
        """Preserve projected bounds and equations before preprocessing."""
        rows = getattr(self, "_original_rows", None)
        return None if rows is None else rows.region(self)
