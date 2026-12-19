"""Versioned synthetic build workloads and independent sparse references."""

from dataclasses import dataclass
from typing import Any

import numpy as np

from gana import I, P, Prg, V, inf, sigma

SIZES = {
    "weighted": (100, 1000),
    "inventory": (1, 100_000),
    "unshifted": (8, 8760),
    "lag": (8, 8760),
    "lead": (8, 8760),
}
CI_SIZES = {
    **SIZES,
    "inventory": (1, 10_000),
    "lag": (8, 1000),
    "lead": (8, 1000),
}
SHIFTED_ROWS = "two padded positions collapsed into one row"
SHIFTS = {"unshifted": 0, "lag": -2, "lead": 2}


def _close(actual, expected) -> bool:
    """Disallow accidental NumPy broadcasting and relative tolerances."""
    return np.shape(actual) == np.shape(expected) and bool(
        np.allclose(actual, expected, atol=1e-10, rtol=0)
    )


@dataclass(frozen=True)
class Case:
    """Hold only input data during measurement. Build the oracle afterward."""

    name: str
    sites: int
    periods: int
    inputs: list[float]

    def build(self):
        """Register one named block on nonnegative continuous variables."""
        p: Any = Prg()
        p.hour = I(size=self.periods)
        if self.name == "inventory":
            p.x = V(p.hour)
            p.receipt = P(p.hour, _=self.inputs)
            p.block = p.x == 0.9 * p.x(p.hour - 1) + p.receipt
            p.cost = inf(sigma(p.x))
        else:
            p.site = I(size=self.sites)
            p.x = V(p.site, p.hour)
            if self.name == "weighted":
                p.weight = P(p.site, _=self.inputs)
                weighted = p.weight * p.x
                p.block = weighted <= P(_=20)
                p.cost = inf(sigma(weighted))
            else:
                shift = SHIFTS[self.name]
                selected = p.x(p.site, p.hour + shift)
                p.block = sigma(0.9 * selected, p.site) <= P(_=9)
                p.cost = inf(sigma(p.x))
        return p

    def reference(self):
        """Derive CSR offsets, columns, values, RHS and costs by position."""
        n = self.periods
        columns = self.sites * n
        if self.name == "weighted":
            ids = np.arange(columns)
            weights = 1 + (ids // n) % 7
            return (
                np.arange(columns + 1),
                ids,
                weights,
                np.full(columns, 20),
                weights,
            )
        if self.name == "inventory":
            # Row zero has no predecessor. Later rows use columns t-1 and t.
            terms = np.arange(2 * n - 1)
            return (
                np.r_[0, np.arange(1, 2 * n, 2)],
                terms // 2,
                np.where(terms % 2, -0.9, 1.0),
                np.ones(n),
                np.ones(n),
            )
        source = np.arange(n) + SHIFTS[self.name]
        valid = (source >= 0) & (source < n)
        ids = source[valid, None] + n * np.arange(self.sites)
        return (
            np.r_[0, np.cumsum(valid) * self.sites],
            ids.ravel(),
            np.full(ids.size, 0.9),
            np.full(n, 9),
            np.ones(columns),
        )

    def _collapsed_padding(self, matrix, rhs) -> bool:
        """Recognize the exact old lag/lead defect, never a valid result.

        The base zipped s*(n-1) unique coordinates with s*n source rows,
        dropping the tail and grouping consecutive runs of n-1 positions.
        """
        n = self.periods
        if self.name not in {"lag", "lead"} or matrix.shape != (
            n - 1,
            self.sites * n,
        ):
            return False
        shift = SHIFTS[self.name]
        positions = np.arange(self.sites * (n - 1))
        hours = positions % n + shift
        positions = positions[(hours >= 0) & (hours < n)]
        rows = positions % (n - 1)
        ids = positions[np.argsort(rows, kind="stable")] + shift
        counts = np.bincount(rows, minlength=n - 1)
        return (
            np.array_equal(np.diff(matrix.indptr), counts)
            and np.array_equal(matrix.indices, ids)
            and _close(matrix.data, np.full(len(ids), 0.9))
            and _close(rhs, np.full(n - 1, 9))
        )

    def _metadata_error(self, program, objective) -> str:
        """Even a known malformed base must have the expected model data."""
        if not program.x.nn or program.x.itg or program.x.bnr:
            return "incorrect variable domain"
        if len(program.constraint_sets) != 1 or program.block.nn:
            return "incorrect constraint block"
        if program.block.leq != (self.name != "inventory"):
            return "incorrect row sense"
        if not _close(program.C, objective) or not _close(
            program.cost.constant, 0
        ):
            return "incorrect objective"
        return ""

    def check(self, program, matrix, rhs) -> str:
        """Report the first mathematical error, independently of timings."""
        offsets, ids, values, bounds, objective = self.reference()
        if reason := self._metadata_error(program, objective):
            return reason
        matrix.sort_indices()
        if matrix.shape != (len(bounds), len(objective)):
            if self._collapsed_padding(matrix, rhs):
                return SHIFTED_ROWS
            return "incorrect shape"
        if not _close(rhs, bounds):
            return "incorrect RHS"
        return _sparse_error(matrix, offsets, ids, values)


def _sparse_error(matrix, offsets, ids, values) -> str:
    """Distinguish missing terms from wrong columns and changed weights."""
    if not np.array_equal(matrix.indptr, offsets):
        return "incorrect terms per row"
    if not np.array_equal(matrix.indices, ids):
        return "incorrect columns"
    if not _close(matrix.data, values):
        return "incorrect coefficients"
    return ""


def prepare(case: str, size: str) -> Case:
    """Generate deterministic inputs before starting the construction timer."""
    sites, periods = SIZES[case]
    if size == "small":
        sites, periods = (1 if case == "inventory" else 2), 4
    elif size == "ci":
        sites, periods = CI_SIZES[case]
    elif size != "full":
        message = f"Unknown size {size!r}"
        raise ValueError(message)
    data: list[float] = []
    if case == "weighted":
        data = [1 + s % 7 for s in range(sites)]
    elif case == "inventory":
        data = [1] * periods
    return Case(case, sites, periods, data)
