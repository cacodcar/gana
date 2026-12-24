"""Wide reductions checked against frozen code and independent answers."""

from copy import deepcopy
from fractions import Fraction
from math import inf

import numpy as np
import pytest

from gana import _native
from gana.reduction import Report, exact
from gana.reduction.bounds import Bounds
from tests import reference_elimination


def reduce_case(solve, original, cost, equalities, flags, protected=False):
    """Compare model, ordered inverses, provenance and budgets."""
    rows = deepcopy(original)
    bounds = None if protected else Bounds.declared(flags)
    report = Report("wide", len(flags), bytearray(len(rows)))
    goal = solve(rows, deepcopy(cost), equalities, flags, bounds, report)
    return (
        rows,
        goal,
        bounds,
        report.reasons,
        report.dependencies,
        report.bound_sources,
        list(report.substitutions.items()),
        report.skipped,
        report.checks,
    )


def compare_draws(count, seed):
    """Repeat on fresh mixed-integer rows, including protected theta axes."""
    rng = np.random.default_rng(seed)
    checks = 0
    for case in range(count):
        width = int(rng.integers(1, 7))
        flags = bytes(rng.integers(0, 6, size=width).tolist())
        size = int(rng.integers(1, 10))
        protected = case % 5 == 0
        ids = range(-2 if protected else 0, width)
        coefficients = (-5, -3, -2, -1, -0.5, 0.25, 1, 2, 3, 5)
        rows = {}
        for i in range(size):
            columns = rng.permutation(ids)[
                : rng.integers(0, len(ids) + 1)
            ].tolist()
            terms = {
                j: coefficients[rng.integers(len(coefficients))]
                for j in columns
            }
            rhs = int(rng.integers(-8, 9))
            rows[i] = terms, rhs
        if protected:
            terms, rhs = rows[0]
            rows[0] = terms, rhs + 2**160
        equalities = {i for i in rows if rng.random() < 0.5}
        cost = ({j: int(rng.integers(-3, 5)) for j in range(width)}, 7)
        data = rows, cost, equalities, flags, protected
        result = reduce_case(exact.simplify, *data)
        expected = reduce_case(reference_elimination._wide, *data)
        assert result == expected, (seed, case, data, result, expected)
        checks += result[-1]
    return checks


def test_independent_reductions_with_native_lp_proofs():
    """The same seed can be used for a larger standalone comparison."""
    assert compare_draws(35, 20260928) > 0


def test_wide_cancellation_commits_only_a_representable_pivot(monkeypatch):
    """The 160-bit contributions cancel before any solver conversion."""
    n = 2**160
    rows = {
        0: ({0: -n, 1: n}, n),
        1: ({0: n + 3, 1: -n}, -n + 1),
        2: ({2: 1}, 5),
    }
    goal = ({0: n + 5, 1: -n, 2: 1}, -n + 3)
    calls = []
    eliminate = _native.eliminate_rows

    def record(*args):
        plan = eliminate(*args)
        calls.append(plan)
        return plan

    monkeypatch.setattr(_native, "eliminate_rows", record)
    args = rows, goal, {0}, bytes(3)
    actual = reduce_case(exact.simplify, *args)
    assert actual == reduce_case(reference_elimination._wide, *args)
    assert len(calls) == 1
    assert calls[0]["substitutions"] == {1: (1, {0: 1})}
    assert actual[1] == ({0: 5, 2: 1}, 3)
    assert actual[0] == {1: ({0: 3}, 1)}


def test_protected_columns_and_wide_offsets_do_not_alias():
    """A theta occurrence and a decision can share the same ordinal."""
    n = 2**160
    rows = {
        0: ({-1: -1, 0: 1}, n),
        1: ({-1: -2, 0: 2}, 2 * n),
        2: ({-1: -1, 0: 1}, n + 1),
        3: ({0: 1}, 2),
    }
    args = rows, ({0: 1}, 0), {0, 1, 2}, bytes([1]), True
    result = reduce_case(exact.simplify, *args)
    assert result == reduce_case(reference_elimination._wide, *args)
    assert result[0] == {i: rows[i] for i in (0, 2, 3)}
    assert not result[6]
    assert result[7] == ["Protected parametric domains and decisions"]


@pytest.mark.parametrize("large", [2**160, 2**300])
def test_auxiliary_witness_uses_original_values_behind_equal_doubles(large):
    """A one-unit RHS difference must survive a rounded auxiliary LP."""
    rows = {0: ({0: 1}, large), 1: ({0: 1}, large + 1)}
    rhs = _native.Auxiliary(rows, [], [-inf], [inf], 0)
    assert rhs.inputs() == ([float(large)], [[1]], [1])
    assert rhs.verify([1]) is None
    valid = _native.Auxiliary(rows, [], [-inf], [inf], 1)
    assert valid.verify([1]) == [(0, 0, (1, 1))]
    facts = [(1, {0: 1}, 1)]
    assert exact._validate({0: large}, large, facts, [float(large)]) == (
        (1, Fraction(large)),
    )


def test_smallest_dyadic_and_nonrepresentable_intersection():
    """The former fits binary64 exactly, while one third must stay a row."""
    tiny = float.fromhex("0x1p-1074")
    rows = {0: ({0: tiny}, tiny), 1: ({1: 3}, 1)}
    result = reduce_case(exact.simplify, rows, ({}, 0), set(), bytes(2))
    assert list(result[2].upper) == [1, inf]
    assert result[0] == {1: rows[1]}


def test_exact_fraction_and_external_integer_preserve_a_third():
    """A fractional ratio is not allowed to round into a stored bound."""
    n = 2**160
    rows = {
        0: ({0: Fraction(n, 3)}, Fraction(n + 1, 3)),
        1: ({1: np.int64(3)}, np.int64(2)),
    }
    data = rows, ({}, 0), set(), bytes([0, 3])
    result = reduce_case(exact.simplify, *data)
    assert result[0] == {0: rows[0]}
    assert list(result[2].upper) == [inf, 0]
    assert result[6] == [(1, (0, {}))]


def test_work_budgets_leave_fixed_columns_and_wide_equations_intact():
    """A protected domain still checks parallel rows before the span cap."""
    rows = {i: ({i: 1}, 2**160 + i) for i in range(129)}
    rows[129] = ({0: 2}, 2**161)
    args = rows, ({}, 0), set(rows), bytes(129), True
    result = reduce_case(exact.simplify, *args)
    assert result == reduce_case(reference_elimination._wide, *args)
    assert result[4] == {129: 0}
    assert result[7] == [
        "Equality span work budget",
        "Protected parametric domains and decisions",
    ]
