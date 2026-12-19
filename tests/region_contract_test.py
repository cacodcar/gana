"""Independent contracts for ownership, policy text and equality recovery."""

from copy import deepcopy

import numpy as np
import pytest
from ppopt.solution import Solution as SolverSolution

from gana import Prg, T, V, inf


def demand():
    """Two decisions with different values in a fixed declaration order."""
    p = Prg()
    p.x, p.y = V(), V()
    p.t = T(_=(1, 5))
    p.first = p.x >= p.t
    p.second = p.y >= p.t + 2
    p.cost = inf(p.x + p.y)
    return p


@pytest.mark.parametrize(
    "access", ["point", "values", "functions", "equations", "eval"]
)
def test_only_solve_time_variables_can_index_results(access):
    """Names and column numbers agree across programs, owners do not."""
    p, foreign = demand(), demand()
    point = p.solve().at(2)
    result = {
        "point": point,
        "values": point.values,
        "functions": point.region.functions,
        "equations": point.region.equations,
        "eval": p.eval(2),
    }[access]
    assert result[p.x[0]] is not None
    with pytest.raises(KeyError):
        result[foreign.x[0]]
    if access != "point":
        assert foreign.y[0] not in result
        assert result.get(foreign.y[0]) is None
        assert all(k is v for k, v in zip(result, p.variables, strict=True))
    assert p.evaluation == {0: {(2.0,): [2.0, 4.0]}}


@pytest.mark.parametrize("legacy", [True, False])
def test_copied_policy_keys_follow_the_copied_variables(legacy):
    """Already inspected policy mappings must survive copying the graph."""
    p = demand()
    point = p.solve().at(3)
    assert point.region.functions and point.region.equations
    if legacy:
        # Previously inspected points and regions stored ordinary dicts.
        vars(point)["values"] = dict(point.values)
        vars(point.region)["functions"] = dict(point.region.functions)
        vars(point.region)["equations"] = dict(point.region.equations)
    restored, copied = deepcopy((p, point))
    assert copied[restored.y[0]] == pytest.approx(5)
    assert copied.region is restored.solution.at(3).region
    for mapping in (
        copied.values,
        copied.region.functions,
        copied.region.equations,
    ):
        assert restored.y[0] in mapping
        assert p.y[0] not in mapping
    assert not restored.evaluation


@pytest.mark.parametrize(("sign", "expected"), [("+", 7), ("-", -3)])
def test_subtracted_policy_groups_its_offset(sign, expected):
    """The original row and recovered equation imply the same value at t=2."""
    p = Prg()
    p.x = V(nn=False)
    p.t = T(_=(1, 5))
    rhs = p.t + 5 if sign == "+" else p.t - 5
    p.lower = p.x >= rhs
    p.cost = inf(p.x)
    point = p.solve().at(2)
    assert point[p.x[0]] == pytest.approx(expected)
    row = point.region.equations[p.x[0]]
    assert row.B + 2 * row.F[0] == pytest.approx(expected)
    for expression in (p.x - rhs, row.function):
        assert str(expression).endswith(f"-({expression.two})")
        assert expression.longname.endswith(f"-({expression.two.longname})")
        assert expression.latex().endswith(f" - ({expression.two.latex()})")
    assert f"{sign}5" in str(row)
    assert f"{sign} 5" in row.latex()


def equality():
    """PPOPT normalizes the row x-t=0 by its Euclidean length."""
    p = Prg()
    p.x = V()
    p.t = T(_=(1, 5))
    p.balance = p.x == p.t
    p.cost = inf(2 * p.x + 3)
    return p


def test_equality_alone_determines_the_policy():
    """Exercise real PPOPT and both array and history interfaces."""
    p = equality()
    s = p.solve()
    assert len(s.critical_regions) == p.n_solutions == 1
    region = s.critical_regions[0]
    for t in (1, 2.25, 5):
        np.testing.assert_allclose(s.evaluate([t]), [[t]])
        dual = region.lagrange_multipliers(t)
        assert dual.shape == (1, 1)
        np.testing.assert_allclose(
            s.program.A[region.active_set].T @ dual, [[-2]]
        )
        assert s.at(t).objective == pytest.approx(2 * t + 3)
    assert not p.evaluation
    assert p.eval(2.25)[p.x[0]] == pytest.approx(2.25)
    assert p.evaluation == {0: {(2.25,): [2.25]}}
    with pytest.raises(ValueError, match="outside"):
        s.at(5.1)


@pytest.fixture
def empty_solver(monkeypatch):
    """Isolate recovery when PPOPT reports no regions."""
    monkeypatch.setattr(
        "gana.block.program.solve_mpqp",
        lambda m, _algorithm: SolverSolution(m, []),
    )


def test_equality_policy_retains_bounds_and_parameter_rows(empty_solver):
    """The declared domain and the feasible part of it remain distinct."""
    p = Prg()
    p.x = V()
    p.t = T(_=(1, 5))
    p.balance = p.x == p.t - 2
    p.cap = p.x <= 2
    p.limit = p.t <= 4.5
    p.cost = inf(p.x)
    s = p.solve()
    assert len(s.critical_regions) == 1
    region = s.critical_regions[0]
    for t in (2, 3.5, 4):
        assert s.at(t)[p.x[0]] == pytest.approx(t - 2)
    for t in (1.5, 4.25):
        assert not region.is_inside(t)
        with pytest.raises(LookupError, match="covers"):
            s.at(t)
    with pytest.raises(ValueError, match="outside"):
        s.at(4.75)


@pytest.mark.parametrize(
    "problem", ["inconsistent", "underdetermined", "empty"]
)
def test_no_recovery_without_a_feasible_unique_policy(empty_solver, problem):
    """A missing region alone never justifies inventing a solution."""
    p = equality()
    if problem == "inconsistent":
        p.conflict = p.x == p.t + 1
    elif problem == "underdetermined":
        p.y = V()
        p.repeated = p.x == p.t
    else:
        p.impossible = p.x <= 0
    s = p.solve()
    assert not s.critical_regions
    assert p.n_solutions == 0 and not p.solutions
    assert s.evaluate([3]) is None


def test_dependent_equality_can_restrict_the_policy_to_one_point(empty_solver):
    """A second equation may coincide only at one feasible parameter."""
    p = equality()
    p.fixed = p.x == 3
    s = p.solve()
    assert s.at(3)[p.x[0]] == pytest.approx(3)
    assert s.evaluate([2.5]) is None and s.evaluate([3.5]) is None


def test_priced_recovery_does_not_drop_conflicting_equations(empty_solver):
    """PPOPT preprocessing can remove a dependent but inconsistent row."""
    p = equality()
    p.bill = V()
    p.add_price(p.bill, p.x, p.t)
    p.total = inf(p.bill)
    p.inconsistent = p.x == p.t + 1
    assert not p.solve().critical_regions
    assert not p.solutions


def test_coupled_equality_recovery_retains_priced_dual(empty_solver):
    """Two equations with one priced quantity and one free variable."""
    p = Prg()
    p.x, p.y, p.bill = V(), V(nn=False), V()
    p.t, p.u = T(_=(1, 5)), T(_=(-2, 2))
    p.add_price(p.bill, p.x, p.t)
    p.first = p.x + p.y == p.t
    p.second = p.x - p.y == p.u
    p.limit = p.x <= 2
    p.cost = inf(p.bill + 3 * p.y)
    s = p.solve()
    point = s.at(1, 2)
    assert list(point.values.values()) == pytest.approx([1.5, -0.5, 1.5])
    assert point.objective == pytest.approx(0)
    dual = point.region.lagrange_multipliers([1, 2])
    assert dual.shape == (2, 1)
    basis = s.program.A[point.region.active_set]
    np.testing.assert_allclose(basis.T @ dual, [[-1], [-3]])
    assert s.evaluate([1, -2]) is None
    assert s.evaluate([4, 1]) is None


def test_result_copy_and_mutation_keep_foreign_keys_distinct():
    """Deleting a key must never remove the same column of another program."""
    p, other = demand(), demand()
    point = p.solve().at(2)
    values = point.values.copy()
    assert values == {p.x[0]: 2, p.y[0]: 4}
    assert values != {other.x[0]: 2, other.y[0]: 4}
    assert other.y[0] not in values.keys()
    assert (other.x[0], 2) not in values.items()
    with pytest.raises(KeyError):
        del values[other.x[0]]
    del values[p.x[0]]
    assert len(values) == 1 and point[p.x[0]] == 2
    assert str(p.y[0]) in repr(values)


def test_parameter_equality_restricts_both_sides_of_a_fractional_policy():
    """A pure theta equality constrains the domain, even after presolve."""
    p = Prg()
    p.x = V()
    p.t = T(_=(1, 5))
    p.balance = 2 * p.x == p.t
    p.fixed = p.t == 3
    p.cost = inf(p.x)
    s = p.solve()
    point = s.at(3)
    assert point[p.x[0]] == pytest.approx(1.5)
    assert point.region.equations[p.x[0]].F == pytest.approx([0.5])
    for t in (2, 4):
        with pytest.raises(ValueError, match="outside"):
            s.at(t)


def test_recovered_plot_ignores_roundoff_in_a_satisfied_equation(empty_solver):
    """Tiny residuals in the solved basis must not clip a valid interval."""
    p = Prg()
    p.x = V()
    p.t = T(_=(1, 5))
    p.balance = 3.7 * p.x == p.t + 1
    p.cost = inf(p.x)
    s = p.solve()
    line = s.plot().data[0]
    assert line.x == pytest.approx((1, 5))
    assert line.values == pytest.approx((2 / 3.7, 6 / 3.7))


def test_implicit_bounds_cannot_supply_missing_equality_rank(empty_solver):
    """Two declared equations constrain only one of the two decisions."""
    p = equality()
    p.y = V()
    p.fixed = p.t == 3
    p.floor = p.y >= 2
    p.cap = p.y <= 2
    # PPOPT can promote matching bounds to an equality during presolve.
    assert not p.solve().critical_regions
    assert not p.solutions


def test_coupled_equalities_recover_a_zero_intercept(empty_solver):
    """Recover x=t, y=2t+3 up to the cap, including both endpoints."""
    p = equality()
    p.y = V()
    p.link = p.y - 2 * p.x == 3
    p.cap = p.y <= 10
    p.total = inf(3 * p.x + p.y + 1)
    s = p.solve()
    assert len(s.critical_regions) == 1
    for t in (1, 2.25, 3.5):
        point = s.at(t)
        assert point[p.x[0]] == pytest.approx(t)
        assert point[p.y[0]] == pytest.approx(2 * t + 3)
        assert point.objective == pytest.approx(5 * t + 4)
    assert s.evaluate([3.6]) is None
    assert s.plot().data[0].x == pytest.approx((1, 3.5))


def test_large_independent_values_do_not_hide_a_conflict(empty_solver):
    """Rounding in y must not turn x=t and x=t+0.1 into compatible rows."""
    p = equality()
    p.y = V()
    p.large = p.y == 1e15
    p.conflict = p.x == p.t + 0.1
    assert not p.solve().critical_regions
    assert not p.solutions


def test_inspected_legacy_equations_refresh_grouping():
    """Old cached rows can carry a stale, ungrouped expression name."""
    p = demand()
    point = p.solve().at(2)
    variable = p.y[0]
    equations = dict(point.region.equations)
    row = equations[variable]
    row.function.name = f"{variable}-{row.function.two}"
    vars(point.region)["equations"] = equations
    restored, saved = deepcopy((p, point))
    recovered = saved.region.equations[restored.y[0]]
    assert str(recovered).endswith(f"-({recovered.function.two})=0")
    assert saved[restored.y[0]] == pytest.approx(4)
