"""Compare Gana point queries, numerical rows and displayed decisions."""

import numpy as np
import pytest
from ppopt.critical_region import CriticalRegion as SolverRegion
from ppopt.solution import Solution as SolverSolution

from gana import I, Prg, T, V, inf, sigma
from gana.block.multiparametric import MPSolution


def demand():
    """Two independent demands and a floor on the second delivery."""
    p = Prg()
    p.i = I(size=2)
    p.x = V(p.i)
    p.t = T(p.i, _=[(0, 2), (0, 3)])
    p.a = p.x >= p.t
    p.b = p.x[1] >= 1
    p.c = inf(sigma(p.x))
    return p


@pytest.mark.parametrize("shape", [(2,), (2, 1), (1, 2)])
def test_one_point_has_one_column(shape):
    """An input vector must never broadcast the policy into a matrix."""
    p = demand()
    s = p.solve()
    theta = np.array([1.0, 2.0]).reshape(shape)
    point = s.at(1, 2)
    assert point.objective == pytest.approx(3)
    assert s.evaluate_objective(theta) == pytest.approx(point.objective)
    np.testing.assert_allclose(s.evaluate(theta), [[1], [2]])
    r = point.region
    assert r.is_inside(theta)
    np.testing.assert_allclose(r.evaluate(theta), [[1], [2]])
    assert s.get_region(theta) is r
    assert s.get_region_overlap(theta) is r
    assert s.get_region_no_overlap(theta) is r
    assert not p.evaluation
    assert s.at(theta).theta == (1.0, 2.0)
    assert p.eval(theta)[p.x[1]] == pytest.approx(2)
    assert p.evaluation == {0: {(1.0, 2.0): [1.0, 2.0]}}


def forbid_solver(monkeypatch, s):
    """Any solver evaluation after region generation is a regression."""

    def unexpected(*args, **kwargs):
        pytest.fail("Delegated point evaluation to PPOPT")

    for name in ("is_inside", "evaluate"):
        monkeypatch.setattr(SolverRegion, name, unexpected)
    for name in ("get_region", "evaluate", "evaluate_objective"):
        monkeypatch.setattr(SolverSolution, name, unexpected)
    monkeypatch.setattr(s.program, "evaluate_objective", unexpected)


def test_queries_and_plots_use_recovered_accounts(monkeypatch):
    """The physical decision and the priced objective use different spaces."""
    p = Prg()
    p.x, p.cost = V(), V()
    p.price = T(_=(1, 3))
    p.add_price(p.cost, p.x, p.price)
    p.requirement = p.x >= p.price
    p.objective = inf(p.cost + 4)
    s = p.solve()
    forbid_solver(monkeypatch, s)
    point = s.at(1.25)
    assert point[p.cost[0]] == pytest.approx(1.5625)
    np.testing.assert_allclose(s.evaluate([1.25]), [[1.25]])
    assert s.evaluate_objective([1.25]) == pytest.approx(5.5625)
    curve = s.plot(points=[1.25])
    np.testing.assert_allclose(
        curve.data[0].values, np.square(curve.data[0].x) + 4
    )
    assert curve.data[-1].values == pytest.approx([point.objective])
    assert not p.evaluation
    assert p.eval(1.25)[p.cost[0]] == pytest.approx(1.5625)
    assert p.n_evaluation == {0: 1}


def test_legacy_program_uses_saved_regions(monkeypatch):
    """A program stored before MPSolution can evaluate and draw in Gana."""
    p = demand()
    s = p.solve()
    p.solutions[0] = SolverSolution(s.program, s.critical_regions)
    forbid_solver(monkeypatch, s)
    monkeypatch.setattr("gana.plotting.plot.Plot.display", lambda self: self)
    assert p.draw().data
    assert p.eval(1, 2)[p.x[1]] == pytest.approx(2)
    assert p.n_solutions == p.n_formulations == 1


def region(a, b, limit=2.0):
    """One physical decision with a single upper parameter boundary."""
    return SolverRegion(
        A=np.array([[a]]),
        b=np.array([[b]]),
        C=np.zeros((1, 1)),
        d=np.zeros((1, 1)),
        E=np.array([[1.0]]),
        f=np.array([[limit]]),
        active_set=[],
    )


def explicit(*regions):
    """Import deterministic region data without solver-specific rounding."""
    p = Prg()
    p.x = V()
    p.t = T(_=(0, 3))
    p.bound = p.x >= p.t
    p.cost = inf(p.x + 5)
    saved = SolverSolution(p.ppopt(), list(regions), is_overlapping=True)
    return p, MPSolution(p, saved)


def test_overlaps_choose_the_cheapest_and_retain_all_ties():
    """All interfaces agree on region order, ties and uncovered points."""
    p, s = explicit(region(0, 2), region(1, 0), region(1, 0))
    point = s.at(1)
    assert point[p.x[0]] == 1
    assert len(point.matches) == 3
    assert point.regions == tuple(s.critical_regions[1:])
    assert point.region is s.get_region_overlap([1])
    assert s.evaluate_objective([1]) == 6
    np.testing.assert_array_equal(s.evaluate([1]), [[1]])
    assert len(s.at(2).regions) == 3
    with pytest.raises(LookupError, match="covers"):
        s.at(2.5)
    for bad in ([2.5], [4], [np.nan], [1, 2], [[[1]]]):
        assert s.get_region(bad) is None
        assert s.evaluate(bad) is None
        assert s.evaluate_objective(bad) is None
    assert not p.evaluation


def test_region_owns_exact_rows_even_after_inspection():
    """Tiny coefficients and offsets must survive display and solver edits."""
    a = 1 + 4e-13
    b = 2e-13
    limit = 2 - 3e-13
    original = region(a, b, limit)
    p, s = explicit(original)
    r = s.critical_regions[0]
    assert r.constraints[0].B == limit
    policy = r.functions[p.x[0]]
    assert policy[0].F == [-a]
    assert policy[0].B == -b
    assert r.is_inside([limit], tol=0)
    assert not r.is_inside([2], tol=0)
    original.A[:] = 0
    original.f[:] = 0
    assert s.at(1)[p.x[0]] == a + b
    assert s.evaluate_objective([1]) == a + b + 5


def test_legacy_objective_and_domain_survive_model_edits():
    """Recover the stored solve even when the live program has been edited."""
    p = demand()
    s = p.solve()
    p.solutions[0] = SolverSolution(s.program, s.critical_regions)
    p.changed = inf(10 * sigma(p.x) + 7)
    p.cap = p.t[0] <= 0.5
    p.spare = V()
    assert p.eval(1, 2)[p.x[0]] == pytest.approx(1)
    assert p.solution.evaluate_objective([1, 2]) == pytest.approx(3)
    assert all(v is not p.spare[0] for v in p.solution.variables)


def test_single_parameter_history_uses_scalar_keys():
    """Array queries cannot leave an empty or unhashable history record."""
    p, s = explicit(region(1, 0))
    p.solutions[0] = s
    assert p.eval(np.array([1.0]))[p.x[0]] == 1
    assert p.evaluation == {0: {(1.0,): [1.0]}}
    assert p.x[0].eval(1.0) == 1


def test_saved_price_projection_uses_original_cost():
    """The old objective includes a price times a physical quantity."""
    p = Prg()
    p.x, p.cost = V(), V()
    p.t = T(_=(1, 3))
    p.add_price(p.cost, p.x, p.t)
    p.lower = p.x >= p.t
    p.obj_min = inf(2 * p.cost + 5)
    s = p.solve()
    p.solutions[0] = SolverSolution(s.program, s.critical_regions)
    p.changed = inf(p.x)
    assert p.eval(2)[p.cost[0]] == pytest.approx(4)
    assert p.solution.evaluate_objective([2]) == pytest.approx(13)
    assert p.solution.plot(points=[2]).data[-1].values == pytest.approx([13])


def test_map_observations_use_normalized_points():
    """Column and row inputs locate one pair of scalar coordinates each."""
    s = demand().solve()
    row = np.array([[1.0, 2.0]])
    plot = s.plot(points=[row, row.T])
    assert plot.data[-1].coordinates == ((1, 2), (1, 2))


def test_reading_saved_solution_directly_uses_gana(monkeypatch):
    """Direct solution access must also upgrade an older saved solve."""
    p = demand()
    s = p.solve()
    p.solutions[0] = SolverSolution(s.program, s.critical_regions)
    forbid_solver(monkeypatch, s)
    assert p.solution.evaluate_objective([1, 2]) == pytest.approx(3)
    assert p.solution is p.solutions[0]
    assert not p.evaluation
