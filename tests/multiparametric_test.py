"""The same optimal policy supplies Gana rows, point queries and plots."""

import numpy as np
import pytest
from matplotlib import pyplot as plt
from ppopt.solution import Solution as SolverSolution

from gana import I, Prg, T, V, inf, plotting, sigma, sup
from gana.block.multiparametric import CriticalRegion, MPSolution
from gana.sets.constraint import C
from gana.sets.function import F


@pytest.fixture
def transport():
    p = Prg()
    p.i = I(size=4)
    p.j = I(size=2)
    p.x = V(p.i)
    p.t = T(p.j, _=[(0, 1000), (0, 1000)])
    p.first = p.x[0] + p.x[1] <= 350
    p.second = p.x[2] + p.x[3] <= 600
    p.east = p.x[0] + p.x[2] >= p.t[0]
    p.west = p.x[1] + p.x[3] >= p.t[1]
    p.cost = inf(178 * p.x[0] + 187 * p.x[1] + 187 * p.x[2] + 151 * p.x[3])
    return p


def suppliers():
    p = Prg()
    p.i = I(size=2)
    p.x = V(p.i)
    p.cost = V()
    p.price = T(_=(7.86, 8.89))
    p.add_price(p.cost, p.x[0], p.price)
    p.demand = sigma(p.x) == 2
    p.minimum = inf(p.cost + 8.375 * p.x[1])
    return p


def test_transport_equations_preserve_owners_and_solver_interface(transport):
    p = transport
    s = p.solve()
    assert isinstance(s, MPSolution)
    assert isinstance(s, SolverSolution)
    assert s is p.solution is p.solutions[0]
    assert p.n_formulations == 1
    assert s.program is p.formulation
    counts = [len(x.cons_by) for x in p.x]
    point = s.at(400, 300)
    r = point.region
    assert isinstance(r, CriticalRegion)
    assert "functions" not in vars(r)
    assert len(r.constraints) == len(r.E)
    assert all(isinstance(c, C) and c.leq for c in r.constraints)
    for c in r.constraints:
        assert sum(a * point.theta[i] for a, i in zip(c.F, c.Z)) + c.B >= -1e-8
    assert isinstance(r.functions[p.x[2]], F)
    assert r.functions[p.x[2]].rhs_thetas[0] is p.t
    row = r.equations[p.x[2]]
    assert row.eq and row.Z == [0] and row.F == [1]
    assert row.P == [2] and row.A == [1] and row.B == -350
    assert r.equations[p.x[0]].B == 350
    assert r.equations[p.x[1]].B == 0
    assert list(point.values.values()) == pytest.approx([350, 0, 50, 300])
    assert point.objective == pytest.approx(116950)
    theta = np.array([[400.0], [300.0]])
    assert s.evaluate_objective(theta) == pytest.approx(point.objective)
    np.testing.assert_allclose(s.evaluate(theta), r.A @ theta + r.b)
    assert [len(x.cons_by) for x in p.x] == counts
    assert p.n_constraints == 4 and p.n_thetas == 2
    assert not p.evaluation and not p.n_evaluation


def test_transport_boundary_and_gap(transport):
    s = transport.solve()
    boundary = s.at(350, 600)
    assert len(boundary.regions) == 3
    assert boundary.region is s.at(350, 600).region
    assert list(boundary.values.values()) == pytest.approx([350, 0, 0, 600])
    with pytest.raises(LookupError, match="covers"):
        s.at(400, 551)
    with pytest.raises(ValueError, match="outside"):
        s.at(-1, 40)
    with pytest.raises(ValueError, match="finite"):
        s.at(np.nan, 2)
    with pytest.raises(ValueError, match="finite"):
        s.at(4)
    assert s.evaluate(np.array([[400], [551]])) is None
    with pytest.raises(TypeError, match="No solution"):
        transport.eval(400, 551)
    assert not transport.evaluation


def test_map_geometry_export_and_index_validation(transport, tmp_path):
    s = transport.solve()
    plot = s.plot(points=[(400, 300)])
    assert len(plot.data) == 4
    assert plot.data[-1].coordinates == ((400, 300),)
    assert sorted(r.region_ids[0] for r in plot.data[:-1]) == [0, 1, 2]
    for series in plot.data[:-1]:
        for x, y in series.coordinates:
            assert x + y <= 950 + 1e-8
    view = plot.render()
    try:
        axis = view.axes[0]
        assert len({p.get_hatch() for p in axis.patches}) == 3
        assert axis.get_xlim() == pytest.approx((0, 1000))
        assert axis.get_ylim() == pytest.approx((0, 1000))
        assert len(axis.collections[-1].get_segments()) == 5
    finally:
        plt.close(view.figure)
    for suffix in ("pdf", "svg", "png"):
        assert plot.save(tmp_path / f"map.{suffix}").stat().st_size > 1000
    with pytest.raises(ValueError, match="without a variable"):
        s.plot(transport.x[0])
    with pytest.raises(ValueError, match="increasing"):
        s.plot(xlim=(1, 0))
    with pytest.raises(ValueError, match="Incompatible"):
        (s.plot() + plotting.line([1, 2])).render()
    assert not transport.evaluation


def test_clipping_preserves_lower_dimensional_contacts(transport):
    s = transport.solve()
    clipped = s.plot(xlim=(350, 700), ylim=(600, 900))
    assert len(clipped.data) == 1
    assert len(clipped.data[0].region_ids) == 3
    np.testing.assert_allclose(clipped.data[0].coordinates, [[350, 600]])
    assert not s.plot(xlim=(900, 1000), ylim=(900, 1000)).data
    plot = s.plot(xlim=(350, 700), ylim=(100, 300))
    assert sorted(len(r.x) for r in plot.data) == [2, 5]
    for description in (clipped, plot):
        view = description.render()
        plt.close(view.figure)


def test_supplier_ties_curves_and_history():
    p = suppliers()
    s = p.solve()
    point = s.at(8.375)
    assert len(point.regions) == 2
    assert point.objective == pytest.approx(16.75)
    assert s.at(8.374999)[p.x[0]] == pytest.approx(2)
    assert s.at(8.375001)[p.x[0]] == pytest.approx(0)
    assert p.cost[0] not in point.region.functions
    curve = s.plot(p.x[0])
    segments = curve.layers[0].series
    assert len(segments) == 2
    assert all(np.ptp(line.values) < 1e-9 for line in segments)
    assert sorted(curve.data[-1].values) == pytest.approx([0, 2])
    assert all(x == pytest.approx(8.375) for x in curve.data[-1].x)
    cost = s.plot(points=[8.375])
    assert cost.data[-1].values == pytest.approx([16.75])
    assert s.plot(p.cost[0]).layers[0].series
    with pytest.raises(ValueError, match="scalar variable"):
        s.plot(p.x)
    assert not p.evaluation
    p.maximum = sup(p.cost)
    second = p.solve()
    assert s.at(8.89).objective == pytest.approx(16.75)
    assert second.at(8.89).objective == pytest.approx(-17.78)
    assert s.plot(p.x[0]).data == curve.data
    assert p.eval(8.375001, n_sol=0)[p.x[0]] == 0
    assert p.n_evaluation == {0: 1}
    assert p.x[0].evaluation[0][(8.375001,)] == 0


def test_quadratic_account_and_constant_shift():
    p = Prg()
    p.x, p.cost = V(), V()
    p.price = T(_=(1, 3))
    p.add_price(p.cost, p.x, p.price)
    p.requirement = p.x >= p.price
    p.objective = inf(p.cost + 4)
    s = p.solve()
    point = s.at(1.234567)
    assert point[p.cost[0]] == pytest.approx(1.234567**2)
    assert point.objective == pytest.approx(1.234567**2 + 4)
    curve = s.plot().data[0]
    np.testing.assert_allclose(curve.values, np.square(curve.x) + 4)
    assert p.eval(1.234567)[p.cost[0]] == round(1.234567**2, 4)


@pytest.mark.parametrize("kind", ["itg", "bnr"])
def test_integer_mplp_is_not_relaxed(kind):
    p = Prg()
    p.x = V(**{kind: True})
    p.t = T(_=(0, 1))
    p.bound = p.x >= p.t
    p.objective = inf(p.x)
    with pytest.raises(ValueError, match="continuous decisions"):
        p.solve()
    assert p.n_formulations == p.n_solutions == 0


def test_notebook_output_is_local_and_explicit_sizes_are_temporary(
    monkeypatch,
):
    published = []
    monkeypatch.setattr("gana.plotting.plot.get_ipython", object)
    monkeypatch.setattr("gana.plotting.plot.display", published.append)
    other = plt.figure()
    try:
        line = plotting.line([1, 2], fig_size=(4, 3))
        assert not published
        line._ipython_display_()
        view = line.display(fig_size=(6, 2))
        view._ipython_display_()
        assert len(published) == 2
        assert published[-1] is view.figure
        assert tuple(published[0].get_size_inches()) == (4, 3)
        assert tuple(view.figure.get_size_inches()) == (6, 2)
        assert line.options["fig_size"] == (4, 3)
        assert plt.fignum_exists(other.number)
        assert not plt.fignum_exists(view.figure.number)
        assert not hasattr(line, "show")
        with pytest.raises(TypeError, match="one row"):
            plotting.grid([[line, line]])
    finally:
        plt.close(other)


def test_reordered_coordinates_and_domain_rows():
    p = Prg()
    p.i = I(size=2)
    p.t = T(p.i, _=[(1, 3), (4, 6)])
    p.x = V(p.i)
    p.lower = p.x >= p.t(p.i[::-1])
    p.total = inf(sigma(p.x) + 10)
    s = p.solve()
    point = s.at(1.5, 5.5)
    assert list(point.values.values()) == pytest.approx([5.5, 1.5])
    assert point.objective == pytest.approx(17)
    assert point.region.equations[p.x[0]].Z == [1]
    assert point.region.equations[p.x[1]].Z == [0]


def test_coupled_theta_domain():
    p = Prg()
    p.x = V()
    p.a, p.b = T(_=(1, 4)), T(_=(1, 4))
    p.bound = p.x >= p.a
    p.budget = p.a + p.b <= 5
    p.cost = inf(p.x)
    s = p.solve()
    assert s.at(2, 3).objective == pytest.approx(2)
    with pytest.raises(ValueError, match="outside"):
        s.at(3, 3)
    for region in s.plot().data:
        assert max(x + y for x, y in region.coordinates) <= 5 + 1e-8


def test_decision_overlay_uses_one_axis_and_preserves_individual_legends():
    p = suppliers()
    s = p.solve()
    first = s.plot(p.x[0])
    second = s.plot(p.x[1])
    figure = (first + second).render()
    try:
        assert len(figure.axes) == 1
        ax = figure.axes[0]
        assert len(ax.lines) == 4
        assert [entry.get_text() for entry in ax.legend_.texts] == [
            str(p.x[0]),
            str(p.x[1]),
        ]
        assert ax.get_ylabel() == "Values"
    finally:
        plt.close(figure.figure)
