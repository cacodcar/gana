"""Equivalence, ownership, recovery and solver checks for model reduction."""

from copy import deepcopy
from itertools import product
from math import inf as infinity
from math import nextafter

import pytest

from gana import I, P, Prg, T, V, inf, sigma, sup


def test_source_history_is_not_copied(tmp_path, monkeypatch):
    """The parent may already own a live, noncopyable solver."""
    monkeypatch.chdir(tmp_path)
    m = Prg("source")
    m.x = V()
    m.p = P(_=3, mutable=True)
    m.low = m.x >= m.p
    m.cost = inf(m.x + 2)
    m.opt()
    solution, solver = m.solution, m.formulation
    r = m.crumple()
    assert r is m.formulations[1] is m.formulation
    assert r.name == "source_crumpled"
    assert r.x is not m.x and r.x[0] is not m.x[0]
    assert not r.optimized and not r.x[0].X
    assert not r.formulations and not r.solutions
    assert not (tmp_path / "source_crumpled.mps").exists()
    r.p._[0] = 99
    assert m.p._[0] == 3
    r.opt()
    assert r.obj() == m.obj() == 5
    assert m.solution is solution and m.formulations[0] is solver
    assert m.n_solutions == 1 and m.n_constraints == 1
    again = m.crumple()
    assert m.n_formulations == 3 and again is not r


def test_transactional_failure():
    m = Prg()
    m.x = V()
    invalid = float("nan")
    with pytest.raises(ValueError, match="finite"):
        m.invalid = m.x <= invalid
    assert m.n_constraints == 0
    # A later row edit must still fail inside the reduction itself.
    m.invalid = m.x <= 1
    m.invalid[0].function.B = invalid
    with pytest.raises(ValueError, match="Nonfinite"):
        m.crumple()
    assert not m.formulations and m.n_formulations == 0


def test_partial_indexed_rows_and_membership():
    m = Prg()
    m.i = I("north", "west", "south")
    m.x, m.y = V(m.i), V()
    m.first = m.x + m.y <= [1, 2, 3]
    m.second = 2 * (m.y + m.x) <= [4, 2, 10]
    m.first.categorize("capacity")
    r = m.crumple()
    assert r.n_constraints == len(r.cons()) == 3
    assert r.B == [1, 3, 2]
    assert r.A == [[1, 0, 0, 1], [0, 0, 1, 1], [0, 2, 0, 2]]
    assert r.A_sparse.toarray().tolist() == r.A
    assert r.first[1].index == ((r.south,),)
    assert r.first[1].category == "capacity"
    assert r.x[1].cons_by[0] is r.second[0]
    assert r.first[0].cons_by_pos[r.x[0]] == 0
    assert r.crumple_report.row(1) == ("first", (r.west,), "parallel", 4)
    assert r.crumple_report.counts == {"parallel": 3, "retained": 3}
    assert len(m.first) == len(m.second) == 3
    assert m.x[1] is not r.x[1]
    with pytest.raises(IndexError):
        r.crumple_report.row(6)


def test_bound_only_columns_and_unused_freedom(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    m = Prg()
    m.x, m.y = V(nn=False), V(nn=False, itg=True)
    m.z = V(bnr=True)
    m.unused = V(nn=False)
    m.lower = m.x >= -5
    m.upper = m.y <= -1.25
    m.a = 2 * m.x >= -12
    m.b = -m.z <= 0
    m.c = m.z <= 1
    m.cancel = m.y - m.y <= 0
    m.cost = inf(m.x - m.y + m.z)
    r = m.crumple()
    assert r.n_constraints == 0 and r.n_variables == 4
    assert list(r.effective_bounds.lower) == [-5, -infinity, 0, -infinity]
    assert list(r.effective_bounds.upper) == [infinity, -2, 1, infinity]
    r.opt()
    assert r.obj() == -3
    assert r.X[0][:3] == [-5, -2, 0]
    assert r.formulation.getNumCol() == 4
    assert r.crumple_report.restore([-5, -2, 1, 8]) == [-5, -2, 1, 8]
    r.export_solution("result.json")
    q = m.crumple()
    q.import_solution("result.json")
    assert q.X == r.X
    q.effective_bounds.lower[0] = -4
    with pytest.raises(ValueError, match="fingerprint"):
        q.import_solution("result.json")
    with pytest.raises(ValueError, match="changed"):
        q.crumple_report.recover(q)


def test_reversible_substitution_and_constant(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    m = Prg()
    m.x, m.y, m.z = V(), V(nn=False), V(nn=False)
    m.link = m.y == 2 * m.x + 5
    m.extra = m.z == m.y - 1
    m.cost = inf(2 * m.z - m.x + 2)
    r = m.crumple()
    assert r.n_variables == 1 and r.n_constraints == 0
    assert r.C == [3] and r.active_objective.constant == 10
    assert r.crumple_report.restore([7]) == [7, 19, 18]
    assert r.crumple_report.restore([0]) == [0, 5, 4]
    with pytest.raises(ValueError, match="one value"):
        r.crumple_report.restore([])
    with pytest.raises(ValueError, match="Solve"):
        r.crumple_report.recover(r)
    with pytest.raises(ValueError, match="matching"):
        r.crumple_report.recover(m, [0])
    q = deepcopy(r).crumple()
    q.opt()
    restored = q.crumple_report.recover(q)
    assert [next(iter(v.values())) for v in restored.values()] == [0, 5, 4]
    assert q.obj() == 10 and not r.solutions and not m.solutions


def test_fixed_integer_partial_family_and_reconstruction(
    tmp_path, monkeypatch
):
    monkeypatch.chdir(tmp_path)
    m = Prg()
    m.i = I("east", "west", "south")
    m.x = V(m.i, itg=True)
    m.fixed = m.x(m.west) == 2
    m.cap = m.x <= 4
    m.cost = sup(sigma(m.x))
    r = m.crumple()
    assert r.n_variables == 2
    assert list(r.x.map) == [(r.east,), (r.south,)]
    assert r.crumple_report.restore([1, 3]) == [1, 2, 3]
    r.opt()
    assert r.crumple_report.recover(r)["x"][(r.west,)] == 2
    assert r.obj() == 10


@pytest.mark.parametrize("kind", ["bounds", "empty", "integer", "equality"])
def test_infeasibility_survives(kind, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    m = Prg()
    m.x = V(nn=False, itg=kind == "integer")
    if kind == "bounds":
        m.lo = m.x >= 4
        m.hi = m.x <= 2
    elif kind == "integer":
        m.bad = 2 * m.x == 1
    elif kind == "equality":
        m.lo = m.x == 2
        m.hi = m.x == 3
    else:
        m.bad = m.x - m.x == 1
    r = m.crumple()
    assert r.n_constraints >= 1
    r.opt()
    assert not r.solutions


def test_large_integer_and_near_parallel_are_distinct():
    m = Prg()
    m.x, m.y = V(nn=False), V(nn=False)
    m.a = m.x + m.y <= 1
    m.b = m.x + nextafter(1.0, 2.0) * m.y <= 1
    r = m.crumple()
    assert r.n_constraints == 2
    assert r.A == m.A
    m = Prg()
    m.x = V(nn=False)
    m.a = 3 * m.x <= 1
    assert m.crumple().n_constraints == 1


def test_nontrivial_implication_and_dependent_equalities():
    m = Prg()
    m.x, m.y, m.z = V(), V(nn=False), V()
    m.a = m.x + m.z <= 1
    m.b = m.y - m.z <= 2
    m.c = m.x + m.y <= 3
    r = m.crumple()
    assert r.crumple_report.counts["lp_implied"] == 1
    assert r.crumple_report.row(2)[3] == ((0, 1), (1, 1))
    assert r.B == [1, 2]
    m = Prg()
    m.x, m.y, m.z = V(), V(), V()
    m.a = m.x + m.y == 3
    m.b = m.x + m.z == 4
    m.c = m.y - m.z == -1
    m.d = -(m.y - m.z) == 1
    r = m.crumple()
    assert r.crumple_report.counts["dependent"] == 1
    assert r.crumple_report.counts["parallel"] == 1


def test_integer_parity_is_not_relaxed():
    m = Prg()
    m.x, m.y = V(itg=True), V(itg=True)
    m.link = 2 * m.x == 3 * m.y
    m.x_cap = m.x <= 6
    m.y_cap = m.y <= 4
    r = m.crumple()
    assert r.n_variables == 2
    feasible = {
        (x, y)
        for x, y in product(range(7), range(5))
        if r.A[0][0] * x + r.A[0][1] * y == r.B[0]
    }
    assert feasible == {(0, 0), (3, 2), (6, 4)}


def test_parametric_equivalence_and_independent_theta():
    m = Prg()
    m.x = V()
    m.t = T(_=(-2, 4))
    m.one = m.x <= m.t
    m.two = 2 * (m.x - m.t) <= 0
    m.three = m.x + m.t <= 0
    r = m.crumple()
    assert r.A == [[1], [1]]
    assert r.F == [[1], [-1]]
    assert r.CrB == m.CrB
    assert r.t[0] is not m.t[0]
    assert r.one[0].Z == [0]
    assert r.one[0].F == [1]
    for t, x in product(range(-2, 5), range(5)):
        actual = all(
            a[0] * x <= b + f[0] * t for a, b, f in zip(r.A, r.B, r.F)
        )
        assert actual == (x <= t and x <= -t)


def test_price_accounts_stay_in_projection():
    m = Prg()
    m.i = I(size=2)
    m.x, m.cost = V(m.i), V()
    m.price = T(_=(1, 4))
    m.add_price(m.cost, m.x[0], m.price)
    m.demand = sigma(m.x) == 2
    m.minimum = inf(m.cost + 2 * m.x[1])
    r = m.crumple()
    assert r.unit_prices == m.unit_prices
    assert r.unit_prices is not m.unit_prices
    assert r.crumple_report.skipped == ["Protected price projection"]
    assert r.ppopt().H.tolist() == [[1], [0]]
    assert m.n_formulations == 1


def test_large_packed_bounds_without_scalar_rows():
    m = Prg()
    m.i = I(size=10000)
    m.x, m.y = V(m.i), V(m.i)
    m.cap = m.x <= 3
    m.balance = m.x + m.y <= 7
    r = m.crumple()
    assert r.n_constraints == 10000
    assert not r.x._symbol_storage.states
    assert not m.x._symbol_storage.states
    assert r.balance.function._native_batch is m.balance.function._native_batch
    assert r.balance[9999].P == [9999, 19999]
    assert r.effective_bounds.upper[1] == 3
    assert r.crumple_report.skipped


def test_independent_transformed_intervals_are_not_merged():
    m = Prg()
    m.x = V()
    m.t = T(_=(-2, 4))
    m.one = m.x <= m.t
    m.two = 2 * m.x <= m.t.scaled_bounds(2)
    m.three = m.x <= m.t.negated_bounds()
    r = m.crumple()
    assert r.n_thetas == m.n_thetas == 3
    assert r.A == m.A and r.F == m.F and r.CrB == m.CrB


def test_member_edits_and_stale_recovery(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    m = Prg()
    m.x, m.y = V(), V()
    m.u = m.x + m.y <= 10
    m.cost = sup(m.x)
    m.u._materialize()
    r = m.crumple()
    assert r.u[0].matrix == {0: 1, 1: 1}
    r.u[0].function.A[0] = 5
    assert r.u[0].matrix == {0: 5, 1: 1}
    r.opt()
    assert r.obj() == 2
    with pytest.raises(ValueError, match="changed"):
        r.recover()
    assert m.u[0].matrix == {0: 1, 1: 1}
    with pytest.raises(ValueError, match="crumpled"):
        m.recover()


def test_bound_transfer_with_offset_and_signed_columns():
    m = Prg()
    m.x, m.y = V(), V(nn=False)
    m.balance = m.y == 2 * m.x + 3
    m.limit = m.y <= 11
    m.cost = inf(m.y + 1)
    r = m.crumple()
    assert r.n_variables == 1
    assert r.A_with_NN == [[-1.0], [1.0]]
    assert r.B_with_NN == [0, 4]
    assert r.crumple_report.restore([4]) == [4, 11]
    assert r.C == [2] and r.active_objective.constant == 4


def test_joint_implication_preserves_parameter_domain():
    m = Prg()
    m.t = T(_=(-2, 3))
    m.x = V()
    m.link = m.x <= m.t
    m.cap = m.x <= 3
    r = m.crumple()
    assert r.n_constraints == 1
    assert r.crumple_report.row(1)[2] == "lp_implied"
    assert r.F == [[1]]
    assert r.CrB == [3, 2]
    assert r.crumple_report.nonzeros_before == 3
    assert r.crumple_report.nonzeros_after == 2
    assert list(r.recover([2])["x"].values()) == [2]


def test_large_integer_coefficients_survive_packing():
    m = Prg()
    m.x, m.y = V(nn=False), V(nn=False)
    a = 2**53
    # P literals already convert to floats before expression construction.
    # Explicit row edits can still hold distinct integers beyond that range.
    m.one = m.x + m.y <= 1
    m.two = m.x + m.y <= 1
    m.one[0].function.A[0] = a
    m.two[0].function.A[0] = a + 1
    assert m.A == [[a, 1], [a + 1, 1]]
    r = m.crumple()
    assert r.A == [[a, 1], [a + 1, 1]]
    assert r.crumple_report.unresolved


def test_all_discrete_assignments_and_costs_are_preserved():
    m = Prg()
    m.x, m.y, m.z = V(itg=True), V(bnr=True), V(itg=True)
    m.cap = m.x <= 4
    m.link = m.z == 2 * m.x + m.y
    m.budget = m.z + m.y <= 7
    m.duplicate = m.y + m.z <= 7
    m.cost = inf(3 * m.x - 2 * m.z + 8)
    expected = {
        (x, y, z): 3 * x - 2 * z + 8
        for x, y, z in product(range(5), range(2), range(10))
        if z == 2 * x + y and z + y <= 7
    }
    r = m.crumple()
    bounds = r.effective_bounds
    domains = [
        range(int(a), int(b) + 1) for a, b in zip(bounds.lower, bounds.upper)
    ]
    actual = {}
    for point in product(*domains):
        if all(
            sum(a * x for a, x in zip(row, point)) <= rhs
            for row, rhs in zip(r.A, r.B)
        ):
            key = tuple(r.crumple_report.restore(point))
            assert key not in actual
            actual[key] = (
                sum(c * x for c, x in zip(r.C, point))
                + r.active_objective.constant
            )
    assert actual == expected
