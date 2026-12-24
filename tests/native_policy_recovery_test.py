"""Independent checks for policy recovery, declared domains and wide edits."""

from types import SimpleNamespace

import numpy as np
import pytest
from ppopt.solution import Solution as SolverSolution

from gana import Prg, T, V, _native, inf
from gana.block import multiparametric, priced
from tests.compatibility_inputs import materialized
from tests.exact_inputs import integer


def trace(monkeypatch, *names):
    """Require positive native coverage and restrict NumPy to conversions."""
    calls = []

    def record(name, function):
        def observed(*args):
            calls.append(name)
            return function(*args)

        return observed

    for name in names:
        owner, _, method = name.rpartition(".")
        target = getattr(_native, owner) if owner else _native
        monkeypatch.setattr(
            target, method, record(name, getattr(target, method))
        )
    arrays = SimpleNamespace(array=np.array, asarray=np.asarray)
    monkeypatch.setattr(priced, "np", arrays)
    monkeypatch.setattr(multiparametric, "np", arrays)
    monkeypatch.setattr(
        "gana.block.program.solve_mpqp",
        lambda program, _algorithm: SolverSolution(program, []),
    )
    return calls


def test_policy_domain_and_recovery_after_source_edits(monkeypatch):
    """Physical constraints restrict feasibility inside the theta domain."""
    model = Prg()
    model.x = V()
    model.t = T(_=(0, 2))
    model.balance = model.x == model.t
    model.cap = model.x <= 1
    model.domain = model.t + model.t <= 3
    model.cost = inf(2 * model.x + 3)
    formula = 2 * model.t + 3
    names = ("equality_candidate", "policy_domain", "finite_point")
    calls = trace(monkeypatch, *names)
    saved = model.solve()
    model.next_cost = inf(7 * model.x)
    model.cap |= 4 * model.x <= 1
    assert formula.eval(mp_values=3) == 9
    assert saved.at(1).objective == pytest.approx(5)
    assert saved.at(0.5)[model.x[0]] == pytest.approx(0.5)
    with pytest.raises(LookupError, match="covers"):
        saved.at(1.25)
    for bad in (1.75, 3):
        with pytest.raises(ValueError, match="outside"):
            saved.at(bad)
    assert set(calls) == set(names)


@pytest.mark.parametrize("mixed", [True, False])
def test_fixed_policy_matches_point_solve_after_an_edit(mixed):
    """A restored fixed coordinate is part of the saved domain."""
    model = Prg()
    model.x = V()
    model.fixed = T(_=(1, 1))
    values = [1]
    demand = model.fixed
    if mixed:
        model.free = T(_=(0, 2))
        demand = demand + model.free
        values.append(1.25)
    model.minimum = model.x >= demand
    model.cost = inf(2 * model.x + 3)
    saved = model.solve()
    model.minimum |= 2 * model.x >= demand
    point = saved.at(*values)
    direct = saved.program.solve_theta(np.array(values)[:, None])
    assert point[model.x[0]] == pytest.approx(direct.sol[0])
    assert point.objective == pytest.approx(7.5 if mixed else 5)
    with pytest.raises(ValueError, match="outside"):
        saved.at(1.5, *values[1:])


def test_replayed_nested_accounts_use_native_lift_and_projection(monkeypatch):
    """An early outer aggregate refers to a later intermediate equation."""
    model = Prg()
    model.x, model.bill, model.net, model.total = V(), V(), V(), V()
    model.t = T(_=(1, 4))
    model.add_price(model.bill, model.x, model.t)
    model.outside = model.total == model.net + model.bill
    model.inside = model.net == model.bill + model.x
    model.demand = model.x == 2
    model.goal = inf(model.total + 5)
    model.overwrite = True
    model.demand = materialized(model.demand)
    names = (
        "Formulation.project",
        "price_parts",
        "price_products",
        "price_objective",
        "equality_candidate",
    )
    calls = trace(monkeypatch, *names)
    saved = model.solve()
    point = saved.at(3)
    assert [point[v] for v in model.variables] == pytest.approx([2, 6, 8, 14])
    assert point.objective == pytest.approx(19)
    projection = saved.projection
    physical, products = projection.split(np.array([[0, 0, 0, 1]]))
    assert physical.tolist() == [[1]]
    assert projection.products(products[0]) == {(0, 0): 2}
    assert projection.objective_matrix(products[0], 1).tolist() == [[2]]
    assert set(calls) == set(names)


def test_wide_structural_rows_are_grouped_before_conversion(monkeypatch):
    """Keep a one-unit difference even above the i128 range."""
    model = Prg()
    model.x, model.y = V(), V()
    model.t = T(_=(0, 1))
    model.row = model.x + model.x + model.y == model.t
    model.goal = inf(model.x)
    model.row.function._materialize()
    large = 2**160
    model.overwrite = True
    model.row = (
        integer(large + 1) * model.x
        - integer(large) * model.x
        + integer(large + 7) * model.y
        == model.t
    )
    monkeypatch.setattr("gana.block.program.MPLP_Program", SimpleNamespace)
    calls = trace(monkeypatch, "plain_rows")
    data = model.ppopt()
    assert data.A.tolist() == [[1, large + 7], [-1, 0], [0, -1]]
    assert data.F.tolist() == [[1], [0], [0]]
    assert calls == ["plain_rows"]


def test_scaled_basis_and_witness_are_checked_independently():
    """A nearly feasible optimizer proposal cannot extend a singleton."""
    system = priced._EqualityRows(
        A=np.array([[1], [1]]),
        b=np.array([[0], [1]]),
        F=np.array([[1], [0]]),
        equalities=[0, 1],
        domain=(np.array([[1], [-1]]), np.array([2, 0])),
    )
    proposal = SimpleNamespace(sol=np.array([1 + 1e-12]))
    scaled = SimpleNamespace(
        A=np.array([[0.25]]),
        b=np.array([[0]]),
        F=np.array([[0.25]]),
        equality_indices=[0],
        H=np.array([[1]]),
        c=np.array([[2]]),
        solver=SimpleNamespace(solve_lp=lambda *_args: proposal),
    )
    assert system.region(scaled) is None
    proposal.sol[:] = 1
    recovered = system.region(scaled)
    assert recovered is not None
    assert recovered.C.tolist() == [[-4]]
    assert recovered.d.tolist() == [[-8]]
    np.testing.assert_array_equal(recovered.E.ravel(), [1, -1, 1, -1])
    np.testing.assert_array_equal(recovered.f.ravel(), [2, 0, 1, -1])
