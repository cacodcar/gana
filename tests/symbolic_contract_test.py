"""Public workflows for symbolic data, including process boundaries."""

import operator
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context

import pytest

from gana import I, P, Prg, T, V, inf, isolated, sigma, sup
from gana.sets.constraint import C
from gana.sets.function import F
from gana.symbolic.errors import SymbolicProgramError
from gana.syms import alpha, eta, theta


def _dispatch():
    """Price each delivery separately, then aggregate by plant and day."""
    p = Prg("dispatch")
    p.plant, p.hour = I("north", "south"), I(size=3)
    p.price = P(p.plant, p.hour, sym=True, ltx=r"\pi")
    p.delivery = V(p.plant, p.hour)
    p.demand = P(p.hour, _=[4, 6, 5])
    p.balance = sigma(p.delivery, over=p.plant) == p.demand
    p.capacity = p.delivery <= alpha
    p.capacity.categorize("Supply")
    p.charge = p.price * p.delivery
    p.by_plant = sigma(p.charge, over=p.hour)
    p.total = inf(sigma(p.by_plant) + eta)
    return p


def _abstract_tariff():
    """Only a selected coefficient in the objective carries a symbol."""
    prices = P(I(size=3), sym=True, ltx=r"\pi", name="tariff")
    p = Prg("tariff")
    p.units = V()
    p.min_order = p.units >= 2
    p.total = inf(prices[1] * p.units)
    return p


def test_aggregate_cost_by_plant():
    """Sum each plant over hours while retaining the free plant index."""
    p = _dispatch()
    assert len(p.charge) == 6
    assert len(p.by_plant) == 2
    assert len(p.capacity) == 6
    assert len(p.total.function) == 1
    assert p.total.latex().count(r"\sum") == 2
    assert p.total.latex().count(r"\pi") == 1
    assert r"\eta" in p.total.latex()
    assert p.by_plant[0].latex().count("north") == 2
    assert p.by_plant[1].latex().count("south") == 2
    with pytest.raises(ValueError, match="scalar"):
        inf(p.by_plant)


def test_categorical_display(monkeypatch):
    """Both display paths must preserve sums and named categories."""
    p = _dispatch()
    rendered = p.latex(category="Supply")
    assert r"\alpha" in rendered and p.capacity.latex() in rendered
    assert p.balance.latex() not in rendered
    shown = []
    monkeypatch.setattr("gana.sets.objective.display", shown.append)
    p.show(category="Supply")
    assert p.total.latex() in [item.data for item in shown]
    assert p.categories["Supply"][0] is p.capacity
    assert p.n_solutions == p.n_formulations == 0


def test_model_keeps_symbols_after_process_transfer():
    """A worker can return the model without dropping its solver guard."""
    with ProcessPoolExecutor(1, mp_context=get_context("spawn")) as pool:
        p = pool.submit(_dispatch).result()
    assert p.latex() == _dispatch().latex()
    assert list(p.price) == [None] * 6
    assert p.is_symbolic
    with pytest.raises(SymbolicProgramError) as error:
        p.opt()
    message = str(error.value)
    assert "alpha" in message and "eta" in message
    assert ".show()" in message and ".latex()" in message


@pytest.mark.parametrize(
    ("solve", "runner", "factory"),
    [
        (isolated.solve_highs, "_run", _abstract_tariff),
        (isolated.solve_gurobi, "_run_gurobi", _dispatch),
    ],
)
def test_isolated_build_fails_before_solver(
    tmp_path, monkeypatch, solve, runner, factory
):
    """A worker's exception must reach the parent without writing results."""
    monkeypatch.chdir(tmp_path)
    destination = tmp_path / "existing.json"
    destination.write_bytes(b"prior result")

    def unexpected_solver(*_args):
        pytest.fail("The solver worker must never start")

    monkeypatch.setattr(isolated, runner, unexpected_solver)
    with pytest.raises(SymbolicProgramError):
        solve(factory, destination)
    assert destination.read_bytes() == b"prior result"
    assert list(tmp_path.iterdir()) == [destination]


@pytest.mark.parametrize("bound", ["lb", "ub"])
def test_bound_attempt_keeps_solved_model_intact(tmp_path, monkeypatch, bound):
    """Neither a symbolic argument nor a symbolic model may change history."""
    monkeypatch.chdir(tmp_path)
    p = Prg("orders")
    p.units = V()
    p.demand = p.units >= 3
    p.total = inf(2 * p.units)
    p.opt()
    p.export_solution("prior.json")
    original = p.solution
    files = {path: path.read_bytes() for path in tmp_path.iterdir()}
    with pytest.raises(SymbolicProgramError):
        getattr(p, bound)(theta * p.units)
    assert not p.is_symbolic
    assert p.C == [2]
    p.surcharge = P(sym=True, ltx=r"\tau")
    with pytest.raises(SymbolicProgramError):
        getattr(p, bound)(p.units)
    with pytest.raises(SymbolicProgramError):
        p.import_solution("prior.json")
    with pytest.raises(SymbolicProgramError):
        p.export_solution("new.json")
    assert p.active_objective is p.total
    assert p.n_objectives == p.n_formulations == p.n_solutions == 1
    assert p.solution is original
    assert {path: path.read_bytes() for path in tmp_path.iterdir()} == files


def test_assigned_and_unassigned_price_selection():
    """Discounts retain the source hour order even after reversing it."""
    p = Prg()
    p.hour = I("am", "noon", "pm")
    p.price = P(p.hour, sym=True, ltx=r"\pi")
    p.weight = P(p.hour, _=[1, 0.5, 2])
    p.discount = P(p.hour, sym=True, ltx=r"\delta")
    weighted = p.price * p.weight
    assert list(weighted) == [None] * 3
    selected = weighted(p.hour[::-1])
    assert list(selected) == [None] * 3
    assert tuple(selected.map) == tuple(reversed(tuple(p.price.map)))
    assert list(weighted - p.discount) == [None] * 3
    assert isinstance(selected[0], P)
    with pytest.raises(TypeError):
        float(selected[0])
    assert r"\pi" in selected[0].latex()
    with pytest.raises(TypeError):
        float(p.discount[0])
    with pytest.raises(ValueError):
        P(p.hour, _=[1, 2], sym=True)
    with pytest.raises(ValueError):
        p.price.instantiate(_=[1, 2])
    p.price.instantiate(_=[2, 4, 8])
    numeric = p.price * p.weight
    assert list(numeric) == [2, 2, 16]
    assert list(numeric(p.hour[::-1])) == [16, 2, 2]
    assert float(numeric(p.hour[::-1])[0]) == 16


@pytest.mark.parametrize(
    "quotient", [operator.truediv, operator.floordiv, operator.mod]
)
def test_known_zero_divisor_in_indexed_price(quotient):
    """A missing numerator cannot hide a known invalid divisor."""
    price = P(_=[4, 0], ltx=r"\pi")
    with pytest.raises(ZeroDivisionError):
        quotient(theta, price)
    with pytest.raises(ZeroDivisionError):
        quotient(0, price)


def test_aliased_symbols_keep_dictionary_identity():
    """Binding a prototype cannot rename a shared, already hashed symbol."""
    tags = {theta: "conversion factor", eta: "charge"}
    first, second = Prg(), Prg()
    first.factor = theta
    second.ratio = theta
    assert first.factor.name == "factor" and second.ratio.name == "ratio"
    assert theta.name == "theta" and tags[theta] == "conversion factor"
    assert len(tags) == 2
    with pytest.raises(TypeError):
        operator.eq(first.factor, second.ratio)
    assigned = first.factor.instantiate(_=2)
    assert (P(_=2) == assigned) is True
    assert (assigned == P(_=3)) is False


def test_scalar_profit_and_parametric_capacity():
    """A T may enter a constraint while the objective stays affine in V."""
    p = Prg()
    p.units = V()
    p.capacity = T(_=(1, 4))
    p.limit = p.units <= alpha * p.capacity
    p.profit = sup(theta * (p.units + 2) - eta)
    assert isinstance(p.limit, C) and isinstance(p.limit.function, F)
    assert r"\alpha" in p.limit.latex()
    assert p.capacity.ltx in p.limit.latex()
    assert p.limit.function.rhs_thetas[0] is p.capacity
    assert p.profit.latex().startswith("max ")
    assert r"\theta(" in p.profit.latex()
    assert r"-(\theta(" in p.profit.function.latex()
    assert r"-\eta" in p.profit.latex()
    assert r"-\eta)" in p.profit.function.latex()
    with pytest.raises(ValueError, match="Theta"):
        inf(theta * p.capacity)
    with pytest.raises((TypeError, ValueError, NotImplementedError)):
        operator.mul(theta * p.units, p.units)
    with pytest.raises(SymbolicProgramError):
        p.solve()


def test_scaled_inequality_is_a_new_relation():
    """Keep the factor on the entire residual without assuming a sign."""
    p = Prg()
    p.x, p.y = V(), V()
    p.limit = theta * (p.x <= p.y)
    assert r"\theta(" in p.limit.latex()
    assert p.limit.latex().endswith(r") \leq 0")
    assert p.is_symbolic


def test_nested_precedence_survives_registration():
    """Parameter aliases must preserve the expression, including grouping."""
    p = Prg()
    p.factor = (theta - (eta + alpha)) ** 2 / (alpha * alpha)
    assert p.factor.latex() == (
        r"\frac{(\theta-(\eta+\alpha))^{2}}{\alpha\alpha}"
    )
    p.units = V()
    p.total = inf(p.factor * p.units)
    assert p.factor.latex() in p.total.latex()
