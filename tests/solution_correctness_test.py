"""Check the numerical declaration that a solver actually receives."""

from unittest.mock import patch

import pytest
from highspy import Highs, HighsStatus

from gana import I, Prg, T, V, inf, sup
from gana.backends.native.constraints import numerical_model
from gana.block import program
from gana.storage.symbols import SymbolStorage

from .exact_inputs import integer
from .objective_copy_test import roundtrip


@pytest.mark.parametrize("power", [126, 127, 160, 290])
@pytest.mark.parametrize("offset", [-7, 5])
def test_maximum_preserves_exact_cancellation(power, offset, tmp_path):
    p = Prg()
    p.x = V()
    p.limit = p.x <= 1
    n = 1 << power
    expression = integer(n + 1) * p.x - integer(n) * p.x + offset
    p.goal = sup(expression)
    assert expression.eval(1) == offset + 1
    assert p.C == [-1] and p.goal.constant == -offset
    p.opt()
    assert p.X[0] == [1] and p.obj() == offset + 1
    path = tmp_path / "point.json"
    p.export_solution(path)
    p.import_solution(path)
    assert p.X[1] == [1] and p.obj() == offset + 1
    stem = tmp_path / "model"
    p.mps(str(stem))
    model = Highs()
    model.setOptionValue("output_flag", False)
    assert model.readModel(str(stem.with_suffix(".mps"))) != HighsStatus.kError
    assert list(model.getLp().col_cost_) == [-1]
    model.run()
    assert model.getObjectiveValue() == -(offset + 1)
    p.next = inf(p.x)
    p.opt()
    assert p.obj(n_sol=0) == offset + 1 and p.obj(n_sol=2) == 0


def priced():
    p = Prg(history_limit=1)
    p.x, p.first, p.second = V(), V(), V()
    p.price = T(_=(1, 4))
    p.add_price(p.first, p.x, p.price)
    p.need = p.x >= 2
    p.goal = inf(p.first + p.second + 5)
    return p


@pytest.mark.parametrize("boundary", ["solve_policy", "MPSolution"])
def test_new_price_cannot_evict_saved_policy(monkeypatch, boundary):
    p = priced()
    saved = p.solve()
    original = getattr(program, boundary)

    def edit(*args, **kwargs):
        result = original(*args, **kwargs)
        p.add_price(p.second, p.x, p.price, multiplier=2)
        return result

    with monkeypatch.context() as guard:
        guard.setattr(program, boundary, edit)
        with pytest.raises(ValueError, match="changed during solve"):
            p.solve()
    assert list(p.solutions) == [0] and p.solutions[0] is saved
    assert saved.at(2).objective == 9
    assert p.solve().at(2).objective == 17
    assert list(p.solutions) == [1] and saved.at(2).objective == 9


@pytest.mark.parametrize("restore", ["deepcopy", "pickle"])
def test_price_conflict_does_not_partially_register_a_batch(restore):
    p = Prg()
    p.i = I(size=3)
    p.x, p.b = V(p.i), V(p.i)
    p.t = T(p.i, _=[(1, 4)] * 3)
    p.add_price(p.b[2], p.x[2], p.t[2], multiplier=2)
    q = roundtrip(p, restore)
    model = numerical_model(q)
    generation = model.generation
    with pytest.raises(ValueError, match="different unit price"):
        q.add_price(q.b, q.x, q.t)
    assert len(q.unit_prices) == 1 and model.generation == generation
    q.add_price(q.b[2], q.x[2], q.t[2], multiplier=2)
    assert model.generation == generation
    q.add_price(q.b, q.x, q.t, multiplier=2)
    assert model.generation == generation + 1
    assert len(p.unit_prices) == 1 and len(q.unit_prices) == 3


@pytest.mark.parametrize("shared", [True, False])
def test_price_registration_uses_registered_columns(shared):
    p = Prg()
    p.i = I(size=3)
    p.x, p.b = V(p.i), V(p.i)
    p.t = T(_=(1, 4)) if shared else T(p.i, _=[(1, 4)] * 3)
    chosen = p.x(p.i[::-1])
    with patch.object(
        SymbolStorage, "member", side_effect=AssertionError("scalar lookup")
    ):
        p.add_price(p.b, chosen, p.t, multiplier=2)
    assert [
        (n, t.quantity, t.theta, t.scale) for n, t in p.unit_prices.items()
    ] == [(3 + j, 2 - j, 0 if shared else j, 2) for j in range(3)]
