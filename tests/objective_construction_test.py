"""Scalar costs retain occurrence order, unused columns and live edits."""

from copy import deepcopy

import pytest

from gana import I, P, Prg, V, inf, sigma, sup
from gana._native import AffineRows


def dispatch():
    """The idle column has no cost. Only the first hour has a lag boundary."""
    p = Prg()
    p.hour = I(size=4)
    p.stock = V(p.hour)
    p.idle = V()
    p.price = P(p.hour, _=[2, 5, 3, 7])
    p.fix = p.stock == [1, 2, 3, 4]
    return p


@pytest.mark.parametrize("compose, sign", [(inf, 1), (sup, -1)])
def test_shifted_cost_uses_output_prices_and_signed_offset(compose, sign):
    p = dispatch()
    prior = p.stock(p.hour - 1)
    p.bill = compose(sigma(p.price * prior - 3 * p.stock + 2) - 1)
    # Each stock contributes to the next hour at that hour's price.
    expected = [sign * value for value in (2, 0, 4, -3, 0)]
    assert p.C == expected
    assert p.bill.constant == 7 * sign
    assert list(p.bill.matrix.items()) == list(enumerate(expected[:4]))
    assert p.bill._native_batch.objective_vector(5) == expected
    assert "C" not in vars(p.bill)
    assert not p.stock._symbol_storage.states
    snapshot = p._native_export()
    assert snapshot.objective == dict(enumerate(expected[:4]))
    assert snapshot.constant == 7 * sign
    assert list(snapshot.selected) == list(range(4))
    p.opt()
    assert p.obj() == 9


def test_public_cost_edits_and_history_survive_reuse(tmp_path, monkeypatch):
    """Occurrence edits affect future solves without changing old results."""
    monkeypatch.chdir(tmp_path)
    p = dispatch()
    p.bill = sup(sigma(3 * p.stock - p.stock) + 5)
    with p.reuse(solver=True):
        p.opt()
        old = p._native_export()
        with pytest.raises(TypeError):
            p.bill.C[0] = -4
        with pytest.raises(TypeError):
            p.bill.constant = -7
        p.bill = sup(sigma(3 * p.stock - p.stock) + p.stock[0] + 7)
        assert p.C == [-3, -2, -2, -2, 0]
        p.opt()
        p.opt(mps=True)
    assert old.constant == -5 and old.objective[0] == -2
    assert [p.obj(n_sol=i) for i in range(3)] == [25, 28, 28]
    assert deepcopy(p.bill).matrix == p.bill.matrix


def test_direct_vector_does_not_require_a_sparse_python_map(monkeypatch):
    p = dispatch()
    p.goal = inf(sigma(p.stock(p.hour[::-1])) + 3)

    def forbid_map(_objective):
        pytest.fail("An unedited dense read reconstructed a sparse map")

    monkeypatch.setattr(type(p.goal), "matrix", property(forbid_map))
    values = p.C
    values[0] = 99
    assert p.C == [1, 1, 1, 1, 0]
    assert "C" not in vars(p.goal)


def test_repeated_columns_retain_encounter_order_and_number_kinds():
    """The first repeated column cancels only under ordered addition."""
    ids = [(0, i, j) for i, j in enumerate([3, 1, 3, 3, 2, 1])]
    batch = AffineRows([(ids, [1e20, 9, 1, -1e20, 2**65, -9], 2**70)])
    costs = batch.objective_matrix()
    assert list(costs.items()) == [(3, 0.0), (1, 0), (2, 2**65)]
    assert type(costs[3]) is float and type(costs[1]) is int
    assert batch.objective_vector(5) == [0, 0, 2**65, 0.0, 0]
    assert batch.offset(0) == 2**70
    with pytest.raises(IndexError):
        batch.objective_vector(3)


@pytest.mark.parametrize("compose, sign", [(inf, 1), (sup, -1)])
def test_scalar_and_vector_feasibility_objectives(compose, sign):
    p = dispatch()
    p.flat = compose(-17)
    assert p.flat.matrix == {}
    assert p.flat.constant == -17 * sign
    assert p.C == [0] * 5
    p.opt()
    assert p.obj() == -17
    p.free = compose(p.price)
    assert p.C == [0] * 5
    assert p.free.constant == 0
    p.opt()
    assert list(p.obj()) == [2, 5, 3, 7]
    assert p.obj(n_sol=0) == -17
