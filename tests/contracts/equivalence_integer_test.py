"""Compare edited binary problems with exact enumeration of the original keys."""

from itertools import product

import pytest
from highspy import HighsModelStatus
from hypothesis import strategies as st

from gana import I, P, Prg, V, sigma, sup

from .cases import cases, workspace


def check_point(prices, weights, capacity, point, objective):
    """The reference uses integer arithmetic and admits every tied optimum."""
    keys = tuple(prices)

    def total(data, values):
        return sum(data[k] * x for k, x in zip(keys, values, strict=True))

    assert all(x in (0, 1) for x in point), "domain"
    assert total(weights, point) <= capacity, "capacity"
    assert total(prices, point) == objective, "objective"
    assert objective == max(
        total(prices, bits)
        for bits in product((0, 1), repeat=len(keys))
        if total(weights, bits) <= capacity
    ), "optimum"


@pytest.mark.parametrize(
    "point,objective,reason",
    [
        ((0.5, 0.5), 3, "domain"),
        ((1, 1), 6, "capacity"),
        ((1, 0), 2, "objective"),
        ((0, 1), 2, "optimum"),
    ],
)
def test_o01_reference_rejects_corruption(point, objective, reason):
    prices = {"a": 4, "b": 2}
    weights = {"a": 1, "b": 2}
    check_point(prices, weights, 2, (1, 0), 4)
    with pytest.raises(AssertionError, match=reason):
        check_point(prices, weights, 2, point, objective)


def problem(prices, weights, cap, scale):
    m = Prg()
    m.item = I(*prices)
    m.w = P(m.item, _=list(weights.values()))
    m.p = P(m.item, _=list(prices.values()))
    m.x = V(m.item, bnr=True)
    m.limit = sigma(scale * m.w * m.x) <= scale * cap
    m.value = sup(sigma(m.p * m.x))
    return m


@cases(
    items=st.lists(
        st.tuples(st.integers(1, 9), st.integers(1, 6)), min_size=2, max_size=6
    ),
    capacities=st.lists(st.integers(0, 16), min_size=2, max_size=5),
    scale=st.integers(1, 5),
)
def test_m03_o01_equivalence_after_edits(items, capacities, scale):
    prices = {f"item_{i}": p for i, (p, _) in enumerate(items)}
    weights = {f"item_{i}": w for i, (_, w) in enumerate(items)}
    live = problem(prices, weights, capacities[0], scale)
    history = []
    with workspace(), live.reuse(solver=True):
        for i, cap in enumerate(capacities):
            if i:
                live.limit |= sigma(scale * live.w * live.x) <= scale * cap
            fresh = problem(prices, weights, cap, 1)
            for model in (live, fresh):
                model.opt()
                assert (
                    model.formulation.getModelStatus()
                    == HighsModelStatus.kOptimal
                )
                check_point(
                    prices,
                    weights,
                    cap,
                    model.X[model.n_solutions - 1],
                    model.obj(),
                )
            history.append((list(live.X[i]), fresh.obj()))
            assert live.n_solutions == len(history)
            for j, (point, cost) in enumerate(history):
                assert list(live.X[j]) == point and live.obj(n_sol=j) == cost
