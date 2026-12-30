"""Smallest published Linopy comparison sizes, formulated directly in Gana."""

from fractions import Fraction

import numpy as np
import pytest
from highspy import HighsModelStatus

from gana import I, P, Prg, V, inf, sigma, sup


def solve(m, expected):
    m.opt()
    assert m.formulation.getModelStatus() == HighsModelStatus.kOptimal
    assert m.obj() == pytest.approx(expected, rel=1e-9, abs=1e-7)


def test_grid():
    n = 100
    m = Prg()
    m.i, m.j = I(size=n), I(size=n)
    m.rhs = P(m.i, _=list(range(n)))
    m.x, m.y = V(m.i, m.j, nn=False), V(m.i, m.j, nn=False)
    m.gap = m.x - m.y >= m.rhs
    m.floor = m.x + m.y >= 0
    m.cost = inf(2 * sigma(m.x) + sigma(m.y))
    # 2x + y = (x-y)/2 + 3(x+y)/2. Both rows bind at every cell.
    solve(m, n * sum(range(n)) / 2)
    for i, (x, y) in enumerate(
        zip(m.x.output(aslist=True), m.y.output(aslist=True), strict=True)
    ):
        assert x == (i // n) / 2 and y == -x


def test_fractional_knapsack():
    weights = [1 + i * 7919 % 100 for i in range(10000)]
    values = [1 + (i * 104729 + 13) % 100 for i in range(10000)]
    m = Prg()
    m.item = I(size=len(weights))
    m.w, m.v = P(m.item, _=weights), P(m.item, _=values)
    m.x = V(m.item, lb=0, ub=1)
    m.capacity = sigma(m.w * m.x) <= 200
    m.value = sup(sigma(m.v * m.x))
    remaining = 200
    optimum = Fraction(0)
    for ratio, weight in sorted(
        ((Fraction(v, w), w) for v, w in zip(values, weights, strict=True)),
        reverse=True,
    ):
        take = min(weight, remaining)
        optimum += ratio * take
        remaining -= take
        if not remaining:
            break
    solve(m, float(optimum))
    x = m.x.output(aslist=True)
    assert all(0 <= a <= 1 for a in x)
    assert np.dot(weights, x) <= 200 + 1e-7
    assert np.dot(values, x) == pytest.approx(float(optimum), abs=1e-7)


def test_dispatch():
    bus, hour = np.arange(50)[:, None], np.arange(24)
    load = 30 * (1 + 0.3 * np.sin(2 * np.pi * hour / 24 + bus))
    solar = np.maximum(0, np.sin(np.pi * (hour - 6) / 12))
    wind = 0.5 + 0.4 * np.sin(2 * np.pi * hour / 168 + bus)
    limits = 30 * np.stack(
        [
            np.broadcast_to(solar, load.shape),
            wind,
            np.ones_like(load),
            np.ones_like(load),
        ]
    )
    prices = np.array([0, 0, 50, 30])[:, None] + 0.01 * np.arange(50)
    m = Prg()
    m.k, m.b, m.t = I(size=4), I(size=50), I(size=24)
    m.cap = P(m.k, m.b, m.t, _=limits.flatten().tolist())
    m.price = P(m.k, m.b, _=prices.flatten().tolist())
    m.load = P(m.b, m.t, _=load.flatten().tolist())
    m.p = V(m.k, m.b, m.t, lb=0, ub=m.cap)
    m.short, m.long = (V(m.b, m.t, lb=-20, ub=20) for _ in range(2))
    m.charge, m.discharge, m.energy = (
        V(m.b, m.t, lb=0, ub=ub) for ub in (10, 10, 60)
    )
    previous = m.energy(m.b, m.t - 1) + m.energy(m.b, m.t + 23)
    m.storage = m.energy - previous - 0.9 * m.charge + m.discharge / 0.9 == 0

    def net(flow, step):
        return flow(m.b - step, m.t) + flow(m.b + (50 - step), m.t) - flow

    m.balance = (
        sigma(m.p, m.k)
        + net(m.short, 1)
        + net(m.long, 8)
        + m.discharge
        - m.charge
        == m.load
    )
    m.cost = inf(sigma(m.price * m.p))
    solve(m, 245610.54415092123)

    def read(variable, lower, upper):
        x = np.array(variable.output(aslist=True)).reshape(
            np.broadcast_shapes(load.shape, np.shape(upper))
        )
        assert np.all(x >= lower - 1e-7) and np.all(x <= upper + 1e-7)
        return x

    p = read(m.p, 0, limits)
    balance = p.sum(axis=0)
    for line, step in [(m.short, 1), (m.long, 8)]:
        flow = read(line, -20, 20)
        balance += np.roll(flow, step, axis=0) - flow
    c, d, e = (
        read(m.charge, 0, 10),
        read(m.discharge, 0, 10),
        read(m.energy, 0, 60),
    )
    np.testing.assert_allclose(balance + d - c, load, rtol=0, atol=1e-7)
    np.testing.assert_allclose(
        e - np.roll(e, 1, axis=1), 0.9 * c - d / 0.9, rtol=0, atol=1e-7
    )
    assert (p * prices[:, :, None]).sum() == pytest.approx(m.obj(), abs=1e-6)
