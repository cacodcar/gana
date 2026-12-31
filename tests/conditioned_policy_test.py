"""Check objective translations, recovered prices and solver history."""

import json
from fractions import Fraction

import numpy as np
import pytest
from ppopt.critical_region import CriticalRegion
from ppopt.solution import Solution

from gana import Prg, T, V, inf, sup
from gana.block.multiparametric import MPSolution
from gana.block.priced import PriceProjection, declared_inputs


def _rule(value):
    zero = np.zeros((1, 1))
    return CriticalRegion(
        A=zero,
        b=np.array([[value]], dtype=float),
        C=zero,
        d=zero,
        E=np.ones((1, 1)),
        f=np.array([[2.0]]),
        active_set=[],
    )


@pytest.mark.parametrize("offset", [1e12, -1e12, float(2**70)])
@pytest.mark.parametrize("sense,first,best", [(inf, 3, 2), (sup, 2, 3)])
def test_translated_policy_keeps_winners_and_ties(offset, sense, first, best):
    p = Prg()
    p.x, p.t = V(), T(_=(0, 2))
    p.low, p.high = p.x >= p.t, p.x <= 5
    p.goal = sense(p.x + offset)
    rules = [_rule(first), _rule(best), _rule(best)]
    saved = MPSolution(p, Solution(p.ppopt(), rules, is_overlapping=True))
    for theta in (0, 1, 2):
        point = saved.at(theta)
        assert point[p.x[0]] == best
        assert point.matches == tuple(saved.critical_regions)
        assert point.regions == tuple(saved.critical_regions[1:])
        assert point.objective == offset + best
        assert saved.evaluate_objective([theta]) == offset + best
    with pytest.raises(ValueError, match="outside"):
        saved.at(2.0001)


@pytest.mark.parametrize("sense", [inf, sup])
@pytest.mark.parametrize("legacy", [True, False])
def test_large_cancellation_cannot_authorize_an_incorrect_cost(
    tmp_path, sense, legacy
):
    p = Prg(history_limit=1)
    p.x = V()
    p.fix = p.x == 1
    p.goal = sense(1e12 * p.x - 1e12)
    p.opt()
    path = tmp_path / "point.json"
    p.export_solution(path)
    original = path.read_bytes()
    record = json.loads(original)
    record["objective_value"] = 20.0
    path.write_text(json.dumps([[1], 20.0] if legacy else record))
    with pytest.raises(ValueError, match="objective"):
        p.import_solution(path)
    assert p.n_solutions == 1 and p.obj() == 0
    p.export_solution(path)
    assert path.read_bytes() == original


@pytest.mark.parametrize("sense,sign", [(inf, 1), (sup, -1)])
def test_shared_price_term_survives_cancellation(sense, sign):
    p = Prg()
    p.x, p.a, p.b, p.c = V(), V(), V(), V()
    p.t = T(_=(1, 3))
    for account in (p.a, p.b, p.c):
        p.add_price(account, p.x, p.t)
    p.low, p.high = p.x >= 1, p.x <= 4
    scale = float(2**60)
    p.goal = sense(scale * p.a + p.b - scale * p.c - p.x)
    projection = PriceProjection(p)
    assert projection.products(p.C[1:]) == {(0, 0): sign}
    data = declared_inputs(p, projection)
    assert data["H"].tolist() == [[sign]]
    saved = p.solve()
    for theta in (1.25, 2.0, 3.0):
        point = saved.at(theta)
        expected = 1 if sense is inf else 4
        assert point[p.x[0]] == expected
        assert point.objective == (theta - 1) * expected


@pytest.mark.parametrize("mps", [False, True])
def test_repeated_conditioned_edits_and_history(tmp_path, monkeypatch, mps):
    monkeypatch.chdir(tmp_path)
    p = Prg()
    p.x = V()
    p.fix = p.x == 1
    p.goal = inf(1e12 * p.x - 1e12)
    p.overwrite = True
    points = (1.0, 1 + 2**-30, 1 - 2**-30, 1.0)
    with p.reuse(solver=True):
        for index, x in enumerate(points):
            p.fix |= p.x == x
            weight = 10**12 if index % 2 == 0 else -(10**12)
            p.goal = (inf if index % 2 else sup)(weight * p.x - weight)
            p.opt(mps=mps)
            expected = float(weight * (Fraction(x) - 1))
            assert p.obj() == expected
            p.export_solution("current.json")
            p.import_solution("current.json")
            assert p.obj() == expected
    for index, x in enumerate(points):
        expected = float((-1) ** index * 10**12 * (Fraction(x) - 1))
        assert p.obj(n_sol=2 * index) == expected
        assert p.obj(n_sol=2 * index + 1) == expected


def test_price_multipliers_round_after_grouping():
    p = Prg()
    p.x, p.a, p.b = V(), V(), V()
    p.t = T(_=(1, 3))
    n = 2**26
    p.add_price(p.a, p.x, p.t, multiplier=n + 0.5)
    p.add_price(p.b, p.x, p.t, multiplier=n + 1.5)
    p.goal = inf((n + 1) * p.a - n * p.b)
    data = declared_inputs(p, PriceProjection(p))
    assert data["H"].tolist() == [[0.5]]
