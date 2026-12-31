"""Independent checks on affine arithmetic and eliminated variables."""

import json
from fractions import Fraction
from itertools import product
from math import ceil, floor

import numpy as np
import pytest

from gana import Prg, T, V, inf, sup

# Each rounded binary64 product is the same. Their exact difference is 1/2.
N = 2**26
X, Y = N + 0.5, N + 1.5
VALUE = (N + 1) * Fraction(X) - N * Fraction(Y)


def _model():
    p = Prg()
    p.x, p.y = V(nn=False), V(nn=False)
    return p, (N + 1) * p.x - N * p.y


def test_product_residual_survives_cancellation():
    _, f = _model()
    assert f.eval(X, Y) == VALUE


def test_offset_and_decisions_round_together():
    p, _ = _model()
    large = float(2**80)
    assert (p.x + p.y - large).eval(large, 1.0) == 1


def test_parameter_and_decisions_round_together():
    p = Prg()
    p.x, p.t = V(), T(_=(0, 2 * N))
    assert ((N + 1) * p.x - N * p.t).eval(X, mp_values=Y) == VALUE


def test_restore_affine_pivot():
    p, f = _model()
    p.z = V(nn=False)
    p.link = p.z == f
    p.goal = inf(p.z)
    assert p.crumple().crumple_report.restore([X, Y]) == [X, Y, VALUE]


@pytest.mark.parametrize("sense", [inf, sup])
@pytest.mark.parametrize("mps", [False, True])
def test_solver_objective_survives_round_trip(
    tmp_path, monkeypatch, sense, mps
):
    monkeypatch.chdir(tmp_path)
    p, f = _model()
    p.a, p.b = p.x == X, p.y == Y
    p.goal = sense(f)
    p.opt(mps=mps)
    assert p.obj() == VALUE
    p.export_solution("point.json")
    p.import_solution("point.json")
    assert f.solution() == [VALUE]
    assert p.obj() == VALUE


@pytest.mark.parametrize("relation", ["le", "ge", "eq"])
def test_reject_infeasible_import(tmp_path, relation):
    p, f = _model()
    p.row = {"le": f <= 0, "ge": -f >= 0, "eq": f == 0}[relation]
    p.goal = inf(p.x + p.y)
    path = tmp_path / "point.json"
    path.write_text(json.dumps([[X, Y], X + Y]))
    with pytest.raises(ValueError, match="violates row"):
        p.import_solution(path)
    assert p.n_solutions == 0


def test_accept_exact_equality(tmp_path):
    p, f = _model()
    p.row = f == float(VALUE)
    p.goal = inf(p.x + p.y)
    path = tmp_path / "point.json"
    path.write_text(json.dumps([[X, Y], X + Y]))
    p.import_solution(path)
    assert p.obj() == X + Y


def test_reject_incorrect_objective(tmp_path):
    p, f = _model()
    p.goal = inf(f)
    path = tmp_path / "point.json"
    path.write_text(json.dumps([[X, Y], 0]))
    with pytest.raises(ValueError, match="objective"):
        p.import_solution(path)
    assert p.n_solutions == 0


def _dot(weights, point):
    return sum(a * x for a, x in zip(weights, point, strict=True))


def _restored_costs(child, sign):
    bounds = child.effective_bounds
    limits = zip(bounds.lower, bounds.upper, strict=True)
    spaces = [range(ceil(lo), floor(hi) + 1) for lo, hi in limits]
    rows = list(zip(child.A, child.B, strict=True))
    split = len(child.G)
    costs = {}
    for point in product(*spaces):
        if any(_dot(a, point) > b for a, b in rows[:split]):
            continue
        if any(_dot(a, point) != b for a, b in rows[split:]):
            continue
        original = tuple(child.crumple_report.restore(point))
        costs[original] = sign * (
            _dot(child.C, point) + child.active_objective.constant
        )
    return costs


@pytest.mark.parametrize("aggressive", [False, True])
@pytest.mark.parametrize("sense,sign", [(inf, 1), (sup, -1)])
def test_all_feasible_costs_survive_reduction(aggressive, sense, sign):
    expected = {
        (x, y, z): 3 * x - 2 * y + 4 * z - 5
        for x, y, z in product(range(-3, 4), range(2), range(4))
        if x + y == z and 2 * x - y <= 3
    }
    p = Prg()
    p.x, p.y, p.z = V(nn=False, itg=True), V(bnr=True), V(itg=True)
    p.lo, p.hi, p.cap = -2 * p.x <= 7, 2 * p.x <= 7, 2 * p.z <= 7
    p.link = p.x + p.y == p.z
    p.limit = p.y - 2 * p.x >= -3
    p.goal = sense(4 * p.z + 3 * p.x - 2 * p.y - 5)
    assert _restored_costs(p.crumple(aggressive=aggressive), sign) == expected


@pytest.mark.parametrize("power", [80, 170])
def test_mixed_float_does_not_round_away_an_integer_unit(power):
    p, _ = _model()
    large = 2**power
    assert (p.x - p.y).eval(large + 1, float(large)) == 1.0


def test_finite_result_after_product_overflow():
    p, _ = _model()
    f = 1e200 * p.x - 1e200 * p.y + 3
    assert f.eval(1e200, 1e200) == 3.0


def test_subnormal_products_add_to_a_representable_value():
    p, _ = _model()
    unit = float.fromhex("0x1p-1074")
    assert (0.5 * p.x + 0.5 * p.y).eval(unit, unit) == unit


@pytest.mark.parametrize("kind", [np.float64, Fraction])
def test_uniform_exactly_representable_coordinates(kind):
    p, f = _model()
    value = f.eval(kind(X), kind(Y))
    assert value == VALUE
    assert type(value) is (np.float64 if kind is np.float64 else float)
    p.z = V(nn=False)
    p.link = p.z == f
    p.goal = inf(p.z)
    report = p.crumple().crumple_report
    assert report.restore([kind(X), kind(Y)])[-1] == VALUE


def test_fractional_point_with_implicit_unit_coefficient():
    p, f = _model()
    p.z = V(nn=False)
    point = (Fraction(X), Fraction(Y), Fraction(1, 4))
    assert (f + p.z).eval(*point) == VALUE + point[2]
    exact = (p.x + p.y + p.z).eval(*point)
    assert isinstance(exact, Fraction)
    assert exact == sum(point)
