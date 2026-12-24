"""Check declared results against solved formulations and saved identities."""

import json
from copy import deepcopy

import pytest

from gana import I, P, Prg, T, V, inf, sigma, sup


def sales():
    m = Prg()
    m.x = V()
    m.limit = m.x <= 3
    m.profit = sup(4 * m.x - 5)
    return m


def test_version_one_minimized_profit_is_converted_once(tmp_path):
    source = sales()
    source.opt()
    path = tmp_path / "legacy.json"
    source.export_solution(path)
    record = json.loads(path.read_text())
    assert record.pop("coordinate_fingerprint").startswith("sha256:")
    assert record["objective_value"] == 7
    record.update(format_version=1, objective_sense="min", objective_value=-7)
    path.write_text(json.dumps(record))
    copy = sales()
    copy.import_solution(path)
    assert copy.obj() == 7 and copy.profit.X == {0: 7}
    assert copy.n_formulations == 0 and copy.status == "optimal"
    record["objective_sense"] = "max"
    path.write_text(json.dumps(record))
    with pytest.raises(ValueError, match="minimization"):
        copy.import_solution(path)
    assert copy.n_solutions == 1 and copy.obj() == 7


@pytest.mark.parametrize("change", ["name", "axis", "start", "member"])
def test_version_two_guards_identity_on_identical_matrices(tmp_path, change):
    def construct(variant=None):
        m = Prg()
        index = I(size=3, start=4 if variant == "start" else 1)
        setattr(m, "time" if variant == "axis" else "h", index)
        if variant == "member":
            index[1].name = "lunch"
        x = V(index)
        setattr(m, "sold" if variant == "name" else "x", x)
        m.fix = x == [2, 4, 7]
        m.total = inf(sigma(x))
        return m

    source, target = construct(), construct(change)
    path = tmp_path / "result.json"
    source.opt()
    source.export_solution(path)
    assert source.A == target.A and source.B == target.B
    with pytest.raises(ValueError, match="coordinates"):
        target.import_solution(path)
    assert not target.n_solutions and target.status is None
    assert target.total.X == {} and not target.X


@pytest.mark.parametrize("compose", [inf, sup])
@pytest.mark.parametrize("values", [[7], [2, 5, 7]])
def test_abstract_vector_assignment_and_reordered_import(
    tmp_path, compose, values
):
    m = Prg()
    m.h = I(size=len(values))
    m.x = V()
    m.need = m.x == 1
    m.p = P(m.h, sym=True)
    m.goal = compose(m.p(m.h[::-1]))
    bound = m.instantiate(p=values)
    receiver = deepcopy(bound)
    path = tmp_path / "result.json"
    bound.opt(mps=False)
    bound.export_solution(path)
    receiver.import_solution(path)
    assert receiver.obj() == values[::-1]
    assert receiver.goal.output(asfloat=True) == values[::-1]
    assert m.is_symbolic and m.n_solutions == 0
    record = json.loads(path.read_text())
    record["objective_value"] = sum(values)
    path.write_text(json.dumps(record))
    with pytest.raises(ValueError, match="shape"):
        receiver.import_solution(path)
    assert receiver.n_solutions == 1


def test_history_reactivation_with_copied_program(tmp_path):
    source = sales()
    source.opt()
    path = tmp_path / "saved.json"
    source.export_solution(path)
    original = sales()
    original.import_solution(path)
    m = deepcopy(original)
    m.cost = inf(m.x)
    m.opt()
    m.again = m.profit
    m.lower_cap = m.x <= 2
    m.opt()
    assert m.profit.X == {0: 7, 2: 3} and m.cost.X == {1: 0}
    assert m.profit.output(asfloat=True, n_sol=0) == 7
    assert m.obj() == 3 and original.obj() == 7
    assert original.profit.X == {0: 7}


@pytest.mark.parametrize("fixed_first", [True, False])
def test_fixed_coordinate_restored_at_its_input_position(fixed_first):
    m = Prg()
    if fixed_first:
        m.base, m.load = T(_=(2, 2)), T(_=(1, 4))
    else:
        m.load, m.base = T(_=(1, 4)), T(_=(2, 2))
    m.x = V()
    m.limit = m.x <= m.base + m.load
    m.goal = sup(3 * m.x - 4)
    saved = m.solve()
    for load in (1, 2.5, 4):
        args = (2, load) if fixed_first else (load, 2)
        point = saved.at(*args)
        assert point[m.x[0]] == pytest.approx(2 + load)
        assert point.objective == pytest.approx(2 + 3 * load)
        assert all(r.is_inside(args) for r in point.regions)
    with pytest.raises(ValueError):
        saved.at(3, 3)


def test_maximum_plot_agrees_with_policy_and_keeps_its_sense():
    m = Prg()
    m.t, m.x = T(_=(1, 3)), V()
    m.cap = m.x <= m.t
    m.profit = sup(4 * m.x - 5)
    saved = m.solve()
    m.floor = inf(m.x)
    m.solve()
    curve = saved.plot()
    for series in curve.layers[0].series:
        for t, value in zip(series.x, series.values, strict=True):
            assert value == pytest.approx(4 * t - 5)
            assert value == pytest.approx(saved.at(t).objective)


@pytest.mark.parametrize("compose", [inf, sup])
@pytest.mark.parametrize("retained", [False, True])
def test_recompose_after_editing_scalar_terms(compose, retained):
    m = Prg()
    m.i = I(size=1)
    m.x = V(m.i)
    m.cap = m.x <= 3
    m.f = 2 * m.x + 3
    row = m.f[0]
    m.first = compose(row)
    before = m.first.latex()
    with pytest.raises(TypeError):
        row.A[0], row.B = -5, -6
    m.overwrite = True
    m.f = -5 * m.x + 6
    m.opt(mps=retained)
    assert m.obj() == (3 if compose is inf else 9)
    assert m.first.latex() == before
    m.next_goal = compose(m.f[0])
    sign = 1 if compose is inf else -1
    assert m.C == [-5 * sign] and m.next_goal.constant == 6 * sign
    assert "-5" in m.next_goal.latex() and "+ 6" in m.next_goal.latex()
    m.opt(mps=retained)
    assert m.obj() == (-9 if compose is inf else 6)
    assert m.obj(n_sol=0) == (3 if compose is inf else 9)
