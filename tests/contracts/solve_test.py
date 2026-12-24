"""M04-M05 and O01-O03. Certify the solution using the original problem."""

import json
from itertools import product

import pytest
from highspy import Highs, HighsModelStatus, HighsStatus
from hypothesis import example
from hypothesis import strategies as st

from gana import I, P, Prg, V, inf, sigma, sup

from .cases import cases, factor, number, positive, rows, workspace


def check_recovery(integer, maximize, a, b, aggressive):
    m = Prg()
    m.x, m.y, m.z = V(itg=integer), V(bnr=True), V()
    m.fixed = m.z == 2
    m.cap = m.x <= 3
    m.need = m.x + m.y >= 1.5
    m.twice = 2 * m.x + 2 * m.y >= 3
    m.goal = (sup if maximize else inf)(a * m.x + b * m.y + 4 * m.z - 5)
    r = m.crumple(aggressive=aggressive)
    r.opt()
    assert r.n_solutions == 1
    restored = r.recover()
    assert set(restored) == {"x", "y", "z"}
    (x,), (y,), (z,) = (tuple(restored[k].values()) for k in ("x", "y", "z"))
    assert 0 <= x <= 3 and y in (0, 1) and z == 2 and x + y >= 1.5
    if integer:
        assert x == round(x)
    # For each binary choice a linear objective attains an endpoint.
    minimum = 2 if integer else 1.5
    values = [a * u + b * v + 3 for v in (0, 1) for u in (minimum - v, 3)]
    optimum = (max if maximize else min)(values)
    assert a * x + b * y + 4 * z - 5 == optimum
    assert r.formulation.getObjectiveValue() == (
        -optimum if maximize else optimum
    )


both = [False, True]


@pytest.mark.parametrize(
    "integer,maximize,a,b,aggressive",
    list(product(both, both, [-2, 1, 3], [-1, 2], both)),
)
def test_m04_recover_fixed_and_integral_decisions(
    integer, maximize, a, b, aggressive
):
    check_recovery(integer, maximize, a, b, aggressive)


@cases(
    integer=st.booleans(),
    maximize=st.booleans(),
    a=number,
    b=number,
    aggressive=st.booleans(),
)
def test_m04_generated_recovery(integer, maximize, a, b, aggressive):
    check_recovery(integer, maximize, a, b, aggressive)


@cases(offset=number, cap=positive)
def test_m04_recovery_refuses_an_unrelated_formulation(offset, cap):
    m = Prg()
    m.x, m.y = V(), V()
    m.fixed = m.y == cap
    m.limit = m.x <= cap
    m.cost = inf(m.x + offset)
    reduced = m.crumple()
    other = Prg()
    other.z = V()
    with pytest.raises(ValueError):
        reduced.crumple_report.recover(other, [0])
    reduced.new = reduced.x >= cap
    with pytest.raises(ValueError):
        reduced.recover([0])


@cases(value=positive, offset=number, tied=st.booleans())
def test_m05_optimal_face_or_unique_vertex(value, offset, tied):
    m = Prg()
    m.x, m.y = V(), V()
    m.requirement = m.x + m.y >= value
    a = 1 if tied else 2
    m.cost = inf(a * m.x + m.y + offset)
    rows(m, [[-1, -1]], [-value])
    m.opt()
    x, y = m.X[0]
    assert min(x, y) >= 0 and x + y == value
    assert a * x + y + offset == m.obj() == value + offset


@cases(ceiling=positive)
def test_m05_unbounded_and_infeasible_are_not_optima(ceiling):
    m = Prg()
    m.x = V()
    m.cost = inf(-m.x)
    m.opt()
    assert m.formulation.getModelStatus() == HighsModelStatus.kUnbounded
    assert m.n_solutions == 0
    m.bad = m.x <= -ceiling
    m.opt()
    assert m.formulation.getModelStatus() == HighsModelStatus.kInfeasible
    assert m.n_solutions == 0 and not m.x[0].X


def bounded(cap, a, offset, maximize):
    m = Prg(name="transfer")
    m.x, m.y = V(itg=True), V(bnr=True)
    m.cap = m.x + 2 * m.y <= cap
    m.need = m.x + m.y >= 1
    m.goal = (sup if maximize else inf)(a * m.x + 3 * m.y + offset)
    return m


@pytest.mark.parametrize("ext", ["mps", "lp"])
@example(cap=3, a=4, offset=-5, maximize=True)
@cases(cap=positive, a=factor, offset=number, maximize=st.booleans(), budget=8)
def test_m05_o01_transfer_and_readback(ext, cap, a, offset, maximize):
    m = bounded(cap, a, offset, maximize)
    rows(m, [[1, 2], [-1, -1]], [cap, -1])
    sign = -1 if maximize else 1
    assert m.C == [sign * a, sign * 3]
    feasible = [
        (x, y)
        for x in range(cap + 1)
        for y in (0, 1)
        if x + 2 * y <= cap and x + y >= 1
    ]
    optimum = min(sign * (a * x + 3 * y + offset) for x, y in feasible)
    with workspace() as folder:
        m.opt()
        assert tuple(m.X[0]) in feasible
        assert m.formulation.getObjectiveValue() == pytest.approx(optimum)
        getattr(m, ext)()
        reader = Highs()
        reader.setOptionValue("output_flag", False)
        assert (
            reader.readModel(str(folder / f"transfer.{ext}"))
            == HighsStatus.kOk
        )
        assert reader.run() == HighsStatus.kOk
        assert reader.getModelStatus() == HighsModelStatus.kOptimal
        assert reader.getObjectiveValue() == pytest.approx(optimum)
        values = dict(
            zip(reader.getLp().col_names_, reader.getSolution().col_value)
        )
        x, y = values["V0"], values["X1"]
        assert (round(x), round(y)) in feasible
        assert [x, y] == pytest.approx([round(x), round(y)])
        assert sign * (a * x + 3 * y + offset) == pytest.approx(optimum)


@cases(cap=positive, offset=number)
def test_m05_json_round_trip_and_atomic_rejection(cap, offset):
    m = bounded(cap, -2, offset, False)
    m.opt()
    with workspace() as folder:
        path = folder / "solution.json"
        m.export_solution(path, n_sol=0)
        copy = bounded(cap, -2, offset, False)
        copy.import_solution(path)
        assert copy.solution.asdict() == m.solution.asdict()
        assert copy.obj() == m.obj() == offset - 2 * cap
        wrong = bounded(cap + 1, -2, offset, False)
        wrong.opt()
        previous = wrong.solution
        with pytest.raises(ValueError):
            wrong.import_solution(path)
        assert wrong.n_solutions == 1 and wrong.solution is previous
        payload = json.loads(path.read_text())
        payload["format_version"] = -1
        path.write_text(json.dumps(payload))
        with pytest.raises(ValueError):
            copy.import_solution(path)
        assert copy.n_solutions == 1 and copy.obj() == offset - 2 * cap


@pytest.mark.parametrize("compose", [inf, sup])
@example(n=2)
@example(n=3)
@cases(n=st.integers(2, 6))
def test_o02_indexed_decisions_require_reduction(compose, n):
    """Reject every multirow form, including a partially reduced family."""
    m = Prg()
    m.h, m.site = I(size=n), I(size=2)
    m.x, m.y = V(m.h), V(m.h, m.site)
    for family in (m.x, 2 * m.x + 3, sigma(m.y, m.h)):
        with pytest.raises(ValueError, match="scalar"):
            compose(family)
    m.total = compose(sigma(m.x))
    sign = 1 if compose is inf else -1
    assert m.C == [sign] * n + [0] * (2 * n)


@pytest.mark.parametrize("compose, sign", [(inf, 1), (sup, -1)])
@example(n=1)
@example(n=2)
@example(n=3)
@example(n=4)
@cases(n=st.integers(5, 10))
def test_o01_scalar_reduction_and_member_costs(compose, sign, n):
    """The sum and its one row have the same signed decision costs."""
    m = Prg()
    m.h = I(size=n)
    m.x = V(m.h)
    total = sigma(m.x)
    for expression in (total, total[0]):
        cost = compose(expression)
        assert list(cost.C) == [sign] * n
        assert cost.matrix == dict.fromkeys(range(n), sign)
    m.total = compose(total)
    assert m.C == [sign] * n


@example(base=2, delta=1)
@cases(base=positive, delta=positive)
def test_p07_o01_o03_supplier_price_capture(base, delta):
    m = Prg()
    m.site = I("north", "south")
    m.price = P(m.site, _=[base, base + delta])
    m.x = V(m.site)
    m.demand = sigma(m.x) == 1
    m.bill = inf(sigma(m.price * m.x))
    m.opt()
    m.price._[0] = base + delta + 4
    m.opt()
    assert m.C == [base, base + delta]
    m.revised = inf(sigma(m.price * m.x))
    m.opt()
    assert m.C == [base + delta + 4, base + delta]
    assert [list(m.X[i]) for i in range(3)] == [[1, 0], [1, 0], [0, 1]]
