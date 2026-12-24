"""O01-O03, T05 and M05-M06. Preserve declared values across solve attempts."""

import json

import pytest
from hypothesis import example
from hypothesis import strategies as st

from gana import I, P, Prg, T, V, inf, sigma, sup
from gana.symbolic.errors import SymbolicProgramError

from .cases import cases, number, positive, vector, workspace
from .policy_test import check_points, policies, policy


@pytest.mark.parametrize("compose", [inf, sup])
@pytest.mark.parametrize("source", ["whole", "row", "slice"])
@example(a=4, b=-5, limit=3)
@cases(a=positive, b=number, limit=st.integers(2, 6))
def test_o01_capture_and_declared_sense(compose, source, a, b, limit):
    m = Prg()
    m.i = I(size=1)
    m.x = V(m.i)
    m.floor = m.x >= 1
    m.cap = m.x <= limit
    m.f = a * m.x + b
    selection = {"whole": m.f, "row": m.f[0], "slice": m.f(m.i[:1])}
    m.goal = compose(selection[source])
    with pytest.raises(TypeError):
        m.f[0].A[0] = a + 1
    m.f |= (a + 1) * m.x + b
    m.opt()
    x = 1 if compose is inf else limit
    expected = a * x + b
    assert m.x[0].X[0] == x
    assert m.obj() == expected
    assert m.goal.X == {0: expected}
    m.fresh = compose(m.f)
    m.opt()
    assert m.obj() == expected + x
    assert m.obj(n_sol=0) == expected


@pytest.mark.parametrize("compose", [inf, sup])
@pytest.mark.parametrize("form", ["literal", "data", "cancel", "zero"])
@cases(charge=number, feasible=st.booleans())
def test_o02_constant_is_attained_only_if_feasible(
    compose, form, charge, feasible
):
    m = Prg()
    m.x = V(itg=True)
    m.need = m.x >= (2 if feasible else 4)
    m.limit = m.x <= 3
    m.p = P(_=charge)
    make = {
        "literal": lambda: charge,
        "data": lambda: m.p,
        "cancel": lambda: m.x - m.x + m.p,
        "zero": lambda: 0 * m.x + m.p,
    }
    m.goal = compose(make[form]())
    m.opt()
    assert m.n_variables == 1 and m.C == [0]
    if feasible:
        assert m.x[0].X[0] in (2, 3)
        assert m.obj() == charge
    else:
        assert not m.n_solutions and m.obj() is None


@pytest.mark.parametrize("compose", [inf, sup])
@example(values=[2, 5, 7])
@example(values=[-2])
@cases(values=vector)
def test_o02_vector_snapshot_and_history(compose, values):
    m = Prg()
    m.h = I(size=len(values))
    m.p = P(m.h, _=values.copy())
    m.x = V()
    m.fix = m.x == 1
    m.goal = compose(m.p(m.h[::-1]))
    m.p._[0] += 1
    m.opt()
    assert m.C == [0] and m.n_variables == 1
    answer = m.obj()
    assert answer == values[::-1]
    answer[0] += 7
    assert m.obj() == values[::-1] and m.goal.X == {0: values[::-1]}
    m.latest = compose(m.p)
    m.opt()
    assert m.obj() == [values[0] + 1, *values[1:]]
    assert m.obj(n_sol=0) == values[::-1]


@pytest.mark.parametrize("additive", [False, True])
@pytest.mark.parametrize("action", ["opt", "mps", "lp", "A", "C"])
@cases(bound=positive)
def test_o02_p06_unresolved_constant_guard(additive, action, bound):
    m = Prg(name="abstract")
    m.x, m.p = V(), P(sym=True)
    m.cap = m.x <= bound
    m.cost = inf(m.x + m.p if additive else m.p)
    assert m.is_symbolic and m.cost.latex()
    with workspace() as folder:
        path = folder / f"abstract.{action}"
        path.write_bytes(b"previous")
        with pytest.raises(SymbolicProgramError):
            if action in ("A", "C"):
                getattr(m, action)
            else:
                getattr(m, action)()
        assert path.read_bytes() == b"previous"
    assert not m.n_solutions and not m.n_formulations


@pytest.mark.parametrize("mps", [True, False])
@example(a=4, b=-5)
@cases(a=positive, b=number)
def test_o03_objective_reactivation_and_failed_attempt(mps, a, b):
    m = Prg(overwrite=True)
    m.x = V()
    m.profit = sup(a * m.x + b)
    first = m.profit
    m.cap = m.x <= 3
    with workspace():
        m.opt(mps=mps)
        with pytest.warns(Warning):
            m.cap = m.x <= 2
        m.opt(mps=mps)
        m.cost = inf(m.x)
        assert m.obj() == 2 * a + b
        m.need = m.x >= 3
        m.opt(mps=mps)
        assert m.n_solutions == 2 and m.cost.X == {}
        assert m.obj() == 2 * a + b
        with pytest.warns(Warning):
            m.need = m.x >= 0
        m.opt(mps=mps)
        with pytest.warns(Warning):
            m.cap = m.x <= 1
        m.again = first
        m.opt(mps=mps)
    assert m.x[0].X == {0: 3, 1: 2, 2: 0, 3: 1}
    assert first.X == {0: 3 * a + b, 1: 2 * a + b, 3: a + b} and m.cost.X == {
        2: 0
    }
    assert [m.obj(n_sol=i) for i in range(4)] == [
        3 * a + b,
        2 * a + b,
        0,
        a + b,
    ]
    assert m.obj() == a + b


@cases(value=positive)
def test_o03_two_solves_one_objective(value):
    m = Prg()
    m.x = V()
    m.goal = inf(m.x)
    m.floor = m.x >= value
    m.opt()
    m.higher = m.x >= value + 1
    m.opt()
    assert m.goal.X == {0: value, 1: value + 1}
    assert m.obj(n_sol=0) == value and m.obj() == value + 1


@cases(name=st.sampled_from(["unknown", "highs_typo", ""]))
def test_m05_unknown_solver_rejected_before_compilation(name):
    m = Prg()
    m.x = V()
    m.cost = inf(m.x)
    with pytest.raises(ValueError):
        m.opt(using=name)
    assert m.n_formulations == m.n_solutions == 0


@pytest.mark.parametrize("prior", [False, True])
@example(value=7)
@cases(value=positive)
def test_m05_attempt_status_is_independent_of_success(prior, value):
    m = Prg()
    m.x = V()
    m.lower = m.x >= value
    m.cost = inf(m.x)
    if prior:
        m.opt()
    m.upper = m.x <= value - 1
    m.opt()
    assert m.n_solutions == int(prior)
    assert m.obj() == (value if prior else None)
    assert m.status == "infeasible"


def regional(labels, north, south):
    m = Prg()
    m.site = I(*labels)
    m.x = V(m.site)
    m.lock = m.x == [north, south]
    m.bill = inf(sigma(m.x))
    return m


@pytest.mark.parametrize("other", [("south", "north"), ("east", "west")])
@example(low=2, gap=5)
@cases(low=positive, gap=positive)
def test_m05_next_format_never_swaps_coordinates(other, low, gap):
    names = ("north", "south")
    m = regional(names, low, low + gap)
    m.opt()
    copy = regional(other, low, low + gap)
    with workspace() as folder:
        path = folder / "result.json"
        m.export_solution(path)
        # Version one has no coordinate identity. Require the successor here.
        assert json.loads(path.read_text())["format_version"] > 1
        try:
            copy.import_solution(path)
        except ValueError:
            assert copy.n_solutions == 0 and not copy.X
        else:
            assert set(other) == set(names)
            assert copy.x(copy.north)[0].X[0] == low
            assert copy.x(copy.south)[0].X[0] == low + gap


@pytest.mark.parametrize("action", ["opt", "retained", "mps", "lp", "gurobi"])
@cases(lo=positive)
def test_t05_deterministic_export_rejects_unresolved_theta(action, lo):
    m = policy("floor", lo, lo + 3)
    with workspace() as folder:
        files = [folder / f"{m.name}.{ext}" for ext in ("lp", "mps")]
        for path in files:
            path.write_bytes(b"existing")
        with pytest.raises((ValueError, TypeError)):
            if action == "retained":
                m.opt(mps=True)
            else:
                getattr(m, action)()
        for path in files:
            assert path.read_bytes() == b"existing"
    assert m.n_solutions == m.n_formulations == 0


@pytest.mark.parametrize("kind", policies)
@example(a=2, b=3)
@cases(a=positive, b=number, budget=4)
def test_t05_m06_singleton_matches_interval(kind, a, b):
    fixed = policy(kind, 1, 1, a, b)
    result = check_points(fixed, kind, [1], a, b)
    full = policy(kind, a=a, b=b)
    reference = check_points(full, kind, [1], a, b)
    assert result.at(1).objective == pytest.approx(reference.at(1).objective)
    with pytest.raises(ValueError):
        result.at(1.5)


@cases(a=positive, b=number, budget=4)
def test_m06_maximization_uses_declared_sense(a, b):
    m = policy("ceiling", a=a, b=b)
    check_points(m, "ceiling", [0, 0.5, 1, 1.5, 2], a, b)


@cases(rate=positive, qty=positive, budget=4)
def test_t05_substitute_fixed_price_keep_varying_demand(rate, qty):
    m = Prg()
    m.price, m.demand = T(_=(rate, rate)), T(_=(1, 9))
    m.x, m.bill = V(), V()
    m.add_price(m.bill, m.x, m.price)
    m.need = m.x >= m.demand
    m.cost = inf(m.bill + 3)
    result = m.solve()
    point = result.at(rate, qty)
    assert point[m.x[0]] == pytest.approx(qty)
    assert point[m.bill[0]] == pytest.approx(qty * rate)
    assert point.objective == pytest.approx(qty * rate + 3)


@cases(bound=positive, budget=4)
def test_c01_t04_parameter_only_row_limits_the_policy(bound):
    m = Prg()
    m.x, m.t = V(), T(_=(0, bound + 2))
    m.minimum = m.x >= m.t
    m.restrict = m.x - m.x + m.t <= bound
    m.cost = inf(m.x)
    result = m.solve()
    assert result.at(bound)[m.x[0]] == pytest.approx(bound)
    # With no decision coefficient left, this is a domain restriction.
    with pytest.raises(ValueError):
        result.at(bound + 1)
    with pytest.raises(ValueError):
        result.at(bound + 3)


@cases(a=positive, b=positive, budget=4)
def test_m06_previous_policy_preserves_its_solved_domain(a, b):
    m = policy("floor", a=a, b=b)
    first = m.solve()
    m.cap = m.x <= 1
    second = m.solve()
    with pytest.raises(LookupError):
        second.at(1.5)
    assert first.at(1.5).objective == pytest.approx(1.5 * a + b)
    assert first.at(1.5)[m.x[0]] == pytest.approx(1.5)


@cases(value=positive)
def test_o02_m05_vector_result_preserves_order_across_import(value):
    def fixed(values):
        m = Prg()
        m.x = V()
        m.lock = m.x == 1
        m.p = P(_=values)
        m.goal = inf(m.p)
        return m

    original = [value, value + 1]
    with workspace() as folder:
        path = folder / "vector.json"
        source = fixed(original)
        source.opt()
        source.export_solution(path)
        receiver = fixed(original)
        receiver.import_solution(path)
        assert receiver.obj() == original
        different = fixed(original[::-1])
        with pytest.raises(ValueError):
            different.import_solution(path)
        assert not different.n_solutions
