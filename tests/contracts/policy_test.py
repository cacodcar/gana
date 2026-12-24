"""T05 and M06. Compare pointwise values, including boundary ties."""

import pytest
from hypothesis import example
from hypothesis import strategies as st

from gana import I, P, Prg, T, V, inf, sigma, sup
from gana.symbolic.errors import SymbolicProgramError

from .cases import cases, number, positive, size

policies = ["floor", "equality", "kink", "ceiling", "limited"]


def policy(kind, lo=0, hi=2, a=2, b=3):
    m = Prg()
    m.x, m.t = V(), T(_=(lo, hi))
    if kind == "ceiling":
        m.cap = m.x <= m.t
    elif kind == "equality":
        m.balance = m.x == m.t
    else:
        m.need = m.x >= m.t - int(kind == "kink")
        if kind == "limited":
            m.cap = m.x <= 1
    m.goal = (sup if kind == "ceiling" else inf)(a * m.x + b)
    return m


def check_points(m, kind, points, a, b):
    result = m.solve()
    for t in points:
        if kind == "limited" and t > 1:
            with pytest.raises(LookupError):
                result.at(t)
            continue
        point = result.at(t)
        x = max(0, t - 1) if kind == "kink" else t
        assert point[m.x[0]] == pytest.approx(x)
        assert point.objective == pytest.approx(a * x + b)
        assert any(r.is_inside(t) for r in point.regions)
    return result


@pytest.mark.parametrize("kind", ["floor", "equality", "kink", "limited"])
@example(a=2, b=3, tick=4)
@cases(a=positive, b=number, tick=st.integers(0, 16), budget=5)
def test_m06_policy_value_at_endpoints_and_kink(kind, a, b, tick):
    m = policy(kind, a=a, b=b)
    result = check_points(m, kind, [0, 0.5, 1, 1.5, 2, tick / 8], a, b)
    for invalid in [(-1,), (3,), (1, 2), (float("nan"),)]:
        with pytest.raises(ValueError):
            result.at(*invalid)


@pytest.mark.parametrize("shared", [True, False])
@example(q=2, r=3, k=2)
@cases(q=positive, r=positive, k=positive, budget=5)
def test_t05_priced_account_recovery(shared, q, r, k):
    m = Prg()
    m.i = I(size=2)
    m.x, m.bill, m.total = V(m.i), V(m.i), V()
    m.price = T(_=(1, 4)) if shared else T(m.i, _=[(1, 4), (2, 5)])
    m.add_price(m.bill, m.x, m.price, multiplier=k)
    m.quantity = m.x == [q, r]
    m.sum_bill = m.total == sigma(m.bill)
    m.cost = inf(m.total)
    solution = m.solve()
    point = (3,) if shared else (3, 4)
    values = m.eval(*point)
    accounts = [3 * k * q, (3 if shared else 4) * k * r]
    assert [values[c] for c in m.bill] == pytest.approx(accounts)
    assert values[m.total[0]] == pytest.approx(sum(accounts))
    assert solution.at(*point).objective == pytest.approx(sum(accounts))


@cases(n=size)
def test_t05_integer_policy_is_never_relaxed(n):
    m = Prg()
    m.i = I(size=n)
    m.x, m.t = V(m.i, itg=True), T(_=(1, 5))
    m.need = sigma(m.x) >= m.t
    m.cost = inf(sigma(m.x))
    with pytest.raises(ValueError):
        m.solve()
    assert not m.n_solutions


@cases(offset=number)
def test_t05_symbolic_price_blocks_compilation(offset):
    m = Prg()
    m.p, m.t, m.x = P(sym=True), T(_=(1, 4)), V()
    m.need = m.x >= m.p * m.t + offset
    with pytest.raises(SymbolicProgramError):
        _ = m.F
    assert not m.n_formulations
