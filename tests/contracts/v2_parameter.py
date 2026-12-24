"""P01-P07. Acceptance criteria for validation and abstraction."""

import operator

import numpy as np
import pytest
from hypothesis import example
from hypothesis import strategies as st

from gana import I, P, Prg, V, inf, sigma
from gana.symbolic.errors import SymbolicProgramError

from .cases import cases, number, positive, rows, size, vector


@cases(values=vector)
def test_p01_assigned_symbol_is_not_an_abstract_declaration(values):
    m = Prg()
    m.i = I(size=len(values))
    with pytest.raises(ValueError):
        m.price = P(m.i, sym=True, _=values)
    assert not hasattr(m, "price") and m.n_parameter_sets == 0


@pytest.mark.parametrize(
    "bad,error",
    [
        ("3", TypeError),
        (None, TypeError),
        (np.nan, ValueError),
        (np.inf, ValueError),
        (-np.inf, ValueError),
    ],
)
@pytest.mark.parametrize("mode", ["create", "write"])
@cases(position=st.integers(0, 2), v=number)
def test_p02_p07_bad_batch_is_atomic(bad, error, mode, position, v):
    m = Prg()
    m.i = I(size=3)
    m.p = P(m.i, _=[2, 3, 4])
    incoming = [v, v + 1, v + 2]
    incoming[position] = bad
    with pytest.raises(error):
        if mode == "create":
            m.bad = P(m.i, _=incoming)
        else:
            m.p._[:] = incoming
    assert list(m.p) == list(m.p.map.values()) == [2, 3, 4]
    assert m.n_parameter_sets == 1 and not hasattr(m, "bad")


@pytest.mark.parametrize("form", [str, list, np.array])
@cases(v=positive)
def test_p02_strings_are_labels_only(form, v):
    m = Prg()
    m.axis = I(str(v))
    with pytest.raises(TypeError):
        m.bad = P(m.axis, _=form(str(v)))
    assert len(m.axis) == 1 and m.n_parameter_sets == 0


@pytest.mark.parametrize(
    "op,expected",
    [
        (lambda p: p - p, 0),
        (lambda p: p**0, 1),
    ],
)
@cases(n=size, scalar=number, broadcast=st.booleans())
def test_p03_constant_folding_keeps_the_domain(
    op, expected, n, scalar, broadcast
):
    m = Prg()
    m.h = I(size=n)
    m.p = P(m.h, _=scalar if broadcast else [scalar] * n)
    result = op(m.p)
    assert isinstance(result, P)
    assert list(result) == [expected] * n
    assert list(result.map) == [(h,) for h in m.h]


@pytest.mark.parametrize(
    "op",
    [
        operator.eq,
        operator.ne,
        operator.lt,
        operator.le,
        operator.gt,
        operator.ge,
    ],
)
@example(p=[1, 2, 3], q=[1, 4, 5])
@example(p=[1, 4], q=[2, 3])
@cases(p=vector, q=vector)
def test_p04_numerical_relations_and_quantifiers(op, p, q):
    m = Prg()
    m.a, m.b = P(_=p), P(_=q)
    if len(p) != len(q):
        with pytest.raises(ValueError):
            op(m.a, m.b)
        return
    truth = [op(a, b) for a, b in zip(p, q)]
    assert op(m.a, m.b) is (any(truth) if op is operator.ne else all(truth))
    for quantifier in (any, all):
        check = getattr(m.a, f"is_{quantifier.__name__}_{op.__name__}")
        assert check(m.b) is quantifier(truth)


@example(values=[])
@example(values=[0, -1, 2])
@cases(values=st.lists(number, max_size=6))
def test_p04_signs_follow_effective_values(values):
    m = Prg()
    m.i = I(size=len(values))
    m.p = P(m.i, _=values)
    for p, data in [(m.p, values), (-m.p, [-v for v in values])]:
        for kind, op in [
            ("neg", operator.lt),
            ("pos", operator.gt),
            ("zero", operator.eq),
        ]:
            truth = [op(v, 0) for v in data]
            assert getattr(p, f"is_any_{kind}")() is any(truth)
            assert getattr(p, f"is_all_{kind}")() is (
                bool(data) and all(truth)
            )
        assert p.is_all_nonneg() is (bool(data) and min(data) >= 0)
        assert p.is_all_nonpos() is (bool(data) and max(data) <= 0)


def orders(prices=None):
    m = Prg()
    m.h = I(size=3)
    m.p = P(m.h, sym=prices is None, _=prices)
    m.x = V(m.h)
    m.cap = m.x <= 4
    m.demand = sigma(m.x) == 9
    m.bill = inf(sigma(m.p * m.x) + 1)
    return m


@pytest.mark.parametrize("in_place", [True, False])
@example(prices=[2, 5, 3])
@cases(prices=st.lists(positive, min_size=3, max_size=3))
def test_p06_complete_instantiation_matches_numeric_model(prices, in_place):
    source = orders()
    if in_place:
        source.p.instantiate(_=prices)
        instance = source
    else:
        instance = source.instantiate(p=prices)
        assert source.is_symbolic and instance is not source
        with pytest.raises(SymbolicProgramError):
            source.opt()
    numeric = orders(prices)
    rows(instance, numeric.A, numeric.B)
    assert instance.C == numeric.C == prices
    assert instance.bill.constant == numeric.bill.constant == 1
    instance.opt()
    a, b, c = sorted(prices)
    assert instance.obj() == 4 * a + 4 * b + c + 1
    values = instance.x.output(aslist=True)
    assert sum(values) == 9 and all(0 <= v <= 4 for v in values)
    assert sum(v * p for v, p in zip(values, prices)) + 1 == instance.obj()


@cases(v=number)
def test_p06_failed_batch_preserves_every_symbol(v):
    m = orders()
    m.other = P(sym=True)
    with pytest.raises(ValueError):
        m.instantiate(other=v, p=[v, v])
    assert m.other.sym and m.p.sym and m.is_symbolic
    assert not m.n_formulations and not m.n_solutions
