"""Parameter tests"""

import math

import pytest
from hypothesis import given
from hypothesis import strategies as st

from src.gana.block.program import Prg
from src.gana.sets.cases import PCase
from src.gana.sets.index import I
from src.gana.sets.parameter import P


@pytest.fixture()
def p():
    _p = Prg()
    _p.i = I(size=3)
    _p.p2 = P(_p.i, _=5)
    _p.p3 = P(_p.i, _=[1, 2, 3])
    _p.p4 = P(_p.i, _=[-3, 1, 0])
    _p.p5 = _p.p3 + _p.p4
    _p.p6 = _p.p3 - _p.p4
    _p.p7 = _p.p3 * _p.p4
    _p.p8 = _p.p4 / _p.p3
    _p.p9 = P(_p.i, _=10)
    _p.p10 = P(_p.i, _=-5)
    _p.p11 = _p.p2 + _p.p9
    _p.p12 = _p.p2 - _p.p9
    _p.p13 = _p.p2 * _p.p9
    _p.p14 = _p.p2 / _p.p9
    _p.p15 = _p.p2 + _p.p10
    _p.p16 = _p.p2 - _p.p10
    _p.p17 = _p.p2 * _p.p10
    _p.p18 = _p.p2 / _p.p10
    _p.p19 = -_p.p3
    return _p


def test_parameter(p):
    with pytest.raises(ValueError):
        p.p5 = P(p.i, _=[4, 5, 6, 7])
    assert p.p2._ == [5, 5, 5]
    assert p.p2.case == PCase.NUM
    assert p.p2.index == (p.i,)
    for result, expected in (
        (p.p3, [1, 2, 3]),
        (p.p5, [-2, 3, 3]),
        (p.p6, [4, 1, 3]),
        (p.p7, [-3, 2, 0]),
        (p.p8, [-3, 0.5, 0.0]),
    ):
        assert result._ == expected
        assert result.case == PCase.SET
    for result, value in (
        (p.p11, 15.0),
        (p.p12, -5.0),
        (p.p13, 50.0),
        (p.p14, 0.5),
        (p.p16, 10.0),
        (p.p17, -25.0),
        (p.p18, -1.0),
    ):
        assert result._ == [value] * 3
        assert result.name == str(value)
        assert result.case == (PCase.NUM if value > 0 else PCase.NEGNUM)
    assert p.p15 == 0
    assert p.p19._ == [-1, -2, -3]
    assert p.p19.case == PCase.NEGSET


same_size_lists = st.integers(min_value=1, max_value=100).flatmap(
    lambda x: st.tuples(
        st.lists(
            st.floats(max_value=10**9),
            min_size=x,
            max_size=x,
        ),
        st.lists(
            st.floats(min_value=1, max_value=10**9),
            min_size=x,
            max_size=x,
        ),
        st.lists(
            st.floats(min_value=0, max_value=10),
            min_size=x,
            max_size=x,
        ),
        st.just(x),
    ),
)


@given(same_size_lists)
def test_pset_operations(data):
    a, b, c, x = data
    p = Prg()
    p.i = I(size=x)
    if not all(map(math.isfinite, a)):
        with pytest.raises(ValueError):
            p.a = P(p.i, _=a)
        assert p.n_parameter_sets == 0
        return
    p.a = P(p.i, _=a)
    p.b = P(p.i, _=b)
    p.c = P(p.i, _=c)

    # sanity check
    assert len(a) == len(b) == x
    p.add = p.a + p.b
    assert p.add._ == [a[i] + b[i] for i in range(x)]
    p.sub = p.a - p.b
    assert p.sub._ == [a[i] - b[i] for i in range(x)]
    products = [a[i] * b[i] for i in range(x)]
    if all(map(math.isfinite, products)):
        p.mul = p.a * p.b
        assert p.mul._ == products
    else:
        with pytest.raises(ValueError):
            p.mul = p.a * p.b
        assert "mul" not in p.names
    p.div = p.a / p.b
    assert p.div._ == [a[i] / b[i] for i in range(x)]
    p.mod = p.a % p.b

    if not any(math.isnan(x) for x in p.mod._):
        assert p.mod._ == [a[i] % b[i] for i in range(x)]

    p.pow = p.b**p.c
    assert p.pow._ == [b[i] ** c[i] for i in range(x)]
    p.neg = -p.a
    assert p.neg._ == [-a[i] for i in range(x)]
    p.abs = abs(p.a)
    assert p.abs._ == [abs(a[i]) for i in range(x)]
    p.floor = p.a // p.b
    if not any(math.isnan(x) for x in p.floor._):
        assert p.floor._ == [math.floor(a[i] // b[i]) for i in range(x)]


@given(
    st.floats(allow_nan=False, allow_infinity=False),
    st.floats(
        allow_nan=False,
        allow_infinity=False,
        min_value=1,
        max_value=10**9,
    ),
    st.integers(min_value=1, max_value=50),
)
def test_pnum_operations(a, b, x):
    p = Prg()
    p.i = I(size=x)
    p.a = P(p.i, _=a)
    p.b = P(p.i, _=b)

    # sanity check
    assert all(math.isclose(v, a, rel_tol=1e-9, abs_tol=0.0) for v in p.a._)
    assert all(math.isclose(v, b, rel_tol=1e-9, abs_tol=0.0) for v in p.b._)

    p.add = p.a + p.b
    if a == -b:
        assert p.add == 0
    else:
        assert all(
            math.isclose(v, a + b, rel_tol=1e-9, abs_tol=0.0) for v in p.add._
        )

    p.sub = p.a - p.b
    if a == b:
        assert p.sub == 0
    else:
        assert all(
            math.isclose(v, a - b, rel_tol=1e-9, abs_tol=0.0) for v in p.sub._
        )

    if math.isfinite(a * b):
        p.mul = p.a * p.b
        assert isinstance(p.mul, P)
        assert all(
            math.isclose(v, a * b, rel_tol=1e-9, abs_tol=0.0) for v in p.mul._
        )
    else:
        with pytest.raises(ValueError):
            p.mul = p.a * p.b
        assert "mul" not in p.names

    p.div = p.a / p.b
    if a == b:
        assert p.div == 1
    else:
        assert isinstance(p.div, P)
        assert all(
            math.isclose(v, a / b, rel_tol=1e-9, abs_tol=0.0) for v in p.div._
        )


@given(
    st.lists(
        st.floats(
            min_value=-(10**9),
            max_value=10**9,
            allow_nan=False,
            allow_infinity=False,
        ),
        min_size=1,
        max_size=100,
    ),
    st.floats(
        allow_nan=False,
        allow_infinity=False,
        min_value=1,
        max_value=10**9,
    ),
)
def test_p_operations(a, b):
    p = Prg()
    p.i = I(size=len(a))
    p.a = P(p.i, _=a)
    p.b = P(p.i, _=b)

    assert len(a) == len(p.a._) == len(p.b._)
    p.add = p.a + p.b
    p.sub = p.a - p.b
    p.mul = p.a * p.b
    p.div = p.a / p.b
    for result, expected in (
        (p.add, [v + b for v in a]),
        (p.sub, [v - b for v in a]),
        (p.mul, [v * b for v in a]),
        (p.div, [v / b for v in a]),
    ):
        assert all(
            math.isclose(x, y, rel_tol=1e-9, abs_tol=0.0)
            for x, y in zip(result._, expected, strict=True)
        )


# Pytest runs these with its seed, health checks and automatic profiler.
# Direct calls are only for explicit script execution, never module collection.
if __name__ == "__main__":
    test_pset_operations()
    test_pnum_operations()
    test_p_operations()
