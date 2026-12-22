"""P01-P07. Compare ordered values, coordinate maps and captured data."""

import operator
from itertools import product
from math import copysign

import numpy as np
import pytest
from hypothesis import example
from hypothesis import strategies as st

from gana import I, P, Prg, V, inf
from gana.symbolic.errors import SymbolicProgramError

from .cases import cases, factor, number, size, step, vector, workspace

arithmetic = (
    operator.add,
    operator.sub,
    operator.mul,
    operator.truediv,
    operator.floordiv,
    operator.mod,
)


@cases(values=vector)
def test_p01_scalar_broadcast_and_collection(values):
    m = Prg()
    m.i, m.empty = I(size=len(values)), I()
    m.blank = P(m.empty, _=[])
    assert not list(m.blank)
    m.p = P(m.i, _=values, tag="USD")
    m.c = P(m.i, _=values[0])
    assert float(P(_=values[0])) == values[0]
    assert list(m.c) == [values[0]] * len(values)
    negated = -m.p
    assert list(m.p) == list(-negated) == values
    assert list(-m.p) == [-v for v in values]
    assert list(abs(m.p)) == list(map(abs, values))
    assert list(+m.p) == values
    assert m.p.tag == "USD"


@cases(n=size, k=size, transpose=st.booleans())
def test_p02_cartesian_values(n, k, transpose):
    m = Prg()
    m.i, m.j = I(size=n), I(size=k)
    axes = (m.j, m.i) if transpose else (m.i, m.j)
    data = list(range(-3, n * k - 3))
    m.p = P(*axes, _=np.array(data))
    keys = list(product(*axes))
    assert list(m.p.map) == keys
    assert [m.p.map[key] for key in keys] == data
    assert m.p.A == [[v] for v in data]
    assert list(m.p(*axes)) == data
    with pytest.raises(ValueError):
        m.bad = P(*axes, _=[*data, 1])
    assert not hasattr(m, "bad")
    assert list(m.p) == data


@cases(sign=st.sampled_from([-0.0, 0.0]), n=size)
def test_p02_signed_zero(sign, n):
    m = Prg()
    m.i = I(size=n)
    m.p = P(m.i, _=[sign] * n)
    assert [copysign(1, v) for v in m.p] == [copysign(1, sign)] * n


@pytest.mark.parametrize("op", arithmetic)
@cases(values=vector, divisor=factor, stride=step)
def test_p03_p05_selection_commutes_with_arithmetic(
    op, values, divisor, stride
):
    m = Prg()
    m.h = I(size=len(values))
    denominators = [divisor * (-1) ** i for i in range(len(values))]
    m.p, m.q = P(m.h, _=values), P(m.h, _=denominators)
    window = m.h[::stride]
    expected = [op(a, b) for a, b in zip(values, denominators)][::stride]
    before = op(m.p, m.q)(window)
    after = op(m.p(window), m.q(window))
    assert list(before) == list(after) == expected
    assert list(before.map) == list(after.map) == [(k,) for k in window]
    assert list(op(divisor, m.q)) == [op(divisor, d) for d in denominators]
    assert list(m.p) == values
    assert list(m.q) == denominators


@pytest.mark.parametrize("op", arithmetic[-3:])
@example(values=[2, 0, 4], numerator=8)
@cases(values=st.permutations([0, 2, -4]), numerator=number)
def test_p03_only_selected_denominators_count(op, values, numerator):
    m = Prg()
    m.h = I(size=3)
    m.p = P(m.h, _=values)
    for i, d in enumerate(values):
        end = i + 1
        selected = m.p(m.h[i:end])
        if d:
            assert list(op(numerator, selected)) == [op(numerator, d)]
        else:
            with pytest.raises(ZeroDivisionError):
                op(numerator, selected)
    with pytest.raises(ZeroDivisionError):
        op(numerator, m.p)
    assert list(m.p) == values


@cases(values=vector, scalar=factor)
def test_p03_euclidean_identity_and_distributivity(values, scalar):
    m = Prg()
    m.h = I(size=len(values))
    m.p = P(m.h, _=values)
    q = m.p // scalar
    r = m.p % scalar
    assert list(q * scalar + r) == values
    assert list(m.p + m.p) == list(2 * m.p) == [2 * v for v in values]
    assert list(m.p * (m.p + scalar)) == list(m.p * m.p + m.p * scalar)
    assert list(m.p**2) == [v * v for v in values]


@cases(values=vector, stride=step)
def test_p05_positional_pairing_and_nested_selection(values, stride):
    m = Prg()
    m.h = I(size=len(values))
    other = list(range(1, len(values) + 1))
    m.p, m.q = P(m.h, _=values), P(m.h, _=other)
    assert m.p() is m.p and m.p(m.h) is m.p
    assert list(m.p + m.q(m.h[::-1])) == [
        a + b for a, b in zip(values, reversed(other))
    ]
    view = m.h[::stride]
    assert list(m.p(view)(view[::-1])) == values[::stride][::-1]
    assert m.p[-1] == values[-1]
    with pytest.raises(IndexError):
        _ = m.p[len(values)]


@pytest.mark.parametrize("action", ["A", "opt", "lp", "mps"])
@cases(n=size, action_offset=number)
def test_p06_symbolic_rows_block_numeric_actions(action, n, action_offset):
    m = Prg(name="guard")
    m.i = I(size=n)
    m.x, m.p = V(m.i), P(m.i, sym=True)
    m.cap = m.x <= m.p(m.i[::-1]) + action_offset
    m.cost = inf(m.x[0])
    assert m.is_symbolic and m.cap.latex()
    with workspace() as folder:
        path = folder / f"guard.{action}"
        path.write_bytes(b"original")
        with pytest.raises(SymbolicProgramError):
            if action == "A":
                _ = m.A
            else:
                getattr(m, action)()
        assert path.read_bytes() == b"original"
    assert m.n_solutions == m.n_formulations == 0


@cases(values=vector, replacement=number)
def test_p07_sequence_and_map_writes_preserve_snapshots(values, replacement):
    m = Prg()
    m.h = I(size=len(values))
    m.p = P(m.h, _=values)
    m.x = V(m.h)
    m.old = m.x <= m.p
    old = m.p(m.h[::-1])
    m.p._[0] = replacement
    assert m.p.map[m.h[0],] == replacement
    m.p.map[m.h[-1],] = replacement + 1
    expected = values.copy()
    expected[0], expected[-1] = replacement, replacement + 1
    assert list(m.p) == expected
    assert list(old) == values[::-1]
    m.new = m.x <= m.p
    assert m.B == values + expected
