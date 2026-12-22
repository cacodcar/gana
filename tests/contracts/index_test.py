"""I01-I06. Keys, positions and owners are independent observations."""

from itertools import product

import pytest
from hypothesis import example
from hypothesis import strategies as st

from gana import I, P, Prg, V

from .cases import cases, columns, labels, number, size, step

names = st.lists(labels, min_size=1, unique=True)


@cases(start=number, n=size)
def test_i01_declared_order_and_scalar(start, n):
    m = Prg()
    m.h = I(size=n, start=start)
    m.empty = I()
    m.scalar, m.none = V(), V(m.empty)
    assert [i.name for i in m.h] == [f"h[{start + k}]" for k in range(n)]
    assert len(m.empty) == len(m.none) == 0
    assert columns(m.scalar) == [0]
    with pytest.raises(ValueError):
        I("north", size=n)


@cases(left=names, right=names, stride=step)
def test_i02_shared_members_and_slices(left, right, stride):
    m = Prg()
    m.left, m.right = I(*left), I(*right)
    for name in set(left) & set(right):
        member = getattr(m, name)
        assert member is m.left[left.index(name)] is m.right[right.index(name)]
        assert member.parent == [m.left, m.right]
        assert member.pos == [left.index(name), right.index(name)]
    assert list(m.left[::stride]) == list(m.left)[::stride]
    assert list(m.left[:0]) == []
    assert m.left[-1] is getattr(m, left[-1])
    with pytest.raises(IndexError):
        _ = m.left[len(left)]
    with pytest.raises(ValueError):
        _ = m.left + 1


@example(left=["central", "east"], right=["east", "west"])
@cases(left=names, right=names)
def test_i03_stable_set_algebra(left, right):
    m = Prg()
    m.left, m.right = I(*left), I(*right)
    m.both = m.left & m.right
    m.either = m.left | m.right
    m.only = m.left - m.right
    m.exclusive = m.left ^ m.right
    unique_left = [a for a in left if a not in right]
    unique_right = [a for a in right if a not in left]
    for axis, expected in (
        (m.both, [a for a in left if a in right]),
        (m.either, left + unique_right),
        (m.only, unique_left),
        (m.exclusive, unique_left + unique_right),
    ):
        assert len(axis) == len(expected)
        assert all(obj is getattr(m, k) for obj, k in zip(axis, expected))
    assert (m.left * m.right) * m.left == m.left * (m.right * m.left)
    assert m.left * m.right * m.left == (m.left, m.right, m.left)


@example(n=1, stride=1, shift=0)
@example(n=2, stride=1, shift=2)
@example(n=4, stride=1, shift=-4)
@example(n=3, stride=-1, shift=1)
@cases(n=size, stride=step, shift=st.integers(-7, 7))
def test_i04_shift_uses_selected_order(n, stride, shift):
    m = Prg()
    m.h = I(size=n)
    members = list(m.h)
    for window, items in ((m.h, members), (m.h[::stride], members[::stride])):
        width = len(items)
        for k in {shift, 0, 1, -1, n, -n, n + 1, -n - 1, width, -width}:
            expected = [
                items[j] if 0 <= j < width else None
                for j in range(k, k + width)
            ]
            assert list(window + k) == list(window - (-k)) == expected
    assert m.h[0] - 1 is None
    assert list(m.h[:1] - 1) == [None]


@cases(n=size, k=size)
def test_i06_ordered_products_and_atomic_decision_keys(n, k):
    m = Prg()
    m.i, m.j = I(size=n), I(size=k)
    m.x = V(m.i, m.i)
    m.y = V(m.j, m.i)
    assert list(m.x.map) == list(product(m.i, repeat=2))
    assert list(m.y.map) == list(product(m.j, m.i))
    m.price = P(m.x, _=2)
    assert len(m.price.map) == 1
    assert next(iter(m.price.map))[0] is m.x
    assert columns(m.y) == list(range(n * n, n * n + k * n))
