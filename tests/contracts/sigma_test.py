"""S01-S04. Summation counts occurrences and binds one axis at a time."""

from itertools import product

import pytest
from hypothesis import example
from hypothesis import strategies as st

from gana import I, P, Prg, V, sigma
from gana.sets.function import F

from .cases import cases, columns, factor, number, rows, size


def sparse_grid(masks, hours, transpose=False, capacity=False):
    """Build the expected coordinates before staging the decision."""
    m = Prg()
    m.site = (
        I("north", "central", "south")
        if len(masks) == 3
        else I("north", "south")
    )
    m.h = I(size=hours)
    if capacity:
        m.cap = V(m.site)
    axes = (m.h, m.site) if transpose else (m.site, m.h)
    staged = V(*axes)
    keys = list(product(range(len(masks)), range(hours)))
    if transpose:
        keys.sort(key=lambda pair: pair[::-1])
    retained = []
    for i, h in keys:
        if masks[i] & (1 << h):
            retained.append((i, h))
        else:
            key = (m.site[i], m.h[h])
            del staged.map[key[::-1] if transpose else key]
    start = len(masks) if capacity else 0
    m.x = staged
    assert columns(m.x) == list(range(start, start + len(retained)))
    actual = [(m.site[i], m.h[h]) for i, h in retained]
    assert list(m.x.map) == [k[::-1] if transpose else k for k in actual]
    return m, retained


def subtotal(m, pairs, scale, offset, literal):
    terms = m.x
    if scale != 1:
        terms = (scale if literal else P(_=scale)) * terms
    if offset:
        terms = terms + (offset if literal else P(_=offset))
    m.limit = sigma(terms, m.h) <= 7
    sites = sorted({i for i, _ in pairs})
    expected = [[scale * int(i == s) for i, _ in pairs] for s in sites]
    bounds = [7 - offset * sum(i == s for i, _ in pairs) for s in sites]
    rows(m, expected, bounds)


def check_subset(mask, scale, offset, literal):
    masks = [(mask >> (2 * i)) & 3 for i in range(3)]
    m, pairs = sparse_grid(masks, 2)
    subtotal(m, pairs, scale, offset, literal)


@pytest.mark.parametrize("mask", range(1, 64))
@pytest.mark.parametrize("scale,offset", [(1, 0), (2, 0), (1, 1), (2, 1)])
def test_s01_s03_sparse_parameter_terms(mask, scale, offset):
    check_subset(mask, scale, offset, False)


@example(mask=35, scale=2, offset=1)
@cases(mask=st.integers(1, 63), scale=factor, offset=number)
def test_s03_generated_sparse_subtotals(mask, scale, offset):
    check_subset(mask, scale, offset, False)


@pytest.mark.parametrize("position", [0, 1])
@cases(n=size)
def test_s02_repeated_axis_binds_by_position(n, position):
    m = Prg()
    m.site = I(size=n)
    m.flow = V(m.site, m.site)
    total = sigma(m.flow, m.site, position=position)
    assert isinstance(total, F)
    m.limit = total <= 9
    pairs = list(product(range(n), repeat=2))
    expected = [[int(k[1 - position] == i) for k in pairs] for i in range(n)]
    rows(m, expected, [9] * n)


@cases(n=size, k=size, offset=number)
def test_s03_padded_and_cancelled_groups_remain(n, k, offset):
    m = Prg()
    m.site, m.h = I(size=n), I(size=k)
    m.x = V(m.site, m.h)
    shifted = m.h + k
    m.pad = sigma(2 * m.x(m.site, shifted) + offset, shifted) <= 7
    m.cancel = sigma(m.x - m.x, m.h) >= 1
    rows(m, [[0] * (n * k)] * (2 * n), [7 - k * offset] * n + [-1] * n)


@cases(n=size, k=size, scale=factor, offset=number)
def test_s04_p05_factor_only_invariant_weights(n, k, scale, offset):
    m = Prg()
    m.day, m.h = I(size=n), I(size=k)
    m.x = V(m.day, m.h)
    rates = [i + 2 for i in range(n)]
    weights = [j + 3 for j in range(k)]
    m.rate, m.weight = P(m.day, _=rates), P(m.h, _=weights)
    f = scale * m.x + offset
    m.inside = sigma(m.rate * f, m.h) <= 11
    m.outside = m.rate * sigma(f, m.h) <= 11
    m.hourly = sigma(m.weight * f, m.h) <= 11
    pairs = list(product(range(n), range(k)))
    daily = [
        [scale * r * int(i == s) for i, _ in pairs]
        for s, r in enumerate(rates)
    ]
    hourly = [
        [scale * weights[h] * int(i == s) for i, h in pairs] for s in range(n)
    ]
    b = [11 - k * offset * r for r in rates]
    rows(m, daily * 2 + hourly, b * 2 + [11 - offset * sum(weights)] * n)


@cases(n=size, k=size, offset=number)
def test_s04_constant_counts_once_per_term(n, k, offset):
    m = Prg()
    m.site, m.h = I(size=n), I(size=k)
    m.x = V(m.site, m.h)
    m.a = sigma(m.x - offset, m.h) <= 0
    m.b = sigma(m.x, m.h) - k * offset <= 0
    m.c = sigma(m.x, m.h) - offset <= 0
    block = [[int(j // k == i) for j in range(n * k)] for i in range(n)]
    rows(m, block * 3, [k * offset] * (2 * n) + [offset] * n)
