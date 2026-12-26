"""Independent equations for operand-local shifts and shared projections."""

import pytest

from gana import I, P, Prg, V, inf, sigma
from gana.backends.native import algebra
from gana.indexing.coordinates import Positions
from gana.indexing.ordered import OrderedFamily
from gana.sets import rows


def forbidden(*args, **kwargs):
    """Catch Python reconstruction of a numerical result."""
    message = "Python bulk reconstruction"
    raise AssertionError(message)


def test_reordered_input_without_python_rows(monkeypatch):
    """Each grade and hour uses one source twice, once for each site."""
    p = Prg()
    p.site, p.hour, p.grade = I(size=2), I(size=3), I(size=2)
    p.stock = V(p.site, p.hour, p.grade)
    p.made = V(p.grade, p.hour)
    p.price = P(p.grade, p.hour, _=[2, 3, 5, 7, 11, 13])
    with monkeypatch.context() as guard:
        guard.setattr(OrderedFamily, "member", forbidden)
        guard.setattr(Positions, "__iter__", forbidden)
        guard.setattr(algebra, "shared_projection", forbidden)
        guard.setattr(rows, "_groups", forbidden)
        with pytest.raises(AssertionError, match="Python bulk"):
            _ = p.hour[0]
        lag = p.stock(p.site, p.hour - 1, p.grade)
        available = lag + p.made
        total = sigma(available, p.site)
        p.balance = p.stock == available
        p.cost = inf(sigma(p.price * total))
        matrix = p.A_sparse.toarray()
    assert (p.hour - 1)[2] is p.hour[1]
    for i, column in enumerate([12, 15, 13, 16, 14, 17] * 2):
        expected = {i: 1, column: -1}
        if i % 6 >= 2:
            expected[i - 2] = -1
        assert matrix[i].tolist() == [expected.get(j, 0) for j in range(18)]
    assert [r.matrix for r in total] == [
        {12: 2},
        {15: 2},
        {0: 1, 6: 1, 13: 2},
        {1: 1, 7: 1, 16: 2},
        {2: 1, 8: 1, 14: 2},
        {3: 1, 9: 1, 17: 2},
    ]


def test_sparse_holes_absent_site_and_missing_price(monkeypatch):
    """Only five rows exist. The middle site has no observations."""
    p = Prg()
    p.site, p.hour = I(size=3), I(size=3)
    staged = V(p.site, p.hour)
    for site, hour in [(0, 1), (1, 0), (1, 1), (1, 2)]:
        del staged.map[p.site[site], p.hour[hour]]
    p.stock = staged
    p.made = V(p.hour)
    p.price = P(p.hour, _=[2, 3, 5])
    p.short = P(p.hour[:2], _=[2, 3])
    with monkeypatch.context() as guard:
        guard.setattr(Positions, "__iter__", forbidden)
        guard.setattr(OrderedFamily, "member", forbidden)
        combined = p.price * (p.stock + p.made)
        totals = sigma(combined, p.hour)
        grand = sigma(totals)
        with pytest.raises(ValueError, match="missing a required"):
            _ = p.short * p.stock
    assert [row.matrix for row in totals] == [
        {0: 2, 1: 5, 5: 2, 7: 5},
        {2: 2, 3: 3, 4: 5, 5: 2, 6: 3, 7: 5},
    ]
    assert grand[0].matrix == {0: 2, 1: 5, 2: 2, 3: 3, 4: 5, 5: 4, 6: 3, 7: 10}


@pytest.mark.parametrize(
    ("steps", "expected"),
    [
        ((-1, 1), (0, 1, 2, None)),
        ((1, -1), (None, 1, 2, 3)),
        ((-2, 1, 1), (0, 1, None, None)),
        ((10**40,), (None,) * 4),
        ((-(10**40),), (None,) * 4),
    ],
)
def test_composed_shifts_keep_intermediate_padding(
    monkeypatch, steps, expected
):
    p = Prg()
    p.hour = I(size=4)
    p.stock = V(p.hour)
    with monkeypatch.context() as guard:
        guard.setattr(OrderedFamily, "member", forbidden)
        guard.setattr(Positions, "__iter__", forbidden)
        axis = p.hour
        for step in steps:
            axis = axis.step(step)
        selected = p.stock(axis)
        total = sigma(selected)
        p.limit = total <= 10
        matrix = p.A_sparse.toarray()
    assert list(axis) == [None if n is None else p.hour[n] for n in expected]
    assert matrix.tolist() == [[expected.count(n) for n in range(4)]]
