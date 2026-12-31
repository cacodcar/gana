"""Compose a newly requested cycle with earlier saved padded selections."""

import pytest

from gana import I, Prg, V

from .objective_copy_test import roundtrip


@pytest.mark.parametrize(
    ("offsets", "expected"),
    [
        (-1, [0, 1, 2, 3, None]),
        ((-1, 2), [2, 3, 4, None, None]),
    ],
)
def test_cycle_after_reopening_a_padded_selection(offsets, expected):
    """Gana 2.2 stored a single integer or a tuple in lookup order."""
    p = Prg()
    p.h = I(size=5)
    p.x = V(p.h)
    saved = p.h - 1 if offsets == -1 else (p.h + 2) - 1
    saved._shift = (saved._shift[0], offsets)
    model, old = roundtrip((p, saved), "pickle")
    cycle = old.step(1, cyclic=True)
    rows = 2 * model.x(cycle)
    assert [row.matrix for row in rows] == [
        {} if i is None else {i: 2} for i in expected
    ]
    assert list(cycle) == [None if i is None else model.h[i] for i in expected]
