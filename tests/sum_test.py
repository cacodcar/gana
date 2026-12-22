"""Check the actual decision identities in every group of a partial sum."""

import numpy as np
from hypothesis import example
from hypothesis import strategies as st

from src.gana import I, Prg, V, sigma

from .contracts.cases import cases


def check_groups(total, variable, grid, axis):
    """Move the summed coordinate last, keeping the other axes in order."""
    expected = np.moveaxis(grid, axis, -1).reshape(-1, grid.shape[axis])
    terms = total.variables
    assert (len(total), len(terms)) == expected.shape
    for row, columns in enumerate(expected):
        for term, column in zip(terms, columns, strict=True):
            assert term[row] is variable[int(column)]


@example(a=5, b=5, c=5)
@example(a=2, b=4, c=3)
@cases(
    budget=12, a=st.integers(2, 5), b=st.integers(2, 5), c=st.integers(2, 5)
)
def test_sigma(a, b, c):
    p = Prg()
    p.i, p.j, p.k = I(size=a), I(size=b), I(size=c)
    p.v, p.w = V(p.i, p.j, p.k), V(p.i)
    grid = np.arange(a * b * c).reshape(a, b, c)
    for axis, index in enumerate((p.i, p.j, p.k)):
        total = sigma(p.v, index)
        check_groups(total, p.v, grid, axis)
    selected = p.v(p.i, p.j[:3], p.k)
    check_groups(sigma(selected, p.k), p.v, grid[:, :3], 2)
    check_groups(sigma(p.w, p.i), p.w, np.arange(a), 0)
