"""Small exact inputs and independent checks shared by the contracts."""

import os
from contextlib import chdir, contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory

from hypothesis import given, settings
from hypothesis import strategies as st

size = st.integers(1, 6)
number = st.integers(-8, 8)
positive = st.integers(1, 8)
factor = st.sampled_from([-4, -2, -1, 1, 2, 4])
step = st.sampled_from([1, -1, 2, -2])
vector = st.lists(number, min_size=1, max_size=6)
labels = st.sampled_from(["north", "west", "south", "east", "central"])
examples = int(os.environ.get("GANA_EXAMPLES", "24"))


def cases(*, budget=examples, **strategies):
    """Scale only this suite. Keep example replay, generation and shrinking."""

    def decorate(test):
        return settings(max_examples=budget, deadline=None, print_blob=True)(
            given(**strategies)(test)
        )

    return decorate


@contextmanager
def workspace():
    """Use a fresh export directory on every draw, including shrink steps."""
    with TemporaryDirectory() as folder, chdir(folder):
        yield Path(folder)


def rows(m, coefficients, rhs, theta=None):
    """Compare both public matrix representations with the same reference."""
    assert m.A == coefficients
    assert m.A_sparse.shape == (len(coefficients), m.n_variables)
    assert m.A_sparse.toarray().tolist() == coefficients
    assert m.B == rhs
    if theta is not None:
        assert m.F == theta


def basis(width, column, value=1):
    return [value if j == column else 0 for j in range(width)]


def columns(members):
    return [None if x is None else x.n for x in members]
