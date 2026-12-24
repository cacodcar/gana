"""P05, S03, S04. The complete mask grid also runs in standalone Rust."""

import pytest

from gana import P, sigma

from .cases import rows
from .sigma_test import sparse_grid


@pytest.mark.parametrize("transpose", [False, True])
def test_p05_s03_s04_weighted_offsets_with_missing_sites(transpose):
    """A missing hour contributes neither a coefficient nor a fixed charge."""
    for mask in range(1, 64):
        masks = [(mask >> (2 * site)) & 3 for site in range(3)]
        model, pairs = sparse_grid(masks, 2, transpose=transpose)
        model.rate = P(model.h, _=[2, 5])
        model.limit = sigma(model.rate * (model.x + 1), model.h) <= 11
        expected = [
            [[2, 5][h] if i == s else 0 for i, h in pairs]
            for s in range(3)
            if masks[s]
        ]
        rows(model, expected, [11 - sum(row) for row in expected])
