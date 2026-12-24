"""Editing a coefficient must preserve normalization for untouched rows."""

import pytest

from gana import I, Prg, V, sigma


@pytest.mark.parametrize("summed", [False, True])
def test_partial_projection_survives_scalar_edits(summed):
    """Keep shared metadata until every sibling has been read or replayed."""
    p = Prg()
    p.site, p.hour = I(size=8), I(size=1)
    p.x, p.y = V(p.site, p.hour), V(p.site, p.hour)
    pair = p.x + p.y
    p.limit = (sigma(pair, p.hour) if summed else pair) <= 5
    first = p.limit[0]
    alias = first.A
    links = p.x[0].cons_by
    second = p.limit[1]
    owner = p.limit.function
    plan = owner._native_row_renderer
    with pytest.raises(TypeError):
        alias[1] = 4
    with pytest.raises(TypeError):
        second.A[0] = -2
    assert owner._native_row_renderer is plan
    assert p.limit[0] is first and first.A is alias
    assert p.x[0].cons_by is links
    assert p.limit[2].A == [1, 1]
    assert owner._native_row_renderer is plan
    assert set(owner._native_rows) == {0, 1, 2}
    assert owner._native_batch.coefficients(0) == [1, 1]
    for i, a, b in [(0, 1, 4), (1, -2, 1)]:
        row = a * p.x(p.site[i], p.hour) + b * p.y(p.site[i], p.hour)
        p.limit |= (sigma(row, p.hour) if summed else row) <= 5
    owner = p.limit.function
    assert owner._native_batch.coefficients(0) == [1, 4]
    assert owner._native_batch.coefficients(1) == [-2, 1]
    assert p.limit[3].A == [1, 1]
    with pytest.raises(TypeError):
        alias[:1] = [3]
    row = 3 * p.x(p.site[0], p.hour) + 4 * p.y(p.site[0], p.hour)
    p.limit |= (sigma(row, p.hour) if summed else row) <= 5
    owner = p.limit.function
    assert "_legacy_cache" not in vars(owner)
    assert owner._native_batch.coefficients(0) == [3, 4]
    owner._materialize()
    assert "_native_row_renderer" not in vars(owner)
    assert p.limit[0].A == [3, 4]
    assert p.limit[1].A == [-2, 1]
    assert p.limit[7].A == [1, 1]
