"""A deferred parameter must bind to the same keys as a numeric table."""

import pytest

from gana import I, P, Prg, V


@pytest.mark.parametrize("parameter_first", [False, True])
def test_c01_bind_permuted_limits(parameter_first):
    m = Prg()
    m.site, m.hour = I(size=2), I(size=3)
    m.x = V(m.site, m.hour)
    m.cap = P(m.hour, m.site, sym=True)
    m.limit = m.cap >= m.x if parameter_first else m.x <= m.cap
    bound = m.instantiate(cap=[1, 2, 3, 4, 5, 6])
    assert bound.B == [1, 3, 5, 2, 4, 6]
    assert bound.A == [[int(i == j) for i in range(6)] for j in range(6)]
    assert m.is_symbolic
