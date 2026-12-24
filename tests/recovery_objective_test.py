"""Recovery after replacing the objective of a packed reduction."""

import pytest

from gana import I, P, Prg, V, inf


def test_recover_after_restoring_scalar_objective():
    """A zero parameter and an implicit zero give the same objective."""
    m = Prg()
    m.i = I(size=8193)  # Keep the balance rows packed during reduction.
    m.x, m.y = V(m.i), V()
    m.balance = m.x + m.y >= 4
    m.zero = P(_=0.0)
    m.cost = inf(m.y - m.zero)
    r = m.crumple()
    values = [4] * len(m.i) + [0]
    expected = r.recover(values)

    r.cost = inf(2 * r.y)
    with pytest.raises(ValueError, match="Reduced formulation has changed"):
        r.recover(values)
    r.cost = inf(r.y + 1e-20)
    with pytest.raises(ValueError, match="Reduced formulation has changed"):
        r.recover(values)

    r.cost = inf(r.y)
    assert r.recover(values) == expected
    with pytest.raises(TypeError):
        r.cost.constant = -0.0
    r.cost = inf(r.y - 0.0)
    assert r.recover(values) == expected

    with pytest.raises(TypeError):
        r.effective_bounds.lower[0] = 1
    r.x_lb = r.x(r.i[0]) >= 1
    with pytest.raises(ValueError, match="Reduced formulation has changed"):
        r.recover(values)
