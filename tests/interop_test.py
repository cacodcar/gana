"""Explicit conversion never declares or registers anything."""

import pytest

from src.gana import I, Prg, V, as_gana, validate_same_program


def test_identity_and_ownership():
    p, q = Prg(), Prg()
    p.i = I("a", "b")
    p.x = V(p.i)
    q.y = V()
    before = p.n_variables, p.n_constraints, p.n_solutions
    values = (p.x, p.x(p.a), p.x[0], 2 * p.x)
    for value in values:
        assert as_gana(value) is value
    validate_same_program(*values)
    with pytest.raises(ValueError, match="program"):
        validate_same_program(p.x(p.a), q.y)
    with pytest.raises(ValueError, match="bound"):
        as_gana(V())
    assert before == (p.n_variables, p.n_constraints, p.n_solutions)


def test_hook():
    p = Prg()
    p.x = V()
    calls = []

    class Wrapper:
        def __gana__(self):
            calls.append(1)
            return p.x

    class Passive:
        def __getattr__(self, name):
            raise AssertionError(name)

    class Recursive:
        def __gana__(self):
            return self

    class Broken:
        def __gana__(self):
            raise RuntimeError("broken")

    assert as_gana(Wrapper()) is p.x
    assert calls == [1]
    for value in (Passive(), Recursive()):
        with pytest.raises(TypeError):
            as_gana(value)
    with pytest.raises(RuntimeError, match="broken"):
        as_gana(Broken())
