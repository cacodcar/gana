"""All active owners must agree before an expression crosses the API."""

import pytest

from gana import I, P, Prg, T, V, as_gana, inf, validate_same_program


def test_foreign_operands_leave_objective_and_solution_intact(
    tmp_path, monkeypatch
):
    monkeypatch.chdir(tmp_path)
    p, q = Prg(), Prg()
    p.x, q.y = V(), V()
    q.price = P(sym=True)
    q.limit = T(_=[(0, 4)])
    p.floor = p.x >= 2
    p.goal = inf(3 * p.x)
    p.opt(using="highs")
    goal = p.goal
    for mixed in (p.x + q.y, p.x + q.limit, q.price * p.x, p.x + q.price):
        with pytest.raises(ValueError, match="program"):
            as_gana(mixed)
    assert as_gana(p.x) is p.x
    assert as_gana(goal.function) is goal.function
    assert p.goal is goal
    assert p.obj() == pytest.approx(6)
    assert (p.n_variables, p.n_constraints, p.n_solutions) == (1, 1, 1)


def test_replaced_owner_and_invalid_inputs():
    p = Prg(overwrite=True)
    p.x = V()
    old = 2 * p.x
    with pytest.warns(UserWarning, match="overwritten"):
        p.x = V()
    with pytest.raises(ValueError, match="replac"):
        validate_same_program(old)
    with pytest.raises(TypeError, match="expression"):
        validate_same_program(1)


def test_missing_member_is_not_bound():
    p = Prg()
    p.i, p.j = I("a", "b"), I("c")
    p.x = V(p.i)
    missing = p.x(p.c)
    assert missing[0] is None
    with pytest.raises(ValueError, match="bound"):
        as_gana(missing)
    assert (p.n_variables, p.n_constraints) == (2, 0)
