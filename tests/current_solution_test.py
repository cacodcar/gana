"""Check revision validity separately from the last successful result."""

import pytest

from gana import Prg, V, inf, sup


@pytest.mark.parametrize("reuse", [False, True])
def test_current_solution_and_history(reuse, tmp_path):
    m = Prg()
    m.x = V()
    m.cap = m.x <= 3
    m.value = sup(m.x)
    with m.reuse(solver=reuse):
        m.opt()
        m.floor = m.x >= 0
        assert not m.optimized
        assert m.current_solution_id is None
        assert m.status == "optimal" and m.obj() == 3
        m.cap |= m.x <= 1
        m.opt()
        assert m.current_solution_id == 1
        other = Prg()
        other.y = V()
        with pytest.raises(ValueError):
            m.rejected = other.y <= 0
        assert m.current_solution_id == 1
        m.minimum_required = m.x >= 2
        m.opt()
        assert m.status == "infeasible" and m.n_solutions == 2
        assert m.current_solution_id is None and m.obj() == 1
        m.cap |= m.x <= 4
        m.opt()
        assert m.current_solution_id == 2
        m.minimum = inf(m.x)
        assert not m.optimized and m.current_solution_id is None
        m.opt()
        assert m.current_solution_id == 3
    for n, value in enumerate([3, 1, 4, 2]):
        assert m.obj(n_sol=n) == m.X[n][0] == value
        m.export_solution(tmp_path / f"{n}.json", n_sol=n)


def test_unbounded_after_objective_change():
    m = Prg()
    m.x = V()
    m.minimum = inf(m.x)
    m.opt()
    m.maximum = sup(m.x)
    assert not m.optimized
    m.opt()
    assert m.status == "unbounded" and m.current_solution_id is None
    assert m.n_solutions == 1 and m.obj() == 0


def test_solver_error_leaves_only_history(monkeypatch):
    m = Prg()
    m.x = V()
    m.minimum = inf(m.x)
    m.opt()

    def fail(*args, **kwargs):
        message = "deliberate solver failure"
        raise RuntimeError(message)

    monkeypatch.setattr(m._highs_backend(), "optimize", fail)
    with pytest.raises(RuntimeError, match="deliberate"):
        m.opt()
    assert m.status == "error"
    assert m.current_solution_id is None
    assert m.n_solutions == 1 and m.obj(n_sol=0) == 0
