"""Compare each domain edit with a fresh import of all declarations."""

import pytest

from gana import I, Prg, V, _native, sigma, sup
from gana.backends.native import registration


def _check(program, flags):
    rebuilt = _native.Model()
    assert (
        registration._install(program, rebuilt, program.variables._native)
        is None
    )
    live = program._numerical_model
    assert live.flags() == rebuilt.flags() == bytes(flags)
    current, restored = live.latest(), rebuilt.latest()
    assert current.metadata() == restored.metadata()
    assert current.buffers() == restored.buffers()
    return current


def test_interleaved_growth_and_recovery():
    p = Prg()
    p.i, p.j = I("a", "second"), I("c")
    p.x = V(p.i, mutable=True, itg=True, nn=False)
    _check(p, [2, 2])
    p.floor = p.x >= 0
    _check(p, [2, 2])
    p.cap = p.x <= 2
    _check(p, [2, 2])
    p.cost = sup(sigma(p.x) + 3)
    before = _check(p, [2, 2])
    saved = before.buffers()
    p.y = V(bnr=True)
    _check(p, [2, 2, 7])
    p.z = V(p.i, ub=3)
    _check(p, [2, 2, 7, 1, 1])
    generation = p._numerical_model.generation
    with pytest.raises(ValueError, match="domain"):
        p.x |= V(p.j)
    assert p._numerical_model.generation == generation
    _check(p, [2, 2, 7, 1, 1])
    p.x |= V(p.j, itg=True, nn=False)
    _check(p, [2, 2, 7, 1, 1, 2])
    assert before.buffers() == saved
    p.end = p.x(p.j) <= 4
    _check(p, [2, 2, 7, 1, 1, 2])
    p.new_cost = sup(sigma(p.x) + p.y + sigma(p.z) + 3)
    _check(p, [2, 2, 7, 1, 1, 2])
    p.opt()
    assert p.obj() == 18


def test_append_does_not_replay_previous_domains(monkeypatch):
    p = Prg()
    p.i, p.j = I("a", "second"), I("c")
    p.x = V(p.i, mutable=True)
    p.goal = sup(sigma(p.x))

    def replay(*args):
        pytest.fail("Revisited earlier domains during append")

    with monkeypatch.context() as guard:
        guard.setattr(registration, "_domains", replay)
        p.y = V(bnr=True)
        p.z = V(p.i, itg=True, ub=3)
        p.x |= V(p.j)
    _check(p, [1, 1, 7, 3, 3, 1])


@pytest.mark.parametrize("reuse", [True, False])
def test_domain_append_after_solve(reuse, tmp_path):
    p = Prg()
    p.x = V(ub=3)
    p.cost = sup(p.x)
    with p.reuse(solver=reuse):
        p.opt()
        original = _check(p, [1])
        saved = tmp_path / "first.json"
        p.export_solution(saved)
        gen = p._numerical_model.generation
        with pytest.raises(ValueError):
            p.y = V(lb=4, ub=2)
        assert p._numerical_model.generation == gen
        assert p.current_solution_id == 0 and p.n_variables == 1
        assert "y" not in vars(p)
        _check(p, [1])
        p.y = V(bnr=True)
        assert p.current_solution_id is None
        _check(p, [1, 7])
        p.new_cost = sup(p.x + 5 * p.y)
        _check(p, [1, 7])
        p.opt()
        assert p.X[1] == [3, 1] and p.obj() == 8
        assert p.X[0] == [3] and p.obj(n_sol=0) == 3
        assert original.cost_vector() == [-1]
        later = tmp_path / "first-again.json"
        p.export_solution(later, n_sol=0)
        assert saved.read_bytes() == later.read_bytes()
