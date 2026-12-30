"""Successful solution IDs survive changes to the retention window."""

import json
import weakref
from copy import deepcopy

import pytest

from gana import I, Prg, T, V, inf, sigma, sup


def model(**options):
    """An LP with a unique optimum and a nonzero objective offset."""
    p = Prg(**options)
    p.x = V()
    p.cap = p.x <= 3
    p.value = sup(2 * p.x + 5)
    return p


@pytest.mark.parametrize("reuse", [False, True])
def test_only_successful_results_advance_the_window(tmp_path, reuse):
    p = model(history_limit=2)
    public = p.X
    member = p.x[0].X
    ids = p.sol_types["MIP"]
    with p.reuse(solver=reuse):
        p.opt()
        held = p.solution
        old = p.value
        p.cap |= p.x <= 1
        p.opt()
        p.cap |= p.x <= -1
        assert not p.opt()
        assert p.current_solution_id is None and p.n_solutions == 2
        assert list(p.solutions) == ids == [0, 1]
        assert p.obj(0) == 11 and p.obj() == 7
        p.cap |= p.x <= 4
        p.repriced = sup(3 * p.x - 2)
        p.opt()

    assert p.current_solution_id == 2 and p.n_solutions == 3
    assert list(p.solutions) == ids == [1, 2]
    assert p.X is public and public == {1: [1], 2: [4]}
    assert p.x[0].X is member and member == {1: 1, 2: 4}
    assert old.X == {1: 7} and p.repriced.X == {2: 10}
    assert p.obj(0) is None and p.obj(1) == 7 and p.obj() == 10
    assert held.asdict() == {"x": [3]}
    assert p.solution.asdict() == {"x": [4]}
    assert p.x.output(n_sol=1, aslist=True) == [1]
    assert p.n_formulations == (1 if reuse else 4)

    path = tmp_path / "result.json"
    p.export_solution(path, n_sol=1)
    earlier = path.read_bytes()
    assert json.loads(earlier)["objective_value"] == 7
    with pytest.raises(ValueError, match="index 0"):
        p.export_solution(path, n_sol=0)
    assert path.read_bytes() == earlier
    p.export_solution(path)
    assert json.loads(path.read_bytes())["objective_value"] == 10


def test_rejected_import_cannot_evict_the_last_good_result(tmp_path):
    p = model(history_limit=1)
    p.opt()
    saved = tmp_path / "saved.json"
    p.export_solution(saved)
    record = json.loads(saved.read_bytes())
    record["values"]["V0"] = 9
    record["objective_value"] = 23
    invalid = tmp_path / "invalid.json"
    invalid.write_text(json.dumps(record), encoding="utf-8")
    before = weakref.ref(p.solution)
    with pytest.raises(ValueError):
        p.import_solution(invalid)
    assert p.current_solution_id == 0 and p.solution is before()
    p.import_solution(saved)
    assert before() is None
    assert p.current_solution_id == 1 and list(p.solutions) == [1]
    assert p.sol_types["MIP"] == [1]
    copy = tmp_path / "copy.json"
    p.export_solution(copy, n_sol=1)
    assert copy.read_bytes() == saved.read_bytes()


@pytest.mark.parametrize("bad", [True, False, 2.5, "1", 0, -1])
def test_invalid_limits_leave_history_intact(bad):
    error = ValueError if type(bad) is int else TypeError
    with pytest.raises(error, match="history_limit"):
        Prg(history_limit=bad)
    p = model()
    p.opt()
    with pytest.raises(error, match="history_limit"):
        p.history_limit = bad
    assert p.history_limit is None and p.current_solution_id == 0
    assert p.obj() == 11 and p.X == {0: [3]}


def test_shrinking_then_removing_limit_never_reuses_ids():
    p = model()
    with p.reuse(solver=True):
        for _ in range(5):
            p.opt()
    assert p.history_limit is None and list(p.solutions) == list(range(5))
    p.history_limit = 2
    assert list(p.solutions) == [3, 4] and p.current_solution_id == 4
    p.history_limit = None
    p.opt()
    assert p.n_solutions == 6 and list(p.solutions) == [3, 4, 5]
    assert p.X == {3: [3], 4: [3], 5: [3]}


def test_eviction_keeps_unread_members_lazy_and_drops_cached_rows():
    p = Prg(history_limit=2)
    p.i = I(size=1024)
    p.x = V(p.i)
    p.double = 2 * p.x
    p.cap = p.double <= 10
    p.cost = inf(sigma(p.x))
    owner = p.x._symbol_storage.owner
    with p.reuse(solver=True):
        p.opt()
        row = p.cap.function[0]
        row_x = row.X
        assert row_x == {0: -10}
        p.double[0].solution(0)
        for _ in range(3):
            p.opt()
    assert "X" not in vars(p)
    assert list(owner.states) == [0]
    assert row_x == {} and p.double[0].X == {}
    for history in (
        p._saved_vectors,
        p._row_vectors,
        p._solution_records,
        p._solved_objectives,
        owner.solution_values,
        p.x[0].X,
        p.cost.X,
    ):
        assert list(history) == [2, 3]
    assert p.x[-1].X == {2: 0, 3: 0}
    assert p.cap.function[-1].X == {2: -10, 3: -10}
    assert p.X == {2: [0] * 1024, 3: [0] * 1024}


def test_limit_survives_copy_and_releases_materialized_rows():
    p = Prg(history_limit=1)
    p.i = I(size=2)
    p.x = V(p.i)
    p.cap = p.x <= 5
    p.cost = inf(sigma(p.x))
    p._load_values(([1, 2], 3))
    p._birth_solution()
    p.cap.function._materialize()
    assert p.cap.function[0].X[0] == -4
    clone = deepcopy(p)
    clone._load_values(([2, 3], 5))
    clone._birth_solution()
    assert list(clone.solutions) == [1] and clone.n_solutions == 2
    assert clone.cap.function[0].X == {}
    assert p.cap.function[0].X[0] == -4 and p.X == {0: [1, 2]}


def test_policy_evaluations_follow_their_original_solution_ids():
    p = Prg(history_limit=1)
    p.x = V()
    p.t = T(_=(1, 3))
    p.demand = p.x >= p.t
    p.cost = inf(p.x)
    first = p.solve()
    assert p.eval(2, n_sol=0)[p.x[0]] == 2
    p.solve()
    assert list(p.solutions) == p.sol_types["mp"] == [1]
    assert p.n_solutions == 2 and p.current_solution_id is None
    assert p.evaluation == p.n_evaluation == p.x[0].evaluation == {}
    assert p.eval(3, n_sol=1)[p.x[0]] == 3
    assert first.at(2)[p.x[0]] == 2
    with pytest.raises(KeyError):
        p.eval(2, n_sol=0)


@pytest.mark.parametrize("limit", [1, 2])
def test_reattaching_a_constraint_cannot_revive_expired_rows(limit):
    p = Prg(history_limit=limit, overwrite=True)
    p.i = I(size=3)
    p.x = V(p.i)
    p.cap = p.x <= 4
    p.cost = inf(sigma(p.x))
    original = p.cap
    p.opt()
    first = original.function[0].X
    assert first == {0: -4}
    with pytest.warns(UserWarning, match="overwritten"):
        p.cap = p.x <= 6
    p.opt()
    with pytest.warns(UserWarning, match="overwritten"):
        p.cap = original
    assert (0 in first) == (limit == 2)
    p.opt()
    assert 0 not in first
    assert p.cap.function[2].X == {2: -4}


def test_reduced_model_has_its_own_history_with_the_same_limit():
    p = model(history_limit=1)
    p.opt()
    child = p.crumple()
    assert child.history_limit == 1 and not child.solutions
    child.opt()
    child.opt()
    assert list(child.solutions) == [1] and child.obj() == 11
    assert list(p.solutions) == [0] and p.obj() == 11


def test_deterministic_and_parametric_results_share_one_window(tmp_path):
    p = Prg(history_limit=2)
    p.x = V()
    p.floor = p.x >= 1
    p.cost = inf(p.x)
    p.opt()
    p.t = T(_=(2, 4))
    p.demand = p.x >= p.t
    p.solve()
    assert p.sol_types == {"MIP": [0], "mp": [1]}
    assert p.obj() == 1 and p.eval(3, n_sol=1)[p.x[0]] == 3
    p.export_solution(tmp_path / "deterministic.json", n_sol=0)
    p.solve()
    assert p.sol_types == {"MIP": [], "mp": [1, 2]}
    assert p.n_solutions == 3 and p.obj() is None and p.X == {}
    assert p.x[0].X == {} and p.cost.X == {}
    assert p.n_evaluation == {1: 1}
    assert p.eval(4, n_sol=2)[p.x[0]] == 4
