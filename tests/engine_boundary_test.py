"""Declaration edits, compiled revisions and historical solutions agree."""

from operator import delitem, setitem

import numpy as np
import pytest

from gana import I, Prg, V, sigma, sup
from gana.indexing.coordinates import Positions
from gana.sets.readonly import Values
from tests.objective_copy_test import roundtrip


def binding():
    """One binding inequality with an offset and a backstop."""
    p = Prg()
    p.x = V(ub=9)
    p.cap = 2 * p.x + 3 <= 11
    p.goal = sup(p.x)
    return p


@pytest.mark.parametrize("first", ["scalar", "group"])
def test_binding_residual_follows_the_selected_solve(first, tmp_path):
    p = binding()
    before = p._numerical_model.generation
    terms = p.cap[0].A
    with pytest.raises(TypeError):
        terms[0] = 4
    assert before == p._numerical_model.generation
    with p.reuse(solver=True):
        p.opt()
        assert p.obj() == 4
        p.export_solution(tmp_path / "original.json")
        previous = p.cap.function
        with pytest.warns(UserWarning, match="cap"):
            p.cap |= 4 * p.x + 3 <= 11
        p.opt()
        current = p.cap.function
        assert p.obj() == 2 and p.obj(n_sol=0) == 4
        if first == "scalar":
            assert current[0].solution(n_sol=1) == 0
        else:
            assert current.solution(n_sol=1) == [0]
        assert current.eval(2) == current[0].solution(n_sol=1) == 0
        assert current.solution(n_sol=1) == [0]
        assert current[0].solution(n_sol=0) == 8
        assert current.solution(n_sol=0) == [8]
        assert previous.eval(4) == 0 and terms == [2]
        p.export_solution(tmp_path / "saved.json", n_sol=0)
        assert (tmp_path / "saved.json").read_bytes() == (
            tmp_path / "original.json"
        ).read_bytes()


@pytest.mark.parametrize("method", ["deepcopy", "pickle"])
def test_nested_vectors_and_reduced_buffers_are_read_only(method):
    p = binding()
    row = p.cap[0]
    q = roundtrip(p, method)
    for terms in (row.A, q.cap.function.A[0], q.cap[0].P, q.goal.C):
        for edit in (
            lambda v: setitem(v, 0, 42),
            lambda v: setitem(v, slice(None), [42]),
            lambda v: delitem(v, 0),
        ):
            with pytest.raises(TypeError):
                edit(terms)
    for obj, field in (
        (q.cap, "leq"),
        (q.goal, "constant"),
        (q.cap[0].function, "B"),
    ):
        with pytest.raises(TypeError):
            setattr(obj, field, 0)
    dense = q.A
    dense[-1][0] = 42
    assert q.A == p.A == [[1], [2]]
    reduced = roundtrip(q.crumple(), method)
    upper = reduced.effective_bounds.upper
    assert upper.readonly
    with pytest.raises(ValueError):
        np.frombuffer(upper, dtype=float).setflags(write=True)
    upper.release()
    assert list(reduced.effective_bounds.upper) == [4]
    with pytest.raises(TypeError):
        del reduced.effective_bounds
    reduced.opt()
    assert reduced.obj() == 4


def test_coordinate_merge_only_decodes_the_requested_keys(monkeypatch):
    p = Prg()
    p.i = I(size=2048)
    p.x = V(p.i)
    p.cap = 2 * p.x <= 12
    p.cost = sup(sigma(p.x))
    visits = []
    key = Positions.key

    def read(self, i):
        visits.append(i)
        return key(self, i)

    with p.reuse():
        previous = p._compile_constraints()
        monkeypatch.setattr(Positions, "key", read)
        with pytest.warns(UserWarning, match="cap"):
            p.cap |= 3 * p.x(p.i[1024]) <= 12
        assert len(visits) < 10
        assert previous.parts()[0][1024] == 2
        assert p.A_sparse[1024, 1024] == 3


def test_failed_named_edit_preserves_solutions_and_generation():
    p = binding()
    p.opt()
    baseline = p._numerical_model.generation
    initial = p.cap
    with pytest.raises(ValueError):
        p.cap |= (1e308 * p.x + 1e308 * p.x) <= 11
    assert p.cap is initial and p._numerical_model.generation == baseline
    assert p.obj() == 4
    assert p.cap.function.eval(4) == 0


def test_inspecting_rows_does_not_trigger_a_dependent_scan(monkeypatch):
    """A read cannot introduce symbols or retire an existing owner."""

    p = Prg(overwrite=True)
    p.i = I(size=300)
    p.x, p.y = V(p.i), V()
    p.cap = p.x <= 4
    p.goal = sup(sigma(p.x))
    assert p.cap.function.A[299] == [1]
    with pytest.warns(UserWarning):
        p.y = V()

    def unexpected(*args):
        pytest.fail("An unchanged model was inspected for hidden edits")

    with monkeypatch.context() as watch:
        watch.setattr(Values, "__iter__", unexpected)
        watch.setattr(p, "_check_expression_owners", unexpected)
        assert not p.is_symbolic
        p._require_numerical_formulation("opt")

    with pytest.warns(UserWarning):
        p.x = V(p.i)
    with pytest.raises(ValueError, match="replaced"):
        _ = p.A_sparse
    with pytest.warns(UserWarning):
        p.cap = p.x <= 5
    with pytest.raises(ValueError, match="replaced"):
        _ = p.A_sparse
    p.goal = sup(sigma(p.x))
    assert p.B == [5] * 300
