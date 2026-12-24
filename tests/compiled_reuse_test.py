"""Compare reused native formulations with independent, fresh compilations."""

from contextvars import copy_context
from copy import deepcopy
from dataclasses import replace
from typing import Any

import pytest

from gana import I, P, Prg, T, V, inf, sigma
from gana.backends.native.constraints import compile_program
from gana.block import solution_file


def _demand(p, minimum):
    p.need = sigma(p.x) >= minimum


def _program():
    p: Any = Prg("repeat")
    p.i = I(size=2)
    p.x = V(p.i)
    _demand(p, 4)
    p.limit = 2 * p.x <= 6
    p.w = P(p.i, _=[1, 3])
    p.cost = inf(sigma(p.w * p.x))
    return p


def test_unchanged_optima_share_rows_but_keep_history(tmp_path, monkeypatch):
    """A new solver and solution are still created for every call."""
    monkeypatch.chdir(tmp_path)
    p = _program()
    encode = solution_file._native_rows
    encoded = []

    def record(snapshot, compiled):
        encoded.append(compiled)
        return encode(snapshot, compiled)

    monkeypatch.setattr(solution_file, "_native_rows", record)
    with p.reuse():
        p.opt()
        first = p.formulation
        p.opt(mps=True)
        assert first is not p.formulation
        assert len(encoded) == 1
        assert (tmp_path / "repeat.mps").is_file()
        p.cost = inf(4 * sigma(p.x) - sigma(p.w * p.x) + 7)
        p.opt()
        assert len(encoded) == 2 and encoded[0] is encoded[1]
        assert [p.obj(n_sol=i) for i in range(3)] == [6, 6, 13]
        assert p.X == {0: [3, 1], 1: [3, 1], 2: [1, 3]}
        p.export_solution("original.json", n_sol=0)
        with pytest.raises(ValueError, match="formulation"):
            p.import_solution("original.json")
        assert p.n_solutions == 3
    assert compile_program(p) is not encoded[0]


def test_replacement_growth_and_escaped_coefficient():
    """Shape alone cannot distinguish changed constraints."""
    p = _program()
    with p.reuse():
        before = compile_program(p)
        matrix = p.A_sparse
        matrix.data[:] = 0
        assert p.A == [[-1, -1], [2, 0], [0, 2]]
        assert compile_program(p) is before
        p.overwrite = True
        p.limit = 3 * p.x <= 9
        after = compile_program(p)
        assert after is not before
        assert p.B == [-4, 9, 9]
        assert p.A[1] == [3, 0]
        p.extra = V()
        grown = compile_program(p)
        assert grown.shape == (3, 3)
        p.limit |= 5 * p.x(p.i[0]) <= 9
        edited = compile_program(p)
        assert edited is not None and edited is not grown
        assert grown.dense()[1] == [3, 0, 0]
        assert edited.dense()[1] == [5, 0, 0]
        assert p.A[1] == [5, 0, 0]


def test_exception_nested_programs_and_copy():
    """Each scope belongs to one program and ends even on failure."""
    p, q = _program(), _program()
    with pytest.raises(RuntimeError, match="stop"):
        with p.reuse() as active:
            assert active is p
            a = compile_program(p)
            copy = deepcopy(p)
            assert compile_program(copy) is not compile_program(copy)
            with q.reuse(), p.reuse():
                b = compile_program(q)
                assert a is compile_program(p)
                assert b is compile_program(q) and b is not a
            assert compile_program(q) is not b
            assert compile_program(p) is a
            message = "stop"
            raise RuntimeError(message)
    assert compile_program(p) is not a


def test_fingerprint_observes_domain_sense_and_detached_edits():
    """Unchanged row buffers alone do not establish solver identity."""
    p = _program()
    with p.reuse():
        s = p._native_export()
        original = p._solution_fingerprint(s)
        for edited in (
            replace(s, rhs=[-1, 6, 6]),
            replace(s, rows=range(1, 3), senses="<<"),
            replace(s, senses="=<<"),
            replace(s, constant=1),
        ):
            expected = solution_file.fingerprint_snapshot(edited)
            assert p._solution_fingerprint(edited) == expected != original
        with pytest.raises(TypeError):
            p.x[1].itg = True
        alternate = Prg()
        alternate.x, alternate.y = V(), V(itg=True)
        alternate.need = alternate.x + alternate.y >= 4
        alternate.cap = 2 * alternate.x <= 6
        alternate.limit = 2 * alternate.y <= 6
        alternate.cost = inf(alternate.x + 3 * alternate.y)
        changed = alternate._native_export()
        assert changed.compiled.dense() == s.compiled.dense()
        assert changed.kinds == ["C", "I"]
        assert alternate._solution_fingerprint(changed) != original
        assert p._solution_fingerprint(s) == original


def test_compiler_options_and_theta_are_independent():
    """Projected parameter columns and zero omission have distinct inputs."""
    p = _program()
    with p.reuse():
        a = compile_program(p)
        b = compile_program(p, omit_zeros=True)
        assert a is not b and b is compile_program(p, omit_zeros=True)
        p.t = T(p.i, _=[(0, 1), (1, 2)])
        p.interval = p.x <= p.t
        decisions = compile_program(p)
        parameters = compile_program(p, theta=True)
        assert decisions is not a and decisions is compile_program(p)
        assert parameters is compile_program(p, theta=True)
        assert parameters is not decisions and parameters.shape == (5, 2)
        assert parameters.dense()[-2:] == [[1, 0], [0, 1]]
        assert decisions.dense()[-2:] == [[1, 0], [0, 1]]


def test_rhs_replacement_same_shape_invalidates_result(tmp_path, monkeypatch):
    """Demand edits reject stale files and preserve prior decisions."""
    monkeypatch.chdir(tmp_path)
    p = _program()
    with p.reuse():
        p.opt()
        p.export_solution("before.json")
        p.overwrite = True
        _demand(p, 5)
        with pytest.raises(ValueError, match="formulation"):
            p.import_solution("before.json")
        p.opt()
        assert p.X == {0: [3, 1], 1: [3, 2]}
        assert p.formulation.getObjectiveValue() == 9


def test_objective_changes_referenced_columns():
    """Objective-only variables enter and leave the exported column map."""
    p = _program()
    p.idle = V()
    with p.reuse():
        p.opt()
        assert p.X[0] == [3, 1, None]
        p.cost = inf(sigma(p.w * p.x) + p.idle)
        p.opt()
        assert p.X[1] == [3, 1, 0]
        p.cost = inf(sigma(p.w * p.x))
        p.opt()
        assert p.X[2] == [3, 1, None]


def test_reduced_bound_edit_keeps_rows_and_changes_identity():
    """Reduced endpoints must be checked even on a matrix digest hit."""
    p = _program().crumple()
    with p.reuse():
        before = p._native_export()
        old = p._solution_fingerprint(before)
        with pytest.raises(TypeError):
            p.effective_bounds.upper[0] = 2
        assert p._native_export().compiled is before.compiled
        p.x_ub = p.x(p.i[0]) <= 2
        after = p._native_export()
        assert (
            before.compiled.dense()
            == after.compiled.dense()[: len(before.rhs)]
        )
        assert p._solution_fingerprint(after) != old
        p.opt()
        assert p.formulation.getObjectiveValue() == 8


def test_row_filter_and_custom_selection_use_current_contents():
    """Mutating filtered row IDs cannot change a retained fingerprint key."""
    p = _program()
    p.floor = p.x >= 0
    with p.reuse():
        s = p._native_export()
        before = p._solution_fingerprint(s)
        assert p._solution_fingerprint(s) == before
        s.rows[0] = 1
        assert p._solution_fingerprint(s) != before
        for edited in (
            replace(s, rows=list(s.rows)),
            replace(s, senses=list(s.senses)),
        ):
            expected = solution_file.fingerprint_snapshot(edited)
            assert p._solution_fingerprint(edited) == expected != before


def test_replaced_solver_input_does_not_outlive_its_compilation():
    """An earlier snapshot stays valid when the program moves on."""
    p = _program()
    with p.reuse():
        initial = p._native_export()
        fingerprint = p._solution_fingerprint(initial)
        p.overwrite = True
        p.limit = 2 * p.x <= 8
        replacement = p._native_export()
        current = p._solution_fingerprint(replacement)
        assert current != fingerprint
        assert p._solution_fingerprint(initial) == fingerprint
        assert p._solution_fingerprint(replacement) == current
        assert current == solution_file.fingerprint_snapshot(replacement)


def test_context_copy_cannot_keep_closed_compilation():
    """A child context inherited during a block must expire with it."""

    p = _program()
    with p.reuse():
        compilation = compile_program(p)
        child = copy_context()
        assert child.run(compile_program, p) is compilation
    assert child.run(compile_program, p) is not compilation
