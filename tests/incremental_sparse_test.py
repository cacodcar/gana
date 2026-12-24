"""Compare edits made during reuse with independent sparse compilations."""

from importlib import import_module

import numpy as np
import pytest

from gana import I, Prg, V, _native, sigma, sup
from gana.backends.native.constraints import compile_program
from tests.exact_inputs import integer


@pytest.fixture
def builds(monkeypatch):
    """Count full builds without changing how the native plan refreshes."""
    native = import_module("gana._native")
    factory = native.SparsePlan
    calls = []

    def record(*args, **kwargs):
        calls.append(1)
        return factory(*args, **kwargs)

    monkeypatch.setattr(native, "SparsePlan", record)
    return calls


def model():
    """Mix both row senses, repeated columns, offsets and independent sets."""
    p = Prg()
    p.i, p.h = I(size=6), I(size=1)
    p.x, p.y = V(p.i, p.h), V(p.i, p.h)
    p.balance = sigma(p.y + 2 * p.x, p.h) == 6
    p.limit = sigma(3 * p.x - p.x + 2 * p.y, p.h) <= 9
    return p


def test_many_writes_match_full_compilation_and_keep_snapshots(builds):
    p = model()
    states = []
    with p.reuse():
        for k in range(12):
            old = p._compile_constraints()
            states.append((old, old.parts(), old.rhs()))
            j = k % 6
            p.balance |= (
                sigma((k + 1) * p.y(p.i[j], p.h) + 2 * p.x(p.i[j], p.h), p.h)
                == 6
            )
            second = p.limit[j].A[1]
            x, y = p.x(p.i[j], p.h), p.y(p.i[j], p.h)
            p.limit |= sigma((k + 8) * x + (second) * x + (2) * y, p.h) <= 9
            other = (k + 1) % 6
            first = p.limit[other].A[0]
            x, y = p.x(p.i[other], p.h), p.y(p.i[other], p.h)
            p.limit |= (
                sigma((first) * x + (-(k + 3.5)) * x + (2) * y, p.h) <= 9
            )
            x, y = p.x(p.i[j], p.h), p.y(p.i[j], p.h)
            p.limit |= (
                sigma(
                    (1 if k % 2 else 2**100 + k) * x + (second) * x + (2) * y,
                    p.h,
                )
                <= 9
            )
            current = p._compile_constraints()
            assert current is p._compile_constraints() and current is not old
            reference = import_module("gana._native").SparseRows(
                [
                    p.limit.function._native_batch,
                    p.balance.function._native_batch,
                ],
                12,
            )
            assert current.parts() == reference.parts()
            assert current.rhs() == reference.rhs()
            assert current.dense() == reference.dense()
            np.testing.assert_array_equal(
                p.A_sparse.toarray(),
                np.asarray(reference.dense(), dtype=float),
            )
            assert current.same_structure(old)
        assert not builds
    assert p.A == current.dense()
    for snapshot, parts, rhs in states:
        assert snapshot.parts() == parts and snapshot.rhs() == rhs


def test_zero_omission_rechecks_columns_and_restarts_reuse(builds):
    p = model()

    def filtered():
        return compile_program(p, omit_zeros=True)

    with p.reuse():
        original = filtered()
        x, y = p.x(p.i[1], p.h), p.y(p.i[1], p.h)
        p.limit |= sigma((1) * x + (-1) * x + (2) * y, p.h) <= 9
        cancelled = filtered()
        assert not cancelled.same_structure(original)
        assert len(original.parts()[0]) == len(cancelled.parts()[0]) + 1
        x, y = p.x(p.i[1], p.h), p.y(p.i[1], p.h)
        p.limit |= sigma((1) * x + (-1) * x + (7) * y, p.h) <= 9
        assert filtered().dense()[1][7] == 7
        assert filtered().same_structure(cancelled)
        x, y = p.x(p.i[1], p.h), p.y(p.i[1], p.h)
        p.limit |= sigma((1) * x + (-1) * x + (0) * y, p.h) <= 9
        x, y = p.x(p.i[1], p.h), p.y(p.i[1], p.h)
        p.limit |= sigma((4) * x + (-1) * x + (0) * y, p.h) <= 9
        restored = filtered()
        assert not restored.same_structure(cancelled)
        assert restored.parts()[2] == cancelled.parts()[2]
        assert restored.parts()[1] != cancelled.parts()[1]
        assert restored.dense() == p.A
        assert not builds
        assert not restored.same_structure(p._compile_constraints())


def test_replacement_and_growth_force_full_builds(builds):
    p = model()
    with p.reuse():
        before = p._compile_constraints()
        p.overwrite = True
        with pytest.warns(UserWarning, match="limit"):
            p.limit = sigma(3 * p.x - p.x + 2 * p.y, p.h) <= 10
        assert before.rhs()[0] == 9 and p.B[0] == 10
        replaced = p._compile_constraints()
        assert not replaced.same_structure(before)
        p.extra = V()
        assert p.A_sparse.shape == (12, 13)
        grown = p._compile_constraints()
        assert not grown.same_structure(replaced)
        assert not builds
        p.balance |= (
            sigma(5 * p.y(p.i[2], p.h) + 2 * p.x(p.i[2], p.h), p.h) == 6
        )
        assert p.A_sparse[8, 8] == 5
        assert p._compile_constraints().same_structure(grown)
        assert not builds


def test_overflow_then_repair_preserves_exact_snapshot(builds):
    p = model()
    with p.reuse():
        before = p._compile_constraints()
        x, y = p.x(p.i[3], p.h), p.y(p.i[3], p.h)
        p.limit |= (
            sigma(integer(3) * x + integer(2**127 - 1) * x + (2) * y, p.h) <= 9
        )
        assert isinstance(p._compile_constraints(), _native.ExactRows)
        assert p.A[3][3] == 2**127 + 2
        assert before.dense()[3][3] == 2
        x, y = p.x(p.i[3], p.h), p.y(p.i[3], p.h)
        p.limit |= sigma((3) * x + (-2) * x + (2) * y, p.h) <= 9
        assert p.A[3][3] == 1
        assert p._compile_constraints() is not before


def test_solver_and_fingerprint_see_each_edit(builds, monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    p = Prg()
    p.i, p.h = I(size=3), I(size=1)
    p.x = V(p.i, p.h)
    p.limit = sigma(2 * p.x, p.h) <= 12
    p.goal = sup(sigma(p.x))
    with p.reuse(solver=True):
        p.opt()
        first = p._native_export()
        digest = p._solution_fingerprint(first)
        p.limit |= sigma(4 * p.x(p.i[1], p.h), p.h) <= 12
        p.opt()
        updated = p._native_export()
        assert updated.compiled is p._compile_constraints()
        assert updated.compiled.dense()[1][1] == 4
        assert digest != p._solution_fingerprint(updated)
        assert p._solution_fingerprint(first) == digest
        assert first.compiled.dense()[1][1] == 2
        assert p.obj(n_sol=0) == 18 and p.obj() == 15
        p.limit |= sigma(3 * p.x(p.i[2], p.h), p.h) <= 12
        p.opt(mps=True)
        assert p.obj() == 13
        assert first.compiled.same_structure(updated.compiled)
        assert updated.compiled.same_structure(p._compile_constraints())
        assert not builds
