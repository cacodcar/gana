"""Exercise real HiGHS edits, solver ordering and independent histories."""

import pytest
from highspy import Highs, HighsStatus

from gana import I, Prg, V, sigma, sup


def program(size=3):
    """The contribution of each variable is the sum of two occurrences."""
    p = Prg()
    p.i, p.h = I(size=size), I(size=1)
    p.x = V(p.i, p.h)
    p.limit = sigma(3 * p.x - p.x, p.h) <= 12
    p.goal = sup(sigma(p.x))
    return p


@pytest.fixture
def transfers(monkeypatch):
    """Count real bulk transfers and record exact solver positions."""
    loaded, changed = [], []
    load, change = Highs.passModel, Highs.changeCoeff

    def bulk(model, *args):
        loaded.append(model)
        return load(model, *args)

    def edit(model, row, column, coefficient):
        changed.append((row, column, coefficient))
        return change(model, row, column, coefficient)

    monkeypatch.setattr(Highs, "passModel", bulk)
    monkeypatch.setattr(Highs, "changeCoeff", edit)
    return loaded, changed


def test_repeated_writes_across_reads_use_last_solved_values(
    transfers, tmp_path
):
    loaded, changed = transfers
    p = program()
    with p.reuse(solver=True):
        p.opt()
        live = p.formulation
        p.export_solution(tmp_path / "first.json")
        p.limit[2].A[0] = 9
        saved = p.A_sparse
        p.limit[0].A[1] = 1
        assert p.A[0][0] == 4
        p.limit[2].A[0] = 4
        p.opt()
        assert p.formulation is live
        assert changed == [(0, 0, 4), (2, 2, 3)]
        assert saved[2, 2] == 8
        assert p.obj() == 13 and p.obj(n_sol=0) == 18
        p.limit[1].A[0] = 5
        assert p.A[1][1] == 4
        p.limit[1].A[0] = 3
        p.opt()
        assert p.obj() == 13 and len(changed) == 2
        assert loaded == [live]
        p.export_solution(tmp_path / "again.json", n_sol=0)
        assert (tmp_path / "first.json").read_bytes() == (
            tmp_path / "again.json"
        ).read_bytes()
        with pytest.raises(ValueError, match="formulation"):
            p.import_solution(tmp_path / "first.json")


def test_mixed_columns_filtered_rows_costs_and_offset(transfers):
    loaded, changed = transfers
    p = Prg()
    p.i, p.h = I(size=3), I(size=1)
    p.x = V(p.i, p.h, itg=True)
    p.idle = V()
    p.y = V(p.i, p.h)
    p.floor = p.x >= 0
    p.cap = sigma(2 * p.x + p.y, p.h) <= 9
    p.goal = sup(sigma(p.x))
    with p.reuse(solver=True):
        p.opt()
        first = p.formulation
        assert first.getNumRow() == 3 and first.getNumCol() == 6
        p.cap[1].A[0] = 4
        p.cap[2].A[1] = 3
        p.goal = sup(2 * sigma(p.x) + 5)
        p.opt()
        assert changed == [(1, 4, 4), (2, 2, 3)]
        assert loaded == [first]
        assert p.obj() == 25 and p.obj(n_sol=0) == 12
        p.cap[0].A[0] = 3
        p.goal = sup(sigma(p.x) - p.idle)
        p.opt()
        assert p.obj() == 9
        assert len(loaded) == 2 and len(changed) == 2


def test_zero_removal_and_reinsertion_match_fresh_solver(transfers):
    loaded, changed = transfers
    p = program()
    p.backstop = p.x <= 10
    with p.reuse(solver=True):
        p.opt()
        for value, expected in [(1, 22), (5, 15), (3, 18)]:
            p.limit[0].A[0] = value
            p.opt()
            assert p.obj() == expected
        assert len(loaded) == 1
        assert changed == [(0, 0, 0), (0, 0, 4), (0, 0, 2)]


@pytest.mark.parametrize("failure", ["error", "warning", "exception"])
def test_rejected_second_change_discards_partial_model(monkeypatch, failure):
    p = program()
    change = Highs.changeCoeff
    attempts = []

    def reject(model, row, column, value):
        attempts.append(row)
        if len(attempts) == 1:
            return change(model, row, column, value)
        if failure == "exception":
            raise RuntimeError
        if failure == "warning":
            return HighsStatus.kWarning
        return HighsStatus.kError

    with p.reuse(solver=True):
        p.opt()
        before = p.formulation
        monkeypatch.setattr(Highs, "changeCoeff", reject)
        p.limit[0].A[0] = 4
        p.limit[1].A[0] = 5
        p.opt()
        assert attempts == [0, 1]
        assert p.formulation is not before
        assert p.obj() == 13 and p.obj(n_sol=0) == 18
        retry = p.formulation
        p.opt()
        assert p.formulation is retry and p.obj() == 13


def test_large_update_loads_once_without_partial_edits(transfers):
    loaded, changed = transfers
    p = program(257)
    with p.reuse(solver=True):
        p.opt()
        for row in range(257):
            p.limit[row].A[0] = 4
        p.opt()
        assert p.obj() == 4 * 257 and p.obj(n_sol=0) == 6 * 257
        assert len(loaded) == 2 and not changed


def test_failure_then_repair_reload_and_independent_history(transfers):
    loaded, changed = transfers
    p = program()
    with p.reuse(solver=True):
        p.opt()
        p.limit[0].A[0] = 1
        p.opt()
        assert p.status.startswith("unbounded") and p.n_solutions == 1
        p.limit[0].A[0] = 4
        p.opt()
        assert changed == [(0, 0, 0)]
        assert len(loaded) == 2
        assert p.obj() == 16 and p.obj(n_sol=0) == 18
    with p.reuse(solver=True, keep_formulations=True):
        p.opt()
        prior = p.formulation
        p.limit[1].A[0] = 5
        p.opt()
        assert prior is not p.formulation
        assert prior.getObjectiveValue() == -16 and p.obj() == 13
        assert len(loaded) == 4 and len(changed) == 1


def test_earlier_omitted_row_shifts_solver_position(monkeypatch, transfers):
    """An omitted loose bound changes all subsequent solver row IDs."""
    loaded, changed = transfers
    p = Prg()
    p.i, p.h = I(size=3), I(size=1)
    p.x = V(p.i, p.h)
    p.loose = sigma(p.x) <= 100
    p.cap = sigma(2 * p.x, p.h) <= 12
    p.goal = sup(sigma(p.x))
    build = Prg._native_export

    def omit_loose(self):
        snapshot = build(self)
        assert snapshot.rows == range(4)
        snapshot.rows = range(1, 4)
        snapshot.senses = "<<<"
        return snapshot

    monkeypatch.setattr(Prg, "_native_export", omit_loose)
    with p.reuse(solver=True):
        p.opt()
        p.cap[1].A[0] = 3
        p.opt()
        assert p.obj() == 16
        assert changed == [(1, 1, 3)] and len(loaded) == 1


def test_saved_records_match_fresh_solves_after_each_edit(tmp_path):
    live, fresh = program(), program()
    with live.reuse(solver=True):
        for step, factor in enumerate((3, 4, 5, 7, 3)):
            for p in (live, fresh):
                p.limit[step % 3].A[0] = factor
                p.goal = sup((step + 1) * sigma(p.x) - step)
                p.opt()
            live.export_solution(tmp_path / "live.json")
            fresh.export_solution(tmp_path / "fresh.json")
            assert (tmp_path / "live.json").read_bytes() == (
                tmp_path / "fresh.json"
            ).read_bytes()
        assert live.X == fresh.X
        assert live.n_formulations == 1 and fresh.n_formulations == 5
