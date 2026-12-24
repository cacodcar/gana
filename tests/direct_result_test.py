"""Check sparse row ordering and numerical HiGHS history against named MPS."""

from dataclasses import replace

import numpy as np
import pytest

from gana import I, Prg, V, inf
from gana.backends import _highs_sparse
from gana.backends.native.results import SolutionColumns
from gana.block import solution_file


def test_reversed_cost_and_capacity_terms(monkeypatch):
    """Sorting two columns must move each coefficient with its decision."""
    p = Prg()
    p.i = I(size=3)
    p.x = V(p.i)
    p.cost = inf(p.x[1])
    snapshot = replace(
        p._native_export(),
        rows=range(2),
        senses="<=",
        data=[-1, 2.25, 0.125, -4],
        indices=[2, 0, 1, 0],
        indptr=[0, 2, 4],
        rhs=[-0.0, 2],
    )
    expected = solution_file.formulation_fingerprint(
        [(f"V{i}", "C", True) for i in range(3)],
        {1: 1},
        0,
        [("<", 0, {0: 2.25, 2: -1}), ("=", 2, {0: -4, 1: 0.125})],
    )

    def unexpected(*_args):
        pytest.fail("Distinct reversed terms should use the short encoder")

    monkeypatch.setattr(solution_file, "_encode_row", unexpected)
    assert solution_file.fingerprint_snapshot(snapshot) == expected


def _mixed():
    p = Prg("mixed")
    p.units, p.unused = V(itg=True), V()
    p.flag, p.balance = V(bnr=True), V(nn=False)
    p.floor = p.units >= 2.5
    p.link = p.balance + 2 * p.flag == 1
    p.cost = inf(4 * p.units + p.balance + 0.25)
    return p


@pytest.mark.parametrize("reduce", [False, True])
def test_numeric_history_matches_named_mps(monkeypatch, tmp_path, reduce):
    """Keep numerical histories and generate labels only during export."""
    monkeypatch.chdir(tmp_path)
    p = _mixed()
    if reduce:
        p = p.crumple()
    history = p.variables[0].X

    def unexpected(*_args):
        pytest.fail("A direct solve must use numeric column IDs")

    with monkeypatch.context() as direct:
        direct.setattr(_highs_sparse, "column_names", unexpected)
        direct.setattr(SolutionColumns, "normalize", unexpected)
        p.opt()
    assert not list(tmp_path.iterdir())
    if reduce:
        assert p.X[0] == [3, 0, 1]
        assert list(p.recover()["balance"].values()) == [-1]
    else:
        assert p.X[0] == [3, None, 1, -1]
    assert p.obj() == 11.25
    assert history == {0: 3}
    p.opt(mps=True)
    assert history == {0: 3, 1: 3}
    p.export_solution("direct.json", n_sol=0)
    p.export_solution("named.json", n_sol=1)
    direct_file = tmp_path / "direct.json"
    assert direct_file.read_bytes() == (tmp_path / "named.json").read_bytes()
    p.import_solution(direct_file)
    assert p.X[2] == p.X[1] == p.X[0]


@pytest.mark.parametrize(
    "ids", [[2, 3], [2, 3, 3], [2, 3, 1], [2, 3, -1], [2, 3, 4], [2, 3, 0, 0]]
)
def test_invalid_numeric_columns_are_atomic(tmp_path, monkeypatch, ids):
    """Reject missing, repeated, omitted and out-of-range IDs before import."""
    monkeypatch.chdir(tmp_path)
    p = _mixed()
    p.opt()
    old = p.solution
    history = p.units[0].X
    pack = _highs_sparse.arrays

    def damaged(snapshot):
        data = pack(snapshot)
        data["columns"] = np.asarray(ids, dtype=np.int32)
        return data

    monkeypatch.setattr(_highs_sparse, "arrays", damaged)
    with pytest.raises(ValueError):
        p.opt()
    assert p.solution is old and p.n_solutions == 1
    assert p.n_formulations == 2
    assert history == {0: 3}
    assert p.X == {0: [3, None, 1, -1]}


def test_saved_cost_precedes_model_edit(monkeypatch, tmp_path):
    """A later solve cannot change the first vector or its fingerprint."""
    monkeypatch.chdir(tmp_path)
    p = _mixed()
    p.opt()
    p.overwrite = True
    p.floor = p.units >= 5
    p.opt()
    p.export_solution("first.json", n_sol=0)
    assert p.X[0] == [3, None, 1, -1]
    assert p.X[1] == [5, None, 1, -1]
    with pytest.raises(ValueError, match="fingerprint does not match"):
        p.import_solution("first.json")
    original = _mixed()
    original.import_solution("first.json")
    assert original.X[0] == p.X[0]
    assert original.obj() == 11.25


def test_incomplete_pairs_do_not_publish_history():
    """Reject incomplete data even when the two solver arrays agree in size."""
    p = _mixed()
    snapshot = p._native_export()
    columns = SolutionColumns(
        snapshot.prefixes, p._solution_fingerprint(snapshot)
    )
    with pytest.raises(ValueError, match="length"):
        p._attach_direct(columns, [(2, 1), (3, -1)], 11.25, True)
    assert p.n_solutions == 0 and not p.X
