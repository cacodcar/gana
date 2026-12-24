"""Compare native row encoding with the original solution file format."""

import json
from dataclasses import replace

import pytest

from gana import I, Prg, V, inf, sigma
from gana.block import solution_file


def test_short_rows_match_v1(monkeypatch):
    """Sorted short rows skip dictionary construction and generic encoding."""
    p = Prg()
    p.i = I(size=3)
    p.x = V(p.i, nn=False)
    p.cost = inf(sigma(p.x) + 2.5)
    snapshot = replace(
        p._native_export(),
        rows=range(2),
        senses="<=",
        data=[-2, 1, 0.25],
        indices=[1, 0, 2],
        indptr=[0, 1, 3],
        rhs=[-0.0, -1.75],
    )
    expected = solution_file.formulation_fingerprint(
        [(f"V{i}", "C", False) for i in range(3)],
        snapshot.objective,
        snapshot.constant,
        [("<", -0.0, {1: -2}), ("=", -1.75, {0: 1, 2: 0.25})],
    )
    terms = solution_file._terms

    def objective_only(coefficients):
        assert coefficients is snapshot.objective
        return terms(coefficients)

    monkeypatch.setattr(solution_file, "_terms", objective_only)
    assert solution_file.fingerprint_snapshot(snapshot) == expected


@pytest.mark.parametrize(
    "indices, values",
    [
        ([], []),
        ([2, 0], [1, -1]),
        ([1, 1], [2, 5]),
        ([0, 1], [-0.0, -1]),
        ([0], [0]),
        ([0, 1, 2], [1.25, 3, -2]),
    ],
)
def test_general_row_encoding(indices, values):
    """Unordered, repeated, zero and wide terms retain version 1 semantics."""
    p = Prg()
    p.i = I(size=3)
    p.x = V(p.i)
    p.cost = inf(sigma(p.x))
    snapshot = replace(
        p._native_export(),
        rows=[0],
        senses="<",
        data=values,
        indices=indices,
        indptr=[0, len(indices)],
        rhs=[3.5],
    )
    expected = solution_file.formulation_fingerprint(
        [(f"V{i}", "C", True) for i in range(3)],
        snapshot.objective,
        snapshot.constant,
        [("<", 3.5, dict(zip(indices, values, strict=True)))],
    )
    assert solution_file.fingerprint_snapshot(snapshot) == expected


def test_solution_survives_edit(tmp_path, monkeypatch):
    """Later changes leave the original solution and identity intact."""
    monkeypatch.chdir(tmp_path)
    p = Prg(overwrite=True)
    p.x = V()
    p.floor = p.x >= 2
    p.cost = inf(p.x)
    expected = p._solution_fingerprint(p._native_export())
    p.opt()
    p.floor = p.x >= 3
    path = tmp_path / "saved.json"
    p.export_solution(path)
    record = json.loads(path.read_text())
    assert record["formulation_fingerprint"] == expected
    with pytest.raises(ValueError, match="fingerprint does not match"):
        p.import_solution(path)
    assert p.n_solutions == 1
    assert p.X[0] == [2.0]
