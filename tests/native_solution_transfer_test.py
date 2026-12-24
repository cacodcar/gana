"""Cross-check native primal vectors and the saved formulation byte stream."""

from dataclasses import replace

import numpy as np
import pytest

from gana import I, P, Prg, V, _native, sigma, sup
from gana.backends import _highs_reuse
from gana.backends.native import results
from gana.block import solution_file
from tests.exact_inputs import staged


def test_direct_solve_passes_one_numerical_vector(monkeypatch, tmp_path):
    """Check the live solver, integer order, omitted columns and history."""
    p = Prg()
    p.i, p.h = I(size=3), I(size=1)
    p.x = V(p.i, p.h, itg=True)
    p.idle = V()
    p.y = V(p.i, p.h)
    p.cap = sigma(2 * p.x + 3 * p.y, p.h) <= 12
    p.goal = sup(sigma(p.x))
    seen = []
    original = results.scatter_solution

    def record(prefixes, columns, values):
        seen.append((list(columns), values.copy()))
        return original(prefixes, columns, values)

    monkeypatch.setattr(results, "scatter_solution", record)
    with p.reuse(solver=True):
        p.opt()
        p.export_solution(tmp_path / "initial.json")
        p.cap |= sigma(4 * p.x(p.i[2], p.h) + 3 * p.y(p.i[2], p.h), p.h) <= 12
        p.opt()
        assert p.X[1] == [6, 6, 3, None, 0, 0, 0]
        assert p.X[0] == [6, 6, 6, None, 0, 0, 0]
        p.export_solution(tmp_path / "again.json", n_sol=0)
        assert (tmp_path / "initial.json").read_bytes() == (
            tmp_path / "again.json"
        ).read_bytes()
    assert seen == [
        ([4, 5, 6, 0, 1, 2], [0, 0, 0, 6, 6, 6]),
        ([4, 5, 6, 0, 1, 2], [0, 0, 0, 6, 6, 3]),
    ]


@pytest.mark.parametrize("size", [0, 1, 2, 257, 4097])
def test_native_scatter_matches_pair_oracle(size):
    rng = np.random.default_rng(20261222)
    for selected in (np.arange(size), rng.permutation(size)[::2]):
        columns = np.ascontiguousarray(selected, dtype=np.int32)
        labels = bytearray(size)
        for n in selected:
            labels[n] = ord("V" if n % 2 else "X")
        prefixes = bytes(labels)
        values = rng.standard_normal(len(columns)).tolist()
        if values:
            values[-1] = 2**87 + 1
        expected = results.SolutionColumns(prefixes, "").scatter(
            zip(columns.tolist(), values, strict=True)
        )
        restored = _native.scatter_solution(prefixes, columns, values)
        assert restored == expected and restored is not values
        values.clear()
        assert restored == expected


@pytest.mark.parametrize(
    ("columns", "values"),
    [
        ([0, 1], [1, None]),
        ([1, 0], [False, 1]),
        ([0, 1], [True, 1]),
        ([0, 1], [1]),
        ([0], [1]),
        ([1, 1], [1.0, 1.0]),
        ([-1, 0], [1, 1]),
        ([0, 2], [1, 2]),
    ],
)
def test_reject_bad_vectors_before_storing(columns, values):
    with pytest.raises(ValueError):
        _native.scatter_solution(b"VX", np.array(columns, np.int32), values)


def test_invalid_buffer_or_omitted_column():
    with pytest.raises(ValueError):
        _native.scatter_solution(b"V\0X", np.asarray([0, 1], np.int32), [5, 8])
    with pytest.raises(ValueError):
        _native.scatter_solution(b"VV", np.zeros((2, 1), np.int32), [1, 2])


def test_fingerprint_with_many_distinct_and_repeated_numbers():
    """Compare against Python for subnormals, signed zero and large values."""
    p = Prg()
    p.i, p.h = I(size=512), I(size=3)
    p.x = V(p.i, p.h)
    p.cap = sigma(2 * p.x, p.h) <= 15
    p.goal = sup(sigma(p.x))
    weights = [0.0, -0.0, 5e-324, -1.5, 2**90 + 1, 1e300]
    with p.reuse():
        for i in range(512):
            coefficients = staged(
                [weights[i % len(weights)], i + 0.125, 2], p.h
            )
            p.cap |= sigma(coefficients * p.x(p.i[i], p.h), p.h) <= 15
        for i, weight in enumerate(reversed(weights)):
            coefficients = staged(
                [weights[i % len(weights)], i + 0.125, weight], p.h
            )
            p.cap |= sigma(coefficients * p.x(p.i[i], p.h), p.h) <= 15
            snapshot = p._native_export()
            assert p._solution_fingerprint(snapshot) == (
                solution_file.fingerprint_snapshot(
                    replace(snapshot, compiled=None)
                )
            )


def test_new_row_digest_keeps_costs_but_objective_edits_refresh_them(
    monkeypatch, tmp_path
):
    """Keep the full saved fingerprint independent of the solver cost key."""

    p = Prg()
    p.i, p.h = I(size=3), I(size=1)
    p.x = V(p.i, p.h)
    p.cap = sigma(2 * p.x, p.h) <= 12
    p.goal = sup(sigma(p.x))
    updates = []
    costs = _highs_reuse.costs

    def record(snapshot, selected):
        values = costs(snapshot, selected)
        updates.append(values.tolist())
        return values

    monkeypatch.setattr(_highs_reuse, "costs", record)
    with p.reuse(solver=True):
        p.opt()
        first = p.formulation
        path = tmp_path / "first.json"
        p.export_solution(path)
        p.cap |= sigma(4 * p.x(p.i[1], p.h), p.h) <= 12
        p.opt()
        assert p.obj() == 15 and not updates
        with pytest.raises(ValueError, match="fingerprint"):
            p.import_solution(path)
        p.goal = sup(sigma(P(p.i, _=[1, 4, 1]) * p.x))
        p.opt()
        assert p.obj() == 24
        p.cap |= sigma(3 * p.x(p.i[0], p.h), p.h) <= 12
        p.goal = sup(2 * sigma(p.x) + 5)
        p.opt()
        assert p.formulation is first and p.obj() == 31
        assert updates == [[-1, -4, -1], [-2, -2, -2]]
