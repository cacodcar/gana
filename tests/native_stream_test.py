"""Cross-check native solver buffers and version 1 byte encoding."""

from dataclasses import replace
from itertools import batched

import numpy as np
import pytest

from gana import I, Prg, V, _native, inf, sigma
from gana.backends import _highs_sparse
from gana.block import solution_file


def _program(size):
    p = Prg()
    p.i = I(size=size)
    p.units = V(p.i, itg=True)
    p.flag = V(p.i, bnr=True)
    p.unused = V()
    p.flow = V(p.i, nn=False)
    p.limit = p.flow - 1.75 * p.units <= 3
    p.lower = p.flag >= 0
    p.equal = p.units + p.flow + p.flag == -0.125
    p.cost = inf(sigma(2.25 * p.flow + p.units) + 5.75)
    return p


@pytest.mark.parametrize("size", [1, 2048, 2049, 4097])
def test_native_fingerprint_matches_detached_rows(size, monkeypatch):
    """Exercise omitted rows, three-term rows and nontrivial column order."""
    s = _program(size)._native_export()
    expected = solution_file.fingerprint_snapshot(replace(s, compiled=None))

    def unexpected(*_args):
        pytest.fail("Native rows must stay in the packed compilation")

    monkeypatch.setattr(solution_file, "_short_terms", unexpected)
    assert solution_file.fingerprint_snapshot(s) == expected


def test_detached_coefficients_override_compilation():
    """Replacing even one view makes the supplied data authoritative."""
    s = _program(2)._native_export()
    edited = replace(s, rhs=[-7] * len(s.rhs))
    actual = solution_file.fingerprint_snapshot(edited)
    expected = solution_file.fingerprint_snapshot(
        replace(edited, compiled=None)
    )
    assert actual == expected != solution_file.fingerprint_snapshot(s)


def test_native_number_text_matches_python():
    """Include subnormals, signed zero and the endpoints of binary64."""
    rng = np.random.default_rng(104)
    values = np.frombuffer(rng.bytes(8 * 2000), dtype=np.float64).tolist()
    values.extend(
        [
            0.0,
            -0.0,
            0.125,
            2**53 + 1,
            -(2**100),
            5e-324,
            np.finfo(float).max,
            np.finfo(float).tiny,
            float("inf"),
            float("-inf"),
            float("nan"),
        ]
    )
    p = Prg()
    p.i = I(size=len(values))
    p.x = V(p.i)
    with pytest.raises(ValueError, match="finite"):
        p.bound = p.x <= values
    assert p.n_constraints == 0
    # Exercise binary64 encoding independently of the parameter validator.
    p.bound = p.x <= 1
    batch = _native.AffineRows(
        [([(0, i, i)], [1], -float(v)) for i, v in enumerate(values)]
    )
    compiled = _native.SparseRows([batch], len(values))
    data, indices, indptr, rhs = compiled.views()
    s = replace(
        p._native_export(),
        data=data,
        indices=indices,
        indptr=indptr,
        rhs=rhs,
        compiled=compiled,
    )
    rows = tuple(solution_file._encoded_rows(s))
    assert b"\n".join(rows) == b"\n".join(
        solution_file._encoded_rows(replace(s, compiled=None))
    )
    assert len(rows) == len(list(batched(s.rows, 4096)))


def test_native_arrays_match_python_and_are_detached():
    """Changing a solver array cannot edit any coefficient in Gana."""
    s = _program(7)._native_export()
    detached = replace(
        s,
        data=list(s.data),
        indices=list(s.indices),
        indptr=list(s.indptr),
        rhs=list(s.rhs),
        compiled=None,
    )
    result = _highs_sparse.arrays(s)
    expected = _highs_sparse.arrays(detached)
    for name in result:
        np.testing.assert_array_equal(
            result[name], expected[name], strict=True
        )
    for source, dtype in [
        (s.indices, np.int32),
        (s.indptr, np.int32),
        (s.data, np.float64),
        (s.rhs, np.float64),
    ]:
        vector = np.frombuffer(source.solver_buffer(), dtype=dtype)
        np.testing.assert_array_equal(vector, list(source))
        vector[:] = 0
        assert any(source)


@pytest.mark.parametrize("redundant", [False, True])
def test_objective_without_solver_rows(redundant):
    """Empty masks and no constraints should describe the same problem."""
    p = Prg()
    p.x = V()
    if redundant:
        p.floor = p.x >= 0
    p.cost = inf(p.x)
    s = p._native_export()
    assert not s.rows
    assert solution_file.fingerprint_snapshot(s) == (
        solution_file.formulation_fingerprint(
            [("V0", "C", True)], {0: 1}, 0, []
        )
    )
    arrays = _highs_sparse.arrays(s)
    assert arrays["row_upper"].size == arrays["index"].size == 0
    np.testing.assert_array_equal(arrays["start"], [0])


def test_zero_objective_batch_between_nonzero_terms():
    """An empty middle batch must not introduce an extra JSON separator."""
    p = Prg()
    p.i = I(size=8193)
    p.x = V(p.i)
    coefficients = dict.fromkeys(reversed(range(8193)), 0)
    coefficients[7] = -1.5
    coefficients[8192] = 3
    s = replace(p._native_export(), objective=coefficients)
    assert solution_file.fingerprint_snapshot(s) == (
        solution_file.fingerprint_snapshot(replace(s, compiled=None))
    )


def test_native_batch_checks():
    """Reject mismatched views, invalid senses and out-of-range rows."""
    s = _program(1)._native_export()
    other = _program(1)._native_export()
    assert not s.compiled.owns_views(other.compiled.views())
    assert not s.compiled.owns_views((s.rhs, s.indices, s.indptr, s.data))
    with pytest.raises(IndexError):
        s.compiled.fingerprint_rows([len(s.rhs)], "=")
    with pytest.raises(ValueError):
        s.compiled.fingerprint_rows([0, 1], "<")
    with pytest.raises(ValueError):
        s.compiled.fingerprint_rows([0], "?")
