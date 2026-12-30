"""Reconstruct two NETLIB LPs from their original columns and row intervals."""

from hashlib import sha256
from pathlib import Path

import numpy as np
import pytest
from highspy import Highs, HighsModelStatus, HighsStatus

from gana import I, P, Prg, V, inf, sigma


@pytest.mark.parametrize(
    "name,digest,optimum",
    [
        (
            "afiro",
            "9cd304f02717cbd6f85068cb777b69d28539b22a4868ae0f0fb425f514f0eea5",
            -464.75314286,
        ),
        (
            "adlittle",
            "ed99da009e35279828219ff7f04a2cd4f170692bedf58f704b622338e4adc1f9",
            225494.96316,
        ),
    ],
)
@pytest.mark.parametrize("mps", [False, True])
def test_netlib(name, digest, optimum, mps, tmp_path, monkeypatch):
    path = Path(name + ".mps").resolve()
    assert sha256(path.read_bytes()).hexdigest() == digest
    monkeypatch.chdir(tmp_path)
    reader = Highs()
    assert reader.readModel(str(path)) == HighsStatus.kOk
    lp = reader.getLp()
    assert set(lp.col_lower_) == {0} and set(lp.col_upper_) == {np.inf}
    assert not lp.integrality_ and lp.offset_ == 0
    matrix = np.zeros((lp.num_row_, lp.num_col_))
    for j in range(lp.num_col_):
        status, indices, values = reader.getColEntries(j)
        assert status == HighsStatus.kOk
        matrix[indices, j] = values
    # Represent both sides of a finite interval as upper bounds.
    rhs = np.r_[lp.row_upper_, -np.array(lp.row_lower_)]
    keep = np.isfinite(rhs)
    rows = np.vstack([matrix, -matrix])[keep]
    m = Prg()
    m.j = I(size=lp.num_col_)
    m.x = V(m.j, nn=True)
    for i, (row, limit) in enumerate(zip(rows, rhs[keep], strict=True)):
        rate = P(m.j, _=row.tolist())
        setattr(m, f"row_{i}", sigma(rate * m.x) <= float(limit))
    m.price = P(m.j, _=list(lp.col_cost_))
    m.cost = inf(sigma(m.price * m.x))
    np.testing.assert_array_equal(m.A_sparse.toarray(), rows)
    np.testing.assert_array_equal(m.B, rhs[keep])
    m.opt(mps=mps)
    assert m.formulation.getModelStatus() == HighsModelStatus.kOptimal
    x = np.array(m.x.output(aslist=True))
    activity = matrix @ x
    assert np.all(x >= -1e-7)
    assert np.all(activity >= np.array(lp.row_lower_) - 1e-7)
    assert np.all(activity <= np.array(lp.row_upper_) + 1e-7)
    assert np.dot(lp.col_cost_, x) == pytest.approx(
        optimum, rel=1e-10, abs=1e-7
    )
    assert m.obj() == pytest.approx(optimum, rel=1e-10, abs=1e-7)
