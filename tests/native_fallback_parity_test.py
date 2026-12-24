"""Cross-check revisions that use different adapter and arithmetic paths."""

from copy import deepcopy
from types import SimpleNamespace

import gurobipy as gp
import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from gana import Prg, T, V, inf, isolated
from gana.backends import _gurobi_solver
from gana.backends.native.export import parametric_inputs
from gana.block.priced import PriceProjection
from gana.reduction import Report, exact
from gana.reduction.bounds import Bounds
from tests import reference_elimination
from tests.compatibility_inputs import materialized


def _reduce(rows, flags, solve):
    """Keep all witness IDs, bounds and inverse maps for the comparison."""
    rows = deepcopy(rows)
    bounds = Bounds.declared(flags)
    report = Report("parity", len(flags), bytearray(len(rows)))
    goal = ({0: 2, 1: -3, 2: 1}, 4)
    result = solve(rows, goal, {0, 1, 2}, flags, bounds, report)
    return (
        rows,
        result,
        bounds,
        report.reasons,
        report.dependencies,
        report.bound_sources,
        list(report.substitutions.items()),
    )


@settings(max_examples=40, deadline=None)
@given(
    a=st.sampled_from([-2, -1, 0.5, 1, 3]),
    b=st.integers(-5, 5),
    c=st.integers(-6, 6),
    domain=st.sampled_from([0, 1, 2, 3, 5]),
)
def test_checked_pivots_match_unbounded_rational_arithmetic(a, b, c, domain):
    """Compare proportional, dependent and potentially inconsistent rows."""
    flags = bytes([domain, 0, 0])
    rows = {
        0: ({0: a, 1: -1}, b),
        1: ({1: 1, 2: -1}, c),
        2: ({0: a, 2: -1}, b + c),
        3: ({0: 2}, 7),
        4: ({0: -1}, 1),
        5: ({0: 1, 1: 1}, 9),
        6: ({0: 2, 1: 2}, 20),
        7: ({2: -1}, 8),
    }
    assert _reduce(rows, flags, exact.simplify) == _reduce(
        rows, flags, reference_elimination._wide
    )


def test_wide_intercepts_retry_without_rounding_the_elimination():
    """Two close right-hand sides must not collapse into the same equation."""
    large = 2**160
    flags = bytes([0, 0, 0])
    rows = {
        0: ({0: 1, 1: -1}, large),
        1: ({0: 1, 1: -1}, large + 1),
        2: ({2: 1, 1: 1}, 3),
    }
    result = _reduce(rows, flags, exact.simplify)
    assert result == _reduce(rows, flags, reference_elimination._wide)
    assert result[0][0][1] == large
    assert result[0][1][1] == large + 1


def test_price_cancellation_survives_structural_replay(monkeypatch):
    """Check the original order and both sides of a pure parameter equality."""
    p = Prg()
    p.x, p.debit, p.credit = V(), V(), V(nn=False)
    p.price, p.balance = T(_=(1, 4)), T(_=(-1, 1))
    p.add_price(p.debit, p.x, p.price)
    p.add_price(p.credit, p.x, p.price, multiplier=-1)
    p.equal = p.debit + p.credit == p.balance
    p.need = p.x >= 2
    p.goal = inf(2 * p.debit + p.credit + 5)
    original = parametric_inputs(p, PriceProjection(p))
    assert original["A_t"].shape == (6, 2)
    p.need.function._materialize()
    with pytest.raises(TypeError):
        p.need[0].A[:] = list(p.need[0].A)
    p.overwrite = True
    p.need = materialized(p.need)
    projected = parametric_inputs(p, PriceProjection(p))
    assert projected.keys() == original.keys()
    for key, expected in original.items():
        np.testing.assert_array_equal(projected[key], expected)
    captured = {}

    def capture(_self, **inputs):
        captured.update(inputs)

    monkeypatch.setattr("gana.block.priced.MPLP_Program.__init__", capture)
    p.ppopt()
    assert captured.keys() == original.keys()
    for name, expected in original.items():
        np.testing.assert_array_equal(captured[name], expected)
    p.budget = p.debit <= 1
    with pytest.raises(ValueError, match="constraint matrix"):
        p.ppopt()


def test_gurobi_archive_preserves_names_senses_and_integer_bounds(tmp_path):
    p = Prg()
    p.n, p.on, p.flow = V(itg=True, nn=False), V(bnr=True), V()
    p.floor = p.flow >= 0
    p.cap = p.flow + 2 * p.n <= 5
    p.link = p.flow == p.on
    p.goal = inf(3 * p.flow + p.on - p.n + 8)
    isolated._build(lambda: p, tmp_path, compact=True)
    with gp.Env(empty=True) as env:
        env.setParam("OutputFlag", 0)
        env.start()
        with _gurobi_solver._load(tmp_path, env) as model:
            assert model.getAttr("VarName") == ["X1", "V2", "V0"]
            assert model.getAttr("VType") == ["B", "C", "I"]
            assert model.getAttr("ConstrName") == ["C0", "C1"]
            assert model.getAttr("Sense") == ["<", "="]
            assert model.getAttr("Obj") == [1, 3, -1]
            assert model.ObjCon == 8
            assert model.getAttr("LB")[-1] == -np.inf
            assert model.getAttr("UB")[0] == 1


def test_invalid_sparse_archive_disposes_partial_model(tmp_path, monkeypatch):
    closed = []
    partial = SimpleNamespace(dispose=lambda: closed.append(True))
    monkeypatch.setattr(_gurobi_solver.gp, "Model", lambda **_kw: partial)
    np.savez(tmp_path / "program.npz", row_ids=[1])
    with pytest.raises(KeyError):
        _gurobi_solver._load(tmp_path, None)
    assert closed == [True]
