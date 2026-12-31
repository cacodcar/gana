"""Cross the compact and exact storage boundary without changing the model."""

import json
from unittest.mock import patch

import pytest
from highspy import Highs, HighsStatus

from gana import I, Prg, T, V, inf, sigma
from gana.backends.native.export import parametric_inputs
from gana.indexing.ordered import OrderedFamily
from gana.storage.symbols import SymbolMap, SymbolStorage

from .exact_inputs import integer
from .objective_copy_test import roundtrip


@pytest.mark.parametrize("restore", ["deepcopy", "pickle"])
def test_theta_box_preserves_registration_order_and_precision(restore):
    p = Prg()
    p.i, p.j = I(size=2), I(size=1)
    n = 1 << 160
    p.t = T(p.i, _=[(n, n + 1), (-3, 2)], mutable=True)
    p.extra = T(_=(-4, 9))
    p.t |= T(p.j, _=(8, 8))
    q = roundtrip(p, restore)
    with patch.object(SymbolStorage, "member", side_effect=AssertionError):
        assert q.CrB == [n + 1, -n, 2, 3, 9, 4, 8, -8]
        assert q.t.CrB == [n + 1, -n, 2, 3, 8, -8]
    assert q.t[2].n == 3


def test_projection_reads_the_registered_box_without_scalar_members():
    p = Prg()
    p.x = V()
    p.t = T(_=(1, 4))
    p.demand = p.x >= p.t
    p.goal = inf(p.x)
    with patch.object(SymbolStorage, "member", side_effect=AssertionError):
        data = parametric_inputs(p)
    assert data["b_t"].ravel().tolist() == [4, -1]
    assert data["F"].tolist() == [[-1], [0]]


@pytest.mark.parametrize("theta", [True, False])
def test_growth_accepts_only_new_columns_without_expanding_axes(theta):
    p = Prg()
    p.i, p.j = I(size=3), I(size=2)
    if theta:
        p.t = T(p.i, _=(2, 4), mutable=True)
        p.extra = T(_=(9, 10))
    else:
        p.x = V(p.i, mutable=True)
        p.other = V()
    with (
        patch.object(SymbolMap, "__contains__", side_effect=AssertionError),
        patch.object(OrderedFamily, "member", side_effect=AssertionError),
    ):
        if theta:
            p.t |= T(p.i, _=(20, 40))
            p.t |= T(p.j, _=(5, 7))
        else:
            p.x |= V(p.i)
            p.x |= V(p.j)
    family = p.t if theta else p.x
    assert [v.n for v in family] == [0, 1, 2, 4, 5]
    if theta:
        assert p.CrB == [4, -2] * 3 + [10, -9] + [7, -5] * 2


def test_exact_sum_keeps_occurrences_and_uses_the_shared_mps_writer(tmp_path):
    p = Prg()
    p.i = I(size=2)
    p.x = V(p.i)
    n = 1 << 160
    f = integer(n + 1) * p.x - integer(n) * p.x
    total = sigma(f)
    assert total[0].A == [n + 1, -n, n + 1, -n]
    assert total[0].P == [0, 0, 1, 1]
    p.need = total >= 2
    p.goal = inf(total + 1)
    stem = tmp_path / "exact"
    with patch.object(Prg, "cons", side_effect=AssertionError):
        assert p.A == [[-1, -1]]
        p.mps(str(stem))
    solver = Highs()
    solver.setOptionValue("output_flag", False)
    assert (
        solver.readModel(str(stem.with_suffix(".mps"))) != HighsStatus.kError
    )
    solver.run()
    assert solver.getObjectiveValue() == 3


@pytest.mark.parametrize(
    "payload", [None, [], [[1]], [[1], 1, 1], [None, 1], [1, 1]]
)
def test_malformed_legacy_json_preserves_solution(tmp_path, payload):
    p = Prg(history_limit=1)
    p.x = V()
    p.need = p.x >= 1
    p.goal = inf(p.x)
    p.opt()
    previous = p.solution
    path = tmp_path / "legacy.json"
    path.write_text(json.dumps(payload))
    with pytest.raises(ValueError):
        p.import_solution(path)
    assert p.solution is previous and list(p.solutions) == [0]


@pytest.mark.parametrize("power", [54, 126, 127, 160, 290])
def test_lower_bound_and_negation_keep_exact_occurrences(power):
    p = Prg()
    p.i = I(size=2)
    p.x = V(p.i)
    n = 1 << power
    f = integer(n + 1) * p.x - integer(n) * p.x
    p.minimum = f >= 1
    p.total = sigma(f) >= 2
    assert p.A == [[-1, 0], [0, -1], [-1, -1]]
    assert p.B == [-1, -1, -2]
    assert (-f)[0].matrix == {0: -1}
    p.goal = inf(sigma(p.x))
    p.opt()
    assert p.obj() == 2 and p.X[0] == [1, 1]


def test_wide_rows_do_not_force_unrelated_packed_rows_into_python():
    p = Prg()
    p.i = I(size=2)
    p.x = V(p.i)
    p.t = T(p.i, _=(1, 3))
    p.balance = p.x == p.t
    n = 1 << 160
    p.floor = integer(n + 1) * p.x - integer(n) * p.x >= 2
    with patch.object(type(p.balance), "__iter__", side_effect=AssertionError):
        assert p.A == [[-1, 0], [0, -1], [1, 0], [0, 1]]
        assert p.F == [[0, 0], [0, 0], [1, 0], [0, 1]]
        assert p.B == [-2, -2, 0, 0]
