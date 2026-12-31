"""Protect validation across solver input batches and saved model revisions."""

import pytest

from gana import I, P, Prg, V, sigma, sup
from gana.backends import _highs_solver

from .objective_copy_test import roundtrip


@pytest.mark.parametrize("position", [8191, 8192])
def test_finite_limit_checked_on_both_sides_of_a_batch(tmp_path, position):
    """A finite row must survive even at the end of a full MPS batch."""
    width = 8193
    p = Prg()
    p.hour = I(size=width)
    p.x = V(p.hour)
    limits = [2] * width
    limits[position] = 1e16
    p.cap = P(p.hour, _=limits)
    p.limit = p.x <= p.cap
    p.cost = sup(sigma(p.x))
    stem = tmp_path / "limits"
    p.mps(str(stem))
    path = str(stem.with_suffix(".mps"))
    safe = _highs_solver.read_model(path, {"output_flag": False})
    assert safe.getNumNz() == width
    assert list(safe.getLp().row_upper_) == limits
    with pytest.raises(ValueError, match="infinite_bound"):
        _highs_solver.read_model(path, {"infinite_bound": 1e16})


def test_reopened_model_requires_both_replaced_dependencies_to_be_repaired():
    """Restoring a constraint must not silently revive the old objective."""
    p = Prg(overwrite=True)
    p.x = V()
    p.cap = p.x <= 2
    p.cost = sup(p.x)
    with pytest.warns(UserWarning, match="overwritten"):
        p.x = V(itg=True)
    restored = roundtrip(p, "pickle")
    with pytest.warns(UserWarning, match="overwritten"):
        restored.cap = restored.x <= 5.5
    with pytest.raises(ValueError, match="replaced"):
        restored.opt()
    assert restored.n_solutions == 0
    restored.cost = sup(3 * restored.x)
    restored.opt()
    assert restored.obj() == 15
    assert restored.x.output(aslist=True) == [5]
