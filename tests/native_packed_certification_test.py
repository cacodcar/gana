"""Only exact Rust certificates can remove a packed inequality."""

from fractions import Fraction
from types import SimpleNamespace

import pytest

from gana import Prg, V
from gana.reduction import exact


def _program():
    """The third row is the sum of the first two."""
    model = Prg()
    x, y, z = V(), V(nn=False), V()
    model.x, model.y, model.z = x, y, z
    model.first = x + z <= 1
    model.second = y - z <= 2
    model.third = x + y <= 3
    return model


@pytest.mark.parametrize("weight", [1.0, 0.99])
def test_packed_proposals_require_exact_reconstruction(monkeypatch, weight):
    """A small residual must leave an inconclusive row in the program."""

    def reject(*_args):
        pytest.fail("The packed proof rebuilt Python auxiliary rows")

    def propose(costs, *, b_eq, **_kwargs):
        if b_eq != [1.0, 1.0, 0.0]:
            return SimpleNamespace(success=False, message="Not implied")
        weights = [weight, 1.0] + [0.0] * (len(costs) - 2)
        return SimpleNamespace(success=True, x=weights)

    monkeypatch.setattr(exact, "verify_implication", reject)
    monkeypatch.setattr(exact, "linprog", propose)
    source = _program()
    reduced = source.crumple()
    report = reduced.crumple_report
    assert report.checks == 3
    assert report.unresolved[0] == report.unresolved[1] == "Not implied"
    if weight == 1.0:
        assert reduced.n_constraints == 2
        assert report.row(2)[2:] == (
            "lp_implied",
            ((0, Fraction(1)), (1, Fraction(1))),
        )
        assert 2 not in report.unresolved
    else:
        assert reduced.n_constraints == 3
        assert report.unresolved[2] == "No exact certificate"
    assert source.n_constraints == 3


def test_proposal_error_never_publishes_a_partial_reduction(monkeypatch):
    """Propagate the first optimizer exception and keep the parent intact."""
    calls = []

    def raise_error(*_args, **_kwargs):
        calls.append(1)
        message = "Auxiliary optimizer failed"
        raise RuntimeError(message)

    monkeypatch.setattr(exact, "linprog", raise_error)
    source = _program()
    with pytest.raises(RuntimeError, match="Auxiliary optimizer failed"):
        source.crumple()
    assert calls == [1]
    assert source.n_formulations == 0
    assert source.n_constraints == 3
