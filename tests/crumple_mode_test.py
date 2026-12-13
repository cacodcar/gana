"""Check the choice of reductions on independent formulations."""

import pytest

from gana import I, Prg, V, inf, sigma, sup


def test_large_model_uses_aggressive_reductions_only_on_request(
    tmp_path, monkeypatch
):
    """Eliminating fixed and copied decisions preserves the optimum."""
    monkeypatch.chdir(tmp_path)
    m = Prg()
    m.i = I(size=2800)
    m.x, m.y, m.z = V(m.i), V(m.i), V(m.i)
    m.cap = m.x <= 4
    m.link = m.y == m.x
    m.lock = m.z == 7
    m.cost = sup(sigma(m.x))

    default = m.crumple()
    smaller = m.crumple(aggressive=True)
    explicit = m.crumple(aggressive=False)
    assert m.n_variables == m.n_constraints == 8400
    assert default.n_variables == explicit.n_variables == 8400
    assert default.n_constraints == explicit.n_constraints == 5600
    assert smaller.n_variables == 2800 and smaller.n_constraints == 0
    assert m.n_formulations == 3 and m.formulation is explicit

    default.opt()
    smaller.opt()
    assert default.obj() == smaller.obj() == -11200
    expected = [4] * 5600 + [7] * 2800
    for child in (default, smaller):
        assert child.crumple_report.restore(child.X[0]) == expected
    default.export_solution("default.json")
    explicit.import_solution("default.json")
    assert explicit.X == default.X
    with pytest.raises(ValueError, match="fingerprint"):
        smaller.import_solution("default.json")


def test_small_model_keeps_exact_substitution_in_both_modes():
    m = Prg()
    m.x, m.y = V(), V(nn=False)
    m.link = m.y == 2 * m.x + 3
    m.cost = inf(m.y + 1)
    for child in (m.crumple(), m.crumple(aggressive=True)):
        assert child.n_variables == 1 and child.n_constraints == 0
        assert child.C == [2] and child.active_objective.constant == 4
        assert child.crumple_report.restore([5]) == [5, 13]


@pytest.mark.parametrize("invalid", [1, None, "False"])
def test_invalid_mode_does_not_register_a_formulation(invalid):
    m = Prg()
    with pytest.raises(TypeError, match="aggressive"):
        m.crumple(aggressive=invalid)
    assert not m.formulations
