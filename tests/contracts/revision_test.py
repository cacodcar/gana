"""F03, M03, O03. Read the accepted edit without resubmitting the model."""

import warnings

import pytest

from gana import Prg, V, _native, sup
from gana.backends.native import constraints, export, registration


def _unexpected(*args, **kwargs):
    pytest.fail(
        "Resubmitted a complete declaration or reconstructed an export"
    )


@pytest.mark.parametrize("matrix_first", [False, True])
def test_f03_m03_o03_accepted_scalar_edit(monkeypatch, matrix_first):
    p = Prg()
    p.x = V()
    monkeypatch.setattr(_native.Model, "commit", _unexpected)
    for module, name in (
        (registration, "_sources"),
        (constraints, "_compile_batches"),
        (export, "_domains"),
        (export, "_rows"),
        (export, "_costs"),
    ):
        monkeypatch.setattr(module, name, _unexpected, raising=False)
    p.cap = 2 * p.x + 3 <= 11
    p.income = sup(p.x)
    with p.reuse(solver=True):
        p.opt()
        assert p.obj() == 4 and p.cap.function.eval(4) == 0
        with pytest.warns(UserWarning, match="cap"):
            p.cap |= 4 * p.x + 3 <= 11
        if matrix_first:
            assert p.A == [[4]] and p.B == [8]
        assert p.cap.function.eval(2) == 0
        assert p.A == [[4]] and p.B == [8]
        p.opt()
        p.opt()
    assert p.obj() == 2 and p.obj(n_sol=0) == 4
    assert p.x[0].X == {0: 4, 1: 2, 2: 2}


@pytest.mark.parametrize("same_model", [True, False])
def test_m03_merge_warning_revision_is_local(monkeypatch, same_model):
    """A callback can edit another family in this program or a second one."""
    p, other = Prg(), Prg()
    p.x, other.x = V(), V()
    p.cap = p.x <= 10
    p.income = sup(p.x)
    p.opt()
    previous = p.cap
    generation = p._numerical_model.generation
    target = p if same_model else other

    def edit(message, *args, **kwargs):
        assert "cap" in str(message)
        assert p.cap is previous and p.B == [10]
        target.limit = target.x <= 3

    with warnings.catch_warnings():
        warnings.simplefilter("always", UserWarning)
        monkeypatch.setattr(warnings, "showwarning", edit)
        if same_model:
            with pytest.raises(RuntimeError, match="Program changed"):
                p.cap |= p.x <= 5
            assert p.cap is previous and p.B == [10, 3]
        else:
            p.cap |= p.x <= 5
            assert p.B == [5] and other.B == [3]
    assert p._numerical_model.generation == generation + 1
    p.opt()
    assert p.obj() == (3 if same_model else 5)
    assert p.obj(n_sol=0) == 10
