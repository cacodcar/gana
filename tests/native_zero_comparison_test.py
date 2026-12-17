"""Guard native compilation for comparisons against an exact zero.

A scalar zero is an algebraic identity, but the containing inequality or
equality still needs a compiled expression (not a raw V) so the entire
program remains eligible for native sparse export.
"""

import pytest

from gana import I, Prg, V
from gana.backends.native.constraints import NativeConstraint


@pytest.mark.parametrize(
    ("relation", "expected_rows"),
    [("upper", 3), ("equal", 3), ("lower", 0)],
)
def test_zero_comparison_preserves_native_constraint_and_rows(
    relation, expected_rows
):
    """Upper zero bounds are necessary; declared nonnegativity is redundant."""
    p = Prg()
    p.i = I(size=3)
    p.x = V(p.i)
    constraint = {
        "upper": lambda: p.x <= 0,
        "equal": lambda: p.x == 0,
        "lower": lambda: p.x >= 0,
    }[relation]()
    p.bound = constraint

    assert isinstance(p.bound, NativeConstraint)
    assert "_legacy_cache" not in p.bound.__dict__
    exported = p._native_export()
    assert exported is not None
    assert exported.compiled is not None
    assert len(exported.rows) == expected_rows

    if relation == "upper":
        assert not p.bound.nn
        assert p.A == [[1, 0, 0], [0, 1, 0], [0, 0, 1]]
        assert p.B == [0, 0, 0]


def test_small_zero_bound_does_not_demote_large_native_export(
    tmp_path, monkeypatch
):
    """One five-row bound must not force 1500 unrelated rows into Python."""
    p = Prg(name="zero_bound")
    p.i, p.short = I(size=1500), I(size=5)
    p.x, p.extra = V(p.i), V(p.short)
    p.core = p.x <= 3
    p.zero = p.extra <= 0

    assert all(isinstance(c, NativeConstraint) for c in p.constraint_sets)
    exported = p._native_export()
    assert exported is not None
    assert exported.compiled is not None
    assert len(exported.rows) == 1505
    assert all("_legacy_cache" not in c.__dict__ for c in p.constraint_sets)

    monkeypatch.chdir(tmp_path)
    p.mps()
    contents = (tmp_path / "zero_bound.mps").read_text(encoding="utf-8")
    assert "ENDATA" in contents
    assert "C1504" in contents
    assert all("_legacy_cache" not in c.__dict__ for c in p.constraint_sets)
