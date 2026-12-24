"""Check row selection without expanding unrelated sparse columns."""

from gana import I, Prg, V
from gana.storage.symbols import SymbolStorage


def test_regular_rows_skip_column_reads(monkeypatch):
    """A full block needs only its length and relation."""
    p = Prg()
    p.i = I(size=3)
    p.x = V(p.i)
    p.upper = p.x <= 3
    p.balance = 2 * p.x == 1

    def unexpected(*_args):
        raise AssertionError

    monkeypatch.setattr(SymbolStorage, "template", unexpected)
    snapshot = p._native_export()
    rows, senses = snapshot.rows, snapshot.senses
    assert list(rows) == list(range(6))
    assert "".join(senses) == "<<<==="


def test_mixed_zero_rows(tmp_path, monkeypatch):
    """Only a declared nonnegative variable can lose its lower zero row."""
    monkeypatch.chdir(tmp_path)
    p = Prg("mixed")
    p.x, p.y = V(), V(nn=False)
    p.first = p.x >= 0
    p.second = p.y >= 0
    p.upper = p.x <= 0
    p.fixed = 2 * p.y == 0
    snapshot = p._native_export()
    assert list(snapshot.rows) == [0, 1, 3]
    assert "".join(snapshot.senses) == "<=<"
    p.mps()
    rows = (tmp_path / "mixed.mps").read_text().split("COLUMNS")[0].split()
    assert rows[-6:] == ["L", "C0", "E", "C1", "L", "C3"]
