"""Keep small residuals visible without warning about ordinary rounding."""

import json
import warnings

import pytest

from gana import NumericalWarning, Prg, V, inf

from .exact_inputs import integer


@pytest.mark.parametrize("wide", [False, True])
def test_large_balances_do_not_hide_small_violations(tmp_path, wide):
    p = Prg()
    p.x, p.y, p.z, p.w = V(), V(), V(), V()
    p.balance = p.x + p.y - p.z == 0
    p.fine = p.w == 0
    if wide:
        p.extra = integer(2**140) * p.w <= integer(2**140)
    p.goal = inf(p.x)
    path = tmp_path / "point.json"
    offset = int(wide)
    for delta in (0, 2**-27):
        path.write_text(json.dumps([[2**28, 2**-25, 2**28, delta], 2**28]))
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", NumericalWarning)
            p.import_solution(path)
            report = p.diagnostics()
        assert report.max_row_violation == 2**-25
        assert report.row == offset
        if not delta:
            assert not caught
        else:
            assert len(caught) == 1 and caught[0].category is NumericalWarning
            assert f"row {offset + 1} violation" in str(caught[0].message)
            assert f"row {offset} violation" not in str(caught[0].message)
