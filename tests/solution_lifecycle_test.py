"""Verify history across a time limit, an edited solve and a file import."""

import json

import pytest
from highspy import Highs, HighsModelStatus, HighsSolution

from gana import Prg, V, sup


@pytest.mark.parametrize("reuse", [False, True])
@pytest.mark.parametrize("incumbent", [False, True])
def test_time_limit_and_recovery(tmp_path, monkeypatch, reuse, incumbent):
    """Control the termination report without depending on a wall clock."""
    m = Prg()
    m.x = V()
    m.limit = m.x <= 3
    m.value = sup(2 * m.x + 5)
    expected = [(3, 11, "optimal")]
    with m.reuse(solver=reuse):
        m.opt()
        m.limit |= m.x <= 1
        with monkeypatch.context() as report:
            report.setattr(
                Highs, "getModelStatus", lambda _: HighsModelStatus.kTimeLimit
            )
            if not incumbent:
                report.setattr(Highs, "getSolution", lambda _: HighsSolution())
            m.opt()
        if incumbent:
            assert m.status == "incumbent" and m.current_solution_id == 1
            expected.append((1, 7, "incumbent"))
        else:
            assert m.status == "no_solution" and m.current_solution_id is None
        assert m.n_solutions == len(expected)
        assert m.obj() == expected[-1][1]
        m.limit |= m.x <= 4
        m.repriced = sup(3 * m.x - 2)
        m.opt()
        assert m.status == "optimal" and m.current_solution_id == len(expected)
        expected.append((4, 10, "optimal"))

    for n, (decision, value, status) in enumerate(expected):
        path = tmp_path / f"{n}.json"
        m.export_solution(path, n_sol=n)
        result = json.loads(path.read_text())
        assert result["status"] == status
        assert result["objective_value"] == m.obj(n_sol=n) == value
        assert result["values"]["V0"] == m.X[n][0] == decision
