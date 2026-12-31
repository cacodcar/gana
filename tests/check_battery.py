"""Run the six homepage formulations and the three companion examples."""

import sys
from contextlib import chdir, redirect_stdout
from io import StringIO
from math import isclose
from pathlib import Path
from runpy import run_path
from tempfile import TemporaryDirectory

from bs4 import BeautifulSoup
from highspy import Highs, HighsModelStatus

BILLS = {
    "multiscale": 620,
    "variables": 620,
    "multiparametric": 465,
    "symbolic-parameters": 620,
    "reoptimization": 560,
    "reduction": 620,
}


def run(source):
    """Give each snippet its own globals without relying on stdout."""
    path = Path("example.py")
    path.write_text(source, encoding="utf-8")
    with redirect_stdout(StringIO()):
        return run_path(str(path))


def check_export():
    solver = Highs()
    solver.readModel("battery.mps")
    solver.run()
    assert solver.getModelStatus() == HighsModelStatus.kOptimal
    assert isclose(solver.getObjectiveValue(), 620)


def check_view(name, source, result, saved):
    case = run(source)
    p = case["p"]
    solved = case.get("q", p)
    bill = BILLS[name]
    assert f"${bill}" in result.text
    assert saved["text"] == result.select_one("samp").text
    assert [m["data-tex"] for m in result.select(".math")] == saved["math"]
    assert len(result.select("math")) == len(saved["math"]) > 0
    assert all(not v.itg for v in (p.grid, p.soc))
    if name == "multiparametric":
        assert not p.packs.itg
        assert tuple(map(tuple, case["s"].bounds)) == ((1, 3),)
        point = case["s"].at(1.5)
        assert isclose(point.objective, bill)
        assert isclose(point.values[p.packs[0]], 1.5)
        assert "3 MWh" in result.text
        return
    assert p.packs.itg and isclose(solved.obj(), bill)
    assert solved.packs.output(aslist=True) == [saved["packs"]]
    if name == "multiscale":
        assert p.grid.bar().data[0].values == (4, 4, 0, 0)
        baseline = run(
            source.replace("p.opt()", "p.zero = p.packs == 0\np.opt()")
        )
        assert baseline["p"].obj() == 800
        assert "$800" in result.text and "$180" in result.text
    elif name == "variables":
        assert p.packs.bar().data[0].values == (2,)
    elif name == "reoptimization":
        assert p.packs.bar().data[0].values == (0,)
    elif name == "reduction":
        assert (p.n_constraints, solved.n_constraints) == (12, 7)
        assert "12, 7" in result.samp.text
        assert tuple(case["values"]["soc"].values()) == (2, 4, 2, 0)
        assert tuple(case["values"]["grid"].values()) == (4, 4, 0, 0)


def check_companions(model, result):
    for key in ("display", "plotting", "solver"):
        with TemporaryDirectory() as work, chdir(work):
            p = run(model(key))["p"]
            assert isclose(p.obj(), 620)
            if key == "display":
                assert len(p.flow) == 4 and result.math
                assert p.flow.latex() in result.select(".math")[2]["data-tex"]
            elif key == "plotting":
                values = tuple(
                    int(v.contents[0])
                    for v in result.select(".battery-chart span")
                )
                assert values == p.soc.bar().data[0].values == (2, 4, 2, 0)
            else:
                check_export()
        print(f"{key}: 620")


def check_homepage(html):
    examples = Path(__file__).resolve().parents[1] / "docs/_examples.py"
    context = run_path(str(examples))
    model = context["model"]
    saved = context["battery_results"]()
    page = BeautifulSoup(html, "html.parser")
    programs = page.select(".battery-code pre code")
    answers = page.select(".battery-output")
    assert [answer["data-view"] for answer in answers] == list(BILLS)
    for name, program, result in zip(BILLS, programs, answers, strict=True):
        source = model(name)
        assert program.get_text() == source
        with TemporaryDirectory() as work, chdir(work):
            check_view(name, source, result, saved[name])
        print(f"{name}: {BILLS[name]}")
    check_companions(model, answers[0])


if __name__ == "__main__":
    check_homepage(Path(sys.argv[1]).read_text(encoding="utf-8"))
