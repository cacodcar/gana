"""Run the nine programs exactly as they appear on the built homepage."""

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
    "display": 620,
    "variables": 620,
    "multiparametric": 465,
    "symbolic-parameters": 620,
    "reoptimization": 560,
    "reduction": 620,
    "plotting": 620,
    "solver": 620,
}


def run(source):
    """Give each snippet its own globals and capture its printed answer."""
    path = Path("example.py")
    path.write_text(source, encoding="utf-8")
    output = StringIO()
    with redirect_stdout(output):
        namespace = run_path(str(path))
    return namespace, output.getvalue().splitlines()


def check_export():
    solver = Highs()
    solver.readModel("battery.mps")
    solver.run()
    assert solver.getModelStatus() == HighsModelStatus.kOptimal
    assert isclose(solver.getObjectiveValue(), 620)


def check_view(name, source, result):
    case, output = run(source)
    p = case["p"]
    bill = BILLS[name]
    assert any(
        isclose(float(line.split()[-1]), bill)
        for line in output
        if line and line.split()[-1].replace(".", "", 1).isdigit()
    )
    if name in {
        "multiscale",
        "multiparametric",
        "symbolic-parameters",
        "reoptimization",
        "reduction",
        "solver",
    }:
        assert f"${bill}" in result.text
    if name == "multiscale":
        assert p.grid.bar().data[0].values == (4, 4, 0, 0)
        baseline, _ = run(
            source.replace("p.opt()", "p.zero = p.packs == 0\np.opt()")
        )
        assert baseline["p"].obj() == 800
        assert "$800" in result.text and "$180" in result.text
    elif name == "display":
        assert len(p.flow) == 4 and result.math
    elif name == "variables":
        assert p.packs.bar().data[0].values == (2,)
    elif name == "multiparametric":
        assert isclose(case["s"].at(1.5).values[p.packs[0]], 1.5)
    elif name == "reoptimization":
        assert p.packs.bar().data[0].values == (0,)
    elif name == "reduction":
        assert (p.n_constraints, case["q"].n_constraints) == (12, 7)
        assert any(line.startswith("12 7 ") for line in output)
    elif name == "plotting":
        bars = result.select(".battery-chart span")
        values = tuple(int(bar.contents[0]) for bar in bars)
        assert values == p.soc.bar().data[0].values == (2, 4, 2, 0)
    elif name == "solver":
        check_export()
    print(f"{name}: {bill}")


def check_homepage(html):
    examples = Path(__file__).resolve().parents[1] / "docs/_examples.py"
    model = run_path(str(examples))["model"]
    page = BeautifulSoup(html, "html.parser")
    programs = page.select(".battery-code pre code")
    answers = page.select(".battery-result")
    assert [answer["data-view"] for answer in answers] == list(BILLS)
    for name, program, result in zip(BILLS, programs, answers, strict=True):
        source = model(name)
        assert program.get_text() == source
        with TemporaryDirectory() as work, chdir(work):
            check_view(name, source, result)


if __name__ == "__main__":
    check_homepage(Path(sys.argv[1]).read_text(encoding="utf-8"))
