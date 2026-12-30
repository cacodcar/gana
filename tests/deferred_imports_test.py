"""Exercise import and first use in an interpreter without pytest's imports."""

import json
import os
import sys
from inspect import unwrap
from pathlib import Path
from typing import get_type_hints

import pytest
from gurobipy import Model
from pandas import DataFrame
from ppopt.mplp_program import MPLP_Program

from gana import Prg
from gana.block import program
from gana.block.multiparametric import MPSolution, VariableMap
from gana.block.solution import Solution

pytest_plugins = ["pytester"]
ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("namespace", ["gana", "src.gana"])
def test_first_solve_and_feature_imports(pytester, monkeypatch, namespace):
    """Unused adapters stay unloaded through a deterministic solve."""
    monkeypatch.setenv(
        "PYTHONPATH", os.pathsep.join((str(ROOT), str(ROOT / "src")))
    )
    monkeypatch.setenv("MPLBACKEND", "Agg")
    monkeypatch.setenv("MPLCONFIGDIR", str(pytester.path))
    probe = pytester.makepyfile(
        """
        import json
        import sys
        from importlib import import_module

        tracked = {"IPython", "matplotlib", "pandas", "scipy", "gurobipy",
                   "ppopt", "highspy", "gana._native"}
        def loaded():
            return sorted(tracked.intersection(sys.modules))

        pkg = import_module(sys.argv[1])
        result = {"import": loaded()}
        program = import_module(sys.argv[1] + ".block.program")
        result["visible"] = {"GPModel", "MPLP_Program", "DataFrame"}.issubset(
            dir(program)
        )
        p = pkg.Prg()
        p.t = pkg.I(size=2)
        p.x = pkg.V(p.t)
        p.demand = p.x >= [2, 3]
        p.cost = pkg.inf(pkg.sigma(p.x) + 7)
        result["build"] = loaded()
        p.opt()
        result["values"] = p.solution.asdict()["x"]
        result["objective"] = p.obj()
        result["solve"] = loaded()
        result["table"] = p.make_B_df().shape
        result["table_type"] = type(p.make_B_df()).__name__
        result["sparse"] = p.A_sparse.shape
        plotting = import_module(sys.argv[1] + ".plotting")
        chart = plotting.line([2, 3])
        result["plot"] = isinstance(chart, plotting.Plot)
        result["layout"] = isinstance(plotting.grid([chart]), plotting.Layout)
        result["exports"] = all(
            key in dir(plotting) and hasattr(plotting, key)
            for key in plotting.__all__
        )
        result["missing"] = hasattr(plotting, "missing_chart")
        print(json.dumps(result))
        """
    )
    run = pytester.run(sys.executable, "-B", str(probe), namespace, timeout=60)
    assert run.ret == 0, run.stderr.str()
    data = json.loads(run.stdout.lines[-1])
    assert data["import"] == data["build"] == ["gana._native"]
    assert data["visible"]
    assert data["solve"] == ["gana._native", "highspy"]
    assert data["values"] == [2, 3] and data["objective"] == 12
    assert data["table"] == [2, 1] and data["table_type"] == "DataFrame"
    assert data["sparse"] == [2, 2]
    assert data["plot"] and data["layout"] and data["exports"]
    assert not data["missing"]


def test_feature_annotations_resolve_to_real_types():
    """Interactive inspection and imports agree on the original classes."""
    assert get_type_hints(Prg.make_B_df)["return"] is DataFrame
    assert get_type_hints(unwrap(Prg.gurobi))["return"] is Model
    assert get_type_hints(Prg.ppopt)["return"] is MPLP_Program
    assert get_type_hints(Prg.eval)["return"] == VariableMap[float]
    assert get_type_hints(Prg.solution.fget)["return"] == (
        Solution | MPSolution | None
    )
    assert program.MPLP_Program is MPLP_Program
    assert program.GPModel is Model
    assert not hasattr(program, "unknown_adapter")
