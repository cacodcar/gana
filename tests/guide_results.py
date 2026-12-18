"""Check the worked decisions independently of the displayed prose."""

from pathlib import Path

from highspy import HighsModelStatus
from numpy.testing import assert_allclose


def purchase(program):
    """The expensive delivery is unavoidable at the original prices."""
    assert_allclose(program.solution.asdict()["order"], [4, 1, 4])
    assert_allclose(program.obj(), 26)


def facility(ns):
    """Both demands fit one center, but opening two pays in the second case."""
    for program, cost, opened, deliveries in (
        (ns["east_only"], 14.5, [1, 0], [2.5, 1.5, 0, 0]),
        (ns["both"], 17, [1, 1], [2.5, 0, 0, 2.5]),
    ):
        assert (
            program.formulation.getModelStatus() == HighsModelStatus.kOptimal
        )
        result = program.solution.asdict()
        assert_allclose(result["open"], opened, atol=1e-7)
        assert_allclose(result["ship"], deliveries, atol=1e-7)
        assert_allclose(program.obj(), cost)


def check(name, ns):
    """Read each guide's actual variables in its own kernel."""
    if name == "examples/facility.ipynb":
        facility(ns)
        return
    if not name.startswith("tutorials/"):
        return
    slug = Path(name).stem
    modeling(slug, ns)
    solutions(slug, ns)
    exchange(slug, ns)


def modeling(slug, ns):
    """Check expressions, declared coordinates and the resulting order."""
    p = ns.get("p")
    match slug:
        case "elements" | "inspect-solution":
            purchase(p)
        case "symbolic-parameters":
            assert p.is_symbolic and not ns["plan"].is_symbolic
            assert not p.n_solutions and not p.n_formulations
            purchase(ns["plan"])
        case "sigma":
            result = p.solution.asdict()
            assert_allclose(result["outbound"], [6, 15])
            assert_allclose(result["inbound"], [5, 7, 9])
            assert_allclose(p.obj(), 21)
            assert_allclose(list(p.capacity), [8, 13])
        case "selection":
            assert_allclose(ns["q"].solution.asdict()["stock"], [4, 6, 8])
        case "sparse":
            assert_allclose(p.solution.asdict()["assign"], [1, 0, 1, 0])
            assert_allclose(p.obj(), 3)
        case "indices":
            assert list(p.both) == [p.elm]
            assert len(p.any_time) == 3 and len(p.one_shift) == 2
        case "multiscale":
            assert_allclose(p.solution.asdict()["desks"], [12, 9])
            assert_allclose(ns["q"].solution.asdict()["rented"], [12, 9])


def solutions(slug, ns):
    """Check solve history, objectives and comparisons."""
    p = ns.get("p")
    match slug:
        case "objectives":
            assert p.n_objectives == p.n_solutions == 2
            assert_allclose(ns["profit"], 7)
            assert_allclose(p.solution.asdict()["parts"], [1])
        case "solver":
            status = p.formulation.getModelStatus()
            assert status == HighsModelStatus.kInfeasible
            assert p.n_solutions == ns["prior"] == 1
        case "reoptimization":
            assert_allclose(ns["original"][1], [4, 1, 4])
            assert_allclose(ns["revised"][1], [4, 4, 1])
            assert_allclose(ns["quiet"][1], [4, 1, 4])
            assert_allclose(
                [ns[key][2] for key in ("original", "revised", "quiet")],
                [26, 16, 22],
            )
            assert (p.n_formulations, p.n_solutions) == (4, 3)
        case "plotting":
            for i, order in enumerate(([4, 1, 4], [4, 4, 1])):
                assert_allclose(p.order.output(n_sol=i, aslist=True), order)
            assert Path("orders.svg").stat().st_size > 0
        case "reduction":
            purchase(p)
            reduced = ns["reduced"]
            assert reduced.n_constraints == 1 < p.n_constraints
            assert_allclose(reduced.obj(), p.obj())
            assert_allclose(list(ns["recovered"]["order"].values()), [4, 1, 4])


def exchange(slug, ns):
    """Check file exchange and critical region queries."""
    match slug:
        case "export":
            assert "ROWS" in Path("parcel.mps").read_text(encoding="utf-8")
        case "multiparametric":
            assert len(ns["tie"].regions) == 2
            assert_allclose(ns["delivery"][ns["q"].x[2]], 50)
            assert_allclose(ns["delivery"].objective, 116950)
        case "import_solution":
            sample = Path(__file__).resolve().parents[1] / "docs/_static"
            received = ns["purchasing_plan"]()
            received.import_solution(str(sample / "orders.json"))
            assert_allclose(received.solution.asdict()["order"], [4, 1, 4])
            assert_allclose(received.obj(), 26)
            different = ns["purchasing_plan"]()
            different.extra = different.order[0] <= 2
            try:
                different.import_solution(str(sample / "orders.json"))
            except ValueError as exc:
                assert "fingerprint" in str(exc)
            else:
                message = "The new bound should invalidate the saved solution."
                raise AssertionError(message)
            assert different.n_solutions == 0
