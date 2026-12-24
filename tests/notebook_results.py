"""Independent checks run against the programs built in tutorial kernels."""

import json
from pathlib import Path

import numpy as np
from highspy import HighsModelStatus
from numpy.testing import assert_allclose

TOL = 1e-7


def optimal(p, objective):
    """Check the objective in the direction declared by the program."""
    assert p.n_solutions == 1
    assert p.formulation.getModelStatus() == HighsModelStatus.kOptimal
    assert_allclose(p.obj(), objective, atol=TOL)
    return p.solution.asdict()


def diet(p):
    """Check all four requirements and the two binding nutrients."""
    food = optimal(p, 66 / 23)["x"]
    assert min(food) >= -TOL
    intake = (
        np.array([[40, 20, 10], [5, 40, 30], [20, 30, 40], [30, 50, 60]])
        @ food
    )
    assert_allclose(intake[:2], [80, 60], atol=TOL)
    assert np.all(intake[2:] >= [50 - TOL, 30 - TOL])
    assert_allclose(np.dot(food, [1, 2.5, 0.75]), p.obj(), atol=TOL)


def machine(p):
    """Reconstruct inventory and residual machine time in minutes."""
    units = optimal(p, 1.25)["prod"]
    assert_allclose(p.formulation.getObjectiveValue(), -1.25, atol=TOL)
    assert_allclose(units, [45, 6.25], atol=TOL)
    inventory = np.array(units) + np.array([30, 90]) - [75, 95]
    assert_allclose(inventory, [0, 1.25], atol=TOL)
    minutes = np.array([[50, 24], [30, 33]]) @ units
    assert_allclose([2400, 2100] - minutes, [0, 543.75], atol=TOL)


def batch(p1, p2):
    """Check profit and weekly hours without fixing an integer optimum."""
    hours = np.array([[0.8, 0.2, 0.3], [0.4, 0.3, 0], [0.2, 0, 0.1]])
    limits = np.array([20, 10, 5])
    for program, profit in ((p1, 525), (p2, 524)):
        quantities = optimal(program, profit)["nbatch"]
        assert_allclose(
            program.formulation.getObjectiveValue(), -profit, atol=TOL
        )
        assert_allclose(list(program.tmax), limits, atol=TOL)
        assert min(quantities) >= -TOL and quantities[2] <= 20 + TOL
        assert np.all(hours @ quantities <= limits + TOL)
        assert_allclose(np.dot([20, 6, 8], quantities), profit, atol=TOL)
    whole = p2.solution.asdict()["nbatch"]
    assert_allclose(whole, np.rint(whole), atol=TOL)


def energy(p):
    """Check the declared availability rows, including the slack third row."""
    result = optimal(p, 942000)
    capacity = result["cap_p"][0]
    generation = np.array(result["prod"][:3])
    factors = np.array([1, 0, 0.5])
    assert len(p.con_pv) == len(factors)
    for row, factor in zip(p.con_pv, factors, strict=True):
        assert row.leq and row.B == 0
        assert_allclose(row.A, [1, -factor], atol=TOL)
    assert np.all(generation <= factors * capacity + TOL)
    assert_allclose(generation, [150, 0, 50], atol=TOL)
    assert_allclose(result["inv"], [100, 0, 0], atol=TOL)
    assert_allclose(result["sell"], [50, 100, 50], atol=TOL)


def transport(p, s):
    """Check the marked point and the change in supplier at demand 350."""
    assert p.n_formulations == p.n_solutions == 1
    history = p.n_evaluation.copy()
    cases = [
        ((349, 0), 0, 62122),
        ((351, 0), 1, 62487),
        ((400, 300), 50, 116950),
    ]
    for demands, quantity, cost in cases:
        point = s.at(*demands)
        x = np.array([point[p.x[i]] for i in range(4)]).reshape(2, 2)
        assert x.min() >= -TOL
        assert np.all(x.sum(axis=1) <= [350 + TOL, 600 + TOL])
        assert_allclose(x.sum(axis=0), demands, atol=TOL)
        assert_allclose([x[1, 0], point.objective], [quantity, cost], atol=TOL)
    assert p.n_evaluation == history


def supplier(p, s):
    """The tie fixes the minimum cost but permits more than one allocation."""
    assert p.n_formulations == p.n_solutions == 1
    for price, order, cost in ((8, 2, 16), (8.5, 0, 16.75)):
        point = s.at(price)
        assert_allclose(point[p.order[0]], order, atol=TOL)
        assert_allclose(point[p.order[1]], 2 - order, atol=TOL)
        assert_allclose(point.objective, cost, atol=TOL)
    tie = s.at(8.375)
    assert len(tie.regions) == 2
    assert_allclose(tie.objective, 16.75, atol=TOL)
    assert not p.n_evaluation


def exchange(original, received):
    """Require a versioned result and a distinct, unsolved receiving model."""
    record = json.loads(Path("orders.json").read_text(encoding="utf-8"))
    assert record["format_version"] == 2 and record["status"] == "optimal"
    assert received is not original and received.n_formulations == 0
    assert received.n_solutions == 1
    assert_allclose(optimal(original, 26)["order"], [4, 1, 4], atol=TOL)
    assert_allclose(received.solution.asdict()["order"], [4, 1, 4], atol=TOL)
    assert_allclose(received.obj(), 26, atol=TOL)


def check(name, namespace):
    """Check the actual lesson objects without solving a second model."""
    if not __debug__:
        message = "Notebook checks require Python assertions."
        raise RuntimeError(message)
    checks = {
        "examples/diet.ipynb": (diet, "p"),
        "examples/machine.ipynb": (machine, "p"),
        "examples/batch.ipynb": (batch, "p1 p2"),
        "examples/energy.ipynb": (energy, "p"),
        "examples/supplier.ipynb": (supplier, "p s"),
        "examples/transport.ipynb": (transport, "p s"),
        "tutorials/import_solution.ipynb": (exchange, "original received"),
    }
    if name in checks:
        verify, names = checks[name]
        verify(*(namespace[key] for key in names.split()))
