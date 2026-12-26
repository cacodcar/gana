"""Check inventory by logical column before presolve, including free inputs."""

from operator import add, sub

import pytest
from highspy import HighsModelStatus

from gana import I, P, Prg, V, inf, sigma
from gana.backends.highs import prepare_solve
from gana.backends.native import algebra
from gana.indexing.ordered import OrderedFamily

# Current stock, predecessor, shared production, right hand side.
BALANCE = (
    (0, 2, 6, 0),
    (1, 0, 7, -1),
    (2, 1, 8, 0),
    (3, 5, 6, 0),
    (4, 3, 7, -1),
    (5, 4, 8, 0),
)


def inventory(production, demand, *, named=False):
    """Declare site-major stock followed by three shared hourly columns."""
    p = Prg()
    p.site = I("site_A", "site_B") if named else I(size=2)
    p.hour = I(size=3)
    p.stock = V(p.site, p.hour, nn=True)
    p.made = V(p.hour, lb=production, ub=production)
    p.demand = P(p.site, p.hour, _=demand)
    return p


def carry(p, cyclic):
    """Wrap explicitly by adding a disjoint last-hour contribution."""
    previous = p.stock(p.site, p.hour - 1)
    if cyclic:
        previous = previous + p.stock(p.site, p.hour + 2)
    return previous


def transferred(p):
    """Translate actual HiGHS input back to declaration IDs before running."""
    model, _, ids = prepare_solve(p, mps=False)
    assert ids is not None
    for n in range(model.getNumRow() - 6, model.getNumRow()):
        _, lower, upper, _ = model.getRow(n)
        _, indices, values = model.getRowEntries(n)
        assert lower == upper
        yield dict(zip(ids[indices], values, strict=True)), lower


@pytest.mark.parametrize("cyclic", [True, False])
@pytest.mark.parametrize("inspect", [True, False])
@pytest.mark.parametrize("production", [None, [1, 0, 0]])
def test_inventory_transfer(cyclic, inspect, production):
    p = inventory(production, [0, 1, 0] * 2)
    available = carry(p, cyclic) + p.made
    if inspect:
        assert available[1].matrix == {0: 1, 7: 1}
        assert available.latex()
    p.balance = p.stock == available - p.demand
    p.cost = inf(sigma(p.stock))
    expected = []
    for now, prior, made, rhs in BALANCE:
        row = {now: 1, made: -1}
        if cyclic or now % 3:
            row[prior] = -1
        expected.append((row, rhs))
    assert list(transferred(p)) == expected
    assert p.B[-6:] == [rhs for _, rhs in expected]
    for actual, (row, _) in zip(p.A[-6:], expected, strict=True):
        assert actual == [row.get(j, 0) for j in range(9)]
    if production:
        p.opt(using="highs")
        assert p.obj() == 2
        assert p.stock.output(aslist=True) == [1, 0, 0] * 2


@pytest.mark.parametrize("op", [add, sub])
@pytest.mark.parametrize("reverse", [True, False])
def test_shared_operand_before_assignment(op, reverse):
    p = inventory(None, [0] * 6)
    previous = carry(p, True)
    a, b = (p.made, previous) if reverse else (previous, p.made)
    result = op(a, b)
    for i, prior, made, _ in BALANCE:
        x, y = (made, prior) if reverse else (prior, made)
        assert result[i].matrix == {x: 1, y: op(0, 1)}
    trimmed = p.stock(p.site, (p.hour - 1)[1:]) + p.made
    assert [row.matrix for row in trimmed] == [
        {0: 1, 7: 1},
        {1: 1, 8: 1},
        {3: 1, 7: 1},
        {4: 1, 8: 1},
    ]


@pytest.mark.parametrize("cyclic", [True, False])
def test_last_hour_supply_requires_wrap(cyclic):
    p = inventory([0, 0, 1], [1, 0, 0] * 2)
    p.balance = p.stock - carry(p, cyclic) - p.made == -p.demand
    p.cost = inf(sigma(p.stock))
    model, _, _ = prepare_solve(p, mps=False)
    model.run()
    status = HighsModelStatus
    assert model.getModelStatus() == (
        status.kOptimal if cyclic else status.kInfeasible
    )


@pytest.mark.parametrize("named", [True, False])
def test_regular_inventory_without_python_alignment(monkeypatch, named):
    def forbidden(*args, **kwargs):
        message = "Python member or projection"
        raise AssertionError(message)

    p = inventory(None, [0, 1, 0, 1, 0, 0], named=named)
    with monkeypatch.context() as guard:
        guard.setattr(OrderedFamily, "member", forbidden)
        guard.setattr(algebra, "shared_projection", forbidden)
        with pytest.raises(AssertionError, match="Python member"):
            _ = p.hour[0]
        p.balance = p.stock == carry(p, True) + p.made - p.demand
        p.cost = inf(sigma(p.stock))
        rows = list(transferred(p))
    assert [rhs for _, rhs in rows] == [0, -1, 0, -1, 0, 0]
    assert (p.hour - 1)[1] is p.hour[0]
