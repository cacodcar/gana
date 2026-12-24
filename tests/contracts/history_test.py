"""P07, M01 and M03. Shrink interleaved data writes, reads and solves."""

import pytest
from hypothesis import settings
from hypothesis import strategies as st
from hypothesis.stateful import RuleBasedStateMachine, invariant, rule

from gana import I, P, Prg, V, inf, sigma

from .cases import examples, positive, rows


class Procurement(RuleBasedStateMachine):
    """Each bid captures prices and buys one unit at the lowest price."""

    def __init__(self):
        super().__init__()
        self.model = m = Prg()
        m.site = I("north", "south")
        self.prices = [2, 3]
        m.p = P(m.site, _=self.prices.copy())
        m.x = V(m.site)
        m.order = sigma(m.x) == 1
        self.history = []
        self.bids = []
        self.bid()

    @rule(site=st.integers(0, 1), price=positive, by_key=st.booleans())
    def revise(self, site, price, by_key):
        m = self.model
        if by_key:
            m.p.map[m.site[site],] = price
        else:
            m.p._[site] = price
        self.prices[site] = price

    @rule()
    def bid(self):
        m = self.model
        name = f"bill_{len(self.bids)}"
        setattr(m, name, inf(sigma(m.p * m.x)))
        self.bids.append((getattr(m, name), self.prices.copy()))

    @rule()
    def inspect(self):
        m = self.model
        assert m.order[0].matrix == {0: 1, 1: 1}
        assert m.x[0].cons_by[0] is m.order[0]

    @rule()
    def reject_foreign_owner(self):
        foreign = Prg()
        foreign.site = I("north", "south")
        foreign.x = V(foreign.site)
        with pytest.raises((TypeError, ValueError)):
            self.model.invalid = foreign.x <= 1
        assert not hasattr(self.model, "invalid")
        assert foreign.n_constraints == 0

    @rule()
    def buy(self):
        m = self.model
        m.opt()
        prices = self.bids[-1][1]
        values = list(m.X[len(self.history)])
        assert min(values) >= 0 and sum(values) == pytest.approx(1)
        assert sum(v * p for v, p in zip(values, prices)) == min(prices)
        self.history.append(values)

    @invariant()
    def consistent(self):
        m = self.model
        assert list(m.p) == list(m.p.map.values()) == self.prices
        assert m.C == self.bids[-1][1]
        rows(m, [[1, 1]], [1])
        for objective, prices in self.bids:
            assert list(objective.C) == prices
        assert m.n_solutions == len(self.history)
        for j, values in enumerate(self.history):
            assert m.solutions[j].asdict()["x"] == values


TestP07M01M03Procurement = Procurement.TestCase
TestP07M01M03Procurement.settings = settings(
    max_examples=examples,
    stateful_step_count=12,
    deadline=None,
    print_blob=True,
)
