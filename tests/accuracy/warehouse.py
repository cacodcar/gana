"""Run explicitly with the pinned OR-Library inputs in the working directory."""

from hashlib import sha256
from pathlib import Path

import numpy as np
import pytest
from highspy import HighsModelStatus

from gana import I, P, Prg, V, inf, sigma


@pytest.mark.parametrize(
    "name,digest,optimum",
    [
        (
            "cap41",
            "31fa9f6ad3c684c66392f0ad5dfa3dcd0262a404ea02a79238f9a1200071358e",
            1040444.375,
        ),
        (
            "cap71",
            "dda7a533a674bd5c82766f58aa3ccb995f9cf7f776210f9aa1a7a49406ded8dc",
            932615.750,
        ),
    ],
)
def test_warehouse(name, digest, optimum):
    data = Path(name + ".txt").read_bytes()
    assert sha256(data).hexdigest() == digest
    numbers = np.fromstring(data.decode("ascii"), sep=" ")
    assert numbers[:2].tolist() == [16, 50]
    capacities, fees = numbers[2:34].reshape(16, 2).T
    customers = numbers[34:].reshape(50, 17)
    demands, prices = customers[:, 0], customers[:, 1:]
    m = Prg()
    m.customer, m.site = I(size=50), I(size=16)
    m.capacity, m.fee = (
        P(m.site, _=capacities.tolist()),
        P(m.site, _=fees.tolist()),
    )
    m.demand = P(m.customer, _=demands.tolist())
    m.price = P(m.customer, m.site, _=prices.flatten().tolist())
    m.active = V(m.site, bnr=True)
    m.share = V(m.customer, m.site, lb=0, ub=1)
    m.cover = sigma(m.share, m.site) == 1
    m.link = m.share <= m.active
    m.supply = sigma(m.demand * m.share, m.customer) <= m.capacity * m.active
    m.cost = inf(sigma(m.fee * m.active) + sigma(m.price * m.share))
    m.opt()
    assert m.formulation.getModelStatus() == HighsModelStatus.kOptimal
    assert m.obj() == pytest.approx(optimum, abs=1e-5)
    active = np.array(m.active.output(aslist=True))
    shares = np.array(m.share.output(aslist=True)).reshape(50, 16)
    np.testing.assert_allclose(
        active, active.round().clip(0, 1), rtol=0, atol=1e-7
    )
    assert np.all(shares >= -1e-7) and np.all(shares <= active + 1e-7)
    np.testing.assert_allclose(shares.sum(axis=1), 1, rtol=0, atol=1e-7)
    assert np.all(demands @ shares <= capacities * active + 1e-6)
    assert fees @ active + (prices * shares).sum() == pytest.approx(
        optimum, abs=1e-5
    )
