import json
import pickle

import gurobipy as gp
import pytest

from src.gana.block.program import Prg
from src.gana.operators.composition import inf, sup
from src.gana.operators.sigma import sigma
from src.gana.sets.index import I
from src.gana.sets.parameter import P
from src.gana.sets.variable import V


@pytest.fixture
def psmall():
    p_ = Prg()
    p_.i = I(size=2)
    p_.ri = I("r")
    p_.x = V(p_.i)
    p_.y = V(p_.ri)
    p_.c1 = p_.x(p_.i[0]) + p_.x(p_.i[1]) <= 12
    p_.c2 = 2 * p_.x(p_.i[0]) + p_.x(p_.i[1]) <= 16
    p_.c3 = 4 * p_.y(p_.r) == 40
    p_.o = sup(40 * p_.x(p_.i[0]) + 30 * p_.x(p_.i[1]) - p_.y(p_.r))
    p_.opt()
    return p_


def test_solsmall(psmall):
    assert psmall.variables == [psmall.x[0], psmall.x[1], psmall.y[0]]
    assert psmall.obj() == -390.0
    upper = [[1.0, 1.0, 0], [2.0, 1.0, 0]]
    equal = [[0, 0, 4.0]]
    bounds = [[-1.0, 0, 0], [0, -1.0, 0], [0, 0, -1.0]]
    rhs = [12.0, 16.0, 40.0]
    assert psmall.G == upper
    assert psmall.H == equal
    assert psmall.NN == bounds
    assert psmall.A == upper + equal
    assert psmall.A_with_NN == upper + equal + bounds
    assert psmall.B == rhs
    assert psmall.B_with_NN == [*rhs, 0, 0, 0]
    assert psmall.C == [-40.0, -30.0, 1.0]


@pytest.fixture
def p_energy():
    p = Prg()
    p.y = I(size=1)
    p.q = I(size=3)
    p.res_cons = I("solar")
    p.res_dem = I("power")
    p.res_stg = I("charge")
    p.res = p.res_cons | p.res_dem | p.res_stg
    p.pro_var = I("pv")
    p.pro_cer = I("li", "li_d")
    p.pro = p.pro_var | p.pro_cer
    p.dm_fac = P(p.power, p.q, _=[0.5, 1, 0.5])
    p.pv_fac = P(p.pv, p.q, _=[1, 0, 0.5])
    p.demand = P(p.res_dem, p.q, _=[100] * 3)
    p.capex = P(p.pro, p.y, _=[5000, 1000, 0])
    p.fopex = P(p.pro, p.y, _=[500, 100, 0])
    p.vopex = P(p.pro, p.y, _=[10, 50, 0])
    p.capp = V(p.pro, p.y)
    p.caps = V(p.res_stg, p.y)
    p.sell = V(p.res_dem, p.q)
    p.con = V(p.res_cons, p.q)
    p.inv = V(p.res_stg, p.q)
    p.prod = V(p.pro, p.q)
    p.ex_cap = V(p.pro, p.y)
    p.ex_fop = V(p.pro, p.y)
    p.ex_vop = V(p.pro, p.y)

    p.con_vopex = p.ex_vop(p.pro, p.y) == p.vopex(p.pro, p.y) * sigma(
        p.prod(p.pro, p.q),
        p.q,
    )
    p.con_capmax = p.capp(p.pro, p.y) <= 200
    p.con_capstg = p.caps(p.charge, p.y) <= 200
    p.con_consmax = p.con(p.res_cons, p.q) <= 200
    p.con_sell = p.sell(p.power, p.q) >= p.dm_fac(p.power, p.q) * p.demand(
        p.power,
        p.q,
    )
    p.con_pv = p.prod(p.pv, p.q) <= p.pv_fac(p.pv, p.q) * p.capp(p.pv, p.y)
    p.con_prod = p.prod(p.pro_cer, p.q) <= p.capp(p.pro_cer, p.y)
    p.con_inv = p.inv(p.charge, p.q) <= p.caps(p.charge, p.y)
    p.con_capex = p.ex_cap(p.pro, p.y) == p.capex(p.pro, p.y) * p.capp(
        p.pro,
        p.y,
    )
    p.con_fopex = p.ex_fop(p.pro, p.y) == p.fopex(p.pro, p.y) * p.capp(
        p.pro,
        p.y,
    )
    p.con_solar = p.prod(p.pv, p.q) == p.con(p.solar, p.q)
    p.con_power = (
        p.prod(p.pv, p.q)
        - p.prod(p.li, p.q)
        + p.prod(p.li_d, p.q)
        - p.sell(p.power, p.q)
        == 0
    )
    p.con_charge = (
        p.prod(p.li, p.q)
        - p.prod(p.li_d, p.q)
        + p.inv(p.charge, p.q - 1)
        - p.inv(p.charge, p.q)
        == 0
    )
    p.o = inf(sigma(p.ex_cap) + sigma(p.ex_vop) + sigma(p.ex_fop))
    p.opt()
    return p


def test_output(p_energy):
    assert p_energy.capp.output(aslist=True) == [150.0, 100.0, 200.0]
    assert p_energy.caps.output(aslist=True) == [200.0]
    assert p_energy.sell.output(aslist=True) == [50.0, 100.0, 50.0]
    assert p_energy.con.output(aslist=True) == [150.0, 0.0, 50.0]
    assert p_energy.inv.output(aslist=True) == [100.0, 0.0, 0.0]
    assert p_energy.prod.output(aslist=True) == [
        150.0,
        0.0,
        50.0,
        100.0,
        0.0,
        0.0,
        0.0,
        100.0,
        0.0,
    ]
    assert p_energy.ex_cap.output(aslist=True) == [750000.0, 100000.0, 0.0]
    assert p_energy.ex_fop.output(aslist=True) == [75000.0, 10000.0, 0.0]
    assert p_energy.ex_vop.output(aslist=True) == [2000.0, 5000.0, 0.0]
    assert p_energy.o.output(True) == 942000.0


@pytest.fixture
def diet_problem(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    p = Prg(name="diet")
    p.item = I("milk", "cheese", "apples", tag="food item")
    p.x = V(p.item, tag="amount of food item to intake")
    p.protein = P(p.item, _=[40, 20, 10])
    p.vitA = P(p.item, _=[5, 40, 30])
    p.vitB = P(p.item, _=[20, 30, 40])
    p.vitC = P(p.item, _=[30, 50, 60])
    p.cost = P(p.item, _=[1, 2.5, 3 / 4])

    p.cons_protein = sum(p.protein(i) * p.x(i) for i in p.item) >= 80
    p.cons_vitA = sum(p.vitA(i) * p.x(i) for i in p.item) >= 60

    p.cons_vitB = sum(p.vitB(i) * p.x(i) for i in p.item) >= 50
    p.cons_vitC = sum(p.vitC(i) * p.x(i) for i in p.item) >= 30

    p.obj_cost = inf(sum(p.cost(i) * p.x(i) for i in p.item))
    return p


def assert_diet_optimum(diet_problem):
    assert diet_problem.x.output(aslist=True) == [
        1.5652173913043477,
        0.0,
        1.7391304347826089,
    ]
    assert diet_problem.obj_cost.output(True) == 2.869565217391304


def test_diet_problem(diet_problem):
    diet_problem.opt(using="gurobi")
    assert_diet_optimum(diet_problem)


@pytest.mark.parametrize("suffix", ["pkl", "json"])
def test_import_solution(diet_problem, tmp_path, suffix):
    """Solve the exported model independently for each legacy file format."""
    diet_problem.mps()
    with gp.read("diet.mps") as model:
        model.optimize()
        result = ([v.X for v in model.getVars()], model.ObjVal)
    path = tmp_path / f"sol.{suffix}"
    if suffix == "pkl":
        path.write_bytes(pickle.dumps(result))
    else:
        path.write_text(json.dumps(result))
    diet_problem.import_solution(str(path))
    assert_diet_optimum(diet_problem)
