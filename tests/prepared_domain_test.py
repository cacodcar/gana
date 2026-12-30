"""An inspected family must keep its existing members through registration."""

from gana import I, Prg, V, sigma, sup


def test_prepared_members_keep_positions_bounds_and_results():
    p = Prg()
    p.i = I(size=2)
    p.x = V(ub=4)
    prepared = V(p.i, itg=True, nn=False, ub=[2, 4])
    prepared.birth_variables(n_start=p.n_variables)
    last = prepared[1]

    p.y = prepared
    assert p.y[1] is last and last.n == 2
    assert p._numerical_model.flags() == bytes([1, 2, 2])

    p.z = V(bnr=True)
    p.profit = sup(p.x + sigma(p.y) + p.z)
    p.opt()
    assert p.obj() == 11
    assert p.X[0] == [4, 2, 4, 1]
    assert last.X[0] == 4
    assert p._numerical_model.flags() == bytes([1, 2, 2, 7])
