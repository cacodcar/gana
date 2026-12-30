"""Check each logical bound independently of Gana's axis projection."""

from itertools import permutations, product
from operator import eq, ge, le

import pytest

from gana import I, P, Prg, V, inf, sigma, sup
from tests.reference.binary import projected_costs

from .cases import workspace

SHAPES = ((2, 2), (2, 3), (2, 2, 3))
FORMS = ("lb", "ub", "x_le", "x_ge", "x_eq", "p_le", "p_ge", "p_eq")


def model(shape, order, form):
    """Number the parameter in storage order and look up each decision."""
    m = Prg()
    for i, size in enumerate(shape):
        setattr(m, f"axis{i}", I(size=size))
    axes = tuple(getattr(m, f"axis{i}") for i in range(len(shape)))
    keys = tuple(map(range, shape))
    table = dict.fromkeys(product(*(keys[i] for i in order)))
    values = dict(zip(table, range(1, len(table) + 1), strict=True))
    m.cap = P(*(axes[i] for i in order), _=list(values.values()))
    if form in ("lb", "ub"):
        m.x = V(*axes, **{form: m.cap})
    else:
        m.x = V(*axes)
        side, op = form.split("_")
        operands = (m.x, m.cap) if side == "x" else (m.cap, m.x)
        m.limit = {"le": le, "ge": ge, "eq": eq}[op](*operands)
    return m, [values[tuple(k[i] for i in order)] for k in product(*keys)]


@pytest.mark.parametrize("form", FORMS)
@pytest.mark.parametrize(
    "shape,order",
    [(s, p) for s in SHAPES for p in permutations(range(len(s)))],
)
def test_c01_coordinate_bounds(shape, order, form):
    m, expected = model(shape, order, form)
    assert m.A == m.A_sparse.toarray().tolist()
    actual = {}
    for row, rhs in zip(m.A, m.B, strict=True):
        [(column, sign)] = [(i, a) for i, a in enumerate(row) if a]
        if form.endswith("eq"):
            assert abs(sign) == 1
        else:
            assert sign == (-1 if form in ("lb", "x_ge", "p_le") else 1)
        assert column not in actual
        actual[column] = rhs / sign
    assert actual == dict(enumerate(expected))
    assert len(m.eqcons()) == (len(expected) if form.endswith("eq") else 0)


def test_o01_first_site_maximum():
    m, expected = model((2, 3), (1, 0), "x_le")
    m.value = sup(sigma(m.x(m.axis0[0], m.axis1)))
    with workspace():
        m.opt()
    assert m.obj() == sum(expected[:3]) == 9


def test_m03_complete_binary_feasible_set():
    """Swapping the two off-diagonal limits preserves the optimal cost."""

    m = Prg()
    m.site, m.hour = I(size=2), I(size=2)
    m.x = V(m.site, m.hour, bnr=True)
    m.cap = P(m.hour, m.site, _=[1, 0, 1, 1])
    m.limit = m.x <= m.cap
    m.cost = inf(7 - sigma(m.x))
    expected = {
        point: 7 - sum(point)
        for point in product((0, 1), repeat=4)
        if not point[2]
    }
    assert projected_costs(4, m.A, m.B, m.C, m.cost.constant) == expected


@pytest.mark.parametrize("sign", [-1, 1])
def test_f03_permuted_symbolic_arithmetic(sign):
    m = Prg()
    m.site, m.hour = I(size=2), I(size=3)
    m.x = V(m.site, m.hour)
    m.y = V(m.hour, m.site)
    m.balance = m.x + sign * m.y == 0
    expected = []
    for site, hour in product(range(2), range(3)):
        row = [0] * 12
        row[3 * site + hour] = 1
        row[6 + 2 * hour + site] = sign
        expected.append(row)
    assert m.A == expected
    assert m.A_sparse.toarray().tolist() == expected


def test_c01_sparse_decisions_use_retained_keys():
    m = Prg()
    m.site, m.hour = I(size=2), I(size=3)
    stock = V(m.site, m.hour)
    del stock.map[m.site[0], m.hour[1]]
    m.stock = stock
    m.cap = P(m.hour, m.site, _=[1, 2, 3, 4, 5, 6])
    m.limit = m.stock <= m.cap
    assert m.B == [1, 5, 2, 4, 6]


def test_c01_ambiguous_repeated_axes_leave_rows_unchanged():
    m = Prg()
    m.site, m.hour = I(size=2), I(size=3)
    m.x = V(m.site, m.site, m.hour)
    m.cap = P(m.site, m.hour, m.site, _=list(range(12)))
    m.total = sigma(m.x) <= 100
    with pytest.raises(ValueError, match="Ambiguous"):
        m.limit = m.x <= m.cap
    assert m.A == [[1] * 12]
    assert m.B == [100]


def test_c01_explicit_reversed_slice_keeps_positional_pairing():
    m = Prg()
    m.site, m.hour = I(size=2), I(size=3)
    m.x = V(m.site, m.hour)
    m.cap = P(m.site, m.hour, _=[1, 2, 3, 4, 5, 6])
    m.limit = m.x <= m.cap(m.site, m.hour[::-1])
    assert m.B == [3, 2, 1, 6, 5, 4]
