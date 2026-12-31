"""Match named factors to uncertainty coordinates before solving."""

from itertools import permutations, product
from operator import mul, truediv

import numpy as np
import pytest

from gana import I, P, Prg, T, V, inf, sigma
from gana.backends.native import algebra

from .objective_copy_test import roundtrip

SHAPES = ((2, 2), (2, 3), (2, 2, 3))
FORMS = ("d*t", "t*d", "t/d", "d*(t+0)", "(t+0)*d", "(t+0)/d")


def model(shape, order, symbolic):
    """Number the input table in its own declaration order."""
    p = Prg()
    for i, size in enumerate(shape):
        setattr(p, f"axis{i}", I(size=size))
    axes = tuple(getattr(p, f"axis{i}") for i in range(len(shape)))
    inputs = tuple(axes[i] for i in order)
    keys = tuple(map(range, shape))
    cells = product(*(keys[i] for i in order))
    data = {key: i for i, key in enumerate(cells, start=1)}
    p.x = V(*axes)
    p.t = T(*axes, _=[(1, 2)] * len(data))
    values = list(data.values())
    p.d = P(*inputs, sym=True) if symbolic else P(*inputs, _=values)
    expected = [data[tuple(k[i] for i in order)] for k in product(*keys)]
    return p, values, np.array(expected)


@pytest.mark.parametrize("symbolic", [False, True])
@pytest.mark.parametrize("form", FORMS)
@pytest.mark.parametrize(
    "shape,order",
    [(s, p) for s in SHAPES for p in permutations(range(len(s)))],
)
def test_uncertainty_factors(shape, order, form, symbolic):
    """Each decision retains its own theta ID and the keyed coefficient."""
    p, data, factors = model(shape, order, symbolic)
    source = p.t + 0 if "+" in form else p.t
    if "/" in form:
        scaled = source / p.d
        factors = 1 / factors
    else:
        scaled = p.d * source if form.startswith("d") else source * p.d
    p.need = p.x >= scaled
    if symbolic:
        p = p.instantiate(d=data)
    np.testing.assert_array_equal(p.A, -np.eye(len(data)))
    np.testing.assert_array_equal(p.B, np.zeros(len(data)))
    np.testing.assert_array_equal(p.F, -np.diag(factors))
    assert p.n_thetas == len(data)


def test_first_site_objective():
    """The total over both sites would conceal a transposition."""
    p, _, _ = model((2, 3), (1, 0), False)
    p.need = p.x >= p.d * p.t
    p.cost = inf(sigma(p.x(p.axis0[0], p.axis1)))
    assert p.solve().at(*([1] * 6)).objective == sum([1, 3, 5])


@pytest.mark.parametrize("operation", [mul, truediv])
def test_interval_owner_and_positional_values(operation):
    """Named interval scales follow keys. A plain sequence stays positional."""
    p, raw, keyed = model((2, 3), (1, 0), False)
    for value, expected in [(p.d, keyed), (raw, raw), (P(_=raw), raw)]:
        other = p.t.scaled_bounds(value, divide=operation is truediv)
        assert other._owner_root is other
        assert tuple(other.map) == tuple(p.t.map)
        actual = other._validated_bounds()
        bounds = [tuple(operation(x, n) for x in (1, 2)) for n in expected]
        np.testing.assert_array_equal(actual, bounds)
    assert p.t._validated_bounds() == [(1, 2)] * len(raw)


@pytest.mark.parametrize("legacy", [False, True])
def test_reversed_theta_selection_survives_reads_and_copies(legacy):
    """A reversed output keeps the original uncertainty columns."""
    p, _, _ = model((2, 3), (1, 0), False)
    order = [2, 1, 0, 5, 4, 3]
    expected = -np.diag([5, 3, 1, 6, 4, 2]) @ np.eye(6)[order]
    token = algebra._LEGACY.set(legacy)
    try:
        scaled = p.d * p.t(p.axis0, p.axis1[::-1])
    finally:
        algebra._LEGACY.reset(token)
    assert scaled.latex()
    assert scaled[0] is not None
    p.need = p.x >= scaled
    for program in (p, roundtrip(p, "deepcopy"), roundtrip(p, "pickle")):
        np.testing.assert_array_equal(program.F, expected)


def test_native_scaling_does_not_construct_python_rows(monkeypatch):
    """A registered table scales a whole batch without replay."""
    p, _, factors = model((2, 3), (1, 0), False)

    def forbidden(*args, **kwargs):
        message = "Reconstructed a numerical row in Python"
        raise AssertionError(message)

    monkeypatch.setattr(algebra.NativeRows, "_materialize", forbidden)
    monkeypatch.setattr(algebra.Positions, "__iter__", forbidden)
    p.need = p.x >= p.d * p.t
    np.testing.assert_array_equal(p.F, -np.diag(factors))
