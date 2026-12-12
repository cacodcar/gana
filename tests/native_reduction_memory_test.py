"""Compact reductions preserve coordinate, numeric and inspection semantics."""

from importlib import import_module
from itertools import product
from math import copysign
from unittest import TestCase
from unittest.mock import patch

import pytest

from gana import I, P, Prg, V, sigma
from gana.backends.native.algebra import _LEGACY, _make, _reduce
from gana.indexing.coordinates import Positions
from gana.indexing.staging import CartesianMap

CHECK = TestCase()


@pytest.mark.parametrize("axis", [0, 1, 2])
@pytest.mark.parametrize("reverse", [False, True])
def test_product_reduction_avoids_coordinate_expansion(axis, reverse):
    """Every axis retains independent sparse coefficients and output order."""
    p = Prg()
    p.i, p.j, p.k = I(size=2), I(size=3), I(size=4)
    axes = (p.i, p.j, p.k)
    p.x = V(*axes)
    p.a = P(*axes, _=list(range(1, 25)))
    source = p.a * p.x
    selected = tuple(a[::-1] for a in axes) if reverse else axes
    expression = source(*selected)
    with patch.object(Positions, "__iter__", side_effect=AssertionError):
        reduced = sigma(expression, selected[axis], position=axis)
    token = _LEGACY.set(True)
    try:
        expected = sigma(
            expression._materialize(), selected[axis], position=axis
        )
    finally:
        _LEGACY.reset(token)
    CHECK.assertEqual(
        [reduced._native_batch.matrix(n) for n in range(len(reduced))],
        [list(row.matrix.items()) for row in expected],
    )
    after = axis + 1
    remaining = selected[:axis] + selected[after:]
    CHECK.assertEqual(
        list(reduced._native_domain[1]), list(product(*remaining))
    )


@pytest.mark.parametrize("axis", [0, 1])
def test_duplicate_selections_keep_all_occurrences(axis):
    """Retained duplicates group; reduced duplicates retain their order."""
    p = Prg()
    p.i, p.j = I(size=2), I(size=3)
    p.x = V(p.i, p.j)
    repeated = p.i[:]
    repeated._ = [p.i[1], p.i[1], p.i[0]]
    selected = (repeated, p.j[::-1])
    source = (2 * p.x)(*selected)
    reduced = sigma(source, selected[axis], position=axis)
    token = _LEGACY.set(True)
    try:
        expected = sigma(source._materialize(), selected[axis], position=axis)
    finally:
        _LEGACY.reset(token)
    CHECK.assertEqual(
        [reduced._native_batch.matrix(n) for n in range(len(reduced))],
        [list(row.matrix.items()) for row in expected],
    )


def test_product_offsets_keep_compensated_sums_and_zero_occurrences():
    """Offsets use the active interpreter; term occurrences are retained."""
    native = import_module("gana._native")
    rows = native.AffineRows(
        [
            ([(0, n, n)], [0.0 if n == 1 else -0.0], value)
            for n, value in enumerate([1e16, 1.0, -1e16])
        ]
    )
    with pytest.raises(OverflowError):
        rows.sum_axis([3], 0)
    reduced = rows.sum_axis_python([3], 0)
    CHECK.assertEqual(reduced.offset(0), 1.0)
    CHECK.assertEqual(reduced.columns(0), [0, 1, 2])
    CHECK.assertEqual(
        [copysign(1, x) for x in reduced.coefficients(0)], [-1, 1, -1]
    )
    with pytest.raises(ValueError):
        rows.sum_axis([2], 0)
    with pytest.raises(ValueError):
        rows.sum_axis([3], 1)


def test_parameter_snapshots_keep_staging_maps_compact_and_detached():
    """Expressions retain lazy maps and capture coefficient values."""
    p = Prg()
    p.i = I(size=6)
    p.x = V(p.i)
    coefficients = P(p.i, _=[1, 2, 3, 4, 5, 6])
    expression = coefficients * p.x
    CHECK.assertTrue(coefficients.map.compact)
    coefficients._[:] = [9] * 6
    coefficients.map.clear()
    CHECK.assertEqual(
        [expression._native_batch.coefficients(n) for n in range(6)],
        [[1], [2], [3], [4], [5], [6]],
    )
    CHECK.assertEqual(
        [row.A for row in expression], [[1], [2], [3], [4], [5], [6]]
    )


@pytest.mark.parametrize(
    "values", [[2**120 + 1, -(2**120)], [1.25, -0.0, 0.0], [7, 1.25, -0.0]]
)
def test_packed_rows_preserve_exact_number_kinds_and_bits(values):
    """Packing never rounds integers or merges opposite signed zeros."""
    native = import_module("gana._native")
    batch = native.AffineRows(
        [
            ([(0, n, n), (0, n, n)], [value, value], value)
            for n, value in enumerate(values)
        ]
    )
    exported = batch.take([*reversed(range(len(values))), 0]).export()
    for (_, coefficients, offset), value in zip(
        exported, values[::-1] + values[:1]
    ):
        CHECK.assertEqual(type(offset), type(value))
        CHECK.assertEqual(offset, value)
        CHECK.assertEqual(coefficients, [value, value])
        CHECK.assertEqual(copysign(1, offset), copysign(1, value))


@pytest.mark.parametrize("mapping_kind", ["expanded", "ordinary"])
def test_parameter_snapshot_detaches_editable_maps(mapping_kind):
    """Opened and ordinary maps retain captured coordinates and values."""
    p = Prg()
    p.i = I(size=3)
    p.x = V(p.i)
    coefficients = P(p.i, _=[2, 3, 5])
    expected_keys = list(coefficients.map)
    if mapping_kind == "ordinary":
        coefficients.map = coefficients.map.copy()
    expression = coefficients * p.x
    coefficients._[:] = [7, 7, 7]
    coefficients.map.clear()
    CHECK.assertEqual([row.A for row in expression], [[2], [3], [5]])
    CHECK.assertEqual(list(expression._native_recipe[1].map), expected_keys)


def test_snapshot_of_unfilled_map_and_opened_views_is_independent():
    """Default values and escaped views survive independent snapshot edits."""
    mapping = CartesianMap([[0, 1]])
    compact = mapping.snapshot()
    CHECK.assertTrue(compact.compact)
    CHECK.assertEqual(compact.staged_values(), [None, None])
    keys, values = mapping.keys(), mapping.values()
    mapping.fill([2, 3])
    detached = mapping.snapshot()
    mapping[(0,)] = 9
    CHECK.assertEqual(list(keys), [(0,), (1,)])
    CHECK.assertEqual(list(values), [9, 3])
    CHECK.assertEqual(detached, {(0,): 2, (1,): 3})
    CHECK.assertEqual(compact.staged_values(), [None, None])


def test_irregular_reduction_preserves_sparse_coordinate_groups():
    """A missing Cartesian point must never invent an extra coefficient."""
    p = Prg()
    p.i, p.j = I(size=2), I(size=2)
    p.x = V(p.i, p.j)
    positions = p.x._symbol_storage.positions.take([0, 1, 3])
    CHECK.assertIsNone(positions.cartesian_axes())
    holder = _make(
        (2 * p.x)._native_batch.take([0, 1, 3]),
        (),
        (),
        ((p.i, p.j), positions),
    )
    reduced, domain = _reduce(holder, p.j, 1)
    CHECK.assertEqual(
        [reduced.matrix(n) for n in range(len(reduced))],
        [[(0, 2), (1, 2)], [(3, 2)]],
    )
    CHECK.assertEqual(list(domain[1]), [(p.i[0],), (p.i[1],)])


def test_cartesian_reduction_preserves_compensated_float_offsets():
    """The frontend dispatch retains the interpreter's cancellation result."""
    p = Prg()
    p.i, p.j = I(size=1), I(size=3)
    p.x = V(p.i, p.j)
    p.a = P(p.i, p.j, _=[1e16, 1.0, -1e16])
    reduced = sigma(p.x + p.a, p.j, position=1)
    CHECK.assertEqual(reduced._native_batch.offset(0), 1.0)
    CHECK.assertEqual(
        reduced._native_batch.matrix(0), [(0, 1), (1, 1), (2, 1)]
    )
