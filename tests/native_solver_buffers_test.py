"""Shared solver buffers preserve exact detached public matrix exports."""

from dataclasses import replace
from importlib import import_module
from unittest import TestCase

import numpy as np
import pytest

from gana import I, Prg, V, inf, sigma
from gana.backends.native.export import build

CHECK = TestCase()


def test_solver_views_keep_exact_values_slices_and_detached_exports():
    """Views survive their wrapper and keep public exports detached."""
    native = import_module("gana._native")
    large = 2**120 + 1
    source = native.AffineRows(
        [
            ([(0, 0, 0), (0, 1, 1), (0, 0, 0)], [large, 0.0, -large], 1.25),
            ([(0, 2, 2)], [3], -2),
        ]
    )
    compiled = native.SparseRows([source], 3)
    data, indices, indptr, rhs = compiled.views()
    columns = compiled.columns([1, 0])
    detached = compiled.parts()
    detached[0][0] = 99
    del compiled, source
    CHECK.assertEqual(list(data), [0, 0.0, 3])
    CHECK.assertEqual(data[::-1], [3, 0.0, 0])
    CHECK.assertEqual(data[-1], 3)
    CHECK.assertEqual(list(rhs), [-1.25, 2])
    CHECK.assertEqual(columns[0], [(0, 0)])
    CHECK.assertEqual(columns[1], [(0, 0.0)])
    CHECK.assertEqual(columns[2], [(1, 3)])
    np.testing.assert_array_equal(np.asarray(indices), [0, 1, 2])
    np.testing.assert_array_equal(np.asarray(indptr), [0, 2, 3])
    with pytest.raises(IndexError):
        _ = data[3]
    with pytest.raises(IndexError):
        _ = data[-4]
    with pytest.raises(TypeError):
        data[0] = 7
    with pytest.raises(IndexError):
        _ = columns[3]
    with pytest.raises(ValueError):
        _ = data[::0]


def test_column_export_validates_requested_rows():
    """Malformed internal row selections fail before creating a traversal."""
    native = import_module("gana._native")
    compiled = native.SparseRows([native.AffineRows([([], [], 0)])], 0)
    with pytest.raises(IndexError):
        compiled.columns([1])
    CHECK.assertEqual(list(compiled.views()[0]), [])


@pytest.mark.parametrize("part", [0, 1, 2, 3])
def test_solver_views_compare_by_value_like_detached_lists(part):
    """Independent snapshots compare values before and after inspection."""
    native = import_module("gana._native")
    batch = native.AffineRows([([(0, 0, 0)], [2**120 + 1], 0.0)])
    first = native.SparseRows([batch], 1)
    second = native.SparseRows([batch], 1)
    left, right = first.views()[part], second.views()[part]
    expected = (
        [2**120 + 1]
        if part == 0
        else ([0.0] if part == 3 else ([0] if part == 1 else [0, 1]))
    )
    CHECK.assertEqual(left, right)
    CHECK.assertEqual(left, expected)
    CHECK.assertEqual(expected, left)
    CHECK.assertFalse(left != right)
    CHECK.assertNotEqual(left, [])
    CHECK.assertNotEqual(left, tuple(expected))
    CHECK.assertLess(left, [*expected, 1])
    if part == 0:
        CHECK.assertNotEqual(left, [float(2**120)])


def test_solver_buffer_self_comparison_retains_list_nan_semantics():
    """A list remains equal to itself when one of its entries is NaN."""
    native = import_module("gana._native")
    source = native.AffineRows([([(0, 0, 0)], [float("nan")], 0)])
    data = native.SparseRows([source], 1).views()[0]
    alias = data
    CHECK.assertEqual(data, alias)
    CHECK.assertFalse(data != alias)
    CHECK.assertLessEqual(data, alias)
    CHECK.assertGreaterEqual(data, alias)
    CHECK.assertFalse(data < alias)
    CHECK.assertFalse(data > alias)
    CHECK.assertNotEqual(data, [float("nan")])


def test_detached_snapshot_column_fallback_matches_native_traversal():
    """Detached snapshots retain empty, cancelled and ordinary columns."""
    p = Prg()
    p.i = I(size=3)
    p.x = V(p.i)
    p.c = p.x - p.x <= 4
    p.o = inf(sigma(2 * p.x))
    snapshot = build(p)
    detached = replace(snapshot, compiled=None)
    CHECK.assertEqual(detached._columns(), list(snapshot._columns()))
    CHECK.assertEqual(detached._columns(), [[(n, 0)] for n in range(3)])
