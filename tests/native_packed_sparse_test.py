"""Exact solver entries across numeric blocks and index-width boundaries."""

from importlib import import_module
from math import copysign
from unittest import TestCase

import pytest

CHECK = TestCase()


def test_sparse_column_above_u32_keeps_earlier_low_ids():
    """A single high ID must not wrap onto a low column or change its row."""
    native = import_module("gana._native")
    high = 2**32 + 3
    first = ([(0, 0, 3)], [7], -2)
    second = ([(0, 1, high), (0, 0, 3)], [5, -2], 0)
    batch = native.AffineRows([first, second, first])
    compiled = native.SparseRows([batch], high + 1)
    CHECK.assertEqual(compiled.shape, (3, high + 1))
    CHECK.assertEqual(
        compiled.parts(), ([7, 5, -2, 7], [3, high, 3, 3], [0, 1, 3, 4])
    )
    CHECK.assertEqual(compiled.views()[1][::-1], [3, 3, high, 3])
    with pytest.raises(IndexError):
        native.SparseRows([batch], high)


def test_sparse_blocks_preserve_kinds_signs_and_repeated_row_order():
    """Late kind changes and cancellations survive row and column reads."""
    native = import_module("gana._native")
    large = 2**120 + 1
    row = ([(0, 0, 0)], [large], -large)
    cancel = ([(0, 1, 1), (0, 1, 1)], [large, -large], 0.0)
    real = ([(0, 0, 0)], [0.5], -0.0)
    batch = native.AffineRows([row] * 4095 + [real, cancel, real, row])
    compiled = native.SparseRows([batch], 2)
    data, indices, offsets, rhs = compiled.views()
    CHECK.assertEqual(data[-5:], [large, 0.5, 0, 0.5, large])
    CHECK.assertEqual(indices[-5:], [0, 0, 1, 0, 0])
    CHECK.assertEqual(offsets[-5:], [4095, 4096, 4097, 4098, 4099])
    CHECK.assertEqual(rhs[-5:], [large, 0.0, -0.0, 0.0, large])
    CHECK.assertEqual([copysign(1, x) for x in rhs[-4:-1]], [1, -1, 1])
    CHECK.assertIs(type(data[-3]), int)
    CHECK.assertIs(type(rhs[-1]), int)
    columns = compiled.columns([4098, 4096, 4095, 4096, 0])
    CHECK.assertEqual(columns[0], [(4098, large), (4095, 0.5), (0, large)])
    CHECK.assertEqual(columns[1], [(4096, 0), (4096, 0)])


def test_error_after_many_valid_rows_does_not_publish_or_mutate():
    """A late RHS overflow leaves the preceding immutable batch reusable."""
    native = import_module("gana._native")
    valid = native.AffineRows([([(0, 0, 0)], [3], -5)] * 8192)
    invalid = native.AffineRows([([], [], -(2**127))])
    with pytest.raises(OverflowError):
        native.SparseRows([valid, invalid], 1)
    compiled = native.SparseRows([valid], 1)
    CHECK.assertEqual(compiled.shape, (8192, 1))
    CHECK.assertEqual(compiled.views()[3][-1], 5)
    CHECK.assertEqual(compiled.columns([8191])[0], [(8191, 3)])
