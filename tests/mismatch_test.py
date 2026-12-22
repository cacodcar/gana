"""Alignment contracts for legacy collections and scalar expression members."""

from unittest import TestCase

import pytest
from hypothesis import example
from hypothesis import strategies as st

from gana.sets.function import F

from .contracts.cases import cases

CHECK = TestCase()


class Rows:
    """Keep independent value and key orders to detect reindexing."""

    def __init__(self, label, count):
        """Keep mutable identities and reverse insertion-ordered keys."""
        self.label = label
        self.index = (label,)
        self._ = [{"position": position} for position in range(count)]
        self.map = {
            f"{label}{position}": self._[position]
            for position in reversed(range(count))
        }

    def __len__(self):
        """Use collection length for both size and ordinary truth testing."""
        return len(self._)

    def __str__(self):
        """Give incompatibility diagnostics a stable operand label."""
        return self.label


def expression(left, right, parent=None):
    """Isolate alignment from normalization and matrix generation."""
    result = object.__new__(F)
    result.one, result.two, result.parent = left, right, parent
    return result


def check_rows(values, keys, source, positions, shared):
    """Check exact order, shared members and unchanged collection aliases."""
    CHECK.assertEqual(values, [source._[position] for position in positions])
    CHECK.assertTrue(
        all(
            value is source._[position]
            for value, position in zip(values, positions)
        ),
    )
    CHECK.assertEqual(list(keys), [list(source.map)[p] for p in positions])
    CHECK.assertEqual(values is source._, shared)
    CHECK.assertEqual(keys is source.map, shared)


@example(count=1, block=1)
@example(count=2, block=1)
@example(count=2, block=2)
@example(count=1, block=3)
@example(count=2, block=3)
@cases(count=st.integers(1, 5), block=st.integers(1, 5))
def test_collection_alignment(count, block):
    """Only the shorter operand expands. Each source row stays contiguous."""
    width = count * block
    orders = [(count, width, 0 if block == 1 else block)]
    if block > 1:
        orders.append((width, count, -block))
    for left_size, right_size, mismatch in orders:
        left, right = Rows("left", left_size), Rows("right", right_size)
        result = expression(left, right)
        result.handle_mismatch()
        CHECK.assertEqual(result.mis, mismatch)
        CHECK.assertIs(result.one, left)
        CHECK.assertIs(result.two, right)
        for source, values, keys in (
            (left, result._one, result._one_map),
            (right, result._two, result._two_map),
        ):
            repeats = width // len(source)
            positions = [i // repeats for i in range(width)]
            check_rows(values, keys, source, positions, repeats == 1)


@pytest.mark.parametrize("left_size,right_size", [(2, 3), (3, 2), (4, 6)])
def test_incompatible_alignment_is_atomic(left_size, right_size):
    """Reject nondivisible lengths before overwriting prior alignment state."""
    left, right = Rows("left", left_size), Rows("right", right_size)
    result = expression(left, right)
    original = object()
    for name in ("mis", "_one", "_two", "_one_map", "_two_map"):
        setattr(result, name, original)
    with pytest.raises(ValueError) as error:
        result.handle_mismatch()
    CHECK.assertEqual(
        str(error.value),
        f"left with index ('left',) (length = {left_size}) and "
        f"right with ('right',) (length = {right_size}) are not compatible",
    )
    for name in ("mis", "_one", "_two", "_one_map", "_two_map"):
        CHECK.assertIs(getattr(result, name), original)


@pytest.mark.parametrize("scalar", [None, 0, -0.0, 2.5, False, True])
@pytest.mark.parametrize("reverse", [False, True])
def test_parented_scalar_uses_symbolic_map(scalar, reverse):
    """Numeric/None operands borrow the opposite map, including signed zero."""
    rows = Rows("symbol", 2)
    left, right = (rows, scalar) if reverse else (scalar, rows)
    result = expression(left, right, parent=object())
    result.handle_mismatch()
    CHECK.assertEqual(result.mis, 0)
    CHECK.assertIs(result._one[0], left)
    CHECK.assertIs(result._two[0], right)
    CHECK.assertIs(result._one_map, rows.map)
    CHECK.assertIs(result._two_map, rows.map)


@pytest.mark.parametrize(
    "left_size,right_size,parented",
    [
        (0, 2, False),
        (2, 0, False),
        (0, 0, False),
        (0, 2, True),
        (2, 0, True),
        (0, 0, True),
        (2, 3, True),
    ],
)
def test_empty_or_parented_collections_keep_scalar_wrapping(
    left_size,
    right_size,
    parented,
):
    """Keep original maps for empty roots and parented rows."""
    left, right = Rows("left", left_size), Rows("right", right_size)
    result = expression(left, right, object() if parented else None)
    result.handle_mismatch()
    CHECK.assertEqual(result.mis, 0)
    CHECK.assertIs(result._one[0], left)
    CHECK.assertIs(result._two[0], right)
    CHECK.assertIs(result._one_map, left.map)
    CHECK.assertIs(result._two_map, right.map)
