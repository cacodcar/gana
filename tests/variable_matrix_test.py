"""Scalar and collection coefficient mappings must not recurse or alias."""

import operator

import pytest

from gana import Prg, V
from gana.sets.constraint import C


def test_unregistered_variable_matrix_is_empty():
    """An unregistered root has no populated coefficient rows."""
    assert V().matrix == {}


@pytest.mark.parametrize(
    ("operation", "message"),
    [
        (operator.mul, "Cannot multiply constraints"),
        (operator.truediv, "Cannot divide constraints"),
    ],
)
def test_constraint_type_errors_preserve_value_error(operation, message):
    """Retain the explicitly selected public exception class and messages."""
    program = Prg()
    program.x = V()
    left = C(program.x, leq=True)
    right = C(program.x, leq=True)
    with pytest.raises(ValueError, match=message):
        operation(left, right)
