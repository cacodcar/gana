"""Align numerical coefficients to matching symbolic axes before native algebra.

Index identity, not flattened row length, determines shared coordinates.
Distinct axes retain Gana's historical positional multiscale expansion until
a separate explicit mapping API can replace that compatibility behavior.
"""

from __future__ import annotations

from ...indexing.coordinates import Positions
from ...sets.cases import Elem
from ...sets.index import I


def _same_cartesian_rows(parameter_coordinates, target_coordinates):
    """Prove that matching axes also have identical coordinate order."""
    if not isinstance(parameter_coordinates, Positions) or not isinstance(
        target_coordinates, Positions
    ):
        return False
    left = parameter_coordinates.cartesian_axes()
    right = target_coordinates.cartesian_axes()
    return (
        left is not None
        and right is not None
        and len(left) == len(right)
        and all(
            len(a) == len(b) and all(x is y for x, y in zip(a, b))
            for a, b in zip(left, right)
        )
    )


def _align_parameter(parameter, expression, layout):
    """Select each numerical row using its shared output-index coordinates.

    Preserve a compact identity case; only nontrivial permutations or subset
    broadcasts construct a native take. A partial overlap which cannot be
    represented on the expression's existing domain is ambiguous and rejected.
    """
    parameter_axes, parameter_coordinates = layout(parameter[2])
    expression_axes, expression_coordinates = layout(expression[2])
    if not (
        isinstance(parameter_axes, tuple)
        and isinstance(expression_axes, tuple)
        and all(isinstance(axis, I) for axis in (*parameter_axes, *expression_axes))
        and len(parameter_coordinates) == len(parameter[0])
        and len(expression_coordinates) == len(expression[0])
    ):
        return parameter

    matches = [
        [n for n, output in enumerate(expression_axes) if output is axis]
        for axis in parameter_axes
    ]
    if not any(matches):
        # Distinct-scale axes retain the established consecutive-repeat rule.
        return parameter
    if any(len(locations) != 1 for locations in matches):
        message = (
            "Ambiguous parameter index alignment: shared axes must appear "
            "exactly once in the expression"
        )
        raise ValueError(message)
    if len({locations[0] for locations in matches}) != len(matches):
        message = "Repeated parameter index cannot be aligned unambiguously"
        raise ValueError(message)

    if (
        len(parameter_axes) == len(expression_axes)
        and all(a is b for a, b in zip(parameter_axes, expression_axes))
        and _same_cartesian_rows(parameter_coordinates, expression_coordinates)
    ):
        return parameter

    columns = tuple(locations[0] for locations in matches)
    selected_coordinates = [
        tuple(key[n] for n in columns) for key in expression_coordinates
    ]
    if isinstance(parameter_coordinates, Positions):
        source_rows = parameter_coordinates.resolve(selected_coordinates)
    else:
        source_lookup = {
            coordinate: number
            for number, coordinate in enumerate(parameter_coordinates)
        }
        try:
            source_rows = [
                source_lookup[coordinate] for coordinate in selected_coordinates
            ]
        except KeyError as error:
            raise ValueError(
                "Parameter has no coordinate for a required expression index"
            ) from error
    return (
        parameter[0].take(source_rows),
        parameter[1],
        parameter[2],
        parameter[3],
    )


def align_numeric_operands(left, right, layout):
    """Use shared index identity for P×symbolic arithmetic on native rows."""
    symbolic = (Elem.V, Elem.F, Elem.T)
    if left[3] == Elem.P and right[3] in symbolic:
        return _align_parameter(left, right, layout), right
    if right[3] == Elem.P and left[3] in symbolic:
        return left, _align_parameter(right, left, layout)
    return left, right
