"""Align numeric coefficients by shared symbolic axis identity.

Indices with no common axis retain Gana's historical positional expansion.
Shared axes must be unambiguous and must identify the correct coordinates.
"""

from __future__ import annotations

from ...indexing.coordinates import Positions
from ...indexing.staging import Broadcast
from ...sets.cases import Elem
from ...sets.index import I


def _same_cartesian_rows(parameter_coordinates, target_coordinates):
    """Prove corresponding coordinates follow identical Cartesian order."""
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


def _origin_axis(axis):
    """Identify the parent domain of slices and shifted index views."""
    while isinstance(getattr(axis, "parent", None), I):
        axis = axis.parent
    return axis


def aligned_positions(
    parameter_axes,
    parameter_coordinates,
    expression_axes,
    expression_coordinates,
):
    """Return local parameter positions for each expression output coordinate.

    None means the operands need no new mapping: either their axes do not
    intersect (legacy multiscale expansion) or their Cartesian orders match.
    Incomplete shared-domain mappings fail loudly rather than silently pairing
    unrelated coefficient values.
    """
    if not (
        isinstance(parameter_axes, tuple)
        and isinstance(expression_axes, tuple)
        and all(
            isinstance(axis, I) for axis in (*parameter_axes, *expression_axes)
        )
    ):
        return None
    matching_axes = [
        [
            n
            for n, output in enumerate(expression_axes)
            if _origin_axis(output) is _origin_axis(axis)
        ]
        for axis in parameter_axes
    ]
    if not any(matching_axes):
        return None
    if any(
        len(positions) != 1 and (positions or len(axis) != 1)
        for axis, positions in zip(parameter_axes, matching_axes)
    ):
        message = (
            "Ambiguous parameter index alignment: unmatched parameter "
            "axes must be singletons"
        )
        raise ValueError(message)
    occupied = [positions[0] for positions in matching_axes if positions]
    if len(set(occupied)) != len(occupied):
        raise ValueError("Repeated parameter indices are ambiguous")

    if (
        len(parameter_axes) == len(expression_axes)
        and all(a is b for a, b in zip(parameter_axes, expression_axes))
        and _same_cartesian_rows(
            parameter_coordinates, expression_coordinates
        )
    ):
        return None

    columns = [positions[0] if positions else None for positions in matching_axes]
    singletons = [
        next(iter(axis)) if column is None else None
        for axis, column in zip(parameter_axes, columns)
    ]
    selected_coordinates = [
        tuple(
            key[column] if column is not None else singleton
            for column, singleton in zip(columns, singletons)
        )
        for key in expression_coordinates
    ]
    if isinstance(parameter_coordinates, Positions):
        try:
            return parameter_coordinates.resolve(selected_coordinates)
        except KeyError as error:
            raise ValueError(
                "Parameter has no coordinate for a required expression index"
            ) from error

    parameter_lookup = {
        coordinate: number
        for number, coordinate in enumerate(parameter_coordinates)
    }
    try:
        return [
            parameter_lookup[coordinate] for coordinate in selected_coordinates
        ]
    except KeyError as error:
        raise ValueError(
            "Parameter has no coordinate for a required expression index"
        ) from error


def _align_parameter(parameter, expression, layout):
    """Take the appropriate numerical rows in the Rust affine representation."""
    if isinstance(parameter[2]._, Broadcast):
        return parameter, None
    parameter_axes, parameter_coordinates = layout(parameter[2])
    expression_axes, expression_coordinates = layout(expression[2])
    if (
        len(parameter_coordinates) != len(parameter[0])
        or len(expression_coordinates) != len(expression[0])
    ):
        return parameter, None
    positions = aligned_positions(
        parameter_axes,
        parameter_coordinates,
        expression_axes,
        expression_coordinates,
    )
    if positions is None:
        return parameter, None
    return (
        (
            parameter[0].take(positions),
            parameter[1],
            parameter[2],
            parameter[3],
        ),
        positions,
    )


def align_numeric_operands(left, right, layout):
    """Align P×F/P×V/P×T without constructing Python variable members."""
    symbolic = (Elem.V, Elem.F, Elem.T)
    if left[3] == Elem.P and right[3] in symbolic:
        adjusted, positions = _align_parameter(left, right, layout)
        return adjusted, right, ("left", positions) if positions else None
    if right[3] == Elem.P and left[3] in symbolic:
        adjusted, positions = _align_parameter(right, left, layout)
        return left, adjusted, ("right", positions) if positions else None
    return left, right, None
