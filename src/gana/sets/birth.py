"""Birthers"""

from __future__ import annotations

from typing import TYPE_CHECKING

from gana.types import Number, NumericTuple

from ..indexing.staging import Broadcast, CartesianMap
from ..storage.parameters import finite
from .index import I

if TYPE_CHECKING:
    from .parameter import P
    from .theta import T


def make_P(
    inp: list[Number] | Number,
    index: I | tuple | set | None = None,
) -> P:
    """
    Make input into a parameter set (P)

    :param inp: Input to be converted to P
    :type inp: list[float | int] | float | int
    :param index: Index for the parameter set. Defaults to None.
    :type index: I, optional

    :returns: Parameter set (P)
    :rtype: P
    """
    from .parameter import P

    if isinstance(inp, (int, float)) and index:
        p = P(*index)
        if isinstance(p.map, CartesianMap) and len(p.map) > 1:
            _broadcast(p, inp)
        else:
            p._initialize_values(inp)
        return p

    return P(*index, _=inp) if index else P(_=inp)


def _broadcast(parameter, value):
    """Align an internal literal without expanding an editable public P."""
    parameter._ = Broadcast(finite(value), len(parameter.map))
    parameter.map.fill(parameter._)
    parameter._set_numeric_case(value)


def make_T(
    inp: NumericTuple | list[NumericTuple],
    index: I | tuple | set | None = None,
) -> T:
    """
    Make input into a theta set (T)

    :param inp: Input to be converted to T
    :type inp: tuple[int | float] | list[tuple[int | float]]
    :param index: Index for the theta set. Defaults to None.
    :type index: I, optional

    :returns: Theta set (T)
    :rtype: T
    """

    from .theta import T

    # index is only passed when
    # a tuple is being stretched

    if index:
        return T(*index, _=inp)

    # if a list is passed
    # the theta will make a dummy index to meet the size
    return T(_=inp)
