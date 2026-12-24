"""Exact solver inputs before the ordinary literal-to-float conversion."""

from gana import P


def staged(values, *axes):
    """Populate both public staging containers before building any formula."""
    data = P(*axes, _=[0] * len(values))
    for position, key in enumerate(data.map):
        data._[position] = data.map[key] = values[position]
    return data


def integer(value):
    """Keep distinct integers even when they round to the same double."""
    return staged([value])
