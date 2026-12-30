"""Enumerate projected binary feasible sets with exact integer arithmetic."""

from itertools import product
from math import sumprod


def projected_costs(width, rows, rhs, costs, offset=0):
    """Minimize over trailing binary auxiliaries for each original point."""
    restrictions = list(zip(rows, rhs, strict=True))
    result = {}
    for point in product((0, 1), repeat=len(costs)):
        if all(sumprod(row, point) <= b for row, b in restrictions):
            key = point[:width]
            cost = offset + sumprod(costs, point)
            result[key] = min(cost, result.get(key, cost))
    return result
