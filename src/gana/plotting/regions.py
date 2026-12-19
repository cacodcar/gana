"""Clip regions in parameter coordinates and produce detached plot records."""

from dataclasses import replace

import numpy as np

from .data import Series
from .plot import Layer, Plot

_MAP_DIMENSION = 2
_EPS = 1e-10


def _viewport(bounds, limits):
    """Use explicit limits for unbounded axes and clip to the true domain."""
    low, high = limits if limits is not None else bounds
    if not np.isfinite([low, high]).all() or low >= high:
        message = "Supply finite increasing axis limits for the region plot"
        raise ValueError(message)
    return low, high


def _rows(solution, region):
    a, b = solution.domain
    yield from zip(a, b, strict=True)
    yield from zip(region.E, region.f.ravel(), strict=True)


def _interval(solution, region, limits):
    low, high = limits
    for (a,), b in _rows(solution, region):
        if a > 0:
            high = min(high, b / a)
        elif a < 0:
            low = max(low, b / a)
        elif b < -_EPS:
            return None
    if high < low - _EPS:
        return None
    return low, max(high, low)


def _clip(vertices, normal, bound):
    """Intersect a convex polygon with one closed half-space."""
    if not vertices:
        return []
    output = []
    previous = vertices[-1]
    d = previous @ normal - bound
    for current in vertices:
        e = current @ normal - bound
        if (d > _EPS) != (e > _EPS):
            # Clamp when a vertex lies within roundoff of the boundary.
            fraction = min(1.0, max(0.0, d / (d - e)))
            output.append(previous + fraction * (current - previous))
        if e <= _EPS:
            output.append(current)
        previous, d = current, e
    return output


def _polygon(solution, region, box):
    (left, right), (bottom, top) = box
    vertices = list(
        np.array(
            [(left, bottom), (right, bottom), (right, top), (left, top)],
            dtype=float,
        )
    )
    for a, b in _rows(solution, region):
        vertices = _clip(vertices, a, b)
    return vertices


def _key(vertex, box):
    """Match repeated vertices at viewport precision, retaining real values."""
    return tuple(
        round((x - lo) / (hi - lo), 10)
        for x, (lo, hi) in zip(vertex, box, strict=True)
    )


def _shapes(solution, box):
    """Group coincident outlines independently of the starting vertex."""
    shapes: dict = {}
    for region in solution.critical_regions:
        vertices = _polygon(solution, region, box)
        if vertices:
            unique = {_key(v, box): tuple(v) for v in vertices}
            _, ids = shapes.setdefault(frozenset(unique), (unique, []))
            ids.append(region.number)
    return [shapes[key] for key in sorted(shapes, key=sorted)]


def _edges(shapes):
    """Merge adjacent collinear segments, including partially shared edges."""
    lines: dict = {}
    for vertices, _ in shapes:
        keys = list(vertices)
        for a, b in zip(keys, keys[1:] + keys[:1], strict=True):
            if a == b:
                continue
            first, last = sorted((a, b))
            delta = np.subtract(last, first)
            axis = int(np.argmax(np.abs(delta)))
            slope = delta[1 - axis] / delta[axis]
            offset = first[1 - axis] - slope * first[axis]
            key = (axis, round(slope, 9), round(offset, 9))
            start, end = sorted((a, b), key=lambda p: p[axis])
            lines.setdefault(key, []).append(
                (start[axis], end[axis], vertices[start], vertices[end])
            )
    return tuple(
        edge for segments in lines.values() for edge in _merge(segments)
    )


def _merge(segments):
    ordered = sorted(segments)
    _, high, left, right = ordered[0]
    for low, end, first, last in ordered[1:]:
        if low > high + _EPS:
            yield left, right
            left = first
        if end > high:
            high, right = end, last
    yield left, right


def _map(solution, options):
    x, y = solution.thetas
    box = tuple(
        _viewport(b, options.get(k))
        for b, k in zip(solution.bounds, ("xlim", "ylim"), strict=True)
    )
    shapes = _shapes(solution, box)
    options.setdefault("xlim", box[0])
    options.setdefault("ylim", box[1])
    options.setdefault("ylabel", str(y))
    options.setdefault("grid_alpha", 0)
    template = Series(
        (),
        (),
        (),
        domain=("theta", id(x)),
        ordinate=("theta", id(y)),
        xlabel=str(x),
    )
    records = []
    for i, (vertices, ids) in enumerate(shapes, start=1):
        coords = tuple(vertices.values())
        u, v = zip(*coords, strict=True)
        records.append(
            replace(
                template,
                x=u,
                values=v,
                coordinates=coords,
                region_ids=tuple(ids),
                label=f"Region {i}",
                key=("region", i),
            )
        )
    return [
        Layer("region", tuple(records), {"edges": _edges(shapes)})
    ], template


def _policy_value(solution, region, column, value):
    theta = np.array([[value]])
    values = solution._values(region, theta)
    if column is None:
        return solution._objective(values, theta)
    return float(values[column])


def _curve(solution, variable, options):
    t = solution.thetas[0]
    columns = {id(v): i for i, v in enumerate(solution.variables)}
    if variable is not None and id(variable) not in columns:
        message = "Select one scalar variable from this solution"
        raise ValueError(message)
    column = columns.get(id(variable))
    label = "Objective" if variable is None else str(variable)
    limits = _viewport(solution.bounds[0], options.get("xlim"))
    options.setdefault("xlim", limits)
    template = Series(
        (),
        (),
        (),
        domain=("theta", id(t)),
        key=("policy", id(variable)),
        xlabel=str(t),
        ylabel=label,
        unit=getattr(variable, "unit", None),
    )
    layers = _segments(solution, column, label, limits, template)
    return layers, template


def _segments(solution, column, label, limits, template):
    curves: list[Series] = []
    endpoints: dict = {}
    for region in solution.critical_regions:
        limits_here = _interval(solution, region, limits)
        if limits_here is None:
            continue
        # Only price products can curve between exact breakpoints.
        count = 65 if solution.projection is not None else 2
        xs = tuple(np.linspace(limits_here[0], limits_here[1], count))
        ys = tuple(_policy_value(solution, region, column, v) for v in xs)
        curves.append(
            replace(
                template,
                x=xs,
                values=ys,
                coordinates=xs,
                label=label if not curves else "",
                region_ids=(region.number,),
            )
        )
        for i in (0, -1):
            endpoints.setdefault(round(float(xs[i]), 10), []).append(
                (xs[i], ys[i])
            )
    layers = [Layer("line", tuple(curves))]
    return _mark_endpoints(layers, endpoints, template)


def _mark_endpoints(layers, endpoints, template):
    tied = [
        pair
        for group in endpoints.values()
        if len(group) > 1
        for pair in group
    ]
    if tied:
        xs, ys = zip(*tied, strict=True)
        layers.append(
            Layer(
                "scatter",
                (replace(template, x=xs, values=ys, coordinates=xs),),
            )
        )
    return layers


def _observations(solution, variable, points, template):
    coords = []
    for point in points:
        args = (point,) if np.isscalar(point) else tuple(point)
        result = solution.at(*args)
        args = result.theta
        if len(args) == 1:
            value = result.objective if variable is None else result[variable]
            args = (*args, value)
        coords.append(args)
    xs, ys = zip(*coords, strict=True)
    return Layer(
        "scatter",
        (
            replace(
                template,
                x=xs,
                values=ys,
                coordinates=tuple(coords),
                label="Evaluated",
                key=("observations",),
            ),
        ),
        {"size": 40, "zorder": 5},
    )


def plot_solution(solution, variable, points, options):
    """Construct detached layers in declared parameter order."""
    dimension = len(solution.thetas)
    if dimension == 1:
        layers, template = _curve(solution, variable, options)
    elif dimension == _MAP_DIMENSION and variable is None:
        layers, template = _map(solution, options)
    else:
        message = (
            "Plot one parameter or a two-parameter map without a variable"
        )
        raise ValueError(message)
    points = tuple(points)
    if points:
        layers.append(_observations(solution, variable, points, template))
    return Plot(layers, **options)
