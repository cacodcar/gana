"""Capture observations and their positions in a rendered SVG."""

from __future__ import annotations

from base64 import b64encode
from io import BytesIO
from math import isfinite

import numpy as np
from matplotlib import pyplot as plt

from .plot import Layout, Plot
from .render import panel_entries
from .theme import style_context


def _panels(figure):
    """Follow the renderer's order, including blank cells in a grid."""
    if isinstance(figure, Plot):
        for panel in figure._panels():
            yield panel_entries(figure.layers, panel)
    else:
        for row in figure.rows:
            for cell in row:
                yield (
                    panel_entries(cell.layers, cell._panels()[0])
                    if cell is not None
                    else []
                )


def _number(value):
    if value is None:
        return None
    number = float(value)
    return number if isfinite(number) else None


def _quantity(series):
    """Only a native variable's solution number varies between its solves."""
    key = series.key
    if (
        series.n_sol is not None
        and key[:2] == (id(series.source), series.n_sol)
        and hasattr(series.source, "_symbol_storage")
    ):
        return (key[0], *key[2:])
    return key


def _bounds(axis):
    """Use the SVG axes rectangle in fractions of the exported figure."""
    width, height = axis.figure.get_size_inches() * axis.figure.dpi
    left, bottom, w, h = axis.bbox.bounds
    return [left / width, 1 - (bottom + h) / height, w / width, h / height]


def _position(axis, values):
    """Use the final SVG draw, including layout, log scales and inversion."""
    x = np.asarray(axis.convert_xunits(values), dtype=float)
    points = np.column_stack((x, np.zeros(len(x))))
    pixels = axis.get_xaxis_transform().transform(points)
    width = axis.figure.get_figwidth() * axis.figure.dpi
    return {
        "bounds": _bounds(axis),
        "positions": [_number(x / width) for x in pixels[:, 0]],
    }


def _profile(axis, slot, layer, series, keys, local):
    """Assign local integers to identities. Keep source objects in Python."""
    labels = tuple(str(x) for x in series.x)
    if not (len(series.coordinates) == len(labels) == len(series.values)):
        message = "An observation needs one coordinate, x and value"
        raise ValueError(message)
    xlabel = axis.get_xlabel() or series.xlabel
    # Default array offsets have meaning only inside their own figure.
    domain = series.domain
    if not domain and series.key == (id(series.source),):
        domain = local
    scale = (domain, series.coordinates, series.x, xlabel)
    # Repeated abscissas cannot identify a unique point in another case.
    unique = len(set(series.coordinates)) == len(set(labels)) == len(labels)
    axis_key = ("axis", scale) if unique else object()
    group = keys.setdefault(axis_key, len(keys))
    identity = (
        "quantity",
        group,
        slot,
        series.panel,
        _quantity(series),
        series.ordinate,
        series.unit,
        axis.get_ylabel(),
        layer.chart,
    )
    return {
        "group": group,
        "key": keys.setdefault(identity, len(keys)) if series.key else None,
        "label": str(series.label),
        "unit": str(series.unit or ""),
        "x": labels,
        "xlabel": xlabel,
        "values": [_number(y) for y in series.values],
        **_position(axis, series.x),
    }


def _region_map(axis, entries):
    """Capture the drawn polygons, with both coordinates of each marker."""
    if axis.get_xscale() != "linear" or axis.get_yscale() != "linear":
        message = "Interactive region maps require linear axes"
        raise ValueError(message)
    regions, points = [], []
    for layer, series in entries:
        vertices = [
            (float(x), float(y))
            for x, y in zip(series.x, series.values, strict=True)
        ]
        if layer.chart == "region":
            regions.append(
                {
                    "label": series.label,
                    "ids": series.region_ids,
                    "vertices": vertices,
                }
            )
        elif layer.chart == "scatter":
            points.extend(vertices)
        else:
            message = "Overlay region maps with scatter points only"
            raise ValueError(message)
    return {
        "panel": axis.get_title(),
        "labels": [axis.get_xlabel(), axis.get_ylabel()],
        "limits": [axis.get_xlim(), axis.get_ylim()],
        "bounds": _bounds(axis),
        "regions": regions,
        "points": points,
    }


def _records(axes, panels, keys):
    local = object()
    rows = []
    for slot, (axis, entries) in enumerate(zip(axes, panels, strict=True)):
        if any(layer.chart == "region" for layer, _ in entries):
            rows.append(_region_map(axis, entries))
            continue
        for layer, series in entries:
            if layer.chart not in {"line", "bar", "scatter"}:
                message = (
                    f"Interactive inspection does not support {layer.chart}"
                )
                raise ValueError(message)
            if len(series.values):
                row = _profile(axis, slot, layer, series, keys, local)
                row["panel"] = axis.get_title()
                rows.append(row)
    if not rows:
        message = "Supply a figure with observations"
        raise ValueError(message)
    return rows


def capture(figure: Plot | Layout, keys: dict, preview: BytesIO) -> dict:
    """Serialize a snapshot without retaining mutable plotting state."""
    result = figure.render()
    try:
        panels = tuple(_panels(figure))
        image = BytesIO()
        rows: list[dict] = []

        def collect(event):
            # SVG and screen backends may position the same axes differently.
            rows[:] = _records(result.axes, panels, keys)

        canvas = result.figure.canvas
        callback = canvas.mpl_connect("draw_event", collect)
        try:
            with style_context(
                figure.options.get("profile", "computer"),
                figure.options.get("rc"),
            ):
                result.figure.savefig(
                    image, format="svg", metadata={"Date": None}
                )
        finally:
            canvas.mpl_disconnect(callback)
        # A static MIME alternative remains available to notebook readers
        # that cannot run HTML. One preview represents the default case.
        if not preview.tell():
            result.figure.savefig(preview, format="png", dpi=100)
        return {
            "rows": rows,
            "image": b64encode(image.getvalue()).decode("ascii"),
        }
    finally:
        plt.close(result.figure)
