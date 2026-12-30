"""Composable two-dimensional scientific plots for arrays and Gana quantities.

CHECK_INDICES enables semantic index validation by default. Set it to False
on this module to skip those checks and let Matplotlib validate artist shapes.
"""

from importlib import import_module
from typing import TYPE_CHECKING

from .api import (
    ElementPlots,
    PlotMethods,
    area,
    band,
    bar,
    errorbar,
    grid,
    interactive,
    line,
    scatter,
    stacked,
)
from .data import Series, Snapshot, snapshot

if TYPE_CHECKING:
    from .plot import Layout, Plot, RenderedPlot
    from .theme import THEME_VERSION, style_context

CHECK_INDICES = True

__all__ = [
    "CHECK_INDICES",
    "THEME_VERSION",
    "ElementPlots",
    "Layout",
    "Plot",
    "PlotMethods",
    "RenderedPlot",
    "Series",
    "Snapshot",
    "area",
    "band",
    "bar",
    "errorbar",
    "grid",
    "interactive",
    "line",
    "scatter",
    "snapshot",
    "stacked",
    "style_context",
]


def __getattr__(name):
    """Expose the actual plotting classes and theme on first access."""
    if name in {"Layout", "Plot", "RenderedPlot"}:
        return getattr(import_module(".plot", __name__), name)
    if name in {"THEME_VERSION", "style_context"}:
        return getattr(import_module(".theme", __name__), name)
    raise AttributeError(name)


def __dir__():
    """Include deferred exports in completion and interactive inspection."""
    return sorted(set(globals()).union(__all__))
