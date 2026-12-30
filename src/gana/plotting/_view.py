"""Offline inspection of captured figures, independent of their models."""

from collections.abc import Mapping
from html import escape
from io import BytesIO
from json import dumps
from pathlib import Path

from IPython.display import display

from ._inspection import capture
from .plot import Layout, Plot
from .theme import THEME_VERSION

_ASSETS = Path(__file__).with_name("assets")


def _cases(figure):
    if not isinstance(figure, Mapping):
        figure = {"Plot": figure}
    if not figure:
        message = "Supply at least one case"
        raise ValueError(message)
    for label, case in figure.items():
        if not isinstance(label, str) or not label.strip():
            message = "Case labels must be nonempty strings"
            raise ValueError(message)
        if not isinstance(case, (Plot, Layout)):
            message = "Each case must be a Plot or Layout"
            raise TypeError(message)
    return figure


def _caption(label, captions, multiple):
    text = escape(label) if multiple else ""
    if label in captions:
        text += f"<small>{escape(captions[label])}</small>"
    return f"<figcaption>{text}</figcaption>" if text else ""


def _document(figure, selector, compare, captions, preview):
    if not isinstance(selector, str) or not selector.strip():
        message = "Supply a nonempty selector label"
        raise ValueError(message)
    cases = _cases(figure)
    captions = {} if captions is None else captions
    if not isinstance(captions, Mapping) or any(
        k not in cases or not isinstance(v, str) for k, v in captions.items()
    ):
        message = "Map case labels to text captions"
        raise ValueError(message)
    keys: dict = {}
    charts, records = [], []
    for name, case in cases.items():
        data = capture(case, keys, preview)
        title = escape(name)
        caption = _caption(name, captions, len(cases) > 1)
        charts.append(
            f'<figure>{caption}<div class="graph">'
            f'<img alt="{title}" src="data:image/svg+xml;base64,'
            f'{data["image"]}"></div></figure>'
        )
        records.append({"name": name, "rows": data["rows"]})
    payload = {
        "schema": 1,
        "theme": THEME_VERSION,
        "selector": selector,
        "compare": bool(compare),
        "cases": records,
    }
    # The HTML parser recognizes a closing script tag even in JSON strings.
    encoded = dumps(payload, allow_nan=False).replace("<", r"\u003c")
    style = (_ASSETS / "view.css").read_text(encoding="utf-8")
    script = (_ASSETS / "view.js").read_text(encoding="utf-8")
    return (
        '<!doctype html><html lang="en"><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width,initial-scale=1">'
        f"<title>{escape(selector if len(cases) > 1 else 'Plot')}</title>"
        f"<style>{style}</style><body><main>"
        '<header></header><div class="charts">'
        f"{''.join(charts)}</div><section></section></main>"
        f'<script type="application/json">{encoded}</script>'
        f"<script>{script}</script></body></html>"
    )


class View:
    """A self-contained snapshot with no references to the original model."""

    def __init__(self, figure, *, selector, compare, captions):
        preview = BytesIO()
        self._html = _document(figure, selector, compare, captions, preview)
        self._preview = preview.getvalue()

    def to_html(self):
        """Return the complete standalone HTML document."""
        return self._html

    def save(self, path):
        """Write a standalone HTML file and return its path."""
        path = Path(path)
        if path.suffix.lower() not in {".html", ".htm"}:
            message = "Save an interactive view as HTML"
            raise ValueError(message)
        path.write_text(self.to_html(), encoding="utf-8")
        return path

    def _repr_png_(self):
        """Show the first case when the notebook requires a static image."""
        return self._preview

    def _repr_html_(self):
        """Isolate each notebook output, including repeated displays."""
        return (
            '<iframe title="Interactive plot" sandbox="allow-scripts" '
            'style="width:100%;height: min(80vh, 760px);border:0" '
            f'srcdoc="{escape(self.to_html())}"></iframe>'
        )

    def display(self):
        """Display the captured view once in the current notebook."""
        display(self)
