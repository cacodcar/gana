"""Generate the homepage illustrations outside the Sphinx build."""

import argparse
import base64
import hashlib
import json
import os
import shutil
from ast import literal_eval
from pathlib import Path
from runpy import run_path
from tempfile import TemporaryDirectory

import nbformat
from nbclient import NotebookClient
from notebook_artifacts import manifest

DOCS = Path(__file__).resolve().parents[1] / "docs"
PLOTS = DOCS / "_static/plots/homepage"


def verify(notebooks: Path) -> None:
    """Require the verified notebooks for this checkout before exporting."""
    commit = os.environ.get("GITHUB_SHA", "local")
    saved = json.loads(
        (notebooks / "manifest.json").read_text(encoding="utf-8")
    )
    if saved != manifest(DOCS, notebooks, commit):
        message = "Regenerate the verified notebooks for this checkout."
        raise ValueError(message)


MAP = """
import json
from dataclasses import replace
from math import dist, ulp
from pathlib import Path
from gana.plotting import Plot, interactive

# Here the two plant capacities and their sum give integral breakpoints.
# BLAS roundoff can put the same corner on opposite sides of a shared edge.
def corner(point):
    exact = tuple(float(round(v)) for v in point)
    if dist(point, exact) > 16 * ulp(1000.0):  # upper demand limit
        raise ValueError(f"Unexpected nonintegral transport corner {point}")
    return exact

def polygon(series):
    coords = tuple(map(corner, series.coordinates))
    x, y = zip(*coords, strict=True)
    return replace(series, x=x, values=y, coordinates=coords)

chart = s.plot(points=[(400, 300)], xlabel="First demand (units)",
               ylabel="Second demand (units)", fig_size=(6.4, 3.6),
               rc={"savefig.transparent": True, "legend.frameon": False,
                   "svg.hashsalt": "gana-transport"})
regions, markers = chart.layers
edges = tuple((corner(a), corner(b)) for a, b in regions.options["edges"])
regions = replace(regions, series=tuple(map(polygon, regions.series)),
                  options={**regions.options, "edges": edges})
chart = Plot([regions, markers], **chart.options)
interactive(chart).save("transport.html")
chart.save("transport.png")
sample = s.at(400, 300)
flows = [float(sample[p.x[i]]) for i in range(4)]
Path("point.json").write_text(json.dumps([flows, float(sample.objective)]))
"""


def execute(notebook: nbformat.NotebookNode, work: str) -> None:
    """Render a disposable notebook in an isolated kernel."""
    NotebookClient(
        notebook,
        kernel_name="python3",
        timeout=120,
        force_raise_errors=True,
    ).execute(cwd=work)


def export_map(folder: Path) -> tuple[list[float], float]:
    """Run the transportation example and export directly from its solution."""
    notebook = nbformat.read(DOCS / "examples/transport.ipynb", as_version=4)
    notebook.cells.append(nbformat.v4.new_code_cell(MAP))
    with TemporaryDirectory() as work:
        execute(notebook, work)
        for name in ("transport.html", "transport.png"):
            shutil.copyfile(Path(work) / name, folder / name)
        data = (Path(work) / "point.json").read_text(encoding="utf-8")
    shipments, cost = json.loads(data)
    return shipments, cost


def capture(source: str) -> dict:
    """Keep only the equations and final query from an isolated notebook."""
    cell = nbformat.v4.new_code_cell(source)
    notebook = nbformat.v4.new_notebook(cells=[cell])
    with TemporaryDirectory() as work:
        execute(notebook, work)
    outputs = [o["data"] for o in notebook.cells[0].outputs if "data" in o]
    equations = [
        display["text/latex"].strip("$")
        for display in outputs
        if "text/latex" in display
    ]
    text = outputs[-1]["text/plain"]
    bill, packs, *_ = literal_eval(text)
    return {
        "source": hashlib.sha256(source.encode()).hexdigest(),
        "math": equations,
        "text": text,
        "bill": bill,
        "packs": packs,
    }


def capture_results() -> dict:
    """Solve exactly the six examples available in the selector."""
    examples = run_path(str(DOCS / "_examples.py"))
    return {
        key: capture(examples["model"](key))
        for key, *_ in examples["FEATURES"]
    }


CARD = """
%matplotlib inline
from io import BytesIO
from matplotlib.figure import Figure

def card_png(figure):
    for axis in figure.axes:
        if legend := axis.get_legend():
            legend.set_frame_on(False)
        # Let the page show through the hatching on bars and areas.
        for artist in (*axis.patches, *axis.collections):
            if artist.get_hatch():
                artist.set_facecolor("none")
    buffer = BytesIO()
    figure.savefig(buffer, format="png", transparent=True, dpi=180,
                   bbox_inches="tight")
    return buffer.getvalue()

png = get_ipython().display_formatter.formatters["image/png"]
png.for_type(Figure, card_png)
"""


def export_studies(notebooks: Path, folder: Path) -> None:
    """Re-render each verified plot on a transparent canvas for the gallery."""
    examples = run_path(str(DOCS / "_examples.py"))
    for slug, *_ in examples["STUDIES"]:
        source = notebooks / "examples" / f"{slug}.ipynb"
        notebook = nbformat.read(source, as_version=4)
        notebook.cells.insert(0, nbformat.v4.new_code_cell(CARD))
        with TemporaryDirectory() as work:
            execute(notebook, work)
        figures = [
            output.data["image/png"]
            for cell in notebook.cells
            for output in cell.get("outputs", [])
            if "image/png" in output.get("data", {})
        ]
        if len(figures) != 1:
            message = f"Expected one result figure in {source.name}"
            raise ValueError(message)
        (folder / f"{slug}-card.png").write_bytes(base64.b64decode(figures[0]))


def main() -> None:
    """Refresh the checked-in assets using validated case studies."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--notebooks", type=Path, required=True)
    notebooks = parser.parse_args().notebooks
    verify(notebooks)
    PLOTS.mkdir(exist_ok=True, parents=True)
    results = capture_results()
    path = DOCS / "_generated/homepage-results.json"
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    export_map(PLOTS)
    export_studies(notebooks, PLOTS)


if __name__ == "__main__":
    main()
