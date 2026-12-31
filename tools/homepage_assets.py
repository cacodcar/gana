"""Generate the homepage illustrations outside the Sphinx build."""

import argparse
import json
import os
import shutil
from pathlib import Path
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
from pathlib import Path
from gana.plotting import interactive

chart = s.plot(points=[(400, 300)], xlabel="First demand (units)",
               ylabel="Second demand (units)", fig_size=(6.4, 3.6))
interactive(chart).save("transport.html")
chart.save("transport.png")
sample = s.at(400, 300)
flows = [float(sample[p.x[i]]) for i in range(4)]
Path("point.json").write_text(json.dumps([flows, float(sample.objective)]))
"""


def export_map(folder: Path) -> tuple[list[float], float]:
    """Run the transportation example and export directly from its solution."""
    notebook = nbformat.read(DOCS / "examples/transport.ipynb", as_version=4)
    notebook.cells.append(nbformat.v4.new_code_cell(MAP))
    with TemporaryDirectory() as work:
        NotebookClient(
            notebook,
            kernel_name="python3",
            timeout=120,
            force_raise_errors=True,
        ).execute(cwd=work)
        for name in ("transport.html", "transport.png"):
            shutil.copyfile(Path(work) / name, folder / name)
        data = (Path(work) / "point.json").read_text(encoding="utf-8")
    shipments, cost = json.loads(data)
    return shipments, cost


def main() -> None:
    """Refresh the checked-in assets using validated case studies."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--notebooks", type=Path, required=True)
    notebooks = parser.parse_args().notebooks
    verify(notebooks)
    PLOTS.mkdir(exist_ok=True, parents=True)
    export_map(PLOTS)


if __name__ == "__main__":
    main()
