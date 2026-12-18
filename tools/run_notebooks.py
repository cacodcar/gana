"""Execute the source notebooks once and retain only validated results."""

import argparse
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import nbformat
from nbclient import NotebookClient
from notebook_artifacts import EXAMPLES, manifest, sources, stage

ROOT = Path(__file__).resolve().parents[1]
CHECKS = ROOT / "tests" / "notebook_results.py"
GUIDES = ROOT / "tests" / "guide_results.py"


def keep_output(output: nbformat.NotebookNode, show_stdout: bool) -> bool:
    """Keep displayed values and printed examples, omitting solver logs."""
    if output.output_type == "stream":
        return output.name == "stdout" and show_stdout
    if output.output_type == "error":
        message = f"{output.ename}: {output.evalue}"
        raise RuntimeError(message)
    return bool(output.get("data"))


def clean_cell(path: Path, cell: nbformat.NotebookNode) -> int:
    """Keep lesson results and remove solver logs with local paths."""
    if cell.source.strip() and cell.execution_count is None:
        message = f"{path}: unexecuted cell: {cell.source[:80]}"
        raise ValueError(message)
    # Use the final expression for results. Opt in to explanatory printouts.
    show_stdout = "show-stdout" in cell.metadata.get("tags", [])
    cell.outputs = [
        output for output in cell.outputs if keep_output(output, show_stdout)
    ]
    return sum("image/png" in o.get("data", {}) for o in cell.outputs)


def validate_outputs(path: Path, notebook: nbformat.NotebookNode) -> None:
    """A skipped cell or missing case study plot must fail the build."""
    figures = sum(
        clean_cell(path, cell)
        for cell in notebook.cells
        if cell.cell_type == "code"
    )
    required = {"plotting.ipynb": 5, "multiparametric.ipynb": 3}
    if path.name in required and figures != required[path.name]:
        message = (
            f"{path}: expected {required[path.name]} plots, got {figures}"
        )
        raise ValueError(message)
    if path.parent.name == "examples" and path.stem in EXAMPLES:
        if figures != 1:
            message = f"{path}: expected one figure, found {figures}"
            raise ValueError(message)


def execute(path: Path, target: Path) -> None:
    """Check the objects created by the lesson in the same fresh kernel."""
    notebook = nbformat.read(path, as_version=4)
    for cell in notebook.cells:
        if cell.cell_type == "code":
            cell.outputs = []
            cell.execution_count = None
            cell.metadata.pop("execution", None)
    if not any(
        c.cell_type == "code" and c.source.strip() for c in notebook.cells
    ):
        message = f"{path}: no executable cells"
        raise ValueError(message)
    # This cell runs only in memory. It never enters the reader's notebook.
    name = path.relative_to(ROOT / "docs").as_posix()
    check = nbformat.v4.new_code_cell(
        "from runpy import run_path\n"
        f"run_path({str(CHECKS)!r})['check']({name!r}, globals())\n"
        f"run_path({str(GUIDES)!r})['check']({name!r}, globals())"
    )
    notebook.cells.append(check)
    with TemporaryDirectory() as work:
        client = NotebookClient(
            notebook,
            kernel_name="python3",
            timeout=120,
            force_raise_errors=True,
            record_timing=False,
        )
        client.execute(cwd=work)
    if notebook.cells.pop().execution_count is None:
        message = f"{path}: skipped numerical checks"
        raise ValueError(message)
    validate_outputs(path, notebook)
    target.parent.mkdir(exist_ok=True, parents=True)
    nbformat.write(notebook, target)


def run(output: Path, commit: str) -> None:
    """Publish a manifest only when all source notebooks succeed."""
    docs = ROOT / "docs"
    output.mkdir(parents=True, exist_ok=False)
    for path in sources(docs):
        print(f"Running {path}", flush=True)
        execute(docs / path, output / path)
    record = manifest(docs, output, commit)
    (output / "manifest.json").write_text(
        json.dumps(record, indent=2) + "\n", encoding="utf-8"
    )


def main() -> None:
    """Read the Docs runs independently of GitHub's artifact store."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--readthedocs", action="store_true")
    args = parser.parse_args()
    if args.readthedocs and os.getenv("READTHEDOCS", "").lower() != "true":
        parser.error("Only stage in a disposable Read the Docs checkout.")
    commit = os.environ.get("GITHUB_SHA") or os.environ.get(
        "READTHEDOCS_GIT_COMMIT_HASH", "local"
    )
    run(args.output, commit)
    if args.readthedocs:
        stage(ROOT / "docs", args.output, commit)


if __name__ == "__main__":
    main()
