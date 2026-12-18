"""Pair documentation notebooks with results from the same checkout."""

import hashlib
import json
import shutil
from pathlib import Path

EXAMPLES = {
    "batch",
    "facility",
    "diet",
    "energy",
    "machine",
    "supplier",
    "transport",
}
TUTORIALS = {
    "constraints",
    "display",
    "elements",
    "export",
    "functions",
    "import_solution",
    "indices",
    "inspect-solution",
    "inspection",
    "multiparametric",
    "multiscale",
    "objectives",
    "parameters",
    "plotting",
    "reduction",
    "reoptimization",
    "selection",
    "sigma",
    "solver",
    "sparse",
    "symbolic-parameters",
    "thetas",
    "variables",
}


def sources(docs: Path) -> list[Path]:
    """Discover new lessons and fail if a required lesson disappears."""
    paths = {
        path.relative_to(docs)
        for folder in ("examples", "tutorials")
        for path in (docs / folder).rglob("*.ipynb")
        if not {
            ".ipynb_checkpoints",
            "_build",
            "jupyter_execute",
        }.intersection(path.relative_to(docs).parts)
    }
    required = {Path(f"examples/{stem}.ipynb") for stem in EXAMPLES}
    required.update(Path(f"tutorials/{stem}.ipynb") for stem in TUTORIALS)
    missing = required - paths
    if missing:
        names = ", ".join(sorted(map(str, missing)))
        message = f"Missing documentation notebooks: {names}"
        raise FileNotFoundError(message)
    return sorted(paths)


def manifest(docs: Path, results: Path, commit: str) -> dict:
    """Bind every input and its executed copy to a single revision."""
    return {
        "commit": commit,
        "notebooks": {
            path.as_posix(): {
                "source": hashlib.sha256(
                    (docs / path).read_bytes()
                ).hexdigest(),
                "output": hashlib.sha256(
                    (results / path).read_bytes()
                ).hexdigest(),
            }
            for path in sources(docs)
        },
    }


def stage(docs: Path, results: Path, commit: str) -> None:
    """Validate the entire run before copying into a disposable Sphinx tree."""
    saved = json.loads((results / "manifest.json").read_text(encoding="utf-8"))
    if saved != manifest(docs, results, commit):
        message = "Notebook results do not match this documentation build."
        raise ValueError(message)
    for path in sources(docs):
        shutil.copyfile(results / path, docs / path)
