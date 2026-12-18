"""Only corresponding, complete notebook results may enter Sphinx builds."""

import json
from pathlib import Path

import pytest
from notebook_artifacts import EXAMPLES, TUTORIALS, manifest, sources, stage


@pytest.fixture
def lesson_tree(tmp_path):
    """Create distinct sources and results without executing a solver."""
    docs = tmp_path / "docs"
    results = tmp_path / "results"
    for folder, names in (("tutorials", TUTORIALS), ("examples", EXAMPLES)):
        for tree, content in ((docs, "input"), (results, "result")):
            (tree / folder).mkdir(parents=True)
            for name in names:
                (tree / folder / f"{name}.ipynb").write_text(content)
    record = manifest(docs, results, "abc")
    (results / "manifest.json").write_text(json.dumps(record))
    return docs, results


def test_new_lesson_is_discovered_but_generated_copies_are_ignored(
    lesson_tree,
):
    docs, _ = lesson_tree
    added = Path("tutorials/advanced/reduction.ipynb")
    for folder in ("", "jupyter_execute", "_build", ".ipynb_checkpoints"):
        path = docs / "tutorials" / folder / "advanced/reduction.ipynb"
        path.parent.mkdir(parents=True)
        path.touch()
    assert set(sources(docs)) == {
        *(Path("examples") / f"{name}.ipynb" for name in EXAMPLES),
        *(Path("tutorials") / f"{name}.ipynb" for name in TUTORIALS),
        added,
    }


def test_no_lessons_is_an_error(tmp_path):
    with pytest.raises(FileNotFoundError, match="Missing documentation"):
        sources(tmp_path)


def test_deleted_required_lesson_fails(lesson_tree):
    docs, _ = lesson_tree
    (docs / "examples/energy.ipynb").unlink()
    with pytest.raises(FileNotFoundError, match=r"energy\.ipynb"):
        sources(docs)


@pytest.mark.parametrize("changed", ["input", "result", "commit", "missing"])
def test_reject_invalid_run_before_copying(lesson_tree, changed):
    docs, results = lesson_tree
    last = sources(docs)[-1]
    if changed == "input":
        (docs / last).write_text("updated")
    elif changed == "result":
        (results / last).write_text("updated")
    elif changed == "missing":
        (results / last).unlink()
    revision = "new" if changed == "commit" else "abc"
    with pytest.raises((ValueError, FileNotFoundError)):
        stage(docs, results, revision)
    assert (docs / sources(docs)[0]).read_text() == "input"


def test_verified_results_are_staged(lesson_tree):
    docs, results = lesson_tree
    stage(docs, results, "abc")
    assert all((docs / path).read_text() == "result" for path in sources(docs))
