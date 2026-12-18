"""Exercise the exact Python snippets that readers copy outside notebooks."""

import re
import runpy
from pathlib import Path
from textwrap import dedent

from numpy.testing import assert_allclose

ROOT = Path(__file__).resolve().parents[1]


def example(path, pattern):
    """Run the sole Python example without relying on a previous session."""
    text = (ROOT / path).read_text(encoding="utf-8")
    (source,) = re.findall(pattern, text, re.MULTILINE)
    script = Path("guide.py")
    script.write_text(dedent(source), encoding="utf-8")
    return runpy.run_path(str(script))["p"]


def test_readme_desks(tmp_path, monkeypatch):
    """One decision covers each consecutive block of five workdays."""
    monkeypatch.chdir(tmp_path)
    program = example("README.md", r"^```python\n([\s\S]*?)^```")
    assert_allclose(program.solution.asdict()["desks"], [12, 9])
    assert_allclose(program.A, [[-1, 0]] * 5 + [[0, -1]] * 5)


def test_installation_boxes(tmp_path, monkeypatch):
    """The integer order must cover a fractional requirement."""
    monkeypatch.chdir(tmp_path)
    program = example(
        "docs/tutorials/installation.rst",
        r"^\.\. code-block:: python\n\n((?:   .*\n|\n)+)",
    )
    assert_allclose(program.solution.asdict()["boxes"], [3])
    assert_allclose(program.obj(), 12)
