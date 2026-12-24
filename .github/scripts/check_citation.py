"""Check the software citation against CFF 1.2.0 and the package version."""

import sys
import tomllib
from pathlib import Path

from cffconvert import Citation

citation = Citation(Path("CITATION.cff").read_text(encoding="utf-8"))
metadata = citation.cffobj
if metadata["cff-version"] != "1.2.0" or metadata.get("type") != "software":
    sys.exit("CITATION.cff must use CFF 1.2.0 and type software.")
citation.validate()

with Path("pyproject.toml").open("rb") as package:
    version = tomllib.load(package)["project"]["version"]
cited = metadata.get("version")
if cited != version:
    sys.exit(
        f"CITATION.cff version {cited!r} must match "
        f"pyproject.toml version {version!r}.",
    )
