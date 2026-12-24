"""Run the complete contract suite, forwarding options to pytest."""

import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import pytest

FAMILIES = {
    "I": 6,
    "P": 7,
    "V": 6,
    "T": 5,
    "F": 5,
    "S": 4,
    "C": 5,
    "O": 3,
    "M": 6,
}
CONTRACTS = [
    f"{letter}{n:02d}"
    for letter, count in FAMILIES.items()
    for n in range(1, count + 1)
]


def contract_ids(nodeid):
    """Read contract numbers from the test name without parameter values."""
    return re.findall(
        r"[IPVTFSCOM]\d{2}", nodeid.split("[")[0].split("::", 1)[-1].upper()
    )


def pytest_terminal_summary(terminalreporter):
    """A joint property contributes one case to each contract it checks."""
    totals = defaultdict(Counter)
    for outcome in (
        "passed",
        "failed",
        "error",
        "skipped",
        "xfailed",
        "xpassed",
    ):
        for report in terminalreporter.stats.get(outcome, []):
            for code in set(contract_ids(report.nodeid)):
                totals[code][outcome] += 1
    if not totals:
        return
    terminalreporter.write_sep("-", "Contract results by pytest case")
    for key in CONTRACTS:
        if key in totals:
            result = ", ".join(
                f"{n} {status}" for status, n in totals[key].items()
            )
            terminalreporter.write_line(f"{key}  {result}")


def main(*, plugins=()):
    folder = Path(__file__).parent
    files = sorted(folder.glob("*_test.py")) + sorted(folder.glob("v2_*.py"))
    return pytest.main(
        [*map(str, files), *sys.argv[1:]],
        plugins=[sys.modules[__name__], *plugins],
    )


if __name__ == "__main__":
    raise SystemExit(main())
