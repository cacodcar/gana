#!/usr/bin/env bash
# Exercise the installed distribution from an isolated working directory.
set -euo pipefail
root="$(cd "$(dirname "$0")/../.." && pwd)"
work="$(mktemp -d)"
cp "$root"/tests/accuracy/{linopy_test,warehouse,netlib}.py "$work/"
cd "$work"
python -I -c 'import gana, highspy; print(gana.__file__, gana.__version__, highspy.Highs().version())'
fetch() {
    curl --fail --silent --show-error --location --retry 3 --max-time 60 \
        --proto '=https' "$1/$2" -o "$2"
}
for name in cap41 cap71; do
    fetch https://people.brunel.ac.uk/~mastjjb/jeb/orlib/files "$name.txt"
done
for name in afiro adlittle; do
    fetch https://raw.githubusercontent.com/ERGO-Code/HiGHS/ae2dc9ee986af5687dc9c0bf2759f3d5e8b558da/check/instances "$name.mps"
done
python -I -m pytest -v linopy_test.py warehouse.py netlib.py --junitxml="${RUNNER_TEMP:-$work}/accuracy.xml"
