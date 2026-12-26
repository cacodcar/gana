#!/usr/bin/env bash
# Exercise partial commits against an isolated Git index and working tree.
set -euo pipefail
root=$(git rev-parse --show-toplevel)
tmp=$(mktemp -d)
trap 'rm -rf -- "$tmp"' EXIT
unset GIT_DIR GIT_WORK_TREE GIT_INDEX_FILE GIT_COMMON_DIR
git init -q "$tmp"
(
    cd "$tmp"
    git config --local core.hooksPath .githooks
    mkdir .githooks src
    cp "$root/.githooks/pre-commit" .githooks/
    cp "$root/ruff.toml" .
    touch README.md
    git add README.md ruff.toml
    git hook run pre-commit

    ln -s "$root/.quality-venv" .quality-venv
    file='src/partial edit.py'
    echo 'value = 1' > "$file"
    git add "$file"
    echo 'import unused' > "$file"
    git hook run pre-commit
    grep -qx 'import unused' "$file"

    for invalid in 'import unused' 'value=1'; do
        echo "$invalid" > "$file"
        git add "$file"
        echo 'value = 1' > "$file"
        if git hook run pre-commit > output 2>&1; then
            echo "Accepted invalid staged content: $invalid" >&2
            exit 1
        fi
        grep -Fq "$file" output
        [[ $(git show ":$file") == "$invalid" ]]
        grep -qx 'value = 1' "$file"
    done
)
