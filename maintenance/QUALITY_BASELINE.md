# Gana quality baseline

This is the original exploratory measurement. The
[reproduction guide](REPRODUCIBLE_BASELINE.md) explains how to replay the
[verified baseline from September 21, 2026](https://github.com/cacodcar/gana/tree/971caf0acd394d4b97bdce7d471673ca9f464da3/quality/baselines/2026-09-21).
For current measurements, follow the [quality gates](QUALITY_GATES.md).

Measured on 2026-09-21 against version 1.0.14, branch `main`, commit
`8b61ba5d62bc0be3d48722896e08cf89945908a4`, including the existing local
one-line change in `src/gana/sets/parameter.py`. The untracked, empty
`docs/examples/insurance.ipynb` was not executed. Neither file was changed.

## Historical VS Code tasks

These tasks belonged to the measured revision. For current commands, see
[quality gates](QUALITY_GATES.md).

Open a Gana file, run **Python: Select Interpreter**, and select an environment
containing Gana's dependencies, Radon, pytest, pytest-cov, and Hypothesis.
The existing shared environment used for this baseline is:

```text
/Users/cacodcar/Research/kuru/.venv/bin/python
```

Run **Tasks: Run Task** and select **Gana: All Quality Checks**, or select an
individual Gana task. **Tasks: Run Test Task** selects the coverage task.

The tasks use the Python extension's selected interpreter and the Gana folder
as their working directory. They inspect `src/gana` and run `tests`; they do
not install dependencies, format code, or apply fixes. The coverage task also
measures branches. The complexity filter is labeled **B or worse** because
`--min B` displays grades B through F, not grades better than B.

Running the test task can create `.coverage`, pytest/Hypothesis caches, and
MPS/solution files in Gana because the current tests and solver code write
relative paths. The initial baseline below was instead run from a fresh
temporary working directory so existing workspace files were not overwritten.
Do not run solver tests in a directory containing valuable same-named exports.

These tasks are manual checks, not automatic edits or CI gates. Radon reports
grades but does not make a high complexity score fail the task. No arbitrary
coverage threshold has been imposed.

## Environment and reproduction

| Component | Version |
| --- | --- |
| Python | 3.13.7 |
| Radon | 6.0.1 |
| pytest | 8.4.2 |
| pytest-cov | 7.0.0 |
| coverage | 7.11.0 |
| Hypothesis | 6.142.3 |
| Gurobi Python package | 12.0.3 |
| PPOPT | 1.6.12 |
| IPython | 9.6.0 |

All dependencies were already present; nothing was installed. An earlier
attempt using system Python failed during collection because its environment
lacked Gurobi. This successful baseline supersedes that environment-limited
attempt; it does not imply testing on Python 3.12.

Radon commands, with `python` denoting the interpreter above:

```text
python -m radon cc src/gana -s -a
python -m radon cc src/gana --min B -s -a
python -m radon mi src/gana -s
python -m radon raw src/gana
```

The test run used a temporary directory as its working directory, the absolute
repository path on `PYTHONPATH`, bytecode generation disabled, and temporary
locations for `COVERAGE_FILE`, `HYPOTHESIS_STORAGE_DIRECTORY`, and
`MPLCONFIGDIR`. Its pytest arguments were:

```text
<gana>/tests -q -p no:cacheprovider --tb=short
--cov=<gana>/src/gana --cov-branch --cov-report=term-missing
--cov-report=json:<temporary-directory>/coverage.json
```

The temporary run artifacts were stored at:
`/var/folders/w4/67h4yjmj6dj3l3gp3sz0hbqr0000gn/T/gana-quality-baseline-t9p3_n8y`.
They include `complexity.json`, `maintainability.json`, `raw.json`,
`coverage.json`, and `pytest.txt`. Temporary artifacts may be removed by the OS;
the measurements below are the durable summary.

## Results

**14 tests passed in 40.70 seconds**, including the existing Gurobi and PPOPT
tests. There were no failed or skipped tests. Stderr contained an invalid-user-
locale diagnostic despite exit code 0; no locale setting was changed.

| Coverage measure | Covered / total | Percentage |
| --- | --- | --- |
| Statements | 1,871 / 3,507 | 53.4% |
| Branches | 585 / 1,662 | 35.2% |
| Combined statements and branches | 2,456 / 5,169 | 47.5% |

The terminal rounds combined coverage to 48%. There are 1,636 missing statements,
1,077 missing branches, 217 partially covered branches, and 38 excluded lines.

| Module | Combined coverage |
| --- | --- |
| `operators/sigma.py` | 95.5% |
| `sets/variable.py` | 57.7% |
| `block/program.py` | 52.4% |
| `sets/function.py` | 50.0% |
| `sets/constraint.py` | 49.5% |
| `sets/parameter.py` | 34.6% |
| `sets/theta.py` | 28.1% |
| `block/solution.py` | 24.4% |

These are execution measurements, not proof of semantic correctness. For
example, the summation tests cover ordinary variable sums but not the full
empty-domain, expression-summation, or negation contract. The two functions
named `test_import_solution` in `tests/sol_test.py` still shadow one another:
only the later JSON test is collected. It also relies on an MPS artifact
generated by an earlier test. Passing the suite does not resolve those gaps.

## Complexity and maintainability

Radon analyzed 355 blocks (classes, functions, and methods). Average complexity
is **4.47, grade A**. Class methods are counted once as reported by Radon's CLI;
they are not counted again from the nested JSON class descriptions.

| Complexity grade | Blocks |
| --- | ---: |
| A | 277 |
| B | 43 |
| C | 20 |
| D | 10 |
| E | 4 |
| F | 1 |

There are 78 blocks graded B or worse, including 15 graded D through F.
The average hides the following concentrated complexity:

| Block | Source line | Score | Grade |
| --- | ---: | ---: | --- |
| `F.generate_matrices` | `sets/function.py:738` | 50 | F |
| `F.latex` | `sets/function.py:948` | 39 | E |
| `Prg.latex` | `block/program.py:1734` | 38 | E |
| `F.__mul__` | `sets/function.py:1562` | 34 | E |
| `Prg.__setattr__` | `block/program.py:763` | 31 | E |
| `F.__sub__` | `sets/function.py:1356` | 29 | D |
| `Prg.show` | `block/program.py:1851` | 29 | D |
| `P.__mul__` | `sets/parameter.py:557` | 27 | D |

Radon's maintainability index is **0.0, grade C** for `sets/function.py`,
`sets/parameter.py`, and `block/program.py`. The remaining 29 Python files are
grade A, including empty files. This metric is a heuristic affected by module
size, complexity, and comments; it does not mean those three modules are unusable.

## Raw metrics

Across 32 Python source files:

| Metric | Count |
| --- | ---: |
| Physical lines | 9,418 |
| Source lines of code | 5,192 |
| Logical lines of code | 4,021 |
| Comment occurrences | 1,596 |
| Multiline-string lines | 934 |
| Blank lines | 1,618 |

Radon's line categories use different definitions and should not all be added
together. Empty placeholder modules contribute no executable statements.

## How approved changes should use this baseline

Compare complexity and maintainability for affected functions/modules, and
explain changes in raw size. Add semantic regression tests for changed behavior
and report statement and branch coverage separately. Do not trade correctness
for a better average score, remove meaningful coverage targets, or rewrite
unrelated code solely to improve metrics.

The first priorities remain regression coverage for expression coefficients,
zero/constant handling, indexing, export semantics, and solver-result integrity.
Refactor the high-complexity expression paths incrementally after these tests
exist. Display/LaTeX hotspots can follow mathematical correctness work.

Source code and existing tests were not modified to obtain this baseline.
Future implementation still requires the user's explicit approval.

## References

- [VS Code tasks and selected interpreter](https://code.visualstudio.com/docs/debugtest/tasks)
- [Radon commands and grade definitions](https://radon.readthedocs.io/en/master/commandline.html)
