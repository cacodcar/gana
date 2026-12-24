"""Check explicit affine evaluation and solved reductions independently."""

import pytest

from gana import I, Prg, T, V, inf, sigma
from gana.sets.rows import sum_expression


@pytest.fixture(params=["ordinary", "compiled"])
def affine_rows(request):
    """A one-site total and its source must both represent 2*x + 3."""
    p = Prg()
    p.site, p.day = I(size=1), I(size=2)
    p.x = V(p.site, p.day)
    expression = 2 * p.x + 3
    if request.param == "compiled":
        return sum_expression(expression, p.site)
    return expression


def test_affine_offset(affine_rows):
    """Scalar, collection and negated values include the signed offset."""
    assert affine_rows[0].eval(4) == 11
    assert affine_rows.eval([[4], [5]]) == [11, 13]
    assert (-affine_rows).eval([[4], [5]]) == [-11, -13]


@pytest.mark.parametrize("terms", [[], [4, 6]])
def test_term_count(affine_rows, terms):
    """Reject missing and extra terms in either evaluation form."""
    with pytest.raises(ValueError, match="one value per variable term"):
        affine_rows[0].eval(*terms)
    with pytest.raises(ValueError, match="one value per variable term"):
        affine_rows.eval([[4], terms])


@pytest.mark.parametrize("rows", [[], [[4]], [[4], [5], [6]]])
def test_row_count(affine_rows, rows):
    """Collection evaluation must consume all rows of both arguments."""
    with pytest.raises(ValueError):
        affine_rows.eval(rows)


def test_repeated_terms():
    """A repeated column uses its single supplied value in each occurrence."""
    p = Prg()
    p.x = V()
    expression = 2 * p.x - p.x - 3
    assert expression[0].eval(4) == 1
    with pytest.raises(ValueError, match="one value per variable term"):
        expression[0].eval(4, 4)


def test_theta_requires_explicit_evaluation():
    """Decision values alone cannot evaluate a parametric expression."""
    p = Prg()
    p.x = V()
    p.t = T(_=(1, 4))
    expression = p.x + p.t
    with pytest.raises(ValueError, match="mp_values"):
        expression[0].eval(2)


def test_compact_sum_evaluation():
    """A compact variable sum has no constant to subtract."""
    p = Prg()
    p.i = I(size=3)
    p.x = V(p.i)
    total = sigma(p.x)
    assert total[0].eval(1, 2, 3) == 6
    assert total.eval([[1, 2, 3]]) == [6]


@pytest.mark.parametrize("size", [2, 3, 4])
def test_sum_solution_history(size, tmp_path, monkeypatch):
    """Direct and nested totals use the requested solve's variable values."""
    monkeypatch.chdir(tmp_path)
    p = Prg()
    p.i = I(size=size)
    p.x = V(p.i)
    total = sigma(p.x)
    negative, increment = -total, total + 1
    fixed = list(range(1, size + 1))
    p.minimum = inf(total)
    p.opt()
    p.fixed = p.x == fixed
    p.opt()

    assert p.n_solutions == 2
    expected = sum(fixed)
    assert total.solution(1) == [expected]
    assert total[0].solution(1) == expected
    assert negative.solution(1) == [-expected]
    assert increment.solution(1) == [expected + 1]
    assert total.solution() == [0]
    assert negative.solution() == [0]
    assert increment.solution() == [1]
    assert total[0].X == {0: 0, 1: expected}


def test_unsolved_sum():
    """A reduction may not silently substitute zero for an unsolved term."""
    p = Prg()
    p.i = I(size=3)
    p.x = V(p.i)
    total = sigma(p.x)
    with pytest.raises(KeyError):
        total.solution()
    for member in p.x:
        member.X[0] = None
    with pytest.raises(TypeError):
        total.solution()
