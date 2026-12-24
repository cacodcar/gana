"""Local coefficient writes must preserve native and public snapshots."""

from copy import deepcopy

import pytest

from gana import I, P, Prg, V, sigma, sup
from tests.exact_inputs import staged


def program(transpose=False):
    """Use duplicate terms and nonzero offsets to detect incorrect updates."""
    p = Prg()
    p.site, p.hour = I(size=8), I(size=3)
    dims = (p.hour, p.site) if transpose else (p.site, p.hour)
    p.cap = V(p.site)
    p.w = P(p.hour, _=[2, -3, 0])
    p.x, p.y = V(*dims), V(*dims)
    p.total = sigma(p.w * (2 * p.x + 3 * p.y - p.x + 1), p.hour)
    p.limit = p.total <= p.cap
    return p


def update(p, position, *, first=4, second=6, third=-2, late=0, capacity=1):
    """Replace the selected site's weighted sum using its own hour labels."""
    site = p.site[position]
    keys = (site, p.hour) if p.x.index[0] is p.site else (p.hour, site)
    x, y = p.x(*keys), p.y(*keys)
    a = staged([first, -6, late], p.hour)
    b = staged([second, -9, 0], p.hour)
    c = staged([third, 3, 0], p.hour)
    p.limit |= sigma(a * x + b * y + c * x, p.hour) - 1 <= capacity * p.cap(
        site
    )


@pytest.mark.parametrize("transpose", [False, True])
def test_write_reuses_untouched_rows_and_invalidates_compilation(transpose):
    p = program(transpose)
    f = p.limit.function
    with p.reuse():
        before = p._compile_constraints()
        initial = before.dense()
        row = p.limit[3].function
        coefficients = row.A
        column = row.P[0]
        previous = row.matrix
        terms = f._native_batch
        counts = [len(v._symbol_storage.states) for v in (p.x, p.y, p.cap)]
        with pytest.raises(TypeError):
            coefficients[0] += 1
        update(p, 3, first=5)
        current = p._compile_constraints()
        assert current is not None and current is not before
        assert p._compile_constraints() is current
        assert current.rhs() == before.rhs() == [1] * 8
        assert previous[column] == 2 and p.limit[3].matrix[column] == 3
        assert row.A is coefficients and coefficients[0] == 4
        assert (
            list(p.limit.function._native_rows)
            == list(p.limit._native_rows)
            == [3]
        )
        assert [
            len(v._symbol_storage.states) for v in (p.x, p.y, p.cap)
        ] == counts
        assert "_legacy_cache" not in vars(p.total)
        assert terms.coefficients(3)[0] == 4
        assert before.dense() == initial
        initial[3][column] += 1
        assert p.A == initial
        assert p.total[3].A[0] == 4
        update(p, 3, first=5, capacity=2.5)
        update(p, 5, late=9)
        assert current.dense() == initial
        initial[3][3] = -2.5
        initial[5][p.limit[5].P[6]] = 9
        assert p.A_sparse.toarray().tolist() == initial
        assert set(p.limit.function._native_rows) <= {3, 5}
        assert "_legacy_cache" not in vars(p.limit)


def test_edited_rows_survive_replay_copy_and_structural_edit():
    p = program()
    row = p.limit[1]
    coefficients = row.A
    with pytest.raises(TypeError):
        coefficients[1] = 11
    update(p, 1, second=11, third=-7)
    row = p.limit[1]
    coefficients = row.A
    update(p, 4, first=0)
    row = p.limit[1]
    coefficients = row.A
    assert p._compile_constraints() is not None
    expected = p.A
    clone, alias = deepcopy((p, coefficients))
    assert clone.A == expected
    assert clone.limit[1].A is alias
    assert p.limit[1] is row and row.A is coefficients
    assert coefficients[:3] == [4, 11, -7]
    assert p.limit[4].A[0] == 0
    with pytest.raises(TypeError):
        coefficients[:2] = [7, 3]
    update(p, 1, first=7, second=3, third=-7)
    assert p.A[1][row.P[0]] == 0
    assert clone.A == expected
    assert p.total[1].A[:3] == [4, 6, -2]


def test_later_capture_and_aliased_selections_keep_their_contracts():
    p = program()
    f = p.limit.function
    row = p.limit[2]
    update(p, 2, first=9)
    f = p.limit.function
    row = p.limit[2]
    assert p._compile_constraints() is not None
    captured = f + 0
    doubled = 2 * p.limit
    selected = f(p.site[2])
    assert selected[0] is row.function
    update(p, 2, first=14)
    assert selected[0].A[0] == 14
    assert captured[2].A[0] == 9
    assert doubled[2].A[0] == 18
    assert p.A[2][row.P[0]] == 12
    assert p.total[2].A[0] == 4


def test_rejected_index_and_oversized_integer_keep_exact_results():
    p = program()
    row = p.limit[0]
    update(p, 0, first=7)
    row = p.limit[0]
    saved = p._compile_constraints()
    assert saved is not None
    with pytest.raises(TypeError):
        row.A[-11] = 99
    assert row.A[0] == 7
    update(p, 0, first=7, second=2**140)
    assert p.A[0][row.P[1]] == 2**140
    assert p.A[0][row.P[0]] == 5
    assert saved.dense()[0][row.P[1]] == 6


def test_products_capture_edited_values_before_a_second_write():
    p = program()
    f = p.limit.function
    terms = f[2].A
    update(p, 2, first=12)
    f = p.limit.function
    assert terms[0] == 4
    products = 2 * f, -f, f / 2
    assert [product[2].A[0] for product in products] == [24, -12, 6]
    update(p, 2, first=3)
    assert [product[2].A[0] for product in products] == [24, -12, 6]
    assert p.A[2][f[2].P[0]] == 1


def test_reoptimization_reads_new_row_and_preserves_prior_solution(
    tmp_path, monkeypatch
):
    monkeypatch.chdir(tmp_path)
    p = Prg()
    p.site, p.hour = I(size=4), I(size=2)
    p.x, p.y = V(p.site, p.hour), V(p.site, p.hour)
    p.w = P(p.hour, _=[1, 3])
    p.limit = sigma(p.w * (p.x + 2 * p.y), p.hour) <= 6
    p.goal = sup(sigma(p.x))
    with p.reuse(solver=True):
        p.opt()
        assert p.obj() == 24
        site = p.site[1]
        p.limit |= (
            sigma(
                P(p.hour, _=[2, 3]) * p.x(site, p.hour)
                + 2 * p.w * p.y(site, p.hour),
                p.hour,
            )
            <= 6
        )
        assert p._compile_constraints() is not None
        p.opt()
        assert p.obj() == 21
        assert p.obj(n_sol=0) == 24
        assert p.x[2].X == {0: 6, 1: 3}
