"""Check the weighted sum against independent coordinate and edit rules."""

from copy import deepcopy

import pytest

from gana import I, P, Prg, V, sigma, sup


def model(transpose=False):
    p = Prg()
    p.site = I(size=4)
    p.hour = I(size=3)
    dims = (p.hour, p.site) if transpose else (p.site, p.hour)
    p.cap = V(p.site)
    p.w = P(p.hour, _=[2, -3, 0])
    p.x, p.y, p.z = (V(*dims) for _ in range(3))
    weighted = p.w * (2 * p.x + 3 * p.y - p.z)
    p.total = sigma(weighted, p.hour)
    p.limit = p.total <= p.cap
    return p, weighted


@pytest.mark.parametrize("transpose", [False, True])
def test_projected_weight_uses_each_sites_own_columns(transpose):
    p, weighted = model(transpose)
    assert weighted._native_batch.is_weighted_pattern()
    p.w._[0] = 7
    expected = []
    for site in range(4):
        row = [0] * 40
        row[site] = -1
        for hour, weight in enumerate([2, -3, 0]):
            k = hour * 4 + site if transpose else site * 3 + hour
            for slot, coefficient in enumerate([2, 3, -1]):
                row[4 + slot * 12 + k] = coefficient * weight
        expected.append(row)
    assert p.A_sparse.toarray().tolist() == expected
    assert p.B == [0] * 4
    assert not any(v._symbol_storage.states for v in (p.x, p.y, p.z))
    assert "_legacy_cache" not in vars(weighted)
    assert len(p.total[1].A) == 9
    assert p.total[1].A[:3] == [4, 6, -2]
    fresh = sigma(p.w * (2 * p.x + 3 * p.y - p.z), p.hour)
    assert fresh[1].A[:3] == [14, 21, -7]


def total_at(p, i, first):
    """Declare an updated weighted total in either input axis order."""
    key = (
        (p.site[i], p.hour) if p.x.index[0] is p.site else (p.hour, p.site[i])
    )
    a = P(p.hour, _=[first, -6, 0])
    return sigma(a * p.x(*key) + p.w * (3 * p.y(*key) - p.z(*key)), p.hour)


@pytest.mark.parametrize("transpose", [False, True])
def test_edit_total_keeps_snapshots_without_replaying_inputs(transpose):
    p, weighted = model(transpose)
    before = p.A_sparse
    formula = p.total.latex()
    row = p.total[2]
    terms = row.A
    p.profit = sup(row)
    with pytest.raises(TypeError):
        terms[0] = 17
    prior = p.total
    p.total |= total_at(p, 2, 17)
    assert prior[2] is row and row.A is terms
    assert p.total[2].matrix[row.P[0]] == 17
    assert p.profit.C[0] == -4
    assert prior.latex() == formula
    assert (p.A_sparse != before).nnz == 0
    assert "_legacy_cache" not in vars(weighted)
    assert sup(p.total[2]).C[0] == -17


def test_edit_final_constraint_preserves_captured_compilation():
    p, weighted = model()
    original = p._compile_constraints()
    row = p.limit[1].function
    column = row.P[0]
    p.limit |= total_at(p, 1, 5) <= p.cap(p.site[1])
    assert "_legacy_cache" not in vars(weighted)
    assert p.A_sparse[1, column] == 5
    assert original.parts()[0][10] == 4
    assert p.total[1].A[0] == 4
    restored = deepcopy(p)
    assert restored.A_sparse[1, column] == 5
    assert restored.total[1].A[0] == 4


def test_real_offsets_and_repeated_columns_survive_grouped_edit():
    p = Prg()
    p.site, p.hour = I(size=2), I(size=3)
    p.x = V(p.site, p.hour)
    p.w = P(p.hour, _=[1e16, 1.0, -1e16])
    weighted = p.w * ((p.x + 1) - p.x)
    total = sigma(weighted, p.hour)
    p.bound = total <= 3
    assert p.B == [2, 2]
    assert p.A == [[0] * 6] * 2
    row = total[1]
    assert row.P == [3, 3, 4, 4, 5, 5]
    assert row.B == -1
    with pytest.raises(TypeError):
        row.A[2] = 8
    p.total = total
    x = p.x(p.site[1], p.hour)
    p.total |= sigma(P(p.hour, _=[1e16, 8.0, -1e16]) * x - p.w * x, p.hour) + 1
    row = p.total[1]
    assert row.matrix == {3: 0, 4: 7, 5: 0}
    assert p.B == [2, 2] and p.A == [[0] * 6] * 2


def test_whole_sum_edit_preserves_the_captured_weighted_objective():
    p, weighted = model()
    total = sigma(weighted)
    p.goal = sup(total)
    before = p.C
    with pytest.raises(TypeError):
        total[0].A[1] = 15
    p.total_all = total
    p.total_all |= total + 9 * p.y[0]
    total = p.total_all
    assert p.C == before
    assert total[0].matrix[16] == 15
    assert "_legacy_cache" not in vars(weighted)


def test_weighted_reduction_keeps_complete_ordered_axes_lazy():
    p = Prg()
    p.site, p.hour = I(size=500), I(size=24)
    p.cap = V(p.site)
    p.x, p.y, p.z = (V(p.site, p.hour) for _ in range(3))
    p.w = P(p.hour, _=list(range(1, 25)))
    axes = (p.site._.family, p.hour._.family)
    counts = [len(axis.cache) for axis in axes]
    p.limit = sigma(p.w * (2 * p.x + 3 * p.y - p.z), p.hour) <= p.cap
    assert p.A_sparse.shape == (500, 36500)
    assert [len(axis.cache) for axis in axes] == counts
