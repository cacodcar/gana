"""Check the columns and versioned fingerprints of successive exports."""

from dataclasses import replace
from weakref import ref

import pytest

from gana import I, P, Prg, V, sigma, sup
from gana.backends.native import export
from gana.block import solution_file
from gana.storage.symbols import SymbolStorage


def dispatch(size=4):
    """Both terms contribute to a single decision at each site."""
    p = Prg()
    p.site, p.h = I(size=size), I(size=1)
    p.x = V(p.site, p.h)
    p.idle = V()
    p.limit = sigma(3 * p.x - p.x, p.h) <= 12
    p.goal = sup(sigma(p.x))
    return p


def checked(p, snapshot):
    """Compare the current solve path to the detached Python encoding."""
    result = p._solution_fingerprint(snapshot)
    assert result == solution_file.fingerprint_snapshot(
        replace(snapshot, compiled=None)
    )
    return result


def test_exposed_members_do_not_expand_template_reads(monkeypatch):
    """A sparse scalar override should leave the rest of its span lazy."""
    p = Prg()
    p.i, p.j = I(size=4097), I("extra")
    p.x = V(p.i[:100], mutable=True)
    p.free = V(p.i[100], nn=False)
    p.tail = V(p.i[101:])
    p.y = V(itg=True)
    p.end = V(p.j, bnr=True)
    with pytest.raises(TypeError):
        p.x[0].nn = False
    with pytest.raises(TypeError):
        p.end[0].bnr = False
    calls = []
    template = SymbolStorage.template

    def lookup(owner, position):
        calls.append(position)
        return template(owner, position)

    monkeypatch.setattr(SymbolStorage, "template", lookup)
    kinds, flags = export._domains(p.variables)
    assert kinds == ["C"] * 4097 + ["I", "B"]
    assert flags.count(False) == 1 and not flags[100]
    assert (
        len(p.x._symbol_storage.states) + len(p.end._symbol_storage.states)
        == 2
    )
    assert len(calls) <= len(p.variables.spans)


@pytest.mark.parametrize("solver", [False, True])
def test_row_edits_share_header_and_column_map_only_within_block(
    monkeypatch, solver
):
    p = dispatch()
    headers = []
    header = solution_file._header

    def count(*args):
        headers.append(1)
        return header(*args)

    monkeypatch.setattr(solution_file, "_header", count)
    with p.reuse(solver=solver):
        before = p._native_export()
        original = p._solution_fingerprint(before)
        x = p.x(p.site[1], p.h)
        p.limit |= sigma(4 * x + (-1) * x, p.h) <= 12
        after = p._native_export()
        changed = p._solution_fingerprint(after)
        assert changed != original
        assert len(headers) == 1
        assert before.prefixes is after.prefixes
        assert after.objective is not before.objective
        assert p._solution_fingerprint(after) == changed
        assert p._solution_fingerprint(before) == original
    with p.reuse():
        fresh = p._native_export()
        assert p._solution_fingerprint(fresh) == changed
        assert len(headers) == 3
        assert fresh.prefixes is not after.prefixes


def test_detached_edits_cannot_change_future_columns_or_header():
    p = dispatch()
    with p.reuse():
        old = p._native_export()
        first = checked(p, old)
        for field, value in (
            ("objective", {1: 3}),
            ("constant", 5),
            ("kinds", list("CBCCC")),
            ("nonnegative", [False] * 5),
        ):
            altered = replace(old, **{field: value})
            assert checked(p, altered) != first
            assert checked(p, old) == first
        old.kinds[1] = "I"
        old.nonnegative[1] = False
        old.objective[2] = -7
        assert checked(p, old) != first
        restored = p._native_export()
        assert restored.objective[2] == -1
        assert restored.kinds[1] == "C" and restored.nonnegative[1]
        assert checked(p, restored) == first


def test_objective_list_and_constant_edits_reject_stale_solution(tmp_path):
    p = dispatch()
    path = tmp_path / "first.json"
    with p.reuse(solver=True):
        p.opt()
        p.export_solution(path)
        assert p.obj() == 24
        first = p.formulation
        with pytest.raises(TypeError):
            p.goal.constant = -5
        p.goal = sup(sigma(p.x) + 5)
        p.opt()
        assert p.obj() == 29
        with pytest.raises(TypeError):
            p.goal.C[0] = -2
        p.goal = sup(sigma(P(p.site, _=[2, 1, 1, 1]) * p.x) + 5)
        p.opt()
        assert p.obj() == 35
        p.goal = sup(sigma(P(p.site, _=[3, 1, 1, 1]) * p.x) + 5)
        x = p.x(p.site[0], p.h)
        p.limit |= sigma(4 * x + (-1) * x, p.h) <= 12
        p.opt()
        assert p.obj() == 35 and p.formulation is first
        with pytest.raises(ValueError, match="fingerprint"):
            p.import_solution(path)
        assert p.obj(n_sol=0) == 24
        current = checked(p, p._native_export())
    assert checked(p, p._native_export()) == current


def test_column_selection_domains_and_row_layout_rechecked():
    p = dispatch()
    with p.reuse():
        before = p._native_export()
        first = checked(p, before)
        assert before.prefixes == b"VVVV\0"
        p.goal = sup(sigma(p.x) - p.idle)
        extra = p._native_export()
        assert extra.prefixes == b"VVVVV" and checked(p, extra) != first
        p.goal = sup(sigma(p.x))
        assert checked(p, p._native_export()) == first
        with pytest.raises(TypeError):
            p.x[1].itg = True

        def changed_domain(**flags):
            alternative = Prg()
            (
                alternative.a,
                alternative.b,
                alternative.c,
                alternative.d,
                alternative.idle,
            ) = V(), V(**flags), V(), V(), V()
            for label in ("a", "b", "c", "d"):
                x = getattr(alternative, label)
                setattr(alternative, "cap_" + label, 3 * x - x <= 12)
            alternative.goal = sup(
                alternative.a + alternative.b + alternative.c + alternative.d
            )
            return alternative

        modified = changed_domain(itg=True)
        integer = modified._native_export()
        assert list(integer.selected) == [0, 2, 3, 1]
        second = checked(modified, integer)
        assert second != first
        modified = changed_domain(bnr=True)
        binary = modified._native_export()
        assert binary.prefixes == b"VXVV\0"
        assert checked(modified, binary) not in (first, second)
        assert p._native_export().kinds == ["C"] * 5
        assert checked(p, p._native_export()) == first
        p.extra = p.idle <= 1
        expanded = p._native_export()
        assert expanded.prefixes == b"VVVVV"
        assert checked(p, expanded) != first


def test_cached_header_does_not_retain_export():
    p = dispatch()
    with p.reuse():
        snapshot = p._native_export()
        prior = ref(snapshot)
        checked(p, snapshot)
        del snapshot
        assert prior() is None


def test_detached_labels_are_resolved_at_first_read():
    """A custom snapshot cannot populate the original column selection."""
    p = dispatch()
    with p.reuse():
        altered = p._native_export()
        altered.objective[4] = 3
        altered.kinds[2] = "B"
        assert altered.prefixes == b"VVXVV"
        checked(p, altered)
        fresh = p._native_export()
        assert fresh.prefixes == b"VVVV\0"
        original = checked(p, fresh)
        changed = replace(fresh, indices=[4] * len(fresh.indices))
        assert changed.prefixes == b"VVVVV"
        assert checked(p, changed) != original
        assert checked(p, p._native_export()) == original
