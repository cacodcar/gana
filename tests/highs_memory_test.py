"""Lifetimes, exported column identity and version 1 fingerprints."""

import gc
import json
from hashlib import sha256
from weakref import ref

import pytest
from highspy import Highs, HighsStatus

from gana import Prg, V, inf
from gana.backends import highs
from gana.block.solution_file import formulation_fingerprint


@pytest.mark.parametrize("reduced", [False, True])
def test_export_released_before_highs_reads_mps(
    tmp_path, monkeypatch, reduced
):
    """Retain result identities without holding the sparse export."""
    monkeypatch.chdir(tmp_path)
    p = Prg("lifetime")
    p.x, p.flag, p.spare = V(itg=True), V(bnr=True), V(nn=False)
    p.cap = p.x + p.flag <= 4
    p.target = inf(-p.x - 2 * p.flag + 11)
    p = p.crumple() if reduced else p
    expected = p._solution_fingerprint(p._native_export())
    emitted = []
    write = p._write_native_mps
    read = Highs.readModel

    def capture(snapshot, stem):
        emitted.append(ref(snapshot))
        write(snapshot, stem)

    def verify(model, path):
        gc.collect()
        assert len(emitted) == 1 and emitted[0]() is None
        return read(model, path)

    def unexpected_copy(_model):
        pytest.fail("A nonempty solution must not copy the solver LP")

    monkeypatch.setattr(p, "_write_native_mps", capture)
    monkeypatch.setattr(Highs, "readModel", verify)
    monkeypatch.setattr(Highs, "getLp", unexpected_copy)
    p.opt(mps=True)
    assert p.obj() == 6 and p.X[0] == [3, 1, 0 if reduced else None]
    p.export_solution("solution.json")
    record = json.loads((tmp_path / "solution.json").read_text())
    assert record["formulation_fingerprint"] == expected
    assert set(record["values"]) == (
        {"V0", "X1", "V2"} if reduced else {"V0", "X1"}
    )
    assert len(emitted) == 1


@pytest.mark.parametrize("size", [0, 1, 4096, 4097, 8500])
def test_version_one_hash_is_stable_across_batches(size):
    """Independent reference for the original whole-list encoding."""
    columns = [(f"V{n}", "C", n % 2 == 1) for n in range(size)]
    encoded = (
        b"gana-deterministic-formulation-v1\n"
        + json.dumps(columns).encode()
        + b'\n["0x0.0p+0", []]'
    )
    expected = "sha256:" + sha256(encoded).hexdigest()
    assert formulation_fingerprint(iter(columns), {}, 0, []) == expected


def test_missing_solver_label_preserves_history(tmp_path, monkeypatch):
    """A failed name lookup cannot partially append a result."""
    monkeypatch.chdir(tmp_path)
    p = Prg()
    p.x = V()
    p.cost = inf(p.x)
    p.opt()
    initial = p.solution
    monkeypatch.setattr(
        Highs, "getColName", lambda _model, _n: (HighsStatus.kError, "")
    )
    with pytest.raises(ValueError, match="column 0"):
        p.opt(mps=True)
    assert p.solution is initial and p.n_solutions == 1
    assert p.n_formulations == 2


@pytest.mark.parametrize("native", [False, True])
def test_standalone_solver_builder(tmp_path, monkeypatch, native):
    """Downstream models can still export and manage a HiGHS instance."""
    monkeypatch.chdir(tmp_path)
    program = Prg("standalone")
    program.x = V()
    program.floor = program.x >= 2
    program.cost = inf(program.x + 3)
    snapshot = program._native_export() if native else None
    model = highs.build(program, snapshot)
    assert isinstance(model, Highs)
    assert model.getNumCol() == model.getNumRow() == 1
    assert highs.optimize(model) == ({"V0": 2}, 5, True)
    assert (tmp_path / "standalone.mps").exists()
    assert not program.n_solutions and not program.n_formulations
