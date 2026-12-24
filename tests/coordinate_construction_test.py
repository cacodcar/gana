"""Mixed products and solution identity across registration and edits."""

import json

import pytest

from gana import I, Prg, V
from gana.block.result_identity import _coordinate_hash
from gana.indexing.staging import CartesianMap


def test_variable_axis_captures_one_object_without_expanding_its_members():
    p = Prg()
    p.hour = I(size=24)
    p.rate = V(p.hour)
    incoming = V(p.rate, p.hour)
    assert isinstance(incoming.map, CartesianMap)
    assert incoming.map.compact
    p.cost = incoming
    assert len(p.cost) == len(p.hour)
    assert all(
        key[0] is p.rate and key[1] is hour
        for key, hour in zip(p.cost.map, p.hour, strict=True)
    )


def test_shared_labels_and_sparse_keys_keep_the_version_two_fingerprint():
    p = Prg()
    p.site = I("north", "east")
    p.h = I(size=1401)
    p.x = V(p.h)
    p.y = V(p.site, p.h, p.x)
    p.z = V(p.site, p.h[:7])
    p.z |= V(p.north, p.h[10:])
    # Captured before batching, including the interleaved column ranges.
    first = "e0bd5af8570517271fba813434e563b4ee48e3c54d2c733e981c4693fdb2b101"
    edited = "465cb9db31c2f1429b8a1901c9a292ea20a200a456f04b90d54fc35bc3a4333f"
    assert _coordinate_hash(p) == "sha256:" + first
    p.h[5].name = '日, ]\n"'
    assert _coordinate_hash(p) == "sha256:" + edited


def test_sparse_key_chunks_reproduce_json_for_out_of_order_views():
    p = Prg()
    p.h = I(size=120)
    p.x = V(p.h)
    table = p.x._symbol_storage.owner.positions.handle.take([118, 1, 23, 0])
    expected = "".join("\n" + json.dumps(table.key(n)) for n in range(1, 4))
    assert table.key_bytes(1, 4) == expected.encode()
    assert table.key_bytes(3, 3) == b""
    with pytest.raises(IndexError):
        table.key_bytes(1, 5)
    with pytest.raises(IndexError):
        table.key_bytes(2, 1)


def test_named_constraint_rows_keep_distinct_column_maps():
    p = Prg()
    p.day = I("first", "second")
    p.hour = I("am", "pm")
    p.change = V(p.day, p.hour)
    p.drawdown = V(p.day)
    p.floor = p.change + p.drawdown >= 0
    rows = p.floor.matrix
    expected = [
        {0: -1, 4: -1},
        {1: -1, 4: -1},
        {2: -1, 5: -1},
        {3: -1, 5: -1},
    ]
    assert list(rows.values()) == expected
    for row, values in zip(p.floor.function, expected, strict=True):
        assert rows[row] == values


def test_literal_bound_on_grown_variable_index_preserves_each_column():
    p = Prg()
    p.site = I("north", "south")
    p.hour = I(size=3)
    p.rate = V(p.hour)
    p.use = V(p.north, p.hour, p.rate)
    p.use |= V(p.south, p.hour[:1], p.rate)
    p.guard = p.use <= 3
    assert p.B == [3, 3, 3, 3]
    assert p.A_sparse.indices.tolist() == [3, 4, 5, 6]
    assert p.A_sparse.data.tolist() == [1, 1, 1, 1]
    assert all(key[-1] is p.rate for key in p.use.map)
