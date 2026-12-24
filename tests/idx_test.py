import pytest

from src.gana.block.program import Prg
from src.gana.sets.index import I


@pytest.fixture
def repeat_elem():
    """Element is repeated"""
    _p = Prg()
    _p.i0 = I("a", "b", mutable=True)
    # a is repeated
    _p.i1 = I("d", "a")
    # i0 is mutated
    _p.i0 |= I("d", "a", "c")
    return _p


def test_repeat_elem(repeat_elem):
    """Test that repeated elements in index sets are handled correctly."""
    assert repeat_elem.i0._ == [
        repeat_elem.a,
        repeat_elem.b,
        repeat_elem.d,
        repeat_elem.c,
    ]
    assert repeat_elem.i1._ == [repeat_elem.d, repeat_elem.a]
    assert repeat_elem.a.parent == [repeat_elem.i0, repeat_elem.i1]
    assert repeat_elem.b.parent == [repeat_elem.i0]
    assert repeat_elem.d.parent == [repeat_elem.i1, repeat_elem.i0]


@pytest.fixture
def solarsys():
    _p = Prg()
    _p.giants = I("jupiter", "saturn", "uranus", "neptune")
    _p.rocky = I("mercury", "venus", "earth", "mars")
    _p.gasgiants = I("jupiter", "saturn")
    _p.minor = I("ceres", "pluto", "makemake", "eris")
    _p.asteroid = I("ceres")
    _p.former = I("pluto")
    _p.voyager = I("saturn", "neptune", "uranus", "titan", "earth", "jupiter")
    _p.icegiants = _p.giants - _p.gasgiants
    _p.hasheart = _p.minor & _p.former
    _p.planets = _p.gasgiants | _p.icegiants | _p.rocky
    _p.dense = _p.voyager ^ _p.giants
    _p.i = I("a", "b", "c")
    _p.j = I("p")
    _p.k = I(size=2)
    return _p


def test_idx_operations(solarsys):
    """Derive parent links, positions and IDs from ordered lists."""
    p = solarsys
    expected = {
        "giants": "jupiter saturn uranus neptune",
        "rocky": "mercury venus earth mars",
        "gasgiants": "jupiter saturn",
        "minor": "ceres pluto makemake eris",
        "asteroid": "ceres",
        "former": "pluto",
        "voyager": "saturn neptune uranus titan earth jupiter",
        "icegiants": "uranus neptune",
        "hasheart": "pluto",
        "planets": "jupiter saturn uranus neptune mercury venus earth mars",
        "dense": "titan earth",
        "i": "a b c",
        "j": "p",
    }
    parents, positions = {}, {}
    for name, labels in expected.items():
        axis = getattr(p, name)
        assert list(axis._) == [getattr(p, key) for key in labels.split()]
        for pos, key in enumerate(labels.split()):
            parents.setdefault(key, []).append(axis)
            positions.setdefault(key, []).append(pos)

    assert p.index_sets == [getattr(p, name) for name in expected] + [p.k]
    assert p.indices == [getattr(p, key) for key in parents]
    for number, key in enumerate(parents):
        member = getattr(p, key)
        assert member.n == number
        assert member.parent == parents[key]
        assert member.pos == positions[key]
