"""Named index registration keeps declaration order and shared identity."""

from copy import copy

import pytest

from gana import I, Prg, V, inf

from .objective_copy_test import roundtrip


class Label(str):
    """Count equality checks on ordinary string hashes."""

    hits = 0
    __hash__ = str.__hash__

    def __str__(self):
        return self

    def __eq__(self, other):
        Label.hits += 1
        return str.__eq__(self, other)


@pytest.mark.parametrize("size", [128, 256])
def test_member_registration_comparisons(size):
    p = Prg()
    labels = [Label(f"state{i}") for i in range(size)]
    Label.hits = 0
    p.states = I(*labels)
    assert Label.hits <= 4 * size
    assert p.names_indices == labels
    assert p.n_index_elements == size
    assert p.states[-1].n == size - 1


@pytest.mark.parametrize("size", [128, 256])
def test_axis_registration_comparisons(size):
    p = Prg()
    labels = [Label(f"axis{i}") for i in range(size)]
    Label.hits = 0
    for name in labels:
        setattr(p, name, I(size=1))
    assert Label.hits <= 4 * size
    assert p.names_index_sets == labels
    assert p.n_index_sets == size
    assert p.index_sets[-1].n == size - 1


def shared_model():
    p = Prg()
    p.a = I("north", "south", mutable=True)
    p.b = I("south", "east")
    p.a |= I("south", "west")
    return p


def test_shared_members_keep_order_and_positions():
    p = shared_model()
    with pytest.raises(ValueError, match="overwrite=True"):
        p.b = I("river")
    assert p.names_indices == ["north", "south", "east", "west"]
    assert p.names_index_sets == ["a", "b"]
    assert p.south is p.a[1] is p.b[0]
    assert p.south.pos == [1, 0]
    assert p.south.parent == [p.a, p.b]
    assert list(p.a) == [p.north, p.south, p.west]
    assert p.n_index_elements == 4
    assert p.n_index_sets == 2


@pytest.mark.parametrize("restore", ["deepcopy", "pickle", "crumple"])
def test_copied_program_registers_names_independently(restore):
    p = shared_model()
    p.x = V(p.a)
    p.cap = p.x <= 2
    p.cost = inf(p.x[0])
    q = p.crumple() if restore == "crumple" else roundtrip(p, restore)
    q.c = I("south", "lake")
    assert q.c[0] is q.south is not p.south
    assert q.south.pos == [1, 0, 0]
    assert q.names_indices == [*p.names_indices, "lake"]
    assert q.names_index_sets == [*p.names_index_sets, "c"]
    assert p.south.pos == [1, 0]
    assert "lake" not in p.names_indices
    assert "c" not in p.names_index_sets


def test_append_before_first_lookup_in_copied_names():
    names = shared_model().names_indices
    assert "lake" not in names
    other = copy(names)
    other.append("lake")
    assert other == [*names, "lake"]
    assert "north" in other
    assert "lake" in other
    assert "lake" not in names


def test_legacy_plain_lists_still_register():
    p = shared_model()
    p.names_indices = list(p.names_indices)
    p.names_index_sets = list(p.names_index_sets)
    p.c = I("south", "lake")
    assert p.south is p.c[0]
    assert p.names_indices[-1] == "lake"


@pytest.mark.parametrize("attr", ["names_indices", "names_index_sets"])
def test_name_membership_tracks_list_edits(attr):
    p = shared_model()
    names = getattr(p, attr)
    assert isinstance(names, list)
    original = names[0]
    assert original in names
    names[0] = "one"
    assert original not in names
    assert "one" in names
    names[:] = ["two", "two"]
    assert "two" in names
    assert "one" not in names
    del names[0]
    assert "two" in names
    names.remove("two")
    assert "two" not in names
    names.insert(0, "three")
    assert "three" in names
    assert names.pop() == "three"
    assert "three" not in names
    names.extend(["four", "five"])
    assert "four" in names
    names += ["six"]
    assert "six" in names
    names *= 0
    assert "six" not in names
    names.append("seven")
    assert "seven" in names
    other = copy(names)
    names.clear()
    assert "seven" not in names
    assert "seven" in other
    assert [] not in other


def test_extend_observes_names_appended_by_the_same_iterator():
    names = shared_model().names_indices
    assert "lake" not in names
    names.extend(s for s in ["lake", "lake", "east"] if s not in names)
    assert names.count("lake") == 1
    assert names.count("east") == 1


def test_interrupted_edit_keeps_partial_results():
    names = shared_model().names_indices

    def labels():
        yield "lake"
        raise ValueError("interrupted")

    assert "lake" not in names
    with pytest.raises(ValueError, match="interrupted"):
        names += labels()
    assert "lake" in names


def test_unhashable_strings_keep_list_membership():
    class Unhashable(str):
        __hash__ = None

    names = shared_model().names_indices
    assert Unhashable("north") in names
    assert Unhashable("river") not in names
    names.append(Unhashable("river"))
    assert "river" in names
    names.pop()
    assert "river" not in names
