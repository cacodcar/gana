"""Share frozen coordinates only between families in the same solution."""

from copy import deepcopy

from gana import I, Prg, V, inf, sigma
from gana.block.solution import Solution


def _capture(p, values):
    p._load_values((values, sum(values)))
    p._birth_solution()
    return p.solution


def test_shared_labels_are_local_to_one_solution():
    """Later coordinate edits cannot rewrite historical labels."""
    p = Prg()
    p.i = I("dawn", "dusk")
    p.x = V(p.i)
    p.y = V(p.i)
    p.cost = inf(sigma(p.x) + sigma(p.y))
    old = _capture(p, [1, 2, 3, 4])
    left, right = old._pending["x"].labels, old._pending["y"].labels
    assert left[0] is right[0] and left[1] is right[1]
    expected = Solution()
    expected.update(list(p.variables))
    p.i[0].name = "morning"
    p.i[0]._ltx = "am"
    new = _capture(p, [4, 3, 2, 1])
    assert new._pending["x"].labels[0] is not left[0]
    assert old["x"] == expected["x"]
    assert deepcopy(old)["y"] == expected["y"]
    assert new["x"]["index"] != old["x"]["index"]
    assert new.asdict() == {"x": [4, 3], "y": [2, 1]}


def test_shared_labels_keep_local_token_order_and_distinct_axes():
    """The same local token can denote different axes in two families."""
    p = Prg()
    p.i = I("am", "pm")
    p.j = I("east", "west")
    p.x = V(p.i, p.j)
    p.y = V(p.j, p.i)
    p.cost = inf(sigma(p.x) + sigma(p.y))
    solution = _capture(p, list(range(8)))
    x = solution._pending["x"].labels
    y = solution._pending["y"].labels
    assert x[0] is y[1] and x[1] is y[0]
    assert x[0] is not x[1]
    expected = Solution()
    expected.update(list(p.variables))
    for name in ("x", "y"):
        assert solution[name] == expected[name]


def test_single_family_keeps_named_coordinates():
    """One family can freeze its labels without an identity lookup."""
    p = Prg()
    p.i = I("am", "pm")
    p.x = V(p.i)
    p.cost = inf(sigma(p.x))
    values = _capture(p, [3, 1])
    p.i[0].name = "morning"
    assert values["x"]["index"] == [{"am": {"i": 0}}, {"pm": {"i": 1}}]
