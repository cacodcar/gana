"""First-use reports retain labels, mathematical values and display objects."""

import pytest
from IPython.display import Math
from matplotlib import pyplot as plt
from pandas import DataFrame
from pandas.testing import assert_frame_equal

from gana import I, Prg, T, V, inf, plotting, sigma
from gana.block import program


@pytest.mark.parametrize("longname", [False, True])
def test_parametric_tables_keep_each_axis_aligned(longname):
    """Critical-region rows pair bounds while other rows follow constraints."""
    p = Prg()
    p.t = I("day", "night")
    p.x = V(p.t)
    p.z = T(p.t, _=[(1, 5), (-2, 3)])
    p.cap = 2 * p.x <= p.z + 4
    p.cost = inf(3 * sigma(p.x))

    columns = ["x(day)", "x(night)"] if longname else ["x[0]", "x[1]"]
    theta = ["z(day)", "z(night)"] if longname else ["z[0]", "z[1]"]
    bounds = [theta[0], theta[0], theta[1], theta[1]]
    rows = [c.longname if longname else c.name for c in p.cap._]
    assert_frame_equal(
        p.make_A_df(longname),
        DataFrame([[2.0, 0.0], [0.0, 2.0]], index=rows, columns=columns),
    )
    assert_frame_equal(
        p.make_B_df(longname), DataFrame({"RHS": [4.0, 4.0]}, index=rows)
    )
    assert_frame_equal(
        p.make_C_df(longname),
        DataFrame([[3.0, 3.0]], index=["Minimize"], columns=columns),
    )
    assert_frame_equal(
        p.make_F_df(longname),
        DataFrame([[1, 0], [0, 1]], index=rows, columns=theta),
    )
    assert_frame_equal(
        p.make_CrA_df(longname),
        DataFrame(
            [[1.0, 0.0], [-1.0, 0.0], [0.0, 1.0], [0.0, -1.0]],
            index=bounds,
            columns=theta,
        ),
    )
    assert_frame_equal(
        p.make_CrB_df(longname),
        DataFrame({"RHS": [5, -1, 3, 2]}, index=bounds),
    )


def test_notebook_display_uses_current_hook_and_ordered_members(monkeypatch):
    """A notebook can install a display hook after importing the model."""
    events = []
    monkeypatch.setattr("IPython.display.display", events.append)
    p = Prg()
    p.t = I("day", "night")
    p.x = V(p.t)
    p.double = 2 * p.x
    p.floor = p.x >= [2, 3]
    p.cost = inf(sigma(p.x))
    p.opt()
    p.double.show(descriptive=True)
    p.floor.show(descriptive=True)
    p.cost.output()
    assert all(isinstance(event, Math) for event in events)
    assert [event.data for event in events] == [
        *(rf"[{i}]\text{{   }}" + f.latex() for i, f in enumerate(p.double._)),
        *(c.latex() for c in p.floor._),
        p.cost.latex() + "=5.0",
    ]


def test_interactive_exports_resolve_to_the_rendering_classes():
    """Public plot exports work with completion, composition and rendering."""
    assert {"GPModel", "MPLP_Program", "DataFrame"} <= set(dir(program))
    assert set(plotting.__all__) <= set(dir(plotting))
    chart = plotting.line([2, 3])
    assert isinstance(chart, plotting.Plot)
    layout = plotting.grid([chart])
    assert isinstance(layout, plotting.Layout)
    with plotting.style_context():
        result = layout.render()
    plt.close(result.figure)
    assert isinstance(result, plotting.RenderedPlot)
    assert result.theme_version == plotting.THEME_VERSION
