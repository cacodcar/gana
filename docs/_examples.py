"""Format Gana Python and prepare the homepage examples without a solver."""

from ipython_pygments_lexers import IPython3Lexer
from pygments import highlight
from pygments.formatters import HtmlFormatter
from pygments.lexers import PythonLexer


class _ObjectNames:
    """Give the modeling symbols the same emphasis in tutorials and on the homepage."""

    def __init__(self, **options):
        super().__init__(**options)
        self.add_filter(
            "highlight",
            names=["P", "V", "T", "I", "F", "C", "O", "Prg"],
            tokentype="Name.Class.Gana",
        )


class GanaLexer(_ObjectNames, PythonLexer):
    """Highlight the Python source in examples and unexecuted notebooks."""


class GanaNotebookLexer(_ObjectNames, IPython3Lexer):
    """Preserve IPython syntax when executed notebooks declare ipython3."""


# The tutorial name also identifies the view. Match line starts so edits to
# the model cannot silently shift the emphasis to a different statement.
FEATURES = [
    (
        "multiscale",
        "Multiscale indices",
        "Time scales",
        ("p.block", "p.h", "p.rate", "p.bill"),
    ),
    ("display", "Set notation", "Set notation", ("p.flow", "+ p.grid")),
    (
        "variables",
        "Mixed integers",
        "Integers",
        ("p.packs", "p.grid", "p.soc", "p.size"),
    ),
    (
        "multiparametric",
        "Multiparametric",
        "Demand",
        ("from", "p.packs", "p.load", "+ p.grid", "s =", "print"),
    ),
    (
        "symbolic-parameters",
        "Symbolic inputs",
        "Symbols",
        ("p.fee", "+ p.fee", "q =", "q.opt", "print"),
    ),
    ("reoptimization", "Mutable data", "Updates", ("p.rate |=",)),
    (
        "reduction",
        "Model reduction",
        "Reduction",
        ("q =", "q.opt", "print", "q.n_constraints"),
    ),
    ("plotting", "Visualization", "Plots", ("p.soc",)),
    ("solver", "Solvers & export", "Export", ("p.opt", "p.mps")),
]

BEFORE_BILL = {
    "symbolic-parameters": "p.fee = P(sym=True)\n",
    "reoptimization": "p.rate |= P(p.peak, _=100)\n",
}

SOLVE = """p.opt()
print(p.obj())"""
ENDINGS = {
    "display": SOLVE + "\np.flow.show()",
    "multiparametric": """s = p.solve()
print(s.at(1.5).objective)""",
    "symbolic-parameters": """q = p.instantiate(fee=150)
q.opt()
print(q.obj())""",
    "reduction": """q = p.crumple()
q.opt()
print(p.n_constraints,
      q.n_constraints, q.obj())""",
    "plotting": SOLVE + "\np.soc.bar()",
    "solver": """p.opt(using="highs")
print(p.obj())
p.mps("battery")""",
}


def model(view):
    """Build each complete, copyable program from the same formulation."""
    continuous = view == "multiparametric"
    packs = "V()\np.load = T(_=(1, 3))" if continuous else "V(itg=True)"
    demand = "p.load" if continuous else "2"
    fee = "p.fee" if view == "symbolic-parameters" else "150"
    return f"""from gana import (I, P, Prg, V,
                  {"T, " if continuous else ""}inf, sigma)

p = Prg("battery")
p.block = I("off", "peak")
p.h = I(size=4)
p.rate = P(p.block, _=[40, 160])
p.packs = {packs}
p.grid = V(p.h)
p.soc = V(p.h)
p.limit = p.grid <= 4
p.size = p.soc <= 2 * p.packs
p.flow = (p.soc == p.soc(p.h - 1)
          + p.grid - {demand})
{BEFORE_BILL.get(view, "")}p.bill = inf(sigma(p.rate * p.grid)
             + {fee} * p.packs)
{ENDINGS.get(view, SOLVE)}"""


def battery_views():
    """Highlight escaped Python while keeping text and newlines intact."""
    lexer = GanaLexer()
    formatter = HtmlFormatter(nowrap=True)
    for name, label, short, focus in FEATURES:
        source = model(name)
        markup = highlight(source, lexer, formatter).splitlines()
        for i, line in enumerate(source.splitlines()):
            if line.lstrip().startswith(focus):
                markup[i] = f'<span class="battery-focus">{markup[i]}</span>'
        yield name, label, short, "\n".join(markup)
