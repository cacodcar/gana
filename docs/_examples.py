"""Format Gana Python and prepare the homepage examples without a solver."""

import hashlib
import json
from pathlib import Path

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


# The guide slug also identifies the example. Match the beginnings of the
# relevant statements so an inserted line cannot silently shift the emphasis.
FEATURES = [
    (
        "multiscale", "Multiscale",
        "Electricity prices change every two hours. The factory buys power every hour. Gana matches each purchase to the price in effect.",
        ("p.block =", "p.h =", "p.rate =", "p.bill ="),
    ),
    (
        "variables", "Mixed Integer",
        "Rent whole batteries and let the grid purchases and stored energy vary continuously.",
        ("p.packs =", "p.grid =", "p.soc =", "p.size ="),
    ),
    (
        "multiparametric", "Multiparametric",
        "Let hourly demand vary from 1 to 3 MW. Allow fractional batteries, then query the solution at 1.5 MW.",
        ("p.packs =", "p.load =", "+ p.grid", "s =", "point ="),
    ),
    (
        "symbolic-parameters", "Symbolic",
        "Leave the rental fee open when writing the bill. Set it to $150 per battery when you instantiate the program.",
        ("p.fee =", "+ p.fee", "q ="),
    ),
    (
        "reoptimization", "Mutable",
        "Change just the peak price to $100 per MWh. Build the bill with the updated rate and solve.",
        ("p.rate |=", "p.bill ="),
    ),
    (
        "reduction", "Reduced",
        "Eliminate redundant constraints before solving. Recover the original decisions from the smaller program.",
        ("q =", "q.opt", "values =", "p.n_constraints,"),
    ),
]

BEFORE_BILL = {
    "symbolic-parameters": "p.fee = P(sym=True)\n",
    "reoptimization": "p.rate |= P(p.peak, _=100)\n",
}

SOLVE = """p.opt()
p.bill.output()
p.obj(), round(p.packs.output(aslist=True)[0])"""

ENDINGS = {
    "multiscale": "p.block.show()\np.h.show()\np.flow.show()\n" + SOLVE,
    "variables": "p.size.show()\n" + SOLVE,
    "multiparametric": """p.flow.show()
s = p.solve()
point = s.at(1.5)
point.region.equations[p.packs[0]].show()
(round(point.objective, 2),
 round(point[p.packs[0]], 2))""",
    "symbolic-parameters": """p.bill.show()
q = p.instantiate(fee=150)
q.opt()
q.packs.output()
q.obj(), round(q.packs.output(aslist=True)[0])""",
    "reoptimization": "p.rate.show()\n" + SOLVE,
    "reduction": """p.flow.show()
q = p.crumple()
q.opt()
values = q.recover()
q.bill.output()
(q.obj(), round(q.packs.output(aslist=True)[0]),
 p.n_constraints, q.n_constraints)""",
    # Companion checks retain coverage of the linked guides.
    "display": "p.opt()\np.flow.show()",
    "plotting": "p.opt()\np.soc.bar()",
    "solver": """p.opt(using="highs")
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
{ENDINGS[view]}"""


def battery_views():
    """Highlight escaped Python while keeping text and newlines intact."""
    lexer = GanaLexer()
    formatter = HtmlFormatter(nowrap=True)
    for name, label, description, focus in FEATURES:
        source = model(name)
        for prefix in focus:
            if not any(line.lstrip().startswith(prefix) for line in source.splitlines()):
                raise ValueError(f"Missing {name} highlight: {prefix}")
        markup = highlight(source, lexer, formatter).splitlines()
        for i, line in enumerate(source.splitlines()):
            if line.lstrip().startswith(focus):
                markup[i] = f'<span class="battery-focus">{markup[i]}</span>'
        yield name, label, description, "\n".join(markup)


def battery_results():
    """Decline to publish an answer from an earlier version of its model."""
    path = Path(__file__).parent / "_generated/homepage-results.json"
    results = json.loads(path.read_text(encoding="utf-8"))
    for key, *_ in FEATURES:
        digest = hashlib.sha256(model(key).encode()).hexdigest()
        if results.get(key, {}).get("source") != digest:
            raise ValueError(f"Regenerate {key} with tools/homepage_assets.py")
    return results


# Cards use the numerical example's own result image and notebook destination.
STUDIES = [
    (
        "diet", "The Diet Problem",
        "Which combination of foods meets all four nutrient requirements at the lowest cost?",
        "Protein and vitamin A meet their minima exactly. Vitamins B and C exceed them.",
    ),
    (
        "machine", "Machine Scheduling",
        "Which machine limits production?",
        "Product X needs 50 minutes on machine A. Machine A runs out of time first.",
    ),
    (
        "batch", "Equipment Assignment",
        "What does requiring whole batches cost?",
        "Requiring whole batches changes the mix and reduces maximum profit from 525 to 524.",
    ),
    (
        "energy", "Design and Scheduling",
        "How much capacity should we install across three operating periods?",
        "The system stores 100 units in the first period and uses them in the second, when solar production stops.",
    ),
    (
        "facility", "Facility Location",
        "When does opening a second distribution center pay off?",
        "East stops shipping across town when demand in West rises from 1.5 to 2.5 units and West opens.",
    ),
    (
        "transport", "Transportation Under Uncertainty",
        "When does one plant need to help the other?",
        "The shipping rule changes at 350 units for customer one and 600 for customer two.",
    ),
]
