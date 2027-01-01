# Gana homepage figures

Generate these files with Gana 2.3.0 in the development environment described in
`AGENTS.md`. Run from the repository root with the docs dependencies and CVXOPT
installed. Keep the output of the notebook check outside the checkout.

```sh
work=$(mktemp -d)
python tools/run_notebooks.py "$work/notebooks"
python tools/homepage_assets.py --notebooks "$work/notebooks"
python tests/check_homepage_assets.py --notebooks "$work/notebooks"
```

The transportation map and its PNG counterpart come from the solution in
[Transportation Under Uncertainty](https://gana.readthedocs.io/en/latest/examples/transport.html),
adapted from the PPOPT transportation example. The HTML stores the rendered
SVG and the geometry used to identify regions. The marked shipment is evaluated
in Python. No solver runs on the reader's machine.

The two plant capacities (350 and 600 units) and their sum (950) give
whole-unit corners in this example. The exporter checks each corner for
floating-point roundoff before using its exact coordinates for both adjacent
regions. A nonintegral corner beyond that small margin stops the export.
The original solution and the evaluated shipment keep their full precision.

## Case studies

The gallery re-renders the single figure in each verified notebook listed in
`STUDIES` in `docs/_examples.py`. A temporary IPython formatter exports the
figure with a transparent canvas, axes and hatch backgrounds. Source notebooks
and their saved outputs stay unchanged. Add one entry with its slug, title,
question and accessible description, then run the commands above.

The [Energia hydrogen figure](https://energiapy.readthedocs.io/en/latest/_static/plots/homepage/hydrogen_regions.svg)
is the SVG embedded in [Energia’s interactive export](https://github.com/TAMUparametric/energiapy/blob/e33f4cebaada39b495118811b773c3e5bfcca8f6/docs/_static/plots/homepage/hydrogen_regions.html)
with trailing spaces removed. It is included under
[Energia’s MIT license](ENERGIA-LICENSE.txt). Its
[case study](https://energiapy.readthedocs.io/en/latest/examples/case_studies/parametric_hydrogen.html)
uses Gana to plot the regions. Keep the local SVG and its license together.
