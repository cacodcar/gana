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

## Energia

The light and dark logos in `docs/_static/` come from
[Energia](https://github.com/TAMUparametric/energiapy/tree/c01c9796c07acb56581d1b9960b6f641c332c8b2).
See [Energia’s MIT license](ENERGIA-LICENSE.txt).
