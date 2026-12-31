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

## Case studies

The gallery uses the single PNG result in each verified notebook listed in
`STUDIES` in `docs/_examples.py`. Add one entry with its slug, title, question
and accessible description, then run the commands above. No layout change
is needed.

The [Energia hydrogen figure](https://github.com/TAMUparametric/energiapy/blob/e33f4cebaada39b495118811b773c3e5bfcca8f6/docs/_static/frontpage/hydrogen_regions.svg)
is included under [Energia’s MIT license](ENERGIA-LICENSE.txt). Its
[case study](https://energiapy.readthedocs.io/en/latest/examples/case_studies/parametric_hydrogen.html)
uses Gana to plot the regions. Keep the local SVG and its license together.
