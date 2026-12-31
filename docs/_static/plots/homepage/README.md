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
