<p align="center">
  <a href="https://gana.readthedocs.io/en/latest/">
    <picture>
      <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/cacodcar/gana/main/docs/_static/gana-logo-dark.png">
      <img src="https://raw.githubusercontent.com/cacodcar/gana/main/docs/_static/gana-logo-light.png" alt="Gana" width="300">
    </picture>
  </a>
</p>

<p align="center"><strong><a href="https://gana.readthedocs.io/en/latest/">Read the Gana documentation →</a></strong></p>

Gana is an algebraic modeling language for multiscale optimization under uncertainty. It supports linear, integer, multiparametric, and mixed mathematical programs.

Write numerical or symbolic programs in Python, display them in set notation with LaTeX, and update your model as the data change.

[![PyPI](https://img.shields.io/pypi/v/gana.svg)](https://pypi.org/project/gana)
[![Python Versions](https://img.shields.io/pypi/pyversions/gana.svg)](https://pypi.org/project/gana/)
[![Downloads](https://static.pepy.tech/personalized-badge/gana?period=total&units=international_system&left_color=grey&right_color=orange&left_text=Downloads)](https://pepy.tech/project/gana)
[![Documentation Status](https://readthedocs.org/projects/gana/badge/?version=latest)](https://gana.readthedocs.io/en/latest/)

[![Quality](https://github.com/cacodcar/gana/actions/workflows/python-package.yml/badge.svg)](https://github.com/cacodcar/gana/actions/workflows/python-package.yml)
[![Native backend](https://github.com/cacodcar/gana/actions/workflows/native.yml/badge.svg?branch=main)](https://github.com/cacodcar/gana/actions/workflows/native.yml)
[![Coverage](https://codecov.io/gh/cacodcar/gana/graph/badge.svg)](https://codecov.io/gh/cacodcar/gana)
[![Codacy](https://app.codacy.com/project/badge/Grade/cb9156e4af784f6385e3607ca574f801)](https://app.codacy.com/gh/cacodcar/gana/dashboard?utm_source=gh&utm_medium=referral&utm_content=&utm_campaign=Badge_grade)
[![License: MPL 2.0](https://img.shields.io/badge/license-MPL--2.0-blue)](https://mozilla.org/MPL/2.0/)
[![DOI](https://zenodo.org/badge/862119276.svg)](https://zenodo.org/badge/latestdoi/862119276)

## Install Gana

Use Python 3.12 or newer.

```sh
python -m pip install gana
```

## How many desks do we need?

Everyone needs a seat. Attendance changes daily, but we rent desks one week at a time.

```python
from gana import I, P, Prg, V
from gana import inf, sigma

p = Prg("office")
p.week = I(size=2)
p.day = I(size=10)

p.attendance = P(p.day, _=[
    8, 12, 9, 10, 7,  # Week 1
    6,  8, 9,  7, 5,  # Week 2
])
p.desks = V(p.week, itg=True)

p.seating = p.desks >= p.attendance
p.total = inf(sigma(p.desks))

p.opt()
print(p.desks.output(aslist=True))
```

Rent **12 desks in week 1** and **9 in week 2**. The busiest day sets the minimum for each week.

Gana handles the index mismatch natively. The single line `p.desks >= p.attendance` applies each weekly decision to five consecutive workdays.

[Installation guide](https://gana.readthedocs.io/en/latest/tutorials/installation.html) · [The Diet Problem](https://gana.readthedocs.io/en/latest/examples/diet.html) · [API reference](https://gana.readthedocs.io/en/latest/api.html) · [PyPI](https://pypi.org/project/gana/) · [Mozilla Public License 2.0](https://mozilla.org/MPL/2.0/)

## How to cite

If you use Gana in your research, please cite the version you used.
Select **Cite this repository** on [GitHub](https://github.com/cacodcar/gana)
and check that the citation includes your version. The software credits are in
[CITATION.cff](https://github.com/cacodcar/gana/blob/main/CITATION.cff).
