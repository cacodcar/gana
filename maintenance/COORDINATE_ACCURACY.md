# Checking reordered decision limits

Models that compare a decision with a parameter declared on the same axes
in another order should be rebuilt and solved again. Check local results
even if the total objective looks right. For example, given two sites and
three hours, a limit stored in hour-major order as 1, 2, 3, 4, 5, 6 gives
site 0 the limits 1, 3, 5 and site 1 the limits 2, 4, 6. Pairing by position
would give site 0 a maximum of 6 instead of 9. Both totals are 21.

For models on an affected build, declare the parameter in decision order
and transpose the input data accordingly. For the example above, pass
1, 3, 5, 2, 4, 6 in site-major order. Changing the axis declarations alone
would change the meaning of the data.

## Coverage

Run `python -m pytest tests/contracts/equivalence_coordinates_test.py`
with the native extension built from the checkout.

| Guarantee | Independent evidence | Fault exposed |
| --- | --- | --- |
| Each column retains its own limit and sense | 80 combinations of shape, permutation and comparison or constructor form | Positional pairing of reordered axes |
| Recovered local optimum | First site's maximum of 9 | Swapped limits hidden by a global sum |
| Binary feasibility and cost | All 16 points, including the objective offset | Different feasible sets with equal optimum |
| Symbolic addition and subtraction | Explicit source column numbers in both matrix formats | Wrong variable paired with a decision |

The grid covers complete Cartesian domains. The binary reference minimizes
over any trailing binary auxiliaries and accepts only inequality rows in
less-than-or-equal form. It does not certify general continuous models.
