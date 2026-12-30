# Model accuracy before release

Run `bash .github/scripts/model-accuracy.sh` with pytest and a Gana wheel
installed in the active environment. The script runs outside the checkout.
It downloads four input files over HTTPS and verifies their SHA-256 digests
before parsing them. A missing or changed file fails the job. Inspect the
download log before diagnosing an optimization failure. The script writes
JUnit results under RUNNER_TEMP or in its new temporary directory.

| Source | Case | Expected objective | Independent check |
| --- | --- | ---: | --- |
| Linopy | Grid 100 × 100 | 247500 | Both inequalities bind in every cell |
| Linopy | Fractional knapsack 10000 | 6400 | Greedy optimum with exact rational ratios |
| Linopy | Dispatch 50 buses × 24 hours | 245610.54415092123 | Limits, cyclic storage, nodal balances and cost |
| OR-Library | cap41 | 1040444.375 | Binary openings, split demand, capacities and total cost |
| OR-Library | cap71 | 932615.750 | Same checks under different capacities |
| NETLIB | AFIRO | −464.75314286 | Original LP rows, bounds and cost |
| NETLIB | ADLITTLE | 225494.96316 | Original LP rows, bounds and cost |

The three [Linopy workloads](https://github.com/PyPSA/linopy/tree/1cb77425685bc58da35aa2bb0ff3ac10650f00a0/benchmarks/comparison)
use the smallest published sizes of the main comparison. They are generated.
The dispatch target comes from results/results.csv and several tools using
HiGHS agree on it. This is a numerical cross-check. It provides no independent
proof of optimality. See LINOPY-LICENSE.txt for the upstream license.

The [OR-Library specification](https://people.brunel.ac.uk/~mastjjb/jeb/orlib/capinfo.html)
and [optima](https://people.brunel.ac.uk/~mastjjb/jeb/orlib/files/capopt.txt)
use a transport charge for a customer's entire order. Charge that amount
times the supplied fraction. Compare costs within 0.00001.

The [NETLIB table](https://www.netlib.org/lp/data/readme) rounds objective
values. Allow a relative error of 1e-10 or absolute error of 1e-7.
HiGHS parses each MPS. Gana reconstructs the LP, compares the full matrix
and RHS exactly after splitting intervals, then solves via direct and MPS
transfer separately. The original intervals check each returned point.
A shared parser error remains possible.

Normal PR tests collect the offline Linopy cases and the generated binary
contract. The nightly job rotates the seed using the run ID. Reproduce it
with `GANA_EXAMPLES=100 python -m tests.contracts --hypothesis-seed=RUN_ID`
using the recorded dependency versions. Preserve minimized failures as
explicit examples. Release packaging requires all nine benchmark checks
on the Linux x64 Python 3.12 wheel alongside the existing platform tests.
