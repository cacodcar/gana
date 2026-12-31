//! Compare nonzero magnitudes within the matrix and objective separately.
//! The units of the right-hand side and the objective offset are independent.
use crate::{ExactRows, Formulation, Scalar};

/// Smallest magnitude and its position, then largest and its position.
/// Matrix positions identify original rows. Objective positions identify columns.
pub type Spread = (f64, usize, f64, usize);
pub type Scaling = (Option<Spread>, Option<Spread>);

fn wide_range(terms: impl Iterator<Item = (usize, f64)>) -> Option<Spread> {
    let (mut lo, mut hi) = (f64::INFINITY, 0.);
    let (mut first, mut last) = (0, 0);
    for (index, value) in terms {
        let size = value.abs();
        if size > 0. && size < lo {
            (lo, first) = (size, index);
        }
        if size > hi {
            (hi, last) = (size, index);
        }
    }
    // Nine orders of magnitude is an advisory threshold, not a condition number.
    (lo.is_finite() && hi >= lo * 1e9).then_some((lo, first, hi, last))
}

impl Formulation {
    /// Include declared rows even if the solver omits an implied bound.
    pub fn scaling(&self) -> Scaling {
        let a = self.matrix();
        let matrix = (0..a.rhs.len()).flat_map(|i| {
            (a.indptr.at(i)..a.indptr.at(i + 1)).map(move |k| (i, a.data.at(k).real()))
        });
        let costs = self.objective().0.iter().map(|&(j, c)| (j, c.real()));
        (wide_range(matrix), wide_range(costs))
    }
}

impl ExactRows {
    /// Inspect the solver magnitudes without replacing the original coefficients.
    pub fn scaling(&self, costs: &[(usize, Scalar)]) -> Scaling {
        let (data, _, ptr) = self.parts();
        let matrix = ptr.windows(2).enumerate().flat_map(|(i, pair)| {
            data[pair[0]..pair[1]]
                .iter()
                .map(move |a| (i, a.float().unwrap_or(f64::INFINITY)))
        });
        let costs = costs
            .iter()
            .map(|(j, c)| (*j, c.float().unwrap_or(f64::INFINITY)));
        (wide_range(matrix), wide_range(costs))
    }
}
