//! Keep the roundoff from products and additions until the whole affine
//! expression has been evaluated. Exact products and sums need no allocation.

use num_rational::BigRational;
use num_traits::ToPrimitive;

#[derive(Default)]
pub(crate) struct Sum {
    high: f64,
    lower: Vec<f64>,
}

/// FastTwoSum requires the larger operand first.
fn split(mut x: f64, mut y: f64) -> (f64, f64) {
    if x.abs() < y.abs() {
        std::mem::swap(&mut x, &mut y);
    }
    let high = x + y;
    (high, y - (high - x))
}

impl Sum {
    pub(crate) fn clear(&mut self) {
        self.high = 0.;
        self.lower.clear();
    }

    pub(crate) fn add(&mut self, mut x: f64) {
        let mut kept = 0;
        for i in 0..self.lower.len() {
            let (high, low) = split(x, self.lower[i]);
            if low != 0. {
                self.lower[kept] = low;
                kept += 1;
            }
            x = high;
        }
        self.lower.truncate(kept);
        let (high, low) = split(x, self.high);
        self.high = high;
        if low != 0. {
            self.lower.push(low);
        }
    }

    /// Return false when even the product residual may not fit in a double.
    /// The caller can then replay from the original operands.
    pub(crate) fn product(&mut self, a: f64, x: f64) -> bool {
        const SAFE_PRODUCT: f64 = 2. * f64::MIN_POSITIVE / f64::EPSILON;
        let high = a * x;
        // A fused operation recovers the residual of the rounded product.
        if !high.is_finite() {
            return false;
        }
        if a.abs() != 1. && x.abs() != 1. && a != 0. && x != 0. {
            if high.abs() < SAFE_PRODUCT {
                return false;
            }
            let low = a.mul_add(x, -high);
            if low != 0. {
                self.add(low);
            }
        }
        self.add(high);
        self.high.is_finite()
    }

    pub(crate) fn parts(&self) -> impl Iterator<Item = f64> + '_ {
        self.lower.iter().copied().chain(std::iter::once(self.high))
    }

    pub(crate) fn total(&self) -> f64 {
        let mut high = self.high;
        let mut terms = self.lower.iter().rev();
        while let Some(&x) = terms.next() {
            let (next, low) = split(high, x);
            high = next;
            if low != 0. {
                // At a halfway case a smaller term of the same sign breaks
                // the tie. Only move if two residuals span exactly one ulp.
                if terms
                    .next()
                    .is_some_and(|y| low.is_sign_positive() == y.is_sign_positive())
                {
                    let step = 2. * low;
                    if (high + step) - high == step {
                        return high + step;
                    }
                }
                break;
            }
        }
        high
    }
}

fn exact_affine(mut terms: impl Iterator<Item = (f64, f64)>, offset: f64) -> Option<f64> {
    let total = terms.try_fold(BigRational::from_float(offset)?, |sum, (a, x)| {
        Some(sum + BigRational::from_float(a)? * BigRational::from_float(x)?)
    })?;
    total.to_f64()
}

pub(crate) fn affine(terms: impl Iterator<Item = (f64, f64)> + Clone, offset: f64) -> f64 {
    let mut sum = Sum::default();
    sum.add(offset);
    for (a, x) in terms.clone() {
        if !sum.product(a, x) {
            return exact_affine(terms, offset).unwrap_or(f64::NAN);
        }
    }
    sum.total()
}
