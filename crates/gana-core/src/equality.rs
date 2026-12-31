//! Reconstruct a policy when decision equalities determine every coordinate.
//! Presolve can remove rows, so retain the original rows for substitution
//! and use the solver's scaled basis only for the primal and dual solves.

use crate::AffineMap;
use nalgebra::{linalg::SVD, DMatrix};

type Matrix = DMatrix<f64>;

/// Row-major A x = b + F theta, with inequalities in all unmarked rows.
pub struct EqualitySystem {
    pub a: Vec<f64>,
    pub b: Vec<f64>,
    pub f: Vec<f64>,
    pub equalities: Vec<usize>,
}

/// Candidate affine maps and the complete closed domain of a unique policy.
/// A solver must supply a checked witness for a nonempty feasibility problem.
pub struct EqualityRegion {
    pub primal: AffineMap,
    pub dual: AffineMap,
    pub domain: AffineMap,
    pub feasibility: AffineMap,
    axes: usize,
}

impl EqualitySystem {
    fn valid(&self, width: usize, axes: usize) -> bool {
        self.b.len().checked_mul(width) == Some(self.a.len())
            && self.b.len().checked_mul(axes) == Some(self.f.len())
            && self.equalities.iter().all(|&i| i < self.b.len())
    }

    fn has_basis(&self, width: usize, axes: usize) -> bool {
        width != 0 && axes != 0 && self.equalities.len() >= width && self.valid(width, axes)
    }

    fn basis(&self, width: usize) -> Matrix {
        Matrix::from_fn(self.equalities.len(), width, |i, j| {
            self.a[self.equalities[i] * width + j]
        })
    }

    fn target(&self, i: usize, j: usize, axes: usize) -> f64 {
        if j == axes {
            self.b[i]
        } else {
            self.f[i * axes + j]
        }
    }

    fn solve(
        &self,
        width: usize,
        axes: usize,
        cost: &AffineMap,
    ) -> Option<(Matrix, Matrix, Matrix)> {
        let basis = self.basis(width);
        if !full_rank(basis.clone()) {
            return None;
        }
        let targets = Matrix::from_fn(width, axes + 1, |i, j| {
            self.target(self.equalities[i], j, axes)
        });
        let prices = Matrix::from_fn(width, axes + 1, |i, j| {
            if j == axes {
                -cost.offset[i]
            } else {
                -cost.matrix[i * axes + j]
            }
        });
        let lu = basis.clone().lu();
        let mut primal = lu.solve(&targets)?;
        let correction = lu.solve(&(targets - &basis * &primal))?;
        primal += &correction;
        let dual = basis.transpose().lu().solve(&prices)?;
        if !finite(&primal) || !finite(&dual) {
            return None;
        }
        Some((primal, correction, dual))
    }

    /// An equality that is not an identity restricts theta in both senses.
    /// Propagate the observed refinement independently for each equation.
    fn substitute(&self, primal: &Matrix, correction: &Matrix, domain: &mut AffineMap) {
        let width = primal.nrows();
        let axes = primal.ncols() - 1;
        let mut equality = vec![false; self.b.len()];
        for &i in &self.equalities {
            equality[i] = true;
        }
        let mut extra = vec![];
        for (i, row) in self.a.chunks_exact(width).enumerate() {
            let mut residual = Vec::with_capacity(axes + 1);
            let mut restrict = false;
            for j in 0..=axes {
                let b = self.target(i, j, axes);
                let (value, error) = residual_bound(row, primal.column(j).iter().copied(), b);
                let change = row
                    .iter()
                    .zip(correction.column(j))
                    .map(|(a, x)| a.abs() * x.abs())
                    .sum::<f64>();
                restrict |= value.abs() > error + change;
                residual.push(value);
            }
            if !equality[i] {
                facet(domain, &residual, 1.);
            } else if restrict {
                extra.push(residual);
            }
        }
        for sign in [1., -1.] {
            for row in &extra {
                facet(domain, row, sign);
            }
        }
    }
}

fn facet(domain: &mut AffineMap, residual: &[f64], sign: f64) {
    let axes = residual.len() - 1;
    domain
        .matrix
        .extend(residual[..axes].iter().map(|v| sign * v));
    domain.offset.push(-sign * residual[axes]);
}

fn residual_bound(row: &[f64], x: impl Iterator<Item = f64> + Clone, b: f64) -> (f64, f64) {
    let terms = row.iter().copied().zip(x);
    let residual = crate::precision::affine(terms.clone(), -b);
    // Retain the conservative scale for uncertainty in the solved basis.
    let scale = terms.map(|(a, x)| a.abs() * x.abs()).sum::<f64>();
    (
        residual,
        f64::EPSILON * (row.len() + 1) as f64 * (scale + b.abs()),
    )
}

fn finite(matrix: &Matrix) -> bool {
    matrix.iter().all(|v| v.is_finite())
}

/// Match the singular-value tolerance of matrix_rank after removing units.
/// A failed decomposition is inconclusive and cannot authorize recovery.
fn full_rank(mut matrix: Matrix) -> bool {
    if !finite(&matrix) {
        return false;
    }
    let size = matrix.nrows().max(matrix.ncols());
    for mut row in matrix.row_iter_mut() {
        let scale = row.amax();
        if scale != 0. {
            row.apply(|x| *x /= scale);
        }
    }
    let Some(svd) =
        SVD::try_new_unordered(matrix, false, false, f64::EPSILON, size.saturating_mul(100))
    else {
        return false;
    };
    let tolerance = svd.singular_values.amax() * size as f64 * f64::EPSILON;
    svd.singular_values.iter().all(|&s| s > tolerance)
}

fn affine(matrix: &Matrix) -> AffineMap {
    let axes = matrix.ncols() - 1;
    let mut values = Vec::with_capacity(matrix.nrows() * axes);
    for row in matrix.row_iter() {
        values.extend(row.iter().take(axes).copied());
    }
    AffineMap {
        matrix: values,
        offset: matrix.column(axes).iter().copied().collect(),
    }
}

fn feasibility(domain: &AffineMap, axes: usize) -> Option<AffineMap> {
    let mut finite = AffineMap {
        matrix: vec![],
        offset: vec![],
    };
    for (row, &limit) in domain.matrix.chunks_exact(axes).zip(&domain.offset) {
        if limit == f64::INFINITY {
            continue;
        }
        if !limit.is_finite() || row.iter().any(|x| !x.is_finite()) {
            return None;
        }
        finite.matrix.extend(row);
        finite.offset.push(limit);
    }
    Some(finite)
}

impl EqualityRegion {
    /// Use the same rank criterion for the declared and preprocessed rows.
    /// A promoted inequality alone cannot establish uniqueness.
    pub fn recover(
        axes: usize,
        declared: &EqualitySystem,
        scaled: &EqualitySystem,
        cost: &AffineMap,
        mut domain: AffineMap,
    ) -> Option<Self> {
        let width = cost.offset.len();
        if !declared.has_basis(width, axes)
            || !scaled.valid(width, axes)
            || scaled.equalities.len() != width
            || width.checked_mul(axes) != Some(cost.matrix.len())
            || domain.offset.len().checked_mul(axes) != Some(domain.matrix.len())
        {
            return None;
        }
        if !full_rank(declared.basis(width)) {
            return None;
        }
        let (primal, correction, dual) = scaled.solve(width, axes, cost)?;
        declared.substitute(&primal, &correction, &mut domain);
        Some(Self {
            primal: affine(&primal),
            dual: affine(&dual),
            feasibility: feasibility(&domain, axes)?,
            domain,
            axes,
        })
    }

    /// Check the optimizer's witness even for singleton and lower-dimensional
    /// domains. A solver's own feasibility tolerance may be less restrictive.
    pub fn accepts(&self, point: &[f64]) -> bool {
        point.len() == self.axes
            && point.iter().all(|x| x.is_finite())
            && self
                .feasibility
                .matrix
                .chunks_exact(self.axes)
                .zip(&self.feasibility.offset)
                .all(|(row, &b)| {
                    let (residual, error) = residual_bound(row, point.iter().copied(), b);
                    residual <= error.min(1e-9)
                })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn map(matrix: &[f64], offset: &[f64]) -> AffineMap {
        AffineMap {
            matrix: matrix.to_vec(),
            offset: offset.to_vec(),
        }
    }

    #[test]
    fn recover_physical_and_scaled_dual_in_different_row_orders() {
        // x + y = t, x - y = u, 0 <= x <= 2. The solver scaled and
        // permuted both equations, then omitted the original bounds.
        let declared = EqualitySystem {
            a: vec![1., 1., 1., -1., 1., 0., -1., 0.],
            b: vec![0., 0., 2., 0.],
            f: vec![1., 0., 0., 1., 0., 0., 0., 0.],
            equalities: vec![0, 1],
        };
        let scaled = EqualitySystem {
            a: vec![2., 2., 0.5, -0.5],
            b: vec![0., 0.],
            f: vec![2., 0., 0., 0.5],
            equalities: vec![1, 0],
        };
        let region = EqualityRegion::recover(
            2,
            &declared,
            &scaled,
            &map(&[1., 0., 0., 0.], &[0., 3.]),
            map(&[0., -1., 1., 0.], &[2., f64::INFINITY]),
        )
        .unwrap();
        let point = &[1., 2.];
        assert!(region.accepts(point));
        assert_eq!(region.primal.evaluate(point).unwrap(), [1.5, -0.5]);
        assert_eq!(region.dual.evaluate(point).unwrap(), [2., -1.]);
        assert_eq!(region.domain.offset.len(), 4);
        assert_eq!(region.feasibility.offset.len(), 3);
        assert!(region.accepts(&[3., 1.]));
        assert!(!region.accepts(&[3., 1.0000000001]));
        assert!(!region.accepts(&[1., -2.]));
        assert!(!region.accepts(&[0.]));
        assert!(!region.accepts(&[0., f64::NAN]));
    }

    #[test]
    fn omitted_equation_restricts_both_sides_of_a_singleton() {
        let system = EqualitySystem {
            a: vec![1., 1.],
            b: vec![0., 3.],
            f: vec![1., 0.],
            equalities: vec![0, 1],
        };
        let mut solver = EqualitySystem {
            a: vec![1.],
            b: vec![0.],
            f: vec![1.],
            equalities: vec![0],
        };
        let recover = |scaled: &EqualitySystem| {
            EqualityRegion::recover(
                1,
                &system,
                scaled,
                &map(&[0.], &[2.]),
                map(&[1., -1.], &[5., 0.]),
            )
        };
        let region = recover(&solver).unwrap();
        assert!(region.accepts(&[3.]));
        assert!(!region.accepts(&[2.9]));
        assert!(!region.accepts(&[3.1]));
        solver.a[0] = 0.;
        assert!(recover(&solver).is_none());
        solver.equalities[0] = 1;
        assert!(recover(&solver).is_none());
    }

    #[test]
    fn rank_is_scaled_by_row_and_singular_value() {
        let rank = |small| {
            full_rank(Matrix::from_row_slice(
                3,
                2,
                &[1e-150, 0., 1e150, small * 1e150, 0., 0.],
            ))
        };
        assert!(rank(1e-8));
        assert!(!rank(1e-18));
        assert!(!rank(0.));
        assert!(!rank(f64::NAN));
    }
}
