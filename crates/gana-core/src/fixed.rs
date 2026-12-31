//! Project mixed parameter domains and restore solver policies in declaration order.
use crate::AlgebraError;

pub struct FixedAxes {
    point: Vec<f64>,
    free: Vec<usize>,
}

impl FixedAxes {
    pub fn from_bounds(bounds: Vec<(crate::Scalar, crate::Scalar)>) -> Result<Self, AlgebraError> {
        let fixed = bounds
            .into_iter()
            .map(|(lo, hi)| lo.equivalent(&hi).then(|| lo.float()).transpose())
            .collect::<Result<Vec<_>, _>>()?;
        Ok(Self::new(&fixed))
    }

    /// An absent coordinate remains a free axis of the reduced problem.
    pub fn new(fixed: &[Option<f64>]) -> Self {
        let mut free = Vec::new();
        let mut point = Vec::with_capacity(fixed.len());
        for (i, value) in fixed.iter().enumerate() {
            if value.is_none() {
                free.push(i);
            }
            point.push(value.unwrap_or(0.));
        }
        Self { point, free }
    }

    pub fn point(&self) -> &[f64] {
        &self.point
    }
    pub fn columns(&self) -> &[usize] {
        &self.free
    }

    /// Reject a violated constant facet before calling the optimizer.
    pub fn retained(
        &self,
        domain: &[f64],
        rhs: &[f64],
        tol: f64,
    ) -> Result<Option<Vec<usize>>, AlgebraError> {
        let width = self.free.len();
        if width == 0 || width.checked_mul(rhs.len()) != Some(domain.len()) {
            return Err(AlgebraError::Shape);
        }
        let mut rows = Vec::new();
        for (i, row) in domain.chunks_exact(width).enumerate() {
            if row.iter().any(|&v| v != 0.) {
                rows.push(i);
            } else if rhs[i] < -tol {
                return Ok(None);
            }
        }
        Ok(Some(rows))
    }

    /// Select free axes without disturbing the original parameter order.
    pub fn project(&self, matrix: &[f64], rows: usize) -> Result<Vec<f64>, AlgebraError> {
        let width = self.point.len();
        if width == 0 || width.checked_mul(rows) != Some(matrix.len()) {
            return Err(AlgebraError::Shape);
        }
        Ok(matrix
            .chunks_exact(width)
            .flat_map(|row| self.free.iter().map(move |&j| row[j]))
            .collect())
    }

    /// Fold constants first, then keep the surviving facets and matching limits.
    pub fn restrict(
        &self,
        matrix: &[f64],
        rhs: &[f64],
        tol: f64,
    ) -> Result<Option<crate::AffineMap>, AlgebraError> {
        let domain = self.project(matrix, rhs.len())?;
        let Some(keep) = self.retained(&domain, rhs, tol)? else {
            return Ok(None);
        };
        let n = self.free.len();
        let mut out = crate::AffineMap {
            matrix: vec![],
            offset: vec![],
        };
        for i in keep {
            out.matrix.extend_from_slice(&domain[i * n..(i + 1) * n]);
            out.offset.push(rhs[i]);
        }
        Ok(Some(out))
    }

    /// Append all original domain facets, including fixed coordinates.
    pub fn restore_domain(
        &self,
        reduced: crate::AffineMap,
        original: crate::AffineMap,
    ) -> Result<crate::AffineMap, AlgebraError> {
        if self.point.len().checked_mul(original.offset.len()) != Some(original.matrix.len()) {
            return Err(AlgebraError::Shape);
        }
        let mut matrix = self.expand(&reduced.matrix, reduced.offset.len())?;
        matrix.extend(original.matrix);
        let mut offset = reduced.offset;
        offset.extend(original.offset);
        Ok(crate::AffineMap { matrix, offset })
    }

    /// Fixed columns have already been folded into the affine offset.
    pub fn expand(&self, matrix: &[f64], rows: usize) -> Result<Vec<f64>, AlgebraError> {
        let width = self.free.len();
        if width == 0 || width.checked_mul(rows) != Some(matrix.len()) {
            return Err(AlgebraError::Shape);
        }
        let mut result = vec![
            0.;
            rows.checked_mul(self.point.len())
                .ok_or(AlgebraError::Overflow)?
        ];
        for (i, row) in matrix.chunks_exact(width).enumerate() {
            for (&j, &v) in self.free.iter().zip(row) {
                result[i * self.point.len() + j] = v;
            }
        }
        Ok(result)
    }

    /// Singleton solutions use the opposite dual sign to PPOPT regions.
    pub fn dual(values: &[f64], active: &[usize]) -> Result<Vec<f64>, AlgebraError> {
        active
            .iter()
            .map(|&i| values.get(i).map(|v| -v).ok_or(AlgebraError::Index))
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn interleaved_fixed_coordinates_and_constant_facets() {
        let axes = FixedAxes::new(&[Some(4.), None, Some(-1.), None]);
        assert_eq!(axes.point(), [4., 0., -1., 0.]);
        assert_eq!(axes.columns(), [1, 3]);
        let domain = [1., -2., 0., 0., 0., 3.];
        assert_eq!(
            axes.retained(&domain, &[8., -1e-9, 1.], 1e-9).unwrap(),
            Some(vec![0, 2])
        );
        assert_eq!(
            axes.retained(&domain, &[8., -2e-9, 1.], 1e-9).unwrap(),
            None
        );
        assert_eq!(
            axes.expand(&[1., 2., 3., 4.], 2).unwrap(),
            [0., 1., 0., 2., 0., 3., 0., 4.]
        );
        assert!(axes.expand(&[1.], 2).is_err());
        assert!(axes.retained(&domain, &[1.], 1e-9).is_err());
        assert_eq!(FixedAxes::dual(&[1., -3.], &[1, 0]).unwrap(), [3., -1.]);
        assert!(FixedAxes::dual(&[], &[0]).is_err());
    }
}
