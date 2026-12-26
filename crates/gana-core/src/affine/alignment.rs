//! Keep each lookup local to its operand on complete ordered products.
use super::{Affine, AlgebraError, Number, Row};

impl Affine {
    /// Shift within each axis, retaining owner identity and the original output order.
    /// A move outside any axis contributes no term, even at a site boundary.
    pub fn offset_window(&self, shape: &[usize], offsets: &[isize]) -> Result<Self, AlgebraError> {
        if shape.len() != offsets.len() || shape.is_empty() {
            return Err(AlgebraError::Shape);
        }
        let mut strides = Vec::with_capacity(shape.len());
        let mut total = 1usize;
        for (&width, &step) in shape.iter().zip(offsets).rev() {
            if step != 0 {
                strides.push((width, total, step));
            }
            total = total.checked_mul(width).ok_or(AlgebraError::Shape)?;
        }
        if total != self.len() {
            return Err(AlgebraError::Shape);
        }
        self.derived((0..total).map(|row| {
            let mut source = row;
            for &(width, stride, step) in &strides {
                let digit = row / stride % width;
                let Some(next) = digit.checked_add_signed(step).filter(|&j| j < width) else {
                    return Ok(Row {
                        terms: vec![],
                        offset: Number::Integer(0),
                    });
                };
                source = source - digit * stride + next * stride;
            }
            self.value(source)
        }))
    }

    /// Expand a complete ordered one-axis operand in a declared product.
    /// Each pair is an opaque axis identity and its captured extent.
    /// Unrelated domains retain their separate positional pairing rule.
    pub fn expand_axis(
        &self,
        identity: usize,
        axes: &[(usize, usize)],
    ) -> Result<Option<Self>, AlgebraError> {
        let mut matches = axes
            .iter()
            .enumerate()
            .filter(|(_, axis)| axis.0 == identity);
        let Some((slot, &(_, width))) = matches.next() else {
            return Ok(None);
        };
        if matches.next().is_some() || width != self.len() {
            return Err(AlgebraError::Shape);
        }
        let size = |dims: &[(usize, usize)]| {
            dims.iter().try_fold(1usize, |a, &(_, n)| {
                a.checked_mul(n).ok_or(AlgebraError::Overflow)
            })
        };
        let stride = size(&axes[slot + 1..])?;
        let rows = size(axes)?;
        self.take((0..rows).map(|row| row / stride % width).collect())
            .map(Some)
    }
}
