//! Keep each lookup local to its operand on complete ordered products.
use super::{Affine, AlgebraError, Number, Row};
use crate::axes::{source_position, Step};

impl Affine {
    /// Shift within each axis, retaining owner identity and the original output order.
    /// A move outside any axis contributes no term, even at a site boundary.
    pub fn offset_window(&self, shape: &[usize], offsets: &[isize]) -> Result<Self, AlgebraError> {
        let chains: Vec<_> = offsets.iter().map(|&n| vec![n]).collect();
        self.offset_chains(shape, &chains)
    }

    /// Shift on each dimension independently, including intermediate padding.
    pub fn offset_chains(
        &self,
        shape: &[usize],
        offsets: &[Vec<isize>],
    ) -> Result<Self, AlgebraError> {
        let steps: Vec<_> = offsets
            .iter()
            .map(|chain| chain.iter().copied().map(Step::Padded).collect())
            .collect();
        self.shift_window(shape, &steps)
    }

    /// Shift each product digit independently in output-to-source order.
    pub fn shift_window(
        &self,
        shape: &[usize],
        offsets: &[Vec<Step>],
    ) -> Result<Self, AlgebraError> {
        if shape.len() != offsets.len() || shape.is_empty() {
            return Err(AlgebraError::Shape);
        }
        let mut strides = Vec::with_capacity(shape.len());
        let mut total = 1usize;
        for (&width, step) in shape.iter().zip(offsets).rev() {
            if !step.is_empty() && step.as_slice() != [Step::Padded(0)] {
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
                let Some(next) = source_position(digit, width, step) else {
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
        self.expand_axes(&[(identity, self.len())], axes)
    }

    /// Resolve complete ordered products by family, in source dimension order.
    pub fn expand_axes(
        &self,
        source: &[(usize, usize)],
        output: &[(usize, usize)],
    ) -> Result<Option<Self>, AlgebraError> {
        use crate::axes::match_axes;
        let roles =
            |axes: &[(usize, usize)]| axes.iter().map(|&(id, _)| (id, id)).collect::<Vec<_>>();
        let Some(slots) = match_axes(&roles(source), &roles(output))? else {
            return Ok(None);
        };
        let Some(slots) = slots.into_iter().collect::<Option<Vec<_>>>() else {
            return Ok(None);
        };
        let size = |dims: &[(usize, usize)]| {
            dims.iter().try_fold(1usize, |a, &(_, n)| {
                a.checked_mul(n).ok_or(AlgebraError::Overflow)
            })
        };
        if size(source)? != self.len() {
            return Err(AlgebraError::Shape);
        }
        let mut digits = Vec::new();
        for (&(_, width), slot) in source.iter().zip(slots) {
            if output[slot].1 != width {
                return Err(AlgebraError::Shape);
            }
            digits.push((width, size(&output[slot + 1..])?));
        }
        let positions = (0..size(output)?).map(|row| {
            digits
                .iter()
                .fold(0, |n, &(width, stride)| n * width + row / stride % width)
        });
        self.take(positions.collect()).map(Some)
    }
}
