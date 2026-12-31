//! The affine RHS convention is -sum(-offset or 0). Integer prefixes stay
//! exact. A nonzero real switches the group to compensated summation.

use super::{Affine, AlgebraError, Number, Row};

#[derive(Default)]
struct Offset {
    integer: i128,
    real: Option<f64>,
    correction: f64,
}

impl Offset {
    fn push(&mut self, value: Number, compensate_integers: bool) -> Result<(), AlgebraError> {
        if let Number::Integer(n) = value {
            if self.real.is_none() {
                self.integer = self.integer.checked_add(n).ok_or(AlgebraError::Overflow)?;
                return Ok(());
            }
            let n = i32::try_from(n).map_err(|_| AlgebraError::Overflow)?;
            if !compensate_integers {
                self.real = self.real.map(|total| total - f64::from(n));
                return Ok(());
            }
        }
        let x = -value.real();
        if x == 0.0 {
            return Ok(());
        }
        if let Some(total) = self.real {
            self.add(total, x);
        } else {
            let prefix = i32::try_from(self.integer).map_err(|_| AlgebraError::Overflow)?;
            self.real = Some(x - f64::from(prefix));
        }
        Ok(())
    }

    /// Neumaier correction retains small contributions after cancellation.
    fn add(&mut self, total: f64, x: f64) {
        let next = total + x;
        self.correction += if total.abs() >= x.abs() {
            (total - next) + x
        } else {
            (x - next) + total
        };
        self.real = Some(next);
    }

    fn finish(self) -> Number {
        match self.real {
            None => Number::Integer(self.integer),
            Some(total) if self.correction != 0.0 && self.correction.is_finite() => {
                Number::Real(-(total + self.correction))
            }
            Some(total) => Number::Real(-total),
        }
    }
}

/// Inverse substitutions use ordinary sum, where a floating zero also
/// changes the result type. Preserve the active interpreter's integer policy.
pub(crate) fn sum_products(
    weights: &[(usize, Number)],
    data: &[Option<Number>],
    compensate: bool,
) -> Result<Number, AlgebraError> {
    let mut sum = Offset::default();
    for &(column, weight) in weights {
        let value = data
            .get(column)
            .copied()
            .flatten()
            .ok_or(AlgebraError::Index)?;
        let product = weight.multiply(value)?;
        if matches!(product, Number::Real(x) if x == 0.0) && sum.real.is_none() {
            let prefix = i32::try_from(sum.integer).map_err(|_| AlgebraError::Overflow)?;
            sum.real = Some(-f64::from(prefix));
        }
        sum.push(product, compensate)?;
    }
    // This accumulator negates the sum for affine right-hand sides.
    // Ordinary sum starts at positive zero, including after cancellation.
    Ok(match sum.finish() {
        Number::Real(0.0) => Number::Real(0.0),
        result => result,
    })
}

impl Affine {
    fn compensated_row(
        &self,
        positions: impl Iterator<Item = usize>,
        compensate_integers: bool,
    ) -> Result<Row, AlgebraError> {
        let mut terms = self.group_buffer(positions.size_hint().0)?;
        let mut offset = Offset::default();
        for position in positions {
            offset.push(
                self.append_terms(position, &mut terms)?,
                compensate_integers,
            )?;
        }
        Ok(Row {
            terms,
            offset: offset.finish(),
        })
    }

    fn wide_row(
        &self,
        positions: impl Iterator<Item = usize>,
        compensate: bool,
    ) -> Result<Row, AlgebraError> {
        let mut terms = self.group_buffer(positions.size_hint().0)?;
        let offsets = positions
            .map(|i| self.append_terms(i, &mut terms))
            .collect::<Result<_, _>>()?;
        let offset = crate::evaluation::offset_sum(offsets, compensate)?;
        Ok(Row { terms, offset })
    }

    /// Keep ordinary reductions compact. Replay from the original batch
    /// when an offset needs compensation or an exact integer prefix.
    pub fn reduce_rows(
        &self,
        groups: Option<&[Vec<usize>]>,
        compensate: bool,
    ) -> Result<Self, AlgebraError> {
        let Some(groups) = groups else {
            return self.sum_promoted(None, compensate);
        };
        match self.sum(groups) {
            Err(AlgebraError::Overflow) => self.sum_promoted(Some(groups), compensate),
            result => result,
        }
    }

    pub fn reduce_axis(
        &self,
        shape: &[usize],
        axis: usize,
        compensate: bool,
    ) -> Result<Self, AlgebraError> {
        match self.sum_axis(shape, axis) {
            Err(AlgebraError::Overflow) => self.sum_axis_promoted(shape, axis, compensate),
            result => result,
        }
    }

    /// Retry a checked sum with arbitrary-precision integer prefixes.
    pub fn sum_promoted(
        &self,
        groups: Option<&[Vec<usize>]>,
        compensate: bool,
    ) -> Result<Self, AlgebraError> {
        match self.compensated(groups, compensate) {
            Err(AlgebraError::Overflow) => match groups {
                Some(rows) => self.derived(
                    rows.iter()
                        .map(|row| self.wide_row(row.iter().copied(), compensate)),
                ),
                None => self.derived(std::iter::once(self.wide_row(0..self.len(), compensate))),
            },
            result => result,
        }
    }

    /// Use the original Cartesian order for both narrow and wide accumulation.
    pub fn sum_axis_promoted(
        &self,
        shape: &[usize],
        axis: usize,
        compensate: bool,
    ) -> Result<Self, AlgebraError> {
        match self.compensated_axis(shape, axis, compensate) {
            Err(AlgebraError::Overflow) => {
                let (width, stride) = self.axis_shape(shape, axis)?;
                let count = self.len().checked_div(width).unwrap_or(0);
                self.derived(
                    (0..count)
                        .map(|i| self.wide_row(Self::axis_positions(i, width, stride), compensate)),
                )
            }
            result => result,
        }
    }

    /// A total requires no explicit vector of input positions.
    pub fn compensated(
        &self,
        groups: Option<&[Vec<usize>]>,
        compensate_integers: bool,
    ) -> Result<Self, AlgebraError> {
        match groups {
            Some(rows) => self.derived(
                rows.iter()
                    .map(|row| self.compensated_row(row.iter().copied(), compensate_integers)),
            ),
            None => self.derived(std::iter::once(
                self.compensated_row(0..self.len(), compensate_integers),
            )),
        }
    }

    /// Capture terms and offsets in a single axis traversal.
    pub fn compensated_axis(
        &self,
        shape: &[usize],
        axis: usize,
        compensate_integers: bool,
    ) -> Result<Self, AlgebraError> {
        let (width, stride) = self.axis_shape(shape, axis)?;
        let count = self.len().checked_div(width).unwrap_or(0);
        self.derived((0..count).map(|group| {
            self.compensated_row(
                Self::axis_positions(group, width, stride),
                compensate_integers,
            )
        }))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use Number::{Integer, Real};

    #[test]
    fn cancellation_and_mixed_offsets_keep_their_number_kinds() {
        let batch = Affine::constants(vec![
            Real(1e16),
            Integer(2),
            Real(1.),
            Real(-0.),
            Real(-1e16),
            Real(0.),
        ]);
        let reduced = batch.compensated_axis(&[3, 2], 0, true).unwrap();
        assert_eq!(reduced.value(0).unwrap().offset, Real(1.));
        assert_eq!(reduced.value(1).unwrap().offset, Integer(2));
        assert_eq!(
            batch
                .compensated(None, true)
                .unwrap()
                .value(0)
                .unwrap()
                .offset,
            Real(3.)
        );
        let groups = batch
            .compensated(Some(&[vec![0, 4], vec![2, 2, 1], vec![]]), true)
            .unwrap();
        assert!(groups.value(0).unwrap().offset.real().is_sign_negative());
        assert_eq!(groups.value(1).unwrap().offset, Real(4.));
        assert_eq!(groups.value(2).unwrap().offset, Integer(0));
    }

    #[test]
    fn mixed_integer_policy_changes_the_compensation() {
        let batch = Affine::constants(vec![Real(1e16), Integer(1), Real(-1e16)]);
        for (mode, expected) in [(false, 0.), (true, 1.)] {
            let sum = batch.compensated(None, mode).unwrap();
            assert_eq!(sum.value(0).unwrap().offset, Real(expected));
        }
    }

    #[test]
    fn wide_mixed_integers_request_exact_replay() {
        let batch = Affine::constants(vec![Real(1.), Integer(1 << 90)]);
        assert_eq!(
            batch.compensated(None, true).unwrap_err(),
            AlgebraError::Overflow
        );
        assert_eq!(
            batch.compensated(Some(&[vec![1, 0]]), true).unwrap_err(),
            AlgebraError::Overflow
        );
        assert_eq!(
            batch.compensated(Some(&[vec![2]]), true).unwrap_err(),
            AlgebraError::Index
        );
    }
}
