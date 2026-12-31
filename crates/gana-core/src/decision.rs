//! Validate a decision family before assigning any solver columns.

/// Constructor flags apply to every retained coordinate.
#[derive(Clone, Copy)]
pub struct DecisionDomain {
    pub nonnegative: bool,
    pub integer: bool,
    pub binary: bool,
}

/// A missing side contributes its intrinsic limit. A scalar broadcasts.
fn endpoint(values: &[f64], position: usize, default: f64) -> Result<f64, String> {
    let value = match values {
        [] => return Ok(default),
        [value] => *value,
        _ => values[position],
    };
    if value.is_finite() {
        Ok(value)
    } else {
        Err("Bounds must be finite".into())
    }
}

/// Validated named restrictions. A deferred side is present with no values
/// until binding. Disabled positions always refer to the original columns.
pub struct Restrictions {
    pub lower: bool,
    pub upper: bool,
    pub disabled: Vec<usize>,
    pub mask: Vec<u8>,
}

impl DecisionDomain {
    /// A supplied lower side replaces the default zero except for binary variables.
    pub fn declared(
        nonnegative: Option<bool>,
        integer: bool,
        binary: bool,
        has_lower: bool,
    ) -> Result<Self, &'static str> {
        let nonnegative = nonnegative.unwrap_or(binary || !has_lower);
        if binary && !nonnegative {
            return Err("Binary variables must be non-negative");
        }
        Ok(Self {
            nonnegative,
            integer: integer || binary,
            binary,
        })
    }

    pub fn kind(self) -> u8 {
        if self.binary {
            b'B'
        } else if self.integer {
            b'I'
        } else {
            b'C'
        }
    }

    /// Resolve switches once alongside the joint interval and lattice checks.
    pub fn restrictions(
        &self,
        size: usize,
        lower: Option<&[f64]>,
        upper: Option<&[f64]>,
        enabled: &[bool],
    ) -> Result<Restrictions, String> {
        let disabled = self.disabled(
            size,
            lower.unwrap_or_default(),
            upper.unwrap_or_default(),
            enabled,
        )?;
        let mut mask = Vec::new();
        if !disabled.is_empty() {
            mask.resize(size, 0);
            for &i in &disabled {
                mask[i] = 1;
            }
        }
        Ok(Restrictions {
            lower: size != 0 && lower.is_some(),
            upper: size != 0 && upper.is_some(),
            disabled,
            mask,
        })
    }

    /// Only numerical sides may be omitted.
    fn check_shape(
        &self,
        size: usize,
        lower: usize,
        upper: usize,
        flags: usize,
    ) -> Result<(), String> {
        if self.binary && !self.nonnegative {
            return Err("Binary decisions must be nonnegative".into());
        }
        let lengths = [0, 1, size];
        if !lengths.contains(&lower) || !lengths.contains(&upper) || ![1, size].contains(&flags) {
            return Err("Expected one value per decision coordinate".into());
        }
        Ok(())
    }

    /// Intersect the declared interval with the decision lattice and switch.
    fn check(&self, lo: f64, hi: f64, enabled: bool) -> Result<(), String> {
        if self.nonnegative && lo < 0.0 {
            return Err("A nonnegative decision cannot have a negative lower bound".into());
        }
        if self.nonnegative && hi < 0.0 {
            return Err("Negative upper bound conflicts with nonnegativity. Use nn=False for a free lower side".into());
        }
        let (lo, hi) = self.interval(lo, hi);
        if lo > hi {
            return Err("The bounds leave an empty decision domain".into());
        }
        if !enabled && (lo > 0.0 || hi < 0.0) {
            return Err("A disabled decision must admit zero".into());
        }
        Ok(())
    }

    /// An integer interval has no member between consecutive integers.
    fn interval(&self, lo: f64, hi: f64) -> (f64, f64) {
        let hi = if self.binary { hi.min(1.0) } else { hi };
        if self.integer || self.binary {
            (lo.ceil(), hi.floor())
        } else {
            (lo, hi)
        }
    }

    /// Return only positions needing zero equalities, in declaration order.
    pub fn disabled(
        &self,
        size: usize,
        lower: &[f64],
        upper: &[f64],
        enabled: &[bool],
    ) -> Result<Vec<usize>, String> {
        self.check_shape(size, lower.len(), upper.len(), enabled.len())?;
        let minimum = if self.nonnegative {
            0.0
        } else {
            f64::NEG_INFINITY
        };
        let mut disabled = Vec::new();
        for i in 0..size {
            let active = enabled[if enabled.len() == 1 { 0 } else { i }];
            let validate = || {
                let lo = endpoint(lower, i, minimum)?;
                let hi = endpoint(upper, i, f64::INFINITY)?;
                self.check(lo, hi, active)
            };
            validate().map_err(|message| format!("{message} at position {i}"))?;
            if !active {
                disabled.push(i);
            }
        }
        Ok(disabled)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const FREE: DecisionDomain = DecisionDomain {
        nonnegative: false,
        integer: false,
        binary: false,
    };

    #[test]
    fn switches_preserve_local_positions() {
        let flags = [false, true, false];
        assert_eq!(
            FREE.disabled(3, &[-2.0], &[0.0, -1.0, 4.0], &flags)
                .unwrap(),
            [0, 2]
        );
        assert!(FREE
            .disabled(3, &[], &[0.0, 4.0, -1.0], &flags)
            .unwrap_err()
            .contains("position 2"));
        assert!(FREE.disabled(1, &[0.1], &[], &[false]).is_err());
        assert_eq!(FREE.disabled(3, &[], &[], &[false]).unwrap(), [0, 1, 2]);
        assert!(FREE.disabled(0, &[], &[], &[]).unwrap().is_empty());
        assert!(FREE.disabled(3, &[], &[], &[false, true]).is_err());
        assert!(FREE.disabled(1, &[f64::NAN], &[], &[true]).is_err());
        assert!(FREE.disabled(2, &[], &[f64::INFINITY], &[true]).is_err());
    }

    #[test]
    fn intersect_intrinsic_and_supplied_bounds() {
        let integer = DecisionDomain {
            integer: true,
            ..FREE
        };
        let binary = DecisionDomain {
            binary: true,
            nonnegative: true,
            ..FREE
        };
        assert!(FREE.disabled(1, &[0.2], &[0.9], &[true]).is_ok());
        assert!(integer.disabled(1, &[-1.9], &[-1.2], &[true]).is_err());
        assert!(integer.disabled(1, &[-1.9], &[-1.0], &[true]).is_ok());
        assert!(binary.disabled(1, &[0.2], &[0.9], &[true]).is_err());
        assert!(binary.disabled(1, &[1.1], &[], &[true]).is_err());
        assert!(binary.disabled(1, &[0.2], &[1.0], &[true]).is_ok());
        assert!(binary.disabled(1, &[], &[-0.1], &[true]).is_err());
        assert!(binary.disabled(1, &[-0.1], &[], &[true]).is_err());
        assert!(DecisionDomain {
            binary: true,
            ..FREE
        }
        .disabled(1, &[], &[], &[true])
        .is_err());
    }
}
