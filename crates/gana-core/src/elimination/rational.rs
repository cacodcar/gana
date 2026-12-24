//! Keep ordinary dyadics in two machine integers. When a checked operation
//! would overflow, evaluate that same operation on the original operands.
use crate::{
    certificate::{add, multiply},
    Number, Ratio, Scalar,
};
use num_rational::BigRational;
use num_traits::{Signed, ToPrimitive, Zero};

/// Normalize every result to the small variant whenever possible. Canonical
/// keys can then use structural equality regardless of earlier promotions.
#[derive(Clone, Debug, Eq, PartialEq, Ord, PartialOrd)]
pub(super) enum Q {
    Small(Ratio),
    Wide(Box<BigRational>),
}

fn divide(lhs: Ratio, (n, d): Ratio) -> Option<Ratio> {
    multiply(lhs, (if n < 0 { -d } else { d }, n.checked_abs()?))
}

impl Q {
    pub const ZERO: Q = Self::Small((0, 1));

    pub fn read(value: Number) -> Option<Self> {
        match value {
            Number::Integer(n) => Some(Self::Small((n, 1))),
            Number::Real(f) => Self::narrow(f),
        }
    }

    pub fn scalar(value: Scalar) -> Option<Self> {
        Some(match value {
            Scalar::Small(n) => Self::Small((n, 1)),
            Scalar::Integer(n) => Self::rational(BigRational::from_integer(n)),
            Scalar::Rational(q) if q.denom().is_zero() => return None,
            Scalar::Rational(q) => Self::rational(q.reduced()),
            Scalar::Real(x) | Scalar::Numpy(x) => Self::binary(x)?,
        })
    }

    fn rational(value: BigRational) -> Self {
        match (value.numer().to_i128(), value.denom().to_i128()) {
            (Some(n), Some(d)) => Self::Small((n, d)),
            _ => Self::Wide(Box::new(value)),
        }
    }

    pub fn small(&self) -> Option<Ratio> {
        if let Self::Small(ratio) = self {
            Some(*ratio)
        } else {
            None
        }
    }

    pub fn wide(&self) -> BigRational {
        match self {
            Self::Small((n, d)) => BigRational::new_raw((*n).into(), (*d).into()),
            Self::Wide(q) => q.as_ref().clone(),
        }
    }

    pub fn binary(f: f64) -> Option<Self> {
        Self::narrow(f).or_else(|| BigRational::from_float(f).map(Self::rational))
    }

    fn narrow(f: f64) -> Option<Self> {
        if f == 0. {
            return Some(Self::ZERO);
        }
        if !f.is_normal() {
            return None;
        }
        let bits = f.to_bits();
        let mantissa = (bits & ((1 << 52) - 1)) | (1 << 52);
        let shift = mantissa.trailing_zeros();
        let n = i128::from(mantissa >> shift);
        let exponent = ((bits >> 52) & 2047) as i32 - 1075 + shift as i32;
        if !(-126..127).contains(&exponent) {
            return None;
        }
        let top = n.checked_mul(1_i128 << exponent.max(0))?;
        Some(Self::Small((
            if f < 0. { -top } else { top },
            1_i128 << (-exponent).max(0),
        )))
    }

    pub fn neg(&self) -> Self {
        if let Self::Small((a, b)) = self {
            if let Some(n) = a.checked_neg() {
                return Self::Small((n, *b));
            }
        }
        Self::rational(-self.wide())
    }

    fn operation(
        &self,
        other: &Self,
        checked: fn(Ratio, Ratio) -> Option<Ratio>,
        promoted: impl FnOnce(BigRational, BigRational) -> BigRational,
    ) -> Self {
        if let (Self::Small(a), Self::Small(b)) = (self, other) {
            if let Some(q) = checked(*a, *b) {
                return Self::Small(q);
            }
        }
        Self::rational(promoted(self.wide(), other.wide()))
    }

    pub fn plus(&self, other: &Self) -> Self {
        self.operation(other, add, |a, b| a + b)
    }

    pub fn times(&self, other: &Self) -> Self {
        self.operation(other, multiply, |a, b| a * b)
    }

    pub fn over(&self, other: &Self) -> Option<Self> {
        (other != &Self::ZERO).then(|| self.operation(other, divide, |a, b| a / b))
    }

    pub fn at_most(&self, other: &Self) -> bool {
        !self.plus(&other.neg()).positive()
    }

    pub fn positive(&self) -> bool {
        match self {
            Self::Small((n, _)) => *n > 0,
            Self::Wide(v) => v.is_positive(),
        }
    }

    pub fn integral(&self) -> bool {
        match self {
            Self::Small((_, d)) => *d == 1,
            Self::Wide(v) => v.is_integer(),
        }
    }

    pub fn rounded(&self, upper: bool) -> Self {
        match self {
            Self::Small((n, d)) => {
                let floor = n.div_euclid(*d);
                Self::Small((floor + i128::from(!upper && *d != 1), 1))
            }
            Self::Wide(v) => Self::rational(if upper { v.floor() } else { v.ceil() }),
        }
    }

    /// An auxiliary solver may suggest a proof using rounded coefficients.
    /// The proof itself must use the exact values saved with the problem.
    pub fn approximate(&self) -> Option<f64> {
        match self {
            Self::Small((n, d))
                if d.unsigned_abs().is_power_of_two()
                    || (n.unsigned_abs() <= 1 << 53 && *d <= 1 << 53) =>
            {
                Some(*n as f64 / *d as f64)
            }
            Self::Small(_) => self.wide().to_f64(),
            Self::Wide(v) => v.to_f64().filter(|x| x.is_finite()),
        }
    }

    pub fn double(&self) -> Option<f64> {
        let x = self.approximate()?;
        (Self::binary(x)? == *self).then_some(x)
    }

    pub fn output(&self) -> Option<Number> {
        if self.integral() {
            let Self::Small((n, _)) = self else {
                return None;
            };
            return (n.unsigned_abs() <= 1 << 53).then_some(Number::Integer(*n));
        }
        self.double().map(Number::Real)
    }
}
