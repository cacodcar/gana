//! Check original affine rows, including implied bounds omitted from solver input.
use crate::{derived::RowLayout, precision::Sum, ExactRows, Formulation, Scalar};
use num_rational::BigRational;
use num_traits::{ToPrimitive, Zero};

mod diagnostics;
pub use diagnostics::{Peak, Residuals};

const INTEGER_TOL: f64 = 1e-6;
const PRIMAL_TOL: f64 = 1e-7;
const OBJECTIVE_TOL: f64 = 1e-7;

#[derive(Debug, PartialEq)]
pub enum Violation {
    Shape,
    Missing(usize),
    Nonfinite,
    Integer(usize),
    Bound(usize),
    Row(usize),
    Objective,
}

type Checked<T> = Result<T, Violation>;
type Bounds<'a> = Option<(&'a [f64], &'a [f64])>;
pub struct Point {
    values: Vec<Option<Scalar>>,
    reported: Scalar,
}

fn real(v: &Scalar) -> Checked<f64> {
    v.float()
        .ok()
        .filter(|x| x.is_finite())
        .ok_or(Violation::Nonfinite)
}

fn exact(v: &Scalar) -> Checked<BigRational> {
    match v {
        Scalar::Real(a) | Scalar::Numpy(a) => {
            BigRational::from_float(*a).ok_or(Violation::Nonfinite)
        }
        _ => Ok(v.clone().rational()),
    }
}

impl Point {
    pub fn new(values: Vec<Option<Scalar>>, reported: Scalar) -> Checked<Self> {
        real(&reported).map_err(|_| Violation::Objective)?;
        Ok(Self { values, reported })
    }
    fn value(&self, j: usize) -> Checked<&Scalar> {
        self.values
            .get(j)
            .and_then(Option::as_ref)
            .ok_or(Violation::Missing(j))
    }
    fn visit_domains(
        &self,
        flags: &[u8],
        bounds: Bounds<'_>,
        mut visit: impl FnMut(usize, u8, &Scalar, f64, f64) -> Checked<()>,
    ) -> Checked<()> {
        let n = flags.len();
        if n != self.values.len() || bounds.is_some_and(|(a, b)| a.len() != n || b.len() != n) {
            return Err(Violation::Shape);
        }
        for (j, (&flag, item)) in flags.iter().zip(&self.values).enumerate() {
            if let Some(value) = item {
                let (lo, hi) = endpoints(bounds, j);
                visit(j, flag, value, lo, hi)?;
            }
        }
        Ok(())
    }

    fn exact_sum(&self, terms: impl Iterator<Item = (usize, Scalar)>) -> Checked<BigRational> {
        let mut total = BigRational::zero();
        for (j, a) in terms {
            if !a.equivalent(&Scalar::Small(0)) {
                total += exact(&a)? * exact(self.value(j)?)?;
            }
        }
        Ok(total)
    }

    /// A binary64 product outside the exact integer range needs the
    /// original factors. Only those rows repeat the sparse traversal.
    fn accumulate(
        &self,
        terms: impl Iterator<Item = (usize, Scalar)>,
        work: &mut Sum,
    ) -> Checked<bool> {
        for (j, a) in terms {
            let weight = real(&a)?;
            if weight == 0. {
                continue;
            }
            let value = real(self.value(j)?)?;
            let product = weight * value;
            if [weight, value, product]
                .iter()
                .any(|x| x.abs() >= 2_f64.powi(53))
            {
                return Ok(false);
            }
            if !work.product(weight, value) {
                return Ok(false);
            }
        }
        Ok(true)
    }

    fn residual(
        &self,
        terms: impl Iterator<Item = (usize, Scalar)> + Clone,
        b: &Scalar,
        work: &mut Sum,
    ) -> Checked<f64> {
        let rhs = real(b)?;
        work.clear();
        work.add(-rhs);
        if rhs.abs() >= 2_f64.powi(53) || !self.accumulate(terms.clone(), work)? {
            return (self.exact_sum(terms)? - exact(b)?)
                .to_f64()
                .ok_or(Violation::Nonfinite);
        }
        Ok(work.total())
    }

    fn row(
        &self,
        i: usize,
        terms: impl Iterator<Item = (usize, Scalar)> + Clone,
        b: &Scalar,
        equal: bool,
        work: &mut Sum,
    ) -> Checked<()> {
        let rhs = real(b)?;
        let tol = PRIMAL_TOL + 1e-12 * rhs.abs();
        let residual = self.residual(terms, b, work)?;
        let error = if equal { residual.abs() } else { residual };
        if !error.is_finite() || error > tol {
            return Err(Violation::Row(i));
        }
        Ok(())
    }

    fn objective(
        &self,
        terms: impl Iterator<Item = (usize, Scalar)> + Clone,
        offset: &Scalar,
    ) -> Checked<()> {
        self.compare_cost(self.variable_cost(terms, offset)?, offset)
    }

    fn variable_cost(
        &self,
        terms: impl Iterator<Item = (usize, Scalar)> + Clone,
        offset: &Scalar,
    ) -> Checked<BigRational> {
        let mut sum = Sum::default();
        let wide =
            real(offset)?.abs() >= 2_f64.powi(53) || !self.accumulate(terms.clone(), &mut sum)?;
        let variable = if wide {
            self.exact_sum(terms)?
        } else {
            sum.parts().try_fold(BigRational::zero(), |total, x| {
                exact(&Scalar::Real(x)).map(|v| total + v)
            })?
        };
        Ok(variable)
    }
    fn compare_cost(&self, variable: BigRational, offset: &Scalar) -> Checked<()> {
        // A large constant must not inflate the tolerance, nor can a large
        // variable part mask a discrepancy after cancellation with it.
        let scale = variable.to_f64().ok_or(Violation::Objective)?.abs();
        let expected = variable + exact(offset)?;
        let total = expected.to_f64().ok_or(Violation::Objective)?;
        let tol = OBJECTIVE_TOL + 1e-10 * scale.min(total.abs());
        let error = match self.reported {
            Scalar::Real(v) | Scalar::Numpy(v) => Some(total - v),
            _ => (expected - exact(&self.reported)?).to_f64(),
        }
        .ok_or(Violation::Objective)?;
        if error.is_finite() && tol.is_finite() && error.abs() <= tol {
            Ok(())
        } else {
            Err(Violation::Objective)
        }
    }

    fn required_columns(&self, model: &Formulation) -> Checked<()> {
        for &id in &model.session().columns().ids {
            self.value(id as usize)?;
        }
        Ok(())
    }

    pub fn validate(&self, model: &Formulation) -> Checked<()> {
        let (kinds, nn) = model.domains();
        let flags = crate::derived::domain_flags(kinds, nn);
        self.visit_domains(&flags, model.effective_limits(), domain)?;
        self.required_columns(model)?;
        for (i, lo, hi) in model.edited_limits() {
            domain(i, flags[i], self.value(i)?, lo, hi)?;
        }
        let matrix = model.matrix();
        let mut work = Sum::default();
        for (i, &sense) in model.declared_senses().iter().enumerate() {
            let terms = (matrix.indptr.at(i)..matrix.indptr.at(i + 1))
                .map(|k| (matrix.indices.at(k), matrix.data.at(k).into()));
            self.row(i, terms, &matrix.rhs.at(i).into(), sense == b'=', &mut work)?;
        }
        let (cost, offset) = model.objective();
        self.objective(cost.iter().map(|&(j, a)| (j, a.into())), &offset.into())
    }

    pub fn validate_exact(
        &self,
        matrix: &ExactRows,
        layout: &RowLayout,
        flags: &[u8],
        bounds: Bounds<'_>,
        goal: (Vec<(usize, Scalar)>, Scalar),
    ) -> Checked<()> {
        check_layout(matrix, layout, flags)?;
        self.visit_domains(flags, bounds, domain)?;
        let (a, ids, ptr) = matrix.parts();
        for &id in ids.iter().chain(goal.0.iter().map(|term| &term.0)) {
            self.value(id)?;
        }
        let mut work = Sum::default();
        for (i, b) in matrix.rhs().iter().enumerate() {
            let terms = (ptr[i]..ptr[i + 1]).map(|k| (ids[k], a[k].clone()));
            let equal = (layout.inequalities..layout.ordinary).contains(&i);
            self.row(i, terms, b, equal, &mut work)?;
        }
        self.objective(goal.0.into_iter(), &goal.1)
    }
}

fn check_layout(matrix: &ExactRows, layout: &RowLayout, flags: &[u8]) -> Checked<()> {
    if matrix.shape() != (layout.groups.last().map_or(0, |g| g.1), flags.len()) {
        return Err(Violation::Shape);
    }
    Ok(())
}

fn endpoints(bounds: Bounds<'_>, j: usize) -> (f64, f64) {
    bounds.map_or((f64::NEG_INFINITY, f64::INFINITY), |(l, h)| (l[j], h[j]))
}

fn limits(flag: u8, mut lo: f64, mut hi: f64) -> (f64, f64) {
    if flag & 5 != 0 {
        lo = lo.max(0.);
    }
    if flag & 4 != 0 {
        hi = hi.min(1.);
    }
    (lo, hi)
}

fn domain(j: usize, flag: u8, value: &Scalar, lo: f64, hi: f64) -> Checked<()> {
    let x = real(value)?;
    if flag & 6 != 0 && (x - x.round()).abs() > INTEGER_TOL {
        return Err(Violation::Integer(j));
    }
    let (lo, hi) = limits(flag, lo, hi);
    let lower = lo - PRIMAL_TOL;
    let upper = hi + PRIMAL_TOL;
    let valid = if x.abs() < 2_f64.powi(53) {
        lower <= x && x <= upper
    } else {
        Scalar::Real(lower).ordered(value) && value.ordered(&Scalar::Real(upper))
    };
    if !valid {
        return Err(Violation::Bound(j));
    }
    Ok(())
}
