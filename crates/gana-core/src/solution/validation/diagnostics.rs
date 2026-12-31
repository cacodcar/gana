//! Measure the saved point against declared rows, including rows removed
//! from solver input. Measurements never change the import acceptance rules.
use super::*;

#[derive(Debug, Default, PartialEq)]
pub struct Peak {
    pub value: f64,
    pub index: Option<usize>,
}

impl Peak {
    fn observe(&mut self, index: usize, value: f64) {
        if value > self.value {
            self.value = value;
            self.index = Some(index);
        }
    }
}

#[derive(Debug, Default, PartialEq)]
pub struct Residuals {
    pub row: Peak,
    pub scaled_row: Peak,
    pub bound: Peak,
    pub integer: Peak,
    pub objective: BigRational,
    pub objective_error: f64,
}

fn wide_bound_error(item: &Scalar, lo: f64, hi: f64) -> Checked<f64> {
    let value = exact(item)?;
    let excess = if !Scalar::Real(lo).ordered(item) {
        exact(&Scalar::Real(lo))? - value
    } else if !item.ordered(&Scalar::Real(hi)) {
        value - exact(&Scalar::Real(hi))?
    } else {
        return Ok(0.);
    };
    excess.to_f64().ok_or(Violation::Nonfinite)
}

impl Residuals {
    fn column(&mut self, j: usize, flag: u8, item: &Scalar, lo: f64, hi: f64) -> Checked<()> {
        let x = real(item)?;
        let (lo, hi) = limits(flag, lo, hi);
        let distance = if x.abs() >= 2_f64.powi(53) {
            wide_bound_error(item, lo, hi)?
        } else {
            (lo - x).max(x - hi)
        };
        self.bound.observe(j, distance);
        if flag & 6 != 0 {
            self.integer.observe(j, (x - x.round()).abs());
        }
        Ok(())
    }

    fn row(&mut self, i: usize, residual: f64, equality: bool, norm: f64) -> Checked<()> {
        if !residual.is_finite() {
            return Err(Violation::Nonfinite);
        }
        let error = if equality { residual.abs() } else { residual };
        self.row.observe(i, error);
        // A constant row has no coefficient scale. Keep its absolute error.
        let scale = if norm == 0. { 1. } else { norm };
        self.scaled_row.observe(i, error / scale);
        Ok(())
    }

    fn finish(mut self, point: &Point, variable: BigRational, offset: &Scalar) -> Checked<Self> {
        self.objective = variable + exact(offset)?;
        // Subtract before rounding. A large integer objective and the
        // solver's nearest binary64 value may differ by whole units.
        self.objective_error = (&self.objective - exact(&point.reported)?)
            .to_f64()
            .ok_or(Violation::Objective)?
            .abs();
        Ok(self)
    }
}

impl Point {
    /// Return all peak violations in the original, zero-based coordinate system.
    pub fn diagnostics(&self, model: &Formulation) -> Checked<Residuals> {
        let (kinds, nn) = model.domains();
        let flags = crate::derived::domain_flags(kinds, nn);
        let mut report = self.measure_domains(&flags, model.effective_limits())?;
        self.required_columns(model)?;
        for (j, lo, hi) in model.edited_limits() {
            report.column(j, flags[j], self.value(j)?, lo, hi)?;
        }
        let mut work = Sum::default();
        let matrix = model.matrix();
        for (i, &sense) in model.declared_senses().iter().enumerate() {
            let range = matrix.indptr.at(i)..matrix.indptr.at(i + 1);
            let norm = range
                .clone()
                .map(|k| matrix.data.at(k).real().abs())
                .fold(0., f64::max);
            let terms = range.map(|k| (matrix.indices.at(k), matrix.data.at(k).into()));
            let residual = self.residual(terms, &matrix.rhs.at(i).into(), &mut work)?;
            report.row(i, residual, sense == b'=', norm)?;
        }
        let (cost, offset) = model.objective();
        let terms = cost.iter().map(|&(j, a)| (j, a.into()));
        report.finish(
            self,
            self.variable_cost(terms, &offset.into())?,
            &offset.into(),
        )
    }

    /// Keep arbitrary-precision rows exact up to the final measurement.
    pub fn diagnostics_exact(
        &self,
        matrix: &ExactRows,
        layout: &RowLayout,
        flags: &[u8],
        bounds: Bounds<'_>,
        goal: (Vec<(usize, Scalar)>, Scalar),
    ) -> Checked<Residuals> {
        check_layout(matrix, layout, flags)?;
        let mut report = self.measure_domains(flags, bounds)?;
        let (a, ids, ptr) = matrix.parts();
        for (i, b) in matrix.rhs().iter().enumerate() {
            let range = ptr[i]..ptr[i + 1];
            let mut norm: f64 = 0.;
            for k in range.clone() {
                norm = norm.max(real(&a[k])?.abs());
            }
            let terms = range.map(|k| (ids[k], a[k].clone()));
            let residual = (self.exact_sum(terms)? - exact(b)?)
                .to_f64()
                .ok_or(Violation::Nonfinite)?;
            report.row(
                i,
                residual,
                (layout.inequalities..layout.ordinary).contains(&i),
                norm,
            )?;
        }
        report.finish(self, self.exact_sum(goal.0.into_iter())?, &goal.1)
    }
    fn measure_domains(&self, flags: &[u8], bounds: Bounds<'_>) -> Checked<Residuals> {
        let mut report = Residuals::default();
        self.visit_domains(flags, bounds, |j, flag, value, lo, hi| {
            report.column(j, flag, value, lo, hi)
        })?;
        Ok(report)
    }
}
