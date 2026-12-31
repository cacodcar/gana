//! Compile exposed parameter rows through the same projection as packed input.
//! Preserve integer cancellation before conversion to solver doubles.
use crate::{
    collect_columns, sparse::CsrBuilder, Affine, AffineMap, AlgebraError, Formulation, Number,
    PackedNumbers, PriceMap, Projection, ProjectionError, Row, Scalar, Term,
};
use std::sync::Arc;

type Terms = Vec<(usize, Scalar)>;

/// One ordered row in the two independent declaration spaces.
pub struct DeclaredRow {
    pub decisions: Terms,
    pub rhs: Scalar,
    pub parameters: Terms,
    pub equal: bool,
}

fn packed(value: Scalar) -> Result<Number, AlgebraError> {
    match value {
        Scalar::Small(v) => Ok(Number::Integer(v)),
        Scalar::Integer(v) => i128::try_from(v)
            .map(Number::Integer)
            .map_err(|_| AlgebraError::Overflow),
        Scalar::Rational(_) => Err(AlgebraError::Overflow),
        Scalar::Real(v) | Scalar::Numpy(v) => Ok(Number::Real(v)),
    }
}

/// Request only the original equations required by this consumer.
pub enum RowSelection {
    All,
    Equalities,
    Parametric,
}

impl DeclaredRow {
    /// Resolve both column spaces without packing combined coefficients
    /// into i128. Only the theta terms and additive offset move to the RHS.
    pub fn from_expression(
        row: Row,
        axes: &crate::RelationAxes,
        equal: bool,
    ) -> Result<Self, AlgebraError> {
        use crate::ObjectiveSense::Maximize;
        let mut decisions = Vec::new();
        let mut parameters = Vec::new();
        for term in row.terms {
            let j = term.resolve_column(Some(&axes.columns))?;
            let value = Scalar::from(term.coefficient);
            if *axes.theta.get(term.owner).ok_or(AlgebraError::Index)? {
                parameters.push((j, value.orient(Maximize)));
            } else {
                decisions.push((j, value));
            }
        }
        Ok(Self {
            decisions,
            parameters,
            rhs: Scalar::from(row.offset).orient(Maximize),
            equal,
        })
    }

    pub fn capture(
        decisions: crate::derived::Axis<'_>,
        parameters: crate::derived::Axis<'_>,
        layout: &crate::derived::RowLayout,
        selection: RowSelection,
    ) -> Result<Vec<Self>, ProjectionError> {
        let height = layout.groups.last().map_or(0, |g| g.1);
        if decisions.len() != height || parameters.len() != height {
            return Err(ProjectionError::Shape);
        }
        let equalities = layout.inequalities..layout.ordinary;
        let ids = if matches!(selection, RowSelection::Equalities) {
            equalities.clone()
        } else {
            0..height
        };
        let mut rows = Vec::new();
        for i in ids {
            let terms = parameters.row(i).0;
            if matches!(selection, RowSelection::Parametric) && terms.is_empty() {
                continue;
            }
            let (a, b) = decisions.row(i);
            rows.push(Self {
                decisions: a,
                rhs: b,
                parameters: terms,
                equal: equalities.contains(&i),
            });
        }
        Ok(rows)
    }

    pub fn account(self) -> Result<crate::AccountRow, ProjectionError> {
        let convert = |a: Scalar| a.float().map_err(|_| ProjectionError::Wide);
        let (ids, values): (Vec<_>, Vec<_>) = self.decisions.into_iter().unzip();
        let weights = values.into_iter().map(convert).collect::<Result<_, _>>()?;
        let theta = self
            .parameters
            .into_iter()
            .map(|(_, v)| convert(v))
            .collect::<Result<_, _>>()?;
        Ok((ids, weights, convert(self.rhs)?, theta))
    }

    /// Import normalized A x <= b + F theta as A x - F theta - b.
    /// Both column spaces use their own registry ordinals.
    fn expression(self) -> Result<Row, AlgebraError> {
        let mut terms = Vec::with_capacity(self.decisions.len() + self.parameters.len());
        for (owner, input) in [self.decisions, self.parameters].into_iter().enumerate() {
            let sign = Number::Integer(if owner == 0 { 1 } else { -1 });
            for (column, value) in input {
                terms.push(Term {
                    owner,
                    member: column,
                    column,
                    coefficient: packed(value)?.multiply(sign)?,
                });
            }
        }
        Ok(Row {
            terms,
            offset: packed(self.rhs)?.multiply(Number::Integer(-1))?,
        })
    }

    pub fn batch(rows: Vec<Self>) -> Result<Affine, AlgebraError> {
        rows.into_iter()
            .map(Self::expression)
            .collect::<Result<Vec<_>, _>>()
            .map(Affine::new)
    }
}

fn grouped(terms: Terms, width: usize) -> Result<Vec<(usize, Number)>, ProjectionError> {
    collect_columns(terms)
        .map_err(|_| ProjectionError::Wide)?
        .into_iter()
        .map(|(j, v)| {
            if j >= width {
                return Err(ProjectionError::Shape);
            }
            Ok((
                j,
                Number::Real(v.float().map_err(|_| ProjectionError::Wide)?),
            ))
        })
        .collect()
}

impl Projection {
    /// Save the full box and every pure theta restriction in declaration order.
    /// A physical row remains a feasibility condition, even if a solver omitted it.
    pub fn policy_domain(
        domain: &[(f64, f64)],
        rows: Vec<DeclaredRow>,
    ) -> Result<AffineMap, ProjectionError> {
        let mut projection = Self::default();
        projection.box_domain(domain);
        for row in rows {
            if row.parameters.is_empty()
                || grouped(row.decisions, usize::MAX)?
                    .iter()
                    .any(|(_, v)| v.real() != 0.)
            {
                continue;
            }
            let mut coefficients = vec![0.; domain.len()];
            for (j, value) in grouped(row.parameters, domain.len())? {
                coefficients[j] = value.real();
            }
            projection.domain.extend(coefficients.iter().map(|a| -a));
            let rhs = row.rhs.float().map_err(|_| ProjectionError::Wide)?;
            projection.limits.push(rhs);
            if row.equal {
                projection.domain.extend(coefficients);
                projection.limits.push(-rhs);
            }
        }
        Ok(AffineMap {
            matrix: projection.domain,
            offset: projection.limits,
        })
    }

    /// Rebuild the paired sparse representation for an edited or wide row.
    /// The model has already normalized its objective for minimization.
    pub fn declared(
        rows: Vec<DeclaredRow>,
        nonnegative: &[u8],
        effective: Option<(Vec<f64>, Vec<f64>)>,
        costs: Vec<f64>,
        offset: f64,
        domain: &[(f64, f64)],
        prices: Option<&PriceMap>,
    ) -> Result<Self, ProjectionError> {
        let width = nonnegative.len();
        if costs.len() != width {
            return Err(ProjectionError::Shape);
        }
        let mut decisions = CsrBuilder::new(false);
        let mut parameters = CsrBuilder::new(false);
        let mut rhs = PackedNumbers::default();
        let mut senses = Vec::with_capacity(rows.len());
        for row in rows {
            decisions.append(grouped(row.decisions, width)?);
            parameters.append(grouped(row.parameters, domain.len())?);
            rhs.push(Number::Real(
                row.rhs.float().map_err(|_| ProjectionError::Wide)?,
            ));
            senses.push(if row.equal { b'=' } else { b'<' });
        }
        let rhs = Arc::new(rhs);
        let a = decisions.finish(width, rhs.clone());
        let f = parameters.finish(domain.len(), rhs);
        let objective = costs
            .into_iter()
            .enumerate()
            .map(|(j, c)| (j, Number::Real(c)))
            .collect();
        let revision = Formulation::from_export(
            Arc::new(a),
            (&vec![b'C'; width], nonnegative, &vec![1; width]),
            None,
            &senses,
            objective,
            Number::Real(offset),
            effective,
        )
        .map_err(|_| ProjectionError::Shape)?;
        revision.project(&f, domain, prices)
    }
}

/// Validate caller-supplied parameter points before any policy lookup.
pub fn finite_point(values: &[f64], dimension: usize) -> bool {
    values.len() == dimension && values.iter().all(|value| value.is_finite())
}

/// Exact public matrices for unpriced models before conversion by the solver.
#[derive(Default)]
pub struct PlainRows {
    pub a: Vec<Vec<Scalar>>,
    pub f: Vec<Vec<Scalar>>,
    pub b: Vec<Scalar>,
    pub equalities: Vec<usize>,
}

fn dense(terms: Terms, width: usize) -> Result<Vec<Scalar>, ProjectionError> {
    let mut row = vec![Scalar::Small(0); width];
    for (j, value) in collect_columns(terms).map_err(|_| ProjectionError::Wide)? {
        *row.get_mut(j).ok_or(ProjectionError::Shape)? = value;
    }
    Ok(row)
}

impl PlainRows {
    pub fn compile(
        rows: Vec<DeclaredRow>,
        axes: usize,
        nonnegative: &[u8],
        effective: Option<(Vec<f64>, Vec<f64>)>,
    ) -> Result<Self, ProjectionError> {
        let mut result = Self::default();
        for row in rows {
            if row.equal {
                result.equalities.push(result.b.len());
            }
            result.a.push(dense(row.decisions, nonnegative.len())?);
            result.f.push(dense(row.parameters, axes)?);
            result.b.push(row.rhs);
        }
        for (j, sign, limit) in Projection::boundary_rows(nonnegative, effective.as_ref())? {
            let mut row = vec![Scalar::Small(0); nonnegative.len()];
            row[j] = Scalar::Small(sign as i128);
            result.a.push(row);
            result.f.push(vec![Scalar::Small(0); axes]);
            result.b.push(if effective.is_some() {
                Scalar::Real(limit)
            } else {
                Scalar::Small(0)
            });
        }
        Ok(result)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use Scalar::Small as I;

    #[test]
    fn policy_domain_requires_exact_decision_cancellation() {
        let row = |offset| DeclaredRow {
            decisions: vec![
                (0, I(i128::MAX)),
                (0, I(2)),
                (0, I(-i128::MAX)),
                (0, I(offset)),
            ],
            rhs: I(3),
            parameters: vec![(1, I(-2)), (0, I(1)), (1, I(1))],
            equal: true,
        };
        let domain =
            Projection::policy_domain(&[(0., 4.), (-1., 5.)], vec![row(-2), row(-1)]).unwrap();
        assert_eq!(domain.offset, [4., 0., 5., 1., 3., -3.]);
        assert!(domain.contains(&[1., 4.], 0.).unwrap());
        assert!(!domain.contains(&[1., 3.], 0.).unwrap());
        assert!(!domain.contains(&[1., 5.], 0.).unwrap());
        assert!(!finite_point(&[1., f64::INFINITY], 2));
    }

    #[test]
    fn unpriced_rows_preserve_wide_values_and_exact_member_ids() {
        let row = DeclaredRow {
            decisions: vec![(1, I(i128::MAX)), (1, I(1))],
            rhs: I(3),
            parameters: vec![(0, I(7)), (0, I(-2))],
            equal: true,
        };
        let rows = PlainRows::compile(vec![row], 1, &[1, 0], None).unwrap();
        assert_eq!(
            rows.a[0][1],
            Scalar::Integer(num_bigint::BigInt::from(1) << 127)
        );
        assert_eq!(rows.a[1], [I(-1), I(0)]);
        assert_eq!(rows.b, [I(3), I(0)]);
        assert_eq!(rows.f, [vec![I(5)], vec![I(0)]]);
        assert_eq!(rows.equalities, [0]);
    }

    #[test]
    fn edited_account_terms_cancel_before_restricting_the_domain() {
        let prices = PriceMap::accounts(3, vec![(1, 0, 0, 2.), (2, 0, 0, -2.)], vec![]).unwrap();
        let (a, terms) = prices.parts(&[4., 1., 1.], 3).unwrap();
        assert_eq!(a, [4.]);
        assert_eq!(terms, [2., -2.]);
        assert!(prices.grouped(&terms).unwrap().is_empty());
        assert_eq!(prices.objective_matrix(&[2., -4.], 1).unwrap(), [-2.]);
        let project = |credit| {
            Projection::declared(
                vec![DeclaredRow {
                    decisions: vec![(1, I(1)), (2, I(credit))],
                    rhs: I(1),
                    parameters: vec![(0, I(-1))],
                    equal: true,
                }],
                &[1, 1, 0],
                None,
                vec![0., 2., 1.],
                3.,
                &[(0., 4.)],
                Some(&prices),
            )
        };
        let data = project(1).unwrap();
        assert_eq!(data.h, [2.]);
        assert_eq!(data.limits, [4., 0., 1., -1.]);
        assert_eq!(data.a, [-1.]);
        assert!(matches!(project(2), Err(ProjectionError::Product)));
    }
}
