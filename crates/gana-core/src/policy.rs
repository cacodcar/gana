//! Evaluate the saved formulation, including dependent price accounts.
//! Region positions always refer to the order supplied by the external solver.
use crate::{precision::affine, PriceMap};

#[derive(Debug, PartialEq)]
pub enum PolicyError {
    Shape,
    Outside,
    Uncovered,
}

pub struct AffineMap {
    pub matrix: Vec<f64>,
    pub offset: Vec<f64>,
}

impl AffineMap {
    fn rows<'a>(
        &'a self,
        x: &'a [f64],
        sign: f64,
    ) -> Result<impl Iterator<Item = f64> + 'a, PolicyError> {
        if x.is_empty() || x.len().checked_mul(self.offset.len()) != Some(self.matrix.len()) {
            return Err(PolicyError::Shape);
        }
        Ok(self
            .matrix
            .chunks_exact(x.len())
            .zip(&self.offset)
            .map(move |(row, &b)| affine(row.iter().copied().zip(x.iter().copied()), sign * b)))
    }
    pub fn evaluate(&self, x: &[f64]) -> Result<Vec<f64>, PolicyError> {
        Ok(self.rows(x, 1.)?.collect())
    }
    pub fn contains(&self, x: &[f64], tol: f64) -> Result<bool, PolicyError> {
        Ok(self.rows(x, -1.)?.all(|v| v <= tol))
    }
}

pub struct Policy {
    pub domain: AffineMap,
    pub regions: Vec<(AffineMap, AffineMap)>,
    pub accounts: Option<PriceMap>,
    pub costs: Vec<f64>,
    pub cost_effects: Option<Vec<f64>>,
    pub constant: f64,
    pub maximize: bool,
}

#[derive(Debug)]
pub struct PolicyPoint {
    pub values: Vec<f64>,
    pub objective: f64,
    pub ties: Vec<usize>,
    pub matches: Vec<usize>,
}

struct Candidate {
    variable: f64,
    objective: f64,
    values: Vec<f64>,
}

impl Candidate {
    /// Compare on the smaller scale to avoid both a large common offset
    /// and cancellation against it. Keep the full value for reporting.
    fn score(&self, include_offset: bool) -> f64 {
        if include_offset {
            self.objective
        } else {
            self.variable
        }
    }
}

impl Policy {
    fn costs_at(&self, x: &[f64]) -> Result<Vec<f64>, PolicyError> {
        let Some(matrix) = &self.cost_effects else {
            return Ok(self.costs.clone());
        };
        if x.is_empty() || x.len().checked_mul(self.costs.len()) != Some(matrix.len()) {
            return Err(PolicyError::Shape);
        }
        Ok(self
            .costs
            .iter()
            .zip(matrix.chunks_exact(x.len()))
            .map(|(c, row)| affine(row.iter().copied().zip(x.iter().copied()), *c))
            .collect())
    }

    fn candidate(
        &self,
        rule: &AffineMap,
        x: &[f64],
        cost: &[f64],
    ) -> Result<Candidate, PolicyError> {
        let physical = rule.evaluate(x)?;
        let declared = match &self.accounts {
            Some(lift) => lift.recover(&physical, x).map_err(|_| PolicyError::Shape)?,
            None => physical.clone(),
        };
        let values = if self.cost_effects.is_some() {
            &physical
        } else {
            &declared
        };
        if cost.len() != values.len() {
            return Err(PolicyError::Shape);
        }
        let terms = cost.iter().copied().zip(values.iter().copied());
        let objective = affine(terms.clone(), self.constant);
        if !objective.is_finite() {
            return Err(PolicyError::Shape);
        }
        let variable = if self.constant == 0. {
            objective
        } else {
            affine(terms, 0.)
        };
        Ok(Candidate {
            variable,
            objective,
            values: declared,
        })
    }

    fn declared_cost(&self, value: f64) -> f64 {
        if self.maximize {
            -value
        } else {
            value
        }
    }

    /// Evaluate a single branch when drawing its closed interval, including ties.
    pub fn branch(&self, region: usize, x: &[f64]) -> Result<(f64, Vec<f64>), PolicyError> {
        let (_, rule) = self.regions.get(region).ok_or(PolicyError::Shape)?;
        let point = self.candidate(rule, x, &self.costs_at(x)?)?;
        Ok((self.declared_cost(point.objective), point.values))
    }

    /// Compare normalized costs before undoing the declared maximization sign.
    pub fn at(&self, x: &[f64], tol: f64, rtol: f64) -> Result<PolicyPoint, PolicyError> {
        if !self.domain.contains(x, tol)? {
            return Err(PolicyError::Outside);
        }
        let cost = self.costs_at(x)?;
        let mut candidates = vec![];
        let mut total = f64::INFINITY;
        let mut variable = f64::INFINITY;
        for (i, (domain, rule)) in self.regions.iter().enumerate() {
            if domain.contains(x, tol)? {
                let point = self.candidate(rule, x, &cost)?;
                total = total.min(point.objective);
                variable = variable.min(point.variable);
                candidates.push((i, point));
            }
        }
        let include_offset = total.abs() < variable.abs();
        let best = if include_offset { total } else { variable };
        let limit = tol + rtol * best.abs();
        let matches = candidates.iter().map(|r| r.0).collect();
        let mut optimal = candidates
            .into_iter()
            .filter(|(_, point)| (point.score(include_offset) - best).abs() <= limit);
        let (first, point) = optimal.next().ok_or(PolicyError::Uncovered)?;
        let ties = std::iter::once(first).chain(optimal.map(|r| r.0)).collect();
        Ok(PolicyPoint {
            values: point.values,
            objective: self.declared_cost(point.objective),
            ties,
            matches,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn row(a: f64, b: f64) -> AffineMap {
        AffineMap {
            matrix: vec![a],
            offset: vec![b],
        }
    }
    #[test]
    fn policy_keeps_closed_facets_and_all_ties() {
        let policy = Policy {
            domain: row(1., 3.),
            regions: vec![(row(1., 2.), row(0., 2.)), (row(1., 2.), row(1., 0.))],
            accounts: None,
            costs: vec![1.],
            cost_effects: None,
            constant: 5.,
            maximize: false,
        };
        let result = policy.at(&[1.], 1e-9, 1e-12).unwrap();
        assert_eq!(result.objective, 6.);
        assert_eq!(result.ties, [1]);
        assert_eq!(result.matches, [0, 1]);
        assert_eq!(policy.at(&[2.], 0., 0.).unwrap().ties, [0, 1]);
        assert_eq!(
            policy.at(&[2.5], 0., 0.).unwrap_err(),
            PolicyError::Uncovered
        );
        assert_eq!(policy.at(&[4.], 0., 0.).unwrap_err(), PolicyError::Outside);
        assert!(policy.at(&[1., 2.], 0., 0.).is_err());
    }
}
