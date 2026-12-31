//! Express each declared cost account in terms of physical decisions and
//! price products. A dependency may be declared before its source equation.
use super::{PriceMap, ProjectionError};
use std::collections::{BTreeMap, VecDeque};
type Terms = Vec<(usize, f64)>;
type Weights = BTreeMap<usize, f64>;
pub type AccountRow = (Vec<usize>, Vec<f64>, f64, Vec<f64>);
pub type UnitPrice = (usize, usize, usize, f64);

fn assignment((ids, values, rhs, parameters): AccountRow) -> Option<(usize, Terms)> {
    if ids.len() < 2
        || ids.len() != values.len()
        || rhs != 0.
        || parameters.iter().any(|&v| v != 0.)
    {
        return None;
    }
    let target = ids[0];
    let lead = values[0];
    if lead <= 0. || ids[1..].contains(&target) || values[1..].iter().any(|&a| a >= 0.) {
        return None;
    }
    Some((
        target,
        ids.into_iter()
            .zip(values)
            .skip(1)
            .map(|(j, a)| (j, -a / lead))
            .collect(),
    ))
}

fn index_sources(
    equations: &[(usize, Terms)],
    users: &mut [Vec<usize>],
) -> Result<(), ProjectionError> {
    let width = users.len();
    for (i, (target, terms)) in equations.iter().enumerate() {
        if *target >= width {
            return Err(ProjectionError::Shape);
        }
        for &(source, _) in terms {
            users.get_mut(source).ok_or(ProjectionError::Shape)?.push(i);
        }
    }
    Ok(())
}

fn dependencies(
    width: usize,
    prices: &[UnitPrice],
    rows: Vec<AccountRow>,
) -> Result<Vec<Option<Terms>>, ProjectionError> {
    let mut users = vec![Vec::new(); width];
    let mut sums = vec![None; width];
    let mut seen = vec![false; width];
    let mut queue = VecDeque::new();
    for &(account, _, _, _) in prices {
        let used = seen.get_mut(account).ok_or(ProjectionError::Shape)?;
        if *used {
            return Err(ProjectionError::Shape);
        }
        *used = true;
        queue.push_back(account);
    }
    let equations: Vec<_> = rows.into_iter().filter_map(assignment).collect();
    index_sources(&equations, &mut users)?;
    while let Some(source) = queue.pop_front() {
        for &i in &users[source] {
            let (target, terms) = &equations[i];
            if !seen[*target] {
                seen[*target] = true;
                sums[*target] = Some(terms.clone());
                queue.push_back(*target);
            }
        }
    }
    Ok(sums)
}

fn expand_row(weights: &[Weights], terms: &Terms) -> Weights {
    let mut row = Weights::new();
    for &(source, scale) in terms {
        for (&k, &a) in &weights[source] {
            *row.entry(k).or_default() += scale * a;
        }
    }
    row
}

/// Expand each row once, in dependency order. Preserve source order within a sum.
fn expand(sums: &[Option<Terms>], basis: Vec<usize>) -> Result<Vec<Weights>, ProjectionError> {
    let mut weights = vec![Weights::new(); sums.len()];
    let mut users = vec![Vec::new(); sums.len()];
    let mut pending = vec![0; sums.len()];
    for (target, terms) in sums.iter().enumerate() {
        if let Some(entries) = terms {
            pending[target] = entries.len();
            for &(j, _) in entries {
                users[j].push(target);
            }
        }
    }
    let mut queue = VecDeque::from(basis);
    for (i, &j) in queue.iter().enumerate() {
        weights[j].insert(i, 1.);
    }
    while let Some(j) = queue.pop_front() {
        for &target in &users[j] {
            pending[target] -= 1;
            if pending[target] == 0 {
                let terms = sums[target].as_ref().ok_or(ProjectionError::Shape)?;
                weights[target] = expand_row(&weights, terms);
                queue.push_back(target);
            }
        }
    }
    if pending.iter().any(|&n| n != 0) {
        return Err(ProjectionError::Cycle);
    }
    Ok(weights)
}

impl PriceMap {
    pub fn accounts(
        width: usize,
        prices: Vec<UnitPrice>,
        rows: Vec<AccountRow>,
    ) -> Result<Self, ProjectionError> {
        let sums = dependencies(width, &prices, rows)?;
        let mut removed: Vec<_> = sums.iter().map(Option::is_some).collect();
        for &(j, _, _, _) in &prices {
            removed[j] = true;
        }
        let decisions: Vec<_> = (0..width).filter(|&i| !removed[i]).collect();
        let mut basis = decisions.clone();
        let mut products = Vec::with_capacity(prices.len());
        for (account, quantity, theta, scale) in prices {
            let q = decisions
                .binary_search(&quantity)
                .map_err(|_| ProjectionError::Quantity)?;
            products.push((q, theta, scale));
            basis.push(account);
        }
        let mut result = Self {
            decisions,
            products,
            starts: vec![0],
            indices: vec![],
            values: vec![],
        };
        for row in expand(&sums, basis)? {
            for (j, a) in row {
                result.indices.push(j);
                result.values.push(a);
            }
            result.starts.push(result.indices.len());
        }
        Ok(result)
    }

    pub fn recover(&self, decisions: &[f64], point: &[f64]) -> Result<Vec<f64>, ProjectionError> {
        if self.decisions.len() != decisions.len() {
            return Err(ProjectionError::Shape);
        }
        self.validate(self.starts.len().saturating_sub(1), point.len())?;
        let mut basis = decisions.to_vec();
        basis.extend(
            self.products
                .iter()
                .map(|&(i, t, a)| decisions[i] * point[t] * a),
        );
        Ok(self
            .starts
            .windows(2)
            .map(|range| {
                crate::precision::affine(
                    (range[0]..range[1]).map(|k| (self.values[k], basis[self.indices[k]])),
                    0.,
                )
            })
            .collect())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn nested_accounts_are_independent_of_declaration_order() {
        let rows = vec![
            (vec![3, 2, 1], vec![1., -2., -1.], 0., vec![]),
            (vec![2, 1, 0], vec![2., -2., -4.], 0., vec![]),
        ];
        let map = PriceMap::accounts(4, vec![(1, 0, 0, 2.)], rows).unwrap();
        assert_eq!(map.decisions, [0]);
        assert_eq!(map.recover(&[2.], &[3.]).unwrap(), [2., 12., 16., 44.]);
        assert!(map.recover(&[], &[3.]).is_err());
    }
    #[test]
    fn reject_cycles_and_dependent_quantities() {
        let rows = vec![
            (vec![2, 1, 3], vec![1., -1., -1.], 0., vec![]),
            (vec![3, 2], vec![1., -1.], 0., vec![]),
        ];
        assert!(matches!(
            PriceMap::accounts(4, vec![(1, 0, 0, 1.)], rows),
            Err(ProjectionError::Cycle)
        ));
        assert!(matches!(
            PriceMap::accounts(2, vec![(1, 1, 0, 1.)], vec![]),
            Err(ProjectionError::Quantity)
        ));
    }
}
