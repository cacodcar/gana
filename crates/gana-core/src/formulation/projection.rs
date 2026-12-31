//! Dense solver boundary for A x <= b + F theta, with cost c + H theta.
//! Use original declaration IDs, never a solver's filtered permutation.

use super::*;
use std::collections::BTreeMap;

type Domain = [(f64, f64)];
type Products = BTreeMap<(usize, usize), f64>;

/// A sparse map from declared accounts to physical decisions followed by
/// products. Repeated products must cancel before checking a constraint.
#[derive(Clone)]
pub struct PriceMap {
    pub decisions: Vec<usize>,
    pub starts: Vec<usize>,
    pub indices: Vec<usize>,
    pub values: Vec<f64>,
    pub products: Vec<(usize, usize, f64)>,
}

#[derive(Default)]
pub struct Projection {
    pub a: Vec<f64>,
    pub b: Vec<f64>,
    pub f: Vec<f64>,
    pub c: Vec<f64>,
    pub h: Vec<f64>,
    pub offset: f64,
    pub domain: Vec<f64>,
    pub limits: Vec<f64>,
    pub equalities: Vec<usize>,
}

#[derive(Debug)]
pub enum ProjectionError {
    Cycle,
    Quantity,
    Shape,
    Product,
    Infeasible,
    Sign,
    Wide,
}

/// Sum contributions by destination column before deciding whether a
/// physical coefficient or price product has canceled.
fn combine<K: Ord>(terms: impl Iterator<Item = (K, f64, f64)>) -> impl Iterator<Item = (K, f64)> {
    let mut groups = BTreeMap::<K, Vec<(f64, f64)>>::new();
    for (key, a, x) in terms {
        groups.entry(key).or_default().push((a, x));
    }
    groups
        .into_iter()
        .map(|(key, terms)| (key, crate::precision::affine(terms.into_iter(), 0.)))
}

impl PriceMap {
    pub(super) fn validate(&self, width: usize, axes: usize) -> Result<(), ProjectionError> {
        if self.starts.len() != width + 1
            || self.starts.first() != Some(&0)
            || self.starts.last() != Some(&self.indices.len())
            || self.indices.len() != self.values.len()
            || self.starts.windows(2).any(|s| s[0] > s[1])
        {
            return Err(ProjectionError::Shape);
        }
        let n = self.decisions.len();
        if self.decisions.iter().any(|&j| j >= width)
            || self.products.iter().any(|&(j, t, _)| j >= n || t >= axes)
            || self.indices.iter().any(|&j| j >= n + self.products.len())
        {
            return Err(ProjectionError::Shape);
        }
        Ok(())
    }

    fn apply(&self, row: &[f64]) -> Vec<f64> {
        let mut basis = vec![0.; self.decisions.len() + self.products.len()];
        let contributions =
            row.iter()
                .enumerate()
                .filter(|(_, a)| **a != 0.)
                .flat_map(|(j, &a)| {
                    (self.starts[j]..self.starts[j + 1])
                        .map(move |k| (self.indices[k], a, self.values[k]))
                });
        for (column, value) in combine(contributions) {
            basis[column] = value;
        }
        basis
    }

    /// Return physical coefficients and one scaled value per price account.
    pub fn parts(
        &self,
        rows: &[f64],
        width: usize,
    ) -> Result<(Vec<f64>, Vec<f64>), ProjectionError> {
        if width == 0 || rows.len() % width != 0 {
            return Err(ProjectionError::Shape);
        }
        self.validate(width, usize::MAX)?;
        let mut physical = vec![];
        let mut products = vec![];
        for row in rows.chunks_exact(width) {
            let basis = self.apply(row);
            let (a, p) = basis.split_at(self.decisions.len());
            physical.extend(a);
            products.extend(
                p.iter()
                    .zip(&self.products)
                    .map(|(v, (_, _, scale))| v * scale),
            );
        }
        Ok((physical, products))
    }

    fn group(&self, coefficients: &[f64], apply_scale: bool) -> Products {
        combine(
            coefficients
                .iter()
                .zip(&self.products)
                .map(|(&value, &(j, t, scale))| {
                    ((j, t), value, if apply_scale { scale } else { 1. })
                }),
        )
        .filter(|(_, value)| *value != 0.)
        .collect()
    }

    /// Combine scaled terms sharing a physical decision and a price column.
    pub fn grouped(&self, coefficients: &[f64]) -> Result<Products, ProjectionError> {
        if coefficients.len() != self.products.len() {
            return Err(ProjectionError::Shape);
        }
        Ok(self.group(coefficients, false))
    }

    /// H is indexed by physical decisions and independent theta columns.
    pub fn objective_matrix(
        &self,
        coefficients: &[f64],
        axes: usize,
    ) -> Result<Vec<f64>, ProjectionError> {
        self.validate(self.starts.len().saturating_sub(1), axes)?;
        effects(self.decisions.len(), axes, self.grouped(coefficients)?)
    }

    fn split(&self, row: Vec<f64>) -> (Vec<f64>, Products) {
        let mut basis = self.apply(&row);
        let n = self.decisions.len();
        let terms = self.group(&basis[n..], true);
        basis.truncate(n);
        (basis, terms)
    }

    /// A price-dependent sign restriction can only disappear if it is
    /// implied over the entire parameter box, including negative prices.
    fn implied(&self, mut a: Vec<f64>, terms: Products, signs: &[u8], domain: &Domain) -> bool {
        if self
            .decisions
            .iter()
            .zip(&a)
            .any(|(&j, &v)| signs[j] == 0 && v != 0.)
        {
            return false;
        }
        if terms.keys().any(|&(j, _)| signs[self.decisions[j]] == 0) {
            return false;
        }
        let mut maxima = BTreeMap::<usize, Vec<(f64, f64)>>::new();
        for ((j, t), value) in terms {
            let (lo, hi) = domain[t];
            maxima
                .entry(j)
                .or_default()
                .push((value, if value < 0. { lo } else { hi }));
        }
        for (j, terms) in maxima {
            a[j] = crate::precision::affine(terms.into_iter(), a[j]);
        }
        a.iter().all(|&v| v <= 0.)
    }
}

fn exact(value: Number) -> Result<f64, ProjectionError> {
    if matches!(value, Number::Integer(v) if v.unsigned_abs() > 1 << 53) {
        return Err(ProjectionError::Wide);
    }
    Ok(value.real())
}

fn dense(matrix: &PackedSparse, i: usize) -> Result<Vec<f64>, ProjectionError> {
    let mut row = vec![0.; matrix.columns];
    for k in matrix.indptr.at(i)..matrix.indptr.at(i + 1) {
        row[matrix.indices.at(k)] = exact(matrix.data.at(k))?;
    }
    Ok(row)
}

fn split(row: Vec<f64>, prices: Option<&PriceMap>) -> (Vec<f64>, Products) {
    match prices {
        Some(map) => map.split(row),
        None => (row, Products::new()),
    }
}

fn effects(width: usize, axes: usize, terms: Products) -> Result<Vec<f64>, ProjectionError> {
    let mut h = vec![0.; width.checked_mul(axes).ok_or(ProjectionError::Shape)?];
    for ((j, t), value) in terms {
        h[j * axes + t] = value;
    }
    Ok(h)
}

impl Projection {
    /// Theta box rows alternate upper and lower facets by declaration ID.
    pub fn box_matrix(axes: usize) -> impl Iterator<Item = Vec<f64>> {
        (0..axes).flat_map(move |j| {
            [1., -1.].map(|sign| {
                let mut row = vec![0.; axes];
                row[j] = sign;
                row
            })
        })
    }

    pub(crate) fn box_domain(&mut self, domain: &Domain) {
        self.domain.extend(Self::box_matrix(domain.len()).flatten());
        self.limits
            .extend(domain.iter().flat_map(|&(lo, hi)| [hi, -lo]));
    }

    fn restrict(&mut self, f: &[f64], b: f64, equal: bool) -> Result<bool, ProjectionError> {
        if f.iter().any(|&x| x != 0.) {
            self.domain.extend(f.iter().map(|v| -v));
            self.limits.push(b);
            return Ok(equal);
        } else if b < 0. || (equal && b != 0.) {
            return Err(ProjectionError::Infeasible);
        }
        Ok(false)
    }

    fn goal(
        &mut self,
        data: &Data,
        axes: usize,
        prices: Option<&PriceMap>,
    ) -> Result<(), ProjectionError> {
        let mut costs = vec![0.; data.kinds.len()];
        for &(j, value) in &data.objective {
            costs[j] = exact(value)?;
        }
        let (c, terms) = split(costs, prices);
        self.h = effects(c.len(), axes, terms)?;
        self.c = c;
        self.offset = exact(data.offset)?;
        Ok(())
    }

    fn physical(&mut self, a: Vec<f64>, b: f64, f: Vec<f64>, sense: u8) {
        if sense == b'=' {
            self.equalities.push(self.b.len());
        }
        self.a.extend(a);
        self.b.push(b);
        self.f.extend(f);
    }

    fn reverse_limits(&mut self, reverse: Vec<(Vec<f64>, f64)>) {
        for (f, b) in reverse {
            self.domain.extend(f);
            self.limits.push(b);
        }
    }

    fn constraints(
        &mut self,
        base: &Formulation,
        theta: &PackedSparse,
        prices: Option<&PriceMap>,
    ) -> Result<(), ProjectionError> {
        let mut reverse = Vec::new();
        for (i, &sense) in base.data.senses.iter().enumerate() {
            let (a, terms) = split(dense(&base.matrix, i)?, prices);
            if !terms.is_empty() {
                return Err(ProjectionError::Product);
            }
            let b = exact(base.matrix.rhs.at(i))?;
            let f = dense(theta, i)?;
            if prices.is_some() && a.iter().all(|&x| x == 0.) {
                if self.restrict(&f, b, sense == b'=')? {
                    reverse.push((f, -b));
                }
                continue;
            }
            self.physical(a, b, f, sense);
        }
        self.reverse_limits(reverse);
        Ok(())
    }

    /// Keep lower and upper limits in the same order in both projections.
    pub(crate) fn boundary_rows(
        nonnegative: &[u8],
        effective: Option<&(Vec<f64>, Vec<f64>)>,
    ) -> Result<Vec<(usize, f64, f64)>, ProjectionError> {
        if let Some((lower, upper)) = effective {
            if lower.len() != nonnegative.len() || upper.len() != nonnegative.len() {
                return Err(ProjectionError::Shape);
            }
        }
        let mut rows = Vec::new();
        for (j, &nn) in nonnegative.iter().enumerate() {
            let (lo, hi) = match effective {
                Some(bounds) => (bounds.0[j], bounds.1[j]),
                None if nn != 0 => (0., f64::INFINITY),
                None => continue,
            };
            for (sign, limit) in [(-1., -lo), (1., hi)] {
                if limit.is_finite() {
                    rows.push((j, sign, limit));
                }
            }
        }
        Ok(rows)
    }

    fn bounds(
        &mut self,
        data: &Data,
        domain: &Domain,
        prices: Option<&PriceMap>,
    ) -> Result<(), ProjectionError> {
        for (j, sign, limit) in Self::boundary_rows(&data.nonnegative, data.effective.as_deref())? {
            let mut row = vec![0.; data.kinds.len()];
            row[j] = sign;
            let (a, terms) = split(row, prices);
            if terms.is_empty() {
                self.a.extend(a);
                self.b.push(limit);
                self.f.resize(self.f.len() + domain.len(), 0.);
            } else if limit < 0.
                || !prices.is_some_and(|map| map.implied(a, terms, &data.nonnegative, domain))
            {
                return Err(ProjectionError::Sign);
            }
        }
        Ok(())
    }
}

impl Formulation {
    /// Paired matrices share their exact RHS allocation. Reject mixing
    /// revisions even when both programs happen to have the same shape.
    pub fn project(
        &self,
        theta: &PackedSparse,
        domain: &Domain,
        prices: Option<&PriceMap>,
    ) -> Result<Projection, ProjectionError> {
        if !Arc::ptr_eq(&self.matrix.rhs, &theta.rhs) || theta.columns != domain.len() {
            return Err(ProjectionError::Shape);
        }
        if let Some(map) = prices {
            map.validate(self.matrix.columns, domain.len())?;
        }
        let mut result = Projection::default();
        result.box_domain(domain);
        result.goal(&self.data, domain.len(), prices)?;
        result.constraints(self, theta, prices)?;
        result.bounds(&self.data, domain, prices)?;
        Ok(result)
    }
}
