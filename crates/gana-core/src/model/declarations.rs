//! Bulk declarations retain immutable affine batches, never a host callback.
use super::{registered::Resolved, *};
use crate::PackedSparse;

pub type DomainRun = (usize, u8, bool);
pub type Axes = (usize, Vec<Vec<bool>>, Option<Vec<Vec<Option<Vec<usize>>>>>);
pub type ProjectionPair = (Formulation, Option<Arc<PackedSparse>>);

#[derive(Clone)]
pub struct Declarations {
    pub spans: Vec<DomainRun>,
    pub overrides: Vec<DomainRun>,
    pub relations: Vec<(Affine, u8)>,
    pub goal: Option<Affine>,
    pub costs: Vec<(usize, Number)>,
    pub offset: Number,
    pub bounds: Option<(Vec<f64>, Vec<f64>)>,
    pub parameters: Option<Axes>,
}

pub(super) fn valid(kind: u8) -> bool {
    matches!(kind, b'C' | b'I' | b'B')
}

impl Declarations {
    pub(super) fn validate(&self, width: usize) -> Result<(), AlgebraError> {
        let mut tail = 0;
        for &(end, kind, _) in &self.spans {
            if end < tail || !valid(kind) {
                return Err(AlgebraError::Shape);
            }
            tail = end;
        }
        if tail != width
            || self
                .overrides
                .iter()
                .any(|&(i, k, _)| i >= width || !valid(k))
        {
            return Err(AlgebraError::Shape);
        }
        self.validate_inputs(width)
    }

    fn validate_inputs(&self, width: usize) -> Result<(), AlgebraError> {
        if self
            .relations
            .iter()
            .any(|(_, s)| !matches!(s, b'<' | b'='))
            || self
                .bounds
                .as_ref()
                .is_some_and(|(l, u)| l.len() != width || u.len() != width)
            || self
                .parameters
                .as_ref()
                .is_some_and(|(_, mask, _)| mask.len() != self.relations.len())
        {
            return Err(AlgebraError::Shape);
        }
        Ok(())
    }

    pub fn flags_for(
        width: usize,
        spans: Vec<DomainRun>,
        overrides: Vec<DomainRun>,
    ) -> Result<Vec<u8>, AlgebraError> {
        let source = Self {
            spans,
            overrides,
            relations: vec![],
            goal: None,
            costs: vec![],
            offset: Number::Integer(0),
            bounds: None,
            parameters: None,
        };
        source.validate(width)?;
        let (kinds, nn) = source.domains();
        Ok(crate::derived::domain_flags(&kinds, &nn))
    }

    pub(super) fn domains(&self) -> (Vec<u8>, Vec<u8>) {
        let mut kinds = Vec::new();
        let mut nn = Vec::new();
        for &(end, k, b) in &self.spans {
            kinds.resize(end, k);
            nn.resize(end, u8::from(b));
        }
        for &(i, k, b) in &self.overrides {
            kinds[i] = k;
            nn[i] = u8::from(b);
        }
        (kinds, nn)
    }

    fn selected(&self, a: &PackedSparse, kinds: &[u8], nn: &[u8]) -> (Option<Vec<usize>>, Vec<u8>) {
        let mut labels: Vec<u8> = self
            .relations
            .iter()
            .flat_map(|(r, s)| std::iter::repeat_n(*s, r.len()))
            .collect();
        if self.parameters.is_some() {
            return (None, labels);
        }
        let flags: Vec<_> = nn
            .iter()
            .enumerate()
            .map(|(i, &b)| {
                u8::from(
                    b != 0
                        || kinds[i] == b'B'
                        || self.bounds.as_ref().is_some_and(|(l, _)| l[i] >= 0.0),
                )
            })
            .collect();
        let kept: Vec<_> = (0..labels.len())
            .filter(|&i| !a.implied_bound(i, labels[i], &flags))
            .collect();
        if kept.len() == labels.len() {
            return (None, labels);
        }
        labels = kept.iter().map(|&i| labels[i]).collect();
        (Some(kept), labels)
    }

    pub(super) fn project(&self, a: Arc<PackedSparse>) -> Result<Formulation, AlgebraError> {
        let (kinds, nn) = self.domains();
        let costs = match &self.goal {
            Some(g) => g.costs(0)?.grouped()?,
            None => self.costs.clone(),
        };
        let mut active =
            vec![u8::from(self.bounds.is_some() || self.parameters.is_some()); kinds.len()];
        for j in a.indices.iter().chain(costs.iter().map(|(j, _)| *j)) {
            *active.get_mut(j).ok_or(AlgebraError::Index)? = 1;
        }
        let (ids, senses) = self.selected(&a, &kinds, &nn);
        Formulation::from_export(
            a,
            (&kinds, &nn, &active),
            ids,
            &senses,
            costs,
            self.offset,
            self.bounds.clone(),
        )
    }

    pub(super) fn compile(&self, owner: &RegisteredModel) -> Result<Resolved, AlgebraError> {
        let batches = self.relations.iter().map(|(r, _)| r).collect::<Vec<_>>();
        let width = owner.model.columns.len();
        let omit = self.bounds.is_some();
        if let Some((cols, masks, lookup)) = &self.parameters {
            let (a, f) =
                PackedSparse::parametric(&batches, (width, *cols), masks, lookup.as_ref(), omit)?;
            return Ok(Resolved {
                pair: (self.project(Arc::new(a))?, Some(Arc::new(f))),
                plan: None,
            });
        }
        let plan = owner.prepare(&batches, width, omit)?;
        Ok(Resolved {
            pair: (owner.project(self, &plan)?, None),
            plan: Some(plan),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn inputs(batch: Affine) -> Declarations {
        Declarations {
            spans: vec![(1, b'I', true)],
            overrides: vec![],
            relations: vec![(batch, b'<')],
            goal: None,
            costs: vec![(0, Number::Integer(-1))],
            offset: Number::Integer(-1),
            bounds: None,
            parameters: None,
        }
    }
    #[test]
    fn committed_rows_are_independent_of_solver_publication() {
        let mut registry = Registry::default();
        registry.append(0, 0, 1).unwrap();
        let mut owner = RegisteredModel::default();
        let start = Affine::consecutive(0, 0, 1)
            .unwrap()
            .with_rhs(0, Number::Integer(12))
            .unwrap();
        owner
            .commit(0, &registry, Some(inputs(start.clone())))
            .unwrap();
        let original = owner.latest().unwrap();
        let edit = start.with_rhs(0, Number::Integer(8)).unwrap();
        let mut invalid = inputs(edit.clone());
        invalid.overrides.push((1, b'B', false));
        assert!(owner.commit(1, &registry, Some(invalid)).is_err());
        assert_eq!(owner.generation(), 1);
        owner.commit(1, &registry, Some(inputs(edit))).unwrap();
        assert!(owner.commit(1, &registry, None).is_err());
        assert_eq!(
            owner.latest().unwrap().matrix().rhs.at(0),
            Number::Integer(8)
        );
        assert_eq!(original.matrix().rhs.at(0), Number::Integer(12));
    }
}

#[cfg(test)]
mod validation_tests {
    use super::*;
    use Number::{Integer, Real};

    fn declarations(batch: Affine) -> Declarations {
        Declarations {
            spans: vec![(2, b'C', true)],
            overrides: vec![],
            relations: vec![(batch, b'<')],
            goal: None,
            costs: vec![(0, Integer(1))],
            offset: Integer(3),
            bounds: None,
            parameters: None,
        }
    }

    #[test]
    fn invalid_declarations_never_publish_or_erase_the_prior_revision() -> Result<(), AlgebraError>
    {
        let mut registry = Registry::default();
        registry.append(0, 0, 2).unwrap();
        let mut owner = RegisteredModel::default();
        let x = Affine::consecutive(0, 0, 2).unwrap();
        owner.commit(0, &registry, Some(declarations(x.clone())))?;
        let first = owner.latest().unwrap();
        let mut invalid_bounds = declarations(x.clone());
        invalid_bounds.bounds = Some((vec![0., 1.], vec![2., 0.]));
        let mut invalid_goal = declarations(x.clone());
        invalid_goal.goal = Some(Affine::consecutive(0, 2, 1)?);
        let mut invalid_cost = declarations(x.clone());
        invalid_cost.costs = vec![(0, Real(f64::NAN))];
        let mut invalid_theta = declarations(x.clone());
        invalid_theta.parameters = Some((1, vec![vec![true]], None));
        for invalid in [
            invalid_bounds,
            invalid_goal,
            invalid_cost,
            invalid_theta,
            declarations(x.with_coefficient(0, 0, Real(f64::NAN))?),
            declarations(Affine::consecutive(0, 0, 3)?),
        ] {
            assert!(owner.commit(1, &registry, Some(invalid)).is_err());
            assert_eq!(owner.generation(), 1);
            assert!(std::ptr::eq(
                first.matrix(),
                owner.latest().unwrap().matrix()
            ));
        }
        owner.commit(1, &registry, None)?;
        assert!(owner.current()?.is_none());
        owner.commit(2, &registry, Some(declarations(x)))?;
        assert_eq!(owner.latest().unwrap().inputs()?.cost, [1., 0.]);
        Ok(())
    }

    #[test]
    fn same_width_merges_reuse_layout_but_never_publish_a_stale_plan() {
        let mut registry = Registry::default();
        registry.append(0, 0, 2).unwrap();
        let mut owner = RegisteredModel::default();
        let original = Affine::consecutive(0, 0, 2).unwrap();
        owner
            .commit(0, &registry, Some(declarations(original.clone())))
            .unwrap();
        let before = owner.latest().unwrap();
        let stale = owner.prepare(&[&original], 2, false).unwrap();
        let stale_revision = declarations(original.clone())
            .project(stale.matrix())
            .unwrap();
        let incoming = original
            .combine(&Affine::constants(vec![Integer(2)]), (&[0], &[]), "mul")
            .unwrap();
        let changed = original.splice(&incoming, &[2, 3], &[0]).unwrap();
        owner
            .commit(1, &registry, Some(declarations(changed)))
            .unwrap();
        assert!(owner.publish(&registry, &stale, stale_revision).is_err());
        let after = owner.latest().unwrap();
        assert!(Arc::ptr_eq(
            &before.matrix().indices,
            &after.matrix().indices
        ));
        assert_eq!(before.inputs().unwrap().rows.value, [1., 1.]);
        assert_eq!(after.inputs().unwrap().rows.value, [2., 2.]);
        assert_eq!(
            before.session().update(&after).unwrap().1,
            [(0, 0, 2.), (1, 1, 2.)]
        );
    }
}
