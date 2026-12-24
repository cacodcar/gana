//! Bulk declarations retain immutable affine batches, never a host callback.
use super::*;
use crate::PackedSparse;

pub type DomainRun = (usize, u8, bool);
pub type Axes = (usize, Vec<Vec<bool>>, Option<Vec<Vec<Option<Vec<usize>>>>>);
pub type ProjectionPair = (Formulation, Option<Arc<PackedSparse>>);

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

fn valid(kind: u8) -> bool {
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
        if self.goal.as_ref().is_some_and(|a| a.len() != 1)
            || self.costs.iter().any(|&(i, _)| i >= width)
            || self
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

    fn domains(&self) -> (Vec<u8>, Vec<u8>) {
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

    pub(super) fn compile(&self, owner: &RegisteredModel) -> Result<ProjectionPair, AlgebraError> {
        let batches = self.relations.iter().map(|(r, _)| r).collect::<Vec<_>>();
        let width = owner.0.columns.len();
        let omit = self.bounds.is_some();
        if let Some((cols, masks, lookup)) = &self.parameters {
            let (a, f) =
                PackedSparse::parametric(&batches, (width, *cols), masks, lookup.as_ref(), omit)?;
            return Ok((self.project(Arc::new(a))?, Some(Arc::new(f))));
        }
        let plan = owner.prepare(&batches, width, omit)?;
        Ok((self.project(plan.matrix())?, None))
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
