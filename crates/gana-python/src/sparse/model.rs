//! Convert host declaration handles once, at registration.
use super::*;

type Domains = (Vec<gana_core::DomainRun>, Vec<gana_core::DomainRun>);
type Goal<'py> = (
    Option<PyRef<'py, AffineRows>>,
    Bound<'py, PyDict>,
    Bound<'py, PyAny>,
);
type Axes<'py> = (usize, Vec<Vec<bool>>, Option<Tables<'py>>);
type RelationAxes<'py> = (Vec<bool>, Vec<Option<PyRef<'py, MemberTable>>>, Vec<usize>);
type OwnerLinks<'py> = (
    Option<PyRef<'py, crate::registry::MemberRegistry>>,
    Vec<(Option<usize>, Vec<usize>)>,
);
type Sources<'py> = (
    Domains,
    Vec<(PyRef<'py, AffineRows>, u8)>,
    Option<Bound<'py, PyAny>>,
    Option<Axes<'py>>,
);

/// A program owns numerical revisions independently of live solver sessions.
#[pyclass(module = "gana._native")]
#[derive(Default)]
pub(super) struct Model(gana_core::RegisteredModel, gana_core::Dependencies);

fn endpoints(owner: &Bound<'_, PyAny>) -> PyResult<solver::Endpoints> {
    Ok((
        owner.getattr("lower")?.extract()?,
        owner.getattr("upper")?.extract()?,
    ))
}

#[pymethods]
impl Model {
    #[new]
    fn new() -> Self {
        Self::default()
    }

    fn prepare(
        &self,
        batches: Vec<PyRef<'_, AffineRows>>,
        columns: usize,
        omit_zeros: bool,
    ) -> PyResult<SparsePlan> {
        let inputs = batches.iter().map(|batch| &batch.inner).collect::<Vec<_>>();
        self.0
            .prepare(&inputs, columns, omit_zeros)
            .map(SparsePlan)
            .map_err(algebra_error)
    }

    fn resolve(
        &mut self,
        rows: &SparseRows,
        requested: &Formulation,
    ) -> PyResult<Option<Formulation>> {
        let Some(plan) = &rows.plan else {
            return Ok(None);
        };
        Ok(self
            .0
            .resolve(plan, &requested.0)
            .map_err(algebra_error)?
            .map(Formulation))
    }

    fn publish(
        &mut self,
        registry: &crate::registry::MemberRegistry,
        rows: &SparseRows,
        revision: &Formulation,
    ) -> PyResult<Formulation> {
        let plan = rows
            .plan
            .as_ref()
            .ok_or_else(|| algebra_error(gana_core::AlgebraError::Shape))?;
        self.0
            .publish(&registry.registry, plan, revision.0.clone())
            .map(Formulation)
            .map_err(algebra_error)
    }

    #[getter]
    fn generation(&self) -> u64 {
        self.0.generation()
    }

    fn affected(&self, root: usize) -> Vec<Option<usize>> {
        self.1.affected(root)
    }

    /// Return false when the caller must submit a complete declaration set.
    fn append_domain(
        &mut self,
        expected: u64,
        registry: &crate::registry::MemberRegistry,
        domain: gana_core::DomainRun,
    ) -> PyResult<bool> {
        self.0
            .append_domain(expected, &registry.registry, domain)
            .map_err(algebra_error)
    }

    fn append_theta(
        &mut self,
        expected: u64,
        registry: &crate::registry::MemberRegistry,
    ) -> PyResult<bool> {
        self.0
            .append_theta(expected, &registry.registry)
            .map_err(algebra_error)
    }

    fn set_mapped_relation(
        &mut self,
        expected: u64,
        slot: usize,
        batch: &AffineRows,
        kind: (bool, bool),
        registry: &crate::registry::MemberRegistry,
        axes: RelationAxes<'_>,
    ) -> PyResult<bool> {
        let sense = if kind.0 {
            gana_core::Sense::LessEqual
        } else {
            gana_core::Sense::Equal
        };
        let mapping = gana_core::RelationAxes {
            theta: axes.0,
            columns: axes
                .1
                .into_iter()
                .map(owner_columns)
                .collect::<PyResult<_>>()?,
        };
        let accepted = self
            .0
            .set_mapped_relation(
                expected,
                slot,
                batch.inner.clone(),
                (sense, kind.1),
                &registry.registry,
                mapping,
            )
            .map_err(algebra_error)?;
        if accepted {
            self.1.bind(Some(slot), axes.2);
        }
        Ok(accepted)
    }

    #[pyo3(signature=(expected,slot,batch,leq,bound,roots=Vec::new()))]
    fn set_relation(
        &mut self,
        expected: u64,
        slot: usize,
        batch: &AffineRows,
        leq: bool,
        bound: bool,
        roots: Vec<usize>,
    ) -> PyResult<u64> {
        let sense = if leq {
            gana_core::Sense::LessEqual
        } else {
            gana_core::Sense::Equal
        };
        let next = self
            .0
            .set_relation(expected, slot, batch.inner.clone(), sense, bound)
            .map_err(algebra_error)?;
        self.1.bind(Some(slot), roots);
        Ok(next)
    }

    #[pyo3(signature=(expected,objective,roots=Vec::new()))]
    fn set_goal(&mut self, expected: u64, objective: Goal<'_>, roots: Vec<usize>) -> PyResult<u64> {
        let (batch, costs, offset) = objective;
        if let Some(goal) = batch.as_ref().and_then(|g| g.goal.as_deref()) {
            let next = self
                .0
                .set_objective(expected, goal)
                .map_err(algebra_error)?;
            self.1.bind(None, roots);
            return Ok(next);
        }
        let next = self
            .0
            .set_goal(
                expected,
                batch.map(|g| g.inner.clone()),
                costs
                    .iter()
                    .map(|(j, v)| Ok((j.extract()?, solver_number(&v)?)))
                    .collect::<PyResult<_>>()?,
                solver_number(&offset)?,
            )
            .map_err(algebra_error)?;
        self.1.bind(None, roots);
        Ok(next)
    }

    #[pyo3(signature=(expected,registry,sources,objective,bound_slots=None,owners=None))]
    fn commit(
        &mut self,
        expected: u64,
        registry: &crate::registry::MemberRegistry,
        sources: Option<Sources<'_>>,
        objective: Goal<'_>,
        bound_slots: Option<Vec<usize>>,
        owners: Option<OwnerLinks<'_>>,
    ) -> PyResult<u64> {
        let captured = objective.0.as_ref().and_then(|g| g.goal.clone());
        let declarations = sources
            .map(|((spans, overrides), rows, bounds, axes)| {
                let (goal, costs, offset) = objective;
                let values = bounds.as_ref().map(endpoints).transpose()?;
                Ok::<_, PyErr>(gana_core::Declarations {
                    spans,
                    overrides,
                    bounds: values,
                    relations: rows
                        .into_iter()
                        .map(|(batch, sense)| (batch.inner.clone(), sense))
                        .collect(),
                    goal: goal.map(|g| g.inner.clone()),
                    costs: costs
                        .iter()
                        .map(|(j, v)| Ok((j.extract()?, solver_number(&v)?)))
                        .collect::<PyResult<_>>()?,
                    offset: solver_number(&offset)?,
                    parameters: axes
                        .map(|(n, m, t)| Ok::<_, PyErr>((n, m, t.map(column_maps).transpose()?)))
                        .transpose()?,
                })
            })
            .transpose()?;
        let (theta, links) = owners.unwrap_or_default();
        let next = self
            .0
            .register_objective(
                expected,
                &registry.registry,
                theta.as_ref().map(|r| &r.registry),
                declarations,
                bound_slots.as_deref().unwrap_or_default(),
                captured.as_deref(),
            )
            .map_err(algebra_error)?;
        self.1 = gana_core::Dependencies::default();
        for (slot, roots) in links {
            self.1.bind(slot, roots);
        }
        Ok(next)
    }

    /// The formulation and both axes belong to one accepted generation.
    fn projection(&self) -> PyResult<Option<(Formulation, SparseRows, Option<SparseRows>)>> {
        let Some((revision, theta)) = self.0.current().map_err(algebra_error)? else {
            return Ok(None);
        };
        let rows = |inner| SparseRows { inner, plan: None };
        let matrix = rows(revision.shared_matrix());
        Ok(Some((Formulation(revision), matrix, theta.map(rows))))
    }

    fn flags<'py>(&self, py: Python<'py>) -> Option<Bound<'py, PyBytes>> {
        self.0.flags().map(|flags| PyBytes::new(py, &flags))
    }

    fn scan<'py>(&self, py: Python<'py>) -> PyResult<Option<(Bound<'py, PyList>, usize)>> {
        self.0
            .scan()
            .map_err(algebra_error)?
            .map(|(scan, entries)| Ok((reduction_buffers(py, scan)?, entries)))
            .transpose()
    }

    fn latest(&mut self) -> PyResult<Option<Formulation>> {
        Ok(self
            .0
            .current()
            .map_err(algebra_error)?
            .map(|(f, _)| Formulation(f)))
    }

    fn register_prices(
        &mut self,
        expected: u64,
        columns: crate::projection::PriceInputs<'_>,
        scale: f64,
        existing: &Bound<'_, PyDict>,
    ) -> PyResult<Vec<gana_core::UnitPrice>> {
        crate::projection::register_prices(&mut self.0, expected, columns, scale, existing)
    }
}
