//! Exercise both capacity declarations without a Python runtime or an optimizer.

use gana_core::{
    Affine, AlgebraError, DecisionDomain, Formulation, Model,
    Number::{Integer, Real},
    ObjectiveSense, RelationId, Sense, SolverSession,
};

fn sites(size: usize, summed: bool) -> Result<(Model, RelationId, Affine), AlgebraError> {
    let mut model = Model::default();
    let domain = |integer| DecisionDomain {
        nonnegative: true,
        integer,
        binary: false,
    };
    let qty = model.decision(size, domain(true))?;
    model.decision(size, domain(false))?;
    let flow = model.decision(size, domain(false))?;
    let owners = [&flow, &qty];
    let x = flow.values()?;
    let y = qty.values()?;
    let limit = capacity(&mut model, &x, &y, &owners, summed)?;
    model.objective(goal(size, &x, &y)?, &owners, ObjectiveSense::Minimize)?;
    Ok((model, limit, y))
}

fn capacity(
    model: &mut Model,
    x: &Affine,
    y: &Affine,
    owners: &[&gana_core::DecisionId],
    summed: bool,
) -> Result<RelationId, AlgebraError> {
    let size = x.len();
    let minus = Affine::constants(vec![Integer(-1)]);
    model.constraint(
        x.combine(&minus, (&[0], &[]), "mul")?,
        &owners[..1],
        Sense::LessEqual,
    )?;

    let mut cap = x.combine(y, (&[0], &[1]), "add")?;
    if summed {
        cap = cap.sum_axis(&[size, 1], 1)?;
    }
    let rhs = Affine::constants(vec![Integer(5)]);
    model.constraint(
        cap.combine(&rhs, (&[0, 1], &[]), "sub")?,
        owners,
        Sense::LessEqual,
    )
}

fn goal(size: usize, x: &Affine, y: &Affine) -> Result<Affine, AlgebraError> {
    let price = Affine::constants((0..size).map(|i| Real(i as f64 + 1.125)).collect());
    price
        .combine(x, (&[], &[0]), "mul")?
        .combine(y, (&[0], &[1]), "sub")?
        .sum_axis(&[size], 0)
}

#[derive(Default)]
struct Recorder {
    accepted: Option<SolverSession>,
    loads: usize,
    changes: Vec<(usize, i32, f64)>,
}

impl Recorder {
    fn solve(&mut self, f: &Formulation, primal: &[f64]) -> Result<Vec<Option<f64>>, AlgebraError> {
        let update = self.accepted.as_ref().and_then(|s| s.update(f));
        let session = if let Some((next, changes)) = update {
            self.changes.extend(changes);
            next
        } else {
            self.loads += 1;
            f.session()
        };
        let result = session.recover(primal)?;
        self.accepted = Some(session);
        Ok(result)
    }
}

fn check_initial(first: &Formulation, solver: &mut Recorder) -> Result<(), AlgebraError> {
    let inputs = first.inputs()?;
    assert_eq!(first.session().columns().ids, [4, 5, 0, 1]);
    assert_eq!(first.session().rows(), Some(&[2, 3][..]));
    assert_eq!(inputs.rows.start, [0, 2, 4]);
    assert_eq!(inputs.rows.index, [0, 2, 1, 3]);
    assert_eq!(inputs.rows.value, [1., 1., 1., 1.]);
    assert_eq!(inputs.rows.lower, [f64::NEG_INFINITY; 2]);
    assert_eq!(inputs.rows.upper, [5., 5.]);
    assert_eq!(inputs.cost, [1.125, 2.125, -1., -1.]);
    assert_eq!(inputs.offset, 0.);
    assert_eq!(inputs.lower, [0.; 4]);
    assert_eq!(inputs.upper, [f64::INFINITY; 4]);
    assert_eq!(inputs.integer, [false, false, true, true]);
    let primal = [0., 0., 5., 5.];
    assert_eq!(
        solver.solve(first, &primal)?,
        [Some(5.), Some(5.), None, None, Some(0.), Some(0.)]
    );
    assert_eq!(inputs.value(&primal)?, -10.);
    Ok(())
}

fn check_edited(second: &Formulation, solver: &mut Recorder) -> Result<(), AlgebraError> {
    assert_eq!(second.inputs()?.rows.value, [1., 1., 1., 2.]);
    let primal = [0., 0., 5., 2.];
    assert_eq!(
        solver.solve(second, &primal)?,
        [Some(5.), Some(2.), None, None, Some(0.), Some(0.)]
    );
    assert_eq!(second.inputs()?.value(&primal)?, -7.);
    Ok(())
}

fn increase_quantity(
    model: &mut Model,
    cap: &RelationId,
    qty: &Affine,
    positions: &[usize],
) -> Result<(), AlgebraError> {
    let current = model.rows(cap, positions.to_vec())?;
    let extra = qty.take(positions.to_vec())?;
    let replacement = current.combine(&extra, (&[0, 1], &[1]), "add")?;
    model.merge(cap, positions, replacement)
}

#[test]
fn direct_and_singleton_sum_transfer_the_same_mixed_program() -> Result<(), AlgebraError> {
    for summed in [false, true] {
        let (mut model, cap, qty) = sites(2, summed)?;
        let mut solver = Recorder::default();
        let first = model.compile()?;
        check_initial(&first, &mut solver)?;
        increase_quantity(&mut model, &cap, &qty, &[1])?;
        let second = model.compile()?;
        check_edited(&second, &mut solver)?;
        assert_eq!(first.inputs()?.rows.value, [1.; 4]);
        assert_eq!(solver.loads, 1);
        assert_eq!(solver.changes, [(1, 3, 2.)]);
    }
    Ok(())
}

#[test]
fn last_integer_column_and_bulk_transfer_boundary() {
    let (mut model, cap, qty) = sites(24_000, false).unwrap();
    let first = model.compile().unwrap().session();
    assert_eq!(first.columns().position(23_999), Ok(47_999));
    let edits: Vec<_> = (0..257).map(|n| 23_999 - n).collect();
    increase_quantity(&mut model, &cap, &qty, &edits[..256]).unwrap();
    let at_limit = model.compile().unwrap();
    let (accepted, changes) = first.update(&at_limit).unwrap();
    assert_eq!(changes.len(), 256);
    assert_eq!(changes.last(), Some(&(23_999, 47_999, 2.)));
    increase_quantity(&mut model, &cap, &qty, &edits[256..]).unwrap();
    let after = model.compile().unwrap();
    assert!(first.update(&after).is_none());
    assert_eq!(accepted.update(&after).unwrap().1, [(23_743, 47_743, 2.)]);
}
