//! Compare mixed writes and fixed points against independent declarations.

use gana_core::{
    Affine, AlgebraError, DecisionDomain, DecisionId, Effect, Formulation, Model,
    Number::{Integer, Real},
    ObjectiveSense, RelationId, Sense,
};
use std::sync::Arc;

const NN: DecisionDomain = DecisionDomain {
    nonnegative: true,
    integer: false,
    binary: false,
};
const INTEGER: DecisionDomain = DecisionDomain {
    integer: true,
    ..NN
};
type Check = Result<(), AlgebraError>;

fn goal(m: &mut Model, x: &DecisionId, price: i128, offset: i128) -> Check {
    let costs = Affine::constants(vec![Integer(price), Integer(1)]);
    let goal = x
        .values()?
        .combine(&costs, (&[0], &[]), "mul")?
        .sum_axis(&[2], 0)?
        .with_offsets(vec![Integer(offset)])?;
    m.objective(goal, &[x], ObjectiveSense::Minimize)
}

fn balance_row(x: &DecisionId, coefficient: i128, rhs: i128) -> Result<Affine, AlgebraError> {
    x.values()?
        .take(vec![0])?
        .combine(
            &Affine::constants(vec![Integer(coefficient)]),
            (&[0], &[]),
            "mul",
        )?
        .with_rhs(0, Integer(rhs))
}

fn declaration(
    rhs: i128,
    price: i128,
    offset: i128,
) -> Result<(Model, DecisionId, RelationId), AlgebraError> {
    let mut m = Model::default();
    let x = m.decision(2, INTEGER)?;
    let v = x.values()?;
    let balance = m.constraint(
        v.with_offsets(vec![Integer(-rhs), Integer(-8)])?,
        &[&x],
        Sense::Equal,
    )?;
    goal(&mut m, &x, price, offset)?;
    Ok((m, x, balance))
}

fn compare(actual: Formulation, expected: Formulation) -> Check {
    let a = actual.inputs()?;
    let b = expected.inputs()?;
    assert_eq!(a.rows.start, b.rows.start);
    assert_eq!(a.rows.index, b.rows.index);
    assert_eq!(a.rows.value, b.rows.value);
    assert_eq!(a.rows.lower, b.rows.lower);
    assert_eq!(a.rows.upper, b.rows.upper);
    assert_eq!(a.cost, b.cost);
    assert_eq!(a.offset, b.offset);
    assert_eq!(a.integer, b.integer);
    assert_eq!(a.lower, b.lower);
    assert_eq!(a.upper, b.upper);
    Ok(())
}

#[test]
fn late_failure_rolls_back_all_edits_and_cloned_rows() {
    let (mut m, x, balance) = declaration(3, 2, 7).unwrap();
    let before = m.compile().unwrap();
    let read = |m: &Model| m.rows(&balance, vec![0, 0]);
    let captured = read(&m).unwrap();
    let failed = m.transaction(|draft| {
        draft.grow(&x, 3)?;
        goal(draft, &x, 99, 100)?;
        draft.merge(&balance, &[0], balance_row(&x, 2, 55)?)?;
        draft.set_bounds(&x, 1, Some(0.2), Some(0.8))
    });
    assert!(failed.is_err());
    assert!(std::ptr::eq(before.matrix(), m.compile().unwrap().matrix()));
    assert_eq!(
        m.compile()
            .unwrap()
            .inputs()
            .unwrap()
            .value(&[3., 8.])
            .unwrap(),
        21.
    );
    m.transaction(|draft| {
        draft.merge(&balance, &[0], balance_row(&x, 1, 6)?)?;
        goal(draft, &x, 5, 12)?;
        draft.set_bounds(&x, 0, Some(2.), Some(7.))
    })
    .unwrap();
    assert_eq!(captured.value(1).unwrap().offset, Integer(-3));
    assert_eq!(read(&m).unwrap().value(1).unwrap().offset, Integer(-6));
    let (mut fresh, y, _) = declaration(6, 5, 12).unwrap();
    fresh.set_bounds(&y, 0, Some(2.), Some(7.)).unwrap();
    compare(m.compile().unwrap(), fresh.compile().unwrap()).unwrap();
    let input = m.compile().unwrap().inputs().unwrap();
    assert_eq!(input.lower, [2., 0.]);
    assert_eq!(input.upper, [7., f64::INFINITY]);
    assert_eq!(input.value(&[6., 8.]).unwrap(), 50.);
    assert!(before.session().update(&m.compile().unwrap()).is_none());
}

#[test]
fn growth_keeps_interleaved_columns_and_replacement_revokes_old_handles() {
    let mut m = Model::default();
    let x = m.decision(1, INTEGER).unwrap();
    let y = m.decision(1, NN).unwrap();
    let grown = m.transaction(|draft| draft.grow(&x, 2)).unwrap();
    m.constraint(x.values().unwrap(), &[&x], Sense::LessEqual)
        .unwrap();
    m.constraint(y.values().unwrap(), &[&y], Sense::LessEqual)
        .unwrap();
    m.constraint(grown.values().unwrap(), &[&grown], Sense::LessEqual)
        .unwrap();
    m.set_bounds(&x, 0, Some(1.), Some(9.)).unwrap();
    let previous = m.compile().unwrap();
    assert_eq!(
        previous.matrix().indices.iter().collect::<Vec<_>>(),
        [0, 1, 0, 2, 3]
    );
    assert_eq!(previous.session().columns().ids, [1, 0, 2, 3]);
    assert_eq!(previous.inputs().unwrap().lower, [0., 1., 0., 0.]);
    assert!(m.replace_decision(&x, NN).is_err());
    let current = m
        .replace_decision(&grown, DecisionDomain { binary: true, ..NN })
        .unwrap();
    assert!(m.grow(&x, 1).is_err());
    assert!(m.set_bounds(&grown, 1, None, None).is_err());
    assert!(m
        .constraint(x.values().unwrap(), &[&x], Sense::Equal)
        .is_err());
    m.set_bounds(&current, 2, None, Some(8.)).unwrap();
    assert_eq!(
        m.compile().unwrap().inputs().unwrap().upper,
        [1., f64::INFINITY, 1., 1.]
    );
    assert_eq!(m.compile().unwrap().inputs().unwrap().lower, [0.; 4]);
    assert_eq!(previous.inputs().unwrap().upper[1], 9.);
}

#[test]
fn fixed_demand_prices_and_offset_match_fresh_declarations() {
    let (mut m, x, balance) = declaration(3, 2, 7).unwrap();
    let original = m.compile().unwrap();
    let p = m
        .parametric(
            vec![(1., 5.), (2., 2.)],
            &[
                (Effect::Rhs(&balance, 0), 0, Integer(3)),
                (Effect::Rhs(&balance, 0), 0, Integer(-2)),
                (Effect::Price(&x, 0), 1, Integer(4)),
                (Effect::Price(&x, 0), 0, Integer(-1)),
                (Effect::Offset, 1, Integer(3)),
            ],
        )
        .unwrap();
    goal(&mut m, &x, 2, 0).unwrap();
    for demand in 1..=5 {
        let result = p.at(&[Integer(demand), Integer(2)]).unwrap();
        assert!(Arc::ptr_eq(
            &result.matrix().indices,
            &original.matrix().indices
        ));
        let inputs = result.inputs().unwrap();
        assert_eq!(inputs.rows.lower, [(3 + demand) as f64, 8.]);
        assert_eq!(inputs.cost, [(10 - demand) as f64, 1.]);
        assert_eq!(inputs.offset, 13.);
        let (mut fresh, _, _) = declaration(3 + demand, 10 - demand, 13).unwrap();
        compare(result, fresh.compile().unwrap()).unwrap();
    }
    assert!(p.at(&[]).is_err());
    assert!(p.at(&[Integer(2), Integer(3)]).is_err());
    assert!(p.at(&[Real(f64::NAN), Integer(2)]).is_err());
    assert_eq!(original.inputs().unwrap().offset, 7.);
}

#[test]
fn fixing_can_activate_omitted_rows_and_price_only_columns() {
    let mut m = Model::default();
    let x = m.decision(2, NN).unwrap();
    let row = x
        .values()
        .unwrap()
        .take(vec![0])
        .unwrap()
        .combine(&Affine::constants(vec![Integer(-1)]), (&[0], &[]), "mul")
        .unwrap();
    let min = m.constraint(row, &[&x], Sense::LessEqual).unwrap();
    let p = m
        .parametric(
            vec![(0., 4.)],
            &[
                (Effect::Rhs(&min, 0), 0, Integer(-1)),
                (Effect::Price(&x, 1), 0, Integer(2)),
            ],
        )
        .unwrap();
    assert!(p
        .at(&[Integer(0)])
        .unwrap()
        .inputs()
        .unwrap()
        .rows
        .upper
        .is_empty());
    let fixed = p.at(&[Integer(3)]).unwrap().inputs().unwrap();
    assert_eq!(fixed.rows.upper, [-3.]);
    assert_eq!(fixed.cost, [0., 6.]);
    assert_eq!(m.compile().unwrap().inputs().unwrap().cost, [0.]);
}

#[test]
fn invalid_targets_domains_and_aggregate_overflow_never_publish() -> Check {
    let (mut m, x, row) = declaration(1, 1, 0)?;
    let (_, other, _) = declaration(1, 1, 0)?;
    let old = m.compile()?;
    let terms = [
        (Effect::Price(&other, 0), 0, Integer(2)),
        (Effect::Rhs(&row, 2), 0, Integer(2)),
        (Effect::Price(&x, 3), 0, Integer(2)),
        (Effect::Offset, 1, Integer(1)),
        (Effect::Offset, 0, Real(f64::NAN)),
    ];
    for term in terms {
        assert!(m.parametric(vec![(1., 2.)], &[term]).is_err());
    }
    assert!(m.parametric(vec![(2., 1.)], &[]).is_err());
    let huge = (Effect::Offset, 0, Real(f64::MAX));
    assert!(m.parametric(vec![(1., 2.)], &[huge, huge]).is_err());
    assert!(m
        .parametric(vec![(1., 2.)], &[huge])?
        .at(&[Integer(2)])
        .is_err());
    invalid_edits(&mut m, x, row)?;
    assert!(std::ptr::eq(m.compile()?.matrix(), old.matrix()));
    Ok(())
}

fn invalid_edits(m: &mut Model, x: DecisionId, row: RelationId) -> Check {
    assert!(balance_row(&x, 1, i128::MIN).is_err());
    assert!(m.merge(&row, &[2], balance_row(&x, 1, 1)?).is_err());
    let invalid = x.values()?.take(vec![0])?.combine(
        &Affine::constants(vec![Integer(1)]),
        (&[3], &[]),
        "mul",
    )?;
    assert!(m
        .objective(invalid, &[&x], ObjectiveSense::Minimize)
        .is_err());
    let invalid = x
        .values()?
        .take(vec![0])?
        .with_offsets(vec![Real(f64::INFINITY)])?;
    assert!(m
        .objective(invalid, &[&x], ObjectiveSense::Minimize)
        .is_err());

    Ok(())
}

#[test]
fn repeated_selections_keep_distinct_occurrences() {
    let mut m = Model::default();
    let x = m.decision(3, NN).unwrap();
    let v = x.values().unwrap();
    let rows = v.take(vec![2, 1, 2]).unwrap();
    let cap = m.constraint(rows, &[&x], Sense::LessEqual).unwrap();
    m.objective(v.take(vec![2]).unwrap(), &[&x], ObjectiveSense::Maximize)
        .unwrap();
    let prior = m.rows(&cap, vec![0, 2]).unwrap();
    let weighted = |n| {
        v.take(vec![2])
            .unwrap()
            .combine(&Affine::constants(vec![Integer(n)]), (&[0], &[]), "mul")
            .unwrap()
    };
    m.objective(weighted(3), &[&x], ObjectiveSense::Maximize)
        .unwrap();
    m.merge(&cap, &[2], weighted(4)).unwrap();
    let snapshot = m.compile().unwrap();
    let input = snapshot.inputs().unwrap();
    assert_eq!(input.rows.value, [1., 1., 4.]);
    assert_eq!(input.cost, [0., 3.]);
    assert_eq!(prior.value(1).unwrap().terms[0].coefficient, Integer(1));
    assert_eq!(
        m.rows(&cap, vec![2]).unwrap().value(0).unwrap().terms[0].coefficient,
        Integer(4)
    );
    assert_eq!(v.value(2).unwrap().terms[0].coefficient, Integer(1));
}

#[test]
fn rejected_growth_cannot_alias_a_future_column() {
    let mut m = Model::default();
    let x = m.decision(1, NN).unwrap();
    let mut escaped = None;
    let result: Check = m.transaction(|draft| {
        escaped = Some(draft.grow(&x, 1)?);
        Err(AlgebraError::Index)
    });
    assert!(result.is_err());
    m.decision(1, INTEGER).unwrap();
    let current = m.grow(&x, 1).unwrap();
    assert!(m.set_bounds(&escaped.unwrap(), 1, None, Some(8.)).is_err());
    m.set_bounds(&current, 1, None, Some(5.)).unwrap();
    m.set_bounds(&x, 0, None, Some(7.)).unwrap();
    m.constraint(current.values().unwrap(), &[&current], Sense::Equal)
        .unwrap();
    assert_eq!(m.compile().unwrap().inputs().unwrap().upper, [7., 5.]);
}
