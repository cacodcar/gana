//! Scalar projection preserves column, coefficient and offset semantics.

use super::*;
use Number::{Integer, Real};

fn row(costs: &[(usize, Number)], offset: Number) -> Row {
    Row {
        terms: costs
            .iter()
            .enumerate()
            .map(|(member, &(column, coefficient))| Term {
                owner: 0,
                member,
                column,
                coefficient,
            })
            .collect(),
        offset,
    }
}

#[test]
fn ordered_runs_and_late_repeats_keep_zero_columns() {
    let terms = [
        (2, Integer(3)),
        (2, Integer(-3)),
        (5, Real(1e20)),
        (8, Integer(7)),
        (5, Real(1.0)),
        (5, Real(-1e20)),
        (0, Integer(-1)),
        (9, Integer(4)),
        (8, Integer(2)),
    ];
    let batch = Affine::new(vec![row(&terms, Integer(13)), row(&[], Real(-0.0))]);
    let costs = batch.costs(0).unwrap();
    assert_eq!(costs.offset, Integer(13));
    assert_eq!(
        costs.grouped().unwrap(),
        [
            (2, Integer(0)),
            (5, Real(0.0)),
            (8, Integer(9)),
            (0, Integer(-1)),
            (9, Integer(4))
        ]
    );
    let constant = batch.costs(1).unwrap();
    assert!(constant.offset.real().is_sign_negative());
    assert!(constant.grouped().unwrap().is_empty());
    assert!(matches!(batch.costs(2), Err(AlgebraError::Index)));
}

#[test]
fn selected_and_edited_rows_keep_their_original_columns() {
    let run = Affine::consecutive(2, 7, 3).unwrap();
    let selected = run.take(vec![2, 0, 2]).unwrap();
    assert_eq!(
        selected.costs(0).unwrap().grouped().unwrap(),
        [(9, Integer(1))]
    );
    let indexed = Affine::variables(vec![(2, 7), (0, 15)]);
    let edited = indexed.with_coefficient(1, 0, Integer(6)).unwrap();
    for batch in [&run, &indexed, &edited, &selected] {
        for n in 0..batch.len() {
            assert_eq!(
                batch.costs(n).unwrap().grouped().unwrap(),
                batch.matrix(n).unwrap()
            );
        }
    }
    assert_eq!(
        edited.costs(1).unwrap().grouped().unwrap(),
        [(15, Integer(6))]
    );
}

#[test]
fn exact_cost_overflow_requests_python_arithmetic() {
    let batch = Affine::new(vec![row(
        &[(3, Integer(i128::MAX)), (3, Integer(1))],
        Integer(i128::MIN),
    )]);
    assert_eq!(batch.costs(0).unwrap().offset, Integer(i128::MIN));
    assert_eq!(
        batch.costs(0).unwrap().grouped(),
        Err(AlgebraError::Overflow)
    );
}

#[test]
fn scalar_shifts_reuse_occurrences_but_keep_independent_exposed_rows() {
    let original = Affine::new(vec![row(&[(3, Integer(6)), (0, Integer(7))], Integer(8))]);
    let amount = Affine::new(vec![row(&[], Real(1.5))]);
    let initial = original.row(0).unwrap();
    let net = original.combine(&amount, (&[0], &[]), "sub").unwrap();
    let restored = amount.combine(&net, (&[], &[0]), "add").unwrap();
    for batch in [&net, &restored] {
        assert!(
            matches!(batch.rows.as_ref(), Rows::Shifted { base, .. } if Arc::ptr_eq(base, &original.rows))
        );
        assert_eq!(batch.costs(0).unwrap().offset, batch.row(0).unwrap().offset);
    }
    // Floating offsets still require interpreter-compatible summation.
    assert!(matches!(
        net.sum(&[vec![0, 0]]),
        Err(AlgebraError::Overflow)
    ));
    let doubled = net
        .sum_with_offsets(&[vec![0, 0]], vec![Real(13.0)])
        .unwrap();
    assert_eq!(doubled.value(0).unwrap().offset, Real(13.0));
    assert_eq!(
        doubled.matrix(0).unwrap(),
        [(3, Integer(12)), (0, Integer(14))]
    );
    assert_eq!(net.row(0).unwrap().offset, Real(6.5));
    assert_eq!(restored.row(0).unwrap().offset, Real(8.0));
    assert_eq!(initial.offset, Integer(8));
    assert_eq!(net.row(0).unwrap().terms, initial.terms);
    assert_eq!(restored.row(0).unwrap().terms, initial.terms);
    let moved = original.combine(&amount, (&[2], &[]), "add").unwrap();
    assert_eq!(moved.row(0).unwrap().terms[1].owner, 2);
    assert!(matches!(
        original.combine(&amount, (&[], &[]), "add"),
        Err(AlgebraError::Index)
    ));
    let limit = Affine::new(vec![row(&[(1, Integer(3))], Integer(i128::MAX))]);
    let one = Affine::new(vec![row(&[], Integer(1))]);
    assert!(matches!(
        limit.combine(&one, (&[0], &[]), "add"),
        Err(AlgebraError::Overflow)
    ));
}
