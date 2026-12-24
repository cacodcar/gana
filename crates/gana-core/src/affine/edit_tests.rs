//! A coefficient write must not copy or mutate the rest of the family.

use super::*;
use Number::{Integer, Real};

#[test]
fn edits_share_untouched_storage_and_keep_earlier_occurrences() {
    let x = Affine::consecutive(5, 11, 32).unwrap();
    let repeated = x.combine(&x, (&[0], &[0]), "sub").unwrap();
    let original = Affine::new(repeated.values().collect());
    let first = original.with_coefficient(4, 1, Integer(1 << 90)).unwrap();
    let second = first.with_coefficient(9, 0, Real(-0.0)).unwrap();
    let third = second.with_coefficient(4, 1, Integer(2)).unwrap();
    assert!(std::ptr::eq(
        original.row(5).unwrap(),
        third.row(5).unwrap()
    ));
    assert!(std::ptr::eq(first.row(4).unwrap(), second.row(4).unwrap()));
    assert_eq!(original.value(4).unwrap().terms[1].coefficient, Integer(-1));
    assert_eq!(
        first.value(4).unwrap().terms[1].coefficient,
        Integer(1 << 90)
    );
    let row = third.row(4).unwrap();
    assert_eq!(row.terms[0].coefficient, Integer(1));
    assert_eq!(row.terms[1].coefficient, Integer(2));
    assert_eq!(row.terms[1].column, 15);
    assert_eq!(row.terms[1].member, 9);
    assert!(third.value(9).unwrap().terms[0]
        .coefficient
        .real()
        .is_sign_negative());
    let Rows::Edited { base, changes } = third.rows.as_ref() else {
        panic!()
    };
    assert!(Arc::ptr_eq(base, &original.rows));
    assert_eq!(changes.len(), 2);
    let selected = third.take(vec![4, 7, 4]).unwrap();
    let sum = selected.sum(&[vec![0, 1, 2]]).unwrap().value(0).unwrap();
    assert_eq!(sum.terms[1].coefficient, Integer(2));
    assert_eq!(sum.terms[3].coefficient, Integer(-1));
    assert_eq!(sum.terms[5].coefficient, Integer(2));
}

#[test]
fn invalid_positions_are_atomic_and_runs_lose_the_uniform_shortcut() {
    let x = Affine::consecutive(0, 0, 3).unwrap();
    for (position, term) in [(3, 0), (0, 1)] {
        assert_eq!(
            x.with_coefficient(position, term, Integer(9)).unwrap_err(),
            AlgebraError::Index
        );
    }
    let selected = x.take(vec![2, 2]).unwrap();
    assert_eq!(
        selected.with_coefficient(0, 0, Integer(3)).unwrap_err(),
        AlgebraError::Shape
    );
    let edited = x.with_coefficient(2, 0, Integer(9)).unwrap();
    assert!(!edited.is_run());
    assert_eq!(edited.value(1).unwrap(), x.value(1).unwrap());
    assert_eq!(edited.value(2).unwrap().terms[0].coefficient, Integer(9));
    assert_eq!(x.value(2).unwrap().terms[0].coefficient, Integer(1));
}
