//! Stable identities across sparse grouping, growth, repeated views and edits.

use super::*;
use crate::Coordinates;
use Number::Integer;

#[test]
fn grouped_views_keep_occurrences_and_declared_rank() {
    let input = Coordinates::irregular(
        vec![vec![7, 1], vec![4, 2], vec![7, 6], vec![9, 1]],
        vec![0, 1, 5, 6],
    )
    .unwrap();
    let chosen = input.take(vec![2, 1, 0, 2, 3]).unwrap();
    let rows = chosen.indexed_variables(|n| *n).unwrap();
    input.set(2, 20).unwrap();
    let groups = chosen
        .group_axis(1)
        .unwrap()
        .ordered(&HashMap::from([(4, 0), (7, 3)]));
    assert_eq!(groups.keys, [vec![4], vec![9], vec![7]]);
    let sums = rows.sum(&groups.rows).unwrap();
    let terms = &sums.row(2).unwrap().terms;
    assert_eq!(
        terms
            .iter()
            .map(|t| (t.member, t.column))
            .collect::<Vec<_>>(),
        [(2, 5), (0, 0), (2, 5)]
    );
    assert_eq!(
        sums.matrix(2).unwrap(),
        vec![(5, Integer(2)), (0, Integer(1))]
    );
    assert!(Coordinates::irregular(vec![vec![1]], Vec::<usize>::new()).is_err());
    assert!(Coordinates::irregular(vec![vec![1], vec![1]], vec![0, 1]).is_err());
}

#[test]
fn indexed_templates_share_ids_without_aliasing_edits() {
    let x = Affine::variables(vec![(11, 30), (8, 4), (11, 30)]);
    let factor = Affine::constants(vec![Integer(3)]);
    let y = factor.combine(&x, (&[], &[2]), "sub").unwrap();
    let (Rows::Indexed { ids: old, .. }, Rows::Indexed { ids: new, .. }) =
        (x.rows.as_ref(), y.rows.as_ref())
    else {
        panic!()
    };
    assert!(Arc::ptr_eq(old, new));
    let z = y.with_coefficient(0, 0, Integer(7)).unwrap();
    let row = z.row(0).unwrap();
    assert_eq!(row.offset, Integer(3));
    assert_eq!(
        row.terms[0],
        Term {
            owner: 2,
            member: 11,
            column: 30,
            coefficient: Integer(7)
        }
    );
    assert_eq!(y.row(0).unwrap().terms[0].coefficient, Integer(-1));
    assert_eq!(z.row(2).unwrap(), y.row(0).unwrap());
    assert_eq!(x.value(1).unwrap().terms[0].coefficient, Integer(1));
    assert!(y.rows.get(3).is_none());
    assert!(y.rows.value(3).is_none());
    assert!(Affine::variables(vec![]).is_empty());
}
