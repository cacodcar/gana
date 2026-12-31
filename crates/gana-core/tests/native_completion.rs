//! Verify identity order and exact values independently of Python facades.
use gana_core::derived::RowLayout;
use gana_core::Number::Integer;
use gana_core::Scalar::Small;
use gana_core::{Coordinates, DeclaredRow, ExactRows, RelationAxes, Row, SolverColumns, Term};

#[test]
fn coordinate_plan_retains_input_positions_for_each_new_interval() {
    let table = Coordinates::cartesian(vec![vec![5, 2], vec![0, 1]], vec![0, 1, 2, 3]).unwrap();
    let old = table.take(vec![3, 0, 3]).unwrap();
    let plan = table.additions(vec![vec![2, 7], vec![1, 3]], true).unwrap();
    assert_eq!(plan.positions, [1, 2, 3]);
    assert_eq!(plan.keys, [vec![2, 3], vec![7, 1], vec![7, 3]]);
    table.append(plan.keys, vec![9, 10, 11]).unwrap();
    assert_eq!(table.span(3, 3).unwrap(), [3, 9, 10]);
    assert_eq!(old.span(1, 2).unwrap(), [0, 3]);
    assert!(table.span(usize::MAX, 1).is_err());
    assert!(old.span(2, 2).is_err());
    let plan = table
        .additions(vec![vec![7, 3], vec![10], vec![5, 1]], false)
        .unwrap();
    assert_eq!(plan.positions, [1]);
    assert_eq!(plan.keys, [vec![10]]);
}

#[test]
fn mixed_axes_resolve_late_columns_and_keep_wide_cancellation() {
    let axes = RelationAxes {
        theta: vec![false, true],
        columns: vec![None, Some(vec![2])],
    };
    let make = |owner, coefficient| Term {
        owner,
        member: 0,
        column: 0,
        coefficient: Integer(coefficient),
    };
    let row = Row {
        terms: vec![
            make(0, i128::MAX),
            make(1, 5),
            make(0, 1),
            make(0, -i128::MAX),
        ],
        offset: Integer(-7),
    };
    let declared = DeclaredRow::from_expression(row, &axes, false).unwrap();
    let (a, f) = ExactRows::axes(vec![declared], (1, 3)).unwrap();
    assert_eq!(a.rhs(), [Small(7)]);
    assert_eq!(a.parts().0, [gana_core::Scalar::Integer(1.into())]);
    assert_eq!(f.parts().0, [Small(-5)]);
    assert_eq!(f.parts().1, [2]);
}

#[test]
fn implied_bounds_keep_equality_and_free_columns() {
    let rows = (0..4).map(|j| (vec![(j, Small(-1))], Small(0)));
    let matrix = ExactRows::new(rows, 4).unwrap();
    let layout = RowLayout::new(&[(3, true, false), (1, false, false)], 4).unwrap();
    let flags = [1, 0, 6, 1];
    assert_eq!(
        matrix.solver_rows(&layout, &flags, None).unwrap(),
        [(1, '<'), (3, '=')]
    );
    assert_eq!(
        matrix.solver_rows(&layout, &flags, Some(&[0.; 4])).unwrap(),
        [(3, '=')]
    );
    assert!(matrix.solver_rows(&layout, &flags[..2], None).is_err());
}

#[test]
fn bound_records_cover_empty_binary_and_unbounded_integer_domains() {
    let bounds = SolverColumns::mps_bounds;
    assert_eq!(bounds(b'B', 0., 1.), [("BV", None)]);
    assert_eq!(bounds(b'B', 0.1, 1.), [("FX", Some(1.))]);
    assert_eq!(bounds(b'B', 0.1, 0.9), [("LI", Some(1.)), ("UI", Some(0.))]);
    assert_eq!(
        bounds(b'I', f64::NEG_INFINITY, 3.),
        [("MI", None), ("UP", Some(3.))]
    );
    assert_eq!(bounds(b'I', -2., f64::INFINITY), [("LI", Some(-2.))]);
    assert_eq!(
        bounds(b'C', f64::NEG_INFINITY, f64::INFINITY),
        [("FR", None)]
    );
    assert_eq!(bounds(b'C', 1., 1.), [("FX", Some(1.))]);
    assert_eq!(bounds(b'C', 0., 2.), [("LO", Some(0.)), ("UP", Some(2.))]);
}
