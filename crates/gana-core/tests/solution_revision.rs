//! Verify recovery in original declaration order, independent of Python and solvers.
use gana_core::{
    derived::{Axis, RowLayout},
    solution::{exact_columns, ColumnError, Columns, Point, Violation},
    AffineMap, DeclaredRow, ExactRows, FixedAxes, Formulation,
    Number::Integer as N,
    PackedSparse, RowSelection,
    Scalar::{Real, Small as S},
};

#[test]
fn mixed_columns_preserve_explicit_zero_and_omission() {
    let (labels, kinds) = exact_columns(&[2, 0, 6, 0], &[0, 2], &[3], false).unwrap();
    let layout = Columns::new(&labels, Some(&kinds)).unwrap();
    assert_eq!(layout.positional(3).unwrap(), [2, 3, 0]);
    assert_eq!(layout.positional(4).unwrap(), [1, 2, 3, 0]);
    assert!(layout.positional(2).is_err());
    assert_eq!(layout.named("V1"), Ok(1));
    assert_eq!(layout.named("X2"), Ok(2));
    for name in ["X02", "V2", "X0", "V+3", "V4"] {
        assert!(layout.named(name).is_err());
    }
    assert_eq!(
        layout.scatter([(2, 1), (3, 0), (0, 4)]).unwrap(),
        [Some(4), None, Some(1), Some(0)]
    );
    assert_eq!(
        layout.scatter([(0, 1), (2, 1)]),
        Err(ColumnError::Missing(3))
    );
    let strict = Columns::new(&labels, None).unwrap();
    for id in [-1, 0, 1, 4] {
        assert_eq!(
            strict.scatter([(0, 4), (id, 0)]),
            Err(ColumnError::Invalid(id))
        );
    }
}

#[test]
fn point_checks_domains_original_rows_and_integer_cost() {
    let matrix =
        PackedSparse::from_parts(3, vec![N(1), N(1)], vec![0, 1], vec![0, 2], vec![N(2)]).unwrap();
    let offset = 1_i128 << 54;
    let model = Formulation::from_export(
        matrix.into(),
        (b"BCI", &[1, 0, 0], b"XVV"),
        None,
        b"=",
        vec![(1, N(1)), (2, N(0))],
        N(offset),
        None,
    )
    .unwrap();
    let check = |x, y, z, c| {
        Point::new(vec![Some(x), Some(y), z], c)
            .unwrap()
            .validate(&model)
    };
    assert_eq!(check(S(1), S(1), Some(S(0)), S(offset + 1)), Ok(()));
    assert_eq!(check(S(1), S(1), Some(S(0)), Real(offset as f64)), Ok(()));
    assert_eq!(
        check(S(1), S(1), Some(S(0)), S(offset)),
        Err(Violation::Objective)
    );
    assert_eq!(
        check(S(1), S(1), None, S(offset + 1)),
        Err(Violation::Missing(2))
    );
    assert_eq!(
        check(S(1), S(0), Some(S(0)), S(offset)),
        Err(Violation::Row(0))
    );
    assert_eq!(
        check(Real(0.5), Real(1.5), Some(S(0)), S(offset)),
        Err(Violation::Integer(0))
    );
    assert_eq!(
        check(S(2), S(0), Some(S(0)), S(offset)),
        Err(Violation::Bound(0))
    );
}

#[test]
fn exact_equations_preserve_account_and_parameter_axes() {
    let layout = RowLayout::new(&[(1, true, false), (1, false, false)], 2).unwrap();
    let rows =
        ExactRows::new(vec![(vec![], S(2)), (vec![(0, S(-2)), (1, S(1))], S(1))], 2).unwrap();
    let params = ExactRows::new(vec![(vec![(0, S(-1))], S(0)), (vec![], S(0))], 1).unwrap();
    let select = |mode| {
        DeclaredRow::capture(Axis::Exact(&rows), Axis::Exact(&params), &layout, mode).unwrap()
    };
    let accounts = select(RowSelection::Equalities);
    assert_eq!(accounts.len(), 1);
    assert_eq!(
        accounts.into_iter().next().unwrap().account().unwrap(),
        (vec![0, 1], vec![-2., 1.], 1., vec![])
    );
    let domain = select(RowSelection::Parametric);
    assert_eq!(domain.len(), 1);
    assert!(!domain[0].equal);
    assert!(domain[0].decisions.is_empty());
}

#[test]
fn fixed_axes_retain_free_facets_and_restore_full_domain() {
    let axes = FixedAxes::new(&[Some(1.), None, Some(2.)]);
    let matrix = [1., 0., 1., 0., 2., 0.];
    assert!(axes.project(&matrix, 1).is_err());
    assert!(axes.restrict(&matrix, &[-1., 2.], 1e-8).unwrap().is_none());
    let domain = axes.restrict(&matrix, &[0., 2.], 1e-8).unwrap().unwrap();
    assert_eq!(domain.matrix, [2.]);
    let full = axes
        .restore_domain(
            domain,
            AffineMap {
                matrix: matrix.to_vec(),
                offset: vec![3., 2.],
            },
        )
        .unwrap();
    assert_eq!(full.matrix, [0., 2., 0., 1., 0., 1., 0., 2., 0.]);
    assert_eq!(full.offset, [2., 3., 2.]);
}
