//! A diagnostic is a measurement, independent of the admission threshold.
use gana_core::{
    derived::RowLayout,
    solution::{Point, Violation},
    ExactRows, Formulation,
    Number::Integer as N,
    PackedSparse,
    Scalar::{Real, Small as S},
};

#[test]
fn declared_violations_are_independent_of_solver_selection() {
    let rows = PackedSparse::from_parts(
        2,
        vec![N(8), N(1)],
        vec![0, 1],
        vec![0, 1, 2],
        vec![N(6), N(1)],
    )
    .unwrap();
    let model = Formulation::from_export(
        rows.into(),
        (b"BC", &[1, 0], b"XV"),
        Some(vec![1]),
        b"=",
        vec![(1, N(3))],
        N(-1),
        None,
    )
    .unwrap();
    let point = Point::new(vec![Some(Real(1.25)), Some(S(-1))], S(0)).unwrap();
    let report = point.diagnostics(&model).unwrap();
    assert_eq!((report.row.value, report.row.index), (4., Some(0)));
    assert_eq!(
        (report.scaled_row.value, report.scaled_row.index),
        (2., Some(1))
    );
    assert_eq!(
        (report.integer.value, report.integer.index),
        (0.25, Some(0))
    );
    assert_eq!((report.bound.value, report.bound.index), (0.25, Some(0)));
    assert_eq!(report.objective.to_integer(), (-4).into());
    assert_eq!(report.objective_error, 4.);
    assert_eq!(point.validate(&model), Err(Violation::Integer(0)));
}

#[test]
fn exact_measurements_keep_large_integer_differences_and_bounds() {
    let wide = 1_i128 << 100;
    let rows = ExactRows::new(vec![(vec![(0, S(wide))], S(wide - 1))], 1).unwrap();
    let layout = RowLayout::new(&[(1, false, false)], 1).unwrap();
    let point = Point::new(vec![Some(S(1))], S(0)).unwrap();
    let report = point
        .diagnostics_exact(
            &rows,
            &layout,
            &[0],
            Some((&[-1.], &[0.5])),
            (vec![(0, S(wide))], S(3 - wide)),
        )
        .unwrap();
    assert_eq!(report.row.value, 1.);
    assert_eq!(report.scaled_row.value, 2_f64.powi(-100));
    assert_eq!(report.bound.value, 0.5);
    assert_eq!(report.objective.to_integer(), 3.into());
    assert_eq!(report.objective_error, 3.);
}

#[test]
fn constant_rows_and_omissions_have_no_artificial_scale() {
    let rows = ExactRows::new(vec![(vec![], S(-5)), (vec![], S(99))], 1).unwrap();
    let layout = RowLayout::new(&[(2, true, false)], 2).unwrap();
    let point = Point::new(vec![None], S(0)).unwrap();
    let report = point
        .diagnostics_exact(&rows, &layout, &[1], None, (vec![], S(0)))
        .unwrap();
    assert_eq!(report.row, report.scaled_row);
    assert_eq!(report.row.value, 5.);
    assert_eq!(report.bound.index, None);
    assert_eq!(
        point.diagnostics_exact(&rows, &layout, &[1], None, (vec![(0, S(1))], S(0))),
        Err(Violation::Missing(0))
    );
    assert_eq!(
        point.diagnostics_exact(&rows, &layout, &[], None, (vec![], S(0))),
        Err(Violation::Shape)
    );
}

#[test]
fn wide_values_are_compared_before_rounding() {
    let n = 1_i128 << 54;
    let matrix = ExactRows::new(vec![], 1).unwrap();
    let layout = RowLayout::new(&[], 0).unwrap();
    for delta in [-1, 0, 1] {
        let point = Point::new(vec![Some(S(n + delta))], Real(n as f64)).unwrap();
        let bound = [n as f64];
        let report = point
            .diagnostics_exact(
                &matrix,
                &layout,
                &[0],
                Some((&bound, &bound)),
                (vec![(0, S(1))], S(0)),
            )
            .unwrap();
        assert_eq!(report.objective_error, delta.abs() as f64);
        assert_eq!(report.bound.value, delta.abs() as f64);
        assert_eq!(report.objective.to_integer(), (n + delta).into());
    }
}
