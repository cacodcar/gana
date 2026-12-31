//! Compare independent coefficient units and preserve original positions.
use gana_core::{ExactRows, Formulation, Number::Integer as N, PackedSparse, Scalar::Small as S};

#[test]
fn omitted_rows_and_negative_coefficients_are_measured() {
    let matrix = PackedSparse::from_parts(
        3,
        vec![N(-1_000_000_000), N(0), N(-1)],
        vec![0, 1, 2],
        vec![0, 2, 3],
        vec![N(0), N(1)],
    )
    .unwrap();
    let model = Formulation::from_export(
        matrix.into(),
        (b"CCC", &[1, 1, 1], b"VVV"),
        Some(vec![1]),
        b"<",
        vec![(0, N(-2)), (2, N(2_000_000_000))],
        N(9),
        None,
    )
    .unwrap();
    assert_eq!(
        model.scaling(),
        (Some((1., 1, 1e9, 0)), Some((2., 0, 2e9, 2)))
    );
}

#[test]
fn uniform_rescaling_and_zero_costs_do_not_create_a_spread() {
    let rows = ExactRows::new(
        vec![(vec![(0, S(2)), (1, S(1_999_999_999))], S(1_i128 << 100))],
        2,
    )
    .unwrap();
    assert_eq!(
        rows.scaling(&[(0, S(0)), (1, S(1_i128 << 100))]),
        (None, None)
    );
    let empty = ExactRows::new(vec![], 2).unwrap();
    assert_eq!(empty.scaling(&[]), (None, None));
}

#[test]
fn exact_ranges_keep_the_first_position_on_ties() {
    let n = 1_i128 << 100;
    let rows = ExactRows::new(
        vec![(vec![(0, S(-n))], S(0)), (vec![(0, S(n)), (1, S(1))], S(1))],
        2,
    )
    .unwrap();
    assert_eq!(
        rows.scaling(&[(0, S(1)), (1, S(-n))]),
        (Some((1., 1, n as f64, 0)), Some((1., 0, n as f64, 1)))
    );
}

#[test]
fn decimal_threshold_does_not_round_down_on_division() {
    let rows = ExactRows::new(vec![], 2).unwrap();
    let costs = [(0, gana_core::Scalar::Real(1e-9)), (1, S(1))];
    assert_eq!(rows.scaling(&costs).1, Some((1e-9, 0, 1., 1)));
}
