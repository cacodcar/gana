//! Separate the largest residual from the largest one above local roundoff.
use gana_core::{
    solution::Point,
    Formulation,
    Number::Integer as N,
    PackedSparse,
    Scalar::{Real, Small as S},
};

#[test]
fn a_tighter_primal_setting_still_reports_the_larger_balance() {
    let matrix = PackedSparse::from_parts(
        3,
        vec![N(1), N(-1), N(1), N(1)],
        vec![0, 0, 1, 2],
        vec![0, 1, 4],
        vec![N(0), N(0)],
    )
    .unwrap();
    let model = Formulation::from_export(
        matrix.into(),
        (b"CCC", &[1, 1, 1], b"VVV"),
        None,
        b"==",
        vec![],
        N(0),
        None,
    )
    .unwrap();
    let point = Point::new(
        vec![
            Some(Real(2_f64.powi(-27))),
            Some(Real(2_f64.powi(28))),
            Some(Real(-2_f64.powi(28) + 2_f64.powi(-25))),
        ],
        S(0),
    )
    .unwrap();
    let full = point.diagnostics(&model).unwrap();
    assert_eq!(full.row.index, Some(1));
    assert_eq!(full.row.value, 2_f64.powi(-25) - 2_f64.powi(-27));
    assert_eq!(full.for_warning(1e-7).row.index, Some(0));
    let strict = point.diagnostics(&model).unwrap().for_warning(1e-10);
    assert_eq!(strict.row.index, Some(1));
    assert_eq!(strict.scaled_row.index, Some(0));
}
