//! Exact orientation and price revisions independent of the solver adapter.
use gana_core::{
    collect_columns, Operand, PriceError, RegisteredModel,
    Scalar::{Integer, Small},
};
use num_bigint::BigInt;

#[test]
fn integral_sign_preserves_cancellation_outside_packed_storage() {
    let n: BigInt = BigInt::from(1) << 160;
    let row = Operand::Row(vec![Integer(&n + 1), Integer(-n)], Small(-5), vec![]);
    let (signed, rhs, _) = Operand::Parameter(Small(-1)).combine(row, "mul").unwrap();
    let grouped = collect_columns(signed.into_iter().map(|a| (0, a)).collect()).unwrap();
    assert_eq!(grouped.len(), 1);
    assert!(grouped[0].1.equivalent(&Small(-1)));
    assert_eq!(rhs, Small(5));
}

#[test]
fn identical_accounts_do_not_change_the_solve_revision() {
    let mut model = RegisteredModel::default();
    let axes = (&[5, 3, 5][..], &[1, 0, 1][..], &[6][..]);
    let prices = model.register_prices(0, axes, 2., &[]).unwrap();
    assert_eq!(prices, [(5, 1, 6, 2.), (3, 0, 6, 2.)]);
    assert_eq!(model.generation(), 1);
    assert!(model
        .register_prices(1, axes, 2., &prices)
        .unwrap()
        .is_empty());
    assert_eq!(
        model.register_prices(0, axes, 2., &prices),
        Err(PriceError::Stale)
    );
    assert_eq!(model.generation(), 1);
}

#[test]
fn conflicting_last_price_leaves_every_binding_pending() {
    let mut model = RegisteredModel::default();
    let axes = (&[4, 3][..], &[1, 0][..], &[2, 1][..]);
    assert_eq!(
        model.register_prices(0, axes, 1., &[(3, 0, 1, 2.)]),
        Err(PriceError::Conflict)
    );
    assert_eq!(
        model.register_prices(0, axes, f64::INFINITY, &[]),
        Err(PriceError::Nonfinite)
    );
    assert_eq!(
        model.register_prices(0, (&[1], &[0], &[]), 1., &[]),
        Err(PriceError::Dimensions)
    );
    assert_eq!(
        model.register_prices(0, (&[4, 4], &[1, 0], &[1]), 1., &[]),
        Err(PriceError::Conflict)
    );
    assert_eq!(model.generation(), 0);
    assert_eq!(
        model.register_prices(0, axes, 1., &[]).unwrap(),
        [(4, 1, 2, 1.), (3, 0, 1, 1.)]
    );
    assert_eq!(model.generation(), 1);
}
