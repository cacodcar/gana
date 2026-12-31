//! A half unit lost in a product can change membership and the selected rule.
use gana_core::{restore, AffineMap, Inverse, Number::Real, Pivot, Policy};

const N: f64 = (1 << 26) as f64;
const POINT: [f64; 2] = [N + 0.5, N + 1.5];

#[test]
fn recovered_coordinate_keeps_product_residual() {
    let pivot = Inverse::Pivot(Pivot {
        column: 2,
        weights: vec![(0, Real(N + 1.)), (1, Real(-N))],
        offset: Real(-0.25),
    });
    let values = restore(3, &POINT.map(Real), &[pivot], true).unwrap();
    assert_eq!(values[2], Real(0.25));
}

#[test]
fn half_unit_violation_is_outside_the_domain() {
    let domain = AffineMap {
        matrix: vec![N + 1., -N],
        offset: vec![0.],
    };
    assert!(!domain.contains(&POINT, 1e-7).unwrap());
    assert!(domain.contains(&POINT, 0.5).unwrap());
    assert_eq!(domain.evaluate(&POINT).unwrap(), [0.5]);
}

#[test]
fn policy_compares_the_costs_of_both_feasible_candidates() {
    let domain = || AffineMap {
        matrix: vec![1.],
        offset: vec![1.],
    };
    let rule = |values| AffineMap {
        matrix: vec![0.; 3],
        offset: values,
    };
    let policy = Policy {
        domain: domain(),
        regions: vec![
            (domain(), rule(vec![POINT[0], POINT[1], 0.])),
            (domain(), rule(vec![0., 0., 0.25])),
        ],
        accounts: None,
        costs: vec![N + 1., -N, 1.],
        cost_effects: None,
        constant: 0.,
        maximize: false,
    };
    let point = policy.at(&[0.], 0., 0.).unwrap();
    assert_eq!(point.matches, [0, 1]);
    assert_eq!(point.ties, [1]);
    assert_eq!(point.objective, 0.25);
}

#[test]
fn dependent_account_uses_the_full_sum_of_its_declared_terms() {
    let rows = vec![(vec![3, 2, 1], vec![1., -(N + 1.), -N], 0., vec![])];
    let map = gana_core::PriceMap::accounts(4, vec![(2, 0, 0, 1.)], rows).unwrap();
    let values = map.recover(&[POINT[0], -POINT[1]], &[1.]).unwrap();
    assert_eq!(values[3], 0.5);
}

#[test]
fn parameter_dependent_cost_retains_the_product_residual() {
    let domain = || AffineMap {
        matrix: vec![0.; 2],
        offset: vec![1.],
    };
    let policy = Policy {
        domain: domain(),
        regions: vec![(domain(), domain())],
        accounts: None,
        costs: vec![-0.25],
        cost_effects: Some(vec![N + 1., -N]),
        constant: 0.,
        maximize: false,
    };
    assert_eq!(policy.branch(0, &POINT).unwrap().0, 0.25);
}

#[test]
fn terms_below_a_halfway_case_break_the_tie() {
    let map = AffineMap {
        matrix: vec![1., 1.],
        offset: vec![1.],
    };
    let half = f64::EPSILON * 0.5;
    let small = half * half;
    assert_eq!(map.evaluate(&[half, small]).unwrap(), [1. + f64::EPSILON]);
    assert_eq!(map.evaluate(&[half, -small]).unwrap(), [1.]);
}

#[test]
fn policy_rows_can_cancel_products_larger_than_a_double() {
    let map = AffineMap {
        matrix: vec![1e200, -1e200],
        offset: vec![3.],
    };
    assert_eq!(map.evaluate(&[1e200, 1e200]).unwrap(), [3.]);
}
