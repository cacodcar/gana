//! Exercise the native solver, price projection and feasibility boundaries.
use gana_core::{
    AffineMap, EqualityRegion, EqualitySystem, ObjectiveSense, PriceMap, SolverInputs, SolverRows,
};

const N: f64 = (1 << 26) as f64;
const POINT: [f64; 2] = [N + 0.5, N + 1.5];

fn map(matrix: &[f64], offset: &[f64]) -> AffineMap {
    AffineMap {
        matrix: matrix.to_vec(),
        offset: offset.to_vec(),
    }
}

#[test]
fn solver_cost_includes_the_exact_residual_and_offset() {
    let inputs = SolverInputs {
        rows: SolverRows {
            start: vec![0],
            index: vec![],
            value: vec![],
            lower: vec![],
            upper: vec![],
        },
        lower: vec![0.; 2],
        upper: vec![1e9; 2],
        integer: vec![false; 2],
        cost: vec![N + 1., -N],
        offset: -0.25,
        sense: ObjectiveSense::Minimize,
    };
    assert_eq!(inputs.value(&POINT).unwrap(), 0.25);
}

#[test]
fn substituted_facet_excludes_an_infeasible_point() {
    // x = (N + 0.5)t, y = (N + 1.5)t. The last row is t/2 <= 1.
    let equations = EqualitySystem {
        a: vec![1., 0., 0., 1., N + 1., -N],
        b: vec![0., 0., 1.],
        f: vec![POINT[0], POINT[1], 0.],
        equalities: vec![0, 1],
    };
    let region = EqualityRegion::recover(
        1,
        &equations,
        &equations,
        &map(&[0., 0.], &[1., 1.]),
        map(&[1.], &[4.]),
    )
    .unwrap();
    assert!(region.accepts(&[2.]));
    assert!(!region.accepts(&[3.]));
    assert_eq!(region.domain.matrix, [1., 0.5]);
}

#[test]
fn witness_check_does_not_lose_a_half_unit_violation() {
    let row = EqualitySystem {
        a: vec![1.],
        b: vec![0.],
        f: vec![0., 0.],
        equalities: vec![0],
    };
    let region = EqualityRegion::recover(
        2,
        &row,
        &row,
        &map(&[0., 0.], &[1.]),
        map(&[N + 1., -N], &[0.]),
    )
    .unwrap();
    assert!(!region.accepts(&POINT));
}

#[test]
fn dependent_cost_accounts_preserve_the_residual() {
    let prices = PriceMap::accounts(
        4,
        vec![(1, 0, 0, 1.)],
        vec![
            (vec![2, 1], vec![1., -POINT[0]], 0., vec![]),
            (vec![3, 1], vec![1., -POINT[1]], 0., vec![]),
        ],
    )
    .unwrap();
    let (_, effects) = prices.parts(&[0., 0., N + 1., -N], 4).unwrap();
    assert_eq!(effects, [0.5]);
}
