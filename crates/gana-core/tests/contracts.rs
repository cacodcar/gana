//! Independent numeric checks for the indexed Python contracts. No interpreter
//! or optimizer participates in these assertions.

use gana_core::{
    Affine, AlgebraError, Arithmetic, Coordinates, DecisionDomain, Effect, Model,
    Number::Integer as I, ObjectiveSense, Payload, Sense,
};

const POSITIVE: DecisionDomain = DecisionDomain {
    nonnegative: true,
    integer: false,
    binary: false,
};

/// I01-I06, V01, V03, V05. Label tokens are intentionally out of order.
/// A shifted selection pads its own endpoints, even after its owner grows.
#[test]
fn reordered_windows_retain_membership_and_global_columns() {
    let keys = Coordinates::numbered(vec![vec![8, 3, 6]], 4, |i| i).unwrap();
    let selected = keys.take(vec![2, 0]).unwrap();
    assert_eq!(selected.values().unwrap(), [6, 4]);
    assert!(keys.append(vec![vec![9], vec![3]], vec![15, 16]).is_err());
    assert!(keys.lookup(&[9]).is_err());
    keys.append(vec![vec![9]], vec![15]).unwrap();
    assert_eq!(keys.values().unwrap(), [4, 5, 6, 15]);
    assert!(selected.lookup(&[9]).is_err());
    let lag = selected
        .window(vec![vec![None, Some(6)]], |i| *i)
        .unwrap()
        .unwrap();
    assert!(lag.matrix(0).unwrap().is_empty());
    assert_eq!(lag.matrix(1).unwrap(), [(6, I(1))]);
    let product = Coordinates::numbered(vec![vec![8, 3], vec![8, 3]], 0, |i| i).unwrap();
    assert_eq!(product.lookup(&[3, 8]).unwrap(), 2);
    assert_eq!(product.lookup(&[8, 3]).unwrap(), 1);
}

/// P01-P05, P07. Compare Euclidean division and quantifiers on selected
/// occurrences, then mutate the owner and check both snapshots.
#[test]
fn repeated_parameter_occurrences_keep_their_version() {
    let owner = Payload::new(vec![0., 7., -5.]);
    let prices = owner.all().unwrap().take(vec![2, 1, 2]).unwrap();
    let factor = Payload::new(vec![3.]).all().unwrap();
    assert_eq!(
        prices.calculate(Arithmetic::Floor, &factor).unwrap(),
        [-2., 2., -2.]
    );
    assert_eq!(
        prices.calculate(Arithmetic::Modulo, &factor).unwrap(),
        [1.; 3]
    );
    assert!(prices.predicate(&factor, "lt", true).unwrap());
    assert!(!prices.predicate(&factor, "lt", false).unwrap());
    assert_eq!(prices.signs().unwrap(), [2, 0, 1]);
    assert!(owner.set_numbers(&[1, 4], vec![5., 6.]).is_err());
    assert_eq!(owner.all().unwrap().values().unwrap(), [0., 7., -5.]);
    owner.set_numbers(&[2, 1], vec![3., 0.]).unwrap();
    assert_eq!(owner.signs().unwrap(), [0, 2, 1]);
    assert_eq!(prices.values().unwrap(), [-5., 7., -5.]);
}

/// P05, F02, S01, S03, S04. Build weight[hour] * (x + 1) for one of
/// the 63 nonempty subsets of a three-site, two-hour product.
fn weighted(mask: usize, transposed: bool) -> (Vec<(usize, usize)>, Affine) {
    let mut pairs: Vec<_> = (0..6)
        .filter(|i| mask & (1 << i) != 0)
        .map(|i| (i / 2, i % 2))
        .collect();
    if transposed {
        pairs.sort_by_key(|&(s, h)| (h, s));
    }
    let keys = pairs
        .iter()
        .map(|&(s, h)| if transposed { vec![h, s] } else { vec![s, h] })
        .collect();
    let grid = Coordinates::new(keys, (0..pairs.len()).collect()).unwrap();
    let axis = usize::from(!transposed);
    let hours = grid.project(&[axis], vec![vec![0], vec![1]]).unwrap();
    let terms = grid
        .indexed_variables(|x| *x)
        .unwrap()
        .combine(&Affine::constants(vec![I(1)]), (&[0], &[]), "add")
        .unwrap()
        .scale_indexed(&Affine::constants(vec![I(2), I(5)]), &[(1, hours)])
        .unwrap();
    let groups = grid
        .group_axis(axis)
        .unwrap()
        .ordered(&[(0, 0), (1, 1), (2, 2)].into());
    (pairs, terms.sum_promoted(Some(&groups.rows), true).unwrap())
}

#[test]
fn sparse_groups_charge_an_offset_for_each_present_hour() {
    for transposed in [false, true] {
        for mask in 1..64 {
            let (pairs, sums) = weighted(mask, transposed);
            let mut expected = 0;
            for site in 0..3 {
                let costs: Vec<_> = pairs
                    .iter()
                    .enumerate()
                    .filter(|(_, (s, _))| *s == site)
                    .map(|(column, &(_, hour))| (column, I([2, 5][hour])))
                    .collect();
                if costs.is_empty() {
                    continue;
                }
                let flags = (mask >> (2 * site)) & 3;
                let charge = [0, 2, 5, 7][flags];
                assert_eq!(sums.matrix(expected).unwrap(), costs);
                assert_eq!(sums.value(expected).unwrap().offset, I(charge));
                expected += 1;
            }
            assert_eq!(sums.len(), expected);
        }
    }
}

/// S02, F03-F04. Summing an origin and destination with the same labels
/// must distinguish the two roles, including repeated variable occurrences.
#[test]
fn repeated_axis_is_selected_by_position() {
    let x = Affine::consecutive(0, 0, 4).unwrap();
    let twice = x.combine(&x, (&[0], &[0]), "add").unwrap();
    let incoming = twice.sum_axis(&[2, 2], 0).unwrap();
    let outgoing = twice.sum_axis(&[2, 2], 1).unwrap();
    assert_eq!(incoming.matrix(1).unwrap(), [(1, I(2)), (3, I(2))]);
    assert_eq!(outgoing.matrix(1).unwrap(), [(2, I(2)), (3, I(2))]);
    assert_eq!(incoming.value(1).unwrap().terms.len(), 4);
    assert_eq!(x.matrix(1).unwrap(), [(1, I(1))]);
}

/// C01-C04, F01, V04. Negative factors preserve upper-bound form but
/// preserve the actual multiplier for equalities. Division by zero differs
/// from trying to multiply a relation by zero.
#[test]
fn relation_scaling_preserves_the_feasible_set() {
    let x = Affine::consecutive(0, 0, 1).unwrap();
    assert!(matches!(
        x.combine(&x, (&[0], &[0]), "mul"),
        Err(AlgebraError::Nonlinear)
    ));
    let first = x.with_offsets(vec![I(-4)]).unwrap();
    let second = x.with_offsets(vec![I(-3)]).unwrap();
    let difference = first.combine(&second, (&[0], &[0]), "sub").unwrap();
    assert_eq!(difference.value(0).unwrap().offset, I(-1));
    assert_eq!(difference.value(0).unwrap().terms.len(), 2);
    for divide in [false, true] {
        let zero = Affine::constants(vec![I(0)]).relation_factors(1, &[], true, divide);
        let error = if divide {
            AlgebraError::ZeroDivisor
        } else {
            AlgebraError::InvalidScale
        };
        assert_eq!(zero.unwrap_err(), error);
        for inequality in [true, false] {
            for k in [-2, -1, 1, 2] {
                let scales = Affine::constants(vec![I(k)])
                    .relation_factors(1, &[], inequality, divide)
                    .unwrap();
                let result = first.combine(&scales, (&[0], &[]), "mul").unwrap();
                let row = result.value(0).unwrap();
                let slope = row.terms[0].coefficient.real();
                assert_eq!(slope * 4. + row.offset.real(), 0.);
                assert_eq!(slope > 0., inequality || k > 0);
                assert_eq!(
                    slope.abs(),
                    if divide {
                        1. / (k as f64).abs()
                    } else {
                        (k as f64).abs()
                    }
                );
            }
        }
    }
}

/// T01-T05, O01, M02. The terms of 2x-y+x+k <= t+7-s deliberately
/// repeat x. Fix the two independent axes to s=3 and t=-2.
fn check_orders(reverse_x: bool, reverse_t: bool, k: i128, sense: ObjectiveSense) {
    let mut model = Model::default();
    let free = DecisionDomain {
        nonnegative: false,
        ..POSITIVE
    };
    let first = model
        .decision(1, if reverse_x { free } else { POSITIVE })
        .unwrap();
    let second = model
        .decision(1, if reverse_x { POSITIVE } else { free })
        .unwrap();
    let (x, y) = if reverse_x {
        (&second, &first)
    } else {
        (&first, &second)
    };
    let (a, b) = (x.values().unwrap(), y.values().unwrap());
    let twice = a.combine(&a, (&[0], &[0]), "add").unwrap();
    let residual = twice
        .combine(&b, (&[0], &[1]), "sub")
        .unwrap()
        .combine(&a, (&[0, 1], &[0]), "add")
        .unwrap()
        .with_offsets(vec![I(k - 7)])
        .unwrap();
    let cap = model
        .constraint(residual, &[x, y], Sense::LessEqual)
        .unwrap();
    let goal = b
        .combine(&Affine::constants(vec![I(4)]), (&[0], &[]), "mul")
        .unwrap()
        .combine(&a, (&[1], &[0]), "sub")
        .unwrap()
        .with_offsets(vec![I(k)])
        .unwrap();
    model.objective(goal, &[x, y], sense).unwrap();
    let s = usize::from(reverse_t);
    let mut domain = vec![(1., 4.), (-2., 3.)];
    let mut point = [I(3), I(-2)];
    domain.swap(0, s);
    point.swap(0, s);
    let rhs = Effect::Rhs(&cap, 0);
    let family = model
        .parametric(domain, &[(rhs, s, I(-1)), (rhs, 1 - s, I(1))])
        .unwrap();
    let inputs = family.at(&point).unwrap().inputs().unwrap();
    let primal = if reverse_x { [5., 2.] } else { [2., 5.] };
    assert_eq!(inputs.rows.upper, [2. - k as f64]);
    assert_eq!(inputs.rows.value, [3., -1.]);
    let col = i32::from(reverse_x);
    assert_eq!(inputs.rows.index, [col, 1 - col]);
    assert_eq!(inputs.sense, sense);
    assert_eq!(inputs.value(&primal).unwrap(), 18. + k as f64);
    point[s] = I(5);
    assert!(family.at(&point).is_err());
}

#[test]
fn reordering_decisions_and_uncertainty_preserves_offset_and_values() {
    for reverse_x in [false, true] {
        for reverse_t in [false, true] {
            for k in [-5, 0, 7] {
                for sense in [ObjectiveSense::Minimize, ObjectiveSense::Maximize] {
                    check_orders(reverse_x, reverse_t, k, sense);
                }
            }
        }
    }
}
