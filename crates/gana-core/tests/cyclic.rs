//! Independent inventory equations and boundary cases for ordered axes.
use gana_core::axes::{
    shift_key_count, source_position,
    Step::{Cyclic, Padded},
};
use gana_core::{Affine, DecisionDomain, Model, Number::Integer as I, ObjectiveSense, Sense};
use std::collections::BTreeSet;

#[test]
fn each_site_closes_its_own_cycle_before_solver_transfer() {
    let domain = DecisionDomain {
        nonnegative: true,
        integer: false,
        binary: false,
    };
    let mut model = Model::default();
    let stock = model.decision(6, domain).unwrap();
    let made = model.decision(3, domain).unwrap();
    let now = stock.values().unwrap();
    let prior = now
        .shift_window(&[2, 3], &[vec![], vec![Cyclic(-1)]])
        .unwrap();
    let input = made
        .values()
        .unwrap()
        .expand_axis(2, &[(1, 2), (2, 3)])
        .unwrap()
        .unwrap();
    let available = prior.combine(&input, (&[0], &[1]), "add").unwrap();
    let rows = now
        .combine(&available, (&[0], &[0, 1]), "sub")
        .unwrap()
        .with_offsets(vec![I(1), I(0), I(0), I(0), I(0), I(1)])
        .unwrap();
    model
        .constraint(rows, &[&stock, &made], Sense::Equal)
        .unwrap();
    model
        .objective(
            now.sum_axis(&[6], 0).unwrap(),
            &[&stock],
            ObjectiveSense::Minimize,
        )
        .unwrap();
    let solver = model.compile().unwrap().inputs().unwrap();
    let rows = solver.rows;
    assert_eq!(rows.lower, [-1., 0., 0., 0., 0., -1.]);
    assert_eq!(rows.lower, rows.upper);
    for (i, (previous, shared)) in [(2, 6), (0, 7), (1, 8), (5, 6), (3, 7), (4, 8)]
        .into_iter()
        .enumerate()
    {
        let values = (rows.start[i] as usize..rows.start[i + 1] as usize)
            .map(|j| (rows.index[j] as usize, rows.value[j]))
            .collect::<Vec<_>>();
        assert_eq!(values.len(), 3);
        assert!(values.contains(&(i, 1.)));
        assert!(values.contains(&(previous, -1.)));
        assert!(values.contains(&(shared, -1.)));
    }
}

#[test]
fn mixed_boundaries_match_explicit_vector_rotations() {
    for width in 0..=7 {
        let steps = [Cyclic(-5), Padded(-2), Cyclic(1), Padded(1), Cyclic(8)];
        for a in steps {
            for b in steps {
                for c in steps {
                    let chain = [a, b, c];
                    let mut expected: Vec<_> = (0..width).map(Some).collect();
                    for step in chain.iter().rev() {
                        let before = expected.clone();
                        expected = (0..width)
                            .map(|i| match step {
                                Cyclic(n) => {
                                    before[(i as isize + n).rem_euclid(width as isize) as usize]
                                }
                                Padded(n) => {
                                    before.get((i as isize + n) as usize).copied().flatten()
                                }
                            })
                            .collect();
                    }
                    let actual: Vec<_> = (0..width)
                        .map(|i| source_position(i, width, &chain))
                        .collect();
                    assert_eq!(expected, actual);
                    assert_eq!(
                        shift_key_count(width, &chain),
                        expected.iter().collect::<BTreeSet<_>>().len()
                    );
                    assert_eq!(source_position(width, width, &chain), None);
                }
            }
        }
    }
}

#[test]
fn independent_lead_and_lag_do_not_flatten_the_product() {
    let x = Affine::consecutive(0, 10, 6).unwrap();
    let shifted = x
        .shift_window(&[2, 3], &[vec![Cyclic(1)], vec![Cyclic(-1)]])
        .unwrap();
    for (row, col) in [15, 13, 14, 12, 10, 11].into_iter().enumerate() {
        assert_eq!(shifted.matrix(row).unwrap(), [(col, I(1))]);
    }
    assert_eq!(source_position(0, 1, &[Cyclic(isize::MIN)]), Some(0));
    assert_eq!(
        source_position(usize::MAX - 1, usize::MAX, &[Cyclic(1)]),
        Some(0)
    );
    assert_eq!(source_position(0, 0, &[Cyclic(-1)]), None);
}
