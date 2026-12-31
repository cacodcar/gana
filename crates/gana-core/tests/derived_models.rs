//! Independent oracles for the declaration, reduction and solver views.
use gana_core::{
    derived::{
        bound_rows, domain_flags, nonnegative_rows, Axis, ColumnOrder, ColumnView, Families,
        RowLayout,
    },
    Affine, Elimination, ExactRows, Inverse,
    Number::Integer as N,
    PackedSparse, Pivot, RecoveryPlan, Reduction, Row,
    Scalar::Small as S,
    SolverColumns, Term, TransferError, TransferLimits,
};
const INF: f64 = f64::INFINITY;
const NEG: f64 = f64::NEG_INFINITY;
use std::sync::Arc;

#[test]
fn declared_senses_exclude_explicit_nn_from_ordinary_windows() {
    let sets = [
        (2, false, false),
        (1, true, true),
        (3, true, false),
        (1, false, false),
    ];
    let layout = RowLayout::new(&sets, 7).unwrap();
    assert_eq!(
        layout.groups,
        [(2, 3, true), (0, 5, false), (3, 6, false), (1, 7, true)]
    );
    assert_eq!(layout.window(false), (0, 3));
    assert_eq!(layout.window(true), (3, 6));
    assert!(RowLayout::new(&sets, 8).is_err());
    assert_eq!(RowLayout::new(&[], 0).unwrap().window(true), (0, 0));
}

#[test]
fn retained_limits_preserve_fixed_free_and_binary_coordinates() {
    let flags = domain_flags(b"CIB", &[1, 0, 1]);
    assert_eq!(flags, [1, 2, 7]);
    assert_eq!(nonnegative_rows(&flags), [(0, -1., 0.), (2, -1., 0.)]);
    assert_eq!(
        Reduction::declared(&flags),
        (vec![0., NEG, 0.], vec![INF, INF, 1.])
    );
    let (lo, hi) = ([-3., NEG, 1.], [INF, -1., 1.]);
    assert_eq!(
        bound_rows(&lo, &hi).unwrap(),
        [(0, -1., 3.), (1, 1., -1.), (2, -1., -1.), (2, 1., 1.)]
    );
    assert!(bound_rows(&lo, &[]).is_err());
    assert_eq!(Reduction::retained(4, &[2, 0]).unwrap(), [1, 3]);
    assert!(Reduction::retained(4, &[2, 2]).is_err());
    assert_eq!(
        Reduction::select(&lo, &hi, &[2, 1]).unwrap(),
        (vec![1., NEG], vec![1., -1.])
    );
    assert!(Reduction::select(&lo, &hi, &[3]).is_err());
    assert!(Reduction::detailed(8192, 65536, 65536));
    assert!(!Reduction::detailed(8192, 65536, 65537));
}

#[test]
fn binary_intersection_is_discrete_even_with_fractional_lower_bounds() {
    for (lo, hi, expected) in [
        (NEG, INF, (0., 1.)),
        (0.1, 4., (1., 1.)),
        (-1., 0.9, (0., 0.)),
        (0.2, 0.8, (1., 0.)),
    ] {
        assert_eq!(SolverColumns::binary_bounds(lo, hi), expected);
    }
    let columns = SolverColumns::new(b"IB", b"VX").unwrap();
    let (mut lo, mut hi) = columns
        .bounds(b"IB", &[0, 1], Some((&[-2., -2.], &[3., 3.])))
        .unwrap();
    assert_eq!(hi, [3., 3.]);
    columns.intersect_binary(b"IB", &mut lo, &mut hi).unwrap();
    assert_eq!(lo, [0., -2.]);
    assert_eq!(hi, [1., 3.]);
    assert!(!SolverColumns::direct_bounds(b"B", &[1.], &[0.]));
    assert!(SolverColumns::direct_bounds(b"BC", &[1., NEG], &[1., INF]));
    let labels = SolverColumns::prefixes(b"ICBC", [0, 2, 3], false).unwrap();
    assert_eq!(labels, b"V\0XV");
    assert_eq!(
        SolverColumns::new(b"ICBC", &labels).unwrap().selection(),
        Some(vec![2, 3, 0])
    );
    assert!(SolverColumns::prefixes(b"I", [1], false).is_err());
}

#[test]
fn mixed_axes_are_exact_with_distinct_decision_and_theta_keys() {
    let matrix = PackedSparse::from_parts(
        2,
        vec![N(1), N(0), N(9)],
        vec![0, 1, 1],
        vec![0, 2, 3],
        vec![N(-3), N(7)],
    )
    .unwrap();
    let theta = ExactRows::new([(vec![(0, S(i128::MAX))], S(0)), (vec![], S(0))], 1).unwrap();
    let rows = Axis::Packed(&matrix)
        .equations(Some(Axis::Exact(&theta)), &[0, 2])
        .unwrap();
    assert_eq!(rows.len(), 1);
    assert_eq!(rows[&0], (vec![(0, S(1)), (-1, S(-i128::MAX))], S(-3)));
    assert!(Axis::Exact(&theta).equations(None, &[0]).is_err());
}

#[test]
fn column_order_preserves_original_global_row_ids_and_stored_zeros() {
    let matrix = Arc::new(
        PackedSparse::from_parts(
            3,
            vec![N(9), N(0), N(4)],
            vec![0, 1, 0],
            vec![0, 2, 2, 3],
            vec![N(3); 3],
        )
        .unwrap(),
    );
    let view = ColumnView::new(matrix.clone(), vec![2, 0]).unwrap();
    assert_eq!(
        view.entries(0).unwrap().collect::<Vec<_>>(),
        [(2, N(4)), (0, N(9))]
    );
    assert_eq!(view.entries(1).unwrap().collect::<Vec<_>>(), [(0, N(0))]);
    assert_eq!(view.entries(2).unwrap().count(), 0);
    assert!(view.entries(3).is_err());
    assert!(ColumnView::new(matrix, vec![3]).is_err());
    assert!(ColumnOrder::detached(1, 2, 1, vec![0], vec![0, 2, 1], vec![0]).is_err());
    assert!(ColumnOrder::detached(1, 1, 1, vec![1], vec![0, 1], vec![0]).is_err());
}

#[test]
fn leaf_domain_must_contain_its_source() {
    let domains = Families::new(vec![1; 4], vec![0., 1., 0., 4.], vec![9., 8., 0., 4.]).unwrap();
    let batch = Affine::new(vec![Row {
        terms: vec![
            Term {
                owner: 0,
                member: 0,
                column: 0,
                coefficient: N(-1),
            },
            Term {
                owner: 1,
                member: 0,
                column: 1,
                coefficient: N(1),
            },
        ],
        offset: N(0),
    }]);
    assert!(domains.alias((0, 1), (1, 2), &batch));
    assert!(!domains.alias((1, 2), (0, 1), &batch));
    assert!(!domains.alias((0, 1), (1, 3), &batch));
    assert!(domains.fixed(2, 3, true));
    assert!(!domains.fixed(3, 4, true));
    assert!(domains.fixed(3, 4, false));
    assert_eq!(
        domains.project(&[(0, 1), (2, 4)]).unwrap(),
        (vec![1.], vec![8.])
    );
    assert!(domains.project(&[(0, 2), (1, 3)]).is_err());
}

#[test]
fn recovery_binds_exact_equations_to_one_revision() {
    let rules = vec![Inverse::Pivot(Pivot {
        column: 0,
        offset: S(8),
        weights: vec![(1, S(-1))],
    })];
    let plan = RecoveryPlan::new("accepted".into(), 2, rules.clone());
    assert!(plan.matches("accepted", 2, &rules));
    assert!(!plan.matches("accepted", 2, &[]));
    assert!(!plan.matches("accepted", 3, &rules));
    assert!(plan.recover("edited", &[S(3)], true).is_err());
    assert_eq!(
        plan.recover("accepted", &[S(3)], true).unwrap(),
        [S(5), S(3)]
    );
}

#[test]
fn only_verified_theta_multipliers_remove_an_inequality() {
    let rows = [
        (0, (vec![(0, S(1))], S(3))),
        (1, (vec![(-1, S(-1))], S(2))),
        (2, (vec![(0, S(1)), (-1, S(-1))], S(5))),
    ];
    for valid in [false, true] {
        let mut plan = Elimination {
            lower: vec![NEG; 2],
            upper: vec![INF; 2],
            ..Default::default()
        };
        plan.certify_exact(rows.clone().into(), &Default::default(), 1, |i, lp| {
            if i != 2 {
                return None;
            }
            assert_eq!(lp.target, [1., -1.]);
            Some(vec![1., if valid { 1. } else { 0. }])
        });
        assert_eq!(plan.removed.contains_key(&2), valid);
        assert_eq!(plan.certificates.contains_key(&2), valid);
    }
}

#[test]
fn transfer_cutoffs_are_exclusive_and_ignore_exact_zeros() {
    let limits = TransferLimits {
        small: 1e-8,
        large: 1e12,
        bound: 1e16,
        cost: 1e15,
    };
    for sign in [-1., 1.] {
        assert_eq!(
            limits.validate(
                [NEG, INF, sign * limits.bound.next_down()],
                [sign * limits.cost.next_down()],
                [
                    0.,
                    -0.,
                    sign * limits.small.next_up(),
                    sign * limits.large.next_down()
                ]
            ),
            Ok(2)
        );
        assert_eq!(
            limits.validate([sign * limits.bound], [], []),
            Err(TransferError::Bound)
        );
        assert_eq!(
            limits.validate([], [sign * limits.cost], []),
            Err(TransferError::Cost)
        );
        assert_eq!(
            limits.validate([], [], [sign * limits.small]),
            Err(TransferError::Small)
        );
        assert_eq!(
            limits.validate([], [], [sign * limits.large]),
            Err(TransferError::Large)
        );
    }
    assert_eq!(
        limits.validate([f64::NAN], [], []),
        Err(TransferError::Bound)
    );
}
