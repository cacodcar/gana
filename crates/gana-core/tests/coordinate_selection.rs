//! Coordinate decisions shared by scalar reads, batches and interval transforms.
use gana_core::axes::{
    match_axes, product_projection, projection_at, projection_rows, set_members, shared_target,
    shifted, shifted_key_count, Axis::Ordered, SetOperation::*, Side,
};
use gana_core::{
    Affine, AlgebraError, Coordinates, Number::Integer, Scalar, StorageError, WindowSlot::*,
};
use std::collections::HashSet;

#[test]
fn named_factors_follow_each_original_column() {
    // Inputs by hour then site, outputs by site then hour.
    let slots = match_axes(&[(2, 2), (1, 1)], &[(1, 1), (2, 2)])
        .unwrap()
        .unwrap();
    let orders = [Ordered(2, 3), Ordered(1, 2)];
    let columns = [Ordered(1, 2), Ordered(2, 3)];
    let plan = product_projection(&orders, &columns, &slots, false)
        .unwrap()
        .unwrap();
    let data = Affine::constants((1..=6).map(Integer).collect());
    let theta = Affine::consecutive(0, 10, 6).unwrap();
    let scaled = theta.scale_indexed(&data, &plan).unwrap();
    let expected = [1, 3, 5, 2, 4, 6];
    let rows = projection_rows(&plan, 6).unwrap();
    for (i, factor) in expected.into_iter().enumerate() {
        assert_eq!(scaled.matrix(i).unwrap(), vec![(10 + i, Integer(factor))]);
        assert_eq!(projection_at(&plan, i).unwrap(), rows[i]);
        assert_eq!(rows[i] as i128 + 1, factor);
    }
    assert_eq!(projection_at(&[], 0), Err(AlgebraError::Shape));

    let intervals = vec![(Scalar::Small(1), Scalar::Small(2)); 6];
    let factors = [1., -2., 3., -4., 5., -6.];
    for divide in [false, true] {
        let transformed =
            Scalar::scale_intervals(intervals.clone(), &factors, &plan, divide).unwrap();
        for (pair, d) in transformed.iter().zip([1., 3., 5., -2., -4., -6.]) {
            let (lo, hi) = if d > 0. { (1., 2.) } else { (2., 1.) };
            let apply = |x: f64| Scalar::Real(if divide { x / d } else { x * d });
            assert_eq!(*pair, (apply(lo), apply(hi)));
        }
    }
    assert_eq!(
        Scalar::scale_intervals(intervals, &[1.], &plan, false),
        Err(AlgebraError::Index)
    );
}

#[test]
fn shift_key_count_includes_only_one_shared_gap() {
    for n in 0..=9 {
        for first in -11..=11 {
            for second in -11..=11 {
                let steps = [first, second];
                let mut keys = HashSet::new();
                for i in 0..n {
                    let mut source = Some(i as isize);
                    for delta in steps {
                        source = source
                            .map(|s| s + delta)
                            .filter(|s| (0..n as isize).contains(s));
                    }
                    let expected = source.map(|s| s as usize);
                    assert_eq!(shifted(i, n, &steps), expected);
                    keys.insert(expected);
                }
                assert_eq!(shifted_key_count(n, &steps), keys.len());
            }
        }
    }
    assert_eq!(shifted_key_count(100, &[isize::MAX, isize::MIN]), 1);
}

#[test]
fn sparse_occurrences_distinguish_absence_from_padding_after_growth() {
    let table = Coordinates::new(vec![vec![1], vec![2]], vec![41, 53]).unwrap();
    let slots = vec![vec![None, Some(2), Some(3), Some(2), Some(1)]];
    let window = table.selection_window(slots.clone()).unwrap();
    table.append(vec![vec![3]], vec![67]).unwrap();
    for (i, slot) in [Padding, Member(1), Missing, Member(1), Member(0)]
        .into_iter()
        .enumerate()
    {
        assert_eq!(window.at(i), Ok(slot));
    }
    assert_eq!(window.at(5), Err(StorageError::Index));
    assert_eq!(table.selection_window(slots).unwrap().at(2), Ok(Member(2)));
    assert_eq!(
        table.selection_window(vec![vec![]]).unwrap().at(0),
        Err(StorageError::Index)
    );
}

#[test]
fn shared_roles_do_not_confuse_positional_slices_and_permutations() {
    assert_eq!(shared_target(&[1, 2], &[2, 1], true), Some(Side::Right));
    assert_eq!(shared_target(&[1, 2], &[2, 1], false), Some(Side::Left));
    assert_eq!(shared_target(&[1, 2], &[1, 3], true), None);
    assert_eq!(shared_target(&[1], &[1, 2], false), Some(Side::Right));
    assert_eq!(shared_target(&[1, 1, 2], &[2, 2, 1], true), None);
}

#[test]
fn set_order_uses_the_first_slot_and_last_representative() {
    let a = [4, 2, 4, 5];
    let b = [2, 7, 3, 7];
    assert_eq!(set_members(&a, &b, Union), [2, 1, 3, 7, 6]);
    assert_eq!(set_members(&a, &b, Intersection), [1]);
    assert_eq!(set_members(&a, &b, Difference), [2, 3]);
    assert_eq!(set_members(&a, &b, SymmetricDifference), [2, 3, 7, 6]);
}
