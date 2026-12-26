//! Model the source as grade-hour and the output as site-hour-grade.
use gana_core::axes::{match_axes, product_digits, reduction_axis, Axis::*};
use gana_core::{Affine, AlgebraError, Number::Integer as I};

#[test]
fn reordered_source_and_factor_follow_current_hour() {
    let output = [(1, 2), (2, 3), (3, 2)];
    let source = [(3, 2), (2, 3)];
    let made = Affine::consecutive(0, 12, 6).unwrap();
    let expanded = made.expand_axes(&source, &output).unwrap().unwrap();
    let slots = match_axes(&[(3, 3), (2, 2)], &[(1, 1), (2, 2), (3, 3)])
        .unwrap()
        .unwrap();
    let digits = product_digits(
        &[Ordered(3, 2), Ordered(2, 3)],
        &[Ordered(1, 2), Ordered(2, 3), Ordered(3, 2)],
        &slots,
    )
    .unwrap()
    .unwrap();
    let prices = Affine::constants([2, 3, 5, 7, 11, 13].map(I).to_vec());
    let weighted = expanded.scale_indexed(&prices, &digits).unwrap();
    let total = weighted.sum_axis(&[2, 3, 2], 0).unwrap();
    for (i, (column, cost)) in [(12, 4), (15, 14), (13, 6), (16, 22), (14, 10), (17, 26)]
        .into_iter()
        .enumerate()
    {
        assert_eq!(total.matrix(i).unwrap(), vec![(column, I(cost))]);
    }
    assert!(made
        .expand_axes(&source, &[(2, 3), (4, 2)])
        .unwrap()
        .is_none());
    assert!(made
        .expand_axes(&source, &[(2, 3), (3, 2), (3, 2)])
        .is_err());
}

#[test]
fn repeated_and_partial_roles_preserve_ambiguity() {
    let repeated = [(1, 1), (1, 1)];
    assert_eq!(reduction_axis(&repeated, 1, Some(0)), Ok(0));
    assert!(reduction_axis(&repeated, 1, None).is_err());
    assert!(reduction_axis(&repeated, 2, Some(0)).is_err());
    assert_eq!(
        match_axes(&repeated, &repeated).unwrap(),
        Some(vec![Some(0), Some(1)])
    );
    let left = [Ordered(1, 2), Ordered(2, 2)];
    let right = [Ordered(1, 2), Ordered(3, 2)];
    assert_eq!(product_digits(&left, &right, &[Some(0), None]), Ok(None));
    assert!(product_digits(&left, &right, &[None, Some(0)]).is_err());
    let selected = Explicit(vec![(1, 1), (1, 0), (1, 1)]);
    assert_eq!(left[0].offsets(&selected, 2), Ok(vec![2, 0, 2]));
    assert_eq!(selected.offsets(&left[0], 1), Err(AlgebraError::Shape));
    assert_eq!(left[0].offsets(&left[1], 1), Err(AlgebraError::Index));
}

#[test]
fn sparse_projection_uses_occurrences_across_independent_dictionaries() {
    use gana_core::{Coordinates, Dictionary};
    let hours = Coordinates::numbered(vec![vec![0, 1, 2]], 5, |n| n).unwrap();
    let keys = vec![vec![0, 1], vec![0, 2], vec![3, 1], vec![3, 4], vec![3, 2]];
    let present = Coordinates::irregular(keys, (0..5).collect()).unwrap();
    let selected = present.take(vec![3, 1, 3, 0, 2]).unwrap();
    let left = [Ordered(20, 3)];
    let right = [Explicit(vec![(10, 0), (20, 0), (20, 2), (10, 2), (20, 1)])];
    let project = |source: &Coordinates<usize>| {
        selected.align(source, Dictionary(&left), Dictionary(&right), &[Some(1)])
    };
    assert_eq!(project(&hours), Ok(Some(vec![1, 2, 1, 0, 0])));
    assert_eq!(
        project(&hours.take(vec![0, 1]).unwrap()),
        Err(AlgebraError::Index)
    );
    assert_eq!(
        project(&hours.take(vec![0, 1, 1, 2]).unwrap()),
        Err(AlgebraError::Shape)
    );
    let ranks = Dictionary(&right).ranks(&Ordered(10, 3));
    let groups = selected.group_axis(1).unwrap().ordered(&ranks);
    assert_eq!(groups.keys, [vec![0], vec![3]]);
    assert_eq!(groups.rows, [vec![1, 3], vec![0, 2, 4]]);
    let rows = selected
        .indexed_variables(|n| *n)
        .unwrap()
        .sum(&groups.rows)
        .unwrap();
    assert_eq!(rows.matrix(1).unwrap(), [(3, I(2)), (2, I(1))]);
    assert_eq!(selected.reduction_shape(1).unwrap(), None);
}

#[test]
fn intermediate_gaps_survive_opposite_shifts() {
    let rows = Affine::consecutive(0, 0, 8).unwrap();
    let first = rows
        .offset_chains(&[2, 4], &[vec![0], vec![1, -1]])
        .unwrap();
    let second = rows
        .offset_chains(&[2, 4], &[vec![0], vec![-1, 1]])
        .unwrap();
    let empty = rows
        .offset_chains(&[2, 4], &[vec![0], vec![isize::MIN]])
        .unwrap();
    for n in 0..8 {
        assert_eq!(first.matrix(n).unwrap().is_empty(), n % 4 == 3);
        assert_eq!(second.matrix(n).unwrap().is_empty(), n % 4 == 0);
        assert!(empty.matrix(n).unwrap().is_empty());
    }
    let total = first.sum_axis(&[2, 4], 1).unwrap();
    assert_eq!(total.matrix(1).unwrap(), [(4, I(1)), (5, I(1)), (6, I(1))]);
}

#[test]
fn bound_slots_repeat_in_output_order() {
    use gana_core::axes::projection_rows;
    let slots = match_axes(&[(3, 3)], &[(2, 2), (3, 3)]).unwrap().unwrap();
    let digits = product_digits(&[Ordered(3, 3)], &[Ordered(2, 2), Ordered(3, 3)], &slots)
        .unwrap()
        .unwrap();
    assert_eq!(projection_rows(&digits, 6).unwrap(), [0, 1, 2, 0, 1, 2]);
    assert!(projection_rows(&[], 1).is_err());
    assert!(projection_rows(&[(0, vec![0])], 1).is_err());
}
