//! Compare compact construction with the ordinary packed-row compiler.

use super::*;
use Number::{Integer, Real};

fn chain(x: &Affine, y: &Affine) -> Affine {
    let scale = |a: &Affine, v| {
        a.combine(&Affine::constants(vec![Integer(v)]), (&[0], &[]), "mul")
            .unwrap()
    };
    let left = scale(x, 2)
        .combine(&scale(y, 3), (&[0], &[1]), "add")
        .unwrap();
    left.combine(x, (&[0, 1], &[0]), "sub").unwrap()
}

#[test]
fn indexed_chain_keeps_only_the_projected_templates() {
    let x = Affine::consecutive(7, 0, 12).unwrap();
    let y = Affine::consecutive(0, 12, 12).unwrap();
    let base = chain(&x, &y);
    assert!(!matches!(base.rows.as_ref(), Rows::Packed(_)));
    assert!(!base.is_run());
    assert_eq!(base.run_entry(0), None);
    let factors = Affine::constants(vec![Integer(5), Integer(-3), Integer(0)]);
    let eager = chain(
        &Affine::new(x.values().collect()),
        &Affine::new(y.values().collect()),
    );
    for (shape, axis, stride) in [([4, 3], 1, 1), ([3, 4], 0, 4)] {
        let digits = [(stride, vec![1, 0, 2])];
        let weighted = base.scale_indexed(&factors, &digits).unwrap();
        assert!(weighted.is_weighted_pattern());
        assert!(
            matches!(weighted.rows.as_ref(), Rows::Pattern { templates, exposed, .. } if templates.len() == 3 && exposed.get().is_none())
        );
        let reference = eager.scale_indexed(&factors, &digits).unwrap();
        assert!(weighted.values().eq(reference.values()));
        let grouped = weighted.sum_axis(&shape, axis).unwrap();
        let expected = reference.sum_axis(&shape, axis).unwrap();
        assert!(grouped.values().eq(expected.values()));
        assert_eq!(grouped.row(0).unwrap().terms.len(), 9);
        let selected = weighted.take(vec![11, 4, 11, 0]).unwrap();
        assert!(std::ptr::eq(
            selected.row(0).unwrap(),
            weighted.row(11).unwrap()
        ));
        let subset = selected.sum(&[vec![0, 1, 2, 3]]).unwrap();
        let expected = reference.sum(&[vec![11, 4, 11, 0]]).unwrap();
        assert!(subset.values().eq(expected.values()));
    }
}

#[test]
fn selected_terms_and_unused_factors_do_not_shift_or_raise() {
    let x = Affine::consecutive(0, 9, 6).unwrap();
    let rev = x.take(vec![3, 2, 1, 0]).unwrap();
    let mixed = chain(&x.take(vec![1, 2, 3, 4]).unwrap(), &rev);
    assert_eq!(
        mixed.matrix(0).unwrap(),
        vec![(10, Integer(1)), (12, Integer(3))]
    );
    let factors = Affine::constants(vec![Integer(1), Integer(i128::MAX)]);
    let repeated = chain(&x, &x);
    assert_eq!(
        repeated
            .scale_indexed(&factors, &[(1, vec![0, 1])])
            .unwrap_err(),
        AlgebraError::Overflow
    );
    let subset = repeated
        .scale_indexed(&factors, &[(6, vec![0, 1])])
        .unwrap();
    assert!(subset.values().eq(repeated.values()));
    assert_eq!(
        repeated.scale_indexed(&x, &[(1, vec![0, 1])]).unwrap_err(),
        AlgebraError::Nonlinear
    );
    assert_eq!(
        repeated
            .scale_indexed(&factors, &[(1, vec![0, 2])])
            .unwrap_err(),
        AlgebraError::Index
    );
}

#[test]
fn real_products_retain_signed_zero_and_offset_policy() {
    let x = Affine::consecutive(0, 0, 6).unwrap();
    let shifted = x
        .combine(&Affine::constants(vec![Integer(1)]), (&[0], &[]), "add")
        .unwrap();
    let base = chain(&shifted, &x);
    let w = Affine::constants(vec![Real(-0.0), Real(0.5)]);
    let scaled = base.scale_indexed(&w, &[(1, vec![0, 1])]).unwrap();
    let first = scaled.value(0).unwrap();
    assert!(first.terms[0].coefficient.real().is_sign_negative());
    assert!(first.terms[2].coefficient.real().is_sign_positive());
    assert_eq!(
        scaled.sum_axis(&[3, 2], 1).unwrap_err(),
        AlgebraError::Overflow
    );
    assert_eq!(scaled.value(5).unwrap().offset, Real(0.5));
}
