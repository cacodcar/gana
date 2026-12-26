//! Both affine representations expand the shorter collection consecutively.
use gana_core::{axes::pairing, Affine, AlgebraError, Number::Integer as I};

#[test]
fn unequal_and_invalid_lengths_follow_the_same_rule() {
    assert_eq!(pairing(2, 6), Ok((6, 3)));
    assert_eq!(pairing(6, 2), Ok((6, -3)));
    assert_eq!(pairing(6, 6), Ok((6, 0)));
    assert_eq!(pairing(0, 2), Err(AlgebraError::Shape));
    assert_eq!(pairing(4, 6), Err(AlgebraError::Shape));
    let rows = Affine::consecutive(0, 0, 6).unwrap();
    let short = Affine::constants(vec![I(11), I(17)]);
    let result = rows.combine(&short, (&[0], &[]), "mul").unwrap();
    for (n, weight) in [11, 11, 11, 17, 17, 17].into_iter().enumerate() {
        assert_eq!(result.matrix(n).unwrap(), [(n, I(weight))]);
    }
}
