//! A rejected domain edit must leave all handles on the accepted revision.
use gana_core::{Affine, AlgebraError, Declarations, Number::Integer, RegisteredModel, Registry};

fn inputs() -> Declarations {
    Declarations {
        spans: vec![(2, b'C', true)],
        overrides: vec![(0, b'I', false)],
        relations: vec![(Affine::consecutive(0, 0, 2).unwrap(), b'<')],
        goal: None,
        costs: vec![(0, Integer(3))],
        offset: Integer(5),
        bounds: None,
        parameters: None,
    }
}

fn initial() -> Registry {
    let mut r = Registry::default();
    r.append(0, 0, 2).unwrap();
    r
}

#[test]
fn stale_or_unrelated_suffix_does_not_change_the_projection() -> Result<(), AlgebraError> {
    let mut r = initial();
    let mut model = RegisteredModel::default();
    model.commit(0, &r, Some(inputs()))?;
    let old = model.latest().unwrap();
    let run = (3, b'B', true);
    let mut unrelated = initial();
    unrelated.append(1, 0, 1).unwrap();
    assert!(!model.append_domain(1, &unrelated, run)?);
    r.append(1, 0, 1).unwrap();
    assert!(model.append_domain(0, &r, run).is_err());
    assert!(model.append_domain(1, &r, (3, b'?', true)).is_err());
    assert!(model.append_domain(1, &r, (4, b'B', true)).is_err());
    assert_eq!(model.generation(), 1);
    assert!(std::ptr::eq(model.latest().unwrap().matrix(), old.matrix()));
    assert!(model.append_domain(1, &r, run)?);
    assert!(!model.append_domain(2, &r, run)?);
    assert_eq!(model.flags().unwrap(), [2, 1, 7]);
    r.append(0, 2, 2).unwrap();
    assert!(model.append_domain(2, &r, (5, b'I', false))?);
    assert_eq!(model.generation(), 3);
    assert_eq!(model.flags().unwrap(), [2, 1, 7, 2, 2]);
    assert_eq!(old.cost_vector(), [Integer(3), Integer(0)]);
    let new = model.latest().unwrap();
    assert_eq!(new.cost_vector(), [3, 0, 0, 0, 0].map(Integer));
    // Unused columns stay out of the transfer. Continuous columns precede integers.
    assert_eq!(old.inputs()?.cost, [0., 3.]);
    assert_eq!(new.inputs()?.cost, [0., 3.]);
    Ok(())
}

#[test]
fn divergent_clones_and_fixed_domains_require_reconstruction() -> Result<(), AlgebraError> {
    let mut r = initial();
    let mut fork = r.clone();
    let mut model = RegisteredModel::default();
    let mut declarations = inputs();
    declarations.bounds = Some((vec![0.; 2], vec![1.; 2]));
    model.commit(0, &r, Some(declarations))?;
    let original = r.clone();
    r.append(1, 0, 1).unwrap();
    assert!(!model.append_domain(1, &r, (3, b'C', true))?);
    assert_eq!(model.generation(), 1);
    model.commit(1, &original, Some(inputs()))?;
    fork.append(2, 0, 1).unwrap();
    fork.append(3, 0, 1).unwrap();
    assert!(model.append_domain(2, &r, (3, b'C', true))?);
    assert!(!model.append_domain(3, &fork, (4, b'C', true))?);
    assert_eq!(model.generation(), 3);
    Ok(())
}
