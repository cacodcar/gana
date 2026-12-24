//! Whole-declaration edits exercise solver projection and recovery without Python.

use gana_core::{Affine, DecisionDomain, Model, Number::Integer, ObjectiveSense, Sense};
use std::sync::Arc;

const NONNEGATIVE: DecisionDomain = DecisionDomain {
    nonnegative: true,
    integer: false,
    binary: false,
};

#[test]
fn changed_coefficient_reduces_to_a_new_optimal_upper_bound() {
    let mut model = Model::default();
    let id = model.decision(1, NONNEGATIVE).unwrap();
    let x = id.values().unwrap();
    let limit = |coefficient| {
        x.combine(
            &Affine::constants(vec![Integer(coefficient)]),
            (&[0], &[]),
            "mul",
        )
        .unwrap()
        .combine(&Affine::constants(vec![Integer(3)]), (&[0], &[]), "add")
        .unwrap()
        .combine(&Affine::constants(vec![Integer(11)]), (&[0], &[]), "sub")
        .unwrap()
    };
    let cap = model
        .constraint(limit(2), &[&id], Sense::LessEqual)
        .unwrap();
    model
        .objective(x.clone(), &[&id], ObjectiveSense::Maximize)
        .unwrap();
    let before = model.compile().unwrap();
    model.merge(&cap, &[0], limit(4)).unwrap();
    let after = model.compile().unwrap();
    assert!(Arc::ptr_eq(
        &before.matrix().indices,
        &after.matrix().indices
    ));
    for (revision, optimum) in [(before, 4.), (after, 2.)] {
        let inputs = revision.inputs().unwrap();
        let reduced = revision.crumple().unwrap();
        assert_eq!(reduced.formulation.inputs().unwrap().upper, [optimum]);
        assert_eq!(inputs.rows.value[0] * optimum - inputs.rows.upper[0], 0.);
        assert_eq!(inputs.value(&[optimum]).unwrap(), optimum);
        assert_eq!(
            reduced.recover(&reduced.formulation, &[optimum]).unwrap(),
            [Some(optimum)]
        );
    }
}

#[test]
fn merge_retains_unmentioned_members_and_overwrite_drops_them() {
    let mut model = Model::default();
    let id = model.decision(2, NONNEGATIVE).unwrap();
    let x = id.values().unwrap();
    let both = x.with_offsets(vec![Integer(-10); 2]).unwrap();
    let cap = model.constraint(both, &[&id], Sense::LessEqual).unwrap();
    model
        .objective(
            x.sum_axis(&[2], 0).unwrap(),
            &[&id],
            ObjectiveSense::Maximize,
        )
        .unwrap();
    let captured = model.rows(&cap, vec![0, 1]).unwrap();
    let north = x
        .take(vec![0])
        .unwrap()
        .with_offsets(vec![Integer(-5)])
        .unwrap();
    model.merge(&cap, &[0], north.clone()).unwrap();
    let merged = model.compile().unwrap();
    assert_eq!(
        merged
            .crumple()
            .unwrap()
            .formulation
            .inputs()
            .unwrap()
            .upper,
        [5., 10.]
    );
    assert_eq!(captured.value(0).unwrap().offset, Integer(-10));
    model
        .overwrite(&cap, north, &[&id], Sense::LessEqual)
        .unwrap();
    let replaced = model.compile().unwrap();
    assert_eq!(replaced.inputs().unwrap().rows.upper, [5.]);
    assert_eq!(
        replaced
            .crumple()
            .unwrap()
            .formulation
            .inputs()
            .unwrap()
            .upper,
        [5., f64::INFINITY]
    );
    assert_eq!(merged.inputs().unwrap().rows.upper, [5., 10.]);
    assert!(model.rows(&cap, vec![1]).is_err());
}
