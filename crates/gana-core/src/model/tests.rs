use super::*;
use Number::{Integer, Real};

fn continuous() -> DecisionDomain {
    DecisionDomain {
        nonnegative: true,
        binary: false,
        integer: false,
    }
}

fn repeated() -> (Model, RelationId) {
    let mut model = Model::default();
    let x = model.decision(2, continuous()).unwrap();
    let variable = x.values().unwrap();
    let three = Affine::constants(vec![Integer(3)]);
    let lhs = variable
        .combine(&three, (&[0], &[]), "mul")
        .unwrap()
        .combine(&variable, (&[0], &[0]), "sub")
        .unwrap();
    let rhs = Affine::constants(vec![Integer(12)]);
    let batch = lhs.combine(&rhs, (&[0], &[]), "sub").unwrap();
    let cap = model.constraint(batch, &[&x], Sense::LessEqual).unwrap();
    (model, cap)
}

#[test]
fn cancellations_preserve_both_occurrences_and_every_snapshot() {
    let (mut model, cap) = repeated();
    let first = model.compile().unwrap();
    let session = first.session();
    let mut snapshots = vec![first];
    for value in [4, 1, 3] {
        model
            .edit(&[(cap.occurrence(1, 0), Integer(value))])
            .unwrap();
        snapshots.push(model.compile().unwrap());
    }
    for (state, expected) in snapshots.iter().zip([2, 3, 0, 2]) {
        let matrix = state.matrix();
        assert!(Arc::ptr_eq(&matrix.indices, &snapshots[0].matrix().indices));
        assert_eq!(matrix.data.at(1), Integer(expected));
        assert_eq!(matrix.rhs.at(1), Integer(12));
        assert_eq!(matrix.data.at(0), Integer(2));
    }
    assert!(session.update(&snapshots[3]).unwrap().1.is_empty());
    model.edit(&[(cap.occurrence(1, 1), Integer(-2))]).unwrap();
    assert_eq!(
        session.update(&model.compile().unwrap()).unwrap().1,
        [(1, 1, 1.)]
    );
}

#[test]
fn invalid_or_overflowing_batches_leave_no_partial_edit() {
    let (mut model, cap) = repeated();
    let (_, foreign) = repeated();
    let before = model.compile().unwrap();
    for invalid in [
        (foreign.occurrence(0, 0), Integer(1)),
        (cap.occurrence(2, 0), Integer(1)),
        (cap.occurrence(1, 2), Integer(1)),
        (cap.occurrence(1, 0), Real(f64::NAN)),
        (cap.occurrence(1, 1), Integer(i128::MAX)),
    ] {
        assert!(model
            .edit(&[(cap.occurrence(0, 0), Integer(7)), invalid])
            .is_err());
        let after = model.compile().unwrap();
        assert!(std::ptr::eq(before.matrix(), after.matrix()));
    }
    model.edit(&[(cap.occurrence(0, 1), Integer(1))]).unwrap();
    assert_eq!(model.compile().unwrap().matrix().data.at(0), Integer(4));
}

#[test]
fn same_width_owners_cannot_cross_programs_or_declaration_generations() {
    let mut model = Model::default();
    let old = model.decision(1, continuous()).unwrap();
    let mut replacement = Model::default();
    let current = replacement.decision(1, continuous()).unwrap();
    assert!(replacement
        .constraint(old.values().unwrap(), &[&old], Sense::Equal)
        .is_err());
    let y = replacement.decision(1, continuous()).unwrap();
    assert!(replacement
        .objective(y.values().unwrap(), &[&current], ObjectiveSense::Minimize)
        .is_err());
    let invalid = Affine::consecutive(1, 1, 1).unwrap();
    assert!(replacement
        .constraint(invalid, &[&current], Sense::Equal)
        .is_err());
}

#[test]
fn filtering_changes_invalidate_both_row_maps() {
    let mut model = Model::default();
    let x = model.decision(1, continuous()).unwrap();
    let negative = x
        .values()
        .unwrap()
        .with_coefficient(0, 0, Integer(-1))
        .unwrap();
    let bound = model
        .constraint(negative.clone(), &[&x], Sense::LessEqual)
        .unwrap();
    model.constraint(negative, &[&x], Sense::Equal).unwrap();
    let first = model.compile().unwrap();
    assert_eq!(first.session().rows(), Some(&[1][..]));
    assert_eq!(first.inputs().unwrap().rows.lower, [0.]);
    model.edit(&[(bound.occurrence(0, 0), Integer(1))]).unwrap();
    let second = model.compile().unwrap();
    assert!(first.session().update(&second).is_none());
    assert_eq!(second.session().rows(), None);
    assert_eq!(second.inputs().unwrap().rows.value, [1., -1.]);
    model.decision(1, continuous()).unwrap();
    assert!(second.session().update(&model.compile().unwrap()).is_none());
}

#[test]
fn objective_only_binary_columns_keep_sense_and_offset() {
    let mut model = Model::default();
    let x = model
        .decision(
            1,
            DecisionDomain {
                binary: true,
                ..continuous()
            },
        )
        .unwrap();
    let cost = x.values().unwrap().with_offsets(vec![Integer(7)]).unwrap();
    model
        .objective(cost, &[&x], ObjectiveSense::Maximize)
        .unwrap();
    let f = model.compile().unwrap();
    let inputs = f.inputs().unwrap();
    assert_eq!(inputs.sense, ObjectiveSense::Maximize);
    assert_eq!((inputs.lower[0], inputs.upper[0]), (0., 1.));
    assert_eq!(inputs.integer, [true]);
    assert_eq!(inputs.value(&[1.]).unwrap(), 8.);
    assert_eq!(inputs.value(&[]), Err(AlgebraError::Shape));
    assert_eq!(f.session().recover(&[]), Err(AlgebraError::Shape));
}
