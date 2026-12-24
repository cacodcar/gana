use super::*;
use Number::{Integer, Real};

fn continuous() -> DecisionDomain {
    DecisionDomain {
        nonnegative: true,
        binary: false,
        integer: false,
    }
}

fn pair(id: &DecisionId, i: usize, a: Number, b: Number) -> Affine {
    let x = id.values().unwrap().take(vec![i]).unwrap();
    let factor = |n| {
        x.combine(&Affine::constants(vec![n]), (&[0], &[]), "mul")
            .unwrap()
    };
    factor(a)
        .combine(&factor(b), (&[0], &[0]), "add")
        .unwrap()
        .with_rhs(0, Integer(12))
        .unwrap()
}

fn repeated() -> (Model, RelationId, DecisionId) {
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
    (model, cap, x)
}

#[test]
fn cancellations_preserve_both_occurrences_and_every_snapshot() {
    let (mut model, cap, x) = repeated();
    let first = model.compile().unwrap();
    let session = first.session();
    let mut snapshots = vec![first];
    for value in [4, 1, 3] {
        model
            .merge(&cap, &[1], pair(&x, 1, Integer(value), Integer(-1)))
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
    model
        .merge(&cap, &[1], pair(&x, 1, Integer(3), Integer(-2)))
        .unwrap();
    assert_eq!(
        session.update(&model.compile().unwrap()).unwrap().1,
        [(1, 1, 1.)]
    );
}

#[test]
fn invalid_or_overflowing_batches_leave_no_partial_edit() {
    let (mut model, cap, x) = repeated();
    let (_, foreign, other) = repeated();
    let before = model.compile().unwrap();
    let version = model.generation();
    for (id, row, invalid) in [
        (&foreign, 0, pair(&x, 0, Integer(1), Integer(-1))),
        (&cap, 2, pair(&x, 0, Integer(1), Integer(-1))),
        (&cap, 1, pair(&other, 1, Integer(1), Integer(-1))),
        (&cap, 1, pair(&x, 1, Real(f64::NAN), Integer(-1))),
        (&cap, 1, pair(&x, 1, Integer(3), Integer(i128::MAX))),
    ] {
        assert!(model
            .transaction(|draft| {
                draft.merge(&cap, &[0], pair(&x, 0, Integer(7), Integer(-1)))?;
                draft.merge(id, &[row], invalid)
            })
            .is_err());
        assert_eq!(model.generation(), version);
        let after = model.compile().unwrap();
        assert!(std::ptr::eq(before.matrix(), after.matrix()));
    }
    model
        .merge(&cap, &[0], pair(&x, 0, Integer(3), Integer(1)))
        .unwrap();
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
    model.merge(&bound, &[0], x.values().unwrap()).unwrap();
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

#[test]
fn captured_expressions_cannot_rebind_to_recycled_columns() {
    let (mut model, cap, x) = repeated();
    let captured = model.rows(&cap, vec![1]).unwrap();
    let variable = x.values().unwrap();
    let offset = variable.with_offsets(vec![Integer(0), Integer(1)]).unwrap();
    let old = model.compile().unwrap();
    let next = model.replace_decision(&x, continuous()).unwrap();
    let new = model.compile().unwrap();
    let generation = model.generation();
    for stale in [
        captured,
        variable.take(vec![0]).unwrap(),
        variable.sum_axis(&[2], 0).unwrap(),
        variable.compensated(None, true).unwrap(),
        variable.sum_promoted(None, true).unwrap(),
        offset.sum(&[vec![0, 1]]).unwrap(),
        variable
            .splice(&next.values().unwrap(), &[0, 3], &[0])
            .unwrap()
            .take(vec![0])
            .unwrap(),
        variable
            .combine(&next.values().unwrap(), (&[0], &[0]), "sub")
            .unwrap()
            .take(vec![1])
            .unwrap(),
    ] {
        assert!(model.merge(&cap, &[0], stale.clone()).is_err());
        assert!(model
            .objective(stale.clone(), &[&next], ObjectiveSense::Maximize)
            .is_err());
        assert!(model.constraint(stale, &[&next], Sense::Equal).is_err());
    }
    assert_eq!(model.generation(), generation);
    assert!(std::ptr::eq(
        new.matrix(),
        model.compile().unwrap().matrix()
    ));
    assert_eq!(old.inputs().unwrap().rows.value, [2., 2.]);
    assert_eq!(new.inputs().unwrap().rows.value, [2., 2.]);
    let live = model.rows(&cap, vec![0]).unwrap();
    model.merge(&cap, &[1], live).unwrap();
}

#[test]
fn transactions_validate_before_lazy_publication() {
    let mut m = Model::default();
    let (x, cap) = m
        .transaction(|draft| {
            let x = draft.decision(2, continuous()).unwrap();
            let cap = draft
                .constraint(x.values().unwrap(), &[&x], Sense::LessEqual)
                .unwrap();
            draft
                .objective(
                    x.values().unwrap().sum_axis(&[2], 0).unwrap(),
                    &[&x],
                    ObjectiveSense::Maximize,
                )
                .unwrap();
            Ok((x, cap))
        })
        .unwrap();
    assert_eq!(m.generation(), 1);
    assert!(m.compiled.is_none());
    let prior = m.compile().unwrap();
    m.transaction(|draft| {
        draft
            .merge(&cap, &[0], pair(&x, 0, Integer(3), Integer(-1)))
            .unwrap();
        draft.merge(&cap, &[1], pair(&x, 1, Integer(5), Integer(-1)))
    })
    .unwrap();
    assert_eq!(m.generation(), 2);
    assert!(std::ptr::eq(
        m.compiled.as_ref().unwrap().1.matrix(),
        prior.matrix()
    ));
    let edited = m.compile().unwrap();
    assert_eq!(edited.inputs().unwrap().rows.value, [2., 4.]);
    assert_eq!(prior.inputs().unwrap().rows.value, [1., 1.]);
    assert!(m.merge(&cap, &[0, 0], x.values().unwrap()).is_err());
    assert!(m.merge(&cap, &[0], x.values().unwrap()).is_err());
    assert!(m
        .merge(&cap, &[0], Affine::consecutive(0, 0, 1).unwrap())
        .is_err());
    assert_eq!(m.generation(), 2);
    assert!(std::ptr::eq(edited.matrix(), m.compile().unwrap().matrix()));
}

#[test]
fn rejected_draft_values_do_not_alias_new_members() -> Result<(), AlgebraError> {
    let mut m = Model::default();
    let x = m.decision(1, continuous())?;
    let mut leaked = None;
    let rejected: Result<(), _> = m.transaction(|draft| {
        leaked = Some(draft.grow(&x, 1)?.values()?);
        Err(AlgebraError::Shape)
    });
    assert!(rejected.is_err());
    let current = m.grow(&x, 1)?;
    assert!(m
        .constraint(leaked.unwrap(), &[&current], Sense::Equal)
        .is_err());
    let mut other = Model::default();
    let same = other.decision(2, continuous())?;
    assert!(m
        .constraint(same.values()?, &[&current], Sense::Equal)
        .is_err());
    assert_eq!(m.compile()?.matrix().rhs.len(), 0);
    Ok(())
}
