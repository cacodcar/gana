//! Paired column spaces, retained versions and transactional rejection.
use gana_core::{
    Affine, AlgebraError, Coordinates, DecisionDomain, Declarations, Dependencies, Number::Integer,
    Owner, RegisteredModel, Registry, RelationAxes, Sense,
};
use std::sync::Arc;

fn initial() -> (RegisteredModel, Registry, Registry) {
    let mut x = Registry::default();
    let mut t = Registry::default();
    x.append(0, 0, 1).unwrap();
    t.append(0, 0, 1).unwrap();
    let inputs = Declarations {
        spans: vec![(1, b'C', true)],
        overrides: vec![],
        relations: vec![],
        goal: None,
        costs: vec![],
        offset: Integer(0),
        bounds: None,
        parameters: Some((1, vec![], Some(vec![]))),
    };
    let mut model = RegisteredModel::default();
    model
        .register_axes(0, &x, Some(&t), Some(inputs), &[])
        .unwrap();
    (model, x, t)
}

fn axes(theta: bool, columns: Option<Vec<usize>>) -> RelationAxes {
    RelationAxes {
        theta: vec![theta],
        columns: vec![columns],
    }
}

#[test]
fn append_eight_hundred_pairs_before_first_projection() -> Result<(), AlgebraError> {
    let (mut model, mut x, t) = initial();
    for i in 1..=800 {
        x.append(i, 0, 1).unwrap();
        assert!(model.append_domain(model.generation(), &x, (i + 1, b'I', false))?);
        let batch = Affine::consecutive(0, i, 1)?.with_rhs(0, Integer(i as i128))?;
        assert!(model.set_mapped_relation(
            model.generation(),
            i - 1,
            batch,
            (Sense::LessEqual, false),
            &t,
            axes(false, None)
        )?);
    }
    assert_eq!(model.generation(), 1601);
    let (a, f) = model.current()?.unwrap();
    let f = f.unwrap();
    assert!(Arc::ptr_eq(&a.matrix().rhs, &f.rhs));
    assert_eq!(a.matrix().columns, 801);
    assert_eq!(f.columns, 1);
    assert!(f.indices.is_empty());
    assert_eq!(
        a.matrix().indices.iter().collect::<Vec<_>>(),
        (1..=800).collect::<Vec<_>>()
    );
    assert_eq!(a.matrix().rhs.at(799), Integer(800));
    Ok(())
}

#[test]
fn invalid_late_map_cannot_publish_either_change() -> Result<(), AlgebraError> {
    let (mut model, _, mut t) = initial();
    let row = Affine::consecutive(0, 0, 1)?;
    let kind = (Sense::Equal, false);
    assert!(model.set_mapped_relation(1, 0, row.clone(), kind, &t, axes(false, None))?);
    let (original, f) = model.current()?.unwrap();
    t.append(1, 0, 1).unwrap();
    for invalid in [
        axes(true, Some(vec![])),
        axes(true, Some(vec![2])),
        axes(false, Some(vec![1])),
    ] {
        assert!(model
            .set_mapped_relation(2, 0, row.clone(), kind, &t, invalid)
            .is_err());
        assert_eq!(model.generation(), 2);
        assert!(std::ptr::eq(
            original.matrix(),
            model.latest().unwrap().matrix()
        ));
    }
    assert!(model.set_mapped_relation(2, 0, row, kind, &t, axes(true, Some(vec![1])))?);
    let (a, next) = model.current()?.unwrap();
    let next = next.unwrap();
    assert_eq!(f.unwrap().columns, 1);
    assert!(a.matrix().indices.is_empty());
    assert_eq!(next.indices.iter().collect::<Vec<_>>(), [1]);
    assert_eq!(next.data.at(0), Integer(-1));
    assert_eq!(original.matrix().data.at(0), Integer(1));
    Ok(())
}

#[test]
fn registry_identity_survives_cost_edits_and_declines_remaps() -> Result<(), AlgebraError> {
    let (mut model, _, mut t) = initial();
    let mut other = Registry::default();
    other.append(0, 0, 1).unwrap();
    assert!(!model.append_theta(1, &other)?);
    let kind = (Sense::LessEqual, false);
    let batch = Affine::consecutive(0, 0, 1)?;
    assert!(!model.set_mapped_relation(1, 0, batch.clone(), kind, &other, axes(true, None))?);
    t.append(1, 0, 2).unwrap();
    assert!(model.append_theta(1, &t)?);
    assert!(model
        .set_mapped_relation(1, 0, batch.clone(), kind, &t, axes(true, None))
        .is_err());
    assert!(model.set_mapped_relation(2, 0, batch, kind, &t, axes(true, None))?);
    let (_, f) = model.current()?.unwrap();
    model.set_goal(3, None, vec![(0, Integer(5))], Integer(2))?;
    let (a, updated) = model.current()?.unwrap();
    assert_eq!(a.cost_vector(), [Integer(5)]);
    assert_eq!(updated.as_ref().unwrap().columns, 3);
    assert_eq!(updated.unwrap().data.at(0), f.unwrap().data.at(0));
    Ok(())
}

#[test]
fn a_stale_or_invalid_parameter_edit_cannot_replace_current_values() {
    let owner = Owner::new(vec![3., 4.]);
    let data = owner.payload().unwrap();
    let before = data.all().unwrap();
    data.set_numbers(&[0], vec![7.]).unwrap();
    assert!(owner.merge(&data, 0, &[0], &[2.]).unwrap().is_none());
    assert!(owner.merge(&data, 1, &[0, 3], &[6., 9.]).is_err());
    assert!(owner.merge(&data, 1, &[0, 1], &[6., f64::NAN]).is_err());
    let merged = owner.merge(&data, 1, &[0, 2], &[8., 5.]).unwrap().unwrap();
    assert!(owner.merge(&data, 1, &[0], &[0.]).unwrap().is_none());
    assert_eq!(before.values().unwrap(), [3., 4.]);
    assert_eq!(data.all().unwrap().values().unwrap(), [7., 4.]);
    assert_eq!(merged.all().unwrap().values().unwrap(), [8., 4., 5.]);
}

#[test]
fn selected_coordinates_grow_in_local_order() {
    let owner = Coordinates::new(vec![vec![2], vec![4], vec![6]], vec![0, 1, 2]).unwrap();
    let view = owner.take(vec![2, 0]).unwrap();
    let plan = view.merge_positions(&[vec![2], vec![4], vec![6]]).unwrap();
    assert_eq!(plan.slots, [1, 2, 0]);
    assert_eq!(plan.additions, [1]);
    assert_eq!(plan.sample, [0, 2]);
    let grown = view.growth_table().unwrap();
    grown.append(vec![vec![4]], vec![9]).unwrap();
    assert_eq!(grown.values().unwrap(), [2, 0, 9]);
    assert_eq!(owner.values().unwrap(), [0, 1, 2]);
}

#[test]
fn owner_links_follow_slots_even_when_owners_cancel() {
    let mut edges = Dependencies::default();
    edges.bind(None, vec![1]);
    edges.bind(Some(0), vec![1, 2, 1]);
    edges.bind(Some(1), vec![2]);
    assert_eq!(edges.affected(1).len(), 2);
    edges.bind(Some(0), vec![3]);
    assert_eq!(edges.affected(1), [None]);
    assert_eq!(edges.affected(2), [Some(1)]);
    edges.bind(None, vec![]);
    assert!(edges.affected(1).is_empty());
}

#[test]
fn decision_defaults_intersect_the_lattice_and_switches() {
    let free = DecisionDomain::declared(None, false, false, true).unwrap();
    assert!(!free.nonnegative);
    assert_eq!(free.kind(), b'C');
    assert!(DecisionDomain::declared(Some(false), false, true, false).is_err());
    let binary = DecisionDomain::declared(None, false, true, true).unwrap();
    assert_eq!(binary.kind(), b'B');
    assert!(binary.integer && binary.nonnegative);
    let rows = binary
        .restrictions(2, Some(&[0., 1.]), Some(&[0., 1.]), &[false, true])
        .unwrap();
    assert!(rows.lower && rows.upper);
    assert_eq!(rows.disabled, [0]);
    assert_eq!(rows.mask, [1, 0]);
    assert!(binary
        .restrictions(2, Some(&[0., 0.6]), Some(&[1., 0.7]), &[true])
        .is_err());
    let deferred = free.restrictions(1, Some(&[]), None, &[true]).unwrap();
    assert!(deferred.lower && !deferred.upper);
}
