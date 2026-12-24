//! Exercise both frontend boundaries without a Python interpreter.
use gana_core::{
    Affine, Formulation, Number::Integer, PackedSparse, PriceMap, ProjectionError, RegisteredModel,
    Registry, Row, Term,
};
use std::sync::Arc;

fn term(owner: usize, column: usize, value: i128) -> Term {
    Term {
        owner,
        member: column,
        column,
        coefficient: Integer(value),
    }
}

fn batch(terms: Vec<Term>, rhs: i128) -> Affine {
    Affine::new(vec![Row {
        terms,
        offset: Integer(-rhs),
    }])
}

fn revision(matrix: Arc<PackedSparse>, cost: i128) -> Formulation {
    Formulation::from_export(
        matrix,
        (b"CC", &[1, 1], b"VV"),
        None,
        b"=",
        vec![(1, Integer(cost))],
        Integer(3),
        None,
    )
    .unwrap()
}

#[test]
fn registered_growth_and_rejected_publication_preserve_prior_revisions() {
    let mut model = RegisteredModel::default();
    let mut layout = Registry::default();
    layout.append(0, 0, 2).unwrap();
    let first = batch(vec![term(0, 0, 1), term(0, 1, 2)], 8);
    let plan = model.prepare(&[&first], 2, false).unwrap();
    let old = model
        .publish(&layout, &plan, revision(plan.matrix(), 7))
        .unwrap();
    let second = batch(vec![term(0, 0, 1)], 5);
    let next = model.prepare(&[&second], 2, false).unwrap();
    assert!(model.publish(&layout, &next, old.clone()).is_err());
    assert_eq!(model.latest().unwrap().inputs().unwrap().rows.upper, [8.]);
    model
        .publish(&layout, &next, revision(next.matrix(), 11))
        .unwrap();
    layout.append(1, 0, 1).unwrap();
    assert!(model
        .publish(&layout, &next, revision(next.matrix(), 9))
        .is_err());
    let grown = model.prepare(&[&second], 3, false).unwrap();
    let update = Formulation::from_export(
        grown.matrix(),
        (b"CCI", &[1, 1, 0], b"VVV"),
        None,
        b"=",
        vec![(2, Integer(-1))],
        Integer(9),
        Some((vec![0., 0., -2.], vec![8., 7., 6.])),
    )
    .unwrap();
    let current = model
        .publish(&layout, &grown, update)
        .unwrap()
        .inputs()
        .unwrap();
    assert_eq!(current.lower, [0., 0., -2.]);
    assert_eq!(current.rows.upper, [5.]);
    assert_eq!(current.cost, [0., 0., -1.]);
    assert_eq!(old.inputs().unwrap().cost, [0., 7.]);
}

fn pair(rows: &Affine) -> (Formulation, PackedSparse) {
    let (a, f) =
        PackedSparse::parametric(&[rows], (2, 1), &[vec![false, true]], None, false).unwrap();
    (revision(Arc::new(a), 2), f)
}

#[test]
fn price_projection_guards_parameters_and_account_signs() {
    let row = batch(vec![term(0, 0, 2), term(1, 0, -1)], 7);
    let (base, theta) = pair(&row);
    let map = PriceMap {
        decisions: vec![0],
        starts: vec![0, 1, 2],
        indices: vec![0, 1],
        values: vec![1., 1.],
        products: vec![(0, 0, 3.)],
    };
    let domain = [(1., 4.)];
    let projected = base.project(&theta, &domain, Some(&map)).unwrap();
    assert_eq!(projected.a, [2., -1.]);
    assert_eq!(projected.b, [7., 0.]);
    assert_eq!(projected.f, [1., 0.]);
    assert_eq!(projected.h, [6.]);
    assert_eq!(projected.limits, [4., -1.]);
    assert_eq!(projected.equalities, [0]);
    assert!(matches!(
        base.project(&theta, &[(-1., 1.)], Some(&map)),
        Err(ProjectionError::Sign)
    ));
    let (priced, other) = pair(&batch(vec![term(0, 1, 1)], 7));
    assert!(matches!(
        base.project(&other, &domain, None),
        Err(ProjectionError::Shape)
    ));
    assert!(matches!(
        priced.project(&other, &domain, Some(&map)),
        Err(ProjectionError::Product)
    ));
    let (only, axis) = pair(&batch(vec![term(1, 0, 1)], 2));
    let fixed = only.project(&axis, &domain, Some(&map)).unwrap();
    assert_eq!(fixed.limits, [4., -1., 2., -2.]);
    assert_eq!(fixed.domain, [1., -1., 1., -1.]);
}
