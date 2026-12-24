use super::*;
use crate::{DecisionDomain, Model, ObjectiveSense, Sense};
use Arithmetic::{Add, Divide, Multiply};

fn numbers(values: &[f64]) -> Snapshot<f64> {
    Payload::new(values.to_vec()).all().unwrap()
}

fn rows(instance: &mut Bindings, expression: &Expression) -> Affine {
    let Resolved::Rows(rows) = instance.resolve(expression).unwrap() else {
        panic!("expected an affine result")
    };
    rows
}

fn values(instance: &mut Bindings, expression: &Expression) -> Vec<f64> {
    let Resolved::Values(values) = instance.resolve(expression).unwrap() else {
        panic!("expected a parameter result")
    };
    values.values().unwrap()
}

#[test]
fn partial_binding_reuses_nodes_and_keeps_captured_occurrences() {
    let saved = Payload::new(vec![4., 10.]);
    let a = Expression::input(12, 2);
    let b = Expression::input(7, 1);
    let shared = a.arithmetic(Multiply, &Expression::values(saved.all().unwrap()));
    let amount = shared.arithmetic(Add, &shared).arithmetic(Add, &b);
    let mut template = Bindings::default();
    let Resolved::Unresolved(ids) = template.resolve(&amount).unwrap() else {
        panic!("unassigned declarations must be reported")
    };
    assert_eq!(ids, [7, 12]);
    saved.set_many(&[0], vec![99.]).unwrap();
    template.assign(12, numbers(&[1., 2.])).unwrap();
    assert!(matches!(template.resolve(&amount),Ok(Resolved::Unresolved(ids)) if ids == [7]));
    assert!(template.results.contains_key(&shared.key()));
    let count = template.results.len();
    for fee in [3., -2.] {
        let mut instance = template.clone();
        instance.assign(7, numbers(&[fee])).unwrap();
        assert_eq!(values(&mut instance, &amount), [8. + fee, 40. + fee]);
        assert_eq!(instance.results.len(), count + 2);
        assert_eq!(values(&mut instance, &shared), [4., 20.]);
        assert_eq!(instance.results.len(), count + 2);
    }
}

#[test]
fn symbolic_rows_compile_in_the_ordinary_model_with_original_owner_ids() {
    let mut model = Model::default();
    let domain = DecisionDomain {
        nonnegative: true,
        integer: false,
        binary: false,
    };
    let x = model.decision(2, domain).unwrap();
    let decision = Expression::rows(x.values().unwrap());
    let rate = Expression::input(0, 2);
    let scaled = rate.combine(&decision, "mul", (vec![], vec![0]));
    let eight = Expression::values(numbers(&[8.]));
    let cap = scaled.combine(&eight, "sub", (vec![0], vec![]));
    let mut instance = Bindings::new(true);
    instance.assign(0, numbers(&[2., 4.])).unwrap();
    model
        .constraint(rows(&mut instance, &cap), &[&x], Sense::LessEqual)
        .unwrap();
    model
        .objective(
            rows(&mut instance, &scaled.sum(None)),
            &[&x],
            ObjectiveSense::Minimize,
        )
        .unwrap();
    let compiled = model.compile().unwrap();
    for (i, coefficient) in [2., 4.].into_iter().enumerate() {
        assert_eq!(compiled.matrix().data.at(i), Number::Real(coefficient));
        assert_eq!(compiled.matrix().rhs.at(i), Number::Real(8.));
    }
    let mut other = Model::default();
    let foreign = other.decision(2, domain).unwrap();
    assert!(other
        .constraint(rows(&mut instance, &cap), &[&foreign], Sense::LessEqual)
        .is_err());
}

#[test]
fn projected_scaling_and_sparse_sums_keep_order_and_signed_equalities() {
    let x = Expression::rows(Affine::consecutive(0, 4, 4).unwrap());
    let factors = Expression::input(2, 3);
    let digits = vec![(1, vec![2, 0])];
    let normalized = x.scale_relation(&factors, digits.clone(), true, true);
    let signed = x.scale_relation(&factors, digits.clone(), false, false);
    let mut instance = Bindings::default();
    instance.assign(2, numbers(&[-2., 0., 4.])).unwrap();
    let chosen = normalized.select(vec![Some(1), Some(2), Some(1)]);
    let sum = rows(&mut instance, &chosen.sum(Some(vec![vec![2, 0], vec![1]])));
    assert_eq!(sum.matrix(0).unwrap(), [(5, Number::Real(1.))]);
    assert_eq!(sum.matrix(1).unwrap(), [(6, Number::Real(0.25))]);
    let grouped = x.scale_indexed(&factors, digits).sum_axis(vec![2, 2], 0);
    let totals = rows(&mut instance, &grouped);
    assert_eq!(
        totals.matrix(1).unwrap(),
        [(5, Number::Real(-2.)), (7, Number::Real(-2.))]
    );
    assert_eq!(
        rows(&mut instance, &signed).matrix(1).unwrap(),
        [(5, Number::Real(-2.))]
    );
}

#[test]
fn binding_reports_the_selected_position_and_rejects_invalid_lengths() {
    let input = Expression::input(3, 2);
    let selected = input.select(vec![Some(1), Some(1), Some(0)]);
    let unit = Expression::values(numbers(&[1.]));
    let mut instance = Bindings::default();
    instance.assign(3, numbers(&[0., 2.])).unwrap();
    assert_eq!(
        instance
            .resolve(&unit.arithmetic(Divide, &selected))
            .unwrap_err(),
        BindingError::Arithmetic(Divide, AlgebraError::ZeroDivisor, 2)
    );
    assert_eq!(
        instance.assign(3, numbers(&[4., 2.])),
        Err(AlgebraError::Shape)
    );
    assert_eq!(
        instance.assign(8, numbers(&[f64::INFINITY])),
        Err(AlgebraError::Overflow)
    );
    assert_eq!(
        instance.resolve(&Expression::input(3, 5)).unwrap_err(),
        BindingError::Algebra(AlgebraError::Shape)
    );
    assert_eq!(
        instance
            .resolve(&selected.select(vec![Some(3)]))
            .unwrap_err(),
        BindingError::Algebra(AlgebraError::Index)
    );
    assert_eq!(
        values(&mut instance, &input.select(vec![Some(1), None]).sum(None)),
        [2.]
    );
    let cancelled = Expression::values(numbers(&[1e16, 1., -1e16]));
    assert_eq!(values(&mut instance, &cancelled.sum(None)), [1.]);
}

#[test]
fn compact_selectors_and_sparse_projections_agree_on_reversed_coordinates() {
    let mut instance = Bindings::default();
    let amount = Expression::input(4, 3);
    let reverse = Selector::span(2, -1, 3, 3).unwrap();
    let repeated = amount.project(4, &[(1, vec![2, 0])]).unwrap();
    instance.assign(4, numbers(&[1., 2., 3.])).unwrap();
    assert_eq!(
        values(&mut instance, &amount.view(reverse.clone())),
        [3., 2., 1.]
    );
    assert_eq!(values(&mut instance, &repeated), [3., 1., 3., 1.]);
    let x = Expression::rows(Affine::consecutive(0, 5, 3).unwrap());
    assert_eq!(
        rows(&mut instance, &x.view(reverse)).matrix(0).unwrap(),
        [(7, Number::Integer(1))]
    );
    assert_eq!(
        amount.project(2, &[(0, vec![0])]).unwrap_err(),
        AlgebraError::Shape
    );
}
