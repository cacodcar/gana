//! Arithmetic invariants without Python labels, solver tolerances or callbacks.
use gana_core::{
    partial_values, subtotals, Affine, AlgebraError, Arithmetic, Declarations, EvaluationPlan,
    Number::{Integer, Real},
    Objective, ObjectiveSense, Operand, ParameterPlan, RegisteredModel, Registry, Row,
    Scalar::{self, Small},
    Term,
};

fn row() -> Affine {
    let terms = [(0, 2, 3), (1, 0, -2), (0, 2, -1), (0, 1, 7)]
        .into_iter()
        .map(|(owner, member, k)| Term {
            owner,
            member,
            column: member,
            coefficient: Integer(k),
        })
        .collect();
    Affine::new(vec![Row {
        terms,
        offset: Integer(5),
    }])
}

#[test]
fn only_declared_scalars_broadcast() {
    let vector = (3, false, false);
    let scalar = (1, true, true);
    let empty = (0, false, false);
    let single = (1, false, true);
    assert_eq!(ParameterPlan::new(single, vector), Err(AlgebraError::Shape));
    assert_eq!(ParameterPlan::new(vector, single), Err(AlgebraError::Shape));
    assert!(ParameterPlan::new(scalar, vector).unwrap().right_domain);
    assert!(!ParameterPlan::new(vector, scalar).unwrap().right_domain);
    assert!(ParameterPlan::new(scalar, single).unwrap().fold);
    let plan = ParameterPlan::new(empty, scalar).unwrap();
    assert_eq!(plan.empty_test("eq", false, false), Some(false));
    assert_eq!(plan.empty_test("eq", false, true), Some(true));
    assert_eq!(plan.empty_test("eq", true, true), Some(false));
    assert!(ParameterPlan::new((0, true, false), empty).is_err());
    assert!(ParameterPlan::new(empty, (2, true, true)).is_err());
    assert_eq!(
        partial_values(&[Some(7.)], &[None, Some(4.)], Arithmetic::Subtract),
        Ok(vec![None, Some(3.)])
    );
}

#[test]
fn fixed_and_varying_are_distinct_past_binary64() {
    let n = 1_i128 << 90;
    let lo = Small(n);
    let hi = Small(n + 1);
    assert!(!hi.ordered(&lo));
    assert!(lo.ordered(&hi));
    assert!(lo.point(&hi, None).is_err());
    assert!(hi.point(&hi, Some(&Scalar::Real(n as f64))).is_err());
    assert_eq!(hi.point(&hi, None), Ok(()));
    assert_eq!(lo.point(&hi, Some(&Small(-1))), Ok(()));
    assert!(!lo.ordered(&Scalar::Real(f64::NAN)));
    assert!(Scalar::theta_factors(2, &[1.], false).is_err());
    assert!(Scalar::theta_factors(2, &[f64::INFINITY], true).is_err());
    assert!(Scalar::theta_factors(2, &[0.], true).is_ok());
}

#[test]
fn inputs_keep_first_use_and_distinct_owner_spaces() {
    let plan = EvaluationPlan::new(&row());
    assert_eq!(plan.members(), &[(0, vec![2, 1]), (1, vec![0])]);
    assert_eq!(
        plan.evaluate(
            &[(false, vec![Small(4), Small(2)]), (true, vec![Small(6)])],
            true
        ),
        Ok(vec![Small(15)])
    );
    assert_eq!(plan.evaluate(&[], true), Err(AlgebraError::Shape));
    assert_eq!(
        plan.evaluate(&[(false, vec![]), (true, vec![Small(6)])], true),
        Err(AlgebraError::Shape)
    );
}

#[test]
fn detached_terms_promote_and_cancel_without_rounding() {
    use Operand::{Decision, Missing, Parameter, Theta};
    let a = 1_i128 << 100;
    let (terms, rhs, t) = Parameter(Small(a))
        .combine(
            Operand::Row(vec![Small(a)], Small(1), vec![Small(-1)]),
            "mul",
        )
        .unwrap();
    assert_eq!(
        terms,
        vec![Scalar::Integer(num_bigint::BigInt::from(1) << 200usize)]
    );
    assert_eq!((rhs, t), (Small(a), vec![Small(-a)]));
    assert_eq!(
        Decision.combine(Theta, "sub").unwrap(),
        (vec![Small(1)], Small(0), vec![Small(1)])
    );
    assert_eq!(
        Missing.combine(Parameter(Small(7)), "add").unwrap(),
        (vec![], Small(-7), vec![])
    );
    assert_eq!(
        Decision.combine(Decision, "mul"),
        Err(AlgebraError::Nonlinear)
    );
}

#[test]
fn missing_slots_differ_from_zero_offsets() {
    let groups = Some(vec![vec![0, 2], vec![1], vec![3, 4]]);
    let offsets = [Some(Small(7)), None, Some(Small(-7)), None, Some(Small(4))];
    let rows = subtotals(&offsets, groups.clone(), false, true).unwrap();
    assert_eq!(rows.len(), 2);
    assert_eq!(rows[0].positions, [0, 2]);
    assert_eq!(rows[0].rhs, Small(0));
    assert_eq!(rows[1].representative, 3);
    assert_eq!(rows[1].positions, [4]);
    let windows = subtotals(&offsets, groups, true, true).unwrap();
    assert!(windows[1].positions.is_empty());
    assert_eq!(subtotals(&[], None, false, true).unwrap()[0].rhs, Small(0));
    assert!(subtotals(&[], Some(vec![vec![1]]), false, true).is_err());
}

#[test]
fn scale_after_projection_and_before_registration() {
    let f = Affine::constants(vec![Integer(0), Integer(-2)]);
    let selected = vec![(1, vec![1])];
    let le = row().scale_relation(&f, &selected, true, false).unwrap();
    assert_eq!(le.value(0).unwrap().offset, Integer(10));
    let eq = row().scale_relation(&f, &selected, false, true).unwrap();
    assert_eq!(eq.value(0).unwrap().offset, Real(-2.5));
    assert!(row()
        .scale_relation(&f, &[(1, vec![0])], true, true)
        .is_err());
}

#[test]
fn cached_objective_switch_orients_each_occurrence_once() -> Result<(), AlgebraError> {
    let mut x = Registry::default();
    x.append(0, 0, 3).unwrap();
    let source = row();
    let max = Objective::new(&source, ObjectiveSense::Maximize)?;
    let min = Objective::new(&source, ObjectiveSense::Minimize)?;
    let mut owner = RegisteredModel::default();
    let d = Declarations {
        spans: vec![(3, b'C', true)],
        overrides: vec![],
        relations: vec![],
        goal: None,
        costs: vec![],
        offset: Integer(0),
        bounds: None,
        parameters: None,
    };
    owner.register_objective(0, &x, None, Some(d), &[], Some(&max))?;
    let old = owner.current()?.unwrap().0;
    owner.set_objective(1, &min)?;
    let new = owner.current()?.unwrap().0;
    assert_eq!(old.objective().1, Integer(-5));
    assert_eq!(new.objective().1, Integer(5));
    assert_eq!(max.cost().value(0)?.terms[0].coefficient, Integer(-3));
    assert_eq!(source.value(0)?.terms[0].coefficient, Integer(3));
    assert!(Objective::new(&Affine::constants(vec![]), ObjectiveSense::Maximize).is_err());
    Ok(())
}
