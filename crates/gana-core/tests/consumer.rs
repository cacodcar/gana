//! Exercise public APIs without an interpreter or an external solver.
use gana_core::{
    bind_coefficients, evaluate, Affine, AffineMap, Arithmetic, DecisionDomain, Effect, Model,
    Number::Integer as I, ObjectiveSense, Policy, PolicyError, Scalar::Small as S, Sense,
};

#[test]
fn integer_edits() {
    let mut m = Model::default();
    let id = m
        .decision(
            1,
            DecisionDomain {
                integer: true,
                nonnegative: true,
                binary: false,
            },
        )
        .unwrap();
    m.set_bounds(&id, 0, Some(0.), Some(9.)).unwrap();
    let x = id.values().unwrap();
    let lhs = |weight| {
        x.combine(&Affine::constants(vec![I(weight)]), (&[0], &[]), "mul")
            .unwrap()
            .combine(&x, (&[0], &[0]), "sub")
            .unwrap()
            .with_offsets(vec![I(-12)])
            .unwrap()
    };
    let cap = m.constraint(lhs(3), &[&id], Sense::LessEqual).unwrap();
    m.objective(
        x.with_offsets(vec![I(1)]).unwrap(),
        &[&id],
        ObjectiveSense::Maximize,
    )
    .unwrap();
    let original = m.compile().unwrap();
    for (weight, solution) in [(3, 6.), (4, 4.), (1, 9.), (3, 6.)] {
        m.merge(&cap, &[0], lhs(weight)).unwrap();
        let actual = m.rows(&cap, vec![0]).unwrap().value(0).unwrap();
        assert_eq!(actual.terms.len(), 2);
        let terms = actual
            .terms
            .iter()
            .map(|t| (t.coefficient.into(), S(2)))
            .collect();
        assert_eq!(
            evaluate(terms, S(0), vec![], true).unwrap(),
            S(2 * (weight - 1))
        );
        let formulation = m.compile().unwrap();
        let inputs = formulation.inputs().unwrap();
        assert_eq!(inputs.sense, ObjectiveSense::Maximize);
        assert_eq!(inputs.value(&[solution]).unwrap(), solution + 1.);
        assert_eq!(
            formulation.session().recover(&[solution]).unwrap(),
            vec![Some(solution)]
        );
        let reduced = formulation.crumple().unwrap();
        assert_eq!(reduced.formulation.inputs().unwrap().upper, [solution]);
        assert_eq!(
            reduced.recover(&reduced.formulation, &[solution]).unwrap(),
            [Some(solution)]
        );
    }
    assert_eq!(original.inputs().unwrap().rows.value, [2.]);
}

#[test]
fn varying() {
    let mut m = Model::default();
    let id = m
        .decision(
            1,
            DecisionDomain {
                integer: false,
                nonnegative: true,
                binary: false,
            },
        )
        .unwrap();
    let x = id.values().unwrap();
    let row = m
        .constraint(
            x.combine(&Affine::constants(vec![I(-1)]), (&[0], &[]), "mul")
                .unwrap(),
            &[&id],
            Sense::LessEqual,
        )
        .unwrap();
    let w = bind_coefficients(&[vec![0.5], vec![4.]], &[(Arithmetic::Multiply, 0, 1)]).unwrap();
    assert_eq!(w, [2.]);
    let cost = x
        .combine(
            &Affine::constants(vec![gana_core::Number::Real(w[0])]),
            (&[0], &[]),
            "mul",
        )
        .unwrap()
        .with_offsets(vec![I(3)])
        .unwrap();
    m.objective(cost, &[&id], ObjectiveSense::Minimize).unwrap();
    let family = m
        .parametric(vec![(0., 2.)], &[(Effect::Rhs(&row, 0), 0, I(-1))])
        .unwrap();
    let domain = || AffineMap {
        matrix: vec![-1., 1.],
        offset: vec![0., 2.],
    };
    let policy = Policy {
        domain: domain(),
        regions: vec![(
            domain(),
            AffineMap {
                matrix: vec![1.],
                offset: vec![0.],
            },
        )],
        accounts: None,
        costs: w,
        cost_effects: None,
        constant: 3.,
        maximize: false,
    };
    for t in 0..=2 {
        let v = t as f64;
        let point = policy.at(&[v], 1e-9, 1e-12).unwrap();
        assert_eq!(point.values, [v]);
        let fixed = family.at(&[I(t)]).unwrap();
        let inputs = fixed.inputs().unwrap();
        assert_eq!(inputs.value(&point.values).unwrap(), 2. * v + 3.);
        assert_eq!(point.objective, 2. * v + 3.);
    }
    assert!(matches!(
        policy.at(&[3.], 1e-9, 1e-12),
        Err(PolicyError::Outside)
    ));
    assert!(family.at(&[I(3)]).is_err());
    assert_eq!(
        evaluate(vec![], S(-3), vec![(S(-2), S(3))], true).unwrap(),
        S(9)
    );
}
