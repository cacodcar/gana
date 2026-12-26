//! Shift only stock. The input is shared across sites on the output hour.
use gana_core::{DecisionDomain, Model, Number::Integer as I, ObjectiveSense, Sense};

#[test]
fn balance_reaches_solver_in_declared_order() {
    let domain = [(10, 2), (20, 3)];
    let shape = domain.map(|(_, width)| width);
    let nn = DecisionDomain {
        nonnegative: true,
        integer: false,
        binary: false,
    };
    for wrap in [false, true] {
        let mut model = Model::default();
        let stock = model.decision(shape.iter().product(), nn).unwrap();
        let made = model.decision(shape[1], nn).unwrap();
        for (i, amount) in [1., 0., 0.].into_iter().enumerate() {
            model
                .set_bounds(&made, i, Some(amount), Some(amount))
                .unwrap();
        }
        let current = stock.values().unwrap();
        let input = made.values().unwrap();
        assert!(input.expand_axis(30, &domain).unwrap().is_none());
        assert!(input.expand_axis(20, &[(20, 3), (20, 3)]).is_err());
        let production = input.expand_axis(20, &domain).unwrap().unwrap();
        let shift = |n| current.offset_window(&shape, &[0, n]).unwrap();
        let mut previous = shift(-1);
        if wrap {
            previous = previous.combine(&shift(2), (&[0], &[0]), "add").unwrap();
        }
        let available = previous.combine(&production, (&[0], &[1]), "add").unwrap();
        let rows = current
            .combine(&available, (&[0], &[0, 1]), "sub")
            .unwrap()
            .with_offsets(vec![I(0), I(1), I(0), I(0), I(1), I(0)])
            .unwrap();
        model
            .constraint(rows, &[&stock, &made], Sense::Equal)
            .unwrap();
        model
            .objective(
                current.sum_axis(&[6], 0).unwrap(),
                &[&stock],
                ObjectiveSense::Minimize,
            )
            .unwrap();
        let solver = model.compile().unwrap().inputs().unwrap();
        assert_eq!(solver.lower, [0., 0., 0., 0., 0., 0., 1., 0., 0.]);
        assert_eq!(&solver.upper[6..], &[1., 0., 0.]);
        assert_eq!(solver.cost, [1., 1., 1., 1., 1., 1., 0., 0., 0.]);
        assert_eq!(
            solver.value(&[1., 0., 0., 1., 0., 0., 1., 0., 0.]).unwrap(),
            2.
        );
        let transfer = solver.rows;
        assert_eq!(transfer.lower, [0., -1., 0., 0., -1., 0.]);
        assert_eq!(transfer.upper, transfer.lower);
        let expected = [
            (0, 2, 6),
            (1, 0, 7),
            (2, 1, 8),
            (3, 5, 6),
            (4, 3, 7),
            (5, 4, 8),
        ];
        for (i, (now, prior, make)) in expected.into_iter().enumerate() {
            let mut terms = vec![(make, -1.)];
            if wrap || i % 3 != 0 {
                terms.push((prior, -1.));
            }
            assert_eq!(
                available
                    .matrix(i)
                    .unwrap()
                    .into_iter()
                    .collect::<std::collections::BTreeMap<_, _>>(),
                terms.iter().map(|&(j, _)| (j as usize, I(1))).collect()
            );
            terms.push((now, 1.));
            terms.sort_by_key(|t| t.0);
            let range = transfer.start[i] as usize..transfer.start[i + 1] as usize;
            let mut actual: Vec<_> = range
                .map(|j| (transfer.index[j], transfer.value[j]))
                .collect();
            actual.sort_by_key(|t| t.0);
            assert_eq!(actual, terms);
        }
    }
}
