//! Verify the inverse and original objective without relying on Python.
use gana_core::{Affine, Formulation, Number::Integer as I, PackedSparse, Row, Term};
use std::sync::Arc;

fn equation(values: &[(usize, i128)], rhs: i128) -> Row {
    Row {
        terms: values
            .iter()
            .map(|&(column, a)| Term {
                owner: 0,
                member: column,
                column,
                coefficient: I(a),
            })
            .collect(),
        offset: I(-rhs),
    }
}

fn model(rows: Vec<Row>, senses: &[u8]) -> Formulation {
    let batch = Affine::new(rows);
    let matrix = PackedSparse::compile_filtered(&[&batch], 2, None, I(1), None, true).unwrap();
    Formulation::from_export(
        Arc::new(matrix),
        (b"IC", &[1, 0], b"IV"),
        None,
        senses,
        vec![(1, I(2)), (0, I(-1))],
        I(4),
        None,
    )
    .unwrap()
}

#[test]
fn recover_a_priced_pivot_in_declaration_order() {
    let base = model(
        vec![
            equation(&[(1, 1), (0, -2)], 5),
            equation(&[(1, 2), (0, -4)], 10),
            equation(&[(1, 1)], 11),
        ],
        b"==<",
    );
    let r = base.crumple().unwrap();
    assert_eq!(r.retained, [0]);
    let reduced = r.formulation.inputs().unwrap();
    assert_eq!(reduced.integer, [true]);
    assert_eq!(reduced.upper, [3.]);
    assert_eq!(reduced.cost, [3.]);
    assert_eq!(reduced.offset, 14.);
    let second = r.formulation.crumple().unwrap();
    let values = second.recover(&second.formulation, &[2.]).unwrap();
    let first = values.into_iter().map(Option::unwrap).collect::<Vec<_>>();
    assert_eq!(
        r.recover(&r.formulation, &first).unwrap(),
        [Some(2.), Some(9.)]
    );
    assert_eq!(
        base.inputs().unwrap().value(&[9., 2.]).unwrap(),
        reduced.value(&[2.]).unwrap()
    );
    assert!(r.recover(&second.formulation, &[2.]).is_err());
}

#[test]
fn contradictions_survive_both_reductions() {
    let base = model(vec![equation(&[(0, 1)], -1)], b"<");
    let reduced = base.crumple().unwrap();
    assert_eq!(reduced.source_rows, [0]);
    assert_eq!(reduced.formulation.inputs().unwrap().lower[1], 0.);
    let repeated = reduced.formulation.crumple().unwrap();
    assert_eq!(repeated.source_rows, [0]);
}

#[test]
fn promote_the_prefix_before_recovering_an_offset() {
    let max = i128::MAX;
    let rows = Affine::constants(vec![I(max), I(max), I(-max), I(-max), I(i128::MIN)]);
    let total = rows.sum_promoted(None, true).unwrap();
    assert_eq!(total.value(0).unwrap().offset, I(i128::MIN));
    let mixed = Affine::constants(vec![
        I(max),
        I(max),
        I(-max),
        I(-max),
        gana_core::Number::Real(0.25),
    ]);
    let result = mixed.sum_axis_promoted(&[5], 0, true).unwrap();
    assert_eq!(
        result.value(0).unwrap().offset,
        gana_core::Number::Real(0.25)
    );
    assert!(rows.sum_promoted(Some(&[vec![0, 1]]), false).is_err());
}

#[test]
fn drop_only_when_the_external_proposal_reconstructs_the_source() {
    let rows = Affine::new(vec![
        equation(&[(0, 1), (2, 1)], 1),
        equation(&[(1, 1), (2, -1)], 2),
        equation(&[(0, 1), (1, 1)], 3),
    ]);
    let matrix = PackedSparse::compile_filtered(&[&rows], 3, None, I(1), None, true).unwrap();
    let original = Formulation::from_export(
        Arc::new(matrix),
        (b"CCC", &[1, 0, 1], b"VVV"),
        None,
        b"<<<",
        vec![],
        I(0),
        None,
    )
    .unwrap();
    for weight in [1., 0.99] {
        let reduced = original
            .crumple_with(|problem| {
                if problem.target != [1., 1., 0.] {
                    return None;
                }
                let mut weights = vec![0.; problem.objective.len()];
                weights[..2].copy_from_slice(&[weight, 1.]);
                Some(weights)
            })
            .unwrap();
        if weight == 1. {
            assert_eq!(reduced.source_rows, [0, 1]);
            assert_eq!(reduced.reasons[2], 8);
            assert_eq!(reduced.report.unwrap().certificates[&2].len(), 2);
        } else {
            assert_eq!(reduced.source_rows, [0, 1, 2]);
        }
    }
}
