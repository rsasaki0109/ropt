use ropt::{DMatrix, DVector, sparse::CsrMatrix, sparse_direct::*};

fn csr(j: &DMatrix<f64>) -> CsrMatrix {
    CsrMatrix::from_triplets(
        j.nrows(),
        j.ncols(),
        (0..j.nrows())
            .flat_map(|r| {
                (0..j.ncols()).filter_map(move |c| (j[(r, c)] != 0.).then_some((r, c, j[(r, c)])))
            })
            .collect(),
    )
    .unwrap()
}

fn check(j: &DMatrix<f64>, options: SparseLdlOptions, limit: usize) {
    let a = SparseLdlSymbolic::analyze(&csr(j), &options).unwrap();
    let bounded = SparseLdlOptions {
        max_entries: limit,
        ..options
    };
    let b = SparseLdlSymbolic::analyze(&csr(j), &bounded).unwrap();
    assert!(a.has_update_plan());
    // Supernodal relative-index plans are often smaller than the fill itself;
    // the bounded analysis drops the plan exactly when it exceeds the budget.
    assert_eq!(b.has_update_plan(), a.update_entries() <= limit);
    assert_eq!(a.permutation(), b.permutation());
    assert_eq!(a.factor_entries(), b.factor_entries());
    let rhs = DVector::from_fn(j.ncols(), |k, _| (k as f64 * 0.17).cos());
    for damping in [0., 1e-6, 0.1] {
        let a = solve_normal(&csr(j), &rhs, damping, &options).unwrap();
        let b = solve_normal(&csr(j), &rhs, damping, &bounded).unwrap();
        assert_eq!(a.x, b.x);
        assert_eq!(a.residual_norm, b.residual_norm);
        assert_eq!(a.refinement_steps, b.refinement_steps);
        let mut h = j.transpose() * j;
        for k in 0..h.ncols() {
            h[(k, k)] += damping * h[(k, k)].max(1.);
        }
        let expected = h.clone().cholesky().unwrap().solve(&rhs);
        assert!((&a.x - expected).norm() < 1e-11);
        assert!((&h * &a.x - &rhs).norm() < 1e-11);
    }
}

#[test]
fn planned_and_search_updates_match_dense_cholesky_for_all_orders() {
    let n = 24;
    let j = DMatrix::from_fn(48, n, |r, c| {
        let value = ((r + 3 * c) as f64 * 0.13).sin() * 0.2;
        if r == c { value + 5. } else { value }
    });
    for ordering in [
        SparseOrdering::Natural,
        SparseOrdering::MinimumDegree,
        SparseOrdering::BlockMinimumDegree { block_size: 3 },
    ] {
        check(
            &j,
            SparseLdlOptions {
                ordering,
                ..Default::default()
            },
            n * (n + 1) / 2,
        );
    }
}

#[test]
fn exact_update_plan_budget_keeps_the_same_destinations_and_search_fallback() {
    // Eight leaves coupled to four hubs. The last leaf joins the hubs' supernode;
    // each other leaf is its own supernode whose four trailing hubs need
    // 4 * 5 / 2 = 10 relative indices: 70 in all, more than the 50 normal or
    // factor entries.
    let mut j = DMatrix::zeros(20, 12);
    for k in 0..12 {
        j[(k, k)] = 4.;
    }
    for leaf in 0..8 {
        for hub in 8..12 {
            j[(12 + leaf, hub)] = 0.2 + ((leaf + 2 * hub) as f64 * 0.23).cos() * 0.1;
        }
        j[(12 + leaf, leaf)] = 1.;
    }
    let options = SparseLdlOptions {
        ordering: SparseOrdering::Natural,
        max_entries: 70,
        ..Default::default()
    };
    let s = SparseLdlSymbolic::analyze(&csr(&j), &options).unwrap();
    assert_eq!(s.update_entries(), 70);
    assert_eq!(s.supernode_count(), 8);
    assert_eq!(s.factor_entries(), 50);
    assert_eq!(s.normal_entries(), 50);
    assert_eq!(s.assembly_entries(), 0);
    check(&j, options, 69);
}

#[test]
fn resumed_destination_searches_match_plans_on_sparse_loop_graphs() {
    // Chain of 3-wide blocks with long loop closures: Schur destinations are
    // non-contiguous, so the planless path must resume its searches correctly.
    let blocks = 40;
    let n = 3 * blocks;
    let mut edges: Vec<(usize, usize)> = (0..blocks - 1).map(|b| (b, b + 1)).collect();
    edges.extend([(0, 17), (5, 31), (12, 39), (20, 3), (27, 9), (33, 18)]);
    let mut j = DMatrix::zeros(3 * edges.len() + 3, n);
    for k in 0..3 {
        j[(k, k)] = 10.;
    }
    for (e, &(a, b)) in edges.iter().enumerate() {
        for r in 0..3 {
            for c in 0..3 {
                let w = ((e * 9 + r * 3 + c) as f64 * 0.37).sin() * 0.3;
                j[(3 + 3 * e + r, 3 * a + c)] = if r == c { -1. } else { w };
                j[(3 + 3 * e + r, 3 * b + c)] = if r == c { 1. } else { -w };
            }
        }
    }
    for ordering in [
        SparseOrdering::MinimumDegree,
        SparseOrdering::BlockMinimumDegree { block_size: 3 },
    ] {
        let options = SparseLdlOptions {
            ordering,
            ..Default::default()
        };
        let planned = SparseLdlSymbolic::analyze(&csr(&j), &options).unwrap();
        // Enough for normal/fill storage. Whether the plan also fits is checked
        // inside; the crate's unit tests force the planless path on this graph.
        let limit = planned.factor_entries().max(planned.normal_entries());
        check(&j, options, limit);
    }
}
