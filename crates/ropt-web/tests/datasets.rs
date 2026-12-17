//! The recorded graphs offered on the playground page load and optimize.
use ropt_web::{RawGraph, Session, SolverKind};

fn run(path: &str, dead_reckon: bool) {
    let full = format!("{}/../../{path}", env!("CARGO_MANIFEST_DIR"));
    let text = std::fs::read_to_string(&full).unwrap();
    let mut raw = RawGraph::parse(&text).unwrap();
    if dead_reckon {
        raw.reseed_dead_reckoning(1, 0.0, 0.0);
    }
    let mut session = Session::new(raw, SolverKind::SparseLdl, 0.0).unwrap();
    let start = session.initial_cost;
    let t = std::time::Instant::now();
    while !session.step().unwrap().done {}
    eprintln!(
        "{path} dr={dead_reckon}: {start:.4e} -> {:.4e} in {} trials, {:?}",
        session.info.cost,
        session.info.iteration,
        t.elapsed()
    );
    assert!(session.info.cost < start);
}

#[test]
fn intel943() {
    run(
        "benchmarks/results/real_isam2/intel-vertigo943-original.g2o",
        false,
    );
    run(
        "benchmarks/results/real_isam2/intel-vertigo943-original.g2o",
        true,
    );
}
#[test]
fn csail1045() {
    run(
        "benchmarks/results/csail_real_isam2/csail-se-sync1045-original.g2o",
        false,
    );
    run("crates/ropt/tests/data/loop_se2.g2o", false);
}

/// The benchmark tab's full solve reproduces the native `benchmark_batch_se2`
/// result on Intel943 (final cost 273.2305558 at cost tolerance 1e-10).
#[test]
fn bench_solve_matches_native_batch_result() {
    let path = format!(
        "{}/../../benchmarks/results/real_isam2/intel-vertigo943-original.g2o",
        env!("CARGO_MANIFEST_DIR")
    );
    let text = std::fs::read(path).unwrap();
    // SAFETY: pointer and length describe `text`.
    assert!(unsafe { ropt_web::pg_parse(text.as_ptr(), text.len()) } > 0);
    assert_eq!(ropt_web::pg_bench_prepare(), 943);
    assert_eq!(ropt_web::pg_bench_solve(1e-10), 0);
    // SAFETY: the step buffer holds 11 f64 values.
    let step = unsafe { std::slice::from_raw_parts(ropt_web::pg_step_ptr(), 4) };
    let [iterations, initial, cost, termination] = [step[0], step[1], step[2], step[3]];
    assert!((initial - 665.749449097).abs() < 1e-6, "{initial}");
    assert!((cost - 273.2305558).abs() < 1e-6, "{cost}");
    assert!((1.0..=10.0).contains(&iterations));
    assert_eq!(termination, 3.0, "cost tolerance");
}
