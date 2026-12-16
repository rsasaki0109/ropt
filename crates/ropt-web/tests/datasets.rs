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
