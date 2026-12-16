//! Batch SE2 pose-graph timing for the GTSAM comparison in benchmarks/BATCH_GTSAM.md.
//! Only `solve_local` is timed; parsing and factor construction are excluded.
//! Prints one JSON object per timed repeat.
use ropt::{
    g2o::{LoadedPoseGraph2, PoseGraph2, PoseJacobian},
    *,
};
use std::fs::File;
use std::io::{BufReader, BufWriter, Write};
use std::time::Instant;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    if cfg!(debug_assertions) {
        return Err("timing requires cargo run --release".into());
    }
    let mut input = None;
    let mut output = None;
    let mut repeats = 5_usize;
    let mut warmup = 1_usize;
    let mut cost_tolerance = 1e-5_f64;
    let mut max_iterations = 100_usize;
    let mut jacobians = PoseJacobian::Analytic;
    let mut ordering = SparseOrdering::BlockMinimumDegree { block_size: 3 };
    let mut trace = false;
    let recommended = LoadedPoseGraph2::recommended_options();
    let mut initial_damping = recommended.initial_damping;
    let mut max_entries = SparseLdlOptions::default().max_entries;
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--output" => output = Some(args.next().ok_or("missing output")?),
            "--repeats" => repeats = args.next().ok_or("missing repeats")?.parse()?,
            "--warmup" => warmup = args.next().ok_or("missing warmup")?.parse()?,
            "--cost-tolerance" => cost_tolerance = args.next().ok_or("missing tol")?.parse()?,
            "--max-iterations" => max_iterations = args.next().ok_or("missing max")?.parse()?,
            "--autodiff" => jacobians = PoseJacobian::AutoDiff,
            "--scalar-ordering" => ordering = SparseOrdering::MinimumDegree,
            "--trace" => trace = true,
            "--max-entries" => max_entries = args.next().ok_or("missing max entries")?.parse()?,
            "--initial-damping" => {
                initial_damping = args.next().ok_or("missing damping")?.parse()?
            }
            _ if input.is_none() => input = Some(arg),
            _ => return Err(format!("unknown argument {arg}").into()),
        }
    }
    let input = input.ok_or("usage: benchmark_batch_se2 INPUT.g2o [--repeats N] [--warmup N] [--cost-tolerance C] [--max-iterations N] [--autodiff] [--scalar-ordering] [--output poses.g2o]")?;
    let data = PoseGraph2::from_reader(BufReader::new(File::open(&input)?))?;
    let loaded = data.build_with_jacobians(None, jacobians)?;
    // Start from the documented pose-graph recommendation; flags override it.
    let LinearSolver::SparseLdl(ldl) = recommended.linear_solver else {
        return Err("recommended pose-graph options must use sparse LDL".into());
    };
    let options = Options {
        max_iterations,
        cost_tolerance,
        initial_damping,
        linear_solver: LinearSolver::SparseLdl(SparseLdlOptions {
            ordering,
            max_entries,
            ..ldl
        }),
        ..recommended
    };
    let mut last = None;
    for k in 0..warmup + repeats {
        let initial = loaded.graph.initial();
        let start = Instant::now();
        let report = solve_local(&loaded.graph, initial, &options)?;
        let seconds = start.elapsed().as_secs_f64();
        if trace && k == 0 {
            for it in &report.iterations {
                eprintln!(
                    "trial {:>3} cost {:.10e} trial {:.10e} rho {:+.3e} lambda {:.3e} step {:.3e} accepted {}",
                    it.iteration,
                    it.cost,
                    it.trial_cost,
                    it.gain_ratio,
                    it.damping,
                    it.step_norm,
                    it.accepted
                );
            }
        }
        if k >= warmup {
            println!(
                "{{\"solver\":\"ropt-lm\",\"input\":\"{input}\",\"seconds\":{seconds:e},\"initial_cost\":{:e},\"final_cost\":{:e},\"iterations\":{},\"termination\":\"{:?}\"}}",
                report.initial_cost,
                report.cost,
                report.iterations.len(),
                report.termination
            );
        }
        last = Some(report);
    }
    if let (Some(path), Some(report)) = (output, last) {
        let mut out = BufWriter::new(File::create(path)?);
        for (id, p) in loaded.poses(&report.x)? {
            writeln!(
                out,
                "VERTEX_SE2 {id} {:.17e} {:.17e} {:.17e}",
                p.translation.x,
                p.translation.y,
                p.rotation.log()
            )?;
        }
    }
    Ok(())
}
